// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include <cstdint>
#include <pto/pto-inst.hpp>
#include "intrinsic.h"
#include "tensor.h"

namespace pull60_stream {
using namespace pto;

constexpr int Width = 5120;
constexpr int Ranks = 8;
constexpr int PaddedRows = 16;
constexpr int Rows = 3;
constexpr int Cols = 256;
constexpr int Strips = Width / Cols;
constexpr int Streams = 4;
constexpr int SignalPitch = 32;
constexpr int FirstFlagWord = 16;
constexpr int FlagWords = 8;
constexpr int PartialWords = 16;
constexpr int ReceiveWorkers = 2 * Strips;
constexpr int NotifyWorkers = 4;

constexpr int WireRowBytes = Cols * sizeof(bfloat16_t);
constexpr int PeerBytes = Rows * WireRowBytes;
constexpr int ResidualBytes = Rows * Streams * Cols * sizeof(float);
constexpr int ResidualOff = Ranks * PeerBytes;
constexpr int PostOff = ResidualOff + ResidualBytes;
constexpr int PreOff = PostOff + Rows * 32;
constexpr int MixOff = PreOff + Rows * 32;
constexpr int OutputOff = MixOff + Rows * 64;
constexpr int CollapsedOff = OutputOff + ResidualBytes;
constexpr int SquaresOff = CollapsedOff + PeerBytes;
constexpr int EarlySumOff = SquaresOff + Rows * 64;
static_assert(EarlySumOff % 32 == 0);
static_assert(EarlySumOff + Rows * Cols * sizeof(float) < 192 * 1024);

template <typename T>
__aicore__ inline __gm__ T* tensor_data(__gm__ int64_t* args, int slot)
{
    auto* tensor = reinterpret_cast<__gm__ Tensor*>(args[slot]);
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

template <typename T>
__aicore__ inline __gm__ T* peer_address(__gm__ T* local, const __gm__ int64_t* ctx, int peer)
{
    const auto offset = static_cast<uint64_t>(ctx[peer + 2] - ctx[static_cast<int>(ctx[0]) + 2]);
    return reinterpret_cast<__gm__ T*>(reinterpret_cast<uint64_t>(local) + offset);
}

template <typename T, int Height, int Columns, int Pitch>
using Gm = GlobalTensor<T, TileShape2D<T, Height, Columns>, BaseShape2D<T, Height, Pitch>>;

template <typename T, int Height, int Columns, int Valid = Columns>
using Ub = Tile<TileType::Vec, T, Height, Columns, BLayout::RowMajor, Height, Valid>;

__aicore__ inline void publish(__gm__ int32_t* signal, const __gm__ int64_t* ctx, int rank, int epoch, int worker)
{
    constexpr uint8_t WriteThroughShare = 12;
    const int bank = (epoch - 1) & 1;
    const int flag = rank * SignalPitch + FirstFlagWord + bank * FlagWords;
    auto* words = reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(0));
    words[0] = epoch;
    for (int i = 1; i < FlagWords; ++i) words[i] = 0;
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    for (int distance = 1 + 2 * worker; distance <= 2 + 2 * worker && distance < Ranks; ++distance) {
        auto* peer = peer_address(signal, ctx, (rank + distance) & (Ranks - 1));
        pto_copy_ubuf_to_gm_align_v2(peer + flag, words, 0, 1, FlagWords * sizeof(int32_t), WriteThroughShare, 0, 0);
    }
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    dsb(DSB_DDR);
}

__aicore__ inline void issue(__gm__ bfloat16_t* source, int peer)
{
    auto* ub = reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(peer * PeerBytes));
    pto_copy_gm_to_ubuf_align_v2(ub, reinterpret_cast<__gm__ uint16_t*>(source), 0, 1, WireRowBytes,
                               0, 0, false, static_cast<uint8_t>(TLoadL2Hint::NotAllocKeep), 0, 0);
}

template <bool Append>
__aicore__ inline void reduce_early(unsigned received)
{
    auto* wire = reinterpret_cast<__ubuf__ bfloat16_t*>(static_cast<uintptr_t>(0));
    auto* accumulator = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(EarlySumOff));
    __VEC_SCOPE__ {
        const MaskReg full = pset_b32(PAT_ALL);
        for (uint16_t offset = 0; offset < Rows * Cols; offset += 64) {
            RegTensor<float> sum;
            if constexpr (Append) vlds(sum, accumulator, offset, NORM);
            else vbr(sum, 0.0f);
            #pragma unroll
            for (uint16_t peer = 0; peer < Ranks; ++peer) {
                if ((received & (1U << peer)) != 0) {
                    RegTensor<bfloat16_t> packed;
                    RegTensor<float> value;
                    vlds(packed, wire, peer * Rows * Cols + offset, UNPK_B16);
                    vcvt(value, packed, full, PART_EVEN);
                    vadd(sum, sum, value, full, MODE_ZEROING);
                }
            }
            vsts(sum, accumulator, offset, NORM_B32, full);
        }
    }
}

__aicore__ inline unsigned receive(__gm__ bfloat16_t* wire, __gm__ int32_t* flags, const __gm__ int64_t* ctx,
                               int rank, int epoch, int worker, int first, int col)
{
    constexpr uint64_t OneLoop = (1ULL << 21) | 1ULL;
    const int bank = (epoch - 1) & 1;
    auto* local = wire + ((bank * Ranks * PaddedRows + first) * Width + col);
    const int flag_offset = FirstFlagWord + bank * FlagWords;
    const int start = (rank + 1 + (worker & 3)) & (Ranks - 1);
    set_loop1_stride_outtoub((static_cast<uint64_t>(WireRowBytes) << 40) | (Width * sizeof(bfloat16_t)));
    set_loop_size_outtoub((1ULL << 21) | Rows);
    issue(local + rank * PaddedRows * Width, rank);

    constexpr unsigned AllPeers = (1U << Ranks) - 1U;
    const unsigned self = 1U << rank;
    unsigned pending = AllPeers ^ self;
    unsigned consumed = 0;
    while (pending != 0) {
        unsigned ready = 0;
        // Rotate the polling order by lane, keeping the destination slots canonical.
        const unsigned rotated = (pending >> start) | ((pending << (Ranks - start)) & AllPeers);
        for (unsigned scan = rotated; scan != 0; scan &= scan - 1U) {
            const int peer = (start + __builtin_ctz(scan)) & (Ranks - 1);
            auto* flag = reinterpret_cast<__gm__ uint32_t*>(flags + peer * SignalPitch + flag_offset);
            if (static_cast<int32_t>(__builtin_cce_ld_dev(flag, 0)) == epoch) ready |= 1U << peer;
        }
        if (ready == 0) {
            // Give the other lanes and the remote writer time before repeating an empty sweep.
            __asm__ __volatile__(".rept 32\n\tnop\n\t.endr" ::: "memory");
            continue;
        }
        // Match the native acquire handoff: order the observed flags before MTE2.
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID2);
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID2);
        for (unsigned scan = ready; scan != 0; scan &= scan - 1U) {
            const int peer = __builtin_ctz(scan);
            issue(peer_address(local + peer * PaddedRows * Width, ctx, peer), peer);
        }
        pending &= ~ready;
        if (pending != 0) {
            // MTE2 can fetch the next batch while V is reducing this one.
            // Order the previous accumulator update before appending to it.
            if (consumed != 0) {
                set_flag(PIPE_V, PIPE_S, EVENT_ID1);
                wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
            }
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
            if (consumed == 0) reduce_early<false>(self | ready);
            else reduce_early<true>(ready);
            consumed |= self | ready;
        }
    }
    set_loop_size_outtoub(OneLoop);
    return consumed;
}

template <bool Collapse, bool Early>
__aicore__ inline void post_rows(unsigned consumed)
{
    auto* wire = reinterpret_cast<__ubuf__ bfloat16_t*>(static_cast<uintptr_t>(0));
    auto* accumulator = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(EarlySumOff));
    auto* residual = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(ResidualOff));
    auto* post = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(PostOff));
    auto* pre = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(PreOff));
    auto* mix = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(MixOff));
    auto* output = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(OutputOff));
    auto* collapsed = reinterpret_cast<__ubuf__ bfloat16_t*>(static_cast<uintptr_t>(CollapsedOff));
    auto* squares = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(SquaresOff));

    __VEC_SCOPE__ {
        const MaskReg full = pset_b32(PAT_ALL);
        const MaskReg one = pset_b32(PAT_VL1);
        for (uint16_t row = 0; row < Rows; ++row) {
            RegTensor<float> col_sq, hc_sq;
            if constexpr (Collapse) {
                vbr(col_sq, 0.0f);
                vbr(hc_sq, 0.0f);
            }
            for (uint16_t col = 0; col < Cols; col += 64) {
                RegTensor<float> sum, x, r0, r1, r2, r3, combined;
                if constexpr (Early) vlds(sum, accumulator, row * Cols + col, NORM);
                else vbr(sum, 0.0f);
                #pragma unroll
                for (uint16_t peer = 0; peer < Ranks; ++peer) {
                    if (!Early || (consumed & (1U << peer)) == 0) {
                        RegTensor<bfloat16_t> packed;
                        vlds(packed, wire, (peer * Rows + row) * Cols + col, UNPK_B16);
                        vcvt(x, packed, full, PART_EVEN);
                        vadd(sum, sum, x, full, MODE_ZEROING);
                    }
                }
                RegTensor<bfloat16_t> wire_bf16;
                vcvt(wire_bf16, sum, full, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(x, wire_bf16, full, PART_EVEN);
                const int r = row * Streams * Cols + col;
                vlds(r0, residual, r, NORM);
                vlds(r1, residual, r + Cols, NORM);
                vlds(r2, residual, r + 2 * Cols, NORM);
                vlds(r3, residual, r + 3 * Cols, NORM);
                if constexpr (Collapse) vbr(combined, 0.0f);
                #pragma unroll
                for (uint16_t stream = 0; stream < Streams; ++stream) {
                    RegTensor<float> coefficient, value, term;
                    vlds(coefficient, post, row * 8 + stream, BRC_B32);
                    vmul(value, x, coefficient, full, MODE_ZEROING);
                    const int m = row * Streams * Streams + stream;
                    vlds(coefficient, mix, m, BRC_B32);
                    vmula(value, r0, coefficient, full, MODE_ZEROING);
                    vlds(coefficient, mix, m + Streams, BRC_B32);
                    vmula(value, r1, coefficient, full, MODE_ZEROING);
                    vlds(coefficient, mix, m + 2 * Streams, BRC_B32);
                    vmula(value, r2, coefficient, full, MODE_ZEROING);
                    vlds(coefficient, mix, m + 3 * Streams, BRC_B32);
                    vmula(value, r3, coefficient, full, MODE_ZEROING);
                    vsts(value, output, r + stream * Cols, NORM_B32, full);
                    if constexpr (Collapse) {
                        vlds(coefficient, pre, row * 8 + stream, BRC_B32);
                        vmul(term, value, coefficient, full, MODE_ZEROING);
                        vadd(combined, combined, term, full, MODE_ZEROING);
                        vmul(term, value, value, full, MODE_ZEROING);
                        vadd(hc_sq, hc_sq, term, full, MODE_ZEROING);
                    }
                }
                if constexpr (Collapse) {
                    RegTensor<bfloat16_t> narrowed;
                    vcvt(narrowed, combined, full, ROUND_R, RS_DISABLE, PART_EVEN);
                    vsts(narrowed, collapsed, row * Cols + col, PK_B32, full);
                    vcvt(combined, narrowed, full, PART_EVEN);
                    vmul(combined, combined, combined, full, MODE_ZEROING);
                    vadd(col_sq, col_sq, combined, full, MODE_ZEROING);
                }
            }
            if constexpr (Collapse) {
                vcadd(col_sq, col_sq, full, MODE_ZEROING);
                vcadd(hc_sq, hc_sq, full, MODE_ZEROING);
                vsts(col_sq, squares, row * PartialWords, ONEPT_B32, one);
                vsts(hc_sq, squares, row * PartialWords + 1, ONEPT_B32, one);
            }
        }
    }
}

template <bool Collapse>
__aicore__ inline void panels(__gm__ int64_t* args, int first, int col, int rank, int epoch, int worker)
{
    Ub<float, Rows * Streams, Cols> residual;
    Ub<float, Rows, 8, Streams> post, pre;
    Ub<float, Rows, Streams * Streams> comb;
    TASSIGN(residual, ResidualOff);
    TASSIGN(post, PostOff);
    TASSIGN(pre, PreOff);
    TASSIGN(comb, MixOff);
    Gm<float, Rows * Streams, Cols, Width> residual_gm(tensor_data<float>(args, 1) + first * Streams * Width + col);
    Gm<float, Rows, Streams, Streams> post_gm(tensor_data<float>(args, 2) + first * Streams);
    Gm<float, Rows, Streams * Streams, Streams * Streams> comb_gm(tensor_data<float>(args, 3) + first * Streams * Streams);
    Gm<float, Rows, Streams, Streams> pre_gm(tensor_data<float>(args, 4) + first * Streams);
    TLOAD(residual, residual_gm);
    TLOAD(post, post_gm);
    TLOAD(comb, comb_gm);
    if constexpr (Collapse) TLOAD(pre, pre_gm);

    auto* wire_ctx = reinterpret_cast<const __gm__ int64_t*>(args[12]);
    const unsigned consumed = receive(tensor_data<bfloat16_t>(args, 0), tensor_data<int32_t>(args, 5),
                                      wire_ctx, rank, epoch, worker, first, col);

    Ub<float, Rows, PartialWords> squares;
    TASSIGN(squares, SquaresOff);
    if constexpr (Collapse) TEXPANDS(squares, 0.0f);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (consumed != 0) {
        // Fence the FP32 accumulator writes before the final vector read.
        set_flag(PIPE_V, PIPE_S, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
        post_rows<Collapse, true>(consumed);
    } else {
        post_rows<Collapse, false>(0);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

    Ub<float, Rows * Streams, Cols> output;
    TASSIGN(output, OutputOff);
    Gm<float, Rows * Streams, Cols, Width> output_gm(tensor_data<float>(args, 8) + first * Streams * Width + col);
    TSTORE(output_gm, output);
    if constexpr (Collapse) {
        Ub<bfloat16_t, Rows, Cols> collapsed;
        TASSIGN(collapsed, CollapsedOff);
        Gm<bfloat16_t, Rows, Cols, Width> collapsed_gm(tensor_data<bfloat16_t>(args, 6) + first * Width + col);
        Gm<float, Rows, PartialWords, Strips * PartialWords> squares_gm(
            tensor_data<float>(args, 7) + (first * Strips + col / Cols) * PartialWords);
        TSTORE(collapsed_gm, collapsed);
        TSTORE(squares_gm, squares);
    }
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
}
} // namespace pull60_stream

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
    using namespace pull60_stream;
    const int worker = get_block_idx(args);
    const int epoch = static_cast<int32_t>(args[9]);
    const int rank = static_cast<int32_t>(args[10]);
    if (worker >= ReceiveWorkers) {
        auto* signal_ctx = reinterpret_cast<const __gm__ int64_t*>(args[13]);
        publish(tensor_data<int32_t>(args, 5), signal_ctx, rank, epoch, worker - ReceiveWorkers);
        return;
    }
    const int first = worker / Strips * Rows;
    const int col = worker % Strips * Cols;
    if (args[11] != 0) panels<true>(args, first, col, rank, epoch, worker);
    else panels<false>(args, first, col, rank, epoch, worker);
}
