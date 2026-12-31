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

#ifndef MEGA_SYNC_INCLUDED
#define MEGA_SYNC_INCLUDED
// Fine-grained Ascend A5 (dav-c310) FFTS cross-core and intra-cluster ticket primitives.
// Same-type FFTS (mode 0x0, baseCount 0x1) requires no set_ffts_base_addr on A5; AIC (32) and
// AIV (64) have independent 16-flag banks [0..15] that must drain once per generation before reuse.
namespace mega_sync {

constexpr uint16_t AIV1_OFFSET = pto::SYNC_FLAG_ID_MAX;

// Shared AIV FFTS flag IDs used by mega_hc_mesh.hpp across all fused mesh kernels.
constexpr uint16_t AIV_MESH_READY = 0;
constexpr uint16_t AIV_MESH_DONE = 1;
constexpr uint16_t AIV_NORM_DONE = 2;

#if defined(__DAV_CUBE__)
template <uint16_t Flag, pipe_t Pipe = PIPE_FIX>
__aicore__ inline void aic_signal() {
    static_assert(Flag < 16);
    ffts_cross_core_sync(Pipe, pto::getFFTSMsg(0x0, Flag));
}

template <uint16_t Flag, pipe_t Pipe = PIPE_MTE2>
__aicore__ inline void aic_wait() {
    static_assert(Flag < 16);
    wait_flag_dev(Pipe, Flag);
}

// Forward a global AIC FFTS completion to AIV0, AIV1, or both in this cluster.
template <uint16_t AicFlag, int LocalFlag, bool ToLane0 = true, bool ToLane1 = true, pipe_t WaitPipe = PIPE_FIX>
__aicore__ inline void aic_forward_to_aiv() {
    static_assert(AicFlag < 16 && LocalFlag >= 0 && LocalFlag < 16);
    wait_flag_dev(WaitPipe, AicFlag);
    if constexpr (ToLane0)
        set_intra_block(WaitPipe, LocalFlag);
    if constexpr (ToLane1)
        set_intra_block(WaitPipe, LocalFlag + AIV1_OFFSET);
}

template <int LocalFlag, pipe_t WaitPipe = PIPE_MTE2>
__aicore__ inline void aic_wait_aiv0() {
    static_assert(LocalFlag >= 0 && LocalFlag < 16);
    wait_intra_block(WaitPipe, LocalFlag);
}

template <int LocalFlag, pipe_t WaitPipe = PIPE_MTE2>
__aicore__ inline void aic_wait_both() {
    static_assert(LocalFlag >= 0 && LocalFlag < 16);
    wait_intra_block(WaitPipe, LocalFlag);
    wait_intra_block(WaitPipe, LocalFlag + AIV1_OFFSET);
}

template <int LocalFlag, pipe_t Pipe = PIPE_MTE1>
__aicore__ inline void aic_signal_both() {
    static_assert(LocalFlag >= 0 && LocalFlag < 16);
    set_intra_block(Pipe, LocalFlag);
    set_intra_block(Pipe, LocalFlag + AIV1_OFFSET);
}

template <int Base, class T>
__aicore__ inline void load_hc_row_scales(__gm__ T* scales) {
    // Eight rows of 80 scale pairs in GM, sixteen-row MX_A_ZZ pitch in L1.
    constexpr uint64_t pairs = 5120 / 64;
    set_mte2_nz_para((pairs << 48) | (pairs << 32) | (1ULL << 16) | 1);
    pto::A5LoadOp<>::template TLoadCubeInstr<pto::Layout::DN>(
        reinterpret_cast<__cbuf__ uint16_t*>(Base),
        reinterpret_cast<__gm__ uint16_t*>(scales), 160, pairs, 8, 1280);
}
#endif

#if defined(__DAV_VEC__)
__aicore__ inline void refresh_peers(int64_t handle, int rank, int peer) {
    auto ctx = reinterpret_cast<__gm__ int64_t*>(handle);
    dcci(ctx, cache_line_t::SINGLE_CACHE_LINE);
    dcci(ctx + 2 + rank, cache_line_t::SINGLE_CACHE_LINE);
    dcci(ctx + 2 + peer, cache_line_t::SINGLE_CACHE_LINE);
}

__aicore__ inline void refresh_all_peers(int64_t handle) {
    auto ctx = reinterpret_cast<__gm__ int64_t*>(handle);
    dcci(ctx, cache_line_t::SINGLE_CACHE_LINE);
    dcci(ctx + 8, cache_line_t::SINGLE_CACHE_LINE);
}

template <class T>
__aicore__ inline __gm__ T* peer_address(__gm__ T* local, int64_t handle, int peer) {
    auto ctx = reinterpret_cast<__gm__ int64_t*>(handle);
    int self = static_cast<int>(ctx[0]);
    int64_t delta = ctx[2 + peer] - ctx[2 + self];
    return local + delta / static_cast<int64_t>(sizeof(T));
}

template <uint16_t Flag, pipe_t Pipe = PIPE_MTE3>
__aicore__ inline void aiv_signal() {
    static_assert(Flag < 16);
    ffts_cross_core_sync(Pipe, pto::getFFTSMsg(0x0, Flag));
}

template <uint16_t Flag, pipe_t Pipe = PIPE_MTE2>
__aicore__ inline void aiv_wait() {
    static_assert(Flag < 16);
    wait_flag_dev(Pipe, Flag);
}

// Order prior scalar stores/waits (PIPE_S + DSB_DDR) ahead of an AIV FFTS signal on PIPE_MTE3.
template <uint16_t Flag, event_t Ev = EVENT_ID7>
__aicore__ inline void aiv_signal_after_scalar() {
    static_assert(Flag < 16);
    dsb(DSB_DDR);
    set_flag(PIPE_S, PIPE_MTE3, Ev);
    wait_flag(PIPE_S, PIPE_MTE3, Ev);
    ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, Flag));
}

// Order prior MTE3 and scalar stores ahead of an AIV FFTS barrier with DDR visibility.
template <uint16_t Flag, event_t Ev = EVENT_ID7>
__aicore__ inline void aiv_barrier_ddr() {
    static_assert(Flag < 16);
    set_flag(PIPE_MTE3, PIPE_S, Ev);
    wait_flag(PIPE_MTE3, PIPE_S, Ev);
    dsb(DSB_DDR);
    set_flag(PIPE_S, PIPE_MTE3, Ev);
    wait_flag(PIPE_S, PIPE_MTE3, Ev);
    ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, Flag));
    wait_flag_dev(PIPE_S, Flag);
    dsb(DSB_DDR);
}

// Non-blocking AIV -> AIC one-way release.
template <uint16_t AivFlag, int LocalFlag, pipe_t Pipe = PIPE_MTE3>
__aicore__ inline void aiv_forward_to_aic(bool forward_to_cube) {
    static_assert(AivFlag < 16 && LocalFlag >= 0 && LocalFlag < 16);
    wait_flag_dev(Pipe, AivFlag);
    if (forward_to_cube)
        set_intra_block(Pipe, LocalFlag);
}

// Scalar-ordered AIV -> AIC one-way release for scalar GM metadata.
template <uint16_t AivFlag, int LocalFlag>
__aicore__ inline void aiv_forward_to_aic_scalar(bool forward_to_cube) {
    static_assert(AivFlag < 16 && LocalFlag >= 0 && LocalFlag < 16);
    wait_flag_dev(PIPE_S, AivFlag);
    dsb(DSB_DDR);
    if (forward_to_cube)
        set_intra_block(PIPE_S, LocalFlag);
}

template <event_t Ev = EVENT_ID7>
__aicore__ inline void drain_mte3() {
    set_flag(PIPE_MTE3, PIPE_V, Ev);
    wait_flag(PIPE_MTE3, PIPE_V, Ev);
    set_flag(PIPE_MTE3, PIPE_MTE2, Ev);
    wait_flag(PIPE_MTE3, PIPE_MTE2, Ev);
}

template <class T, int R, int C, int Pitch = C, class TileT>
__aicore__ inline void load_vec(TileT& tile, int addr, __gm__ T* ptr) {
    pto::TASSIGN(tile, addr);
    pto::GlobalTensor<T, pto::Shape<1, 1, 1, R, C>, pto::Stride<R * Pitch, R * Pitch, R * Pitch, Pitch, 1>> gm(ptr);
    pto::TLOAD(tile, gm);
}

template <class T, int R, int C, int Pitch = C, class TileT>
__aicore__ inline void store_vec(__gm__ T* ptr, TileT& tile) {
    pto::GlobalTensor<T, pto::Shape<1, 1, 1, R, C>, pto::Stride<R * Pitch, R * Pitch, R * Pitch, Pitch, 1>> gm(ptr);
    pto::TSTORE(gm, tile);
}

__aicore__ inline void loaded() {
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
}

__aicore__ inline void computed() {
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
}

// Use uncached scalar reads for a single peer stamp or counter. Its
// producer orders payload before signal. Callers order subsequent DMA
// after the acquire and own the reset for an equality stamp.
template <bool Exact>
__aicore__ inline void wait_peer(__gm__ int32_t* signal, int32_t value) {
    for (unsigned attempt = 0; ; ++attempt) {
        const int32_t seen = ld_dev(signal, 0);
        if (Exact ? seen == value : seen >= value)
            return;
        if (attempt == 100000000)
            trap();
    }
}

// 60-AIV one-hop TP8 BF16 mesh all-gather into bank laneRow (4 groups x (7 send + 7 wait + 1 local)).
template <uint16_t MeshReadyFlag, bool CachedPeers = false>
__aicore__ inline void one_hop_mesh_exchange(int v, int rank, int epoch, int64_t win_ctx,
                                             __gm__ bfloat16_t* partial_base, __gm__ bfloat16_t* window,
                                             __gm__ int32_t* signals) {
    using BF = bfloat16_t;
    constexpr int D = 5120;
    constexpr int STAMP_ROW = 8;
    constexpr int STAMP_UB = 24576;
    using MeshRow2 = pto::GlobalTensor<BF, pto::Shape<1, 1, 1, 2, D>, pto::Stride<2 * D, 2 * D, 2 * D, D, 1>>;
    using MeshStamp = pto::GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 8>, pto::Stride<8, 8, 8, 8, 1>>;
    using MeshSignal = pto::GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<32, 32, 32, 32, 1>>;
    const int bank = (epoch - 1) & 1;
    const int laneRow = bank * 128;

    if (v < 60) {
        const int group = v / 15;
        const int strip = v % 15;
        const int send_start = group * 2;
        const int signalOffset = (bank * 4 + group) * 32;
        auto partial = partial_base + send_start * D;
        if (strip < 7) {
            pto::Tile<pto::TileType::Vec, int32_t, 1, 8> stamp;
            pto::TASSIGN(stamp, STAMP_UB);
            pto::TEXPANDS(stamp, epoch);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            const int peer = strip >= rank ? strip + 1 : strip;
            if constexpr (!CachedPeers) {
                refresh_peers(win_ctx, rank, peer);
                dsb(DSB_DDR);
            }
            pto::Tile<pto::TileType::Vec, BF, 2, D> stage;
            pto::TASSIGN(stage, 0);
            MeshRow2 src(partial);
            pto::TLOAD(stage, src);
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            const int myRow = laneRow + rank * 16 + send_start;
            auto row = peer_address(window, win_ctx, peer) + myRow * D;
            MeshRow2 dst(row);
            auto completion = reinterpret_cast<__gm__ int32_t*>(row + STAMP_ROW * D);
            wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            pto::TSTORE(dst, stage);
            set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
            dsb(DSB_DDR);
            set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
            MeshStamp sdst(completion);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            pto::TSTORE(sdst, stamp);
            aiv_signal<MeshReadyFlag>();
            drain_mte3<EVENT_ID7>();
        } else if (strip < 14) {
            const int index = strip - 7;
            const int peer = index >= rank ? index + 1 : index;
            const int row = laneRow + peer * 16 + STAMP_ROW + send_start;
            auto flag = reinterpret_cast<__gm__ int32_t*>(window + row * D);
            wait_peer<true>(flag, epoch);
            dsb(DSB_DDR);
            st_dev(uint32_t{0}, reinterpret_cast<__gm__ uint32_t*>(flag), 0);
            aiv_signal_after_scalar<MeshReadyFlag, EVENT_ID6>();
        } else {
            const int myRow = laneRow + rank * 16 + send_start;
            pto::Tile<pto::TileType::Vec, BF, 2, D> stage;
            pto::TASSIGN(stage, 0);
            MeshRow2 src(partial);
            MeshRow2 dst(window + myRow * D);
            pto::TLOAD(stage, src);
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            pto::TSTORE(dst, stage);
            set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
            dsb(DSB_DDR);
            MeshSignal progress(signals + signalOffset);
            pto::comm::TNOTIFY(progress, 7, pto::comm::NotifyOp::AtomicAdd);
            aiv_signal_after_scalar<MeshReadyFlag, EVENT_ID6>();
            drain_mte3<EVENT_ID7>();
        }
    } else {
        aiv_signal<MeshReadyFlag>();
    }
    aiv_wait<MeshReadyFlag, PIPE_S>();
    dsb(DSB_DDR);
    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID5);
    wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID5);
}
#endif

} // namespace mega_sync

#if defined(__DAV_VEC__)
namespace pto {
// Fold 32 [global ID, score bits] winner pairs, preserving the lowest ID on equal scores.
template <class Pairs, class Result>
__tf__ PTO_INTERNAL OP_NAME(TROWARGMAX) OP_TYPE(reduce)
void foldWinnerPairsVF(typename Result::TileDType __out__ result, typename Pairs::TileDType __in__ pairs) {
    auto src = (__ubuf__ uint32_t*)__cce_get_tile_ptr(pairs);
    auto dst = (__ubuf__ uint32_t*)__cce_get_tile_ptr(result);
    __VEC_SCOPE__ {
        const auto live = pset_b32(PAT_VL32);
        const auto one = pset_b32(PAT_VL1);
        vector_u32 offsets, ids, winner;
        vector_f32 scores, peak, level;
        MaskReg ties;
        vci((vector_s32&)offsets, 0, INC_ORDER);
        vshls(offsets, offsets, 1, live, MODE_ZEROING);
        vgather2(ids, src, offsets, live);
        vgather2((vector_u32&)scores, src + 1, offsets, live);
        vcmax(peak, scores, live, MODE_ZEROING);
        vdup(level, peak, live, POS_LOWEST, MODE_ZEROING);
        vcmp_eq(ties, scores, level, live);
        vcmin(winner, ids, ties, MODE_ZEROING);
        vsts(winner, dst, 0, ONEPT_B32, one);
        vsts((vector_u32&)peak, dst, 1, ONEPT_B32, one);
    }
}
} // namespace pto
#endif
#endif

#if !defined(MEGA_SYNC_ONLY) && !defined(MEGA_TP8_VOCAB_INCLUDED)
#define MEGA_TP8_VOCAB_INCLUDED
#include "tensor.h"
#include "intrinsic.h"

namespace {
using Args = __gm__ int64_t*;
template <class T> __aicore__ inline __gm__ T* tensor_data(Args args, int arg) {
    auto tensor = reinterpret_cast<__gm__ Tensor*>(args[arg]);
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

template <class T>
__aicore__ inline void flush_line(__gm__ T* ptr) {
    dcci((__gm__ void*)ptr, cache_line_t::SINGLE_CACHE_LINE);
}

template <class T>
__aicore__ inline T fresh(__gm__ T* ptr) {
    flush_line(ptr);
    return *reinterpret_cast<volatile __gm__ T*>(ptr);
}

using namespace pto;
using BF = bfloat16_t;
constexpr int VOCAB = 129280;
constexpr int TP = 8;
constexpr int SHARD_SIZE = VOCAB / TP;
constexpr int SAMPLE_TILE = 256;
constexpr int BLOCKS = VOCAB / SAMPLE_TILE;
constexpr int NORM_TILE = 808;
constexpr int LANES = 8;
constexpr int SUBS = SHARD_SIZE / 32;
constexpr int MASS_STRIDE = 128;
constexpr int MASS_PAYLOAD = 80;
constexpr float EPS = 1.0e-5f;
static_assert(BLOCKS == 505 && SUBS == 505 && TP == LANES && VOCAB == 20 * LANES * NORM_TILE);

template <class T, int R, int C>
using ND = GlobalTensor<T, Shape<1, 1, 1, R, C>, pto::Stride<R * C, R * C, R * C, C, 1>>;
template <class T, int R, int C>
using Vec = Tile<TileType::Vec, T, R, C>;
template <int N>
using Row = Vec<float, 1, N>;

__aicore__ inline void fence() {
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
}

__aicore__ inline bool filtered(float temp, int k, float p) {
    return temp >= EPS && ((k > 0 && k < VOCAB) || (p > 0.0f && p < 1.0f));
}

} // namespace

#if defined(__DAV_VEC__)
namespace pto {
// Track the earliest maximum of scores (or base + prod when AddProd=true) per lane, minimizing global ID on ties.
template <bool AddProd, class Scores, class Prod, class Result>
__tf__ PTO_INTERNAL OP_NAME(TROWARGMAX) OP_TYPE(reduce)
void firstMaxImplVF(typename Result::TileDType __out__ result, typename Scores::TileDType __in__ scores,
                    typename Prod::TileDType __in__ prod_arg, int width, int base) {
    auto values = (__ubuf__ float*)__cce_get_tile_ptr(scores);
    auto pv = (__ubuf__ float*)__cce_get_tile_ptr(prod_arg);
    auto out = (__ubuf__ uint32_t*)__cce_get_tile_ptr(result);
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        auto one = pset_b32(PAT_VL1);
        vector_f32 best, peak, level;
        vector_s32 ids, winner, first;
        if constexpr (AddProd) {
            vector_f32 b0, p0;
            vlds(b0, values, 0, NORM);
            vlds(p0, pv, 0, NORM);
            vadd(best, b0, p0, all, MODE_ZEROING);
        } else {
            vlds(best, values, 0, NORM);
        }
        vci(ids, 0, INC_ORDER);
        vci(winner, 0, INC_ORDER);
        const uint16_t chunks = static_cast<uint16_t>((width + 63) / 64);
        for (uint16_t j = 1; j < chunks; ++j) {
            vector_f32 current;
            MaskReg active, improved;
            if constexpr (AddProd) {
                vector_f32 bj, pj;
                vlds(bj, values, j * 64, NORM);
                vlds(pj, pv, j * 64, NORM);
                vadd(current, bj, pj, all, MODE_ZEROING);
            } else {
                vlds(current, values, j * 64, NORM);
            }
            vadds(ids, ids, 64, all, MODE_ZEROING);
            vcmps_lt(active, ids, width, all);
            vcmp_gt(improved, current, best, active);
            vsel(best, current, best, improved);
            vsel(winner, ids, winner, improved);
        }
        vcmax(peak, best, all, MODE_ZEROING);
        vdup(level, peak, all, POS_LOWEST, MODE_ZEROING);
        MaskReg equal;
        vcmp_eq(equal, best, level, all);
        vcmin(first, winner, equal, MODE_ZEROING);
        vadds(first, first, base, one, MODE_ZEROING);
        vsts((vector_u32&)peak, out, 0, ONEPT_B32, one);
        vsts((vector_u32&)first, out, 1, ONEPT_B32, one);
    }
}

template <class Scores, class Result>
__aicore__ inline void firstMaxVF(typename Result::TileDType result, typename Scores::TileDType scores,
                                  int width, int base) {
    firstMaxImplVF<false, Scores, Scores, Result>(result, scores, scores, width, base);
}

// Each live lane adds the eight 32-element reductions of one complete block.
template <class Parts, class Masses>
__tf__ PTO_INTERNAL OP_NAME(TADD) OP_TYPE(element_wise)
void blockSumsVF(typename Masses::TileDType __out__ masses, typename Parts::TileDType __in__ parts,
                 int begin, uint32_t count) {
    auto src = (__ubuf__ float*)__cce_get_tile_ptr(parts);
    auto dst = (__ubuf__ float*)__cce_get_tile_ptr(masses);
    __VEC_SCOPE__ {
        auto live = CreatePredicate<float>(count);
        vector_u32 lane, offsets;
        vector_f32 sums, term;
        vci((vector_s32&)lane, 0, INC_ORDER);
        vshls(offsets, lane, 3, live, MODE_ZEROING);
        vbr(sums, 0.0f);
        for (uint16_t i = 0; i < 8; ++i) {
            vgather2(term, src + begin + i, offsets, live);
            vadd(sums, sums, term, live, MODE_ZEROING);
        }
        vadds(offsets, lane, (uint32_t)begin, live, MODE_ZEROING);
        vscatter(sums, dst, offsets, live);
    }
}

// Scatter complete blocks and reduce the seven shard boundaries in parallel.
template <class Slots, class Masses>
__tf__ PTO_INTERNAL OP_NAME(TGATHER) OP_TYPE(element_wise)
void unpackMassesVF(typename Masses::TileDType __out__ masses, typename Slots::TileDType __in__ slots) {
    auto src = (__ubuf__ float*)__cce_get_tile_ptr(slots);
    auto dst = (__ubuf__ float*)__cce_get_tile_ptr(masses);
    __VEC_SCOPE__ {
        vector_u32 lane, offsets;
        vector_f32 values;
        vci((vector_s32&)lane, 0, INC_ORDER);
        for (uint16_t r = 0; r < static_cast<uint16_t>(TP); ++r) {
            uint32_t begin = r * SUBS;
            uint32_t first = (begin + 7) / 8;
            uint32_t count = (begin + SUBS) / 8 - first;
            auto live = CreatePredicate<float>(count);
            vadds(offsets, lane, r * MASS_STRIDE + first * 8 - begin, live, MODE_ZEROING);
            vgather2(values, src, offsets, live);
            vadds(offsets, lane, first, live, MODE_ZEROING);
            vscatter(values, dst, offsets, live);
        }
        // Rank r begins r terms into block 63*r. Its predecessor
        // stores the left terms at offset 63 for r=1 and 71-r otherwise.
        static_assert(SUBS == 505 && MASS_STRIDE == 128 && TP == 8);
        uint32_t edges = TP - 1;
        auto live = CreatePredicate<float>(edges);
        vector_s32 index, stride, prev, next, pos;
        vector_f32 carry, term;
        vci(index, 0, INC_ORDER);
        vmuls(stride, index, 127, live, MODE_ZEROING);
        vadds(prev, stride, 70, live, MODE_ZEROING);
        vadds(next, stride, 127, live, MODE_ZEROING);
        vector_s32 first;
        vbr(first, 63);
        vsel(prev, first, prev, pset_b32(PAT_VL1));
        vbr(carry, 0.0f);
#pragma unroll
        for (uint16_t i = 0; i < 8; ++i) {
            MaskReg right;
            vcmps_lt(right, index, static_cast<int32_t>(i), live);
            vsel(pos, next, prev, right);
            vgather2(term, src + i, (vector_u32&)pos, live);
            vadd(carry, carry, term, live, MODE_ZEROING);
        }
        vmuls(pos, index, 63, live, MODE_ZEROING);
        vadds(pos, pos, 63, live, MODE_ZEROING);
        vscatter(carry, dst, (vector_u32&)pos, live);
    }
}

// Find the first group whose ordered cumulative mass exceeds the draw.
template <class Prefix, class Index>
__tf__ PTO_INTERNAL OP_NAME(TROWMIN) OP_TYPE(reduce)
void firstGroupVF(typename Index::TileDType __out__ result, typename Prefix::TileDType __in__ prefix,
                  float threshold) {
    auto src = (__ubuf__ float*)__cce_get_tile_ptr(prefix);
    auto dst = (__ubuf__ int32_t*)__cce_get_tile_ptr(result);
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        vector_f32 ends;
        vector_s32 ids, missing, first;
        MaskReg above;
        vlds(ends, src, 0, NORM);
        vci(ids, 0, INC_ORDER);
        vbr(missing, 64);
        vcmps_gt(above, ends, threshold, all);
        vsel(ids, ids, missing, above);
        vcmin(first, ids, all, MODE_ZEROING);
        vsts(first, dst, 0, ONEPT_B32, pset_b32(PAT_VL1));
    }
}
} // namespace pto

namespace {
// Fine-grained AIV FFTS barrier with DDR ordering (no pipe_barrier(PIPE_ALL) stall).
__aicore__ inline void sync_vec() {
    mega_sync::aiv_barrier_ddr<pto::SYNC_AIV_ONLY_ALL>();
}

using mega_sync::peer_address;
using mega_sync::loaded;
using mega_sync::computed;

__aicore__ inline void scalar_ready() {
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
}

__aicore__ inline float uniform(uint32_t seed, uint32_t position, uint32_t stream) {
    uint32_t word = seed + position * 65537u + stream;
    word = (word ^ (word >> 16)) * 0x045D9F3Bu;
    word = (word ^ (word >> 16)) * 0x045D9F3Bu;
    int32_t key = static_cast<int32_t>((word ^ (word >> 16)) & 0x7FFFFFFFu);
    return (static_cast<float>(key >> 8) + 0.5f) * (1.0f / 8388608.0f);
}

__aicore__ inline uint64_t pack_pair(float high, uint32_t low) {
    return (uint64_t(__builtin_bit_cast(uint32_t, high)) << 32) | low;
}

__aicore__ inline float high_float(uint64_t pair) {
    return __builtin_bit_cast(float, static_cast<uint32_t>(pair >> 32));
}

__aicore__ inline void stores_ready() {
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
}

template <int N>
__aicore__ inline void put(__gm__ float* local, int64_t handle, int peer) {
    ND<float, 1, N> src(local);
    ND<float, 1, N> dst(peer_address(local, handle, peer));
    Row<N> stage;
    TASSIGN(stage, 0);
    pto::comm::TPUT(dst, src, stage);
}

__aicore__ inline void pack_masses(__gm__ float* sub_sums, __gm__ float* payload, int rank) {
    int begin = rank * SUBS;
    int end = begin + SUBS;
    int first = (begin + 7) / 8;
    int last = end / 8;
    int left = first * 8 - begin;
    int full = last - first;
    int right = end - last * 8;
    Row<512> parts;
    Row<MASS_PAYLOAD> packed;
    TASSIGN(parts, 0);
    TASSIGN(packed, 2560);
    ND<float, 1, 512> src(sub_sums);
    TLOAD(parts, src);
    TEXPANDS(packed, 0.0f);
    loaded();
    blockSumsVF<decltype(parts), decltype(packed)>(packed.data(), parts.data(), left, full);
    scalar_ready();
    for (int i = 0; i < left; ++i)
        packed.SetValue(i, parts.GetValue(i));
    for (int i = 0; i < right; ++i)
        packed.SetValue(left + full + i, parts.GetValue(SUBS - right + i));
    ND<float, 1, MASS_PAYLOAD> dst(payload);
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    TSTORE(dst, packed);
}

// Each rank owns 505 runs of 32 weights. Its 80-float payload has a 128-float stride.
__aicore__ inline void reconstruct(__gm__ float* payload, Row<512>& masses) {
    Row<1024> slots;
    TASSIGN(slots, 0);
    TASSIGN(masses, 4096);
    ND<float, 1, 1024> src(payload);
    TLOAD(slots, src);
    loaded();
    unpackMassesVF<decltype(slots), Row<512>>(masses.data(), slots.data());
    scalar_ready();
}

__aicore__ inline int choose_block(Row<512>& masses, float draw, float& local) {
    // Save every eighth prefix without regrouping the FP32 additions.
    Row<64> prefix;
    Vec<int32_t, 1, 8> group;
    TASSIGN(prefix, 6144);
    TASSIGN(group, 6400);
    float total = 0.0f;
    for (int g = 0; g < BLOCKS / 8; ++g) {
#pragma unroll
        for (int i = 0; i < 8; ++i)
            total = total + masses.GetValue(g * 8 + i);
        prefix.SetValue(g, total);
    }
    total = total + masses.GetValue(BLOCKS - 1);
    prefix.SetValue(63, total);
    float threshold = draw * total;
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    firstGroupVF<decltype(prefix), decltype(group)>(group.data(), prefix.data(), threshold);
    scalar_ready();
    int g = group.GetValue(0);
    if (g < 64) {
        float cumulative = g == 0 ? 0.0f : prefix.GetValue(g - 1);
        for (int b = g * 8; b < BLOCKS && b < g * 8 + 8; ++b) {
            float mass = masses.GetValue(b);
            float next = cumulative + mass;
            if (mass > 0.0f && threshold < next) {
                local = threshold - cumulative;
                return b * SAMPLE_TILE;
            }
            cumulative = next;
        }
    }
    local = total;
    for (int b = BLOCKS - 1; b > 0; --b) {
        if (masses.GetValue(b) > 0.0f)
            return b * SAMPLE_TILE;
    }
    return 0;
}

__aicore__ inline int choose_token(Row<SAMPLE_TILE>& weights, int start, float threshold) {
    float cumulative = 0.0f;
    int last = start;
    for (int i = 0; i < SAMPLE_TILE; ++i) {
        float weight = weights.GetValue(i);
        cumulative = cumulative + weight;
        if (weight > 0.0f) {
            last = start + i;
            if (threshold < cumulative)
                break;
        }
    }
    return last;
}

} // namespace
#endif
#endif
