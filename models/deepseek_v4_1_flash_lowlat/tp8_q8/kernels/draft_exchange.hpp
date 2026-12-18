// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// The K=15360 projection is column sharded. Gather its BF16 results
// once and emit the shared MXFP8 input for all three draft KV layers.
#pragma once
#ifdef PROJECT_DRAFT_CONTEXT
#include "core.hpp"
#ifdef __DAV_CUBE__
#include "dense.hpp"
#else
#define QUERY_CHAIN
#include "mx_rows.hpp"
#undef QUERY_CHAIN
#endif

namespace fast::draft_context {
#ifdef __DAV_CUBE__
// Twenty Cubes project the rank's 640 columns. Each 32-column NZ
// strip is contiguous along K. Stage four weight packets ahead.
template <int Hidden, int Payload> __aicore__ inline void project(args_t a, int id) {
    constexpr int K = 15360, N = 32, Step = 384, Width = 640, Per = 5, Depth = 4;
    constexpr int Sx = 16 * K, Sw = Sx + K / 2, Weight = Sw + K * N / 32;
    constexpr int Chunk = Per * Step * N, Count = K / (Step * Per);
    static_assert(Weight + Depth * Chunk <= 512 * 1024 && K % (Step * Per) == 0);
    if (id >= Width / N)
        return;
    recv2<PIPE_MTE2>(3);
    const int panel = (int)a[Payload + 3] * (Width / N) + id;
    auto weight = arg(a, Hidden + 1) + panel * K * N;
    SetLoop3Para();
    nd_to_l1<K>(0, arg(a, Payload));
    to_l1(Sx, arg(a, Payload + 1), K / 2);
    to_l1(Sw, arg(a, Hidden + 2) + panel * K * N / 32, K * N / 32);
    for (int j = 0; j < Count + Depth - 1; ++j) {
        if (j < Count) {
            const int slot = j % Depth;
            if (j >= Depth)
                take<PIPE_MTE1, PIPE_MTE2>(slot);
            to_l1(Weight + slot * Chunk, weight + j * Chunk, Chunk, 6);
            signal<PIPE_MTE2, PIPE_MTE1>(slot);
        }
        if (j < Depth - 1)
            continue;
        const int group = j - Depth + 1, page = group % Depth;
        take<PIPE_MTE2, PIPE_MTE1>(page);
        for (int i = 0; i < Per; ++i) {
            const int k = group * Per + i, half = k % 2;
            const int x = half * Step * 16, b = half * Step * N;
            if (k >= 2)
                take<PIPE_M, PIPE_MTE1>(half);
            a_panel<Step>(x, k * Step * 16, Sx + k * Step / 2);
            load_cbuf_to_cb((__cb__ int8_t *)(uint64_t)b,
                            (__cbuf__ int8_t *)(uint64_t)(Weight + page * Chunk + i * Step * N),
                            0, 0, Step / 16, N / 32, Step / 16, N / 16, true);
            load_cbuf_to_cb_mx(b / 16, (__cbuf__ void *)Sw, 0, k * (Step / 64), N / 16, Step / 64,
                               K / 64, Step / 64);
            if (i == Per - 1 && group + Depth < Count)
                signal<PIPE_MTE1, PIPE_MTE2>(page);
            order<PIPE_MTE1, PIPE_M>(half);
            dot<Step, N>(0, x, b, k == 0);
            if (k + 2 < K / Step)
                signal<PIPE_M, PIPE_MTE1>(half);
        }
    }
    order<PIPE_M, PIPE_FIX>();
    dense::store<Width, N>(arg<bfloat16_t>(a, Payload + 2), id);
}
#else
// One lane owns all eight rows of each 64-column stripe and therefore
// writes a complete M16 scale block. FIX may post the vocabulary scores
// at any point in this loop. Leave their first 8 KiB untouched.
template <int Hidden, int Payload> __aicore__ inline void pack(args_t a, int tile, int lane) {
    constexpr int K = 15360, Rows = 8, X = 16384, Y = 18432, Codes = 20480;
    auto ctrl = get_ctrl();
    set_ctrl(sbitset1(ctrl, 60));
    for (int col = 2 * tile + lane; col < K / 64; col += 64) {
        mx::rows(X, arg<bfloat16_t>(a, Hidden), col, K, Rows);
        order<PIPE_MTE2, PIPE_V>();
        mx::run<false>((__ubuf__ bfloat16_t *)X, nullptr, nullptr, nullptr, nullptr, (row)Y,
                       (__ubuf__ uint16_t *)Codes, Rows);
        order<PIPE_V, PIPE_MTE3>();
        to_gm(arg(a, Payload) + col * 64, Y, Rows, 64, K);
        to_gm(arg(a, Payload + 1) + col * 32, Codes, 1, 32, 32);
        if (col + 64 < K / 64)
            order<PIPE_MTE3, PIPE_MTE2>();
    }
    ffts_cross_core_sync(PIPE_MTE3, (15u << 8) | 1u);
    wait_flag_dev(PIPE_MTE3, 15);
    if (tile < 20)
        set_intra_block(PIPE_MTE3, 3);
    pipe_barrier(PIPE_ALL);
    set_ctrl(ctrl);
}
#endif
} // namespace fast::draft_context
#else
#define MX_UPWARD
#define MX_BF16_PEAK
#include "ocp.hpp"
namespace fast::draft_context {
#ifdef __DAV_VEC__
constexpr int D = 5120, Rows = 8, World = 8, N = D / World, Vocab = 129280;
// The seven Markov rows and all selection workspace precede this
// tail. It is unused by the two vocabulary kernels, including on replay.
constexpr int Scratch = 16 * Vocab * 2 - Rows * D * 4;
static_assert(Scratch >= 7 * Vocab * 4 + 8192 * 4 + 8192 + 202 * 24 * 4);
constexpr int Input = 0, Packet = 2048, Valid = 5120, Inbox = 8192, Gain = 32768;
constexpr int Codes = 45056, Payload = 49152, Empty = 57344;
constexpr int Parts = 2, Vectors = D / (64 * Parts);
static_assert(Gain + Vectors * 128 <= Codes && Codes + Vectors * 32 <= Payload);
static_assert(Payload + Vectors * 64 <= Empty && Empty + Vectors * 32 <= 65536);
static_assert(Parts >= 1 && 8 % Parts == 0 && Vectors * 64 * Parts == D);

// Put the phase and its complement beside every BF16 value. Even if
// one word is stale, some required bit is missing from the row's AND.
__aicore__ inline void encode(uint32_t tag) {
    __VEC_SCOPE__ {
        auto full = pset_b32(PAT_ALL);
        vector_u32 label, low;
        vbr(label, tag);
        vbr(low, 65535u);
        for (uint16_t j = 0; j < N / 64; ++j) {
            vector_bf16 src;
            vector_u32 raw;
            vlds(src, (__ubuf__ bfloat16_t *)Input, j * 64, UNPK_B16);
            vand(raw, (vector_u32 &)src, low, full, MODE_ZEROING);
            vor(raw, raw, label, full, MODE_ZEROING);
            vsts(raw, (__ubuf__ uint32_t *)Packet, j * 64, NORM_B32, full);
        }
    }
}

__aicore__ inline void verify(uint32_t tag) {
    __VEC_SCOPE__ {
        auto full = pset_b32(PAT_ALL);
        vector_u32 expected, bits;
        vbr(expected, tag);
        bits = expected;
        for (uint16_t j = 0; j < D / 64; ++j) {
            vector_u32 word;
            vlds(word, (__ubuf__ uint32_t *)Inbox, j * 64, NORM);
            vand(bits, bits, word, full, MODE_ZEROING);
        }
        vxor(bits, bits, expected, full, MODE_ZEROING);
        vshrs(bits, bits, (uint16_t)16, full, MODE_ZEROING);
        vector_s32 failed;
        vcmax(failed, (vector_s32 &)bits, full, MODE_ZEROING);
        vsts((vector_u32 &)failed, (__ubuf__ uint32_t *)Valid, 0, ONEPT_B32, pset_b32(PAT_VL1));
    }
}

// Preserve the 4096-column fold. Only the first sixteen 64-column
// vectors have a second term. Read the same copy whose tags matched.
__aicore__ inline void normalize(int begin) {
    __VEC_SCOPE__ {
        auto full = pset_b32(PAT_ALL);
        vector_s32 row_ids, packed_rows;
        vci(row_ids, 0, INC_ORDER);
        vector_f32 sums, variance, one, tmp, other;
        vbr(sums, 0.f);
        vbr(one, 1.f);
        for (uint16_t j = 0; j < 64; ++j) {
            vector_u32 src;
            vector_f32 value;
            vlds(src, (__ubuf__ uint32_t *)Inbox, j * 64, NORM);
            vcvt(value, (vector_bf16 &)src, full, PART_EVEN);
            vmul(value, value, value, full, MODE_ZEROING);
            if (j < 16) {
                vector_f32 end;
                vlds(src, (__ubuf__ uint32_t *)Inbox, 4096 + j * 64, NORM);
                vcvt(end, (vector_bf16 &)src, full, PART_EVEN);
                vmul(end, end, end, full, MODE_ZEROING);
                vadd(value, value, end, full, MODE_ZEROING);
            }
            vcadd(tmp, value, full, MODE_ZEROING);
            vdup(other, tmp, full, POS_LOWEST, MODE_ZEROING);
            MaskReg select;
            vcmps_eq(select, row_ids, int32_t(j), full);
            vsel(sums, other, sums, select);
        }
        vcadd(tmp, sums, full, MODE_ZEROING);
        vdup(variance, tmp, full, POS_LOWEST, MODE_ZEROING);
        vmuls(variance, variance, 1.f / D, full, MODE_ZEROING);
        vadds(variance, variance, 1.e-20f, full, MODE_ZEROING);
        vector_f32 recip, inv, root, correction, error, scale;
        vdiv(recip, one, variance, full, MODE_ZEROING);
        vsqrt(root, recip, full, MODE_ZEROING);
        vmuls(tmp, variance, -.5f, full, MODE_ZEROING);
        vmul(tmp, tmp, root, full, MODE_ZEROING);
        vbr(scale, 1.5f);
        vmula(scale, tmp, root, full);
        vmul(inv, root, scale, full, MODE_ZEROING);
        vmuls(tmp, variance, -1.f, full, MODE_ZEROING);
        correction = one;
        vmula(correction, tmp, recip, full);
        vmuls(other, inv, -1.f, full, MODE_ZEROING);
        error = recip;
        vmula(error, other, inv, full);
        vmula(correction, variance, error, full);
        vmul(correction, correction, inv, full, MODE_ZEROING);
        vbr(scale, .5f);
        vmula(inv, correction, scale, full);
        MaskReg inf;
        vcmps_eq(inf, (vector_u32 &)variance, 2139095040U, full);
        vbr(other, 0.f);
        vsel(inv, other, inv, inf);

        vector_u8 zero;
        vbr(zero, (uint8_t)0);
        vbr(row_ids, 0);
        vbr(packed_rows, 0);
        for (uint16_t j = 0; j < (Vectors + 7) / 8; ++j)
            vsts(zero, (row)Empty, j * 256, NORM_B8, pset_b8(PAT_ALL));
        for (uint16_t j = 0; j < Vectors; ++j) {
            vector_u32 word;
            vector_bf16 gamma, rounded;
            vector_f32 value, gain;
            vlds(word, (__ubuf__ uint32_t *)Inbox, begin + j * 64, NORM);
            vcvt(value, (vector_bf16 &)word, full, PART_EVEN);
            vlds(gamma, (__ubuf__ bfloat16_t *)Gain, j * 64, UNPK_B16);
            vcvt(gain, gamma, full, PART_EVEN);
            vmul(value, value, inv, full, MODE_ZEROING);
            vmul(value, value, gain, full, MODE_ZEROING);
            vcvt(rounded, value, full, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(value, rounded, full, PART_EVEN);
            QUANT_GROUPS(value, (row)Payload, j, 0, true)
            vsts((vector_u32 &)packed_rows, (__ubuf__ uint32_t *)Codes, j * 8, ONEPT_B32, pset_b32(PAT_VL1));
        }
    }
}

__aicore__ inline void execute(args_t a) {
    const int worker = get_block_idx(a), rank = int(a[6]);
    constexpr int Senders = Parts;
    static_assert(World % Senders == 0);
    const int token = worker / Senders, dest = worker % Senders;
    const int slice = dest * Vectors, col = slice * 64;
    const auto ctx = (__gm__ uint64_t *)a[8];
    auto bank = arg(a, 2) + Scratch + token * D * 4;
    to_ub(Input, arg(a, 0) + token * N * 2, N * 2);
    const uint32_t phase = uint32_t(a[7]);
    const uint32_t tag = (phase << 16) | ((phase ^ 255u) << 24);
    order<PIPE_MTE2, PIPE_V>();
    encode(tag);
    order<PIPE_V, PIPE_MTE3>();
    // Distribute each token over a fixed subset of the Vector lanes.
    // The remaining lanes can handle acceptance and the query rows.
    const auto offset = (uint64_t)bank - ctx[2 + rank] + rank * N * 4;
#pragma unroll
    for (int j = 0; j < World; j += Senders) {
        int peer = (rank + dest + j) % World;
        to_gm((bytes)(offset + ctx[2 + peer]), Packet, 1, N * 4, N * 4);
    }
    to_ub(Gain, arg(a, 1) + col * 2, Vectors * 128);
    const auto t0 = get_sys_cnt();
    for (;;) {
        to_ub(Inbox, bank, D * 4);
        order<PIPE_MTE2, PIPE_V>(3);
        verify(tag);
        order<PIPE_V, PIPE_S>(3);
        if (!*((volatile __ubuf__ uint32_t *)Valid))
            break;
        if (get_sys_cnt() - t0 > 10000000u) {
            st_dev(0x80000000u, arg<uint32_t>(a, 3), 0);
            dsb(DSB_DDR);
            return;
        }
        order<PIPE_S, PIPE_MTE2>(3);
    }
    normalize(col);
    order<PIPE_V, PIPE_MTE3>();
    to_gm(arg(a, 4) + token * D + col, Payload, 1, Vectors * 64, Vectors * 64);
    auto scales = arg(a, 5) + slice * 32;
    copy_ubuf_to_gm_align_v2(scales + token * 2, (row)Codes, 0, Vectors, 2, 0, 32, 32);
    if (!token)
        copy_ubuf_to_gm_align_v2(scales + 16, (row)Empty, 0, Vectors, 16, 0, 32, 32);
}
#endif
} // namespace fast::draft_context

extern "C" __aicore__ void kernel_entry(__gm__ int64_t *a) {
    auto ctrl = get_ctrl();
    set_ctrl(sbitset1(ctrl, 60));
    fast::draft_context::execute(a);
    pipe_barrier(PIPE_ALL);
    set_ctrl(ctrl);
}
#endif
