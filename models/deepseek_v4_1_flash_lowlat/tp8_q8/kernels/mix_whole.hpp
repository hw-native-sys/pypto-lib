// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Project four 5120-wide HC residual channels. The K=256 accumulation
// order and the four output partials match hc_linear. Split only the
// independent columns. A smaller stream is used for the last 8 mixers.
#include "core.hpp"
namespace fast::hc {
#ifdef __DAV_CUBE__
constexpr int K = 5120, D = K * 4, L0 = 256;
constexpr int N = 32, Workers = 4;
constexpr int Width = 512, Pitch = Width * (16 + N) * 4, Depth = 3;
static_assert(Depth * Pitch <= 512 * 1024 && 2 * L0 * N * 4 <= 65536);
template <int Col, int Count> __aicore__ inline void partial(args_t args, int split) {
    auto x = arg<uint32_t>(args, 0) + split * K;
    auto mat = arg<uint32_t>(args, 1) + Col * D + split * K;
    auto acc = (__cc__ float *)0;
    SetLoop3Para();
    constexpr int Groups = K / Width;
    for (int g = 0; g < Groups + Depth - 1; g++) {
        if (g < Groups) {
            int page = g % Depth;
            int addr = page * Pitch;
            if (g >= Depth)
                take<PIPE_MTE1, PIPE_MTE2>(page);
            set_mte2_nz_para((16ULL << 32) | (1ULL << 16) | 1);
            copy_gm_to_cbuf_multi_nd2nz((__cbuf__ uint32_t *)(uint64_t)addr, x + g * Width, 0, D * 4, 0, 16,
                                        Width, 0, false);
            set_mte2_nz_para((uint64_t(N) << 32) | (1ULL << 16) | 1);
            copy_gm_to_cbuf_multi_nd2nz((__cbuf__ uint32_t *)(uint64_t)(addr + 16 * Width * 4),
                                        mat + g * Width, 0, D * 4, 0, Count, Width, 0, false);
            signal<PIPE_MTE2, PIPE_MTE1>(page);
        }
        if (g >= Depth - 1) {
            int i = g - (Depth - 1);
            int page = i % Depth;
            int addr = page * Pitch;
            take<PIPE_MTE2, PIPE_MTE1>(page);
#pragma unroll
            for (int p = 0; p < 2; p++) {
                auto a = (__ca__ uint32_t *)(uint64_t)(p * 16 * L0 * 4);
                auto b = (__cb__ uint32_t *)(uint64_t)(p * N * L0 * 4);
                if (i)
                    take<PIPE_M, PIPE_MTE1>(p);
                load_cbuf_to_ca(a, (__cbuf__ uint32_t *)(uint64_t)addr, 0, p * (L0 / 8), 1, L0 / 8, 1, 1,
                                false);
                load_cbuf_to_cb(b, (__cbuf__ uint32_t *)(uint64_t)(addr + 16 * Width * 4), 0, p * (L0 / 8),
                                N / 16, L0 / 8, N / 16, N / 16, false);
                if (p && i + Depth < Groups)
                    signal<PIPE_MTE1, PIPE_MTE2>(page);
                order<PIPE_MTE1, PIPE_M>(p);
                mad(acc, (__ca__ float *)a, (__cb__ float *)b, 16, L0, Count, 0, false, false, i == 0 && !p);
                if (i + 1 < Groups)
                    signal<PIPE_M, PIPE_MTE1>(p);
            }
        }
    }
    order<PIPE_M, PIPE_FIX>();
    constexpr uint64_t shape = (32ULL << 32) | (16ULL << 16) | (uint64_t(Count) << 4);
    copy_matrix_cc_to_gm(arg<float>(args, 2) + split * 16 * 32 + Col, acc, shape, (1ULL << 43) | 16);
}
#endif
} // namespace fast::hc
extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
#ifdef __DAV_CUBE__
    using namespace fast;
    int id = get_block_idx(args);
    auto old = get_ctrl();
    set_ctrl(sbitset1(sbitset1(sbitset0(old, 51), 46), 47));
    hc::partial<0, 24>(args, id);
    pipe_barrier(PIPE_ALL);
    set_ctrl(old);
#endif
}

#ifdef STATIC_LAYER_FRAME
// Four AICs project the four HC residual planes independently. Their
// weights start moving while AIVs are still doing the TP exchange.
// Six 512 x 32 FP32 weights and four 16 x 512 FP32 activation pages
// fill L1 exactly. The accumulator sees the original twenty K=256 MADs.
namespace fast::early_hc {
#ifdef __DAV_CUBE__
constexpr int K = 5120, D = K * 4, Block = 512, W = 32 * Block * 4, X = 16 * Block * 4;
constexpr int NW = 6, NX = 4, Offset = NW * W, Stages = K / Block;
static_assert(Offset + NX * X <= 512 * 1024 && Stages == 10);

__aicore__ inline void load_w(__gm__ uint32_t *m, int group) {
    auto target = (__cbuf__ uint32_t *)(uint64_t)((group % NW) * W);
    set_mte2_nz_para((32ULL << 32) | (1ULL << 16) | 1);
    copy_gm_to_cbuf_multi_nd2nz(target, m + group * Block, 0, D * 4, 0, 24, Block, 0, false);
}
__aicore__ inline void load_x(__gm__ uint32_t *m, int group) {
    auto target = (__cbuf__ uint32_t *)(uint64_t)(Offset + (group % NX) * X);
    set_mte2_nz_para((16ULL << 32) | (1ULL << 16) | 1);
    // The indexed chain feeds eight residual rows to Sinkhorn.
    // Keep the NZ stride and the K256 accumulation order unchanged.
#if !defined(SWA_ENTRY) && !defined(DRAFT_ENTRY)
    constexpr int Rows = 8;
#else
    constexpr int Rows = 16;
#endif
    copy_gm_to_cbuf_multi_nd2nz(target, m + group * Block, 0, D * 4, 0, Rows, Block, 0, false);
    signal<PIPE_MTE2, PIPE_MTE1>(group % NX);
}
__aicore__ inline void project(__gm__ uint32_t *residual, __gm__ uint32_t *weights, __gm__ float *partials,
                               int plane, bool ready = false) {
    auto x = residual + plane * K;
    auto w = weights + plane * K;
    auto acc = (__cc__ float *)0;
    SetLoop3Para();
    if (!ready) {
#pragma unroll
        for (int i = 0; i < NW; ++i)
            load_w(w, i);
        recv2<PIPE_MTE2>(5);
    }
#pragma unroll
    for (int i = 0; i < NX; ++i)
        load_x(x, i);
    for (int g = 0; g < Stages; ++g) {
        int slot = g % NX;
        take<PIPE_MTE2, PIPE_MTE1>(slot);
        auto ap = (__cbuf__ uint32_t *)(uint64_t)(Offset + slot * X);
        auto bp = (__cbuf__ uint32_t *)(uint64_t)((g % NW) * W);
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            auto a = (__ca__ uint32_t *)(uint64_t)(p * 16 * 256 * 4);
            auto b = (__cb__ uint32_t *)(uint64_t)(p * 32 * 256 * 4);
            if (g)
                take<PIPE_M, PIPE_MTE1>(p);
            load_cbuf_to_ca(a, ap, 0, p * 32, 1, 32, 1, 1, false);
            load_cbuf_to_cb(b, bp, 0, p * 32, 2, 32, 2, 2, false);
            if (p && g + NX < Stages)
                signal<PIPE_MTE1, PIPE_MTE2>(slot);
            order<PIPE_MTE1, PIPE_M>(p);
            mad(acc, (__ca__ float *)a, (__cb__ float *)b, 16, 256, 24, 0, false, false, !g && !p);
            if (g + 1 < Stages)
                signal<PIPE_M, PIPE_MTE1>(p);
        }
        if (g + NX < Stages) {
            take<PIPE_MTE1, PIPE_MTE2>(slot);
            load_x(x, g + NX);
            // A release for load_x(g+NW) will be enqueued later on the
            // same MTE2 pipe, so the weight is visible before the MAD.
            if (g + NW < Stages)
                load_w(w, g + NW);
        }
    }
    order<PIPE_M, PIPE_FIX>();
    constexpr uint64_t shape = (32ULL << 32) | (16ULL << 16) | (24ULL << 4);
    copy_matrix_cc_to_gm(partials + plane * 16 * 32, acc, shape, (1ULL << 43) | 16);
}
#endif
} // namespace fast::early_hc
#endif

#ifdef STATIC_LAYER_FRAME
// Fixed B=1 target. A register holds eight independent 4-vectors.
// The 4x4 Sinkhorn matrix stays in four registers for all twenty iterations.
namespace fast::live_hc {
#ifdef __DAV_VEC__
constexpr int Parts = 0, Inv = 4096, Bias = 4224, Scale = 4352, Pre = 4416, Post = 4544, Matrix = 4672;
__aicore__ inline void balance(__ubuf__ uint32_t *parts, __ubuf__ uint32_t *inverse, __ubuf__ uint32_t *bias,
                               __ubuf__ float *scales, __ubuf__ float *pre, __ubuf__ float *post,
                               __ubuf__ uint32_t *matrix) {
    __VEC_SCOPE__ {
        auto p = pset_b32(PAT_VL32);
        vector_s32 index;
        vector_u32 lane, token, col, ix, step, flip1, flip2, cell;
        vci(index, 0, INC_ORDER);
        lane = (vector_u32 &)index;
        vbr(step, 3U);
        vand(col, lane, step, p, MODE_ZEROING);
        vshrs(token, lane, (uint16_t)2, p, MODE_ZEROING);
        vshls(ix, token, (uint16_t)5, p, MODE_ZEROING);
        vadd(ix, ix, col, p, MODE_ZEROING);
        vshls(cell, token, (uint16_t)4, p, MODE_ZEROING);
        vadd(cell, cell, col, p, MODE_ZEROING);
        vbr(step, 1U);
        vxor(flip1, lane, step, p, MODE_ZEROING);
        vbr(step, 2U);
        vxor(flip2, lane, step, p, MODE_ZEROING);
        vector_f32 one, rms, m[4];
        vgather2((vector_u32 &)rms, inverse, token, p);
        vbr(one, 1.f);
#pragma unroll
        for (uint16_t k = 0; k < 6; ++k) {
            vector_f32 v, b, s, other, reduced;
            vgather2((vector_u32 &)v, parts + 4 * k, ix, p);
#pragma unroll
            for (uint16_t j = 1; j < 4; ++j) {
                vgather2((vector_u32 &)other, parts + 256 * j + 4 * k, ix, p);
                vadd(v, v, other, p, MODE_ZEROING);
            }
            vlds(s, scales, k < 2 ? k : 2, BRC_B32);
            vgather2((vector_u32 &)b, bias + 4 * k, col, p);
            vmul(v, v, rms, p, MODE_ZEROING);
            vmul(v, v, s, p, MODE_ZEROING);
            vadd(v, v, b, p, MODE_ZEROING);
            if (k < 2) {
                vmuls(v, v, -1.f, p, MODE_ZEROING);
                vexp(v, v, p, MODE_ZEROING);
                vadds(v, v, 1.f, p, MODE_ZEROING);
                vdiv(v, one, v, p, MODE_ZEROING);
                if (!k) {
                    vadds(v, v, 1.e-6f, p, MODE_ZEROING);
                    vsts(v, pre, 0, NORM_B32, p);
                } else {
                    vmuls(v, v, 2.f, p, MODE_ZEROING);
                    vsts(v, post, 0, NORM_B32, p);
                }
            } else {
                vselr((vector_u32 &)other, (vector_u32 &)v, flip1);
                vmax(reduced, v, other, p, MODE_ZEROING);
                vselr((vector_u32 &)other, (vector_u32 &)reduced, flip2);
                vmax(reduced, reduced, other, p, MODE_ZEROING);
                vsub(v, v, reduced, p, MODE_ZEROING);
                vexp(v, v, p, MODE_ZEROING);
                vselr((vector_u32 &)other, (vector_u32 &)v, flip1);
                vadd(reduced, v, other, p, MODE_ZEROING);
                vselr((vector_u32 &)other, (vector_u32 &)reduced, flip2);
                vadd(reduced, reduced, other, p, MODE_ZEROING);
                vdiv(v, v, reduced, p, MODE_ZEROING);
                vadds(m[k - 2], v, 1.e-6f, p, MODE_ZEROING);
            }
        }
        // Normalize the columns once before the first row update.
        for (uint16_t round = 0; round < 20; ++round) {
            vector_f32 total;
            vadd(total, m[0], m[1], p, MODE_ZEROING);
            vadd(total, total, m[2], p, MODE_ZEROING);
            vadd(total, total, m[3], p, MODE_ZEROING);
            vadds(total, total, 1.e-6f, p, MODE_ZEROING);
#pragma unroll
            for (uint16_t i = 0; i < 4; ++i) {
                vector_f32 other, reduced;
                vdiv(m[i], m[i], total, p, MODE_ZEROING);
                if (round < 19) {
                    vselr((vector_u32 &)other, (vector_u32 &)m[i], flip1);
                    vadd(reduced, m[i], other, p, MODE_ZEROING);
                    vselr((vector_u32 &)other, (vector_u32 &)reduced, flip2);
                    vadd(reduced, reduced, other, p, MODE_ZEROING);
                    vadds(reduced, reduced, 1.e-6f, p, MODE_ZEROING);
                    vdiv(m[i], m[i], reduced, p, MODE_ZEROING);
                }
            }
        }
#pragma unroll
        for (uint16_t i = 0; i < 4; ++i)
            vscatter((vector_u32 &)m[i], matrix + 4 * i, cell, p);
    }
}

__aicore__ inline void run(args_t args) {
    copy_gm_to_ubuf_align_v2((row)Parts, (bytes)arg<float>(args, 0), 0, 4, 1024, 0, 0, false, 0, 2048, 1024);
    to_ub(Inv, (bytes)arg<float>(args, 1), 32);
    to_ub(Bias, (bytes)arg<float>(args, 2), 96);
    to_ub(Scale, (bytes)arg<float>(args, 3), 12);
    order<PIPE_MTE2, PIPE_V>();
    balance((__ubuf__ uint32_t *)Parts, (__ubuf__ uint32_t *)Inv, (__ubuf__ uint32_t *)Bias,
            (__ubuf__ float *)Scale, (__ubuf__ float *)Pre, (__ubuf__ float *)Post,
            (__ubuf__ uint32_t *)Matrix);
    order<PIPE_V, PIPE_MTE3>();
    to_gm((bytes)arg<float>(args, 4), Pre, 1, 128, 128);
    to_gm((bytes)arg<float>(args, 5), Post, 1, 128, 128);
    to_gm((bytes)arg<float>(args, 6), Matrix, 1, 512, 512);
    pipe_barrier(PIPE_ALL);
}
#endif
} // namespace fast::live_hc
#endif
