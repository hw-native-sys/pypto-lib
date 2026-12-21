// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include "core.hpp"
#include "ocp.hpp"

namespace fast::dense {
constexpr int D = 5120, H = 4096, Q = 1280, O = 1024, KV = 512;
constexpr int Result = 0, Out = 8192, Stat = 12288, Cos = 16384, Sin = 17408;
#ifdef __DAV_CUBE__
#ifdef CHAIN_O
constexpr int StageB = 340 * 1024, StageScale = StageB + O * 160;
static_assert(StageScale + O * 160 / 32 <= 512 * 1024);
__aicore__ inline void cache_b(bytes w, bytes s, int col) {
    to_l1(StageScale, s + col * O * 160 / 32, O * 160 / 32);
    to_l1(StageB, w + col * O * 160, O * 160, 6);
}
#endif
// The packed checkpoint stores contiguous NZ column panels, including the
// corresponding MX scales. One complete reduction fits in L1. Keep A in
// the same NZ layout for all panels, pipelining the two L0 fragments.
template <int K, int N, int Step, int ImmutableHint = 6>
__aicore__ inline void project(bytes x, bytes sx, bytes w, bytes sw, int col
#ifdef CHAIN_O
                               ,
                               bytes next, bytes factor
#endif
) {
    constexpr int X = 0, Sx = 16 * K, Sw = Sx + K / 2, Weight = Sw + N * K / 32;
    static_assert(Weight + N * K <= 512 * 1024 && N * Step <= 32768 && K % Step == 0);
    SetLoop3Para();
    set_mte2_nz_para((16ULL << 32) | (1ULL << 16) | 1);
    copy_gm_to_cbuf_multi_nd2nz((block)X, x, 0, K, 0, 8, K, 0, false);
    to_l1(Sx, sx, K / 2);
    to_l1(Sw, sw + col * (K * N / 32), K * N / 32);
    constexpr int steps = K / Step;
    // All the packets can land in disjoint parts of L1. Submit the loads
    // up front, then consume the NZ panels as they arrive.
    constexpr int group = steps % 2 == 0 ? 2 : 1, span = group * Step;
    static_assert(steps / group <= 8);
#pragma unroll
    for (int i = 0; i < steps / group; i++) {
        auto dest = (block)(uint64_t)(Weight + i * span * N);
        copy_gm_to_cbuf_align_v2(dest, w + col * (K * N) + i * span * 32, 0, N / 32, span * 32, 0, 0, false,
                                 ImmutableHint, K * 32, span * 32);
        signal<PIPE_MTE2, PIPE_MTE1>(i);
    }
#ifdef CHAIN_O
    // A can consume all the loaded panels while the independent B panel
    // lands at the far end of L1. All B consumers join after A is quantized.
    static_assert(Weight + K * N <= StageB && K == H);
    cache_b(next, factor, col);
#endif
    for (int i = 0; i < steps; ++i) {
        int p = i & 1;
        int a = p * Step * 16, b = p * Step * N;
        if (i >= 2)
            take<PIPE_M, PIPE_MTE1>(p);
        if (i % group == 0)
            take<PIPE_MTE2, PIPE_MTE1>(i / group);
        a_panel<Step>(a, X + i * Step * 16, Sx + i * (Step / 2));
        load_cbuf_to_cb((__cb__ int8_t *)(uint64_t)b,
                        (__cbuf__ int8_t *)(uint64_t)(Weight + (i / group) * span * N),
                        (i % group) * (Step / 16), 0, Step / 16, N / 32, span / 16, N / 16, true);
        load_cbuf_to_cb_mx(b / 16, (__cbuf__ void *)Sw, 0, i * (Step / 64), N / 16, Step / 64, K / 64,
                           Step / 64);
        order<PIPE_MTE1, PIPE_M>(p);
        dot<Step, N>(0, a, b, !i);
        if (i + 2 < steps)
            signal<PIPE_M, PIPE_MTE1>(p);
    }
    order<PIPE_M, PIPE_FIX>();
}
template <int Width, int N> __aicore__ inline void store(__gm__ bfloat16_t *dst, int col) {
    constexpr uint64_t shape = (uint64_t(Width) << 32) | (8ULL << 16) | (uint64_t(N) << 4);
    constexpr uint64_t mode = (uint64_t)QuantMode_t::F322BF16;
    constexpr uint64_t ctrl = (1ULL << 43) | ((mode & 31) << 34) | (((mode >> 5) & 1) << 29) | 16;
    copy_matrix_cc_to_gm(dst + col * N, (__cc__ float *)0, shape, ctrl);
}
template <int N> __aicore__ inline void post() {
    give_result<N, 8>(Result, 0);
    send2<PIPE_FIX>(1);
    recv2<PIPE_S>(2);
}
#endif
#ifdef __DAV_VEC__
__aicore__ inline void round64(__ubuf__ float *result, __ubuf__ uint16_t *values, __ubuf__ float *stats) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        auto one = pset_b32(PAT_VL1);
        for (uint16_t i = 0; i < 4; ++i) {
            vector_f32 v, t, r;
            vector_bf16 b;
            vlds(v, result, i * 64, NORM);
            vcvt(b, v, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts((vector_u16 &)b, values, i * 64, PK_B32, all);
            vcvt(t, b, all, PART_EVEN);
            vmul(t, t, t, all, MODE_ZEROING);
            vcadd(r, t, all, MODE_ZEROING);
            vsts(r, stats, i, ONEPT_B32, one);
        }
    }
}

template <bool rotate>
__aicore__ inline void query(__ubuf__ float *result, __ubuf__ uint16_t *values, __ubuf__ float *cos,
                             __ubuf__ float *sin) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        for (uint16_t i = 0; i < 2; ++i) {
            vector_f32 a, b, c, d;
            vector_bf16 x0, x1, y0, y1;
            vlds(a, result, i * 256, NORM);
            vlds(b, result, i * 256 + 64, NORM);
            vlds(c, result, i * 256 + 128, NORM);
            vlds(d, result, i * 256 + 192, NORM);
            vcvt(x0, a, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(x1, c, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(y0, b, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(y1, d, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts((vector_u16 &)x0, values, i * 256, PK_B32, all);
            vsts((vector_u16 &)x1, values, i * 256 + 128, PK_B32, all);
            if constexpr (rotate) {
                vector_f32 re, im, co, si, rc, is, rs, ic, u, v;
                vcvt(b, y0, all, PART_EVEN);
                vcvt(d, y1, all, PART_EVEN);
                vdintlv(re, im, b, d);
                vlds(co, cos, i * 64, NORM);
                vlds(si, sin, i * 64, NORM);
                vmul(rc, re, co, all, MODE_ZEROING);
                vmul(is, im, si, all, MODE_ZEROING);
                vmul(rs, re, si, all, MODE_ZEROING);
                vmul(ic, im, co, all, MODE_ZEROING);
                vsub(u, rc, is, all, MODE_ZEROING);
                vadd(v, rs, ic, all, MODE_ZEROING);
                vintlv(b, d, u, v);
                vcvt(y0, b, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(y1, d, all, ROUND_R, RS_DISABLE, PART_EVEN);
            }
            vsts((vector_u16 &)y0, values, i * 256 + 64, PK_B32, all);
            vsts((vector_u16 &)y1, values, i * 256 + 192, PK_B32, all);
        }
    }
}
// The first Vector lane owns all eight rows of one WO_A panel.
// Each row contributes 64 FP8 values and two adjacent MX exponents.
__aicore__ inline void publish_wo_a(bytes data, bytes scales, int col) {
    wait_intra_block(PIPE_V, 1);
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        vector_s32 packed_rows, row_ids;
        vbr(packed_rows, 0);
        vci(row_ids, 0, INC_ORDER);
        for (uint16_t i = 0; i < 8; ++i) {
            vector_f32 a, x;
            vector_bf16 b;
            vlds(a, (__ubuf__ float *)Result, i * 64, NORM);
            vcvt(b, a, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(x, b, all, PART_EVEN);
            QUANT_TWO_GROUPS(x, (row)Out, (row)Stat, i)
        }
        vsts((vector_u16 &)packed_rows, (__ubuf__ uint16_t *)Stat, 0, PK_B32, pset_b32(PAT_VL8));
    }
    order<PIPE_V, PIPE_MTE3>();
    to_gm(data + col * 64, Out, 8, 64, O);
    to_gm(scales + col * 32, Stat, 1, 16, 16);
    set_intra_block(PIPE_MTE3, 2);
}
#endif
} // namespace fast::dense
