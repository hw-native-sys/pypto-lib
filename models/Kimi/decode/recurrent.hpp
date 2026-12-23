// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include "config.hpp"

// A single group of 64 lanes covers two halves of a key. The only horizontal
// operations are the row norms and the two state/vector products.
__aicore__ inline void normalize(__ubuf__ BF *raw, __ubuf__ float *out, uint16_t n, float scale) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        vector_f32 one;
        vbr(one, 1.f);
        for (uint16_t t = 0; t < n; ++t) {
            vector_bf16 a, b;
            vector_f32 x, y, sq, sum, r;
            vlds(a, raw, t * D, UNPK_B16);
            vlds(b, raw, t * D + 64, UNPK_B16);
            vcvt(x, a, all, PART_EVEN);
            vcvt(y, b, all, PART_EVEN);
            vmul(sq, x, x, all, MODE_ZEROING);
            vmula(sq, y, y, all);
            vcadd(sum, sq, all, MODE_ZEROING);
            vdup(r, sum, all, POS_LOWEST, MODE_ZEROING);
            vadds(r, r, 1e-6f, all, MODE_ZEROING);
            vsqrt(r, r, all, MODE_ZEROING);
            vdiv(r, one, r, all, MODE_ZEROING);
            vmuls(r, r, scale, all, MODE_ZEROING);
            vmul(x, x, r, all, MODE_ZEROING);
            vmul(y, y, r, all, MODE_ZEROING);
            vsts(x, out, t * D, NORM_B32, all);
            vsts(y, out, t * D + 64, NORM_B32, all);
        }
    }
}

template <int Stride>
__aicore__ inline void gates(__ubuf__ BF *g, __ubuf__ BF *beta, __ubuf__ float *bias, __ubuf__ float *log_a,
                             __ubuf__ float *decay, __ubuf__ float *weight, uint16_t n, float lower) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        vector_f32 one, a;
        vbr(one, 1.f);
        vlds(a, log_a, 0, BRC_B32);
        vexp(a, a, all, MODE_ZEROING);
        vmuls(a, a, -1.f, all, MODE_ZEROING);
        for (uint16_t t = 0; t < n; ++t) {
            vector_bf16 b;
            vector_f32 w;
            vlds(b, beta, t * Stride, BRC_B16);
            vcvt(w, b, all, PART_EVEN);
            vmuls(w, w, -1.f, all, MODE_ZEROING);
            vexp(w, w, all, MODE_ZEROING);
            vadd(w, w, one, all, MODE_ZEROING);
            vdiv(w, one, w, all, MODE_ZEROING);
            vsts(w, weight, t, ONEPT_B32, all);
#pragma unroll
            for (uint16_t i = 0; i < 2; ++i) {
                vector_bf16 raw;
                vector_f32 f, d;
                vlds(raw, g, t * D + i * 64, UNPK_B16);
                vcvt(f, raw, all, PART_EVEN);
                vlds(d, bias, i * 64, NORM);
                vadd(f, f, d, all, MODE_ZEROING);
                vmul(f, f, a, all, MODE_ZEROING);
                vexp(f, f, all, MODE_ZEROING);
                vadd(f, f, one, all, MODE_ZEROING);
                vdiv(f, one, f, all, MODE_ZEROING);
                vmuls(f, f, lower, all, MODE_ZEROING);
                vexp(f, f, all, MODE_ZEROING);
                vsts(f, decay, t * D + i * 64, NORM_B32, all);
            }
        }
    }
}

constexpr int Rows = 64;
__aicore__ inline void scan(__ubuf__ float *state, __ubuf__ float *q, __ubuf__ float *k, __ubuf__ BF *v,
                            __ubuf__ float *decay, __ubuf__ float *beta, __ubuf__ float *out, __ubuf__ float *u,
                            uint16_t n) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        auto first = pset_b32(PAT_VL1);
        for (uint16_t group = 0; group < static_cast<uint16_t>(Rows / 4); ++group) {
            vector_f32 lo[4], hi[4];
#pragma unroll
            for (uint16_t i = 0; i < 4; ++i) {
                vlds(lo[i], state, (group * 4 + i) * D, NORM);
                vlds(hi[i], state, (group * 4 + i) * D + 64, NORM);
            }
            for (uint16_t t = 0; t < n; ++t) {
                vector_f32 d0, d1, k0, k1, q0, q1, b;
                vlds(d0, decay, t * D, NORM);
                vlds(d1, decay, t * D + 64, NORM);
                vlds(k0, k, t * D, NORM);
                vlds(k1, k, t * D + 64, NORM);
                vlds(q0, q, t * D, NORM);
                vlds(q1, q, t * D + 64, NORM);
                vlds(b, beta, t, BRC_B32);
#pragma unroll
                for (uint16_t i = 0; i < 4; ++i) {
                    int pos = t * Rows + group * 4 + i;
                    vector_bf16 raw;
                    vector_f32 x, y, r, delta;
                    vlds(raw, v, pos, BRC_B16);
                    vcvt(x, raw, all, PART_EVEN);
                    vmul(lo[i], lo[i], d0, all, MODE_ZEROING);
                    vmul(hi[i], hi[i], d1, all, MODE_ZEROING);
                    vmul(y, lo[i], k0, all, MODE_ZEROING);
                    vmula(y, hi[i], k1, all);
                    vcadd(r, y, all, MODE_ZEROING);
                    vdup(delta, r, all, POS_LOWEST, MODE_ZEROING);
                    vsub(delta, x, delta, all, MODE_ZEROING);
                    vmul(delta, b, delta, all, MODE_ZEROING);
                    vsts(delta, u, pos, ONEPT_B32, first);
                    vmula(lo[i], delta, k0, all);
                    vmula(hi[i], delta, k1, all);
                    vmul(y, lo[i], q0, all, MODE_ZEROING);
                    vmula(y, hi[i], q1, all);
                    vcadd(r, y, all, MODE_ZEROING);
                    vsts(r, out, pos, ONEPT_B32, first);
                }
            }
        }
    }
}

__aicore__ inline void pack(__ubuf__ half *dst, __ubuf__ float *src, uint16_t parts) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        for (uint16_t i = 0; i < parts; ++i) {
            vector_f32 x;
            vector_f16 y;
            vlds(x, src, i * 64, NORM);
            vcvt(y, x, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(y, dst, i * 64, PK_B32, all);
        }
    }
}

// Each stripe owns 64 value rows. The first stripe also publishes K and
// decay. U and K round to FP16 only in the replay buffers.
__aicore__ inline void verify(int worker, __gm__ BF *mixed, __gm__ BF *g, __gm__ BF *beta, __gm__ float *log_a,
                              __gm__ float *bias, __gm__ float *checkpoint, __gm__ float *out, __gm__ half *u,
                              __gm__ half *key, __gm__ float *decay, float lower, int batch_size) {
    auto st = ub<float>(0);
    auto q = ub<BF>(32768);
    auto k = ub<BF>(34816);
    auto raw = ub<BF>(36864);
    auto v = ub<BF>(38912);
    auto br = ub<BF>(39936);
    auto ar = ub<float>(40192);
    auto dt = ub<float>(40224);
    auto w = ub<float>(40736);
    auto qn = ub<float>(40960);
    auto kn = ub<float>(45056);
    auto d = ub<float>(49152);
    auto y = ub<float>(53248);
    auto delta = ub<float>(55296);
    auto up = ub<half>(57344);
    auto kp = ub<half>(58368);
    for (int i = worker; i < batch_size * H * 2; i += AIV) {
        int batch = i / (H * 2), head = i / 2 % H, row = i % 2 * Rows;
        int off = batch * S * P + head * D;
        auto x = mixed + batch * S * 3 * P + head * D;
        load(st, checkpoint + ((batch * H + head) * D + row) * D, 1, Rows * D, Rows * D);
        load(ar, log_a + head, 1, 1, 1);
        load(dt, bias + head * D, 1, D, D);
        load(q, x, S, D, 3 * P);
        load(k, x + P, S, D, 3 * P);
        load(v, x + 2 * P + row, S, Rows, 3 * P);
        load(raw, g + off, S, D, P);
        load(br, beta + batch * S * 16, 1, S * 16, S * 16);
        sync<PIPE_MTE2, PIPE_V>();
        normalize(q, qn, S, 0.08838834764831845f);
        normalize(k, kn, S, 1.f);
        gates<16>(raw, br + head, dt, ar, d, w, S, lower);
        pipe_barrier(PIPE_ALL);
        scan(st, qn, kn, v, d, w, y, delta, S);
        pipe_barrier(PIPE_ALL);
        pack(up, delta, S);
        if (row == 0)
            pack(kp, kn, S * 2);
        sync<PIPE_V, PIPE_MTE3>();
        store(out + off + row, y, S, Rows, P);
        store(u + off + row, up, S, Rows, P);
        if (row == 0) {
            store(key + off, kp, S, D, P);
            store(decay + off, d, S, D, P);
        }
        pipe_barrier(PIPE_ALL);
    }
}
