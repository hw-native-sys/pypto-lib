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
        mem_bar(VST_VLD);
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

// Expand S_t = S_(t-1) * decay_t + u_t k_t^T over the fixed DSpark window.
// For step t, walk backwards with the key and query scaled by the decays
// between j and t. Dotting with k_j gives the two triangular coefficients.
// The final vectors include decay_0 and multiply the input checkpoint.
// This avoids reconstructing a full 128 x 128 matrix after each proposal.
static_assert(S == 8);
__aicore__ inline void coefficients(__ubuf__ float *q, __ubuf__ float *k, __ubuf__ float *d, __ubuf__ float *p,
                                    __ubuf__ float *kk, __ubuf__ float *kq) {
    __VEC_SCOPE__ {
        mem_bar(VST_VLD);
        auto all = pset_b32(PAT_ALL);
        auto first = pset_b32(PAT_VL1);
        for (uint16_t t = 0; t < static_cast<uint16_t>(S); ++t) {
            vector_f32 q0, q1, k0, k1;
            vlds(q0, q, t * D, NORM);
            vlds(q1, q, t * D + 64, NORM);
            vlds(k0, k, t * D, NORM);
            vlds(k1, k, t * D + 64, NORM);
            for (uint16_t back = 0; back < static_cast<uint16_t>(t + 1); ++back) {
                const int s = t - back;
                vector_f32 a, b, w, z, u, y, d0, d1;
                vlds(a, k, s * D, NORM);
                vlds(b, k, s * D + 64, NORM);
                vmul(w, k0, a, all, MODE_ZEROING);
                vmula(w, k1, b, all);
                vmul(z, q0, a, all, MODE_ZEROING);
                vmula(z, q1, b, all);
                vcadd(u, w, all, MODE_ZEROING);
                vcadd(y, z, all, MODE_ZEROING);
                // The key prediction is subtracted from v_t.
                vmuls(u, u, -1.f, all, MODE_ZEROING);
                vsts(u, kk, t * S + s, ONEPT_B32, first);
                vsts(y, kq, t * S + s, ONEPT_B32, first);
                vlds(d0, d, s * D, NORM);
                vlds(d1, d, s * D + 64, NORM);
                vmul(q0, q0, d0, all, MODE_ZEROING);
                vmul(q1, q1, d1, all, MODE_ZEROING);
                vmul(k0, k0, d0, all, MODE_ZEROING);
                vmul(k1, k1, d1, all, MODE_ZEROING);
            }
            vsts(k0, p, t * D, NORM_B32, all);
            vsts(k1, p, t * D + 64, NORM_B32, all);
            vsts(q0, p, (t + S) * D, NORM_B32, all);
            vsts(q1, p, (t + S) * D + 64, NORM_B32, all);
        }
    }
}

// Sixteen dot products per state row cover both the eight predictions
// and the eight outputs. Keep eight checkpoint rows live across all of them.
__aicore__ inline void project_state(__ubuf__ float *state, __ubuf__ float *p, __ubuf__ float *dots) {
    __VEC_SCOPE__ {
        mem_bar(VST_VLD);
        auto all = pset_b32(PAT_ALL);
        auto first = pset_b32(PAT_VL1);
        constexpr int R = 8;
        for (uint16_t g = 0; g < static_cast<uint16_t>(D / R); ++g) {
            int row = g * R;
            vector_f32 lo[R], hi[R];
#pragma unroll
            for (uint16_t i = 0; i < static_cast<uint16_t>(R); ++i) {
                vlds(lo[i], state, (row + i) * D, NORM);
                vlds(hi[i], state, (row + i) * D + 64, NORM);
            }
            for (uint16_t t = 0; t < static_cast<uint16_t>(2 * S); ++t) {
                vector_f32 a, b;
                vlds(a, p, t * D, NORM);
                vlds(b, p, t * D + 64, NORM);
#pragma unroll
                for (uint16_t i = 0; i < static_cast<uint16_t>(R); ++i) {
                    vector_f32 r, y;
                    vmul(r, lo[i], a, all, MODE_ZEROING);
                    vmula(r, hi[i], b, all);
                    vcadd(y, r, all, MODE_ZEROING);
                    vsts(y, dots, t * D + row + i, ONEPT_B32, first);
                }
            }
        }
    }
}

// Forward substitution in time, parallel across value channels. Dots
// holds the key products in rows 0..7 and the query products in rows 8..15.
// Overwrite them with U and the attention output, respectively.
__aicore__ inline void triangular_solve(__ubuf__ float *dots, __ubuf__ float *kk, __ubuf__ float *kq,
                                        __ubuf__ float *beta, __ubuf__ float *val) {
    __VEC_SCOPE__ {
        mem_bar(VST_VLD);
        auto all = pset_b32(PAT_ALL);
        for (uint16_t i = 0; i < 2; ++i) {
            // Constant loop bounds let CCE keep the updates in registers.
            vector_f32 u[S];
#pragma unroll
            for (uint16_t t = 0; t < static_cast<uint16_t>(S); ++t) {
                vector_f32 a, b, c, w, y;
                vlds(a, val, t * D + i * 64, NORM);
                vlds(b, dots, t * D + i * 64, NORM);
                vlds(y, dots, (t + S) * D + i * 64, NORM);
                vlds(w, beta, t, BRC_B32);
                vsub(u[t], a, b, all, MODE_ZEROING);
#pragma unroll
                for (uint16_t j = 0; j < static_cast<uint16_t>(S); ++j) {
                    if (j < t) {
                        vlds(c, kk, t * S + j, BRC_B32);
                        vmula(u[t], c, u[j], all);
                        vlds(c, kq, t * S + j, BRC_B32);
                        vmula(y, c, u[j], all);
                    }
                }
                vmul(u[t], u[t], w, all, MODE_ZEROING);
                vlds(c, kq, t * (S + 1), BRC_B32);
                vmula(y, c, u[t], all);
                vsts(u[t], dots, t * D + i * 64, NORM_B32, all);
                vsts(y, dots, (t + S) * D + i * 64, NORM_B32, all);
            }
        }
    }
}
__aicore__ inline void expand_value(__ubuf__ BF *v, __ubuf__ float *value) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        for (uint16_t j = 0; j < static_cast<uint16_t>(D * S / 64); ++j) {
            vector_bf16 raw;
            vector_f32 x;
            vlds(raw, v, j * 64, UNPK_B16);
            vcvt(x, raw, all, PART_EVEN);
            vsts(x, value, j * 64, NORM_B32, all);
        }
    }
}
__aicore__ inline void pack(__ubuf__ half *dst, __ubuf__ float *src, uint16_t parts) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        mem_bar(VST_VLD);
        for (uint16_t i = 0; i < parts; ++i) {
            vector_f32 x;
            vector_f16 y;
            vlds(x, src, i * 64, NORM);
            vcvt(y, x, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(y, dst, i * 64, PK_B32, all);
        }
    }
}
