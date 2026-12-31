// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include "quant.hpp"

// The last tap uses the unrounded projection. Earlier taps and the next
// convolution window consume the BF16 history.
template <int S, int Width>
__simd_callee__ inline void mix(__ubuf__ float *x, __ubuf__ BF *hist, __ubuf__ float *filter, __ubuf__ BF *out,
                                  uint16_t rows = S) {
    auto all = pset_b32(PAT_ALL);
    vector_f32 one;
    vbr(one, 1.f);
#pragma unroll
    for (uint16_t j = 0; j < static_cast<uint16_t>(Width / 64); ++j) {
        vector_f32 a, b, c, w[4];
        vector_bf16 ah, bh, ch;
        vlds(ah, hist, j * 64, UNPK_B16);
        vlds(bh, hist, Width + j * 64, UNPK_B16);
        vlds(ch, hist, 2 * Width + j * 64, UNPK_B16);
        vcvt(a, ah, all, PART_EVEN);
        vcvt(b, bh, all, PART_EVEN);
        vcvt(c, ch, all, PART_EVEN);
#pragma unroll
        for (uint16_t i = 0; i < 4; ++i)
            vlds(w[i], filter, i * Width + j * 64, NORM);
        for (uint16_t t = 0; t < rows; ++t) {
            vector_f32 cur, left, right, y, exp;
            vector_bf16 rounded, act;
            vlds(cur, x, t * Width + j * 64, NORM);
            vmul(left, a, w[0], all, MODE_ZEROING);
            vmula(left, b, w[1], all);
            vmul(right, c, w[2], all, MODE_ZEROING);
            vmula(right, cur, w[3], all);
            vadd(y, left, right, all, MODE_ZEROING);
            vmuls(exp, y, -1.f, all, MODE_ZEROING);
            vexp(exp, exp, all, MODE_ZEROING);
            vadd(exp, exp, one, all, MODE_ZEROING);
            vdiv(y, y, exp, all, MODE_ZEROING);
            vcvt(act, y, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(act, out, t * Width + j * 64, PK_B32, all);
            vcvt(rounded, cur, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(rounded, hist, (t + 3) * Width + j * 64, PK_B32, all);
            a = b;
            b = c;
            vcvt(c, rounded, all, PART_EVEN);
        }
    }
}

template <int S, int Stride, bool Replay = true>
__simd_callee__ inline void prepare(__ubuf__ BF *qkv, __ubuf__ BF *g, __ubuf__ BF *beta, __ubuf__ float *bias,
                                    __ubuf__ float *log_a, __ubuf__ float *decay, __ubuf__ float *weight,
                                    __ubuf__ float *unit, __ubuf__ half *key, float scale, float lower,
                                    uint16_t rows = S, __ubuf__ float *factors = nullptr) {
    mem_bar(VST_VLD);
    auto all = pset_b32(PAT_ALL);
    vector_f32 one, a, dt;
    vbr(one, 1.f);
    vlds(a, log_a, 0, BRC_B32);
    vexp(a, a, all, MODE_ZEROING);
    vmuls(a, a, -1.f, all, MODE_ZEROING);
    vlds(dt, bias, 0, NORM);
    // Evaluate all independent beta logits with one FP32 sigmoid.
    // Duplicate indices in BF16 so the even half widens in token order.
    static_assert(S == 4 || S == 8 || S == 32);
    vector_bool live, pairs;
    if constexpr (S == 4) {
        live = pset_b32(PAT_VL4);
        pairs = pset_b16(PAT_VL8);
    } else if constexpr (S == 8) {
        live = pset_b32(PAT_VL8);
        pairs = pset_b16(PAT_VL16);
    } else {
        live = pset_b32(PAT_VL32);
        pairs = pset_b16(PAT_VL64);
    }
    vector_u16 pos;
    vector_bf16 logits;
    vector_f32 w;
    vci((vector_s16 &)pos, 0, INC_ORDER);
    vshrs(pos, pos, (uint16_t)1, pairs, MODE_ZEROING);
    vmuls(pos, pos, (uint16_t)Stride, pairs, MODE_ZEROING);
    vgather2(logits, beta, pos, pairs);
    vcvt(w, logits, live, PART_EVEN);
    vmuls(w, w, -1.f, live, MODE_ZEROING);
    vexp(w, w, live, MODE_ZEROING);
    vadd(w, w, one, live, MODE_ZEROING);
    vdiv(w, one, w, live, MODE_ZEROING);
    vsts(w, weight, 0, NORM_B32, live);
    for (uint16_t t = 0; t < rows; ++t) {
        vector_bf16 raw;
        vector_f32 f;
        vlds(raw, g, t * DK, UNPK_B16);
        vcvt(f, raw, all, PART_EVEN);
        vadd(f, f, dt, all, MODE_ZEROING);
        vmul(f, f, a, all, MODE_ZEROING);
        vexp(f, f, all, MODE_ZEROING);
        vadd(f, f, one, all, MODE_ZEROING);
        vdiv(f, one, f, all, MODE_ZEROING);
        vmuls(f, f, lower, all, MODE_ZEROING);
        vexp(f, f, all, MODE_ZEROING);
        vsts(f, decay, t * DK, NORM_B32, all);
#pragma unroll
        for (uint16_t j = 0; j < 2; ++j) {
            vector_bf16 data;
            vector_f32 x, sq, sum, inv;
            vlds(data, qkv, (j * S + t) * DK, UNPK_B16);
            vcvt(x, data, all, PART_EVEN);
            vmul(sq, x, x, all, MODE_ZEROING);
            vcadd(sum, sq, all, MODE_ZEROING);
            if constexpr (Replay) {
                vdup(inv, sum, all, POS_LOWEST, MODE_ZEROING);
                vadds(inv, inv, 1e-6f, all, MODE_ZEROING);
                vsqrt(inv, inv, all, MODE_ZEROING);
                vdiv(inv, one, inv, all, MODE_ZEROING);
                if (j == 0)
                    vmuls(inv, inv, scale, all, MODE_ZEROING);
                vmul(x, x, inv, all, MODE_ZEROING);
                vsts(x, unit, (j * S + t) * DK, NORM_B32, all);
                if (j == 1) {
                    vector_f16 packed;
                    vcvt(packed, x, all, ROUND_R, RS_DISABLE, PART_EVEN);
                    vsts(packed, key, t * DK, PK_B32, all);
                }
            } else {
                vsts(sum, factors, 2 * t + j, ONEPT_B32, all);
            }
        }
    }
    if constexpr (!Replay) {
        static_assert(2 * S <= 64);
        // Preserve the reduction tree of each 64-element vector. Store Q/K
        // norms in pairs and take the reciprocal square roots in one batch.
        mem_bar(VST_VLD);
        uint32_t count = 2 * rows;
        auto active = plt_b32(count, POST_UPDATE);
        vector_f32 norms;
        vlds(norms, factors, 0, NORM);
        vadds(norms, norms, 1e-6f, active, MODE_ZEROING);
        vsqrt(norms, norms, active, MODE_ZEROING);
        vdiv(norms, one, norms, active, MODE_ZEROING);
        vsts(norms, factors, 0, NORM_B32, active);
        mem_bar(VST_VLD);
        for (uint16_t t = 0; t < rows; ++t) {
#pragma unroll
            for (uint16_t j = 0; j < 2; ++j) {
                vector_bf16 data;
                vector_f32 x, inv;
                vlds(data, qkv, (j * S + t) * DK, UNPK_B16);
                vcvt(x, data, all, PART_EVEN);
                vlds(inv, factors, 2 * t + j, BRC_B32);
                if (j == 0)
                    vmuls(inv, inv, scale, all, MODE_ZEROING);
                vmul(x, x, inv, all, MODE_ZEROING);
                vsts(x, unit, (j * S + t) * DK, NORM_B32, all);
            }
        }
    }
}

// Expand the recurrence over the proposal window. The two triangular
// matrices describe the contributions of earlier updates to K and Q.
template <int S>
__simd_callee__ inline void coefficients(__ubuf__ float *unit, __ubuf__ float *d, __ubuf__ float *p,
                                         __ubuf__ float *kk, __ubuf__ float *kq) {
    mem_bar(VST_VLD);
    auto all = pset_b32(PAT_ALL);
    auto first = pset_b32(PAT_VL1);
    for (uint16_t t = 0; t < static_cast<uint16_t>(S); ++t) {
        vector_f32 q, k;
        vlds(q, unit, t * DK, NORM);
        vlds(k, unit, (S + t) * DK, NORM);
        for (uint16_t back = 0; back < static_cast<uint16_t>(t + 1); ++back) {
            int s = t - back;
            vector_f32 a, w, z, u, y, decay;
            vlds(a, unit, (S + s) * DK, NORM);
            vmul(w, k, a, all, MODE_ZEROING);
            vmul(z, q, a, all, MODE_ZEROING);
            vcadd(u, w, all, MODE_ZEROING);
            vcadd(y, z, all, MODE_ZEROING);
            vmuls(u, u, -1.f, all, MODE_ZEROING);
            vsts(u, kk, t * S + s, ONEPT_B32, first);
            vsts(y, kq, t * S + s, ONEPT_B32, first);
            vlds(decay, d, s * DK, NORM);
            vmul(q, q, decay, all, MODE_ZEROING);
            vmul(k, k, decay, all, MODE_ZEROING);
        }
        vsts(k, p, t * DK, NORM_B32, all);
        vsts(q, p, (t + S) * DK, NORM_B32, all);
    }
}

template <int S>
__simd_callee__ inline void project_state(__ubuf__ float *state, __ubuf__ float *p, __ubuf__ float *dots) {
    mem_bar(VST_VLD);
    auto all = pset_b32(PAT_ALL);
    auto first = pset_b32(PAT_VL1);
    constexpr int R = 4;
    for (uint16_t g = 0; g < static_cast<uint16_t>(DV / R); ++g) {
        int row = g * R;
        vector_f32 rows[R];
#pragma unroll
        for (uint16_t i = 0; i < static_cast<uint16_t>(R); ++i)
            vlds(rows[i], state, (row + i) * DK, NORM);
        for (uint16_t t = 0; t < static_cast<uint16_t>(2 * S); ++t) {
            vector_f32 a;
            vlds(a, p, t * DK, NORM);
#pragma unroll
            for (uint16_t i = 0; i < static_cast<uint16_t>(R); ++i) {
                vector_f32 r, y;
                vmul(r, rows[i], a, all, MODE_ZEROING);
                vcadd(y, r, all, MODE_ZEROING);
                vsts(y, dots, t * DV + row + i, ONEPT_B32, first);
            }
        }
    }
}

// Forward substitution in time, parallel across value channels. Dots
// holds the key products in rows 0..7 and the query products in rows 8..15.
// Keep the FP32 updates in registers and write FP32 replay records.
template <int S>
__simd_callee__ inline void triangular_solve(__ubuf__ float *dots, __ubuf__ float *kk, __ubuf__ float *kq,
                                             __ubuf__ float *beta, __ubuf__ BF *val, __ubuf__ float *updates) {
    mem_bar(VST_VLD);
    auto all = pset_b32(PAT_ALL);
    // Unroll the two 64-lane halves so the compiler does not hoist
    // all eight steps of broadcast coefficients across a vector loop.
#pragma unroll
    for (uint16_t i = 0; i < 2; ++i) {
        // Constant loop bounds let CCE keep the updates in registers.
        vector_f32 u[S];
#pragma unroll
        for (uint16_t t = 0; t < static_cast<uint16_t>(S); ++t) {
            vector_f32 a, b, c, w, y;
            vector_bf16 mix;
            vlds(mix, val, t * DV + i * 64, UNPK_B16);
            vcvt(a, mix, all, PART_EVEN);
            vlds(b, dots, t * DV + i * 64, NORM);
            vlds(y, dots, (t + S) * DV + i * 64, NORM);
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
            vsts(u[t], updates, t * DV + i * 64, NORM_B32, all);
            vsts(y, dots, (t + S) * DV + i * 64, NORM_B32, all);
        }
    }
}

// Keep the multiply, fused second product and reduction in this order
// for both the incremental and batched RMS paths.
__simd_callee__ inline void gate_sum(vector_f32 &sum, vector_f32 lo, vector_f32 hi) {
    auto all = pset_b32(PAT_ALL);
    vector_f32 sq;
    vmul(sq, lo, lo, all, MODE_ZEROING);
    vmula(sq, hi, hi, all);
    vcadd(sum, sq, all, MODE_ZEROING);
}

template <int S, bool Batch = false>
__simd_callee__ inline void gate_output(__ubuf__ float *value, __ubuf__ BF *g, __ubuf__ float *w, __ubuf__ uint8_t *y,
                                        __ubuf__ uint16_t *codes, float eps, uint16_t rows = S,
                                        __ubuf__ float *factors = nullptr) {
    mem_bar(VST_VLD);
    auto all = pset_b32(PAT_ALL);
    vector_f32 one, gain[2];
    vbr(one, 1.f);
    if constexpr (Batch) {
        // Prefill has enough rows to amortize a second read. All of
        // their inverse RMS factors fit in one vector register.
        static_assert(S <= 64);
        vlds(gain[0], w, 0, NORM);
        vlds(gain[1], w, 64, NORM);
        for (uint16_t r = 0; r < rows; ++r) {
            vector_f32 lo, hi, sum;
            vlds(lo, value, r * DV, NORM);
            vlds(hi, value, r * DV + 64, NORM);
            gate_sum(sum, lo, hi);
            vsts(sum, factors, r, ONEPT_B32, all);
        }
        mem_bar(VST_VLD);
        vector_f32 inv;
        uint32_t count = rows;
        auto active = plt_b32(count, POST_UPDATE);
        vlds(inv, factors, 0, NORM);
        vmuls(inv, inv, 1.f / DV, active, MODE_ZEROING);
        vadds(inv, inv, eps, active, MODE_ZEROING);
        vsqrt(inv, inv, active, MODE_ZEROING);
        vdiv(inv, one, inv, active, MODE_ZEROING);
        vsts(inv, factors, 0, NORM_B32, active);
        mem_bar(VST_VLD);
    }
    for (uint16_t r = 0; r < rows; ++r) {
        vector_f32 a[2], inv;
        if constexpr (Batch)
            vlds(inv, factors, r, BRC_B32);
        vlds(a[0], value, r * DV, NORM);
        vlds(a[1], value, r * DV + 64, NORM);
        if constexpr (!Batch) {
            vector_f32 sum;
            gate_sum(sum, a[0], a[1]);
            vdup(inv, sum, all, POS_LOWEST, MODE_ZEROING);
            vmuls(inv, inv, 1.f / DV, all, MODE_ZEROING);
            vadds(inv, inv, eps, all, MODE_ZEROING);
            vsqrt(inv, inv, all, MODE_ZEROING);
            vdiv(inv, one, inv, all, MODE_ZEROING);
        }
#pragma unroll
        for (uint16_t j = 0; j < 2; ++j) {
            vector_bf16 gr;
            vector_f32 logits;
            vlds(gr, g, r * DV + j * 64, UNPK_B16);
            if constexpr (!Batch)
                vlds(gain[j], w, j * 64, NORM);
            vcvt(logits, gr, all, PART_EVEN);
            vmuls(logits, logits, -1.f, all, MODE_ZEROING);
            vexp(logits, logits, all, MODE_ZEROING);
            vadd(logits, logits, one, all, MODE_ZEROING);
            vmul(a[j], a[j], inv, all, MODE_ZEROING);
            vmul(a[j], a[j], gain[j], all, MODE_ZEROING);
            vdiv(a[j], a[j], logits, all, MODE_ZEROING);
            vsts(a[j], value, r * DV + j * 64, NORM_B32, all);
        }
    }
    // The input tile is dead after gating. Reuse it in FP32 so the
    // dependent reductions in encode can run in their own short loop.
    mem_bar(VST_VLD);
    for (uint16_t r = 0; r < rows; ++r) {
#pragma unroll
        for (uint16_t j = 0; j < 2; ++j) {
            vector_f32 z;
            vlds(z, value, r * DV + j * 64, NORM);
            encode(z, y, codes, r * 2 + j, r * 16 + j);
        }
    }
}

// Each MTE transfer begins at a datablock boundary. The Vector
// stores for padded scale rows clear a full 256-byte register.
template <int S, int BetaWidth> struct HeadScratch {
    float state[DV * DK];
    float value[S * DV];
    BF history[(S + 3) * (2 * DK + DV)];
    float dots[2 * S * DV];
    BF raw_decay[S * DK];
    BF beta[S * BetaWidth];
    float weight[8];
    BF qkv[S * (2 * DK + DV)];
    float unit[2 * S * DK];
    float decay[S * DK];
    float updates[S * DV];
    half key[S * DK];
    float weighted[2 * S * DK];
    float kk[S * S];
    float kq[S * S];
    uint8_t output[S * DV];
    uint16_t codes[128];
};

// These operands are constant across every request on this head.
// Both input banks can read them without a second MTE2 transfer.
struct HeadTerms {
    float gain[DV];
    float filter[4 * (2 * DK + DV)];
    float bias[DK];
    float log_a[8];
};

template <int Heads>
__aicore__ inline void load_terms(__ubuf__ HeadTerms *terms, int h, __gm__ float *filter, __gm__ float *log_a,
                                  __gm__ float *bias, __gm__ float *norm) {
    constexpr int P = Heads * DV, Q = Heads * DK;
    auto f = terms->filter;
    load(terms->gain, norm, 1, DV, DV);
    load(terms->log_a, log_a + h, 1, 1, 1);
    load(terms->bias, bias + h * DK, 1, DK, DK);
#pragma unroll
    for (int z = 0; z < 3; ++z) {
        int width = z == 2 ? DV : DK;
        load(f + z * 4 * DK, filter + z * Q + h * width, 4, width, 2 * P);
    }
}

// A worker owns all positions of a single request and head. The five
// state tensors share a block number and have independent block pitches.
template <int Heads, int S>
__aicore__ inline void scan(int h, __ubuf__ HeadInput<Heads> *input, __gm__ float *value, __gm__ BF *g, __gm__ BF *beta,
                            __gm__ float *filter, __gm__ BF *pool, __gm__ float *checkpoint, __gm__ float *u,
                            __gm__ half *key, __gm__ float *decay, __gm__ int *ids, __gm__ int *accepted,
                            __gm__ float *log_a, __gm__ float *bias, __gm__ float *norm, __gm__ uint8_t *out,
                            __gm__ uint8_t *scales, int batch, int blocks, int64_t conv_pitch, int64_t state_pitch,
                            int64_t u_pitch, int64_t k_pitch, int64_t d_pitch, float scale, float lower, float eps,
                            bool split_tail, bool reuse, bool prefetched) {
    constexpr int P = Heads * DV, Q = Heads * DK, BN = Heads < 16 ? 16 : Heads;
    using Buffers = HeadScratch<S, BN>;
    constexpr int Bank = sizeof(Buffers);
    static_assert(DV == 2 * DK && (S == 4 || S == 8));
    static_assert(Bank % 32 == 0 && 2 * Bank + sizeof(HeadTerms) <= InputBase);
    auto terms = ub<HeadTerms>(2 * Bank);
    auto f = terms->filter;
    if (!reuse)
        load_terms<Heads>(terms, h, filter, log_a, bias, norm);
    constexpr int Chunk = Heads == 8 ? OutputTail::Chunk : OutputTail::Tp1Chunk;
    static_assert(Chunk % S == 0 && Chunk % 16 == 0);
    int cut = split_tail ? Chunk / S : -1;
    for (int req = 0; req < batch; ++req) {
        if (req == cut) {
            // Publish the prefix after both MX planes have reached GM.
            // The suffix owns disjoint rows and can continue immediately.
            set_intra_block(PIPE_MTE3, OutputTail::Signal);
            if constexpr (Heads == 8) {
                // TP8 packs the first chunks from the eight row strips
                // together. TP1 already produces rows in output order.
                constexpr int Skip = OutputTail::Tile - OutputTail::Chunk;
                out += Skip * P;
                scales += Skip * (P / 32);
            }
        }
        int row = req * S, bank = req & 1;
        int slot = ids[req], n = accepted[req];
        bool live = live_request<S>(slot, blocks, n);
        int base = bank * Bank;
        auto ev = static_cast<event_t>(bank);
        auto work = ub<Buffers>(base);
        auto q = input->query + row * DK;
        auto k = input->key + row * DK;
        auto gate = input->gate + row * DV;
        auto v = Heads == 8 ? head_value() + row * DV : work->value;
        auto hist = work->history;
        auto qkv = work->qkv;
        if (req >= 2)
            wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
        if (live) {
            if (!prefetched || req > 0)
                load(work->state, checkpoint + slot * state_pitch + h * DV * DK, 1, DV * DK, DV * DK);
            load(work->raw_decay, g + row * Q + h * DK, S, DK, Q);
            load(work->beta, beta + row * BN, 1, S * BN, S * BN);
            int start = n > 0 ? n - 1 : 0;
#pragma unroll
            for (int z = 0; z < 3; ++z) {
                int width = z == 2 ? DV : DK;
                int col = z * Q + h * width;
                load(hist + z * (S + 3) * DK, pool + slot * conv_pitch + start * 2 * P + col, 3, width, 2 * P);
            }
        }
        // Prefetch independent PA data while FIX is publishing this
        // head. Even an inactive first request consumes the signal.
        if (req == 0)
            wait_intra_block(PIPE_S, 4);
        if constexpr (Heads == 64) {
            // The same Cube wrote both TP1 value heads before signaling.
            if (live)
                load(work->value, value + row * P + h * DV, S, DV, P);
        }
        set_flag(PIPE_MTE2, PIPE_V, ev);
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        if (live) {
            // Run Q, K and V together, then release history to MTE3.
            __VEC_SCOPE__ {
                mix<S, DK>(q, hist, f, qkv);
                mix<S, DK>(k, hist + (S + 3) * DK, f + 4 * DK, qkv + S * DK);
                mix<S, DV>(v, hist + (S + 3) * DV, f + 4 * DV, qkv + S * DV);
            }
            set_flag(PIPE_V, PIPE_MTE3, ev);
            wait_flag(PIPE_V, PIPE_MTE3, ev);
#pragma unroll
            for (int z = 0; z < 3; ++z) {
                int width = z == 2 ? DV : DK;
                store(pool + slot * conv_pitch + z * Q + h * width, hist + z * (S + 3) * DK + width, S + 2, width,
                      2 * P);
            }
            // The history store overlaps the remaining Vector work.
            // Keep data dependencies inside this scope with VST_VLD barriers.
            __VEC_SCOPE__ {
                prepare<S, BN>(qkv, work->raw_decay, work->beta + h, terms->bias, terms->log_a, work->decay,
                               work->weight, work->unit, work->key, scale, lower);
                coefficients<S>(work->unit, work->decay, work->weighted, work->kk, work->kq);
                project_state<S>(work->state, work->weighted, work->dots);
                triangular_solve<S>(work->dots, work->kk, work->kq, work->weight, qkv + S * DV, work->updates);
                gate_output<S>(work->dots + S * DV, gate, terms->gain, work->output, work->codes, eps);
            }
            set_flag(PIPE_V, PIPE_MTE3, ev);
            wait_flag(PIPE_V, PIPE_MTE3, ev);
            store(u + slot * u_pitch + h * S * DV, work->updates, 1, S * DV, S * DV);
            store(key + slot * k_pitch + h * S * DK, work->key, 1, S * DK, S * DK);
            store(decay + slot * d_pitch + h * S * DK, work->decay, 1, S * DK, S * DK);
        } else {
            __VEC_SCOPE__ {
                vector_u8 zeros;
                vbr(zeros, (uint8_t)0);
                for (uint16_t t = 0; t < static_cast<uint16_t>(S / 2); ++t)
                    vsts(zeros, work->output, t * 256, NORM_B8, pset_b8(PAT_ALL));
                vsts(zeros, (__ubuf__ uint8_t *)work->codes, 0, NORM_B8, pset_b8(PAT_ALL));
            }
            set_flag(PIPE_V, PIPE_MTE3, ev);
            wait_flag(PIPE_V, PIPE_MTE3, ev);
        }
        store(out + row * P + h * DV, work->output, S, DV, P);
        copy_ubuf_to_gm_align_v2(scales + row * (P / 32) + h * 4, (__ubuf__ uint8_t *)work->codes, 0, S, 4, 0,
                                 P / 32, 32);
        if (req + 2 < batch)
            set_flag(PIPE_MTE3, PIPE_MTE2, ev);
    }
}
