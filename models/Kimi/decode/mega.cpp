// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#include "config.hpp"

#ifdef __DAV_VEC__
#include "recurrent.hpp"

// A null slot emits zero and has no write owner. Other slot IDs are unique.
// History is rounded to BF16, but the current projection stays in FP32.
__aicore__ inline void conv(int worker, __gm__ float *raw, __gm__ BF *filter, __gm__ BF *pool, __gm__ int *ids,
                            __gm__ int *accepted, __gm__ BF *mixed, int batch_size) {
    constexpr int C = 3 * P;
    for (int task = worker; task < batch_size * 3 * H; task += AIV) {
        int b = task / (3 * H), h = task % (3 * H);
        int slot = ids[b], n = accepted[b];
        int base = b * S * C + h * D;
        auto hist = ub<BF>(0);
        auto x = ub<float>(4096);
        auto f = ub<BF>(8192);
        auto out = ub<BF>(9216);
        if (slot <= 0 || slot > batch_size || n < 0 || n > S) {
            __VEC_SCOPE__ {
                vector_u16 z;
                vbr(z, (uint16_t)0);
                for (uint16_t t = 0; t < static_cast<uint16_t>(S); ++t)
                    vsts(z, (__ubuf__ uint16_t *)out, t * D, NORM_B16, pset_b16(PAT_ALL));
            }
        } else {
            int start = n > 0 ? n - 1 : 0;
            auto cache = pool + slot * (S + 2) * C + h * D;
            load(hist, cache + start * C, 3, D, C);
            load(x, raw + base, S, D, C);
            load(f, filter + h * 4 * D, 1, 4 * D, 4 * D);
            sync<PIPE_MTE2, PIPE_V>();
            __VEC_SCOPE__ {
                auto all = pset_b32(PAT_ALL);
                vector_f32 one;
                vbr(one, 1.f);
                for (uint16_t j = 0; j < 2; ++j) {
                    vector_f32 a, b0, c, w[4];
                    vector_bf16 a16, b16, c16;
                    vlds(a16, hist, j * 64, UNPK_B16);
                    vlds(b16, hist, D + j * 64, UNPK_B16);
                    vlds(c16, hist, 2 * D + j * 64, UNPK_B16);
                    vcvt(a, a16, all, PART_EVEN);
                    vcvt(b0, b16, all, PART_EVEN);
                    vcvt(c, c16, all, PART_EVEN);
#pragma unroll
                    for (uint16_t i = 0; i < 4; ++i) {
                        vector_bf16 w16;
                        vlds(w16, f, i * D + j * 64, UNPK_B16);
                        vcvt(w[i], w16, all, PART_EVEN);
                    }
                    for (uint16_t t = 0; t < static_cast<uint16_t>(S); ++t) {
                        vector_f32 cur, left, right, y, exp;
                        vector_bf16 rounded, act;
                        vlds(cur, x, t * D + j * 64, NORM);
                        vmul(left, a, w[0], all, MODE_ZEROING);
                        vmula(left, b0, w[1], all);
                        vmul(right, c, w[2], all, MODE_ZEROING);
                        vmula(right, cur, w[3], all);
                        vadd(y, left, right, all, MODE_ZEROING);
                        vmuls(exp, y, -1.f, all, MODE_ZEROING);
                        vexp(exp, exp, all, MODE_ZEROING);
                        vadd(exp, exp, one, all, MODE_ZEROING);
                        vdiv(y, y, exp, all, MODE_ZEROING);
                        vcvt(act, y, all, ROUND_R, RS_DISABLE, PART_EVEN);
                        vsts(act, out, t * D + j * 64, PK_B32, all);
                        vcvt(rounded, cur, all, ROUND_R, RS_DISABLE, PART_EVEN);
                        vsts(rounded, hist, (t + 3) * D + j * 64, PK_B32, all);
                        a = b0;
                        b0 = c;
                        vcvt(c, rounded, all, PART_EVEN);
                    }
                }
            }
            sync<PIPE_V, PIPE_MTE3>();
            store(cache, hist + D, S + 2, D, C);
        }
        sync<PIPE_V, PIPE_MTE3>();
        store(mixed + base, out, S, D, C);
        pipe_barrier(PIPE_ALL);
    }
}

__aicore__ inline void gate_output(int worker, __gm__ float *x, __gm__ BF *gate, __gm__ float *norm, __gm__ BF *out,
                                   float eps) {
    constexpr int Rows = M * H / AIV;
    const int off = worker * Rows * D;
    auto value = ub<float>(0);
    auto g = ub<BF>(8192);
    auto w = ub<float>(12288);
    auto y = ub<BF>(13312);
    load(value, x + off, 1, Rows * D, Rows * D);
    load(g, gate + off, 1, Rows * D, Rows * D);
    load(w, norm, 1, D, D);
    sync<PIPE_MTE2, PIPE_V>();
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        vector_f32 one;
        vbr(one, 1.f);
        for (uint16_t r = 0; r < static_cast<uint16_t>(Rows); ++r) {
            vector_f32 a[2], sq, sum, inv;
            vlds(a[0], value, r * D, NORM);
            vlds(a[1], value, r * D + 64, NORM);
            vmul(sq, a[0], a[0], all, MODE_ZEROING);
            vmula(sq, a[1], a[1], all);
            vcadd(sum, sq, all, MODE_ZEROING);
            vdup(inv, sum, all, POS_LOWEST, MODE_ZEROING);
            vmuls(inv, inv, 1.f / D, all, MODE_ZEROING);
            vadds(inv, inv, eps, all, MODE_ZEROING);
            vsqrt(inv, inv, all, MODE_ZEROING);
            vdiv(inv, one, inv, all, MODE_ZEROING);
#pragma unroll
            for (uint16_t j = 0; j < 2; ++j) {
                vector_bf16 gr, packed;
                vector_f32 logits, gamma;
                vlds(gr, g, r * D + j * 64, UNPK_B16);
                vlds(gamma, w, j * 64, NORM);
                vcvt(logits, gr, all, PART_EVEN);
                vmuls(logits, logits, -1.f, all, MODE_ZEROING);
                vexp(logits, logits, all, MODE_ZEROING);
                vadd(logits, logits, one, all, MODE_ZEROING);
                vmul(a[j], a[j], inv, all, MODE_ZEROING);
                vmul(a[j], a[j], gamma, all, MODE_ZEROING);
                vdiv(a[j], a[j], logits, all, MODE_ZEROING);
                vcvt(packed, a[j], all, ROUND_R, RS_DISABLE, PART_EVEN);
                vsts(packed, y, r * D + j * 64, PK_B32, all);
            }
        }
    }
    sync<PIPE_V, PIPE_MTE3>();
    store(out + off, y, 1, Rows * D, Rows * D);
    pipe_barrier(PIPE_ALL);
}

#elif defined(__DAV_CUBE__)
#include "projection.hpp"
#endif

// Arrive from both Vector subblocks, synchronize the 32 Cube workers and
// then let both subblocks advance. All workers participate in every phase.
__aicore__ inline void barrier() {
    pipe_barrier(PIPE_ALL);
#ifdef __DAV_CUBE__
    wait_intra_block(PIPE_S, 0);
    wait_intra_block(PIPE_S, 16);
    ffts_cross_core_sync(PIPE_FIX, (1u << 8) | 1u);
    wait_flag_dev(PIPE_S, 1);
    set_intra_block(PIPE_S, 2);
    set_intra_block(PIPE_S, 18);
#elif defined(__DAV_VEC__)
    set_intra_block(PIPE_MTE3, 0);
    wait_intra_block(PIPE_S, 2);
#endif
}

extern "C" __global__ __aicore__ __mix__(1, 2) void kimi_mega(
    __gm__ BF *x, __gm__ BF *wqkv, __gm__ BF *wa, __gm__ BF *wb, __gm__ BF *wbeta, __gm__ BF *wg,
    __gm__ float *norm, __gm__ BF *wo, __gm__ BF *filter, __gm__ BF *pool, __gm__ float *state, __gm__ half *u,
    __gm__ half *k, __gm__ float *d, __gm__ int32_t *ids, __gm__ int32_t *accepted, __gm__ float *a,
    __gm__ float *bias, __gm__ BF *out, __gm__ BF *scratch, float lower, float eps, int groups) {
    int Tokens = groups * M;
    auto raw = (__gm__ float *)scratch;
    auto mixed = scratch + Tokens * 6 * P;
    auto bottleneck = mixed + Tokens * 3 * P;
    auto g = bottleneck + Tokens * D;
    auto beta = g + Tokens * P;
    auto gate = beta + Tokens * 16;
    auto y = (__gm__ float *)(gate + Tokens * P);
    auto gated = (__gm__ BF *)(y + Tokens * P);

    int id = get_block_idx();
#ifdef __DAV_CUBE__
    // Tile the gathered batch in groups of 16 requests, with 8 rows per request.
    constexpr int Tiles = 4 * H + 2;
    for (int job = id; job < groups * Tiles; job += get_block_num()) {
        int tile = job % Tiles, row = job / Tiles * M;
        auto in = x + row * Hidden;
        if (tile < 3 * H)
            project<D>(in, wqkv, raw + row * 3 * P, 3 * P, Hidden, tile);
        else if (tile < 4 * H)
            project<D>(in, wg, gate + row * P, P, Hidden, tile - 3 * H);
        else if (tile == 4 * H)
            project<D>(in, wa, bottleneck + row * D, D, Hidden, 0);
        else
            project<16>(in, wbeta, beta + row * 16, 16, Hidden, 0);
    }
#elif defined(__DAV_VEC__)
    int worker = id * 2 + get_subblockid();
#endif
    barrier();
#ifdef __DAV_CUBE__
    for (int job = id; job < groups * H; job += get_block_num()) {
        int row = job / H * M;
        project<D>(bottleneck + row * D, wb, g + row * P, P, D, job % H);
    }
#elif defined(__DAV_VEC__)
    conv(worker, raw, filter, pool, ids, accepted, mixed, groups * TP);
#endif
    barrier();
#ifdef __DAV_VEC__
    verify(worker, mixed, g, beta, a, bias, state, y, u, k, d, lower, groups * TP);
#endif
    barrier();
#ifdef __DAV_VEC__
    for (int i = worker; i < groups * AIV; i += AIV)
        gate_output(i, y, gate, norm, gated, eps);
#endif
    barrier();
#ifdef __DAV_CUBE__
    for (int job = id; job < groups * (Hidden / D); job += get_block_num()) {
        int row = job / (Hidden / D) * M;
        project<D>(gated + row * P, wo, out + row * Hidden, Hidden, P, job % (Hidden / D));
    }
#endif
    pipe_barrier(PIPE_ALL);
}

extern "C" void run_mega(void *stream, BF *x, BF *wqkv, BF *wa, BF *wb, BF *wbeta, BF *wg, float *norm, BF *wo,
                         BF *filter, BF *pool, float *state, half *u, half *k, float *d, int *ids, int *accepted,
                         float *a, float *bias, BF *out, BF *scratch, float lower, float eps, int groups) {
    kimi_mega<<<32, nullptr, stream>>>(x, wqkv, wa, wb, wbeta, wg, norm, wo, filter, pool, state, u, k, d, ids,
                                       accepted, a, bias, out, scratch, lower, eps, groups);
}
