// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#include <type_traits>
#include "cce.hpp"
#ifdef __DAV_CUBE__
#include "projection.hpp"
#elif defined(__DAV_VEC__)
#include "recurrent.hpp"
#endif

// The caller supplies physical NZ matrices, ND exponent planes and
// independently strided PA pools. All offsets below are in elements.
template <int Heads, int S>
__global__ __aicore__ __mix__(1, 2) void mega(
    __gm__ uint8_t *x, __gm__ uint8_t *xs, __gm__ uint8_t *wc, __gm__ uint8_t *wcs, __gm__ BF *gain,
    __gm__ uint8_t *wqk, __gm__ uint8_t *wqks, __gm__ uint8_t *wv, __gm__ uint8_t *wvs, __gm__ BF *wa,
    __gm__ BF *wb, __gm__ BF *wbet, __gm__ uint8_t *wg, __gm__ uint8_t *wgs, __gm__ float *norm, __gm__ uint8_t *wo,
    __gm__ uint8_t *wos, __gm__ float *filter, __gm__ BF *pool, __gm__ float *state, __gm__ float *u,
    __gm__ half *k, __gm__ float *d, __gm__ int *ids, __gm__ int *accepted, __gm__ float *a, __gm__ float *bias,
    __gm__ BF *out, __gm__ uint8_t *scratch, float scale, float lower, float eps, int batch, int blocks,
    int64_t conv_pitch, int64_t state_pitch, int64_t u_pitch, int64_t k_pitch, int64_t d_pitch) {
    constexpr int P = Heads * DV, Q = Heads * DK, BN = Heads < 16 ? 16 : Heads;
    constexpr int Rows = 128;
    int rows = batch * S;
    // Only the TP1 batch of 120 ends with 64 rows. TP8 always
    // presents complete pairs of 128-row panels.
    static_assert(P >= Latent);
    int row_tiles = (rows + Rows - 1) / Rows;
    auto c = (__gm__ BF *)scratch;
    auto z = (__gm__ uint8_t *)(c + rows * Latent);
    auto zs = z + rows * Latent;
    // Stage unrounded C in the Q/K columns until latent normalization.
    auto raw = (__gm__ float *)(zs + rows * (Latent / 32));
    auto gate = (__gm__ BF *)(raw + rows * 2 * P);
    auto g = gate + rows * P;
    auto beta = g + rows * Q;
    auto y = (__gm__ uint8_t *)(beta + rows * BN);
    auto ys = y + rows * P;
    int lane = get_block_idx(), workers = get_block_num();
#ifdef __DAV_CUBE__
    for (int job = lane; job < row_tiles * 8; job += workers) {
        int row = job / 8 * Rows, n = job % 8 * 128;
        int height = Heads == 64 && rows - row < Rows ? rows - row : Rows;
        auto in = x + row * Hidden;
        auto sf = xs + row * (Hidden / 32);
        if (n + 128 > Latent)
            project<Hidden, 64, Rows>(in, sf, wc + n * 32, wcs + n * (Hidden / 32), raw + row * 2 * P + n, Latent,
                                      2 * P, height);
        else
            project<Hidden, 128, Rows>(in, sf, wc + n * 32, wcs + n * (Hidden / 32), raw + row * 2 * P + n, Latent,
                                       2 * P, height);
    }
#endif
    barrier();
    // V depends only on the external activation. Project it while the
    // Vector workers normalize and quantize the latent for Q/K and gate.
#ifdef __DAV_CUBE__
    for (int job = lane; job < row_tiles * Heads; job += workers) {
        int row = job / Heads * Rows, n = job % Heads * DV;
        int height = Heads == 64 && rows - row < Rows ? rows - row : Rows;
        project<Hidden, DV, Rows>(x + row * Hidden, xs + row * (Hidden / 32), wv + n * 32, wvs + n * (Hidden / 32),
                                  raw + row * 2 * P + P + n, P, 2 * P, height);
    }
#elif defined(__DAV_VEC__)
    normalize_latent(raw, 2 * P, c, gain, z, zs, rows, eps);
#endif

    // Cube projects the next input and the preceding output while
    // Vector processes the current wave. Every wave owns distinct rows.
    constexpr int Wave = Heads == 64 ? Rows : 2 * Rows;
    static_assert(Wave % Rows == 0 && Wave % S == 0);
    int waves = (rows + Wave - 1) / Wave;
    for (int stage = 0; stage < waves + 2; ++stage) {
        barrier();
#ifdef __DAV_CUBE__
        constexpr int InTiles = 2 * Heads + 1, OutTiles = 32;
        int inputs = stage < waves ? Wave / Rows * InTiles : 0;
        int outputs = stage >= 2 ? Wave / Rows * OutTiles : 0;
        int job = lane;
        for (; job < inputs; job += workers) {
            int row = stage * Wave + job / InTiles * Rows, tile = job % InTiles;
            int height = Heads == 64 && rows - row < Rows ? rows - row : Rows;
            int n = tile % Heads * DV;
            auto in = z + row * Latent;
            auto sf = zs + row * (Latent / 32);
            if (tile < Heads)
                project<Latent, DV, Rows>(in, sf, wqk + n * 32, wqks + n * (Latent / 32), raw + row * 2 * P + n, P,
                                          2 * P, height);
            else if (tile < 2 * Heads)
                project<Latent, DV, Rows>(in, sf, wg + n * 32, wgs + n * (Latent / 32), gate + row * P + n, P, P,
                                          height);
            else if (height < Rows)
                auxiliary<Heads, Rows / 2>(c + row * Latent, wa, wb, wbet, g + row * Q, beta + row * BN);
            else
                auxiliary<Heads, Rows>(c + row * Latent, wa, wb, wbet, g + row * Q, beta + row * BN);
        }
        job -= inputs;
        for (; job < outputs; job += workers) {
            int row = (stage - 2) * Wave + job / OutTiles * Rows;
            int height = Heads == 64 && rows - row < Rows ? rows - row : Rows;
            // Eight 160-column and 24 128-column strips cover all 4352 channels.
            int tile = job % OutTiles;
            int n = tile < 8 ? tile * 160 : 8 * 160 + (tile - 8) * 128;
            static_assert(8 * 160 + (OutTiles - 8) * 128 == Hidden);
            auto in = y + row * P;
            auto sf = ys + row * (P / 32);
            if (tile < 8)
                project<P, 160, Rows>(in, sf, wo + n * 32, wos + n * (P / 32), out + row * Hidden + n, Hidden,
                                      Hidden, height);
            else
                project<P, 128, Rows>(in, sf, wo + n * 32, wos + n * (P / 32), out + row * Hidden + n, Hidden,
                                      Hidden, height);
        }
#elif defined(__DAV_VEC__)
        if (stage > 0 && stage <= waves) {
            int row = (stage - 1) * Wave;
            int count = rows - row < Wave ? rows - row : Wave;
            scan<Heads, S>(raw + row * 2 * P, g + row * Q, beta + row * BN, gate + row * P, filter, pool, state, u,
                           k, d, ids + row / S, accepted + row / S, a, bias, norm, y + row * P, ys + row * (P / 32),
                           count / S, blocks, conv_pitch, state_pitch, u_pitch, k_pitch, d_pitch, scale, lower,
                           eps);
        }
#endif
    }
    pipe_barrier(PIPE_ALL);
}

extern "C" void run_mega(void *stream, uint8_t *x, uint8_t *xs, uint8_t *wc, uint8_t *wcs, BF *gain, uint8_t *wqk,
                         uint8_t *wqks, uint8_t *wv, uint8_t *wvs, BF *wa, BF *wb, BF *wbet, uint8_t *wg,
                         uint8_t *wgs, float *norm, uint8_t *wo, uint8_t *wos, float *filter, BF *pool,
                         float *state, float *u, half *k, float *d, int *ids, int *accepted, float *a, float *bias,
                         BF *out, uint8_t *scratch, float scale, float lower, float eps, int64_t batch,
                         int64_t blocks, int64_t conv_pitch, int64_t state_pitch, int64_t u_pitch, int64_t k_pitch,
                         int64_t d_pitch, int64_t heads, int64_t steps, int workers) {
    auto launch = [&](auto h, auto s) {
        mega<decltype(h)::value, decltype(s)::value><<<workers, nullptr, stream>>>(
            x, xs, wc, wcs, gain, wqk, wqks, wv, wvs, wa, wb, wbet, wg, wgs, norm, wo, wos, filter, pool, state, u,
            k, d, ids, accepted, a, bias, out, scratch, scale, lower, eps, batch, blocks, conv_pitch, state_pitch,
            u_pitch, k_pitch, d_pitch);
    };
    if (heads == 64)
        launch(std::integral_constant<int, 64>{}, std::integral_constant<int, 8>{});
    else if (steps == 4)
        launch(std::integral_constant<int, 8>{}, std::integral_constant<int, 4>{});
    else
        launch(std::integral_constant<int, 8>{}, std::integral_constant<int, 8>{});
}
