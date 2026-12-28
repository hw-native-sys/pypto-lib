// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include <type_traits>
#include "cce.hpp"
#ifdef __DAV_CUBE__
#include "projection.hpp"
#elif defined(__DAV_VEC__)
#include "recurrent.hpp"
#endif

#ifdef __DAV_CUBE__
template <int Heads, int Rows>
__aicore__ inline void project_value(__gm__ uint8_t *x, __gm__ uint8_t *xs, __gm__ uint8_t *wv,
                                     __gm__ uint8_t *wvs, __gm__ float *raw, int rows, int job) {
    constexpr int P = Heads * DV;
    int row = job / Heads * Rows, n = job % Heads * DV;
    int height = Heads == 64 && rows - row < Rows ? rows - row : Rows;
    project<Hidden, DV, Rows>(x + row * Hidden, xs + row * (Hidden / 32), wv + n * 32, wvs + n * (Hidden / 32),
                              raw + row * 2 * P + P + n, P, 2 * P, height);
}
#endif

// The caller supplies physical NZ matrices, ND exponent planes and
// independently strided PA pools. All offsets below are in elements.
template <int Heads, int S>
__aicore__ inline void compute_verify(Grid grid, __gm__ BF *c,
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
    auto z = scratch;
    auto zs = z + rows * Latent;
    // Stage unrounded C in the Q/K columns until latent normalization.
    auto raw = (__gm__ float *)(zs + rows * (Latent / 32));
    auto gate = (__gm__ BF *)(raw + rows * 2 * P);
    auto g = gate + rows * P;
    auto beta = g + rows * Q;
    auto y = (__gm__ uint8_t *)(beta + rows * BN);
    auto ys = y + rows * P;
    int lane = grid.id, workers = grid.workers;
#ifdef __DAV_CUBE__
    // C uses eight strips per panel. On TP8 S4, a final pair of
    // panels leaves half the full grid free to start V in parallel.
    int early = 0;
    if constexpr (Heads == 8 && S == 4)
        early = workers == 32 && row_tiles % 4 == 2 ? 16 : 0;
    int strip = lane;
    for (; strip < row_tiles * 8; strip += workers) {
        int row = strip / 8 * Rows, n = strip % 8 * 128;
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
    strip -= row_tiles * 8;
    if (strip < early)
        project_value<Heads, Rows>(x, xs, wv, wvs, raw, rows, strip);
#endif
    barrier();
    // TP1 starts only its first V panel during normalization. TP8
    // finishes all the V strips that did not run alongside C.
#ifdef __DAV_CUBE__
    int initial = Heads == 64 ? Heads : row_tiles * Heads;
    for (int task = lane + early; task < initial; task += workers)
        project_value<Heads, Rows>(x, xs, wv, wvs, raw, rows, task);
#elif defined(__DAV_VEC__)
    normalize_latent(grid, raw, 2 * P, c, gain, z, zs, rows, eps);
#endif

    // Cube projects the next input and the preceding output while
    // Vector processes the current wave. Every wave owns distinct rows.
    constexpr int Wave = Heads == 64 ? Rows : 2 * Rows;
    static_assert(Wave % Rows == 0 && Wave % S == 0);
    int waves = (rows + Wave - 1) / Wave;
    for (int stage = 0; stage < waves + 2; ++stage) {
        barrier();
#ifdef __DAV_CUBE__
        // Each following TP1 V panel overlaps the scan of the previous
        // panel. The next stage barrier publishes V and Q/K together.
        if constexpr (Heads == 64) {
            if (stage > 0 && stage < row_tiles) {
                for (int t = lane; t < Heads; t += workers)
                    project_value<Heads, Rows>(x, xs, wv, wvs, raw, rows, stage * Heads + t);
            }
        }
        // TP8 uses 8 Q/K, 7 gate and 1 auxiliary job per panel. TP1
        // splits the 4096-channel decay expansion across 4 workers.
        constexpr int Parts = Heads == 64 ? 4 : 1;
        constexpr int QkTiles = Heads - Parts / 2, GateTiles = Heads - (Parts + 1) / 2;
        constexpr int InTiles = QkTiles + GateTiles + Parts, OutTiles = 32;
        static_assert(Wave / Rows * InTiles % 32 == 0);
        int inputs = stage < waves ? Wave / Rows * InTiles : 0;
        int outputs = stage >= 2 ? Wave / Rows * OutTiles : 0;
        int job = lane;
        for (; job < inputs; job += workers) {
            int row = stage * Wave + job / InTiles * Rows, tile = job % InTiles;
            int height = Heads == 64 && rows - row < Rows ? rows - row : Rows;
            auto in = z + row * Latent;
            auto sf = zs + row * (Latent / 32);
            if (tile < QkTiles)
                project_strip<Latent, P, QkTiles, Rows>(in, sf, wqk, wqks, raw + row * 2 * P, tile, 2 * P, height);
            else if (tile < QkTiles + GateTiles)
                project_strip<Latent, P, GateTiles, Rows>(in, sf, wg, wgs, gate + row * P, tile - QkTiles, P,
                                                          height);
            else {
                int part = tile - QkTiles - GateTiles;
                if (height < Rows)
                    auxiliary<Heads, Rows / 2, Parts>(c + row * Latent, wa, wb, wbet, g + row * Q, beta + row * BN,
                                                      part);
                else
                    auxiliary<Heads, Rows, Parts>(c + row * Latent, wa, wb, wbet, g + row * Q, beta + row * BN,
                                                  part);
            }
        }
        job -= inputs;
        for (; job < outputs; job += workers) {
            int row = (stage - 2) * Wave + job / OutTiles * Rows;
            int height = Heads == 64 && rows - row < Rows ? rows - row : Rows;
            project_strip<P, Hidden, OutTiles, Rows>(y + row * P, ys + row * (P / 32), wo, wos, out + row * Hidden,
                                                     job % OutTiles, Hidden, height);
        }
#elif defined(__DAV_VEC__)
        if (stage > 0 && stage <= waves) {
            int row = (stage - 1) * Wave;
            int count = rows - row < Wave ? rows - row : Wave;
            scan<Heads, S>(grid, raw + row * 2 * P, g + row * Q, beta + row * BN, gate + row * P, filter, pool, state, u,
                           k, d, ids + row / S, accepted + row / S, a, bias, norm, y + row * P, ys + row * (P / 32),
                           count / S, blocks, conv_pitch, state_pitch, u_pitch, k_pitch, d_pitch, scale, lower,
                           eps);
        }
#endif
    }
    pipe_barrier(PIPE_ALL);
}
