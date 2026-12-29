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
// Split the 960 latent columns into four equal strips for large groups.
// Short inputs use seven 128-column strips and one 64-column tail.
template <int Strips>
__aicore__ inline void project_latent(Grid grid, __gm__ uint8_t *x, __gm__ uint8_t *xs, __gm__ uint8_t *wc,
                                      __gm__ uint8_t *wcs, __gm__ float *raw, int rows) {
    static_assert(Strips == 4 || Strips == 8);
    constexpr int M = Strips == 4 ? 256 : 128;
    constexpr int N = Strips == 4 ? Latent / Strips : 128;
    int height = Strips == 4 ? rows / 8 : M;
    int panels = (rows + height - 1) / height;
    for (int job = grid.id; job < Strips * panels; job += grid.workers) {
        int row = job / Strips * height, n = job % Strips * N;
        int count = rows - row < height ? rows - row : height;
        auto in = x + row * Hidden;
        auto sf = xs + row * (Hidden / 32);
        auto dst = raw + row * Latent;
        if (n + N <= Latent)
            project_strip<Hidden, N, M>(in, sf, wc, wcs, dst, Latent, n, count);
        else
            project_strip<Hidden, 64, M>(in, sf, wc, wcs, dst, Latent, n, count);
    }
}

// TP8 keeps a single head of V above the Q/K and gate accumulators.
__aicore__ inline void project_head_value(__gm__ uint8_t *x, __gm__ uint8_t *xs, __gm__ uint8_t *wv,
                                          __gm__ uint8_t *wvs, int row, int h, int height) {
    Stripe<Hidden, DV> v{wv + h * DV * 32, wvs + h * DV * (Hidden / 32), 8 * DV};
    project<Hidden, DV, 128>(x + row * Hidden, xs + row * (Hidden / 32), v, height, accumulator(1));
}

// TP1 uses both halves of L0C for the two heads. Project V in 256-column strips.
__aicore__ inline void project_value(Grid grid, __gm__ uint8_t *x, __gm__ uint8_t *xs, __gm__ uint8_t *wv,
                                     __gm__ uint8_t *wvs, __gm__ float *value, int row, int height) {
    constexpr int Width = 64 * DV;
    for (int job = grid.id; job < Width / 256; job += grid.workers)
        project_strip<Hidden, 256, 128>(x + row * Hidden, xs + row * (Hidden / 32), wv, wvs, value + row * Width,
                                        Width, job * 256, height);
}

template <int P, int M>
__aicore__ inline void project_output(Grid grid, __gm__ uint8_t *y, __gm__ uint8_t *ys, __gm__ uint8_t *wo,
                                      __gm__ uint8_t *wos, __gm__ BF *out, int row, int count) {
    constexpr int Tiles = 32, Wide = (Hidden - Tiles * 128) / 16;
    static_assert(Wide * 144 + (Tiles - Wide) * 128 == Hidden);
    for (int job = grid.id; job < (count + M - 1) / M * Tiles; job += grid.workers) {
        int offset = job / Tiles * M, col = job % Tiles;
        int height = count - offset < M ? count - offset : M;
        int n = col < Wide ? col * 144 : Wide * 144 + (col - Wide) * 128;
        auto in = y + (row + offset) * P;
        auto sf = ys + (row + offset) * (P / 32);
        auto dst = out + (row + offset) * Hidden;
        if (col < Wide)
            project_strip<P, 144, M>(in, sf, wo, wos, dst, Hidden, n, height);
        else
            project_strip<P, 128, M>(in, sf, wo, wos, dst, Hidden, n, height);
    }
}

template <int Heads, int M>
__aicore__ inline void project_decay(Grid grid, __gm__ BF *c, __gm__ BF *wa, __gm__ BF *wb, __gm__ BF *wbet,
                                     __gm__ BF *g, __gm__ BF *beta, int begin, int end) {
    constexpr int Q = Heads * DK, BN = Heads < 16 ? 16 : Heads;
    constexpr int Parts = Heads == 64 ? 4 : 1;
    int panels = (end - begin + M - 1) / M;
    for (int job = grid.id; job < panels * Parts; job += grid.workers) {
        int row = begin + job / Parts * M, part = job % Parts;
        if (end - row < M)
            auxiliary<Heads, 64, Parts>(c + row * Latent, wa, wb, wbet, g + row * Q, beta + row * BN, part);
        else
            auxiliary<Heads, M, Parts>(c + row * Latent, wa, wb, wbet, g + row * Q, beta + row * BN, part);
    }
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
    constexpr int P = Heads * DV, Q = Heads * DK;
    constexpr int Rows = 128, Jobs = 32, ValueStride = Heads == 64 ? P : 0;
    constexpr int Wave = Heads == 8 ? 4 * Rows : Rows;
    static_assert(Rows % (4 * S) == 0 && (Heads == 8 || Heads == 64));
    int rows = batch * S;
    auto z = scratch;
    auto zs = z + rows * Latent;
    // No scan writes Y until all groups have finished reading raw C.
    constexpr int RawBytes = Latent * sizeof(float), YBytes = P + P / 32;
    constexpr int Reuse = RawBytes > YBytes ? RawBytes : YBytes;
    auto y = zs + rows * (Latent / 32);
    auto ys = y + rows * P;
    auto raw = (__gm__ float *)y;
    auto value = (__gm__ float *)(y + rows * Reuse);
    auto g = (__gm__ BF *)(value + rows * ValueStride);
    auto beta = g + rows * Q;

    // Stream groups of complete 128-row panels. Vector normalizes the
    // preceding group while Cube produces the next one. The last group
    // can overlap decay projection for the already normalized rows.
    constexpr int GroupRows = 8 * 256;
    int groups = Heads == 8 ? (rows + GroupRows - 1) / GroupRows : 1;
    int panels = (rows + Rows - 1) / Rows;
    const bool full_grid = grid.workers == Jobs;
    const bool defer_decay = Heads == 8 && full_grid && groups > 1;
#ifdef __DAV_CUBE__
    int prefix = (groups - 1) * panels / groups * Rows;
    if (defer_decay) {
        // Finish at least the first scan wave now. Leave at most one
        // 128-row tile per worker to overlap the first recurrence.
        int first = rows - Rows * Jobs;
        prefix = first > Wave ? first : Wave;
    }
#endif
    for (int stage = 0; stage <= groups; ++stage) {
#ifdef __DAV_CUBE__
        if (stage < groups) {
            int begin = stage * panels / groups * Rows;
            int end = stage + 1 == groups ? rows : (stage + 1) * panels / groups * Rows;
            if (Heads == 8 && rows > Wave)
                project_latent<4>(grid, x + begin * Hidden, xs + begin * (Hidden / 32), wc, wcs, raw + begin * Latent,
                                  end - begin);
            else
                project_latent<8>(grid, x, xs, wc, wcs, raw, rows);
        } else if constexpr (Heads == 8) {
            project_decay<Heads, Rows>(grid, c, wa, wb, wbet, g, beta, 0, prefix);
            // All supported TP8 shapes start with a complete 512-row wave.
            if (grid.id < Jobs)
                project_head_value(x, xs, wv, wvs, grid.id / Heads * Rows, grid.id % Heads, Rows);
        } else {
            project_value(grid, x, xs, wv, wvs, value, 0, Rows);
        }
#elif defined(__DAV_VEC__)
        if (stage > 0) {
            int begin = (stage - 1) * panels / groups * Rows;
            int end = stage == groups ? rows : stage * panels / groups * Rows;
            normalize_latent(grid, raw + begin * Latent, Latent, c + begin * Latent, gain, z + begin * Latent,
                             zs + begin * (Latent / 32), end - begin, eps);
        }
#endif
        // Step zero reads the already normalized prefix. Its barrier
        // also publishes the last latent group before scratch reuse.
        if (stage < groups || !defer_decay)
            end_stage();
    }
#ifdef __DAV_CUBE__
    // The TP8 tail uses 64-row decay tiles, preserving the prefetched V
    // tile in the upper half of L0C. TP1 may use the full accumulator.
    if (!defer_decay)
        project_decay<Heads, Heads == 8 ? 64 : Rows>(grid, c, wa, wb, wbet, g, beta, prefix, rows);
#endif

    // TP8 splits each head along rows. TP1 assigns two heads to a
    // cluster, one per subblock. Smaller grids take several rounds.
    // Both shapes may end with a 64-row panel.
    // All workers must see the remaining decay tiles before scan two.
    // On smaller grids idle subblocks join every global barrier.
    int first_local = defer_decay ? 2 : 1;
    int rounds = (Jobs + grid.workers - 1) / grid.workers;
    int steps = (rows + Wave - 1) / Wave * rounds;
    int row = 0, height = 0, h = 0;
    for (int step = 0; step < steps + 2; ++step) {
        if (height > 0) {
#ifdef __DAV_CUBE__
            publish_head<Heads>(height);
            // Send this head to its paired subblocks before waiting
            // for the preceding wave to become visible to Wo.
            if (full_grid && step > first_local)
                wait_flag_dev(PIPE_S, 1);
#elif defined(__DAV_VEC__)
            constexpr int BN = Heads < 16 ? 16 : Heads;
            int first = Heads == 8 ? row + grid.lane * (height / 2) : row;
            int head = Heads == 8 ? h : h + grid.lane;
            int count = Heads == 8 ? height / 2 : height;
            scan<Heads, S>(head, head_input<Heads>(), value + first * ValueStride, g + first * Q, beta + first * BN,
                           filter, pool, state, u, k, d, ids + first / S, accepted + first / S, a, bias, norm,
                           y + first * P, ys + first * (P / 32), count / S, blocks, conv_pitch, state_pitch,
                           u_pitch, k_pitch, d_pitch, scale, lower, eps);
#endif
        }
#ifdef __DAV_CUBE__
        if (defer_decay && step == 1)
            project_decay<Heads, Rows>(grid, c, wa, wb, wbet, g, beta, prefix, rows);
        // Every Wo stripe consumes all heads. The scan runs one step
        // behind the producer and the next barrier publishes its output.
        int ready = step - rounds - 1;
        if (ready >= 0 && ready % rounds == 0) {
            int first = ready / rounds * Wave;
            project_output<P, Heads == 8 ? 256 : Rows>(grid, y, ys, wo, wos, out, first,
                                                        rows - first < Wave ? rows - first : Wave);
        }
#endif
        height = 0;
        if (step < steps) {
            int begin = step / rounds * Wave;
            int size = rows - begin < Wave ? Rows / 2 : Rows;
            int job = step % rounds * grid.workers + grid.id;
#ifdef __DAV_CUBE__
            if constexpr (Heads == 64) {
                if (begin > 0 && step % rounds == 0)
                    project_value(grid, x, xs, wv, wvs, value, begin, size);
            }
#endif
            if (job < Jobs) {
                row = Heads == 8 ? begin + job / Heads * size : begin;
                h = Heads == 8 ? job % Heads : 2 * job;
                height = size;
#ifdef __DAV_CUBE__
                if (Heads == 8 && step > 0) {
                    project_head_value(x, xs, wv, wvs, row, h, height);
                    pipe_barrier(PIPE_ALL);
                }
                constexpr int TileHeads = Heads == 8 ? 1 : 2;
                for (int i = 0; i < TileHeads; ++i) {
                    int qcol = (h + i) * DK, gcol = (h + i) * DV;
                    HeadProjection head{wqk + qcol * 32, wqks + qcol * (Latent / 32), wg + gcol * 32,
                                        wgs + gcol * (Latent / 32), P};
                    project<Latent, HeadProjection::N, Rows>(z + row * Latent, zs + row * (Latent / 32), head,
                                                             height, accumulator(i));
                    if (i + 1 < TileHeads)
                        pipe_barrier(PIPE_ALL);
                }
#endif
            }
        }
        if (step < steps + 1)
            end_stage(full_grid && step >= first_local && step < steps);
    }
    pipe_barrier(PIPE_ALL);
}
