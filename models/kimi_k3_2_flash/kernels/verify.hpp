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
// A TP8 group spans eight row panels. TP1 and short TP8
// shapes use fixed row tiles, with a shorter last tile when needed.
template <int M, int N>
__aicore__ inline void project_latent(Grid grid, __gm__ uint8_t *x, __gm__ uint8_t *xs, __gm__ uint8_t *wc,
                                      __gm__ uint8_t *wcs, __gm__ float *raw, int rows, bool reuse = false) {
    static_assert((M == 256 && N == 240) || (M == 128 && (N == 128 || N == 240)));
    constexpr int Strips = (Latent + N - 1) / N;
    int height = M == 256 ? rows / 8 : M;
    int panels = (rows + height - 1) / height;
    for (int job = grid.id; job < Strips * panels; job += grid.workers) {
        int row = job / Strips * height, n = job % Strips * N;
        int count = rows - row < height ? rows - row : height;
        auto in = x + row * Hidden;
        auto sf = xs + row * (Hidden / 32);
        auto dst = raw + row * Latent;
        if (n + N <= Latent)
            project_strip<Hidden, N, M>(in, sf, wc, wcs, dst, Latent, n, count, false, reuse);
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
                                      __gm__ uint8_t *wos, __gm__ BF *out, int row, int count, bool interleaved = false,
                                      bool resident = false) {
    constexpr int Tiles = 32, Wide = (Hidden - Tiles * 128) / 16;
    static_assert(Wide * 144 + (Tiles - Wide) * 128 == Hidden);
    for (int job = grid.id; job < (count + M - 1) / M * Tiles; job += grid.workers) {
        int offset = job / Tiles * M, col = job % Tiles;
        int height = count - offset < M ? count - offset : M;
        int n = col < Wide ? col * 144 : Wide * 144 + (col - Wide) * 128;
        auto in = y + (row + offset) * P;
        auto sf = ys + (row + offset) * (P / 32);
        auto dst = out + (row + offset) * Hidden;
        // On a full grid this worker always owns the same columns.
        bool reuse = grid.workers == Tiles && (resident || offset > 0);
        if (col < Wide)
            project_strip<P, 144, M>(in, sf, wo, wos, dst, Hidden, n, height, interleaved, reuse);
        else
            project_strip<P, 128, M>(in, sf, wo, wos, dst, Hidden, n, height, interleaved, reuse);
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

    const bool full_grid = grid.workers == Jobs;
    bool defer_decay = false;
#ifdef __DAV_CUBE__
    int prefix = 0;
#endif
    if constexpr (Heads == 64) {
        // TP1 fits in one latent group. Stage the first pair of value
        // heads per worker in GM while Vector normalizes all rows.
#ifdef __DAV_CUBE__
        if (rows > 512)
            project_latent<128, 240>(grid, x, xs, wc, wcs, raw, rows);
        else
            project_latent<128, 128>(grid, x, xs, wc, wcs, raw, rows);
#endif
        end_stage();
#ifdef __DAV_CUBE__
        project_value(grid, x, xs, wv, wvs, value, 0, Rows);
#elif defined(__DAV_VEC__)
        normalize_latent(grid, raw, Latent, c, gain, z, zs, rows, eps);
#endif
        end_stage();
#ifdef __DAV_CUBE__
        project_decay<Heads, Rows>(grid, c, wa, wb, wbet, g, beta, 0, rows);
#endif
    } else {
        // TP8 streams complete panels. Vector normalizes the preceding
        // group while Cube projects the next one.
        constexpr int GroupRows = 8 * 256;
        int groups = (rows + GroupRows - 1) / GroupRows;
        int panels = (rows + Rows - 1) / Rows;
        defer_decay = full_grid && groups > 1;
#ifdef __DAV_CUBE__
        prefix = (groups - 1) * panels / groups * Rows;
        if (defer_decay) {
            // Finish at least the first scan. Leave at most one decay
            // tile per worker for the first recurrence.
            int first = rows - Rows * Jobs;
            prefix = first > Wave ? first : Wave;
        }
#endif
        for (int stage = 0; stage <= groups; ++stage) {
#ifdef __DAV_CUBE__
            if (stage < groups) {
                int begin = stage * panels / groups * Rows;
                int end = (stage + 1) * panels / groups * Rows;
                if (rows > Wave)
                    project_latent<256, 240>(grid, x + begin * Hidden, xs + begin * (Hidden / 32), wc, wcs,
                                             raw + begin * Latent, end - begin, full_grid && stage > 0);
                else
                    project_latent<128, 128>(grid, x, xs, wc, wcs, raw, rows);
            } else {
                project_decay<Heads, Rows>(grid, c, wa, wb, wbet, g, beta, 0, prefix);
                if (grid.id < Jobs)
                    project_head_value(x, xs, wv, wvs, grid.id / Heads * Rows, grid.id % Heads, Rows);
            }
#elif defined(__DAV_VEC__)
            if (stage > 0) {
                int begin = (stage - 1) * panels / groups * Rows;
                int end = stage * panels / groups * Rows;
                normalize_latent(grid, raw + begin * Latent, Latent, c + begin * Latent, gain, z + begin * Latent,
                                 zs + begin * (Latent / 32), end - begin, eps);
            }
#endif
            // The first input projection only reads normalized rows.
            // Its barrier publishes the last latent group before reuse.
            if (stage < groups || !defer_decay)
                end_stage();
        }
#ifdef __DAV_CUBE__
        // Preserve the prefetched V tile in the upper half of L0C.
        if (!defer_decay)
            project_decay<Heads, 64>(grid, c, wa, wb, wbet, g, beta, prefix, rows);
#endif
    }

    // TP8 splits each head along rows. TP1 assigns two heads to a
    // cluster, one per subblock. Smaller grids take several rounds.
    // Both shapes may end with a 64-row panel.
    // All workers must see the remaining decay tiles before scan two.
    // On smaller grids idle subblocks join every global barrier.
    int first_local = defer_decay ? 2 : 1;
    int rounds = (Jobs + grid.workers - 1) / grid.workers;
    int steps = (rows + Wave - 1) / Wave * rounds;
    static_assert(Heads != 8 || Wave == 2 * OutputTail::Tile);
    const bool tail = Heads == 8 && full_grid && rows % Wave == 0;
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
            bool partial = tail && step == steps;
            // Pack each lane's first chunk into the lower Wo tile.
            int last = rows - Wave;
            int dest = partial ? last + (first - last) / 2 : first;
            scan<Heads, S>(head, head_input<Heads>(), value + first * ValueStride, g + first * Q, beta + first * BN,
                           filter, pool, state, u, k, d, ids + first / S, accepted + first / S, a, bias, norm,
                           y + dest * P, ys + dest * (P / 32), count / S, blocks, conv_pitch, state_pitch,
                           u_pitch, k_pitch, d_pitch, scale, lower, eps, partial);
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
            if (tail && step == steps + 1) {
                int second = first + OutputTail::Tile;
                project_output<P, OutputTail::Tile>(grid, y + second * P, ys + second * (P / 32), wo, wos,
                                                     out + (first + OutputTail::Chunk) * Hidden, 0,
                                                     OutputTail::Tile, true, true);
            } else {
                int count = rows - first < Wave ? rows - first : Wave;
                project_output<P, Heads == 8 ? 256 : Rows>(grid, y, ys, wo, wos, out, first, count, false, first > 0);
            }
        }
        if (tail && step == steps) {
            // All heads must finish their first chunk. The Vector
            // subblocks continue with the second chunk independently.
            wait_intra_block(PIPE_S, OutputTail::Signal);
            wait_intra_block(PIPE_S, OutputTail::Signal + 16);
            ffts_cross_core_sync(PIPE_FIX, (1u << 8) | 1u);
            wait_flag_dev(PIPE_S, 1);
            project_output<P, OutputTail::Tile>(grid, y, ys, wo, wos, out, rows - Wave, OutputTail::Tile, true,
                                                 steps > 1);
        }
#endif
        height = 0;
        if (step < steps) {
            int begin = step / rounds * Wave;
            int size = rows - begin < Wave ? Rows / 2 : Rows;
            int job = step % rounds * grid.workers + grid.id;
#ifdef __DAV_CUBE__
            if constexpr (Heads == 64) {
                // The first scan has no Wo. Use its spare time for
                // the next two V tiles before Wo enters the pipeline.
                if (begin > 0 && step % rounds == 0) {
                    if (!full_grid || step != 2)
                        project_value(grid, x, xs, wv, wvs, value, begin, size);
                    if (full_grid && step == 1 && rows >= 3 * Rows)
                        project_value(grid, x, xs, wv, wvs, value, 2 * Rows, Rows);
                }
            }
#endif
            if (job < Jobs) {
                row = Heads == 8 ? begin + job / Heads * size : begin;
                h = Heads == 8 ? job % Heads : 2 * job;
                height = size;
#ifdef __DAV_CUBE__
                // Successive projections use disjoint L0C halves. The
                // project epilogue already releases the L1 and L0 slots.
                if (Heads == 8 && step > 0)
                    project_head_value(x, xs, wv, wvs, row, h, height);
                constexpr int TileHeads = Heads == 8 ? 1 : 2;
                for (int i = 0; i < TileHeads; ++i) {
                    int qcol = (h + i) * DK, gcol = (h + i) * DV;
                    HeadProjection head{wqk + qcol * 32, wqks + qcol * (Latent / 32), wg + gcol * 32,
                                        wgs + gcol * (Latent / 32), P};
                    project<Latent, HeadProjection::N, Rows>(z + row * Latent, zs + row * (Latent / 32), head,
                                                             height, accumulator(i));
                }
#endif
            }
        }
        if (step < steps + 1)
            end_stage(full_grid && step >= first_local && step < steps);
    }
    pipe_barrier(PIPE_ALL);
}
