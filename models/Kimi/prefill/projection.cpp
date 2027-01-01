// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#include "block.hpp"

namespace cp {
struct Tile {
    int rows, cols, k, panel;
};

// Weights use [K/16, N, 16] order. With long K the activation and weight
// panels rotate independently, so each has four L1 banks and four events.
// The joint projection interleaves the two weight panels in L1. Keep its
// accumulator until both Fixpipe writes have read it.
template <int M, int N, int Depth, int K, int Panel, bool Pair = false, bool Slice = false>
__aicore__ inline void matmul(__gm__ BF *x, __gm__ BF *w, __gm__ BF *y, int tokens, int width,
                              __gm__ BF *wb = nullptr, __gm__ BF *beta = nullptr) {
    constexpr bool Independent = Depth == 7168 && !Pair;
    constexpr bool Unit = Independent || Depth == Dim;
    constexpr int Banks = Independent ? 4 : 2;
    constexpr int Cslots = M * N * sizeof(float) <= 128 * 1024 ? 2 : 1;
    static_assert(!Pair || (N == Dim + 16 && Depth == 7168));
    static_assert(Depth % Panel == 0 && Panel % K == 0);
    static_assert(Banks * Panel * (M + N) * sizeof(BF) <= 512 * 1024);
    static_assert(2 * K * (M > N ? M : N) * sizeof(BF) <= 64 * 1024);
    static_assert(Cslots * M * N * sizeof(float) <= 256 * 1024);

    set_loop3_para(1);
    set_mte2_nz_para((uint64_t(M) << 32) | (1ULL << 16) | 1);
    for (int i = 0; i < Banks; ++i) {
        auto e = static_cast<event_t>(i);
        set_flag(PIPE_MTE1, PIPE_MTE2, e);
        if constexpr (Independent)
            set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(i + Banks));
        if (i < 2)
            set_flag(PIPE_M, PIPE_MTE1, e);
        if (!Unit && i < Cslots)
            set_flag(PIPE_FIX, PIPE_M, e);
    }
    int ntiles = Pair || Slice ? 1 : width / N;
    int count = Slice ? 1 : ((tokens + M - 1) / M) * ntiles;
    int seq = 0;
    for (int job = Slice ? 0 : get_block_idx(); job < count; job += get_block_num(), ++seq) {
        int row = job / ntiles * M, col = job % ntiles * N;
        int valid = tokens - row < M ? tokens - row : M;
        int cs = seq % Cslots;
        auto fc = static_cast<event_t>(cs);
        auto c0 = (__cc__ float *)(uintptr_t)(cs * M * N * sizeof(float));
        for (int k = 0; k < Depth; k += Panel) {
            int bank = (seq * (Depth / Panel) + k / Panel) % Banks;
            auto ev = static_cast<event_t>(bank);
            auto ew = static_cast<event_t>(bank + Banks);
            auto a1 = (__cbuf__ uint16_t *)(uintptr_t)(bank * (M + N) * Panel * sizeof(BF));
            auto b1 = a1 + M * Panel;
            if constexpr (Independent) {
                wait_flag(PIPE_MTE1, PIPE_MTE2, ew);
                if constexpr (Slice && N == 16) {
                    copy_gm_to_cbuf_align_v2((__cbuf__ uint8_t *)b1, (__gm__ uint8_t *)(w + k * width), 0, 1,
                                             Panel * N * 2, 0, 0, false, 0, Panel * N * 2, Panel * N * 2);
                } else {
                    copy_gm_to_cbuf_align_v2((__cbuf__ uint8_t *)b1, (__gm__ uint8_t *)(w + k * width + col * 16),
                                             0, Panel / 16, N * 32, 0, 0, false, 0, width * 32, N * 32);
                }
                set_flag(PIPE_MTE2, PIPE_MTE1, ew);
            }
            wait_flag(PIPE_MTE1, PIPE_MTE2, ev);
            copy_gm_to_cbuf_multi_nd2nz(a1, (__gm__ uint16_t *)(x + row * Depth + k), 0, Depth * 2, 0, valid, Panel,
                                        0, false);
            if constexpr (Pair) {
                copy_gm_to_cbuf_align_v2((__cbuf__ uint8_t *)b1, (__gm__ uint8_t *)(w + k * Dim), 0, Panel / 16,
                                         Dim * 32, 0, 0, false, 0, Dim * 32, N * 32);
                copy_gm_to_cbuf_align_v2((__cbuf__ uint8_t *)(b1 + Dim * 16), (__gm__ uint8_t *)(wb + k * 16), 0,
                                         Panel / 16, 16 * 32, 0, 0, false, 0, 16 * 32, N * 32);
            } else if constexpr (!Independent) {
                copy_gm_to_cbuf_align_v2((__cbuf__ uint8_t *)b1, (__gm__ uint8_t *)(w + k * width + col * 16), 0,
                                         Panel / 16, N * 32, 0, 0, false, 0, width * 32, N * 32);
            }
            set_flag(PIPE_MTE2, PIPE_MTE1, ev);
            if constexpr (!Independent)
                wait_flag(PIPE_MTE2, PIPE_MTE1, ev);
            for (int j = 0; j < Panel; j += K) {
                int slot = ((k + j) / K) & 1;
                auto id = static_cast<event_t>(slot);
                auto a0 = (__ca__ uint16_t *)(uintptr_t)(slot * 32768);
                auto b0 = (__cb__ uint16_t *)(uintptr_t)(slot * 32768);
                wait_flag(PIPE_M, PIPE_MTE1, id);
                if (Independent && j == 0)
                    wait_flag(PIPE_MTE2, PIPE_MTE1, ev);
                load_cbuf_to_ca(a0, a1 + j * M, 0, 0, M / 16, K / 16, M / 16, M / 16, false);
                if (Independent && j + K == Panel)
                    set_flag(PIPE_MTE1, PIPE_MTE2, ev);
                if (Independent && j == 0)
                    wait_flag(PIPE_MTE2, PIPE_MTE1, ew);
                load_cbuf_to_cb(b0, b1 + j * N, 0, 0, N / 16, K / 16, N / 16, N / 16, false);
                if (j + K == Panel)
                    set_flag(PIPE_MTE1, PIPE_MTE2, Independent ? ew : ev);
                set_flag(PIPE_MTE1, PIPE_M, id);
                wait_flag(PIPE_MTE1, PIPE_M, id);
                if (!Unit && k + j == 0)
                    wait_flag(PIPE_FIX, PIPE_M, fc);
                int ctrl = Unit ? (k + j + K == Depth ? 3 : 2) : 0;
                mad(c0, (__ca__ BF *)a0, (__cb__ BF *)b0, M, K, N, ctrl, false, false, k + j == 0);
                set_flag(PIPE_M, PIPE_MTE1, id);
            }
        }
        if constexpr (!Unit)
            sync<PIPE_M, PIPE_FIX>();
        // Beta has only six useful columns. Write exactly those columns to
        // the compact ND tensor consumed by the preprocessing kernel.
        constexpr int Columns = Pair ? Dim : (Slice && N == 16 ? Heads : N);
        int stride = Slice && N == 16 ? Heads : width;
        uint64_t shape = (uint64_t(stride) << 32) | (uint64_t(valid) << 16) | (uint64_t(Columns) << 4);
        constexpr uint64_t mode = uint64_t(QuantMode_t::F322BF16);
        constexpr uint64_t ctrl =
            (1ULL << 43) | ((mode & 31) << 34) | (((mode >> 5) & 1) << 29) | (Unit ? (3ULL << 32) : 0) | M;
        copy_matrix_cc_to_gm(y + row * stride + col, c0, shape, ctrl);
        if constexpr (Pair) {
            uint64_t beta_shape = (uint64_t(Heads) << 32) | (uint64_t(valid) << 16) | (uint64_t(Heads) << 4);
            copy_matrix_cc_to_gm(beta + row * Heads, c0 + Dim * M, beta_shape, ctrl);
        }
        if constexpr (!Unit)
            set_flag(PIPE_FIX, PIPE_M, fc);
    }
    for (int i = 0; i < Banks; ++i) {
        auto e = static_cast<event_t>(i);
        wait_flag(PIPE_MTE1, PIPE_MTE2, e);
        if constexpr (Independent)
            wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(i + Banks));
        if (i < 2)
            wait_flag(PIPE_M, PIPE_MTE1, e);
        if (!Unit && i < Cslots)
            wait_flag(PIPE_FIX, PIPE_M, e);
    }
    pipe_barrier(PIPE_ALL);
}

// Break ties in favor of contiguous transfers and wider MAD operations.
constexpr Tile dense_tiles[] = {{128, 256, 64, 128}, {160, 192, 64, 128}, {256, 192, 64, 128},
                                {128, 288, 32, 128}, {128, 192, 64, 128}, {128, 144, 64, 128},
                                {128, 96, 128, 128}, {64, 128, 128, 128}, {32, 96, 128, 256}};
constexpr int DenseCount = sizeof(dense_tiles) / sizeof(Tile);

template <int I = 0>
__aicore__ inline void dense(__gm__ BF *x, __gm__ BF *w, __gm__ BF *y, int tokens, int width, int which) {
    if (which == I) {
        constexpr auto t = dense_tiles[I];
        matmul<t.rows, t.cols, 7168, t.k, t.panel>(x, w, y, tokens, width);
    } else if constexpr (I + 1 < DenseCount)
        dense<I + 1>(x, w, y, tokens, width, which);
}

// When the token count is small, each worker can own a whole narrow
// column strip. A separate worker computes beta from the same row tile.
constexpr Tile narrow_tiles[] = {{32, 32, 256, 512}, {32, 64, 256, 512}, {64, 64, 128, 128}, {128, 64, 128, 256}};
constexpr int NarrowCount = sizeof(narrow_tiles) / sizeof(Tile);
template <int I = 0>
__aicore__ inline void narrow(__gm__ BF *x, __gm__ BF *wa, __gm__ BF *wb, __gm__ BF *a, __gm__ BF *b, int tokens,
                              int which) {
    if (which == I) {
        constexpr auto t = narrow_tiles[I];
        constexpr int Strips = Dim / t.cols;
        int block = get_block_idx(), row = block / (Strips + 1) * t.rows, part = block % (Strips + 1);
        int valid = tokens - row < t.rows ? tokens - row : t.rows;
        if (part < Strips)
            matmul<t.rows, t.cols, 7168, t.k, t.panel, false, true>(x + row * 7168, wa + part * t.cols * 16,
                                                                    a + row * Dim + part * t.cols, valid, Dim);
        else
            matmul<t.rows, 16, 7168, t.k, t.panel, false, true>(x + row * 7168, wb, b + row * Heads, valid, 16);
    } else if constexpr (I + 1 < NarrowCount)
        narrow<I + 1>(x, wa, wb, a, b, tokens, which);
}
} // namespace cp

extern "C" __global__ __cube__ void kimi_projection(__gm__ BF *x, __gm__ BF *w, __gm__ BF *y, int tokens, int width,
                                                    int depth, int tile) {
    if (depth == 7168)
        cp::dense(x, w, y, tokens, width, tile);
    else if (depth == 128) {
        if (tile == 0)
            cp::matmul<160, 256, 128, 64, 128>(x, w, y, tokens, width);
        else
            cp::matmul<128, 128, 128, 128, 128>(x, w, y, tokens, width);
    } else {
        if (tile == 0)
            cp::matmul<128, 256, 768, 64, 256>(x, w, y, tokens, width);
        else
            cp::matmul<64, 256, 768, 64, 256>(x, w, y, tokens, width);
    }
}
extern "C" void run_projection(void *stream, BF *x, BF *w, BF *y, int tokens, int width, int depth, int workers) {
    // Compare the critical worker's compute and transfer costs for each
    // legal tile. The transfer coefficient is calibrated on Ascend 950DT.
    int choice = 0, best = 2147483647, blocks = 0;
    constexpr cp::Tile tail[] = {
        {160, 256, 64, 128}, {128, 128, 128, 128}, {128, 256, 64, 256}, {64, 256, 64, 256}};
    int options = depth == 7168 ? cp::DenseCount : 2;
    for (int i = 0; i < options; ++i) {
        auto t = depth == 7168 ? cp::dense_tiles[i] : tail[(depth == 128 ? 0 : 2) + i];
        if (width % t.cols)
            continue;
        int jobs = ((tokens + t.rows - 1) / t.rows) * (width / t.cols);
        int rounds = (jobs + workers - 1) / workers;
        int transfers = (t.rows + t.cols) * (depth == 7168 ? 80 : 70);
        int work = t.rows * t.cols;
        int score = rounds * (work > transfers ? work : transfers);
        if (score < best) {
            best = score;
            choice = i;
            blocks = workers < jobs ? workers : jobs;
        }
    }
    kimi_projection<<<blocks, nullptr, stream>>>(x, w, y, tokens, width, depth, choice);
}

extern "C" __global__ __cube__ void kimi_projection_pair(__gm__ BF *x, __gm__ BF *wa, __gm__ BF *wb, __gm__ BF *a,
                                                         __gm__ BF *b, int tokens, int tile) {
    if (tile < 0)
        cp::narrow(x, wa, wb, a, b, tokens, -1 - tile);
    else if (tile == 320)
        cp::matmul<320, 144, 7168, 32, 256, true>(x, wa, a, tokens, 128, wb, b);
    else if (tile == 128)
        cp::matmul<128, 144, 7168, 64, 256, true>(x, wa, a, tokens, 128, wb, b);
    else if (tile == 64)
        cp::matmul<64, 144, 7168, 64, 512, true>(x, wa, a, tokens, 128, wb, b);
    else
        cp::matmul<32, 144, 7168, 64, 512, true>(x, wa, a, tokens, 128, wb, b);
}
extern "C" void run_projection_pair(void *stream, BF *x, BF *wa, BF *wb, BF *a, BF *b, int tokens, int workers) {
    // Split the narrow columns when every tile fits in a single round.
    // Otherwise read the activation once for both projections.
    for (int i = 0; i < cp::NarrowCount; ++i) {
        auto t = cp::narrow_tiles[i];
        int tasks = ((tokens + t.rows - 1) / t.rows) * (cp::Dim / t.cols + 1);
        if (tasks <= workers) {
            kimi_projection_pair<<<tasks, nullptr, stream>>>(x, wa, wb, a, b, tokens, -1 - i);
            return;
        }
    }
    int rows = 32;
    while (rows < 256 && rows * workers < tokens)
        rows *= 2;
    if (rows == 256)
        rows = 320;
    int tasks = (tokens + rows - 1) / rows;
    int blocks = tasks < workers ? tasks : workers;
    kimi_projection_pair<<<blocks, nullptr, stream>>>(x, wa, wb, a, b, tokens, rows);
}
