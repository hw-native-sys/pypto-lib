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

// ND activation tiles and output-major NZ weight tiles. Decay A and beta
// consume the same input panel. Load the two weight slices side by side
// in L1, then split their BF16 outputs in Fixpipe.
template <int M, int N, int Depth, int Panel, bool Pair = false>
__aicore__ inline void matmul(__gm__ BF *x, __gm__ BF *w, __gm__ BF *y, int tokens, int width,
                              __gm__ BF *wb = nullptr, __gm__ BF *beta = nullptr) {
    constexpr bool Unit = M == 256 && N == 256 && Depth == 7168;
    static_assert(!Pair || (N == Dim + 16 && Depth == 7168));
    constexpr int K = (M > 128 || N > 128) ? 64 : (M <= 64 && N <= 64 && Depth >= 256 ? 256 : 128);
    constexpr int Cslots = M * N * 4 <= 131072 ? 2 : 1;
    static_assert(Depth % Panel == 0 && Panel % K == 0);
    static_assert(2 * Panel * (M + N) * sizeof(BF) <= 512 * 1024);
    static_assert(2 * K * (M > N ? M : N) * sizeof(BF) <= 64 * 1024);
    static_assert(Cslots * M * N * sizeof(float) <= 256 * 1024);
    // The full L0C tile uses MAD/Fixpipe unit flags. Smaller products
    // release each accumulator explicitly, independently of the L1 banks.
    set_loop3_para(1);
    set_mte2_nz_para((uint64_t(M) << 32) | (1ULL << 16) | 1);
    for (int i = 0; i < 2; ++i) {
        auto e = static_cast<event_t>(i);
        set_flag(PIPE_MTE1, PIPE_MTE2, e);
        set_flag(PIPE_M, PIPE_MTE1, e);
        if (!Unit && i < Cslots)
            set_flag(PIPE_FIX, PIPE_M, e);
    }
    int ntiles = Pair ? 1 : width / N;
    int mtiles = (tokens + M - 1) / M;
    int count = ntiles * mtiles;
    int seq = 0;
    for (int job = get_block_idx(); job < count; job += get_block_num(), ++seq) {
        int row = job / ntiles * M, col = job % ntiles * N;
        int valid = tokens - row < M ? tokens - row : M;
        int cs = seq % Cslots;
        auto fc = static_cast<event_t>(cs);
        auto c0 = (__cc__ float *)(uintptr_t)(cs * M * N * 4);
        for (int k = 0; k < Depth; k += Panel) {
            int bank = (seq * (Depth / Panel) + k / Panel) & 1;
            auto ev = static_cast<event_t>(bank);
            auto a1 = (__cbuf__ uint16_t *)(uintptr_t)(bank * (M + N) * Panel * 2);
            auto b1 = a1 + M * Panel;
            wait_flag(PIPE_MTE1, PIPE_MTE2, ev);
            copy_gm_to_cbuf_multi_nd2nz(a1, (__gm__ uint16_t *)(x + row * Depth + k), 0, Depth * 2, 0, valid, Panel,
                                        0, false);
            if constexpr (Pair) {
                copy_gm_to_cbuf_align_v2((__cbuf__ uint8_t *)b1, (__gm__ uint8_t *)(w + k * Dim), 0, Panel / 16,
                                         Dim * 32, 0, 0, false, 0, Dim * 32, N * 32);
                copy_gm_to_cbuf_align_v2((__cbuf__ uint8_t *)(b1 + Dim * 16), (__gm__ uint8_t *)(wb + k * 16), 0,
                                         Panel / 16, 16 * 32, 0, 0, false, 0, 16 * 32, N * 32);
            } else {
                copy_gm_to_cbuf_align_v2((__cbuf__ uint8_t *)b1, (__gm__ uint8_t *)(w + k * width + col * 16), 0,
                                         Panel / 16, N * 32, 0, 0, false, 0, width * 32, N * 32);
            }
            set_flag(PIPE_MTE2, PIPE_MTE1, ev);
            wait_flag(PIPE_MTE2, PIPE_MTE1, ev);
            for (int j = 0; j < Panel; j += K) {
                int slot = ((k + j) / K) & 1;
                auto id = static_cast<event_t>(slot);
                auto a0 = (__ca__ uint16_t *)(uintptr_t)(slot * 32768);
                auto b0 = (__cb__ uint16_t *)(uintptr_t)(slot * 32768);
                wait_flag(PIPE_M, PIPE_MTE1, id);
                load_cbuf_to_ca(a0, a1 + j * M, 0, 0, M / 16, K / 16, M / 16, M / 16, false);
                load_cbuf_to_cb(b0, b1 + j * N, 0, 0, N / 16, K / 16, N / 16, N / 16, false);
                if (j + K == Panel)
                    set_flag(PIPE_MTE1, PIPE_MTE2, ev);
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
        uint64_t shape = (uint64_t(width) << 32) | (uint64_t(valid) << 16) | (uint64_t(Pair ? Dim : N) << 4);
        constexpr uint64_t mode = uint64_t(QuantMode_t::F322BF16);
        constexpr uint64_t ctrl =
            (1ULL << 43) | ((mode & 31) << 34) | (((mode >> 5) & 1) << 29) | (Unit ? (3ULL << 32) : 0) | M;
        copy_matrix_cc_to_gm(y + row * width + col, c0, shape, ctrl);
        if constexpr (Pair) {
            uint64_t beta_shape = (uint64_t(16) << 32) | (uint64_t(valid) << 16) | (uint64_t(16) << 4);
            copy_matrix_cc_to_gm(beta + row * 16, c0 + Dim * M, beta_shape, ctrl);
        }
        if constexpr (!Unit)
            set_flag(PIPE_FIX, PIPE_M, fc);
    }
    for (int i = 0; i < 2; ++i) {
        auto e = static_cast<event_t>(i);
        wait_flag(PIPE_MTE1, PIPE_MTE2, e);
        wait_flag(PIPE_M, PIPE_MTE1, e);
        if (!Unit && i < Cslots)
            wait_flag(PIPE_FIX, PIPE_M, e);
    }
    pipe_barrier(PIPE_ALL);
}

struct Tile {
    int m, n, depth, panel;
};
// Order breaks ties in favor of wider contiguous transfers.
constexpr Tile tiles[] = {{256, 256, 7168, 256}, {128, 256, 7168, 256}, {128, 128, 7168, 512},
                          {64, 128, 7168, 512},  {64, 64, 7168, 1024},  {256, 256, 128, 128},
                          {128, 256, 768, 256},  {256, 192, 7168, 256}, {128, 192, 7168, 256},
                          {64, 192, 7168, 256},  {32, 64, 7168, 1024},  {128, 128, 128, 128},
                          {64, 256, 768, 256}};
constexpr int TileCount = sizeof(tiles) / sizeof(Tile);

template <int Index = 0>
__aicore__ inline void dispatch(__gm__ BF *x, __gm__ BF *w, __gm__ BF *y, int tokens, int width, int choice) {
    if (choice == Index) {
        constexpr Tile t = tiles[Index];
        matmul<t.m, t.n, t.depth, t.panel>(x, w, y, tokens, width);
    } else if constexpr (Index + 1 < TileCount) {
        dispatch<Index + 1>(x, w, y, tokens, width, choice);
    }
}
} // namespace cp

extern "C" __global__ __cube__ void kimi_projection(__gm__ BF *x, __gm__ BF *w, __gm__ BF *y, int tokens, int width,
                                                    int choice) {
    cp::dispatch(x, w, y, tokens, width, choice);
}
extern "C" void run_projection(void *stream, BF *x, BF *w, BF *y, int tokens, int width, int depth, int workers) {
    // Estimate the critical worker's cost from the number of tile rounds.
    // Compare work with transfer volume and include per-panel overhead.
    // Coefficients are relative costs calibrated on Ascend 950DT.
    int choice = 0, best = 2147483647, blocks = 0;
    for (int i = 0; i < cp::TileCount; ++i) {
        auto t = cp::tiles[i];
        if (depth != t.depth || width % t.n)
            continue;
        int jobs = ((tokens + t.m - 1) / t.m) * (width / t.n);
        int rounds = (jobs + workers - 1) / workers;
        int loads = (t.m + t.n) * 80;
        int work = t.m * t.n;
        int cost = rounds * ((work > loads ? work : loads) + 12 * (t.m + t.n) + 1024);
        if (cost < best) {
            best = cost;
            choice = i;
            blocks = jobs < workers ? jobs : workers;
        }
    }
    kimi_projection<<<blocks, nullptr, stream>>>(x, w, y, tokens, width, choice);
}

extern "C" __global__ __cube__ void kimi_projection_pair(__gm__ BF *x, __gm__ BF *wa, __gm__ BF *wb, __gm__ BF *a,
                                                         __gm__ BF *b, int tokens, int m) {
    if (m == 256)
        cp::matmul<256, 144, 7168, 256, true>(x, wa, a, tokens, 128, wb, b);
    else if (m == 128)
        cp::matmul<128, 144, 7168, 256, true>(x, wa, a, tokens, 128, wb, b);
    else if (m == 64)
        cp::matmul<64, 144, 7168, 512, true>(x, wa, a, tokens, 128, wb, b);
    else
        cp::matmul<32, 144, 7168, 512, true>(x, wa, a, tokens, 128, wb, b);
}
extern "C" void run_projection_pair(void *stream, BF *x, BF *wa, BF *wb, BF *a, BF *b, int tokens, int workers) {
    // One output panel, so spread the work over rows.
    int m = 32;
    while (m < 256 && m * workers < tokens)
        m *= 2;
    int tasks = (tokens + m - 1) / m;
    int blocks = tasks < workers ? tasks : workers;
    kimi_projection_pair<<<blocks, nullptr, stream>>>(x, wa, wb, a, b, tokens, m);
}
