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

// X [128,K] ND. W [N,K] stored as [K/16, round_up(N,16),16] in FRACTAL_NZ.
// The two 32 KiB L0 slots can be reused after the corresponding MAD retires.
template <int Cols, bool Local = false, class Output>
__aicore__ inline void project(__gm__ BF *x, __gm__ BF *w, __gm__ Output *y, int width, int depth, int tile,
                               __gm__ BF *expansion = nullptr) {

    constexpr int K = Cols > 128 ? 64 : 128;
    constexpr int Buffers = 2;

    set_loop3_para(1);
    set_mte2_nz_para((uint64_t(M) << 32) | (1ULL << 16) | 1);
    int col = tile * Cols;
    constexpr int InputPanel = Cols == 256 ? 256 : 512;
    static_assert(Buffers * sizeof(BF) * (M + Cols) * InputPanel <= 512 * 1024);
    static_assert(2 * sizeof(BF) * K * M <= 65536 && 2 * sizeof(BF) * K * Cols <= 65536);
    const int outer = depth == Hidden ? InputPanel : 256;
    for (int start = 0; start < depth; start += outer) {
        int bank = (start / outer) % Buffers;
        auto ev = static_cast<event_t>(bank);
        auto a1 = (__cbuf__ uint16_t *)(uintptr_t)(bank * outer * (M + Cols) * 2);
        auto b1 = a1 + M * outer;
        if (start >= Buffers * outer)
            wait_flag(PIPE_MTE1, PIPE_MTE2, ev);
        copy_gm_to_cbuf_multi_nd2nz(a1, (__gm__ uint16_t *)(x + start), 0, depth * 2, 0, M, outer, 0, false);
        copy_gm_to_cbuf_align_v2((__cbuf__ uint8_t *)b1, (__gm__ uint8_t *)(w + start * width + col * 16), 0,
                                 outer / 16, Cols * 32, 0, 0, false, 0, width * 32, Cols * 32);
        set_flag(PIPE_MTE2, PIPE_MTE1, ev);
        if constexpr (Local) {
            static_assert(Cols == D && Hidden % (2 * InputPanel) == 0);
            static_assert((P + M) * D <= (M + D) * InputPanel);
            if (start + outer == depth) {
                // The last A panel occupies bank 1. Reuse bank 0 for Wb
                // after MTE1 releases it, leaving room for the BF16 result.
                wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
                auto wb = (__cbuf__ uint8_t *)(M * D * sizeof(BF));
                copy_gm_to_cbuf_align_v2(wb, (__gm__ uint8_t *)expansion, 0, 1, P * D * 2, 0, 0, false, 0,
                                         P * D * 2, P * D * 2);
            }
        }
        wait_flag(PIPE_MTE2, PIPE_MTE1, ev);
        for (int inner = 0; inner < outer; inner += K) {
            int pos = start + inner;
            int slot = (pos / K) & 1;
            auto id = static_cast<event_t>(slot);
            auto a0 = (__ca__ uint16_t *)(uintptr_t)(slot * 32768);
            auto b0 = (__cb__ uint16_t *)(uintptr_t)(slot * 32768);
            if (pos >= 2 * K)
                wait_flag(PIPE_M, PIPE_MTE1, id);
            load_cbuf_to_ca(a0, a1 + inner * M, 0, 0, M / 16, K / 16, M / 16, M / 16, false);
            load_cbuf_to_cb(b0, b1 + inner * Cols, 0, 0, Cols / 16, K / 16, Cols / 16, Cols / 16, false);
            set_flag(PIPE_MTE1, PIPE_M, id);
            wait_flag(PIPE_MTE1, PIPE_M, id);
            mad((__cc__ float *)0, (__ca__ BF *)a0, (__cb__ BF *)b0, M, K, Cols, 0, false, false, pos == 0);
            if (pos + 2 * K < depth)
                set_flag(PIPE_M, PIPE_MTE1, id);
        }
        if (start + Buffers * outer < depth || (Local && start + 2 * outer == depth))
            set_flag(PIPE_MTE1, PIPE_MTE2, ev);
    }
    sync<PIPE_M, PIPE_FIX>();

    if constexpr (Local) {
        // Keep the BF16 decay bottleneck in NZ order in L1. The expansion
        // reads this block and the prefetched second weight.
        copy_matrix_cc_to_cbuf((__cbuf__ BF *)0, (__cc__ float *)0, 0, D, M, M * 16, M, 0, 0, 0,
                               QuantMode_t::F322BF16, 0, false, false, 0, 0, false, false, 0, false, false, false,
                               false, false, false);
        sync<PIPE_FIX, PIPE_MTE1>();

    } else {
        uint64_t shape = (uint64_t(width) << 32) | (uint64_t(M) << 16) | (uint64_t(Cols) << 4);
        constexpr uint64_t mode = sizeof(Output) == 4 ? 0 : uint64_t(QuantMode_t::F322BF16);
        constexpr uint64_t ctrl = (1ULL << 43) | ((mode & 31) << 34) | (((mode >> 5) & 1) << 29) | M;
        copy_matrix_cc_to_gm(y + col, (__cc__ float *)0, shape, ctrl);
        pipe_barrier(PIPE_ALL);
    }
}

// Use the prefetched decay expansion. Alternate 128-column L0B and L0C
// tiles while the preceding result is published.
__aicore__ inline void decay_b(__gm__ BF *out) {
    auto a1 = (__cbuf__ uint16_t *)0;
    auto b1 = a1 + M * D;
    auto a0 = (__ca__ uint16_t *)0;
    load_cbuf_to_ca(a0, a1, 0, 0, M / 16, D / 16, M / 16, M / 16, false);
    sync<PIPE_MTE2, PIPE_MTE1>();
    for (int h = 0; h < H; ++h) {
        int slot = h & 1;
        auto b0 = (__cb__ uint16_t *)(uintptr_t)(slot * 32768);
        auto c0 = (__cc__ float *)(uintptr_t)(slot * 65536);
        auto ev = static_cast<event_t>(slot);
        if (h >= 2)
            wait_flag(PIPE_M, PIPE_MTE1, ev);
        load_cbuf_to_cb(b0, b1 + h * D * 16, 0, 0, D / 16, D / 16, P / 16, D / 16, false);
        set_flag(PIPE_MTE1, PIPE_M, ev);
        wait_flag(PIPE_MTE1, PIPE_M, ev);
        if (h >= 2)
            wait_flag(PIPE_FIX, PIPE_M, ev);
        mad(c0, (__ca__ BF *)a0, (__cb__ BF *)b0, M, D, D, 0, false, false, true);
        if (h + 2 < H)
            set_flag(PIPE_M, PIPE_MTE1, ev);
        set_flag(PIPE_M, PIPE_FIX, ev);
        wait_flag(PIPE_M, PIPE_FIX, ev);
        uint64_t shape = (uint64_t(P) << 32) | (uint64_t(M) << 16) | (uint64_t(D) << 4);
        constexpr uint64_t mode = uint64_t(QuantMode_t::F322BF16);
        constexpr uint64_t ctrl = (1ULL << 43) | ((mode & 31) << 34) | (((mode >> 5) & 1) << 29) | M;
        copy_matrix_cc_to_gm(out + h * D, c0, shape, ctrl);
        if (h + 2 < H)
            set_flag(PIPE_FIX, PIPE_M, ev);
    }
    pipe_barrier(PIPE_ALL);
}

// Preload the next output weight while Vector consumes the last
// complete or partial wave. The first output tile can then read the
// resident weight from L1 and stream only its input.
constexpr int ONCols = 2 * D;
__aicore__ inline void cache_weight(__gm__ BF *w, int tile) {
    copy_gm_to_cbuf_align_v2((__cbuf__ uint8_t *)0, (__gm__ uint8_t *)(w + tile * ONCols * 16), 0, P / 16,
                             ONCols * 32, 0, 0, false, 0, Hidden * 32, ONCols * 32);
}
__aicore__ inline void cached_projection(__gm__ BF *x, __gm__ BF *out, int tile) {
    constexpr int N = ONCols, Panel = 256, K = 64;
    static_assert((N * P + 2 * M * Panel) * sizeof(BF) <= 512 * 1024);
    set_loop3_para(1);
    set_mte2_nz_para((uint64_t(M) << 32) | (1ULL << 16) | 1);
    auto b1 = (__cbuf__ uint16_t *)0;
    for (int start = 0; start < P; start += Panel) {
        int bank = (start / Panel) & 1;
        auto ev = static_cast<event_t>(bank);
        auto a1 = b1 + N * P + bank * M * Panel;
        if (start >= 2 * Panel)
            wait_flag(PIPE_MTE1, PIPE_MTE2, ev);
        copy_gm_to_cbuf_multi_nd2nz(a1, (__gm__ uint16_t *)(x + start), 0, P * 2, 0, M, Panel, 0, false);
        set_flag(PIPE_MTE2, PIPE_MTE1, ev);
        wait_flag(PIPE_MTE2, PIPE_MTE1, ev);
        for (int j = 0; j < Panel; j += K) {
            int k = start + j;
            int slot = (k / K) & 1;
            auto id = static_cast<event_t>(slot);
            auto a0 = (__ca__ uint16_t *)(uintptr_t)(slot * 32768);
            auto b0 = (__cb__ uint16_t *)(uintptr_t)(slot * 32768);
            if (k >= 2 * K)
                wait_flag(PIPE_M, PIPE_MTE1, id);
            load_cbuf_to_ca(a0, a1 + j * M, 0, 0, M / 16, K / 16, M / 16, M / 16, false);
            load_cbuf_to_cb(b0, b1 + k * N, 0, 0, N / 16, K / 16, N / 16, N / 16, false);
            if (j + K == Panel && start + 2 * Panel < P)
                set_flag(PIPE_MTE1, PIPE_MTE2, ev);
            set_flag(PIPE_MTE1, PIPE_M, id);
            wait_flag(PIPE_MTE1, PIPE_M, id);
            mad((__cc__ float *)0, (__ca__ BF *)a0, (__cb__ BF *)b0, M, K, N, 0, false, false, k == 0);
            if (k + 2 * K < P)
                set_flag(PIPE_M, PIPE_MTE1, id);
        }
    }
    sync<PIPE_M, PIPE_FIX>();
    uint64_t shape = (uint64_t(Hidden) << 32) | (uint64_t(M) << 16) | (uint64_t(N) << 4);
    constexpr uint64_t mode = uint64_t(QuantMode_t::F322BF16);
    constexpr uint64_t ctrl = (1ULL << 43) | ((mode & 31) << 34) | (((mode >> 5) & 1) << 29) | M;
    copy_matrix_cc_to_gm(out + tile * N, (__cc__ float *)0, shape, ctrl);
    pipe_barrier(PIPE_ALL);
}

// QKV and gate consume four L1 panels in rotation. Independent event
// ranges let MTE2 refill a weight panel as soon as its own L0B load
// finishes. MTE1 can continue loading the corresponding activations.
template <int N, class T>
__aicore__ inline void project_input(__gm__ BF *x, __gm__ BF *w, __gm__ T *out, int width, int tile) {
    constexpr int K = N > 128 ? 64 : 128;
    constexpr int Step = 128, Banks = 4;
    static_assert(Hidden % Step == 0 && Step % K == 0);
    static_assert(Banks * Step * (M + N) * sizeof(BF) <= 512 * 1024);
    static_assert(2 * sizeof(BF) * K * (M > N ? M : N) <= 65536);
    set_loop3_para(1);
    set_mte2_nz_para((uint64_t(M) << 32) | (1ULL << 16) | 1);
    for (int i = 0; i < 2 * Banks; ++i)
        set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(i));
    for (int i = 0; i < 2; ++i)
        set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(i));
    for (int k = 0; k < Hidden; k += Step) {
        int bank = (k / Step) % Banks;
        auto xev = static_cast<event_t>(bank);
        auto wev = static_cast<event_t>(Banks + bank);
        auto a = (__cbuf__ uint16_t *)(uintptr_t)(bank * M * Step * 2);
        auto b = (__cbuf__ uint16_t *)(uintptr_t)((Banks * M + bank * N) * Step * 2);
        wait_flag(PIPE_MTE1, PIPE_MTE2, wev);
        copy_gm_to_cbuf_align_v2((__cbuf__ uint8_t *)b, (__gm__ uint8_t *)(w + k * width + tile * N * 16), 0,
                                 Step / 16, N * 32, 0, 0, false, 0, width * 32, N * 32);
        set_flag(PIPE_MTE2, PIPE_MTE1, wev);
        wait_flag(PIPE_MTE1, PIPE_MTE2, xev);
        copy_gm_to_cbuf_multi_nd2nz(a, (__gm__ uint16_t *)(x + k), 0, Hidden * 2, 0, M, Step, 0, false);
        set_flag(PIPE_MTE2, PIPE_MTE1, xev);
        for (int j = 0; j < Step; j += K) {
            int pos = k + j;
            int slot = (pos / K) & 1;
            auto id = static_cast<event_t>(slot);
            auto a0 = (__ca__ uint16_t *)(uintptr_t)(slot * 32768);
            auto b0 = (__cb__ uint16_t *)(uintptr_t)(slot * 32768);
            wait_flag(PIPE_M, PIPE_MTE1, id);
            if (j == 0)
                wait_flag(PIPE_MTE2, PIPE_MTE1, xev);
            load_cbuf_to_ca(a0, a + j * M, 0, 0, M / 16, K / 16, M / 16, M / 16, false);
            if (j + K == Step)
                set_flag(PIPE_MTE1, PIPE_MTE2, xev);
            if (j == 0)
                wait_flag(PIPE_MTE2, PIPE_MTE1, wev);
            load_cbuf_to_cb(b0, b + j * N, 0, 0, N / 16, K / 16, N / 16, N / 16, false);
            if (j + K == Step)
                set_flag(PIPE_MTE1, PIPE_MTE2, wev);
            set_flag(PIPE_MTE1, PIPE_M, id);
            wait_flag(PIPE_MTE1, PIPE_M, id);
            mad((__cc__ float *)0, (__ca__ BF *)a0, (__cb__ BF *)b0, M, K, N, 0, false, false, pos == 0);
            set_flag(PIPE_M, PIPE_MTE1, id);
        }
    }
    sync<PIPE_M, PIPE_FIX>();
    uint64_t shape = (uint64_t(width) << 32) | (uint64_t(M) << 16) | (uint64_t(N) << 4);
    constexpr uint64_t mode = sizeof(T) == 4 ? 0 : uint64_t(QuantMode_t::F322BF16);
    constexpr uint64_t ctrl = (1ULL << 43) | ((mode & 31) << 34) | (((mode >> 5) & 1) << 29) | M;
    copy_matrix_cc_to_gm(out + tile * N, (__cc__ float *)0, shape, ctrl);
    for (int i = 0; i < 2 * Banks; ++i)
        wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(i));
    for (int i = 0; i < 2; ++i)
        wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(i));
    pipe_barrier(PIPE_ALL);
}

// Reuse one 128 x 768 activation tile across a strip of output columns.
__aicore__ inline void output_strip(__gm__ BF *x, __gm__ BF *w, __gm__ BF *out, int start, int count) {
    constexpr int N = 256, K = 64, Panel = 128;
    constexpr int Banks = 4;
    static_assert(sizeof(BF) * (P * M + Banks * Panel * N) <= 512 * 1024);
    static_assert(P % Panel == 0 && Panel % K == 0);
    auto a1 = (__cbuf__ uint16_t *)0;
    set_loop3_para(1);
    set_mte2_nz_para((uint64_t(M) << 32) | (1ULL << 16) | 1);
    for (int b = 0; b < Banks; ++b)
        set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(b));
    for (int b = 0; b < 2; ++b) {
        set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(b));
        set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(b));
    }
    for (int tile = 0; tile < count; ++tile) {
        auto c0 = (__cc__ float *)(uintptr_t)((tile & 1) * M * N * 4);
        auto publish = static_cast<event_t>(tile & 1);
        for (int k = 0; k < P; k += Panel) {
            int bank = (tile * (P / Panel) + k / Panel) % Banks;
            auto ev = static_cast<event_t>(bank);
            auto b1 = a1 + M * P + bank * Panel * N;
            wait_flag(PIPE_MTE1, PIPE_MTE2, ev);
            if (tile == 0)
                copy_gm_to_cbuf_multi_nd2nz(a1 + k * M, (__gm__ uint16_t *)(x + k), 0, P * 2, 0, M, Panel, 0,
                                            false);
            copy_gm_to_cbuf_align_v2((__cbuf__ uint8_t *)b1,
                                     (__gm__ uint8_t *)(w + k * Hidden + (start + tile) * N * 16), 0, Panel / 16,
                                     N * 32, 0, 0, false, 0, Hidden * 32, N * 32);
            set_flag(PIPE_MTE2, PIPE_MTE1, ev);
            wait_flag(PIPE_MTE2, PIPE_MTE1, ev);
            for (int j = 0; j < Panel; j += K) {
                int slot = ((k + j) / K) & 1;
                auto id = static_cast<event_t>(slot);
                auto a0 = (__ca__ uint16_t *)(uintptr_t)(slot * 32768);
                auto b0 = (__cb__ uint16_t *)(uintptr_t)(slot * 32768);
                wait_flag(PIPE_M, PIPE_MTE1, id);
                load_cbuf_to_ca(a0, a1 + (k + j) * M, 0, 0, M / 16, K / 16, M / 16, M / 16, false);
                load_cbuf_to_cb(b0, b1 + j * N, 0, 0, N / 16, K / 16, N / 16, N / 16, false);
                if (j + K == Panel)
                    set_flag(PIPE_MTE1, PIPE_MTE2, ev);
                set_flag(PIPE_MTE1, PIPE_M, id);
                wait_flag(PIPE_MTE1, PIPE_M, id);
                if (k + j == 0)
                    wait_flag(PIPE_FIX, PIPE_M, publish);
                mad(c0, (__ca__ BF *)a0, (__cb__ BF *)b0, M, K, N, 0, false, false, k + j == 0);
                set_flag(PIPE_M, PIPE_MTE1, id);
            }
        }
        sync<PIPE_M, PIPE_FIX>();
        constexpr uint64_t shape = (uint64_t(Hidden) << 32) | (uint64_t(M) << 16) | (uint64_t(N) << 4);
        constexpr uint64_t mode = uint64_t(QuantMode_t::F322BF16);
        constexpr uint64_t ctrl = (1ULL << 43) | ((mode & 31) << 34) | (((mode >> 5) & 1) << 29) | M;
        copy_matrix_cc_to_gm(out + (start + tile) * N, c0, shape, ctrl);
        set_flag(PIPE_FIX, PIPE_M, publish);
    }
    for (int b = 0; b < Banks; ++b)
        wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(b));
    for (int b = 0; b < 2; ++b) {
        wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(b));
        wait_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(b));
    }
    pipe_barrier(PIPE_ALL);
}
