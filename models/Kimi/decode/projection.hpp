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

// Packed weights are [K/16, N, 16] BF16. After the last input
// panel, the lower 320 KiB are free for the decay bottleneck.
constexpr int ExpansionBase = 320 * 1024;
// On dav-3510, bypass L2 for weights read only once from GM.
constexpr int BypassL2 = 4;

// Use the prefetched decay expansion. Alternate 128-column L0B and L0C
// tiles while the preceding result is published.
template <int Height = M> __aicore__ inline void decay_b(__gm__ BF *out) {
    static_assert(Height * D * sizeof(float) <= 128 * 1024);
    auto a1 = (__cbuf__ uint16_t *)0;
    auto b1 = (__cbuf__ uint16_t *)(ExpansionBase);
    auto a0 = (__ca__ uint16_t *)0;
    load_cbuf_to_ca(a0, a1, 0, 0, Height / 16, D / 16, Height / 16, Height / 16, false);
    sync<PIPE_MTE2, PIPE_MTE1>();
    for (int h = 0; h < H; ++h) {
        int slot = h & 1;
        auto b0 = (__cb__ uint16_t *)(uintptr_t)(slot * 32768);
        auto c0 = (__cc__ float *)(uintptr_t)(slot * 131072);
        auto ev = static_cast<event_t>(slot);
        if (h >= 2)
            wait_flag(PIPE_M, PIPE_MTE1, ev);
        load_cbuf_to_cb(b0, b1 + h * D * 16, 0, 0, D / 16, D / 16, P / 16, D / 16, false);
        set_flag(PIPE_MTE1, PIPE_M, ev);
        wait_flag(PIPE_MTE1, PIPE_M, ev);
        if (h >= 2)
            wait_flag(PIPE_FIX, PIPE_M, ev);
        mad(c0, (__ca__ BF *)a0, (__cb__ BF *)b0, Height, D, D, 0, false, false, true);
        if (h + 2 < H)
            set_flag(PIPE_M, PIPE_MTE1, ev);
        set_flag(PIPE_M, PIPE_FIX, ev);
        wait_flag(PIPE_M, PIPE_FIX, ev);
        uint64_t shape = (uint64_t(P) << 32) | (uint64_t(Height) << 16) | (uint64_t(D) << 4);
        constexpr uint64_t mode = uint64_t(QuantMode_t::F322BF16);
        constexpr uint64_t ctrl = (1ULL << 43) | ((mode & 31) << 34) | (((mode >> 5) & 1) << 29) | Height;
        copy_matrix_cc_to_gm(out + h * D, c0, shape, ctrl);
        if (h + 2 < H)
            set_flag(PIPE_FIX, PIPE_M, ev);
    }
    pipe_barrier(PIPE_ALL);
}

// A lone wave can prefetch Wo while the Vector workers run.
// Longer pipelines reuse Wo throughout the output-only stages.
constexpr int ONCols = Hidden / LastTiles;
static_assert(Hidden == LastTiles * ONCols);
__aicore__ inline void cache_weight(__gm__ BF *w, int tile) {
    copy_gm_to_cbuf_align_v2((__cbuf__ uint8_t *)0, (__gm__ uint8_t *)(w + tile * ONCols * 16), 0, P / 16,
                             ONCols * 32, 0, 0, false, BypassL2, Hidden * 32, ONCols * 32);
}

// R=1 leaves its first output tile in the upper half of L0C until
// the final Vector consumers release the partials stored in GM.
constexpr int HeldOffset = 128 * 1024;
template <int Height>
__aicore__ inline void publish_output(__gm__ BF *out, __cc__ float *c) {
    constexpr uint64_t shape = (uint64_t(Hidden) << 32) | (uint64_t(Height) << 16) | (uint64_t(ONCols) << 4);
    constexpr uint64_t mode = uint64_t(QuantMode_t::F322BF16);
    constexpr uint64_t ctrl = (1ULL << 43) | (Height > M ? (3ULL << 32) : 0) | ((mode & 31) << 34) |
                              (((mode >> 5) & 1) << 29) | Height;
    copy_matrix_cc_to_gm(out, c, shape, ctrl);
}

// Stream the last output waves through a stationary Wo panel.
// Each assigned worker owns all M tiles for its N panel in these waves.
template <int Height, int Window = 4 * Height, bool Tail = false, bool Hold = false>
__aicore__ inline void last_projection(__gm__ BF *x, __gm__ BF *w, __gm__ BF *out, int first, int count, int tile,
                                       bool fill) {
    static_assert(Window > 0);
    // On the two short R=1 tiles, one input transfer feeds two L0 loads.
    constexpr int N = ONCols, K = 64, Step = Height <= 80 ? 128 : K;
    constexpr int Banks = Height > M ? 4 : 512 / Step;
    static_assert(P % Step == 0 && Step % K == 0);
    static_assert(!Hold || Height * N * sizeof(float) <= HeldOffset);
    // Use the M/FIX unit flags when two FP32 accumulators do not fit.
    constexpr bool Unit = Height > 128;
    static_assert(Wave == 2 && P % K == 0);
    static_assert((N * P + Height * Step * Banks) * sizeof(BF) <= 512 * 1024);
    set_loop3_para(1);
    set_mte2_nz_para((uint64_t(Height) << 32) | (1ULL << 16) | 1);
    auto weight = (__cbuf__ uint16_t *)0;
    for (int b = 0; b < Banks; ++b)
        set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(b));
    for (int b = 0; b < 2; ++b)
        set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(b));
    for (int i = 0; i < count; ++i) {
        int row = (Tail ? first : first * Height) + i * Height;
        auto input = x + (row % Window) * P;
        int offset = Unit ? 0 : (i & 1) * Height * N * sizeof(float);
        auto c = (__cc__ float *)(uintptr_t)(Hold ? HeldOffset : offset);
        for (int k = 0; k < P; k += K) {
            int slot = (i * (P / Step) + k / Step) % Banks;
            auto ev = static_cast<event_t>(slot);
            auto a = weight + N * P + slot * Height * Step;
            if (k % Step == 0) {
                wait_flag(PIPE_MTE1, PIPE_MTE2, ev);
                if (fill && !i)
                    copy_gm_to_cbuf_align_v2((__cbuf__ uint8_t *)(weight + k * N),
                                             (__gm__ uint8_t *)(w + tile * N * 16 + k * Hidden), 0, Step / 16,
                                             N * 32, 0, 0, false, (first == 0 ? BypassL2 : 0), Hidden * 32, N * 32);
                copy_gm_to_cbuf_multi_nd2nz(a, (__gm__ uint16_t *)(input + k), 0, P * 2, 0, Height, Step, 0, false);
                set_flag(PIPE_MTE2, PIPE_MTE1, ev);
            }
            int part = (k / K) & 1;
            auto id = static_cast<event_t>(part);
            auto a0 = (__ca__ uint16_t *)(uintptr_t)(part * 32768);
            auto b0 = (__cb__ uint16_t *)(uintptr_t)(part * 32768);
            if (k % Step == 0)
                wait_flag(PIPE_MTE2, PIPE_MTE1, ev);
            wait_flag(PIPE_M, PIPE_MTE1, id);
            load_cbuf_to_ca(a0, a + (k % Step) * Height, 0, 0, Height / 16, K / 16, Height / 16, Height / 16, false);
            if ((k + K) % Step == 0)
                set_flag(PIPE_MTE1, PIPE_MTE2, ev);
            load_cbuf_to_cb(b0, weight + k * N, 0, 0, N / 16, K / 16, N / 16, N / 16, false);
            set_flag(PIPE_MTE1, PIPE_M, id);
            wait_flag(PIPE_MTE1, PIPE_M, id);
            mad(c, (__ca__ BF *)a0, (__cb__ BF *)b0, Height, K, N, Unit ? (k + K == P ? 3 : 2) : 0, false, false,
                k == 0);
            set_flag(PIPE_M, PIPE_MTE1, id);
        }
        if constexpr (!Unit)
            sync<PIPE_M, PIPE_FIX>();
        if constexpr (!Hold)
            publish_output<Height>(out + row * Hidden + tile * N, c);
    }
    for (int b = 0; b < Banks; ++b)
        wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(b));
    for (int b = 0; b < 2; ++b)
        wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(b));
    pipe_barrier(PIPE_ALL);
}

// Reuse both L1 panels between waves with the same row stride,
// weight strip and worker assignment.
constexpr int ReadAhead = 2;
constexpr int FromL1 = 1;
// The first steady wave changes the column split. Only the
// activation panels have identical shapes on the two sides.
constexpr int NextX = 4;
constexpr int PreviousX = 8;

template <int Rows, int Depth>
__aicore__ inline void fetch_rows(__cbuf__ uint16_t *panel, __gm__ BF *x, event_t ev, bool read) {
    wait_flag(PIPE_MTE1, PIPE_MTE2, ev);
    if (read)
        copy_gm_to_cbuf_multi_nd2nz(panel, (__gm__ uint16_t *)x, 0, Hidden * 2, 0, Rows, Depth, 0, false);
    set_flag(PIPE_MTE2, PIPE_MTE1, ev);
}

// Separate X and W ring events let MTE2 refill a panel as soon as
// its last corresponding L0A or L0B load has completed.
template <int N, int Height = M, bool Local = false, class T, int Depth = Hidden>
__aicore__ inline void project_input(__gm__ BF *x, __gm__ BF *w, __gm__ T *out, int width, int tile, int reuse = 0,
                                     __gm__ BF *expansion = nullptr, __gm__ BF *beta_weight = nullptr,
                                     __gm__ BF *beta_output = nullptr, __gm__ BF *end_weight = nullptr,
                                     __gm__ float *end_raw = nullptr) {
    constexpr int K = N > 128 || Height > 128 ? 64 : 128;
    // Keep the two narrow projections together in L1. Three banks
    // leave enough space for the subsequent expansion on tall tiles.
    static_assert(Depth == Hidden || (Depth == Hidden / 2 && !Local && Height == M && sizeof(T) == 4));
    constexpr bool Partial = Depth != Hidden;
    constexpr bool End = N == D + 32;
    constexpr bool Narrow = N == D + 16 || End;
    static_assert(!Narrow || Local);
    constexpr int Step = 128;
    constexpr int Banks = (Narrow && Height == 256) ? 3 : 4;
    // A short tile uses one weight transfer per two K iterations.
    // Keep the 128-wide activation reads and MMAD order unchanged.
    constexpr bool Short = Height == M / 2 || (Height == M && (N == 112 || N == 96));
    constexpr int WeightStep = Short ? 2 * Step : Step;
    constexpr int XSlots = Short ? 5 : Banks, WSlots = Short ? 3 : Banks;
    constexpr int Events = XSlots + WSlots;
    constexpr int PanelBytes = (Height * Step * XSlots + N * WeightStep * WSlots) * sizeof(BF);
    static_assert(Depth % WeightStep == 0 && (!Short || K == Step));
    static_assert(Events <= 8);
    constexpr bool Wide = Height == 256 && N >= 192;
    // The 224-column tiles cover half the rows of a 256-row wave.
    // Its last 96 columns cover all rows. Both advance by 256 rows.
    constexpr bool Paired = (!Partial && Height == M && N == 224) || (Height == 2 * M && N == 96);
    constexpr bool Carry = Wide || Paired;
    constexpr int RowStep = Paired ? 2 * M : Wave * Height;
    constexpr int Panels = Paired ? 4 : 3;
    static_assert(!Carry || Banks >= Panels);
    static_assert(Depth % Step == 0 && Step % K == 0);
    static_assert(PanelBytes <= 512 * 1024);
    static_assert(!Carry || (!Short && XSlots == WSlots));
    static_assert(2 * sizeof(BF) * K * (Height > N ? Height : N) <= 65536);
    set_loop3_para(1);
    set_mte2_nz_para((uint64_t(Height) << 32) | (1ULL << 16) | 1);
    for (int i = 0; i < Events; ++i)
        set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(i));
    for (int i = 0; i < 2; ++i)
        set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(i));
    for (int k = 0; k < Depth; k += Step) {
        int bx = (k / Step) % XSlots, bw = (k / WeightStep) % WSlots;
        auto xev = static_cast<event_t>(bx);
        auto wev = static_cast<event_t>(XSlots + bw);
        auto a = (__cbuf__ uint16_t *)(uintptr_t)(bx * Height * Step * 2);
        auto b = (__cbuf__ uint16_t *)(uintptr_t)((XSlots * Height * Step + bw * N * WeightStep) * 2);
        bool read_weight = !Carry || !(reuse & FromL1) || k >= Panels * Step;
        bool read_x = !Carry || !(reuse & (FromL1 | PreviousX)) || k >= Panels * Step;
        if constexpr (Short)
            fetch_rows<Height, Step>(a, x + k, xev, read_x);
        if (k % WeightStep == 0) {
            wait_flag(PIPE_MTE1, PIPE_MTE2, wev);
            if constexpr (Narrow) {
                copy_gm_to_cbuf_align_v2((__cbuf__ uint8_t *)b, (__gm__ uint8_t *)(w + k * D), 0, WeightStep / 16,
                                         D * 32, 0, 0, false, 0, D * 32, N * 32);
                copy_gm_to_cbuf_align_v2((__cbuf__ uint8_t *)(b + D * 16), (__gm__ uint8_t *)(beta_weight + k * 16),
                                         0, WeightStep / 16, 16 * 32, 0, 0, false, 0, 16 * 32, N * 32);
                if constexpr (End)
                    copy_gm_to_cbuf_align_v2((__cbuf__ uint8_t *)(b + (D + 16) * 16),
                                             (__gm__ uint8_t *)(end_weight + k * (3 * P)), 0, WeightStep / 16,
                                             16 * 32, 0, 0, false, 0, 3 * P * 32, N * 32);
            } else if constexpr (Local || N == 16)
                copy_gm_to_cbuf_align_v2((__cbuf__ uint8_t *)b, (__gm__ uint8_t *)(w + k * width), 0, 1,
                                         WeightStep * N * 2, 0, 0, false, 0, WeightStep * N * 2,
                                         WeightStep * N * 2);
            else if (read_weight)
                copy_gm_to_cbuf_align_v2((__cbuf__ uint8_t *)b, (__gm__ uint8_t *)(w + k * width + tile * N * 16),
                                         0, WeightStep / 16, N * 32, 0, 0, false, Partial ? BypassL2 : 0,
                                         width * 32, N * 32);
            set_flag(PIPE_MTE2, PIPE_MTE1, wev);
        }
        if constexpr (!Short)
            fetch_rows<Height, Step>(a, x + k, xev, read_x);
        if constexpr (Local) {
            // Store Wb above both panel rings. Only its first consumer waits for it.
            static_assert(PanelBytes <= ExpansionBase && ExpansionBase + P * D * 2 <= 512 * 1024);
            if (k + (Short ? 2 : 3) * Step == Hidden) {
                auto wb = (__cbuf__ uint8_t *)ExpansionBase;
                copy_gm_to_cbuf_align_v2(wb, (__gm__ uint8_t *)expansion, 0, 1, P * D * 2, 0, 0, false, 0,
                                         P * D * 2, P * D * 2);
            }
        }

        for (int j = 0; j < Step; j += K) {
            int pos = k + j;
            int slot = (pos / K) & 1;
            auto id = static_cast<event_t>(slot);
            auto a0 = (__ca__ uint16_t *)(uintptr_t)(slot * 32768);
            auto b0 = (__cb__ uint16_t *)(uintptr_t)(slot * 32768);
            wait_flag(PIPE_M, PIPE_MTE1, id);
            if (j == 0)
                wait_flag(PIPE_MTE2, PIPE_MTE1, xev);
            load_cbuf_to_ca(a0, a + j * Height, 0, 0, Height / 16, K / 16, Height / 16, Height / 16, false);
            if (j + K == Step)
                set_flag(PIPE_MTE1, PIPE_MTE2, xev);
            if (pos % WeightStep == 0)
                wait_flag(PIPE_MTE2, PIPE_MTE1, wev);
            load_cbuf_to_cb(b0, b + (pos % WeightStep) * N, 0, 0, N / 16, K / 16, N / 16, N / 16, false);
            if ((pos + K) % WeightStep == 0)
                set_flag(PIPE_MTE1, PIPE_MTE2, wev);
            set_flag(PIPE_MTE1, PIPE_M, id);
            wait_flag(PIPE_MTE1, PIPE_M, id);
            mad((__cc__ float *)0, (__ca__ BF *)a0, (__cb__ BF *)b0, Height, K, N,
                Wide ? (pos + K == Depth ? 3 : 2) : 0, false, false, pos == 0);
            set_flag(PIPE_M, PIPE_MTE1, id);
        }
    }
    if constexpr (!Wide)
        sync<PIPE_M, PIPE_FIX>();
    if constexpr (Local) {
        if constexpr (Narrow) {
            constexpr uint64_t shape = (uint64_t(16) << 32) | (uint64_t(Height) << 16) | (uint64_t(16) << 4);
            constexpr uint64_t mode = uint64_t(QuantMode_t::F322BF16);
            constexpr uint64_t ctrl = (1ULL << 43) | ((mode & 31) << 34) | (((mode >> 5) & 1) << 29) | Height;
            copy_matrix_cc_to_gm(beta_output, (__cc__ float *)(uintptr_t)(D * Height * 4), shape, ctrl);
        }
        if constexpr (End) {
            constexpr uint64_t shape = (uint64_t(3 * P) << 32) | (uint64_t(Height) << 16) | (uint64_t(16) << 4);
            constexpr uint64_t ctrl = (1ULL << 43) | Height;
            copy_matrix_cc_to_gm(end_raw, (__cc__ float *)(uintptr_t)((D + 16) * Height * sizeof(float)), shape,
                                 ctrl);
        }
        // Preserve the BF16 rounding point between the two projections.
        copy_matrix_cc_to_cbuf((__cbuf__ BF *)0, (__cc__ float *)0, 0, D, Height, Height * 16, Height, 0, 0, 0,
                               QuantMode_t::F322BF16, 0, false, false, 0, 0, false, false, 0, false, false, false,
                               false, false, false);
    } else {
        uint64_t shape = (uint64_t(width) << 32) | (uint64_t(Height) << 16) | (uint64_t(N) << 4);
        constexpr uint64_t mode = sizeof(T) == 4 ? 0 : uint64_t(QuantMode_t::F322BF16);
        constexpr uint64_t ctrl =
            (1ULL << 43) | (Wide ? (3ULL << 32) : 0) | ((mode & 31) << 34) | (((mode >> 5) & 1) << 29) | Height;
        copy_matrix_cc_to_gm(out + tile * N, (__cc__ float *)0, shape, ctrl);
    }
    if constexpr (Carry) {
        // Each ring slot is free once its last L0 load has completed.
        // Do not wait for the other panels before refilling that slot.
        for (int bank = 0; bank < Banks; ++bank) {
            int k = bank * Step;
            auto a = (__cbuf__ uint16_t *)(uintptr_t)(bank * Height * Step * 2);
            auto b = (__cbuf__ uint16_t *)(uintptr_t)((Banks * Height + bank * N) * Step * 2);
            wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(bank));
            if (bank < Panels && (reuse & (ReadAhead | NextX))) {
                copy_gm_to_cbuf_multi_nd2nz(a, (__gm__ uint16_t *)(x + RowStep * Hidden + k), 0, Hidden * 2, 0,
                                            Height, Step, 0, false);
            }
            wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(bank + Banks));
            if (bank < Panels && (reuse & ReadAhead)) {
                copy_gm_to_cbuf_align_v2((__cbuf__ uint8_t *)b, (__gm__ uint8_t *)(w + k * width + tile * N * 16),
                                         0, Step / 16, N * 32, 0, 0, false, 0, width * 32, N * 32);
            }
        }
    } else {
        for (int i = 0; i < Events; ++i)
            wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(i));
    }
    for (int i = 0; i < 2; ++i)
        wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(i));
    if constexpr (Local)
        sync<PIPE_FIX, PIPE_MTE1>();
    else
        pipe_barrier(PIPE_ALL);
}

// Reuse a full activation tile across a strip of output columns.
template <int Height = M>
__aicore__ inline void output_strip(__gm__ BF *x, __gm__ BF *w, __gm__ BF *out, int start, int count) {
    constexpr int N = Hidden / OutputTiles, K = Height == M ? 128 : 64, Panel = 128;
    static_assert(N * OutputTiles == Hidden);
    constexpr int Banks = 1024 / Height;
    static_assert(2 * Height * N * sizeof(float) <= 256 * 1024);
    static_assert(sizeof(BF) * (P * Height + Banks * Panel * N) <= 512 * 1024);
    static_assert(P % Panel == 0 && Panel % K == 0);
    auto a1 = (__cbuf__ uint16_t *)0;
    set_loop3_para(1);
    set_mte2_nz_para((uint64_t(Height) << 32) | (1ULL << 16) | 1);
    for (int b = 0; b < Banks; ++b)
        set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(b));
    for (int b = 0; b < 2; ++b) {
        set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(b));
        set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(b));
    }
    for (int tile = 0; tile < count; ++tile) {
        auto c0 = (__cc__ float *)(uintptr_t)(((tile & 1) * Height * N * 4));
        auto publish = static_cast<event_t>(tile & 1);
        for (int k = 0; k < P; k += Panel) {
            int bank = (tile * (P / Panel) + k / Panel) % Banks;
            auto ev = static_cast<event_t>(bank);
            auto b1 = a1 + Height * P + bank * Panel * N;
            wait_flag(PIPE_MTE1, PIPE_MTE2, ev);
            if (tile == 0)
                copy_gm_to_cbuf_multi_nd2nz(a1 + k * Height, (__gm__ uint16_t *)(x + k), 0, P * 2, 0, Height, Panel,
                                            0, false);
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
                load_cbuf_to_ca(a0, a1 + (k + j) * Height, 0, 0, Height / 16, K / 16, Height / 16, Height / 16,
                                false);
                load_cbuf_to_cb(b0, b1 + j * N, 0, 0, N / 16, K / 16, N / 16, N / 16, false);
                if (j + K == Panel)
                    set_flag(PIPE_MTE1, PIPE_MTE2, ev);
                set_flag(PIPE_MTE1, PIPE_M, id);
                wait_flag(PIPE_MTE1, PIPE_M, id);
                if (k + j == 0)
                    wait_flag(PIPE_FIX, PIPE_M, publish);
                mad(c0, (__ca__ BF *)a0, (__cb__ BF *)b0, Height, K, N, 0, false, false, k + j == 0);
                set_flag(PIPE_M, PIPE_MTE1, id);
            }
        }
        sync<PIPE_M, PIPE_FIX>();
        constexpr uint64_t shape = (uint64_t(Hidden) << 32) | (uint64_t(Height) << 16) | (uint64_t(N) << 4);
        constexpr uint64_t mode = uint64_t(QuantMode_t::F322BF16);
        constexpr uint64_t ctrl = (1ULL << 43) | ((mode & 31) << 34) | (((mode >> 5) & 1) << 29) | Height;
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
