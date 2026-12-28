// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include "cce.hpp"

template <int M, int N, class T>
__aicore__ inline void write_tile(__gm__ T *out, int width, __cc__ float *tile, int rows = M) {
    uint64_t shape = (uint64_t(width) << 32) | (uint64_t(rows) << 16) | (uint64_t(N) << 4);
    constexpr uint64_t mode = sizeof(T) == 4 ? 0 : uint64_t(QuantMode_t::F322BF16);
    uint64_t ctrl = (1ULL << 43) | ((mode & 31) << 34) | (((mode >> 5) & 1) << 29) | rows;
    copy_matrix_cc_to_gm(out, tile, shape, ctrl);
}

// Each scale pair covers a 64-column slice of K. Transpose the two
// ND exponent planes once per tile and keep them above the data ring.
template <int Depth, int N, int M, class T>
__aicore__ inline void project(__gm__ uint8_t *x, __gm__ uint8_t *xs, __gm__ uint8_t *w, __gm__ uint8_t *ws,
                               __gm__ T *out, int width, int stride, int rows) {
    constexpr int K = Depth == Latent ? 192 : (N > 128 ? 128 : 256);
    constexpr int Banks = 4, Pairs = Depth / 64, ScaleBase = Banks * (M + N) * K;
    static_assert(Depth % K == 0 && K % 64 == 0);
    static_assert((M + N) * (Banks * K + Depth / 32) <= 512 * 1024);
    static_assert(K * M <= 32768 && K * N <= 32768);
    auto sa = (__cbuf__ uint16_t *)ScaleBase;
    auto sb = sa + M * Pairs;
    set_loop3_para(1);
    set_mte2_nz_para((uint64_t(Pairs) << 32) | (1ULL << 16) | 1);
    copy_gm_to_cbuf_multi_dn2nz(sa, (__gm__ uint16_t *)xs, 0, Pairs * 2, 0, Pairs, rows, 0, false);
    copy_gm_to_cbuf_multi_dn2nz(sb, (__gm__ uint16_t *)ws, 0, Pairs * 2, 0, Pairs, N, 0, false);
    set_mte2_nz_para((uint64_t(rows) << 32) | (1ULL << 16) | 1);
    for (int i = 0; i < Banks; ++i)
        set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(i));
    for (int i = 0; i < 2; ++i)
        set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(i));
    for (int k = 0; k < Depth; k += K) {
        int bank = (k / K) % Banks, slot = (k / K) % 2;
        auto ev = static_cast<event_t>(bank);
        auto id = static_cast<event_t>(slot);
        auto a = (__cbuf__ uint8_t *)(uintptr_t)(bank * (M + N) * K);
        auto b = a + M * K;
        auto a0 = (__ca__ uint8_t *)(uintptr_t)(slot * 32768);
        auto b0 = (__cb__ uint8_t *)(uintptr_t)(slot * 32768);
        wait_flag(PIPE_MTE1, PIPE_MTE2, ev);
        copy_gm_to_cbuf_multi_nd2nz(a, x + k, 0, Depth, 0, rows, K, 0, false);
        copy_gm_to_cbuf_align_v2(b, w + k * width, 0, K / 32, N * 32, 0, 0, false, 0, width * 32, N * 32);
        set_flag(PIPE_MTE2, PIPE_MTE1, ev);
        wait_flag(PIPE_MTE2, PIPE_MTE1, ev);
        wait_flag(PIPE_M, PIPE_MTE1, id);
        load_cbuf_to_ca(a0, a, 0, 0, rows / 16, K / 32, rows / 16, rows / 16, false);
        load_cbuf_to_cb(b0, b, 0, 0, N / 16, K / 32, N / 16, N / 16, false);
        load_cbuf_to_ca_mx(slot * 2048, sa, 0, k / 64, rows / 16, K / 64, Pairs, K / 64);
        load_cbuf_to_cb_mx(slot * 2048, sb, 0, k / 64, N / 16, K / 64, Pairs, K / 64);
        set_flag(PIPE_MTE1, PIPE_MTE2, ev);
        set_flag(PIPE_MTE1, PIPE_M, id);
        wait_flag(PIPE_MTE1, PIPE_M, id);
        mad_mx((__cc__ float *)0, (__ca__ float8_e4m3_t *)a0, (__cb__ float8_e4m3_t *)b0, rows, K, N, 0, false,
               false, k == 0);
        set_flag(PIPE_M, PIPE_MTE1, id);
    }
    sync<PIPE_M, PIPE_FIX>();
    write_tile<M, N>(out, stride, (__cc__ float *)0, rows);
    for (int i = 0; i < Banks; ++i)
        wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(i));
    for (int i = 0; i < 2; ++i)
        wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(i));
    pipe_barrier(PIPE_ALL);
}

// Four 160-column strips cover the same width as five 128-column strips.
// Keep each strip contiguous across Q/K, gate and output projection jobs.
template <int Depth, int Width, int Tiles, int M, class T>
__aicore__ inline void project_strip(__gm__ uint8_t *x, __gm__ uint8_t *xs, __gm__ uint8_t *w, __gm__ uint8_t *ws,
                                     __gm__ T *out, int panel, int stride, int height) {
    constexpr int Wide = (Width - Tiles * 128) / 32;
    static_assert(0 <= Wide && Wide <= Tiles && Wide * 160 + (Tiles - Wide) * 128 == Width);
    int n = panel < Wide ? panel * 160 : Wide * 160 + (panel - Wide) * 128;
    w += n * 32;
    ws += n * (Depth / 32);
    if (panel < Wide)
        project<Depth, 160, M>(x, xs, w, ws, out + n, Width, stride, height);
    else
        project<Depth, 128, M>(x, xs, w, ws, out + n, Width, stride, height);
}

// A and beta share a BF16 latent panel. FIX rounds the 64-channel
// bottleneck into L1 before the second decay projection.
template <int Heads, int M, int Parts>
__aicore__ inline void auxiliary(__gm__ BF *x, __gm__ BF *wa, __gm__ BF *wb, __gm__ BF *wbet, __gm__ BF *decay,
                                 __gm__ BF *beta, int part) {
    constexpr int BN = Heads < 16 ? 16 : Heads, N = DK + BN, K = 192;
    static_assert((M + N) * Latent * 2 <= 512 * 1024 && K * N * 2 <= 65536);
    auto a = (__cbuf__ uint16_t *)0;
    auto b = a + M * Latent;
    set_loop3_para(1);
    set_mte2_nz_para((uint64_t(M) << 32) | (1ULL << 16) | 1);
    copy_gm_to_cbuf_multi_nd2nz(a, (__gm__ uint16_t *)x, 0, Latent * 2, 0, M, Latent, 0, false);
    copy_gm_to_cbuf_align_v2((__cbuf__ uint8_t *)b, (__gm__ uint8_t *)wa, 0, Latent / 16, DK * 32, 0, 0, false, 0,
                             DK * 32, N * 32);
    copy_gm_to_cbuf_align_v2((__cbuf__ uint8_t *)(b + DK * 16), (__gm__ uint8_t *)wbet, 0, Latent / 16, BN * 32, 0,
                             0, false, 0, BN * 32, N * 32);
    sync<PIPE_MTE2, PIPE_MTE1>();
    for (int k = 0; k < Latent; k += K) {
        load_cbuf_to_ca((__ca__ uint16_t *)0, a + k * M, 0, 0, M / 16, K / 16, M / 16, M / 16, false);
        load_cbuf_to_cb((__cb__ uint16_t *)0, b + k * N, 0, 0, N / 16, K / 16, N / 16, N / 16, false);
        sync<PIPE_MTE1, PIPE_M>();
        mad((__cc__ float *)0, (__ca__ BF *)0, (__cb__ BF *)0, M, K, N, 0, false, false, k == 0);
        sync<PIPE_M, PIPE_MTE1>();
    }
    sync<PIPE_M, PIPE_FIX>();
    // Each worker keeps its own copy of the small intermediate in L1.
    // Only the first publishes beta. The decay column ranges are disjoint.
    if (part == 0)
        write_tile<M, BN>(beta, BN, (__cc__ float *)(M * DK * 4));
    copy_matrix_cc_to_cbuf((__cbuf__ BF *)0, (__cc__ float *)0, 0, DK, M, M * 16, M, 0, 0, 0, QuantMode_t::F322BF16,
                           0, false, false, 0, 0, false, false, 0, false, false, false, false, false, false);
    pipe_barrier(PIPE_ALL);
    load_cbuf_to_ca((__ca__ uint16_t *)0, a, 0, 0, M / 16, DK / 16, M / 16, M / 16, false);
    // Stream B through L1 and rotate L0B and L0C independently of the writeback.
    constexpr int Width = Heads * DK, Strip = 256, PerWorker = Width / Parts;
    constexpr int Banks = PerWorker / Strip < 4 ? 2 : 4;
    static_assert(Width % (Parts * Strip) == 0);
    static_assert((M * Latent + Banks * DK * Strip) * sizeof(BF) <= 512 * 1024);
    static_assert(2 * M * Strip * sizeof(float) <= 256 * 1024);
    static_assert(2 * DK * Strip * sizeof(BF) <= 64 * 1024);
    for (int i = 0; i < Banks; ++i)
        set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(i));
    for (int i = 0; i < 2; ++i) {
        set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(i));
        set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(i));
    }
    for (int i = 0; i < PerWorker / Strip; ++i) {
        int n = part * PerWorker + i * Strip;
        auto ev = static_cast<event_t>(i % Banks);
        auto slot = static_cast<event_t>(i % 2);
        auto input = b + (i % Banks) * DK * Strip;
        auto b0 = (__cb__ uint16_t *)(uintptr_t)((i % 2) * DK * Strip * sizeof(BF));
        auto c0 = (__cc__ float *)(uintptr_t)((i % 2) * M * Strip * sizeof(float));
        wait_flag(PIPE_MTE1, PIPE_MTE2, ev);
        copy_gm_to_cbuf_align_v2((__cbuf__ uint8_t *)input, (__gm__ uint8_t *)(wb + n * 16), 0, DK / 16, Strip * 32,
                                 0, 0, false, 0, Width * 32, Strip * 32);
        set_flag(PIPE_MTE2, PIPE_MTE1, ev);
        wait_flag(PIPE_MTE2, PIPE_MTE1, ev);
        wait_flag(PIPE_M, PIPE_MTE1, slot);
        load_cbuf_to_cb(b0, input, 0, 0, Strip / 16, DK / 16, Strip / 16, Strip / 16, false);
        set_flag(PIPE_MTE1, PIPE_MTE2, ev);
        set_flag(PIPE_MTE1, PIPE_M, slot);
        wait_flag(PIPE_MTE1, PIPE_M, slot);
        wait_flag(PIPE_FIX, PIPE_M, slot);
        mad(c0, (__ca__ BF *)0, (__cb__ BF *)b0, M, DK, Strip, 0, false, false, true);
        set_flag(PIPE_M, PIPE_MTE1, slot);
        set_flag(PIPE_M, PIPE_FIX, slot);
        wait_flag(PIPE_M, PIPE_FIX, slot);
        write_tile<M, Strip>(decay + n, Width, c0);
        set_flag(PIPE_FIX, PIPE_M, slot);
    }
    for (int i = 0; i < Banks; ++i)
        wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(i));
    for (int i = 0; i < 2; ++i) {
        wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(i));
        wait_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(i));
    }
    pipe_barrier(PIPE_ALL);
}
