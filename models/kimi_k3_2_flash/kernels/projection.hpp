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
__aicore__ inline void write_tile(__gm__ T *out, int width, __cc__ float *tile, int rows = M, int pitch = 0) {
    uint64_t shape = (uint64_t(width) << 32) | (uint64_t(rows) << 16) | (uint64_t(N) << 4);
    constexpr uint64_t mode = sizeof(T) == 4 ? 0 : uint64_t(QuantMode_t::F322BF16);
    uint64_t ctrl = (1ULL << 43) | ((mode & 31) << 34) | (((mode >> 5) & 1) << 29) | (pitch ? pitch : rows);
    copy_matrix_cc_to_gm(out, tile, shape, ctrl);
}

template <int Depth, int N> struct Stripe {
    __gm__ uint8_t *w;
    __gm__ uint8_t *ws;
    int width;

    __aicore__ inline void load_scales(__cbuf__ uint16_t *dst) {
        constexpr int Pairs = Depth / 64;
        copy_gm_to_cbuf_multi_dn2nz(dst, (__gm__ uint16_t *)ws, 0, Pairs * 2, 0, Pairs, N, 0, false);
    }

    __aicore__ inline void load_data(__cbuf__ uint8_t *dst, int k, int size) {
        copy_gm_to_cbuf_align_v2(dst, w + k * width, 0, size / 32, N * 32, 0, 0, false, 0, width * 32, N * 32);
    }
};

// Gather one head from [all Q, all K] and gate into a single NZ B tile.
// The three projections share the same latent A and exponent loads.
struct HeadProjection {
    __gm__ uint8_t *qk;
    __gm__ uint8_t *qks;
    __gm__ uint8_t *gate;
    __gm__ uint8_t *gs;
    int width;
    static constexpr int N = 2 * DK + DV;

    __aicore__ inline void load_scales(__cbuf__ uint16_t *dst) {
        constexpr int Pairs = Latent / 64;
        auto qs = (__gm__ uint16_t *)qks;
        auto ks = qs + width / 2 * Pairs;
        copy_gm_to_cbuf_multi_dn2nz(dst, qs, 0, Pairs * 2, 0, Pairs, DK, 0, false);
        copy_gm_to_cbuf_multi_dn2nz(dst + DK * Pairs, ks, 0, Pairs * 2, 0, Pairs, DK, 0, false);
        copy_gm_to_cbuf_multi_dn2nz(dst + 2 * DK * Pairs, (__gm__ uint16_t *)gs, 0, Pairs * 2, 0, Pairs, DV, 0,
                                    false);
    }

    __aicore__ inline void load_data(__cbuf__ uint8_t *dst, int k, int size) {
        auto q = qk + k * width;
        auto key = q + (width / 2) * 32;
        copy_gm_to_cbuf_align_v2(dst, q, 0, size / 32, DK * 32, 0, 0, false, 0, width * 32, N * 32);
        copy_gm_to_cbuf_align_v2(dst + DK * 32, key, 0, size / 32, DK * 32, 0, 0, false, 0, width * 32, N * 32);
        copy_gm_to_cbuf_align_v2(dst + 2 * DK * 32, gate + k * width, 0, size / 32, DV * 32, 0, 0, false, 0,
                                 width * 32, N * 32);
    }
};

// Each half of L0C can hold one 128 x 256 FP32 tile. TP1 pairs heads
// across halves. TP8 puts the V projection in the second half.
constexpr int HeadBytes = 128 * HeadProjection::N * sizeof(float);
static_assert(2 * HeadBytes <= 256 * 1024 && DV <= HeadProjection::N);
__aicore__ inline __cc__ float *accumulator(int index) {
    return (__cc__ float *)(uintptr_t)(index * HeadBytes);
}

template <int Width>
__aicore__ inline void split_rows(__ubuf__ float *dst, __cc__ float *src, int rows) {
    copy_matrix_cc_to_ub(dst, src, 0, Width, rows, Width, rows, 1, false, 0, 0, QuantMode_t::NoQuant, 0, false,
                         true, 0, 0, false, false, 0, false, false, false, false, false, false);
}

template <int Width, class T>
__aicore__ inline void write_lane(__ubuf__ T *dst, __cc__ float *src, int rows, int stride, int lane) {
    constexpr auto Mode = sizeof(T) == 4 ? QuantMode_t::NoQuant : QuantMode_t::F322BF16;
    copy_matrix_cc_to_ub(dst, src, 0, Width, rows, Width, stride, 0, lane != 0, 0, 0, Mode, 0, false, true,
                         0, 0, false, false, 0, false, false, false, false, false, false);
}

// Publish after the preceding scan has released UB and before Wo
// reuses L0C. BF16 conversion requires one FIX move per destination.
template <int Heads>
__aicore__ inline void publish_head(int rows) {
    auto dst = head_input<Heads>();
    set_loop3_para(1);
    if constexpr (Heads == 8) {
        split_rows<DV>(head_value(), accumulator(1), rows);
        split_rows<DK>(dst->query, accumulator(0), rows);
        split_rows<DK>(dst->key, accumulator(0) + DK * rows, rows);
    }
#pragma unroll
    for (int lane = 0; lane < 2; ++lane) {
        if constexpr (Heads == 8) {
            // Offset inside a 16-column NZ block, with full source stride.
            auto gate = accumulator(0) + 2 * DK * rows + lane * (rows / 2) * 16;
            write_lane<DV>(dst->gate, gate, rows / 2, rows, lane);
        } else {
            auto src = accumulator(lane);
            write_lane<DK>(dst->query, src, rows, rows, lane);
            write_lane<DK>(dst->key, src + DK * rows, rows, rows, lane);
            write_lane<DV>(dst->gate, src + 2 * DK * rows, rows, rows, lane);
        }
        set_intra_block(PIPE_FIX, 4 + lane * 16);
    }
    sync<PIPE_FIX, PIPE_M>();
}

// A 32 KiB L0 slot holds one MMAD slice. Group adjacent slices
// in L1 when enough space remains for the exponent planes.
template <int Depth, int N, int M, class Tile>
__aicore__ inline void project(__gm__ uint8_t *x, __gm__ uint8_t *xs, Tile tile, int rows,
                               __cc__ float *acc, bool reuse = false) {
    constexpr bool LatentTile = Depth == Hidden && N == 240 && M == 256;
    constexpr bool ValueTile = Depth == Hidden && N == 256;
    constexpr bool Tp1Output = Depth == 64 * DV;
    constexpr bool Tp8Output = Depth == 8 * DV;
    constexpr bool Output = Tp8Output || Tp1Output;
    constexpr int K = M > 128 || N > 160 ? 128 : (Tp1Output || N > 128 ? 192 : 256);
    constexpr int Group = LatentTile || Output || Depth == Latent || ValueTile ? 2 : 1;
    constexpr int Banks = LatentTile ? 2 : (Tp8Output ? 4 : (Group == 2 ? 3 : 4));
    // Reuse a full TP8 output strip or the first few K slices of the
    // larger C and TP1 Wo matrices, including their MX scale planes.
    constexpr int Keep = Tp8Output ? Depth : (LatentTile || Tp1Output ? 768 : 0);
    constexpr int Pairs = Depth / 64, Cache = 512 * 1024 - Keep * N;
    constexpr int Codes = Cache - N * (Depth / 32);
    constexpr int ScaleBase = Banks * (M + (Keep == Depth ? 0 : N)) * K * Group;
    static_assert(Depth % 64 == 0 && M % 16 == 0 && N % 16 == 0);
    static_assert(Keep % (K * Group) == 0 && Keep <= Depth);
    static_assert(ScaleBase + M * (Depth / 32) <= Codes);
    // V and the paired Q/K and gate tiles may overwrite the bottom
    // of L1 between Wo calls. The TP1 value tile sets the upper bound.
    constexpr int InputBytes = (128 + 256) * (3 * 2 * 128 + Hidden / 32);
    static_assert(!Output || Codes >= InputBytes);
    constexpr bool Overlap = Depth == Latent || (Depth == Hidden && (N == DV || ValueTile));
    static_assert(!Overlap || ScaleBase + (M + N) * (Depth / 32) <= InputBytes);
    static_assert(K * M <= 32768 && K * N <= 32768);
    static_assert(M * N * sizeof(float) <= 256 * 1024);
    auto sa = (__cbuf__ uint16_t *)ScaleBase;
    auto sb = Keep ? (__cbuf__ uint16_t *)(uintptr_t)Codes : sa + M * Pairs;
    set_loop3_para(1);
    set_mte2_nz_para((uint64_t(Pairs) << 32) | (1ULL << 16) | 1);
    copy_gm_to_cbuf_multi_dn2nz(sa, (__gm__ uint16_t *)xs, 0, Pairs * 2, 0, Pairs, rows, 0, false);
    if (!Keep || !reuse)
        tile.load_scales(sb);
    set_mte2_nz_para((uint64_t(rows) << 32) | (1ULL << 16) | 1);
    for (int i = 0; i < Banks; ++i)
        set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(i));
    for (int i = 0; i < 2; ++i)
        set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(i));
    for (int k = 0; k < Depth; k += K) {
        int size = Depth - k < K ? Depth - k : K;
        int slice = (k / K) % Group, bank = (k / K / Group) % Banks, slot = (k / K) % 2;
        auto ev = static_cast<event_t>(bank);
        auto id = static_cast<event_t>(slot);
        auto a = (__cbuf__ uint8_t *)(uintptr_t)(bank * (Keep == Depth ? M : M + N) * K * Group);
        auto b = k < Keep ? (__cbuf__ uint8_t *)(uintptr_t)(Cache + (k - slice * K) * N) : a + M * K * Group;
        auto a0 = (__ca__ uint8_t *)(uintptr_t)(slot * 32768);
        auto b0 = (__cb__ uint8_t *)(uintptr_t)(slot * 32768);
        if (slice == 0) {
            int span = Depth - k < Group * K ? Depth - k : Group * K;
            wait_flag(PIPE_MTE1, PIPE_MTE2, ev);
            copy_gm_to_cbuf_multi_nd2nz(a, x + k, 0, Depth, 0, rows, span, 0, false);
            if (k >= Keep || !reuse)
                tile.load_data(b, k, span);
            set_flag(PIPE_MTE2, PIPE_MTE1, ev);
            wait_flag(PIPE_MTE2, PIPE_MTE1, ev);
        }
        a += slice * K * rows;
        b += slice * K * N;
        wait_flag(PIPE_M, PIPE_MTE1, id);
        load_cbuf_to_ca(a0, a, 0, 0, rows / 16, size / 32, rows / 16, rows / 16, false);
        load_cbuf_to_cb(b0, b, 0, 0, N / 16, size / 32, N / 16, N / 16, false);
        load_cbuf_to_ca_mx(slot * 2048, sa, 0, k / 64, rows / 16, size / 64, Pairs, size / 64);
        load_cbuf_to_cb_mx(slot * 2048, sb, 0, k / 64, N / 16, size / 64, Pairs, size / 64);
        if (slice + 1 == Group || k + K >= Depth)
            set_flag(PIPE_MTE1, PIPE_MTE2, ev);
        set_flag(PIPE_MTE1, PIPE_M, id);
        wait_flag(PIPE_MTE1, PIPE_M, id);
        mad_mx(acc, (__ca__ float8_e4m3_t *)a0, (__cb__ float8_e4m3_t *)b0, rows, size, N, 0, false, false, k == 0);
        set_flag(PIPE_M, PIPE_MTE1, id);
    }
    sync<PIPE_M, PIPE_FIX>();
    for (int i = 0; i < Banks; ++i)
        wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(i));
    for (int i = 0; i < 2; ++i)
        wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(i));
}

template <int Depth, int N, int M, class T>
__aicore__ inline void project_strip(__gm__ uint8_t *x, __gm__ uint8_t *xs, __gm__ uint8_t *w, __gm__ uint8_t *ws,
                                     __gm__ T *out, int width, int n, int height, bool interleaved = false,
                                     bool reuse = false) {
    Stripe<Depth, N> tile{w + n * 32, ws + n * (Depth / 32), width};
    project<Depth, N, M>(x, xs, tile, height, accumulator(0), reuse);
    if (Depth == 8 * DV && interleaved) {
        // Loop 3 advances the NZ source in units of 16 elements
        // and the row-major destination in individual elements.
        set_loop3_para((uint64_t(OutputTail::Stride * width) << 32) |
                       (uint64_t(OutputTail::Chunk) << 16) | OutputTail::Strips);
        write_tile<M, N>(out + n, width, accumulator(0), OutputTail::Chunk, height);
        set_loop3_para(1);
    } else {
        write_tile<M, N>(out + n, width, accumulator(0), height);
    }
    // Only the next MMAD reuses the accumulator. Its input
    // transfers can run while FIX stores the preceding stripe.
    sync<PIPE_FIX, PIPE_M>();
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
    static_assert(M != 64 || 2 * M * Strip * sizeof(float) <= HeadBytes);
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
