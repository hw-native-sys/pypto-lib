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

// A paired input projection reads each row of X once. Place V
// first in L0C so Verify can keep it there until the first scan.
template <int Value, int Extra>
struct PairedProjection {
    Stripe<Hidden, Value> v;
    Stripe<Hidden, Extra> c;

    __aicore__ inline void load_scales(__cbuf__ uint16_t *dst) {
        v.load_scales(dst);
        c.load_scales(dst + Value * (Hidden / 64));
    }

    __aicore__ inline void load_data(__cbuf__ uint8_t *dst, int k, int size) {
        constexpr int Width = (Value + Extra) * 32;
        copy_gm_to_cbuf_align_v2(dst, v.w + k * v.width, 0, size / 32, Value * 32, 0, 0, false, 0,
                                 v.width * 32, Width);
        copy_gm_to_cbuf_align_v2(dst + Value * 32, c.w + k * c.width, 0, size / 32, Extra * 32, 0, 0, false, 0,
                                 c.width * 32, Width);
    }
};

// Wo retains a full TP8 weight stripe. TP1 keeps its first
// 768 channels and all scales above the other working panels.
template <int P> constexpr int OutputDepth = P == 8 * DV ? P : 768;

template <int P, int N>
__aicore__ inline void prefetch_output(Stripe<P, N> tile) {
    static_assert(P == 8 * DV || P == 64 * DV);
    constexpr int Cache = 512 * 1024 - N * OutputDepth<P>;
    constexpr int Codes = Cache - N * (P / 32);
    set_loop3_para(1);
    set_mte2_nz_para((uint64_t(P / 64) << 32) | (1ULL << 16) | 1);
    tile.load_scales((__cbuf__ uint16_t *)(uintptr_t)Codes);
    tile.load_data((__cbuf__ uint8_t *)(uintptr_t)Cache, 0, OutputDepth<P>);
}

constexpr int OutputTiles = 32, WideTiles = (Hidden - OutputTiles * 128) / 16;
static_assert(WideTiles * 144 + (OutputTiles - WideTiles) * 128 == Hidden);

__aicore__ inline int output_column(int col) {
    return col < WideTiles ? 144 * col : 144 * WideTiles + 128 * (col - WideTiles);
}

template <int P, int N>
__aicore__ inline Stripe<P, N> weight_strip(__gm__ uint8_t *wo, __gm__ uint8_t *wos, int col) {
    int n = output_column(col);
    return {wo + n * 32, wos + n * (P / 32), Hidden};
}

template <int P>
__aicore__ inline void stage_output(Grid grid, __gm__ uint8_t *wo, __gm__ uint8_t *wos) {
    if (grid.id < WideTiles)
        prefetch_output(weight_strip<P, 144>(wo, wos, grid.id));
    else
        prefetch_output(weight_strip<P, 128>(wo, wos, grid.id));
}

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

// TP8 assigns four adjacent strips to each of eight row panels.
// Once the last K slice is in L0, MTE2 can fill the freed banks
// for the next group while FIX exports the current latent.
struct LatentRead {
    static constexpr int Rows = 256, Cols = 240, Depth = 256;
    static constexpr int Bytes = (Rows + Cols) * Depth;
    static constexpr int Warm = 2;
    static constexpr int Scales = Warm * Bytes;
    static_assert(Latent == 4 * Cols && Hidden % Depth == 0);
};

__aicore__ inline void stage_latent(Grid grid, __gm__ uint8_t *x, __gm__ uint8_t *xs, int count) {
    constexpr int Pairs = Hidden / 64;
    int rows = count / 8, row = grid.id / 4 * rows;
    auto scales = (__cbuf__ uint16_t *)(uintptr_t)LatentRead::Scales;
    auto data = x + row * Hidden;
    set_loop3_para(1);
    set_mte2_nz_para((uint64_t(Pairs) << 32) | (1ULL << 16) | 1);
    copy_gm_to_cbuf_multi_dn2nz(scales, (__gm__ uint16_t *)(xs + row * (Hidden / 32)), 0, Pairs * 2, 0,
                                Pairs, rows, 0, false);
    set_mte2_nz_para((uint64_t(rows) << 32) | (1ULL << 16) | 1);
#pragma unroll
    for (int j = 0; j < LatentRead::Warm; ++j) {
        auto dst = (__cbuf__ uint8_t *)(uintptr_t)(j * LatentRead::Bytes);
        copy_gm_to_cbuf_multi_nd2nz(dst, data + j * LatentRead::Depth, 0, Hidden, 0, rows, LatentRead::Depth, 0, false);
    }
}

// A 32 KiB L0 slot holds one MMAD slice. Group adjacent slices
// in L1 when enough space remains for the exponent planes.
template <int Depth, int N, int M, bool RetainHead = false, class Tile>
__aicore__ inline void project(__gm__ uint8_t *x, __gm__ uint8_t *xs, Tile tile, int rows,
                               __cc__ float *acc, bool reuse = false) {
    constexpr bool LatentTile = Depth == Hidden && N == 240 && M == 256;
    constexpr bool ValueTile = Depth == Hidden && (N == 256 || N == DV + 64);
    constexpr bool Tp1Output = Depth == 64 * DV;
    constexpr bool Tp8Output = Depth == 8 * DV;
    constexpr bool Output = Tp8Output || Tp1Output;
    // Wide strips need 64-channel MMADs to fit in L0B. Combine
    // adjacent MMAD slices for the L1 transfer when space permits.
    constexpr bool Large = N > 256;
    constexpr bool FirstPair = Depth == Hidden && N == 288;
    constexpr bool Opening = Depth == Hidden && (N == 320 || N == 352);
    static_assert(!Large || (M == 128 && (FirstPair || Opening || (Depth == Latent && N <= 416))));
    constexpr int K = Large ? 64 : (M > 128 || N > 160 ? 128 : (Tp1Output || N > 128 ? 192 : 256));
    constexpr bool Double = LatentTile || Output || Depth == Latent || ValueTile;
    constexpr int Group = FirstPair ? 4 : (Large ? 3 : (Double ? 2 : 1));
    // TP8 Verify reserves three L1 regions from the top down.
    // Wo keeps a whole stripe. V and Q/K/gate keep their leading
    // K slices and all scales. The remaining space rotates inputs.
    constexpr int OutputWidth = 8 * DV, ValueK = 512, HeadK = 256;
    constexpr int OutputBase = 512 * 1024 - 144 * (OutputWidth + OutputWidth / 32);
    constexpr int ValueBase = OutputBase - DV * (ValueK + Hidden / 32);
    constexpr int HeadBase = ValueBase - HeadProjection::N * (HeadK + Latent / 32);
    // V is already present when a half-panel BF16 decay runs.
    static_assert((64 + DK + 16) * Latent * sizeof(BF) <= ValueBase);
    constexpr bool Packed = RetainHead && Depth == Latent;
    constexpr bool Value = RetainHead && Depth == Hidden;
    static_assert(!RetainHead || (Packed && N == HeadProjection::N) || (Value && N == DV) || Tp8Output);
    constexpr int DefaultBanks = LatentTile ? 2 : (Tp8Output || Group == 1 ? 4 : 3);
    constexpr int Banks = RetainHead ? (Packed ? 2 : 3) : DefaultBanks;
    constexpr int DefaultKeep = Output ? OutputDepth<Depth> : (LatentTile ? 768 : 0);
    constexpr int Keep = Packed ? HeadK : (Value ? ValueK : DefaultKeep);
    constexpr int Limit = Packed ? ValueBase : (Value ? OutputBase : 512 * 1024);
    constexpr int Pairs = Depth / 64, Cache = Limit - Keep * N;
    constexpr int Codes = Cache - N * (Depth / 32);
    constexpr int ScaleBase = Banks * (M + (Keep == Depth ? 0 : N)) * K * Group;
    static_assert(Depth % 64 == 0 && M % 16 == 0 && N % 16 == 0);
    static_assert(Keep % (K * Group) == 0 && Keep <= Depth);
    static_assert(ScaleBase + M * (Depth / 32) <= Codes);
    // V and the paired Q/K and gate tiles may overwrite the bottom
    // of L1 between Wo calls. The TP1 value tile sets the upper bound.
    constexpr int InputBytes = (128 + 256) * (3 * 2 * 128 + Hidden / 32);
    static_assert(!Output || Codes >= InputBytes);
    static_assert(!Tp8Output || Codes >= OutputBase);
    static_assert(!Value || Codes == ValueBase);
    static_assert(!Packed || Codes == HeadBase);
    static_assert(!RetainHead || ScaleBase + M * (Depth / 32) <= HeadBase);
    constexpr bool Overlap = Depth == Latent || (Depth == Hidden && (N == DV || ValueTile));
    static_assert(!Overlap || ScaleBase + (M + N) * (Depth / 32) <= InputBytes);
    static_assert(K * M <= 32768 && K * N <= 32768);
    static_assert(M * N * sizeof(float) <= 256 * 1024);
    static_assert(!LatentTile || (M == LatentRead::Rows && N == LatentRead::Cols && ScaleBase == LatentRead::Scales &&
                                  Group * K == LatentRead::Depth &&
                                  LatentRead::Warm <= Banks && LatentRead::Warm * Group * K <= Keep));
    auto sa = (__cbuf__ uint16_t *)ScaleBase;
    auto sb = Keep ? (__cbuf__ uint16_t *)(uintptr_t)Codes : sa + M * Pairs;
    set_loop3_para(1);
    if (!LatentTile || !reuse) {
        set_mte2_nz_para((uint64_t(Pairs) << 32) | (1ULL << 16) | 1);
        copy_gm_to_cbuf_multi_dn2nz(sa, (__gm__ uint16_t *)xs, 0, Pairs * 2, 0, Pairs, rows, 0, false);
        if (!Keep || !reuse)
            tile.load_scales(sb);
    }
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
            if (!LatentTile || !reuse || k >= LatentRead::Warm * Group * K)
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

// In a one-wave Verify launch, the same rows feed the latent and
// value projections. TP8 keeps V in the upper half of L0C. TP1
// writes the pair of heads to GM and uses this layout in Prefill too.
template <int V, int Extra>
__aicore__ inline void project_inputs(__gm__ uint8_t *x, __gm__ uint8_t *xs, __gm__ uint8_t *wc,
                                       __gm__ uint8_t *wcs, __gm__ uint8_t *wv, __gm__ uint8_t *wvs,
                                       __gm__ float *c, __gm__ float *value, int stride, int col, int height) {
    constexpr bool Retain = V == DV;
    constexpr int P = Retain ? 8 * DV : 64 * DV;
    static_assert((Retain && (Extra == 128 || Extra == 64)) || (V == 256 && (Extra == 32 || Extra == 0)));
    static_assert(128 * (V + Extra) * sizeof(float) <= (Retain ? HeadBytes : 2 * HeadBytes));
    auto acc = accumulator(Retain ? 1 : 0);
    Stripe<Hidden, V> v{wv + col * V * 32, wvs + col * V * (Hidden / 32), P};
    if constexpr (Extra > 0) {
        int n = col * (Retain ? DV : 32);
        PairedProjection<V, Extra> tile{v, {wc + n * 32, wcs + n * (Hidden / 32), Latent}};
        project<Hidden, V + Extra, 128>(x, xs, tile, height, acc);
        write_tile<128, Extra>(c + n, Latent, acc + V * height, height);
    } else
        project<Hidden, V, 128>(x, xs, v, height, acc);
    if constexpr (!Retain)
        write_tile<128, V>(value + col * V, stride, acc, height);
    sync<PIPE_FIX, PIPE_M>();
}

template <int Heads>
__aicore__ inline void paired_input(__gm__ uint8_t *x, __gm__ uint8_t *xs, __gm__ uint8_t *wc,
                                     __gm__ uint8_t *wcs, __gm__ uint8_t *wv, __gm__ uint8_t *wvs,
                                     __gm__ float *c, __gm__ float *value, int stride, int col, int height) {
    static_assert(Heads == 8 || Heads == 64);
    static_assert(7 * DV + 64 == Latent && Latent % 32 == 0);
    if constexpr (Heads == 8) {
        if (col == Heads - 1)
            project_inputs<DV, 64>(x, xs, wc, wcs, wv, wvs, c, value, stride, col, height);
        else
            project_inputs<DV, 128>(x, xs, wc, wcs, wv, wvs, c, value, stride, col, height);
    } else {
        // Thirty of the 32 value pairs carry 32 extra C columns.
        if (col < Latent / 32)
            project_inputs<2 * DV, 32>(x, xs, wc, wcs, wv, wvs, c, value, stride, col, height);
        else
            project_inputs<2 * DV, 0>(x, xs, wc, wcs, wv, wvs, c, value, stride, col, height);
    }
}

template <int Depth, int N, int M, class T>
__aicore__ inline void project_strip(__gm__ uint8_t *x, __gm__ uint8_t *xs, __gm__ uint8_t *w, __gm__ uint8_t *ws,
                                     __gm__ T *out, int width, int n, int height, bool interleaved = false,
                                     bool reuse = false) {
    Stripe<Depth, N> tile{w + n * 32, ws + n * (Depth / 32), width};
    project<Depth, N, M, Depth == 8 * DV>(x, xs, tile, height, accumulator(0), reuse);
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

// Place the bottleneck and beta weights above the input panel.
// In Verify they can arrive while Vector normalizes the latent.
template <int M>
__aicore__ inline __cbuf__ uint16_t *decay_plane() {
    static_assert((M + DK + 16) * Latent * sizeof(BF) <= 512 * 1024);
    return (__cbuf__ uint16_t *)(M * Latent * sizeof(BF));
}

template <int Heads>
__aicore__ inline void decay_weights(__cbuf__ uint16_t *plane, __gm__ BF *wa, __gm__ BF *wbet, int part,
                                     int k, int span) {
    constexpr int BN = Heads < 16 ? 16 : Heads, Slice = 16, N = DK + Slice;
    copy_gm_to_cbuf_align_v2((__cbuf__ uint8_t *)plane, (__gm__ uint8_t *)(wa + k * DK), 0,
                            span / 16, DK * 32, 0, 0, false, 0, DK * 32, N * 32);
    copy_gm_to_cbuf_align_v2((__cbuf__ uint8_t *)(plane + DK * 16),
                            (__gm__ uint8_t *)(wbet + k * BN + part * Slice * 16), 0, span / 16,
                            Slice * 32, 0, 0, false, 0, BN * 32, N * 32);
}

template <int Heads, int M>
__aicore__ inline void stage_decay(Grid grid, __gm__ BF *wa, __gm__ BF *wbet, int rows, int tile) {
    constexpr int Parts = Heads == 64 ? 4 : 1;
    if (grid.id < (rows + tile - 1) / tile * Parts) {
        set_loop3_para(1);
        decay_weights<Heads>(decay_plane<M>(), wa, wbet, grid.id % Parts, 0, Latent);
    }
}

// A and beta share a BF16 latent panel. FIX rounds the 64-channel
// bottleneck into L1 before the second decay projection.
template <int Heads, int M, int Parts>
__aicore__ inline void auxiliary(__gm__ BF *x, __gm__ BF *wa, __gm__ BF *wb, __gm__ BF *wbet, __gm__ BF *decay,
                                 __gm__ BF *beta, int part, int rows = M, bool staged = false) {
    // Each worker computes the shared 64-channel bottleneck but only
    // its own beta columns. Four workers cover TP1, one covers TP8.
    constexpr int BN = Heads < 16 ? 16 : Heads, Slice = BN / Parts, N = DK + Slice;
    constexpr int K = 128, Chunk = 2 * K;
    constexpr int Width = Heads * DK, Strip = 256, PerWorker = Width / Parts;
    constexpr int Strips = PerWorker / Strip;
    static_assert(Strips <= 4 && PerWorker * DK <= Latent * N);
    static_assert(Width % (Parts * Strip) == 0);
    static_assert(2 * M * Strip * sizeof(float) <= 256 * 1024);
    static_assert(M != 64 || 2 * M * Strip * sizeof(float) <= HeadBytes);
    static_assert(2 * DK * Strip * sizeof(BF) <= 64 * 1024);
    // All expansion strips fit in the prefix of the bottleneck weights.
    constexpr int Release = (PerWorker * DK - 1) / (K * N) * K;
    static_assert(Slice == 16 && (M + N) * Latent * sizeof(BF) <= 512 * 1024);
    static_assert(2 * M * K * sizeof(BF) <= 65536 && 2 * N * K * sizeof(BF) <= 65536);
    auto a = (__cbuf__ uint16_t *)0;
    auto b = decay_plane<M>();
    set_loop3_para(1);
    set_mte2_nz_para((uint64_t(rows) << 32) | (1ULL << 16) | 1);
    // Each pair of K slices lands in disjoint L1 space. Alternate the
    // two 32 KiB L0 slots while MTE2 fills the next pair.
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    for (int k = 0; k < Latent; k += K) {
        int size = Latent - k < K ? Latent - k : K;
        int slot = (k / K) % 2;
        auto ev = static_cast<event_t>(slot);
        auto ca = (__ca__ uint16_t *)(uintptr_t)(slot * 32768);
        auto cb = (__cb__ uint16_t *)(uintptr_t)(slot * 32768);
        if (k % Chunk == 0) {
            int span = Latent - k < Chunk ? Latent - k : Chunk;
            auto plane = b + k * N;
            copy_gm_to_cbuf_multi_nd2nz(a + k * rows, (__gm__ uint16_t *)(x + k), 0, Latent * 2, 0, rows, span,
                                        0, false);
            if (!staged)
                decay_weights<Heads>(plane, wa, wbet, part, k, span);
            auto group = static_cast<event_t>((k / Chunk) % 2);
            set_flag(PIPE_MTE2, PIPE_MTE1, group);
            wait_flag(PIPE_MTE2, PIPE_MTE1, group);
        }
        wait_flag(PIPE_M, PIPE_MTE1, ev);
        load_cbuf_to_ca(ca, a + k * rows, 0, 0, rows / 16, size / 16, rows / 16, rows / 16, false);
        load_cbuf_to_cb(cb, b + k * N, 0, 0, N / 16, size / 16, N / 16, N / 16, false);
        if (k == Release)
            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_MTE1, PIPE_M, ev);
        wait_flag(PIPE_MTE1, PIPE_M, ev);
        mad((__cc__ float *)0, (__ca__ BF *)ca, (__cb__ BF *)cb, rows, size, N, 0, false, false, k == 0);
        set_flag(PIPE_M, PIPE_MTE1, ev);
    }
    // Reuse B after MTE1 consumes the bottleneck weights. Its
    // expansion strips can arrive while FIX rounds the accumulator.
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    for (int i = 0; i < Strips; ++i) {
        int n = part * PerWorker + i * Strip;
        auto ev = static_cast<event_t>(i + 2);
        auto input = b + i * DK * Strip;
        copy_gm_to_cbuf_align_v2((__cbuf__ uint8_t *)input, (__gm__ uint8_t *)(wb + n * 16), 0, DK / 16, Strip * 32,
                                 0, 0, false, 0, Width * 32, Strip * 32);
        set_flag(PIPE_MTE2, PIPE_MTE1, ev);
    }
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    sync<PIPE_M, PIPE_FIX>();
    // Publish disjoint beta slices and retain the bottleneck in L1.
    write_tile<M, Slice>(beta + part * Slice, BN, (__cc__ float *)(uintptr_t)(rows * DK * sizeof(float)), rows);
    copy_matrix_cc_to_cbuf((__cbuf__ BF *)0, (__cc__ float *)0, 0, DK, rows, rows * 16, rows, 0, 0, 0,
                           QuantMode_t::F322BF16, 0, false, false, 0, 0, false, false, 0, false, false, false,
                           false, false, false);
    sync<PIPE_FIX, PIPE_MTE1>();
    load_cbuf_to_ca((__ca__ uint16_t *)0, a, 0, 0, rows / 16, DK / 16, rows / 16, rows / 16, false);
    for (int i = 0; i < 2; ++i) {
        set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(i));
        set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(i));
    }
    for (int i = 0; i < Strips; ++i) {
        int n = part * PerWorker + i * Strip;
        auto ev = static_cast<event_t>(i + 2);
        auto slot = static_cast<event_t>(i % 2);
        auto input = b + i * DK * Strip;
        auto b0 = (__cb__ uint16_t *)(uintptr_t)((i % 2) * DK * Strip * sizeof(BF));
        auto c0 = (__cc__ float *)(uintptr_t)((i % 2) * M * Strip * sizeof(float));
        wait_flag(PIPE_MTE2, PIPE_MTE1, ev);
        wait_flag(PIPE_M, PIPE_MTE1, slot);
        load_cbuf_to_cb(b0, input, 0, 0, Strip / 16, DK / 16, Strip / 16, Strip / 16, false);
        set_flag(PIPE_MTE1, PIPE_M, slot);
        wait_flag(PIPE_MTE1, PIPE_M, slot);
        wait_flag(PIPE_FIX, PIPE_M, slot);
        mad(c0, (__ca__ BF *)0, (__cb__ BF *)b0, rows, DK, Strip, 0, false, false, true);
        set_flag(PIPE_M, PIPE_MTE1, slot);
        set_flag(PIPE_M, PIPE_FIX, slot);
        wait_flag(PIPE_M, PIPE_FIX, slot);
        write_tile<M, Strip>(decay + n, Width, c0, rows);
        set_flag(PIPE_FIX, PIPE_M, slot);
    }
    for (int i = 0; i < 2; ++i) {
        wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(i));
        wait_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(i));
    }
    pipe_barrier(PIPE_ALL);
}

template <int Heads, int M, bool Trim = false>
__aicore__ inline void project_decay(Grid grid, __gm__ BF *c, __gm__ BF *wa, __gm__ BF *wb, __gm__ BF *wbet,
                                     __gm__ BF *g, __gm__ BF *beta, int begin, int end, int tile = M,
                                     bool staged = false) {
    constexpr int Q = Heads * DK, BN = Heads < 16 ? 16 : Heads;
    constexpr int Parts = Heads == 64 ? 4 : 1;
    int panels = (end - begin + tile - 1) / tile;
    for (int job = grid.id; job < panels * Parts; job += grid.workers) {
        int row = begin + job / Parts * tile, part = job % Parts;
        if constexpr (Trim) {
            int count = end - row < tile ? end - row : tile;
            auxiliary<Heads, M, Parts>(c + row * Latent, wa, wb, wbet, g + row * Q, beta + row * BN, part, count,
                                       staged && job == grid.id);
        } else if (end - row < M)
            auxiliary<Heads, 64, Parts>(c + row * Latent, wa, wb, wbet, g + row * Q, beta + row * BN, part);
        else
            auxiliary<Heads, M, Parts>(c + row * Latent, wa, wb, wbet, g + row * Q, beta + row * BN, part);
    }
}
