// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include "panels.hpp"

namespace kimi_moe {
// Cube and AIV1 must visit identical output tiles. Jobs before regular
// own a full panel. Other jobs split the remaining panels along M and N,
// preserving the original K accumulation order for each output.
struct ProjectionGrid {
    int rows, columns, height, regular, tasks;
    int row_parts, col_parts, tail_height;

    struct Tile {
        int first, count, panel, offset, width;
    };

    __aicore__ inline Tile tile(int job) const {
        int row_offset = 0, col_offset = 0, width = 128, size = height;
        if (job >= regular) {
            int sub = job - regular;
            size = tail_height;
            width = 128 / col_parts;
            col_offset = sub % col_parts * width;
            sub /= col_parts;
            row_offset = sub % row_parts * tail_height;
            job = regular + sub / row_parts;
        }
        int first = job / columns * height + row_offset;
        int count = rows - first < size ? rows - first : size;
        return {first, count, job % columns, col_offset, width};
    }
};

#ifdef __DAV_CUBE__
// Each DMA page spans Step input channels. One L0 multiply consumes
// TileK of them. Paired projections place Gate and Up side by side
// in a tile of up to 256 columns and send both halves to AIV1.
template <int K, int N, bool Tall, bool MX, bool Paired = false, bool Wide = Paired>
struct Project {
    static constexpr int Unit = MX ? 1 : 2, Width = Wide ? 256 : 128;
    static constexpr int Branches = Width / 128;
    // A 256-by-256 FP32 result occupies all of L0C.
    static constexpr int Slots = Wide && Tall ? 1 : 2;
    static constexpr int MaxM = Tall ? 256 : 128, Step = 256 / Unit;
    static constexpr int TileK = (Tall || Wide ? 128 : 256) / Unit;
    // Reserve two scale pages for MX. BF16 can use all four data banks.
    static constexpr int WideBuffers = MX ? (Tall ? 2 : 3) : 4;
    static constexpr int Buffers = Wide ? WideBuffers : (Tall ? 3 : 4);
    static constexpr int Cols = N / Width, Gap = Paired ? Cols : 1;
    static constexpr int Pages = (K + Step - 1) / Step, Calls = (K + TileK - 1) / TileK;
    static constexpr int Page = 32768, Pairs = K / 64, Block = K / 32 * 128;
    static constexpr int APage = Step * MaxM * Unit, BPage = Step * Width * Unit;
    static constexpr int XScale = Buffers * (APage + BPage);
    static constexpr int InScale = Tall ? 65536 : 32768, ScalePage = InScale + Branches * Page;
    static_assert(MaxM * TileK * Unit <= Page && Width * TileK * Unit <= Page && K % 128 == 0 && N % Width == 0);
    static_assert(MaxM * Width * Slots * 4 <= 256 * 1024 && MaxM * K / 32 <= InScale);
    static_assert(!Paired || (Wide && MaxM <= 2 * GateRows));
    static_assert(Block <= Page && XScale + (MX ? 2 * ScalePage : 0) <= 512 * 1024);

    template <int Span>
    __aicore__ static inline void accumulate(Data x, Data weight, L1 in_sf, L1 w_sf, __cc__ float *c, int first,
                                            int col, int m, int aligned, int sequence, int k, uint8_t hint,
                                            int offset_n, int n) {
        constexpr int K0 = Span < TileK ? Span : TileK;
        constexpr int Passes = Span / K0;
        static_assert(Span % K0 == 0 && K0 % 64 == 0);
        int idx = sequence * Pages + k;
        int bank = idx % Buffers;
        auto slot = static_cast<event_t>(bank);
        auto a1 = reinterpret_cast<L1>(Buffers * BPage + bank * APage);
        auto b1 = reinterpret_cast<L1>(bank * BPage);
        if (idx >= Buffers)
            wait_flag(PIPE_MTE1, PIPE_MTE2, slot);
        if constexpr (MX) {
            copy_gm_to_cbuf_multi_nd2nz(a1, x + first * K + k * Step, 0, K, 0, m, Span, 0, false);
        } else {
            copy_gm_to_cbuf_multi_nd2nz((__cbuf__ uint16_t *)a1,
                                        (__gm__ uint16_t *)x + first * K + k * Step, 0, K * 2, 0, m, Span, 0, false);
        }
        if constexpr (Wide) {
            // Interleave matching stripes from two NZ panels in L1.
            // The source pitch stays fixed when only part of N is live.
            constexpr int Row = 128 * 32;
            constexpr int Rows = Span * Unit / 32;
            int stripe = n / 2 * 32;
            auto p = weight + (col * K + k * Step) * 128 * Unit + offset_n * 32;
            copy_gm_to_cbuf_align_v2(b1, p, 0, Rows, stripe, 0, 0, false, hint, Row, 2 * stripe);
            copy_gm_to_cbuf_align_v2(b1 + stripe, p + Gap * K * 128 * Unit, 0, Rows, stripe, 0, 0, false,
                                     hint, Row, 2 * stripe);
        } else {
            constexpr int BytesB = Span * Width * Unit;
            // A short final page does not change the pitch between panels.
            int offset = K % Step ? (col * K + k * Step) * Width * Unit : (col * Pages + k) * BPage;
            copy_gm_to_cbuf_align_v2(b1, weight + offset, 0, 1, BytesB, 0, 0, false, hint, BytesB, BytesB);
        }
        sync<PIPE_MTE2, PIPE_MTE1>(bank);
        for (int pass = 0; pass < Passes; ++pass) {
            // A short page has only one multiply. Advance the L0 buffer
            // index by the actual number of multiplies in each panel.
            int call = idx * (Step / TileK) + pass;
            if constexpr (K % Step)
                call = sequence * Calls + k * (Step / TileK) + pass;
            int part = pass * K0;
            int pair = k * (Step / 64) + part / 64;
            auto ab = static_cast<event_t>(call & 1);
            int offset = (call & 1) * Page;
            auto a = reinterpret_cast<__ca__ int8_t *>(offset);
            auto b = reinterpret_cast<__cb__ int8_t *>(offset);
            if (call >= 2)
                wait_flag(PIPE_M, PIPE_MTE1, ab);
            if constexpr (MX) {
                load_cbuf_to_ca(a, (__cbuf__ int8_t *)a1 + part * aligned, 0, 0, aligned / 16, K0 / 32,
                                aligned / 16, aligned / 16, false);
                load_cbuf_to_ca_mx(offset / 16, (__cbuf__ void *)in_sf, 0, pair,
                                   aligned / 16, K0 / 64, Pairs, K0 / 64);
                load_cbuf_to_cb_mx(offset / 16, (__cbuf__ void *)w_sf, 0, pair, n / 16, K0 / 64, Pairs, K0 / 64);
                load_cbuf_to_cb(b, (__cbuf__ int8_t *)b1 + part * n, 0, 0, n / 16, K0 / 32,
                                n / 16, n / 16, false);
            } else {
                load_cbuf_to_ca((__ca__ BF *)a, (__cbuf__ BF *)a1 + part * aligned, 0, 0, aligned / 16,
                                K0 / 16, aligned / 16, aligned / 16, false);
                load_cbuf_to_cb((__cb__ BF *)b, (__cbuf__ BF *)b1 + part * n, 0, 0, n / 16, K0 / 16,
                                n / 16, n / 16, false);
            }
            if (pass + 1 == Passes)
                set_flag(PIPE_MTE1, PIPE_MTE2, slot);
            sync<PIPE_MTE1, PIPE_M>(call & 1);
            if constexpr (MX) {
                mad_mx(c, (__ca__ float8_e4m3_t *)a, (__cb__ float8_e4m3_t *)b, m, K0, n,
                       0, true, false, k == 0 && pass == 0);
            } else {
                mad(c, (__ca__ BF *)a, (__cb__ BF *)b, m, K0, n, 0, true, false, k == 0 && pass == 0);
            }
            set_flag(PIPE_M, PIPE_MTE1, ab);
        }
    }

    __aicore__ static inline void run(Data x, Data xs, Data weight, Data ws, __gm__ BF *y, int rows,
                                      ProjectionGrid grid) {
        int sequence = 0;
        int core = get_block_idx(), cores = get_block_num();
        int M = MaxM;
        if constexpr (Tall && !Wide) {
            int blocks = (rows + MaxM - 1) / MaxM;
            int waves = (blocks * Cols + cores - 1) / cores;
            int slots = waves * cores / Cols;
            // Spread the rows across the existing number of waves.
            // Only local storage has a 16-row pitch.
            int target = ((rows + slots - 1) / slots + 15) & ~15;
            M = target < MaxM ? target : MaxM;
        }
        set_loop3_para(1);
        int tasks = Wide ? grid.tasks : ((rows + M - 1) / M) * Cols;
        for (int job = core; job < tasks; job += cores, ++sequence) {
            int first = (job / Cols) * M;
            int col = job % Cols;
            int m = rows - first > M ? M : rows - first;
            int n = Width, offset_n = 0;
            if constexpr (Wide) {
                auto tile = grid.tile(job);
                first = tile.first;
                m = tile.count;
                col = tile.panel * (Paired ? 1 : 2);
                if constexpr (Paired) {
                    n = tile.width * 2;
                    offset_n = tile.offset;
                }
            }
            int aligned = (m + 15) & ~15;
            int side = sequence & 1;
            auto page = static_cast<event_t>(4 + side);
            auto in_sf = reinterpret_cast<L1>(XScale + side * ScalePage);
            auto w_sf = in_sf + InScale;
            int output = Slots == 1 ? 0 : side;
            auto c = reinterpret_cast<__cc__ float *>(output * MaxM * Width * 4);
            uint8_t hint = rows <= M ? 4 : 0;
            if constexpr (MX) {
                if (sequence >= 2)
                    wait_flag(PIPE_MTE1, PIPE_MTE2, page);
                set_mte2_nz_para((uint64_t(Pairs) << 32) | (1ULL << 16) | 1);
                copy_gm_to_cbuf_multi_dn2nz((__cbuf__ uint16_t *)in_sf, (__gm__ uint16_t *)(xs + first * (K / 32)),
                                            0, K / 32, 0, Pairs, m, 0, false);
                int size = Paired ? n / 2 * (K / 32) : Block;
                auto sf = ws + col * Block + offset_n * (K / 32);
                copy_gm_to_cbuf_align_v2(w_sf, sf, 0, 1, size, 0, 0, false, hint, size, size);
                if constexpr (Wide)
                    copy_gm_to_cbuf_align_v2(w_sf + size, sf + Gap * Block, 0, 1, size, 0, 0, false,
                                             hint, size, size);
            }
            if (sequence >= Slots)
                wait_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(output));
            set_mte2_nz_para((uint64_t(aligned) << 32) | (1ULL << 16) | 1);
            for (int k = 0; k < K / Step; ++k)
                accumulate<Step>(x, weight, in_sf, w_sf, c, first, col, m, aligned, sequence, k, hint, offset_n, n);
            // Down has K=4224. Keep 16 full MX pages and read exactly 128
            // channels on the last one, with no padding between output panels.
            if constexpr (K % Step)
                accumulate<K % Step>(x, weight, in_sf, w_sf, c, first, col, m, aligned, sequence, K / Step,
                                     hint, offset_n, n);
            if constexpr (MX)
                set_flag(PIPE_MTE1, PIPE_MTE2, page);
            sync<PIPE_M, PIPE_FIX>(side);
            if constexpr (Paired) {
                store_gate(c, 0, m, aligned, n / 2);
                store_gate(c + n / 2 * aligned, 1, m, aligned, n / 2);
            } else {
                constexpr uint64_t mode = uint64_t(QuantMode_t::F322BF16);
                uint64_t shape = (uint64_t(N) << 32) | (uint64_t(m) << 16) | (uint64_t(Width) << 4);
                uint64_t control = (1ULL << 43) | ((mode & 31) << 34) | (((mode >> 5) & 1) << 29) | aligned;
                copy_matrix_cc_to_gm(y + first * N + col * 128, c, shape, control);
            }
            set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(output));
        }
        if constexpr (Paired) {
            wait_intra_block(PIPE_FIX, 16);
            wait_intra_block(PIPE_FIX, 17);
        }
        for (int i = 0; i < Buffers && i < sequence * Pages; ++i) {
            auto ev = static_cast<event_t>(i);
            wait_flag(PIPE_MTE1, PIPE_MTE2, ev);
            if (i < 2)
                wait_flag(PIPE_M, PIPE_MTE1, ev);
            if (i < Slots && i < sequence)
                wait_flag(PIPE_FIX, PIPE_M, ev);
            if constexpr (MX) {
                if (i < 2 && i < sequence)
                    wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(i + 4));
            }
        }
        pipe_barrier(PIPE_ALL);
    }
};

template <int K, int N, bool MX = true>
__aicore__ inline void dense(Data x, Data xs, Data weight, Data ws, __gm__ BF *y, int rows) {
    // Taller projections amortize each weight load over more rows.
    // Narrow latent and shared projections schedule their own rows.
    if (rows >= (N == 1536 ? 384 : 192))
        Project<K, N, true, MX>::run(x, xs, weight, ws, y, rows, {});
    else
        Project<K, N, false, MX>::run(x, xs, weight, ws, y, rows, {});
}

// Each FIX tile contributes one rounded BF16 value to a disjoint slice
// of the shared result. All K accumulation stays in FP32 on Cube.
template <int K, int N, bool MX = true>
__aicore__ inline void add_projection(Data x, Data xs, Data weight, Data ws, __gm__ BF *out, int rows) {
    set_atomic_bf16();
    set_atomic_add();
    dense<K, N, MX>(x, xs, weight, ws, out, rows);
    set_atomic_none();
}
#endif
} // namespace kimi_moe
