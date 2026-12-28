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
#ifdef __DAV_CUBE__
// Dense MX weights use output panels of 128 columns, ordered by K/32.
// Scale pairs are contiguous for each group of 16 output channels.
template <int K, int N, bool Tall, bool MX>
__aicore__ inline void project(Data x, Data xs, Data weight, Data ws, __gm__ BF *y, int rows) {
    // Preserve the same L1 and L0 byte footprints for BF16 and MXFP8.
    constexpr int Unit = MX ? 1 : 2;
    constexpr int MaxM = Tall ? 256 : 128, Step = 256 / Unit;
    constexpr int K0 = (Tall ? 128 : 256) / Unit, Passes = Step / K0;
    constexpr int Buffers = Tall ? 3 : 4;
    constexpr int Width = 128, Depth = K / Step, Cols = N / Width;
    constexpr int Page = 32768, Pairs = K / 64, Block = K / 32 * Width;
    constexpr int APage = Step * MaxM * Unit, BPage = Step * Width * Unit;
    constexpr int XScale = Buffers * (APage + BPage);
    constexpr int InScale = Tall ? 65536 : 32768, ScalePage = InScale + Page;
    static_assert(MaxM * K0 * Unit == Page && K % Step == 0 && N % Width == 0);
    static_assert(MaxM * Width * 8 <= 256 * 1024 && MaxM * K / 32 <= InScale);
    static_assert(Block <= Page && XScale + 2 * ScalePage <= 512 * 1024);
    int sequence = 0;
    int core = get_block_idx(), cores = get_block_num();
    int M = MaxM;
    if constexpr (Tall) {
        int blocks = (rows + MaxM - 1) / MaxM;
        int waves = (blocks * Cols + cores - 1) / cores;
        int slots = waves * cores / Cols;
        // Spread the rows across the existing number of waves.
        // Only local storage has a 16-row pitch.
        int target = ((rows + slots - 1) / slots + 15) & ~15;
        M = target < MaxM ? target : MaxM;
    }
    set_loop3_para(1);
    int tasks = ((rows + M - 1) / M) * Cols;
    for (int job = core; job < tasks; job += cores, ++sequence) {
        int first = (job / Cols) * M;
        int col = job % Cols;
        int m = rows - first > M ? M : rows - first;
        int aligned = (m + 15) & ~15;
        int side = sequence & 1;
        auto page = static_cast<event_t>(4 + side);
        auto in_sf = reinterpret_cast<L1>(XScale + side * ScalePage);
        auto w_sf = in_sf + InScale;
        auto c = reinterpret_cast<__cc__ float *>(side * MaxM * Width * 4);
        uint8_t hint = rows <= M ? 4 : 0;
        if constexpr (MX) {
            if (sequence >= 2)
                wait_flag(PIPE_MTE1, PIPE_MTE2, page);
            set_mte2_nz_para((uint64_t(Pairs) << 32) | (1ULL << 16) | 1);
            copy_gm_to_cbuf_multi_dn2nz((__cbuf__ uint16_t *)in_sf, (__gm__ uint16_t *)(xs + first * (K / 32)),
                                        0, K / 32, 0, Pairs, m, 0, false);
            copy_gm_to_cbuf_align_v2(w_sf, ws + col * Block, 0, 1, Block, 0, 0, false, hint, Block, Block);
        }
        if (sequence >= 2)
            wait_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(side));
        set_mte2_nz_para((uint64_t(aligned) << 32) | (1ULL << 16) | 1);
        for (int k = 0; k < Depth; ++k) {
            int idx = sequence * Depth + k;
            int bank = idx % Buffers;
            auto slot = static_cast<event_t>(bank);
            auto a1 = reinterpret_cast<L1>(Buffers * BPage + bank * APage);
            auto b1 = reinterpret_cast<L1>(bank * BPage);
            if (idx >= Buffers)
                wait_flag(PIPE_MTE1, PIPE_MTE2, slot);
            if constexpr (MX) {
                copy_gm_to_cbuf_multi_nd2nz(a1, x + first * K + k * Step, 0, K, 0, m, Step, 0, false);
            } else {
                copy_gm_to_cbuf_multi_nd2nz((__cbuf__ uint16_t *)a1,
                                            (__gm__ uint16_t *)x + first * K + k * Step, 0, K * 2, 0, m, Step, 0, false);
            }
            copy_gm_to_cbuf_align_v2(b1, weight + (col * Depth + k) * BPage, 0, 1, BPage, 0, 0, false,
                                     hint, BPage, BPage);
            sync<PIPE_MTE2, PIPE_MTE1>(bank);
            for (int pass = 0; pass < Passes; ++pass) {
                int call = idx * Passes + pass;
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
                    load_cbuf_to_cb_mx(offset / 16, (__cbuf__ void *)w_sf, 0, pair, 8, K0 / 64, Pairs, K0 / 64);
                    load_cbuf_to_cb(b, (__cbuf__ int8_t *)b1 + part * Width, 0, 0, 8, K0 / 32, 8, 8, false);
                } else {
                    load_cbuf_to_ca((__ca__ BF *)a, (__cbuf__ BF *)a1 + part * aligned, 0, 0, aligned / 16,
                                    K0 / 16, aligned / 16, aligned / 16, false);
                    load_cbuf_to_cb((__cb__ BF *)b, (__cbuf__ BF *)b1 + part * Width, 0, 0, 8, K0 / 16, 8, 8, false);
                }
                if (pass + 1 == Passes)
                    set_flag(PIPE_MTE1, PIPE_MTE2, slot);
                sync<PIPE_MTE1, PIPE_M>(call & 1);
                if constexpr (MX) {
                    mad_mx(c, (__ca__ float8_e4m3_t *)a, (__cb__ float8_e4m3_t *)b, m, K0, Width,
                           0, true, false, k == 0 && pass == 0);
                } else {
                    mad(c, (__ca__ BF *)a, (__cb__ BF *)b, m, K0, Width, 0, true, false, k == 0 && pass == 0);
                }
                set_flag(PIPE_M, PIPE_MTE1, ab);
            }
        }
        if constexpr (MX)
            set_flag(PIPE_MTE1, PIPE_MTE2, page);
        sync<PIPE_M, PIPE_FIX>(side);
        constexpr uint64_t mode = uint64_t(QuantMode_t::F322BF16);
        uint64_t shape = (uint64_t(N) << 32) | (uint64_t(m) << 16) | (uint64_t(Width) << 4);
        uint64_t control = (1ULL << 43) | ((mode & 31) << 34) | (((mode >> 5) & 1) << 29) | aligned;
        copy_matrix_cc_to_gm(y + first * N + col * Width, c, shape, control);
        set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(side));
    }
    for (int i = 0; i < Buffers && i < sequence * Depth; ++i) {
        auto ev = static_cast<event_t>(i);
        wait_flag(PIPE_MTE1, PIPE_MTE2, ev);
        if (i < 2)
            wait_flag(PIPE_M, PIPE_MTE1, ev);
        if (i < 2 && i < sequence) {
            wait_flag(PIPE_FIX, PIPE_M, ev);
            if constexpr (MX)
                wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(i + 4));
        }
    }
    pipe_barrier(PIPE_ALL);
}

template <int K, int N, bool MX = true>
__aicore__ inline void dense(Data x, Data xs, Data weight, Data ws, __gm__ BF *y, int rows) {
    // Keep four K pages on shorter requests. For taller projections
    // amortize each weight load over more rows and consume a full
    // 256-byte DMA transfer in two K=128 L0 passes.
    if (rows >= (N == 1536 ? 384 : 192))
        project<K, N, true, MX>(x, xs, weight, ws, y, rows);
    else
        project<K, N, false, MX>(x, xs, weight, ws, y, rows);
}
#endif
} // namespace kimi_moe
