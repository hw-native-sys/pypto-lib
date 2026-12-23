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
template <int Cols, class Output>
__aicore__ inline void project(__gm__ BF *x, __gm__ BF *w, __gm__ Output *y, int width, int depth, int tile) {
    constexpr int K = 128;
    set_loop3_para(1);
    set_mte2_nz_para((uint64_t(M) << 32) | (1ULL << 16) | 1);
    int col = tile * Cols;
    for (int start = 0; start < depth; start += K) {
        int slot = (start / K) & 1;
        auto ev = static_cast<event_t>(slot);
        auto a1 = (__cbuf__ uint16_t *)(uintptr_t)(slot * 65536);
        auto b1 = a1 + M * K;
        auto a0 = (__ca__ uint16_t *)(uintptr_t)(slot * 32768);
        auto b0 = (__cb__ uint16_t *)(uintptr_t)(slot * 32768);
        if (start >= 2 * K)
            wait_flag(PIPE_MTE1, PIPE_MTE2, ev);
        copy_gm_to_cbuf_multi_nd2nz(a1, (__gm__ uint16_t *)(x + start), 0, depth * 2, 0, M, K, 0, false);
        copy_gm_to_cbuf_align_v2((__cbuf__ uint8_t *)b1, (__gm__ uint8_t *)(w + start * width + col * 16), 0,
                                 K / 16, Cols * 32, 0, 0, false, 0, width * 32, Cols * 32);
        set_flag(PIPE_MTE2, PIPE_MTE1, ev);
        wait_flag(PIPE_MTE2, PIPE_MTE1, ev);
        if (start >= 2 * K)
            wait_flag(PIPE_M, PIPE_MTE1, ev);
        load_cbuf_to_ca(a0, a1, 0, 0, M / 16, K / 16, M / 16, M / 16, false);
        load_cbuf_to_cb(b0, b1, 0, 0, Cols / 16, K / 16, Cols / 16, Cols / 16, false);
        if (start + 2 * K < depth)
            set_flag(PIPE_MTE1, PIPE_MTE2, ev);
        set_flag(PIPE_MTE1, PIPE_M, ev);
        wait_flag(PIPE_MTE1, PIPE_M, ev);
        mad((__cc__ float *)0, (__ca__ BF *)a0, (__cb__ BF *)b0, M, K, Cols, 0, false, false, start == 0);
        if (start + 2 * K < depth)
            set_flag(PIPE_M, PIPE_MTE1, ev);
    }
    sync<PIPE_M, PIPE_FIX>();
    uint64_t shape = (uint64_t(width) << 32) | (uint64_t(M) << 16) | (uint64_t(Cols) << 4);
    constexpr uint64_t mode = sizeof(Output) == 4 ? 0 : uint64_t(QuantMode_t::F322BF16);
    constexpr uint64_t ctrl = (1ULL << 43) | ((mode & 31) << 34) | (((mode >> 5) & 1) << 29) | M;
    copy_matrix_cc_to_gm(y + col, (__cc__ float *)0, shape, ctrl);
    pipe_barrier(PIPE_ALL);
}
