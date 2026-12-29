// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include <cstdint>

#ifdef __DAV_CUBE__
namespace kimi_dsa {

// One Cube worker owns a full K reduction for each output tile.
template <int Columns, int Width = 1536>
__aicore__ inline void qa_tile(__gm__ bfloat16_t *x, __gm__ bfloat16_t *w, __gm__ bfloat16_t *out, int rows) {
    constexpr int Depth = 7168;
    constexpr int Panel = 256, K = 128, Banks = 4;
    static_assert(Banks * (128 + Columns) * Panel * 2 <= 512 * 1024);
    static_assert(Columns * K * 2 <= 32768);
    int m = (rows + 15) & ~15;
    set_loop3_para(1);
    set_mte2_nz_para((uint64_t(m) << 32) | (1ULL << 16) | 1);
    for (int i = 0; i < Banks; ++i) {
        set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(i));
        set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(i + Banks));
    }
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    auto c = (__cc__ float *)0;
    for (int k = 0; k < Depth; k += Panel) {
        int bank = k / Panel % Banks;
        auto ex = static_cast<event_t>(bank);
        auto ew = static_cast<event_t>(bank + Banks);
        auto a1 = (__cbuf__ uint16_t *)(uintptr_t)(bank * (128 + Columns) * Panel * 2);
        auto b1 = a1 + 128 * Panel;

        // FRACTAL_NZ [K,N] has contiguous [K,16] stripes. Keep that order in L1.
        wait_flag(PIPE_MTE1, PIPE_MTE2, ew);
        auto src = (__gm__ uint8_t *)(w + k * 16);
        copy_gm_to_cbuf_align_v2((__cbuf__ uint8_t *)b1, src, 0, Columns / 16, Panel * 32, 0, 0,
                                 false, 0, Depth * 32, Panel * 32);
        set_flag(PIPE_MTE2, PIPE_MTE1, ew);
        wait_flag(PIPE_MTE1, PIPE_MTE2, ex);
        copy_gm_to_cbuf_multi_nd2nz(a1, (__gm__ uint16_t *)(x + k), 0, Depth * 2, 0, rows, Panel, 0, false);
        set_flag(PIPE_MTE2, PIPE_MTE1, ex);

#pragma unroll
        for (int part = 0; part < Panel / K; ++part) {
            auto e = static_cast<event_t>(part);
            auto a0 = (__ca__ uint16_t *)(uintptr_t)(part * 32768);
            auto b0 = (__cb__ uint16_t *)(uintptr_t)(part * 32768);
            wait_flag(PIPE_M, PIPE_MTE1, e);
            if (part == 0)
                wait_flag(PIPE_MTE2, PIPE_MTE1, ew);
            load_cbuf_to_cb(b0, b1 + part * K * 16, 0, 0, K / 16, Columns / 16, Panel / 16, Columns / 16, true);
            if (part == 1)
                set_flag(PIPE_MTE1, PIPE_MTE2, ew);
            if (part == 0)
                wait_flag(PIPE_MTE2, PIPE_MTE1, ex);
            load_cbuf_to_ca(a0, a1 + part * K * m, 0, 0, m / 16, K / 16, m / 16, m / 16, false);
            if (part == 1)
                set_flag(PIPE_MTE1, PIPE_MTE2, ex);
            set_flag(PIPE_MTE1, PIPE_M, e);
            wait_flag(PIPE_MTE1, PIPE_M, e);
            mad(c, (__ca__ bfloat16_t *)a0, (__cb__ bfloat16_t *)b0, m, K, Columns, 0, false, false,
                k == 0 && part == 0);
            set_flag(PIPE_M, PIPE_MTE1, e);
        }
    }
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    uint64_t shape = (uint64_t(Width) << 32) | (uint64_t(rows) << 16) | (uint64_t(Columns) << 4);
    constexpr uint64_t mode = uint64_t(QuantMode_t::F322BF16);
    constexpr uint64_t control = (1ULL << 43) | ((mode & 31) << 34) | (((mode >> 5) & 1) << 29);
    copy_matrix_cc_to_gm(out, c, shape, control | m);
    for (int i = 0; i < Banks; ++i) {
        wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(i));
        wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(i + Banks));
    }
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    pipe_barrier(PIPE_ALL);
}

__aicore__ inline void qa_project(__gm__ bfloat16_t *x, __gm__ bfloat16_t *weight, __gm__ bfloat16_t *raw,
                                  int rows, int block, int grid) {
    // One or two row tiles share 32 independent tasks.
    for (int tile = block; tile < 32; tile += grid) {
        if (rows <= 128) {
            int col = tile * 48;
            qa_tile<48>(x, weight + col * 7168, raw + col, rows);
        } else {
            int row = tile / 16 * 128;
            int col = tile % 16 * 96;
            int valid = rows - row < 128 ? rows - row : 128;
            qa_tile<96>(x + row * 7168, weight + col * 7168, raw + row * 1536 + col, valid);
        }
    }
}
} // namespace kimi_dsa
#endif
