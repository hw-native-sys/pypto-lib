// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#include "activation.hpp"
using namespace kimi_activation;


extern "C" __global__ __vector__ void kimi_situ(__gm__ BF *src, __gm__ BF *dst, int tokens, int width) {
    int groups = (width + Columns - 1) / Columns;
    int jobs = groups * ((tokens + Rows - 1) / Rows);
    for (int job = get_block_idx(); job < jobs; job += get_block_num()) {
        int side = (job / get_block_num()) & 1;
        auto tile = reinterpret_cast<__ubuf__ BF *>(side * Pitch * 2);
        auto event = static_cast<event_t>(side);
        int row = job / groups * Rows;
        int col = job % groups * Columns;
        int m = tokens - row < Rows ? tokens - row : Rows;
        int n = width - col < Columns ? width - col : Columns;
        if (job >= 2 * get_block_num())
            wait_flag(PIPE_MTE3, PIPE_MTE2, event);
        for (int h = 0; h < 2; ++h) {
            auto block = src + row * width * 2 + col + h * width;
            copy_gm_to_ubuf_align_v2((__ubuf__ uint8_t *)(tile + h * TileSlots), (__gm__ uint8_t *)block,
                                     0, m, n * 2, 0, 0, false, 0, width * 4, n * 2);
        }
        set_flag(PIPE_MTE2, PIPE_V, event);
        wait_flag(PIPE_MTE2, PIPE_V, event);
        activate(tile, m * n / 128);
        set_flag(PIPE_V, PIPE_MTE3, event);
        wait_flag(PIPE_V, PIPE_MTE3, event);
        copy_ubuf_to_gm_align_v2((__gm__ uint8_t *)(dst + row * width + col),
                                 (__ubuf__ uint8_t *)(tile + 2 * TileSlots), 0, m, n * 2, 0, width * 2, n * 2);
        if (job + 2 * get_block_num() < jobs)
            set_flag(PIPE_MTE3, PIPE_MTE2, event);
    }
    pipe_barrier(PIPE_ALL);
}

extern "C" void run_situ(void *stream, BF *src, BF *dst, int rows, int width, int workers) {
    kimi_situ<<<workers, nullptr, stream>>>(src, dst, rows, width);
}
