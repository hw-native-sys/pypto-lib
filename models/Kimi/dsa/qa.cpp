// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#include <cstdint>
#include "qa.hpp"
#include "rms.hpp"

using QaBF = bfloat16_t;

extern "C" __global__ __aicore__ __mix__(1, 2) void kimi_dsa_front(
    __gm__ QaBF *x, __gm__ QaBF *w, __gm__ QaBF *gamma, __gm__ QaBF *raw, __gm__ QaBF *out,
    __gm__ QaBF *wkva, __gm__ QaBF *kva, int rows) {
    int block = get_block_idx();
    int grid = get_block_num();
#ifdef __DAV_CUBE__
    kimi_dsa::qa_project(x, w, raw, rows, block, grid);
    // Complete the columns of every row before its vector worker reads them.
    ffts_cross_core_sync(PIPE_FIX, (1u << 8) | 1u);
    wait_flag_dev(PIPE_S, 1);
    set_intra_block(PIPE_S, 2);
    set_intra_block(PIPE_S, 18);

    // Project KVA while the vector cores normalize Q-A.
    constexpr int Depth = 7168;
    constexpr int Width = 576;
    constexpr int Rows = 128;
    if (rows <= 8) {
        for (int col = block * 32; col < Width; col += grid * 32)
            kimi_dsa::qa_tile<32, Width>(x, wkva + col * Depth, kva + col, rows);
    } else {
        for (int tile = block; tile < ((rows + Rows - 1) / Rows) * (Width / 64); tile += grid) {
            int col = tile % (Width / 64) * 64;
            int row = tile / (Width / 64) * Rows;
            int valid = rows - row < Rows ? rows - row : Rows;
            kimi_dsa::qa_tile<64, Width>(x + row * Depth, wkva + col * Depth, kva + row * Width + col, valid);
        }
    }
#elif defined(__DAV_VEC__)
    wait_intra_block(PIPE_S, 2);
    qa_rms(raw, gamma, out, rows, block * 2 + get_subblockid(), grid * 2);
#endif
    pipe_barrier(PIPE_ALL);
}

extern "C" void run_front(void *stream, QaBF *x, QaBF *w, QaBF *gamma, QaBF *raw, QaBF *out,
                          QaBF *wkva, QaBF *kva, int rows, int grid) {
    kimi_dsa_front<<<grid, nullptr, stream>>>(x, w, gamma, raw, out, wkva, kva, rows);
}
