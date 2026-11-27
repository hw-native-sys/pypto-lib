// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include "mxfp8_projection_m16.hpp"

using namespace dsv41;

namespace {
constexpr int Cols = 320;
constexpr int MaxTopK = 6;
constexpr int RouteStride = 8;
using VectorPart = Tile<TileType::Vec, float, 1, Cols>;
using PackedPart = Tile<TileType::Vec, bfloat16_t, 1, Cols>;
using PackedRow = GlobalTensor<bfloat16_t, Shape<1, 1, 1, 1, Cols>, pto::Stride<1, 1, 1, 1, 1>>;
using Row = GlobalTensor<float, Shape<1, 1, 1, 1, Cols>, pto::Stride<1, 1, 1, 1, 1>>;
}  // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
    auto* shared = data<float>(args, 0);
    auto* experts = data<float>(args, 1);
    auto* reverse = data<int32_t>(args, 2);
    auto* out = data<float>(args, 3);
    const int rows = args[4], width = args[5], topk = args[6];
    const bool bf16_wire = args[7];
    const int tiles = width / Cols, workers = get_block_num(args);
    for (int row = 0; row < rows; row += 2) dcci(reverse + row * RouteStride, SINGLE_CACHE_LINE);

    VectorPart acc, parts[MaxTopK];
    PackedPart packed;
    TASSIGN(packed, (MaxTopK + 1) * Cols * sizeof(float));
    TASSIGN(acc, 0);
    for (int i = 0; i < MaxTopK; ++i) TASSIGN(parts[i], (i + 1) * Cols * sizeof(float));
    for (int tile = get_block_idx(args); tile < rows * tiles; tile += workers) {
        const int row = tile / tiles;
        const int col = tile % tiles * Cols;
        Row sh(shared + row * width + col);
        TLOAD(acc, sh);
        int parts_count = 0;
        for (int route = 0; route < topk; ++route) {
            const int index = reverse[row * RouteStride + route];
            if (index >= 0) {
                Row part(experts + index * width + col);
                TLOAD(parts[parts_count], part);
                ++parts_count;
            }
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        for (int route = 0; route < parts_count; ++route) {
            TADD(acc, acc, parts[route]);
        }
        if (bf16_wire) TCVT(packed, acc, RoundMode::CAST_RINT);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        if (bf16_wire) {
            PackedRow dst(reinterpret_cast<__gm__ bfloat16_t*>(out) + row * width + col);
            TSTORE(dst, packed);
        } else {
            Row dst(out + row * width + col);
            TSTORE(dst, acc);
        }
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    }
}
