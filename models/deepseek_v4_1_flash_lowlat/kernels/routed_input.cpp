// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include "mxfp8_projection_m16.hpp"

using namespace pto;
using namespace dsv41;

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
#ifdef __DAV_VEC__
    constexpr int Width = 5120;
    constexpr int CodeWidth = M * Width / Group;
    using Row = Tile<TileType::Vec, uint8_t, 1, Width>;
    using Codes = Tile<TileType::Vec, uint16_t, 1, CodeWidth / 2>;
    using RowGM = GlobalTensor<uint8_t, Shape<1, 1, 1, 1, Width>, pto::Stride<Width, Width, Width, Width, 1>>;
    using CodeGM = GlobalTensor<uint16_t, Shape<1, 1, 1, 1, CodeWidth / 2>,
                                pto::Stride<CodeWidth / 2, CodeWidth / 2, CodeWidth / 2, CodeWidth / 2, 1>>;
    auto* a = data<uint8_t>(args, 0);
    auto* scale = data<uint16_t>(args, 1);
    auto* counts = data<int32_t>(args, 2);
    auto* tokens = data<int32_t>(args, 3);
    auto* output = data<uint8_t>(args, 4);
    auto* out_scale = data<uint16_t>(args, 5);
    const int active_at = args[6];
    dcci(counts + active_at, SINGLE_CACHE_LINE);
    const int active = counts[active_at];
    Codes source_scales, selected_scales;
    TASSIGN(source_scales, Width * 2);
    TASSIGN(selected_scales, Width * 2 + CodeWidth);
    CodeGM c(scale);
    TLOAD(source_scales, c);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    Row row, zero;
    TASSIGN(row, 0);
    TASSIGN(zero, Width);
    TEXPANDS(zero, static_cast<uint8_t>(0));
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    for (int slot = get_block_idx(args); slot < active; slot += get_block_num(args)) {
        dcci(tokens + slot * M, SINGLE_CACHE_LINE);
        dcci(counts + slot, SINGLE_CACHE_LINE);
        const int live = counts[slot];
        for (int r = 0; r < live; ++r) {
            const int token = tokens[slot * M + r];
            RowGM source(a + token * Width);
            RowGM dst(output + (slot * M + r) * Width);
            TLOAD(row, source);
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            TSTORE(dst, row);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        }
        for (int r = live; r < M; ++r) {
            RowGM dst(output + (slot * M + r) * Width);
            TSTORE(dst, zero);
        }
        for (int base = 0; base < CodeWidth / 2; base += M) {
            for (int r = 0; r < live; ++r) {
                const int token = tokens[slot * M + r];
                selected_scales.SetValue(base + r, source_scales.GetValue(base + token));
            }
            for (int r = live; r < M; ++r) selected_scales.SetValue(base + r, 0x7f7f);
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        CodeGM dst(out_scale + slot * CodeWidth / 2);
        TSTORE(dst, selected_scales);
        pipe_barrier(PIPE_ALL);
    }
#endif
}
