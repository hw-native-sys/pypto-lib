// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include <pto/pto-inst.hpp>
#include "phase2_codec.hpp"

using namespace dsv41;
using namespace pto;

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
#ifdef __DAV_VEC__
    constexpr int Top = 512;
    constexpr int Columns = 64;
    auto* logical = phase2_data<int32_t>(args, 0);
    auto* request = phase2_data<int32_t>(args, 1);
    auto* pages = phase2_data<int32_t>(args, 2);
    auto* physical = phase2_data<int32_t>(args, 3);
    const int rows = args[8];
    const int anchor = request[0];
    using Vector = Tile<TileType::Vec, int32_t, 1, Columns>;
    using Global = GlobalTensor<int32_t, TileShape2D<int32_t, 1, Columns>, BaseShape2D<int32_t, 1, Columns>>;
    Vector block;
    TASSIGN(block, 0);
    for (int item = get_block_idx(args); item < rows * (Top / Columns); item += get_block_num(args)) {
        const int row = item / (Top / Columns);
        Global src(logical + item * Columns), dst(physical + item * Columns);
        TLOAD(block, src);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        for (int i = 0; i < Columns; ++i) {
            const int id = block.GetValue(i);
            block.SetValue(i, physical_key(id, anchor, args[7], row, args[4], pages, args[5], args[6]));
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        TSTORE(dst, block);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    }
#endif
}
