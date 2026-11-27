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

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
#ifdef __DAV_CUBE__
    constexpr int NTile = 64;
    const int hidden = args[8];
    const int q_width = args[9], kv_width = args[10];
    const int q_tiles = q_width / NTile;
    auto* x = data<F>(args, 0);
    auto* scale = data<S>(args, 1);
    for (int tile = get_block_idx(args); tile < q_tiles + kv_width / NTile; tile += get_block_num(args)) {
        const bool query = tile < q_tiles;
        const int col = (query ? tile : tile - q_tiles) * NTile;
        const int width = query ? q_width : kv_width;
        auto* weight = data<F>(args, query ? 2 : 4);
        auto* weight_scale = data<S>(args, query ? 3 : 5);
        auto* output = data<bfloat16_t>(args, query ? 6 : 7);
        project_fp8<NTile>(x, scale, weight, weight_scale, output + col, hidden, width, col, width, 0, hidden);
    }
#endif
}
