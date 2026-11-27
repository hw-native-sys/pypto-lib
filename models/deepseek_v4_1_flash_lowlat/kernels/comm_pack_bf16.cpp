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

#ifdef __DAV_VEC__
namespace {
constexpr int Width = 5120;
constexpr int Columns = 512;
constexpr int Tiles = Width / Columns;
using Input = Tile<TileType::Vec, float, 1, Columns>;
using Packed = Tile<TileType::Vec, bfloat16_t, 1, Columns>;

__tf__ __aicore__ void pack(Packed::TileDType __out__ output, Input::TileDType __in__ input)
{
    auto* src = (__ubuf__ float*)__cce_get_tile_ptr(input);
    auto* dst = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(output);
    __VEC_SCOPE__ {
        const MaskReg lanes = pset_b32(PAT_ALL);
        for (uint16_t col = 0; col < Columns; col += 64) {
            RegTensor<float> value;
            RegTensor<bfloat16_t> bf;
            vlds(value, src, col, NORM);
            vcvt(bf, value, lanes, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(bf, dst, col, PK_B32, lanes);
        }
    }
}
}  // namespace
#endif

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
#ifdef __DAV_VEC__
    auto* source = data<float>(args, 0) + args[2] * Width;
    auto* packed = reinterpret_cast<__gm__ bfloat16_t*>(data<float>(args, 1));
    const int items = args[3] * Tiles;
    const int workers = get_block_num(args);
    Input input;
    Packed output;
    TASSIGN(input, 0);
    TASSIGN(output, Columns * sizeof(float));
    using Src = GlobalTensor<float, TileShape2D<float, 1, Columns>, BaseShape2D<float, 1, Columns>>;
    using Dst = GlobalTensor<bfloat16_t, TileShape2D<bfloat16_t, 1, Columns>,
                             BaseShape2D<bfloat16_t, 1, Columns>>;
    for (int item = get_block_idx(args); item < items; item += workers) {
        Src a(source + item * Columns);
        Dst b(packed + item * Columns);
        TLOAD(input, a);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        pack(output.data(), input.data());
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        TSTORE(b, output);
        pipe_barrier(PIPE_ALL);
    }
#endif
}
