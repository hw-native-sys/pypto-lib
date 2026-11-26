// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once
#include "mxfp8_projection_m16.hpp"

namespace dsv41 {
#ifdef __DAV_CUBE__
constexpr int Chunk = 128;

template <int NT, int Width>
__aicore__ inline void project(__gm__ bfloat16_t* x, __gm__ bfloat16_t* weight, Acc<NT>& acc)
{
    MatNZ<bfloat16_t, M, Chunk> am;
    using BMat = Tile<TileType::Mat, bfloat16_t, Chunk, NT, BLayout::RowMajor, Chunk, NT,
                      SLayout::ColMajor>;
    BMat bm;
    TileLeft<bfloat16_t, M, Chunk> a;
    TileRight<bfloat16_t, Chunk, NT> b;
    TASSIGN(am, 0);
    TASSIGN(bm, M * Chunk * sizeof(bfloat16_t));
    TASSIGN(a, 0);
    TASSIGN(b, 0);
    using X = GM<bfloat16_t, M, Chunk>;
    using W = GM<bfloat16_t, Chunk, NT, Layout::DN>;
    for (int offset = 0; offset < Width; offset += Chunk) {
        X ga(x + offset, typename X::Shape(M, Chunk), typename X::Stride(M, Width));
        W gw(weight + offset, typename W::Shape(Chunk, NT), typename W::Stride(Width, NT));
        TLOAD(am, ga);
        TLOAD<TLoadL2Hint::NotAllocKeep>(bm, gw);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        TMOV(a, am);
        TMOV(b, bm);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
        if (offset == 0) TMATMUL(acc, a, b);
        else TMATMUL_ACC(acc, acc, a, b);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    }
}

#endif
}  // namespace dsv41
