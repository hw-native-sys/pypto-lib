// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once

#include "mk1_stage_args.hpp"

namespace mk1 {
using namespace dsv41;
constexpr int LocalRopeReady = 8;

#ifdef __DAV_VEC__
constexpr int RopeRows = 6;
constexpr int RopeCols = 64;
constexpr int RopePairs = RopeCols / 2;
using RopeTail = Tile<TileType::Vec, bfloat16_t, RopeRows, RopeCols>;
using RopeTable = Tile<TileType::Vec, float, RopeRows, RopePairs>;

__tf__ __aicore__ inline void rotate_query_tails(RopeTail::TileDType tail_arg,
                                              RopeTable::TileDType __in__ cos_arg,
                                              RopeTable::TileDType __in__ sin_arg)
{
    auto* tail = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(tail_arg);
    auto* cosine = (__ubuf__ float*)__cce_get_tile_ptr(cos_arg);
    auto* sine = (__ubuf__ float*)__cce_get_tile_ptr(sin_arg);
    __VEC_SCOPE__ {
        MaskReg full = pset_b32(PAT_ALL);
        MaskReg half = pset_b32(PAT_VL32);
        for (uint16_t row = 0; row < RopeRows; ++row) {
            RegTensor<bfloat16_t> raw;
            RegTensor<float> cosv, sinv, values, even, odd, a, b, real, imag, unused;
            vlds(raw, tail, row * RopeCols, UNPK_B16);
            vlds(cosv, cosine, row * RopePairs, NORM);
            vlds(sinv, sine, row * RopePairs, NORM);
            vcvt(values, raw, full, PART_EVEN);
            vdintlv(even, odd, values, values);
            vmul(a, even, cosv, half, MODE_ZEROING);
            vmul(b, odd, sinv, half, MODE_ZEROING);
            vsub(real, a, b, half);
            vmul(a, even, sinv, half, MODE_ZEROING);
            vmul(b, odd, cosv, half, MODE_ZEROING);
            vadd(imag, a, b, half, MODE_ZEROING);
            vintlv(values, unused, real, imag);
            vcvt(raw, values, full, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(raw, tail, row * RopeCols, PK_B32, full);
        }
    }
}

__aicore__ inline void qb_rotate_tail(StageArgs args)
{
    constexpr int Width = 4096;
    constexpr int ColumnsPerTile = 128;
    auto* data = mk1::data<bfloat16_t>(args, 19) + args.block * ColumnsPerTile + RopeCols;
    GM<bfloat16_t, RopeRows, RopeCols> dst(data, {RopeRows, RopeCols}, {RopeRows, Width});
    GM<float, RopeRows, RopePairs> coeff_cos(mk1::data<float>(args, 21), {RopeRows, RopePairs},
                                            {RopeRows, RopePairs});
    GM<float, RopeRows, RopePairs> coeff_sin(mk1::data<float>(args, 22), {RopeRows, RopePairs},
                                            {RopeRows, RopePairs});
    RopeTail tail;
    RopeTable cosine, sine;
    TASSIGN(tail, 0);
    TASSIGN(cosine, 1024);
    TASSIGN(sine, 2048);
    TLOAD(cosine, coeff_cos);
    TLOAD(sine, coeff_sin);
    wait_intra_block(PIPE_MTE2, LocalRopeReady);
    TLOAD(tail, dst);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    rotate_query_tails(tail.data(), cosine.data(), sine.data());
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    TSTORE(dst, tail);
}
#endif

}
