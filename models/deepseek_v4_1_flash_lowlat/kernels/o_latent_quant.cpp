// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------


#include "activation_mxfp8_m16.hpp"

using namespace dsv41;

#ifdef __DAV_VEC__
namespace {
constexpr int HeadWidth = 512;
constexpr int PanelsPerHead = HeadWidth / KTile;
using Rope = Tile<TileType::Vec, float, M, KTile / 2>;
using Weights = Tile<TileType::Vec, float, 1, M>;

__tf__ __aicore__ void inverse_rope(
    Vec64<bfloat16_t>::TileDType __out__ result, Vec64<bfloat16_t>::TileDType __in__ tile, Rope::TileDType __in__ cosine, Rope::TileDType __in__ sine,
    int rows)
{
    auto* values = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(tile);
    auto* out = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(result);
    auto* c = (__ubuf__ float*)__cce_get_tile_ptr(cosine);
    auto* s = (__ubuf__ float*)__cce_get_tile_ptr(sine);
    __VEC_SCOPE__ {
        MaskReg full = pset_b32(PAT_ALL);
        MaskReg half = pset_b32(PAT_VL32);
        for (uint16_t row = 0; row < rows; ++row) {
            RegTensor<bfloat16_t> bf;
            RegTensor<float> value, even, odd, cos_v, sin_v, a, b, re, im, unused;
            vlds(bf, values, row * KTile, UNPK_B16);
            vcvt(value, bf, full, PART_EVEN);
            vlds(cos_v, c, row * (KTile / 2), NORM);
            vlds(sin_v, s, row * (KTile / 2), NORM);
            vdintlv(even, odd, value, value);
            vmul(a, even, cos_v, half, MODE_ZEROING);
            vmul(b, odd, sin_v, half, MODE_ZEROING);
            vadd(re, a, b, half, MODE_ZEROING);
            vmul(a, odd, cos_v, half, MODE_ZEROING);
            vmul(b, even, sin_v, half, MODE_ZEROING);
            vsub(im, a, b, half);
            vintlv(value, unused, re, im);
            vcvt(bf, value, full, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(bf, out, row * KTile, PK_B32, full);
        }
        mem_bar(VST_VLD);
    }
}
}  // namespace
#endif

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
#ifdef __DAV_VEC__
    const int width = args[6];
    const int group_k = args[7];
    const int panels = width / KTile;
    auto* x = data<bfloat16_t>(args, 0);
    auto* c = data<float>(args, 1);
    auto* s = data<float>(args, 2);
    auto* active = data<int32_t>(args, 3);
    auto* payload = data<F>(args, 4);
    auto* codes = data<uint8_t>(args, 5);
    dcci(active, SINGLE_CACHE_LINE);
    const int rows = active[0];
    Vec64<bfloat16_t> src;
    Rope cos, sin;
    Weights weights;
    Vec64<F> packed;
    ScalePair scale;
    TASSIGN(src, 0);
    TASSIGN(cos, 2048);
    TASSIGN(sin, 4096);
    TASSIGN(weights, 6144);
    TASSIGN(packed, 6208);
    TASSIGN(scale, 7232);
    using Act = GM<bfloat16_t, M, KTile>;
    using Out = GM<F, M, KTile>;
    using Code = GM<uint8_t, 1, M * Groups>;
    for (int panel = get_block_idx(args); panel < panels; panel += get_block_num(args)) {
        const int col = panel * KTile;
        const int group = col / group_k;
        const int lane = col % group_k;
        const bool rotate = panel % PanelsPerHead == PanelsPerHead - 1;
        Act input(x + col, typename Act::Shape(M, KTile), typename Act::Stride(M, width));
        TLOAD(src, input);
        if (rotate) {
            using Table = GM<float, M, KTile / 2>;
            Table cc(c, typename Table::Shape(M, KTile / 2), typename Table::Stride(M, KTile / 2));
            Table ss(s, typename Table::Shape(M, KTile / 2), typename Table::Stride(M, KTile / 2));
            TLOAD(cos, cc);
            TLOAD(sin, ss);
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        if (rotate) inverse_rope(src.data(), src.data(), cos.data(), sin.data(), rows);
        quantize_panel<false, false>(packed.data(), scale.data(), src.data(), src.data(), weights.data(), rows, KTile);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        Out output(payload + group * M * group_k + lane, typename Out::Shape(M, KTile),
                   typename Out::Stride(M, group_k));
        Code sc(codes + col / Group * M);
        TSTORE(output, packed);
        TSTORE(sc, scale);
        pipe_barrier(PIPE_ALL);
    }
#endif
}
