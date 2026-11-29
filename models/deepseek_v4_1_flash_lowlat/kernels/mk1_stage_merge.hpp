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
#include "o_latent_rope.hpp"
#include "mk1_merge_tiles_bulk.hpp"

namespace mk1_stage_merge {
using namespace ::dsv41;


using namespace dsv41;

#ifdef __DAV_VEC__
namespace {
constexpr int Cols = AttentionWidth;
constexpr int Panels = Cols / KTile;
using Head = Tile<TileType::Vec, bfloat16_t, 1, Cols>;
using Encoded = Tile<TileType::Vec, F, 1, Cols>;
using Codes = Tile<TileType::Vec, uint8_t, Panels, 32>;
using Angle = Tile<TileType::Vec, float, 1, KTile / 2>;

__tf__ __aicore__ inline void encode_head(
    Encoded::TileDType __out__ payload, Codes::TileDType __out__ scales,
    Head::TileDType __in__ input, Angle::TileDType __in__ cosine, Angle::TileDType __in__ sine, bool active, bool rotate)
{
    auto* src = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(input);
    auto* c = (__ubuf__ float*)__cce_get_tile_ptr(cosine);
    auto* s = (__ubuf__ float*)__cce_get_tile_ptr(sine);
    auto* dst = (__ubuf__ uint8_t*)__cce_get_tile_ptr(payload);
    auto* codes = (__ubuf__ uint16_t*)__cce_get_tile_ptr(scales);
    __VEC_SCOPE__ {
        MaskReg full = pset_b32(PAT_ALL);
        MaskReg lower = pset_b32(PAT_VL32), upper;
        pnot(upper, lower, full);
        MaskReg one = pset_b16(PAT_VL1);
        RegTensor<int32_t> zero, max_reciprocal;
        vbr(zero, 0);
        vbr(max_reciprocal, 254);
        for (uint16_t part = 0; part < Panels; ++part) {
            RegTensor<float> value;
            RegTensor<int32_t> exponent;
            vbr(value, 0.0f);
            vbr(exponent, ScaleOne);
            if (active) {
                RegTensor<bfloat16_t> bf;
                vlds(bf, src, part * KTile, UNPK_B16);
                vcvt(value, bf, full, PART_EVEN);
                if (rotate && part == Panels - 1) {
                    RegTensor<float> ct, st;
                    vlds(ct, c, 0, NORM);
                    vlds(st, s, 0, NORM);
                    inverse_rotary_register(value, ct, st, lower);
                    vcvt(bf, value, full, ROUND_R, RS_DISABLE, PART_EVEN);
                    vcvt(value, bf, full, PART_EVEN);
                }
                RegTensor<float> magnitude, lo, hi, maximum;
                vabs(magnitude, value, full);
                vcmax(lo, magnitude, lower);
                vcmax(hi, magnitude, upper);
                vdup(lo, lo, full, POS_LOWEST, MODE_ZEROING);
                vdup(hi, hi, full, POS_LOWEST, MODE_ZEROING);
                vsel(maximum, lo, hi, lower);
                vshrs(exponent, (RegTensor<int32_t>&)maximum, 23, full, MODE_ZEROING);
                vadds(exponent, exponent, -8, full, MODE_ZEROING);
                vmax(exponent, exponent, zero, full, MODE_ZEROING);
                RegTensor<int32_t> reciprocal;
                vsub(reciprocal, max_reciprocal, exponent, full);
                vshls(reciprocal, reciprocal, 23, full);
                MaskReg positive;
                vcmps_gt(positive, exponent, 0, full);
                vmul(value, value, (RegTensor<float>&)reciprocal, positive, MODE_ZEROING);
                vmaxs(value, value, -448.0f, full, MODE_ZEROING);
                vmins(value, value, 448.0f, full, MODE_ZEROING);
            }
            vector_f8e4m3 fp8;
            vcvt(fp8, value, full, ROUND_R, RS_ENABLE, PART_P0);
            vsts((vector_u8&)fp8, dst, part * KTile, PK4_B32, full);
            RegTensor<uint32_t> first, second;
            vdup(first, (RegTensor<uint32_t>&)exponent, full, POS_LOWEST, MODE_ZEROING);
            vdup(second, (RegTensor<uint32_t>&)exponent, full, POS_HIGHEST, MODE_ZEROING);
            vshls(second, second, 8u, full, MODE_ZEROING);
            vor(first, first, second, full);
            vsts((RegTensor<uint16_t>&)first, codes, part * 16, ONEPT_B16, one);
        }
    }
}
}  // namespace
#endif

__aicore__ inline void run(mk1::StageArgs args)
{
#ifdef __DAV_VEC__
    const int rows = args[10], heads = args[11], padded = args[12], extra = args[13], group_k = args[14];
    auto* window = mk1::data<float>(args, 0);
    auto* window_stats = mk1::data<float>(args, 1);
    auto* compressed = mk1::data<float>(args, 2);
    auto* compressed_stats = mk1::data<float>(args, 3);
    auto* sink = mk1::data<float>(args, 4);
    auto* cos = mk1::data<float>(args, 5);
    auto* sin = mk1::data<float>(args, 6);
    auto* counts = mk1::data<int32_t>(args, 7);
    auto* payload = mk1::data<F>(args, 8);
    auto* codes = mk1::data<uint8_t>(args, 9);
    dcci(counts, SINGLE_CACHE_LINE);
    const int active = counts[0] < rows ? counts[0] : rows;
    constexpr int HeadUb = AttentionMaxParts * (AttentionStatsWidth + 2) * sizeof(float)
                          + 3 * Cols * sizeof(float);
    constexpr int CosUb = HeadUb + Cols * sizeof(bfloat16_t);
    constexpr int SinUb = CosUb + KTile / 2 * sizeof(float);
    constexpr int PayloadUb = SinUb + KTile / 2 * sizeof(float);
    constexpr int CodesUb = PayloadUb + Cols * sizeof(F);
    Head head_values;
    Angle cosine, sine;
    Encoded encoded;
    Codes scales;
    TASSIGN(head_values, HeadUb);
    TASSIGN(cosine, CosUb);
    TASSIGN(sine, SinUb);
    TASSIGN(encoded, PayloadUb);
    TASSIGN(scales, CodesUb);
    const int panels = heads;
    const int workers = get_block_num(args);
    using FP8Pad = Tile<TileType::Vec, F, M, Cols, BLayout::RowMajor, DYNAMIC, Cols>;
    using U8Pad = Tile<TileType::Vec, uint8_t, M, Cols, BLayout::RowMajor, DYNAMIC, Cols>;
    using PadShape = TileShape2D<F, DYNAMIC, Cols>;
    using PadStride = pto::Stride<1, 1, 1, DYNAMIC, 1>;
    const int worker = get_block_idx(args);
    const int padding_worker = worker - rows * panels;
    const int initial_panel = padding_worker >= 0 && padding_worker < 2 * panels
        ? padding_worker % panels : panels;
    const int half = padding_worker / panels;
    const int pad_begin = active + (M - active) * half / 2;
    const int pad_end = active + (M - active) * (half + 1) / 2;
    for (int panel = initial_panel; pad_begin < pad_end && panel < panels; panel += workers) {
        const int col = panel * Cols;
        FP8Pad pad(pad_end - pad_begin);
        U8Pad bytes(pad_end - pad_begin);
        TASSIGN(pad, 0);
        TASSIGN(bytes, 0);
        TEXPANDS(bytes, static_cast<uint8_t>(0));
        TEXPANDS(scales, static_cast<uint8_t>(ScaleOne));
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        auto* out = payload + col / group_k * M * group_k + pad_begin * group_k + col % group_k;
        GlobalTensor<F, PadShape, PadStride> target(out, PadShape(pad_end - pad_begin, Cols),
                                                    PadStride(1, 1, 1, group_k, 1));
        TSTORE(target, pad);
        pto_copy_ubuf_to_gm_align_v2(codes + col / Group * M + 2 * pad_begin, (__ubuf__ uint8_t*)scales.data(),
                                     0, Panels, 2 * (pad_end - pad_begin), 0, 2 * M, 32);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    }
    for (int item = get_block_idx(args); item < active * panels; item += workers) {
        const int row = item / panels, panel = item % panels, head = panel;
        const int col = panel * Cols;
        const bool rotate = true;
        if (row < active) {
            const int win = row * AttentionWindowParts * padded + head;
            const int cmp = row * extra * padded + head;
            if (rotate) {
                GlobalRow<float, KTile / 2> c(cos + row * KTile / 2), s(sin + row * KTile / 2);
                TLOAD(cosine, c);
                TLOAD(sine, s);
            }
            merge_attention_row(window + win * AttentionWidth,
                                window_stats + win * AttentionStatsWidth,
                                compressed + cmp * AttentionWidth,
                                compressed_stats + cmp * AttentionStatsWidth, sink[head], padded, extra,
                                head_values);
        }
        encode_head(encoded.data(), scales.data(), head_values.data(), cosine.data(), sine.data(), row < active,
                    rotate);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        GlobalRow<F, Cols> dst(payload + col / group_k * M * group_k + row * group_k + col % group_k);
        TSTORE(dst, encoded);
        pto_copy_ubuf_to_gm_align_v2(codes + col / Group * M + 2 * row, (__ubuf__ uint8_t*)scales.data(),
                                     0, Panels, 2, 0, 2 * M, 32);
        if (item + workers < active * panels) {
            // A later row reuses the rotary tables in this worker's UB.
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        }
    }
    pipe_barrier(PIPE_MTE3);
#endif
}

}
