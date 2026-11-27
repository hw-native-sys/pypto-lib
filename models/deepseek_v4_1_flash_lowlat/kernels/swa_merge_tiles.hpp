// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once

#include <pto/pto-inst.hpp>

namespace dsv41 {
#ifdef __DAV_VEC__
using namespace pto;

constexpr int AttentionWidth = 512;
constexpr int AttentionStatsWidth = 16;
constexpr int AttentionWindowParts = 5;
constexpr int AttentionMaxParts = 32;

using StatTile = Tile<TileType::Vec, float, AttentionMaxParts, AttentionStatsWidth>;
using Scalars = Tile<TileType::Vec, float, 1, AttentionMaxParts>;

template <typename T, int Cols>
using GlobalRow = GlobalTensor<T, TileShape2D<T, 1, Cols>, BaseShape2D<T, 1, Cols>>;

__aicore__ inline void load_attention_stats(__gm__ float* base, int part_count, int stride, int local_offset)
{
    if (part_count == 0) return;
    using TileRows = Tile<TileType::Vec, float, AttentionMaxParts, AttentionStatsWidth,
                          BLayout::RowMajor, DYNAMIC, AttentionStatsWidth>;
    using Shape = TileShape2D<float, DYNAMIC, AttentionStatsWidth>;
    using Stride = pto::Stride<1, 1, 1, DYNAMIC, 1>;
    TileRows dst(part_count);
    TASSIGN(dst, local_offset * AttentionStatsWidth * sizeof(float));
    GlobalTensor<float, Shape, Stride> src(base, Shape(part_count, AttentionStatsWidth),
                                           Stride(1, 1, 1, stride, 1));
    TLOAD(dst, src);
}

__aicore__ inline __gm__ float* attention_part_address(__gm__ float* window, __gm__ float* compressed, int part, int stride)
{
    return part < AttentionWindowParts ? window + part * stride : compressed + (part - AttentionWindowParts) * stride;
}

__tf__ __aicore__ inline void exponentiate_factors(Scalars::TileDType __in__ values, uint16_t used)
{
    auto* pointer = (__ubuf__ float*)__cce_get_tile_ptr(values);
    __VEC_SCOPE__ {
        uint32_t lanes = used;
        MaskReg mask = plt_b32(lanes, POST_UPDATE);
        RegTensor<float> exponents;
        vlds(exponents, pointer, 0, NORM);
        vexp(exponents, exponents, mask, MODE_ZEROING);
        vsts(exponents, pointer, 0, NORM_B32, mask);
    }
}

template <int Cols>
__aicore__ inline void merge_attention_row(
    __gm__ float* window, __gm__ float* ws, __gm__ float* compressed, __gm__ float* cs,
    float sink_score, int padded, int extra, Tile<TileType::Vec, bfloat16_t, 1, Cols>& out)
{
    const int stat_stride = padded * AttentionStatsWidth;
    constexpr int ScalarUb = AttentionMaxParts * AttentionStatsWidth * sizeof(float);
    constexpr int PartUb = ScalarUb + 2 * AttentionMaxParts * sizeof(float);
    StatTile raw;
    Scalars factors, denom;
    constexpr int NumeratorsUb = 32768;
    Tile<TileType::Vec, float, 1, Cols> acc, part_values;
    TASSIGN(raw, 0);
    TASSIGN(factors, ScalarUb);
    TASSIGN(denom, ScalarUb + AttentionMaxParts * sizeof(float));
    TASSIGN(acc, PartUb);
    load_attention_stats(ws, AttentionWindowParts, stat_stride, 0);
    load_attention_stats(cs, extra, stat_stride, AttentionWindowParts);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
    int live[AttentionMaxParts];
    int count = 0;
    float common = sink_score;
    for (int part = 0; part < AttentionWindowParts + extra; ++part) {
        if (raw.GetValue(part * AttentionStatsWidth + 1) <= 0.0f) continue;
        const float maximum = raw.GetValue(part * AttentionStatsWidth);
        if (maximum > common) common = maximum;
        live[count++] = part;
    }
    for (int i = 0; i < count; ++i) {
        TASSIGN(part_values, NumeratorsUb + i * Cols * sizeof(float));
        GlobalRow<float, Cols> gm(attention_part_address(window, compressed, live[i], padded * AttentionWidth));
        TLOAD(part_values, gm);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    factors.SetValue(0, sink_score - common);
    for (int i = 0; i < count; ++i)
        factors.SetValue(i + 1, raw.GetValue(live[i] * AttentionStatsWidth) - common);
    set_flag(PIPE_S, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
    exponentiate_factors(factors.data(), count + 1);
    TEXPANDS(acc, 0.0f);
    set_flag(PIPE_V, PIPE_S, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
    float total = factors.GetValue(0);
    for (int i = 0; i < count; ++i)
        total += factors.GetValue(i + 1) * raw.GetValue(live[i] * AttentionStatsWidth + 1);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    for (int i = 0; i < count; ++i) {
        TASSIGN(part_values, NumeratorsUb + i * Cols * sizeof(float));
        TMULS(part_values, part_values, factors.GetValue(i + 1));
        TADD(acc, acc, part_values);
    }
    TEXPANDS(denom, total);
    TRECIP(denom, denom);
    set_flag(PIPE_V, PIPE_S, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
    TMULS(acc, acc, denom.GetValue(0));
    TCVT(out, acc, RoundMode::CAST_RINT);
}
#endif
}  // namespace dsv41
