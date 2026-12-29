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
__aicore__ inline void load_numerators(__gm__ float* base, int parts, int stride, int destination)
{
    if (parts == 0) return;
    using Rows = Tile<TileType::Vec, float, AttentionMaxParts, Cols, BLayout::RowMajor, DYNAMIC, Cols>;
    using Shape = TileShape2D<float, DYNAMIC, Cols>;
    using Stride = pto::Stride<1, 1, 1, DYNAMIC, 1>;
    Rows target(parts);
    TASSIGN(target, destination);
    GlobalTensor<float, Shape, Stride> source(base, Shape(parts, Cols), Stride(1, 1, 1, stride, 1));
    TLOAD(target, source);
}

template <int FactorPitch = 1>
__tf__ __aicore__ inline void merge_factors(StatTile::TileDType __in__ input, Scalars::TileDType __out__ output,
                                           Scalars::TileDType __out__ normalization, uint16_t parts, float sink)
{
    auto* stats = (__ubuf__ float*)__cce_get_tile_ptr(input);
    auto* factors = (__ubuf__ float*)__cce_get_tile_ptr(output);
    auto* norm = (__ubuf__ float*)__cce_get_tile_ptr(normalization);
    __VEC_SCOPE__ {
        uint32_t size = parts;
        const MaskReg valid = plt_b32(size, POST_UPDATE);
        const MaskReg scalar = pset_b32(PAT_VL1);
        RegTensor<uint32_t> index;
        vci((vector_s32&)index, 0, INC_ORDER);
        vshls(index, index, 4u, valid, MODE_ZEROING);
        RegTensor<float> peaks, sums, invalid, maximum, sink_score, weights, total;
        vgather2(peaks, stats, index, valid);
        vadds(index, index, 1u, valid, MODE_ZEROING);
        vgather2(sums, stats, index, valid);
        MaskReg live;
        vcmps_gt(live, sums, 0.0f, valid);
        vbr(invalid, -1e30f);
        vsel(peaks, peaks, invalid, live);
        vcmax(maximum, peaks, valid, MODE_ZEROING);
        vdup(maximum, maximum, valid, POS_LOWEST, MODE_ZEROING);
        vmaxs(maximum, maximum, sink, valid, MODE_ZEROING);
        vsub(weights, peaks, maximum, valid, MODE_ZEROING);
        vexp(weights, weights, valid, MODE_ZEROING);
        if constexpr (FactorPitch == 8) {
            vci((vector_s32&)index, 0, INC_ORDER);
            vshls(index, index, 3u, valid, MODE_ZEROING);
            vscatter(weights, factors, index, valid);
        } else {
            static_assert(FactorPitch == 1);
            vsts(weights, factors, 0, NORM_B32, valid);
        }
        vmul(total, sums, weights, live, MODE_ZEROING);
        vcadd(total, total, valid, MODE_ZEROING);
        vbr(sink_score, sink);
        vsub(sink_score, sink_score, maximum, scalar, MODE_ZEROING);
        vexp(sink_score, sink_score, scalar, MODE_ZEROING);
        vadd(total, total, sink_score, scalar, MODE_ZEROING);
        RegTensor<float> one;
        vbr(one, 1.0f);
        vdiv(total, one, total, scalar, MODE_ZEROING);
        vsts(total, norm, 0, ONEPT_B32, scalar);
    }
}

template <int Cols, int FactorPitch = 1>
__tf__ __aicore__ inline void reduce_numerators(
    typename Tile<TileType::Vec, float, 1, Cols>::TileDType __in__ numerators,
    Scalars::TileDType __in__ coefficients,
    typename Tile<TileType::Vec, bfloat16_t, 1, Cols>::TileDType __out__ result,
    uint16_t parts, Scalars::TileDType __in__ normalization)
{
    auto* source = (__ubuf__ float*)__cce_get_tile_ptr(numerators);
    auto* factors = (__ubuf__ float*)__cce_get_tile_ptr(coefficients);
    auto* merged = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(result);
    __VEC_SCOPE__ {
        const MaskReg all = pset_b32(PAT_ALL);
        RegTensor<float> inverse;
        auto* norm = (__ubuf__ float*)__cce_get_tile_ptr(normalization);
        vlds(inverse, norm, 0, BRC_B32);
        // Keep the original per-column addition order. Apply one mask per
        // partition so an unused numerator cannot contribute even if stale.
        constexpr int Vectors = Cols / 64;
        RegTensor<float> sums[Vectors];
#pragma unroll
        for (uint16_t v = 0; v < Vectors; ++v) vbr(sums[v], 0.0f);
        for (uint16_t part = 0; part < parts; ++part) {
            RegTensor<float> coefficient;
            MaskReg live;
            vlds(coefficient, factors, part * FactorPitch, BRC_B32);
            vcmps_gt(live, coefficient, 0.0f, all);
#pragma unroll
            for (uint16_t v = 0; v < Vectors; ++v) {
                RegTensor<float> term;
                vlds(term, source, part * Cols + v * 64, NORM);
                vmul(term, term, coefficient, live, MODE_ZEROING);
                vadd(sums[v], sums[v], term, all, MODE_ZEROING);
            }
        }
#pragma unroll
        for (uint16_t v = 0; v < Vectors; ++v) {
            RegTensor<bfloat16_t> result;
            vmul(sums[v], sums[v], inverse, all, MODE_ZEROING);
            vcvt(result, sums[v], all, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(result, merged, v * 64, PK_B32, all);
        }
    }
}

// Window accumulation can run while MTE2 fills the remaining sparse
// numerators. The boundary carries FP32 sums, exactly in original order.
template <int Cols, int FactorPitch, bool Final, bool Resume = Final>
__tf__ __aicore__ inline void stream_numerator_sum(
    typename Tile<TileType::Vec, float, 1, Cols>::TileDType __in__ numerators,
    Scalars::TileDType __in__ coefficients,
    typename Tile<TileType::Vec, float, 1, Cols>::TileDType carry,
    typename Tile<TileType::Vec, bfloat16_t, 1, Cols>::TileDType __out__ result,
    uint16_t parts, Scalars::TileDType __in__ normalization,
    uint16_t first = Final ? AttentionWindowParts : 0)
{
    auto* source = (__ubuf__ float*)__cce_get_tile_ptr(numerators);
    auto* factors = (__ubuf__ float*)__cce_get_tile_ptr(coefficients);
    auto* sums_ub = (__ubuf__ float*)__cce_get_tile_ptr(carry);
    auto* merged = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(result);
    auto* norm = (__ubuf__ float*)__cce_get_tile_ptr(normalization);
    constexpr int Vectors = Cols / 64;
    __VEC_SCOPE__ {
        const MaskReg all = pset_b32(PAT_ALL);
        RegTensor<float> sums[Vectors];
        if constexpr (Resume) mem_bar(VST_VLD);
#pragma unroll
        for (uint16_t v = 0; v < Vectors; ++v) {
            if constexpr (Resume) vlds(sums[v], sums_ub, v * 64, NORM);
            else vbr(sums[v], 0.0f);
        }
        for (uint16_t part = 0; part < parts; ++part) {
            RegTensor<float> coefficient;
            MaskReg live;
            vlds(coefficient, factors, (part + first) * FactorPitch, BRC_B32);
            vcmps_gt(live, coefficient, 0.0f, all);
#pragma unroll
            for (uint16_t v = 0; v < Vectors; ++v) {
                RegTensor<float> term;
                vlds(term, source, part * Cols + v * 64, NORM);
                vmul(term, term, coefficient, live, MODE_ZEROING);
                vadd(sums[v], sums[v], term, all, MODE_ZEROING);
            }
        }
        if constexpr (Final) {
            RegTensor<float> inverse;
            vlds(inverse, norm, 0, BRC_B32);
#pragma unroll
            for (uint16_t v = 0; v < Vectors; ++v) {
                RegTensor<bfloat16_t> normalized;
                vmul(sums[v], sums[v], inverse, all, MODE_ZEROING);
                vcvt(normalized, sums[v], all, ROUND_R, RS_DISABLE, PART_EVEN);
                vsts(normalized, merged, v * 64, PK_B32, all);
            }
        } else {
#pragma unroll
            for (uint16_t v = 0; v < Vectors; ++v) vsts(sums[v], sums_ub, v * 64, NORM_B32, all);
        }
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
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    load_numerators<Cols>(window, AttentionWindowParts, padded * Cols, NumeratorsUb);
    load_numerators<Cols>(compressed, extra, padded * Cols,
                          NumeratorsUb + AttentionWindowParts * Cols * sizeof(float));
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    const int parts = AttentionWindowParts + extra;
    merge_factors(raw.data(), factors.data(), denom.data(), parts, sink_score);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    TASSIGN(part_values, NumeratorsUb);
    reduce_numerators<Cols>(part_values.data(), factors.data(), out.data(), parts, denom.data());
}
#endif
}  // namespace dsv41
