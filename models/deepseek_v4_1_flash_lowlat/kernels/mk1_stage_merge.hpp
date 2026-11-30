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

#ifdef __DAV_VEC__
namespace {
constexpr int Cols = AttentionWidth;
constexpr int Panels = Cols / KTile;
using PanelPayload = Tile<TileType::Vec, F, M, KTile>;
using PanelPayloadBytes = Tile<TileType::Vec, uint8_t, M, KTile>;
using PanelCodes = Tile<TileType::Vec, uint8_t, 1, 2 * M>;
using AngleRows = Tile<TileType::Vec, float, M, KTile / 2, BLayout::RowMajor, DYNAMIC, KTile / 2>;
using AngleRow = Tile<TileType::Vec, float, 1, KTile / 2>;
using PanelNumerators = Tile<TileType::Vec, float, AttentionMaxParts, KTile>;

__aicore__ inline void load_stats_at(__gm__ float* base, int part_count, int stride, int ub_bytes)
{
    if (part_count == 0) return;
    using TileRows = Tile<TileType::Vec, float, AttentionMaxParts, AttentionStatsWidth,
                          BLayout::RowMajor, DYNAMIC, AttentionStatsWidth>;
    using Shape = TileShape2D<float, DYNAMIC, AttentionStatsWidth>;
    using Stride = pto::Stride<1, 1, 1, DYNAMIC, 1>;
    TileRows dst(part_count);
    TASSIGN(dst, ub_bytes);
    GlobalTensor<float, Shape, Stride> src(base, Shape(part_count, AttentionStatsWidth),
                                           Stride(1, 1, 1, stride, 1));
    TLOAD(dst, src);
}

__aicore__ inline void load_panel64_numerators(__gm__ float* base, int parts, int stride, int ub_bytes)
{
    if (parts == 0) return;
    using Rows = Tile<TileType::Vec, float, AttentionMaxParts, KTile, BLayout::RowMajor, DYNAMIC, KTile>;
    using Shape = TileShape2D<float, DYNAMIC, KTile>;
    using Stride = pto::Stride<1, 1, 1, DYNAMIC, 1>;
    Rows target(parts);
    TASSIGN(target, ub_bytes);
    GlobalTensor<float, Shape, Stride> source(base, Shape(parts, KTile), Stride(1, 1, 1, stride, 1));
    TLOAD(target, source);
}

__tf__ __aicore__ inline void reduce_and_encode_panel64(
    PanelNumerators::TileDType __in__ numerators,
    Scalars::TileDType __in__ coefficients,
    Scalars::TileDType __in__ normalization,
    AngleRow::TileDType __in__ cosine,
    AngleRow::TileDType __in__ sine,
    PanelPayload::TileDType __out__ payload_arg,
    PanelCodes::TileDType __out__ codes_arg,
    uint16_t parts, uint16_t row, bool rotate)
{
    auto* source = (__ubuf__ float*)__cce_get_tile_ptr(numerators);
    auto* factors = (__ubuf__ float*)__cce_get_tile_ptr(coefficients);
    auto* norm = (__ubuf__ float*)__cce_get_tile_ptr(normalization);
    auto* c = (__ubuf__ float*)__cce_get_tile_ptr(cosine);
    auto* s = (__ubuf__ float*)__cce_get_tile_ptr(sine);
    auto* dst = (__ubuf__ uint8_t*)__cce_get_tile_ptr(payload_arg);
    auto* codes = (__ubuf__ uint16_t*)__cce_get_tile_ptr(codes_arg);
    __VEC_SCOPE__ {
        mem_bar(VST_VLD);
        const MaskReg all = pset_b32(PAT_ALL);
        const MaskReg lower = pset_b32(PAT_VL32);
        MaskReg upper;
        pnot(upper, lower, all);
        const MaskReg one = pset_b16(PAT_VL1);
        RegTensor<float> sum, inverse;
        vbr(sum, 0.0f);
        vlds(inverse, norm, 0, BRC_B32);
        for (uint16_t part = 0; part < parts; ++part) {
            RegTensor<float> coefficient, term;
            MaskReg live;
            vlds(coefficient, factors, part, BRC_B32);
            vcmps_gt(live, coefficient, 0.0f, all);
            vlds(term, source, part * KTile, NORM);
            vmul(term, term, coefficient, live, MODE_ZEROING);
            vadd(sum, sum, term, all, MODE_ZEROING);
        }
        vmul(sum, sum, inverse, all, MODE_ZEROING);
        RegTensor<bfloat16_t> bf;
        vcvt(bf, sum, all, ROUND_R, RS_DISABLE, PART_EVEN);
        vcvt(sum, bf, all, PART_EVEN);
        if (rotate) {
            RegTensor<float> ct, st;
            vlds(ct, c, 0, NORM);
            vlds(st, s, 0, NORM);
            inverse_rotary_register(sum, ct, st, lower);
            vcvt(bf, sum, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(sum, bf, all, PART_EVEN);
        }
        RegTensor<int32_t> zero, max_reciprocal, exponent;
        vbr(zero, 0);
        vbr(max_reciprocal, 254);
        RegTensor<float> magnitude, lo, hi, maximum;
        vabs(magnitude, sum, all);
        vcmax(lo, magnitude, lower);
        vcmax(hi, magnitude, upper);
        vdup(lo, lo, all, POS_LOWEST, MODE_ZEROING);
        vdup(hi, hi, all, POS_LOWEST, MODE_ZEROING);
        vsel(maximum, lo, hi, lower);
        vshrs(exponent, (RegTensor<int32_t>&)maximum, 23, all, MODE_ZEROING);
        vadds(exponent, exponent, -8, all, MODE_ZEROING);
        vmax(exponent, exponent, zero, all, MODE_ZEROING);
        RegTensor<int32_t> reciprocal;
        vsub(reciprocal, max_reciprocal, exponent, all);
        vshls(reciprocal, reciprocal, 23, all);
        MaskReg positive;
        vcmps_gt(positive, exponent, 0, all);
        vmul(sum, sum, (RegTensor<float>&)reciprocal, positive, MODE_ZEROING);
        vmaxs(sum, sum, -448.0f, all, MODE_ZEROING);
        vmins(sum, sum, 448.0f, all, MODE_ZEROING);
        vector_f8e4m3 fp8;
        vcvt(fp8, sum, all, ROUND_R, RS_ENABLE, PART_P0);
        vsts((vector_u8&)fp8, dst, row * KTile, PK4_B32, all);
        RegTensor<uint32_t> first, second;
        vdup(first, (RegTensor<uint32_t>&)exponent, all, POS_LOWEST, MODE_ZEROING);
        vdup(second, (RegTensor<uint32_t>&)exponent, all, POS_HIGHEST, MODE_ZEROING);
        vshls(second, second, 8u, all, MODE_ZEROING);
        vor(first, first, second, all);
        vsts((RegTensor<uint16_t>&)first, codes, row, ONEPT_B16, one);
    }
}
}  // namespace
#endif

__aicore__ inline void run_limited(mk1::StageArgs args, int sparse_parts)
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
    const int parts = AttentionWindowParts + sparse_parts;
    const int stat_stride = padded * AttentionStatsWidth;
    const int num_stride = padded * AttentionWidth;

    constexpr int StatStride = AttentionMaxParts * AttentionStatsWidth * sizeof(float);
    constexpr int StatUb = 0;
    constexpr int FactorStride = AttentionMaxParts * sizeof(float);
    constexpr int FactorUb = StatUb + M * StatStride;
    constexpr int DenomUb = FactorUb + M * FactorStride;
    constexpr int CosUb = DenomUb + M * FactorStride;
    constexpr int SinUb = CosUb + M * (KTile / 2) * sizeof(float);
    constexpr int PayloadUb = SinUb + M * (KTile / 2) * sizeof(float);
    constexpr int CodesUb = PayloadUb + M * KTile * sizeof(F) + 256;
    constexpr int NumBankBytes = AttentionMaxParts * KTile * sizeof(float);
    constexpr int NumUb0 = 49152;
    static_assert(CodesUb + 2 * M <= NumUb0);
    static_assert(NumUb0 + 2 * NumBankBytes <= 192 * 1024);

    // Shard across all 64 (head, 64-col panel) scale tiles so every AIV owns
    // one complete 32-byte MX_A_ZZ scale tile and all 16 rows with zero RMW collisions.
    const int total_panels = heads * Panels;
    const int workers = get_block_num(args);
    for (int item = get_block_idx(args); item < total_panels; item += workers) {
        const int head = item / Panels;
        const int panel = item % Panels;
        const int col = head * Cols + panel * KTile;
        const bool rotate = (panel == Panels - 1);

        if (active > 0) {
            for (int row = 0; row < active; ++row) {
                const int win = row * AttentionWindowParts * padded + head;
                const int cmp = row * extra * padded + head;
                const int row_stat_ub = StatUb + row * StatStride;
                load_stats_at(window_stats + win * AttentionStatsWidth, AttentionWindowParts, stat_stride, row_stat_ub);
                load_stats_at(compressed_stats + cmp * AttentionStatsWidth, sparse_parts, stat_stride,
                              row_stat_ub + AttentionWindowParts * AttentionStatsWidth * sizeof(float));
            }
            if (rotate) {
                AngleRows cos_tile(active), sin_tile(active);
                TASSIGN(cos_tile, CosUb);
                TASSIGN(sin_tile, SinUb);
                using AShape = TileShape2D<float, DYNAMIC, KTile / 2>;
                using AStride = BaseShape2D<float, DYNAMIC, KTile / 2>;
                GlobalTensor<float, AShape, AStride> cg(cos, AShape(active, KTile / 2), AStride(active, KTile / 2));
                GlobalTensor<float, AShape, AStride> sg(sin, AShape(active, KTile / 2), AStride(active, KTile / 2));
                TLOAD(cos_tile, cg);
                TLOAD(sin_tile, sg);
            }
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

            // Start row 0 numerators immediately so HBM fetch overlaps stats reduction & zero-pad.
            const int win0 = head;
            const int cmp0 = head;
            load_panel64_numerators(window + win0 * AttentionWidth + panel * KTile,
                                    AttentionWindowParts, num_stride, NumUb0);
            load_panel64_numerators(compressed + cmp0 * AttentionWidth + panel * KTile,
                                    sparse_parts, num_stride, NumUb0 + AttentionWindowParts * KTile * sizeof(float));
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }

        PanelPayload payload_tile;
        PanelPayloadBytes payload_bytes;
        PanelCodes codes_tile;
        TASSIGN(payload_tile, PayloadUb);
        TASSIGN(payload_bytes, PayloadUb);
        TASSIGN(codes_tile, CodesUb);
        TEXPANDS(payload_bytes, static_cast<uint8_t>(0));
        TEXPANDS(codes_tile, static_cast<uint8_t>(ScaleOne));

        if (active > 0) {
            const float head_sink = sink[head];
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
            for (int row = 0; row < active; ++row) {
                StatTile stat_row;
                Scalars factor_row, denom_row;
                TASSIGN(stat_row, StatUb + row * StatStride);
                TASSIGN(factor_row, FactorUb + row * FactorStride);
                TASSIGN(denom_row, DenomUb + row * FactorStride);
                merge_factors(stat_row.data(), factor_row.data(), denom_row.data(), parts, head_sink);
            }

            for (int row = 0; row < active; ++row) {
                const int bank = row & 1;
                const auto ev = static_cast<event_t>(EVENT_ID0 + bank);
                if (row + 1 < active) {
                    const int next_row = row + 1;
                    const int next_bank = bank ^ 1;
                    const auto next_ev = static_cast<event_t>(EVENT_ID0 + next_bank);
                    if (row >= 1) wait_flag(PIPE_V, PIPE_MTE2, next_ev);
                    const int nwin = next_row * AttentionWindowParts * padded + head;
                    const int ncmp = next_row * extra * padded + head;
                    const int dst_ub = NumUb0 + next_bank * NumBankBytes;
                    load_panel64_numerators(window + nwin * AttentionWidth + panel * KTile,
                                            AttentionWindowParts, num_stride, dst_ub);
                    load_panel64_numerators(compressed + ncmp * AttentionWidth + panel * KTile,
                                            sparse_parts, num_stride,
                                            dst_ub + AttentionWindowParts * KTile * sizeof(float));
                    set_flag(PIPE_MTE2, PIPE_V, next_ev);
                }
                wait_flag(PIPE_MTE2, PIPE_V, ev);
                PanelNumerators num_tile;
                Scalars factor_row, denom_row;
                AngleRow cos_row, sin_row;
                TASSIGN(num_tile, NumUb0 + bank * NumBankBytes);
                TASSIGN(factor_row, FactorUb + row * FactorStride);
                TASSIGN(denom_row, DenomUb + row * FactorStride);
                TASSIGN(cos_row, CosUb + row * (KTile / 2) * sizeof(float));
                TASSIGN(sin_row, SinUb + row * (KTile / 2) * sizeof(float));
                reduce_and_encode_panel64(num_tile.data(), factor_row.data(), denom_row.data(),
                                          cos_row.data(), sin_row.data(), payload_tile.data(),
                                          codes_tile.data(), parts, static_cast<uint16_t>(row), rotate);
                if (row + 2 < active) set_flag(PIPE_V, PIPE_MTE2, ev);
            }
        }

        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        auto* out_payload = payload + (col / group_k) * M * group_k + (col % group_k);
        using OutShape = TileShape2D<F, M, KTile>;
        using OutStride = pto::Stride<1, 1, 1, DYNAMIC, 1>;
        GlobalTensor<F, OutShape, OutStride> payload_gm(out_payload, OutShape(M, KTile),
                                                        OutStride(1, 1, 1, group_k, 1));
        TSTORE(payload_gm, payload_tile);
        GlobalRow<uint8_t, 2 * M> codes_gm(codes + (col / Group) * M);
        TSTORE(codes_gm, codes_tile);

        if (item + workers < total_panels) {
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        }
    }
    pipe_barrier(PIPE_MTE3);
#endif
}

__aicore__ inline void run(mk1::StageArgs args)
{
#ifdef __DAV_VEC__
    run_limited(args, args[13]);
#endif
}

}
