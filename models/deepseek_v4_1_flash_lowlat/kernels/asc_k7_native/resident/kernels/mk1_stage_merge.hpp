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

__aicore__ inline void encode_panel64(RegTensor<float>& sum, __ubuf__ float* c, __ubuf__ float* s,
                                     __ubuf__ uint8_t* dst, RegTensor<uint32_t>& code, bool rotate)
{
    const MaskReg all = pset_b32(PAT_ALL);
    const MaskReg lower = pset_b32(PAT_VL32);
    MaskReg upper;
    pnot(upper, lower, all);
    RegTensor<bfloat16_t> bf;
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
    vsts((vector_u8&)fp8, dst, 0, PK4_B32, all);
    RegTensor<uint32_t> second;
    vdup(code, (RegTensor<uint32_t>&)exponent, all, POS_LOWEST, MODE_ZEROING);
    vdup(second, (RegTensor<uint32_t>&)exponent, all, POS_HIGHEST, MODE_ZEROING);
    vshls(second, second, 8u, all, MODE_ZEROING);
    vor(code, code, second, all);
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
        RegTensor<uint32_t> code;
        encode_panel64(sum, c, s, dst + row * KTile, code, rotate);
        vsts((RegTensor<uint16_t>&)code, codes, row, ONEPT_B16, pset_b16(PAT_VL1));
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

#if defined(__DAV_VEC__)
namespace {
constexpr int UbAlign = 32;
constexpr int ScaleRowBytes = UbAlign;
constexpr int FactorPitch = UbAlign / sizeof(float);
constexpr int ScalePairs = Cols / (2 * Group);
static_assert(ScalePairs == Panels && ScaleRowBytes == 2 * ScalePairs * sizeof(uint16_t));
static_assert(KTile % UbAlign == 0 && (KTile / 2 * sizeof(float)) % UbAlign == 0);
static_assert(Cols % UbAlign == 0 && (M * sizeof(uint16_t)) % UbAlign == 0);
using WideRow = Tile<TileType::Vec, bfloat16_t, 1, Cols>;
using WidePayload = Tile<TileType::Vec, F, 1, Cols>;
using ScaleRow = Tile<TileType::Vec, uint8_t, 1, ScaleRowBytes>;
using ScaleRows = Tile<TileType::Vec, uint16_t, M, ScaleRowBytes / 2, BLayout::RowMajor, DYNAMIC, ScaleRowBytes / 2>;
using HeadScaleTiles = Tile<TileType::Vec, uint8_t, 1, Cols / Group * M>;
using RowFactors = Tile<TileType::Vec, float, 1, AttentionMaxParts * FactorPitch>;

template <int Offset, typename TileType>
__aicore__ inline void bind_row_tile(TileType& tile)
{
    static_assert(Offset % UbAlign == 0);
    TASSIGN(tile, Offset);
    if ((reinterpret_cast<uintptr_t>(tile.data()) & (UbAlign - 1)) != 0) trap();
}

__tf__ __aicore__ inline void encode_head(
    WideRow::TileDType __in__ value, AngleRow::TileDType __in__ cosine, AngleRow::TileDType __in__ sine,
    WidePayload::TileDType __out__ output, ScaleRow::TileDType __out__ scales)
{
    auto* source = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(value);
    auto* cos = (__ubuf__ float*)__cce_get_tile_ptr(cosine);
    auto* sin = (__ubuf__ float*)__cce_get_tile_ptr(sine);
    auto* payload = (__ubuf__ uint8_t*)__cce_get_tile_ptr(output);
    auto* code = (__ubuf__ uint16_t*)__cce_get_tile_ptr(scales);
    __VEC_SCOPE__ {
        const MaskReg all = pset_b32(PAT_ALL);
        const MaskReg scale_lanes = pset_b16(PAT_VL16);
        RegTensor<uint16_t> packed, index;
        vbr(packed, static_cast<uint16_t>(0));
        vci((vector_s16&)index, 0, INC_ORDER);
        for (uint16_t panel = 0; panel < Panels; ++panel) {
            RegTensor<bfloat16_t> bf;
            RegTensor<float> fp32;
            vlds(bf, source, panel * KTile, UNPK_B16);
            vcvt(fp32, bf, all, PART_EVEN);
            RegTensor<uint32_t> pair;
            encode_panel64(fp32, cos, sin, payload + panel * KTile, pair, panel == Panels - 1);
            RegTensor<uint16_t> repeated;
            vdup(repeated, (RegTensor<uint16_t>&)pair, scale_lanes, POS_LOWEST, MODE_ZEROING);
            MaskReg lane;
            vcmps_eq(lane, index, panel, scale_lanes);
            vsel(packed, repeated, packed, lane);
        }
        vsts(packed, code, 0, NORM_B16, scale_lanes);
    }
}

__tf__ __aicore__ inline void pack_head_scales(
    ScaleRows::TileDType __in__ rows, HeadScaleTiles::TileDType __out__ tiles, uint16_t active)
{
    auto* input = (__ubuf__ uint16_t*)__cce_get_tile_ptr(rows);
    auto* output = (__ubuf__ uint16_t*)__cce_get_tile_ptr(tiles);
    __VEC_SCOPE__ {
        const MaskReg lanes = pset_b16(PAT_VL16);
        uint32_t count = active;
        const MaskReg valid = plt_b16(count, POST_UPDATE);
        RegTensor<uint16_t> row, index, pad;
        vci((vector_s16&)row, 0, INC_ORDER);
        vshls(row, row, static_cast<uint16_t>(4), lanes, MODE_ZEROING);
        vbr(pad, static_cast<uint16_t>(ScaleOne * 257));
        for (uint16_t panel = 0; panel < Panels; ++panel) {
            RegTensor<uint16_t> pair;
            vadds(index, row, panel, lanes, MODE_ZEROING);
            vgather2(pair, input, index, valid);
            vsel(pair, pair, pad, valid);
            vsts(pair, output, panel * M, NORM_B16, lanes);
        }
    }
}

__aicore__ inline __gm__ F* head_payload(__gm__ F* data, int head, int row, int group_k)
{
    const int col = head * Cols;
    return data + col / group_k * M * group_k + col % group_k + row * group_k;
}

template <bool Stream = false, bool PingPong = false, bool FixedReplay = false>
__aicore__ inline void run_one_row_head(mk1::StageArgs args, int sparse_count, int row, int head,
                                        __gm__ uint8_t* scale_row, bool fold_ends)
{
    const int sparse_parts = FixedReplay ? 16 : sparse_count;
    const bool fold_window_ends = FixedReplay || fold_ends;
    // The Folded Window and sparse producers pack eight head rows per part.
    const int padded = args[12];
    const int extra = FixedReplay ? 16 : args[13];
    const int group_k = FixedReplay ? 4096 : args[14];
    const int win = row * AttentionWindowParts * padded + head;
    const int cmp = row * extra * padded + head;
    constexpr int FactorUb = AttentionMaxParts * AttentionStatsWidth * sizeof(float);
    constexpr int DenomUb = FactorUb + AttentionMaxParts * UbAlign;
    constexpr int CosUb = DenomUb + AttentionMaxParts * sizeof(float);
    constexpr int SinUb = CosUb + (KTile / 2) * sizeof(float);
    constexpr int BfUb = SinUb + (KTile / 2) * sizeof(float);
    constexpr int PayloadUb = BfUb + Cols * sizeof(bfloat16_t);
    constexpr int ScaleUb = PayloadUb + Cols;
    constexpr int NumeratorsUb = ScaleUb + ScaleRowBytes;
    constexpr int SparseChunk = 4;
    constexpr int WindowBytes = AttentionWindowParts * Cols * sizeof(float);
    constexpr int BankBytes = SparseChunk * Cols * sizeof(float);
    constexpr int SparseBase = NumeratorsUb + WindowBytes;
    constexpr int AccumulatorUb = PingPong ? SparseBase + 2 * BankBytes :
                                             NumeratorsUb + AttentionMaxParts * Cols * sizeof(float);
    static_assert(AccumulatorUb + Cols * sizeof(float) <= 192 * 1024);

    StatTile stats;
    RowFactors factors;
    Scalars denom;
    AngleRow cos, sin;
    WideRow bf;
    WidePayload payload;
    ScaleRow scales;
    using Numerators = Tile<TileType::Vec, float, 1, Cols>;
    Numerators num;
    bind_row_tile<0>(stats);
    bind_row_tile<FactorUb>(factors);
    bind_row_tile<DenomUb>(denom);
    bind_row_tile<CosUb>(cos);
    bind_row_tile<SinUb>(sin);
    bind_row_tile<BfUb>(bf);
    bind_row_tile<PayloadUb>(payload);
    bind_row_tile<ScaleUb>(scales);
    bind_row_tile<NumeratorsUb>(num);

    load_attention_stats(mk1::data<float>(args, 1) + win * AttentionStatsWidth, AttentionWindowParts,
                         padded * AttentionStatsWidth, 0);
    load_attention_stats(mk1::data<float>(args, 3) + cmp * AttentionStatsWidth, sparse_parts,
                         padded * AttentionStatsWidth, AttentionWindowParts);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    auto* window = mk1::data<float>(args, 0);
    if (fold_window_ends) {
        const int folded_row = (FixedReplay ? 8 : args[10]) * AttentionWindowParts * padded + row * 2 * padded + head;
        load_numerators<Cols>(window + folded_row * Cols, 1, padded * Cols, NumeratorsUb);
        load_numerators<Cols>(window + (win + padded) * Cols, AttentionWindowParts - 2, padded * Cols,
                             NumeratorsUb + Cols * sizeof(float));
        load_numerators<Cols>(window + (folded_row + padded) * Cols, 1, padded * Cols,
                             NumeratorsUb + (AttentionWindowParts - 1) * Cols * sizeof(float));
    } else {
        load_numerators<Cols>(window + win * Cols, AttentionWindowParts, padded * Cols, NumeratorsUb);
    }
    GlobalRow<float, KTile / 2> cos_gm(mk1::data<float>(args, 5) + row * (KTile / 2));
    GlobalRow<float, KTile / 2> sin_gm(mk1::data<float>(args, 6) + row * (KTile / 2));
    auto* sparse = mk1::data<float>(args, 2) + cmp * Cols;
    auto stage_sparse = [&](int first) __aicore__ {
        const int bank = (first / SparseChunk) % 2;
        const int remaining = sparse_parts - first;
        const int count = FixedReplay || remaining >= SparseChunk ? SparseChunk : remaining;
        load_numerators<Cols>(sparse + first * padded * Cols, count, padded * Cols,
                             SparseBase + bank * BankBytes);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(EVENT_ID4 + bank));
    };
    if constexpr (PingPong) {
        static_assert(Stream);
        TLOAD(cos, cos_gm);
        TLOAD(sin, sin_gm);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
        if (sparse_parts) stage_sparse(0);
        if (sparse_parts > SparseChunk) stage_sparse(SparseChunk);
    } else {
        if constexpr (Stream) set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
        load_numerators<Cols>(sparse, sparse_parts, padded * Cols, SparseBase);
        TLOAD(cos, cos_gm);
        TLOAD(sin, sin_gm);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    const int parts = AttentionWindowParts + sparse_parts;
    merge_factors<FactorPitch>(stats.data(), factors.data(), denom.data(), parts, mk1::data<float>(args, 4)[head]);
    PtoSetWaitFlag<PIPE_V, PIPE_S>();
    if constexpr (PingPong) {
        Numerators carry;
        bind_row_tile<AccumulatorUb>(carry);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
        if (!sparse_parts) {
            reduce_numerators<Cols, FactorPitch>(num.data(), factors.data(), bf.data(), AttentionWindowParts, denom.data());
        } else {
            stream_numerator_sum<Cols, FactorPitch, false>(num.data(), factors.data(), carry.data(),
                                                           bf.data(), AttentionWindowParts, denom.data());
            #pragma clang loop unroll(disable)
            for (int first = 0; first < sparse_parts; first += SparseChunk) {
                const int bank = (first / SparseChunk) % 2;
                auto event = static_cast<event_t>(EVENT_ID4 + bank);
                wait_flag(PIPE_MTE2, PIPE_V, event);
                Numerators chunk;
                TASSIGN(chunk, SparseBase + bank * BankBytes);
                const int remaining = sparse_parts - first;
                const int offset = AttentionWindowParts + first;
                if (remaining <= SparseChunk) {
                    stream_numerator_sum<Cols, FactorPitch, true>(chunk.data(), factors.data(), carry.data(),
                                                                  bf.data(), remaining, denom.data(), offset);
                } else {
                    stream_numerator_sum<Cols, FactorPitch, false, true>(chunk.data(), factors.data(), carry.data(),
                                                                         bf.data(), SparseChunk, denom.data(), offset);
                    if (remaining > 2 * SparseChunk) {
                        set_flag(PIPE_V, PIPE_MTE2, event);
                        wait_flag(PIPE_V, PIPE_MTE2, event);
                        stage_sparse(first + 2 * SparseChunk);
                    }
                }
            }
        }
    } else if constexpr (Stream) {
        Numerators carry, sparse_num;
        bind_row_tile<AccumulatorUb>(carry);
        bind_row_tile<SparseBase>(sparse_num);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
        stream_numerator_sum<Cols, FactorPitch, false>(num.data(), factors.data(), carry.data(),
                                                       bf.data(), AttentionWindowParts, denom.data());
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        stream_numerator_sum<Cols, FactorPitch, true>(sparse_num.data(), factors.data(), carry.data(),
                                                      bf.data(), sparse_parts, denom.data());
    } else {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        reduce_numerators<Cols, FactorPitch>(num.data(), factors.data(), bf.data(), parts, denom.data());
    }
    PtoSetWaitFlag<PIPE_V, PIPE_S>();
    encode_head(bf.data(), cos.data(), sin.data(), payload.data(), scales.data());
    PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
    GlobalRow<F, Cols> output(head_payload(mk1::data<F>(args, 8), head, row, group_k));
    GlobalRow<uint8_t, ScaleRowBytes> scratch(scale_row);
    TSTORE(output, payload);
    TSTORE(scratch, scales);
}

__aicore__ inline void finish_head(mk1::StageArgs args, int active, int head, int heads, __gm__ uint8_t* scratch)
{
    constexpr int RowPairs = ScaleRowBytes / sizeof(uint16_t);
    constexpr int TilesUb = M * ScaleRowBytes;
    constexpr int ZeroUb = TilesUb + Cols / Group * M;
    ScaleRows scale_rows(active);
    bind_row_tile<0>(scale_rows);
    if (active) {
        using Shape = TileShape2D<uint16_t, DYNAMIC, RowPairs>;
        using Stride = pto::Stride<1, 1, 1, DYNAMIC, 1>;
        auto* base = reinterpret_cast<__gm__ uint16_t*>(scratch + head * ScaleRowBytes);
        GlobalTensor<uint16_t, Shape, Stride> rows(base, Shape(active, RowPairs),
                                                  Stride(1, 1, 1, heads * RowPairs, 1));
        TLOAD(scale_rows, rows);
        PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
    }
    HeadScaleTiles tiles;
    bind_row_tile<TilesUb>(tiles);
    pack_head_scales(scale_rows.data(), tiles.data(), active);

    const int inactive = M - active;
    using ZeroBytes = Tile<TileType::Vec, uint8_t, M, Cols, BLayout::RowMajor, DYNAMIC, Cols>;
    using ZeroPayload = Tile<TileType::Vec, F, M, Cols, BLayout::RowMajor, DYNAMIC, Cols>;
    ZeroBytes zero(inactive);
    ZeroPayload payload(inactive);
    bind_row_tile<ZeroUb>(zero);
    bind_row_tile<ZeroUb>(payload);
    TEXPANDS(zero, static_cast<uint8_t>(0));
    PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
    GlobalRow<uint8_t, Cols / Group * M> codes(mk1::data<uint8_t>(args, 9) + head * Cols / Group * M);
    TSTORE(codes, tiles);
    using Shape = TileShape2D<F, DYNAMIC, Cols>;
    using Stride = pto::Stride<1, 1, 1, DYNAMIC, 1>;
    const int group_k = args[14];
    auto* base = head_payload(mk1::data<F>(args, 8), head, active, group_k);
    GlobalTensor<F, Shape, Stride> padding(base, Shape(inactive, Cols), Stride(1, 1, 1, group_k, 1));
    TSTORE(padding, payload);
}
// The original statistic input at UB zero is no longer live by this point.
// Payload and scale writes of a real row use the separate merge output tiles.
template <bool FixedReplay = false>
__aicore__ inline void pad_direct_head(mk1::StageArgs args, int head, int row, bool zero_live,
                                     __gm__ uint8_t *head_scales)
{
    WidePayload payload;
    Tile<TileType::Vec, uint8_t, 1, Cols> zero;
    ScaleRow neutral;
    bind_row_tile<0>(payload);
    bind_row_tile<0>(zero);
    bind_row_tile<Cols>(neutral);
    TEXPANDS(zero, uint8_t{0});
    TEXPANDS(neutral, uint8_t{ScaleOne});
    PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
    auto* gm_payload = mk1::data<F>(args, 8);
    if (zero_live) {
        GlobalRow<F, Cols> live(head_payload(gm_payload, head, row, args[14]));
        GlobalRow<uint8_t, ScaleRowBytes> live_scale(head_scales + row * ScaleRowBytes);
        TSTORE(live, payload);
        TSTORE(live_scale, neutral);
    }
    const int pad_row = row + (FixedReplay ? 8 : args[10]);
    GlobalRow<F, Cols> pad(head_payload(gm_payload, head, pad_row, FixedReplay ? 4096 : args[14]));
    GlobalRow<uint8_t, ScaleRowBytes> pad_scale(head_scales + pad_row * ScaleRowBytes);
    TSTORE(pad, payload);
    TSTORE(pad_scale, neutral);
}
}  // namespace

// The 16K replay always dispatches eight live rows, eight heads, and 16
// sparse parts. The host builds the packet with these dimensions.
template <bool PaddingPrepared = false>
__aicore__ __attribute__((noinline)) void run_replay_row_head(
    mk1::StageArgs args, __gm__ uint8_t* scratch)
{
    const int worker = get_block_idx(args);
    const int row = worker / 8;
    const int head = worker % 8;
    auto* head_scales = scratch + head * M * ScaleRowBytes;
    run_one_row_head<true, !PaddingPrepared, true>(args, 16, row, head,
                                       head_scales + row * ScaleRowBytes, true);
    if constexpr (!PaddingPrepared) pad_direct_head(args, head, row, false, head_scales);
}

__aicore__ inline void prepare_replay_padding(mk1::StageArgs args, __gm__ uint8_t* scratch)
{
    const int worker = get_block_idx(args);
    const int head = worker % 8;
    pad_direct_head<true>(args, head, worker / 8, false, scratch + head * M * ScaleRowBytes);
}

template <bool DirectScaleRows = false, bool PingPong = false>
__aicore__ __attribute__((noinline)) void run_row_heads(mk1::StageArgs args, int sparse_parts,
                                                       __gm__ uint8_t* scratch, bool fold_window_ends = false)
{
    const int rows = args[10], heads = args[11];
    auto* counts = mk1::data<int32_t>(args, 7);
    const int count = counts[0];
    const int active = count < 0 ? 0 : (count < rows ? count : rows);
    const int worker = get_block_idx(args);
    if (get_block_num(args) != 2 * mk1::Clusters || worker < 0 || worker >= 2 * mk1::Clusters ||
        heads != mk1_abi::Heads || rows < 1 || rows > mk1_abi::Rows || sparse_parts < 0 || sparse_parts > args[13] ||
        args[14] < Cols || args[14] % Cols != 0 || (reinterpret_cast<uintptr_t>(scratch) & (UbAlign - 1)) != 0) {
        trap();
    }
    if constexpr (DirectScaleRows) {
        if (rows * 2 != M) trap();
        const int row = worker / heads;
        const int head = worker % heads;
        auto* head_scales = scratch + head * M * ScaleRowBytes;
        if (row < active)
            run_one_row_head<true, PingPong>(args, sparse_parts, row, head,
                                             head_scales + row * ScaleRowBytes, fold_window_ends);
        pad_direct_head(args, head, row, row >= active, head_scales);
    } else {
        if (worker < active * heads) {
            run_one_row_head(args, sparse_parts, worker / heads, worker % heads,
                             scratch + worker * ScaleRowBytes, fold_window_ends);
            PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
            dsb(DSB_DDR);
        }
        // All AIVs rendezvous before head leaders read the row-scale scratch.
        pto::SYNCALL<pto::SyncCoreType::AIVOnly>();
        if (worker < heads) finish_head(args, active, worker, heads, scratch);
    }
}
#endif

}
