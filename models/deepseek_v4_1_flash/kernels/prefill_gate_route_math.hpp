// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once

#include <cstdint>
#include <pto/pto-inst.hpp>

#if defined(__DAV_VEC__)
namespace deepseek_v41_prefill_gate_math {
using namespace pto;

constexpr int Experts = FUSED_GATE_REPLAY_EXPERTS;
constexpr int Routes = FUSED_GATE_TOPK;
constexpr int RoutePitch = 8;
constexpr int Lanes = 64;
constexpr float RouteScale = 1.5f;

template <typename T, int R, int C, PadValue Pad = PadValue::Null>
using Vec = Tile<TileType::Vec, T, R, C, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, Pad>;

template <int Rows, bool TokenMajor, int Slices = 8>
using PartialTile = Vec<float, TokenMajor ? Rows : Slices,
                        TokenMajor ? Slices * Experts : Rows * Experts>;
template <int Rows> using ScoreTile = Vec<float, Rows, Experts>;
template <int Rows> using PairTile = Vec<float, Rows, 2 * Experts>;
template <int Rows> using IndexTile = Vec<int32_t, Rows, RoutePitch>;
template <int Rows> using WeightTile = Vec<float, Rows, RoutePitch>;
template <int Rows, bool HoistBroadcast>
using ScoreBiasTile = ScoreTile<HoistBroadcast ? 1 : Rows>;

// Keep the score operation sequence identical for broadcast and token bias.
// The two-slice mode reuses exp(-abs(logit)) where the floor correction is active.
#define GATE_SQRT_SOFTPLUS(result, sum)                 \
    RegTensor<float> relu, floor, mix;                  \
    vmax(relu, sum, zero, all, MODE_ZEROING);           \
    vabs(result, sum, all, MODE_ZEROING);               \
    vmuls(result, result, -1.0f, all, MODE_ZEROING);    \
    vexp(result, result, all, MODE_ZEROING);            \
    if constexpr (Slices == 2) {                        \
        floor = result;                                 \
    }                                                   \
    vadds(result, result, 1.0f, all, MODE_ZEROING);     \
    vln(result, result, all, MODE_ZEROING);             \
    vadd(result, relu, result, all, MODE_ZEROING);      \
    vmuls(mix, sum, -1.0f, all, MODE_ZEROING);          \
    vadds(mix, mix, -10.0f, all, MODE_ZEROING);         \
    vmax(mix, mix, zero, all, MODE_ZEROING);            \
    vmin(mix, mix, one, all, MODE_ZEROING);             \
    if constexpr (Slices != 2) {                        \
        vmin(floor, sum, zero, all, MODE_ZEROING);      \
        vexp(floor, floor, all, MODE_ZEROING);          \
    }                                                   \
    vmul(floor, mix, floor, all, MODE_ZEROING);         \
    vmax(result, result, floor, all, MODE_ZEROING);     \
    vsqrt(result, result, all, MODE_ZEROING)

template <int Rows, bool TokenMajor, int Slices = 8, bool HoistBroadcast = false>
__tf__ __aicore__ inline void Score(
    typename PartialTile<Rows, TokenMajor, Slices>::TileDType __in__ raw_tile,
    typename ScoreBiasTile<Rows, HoistBroadcast>::TileDType __in__ bias_tile,
    typename ScoreTile<Rows>::TileDType __out__ unbiased_tile,
    typename ScoreTile<Rows>::TileDType __out__ biased_tile)
{
    auto raw = (__ubuf__ float*)__cce_get_tile_ptr(raw_tile);
    auto bias = (__ubuf__ float*)__cce_get_tile_ptr(bias_tile);
    auto unbiased = (__ubuf__ float*)__cce_get_tile_ptr(unbiased_tile);
    auto biased = (__ubuf__ float*)__cce_get_tile_ptr(biased_tile);
    constexpr uint16_t RowGroups = TokenMajor ? Rows : 1;
    constexpr uint16_t Segments = Rows * Experts / Lanes / RowGroups;
    constexpr uint16_t SliceStride = TokenMajor ? Experts : Rows * Experts;
    __VEC_SCOPE__ {
        MaskReg all = pset_b32(PAT_ALL);
        RegTensor<float> zero, one;
        vdup(zero, 0.0f, all, MODE_ZEROING);
        vdup(one, 1.0f, all, MODE_ZEROING);
        if constexpr (HoistBroadcast) {
            static_assert(!TokenMajor && Slices == 2 && Experts == 6 * Lanes);
            RegTensor<float> bias0, bias1, bias2, bias3, bias4, bias5;
            vlds(bias0, bias, 0, NORM);
            vlds(bias1, bias, Lanes, NORM);
            vlds(bias2, bias, 2 * Lanes, NORM);
            vlds(bias3, bias, 3 * Lanes, NORM);
            vlds(bias4, bias, 4 * Lanes, NORM);
            vlds(bias5, bias, 5 * Lanes, NORM);
            for (uint16_t row = 0; row < Rows; ++row) {
#pragma unroll
                for (uint16_t segment = 0; segment < Experts / Lanes; ++segment) {
                    const uint16_t offset = row * Experts + segment * Lanes;
                    RegTensor<float> sum, part, bias_values, tail;
                    if (segment == 0) {
                        bias_values = bias0;
                    } else if (segment == 1) {
                        bias_values = bias1;
                    } else if (segment == 2) {
                        bias_values = bias2;
                    } else if (segment == 3) {
                        bias_values = bias3;
                    } else if (segment == 4) {
                        bias_values = bias4;
                    } else {
                        bias_values = bias5;
                    }
                    vlds(sum, raw, offset, NORM);
                    vlds(part, raw, offset + SliceStride, NORM);
                    vadd(sum, sum, part, all, MODE_ZEROING);
                    GATE_SQRT_SOFTPLUS(tail, sum);
                    vsts(tail, unbiased, offset, NORM_B32, all);
                    vadd(tail, tail, bias_values, all, MODE_ZEROING);
                    vsts(tail, biased, offset, NORM_B32, all);
                }
            }
        } else {
            for (uint16_t row = 0; row < RowGroups; ++row) {
                for (uint16_t segment = 0; segment < Segments; ++segment) {
                    const uint16_t offset = (row * Segments + segment) * Lanes;
                    const uint16_t raw_offset = TokenMajor ? row * Slices * Experts + segment * Lanes : offset;
                    RegTensor<float> sum, part, bias_values, tail;
                    vlds(sum, raw, raw_offset, NORM);
#pragma unroll
                    for (uint16_t slice = 1; slice < static_cast<uint16_t>(Slices); ++slice) {
                        vlds(part, raw, raw_offset + slice * SliceStride, NORM);
                        vadd(sum, sum, part, all, MODE_ZEROING);
                    }
                    vlds(bias_values, bias, offset, NORM);
                    GATE_SQRT_SOFTPLUS(tail, sum);
                    vsts(tail, unbiased, offset, NORM_B32, all);
                    vadd(tail, tail, bias_values, all, MODE_ZEROING);
                    vsts(tail, biased, offset, NORM_B32, all);
                }
            }
        }
    }
}

#undef GATE_SQRT_SOFTPLUS

template <int Rows, bool PrefetchRunHead = false>
__tf__ __aicore__ inline void Select(
    typename PairTile<Rows>::TileDType __in__ runs_tile, typename ScoreTile<Rows>::TileDType __in__ unbiased_tile,
    typename IndexTile<Rows>::TileDType __out__ indices_tile, typename WeightTile<Rows>::TileDType __out__ weights_tile, int valid_rows)
{
    auto runs = (__ubuf__ float*)__cce_get_tile_ptr(runs_tile);
    auto pair_ids = (__ubuf__ uint32_t*)__cce_get_tile_ptr(runs_tile);
    auto unbiased = (__ubuf__ float*)__cce_get_tile_ptr(unbiased_tile);
    auto indices = (__ubuf__ uint32_t*)__cce_get_tile_ptr(indices_tile);
    auto weights = (__ubuf__ float*)__cce_get_tile_ptr(weights_tile);
    __VEC_SCOPE__ {
        MaskReg all = pset_b32(PAT_ALL), live;
        uint32_t valid_lanes = valid_rows * RoutePitch;
        MaskReg active;
        if constexpr (PrefetchRunHead && Rows * RoutePitch == Lanes) {
            active = all;
        } else {
            active = CreatePredicate<uint32_t>(valid_lanes);
        }
        RegTensor<uint32_t> lane, token, run, seven, selected, rank_values;
        RegTensor<float> zero;
        vci((vector_s32&)lane, 0, INC_ORDER);
        vshrs(token, lane, 3, all, MODE_ZEROING);
        vdup(seven, static_cast<uint32_t>(7), all, MODE_ZEROING);
        vand(run, lane, seven, all, MODE_ZEROING);
        constexpr bool SingleHead = Experts == 96;
        constexpr int RunsPerHalf = SingleHead ? Experts / 32 : Experts / Lanes;
        if constexpr (Experts == 32) {
            RegTensor<uint32_t> row_base, pair_offset;
            vmuls(row_base, token, static_cast<uint32_t>(2 * Experts), active, MODE_ZEROING);
            vmuls(pair_offset, run, static_cast<uint32_t>(2), active, MODE_ZEROING);
            vadd(pair_offset, pair_offset, row_base, active, MODE_ZEROING);
            vadds(pair_offset, pair_offset, static_cast<uint32_t>(1), active, MODE_ZEROING);
            vgather2(selected, pair_ids, pair_offset, active);
        } else {
            RegTensor<uint32_t> first, second;
            RegTensor<float> score0, score1;
            vdup(rank_values, static_cast<uint32_t>(RunsPerHalf), all, MODE_ZEROING);
            vcmp_lt(live, run, rank_values, active);
            vmuls(first, token, static_cast<uint32_t>(2 * Experts), live, MODE_ZEROING);
            vmuls(second, run, static_cast<uint32_t>(64), live, MODE_ZEROING);
            vadd(first, first, second, live, MODE_ZEROING);
            if constexpr (!SingleHead) {
                vadds(second, first, static_cast<uint32_t>(Experts), live, MODE_ZEROING);
            }
            vgather2(score0, runs, first, live);
            if constexpr (!SingleHead) {
                vgather2(score1, runs, second, live);
            }
            RegTensor<float> queued0, queued1;
            if constexpr (PrefetchRunHead) {
                RegTensor<uint32_t> next_first, next_second;
                vadds(next_first, first, static_cast<uint32_t>(2), live, MODE_ZEROING);
                if constexpr (!SingleHead) {
                    vadds(next_second, second, static_cast<uint32_t>(2), live, MODE_ZEROING);
                }
                vgather2(queued0, runs, next_first, live);
                if constexpr (!SingleHead) {
                    vgather2(queued1, runs, next_second, live);
                }
            }
            vdup(selected, static_cast<uint32_t>(0), all, MODE_ZEROING);

            // Merge the sort32 runs. Lower physical offsets win a tie.
#pragma unroll
            for (uint16_t rank = 0; rank < static_cast<uint16_t>(Routes); ++rank) {
                MaskReg high, tied, slot;
                RegTensor<float> candidate, maximum;
                RegTensor<uint32_t> head, choice, pair_index, expert;
                if constexpr (SingleHead) {
                    candidate = score0;
                    head = first;
                } else {
                    vcmp_gt(high, score1, score0, live);
                    vsel(candidate, score1, score0, high);
                    vsel(head, second, first, high);
                }
                vcgmax(maximum, candidate, live, MODE_ZEROING);
                vselr((vector_u32&)maximum, (vector_u32&)maximum, (vector_u32&)token);
                vcmp_eq(tied, candidate, maximum, live);
                vcgmin(choice, head, tied, MODE_ZEROING);
                vselr((vector_u32&)choice, (vector_u32&)choice, (vector_u32&)token);
                vdup(rank_values, static_cast<uint32_t>(rank), all, MODE_ZEROING);
                vcmp_eq(slot, run, rank_values, active);
                vadds(pair_index, choice, static_cast<uint32_t>(1), slot, MODE_ZEROING);
                vgather2(expert, pair_ids, pair_index, slot);
                vsel(selected, expert, selected, slot);

                if (rank + 1 < Routes) {
                    MaskReg winning, low, advance0, advance1;
                    RegTensor<uint32_t> next;
                    vcmp_eq(winning, head, choice, live);
                    vadds(next, choice, static_cast<uint32_t>(2), winning, MODE_ZEROING);
                    if constexpr (SingleHead) {
                        vsel(first, next, first, winning);
                        if constexpr (PrefetchRunHead) {
                            vsel(score0, queued0, score0, winning);
                            if (rank + 2 < Routes) {
                                RegTensor<uint32_t> future;
                                RegTensor<float> future_score;
                                vadds(future, choice, static_cast<uint32_t>(4), winning, MODE_ZEROING);
                                vgather2(future_score, runs, future, winning);
                                vsel(queued0, future_score, queued0, winning);
                            }
                        } else {
                            RegTensor<float> next_score;
                            vgather2(next_score, runs, next, winning);
                            vsel(score0, next_score, score0, winning);
                        }
                    } else if constexpr (PrefetchRunHead) {
                        pnot(low, high, live);
                        pand(advance0, winning, low, live);
                        pand(advance1, winning, high, live);
                        vsel(first, next, first, advance0);
                        vsel(second, next, second, advance1);
                        vsel(score0, queued0, score0, advance0);
                        vsel(score1, queued1, score1, advance1);
                        if (rank + 2 < Routes) {
                            RegTensor<uint32_t> future;
                            RegTensor<float> future_score;
                            vadds(future, choice, static_cast<uint32_t>(4), winning, MODE_ZEROING);
                            vgather2(future_score, runs, future, winning);
                            vsel(queued0, future_score, queued0, advance0);
                            vsel(queued1, future_score, queued1, advance1);
                        }
                    } else {
                        RegTensor<float> next_score;
                        vgather2(next_score, runs, next, winning);
                        pnot(low, high, live);
                        pand(advance0, winning, low, live);
                        pand(advance1, winning, high, live);
                        vsel(first, next, first, advance0);
                        vsel(score0, next_score, score0, advance0);
                        vsel(second, next, second, advance1);
                        vsel(score1, next_score, score1, advance1);
                    }
                }
            }
        }

        RegTensor<uint32_t> score_index, distance, shuffle;
        RegTensor<float> value, sum, shuffled;
        vsts(selected, indices, 0, NORM_B32, all);
        vmuls(score_index, token, static_cast<uint32_t>(Experts), all, MODE_ZEROING);
        vadd(score_index, score_index, selected, all, MODE_ZEROING);
        MaskReg selected_slots;
        if constexpr (Experts == 32 || RunsPerHalf != Routes) {
            vdup(rank_values, static_cast<uint32_t>(Routes), all, MODE_ZEROING);
            vcmp_lt(selected_slots, run, rank_values, active);
        } else {
            selected_slots = live;
        }
        vgather2(value, unbiased, score_index, selected_slots);
        vdup(zero, 0.0f, all, MODE_ZEROING);
        vsel(value, value, zero, selected_slots);
        sum = value;
#pragma unroll
        for (uint16_t step = 0; step < uint16_t{3}; ++step) {
            vdup(distance, static_cast<uint32_t>(4 >> step), all, MODE_ZEROING);
            vxor(shuffle, lane, distance, all);
            vselr((vector_u32&)shuffled, (vector_u32&)sum, (vector_u32&)shuffle);
            vadd(sum, sum, shuffled, all, MODE_ZEROING);
        }
        vdiv(value, value, sum, all, MODE_ZEROING);
        vmuls(value, value, RouteScale, all, MODE_ZEROING);
        vsts(value, weights, 0, NORM_B32, all);
    }
}

} // namespace deepseek_v41_prefill_gate_math
#endif
