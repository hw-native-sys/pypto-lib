// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FIT FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include "mxfp8_projection_m16.hpp"

using namespace dsv41;

namespace {
constexpr int MaxRows = 6;
constexpr int RouteStride = 8;
constexpr int MaxRoutes = 36;
constexpr int ReverseUb = 65536;
constexpr int IdsUb = ReverseUb + MaxRows * RouteStride * sizeof(int32_t);
constexpr int WeightsUb = IdsUb + MaxRows * RouteStride * sizeof(int32_t);

template <typename T, int R, int C>
using Table = Tile<TileType::Vec, T, R, C, BLayout::RowMajor, DYNAMIC, C>;

template <typename T, int R, int C>
__aicore__ inline void store_table(Table<T, R, C>& tile, __gm__ T* target, int rows)
{
    GM<T, DYNAMIC, C> dst(target, {rows, C}, {rows, C});
    TSTORE(dst, tile);
}

template <int Experts>
__tf__ __aicore__ inline void select_topk(
    typename Table<float, MaxRows, Experts>::TileDType __in__ logits_arg,
    typename Table<float, MaxRows, Experts>::TileDType __in__ scores_arg,
    typename Table<int32_t, MaxRows, RouteStride>::TileDType __out__ ids_arg,
    typename Table<float, MaxRows, RouteStride>::TileDType __out__ weights_arg,
    typename Table<float, MaxRows, RouteStride>::TileDType __out__ denom_arg,
    uint16_t rows, uint16_t topk)
{
    auto* logits = (__ubuf__ float*)__cce_get_tile_ptr(logits_arg);
    auto* scores = (__ubuf__ float*)__cce_get_tile_ptr(scores_arg);
    auto* ids = (__ubuf__ int32_t*)__cce_get_tile_ptr(ids_arg);
    auto* weights = (__ubuf__ float*)__cce_get_tile_ptr(weights_arg);
    auto* denom = (__ubuf__ float*)__cce_get_tile_ptr(denom_arg);
    constexpr int Lanes = 64;
    constexpr int Chunks = Experts / Lanes;
    constexpr float Suppressed = -3.402823e38f;
    __VEC_SCOPE__ {
        const MaskReg full = pset_b32(PAT_ALL);
        const MaskReg one = pset_b32(PAT_VL1);
        const MaskReg route = pset_b32(PAT_VL8);
        RegTensor<float> suppressed, zero;
        vbr(suppressed, Suppressed);
        vbr(zero, 0.0f);
        for (uint16_t row = 0; row < rows; ++row) {
            RegTensor<float> candidates[Chunks];
            #pragma unroll
            for (uint16_t chunk = 0; chunk < Chunks; ++chunk)
                vlds(candidates[chunk], logits, row * Experts + chunk * Lanes, NORM);
            RegTensor<float> sum = zero;
            for (uint16_t choice = 0; choice < topk; ++choice) {
                RegTensor<float> best = suppressed;
                RegTensor<int32_t> winner;
                vbr(winner, 0);
                #pragma unroll
                for (uint16_t chunk = 0; chunk < Chunks; ++chunk) {
                    RegTensor<float> packed, score;
                    RegTensor<int32_t> id;
                    MaskReg better;
                    vcmax(packed, candidates[chunk], full, MODE_ZEROING);
                    vdintlv(score, (RegTensor<float>&)id, packed, zero);
                    vadds(id, id, chunk * Lanes, one, MODE_ZEROING);
                    vcmp_lt(better, best, score, one);
                    vsel(best, score, best, better);
                    vsel(winner, id, winner, better);
                }
                RegTensor<float> score;
                vgather2(score, scores + row * Experts, (RegTensor<uint32_t>&)winner, one);
                vadd(sum, sum, score, one, MODE_ZEROING);
                vsts(winner, ids, row * RouteStride + choice, ONEPT_B32, one);
                vsts(score, weights, row * RouteStride + choice, ONEPT_B32, one);

                vdup(winner, winner, full, POS_LOWEST, MODE_ZEROING);
                #pragma unroll
                for (uint16_t chunk = 0; chunk < Chunks; ++chunk) {
                    RegTensor<int32_t> indices;
                    MaskReg chosen;
                    vci(indices, chunk * Lanes, INC_ORDER);
                    vcmp_eq(chosen, indices, winner, full);
                    vsel(candidates[chunk], suppressed, candidates[chunk], chosen);
                }
            }
            vdup(sum, sum, full, POS_LOWEST, MODE_ZEROING);
            vsts(sum, denom, row * RouteStride, NORM_B32, route);
        }
    }
}

template <int Experts>
__aicore__ inline void select(__gm__ float* logits, __gm__ float* bias, int rows, int topk, float route_scale,
                              Table<int32_t, MaxRows, RouteStride>& indices,
                              Table<float, MaxRows, RouteStride>& weights)
{
    using Scores = Table<float, MaxRows, Experts>;
    constexpr int Bytes = MaxRows * Experts * sizeof(float);
    Scores x(rows), temp(rows), y(rows), z(rows), second(rows), third(rows);
    TASSIGN(x, 0);
    TASSIGN(temp, Bytes);
    TASSIGN(y, 2 * Bytes);
    TASSIGN(z, 3 * Bytes);
    TASSIGN(second, 4 * Bytes);
    TASSIGN(third, 5 * Bytes);
    GM<float, DYNAMIC, Experts> first(logits, {rows, Experts}, {M, Experts});
    GM<float, DYNAMIC, Experts> part1(logits + M * Experts, {rows, Experts}, {M, Experts});
    GM<float, DYNAMIC, Experts> part2(logits + 2 * M * Experts, {rows, Experts}, {M, Experts});
    GM<float, DYNAMIC, Experts> part3(logits + 3 * M * Experts, {rows, Experts}, {M, Experts});
    using Bias = Tile<TileType::Vec, float, 1, Experts>;
    Bias bias_row;
    TASSIGN(bias_row, 6 * Bytes);
    GM<float, 1, Experts> bias_src(bias, {1, Experts}, {1, Experts});
    TLOAD(x, first);
    TLOAD(temp, part1);
    TLOAD(second, part2);
    TLOAD(third, part3);
    TLOAD(bias_row, bias_src);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    TADD(x, x, temp);
    TADD(x, x, second);
    TADD(x, x, third);
    TABS(y, x);
    TNEG(y, y);
    TEXP(y, y);
    TADDS(y, y, 1.0f);
    TLOG(y, y);
    TMAXS(temp, x, 0.0f);
    TADD(y, y, temp);
    TNEG(z, x);
    TSUBS(z, z, 10.0f);
    TMAXS(z, z, 0.0f);
    TMINS(z, z, 1.0f);
    TMINS(temp, x, 0.0f);
    TEXP(temp, temp);
    TMUL(z, z, temp);
    TMAX(y, y, z);
    TSQRT(y, y);
    TCOLEXPANDADD(x, y, bias_row);

    Table<float, MaxRows, RouteStride> den(rows);
    TASSIGN(den, 0);
    select_topk<Experts>(x.data(), y.data(), indices.data(), weights.data(), den.data(), rows, topk);
    TRECIP(den, den);
    TMUL(weights, weights, den);
    TMULS(weights, weights, route_scale);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
}
}  // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
    auto* logits = data<float>(args, 0);
    auto* bias = data<float>(args, 1);
    auto* active = data<int32_t>(args, 2);
    auto* ids = data<int32_t>(args, 3);
    auto* weights = data<float>(args, 4);
    auto* expert_ids = data<int32_t>(args, 5);
    auto* counts = data<int32_t>(args, 6);
    auto* tokens = data<int32_t>(args, 7);
    auto* route_weights = data<float>(args, 8);
    auto* reverse = data<int32_t>(args, 9);
    const int rows = args[10], experts = args[11], topk = args[12], slots = args[13];
    const int groups = args[16], group = args[17] % groups;
    const uint32_t bits = args[15];
    const float route_scale = __builtin_bit_cast(float, bits);
    if (args[14]) dcci(active, SINGLE_CACHE_LINE);
    const bool live = !args[14] || *active == rows;

    Table<int32_t, MaxRows, RouteStride> picked(rows), inverse(rows);
    Table<float, MaxRows, RouteStride> values(rows);
    TASSIGN(picked, IdsUb);
    TASSIGN(inverse, ReverseUb);
    TASSIGN(values, WeightsUb);
    TEXPANDS(picked, static_cast<int32_t>(-1));
    TEXPANDS(inverse, static_cast<int32_t>(-1));
    TEXPANDS(values, 0.0f);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    if (live) {
        if (experts == 384) select<384>(logits, bias, rows, topk, route_scale, picked, values);
        else select<128>(logits, bias, rows, topk, route_scale, picked, values);
    }

    Table<int32_t, 1, 64> by_expert(1), lengths(1);
    Table<int32_t, MaxRoutes, M> grouped_tokens(slots);
    Table<float, MaxRoutes, M> grouped_weights(slots);
    TASSIGN(by_expert, 0);
    TASSIGN(lengths, 256);
    TASSIGN(grouped_tokens, 512);
    TASSIGN(grouped_weights, 512 + MaxRoutes * M * sizeof(int32_t));
    TEXPANDS(by_expert, static_cast<int32_t>(-1));
    TEXPANDS(lengths, static_cast<int32_t>(0));
    TEXPANDS(grouped_tokens, static_cast<int32_t>(-1));
    TEXPANDS(grouped_weights, 0.0f);
    Table<int32_t, 1, 384> last_slot(1);
    TASSIGN(last_slot, 512 + 2 * MaxRoutes * M * sizeof(int32_t));
    TEXPANDS(last_slot, static_cast<int32_t>(-1));
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

    int used = 0;
    for (int row = 0; live && row < rows; ++row) {
        for (int choice = 0; choice < topk; ++choice) {
            const int pos = row * RouteStride + choice;
            const int global_expert = picked.GetValue(pos);
            if (global_expert % groups != group) continue;
            const int expert = global_expert / groups;
            int slot = last_slot.GetValue(expert);
            if (slot < 0 || lengths.GetValue(slot) == M) {
                slot = used++;
                by_expert.SetValue(slot, expert);
                last_slot.SetValue(expert, slot);
            }
            const int lane = lengths.GetValue(slot);
            lengths.SetValue(slot, lane + 1);
            grouped_tokens.SetValue(slot * M + lane, row);
            grouped_weights.SetValue(slot * M + lane, values.GetValue(pos));
            inverse.SetValue(pos, slot * M + lane);
        }
    }
    lengths.SetValue(slots, used);
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    store_table(picked, ids, rows);
    store_table(values, weights, rows);
    store_table(by_expert, expert_ids, 1);
    store_table(lengths, counts, 1);
    store_table(grouped_tokens, tokens, slots);
    store_table(grouped_weights, route_weights, slots);
    store_table(inverse, reverse, rows);
    pipe_barrier(PIPE_ALL);
}
