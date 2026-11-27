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
constexpr int MaxRows = 8;
constexpr int RouteStride = 8;
constexpr int MaxRoutes = 36;
constexpr int Splits = 4;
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
__aicore__ inline void select(__gm__ float* logits, __gm__ float* bias, int rows, int topk, float route_scale,
                              Table<int32_t, MaxRows, RouteStride>& indices,
                              Table<float, MaxRows, RouteStride>& weights)
{
    using Scores = Table<float, MaxRows, Experts>;
    using ArgMax = Tile<TileType::Vec, int32_t, MaxRows, 1, BLayout::ColMajor, DYNAMIC, 1>;
    constexpr int Bytes = MaxRows * Experts * sizeof(float);
    Scores x(rows), temp(rows), y(rows), z(rows);
    ArgMax arg(rows);
    TASSIGN(x, 0);
    TASSIGN(temp, Bytes);
    TASSIGN(y, 2 * Bytes);
    TASSIGN(z, 3 * Bytes);
    TASSIGN(arg, WeightsUb + MaxRows * RouteStride * sizeof(float));
    GM<float, DYNAMIC, Experts> first(logits, {rows, Experts}, {M, Experts});
    TLOAD(x, first);
    for (int split = 1; split < Splits; ++split) {
        GM<float, DYNAMIC, Experts> part(logits + split * M * Experts, {rows, Experts}, {M, Experts});
        TLOAD(temp, part);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        TADD(x, x, temp);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    }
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
    using Bias = Tile<TileType::Vec, float, 1, Experts>;
    Bias bias_row;
    TASSIGN(bias_row, 4 * Bytes);
    GM<float, 1, Experts> bias_src(bias, {1, Experts}, {1, Experts});
    TLOAD(bias_row, bias_src);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    TCOLEXPANDADD(x, y, bias_row);

    float sums[MaxRows] = {};
    for (int choice = 0; choice < topk; ++choice) {
        TROWARGMAX(arg, x, temp);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        for (int row = 0; row < rows; ++row) {
            const int expert = arg.GetValue(row);
            const float score = y.GetValue(row * Experts + expert);
            indices.SetValue(row * RouteStride + choice, expert);
            weights.SetValue(row * RouteStride + choice, score);
            x.SetValue(row * Experts + expert, -3.402823e38f);
            sums[row] += score;
        }
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    }
    Table<float, MaxRows, RouteStride> den(rows);
    TASSIGN(den, 0);
    for (int row = 0; row < rows; ++row) {
        for (int choice = 0; choice < RouteStride; ++choice)
            den.SetValue(row * RouteStride + choice, sums[row]);
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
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
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

    int last_slot[384];
    for (int i = 0; i < (experts + groups - 1) / groups; ++i) last_slot[i] = -1;
    int used = 0;
    for (int row = 0; live && row < rows; ++row) {
        for (int choice = 0; choice < topk; ++choice) {
            const int pos = row * RouteStride + choice;
            const int global_expert = picked.GetValue(pos);
            if (global_expert % groups != group) continue;
            const int expert = global_expert / groups;
            int slot = last_slot[expert];
            if (slot < 0 || lengths.GetValue(slot) == M) {
                slot = used++;
                by_expert.SetValue(slot, expert);
                last_slot[expert] = slot;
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
