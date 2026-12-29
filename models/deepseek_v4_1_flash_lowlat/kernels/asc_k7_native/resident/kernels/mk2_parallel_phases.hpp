#include "mode_a_profile_clock.hpp"
// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once

#ifdef __DAV_CUBE__
template <int Columns>
__aicore__ inline void shared_down_panel(Lane& lane, int col)
{
    auto* a = lane.args;
    constexpr int K = SharedWidth;
    ProjectionStage<Columns, K, 0, 152 * 1024> stage;
    stage.prefetch(data<F>(a, SharedPayload), data<S>(a, SharedScales),
                   data<F>(a, SharedW2), data<S>(a, SharedS2),
                   K, Width, col, 0, 0);
    Acc<Columns> acc;
    TASSIGN(acc, 0);
    MxCubePipeline cube;
    cube.start();
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    for (int offset = 0; offset < K; offset += KTile)
        cube.multiply<Columns, K, KTile>(acc, stage.activation, stage.activation_scale,
                                          stage.weight, stage.weight_scale, offset, offset);
    cube.drain();
    store_acc(acc, data<float>(a, SharedOutput) + col, Width);
}

__aicore__ inline bool shared_down_on_idle(Lane& lane, int active, bool resident_w13 = false)
{
    if (resident_w13 && active >= 3 && active <= 5) {
        constexpr int Panels = Width / SharedWidth;
        if (active == 4) {
            // Each expert's four 256-column panels finish before its four wide panels.
            const int panel = lane.block % 8 - 4;
            if (panel >= 0)
                shared_down_panel<SharedWidth>(lane, (lane.block / 8 * 4 + panel) * SharedWidth);
        } else {
            // E=3 uses 27 panels of 256 columns. E=5 uses 30 panels of 384 columns.
            const int routed_workers = active == 3 ? 27 : 30;
            for (int panel = lane.block - routed_workers;
                 panel >= 0 && panel < Panels; panel += Clusters - routed_workers)
                shared_down_panel<SharedWidth>(lane, panel * SharedWidth);
        }
        return true;
    }
    if (active != 1 && active != 2) return false;
    constexpr int RoutedWorkers = 18;
    const int worker = lane.block - RoutedWorkers;
    if (worker < 0) return true;
    if (worker < 12) shared_down_panel<384>(lane, worker * 384);
    else shared_down_panel<256>(lane, 4608 + (worker - 12) * 256);
    return true;
}
#endif

constexpr int RowPicked = 9;
constexpr int GroupReady = 10;

#ifdef __DAV_VEC__
template <bool SignalCube = true>
__aicore__ inline void pick_route_row(Lane& lane)
{
    auto* a = lane.args;
    const int row = lane.block;
    mk2_route::Table<int32_t, Rows, mk2_route::RouteStride> picked(1);
    mk2_route::Table<float, Rows, mk2_route::RouteStride> values(1);
    TASSIGN(picked, mk2_route::IdsUb);
    TASSIGN(values, mk2_route::WeightsUb);
    TEXPANDS(picked, static_cast<int32_t>(-1));
    // select writes all eight weight lanes, including the two padding lanes.
    mk2_route::select<Experts>(data<float>(a, GateParts) + row * Experts, data<float>(a, Bias),
                    1, 6, 1.5f, picked, values);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    mk2_route::store_table(picked, data<int32_t>(a, Ids) + row * mk2_route::RouteStride, 1);
    mk2_route::store_table(values, data<float>(a, Weights) + row * mk2_route::RouteStride, 1);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
    dsb(DSB_DDR);
    if constexpr (SignalCube) set_intra_block(PIPE_S, RowPicked);
}

__aicore__ inline void group_route_rows(Lane& lane)
{
    auto* a = lane.args;
    mk2_route::Table<int32_t, Rows, mk2_route::RouteStride> picked(Rows), inverse(Rows);
    mk2_route::Table<float, Rows, mk2_route::RouteStride> values(Rows);
    TASSIGN(picked, mk2_route::IdsUb);
    TASSIGN(inverse, mk2_route::ReverseUb);
    TASSIGN(values, mk2_route::WeightsUb);
    GM<int32_t, DYNAMIC, mk2_route::RouteStride> ids(data<int32_t>(a, Ids), {Rows, mk2_route::RouteStride}, {Rows, mk2_route::RouteStride});
    GM<float, DYNAMIC, mk2_route::RouteStride> probability(data<float>(a, Weights), {Rows, mk2_route::RouteStride}, {Rows, mk2_route::RouteStride});
    TLOAD(picked, ids);
    TLOAD(values, probability);

    mk2_route::Table<int32_t, 1, 64> by_expert(1), lengths(1);
    mk2_route::Table<int32_t, mk2_route::MaxRoutes, M> grouped_tokens(RouteSlots);
    mk2_route::Table<float, mk2_route::MaxRoutes, M> grouped_weights(RouteSlots);
    mk2_route::Table<int32_t, 1, Experts> slot_for(1);
    TASSIGN(by_expert, 0);
    TASSIGN(lengths, 256);
    TASSIGN(grouped_tokens, 512);
    TASSIGN(grouped_weights, 512 + mk2_route::MaxRoutes * M * sizeof(int32_t));
    TASSIGN(slot_for, 512 + 2 * mk2_route::MaxRoutes * M * sizeof(int32_t));
    TEXPANDS(by_expert, static_cast<int32_t>(-1));
    TEXPANDS(lengths, static_cast<int32_t>(0));
    TEXPANDS(grouped_tokens, static_cast<int32_t>(-1));
    TEXPANDS(grouped_weights, 0.0f);
    TEXPANDS(slot_for, static_cast<int32_t>(-1));
    TEXPANDS(inverse, static_cast<int32_t>(-1));
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

    int used = 0;
    for (int row = 0; row < Rows; ++row) {
        for (int choice = 0; choice < 6; ++choice) {
            const int pos = row * mk2_route::RouteStride + choice;
            const int winner = picked.GetValue(pos);
            if ((winner & 7) != (lane.rank & 7)) continue;
            const int expert = winner >> 3;
            int slot = slot_for.GetValue(expert);
            if (slot < 0) {
                slot = used++;
                by_expert.SetValue(slot, expert);
                slot_for.SetValue(expert, slot);
            }
            const int i = lengths.GetValue(slot);
            lengths.SetValue(slot, i + 1);
            inverse.SetValue(pos, slot * M + i);
        }
    }
    lengths.SetValue(RouteSlots, used);
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    mk2_route::scatter_routes(inverse.data(), values.data(), grouped_tokens.data(), grouped_weights.data(), Rows * mk2_route::RouteStride);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    mk2_route::store_table(by_expert, data<int32_t>(a, ExpertIds), 1);
    mk2_route::store_table(lengths, data<int32_t>(a, Counts), 1);
    mk2_route::store_table(grouped_tokens, data<int32_t>(a, Tokens), RouteSlots);
    mk2_route::store_table(grouped_weights, data<float>(a, RouteWeights), RouteSlots);
    mk2_route::store_table(inverse, data<int32_t>(a, Reverse), Rows);
    pipe_barrier(PIPE_ALL);
}
#endif

__aicore__ inline void route_rows(Lane& lane, int role)
{
#ifdef __DAV_CUBE__
    if (lane.block < Rows) wait_intra_block(PIPE_S, RowPicked);
    pto::SYNCALL<pto::SyncCoreType::AICOnly>();
    if (lane.block == Router) set_intra_block(PIPE_S, GroupReady);
#elif defined(__DAV_VEC__)
    if (role == 1 && lane.block < Rows) {
        pick_route_row(lane);
        } else if (role == 1 && lane.block >= Rows && lane.block < Rows + SharedWidth / KTile) {
        auto* a = lane.args;
        mk2_shared_activation::mk2_shared_activate_entry(lane.packet(a[SharedGate], a[SharedUp], a[Ones],
              a[Active], a[SharedPayload], a[SharedScales], SharedWidth, 288));
    } else if (role == 1 && lane.block == Router) {
        wait_intra_block(PIPE_S, GroupReady);
        group_route_rows(lane);
    }
#endif
}

__aicore__ inline int route_count(Lane& lane)
{
    auto* counts = data<int32_t>(lane.args, Counts) + RouteSlots;
    dcci(counts, SINGLE_CACHE_LINE);
    return *counts;
}

__aicore__ inline void shared_only(Lane& lane, int role, __gm__ bfloat16_t* wire = nullptr)
{
    constexpr int Columns = Width / Clusters;
    constexpr int FloatBytes = M * Columns * sizeof(float);
    constexpr int Ready = 8;
    constexpr int Written = 9;
    auto* a = lane.args;
    lane.stamps[4] = dsv41_mode_a_profile_tick();
    if (lane.block >= Width / Columns) return;
#ifdef __DAV_CUBE__
    constexpr int K = SharedWidth;
    const int col = lane.block * Columns;
    ProjectionStage<Columns, K, 0, ProjectionSlot> stage;
    stage.prefetch(data<F>(a, SharedPayload), data<S>(a, SharedScales),
                   data<F>(a, SharedW2), data<S>(a, SharedS2), K, Width, col, 0, 0);
    Acc<Columns> acc;
    TASSIGN(acc, 0);
    MxCubePipeline cube;
    cube.start();
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    for (int offset = 0; offset < K; offset += KTile) {
        cube.multiply<Columns, K, KTile>(acc, stage.activation, stage.activation_scale,
                                          stage.weight, stage.weight_scale, offset, offset);
    }
    cube.drain();
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    Tile<TileType::Vec, float, M, Columns> result;
    TASSIGN(result, 0);
    TINSERT<decltype(result), Acc<Columns>, AccToVecMode::SingleModeVec0>(result, acc, 0, 0);
    set_intra_block(PIPE_FIX, Ready);
    wait_intra_block(PIPE_S, Written);
#elif defined(__DAV_VEC__)
    if (role == 1) {
        const int col = lane.block * Columns;
        Tile<TileType::Vec, float, Rows, Columns> value;
        Tile<TileType::Vec, bfloat16_t, Rows, Columns> packed;
        TASSIGN(value, 0);
        TASSIGN(packed, FloatBytes);
        wait_intra_block(PIPE_S, Ready);
        __gm__ bfloat16_t* wire_base = wire ? wire : data<bfloat16_t>(a, Wire);
        GM<bfloat16_t, Rows, Columns> dst(wire_base + col, {Rows, Columns}, {Rows, Width});
        TCVT(packed, value, RoundMode::CAST_RINT);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        TSTORE<dsv41::WtShareStoreHint>(dst, packed);
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
        dsb(DSB_DDR);
        set_intra_block(PIPE_S, Written);
    }
#endif
}
