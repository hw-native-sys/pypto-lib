// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include <pto/pto-inst.hpp>
#include "dspark_state.hpp"

using namespace dsv41;
using namespace pto;

#ifdef __DAV_VEC__
namespace {
__aicore__ inline void publish_rotary(
    __gm__ float* cos, __gm__ float* sin, __gm__ float* out_cos, __gm__ float* out_sin, int first, int rows)
{
    using Table = Tile<TileType::Vec, float, M, Rope>;
    using Prefix = Tile<TileType::Vec, float, M, Rope, BLayout::RowMajor, DYNAMIC, Rope>;
    using Shape = TileShape2D<float, DYNAMIC, Rope>;
    using Stride = BaseShape2D<float, M, Rope>;
    using Source = GlobalTensor<float, Shape, Stride>;
    using Output = GlobalTensor<float, TileShape2D<float, M, Rope>, Stride>;
    constexpr int TableBytes = M * Rope * sizeof(float);
    Table cosine, sine;
    TASSIGN(cosine, 0);
    TASSIGN(sine, TableBytes);
    TEXPANDS(cosine, 1.0f);
    TEXPANDS(sine, 0.0f);
    if (rows > 0) {
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        Prefix cos_prefix(rows), sin_prefix(rows);
        TASSIGN(cos_prefix, 0);
        TASSIGN(sin_prefix, TableBytes);
        Source input_cos(cos + first * Rope, Shape(rows, Rope));
        Source input_sin(sin + first * Rope, Shape(rows, Rope));
        TLOAD(cos_prefix, input_cos);
        TLOAD(sin_prefix, input_sin);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    } else {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    }
    Output destination_cos(out_cos), destination_sin(out_sin);
    TSTORE(destination_cos, cosine);
    TSTORE(destination_sin, sine);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
}
}  // namespace
#endif

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
#ifdef __DAV_VEC__
    auto* state = phase2_data<int32_t>(args, 0);
    auto* control = phase2_data<int32_t>(args, 1);
    auto* ids = phase2_data<int32_t>(args, 2);
    auto* sampled = phase2_data<int32_t>(args, 3);
    auto* request = phase2_data<int32_t>(args, 4);
    auto* cos = phase2_data<float>(args, 5);
    auto* sin = phase2_data<float>(args, 6);
    auto* acceptance = phase2_data<int32_t>(args, 7);
    auto* anchor = phase2_data<int32_t>(args, 8);
    auto* enabled = phase2_data<int32_t>(args, 9);
    auto* context_active = phase2_data<int32_t>(args, 10);
    auto* query_active = phase2_data<int32_t>(args, 11);
    auto* context_slots = phase2_data<int32_t>(args, 12);
    auto* query_slots = phase2_data<int32_t>(args, 13);
    auto* query_ids = phase2_data<int32_t>(args, 14);
    auto* window = phase2_data<int32_t>(args, 15);
    auto* context_cos = phase2_data<float>(args, 16);
    auto* context_sin = phase2_data<float>(args, 17);
    auto* query_cos = phase2_data<float>(args, 18);
    auto* query_sin = phase2_data<float>(args, 19);
    int capacity = args[20];
    bool draft_enabled = args[21] != 0;
    int pos = ::dsv41::load_device_i32(request);
    int width = ::dsv41::load_device_i32(request + 1);
    int next_token = 0;
    int accepted = 0;
    bool terminal = false;
    const bool prefill = ::dsv41::load_device_i32(control + Prefill) == 1;
    const int state_valid = ::dsv41::load_device_i32(state + Valid);
    const int state_gen = ::dsv41::load_device_i32(state + Generation);
    const int state_pos = ::dsv41::load_device_i32(state + Position);
    const int state_limit = ::dsv41::load_device_i32(state + Limit);
    bool valid = width > 0 && state_valid == 1 && state_gen == ::dsv41::load_device_i32(control + Expected) &&
                 state_pos == pos;
    if (valid) {
        int match = prefill ? width - 1 : 0;
        int eos = ::dsv41::load_device_i32(control + Eos);
        while (::dsv41::load_device_i32(ids + match) != eos && match + 1 < width &&
               ::dsv41::load_device_i32(sampled + match * 16) == ::dsv41::load_device_i32(ids + match + 1)) ++match;
        accepted = match + 1;
        next_token = ::dsv41::load_device_i32(sampled + match * 16);
        int prev2 = ::dsv41::load_device_i32(state + Previous2);
        int prev1 = ::dsv41::load_device_i32(state + Previous1);
        int prev3 = ::dsv41::load_device_i32(state + Previous3);
        for (int row = 0; row < accepted; ++row) {
            prev3 = prev2;
            prev2 = prev1;
            prev1 = ::dsv41::load_device_i32(ids + row);
        }
        state[Previous3] = prev3;
        state[Previous1] = prev1;
        state[Previous2] = prev2;
        state[Position] = pos + accepted;
        state[Count] = 0;
        state[Anchor] = next_token;
        terminal = prev1 == eos || next_token == eos || pos + accepted >= min_int(state_limit, capacity);
        if (terminal && !prefill) state[Valid] = 0;
        flush_row(reinterpret_cast<__gm__ uint8_t*>(state), StateWords * sizeof(int32_t));
    }
    int next = pos + accepted;
    bool can_draft = !prefill && valid && !terminal && !::dsv41::load_device_i32(control + AnchorOnly) && draft_enabled &&
                     next + Spec < min_int(state_limit, capacity);
    const bool seed_draft = draft_enabled && prefill && valid;
    const bool publish_context = can_draft || seed_draft;
    acceptance[Accepted] = accepted;
    acceptance[CanDraft] = can_draft;
    acceptance[NextPosition] = next;
    anchor[0] = next_token;
    enabled[0] = seed_draft ? ::dsv41::DraftSeedContext : can_draft ? ::dsv41::DraftPropose : ::dsv41::DraftDisabled;
    context_active[0] = publish_context ? accepted : 1;
    query_active[0] = can_draft ? Spec : 1;
    for (int row = 0; row < M; ++row) {
        bool commit_context = publish_context && row < accepted;
        bool draft_query = can_draft && row < Spec;
        for (int layer = 0; layer < DraftLayers; ++layer) {
            context_slots[layer * M + row] = commit_context ? (pos + row) % Window : -1;
        }
        query_slots[row] = draft_query ? Window + row : -1;
        query_ids[row] = row == 0 ? next_token : Noise;
    }
    for (int i = 0; i < DraftIndex; ++i) {
        int absolute = next - Window + i;
        int id = -1;
        if (can_draft && absolute >= 0 && i < Window + Spec) {
            id = i < Window ? absolute % Window : Window + i - Window;
        }
        window[i] = id;
    }
    flush_row(reinterpret_cast<__gm__ uint8_t*>(acceptance), 8 * sizeof(int32_t));
    flush_row(reinterpret_cast<__gm__ uint8_t*>(anchor), 16 * sizeof(int32_t));
    flush_row(reinterpret_cast<__gm__ uint8_t*>(enabled), sizeof(int32_t));
    flush_row(reinterpret_cast<__gm__ uint8_t*>(context_active), 8 * sizeof(int32_t));
    flush_row(reinterpret_cast<__gm__ uint8_t*>(query_active), 8 * sizeof(int32_t));
    flush_row(reinterpret_cast<__gm__ uint8_t*>(context_slots), DraftLayers * M * sizeof(int32_t));
    flush_row(reinterpret_cast<__gm__ uint8_t*>(query_slots), M * sizeof(int32_t));
    flush_row(reinterpret_cast<__gm__ uint8_t*>(query_ids), M * sizeof(int32_t));
    flush_row(reinterpret_cast<__gm__ uint8_t*>(window), DraftIndex * sizeof(int32_t));
    publish_rotary(cos, sin, context_cos, context_sin, pos, publish_context ? accepted : 0);
    publish_rotary(cos, sin, query_cos, query_sin, next, can_draft ? Spec : 0);
#endif
}
