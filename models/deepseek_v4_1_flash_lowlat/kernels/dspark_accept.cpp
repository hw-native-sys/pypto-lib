// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include "dspark_state.hpp"

using namespace dsv41;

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
    int pos = request[0];
    int width = request[1];
    int next_token = 0;
    int accepted = 0;
    bool terminal = false;
    bool valid = width > 0 && state[Valid] == 1 && state[Generation] == control[Expected] &&
                 state[Position] == pos;
    if (valid) {
        int match = 0;
        int eos = control[Eos];
        while (ids[match] != eos && match + 1 < width && sampled[match * 16] == ids[match + 1]) ++match;
        accepted = match + 1;
        next_token = sampled[match * 16];
        int prev2 = state[Previous2];
        int prev1 = state[Previous1];
        for (int row = 0; row < accepted; ++row) {
            prev2 = prev1;
            prev1 = ids[row];
        }
        state[Previous1] = prev1;
        state[Previous2] = prev2;
        state[Position] = pos + accepted;
        state[Count] = 0;
        state[Anchor] = next_token;
        terminal = prev1 == eos || next_token == eos || pos + accepted >= min_int(state[Limit], capacity);
        if (terminal) state[Valid] = 0;
        flush_row(reinterpret_cast<__gm__ uint8_t*>(state), 8 * sizeof(int32_t));
    }
    int next = pos + accepted;
    bool can_draft = valid && !terminal && !control[AnchorOnly] && draft_enabled &&
                     next + Spec < min_int(state[Limit], capacity);
    acceptance[Accepted] = accepted;
    acceptance[CanDraft] = can_draft;
    acceptance[NextPosition] = next;
    anchor[0] = next_token;
    enabled[0] = can_draft;
    context_active[0] = can_draft ? accepted : 1;
    query_active[0] = can_draft ? Spec : 1;
    for (int row = 0; row < M; ++row) {
        bool commit_context = can_draft && row < accepted;
        bool draft_query = can_draft && row < Spec;
        for (int layer = 0; layer < DraftLayers; ++layer) {
            context_slots[layer * M + row] = commit_context ? (pos + row) % Window : -1;
        }
        query_slots[row] = draft_query ? Window + row : -1;
        query_ids[row] = row == 0 ? next_token : Noise;
        for (int col = 0; col < Rope; ++col) {
            context_cos[row * Rope + col] = commit_context ? cos[(pos + row) * Rope + col] : 1.0f;
            context_sin[row * Rope + col] = commit_context ? sin[(pos + row) * Rope + col] : 0.0f;
            query_cos[row * Rope + col] = draft_query ? cos[(next + row) * Rope + col] : 1.0f;
            query_sin[row * Rope + col] = draft_query ? sin[(next + row) * Rope + col] : 0.0f;
        }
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
    flush_row(reinterpret_cast<__gm__ uint8_t*>(context_cos), M * Rope * sizeof(float));
    flush_row(reinterpret_cast<__gm__ uint8_t*>(context_sin), M * Rope * sizeof(float));
    flush_row(reinterpret_cast<__gm__ uint8_t*>(query_cos), M * Rope * sizeof(float));
    flush_row(reinterpret_cast<__gm__ uint8_t*>(query_sin), M * Rope * sizeof(float));
#endif
}
