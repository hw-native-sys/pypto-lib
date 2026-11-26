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
    auto* pending = phase2_data<int32_t>(args, 2);
    auto* token_map = phase2_data<int32_t>(args, 3);
    auto* multiplier = phase2_data<int64_t>(args, 4);
    auto* buckets = phase2_data<int32_t>(args, 5);
    auto* cos = phase2_data<float>(args, 6);
    auto* sin = phase2_data<float>(args, 7);
    auto* request = phase2_data<int32_t>(args, 8);
    auto* ids = phase2_data<int32_t>(args, 9);
    auto* positions = phase2_data<int32_t>(args, 10);
    auto* active = phase2_data<int32_t>(args, 11);
    auto* slots = phase2_data<int32_t>(args, 12);
    auto* window = phase2_data<int32_t>(args, 13);
    auto* key_positions = phase2_data<int32_t>(args, 14);
    auto* target_cos = phase2_data<float>(args, 15);
    auto* target_sin = phase2_data<float>(args, 16);
    auto* cmp_cos = phase2_data<float>(args, 17);
    auto* cmp_sin = phase2_data<float>(args, 18);
    auto* engram = phase2_data<int32_t>(args, 19);
    int rows = args[20];
    int capacity = args[21];

    bool valid = state[Valid] == 1 && state[Generation] == control[Expected] &&
                 state[Position] >= 0 && state[Position] < state[Limit] && state[Position] < capacity;
    int pos = valid ? state[Position] : 0;
    int limit = min_int(state[Limit], capacity);
    int drafts = min_int(min_int(Spec, max_int(0, state[Count])), rows - 1);
    int width = valid ? 1 + min_int(drafts, limit - pos - 1) : 0;
    if (control[AnchorOnly] && valid) width = 1;
    request[0] = pos;
    request[1] = width;
    active[0] = max_int(1, width);
    for (int row = 0; row < M; ++row) {
        positions[row] = row < width ? pos + row : -1;
        ids[row] = row >= width ? 0 : row == 0 ? state[Anchor] : pending[(row - 1) * 16];
    }
    for (int key = 0; key < UnionCarrier; ++key) {
        int absolute = pos - Window + 1 + key;
        key_positions[key] = (width && absolute >= 0 && absolute < pos + width) ? absolute : -1;
    }
    for (int layer = 0; layer < TargetLayers; ++layer) {
        for (int row = 0; row < M; ++row) {
            slots[layer * M + row] = row < width ? Window + row : -1;
        }
        for (int key = 0; key < UnionCarrier; ++key) {
            int absolute = key_positions[key];
            window[layer * UnionCarrier + key] =
                absolute < 0 ? -1 : absolute < pos ? absolute % Window : Window + absolute - pos;
        }
    }
    for (int row = 0; row < M; ++row) {
        int at = positions[row];
        for (int profile = 0; profile < 2; ++profile) {
            for (int col = 0; col < Rope; ++col) {
                int src = (profile * capacity + max_int(at, 0)) * Rope + col;
                int dst = (profile * M + row) * Rope + col;
                target_cos[dst] = at < 0 ? 1.0f : cos[src];
                target_sin[dst] = at < 0 ? 0.0f : sin[src];
            }
        }
        for (int source = 0; source < 4; ++source) {
            int compressed = source == 3 ? at : at >= 0 && (at & 1) ? at - 1 : -1;
            for (int col = 0; col < Rope; ++col) {
                int src = (capacity + max_int(compressed, 0)) * Rope + col;
                int dst = (source * M + row) * Rope + col;
                cmp_cos[dst] = compressed < 0 ? 1.0f : cos[src];
                cmp_sin[dst] = compressed < 0 ? 0.0f : sin[src];
            }
        }
    }
    for (int layer = 0; layer < 2; ++layer) {
        for (int row = 0; row < rows; ++row) {
            int64_t products[3];
            bool blocked = false;
            for (int shift = 0; shift < 3; ++shift) {
                int raw = choose_token(ids, state, row - shift);
                blocked = blocked || pos + row < shift || raw < 0 || raw >= Vocab;
                int token = blocked ? control[Pad] : token_map[raw];
                products[shift] = token * multiplier[layer * 3 + shift];
            }
            int64_t rolling = products[0];
            for (int shift = 1; shift < 3; ++shift) {
                rolling ^= products[shift];
                for (int head = 0; head < 12; ++head) {
                    int feature = (shift - 1) * 12 + head;
                    int bucket = (layer * HashColumns + feature) * 2;
                    int prime = buckets[bucket];
                    int id = -1;
                    if (row < width && prime > 0) {
                        int64_t remainder = rolling % prime;
                        id = static_cast<int>(remainder < 0 ? remainder + prime : remainder) + buckets[bucket + 1];
                    }
                    engram[(layer * rows + row) * HashColumns + feature] = id;
                }
            }
        }
    }
    flush_row(reinterpret_cast<__gm__ uint8_t*>(request), 8 * sizeof(int32_t));
    flush_row(reinterpret_cast<__gm__ uint8_t*>(ids), M * sizeof(int32_t));
    flush_row(reinterpret_cast<__gm__ uint8_t*>(positions), M * sizeof(int32_t));
    flush_row(reinterpret_cast<__gm__ uint8_t*>(active), 8 * sizeof(int32_t));
    flush_row(reinterpret_cast<__gm__ uint8_t*>(slots), TargetLayers * M * sizeof(int32_t));
    flush_row(reinterpret_cast<__gm__ uint8_t*>(window), TargetLayers * UnionCarrier * sizeof(int32_t));
    flush_row(reinterpret_cast<__gm__ uint8_t*>(key_positions), UnionCarrier * sizeof(int32_t));
    flush_row(reinterpret_cast<__gm__ uint8_t*>(target_cos), 2 * M * Rope * sizeof(float));
    flush_row(reinterpret_cast<__gm__ uint8_t*>(target_sin), 2 * M * Rope * sizeof(float));
    flush_row(reinterpret_cast<__gm__ uint8_t*>(cmp_cos), 4 * M * Rope * sizeof(float));
    flush_row(reinterpret_cast<__gm__ uint8_t*>(cmp_sin), 4 * M * Rope * sizeof(float));
    flush_row(reinterpret_cast<__gm__ uint8_t*>(engram), 2 * rows * HashColumns * sizeof(int32_t));
#endif
}
