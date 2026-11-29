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

#include "orchestration_api.h"
#include "tensor.h"

namespace lowlat::request_carry {

inline constexpr int kLayers = 43;
inline constexpr int kFirstCarryLayer = 3;
inline constexpr int kPackedLayers = 42;
inline constexpr int kRows = 2 * kLayers;
inline constexpr int kWords = 16;

inline bool enabled(const Tensor& carry) {
    return carry.ndims == 2 && carry.shapes[0] == kRows && carry.shapes[1] == kWords;
}

inline Tensor slot(const Tensor& arena, int cycle, int layer) {
    const uint32_t shape[] = {2, kWords};
    const uint32_t offset[] = {static_cast<uint32_t>((cycle * kLayers + layer) * 2), 0};
    return arena.view(shape, offset);
}

inline void initialize_routes(const Tensor& arena, int cycles) {
    // Initialize validity even when the route producer will run later.
    for (int cycle = 0; cycle < cycles; ++cycle) {
        const int first = cycle == 0 ? 0 : kFirstCarryLayer;
        for (int layer = first; layer < kPackedLayers; ++layer) {
            const uint32_t ready[] = {static_cast<uint32_t>((cycle * kLayers + layer) * 2), 15};
            set_tensor_data(arena, 2, ready, int32_t{0});
        }
    }
}

inline Tensor prepare_slot(const Tensor& arena, const Tensor& carry, const Tensor& weights, int cycle, int layer) {
    const bool carried = enabled(carry) && cycle == 0 && layer >= kFirstCarryLayer && layer < kPackedLayers;
    const Tensor table = carried ? slot(carry, 0, layer) : slot(arena, cycle, layer);
    constexpr uint64_t kExpertLayerBytes = 257ULL * 3 * 1024 * 1024;
    const uint64_t offset = weights.start_offset;
    uint64_t address = 0;
    if (offset <= weights.buffer.size && weights.buffer.size - offset >= kExpertLayerBytes) {
        address = weights.buffer.addr + offset;
    }

    const uint32_t low[] = {1, 0};
    const uint32_t high[] = {1, 1};
    const uint32_t route_ready[] = {0, 15};
    const uint32_t attention_ready[] = {1, 15};
    set_tensor_data(table, 2, low, static_cast<int32_t>(address));
    set_tensor_data(table, 2, high, static_cast<int32_t>(address >> 32));
    if (!carried && (cycle == 0 || layer < kFirstCarryLayer)) {
        set_tensor_data(table, 2, route_ready, int32_t{0});
    }
    set_tensor_data(table, 2, attention_ready, int32_t{0});
    return table;
}

inline int64_t next_route(const Tensor& arena, const Tensor& carry, int cycle, int depth, int layer) {
    const bool last = cycle + 1 == depth;
    if (layer < kFirstCarryLayer || layer >= kPackedLayers || (last && !enabled(carry))) {
        return 0;
    }
    const Tensor table = last ? slot(carry, 0, layer) : slot(arena, cycle + 1, layer);
    return static_cast<int64_t>(table.buffer.addr + table.start_offset * sizeof(int32_t));
}

}  // namespace lowlat::request_carry
