// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
// Fully bound, single-device descriptors. Resolve offsets once at
// capture. Offsets are in the units of the original CCEC arg<T> access.
#include "reuse_layout.hpp"
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace host {
inline unsigned element_width(int op, int arg) {
    switch (op) {
    case 0:
    case 2:
    case 9:
        if (arg == 2)
            return 2;
        break;
    case 1:
    case 3:
    case 10:
        if (arg >= 2 && arg < 6)
            return 1;
        break;
    case 4:
        if (arg == 1)
            return 2;
        if (arg == 5)
            return 1;
        break;
    case 5:
        if (arg == 1 || (arg >= 8 && arg <= 11))
            return 1;
        if (arg == 5)
            return 4;
        break;
    case 6:
    case 13:
    case 15:
        if (arg == 1)
            return 4;
        break;
    case 7:
    case 16:
        if (arg == 2 || arg == 3)
            return 4;
        break;
    case 12:
        if (arg == 1)
            return 2;
        break;
    case 17:
        if ((arg >= 2 && arg <= 5) || arg == 11 || arg == 12)
            return 1;
        break;
    }
    throw std::logic_error("unexpected strided view in the fixed layer");
}

inline void pack_layer(uint64_t *frame, const uint64_t *windows, uint64_t capacity) {
    constexpr unsigned Short = 24;
    constexpr uint64_t stride = 16u * 5120 * 2;
    using namespace q8frame;
    static_assert(Slots == 2 * Short);
    for (int op = 0; op < Ops; ++op) {
        uint64_t *d = frame + op * Slots;
        for (unsigned a = 0; a < d[44]; ++a) {
            uint64_t off = d[24 + a];
            if (off)
                d[a] += element_width(op, a) * off;
        }
        if (op == 8 || op == 18) {
            int rank = int(d[9]);
            uint64_t page = (d[10] - 1) & 1;
            if (rank < 0 || rank >= 8 || d[12] != 8 || d[44] != 9 || d[45] != 6 || d[5] < windows[rank] ||
                d[5] - windows[rank] + 16 * stride > capacity)
                throw std::logic_error("invalid TP layer exchange window");
            uint64_t relative = d[5] - windows[rank] + (page * 8 + rank) * stride;
            for (int peer = 0; peer < 8; ++peer)
                d[15 + peer] = windows[peer] + relative;
        }
        // Keep the original layer bases: the supplied group pointers
        // and all launch signatures remain valid.
        if (op)
            std::memcpy(frame + op * Short, d, Short * sizeof(uint64_t));
    }
}
} // namespace host
