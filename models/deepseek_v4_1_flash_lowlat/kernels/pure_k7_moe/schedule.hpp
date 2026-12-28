// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include "workspace.hpp"

namespace k7_moe {
#ifdef __CCE_AICORE__
#define K7_BIND __aicore__ inline
#else
#define K7_BIND inline
#endif

// One byte per job, low six bits = slot and high two bits = 1 + part.
// The offline minimax solver lives in moe_scatter.hpp. Use immediates for
// the small placement decisions and reconstruct the regular K packets.
template<class Words>
K7_BIND void placements(int owner, Words& codes) {
#include "placements.inc"
}

template<class Words>
K7_BIND void expand_schedule(uint64_t jobs, Words& out, int base) {
    int j = 0, packets = 0, early = 0;
    for (; jobs; ++j, jobs >>= 8) {
        const int part = ((jobs >> 6) & 3) - 1;
        const int slot = jobs & 63;
        const int width = shape::panel_width(part);
        const int col = shape::panel_col(part);
        const int step = shape::panel_step(width);
        early += slot < shape::EarlySlots;
        out.SetValue(base + 4 * j, (uint64_t(col) << 32) | slot);
        out.SetValue(base + 4 * j + 1, (uint64_t(step) << 32) | width);
        out.SetValue(base + 4 * j + 3, uint64_t(packets));
        const int bytes = width == 96 ? 61440 : 65536;
        const int n = width == 96 ? 8 : (width == 128 ? 10 : 5);
        const uint64_t header = (uint64_t(slot) << 48) | (uint64_t(bytes / 32) << 32);
        for (int p = 0; p < n; ++p) {
            out.SetValue(base + 24 + packets, header | (col * 5120 + p * bytes));
            ++packets;
        }
    }
    out.SetValue(base + 80, (uint64_t(packets) << 32) | j);
    out.SetValue(base + 81, uint64_t(early));
}
#undef K7_BIND
} // namespace k7_moe
