// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

namespace tap_schedule {
struct Acceptance {
    int rows;
    int first;
};

// Keep the prefix rule in one place, including the capacity check at
// the prompt boundary. The forced prefix never consumes a bonus row.
__aicore__ inline Acceptance prefix(int slot, int width, int generation, int valid, int expected, int proposals,
                                    int anchor, int limit, int fixed, unsigned matches) {
    if (slot != 0 || width <= 0 || width > 8 || valid != 1 || generation != expected) return {0, 0};
    const int count = proposals < 0 ? 0 : proposals >= width ? width - 1 : proposals;
    const int matched = fixed > 0 ? (count < fixed ? count : fixed - 1) : __builtin_ctz((~matches) | (1u << count));
    const int accepted = matched + 1;
    const int next = anchor + accepted;
    return {accepted, next + 7 < limit ? next : 0};
}

#ifdef __DAV_VEC__
template <class Publish>
__aicore__ inline void accept(Args args, Publish publish) {
    auto* meta = reinterpret_cast<__gm__ uint32_t*>(tensor_data<int32_t>(args, STATE_META));
    auto* tokens = reinterpret_cast<__gm__ uint64_t*>(tensor_data<int64_t>(args, STATE_TOKENS));
    auto* decisions = reinterpret_cast<__gm__ uint32_t*>(tensor_data<int32_t>(args, DECISIONS));
    auto* ids = reinterpret_cast<__gm__ uint32_t*>(tensor_data<int32_t>(args, ACCEPT_IDS));
    const int slot = fresh(tensor_data<int32_t>(args, SLOT_IDS));
    const int width = fresh(tensor_data<int32_t>(args, ACTIVE_WIDTHS));
    const int generation = fresh(tensor_data<int32_t>(args, GENERATIONS));
    const int anchor = ld_dev(meta + 2, 0);
    const int fixed = args[FIXED];
    unsigned matches = 0;
    for (int i = 0; i < 7 && i + 1 < width; ++i)
        if (ld_dev(decisions + 8 * i + 1, 0) == 1) matches |= 1u << i;
    const auto a = prefix(slot, width, generation, ld_dev(meta, 0), ld_dev(meta + 1, 0), ld_dev(meta + 4, 0),
                          anchor, ld_dev(meta + 5, 0), fixed, matches);
    // The last row is always sampled, including for a forced prefix.
    // Publish its embedding coordinates before walking the history.
    const uint64_t next = a.rows ? ld_dev(decisions + (a.rows - 1) * 8, 0) : 0;
    st_dev(next, tensor_data<uint64_t>(args, ANCHORS), 0);
    st_dev(static_cast<uint32_t>(a.first), tensor_data<uint32_t>(args, QUERY_POS), 0);
    publish();
    for (int i = 0; i < 8; ++i) {
        uint32_t id = UINT32_MAX;
        if (i < a.rows) {
            id = fixed && i + 1 < a.rows ? static_cast<uint32_t>(ld_dev(tokens + i + 1, 0))
                                        : ld_dev(decisions + i * 8, 0);
        }
        st_dev(id, ids + i, 0);
    }
    if (a.rows) {
        // Walk backwards so earlier history entries survive the shift.
        for (int h = 2; h >= 0; --h) {
            const uint32_t id = a.rows > h ? static_cast<uint32_t>(ld_dev(tokens + a.rows - 1 - h, 0))
                                            : ld_dev(meta + 7 + h - a.rows, 0);
            st_dev(id, meta + 7 + h, 0);
        }
        st_dev(next, tokens, 0);
        st_dev(static_cast<uint32_t>(anchor + a.rows), meta + 2, 0);
        st_dev(ld_dev(meta + 3, 0) + static_cast<uint32_t>(a.rows), meta + 3, 0);
        st_dev(uint32_t{0}, meta + 4, 0);
    }
    st_dev(static_cast<uint32_t>(a.rows), tensor_data<uint32_t>(args, ACCEPT_COUNTS), 0);
    st_dev(static_cast<uint32_t>(a.first ? a.rows : 0), tensor_data<uint32_t>(args, SAMPLED), 0);
    st_dev(next, tensor_data<uint64_t>(args, LAST_SAMPLED), 0);
    dsb(DSB_DDR);
}
#endif
} // namespace tap_schedule
