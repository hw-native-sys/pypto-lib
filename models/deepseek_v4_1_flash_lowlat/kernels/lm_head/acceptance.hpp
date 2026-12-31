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

// The first mismatch, bonus row or verified EOS is the pending anchor.
__aicore__ inline Acceptance prefix(int slot, int width, int generation, int valid, int expected, int proposals,
                                    int anchor, int limit, int replay_drafts, unsigned matches, unsigned eos_rows) {
    if (slot != 0 || width <= 0 || width > 8 || valid != 1 || generation != expected) return {0, 0};
    const int count = proposals < 0 ? 0 : proposals >= width ? width - 1 : proposals;
    const int matched = replay_drafts > 0 ? (count < replay_drafts ? count : replay_drafts)
                                          : __builtin_ctz((~matches) | eos_rows | (1u << count));
    const int accepted = matched + 1;
    const int next = anchor + accepted;
    const bool terminal = !replay_drafts && (eos_rows & (1u << matched));
    return {accepted, !terminal && next + 7 < limit ? next : 0};
}

#ifdef __DAV_VEC__
template <class WaitDecisions, class Publish>
__aicore__ __attribute__((noinline, minsize)) void accept(
    Args args, __gm__ uint64_t* window, WaitDecisions wait_decisions, Publish publish) {
    auto* meta = reinterpret_cast<__gm__ uint32_t*>(tensor_data<int32_t>(args, STATE_META));
    auto* tokens = reinterpret_cast<__gm__ uint64_t*>(tensor_data<int64_t>(args, STATE_TOKENS));
    auto* decisions = reinterpret_cast<__gm__ uint32_t*>(tensor_data<int32_t>(args, DECISIONS));
    auto* ids = reinterpret_cast<__gm__ uint32_t*>(tensor_data<int32_t>(args, ACCEPT_IDS));
    const int slot = fresh(tensor_data<int32_t>(args, SLOT_IDS));
    const int width = fresh(tensor_data<int32_t>(args, ACTIVE_WIDTHS));
    const int generation = fresh(tensor_data<int32_t>(args, GENERATIONS));
    // The other decision lanes only read this generation. Snapshot the
    // old eight-token row before the decision quorum releases the writer.
    auto* header = reinterpret_cast<__gm__ uint64_t*>(meta);
    const auto generation_pair = ld_dev(header, 0);
    const auto positions = ld_dev(header + 1, 0);
    const auto bounds = ld_dev(header + 2, 0);
    const int anchor = static_cast<uint32_t>(positions);
    const uint32_t total = positions >> 32;
    uint64_t prior[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t lo = ld_dev(tokens + 2 * i, 0);
        const uint32_t hi = ld_dev(tokens + 2 * i + 1, 0);
        prior[i] = (uint64_t{hi} << 32) | lo;
    }
    const int replay_drafts = args[REPLAY_DRAFTS];
    const uint32_t eos = args[EOS_TOKEN_ID];
    wait_decisions();
    unsigned matches = 0;
    unsigned eos_rows = 0;
    if (!replay_drafts) {
        for (int i = 0; i < 8 && i < width; ++i) {
            // DecisionsDone covers both INT32 fields of each 32-byte row.
            const auto pair = ld_dev(reinterpret_cast<__gm__ uint64_t*>(decisions + 8 * i), 0);
            if (static_cast<uint32_t>(pair) == eos) eos_rows |= 1u << i;
            if ((pair >> 32) == 1) matches |= 1u << i;
        }
    }
    const auto a = prefix(slot, width, generation, static_cast<uint32_t>(generation_pair), generation_pair >> 32,
                          static_cast<uint32_t>(bounds), anchor, bounds >> 32, replay_drafts, matches, eos_rows);
    // The last row is always sampled, including for a forced prefix.
    // Publish its embedding coordinates before walking the history.
    const uint64_t next = a.rows ? ld_dev(decisions + (a.rows - 1) * 8, 0) : 0;
    st_dev(next, tensor_data<uint64_t>(args, ANCHORS), 0);
    st_dev(static_cast<uint32_t>(a.first), tensor_data<uint32_t>(args, QUERY_POS), 0);
    const uint32_t sampled = a.first ? a.rows : 0;
    st_dev((uint64_t(sampled) << 32) | uint32_t(a.first), window, 0);
    dsb(DSB_DDR);
    publish();
    // Two INT32 token IDs per scalar. The unrolled loop uses constant indices.
    auto token = [&](int i) __aicore__ { return uint32_t(prior[i / 2] >> (32 * (i & 1))); };
    uint32_t newest = ld_dev(meta + 7, 0), middle = ld_dev(meta + 8, 0), oldest = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t id = UINT32_MAX;
        if (i < a.rows) {
            id = replay_drafts && i + 1 < a.rows ? token(i + 1) : ld_dev(decisions + i * 8, 0);
            oldest = middle;
            middle = newest;
            newest = token(i);
        }
        st_dev(id, ids + i, 0);
    }
    if (a.rows) {
        st_dev(newest, meta + 7, 0);
        st_dev(middle, meta + 8, 0);
        st_dev(oldest, meta + 9, 0);
        st_dev(next, tokens, 0);
        st_dev(static_cast<uint32_t>(anchor + a.rows), meta + 2, 0);
        st_dev(total + static_cast<uint32_t>(a.rows), meta + 3, 0);
        st_dev(uint32_t{0}, meta + 4, 0);
        if (!replay_drafts && next == eos) st_dev(uint32_t{0}, meta, 0);
    }
    st_dev(static_cast<uint32_t>(a.rows), tensor_data<uint32_t>(args, ACCEPT_COUNTS), 0);
    st_dev(sampled, tensor_data<uint32_t>(args, SAMPLED), 0);
    st_dev(next, tensor_data<uint64_t>(args, LAST_SAMPLED), 0);
    dsb(DSB_DDR);
}
#endif
} // namespace tap_schedule
