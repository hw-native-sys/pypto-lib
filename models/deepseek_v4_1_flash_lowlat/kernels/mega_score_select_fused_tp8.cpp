// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Run the existing TP8 paged score and attention-select entries in one ordered task.

#include <cstdint>

#define kernel_entry lightning_kernel_entry
#include "lightning_indexer.cpp"
#undef kernel_entry

namespace fused_score_select {
using Args = __gm__ int64_t*;

enum WaveArg {
    QUERY,
    QUERY_SCALE,
    WEIGHTS,
    KEY,
    KEY_SCALE,
    TABLE,
    REQUEST_IDS,
    LENGTHS,
    METADATA,
    SCORES,
    ARG_TABLE,
    INDICES,
    ACTIVE,
    SORTED,
    PAGE_ROWS,
};

static_assert(QUERY == 0 && ARG_TABLE == 10 && INDICES == 11 && ACTIVE == 12 && PAGE_ROWS == 14);
constexpr int TABLE_STRIDE_WORDS = 32;

template <class T>
__aicore__ inline __gm__ T* tensor_data(Args args, int index) {
    auto tensor = reinterpret_cast<__gm__ Tensor*>(args[index]);
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

__aicore__ inline __gm__ int64_t* private_table(Args args) {
    auto base = reinterpret_cast<__gm__ int64_t*>(tensor_data<uint8_t>(args, ARG_TABLE));
#if defined(__DAV_CUBE__)
    const int slice = 64 + get_block_idx(args);
#else
    const int slice = get_block_idx(args) * 2 + get_sub_block_id(args);
#endif
    auto table = base + slice * TABLE_STRIDE_WORDS;
#pragma unroll
    for (int line = 0; line < 4; ++line)
        dcci(table + line * 8, cache_line_t::SINGLE_CACHE_LINE);
    return table;
}

__aicore__ inline void fill_score(Args args, __gm__ int64_t* table) {
    table[0] = args[QUERY];
    table[1] = args[QUERY_SCALE];
    table[2] = args[WEIGHTS];
    table[3] = args[KEY];
    table[4] = args[KEY_SCALE];
    table[5] = args[TABLE];
    table[6] = args[REQUEST_IDS];
    table[7] = args[LENGTHS];
    table[8] = args[METADATA];
    table[9] = args[SCORES];
    table[10] = args[ACTIVE];
    table[11] = 2; // lightning_indexer::kScore
}

__aicore__ inline void fill_select(Args args, __gm__ int64_t* table) {
    table[0] = args[SCORES];
    table[1] = args[LENGTHS];
    table[2] = args[TABLE];
    table[3] = args[REQUEST_IDS];
    table[4] = args[LENGTHS];
    table[5] = args[INDICES];
    table[6] = 1; // lightning_indexer::kAttention
    table[7] = args[ACTIVE];
    table[8] = args[SORTED];
    table[9] = args[PAGE_ROWS];
}
} // namespace fused_score_select

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    auto table = fused_score_select::private_table(args);
    fused_score_select::fill_score(args, table);
    fused_score_select::fill_select(args, table + fused_score_select::TABLE_STRIDE_WORDS / 2);
#pragma unroll
    for (int line = 0; line < 4; ++line)
        dcci(table + line * 8, cache_line_t::SINGLE_CACHE_LINE);
    dsb(DSB_DDR);

    lightning_kernel_entry(table);
#if defined(__DAV_VEC__)
    // score<false> writes each row's 512-column chunks from all 64 AIVs and
    // has no cross-AIV completion signal.  Drain the stores, synchronize all
    // AIVs on an otherwise-unused FFTS flag, and invalidate before select.
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
    dsb(DSB_DDR);
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID7);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID7);
    ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, 0));
    wait_flag_dev(PIPE_S, 0);
    dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
    dsb(DSB_DDR);
    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID7);
    wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID7);
    if (get_sub_block_id(args) == 0)
        lightning_kernel_entry(table + fused_score_select::TABLE_STRIDE_WORDS / 2);
#endif
}
