// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

#include "begin.h"

namespace {
constexpr uint32_t GROUP = 3;
constexpr uint32_t CACHE_ROWS = 7;

// Both rows fit in UB. Score them in parallel and reuse the query load for both dots.
__simd_vf__ inline void score_pair(__ubuf__ float* values, __ubuf__ float* query, __ubuf__ float* output,
                                  __ubuf__ float* stats, float eps) {
    auto mask = asc_create_mask_b32(PAT_ALL);
    vector_float ss0, ss1, dot0, dot1;
    asc_duplicate_scalar(ss0, 0.0f, mask);
    asc_duplicate_scalar(ss1, 0.0f, mask);
    asc_duplicate_scalar(dot0, 0.0f, mask);
    asc_duplicate_scalar(dot1, 0.0f, mask);
    for (uint32_t i = 0; i < D; i += VL) {
        vector_float x, y, q;
        asc_loadalign(x, values + i);
        asc_loadalign(y, values + D + i);
        asc_loadalign(q, query + i);
        asc_mula(ss0, x, x, mask);
        asc_mula(ss1, y, y, mask);
        asc_mula(dot0, x, q, mask);
        asc_mula(dot1, y, q, mask);
    }

    vector_float total0, total1, c0, c1, m, z, a, b;
    asc_reduce_sum(total0, dot0, mask);
    asc_reduce_sum(total1, dot1, mask);
    asc_div(c0, total0, rms(ss0, eps, mask), mask);
    asc_div(c1, total1, rms(ss1, eps, mask), mask);
    asc_max(m, c0, c1, mask);
    asc_exp_sub(a, c0, m, mask);
    asc_exp_sub(b, c1, m, mask);
    asc_add(z, a, b, mask);
    asc_storealign_1st(stats, m);
    asc_storealign_1st(stats + LINE, z);

    vector_float w0, w1;
    asc_duplicate(w0, a, mask);
    asc_duplicate(w1, b, mask);
    for (uint32_t i = 0; i < D; i += VL) {
        vector_float x, y, o;
        asc_loadalign(x, values + i);
        asc_loadalign(y, values + D + i);
        asc_mul(o, x, w0, mask);
        asc_mula(o, y, w1, mask);
        asc_storealign(output + i, o, mask);
    }
}

// Sixteen passes of seven 64-lane vectors cover one hidden row.
__simd_vf__ inline void score_row(__ubuf__ float* value, __ubuf__ float* query, __ubuf__ float* score, float eps) {
    auto mask = asc_create_mask_b32(PAT_ALL);
    static_assert(D % (7 * VL) == 0);
    vector_float ss[7], dot[7];
    #pragma unroll
    for (uint32_t k = 0; k < 7; ++k) {
        asc_duplicate_scalar(ss[k], 0.0f, mask);
        asc_duplicate_scalar(dot[k], 0.0f, mask);
    }
    for (uint32_t i = 0; i < D; i += 7 * VL) {
        #pragma unroll
        for (uint32_t k = 0; k < 7; ++k) {
            vector_float x;
            asc_loadalign(x, value + i + k * VL);
            asc_mula(ss[k], x, x, mask);
            vector_float q;
            asc_loadalign(q, query + i + k * VL);
            asc_mula(dot[k], x, q, mask);
        }
    }
    // Keep the tree explicit. CCEC can drop intermediate sums in an unrolled linear fold.
    asc_add(dot[0], dot[0], dot[1], mask);
    asc_add(ss[0], ss[0], ss[1], mask);
    asc_add(dot[2], dot[2], dot[3], mask);
    asc_add(ss[2], ss[2], ss[3], mask);
    asc_add(dot[4], dot[4], dot[5], mask);
    asc_add(ss[4], ss[4], ss[5], mask);
    asc_add(dot[0], dot[0], dot[2], mask);
    asc_add(ss[0], ss[0], ss[2], mask);
    asc_add(dot[4], dot[4], dot[6], mask);
    asc_add(ss[4], ss[4], ss[6], mask);
    asc_add(dot[0], dot[0], dot[4], mask);
    asc_add(ss[0], ss[0], ss[4], mask);
    vector_float total, c;
    asc_reduce_sum(total, dot[0], mask);
    asc_div(c, total, rms(ss[0], eps, mask), mask);
    asc_storealign_1st(score, c);
}

template <uint32_t Groups, uint32_t Width>
__simd_callee__ inline vector_float fold_pairs(vector_float x, vector_bool mask) {
    vector_int32_t lanes;
    asc_arange(lanes, 0);
    vector_float sum = x;
    #pragma unroll
    for (uint32_t k = 1; k < Groups; ++k) {
        vector_uint32_t index;
        vector_float part;
        asc_add_scalar(index, reinterpret_cast<vector_uint32_t&>(lanes), Width * k, mask);
        asc_gather(part, x, index);
        asc_add(sum, sum, part, mask);
    }
    return sum;
}

// A BF16 rounding change before RMSNorm can affect the whole row.
// Use the FP32 reduction order of the 256-bit Torch CPU reference.
// Interleaving products and squares gives each reduction 32 lanes.
__simd_vf__ inline void score_single_token(__ubuf__ float* value, __ubuf__ float* query,
                                           __ubuf__ float* score, float eps) {
    auto mask = asc_create_mask_b32(PAT_ALL);
    vector_float total;
    asc_duplicate_scalar(total, 0.0f, mask);
    static_assert(D % (8 * VL) == 0);
    for (uint32_t i = 0; i < D; i += 8 * VL) {
        vector_float sum;
        asc_duplicate_scalar(sum, 0.0f, mask);
        #pragma unroll
        for (uint32_t j = 0; j < 8; ++j) {
            vector_float x, q, lo, hi;
            asc_loadalign(x, value + i + j * VL);
            asc_loadalign(q, query + i + j * VL);
            asc_mul(q, x, q, mask);
            asc_mul(x, x, x, mask);
            asc_intlv(lo, hi, q, x);
            asc_add(sum, sum, lo, mask);
            asc_add(sum, sum, hi, mask);
        }
        asc_add(total, total, sum, mask);
    }
    // Fold the four groups of eight pairs, then the eight pairs in order.
    vector_float group = fold_pairs<4, 16>(total, asc_create_mask_b32(PAT_VL16));
    vector_float pair = fold_pairs<8, 2>(group, asc_create_mask_b32(PAT_VL2));
    vector_uint32_t second;
    vector_float ss, width, c;
    asc_duplicate_scalar(second, 1u, mask);
    asc_gather(ss, pair, second);
    asc_duplicate_scalar(width, static_cast<float>(D), mask);
    asc_div(ss, ss, width, mask);
    asc_add_scalar(ss, ss, eps, mask);
    asc_sqrt(ss, ss, mask);
    asc_div(c, pair, ss, mask);
    asc_storealign_1st(score, c);
}

// The entire valid prefix is still in UB. Compute each element of O only once.
template <uint32_t Count>
__simd_vf__ inline void combine_rows(__ubuf__ float* values, __ubuf__ float* scores, __ubuf__ float* output,
                                    __ubuf__ float* stats, uint32_t single_token) {
    auto mask = asc_create_mask_b32(PAT_ALL);
    vector_float w[Count], m, z;
    asc_loadalign_brc(w[0], scores);
    m = w[0];
    #pragma unroll
    for (uint32_t r = 1; r < Count; ++r) {
        asc_loadalign_brc(w[r], scores + r * LINE);
        asc_max(m, m, w[r], mask);
    }
    if (single_token) {
        #pragma unroll
        for (uint32_t r = 0; r < Count; ++r) w[r] = single_token_weight(w[r], m, mask);
        // The short Torch sum folds its tail into the first of four accumulators.
        z = w[0];
        #pragma unroll
        for (uint32_t r = 4; r < Count; ++r) asc_add(z, z, w[r], mask);
        #pragma unroll
        for (uint32_t r = 1; r < (Count < 4 ? Count : 4); ++r) asc_add(z, z, w[r], mask);
    } else {
        asc_duplicate_scalar(z, 0.0f, mask);
        #pragma unroll
        for (uint32_t r = 0; r < Count; ++r) {
            asc_exp_sub(w[r], w[r], m, mask);
            asc_add(z, z, w[r], mask);
        }
    }
    asc_storealign_1st(stats, m);
    asc_storealign_1st(stats + LINE, z);
    // Interleave two independent weighted sums over the original FP32 rows.
    for (uint32_t i = 0; i < D; i += 2 * VL) {
        vector_float a, b, x, y;
        asc_loadalign(x, values + i);
        asc_loadalign(y, values + i + VL);
        asc_mul(a, x, w[0], mask);
        asc_mul(b, y, w[0], mask);
        #pragma unroll
        for (uint32_t r = 1; r < Count; ++r) {
            asc_loadalign(x, values + r * D + i);
            asc_loadalign(y, values + r * D + i + VL);
            asc_mula(a, x, w[r], mask);
            asc_mula(b, y, w[r], mask);
        }
        asc_storealign(output + i, a, mask);
        asc_storealign(output + i + VL, b, mask);
    }
}

// Standalone Prepare returns three tensors. A block keeps the statistics
// beside each numerator so Update can read the row with one transfer.
template <bool InBlock>
__aicore__ inline void store_stats(TaskArgs args, uint64_t pos, __ubuf__ float* stats) {
    if constexpr (InBlock) {
        auto* dst = data<float>(args, 3) + pos * PREPARED_WIDTH + D;
        asc_copy_ub2gm_align(dst, stats, 2, sizeof(float), asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                             sizeof(float), LINE * sizeof(float));
    } else {
        store(data<float>(args, 3) + pos, stats, sizeof(float));
        store(data<float>(args, 4) + pos, stats + LINE, sizeof(float));
    }
}

template <bool InBlock>
__aicore__ inline void store_slot(TaskArgs args, uint64_t pos, __ubuf__ float* output, __ubuf__ float* stats) {
    constexpr uint32_t stride = InBlock ? PREPARED_WIDTH : D;
    store(data<float>(args, InBlock ? 3 : 2) + pos * stride, output, FP);
    store_stats<InBlock>(args, pos, stats);
}

// One worker per output row in slot-major order. Keep the history and reuse the query buffer for O.
template <bool InBlock>
__aicore__ inline void prepare_cached(TaskArgs args, uint32_t pos, uint32_t count, float eps) {
    const uint32_t rows = token_count(args, 0);
    const uint32_t slot = pos / rows;
    const uint32_t row = pos % rows;
    // One 28 KiB query and up to seven 28 KiB history rows, followed by M, Z and one score per row.
    static_assert((CACHE_ROWS + 1) * FP + (STATS + CACHE_ROWS * LINE) * sizeof(float) <= 240 * 1024);
    auto* query = reinterpret_cast<__ubuf__ float*>(0);
    auto* values = reinterpret_cast<__ubuf__ float*>(FP);
    auto* stats = reinterpret_cast<__ubuf__ float*>((CACHE_ROWS + 1) * FP);
    auto* scores = stats + STATS;
    const bool single_token = InBlock && rows == 1;
    load(query, data<float>(args, 1) + slot * D, FP);
    auto* src = data<float>(args, 0) + row * history_capacity(args, 0) * D;
    // MTE2 fills a fresh buffer for each row while V scores previously loaded rows.
    for (uint32_t i = 0; i < count; ++i) {
        load(values + i * D, src + i * D, FP);
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
        if (single_token) {
            score_single_token(values + i * D, query, scores + i * LINE, eps);
        } else {
            score_row(values + i * D, query, scores + i * LINE, eps);
        }
    }
    // Wait for all scores and the last read of the query before overwriting it.
    asc_sync_pipe(PIPE_V);
    auto* output = query;
    if (count == 2) combine_rows<2>(values, scores, output, stats, single_token);
    if (count == 3) combine_rows<3>(values, scores, output, stats, single_token);
    if (count == 4) combine_rows<4>(values, scores, output, stats, single_token);
    if (count == 5) combine_rows<5>(values, scores, output, stats, single_token);
    if (count == 6) combine_rows<6>(values, scores, output, stats, single_token);
    if (count == 7) combine_rows<7>(values, scores, output, stats, single_token);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
    if (InBlock && slot == 0) {
        begin_slot(args, row, output, stats, values);
    } else {
        store_slot<InBlock>(args, pos, output, stats);
    }
}

template <uint32_t Slots, bool InBlock>
__aicore__ inline void prepare_group(TaskArgs args, uint32_t row, uint32_t slot, uint32_t count,
                                     float eps) {
    // Three queries, three accumulators and two alternating history rows.
    static_assert((2 * GROUP + 2) * FP + GROUP * STATS * sizeof(float) <= 240 * 1024);
    auto* queries = reinterpret_cast<__ubuf__ float*>(0);
    auto* output = reinterpret_cast<__ubuf__ float*>(GROUP * FP);
    auto* values = reinterpret_cast<__ubuf__ float*>(2 * GROUP * FP);
    auto* stats = reinterpret_cast<__ubuf__ float*>((2 * GROUP + 2) * FP);
    const uint64_t rows = token_count(args, 0);
    const uint64_t base = static_cast<uint64_t>(row) * history_capacity(args, 0) * D;

    // Finish slot zero in UB after the group has consumed all its queries.
    // Keep the remaining slots at their original indices in the workspace.
    const bool begin = InBlock && slot == 0;
    if (count == 1) {
        // All slots return the original row. A zero source stride broadcasts it while V scores the queries.
        load(values, data<float>(args, 0) + base, FP);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        const uint64_t pos = slot * rows + row;
        constexpr uint32_t stride = InBlock ? PREPARED_WIDTH : D;
        const uint32_t skip = begin ? 1 : 0;
        if (Slots > skip) {
            auto* dst = data<float>(args, InBlock ? 3 : 2) + (pos + skip * rows) * stride;
            asc_copy_ub2gm_align(dst, values, Slots - skip, FP, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                                 rows * (stride * sizeof(float)), 0);
        }
        load(queries, data<float>(args, 1) + slot * D, Slots * FP);
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
        absorb<Slots, /*First=*/true, /*CopyFirst=*/false>(values, queries, output, stats, eps);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        for (uint32_t s = 0; s < Slots; ++s) {
            if (!begin || s != 0) store_stats<InBlock>(args, pos + s * rows, stats + s * STATS);
        }
        if (begin) begin_slot(args, row, values, stats, queries);
        asc_sync_pipe(PIPE_ALL);
        return;
    }

    if (count == 2) {
        // Distinct slot buffers let MTE2, V and MTE3 overlap without overwriting an earlier query or result.
        load(values, data<float>(args, 0) + base, 2 * FP);
        #pragma unroll
        for (uint32_t s = 0; s < Slots; ++s) {
            load(queries + s * D, data<float>(args, 1) + (slot + s) * D, FP);
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
            score_pair(values, queries + s * D, output + s * D, stats + s * STATS, eps);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
            if (!begin || s != 0) {
                store_slot<InBlock>(args, (slot + s) * rows + row, output + s * D, stats + s * STATS);
            }
        }
        if (begin) begin_slot(args, row, output, stats, queries);
        asc_sync_pipe(PIPE_ALL);
        return;
    }

    if (count == 0) {
        empty_history(output, stats);
    } else {
        load(queries, data<float>(args, 1) + slot * D, Slots * FP);
        auto* src = data<float>(args, 0) + base;
        prepare_stream<Slots>(src, values, queries, output, stats, count, eps);
    }
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
    for (uint32_t s = 0; s < Slots; ++s) {
        const uint64_t pos = (slot + s) * rows + row;
        const uint32_t local = count == 0 ? 0 : s;
        if (!begin || s != 0) store_slot<InBlock>(args, pos, output + local * D, stats + local * STATS);
    }
    if (begin) begin_slot(args, row, output, stats, queries);
    asc_sync_pipe(PIPE_ALL);
}

template <bool InBlock>
__aicore__ inline void prepare_rows(TaskArgs args) {
    refresh_task_args(args);
    const auto ctrl = get_ctrl();
    asc_sync_pipe(PIPE_ALL);
    asc_init();
    const uint32_t slots = query_count(args);
    // Both ABIs have five tensors. A block passes gamma, packed rows and
    // the first normalized output in place of the three standalone results.
    constexpr uint32_t valid_arg = 5;
    const uint32_t valid = static_cast<uint32_t>(args[valid_arg]);
    const uint32_t capacity = history_capacity(args, 0);
    const uint32_t count = valid < capacity ? valid : capacity;
    const float eps = __builtin_bit_cast(float, static_cast<uint32_t>(args[valid_arg + 1]));

    const uint64_t pairs = static_cast<uint64_t>(token_count(args, 0)) * slots;
    const uint32_t rank = worker_id(args);
    // All lanes in the block refresh their cache. Only active lanes own token-slot pairs.
    const uint32_t lanes = worker_count(args);
    const uint32_t workers = pairs < lanes ? static_cast<uint32_t>(pairs) : lanes;
    if (rank >= workers) {
        asc_sync();
        set_ctrl(ctrl);
        return;
    }
    // Preserve the cached reduction for single-token inputs on smaller AIV allocations.
    if ((pairs == workers || token_count(args, 0) == 1) && count >= 2 && count <= CACHE_ROWS) {
        for (uint32_t pos = rank; pos < pairs; pos += workers) {
            prepare_cached<InBlock>(args, pos, count, eps);
            // MTE3 reads the same UB span that MTE2 uses for the next query.
            asc_sync_pipe(PIPE_ALL);
        }
    } else if (pairs == static_cast<uint64_t>(workers) * GROUP && slots % GROUP == 0) {
        // Every worker owns one complete group and no group straddles a token.
        const uint32_t groups = slots / GROUP;
        prepare_group<GROUP, InBlock>(args, rank / groups, (rank % groups) * GROUP, count, eps);
    } else {
        // Split the token-major grid evenly. A group never crosses a token boundary.
        uint64_t begin = pairs * rank / workers;
        const uint64_t end = pairs * (rank + 1) / workers;
        while (begin < end) {
            const uint32_t row = begin / slots;
            const uint32_t slot = begin % slots;
            const uint64_t left = end - begin;
            const uint32_t size = left < slots - slot ? left : slots - slot;
            if (size >= 3) {
                prepare_group<3, InBlock>(args, row, slot, count, eps);
                begin += 3;
            } else if (size == 2) {
                prepare_group<2, InBlock>(args, row, slot, count, eps);
                begin += 2;
            } else {
                prepare_group<1, InBlock>(args, row, slot, count, eps);
                ++begin;
            }
        }
    }
    asc_sync();
    set_ctrl(ctrl);
}
}  // namespace
