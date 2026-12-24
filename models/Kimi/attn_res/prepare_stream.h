// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

#include "vector_common.h"

namespace {
constexpr uint32_t LINE = 32 / sizeof(float);
constexpr uint32_t STATS = 2 * LINE;

// One score and exponential sum per slot, on separate 32-byte lines.
template <bool First>
__simd_callee__ inline void merge_stats(__ubuf__ float* stats, vector_float dot, vector_float norm,
                                         vector_float& old_weight, vector_float& new_weight, vector_bool mask) {
    vector_float total, score, z;
    asc_reduce_sum(total, dot, mask);
    asc_div(score, total, norm, mask);
    if constexpr (First) {
        asc_duplicate_scalar(z, 1.0f, mask);
        asc_storealign_1st(stats, score);
    } else {
        vector_float m, c, shift;
        asc_loadalign_brc(m, stats);
        asc_loadalign_brc(z, stats + LINE);
        asc_duplicate(c, score, mask);
        asc_max(shift, m, c, mask);
        asc_exp_sub(old_weight, m, shift, mask);
        asc_exp_sub(new_weight, c, shift, mask);
        asc_mul(z, z, old_weight, mask);
        asc_add(z, z, new_weight, mask);
        asc_storealign_1st(stats, shift);
    }
    asc_storealign_1st(stats + LINE, z);
}

__simd_callee__ inline void add_dot(__ubuf__ float* query, vector_float x, vector_float& dot, vector_bool mask) {
    vector_float q;
    asc_loadalign(q, query);
    // Match the FP32 product in golden_prepare. Fusing this multiply can
    // move a mixture across a BF16 rounding boundary before RMSNorm.
    asc_mul(q, x, q, mask);
    asc_add(dot, dot, q, mask);
}

__simd_callee__ inline void merge_value(__ubuf__ float* dst, vector_float x, vector_float a, vector_float b,
                                        vector_bool mask) {
    vector_float old;
    asc_loadalign(old, dst);
    asc_mul(old, old, a, mask);
    asc_mula(old, x, b, mask);
    asc_storealign(dst, old, mask);
}

// A balanced tree bounds the length of each dependent sequence of FP32 additions.
__simd_callee__ inline vector_float reduce_group(vector_float a, vector_float b, vector_float c, vector_float d,
                                                 vector_bool mask) {
    asc_add(a, a, b, mask);
    asc_add(c, c, d, mask);
    asc_add(a, a, c, mask);
    return a;
}

// All slots in a group share this history vector and its RMS.
// With just one history row MTE3 writes it directly, so the initial UB copy can be skipped.
template <uint32_t Slots, bool First, bool CopyFirst = true>
__simd_vf__ inline void absorb(__ubuf__ float* value, __ubuf__ float* queries, __ubuf__ float* output,
                               __ubuf__ float* stats, float eps) {
    auto mask = asc_create_mask_b32(PAT_ALL);
    // Four independent accumulators shorten the dot product and squared norm reductions.
    static_assert(D % (4 * VL) == 0);
    vector_float ss[4], d0[4], d1[4], d2[4];
    #pragma unroll
    for (uint32_t k = 0; k < 4; ++k) {
        asc_duplicate_scalar(ss[k], 0.0f, mask);
        asc_duplicate_scalar(d0[k], 0.0f, mask);
        if constexpr (Slots >= 2) asc_duplicate_scalar(d1[k], 0.0f, mask);
        if constexpr (Slots >= 3) asc_duplicate_scalar(d2[k], 0.0f, mask);
    }
    for (uint32_t i = 0; i < D; i += 4 * VL) {
        #pragma unroll
        for (uint32_t k = 0; k < 4; ++k) {
            const uint32_t offset = i + k * VL;
            vector_float x;
            asc_loadalign(x, value + offset);
            asc_mula(ss[k], x, x, mask);
            add_dot(queries + offset, x, d0[k], mask);
            if constexpr (Slots >= 2) add_dot(queries + D + offset, x, d1[k], mask);
            if constexpr (Slots >= 3) add_dot(queries + 2 * D + offset, x, d2[k], mask);
            if constexpr (First && CopyFirst) {
                asc_storealign(output + offset, x, mask);
                if constexpr (Slots >= 2) asc_storealign(output + D + offset, x, mask);
                if constexpr (Slots >= 3) asc_storealign(output + 2 * D + offset, x, mask);
            }
        }
    }
    ss[0] = reduce_group(ss[0], ss[1], ss[2], ss[3], mask);
    d0[0] = reduce_group(d0[0], d0[1], d0[2], d0[3], mask);
    if constexpr (Slots >= 2) d1[0] = reduce_group(d1[0], d1[1], d1[2], d1[3], mask);
    if constexpr (Slots >= 3) d2[0] = reduce_group(d2[0], d2[1], d2[2], d2[3], mask);
    auto norm = rms(ss[0], eps, mask);
    vector_float a0, a1, a2, b0, b1, b2;
    merge_stats<First>(stats, d0[0], norm, a0, b0, mask);
    if constexpr (Slots >= 2) merge_stats<First>(stats + STATS, d1[0], norm, a1, b1, mask);
    if constexpr (Slots >= 3) merge_stats<First>(stats + 2 * STATS, d2[0], norm, a2, b2, mask);
    if constexpr (!First) {
        #pragma unroll 2
        for (uint32_t i = 0; i < D; i += VL) {
            vector_float x;
            asc_loadalign(x, value + i);
            merge_value(output + i, x, a0, b0, mask);
            if constexpr (Slots >= 2) merge_value(output + D + i, x, a1, b1, mask);
            if constexpr (Slots >= 3) merge_value(output + 2 * D + i, x, a2, b2, mask);
        }
    }
}

__simd_vf__ inline void empty_history(__ubuf__ float* output, __ubuf__ float* stats) {
    auto mask = asc_create_mask_b32(PAT_ALL);
    vector_float x;
    asc_duplicate_scalar(x, 0.0f, mask);
    for (uint32_t i = 0; i < D; i += VL) asc_storealign(output + i, x, mask);
    asc_duplicate_scalar(x, -3.4028234663852886e38f, mask);
    asc_storealign_1st(stats, x);
    asc_duplicate_scalar(x, 1.0f, mask);
    asc_storealign_1st(stats + LINE, x);
}

// Stream history through two value buffers. The caller owns the query, numerator and stats.
template <uint32_t Slots>
__aicore__ inline void prepare_stream(__gm__ float* src, __ubuf__ float* values, __ubuf__ float* queries,
                                       __ubuf__ float* output, __ubuf__ float* stats, uint32_t count, float eps) {
    for (uint32_t block = 0; block < count; ++block) {
        const auto id = static_cast<event_t>(block & 1);
        auto* value = values + (block & 1) * D;
        if (block >= 2) asc_sync_wait(PIPE_V, PIPE_MTE2, id);
        load(value, src + block * D, FP);
        asc_sync_notify(PIPE_MTE2, PIPE_V, id);
        asc_sync_wait(PIPE_MTE2, PIPE_V, id);
        if (block == 0) {
            absorb<Slots, true>(value, queries, output, stats, eps);
        } else {
            asc_sync_pipe(PIPE_V);
            absorb<Slots, false>(value, queries, output, stats, eps);
        }
        if (block + 2 < count) asc_sync_notify(PIPE_V, PIPE_MTE2, id);
    }
}
}  // namespace
