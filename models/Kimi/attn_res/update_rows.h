// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

// One A5 vector worker owns complete rows of a single Kimi AttnRes slot.
#include "vector_common.h"

namespace {
// Accumulate the next 64 elements of the FP32 residual, its dot product and squared norm.
template <bool AddToPartial>
__simd_callee__ inline void accumulate(__ubuf__ float* p, __ubuf__ bfloat16_t* delta,
                                        __ubuf__ float* query, vector_float& dot, vector_float& squares,
                                        vector_bool mask) {
    vector_float x, q;
    asc_loadalign(q, query);
    if constexpr (AddToPartial) {
        asc_loadalign(x, p);
        asc_add(x, x, widen(delta, mask), mask);
    } else {
        // The final candidate is already the complete BF16 carry.
        x = widen(delta, mask);
    }
    asc_storealign(p, x, mask);
    asc_mula(dot, x, q, mask);
    asc_mula(squares, x, x, mask);
}

template <bool AddToPartial>
__simd_vf__ inline void update_score(__ubuf__ float* p, __ubuf__ bfloat16_t* delta, __ubuf__ float* query,
                                     __ubuf__ float* score, float eps) {
    auto mask = asc_create_mask_b32(PAT_ALL);
    // Keep four independent dot products and square sums, then merge in pairs.
    static_assert(D % (4 * VL) == 0);
    vector_float ss[4], dot[4];
    #pragma unroll
    for (uint32_t k = 0; k < 4; ++k) {
        asc_duplicate_scalar(ss[k], 0.0f, mask);
        asc_duplicate_scalar(dot[k], 0.0f, mask);
    }
    for (uint32_t i = 0; i < D / 4; i += VL) {
        #pragma unroll
        for (uint32_t k = 0; k < 4; ++k) {
            const uint32_t offset = i + k * (D / 4);
            accumulate<AddToPartial>(p + offset, delta + offset, query + offset, dot[k], ss[k], mask);
        }
    }
    asc_add(dot[0], dot[0], dot[1], mask);
    asc_add(ss[0], ss[0], ss[1], mask);
    asc_add(dot[2], dot[2], dot[3], mask);
    asc_add(ss[2], ss[2], ss[3], mask);
    asc_add(dot[0], dot[0], dot[2], mask);
    asc_add(ss[0], ss[0], ss[2], mask);
    vector_float total, c;
    asc_reduce_sum(total, dot[0], mask);
    asc_div(c, total, rms(ss[0], eps, mask), mask);
    asc_storealign_1st(score, c);
}

// Stats occupy separate 32-byte lines for M, Z and the current score.
template <bool SaveMixture>
__simd_vf__ inline void merge_and_normalize(__ubuf__ float* p, __ubuf__ float* numerator, __ubuf__ float* stats,
                                            __ubuf__ bfloat16_t* h, __ubuf__ bfloat16_t* y,
                                            __ubuf__ bfloat16_t* gamma, float eps) {
    auto mask = asc_create_mask_b32(PAT_ALL);
    vector_float m, z, c, shift, a, b;
    asc_loadalign_brc(m, stats);
    asc_loadalign_brc(z, stats + 8);
    asc_loadalign_brc(c, stats + 16);
    asc_max(shift, m, c, mask);
    asc_exp_sub(a, m, shift, mask);
    asc_exp_sub(b, c, shift, mask);
    asc_mul(z, z, a, mask);
    asc_add(z, z, b, mask);
    vector_float ss0, ss1;
    asc_duplicate_scalar(ss0, 0.0f, mask);
    asc_duplicate_scalar(ss1, 0.0f, mask);

    // Issue independent loads and divisions for four vectors at a time.
    // Keep direct division and two square sums to preserve BF16 rounding.
    constexpr uint32_t vectors = 4;
    static_assert(D % (vectors * VL) == 0);
    for (uint32_t i = 0; i < D; i += vectors * VL) {
        vector_float x[vectors], o[vectors];
        vector_bfloat16_t rounded[vectors];
        #pragma unroll
        for (uint32_t j = 0; j < vectors; ++j) {
            const uint32_t pos = i + j * VL;
            asc_loadalign(x[j], p + pos);
            asc_loadalign(o[j], numerator + pos);
        }
        #pragma unroll
        for (uint32_t j = 0; j < vectors; ++j) {
            asc_mul(x[j], x[j], b, mask);
            asc_mula(x[j], o[j], a, mask);
        }
        #pragma unroll
        for (uint32_t j = 0; j < vectors; ++j) {
            asc_div(x[j], x[j], z, mask);
        }
        #pragma unroll
        for (uint32_t j = 0; j < vectors; ++j) {
            asc_float2bfloat16_rn(rounded[j], x[j], mask);
            asc_bfloat162float(x[j], rounded[j], mask);
            // Output exports BF16 h. Update reuses the consumed UB numerator
            // for the widened result so RMSNorm can load it without another cast.
            if constexpr (SaveMixture) {
                store_bf16(h + i + j * VL, rounded[j], mask);
            } else {
                asc_storealign(numerator + i + j * VL, x[j], mask);
            }
        }
        #pragma unroll
        for (uint32_t j = 0; j < vectors; j += 2) {
            asc_mula(ss0, x[j], x[j], mask);
            asc_mula(ss1, x[j + 1], x[j + 1], mask);
        }
    }
    if constexpr (SaveMixture) {
        normalize(h, y, gamma, ss0, ss1, eps, mask);
    } else {
        normalize(numerator, y, gamma, ss0, ss1, eps, mask);
    }
}

template <bool InBlock>
__aicore__ inline void update_rows(__gm__ int64_t* args) {
    const uint32_t rows = reinterpret_cast<__gm__ Tensor*>(args[0])->shapes[0];
    const float score_eps = __builtin_bit_cast(float, static_cast<uint32_t>(args[8]));
    const float norm_eps = __builtin_bit_cast(float, static_cast<uint32_t>(args[9]));
    const uint64_t ctrl = get_ctrl();
    asc_sync_pipe(PIPE_ALL);
    asc_init();

    auto* query = reinterpret_cast<__ubuf__ float*>(0);
    auto* gamma = reinterpret_cast<__ubuf__ bfloat16_t*>(FP);
    constexpr uint32_t row_bytes = 2 * FP + BF + 96;
    static_assert(FP + BF + 2 * row_bytes <= 240 * 1024);
    asc_copy_gm2ub_align(query, data<float>(args, 1), FP);

    // Prepare has already refreshed the block's tensor descriptors. Resolve the
    // row bases while the query is in flight. Standalone Update refreshes its
    // own cache and loads these descriptors as each transfer is issued.
    auto* partial_base = InBlock ? data<float>(args, 6) : nullptr;
    auto* delta_base = InBlock ? data<bfloat16_t>(args, 0) : nullptr;
    auto* numerator_base = InBlock ? data<float>(args, 2) : nullptr;
    const uint32_t first = get_block_idx(args);

    // Start the first residual and delta transfers before setting up the row loop.
    // The single-burst overloads take byte counts and need no stride descriptors.
    if (first < rows) {
        const uint32_t base = FP + BF;
        auto* p = reinterpret_cast<__ubuf__ float*>(base);
        auto* h = reinterpret_cast<__ubuf__ bfloat16_t*>(base + FP);
        const uint64_t offset = static_cast<uint64_t>(first) * D;
        auto* partial = (InBlock ? partial_base : data<float>(args, 6)) + offset;
        asc_copy_gm2ub_align(p, partial, FP);
        asc_copy_gm2ub_align(h, (InBlock ? delta_base : data<bfloat16_t>(args, 0)) + offset, BF);
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }
    const uint32_t step = get_block_num(args);
    uint32_t tile = 0;
    for (uint32_t row = first; row < rows; row += step, ++tile) {
        const auto slot = static_cast<event_t>(tile & 1);
        const uint32_t base = FP + BF + (tile & 1) * row_bytes;
        auto* p = reinterpret_cast<__ubuf__ float*>(base);
        auto* h = reinterpret_cast<__ubuf__ bfloat16_t*>(base + FP);
        auto* numerator = reinterpret_cast<__ubuf__ float*>(base + FP + BF);
        auto* stats = reinterpret_cast<__ubuf__ float*>(base + 2 * FP + BF);
        const uint64_t offset = static_cast<uint64_t>(row) * D;
        auto* partial = (InBlock ? partial_base : data<float>(args, 6)) + offset;
        // The first row has already queued event 0. Reuse each buffer only
        // after MTE3 has written both outputs for its previous row.
        if (tile != 0) {
            if (tile >= 2) asc_sync_wait(PIPE_MTE3, PIPE_MTE2, slot);
            asc_copy_gm2ub_align(p, partial, FP);
            asc_copy_gm2ub_align(h, (InBlock ? delta_base : data<bfloat16_t>(args, 0)) + offset, BF);
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
        update_score<true>(p, h, query, stats + 16, score_eps);

        // MTE3 and the merge both read p. No GM round trip for the mixed h.
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_copy_ub2gm_align(partial, p, FP);
        if (tile == 0) asc_copy_gm2ub_align(gamma, data<bfloat16_t>(args, 5), BF);
        asc_copy_gm2ub_align(numerator, (InBlock ? numerator_base : data<float>(args, 2)) + offset, FP);
        asc_copy_gm2ub_align(stats, data<float>(args, 3) + row, sizeof(float));
        asc_copy_gm2ub_align(stats + 8, data<float>(args, 4) + row, sizeof(float));
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID1);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID1);
        asc_sync_pipe(PIPE_V);
        merge_and_normalize</*SaveMixture=*/false>(p, numerator, stats, h, h, gamma, norm_eps);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID1);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID1);
        asc_copy_ub2gm_align(data<bfloat16_t>(args, 7) + offset, h, BF);
        if (row + 2 * step < rows) asc_sync_notify(PIPE_MTE3, PIPE_MTE2, slot);
    }
    // asc_sync drains all pipelines before restoring the caller's control register.
    asc_sync();
    set_ctrl(ctrl);
}
}  // namespace
