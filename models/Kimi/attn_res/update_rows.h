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
template <bool AddToPartial, bool RoundProduct>
__simd_callee__ inline void accumulate(__ubuf__ float* p, __ubuf__ bfloat16_t* delta,
                                        __ubuf__ float* query, vector_float& dot, vector_float& squares,
                                        vector_bool mask) {
    vector_float x, q;
    asc_loadalign(q, query);
    if constexpr (AddToPartial) {
        asc_loadalign(x, p);
        asc_add(x, x, widen(delta, mask), mask);
    } else {
        // The first delta or the final carry already gives the whole candidate.
        x = widen(delta, mask);
    }
    asc_storealign(p, x, mask);
    if constexpr (RoundProduct) {
        // Match the FP32 product rounding in golden_update before summing the score.
        asc_mul(q, x, q, mask);
        asc_add(dot, dot, q, mask);
    } else {
        asc_mula(dot, x, q, mask);
    }
    asc_mula(squares, x, x, mask);
}

template <bool AddToPartial, bool RoundProduct = false, bool SingleToken = false>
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
            // For one token, distribute adjacent vectors across the four accumulators.
            const uint32_t offset = SingleToken ? 4 * i + k * VL : i + k * (D / 4);
            accumulate<AddToPartial, RoundProduct>(p + offset, delta + offset, query + offset, dot[k], ss[k], mask);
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

// In a block, Z follows M immediately. Standalone loads put Z on the next UB line.
// The current score has its own line at stats + 16.
template <bool SaveMixture, uint32_t SumOffset = 8, bool DeferNorm = false, bool SingleToken = false>
__simd_vf__ inline void merge_and_normalize(__ubuf__ float* p, __ubuf__ float* numerator, __ubuf__ float* stats,
                                            __ubuf__ bfloat16_t* h, __ubuf__ bfloat16_t* y,
                                            __ubuf__ bfloat16_t* gamma, float eps) {
    auto mask = asc_create_mask_b32(PAT_ALL);
    vector_float m, z, c, shift, a, b;
    asc_loadalign_brc(m, stats);
    asc_loadalign_brc(z, stats + SumOffset);
    asc_loadalign_brc(c, stats + 16);
    asc_max(shift, m, c, mask);
    if constexpr (SingleToken) {
        a = single_token_weight(m, shift, mask);
        b = single_token_weight(c, shift, mask);
    } else {
        asc_exp_sub(a, m, shift, mask);
        asc_exp_sub(b, c, shift, mask);
    }
    asc_mul(z, z, a, mask);
    asc_add(z, z, b, mask);
    // Every element has the same denominator. Refine the estimate of
    // 1/z once and keep its remaining correction in a second vector.
    vector_float inv, low;
    if constexpr (SingleToken) {
        vector_float one, neg_z;
        asc_duplicate_scalar(one, 1.0f, mask);
        asc_div(inv, one, z, mask);
        asc_neg(neg_z, z, mask);
        vector_float residual = one;
        asc_mula(residual, inv, neg_z, mask);
        asc_mula(inv, residual, inv, mask);
        low = one;
        asc_mula(low, inv, neg_z, mask);
        asc_mul(low, low, inv, mask);
        // Scale both components by 2^32 so a tiny low product retains
        // its precision. Undo the scale before the BF16 conversion.
        asc_mul_scalar(low, low, 0x1p32f, mask);
        asc_mul_scalar(inv, inv, 0x1p32f, mask);
    }
    vector_float ss0, ss1;
    asc_duplicate_scalar(ss0, 0.0f, mask);
    asc_duplicate_scalar(ss1, 0.0f, mask);

    // Two vectors keep the corrected quotient loop small and preserve the
    // even and odd square sums. Use four to overlap independent divisions.
    constexpr uint32_t vectors = SingleToken ? 2 : 4;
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
            if constexpr (SingleToken) {
                // Form the small term first. Add the main product in
                // a single FMA before rounding the mixture to BF16.
                vector_float q;
                asc_mul(q, x[j], low, mask);
                asc_mula(q, x[j], inv, mask);
                asc_mul_scalar(x[j], q, 0x1p-32f, mask);
            } else {
                asc_div(x[j], x[j], z, mask);
            }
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
    if constexpr (DeferNorm) {
        // The merge has consumed the score. Reuse its UB line for the inverse RMS.
        static_assert(!SaveMixture);
        asc_storealign_1st(stats + 16, inverse_rms(ss0, ss1, eps, mask));
    } else if constexpr (SaveMixture) {
        normalize(h, y, gamma, ss0, ss1, eps, mask);
    } else {
        normalize<SingleToken>(numerator, y, gamma, ss0, ss1, eps, mask);
    }
}

__simd_vf__ inline void finish_norm(__ubuf__ float* h, __ubuf__ bfloat16_t* y, __ubuf__ bfloat16_t* gamma,
                                    __ubuf__ float* inv) {
    auto mask = asc_create_mask_b32(PAT_ALL);
    vector_float scale;
    asc_loadalign_brc(scale, inv);
    scale_mixture(h, y, gamma, scale, mask);
}

// Delta and the prepared numerator are consumed once. For large inputs,
// avoid allocating new L2 lines for them and keep the partial cacheable.
enum class RowSchedule { Single, Strided, Streaming };

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510 && !defined(KIMI_DIRECT_LAUNCH)
constexpr bool A5_GRAPH = true;
#else
constexpr bool A5_GRAPH = false;
#endif

template <RowSchedule Schedule, typename T>
__aicore__ inline void load_input(__ubuf__ T* dst, __gm__ T* src, uint32_t bytes) {
    if constexpr (Schedule == RowSchedule::Streaming) {
        asc_copy_gm2ub_align(dst, src, 1, bytes, 0, 0, false, asc_load_l2_cache_mode::NOTALLOC_KEEP, 0, 0);
    } else {
        asc_copy_gm2ub_align(dst, src, bytes);
    }
}

template <bool InBlock, RowSchedule Schedule, bool Initialize>
__aicore__ inline void update_range(TaskArgs args, uint32_t total) {
    auto* query = reinterpret_cast<__ubuf__ float*>(0);
    auto* gamma = reinterpret_cast<__ubuf__ bfloat16_t*>(FP);
    // The block launches exactly min(rows, available AIVs) workers. In the
    // single-row schedule every lane owns exactly one row. The loop exits
    // after its store, so it needs no lane guard or second worker-count read.
    constexpr bool single_block_row = InBlock && Schedule == RowSchedule::Single;
    // Offset the block's row buffers from the shared weights by one FP32 vector.
    constexpr uint32_t row_start = FP + BF + (InBlock ? VL * sizeof(float) : 0);
    constexpr uint32_t row_bytes = 2 * FP + BF + 96;
    static_assert(row_start + 2 * row_bytes <= 240 * 1024);

    // Prepare has already refreshed the block's tensor descriptors. Resolve the
    // row bases while the query is in flight. Standalone Update refreshes its
    // own cache and loads these descriptors as each transfer is issued.
    constexpr int gamma_arg = InBlock ? 3 : 5;
    constexpr int partial_arg = gamma_arg + 1;
    auto* partial_base = InBlock ? data<float>(args, partial_arg) : nullptr;
    auto* delta_base = InBlock ? data<bfloat16_t>(args, 0) : nullptr;
    auto* prepared = InBlock ? data<float>(args, 2) : nullptr;
    const uint32_t lane = worker_id(args);
    uint32_t first = lane;
    uint32_t rows = total;
    uint32_t step = single_block_row ? total : worker_count(args);
    if constexpr (Schedule == RowSchedule::Streaming) {
        // Assign consecutive rows and distribute the remainder over the first lanes.
        const uint32_t per_worker = total / step;
        const uint32_t extra = total - step * per_worker;
        first = lane * per_worker + (lane < extra ? lane : extra);
        rows = first + per_worker + (lane < extra);
        step = 1;
    }

    // Slot one initializes p directly from the first BF16 delta. Subsequent
    // slots and standalone Update load the running FP32 residual as well.
    // Event 0 protects score inputs. In the split path, event 1 releases
    // the merge as soon as history arrives and event 2 protects gamma.
    constexpr bool regular_update = InBlock && !Initialize;
    constexpr bool can_split = A5_GRAPH && regular_update && single_block_row;
    // For one token the extra vector function costs more than the overlap saves.
    const bool split = can_split && total > 1;
    const bool single_token = InBlock && single_block_row && total == 1;
    if (single_block_row || first < rows) {
        const uint32_t base = row_start;
        auto* p = reinterpret_cast<__ubuf__ float*>(base);
        auto* h = reinterpret_cast<__ubuf__ bfloat16_t*>(base + FP);
        const uint64_t offset = static_cast<uint64_t>(first) * D;
        auto* partial = (InBlock ? partial_base : data<float>(args, partial_arg)) + offset;
        // Stagger partial and delta reads across workers on short batches.
        // A5 measurements favor a uniform order again at 32 rows.
        constexpr uint32_t stagger_limit = 24;
        if (can_split && total <= stagger_limit && (lane & 1)) {
            load_input<Schedule>(h, delta_base + offset, BF);
            asc_copy_gm2ub_align(p, partial, FP);
        } else {
            if constexpr (!Initialize) asc_copy_gm2ub_align(p, partial, FP);
            load_input<Schedule>(h, (InBlock ? delta_base : data<bfloat16_t>(args, 0)) + offset, BF);
        }
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);

        // On a single-token graph, gamma comes first and event 1 covers both
        // reads. Direct launches retain their original lane-dependent order.
        const bool history_first = single_block_row && (Initialize || (A5_GRAPH ? split : lane >= 2));
        if (single_block_row && !history_first) asc_copy_gm2ub_align(gamma, data<bfloat16_t>(args, gamma_arg), BF);
        if constexpr (single_block_row) {
            auto* numerator = reinterpret_cast<__ubuf__ float*>(base + FP + BF);
            const uint64_t start = static_cast<uint64_t>(first) * PREPARED_WIDTH;
            load_input<Schedule>(numerator, prepared + start, PREPARED_BYTES);
            if constexpr (can_split) asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID1);
        }
        if (!single_block_row || history_first) {
            asc_copy_gm2ub_align(gamma, data<bfloat16_t>(args, gamma_arg), BF);
            if constexpr (can_split) asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID2);
        }
    }

    // Fetch the epsilons while the first row is in flight.
    const float score_eps = __builtin_bit_cast(float, static_cast<uint32_t>(args[gamma_arg + 3]));
    const float norm_eps = __builtin_bit_cast(float, static_cast<uint32_t>(args[gamma_arg + 4]));
    uint32_t tile = 0;
    for (uint32_t row = first; single_block_row || row < rows; row += step, ++tile) {
        const auto slot = static_cast<event_t>(tile & 1);
        const uint32_t base = row_start + (tile & 1) * row_bytes;
        auto* p = reinterpret_cast<__ubuf__ float*>(base);
        auto* h = reinterpret_cast<__ubuf__ bfloat16_t*>(base + FP);
        auto* numerator = reinterpret_cast<__ubuf__ float*>(base + FP + BF);
        auto* stats = reinterpret_cast<__ubuf__ float*>(base + 2 * FP + BF);
        const uint64_t offset = static_cast<uint64_t>(row) * D;
        auto* partial = (InBlock ? partial_base : data<float>(args, partial_arg)) + offset;
        // The first row has already queued event 0. Reuse each buffer only
        // after MTE3 has written both outputs for its previous row.
        if (tile != 0) {
            if (tile >= 2) asc_sync_wait(PIPE_MTE3, PIPE_MTE2, slot);
            if constexpr (!Initialize) asc_copy_gm2ub_align(p, partial, FP);
            load_input<Schedule>(h, (InBlock ? delta_base : data<bfloat16_t>(args, 0)) + offset, BF);
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
        if (single_token) {
            update_score<!Initialize, regular_update, /*SingleToken=*/true>(p, h, query, stats + 16, score_eps);
        } else {
            update_score<!Initialize, regular_update>(p, h, query, stats + 16, score_eps);
        }

        // MTE3 and the merge both read p. No GM round trip for the mixed h.
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_copy_ub2gm_align(partial, p, FP);
        if constexpr (InBlock && !single_block_row) {
            const uint64_t start = static_cast<uint64_t>(row) * PREPARED_WIDTH;
            load_input<Schedule>(numerator, prepared + start, PREPARED_BYTES);
        } else if constexpr (!InBlock) {
            load_input<Schedule>(numerator, data<float>(args, 2) + offset, FP);
            asc_copy_gm2ub_align(stats, data<float>(args, 3) + row, sizeof(float));
            asc_copy_gm2ub_align(stats + 8, data<float>(args, 4) + row, sizeof(float));
        }
        if constexpr (!can_split) asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID1);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID1);
        asc_sync_pipe(PIPE_V);
        if (split) {
            merge_and_normalize</*SaveMixture=*/false, 1, /*DeferNorm=*/true>(
                p, numerator, stats, h, h, gamma, norm_eps);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID2);
            asc_sync_pipe(PIPE_V);
            finish_norm(numerator, h, gamma, stats + 16);
        } else if (single_token) {
            merge_and_normalize<false, 1, /*DeferNorm=*/false, /*SingleToken=*/true>(
                p, numerator, stats, h, h, gamma, norm_eps);
        } else {
            merge_and_normalize</*SaveMixture=*/false, InBlock ? 1 : 8>(p, numerator, stats, h, h, gamma, norm_eps);
        }
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID1);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID1);
        asc_copy_ub2gm_align(data<bfloat16_t>(args, gamma_arg + 2) + offset, h, BF);
        if constexpr (Schedule == RowSchedule::Single) break;
        if (row + 2 * step < rows) asc_sync_notify(PIPE_MTE3, PIPE_MTE2, slot);
    }
}

template <bool InBlock, bool Initialize = false, bool SingleToken = false>
__aicore__ inline void update_rows(TaskArgs args) {
    // The A5 graph executor calls init_incore_registers before dispatch.
    // Regular Update leaves CTRL unchanged and keeps both pipe barriers.
    constexpr bool use_graph_setup = A5_GRAPH && InBlock && !Initialize;
    const uint64_t ctrl = use_graph_setup ? 0 : get_ctrl();
    asc_sync_pipe(PIPE_ALL);
    if constexpr (!use_graph_setup) asc_init();

    // Prefetch the query and partial descriptors after refreshing standalone task metadata.
    if constexpr (!InBlock) {
        dc_preload(reinterpret_cast<__gm__ uint64_t*>(args[1]), 0);
        dc_preload(reinterpret_cast<__gm__ uint64_t*>(args[6]), 0);
    }
    const uint32_t total = token_count(args, 0);
    auto* query = reinterpret_cast<__ubuf__ float*>(0);
    asc_copy_gm2ub_align(query, data<float>(args, 1), FP);

    // At D=7168 the two read-only inputs, partial and y total 168 MiB at 2048 rows.
    // A5 measurements favor streaming at this size and normal allocation at 1536 rows.
    constexpr uint32_t stream_rows = 2048;
    // Favor the one-row case in the block without changing standalone scheduling.
    const bool single = total <= worker_count(args);
    if constexpr (SingleToken) {
        // The direct launch already checked the row count on the host.
        static_assert(InBlock && !Initialize);
        update_range<InBlock, RowSchedule::Single, Initialize>(args, 1);
    } else if (InBlock ? __builtin_expect(single, true) : single) {
        update_range<InBlock, RowSchedule::Single, Initialize>(args, total);
    } else if (total >= stream_rows) {
        update_range<InBlock, RowSchedule::Streaming, Initialize>(args, total);
    } else {
        update_range<InBlock, RowSchedule::Strided, Initialize>(args, total);
    }

    asc_sync();
    if constexpr (!use_graph_setup) set_ctrl(ctrl);
}
}  // namespace
