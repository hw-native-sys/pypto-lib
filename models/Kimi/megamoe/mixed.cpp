// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#include "panels.hpp"
#include "quant.hpp"
#include "routing.hpp"

#include "barrier.hpp"

extern "C" __global__ __aicore__ __mix__(1, 2) void kimi_routed(
    __gm__ uint64_t *ctx, __gm__ bfloat16_t *latent, __gm__ int *ids, __gm__ float *prob,
    __gm__ uint8_t *gate_up, __gm__ uint8_t *scale_a, __gm__ uint8_t *down, __gm__ uint8_t *scale_b,
    __gm__ uint8_t *q, __gm__ uint8_t *qs, __gm__ uint8_t *expanded, __gm__ uint8_t *factors,
    __gm__ int *origin, __gm__ int *histograms, __gm__ int64_t *counts, __gm__ bfloat16_t *intermediate,
    __gm__ bfloat16_t *out, int rank, int tokens, int split) {
    using namespace k31;
    constexpr int D = 3584, FF = 3072;
    int core = get_block_idx(), cores = get_block_num();
    // Relinquishing half of the weight expansion bandwidth only pays
    // once there is enough activation or peer traffic to keep AIV1 busy.
    // All ranks agree on the source length, including when an owner is idle.
    constexpr int ReturnThreshold = KIMI_EP_SIZE == 2 ? 32 : KIMI_EP_SIZE == 4 ? 64 : 112;
    static_assert(ReturnThreshold <= 192);
    const bool wide_columns = tokens < ReturnThreshold && tokens <= 64;
    const bool overlap_activation = tokens >= 192;
    const bool overlap_return = tokens >= ReturnThreshold;
#ifdef __DAV_VEC__
    int lane = 2 * core + get_subblockid();
    int workers = 2 * cores;
    int slots = 16 * tokens;
    dispatch(ctx, latent, q, qs, ids, rank, slots);
    converge();
    reorder(ctx, q, qs, ids, expanded, factors, origin, histograms, counts, rank, slots);
#endif
    barrier();
    if (overlap_activation)
        grouped<D, FF * 2, true>(expanded, factors, gate_up, scale_a, intermediate, counts, 28, core, cores);
    else if (wide_columns)
        grouped<D, FF * 2, false, 256>(expanded, factors, gate_up, scale_a, intermediate, counts, 28, core, cores);
    else
        grouped<D, FF * 2, false>(expanded, factors, gate_up, scale_a, intermediate, counts, 28, core, cores);
    if (!overlap_activation)
        barrier();
#ifdef __DAV_VEC__
    if (overlap_activation) {
        if (get_subblockid() == 1) {
            int first = 0;
            for (int e = 0; e < 28; e += ExpertsPerWave) {
                int size = 0;
                for (int i = e; i < e + ExpertsPerWave && i < 28; ++i)
                    size += ld_dev((__gm__ uint64_t *)(counts + i), 0);
                wait_intra_block(PIPE_S, e / ExpertsPerWave);
                order<PIPE_S, PIPE_MTE2>();
                if (split)
                    quantize<FF, true, true>(intermediate + first * 2 * FF, expanded + first * FF,
                                             factors + first * (FF / 32), size, core, cores);
                else
                    quantize<FF, true, false>(intermediate + first * 2 * FF, expanded + first * FF,
                                             factors + first * (FF / 32), size, core, cores);
                // A 3072-wide row cannot overwrite the next 3584-wide input.
                pipe_barrier(PIPE_ALL);
                // The down projection writes a narrower row than the
                // gate/up row it replaces. It may recycle this prefix.
                if (e + ExpertsPerWave == FirstConsumerGroup || e + ExpertsPerWave == 28)
                    set_intra_block(PIPE_MTE3, e + ExpertsPerWave == FirstConsumerGroup ? 8 : 9);
                first += size;
            }
        }
    } else {
        int live = ld_dev((__gm__ uint32_t *)(origin + World * slots), 0);
        if (split)
            quantize<FF, true, true>(intermediate, expanded, factors, live, lane, workers);
        else
            quantize<FF, true, false>(intermediate, expanded, factors, live, lane, workers);
    }
#endif
    if (!overlap_activation)
        barrier();
    if (overlap_return)
        grouped<FF, D, true>(expanded, factors, down, scale_b, intermediate, counts, 28, core, cores,
                             overlap_activation);
    else if (wide_columns)
        grouped<FF, D, false, 256>(expanded, factors, down, scale_b, intermediate, counts, 28, core, cores);
    else
        grouped<FF, D, false>(expanded, factors, down, scale_b, intermediate, counts, 28, core, cores);
    if (!overlap_return)
        barrier();
#ifdef __DAV_VEC__
    if (overlap_return) {
        if (get_subblockid() == 1) {
            int first = 0;
            for (int e = 0; e < 28; e += ExpertsPerWave) {
                int size = 0;
                for (int i = e; i < e + ExpertsPerWave && i < 28; ++i)
                    size += ld_dev((__gm__ uint64_t *)(counts + i), 0);
                wait_intra_block(PIPE_S, e / ExpertsPerWave);
                order<PIPE_S, PIPE_MTE2>();
                return_range(ctx, (Data)(intermediate + first * D), origin + first, rank, slots, size, core, cores);
                first += size;
            }
        }
        rendezvous(ctx, rank, Stage::Return);
    } else {
        send_back(ctx, (Data)intermediate, origin, rank, slots);
    }
    converge();
    if (wide_columns)
        fold<512>(ctx, prob, out, rank, tokens);
    else
        fold<1792>(ctx, prob, out, rank, tokens);
#endif
    pipe_barrier(PIPE_ALL);
}

extern "C" void run_routed(void *stream, uint64_t *ctx, bfloat16_t *latent, int *ids, float *prob,
                           uint8_t *gate_up, uint8_t *scale_a, uint8_t *down, uint8_t *scale_b,
                           uint8_t *q, uint8_t *qs, uint8_t *expanded, uint8_t *factors, int *origin,
                           int *histograms, int64_t *counts, bfloat16_t *intermediate,
                           bfloat16_t *out, int rank, int tokens, int workers, int split) {
    kimi_routed<<<workers, nullptr, stream>>>(ctx, latent, ids, prob, gate_up, scale_a, down, scale_b,
        q, qs, expanded, factors, origin, histograms, counts, intermediate, out, rank, tokens, split);
}

extern "C" int moe_arity() { return KIMI_EP_SIZE; }
