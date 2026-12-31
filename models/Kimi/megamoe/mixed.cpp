// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#include "barrier.hpp"
#include "pipeline.hpp"

extern "C" __global__ __aicore__ __mix__(1, 2) void kimi_routed(
    __gm__ uint64_t *ctx, __gm__ bfloat16_t *latent, __gm__ int *ids, __gm__ float *prob,
    __gm__ uint8_t *gate_up, __gm__ uint8_t *scale_a, __gm__ uint8_t *down, __gm__ uint8_t *scale_b,
    __gm__ uint8_t *q, __gm__ uint8_t *qs, __gm__ uint8_t *expanded, __gm__ uint8_t *factors,
    __gm__ int *origin, __gm__ int *histograms, __gm__ int64_t *counts, __gm__ bfloat16_t *intermediate,
    __gm__ bfloat16_t *out, int rank, int tokens, int split) {
    using namespace kimi_moe;
    int core = get_block_idx(), cores = get_block_num();
    bool overlap = tokens >= PipelineRows && cores > 1;
    bool transfer = tokens >= ReturnThreshold;
    bool wide = !transfer && tokens <= 64;
#ifdef __DAV_VEC__
    int lane = 2 * core + get_subblockid();
    int workers = 2 * cores;
    int slots = 16 * tokens;
    dispatch(ctx, latent, q, qs, ids, rank, slots);
    converge();
    reorder(ctx, q, qs, ids, expanded, factors, origin, histograms, counts, rank, slots);
#endif
    barrier();
    if (overlap) {
#ifdef __DAV_VEC__
        reset_progress(histograms, lane, workers);
#endif
        barrier();
        pipeline_experts<false>(ctx, expanded, factors, gate_up, scale_a, down, scale_b, intermediate, out,
                                origin, counts, (Progress)histograms, rank, tokens, 0, split, core, cores, 0);
    } else {
        if (wide)
            grouped<Latent, 2 * FFN, false, 256>(expanded, factors, gate_up, scale_a, intermediate, counts,
                                                 Experts, core, cores);
        else
            grouped<Latent, 2 * FFN, false>(expanded, factors, gate_up, scale_a, intermediate, counts,
                                            Experts, core, cores);
        barrier();
#ifdef __DAV_VEC__
        int live = ld_dev((Words)(origin + World * slots), 0);
        if (split)
            quantize<FFN, true, true>(intermediate, expanded, factors, live, lane, workers);
        else
            quantize<FFN, true, false>(intermediate, expanded, factors, live, lane, workers);
#endif
        barrier();
        if (transfer)
            grouped<FFN, Latent, true, 128, ShortTail>(expanded, factors, down, scale_b, intermediate, counts,
                                                      Experts, core, cores);
        else if (wide)
            grouped<FFN, Latent, false, 256>(expanded, factors, down, scale_b, intermediate, counts,
                                             Experts, core, cores);
        else
            grouped<FFN, Latent, false>(expanded, factors, down, scale_b, intermediate, counts, Experts, core, cores);
        if (!transfer)
            barrier();
#ifdef __DAV_VEC__
        return_experts(ctx, intermediate, origin, counts, rank, slots, core, cores, transfer);
#endif
    }
#ifdef __DAV_VEC__
    rendezvous(ctx, rank, Stage::Return);
    converge();
    if (wide)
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
