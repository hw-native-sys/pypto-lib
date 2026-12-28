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
#include "router.hpp"

namespace kimi_moe {
constexpr bool LatentMX = KIMI_LATENT_MX;
constexpr bool SharedMX = KIMI_SHARED_MX;
static_assert(Flash && Ranks == TP && Hidden == FFN);
static_assert(LocalRows * TP * Shard <= RingElements);
static_assert(Width <= TP * 2 * Shard);
} // namespace kimi_moe

// All eight ranks share one TP/EP window. The return region is reused
// in order by the gather, the shared partials and the Top-16 responses.
extern "C" __global__ __aicore__ __mix__(1, 2) void kimi_flash_megamoe(
    __gm__ uint64_t *ctx, __gm__ bfloat16_t *x, __gm__ int *ids, __gm__ float *prob,
    __gm__ uint8_t *ld, __gm__ uint8_t *lds, __gm__ uint8_t *lu, __gm__ uint8_t *lus,
    __gm__ uint8_t *sg, __gm__ uint8_t *sgs, __gm__ uint8_t *sd, __gm__ uint8_t *sds,
    __gm__ uint8_t *gate, __gm__ uint8_t *gs, __gm__ uint8_t *down, __gm__ uint8_t *ds,
    __gm__ float *gamma, __gm__ bfloat16_t *shared, __gm__ bfloat16_t *latent,
    __gm__ uint8_t *expanded, __gm__ uint8_t *factors, __gm__ int *origin, __gm__ int *hist,
    __gm__ int64_t *counts, __gm__ bfloat16_t *scratch, __gm__ bfloat16_t *out,
    int rank, int tokens, float eps, __gm__ bfloat16_t *router, __gm__ float *bias, float scale, int balanced) {
    using namespace kimi_moe;
    int core = get_block_idx(), cores = get_block_num();
    int all = tokens * TP, slots = tokens * Top;
    int head = tokens >= 256 ? 128 : 0;
    // Let Cube consume the first 96 rows per peer during activation of the rest.
    int prefix = tokens >= 320 ? TP * 96 : 0;
    bool pipeline = tokens >= PipelineRows && cores > 1;
    auto mx = reinterpret_cast<Data>(out);
    auto raw = reinterpret_cast<Data>(x);
    auto gathered = shared_window(ctx, rank, tokens);
    auto q = reinterpret_cast<Data>(scratch);
    auto scores = reinterpret_cast<__gm__ float *>(expanded);
#ifdef __DAV_VEC__
    int lane = 2 * core + get_subblockid(), workers = 2 * cores;
    auto source = SharedMX ? mx : raw;
    if constexpr (LatentMX || SharedMX)
        pack_input(x, mx, tokens, lane, workers);
#endif
    // During the first TP gather, Cube scores the BF16 input. Top-16
    // selection on Vector then overlaps the latent down projection.
#ifdef __DAV_CUBE__
    if (router)
        logits(x, router, scores, tokens, tokens);
#else
    rendezvous(ctx, rank, Stage::Acquire);
    exchange<false, false, SharedMX>(ctx, source, rank, tokens, lane, workers, 0, head ? head : tokens, head);
    rendezvous(ctx, rank, Stage::Dispatch);
#endif
    barrier();
#ifdef __DAV_CUBE__
    dense<Width, Latent, LatentMX>(LatentMX ? mx : raw, mx + tokens * Width, ld, lds, latent, tokens);
#else
    if (router)
        select_routes(scores, bias, ids, prob, tokens, lane, workers, score_parts(tokens),
                      scale, balanced ? rank : -1);
#endif
    barrier();
    if (head) {
#ifdef __DAV_CUBE__
        dense<Width, Shard * 2, SharedMX>(gathered, gathered + all * Width, sg, sgs, shared, TP * head);
#else
        exchange<false, false, SharedMX>(ctx, source, rank, tokens, lane, workers, head, tokens - head, head);
        rendezvous(ctx, rank, Stage::Return);
#endif
        barrier();
    }
#ifdef __DAV_CUBE__
    int issued = head * TP;
    dense<Width, Shard * 2, SharedMX>(gathered + issued * Width * (SharedMX ? 1 : 2),
                                    gathered + all * Width + issued * (Width / 32), sg, sgs,
                                    shared + issued * 2 * Shard, all - issued);
#else
    dispatch(ctx, latent, q, q + tokens * Latent, ids, rank, slots, !head);
    converge();
    reorder(ctx, q, q + tokens * Latent, ids, expanded, factors, origin, hist, counts, rank, slots);
#endif
    barrier();
#ifdef __DAV_VEC__
    // The histograms are dead after ordering. Give each active M tile
    // a fresh progress counter without another buffer or kernel launch.
    if (pipeline)
        reset_progress(hist, lane, workers);
    quantize<Shard, true, true, SharedMX>(shared, q, q + all * Shard, prefix ? prefix : all, lane, workers);
#endif
    barrier();
    auto partial = reinterpret_cast<Feature>(gathered);
    int offset = prefix * Shard;
    if (prefix) {
#ifdef __DAV_CUBE__
        dense<Shard, Width, SharedMX>(q, q + all * Shard, sd, sds, partial, prefix);
#else
        quantize<Shard, true, true, SharedMX>(shared + offset * 2, q + offset * (SharedMX ? 1 : 2),
                                              q + all * Shard + offset / 32, all - prefix, lane, workers);
#endif
        barrier();
    }
#ifdef __DAV_CUBE__
    dense<Shard, Width, SharedMX>(q + offset * (SharedMX ? 1 : 2), q + all * Shard + offset / 32,
                                  sd, sds, partial + prefix * Width, all - prefix);
#else
    rendezvous(ctx, rank, Stage::Acquire);
#endif
    barrier();
#ifdef __DAV_VEC__
    rendezvous(ctx, rank, Stage::Dispatch);
    converge();
#endif
    if (pipeline) {
        pipeline_experts(ctx, expanded, factors, gate, gs, down, ds, scratch, out, origin, counts,
                         (__gm__ uint32_t *)hist, rank, tokens, head, 0, core, cores, 0);
    } else {
        // A few pairs read the TP partials while the rest expand the
        // first FP4 projection. All pairs rejoin for the second one.
        int reserved = partition(cores, tokens <= 32 ? 1 : 2);
#ifdef __DAV_VEC__
        if (!reserved || core < reserved)
            pull_reduce(ctx, out, rank, tokens, lane, reserved ? 2 * reserved : workers, head);
        if (core < reserved)
            init_table(reinterpret_cast<Local>(Lut));
#endif
        if (core >= reserved)
            grouped<Latent, 2 * FFN, false, 256>(expanded, factors, gate, gs, scratch, counts,
                                                Experts, core - reserved, cores - reserved);
        barrier();
#ifdef __DAV_VEC__
        int live = ld_dev((Words)(origin + Ranks * slots), 0);
        quantize<FFN, true>(scratch, expanded, factors, live, lane, workers);
        rendezvous(ctx, rank, Stage::Acquire);
#endif
        barrier();
        bool concurrent = tokens >= ReturnThreshold;
        if (concurrent) {
            grouped<FFN, Latent, true>(expanded, factors, down, ds, scratch, counts, Experts, core, cores);
        } else {
            grouped<FFN, Latent, false, 256>(expanded, factors, down, ds, scratch, counts, Experts, core, cores);
            barrier();
        }
#ifdef __DAV_VEC__
        return_experts(ctx, scratch, origin, counts, rank, slots, core, cores, concurrent);
#endif
    }
#ifdef __DAV_VEC__
    rendezvous(ctx, rank, Stage::Dispatch);
    converge();
    fold_norm<LatentMX>(ctx, prob, gamma, expanded, rank, tokens, eps, lane, workers);
#endif
    barrier();
#ifdef __DAV_CUBE__
    dense<Latent, Width, LatentMX>(expanded, expanded + tokens * Latent, lu, lus, shared, tokens);
#endif
    barrier();
#ifdef __DAV_VEC__
    merge(shared, out, tokens, lane, workers);
#endif
    pipe_barrier(PIPE_ALL);
}

extern "C" int flash_mode() {
    return 2 * KIMI_LATENT_MX + KIMI_SHARED_MX;
}

extern "C" int flash_scratch(int tokens, int cores) {
    using namespace kimi_moe;
    return tokens >= PipelineRows && cores > 1 ? RingElements : Ranks * tokens * Top * 2 * FFN;
}

extern "C" void run_flash(void *stream, uint64_t *ctx, bfloat16_t *x, int *ids, float *prob,
                          uint8_t *ld, uint8_t *lds, uint8_t *lu, uint8_t *lus, uint8_t *sg, uint8_t *sgs,
                          uint8_t *sd, uint8_t *sds, uint8_t *w1, uint8_t *s1, uint8_t *w2, uint8_t *s2,
                          float *gamma, bfloat16_t *shared, bfloat16_t *latent, uint8_t *expanded,
                          uint8_t *factors, int *origin, int *hist, int64_t *counts, bfloat16_t *tmp, bfloat16_t *out,
                          int rank, int tokens, int cubes, float eps, bfloat16_t *router, float *bias,
                          float scale, int balanced) {
    kimi_flash_megamoe<<<cubes, nullptr, stream>>>(ctx, x, ids, prob, ld, lds, lu, lus, sg, sgs, sd, sds,
        w1, s1, w2, s2, gamma, shared, latent, expanded, factors, origin, hist, counts, tmp, out, rank, tokens, eps,
        router, bias, scale, balanced);
}
