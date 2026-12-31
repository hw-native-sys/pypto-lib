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

#ifdef __DAV_VEC__
// Read the same strided rows that this lane just wrote in select_routes.
// The caller's IDs stay logical. Only the dispatch descriptors use physical slots.
__aicore__ inline void place_experts(__gm__ int *ids, __gm__ int *table, __gm__ int *physical,
                                    int tokens, int lane, int workers) {
    if (lane >= tokens)
        return;
    constexpr int TileBytes = Top * sizeof(int);
    constexpr int TableBytes = Routes * sizeof(int);
    constexpr int InputBytes = LocalRows * TileBytes;
    static_assert(TableBytes + 2 * InputBytes <= 192 * 1024);
    auto lookup = reinterpret_cast<Indices>(0);
    auto src = reinterpret_cast<Indices>(TableBytes);
    auto dst = reinterpret_cast<Indices>(TableBytes + InputBytes);
    int rows = (tokens - 1 - lane) / workers + 1;
    read_rows((Buffer)lookup, (Bytes)table, 1, TableBytes, 0);
    read_rows((Buffer)src, (Bytes)(ids + lane * Top), rows, TileBytes, workers * TileBytes);
    order<PIPE_MTE2, PIPE_V>();
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        vector_u32 zero, bad;
        vbr(zero, 0u);
        vbr(bad, ~0u);
        for (uint16_t i = 0; i < static_cast<uint16_t>((rows * Top + 63) / 64); ++i) {
            vector_u32 logical, slot;
            vector_bool valid;
            vlds(logical, src, i * 64, NORM);
            vcmps_lt(valid, logical, (uint32_t)Routes, all);
            vsel(logical, logical, zero, valid);
            vgather2(slot, lookup, logical, all);
            vsel(slot, slot, bad, valid);
            vsts(slot, dst, i * 64, NORM_B32, all);
        }
    }
    order<PIPE_V, PIPE_MTE3>();
    write_rows((Bytes)(physical + lane * Top), (Buffer)dst, rows, TileBytes, workers * TileBytes);
}
#endif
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
    int rank, int tokens, float eps, __gm__ bfloat16_t *router, __gm__ float *bias, float scale, int balanced,
    __gm__ int *placement) {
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
        pack_input<4>(x, mx, tokens, lane, workers);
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
    // reorder reads all local IDs before its histogram fence and only then writes origin.
    if (placement) {
        place_experts(ids, placement, origin, tokens, lane, workers);
        ids = origin;
    }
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
    // Keep local dispatch packets separate until every reorder reader retires.
    static_assert(LocalRows * (TP * Shard * 2 + Latent + Latent / 32) <= 2 * RingElements);
    auto packets = prefix ? q + all * Shard * 2 : q;
    // A split gather has already used the second notification.
    dispatch(ctx, latent, packets, packets + tokens * Latent, ids, rank, slots, !head);
    converge();
    reorder(ctx, packets, packets + tokens * Latent, ids, expanded, factors, origin, hist, counts, rank, slots);
    pipe_barrier(PIPE_ALL);
#endif
    // A nonzero prefix was already published before the second Gate/Up projection.
    if (!prefix)
        barrier();
#ifdef __DAV_VEC__
    quantize<Shard, true, true, SharedMX>(shared, q, q + all * Shard, prefix ? prefix : all, lane, workers);
#endif
    barrier();
    // Each core scans all 72 counts for both projections. Reorder has
    // published this call's table, which stays read-only until return.
    constexpr int CountsPerLine = 64 / sizeof(int64_t);
    for (int i = 0; i < Experts; i += CountsPerLine)
        dcci(counts + i, cache_line_t::SINGLE_CACHE_LINE);
    dsb(DSB_DDR);
#ifdef __DAV_VEC__
    if (pipeline)
        reset_progress(hist, lane, workers);
#endif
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
        // Give the other producers a head start while the TP pairs
        // reduce their slices, then stream weights on the complete grid.
        int reserved = partition(cores, 4);
        int waves = tokens <= 32 ? 2 : (tokens + 7) / 8;
        int id = core < reserved ? core + cores - reserved : core - reserved;
#ifdef __DAV_VEC__
        if (!reserved || core < reserved)
            pull_reduce(ctx, out, rank, tokens, lane, reserved ? 2 * reserved : workers, head);
#endif
        grouped<Latent, 2 * FFN, false, 256>(expanded, factors, gate, gs, scratch, counts,
                                            Experts, id, cores, reserved, waves);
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
    add_projection<Latent, Width, LatentMX>(expanded, expanded + tokens * Latent, lu, lus, out, tokens);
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

extern "C" void run_flash_placed(void *stream, uint64_t *ctx, bfloat16_t *x, int *ids, float *prob,
                          uint8_t *ld, uint8_t *lds, uint8_t *lu, uint8_t *lus, uint8_t *sg, uint8_t *sgs,
                          uint8_t *sd, uint8_t *sds, uint8_t *w1, uint8_t *s1, uint8_t *w2, uint8_t *s2,
                          float *gamma, bfloat16_t *shared, bfloat16_t *latent, uint8_t *expanded,
                          uint8_t *factors, int *origin, int *hist, int64_t *counts, bfloat16_t *tmp, bfloat16_t *out,
                          int rank, int tokens, int cubes, float eps, bfloat16_t *router, float *bias,
                          float scale, int balanced, int *placement) {
    kimi_flash_megamoe<<<cubes, nullptr, stream>>>(ctx, x, ids, prob, ld, lds, lu, lus, sg, sgs, sd, sds,
        w1, s1, w2, s2, gamma, shared, latent, expanded, factors, origin, hist, counts, tmp, out, rank, tokens, eps,
        router, bias, scale, balanced, placement);
}
