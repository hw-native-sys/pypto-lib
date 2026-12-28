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
__aicore__ inline int block_rows(int remaining, int limit) {
    return remaining > limit ? LocalRows : remaining;
}
} // namespace kimi_moe

// A null router selects the precomputed route entry. Both entries
// execute the same shared and routed projections and the same merge.
extern "C" __global__ __aicore__ __mix__(1, 2) void kimi_megamoe(
    __gm__ uint64_t *ctx, __gm__ bfloat16_t *x, __gm__ int *ids, __gm__ float *prob,
    __gm__ uint8_t *latent_down, __gm__ uint8_t *ds, __gm__ uint8_t *latent_up, __gm__ uint8_t *us,
    __gm__ uint8_t *shared_gate, __gm__ uint8_t *gs, __gm__ uint8_t *shared_down, __gm__ uint8_t *ss,
    __gm__ uint8_t *gate_up, __gm__ uint8_t *scale_a, __gm__ uint8_t *down, __gm__ uint8_t *scale_b,
    __gm__ bfloat16_t *gamma, __gm__ bfloat16_t *shared, __gm__ bfloat16_t *latent,
    __gm__ uint8_t *expanded, __gm__ uint8_t *factors, __gm__ int *origin, __gm__ int *histograms,
    __gm__ int64_t *counts, __gm__ bfloat16_t *intermediate, __gm__ bfloat16_t *output,
    int rank, int length, int split, float eps, __gm__ bfloat16_t *router, __gm__ float *bias, int limit) {
    using namespace kimi_moe;
    constexpr int D = Latent, FF = FFN;
    constexpr int FirstGather = 160;
    int core = get_block_idx(), cores = get_block_num();
#ifdef __DAV_VEC__
    int lane = 2 * core + get_subblockid();
    int workers = 2 * cores;
#endif
    for (int begin = 0; begin < length;) {
        int tokens = block_rows(length - begin, limit);
        int next = block_rows(length - begin - tokens, limit);
        int slots = tokens * Top;
        int all = TP * tokens;
        // Move the first part of the shared projection ahead of the
        // second gather while keeping each part rich in independent rows.
        int head = tokens >= 256 ? (Ranks == 8 && tokens >= 320 ? FirstGather : 128) : 0;
        bool projected = Ranks == 8 && begin;
        bool prefetched = projected && tokens == LocalRows && cores > 1;
        constexpr int PrefixBytes = FirstGather * TP * (Width + Width / 32);
        static_assert(Ranks != 8 || PrefixBytes <= (Ranks - 1) * LocalRows * (Top * 4 + Packet));
        static_assert(TP * (2 * Shard) + D <= TP * Width);
        // All shared gate/up output rows precede this disjoint latent
        // slice. Dispatch consumes it before the shared down projection.
        auto latent_input = projected ? shared + all * (2 * Shard) : latent;
        auto out = output + begin * Width;
        auto gathered = shared_window(ctx, rank, tokens);

        // Use the output slice as MX scratch until the TP reduction.
        // The previous up projection and this block's dispatch packet
        // are disjoint. Both are consumed before the first GMM.
        auto input = reinterpret_cast<Data>(out);
        auto hidden = reinterpret_cast<Data>(latent);
        auto q = reinterpret_cast<Data>(intermediate);
        auto previous = intermediate + tokens * D;
        static_assert(D * 2 >= D + D / 32);
        static_assert(TP * Shard * 33 / 32 <= D * 2);
        static_assert(D + Width <= Ranks * 16 * (FF * 2));

        // Share the grid on short inputs. Split it between both projections on larger ones.
        bool overlap = tokens >= PipelineRows && cores > 1;
        int activation_rows = overlap && tokens >= 224 ? TP * 128 : 0;
        bool transfer = tokens >= ReturnThreshold || overlap;
        bool wide = !transfer && tokens <= 64;
        bool reserve = !overlap && (Ranks != 8 || tokens > 16);
        int reserved = reserve ? partition(cores, tokens <= 32 ? 1 : 2) : 0;
        // The area after the shared Gate/Up output and the prefetched
        // latent input is free until the next shared down projection.
        constexpr int Headroom = TP * 2 * Shard + D;
        static_assert(Headroom + 2 * 8 * Routes <= TP * Width);
        auto scores = reinterpret_cast<__gm__ float *>(shared + tokens * Headroom);
        // On short requests the first gather fits under router scoring.
        bool gather_early = router && !begin && tokens < 224;
        if (!begin) {
#ifdef __DAV_CUBE__
            if (router)
                logits(x, router, scores, tokens, length);
#else
            pack_input(x, input, tokens, lane, workers);
            if (gather_early) {
                rendezvous(ctx, rank, Stage::Acquire);
                exchange<false>(ctx, input, rank, tokens, lane, workers, 0, head ? head : tokens, head);
                rendezvous(ctx, rank, Stage::Dispatch);
            }
#endif
            barrier();
        }
#ifdef __DAV_CUBE__
        if (begin) {
            dense<D, Width>(expanded, expanded + LocalRows * D, latent_up, us, previous, LocalRows);
        }
        if (!projected)
            dense<Width, D>(input, input + tokens * Width, latent_down, ds, latent_input, tokens);
#else
        if (router)
            select_routes(scores, bias, ids + begin * Top, prob + begin * Top, tokens, lane, workers,
                          score_parts(length));
        if (!gather_early) {
            rendezvous(ctx, rank, Stage::Acquire);
            if (prefetched)
                exchange<false>(ctx, input, rank, tokens, lane, workers, head, tokens - head, head);
            else
                exchange<false>(ctx, input, rank, tokens, lane, workers, 0, head ? head : tokens, head);
            rendezvous(ctx, rank, Stage::Dispatch);
        }
#endif
        // A prefetched prefix was published with the preceding block's EP return.
        if (!prefetched)
            barrier();
        // Each gather slice contains all eight peers. Start computing
        // on the first slice while the second one is still arriving.
        int issued = TP * head;
        if (head) {
#ifdef __DAV_CUBE__
            auto prefix = prefetched ? gathered - return_offset(tokens) : gathered;
            auto prefix_sf = prefix + (prefetched ? issued : all) * Width;
            dense<Width, Shard * 2>(prefix, prefix_sf, shared_gate, gs, shared, issued);
#else
            if (!prefetched) {
                exchange<false>(ctx, input, rank, tokens, lane, workers, head, tokens - head, head);
                rendezvous(ctx, rank, Stage::Return);
            }
#endif
            barrier();
        }
#ifdef __DAV_CUBE__
        dense<Width, Shard * 2>(gathered + issued * Width, gathered + all * Width + issued * (Width / 32),
                                shared_gate, gs, shared + issued * (2 * Shard), all - issued);
#else
        // A single gather already acquired both window regions and left the second epoch free.
        dispatch(ctx, latent_input, q, q + tokens * D, ids + begin * Top, rank, slots, !head);
        converge();
        reorder(ctx, q, q + tokens * D, ids + begin * Top, expanded, factors, origin,
                histograms, counts, rank, slots);
#endif
        barrier();
#ifdef __DAV_VEC__
        if (overlap)
            reset_progress(histograms, lane, workers);
        quantize<Shard, true, true>(shared, hidden, hidden + all * Shard,
                                   activation_rows ? activation_rows : all, lane, workers);
#endif
        barrier();
        // Start the shared down projection on the first 128 local rows
        // while Vector activates the rest of the shared rows.
        int offset = activation_rows * Shard;
        if (activation_rows) {
#ifdef __DAV_CUBE__
            dense<Shard, Width>(hidden, hidden + all * Shard, shared_down, ss,
                                reinterpret_cast<Feature>(gathered), activation_rows);
#else
            quantize<Shard, true, true>(shared + 2 * offset, hidden + offset,
                                       hidden + all * Shard + offset / 32, all - activation_rows, lane, workers);
#endif
            barrier();
        }
#ifdef __DAV_CUBE__
        // Long inputs publish the Cube result directly. Vector
        // readers can reduce remote rows without a staging copy.
        auto partial = overlap ? reinterpret_cast<Feature>(gathered) : shared;
        dense<Shard, Width>(hidden + offset, hidden + all * Shard + offset / 32, shared_down, ss,
                            partial + activation_rows * Width, all - activation_rows);
#else
        // The gather slab is free after the last shared gate/up read.
        // During the down projection the current, next and previous
        // output slices have independent lifetimes.
        rendezvous(ctx, rank, Stage::Acquire);
        if (next) {
            pack_input(x + (begin + tokens) * Width, reinterpret_cast<Data>(out + tokens * Width),
                       next, lane, workers);
            pipe_barrier(PIPE_ALL);
        }
        if (begin) {
            merge(previous, out - LocalRows * Width, LocalRows, lane, workers);
            pipe_barrier(PIPE_ALL);
        }
#endif
        barrier();
#ifdef __DAV_VEC__
        if (overlap) {
            rendezvous(ctx, rank, Stage::Dispatch);
            converge();
        } else if (!reserved || core < reserved) {
            exchange<true>(ctx, (Data)shared, rank, tokens, lane, reserved ? 2 * reserved : workers, 0, tokens, head);
        }
#endif
        if (overlap) {
            pipeline_experts(ctx, expanded, factors, gate_up, scale_a, down, scale_b, intermediate, out, origin,
                             counts, (__gm__ uint32_t *)histograms, rank, tokens, head, split, core, cores, next);
        } else {
            if (core < reserved) {
#ifdef __DAV_VEC__
                // The reserved pairs rejoin GMM2 after sending the shared results.
                if (get_subblockid() == 0 || !transfer)
                    init_table(reinterpret_cast<Local>(Lut));
#endif
            } else if (tokens <= (Ranks == 2 ? 40 : 128)) {
                // GMM1 can use both Vector lanes even with concurrent GMM2 return.
                grouped<D, FF * 2, false, 256>(expanded, factors, gate_up, scale_a, intermediate, counts, Experts,
                                               core - reserved, cores - reserved);
            } else {
                grouped<D, FF * 2, false>(expanded, factors, gate_up, scale_a, intermediate, counts, Experts,
                                          core - reserved, cores - reserved);
            }
            barrier();
#ifdef __DAV_VEC__
            int live = ld_dev((__gm__ uint32_t *)(origin + Ranks * slots), 0);
            if (split)
                quantize<FF, true, true>(intermediate, expanded, factors, live, lane, workers);
            else
                quantize<FF, true, false>(intermediate, expanded, factors, live, lane, workers);
            pipe_barrier(PIPE_ALL);
            rendezvous(ctx, rank, Stage::Dispatch);
            converge();
            reduce_shared(gathered, out, tokens, lane, workers);
            pipe_barrier(PIPE_ALL);
#endif
            barrier();
#ifdef __DAV_VEC__
            rendezvous(ctx, rank, Stage::Acquire);
#endif
            if (transfer)
                grouped<FF, D, true, 128, ShortTail>(expanded, factors, down, scale_b, intermediate, counts,
                                                      Experts, core, cores);
            else if (wide)
                grouped<FF, D, false, 256>(expanded, factors, down, scale_b, intermediate, counts, Experts, core, cores);
            else
                grouped<FF, D, false>(expanded, factors, down, scale_b, intermediate, counts, Experts, core, cores);
        }
#ifdef __DAV_CUBE__
        if (router && next) {
            // Only Gate/Up producers score the next block. Their work
            // overlaps Down, peer returns and the local Top-16 fold.
            auto next_scores = reinterpret_cast<__gm__ float *>(shared + next * Headroom);
            int producers = cores - partition(cores, DownWorkers);
            if (core < producers)
                logits(x + (begin + tokens) * Width, router, next_scores, next, length, producers);
        }
        if (Ranks == 8 && next) {
            // V1 can send the last completed experts, then all Vector
            // workers fold and normalize. The earlier output slice is
            // already consumed. The next block starts after the barrier.
            auto packet = reinterpret_cast<Data>(out + tokens * Width);
            dense<Width, D>(packet, packet + next * Width, latent_down, ds,
                            shared + TP * next * (2 * Shard), next);
        }
#endif
        if (!transfer)
            barrier();
#ifdef __DAV_VEC__
        if (!overlap)
            return_experts(ctx, intermediate, origin, counts, rank, slots, core, cores, transfer);
        rendezvous(ctx, rank, Stage::Dispatch);
        converge();
        fold_norm(ctx, prob + begin * Top, gamma, expanded, rank, tokens, eps, lane, workers);
#endif
        barrier();
        // Earlier blocks finish their up projection during the next
        // gather and merge during its shared down projection.
        if (!next) {
#ifdef __DAV_CUBE__
            dense<D, Width>(expanded, expanded + tokens * D, latent_up, us, shared, tokens);
#endif
            barrier();
#ifdef __DAV_VEC__
            merge(shared, out, tokens, lane, workers);
#endif
        }
        begin += tokens;
    }
    pipe_barrier(PIPE_ALL);
}

// BF16 elements for the largest live scratch layout, including a short final block.
extern "C" int megamoe_workspace(int length, int cores, int limit) {
    using namespace kimi_moe;
    int elements = 0;
    for (int begin = 0; begin < length;) {
        int rows = length - begin > limit ? LocalRows : length - begin;
        begin += rows;
        int size = rows >= PipelineRows && cores > 1 ? RingElements : Ranks * rows * Top * 2 * FFN;
        if (size > elements)
            elements = size;
    }
    return elements;
}

extern "C" void run_megamoe(void *stream, uint64_t *ctx, bfloat16_t *x, int *ids, float *prob,
                            uint8_t *ld, uint8_t *ds, uint8_t *lu, uint8_t *us, uint8_t *sg, uint8_t *gs,
                            uint8_t *sd, uint8_t *ss, uint8_t *w1, uint8_t *s1, uint8_t *w2, uint8_t *s2,
                            bfloat16_t *gamma, bfloat16_t *shared, bfloat16_t *latent, uint8_t *expanded,
                            uint8_t *factors, int *origin, int *hist, int64_t *counts, bfloat16_t *tmp, bfloat16_t *out,
                            int rank, int length, int cubes, int split, float eps,
                            bfloat16_t *router, float *bias, int limit) {
    kimi_megamoe<<<cubes, nullptr, stream>>>(ctx, x, ids, prob, ld, ds, lu, us, sg, gs, sd, ss, w1, s1, w2, s2,
        gamma, shared, latent, expanded, factors, origin, hist, counts, tmp, out, rank, length, split, eps, router, bias, limit);
}
