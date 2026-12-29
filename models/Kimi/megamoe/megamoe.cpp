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
    return remaining > limit ? (Ranks == 8 ? limit : LocalRows) : remaining;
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
    constexpr int PacketRow = (Ranks - 1) * (Top * 4 + Packet);
    constexpr int GatherRow = TP * (Width + Width / 32);
    static_assert(Ranks != 8 || 128 * GatherRow <= PrefetchRows * PacketRow);
    int stride = Ranks == 8 ? limit : LocalRows;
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
        // A prefetched TP slice must fit the previous block's dispatch area.
        // Use the common stride to choose the same slice at both ends of a short tail.
        int head = tokens >= 256 ? 128 : 0;
        if constexpr (Ranks == 8) {
            if (tokens >= PrefetchRows && stride * PacketRow >= FirstGather * GatherRow)
                head = FirstGather;
        }
        bool projected = Ranks == 8 && begin;
        bool prefetched = projected && tokens >= PrefetchRows && cores > 1;
        static_assert(TP * (2 * Shard) + D <= TP * Width);
        // All shared gate/up output rows precede this disjoint latent
        // slice. Dispatch consumes it before the shared down projection.
        auto latent_input = projected ? shared + all * (2 * Shard) : latent;
        auto out = output + begin * Width;
        auto gathered = shared_window(ctx, rank, tokens);

        // Use the output slice as MX scratch until the TP reduction.
        auto input = reinterpret_cast<Data>(out);
        auto hidden = reinterpret_cast<Data>(latent);
        auto q = reinterpret_cast<Data>(intermediate);
        static_assert(D * 2 >= D + D / 32);
        static_assert(TP * Shard * 33 / 32 <= D * 2);

        // Share the grid on short inputs. Split it between both projections on larger ones.
        bool overlap = tokens >= PipelineRows && cores > 1;
        int activation_rows = overlap && tokens >= 224 ? TP * 128 : 0;
        // A full grid can start returning Down panels sooner. Fewer
        // pairs need the second AIV for weight expansion longer.
        constexpr int FullGridReturn = Ranks == 2 ? 24 : Ranks == 4 ? 56 : 80;
        bool transfer = overlap || tokens >= (cores == 32 ? FullGridReturn : ReturnThreshold);
        bool wide = !transfer && tokens <= 64;
        // On EP8 each TP slot uses a distinct peer. With folded TP8 a
        // short pull would send multiple requests to the same peer.
        bool pull = overlap || Ranks == 8;
        int tp_pairs = Ranks == 8 ? 4 : tokens <= 32 ? 1 : 2;
        // One row needs only eight TP writes. On two ranks, let those
        // lanes join Gate/Up immediately after their write.
        int reserved = overlap || (Ranks == 2 && tokens == 1) ? 0 : partition(cores, tp_pairs);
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
            pack_input<4>(x, input, tokens, lane, workers);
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
            // The preceding block is full. Finish its delta during this TP gather.
            add_projection<D, Width>(expanded, expanded + stride * D, latent_up, us, out - stride * Width, stride);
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
                exchange<false>(ctx, input, rank, tokens, lane, workers, head, tokens - head, head, true);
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
        // A split gather may have used the second notification. Acquire a
        // new epoch before dispatch so a lagging peer cannot miss the suffix.
        dispatch(ctx, latent_input, q, q + tokens * D, ids + begin * Top, rank, slots, !head);
        converge();
        reorder(ctx, q, q + tokens * D, ids + begin * Top, expanded, factors, origin,
                histograms, counts, rank, slots);
        pipe_barrier(PIPE_ALL);
#endif
        // The previous barrier published the first TP slice. Its activation
        // can run during the second Gate/Up projection.
        if (!activation_rows || activation_rows > issued)
            barrier();
#ifdef __DAV_VEC__
        quantize<Shard, true, true>(shared, hidden, hidden + all * Shard,
                                   activation_rows ? activation_rows : all, lane, workers);
#endif
        barrier();
#ifdef __DAV_VEC__
        if (overlap)
            reset_progress(histograms, lane, workers);
#endif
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
        // Pull readers use the published Cube result without a staging copy.
        auto partial = pull ? reinterpret_cast<Feature>(gathered) : shared;
        dense<Shard, Width>(hidden + offset, hidden + all * Shard + offset / 32, shared_down, ss,
                            partial + activation_rows * Width, all - activation_rows);
#else
        // The gather slab is free after the last shared gate/up read.
        rendezvous(ctx, rank, Stage::Acquire);
        if (next) {
            pack_input<4>(x + (begin + tokens) * Width, reinterpret_cast<Data>(out + tokens * Width),
                       next, lane, workers);
            pipe_barrier(PIPE_ALL);
        }
#endif
        barrier();
#ifdef __DAV_VEC__
        if (pull) {
            rendezvous(ctx, rank, Stage::Dispatch);
            converge();
            if (!overlap && (!reserved || core < reserved))
                pull_reduce(ctx, out, rank, tokens, lane, reserved ? 2 * reserved : workers, head);
        } else if (!reserved || core < reserved) {
            exchange<true>(ctx, (Data)shared, rank, tokens, lane, reserved ? 2 * reserved : workers, 0, tokens, head);
        }
#endif
        if (overlap) {
            pipeline_experts(ctx, expanded, factors, gate_up, scale_a, down, scale_b, intermediate, out, origin,
                             counts, (__gm__ uint32_t *)histograms, rank, tokens, head, split, core, cores, next);
        } else {
            if (Ranks != 8 && core < reserved) {
#ifdef __DAV_VEC__
                // The scatter pairs rejoin at Down and need their own FP4 table.
                if (get_subblockid() == 0 || !transfer)
                    init_table(reinterpret_cast<Local>(Lut));
#endif
            } else {
                // Short EP8 blocks give the free pairs a head start. TP
                // readers then join Gate/Up at the end of the grid.
                int deferred = Ranks == 8 ? reserved : 0;
                int waves = tokens <= 32 ? 2 : tokens < FullGridReturn ? (tokens + 7) / 8 : 1 + (tokens + 15) / 16;
                int id = core < reserved ? core + cores - reserved : core - reserved;
                grouped<D, FF * 2, false, 256>(expanded, factors, gate_up, scale_a, intermediate, counts, Experts,
                                               id, cores - reserved + deferred, deferred, deferred ? waves : 0);
            }
            barrier();
#ifdef __DAV_VEC__
            int live = ld_dev((__gm__ uint32_t *)(origin + Ranks * slots), 0);
            if (split)
                quantize<FF, true, true>(intermediate, expanded, factors, live, lane, workers);
            else
                quantize<FF, true, false>(intermediate, expanded, factors, live, lane, workers);
            if constexpr (Ranks == 8) {
                // The Gate/Up barrier released all TP readers.
                rendezvous(ctx, rank, Stage::Acquire);
            } else {
                pipe_barrier(PIPE_ALL);
                rendezvous(ctx, rank, Stage::Dispatch);
                converge();
                reduce_shared(gathered, out, tokens, lane, workers);
                pipe_barrier(PIPE_ALL);
            }
#endif
            barrier();
#ifdef __DAV_VEC__
            if constexpr (Ranks != 8)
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
#ifdef __DAV_CUBE__
        if (!next)
            add_projection<D, Width>(expanded, expanded + tokens * D, latent_up, us, out, tokens);
#endif
        begin += tokens;
    }
    pipe_barrier(PIPE_ALL);
}

// BF16 elements for the largest live scratch layout, including a short final block.
extern "C" int megamoe_workspace(int length, int cores, int limit) {
    using namespace kimi_moe;
    int stride = Ranks == 8 ? limit : LocalRows;
    int elements = 0;
    for (int begin = 0; begin < length;) {
        int rows = length - begin > limit ? stride : length - begin;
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
