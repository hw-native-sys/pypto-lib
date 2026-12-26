// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#include "barrier.hpp"
#include "shared.hpp"

// The host supplies logical top-k IDs and probabilities. The only
// kernel boundary after the gate is the return of this mixed launch.
extern "C" __global__ __aicore__ __mix__(1, 2) void kimi_megamoe(
    __gm__ uint64_t *ctx, __gm__ bfloat16_t *x, __gm__ int *ids, __gm__ float *prob,
    __gm__ uint8_t *latent_down, __gm__ uint8_t *ds, __gm__ uint8_t *latent_up, __gm__ uint8_t *us,
    __gm__ uint8_t *shared_gate, __gm__ uint8_t *gs, __gm__ uint8_t *shared_down, __gm__ uint8_t *ss,
    __gm__ uint8_t *gate_up, __gm__ uint8_t *scale_a, __gm__ uint8_t *down, __gm__ uint8_t *scale_b,
    __gm__ bfloat16_t *gamma, __gm__ bfloat16_t *shared, __gm__ bfloat16_t *latent,
    __gm__ uint8_t *expanded, __gm__ uint8_t *factors, __gm__ int *origin, __gm__ int *histograms,
    __gm__ int64_t *counts, __gm__ bfloat16_t *intermediate, __gm__ bfloat16_t *output,
    int rank, int length, int split, float eps) {
    using namespace k31;
    constexpr int D = Latent, FF = 3072;
    constexpr int ReturnThreshold = Ranks == 2 ? 32 : Ranks == 4 ? 64 : 112;
    int core = get_block_idx(), cores = get_block_num();
#ifdef __DAV_VEC__
    int lane = 2 * core + get_subblockid();
    int workers = 2 * cores;
#endif
    for (int begin = 0; begin < length; begin += LocalRows) {
        int tokens = length - begin > LocalRows ? LocalRows : length - begin;
        int next = length - begin - tokens;
        if (next > LocalRows)
            next = LocalRows;
        int slots = tokens * 16;
        int all = TP * tokens;
        // Move the first part of the shared projection ahead of the
        // second gather while keeping each part rich in independent rows.
        int head = tokens >= 256 ? (Ranks == 8 && tokens >= 320 ? 160 : 128) : 0;
        bool projected = Ranks == 8 && begin;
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

        // For small inputs reserve whole pairs for TP return, leaving
        // both Vector workers on every other pair to expand weights.
        // For large inputs all Cubes participate. V0 expands weights
        // and V1 is split between the TP return and routed activation.
        bool overlap = tokens >= 128 && cores > 1;
        bool transfer = tokens >= ReturnThreshold || overlap;
        bool wide = !transfer && tokens <= 64;
        bool reserve = !overlap && (Ranks != 8 || tokens > 16);
        int reserved = reserve ? partition(cores, tokens <= 32 ? 1 : 2) : 0;
        // On eight ranks TP reads finish in time for these workers to
        // rejoin the activation after two waves. With fewer peers they
        // spend longer reading repeated TP8 contributions.
        int readers = partition(cores, Ranks == 8 ? 12 : 8);
        constexpr int Join = Ranks == 8 ? 8 : 28;
        static_assert(Join % ExpertsPerWave == 0);
        if (!begin) {
#ifdef __DAV_VEC__
            pack_input(x, input, tokens, lane, workers);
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
        rendezvous(ctx, rank, Stage::Acquire);
        exchange<false>(ctx, input, rank, tokens, lane, workers, 0, head ? head : tokens, head);
        rendezvous(ctx, rank, Stage::Dispatch);
        converge();
#endif
        barrier();
        // Each gather slice contains all eight peers. Start computing
        // on the first slice while the second one is still arriving.
        int issued = TP * head;
        if (head) {
#ifdef __DAV_CUBE__
            dense<Width, Shard * 2>(gathered, gathered + all * Width, shared_gate, gs, shared, issued);
#else
            exchange<false>(ctx, input, rank, tokens, lane, workers, head, tokens - head, head);
            rendezvous(ctx, rank, Stage::Return);
            converge();
#endif
            barrier();
        }
#ifdef __DAV_CUBE__
        dense<Width, Shard * 2>(gathered + issued * Width, gathered + all * Width + issued * (Width / 32),
                                shared_gate, gs, shared + issued * (2 * Shard), all - issued);
#else
        dispatch(ctx, latent_input, q, q + tokens * D, ids + begin * 16, rank, slots);
        converge();
        reorder(ctx, q, q + tokens * D, ids + begin * 16, expanded, factors, origin,
                histograms, counts, rank, slots);
#endif
        barrier();
#ifdef __DAV_VEC__
        quantize<Shard, true, true>(shared, hidden, hidden + all * Shard, all, lane, workers);
#endif
        barrier();
#ifdef __DAV_CUBE__
        // Long inputs publish the Cube result directly. Vector
        // readers can reduce remote rows without a staging copy.
        auto partial = overlap ? reinterpret_cast<Feature>(gathered) : shared;
        dense<Shard, Width>(hidden, hidden + all * Shard, shared_down, ss, partial, all);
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
            grouped<D, FF * 2, true, 128, ShortTail>(expanded, factors, gate_up, scale_a, intermediate, counts, 28, core, cores);
        } else if (core < reserved) {
#ifdef __DAV_VEC__
            // These workers will rejoin for the second GMM.
            if (get_subblockid() == 0 || !transfer)
                init_table(reinterpret_cast<Local>(Lut));
#endif
        } else if (wide) {
            grouped<D, FF * 2, false, 256>(expanded, factors, gate_up, scale_a, intermediate, counts, 28,
                                           core - reserved, cores - reserved);
        } else {
            grouped<D, FF * 2, false>(expanded, factors, gate_up, scale_a, intermediate, counts, 28,
                                      core - reserved, cores - reserved);
        }
        if (!overlap)
            barrier();
#ifdef __DAV_VEC__
        if (overlap) {
            if (get_subblockid() == 1 && core < readers) {
                pull_reduce(ctx, out, rank, tokens, core, readers, head);
            }
            if (Join == 28 && get_subblockid() == 1 && core < readers) {
                for (int e = 0; e < 28; e = wave_end(e))
                    wait_intra_block(PIPE_S, wave_flag(e));
                set_intra_block(PIPE_MTE3, 8);
                set_intra_block(PIPE_MTE3, 9);
            } else if (get_subblockid() == 1) {
                int first = 0;
                for (int e = 0; e < 28; e = wave_end(e)) {
                    int size = 0;
                    for (int i = e; i < wave_end(e); ++i)
                        size += ld_dev((__gm__ uint64_t *)(counts + i), 0);
                    wait_intra_block(PIPE_S, wave_flag(e));
                    int skip = e < Join ? readers : 0;
                    // Only the first two waves can skip these readers.
                    // Both readiness signals follow later waves.
                    if (core < skip) {
                        first += size;
                        continue;
                    }
                    order<PIPE_S, PIPE_MTE2>();
                    if (split)
                        quantize<FF, true, true>(intermediate + first * 2 * FF, expanded + first * FF,
                                                 factors + first * (FF / 32), size, core - skip, cores - skip);
                    else
                        quantize<FF, true, false>(intermediate + first * 2 * FF, expanded + first * FF,
                                                  factors + first * (FF / 32), size, core - skip, cores - skip);
                    pipe_barrier(PIPE_ALL);
                    if (wave_end(e) == FirstConsumerGroup || wave_end(e) == 28)
                        set_intra_block(PIPE_MTE3, wave_end(e) == FirstConsumerGroup ? 8 : 9);
                    first += size;
                }
            }
        } else {
            int live = ld_dev((__gm__ uint32_t *)(origin + Ranks * slots), 0);
            if (split)
                quantize<FF, true, true>(intermediate, expanded, factors, live, lane, workers);
            else
                quantize<FF, true, false>(intermediate, expanded, factors, live, lane, workers);
            pipe_barrier(PIPE_ALL);
        }
        if (!overlap) {
            rendezvous(ctx, rank, Stage::Dispatch);
            converge();
            reduce_shared(gathered, out, tokens, lane, workers);
            pipe_barrier(PIPE_ALL);
        }
#endif
        if (!overlap)
            barrier();
#ifdef __DAV_VEC__
        if (!overlap) {
            rendezvous(ctx, rank, Stage::Acquire);
        } else if (get_subblockid() == 1) {
            // The first local GMM2 fence covers all TP readers.
            // Acknowledge remote completion before any return stores.
            wait_intra_block(PIPE_S, 12);
            peers(ctx, rank, Stage::Acquire, core, cores);
            set_intra_block(PIPE_S, 13);
        }
#endif
        if (transfer)
            grouped<FF, D, true, 128, ShortTail>(expanded, factors, down, scale_b, intermediate, counts, 28, core, cores,
                                  overlap, overlap);
        else if (wide)
            grouped<FF, D, false, 256>(expanded, factors, down, scale_b, intermediate, counts, 28, core, cores);
        else
            grouped<FF, D, false>(expanded, factors, down, scale_b, intermediate, counts, 28, core, cores);
#ifdef __DAV_CUBE__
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
        if (transfer) {
            if (get_subblockid() == 1) {
                int first = 0;
                for (int e = 0; e < 28; e = wave_end(e)) {
                    int size = 0;
                    for (int i = e; i < wave_end(e); ++i)
                        size += ld_dev((__gm__ uint64_t *)(counts + i), 0);
                    wait_intra_block(PIPE_S, wave_flag(e));
                    order<PIPE_S, PIPE_MTE2>();
                    return_range<ShortTail>(ctx, (Data)(intermediate + first * D), origin + first,
                                            rank, slots, size, core, cores);
                    first += size;
                }
            }
        } else {
            int live = ld_dev((__gm__ uint32_t *)(origin + Ranks * slots), 0);
            return_range(ctx, (Data)intermediate, origin, rank, slots, live, lane, workers);
        }
        rendezvous(ctx, rank, Stage::Dispatch);
        converge();
        if (wide)
            fold<512>(ctx, prob + begin * 16, latent, rank, tokens);
        else
            fold<1792>(ctx, prob + begin * 16, latent, rank, tokens);
        converge();
        norm_mx(latent, gamma, expanded, tokens, eps, lane, workers);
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
    }
    pipe_barrier(PIPE_ALL);
}

extern "C" void run_megamoe(void *stream, uint64_t *ctx, bfloat16_t *x, int *ids, float *prob,
                            uint8_t *ld, uint8_t *ds, uint8_t *lu, uint8_t *us, uint8_t *sg, uint8_t *gs,
                            uint8_t *sd, uint8_t *ss, uint8_t *w1, uint8_t *s1, uint8_t *w2, uint8_t *s2,
                            bfloat16_t *gamma, bfloat16_t *shared, bfloat16_t *latent, uint8_t *expanded,
                            uint8_t *factors, int *origin, int *hist, int64_t *counts, bfloat16_t *tmp, bfloat16_t *out,
                            int rank, int length, int cubes, int split, float eps) {
    kimi_megamoe<<<cubes, nullptr, stream>>>(ctx, x, ids, prob, ld, ds, lu, us, sg, gs, sd, ss, w1, s1, w2, s2,
        gamma, shared, latent, expanded, factors, origin, hist, counts, tmp, out, rank, length, split, eps);
}
