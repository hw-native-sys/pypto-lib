// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#include "panels.hpp"
#include "routing.hpp"
#include "quant.hpp"

namespace k31 {
__aicore__ inline void barrier() {
    pipe_barrier(PIPE_ALL);
#ifdef __DAV_CUBE__
    wait_intra_block(PIPE_S, 10);
    wait_intra_block(PIPE_S, 26);
    ffts_cross_core_sync(PIPE_FIX, (1u << 8) | 1u);
    wait_flag_dev(PIPE_S, 1);
    set_intra_block(PIPE_S, 11);
    set_intra_block(PIPE_S, 27);
#else
    set_intra_block(PIPE_MTE3, 10);
    wait_intra_block(PIPE_S, 11);
#endif
}
} // namespace k31

extern "C" __global__ __aicore__ __mix__(1, 2) void kimi_routed(
    __gm__ uint64_t *ctx, __gm__ bfloat16_t *latent, __gm__ int *ids, __gm__ float *prob,
    __gm__ uint8_t *gate_up, __gm__ uint8_t *scale_a, __gm__ uint8_t *down, __gm__ uint8_t *scale_b,
    __gm__ uint8_t *q, __gm__ uint8_t *qs, __gm__ uint8_t *expanded, __gm__ uint8_t *factors,
    __gm__ int *origin, __gm__ int *histograms, __gm__ int64_t *counts, __gm__ bfloat16_t *intermediate,
    __gm__ bfloat16_t *out, int rank, int tokens, int split) {
    using namespace k31;
    constexpr int D = 3584, FF = 3072;
    int core = get_block_idx(), cores = get_block_num();
#ifdef __DAV_VEC__
    int lane = 2 * core + get_subblockid();
    int workers = 2 * cores;
    int slots = 16 * tokens;
    quantize<D, false>(latent, q, qs, tokens, lane, workers);
    converge();
    dispatch(ctx, q, qs, ids, rank, slots);
    converge();
    reorder(ctx, q, qs, ids, expanded, factors, origin, histograms, counts, rank, slots);
#endif
    barrier();
    grouped<D, FF * 2>(expanded, factors, gate_up, scale_a, intermediate, counts, 28, core, cores);
    barrier();
#ifdef __DAV_VEC__
    int live = ld_dev((__gm__ uint32_t *)(origin + 2 * slots), 0);
    if (split)
        quantize<FF, true, true>(intermediate, expanded, factors, live, lane, workers);
    else
        quantize<FF, true, false>(intermediate, expanded, factors, live, lane, workers);
#endif
    barrier();
    grouped<FF, D>(expanded, factors, down, scale_b, intermediate, counts, 28, core, cores);
    barrier();
#ifdef __DAV_VEC__
    send_back(ctx, (Data)intermediate, origin, rank, slots);
    converge();
    fold(ctx, prob, out, rank, tokens);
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
