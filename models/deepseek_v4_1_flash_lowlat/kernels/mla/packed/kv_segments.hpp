// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

namespace kv {
#include "../reuse_gather_kv.hpp"

// Adapt the ordered segments to the five 128-key softmax groups.
// A lane owns two 32-key sets. Linear sets keep reading the cache
// directly. Gather an irregular set only once, and reuse those same
// raw rows both for Source in UB and for later layers in GM.
constexpr int OrderedBase = 720 * 1024, Bytes = VEC_KEYS * 320;
static_assert(OrderedBase + 64 * 2 * Bytes == PlanBase);
struct Segment {
    __gm__ uint8_t* base;
    int64_t pitch;
};
struct OrderedPlan {
    Segment compressed[2];
    Run window[2];
};

__aicore__ inline void read_segment(Segment s, int half) {
    auto dst = reinterpret_cast<__ubuf__ uint8_t*>(RAW_UB + half * RAW_STRIDE);
    pto_copy_gm_to_ubuf_align_v2(dst, s.base, 0, VEC_KEYS, 320, 0, 0, false,
        static_cast<uint8_t>(TLoadL2Hint::NormalFirstVictim), s.pitch, 544);
}

__aicore__ inline OrderedPlan order(Args args, int b, int lane) {
    const Plan ids = prepare(args, b, lane);
    OrderedPlan plan;
    auto cache = data<uint8_t>(args, COMPRESSED);
    auto scratch = record(args, OrderedBase, 2 * Bytes, 2 * b + lane);
    for (int half = 0; half < 2; ++half) {
        plan.window[half] = ids.window[half];
        const auto run = ids.compressed[half];
        if (run.step) {
            plan.compressed[half] = {cache + int64_t(run.first) * 320, int64_t(run.step) * 320};
            read_segment(plan.compressed[half], half);
        } else {
            auto dest = scratch + half * Bytes;
            auto raw = RAW_UB + half * RAW_STRIDE;
            // A negative ID has no DMA. Never copy stale UB across
            // the invocation boundary, even for these masked rows.
            Vec<uint8_t, 1, RAW_STRIDE> zeros;
            TASSIGN(zeros, raw);
            TEXPANDS(zeros, uint8_t{0});
            PtoSetWaitFlag<PIPE_V, PIPE_MTE2>();
            gather_run<false>(cache, run, half, lane * 32 + half * 64);
            PtoSetWaitFlag<PIPE_MTE2, PIPE_MTE3>();
            pto_copy_ubuf_to_gm_align_v2(dest, reinterpret_cast<__ubuf__ uint8_t*>(raw),
                0, VEC_KEYS, 320, 0, 320, 544);
            plan.compressed[half] = {dest, 320};
        }
    }
    // Raw slot 1 may be reused for the window by this same lane.
    PtoSetWaitFlag<PIPE_MTE3, PIPE_MTE2>();
    return plan;
}
__aicore__ inline OrderedPlan layer_plan(Args args, int block, int lane) {
    if (args.source) return persist_plan(args, block, lane, order(args, block, lane));
    return h1<OrderedPlan>(args, block, lane);
}
} // namespace kv
