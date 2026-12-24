// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#include "prepare_stream.h"
#include "update_rows.h"

// A token owns a full history reduction. Its FP32 statistics never leave UB.
extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    refresh_task_args(args);
    const auto* history = reinterpret_cast<__gm__ Tensor*>(args[0]);
    const uint32_t rows = history->shapes[0];
    const uint32_t capacity = history->shapes[1];
    const uint32_t valid = static_cast<uint32_t>(args[6]);
    const uint32_t count = valid < capacity ? valid : capacity;
    const float score_eps = __builtin_bit_cast(float, static_cast<uint32_t>(args[7]));
    const float norm_eps = __builtin_bit_cast(float, static_cast<uint32_t>(args[8]));
    const auto ctrl = get_ctrl();
    asc_sync_pipe(PIPE_ALL);
    asc_init();

    static_assert(5 * FP + 3 * BF + 96 <= 240 * 1024);
    auto* query = reinterpret_cast<__ubuf__ float*>(0);
    auto* candidate = reinterpret_cast<__ubuf__ float*>(FP);
    auto* numerator = reinterpret_cast<__ubuf__ float*>(2 * FP);
    auto* gamma = reinterpret_cast<__ubuf__ bfloat16_t*>(3 * FP);
    auto* h = reinterpret_cast<__ubuf__ bfloat16_t*>(3 * FP + BF);
    auto* y = reinterpret_cast<__ubuf__ bfloat16_t*>(3 * FP + 2 * BF);
    auto* values = reinterpret_cast<__ubuf__ float*>(3 * FP + 3 * BF);
    auto* stats = reinterpret_cast<__ubuf__ float*>(5 * FP + 3 * BF);
    load(query, data<float>(args, 2), FP);
    load(gamma, data<bfloat16_t>(args, 3), BF);
    for (uint32_t row = get_block_idx(args); row < rows; row += get_block_num(args)) {
        const uint64_t pos = static_cast<uint64_t>(row) * D;
        load(h, data<bfloat16_t>(args, 1) + pos, BF);
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
        update_score<false>(candidate, h, query, stats + STATS, score_eps);
        if (count == 0) {
            empty_history(numerator, stats);
        } else {
            prepare_stream<1>(data<float>(args, 0) + pos * capacity, values, query, numerator, stats, count, score_eps);
        }
        asc_sync_pipe(PIPE_V);
        merge_and_normalize</*SaveMixture=*/true>(candidate, numerator, stats, h, y, gamma, norm_eps);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        store(data<bfloat16_t>(args, 4) + pos, h, BF);
        store(data<bfloat16_t>(args, 5) + pos, y, BF);
        asc_sync_pipe(PIPE_ALL);
    }
    asc_sync();
    set_ctrl(ctrl);
}
