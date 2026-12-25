// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Both block exits follow a Prepare that refreshes every AIV in the allocation.
#pragma once

#include "vector_common.h"

namespace {
// The last FFN delta contributes to the next block input without a further attention merge.
template <bool ToHistory>
__simd_vf__ inline void finish_block(__ubuf__ bfloat16_t* delta, __ubuf__ float* partial, __ubuf__ bfloat16_t* carry) {
    auto mask = asc_create_mask_b32(PAT_ALL);
    #pragma unroll 4
    for (uint32_t i = 0; i < D; i += VL) {
        vector_float x;
        vector_bfloat16_t rounded;
        asc_loadalign(x, partial + i);
        asc_add(x, x, widen(delta + i, mask), mask);
        asc_float2bfloat16_rn(rounded, x, mask);
        if constexpr (ToHistory) {
            // The next block must see exactly the rounded BF16 exit, even in FP32 history.
            asc_bfloat162float(x, rounded, mask);
        } else {
            store_bf16(carry + i, rounded, mask);
        }
        asc_storealign(partial + i, x, mask);
    }
}

template <bool ToHistory>
__aicore__ inline void end_rows(__gm__ int64_t* args) {
    uint32_t capacity = 0;
    uint64_t index = 0;
    if constexpr (ToHistory) {
        capacity = reinterpret_cast<__gm__ Tensor*>(args[2])->shapes[1];
        index = args[3];
        if (index >= capacity) return;
    }
    const auto ctrl = get_ctrl();
    asc_sync_pipe(PIPE_ALL);
    asc_init();
    const uint32_t rows = reinterpret_cast<__gm__ Tensor*>(args[1])->shapes[0];
    auto* partial = reinterpret_cast<__ubuf__ float*>(0);
    auto* delta = reinterpret_cast<__ubuf__ bfloat16_t*>(FP);
    auto* carry = reinterpret_cast<__ubuf__ bfloat16_t*>(FP + BF);
    for (uint32_t row = get_block_idx(args); row < rows; row += get_block_num(args)) {
        const uint64_t pos = static_cast<uint64_t>(row) * D;
        load(partial, data<float>(args, 1) + pos, FP);
        load(delta, data<bfloat16_t>(args, 0) + pos, BF);
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
        finish_block<ToHistory>(delta, partial, carry);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        if constexpr (ToHistory) {
            store(data<float>(args, 2) + pos * capacity + index * D, partial, FP);
        } else {
            store(data<float>(args, 1) + pos, partial, FP);
            store(data<bfloat16_t>(args, 2) + pos, carry, BF);
        }
        if (row + get_block_num(args) < rows) asc_sync_pipe(PIPE_ALL);
    }
    asc_sync();
    set_ctrl(ctrl);
}
}  // namespace
