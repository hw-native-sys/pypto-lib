// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#include "vector_common.h"

namespace {
__simd_vf__ inline void unpack_entry(__ubuf__ bfloat16_t* entry, __ubuf__ float* dst) {
    auto mask = asc_create_mask_b32(PAT_ALL);
    #pragma unroll 4
    for (uint32_t i = 0; i < D; i += VL) {
        auto x = widen(entry + i, mask);
        asc_storealign(dst + i, x, mask);
    }
}
}  // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    refresh_task_args(args);
    auto* history = reinterpret_cast<__gm__ Tensor*>(args[1]);
    const uint32_t rows = history->shapes[0];
    const uint32_t capacity = history->shapes[1];
    const uint64_t index = args[2];
    if (index >= capacity) return;

    const auto ctrl = get_ctrl();
    asc_sync_pipe(PIPE_ALL);
    asc_init();
    auto* entry = reinterpret_cast<__ubuf__ bfloat16_t*>(0);
    auto* dst = reinterpret_cast<__ubuf__ float*>(BF);
    for (uint32_t row = get_block_idx(args); row < rows; row += get_block_num(args)) {
        const uint64_t pos = (static_cast<uint64_t>(row) * capacity + index) * D;
        load(entry, data<bfloat16_t>(args, 0) + static_cast<uint64_t>(row) * D, BF);
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
        unpack_entry(entry, dst);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        store(data<float>(args, 1) + pos, dst, FP);
        asc_sync_pipe(PIPE_ALL);
    }
    asc_sync();
    set_ctrl(ctrl);
}
