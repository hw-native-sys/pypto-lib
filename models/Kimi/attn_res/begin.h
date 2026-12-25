// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

#include "prepare_stream.h"

namespace {
// Slot zero has no current candidate. Round O / Z to BF16 before accumulating its squared norm.
__simd_callee__ inline void first_chunk(__ubuf__ float* o, __ubuf__ bfloat16_t* h, vector_float z,
                                        vector_float& squares, vector_bool mask) {
    vector_float x;
    vector_bfloat16_t rounded;
    asc_loadalign(x, o);
    asc_div(x, x, z, mask);
    asc_float2bfloat16_rn(rounded, x, mask);
    store_bf16(h, rounded, mask);
    asc_bfloat162float(x, rounded, mask);
    asc_mula(squares, x, x, mask);
}

__simd_vf__ inline void first_slot(__ubuf__ float* o, __ubuf__ float* z, __ubuf__ bfloat16_t* gamma,
                                   __ubuf__ bfloat16_t* h, float eps) {
    auto mask = asc_create_mask_b32(PAT_ALL);
    vector_float total, ss0, ss1;
    asc_loadalign_brc(total, z);
    asc_duplicate_scalar(ss0, 0.0f, mask);
    asc_duplicate_scalar(ss1, 0.0f, mask);
    for (uint32_t i = 0; i < D; i += 2 * VL) {
        first_chunk(o + i, h + i, total, ss0, mask);
        first_chunk(o + i + VL, h + i + VL, total, ss1, mask);
    }
    normalize(h, h, gamma, ss0, ss1, eps, mask);
}

// Reuse a consumed history row (cached path) or query buffer (grouped path).
// Wait for the last vector read before MTE2 overwrites its first half with
// gamma. The other half holds the BF16 mixture and then the normalized result.
__aicore__ inline void begin_slot(__gm__ int64_t* args, uint64_t row, __ubuf__ float* o,
                                  __ubuf__ float* stats, __ubuf__ float* scratch) {
    static_assert(2 * BF == FP);
    auto* z = stats + LINE;
    auto* gamma = reinterpret_cast<__ubuf__ bfloat16_t*>(scratch);
    auto* h = gamma + D;
    const float eps = __builtin_bit_cast(float, static_cast<uint32_t>(args[7]));
    asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID2);
    asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID2);
    load(gamma, data<bfloat16_t>(args, 2), BF);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID2);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID2);
    first_slot(o, z, gamma, h, eps);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID2);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID2);
    store(data<bfloat16_t>(args, 4) + row * D, h, BF);
}
}  // namespace
