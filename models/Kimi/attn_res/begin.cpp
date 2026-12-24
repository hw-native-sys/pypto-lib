// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Private to attn_res_block, after Prepare refreshes every AIV.
#include "vector_common.h"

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
                                   __ubuf__ float* partial, __ubuf__ bfloat16_t* h, float eps) {
    auto mask = asc_create_mask_b32(PAT_ALL);
    vector_float total, zero, ss0, ss1;
    asc_loadalign_brc(total, z);
    asc_duplicate_scalar(zero, 0.0f, mask);
    asc_duplicate_scalar(ss0, 0.0f, mask);
    asc_duplicate_scalar(ss1, 0.0f, mask);
    for (uint32_t i = 0; i < D; i += 2 * VL) {
        asc_storealign(partial + i, zero, mask);
        asc_storealign(partial + i + VL, zero, mask);
        first_chunk(o + i, h + i, total, ss0, mask);
        first_chunk(o + i + VL, h + i + VL, total, ss1, mask);
    }
    normalize(h, h, gamma, ss0, ss1, eps, mask);
}
}  // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    const auto ctrl = get_ctrl();
    asc_sync_pipe(PIPE_ALL);
    asc_init();
    const uint32_t rows = reinterpret_cast<__gm__ Tensor*>(args[3])->shapes[0];
    const float eps = __builtin_bit_cast(float, static_cast<uint32_t>(args[5]));
    auto* o = reinterpret_cast<__ubuf__ float*>(0);
    auto* partial = reinterpret_cast<__ubuf__ float*>(FP);
    auto* h = reinterpret_cast<__ubuf__ bfloat16_t*>(2 * FP);
    auto* gamma = reinterpret_cast<__ubuf__ bfloat16_t*>(2 * FP + BF);
    auto* z = reinterpret_cast<__ubuf__ float*>(2 * FP + 2 * BF);
    load(gamma, data<bfloat16_t>(args, 2), BF);
    for (uint32_t row = get_block_idx(args); row < rows; row += get_block_num(args)) {
        const uint64_t pos = static_cast<uint64_t>(row) * D;
        load(o, data<float>(args, 0) + pos, FP);
        load(z, data<float>(args, 1) + row, sizeof(float));
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
        first_slot(o, z, gamma, partial, h, eps);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        store(data<float>(args, 3) + pos, partial, FP);
        store(data<bfloat16_t>(args, 4) + pos, h, BF);
        asc_sync_pipe(PIPE_ALL);
    }
    asc_sync();
    set_ctrl(ctrl);
}
