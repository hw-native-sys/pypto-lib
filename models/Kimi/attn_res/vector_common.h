// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

#include <cstdint>
#include <tensor.h>
#include <intrinsic.h>
#include <c_api/asc_simd.h>

namespace {
constexpr uint32_t D = 7168;
// The block workspace stores a numerator followed by its maximum and weight sum.
constexpr uint32_t PREPARED_WIDTH = D + 2;
constexpr uint32_t PREPARED_BYTES = PREPARED_WIDTH * sizeof(float);
constexpr uint32_t VL = 64;
constexpr uint32_t FP = D * sizeof(float);
constexpr uint32_t BF = D * sizeof(bfloat16_t);

// A5 host graphs can reuse the same GM addresses for different shapes and
// scalar arguments. Refresh the scalar cache before reading any task metadata.
__aicore__ inline void refresh_task_args(__gm__ int64_t* args) {
    dcci(args, ENTIRE_DATA_CACHE);
    dsb(DSB_ALL);
}

template <typename T>
__aicore__ inline __gm__ T* data(__gm__ int64_t* args, int slot) {
    auto* tensor = reinterpret_cast<__gm__ Tensor*>(args[slot]);
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

template <typename T>
__aicore__ inline void load(__ubuf__ T* dst, __gm__ T* src, uint32_t bytes) {
    asc_copy_gm2ub_align(dst, src, 1, bytes, 0, 0, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                          bytes, bytes);
}

template <typename T>
__aicore__ inline void store(__gm__ T* dst, __ubuf__ T* src, uint32_t bytes) {
    asc_copy_ub2gm_align(dst, src, 1, bytes, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, bytes, bytes);
}

__simd_callee__ inline vector_float rms(vector_float squares, float eps, vector_bool mask) {
    vector_float value;
    asc_reduce_sum(value, squares, mask);
    asc_mul_scalar(value, value, 1.0f / D, mask);
    asc_add_scalar(value, value, eps, mask);
    asc_sqrt(value, value, mask);
    return value;
}

__simd_callee__ inline vector_float widen(__ubuf__ bfloat16_t* ptr, vector_bool mask) {
    vector_bfloat16_t x;
    vector_float f;
    asc_loadalign_unpack(x, ptr);
    asc_bfloat162float(f, x, mask);
    return f;
}

// Conversion leaves one BF16 in each 32-bit lane. Pack the full low halfword.
__simd_callee__ inline void store_bf16(__ubuf__ bfloat16_t* dst, vector_bfloat16_t x, vector_bool mask) {
    vsts(x, dst, 0, PK_B32, mask);
}

// Update already widened the rounded mixture while computing its squared norm.
__simd_callee__ inline vector_float load_mixture(__ubuf__ float* ptr, vector_bool) {
    vector_float x;
    asc_loadalign(x, ptr);
    return x;
}

__simd_callee__ inline vector_float load_mixture(__ubuf__ bfloat16_t* ptr, vector_bool mask) {
    return widen(ptr, mask);
}

// RMSNorm always sees the BF16-rounded mixture, regardless of its UB storage.
template <typename T>
__simd_callee__ inline void normalize(__ubuf__ T* h, __ubuf__ bfloat16_t* dst, __ubuf__ bfloat16_t* gamma,
                                      vector_float ss0, vector_float ss1, float eps, vector_bool mask) {
    vector_float inv;
    asc_add(ss0, ss0, ss1, mask);
    asc_duplicate_scalar(inv, 1.0f, mask);
    asc_div(inv, inv, rms(ss0, eps, mask), mask);
    vector_float scale;
    asc_duplicate(scale, inv, mask);

    // All stores of h precede the final BF16 read/scale/write pass.
    asc_mem_bar(VST_VLD);
    #pragma unroll 4
    for (uint32_t i = 0; i < D; i += VL) {
        auto x = load_mixture(h + i, mask);
        vector_bfloat16_t y;
        asc_mul(x, x, scale, mask);
        asc_mul(x, x, widen(gamma + i, mask), mask);
        asc_float2bfloat16_rn(y, x, mask);
        store_bf16(dst + i, y, mask);
    }
}
}  // namespace
