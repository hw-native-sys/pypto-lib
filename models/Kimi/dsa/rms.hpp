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

#ifdef __DAV_VEC__
namespace kimi_qa {
constexpr int Channels = 1536;
constexpr int RowBytes = Channels * sizeof(bfloat16_t);

__aicore__ inline void normalize_row(__ubuf__ bfloat16_t *x, __ubuf__ bfloat16_t *gamma,
                                     __ubuf__ bfloat16_t *out) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        vector_f32 total;
        vbr(total, 0.f);
        // Accumulate the 24 segment sums in the Prolog's FP32 row order.
        #pragma unroll
        for (uint16_t i = 0; i < Channels / 64; ++i) {
            vector_bf16 raw;
            vector_f32 value, square, sum;
            vlds(raw, x, i * 64, UNPK_B16);
            vcvt(value, raw, all, PART_EVEN);
            vmul(square, value, value, all, MODE_ZEROING);
            vcadd(sum, square, all, MODE_ZEROING);
            vadd(total, total, sum, all, MODE_ZEROING);
        }
        vector_f32 root, divisor;
        vmuls(root, total, 1.f / Channels, all, MODE_ZEROING);
        vadds(root, root, 1.e-6f, all, MODE_ZEROING);
        vsqrt(root, root, all, MODE_ZEROING);
        vdup(divisor, root, all, POS_LOWEST, MODE_ZEROING);
        #pragma unroll 4
        for (uint16_t i = 0; i < Channels / 64; ++i) {
            vector_bf16 raw, weight, rounded;
            vector_f32 value, scale, normalized;
            vlds(raw, x, i * 64, UNPK_B16);
            vlds(weight, gamma, i * 64, UNPK_B16);
            vcvt(value, raw, all, PART_EVEN);
            vcvt(scale, weight, all, PART_EVEN);
            bisheng::cce::simd::hp::vdiv(normalized, value, divisor, all, MODE_ZEROING);
            vmul(normalized, normalized, scale, all, MODE_ZEROING);
            vcvt(rounded, normalized, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(rounded, out, i * 64, PK_B32, all);
        }
    }
}
}  // namespace kimi_qa

__aicore__ inline void qa_rms(__gm__ bfloat16_t *raw, __gm__ bfloat16_t *gamma, __gm__ bfloat16_t *out,
                              int rows, int worker, int workers) {
    using namespace kimi_qa;
    if (worker >= rows)
        return;
    auto weights = reinterpret_cast<__ubuf__ bfloat16_t *>(0);
    copy_gm_to_ubuf_align_v2((__ubuf__ uint8_t *)weights, (__gm__ uint8_t *)gamma, 0, 1, RowBytes,
                             0, 0, false, 0, RowBytes, RowBytes);
    int slot = 0;
    for (int row = worker; row < rows; row += workers) {
        auto ev = static_cast<event_t>(slot);
        auto src = reinterpret_cast<__ubuf__ bfloat16_t *>((1 + 2 * slot) * RowBytes);
        auto dst = src + Channels;
        if (row >= 2 * workers)
            wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
        copy_gm_to_ubuf_align_v2((__ubuf__ uint8_t *)src, (__gm__ uint8_t *)(raw + row * Channels), 0, 1,
                                 RowBytes, 0, 0, false, 0, RowBytes, RowBytes);
        set_flag(PIPE_MTE2, PIPE_V, ev);
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        normalize_row(src, weights, dst);
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        copy_ubuf_to_gm_align_v2((__gm__ uint8_t *)(out + row * Channels), (__ubuf__ uint8_t *)dst, 0, 1,
                                 RowBytes, 0, RowBytes, RowBytes);
        if (row + 2 * workers < rows)
            set_flag(PIPE_MTE3, PIPE_MTE2, ev);
        slot ^= 1;
    }
    pipe_barrier(PIPE_ALL);
}
#endif
