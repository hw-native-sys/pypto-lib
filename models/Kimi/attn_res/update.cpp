// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// One A5 vector worker owns complete rows of a single Kimi AttnRes slot.
#include <cstdint>
#include <tensor.h>
#include <intrinsic.h>
#include <c_api/asc_simd.h>

namespace {
constexpr uint32_t D = 7168;
constexpr uint32_t VL = 64;
constexpr uint32_t FP = D * sizeof(float);
constexpr uint32_t BF = D * sizeof(bfloat16_t);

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

__simd_callee__ inline vector_float rms(vector_float squares, float eps, vector_bool mask) {
    vector_float value;
    asc_reduce_sum(value, squares, mask);
    asc_mul_scalar(value, value, 1.0f / D, mask);
    asc_add_scalar(value, value, eps, mask);
    asc_sqrt(value, value, mask);
    return value;
}

// Each pair of 64-lane vectors feeds two independent dot and square accumulators.
__simd_callee__ inline void accumulate(__ubuf__ float* p, __ubuf__ bfloat16_t* delta,
                                        __ubuf__ float* query, vector_float& dot, vector_float& squares,
                                        vector_bool mask) {
    vector_float x, q;
    asc_loadalign(x, p);
    asc_loadalign(q, query);
    asc_add(x, x, widen(delta, mask), mask);
    asc_storealign(p, x, mask);
    asc_mula(dot, x, q, mask);
    asc_mula(squares, x, x, mask);
}

__simd_vf__ inline void update_score(__ubuf__ float* p, __ubuf__ bfloat16_t* delta, __ubuf__ float* query,
                                     __ubuf__ float* score, float eps) {
    auto mask = asc_create_mask_b32(PAT_ALL);
    vector_float dot0, dot1, ss0, ss1;
    asc_duplicate_scalar(dot0, 0.0f, mask);
    asc_duplicate_scalar(dot1, 0.0f, mask);
    asc_duplicate_scalar(ss0, 0.0f, mask);
    asc_duplicate_scalar(ss1, 0.0f, mask);
    #pragma unroll 2
    for (uint32_t i = 0; i < D; i += 2 * VL) {
        accumulate(p + i, delta + i, query + i, dot0, ss0, mask);
        accumulate(p + i + VL, delta + i + VL, query + i + VL, dot1, ss1, mask);
    }
    vector_float total, c;
    asc_add(dot0, dot0, dot1, mask);
    asc_add(ss0, ss0, ss1, mask);
    asc_reduce_sum(total, dot0, mask);
    asc_div(c, total, rms(ss0, eps, mask), mask);
    asc_storealign_1st(score, c);
}

// Accumulate squares of the rounded BF16 mixture before releasing the registers.
__simd_callee__ inline void mix_chunk(__ubuf__ float* p, __ubuf__ float* numerator, __ubuf__ bfloat16_t* h,
                                      vector_float a, vector_float b, vector_float& squares, vector_bool mask) {
    vector_float x, o;
    vector_bfloat16_t rounded;
    asc_loadalign(x, p);
    asc_loadalign(o, numerator);
    asc_mul(x, x, b, mask);
    asc_mula(x, o, a, mask);
    asc_float2bfloat16_rn(rounded, x, mask);
    store_bf16(h, rounded, mask);
    asc_bfloat162float(x, rounded, mask);
    asc_mula(squares, x, x, mask);
}

// Stats occupy separate 32-byte lines for M, Z and the current score.
__simd_vf__ inline void merge_and_normalize(__ubuf__ float* p, __ubuf__ float* numerator, __ubuf__ float* stats,
                              __ubuf__ bfloat16_t* h, __ubuf__ bfloat16_t* gamma, float eps) {
    auto mask = asc_create_mask_b32(PAT_ALL);
    vector_float m, z, c, shift, a, b, inv;
    asc_loadalign_brc(m, stats);
    asc_loadalign_brc(z, stats + 8);
    asc_loadalign_brc(c, stats + 16);
    asc_max(shift, m, c, mask);
    asc_exp_sub(a, m, shift, mask);
    asc_exp_sub(b, c, shift, mask);
    asc_mul(z, z, a, mask);
    asc_add(z, z, b, mask);
    asc_duplicate_scalar(inv, 1.0f, mask);
    asc_div(inv, inv, z, mask);
    asc_mul(a, a, inv, mask);
    asc_mul(b, b, inv, mask);
    vector_float ss0, ss1;
    asc_duplicate_scalar(ss0, 0.0f, mask);
    asc_duplicate_scalar(ss1, 0.0f, mask);
    #pragma unroll 2
    for (uint32_t i = 0; i < D; i += 2 * VL) {
        mix_chunk(p + i, numerator + i, h + i, a, b, ss0, mask);
        mix_chunk(p + i + VL, numerator + i + VL, h + i + VL, a, b, ss1, mask);
    }
    asc_add(ss0, ss0, ss1, mask);
    asc_duplicate_scalar(inv, 1.0f, mask);
    asc_div(inv, inv, rms(ss0, eps, mask), mask);
    vector_float scale;
    asc_duplicate(scale, inv, mask);

    // All stores of h precede the final BF16 read/scale/write pass.
    asc_mem_bar(VST_VLD);
    #pragma unroll 4
    for (uint32_t i = 0; i < D; i += VL) {
        auto x = widen(h + i, mask);
        vector_bfloat16_t y;
        asc_mul(x, x, scale, mask);
        asc_mul(x, x, widen(gamma + i, mask), mask);
        asc_float2bfloat16_rn(y, x, mask);
        store_bf16(h + i, y, mask);
    }
}
}  // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    const uint32_t rows = reinterpret_cast<__gm__ Tensor*>(args[0])->shapes[0];
    const float score_eps = __builtin_bit_cast(float, static_cast<uint32_t>(args[8]));
    const float norm_eps = __builtin_bit_cast(float, static_cast<uint32_t>(args[9]));
    const uint64_t ctrl = get_ctrl();
    asc_sync_pipe(PIPE_ALL);
    asc_init();

    auto* query = reinterpret_cast<__ubuf__ float*>(0);
    auto* gamma = reinterpret_cast<__ubuf__ bfloat16_t*>(FP);
    constexpr uint32_t row_bytes = 2 * FP + BF + 96;
    static_assert(FP + BF + 2 * row_bytes <= 240 * 1024);
    load(query, data<float>(args, 1), FP);
    const uint32_t first = get_block_idx(args);
    const uint32_t step = get_block_num(args);
    uint32_t tile = 0;
    for (uint32_t row = first; row < rows; row += step, ++tile) {
        const auto slot = static_cast<event_t>(tile & 1);
        const uint32_t base = FP + BF + (tile & 1) * row_bytes;
        auto* p = reinterpret_cast<__ubuf__ float*>(base);
        auto* h = reinterpret_cast<__ubuf__ bfloat16_t*>(base + FP);
        auto* numerator = reinterpret_cast<__ubuf__ float*>(base + FP + BF);
        auto* stats = reinterpret_cast<__ubuf__ float*>(base + 2 * FP + BF);
        const uint64_t offset = static_cast<uint64_t>(row) * D;
        auto* partial = data<float>(args, 6) + offset;
        if (tile >= 2) asc_sync_wait(PIPE_MTE3, PIPE_MTE2, slot);
        load(p, partial, FP);
        load(h, data<bfloat16_t>(args, 0) + offset, BF);
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
        update_score(p, h, query, stats + 16, score_eps);

        // MTE3 and the merge both read p. No GM round trip for the mixed h.
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        store(partial, p, FP);
        if (tile == 0) load(gamma, data<bfloat16_t>(args, 5), BF);
        load(numerator, data<float>(args, 2) + offset, FP);
        load(stats, data<float>(args, 3) + row, sizeof(float));
        load(stats + 8, data<float>(args, 4) + row, sizeof(float));
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID1);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID1);
        asc_sync_pipe(PIPE_V);
        merge_and_normalize(p, numerator, stats, h, gamma, norm_eps);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID1);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID1);
        store(data<bfloat16_t>(args, 7) + offset, h, BF);
        if (row + 2 * step < rows) asc_sync_notify(PIPE_MTE3, PIPE_MTE2, slot);
    }
    asc_sync_pipe(PIPE_ALL);
    asc_sync();
    set_ctrl(ctrl);
}
