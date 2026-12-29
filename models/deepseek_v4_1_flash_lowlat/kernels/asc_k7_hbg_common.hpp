// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

#include <cstddef>
#include <cstdint>

struct alignas(64) AscK7StepCarry {
    uint32_t hc_base;
    uint32_t rows;
    uint32_t active_u_sum;
    uint32_t faults;
    uint32_t hc_fused_hits;
    uint32_t hc_failed;
    uint32_t draft_mode;
    uint32_t step_idx;
    uint64_t target_norm_ready;
    uint64_t reserved[11];
};
static_assert(sizeof(AscK7StepCarry) == 128);
static_assert(alignof(AscK7StepCarry) == 64 && offsetof(AscK7StepCarry, target_norm_ready) == 32);

#if defined(__CCE_AICORE__)
#include <pto/pto-inst.hpp>
#include "tensor.h"

__aicore__ inline const __gm__ uint64_t* asc_k7_handles(const __gm__ int64_t* args) {
    const auto* tensor = reinterpret_cast<const __gm__ Tensor*>(args[0]);
    // Simpler's start_offset counts elements. The handles tensor contains INT64 words.
    const auto byte_offset = tensor->start_offset * sizeof(uint64_t);
    const auto* bytes = reinterpret_cast<const __gm__ uint8_t*>(tensor->buffer.addr) + byte_offset;
    const auto* handles = reinterpret_cast<const __gm__ uint64_t*>(bytes);
    dcci(handles, cache_line_t::SINGLE_CACHE_LINE);
    dsb(DSB_DDR);
    return handles;
}

__aicore__ inline __gm__ AscK7StepCarry* asc_k7_carry(const __gm__ int64_t* args) {
    const auto* tensor = reinterpret_cast<const __gm__ Tensor*>(args[1]);
    const auto byte_offset = tensor->start_offset * sizeof(uint64_t);
    auto* bytes = reinterpret_cast<__gm__ uint8_t*>(tensor->buffer.addr) + byte_offset;
    auto* words = reinterpret_cast<__gm__ uint64_t*>(bytes);
    dcci(words, cache_line_t::SINGLE_CACHE_LINE);
    dcci(words + 8, cache_line_t::SINGLE_CACHE_LINE);
    dsb(DSB_DDR);
    return reinterpret_cast<__gm__ AscK7StepCarry*>(words);
}

__aicore__ inline void asc_k7_flush_carry(__gm__ AscK7StepCarry* carry) {
    auto* words = reinterpret_cast<__gm__ uint64_t*>(carry);
    dcci(words, cache_line_t::SINGLE_CACHE_LINE, dcci_dst_t::CACHELINE_OUT);
    dcci(words + 8, cache_line_t::SINGLE_CACHE_LINE, dcci_dst_t::CACHELINE_OUT);
    dsb(DSB_DDR);
}

__aicore__ inline void asc_k7_exit_fence() {
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
}
#endif
