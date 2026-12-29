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
static_assert(offsetof(AscK7StepCarry, target_norm_ready) + sizeof(uint64_t) <= 64);

#if defined(__CCE_AICORE__)
#include <pto/pto-inst.hpp>
#include "tensor.h"

__aicore__ inline uint64_t asc_k7_int64_view(const __gm__ int64_t* args, int index) {
    const auto* tensor = reinterpret_cast<const __gm__ Tensor*>(args[index]);
    // Simpler counts the offset in elements, and both views contain INT64 words.
    return tensor->buffer.addr + tensor->start_offset * sizeof(uint64_t);
}

__aicore__ inline const __gm__ uint64_t* asc_k7_handles(const __gm__ int64_t* args) {
    return reinterpret_cast<const __gm__ uint64_t*>(asc_k7_int64_view(args, 0));
}

__aicore__ inline __gm__ AscK7StepCarry* asc_k7_carry(const __gm__ int64_t* args) {
    auto* carry = reinterpret_cast<__gm__ AscK7StepCarry*>(asc_k7_int64_view(args, 1));
    dcci(reinterpret_cast<__gm__ uint64_t*>(carry), cache_line_t::SINGLE_CACHE_LINE);
    dsb(DSB_DDR);
    return carry;
}

__aicore__ inline void asc_k7_flush_carry(__gm__ AscK7StepCarry* carry) {
    dcci(reinterpret_cast<__gm__ uint64_t*>(carry), cache_line_t::SINGLE_CACHE_LINE, dcci_dst_t::CACHELINE_OUT);
    dsb(DSB_DDR);
}

__aicore__ inline void asc_k7_exit_fence() {
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
}
#endif
