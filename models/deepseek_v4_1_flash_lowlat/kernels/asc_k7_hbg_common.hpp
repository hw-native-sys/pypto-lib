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
#include <type_traits>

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

template <typename T>
__aicore__ inline T asc_k7_load(const __gm__ T* value) {
    static_assert(sizeof(T) == sizeof(uint32_t) || sizeof(T) == sizeof(uint64_t));
    using Word = std::conditional_t<sizeof(T) == sizeof(uint64_t), uint64_t, uint32_t>;
    auto* word = reinterpret_cast<__gm__ Word*>(const_cast<__gm__ T*>(value));
    return static_cast<T>(__builtin_cce_ld_dev(word, 0));
}

__aicore__ inline uint64_t asc_k7_int64_view(const __gm__ int64_t* args, int index) {
    const auto* tensor = reinterpret_cast<const __gm__ Tensor*>(asc_k7_load(args + index));
    // Simpler counts the offset in elements, and both views contain INT64 words.
    return asc_k7_load(&tensor->buffer.addr) + asc_k7_load(&tensor->start_offset) * sizeof(uint64_t);
}

struct AscK7Handles {
    const __gm__ uint64_t* words;

    __aicore__ inline uint64_t operator[](int index) const {
        return asc_k7_load(words + index);
    }
};

__aicore__ inline AscK7Handles asc_k7_handles(const __gm__ int64_t* args) {
    return {reinterpret_cast<const __gm__ uint64_t*>(asc_k7_int64_view(args, 0))};
}

__aicore__ inline __gm__ AscK7StepCarry* asc_k7_carry(const __gm__ int64_t* args) {
    return reinterpret_cast<__gm__ AscK7StepCarry*>(asc_k7_int64_view(args, 1));
}

__aicore__ inline void asc_k7_exit_fence() {
    // Drain native writes and L1 preloads before returning to the calendar.
    // Simpler issues its DDR fence after the call and before publishing completion.
    pipe_barrier(PIPE_ALL);
}
#endif
