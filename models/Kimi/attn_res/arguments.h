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

#ifdef KIMI_DIRECT_LAUNCH
// A direct CCE launch carries addresses and scalars by value. The field
// order matches each PyPTO entry, without GM tensor descriptors or offsets.
struct DirectArgs {
    uint64_t fields[9];
    uint32_t rows;
    uint32_t slots;
    uint32_t capacity;

    __aicore__ inline uint64_t operator[](int slot) const { return fields[slot]; }
};

namespace {
using TaskArgs = const DirectArgs&;

__aicore__ inline void refresh_task_args(TaskArgs) {}
__aicore__ inline uint32_t worker_id(TaskArgs) { return get_block_idx(); }
__aicore__ inline uint32_t worker_count(TaskArgs) { return get_block_num(); }
__aicore__ inline uint32_t token_count(TaskArgs args, int) { return args.rows; }
__aicore__ inline uint32_t history_capacity(TaskArgs args, int) { return args.capacity; }
__aicore__ inline uint32_t query_count(TaskArgs args) { return args.slots; }

template <typename T>
__aicore__ inline __gm__ T* data(TaskArgs args, int slot) {
    return reinterpret_cast<__gm__ T*>(args[slot]);
}
#else
#include <tensor.h>
#include <intrinsic.h>

namespace {
using TaskArgs = __gm__ int64_t*;

__aicore__ inline uint32_t worker_id(TaskArgs args) { return get_block_idx(args); }
__aicore__ inline uint32_t worker_count(TaskArgs args) { return get_block_num(args); }
__aicore__ inline uint32_t token_count(TaskArgs args, int slot) {
    return reinterpret_cast<__gm__ Tensor*>(args[slot])->shapes[0];
}
__aicore__ inline uint32_t history_capacity(TaskArgs args, int slot) {
    return reinterpret_cast<__gm__ Tensor*>(args[slot])->shapes[1];
}
__aicore__ inline uint32_t query_count(TaskArgs args) {
    return reinterpret_cast<__gm__ Tensor*>(args[1])->shapes[0];
}

// A5 host graphs can reuse the same GM addresses for different shapes and
// scalar arguments. Refresh the scalar cache before reading any task metadata.
__aicore__ inline void refresh_task_args(TaskArgs args) {
    dcci(args, ENTIRE_DATA_CACHE);
    dsb(DSB_ALL);
}

template <typename T>
__aicore__ inline __gm__ T* data(TaskArgs args, int slot) {
    auto* tensor = reinterpret_cast<__gm__ Tensor*>(args[slot]);
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}
#endif
}  // namespace
