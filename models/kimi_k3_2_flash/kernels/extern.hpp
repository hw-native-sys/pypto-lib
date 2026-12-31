// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include "cce.hpp"
#include "tensor.h"
#include "intrinsic.h"

namespace {
using Args = __gm__ int64_t *;

__aicore__ inline __gm__ Tensor *tensor(Args args, int i) {
    return reinterpret_cast<__gm__ Tensor *>(args[i]);
}

template <class T> __aicore__ inline __gm__ T *buffer(Args args, int i) {
    auto t = tensor(args, i);
    return reinterpret_cast<__gm__ T *>(t->buffer.addr) + t->start_offset;
}

// The FP32 scalar payloads follow all tensor descriptors.
__aicore__ inline float scalar(Args args, int i) {
    return *reinterpret_cast<__gm__ float *>(args + i);
}

__aicore__ inline Grid worker_grid(Args args) {
    set_atomic_none();
    // Use the logical SPMD worker and lane assigned by the runtime.
    Grid grid{get_block_idx(args), get_block_num(args), 0};
#ifdef __DAV_VEC__
    grid.lane = get_sub_block_id(args);
    set_mask_norm();
    set_vector_mask(-1, -1);
#endif
    return grid;
}
} // namespace
