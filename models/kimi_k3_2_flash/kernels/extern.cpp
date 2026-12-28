// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#include "verify.hpp"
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

// The three FP32 scalar payloads follow the 30 tensor descriptors.
__aicore__ inline float scalar(Args args, int i) {
    return *reinterpret_cast<__gm__ float *>(args + i);
}

template <int Heads, int S> __aicore__ inline void launch(Args args, Grid grid) {
    int batch = tensor(args, 18)->shapes[0];
    int blocks = tensor(args, 22)->shapes[0];
    compute_verify<Heads, S>(
        grid, buffer<BF>(args, 28), buffer<uint8_t>(args, 0), buffer<uint8_t>(args, 1), buffer<uint8_t>(args, 2),
        buffer<uint8_t>(args, 3), buffer<BF>(args, 4), buffer<uint8_t>(args, 5), buffer<uint8_t>(args, 6),
        buffer<uint8_t>(args, 7), buffer<uint8_t>(args, 8), buffer<BF>(args, 9), buffer<BF>(args, 10),
        buffer<BF>(args, 11), buffer<uint8_t>(args, 12), buffer<uint8_t>(args, 13), buffer<float>(args, 14),
        buffer<uint8_t>(args, 15), buffer<uint8_t>(args, 16), buffer<float>(args, 17), buffer<BF>(args, 22),
        buffer<float>(args, 23), buffer<float>(args, 24), buffer<half>(args, 25), buffer<float>(args, 26),
        buffer<int>(args, 18), buffer<int>(args, 19), buffer<float>(args, 20), buffer<float>(args, 21),
        buffer<BF>(args, 27), buffer<uint8_t>(args, 29), scalar(args, 30), scalar(args, 31), scalar(args, 32),
        batch, blocks, tensor(args, 22)->strides[0], tensor(args, 23)->strides[0], tensor(args, 24)->strides[0],
        tensor(args, 25)->strides[0], tensor(args, 26)->strides[0]);
}
} // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
    set_atomic_none();
    // Use the logical SPMD worker and lane assigned by the runtime.
    Grid grid{get_block_idx(args), get_block_num(args), 0};
#ifdef __DAV_VEC__
    grid.lane = get_sub_block_id(args);
    set_mask_norm();
    set_vector_mask(-1, -1);
#endif
    if (tensor(args, 20)->shapes[0] == 64)
        launch<64, 8>(args, grid);
    else if (tensor(args, 24)->shapes[2] == 4)
        launch<8, 4>(args, grid);
    else
        launch<8, 8>(args, grid);
}
