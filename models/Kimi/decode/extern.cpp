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
    int batch = tensor(args, 9)->shapes[0];
    // The FP32 epsilon follows 20 tensor descriptors.
    float eps = *reinterpret_cast<__gm__ float *>(args + 20);
    compute_verify(grid, buffer<BF>(args, 0), buffer<BF>(args, 1), buffer<BF>(args, 2), buffer<BF>(args, 3),
                   buffer<BF>(args, 4), buffer<BF>(args, 5), buffer<float>(args, 6), buffer<BF>(args, 7),
                   buffer<BF>(args, 8), buffer<BF>(args, 13), buffer<float>(args, 14), buffer<half>(args, 15),
                   buffer<half>(args, 16), buffer<float>(args, 17), buffer<int32_t>(args, 9),
                   buffer<int32_t>(args, 10), buffer<float>(args, 11), buffer<float>(args, 12),
                   buffer<BF>(args, 18), buffer<BF>(args, 19), -5.f, eps, batch / TP);
}
