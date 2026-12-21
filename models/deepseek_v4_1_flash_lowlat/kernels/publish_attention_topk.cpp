// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#include <pto/pto-inst.hpp>
#include "tensor.h"
#include "intrinsic.h"

using namespace pto;

namespace {
constexpr int TOPK = 512;
using Indices = GlobalTensor<int32_t, TileShape2D<int32_t, 1, TOPK>, BaseShape2D<int32_t, 1, TOPK>>;

__aicore__ inline __gm__ int32_t* row_ptr(__gm__ int64_t* args, int slot, int row) {
    auto tensor = reinterpret_cast<__gm__ Tensor*>(args[slot]);
    return reinterpret_cast<__gm__ int32_t*>(tensor->buffer.addr) + tensor->start_offset + row * tensor->strides[0];
}
} // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
#if defined(__DAV_VEC__)
    set_atomic_none();
    set_mask_norm();
    set_vector_mask(-1, -1);
    Tile<TileType::Vec, int32_t, 1, TOPK> indices;
    TASSIGN(indices, 0);
    auto rows = reinterpret_cast<__gm__ Tensor*>(args[0])->shapes[0];
    for (int row = get_block_idx(args); row < rows; row += get_block_num(args)) {
        Indices src(row_ptr(args, 0, row));
        Indices dst(row_ptr(args, 1, row));
        TLOAD(indices, src);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        // The fused scan fills the whole scratch row with -2 on a visible NaN.
        if (indices.GetValue(0) == -2)
            trap();
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        TSTORE(dst, indices);
        pipe_barrier(PIPE_ALL);
    }
#endif
}
