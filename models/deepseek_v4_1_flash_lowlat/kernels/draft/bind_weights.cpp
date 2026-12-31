// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// One row per draft layer. Only graph-lifetime input addresses cross the task boundary.
#include <cstdint>
#include <pto/pto-inst.hpp>
#include "tensor.h"
#include "intrinsic.h"

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    const int layer = get_block_idx(args);
    const int banks = static_cast<int>(args[17]);
    const int bank = banks == 1 ? 0 : layer;
    auto ws = reinterpret_cast<__gm__ Tensor*>(args[16]);
    auto dst = reinterpret_cast<__gm__ uint64_t*>(
                   reinterpret_cast<__gm__ uint8_t*>(ws->buffer.addr) + ws->start_offset + args[18]) +
               layer * 16;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        auto t = reinterpret_cast<__gm__ Tensor*>(args[i]);
        const int bytes = i == 0 || i == 4 ? 2 : (i <= 5 ? 4 : 1);
        const uint64_t step = static_cast<uint64_t>(t->shapes[0] / 3) * t->strides[0];
        st_dev(static_cast<uint64_t>(t->buffer.addr) + (t->start_offset + bank * step) * bytes, dst + i, 0);
    }
    dsb(DSB_DDR);
}
