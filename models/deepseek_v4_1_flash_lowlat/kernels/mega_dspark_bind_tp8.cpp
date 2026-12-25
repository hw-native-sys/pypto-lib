// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Only immutable graph inputs live across the binding and draft launches.
#include "mega_dspark_group.hpp"

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    const int layer = get_block_idx(args);
    const int banks = static_cast<int>(args[17]);
    const int bank = layer % banks;
    auto dst = draft_group::weights(args, 16, layer);
#pragma unroll
    for (int i = 0; i < draft_group::WeightCount; ++i) {
        auto t = reinterpret_cast<__gm__ Tensor*>(args[i]);
        const int bytes = i == 0 || i == 4 ? 2 : (i <= 5 ? 4 : 1);
        const uint64_t step = static_cast<uint64_t>(t->shapes[0] / banks) * t->strides[0];
        st_dev(static_cast<uint64_t>(t->buffer.addr) + (t->start_offset + bank * step) * bytes, dst + i, 0);
    }
    dsb(DSB_DDR);
}
