// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include "index_merge_common.hpp"

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
#ifdef __DAV_VEC__
    auto* local = phase2_data<int32_t>(args, 0);
    auto* request = phase2_data<int32_t>(args, 1);
    auto* pages = phase2_data<int32_t>(args, 2);
    auto* out = phase2_data<int32_t>(args, 3);
    auto* window = phase2_data<int32_t>(args, 4);
    auto* state = phase2_data<int32_t>(args, 5);
    const int rows = args[6], keep = args[7], sources = args[8];
    const int owner = args[14], offset = args[15], lanes = args[16];
    dcci(state, SINGLE_CACHE_LINE);
    const int lane = (state[0] + offset - 1) % lanes;
    auto* candidates = window + lane * sources * rows * 2 * keep;
    const int row = get_block_idx(args);
    if (keep == 512) {
        merge<512>(candidates, request, pages, out, rows, sources, args[9], args[10], args[11],
                   args[12], args[13], row, local, owner);
    } else {
        merge<2048>(candidates, request, pages, out, rows, sources, args[9], args[10], args[11],
                    args[12], args[13], row, local, owner);
    }
#endif
}
