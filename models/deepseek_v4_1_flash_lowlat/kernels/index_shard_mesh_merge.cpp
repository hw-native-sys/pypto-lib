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
    auto* signal = phase2_data<int32_t>(args, 6);
    const int rows = args[7], keep = args[8], sources = args[9];
    const int owner = args[15], offset = args[16], lanes = args[17], section = args[18];
    dcci(state, SINGLE_CACHE_LINE);
    const int epoch = state[0] + offset;
    const int lane = (epoch - 1) % lanes;
    const ShardEpoch ready{args[19] ? signal + (lane * 3 * sources + section) * 32 : nullptr, owner, epoch};
    auto* candidates = window + lane * sources * rows * 2 * keep;
    const int row = get_block_idx(args);
    if (keep == 512) {
        merge<512>(candidates, request, pages, out, rows, sources, args[10], args[11], args[12],
                   args[13], args[14], row, local, owner, ready);
    } else {
        merge<2048>(candidates, request, pages, out, rows, sources, args[10], args[11], args[12],
                    args[13], args[14], row, local, owner, ready);
    }
#endif
}
