// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Keep 4 cores available to the independent HC projection while the other
// 28 process 12 router and 16 shared-expert blocks. Two larger jobs first.

#include "dense.hpp"
extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
#ifdef __DAV_CUBE__
    using namespace fast;
    using namespace fast::dense;
    int id = get_block_idx(args), side = id & 1;
    auto old = get_ctrl();
    set_ctrl(sbitset0(old, 51));
    auto w = arg(args, 2 + 2 * side), s = arg(args, 3 + 2 * side);
    auto y = arg<bfloat16_t>(args, 6 + side);
    if (id < 2) {
        project<D, 64, 512>(arg(args, 0), arg(args, 1), w, s, 0);
        store<320, 64>(y, 0);
    } else {
        int tile = id / 2 + 1;
        project<D, 32, 640>(arg(args, 0), arg(args, 1), w, s, tile);
        store<320, 32>(y, tile);
    }
    pipe_barrier(PIPE_ALL);
    set_ctrl(old);
#endif
}
