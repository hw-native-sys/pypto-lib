// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#include "dense.hpp"
extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
    using namespace fast;
    using namespace fast::dense;
    int tile = get_block_idx(args);
    auto old = get_ctrl();
#ifdef __DAV_CUBE__
    set_ctrl(sbitset0(old, 51));
    project<Q, 128, 256>(arg(args, 0), arg(args, 1), arg(args, 2), arg(args, 3), tile);
    post<128>();
#else
    int lane = get_sub_block_id(args);
    bool rope = tile % 4 == 3;
    if (rope) {
        to_ub(Cos, (bytes)(arg<float>(args, 4) + lane * 128), 512);
        to_ub(Sin, (bytes)(arg<float>(args, 5) + lane * 128), 512);
        order<PIPE_MTE2, PIPE_V>();
    }
    wait_intra_block(PIPE_V, 1);
    if (rope)
        query<true>((__ubuf__ float *)Result, (__ubuf__ uint16_t *)Out, (__ubuf__ float *)Cos,
                    (__ubuf__ float *)Sin);
    else
        query<false>((__ubuf__ float *)Result, (__ubuf__ uint16_t *)Out, (__ubuf__ float *)Cos,
                     (__ubuf__ float *)Sin);
    order<PIPE_V, PIPE_MTE3>();
    to_gm((bytes)(arg<bfloat16_t>(args, 6) + lane * 4 * H + tile * 128), Out, 4, 256, H * 2);
    set_intra_block(PIPE_MTE3, 2);
#endif
    pipe_barrier(PIPE_ALL);
    set_ctrl(old);
}
