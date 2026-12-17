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
    int b = get_block_idx(args);
    bool latent = b < Q / 64;
    int tile = latent ? b : b - Q / 64;
    auto old = get_ctrl();
#ifdef __DAV_CUBE__
    set_ctrl(sbitset0(old, 51));
    auto w = arg(args, latent ? 2 : 4);
    auto scale = arg(args, latent ? 3 : 5);
    project<D, 64, 512>(arg(args, 0), arg(args, 1), w, scale, tile);
    post<64>();
#else
    int lane = get_sub_block_id(args);
    auto dst = arg<bfloat16_t>(args, latent ? 6 : 8);
    int width = latent ? Q : KV;
    wait_intra_block(PIPE_V, 1);
    round64((__ubuf__ float *)Result, (__ubuf__ uint16_t *)Out, (__ubuf__ float *)Stat);
    order<PIPE_V, PIPE_MTE3>();
    to_gm((bytes)(dst + lane * 4 * width + tile * 64), Out, 4, 128, width * 2);
    if (latent)
        to_gm((bytes)(arg<float>(args, 7) + tile * 16 + lane * 4), Stat, 1, 16, 16);
    set_intra_block(PIPE_MTE3, 2);
#endif
    pipe_barrier(PIPE_ALL);
    set_ctrl(old);
}
