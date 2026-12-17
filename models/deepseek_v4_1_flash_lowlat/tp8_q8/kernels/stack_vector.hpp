// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
namespace fast::stacked {
#ifdef __DAV_VEC__
__aicore__ inline void finish_latent(args_t a, int group, int lane) {
    const bool query = group < 20;
    const int col = query ? group : group - 20;
    int stride = query ? dense::Q : dense::KV;
    set_intra_block(PIPE_S, 6);
    wait_intra_block(PIPE_V, 1);
    dense::round64((__ubuf__ float *)dense::Result, (__ubuf__ uint16_t *)dense::Out,
                   (__ubuf__ float *)dense::Stat);
    order<PIPE_V, PIPE_MTE3>();
    to_gm((bytes)(arg<bfloat16_t>(a, query ? 6 : 8) + lane * 4 * stride + col * 64), dense::Out, 4, 128,
          stride * 2);
    if (query)
        to_gm((bytes)(arg<float>(a, 7) + col * 16 + lane * 4), dense::Stat, 1, 16, 16);
    set_intra_block(PIPE_MTE3, 2);
}

__aicore__ inline void finish_q(args_t a, int group, int lane, args_t attention) {
    using namespace dense;
    bool rope = (group & 3) == 3;
    set_intra_block(PIPE_S, 4);
    if (rope)
        prefix::window_ahead(attention, group / 4, lane);
    if (rope) {
        to_ub(Cos, (bytes)(arg<float>(a, 4) + lane * 128), 512);
        to_ub(Sin, (bytes)(arg<float>(a, 5) + lane * 128), 512);
        order<PIPE_MTE2, PIPE_V>();
    }
    wait_intra_block(PIPE_V, 1);
    if (rope) {
        // The Q_B FIX result releases the old matrix in low L1. Write
        // both window halves before the existing Q_B store barrier.
        order<PIPE_V, PIPE_MTE3>(1);
        copy_ubuf_to_cbuf((block)(uint64_t)(lane * 2048), (row)online::Temp, 0, 32, 64, 1, 64);
    }
    if (rope)
        query<true>((__ubuf__ float *)Result, (__ubuf__ uint16_t *)Out, (__ubuf__ float *)Cos,
                    (__ubuf__ float *)Sin);
    else
        query<false>((__ubuf__ float *)Result, (__ubuf__ uint16_t *)Out, (__ubuf__ float *)Cos,
                     (__ubuf__ float *)Sin);
    order<PIPE_V, PIPE_MTE3>();
    to_gm((bytes)(arg<bfloat16_t>(a, 6) + lane * 4 * H + group * 128), Out, 4, 256, H * 2);
    set_intra_block(PIPE_MTE3, 2);
}
#endif
} // namespace fast::stacked
