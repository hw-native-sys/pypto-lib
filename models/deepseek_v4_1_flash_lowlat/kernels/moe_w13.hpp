// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once

#include "activation_mxfp8_m16.hpp"
#include "routed_panels.hpp"

namespace dsv41 {
template <int NT>
__aicore__ inline void project_and_activate(
    __gm__ F* a, __gm__ S* as, __gm__ uint8_t* w1, __gm__ S* s1, __gm__ uint8_t* w3, __gm__ S* s3,
    __gm__ int32_t* tokens, __gm__ float* weights, __gm__ F* out, __gm__ uint8_t* out_scale,
    int k, int n, int col, int rows, int valid, bool reuse_a)
{
#ifdef __DAV_CUBE__
    Acc<NT> acc;
    TASSIGN(acc, 0);
    stream_projection_acc<NT>(acc, a, as, s1, k, n, col, reuse_a);
    deliver_swiglu(acc, SwiGLUGateUb, SwiGLUGateReady);
    stream_projection_acc<NT>(acc, a, as, s3, k, n, col, true);
    deliver_swiglu(acc, SwiGLUUpUb, SwiGLUUpReady);
    wait_intra_block(PIPE_FIX, SwiGLUDone);
    if constexpr (NT > KTile) wait_intra_block(PIPE_FIX, SwiGLUDone + LaneEventOffset);
#elif defined(__DAV_VEC__)
    stream_weight<NT>(w1 + col * (k / 2), k);
    stream_weight<NT>(w3 + col * (k / 2), k);
    const int lane = get_subblockid();
    if (NT == KTile && lane != 0) return;
    wait_intra_block(PIPE_V, SwiGLUGateReady);
    wait_intra_block(PIPE_V, SwiGLUUpReady);
    constexpr int Cols = NT == KTile ? NT : NT / 2;
    write_swiglu<Cols>(weights, tokens, out, out_scale, rows, n, col + lane * Cols, valid);
#endif
}
}  // namespace dsv41
