// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// TP8 routed experts with prepacked FP4 panels. The mixed launch owns both
// matrix products so that vector lanes can feed L1 directly through TPipe.
namespace {
enum Arg { X, SX, W13, S13, W2, S2, IDS, COUNT, COEFF, SHARED_X, SHARED_SX, SHARED_W, SHARED_SW, Y, SY, OUT };
constexpr bool PRELOADED = false;
constexpr int SHARED_X_OFFSET = 0;
constexpr int Y_OFFSET = 0;
} // namespace
#include "routed_nz_impl.hpp"

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    set_atomic_none();
    dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
    int worker = get_block_idx(args);
    int workers = get_block_num(args);
    int used = data<int32_t>(args, COUNT)[0];
    W13Pipe w13(nullptr, 0, 0);
    YPipe y(nullptr, Y_PIPE_BASE, Y_PIPE_BASE);
    OutPipe out(nullptr, OUT_PIPE_BASE, OUT_PIPE_BASE);
#if defined(__DAV_CUBE__)
    set_ctrl(sbitset0(get_ctrl(), pto::MAD_MODE_BIT));
    set_intra_block(PIPE_MTE1, 14);
    set_intra_block(PIPE_MTE1, 30);
    project(args, worker, workers, used, w13, y, out);
#elif defined(__DAV_VEC__)
    set_ctrl(sbitset1(get_ctrl(), 60));
    set_mask_norm();
    set_vector_mask(-1, -1);
    wait_intra_block(PIPE_MTE3, 14);
    activate(args, worker, workers, used, w13, y, out, data<bfloat16_t>(args, OUT));
#endif
    pipe_barrier(PIPE_ALL);
}
