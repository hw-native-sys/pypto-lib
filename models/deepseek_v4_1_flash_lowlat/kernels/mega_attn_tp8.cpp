// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
namespace {
enum Arg {
    QUERY, WINDOW, COMPRESSED, WINDOW_INDICES, COMPRESSED_INDICES, SINK, COSINE, SINE,
    WOA, SWA, WOB, SWB, PARTS, PAYLOAD, SCALES, QUANT, SCALES_B, PARTIAL, TOKENS, PRELOAD_MODE
};
} // namespace
#include "mega_attn_impl.hpp"

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    set_atomic_none();
    const int worker = get_block_idx(args);
    const int workers = get_block_num(args);
#if defined(__DAV_CUBE__)
    cube(args, worker, workers, args[PRELOAD_MODE]);
#elif defined(__DAV_VEC__)
    set_mask_norm();
    set_vector_mask(-1, -1);
    vector_project(args, worker, workers);
#endif
    pipe_barrier(PIPE_ALL);
}
