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
    const int tokens = static_cast<int>(args[TOKENS]);
    if (workers != 32 || tokens < 0 || tokens > 8) {
        trap();
        return;
    }
#if defined(__DAV_CUBE__)
    if (dspark::WIDTH == 7 && tokens == 8)
        split_attention::standalone_cube<true>(args, worker, PARTS, PARTIAL, data<BF>(args, PARTIAL), 8);
    else
        split_attention::standalone_cube<false>(args, worker, PARTS, PARTIAL, data<BF>(args, PARTIAL), tokens);
#elif defined(__DAV_VEC__)
    set_mask_norm();
    set_vector_mask(-1, -1);
    if (dspark::WIDTH == 7 && tokens == 8)
        split_attention::standalone_vector<true>(args, worker, PARTS, PARTIAL, COMPRESSED, COMPRESSED_INDICES, 8);
    else
        split_attention::standalone_vector<false>(args, worker, PARTS, PARTIAL, COMPRESSED, COMPRESSED_INDICES, tokens);
#endif
    pipe_barrier(PIPE_ALL);
}
