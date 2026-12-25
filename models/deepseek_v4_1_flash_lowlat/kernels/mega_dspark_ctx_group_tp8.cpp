// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// One Cube and its first vector lane per cluster. Keep the other lane
// available to accept tokens and publish embeddings in parallel.
#include "mega_sync.hpp"
#define GROUP_DRAFT_CTX
#include "mega_dspark_context_kv_tp8.cpp"
#undef GROUP_DRAFT_CTX

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    set_atomic_none();
    const int worker = get_block_idx(args);
    const auto saved = get_ctrl();
#if defined(__DAV_CUBE__)
    set_ctrl(sbitset0(saved, pto::MAD_MODE_BIT));
    run_main_proj(args, worker);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
    mega_sync::aic_signal<3>();
    if (worker < 8) {
        mega_sync::aic_forward_to_aiv<3, 9, true, false>();
        mega_sync::aic_wait_aiv0<10, PIPE_FIX>();
    } else {
        mega_sync::aic_wait<3, PIPE_FIX>();
    }
    mega_sync::aic_signal<4>();
    if (worker < 24)
        run_kv_proj_3layers(args, worker, static_cast<int>(args[6]));
    else
        mega_sync::aic_wait<4, PIPE_FIX>();
#else
    if (worker < 8) {
        set_ctrl(sbitset0(saved, 60));
        set_mask_norm();
        set_vector_mask(-1, -1);
        wait_intra_block(PIPE_MTE2, 9);
        run_ctx_rms_norm(args, worker, static_cast<int>(args[7]));
        set_intra_block(PIPE_MTE3, 10);
    }
#endif
    pipe_barrier(PIPE_ALL);
    set_ctrl(saved);
}
