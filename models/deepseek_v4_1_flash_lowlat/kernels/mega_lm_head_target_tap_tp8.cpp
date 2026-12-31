// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Target verification and the independent, replicated Draft tap projection.
#define LM_HEAD_TARGET_TAP
#include "mega_lm_head_project_tp8.cpp"
namespace context {
#include "mega_dspark_context_kv_tp8.cpp"
}
#undef LM_HEAD_TARGET_TAP

#include "lm_head/acceptance.hpp"
#include "lm_head/target_tap.hpp"

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    set_atomic_none();
    const auto saved = get_ctrl();
    const int worker = get_block_idx(args);
    const int rank = static_cast<int>(args[RANK]);
#ifdef __DAV_CUBE__
    set_ctrl(sbitset0(saved, pto::MAD_MODE_BIT));
    tap_schedule::cube(args, worker, rank);
#else
    set_mask_norm();
    set_vector_mask(-1, -1);
    set_ctrl(sbitset0(saved, 60));
    tap_schedule::vector(args, worker, get_sub_block_id(args), rank);
#endif
    pipe_barrier(PIPE_ALL);
    set_ctrl(saved);
}
