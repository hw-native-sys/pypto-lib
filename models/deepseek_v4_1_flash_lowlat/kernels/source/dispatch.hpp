// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

#include <cstdint>
#include <pto/pto-inst.hpp>
#include "tensor.h"
#include "intrinsic.h"
#include "arguments.hpp"

#include "../mega_mesh_index_prolog_tp8.cpp"
#if MLA_SOURCE_MODE != 0
namespace compression {
#include "../mega_source_compress_index_tp8.cpp"
}
#endif
#include "indexer.hpp"

namespace source_task {
__aicore__ inline void dispatch(Raw args) {
    set_atomic_none();
    const int worker = get_block_idx(args);
    if (get_block_num(args) != 32 || args[Tokens] != 8 || unsigned(args[Source]) >= 8) {
        trap();
        return;
    }
    // One acquire covers the binder row, peer roots, B1 lengths, slots
    // and page table. They remain immutable through the last selection.
    dcci((__gm__ void*)0, ENTIRE_DATA_CACHE);
    dsb(DSB_DDR);
#if defined(__DAV_CUBE__)
    prolog_cube(args, worker, 8, MLA_SOURCE_MODE);
#if MLA_SOURCE_MODE != 0
    // CMP_KV and CMP_SCORE are FIX outputs. Only V0 token owners read
    // them. INDEX_WK can load on MTE2 before the remote FIX quorum.
    mega_sync::aic_signal<compression::SRC_AIC_CMP_DONE>();
    mega_sync::aic_wait<compression::SRC_AIC_CMP_DONE, PIPE_FIX>();
    if (worker < 8) set_intra_block(PIPE_FIX, compression::SRC_LOCAL_CMP_READY);
    PtoSetWaitFlag<PIPE_MTE1, PIPE_MTE2>();
    compression::source_cube(args, worker, MLA_SOURCE_MODE == 2, true);
#endif
    // Release each bank separately. The history prefetch can start
    // after the final L1 extract, before the index-key FIX quorum.
    PtoSetWaitFlag<PIPE_MTE1, PIPE_MTE2>();
    PtoSetWaitFlag<PIPE_M, PIPE_MTE1>();
    PtoSetWaitFlag<PIPE_FIX, PIPE_M>();
#else
    const auto saved = get_ctrl();
    set_mask_norm();
    set_vector_mask(-1, -1);
    set_ctrl(sbitset0(saved, 60));
    prolog_vector(args, worker, 8);
    pipe_barrier(PIPE_ALL);
#if MLA_SOURCE_MODE != 0
    set_ctrl(sbitset0(saved, 60));
#if MLA_SOURCE_MODE == 2
    const int state_blocks = tensor(args, State)->shapes[0];
#else
    constexpr int state_blocks = 0;
#endif
    compression::source_vector(args, worker, 8, state_blocks, MLA_SOURCE_MODE == 2, true);
    pipe_barrier(PIPE_ALL);
#endif
    set_ctrl(saved);
    // This vote orders each lane's four-byte scale and payload before
    // a Cube reader can touch a page containing an appended key.
    mega_sync::aiv_signal_after_scalar<InputsReady>();
    mega_sync::aiv_forward_to_aic<InputsReady, InputsLocal>(get_sub_block_id(args) == 0);
#endif
    run_indexer(args, worker);
    pipe_barrier(PIPE_ALL);
}
} // namespace source_task

extern "C" __aicore__ __attribute__((minsize)) void kernel_entry(__gm__ int64_t* args) {
    source_task::dispatch(args);
}
