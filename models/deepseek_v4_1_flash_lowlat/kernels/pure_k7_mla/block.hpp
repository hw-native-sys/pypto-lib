// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include <pto/pto-inst.hpp>
#define K7_SOURCE K7_BLOCK
#include "../pure_k7_source/arguments.hpp"
// Allocate the one-shot scalar section first. Keep the repeated
// functions and their vector threads adjacent in the linked image.
#pragma clang section text=".text.source"
#include "block_args.hpp"
#pragma clang section text=""
#undef K7_SOURCE

#include "../mega_reuse_layer_tp8.cpp"

#define K7_SOURCE K7_BLOCK
#pragma clang section text=".text.source"

namespace cold {
#include "../mega_mesh_index_prolog_tp8.cpp"
}
#undef MEGA_PROLOG_ONLY
#if K7_SOURCE != 0
namespace compression {
#include "../mega_source_compress_index_tp8.cpp"
}
#endif
#include "../pure_k7_source/indexer_s8_b1.hpp"
#if K7_SOURCE == 2 && defined(__DAV_VEC__)
namespace gate14 {
#define kernel_entry inline unused_gate
#include "../mega_engram_tp8.cpp"
#undef kernel_entry
}
#endif

namespace target_block {
__aicore__ __attribute__((noinline, minsize)) void source(Raw args, Raw gate, int worker) {
    set_atomic_none();
#if defined(__DAV_CUBE__)
    cold::prolog_cube(args, worker, 8, K7_SOURCE);
#if K7_SOURCE != 0
    mega_sync::aic_signal<compression::SRC_AIC_CMP_DONE>();
    mega_sync::aic_wait<compression::SRC_AIC_CMP_DONE, PIPE_FIX>();
    if (worker < 8) set_intra_block(PIPE_FIX, compression::SRC_LOCAL_CMP_READY);
    PtoSetWaitFlag<PIPE_MTE1, PIPE_MTE2>();
    compression::source_cube(args, worker, K7_SOURCE == 2, true);
#endif
    PtoSetWaitFlag<PIPE_MTE1, PIPE_MTE2>();
    PtoSetWaitFlag<PIPE_M, PIPE_MTE1>();
    PtoSetWaitFlag<PIPE_FIX, PIPE_M>();
#else
    const auto saved = get_ctrl();
    set_mask_norm();
    set_vector_mask(-1, -1);
    set_ctrl(sbitset0(saved, 60));
#if K7_SOURCE == 2
    if (!args[source_task::MeshEnabled]) {
        gate14::engram_mesh_and_gate(gate, 2 * worker + get_sub_block_id(args));
        mega_sync::aiv_signal<GateDone>();
        mega_sync::aiv_wait<GateDone, PIPE_MTE2>();
        PtoSetWaitFlag<PIPE_MTE3, PIPE_V>();
    }
#endif
    cold::prolog_vector(args, worker, 8);
    pipe_barrier(PIPE_ALL);
#if K7_SOURCE != 0
    set_ctrl(sbitset0(saved, 60));
#if K7_SOURCE == 2
    const int state_blocks = source_task::tensor(args, source_task::State)->shapes[0];
#else
    constexpr int state_blocks = 0;
#endif
    compression::source_vector(args, worker, 8, state_blocks, K7_SOURCE == 2, true);
    pipe_barrier(PIPE_ALL);
#endif
    set_ctrl(saved);
    mega_sync::aiv_signal_after_scalar<source_task::InputsReady>();
    mega_sync::aiv_forward_to_aic<source_task::InputsReady, source_task::InputsLocal>(get_sub_block_id(args) == 0);
#endif
    source_task::run_indexer_s8_b1(args, worker);
#if defined(__DAV_CUBE__)
    // All Source query and window producers retire before the Reuse
    // query read. The weights and queries can overlap the radix tail.
    mega_sync::aic_signal<QueryComplete>();
    mega_sync::aic_wait<QueryComplete, PIPE_MTE2>();
    PtoSetWaitFlag<PIPE_MTE1, PIPE_MTE2>();
    PtoSetWaitFlag<PIPE_M, PIPE_MTE1>();
    PtoSetWaitFlag<PIPE_FIX, PIPE_M>();
#else
    // Scalar stride inspection and gather DMA both consume the IDs.
    mega_sync::aiv_barrier_ddr<SelectionDone>();
    PtoSetWaitFlag<PIPE_S, PIPE_MTE2>();
    PtoSetWaitFlag<PIPE_MTE3, PIPE_V>();
#endif
}
} // namespace target_block
#pragma clang section text=""

extern "C" __aicore__ __attribute__((minsize)) void kernel_entry(__gm__ int64_t* args) {
    using namespace target_block;
    const int worker = get_block_idx(args);
    if (get_block_num(args) != 32 || args[Active] != 8 || unsigned(args[Index]) >= 8) trap();
    auto packet = reinterpret_cast<Raw>(ptr(args, Scratch) + ArgumentOffset);
#if defined(__DAV_VEC__)
    const int lane = get_sub_block_id(args);
    bind(args, packet, 2 * worker + lane);
    mega_sync::aiv_signal_after_scalar<BindingsReady>();
    mega_sync::aiv_forward_to_aic_scalar<BindingsReady, BindingLocal>(lane == 0);
#else
    wait_intra_block(PIPE_S, BindingLocal);
#endif
    dcci((__gm__ void*)0, ENTIRE_DATA_CACHE);
    dsb(DSB_DDR);
    source(packet, packet + GateArgs, worker);
#ifdef K7_REUSE_V2
    start_group(packet + ReuseArgs);
#else
    run_group(packet + ReuseArgs);
#endif
}
