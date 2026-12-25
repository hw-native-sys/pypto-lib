// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Reuse O-B and the following MoE share one 32-cluster launch.
#include "mega_reuse_pair_layout.hpp"
#include "routed_nz_vf.hpp"
#include "mega_moe_prolog_vf.hpp"
#define PAIRED_REUSE
#include "mega_mesh_reuse_attn_tp8.cpp"
#undef PAIRED_REUSE

namespace ffn {
#define PAIRED_FFN
#include "mega_mesh_moe_tp8.cpp"
#undef PAIRED_FFN
} // namespace ffn

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    constexpr uint16_t ObDone = 9, MixDone = 9;
    constexpr int LocalOb = 14;
    set_atomic_none();
    const int worker = get_block_idx(args);
    const int layer = static_cast<int>(args[EPOCH]) / 2;
    auto weights = reuse_pair::weights(args, WORKSPACE, layer);
    dcci(weights, cache_line_t::SINGLE_CACHE_LINE);
    dcci(weights + 7, cache_line_t::SINGLE_CACHE_LINE);
    dcci(weights + 15, cache_line_t::SINGLE_CACHE_LINE);
    dsb(DSB_DDR);
#if defined(__DAV_CUBE__)
    reuse_v2::cube_layer(args, worker);
    mega_sync::aic_signal<ObDone>();
    mega_sync::aic_forward_to_aiv<ObDone, LocalOb>();
    set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID7);
    wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID7);
#elif defined(__DAV_VEC__)
    set_mask_norm();
    set_vector_mask(-1, -1);
    set_ctrl(sbitset0(get_ctrl(), 60));
    reuse_v2::vector_layer(args, worker);
    // Retire the last attention mix write before the FFN reads the coefficients.
    mega_sync::aiv_signal<MixDone>();
    mega_sync::aiv_wait<MixDone, PIPE_S>();
    wait_intra_block(PIPE_S, LocalOb);
    dsb(DSB_DDR);
#endif
    ffn::run_moe(args);
}
