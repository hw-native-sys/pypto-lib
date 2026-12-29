// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#define DSV41_PROFILE_MODE 0
#define DSPARK_TIMING_OFF 1
#define DSV41_K7_RESIDENT

// The leaf needs the resident packet definitions. Keep unrelated entry
// points local so they can be omitted from the Prepare image.
#define DSV41_MOE_TARGET_LEAF
#define run_markov_k7 __attribute__((internal_linkage)) run_markov_k7
#define target_attention __attribute__((internal_linkage)) target_attention
#define target_attention_v1 __attribute__((internal_linkage)) target_attention_v1
#define target_reuse_attention __attribute__((internal_linkage)) target_reuse_attention
#define target_onehop __attribute__((internal_linkage)) target_onehop
#define target_onehop_attention __attribute__((internal_linkage)) target_onehop_attention
#define prime_after_w2 __attribute__((internal_linkage)) prime_after_w2
#define target_route_c_finish_hc __attribute__((internal_linkage)) target_route_c_finish_hc
#define run_target_shared_activation __attribute__((internal_linkage)) run_target_shared_activation
#define prepare_layer_lookup __attribute__((internal_linkage)) prepare_layer_lookup
#define prepare_layer_projection __attribute__((internal_linkage)) prepare_layer_projection
#define finish_layer __attribute__((internal_linkage)) finish_layer

// Keep native read-only tables in the .text payload that Simpler uploads.
#pragma clang section rodata=".text.asc_k7.rodata"
#if defined(__DAV_VEC__)
#include "asc_k7_tensor.hpp"
#define GlobalTensor AscK7GlobalTensor
#endif
#include "runtime/native_k7_layers.cpp"
#undef GlobalTensor
#pragma clang section rodata=""
#include "intrinsic.h"
#include "asc_k7_hbg_common.hpp"

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    using namespace dsv41_k7;
    using namespace dsv41_k7::runtime;
    const int cluster = get_block_idx(args);
#if defined(__DAV_VEC__)
    const int role = 1 + get_sub_block_id(args);
    const bool role_matches = role == 1 + get_subblockid();
#else
    const int role = 0;
    const bool role_matches = true;
#endif
    if (get_block_num(args) != kNumClusters || cluster != get_block_idx() || !role_matches) {
        asc_k7_exit_fence();
        trap();
        return;
    }

    const auto handles = asc_k7_handles(args);
    auto* carry = asc_k7_carry(args);
    const auto* engine = reinterpret_cast<const __gm__ EnginePacket*>(handles[0]);
    const auto* run = reinterpret_cast<const __gm__ EngineRun*>(handles[1]);
    const auto* inputs = reinterpret_cast<const __gm__ TargetInputs*>(handles[2]);
    const auto step = static_cast<uint32_t>(handles[3]);
    const bool valid = engine && run && inputs && validate_engine(*engine, *run) == kEngineOk &&
        step < run->step_limit;
    uint32_t rows = 0;
    uint32_t hc_base = 0;
    if (valid) {
        const auto* layers = reinterpret_cast<const __gm__ LayerDesc*>(engine->layers_addr);
        rows = target_prepare(*inputs, layers, cluster, role);
        hc_base = __builtin_cce_ld_dev(reinterpret_cast<__gm__ uint32_t*>(inputs->epoch_snapshot), 0);
    }
    if (cluster == 0 && role == 1) {
        __builtin_cce_st_dev(hc_base, &carry->hc_base, 0);
        __builtin_cce_st_dev(rows, &carry->rows, 0);
        __builtin_cce_st_dev(0u, &carry->active_u_sum, 0);
        __builtin_cce_st_dev(static_cast<uint32_t>(rows == kStepRows ? kEngineOk : kBadPacket), &carry->faults, 0);
        __builtin_cce_st_dev(0u, &carry->hc_fused_hits, 0);
        __builtin_cce_st_dev(static_cast<uint32_t>(rows != kStepRows), &carry->hc_failed, 0);
        __builtin_cce_st_dev(0u, &carry->draft_mode, 0);
        __builtin_cce_st_dev(step, &carry->step_idx, 0);
        __builtin_cce_st_dev(uint64_t{0}, &carry->target_norm_ready, 0);
        dsb(DSB_DDR);
    }
    asc_k7_exit_fence();
}
