// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Native TailFront stages and the shared device boundary for the Tail and Draft wrappers.
#define DSV41_PROFILE_MODE 0
#define DSPARK_TIMING_OFF 1
#define DSV41_K7_RESIDENT
#define TRACK3_HEAD_KERNEL DsparkK7Head
#define TRACK3_HEAD_LAUNCH launch_dspark_k7_head

// Include native constants in the payload loaded by Simpler.
#pragma clang section rodata=".text.asc_k7.rodata"
#include "asc_k7_hbg_common.hpp"
#include "intrinsic.h"
#include <dsv41_k7/config.hpp>

namespace asc_k7_tail {
struct Worker {
    int cluster;
    int role;
    __aicore__ bool owner() const { return cluster == 0 && role == 1; }
};

__aicore__ inline Worker worker(__gm__ int64_t* args) {
#if defined(__DAV_VEC__)
    return {get_block_idx(args), 1 + get_sub_block_id(args)};
#else
    return {get_block_idx(args), 0};
#endif
}

__aicore__ inline bool valid_grid(__gm__ int64_t* args, Worker w) {
#if defined(__DAV_VEC__)
    const bool role_matches = w.role == 1 + get_subblockid();
#else
    constexpr bool role_matches = true;
#endif
    if (get_block_num(args) == dsv41_k7::kNumClusters && w.cluster == get_block_idx() && role_matches)
        return true;
    asc_k7_exit_fence();
    trap();
    return false;
}
} // namespace asc_k7_tail

#if defined(ASC_K7_MARKOV_NATIVE) && defined(__DAV_VEC__)
namespace dsv41::aux {
struct CommitArgs;
__aicore__ inline __attribute__((always_inline)) void commit_cycle(const __gm__ CommitArgs&, int, int);
}
#endif
#if defined(__DAV_VEC__) || defined(ASC_K7_MARKOV_NATIVE)
#include "asc_k7_tensor.hpp"
#if defined(__DAV_VEC__) && !defined(ASC_K7_TAIL_COMMON_ONLY)
namespace pto {
using TapShardShape = TileShape2D<bfloat16_t, dsv41_k7::kStepRows, dsv41_k7::kShardedHcCols>;
using TapShardStride = BaseShape2D<bfloat16_t, DYNAMIC, DYNAMIC>;

// The one-argument gather source is a packed BF16 rank shard. The gather
// destination supplies its own pitch for the assembled hidden rows.
template <>
struct AscK7GlobalTensor<bfloat16_t, TapShardShape, TapShardStride>
    : GlobalTensor<bfloat16_t, TapShardShape, TapShardStride> {
    using Base = GlobalTensor<bfloat16_t, TapShardShape, TapShardStride>;

    __aicore__ inline explicit AscK7GlobalTensor(Base::DType* data)
        : Base(data, TapShardShape{dsv41_k7::kStepRows, dsv41_k7::kShardedHcCols},
               TapShardStride{dsv41_k7::kStepRows, dsv41_k7::kShardedHcCols}) {}

    __aicore__ inline AscK7GlobalTensor(Base::DType* data, const TapShardShape& shape, const TapShardStride& stride)
        : Base(data, shape, stride) {}
};
} // namespace pto
#endif
#define GlobalTensor AscK7GlobalTensor
#endif
#include "resident_native_target.hpp"
#include "ascend_kernels/draft/markov_table_tp8.hpp"
#if defined(ASC_K7_DRAFT_NATIVE)
#include "ascend_kernels/draft/native_draft_bindings.hpp"
#else
#include "ascend_kernels/draft/native_draft_bindings_front.hpp"
#include "ascend_kernels/draft/native_draft_bindings_context.hpp"
} // namespace dsv41_k7::draft, opened by native_draft_bindings_front.hpp
#endif
#include "asc_k7_tail_ahead.hpp"
#undef GlobalTensor
#pragma clang section rodata=""

// Device-only bindings from native_k7_layers.cpp. The launch adapters in
// head_replay.cpp and control_replay.cpp are replaced by the HBG entry point.
namespace resident {
__aicore__ inline void accept_k7(const __gm__ dsv41::aux::AcceptArgs& args, int cluster, int role) {
    dsv41::aux::run_accept(args, cluster, role);
}

__aicore__ inline void run_markov_k7(const __gm__ dsv41::aux::MarkovPacket<7>& args, bool first_ready) {
    if (first_ready)
        dsv41::aux::run_markov_pipelined(args);
    else
        dsv41::aux::run_markov(args, first_ready);
}
} // namespace resident

namespace asc_k7_tail {
using namespace dsv41_k7;
using namespace dsv41_k7::draft;

__aicore__ inline void fail(__gm__ AscK7StepCarry* carry, Worker w, uint32_t fault) {
    if (w.owner()) {
        __builtin_cce_st_dev(asc_k7_load(&carry->faults) | fault, &carry->faults, 0);
        __builtin_cce_st_dev(1u, &carry->hc_failed, 0);
        dsb(DSB_DDR);
    }
}

__aicore__ inline bool capture_fault(const __gm__ DraftTailPacket& packet, __gm__ AscK7StepCarry* carry,
                                     Worker w) {
    const auto fault = static_cast<uint32_t>(__builtin_cce_ld_dev(dsv41::aux::pointer<uint32_t>(packet.fault), 0));
    if (fault)
        fail(carry, w, fault);
    return fault != 0;
}
} // namespace asc_k7_tail

#ifndef ASC_K7_TAIL_COMMON_ONLY
namespace {
using namespace asc_k7_tail;

__aicore__ inline bool valid_head(const __gm__ HeadPacket& head, uint32_t rows, uint32_t rank) {
    return head.rows == rows && head.rank == rank && head.weight_layout == kHeadKPanels &&
           head.norm && head.normalized && head.weights && head.logits;
}

__aicore__ inline void run_front(const __gm__ EnginePacket& engine, __gm__ AscK7StepCarry* carry, Worker w) {
    if (asc_k7_load(&carry->hc_failed))
        return;
    if (!engine.draft_addr) {
        fail(carry, w, kBadPacket);
        return;
    }
    const auto& packet = bind<DraftTailPacket>(engine.draft_addr);
    if (packet.version != kDraftTailAbi || packet.world != kTpWorldSize || packet.rank >= packet.world ||
        packet.target_head != engine.lm_head_addr || !packet.target_head || !packet.target_select ||
        !packet.accept || !packet.draft_context || !packet.draft_layers || !packet.draft_head ||
        !packet.markov || !packet.commit || !packet.enabled || !packet.fault) {
        fail(carry, w, kBadPacket);
        return;
    }
    if (!valid_head(bind<HeadPacket>(packet.target_head), kStepRows, packet.rank) ||
        !valid_head(bind<HeadPacket>(packet.draft_head), kSpecDraftTokens, packet.rank)) {
        fail(carry, w, kBadPacket);
        return;
    }

    const bool target_norm_ready = asc_k7_load(&carry->target_norm_ready) != 0;
    const EngineStages stages{packet.fault, target_norm_ready};
    if (!target_norm_ready) {
        if (w.owner()) publish_epochs(packet);
        dsv41_k7::runtime::join_dispatch();
        stages.target_norm(packet.target_head, w.cluster, w.role);
        join();
    }
    stages.target_project(packet.target_select, packet.target_head, packet.draft_context, w.cluster, w.role,
                          nullptr, packet.accept, packet.draft_layers);
    stages.target_select(packet.target_select, packet.target_head, packet.draft_context, w.cluster, w.role);
    join();
    if (capture_fault(packet, carry, w)) {
        // V0 still owns the context-projection credit if publication is skipped.
#if defined(__DAV_VEC__)
        if (w.role == 1)
            wait_intra_block(PIPE_S, DraftTailContract::Intra::kContextProjection);
#endif
        return;
    }
    stages.accept(packet.accept, packet.draft_context, w.cluster, w.role);
    auto* enabled = dsv41::aux::pointer<int32_t>(packet.enabled);
    dcci(enabled, cache_line_t::SINGLE_CACHE_LINE);
    dsb(DSB_DDR);
    const int mode = *enabled;
    const bool healthy = !capture_fault(packet, carry, w);
    const bool valid_mode = mode == kDraftPropose || mode == kDraftSeedContext || mode == kDraftDisabled;
    if (healthy && !valid_mode)
        fail(carry, w, kBadPacket);
    if (healthy && (mode == kDraftPropose || mode == kDraftSeedContext)) {
        const auto& first = bind<DraftLayerPacket>(packet.draft_layers);
        const uint64_t first_attention = mode == kDraftPropose ? first.attention : uint64_t{0};
        stages.prepare_context(packet.draft_context, first_attention, packet.accept, mode, w.cluster, w.role);
        if (capture_fault(packet, carry, w))
            return;
    } else {
#if defined(__DAV_VEC__)
        if (w.role == 1)
            wait_intra_block(PIPE_S, DraftTailContract::Intra::kContextProjection);
#endif
    }
    if (healthy && valid_mode && w.owner()) {
        __builtin_cce_st_dev(static_cast<uint32_t>(mode), &carry->draft_mode, 0);
        dsb(DSB_DDR);
    }
}
} // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    const auto w = asc_k7_tail::worker(args);
    if (asc_k7_tail::valid_grid(args, w)) {
        const auto handles = asc_k7_handles(args);
        auto* carry = asc_k7_carry(args);
        run_front(dsv41_k7::draft::bind<dsv41_k7::EnginePacket>(handles[0]), carry, w);
    }
    asc_k7_exit_fence();
}
#endif
