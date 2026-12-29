// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once

#include <dsv41_k7/engine_run.hpp>
#include "target_stage_bindings.hpp"
#include "mk1_stage_merge.hpp"
#include "mk1_stage_oa.hpp"

namespace mk1 {
using namespace dsv41;

constexpr int MergeReady = 9;
constexpr int OaOutputReady = 11;
constexpr int OaOwners = 16;
constexpr int OWidth = 1024;
constexpr int OHidden = 5120;
constexpr int ObTile = 160;
constexpr int ObChunk = 256;
constexpr int ObGroups = OWidth / ObChunk;
constexpr int OaWritersPerGroup = ObChunk / KTile;
constexpr uint16_t ObGroupFlag = 4;
static_assert(ObGroups * OaWritersPerGroup == OaOwners);
static_assert(ObGroupFlag + ObGroups <= pto::SYNC_AIC_FLAG);

#ifdef __DAV_CUBE__
// Mode 0 still observes all participating AICs. Pre-arrive for every
// group whose data this AIC cannot write, so that only its four producers
// can keep a group closed. The producer retires exactly one own-group flag.
__aicore__ inline int pre_arrive_ob_groups(int block)
{
    const int group = block < OaOwners ? block / OaWritersPerGroup : -1;
    for (int slot = 0; slot < ObGroups; ++slot) {
        if (slot != group)
            ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0x0, ObGroupFlag + slot));
    }
    return group;
}

template <bool PackedRight>
using ObStage = ProjectionStage<ObTile, ObChunk, 0, ProjectionSlot, PackedRight>;

// Keep O-B weights in the gap between O-A payloads and their scales.
// The activation slots are reusable as soon as the O-A Cube finishes.
constexpr int OaWeightEnd = M * NarrowProjectionK + 512 + NarrowProjectionK * KTile;
constexpr int ObWeightBytes = ObChunk * ObTile;
constexpr int OaScaleBegin = ProjectionSlot - 4096;
static_assert(OaWeightEnd + ObWeightBytes + ObChunk / Group * ObTile <= OaScaleBegin);

template <bool PackedRight, bool EarlyWeights = false, bool LateHigh = false>
__aicore__ inline void bind_ob(ObStage<PackedRight>& stage, int slot, bool shares_oa)
{
    if constexpr (EarlyWeights) {
        constexpr int ActivationPitch = M * ObChunk + 512;
        static_assert(ObGroups * ActivationPitch <= 2 * early_o::ActivationPitch);
        const int activation = early_o::DoubleActivationBase + slot * ActivationPitch;
        static_assert(RouteFKeyBase + 2 * early_o::ObBlockBytes <= 512 * 1024);
        const int weight = LateHigh && shares_oa && slot >= 2
            ? RouteFKeyBase + (slot - 2) * early_o::ObBlockBytes : early_o::ob_weight(slot);
        TASSIGN(stage.activation, activation);
        TASSIGN(stage.activation_scale, activation + ObStage<PackedRight>::AScaleOffset);
        stage.bind_weight(weight);
        TASSIGN(stage.weight_scale, weight + early_o::ObWeightBytes);
        return;
    }
    stage.bind(slot);
    if (shares_oa) {
        const int offset = slot * ProjectionSlot + OaWeightEnd;
        stage.bind_weight(offset);
        TASSIGN(stage.weight_scale, offset + ObWeightBytes);
    }
}

template <int First = 0, int Last = OWidth / ObChunk, bool PackedRight = false, bool EarlyWeights = false, bool LateHigh = false>
__aicore__ inline void ob_weights(const int64_t* input, int block, bool shares_oa = false)
{
    const StageArgs args{input, block, Clusters};
    auto* weight = mk1::data<F>(args, 14);
    auto* scale = mk1::data<S>(args, 15);
    const int col = block * ObTile;
    ObStage<PackedRight> stage;
#pragma clang loop unroll(disable)
    for (int slot = First; slot < Last; ++slot) {
        const int k = slot * ObChunk;
        bind_ob<PackedRight, EarlyWeights, LateHigh>(stage, slot, shares_oa);
        using Scale = GM<S, ObChunk / Group, ObTile, Layout::MX_B_NN>;
        Scale block_s(scale + col * (OWidth / Group) + (k / Group) * 16,
                      {ObChunk / Group, ObTile}, {OWidth / Group, OHidden});
        stage.load_weight(weight + col * OWidth, OWidth, OHidden, k);
        TLOAD(stage.weight_scale, block_s);
    }
}

__aicore__ __attribute__((noinline)) inline void record_ob_wait(
    const dsv41_k7::EngineProgress &progress, uint32_t flag)
{
    progress.mark(dsv41_k7::EnginePhasePoint::kObGroupReady, flag);
}

__aicore__ inline void stage_first_ob_right()
{
    constexpr int K = ProjectionL0K;
    static_assert(ObChunk == 2 * K && K * ObTile <= L0SlotBytes);
    // This is only for the sixteen OB-only clusters. Their four weight
    // loads are in front of the fence, and their last PV already retired.
    PtoSetWaitFlag<PIPE_MTE2, PIPE_MTE1>();
    ObStage<true> stage;
    bind_ob<true, true, true>(stage, 0, false);
    for (int slot = 0; slot < 2; ++slot) {
        TileRight<F, K, ObTile> right;
        TileRightScale<S, K / Group, ObTile> scale;
        TASSIGN(right, slot * L0SlotBytes);
        TASSIGN(scale, GetScaleAddr(right.data()));
        TEXTRACT(right, stage.weight, slot * K, 0);
        TEXTRACT(scale, stage.weight_scale, slot * K / Group, 0);
    }
}

template <bool GroupedReady = false, bool PackedRight = false, bool StreamMerge = false, bool EarlyWeights = false, bool LateHigh = false, bool PrimeObRight = false, bool DraftStreamO = false>
__aicore__ inline void ob_compute(const int64_t* input, int block, int rows, __gm__ bfloat16_t* wire,
                                  bool shares_oa = false, dsv41_k7::EngineProgress progress = {})
{
    const StageArgs args{input, block, Clusters};
    auto* data = mk1::data<F>(args, 12);
    auto* scales = mk1::data<S>(args, 13);
    ObStage<PackedRight> stage;
    Acc<ObTile> acc;
    TASSIGN(acc, 0);
    MxCubePipeline cube;
    cube.start();
    auto compute_slot = [&](int slot) __aicore__ {
        if (shares_oa || EarlyWeights) {
            bind_ob<PackedRight, EarlyWeights, LateHigh>(stage, slot, shares_oa);
            wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
            constexpr int CubeK = ProjectionL0K;
            static_assert(ObChunk % CubeK == 0);
            for (int inner = 0; inner < ObChunk; inner += CubeK) {
                cube.multiply<ObTile, ObChunk, CubeK>(acc, stage.activation, stage.activation_scale,
                                                      stage.weight, stage.weight_scale, inner, inner, PrimeObRight && !shares_oa && slot == 0);
            }
        } else {
            stage.compute(acc, cube, slot);
        }
    };
    for (int slot = 0; slot < OWidth / ObChunk; ++slot) {
        const int offset = slot * ObChunk;
        bind_ob<PackedRight, EarlyWeights, LateHigh>(stage, slot, shares_oa);
        using Matrix = GM<F, M, ObChunk>;
        using Scale = GM<S, M, ObChunk / Group, Layout::MX_A_ZZ>;
        Matrix a(data + offset, {M, ObChunk}, {M, OWidth});
        Scale sa(scales + (offset / Group) * M, {M, ObChunk / Group}, {M, OWidth / Group});
        if constexpr (GroupedReady) {
            // The O-B-only Cubes also retire their four Merge credits. Their
            // K256 latent is already downstream of every O-A K1024 load.
            if constexpr (StreamMerge && !EarlyWeights) {
                if (!shares_oa) wait_flag_dev(PIPE_MTE2, MergePayloadFlag + slot);
            }
            if (progress.address) record_ob_wait(progress, ObGroupFlag + slot);
            wait_flag_dev(PIPE_MTE2, ObGroupFlag + slot);
        }
        TLOAD(stage.activation, a);
        TLOAD(stage.activation_scale, sa);
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
        if constexpr (StreamMerge && (!EarlyWeights || DraftStreamO)) compute_slot(slot);
    }
    if constexpr (!StreamMerge || (EarlyWeights && !DraftStreamO)) {
        for (int slot = 0; slot < OWidth / ObChunk; ++slot) compute_slot(slot);
    }
    cube.drain();
    if constexpr (EarlyWeights) {
        // O-only Cubes must consume the Merge flags but do not use Merge
        // payload. The O-A group publications already protect the latent.
        if (!shares_oa)
            for (int slot = 0; slot < ObGroups; ++slot) wait_flag_dev(PIPE_S, MergePayloadFlag + slot);
    }
    if (wire) {
        // Keep the 16-row L0C pitch and limit Fixpipe's GM extent to the live rows.
        TileAcc<float, M, ObTile, DYNAMIC> active(rows);
        TASSIGN(active, 0);
        store_acc_wt12(active, wire + block * ObTile, OHidden);
    } else {
        store_acc(acc, mk1::data<bfloat16_t>(args, 16) + block * ObTile, OHidden);
    }
}
#endif

#ifdef __DAV_CUBE__
template <bool PackedRight = false>
__aicore__ inline void preload_output_weights(const int64_t* input, int block)
{
    if (block < OaOwners) {
        const int64_t oa[] = {input[8], input[9], input[10], input[11], input[7],
                              input[12], input[13], 4096, OWidth, 1};
        mk1_stage_oa::prefetch_weights<PackedRight>({oa, block, OaOwners}, block * KTile);
    } else {
        ob_weights<0, ObGroups, PackedRight>(input, block);
    }
}
__aicore__ inline void prefetch_rebound_output(const int64_t* input, int block)
{
    if (block < OaOwners) {
        const int owner = early_o::oa_logical_owner(block);
        const int64_t oa[] = {input[8], input[9], input[10], input[11], input[7],
                              input[12], input[13], 4096, OWidth, 1};
        mk1_stage_oa::prefetch_weights<true, true>({oa, owner, OaOwners}, owner * KTile);
        ob_weights<0, 2, true, true>(input, block, true);
    } else {
        ob_weights<0, ObGroups, true, true>(input, block);
    }
}

template <bool GroupedOb, bool StreamMerge, bool EarlyWeights, bool LateHigh>
__aicore__ __attribute__((noinline)) inline void run_oa_cube(const int64_t* oa, int oa_owner)
{
    mk1_stage_oa::run<true, GroupedOb, GroupedOb, StreamMerge, EarlyWeights, LateHigh, true>({oa, oa_owner, OaOwners});
}
#endif

struct NoMergeHook {
    static constexpr bool JoinOaProducers = false;

    __aicore__ inline uint64_t phase_begin() const { return 0; }
    __aicore__ inline void phase_end(uint64_t, uint16_t) const {}
    __aicore__ inline void operator()(int, int) const {}
    template <bool DirectScaleRows = false>
    __aicore__ inline void merge(mk1::StageArgs args) const { mk1_stage_merge::run(args); }
};

template <bool GroupedOb = false, bool StreamMerge = false, bool EarlyWeights = false, bool LateHigh = false, bool PrimeObRight = false, bool DraftHcProjected = false, typename MergeHook = NoMergeHook, int VecRole = 0>
__aicore__ inline void back(const int64_t* input, int block, int partial_heads = 16, bool weights_ready = false,
                            MergeHook hook = {}, int rows = 6, __gm__ bfloat16_t* wire = nullptr,
                            dsv41_k7::EngineProgress progress = {}, uint64_t producer_ready = 0, uint32_t producer_epoch = 0,
                            uint64_t merge_scale_rows = 0)
{
    static_assert(!GroupedOb || MergeHook::JoinOaProducers);
    static_assert(!StreamMerge || GroupedOb);
    static_assert(!EarlyWeights || StreamMerge);
    static_assert(!DraftHcProjected || StreamMerge);
    const int oa_owner = EarlyWeights ? early_o::oa_logical_owner(block) : block;
    constexpr int ProjectedFlag = 8;
    constexpr int LocalProjection = 8;
    const auto merge_start = hook.phase_begin();
    const int64_t oa[] = {input[8], input[9], input[10], input[11], input[7],
                          input[12], input[13], 4096, OWidth, 1, static_cast<int64_t>(merge_scale_rows)};
#ifdef __DAV_VEC__
    const int sub = VecRole == 1 ? 0 : (VecRole == 2 ? 1 : static_cast<int>(get_subblockid()));
    constexpr bool allow_v0 = (VecRole != 2);
    constexpr bool allow_v1 = (VecRole != 1);
    const int64_t merge[] = {input[0], input[1], input[2], input[3], input[4], input[5],
                            input[6], input[7], input[8], input[9], rows, 8, partial_heads, 16, 4096};
    const auto scale_start = hook.phase_begin();
    hook.template merge<GroupedOb>({merge, 2 * block + sub, 2 * Clusters});
    if constexpr (GroupedOb) hook.phase_end(scale_start, 0x6e);
    // Retire payload and scale stores before reusing the Merge UB.
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
    dsb(DSB_DDR);
    set_intra_block(PIPE_S, MergeReady);
    if constexpr (allow_v1) {
        if (sub == 1) {
            if constexpr (StreamMerge) {
                if (hook.route_f_has_projection() && block < dsv41_k7::kStepRows) {
                    wait_intra_block(PIPE_S, LocalProjection);
                    hook.route_f_coeff(block);
                }
                if constexpr (DraftHcProjected) hook(block, 2);
            } else {
                hook(block, 2);
            }
        }
    }
#elif defined(__DAV_CUBE__)
    if constexpr (!DraftHcProjected) hook(block, 0);
    if constexpr (StreamMerge) {
        if (hook.route_f_has_projection())
            ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0x0, ProjectedFlag));
    }
    if (!weights_ready) preload_output_weights<GroupedOb>(input, block);
    const bool shares_oa = MergeHook::JoinOaProducers && block < OaOwners;
    if (shares_oa && !EarlyWeights) ob_weights<0, ObGroups, GroupedOb>(input, block, true);
    if constexpr (StreamMerge) {
        if (hook.route_f_has_projection() && block < dsv41_k7::kStepRows) {
            wait_flag_dev(PIPE_S, ProjectedFlag);
            set_intra_block(PIPE_S, LocalProjection + 16);
        }
        const int group = block % ObGroups;
        for (int i = 0; i < ObGroups; ++i) {
            if (i != group)
                ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0x0, MergePayloadFlag + i));
        }
        wait_intra_block(PIPE_FIX, MergeReady);
        wait_intra_block(PIPE_FIX, MergeReady + 16);
        ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0x0, MergePayloadFlag + group));
        hook.phase_end(merge_start, 0x75 + group);
    } else {
        wait_intra_block(PIPE_S, MergeReady);
        wait_intra_block(PIPE_S, MergeReady + 16);
        pto::SYNCALL<pto::SyncCoreType::AICOnly>();
        if constexpr (GroupedOb) hook.onehop_projection_ready(block);
    }
#endif

    hook.phase_end(merge_start, 0x61);
#ifdef __DAV_CUBE__
    int late_group = -1;
    if constexpr (GroupedOb) late_group = pre_arrive_ob_groups(oa_owner);
#endif
    const auto oa_start = hook.phase_begin();
    if (block < OaOwners) {
#ifdef __DAV_VEC__
        if constexpr (allow_v0) {
            if (sub == 0) {
                // O-B loads into L1 while the paired AIV quantizes the O-A result.
                mk1_stage_oa::run<true, GroupedOb, GroupedOb, StreamMerge, EarlyWeights, LateHigh>({oa, oa_owner, OaOwners});
                if constexpr (MergeHook::JoinOaProducers) {
                    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
                    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
                    dsb(DSB_DDR);
                    set_intra_block(PIPE_S, OaOutputReady);
                }
            }
        }
#elif defined(__DAV_CUBE__)
        // O-B loads into L1 while the paired AIV quantizes the O-A result.
        // Out-of-line OA keeps OB-only clusters (16..31) from fetching OA code.
        run_oa_cube<GroupedOb, StreamMerge, EarlyWeights, LateHigh>(oa, oa_owner);
        if constexpr (EarlyWeights) {
            if constexpr (!LateHigh) {
                PtoSetWaitFlag<PIPE_MTE1, PIPE_MTE2>();
                ob_weights<2, 4, true, true>(input, block, true);
            }
        } else if (!shares_oa) {
            ob_weights<0, ObGroups, GroupedOb>(input, block);
        }
#endif
    }
    hook.phase_end(oa_start, 0x62);
    const auto join_start = hook.phase_begin();
    if constexpr (MergeHook::JoinOaProducers) {
#ifdef __DAV_CUBE__
        if (block < OaOwners) wait_intra_block(PIPE_S, OaOutputReady);
        if constexpr (GroupedOb) {
            if (late_group >= 0)
                ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0x0, ObGroupFlag + late_group));
        } else {
            // Other resident callers retain the full O-A handoff.
            pto::SYNCALL<pto::SyncCoreType::AICOnly>();
        }
#endif
    } else {
        join();
    }

    hook.phase_end(join_start, 0x63);
#ifdef __DAV_CUBE__
    const auto ob_start = hook.phase_begin();
    ob_compute<GroupedOb, GroupedOb, StreamMerge, EarlyWeights, LateHigh, PrimeObRight, DraftHcProjected>(input, block, rows, wire, shares_oa, progress);
    if constexpr (StreamMerge) {
        if (hook.route_f_has_projection() && block >= dsv41_k7::kStepRows)
            wait_flag_dev(PIPE_S, ProjectedFlag);
    }
    if constexpr (GroupedOb) {
        if (producer_ready) {
            static_assert(ObTile * (Clusters / dsv41_k7::kTpWorldSize) == dsv41_k7::kShardedHcCols);
            PtoSetWaitFlag<PIPE_FIX, PIPE_S>();
            dsb(DSB_DDR);
            dsv41_k7::runtime::publish_target_tile(producer_ready, block, producer_epoch);
            progress.mark(dsv41_k7::EnginePhasePoint::kAttentionRelease, block);
        }
    }
    hook.phase_end(ob_start, 0x64);
#endif
}
}
