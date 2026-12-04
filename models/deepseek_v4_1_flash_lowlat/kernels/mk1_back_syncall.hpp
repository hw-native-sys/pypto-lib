// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once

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

#ifdef __DAV_CUBE__
using ObStage = ProjectionStage<ObTile, ObChunk, 0, ProjectionSlot>;

// Keep O-B weights in the gap between O-A payloads and their scales.
// The activation slots are reusable as soon as the O-A Cube finishes.
constexpr int OaWeightEnd = M * NarrowProjectionK + 512 + NarrowProjectionK * KTile;
constexpr int ObWeightBytes = ObChunk * ObTile;
constexpr int OaScaleBegin = ProjectionSlot - 4096;
static_assert(OaWeightEnd + ObWeightBytes + ObChunk / Group * ObTile <= OaScaleBegin);

__aicore__ inline void bind_ob(ObStage& stage, int slot, bool shares_oa)
{
    stage.bind(slot);
    if (shares_oa) {
        const int offset = slot * ProjectionSlot + OaWeightEnd;
        TASSIGN(stage.weight, offset);
        TASSIGN(stage.weight_scale, offset + ObWeightBytes);
    }
}

template <int First = 0, int Last = OWidth / ObChunk>
__aicore__ inline void ob_weights(const int64_t* input, int block, bool shares_oa = false)
{
    const StageArgs args{input, block, Clusters};
    auto* weight = mk1::data<F>(args, 14);
    auto* scale = mk1::data<S>(args, 15);
    const int col = block * ObTile;
    ObStage stage;
    for (int slot = First; slot < Last; ++slot) {
        const int k = slot * ObChunk;
        bind_ob(stage, slot, shares_oa);
        using Matrix = GM<F, ObChunk, ObTile, Layout::NZ>;
        using Scale = GM<S, ObChunk / Group, ObTile, Layout::MX_B_NN>;
        Matrix block_w(weight + col * OWidth + k * 32, {ObChunk, ObTile}, {OWidth, OHidden});
        Scale block_s(scale + col * (OWidth / Group) + (k / Group) * 16,
                      {ObChunk / Group, ObTile}, {OWidth / Group, OHidden});
        TLOAD<TLoadL2Hint::NotAllocKeep>(stage.weight, block_w);
        TLOAD(stage.weight_scale, block_s);
    }
}

__aicore__ inline void ob_compute(const int64_t* input, int block, int rows, __gm__ bfloat16_t* wire,
                                  bool shares_oa = false)
{
    const StageArgs args{input, block, Clusters};
    auto* data = mk1::data<F>(args, 12);
    auto* scales = mk1::data<S>(args, 13);
    ObStage stage;
    Acc<ObTile> acc;
    TASSIGN(acc, 0);
    MxCubePipeline cube;
    cube.start();
    for (int slot = 0; slot < OWidth / ObChunk; ++slot) {
        const int offset = slot * ObChunk;
        bind_ob(stage, slot, shares_oa);
        using Matrix = GM<F, M, ObChunk>;
        using Scale = GM<S, M, ObChunk / Group, Layout::MX_A_ZZ>;
        Matrix a(data + offset, {M, ObChunk}, {M, OWidth});
        Scale sa(scales + (offset / Group) * M, {M, ObChunk / Group}, {M, OWidth / Group});
        TLOAD(stage.activation, a);
        TLOAD(stage.activation_scale, sa);
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
    }
    for (int slot = 0; slot < OWidth / ObChunk; ++slot) {
        if (shares_oa) {
            bind_ob(stage, slot, true);
            wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
            constexpr int CubeK = ProjectionL0K;
            static_assert(ObChunk % CubeK == 0);
            for (int inner = 0; inner < ObChunk; inner += CubeK) {
                cube.multiply<ObTile, ObChunk, CubeK>(acc, stage.activation, stage.activation_scale,
                                                      stage.weight, stage.weight_scale, inner, inner);
            }
        } else {
            stage.compute(acc, cube, slot);
        }
    }
    cube.drain();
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
__aicore__ inline void preload_output_weights(const int64_t* input, int block)
{
    if (block < OaOwners) {
        const int64_t oa[] = {input[8], input[9], input[10], input[11], input[7],
                              input[12], input[13], 4096, OWidth, 1};
        mk1_stage_oa::prefetch_weights({oa, block, OaOwners}, block * KTile);
    } else {
        ob_weights(input, block);
    }
}
#endif

struct NoMergeHook {
    static constexpr bool JoinOaProducers = false;

    __aicore__ inline void operator()(int, int) const {}
    __aicore__ inline void merge(mk1::StageArgs args) const { mk1_stage_merge::run(args); }
};

template <typename MergeHook = NoMergeHook>
__aicore__ inline void back(const int64_t* input, int block, int partial_heads = 16, bool weights_ready = false,
                            MergeHook hook = {}, int rows = 6, __gm__ bfloat16_t* wire = nullptr)
{
    const int64_t oa[] = {input[8], input[9], input[10], input[11], input[7],
                          input[12], input[13], 4096, OWidth, 1};
#ifdef __DAV_VEC__
    const int sub = get_subblockid();
    const int64_t merge[] = {input[0], input[1], input[2], input[3], input[4], input[5],
                            input[6], input[7], input[8], input[9], rows, 8, partial_heads, 16, 4096};
    hook.merge({merge, 2 * block + sub, 2 * Clusters});
    // Retire payload and scale stores before reusing the Merge UB.
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
    dsb(DSB_DDR);
    set_intra_block(PIPE_S, MergeReady);
    if (sub == 1) hook(block, 2);
#elif defined(__DAV_CUBE__)
    hook(block, 0);
    if (!weights_ready) preload_output_weights(input, block);
    const bool shares_oa = MergeHook::JoinOaProducers && block < OaOwners;
    if (shares_oa) ob_weights(input, block, true);
    wait_intra_block(PIPE_S, MergeReady);
    wait_intra_block(PIPE_S, MergeReady + 16);
    pto::SYNCALL<pto::SyncCoreType::AICOnly>();
#endif

    if (block < OaOwners) {
#ifdef __DAV_VEC__
        if (sub == 0) {
#endif
            // O-B loads into L1 while the paired AIV quantizes the O-A result.
            mk1_stage_oa::run<true>({oa, block, OaOwners});
#ifdef __DAV_VEC__
            if constexpr (MergeHook::JoinOaProducers) {
                set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
                wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
                dsb(DSB_DDR);
                set_intra_block(PIPE_S, OaOutputReady);
            }
        }
#elif defined(__DAV_CUBE__)
        if (!shares_oa) ob_weights(input, block);
#endif
    }
    if constexpr (MergeHook::JoinOaProducers) {
#ifdef __DAV_CUBE__
        // O-B consumes the sixteen AIV0 payloads. Mesh acquires HC separately.
        if (block < OaOwners) wait_intra_block(PIPE_S, OaOutputReady);
        pto::SYNCALL<pto::SyncCoreType::AICOnly>();
#endif
    } else {
        join();
    }

#ifdef __DAV_CUBE__
    ob_compute(input, block, rows, wire, shares_oa);
#endif
}
}
