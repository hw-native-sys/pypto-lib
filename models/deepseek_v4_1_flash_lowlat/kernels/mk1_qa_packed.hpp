// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once

#include "mk1_stage_args.hpp"

namespace mk1 {

#ifdef __DAV_CUBE__
using namespace dsv41;

constexpr int PackedHidden = 5120;
constexpr int PackedLongK = 2048;
constexpr int PackedTailK = 1024;
constexpr int PackedSlot = 170 * 1024;
static_assert(3 * PackedSlot <= 512 * 1024);

template <int N, int K>
struct PackedQaStage {
    static constexpr int Weights = M * K + M * (K / Group);
    static constexpr int Scales = Weights + K * N;
    static_assert(Scales + K / Group * N <= PackedSlot);
    MatNZ<F, M, K> a;
    MatAS<K> sa;
    MatNZ<F, K, N> w;
    ProjectBS<N, K> sw;

    __aicore__ void bind(int slot)
    {
        const int base = slot * PackedSlot;
        TASSIGN(a, base);
        TASSIGN(sa, base + M * K);
        TASSIGN(w, base + Weights);
        TASSIGN(sw, base + Scales);
    }

    __aicore__ void prefetch(__gm__ F* x, __gm__ S* sx, __gm__ F* panel, __gm__ S* scales,
                             int offset, int slot)
    {
        bind(slot);
        using A = GM<F, M, K>;
        using AS = GM<S, M, K / Group, Layout::MX_A_ZZ>;
        using B = GM<F, K, N, Layout::NZ>;
        using BS = GM<S, K / Group, N, Layout::MX_B_NN>;
        A activation(x + offset, {M, K}, {M, PackedHidden});
        AS activation_scale(sx + offset / Group * M, {M, K / Group}, {M, PackedHidden / Group});
        B weight(panel + offset * N, {K, N}, {K, N});
        BS weight_scale(scales + offset / Group * N, {K / Group, N}, {K / Group, N});
        TLOAD(a, activation);
        TLOAD(sa, activation_scale);
        TLOAD<TLoadL2Hint::NotAllocKeep>(w, weight);
        TLOAD(sw, weight_scale);
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
    }

    __aicore__ void weights(__gm__ F* panel, __gm__ S* scales, int offset, int slot)
    {
        bind(slot);
        using B = GM<F, K, N, Layout::NZ>;
        using BS = GM<S, K / Group, N, Layout::MX_B_NN>;
        B weight(panel + offset * N, {K, N}, {K, N});
        BS weight_scale(scales + offset / Group * N, {K / Group, N}, {K / Group, N});
        TLOAD<TLoadL2Hint::NotAllocKeep>(w, weight);
        TLOAD(sw, weight_scale);
    }

    __aicore__ void activation_only(__gm__ F* x, __gm__ S* sx, int offset, int slot)
    {
        bind(slot);
        using A = GM<F, M, K>;
        using AS = GM<S, M, K / Group, Layout::MX_A_ZZ>;
        A activation(x + offset, {M, K}, {M, PackedHidden});
        AS activation_scale(sx + offset / Group * M, {M, K / Group}, {M, PackedHidden / Group});
        TLOAD(a, activation);
        TLOAD(sa, activation_scale);
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
    }

    __aicore__ void compute(Acc<N>& acc, MxCubePipeline& cube, int slot)
    {
        bind(slot);
        wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
        for (int inner = 0; inner < K; inner += 512) {
            cube.multiply<N, K, 512>(acc, a, sa, w, sw, inner, inner);
        }
    }
};

template <int N, bool Weights = false, bool Fused = false>
__aicore__ inline void qa_packed_panel(StageArgs args, int col, bool query)
{
    auto* x = mk1::data<F>(args, 0);
    auto* sx = mk1::data<S>(args, 1);
    auto* w = mk1::data<F>(args, query ? 2 : 4) + col * PackedHidden;
    auto* sw = mk1::data<S>(args, query ? 3 : 5) + col * PackedHidden / Group;
    auto* out = mk1::data<bfloat16_t>(args, query ? 6 : 7);
    PackedQaStage<N, PackedLongK> stage;
    PackedQaStage<N, PackedTailK> tail;
    if constexpr (Weights) {
        stage.weights(w, sw, 0, 0);
        stage.weights(w, sw, PackedLongK, 1);
        tail.weights(w, sw, 2 * PackedLongK, 2);
        return;
    }
    Acc<N> acc;
    TASSIGN(acc, 0);
    MxCubePipeline cube;
    cube.start();
    if constexpr (Fused) {
        stage.prefetch(x, sx, w, sw, 0, 0);
        stage.prefetch(x, sx, w, sw, PackedLongK, 1);
        tail.prefetch(x, sx, w, sw, 2 * PackedLongK, 2);
    } else {
        stage.activation_only(x, sx, 0, 0);
        stage.activation_only(x, sx, PackedLongK, 1);
        tail.activation_only(x, sx, 2 * PackedLongK, 2);
    }
    stage.compute(acc, cube, 0);
    stage.compute(acc, cube, 1);
    tail.compute(acc, cube, 2);
    cube.drain();
    store_acc(acc, out + col, query ? 1280 : 512);
}

template <bool Weights = false, bool Fused = false>
__aicore__ inline void qa_packed(StageArgs args, int block)
{
    if (block < 16) {
        qa_packed_panel<64, Weights, Fused>(args, block * 64, true);
    } else if (block < 24) {
        qa_packed_panel<64, Weights, Fused>(args, (block - 16) * 64, false);
    } else {
        qa_packed_panel<32, Weights, Fused>(args, 1024 + (block - 24) * 32, true);
    }
}
#endif

}
