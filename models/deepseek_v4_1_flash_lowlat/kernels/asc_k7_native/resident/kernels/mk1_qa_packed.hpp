// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once
#include <dsv41_k7/hc_scale.hpp>

#include "mk1_stage_args.hpp"

namespace mk1 {

#ifdef __DAV_CUBE__
using namespace dsv41;

constexpr int PackedHidden = 5120;
constexpr int PackedQueryWidth = 1280;
constexpr int PackedKvWidth = 512;
constexpr int PackedLongK = 2048;
constexpr int PackedTailK = 1024;
constexpr int PackedSlot = 170 * 1024;
static_assert(3 * PackedSlot <= 512 * 1024);

template <int N, int K, bool PackedRight>
struct PackedQaStage {
    static constexpr int Weights = M * K + M * (K / Group);
    static constexpr int Scales = Weights + K * N;
    static_assert(Scales + K / Group * N <= PackedSlot);
    MatNZ<F, M, K> a;
    MatAS<K> sa;
    ProjectionB<K, N, PackedRight> w;
    ProjectionRawB<K, N> w_bytes;
    ProjectBS<N, K> sw;

    __aicore__ void bind(int slot)
    {
        const int base = slot * PackedSlot;
        TASSIGN(a, base);
        TASSIGN(sa, base + M * K);
        TASSIGN(w, base + Weights);
        if constexpr (PackedRight) TASSIGN(w_bytes, base + Weights);
        TASSIGN(sw, base + Scales);
    }

    __aicore__ void load_weights(__gm__ F* panel, __gm__ S* scales, int width, int offset)
    {
        using BS = GM<S, K / Group, N, Layout::MX_B_NN>;
        // A K segment is a view into the full packed matrix.
        BS weight_scale(scales + (offset / Group) * 16, {K / Group, N}, {PackedHidden / Group, width});
        load_projection_b<K, N, PackedRight>(w, w_bytes, panel, PackedHidden, width, offset);
        TLOAD(sw, weight_scale);
    }

    __aicore__ void prefetch(__gm__ F* x, __gm__ S* sx, __gm__ F* panel, __gm__ S* scales,
                             int width, int offset, int slot)
    {
        bind(slot);
        using A = GM<F, M, K>;
        using AS = GM<S, M, K / Group, Layout::MX_A_ZZ>;
        A activation(x + offset, {M, K}, {M, PackedHidden});
        AS activation_scale(sx + offset / Group * M, {M, K / Group}, {M, PackedHidden / Group});
        TLOAD(a, activation);
        TLOAD(sa, activation_scale);
        load_weights(panel, scales, width, offset);
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
    }

    __aicore__ void weights(__gm__ F* panel, __gm__ S* scales, int width, int offset, int slot)
    {
        bind(slot);
        load_weights(panel, scales, width, offset);
    }

    __aicore__ void activation_only(__gm__ F* x, __gm__ S* sx, int offset, int slot, bool row_scale)
    {
        bind(slot);
        using A = GM<F, M, K>;
        using AS = GM<S, M, K / Group, Layout::MX_A_ZZ>;
        A activation(x + offset, {M, K}, {M, PackedHidden});
        AS activation_scale(sx + offset / Group * M, {M, K / Group}, {M, PackedHidden / Group});
        TLOAD(a, activation);
        if (row_scale) {
            const int dst = slot * PackedSlot + M * K;
            if constexpr (K == PackedTailK) dsv41_k7::hc_scale::range<64, 16>(sx, dst);
            else if (slot == 0) dsv41_k7::hc_scale::range<0, 32>(sx, dst);
            else dsv41_k7::hc_scale::range<32, 32>(sx, dst);
        } else TLOAD(sa, activation_scale);
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
    }

    __aicore__ void compute(Acc<N>& acc, MxCubePipeline& cube, int slot)
    {
        bind(slot);
        wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
#pragma clang loop unroll_count(2)
        for (int inner = 0; inner < K; inner += 512) {
            cube.multiply<N, K, 512>(acc, a, sa, w, sw, inner, inner);
        }
    }
};

static_assert(2 * PackedSlot + PackedQaStage<64, PackedTailK, true>::Scales +
              (PackedTailK / Group) * 64 <= RouteFKeyBase);

struct NoQaRetirement {
    __aicore__ inline void operator()(StageArgs) const {}
};

template <int N, bool Weights = false, bool Fused = false, bool PackedRight = false, bool GatedInput = false, bool LocalQa = false, typename Retire = NoQaRetirement>
__aicore__ inline void qa_packed_panel(StageArgs args, int col, bool query, Retire retire, bool row_scale)
{
    auto* x = mk1::data<F>(args, 0);
    auto* sx = mk1::data<S>(args, 1);
    auto* w = mk1::data<F>(args, query ? 2 : 4) + col * PackedHidden;
    auto* sw = mk1::data<S>(args, query ? 3 : 5) + col * PackedHidden / Group;
    auto* out = mk1::data<bfloat16_t>(args, query ? 6 : 7);
    const int width = query ? PackedQueryWidth : PackedKvWidth;
    PackedQaStage<N, PackedLongK, PackedRight> stage;
    PackedQaStage<N, PackedTailK, PackedRight> tail;
    if constexpr (Weights) {
        stage.weights(w, sw, width, 0, 0);
        stage.weights(w, sw, width, PackedLongK, 1);
        tail.weights(w, sw, width, 2 * PackedLongK, 2);
        return;
    }
    Acc<N> acc;
    TASSIGN(acc, 0);
    MxCubePipeline cube;
    cube.start();
    if constexpr (Fused) {
        stage.prefetch(x, sx, w, sw, width, 0, 0);
        stage.prefetch(x, sx, w, sw, width, PackedLongK, 1);
        tail.prefetch(x, sx, w, sw, width, 2 * PackedLongK, 2);
    } else {
        if constexpr (GatedInput) wait_flag_dev(PIPE_MTE2, 0);
        stage.activation_only(x, sx, 0, 0, row_scale);
        if constexpr (GatedInput) wait_flag_dev(PIPE_MTE2, 1);
        stage.activation_only(x, sx, PackedLongK, 1, row_scale);
        if constexpr (GatedInput) wait_flag_dev(PIPE_MTE2, 2);
        tail.activation_only(x, sx, 2 * PackedLongK, 2, row_scale);
    }
    stage.compute(acc, cube, 0);
    retire(args);
    stage.compute(acc, cube, 1);
    tail.compute(acc, cube, 2);
    cube.drain();
    if constexpr (LocalQa && N == 64) {
        if (query) {
            using Panel = Tile<TileType::Vec, bfloat16_t, M, 64>;
            Panel panel;
            TASSIGN(panel, QaPanelUb);
            PtoSetWaitFlag<PIPE_M, PIPE_FIX>();
            TEXTRACT<Panel, Acc<N>, AccToVecMode::SingleModeVec1>(panel, acc, 0, 0);
            set_intra_block(PIPE_FIX, QaPanelLocal + 16);
        }
    }
    store_acc(acc, out + col, width);
}

template <bool Weights = false, bool Fused = false, bool PackedRight = false, bool GatedInput = false, bool LocalQa = false, typename Retire = NoQaRetirement>
__aicore__ inline void qa_packed(StageArgs args, int block, Retire retire = {}, bool row_scale = false)
{
    const int qa_start = LocalQa ? 8 : 0;
    const int kv_start = LocalQa ? 0 : 16;
    if (block < 24) {
        const bool is_query = (block >= qa_start && block < qa_start + 16);
        const int col = (block - (is_query ? qa_start : kv_start)) * 64;
        qa_packed_panel<64, Weights, Fused, PackedRight, GatedInput, LocalQa>(
            args, col, is_query, retire, row_scale);
    } else {
        qa_packed_panel<32, Weights, Fused, PackedRight, GatedInput, LocalQa>(
            args, 1024 + (block - 24) * 32, true, retire, row_scale);
    }
}
#endif

}
