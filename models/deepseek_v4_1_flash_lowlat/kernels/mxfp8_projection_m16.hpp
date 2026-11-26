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

#include "intrinsic.h"
#include "tensor.h"

namespace dsv41 {
using namespace pto;

constexpr int M = 16;
constexpr int KTile = 64;
constexpr int Group = 32;
constexpr int Groups = KTile / Group;
constexpr int ScaleOne = 0x7f;
constexpr int AData = 0;
constexpr int AScale = 1024;
constexpr int BData = 2048;
constexpr int BScale = 16384;
constexpr int WeightReady = 0;
constexpr int WeightFree = 1;
constexpr int LaneEventOffset = 16;

using F = float8_e4m3_t;
using S = float8_e8m0_t;

template <typename T>
__aicore__ inline __gm__ T* data(__gm__ int64_t* args, int index)
{
    auto* tensor = reinterpret_cast<__gm__ Tensor*>(args[index]);
    dcci(tensor, SINGLE_CACHE_LINE);
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

template <typename T, int R, int C, Layout LayoutType = Layout::ND>
using GM = GlobalTensor<T, TileShape2D<T, R, C, LayoutType>,
    BaseShape2D<T, DYNAMIC, DYNAMIC, LayoutType>, LayoutType>;

template <typename T, int R, int C>
using MatNZ = Tile<TileType::Mat, T, R, C, BLayout::ColMajor, R, C, SLayout::RowMajor, 512>;

template <int KT>
using MatAS = Tile<TileType::Mat, S, M, KT / Group, BLayout::RowMajor, M, KT / Group, SLayout::RowMajor, 32>;

template <int NT>
using MatBS = Tile<TileType::Mat, S, Groups, NT, BLayout::ColMajor, Groups, NT, SLayout::ColMajor, 32>;

template <int NT>
using Acc = TileAcc<float, M, NT>;

#ifdef __DAV_CUBE__
template <int NT, int KT>
using ProjectBS = Tile<TileType::Mat, S, KT / Group, NT,
                       BLayout::ColMajor, KT / Group, NT, SLayout::ColMajor, 32>;

template <int NT, int KT>
__aicore__ inline void accumulate(
    Acc<NT>& acc, MatNZ<F, M, KT>& am, MatAS<KT>& as,
    MatNZ<F, KT, NT>& bm, ProjectBS<NT, KT>& bs, bool first)
{
    TileLeft<F, M, KT> a;
    TileRight<F, KT, NT> b;
    TileLeftScale<S, M, KT / Group> a_scale;
    TileRightScale<S, KT / Group, NT> b_scale;
    TASSIGN(a, 0);
    TASSIGN(b, 0);
    TASSIGN(a_scale, GetScaleAddr(a.data()));
    TASSIGN(b_scale, GetScaleAddr(b.data()));
    TEXTRACT(a, am, 0, 0);
    TEXTRACT(b, bm, 0, 0);
    TEXTRACT(a_scale, as, 0, 0);
    TEXTRACT(b_scale, bs, 0, 0);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    if (first) TMATMUL_MX(acc, a, a_scale, b, b_scale);
    else TMATMUL_MX(acc, acc, a, a_scale, b, b_scale);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
}

__aicore__ inline void load_activation(
    MatNZ<F, M, KTile>& am, MatAS<KTile>& as, __gm__ F* payload, __gm__ S* scales, int k, int offset)
{
    GM<F, M, KTile> ag(payload + offset, typename GM<F, M, KTile>::Shape(M, KTile),
                     typename GM<F, M, KTile>::Stride(M, k));
    GM<S, M, Groups, Layout::MX_A_ZZ> sg(
        scales + offset / Group * M, typename GM<S, M, Groups, Layout::MX_A_ZZ>::Shape(M, Groups),
        typename GM<S, M, Groups, Layout::MX_A_ZZ>::Stride(M, k / Group));
    TLOAD(am, ag);
    TLOAD(as, sg);
}

template <int NT>
__aicore__ inline void load_weight_scales(MatBS<NT>& bs, __gm__ S* scales, int k, int n, int ko, int no)
{
    using Global = GM<S, Groups, NT, Layout::MX_B_NN>;
    Global bg(scales + no * (k / Group) + (ko / Group) * 16,
              typename Global::Shape(Groups, NT), typename Global::Stride(k / Group, n));
    TLOAD(bs, bg);
}

template <typename T, int NT>
__aicore__ inline void store_acc(Acc<NT>& acc, __gm__ T* output, int n)
{
    using Global = GM<T, M, NT>;
    Global target(output, typename Global::Shape(M, NT), typename Global::Stride(M, n));
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    TSTORE(target, acc);
    pipe_barrier(PIPE_ALL);
}

constexpr int ProjectionK = 256;
constexpr int ProjectionSlot = 65536;
constexpr int ProjectionAScale = M * ProjectionK;
constexpr int ProjectionWeight = ProjectionAScale + 512;
constexpr int ProjectionBScale = 49152;

template <int NT, int KT>
struct ProjectionStage {
    MatNZ<F, M, KT> activation;
    MatAS<KT> activation_scale;
    MatNZ<F, KT, NT> weight;
    ProjectBS<NT, KT> weight_scale;

    __aicore__ void bind(int slot)
    {
        static_assert(ProjectionWeight + ProjectionK * NT <= ProjectionBScale);
        static_assert(ProjectionBScale + ProjectionK / Group * NT <= ProjectionSlot);
        const int base = slot * ProjectionSlot;
        TASSIGN(activation, base);
        TASSIGN(activation_scale, base + ProjectionAScale);
        TASSIGN(weight, base + ProjectionWeight);
        TASSIGN(weight_scale, base + ProjectionBScale);
    }

    __aicore__ void prefetch(__gm__ F* a, __gm__ S* as, __gm__ F* b, __gm__ S* bs,
                             int k, int n, int col, int offset, int slot)
    {
        bind(slot);
        constexpr int ScaleRows = KT / Group;
        using A = GM<F, M, KT>;
        using AS = GM<S, M, ScaleRows, Layout::MX_A_ZZ>;
        using B = GM<F, KT, NT, Layout::NZ>;
        using BS = GM<S, ScaleRows, NT, Layout::MX_B_NN>;
        const int scale_col = offset / Group;
        const int groups = k / Group;
        A ag(a + offset, typename A::Shape(M, KT), typename A::Stride(M, k));
        AS asg(as + scale_col * M, typename AS::Shape(M, ScaleRows), typename AS::Stride(M, groups));
        B bg(b + col * k + offset * 32, typename B::Shape(KT, NT), typename B::Stride(k, n));
        BS bsg(bs + col * groups + scale_col * 16, typename BS::Shape(ScaleRows, NT), typename BS::Stride(groups, n));
        TLOAD(activation, ag);
        TLOAD(activation_scale, asg);
        TLOAD<TLoadL2Hint::NotAllocKeep>(weight, bg);
        TLOAD(weight_scale, bsg);
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
    }

    __aicore__ void compute(Acc<NT>& acc, int slot, bool first)
    {
        bind(slot);
        wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
        accumulate<NT, KT>(acc, activation, activation_scale, weight, weight_scale, first);
    }
};

template <int NT, int KT>
__aicore__ inline void project_tail(
    Acc<NT>& acc, __gm__ F* a, __gm__ S* as, __gm__ F* b, __gm__ S* bs,
    int k, int n, int col, int offset)
{
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    ProjectionStage<NT, KT> tail;
    tail.prefetch(a, as, b, bs, k, n, col, offset, 0);
    tail.compute(acc, 0, offset == 0);
}

template <int NT>
__aicore__ inline void project_fp8_acc(
    Acc<NT>& acc, __gm__ F* a, __gm__ S* as, __gm__ F* b, __gm__ S* bs, int k, int n, int col)
{
    const int full = k / ProjectionK;
    ProjectionStage<NT, ProjectionK> stage;
    if (full > 0) stage.prefetch(a, as, b, bs, k, n, col, 0, 0);
    if (full > 1) stage.prefetch(a, as, b, bs, k, n, col, ProjectionK, 1);
    for (int block = 0; block < full; ++block) {
        const int slot = block % 2;
        stage.compute(acc, slot, block == 0);
        if (block + 2 < full) {
            const auto event = static_cast<event_t>(slot);
            set_flag(PIPE_MTE1, PIPE_MTE2, event);
            wait_flag(PIPE_MTE1, PIPE_MTE2, event);
            stage.prefetch(a, as, b, bs, k, n, col, (block + 2) * ProjectionK, slot);
        }
    }
    int offset = full * ProjectionK;
    if (k - offset >= 128) {
        project_tail<NT, 128>(acc, a, as, b, bs, k, n, col, offset);
        offset += 128;
    }
    if (offset < k) project_tail<NT, 64>(acc, a, as, b, bs, k, n, col, offset);
}

template <int NT, typename T>
__aicore__ inline void project_fp8(
    __gm__ F* a, __gm__ S* as, __gm__ F* b, __gm__ S* bs, __gm__ T* output, int k, int n, int col, int output_stride)
{
    Acc<NT> acc;
    TASSIGN(acc, 0);
    project_fp8_acc(acc, a, as, b, bs, k, n, col);
    store_acc<T, NT>(acc, output, output_stride);
}
#endif
}  // namespace dsv41
