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
template <int NT>
__aicore__ inline void accumulate(
    Acc<NT>& acc, MatNZ<F, M, KTile>& am, MatAS<KTile>& as,
    MatNZ<F, KTile, NT>& bm, MatBS<NT>& bs, bool first)
{
    TileLeft<F, M, KTile> a;
    TileRight<F, KTile, NT> b;
    TileLeftScale<S, M, Groups> a_scale;
    TileRightScale<S, Groups, NT> b_scale;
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

template <int NT>
__aicore__ inline void prefetch_fp8(
    __gm__ F* a, __gm__ S* as, __gm__ F* b, __gm__ S* bs, int k, int n, int col, int offset, int slot)
{
    constexpr int SlotStride = 32768;
    MatNZ<F, M, KTile> am;
    MatAS<KTile> ams;
    MatNZ<F, KTile, NT> bm;
    MatBS<NT> bms;
    int base = slot * SlotStride;
    TASSIGN(am, base + AData);
    TASSIGN(ams, base + AScale);
    TASSIGN(bm, base + BData);
    TASSIGN(bms, base + BScale);
    using GlobalB = GM<F, KTile, NT, Layout::NZ>;
    load_activation(am, ams, a, as, k, offset);
    GlobalB bg(b + col * k + offset * 32, typename GlobalB::Shape(KTile, NT),
               typename GlobalB::Stride(k, n));
    TLOAD<TLoadL2Hint::NotAllocKeep>(bm, bg);
    load_weight_scales<NT>(bms, bs, k, n, offset, col);
    set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
}

template <int NT>
__aicore__ inline void project_fp8_acc(
    Acc<NT>& acc, __gm__ F* a, __gm__ S* as, __gm__ F* b, __gm__ S* bs, int k, int n, int col)
{
    constexpr int SlotStride = 32768;
    MatNZ<F, M, KTile> am;
    MatAS<KTile> ams;
    MatNZ<F, KTile, NT> bm;
    MatBS<NT> bms;
    prefetch_fp8<NT>(a, as, b, bs, k, n, col, 0, 0);
    if (k > KTile) prefetch_fp8<NT>(a, as, b, bs, k, n, col, KTile, 1);
    for (int offset = 0; offset < k; offset += KTile) {
        int slot = (offset / KTile) % 2;
        int base = slot * SlotStride;
        auto event = static_cast<event_t>(slot);
        TASSIGN(am, base + AData);
        TASSIGN(ams, base + AScale);
        TASSIGN(bm, base + BData);
        TASSIGN(bms, base + BScale);
        wait_flag(PIPE_MTE2, PIPE_MTE1, event);
        accumulate<NT>(acc, am, ams, bm, bms, offset == 0);
        if (offset + 2 * KTile < k) {
            set_flag(PIPE_MTE1, PIPE_MTE2, event);
            wait_flag(PIPE_MTE1, PIPE_MTE2, event);
            prefetch_fp8<NT>(a, as, b, bs, k, n, col, offset + 2 * KTile, slot);
        }
    }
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
