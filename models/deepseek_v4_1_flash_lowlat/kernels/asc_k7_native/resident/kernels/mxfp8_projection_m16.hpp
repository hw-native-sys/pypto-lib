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
inline constexpr auto WtShareStoreHint = static_cast<pto::TStoreL2Hint>(12);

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

// The opaque ND alias writes contiguous cartridge bytes into the same L1
// destination. TEXTRACT sees an already ordered (K32,N16,N16,K32) tile.
template <int K, int N, bool PackedRight>
using ProjectionB = std::conditional_t<PackedRight,
    Tile<TileType::Mat, F, K, N, BLayout::RowMajor, K, N, SLayout::ColMajor, 512>,
    MatNZ<F, K, N>>;

template <int K, int N>
using ProjectionRawB = Tile<TileType::Mat, uint8_t, K, N, BLayout::RowMajor, K, N, SLayout::NoneBox>;

template <int K, int N, bool PackedRight>
__aicore__ inline void load_projection_b(ProjectionB<K, N, PackedRight>& logical,
    ProjectionRawB<K, N>& bytes, __gm__ F* panel, int full_k, int full_n, int k_start)
{
    if constexpr (PackedRight) {
        using Carrier = GM<uint8_t, K, N>;
        Carrier source(reinterpret_cast<__gm__ uint8_t *>(panel + k_start * N), {K, N}, {K, N});
        TLOAD<TLoadL2Hint::NotAllocKeep>(bytes, source);
    } else {
        using Carrier = GM<F, K, N, Layout::NZ>;
        Carrier source(panel + k_start * 32, {K, N}, {full_k, full_n});
        TLOAD<TLoadL2Hint::NotAllocKeep>(logical, source);
    }
}

constexpr int L0SlotBytes = 32 * 1024;
constexpr int ProjectionL0K = 128;

struct MxCubePipeline {
    int step = 0;

    __aicore__ void start()
    {
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    }

    __aicore__ void drain()
    {
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    }

    template <int NT, int KK, int K0, typename AS, typename BPayload, typename BS>
    __aicore__ void multiply(
        Acc<NT>& acc, MatNZ<F, M, KK>& am, AS& as, BPayload& bm, BS& bs,
        int offset, int scale_offset, bool right_staged = false)
    {
        static_assert(K0 * NT <= L0SlotBytes);
        const int slot = step % 2;
        const auto event = static_cast<event_t>(slot);
        TileLeft<F, M, K0> a;
        TileRight<F, K0, NT> b;
        TileLeftScale<S, M, K0 / Group> a_scale;
        TileRightScale<S, K0 / Group, NT> b_scale;
        TASSIGN(a, slot * L0SlotBytes);
        TASSIGN(b, slot * L0SlotBytes);
        TASSIGN(a_scale, GetScaleAddr(a.data()));
        TASSIGN(b_scale, GetScaleAddr(b.data()));
        wait_flag(PIPE_M, PIPE_MTE1, event);
        TEXTRACT(a, am, 0, offset);
        if (!right_staged) TEXTRACT(b, bm, offset, 0);
        TEXTRACT(a_scale, as, 0, scale_offset / Group);
        if (!right_staged) TEXTRACT(b_scale, bs, scale_offset / Group, 0);
        set_flag(PIPE_MTE1, PIPE_M, event);
        wait_flag(PIPE_MTE1, PIPE_M, event);
        if (step == 0) TMATMUL_MX(acc, a, a_scale, b, b_scale);
        else TMATMUL_MX(acc, acc, a, a_scale, b, b_scale);
        set_flag(PIPE_M, PIPE_MTE1, event);
        ++step;
    }
};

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

template <typename T, int NT, int ValidRows = M,
          pto::TStoreL2Hint L2Hint = pto::TStoreL2Hint::NormalFirstVictim>
__aicore__ inline void store_acc(TileAcc<float, M, NT, ValidRows>& acc, __gm__ T* output, int n)
{
    using Global = GM<T, ValidRows, NT>;
    const int rows = acc.GetValidRow();
    Global target(output, typename Global::Shape(rows, NT), typename Global::Stride(rows, n));
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    TSTORE<L2Hint>(target, acc);
    pipe_barrier(PIPE_ALL);
}

template <typename T, int NT, int ValidRows = M>
__aicore__ inline void store_acc_wt12(TileAcc<float, M, NT, ValidRows>& acc, __gm__ T* output, int n)
{
    store_acc<T, NT, ValidRows, WtShareStoreHint>(acc, output, n);
}

constexpr int ProjectionK = 512;
constexpr int NarrowProjectionK = 1024;
constexpr int ProjectionSlots = 4;
constexpr int ProjectionSlot = 512 * 1024 / ProjectionSlots;

template <int NT, int KT, int Base, int SlotBytes, bool PackedRight = false>
struct ProjectionStage {
    static constexpr int AScaleOffset = M * KT;
    static constexpr int WeightOffset = AScaleOffset + 512;
    static constexpr int BScaleOffset = SlotBytes - 4096;
    MatNZ<F, M, KT> activation;
    MatAS<KT> activation_scale;
    ProjectionB<KT, NT, PackedRight> weight;
    ProjectionRawB<KT, NT> weight_bytes;
    ProjectBS<NT, KT> weight_scale;

    __aicore__ void bind_weight(int offset)
    {
        TASSIGN(weight, offset);
        if constexpr (PackedRight) TASSIGN(weight_bytes, offset);
    }

    __aicore__ void load_weight(__gm__ F *panel, int full_k, int full_n, int k_start)
    {
        load_projection_b<KT, NT, PackedRight>(weight, weight_bytes, panel, full_k, full_n, k_start);
    }

    __aicore__ void bind(int slot)
    {
        static_assert(WeightOffset + KT * NT <= BScaleOffset);
        static_assert(BScaleOffset + KT / Group * NT <= SlotBytes);
        const int base = Base + slot * SlotBytes;
        TASSIGN(activation, base);
        TASSIGN(activation_scale, base + AScaleOffset);
        bind_weight(base + WeightOffset);
        TASSIGN(weight_scale, base + BScaleOffset);
    }

    __aicore__ void prefetch(__gm__ F* a, __gm__ S* as, __gm__ F* b, __gm__ S* bs,
                             int k, int n, int col, int offset, int slot)
    {
        bind(slot);
        constexpr int ScaleRows = KT / Group;
        using A = GM<F, M, KT>;
        using AS = GM<S, M, ScaleRows, Layout::MX_A_ZZ>;
        using BS = GM<S, ScaleRows, NT, Layout::MX_B_NN>;
        const int scale_col = offset / Group;
        const int groups = k / Group;
        A ag(a + offset, typename A::Shape(M, KT), typename A::Stride(M, k));
        AS asg(as + scale_col * M, typename AS::Shape(M, ScaleRows), typename AS::Stride(M, groups));
        BS bsg(bs + col * groups + scale_col * 16, typename BS::Shape(ScaleRows, NT), typename BS::Stride(groups, n));
        TLOAD(activation, ag);
        TLOAD(activation_scale, asg);
        load_weight(b + col * k, k, n, offset);
        TLOAD(weight_scale, bsg);
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
    }

    __aicore__ void compute(Acc<NT>& acc, MxCubePipeline& cube, int slot)
    {
        bind(slot);
        wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
        constexpr int CubeK = NT <= 64 ? 512 : NT <= 128 ? 256 : ProjectionL0K;
        constexpr int K0 = KT < CubeK ? KT : CubeK;
        for (int inner = 0; inner < KT; inner += K0) {
            cube.multiply<NT, KT, K0>(acc, activation, activation_scale, weight, weight_scale, inner, inner);
        }
    }
};

template <int NT, int KT, int Base, int SlotBytes>
__aicore__ inline void project_tail(
    Acc<NT>& acc, MxCubePipeline& cube, __gm__ F* a, __gm__ S* as, __gm__ F* b, __gm__ S* bs,
    int k, int n, int col, int offset)
{
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    ProjectionStage<NT, KT, Base, SlotBytes> tail;
    tail.prefetch(a, as, b, bs, k, n, col, offset, 0);
    tail.compute(acc, cube, 0);
}

template <int NT, int Base = 0, int Slots = ProjectionSlots, int SlotBytes = ProjectionSlot>
__aicore__ inline void project_fp8_acc(
    Acc<NT>& acc, __gm__ F* a, __gm__ S* as, __gm__ F* b, __gm__ S* bs,
    int k, int n, int col, int begin, int end)
{
    static_assert(Base + Slots * SlotBytes <= 512 * 1024);
    constexpr int StageK = NT <= 64 && SlotBytes >= ProjectionSlot ? NarrowProjectionK : ProjectionK;
    const int full = (end - begin) / StageK;
    ProjectionStage<NT, StageK, Base, SlotBytes> stage;
    MxCubePipeline cube;
    cube.start();
    ProjectionStage<NT, 256, Base, SlotBytes> prefetched_tail;
    const bool has_tail_slot = full < Slots && (end - begin) % StageK == 256;
    for (int slot = 0; slot < Slots && slot < full; ++slot) {
        stage.prefetch(a, as, b, bs, k, n, col, begin + slot * StageK, slot);
    }
    if (has_tail_slot) prefetched_tail.prefetch(a, as, b, bs, k, n, col, begin + full * StageK, full);
    for (int block = 0; block < full; ++block) {
        const int slot = block % Slots;
        stage.compute(acc, cube, slot);
        if (block + Slots < full) {
            const auto event = static_cast<event_t>(slot);
            set_flag(PIPE_MTE1, PIPE_MTE2, event);
            wait_flag(PIPE_MTE1, PIPE_MTE2, event);
            const int offset = begin + (block + Slots) * StageK;
            stage.prefetch(a, as, b, bs, k, n, col, offset, slot);
        }
    }
    int offset = begin + full * StageK;
    if constexpr (StageK > ProjectionK) {
        if (end - offset >= ProjectionK) {
            project_tail<NT, ProjectionK, Base, SlotBytes>(acc, cube, a, as, b, bs, k, n, col, offset);
            offset += ProjectionK;
        }
    }
    if (has_tail_slot) {
        prefetched_tail.compute(acc, cube, full);
        offset += 256;
    } else if (end - offset >= 256) {
        project_tail<NT, 256, Base, SlotBytes>(acc, cube, a, as, b, bs, k, n, col, offset);
        offset += 256;
    }
    if (end - offset >= 128) {
        project_tail<NT, 128, Base, SlotBytes>(acc, cube, a, as, b, bs, k, n, col, offset);
        offset += 128;
    }
    if (offset < end) project_tail<NT, 64, Base, SlotBytes>(acc, cube, a, as, b, bs, k, n, col, offset);
    cube.drain();
}

template <int NT>
__aicore__ inline void project_fp8_acc(
    Acc<NT>& acc, __gm__ F* a, __gm__ S* as, __gm__ F* b, __gm__ S* bs, int k, int n, int col)
{
    project_fp8_acc(acc, a, as, b, bs, k, n, col, 0, k);
}

template <int NT, typename T, int Base = 0, int Slots = ProjectionSlots, int SlotBytes = ProjectionSlot,
          pto::TStoreL2Hint L2Hint = pto::TStoreL2Hint::NormalFirstVictim>
__aicore__ inline void project_fp8(
    __gm__ F* a, __gm__ S* as, __gm__ F* b, __gm__ S* bs, __gm__ T* output,
    int k, int n, int col, int output_stride, int begin, int end)
{
    Acc<NT> acc;
    TASSIGN(acc, 0);
    project_fp8_acc<NT, Base, Slots, SlotBytes>(acc, a, as, b, bs, k, n, col, begin, end);
    store_acc<T, NT, M, L2Hint>(acc, output, output_stride);
}

#endif
}  // namespace dsv41
