// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once

#include "mxfp8_projection_m16.hpp"

namespace dsv41 {
constexpr int StreamK = 256;
constexpr int StreamL0K = 128;
constexpr int ScaleStageK = 4096;
constexpr int RawSlots = 4;
constexpr int L1Slots = 2;
constexpr int WeightL1 = 65536;
constexpr int FreeEvent = 1;
constexpr int ReadyEvent = 0;

__aicore__ inline int panel_width(int remaining)
{
    if (remaining >= 256) return 256;
    if (remaining >= 128) return 128;
    return 64;
}

__aicore__ inline int stream_offset(int k, int step)
{
    int offset = step * StreamK;
    if (k % StreamK == 192 && offset == k - 192 + StreamK) return k - 64;
    return offset;
}

#ifdef __DAV_VEC__
template <int NT, int KK>
__aicore__ inline void stream_load(__gm__ uint8_t* b, int offset, int slot)
{
    constexpr int Half = KK / 2;
    constexpr int RawPitch = StreamK * NT / 4;
    using Raw = Tile<TileType::Vec, uint8_t, Half, NT / 2>;
    using Dense = GlobalTensor<uint8_t, TileShape2D<uint8_t, Half, NT / 2>, BaseShape2D<uint8_t, Half, NT / 2>>;
    Raw packed;
    TASSIGN(packed, slot * RawPitch);
    Dense source(b + offset * NT / 2 + get_subblockid() * Half * NT / 2);
    TLOAD<TLoadL2Hint::NotAllocKeep>(packed, source);
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(slot));
}

template <int NT>
__aicore__ inline void stream_prefetch(__gm__ uint8_t* b, int k, int offset, int slot)
{
    int remaining = k - offset;
    if (remaining >= StreamK) stream_load<NT, StreamK>(b, offset, slot);
    else if (remaining >= StreamL0K) stream_load<NT, StreamL0K>(b, offset, slot);
    else stream_load<NT, KTile>(b, offset, slot);
}

template <int NT, int KK>
__aicore__ inline void stream_insert(
    __gm__ uint8_t* b, int k, int step, int offset, bool stage_l1, bool use_cube, bool reload)
{
    constexpr int Half = KK / 2;
    constexpr int RawPitch = StreamK * NT / 4;
    constexpr int ConvertedPitch = (StreamK / 2 + 1) * NT;
    using Packed = Tile<TileType::Vec, float4_e2m1x2_t, Half, NT>;
    using NZ = Tile<TileType::Vec, F, Half, NT, BLayout::ColMajor, Half, NT, SLayout::RowMajor,
                    512, PadValue::Null, CompactMode::RowPlusOne>;
    Packed packed;
    NZ converted;
    const int raw_slot = step % RawSlots;
    const int dst_slot = step % L1Slots;
    const auto raw_event = static_cast<event_t>(raw_slot);
    const auto dst_event = static_cast<event_t>(dst_slot);
    TASSIGN(packed, raw_slot * RawPitch);
    TASSIGN(converted, RawSlots * RawPitch + dst_slot * ConvertedPitch);
    wait_flag(PIPE_MTE2, PIPE_V, raw_event);
    if (stage_l1 && step >= L1Slots) wait_flag(PIPE_MTE3, PIPE_V, dst_event);
    TCVT(converted, packed, RoundMode::CAST_RINT);
    if (reload) {
        set_flag(PIPE_V, PIPE_MTE2, raw_event);
        wait_flag(PIPE_V, PIPE_MTE2, raw_event);
        stream_prefetch<NT>(b, k, stream_offset(k, step + RawSlots), raw_slot);
    }
    if (stage_l1) {
        set_flag(PIPE_V, PIPE_MTE3, dst_event);
        wait_flag(PIPE_V, PIPE_MTE3, dst_event);
        if (use_cube && step >= L1Slots) wait_intra_block(PIPE_MTE3, FreeEvent + 2 * dst_slot);
        MatNZ<F, KK, NT> dst;
        TASSIGN(dst, WeightL1 + dst_slot * StreamK * NT);
        TINSERT(dst, converted, get_subblockid() * Half, 0);
        if (use_cube) set_intra_block(PIPE_MTE3, ReadyEvent + 2 * dst_slot);
        set_flag(PIPE_MTE3, PIPE_V, dst_event);
    }
}

template <int NT>
__aicore__ inline void stream_weight(__gm__ uint8_t* b, int k, bool stage_l1 = true, bool use_cube = true)
{
    for (int slot = 0; slot < RawSlots && stream_offset(k, slot) < k; ++slot) {
        stream_prefetch<NT>(b, k, stream_offset(k, slot), slot);
    }
    int step = 0;
    for (int offset = 0; offset < k; ++step) {
        const bool reload = stream_offset(k, step + RawSlots) < k;
        const int kk = panel_width(k - offset);
        if (kk == StreamK) stream_insert<NT, StreamK>(b, k, step, offset, stage_l1, use_cube, reload);
        else if (kk == StreamL0K) stream_insert<NT, StreamL0K>(b, k, step, offset, stage_l1, use_cube, reload);
        else stream_insert<NT, KTile>(b, k, step, offset, stage_l1, use_cube, reload);
        offset += kk;
    }
    for (int i = 0; stage_l1 && i < L1Slots && i < step; ++i) {
        int slot = (step - 1 - i) % L1Slots;
        if (use_cube) wait_intra_block(PIPE_MTE3, FreeEvent + 2 * slot);
        wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(slot));
    }
    pipe_barrier(PIPE_ALL);
}
#endif

#ifdef __DAV_CUBE__
template <int NT>
using BScaleStage = Tile<TileType::Mat, S, ScaleStageK / Group, NT, BLayout::ColMajor,
                         DYNAMIC, NT, SLayout::ColMajor, 32>;
using AScaleStage = Tile<TileType::Mat, S, M, ScaleStageK / Group, BLayout::RowMajor,
                         M, DYNAMIC, SLayout::RowMajor, 32>;

template <int NT>
__aicore__ inline void load_scale_stage(
    AScaleStage &a, BScaleStage<NT> &b, __gm__ S* as, __gm__ S* bs, int k, int n, int col, int offset)
{
    const int q = k / Group;
    const int begin = offset / Group;
    const int valid = (k - offset < ScaleStageK ? k - offset : ScaleStageK) / Group;
    a.SetValidCol(valid);
    b.SetValidRow(valid);
    using AScaleGM = GM<S, M, DYNAMIC, Layout::MX_A_ZZ>;
    using BScaleGM = GM<S, DYNAMIC, NT, Layout::MX_B_NN>;
    AScaleGM ag(as + begin * M, typename AScaleGM::Shape(M, valid), typename AScaleGM::Stride(M, q));
    BScaleGM bg(bs + col * q + begin * 16, typename BScaleGM::Shape(valid, NT), typename BScaleGM::Stride(q, n));
    TLOAD(a, ag);
    TLOAD(b, bg);
}

template <int NT, int KK, int K0>
__aicore__ inline void stream_multiply(
    Acc<NT> &out, MatNZ<F, M, KK> &activation, MatNZ<F, KK, NT> &weight,
    AScaleStage &as, BScaleStage<NT> &bs, int k_offset, int scale_offset, bool first)
{
    TileLeft<F, M, K0> a;
    TileRight<F, K0, NT> b;
    TileLeftScale<S, M, K0 / Group> sa;
    TileRightScale<S, K0 / Group, NT> sb;
    TASSIGN(a, 0);
    TASSIGN(b, 0);
    TASSIGN(sa, GetScaleAddr(a.data()));
    TASSIGN(sb, GetScaleAddr(b.data()));
    TEXTRACT(a, activation, 0, k_offset);
    TEXTRACT(b, weight, k_offset, 0);
    TEXTRACT(sa, as, 0, scale_offset / Group);
    TEXTRACT(sb, bs, scale_offset / Group, 0);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    if (first) TMATMUL_MX(out, a, sa, b, sb);
    else TMATMUL_MX(out, out, a, sa, b, sb);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
}

template <int NT, int KK>
__aicore__ inline void stream_stage(
    Acc<NT> &out, __gm__ F* a, AScaleStage &as, BScaleStage<NT> &bs, int k, int offset, int slot)
{
    MatNZ<F, M, KK> activation;
    MatNZ<F, KK, NT> weight;
    TASSIGN(activation, 0);
    TASSIGN(weight, WeightL1 + slot * StreamK * NT);
    int available = offset % ScaleStageK;
    using ActivationGM = GM<F, M, KK>;
    ActivationGM source(a + offset, typename ActivationGM::Shape(M, KK), typename ActivationGM::Stride(M, k));
    TLOAD(activation, source);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    for (int lane = 0; lane < 2; ++lane)
        wait_intra_block(PIPE_MTE1, ReadyEvent + 2 * slot + lane * LaneEventOffset);
    constexpr int K0 = KK < StreamL0K ? KK : StreamL0K;
    for (int local = 0; local < KK; local += K0) {
        stream_multiply<NT, KK, K0>(out, activation, weight, as, bs, local, available + local, offset + local == 0);
    }
    for (int lane = 0; lane < 2; ++lane)
        set_intra_block(PIPE_MTE1, FreeEvent + 2 * slot + lane * LaneEventOffset);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
}

template <int NT, typename Out>
__aicore__ inline void stream_projection(
    __gm__ F* a, __gm__ S* as, __gm__ S* bs, __gm__ Out* out, int k, int n, int col, int out_stride)
{
    AScaleStage a_scale;
    BScaleStage<NT> b_scale;
    TASSIGN(a_scale, 4096);
    TASSIGN(b_scale, 8192);
    Acc<NT> acc;
    TASSIGN(acc, 0);
    int step = 0;
    for (int offset = 0; offset < k; ++step) {
        if (offset % ScaleStageK == 0)
            load_scale_stage<NT>(a_scale, b_scale, as, bs, k, n, col, offset);
        int slot = step % L1Slots;
        int kk = panel_width(k - offset);
        if (kk == StreamK) stream_stage<NT, StreamK>(acc, a, a_scale, b_scale, k, offset, slot);
        else if (kk == StreamL0K) stream_stage<NT, StreamL0K>(acc, a, a_scale, b_scale, k, offset, slot);
        else stream_stage<NT, KTile>(acc, a, a_scale, b_scale, k, offset, slot);
        offset += kk;
    }
    store_acc<Out, NT>(acc, out, out_stride);
}
#endif
}  // namespace dsv41
