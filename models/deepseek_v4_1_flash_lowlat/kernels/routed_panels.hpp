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
constexpr int ScaleStageK = 5120;
constexpr int RawSlots = 4;
constexpr int L1Slots = 2;
constexpr int WeightStageK = 2 * StreamK;
template <int NT>
constexpr int DownWeightStageK = NT == 160 ? StreamK : WeightStageK;
constexpr int WeightL1 = 65536;
constexpr int ActivationL1 = WeightL1 + L1Slots * WeightStageK * 256;
constexpr int L0Pitch = 32768;
constexpr int FreeEvent = 1;
constexpr int ReadyEvent = 0;
constexpr int PackedDownStages = 6;

// The sixth stage skips the A5 SYNCALL IDs (11 through 14).
template <int Depth>
__aicore__ inline constexpr int down_weight_free_event(int slot)
{
    return Depth == PackedDownStages && slot == PackedDownStages - 1 ? 15 : FreeEvent + 2 * slot;
}
static_assert(StreamL0K * 256 <= L0Pitch);
static_assert(4096 + ScaleStageK * 256 / Group <= WeightL1);
static_assert(ActivationL1 + M * ScaleStageK <= 512 * 1024);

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

__aicore__ inline int stream_steps(int k)
{
    return (k + StreamK - 1) / StreamK + (k % StreamK == 192);
}

#ifdef __DAV_VEC__
template <int NT, int KK, TLoadL2Hint Hint = TLoadL2Hint::NotAllocKeep>
__aicore__ inline void stream_load(__gm__ uint8_t* b, int offset, int slot)
{
    constexpr int Half = KK / 2;
    constexpr int RawPitch = StreamK * NT / 4;
    using Raw = Tile<TileType::Vec, uint8_t, Half, NT / 2>;
    using Dense = GlobalTensor<uint8_t, TileShape2D<uint8_t, Half, NT / 2>, BaseShape2D<uint8_t, Half, NT / 2>>;
    Raw packed;
    TASSIGN(packed, slot * RawPitch);
    Dense source(b + offset * NT / 2 + get_subblockid() * Half * NT / 2);
    TLOAD<Hint>(packed, source);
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
    __gm__ uint8_t* next, int next_offset, int k, int step, bool last)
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
    const int dst_slot = step % 2;
    const int weight_slot = (step / 2) % L1Slots;
    const int weight_offset = (step % 2) * StreamK;
    const auto raw_event = static_cast<event_t>(raw_slot);
    const auto dst_event = static_cast<event_t>(dst_slot);
    TASSIGN(packed, raw_slot * RawPitch);
    TASSIGN(converted, RawSlots * RawPitch + dst_slot * ConvertedPitch);
    wait_flag(PIPE_MTE2, PIPE_V, raw_event);
    if (step >= L1Slots) wait_flag(PIPE_MTE3, PIPE_V, dst_event);
    TCVT(converted, packed, RoundMode::CAST_RINT);
    if (next != nullptr) {
        set_flag(PIPE_V, PIPE_MTE2, raw_event);
        wait_flag(PIPE_V, PIPE_MTE2, raw_event);
        stream_prefetch<NT>(next, k, next_offset, raw_slot);
    }
    set_flag(PIPE_V, PIPE_MTE3, dst_event);
    wait_flag(PIPE_V, PIPE_MTE3, dst_event);
    if (weight_offset == 0 && step >= 2 * L1Slots)
        wait_intra_block(PIPE_MTE3, FreeEvent + 2 * weight_slot);
    MatNZ<F, WeightStageK, NT> dst;
    TASSIGN(dst, WeightL1 + weight_slot * WeightStageK * NT);
    TINSERT(dst, converted, weight_offset + get_subblockid() * Half, 0);
    if (weight_offset != 0 || last) set_intra_block(PIPE_MTE3, ReadyEvent + 2 * weight_slot);
    set_flag(PIPE_MTE3, PIPE_V, dst_event);
}

struct PackedCursor {
    int slice = 0;
    int panel = 0;

    __aicore__ void advance(int slices, int panels)
    {
        if (++slice == slices) {
            slice = 0;
            if (++panel == panels) panel = 0;
        }
    }
};

template <int NT>
__aicore__ inline void stream_weight(__gm__ uint8_t* b, int k, int panels = 1, int repeats = 1)
{
    const int steps = stream_steps(k);
    const int total = steps * panels * repeats;
    const int panel_bytes = k * NT / 2;
    PackedCursor current, future;
    for (int slot = 0; slot < RawSlots && slot < total; ++slot) {
        stream_prefetch<NT>(b + future.panel * panel_bytes, k, stream_offset(k, future.slice), slot);
        future.advance(steps, panels);
    }
    for (int step = 0; step < total; ++step) {
        const int offset = stream_offset(k, current.slice);
        auto* next = step + RawSlots < total ? b + future.panel * panel_bytes : nullptr;
        const int next_offset = stream_offset(k, future.slice);
        const bool last = step + 1 == total;
        const int kk = panel_width(k - offset);
        if (kk == StreamK) stream_insert<NT, StreamK>(next, next_offset, k, step, last);
        else if (kk == StreamL0K) stream_insert<NT, StreamL0K>(next, next_offset, k, step, last);
        else stream_insert<NT, KTile>(next, next_offset, k, step, last);
        current.advance(steps, panels);
        future.advance(steps, panels);
    }
    const int stages = (total + 1) / 2;
    // Drain both L1 slots before a subsequent weight stream reuses the ring.
    for (int i = 0; i < L1Slots && i < stages; ++i) {
        int slot = (stages - 1 - i) % L1Slots;
        wait_intra_block(PIPE_MTE3, FreeEvent + 2 * slot);
    }
    for (int i = 0; i < L1Slots && i < total; ++i) {
        int slot = (total - 1 - i) % L1Slots;
        wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(slot));
    }
    pipe_barrier(PIPE_ALL);
}
#endif

#ifdef __DAV_CUBE__
using ActivationStage = Tile<TileType::Mat, F, M, ScaleStageK, BLayout::ColMajor, M, DYNAMIC,
                             SLayout::RowMajor, 512>;
template <int NT>
using BScaleStage = Tile<TileType::Mat, S, ScaleStageK / Group, NT, BLayout::ColMajor,
                         DYNAMIC, NT, SLayout::ColMajor, 32>;
using AScaleStage = Tile<TileType::Mat, S, M, ScaleStageK / Group, BLayout::RowMajor,
                         M, DYNAMIC, SLayout::RowMajor, 32>;

template <int NT, TLoadL2Hint WeightHint = TLoadL2Hint::NormalFirstVictim>
__aicore__ inline void load_scale_stage(
    AScaleStage &a, BScaleStage<NT> &b, __gm__ S* as, __gm__ S* bs, int k, int n, int col, int offset,
    bool load_a, bool load_b)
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
    if (load_a) TLOAD(a, ag);
    if (load_b) TLOAD<WeightHint>(b, bg);
}

template <int NT, int K0, int StageK>
__aicore__ inline void stream_multiply(
    Acc<NT> &out, ActivationStage &activation, MatNZ<F, StageK, NT> &weight,
    AScaleStage &as, BScaleStage<NT> &bs, int local, int offset, int step)
{
    TileLeft<F, M, K0> a;
    TileRight<F, K0, NT> b;
    TileLeftScale<S, M, K0 / Group> sa;
    TileRightScale<S, K0 / Group, NT> sb;
    const int slot = ((offset + local) / StreamL0K) % 2;
    const auto event = static_cast<event_t>(slot);
    wait_flag(PIPE_M, PIPE_MTE1, event);
    TASSIGN(a, slot * L0Pitch);
    TASSIGN(b, slot * L0Pitch);
    TASSIGN(sa, GetScaleAddr(a.data()));
    TASSIGN(sb, GetScaleAddr(b.data()));
    const int scale_offset = (offset % ScaleStageK + local) / Group;
    TEXTRACT(a, activation, 0, offset % ScaleStageK + local);
    TEXTRACT(b, weight, step % (StageK / StreamK) * StreamK + local, 0);
    TEXTRACT(sa, as, 0, scale_offset);
    TEXTRACT(sb, bs, scale_offset, 0);
    set_flag(PIPE_MTE1, PIPE_M, event);
    wait_flag(PIPE_MTE1, PIPE_M, event);
    if (offset + local == 0) TMATMUL_MX(out, a, sa, b, sb);
    else TMATMUL_MX(out, out, a, sa, b, sb);
    set_flag(PIPE_M, PIPE_MTE1, event);
}

template <int NT, int KK, int Depth = L1Slots, int StageK = WeightStageK>
__aicore__ inline void stream_stage(Acc<NT> &out, ActivationStage &activation,
                                  AScaleStage &as, BScaleStage<NT> &bs, int offset, int step, bool last)
{
    constexpr int Slices = StageK / StreamK;
    const int b_slot = (step / Slices) % Depth;
    MatNZ<F, StageK, NT> weight;
    TASSIGN(weight, WeightL1 + b_slot * StageK * NT);
    if (step % Slices == 0) {
        for (int lane = 0; lane < 2; ++lane)
            wait_intra_block(PIPE_MTE1, ReadyEvent + 2 * b_slot + lane * LaneEventOffset);
    }
    constexpr int K0 = KK < StreamL0K ? KK : StreamL0K;
    for (int local = 0; local < KK; local += K0) {
        stream_multiply<NT, K0, StageK>(out, activation, weight, as, bs, local, offset, step);
    }
    if (step % Slices == Slices - 1 || last) {
        for (int lane = 0; lane < 2; ++lane)
            set_intra_block(PIPE_MTE1, down_weight_free_event<Depth>(b_slot) + lane * LaneEventOffset);
    }
}

template <int NT, int Depth = L1Slots, int StageK = WeightStageK>
__aicore__ inline void stream_projection_acc(
    Acc<NT> &acc, __gm__ F* a, __gm__ S* as, __gm__ S* bs, int k, int n, int col,
    bool reuse_a = false, bool reuse_b = false, int first_step = 0, bool drain = true)
{
    AScaleStage a_scale;
    BScaleStage<NT> b_scale;
    ActivationStage activation;
    TASSIGN(activation, ActivationL1);
    TASSIGN(a_scale, 0);
    TASSIGN(b_scale, 4096);
    int step = first_step;
    if (first_step == 0) {
        for (int slot = 0; slot < 2; ++slot)
            set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(slot));
    }
    for (int offset = 0; offset < k; ++step) {
        if (offset % ScaleStageK == 0) {
            if (offset != 0) {
                set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
                wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
            }
            const int valid = (k - offset < ScaleStageK) ? k - offset : ScaleStageK;
            const bool load_a = !reuse_a || k > ScaleStageK;
            const bool load_b = !reuse_b || k > ScaleStageK;
            activation.SetValidCol(valid);
            using ActivationGM = GM<F, M, DYNAMIC>;
            ActivationGM src(a + offset, {M, valid}, {M, k});
            if (load_a) TLOAD(activation, src);
            load_scale_stage<NT>(a_scale, b_scale, as, bs, k, n, col, offset, load_a, load_b);
            if (load_a || load_b) {
                set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
                wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
            }
        }
        int kk = panel_width(k - offset);
        const bool last = drain && offset + kk == k;
        if (kk == StreamK) stream_stage<NT, StreamK, Depth, StageK>(acc, activation, a_scale, b_scale, offset, step, last);
        else if (kk == StreamL0K) stream_stage<NT, StreamL0K, Depth, StageK>(acc, activation, a_scale, b_scale, offset, step, last);
        else stream_stage<NT, KTile, Depth, StageK>(acc, activation, a_scale, b_scale, offset, step, last);
        offset += kk;
    }
    if (drain)
        for (int slot = 0; slot < 2; ++slot)
            wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(slot));
}

template <int NT, typename Out>
__aicore__ inline void stream_projection(
    __gm__ F* a, __gm__ S* as, __gm__ S* bs, __gm__ Out* out, int k, int n, int col, int out_stride)
{
    Acc<NT> acc;
    TASSIGN(acc, 0);
    stream_projection_acc(acc, a, as, bs, k, n, col);
    store_acc<Out, NT>(acc, out, out_stride);
}
#endif
}  // namespace dsv41
