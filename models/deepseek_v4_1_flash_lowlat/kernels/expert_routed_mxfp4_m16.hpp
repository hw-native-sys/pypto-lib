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
constexpr int Panel = 64;
constexpr int Lanes = 2;
constexpr int FP4Stage = 32768;
constexpr int FP4RawUb = 16384;

#ifdef __DAV_VEC__
struct NoActivation {
    __aicore__ inline void operator()(int) {}
};

template <typename PrepareActivation>
__aicore__ inline void produce_fp4(__gm__ uint8_t* b, int k, int n, int col, PrepareActivation& prepare, int stride = 0, bool first_prefetched = false)
{
    constexpr int Slots = 4;
    constexpr int RawBytes = KTile * Panel / 2;
    constexpr int RawUb = FP4RawUb;
    constexpr int Nzuk = RawUb + Slots * RawBytes;
    using Raw = Tile<TileType::Vec, uint8_t, KTile, Panel / 2>;
    using FP4 = Tile<TileType::Vec, float4_e2m1x2_t, KTile, Panel>;
    using NZ = Tile<TileType::Vec, F, KTile, Panel, BLayout::ColMajor, KTile, Panel,
                    SLayout::RowMajor, 512, PadValue::Null, CompactMode::RowPlusOne>;
    using Packed = GM<uint8_t, KTile, Panel / 2>;
    int lane = get_subblockid();
    int panel = col + lane * Panel;
    if (panel >= n) return;
    int steps = k / KTile;
    if (stride == 0) stride = n;
    Raw raw[Slots];
    FP4 fp4[Slots];
    for (int slot = 0; slot < Slots; ++slot) {
        TASSIGN(raw[slot], RawUb + slot * RawBytes);
        TASSIGN(fp4[slot], RawUb + slot * RawBytes);
        if (slot < steps && !(first_prefetched && slot == 0)) {
            Packed src(b + slot * KTile * (stride / 2) + panel / 2,
                       typename Packed::Shape(KTile, Panel / 2), typename Packed::Stride(KTile, n / 2));
            TLOAD<TLoadL2Hint::NotAllocKeep>(raw[slot], src);
            set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(slot));
        }
    }
    NZ converted;
    MatNZ<F, KTile, Panel> bm;
    TASSIGN(converted, Nzuk);
    TASSIGN(bm, FP4Stage + lane * KTile * Panel);
    for (int step = 0; step < steps; ++step) {
        int slot = step % Slots;
        auto event = static_cast<event_t>(slot);
        wait_flag(PIPE_MTE2, PIPE_V, event);
        TCVT(converted, fp4[slot], RoundMode::CAST_RINT);
        if (step + Slots < steps) {
            set_flag(PIPE_V, PIPE_MTE2, event);
            wait_flag(PIPE_V, PIPE_MTE2, event);
            Packed src(b + (step + Slots) * KTile * (stride / 2) + panel / 2,
                       typename Packed::Shape(KTile, Panel / 2), typename Packed::Stride(KTile, n / 2));
            TLOAD<TLoadL2Hint::NotAllocKeep>(raw[slot], src);
            set_flag(PIPE_MTE2, PIPE_V, event);
        }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
        if (step != 0) wait_intra_block(PIPE_MTE3, WeightFree);
        TINSERT(bm, converted, 0, 0);
        set_intra_block(PIPE_MTE3, WeightReady);
        if (lane == 0) prepare(step * KTile);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
    }
    wait_intra_block(PIPE_MTE3, WeightFree);
    // Retire the current conversion before a subsequent call reuses the raw UB slots.
    pipe_barrier(PIPE_ALL);
}

__aicore__ inline void produce_fp4(__gm__ uint8_t* b, int k, int n, int col, bool first_prefetched = false)
{
    NoActivation prepare;
    produce_fp4(b, k, n, col, prepare, 0, first_prefetched);
}

__aicore__ inline void prefetch_fp4_first(__gm__ uint8_t* weight, int width, int col)
{
    Tile<TileType::Vec, uint8_t, KTile, Panel / 2> raw;
    TASSIGN(raw, FP4RawUb);
    using Packed = GM<uint8_t, KTile, Panel / 2>;
    Packed src(weight + col / 2, typename Packed::Shape(KTile, Panel / 2),
               typename Packed::Stride(KTile, width / 2));
    TLOAD<TLoadL2Hint::NotAllocKeep>(raw, src);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
}
#endif

#ifdef __DAV_CUBE__
template <typename Activation>
__aicore__ inline void project_fp4(
    Acc<Panel>* acc, __gm__ S* weight_scale, int k, int n, int col, Activation& load_a, int stride = 0)
{
    MatNZ<F, M, KTile> am;
    MatAS<KTile> as;
    MatNZ<F, KTile, Panel> bm;
    MatBS<Panel> bs;
    TASSIGN(am, AData);
    TASSIGN(as, AScale);
    TASSIGN(bs, BScale);
    if (stride == 0) stride = n;
    for (int offset = 0; offset < k; offset += KTile) {
        load_a(am, as, offset);
        for (int lane = 0; lane < Lanes && col + lane * Panel < n; ++lane) {
            TASSIGN(bm, FP4Stage + lane * KTile * Panel);
            load_weight_scales<Panel>(bs, weight_scale, k, stride, offset, col + lane * Panel);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
            int event_offset = lane * LaneEventOffset;
            wait_intra_block(PIPE_MTE1, WeightReady + event_offset);
            accumulate<Panel>(acc[lane], am, as, bm, bs, offset == 0);
            set_intra_block(PIPE_MTE1, WeightFree + event_offset);
            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        }
        load_a.release();
    }
}

struct LoadGMActivation {
    __gm__ F* payload;
    __gm__ S* scale;
    int k;
    __aicore__ inline void release() {}
    __aicore__ inline void operator()(MatNZ<F, M, KTile>& a, MatAS<KTile>& s, int offset)
    {
        load_activation(a, s, payload, scale, k, offset);
    }
};
#endif
}  // namespace dsv41
