// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include "projection_plan.hpp"

#ifdef __DAV_CUBE__
namespace head_projection {
using namespace pto;
using Element = bfloat16_t;
template<int R, int C>
using Matrix = Tile<TileType::Mat, Element, R, C, BLayout::ColMajor, R, C, SLayout::RowMajor, 512>;

// Pack one K256 tile directly from the checkpoint's N16 slabs. The
// destination has no gaps between slabs, even for a partial last tile.
__aicore__ inline void fetch(__gm__ Element* weights, Slice slice, int step, int slot) {
    constexpr int stripe = Panel * 16 * sizeof(Element);
    constexpr auto hint = static_cast<uint8_t>(TLoadL2Hint::NotAllocKeep);
    auto* src = weights + nz_offset(slice.col, step * Panel);
    auto* dst = reinterpret_cast<__cbuf__ uint8_t*>(XBytes + slot * SlotBytes);
    pto_copy_gm_to_cbuf_align_v2<uint8_t>(dst, reinterpret_cast<__gm__ uint8_t*>(src),
        0, slice.width / 16, stripe, 0, 0, false, hint, Hidden * 16 * sizeof(Element), stripe);
}

template<bool Target>
__aicore__ inline void prime(__gm__ Element* weights, int owner) {
    const auto first = slice(Target, owner, 0);
#pragma clang loop unroll(disable)
    for (int i = 0; i < Depth; ++i) fetch(weights, first, i, i);
}

template<int Live, int Begin, int Count>
__aicore__ inline void load_rows(__gm__ Element* x) {
    constexpr int width = Count * Panel;
    using Input = Tile<TileType::Mat, Element, Rows, width, BLayout::ColMajor, Live, width,
                       SLayout::RowMajor, 512, PadValue::Zero>;
    using Pitch = pto::Stride<Rows * Hidden, Rows * Hidden, Rows * Hidden, Hidden, 1>;
    GlobalTensor<Element, Shape<1, 1, 1, Live, width>, Pitch> src(x + Begin * Panel);
    Input values;
    TASSIGN(values, Begin * Panel * Rows * sizeof(Element));
    TLOAD(values, src);
}

template<int N>
__aicore__ inline void multiply(int k, int slot, int bank) {
    // The verifier's last N32 used one K256 MAD. All other columns
    // retain the two ordered K128 products and their FP32 accumulator.
    constexpr int step = N == 32 ? Panel : Panel / 2;
    constexpr int l0 = 32768;
    static_assert(step * N * 2 <= l0 && step * Rows * 2 <= l0);
    TileAcc<float, Rows, N> acc;
    Matrix<Rows, Hidden> x;
    Matrix<Panel, N> w;
    TASSIGN(acc, bank * AccBytes);
    TASSIGN(x, 0);
    TASSIGN(w, XBytes + slot * SlotBytes);
#pragma unroll
    for (int half = 0; half < Panel / step; ++half) {
        const auto e = static_cast<event_t>(half);
        TileLeft<Element, Rows, step> a;
        TileRight<Element, step, N> b;
        TASSIGN(a, half * l0);
        TASSIGN(b, half * l0);
        wait_flag(PIPE_M, PIPE_MTE1, e);
        TEXTRACT(a, x, 0, k * Panel + half * step);
        TEXTRACT(b, w, half * step, 0);
        set_flag(PIPE_MTE1, PIPE_M, e);
        wait_flag(PIPE_MTE1, PIPE_M, e);
        if (half == 0 && k == 0) {
            wait_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(4 + bank));
            TMATMUL(acc, a, b);
        } else {
            TMATMUL_ACC(acc, acc, a, b);
        }
        set_flag(PIPE_M, PIPE_MTE1, e);
    }
}

template<int N, class Sink>
__aicore__ inline void publish(int tile, int bank) {
    const auto e = static_cast<event_t>(4 + bank);
    Tile<TileType::Acc, float, Rows, N, BLayout::ColMajor, Sink::Live, N, SLayout::RowMajor, 1024> acc;
    Tile<TileType::Vec, Element, Sink::Live, N> logits;
    TASSIGN(acc, bank * AccBytes);
    TASSIGN(logits, Sink::raw(tile));
    set_flag(PIPE_M, PIPE_FIX, e);
    wait_flag(PIPE_M, PIPE_FIX, e);
    TEXTRACT<decltype(logits), decltype(acc), AccToVecMode::SingleModeVec0>(logits, acc, 0, 0);
    set_intra_block(PIPE_FIX, Sink::TileReady + tile);
    set_flag(PIPE_FIX, PIPE_M, e);
}

// All five weights were issued by this task before its normalization
// ticket. A slot's next owner can start after its last MTE1 extraction.
template<class Sink>
__aicore__ inline void project(__gm__ Element* x, __gm__ Element* weights, int owner, const Sink& sink) {
    constexpr bool target = Sink::Live == 8;
    constexpr int last_width = target ? 32 : 96;
    const int count = tiles(target, owner);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID5);
    load_rows<Sink::Live, 0, Depth>(x);
#pragma clang loop unroll(disable)
    for (int slot = 0; slot < Depth; ++slot)
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
    // The first refill is queued behind the suffix on MTE2.
    load_rows<Sink::Live, Depth, Steps - Depth>(x);
#pragma clang loop unroll(disable)
    for (int t = 0; t < count; ++t) {
        const int bank = t & 1;
        const auto current = slice(target, owner, t);
        const bool more = t + 1 < count;
        const auto ahead = slice(target, owner, t + more);
#pragma clang loop unroll(disable)
        for (int k = 0; k < Steps; ++k) {
            const int slot = k % Depth;
            const auto credit = static_cast<event_t>(slot);
            wait_flag(PIPE_MTE2, PIPE_MTE1, credit);
            if (current.width == Columns) multiply<Columns>(k, slot, bank);
            else multiply<last_width>(k, slot, bank);
            const bool cross = k >= Steps - Depth;
            if (!cross || more) {
                set_flag(PIPE_MTE1, PIPE_MTE2, credit);
                wait_flag(PIPE_MTE1, PIPE_MTE2, credit);
                if (cross) fetch(weights, ahead, slot, slot);
                else fetch(weights, current, k + Depth, slot);
                set_flag(PIPE_MTE2, PIPE_MTE1, credit);
            }
            if constexpr (!target) {
                if (!more) sink.refill(k, current.width < Columns);
            }
        }
        if (current.width == Columns) publish<Columns, Sink>(t, bank);
        else publish<last_width, Sink>(t, bank);
    }
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID5);
}
} // namespace head_projection
#endif
