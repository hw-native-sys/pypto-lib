// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include "draft_moe.hpp"

#if defined(__DAV_CUBE__)
namespace draft_ffn::direct::joint {
constexpr int Groups = Hidden / 32;
constexpr int WeightBase = 192 * 1024;
constexpr int Depth = 5, PacketBytes = 64 * 1024;
constexpr int StripScales = 2 * Groups * 96;
constexpr int StripBytes = Hidden * 96;
static_assert(WeightBase + Depth * PacketBytes == 512 * 1024);
static_assert(MaxRows * (Hidden / 2 + Groups) <= WeightBase - 2 * 192 * Groups);

using X = Tile<TileType::Mat, F4, MaxRows, Hidden, BLayout::ColMajor, DYNAMIC, Hidden, SLayout::RowMajor, 512>;
using SX = Tile<TileType::Mat, E8, MaxRows, Groups, BLayout::RowMajor, DYNAMIC, Groups, SLayout::RowMajor, 32>;

// X has a constant physical M pitch of 48. Only the selected rows are
// loaded, at offset zero in each K64 plane. The scale view uses M16 blocks.
__aicore__ inline void dictionary(Args args, int first, int m) {
    using GM = GlobalTensor<F4, Shape<1, 1, 1, DYNAMIC, Hidden>,
                            pto::Stride<MaxRows * Hidden, MaxRows * Hidden, MaxRows * Hidden, Hidden, 1>, Layout::ND>;
    using ScaleGM = GlobalTensor<E8, Shape<1, 1, DYNAMIC, Hidden / 64, 2>,
                                 pto::Stride<MaxRows * Groups, MaxRows * Groups, Groups, 2, 1>, Layout::MX_A_ND>;
    X x(m);
    TASSIGN(x, 0);
    SX sx(m);
    TASSIGN(sx, MaxRows * Hidden / 2);
    GM values(data<F4>(args, X4) + first * (Hidden / 2), GM::Shape(m));
    ScaleGM scales(data<E8>(args, XScale) + first * Groups, ScaleGM::Shape(m));
    TLOAD(x, values);
    TLOAD(sx, scales);
    set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k6));
}

template <int Width, int Step>
struct Panel {
    static constexpr int Span = 2 * Step;
    static constexpr int Packets = (Hidden + Span - 1) / Span;
    static constexpr int Steps = (Hidden + Step - 1) / Step;
    static_assert(Step % 64 == 0 && Span * Width <= PacketBytes);
    static_assert(Step * MaxRows / 2 <= 32768 && 2 * Width * Step / 32 <= 2048);
    static_assert(MaxRows * Width * sizeof(float) <= grouped_w13::UpRaw);
    using Acc = TileAccCompact<float, MaxRows, 2 * Width, DYNAMIC>;
    static constexpr int ScaleBase = WeightBase - 2 * Width * Groups;
    static_assert(ScaleBase % 512 == 0);
    __gm__ uint8_t* strip;
    __gm__ uint8_t* weight;

    __aicore__ inline Panel(Args args, int expert, int column)
        : strip(data<uint8_t>(args, S13) + expert * 102400 + column / 96 * StripScales),
          weight(data<uint8_t>(args, W13) + expert * 1638400 + column / 96 * StripBytes + column % 96 * 32) {}

    // Each job takes either one full N96 strip or a single subrange.
    static_assert(Width == 32 || Width == 64 || Width == 96);
    __aicore__ inline void fetch(int p) const {
        const int slot = p % Depth, k = p * Span;
        const int len = Hidden - k < Span ? Hidden - k : Span;
        constexpr auto hint = static_cast<uint8_t>(TLoadL2Hint::NotAllocDrop);
        auto* dst = reinterpret_cast<__cbuf__ uint8_t*>(static_cast<uintptr_t>(WeightBase + slot * PacketBytes));
        auto* src = weight + k * 96;
        if constexpr (Width == 96) {
            pto_copy_gm_to_cbuf_align_v2<uint8_t>(dst, src, 0, 1, len * 96, 0, 0, false, hint, 0, 0);
        } else {
            pto_copy_gm_to_cbuf_align_v2<uint8_t>(dst, src, 0, len / 32, Width * 32, 0, 0, false,
                                                   hint, 96 * 32, Width * 32);
        }
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
    }

    __aicore__ inline void prime(int column) const {
        constexpr auto hint = static_cast<uint8_t>(TLoadL2Hint::NotAllocDrop);
        auto* dst = reinterpret_cast<__cbuf__ uint8_t*>(static_cast<uintptr_t>(ScaleBase));
        if constexpr (Width == 96) {
            // Keep scale loads separate. Sparse timing banks need no inline metadata.
            pto_copy_gm_to_cbuf_align_v2<uint8_t>(dst, strip, 0, 1, StripScales, 0, 0, false, hint, 0, 0);
            fetch(0);
        } else {
            pto_copy_gm_to_cbuf_align_v2<uint8_t>(dst, strip + (column % 96) * Groups, 0, 2,
                                                   Width * Groups, 0, 0, false, hint, 96 * Groups, Width * Groups);
            fetch(0);
        }
    }

    template <int K>
    __aicore__ inline void consume(int i, Acc& acc) const {
        using B =
            Tile<TileType::Mat, F4, Span, 2 * Width, BLayout::RowMajor, Span, 2 * Width, SLayout::ColMajor, 512>;
        using SB =
            Tile<TileType::Mat, E8, Groups, 2 * Width, BLayout::ColMajor, Groups, 2 * Width, SLayout::ColMajor, 32>;
        const int p = i / 2, bank = i & 1, slot = p % Depth, k = i * Step;
        const auto credit = static_cast<event_t>(slot);
        const auto reuse = static_cast<event_t>(2 + bank);
        const int m = acc.GetValidRow();
        X x(m);
        TASSIGN(x, 0);
        SX sx(m);
        TASSIGN(sx, MaxRows * Hidden / 2);
        B w;
        TASSIGN(w, WeightBase + slot * PacketBytes);
        SB sw;
        TASSIGN(sw, ScaleBase);
        TileLeftCompact<F4, MaxRows, K, DYNAMIC> a(m);
        TASSIGN(a, bank * 32768);
        TileLeftScaleCompact<E8, MaxRows, K / 32, DYNAMIC> sa(m);
        TASSIGN(sa, GetScaleAddr(a.data()));
        TileRight<F4, K, 2 * Width> b;
        TASSIGN(b, bank * 32768);
        TileRightScale<E8, K / 32, 2 * Width> sb;
        TASSIGN(sb, GetScaleAddr(b.data()));
        if (i >= 2) wait_flag(PIPE_M, PIPE_MTE1, reuse);
        TEXTRACT(a, x, 0, k);
        TEXTRACT(sa, sx, 0, k / 32);
        if (!bank) wait_flag(PIPE_MTE2, PIPE_MTE1, credit);
        TEXTRACT(b, w, bank * Step, 0);
        TEXTRACT(sb, sw, k / 32, 0);
        set_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(LocalContract::Events::k0));
        if (bank && p + Depth < Packets) {
            set_flag(PIPE_MTE1, PIPE_MTE2, credit);
            wait_flag(PIPE_MTE1, PIPE_MTE2, credit);
            fetch(p + Depth);
        }
        wait_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(LocalContract::Events::k0));
        if (i)
            TMATMUL_MX(acc, acc, a, sa, b, sb);
        else
            TMATMUL_MX(acc, a, sa, b, sb);
        if (i + 2 < Steps) set_flag(PIPE_M, PIPE_MTE1, reuse);
    }

    __aicore__ __attribute__((noinline, minsize)) void run(Args args, int column, bool reused, unsigned mask) const {
        const auto window = front_window(mask);
        const int m = window & 255;
        prime(column);
        dictionary(args, window >> 8, m);
#pragma clang loop unroll(disable)
        for (int p = 1; p < Depth && p < Packets; ++p)
            fetch(p);
        Acc acc(m);
        TASSIGN(acc, 0);
        wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k6));
#pragma clang loop unroll(disable)
        for (int i = 0; i < Hidden / Step; ++i)
            consume<Step>(i, acc);
        if constexpr (Hidden % Step) consume<Hidden % Step>(Hidden / Step, acc);
        set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(LocalContract::Events::k7));
        wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(LocalContract::Events::k7));
        set_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(LocalContract::Events::k2));
        wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(LocalContract::Events::k2));
        if (reused) wait_intra_block(PIPE_FIX, grouped_w13::Free);
        using Raw =
            Tile<TileType::Vec, float, MaxRows, Width, BLayout::RowMajor, DYNAMIC, Width, SLayout::NoneBox, 512>;
        Raw dst(m);
        TASSIGN(dst, grouped_w13::GateRaw);
        TEXTRACT<Raw, Acc, AccToVecMode::SingleModeVec0>(dst, acc, 0, 0);
        TASSIGN(dst, grouped_w13::UpRaw);
        TEXTRACT<Raw, Acc, AccToVecMode::SingleModeVec0>(dst, acc, 0, Width);
        set_intra_block(PIPE_FIX, grouped_w13::Ready);
        set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(LocalContract::Events::k2));
        wait_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(LocalContract::Events::k2));
    }
};
} // namespace draft_ffn::direct::joint
#endif
