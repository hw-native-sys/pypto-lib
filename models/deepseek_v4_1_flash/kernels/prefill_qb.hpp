/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <pto/pto-inst.hpp>
#include "intrinsic.h"
#include "tensor.h"

namespace qa_prefill {
using namespace pto;
using Fp = float8_e4m3_t;
using Sf = float8_e8m0_t;
constexpr int QA = 1280;

template<int R, int C, TileType Location = TileType::Mat>
using Nz = Tile<Location, Fp, R, C, BLayout::ColMajor, R, C, SLayout::RowMajor, 512>;
template<int R, int C, TileType Location, bool Left>
using Scale = Tile<Location, Sf, R, C, Left ? BLayout::RowMajor : BLayout::ColMajor,
                   R, C, Left ? SLayout::RowMajor : SLayout::ColMajor, 32>;

template<typename T>
AICORE inline __gm__ T* tensor_data(__gm__ int64_t* args, int index) {
    auto* desc = reinterpret_cast<__gm__ Tensor*>(args[index]);
    return reinterpret_cast<__gm__ T*>(desc->buffer.addr) + desc->start_offset;
}

struct Weight {
    __gm__ Fp* values;
    __gm__ Sf* scales;
};

// Both Q-B schedules use the same input packing. Their L1 addresses,
// prefetch order and synchronization stay with the caller.
template<int Rows>
AICORE inline void load_qb_a(__gm__ Fp* x, __gm__ Sf* xs, int scale_addr, Nz<Rows, QA>& a,
                             Scale<Rows, QA / 32, TileType::Mat, true>& sa) {
    constexpr int Groups = QA / 32;
    TASSIGN(a, 0);
    TASSIGN(sa, scale_addr);
    using ShapeA = Shape<1, 1, 1, Rows, QA>;
    using Strides = pto::Stride<Rows * QA, Rows * QA, Rows * QA, QA, 1>;
    GlobalTensor<Fp, ShapeA, Strides, Layout::ND> src(x);
    using Frag = TileShape2D<Sf, Rows, Groups, Layout::MX_A_ZZ>;
    using Base = BaseShape2D<Sf, Rows, Groups, Layout::MX_A_ZZ>;
    GlobalTensor<Sf, Frag, Base, Layout::MX_A_ZZ> scales(xs);
    TLOAD(a, src);
    TLOAD(sa, scales);
}

template<int Width>
AICORE inline void load_qb_b_scales(__gm__ Sf* ws, int addr) {
    constexpr int Groups = QA / 32;
    Scale<Groups, Width, TileType::Mat, false> sb;
    TASSIGN(sb, addr);
    using Frag = TileShape2D<Sf, Groups, Width, Layout::MX_B_NN>;
    using Base = BaseShape2D<Sf, Groups, Width, Layout::MX_B_NN>;
    GlobalTensor<Sf, Frag, Base, Layout::MX_B_NN> scales(ws);
    TLOAD(sb, scales);
}

// M144 keeps A resident, rotates four L1 B panels and alternates two L0C banks.
// The first stripe sets the slot pitch. Odd stripes must fit the smaller second bank.
template<int... Widths>
struct QbM144 {
    static constexpr int width(int wave) {
        constexpr int widths[] = {Widths...};
        return widths[wave];
    }

    static constexpr int Rows = 144, MaxWidth = width(0), Depth = QA;
    static constexpr int Panel = 256, KStep = 128, Groups = Depth / 32;
    static constexpr int Stages = 4, Panels = 5, Waves = sizeof...(Widths), Buffers = 2;
    static constexpr int offset(int wave) {
        int col = 0;
        for (int i = 0; i < wave; ++i)
            col += width(i);
        return col;
    }
    static constexpr int BBase = Rows * Depth;
    static constexpr int AS = BBase + Stages * Panel * MaxWidth;
    static constexpr int BS = AS + Rows * Groups;
    static_assert(Depth == Panels * Panel && Panel == 2 * KStep);
    static_assert(BS + 2 * MaxWidth * Groups <= 512 * 1024);
    static_assert(2 * KStep * MaxWidth <= 64 * 1024 && 2 * KStep * Rows <= 64 * 1024);
    using A = Nz<Rows, Depth>;
    using SA = Scale<Rows, Groups, TileType::Mat, true>;
    template<int Width>
    using C = Tile<TileType::Acc, float, Rows, Width, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024>;

    template<int Width>
    static AICORE inline void load_b(Weight w, int col, int p, int wave) {
        Nz<Panel, Width> b;
        TASSIGN(b, BBase + ((wave * Panels + p) % Stages) * Panel * MaxWidth);
        using ShapeB = Shape<1, Width / 32, Panel / 16, 16, 32>;
        using Strides = pto::Stride<Depth * Width, Depth * 32, 512, 32, 1>;
        GlobalTensor<Fp, ShapeB, Strides, Layout::NZ> src(w.values + col * Depth + p * Panel * 32);
        TLOAD<TLoadL2Hint::NotAllocKeep>(b, src);
        if (p == 0)
            load_qb_b_scales<Width>(w.scales + col * Groups, BS + (wave & 1) * MaxWidth * Groups);
    }

    template<int Half, int Width>
    static AICORE inline void mad(C<Width>& c, int p, int wave) {
        const int k = p * Panel + Half * KStep;
        A a;
        Nz<Panel, Width> b;
        SA sa;
        Scale<Groups, Width, TileType::Mat, false> sb;
        TASSIGN(a, 0);
        TASSIGN(b, BBase + ((wave * Panels + p) % Stages) * Panel * MaxWidth);
        TASSIGN(sa, AS);
        TASSIGN(sb, BS + (wave & 1) * MaxWidth * Groups);
        Nz<Rows, KStep, TileType::Left> left;
        Tile<TileType::Right, Fp, KStep, Width, BLayout::RowMajor, KStep, Width, SLayout::ColMajor, 512> right;
        TASSIGN(left, Half * Rows * KStep);
        TASSIGN(right, Half * MaxWidth * KStep);
        Scale<Rows, 4, TileType::ScaleLeft, true> ls;
        Scale<4, Width, TileType::ScaleRight, false> rs;
        TASSIGN(ls, GetScaleAddr(left.data()));
        TASSIGN(rs, GetScaleAddr(right.data()));
        wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(Half));
        TEXTRACT(left, a, 0, k);
        TEXTRACT(right, b, Half * KStep, 0);
        TEXTRACT(ls, sa, 0, k / 32);
        TEXTRACT(rs, sb, k / 32, 0);
        // Both halves have moved to L0. Return the panel only if a later load reuses its slot.
        if constexpr (Half == 1) {
            const int seq = wave * Panels + p;
            if (seq + Stages < Waves * Panels)
                set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(seq % Stages));
        }
        set_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(Half));
        wait_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(Half));
        if (k == 0) {
            // Only a write to this accumulator depends on its previous FIX.
            if (wave >= Buffers) wait_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(wave % Buffers));
            TMATMUL_MX(c, left, ls, right, rs);
        } else {
            TMATMUL_MX(c, c, left, ls, right, rs);
        }
        set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(Half));
    }

    static AICORE inline void begin() {
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    }

    static AICORE inline void end() {
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    }

    template<int Wave, int OutputPitch>
    static AICORE inline void stripe(Weight w, __gm__ bfloat16_t* q, int col, int live,
                                     Weight next_w, int next_col) {
        constexpr int Width = width(Wave);
        constexpr int NextWidth = width(Wave + 1 < Waves ? Wave + 1 : Wave);
        static_assert(Width > 0 && Width <= MaxWidth && Width % 32 == 0);
        static_assert(Rows * ((Wave % Buffers) * MaxWidth + Width) * sizeof(float) <= 256 * 1024);
        C<Width> acc(Rows, Width);
        TASSIGN(acc, (Wave % Buffers) * Rows * MaxWidth * sizeof(float));
        for (int p = 0; p < Panels; ++p) {
            const int seq = Wave * Panels + p;
            const int next = seq + Stages - 1;
            if (seq > 0 && next < Waves * Panels) {
                const auto slot = static_cast<event_t>(next % Stages);
                wait_flag(PIPE_MTE1, PIPE_MTE2, slot);
                if (p + Stages - 1 < Panels)
                    load_b<Width>(w, col, next % Panels, Wave);
                else
                    load_b<NextWidth>(next_w, next_col, next % Panels, Wave + 1);
                set_flag(PIPE_MTE2, PIPE_MTE1, slot);
            }
            wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(seq % Stages));
            mad<0, Width>(acc, p, Wave);
            mad<1, Width>(acc, p, Wave);
        }
        set_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(Wave % Buffers));
        wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(Wave % Buffers));
        acc.SetValidShape(live, Width);
        using ShapeY = Shape<1, 1, 1, -1, Width>;
        using Strides = pto::Stride<Rows * OutputPitch, Rows * OutputPitch, Rows * OutputPitch, OutputPitch, 1>;
        GlobalTensor<bfloat16_t, ShapeY, Strides, Layout::ND> out(q + col, ShapeY(live), Strides{});
        TSTORE(out, acc);
        if constexpr (Wave + Buffers < Waves) set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(Wave % Buffers));
    }
};
}  // namespace qa_prefill
