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

namespace qa_prefill {

// Resident A tile and the four-stage weight ring used by the multi-tile Q-B projection.
struct QbTilePipeline {
    static constexpr int Rows = 128, Width = 256, Depth = 1280, Pitch = 32768;
    static constexpr int Step = 128, Panel = 2 * Step, Panels = Depth / Panel, Groups = Depth / 32;
    static constexpr int Stages = 4, Stripes = 4;
    static constexpr int AScale = Rows * Depth;
    static constexpr int BScale = AScale + Rows * Groups;
    static constexpr int BBase = BScale + 2 * Groups * Width;
    static_assert(BBase + Stages * Panel * Width <= 512 * 1024);
    static_assert(4 * Rows * Step <= 64 * 1024 && 2 * Step * Width <= 64 * 1024);
    static_assert(2 * Rows * Width * sizeof(float) <= 256 * 1024);
    using A = Nz<Rows, Depth>;
    using SA = Scale<Rows, Groups, TileType::Mat, true>;
    using SB = Scale<Groups, Width, TileType::Mat, false>;
    using C = Tile<TileType::Acc, float, Rows, Width, BLayout::ColMajor, Rows, Width, SLayout::RowMajor, 1024>;

    static AICORE inline void load_a(__gm__ Fp* x, __gm__ Sf* xs) {
        A a;
        SA sa;
        TASSIGN(a, 0);
        TASSIGN(sa, AScale);
        using ShapeA = Shape<1, 1, 1, Rows, Depth>;
        using Strides = pto::Stride<Rows * Depth, Rows * Depth, Rows * Depth, Depth, 1>;
        GlobalTensor<Fp, ShapeA, Strides, Layout::ND> src(x);
        using Frag = TileShape2D<Sf, Rows, Groups, Layout::MX_A_ZZ>;
        using Base = BaseShape2D<Sf, Rows, Groups, Layout::MX_A_ZZ>;
        GlobalTensor<Sf, Frag, Base, Layout::MX_A_ZZ> scales(xs);
        TLOAD(a, src);
        TLOAD(sa, scales);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        // Keep the first K256 in the outer two L0A slots across all 32 output tiles.
        for (int half = 0; half < 2; ++half) {
            Nz<Rows, Step, TileType::Left> left;
            Scale<Rows, Step / 32, TileType::ScaleLeft, true> ls;
            TASSIGN(left, half * 3 * Rows * Step);
            TASSIGN(ls, GetScaleAddr(left.data()));
            TEXTRACT(left, a, 0, half * Step);
            TEXTRACT(ls, sa, 0, half * (Step / 32));
        }
    }

    template<int Seq>
    static AICORE inline void load_b(__gm__ Fp* w, __gm__ Sf* ws) {
        constexpr int slot = Seq % Stages, stripe = Seq / Panels, panel = Seq % Panels;
        constexpr int col = stripe * Width;
        wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(slot));
        if constexpr (panel == 0) {
            SB sb;
            TASSIGN(sb, BScale + (stripe % 2) * Groups * Width);
            using Frag = TileShape2D<Sf, Groups, Width, Layout::MX_B_NN>;
            using Base = BaseShape2D<Sf, Groups, Width, Layout::MX_B_NN>;
            GlobalTensor<Sf, Frag, Base, Layout::MX_B_NN> scales(ws + col * Groups);
            TLOAD(sb, scales);
        }
        Nz<Panel, Width> b;
        TASSIGN(b, BBase + slot * Panel * Width);
        using ShapeB = Shape<1, Width / 32, Panel / 16, 16, 32>;
        using Strides = pto::Stride<Pitch * Depth, Depth * 32, 512, 32, 1>;
        GlobalTensor<Fp, ShapeB, Strides, Layout::NZ> src(w + col * Depth + panel * Panel * 32);
        TLOAD(b, src);
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
    }

    template<int Seq, int Half>
    static AICORE inline void multiply(C& acc) {
        constexpr int slot = Seq % Stages, stripe = Seq / Panels, panel = Seq % Panels;
        constexpr int k = panel * Panel + Half * Step;
        constexpr int left_slot = panel == 0 ? 3 * Half : 1 + Half;
        Nz<Rows, Step, TileType::Left> left;
        Tile<TileType::Right, Fp, Step, Width, BLayout::RowMajor, Step, Width, SLayout::ColMajor, 512> right;
        Scale<Rows, Step / 32, TileType::ScaleLeft, true> ls;
        Scale<Step / 32, Width, TileType::ScaleRight, false> rs;
        TASSIGN(left, left_slot * Rows * Step);
        TASSIGN(right, Half * Step * Width);
        TASSIGN(ls, GetScaleAddr(left.data()));
        TASSIGN(rs, GetScaleAddr(right.data()));
        wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(Half));
        if constexpr (panel != 0) {
            A a;
            SA sa;
            TASSIGN(a, 0);
            TASSIGN(sa, AScale);
            TEXTRACT(left, a, 0, k);
            TEXTRACT(ls, sa, 0, k / 32);
        }
        Nz<Panel, Width> b;
        SB sb;
        TASSIGN(b, BBase + slot * Panel * Width);
        TASSIGN(sb, BScale + (stripe % 2) * Groups * Width);
        if constexpr (Half == 0)
            wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
        TEXTRACT(right, b, Half * Step, 0);
        TEXTRACT(rs, sb, k / 32, 0);
        if constexpr (Half == 1)
            set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(slot));
        set_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(Half));
        wait_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(Half));
        if constexpr (k == 0) {
            wait_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(stripe % 2));
            TMATMUL_MX(acc, left, ls, right, rs);
        } else {
            TMATMUL_MX(acc, acc, left, ls, right, rs);
        }
        set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(Half));
    }

    template<int Seq>
    static AICORE inline void consume(C& acc, __gm__ Fp* w, __gm__ Sf* ws) {
        multiply<Seq, 0>(acc);
        multiply<Seq, 1>(acc);
        // A ring slot can already hold a panel from the following output stripe.
        if constexpr (Seq + Stages < Stripes * Panels)
            load_b<Seq + Stages>(w, ws);
    }
};
}  // namespace qa_prefill
