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
// All 32 AICs keep one padded row tile in L1. Each AIC owns 1024 output columns.
// Alternating 256- and 128-column stripes fit two L0C buffers (144 KiB + 72 KiB).
struct QbColumnSplit {
    static constexpr int Rows = 144, MaxWidth = 256, Depth = 1280;
    static constexpr int Panel = 256, KStep = 128, Pitch = 32768, Groups = 40;
    static constexpr int Stages = 4, Panels = 5, Waves = 5, Buffers = 2;
    static constexpr int Columns = 1024;
    static constexpr int BBase = Rows * Depth;
    static constexpr int AS = BBase + Stages * Panel * MaxWidth;
    static constexpr int BS = AS + Rows * Groups;
    static_assert(Depth == Panels * Panel && Panel == 2 * KStep);
    static_assert(Columns == 3 * MaxWidth + 2 * 128 && Columns * 32 == Pitch);
    static_assert(BS + 2 * MaxWidth * Groups <= 512 * 1024);
    static_assert(Rows * (MaxWidth + (Buffers - 1) * 128) * 4 <= 256 * 1024);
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
        if (p == 0) {
            Scale<Groups, Width, TileType::Mat, false> sb;
            TASSIGN(sb, BS + (wave & 1) * MaxWidth * Groups);
            using Frag = TileShape2D<Sf, Groups, Width, Layout::MX_B_NN>;
            using Base = BaseShape2D<Sf, Groups, Width, Layout::MX_B_NN>;
            GlobalTensor<Sf, Frag, Base, Layout::MX_B_NN> packed(w.scales + col * Groups);
            TLOAD(sb, packed);
        }
    }

    static AICORE inline void load_a(__gm__ Fp* x, __gm__ Sf* xs) {
        A a;
        SA sa;
        TASSIGN(a, 0);
        TASSIGN(sa, AS);
        using ShapeA = Shape<1, 1, 1, Rows, Depth>;
        using Strides = pto::Stride<Rows * Depth, Rows * Depth, Rows * Depth, Depth, 1>;
        GlobalTensor<Fp, ShapeA, Strides, Layout::ND> src(x);
        TLOAD(a, src);
        using Frag = TileShape2D<Sf, Rows, Groups, Layout::MX_A_ZZ>;
        using Base = BaseShape2D<Sf, Rows, Groups, Layout::MX_A_ZZ>;
        GlobalTensor<Sf, Frag, Base, Layout::MX_A_ZZ> packed(xs);
        TLOAD(sa, packed);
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

    template<int Wave, int Width, int NextWidth>
    static AICORE inline void stripe(Weight w, __gm__ bfloat16_t* q, int col, int live) {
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
                    load_b<NextWidth>(w, col + Width, next % Panels, Wave + 1);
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
        using Strides = pto::Stride<Rows * Pitch, Rows * Pitch, Rows * Pitch, Pitch, 1>;
        GlobalTensor<bfloat16_t, ShapeY, Strides, Layout::ND> out(q + col, ShapeY(live), Strides{});
        TSTORE(out, acc);
        if constexpr (Wave + Buffers < Waves) set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(Wave % Buffers));
    }

    static AICORE inline void run(__gm__ Fp* x, __gm__ Sf* xs, Weight w, __gm__ bfloat16_t* q, int core, int live) {
        const auto ctrl = get_ctrl();
        set_ctrl(sbitset0(ctrl, pto::MAD_MODE_BIT));
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        const int col = core * Columns;
        // Fill the four L1 weight slots while the AIVs normalize Q. Keep the
        // prefetch running across column stripes without draining the ring.
        for (int i = 0; i < Stages; ++i) {
            load_b<256>(w, col, i, 0);
        }
        asc_sync_intra_wait(PIPE_FIX, prefill_reuse::kQueryReady);
        asc_sync_inter_arrive(PIPE_FIX, prefill_reuse::kFirstQueryBarrier);
        asc_sync_inter_wait(PIPE_MTE2, prefill_reuse::kFirstQueryBarrier);
        load_a(x, xs);
        for (int i = 0; i < Stages; ++i)
            set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(i));
        stripe<0, 256, 128>(w, q, col, live);
        stripe<1, 128, 256>(w, q, col + 256, live);
        stripe<2, 256, 128>(w, q, col + 384, live);
        stripe<3, 128, 256>(w, q, col + 640, live);
        stripe<4, 256, 256>(w, q, col + 768, live);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        asc_sync_pipe(PIPE_ALL);
        set_ctrl(ctrl);
    }
};
}  // namespace qa_prefill
