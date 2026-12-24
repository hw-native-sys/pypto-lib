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

// CP1/TP1 Reuse projects Q-A and window KV from MegaMHC output, then Q-B from quantized Q-A.
// This stage updates the window cache and supplies query and kv_work to MLA.
namespace prefill_reuse {
constexpr unsigned kQueryReady = 14, kDownReady = 15, kFirstQueryBarrier = 1;
constexpr unsigned kTailReady = 9, kFirstQueryReady = 13, kTailQueryBarrier = 2;

__aicore__ inline unsigned active_rows(__gm__ int64_t* a) {
    // kv_work contains the history followed by exactly the live rows. The
    // standalone HC input can include additional padding that must survive HC.
    return mhc_tensor(a, 31)->shapes[0] - mhc_tensor(a, 20)->shapes[0];
}
}  // namespace prefill_reuse

#if defined(__DAV_CUBE__)
#include "prefill_qa_kv_proj.cpp"

namespace qa_prefill {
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

// Resident A tile and the four-stage weight ring used by the multi-tile Q-B projection.
struct QbTilePipeline {
    static constexpr int Rows = 128, Width = 256, Depth = QA, Pitch = 32768;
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
        load_qb_a<Rows>(x, xs, AScale, a, sa);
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
        if constexpr (panel == 0)
            load_qb_b_scales<Width>(ws + col * Groups, BScale + (stripe % 2) * Groups * Width);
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

// All 32 AICs keep one padded row tile in L1. Each AIC owns 1024 output columns.
// Stripes of 224 and 192 columns keep both L0C buffers busy (126 KiB + 108 KiB).
struct QbColumnSplit {
    static constexpr int Rows = 144, MaxWidth = 224, Depth = QA;
    static constexpr int Panel = 256, KStep = 128, Pitch = 32768, Groups = Depth / 32;
    static constexpr int Stages = 4, Panels = 5, Waves = 5, Buffers = 2;
    static constexpr int Columns = 1024;
    static constexpr int BBase = Rows * Depth;
    static constexpr int AS = BBase + Stages * Panel * MaxWidth;
    static constexpr int BS = AS + Rows * Groups;
    static_assert(Depth == Panels * Panel && Panel == 2 * KStep);
    static_assert(Columns == 2 * MaxWidth + 3 * 192 && Columns * 32 == Pitch);
    static_assert(BS + 2 * MaxWidth * Groups <= 512 * 1024);
    static_assert(Rows * (MaxWidth + (Buffers - 1) * 192) * sizeof(float) <= 256 * 1024);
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
            load_b<224>(w, col, i, 0);
        }
        asc_sync_intra_wait(PIPE_FIX, prefill_reuse::kQueryReady);
        asc_sync_inter_arrive(PIPE_FIX, prefill_reuse::kFirstQueryBarrier);
        asc_sync_inter_wait(PIPE_MTE2, prefill_reuse::kFirstQueryBarrier);
        A a;
        SA sa;
        load_qb_a<Rows>(x, xs, AS, a, sa);
        for (int i = 0; i < Stages; ++i)
            set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(i));
        stripe<0, 224, 192>(w, q, col, live);
        stripe<1, 192, 224>(w, q, col + 224, live);
        stripe<2, 224, 192>(w, q, col + 416, live);
        stripe<3, 192, 192>(w, q, col + 640, live);
        stripe<4, 192, 224>(w, q, col + 832, live);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        asc_sync_pipe(PIPE_ALL);
        set_ctrl(ctrl);
    }
};
}  // namespace qa_prefill

#else
#define QKV_TRANSFORM_ONLY
#include "qkv.cpp"
#undef QKV_TRANSFORM_ONLY
#endif

namespace prefill_reuse {
#if defined(__DAV_CUBE__)
using namespace qa_prefill;

// One work item covers 128 rows by four 256-column stripes. Keep the QbTilePipeline
// L1 weight ring, resident K256 in L0A and alternating L0C banks across stripes.
struct QbProjection {
    using Q = qa_prefill::QbTilePipeline;
    static constexpr int Cols = Q::Stripes * Q::Width;
    static constexpr unsigned ColTiles = Q::Pitch / Cols;
    static_assert(Cols * ColTiles == Q::Pitch && Q::Rows % 16 == 0);

    template<int Stripe>
    static AICORE inline void project(__gm__ bfloat16_t* out, __gm__ Fp* w, __gm__ Sf* ws, int live) {
        constexpr int bank = Stripe % 2;
        constexpr int address = bank * Q::Rows * Q::Width * sizeof(float);
        Q::C acc;
        TASSIGN(acc, address);
        Q::consume<Stripe * Q::Panels + 0>(acc, w, ws);
        Q::consume<Stripe * Q::Panels + 1>(acc, w, ws);
        Q::consume<Stripe * Q::Panels + 2>(acc, w, ws);
        Q::consume<Stripe * Q::Panels + 3>(acc, w, ws);
        Q::consume<Stripe * Q::Panels + 4>(acc, w, ws);
        set_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(bank));
        wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(bank));
        // The full tile is resident in L0C. Give FIX a view of the live rows
        // in the same bank so no padded row is written to the attention input.
        using Active = Tile<TileType::Acc, float, Q::Rows, Q::Width, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024>;
        Active active(live, Q::Width);
        TASSIGN(active, address);
        using ShapeY = Shape<1, 1, 1, -1, Q::Width>;
        using Strides = pto::Stride<Q::Rows * Q::Pitch, Q::Rows * Q::Pitch, Q::Rows * Q::Pitch, Q::Pitch, 1>;
        GlobalTensor<bfloat16_t, ShapeY, Strides, Layout::ND> y(out + Stripe * Q::Width, ShapeY(live), Strides{});
        TSTORE(y, active);
        set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(bank));
    }

    template<unsigned Ready, unsigned Barrier>
    static AICORE inline void run(__gm__ Fp* x, __gm__ Sf* xs, Weight wq, __gm__ bfloat16_t* q,
                                  unsigned core, unsigned rows, unsigned workers) {
        const auto ctrl = get_ctrl();
        set_ctrl(sbitset0(ctrl, pto::MAD_MODE_BIT));
        // At least one column tile per worker, including a one-row tail.
        // Contiguous ranges keep A resident until the next M boundary.
        const unsigned tasks = (rows + Q::Rows - 1) / Q::Rows * ColTiles;
        const unsigned begin = core * tasks / workers;
        const unsigned end = (core + 1) * tasks / workers;
        for (int i = 0; i < Q::Stages; ++i)
            set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(i));
        for (int i = 0; i < 2; ++i) {
            set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(i));
            set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(i));
        }
        for (unsigned task = begin; task < end; ++task) {
            const unsigned row = task / ColTiles * Q::Rows;
            const unsigned col = task % ColTiles * Cols;
            const int live = rows - row < Q::Rows ? rows - row : Q::Rows;
            auto* w = wq.values + col * Q::Depth;
            auto* ws = wq.scales + col * Q::Groups;
            auto* out = q + row * Q::Pitch + col;
            Q::load_b<0>(w, ws);
            Q::load_b<1>(w, ws);
            Q::load_b<2>(w, ws);
            Q::load_b<3>(w, ws);
            if (task == begin) {
                asc_sync_intra_wait(PIPE_FIX, Ready);
                asc_sync_inter_arrive(PIPE_FIX, Barrier);
                asc_sync_inter_wait(PIPE_MTE2, Barrier);
            } else if (col == 0) {
                // Drain prior users of L1 A and the two resident L0A slots.
                asc_sync_pipe(PIPE_ALL);
            }
            // Q and its MX_A_ZZ scales both have storage rounded to 256 rows.
            if (task == begin || col == 0)
                Q::load_a(x + row * Q::Depth, xs + row * Q::Groups);
            project<0>(out, w, ws, live);
            project<1>(out, w, ws, live);
            project<2>(out, w, ws, live);
            project<3>(out, w, ws, live);
        }
        for (int i = 0; i < Q::Stages; ++i)
            wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(i));
        for (int i = 0; i < 2; ++i) {
            wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(i));
            wait_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(i));
        }
        asc_sync_pipe(PIPE_ALL);
        set_ctrl(ctrl);
    }
};

template<unsigned Barrier, unsigned Ready>
__aicore__ inline void publish_down() {
    asc_sync_inter_arrive(PIPE_FIX, Barrier);
    asc_sync_inter_wait(PIPE_FIX, Barrier);
    asc_sync_intra_arrive(PIPE_FIX, Ready);
    asc_sync_intra_arrive(PIPE_FIX, Ready + 16);
}

__aicore__ inline void cube(__gm__ int64_t* a, unsigned core, unsigned prefix) {
    const Weight qa{mhc_data<Fp>(a, 9), mhc_data<Sf>(a, 10)};
    const Weight kv{mhc_data<Fp>(a, 11), mhc_data<Sf>(a, 12)};
    const Weight wq{mhc_data<Fp>(a, 14), mhc_data<Sf>(a, 15)};
    auto* x = mhc_data<Fp>(a, 27);
    auto* down = reinterpret_cast<__gm__ bfloat16_t*>(mhc_workspace(a));
    auto* scale = mhc_data<Sf>(a, kHcScales);
    const auto pitch = mhc_tensor(a, kHcScales)->shapes[1];
    auto* q = mhc_data<bfloat16_t>(a, 30);
    const unsigned rows = active_rows(a);
    const unsigned workers = get_block_num(a);
    if (prefix) {
        // Retire the early credit even if padding leaves only a short live prefix.
        asc_sync_intra_wait(PIPE_MTE2, kPrefixReady);
        asc_sync_intra_wait(PIPE_MTE2, kPrefixReady + 16);
    }
    if (prefix && rows >= 2 * prefix) {
        using Down = Projection<256, 224, 128>;
        asc_sync_inter_arrive(PIPE_MTE2, 4);
        asc_sync_inter_wait(PIPE_MTE2, 4);
        // HC statistics still occupy the beginning of scratch. Write the
        // prefix at the end, then reuse the beginning after the HC handoff.
        Down::project(x, scale, pitch, qa, kv, down + (pitch - prefix) * 1792, prefix, core, workers);
        publish_down<0, kDownReady>();
        asc_sync_intra_wait(PIPE_MTE2, kProjectionInputReady);
        asc_sync_intra_wait(PIPE_MTE2, kProjectionInputReady + 16);
        Down::project(x + prefix * 5120, scale + prefix * 2, pitch, qa, kv, down, rows - prefix, core, workers);
        publish_down<3, kTailReady>();
        // pitch <= 3 * prefix, so Q and its scales fit inside the consumed
        // part of x without overwriting the tail's HC payload or scales.
        auto* sf = reinterpret_cast<__gm__ Sf*>(x + pitch * 1280);
        QbProjection::run<kFirstQueryReady, kFirstQueryBarrier>(x, sf, wq, q, core, prefix, workers);
        QbProjection::run<kQueryReady, kTailQueryBarrier>(
            x + prefix * 1280, sf + prefix * 40, wq, q + prefix * 32768, core, rows - prefix, workers);
        return;
    }
    // With a single wave of N128 tiles the first two weight panels can be
    // loaded before HC finishes. No worker may reuse them for a second tile.
    using ShortDown = Projection<80, 128, 256, 2>;
    const unsigned tiles = (rows + 79) / 80 * 14;
    const bool preload = tiles <= workers;
    if (preload && core < tiles) {
        const int col = core % 14;
        Weight w = col < 10 ? qa : kv;
        const int offset = (col < 10 ? col : col - 10) * 128;
        w.values += offset * 5120;
        w.scales += offset * 160;
        for (int bank = 0; bank < 2; ++bank)
            ShortDown::load_weight<128, 0>(w, bank, bank * 512);
    }
    // All clusters retire both producer credits, even those without a down tile.
    asc_sync_intra_wait(PIPE_MTE2, kProjectionInputReady);
    asc_sync_intra_wait(PIPE_MTE2, kProjectionInputReady + 16);
    if (rows == 0) return;
    // TLOAD reads the full tile, including the last partial tile. Use small
    // tiles only when they fit both the worker budget and the padded HC pitch.
    const unsigned waves = ((rows + 255) / 256 * 8 + workers - 1) / workers;
    const unsigned m80 = (rows + 79) / 80;
    const unsigned m128 = (rows + 127) / 128;
    const unsigned m144 = (rows + 143) / 144;
    if (preload)
        ShortDown::project(x, scale, pitch, qa, kv, down, rows, core, workers);
    else if (m80 * 8 <= workers && m80 * 80 <= pitch)
        Projection<80, 224, 128>::project(x, scale, pitch, qa, kv, down, rows, core, workers);
    // Four M128 tiles cover a 512-row pitch and use all 32 workers in one wave.
    else if (m128 * 8 <= workers && m128 * 128 <= pitch)
        Projection<128, 224, 128>::project(x, scale, pitch, qa, kv, down, rows, core, workers);
    else if (m144 * 8 <= waves * workers && m144 * 144 <= pitch)
        Projection<144, 224, 128>::project(x, scale, pitch, qa, kv, down, rows, core, workers);
    else
        Projection<256, 224, 128>::project(x, scale, pitch, qa, kv, down, rows, core, workers);
    publish_down<0, kDownReady>();
    if (workers == 32 && rows > QbTilePipeline::Rows && rows <= QbColumnSplit::Rows)
        QbColumnSplit::run(x, scale, wq, q, core, rows);
    else
        QbProjection::run<kQueryReady, kFirstQueryBarrier>(x, scale, wq, q, core, rows, workers);
}
#else
using namespace qkv_device;

__simd_vf__ inline void decode_history(__ubuf__ uint8_t* raw, __ubuf__ bfloat16_t* out) {
    const auto mask = asc_create_mask_b16(PAT_ALL);
    const auto full = asc_create_mask_b8(PAT_ALL);
    vector_uint16_t lanes;
    asc_arange(reinterpret_cast<vector_int16_t&>(lanes), int16_t(0));
    asc_shiftright_scalar(lanes, lanes, uint16_t(5), mask);
    auto* payload = reinterpret_cast<__ubuf__ float8_e4m3_t*>(raw);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        vector_uint16_t index, scales;
        asc_add_scalar(index, lanes, uint16_t(4 * i), mask);
        asc_gather(scales, raw + 512, index, mask);
        asc_shiftleft_scalar(scales, scales, uint16_t(7), mask);
        vector_fp8_e4m3fn_t data;
        asc_loadalign_unpack_postupdate(data, payload, 128);
        vector_float even, odd;
        asc_e4m32float(even, data, full);
        asc_e4m32float_v3(odd, data, full);
        vector_uint32_t both;
        asc_shiftright_scalar(both, reinterpret_cast<vector_uint32_t&>(even), 16, full);
        asc_or(both, both, reinterpret_cast<vector_uint32_t&>(odd), full);
        auto& values = reinterpret_cast<vector_bfloat16_t&>(both);
        asc_mul(values, values, reinterpret_cast<vector_bfloat16_t&>(scales), mask);
        asc_storealign(out + i * 128, values, mask);
    }
}

__simd_vf__ inline void clear_words(__ubuf__ uint16_t* ptr, uint16_t blocks) {
    const auto mask = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t zero;
    asc_duplicate_scalar(zero, uint16_t(0), mask);
    for (uint16_t i = 0; i < blocks; ++i)
        asc_storealign(ptr + 128 * i, zero, mask);
}

__aicore__ inline void snapshot(__gm__ int64_t* a, unsigned lane, unsigned count) {
    auto* ids = mhc_data<int32_t>(a, 20);
    auto* cache = mhc_data<uint8_t>(a, 22);
    const uint64_t limit = mhc_tensor(a, 22)->shapes[0] * 128;
    auto* work = mhc_data<bfloat16_t>(a, 31);
    auto* raw = reinterpret_cast<__ubuf__ uint8_t*>(0);
    auto* tmp = reinterpret_cast<__ubuf__ bfloat16_t*>(2048);
    for (unsigned i = lane; i < count; i += 2 * get_block_num(a)) {
        const uint64_t index = ids[i];
        if (index < limit) {
            asc_copy_gm2ub_align(raw, cache + index * kKVCacheSlotBytes, kKVCacheSlotBytes);
            notify<PIPE_MTE2, PIPE_V>(kTransformFull);
            wait<PIPE_MTE2, PIPE_V>(kTransformFull);
            decode_history(raw, tmp);
        } else {
            clear_words(reinterpret_cast<__ubuf__ uint16_t*>(tmp), 4);
        }
        notify<PIPE_V, PIPE_MTE3>(kTransformDone);
        wait<PIPE_V, PIPE_MTE3>(kTransformDone);
        asc_copy_ub2gm_align(work + i * 512, tmp, 1, 1024, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 0, 0);
        asc_sync_pipe(PIPE_ALL);
    }
    // Every history read must finish before any AIV overwrites a ring slot.
    asc_sync_inter_arrive(PIPE_MTE3, 10);
    asc_sync_inter_wait(PIPE_MTE2, 10);
}

#ifdef REUSE_MAX_ROWS
constexpr unsigned kCapacity = REUSE_MAX_ROWS;
// The metadata area is the last KV allocation. Retain a private slot table and
// a zero-initialized, at most half-full map from physical slot to final row.
__aicore__ inline void prepare_slots(__gm__ int64_t* a, __ubuf__ int64_t* slots) {
    const unsigned count = active_rows(a);
    static_assert(kCapacity % 32 == 0 && (kCapacity & (kCapacity - 1)) == 0);
    static_assert(TransformLayout<false>::kMetadata.addr + kCapacity * 12 <= UBSizeBytes);
    unsigned bits = 7;
    while ((1u << bits) < 2 * count) ++bits;
    const unsigned entries = 1u << bits;
    auto* seen = reinterpret_cast<__ubuf__ uint16_t*>(slots + kCapacity);
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(slots),
                         reinterpret_cast<__gm__ uint8_t*>(mhc_data<int64_t>(a, 19)), count * 8);
    clear_words(seen, entries / 128);
    asc_sync_pipe(PIPE_ALL);
    const uint64_t limit = mhc_tensor(a, 22)->shapes[0] * 128;
    for (unsigned end = count; end > 0; --end) {
        const uint64_t slot = slots[end - 1];
        if (slot >= limit) continue;
        // Mix page bits into the bucket even when requests have the same
        // in-page offsets and a power-of-two stride between their slots.
        const uint32_t hash = static_cast<uint32_t>(slot) * 0x9e3779b9u;
        unsigned key = hash >> (32 - bits);
        while (seen[key] && slots[seen[key] - 1] != slot)
            key = (key + 1) & (entries - 1);
        if (seen[key])
            slots[end - 1] = -1;
        else
            seen[key] = end;
    }
}
#endif

template<bool IsQ>
__aicore__ inline void load_rows(__gm__ int64_t* a, unsigned start, unsigned rows) {
    using L = TransformLayout<IsQ>;
    constexpr unsigned width = IsQ ? 1280 : 512;
    auto* down = reinterpret_cast<__gm__ bfloat16_t*>(mhc_workspace(a));
    copy_gm_to_ub(L::kInput, down + start * 1792 + (IsQ ? 0 : 1280), rows, width * 2, 1792 * 2, width * 2);
}

template<bool IsQ>
__aicore__ inline void transform(__gm__ int64_t* a, unsigned core, unsigned history, unsigned prefix) {
    using L = TransformLayout<IsQ>;
    const unsigned count = active_rows(a);
    const unsigned workers = get_block_num(a);
    const unsigned pitch = mhc_tensor(a, kHcScales)->shapes[1];
    if (count < 2 * prefix) prefix = 0;
    // Keep Q scale transfers inside one 16-row MX_A_ZZ group.
    const unsigned step = count <= workers * 8 ? (IsQ ? 8 : (count + workers - 1) / workers) : 16;
    constexpr unsigned width = IsQ ? 1280 : 512;
#ifdef REUSE_MAX_ROWS
    auto* slots = reinterpret_cast<__ubuf__ int64_t*>(L::kMetadata.addr);
    if constexpr (!IsQ) {
        if (core * step < count) prepare_slots(a, slots);
    }
#endif
    asc_sync_intra_wait(PIPE_MTE2, kDownReady);
    for (unsigned start = core * step; start < count; start += workers * step) {
        // Both parts contain at least two complete transform waves. Every
        // lane retires the second credit, even with a partial final wave.
        if (prefix && start == prefix + core * step)
            asc_sync_intra_wait(PIPE_MTE2, kTailReady);
        const unsigned rows = start + step <= count ? step : count - start;
        asc_copy_gm2ub_align(L::kNormWeight.ptr(), mhc_data<bfloat16_t>(a, IsQ ? 13 : 16), width * 2);
        if constexpr (!IsQ) {
#ifdef REUSE_MAX_ROWS
            // The slot hash is no longer live. Reuse its storage for absolute RoPE positions.
            auto* positions = reinterpret_cast<__ubuf__ int32_t*>(slots + kCapacity);
#else
            // Two 16-row metadata tiles hold the final cache destinations and RoPE positions.
            auto* slots = L::kMetadata.ptr();
            auto* positions = slots + L::kNumRows;
            asc_copy_gm2ub_align(slots, mhc_data<int32_t>(a, 19) + start, rows * sizeof(int32_t));
#endif
            asc_copy_gm2ub_align(positions, mhc_data<int32_t>(a, 21) + start, rows * sizeof(int32_t));
            notify<PIPE_MTE2, PIPE_S>(kMetadataFull);
            wait<PIPE_MTE2, PIPE_S>(kMetadataFull);
            auto* cos = mhc_data<float>(a, 17);
            auto* sin = mhc_data<float>(a, 18);
            for (unsigned i = 0; i < rows; ++i) {
                const unsigned pos = positions[i] < 0 ? 0 : positions[i];
                auto* dst = L::kCosSin.ptr() + i * 64;
                asc_copy_gm2ub_align(dst, cos + pos * 32, 128);
                asc_copy_gm2ub_align(dst + 32, sin + pos * 32, 128);
            }
        }
        const unsigned src = start < prefix ? pitch - prefix + start : start - prefix;
        load_rows<IsQ>(a, src, rows);
        notify<PIPE_MTE2, PIPE_V>(kTransformFull);
        wait<PIPE_MTE2, PIPE_V>(kTransformFull);
        vf_transform<IsQ>(rows, 1.0e-6f, 0.0f);
        notify<PIPE_V, PIPE_MTE3>(kTransformDone);
        wait<PIPE_V, PIPE_MTE3>(kTransformDone);
        constexpr auto hint = asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM;
        if constexpr (IsQ) {
            auto* q = mhc_data<float8_e4m3_t>(a, 27);
            auto* sf = prefix ? reinterpret_cast<__gm__ uint16_t*>(q + pitch * width) : mhc_data<uint16_t>(a, kHcScales);
            asc_copy_ub2gm_align(q + start * width, L::kOutput.ptr(), 1, rows * width, hint, 0, 0);
            // MX_A_ZZ stores twenty scale pairs in 16-row groups.
            asc_copy_ub2gm_align(sf + (start / 16) * 320 + start % 16, L::kSF.ptr(), 20, rows * 2, hint, 32, 32);
        } else {
            asc_copy_ub2gm_align(mhc_data<bfloat16_t>(a, 31) + (history + start) * width, L::kInput.ptr(),
                                 1, rows * width * 2, hint, 0, 0);
            const uint64_t limit = mhc_tensor(a, 22)->shapes[0] * 128;
            auto* cache = mhc_data<uint8_t>(a, 22);
            asc_sync_pipe(PIPE_ALL);
            for (unsigned i = 0; i < rows; ++i) {
#ifdef REUSE_MAX_ROWS
                const uint64_t slot = slots[start + i];
#else
                const uint64_t slot = L::kMetadata.ptr()[i];
#endif
                if (slot < limit) {
                    auto* p = L::kOutput.template ptr<uint8_t>() + i * L::kOutputStride;
                    asc_copy_ub2gm_align(cache + slot * kKVCacheSlotBytes, p, 1, kKVCacheSlotBytes, hint, 0, 0);
                }
            }
        }
        asc_sync_pipe(PIPE_ALL);
        if constexpr (IsQ) {
            if (prefix && start + workers * step == prefix + core * step)
                asc_sync_intra_arrive(PIPE_MTE3, kFirstQueryReady);
        }
    }
    if constexpr (IsQ) asc_sync_intra_arrive(PIPE_MTE3, kQueryReady);
    asc_sync_pipe(PIPE_ALL);
}
#endif
}  // namespace prefill_reuse

__aicore__ inline void prepare_reuse_qkv(__gm__ int64_t* a, unsigned prefix) {
    const auto core = get_block_idx(a);
#if defined(__DAV_CUBE__)
    prefill_reuse::cube(a, core, prefix);
#else
    // For HC-only padding the Cube retires the HC credits without starting QKV.
    if (prefill_reuse::active_rows(a) == 0) return;
    const auto history = mhc_tensor(a, 20)->shapes[0];
    const auto lane = get_sub_block_id(a);
    prefill_reuse::snapshot(a, 2 * core + lane, history);
    if (lane == 0)
        prefill_reuse::transform<true>(a, core, history, prefix);
    else
        prefill_reuse::transform<false>(a, core, history, prefix);
#endif
}
