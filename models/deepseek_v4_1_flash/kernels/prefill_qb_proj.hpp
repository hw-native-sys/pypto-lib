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

#include "prefill_qb_tile_pipeline.hpp"

namespace prefill_reuse {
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
}  // namespace prefill_reuse
