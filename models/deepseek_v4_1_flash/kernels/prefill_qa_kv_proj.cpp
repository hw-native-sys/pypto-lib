/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <pto/pto-inst.hpp>
#include "intrinsic.h"
#include "tensor.h"

namespace qa_prefill {
using namespace pto;
using Fp = float8_e4m3_t;
using Sf = float8_e8m0_t;
constexpr int D = 5120, QA = 1280, N = QA + 512;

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

template<int M, int TileN, int K, int Preloaded = 0, int Pitch = N, int Spacing = TileN>
struct Projection {
    static constexpr int Panel = 2 * K, Groups = D / 32, HalfGroups = K / 32;
    static constexpr int ColTiles = N / TileN, Panels = D / Panel, QaTail = QA % TileN;
    static constexpr int BBase = 2 * M * Panel;
    static constexpr int AScaleBase = BBase + 2 * Panel * TileN;
    static constexpr int BScaleBase = AScaleBase + 4 * M * HalfGroups;
    static_assert(BScaleBase + 4 * HalfGroups * TileN <= 256 * 1024);
    static_assert(2 * M * K <= 64 * 1024 && 2 * K * TileN <= 64 * 1024);
    static_assert(N % TileN == 0 && QaTail % 32 == 0 && Panels % 2 == 0);

    static_assert(Spacing >= TileN && Pitch >= (ColTiles - 1) * Spacing + TileN);
    using Acc = Tile<TileType::Acc, float, M, TileN, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024>;

    // NZ panels and their MX_B_NN scales are contiguous in L1 along whole output-column boxes.
    template<int Width, int ColOffset>
    static AICORE inline void load_weight(Weight weight, int bank, int k) {
        Nz<Panel, Width> b;
        TASSIGN(b, BBase + bank * Panel * TileN + ColOffset * Panel);
        using ShapeB = Shape<1, Width / 32, Panel / 16, 16, 32>;
        using Strides = pto::Stride<D * Width, D * 32, 512, 32, 1>;
        GlobalTensor<Fp, ShapeB, Strides, Layout::NZ> src(weight.values + k * 32);
        TLOAD<TLoadL2Hint::NotAllocKeep>(b, src);

        using Frag = TileShape2D<Sf, HalfGroups, Width, Layout::MX_B_NN>;
        using Base = BaseShape2D<Sf, Groups, Width, Layout::MX_B_NN>;
        for (int half = 0; half < 2; ++half) {
            Scale<HalfGroups, Width, TileType::Mat, false> scale;
            TASSIGN(scale, BScaleBase + (2 * bank + half) * HalfGroups * TileN + ColOffset * HalfGroups);
            GlobalTensor<Sf, Frag, Base, Layout::MX_B_NN> source(weight.scales + (k / 32 + half * HalfGroups) * 16);
            TLOAD(scale, source);
        }
    }

    template<bool Crosses>
    static AICORE inline void load_panel(__gm__ Fp* x, __gm__ Sf* xs, int scale_pitch,
                                  Weight first, Weight window, int bank, int k) {
        Nz<M, Panel> a;
        TASSIGN(a, bank * M * Panel);
        using ShapeA = Shape<1, 1, 1, M, Panel>;
        using Strides = pto::Stride<M * D, M * D, M * D, D, 1>;
        GlobalTensor<Fp, ShapeA, Strides, Layout::ND> src(x + k);
        TLOAD(a, src);
        if constexpr (Crosses && QaTail != 0) {
            // A tile spanning the weight boundary reads both split tensors.
            load_weight<QaTail, 0>(first, bank, k);
            load_weight<TileN - QaTail, QaTail>(window, bank, k);
        } else {
            if (k >= Preloaded * Panel) load_weight<TileN, 0>(first, bank, k);
        }
        for (int half = 0; half < 2; ++half) {
            Scale<M, HalfGroups, TileType::Mat, true> scale;
            TASSIGN(scale, AScaleBase + (2 * bank + half) * M * HalfGroups);
            // The HC producer stores one uint16_t scale pair per row at each K group.
            using Frag = TileShape2D<Sf, M, HalfGroups, Layout::MX_A_DN>;
            using Base = BaseShape2D<Sf, DYNAMIC, Groups, Layout::MX_A_DN>;
            const int pair = (k / 32 + half * HalfGroups) / 2;
            GlobalTensor<Sf, Frag, Base, Layout::MX_A_DN> source(
                xs + pair * scale_pitch * 2, Frag{}, Base(scale_pitch, Groups));
            TLOAD(scale, source);
        }
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(bank));
    }

    template<int Half>
    static AICORE inline void multiply(Acc& acc, int bank, bool init, bool previous, bool release) {
        wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(Half));
        Nz<M, Panel> a;
        Nz<Panel, TileN> b;
        TASSIGN(a, bank * M * Panel);
        TASSIGN(b, BBase + bank * Panel * TileN);
        Nz<M, K, TileType::Left> left;
        Tile<TileType::Right, Fp, K, TileN, BLayout::RowMajor, K, TileN, SLayout::ColMajor, 512> right;
        TASSIGN(left, Half * M * K);
        TASSIGN(right, Half * TileN * K);
        TEXTRACT(left, a, 0, Half * K);
        TEXTRACT(right, b, Half * K, 0);
        Scale<M, HalfGroups, TileType::Mat, true> sa;
        Scale<HalfGroups, TileN, TileType::Mat, false> sb;
        TASSIGN(sa, AScaleBase + (2 * bank + Half) * M * HalfGroups);
        TASSIGN(sb, BScaleBase + (2 * bank + Half) * HalfGroups * TileN);
        Scale<M, HalfGroups, TileType::ScaleLeft, true> ls;
        Scale<HalfGroups, TileN, TileType::ScaleRight, false> rs;
        TASSIGN(ls, GetScaleAddr(left.data()));
        TASSIGN(rs, GetScaleAddr(right.data()));
        TMOV(ls, sa);
        TMOV(rs, sb);
        if constexpr (Half == 1) {
            // Both K halves are in L0. The next MTE2 load can reuse this L1 bank.
            if (release) set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(bank));
        }
        set_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(Half));
        wait_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(Half));
        if (init) {
            // Only the first MAD reuses the previous output tile's accumulator.
            if (previous) wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
            TMATMUL_MX(acc, left, ls, right, rs);
        } else {
            TMATMUL_MX(acc, acc, left, ls, right, rs);
        }
        set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(Half));
    }

    template<bool Crosses>
    static AICORE inline void project_tile(__gm__ Fp* x, __gm__ Sf* xs, int scale_pitch, Weight first, Weight window,
                                    __gm__ bfloat16_t* y, int rows, bool previous, bool following) {
        Acc acc(M, TileN);
        TASSIGN(acc, 0);
        if (previous) wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        load_panel<Crosses>(x, xs, scale_pitch, first, window, 0, 0);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        for (int panel = 0; panel < Panels; ++panel) {
            const int bank = panel % 2;
            if (panel + 1 < Panels) {
                const int next = 1 - bank;
                if (panel || previous) wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(next));
                load_panel<Crosses>(x, xs, scale_pitch, first, window, next, (panel + 1) * Panel);
            }
            wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(bank));
            multiply<0>(acc, bank, panel == 0, previous, false);
            multiply<1>(acc, bank, false, previous, panel + 2 < Panels || following);
        }
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        acc.SetValidShape(rows, TileN);
        using ShapeY = Shape<1, 1, 1, -1, TileN>;
        using Strides = pto::Stride<M * Pitch, M * Pitch, M * Pitch, Pitch, 1>;
        GlobalTensor<bfloat16_t, ShapeY, Strides, Layout::ND> output(y, ShapeY(rows), Strides{});
        TSTORE(output, acc);
        if (following) set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    }

    static AICORE inline void project(__gm__ Fp* x, __gm__ Sf* xs, int scale_pitch,
                               Weight qa, Weight window, __gm__ bfloat16_t* y,
                               int active, int worker, int workers) {
        const auto ctrl = get_ctrl();
        set_atomic_none();
        set_ctrl(sbitset0(ctrl, pto::MAD_MODE_BIT));
        const int tasks = (active + M - 1) / M * ColTiles;
        for (int task = worker; task < tasks; task += workers) {
            const int row = task / ColTiles * M, col = task % ColTiles * TileN;
            auto* tile = y + row * Pitch + (task % ColTiles) * Spacing;
            const int count = active - row < M ? active - row : M;
            Weight first = col < QA ? qa : window;
            const int local = col < QA ? col : col - QA;
            first.values += local * D;
            first.scales += local * Groups;
            auto* row_scales = xs + row * 2;
            if (QaTail != 0 && col < QA && col + TileN > QA) {
                project_tile<true>(x + row * D, row_scales, scale_pitch, first, window, tile,
                                   count, task != worker, task + workers < tasks);
            } else {
                project_tile<false>(x + row * D, row_scales, scale_pitch, first, window, tile,
                                    count, task != worker, task + workers < tasks);
            }
        }
        set_flag(PIPE_FIX, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_FIX, PIPE_S, EVENT_ID0);
        set_ctrl(ctrl);
    }
};
}  // namespace qa_prefill

#ifndef MHC_PREFILL_REUSE
extern "C" __aicore__ __attribute__((always_inline)) void kernel_entry(__gm__ int64_t* args) {
    using namespace qa_prefill;
    const Weight qa{tensor_data<Fp>(args, 2), tensor_data<Sf>(args, 3)};
    const Weight window{tensor_data<Fp>(args, 4), tensor_data<Sf>(args, 5)};
    auto* payload = tensor_data<Fp>(args, 0);
    auto* output = tensor_data<bfloat16_t>(args, 6);
    const auto active = static_cast<int>(args[7]);
    const auto scale_pitch = static_cast<int>(args[8]);
    const int worker = get_block_idx(args);
    const int workers = get_block_num(args);
    auto* scales = reinterpret_cast<__gm__ Sf*>(tensor_data<uint16_t>(args, 1));
    // A short replay fits two groups of 14 columns, with no tile straddling QA and KV.
    // TLOAD reads a full M tile, so check that the last tile fits the padded HC input.
    if (active <= 160 && (active + 79) / 80 * 80 <= scale_pitch) {
        Projection<80, 128, 256>::project(payload, scales, scale_pitch, qa, window, output, active, worker, workers);
    } else if (active <= 288 && (active + 143) / 144 * 144 <= scale_pitch) {
        Projection<144, 128, 128>::project(payload, scales, scale_pitch, qa, window, output, active, worker, workers);
    } else if (active <= 512) {
        Projection<256, 128, 128>::project(payload, scales, scale_pitch, qa, window, output, active, worker, workers);
    } else {
        Projection<256, 224, 128>::project(payload, scales, scale_pitch, qa, window, output, active, worker, workers);
    }
}
#endif
