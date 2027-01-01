/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#if defined(__CCE_AICORE__) && !defined(NDEBUG)
#define NDEBUG
#endif

#include "prefill_qb.hpp"

namespace qa_prefill {
constexpr int Ranks = PREFILL_TP_SIZE;
static_assert(Ranks == 2 || Ranks == 4 || Ranks == 8);

#if defined(PREFILL_QB)
template<int... Widths>
struct ShardedQb : QbM144<Widths...> {
    using Plan = QbM144<Widths...>;
    static constexpr int Columns = Plan::offset(Plan::Waves);
    static constexpr int Pitch = 32768 / Ranks;
    static constexpr int Stripes = Pitch / Columns;
    static_assert(Pitch % Columns == 0);

    template<int Wave>
    static AICORE inline void project(Weight w, __gm__ bfloat16_t* out, int col, int live) {
        constexpr int offset = Plan::offset(Wave);
        constexpr int next = Plan::offset(Wave + 1);
        Plan::template stripe<Wave, Pitch>(w, out, col + offset, live, w, col + next);
        if constexpr (Wave + 1 < Plan::Waves) project<Wave + 1>(w, out, col, live);
    }

    static AICORE inline void run(__gm__ int64_t* args) {
        auto* x = tensor_data<Fp>(args, 0);
        auto* xs = tensor_data<Sf>(args, 1);
        const Weight w{tensor_data<Fp>(args, 2), tensor_data<Sf>(args, 3)};
        auto* q = tensor_data<bfloat16_t>(args, 4);
        const int active = args[5];
        constexpr int M = Plan::Rows, G = Plan::Groups;
        const int tasks = (active + M - 1) / M * Stripes;
        Plan::begin();
        for (int task = get_block_idx(args); task < tasks; task += get_block_num(args)) {
            const int col = (task % Stripes) * Columns, row = task / Stripes * M;
            const int live = active - row < M ? active - row : M;
            typename Plan::A a;
            typename Plan::SA sa;
            if (live == M) {
                load_qb_a<M>(x + row * QA, xs + row * G, Plan::AS, a, sa);
            } else {
                // Only the scale tensor has M16 padding.
                TASSIGN(a, 0);
                TASSIGN(sa, Plan::AS);
                using ShapeX = Shape<1, 1, 1, DYNAMIC, QA>;
                using XStride = pto::Stride<M * QA, M * QA, M * QA, QA, 1>;
                GlobalTensor<Fp, ShapeX, XStride> src(x + row * QA, ShapeX(live), XStride{});
                using Frag = TileShape2D<Sf, DYNAMIC, G, Layout::MX_A_ZZ>;
                using Base = BaseShape2D<Sf, M, G, Layout::MX_A_ZZ>;
                GlobalTensor<Sf, Frag, Base, Layout::MX_A_ZZ> scale(
                    xs + row * G, Frag((live + 15) / 16 * 16, G), Base{});
                TLOAD(a, src);
                TLOAD(sa, scale);
            }
            for (int p = 0; p < Plan::Stages; ++p) {
                Plan::template load_b<Plan::MaxWidth>(w, col, p, 0);
                set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(p));
            }
            project<0>(w, q + row * Pitch, col, live);
            // The next row may refill L1 as soon as the last extract has completed.
            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        }
        Plan::end();
    }
};
#else
// K-stacked O-A banks share one NZ matrix and one MX_B_NN matrix.
template<bool First, int M>
struct OutputProjection {
    static constexpr int Groups = 8 / Ranks;
    static constexpr int Latent = Groups * 1024;
    static constexpr int Depth = First ? 4096 : Latent;
    static constexpr int In = First ? Groups * Depth : Depth;
    static constexpr int Out = First ? Latent : 5120;
    static constexpr int N = 128, K = 256, G = K / 32;
    // Keep identical slot addresses across M128 and M16 transitions.
    static constexpr int Rows = 128, Width = 2 * N, Stages = 4;
    static constexpr int B = Stages * Rows * K, SA = B + Stages * K * Width;
    static constexpr int SB = SA + Stages * Rows * G;
    static constexpr int AccBytes = Rows * N * sizeof(float);
    static_assert(M <= Rows && Depth % (Stages * K) == 0 && Out % Width == 0);
    static_assert(SB + Stages * G * Width <= 512 * 1024);
    static_assert(2 * K * Rows <= 65536 && 2 * K * N <= 65536);
    static_assert(4 * AccBytes <= 256 * 1024);
    using Acc = Tile<TileType::Acc, float, M, N, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024>;
    using AScale = Scale<M, G, TileType::Mat, true>;
    using BScale = Scale<G, N, TileType::Mat, false>;

    static AICORE inline void load_a(__gm__ Fp* x, __gm__ Sf* xs, int pitch, int live, int k, int slot) {
        Nz<M, K> a;
        AScale sa;
        TASSIGN(a, slot * Rows * K);
        TASSIGN(sa, SA + slot * Rows * G);
        using AShape = Shape<1, 1, 1, DYNAMIC, K>;
        using AStride = pto::Stride<M * In, M * In, M * In, In, 1>;
        GlobalTensor<Fp, AShape, AStride> src(x + k, AShape(live), AStride{});
        TLOAD(a, src);
        if constexpr (First) {
            // TLOAD converts K-pair-major INT16 planes directly to MX_A_ZZ in L1.
            using Frag = TileShape2D<Sf, M, G, Layout::MX_A_DN>;
            using Base = BaseShape2D<Sf, DYNAMIC, In / 32, Layout::MX_A_DN>;
            GlobalTensor<Sf, Frag, Base, Layout::MX_A_DN> scales(
                xs + (k / 32) * pitch, Frag{}, Base(pitch, In / 32));
            TLOAD(sa, scales);
        } else {
            using Frag = TileShape2D<Sf, M, G, Layout::MX_A_ZZ>;
            using Base = BaseShape2D<Sf, M, In / 32, Layout::MX_A_ZZ>;
            GlobalTensor<Sf, Frag, Base, Layout::MX_A_ZZ> scales(xs + k / 32 * 16);
            TLOAD(sa, scales);
        }
    }

    static AICORE inline void load(__gm__ Fp* x, __gm__ Sf* xs, Weight w, int pitch, int live, int k, int pair) {
        const int slot = (k / K) % Stages;
        event_t event = static_cast<event_t>(slot);
        wait_flag(PIPE_MTE1, PIPE_MTE2, event);
        // TP8 O-B holds the entire K1024 activation across all pairs of output stripes.
        if (Depth > Stages * K || pair == 0) load_a(x, xs, pitch, live, k, slot);
        Nz<K, Width> b;
        Scale<G, Width, TileType::Mat, false> sb;
        TASSIGN(b, B + slot * K * Width);
        TASSIGN(sb, SB + slot * G * Width);
        using BShape = Shape<1, Width / 32, K / 16, 16, 32>;
        using BStride = pto::Stride<In * Width, In * 32, 512, 32, 1>;
        GlobalTensor<Fp, BShape, BStride, Layout::NZ> weight(w.values + k * 32);
        TLOAD<TLoadL2Hint::NotAllocKeep>(b, weight);
        using FragB = TileShape2D<Sf, G, Width, Layout::MX_B_NN>;
        using BaseB = BaseShape2D<Sf, In / 32, Width, Layout::MX_B_NN>;
        GlobalTensor<Sf, FragB, BaseB, Layout::MX_B_NN> scales(w.scales + k / 32 * 16);
        TLOAD(sb, scales);
        set_flag(PIPE_MTE2, PIPE_MTE1, event);
    }

    template<int Half>
    static AICORE inline void multiply(Acc& acc, int k, event_t bank) {
        const int slot = (k / K) % Stages;
        event_t side = static_cast<event_t>(Half);
        Nz<M, K, TileType::Left> left;
        Tile<TileType::Right, Fp, K, N, BLayout::RowMajor, K, N, SLayout::ColMajor, 512> right;
        TASSIGN(left, (slot % 2) * Rows * K);
        TASSIGN(right, Half * N * K);
        Scale<M, G, TileType::ScaleLeft, true> ls;
        Scale<G, N, TileType::ScaleRight, false> rs;
        TASSIGN(ls, GetScaleAddr(left.data()));
        TASSIGN(rs, GetScaleAddr(right.data()));
        wait_flag(PIPE_M, PIPE_MTE1, side);
        if constexpr (Half == 0) {
            // Alternate L0A banks across K. Both N halves consume the same left operand.
            Nz<M, K> a;
            AScale sa;
            TASSIGN(a, slot * Rows * K);
            TASSIGN(sa, SA + slot * Rows * G);
            TMOV(left, a);
            TMOV(ls, sa);
        }
        Nz<K, N> b;
        BScale sb;
        TASSIGN(b, B + (2 * slot + Half) * K * N);
        TASSIGN(sb, SB + (2 * slot + Half) * G * N);
        TMOV(right, b);
        TMOV(rs, sb);
        if constexpr (Half == 1) set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(slot));
        set_flag(PIPE_MTE1, PIPE_M, side);
        wait_flag(PIPE_MTE1, PIPE_M, side);
        if (k == 0) {
            if constexpr (Half == 0) wait_flag(PIPE_FIX, PIPE_M, bank);
            TMATMUL_MX(acc, left, ls, right, rs);
        } else {
            TMATMUL_MX(acc, acc, left, ls, right, rs);
        }
        set_flag(PIPE_M, PIPE_MTE1, side);
    }

    static AICORE inline void store(Acc& acc, __gm__ bfloat16_t* dst, int live) {
        acc.SetValidShape(live, N);
        using YShape = Shape<1, 1, 1, DYNAMIC, N>;
        using Strides = pto::Stride<M * Out, M * Out, M * Out, Out, 1>;
        GlobalTensor<bfloat16_t, YShape, Strides> y(dst, YShape(live), Strides{});
        TSTORE(y, acc);
    }

    static AICORE inline void run(__gm__ int64_t* args, int row, int scale_row, int col, int live,
                                  int pairs, int first_bank) {
        const int bank = First ? col / 1024 : 0;
        const int offset = bank * Depth;
        const int n = First ? col % 1024 : col;
        const int pitch = args[6];
        auto* x = tensor_data<Fp>(args, 0) + row * In + offset;
        __gm__ Sf* xs;
        if constexpr (First) {
            xs = reinterpret_cast<__gm__ Sf*>(tensor_data<int16_t>(args, 1)) + scale_row * 2 + offset / 32 * pitch;
        } else {
            xs = tensor_data<Sf>(args, 1) + row * (In / 32);
        }
        auto* dst = tensor_data<bfloat16_t>(args, 4) + row * Out + col;
        for (int pair = 0; pair < pairs; ++pair) {
            const int column = n + pair * Width;
            Weight w{tensor_data<Fp>(args, 2) + column * In + offset * 32,
                     tensor_data<Sf>(args, 3) + column * (In / 32) + offset / 32 * 16};
            const int buffer = (first_bank + pair) % 2;
            event_t event = static_cast<event_t>(buffer);
            Acc lo(M, N), hi(M, N);
            TASSIGN(lo, (2 * buffer) * AccBytes);
            TASSIGN(hi, (2 * buffer + 1) * AccBytes);
            for (int k = 0; k < (Stages - 1) * K; k += K) load(x, xs, w, pitch, live, k, pair);
            for (int k = 0; k < Depth; k += K) {
                const int next = k + (Stages - 1) * K;
                if (next < Depth) load(x, xs, w, pitch, live, next, pair);
                wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>((k / K) % Stages));
                multiply<0>(lo, k, event);
                multiply<1>(hi, k, event);
            }
            set_flag(PIPE_M, PIPE_FIX, event);
            wait_flag(PIPE_M, PIPE_FIX, event);
            store(lo, dst + pair * Width, live);
            store(hi, dst + pair * Width + N, live);
            set_flag(PIPE_FIX, PIPE_M, event);
        }
    }
};

template<bool First>
AICORE inline void output(__gm__ int64_t* args) {
    using Full = OutputProjection<First, 128>;
    using Tail = OutputProjection<First, 16>;
    const int parts = First ? Ranks : 1;
    const int rows = args[5] / parts;
    const int scale_rows = args[6] / parts;
    const int blocks = rows / 128 + (rows % 128 + 15) / 16;
    constexpr int stripes = Full::Out / Full::Width;
    // Keep enough independent jobs on short prompts. An O-A job never crosses a group.
    const int pairs = !First && Ranks == 8 && blocks >= get_block_num(args) ? stripes : 1;
    const int jobs = stripes / pairs;
    const int tasks = parts * blocks * jobs;
    for (int i = 0; i < Full::Stages; ++i) set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(i));
    for (int i = 0; i < 2; ++i) {
        set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(i));
        set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(i));
    }
    int bank = 0;
    for (int task = get_block_idx(args); task < tasks; task += get_block_num(args)) {
        const int part = task / jobs / blocks;
        const int block = task / jobs % blocks;
        const int col = task % jobs * pairs * Full::Width;
        const int start = block < rows / 128 ? block * 128 : rows / 128 * 128 + (block - rows / 128) * 16;
        const int row = part * rows + start;
        const int sf = part * scale_rows + start;
        if (block < rows / 128) Full::run(args, row, sf, col, 128, pairs, bank);
        else Tail::run(args, row, sf, col, rows - start < 16 ? rows - start : 16, pairs, bank);
        bank = (bank + pairs) % 2;
    }
    for (int i = 0; i < Full::Stages; ++i) wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(i));
    for (int i = 0; i < 2; ++i) {
        wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(i));
        wait_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(i));
    }
}
#endif
}  // namespace qa_prefill

extern "C" __aicore__ __attribute__((always_inline)) void kernel_entry(__gm__ int64_t* args) {
    using namespace qa_prefill;
    const auto ctrl = get_ctrl();
    set_atomic_none();
    set_ctrl(sbitset0(ctrl, pto::MAD_MODE_BIT));
#if defined(PREFILL_QB)
    // Three resident-A waves cover 512 columns. Split short M grids across more cores.
    if (Ranks != 2 && ((args[5] + 143) / 144) * (64 / Ranks) < get_block_num(args))
        ShardedQb<128>::run(args);
    else
        ShardedQb<192, 128, 192>::run(args);
#elif defined(PREFILL_OA)
    output<true>(args);
#elif defined(PREFILL_OB)
    output<false>(args);
#else
#error "Specify the projection stage"
#endif
    pipe_barrier(PIPE_ALL);
    set_ctrl(ctrl);
}
