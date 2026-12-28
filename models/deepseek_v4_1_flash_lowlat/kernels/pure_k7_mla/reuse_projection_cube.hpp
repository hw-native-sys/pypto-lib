// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

// Adapted from pure-asc-k7 reuse_projection_cube.hpp. Ascend NZ operands
// transpose on MTE1, keeping the graph's [N/32, K, 32] weights. OA has one
// accumulator across K4096. Its FP32 output goes straight to the OCP encoder.
constexpr int XScale = 5120 * 64 + 160 * 64 + 16 * 5120;
constexpr int QbScale = 513024;
static_assert(QbScale + 40 * 128 <= 512 * 1024);
// Keep OB input and scale halves in the 27 KiB suffix above Gate,
// even on OA workers. The two MTE2 credits remain independent.
template<int Half, int Ticket>
__aicore__ inline void load_ob(__gm__ F8* x, __gm__ E8* sx) {
    Tile<TileType::Mat, F8, 16, 512, BLayout::ColMajor, 8, 512, SLayout::RowMajor, 512> live;
    Tile<TileType::Mat, uint8_t, 1, 256, BLayout::RowMajor, 1, 256, SLayout::NoneBox> codes;
    TASSIGN(live, reuse_pair::ObActivation + Half * 8192);
    TASSIGN(codes, reuse_pair::ObScales + Half * 256);
    ND<F8, 8, 512, 1024> source(x + Half * 512);
    ND<uint8_t, 1, 256> scale(reinterpret_cast<__gm__ uint8_t*>(sx) + Half * 256);
    wait_flag_dev(PIPE_MTE2, Ticket);
    TLOAD(live, source);
    TLOAD(codes, scale);
    set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(Half));
}

template<int FullK, int K, int Half>
__aicore__ inline void admit_group() {
    if constexpr (FullK == 1024) {
        static_assert(K == 128);
        Mat<16, 512> source;
        Tile<TileType::Left, F8, 16, 512, BLayout::ColMajor, 16, 512, SLayout::RowMajor, 512> left;
        ScaleA<512> codes;
        TASSIGN(source, reuse_pair::ObActivation + Half * 8192);
        TASSIGN(left, Half * 8192);
        TASSIGN(codes, reuse_pair::ObScales + Half * 256);
        wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(Half));
        TEXTRACT(left, source, 0, 0);
        stage_left_scales<512, K, Half * 512>(codes);
    } else {
        extract_group<FullK, K, Half>();
    }
}

// L0 MX scale addresses track the operand addresses divided by 16.
template <int FullK, int K, int N>
__aicore__ inline void project(Mat<16, FullK> &x, ScaleA<FullK> &sx, Mat<FullK, N> &w, ScaleB<FullK, N> &sw,
                               Acc<N> &acc) {
    constexpr int A_BYTES = 16 * K;
    constexpr int B_BYTES = K * N;
    // All four projections prefill both B banks ahead of activation.
    constexpr int Banks = 2;
    static_assert(FullK % K == 0 && K % 64 == 0);
    static_assert(Banks * A_BYTES <= 65536 && Banks * B_BYTES <= 65536);
    static_assert(Banks * (A_BYTES / 16) <= 4096 && Banks * (B_BYTES / 16) <= 4096);
    static_assert(16 * N * sizeof(float) <= 256 * 1024);
    TASSIGN(acc, 0);
    constexpr bool resident = FullK <= 4096;
    constexpr bool grouped = (FullK == 4096 || FullK == 1024);
    if constexpr (grouped) {
        admit_group<FullK, K, 0>();
    } else {
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        if constexpr (resident) {
            Tile<TileType::Left, F8, 16, FullK, BLayout::ColMajor, 16, FullK, SLayout::RowMajor, 512> all;
            TASSIGN(all, 0);
            TEXTRACT(all, x, 0, 0);
            stage_left_scales<FullK, K>(sx);
        }
    }
    for (int step = 0; step < FullK / K; ++step) {
        if constexpr (grouped)
            if (step == FullK / (2*K)) admit_group<FullK, K, 1>();
        int bank = step % Banks;
        auto flag = static_cast<event_t>(bank);
        Tile<TileType::Left, F8, 16, K, BLayout::ColMajor, 16, K, SLayout::RowMajor, 512> a;
        Tile<TileType::Right, F8, K, N, BLayout::RowMajor, K, N, SLayout::ColMajor, 512> b;
        Tile<TileType::ScaleLeft, E8, 16, K / 32, BLayout::RowMajor, 16, K / 32, SLayout::RowMajor, 32> sa;
        Tile<TileType::ScaleRight, E8, K / 32, N, BLayout::ColMajor, K / 32, N, SLayout::ColMajor, 32> sb;
        const int left = (resident ? step : step < 2 ? step : step < 6 ? step + 2 : step - 6) * A_BYTES;
        TASSIGN(a, left);
        TASSIGN(b, bank * B_BYTES);
        TASSIGN(sa, left / 16);
        TASSIGN(sb, bank * (B_BYTES / 16));
        if (step >= Banks)
            wait_flag(PIPE_M, PIPE_MTE1, flag);
        if constexpr (!resident) {
            static_assert(FullK == 5120 && K == 512);
            if (step == 0) qa_left<0, 1024, 0, XScale>(x);
            if (step == 2) {
                wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
                qa_left<1024, 2048, 32768, XScale>(x);
            }
            if (step == 6) qa_left<3072, 2048, 0, XScale>(x);
        }
        if (step >= Banks) {
            TExtractToB<decltype(b), Mat<FullK, N>, true, false>(b.data(), w.data(), step * K, 0);
            TEXTRACT(sb, sw, step * (K / 32), 0);
        }
        // NZ slab zero occupies 163840 B. It is still live at step nine.
        if constexpr (FullK == 5120) {
            if (step == 4) set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
            if (step == 9) set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
        }
        set_flag(PIPE_MTE1, PIPE_M, flag);
        wait_flag(PIPE_MTE1, PIPE_M, flag);
        if (step == 0) {
            TMATMUL_MX(acc, a, sa, b, sb);
        } else {
            TMATMUL_MX(acc, acc, a, sa, b, sb);
        }
        if (step + Banks < FullK / K)
            set_flag(PIPE_M, PIPE_MTE1, flag);
    }
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
}

constexpr int QKV_X_BASE = 337920;
constexpr int QB_X_BASE = 172032;
static_assert(1280 * 128 <= QB_X_BASE);
static_assert(5120 * 64 + 160 * 64 == QKV_X_BASE && QKV_X_BASE + 16 * (5120 + 160) <= QbScale);
static_assert(1280 * 128 + 40 * 128 <= QB_X_BASE && QB_X_BASE + 16 * (1280 + 40) <= 192 * 1024);

// OA uses the free suffix above QB. Non-OA clusters load their
// entire native OB panel after Q has issued, alongside local attention.
constexpr int OutputPrefix = 192 * 1024;
static_assert(OutputPrefix + 65536 == SWA_BASE && SWA_BASE + 8192 == GATHER_Q_WIDE);
__aicore__ inline void oa_suffix(Args args, int block) {
    const int offset = oa_tile(block) * 4096 * 64;
    raw_panel<65536>(data<F8>(args, WOA) + offset + OutputPrefix, OutputPrefix);
    ScaleB<4096, 64> scales;
    TASSIGN(scales, SWA_BASE);
    Scale<128, 64, Layout::MX_B_NN> src(data<E8>(args, SWA) + offset / 32);
    TLOAD<TLoadL2Hint::NotAllocKeep>(scales, src);
}

template <int FullK, int K, int N, int Base>
__aicore__ inline void project_panel(Args args, int block) {
    Mat<FullK, N> w;
    ScaleB<FullK, N> sw;
    TASSIGN(w, 0);
    TASSIGN(sw, FullK == 1280 ? QbScale : FullK * N);
    Mat<16, FullK> x;
    ScaleA<FullK> sx;
    if constexpr (FullK == 5120) {
        load_activation_split_5120<Base, XScale, true>(
            x, sx, data<F8>(args, X), data<E8>(args, SX), block & 1, true);
    } else {
        load_qb_activation<Base>(data<F8>(args, QB_X), data<E8>(args, QB_SX), block, x, sx);
        if (oa_owner(block)) oa_suffix(args, block);
        if (!hc_owner(block)) wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
    }
    Acc<N> acc;
    project<FullK, K, N>(x, sx, w, sw, acc);
    using LiveAcc = Tile<TileType::Acc, float, 16, N, BLayout::ColMajor, 8, N, SLayout::RowMajor, 1024>;
    LiveAcc live;
    TASSIGN(live, 0);
    if constexpr (FullK == 5120) {
        set_intra_block(PIPE_MTE1, RawLocal);
        set_intra_block(PIPE_MTE1, RawLocal + 16);
        // Q-A and KV have no vector consumer before their BF16 store.
        const int id = panel(block);
        if (id < 20) {
            ND<BF, 8, 64, 1280> out(data<BF>(args, Q_PROJ) + id * 64);
            TSTORE(out, live);
        } else {
            ND<BF, 8, 64, 512> out(data<BF>(args, KV_PROJ) + (id - 20) * 64);
            TSTORE(out, live);
        }
    } else {
        const int col = qb_column(block);
        // Exactly one N128 panel in each head contains the RoPE tail.
        // The other 24 panels publish from FIX ahead of AllQueries.
        if constexpr (N == 128) {
            if (col % 512 == 384) {
                LocalPipe<16> pipe(nullptr, 0, 0);
                TPUSH<LocalPipe<16>, LiveAcc, ONE>(pipe, live);
                return;
            }
        }
        ND<BF, 8, N, 4096> out(data<BF>(args, QUERY) + col);
        TSTORE(out, live);
    }
}
