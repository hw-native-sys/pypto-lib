// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
// Native K32/N16 operands and streamed two-half O-A from
// pure-asc-k7 5faba80. Q-A keeps PyPTO's eight-row MX scale pitch.
template <int K, int N> using Packed = Tile<TileType::Mat, F8, K, N, BLayout::RowMajor, K, N, SLayout::ColMajor, 512>;
template <int FullK, int K, int N, int Weight, int Scales> __aicore__ inline void stage_rhs() {
    static_assert(2 * K * N <= 65536 && 2 * (K * N / 16) <= 4096);
    Packed<FullK, N> w;
    ScaleB<FullK, N> sw;
    TASSIGN(w, Weight);
    TASSIGN(sw, Scales);
    for (int i = 0; i < 2; ++i) {
        Tile<TileType::Right, F8, K, N, BLayout::RowMajor, K, N, SLayout::ColMajor, 512> b;
        Tile<TileType::ScaleRight, E8, K / 32, N, BLayout::ColMajor, K / 32, N, SLayout::ColMajor, 32> sb;
        TASSIGN(b, i * K * N);
        TASSIGN(sb, i * K * N / 16);
        TEXTRACT(b, w, i * K, 0);
        TEXTRACT(sb, sw, i * (K / 32), 0);
    }
}

template <int Start, int Width, int Offset> __aicore__ inline void input_slice(Mat<16, 5120> &x) {
    Tile<TileType::Left, F8, 16, Width, BLayout::ColMajor, 16, Width, SLayout::RowMajor, 512> a;
    ScaleA<Width> codes;
    TASSIGN(a, Offset);
    TASSIGN(codes, L1::sa + Start / 2);
    TEXTRACT(a, x, 0, Start);
    stage_left_scales<Width, 512, Offset / 16>(codes);
}

// Dual L0B banks for QA/QB/OA, triple buffering of the 20 KiB OB slices.
// Keep the four projections in the same instruction stream as the sparse
// contractions. All M flags below are returned by their last readers.
// Token-major records put each activation's scale beside its payload.
template <int Channels, int Pitch, int Groups, int Destination, int Scale>
__aicore__ inline void acquire(__gm__ uint8_t *packet) {
    constexpr uint64_t rows = 16, step = Channels / 32, pairs = Channels / 64;
    static_assert(Destination + 16 * Channels * Groups == Scale);
    constexpr uint64_t payload = (rows * step << 48) | (rows << 32) | (1ull << 16) | Groups;
    set_mte2_nz_para(payload);
    A5LoadOp<>::template TLoadCubeInstr<Layout::ND>(reinterpret_cast<__cbuf__ uint8_t *>(Destination), packet, Pitch, 8,
                                                    Channels, 8 * Pitch);
    constexpr uint64_t exponent = (pairs << 48) | (pairs << 32) | (1ull << 16) | Groups;
    set_mte2_nz_para(exponent);
    A5LoadOp<>::template TLoadCubeInstr<Layout::DN>(reinterpret_cast<__cbuf__ uint16_t *>(Scale),
                                                    reinterpret_cast<__gm__ uint16_t *>(packet + Channels), Pitch,
                                                    pairs, 8, 8 * Pitch);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
}

// Treat the 16 data fractals of each head as the contiguous direction
// of a 2D transfer. Advance over 17 source fractals but only 16 in L0A.
template <class A, class X> __tf__ PTO_INTERNAL void strip_exponents(A &dst, X &src) {
    auto *ca = (__ca__ F8 *)__cce_get_tile_ptr(dst.data());
    auto *l1 = (__cbuf__ F8 *)__cce_get_tile_ptr(src.data());
    load_cbuf_to_ca(ca, l1, 0, 0, 16, 4, 17, 16, 0);
}

template <int Side> __aicore__ inline void head_input(InputRef f, int b) {
    auto *packet = record(f, Delivery::Head, Delivery::HStride, b >> 2) + Side * 4 * Delivery::HRow;
    wait_intra_block(PIPE_MTE2, Side ? MergeV1 + 16 : MergeReady);
    constexpr uint64_t row = 8 * Delivery::HRow;
    static_assert(row == 4352 && L1::y + 16 * row == L1::sy);
    set_mte2_nz_para((8 * row / 32 << 48) | (16ull << 32) | (1ull << 16) | 1ull);
    A5LoadOp<>::template TLoadCubeInstr<Layout::ND>(reinterpret_cast<__cbuf__ uint8_t *>(L1::y + Side * 34816), packet,
                                                    row, 8, row / 2, 8 * row);
    set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(2 * Side));
    set_mte2_nz_para((8ull << 48) | (8ull << 32) | (1ull << 16) | 4ull);
    A5LoadOp<>::template TLoadCubeInstr<Layout::DN>(reinterpret_cast<__cbuf__ uint16_t *>(L1::sy + Side * 1024),
                                                    reinterpret_cast<__gm__ uint16_t *>(packet + 512), row, 8, 8,
                                                    Delivery::HRow);
    set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(2 * Side + 1));
}

template <int Side> __aicore__ inline void left_head() {
    Mat<16, 2176> src;
    ScaleA<2048> s;
    Tile<TileType::Left, F8, 16, 2048, BLayout::ColMajor, 16, 2048, SLayout::RowMajor, 512> a;
    TASSIGN(src, L1::y + Side * 34816);
    TASSIGN(s, L1::sy + Side * 1024);
    TASSIGN(a, Side * 32768);
    wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(2 * Side));
    strip_exponents(a, src);
    wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(2 * Side + 1));
    stage_left_scales<2048, 1024, Side * 2048>(s);
}

template <int D, int Step, int N, int Base, int SBase, bool Ready = false> __aicore__ inline void multiply() {
    constexpr int Count = D / Step;
    constexpr int BB = Step * N;
    constexpr int Banks = 65536 / BB;
    constexpr bool Qa = D == 5120;
    static_assert(Count * Step == D && (Banks == 2 || Banks == 3));
    constexpr int XB = Qa ? L1::a : D == 1280 ? L1::bx : D == 1024 ? L1::out : L1::y;
    constexpr int XS = D == 1024 ? L1::out_s : XB + D * 16;
    Mat<16, D> x;
    ScaleA<D> sx;
    Packed<D, N> w;
    ScaleB<D, N> sw;
    TASSIGN(x, XB);
    TASSIGN(sx, XS);
    TASSIGN(w, Base);
    TASSIGN(sw, SBase);
    // OA places the two K2048 accumulators next to each other in
    // L0C. A single M8 x N64 FIX feeds the two halves to local V0.
    Acc<N> acc, high;
    TASSIGN(acc, 0);
    TASSIGN(high, 16 * N * 4);

    if constexpr (!Qa && !Ready) {
        // Weights are resident before the late input. Pull first two
        // into independent banks while the input DMA is still pending.
        stage_rhs<D, Step, N, Base, SBase>();
    }
    if constexpr (D == 4096)
        left_head<0>();
    else if constexpr (D == 1024)
        wait_intra_block(PIPE_MTE1, Latent + 16);
    else
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    if constexpr (!Qa && D != 4096) {
        Tile<TileType::Left, F8, 16, D, BLayout::ColMajor, 16, D, SLayout::RowMajor, 512> all;
        TASSIGN(all, 0);
        TEXTRACT(all, x, 0, 0);
        stage_left_scales<D, Step>(sx);
    }
    for (int i = 0; i < Count; ++i) {
        if (D == 4096 && i == Count / 2)
            left_head<1>();
        const int bank = i % Banks;
        const auto ticket = static_cast<event_t>(bank);
        if (i >= Banks)
            wait_flag(PIPE_M, PIPE_MTE1, ticket);
        if constexpr (Qa) {
            if (i == 0)
                input_slice<0, 1024, 0>(x);
            if (i == 2) {
                wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
                input_slice<1024, 2048, 32768>(x);
            }
            if (i == 6)
                input_slice<3072, 2048, 0>(x);
        }
        constexpr int AB = 16 * Step;
        int off = (Qa ? (i < 2 ? i : i < 6 ? i + 2 : i - 6) : i) * AB;
        Tile<TileType::Left, F8, 16, Step, BLayout::ColMajor, 16, Step, SLayout::RowMajor, 512> a;
        Tile<TileType::Right, F8, Step, N, BLayout::RowMajor, Step, N, SLayout::ColMajor, 512> b;
        Tile<TileType::ScaleLeft, E8, 16, Step / 32, BLayout::RowMajor, 16, Step / 32, SLayout::RowMajor, 32> sa;
        Tile<TileType::ScaleRight, E8, Step / 32, N, BLayout::ColMajor, Step / 32, N, SLayout::ColMajor, 32> sb;
        TASSIGN(a, off);
        TASSIGN(sa, off / 16);
        TASSIGN(b, bank * BB);
        TASSIGN(sb, bank * BB / 16);
        if (i >= 2) {
            if constexpr (D == 1280) {
                if (i < 3) {
                    TEXTRACT(b, w, i * Step, 0);
                } else {
                    Packed<512, N> suffix;
                    TASSIGN(suffix, L1::qb + 103424);
                    TEXTRACT(b, suffix, (i - 3) * Step, 0);
                }
            } else {
                TEXTRACT(b, w, i * Step, 0);
            }
            TEXTRACT(sb, sw, i * (Step / 32), 0);
        }
        if constexpr (Qa) {
            // Four and six RHS extracts retire 128 and 192 KiB.
            // Refill these ranges with the Q-B prefix and suffix.
            if (i == 3)
                set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
            if (i == 5)
                set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
        }
        set_flag(PIPE_MTE1, PIPE_M, ticket);
        wait_flag(PIPE_MTE1, PIPE_M, ticket);
        if (i == 0)
            TMATMUL_MX(acc, a, sa, b, sb);
        else if (D == 4096 && i == Count / 2)
            TMATMUL_MX(high, a, sa, b, sb);
        else if (D == 4096 && i > Count / 2)
            TMATMUL_MX(high, high, a, sa, b, sb);
        else
            TMATMUL_MX(acc, acc, a, sa, b, sb);
        if (i + Banks < Count)
            set_flag(PIPE_M, PIPE_MTE1, ticket);
    }
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
}
template <int N> using Eight = Tile<TileType::Acc, float, 16, N, BLayout::ColMajor, 8, N, SLayout::RowMajor, 1024>;



// Retain the model's four K5120 sums. HC owners hold WQB below the
// double-buffered input and stream the last six HC weights during QA.
constexpr int HcScratch = Bank::qb;
constexpr int HcPreload = HcScratch + HC_WEIGHT_BASE;
static_assert(HcPreload + 4 * HC_WEIGHT_BYTES <= 524288);
__aicore__ inline void project_hc(Args args, int block) {
    HcAcc acc(8);
    TASSIGN(acc, 8192);
    hc_slice<HcPreload, HcScratch>(args, block >> 3, 8, acc, 0, 4, false);
    hc_slice<-1, HcScratch>(args, block >> 3, 8, acc, 4, 10, true);
    mega_sync::aic_signal_both<RawLocal, PIPE_MTE1>();
}
__aicore__ inline void front(Args args, int block) {
    const int id = panel(block);
    auto bank = weights(args);
    if (!norm_owner(block)) mega_sync::aic_signal<AllNorm>();
    auto qb = bank + 28 * Bank::qa + block * Bank::qb;
    if (hc_owner(block)) {
        raw_panel<Bank::qb>(qb, 0);
        preload_hc<0, 4, HcPreload>(args, block >> 3);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        mega_sync::aic_wait_aiv0<Residual>();
        mega_sync::aic_signal<AllRaw>();
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        project_hc(args, block);
        mega_sync::aic_wait<AllRaw, PIPE_FIX>();
        mega_sync::aic_wait_aiv0<Normalized>();
    } else {
        raw_panel<Bank::qa>(bank + id * Bank::qa, L1::qa);
        PtoSetWaitFlag<PIPE_MTE2, PIPE_MTE1>();
        stage_rhs<5120, 512, 64, L1::qa, 5120 * 64>();
        mega_sync::aic_wait_aiv0<Residual>();
        mega_sync::aic_wait_aiv0<Normalized>();
        Mat<16, 5120> x;
        ScaleA<5120> sx;
        load_activation_split_5120<L1::a, L1::sa, true>(
            x, sx, data<F8>(args, X), data<E8>(args, SX), block & 1, true);
        multiply<5120, 512, 64, L1::qa, 5120 * 64>();
        mega_sync::aic_signal_both<RawLocal, PIPE_MTE1>();
        Eight<64> live;
        TASSIGN(live, 0);
        if (id < 20) {
            ND<BF, 8, 64, 1280> dst(data<BF>(args, Q_PROJ) + id * 64);
            TSTORE(dst, live);
        } else {
            ND<BF, 8, 64, 512> dst(data<BF>(args, KV_PROJ) + (id - 20) * 64);
            TSTORE(dst, live);
        }
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        mega_sync::aic_signal<AllRaw>();
        mega_sync::aic_wait<AllRaw, PIPE_FIX>();
        if (norm_owner(block) || window_writer(block))
            set_intra_block(PIPE_FIX, AllRawLocal + 16);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
        raw_panel<103424>(qb, 0);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
        raw_panel<65536>(qb + 103424, 103424);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        PtoSetWaitFlag<PIPE_MTE2, PIPE_MTE1>();
    }
    stage_rhs<1280, 256, 128, L1::qb, 98304>();
    if (norm_owner(block)) {
        wait_intra_block(PIPE_FIX, NormReady + 16);
        mega_sync::aic_signal<AllNorm>();
    }
    mega_sync::aic_wait<AllNorm>();
    acquire<1280, Delivery::QRow, 1, L1::bx, L1::bx + 20480>(
        record(args, Delivery::Query, Delivery::QStride, block >> 2));
    if (!hc_owner(block)) wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
    multiply<1280, 256, 128, L1::qb, 98304, true>();
    if (hc_owner(block)) {
        Acc<128> full;
        Vec<float, 16, 128> receipt;
        TASSIGN(full, 0);
        TASSIGN(receipt, RotaryUb);
        TMOV<STPhase::Unspecified, decltype(receipt), Acc<128>, AccToVecMode::SingleModeVec0, ReluPreMode::NoRelu>(
            receipt, full);
        set_intra_block(PIPE_FIX, Projection);
    } else {
        Eight<128> q;
        TASSIGN(q, 0);
        ND<BF, 8, 128, 3584> dst(data<BF>(args, QUERY) + id * 128);
        TSTORE(dst, q);
    }
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
}

__aicore__ inline void prime_gate(Args args, int block) {
    const int layer = static_cast<int>(args[EPOCH]) / 2;
    auto bank = reuse_pair::weights(args.raw, WORKSPACE, layer);
    auto weight = reinterpret_cast<__gm__ BF*>(bank[reuse_pair::GateIndex]);
    NZMat<BF, 32, 5120> w(32);
    TASSIGN(w, reuse_pair::GateBase);
    ND<BF, 32, 5120> gm(weight + reuse_pair::panel_id(block) * 32 * 5120);
    TLOAD<TLoadL2Hint::NotAllocKeep>(w, gm);
}


#include "sparse.hpp"

__aicore__ inline void cube(InputRef f, int b) {
    const auto saved = get_ctrl();
    set_ctrl(sbitset0(saved, pto::MAD_MODE_BIT));
    if (f.source) set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    else front(f, b);
    sparse(f, b);
    set_ctrl(sbitset0(saved, pto::MAD_MODE_BIT));
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
    stage_rhs<4096, 1024, 32, L1::oa, L1::oa + 131072>();
    head_input<0>(f, b);
    head_input<1>(f, b);
    multiply<4096, 1024, 32, L1::oa, L1::oa + 131072, true>();
    Eight<64> pair;
    TASSIGN(pair, 0);
    UpperPipe pipe(nullptr, 0, 0);
    TPUSH<UpperPipe, Eight<64>, ONE>(pipe, pair);
    // No more O-A reads. Overlap the entire Gate load with V0 page
    // production and V1 assembly above the Gate bank.
    PtoSetWaitFlag<PIPE_MTE1, PIPE_MTE2>();
    if (reuse_pair::gate_owner(b)) prime_gate(f, b);
    PtoSetWaitFlag<PIPE_M, PIPE_MTE1>();
    stage_rhs<1024, 128, 160, 0, 163840>();
    PtoSetWaitFlag<PIPE_FIX, PIPE_M>();
    multiply<1024, 128, 160, 0, 163840, true>();
    Eight<160> out;
    TASSIGN(out, 0);
    ND<BF, 8, 160, 5120> stripe(hc_output(f) + output_tile(b) * 160);
    TSTORE(stripe, out);
    if (reuse_pair::gate_owner(b)) PtoSetWaitFlag<PIPE_MTE2, PIPE_MTE1>();
    set_ctrl(saved);
}
