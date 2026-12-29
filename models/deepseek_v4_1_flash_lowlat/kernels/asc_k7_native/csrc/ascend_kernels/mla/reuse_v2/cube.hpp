// Copyright (c) PyPTO Contributors.
#pragma once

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
    wait_intra_block(PIPE_MTE2, Encoded + Side * 16);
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
    TileLeft<F8, 16, 2048> a;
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
            // X[0:3072] has been extracted. Recycle the first 40 KiB,
            // then fill the contiguous K768+scales and K512 ranges in
            // the space left by the first three and five RHS reads.
            if (i == 2)
                set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
            if (i == 4)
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

__aicore__ inline void hc_shard(InputRef f, int b) {
    const auto ctrl = get_ctrl();
    set_ctrl(sbitset1(sbitset1(ctrl, 46), 47));
    NZMat<float, 16, 640> lhs(8);
    Transposed<float, 640, 32> rhs(24);
    HcAcc part(8);
    TASSIGN(lhs, L1::hx);
    TASSIGN(rhs, L1::hw);
    TASSIGN(part, 16384);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    dot_step<float, 640, 256>(lhs, rhs, part, 8, 0, true, 0);
    dot_step<float, 640, 256>(lhs, rhs, part, 8, 256, false, 1);
    dot_step<float, 640, 128>(lhs, rhs, part, 8, 512, false, 0);

    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    ND<float, 16, 24, 32> dst(at<float>(f, MIXES) + 512 * b);
    TSTORE(dst, part);
    set_ctrl(ctrl);
}

__aicore__ inline __gm__ F8 *output_panel(InputRef f, int b) {
    return at<F8>(f, WOA) + b * Bank::full;
}

__aicore__ inline void prime_pair(InputRef f, int b) {
    auto *w = at<F8>(f, WQB) + b * Bank::qb;
    raw_panel<Bank::qb>(w, L1::qb);
}

// Legal at the existing W2 lease handoff. Only immutable coefficients
// are installed here, all activation reads wait for H1.
__aicore__ inline void prime(InputRef f, int b) {
    if (!hc_owner(b))
        raw_panel<Bank::qa>(at<F8>(f, WQA) + panel(b) * Bank::qa, L1::qa);
    else
        prime_pair(f, b);
    load_hc_weight(at<float>(f, FUNCTION), b, L1::hw);
}

__aicore__ inline void ingress(InputRef f, int b, Stage s, bool carried) {
    const auto t = s.begin();
    const int id = panel(b);
    if (!carried)
        prime(f, b);
    if (!norm(b) && !update(b))
        ffts_cross_core_sync(PIPE_FIX, getFFTSMsg(0, Inputs));
    if (!hc_owner(b)) {
        PtoSetWaitFlag<PIPE_MTE2, PIPE_MTE1>();
        stage_rhs<5120, 512, 64, L1::qa, L1::qa + 327680>();
    }
    wait_flag_dev(PIPE_MTE2, SYNC_AIC_FLAG);
#if STREAM_HANDOFF
    if (carried)
        gather::signal_both<PIPE_MTE2>(Cached);
#endif
    if (!hc_owner(b)) {
        Mat<16, 5120> x;
        ScaleA<5120> sx;
        load_activation<5120, L1::a, L1::sa, 8>(x, sx, at<F8>(f, X), at<E8>(f, SX));
        multiply<5120, 512, 64, L1::qa, L1::qa + 327680>();
        Eight<64> live;
        TASSIGN(live, 0);
        if (id < 20) {
            ND<BF, 8, 64, 1280> dst(at<BF>(f, Q_PROJ) + id * 64);
            TSTORE(dst, live);
        } else {
            ND<BF, 8, 64, 512> dst(at<BF>(f, KV_PROJ) + (id - 20) * 64);
            TSTORE(dst, live);
        }
    }
    set_intra_block(PIPE_MTE1, InputFree);
    set_intra_block(PIPE_MTE1, ValueFree + 16);
    ffts_cross_core_sync(PIPE_FIX, getFFTSMsg(0, Rows));
    if (norm(b) || update(b)) {
        wait_flag_dev(PIPE_FIX, Rows);
        set_intra_block(PIPE_FIX, AllRows + 16);
    }
#if DSV41_PROFILE_MODE == 1
    set_flag(PIPE_FIX, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_FIX, PIPE_S, EVENT_ID7);
#endif
    s.end(t, kStageMlaFrontV7, 0xd0);
    const auto h = s.begin();
    if (norm(b) || update(b)) {
        wait_intra_block(PIPE_FIX, Update + 16);
        ffts_cross_core_sync(PIPE_FIX, getFFTSMsg(0, Inputs));
    }
    if (!hc_owner(b))
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
    load_hc_input(at<float>(f, RESIDUAL), b, L1::hx, EVENT_ID0);
    if (!hc_owner(b)) {
        auto *w = at<F8>(f, WQB) + b * Bank::qb;
        raw_panel<103424>(w, L1::qb);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
        raw_panel<65536>(w + 103424, L1::qb + 103424);
    }
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
    hc_shard(f, b);
    // The original 32 partials have one consumer per token. Release
    // those eight V1s without waiting for QK or normalized heads.
    ffts_cross_core_sync(PIPE_FIX, getFFTSMsg(0, Mixed));
    if (rotary(b)) {
        wait_flag_dev(PIPE_FIX, Mixed);
        set_intra_block(PIPE_FIX, CoeffInput + 16);
    }
    if (!norm(b) && !update(b))
        wait_flag_dev(PIPE_FIX, Rows);
    wait_flag_dev(PIPE_MTE2, Inputs);
    acquire<1280, Delivery::QRow, 1, L1::bx, L1::bx + 20480>(record(f, Delivery::Query, Delivery::QStride, b >> 2));
    set_intra_block(PIPE_MTE2, Cached);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
    static_assert(L1::qb == Bank::ob);
    raw_panel<Bank::ob - L1::split>(output_panel(f, b) + L1::split, L1::split);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
    multiply<1280, 256, 128, L1::qb, L1::qb + 98304>();
    Eight<128> q;
    TASSIGN(q, 0);
    if (hc_owner(b)) {
        // Every non-QA cluster owns a pair. The right half belongs to
        // the adjacent head. No unrotated column uses the vector path.
        Acc<128> full;
        Vec<float, 16, 128> receipt;
        TASSIGN(full, 0);
        TASSIGN(receipt, RotaryUb);
        TMOV<STPhase::Unspecified, decltype(receipt), Acc<128>, AccToVecMode::SingleModeVec0, ReluPreMode::NoRelu>(
            receipt, full);
        set_intra_block(PIPE_FIX, PairReady);
        wait_intra_block(PIPE_FIX, ToQuery);
    } else {
        ND<BF, 8, 128, 3584> dst(at<BF>(f, QUERY) + panel(b) * 128);
        TSTORE(dst, q);
    }
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    ffts_cross_core_sync(PIPE_FIX, getFFTSMsg(0, Queries));
    if (!rotary(b))
        wait_flag_dev(PIPE_FIX, Mixed);
    s.end(h, kStageMk1Gather, 0xd1);
}

#include "sparse.hpp"

__aicore__ inline void cube(InputRef f, int b, Stage s, bool carried, const __gm__ Frame *next) {
    ingress(f, b, s, carried);
    const auto a = s.begin();
    const bool local = oa_owner(b);
    const auto next_a = next && !hc_owner(b) ? at<F8>(*next, WQA) + panel(b) * Bank::qa : nullptr;
    sparse(f, b);
    s.end(a, kStageMk1Attend, 0xd2);
    set_ctrl(sbitset0(get_ctrl(), pto::MAD_MODE_BIT));
    const auto o = s.begin();
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
    stage_rhs<4096, 1024, 32, L1::oa, L1::oa + 131072>();
    head_input<0>(f, b);
    head_input<1>(f, b);
    if (next_a)
        raw_panel<524288 - L1::prime>(next_a + L1::prime - L1::qa, L1::prime);
    multiply<4096, 1024, 32, L1::oa, L1::oa + 131072, true>();
    Eight<64> pair;
    TASSIGN(pair, 0);
    UpperPipe pipe(nullptr, 0, 0);
    TPUSH<UpperPipe, Eight<64>, ONE>(pipe, pair);
    PtoSetWaitFlag<PIPE_M, PIPE_MTE1>();
    stage_rhs<1024, 128, 160, 0, 163840>();
    s.end(o, kStageMk1Back, 0xd3);
    const auto tail = s.begin();
    auto *wire =
        reinterpret_cast<__gm__ BF *>(target_hc80_wire(f.ring, s.trace.hc_base, s.layer, false)) + oa_tile(b) * 320;
    if (next_a) {
        PtoSetWaitFlag<PIPE_MTE1, PIPE_MTE2>();
        raw_panel<L1::prime - L1::qa>(next_a, L1::qa);
    }
    multiply<1024, 128, 160, 0, 163840, true>();
    Eight<160> out;
    TASSIGN(out, 0);
    ND<BF, 8, 160, 5120> stripe(wire + (local ? 0 : 160));
    TSTORE(stripe, out);
    if (next) {
        const auto p = s.begin();
        PtoSetWaitFlag<PIPE_MTE1, PIPE_MTE2>();
        if (hc_owner(b))
            prime_pair(*next, b);
        load_hc_weight(at<float>(*next, FUNCTION), b, L1::hw);
        if (next_a)
            s.end(p, kStageMlaFrontV7, 0xda);
    }
    PtoSetWaitFlag<PIPE_FIX, PIPE_S>();
    dsb(DSB_DDR);
    publish_target_tile(f.ready, b, target_hc_generation(s.trace.hc_base, s.layer, false));
    s.end(tail, kStageMk1Back, 0xd4);
}
