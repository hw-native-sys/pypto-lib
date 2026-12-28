// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

#ifdef __DAV_CUBE__
namespace dsv41_k7::draft::reuse_mla {
template <int Rows, int Base, int Offset>
__aicore__ inline void load_qb_slice(Args args, int col)
{
    Mat<Rows, 128> panel;
    TASSIGN(panel, Base);
    using NZ = GlobalTensor<F8, Shape<1, 4, Rows / 16, 16, 32>,
                            pto::Stride<1280 * 4096, 1280 * 32, 512, 32, 1>, Layout::NZ>;
    NZ src(data<F8>(args, WQB) + col * 1280 + Offset * 32);
    TLOAD<TLoadL2Hint::NotAllocKeep>(panel, src);
}

__aicore__ inline void prime_qa(Args args, int block)
{
    const int id = panel(block);
    auto* w = data<F8>(args, id < 20 ? WQA : WKV) + (id < 20 ? id : id - 20) * QaBytes;
    raw_panel<QaBytes>(w, 0);
    ScaleB<5120, 64> sw;
    TASSIGN(sw, QaBytes);
    Scale<160, 64, Layout::MX_B_NN> src(data<E8>(args, id < 20 ? SQA : SKV) + (id < 20 ? id : id - 20) * 10240);
    TLOAD<TLoadL2Hint::NotAllocKeep>(sw, src);
}

// The scales retain the full K1280 pitch even though the payload is
// divided into K512 and K768 slabs at different L1 addresses.
__aicore__ inline void stage_qb()
{
    Mat<512, 128> w;
    ScaleB<1280, 128> sw;
    TASSIGN(w, 0);
    TASSIGN(sw, QbCodes);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        Tile<TileType::Right, F8, 256, 128, BLayout::RowMajor, 256, 128, SLayout::ColMajor, 512> b;
        Tile<TileType::ScaleRight, E8, 8, 128, BLayout::ColMajor, 8, 128, SLayout::ColMajor, 32> sb;
        TASSIGN(b, i * 32768);
        TASSIGN(sb, i * 2048);
        TExtractToB<decltype(b), decltype(w), true, false>(b.data(), w.data(), i * 256, 0);
        TEXTRACT(sb, sw, i * 8, 0);
    }
}

__aicore__ inline void load_qb_body(Args args, int col)
{
    load_qb_slice<512, 0, 0>(args, col);
    ScaleB<1280, 128> scales;
    TASSIGN(scales, QbCodes);
    Scale<40, 128, Layout::MX_B_NN> src(data<E8>(args, SQB) + col * 40);
    TLOAD<TLoadL2Hint::NotAllocKeep>(scales, src);
}

// Suffix transfers coexist with both the QA activation and HC priming.
// NZ interleaves K within each N32 slab. Retire all QA readers before
// loading the first 512 rows into the reclaimed low address range.
__aicore__ __attribute__((noinline, minsize)) void prime(Args args, int block)
{
    if (hc_owner(block)) preload_hc<0, 4>(args, block >> 3);
    else prime_qa(args, block);
    load_qb_slice<768, QbSuffix, 512>(args, qb_column(block));
}
static_assert(HC_WEIGHT_BASE + 4 * HC_WEIGHT_BYTES <= QbSuffix);

__aicore__ inline void project_hc(Args args, int owner)
{
    draft_group::hc_project(data<float>(args, args.layer ? RESIDUAL : X_HC_IN), data<float>(args, FUNCTION),
                            data<float>(args, MIXES), owner, 7);
}

template <int FullK, int K, int N>
__aicore__ inline void project_mx(Mat<16, FullK>& x, ScaleA<FullK>& sx, Mat<FullK, N>& w,
                                  ScaleB<FullK, N>& sw, Acc<N>& acc)
{
    constexpr int A_BYTES = 16 * K;
    constexpr int B_BYTES = K * N;
    constexpr int Banks = 2;
    TASSIGN(acc, 0);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
#pragma clang loop unroll(disable)
    for (int step = 0; step < FullK / K; ++step) {
        const int bank = step % Banks;
        const auto flag = static_cast<event_t>(bank);
        Tile<TileType::Left, F8, 16, K, BLayout::ColMajor, 16, K, SLayout::RowMajor, 512> a;
        Tile<TileType::Right, F8, K, N, BLayout::RowMajor, K, N, SLayout::ColMajor, 512> b;
        Tile<TileType::ScaleLeft, E8, 16, K / 32, BLayout::RowMajor, 16, K / 32, SLayout::RowMajor, 32> sa;
        Tile<TileType::ScaleRight, E8, K / 32, N, BLayout::ColMajor, K / 32, N, SLayout::ColMajor, 32> sb;
        const int left = bank * A_BYTES;
        TASSIGN(a, left);
        TASSIGN(b, bank * B_BYTES);
        TASSIGN(sa, left / 16);
        TASSIGN(sb, bank * (B_BYTES / 16));
        if (step >= Banks) wait_flag(PIPE_M, PIPE_MTE1, flag);
        TEXTRACT(a, x, 0, step * K);
        TEXTRACT(sa, sx, 0, step * (K / 32));
        if (step >= Banks) {
            if constexpr (FullK == 1280) {
                Mat<768, 128> suffix;
                TASSIGN(suffix, QbSuffix);
                TExtractToB<decltype(b), decltype(suffix), true, false>(b.data(), suffix.data(), (step - 2) * K, 0);
            } else {
                TExtractToB<decltype(b), Mat<FullK, N>, true, false>(b.data(), w.data(), step * K, 0);
            }
            TEXTRACT(sb, sw, step * (K / 32), 0);
        }
        if constexpr (FullK == 5120)
            if (step == FullK / K - 1) set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
        set_flag(PIPE_MTE1, PIPE_M, flag);
        wait_flag(PIPE_MTE1, PIPE_M, flag);
        if (step == 0) TMATMUL_MX(acc, a, sa, b, sb);
        else TMATMUL_MX(acc, acc, a, sa, b, sb);
        if (step + Banks < FullK / K) set_flag(PIPE_M, PIPE_MTE1, flag);
    }
    set_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(LocalContract::Events::k0));
    wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(LocalContract::Events::k0));
}
template <int K, int Base, int ScaleBase>
__aicore__ inline void load_act_8(Mat<16, K>& a, ScaleA<K>& sa, __gm__ F8* x, __gm__ E8* scales, int layer)
{
    TASSIGN(a, Base);
    TASSIGN(sa, ScaleBase);
    Tile<TileType::Mat, F8, 16, K, BLayout::ColMajor, 8, K, SLayout::RowMajor, 512> live;
    TASSIGN(live, Base);
    ND<F8, 8, K> gx(x);
    TLOAD(live, gx);
    if constexpr (K == 5120) {
#ifndef DSPARK_BOUND_EMBED
        if (layer == 0) {
            Scale<16, 160, Layout::MX_A_ZZ> source(scales);
            TLOAD(sa, source);
        } else
#endif
        {
            mega_sync::load_hc_row_scales<ScaleBase>(scales);
        }
    } else {
        static_assert(K == 1280);
        // 8 rows x 20 live exponent pairs within the existing 640 B view.
        constexpr uint64_t pairs = K / 64;
        set_mte2_nz_para((pairs << 48) | (pairs << 32) | (1ULL << 16) | 1);
        A5LoadOp<>::template TLoadCubeInstr<Layout::DN>(
            reinterpret_cast<__cbuf__ uint16_t*>(ScaleBase),
            reinterpret_cast<__gm__ uint16_t*>(scales), 64, pairs, 8, 512);
    }
    set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k0));
}

template <int FullK, int K, int N, int Base>
__aicore__ inline void project_qkv_panel(Args args, Field input, Field scales, int block)
{
    Mat<FullK, N> w;
    ScaleB<FullK, N> sw;
    TASSIGN(w, 0);
    TASSIGN(sw, FullK == 1280 ? QbCodes : FullK * N);
    Mat<16, FullK> x;
    ScaleA<FullK> sx;
    load_act_8<FullK, Base, Base + 16 * FullK>(x, sx, data<F8>(args, input), data<E8>(args, scales), args.layer);
    Acc<N> acc;
    project_mx<FullK, K, N>(x, sx, w, sw, acc);
    using LiveAcc = Tile<TileType::Acc, float, 16, N, BLayout::ColMajor, 8, N, SLayout::RowMajor, 1024>;
    LiveAcc live;
    TASSIGN(live, 0);
    if constexpr (FullK == 5120) {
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
        if constexpr (N == 128) {
            if (col % 512 == 384) {
                QBPipe pipe(nullptr, QueryPipeUb, 0);
                TPUSH<QBPipe, LiveAcc, ONE>(pipe, live);
                return;
            }
        }
        ND<BF, 8, N, 4096> out(data<BF>(args, QUERY) + col);
        TSTORE(out, live);
    }
}

__aicore__ inline void run_cube(Args args, int block)
{
    const auto saved = get_ctrl();
    set_ctrl(sbitset0(saved, pto::MAD_MODE_BIT));

    // Four HC owners run alongside 28 QA and KV panels.
    if (!args.layer) prime(args, block);
    const bool has_norm_v0 = norm_owner_v0(block);
    const bool has_norm_v1 = norm_owner_v1(block);
    if (!has_norm_v0 && !has_norm_v1) ffts_cross_core_sync(PIPE_FIX, getFFTSMsg(0, AllNorm));
    if (!hc_owner(block)) {
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k2));
        wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k2));
        stage_rhs_nz<5120, 512, 64, 0, QaBytes>();
    }
    wait_intra_block(PIPE_MTE2, hc640::OperandReady);

    if (hc_owner(block)) {
        ffts_cross_core_sync(PIPE_FIX, getFFTSMsg(0, AllRaw));
        project_hc(args, block >> 3);
        ffts_cross_core_sync(PIPE_FIX, getFFTSMsg(0, HcProjDone));
        set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k2));
        wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k2));
        set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(LocalContract::Events::k3));
        wait_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(LocalContract::Events::k3));
        set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(LocalContract::Events::k3));
        wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(LocalContract::Events::k3));
        wait_flag_dev(PIPE_FIX, AllRaw);
        // The four HC owners join the QB wave.
        load_qb_body(args, qb_column(block));
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k2));
        wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k2));
        stage_qb();
    } else {
        ffts_cross_core_sync(PIPE_FIX, getFFTSMsg(0, HcProjDone));
        project_qkv_panel<5120, 512, 64, QKV_X_BASE>(args, X, SX, block);
        set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k2));
        ffts_cross_core_sync(PIPE_FIX, getFFTSMsg(0, AllRaw));
        wait_flag_dev(PIPE_FIX, AllRaw);
        if (has_norm_v0) set_intra_block(PIPE_FIX, RawLocal);
        if (has_norm_v1 || window_writer(block)) set_intra_block(PIPE_FIX, RawLocal + 16);
        // Every QA/KV MTE1 reader has retired. The next QB panel can
        // coexist with both window writers until the query join.
        if (window_owner(block)) mega_sync::aic_signal_both<WindowFree, PIPE_MTE1>();

        // Preload the remaining QB weights during QNorm and KV publication.
        wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(LocalContract::Events::k3));
        load_qb_body(args, qb_column(block));
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k2));
        wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k2));
        wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k2));
        stage_qb();
    }

    if (has_norm_v0) wait_intra_block(PIPE_FIX, NormReady);
    if (has_norm_v1) wait_intra_block(PIPE_FIX, NormReady + 16);
    if (has_norm_v0 || has_norm_v1) ffts_cross_core_sync(PIPE_FIX, getFFTSMsg(0, AllNorm));
    wait_flag_dev(PIPE_MTE2, AllNorm);

    // Start Sinkhorn on c8..11 V1 while the Cubes project QB.
    wait_flag_dev(PIPE_FIX, HcProjDone);
    if (coeff_owner(block)) set_intra_block(PIPE_FIX, HcProjReady + 16);

    // Pre-arrive on the opposite quorum before the QB FIX path can
    // stall on the C2V reader. Both are consumed by every Cube once.
    if (is_rope_tail(block)) ffts_cross_core_sync(PIPE_FIX, getFFTSMsg(0, QueryPrefix));
    else ffts_cross_core_sync(PIPE_FIX, getFFTSMsg(0, AllQueries));

    // Project all 32 N128 QB panels.
    project_qkv_panel<1280, 256, 128, QB_X_BASE>(args, QB_X, QB_SX, block);
    set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k2));
    wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k2));
    set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(LocalContract::Events::k3));
    wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(LocalContract::Events::k3));

    if (is_rope_tail(block)) {
        wait_intra_block(PIPE_FIX, QueryReady);
        ffts_cross_core_sync(PIPE_FIX, getFFTSMsg(0, AllQueries));
    } else {
        ffts_cross_core_sync(PIPE_FIX, getFFTSMsg(0, QueryPrefix));
    }

    // The seven window owners consume QueryPrefix on MTE2 after
    // loading WOB. Other owners retire it once on FIX.
    if (!window_owner(block)) wait_flag_dev(PIPE_FIX, QueryPrefix);
    set_ctrl(saved);
    fast::project_output<QueryPrefix, AllQueries, WindowKvReady>(args, block);
}
}  // namespace dsv41_k7::draft::reuse_mla
#endif
