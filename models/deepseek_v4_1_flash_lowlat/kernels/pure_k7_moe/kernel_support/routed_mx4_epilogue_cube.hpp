// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// M5 split: Routed MX4 Cube W13/W2 path.
#pragma once
#if defined(__DAV_CUBE__)

template <int N, int Stages, int KStep>
__aicore__ inline void aic_w13_panel(
    __gm__ E8* s13_base, int expert, int col, bool has_more_jobs, uint64_t res_ub, int res_slot_bytes
) {
    constexpr int KGroups = D / MX_GROUP; // 160
    constexpr int Steps = D / KStep;      // 40 (K128) or 20 (K256)
    constexpr int Subs = KStep / W13_K64; // 2 or 4
    constexpr int WeightSlotBytes = KStep * N;

    using MatX = Tile<TileType::Mat, F8, T_PAD, D, BLayout::ColMajor, T_PAD, D, SLayout::RowMajor, 512>;
    using MatSX = Tile<TileType::Mat, E8, T_PAD, KGroups, BLayout::RowMajor, T_PAD, KGroups, SLayout::RowMajor, 32>;
    using MatSB = Tile<TileType::Mat, E8, KGroups, N, BLayout::ColMajor, KGroups, N, SLayout::ColMajor, 32>;
    using MatW = Tile<TileType::Mat, F8, KStep, N, BLayout::ColMajor, KStep, N, SLayout::RowMajor, 512>;
    using LeftA = Tile<TileType::Left, F8, T_PAD, W13_K64, BLayout::ColMajor, T_PAD, W13_K64, SLayout::RowMajor, 512>;
    using ScaleA = Tile<TileType::ScaleLeft, E8, T_PAD, 2, BLayout::RowMajor, T_PAD, 2, SLayout::RowMajor, 32>;
    using RightB = Tile<TileType::Right, F8, W13_K64, N, BLayout::RowMajor, W13_K64, N, SLayout::ColMajor, 512>;
    using ScaleB = Tile<TileType::ScaleRight, E8, 2, N, BLayout::ColMajor, 2, N, SLayout::ColMajor, 32>;
    using AccT = Tile<TileType::Acc, float, T_PAD, N, BLayout::ColMajor, T_PAD, N, SLayout::RowMajor, 1024>;

    MatX mat_x; TASSIGN(mat_x, W13_L1_X);
    MatSX mat_sx; TASSIGN(mat_sx, W13_L1_SX);
    MatSB mat_sg; TASSIGN(mat_sg, W13_L1_SG);
    MatSB mat_su; TASSIGN(mat_su, W13_L1_SU);

    // Load gate + up MX_B_NN scales for this expert & panel
    using GmSB = GlobalTensor<E8, TileShape2D<E8, KGroups, N, pto::Layout::MX_B_NN>,
                              BaseShape2D<E8, KGroups, N, pto::Layout::MX_B_NN>, pto::Layout::MX_B_NN>;
    GmSB gm_sg(s13_base + (int64_t)expert * S13_EXPERT_STRIDE + (int64_t)col * KGroups);
    GmSB gm_su(s13_base + (int64_t)expert * S13_EXPERT_STRIDE + (int64_t)(W2_K + col) * KGroups);
    TLOAD<TLoadL2Hint::NotAllocDrop>(mat_sg, gm_sg);
    TLOAD<TLoadL2Hint::NotAllocDrop>(mat_su, gm_su);
    set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k4));

    AccT gate_acc; TASSIGN(gate_acc, W13_L0C_GATE);
    AccT up_acc;   TASSIGN(up_acc, W13_L0C_UP);

    // A5 MMAD_MX derives each scale address from its operand address.
    // Use the same derivation for TEXTRACT into each L0A/L0B bank.
    set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k0));
    set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k1));
    set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k2));
    set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k3));

    wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k4));

    for (int step = 0; step < Steps; ++step) {
        const int stage = step % Stages;
        for (int sub = 0; sub < Subs; ++sub) {
            const int local_k = sub * W13_K64;
            const int k = step * KStep + local_k;
            const int sk = k / MX_GROUP;
            const int l_bank = sub & 1;
            const event_t ev_l = static_cast<event_t>(l_bank);

            LeftA a_tile;  TASSIGN(a_tile, l_bank * 1024);
            ScaleA sa_tile; TASSIGN(sa_tile, GetScaleAddr(a_tile.data()));
            wait_flag(PIPE_M, PIPE_MTE1, ev_l);
            TEXTRACT(a_tile, mat_x, 0, k);
            TEXTRACT(sa_tile, mat_sx, 0, sk);

            // Lane 0 (gate)
            {
                if (sub == 0) wait_intra_block(PIPE_MTE1, W13_READY + stage);
                MatW w_l1; TASSIGN(w_l1, W13_L1_WEIGHT_BASE + (uint64_t)stage * WeightSlotBytes);
                RightB b_tile; TASSIGN(b_tile, 0);
                ScaleB sb_tile; TASSIGN(sb_tile, GetScaleAddr(b_tile.data()));
                wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k2));
                TEXTRACT(b_tile, w_l1, local_k, 0);
                if (sub == Subs - 1) set_intra_block(PIPE_MTE1, W13_FREE + stage);
                TEXTRACT(sb_tile, mat_sg, sk, 0);
                set_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(LocalContract::Events::k2));
                wait_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(LocalContract::Events::k2));
                if (k == 0) TMATMUL_MX(gate_acc, a_tile, sa_tile, b_tile, sb_tile);
                else        TMATMUL_MX(gate_acc, gate_acc, a_tile, sa_tile, b_tile, sb_tile);
                set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k2));
            }
            // Lane 1 (up)
            {
                if (sub == 0) wait_intra_block(PIPE_MTE1, W13_READY + LANE_OFF + stage);
                MatW w_l1; TASSIGN(w_l1, W13_L1_WEIGHT_BASE + (uint64_t)(Stages + stage) * WeightSlotBytes);
                RightB b_tile; TASSIGN(b_tile, 20480);
                ScaleB sb_tile; TASSIGN(sb_tile, GetScaleAddr(b_tile.data()));
                wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k3));
                TEXTRACT(b_tile, w_l1, local_k, 0);
                if (sub == Subs - 1) set_intra_block(PIPE_MTE1, W13_FREE + LANE_OFF + stage);
                TEXTRACT(sb_tile, mat_su, sk, 0);
                set_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(LocalContract::Events::k3));
                wait_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(LocalContract::Events::k3));
                if (k == 0) TMATMUL_MX(up_acc, a_tile, sa_tile, b_tile, sb_tile);
                else        TMATMUL_MX(up_acc, up_acc, a_tile, sa_tile, b_tile, sb_tile);
                set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k3));
                set_flag(PIPE_M, PIPE_MTE1, ev_l);
            }
        }
    }

    wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k0));
    wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k1));
    wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k2));
    wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k3));

    set_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(LocalContract::Events::k0));
    wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(LocalContract::Events::k0));
    if constexpr (N == W13_N256) {
        using VecHalf = Tile<TileType::Vec, float, T_PAD, 128, BLayout::RowMajor, T_PAD, 128, SLayout::NoneBox, 512>;
        VecHalf g0; TASSIGN(g0, res_ub);
        VecHalf u0; TASSIGN(u0, res_ub + (uint64_t)res_slot_bytes);
        TEXTRACT<VecHalf, AccT, AccToVecMode::SingleModeVec0>(g0, gate_acc, 0, 0);
        TEXTRACT<VecHalf, AccT, AccToVecMode::SingleModeVec1>(g0, gate_acc, 0, 128);
        TEXTRACT<VecHalf, AccT, AccToVecMode::SingleModeVec0>(u0, up_acc, 0, 0);
        TEXTRACT<VecHalf, AccT, AccToVecMode::SingleModeVec1>(u0, up_acc, 0, 128);
    } else {
        // N320: AIV0 gets [16, 128] (cols 0..127), AIV1 gets [16, 192] (cols 128..319) in ONE FIX!
        using Vec0 = Tile<TileType::Vec, float, T_PAD, 128, BLayout::RowMajor, T_PAD, 128, SLayout::NoneBox, 512>;
        using Vec1 = Tile<TileType::Vec, float, T_PAD, 192, BLayout::RowMajor, T_PAD, 192, SLayout::NoneBox, 512>;
        Vec0 g0; TASSIGN(g0, res_ub);
        Vec0 u0; TASSIGN(u0, res_ub + (uint64_t)res_slot_bytes);
        Vec1 g1; TASSIGN(g1, res_ub);
        Vec1 u1; TASSIGN(u1, res_ub + (uint64_t)res_slot_bytes);
        TEXTRACT<Vec0, AccT, AccToVecMode::SingleModeVec0>(g0, gate_acc, 0, 0);
        TEXTRACT<Vec1, AccT, AccToVecMode::SingleModeVec1>(g1, gate_acc, 0, 128);
        TEXTRACT<Vec0, AccT, AccToVecMode::SingleModeVec0>(u0, up_acc, 0, 0);
        TEXTRACT<Vec1, AccT, AccToVecMode::SingleModeVec1>(u1, up_acc, 0, 128);
    }
    set_intra_block(PIPE_FIX, W13_RES_READY);
    set_intra_block(PIPE_FIX, W13_RES_READY + LANE_OFF);
    if (has_more_jobs) {
        wait_intra_block(PIPE_FIX, W13_RES_FREE);
        wait_intra_block(PIPE_FIX, W13_RES_FREE + LANE_OFF);
    }
    set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(LocalContract::Events::k4));
    wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(LocalContract::Events::k4));
}

template <typename Prefetch>
__aicore__ inline void aic_compute_shared_w2_with_prefetch(__gm__ int64_t* args, int w2_col, Prefetch prefetch) {
    constexpr int G = SHARED_W2_K / MX_GROUP; // 10
    using MatX = Tile<TileType::Mat, F8, T_PAD, SHARED_W2_K, BLayout::ColMajor, T_PAD, SHARED_W2_K, SLayout::RowMajor, 512>;
    using MatSX = Tile<TileType::Mat, E8, T_PAD, G, BLayout::RowMajor, T_PAD, G, SLayout::RowMajor, 32>;
    using MatW = Tile<TileType::Mat, F8, SHARED_W2_K, W2_N, BLayout::ColMajor, SHARED_W2_K, W2_N, SLayout::RowMajor, 512>;
    using MatSW = Tile<TileType::Mat, E8, G, W2_N, BLayout::ColMajor, G, W2_N, SLayout::ColMajor, 32>;
    using LeftA = Tile<TileType::Left, F8, T_PAD, 64, BLayout::ColMajor, T_PAD, 64, SLayout::RowMajor, 512>;
    using ScaleA = Tile<TileType::ScaleLeft, E8, T_PAD, 2, BLayout::RowMajor, T_PAD, 2, SLayout::RowMajor, 32>;
    using RightB = Tile<TileType::Right, F8, 64, W2_N, BLayout::RowMajor, 64, W2_N, SLayout::ColMajor, 512>;
    using ScaleB = Tile<TileType::ScaleRight, E8, 2, W2_N, BLayout::ColMajor, 2, W2_N, SLayout::ColMajor, 32>;
    using AccT = Tile<TileType::Acc, float, T_PAD, W2_N, BLayout::ColMajor, T_PAD, W2_N, SLayout::RowMajor, 1024>;

    MatX mx;  TASSIGN(mx, SW2_L1_X);
    MatSX msx; TASSIGN(msx, SW2_L1_SX);
    MatW mw;  TASSIGN(mw, SW2_L1_W);
    MatSW msw; TASSIGN(msw, SW2_L1_SW);

    GlobalTensor<F8, pto::Shape<1, 1, 1, T_PAD, SHARED_W2_K>, pto::Stride<5120, 5120, 5120, SHARED_W2_K, 1>, pto::Layout::ND>
        gx(ptr_of<F8>(args, ARG_SHARED_X));
    GlobalTensor<E8, TileShape2D<E8, T_PAD, G, pto::Layout::MX_A_ZZ>, BaseShape2D<E8, T_PAD, G, pto::Layout::MX_A_ZZ>, pto::Layout::MX_A_ZZ>
        gsx(ptr_of<E8>(args, ARG_SHARED_SX));
    GlobalTensor<F8, pto::Shape<1, 5, 20, 16, 32>, pto::Stride<1638400, 10240, 512, 32, 1>, pto::Layout::NZ>
        gw(ptr_of<F8>(args, ARG_SHARED_W) + (int64_t)w2_col * SHARED_W2_K);
    GlobalTensor<E8, TileShape2D<E8, G, W2_N, pto::Layout::MX_B_NN>, BaseShape2D<E8, G, W2_N, pto::Layout::MX_B_NN>, pto::Layout::MX_B_NN>
        gsw(ptr_of<E8>(args, ARG_SHARED_SW) + (int64_t)w2_col * G);

    TLOAD(mx, gx);
    TLOAD(msx, gsx);
    TLOAD<TLoadL2Hint::NotAllocKeep>(mw, gw);
    TLOAD<TLoadL2Hint::NotAllocKeep>(msw, gsw);
    set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k0));
    prefetch();
    wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k0));

    AccT acc; TASSIGN(acc, SW2_L0C_ACC);
    set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k0));
    set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k1));
    for (int step = 0; step < 5; ++step) {
        const int bank = step & 1;
        const event_t ev = static_cast<event_t>(bank);
        LeftA a;  TASSIGN(a, bank * 1024);
        ScaleA sa; TASSIGN(sa, GetScaleAddr(a.data()));
        RightB b; TASSIGN(b, bank * 10240);
        ScaleB sb; TASSIGN(sb, GetScaleAddr(b.data()));
        wait_flag(PIPE_M, PIPE_MTE1, ev);
        TEXTRACT(a, mx, 0, step * 64);
        TEXTRACT(sa, msx, 0, step * 2);
        TEXTRACT(b, mw, step * 64, 0);
        TEXTRACT(sb, msw, step * 2, 0);
        set_flag(PIPE_MTE1, PIPE_M, ev);
        wait_flag(PIPE_MTE1, PIPE_M, ev);
        if (step == 0) TMATMUL_MX(acc, a, sa, b, sb);
        else           TMATMUL_MX(acc, acc, a, sa, b, sb);
        set_flag(PIPE_M, PIPE_MTE1, ev);
    }
    wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k0));
    wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k1));
}

__aicore__ inline void aic_compute_shared_w2_preloaded(__gm__ int64_t* args, int w2_col) {
    aic_compute_shared_w2_with_prefetch(args, w2_col, []() __aicore__ {});
}

__aicore__ inline void aic_load_w2_sb(__gm__ E8* s2_base, int expert, int w2_col, int bank) {
    constexpr int G = W2_K / MX_GROUP; // 72
    using MatSB = Tile<TileType::Mat, E8, G, W2_N, BLayout::ColMajor, G, W2_N, SLayout::ColMajor, 32>;
    MatSB sb; TASSIGN(sb, W2_L1_SB_BASE + (uint64_t)bank * 11520);
    GlobalTensor<E8, TileShape2D<E8, G, W2_N, pto::Layout::MX_B_NN>, BaseShape2D<E8, G, W2_N, pto::Layout::MX_B_NN>, pto::Layout::MX_B_NN>
        gsb(s2_base + (int64_t)expert * S2_EXPERT_STRIDE + (int64_t)w2_col * G);
    TLOAD<TLoadL2Hint::NotAllocDrop>(sb, gsb);
}

__aicore__ inline void aic_load_w2_act(__gm__ F8* payload_base, __gm__ E8* backing_base, int slot, int bank) {
    constexpr int G = W2_K / MX_GROUP; // 72
    using MatA = Tile<TileType::Mat, F8, T_PAD, W2_K, BLayout::ColMajor, T_PAD, W2_K, SLayout::RowMajor, 512>;
    using MatSA = Tile<TileType::Mat, E8, T_PAD, G, BLayout::RowMajor, T_PAD, G, SLayout::RowMajor, 32>;
    MatA ma;  TASSIGN(ma, W2_L1_A_BASE + (uint64_t)bank * 36864);
    MatSA msa; TASSIGN(msa, W2_L1_SA_BASE + (uint64_t)bank * 1152);
    GlobalTensor<F8, pto::Shape<1, 1, 1, T_PAD, W2_K>, pto::Stride<36864, 36864, 36864, W2_K, 1>, pto::Layout::ND>
        ga(payload_base + (int64_t)slot * T_PAD * W2_K);
    GlobalTensor<E8, TileShape2D<E8, T_PAD, G, pto::Layout::MX_A_ZZ>, BaseShape2D<E8, T_PAD, G, pto::Layout::MX_A_ZZ>, pto::Layout::MX_A_ZZ>
        gsa(backing_base + (int64_t)slot * T_PAD * G);
    TLOAD(ma, ga);
    TLOAD(msa, gsa);
}

template <bool KPair>
__aicore__ inline void run_aic(__gm__ int64_t* args) {
    dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
    set_intra_block(PIPE_MTE1, CUBE_INIT);
    set_intra_block(PIPE_MTE1, CUBE_INIT + LANE_OFF);

    const int block = get_block_idx(args);
    const int workers = get_block_num(args);
    const int used = ptr_of<int32_t>(args, ARG_COUNT)[0];
    __gm__ int32_t* ids = ptr_of<int32_t>(args, ARG_IDS);
    int panels = 9, large_panels = 0;
    panel_geometry(used, panels, large_panels);
    const int total_jobs = used * panels;

    // Phase 1: W13 on active clusters
    if (block < total_jobs) {
        constexpr int KGroups = D / MX_GROUP;
        using MatX = Tile<TileType::Mat, F8, T_PAD, D, BLayout::ColMajor, T_PAD, D, SLayout::RowMajor, 512>;
        using MatSX = Tile<TileType::Mat, E8, T_PAD, KGroups, BLayout::RowMajor, T_PAD, KGroups, SLayout::RowMajor, 32>;
        MatX mx;  TASSIGN(mx, W13_L1_X);
        MatSX msx; TASSIGN(msx, W13_L1_SX);
        GlobalTensor<F8, pto::Shape<1, 1, 1, T_PAD, D>, pto::Stride<81920, 81920, 81920, D, 1>, pto::Layout::ND>
            gx(ptr_of<F8>(args, ARG_X));
        GlobalTensor<E8, TileShape2D<E8, T_PAD, KGroups, pto::Layout::MX_A_ZZ>,
                     BaseShape2D<E8, T_PAD, KGroups, pto::Layout::MX_A_ZZ>, pto::Layout::MX_A_ZZ>
            gsx(ptr_of<E8>(args, ARG_SX));
        TLOAD(mx, gx);
        TLOAD(msx, gsx);
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k5));
        wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k5));

        __gm__ E8* s13_base = ptr_of<E8>(args, ARG_S13);
        for (int job = block; job < total_jobs; job += workers) {
            const int slot = job / panels;
            const int panel = job % panels;
            const int expert = ids[slot];
            const bool more = (job + workers) < total_jobs;
            if (panel < large_panels) {
                aic_w13_panel<W13_N320, 4, W13_K128>(s13_base, expert, panel * W13_N320, more, W13_RES_K128_UB, 12288);
            } else {
                const int col = large_panels * W13_N320 + (panel - large_panels) * W13_N256;
                if constexpr (KPair) {
                    aic_w13_panel<W13_N256, 2, W13_K256>(s13_base, expert, col, more, W13_RES_K256_UB, 8192);
                } else {
                    aic_w13_panel<W13_N256, 4, W13_K128>(s13_base, expert, col, more, W13_RES_K128_UB, 12288);
                }
            }
        }
    }

    // Phase 1.5: W13 L1 is 100% dead! Compute shared_w2 into L0C + preload W2 slot0 NN BEFORE SYNCALL<Mix>!
    pipe_barrier(PIPE_ALL);
    const int w2_col = block * W2_N;
    aic_compute_shared_w2_preloaded(args, w2_col);
    __gm__ E8* s2_base = ptr_of<E8>(args, ARG_S2);
    if (used > 0) {
        aic_load_w2_sb(s2_base, ids[0], w2_col, 0);
    }
    pipe_barrier(PIPE_ALL);
    SYNCALL<SyncCoreType::Mix>();

    // Phase 2: W2 (1 panel per cluster, shared_acc ALREADY in L0C, slot0 NN ALREADY in L1!)
    using AccW2 = Tile<TileType::Acc, float, T_PAD, W2_N, BLayout::ColMajor, T_PAD, W2_N, SLayout::RowMajor, 1024>;
    using VecW2 = Tile<TileType::Vec, float, HALF_M, W2_N, BLayout::RowMajor, HALF_M, W2_N, SLayout::NoneBox, 512>;

    AccW2 shared_acc; TASSIGN(shared_acc, SW2_L0C_ACC);
    VecW2 ub_shared;  TASSIGN(ub_shared, W2_PARTIALS_UB);
    TMOV<VecW2, AccW2, AccToVecMode::DualModeSplitM, ReluPreMode::NoRelu>(ub_shared, shared_acc);
    set_intra_block(PIPE_FIX, W2_RES_SHARED);
    set_intra_block(PIPE_FIX, W2_RES_SHARED + LANE_OFF);

    if (used == 0) {
        wait_intra_block(PIPE_FIX, W2_RES_FREE);
        wait_intra_block(PIPE_FIX, W2_RES_FREE + LANE_OFF);
        pipe_barrier(PIPE_ALL);
        return;
    }

    __gm__ F8* payload_base = ptr_of<F8>(args, ARG_PAYLOAD);
    __gm__ E8* backing_base = ptr_of<E8>(args, ARG_BACKING);
    constexpr int G2 = W2_K / MX_GROUP; // 72

    using MatA = Tile<TileType::Mat, F8, T_PAD, W2_K, BLayout::ColMajor, T_PAD, W2_K, SLayout::RowMajor, 512>;
    using MatSA = Tile<TileType::Mat, E8, T_PAD, G2, BLayout::RowMajor, T_PAD, G2, SLayout::RowMajor, 32>;
    using MatSB = Tile<TileType::Mat, E8, G2, W2_N, BLayout::ColMajor, G2, W2_N, SLayout::ColMajor, 32>;
    using MatWZN = Tile<TileType::Mat, F8, W2_PACKET, W2_N, BLayout::RowMajor, W2_PACKET, W2_N, SLayout::ColMajor, 512>;
    using LeftW2 = Tile<TileType::Left, F8, T_PAD, W2_PACKET, BLayout::ColMajor, T_PAD, W2_PACKET, SLayout::RowMajor, 512>;
    using ScaleAW2 = Tile<TileType::ScaleLeft, E8, T_PAD, 8, BLayout::RowMajor, T_PAD, 8, SLayout::RowMajor, 32>;
    using RightW2 = Tile<TileType::Right, F8, W2_PACKET, W2_N, BLayout::RowMajor, W2_PACKET, W2_N, SLayout::ColMajor, 512>;
    using ScaleBW2 = Tile<TileType::ScaleRight, E8, 8, W2_N, BLayout::ColMajor, 8, W2_N, SLayout::ColMajor, 32>;

    // Load slot0 a_even + sa_even (sb_even ALREADY loaded at bank 0!)
    aic_load_w2_act(payload_base, backing_base, 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k4));

    set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k0));
    set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(LocalContract::Events::k0));
    set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(LocalContract::Events::k1));

    for (int slot = 0; slot < used; ++slot) {
        const int bank = slot & 1;
        const event_t act_ev = static_cast<event_t>(LocalContract::Events::k4 + bank);
        const event_t fix_ev = static_cast<event_t>(LocalContract::Events::k0 + bank);

        // Prefetch slot+1 operands into alternate L1 bank while computing slot
        if (slot + 1 < used) {
            const int nbank = (slot + 1) & 1;
            const event_t nev = static_cast<event_t>(LocalContract::Events::k4 + nbank);
            if (slot >= 1) wait_flag(PIPE_MTE1, PIPE_MTE2, nev);
            aic_load_w2_act(payload_base, backing_base, slot + 1, nbank);
            aic_load_w2_sb(s2_base, ids[slot + 1], w2_col, nbank);
            set_flag(PIPE_MTE2, PIPE_MTE1, nev);
        }

        MatA ma;   TASSIGN(ma, W2_L1_A_BASE + (uint64_t)bank * 36864);
        MatSA msa; TASSIGN(msa, W2_L1_SA_BASE + (uint64_t)bank * 1152);
        MatSB msb; TASSIGN(msb, W2_L1_SB_BASE + (uint64_t)bank * 11520);
        AccW2 acc; TASSIGN(acc, W2_L0C_BASE + (uint64_t)bank * 10240);

        wait_flag(PIPE_MTE2, PIPE_MTE1, act_ev);
        wait_flag(PIPE_FIX, PIPE_M, fix_ev);

        for (int p = 0; p < W2_PACKETS; ++p) {
            const int stage = (slot * W2_PACKETS + p) % W2_L1_STAGES;
            const int k = p * W2_PACKET;
            const int sk = k / MX_GROUP;

            LeftW2 la;   TASSIGN(la, 0);
            ScaleAW2 lsa; TASSIGN(lsa, GetScaleAddr(la.data()));
            RightW2 rb;  TASSIGN(rb, 0);
            ScaleBW2 rsb; TASSIGN(rsb, GetScaleAddr(rb.data()));
            MatWZN wz;   TASSIGN(wz, W2_L1_WEIGHT_BASE + (uint64_t)stage * W2_L1_SLOT);

            wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k0));
            TEXTRACT(la, ma, 0, k);
            TEXTRACT(lsa, msa, 0, sk);
            wait_intra_block(PIPE_MTE1, W2_READY + stage);
            wait_intra_block(PIPE_MTE1, W2_READY + LANE_OFF + stage);
            TEXTRACT(rb, wz, 0, 0);
            // Early FREE immediately after TEXTRACT on PIPE_MTE1!
            set_intra_block(PIPE_MTE1, W2_FREE + stage);
            set_intra_block(PIPE_MTE1, W2_FREE + LANE_OFF + stage);
            TEXTRACT(rsb, msb, sk, 0);
            set_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(LocalContract::Events::k0));

            wait_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(LocalContract::Events::k0));
            if (p == 0) TMATMUL_MX(acc, la, lsa, rb, rsb);
            else        TMATMUL_MX(acc, acc, la, lsa, rb, rsb);
            set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k0));
        }
        if (slot + 2 < used) set_flag(PIPE_MTE1, PIPE_MTE2, act_ev);

        set_flag(PIPE_M, PIPE_FIX, fix_ev);
        wait_flag(PIPE_M, PIPE_FIX, fix_ev);
        // Non-blocking ping-pong FIX into W2_PARTIALS_UB[1 + bank] (AIV retires slot while streaming slot+1!)
        VecW2 dst; TASSIGN(dst, W2_PARTIALS_UB + (uint64_t)(1 + bank) * W2_RESULT_SLOT);
        TMOV<VecW2, AccW2, AccToVecMode::DualModeSplitM, ReluPreMode::NoRelu>(dst, acc);
        set_intra_block(PIPE_FIX, W2_RES_EVEN + bank);
        set_intra_block(PIPE_FIX, W2_RES_EVEN + bank + LANE_OFF);
        set_flag(PIPE_FIX, PIPE_M, fix_ev);
    }

    wait_intra_block(PIPE_FIX, W2_RES_FREE);
    wait_intra_block(PIPE_FIX, W2_RES_FREE + LANE_OFF);
    wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k0));
    wait_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(LocalContract::Events::k0));
    wait_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(LocalContract::Events::k1));
    pipe_barrier(PIPE_ALL);
}

#endif // __DAV_CUBE__

// ============================================================================
// AIV SIDE
// ============================================================================
