// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

// The non-OA OB weight occupies [0,168960). The MTE1 -> MTE2
// release at the end of attend covers Q, P and both PV banks. The
// following OB activation DMA orders the gate load before extraction.
static_assert(SWB_BASE_HI + 32 * 160 == reuse_pair::GateBase);
static_assert(SWB_BASE_LO + 32 * 160 <= reuse_pair::ObActivation);
__aicore__ inline void prime_gate(Args args, int block) {
    const int layer = static_cast<int>(args[EPOCH]) / 2;
    auto bank = reuse_pair::weights(args, WORKSPACE, layer);
    auto weight = reinterpret_cast<__gm__ BF*>(bank[reuse_pair::GateIndex]);
    NZMat<BF, 32, 5120> w(32);
    TASSIGN(w, reuse_pair::GateBase);
    ND<BF, 32, 5120> gm(weight + reuse_pair::panel_id(block) * 32 * 5120);
    TLOAD<TLoadL2Hint::NotAllocKeep>(w, gm);
}

__aicore__ inline void back(Args args, int block, uint64_t saved_ctrl) {
    const bool oa = oa_owner(block);
    Mat<4096, 64> wa;
    ScaleB<4096, 64> sa;
    Mat<1024, 160> wb;
    ScaleB<1024, 160> sb;
    TASSIGN(wa, WOA_BASE);
    TASSIGN(sa, SWA_BASE);
    TASSIGN(wb, oa ? WOB_BASE_LO : WOB_BASE_HI);
    TASSIGN(sb, oa ? SWB_BASE_LO : SWB_BASE_HI);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
    set_ctrl(sbitset0(saved_ctrl, pto::MAD_MODE_BIT));
    mega_sync::aic_signal<AllParts>();
    mega_sync::aic_wait<AllParts, PIPE_FIX>();
    set_intra_block(PIPE_FIX, PartsReady);
    set_intra_block(PIPE_FIX, PartsV1 + 16);

    if (reuse_pair::gate_owner(block)) prime_gate(args, block);

    // Pre-arrive non-owned grouped tickets and stage WOA/WOB into L0B concurrently with WOB_BASE_LO DMA.
    if (oa)
        mega_sync::aic_signal<MergeHigh>();
    else
        mega_sync::aic_signal<MergeLow>();
    if (!oa || block >= 16)
        mega_sync::aic_signal<LatentLow>();
    if (!oa || block < 16)
        mega_sync::aic_signal<LatentHigh>();

    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    if (oa)
        stage_rhs_nz<4096, 512, 64, WOA_BASE, SWA_BASE>();
    else
        stage_rhs_nz<1024, 128, 160, WOB_BASE_HI, SWB_BASE_HI>();

    wait_intra_block(PIPE_FIX, MergeReady);
    wait_intra_block(PIPE_FIX, MergeV1 + 16);
    if (oa)
        mega_sync::aic_signal<MergeLow>();
    else
        mega_sync::aic_signal<MergeHigh>();

    // O-A on 16 quadrant-balanced clusters with grouped early half-K admission.
    auto* oa_scales = reinterpret_cast<__gm__ E8*>(data<BF>(args, SPLIT_OA_SCALES));
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
    if (oa) {
        Mat<16, 4096> x;
        ScaleA<4096> sx;
        TASSIGN(x, ACT_BASE);
        TASSIGN(sx, SACT_BASE);
        split_attention::load_group<4096, 0, MergeLow, 8>(data<F8>(args, PAYLOAD), oa_scales);
        split_attention::load_group<4096, 1, MergeHigh, 8>(data<F8>(args, PAYLOAD), oa_scales);
        Acc<64> acc;
        project<4096, 512, 64>(x, sx, wa, sa, acc);
        using LiveAcc = Tile<TileType::Acc, float, 16, 64, BLayout::ColMajor, 8, 64, SLayout::RowMajor, 1024>;
        LiveAcc live;
        TASSIGN(live, 0);
        {
            LocalPipe<8> pipe(nullptr, 0, 0);
            TPUSH<LocalPipe<8>, LiveAcc, ONE>(pipe, live);
        }
        PtoSetWaitFlag<PIPE_M, PIPE_MTE1>();
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        stage_rhs_nz<1024, 128, 160, WOB_BASE_LO, SWB_BASE_LO>();
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        mega_sync::aic_wait_aiv0<LatentReady, PIPE_FIX>();
        if (block < 16)
            mega_sync::aic_signal<LatentLow>();
        else
            mega_sync::aic_signal<LatentHigh>();
    } else {
        mega_sync::aic_wait<MergeLow, PIPE_FIX>();
        mega_sync::aic_wait<MergeHigh, PIPE_FIX>();
    }

    // O-B on all 32 clusters with grouped early half-K admission (only the eight live rows reach H0).
    Mat<16, 1024> x;
    ScaleA<1024> sx;
    TASSIGN(x, reuse_pair::ObActivation);
    TASSIGN(sx, reuse_pair::ObScales);
    load_ob<0, LatentLow>(data<F8>(args, QUANT), data<E8>(args, SCALES_B));
    load_ob<1, LatentHigh>(data<F8>(args, QUANT), data<E8>(args, SCALES_B));
    Acc<160> acc;
    project<1024, 128, 160>(x, sx, wb, sb, acc);
    Tile<TileType::Acc, float, 16, 160, BLayout::ColMajor, 8, 160, SLayout::RowMajor, 1024> live;
    TASSIGN(live, 0);
    ND<BF, 8, 160, 5120> out(hc_output(args) + block * 160);
    TSTORE(out, live);
}
