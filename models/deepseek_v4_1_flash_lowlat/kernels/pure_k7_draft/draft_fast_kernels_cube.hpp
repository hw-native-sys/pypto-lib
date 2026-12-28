// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

#if defined(__DAV_CUBE__)
namespace dsv41_k7::draft::fast {
template <uint16_t PrefixDone, uint16_t QueryDone, int LocalKvReady>
__aicore__ inline void project_output(Args args, int worker)
{
    constexpr int active = Rows;
    const auto saved = get_ctrl();
    set_ctrl(sbitset0(saved, pto::MAD_MODE_BIT));
    Mat<4096, 64> wa;
    ScaleB<4096, 64> sa;
    Mat<1024, 160> wb;
    ScaleB<1024, 160> sb;
    TASSIGN(wa, WOA_BASE);
    TASSIGN(sa, SWA_BASE);
    TASSIGN(wb, ProjectionL1::kWobOaBase);
    TASSIGN(sb, ProjectionL1::kSwbOaBase);
    // Remap O-A from workers 0..15 to workers 16..31 so ALL 16 O-A Cubes preload both
    // WOA (264 KiB) and WOB (165 KiB) and pre-stage L0B banks completely overlapped with attention.
    if (worker < active) {
        load_panel<1024, 160, 5120>(wb, sb, data<F8>(args, WOB), data<E8>(args, SWB), worker);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        mega_sync::aic_wait<PrefixDone, PIPE_MTE2>();
        mega_sync::aic_wait<QueryDone, PIPE_MTE2>();
        gather::QLoad<512> query(8);
        TASSIGN(query, WindowQuery);
        load_rows<BF, 512, 512>(query, data<BF>(args, QUERY) + worker * 4096, 8);
        set_ctrl(sbitset0(get_ctrl(), 51));
        window_attention_cube<3, false, WindowKeys, WindowQuery, WindowProb, SCORE_UB, VALUE_UB,
                              L0_BANK, PV_BASE, SCORE_READY, PROB_READY, VALUE_READY, LocalKvReady>();
        set_ctrl(sbitset0(saved, pto::MAD_MODE_BIT));
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        stage_rhs_nz<1024, 128, 160, ProjectionL1::kWobOaBase, ProjectionL1::kSwbOaBase>();
    } else if (worker >= 16) {
        load_panel<4096, 64, 1024>(wa, sa, data<F8>(args, WOA), data<E8>(args, SWA), worker - 16);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
        load_panel<1024, 160, 5120>(wb, sb, data<F8>(args, WOB), data<E8>(args, SWB), worker);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
        stage_rhs_nz<4096, 512, 64, WOA_BASE, SWA_BASE>();
        mega_sync::aic_wait<QueryDone, PIPE_FIX>();
    } else {
        load_panel<1024, 160, 5120>(wb, sb, data<F8>(args, WOB), data<E8>(args, SWB), worker);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        stage_rhs_nz<1024, 128, 160, ProjectionL1::kWobOaBase, ProjectionL1::kSwbOaBase>();
        mega_sync::aic_wait<QueryDone, PIPE_FIX>();
    }

    // c7..15 retired QB, c0..6 have also retired PV. Start the
    // independent low-bank refill before waiting for inverse RoPE.
    const int role = draft_group::ffn_owner(worker);
    const draft_ffn::Args ffn{args.raw, args.layer, args.bank};
    if (worker < 16) draft_ffn::prime_front(ffn, role);
    if (worker >= 16) {
        mega_sync::aic_wait_aiv0<PayloadReady, PIPE_MTE2>();
        OAPipe pipe(nullptr, 0, 0);
        Mat<16, 4096> x;
        ScaleA<4096> sx;
        // Window owners publish row-major exponent pairs. Convert to
        // the existing M16 MX_A_ZZ pitch in the same activation DMA.
        TASSIGN(x, ProjectionL1::kActBase);
        TASSIGN(sx, ProjectionL1::kSactBase);
        Tile<TileType::Mat, F8, 16, 4096, BLayout::ColMajor, 8, 4096, SLayout::RowMajor, 512> live;
        TASSIGN(live, ProjectionL1::kActBase);
        ND<F8, 8, 4096> payload(data<F8>(args, PAYLOAD));
        TLOAD(live, payload);
        constexpr uint64_t pairs = ScalePairs;
        set_mte2_nz_para((pairs << 48) | (pairs << 32) | (1ULL << 16) | 1);
        A5LoadOp<>::template TLoadCubeInstr<Layout::DN>(
            reinterpret_cast<__cbuf__ uint16_t*>(ProjectionL1::kSactBase), data<uint16_t>(args, SCALES),
            2 * pairs, pairs, 8, 16 * pairs);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        Acc<64> acc;
        project_resident<4096, 512, 64>(x, sx, wa, sa, acc);
        TPUSH<OAPipe, Acc<64>, ONE>(pipe, acc);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        stage_rhs_nz<1024, 128, 160, ProjectionL1::kWobOaBase, ProjectionL1::kSwbOaBase>();
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
    }

    // On the remaining two owners the last OA MTE1 release above
    // protects all of [0, 330 KiB) before the next weight load.
    if (worker == 16 || worker == 17) draft_ffn::prime_front(ffn, role);
    mega_sync::aic_wait_aiv0<LatentReady, PIPE_MTE2>();
    Mat<16, 1024> x;
    ScaleA<1024> sx;
    load_activation<1024, ProjectionL1::kObInput, ProjectionL1::kObScale, 8>(
        x, sx, data<F8>(args, QUANT), data<E8>(args, SCALES_B), (worker & 1) != 0);
    Acc<160> acc;
    project_resident<1024, 128, 160>(x, sx, wb, sb, acc);
    ND<BF, 16, 160, 5120> out(hc_output(args) + worker * 160);
    TSTORE(out, acc);
    set_ctrl(saved);
}
}  // namespace dsv41_k7::draft::fast
#endif
