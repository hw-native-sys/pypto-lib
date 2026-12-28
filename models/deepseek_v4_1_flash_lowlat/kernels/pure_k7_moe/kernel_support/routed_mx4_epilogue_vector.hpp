// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// M5 split: Routed MX4 Vector epilogue and restore path.
#pragma once
#if defined(__DAV_VEC__)

using LutTile = Tile<TileType::Vec, uint8_t, 1, 256, BLayout::RowMajor, 1, 256, SLayout::NoneBox, 512>;

// Exact C4 FP4 E2M1 -> FP8 E4M3FN dual LUT (bit-exact match to routed_expert.py:212-237, preserves -0.0 = 0x80!)
__tf__ __aicore__ inline void build_dual_fp4_luts(
    typename LutTile::TileDType __out__ low_arg,
    typename LutTile::TileDType __out__ high_arg
) {
    auto* lo_ub = (__ubuf__ uint8_t*)__cce_get_tile_ptr(low_arg);
    auto* hi_ub = (__ubuf__ uint8_t*)__cce_get_tile_ptr(high_arg);
    __VEC_SCOPE__ {
        const MaskReg mask = pset_b8(PAT_ALL);
        RegTensor<int8_t> idx_s, mag_s, shifted_s, nonzero_s, signed_tbl;
        RegTensor<uint8_t> idx_u, sign_u, lo, hi_idx, hi;
        vci(idx_s, static_cast<int8_t>(0), INC_ORDER);
        idx_u = (RegTensor<uint8_t>&)idx_s;
        RegTensor<int8_t> seven_s, one_s, zero_s, forty8_s, forty8_add, two_s;
        vdup(seven_s, static_cast<int8_t>(7), mask, MODE_ZEROING);
        vdup(one_s, static_cast<int8_t>(1), mask, MODE_ZEROING);
        vdup(zero_s, static_cast<int8_t>(0), mask, MODE_ZEROING);
        vdup(forty8_s, static_cast<int8_t>(48), mask, MODE_ZEROING);
        vdup(forty8_add, static_cast<int8_t>(48), mask, MODE_ZEROING);
        // mag = idx & 7
        RegTensor<uint8_t> seven_u, eight_u;
        vdup(seven_u, static_cast<uint8_t>(7), mask, MODE_ZEROING);
        vdup(eight_u, static_cast<uint8_t>(8), mask, MODE_ZEROING);
        RegTensor<uint8_t> mag_u, tmp_u, sign_mask_u;
        vand(mag_u, idx_u, seven_u, mask);
        // table = (mag << 2) + 48; if mag == 1 -> 48; if mag == 0 -> 0
        vshls(tmp_u, mag_u, static_cast<uint16_t>(2), mask, MODE_ZEROING);
        vadds(tmp_u, tmp_u, static_cast<uint8_t>(48), mask, MODE_ZEROING);
        MaskReg is_one, is_zero;
        vcmps_eq(is_one, (RegTensor<int8_t>&)mag_u, static_cast<int8_t>(1), mask);
        vcmps_eq(is_zero, (RegTensor<int8_t>&)mag_u, static_cast<int8_t>(0), mask);
        vsel(tmp_u, (RegTensor<uint8_t>&)forty8_s, tmp_u, is_one);
        vsel(tmp_u, (RegTensor<uint8_t>&)zero_s, tmp_u, is_zero);
        // sign = (idx & 8) << 4
        vand(sign_mask_u, idx_u, eight_u, mask);
        vshls(sign_u, sign_mask_u, static_cast<uint16_t>(4), mask, MODE_ZEROING);
        vor(lo, tmp_u, sign_u, mask);
        vshrs(hi_idx, idx_u, static_cast<uint16_t>(4), mask, MODE_ZEROING);
        vselr(hi, lo, hi_idx);
        vsts(lo, lo_ub, 0, NORM_B8, mask);
        vsts(hi, hi_ub, 0, NORM_B8, mask);
    }
}

// LoadAhead=2 register-only VSELR unpack:
//   Mode 0 (K128 contiguous raw): Panels = N/32, each raw strip = 8*256 = 2048 B -> dst strip = 16*256 + 32 = 4128 B
//   Mode 1 (K-pair half 0 or 1) : Panels = N/32, raw strip stride = 4096 B (+ half*2048) -> dst strip = 4128 B
//   Mode 2 (K-pair N256 full K256): Panels = 8, raw strip = 16*256 = 4096 B -> dst strip = 32*256 + 32 = 8224 B
//   Mode 3 (W2 zn_v1 [160, 128]): Panels = 4, raw strip = 10*256 = 2560 B -> dst strip = 20*256 + 32 = 5152 B
template <int Panels, int CellsPerPanel, int RawPanelStride, int RawHalfOffset, int DstPanelStride,
          typename DstTile, typename SrcTile>
__tf__ __aicore__ inline void expand_fp4_nz_vf(
    typename DstTile::TileDType __out__ out_arg,
    typename SrcTile::TileDType __in__ in_arg,
    typename LutTile::TileDType __in__ lo_arg,
    typename LutTile::TileDType __in__ hi_arg
) {
    static_assert(CellsPerPanel % 2 == 0);
    auto* dst = (__ubuf__ uint8_t*)__cce_get_tile_ptr(out_arg);
    auto* src = (__ubuf__ uint8_t*)__cce_get_tile_ptr(in_arg);
    auto* lo_ub = (__ubuf__ uint8_t*)__cce_get_tile_ptr(lo_arg);
    auto* hi_ub = (__ubuf__ uint8_t*)__cce_get_tile_ptr(hi_arg);
    __VEC_SCOPE__ {
        const MaskReg mask = pset_b8(PAT_ALL);
        RegTensor<uint8_t> lo_tbl, hi_tbl;
        vlds(lo_tbl, lo_ub, 0, NORM);
        vlds(hi_tbl, hi_ub, 0, NORM);
        for (uint16_t p = 0; p < static_cast<uint16_t>(Panels); ++p) {
            const uint32_t rb = (uint32_t)p * RawPanelStride + RawHalfOffset;
            const uint32_t db = (uint32_t)p * DstPanelStride;
#pragma unroll
            for (uint16_t c = 0; c < static_cast<uint16_t>(CellsPerPanel); c += 2) {
                RegTensor<uint8_t> p0, p1, a0, b0, a1, b1;
                vlds(p0, src, rb + (uint32_t)c * 256u, NORM);
                vlds(p1, src, rb + (uint32_t)(c + 1) * 256u, NORM);
                vselr(a0, lo_tbl, p0);
                vselr(b0, hi_tbl, p0);
                vsts(a0, dst, db + (uint32_t)c * 512u, NORM_B8, mask);
                vsts(b0, dst, db + (uint32_t)c * 512u + 256u, NORM_B8, mask);
                vselr(a1, lo_tbl, p1);
                vselr(b1, hi_tbl, p1);
                vsts(a1, dst, db + (uint32_t)(c + 1) * 512u, NORM_B8, mask);
                vsts(b1, dst, db + (uint32_t)(c + 1) * 512u + 256u, NORM_B8, mask);
            }
        }
    }
}

// Exact C4 SwiGLU on BF16-rounded gate/up (identical to routed_expert.py _w13_store_activation!)
template <int Width, typename Fp32Tile, typename Bf16Tile>
__tf__ __aicore__ inline void swiglu_bf16_to_fp32_vf(
    typename Fp32Tile::TileDType __out__ glu_arg,
    typename Bf16Tile::TileDType __in__ g_arg,
    typename Bf16Tile::TileDType __in__ u_arg,
    uint16_t vectors = T_PAD * Width / 64
) {
    auto* glu = (__ubuf__ float*)__cce_get_tile_ptr(glu_arg);
    auto* gp  = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(g_arg);
    auto* up  = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(u_arg);
    __VEC_SCOPE__ {
        const MaskReg full = pset_b32(PAT_ALL);
        RegTensor<float> upper, lower, one;
        vdup(upper, 10.0f, full, MODE_ZEROING);
        vdup(lower, -10.0f, full, MODE_ZEROING);
        vdup(one, 1.0f, full, MODE_ZEROING);
        for (uint16_t v = 0; v < vectors; ++v) {
            const uint32_t off = (uint32_t)v * 64u;
            RegTensor<bfloat16_t> gb, ub;
            RegTensor<float> g, u, neg_g, exp_g, div_g, sig, val;
            vlds(gb, gp, off, UNPK_B16);
            vlds(ub, up, off, UNPK_B16);
            vcvt(g, gb, full, PART_EVEN);
            vcvt(u, ub, full, PART_EVEN);
            vmin(g, g, upper, full);
            vmin(u, u, upper, full);
            vmax(u, u, lower, full);
            vmuls(neg_g, g, -1.0f, full, MODE_ZEROING);
            vexp(exp_g, neg_g, full, MODE_ZEROING);
            vadd(div_g, exp_g, one, full);
            vdiv(sig, one, div_g, full);
            vmul(val, g, sig, full);
            vmul(val, val, u, full);
            vsts(val, glu, off, NORM_B32, full);
        }
    }
}

template <int Width, bool PanelScales = false, bool ExportPanelScales = true, bool ExactPanelExtent = false>
__aicore__ inline uint64_t aiv_w13_epilogue_store(
    __gm__ F8* payload_base, __gm__ E8* backing_base,
    int slot, int col_out, uint64_t res_ub, int res_slot_bytes, uint64_t epi_ub,
    __gm__ uint8_t* panel_scales = nullptr
) {
    constexpr int Groups = Width / MX_GROUP;        // 4 (W=128) or 6 (W=192)
    constexpr int ExpCount = T_PAD * Groups;        // 64 or 96
    constexpr int Fp32Bytes = T_PAD * Width * 4;    // 8192 or 12288
    constexpr int Bf16Bytes = T_PAD * Width * 2;    // 4096 or 6144
    constexpr int Fp8Bytes = T_PAD * Width;         // 2048 or 3072

    using ResF32 = Tile<TileType::Vec, float, T_PAD, Width, BLayout::RowMajor, T_PAD, Width, SLayout::NoneBox, 512>;
    using Bf16T  = Tile<TileType::Vec, BF16, T_PAD, Width, BLayout::RowMajor, T_PAD, Width, SLayout::NoneBox, 512>;
    using GluT   = Tile<TileType::Vec, float, T_PAD, Width, BLayout::RowMajor, T_PAD, Width, SLayout::NoneBox, 512>;
    using DstI8  = Tile<TileType::Vec, int8_t, T_PAD, Width, BLayout::RowMajor, T_PAD, Width, SLayout::NoneBox, 512>;
    using DstF8  = Tile<TileType::Vec, F8, T_PAD, Width, BLayout::RowMajor, T_PAD, Width, SLayout::NoneBox, 512>;
    using ExpU8  = Tile<TileType::Vec, uint8_t, 1, (ExpCount+31)/32*32, BLayout::RowMajor, 1,
                        ExpCount, SLayout::NoneBox, 32>;
    using MaxF32 = Tile<TileType::Vec, float, 1, ExpCount, BLayout::RowMajor, 1, ExpCount, SLayout::NoneBox, 512>;
    using SclF32 = Tile<TileType::Vec, float, 1, 2 * ExpCount, BLayout::RowMajor, 1, ExpCount, SLayout::NoneBox, 512>;
    using ZzTmp  = Tile<TileType::Vec, uint8_t, 1, 96, BLayout::RowMajor, 1, 96, SLayout::NoneBox, 512>;
    using ZzDst  = Tile<TileType::Vec, uint8_t, T_PAD, Groups, BLayout::RowMajor, T_PAD, Groups, SLayout::RowMajor, 32>;
    using ZzFlat = Tile<TileType::Vec, E8, 1, ExpCount, BLayout::RowMajor, 1, ExpCount, SLayout::NoneBox, 32>;

    const uint64_t g_bf16_ub = epi_ub;
    const uint64_t u_bf16_ub = g_bf16_ub + Bf16Bytes;
    const uint64_t glu_ub    = u_bf16_ub + Bf16Bytes;
    const uint64_t dst_ub    = glu_ub + Fp32Bytes;
    const uint64_t exp_ub    = dst_ub + Fp8Bytes;
    const uint64_t max_ub    = exp_ub + 512;
    const uint64_t scl_ub    = max_ub + 512;
    const uint64_t tmp_ub    = scl_ub + 1024;
    const uint64_t zz_ub     = tmp_ub + 512;

    ResF32 g_f32; TASSIGN(g_f32, res_ub);
    ResF32 u_f32; TASSIGN(u_f32, res_ub + (uint64_t)res_slot_bytes);
    Bf16T g_bf16; TASSIGN(g_bf16, g_bf16_ub);
    Bf16T u_bf16; TASSIGN(u_bf16, u_bf16_ub);

    TCVT(g_bf16, g_f32, RoundMode::CAST_RINT);
    TCVT(u_bf16, u_f32, RoundMode::CAST_RINT);

    GluT glu; TASSIGN(glu, glu_ub);
    swiglu_bf16_to_fp32_vf<Width, GluT, Bf16T>(glu.data(), g_bf16.data(), u_bf16.data());

    DstI8 dst_i8; TASSIGN(dst_i8, dst_ub);
    ExpU8 exp_u8; TASSIGN(exp_u8, exp_ub);
    MaxF32 max_f; TASSIGN(max_f, max_ub);
    SclF32 scl_f; TASSIGN(scl_f, scl_ub);
    TQUANT<1, pto::MxQuantAlg::OcpMxFp8E4M3>(dst_i8, glu, &exp_u8, &max_f, &scl_f);
    set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(LocalContract::Events::k4));

    if constexpr (!PanelScales) {
        ZzTmp zz_tmp; TASSIGN(zz_tmp, tmp_ub);
        ZzDst zz_dst; TASSIGN(zz_dst, zz_ub);
        TMOV(zz_dst, exp_u8, zz_tmp);
        set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(LocalContract::Events::k5));
    }

    DstF8 dst_f8; TASSIGN(dst_f8, dst_ub);
    GlobalTensor<F8, pto::Shape<1, 1, 1, T_PAD, Width>, pto::Stride<36864, 36864, 36864, W2_K, 1>, pto::Layout::ND>
        gm_pay(payload_base + (int64_t)slot * T_PAD * W2_K + col_out);
    wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(LocalContract::Events::k4));
    TSTORE(gm_pay, dst_f8);

    if constexpr (PanelScales && ExportPanelScales) {
        constexpr int Count = (ExpCount+31)/32*32;
        constexpr int ExportCount = ExactPanelExtent ? ExpCount : Count;
        using ScaleBytes = Tile<TileType::Vec, uint8_t, 1, Count, BLayout::RowMajor, 1, ExportCount, SLayout::NoneBox, 32>;
        using ScaleGM = GlobalTensor<uint8_t, pto::Shape<1,1,1,1,ExportCount>,
                                     pto::Stride<ExportCount,ExportCount,ExportCount,ExportCount,1>, pto::Layout::ND>;
        ScaleBytes scale_bytes; TASSIGN(scale_bytes, exp_ub);
        ScaleGM gm(panel_scales);
        TSTORE(gm, scale_bytes);
    } else if constexpr (!PanelScales) {
        ZzFlat zz_flat; TASSIGN(zz_flat, zz_ub);
        GlobalTensor<E8, pto::Shape<1, 1, 1, 1, ExpCount>, pto::Stride<1152, 1152, 1152, 1152, 1>, pto::Layout::ND>
            gm_bck(backing_base + (int64_t)slot * (T_PAD * (W2_K / MX_GROUP)) + col_out / 2);
        wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(LocalContract::Events::k5));
        TSTORE(gm_bck, zz_flat);
    }
    return dst_ub;
}

__aicore__ inline void aiv_prime_w2_two(
    __gm__ uint8_t* w2_base, __gm__ float* coeff_base, int expert0, int used, int block, int lane, int row
) {
    using RawW2 = Tile<TileType::Vec, uint8_t, 1, W2_LANE_BYTES, BLayout::RowMajor, 1, W2_LANE_BYTES, SLayout::NoneBox, 512>;
    using CoeffT = Tile<TileType::Vec, float, 1, HALF_M, BLayout::RowMajor, 1, HALF_M, SLayout::NoneBox, 512>;
    for (int pj = 0; pj < 2; ++pj) {
        const int64_t row_idx = (((int64_t)expert0 * W2_PANELS + block) * W2_PACKETS + pj) * 2 + lane;
        RawW2 raw; TASSIGN(raw, W2_RAW_UB + (uint64_t)pj * W2_LANE_BYTES);
        GlobalTensor<uint8_t, pto::Shape<1, 1, 1, 1, W2_LANE_BYTES>,
                     pto::Stride<W2_LANE_BYTES, W2_LANE_BYTES, W2_LANE_BYTES, W2_LANE_BYTES, 1>, pto::Layout::ND>
            gm(w2_base + row_idx * W2_LANE_BYTES);
        TLOAD<TLoadL2Hint::NotAllocDrop>(raw, gm);
    }
    for (int s = 0; s < used; ++s) {
        CoeffT cf; TASSIGN(cf, W2_COEFF_UB + (uint64_t)s * 32);
        GlobalTensor<float, pto::Shape<1, 1, 1, 1, HALF_M>, pto::Stride<16, 16, 16, 16, 1>, pto::Layout::ND>
            gm_c(coeff_base + (int64_t)s * T_PAD + row);
        TLOAD(cf, gm_c);
    }
}

template <int RawBytes>
__aicore__ inline void aiv_load_raw_slot(__gm__ uint8_t* ptr, uint64_t ub_base, int rslot) {
    using RawT = Tile<TileType::Vec, uint8_t, 1, RawBytes, BLayout::RowMajor, 1, RawBytes, SLayout::NoneBox, 512>;
    RawT raw; TASSIGN(raw, ub_base + (uint64_t)rslot * RawBytes);
    GlobalTensor<uint8_t, pto::Shape<1, 1, 1, 1, RawBytes>,
                 pto::Stride<RawBytes, RawBytes, RawBytes, RawBytes, 1>, pto::Layout::ND> gm(ptr);
    TLOAD<TLoadL2Hint::NotAllocDrop>(raw, gm);
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(rslot));
}

// W13 AIV streaming: KPair=false (40 K128 packets, 4 L1 stages)
template <int N>
__aicore__ inline void aiv_w13_stream_k128(
    __gm__ uint8_t* w13_base, int expert, int col, int lane, LutTile& lo_lut, LutTile& hi_lut
) {
    constexpr int Steps = D / W13_K128; // 40
    constexpr int Stages = 4;
    constexpr int RawSlots = 4;
    constexpr int RawBytes = W13_K128 * N / 2;   // 16384 or 20480
    constexpr int DecBytes = (W13_K128 + 1) * N; // 33024 or 41280
    constexpr int L1SlotBytes = W13_K128 * N;    // 32768 or 40960

    using RawT = Tile<TileType::Vec, uint8_t, 1, RawBytes, BLayout::RowMajor, 1, RawBytes, SLayout::NoneBox, 512>;
    using DecU8 = Tile<TileType::Vec, uint8_t, 1, DecBytes, BLayout::RowMajor, 1, DecBytes, SLayout::NoneBox, 512>;
    using NzBF16 = Tile<TileType::Vec, BF16, W13_K128, N / 2, BLayout::ColMajor, W13_K128, N / 2,
                        SLayout::RowMajor, 512, PadValue::Null, CompactMode::RowPlusOne>;
    using L1BF16 = Tile<TileType::Mat, BF16, W13_K128, N / 2, BLayout::ColMajor, W13_K128, N / 2, SLayout::RowMajor, 512>;

    __gm__ uint8_t* base_ptr = w13_base + (int64_t)expert * W13_EXPERT_BYTES + (int64_t)lane * W13_LANE_BYTES
                               + (int64_t)col * (W13_K128 / 2);

    for (int i = 0; i < RawSlots; ++i)
        aiv_load_raw_slot<RawBytes>(base_ptr + (int64_t)i * W13_K128_ROW_BYTES, W13_RAW_UB, i);

    for (int step = 0; step < Steps; ++step) {
        const int rslot = step & 3;
        const int dslot = step & 1;
        const int stage = step & 3;
        const event_t rev = static_cast<event_t>(rslot);
        const event_t dev = static_cast<event_t>(dslot);

        RawT raw;   TASSIGN(raw, W13_RAW_UB + (uint64_t)rslot * RawBytes);
        DecU8 dec;  TASSIGN(dec, W13_DEC_K128_UB + (uint64_t)dslot * DecBytes);

        wait_flag(PIPE_MTE2, PIPE_V, rev);
        if (step >= 2) wait_flag(PIPE_MTE3, PIPE_V, dev);
        expand_fp4_nz_vf<N / 32, 8, 2048, 0, 4128, DecU8, RawT>(dec.data(), raw.data(), lo_lut.data(), hi_lut.data());

        if (step + RawSlots < Steps) {
            set_flag(PIPE_V, PIPE_MTE2, rev);
            wait_flag(PIPE_V, PIPE_MTE2, rev);
            aiv_load_raw_slot<RawBytes>(base_ptr + (int64_t)(step + RawSlots) * W13_K128_ROW_BYTES, W13_RAW_UB, rslot);
        }
        set_flag(PIPE_V, PIPE_MTE3, dev);
        wait_flag(PIPE_V, PIPE_MTE3, dev);
        if (step >= Stages) wait_intra_block(PIPE_MTE3, W13_FREE + stage);

        NzBF16 nz; TASSIGN(nz, W13_DEC_K128_UB + (uint64_t)dslot * DecBytes);
        L1BF16 l1; TASSIGN(l1, W13_L1_WEIGHT_BASE + (uint64_t)(lane * Stages + stage) * L1SlotBytes);
        TINSERT(l1, nz, 0, 0);
        set_intra_block(PIPE_MTE3, W13_READY + stage);
        set_flag(PIPE_MTE3, PIPE_V, dev);
    }
    for (int s = 0; s < Stages; ++s) wait_intra_block(PIPE_MTE3, W13_FREE + s);
    wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(LocalContract::Events::k0));
    wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(LocalContract::Events::k1));
}

// W13 AIV streaming: KPair=true N256 (20 paired 32,768B TLOADs -> 20 K256 TINSERTs!)
__aicore__ inline void aiv_w13_stream_kpair_n256(
    __gm__ uint8_t* w13_base, int expert, int col, int lane, LutTile& lo_lut, LutTile& hi_lut
) {
    constexpr int Pairs = D / W13_K256; // 20
    constexpr int Stages = 2;
    constexpr int PairBytes = W13_N256 * W13_K128;      // 32,768 B
    constexpr int DecBytes = (W13_K256 + 1) * W13_N256; // 65,792 B
    constexpr int L1SlotBytes = W13_K256 * W13_N256;    // 65,536 B

    using RawT = Tile<TileType::Vec, uint8_t, 1, PairBytes, BLayout::RowMajor, 1, PairBytes, SLayout::NoneBox, 512>;
    using DecU8 = Tile<TileType::Vec, uint8_t, 1, DecBytes, BLayout::RowMajor, 1, DecBytes, SLayout::NoneBox, 512>;
    using NzBF16 = Tile<TileType::Vec, BF16, W13_K256, W13_N256 / 2, BLayout::ColMajor, W13_K256, W13_N256 / 2,
                        SLayout::RowMajor, 512, PadValue::Null, CompactMode::RowPlusOne>;
    using L1BF16 = Tile<TileType::Mat, BF16, W13_K256, W13_N256 / 2, BLayout::ColMajor, W13_K256, W13_N256 / 2, SLayout::RowMajor, 512>;

    __gm__ uint8_t* base_ptr = w13_base + (int64_t)expert * W13_EXPERT_BYTES + (int64_t)lane * W13_LANE_BYTES
                               + (int64_t)col * W13_K128;

    aiv_load_raw_slot<PairBytes>(base_ptr, W13_RAW_UB, 0);
    aiv_load_raw_slot<PairBytes>(base_ptr + W13_KPAIR_ROW_BYTES, W13_RAW_UB, 1);

    for (int kp = 0; kp < Pairs; ++kp) {
        const int slot = kp & 1;
        const event_t ev = static_cast<event_t>(slot);

        RawT raw;  TASSIGN(raw, W13_RAW_UB + (uint64_t)slot * PairBytes);
        DecU8 dec; TASSIGN(dec, W13_DEC_K256_UB + (uint64_t)slot * DecBytes);

        wait_flag(PIPE_MTE2, PIPE_V, ev);
        if (kp >= 2) wait_flag(PIPE_MTE3, PIPE_V, ev);
        expand_fp4_nz_vf<8, 16, 4096, 0, 8224, DecU8, RawT>(dec.data(), raw.data(), lo_lut.data(), hi_lut.data());

        if (kp + 2 < Pairs) {
            set_flag(PIPE_V, PIPE_MTE2, ev);
            wait_flag(PIPE_V, PIPE_MTE2, ev);
            aiv_load_raw_slot<PairBytes>(base_ptr + (int64_t)(kp + 2) * W13_KPAIR_ROW_BYTES, W13_RAW_UB, slot);
        }
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        if (kp >= Stages) wait_intra_block(PIPE_MTE3, W13_FREE + slot);

        NzBF16 nz; TASSIGN(nz, W13_DEC_K256_UB + (uint64_t)slot * DecBytes);
        L1BF16 l1; TASSIGN(l1, W13_L1_WEIGHT_BASE + (uint64_t)(lane * Stages + slot) * L1SlotBytes);
        TINSERT(l1, nz, 0, 0);
        set_intra_block(PIPE_MTE3, W13_READY + slot);
        set_flag(PIPE_MTE3, PIPE_V, ev);
    }
    wait_intra_block(PIPE_MTE3, W13_FREE + 0);
    wait_intra_block(PIPE_MTE3, W13_FREE + 1);
    wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(LocalContract::Events::k0));
    wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(LocalContract::Events::k1));
}

// W13 AIV streaming: KPair=true N320 (20 paired 40,960B TLOADs -> 40 K128 TINSERTs across 4 L1 stages)
__aicore__ inline void aiv_w13_stream_kpair_n320(
    __gm__ uint8_t* w13_base, int expert, int col, int lane, LutTile& lo_lut, LutTile& hi_lut
) {
    constexpr int Pairs = D / W13_K256; // 20
    constexpr int Stages = 4;
    constexpr int PairBytes = W13_N320 * W13_K128;      // 40,960 B
    constexpr int DecBytes = (W13_K128 + 1) * W13_N320; // 41,280 B
    constexpr int L1SlotBytes = W13_K128 * W13_N320;    // 40,960 B

    using RawT = Tile<TileType::Vec, uint8_t, 1, PairBytes, BLayout::RowMajor, 1, PairBytes, SLayout::NoneBox, 512>;
    using DecU8 = Tile<TileType::Vec, uint8_t, 1, DecBytes, BLayout::RowMajor, 1, DecBytes, SLayout::NoneBox, 512>;
    using NzBF16 = Tile<TileType::Vec, BF16, W13_K128, W13_N320 / 2, BLayout::ColMajor, W13_K128, W13_N320 / 2,
                        SLayout::RowMajor, 512, PadValue::Null, CompactMode::RowPlusOne>;
    using L1BF16 = Tile<TileType::Mat, BF16, W13_K128, W13_N320 / 2, BLayout::ColMajor, W13_K128, W13_N320 / 2, SLayout::RowMajor, 512>;

    __gm__ uint8_t* base_ptr = w13_base + (int64_t)expert * W13_EXPERT_BYTES + (int64_t)lane * W13_LANE_BYTES
                               + (int64_t)col * W13_K128;

    aiv_load_raw_slot<PairBytes>(base_ptr, W13_RAW_UB, 0);
    aiv_load_raw_slot<PairBytes>(base_ptr + W13_KPAIR_ROW_BYTES, W13_RAW_UB, 1);

    for (int kp = 0; kp < Pairs; ++kp) {
        const int rslot = kp & 1;
        const event_t rev = static_cast<event_t>(rslot);
        RawT raw; TASSIGN(raw, W13_RAW_UB + (uint64_t)rslot * PairBytes);
        wait_flag(PIPE_MTE2, PIPE_V, rev);

        // half = 0
        {
            const int step = 2 * kp;
            const int stage = step & 3;
            DecU8 dec; TASSIGN(dec, W13_DEC_K128_UB);
            if (step >= 2) wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(LocalContract::Events::k0));
            expand_fp4_nz_vf<10, 8, 4096, 0, 4128, DecU8, RawT>(dec.data(), raw.data(), lo_lut.data(), hi_lut.data());
            set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(LocalContract::Events::k0));
            wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(LocalContract::Events::k0));
            if (step >= Stages) wait_intra_block(PIPE_MTE3, W13_FREE + stage);
            NzBF16 nz; TASSIGN(nz, W13_DEC_K128_UB);
            L1BF16 l1; TASSIGN(l1, W13_L1_WEIGHT_BASE + (uint64_t)(lane * Stages + stage) * L1SlotBytes);
            TINSERT(l1, nz, 0, 0);
            set_intra_block(PIPE_MTE3, W13_READY + stage);
            set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(LocalContract::Events::k0));
        }
        // half = 1
        {
            const int step = 2 * kp + 1;
            const int stage = step & 3;
            DecU8 dec; TASSIGN(dec, W13_DEC_K128_UB + DecBytes);
            if (step >= 2) wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(LocalContract::Events::k1));
            expand_fp4_nz_vf<10, 8, 4096, 2048, 4128, DecU8, RawT>(dec.data(), raw.data(), lo_lut.data(), hi_lut.data());
            if (kp + 2 < Pairs) {
                set_flag(PIPE_V, PIPE_MTE2, rev);
                wait_flag(PIPE_V, PIPE_MTE2, rev);
                aiv_load_raw_slot<PairBytes>(base_ptr + (int64_t)(kp + 2) * W13_KPAIR_ROW_BYTES, W13_RAW_UB, rslot);
            }
            set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(LocalContract::Events::k1));
            wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(LocalContract::Events::k1));
            if (step >= Stages) wait_intra_block(PIPE_MTE3, W13_FREE + stage);
            NzBF16 nz; TASSIGN(nz, W13_DEC_K128_UB + DecBytes);
            L1BF16 l1; TASSIGN(l1, W13_L1_WEIGHT_BASE + (uint64_t)(lane * Stages + stage) * L1SlotBytes);
            TINSERT(l1, nz, 0, 0);
            set_intra_block(PIPE_MTE3, W13_READY + stage);
            set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(LocalContract::Events::k1));
        }
    }
    for (int s = 0; s < Stages; ++s) wait_intra_block(PIPE_MTE3, W13_FREE + s);
    wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(LocalContract::Events::k0));
    wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(LocalContract::Events::k1));
}

__aicore__ inline void aiv_load_w2_step(
    __gm__ uint8_t* w2_base, __gm__ int32_t* ids, int block, int lane, int step, int rslot
) {
    const int ex = ids[step / W2_PACKETS];
    const int pkt = step % W2_PACKETS;
    const int64_t row_idx = (((int64_t)ex * W2_PANELS + block) * W2_PACKETS + pkt) * 2 + lane;
    aiv_load_raw_slot<W2_LANE_BYTES>(w2_base + row_idx * W2_LANE_BYTES, W2_RAW_UB, rslot);
}

__aicore__ inline void aiv_stream_w2_step(
    __gm__ uint8_t* w2_base, __gm__ int32_t* ids, int block, int lane,
    int step, int total_steps, LutTile& lo_lut, LutTile& hi_lut
) {
    using RawW2 = Tile<TileType::Vec, uint8_t, 1, W2_LANE_BYTES, BLayout::RowMajor, 1, W2_LANE_BYTES, SLayout::NoneBox, 512>;
    using DecW2 = Tile<TileType::Vec, uint8_t, 1, W2_EXPANDED_BYTES, BLayout::RowMajor, 1, W2_EXPANDED_BYTES, SLayout::NoneBox, 512>;
    using NzW2  = Tile<TileType::Vec, F8, W2_N, W2_PACKET / 2, BLayout::ColMajor, W2_N, W2_PACKET / 2,
                       SLayout::RowMajor, 512, PadValue::Null, CompactMode::RowPlusOne>;
    using L1W2  = Tile<TileType::Mat, F8, W2_N, W2_PACKET, BLayout::ColMajor, W2_N, W2_PACKET, SLayout::RowMajor, 512>;

    const int rslot = step % W2_RAW_SLOTS;
    const int dslot = step & 1;
    const int stage = step % W2_L1_STAGES;
    const event_t rev = static_cast<event_t>(rslot);
    const event_t dev = static_cast<event_t>(dslot);

    RawW2 raw; TASSIGN(raw, W2_RAW_UB + (uint64_t)rslot * W2_LANE_BYTES);
    DecW2 dec; TASSIGN(dec, W2_DEC_UB + (uint64_t)dslot * W2_EXPANDED_BYTES);

    wait_flag(PIPE_MTE2, PIPE_V, rev);
    if (step >= 2) wait_flag(PIPE_MTE3, PIPE_V, dev);
    expand_fp4_nz_vf<4, 10, 2560, 0, 5152, DecW2, RawW2>(dec.data(), raw.data(), lo_lut.data(), hi_lut.data());

    if (step + W2_RAW_SLOTS < total_steps) {
        set_flag(PIPE_V, PIPE_MTE2, rev);
        wait_flag(PIPE_V, PIPE_MTE2, rev);
        aiv_load_w2_step(w2_base, ids, block, lane, step + W2_RAW_SLOTS, rslot);
    }
    set_flag(PIPE_V, PIPE_MTE3, dev);
    wait_flag(PIPE_V, PIPE_MTE3, dev);
    if (step >= W2_L1_STAGES) wait_intra_block(PIPE_MTE3, W2_FREE + stage);

    NzW2 nz; TASSIGN(nz, W2_DEC_UB + (uint64_t)dslot * W2_EXPANDED_BYTES);
    L1W2 l1; TASSIGN(l1, W2_L1_WEIGHT_BASE + (uint64_t)stage * W2_L1_SLOT);
    TINSERT(l1, nz, 0, lane * (W2_PACKET / 2));
    set_intra_block(PIPE_MTE3, W2_READY + stage);
    set_flag(PIPE_MTE3, PIPE_V, dev);
}

__aicore__ inline void aiv_w2_combine_slot(int slot, uint64_t acc_ub) {
    using CoeffCol = Tile<TileType::Vec, float, HALF_M, 1, BLayout::ColMajor, HALF_M, 1, SLayout::NoneBox, 512>;
    using VecW2 = Tile<TileType::Vec, float, HALF_M, W2_N, BLayout::RowMajor, HALF_M, W2_N, SLayout::NoneBox, 512>;

    CoeffCol cf_col; TASSIGN(cf_col, W2_COEFF_UB + (uint64_t)slot * 32);
    VecW2 acc;      TASSIGN(acc, acc_ub);
    VecW2 weighted; TASSIGN(weighted, W2_WEIGHTED_UB);
    VecW2 total;    TASSIGN(total, W2_TOTAL_UB);
    TROWEXPANDMUL(weighted, acc, cf_col);
    TADD(total, total, weighted);
}

__aicore__ inline void aiv_w2_store_wire(__gm__ BF16* partial_base, int64_t wire_row, int row, int block, uint64_t src_fp32_ub) {
    using VecW2 = Tile<TileType::Vec, float, HALF_M, W2_N, BLayout::RowMajor, HALF_M, W2_N, SLayout::NoneBox, 512>;
    using OutBF16 = Tile<TileType::Vec, BF16, HALF_M, W2_N, BLayout::RowMajor, HALF_M, W2_N, SLayout::NoneBox, 512>;

    VecW2 src;   TASSIGN(src, src_fp32_ub);
    OutBF16 dst; TASSIGN(dst, W2_BF16_UB);
    TCVT(dst, src, RoundMode::CAST_RINT);
    set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(LocalContract::Events::k4));
    wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(LocalContract::Events::k4));

    GlobalTensor<BF16, pto::Shape<1, 1, 1, HALF_M, W2_N>, pto::Stride<D * HALF_M, D * HALF_M, D * HALF_M, D, 1>, pto::Layout::ND>
        gm_out(partial_base + (wire_row + row) * D + (int64_t)block * W2_N);
    TSTORE(gm_out, dst);
    dcci((__gm__ void*)partial_base, cache_line_t::SINGLE_CACHE_LINE);
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
}

template <bool KPair>
__aicore__ inline void run_aiv(__gm__ int64_t* args) {
    set_mask_norm();
    set_vector_mask(-1, -1);
    dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);

    LutTile lo_lut; TASSIGN(lo_lut, LUT_LOW_UB);
    LutTile hi_lut; TASSIGN(hi_lut, LUT_HIGH_UB);
    build_dual_fp4_luts(lo_lut.data(), hi_lut.data());

    wait_intra_block(PIPE_MTE3, CUBE_INIT);

    const int block = get_block_idx(args);
    const int workers = get_block_num(args);
    const int lane = get_sub_block_id(args);
    const int row = lane * HALF_M;
    const int used = ptr_of<int32_t>(args, ARG_COUNT)[0];
    __gm__ int32_t* ids = ptr_of<int32_t>(args, ARG_IDS);
    __gm__ float* coeff_base = ptr_of<float>(args, ARG_COEFF);
    __gm__ uint8_t* w13_base = ptr_of<uint8_t>(args, ARG_W13);
    __gm__ uint8_t* w2_base  = ptr_of<uint8_t>(args, ARG_W2);
    __gm__ F8* payload_base  = ptr_of<F8>(args, ARG_PAYLOAD);
    __gm__ E8* backing_base  = ptr_of<E8>(args, ARG_BACKING);

    int panels = 9, large_panels = 0;
    panel_geometry(used, panels, large_panels);
    const int total_jobs = used * panels;

    // Phase 1: W13 on active clusters + W13-tail W2 raw prime (j=0,1 in retired UB [0..20,480)) + coeff prime!
    if (block < total_jobs) {
        for (int job = block; job < total_jobs; job += workers) {
            const int slot = job / panels;
            const int panel = job % panels;
            const int expert = ids[slot];
            const bool more = (job + workers) < total_jobs;
            if (panel < large_panels) {
                const int col = panel * W13_N320;
                if constexpr (KPair) aiv_w13_stream_kpair_n320(w13_base, expert, col, lane, lo_lut, hi_lut);
                else                 aiv_w13_stream_k128<W13_N320>(w13_base, expert, col, lane, lo_lut, hi_lut);
                // Overlap W2 j=0,1 + coeff prime on MTE2 with W13 SwiGLU + quant + GM store!
                if (!more) aiv_prime_w2_two(w2_base, coeff_base, ids[0], used, block, lane, row);
                wait_intra_block(PIPE_V, W13_RES_READY);
                if (lane == 0) {
                    aiv_w13_epilogue_store<128>(payload_base, backing_base, slot, col, W13_RES_K128_UB, 12288, W13_EPI_K128_UB);
                } else {
                    aiv_w13_epilogue_store<192>(payload_base, backing_base, slot, col + 128, W13_RES_K128_UB, 12288, W13_EPI_K128_UB);
                }
                if (more) set_intra_block(PIPE_V, W13_RES_FREE);
            } else {
                const int col = large_panels * W13_N320 + (panel - large_panels) * W13_N256;
                if constexpr (KPair) {
                    aiv_w13_stream_kpair_n256(w13_base, expert, col, lane, lo_lut, hi_lut);
                    if (!more) aiv_prime_w2_two(w2_base, coeff_base, ids[0], used, block, lane, row);
                    wait_intra_block(PIPE_V, W13_RES_READY);
                    aiv_w13_epilogue_store<128>(payload_base, backing_base, slot, col + lane * 128, W13_RES_K256_UB, 8192, W13_EPI_K256_UB);
                } else {
                    aiv_w13_stream_k128<W13_N256>(w13_base, expert, col, lane, lo_lut, hi_lut);
                    if (!more) aiv_prime_w2_two(w2_base, coeff_base, ids[0], used, block, lane, row);
                    wait_intra_block(PIPE_V, W13_RES_READY);
                    aiv_w13_epilogue_store<128>(payload_base, backing_base, slot, col + lane * 128, W13_RES_K128_UB, 12288, W13_EPI_K128_UB);
                }
                if (more) set_intra_block(PIPE_V, W13_RES_FREE);
            }
        }
    } else if (used > 0) {
        // Idle W13 clusters (e.g. c=27..31 on E=3): prime W2 j=0,1 + coeff ahead of SYNCALL!
        aiv_prime_w2_two(w2_base, coeff_base, ids[0], used, block, lane, row);
    }

    // Drain MTE3 (W13 GM stores) + MTE2 (W2 j=0,1 + coeff prime) before global MIX sync!
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    SYNCALL<SyncCoreType::Mix>();

    // Phase 2: W2 (j=0,1 + coeff[0..used-1] ALREADY in UB!)
    __gm__ BF16* partial_base = ptr_of<BF16>(args, ARG_PARTIAL);
    const int64_t wire_row = args[ARG_WIRE_ROW];

    if (used == 0) {
        wait_intra_block(PIPE_V, W2_RES_SHARED);
        aiv_w2_store_wire(partial_base, wire_row, row, block, W2_PARTIALS_UB);
        set_intra_block(PIPE_V, W2_RES_FREE);
        pipe_barrier(PIPE_ALL);
        return;
    }

    const int total_steps = used * W2_PACKETS;

    // j=0,1 are ALREADY in UB (drained before SYNCALL)! Mark ready and load j=2..5!
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(LocalContract::Events::k0));
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(LocalContract::Events::k1));
    for (int pj = 2; pj < W2_RAW_SLOTS && pj < total_steps; ++pj)
        aiv_load_w2_step(w2_base, ids, block, lane, pj, pj);

    using VecW2 = Tile<TileType::Vec, float, HALF_M, W2_N, BLayout::RowMajor, HALF_M, W2_N, SLayout::NoneBox, 512>;

    // Unified non-blocking interleaved combine (all E=1..6!):
    // - Stream ALL packets continuously without waiting on expert boundaries;
    // - Retire Shared at step=2 (100% hidden behind slot 0 MTE2/Cube);
    // - Retire expert (slot-1) at step=slot*9+2 (100% hidden behind slot MTE2/Cube);
    // - Only the final expert (used-1) combine + BF16 RINT + store sits on exit tail!
    for (int step = 0; step < total_steps; ++step) {
        aiv_stream_w2_step(w2_base, ids, block, lane, step, total_steps, lo_lut, hi_lut);
        if (step == 2) {
            wait_intra_block(PIPE_V, W2_RES_SHARED);
            VecW2 shared_t; TASSIGN(shared_t, W2_PARTIALS_UB);
            VecW2 total_t;  TASSIGN(total_t, W2_TOTAL_UB);
            TMOV(total_t, shared_t);
        } else if (step >= W2_PACKETS && (step % W2_PACKETS) == 2) {
            const int prev_slot = (step / W2_PACKETS) - 1;
            const int pbank = prev_slot & 1;
            wait_intra_block(PIPE_V, W2_RES_EVEN + pbank);
            aiv_w2_combine_slot(prev_slot, W2_PARTIALS_UB + (uint64_t)(1 + pbank) * W2_RESULT_SLOT);
        }
    }
    for (int i = 0; i < W2_L1_STAGES && i < total_steps; ++i)
        wait_intra_block(PIPE_MTE3, W2_FREE + ((total_steps - 1 - i) % W2_L1_STAGES));
    wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(LocalContract::Events::k0));
    wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(LocalContract::Events::k1));

    // Retire ONLY the final expert (used - 1) on exit tail + BF16 RINT + GM store!
    const int last_slot = used - 1;
    const int lbank = last_slot & 1;
    wait_intra_block(PIPE_V, W2_RES_EVEN + lbank);
    aiv_w2_combine_slot(last_slot, W2_PARTIALS_UB + (uint64_t)(1 + lbank) * W2_RESULT_SLOT);
    set_intra_block(PIPE_V, W2_RES_FREE);
    aiv_w2_store_wire(partial_base, wire_row, row, block, W2_TOTAL_UB);
    pipe_barrier(PIPE_ALL);
}

#endif // __DAV_VEC__

} // namespace mk2_fused
