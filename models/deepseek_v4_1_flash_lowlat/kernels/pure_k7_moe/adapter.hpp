// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Included once per PyPTO argument layout, after the mesh and HC helpers.
namespace {
namespace leaf = ::track3::moe;
namespace hybrid = ::track3::moe::hybrid_kernel;
namespace route = ::dsv41_k7::runtime::native_route;
namespace shape = ::dsv41_k7::moe::hybrid;
using TargetTrace = ::dsv41_k7::runtime::TargetTrace;
constexpr int Dictionary = 8, DictionaryLocal = 2;
constexpr int GateTicket = 6, PlanTicket = 7;
#if defined(PAIRED_FFN) && !defined(FRESH_FFN)
// AIC and AIV FFTS have independent banks. W13 and W2 use the low
// ten V0 credits, RawRelease and ActivationLocal. V1 never restores.
constexpr unsigned CubeEvents = (1u << MOE_AIC_GATE_DONE) | (1u << MOE_AIC_SHARED_DONE) | (1u << MOE_AIC_HC_DONE);
constexpr unsigned VectorEvents = (1u << Dictionary) | (1u << MOE_AIV_ROUTE_DONE) | (1u << MOE_AIV_PLAN_DONE) |
    (1u << MOE_AIV_MESH_DONE) | (1u << MOE_AIV_NORM_DONE) | (1u << MOE_AIV_BF16_NORM_DONE) |
    (1u << hybrid::EarlyActivation) | (1u << dsv41_k7::runtime::t8::Activation);
constexpr unsigned V0Events = 0x3ffu | (1u << shape::RawRelease) | (1u << dsv41_k7::runtime::t8::ActivationLocal) |
    (1u << GateTicket) | (1u << PlanTicket) | (1u << MOE_LOCAL_BF16_NORM_READY) |
    (1u << MOE_LOCAL_RESIDUAL_READY) | (1u << MOE_LOCAL_NORM_READY);
constexpr unsigned V1Events = (1u << DictionaryLocal) | (1u << leaf::SharedReady) | (1u << MOE_LOCAL_SHARED_READY) |
    (1u << MOE_LOCAL_HC_READY) | (1u << shape::W2PreloadFlag) | (1u << dsv41_k7::runtime::t8::PrefixLocal) |
    (1u << dsv41_k7::runtime::t8::InsertLocal) | (1u << dsv41_k7::runtime::t8::InsertRest);
static_assert((CubeEvents & k7_mla::CubeMask) == 0 && (VectorEvents & k7_mla::VectorMask) == 0);
static_assert((V0Events & k7_mla::Lane0) == 0 && (V1Events & k7_mla::Lane1) == 0);
static_assert((V1Events & (1u << reuse_pair::ObTicket)) == 0);
#endif

__aicore__ inline __gm__ int64_t* target_packet(Args args, int layer) {
    auto base = data<uint8_t>(args, COLLAPSED);
    return reinterpret_cast<__gm__ int64_t*>(base + k7_moe::Packet + layer * k7_moe::PacketBytes);
}

#if defined(__DAV_VEC__)
__aicore__ inline void bind_target(Args args, __gm__ int64_t* packet) {
    auto base = data<uint8_t>(args, COLLAPSED);
    auto put = [=](int i, __gm__ uint8_t* ptr) __aicore__ {
        st_dev(reinterpret_cast<uint64_t>(ptr), reinterpret_cast<__gm__ uint64_t*>(packet + i), 0);
    };
    put(leaf::Weight, data<uint8_t>(args, W2));
    put(leaf::WeightScale, data<uint8_t>(args, S2));
    put(leaf::ExpertIndex, base + IDS);
    put(grouped_w13::Weight, data<uint8_t>(args, W13));
    put(grouped_w13::WeightScale, data<uint8_t>(args, S13));
    put(grouped_w13::Lut, base + k7_moe::Lut);
    put(leaf::Experts, base + COUNT);
    put(leaf::RouteMask, base + k7_moe::Masks);
    put(10, base + SHARED_X);
    put(11, base + SHARED_SX);
    put(12, data<uint8_t>(args, SHARED_W));
    put(13, data<uint8_t>(args, SHARED_SW));
    put(leaf::RouteWeights, base + COEFF);
    // Fused Engram consumers have private ring slots just like the
    // other H1 transitions. Keep the pair ABI at the LM boundary.
    auto wire = hc_output(args);
#if defined(K7_BLOCK) || defined(FRESH_FFN)
    const int next = static_cast<int>(args[EPOCH]) + 1;
    if (next == 3 || next == 29)
        wire = hc_slot(args, next, ld_dev(hc_tag(args, next) + 16, 0));
#endif
    put(leaf::Wire, reinterpret_cast<__gm__ uint8_t*>(wire));
    put(leaf::Activation, base + k7_moe::Y4);
    put(leaf::ActivationScale, base + k7_moe::YScale);
    put(grouped_w13::X4, base + k7_moe::X4);
    put(grouped_w13::XScale, base + k7_moe::XScale);
    put(shape::PlanArg, base + k7_moe::Plan);
    put(shape::ScheduleArg, base + k7_moe::Schedule);
    auto words = reinterpret_cast<__gm__ uint64_t*>(packet);
    st_dev(uint64_t{1}, words + leaf::RunW13, 0);
    st_dev(uint64_t{0}, words + leaf::WireRow, 0);
    st_dev(dsv41_k7::moe::kW2BurstLayout, words + dsv41_k7::moe::kW2BurstLayoutArg, 0);
    st_dev(uint64_t{shape::Record}, words + shape::RecordArg, 0);

    constexpr int sel = k7_moe::Select / 8, cmp = k7_moe::Compact / 8;
    put(sel, base + LOGITS);
    put(sel + 1, reinterpret_cast<__gm__ uint8_t*>(data<float>(args, BIAS)));
    put(sel + 2, base + ROW_IDS);
    put(sel + 3, base + ROW_WEIGHTS);
    put(cmp, base + ROW_IDS);
    put(cmp + 1, base + ROW_WEIGHTS);
    put(cmp + 2, base + IDS);
    put(cmp + 3, base + k7_moe::Masks);
    put(cmp + 4, base + COEFF);
    put(cmp + 5, base + COUNT);
    dsb(DSB_DDR);
}

// PyPTO partitions H0 into 512/768-column pairs or 128-column strips.
// The native front consumes one 640-column stripe and 20 exponent bytes.
__aicore__ inline void dictionary(Args args, __gm__ int64_t* packet, int v, TargetTrace& trace) {
    const int row = v % 8, stripe = v / 8;
    Vec<uint8_t, 1, 640> x;
    load_vec<uint8_t, 1, 640>(x, trace.h0_payload, data<uint8_t>(args, X) + row * 5120 + stripe * 640);
    auto sx = data<uint8_t>(args, SX);
#ifdef PAIRED_FFN
    constexpr bool row_scales = true;
#else
    const bool row_scales = direct_hc(args, static_cast<int>(args[EPOCH]));
#endif
    if (row_scales) {
        Tile<TileType::Vec, uint8_t, 1, 32, BLayout::RowMajor, 1, 20> codes;
        load_vec<uint8_t, 1, 20>(codes, trace.h0_scales, sx + row * 160 + stripe * 20);
    } else {
        Vec<uint16_t, 1, 160> zz;
        Vec<uint16_t, 1, 16> codes;
        TASSIGN(codes, trace.h0_scales);
        load_vec<uint16_t, 1, 160>(zz, 34816, reinterpret_cast<__gm__ uint16_t*>(sx) + stripe * 160);
        PtoSetWaitFlag<PIPE_MTE2, PIPE_S>();
#pragma unroll
        for (int pair = 0; pair < 10; ++pair)
            codes.SetValue(pair, zz.GetValue(pair * 16 + row));
        PtoSetWaitFlag<PIPE_S, PIPE_V>();
    }
    hybrid::hybrid_front::prepare(packet, v, trace, false);
}

// Shared W13 already publishes BF16. Widen the eight live rows
// directly in gateMx order, masking the 32-column final panel. Keep
// the same 16-row zero suffix and the original FP32 OCP encoder.
__tf__ __aicore__ inline void shared_gate(__ubuf__ BF* gate, __ubuf__ BF* up, uint16_t tail) {
    constexpr uint16_t activeRows = 8, rows = 16;
    auto y = (__ubuf__ float*)20480;
    auto m = (__ubuf__ float*)24576;
    auto r = (__ubuf__ float*)24832;
    auto q = (__ubuf__ uint8_t*)25088;
    auto e = (__ubuf__ uint8_t*)26112;
    __VEC_SCOPE__ {
        MaskReg all = pset_b32(PAT_ALL), low = pset_b32(PAT_VL32), high;
        pxor(high, all, low, all);
        vector_f32 pos, neg, one;
        vbr(pos, 10.0f);
        vbr(neg, -10.0f);
        vbr(one, 1.0f);
        vector_f32 pad;
        vbr(pad, 0.0f);
        for (uint16_t i = 0; i < activeRows; ++i) {
            vector_f32 g, u, t, sig, z, absz, lo, hi;
            vector_bf16 a, b;
            vlds(a, gate, i * 64, UNPK_B16);
            vlds(b, up, i * 64, UNPK_B16);
            if (tail) {
                vsel((vector_u32&)a, (vector_u32&)a, (vector_u32&)pad, low);
                vsel((vector_u32&)b, (vector_u32&)b, (vector_u32&)pad, low);
            }
            vcvt(g, a, all, PART_EVEN);
            vcvt(u, b, all, PART_EVEN);
            vmin(g, g, pos, all, MODE_ZEROING);
            vmin(u, u, pos, all, MODE_ZEROING);
            vmax(u, u, neg, all, MODE_ZEROING);
            vmuls(t, g, -1.0f, all, MODE_ZEROING);
            vexp(t, t, all, MODE_ZEROING);
            vadd(t, t, one, all, MODE_ZEROING);
            vdiv(sig, one, t, all, MODE_ZEROING);
            vmul(z, g, sig, all, MODE_ZEROING);
            vmul(z, z, u, all, MODE_ZEROING);
            vsts(z, y, i * 64, NORM_B32, all);
            vabs(absz, z, all);
            vcmax(lo, absz, low);
            vcmax(hi, absz, high);
            vsts(lo, m, 2 * i, ONEPT_B32, all);
            vsts(hi, m + 1, 2 * i, ONEPT_B32, all);
        }
        vector_f32 zero;
        vbr(zero, 0.0f);
        for (uint16_t i = activeRows; i < rows; ++i) {
            vsts(zero, y, i * 64, NORM_B32, all);
            vsts(zero, m, 2 * i, ONEPT_B32, all);
            vsts(zero, m + 1, 2 * i, ONEPT_B32, all);
        }
        mem_bar(VST_VLD);
        TQuant_MXFP8_F32_Quantize<QuantScaleAlg::OCP, rows, 64>(
            y, e, q, m, r, rows, 1, rows * 2, 64, rows * 64, low, high);
    }
}

__aicore__ inline void shared_activation(Args args, int panel) {
    Vec<BF, 8, 64> gate, up;
    load_vec<BF, 8, 64, 320>(gate, 0, data<BF>(args, GATE) + panel * 64);
    load_vec<BF, 8, 64, 320>(up, 2048, data<BF>(args, UP) + panel * 64);
    loaded();
    const auto saved = get_ctrl();
    set_ctrl(uint64_t{1} << 50);
    shared_gate(gate.data(), up.data(), panel == 4);
    set_ctrl(saved);
    Vec<int8_t, 16, 64> packed;
    Vec<uint8_t, 1, 32> exponents;
    TASSIGN(packed, 25088);
    TASSIGN(exponents, 26112);
    computed();
    store_vec<int8_t, 16, 64, 320>(data<int8_t>(args, SHARED_X) + panel * 64, packed);
    store_vec<uint8_t, 1, 32>(data<uint8_t>(args, SHARED_SX) + panel * 32, exponents);
}

struct Coefficients {
    Args args;
    __aicore__ inline void operator()(int owner, int) const {
        // The six W2 head panels start at 12 KiB, above Sinkhorn scratch.
        if (owner < 4) {
            set_ctrl(sbitset0(get_ctrl(), 60));
            sinkhorn<4>(args, owner * 4);
            set_ctrl(sbitset1(get_ctrl(), 60));
        }
    }
};

#ifdef PAIRED_FFN
#include "../pure_k7_mla/direct_norm.hpp"
static_assert(MOE_AIV_BF16_NORM_DONE == 7 && MOE_LOCAL_BF16_NORM_READY == 8);
#endif

__aicore__ inline void target_vector(Args args, int worker, int layer) {
    const int lane = get_sub_block_id(args), v = 2 * worker + lane;
    set_mask_norm();
    set_vector_mask(-1, -1);
    set_ctrl(sbitset0(get_ctrl(), 60));
    auto packet = target_packet(args, layer);
#if !defined(K7_RESIDENT_GROUP) && !defined(FRESH_FFN)
    if (v == 0) bind_target(args, packet);
#endif
#ifdef PAIRED_FFN
    const int hops = args.iteration + 1 == args.count ? args.count : 0;
#ifdef K7_RESIDENT_GROUP
    constexpr int HcStart = 18;
#else
    constexpr int HcStart = 22;
#endif
    direct_norm<HcStart, HcStart + 4, 32, MOE_LOCAL_RESIDUAL_READY, MOE_LOCAL_NORM_READY,
                MOE_AIV_MESH_DONE, MOE_AIV_NORM_DONE>(
        args, v, data<float>(args, ATTN_PRE), data<BF>(args, NORMALIZED), hops);
#else
    mesh_normalize_tickets<22, 26, 0, 32, MOE_LOCAL_RESIDUAL_READY, MOE_LOCAL_NORM_READY,
                           MOE_AIV_BF16_NORM_DONE, MOE_LOCAL_BF16_NORM_READY, 12,
                           MOE_AIV_MESH_DONE, MOE_AIV_NORM_DONE>(
        args, v, 8, data<float>(args, ATTN_PRE), data<float>(args, ATTN_POST),
        data<float>(args, ATTN_COMB), data<BF>(args, NORMALIZED), true);
#endif
    TargetTrace trace;
#ifdef PAIRED_FFN
    // V1 acquired both Shared X and the dictionary on NormDone.
    // The Cube's scalar packet reader observes the same completion.
    if (lane) set_intra_block(PIPE_MTE2, DictionaryLocal);
#else
    PtoSetWaitFlag<PIPE_MTE3, PIPE_MTE2>();
    PtoSetWaitFlag<PIPE_MTE2, PIPE_S>();
    dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
    dsb(DSB_DDR);
    dictionary(args, packet, v, trace);
    mega_sync::aiv_signal<Dictionary>();
#endif
    if (lane == 0) {
        wait_intra_block(PIPE_MTE2, GateTicket);
        if (worker < 8) {
            auto select = reinterpret_cast<uint64_t>(packet + k7_moe::Select / 8);
            route::top6<true>(select, worker, route::stage_bias(select, worker));
        }
        mega_sync::aiv_signal<MOE_AIV_ROUTE_DONE>();
#ifndef PAIRED_FFN
        mega_sync::aiv_wait<Dictionary, PIPE_MTE3>();
#endif
        mega_sync::aiv_wait<MOE_AIV_ROUTE_DONE, PIPE_MTE2>();
        if (worker == 0) route::compact<true>(reinterpret_cast<uint64_t>(packet + k7_moe::Compact / 8));
        mega_sync::aiv_signal<MOE_AIV_PLAN_DONE>();
        mega_sync::aiv_forward_to_aic_scalar<MOE_AIV_PLAN_DONE, PlanTicket>(true);
    } else {
        mega_sync::aiv_signal<MOE_AIV_ROUTE_DONE>();
#ifndef PAIRED_FFN
        mega_sync::aiv_forward_to_aic<Dictionary, DictionaryLocal>(true);
#endif
#ifdef PAIRED_FFN
        if (v == 63) compute_inv_rms(args, 8);
#endif
        wait_intra_block(PIPE_MTE2, MOE_LOCAL_SHARED_READY);
        if (worker < 5) shared_activation(args, worker);
        mega_sync::aiv_signal<MOE_AIV_PLAN_DONE>();
        mega_sync::aiv_wait<MOE_AIV_ROUTE_DONE, PIPE_MTE2>();
        wait_intra_block(PIPE_MTE2, MOE_LOCAL_HC_READY);
        PtoSetWaitFlag<PIPE_MTE3, PIPE_MTE2>();
        set_ctrl(sbitset1(get_ctrl(), 60));
        hybrid::issue_w2_head(packet, worker, data<int32_t>(args, ROW_IDS));
        mega_sync::aiv_wait<MOE_AIV_PLAN_DONE, PIPE_S>();
    }
    dsb(DSB_DDR);
    auto count = ld_dev(data<uint32_t>(args, COUNT), 0);
    if (count < 6 || count > 48) trap();
    set_ctrl(sbitset1(get_ctrl(), 60));
    hybrid::HybridTrace timing{trace, uint16_t(layer), uint16_t(count), 0};
    if (lane == 0)
        hybrid::execute<1>(packet, worker, 1, count, timing, Coefficients{args});
    else
        hybrid::execute<2>(packet, worker, 2, count, timing, Coefficients{args});
}
#endif

#if defined(__DAV_CUBE__)
#ifdef K7_RESIDENT_GROUP
// The gate weight was fetched during the attention merge. OB has
// retired both B banks and returned its low L1 region to the gate X.
// Preserve the original five K1024 pairs and first-pair prestage.
static_assert(GATE_W - NORM_WEIGHT == reuse_pair::GateIndex);
static_assert(16 * 5120 * sizeof(BF) <= reuse_pair::GateBase);
__aicore__ inline void resident_gate(Args args, int worker) {
    constexpr int N = 32, Experts = 384, active = 8;
    Transposed<BF, 5120, N> resident(N);
    TASSIGN(resident, reuse_pair::GateBase);
    Tile<TileType::Right, BF, 512, N, BLayout::RowMajor, 512, N, SLayout::ColMajor, 512> w0, w1;
    TASSIGN(w0, 0);
    TASSIGN(w1, 32768);
    TEXTRACT(w0, resident, 0, 0);
    TEXTRACT(w1, resident, 512, 0);
    mega_sync::aic_wait_aiv0<MOE_LOCAL_BF16_NORM_READY, PIPE_MTE2>();
    // Load NORMALIZED in three pipelined chunks so pair 0 starts after the first 20%.
    auto norm = data<BF>(args, NORMALIZED);
    NZMat<BF, 16, 1024> x0(active);
    NZMat<BF, 16, 2048> x1(active), x2(active);
    TASSIGN(x0, 0);
    TASSIGN(x1, 16 * 1024 * static_cast<int>(sizeof(BF)));
    TASSIGN(x2, 16 * 3072 * static_cast<int>(sizeof(BF)));
    load_rows<BF, 1024, 5120>(x0, norm, active);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    load_rows<BF, 2048, 5120>(x1, norm + 1024, active);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
    load_rows<BF, 2048, 5120>(x2, norm + 3072, active);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);

    NZMat<BF, 16, 5120> x(active);
    Transposed<BF, 5120, N> w(N);
    TASSIGN(x, 0);
    TASSIGN(w, reuse_pair::GateBase);
    Tile<TileType::Acc, float, 16, N, BLayout::ColMajor, -1, N, SLayout::RowMajor, 1024> acc(active);
    TASSIGN(acc, 0);
    using LeftPair = Tile<TileType::Left, BF, 16, 1024, BLayout::ColMajor, -1, 1024, SLayout::RowMajor, 512,
                          PadValue::Null, CompactMode::Normal>;
    using LeftHalf = Tile<TileType::Left, BF, 16, 512, BLayout::ColMajor, -1, 512, SLayout::RowMajor, 512,
                          PadValue::Null, CompactMode::Normal>;
    using RightHalf = Tile<TileType::Right, BF, 512, N, BLayout::RowMajor, 512, N, SLayout::ColMajor, 512>;
#pragma unroll
    for (int pair = 0; pair < 5; ++pair) {
        const int a_off = (pair & 1) * 32768;
        LeftPair a_pair(active);
        LeftHalf lo(active), hi(active);
        RightHalf b0, b1;
        TASSIGN(a_pair, a_off);
        TASSIGN(lo, a_off);
        TASSIGN(hi, a_off + 16384);
        TASSIGN(b0, 0);
        TASSIGN(b1, 32768);
        if (pair == 0) wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        if (pair == 1) wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
        if (pair == 3) wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        TEXTRACT(a_pair, x, 0, pair * 1024);
        if (pair > 0) {
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
            TEXTRACT(b0, w, pair * 1024, 0);
        }
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
        if (pair == 0)
            TMATMUL(acc, lo, b0);
        else
            TMATMUL_ACC(acc, acc, lo, b0);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        if (pair > 0) {
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
            TEXTRACT(b1, w, pair * 1024 + 512, 0);
        }
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
        TMATMUL_ACC(acc, acc, hi, b1);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    }
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    ND<float, 16, N, Experts> gm(data<float>(args, LOGITS) + worker * N);
    TSTORE(gm, acc);
}

#endif

__aicore__ inline void target_cube(Args args, int worker, int layer) {
    set_ctrl(sbitset0(get_ctrl(), pto::MAD_MODE_BIT));
#ifdef K7_RESIDENT_GROUP
    const int panel = reuse_pair::panel_id(worker);
    const bool gate = reuse_pair::gate_owner(worker);
    const bool shared = !(worker & 4) && panel < 10;
    const int split = reuse_pair::hc_projection(worker) ? reuse_pair::hc_split(worker) : -1;
#else
    const bool gate = worker < 12;
    const int panel = worker - 12;
    const bool shared = unsigned(panel) < 10;
    const int split = worker - 22;
#endif
    const bool hc = unsigned(split) < 4;
    if (!gate) mega_sync::aic_signal<MOE_AIC_GATE_DONE>();
    if (!shared) mega_sync::aic_signal<MOE_AIC_SHARED_DONE>();
    if (!hc) mega_sync::aic_signal<MOE_AIC_HC_DONE>();
    if (gate) {
#ifdef K7_RESIDENT_GROUP
        resident_gate(args, panel);
#else
        load_gate(args, worker, 8);
        mega_sync::aic_wait_aiv0<MOE_LOCAL_BF16_NORM_READY, PIPE_MTE2>();
        gate_project<32, 384>(args, worker, 8);
#endif
        mega_sync::aic_signal<MOE_AIC_GATE_DONE>();
    } else if (shared) {
        load_shared_w13(args, panel);
    } else if (hc) {
        preload_hc<0, 3>(args, split);
        preload_hc<7, 10, HC_LAST_BASE>(args, split);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    }
    mega_sync::aic_forward_to_aiv<MOE_AIC_GATE_DONE, GateTicket, true, false>();
    if (hc) {
        mega_sync::aic_wait_aiv0<MOE_LOCAL_RESIDUAL_READY, PIPE_MTE2>();
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        HcAcc acc(8);
        TASSIGN(acc, 0);
        hc_slice<HC_WEIGHT_BASE>(args, split, 8, acc, 0, 3, false);
        hc_slice(args, split, 8, acc, 3, 7, false);
        hc_slice<HC_LAST_BASE>(args, split, 8, acc, 7, 10, true);
        mega_sync::aic_signal<MOE_AIC_HC_DONE>();
    }
    mega_sync::aic_wait_aiv0<MOE_LOCAL_NORM_READY, PIPE_MTE2>();
    if (shared) {
        Mat<16, 5120> x;
        ScaleA<5120> sx;
        load_x<SHARED_X_TMP>(args, x, sx, direct_hc(args, static_cast<int>(args[EPOCH])));
        if (panel % 5 == 4)
            shared_project<32>(args, panel, x, sx);
        else
            shared_project<64>(args, panel, x, sx);
        mega_sync::aic_signal<MOE_AIC_SHARED_DONE>();
    }
    mega_sync::aic_forward_to_aiv<MOE_AIC_SHARED_DONE, MOE_LOCAL_SHARED_READY, false, true>();
    mega_sync::aic_forward_to_aiv<MOE_AIC_HC_DONE, MOE_LOCAL_HC_READY, false, true>();
    // Retire the prolog's last L1, L0 and FIX reads before the leaf reuses them.
    PtoSetWaitFlag<PIPE_MTE1, PIPE_MTE2>();
    PtoSetWaitFlag<PIPE_M, PIPE_MTE1>();
    PtoSetWaitFlag<PIPE_FIX, PIPE_M>();
    wait_intra_block(PIPE_S, DictionaryLocal + 16);
    dsb(DSB_DDR);
    auto packet = target_packet(args, layer);
#ifdef PAIRED_FFN
    // The compact IDs and packed row commands are the only mutable
    // scalar lines. Retire them before acquiring the next PlanTicket.
    auto base = data<uint8_t>(args, COLLAPSED);
    static_assert(IDS % 64 == 0 && k7_moe::Masks % 64 == 0 && k7_moe::Masks + 256 <= k7_moe::X4);
#pragma unroll
    for (int i = 0; i < 48 * 4; i += 64) {
        dcci(base + IDS + i, SINGLE_CACHE_LINE);
        dcci(base + k7_moe::Masks + i, SINGLE_CACHE_LINE);
    }
    dcci(base + k7_moe::Masks + 192, SINGLE_CACHE_LINE);
#else
    // Standalone callers reuse the same packet slot between launches.
    dcci((__gm__ void*)0, ENTIRE_DATA_CACHE);
    dsb(DSB_DDR);
#endif
    const hybrid::W13Dispatch dispatch(packet);
    if (!dispatch.configured) trap();
    hybrid::shared_pipeline::load<false, true>(packet + 1, worker * 160);
    grouped_w13::load_x4<48, true>(packet);
    hybrid::shared_pipeline::stage_weights();
    const bool preloaded = shape::is_prefix_owner(worker) &&
                           dispatch.preload_prefix(worker, data<int32_t>(args, ROW_IDS));
    mega_sync::aic_wait_aiv0<PlanTicket, PIPE_S>();
    dsb(DSB_DDR);
    const auto count = ld_dev(data<uint32_t>(args, COUNT), 0);
    if (count < 6 || count > 48) trap();
    TargetTrace trace;
    hybrid::HybridTrace timing{trace, uint16_t(layer), uint16_t(count), 0};
    dispatch.launch(packet, worker, count, preloaded);
    hybrid::execute(packet, worker, 0, count, timing, nullptr, preloaded);
}
#endif
} // namespace
