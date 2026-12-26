// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#ifndef MEGA_MOE_PROLOG_VF_DEFINED
#define MEGA_MOE_PROLOG_VF_DEFINED

#if defined(__DAV_VEC__)
namespace pto {
template <uint16_t TopK, uint16_t Chunks, class Row, class Ids, class Weights>
__tf__ PTO_INTERNAL OP_NAME(TADD) OP_TYPE(element_wise)
void routeRowVF(typename Ids::TileDType __out__ ids, typename Weights::TileDType __out__ weights,
                typename Row::TileDType __out__ scores, typename Row::TileDType __in__ raw,
                typename Row::TileDType __in__ bias) {
    auto index = (__ubuf__ uint32_t*)__cce_get_tile_ptr(ids);
    auto out = (__ubuf__ float*)__cce_get_tile_ptr(weights);
    auto x = (__ubuf__ float*)__cce_get_tile_ptr(raw);
    auto b = (__ubuf__ float*)__cce_get_tile_ptr(bias);
    auto s = (__ubuf__ float*)__cce_get_tile_ptr(scores);
    __VEC_SCOPE__ {
        MaskReg all = pset_b32(PAT_ALL);
        vector_f32 zero, one;
        vbr(zero, 0.0f);
        vbr(one, 1.0f);
#pragma unroll 2
        for (uint16_t i = 0; i < Chunks; ++i) {
            vector_f32 value, halfExp, t, p, c, negative, positive, score;
            MaskReg above;
            vlds(value, x, i * 64, NORM);
            vcmps_gt(above, value, 0.0f, all);
            vabs(halfExp, value, all);
            vmuls(halfExp, halfExp, -0.5f, all, MODE_ZEROING);
            vexp(halfExp, halfExp, all, MODE_ZEROING);
            vmul(t, halfExp, halfExp, all, MODE_ZEROING);
            vsub(t, one, t, all, MODE_ZEROING);
            vbr(p, 0.000471802573883906f);
            vbr(c, -0.0004226923920214176f);
            vmula(c, p, t, all, MODE_ZEROING);
            vbr(p, -8.536428504157811e-05f);
            vmula(p, c, t, all, MODE_ZEROING);
            vbr(c, 0.002192076062783599f);
            vmula(c, p, t, all, MODE_ZEROING);
            vbr(p, 0.000292900949716568f);
            vmula(p, c, t, all, MODE_ZEROING);
            vbr(c, 0.004986039828509092f);
            vmula(c, p, t, all, MODE_ZEROING);
            vbr(p, 0.011144610121846199f);
            vmula(p, c, t, all, MODE_ZEROING);
            vbr(c, 0.03287079185247421f);
            vmula(c, p, t, all, MODE_ZEROING);
            vbr(p, 0.11599518358707428f);
            vmula(p, c, t, all, MODE_ZEROING);
            vbr(c, 0.8325546383857727f);
            vmula(c, p, t, all, MODE_ZEROING);
            vmul(negative, halfExp, c, all, MODE_ZEROING);
            vmax(positive, value, zero, all, MODE_ZEROING);
            vmula(positive, negative, negative, all, MODE_ZEROING);
            vsqrt(positive, positive, all, MODE_ZEROING);
            vsel(score, positive, negative, above);
            vsts(score, s, i * 64, NORM_B32, all);
        }

        // Keep all biased chunks in registers and gather the unmodified scores once.
        vector_f32 biased[Chunks];
        vector_u32 lane, expert[Chunks];
        vci((vector_s32&)lane, 0, INC_ORDER);
        mem_bar(VST_VLD);
#pragma unroll
        for (uint16_t i = 0; i < Chunks; ++i) {
            vector_f32 score, correction;
            vlds(score, s, i * 64, NORM);
            vlds(correction, b, i * 64, NORM);
            vadd(biased[i], score, correction, all, MODE_ZEROING);
            vadds(expert[i], lane, uint32_t(i * 64), all, MODE_ZEROING);
        }

        MaskReg full = pset_b32(PAT_VL8), selected, positive;
        vector_u32 winners;
        vector_f32 removed;
        vbr(winners, 0u);
        vbr((vector_u32&)removed, 0xff800000u);  // FP32 negative infinity.
        for (uint16_t rank = 0; rank < TopK; ++rank) {
            // Strict comparisons preserve the earliest chunk at each lane.
            vector_f32 best = biased[0];
            vector_u32 bestId = expert[0];
#pragma unroll
            for (uint16_t i = 1; i < Chunks; ++i) {
                MaskReg better;
                vcmp_gt(better, biased[i], best, all);
                vsel(best, biased[i], best, better);
                vsel(bestId, expert[i], bestId, better);
            }
            // Across lanes, take the smallest absolute expert ID tied for the maximum.
            vector_f32 maximum;
            vector_u32 winner;
            MaskReg tied, dest;
            vcmax(maximum, best, all, MODE_ZEROING);
            vdup(maximum, maximum, all, POS_LOWEST, MODE_ZEROING);
            vcmp_eq(tied, best, maximum, all);
            vcmin(winner, bestId, tied, MODE_ZEROING);
            vdup(winner, winner, all, POS_LOWEST, MODE_ZEROING);
            vcmps_eq(dest, lane, uint32_t(rank), full);
            vsel(winners, winner, winners, dest);
#pragma unroll
            for (uint16_t i = 0; i < Chunks; ++i) {
                MaskReg hit;
                vcmp_eq(hit, expert[i], winner, all);
                vsel(biased[i], removed, biased[i], hit);
            }
        }

        vsts(winners, index, 0, NORM_B32, full);
        vcmps_lt(selected, lane, uint32_t(TopK), full);
        vector_f32 value, total;
        vgather2(value, s, winners, selected);
        vsel(value, value, zero, selected);
        // Preserve the eight-lane XOR reduction order with trailing zero lanes.
        total = value;
#pragma unroll
        for (uint16_t i = 0; i < 3; ++i) {
            vector_u32 bit, perm;
            vector_f32 other;
            vbr(bit, uint32_t(4 >> i));
            vxor(perm, lane, bit, full);
            vselr((vector_u32&)other, (vector_u32&)total, perm);
            vadd(total, total, other, full, MODE_ZEROING);
        }
        vcmps_gt(positive, total, 0.0f, full);
        vsel(total, total, one, positive);
        vmuls(value, value, 1.5f, full, MODE_ZEROING);
        vdiv(value, value, total, full, MODE_ZEROING);
        vsts(value, out, 0, NORM_B32, full);
    }
}

// Each expert's earliest lane owns its slot in the row-major TopK traversal.
template <uint16_t TopK, bool ClampSlots, class Ids, class Weights, class First, class Active, class Coeff, class Count>
__tf__ PTO_INTERNAL OP_NAME(TADD) OP_TYPE(element_wise)
void compactVF(typename Active::TileDType __out__ ids, typename Coeff::TileDType __out__ coeff,
               typename Count::TileDType __out__ count, typename First::TileDType __out__ first,
               typename Ids::TileDType __in__ rowIds, typename Weights::TileDType __in__ rowWeights,
               uint32_t lanes) {
    auto index = (__ubuf__ uint32_t*)__cce_get_tile_ptr(ids);
    auto out = (__ubuf__ float*)__cce_get_tile_ptr(coeff);
    auto size = (__ubuf__ uint32_t*)__cce_get_tile_ptr(count);
    auto map = (__ubuf__ uint32_t*)__cce_get_tile_ptr(first);
    auto ix = (__ubuf__ uint32_t*)__cce_get_tile_ptr(rowIds);
    auto weights = (__ubuf__ float*)__cce_get_tile_ptr(rowWeights);
    __VEC_SCOPE__ {
        MaskReg all = pset_b32(PAT_ALL), valid = CreatePredicate<float>(lanes), live, unique;
        vector_u32 lane, token, low, col, expert, earliest;
        vector_f32 value;
        vci((vector_s32&)lane, 0, INC_ORDER);
        vshrs(token, lane, 3, all, MODE_ZEROING);
        vbr(low, 7u);
        vand(col, lane, low, all, MODE_ZEROING);
        vcmps_lt(live, col, uint32_t(TopK), valid);
        vgather2(expert, ix, lane, live);
        vgather2(value, weights, lane, live);
#pragma unroll
        for (uint16_t i = 0; i < Ids::Cols / 8; ++i) {
            MaskReg row;
            vcmps_eq(row, token, uint32_t(Ids::Cols / 8 - 1 - i), live);
            vscatter(lane, map, expert, row);
            mem_bar(VST_VST);
        }
        mem_bar(VST_VLD);
        vgather2(earliest, map, expert, live);
        vcmp_eq(unique, earliest, lane, live);

        // Exclusive scan of the first occurrences. Lane 63 holds the final count.
        vector_u32 prefix, owner, offset;
        vbr(prefix, 0u);
        vusqz(prefix, unique);
        vselr(owner, prefix, earliest);
        vshls(offset, owner, 4, live, MODE_ZEROING);
        vadd(offset, offset, token, live, MODE_ZEROING);
        if constexpr (ClampSlots) {
            vcmps_lt(unique, prefix, uint32_t(Active::Cols), unique);
            vcmps_lt(live, owner, uint32_t(Active::Cols), live);
        }
        vscatter(expert, index, prefix, unique);
        vscatter(value, out, offset, live);
        vector_u32 last;
        vbr(last, 63u);
        vselr(prefix, prefix, last);
        if constexpr (ClampSlots) {
            vector_u32 limit;
            vbr(limit, uint32_t(Active::Cols));
            vmin(prefix, prefix, limit, all, MODE_ZEROING);
        }
        vsts(prefix, size, 0, NORM_B32, all);
    }
}
} // namespace pto
#endif
#endif

#ifdef MEGA_MOE_PROLOG_IMPL
namespace {
#if defined(__DAV_CUBE__)
constexpr int HC_LAST_BASE = HC_WEIGHT_BASE + 3 * HC_WEIGHT_BYTES;
static_assert(2 * HC_BANK_BYTES <= HC_LAST_BASE);
constexpr int GATE_X = 32 * 5120 * sizeof(BF);
constexpr int SHARED_SCALE = 64 * 5120;
constexpr int SHARED_X_TMP = SHARED_SCALE + 160 * 64;
constexpr int SHARED_END = SHARED_X_TMP + 16 * (5120 + 160);
static_assert(32 * 5120 * sizeof(BF) <= GATE_X && GATE_X + 16 * 5120 * sizeof(BF) <= 512 * 1024);
static_assert(64 * 5120 <= SHARED_SCALE && SHARED_SCALE + 160 * 64 <= SHARED_X_TMP);
static_assert(SHARED_END <= 512 * 1024);
// Phase 1's temporary overlaps routed X. sync_mix retires it before the phase 2 load.
static_assert(SHARED_X_TMP < X_BASE && X_BASE < SHARED_END && SHARED_END <= SX_BASE);

template <int N>
__aicore__ inline void shared_project(Args args, int panel, Mat<16, 5120>& x, ScaleA<5120>& sx) {
    Mat<5120, N> w;
    ScaleB<5120, N> sw;
    TASSIGN(w, 0);
    TASSIGN(sw, SHARED_SCALE);
    Acc<N> acc;
    TASSIGN(acc, 0);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    multiply<5120, 5120, 512, N, true>(x, sx, w, sw, acc, 0, 0, 0);
    for (int step = 1; step < 10; ++step)
        multiply<5120, 5120, 512, N, false>(x, sx, w, sw, acc, step * 512, step * 512, step & 1);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    ND<BF, 16, N, 320> gm(data<BF>(args, panel < 5 ? GATE : UP) + panel % 5 * 64);
    TSTORE(gm, acc);
}

template <int N, int Experts>
__aicore__ inline void gate_project(Args args, int worker, int active) {
    // Load NORMALIZED in three pipelined chunks so pair 0 starts after the first 20%.
    // L0B banks 0 and 1 were pre-extracted by load_gate during the mesh exchange.
    auto norm = data<BF>(args, NORMALIZED);
    NZMat<BF, 16, 1024> x0(active);
    NZMat<BF, 16, 2048> x1(active), x2(active);
    TASSIGN(x0, GATE_X);
    TASSIGN(x1, GATE_X + 16 * 1024 * static_cast<int>(sizeof(BF)));
    TASSIGN(x2, GATE_X + 16 * 3072 * static_cast<int>(sizeof(BF)));
    load_rows<BF, 1024, 5120>(x0, norm, active);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    load_rows<BF, 2048, 5120>(x1, norm + 1024, active);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
    load_rows<BF, 2048, 5120>(x2, norm + 3072, active);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);

    NZMat<BF, 16, 5120> x(active);
    Transposed<BF, 5120, N> w(N);
    TASSIGN(x, GATE_X);
    TASSIGN(w, 0);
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

__aicore__ inline void load_gate(Args args, int panel, int active) {
    NZMat<BF, 32, 5120> w(32);
    TASSIGN(w, 0);
    ND<BF, 32, 5120> gm(data<BF>(args, GATE_W) + panel * 32 * 5120);
    TLOAD<pto::TLoadL2Hint::NotAllocKeep>(w, gm);
    if (active > 0) {
        // Pre-stage pair-0 L0B banks while waiting for early BF16 normalized input.
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        Transposed<BF, 5120, 32> wt(32);
        TASSIGN(wt, 0);
        Tile<TileType::Right, BF, 512, 32, BLayout::RowMajor, 512, 32, SLayout::ColMajor, 512> b0, b1;
        TASSIGN(b0, 0);
        TASSIGN(b1, 32768);
        TEXTRACT(b0, wt, 0, 0);
        TEXTRACT(b1, wt, 512, 0);
    }
}

__aicore__ inline void load_shared_w13(Args args, int panel) {
    Arg w = panel < 5 ? W1_SHARED : W3_SHARED;
    Arg s = panel < 5 ? S1_SHARED : S3_SHARED;
    int col = panel % 5 * 64;
    if (col == 256)
        load_panel<5120, 32>(args, w, s, col, 0, SHARED_SCALE);
    else
        load_panel<5120, 64>(args, w, s, col, 0, SHARED_SCALE);
}

template <int Experts, int TopK, int MaxSlots, bool UseRowScales>
__aicore__ inline bool moe_cube_prolog(Args args, int worker, int active, int slots) {
    constexpr int GateWorkers = Experts / 32;
    constexpr int SharedStart = GateWorkers;
    constexpr int SharedEnd = SharedStart + 10;
    constexpr int HcStart = SharedEnd;
    constexpr int HcEnd = HcStart + 4;
    constexpr int PreplanWorkers = TopK * 4;
    set_ctrl(sbitset0(get_ctrl(), pto::MAD_MODE_BIT));
    const bool gate = worker < GateWorkers;
    const bool shared = worker >= SharedStart && worker < SharedEnd;
    const bool hc = worker >= HcStart && worker < HcEnd;
    HcAcc acc(active);
    TASSIGN(acc, 0);
    Mat<16, 5120> x;
    ScaleA<5120> sx;
    const bool row_scales = UseRowScales && active == 8 && direct_hc(args, static_cast<int>(args[EPOCH]));

    if (!gate)
        mega_sync::aic_signal<MOE_AIC_GATE_DONE>();
    if (!shared)
        mega_sync::aic_signal<MOE_AIC_SHARED_DONE>();
    if (!hc)
        mega_sync::aic_signal<MOE_AIC_HC_DONE>();

    if (gate) {
        load_gate(args, worker, active);
        mega_sync::aic_wait_aiv0<MOE_LOCAL_BF16_NORM_READY, PIPE_MTE2>();
        if (active > 0)
            gate_project<32, Experts>(args, worker, active);
        mega_sync::aic_signal<MOE_AIC_GATE_DONE>();
        mega_sync::aic_forward_to_aiv<MOE_AIC_GATE_DONE, MOE_LOCAL_GATE_READY, true, false>();
        if (active > 0) {
            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        }
        mega_sync::aic_wait_aiv0<MOE_LOCAL_NORM_READY, PIPE_MTE2>();
        load_x(args, x, sx, row_scales);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
        load_a_packet(x, sx, 0);
        load_a_packet(x, sx, 4);
        if (active > 0) {
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        }
        mega_sync::aic_forward_to_aiv<MOE_AIC_SHARED_DONE, MOE_LOCAL_SHARED_READY, false, true>();
        mega_sync::aic_forward_to_aiv<MOE_AIC_HC_DONE, MOE_LOCAL_HC_READY, false, true>();
    } else if (shared) {
        const int panel = worker - SharedStart;
        load_shared_w13(args, panel);
        mega_sync::aic_forward_to_aiv<MOE_AIC_GATE_DONE, MOE_LOCAL_GATE_READY, true, false>();
        mega_sync::aic_wait_aiv0<MOE_LOCAL_NORM_READY, PIPE_MTE2>();
        load_x<SHARED_X_TMP>(args, x, sx, row_scales);
        if (panel % 5 == 4)
            shared_project<32>(args, panel, x, sx);
        else
            shared_project<64>(args, panel, x, sx);
        mega_sync::aic_signal<MOE_AIC_SHARED_DONE>();
        mega_sync::aic_forward_to_aiv<MOE_AIC_SHARED_DONE, MOE_LOCAL_SHARED_READY, false, true>();
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        load_x(args, x, sx, row_scales);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
        load_a_packet(x, sx, 0);
        load_a_packet(x, sx, 4);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        mega_sync::aic_forward_to_aiv<MOE_AIC_HC_DONE, MOE_LOCAL_HC_READY, false, true>();
    } else if (hc) {
        if (active > 0) {
            preload_hc<0, 3>(args, worker - HcStart);
            preload_hc<7, 10, HC_LAST_BASE>(args, worker - HcStart);
        }
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        mega_sync::aic_forward_to_aiv<MOE_AIC_GATE_DONE, MOE_LOCAL_GATE_READY, true, false>();
        mega_sync::aic_forward_to_aiv<MOE_AIC_SHARED_DONE, MOE_LOCAL_SHARED_READY, false, true>();
        mega_sync::aic_wait_aiv0<MOE_LOCAL_RESIDUAL_READY, PIPE_MTE2>();
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        if (active > 0) {
            hc_slice<HC_WEIGHT_BASE>(args, worker - HcStart, active, acc, 0, 3, false);
            hc_slice(args, worker - HcStart, active, acc, 3, 7, false);
            hc_slice<HC_LAST_BASE>(args, worker - HcStart, active, acc, 7, 10, true);
        }
        mega_sync::aic_signal<MOE_AIC_HC_DONE>();
        mega_sync::aic_forward_to_aiv<MOE_AIC_HC_DONE, MOE_LOCAL_HC_READY, false, true>();
        mega_sync::aic_wait_aiv0<MOE_LOCAL_NORM_READY, PIPE_MTE2>();
        if (active > 0) {
            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        }
        load_x(args, x, sx, row_scales);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
        load_a_packet(x, sx, 0);
        load_a_packet(x, sx, 4);
        if (active > 0) {
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        }
    } else if (worker < 32) {
        mega_sync::aic_wait_aiv0<MOE_LOCAL_NORM_READY, PIPE_MTE2>();
        load_x(args, x, sx, row_scales);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
        load_a_packet(x, sx, 0);
        load_a_packet(x, sx, 4);
        mega_sync::aic_forward_to_aiv<MOE_AIC_GATE_DONE, MOE_LOCAL_GATE_READY, true, false>();
        mega_sync::aic_forward_to_aiv<MOE_AIC_SHARED_DONE, MOE_LOCAL_SHARED_READY, false, true>();
        mega_sync::aic_forward_to_aiv<MOE_AIC_HC_DONE, MOE_LOCAL_HC_READY, false, true>();
    } else {
        mega_sync::aic_forward_to_aiv<MOE_AIC_GATE_DONE, MOE_LOCAL_GATE_READY, true, false>();
        mega_sync::aic_forward_to_aiv<MOE_AIC_SHARED_DONE, MOE_LOCAL_SHARED_READY, false, true>();
        mega_sync::aic_forward_to_aiv<MOE_AIC_HC_DONE, MOE_LOCAL_HC_READY, false, true>();
    }
    // W13 Pre-Plan: stable first-occurrence guarantees IDS[0..TopK-1] == ROW_IDS[0..TopK-1] for active > 0.
    bool s13_preloaded = false;
    if (worker < PreplanWorkers) {
        mega_sync::aic_wait_aiv0<MOE_LOCAL_ROUTE_READY, PIPE_S>();
        if (active > 0 && slots == MaxSlots) {
            auto row_ids = data<int32_t>(args, ROW_IDS);
            dcci(row_ids, cache_line_t::SINGLE_CACHE_LINE);
            dsb(DSB_DDR);
            const int panel = row_ids[worker / 4] * 5 + worker % 4;
            ScaleB<5120, 128> sw;
            TASSIGN(sw, SB_BASE);
            Scale<160, 128, Layout::MX_B_NN> gsw(data<E8>(args, S13) + panel * S13_BYTES);
            TLOAD<pto::TLoadL2Hint::NotAllocKeep>(sw, gsw);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
            s13_preloaded = true;
        }
    }
    mega_sync::aic_wait_aiv0<MOE_LOCAL_PLAN_READY, PIPE_S>();
    return s13_preloaded;
}
#endif

#if defined(__DAV_VEC__)
template <int R>
__aicore__ inline void sinkhorn(Args args, int start) {
    packed_sinkhorn<R>(args, start, data<float>(args, NEXT_MIX));
}

template <int Experts, uint16_t TopK>
__aicore__ inline void route_row(Args args, int row) {
    using Row = Vec<float, 1, Experts>;
    Row raw, bias, scores;
    Vec<int32_t, 1, 8> ids;
    Vec<float, 1, 8> weights;
    load_vec<float, 1, Experts>(raw, 0, data<float>(args, LOGITS) + row * Experts);
    load_vec<float, 1, Experts>(bias, 1536, data<float>(args, BIAS));
    TASSIGN(scores, 3072);
    TASSIGN(ids, 4608);
    TASSIGN(weights, 4864);
    loaded();
    ::pto::routeRowVF<TopK, static_cast<uint16_t>(Experts / 64), Row, decltype(ids), decltype(weights)>(
        ids.data(), weights.data(), scores.data(), raw.data(), bias.data());
    computed();
    store_vec<int32_t, 1, 8>(data<int32_t>(args, ROW_IDS) + row * 8, ids);
    store_vec<float, 1, 8>(data<float>(args, ROW_WEIGHTS) + row * 8, weights);
}

template <int N>
__aicore__ inline void shared_swiglu(Args args, int panel, int active) {
    Vec<BF, 16, N> g, u;
    Vec<float, 16, N> gate, up;
    Vec<float, 16, 128> pair;
    load_vec<BF, 16, N, 320>(g, 0, data<BF>(args, GATE) + panel * 64);
    load_vec<BF, 16, N, 320>(u, 2048, data<BF>(args, UP) + panel * 64);
    TASSIGN(gate, 4096);
    TASSIGN(up, 8192);
    TASSIGN(pair, 12288);
    if constexpr (N == 32)
        TEXPANDS(pair, 0.0f);
    loaded();
    TCVT(gate, g, RoundMode::CAST_NONE);
    TCVT(up, u, RoundMode::CAST_NONE);
    TINSERT(pair, gate, 0, 0);
    TINSERT(pair, up, 0, 64);
    Vec<float, 16, 64> tmp;
    Vec<float, 1, 32> maximum;
    Tile<TileType::Vec, float, 1, 64, BLayout::RowMajor, 1, 32> inverse;
    Vec<int8_t, 16, 64> packed;
    Tile<TileType::Vec, uint8_t, 1, 32, BLayout::RowMajor, 1, 32, SLayout::NoneBox, 32> exponents;
    TASSIGN(tmp, 20480);
    TASSIGN(maximum, 24576);
    TASSIGN(inverse, 24832);
    TASSIGN(packed, 25088);
    TASSIGN(exponents, 26112);
    gateMx(pair, tmp, maximum, inverse, packed, exponents, active);
    computed();
    store_vec<int8_t, 16, 64, 320>(data<int8_t>(args, SHARED_X) + panel * 64, packed);
    store_vec<uint8_t, 1, 32>(data<uint8_t>(args, SHARED_SX) + panel * 32, exponents);
}

template <int Experts, uint16_t TopK, int MaxSlots, int Slots>
__aicore__ inline void compact(Args args, int active) {
    Vec<int32_t, 1, ROUTE_LANES> rows;
    Vec<float, 1, ROUTE_LANES> weights;
    Vec<uint32_t, 1, Experts> first;
    Vec<int32_t, 1, Slots> ids;
    Vec<float, Slots, 16> coeff;
    Vec<int32_t, 1, 64> prefix;
    Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1> count;
    constexpr int PrefixAddr = (Experts == 384) ? (2560 + MaxSlots * 64) : 5120;
    load_vec<int32_t, 1, ROUTE_LANES>(rows, 0, data<int32_t>(args, ROW_IDS));
    load_vec<float, 1, ROUTE_LANES>(weights, 256, data<float>(args, ROW_WEIGHTS));
    TASSIGN(first, 512);
    TASSIGN(ids, 2048);
    TASSIGN(coeff, 2560);
    TASSIGN(prefix, PrefixAddr);
    TASSIGN(count, PrefixAddr);
    TEXPANDS(ids, -1);
    TEXPANDS(coeff, 0.0f);
    loaded();
    ::pto::compactVF<TopK, (Slots == 16 || TopK == 3), decltype(rows), decltype(weights), decltype(first),
                     decltype(ids), decltype(coeff), decltype(prefix)>(
        ids.data(), coeff.data(), prefix.data(), first.data(), rows.data(), weights.data(), active * 8);
    computed();
    store_vec<int32_t, 1, Slots>(data<int32_t>(args, IDS), ids);
    store_vec<float, Slots, 16>(data<float>(args, COEFF), coeff);
    store_vec<int32_t, 1, 1>(data<int32_t>(args, COUNT), count);
}

__aicore__ inline void prefetch_w13_row0(Args args, int worker, int lane) {
    auto row_ids = data<int32_t>(args, ROW_IDS);
    dcci(row_ids, cache_line_t::SINGLE_CACHE_LINE);
    dsb(DSB_DDR);
    const int panel = row_ids[worker / 4] * 5 + worker % 4;
    auto weights = data<uint8_t>(args, W13);
    constexpr int LaneBytes = W13_GROUPS * W13_RAW_BYTES;
    auto base = weights + (panel * 2 + lane) * LaneBytes;
#pragma unroll
    for (int i = 0; i < RAW_SLOTS; ++i) {
        W13Raw raw;
        TASSIGN(raw, raw_addr(i));
        ND<uint8_t, 1, W13_RAW_BYTES> gm(base + i * W13_RAW_BYTES);
        TLOAD<pto::TLoadL2Hint::NotAllocKeep>(raw, gm);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(i));
    }
}

template <int Experts, uint16_t TopK, int MaxSlots, bool UseRowScales>
__aicore__ inline bool moe_vector_prolog(Args args, int worker, int active, int slots) {
    constexpr int GateWorkers = Experts / 32;
    constexpr int HcStart = GateWorkers + 10;
    constexpr int HcEnd = HcStart + 4;
    constexpr int PreplanWorkers = TopK * 4;
    int lane = get_sub_block_id(args);
    int v = worker * 2 + lane;
    if (worker < 32) {
        mesh_normalize_tickets<HcStart, HcEnd, 0, 32, MOE_LOCAL_RESIDUAL_READY, MOE_LOCAL_NORM_READY,
                               MOE_AIV_BF16_NORM_DONE, MOE_LOCAL_BF16_NORM_READY, GateWorkers,
                               MOE_AIV_MESH_DONE, MOE_AIV_NORM_DONE>(
            args, v, active, data<float>(args, ATTN_PRE), data<float>(args, ATTN_POST),
            data<float>(args, ATTN_COMB), data<BF>(args, NORMALIZED), UseRowScales);
    } else {
        mega_sync::aiv_signal<mega_sync::AIV_MESH_READY>();
        mega_sync::aiv_wait<mega_sync::AIV_MESH_READY, PIPE_MTE3>();
        mega_sync::aiv_signal<MOE_AIV_MESH_DONE>();
        mega_sync::aiv_wait<MOE_AIV_MESH_DONE, PIPE_MTE3>();
        mega_sync::aiv_signal<MOE_AIV_BF16_NORM_DONE>();
        mega_sync::aiv_wait<MOE_AIV_BF16_NORM_DONE, PIPE_MTE3>();
        mega_sync::aiv_signal<MOE_AIV_NORM_DONE>();
        mega_sync::aiv_wait<MOE_AIV_NORM_DONE, PIPE_MTE3>();
    }

    bool w13_preloaded = false;
    const bool preplan = active > 0 && slots == MaxSlots && worker < PreplanWorkers;
    if (lane == 0) {
        mega_sync::aiv_signal<MOE_AIV_SHARED_X_DONE>();
        wait_intra_block(PIPE_MTE2, MOE_LOCAL_GATE_READY);
        if (worker < active)
            route_row<Experts, TopK>(args, worker);
        mega_sync::aiv_signal<MOE_AIV_ROUTE_DONE>();
        if (worker == 0) {
            mega_sync::aiv_wait<MOE_AIV_ROUTE_DONE, PIPE_S>();
            dsb(DSB_DDR);
            set_intra_block(PIPE_S, MOE_LOCAL_ROUTE_READY);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
            if constexpr (Experts == 384) {
                if (slots == MaxSlots)
                    compact<Experts, TopK, MaxSlots, MaxSlots>(args, active);
                else
                    compact<Experts, TopK, MaxSlots, 16>(args, active);
            } else {
                compact<Experts, TopK, MaxSlots, MaxSlots>(args, active);
            }
            mega_sync::aiv_signal<MOE_AIV_PLAN_DONE>();
        } else if (worker < PreplanWorkers) {
            mega_sync::aiv_wait<MOE_AIV_ROUTE_DONE, PIPE_S>();
            dsb(DSB_DDR);
            set_intra_block(PIPE_S, MOE_LOCAL_ROUTE_READY);
            mega_sync::aiv_signal<MOE_AIV_PLAN_DONE>();
            if (preplan) {
                prefetch_w13_row0(args, worker, 0);
                w13_preloaded = true;
            }
        } else {
            mega_sync::aiv_wait<MOE_AIV_ROUTE_DONE, PIPE_MTE3>();
            mega_sync::aiv_signal<MOE_AIV_PLAN_DONE>();
        }
        mega_sync::aiv_forward_to_aic_scalar<MOE_AIV_PLAN_DONE, MOE_LOCAL_PLAN_READY>(true);
        mega_sync::aiv_forward_to_aic<MOE_AIV_SHARED_X_DONE, MOE_LOCAL_SHARED_X_READY>(true);
    } else {
        mega_sync::aiv_signal<MOE_AIV_ROUTE_DONE>();
#ifdef PAIRED_FFN
        if (v == 63)
            compute_inv_rms(args, active);
#endif
        mega_sync::aiv_signal<MOE_AIV_PLAN_DONE>();
        wait_intra_block(PIPE_MTE2, MOE_LOCAL_SHARED_READY);
        if (worker < 5) {
            if (worker < 4)
                shared_swiglu<64>(args, worker, active);
            else
                shared_swiglu<32>(args, 4, active);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        }
        mega_sync::aiv_signal<MOE_AIV_SHARED_X_DONE>();
        if (preplan) {
            mega_sync::aiv_wait<MOE_AIV_ROUTE_DONE, PIPE_S>();
            dsb(DSB_DDR);
            prefetch_w13_row0(args, worker, 1);
            w13_preloaded = true;
        } else {
            mega_sync::aiv_wait<MOE_AIV_ROUTE_DONE, PIPE_MTE3>();
        }
        mega_sync::aiv_wait<MOE_AIV_SHARED_X_DONE, PIPE_MTE3>();
        mega_sync::aiv_wait<MOE_AIV_PLAN_DONE, PIPE_S>();
        dsb(DSB_DDR);
    }
    return w13_preloaded;
}
#endif
} // namespace
#endif
