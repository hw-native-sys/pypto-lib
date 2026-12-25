// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Fused TP8 source layer compressor projection, C2A/C1A cache publication, index key projection,
// and MXFP4 index key publication in one 32-cluster mixed kernel (zero SYNCALL).
#include "dspark_width.hpp"
#include "mega_sync.hpp"
#include <cstdint>
#include <pto/pto-inst.hpp>
#include "tensor.h"
#include "intrinsic.h"

using namespace pto;
namespace {
using BF = bfloat16_t;
using Args = __gm__ int64_t*;

enum Arg {
    X_NORM, CMP_WKV, CMP_WGATE, CMP_NORM, INDEX_WK, INDEX_NORM,
    CMP_COSINE, CMP_SINE, CMP_SLOTS, QUERY_START_LOC, POS_IDS, REQ_IDS,
    STATE_TABLE, COMPRESSED, STATE_CACHE, INDEX_CACHE, INDEX_CACHE_SCALE, WORKSPACE,
    TOKENS, STATE_BLOCKS, IS_C2A
};
static_assert(WORKSPACE == 17 && TOKENS == 18 && STATE_BLOCKS == 19 && IS_C2A == 20);
constexpr int MAX_T = dspark::WIDTH + 1;
constexpr int STATE_CAP = 8;
static_assert(MAX_T <= 8);

// Must match mega_mesh_index_prolog_tp8.cpp Field::CMP_KV and Field::CMP_SCORE offsets.
constexpr int PROLOG_CMP_KV_OFFSET = 521728;
constexpr int PROLOG_CMP_SCORE_OFFSET = 554496;

enum Field {
    CMP_KV = 0,
    CMP_SCORE = CMP_KV + 16 * 512 * 4,
    LATENT = CMP_SCORE + 16 * 512 * 4,
    PROJ_KEY = LATENT + 16 * 512 * 2,
    IDX_SCALES = PROJ_KEY + 16 * 128 * 2
};
constexpr int WORKSPACE_BYTES = IDX_SCALES + 8 * 64 + 512;
static_assert(IDX_SCALES == 86016 && WORKSPACE_BYTES == 87040);

template <class T> __aicore__ inline __gm__ T* data(Args args, Arg arg) {
    auto tensor = reinterpret_cast<__gm__ Tensor*>(args[arg]);
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

template <class T> __aicore__ inline __gm__ T* ws(Args args, Field field) {
    auto base = reinterpret_cast<uint64_t>(data<uint8_t>(args, WORKSPACE));
    auto alignedBase = (base + 511) & ~uint64_t(511);
    return reinterpret_cast<__gm__ T*>(alignedBase + field);
}

template <class T> __aicore__ inline __gm__ T* cmp_kv_ptr(Args args, bool precomputed) {
    if (precomputed) {
        auto base = reinterpret_cast<uint64_t>(data<uint8_t>(args, X_NORM));
        return reinterpret_cast<__gm__ T*>(((base + 511) & ~uint64_t(511)) + PROLOG_CMP_KV_OFFSET);
    }
    return ws<T>(args, CMP_KV);
}

template <class T> __aicore__ inline __gm__ T* cmp_score_ptr(Args args, bool precomputed) {
    if (precomputed) {
        auto base = reinterpret_cast<uint64_t>(data<uint8_t>(args, X_NORM));
        return reinterpret_cast<__gm__ T*>(((base + 511) & ~uint64_t(511)) + PROLOG_CMP_SCORE_OFFSET);
    }
    return ws<T>(args, CMP_SCORE);
}

template <class T, int R, int C, int Pitch = C>
using ND = GlobalTensor<T, Shape<1, 1, 1, R, C>, pto::Stride<R * Pitch, R * Pitch, R * Pitch, Pitch, 1>>;
template <class T, int R, int C> using Vec = Tile<TileType::Vec, T, R, C>;

// Single-generation FFTS and intra-cluster ticket map (zero reuse, zero SYNCALL).
constexpr uint16_t SRC_AIC_CMP_DONE = 0;
constexpr uint16_t SRC_AIC_IDXK_DONE = 1;
constexpr uint16_t SRC_AIV_POOL_DONE = 0;
constexpr uint16_t SRC_AIV_LATENT_DONE = 1;
constexpr uint16_t SRC_AIV_IDX_SCALES_DONE = 2;

constexpr int SRC_LOCAL_CMP_READY = 2;    // C -> V0 (all 32)
constexpr int SRC_LOCAL_LATENT_READY = 3; // V0 -> C (0..3)
constexpr int SRC_LOCAL_IDXK_READY = 4;   // C -> V0 (all 32)

#if defined(__DAV_CUBE__)
template <int K, int N, int OutWidth, class OutT>
__aicore__ inline void bf16_nz_gemm(__gm__ BF* x_ptr, __gm__ BF* w_ptr, __gm__ OutT* out_ptr,
                                    int tile, bool weight_preloaded = false) {
    constexpr int Step = 512;
    constexpr int Steps = K / Step;
    constexpr int X_BASE = 0;
    constexpr int W_BASE = 16 * K * sizeof(BF);
    static_assert(K % Step == 0 && N == 32 && W_BASE + K * N * sizeof(BF) <= 512 * 1024);
    static_assert(2 * 16 * Step * sizeof(BF) <= 65536 && 2 * Step * N * sizeof(BF) <= 65536);

    using XTile = Tile<TileType::Mat, BF, 16, K, BLayout::ColMajor, 16, K, SLayout::RowMajor, 512>;
    using WTile = Tile<TileType::Mat, BF, K, N, BLayout::ColMajor, K, N, SLayout::RowMajor, 512>;
    using AccTile = Tile<TileType::Acc, float, 16, N, BLayout::ColMajor, 16, N, SLayout::RowMajor, 1024>;

    XTile x;
    WTile w;
    TASSIGN(x, X_BASE);
    TASSIGN(w, W_BASE);
    ND<BF, 16, K> gx(x_ptr);
    TLOAD(x, gx);
    if (!weight_preloaded) {
        GlobalTensor<BF, Shape<1, N / 16, K / 16, 16, 16>,
                     pto::Stride<K * OutWidth, K * 16, 256, 16, 1>, Layout::NZ> gw(w_ptr + tile * K * N);
        TLOAD<pto::TLoadL2Hint::NotAllocKeep>(w, gw);
    }
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

    AccTile acc;
    TASSIGN(acc, 0);
    for (int s = 0; s < Steps; ++s) {
        const int bank = s & 1;
        const auto ev = static_cast<event_t>(bank);
        Tile<TileType::Left, BF, 16, Step, BLayout::ColMajor, 16, Step, SLayout::RowMajor, 512> a;
        Tile<TileType::Right, BF, Step, N, BLayout::RowMajor, Step, N, SLayout::ColMajor, 512> b;
        TASSIGN(a, bank * 16 * Step * sizeof(BF));
        TASSIGN(b, bank * Step * N * sizeof(BF));
        if (s >= 2)
            wait_flag(PIPE_M, PIPE_MTE1, ev);
        TEXTRACT(a, x, 0, s * Step);
        TEXTRACT(b, w, s * Step, 0);
        set_flag(PIPE_MTE1, PIPE_M, ev);
        wait_flag(PIPE_MTE1, PIPE_M, ev);
        if (s == 0)
            TMATMUL(acc, a, b);
        else
            TMATMUL_ACC(acc, acc, a, b);
        if (s + 2 < Steps)
            set_flag(PIPE_M, PIPE_MTE1, ev);
    }
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
    ND<OutT, 16, N, OutWidth> gout(out_ptr + tile * N);
    TSTORE(gout, acc);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
}

__aicore__ inline void source_cube(Args args, int worker, bool is_c2a, bool precomputed) {
    const auto saved = get_ctrl();
    set_ctrl(sbitset0(saved, pto::MAD_MODE_BIT));
    if (worker >= 4)
        mega_sync::aic_signal<SRC_AIC_IDXK_DONE>();

    if (!precomputed) {
        if (is_c2a) {
            if (worker < 16)
                bf16_nz_gemm<5120, 32, 512, float>(data<BF>(args, X_NORM), data<BF>(args, CMP_WKV),
                                                   ws<float>(args, CMP_KV), worker);
            else
                bf16_nz_gemm<5120, 32, 512, float>(data<BF>(args, X_NORM), data<BF>(args, CMP_WGATE),
                                                   ws<float>(args, CMP_SCORE), worker - 16);
        } else if (worker < 16) {
            bf16_nz_gemm<5120, 32, 512, BF>(data<BF>(args, X_NORM), data<BF>(args, CMP_WKV),
                                            ws<BF>(args, CMP_KV), worker);
        }
        mega_sync::aic_signal<SRC_AIC_CMP_DONE>();
        mega_sync::aic_forward_to_aiv<SRC_AIC_CMP_DONE, SRC_LOCAL_CMP_READY, true, false>();
    }

    if (worker < 4) {
        // Preload INDEX_WK [512, 32] (32 KiB) into L1 while AIVs compress and publish.
        if (!precomputed) {
            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        }
        using WTile = Tile<TileType::Mat, BF, 512, 32, BLayout::ColMajor, 512, 32, SLayout::RowMajor, 512>;
        WTile w;
        TASSIGN(w, 16 * 512 * sizeof(BF));
        GlobalTensor<BF, Shape<1, 2, 32, 16, 16>, pto::Stride<512 * 128, 512 * 16, 256, 16, 1>, Layout::NZ> gw(
            data<BF>(args, INDEX_WK) + worker * 512 * 32);
        TLOAD<pto::TLoadL2Hint::NotAllocKeep>(w, gw);
        mega_sync::aic_wait_aiv0<SRC_LOCAL_LATENT_READY, PIPE_MTE2>();
        bf16_nz_gemm<512, 32, 128, BF>(ws<BF>(args, LATENT), data<BF>(args, INDEX_WK),
                                       ws<BF>(args, PROJ_KEY), worker, true);
        mega_sync::aic_signal<SRC_AIC_IDXK_DONE>();
    }
    mega_sync::aic_forward_to_aiv<SRC_AIC_IDXK_DONE, SRC_LOCAL_IDXK_READY, true, false>();
    set_ctrl(saved);
}
#endif

#if defined(__DAV_VEC__)
template <class T, int R, int C, int Pitch = C, class TileT>
__aicore__ inline void load_vec(TileT& tile, int addr, __gm__ T* ptr) {
    TASSIGN(tile, addr);
    ND<T, R, C, Pitch> gm(ptr);
    TLOAD(tile, gm);
}

template <class T, int R, int C, int Pitch = C, class TileT>
__aicore__ inline void store_vec(__gm__ T* ptr, TileT& tile) {
    ND<T, R, C, Pitch> gm(ptr);
    TSTORE(gm, tile);
}

__aicore__ inline void loaded() {
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
}

__aicore__ inline void computed() {
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
}

// Match compressor.py::_pool_normalize: 2-element softmax pooling, BF16 round, RMSNorm (eps=1e-6).
__tf__ PTO_INTERNAL OP_NAME(TADD) OP_TYPE(element_wise)
void c2aPoolNormVF(Vec<BF, 1, 512>::TileDType __out__ out_arg,
                   Vec<float, 1, 512>::TileDType __in__ ck_arg,
                   Vec<float, 1, 512>::TileDType __in__ cs_arg,
                   Vec<float, 1, 512>::TileDType __in__ pk_arg,
                   Vec<float, 1, 512>::TileDType __in__ ps_arg,
                   Vec<BF, 1, 512>::TileDType __in__ gamma_arg,
                   Vec<float, 1, 512>::TileDType __out__ scratch_arg) {
    auto ck = (__ubuf__ float*)__cce_get_tile_ptr(ck_arg);
    auto cs = (__ubuf__ float*)__cce_get_tile_ptr(cs_arg);
    auto pk = (__ubuf__ float*)__cce_get_tile_ptr(pk_arg);
    auto ps = (__ubuf__ float*)__cce_get_tile_ptr(ps_arg);
    auto gain = (__ubuf__ BF*)__cce_get_tile_ptr(gamma_arg);
    auto rounded = (__ubuf__ float*)__cce_get_tile_ptr(scratch_arg);
    auto out = (__ubuf__ BF*)__cce_get_tile_ptr(out_arg);
    __VEC_SCOPE__ {
        MaskReg full = pset_b32(PAT_ALL);
        for (uint16_t c = 0; c < 8; ++c) {
            vector_f32 a, b, high, pa, pb, denom, pv, cv, pw, cw, av, bv, pooled;
            vlds(a, ps, c * 64, NORM);
            vlds(b, cs, c * 64, NORM);
            vmax(high, a, b, full, MODE_ZEROING);
            vsub(pa, a, high, full, MODE_ZEROING);
            vexp(a, pa, full, MODE_ZEROING);
            vsub(pb, b, high, full, MODE_ZEROING);
            vexp(b, pb, full, MODE_ZEROING);
            vadd(denom, a, b, full, MODE_ZEROING);
            vlds(pv, pk, c * 64, NORM);
            vdiv(pw, a, denom, full, MODE_ZEROING);
            vmul(av, pv, pw, full, MODE_ZEROING);
            vlds(cv, ck, c * 64, NORM);
            vdiv(cw, b, denom, full, MODE_ZEROING);
            vmul(bv, cv, cw, full, MODE_ZEROING);
            vadd(pooled, av, bv, full, MODE_ZEROING);
            vector_bf16 bf;
            vcvt(bf, pooled, full, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(pooled, bf, full, PART_EVEN);
            vsts(pooled, rounded, c * 64, NORM_B32, full);
        }
        mem_bar(VST_VLD);
        vector_u32 lane;
        vci((vector_s32&)lane, 0, INC_ORDER);
        vector_f32 partials;
        vbr(partials, 0.0f);
        for (uint16_t c = 0; c < 4; ++c) {
            vector_f32 x0, x1, sq, part;
            vlds(x0, rounded, c * 64, NORM);
            vlds(x1, rounded, 256 + c * 64, NORM);
            vmul(x0, x0, x0, full, MODE_ZEROING);
            vmul(x1, x1, x1, full, MODE_ZEROING);
            vadd(sq, x0, x1, full, MODE_ZEROING);
            vcadd(part, sq, full, MODE_ZEROING);
            vdup(part, part, full, POS_LOWEST, MODE_ZEROING);
            MaskReg slot;
            vcmps_eq(slot, lane, uint32_t(c), full);
            vsel(partials, part, partials, slot);
        }
        uint32_t four = 4;
        MaskReg active4 = plt_b32(four, POST_UPDATE);
        vector_f32 total, variance, one, recip, root, neg_half, prod, three_halves, factor, inv;
        vcadd(total, partials, active4, MODE_ZEROING);
        vdup(total, total, full, POS_LOWEST, MODE_ZEROING);
        vmuls(total, total, 1.0f / 512.0f, full, MODE_ZEROING);
        vadds(variance, total, 1.e-6f, full, MODE_ZEROING);
        vbr(one, 1.0f);
        vdiv(recip, one, variance, full, MODE_ZEROING);
        vsqrt(root, recip, full, MODE_ZEROING);
        vmuls(neg_half, variance, -0.5f, full, MODE_ZEROING);
        vmul(prod, neg_half, root, full, MODE_ZEROING);
        vbr(three_halves, 1.5f);
        vmula(three_halves, prod, root, full, MODE_ZEROING);
        vmul(inv, root, three_halves, full, MODE_ZEROING);
        vector_f32 neg_var, corr, neg_inv, err, half, zero;
        vmuls(neg_var, variance, -1.0f, full, MODE_ZEROING);
        corr = one;
        vmula(corr, neg_var, recip, full, MODE_ZEROING);
        vmuls(neg_inv, inv, -1.0f, full, MODE_ZEROING);
        err = recip;
        vmula(err, neg_inv, inv, full, MODE_ZEROING);
        vmula(corr, variance, err, full, MODE_ZEROING);
        vmul(corr, corr, inv, full, MODE_ZEROING);
        vbr(half, 0.5f);
        vmula(inv, corr, half, full, MODE_ZEROING);
        MaskReg is_inf;
        vcmps_eq(is_inf, (vector_u32&)variance, 0x7f800000u, full);
        vbr(zero, 0.0f);
        vsel(inv, zero, inv, is_inf);
        for (uint16_t c = 0; c < 8; ++c) {
            vector_f32 val, g;
            vector_bf16 gbf, bf;
            vlds(val, rounded, c * 64, NORM);
            vlds(gbf, gain, c * 64, UNPK_B16);
            vcvt(g, gbf, full, PART_EVEN);
            vmul(val, val, inv, full, MODE_ZEROING);
            vmul(val, val, g, full, MODE_ZEROING);
            vcvt(bf, val, full, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(bf, out, c * 64, PK_B32, full);
        }
    }
}

// Match compressor.py::_c1a_publish_normalize (1-row BF16 RMSNorm, eps=1e-6).
__tf__ PTO_INTERNAL OP_NAME(TCVT) OP_TYPE(element_wise)
void c1aNormVF(Vec<BF, 1, 512>::TileDType __out__ out_arg,
               Vec<BF, 1, 512>::TileDType __in__ src_arg,
               Vec<BF, 1, 512>::TileDType __in__ gamma_arg) {
    auto src = (__ubuf__ BF*)__cce_get_tile_ptr(src_arg);
    auto gain = (__ubuf__ BF*)__cce_get_tile_ptr(gamma_arg);
    auto out = (__ubuf__ BF*)__cce_get_tile_ptr(out_arg);
    __VEC_SCOPE__ {
        MaskReg full = pset_b32(PAT_ALL), one_m = pset_b32(PAT_VL1);
        vector_f32 summed;
        vbr(summed, 0.0f);
        for (uint16_t s = 0; s < 8; ++s) {
            vector_bf16 bf;
            vector_f32 v;
            vlds(bf, src, s * 64, UNPK_B16);
            vcvt(v, bf, full, PART_EVEN);
            vmula(summed, v, v, full, MODE_ZEROING);
        }
        vector_f32 total, mean, rms, one, inv;
        vcadd(total, summed, full, MODE_ZEROING);
        vmuls(mean, total, 1.0f / 512.0f, one_m, MODE_ZEROING);
        vadds(mean, mean, 1.e-6f, one_m, MODE_ZEROING);
        vsqrt(rms, mean, one_m, MODE_ZEROING);
        vbr(one, 1.0f);
        vdiv(inv, one, rms, one_m, MODE_ZEROING);
        vdup(inv, inv, full, POS_LOWEST, MODE_ZEROING);
        for (uint16_t s = 0; s < 8; ++s) {
            vector_bf16 bf, gbf, rbf;
            vector_f32 v, g;
            vlds(bf, src, s * 64, UNPK_B16);
            vlds(gbf, gain, s * 64, UNPK_B16);
            vcvt(v, bf, full, PART_EVEN);
            vcvt(g, gbf, full, PART_EVEN);
            vmul(v, v, inv, full, MODE_ZEROING);
            vmul(v, v, g, full, MODE_ZEROING);
            vcvt(rbf, v, full, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(rbf, out, s * 64, PK_B32, full);
        }
    }
}

// Rotate trailing 64 lanes and quantize 512 BF16 values to group-16 BF16-scale MXFP4 (256B + 64B).
// RoundEven=true matches C1A (compressor.py:183); RoundEven=false matches C2A (compressor.py:612).
template <bool RoundEven>
__tf__ PTO_INTERNAL OP_NAME(TCVT) OP_TYPE(element_wise)
void cmpRotateQuantVF(Vec<uint8_t, 1, 256>::TileDType __out__ payload_arg,
                      Vec<BF, 1, 64>::TileDType __out__ factors_arg,
                      Vec<BF, 1, 512>::TileDType __in__ latent_arg,
                      Vec<float, 1, 32>::TileDType __in__ cos_arg,
                      Vec<float, 1, 32>::TileDType __in__ sin_arg,
                      Vec<BF, 1, 512>::TileDType __out__ work_arg) {
    auto src = (__ubuf__ BF*)__cce_get_tile_ptr(latent_arg);
    auto c = (__ubuf__ float*)__cce_get_tile_ptr(cos_arg);
    auto s = (__ubuf__ float*)__cce_get_tile_ptr(sin_arg);
    auto work = (__ubuf__ BF*)__cce_get_tile_ptr(work_arg);
    auto payload = (__ubuf__ uint8_t*)__cce_get_tile_ptr(payload_arg);
    auto factors = (__ubuf__ BF*)__cce_get_tile_ptr(factors_arg);
    __VEC_SCOPE__ {
        MaskReg full = pset_b32(PAT_ALL), lo = pset_b32(PAT_VL32);
        MaskReg m16_0, m16_1, m16_2, m16_3;
        vector_u32 lane, grp;
        vci((vector_s32&)lane, 0, INC_ORDER);
        vshrs(grp, lane, 4u, full, MODE_ZEROING);
        vcmps_eq(m16_0, grp, 0u, full);
        vcmps_eq(m16_1, grp, 1u, full);
        vcmps_eq(m16_2, grp, 2u, full);
        vcmps_eq(m16_3, grp, 3u, full);
        // Copy first 448 BF16 unchanged, rotate trailing 64 BF16.
        for (uint16_t seg = 0; seg < 7; ++seg) {
            vector_bf16 bf;
            vlds(bf, src, seg * 64, UNPK_B16);
            vsts(bf, work, seg * 64, PK_B32, full);
        }
        {
            vector_bf16 rbf, out_bf;
            vector_f32 val, even, odd, cv, sv, real_a, real_b, imag_a, imag_b, real, imag, rot, unused;
            vlds(rbf, src, 448, UNPK_B16);
            vcvt(val, rbf, full, PART_EVEN);
            vdintlv(even, odd, val, val);
            vlds(cv, c, 0, NORM);
            vlds(sv, s, 0, NORM);
            vmul(real_a, even, cv, lo, MODE_ZEROING);
            vmul(real_b, odd, sv, lo, MODE_ZEROING);
            vsub(real, real_a, real_b, lo, MODE_ZEROING);
            vmul(imag_a, even, sv, lo, MODE_ZEROING);
            vmul(imag_b, odd, cv, lo, MODE_ZEROING);
            vadd(imag, imag_a, imag_b, lo, MODE_ZEROING);
            vintlv(rot, unused, real, imag);
            vcvt(out_bf, rot, full, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(out_bf, work, 448, PK_B32, full);
        }
        mem_bar(VST_VLD);
        vector_f32 all_scales;
        vbr(all_scales, 0.0f);
        for (uint16_t seg = 0; seg < 8; ++seg) {
            vector_bf16 bf;
            vector_f32 val, mag;
            vlds(bf, work, seg * 64, UNPK_B16);
            vcvt(val, bf, full, PART_EVEN);
            vabs(mag, val, full, MODE_ZEROING);
            vector_f32 mx0, mx1, mx2, mx3, mx;
            vcmax(mx0, mag, m16_0, MODE_ZEROING);
            vcmax(mx1, mag, m16_1, MODE_ZEROING);
            vcmax(mx2, mag, m16_2, MODE_ZEROING);
            vcmax(mx3, mag, m16_3, MODE_ZEROING);
            vdup(mx0, mx0, full, POS_LOWEST, MODE_ZEROING);
            vdup(mx1, mx1, full, POS_LOWEST, MODE_ZEROING);
            vdup(mx2, mx2, full, POS_LOWEST, MODE_ZEROING);
            vdup(mx3, mx3, full, POS_LOWEST, MODE_ZEROING);
            vsel(mx, mx0, mx1, m16_0);
            vsel(mx, mx2, mx, m16_2);
            vsel(mx, mx3, mx, m16_3);
            vector_f32 sc, norm, amag;
            vector_bf16 sc_bf;
            vmuls(sc, mx, 1.0f / 6.0f, full, MODE_ZEROING);
            vmaxs(sc, sc, 0.001953125f, full, MODE_ZEROING);
            vcvt(sc_bf, sc, full, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(sc, sc_bf, full, PART_EVEN);
            // Record the 4 group BF16 scales into slots seg*4..seg*4+3.
            MaskReg slot0, slot1, slot2, slot3;
            vcmps_eq(slot0, lane, uint32_t(seg * 4 + 0), full);
            vcmps_eq(slot1, lane, uint32_t(seg * 4 + 1), full);
            vcmps_eq(slot2, lane, uint32_t(seg * 4 + 2), full);
            vcmps_eq(slot3, lane, uint32_t(seg * 4 + 3), full);
            vector_f32 s0, s1, s2, s3;
            vdup(s0, sc, full, POS_LOWEST, MODE_ZEROING);
            vector_u32 i1, i2, i3;
            vbr(i1, 16u);
            vbr(i2, 32u);
            vbr(i3, 48u);
            vselr((vector_u32&)s1, (vector_u32&)sc, i1);
            vselr((vector_u32&)s2, (vector_u32&)sc, i2);
            vselr((vector_u32&)s3, (vector_u32&)sc, i3);
            vsel(all_scales, s0, all_scales, slot0);
            vsel(all_scales, s1, all_scales, slot1);
            vsel(all_scales, s2, all_scales, slot2);
            vsel(all_scales, s3, all_scales, slot3);

            vdiv(norm, val, sc, full, MODE_ZEROING);
            vabs(amag, norm, full, MODE_ZEROING);
            vector_s32 codes, c1, c2, c3, c4, c5, c6, c7, sign, smask, even_c, odd_c, packed;
            vbr(codes, 0);
            vbr(c1, 1); vbr(c2, 2); vbr(c3, 3); vbr(c4, 4); vbr(c5, 5); vbr(c6, 6); vbr(c7, 7);
            MaskReg sel;
            vcmps_gt(sel, amag, 0.25f, full); vsel(codes, c1, codes, sel);
            if constexpr (RoundEven) { vcmps_ge(sel, amag, 0.75f, full); } else { vcmps_gt(sel, amag, 0.75f, full); }
            vsel(codes, c2, codes, sel);
            vcmps_gt(sel, amag, 1.25f, full); vsel(codes, c3, codes, sel);
            if constexpr (RoundEven) { vcmps_ge(sel, amag, 1.75f, full); } else { vcmps_gt(sel, amag, 1.75f, full); }
            vsel(codes, c4, codes, sel);
            vcmps_gt(sel, amag, 2.5f, full); vsel(codes, c5, codes, sel);
            if constexpr (RoundEven) { vcmps_ge(sel, amag, 3.5f, full); } else { vcmps_gt(sel, amag, 3.5f, full); }
            vsel(codes, c6, codes, sel);
            vcmps_gt(sel, amag, 5.0f, full); vsel(codes, c7, codes, sel);
            vshrs(sign, (vector_s32&)norm, (uint16_t)28, full, MODE_ZEROING);
            vbr(smask, 8);
            vand(sign, sign, smask, full, MODE_ZEROING);
            vor(codes, codes, sign, full, MODE_ZEROING);
            vdintlv(even_c, odd_c, codes, codes);
            vshls(odd_c, odd_c, (uint16_t)4, lo, MODE_ZEROING);
            vor(packed, even_c, odd_c, lo, MODE_ZEROING);
            vsts((vector_u8&)packed, payload, seg * 32, PK4_B32, lo);
        }
        vector_bf16 fbf;
        vcvt(fbf, all_scales, lo, ROUND_R, RS_DISABLE, PART_EVEN);
        vsts(fbf, factors, 0, PK_B32, lo);
    }
}

// Match decode_indexer.py::publish_index_rows (128-dim RMSNorm + RoPE + group-32 E8M0 MXFP4).
__tf__ PTO_INTERNAL OP_NAME(TCVT) OP_TYPE(element_wise)
void indexKeyPublishVF(Vec<uint8_t, 1, 64>::TileDType __out__ payload_arg,
                       Vec<uint32_t, 1, 8>::TileDType __out__ scale_arg,
                       Vec<BF, 1, 128>::TileDType __in__ src_arg,
                       Vec<BF, 1, 128>::TileDType __in__ gamma_arg,
                       Vec<float, 1, 32>::TileDType __in__ cos_arg,
                       Vec<float, 1, 32>::TileDType __in__ sin_arg) {
    auto src = (__ubuf__ BF*)__cce_get_tile_ptr(src_arg);
    auto gain = (__ubuf__ BF*)__cce_get_tile_ptr(gamma_arg);
    auto c = (__ubuf__ float*)__cce_get_tile_ptr(cos_arg);
    auto s = (__ubuf__ float*)__cce_get_tile_ptr(sin_arg);
    auto payload = (__ubuf__ uint8_t*)__cce_get_tile_ptr(payload_arg);
    auto scales = (__ubuf__ uint32_t*)__cce_get_tile_ptr(scale_arg);
    __VEC_SCOPE__ {
        MaskReg full = pset_b32(PAT_ALL), lo = pset_b32(PAT_VL32), first = pset_b32(PAT_VL1);
        MaskReg hi;
        pnot(hi, lo, full);
        vector_bf16 s0bf, s1bf, g0bf, g1bf;
        vector_f32 v0, v1, g0, g1, sq0, sq1, sum0, sum1, sqsum, mean, denom, one, inv;
        vlds(s0bf, src, 0, UNPK_B16);
        vlds(s1bf, src, 64, UNPK_B16);
        vlds(g0bf, gain, 0, UNPK_B16);
        vlds(g1bf, gain, 64, UNPK_B16);
        vcvt(v0, s0bf, full, PART_EVEN);
        vcvt(v1, s1bf, full, PART_EVEN);
        vcvt(g0, g0bf, full, PART_EVEN);
        vcvt(g1, g1bf, full, PART_EVEN);
        vmul(sq0, v0, v0, full, MODE_ZEROING);
        vmul(sq1, v1, v1, full, MODE_ZEROING);
        vcadd(sum0, sq0, full, MODE_ZEROING);
        vcadd(sum1, sq1, full, MODE_ZEROING);
        vdup(sum0, sum0, full, POS_LOWEST, MODE_ZEROING);
        vdup(sum1, sum1, full, POS_LOWEST, MODE_ZEROING);
        vadd(sqsum, sum0, sum1, full, MODE_ZEROING);
        vmuls(mean, sqsum, 0.0078125f, full, MODE_ZEROING);
        vadds(mean, mean, 1.e-6f, full, MODE_ZEROING);
        vsqrt(denom, mean, full, MODE_ZEROING);
        vbr(one, 1.0f);
        vdiv(inv, one, denom, full, MODE_ZEROING);

        vector_s32 exp_pair[2];
        vector_s32 c1, c2, c3, c4, c5, c6, c7, smask;
        vbr(c1, 1); vbr(c2, 2); vbr(c3, 3); vbr(c4, 4); vbr(c5, 5); vbr(c6, 6); vbr(c7, 7); vbr(smask, 8);
#pragma unroll
        for (uint16_t half = 0; half < 2; ++half) {
            vector_f32 z = half == 0 ? v0 : v1;
            vector_f32 g = half == 0 ? g0 : g1;
            vector_bf16 zbf;
            vmul(z, z, inv, full, MODE_ZEROING);
            vmul(z, z, g, full, MODE_ZEROING);
            vcvt(zbf, z, full, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(z, zbf, full, PART_EVEN);
            if (half == 1) {
                vector_f32 even, odd, cv, sv, ra, rb, ia, ib, real, imag, rot, unused;
                vlds(cv, c, 0, NORM);
                vlds(sv, s, 0, NORM);
                vdintlv(even, odd, z, z);
                vmul(ra, even, cv, lo, MODE_ZEROING);
                vmul(rb, odd, sv, lo, MODE_ZEROING);
                vsub(real, ra, rb, lo, MODE_ZEROING);
                vmul(ia, even, sv, lo, MODE_ZEROING);
                vmul(ib, odd, cv, lo, MODE_ZEROING);
                vadd(imag, ia, ib, lo, MODE_ZEROING);
                vintlv(rot, unused, real, imag);
                vcvt(zbf, rot, full, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(z, zbf, full, PART_EVEN);
            }
            vector_f32 mag, l, h, factor, norm, amag;
            vector_s32 lc, hc, el, eh, expv, fbits, codes, sign, ec, oc, packed;
            vabs(mag, z, full, MODE_ZEROING);
            vcmax(l, mag, lo, MODE_ZEROING);
            vcmax(h, mag, hi, MODE_ZEROING);
            vmaxs(l, l, 7.052966104933725e-38f, full, MODE_ZEROING);
            vmaxs(h, h, 7.052966104933725e-38f, full, MODE_ZEROING);
            vmuls(l, l, 1.0f / 6.0f, full, MODE_ZEROING);
            vmuls(h, h, 1.0f / 6.0f, full, MODE_ZEROING);
            vadds(lc, (vector_s32&)l, 8388607, full, MODE_ZEROING);
            vadds(hc, (vector_s32&)h, 8388607, full, MODE_ZEROING);
            vshrs(lc, lc, (uint16_t)23, full, MODE_ZEROING);
            vshrs(hc, hc, (uint16_t)23, full, MODE_ZEROING);
            vdup(el, lc, full, POS_LOWEST, MODE_ZEROING);
            vdup(eh, hc, full, POS_LOWEST, MODE_ZEROING);
            vsel(expv, el, eh, lo);
            vshls(hc, hc, (uint16_t)8, full, MODE_ZEROING);
            vor(exp_pair[half], lc, hc, full, MODE_ZEROING);
            vshls(fbits, expv, (uint16_t)23, full, MODE_ZEROING);
            factor = (vector_f32&)fbits;
            vdiv(norm, z, factor, full, MODE_ZEROING);
            vabs(amag, norm, full, MODE_ZEROING);
            vbr(codes, 0);
            MaskReg sel;
            vcmps_gt(sel, amag, 0.25f, full); vsel(codes, c1, codes, sel);
            vcmps_ge(sel, amag, 0.75f, full); vsel(codes, c2, codes, sel);
            vcmps_gt(sel, amag, 1.25f, full); vsel(codes, c3, codes, sel);
            vcmps_ge(sel, amag, 1.75f, full); vsel(codes, c4, codes, sel);
            vcmps_gt(sel, amag, 2.5f, full);  vsel(codes, c5, codes, sel);
            vcmps_ge(sel, amag, 3.5f, full);  vsel(codes, c6, codes, sel);
            vcmps_gt(sel, amag, 5.0f, full);  vsel(codes, c7, codes, sel);
            vshrs(sign, (vector_s32&)norm, (uint16_t)28, full, MODE_ZEROING);
            vand(sign, sign, smask, full, MODE_ZEROING);
            vor(codes, codes, sign, full, MODE_ZEROING);
            vdintlv(ec, oc, codes, codes);
            vshls(oc, oc, (uint16_t)4, lo, MODE_ZEROING);
            vor(packed, ec, oc, lo, MODE_ZEROING);
            vsts((vector_u8&)packed, payload, half * 32, PK4_B32, lo);
        }
        vector_s32 word;
        vshls(exp_pair[1], exp_pair[1], (uint16_t)16, full, MODE_ZEROING);
        vor(word, exp_pair[0], exp_pair[1], full, MODE_ZEROING);
        vsts((vector_u32&)word, scales, 0, ONEPT_B32, first);
    }
}

__aicore__ inline void c2a_publish_token(Args args, int token, int active, int state_blocks, bool precomputed,
                                         bool& valid_out, int& state_row_out) {
    // Load small metadata arrays into UB once so scalar checks never read stale GM cache lines.
    Vec<int32_t, 1, 8> pos_t, req_t;
    Vec<int32_t, 1, 8> qstart_t, stable_t;
    Vec<int64_t, 1, 8> slots_t;
    load_vec<int32_t, 1, 8>(pos_t, 0, data<int32_t>(args, POS_IDS));
    load_vec<int32_t, 1, 8>(req_t, 64, data<int32_t>(args, REQ_IDS));
    load_vec<int32_t, 1, 8>(qstart_t, 128, data<int32_t>(args, QUERY_START_LOC));
    load_vec<int32_t, 1, 8>(stable_t, 192, data<int32_t>(args, STATE_TABLE));
    load_vec<int64_t, 1, 8>(slots_t, 256, data<int64_t>(args, CMP_SLOTS));
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

    const int req = req_t.GetValue(token);
    const int pos = pos_t.GetValue(token);
    const int start = req == 0 ? qstart_t.GetValue(0) : active;
    const int end = req == 0 ? qstart_t.GetValue(1) : 0;
    const int block = req == 0 ? stable_t.GetValue(0) : -1;
    const bool valid = (req == 0 && block >= 0 && block < state_blocks && pos >= 0 && token >= start && token < end);
    valid_out = valid;
    state_row_out = valid ? block * STATE_CAP + (pos % STATE_CAP) : -1;

    if (valid && (pos & 1) == 1) {
        Vec<float, 1, 512> ck, cs, pk, ps, scratch;
        Vec<BF, 1, 512> gamma, latent, work;
        Vec<float, 1, 32> cosv, sinv;
        Vec<uint8_t, 1, 256> payload;
        Vec<BF, 1, 64> factors;
        auto kv_base = cmp_kv_ptr<float>(args, precomputed);
        auto score_base = cmp_score_ptr<float>(args, precomputed);
        load_vec<float, 1, 512>(ck, 1024, kv_base + token * 512);
        load_vec<float, 1, 512>(cs, 3072, score_base + token * 512);
        if (token > start) {
            load_vec<float, 1, 512>(pk, 5120, kv_base + (token - 1) * 512);
            load_vec<float, 1, 512>(ps, 7168, score_base + (token - 1) * 512);
        } else {
            const int hrow = block * STATE_CAP + ((pos - 1) % STATE_CAP);
            load_vec<float, 1, 512>(pk, 5120, data<float>(args, STATE_CACHE) + hrow * 1024);
            load_vec<float, 1, 512>(ps, 7168, data<float>(args, STATE_CACHE) + hrow * 1024 + 512);
        }
        load_vec<BF, 1, 512>(gamma, 9216, data<BF>(args, CMP_NORM));
        TASSIGN(scratch, 10240);
        TASSIGN(latent, 12288);
        TASSIGN(work, 13312);
        TASSIGN(payload, 14336);
        TASSIGN(factors, 14592);
        loaded();
        c2aPoolNormVF(latent.data(), ck.data(), cs.data(), pk.data(), ps.data(), gamma.data(), scratch.data());
        computed();
        store_vec<BF, 1, 512>(ws<BF>(args, LATENT) + token * 512, latent);

        int64_t target = slots_t.GetValue(token);
        for (int r = token + 1; r < active && target >= 0; ++r) {
            if (slots_t.GetValue(r) == target && req_t.GetValue(r) == 0 && (pos_t.GetValue(r) & 1) == 1 &&
                r >= start && r < end)
                target = -1;
        }
        if (target >= 0) {
            load_vec<float, 1, 32>(cosv, 14848, data<float>(args, CMP_COSINE) + token * 32);
            load_vec<float, 1, 32>(sinv, 15104, data<float>(args, CMP_SINE) + token * 32);
            loaded();
            set_flag(PIPE_V, PIPE_S, EVENT_ID7);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
            set_ctrl(sbitset1(get_ctrl(), 60));
            cmpRotateQuantVF<false>(payload.data(), factors.data(), latent.data(), cosv.data(), sinv.data(),
                                    work.data());
            set_flag(PIPE_V, PIPE_S, EVENT_ID7);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
            set_ctrl(sbitset0(get_ctrl(), 60));
            computed();
            store_vec<uint8_t, 1, 256>(data<uint8_t>(args, COMPRESSED) + target * 320, payload);
            Vec<uint8_t, 1, 64> fbytes;
            TASSIGN(fbytes, 14592);
            store_vec<uint8_t, 1, 64>(data<uint8_t>(args, COMPRESSED) + target * 320 + 256, fbytes);
        }
    } else {
        Vec<BF, 1, 512> zero;
        TASSIGN(zero, 1024);
        TEXPANDS(zero, BF(0));
        computed();
        store_vec<BF, 1, 512>(ws<BF>(args, LATENT) + token * 512, zero);
    }
}

__aicore__ inline void c1a_publish_token(Args args, int token, int active, bool precomputed) {
    Vec<int64_t, 1, 8> slots_t;
    load_vec<int64_t, 1, 8>(slots_t, 0, data<int64_t>(args, CMP_SLOTS));
    Vec<BF, 1, 512> src, gamma, latent, work;
    Vec<float, 1, 32> cosv, sinv;
    Vec<uint8_t, 1, 256> payload;
    Vec<BF, 1, 64> factors;
    load_vec<BF, 1, 512>(src, 1024, cmp_kv_ptr<BF>(args, precomputed) + token * 512);
    load_vec<BF, 1, 512>(gamma, 2048, data<BF>(args, CMP_NORM));
    load_vec<float, 1, 32>(cosv, 3072, data<float>(args, CMP_COSINE) + token * 32);
    load_vec<float, 1, 32>(sinv, 3328, data<float>(args, CMP_SINE) + token * 32);
    TASSIGN(latent, 4096);
    TASSIGN(work, 5120);
    TASSIGN(payload, 6144);
    TASSIGN(factors, 6400);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    loaded();
    c1aNormVF(latent.data(), src.data(), gamma.data());
    computed();
    store_vec<BF, 1, 512>(ws<BF>(args, LATENT) + token * 512, latent);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

    int64_t target = slots_t.GetValue(token);
    for (int r = token + 1; r < active && target >= 0; ++r) {
        if (slots_t.GetValue(r) == target)
            target = -1;
    }
    if (target >= 0) {
        set_flag(PIPE_V, PIPE_S, EVENT_ID7);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
        set_ctrl(sbitset1(get_ctrl(), 60));
        cmpRotateQuantVF<true>(payload.data(), factors.data(), latent.data(), cosv.data(), sinv.data(), work.data());
        set_flag(PIPE_V, PIPE_S, EVENT_ID7);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
        set_ctrl(sbitset0(get_ctrl(), 60));
        computed();
        store_vec<uint8_t, 1, 256>(data<uint8_t>(args, COMPRESSED) + target * 320, payload);
        Vec<uint8_t, 1, 64> fbytes;
        TASSIGN(fbytes, 6400);
        store_vec<uint8_t, 1, 64>(data<uint8_t>(args, COMPRESSED) + target * 320 + 256, fbytes);
    }
}

__aicore__ inline void publish_one_index_key(Args args, int token, int active) {
    // Run up to 8 tokens in parallel across AIV0s: each writes its own 64-byte cache-line
    // INDEX_CACHE payload directly and stages its 4-byte E8M0 scale into a disjoint 64-byte
    // workspace line so worker 0 can commit all scales without adjacent-store tearing.
    Vec<int64_t, 1, 8> slots_t;
    Vec<BF, 1, 128> gamma;
    load_vec<int64_t, 1, 8>(slots_t, 0, data<int64_t>(args, CMP_SLOTS));
    load_vec<BF, 1, 128>(gamma, 256, data<BF>(args, INDEX_NORM));
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    int64_t slot = slots_t.GetValue(token);
    for (int r = token + 1; r < active && slot >= 0; ++r) {
        if (slots_t.GetValue(r) == slot)
            slot = -1;
    }
    if (slot < 0)
        return;
    Vec<BF, 1, 128> key;
    Vec<float, 1, 32> cosv, sinv;
    Vec<uint8_t, 1, 64> payload;
    Vec<uint32_t, 1, 8> scale_w;
    load_vec<BF, 1, 128>(key, 512, ws<BF>(args, PROJ_KEY) + token * 128);
    load_vec<float, 1, 32>(cosv, 768, data<float>(args, CMP_COSINE) + token * 32);
    load_vec<float, 1, 32>(sinv, 1024, data<float>(args, CMP_SINE) + token * 32);
    TASSIGN(payload, 1280);
    TASSIGN(scale_w, 1536);
    loaded();
    set_flag(PIPE_V, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
    set_ctrl(sbitset1(get_ctrl(), 60));
    indexKeyPublishVF(payload.data(), scale_w.data(), key.data(), gamma.data(), cosv.data(), sinv.data());
    set_flag(PIPE_V, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
    set_ctrl(sbitset0(get_ctrl(), 60));
    computed();
    store_vec<uint8_t, 1, 64>(data<uint8_t>(args, INDEX_CACHE) + slot * 64, payload);
    store_vec<uint32_t, 1, 8>(ws<uint32_t>(args, IDX_SCALES) + token * 16, scale_w);
}

__aicore__ inline void commit_index_key_scales(Args args, int active) {
    Vec<int64_t, 1, 8> slots_t;
    Vec<uint32_t, 8, 16> scales_t;
    load_vec<int64_t, 1, 8>(slots_t, 0, data<int64_t>(args, CMP_SLOTS));
    load_vec<uint32_t, 8, 16>(scales_t, 256, ws<uint32_t>(args, IDX_SCALES));
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    for (int token = 0; token < active; ++token) {
        int64_t slot = slots_t.GetValue(token);
        for (int r = token + 1; r < active && slot >= 0; ++r) {
            if (slots_t.GetValue(r) == slot)
                slot = -1;
        }
        if (slot < 0)
            continue;
        copy_ubuf_to_gm_align_v2(data<uint8_t>(args, INDEX_CACHE_SCALE) + slot * 4,
                                 (__ubuf__ uint8_t*)(256 + token * 64), 0, 1, 4, 0, 0, 0);
    }
}

__aicore__ inline void source_vector(Args args, int worker, int active, int state_blocks, bool is_c2a,
                                     bool precomputed) {
    const int lane = get_sub_block_id(args);
    if (!precomputed && lane == 0)
        wait_intra_block(PIPE_MTE2, SRC_LOCAL_CMP_READY);

    bool valid = false;
    int state_row = -1;
    if (lane == 0 && worker < active) {
        if (is_c2a)
            c2a_publish_token(args, worker, active, state_blocks, precomputed, valid, state_row);
        else
            c1a_publish_token(args, worker, active, precomputed);
    } else if (lane == 0 && worker >= active && worker < 16) {
        Vec<BF, 1, 512> zero;
        TASSIGN(zero, 0);
        TEXPANDS(zero, BF(0));
        computed();
        store_vec<BF, 1, 512>(ws<BF>(args, LATENT) + worker * 512, zero);
    }
    mega_sync::aiv_signal<SRC_AIV_POOL_DONE>();
    mega_sync::aiv_wait<SRC_AIV_POOL_DONE, PIPE_MTE2>();

    // Commit C2A state rows only after every odd token has read prior STATE_CACHE history.
    if (is_c2a && lane == 0 && worker < active && valid && state_row >= 0) {
        Vec<float, 1, 512> kv, sc;
        load_vec<float, 1, 512>(kv, 0, cmp_kv_ptr<float>(args, precomputed) + worker * 512);
        load_vec<float, 1, 512>(sc, 2048, cmp_score_ptr<float>(args, precomputed) + worker * 512);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        store_vec<float, 1, 512>(data<float>(args, STATE_CACHE) + state_row * 1024, kv);
        store_vec<float, 1, 512>(data<float>(args, STATE_CACHE) + state_row * 1024 + 512, sc);
    }
    mega_sync::aiv_signal<SRC_AIV_LATENT_DONE>();
    mega_sync::aiv_forward_to_aic<SRC_AIV_LATENT_DONE, SRC_LOCAL_LATENT_READY>(lane == 0 && worker < 4);

    if (lane == 0) {
        wait_intra_block(PIPE_MTE2, SRC_LOCAL_IDXK_READY);
        if (worker < active) {
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
            publish_one_index_key(args, worker, active);
        }
    }
    mega_sync::aiv_signal<SRC_AIV_IDX_SCALES_DONE>();
    if (lane == 0 && worker == 0 && active > 0) {
        mega_sync::aiv_wait<SRC_AIV_IDX_SCALES_DONE, PIPE_MTE2>();
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        commit_index_key_scales(args, active);
    } else {
        mega_sync::aiv_wait<SRC_AIV_IDX_SCALES_DONE, PIPE_MTE3>();
    }
}
#endif
} // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    set_atomic_none();
    const int worker = get_block_idx(args);
    const int tokens = static_cast<int>(args[TOKENS]);
    const int active = tokens < 0 ? 0 : (tokens > MAX_T ? MAX_T : tokens);
    const int state_blocks = static_cast<int>(args[STATE_BLOCKS]);
    const int mode = static_cast<int>(args[IS_C2A]);
    const bool is_c2a = (mode & 1) != 0;
    const bool precomputed = mode >= 2;
#if defined(__DAV_CUBE__)
    source_cube(args, worker, is_c2a, precomputed);
#elif defined(__DAV_VEC__)
    const auto saved = get_ctrl();
    set_ctrl(sbitset0(saved, 60));
    set_mask_norm();
    set_vector_mask(-1, -1);
    source_vector(args, worker, active, state_blocks, is_c2a, precomputed);
    set_flag(PIPE_V, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
    set_ctrl(saved);
#endif
    pipe_barrier(PIPE_ALL);
}
