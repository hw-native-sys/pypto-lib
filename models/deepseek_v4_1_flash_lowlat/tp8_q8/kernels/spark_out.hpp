// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// B1 draft attention, seven live queries, eight local heads. The seven
// queries in this request see the same 128 context + 7 draft keys. All
// three 64-key recurrences and the per-query masks remain independent.
#ifndef STACK_DRAFT_CHAIN
#define SPARK_STAGE
#include "attn_out.hpp"
#endif

namespace fast::spark {
constexpr int Heads = 8, D = 512, Positions = 192, Span = 64, Line = 544;
constexpr int Keys = 0, Q = Positions * D * 2, Prob = Q + 16 * D * 2;
constexpr int Ids = 2048, Temp = 4096, Scores = 8192, P = 12288, State = 16384;
constexpr int Bias = 17408, Cos = 17920, Sin = 18176, Values = 24576;
constexpr int Data = Values + 3 * 8192, Scale = Data + 2048;
static_assert(Prob + 3 * 2048 < 340 * 1024 && P + 3 * 1280 <= State && Temp + 4096 <= Scores);

#ifdef __DAV_CUBE__
__aicore__ inline void attention(args_t a, int token) {
    SetLoop3Para();
    set_mte2_nz_para((16ULL << 32) | (1ULL << 16) | 1);
    copy_gm_to_cbuf_multi_nd2nz((__cbuf__ uint16_t *)Q, arg<uint16_t>(a, 0) + token * Heads * D, 0, D * 2, 0,
                                Heads, D, 0, false);
    order<PIPE_MTE2, PIPE_MTE1>();
    load_cbuf_to_ca((__ca__ uint16_t *)0, (__cbuf__ uint16_t *)Q, 0, 0, 1, 32, 1, 1, false);
    recv2<PIPE_MTE2>(0);
    to_l1(Keys, (bytes)arg<uint16_t>(a, 10), Positions * D * 2);
    order<PIPE_MTE2, PIPE_MTE1>();
    // Same two K256 accumulations per panel as the draft producer.
    for (int j = 0; j < 3; ++j) {
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            if (j)
                take<PIPE_M, PIPE_MTE1>(b);
            auto x = (__ca__ bfloat16_t *)(uint64_t)(b * 8192);
            auto w = (__cb__ bfloat16_t *)(uint64_t)(b * 32768);
            load_cbuf_to_cb((__cb__ uint16_t *)w, (__cbuf__ uint16_t *)Keys, j * 4, b * 16, 4, 16, 12, 4,
                            false);
            order<PIPE_MTE1, PIPE_M>(b);
            mad((__cc__ float *)(uint64_t)(j * 4096), x, w, 16, 256, Span, 0, false, false, !b);
            if (j < 2)
                signal<PIPE_M, PIPE_MTE1>(b);
        }
    }
    order<PIPE_M, PIPE_FIX>();
#pragma unroll
    for (int j = 0; j < 3; ++j)
        give_result<Span, 8>(Scores + j * 1024, j * 4096);
    send2<PIPE_FIX>(1);
    recv2<PIPE_MTE1>(2);
    for (int j = 0; j < 3; ++j) {
        auto x = (__ca__ bfloat16_t *)(uint64_t)(j * 2048);
        load_cbuf_to_ca((__ca__ uint16_t *)x, (__cbuf__ uint16_t *)(uint64_t)(Prob + 2048 * j), 0, 0, 1, 4, 1,
                        1, false);
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            if (j)
                take<PIPE_M, PIPE_MTE1>(b);
            auto w = (__cb__ bfloat16_t *)(uint64_t)(b * 32768);
            load_cbuf_to_cb((__cb__ uint16_t *)w, (__cbuf__ uint16_t *)Keys, j * 4, b * 16, 4, 16, 12, 16,
                            true);
            order<PIPE_MTE1, PIPE_M>(b);
            auto sum = (__cc__ float *)(uint64_t)(16384 + j * 32768 + b * 16384);
            mad(sum, x, w, 16, Span, 256, 0, false, false, true);
            if (j < 2)
                signal<PIPE_M, PIPE_MTE1>(b);
        }
    }
    order<PIPE_M, PIPE_FIX>();
#pragma unroll
    for (int j = 0; j < 3; ++j)
        give_result<D, 8>(Values + 8192 * j, 16384 + j * 32768);
    send2<PIPE_FIX>(3);
}
#else
__aicore__ inline void stage_keys(args_t a, int worker) {
    // Use each physical row once. Each AIV owns three key positions,
    // including mask padding. One strided store produces L1-ready NZ.
    auto indices = arg<int32_t>(a, 2) + worker * 3;
    auto pool = arg(a, 1);
    to_ub(Ids, (bytes)indices, 12);
    attn::collect<3, Line>(pool, indices, 0);
    order<PIPE_MTE2, PIPE_V>();
    attn::decode<false, 3>((row)0, (__ubuf__ uint16_t *)Temp, (__ubuf__ int32_t *)Ids);
    order<PIPE_V, PIPE_MTE3>();
    auto dst = (bytes)arg<uint16_t>(a, 10) + worker * 3 * 32;
    copy_ubuf_to_gm_align_v2(dst, (row)Temp, 0, 32, 3 * 32, 0, Positions * 32, 4 * 32);
}
__aicore__ inline void probabilities(__ubuf__ float *logits, __ubuf__ int32_t *ids, __ubuf__ float *bias,
                                     __ubuf__ uint16_t *prob, __ubuf__ float *state) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        auto one = pset_b32(PAT_VL1);
        auto store = pset_b16(PAT_ALL);
        MaskReg valid[3];
        vector_f32 bottom;
        vbr(bottom, -1.e30f);
#pragma unroll
        for (uint16_t j = 0; j < 3; ++j) {
            vector_s32 v;
            vlds(v, ids, j * 64, NORM);
            vcmps_ge(valid[j], v, 0, all);
        }
        for (uint16_t h = 0; h < 4; ++h) {
            vector_f32 peak, den;
            vbr(peak, -1.e30f);
            vbr(den, 0.f);
#pragma unroll
            for (uint16_t j = 0; j < 3; ++j) {
                vector_f32 x, masked, pmax, new_peak, cut, weights, mass;
                vlds(x, logits, j * 256 + h * 64, NORM);
                vmuls(x, x, 0.0441941731f, all, MODE_ZEROING);
                vsel(masked, x, bottom, valid[j]);
                vcmax(pmax, masked, all, MODE_ZEROING);
                vmax(new_peak, peak, pmax, one, MODE_ZEROING);
                vdup(cut, new_peak, all, POS_LOWEST, MODE_ZEROING);
                vexpdif(weights, x, cut, valid[j], PART_ODD);
                vcadd(mass, weights, all, MODE_ZEROING);
                if (j) {
                    vector_f32 correction, prior;
                    vexpdif(correction, peak, new_peak, one, PART_ODD);
                    vsts(correction, state, j * 64 + h, ONEPT_B32, one);
                    vmul(prior, den, correction, one, MODE_ZEROING);
                    vadd(den, prior, mass, one, MODE_ZEROING);
                } else
                    den = mass;
                peak = new_peak;
                vector_bf16 rounded, packed, unused;
                vcvt(rounded, weights, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vdintlv(packed, unused, rounded, rounded);
                auto dst = prob + j * 640 + 16 * h;
                vsstb((vector_u16 &)packed, dst, uint32_t(5 << 16), store, POST_UPDATE);
            }
            vector_f32 sink, limit, keep, extra, scaled, total, inv;
            vlds(sink, bias, h, BRC_B32);
            vmax(limit, peak, sink, one, MODE_ZEROING);
            vexpdif(keep, peak, limit, one, PART_ODD);
            vexpdif(extra, sink, limit, one, PART_ODD);
            vmul(scaled, den, keep, one, MODE_ZEROING);
            vadd(total, scaled, extra, one, MODE_ZEROING);
            vmaxs(total, total, 1.f, one, MODE_ZEROING);
            vdiv(inv, keep, total, one, MODE_ZEROING);
            vsts(inv, state, h, ONEPT_B32, one);
        }
    }
}
__aicore__ inline void complete(__ubuf__ float *values, __ubuf__ float *state, __ubuf__ uint32_t *cosine,
                                __ubuf__ uint32_t *sine, row dst, __ubuf__ uint16_t *scales
#ifdef SWA_STAGE
                                ,
                                __ubuf__ float *bias
#endif
) {
    __VEC_SCOPE__ {
        auto p = pset_b32(PAT_ALL);
        vector_s32 row_ids, packed_rows;
        vbr(packed_rows, 0);
        vci(row_ids, 0, INC_ORDER);
        vector_u32 idx, flip, pair;
        vbr(flip, 1U);
        vshrs(idx, (vector_u32 &)row_ids, (uint16_t)1, p, MODE_ZEROING);
        vxor(pair, (vector_u32 &)row_ids, flip, p, MODE_ZEROING);
        MaskReg even;
        vcmp_lt(even, (vector_u32 &)row_ids, pair, p);
        vector_f32 cs, sn;
        vgather2((vector_u32 &)cs, cosine, idx, p);
        vgather2((vector_u32 &)sn, sine, idx, p);
        for (uint16_t h = 0; h < 4; ++h) {
            vector_f32 c1, c2, inv;
#ifdef SWA_STAGE
            // A target SWA query has one 128-key block. Do not apply
            // the draft's correction, denominator clamp or VEXPDIF.
            vector_f32 peak, den, s, cap, m;
            vlds(peak, state, h, BRC_B32);
            vlds(den, state, h + 64, BRC_B32);
            vlds(s, bias, h, BRC_B32);
            vmax(cap, peak, s, p, MODE_ZEROING);
            vsub(m, peak, cap, p, MODE_ZEROING);
            vsub(s, s, cap, p, MODE_ZEROING);
            vexp(m, m, p, MODE_ZEROING);
            vexp(s, s, p, MODE_ZEROING);
            vmul(den, den, m, p, MODE_ZEROING);
            vadd(den, den, s, p, MODE_ZEROING);
            vdiv(inv, m, den, p, MODE_ZEROING);
#else
            vlds(inv, state, h, BRC_B32);
            vlds(c1, state, 64 + h, BRC_B32);
            vlds(c2, state, 128 + h, BRC_B32);
#endif
            for (uint16_t j = 0; j < 8; ++j) {
                int off = h * 512 + j * 64;
                vector_f32 a, b, c, u, y;
                vlds(a, values, off, NORM);
#ifdef SWA_STAGE
                vmul(y, a, inv, p, MODE_ZEROING);
#else
                vlds(b, values, 2048 + off, NORM);
                vlds(c, values, 4096 + off, NORM);
                vmul(u, a, c1, p, MODE_ZEROING);
                vadd(y, u, b, p, MODE_ZEROING);
                vmul(u, y, c2, p, MODE_ZEROING);
                vadd(y, u, c, p, MODE_ZEROING);
                vmul(y, y, inv, p, MODE_ZEROING);
#endif
                vector_bf16 z;
                vcvt(z, y, p, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(y, z, p, PART_EVEN);
                if (j == 7) {
                    vector_f32 other, re, im;
                    vselr((vector_u32 &)other, (vector_u32 &)y, pair);
                    vmul(u, y, cs, p, MODE_ZEROING);
                    vmul(other, other, sn, p, MODE_ZEROING);
                    vadd(re, u, other, p, MODE_ZEROING);
                    vsub(im, u, other, p, MODE_ZEROING);
                    vsel(y, re, im, even);
                    vcvt(z, y, p, ROUND_R, RS_DISABLE, PART_EVEN);
                    vcvt(y, z, p, PART_EVEN);
                }
                QUANT_AND_MAP(y, dst, h * 8 + j, h * 8 + j)
            }
        }
        vsts((vector_u16 &)packed_rows, scales, 0, PK_B32, pset_b32(PAT_VL32));
    }
}
#ifndef SWA_STAGE
__aicore__ inline void attend(args_t a, int token, int lane) {
    set_intra_block(PIPE_S, 0);
    to_ub(Ids, (bytes)(arg<int32_t>(a, 2) + token * 192), 768);
    to_ub(Bias, (bytes)(arg<float>(a, 3) + lane * 4), 16);
    to_ub(Cos, (bytes)(arg<float>(a, 4) + token * 32), 128);
    to_ub(Sin, (bytes)(arg<float>(a, 5) + token * 32), 128);
    order<PIPE_MTE2, PIPE_V>();
    wait_intra_block(PIPE_V, 1);
    probabilities((__ubuf__ float *)Scores, (__ubuf__ int32_t *)Ids, (__ubuf__ float *)Bias,
                  (__ubuf__ uint16_t *)P, (__ubuf__ float *)State);
    order<PIPE_V, PIPE_MTE3>();
#pragma unroll
    for (int j = 0; j < 3; ++j)
        copy_ubuf_to_cbuf((block)(uint64_t)(Prob + 2048 * j + lane * 128), (row)(uint64_t)(P + 1280 * j), 0,
                          4, 4, 1, 12);
    set_intra_block(PIPE_MTE3, 2);
    wait_intra_block(PIPE_V, 3);
    complete((__ubuf__ float *)Values, (__ubuf__ float *)State, (__ubuf__ uint32_t *)Cos,
             (__ubuf__ uint32_t *)Sin, (row)Data, (__ubuf__ uint16_t *)Scale);
    order<PIPE_V, PIPE_MTE3>();
    to_gm(arg(a, 11) + (2 * token + lane) * 2048, Data, 1, 2048, 2048);
    to_gm(arg(a, 12) + (2 * token + lane) * 64, Scale, 1, 64, 64);
}
#endif
#endif
} // namespace fast::spark

#ifndef SWA_STAGE
#ifdef STACK_DRAFT_CHAIN
__aicore__ inline void chained_spark(__gm__ int64_t *args) {
#else
extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
#endif
    using namespace fast;
    const int tile = get_block_idx(args);
    auto ctrl = get_ctrl();
#ifdef __DAV_CUBE__
    set_ctrl(sbitset0(ctrl, 51));
    // WO_A/B prefetch runs alongside the seven attention producers.
    if (tile < 16) {
        to_l1(ao::Sw, arg(args, 7) + tile * 8192, 8192);
        to_l1(ao::Weight, arg(args, 6) + tile * 262144, 262144, 6);
    }
    dense::cache_b(arg(args, 8), arg(args, 9), tile);
    if (tile >= 16 && tile < 23)
        spark::attention(args, tile - 16);
#ifdef STACK_DRAFT_CHAIN
    inner_clock<5, 1>(args, tile);
    if (tile < 16) {
        order<PIPE_MTE2, PIPE_MTE1>(7);
        ao::stage_weight(0);
        ao::stage_weight(1);
    }
#endif
    recv2<PIPE_S>(4);
#ifdef STACK_DRAFT_CHAIN
    inner_clock<5, 3>(args, tile);
    if (tile < 16)
        ao::first<true>(args, tile);
    inner_clock<5, 4>(args, tile);
#else
    if (tile < 16)
        ao::first(args);
#endif
    ffts_cross_core_sync(PIPE_FIX, (12u << 8) | 1u);
    wait_flag_dev(PIPE_S, 12);
#ifdef STACK_DRAFT_CHAIN
    inner_clock<5, 8>(args, tile);
#endif
    dense::project_b(arg(args, 13), arg(args, 14));
#ifdef STACK_DRAFT_CHAIN
    // Each Vector lane receives four rows. The final padded row is
    // excluded from the residual and from every subsequent KV update.
    give_result<160, 8>(down::Total, 0);
    send2<PIPE_FIX>(5);
#else
    dense::store<5120, 160>(arg<bfloat16_t>(args, 15), tile);
#endif
#else
    int lane = get_sub_block_id(args);
    set_ctrl(sbitset1(ctrl, 60));
    spark::stage_keys(args, tile * 2 + lane);
    ffts_cross_core_sync(PIPE_MTE3, (9u << 8) | 1u);
    wait_flag_dev(PIPE_S, 9);
    if (tile >= 16 && tile < 23)
        spark::attend(args, tile - 16, lane);
    ffts_cross_core_sync(PIPE_MTE3, (10u << 8) | 1u);
    wait_flag_dev(PIPE_S, 10);
    set_intra_block(PIPE_S, 4);
    if (tile < 16) {
        wait_intra_block(PIPE_V, 1);
        dense::requant((__ubuf__ float *)dense::Result, (row)dense::Out, (__ubuf__ uint16_t *)dense::Stat);
        order<PIPE_V, PIPE_MTE3>();
        to_gm(arg(args, 13) + lane * 4096 + tile * 64, dense::Out, 4, 64, 1024);
        to_gm(arg(args, 14) + tile * 32 + lane * 8, dense::Stat, 1, 8, 8);
        set_intra_block(PIPE_MTE3, 2);
    }
#endif
    pipe_barrier(PIPE_ALL);
    set_ctrl(ctrl);
}
#endif
