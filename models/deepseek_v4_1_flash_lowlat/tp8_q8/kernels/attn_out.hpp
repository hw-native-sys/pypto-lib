// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// One fixed 32-MIX launch. The last QK/PV use of L1 is followed by two
// independent weight reads while all AIVs finish the five-way recurrence.
// 0..4 Q and two key sources/indices, 5..7 sink and rotation, 8..11 O
// weights, 12..13 prefix state, 14..17 two MX pairs, 18 TP partial.

// Continue the original FP32 numerator and denominator in 128-key order.
// Each vector pipeline owns a fixed 64 channels across all eight tokens.
#define MX_UPWARD
#include "ocp.hpp"
namespace fast::fold {
#ifdef __DAV_VEC__
constexpr int Pitch = 4224, Stats = 40 * 256, Sink = Stats + 40 * 256;
constexpr int Cos = Sink + 256, Sin = Cos + 1024, Data = Sin + 1024, Scale = Data + 512, BF = Scale + 256;

template <bool Tail>
__aicore__ inline void apply(__ubuf__ float *terms, __ubuf__ uint32_t *state, __ubuf__ float *sink,
                             __ubuf__ uint32_t *cos, __ubuf__ uint32_t *sin, row y, __ubuf__ uint16_t *sf,
                             int h) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        auto live = pset_b32(PAT_VL8);
        vector_s32 row_ids, packed_rows;
        vci(row_ids, 0, INC_ORDER);
        vbr(packed_rows, 0);
        vector_u32 index, off;
        vshls(index, (vector_u32 &)row_ids, (uint16_t)8, all, MODE_ZEROING);
        vshls(off, (vector_u32 &)row_ids, (uint16_t)6, all, MODE_ZEROING);
        vadd(index, index, off, all, MODE_ZEROING);
        vadds(index, index, (uint32_t)h, all, MODE_ZEROING);
        vector_f32 denom, maximum, old, cap, bias, weight, corr[4], extra;
        vgather2((vector_u32 &)denom, state + 16, index, live);
#pragma unroll
        for (uint16_t j = 0; j < 4; j++) {
            vector_f32 mass;
            vgather2((vector_u32 &)mass, state + (j + 1) * 64 + 16, index, live);
            vgather2((vector_u32 &)corr[j], state + (j + 1) * 64 + 32, index, live);
            vmul(old, denom, corr[j], live, MODE_ZEROING);
            vadd(denom, old, mass, live, MODE_ZEROING);
        }
        vgather2((vector_u32 &)maximum, state + 4 * 64, index, live);
        vlds(bias, sink, h, BRC_B32);
        vmax(cap, maximum, bias, live, MODE_ZEROING);
        vsub(weight, maximum, cap, live, MODE_ZEROING);
        vsub(extra, bias, cap, live, MODE_ZEROING);
        vexp(weight, weight, live, MODE_ZEROING);
        vexp(extra, extra, live, MODE_ZEROING);
        vmul(denom, denom, weight, live, MODE_ZEROING);
        vadd(denom, denom, extra, live, MODE_ZEROING);
        vdiv(weight, weight, denom, live, MODE_ZEROING);
        vector_u32 flip, other, idx;
        MaskReg even;
        vbr(flip, 1U);
        vxor(other, (vector_u32 &)row_ids, flip, all, MODE_ZEROING);
        vshrs(idx, (vector_u32 &)row_ids, (uint16_t)1, all, MODE_ZEROING);
        vcmp_lt(even, (vector_u32 &)row_ids, other, all);
        for (uint16_t t = 0; t < 8; t++) {
            vector_u32 slot;
            vbr(slot, (uint32_t)t);
            vector_f32 out, w;
            vlds(out, terms, t * 320, NORM);
#pragma unroll
            for (uint16_t j = 0; j < 4; j++) {
                vector_f32 part, c;
                vselr((vector_u32 &)c, (vector_u32 &)corr[j], slot);
                vlds(part, terms, t * 320 + 64 * (j + 1), NORM);
                vmul(out, out, c, all, MODE_ZEROING);
                vadd(out, out, part, all, MODE_ZEROING);
            }
            vselr((vector_u32 &)w, (vector_u32 &)weight, slot);
            vmul(out, out, w, all, MODE_ZEROING);
            vector_bf16 rounded;
            vcvt(rounded, out, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(out, rounded, all, PART_EVEN);
            if constexpr (Tail) {
                vector_f32 a, b, c, rad, rot, real, imag;
                vgather2((vector_u32 &)a, cos + t * 32, idx, all);
                vgather2((vector_u32 &)b, sin + t * 32, idx, all);
                vselr((vector_u32 &)c, (vector_u32 &)out, other);
                vmul(rad, out, a, all, MODE_ZEROING);
                vmul(rot, c, b, all, MODE_ZEROING);
                vadd(real, rad, rot, all, MODE_ZEROING);
                vsub(imag, rad, rot, all, MODE_ZEROING);
                vsel(out, real, imag, even);
                vcvt(rounded, out, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(out, rounded, all, PART_EVEN);
            }
            QUANT_AND_MAP(out, y, t, t)
        }
        vsts((vector_u16 &)packed_rows, sf, 0, PK_B32, live);
    }
}
template <bool Tail, int Partial = 0, int Bias = 1, int Payload = 4>
__aicore__ inline void stripe(args_t args, int id) {
    auto src = arg<float>(args, Partial);
    copy_gm_to_ubuf_align_v2((row)0, (bytes)(src + id * 64), 0, 40, 256, 0, 0, false, 0, Pitch * 4, 256);
    copy_gm_to_ubuf_align_v2((row)Stats, (bytes)(src + 4096), 0, 40, 192, 0, 0, false, 0, Pitch * 4, 256);
    to_ub(Sink, (bytes)arg<float>(args, Bias), 32);
    if constexpr (Tail) {
        to_ub(Cos, (bytes)arg<float>(args, Bias + 1), 1024);
        to_ub(Sin, (bytes)arg<float>(args, Bias + 2), 1024);
    }
    order<PIPE_MTE2, PIPE_V>();
    apply<Tail>((__ubuf__ float *)0, (__ubuf__ uint32_t *)Stats, (__ubuf__ float *)Sink,
                (__ubuf__ uint32_t *)Cos, (__ubuf__ uint32_t *)Sin, (row)Data, (__ubuf__ uint16_t *)Scale,
                id / 8);
    order<PIPE_V, PIPE_MTE3>();
    to_gm(arg(args, Payload) + id * 64, Data, 8, 64, 4096);
    to_gm(arg(args, Payload + 1) + id * 32, Scale, 1, 16, 16);
}
#endif
} // namespace fast::fold
#ifdef AO_HEAD_FOLD
// One vector worker owns the eight channel strips of a single head.
// The PV producers retain the same five prefix corrections in GM.
namespace fast::fold {
#ifdef __DAV_VEC__
#ifdef AO_DENOM_AHEAD
constexpr int Broadcast = Stats + 5 * 256;
static_assert(Broadcast + 5 * 256 <= Sink);
__aicore__ inline void head_coefficients(__ubuf__ float *state, __ubuf__ float *bias, __ubuf__ float *factors,
                                         int h) {
#else
__aicore__ inline void head_sum(__ubuf__ float *terms, __ubuf__ float *state, __ubuf__ float *bias,
                                __ubuf__ uint32_t *cos, __ubuf__ uint32_t *sin, row out,
                                __ubuf__ uint16_t *codes, int h) {
#endif
    __VEC_SCOPE__ {
        auto p = pset_b32(PAT_ALL);
        vector_f32 mass, old, coef[4], peak, sink, cap, w, extra;
        vlds(mass, state, h + 16, BRC_B32);
#pragma unroll
        for (uint16_t j = 0; j < 4; ++j) {
            vector_f32 next;
            vlds(next, state, (j + 1) * 64 + 16 + h, BRC_B32);
            vlds(coef[j], state, (j + 1) * 64 + 32 + h, BRC_B32);
            vmul(old, mass, coef[j], p, MODE_ZEROING);
            vadd(mass, old, next, p, MODE_ZEROING);
        }
        vlds(peak, state, 4 * 64 + h, BRC_B32);
        vlds(sink, bias, h, BRC_B32);
        vmax(cap, peak, sink, p, MODE_ZEROING);
        vsub(w, peak, cap, p, MODE_ZEROING);
        vsub(extra, sink, cap, p, MODE_ZEROING);
        vexp(w, w, p, MODE_ZEROING);
        vexp(extra, extra, p, MODE_ZEROING);
        vmul(mass, mass, w, p, MODE_ZEROING);
        vadd(mass, mass, extra, p, MODE_ZEROING);
        vdiv(w, w, mass, p, MODE_ZEROING);
#ifdef AO_DENOM_AHEAD
#pragma unroll
        for (uint16_t j = 0; j < 4; ++j)
            vsts(coef[j], factors, j * 64, NORM_B32, p);
        vsts(w, factors, 4 * 64, NORM_B32, p);
    }
}

// The five online masses and corrections are public before the
// final PV FIX. Advance the denominator without reading any numerator.
__aicore__ inline void before_head(args_t args, int token, int h) {
    auto src = arg<float>(args, 13) + token * 5 * Pitch;
    copy_gm_to_ubuf_align_v2((row)Stats, (bytes)(src + 4096), 0, 5, 192, 0, 0, false, 0, Pitch * 4, 256);
    order<PIPE_MTE2, PIPE_V>();
    head_coefficients((__ubuf__ float *)Stats, (__ubuf__ float *)Sink, (__ubuf__ float *)Broadcast, h);
#ifdef STACK_INDEXED_ENTRY
    // Let the numerator arrive while V finishes the five broadcasts.
    static_assert(5 * 2048 <= Stats && Stats + 5 * 256 <= Broadcast);
    signal<PIPE_V, PIPE_MTE2>(4);
#else
    order<PIPE_V, PIPE_MTE2>(4);
#endif
}

__aicore__ inline void head_sum(__ubuf__ float *terms, __ubuf__ float *factors, __ubuf__ uint32_t *cos,
                                __ubuf__ uint32_t *sin, row out, __ubuf__ uint16_t *codes) {
    __VEC_SCOPE__ {
        auto p = pset_b32(PAT_ALL);
        vector_f32 coef[4], w;
#pragma unroll
        for (uint16_t j = 0; j < 4; ++j)
            vlds(coef[j], factors, j * 64, NORM);
        vlds(w, factors, 4 * 64, NORM);
#endif
        vector_s32 row_ids, packed_rows;
        vci(row_ids, 0, INC_ORDER);
        vbr(packed_rows, 0);
        for (uint16_t u = 0; u < 8; ++u) {
            vector_f32 value;
            vlds(value, terms, u * 64, NORM);
#pragma unroll
            for (uint16_t j = 0; j < 4; ++j) {
                vector_f32 next;
                vlds(next, terms, (j + 1) * 512 + u * 64, NORM);
                vmul(value, value, coef[j], p, MODE_ZEROING);
                vadd(value, value, next, p, MODE_ZEROING);
            }
            vmul(value, value, w, p, MODE_ZEROING);
            vector_bf16 rounded;
            vcvt(rounded, value, p, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(value, rounded, p, PART_EVEN);
            if (u == 7) {
                vector_u32 flip, other, idx;
                MaskReg even;
                vbr(flip, 1U);
                vxor(other, (vector_u32 &)row_ids, flip, p, MODE_ZEROING);
                vshrs(idx, (vector_u32 &)row_ids, (uint16_t)1, p, MODE_ZEROING);
                vcmp_lt(even, (vector_u32 &)row_ids, other, p);
                vector_f32 a, b, c, rad, rot, real, imag;
                vgather2((vector_u32 &)a, cos, idx, p);
                vgather2((vector_u32 &)b, sin, idx, p);
                vselr((vector_u32 &)c, (vector_u32 &)value, other);
                vmul(rad, value, a, p, MODE_ZEROING);
                vmul(rot, c, b, p, MODE_ZEROING);
                vadd(real, rad, rot, p, MODE_ZEROING);
                vsub(imag, rad, rot, p, MODE_ZEROING);
                vsel(value, real, imag, even);
                vcvt(rounded, value, p, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(value, rounded, p, PART_EVEN);
            }
            QUANT_AND_MAP(value, out, u, u)
        }
        vsts((vector_u16 &)packed_rows, codes, 0, PK_B32, pset_b32(PAT_VL8));
    }
}

__aicore__ inline void head(args_t args, int token, int h) {
    auto src = arg<float>(args, 13) + token * 5 * Pitch;
    copy_gm_to_ubuf_align_v2((row)0, (bytes)(src + h * 512), 0, 5, 2048, 0, 0, false, 0, Pitch * 4, 2048);
#ifdef AO_DENOM_AHEAD
#ifdef STACK_INDEXED_ENTRY
    take<PIPE_V, PIPE_MTE2>(4);
#endif
    order<PIPE_MTE2, PIPE_V>();
    head_sum((__ubuf__ float *)0, (__ubuf__ float *)Broadcast, (__ubuf__ uint32_t *)Cos,
             (__ubuf__ uint32_t *)Sin, (row)Data, (__ubuf__ uint16_t *)Scale);
#else
    copy_gm_to_ubuf_align_v2((row)Stats, (bytes)(src + 4096), 0, 5, 192, 0, 0, false, 0, Pitch * 4, 256);
    to_ub(Sink, (bytes)arg<float>(args, 5), 32);
    to_ub(Cos, (bytes)(arg<float>(args, 6) + token * 32), 128);
    to_ub(Sin, (bytes)(arg<float>(args, 7) + token * 32), 128);
    order<PIPE_MTE2, PIPE_V>();
    head_sum((__ubuf__ float *)0, (__ubuf__ float *)Stats, (__ubuf__ float *)Sink, (__ubuf__ uint32_t *)Cos,
             (__ubuf__ uint32_t *)Sin, (row)Data, (__ubuf__ uint16_t *)Scale, h);
#endif
    order<PIPE_V, PIPE_MTE3>();
    const int id = token * 8 + h;
    to_gm(arg(args, 14) + id * 512, Data, 1, 512, 512);
    to_gm(arg(args, 15) + id * 16, Scale, 1, 16, 16);
}
#endif
} // namespace fast::fold
#endif
#include "output_chain.hpp"
// 4 cubes cooperate per token. Each takes a 128-key compressed block.
// The owner of the final block also takes the 128-key sliding window.
// Exchange only *unscaled maxima*, with one rendezvous of the entire
// 64-lane vector cohort. Every probability still uses the running maximum
// of the same 128-key prefixes as the sequential online softmax.

// Preserve the original five 128-key online reductions. The first two
// compressed QKs are independent of the window. Run them while both
// vector lanes gather and convert the local FP8 window.

#include "core.hpp"

// Eight queries, eight local heads. Four cubes per query. Every cube gets
// exactly 32 FP8 keys and 128 FP4 keys. The two vector lanes own disjoint
// halves of each key range for loading, then disjoint heads for softmax.
namespace fast::attn {
constexpr int D = 512, H = 8, K = 160, W = 32, C = 128;
constexpr int stride = H * D + 128;
constexpr int Keys = 0, Q = K * D * 2, Weights = Q + 16 * D * 2;
constexpr int Raw = 0, WBytes = 544, CBytes = 320, Packed = WBytes * 16;
constexpr int Index = 30 * 1024, Temp = 32 * 1024, Score = 128 * 1024;
constexpr int Exps = Score + K * 4 * 4, Stats = Exps + K * 4 * 2, Result = 144 * 1024;
static_assert(Stats + 128 < Result && Packed + 64 * CBytes <= Index);
#ifdef __DAV_CUBE__
__aicore__ inline void cube(args_t args, int token) {
    SetLoop3Para();
    set_mte2_nz_para((16ULL << 32) | (1ULL << 16) | 1);
    auto q = arg<uint16_t>(args, 0) + token * H * D;
    copy_gm_to_cbuf_multi_nd2nz((__cbuf__ uint16_t *)Q, q, 0, D * 2, 0, H, D, 0, false);
    order<PIPE_MTE2, PIPE_MTE1>();
    auto a = (__ca__ bfloat16_t *)0;
    auto b = (__cb__ bfloat16_t *)0;
    auto dot = (__cc__ float *)0;
    load_cbuf_to_ca((__ca__ uint16_t *)0, (__cbuf__ uint16_t *)Q, 0, 0, 1, D / 16, 1, 1, false);
    recv2<PIPE_MTE1>(0);
    // Reuse each dequantized key for QK and PV in opposite orientations.
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        if (t)
            take<PIPE_M, PIPE_MTE1>(0);
        load_cbuf_to_cb((__cb__ uint16_t *)0, (__cbuf__ uint16_t *)Keys, 0, t * 8, 10, 8, 10, 10, false);
        order<PIPE_MTE1, PIPE_M>();
        mad(dot, a + t * 16 * 128, b, 16, 128, K, 0, false, false, t == 0);
        if (t < 3)
            signal<PIPE_M, PIPE_MTE1>(0);
    }
    order<PIPE_M, PIPE_FIX>();
    give_result<K, 8>(Score, 0);
    send2<PIPE_FIX>(1);
    recv2<PIPE_MTE1>(2);
    load_cbuf_to_ca((__ca__ uint16_t *)0, (__cbuf__ uint16_t *)Weights, 0, 0, 1, K / 16, 1, 1, false);
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        if (t)
            take<PIPE_M, PIPE_MTE1>(0);
        load_cbuf_to_cb((__cb__ uint16_t *)0, (__cbuf__ uint16_t *)Keys, 0, t * 8, 10, 8, 10, 8, true);
        order<PIPE_MTE1, PIPE_M>();
        mad(dot + t * 16 * 128, a, b, 16, K, 128, 0, false, false, true);
        if (t < 3)
            signal<PIPE_M, PIPE_MTE1>(0);
    }
    order<PIPE_M, PIPE_FIX>();
    give_result<D, 8>(Result, 0);
    send2<PIPE_FIX>(3);
    recv2<PIPE_S>(4);
}
#endif
#ifdef __DAV_VEC__
#ifdef BOUND_LAYER_VIEWS
template <int Count = 64>
__aicore__ inline void decode_window(row in, __ubuf__ uint16_t *out, __ubuf__ int32_t *ids) {
    static_assert(Count > 0 && Count <= 64);
    constexpr int Pitch = 65, Line = WBytes;
    __VEC_SCOPE__ {
        auto a8 = pset_b8(PAT_ALL);
        auto a16 = pset_b16(PAT_ALL);
        auto a32 = pset_b32(PAT_ALL);
        vector_u16 group;
        vci((vector_s16 &)group, (int16_t)0, INC_ORDER);
        vshrs(group, group, (uint16_t)5, a16, MODE_ZEROING);
        vector_u32 zero;
        vbr(zero, 0u);
        // Convert all 256 FP8 encodings once, with the same rounding
        // and arithmetic controls as the per-line conversion.
        vector_s32 id, i1, i2, i3;
        vci(id, 0, INC_ORDER);
        vadds(i1, id, 64, a32, MODE_ZEROING);
        vadds(i2, id, 128, a32, MODE_ZEROING);
        vadds(i3, id, 192, a32, MODE_ZEROING);
        vector_f32 x0, x1, x2, x3;
        vcvt(x0, (vector_f8e4m3 &)id, a8, PART_P0);
        vcvt(x1, (vector_f8e4m3 &)i1, a8, PART_P0);
        vcvt(x2, (vector_f8e4m3 &)i2, a8, PART_P0);
        vcvt(x3, (vector_f8e4m3 &)i3, a8, PART_P0);
        vector_bf16 v0, v1, v2, v3, a, b, unused0, unused1;
        vcvt(v0, x0, a32, ROUND_R, RS_DISABLE, PART_EVEN);
        vcvt(v1, x1, a32, ROUND_R, RS_DISABLE, PART_EVEN);
        vcvt(v2, x2, a32, ROUND_R, RS_DISABLE, PART_EVEN);
        vcvt(v3, x3, a32, ROUND_R, RS_DISABLE, PART_EVEN);
        vdintlv(a, unused0, v0, v1);
        vdintlv(b, unused1, v2, v3);
        // One register indexes the low BF16 bytes, the other the high
        // bytes. Interleave the results before applying the MX scales.
        vector_u8 table_lo, table_hi;
        vdintlv(table_lo, table_hi, (vector_u8 &)a, (vector_u8 &)b);
        for (uint16_t key = 0; key < Count; ++key) {
            vector_s32 key_id;
            MaskReg valid;
            vlds(key_id, ids, key, BRC_B32);
            vcmps_ge(valid, key_id, 0, a32);
#pragma unroll
            for (uint16_t k = 0; k < 2; ++k) {
                vector_u8 raw, low, high, pair[2];
                vlds(raw, in, key * Line + k * 256, NORM);
                vselr(low, table_lo, raw);
                vselr(high, table_hi, raw);
                vintlv(pair[0], pair[1], low, high);
#pragma unroll
                for (uint16_t half = 0; half < 2; ++half) {
                    int i = 2 * k + half;
                    vector_bf16 fields = (vector_bf16 &)pair[half];
                    vector_bf16 factor, value;
                    auto scale = (__ubuf__ uint16_t *)in + key * (Line / 2) + 256 + i * 4;
                    vgather2((vector_u16 &)factor, scale, group, a16);
                    vmul(value, fields, factor, a16, MODE_ZEROING);
                    vsel((vector_u32 &)value, (vector_u32 &)value, zero, valid);
                    auto ptr = out + i * Pitch * 128 + key * 16;
                    vsstb((vector_u16 &)value, ptr, uint32_t(Pitch << 16), a16, POST_UPDATE);
                }
            }
        }
    }
}
#endif

template <bool compressed, int Num = (compressed ? 64 : 16)>
__aicore__ inline void decode(row in, __ubuf__ uint16_t *out, __ubuf__ int32_t *ids) {
#ifdef BOUND_LAYER_VIEWS
    if constexpr (!compressed && Num == 64) {
        decode_window(in, out, ids);
        return;
    }
#endif
    constexpr int Pitch = Num + 1;
    constexpr int Line = compressed ? CBytes : WBytes;
    __VEC_SCOPE__ {
        auto a8 = pset_b8(PAT_ALL);
        auto a16 = pset_b16(PAT_ALL);
        auto a32 = pset_b32(PAT_ALL);
        vector_u16 group;
        vci((vector_s16 &)group, (int16_t)0, INC_ORDER);
        vshrs(group, group, (uint16_t)5, a16, MODE_ZEROING);
        vector_u32 zero;
        vbr(zero, 0u);
        for (uint16_t key = 0; key < Num; ++key) {
            vector_s32 key_id;
            MaskReg valid;
            vlds(key_id, ids, key, BRC_B32);
            vcmps_ge(valid, key_id, 0, a32);
#pragma unroll
            for (uint16_t i = 0; i < 4; ++i) {
                vector_bf16 fields, factor, value;
                if constexpr (compressed) {
                    vector_f4e2m1x2 codes;
                    vlds((vector_u8 &)codes, in, key * Line + i * 64, UNPK4_B8);
                    vcvt(fields, codes, a8, PART_P0);
                    vlds((vector_u16 &)factor, (__ubuf__ uint16_t *)in, key * (Line / 2) + 128 + 8 * i,
                         E2B_B16);
                } else {
                    vector_f8e4m3 x, y;
                    vector_f32 lo, hi;
                    vector_bf16 l, r, tmp;
                    vlds((vector_u8 &)x, in, key * Line + i * 128, UNPK4_B8);
                    vlds((vector_u8 &)y, in, key * Line + i * 128 + 64, UNPK4_B8);
                    vcvt(lo, x, a8, PART_P0);
                    vcvt(hi, y, a8, PART_P0);
                    vcvt(l, lo, a32, ROUND_R, RS_DISABLE, PART_EVEN);
                    vcvt(r, hi, a32, ROUND_R, RS_DISABLE, PART_EVEN);
                    vdintlv(fields, tmp, l, r);
                    auto scale = (__ubuf__ uint16_t *)in + key * (Line / 2) + 256 + i * 4;
                    vgather2((vector_u16 &)factor, scale, group, a16);
                }
                vmul(value, fields, factor, a16, MODE_ZEROING);
                vsel((vector_u32 &)value, (vector_u32 &)value, zero, valid);
                auto ptr = out + i * Pitch * 128 + key * 16;
                vsstb((vector_u16 &)value, ptr, uint32_t(Pitch << 16), a16, POST_UPDATE);
            }
        }
    }
}
__aicore__ inline void softmax(__ubuf__ float *score, __ubuf__ int32_t *index, __ubuf__ uint16_t *prob,
                               __ubuf__ float *stat) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        auto tail = pset_b32(PAT_VL32);
        auto one = pset_b32(PAT_VL1);
        vector_f32 invalid, zero;
        vbr(invalid, -1e30f);
        vbr(zero, 0.f);
        MaskReg use[3];
#pragma unroll
        for (uint16_t j = 0; j < 3; ++j) {
            vector_s32 ids;
            vlds(ids, index, j * 64, NORM);
            vcmps_ge(use[j], ids, 0, j == 2 ? tail : all);
        }
        for (uint16_t h = 0; h < 4; h++) {
            vector_f32 s[3], m, peak, sum;
            vbr(m, -1e30f);
#pragma unroll
            for (uint16_t j = 0; j < 3; ++j) {
                vector_f32 z;
                vlds(z, score, h * K + j * 64, NORM);
                vmuls(z, z, 0.04419417382415922f, all, MODE_ZEROING);
                vsel(s[j], z, invalid, use[j]);
                vmax(m, m, s[j], all, MODE_ZEROING);
            }
            vcmax(m, m, all, MODE_ZEROING);
            vdup(peak, m, all, POS_LOWEST, MODE_ZEROING);
            vbr(sum, 0.f);
#pragma unroll
            for (uint16_t j = 0; j < 3; ++j) {
                vector_f32 z;
                vector_bf16 p;
                vsub(z, s[j], peak, all, MODE_ZEROING);
                vexp(z, z, all, MODE_ZEROING);
                vsel(z, z, zero, use[j]);
                vadd(sum, sum, z, all, MODE_ZEROING);
                vcvt(p, z, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vsts((vector_u16 &)p, prob, h * K + j * 64, PK_B32, j == 2 ? tail : all);
            }
            vcadd(sum, sum, all, MODE_ZEROING);
            vsts(m, stat, h, ONEPT_B32, one);
            vsts(sum, stat, h + 8, ONEPT_B32, one);
        }
    }
}
template <int Count, int Line> __aicore__ inline void collect(bytes pool, index_list ids, int dst) {
    invalidate_list(ids, Count);
    for (int i = 0; i < Count; ++i) {
        int index = ids[i];
        if (index >= 0)
            to_ub(dst + i * Line, pool + (int64_t)index * Line, Line);
    }
}
__aicore__ inline void vector(args_t args, int id) {
    int lane = get_sub_block_id(args), token = id / 4, part = id % 4;
    auto w_ids = arg<int32_t>(args, 3) + token * 128 + part * W;
    auto c_ids = arg<int32_t>(args, 4) + token * 512 + part * C;
    auto dst = arg<float>(args, 5) + id * stride;
    to_ub(Index, (bytes)w_ids, W * 4);
    to_ub(Index + W * 4, (bytes)c_ids, C * 4);
    collect<16, WBytes>(arg(args, 1), w_ids + lane * 16, Raw);
    signal<PIPE_MTE2, PIPE_V>(0);
    collect<64, CBytes>(arg(args, 2), c_ids + lane * 64, Packed);
    signal<PIPE_MTE2, PIPE_V>(1);
    take<PIPE_MTE2, PIPE_V>(0);
    decode<false>((row)Raw, (__ubuf__ uint16_t *)Temp, (__ubuf__ int32_t *)Index + lane * 16);
    order<PIPE_V, PIPE_MTE3>();
    copy_ubuf_to_cbuf((block)(uint64_t)(Keys + lane * 16 * 32), (row)Temp, 0, 32, 16, 1, K - 16);
    take<PIPE_MTE2, PIPE_V>(1);
    constexpr int Second = Temp + 17 * 1024;
    decode<true>((row)Packed, (__ubuf__ uint16_t *)Second, (__ubuf__ int32_t *)Index + W + lane * 64);
    order<PIPE_V, PIPE_MTE3>();
    copy_ubuf_to_cbuf((block)(uint64_t)(Keys + (32 + lane * 64) * 32), (row)Second, 0, 32, 64, 1, K - 64);
    set_intra_block(PIPE_MTE3, 0);
    wait_intra_block(PIPE_V, 1);
    softmax((__ubuf__ float *)Score, (__ubuf__ int32_t *)Index, (__ubuf__ uint16_t *)Exps,
            (__ubuf__ float *)Stats);
    order<PIPE_V, PIPE_MTE3>();
#pragma unroll
    for (int r = 0; r < 4; ++r)
        copy_ubuf_to_cbuf((block)(uint64_t)(Weights + (lane * 4 + r) * 32), (row)(Exps + 2 * r * K), 0, 10, 1,
                          0, 15);
    set_intra_block(PIPE_MTE3, 2);
    to_gm((bytes)(dst + H * D + lane * 4), Stats, 1, 16, 16);
    to_gm((bytes)(dst + H * D + 64 + lane * 4), Stats + 32, 1, 16, 16);
    wait_intra_block(PIPE_MTE3, 3);
    to_gm((bytes)(dst + lane * 4 * D), Result, 1, 4 * D * 4, 4 * D * 4);
    set_intra_block(PIPE_MTE3, 4);
}
#endif
} // namespace fast::attn
namespace fast::online {
constexpr int N = 128, D = 512, H = 8;
#if defined(AO_EAGER_A) || defined(STACK_CACHED_KEYS)
// Keep the compressed packet at the top of L1. Two non-window
// workers per token issue WO_A while QK and PV use the high bank.
constexpr int Bank = 2 * N * D, Q = 336 * 1024, W = Q + 16 * D * 2;
constexpr int BankStride = 384 * 1024;
static_assert(W + 5 * 4096 <= BankStride && BankStride + Bank <= 512 * 1024);
#elif defined(AO_OVERLAP_B)
// The fused prefix algorithm uses only banks 0 and 1. Reserve the
// remaining 172 KiB at the top of L1 for the WO_B panel and its scales.
constexpr int Bank = 2 * N * D, Q = 2 * Bank, W = Q + 16 * D * 2;
static_assert(W + 5 * 4096 <= 340 * 1024);
#else
constexpr int Bank = 2 * N * D, Q = 3 * Bank, W = Q + 16 * D * 2;
#endif
#if !defined(AO_EAGER_A) && !defined(STACK_CACHED_KEYS)
constexpr int BankStride = Bank;
#endif
#ifdef STACK_INDEXED_ENTRY
// The sliding-window group has no WO_A tile. Its independent bank
// lives from the Q_B phase through the last probability product.
constexpr int WindowBank = 192 * 1024;
static_assert(WindowBank + Bank <= Q);
#else
constexpr int WindowBank = 0;
#endif
constexpr int Raw = 0, Ids = 34816, Sink = Ids + 2688, Temp = 40 * 1024;
constexpr int Score = 112 * 1024, P = Score + 5 * 2048, Stats = P + 5 * 1280;
constexpr int Value = 136 * 1024, Acc = Value + 5 * 8192, Out = Acc + 8192;
constexpr int L0PV = 5 * 16 * N * 4;
static_assert(Temp + 65 * 1024 <= Score && Stats + 5 * 1024 < Value && Out + 4096 <= 240 * 1024);
static_assert(W + 5 * 4096 <= 512 * 1024 && L0PV + 5 * 32768 <= 256 * 1024);
#ifdef __DAV_CUBE__
template <int T> __aicore__ inline void read_packet(bytes packets) {
    if constexpr (T >= 3)
        take<PIPE_MTE1, PIPE_MTE2>(T - 3);
    to_l1((T % 3) * BankStride, packets + (T - 1) * Bank, Bank);
    signal<PIPE_MTE2, PIPE_MTE1>(T);
}
template <int T, bool First = false> __aicore__ inline void qk() {
    constexpr int k = T ? (T % 3) * BankStride : WindowBank;
    auto a = (__ca__ bfloat16_t *)0;
    auto c = (__cc__ float *)(uint64_t)(T * 8192);
#ifdef STACK_CACHED_KEYS
    // The Q_B epilogue has drained MTE2 and the sibling stores. The
    // following Q load is already ordered against MTE1 in cube_job.
    static_assert(T < 2);
#else
    if constexpr (T)
        take<PIPE_MTE2, PIPE_MTE1>(T);
    else
        recv2<PIPE_MTE1>(0);
#endif
#ifdef AO_QK_PAIR
    // A single 32 KiB transfer fills one L0B bank. Retain both
    // consecutive K=64 MADs and their original FP32 accumulator.
    for (int pair = 0; pair < 4; ++pair) {
        int p = pair & 1;
        auto b = (__cb__ bfloat16_t *)(uint64_t)(p * 32768);
        if (!First || pair >= 2)
            take<PIPE_M, PIPE_MTE1>(p);
#ifdef STACK_INDEXED_ENTRY
        // The first two panels of the first key bank are already in L0B.
        if (!First || pair >= 2)
#endif
            load_cbuf_to_cb((__cb__ uint16_t *)b, (__cbuf__ uint16_t *)(uint64_t)k, 0, pair * 8, 8, 8, 8, 8,
                            false);
        order<PIPE_MTE1, PIPE_M>(p);
        mad(c, a + pair * 16 * 128, b, 16, 64, N, 0, false, false, !pair);
        mad(c, a + (pair * 2 + 1) * 16 * 64, b + 64 * N, 16, 64, N, 0, false, false, false);
        signal<PIPE_M, PIPE_MTE1>(p);
    }
#else
    for (int i = 0; i < 8; ++i) {
        int p = i & 1;
#ifdef AO_PV128
        // A p=0 PV load may overlap the last p=1 QK multiply.
        auto b = (__cb__ bfloat16_t *)(uint64_t)(p * 32768);
#else
        auto b = (__cb__ bfloat16_t *)(uint64_t)(p * 16384);
#endif
        if (!First || i > 1)
            take<PIPE_M, PIPE_MTE1>(p);
        load_cbuf_to_cb((__cb__ uint16_t *)b, (__cbuf__ uint16_t *)(uint64_t)k, 0, i * 4, 8, 4, 8, 8, false);
        order<PIPE_MTE1, PIPE_M>(p);
        mad(c, a + i * 16 * 64, b, 16, 64, N, 0, false, false, i == 0);
        signal<PIPE_M, PIPE_MTE1>(p);
    }
#endif
    order<PIPE_M, PIPE_FIX>();
    give_result<N, 8>(Score + T * 2048, T * 8192);
    send2<PIPE_FIX>(1 + T);
}
template <int T> __aicore__ inline void pv() {
    constexpr int k = T ? (T % 3) * BankStride : WindowBank;
    constexpr int dst = L0PV + T * 32768;
    constexpr int operand = 16384 + T * 4096;
    auto a = (__ca__ bfloat16_t *)operand;
    auto c = (__cc__ float *)dst;
#ifdef AO_PV128
    // Each half of L0B can hold 128 keys x 128 independent columns.
    // Keep K=N=128 and the arithmetic of every output unchanged.
    constexpr int Columns = 128;
#else
    constexpr int Columns = 64;
#endif
#ifdef AO_PV_LEAD
    // Reading the resident values is independent of the ordered
    // softmax. The final QK, or the preceding PV, releases both banks.
    static_assert(Columns == 128 && T <= 1);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        take<PIPE_M, PIPE_MTE1>(i);
        load_cbuf_to_cb((__cb__ uint16_t *)(uint64_t)(i * N * Columns * 2), (__cbuf__ uint16_t *)(uint64_t)k,
                        0, i * (Columns / 16), 8, Columns / 16, 8, Columns / 16, true);
    }
#endif
    recv2<PIPE_MTE1>(6 + T);
    load_cbuf_to_ca((__ca__ uint16_t *)a, (__cbuf__ uint16_t *)(W + T * 4096), 0, 0, 1, 8, 1, 1, false);
#ifdef AO_PV_LEAD
#pragma unroll
#endif
    for (int i = 0; i < D / Columns; ++i) {
        int p = i & 1;
        auto b = (__cb__ bfloat16_t *)(uint64_t)(p * N * Columns * 2);
#ifdef AO_PV_LEAD
        if (i >= 2) {
#endif
            take<PIPE_M, PIPE_MTE1>(p);
            load_cbuf_to_cb((__cb__ uint16_t *)b, (__cbuf__ uint16_t *)(uint64_t)k, 0, i * (Columns / 16), 8,
                            Columns / 16, 8, Columns / 16, true);
#ifdef AO_PV_LEAD
        }
#endif
        order<PIPE_MTE1, PIPE_M>(p);
        mad(c + i * 16 * Columns, a, b, 16, N, Columns, 0, false, false, true);
        if (T != 4 || i + 2 < D / Columns)
            signal<PIPE_M, PIPE_MTE1>(p);
    }
    if constexpr (T < 2)
        signal<PIPE_MTE1, PIPE_MTE2>(T);
    order<PIPE_M, PIPE_FIX>();
    give_result<D, 8>(Value + T * 8192, dst);
    send2<PIPE_FIX>(11 + T);
}
#ifndef STACK_CACHED_KEYS
__aicore__ inline void cube(args_t args, int token) {
    SetLoop3Para();
    set_mte2_nz_para((16ULL << 32) | (1ULL << 16) | 1);
    auto query = arg<uint16_t>(args, 0) + token * H * D;
    copy_gm_to_cbuf_multi_nd2nz((__cbuf__ uint16_t *)Q, query, 0, D * 2, 0, H, D, 0, false);
    order<PIPE_MTE2, PIPE_MTE1>(0);
    load_cbuf_to_ca((__ca__ uint16_t *)0, (__cbuf__ uint16_t *)Q, 0, 0, 1, 32, 1, 1, false);
    auto banks = (bytes)(arg<uint16_t>(args, 2) + token * 4 * 65536);
    read_packet<1>(banks);
    read_packet<2>(banks);
    qk<1, true>();
    qk<2>();
    qk<0>();
    pv<0>();
    read_packet<3>(banks);
    pv<1>();
    read_packet<4>(banks);
    pv<2>();
    qk<3>();
    qk<4>();
    pv<3>();
    pv<4>();
    recv2<PIPE_S>(0);
}
#endif
#endif
#ifdef __DAV_VEC__
template <int T>
__aicore__ inline void recurrence(__ubuf__ float *score, __ubuf__ int32_t *ids, __ubuf__ uint16_t *pr,
                                  __ubuf__ float *stats) {
    // Use one scalar maximum, running denominator and rescaling factor
    // per head. The BF16 probabilities use the running prefix maximum.
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        auto one = pset_b32(PAT_VL1);
        auto full = pset_b16(PAT_ALL);
        vector_f32 invalid, zero;
        vbr(invalid, -1e30f);
        vbr(zero, 0.f);
        vector_s32 lo, hi;
        vlds(lo, ids, 0, NORM);
        vlds(hi, ids, 64, NORM);
        MaskReg enabled0, enabled1;
        vcmps_ge(enabled0, lo, 0, all);
        vcmps_ge(enabled1, hi, 0, all);
        for (uint16_t h = 0; h < 4; ++h) {
            vector_f32 a, b, m, old, den, corr, previous, peak, x, y, sa, sb;
            vlds(a, score, h * 128, NORM);
            vlds(b, score, h * 128 + 64, NORM);
            vmuls(a, a, 0.0441941731f, all, MODE_ZEROING);
            vmuls(b, b, 0.0441941731f, all, MODE_ZEROING);
            vsel(a, a, invalid, enabled0);
            vsel(b, b, invalid, enabled1);
            vmax(m, a, b, all, MODE_ZEROING);
            vcmax(m, m, all, MODE_ZEROING);
            vdup(peak, m, all, POS_LOWEST, MODE_ZEROING);
            if constexpr (T > 0) {
                vlds(old, stats - 256, h, BRC_B32);
                vlds(previous, stats - 256, 64 + h, BRC_B32);
                vmax(peak, peak, old, all, MODE_ZEROING);
                vsub(corr, old, peak, all, MODE_ZEROING);
                vexp(corr, corr, all, MODE_ZEROING);
                vsts(corr, stats, 128 + h, ONEPT_B32, one);
            }
            vsts(peak, stats, h, ONEPT_B32, one);
            vsub(x, a, peak, all, MODE_ZEROING);
            vsub(y, b, peak, all, MODE_ZEROING);
            vexp(x, x, all, MODE_ZEROING);
            vexp(y, y, all, MODE_ZEROING);
            vsel(x, x, zero, enabled0);
            vsel(y, y, zero, enabled1);
            vcadd(sa, x, all, MODE_ZEROING);
            vcadd(sb, y, all, MODE_ZEROING);
            vadd(den, sa, sb, one, MODE_ZEROING);
            if constexpr (T > 0) {
                vmul(previous, previous, corr, one, MODE_ZEROING);
                vadd(den, previous, den, one, MODE_ZEROING);
            }
            vsts(den, stats, h + 64, ONEPT_B32, one);
            vector_bf16 u, v, both, unused;
            vcvt(u, x, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(v, y, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vdintlv(both, unused, u, v);
            auto addr = pr + 16 * h;
            vsstb((vector_u16 &)both, addr, uint32_t(5 << 16), full, POST_UPDATE);
        }
    }
}
template <int T>
__aicore__ inline void apply(__ubuf__ float *value, __ubuf__ float *hist, __ubuf__ float *stats,
                             __ubuf__ float *sink, __ubuf__ bfloat16_t *result) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        for (uint16_t h = 0; h < 4; ++h) {
            vector_f32 corr, factor;
            if constexpr (T > 0)
                vlds(corr, stats, 128 + h, BRC_B32);
            if constexpr (T == 4) {
                vector_f32 m, den, bias, peak, keep;
                vlds(m, stats, h, BRC_B32);
                vlds(den, stats, h + 64, BRC_B32);
                vlds(bias, sink, h, BRC_B32);
                vmax(peak, m, bias, all, MODE_ZEROING);
                vsub(keep, m, peak, all, MODE_ZEROING);
                vsub(bias, bias, peak, all, MODE_ZEROING);
                vexp(keep, keep, all, MODE_ZEROING);
                vexp(bias, bias, all, MODE_ZEROING);
                vmul(den, den, keep, all, MODE_ZEROING);
                vadd(den, den, bias, all, MODE_ZEROING);
                vdiv(factor, keep, den, all, MODE_ZEROING);
            }
            for (uint16_t j = 0; j < 8; ++j) {
                int off = h * 512 + 64 * j;
                vector_f32 v, prior;
                vlds(v, value, off, NORM);
                if constexpr (T > 0) {
                    vlds(prior, hist, off, NORM);
                    vmul(prior, prior, corr, all, MODE_ZEROING);
                    vadd(v, prior, v, all, MODE_ZEROING);
                }
                if constexpr (T == 4) {
                    vector_bf16 y;
                    vmul(v, v, factor, all, MODE_ZEROING);
                    vcvt(y, v, all, ROUND_R, RS_DISABLE, PART_EVEN);
                    vsts(y, result, off, PK_B32, all);
                } else
                    vsts(v, hist, off, NORM_B32, all);
            }
        }
    }
}
template <int T> __aicore__ inline void prepare(int lane) {
    wait_intra_block(PIPE_V, 1 + T);
    recurrence<T>((__ubuf__ float *)(Score + T * 2048), (__ubuf__ int32_t *)(Ids + T * 512),
                  (__ubuf__ uint16_t *)(P + T * 1280), (__ubuf__ float *)(Stats + T * 1024));
    order<PIPE_V, PIPE_MTE3>();
    copy_ubuf_to_cbuf((block)(uint64_t)(W + T * 4096 + lane * 128), (row)(P + T * 1280), 0, 8, 4, 1, 12);
    set_intra_block(PIPE_MTE3, 6 + T);
}
template <int T> __aicore__ inline void finish() {
    wait_intra_block(PIPE_V, 11 + T);
    apply<T>((__ubuf__ float *)(Value + T * 8192), (__ubuf__ float *)Acc,
             (__ubuf__ float *)(Stats + T * 1024), (__ubuf__ float *)Sink, (__ubuf__ bfloat16_t *)Out);
}
__aicore__ inline void vector(args_t args, int token, int lane) {
    auto wi = arg<int32_t>(args, 3) + token * 128;
    auto ci = arg<int32_t>(args, 4) + token * 512;
    to_ub(Ids, (bytes)wi, 512);
    to_ub(Ids + 512, (bytes)ci, 2048);
    to_ub(Sink, (bytes)(arg<float>(args, 5) + lane * 4), 16);
    attn::collect<64, 544>(arg(args, 1), wi + lane * 64, Raw);
    order<PIPE_MTE2, PIPE_V>();
    attn::decode<false, 64>((row)0, (__ubuf__ uint16_t *)Temp, (__ubuf__ int32_t *)Ids + 64 * lane);
    order<PIPE_V, PIPE_MTE3>();
    copy_ubuf_to_cbuf((block)(uint64_t)(lane * 2048), (row)Temp, 0, 32, 64, 1, 64);
    set_intra_block(PIPE_MTE3, 0);
    prepare<0>(lane);
    prepare<1>(lane);
    prepare<2>(lane);
    finish<0>();
    finish<1>();
    finish<2>();
    prepare<3>(lane);
    prepare<4>(lane);
    finish<3>();
    finish<4>();
    order<PIPE_V, PIPE_MTE3>();
    to_gm((bytes)(arg<bfloat16_t>(args, 6) + (token * 8 + lane * 4) * 512), Out, 1, 4096, 4096);
    set_intra_block(PIPE_MTE3, 0);
}
#endif
} // namespace fast::online
#ifdef WINDOW_PAGES
// A 64-row slice of a consecutive causal window occupies at most two
// 128-token pages. Adjacent physical pages can use one DMA even if a
// page boundary falls inside the slice. Count zero selects a gather.
namespace q8window {
struct Slice {
    int count;
    int second;
};
__aicore__ inline constexpr Slice split(int first, int last) {
    if (first < 0 || last < 0 || first >= 384 || last >= 384)
        return {0, 0};
    if (last == first + 63)
        return {64, 0};
    int n = 128 - (first & 127);
    if (n >= 64 || (last & 127) != 63 - n)
        return {0, 0};
    return {n, last - (63 - n)};
}
} // namespace q8window
#endif
namespace fast::prefix {
using namespace fast::online;
constexpr int Pitch = 4224;
constexpr int Remote = 194 * 1024;
#ifdef __DAV_CUBE__
template <bool Window> __aicore__ inline void cube_job(args_t args, int token, int k) {
    SetLoop3Para();
    set_mte2_nz_para((16ULL << 32) | (1ULL << 16) | 1);
    auto q = arg<uint16_t>(args, 0) + token * H * D;
    copy_gm_to_cbuf_multi_nd2nz((__cbuf__ uint16_t *)Q, q, 0, D * 2, 0, H, D, 0, false);
#ifdef STACK_INDEXED_ENTRY
    // The preceding Q_B has returned both siblings' acknowledgement.
    // Its MTE2 loads and both key-bank writes are complete. Fill L0B
    // on MTE1 while MTE2 reads Q into disjoint storage in L1.
    constexpr int Key = Window ? WindowBank : BankStride;
    constexpr int Rows = 8;
    static_assert(Key + Bank <= 512 * 1024 && Bank / 2 == 65536);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        load_cbuf_to_cb((__cb__ uint16_t *)(uint64_t)(j * Rows * 4096), (__cbuf__ uint16_t *)Key, 0,
                        j * Rows, 8, Rows, 8, 8, false);
    }
#endif
    order<PIPE_MTE2, PIPE_MTE1>(0);
    load_cbuf_to_ca((__ca__ uint16_t *)0, (__cbuf__ uint16_t *)Q, 0, 0, 1, 32, 1, 1, false);
#ifndef STACK_CACHED_KEYS
    auto packet = (bytes)(arg<uint16_t>(args, 2) + (token * 4 + k - 1) * 65536);
    read_packet<1>(packet);
#endif
#if defined(AO_EAGER_A)
    if constexpr (!Window) {
        constexpr int Sw = 4096 * 16 + 4096 / 2, Weight = Sw + 4096 * 64 / 32;
        static_assert(Weight + 4096 * 64 <= Q);
        if (k <= 2) {
            int col = token * 2 + (k - 1);
            to_l1(Sw, arg(args, 9) + col * (4096 * 64 / 32), 4096 * 64 / 32);
            to_l1(Weight, arg(args, 8) + col * 4096 * 64, 4096 * 64, 6);
        }
    }
#endif
#ifdef AO_OVERLAP_B
    dense::cache_b(arg(args, 10), arg(args, 11), token * 4 + k - 1);
#endif
#ifdef STACK_CACHED_KEYS
    // Start the causal prefix first. The vector sibling can compute
    // its row maxima/exponentials while the other QK is in flight.
    if constexpr (Window) {
        qk<0, true>();
        qk<1>();
    } else
        qk<1, true>();
#else
    qk<1, true>();
#endif
    if constexpr (Window) {
#ifndef STACK_CACHED_KEYS
        qk<0>();
#endif
        pv<0>();
        take<PIPE_MTE1, PIPE_MTE2>(0);
    }
    pv<1>();
    take<PIPE_MTE1, PIPE_MTE2>(1);
    take<PIPE_M, PIPE_MTE1>(0);
    take<PIPE_M, PIPE_MTE1>(1);
    recv2<PIPE_S>(0);
}
#endif

#ifdef __DAV_VEC__
#ifdef WINDOW_PAGES
template <int Address> __aicore__ inline void read_window(bytes pool, index_list ids) {
    constexpr int Line = 544;
    dcci((__gm__ void *)ids, cache_line_t::SINGLE_CACHE_LINE);
    dcci((__gm__ void *)(ids + 63), cache_line_t::SINGLE_CACHE_LINE);
    const int first = ids[0], last = ids[63];
    const auto plan = q8window::split(first, last);
    if (plan.count > 0) {
        to_ub(Address, pool + first * Line, plan.count * Line);
        if (plan.count != 64)
            to_ub(Address + plan.count * Line, pool + plan.second * Line, (64 - plan.count) * Line);
    } else
        attn::collect<64, Line>(pool, ids, Address);
}
#ifdef STACK_WINDOW_AHEAD
#ifdef STACK_INDEXED_ENTRY
// A full 128-row causal window contains at most eight rows from this
// step. Both 56-row prefixes are therefore immutable before KV commits.
// A partial window or unsupported mapping keeps the existing gather.
struct EarlyWindow {
    int first;
    q8window::Slice page;
};
constexpr int WindowRaw = 160 * 1024;
static_assert(attn::WBytes == 544 && Ids >= 24576);
static_assert(Temp + 65 * 1024 <= WindowRaw && WindowRaw + 64 * attn::WBytes <= 240 * 1024);

template <int Begin, int End> __aicore__ inline void window_rows(bytes pool, EarlyWindow h) {
    static_assert(0 <= Begin && Begin < End && End <= 64);
    const int m = h.page.count < Begin ? Begin : h.page.count > End ? End : h.page.count;
    if (m > Begin)
        to_ub(WindowRaw + Begin * 544, pool + (h.first + Begin) * 544, (m - Begin) * 544);
    if (m < End)
        to_ub(WindowRaw + m * 544, pool + (h.page.second + m - h.page.count) * 544, (End - m) * 544);
}

template <int Begin, int Count> __aicore__ inline void stage_rows(int lane) {
    // Each key contributes a 32-byte strip to each of 32 NZ rows.
    constexpr int Skip = Begin * 32;
    static_assert(Begin + Count <= 64 && Begin % 8 == 0);
    attn::decode_window<Count>((row)(WindowRaw + Begin * 544), (__ubuf__ uint16_t *)(Temp + Skip),
                               (__ubuf__ int32_t *)Ids + lane * 64 + Begin);
    order<PIPE_V, PIPE_MTE3>(Begin == 0 ? 3 : 1);
    copy_ubuf_to_cbuf((block)(uint64_t)(WindowBank + lane * 2048 + Skip), (row)(Temp + Skip), 0, 32,
                      Count, 65 - Count, 128 - Count);
}

__aicore__ inline EarlyWindow history(args_t args, args_t query, int token, int lane) {
    auto wi = arg<uint32_t>(args, 3) + token * 128;
    if ((int)ld_dev(wi + 127, 0) < 0)
        return {};
    const int first = (int)ld_dev(wi + 64 * lane, 0);
    const int last = (int)ld_dev(wi + 64 * lane + 63, 0);
    const EarlyWindow h{first, q8window::split(first, last)};
    if (h.page.count) {
        to_ub(Ids, (bytes)wi, 512);
        window_rows<0, 56>(arg(args, 1), h);
        order<PIPE_MTE2, PIPE_V>(3);
        to_ub(dense::Cos, (bytes)(arg<float>(query, 4) + lane * 128), 512);
        to_ub(dense::Sin, (bytes)(arg<float>(query, 5) + lane * 128), 512);
        stage_rows<0, 56>(lane);
    }
    return h;
}
#endif
// The fourth Q_B tile has a unique sliding-window consumer. Its two
// vector siblings can prepare that window while Q_B uses the cube. Keep
// every byte away from the pending Q_B FIX output and the rotary buffers.
__aicore__ inline void window_ahead(args_t args, int token, int lane) {
    constexpr int input = 160 * 1024;
    static_assert(Ids >= 24576 && Temp + 65 * 1024 <= input && input + 64 * 544 < 240 * 1024);
    auto wi = arg<int32_t>(args, 3) + token * 128;
    auto saved = get_ctrl();
    set_ctrl(sbitset1(saved, 60));
    to_ub(Ids, (bytes)wi, 512);
    read_window<input>(arg(args, 1), wi + lane * 64);
    order<PIPE_MTE2, PIPE_V>();
    attn::decode<false, 64>((row)input, (__ubuf__ uint16_t *)Temp, (__ubuf__ int32_t *)Ids + 64 * lane);
    pipe_barrier(PIPE_ALL);
    set_ctrl(saved);
}
#endif
#endif
__aicore__ inline void tile_max(__ubuf__ float *score, __ubuf__ int32_t *ids, __ubuf__ float *dst) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        auto one = pset_b32(PAT_VL1);
        vector_s32 lo, hi;
        vector_f32 none;
        vbr(none, -1e30f);
        vlds(lo, ids, 0, NORM);
        vlds(hi, ids, 64, NORM);
        MaskReg use0, use1;
        vcmps_ge(use0, lo, 0, all);
        vcmps_ge(use1, hi, 0, all);
#ifdef STACK_INDEXED_ENTRY
#pragma unroll 4
#endif
        for (uint16_t h = 0; h < 4; h++) {
            vector_f32 a, b, c;
            vlds(a, score, h * 128, NORM);
            vlds(b, score, h * 128 + 64, NORM);
            vmuls(a, a, 0.0441941731f, all, MODE_ZEROING);
            vmuls(b, b, 0.0441941731f, all, MODE_ZEROING);
            vsel(a, a, none, use0);
            vsel(b, b, none, use1);
            vmax(c, a, b, all, MODE_ZEROING);
            vcmax(c, c, all, MODE_ZEROING);
            vsts(c, dst, h, ONEPT_B32, one);
#ifdef STACK_INDEXED_ENTRY
            // Reuse the scaled scores when the preceding panels publish
            // their peaks. The maximum still follows the same head order.
            vsts(a, score, h * 128, NORM_B32, all);
            vsts(b, score, h * 128 + 64, NORM_B32, all);
#endif
        }
    }
}
__aicore__ inline void prior(__ubuf__ float *input, __ubuf__ float *output, uint16_t k) {
    // Only the prefix peak is required to round the exponentials. The
    // denominator starts at zero here and is folded in the following task.
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        auto heads = pset_b32(PAT_VL4);
        vector_f32 a, zero;
        vlds(a, input, 0, NORM);
        vbr(zero, 0.f);
        for (uint16_t j = 1; j < k; j++) {
            vector_f32 b;
            vlds(b, input, j * 16, NORM);
            vmax(a, a, b, all, MODE_ZEROING);
        }
        vsts(a, output, 0, NORM_B32, heads);
        vsts(zero, output, 64, NORM_B32, heads);
    }
}
template <int Local> __aicore__ inline void store_stat(__gm__ float *out, int lane) {
    copy_ubuf_to_gm_align_v2((bytes)(out + 4096 + lane * 4), (row)(Stats + 1024 * Local), 0, Local ? 3 : 2,
                             16, 0, 64, 256);
}
#ifdef STACK_INDEXED_ENTRY
// The prefix of the previous panels affects rounding in this one.
// Keep the serial maximum over panels. Fold only independent heads.
template <bool Initial>
__aicore__ inline void publish_panel(__ubuf__ float *score, __ubuf__ int32_t *ids, __ubuf__ float *maxima,
                                    __ubuf__ float *prefix, uint16_t k, __ubuf__ uint16_t *prob,
                                    __ubuf__ float *state) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        auto one = pset_b32(PAT_VL1);
        auto heads = pset_b32(PAT_VL4);
        auto full = pset_b16(PAT_ALL);
        vector_f32 old, top, peak, corr, zero, previous;
        if constexpr (!Initial) {
            vlds(old, prefix, 0, NORM);
            vlds(top, maxima, 0, NORM);
            for (uint16_t j = 1; j < k; ++j) {
                vector_f32 next;
                vlds(next, prefix, j * 16, NORM);
                vmax(old, old, next, heads, MODE_ZEROING);
            }
            vmax(peak, top, old, heads, MODE_ZEROING);
            vsub(corr, old, peak, heads, MODE_ZEROING);
            vexp(corr, corr, heads, MODE_ZEROING);
            vsts(peak, state, 0, NORM_B32, heads);
            vsts(corr, state, 128, NORM_B32, heads);
        }
        vbr(zero, 0.f);
        if constexpr (!Initial)
            vmul(previous, zero, corr, heads, MODE_ZEROING);
        vector_s32 lo, hi;
        vlds(lo, ids, 0, NORM);
        vlds(hi, ids, 64, NORM);
        MaskReg first, second;
        vcmps_ge(first, lo, 0, all);
        vcmps_ge(second, hi, 0, all);
#pragma unroll 4
        for (uint16_t h = 0; h < 4; ++h) {
            vector_f32 a, b, level, carried, x, y, sa, sb, den;
            vector_u32 index;
            if constexpr (Initial)
                vlds(level, state, h, BRC_B32);
            else
                vbr(index, uint32_t(h));
            vlds(a, score, h * 128, NORM);
            vlds(b, score, h * 128 + 64, NORM);
            if constexpr (!Initial) {
                vselr((vector_u32 &)level, (vector_u32 &)peak, index);
                vselr((vector_u32 &)carried, (vector_u32 &)previous, index);
            }
            vsub(x, a, level, all, MODE_ZEROING);
            vsub(y, b, level, all, MODE_ZEROING);
            vexp(x, x, all, MODE_ZEROING);
            vexp(y, y, all, MODE_ZEROING);
            vsel(x, x, zero, first);
            vsel(y, y, zero, second);
            vcadd(sa, x, all, MODE_ZEROING);
            vcadd(sb, y, all, MODE_ZEROING);
            vadd(den, sa, sb, one, MODE_ZEROING);
            if constexpr (!Initial)
                vadd(den, carried, den, one, MODE_ZEROING);
            vsts(den, state, h + 64, ONEPT_B32, one);
            vector_bf16 u, v, both, unused;
            vcvt(u, x, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(v, y, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vdintlv(both, unused, u, v);
            auto addr = prob + 16 * h;
            vsstb((vector_u16 &)both, addr, uint32_t(5 << 16), full, POST_UPDATE);
        }
    }
}
#endif
template <bool Window, int PeakSlot = 5>
__aicore__ inline void lane_job(args_t args, int token, int k, int lane) {
    auto ci = arg<int32_t>(args, 4) + token * 512 + (k - 1) * 128;
    auto peaks = arg<float>(args, PeakSlot) + token * 64;
    auto y = arg<float>(args, PeakSlot + 1) + token * 5 * Pitch;
#ifndef INDEX_FRONT
    to_ub(Ids + 512, (bytes)ci, 512);
#endif
    if constexpr (Window) {
#ifdef STACK_WINDOW_AHEAD
        order<PIPE_MTE2, PIPE_V>();
#else
        auto wi = arg<int32_t>(args, 3) + token * 128;
        to_ub(Ids, (bytes)wi, 512);
#ifdef WINDOW_PAGES
        read_window<Raw>(arg(args, 1), wi + lane * 64);
#else
        attn::collect<64, 544>(arg(args, 1), wi + lane * 64, Raw);
#endif
        order<PIPE_MTE2, PIPE_V>();
        attn::decode<false, 64>((row)0, (__ubuf__ uint16_t *)Temp, (__ubuf__ int32_t *)Ids + 64 * lane);
        order<PIPE_V, PIPE_MTE3>();
#endif
#ifndef STACK_CACHED_KEYS
        copy_ubuf_to_cbuf((block)(uint64_t)(lane * 2048), (row)Temp, 0, 32, 64, 1, 64);
        set_intra_block(PIPE_MTE3, 0);
#endif
#ifdef STACK_INDEXED_ENTRY
        wait_intra_block(PIPE_V, 1);
        tile_max((__ubuf__ float *)Score, (__ubuf__ int32_t *)Ids, (__ubuf__ float *)Stats);
        order<PIPE_V, PIPE_MTE3>();
    } else {
        order<PIPE_MTE2, PIPE_V>();
        wait_intra_block(PIPE_V, 2);
        tile_max((__ubuf__ float *)(Score + 2048), (__ubuf__ int32_t *)(Ids + 512),
                 (__ubuf__ float *)(Remote + 512));
        order<PIPE_V, PIPE_MTE3>();
    }
    int index = Window ? 0 : k;
    to_gm((bytes)(peaks + index * 16 + lane * 8), Window ? Stats : Remote + 512, 1, 16, 16);
    ffts_cross_core_sync(PIPE_MTE3, (9u << 8) | 1u);
    wait_flag_dev(PIPE_MTE2, 9);
    to_ub(Remote, (bytes)peaks, 256);
    if constexpr (Window) {
        // MTE3 still reads the peak at Stats. This writes only the
        // denominator at Stats + 256 and a separate probability tile.
        publish_panel<true>((__ubuf__ float *)Score, (__ubuf__ int32_t *)Ids, nullptr, nullptr, 0,
                            (__ubuf__ uint16_t *)P, (__ubuf__ float *)Stats);
        order<PIPE_V, PIPE_MTE3>();
        copy_ubuf_to_cbuf((block)(uint64_t)(W + lane * 128), (row)P, 0, 8, 4, 1, 12);
        set_intra_block(PIPE_MTE3, 6);
        store_stat<0>(y, lane);
    }
    static_assert(Remote >= Out + 4096 && Remote + 768 <= 240 * 1024);
    if constexpr (Window) {
        // Panel one is independent of the peer reads up to its peak.
        wait_intra_block(PIPE_V, 2);
        tile_max((__ubuf__ float *)(Score + 2048), (__ubuf__ int32_t *)(Ids + 512),
                 (__ubuf__ float *)(Remote + 512));
    }
    order<PIPE_MTE2, PIPE_V>();
    publish_panel<false>((__ubuf__ float *)(Score + 2048), (__ubuf__ int32_t *)(Ids + 512),
                         (__ubuf__ float *)(Remote + 512), (__ubuf__ float *)Remote + lane * 8, k,
                         (__ubuf__ uint16_t *)(P + 1280), (__ubuf__ float *)(Stats + 1024));
#else
        prepare<0>(lane);
        store_stat<0>(y, lane);
    } else {
        order<PIPE_MTE2, PIPE_V>();
        wait_intra_block(PIPE_V, 2);
        tile_max((__ubuf__ float *)(Score + 2048), (__ubuf__ int32_t *)(Ids + 512), (__ubuf__ float *)Stats);
        order<PIPE_V, PIPE_MTE3>();
    }
    int index = Window ? 0 : k;
    to_gm((bytes)(peaks + index * 16 + lane * 8), Stats, 1, 16, 16);
    ffts_cross_core_sync(PIPE_MTE3, (9u << 8) | 1u);
#ifdef BOUND_LAYER_VIEWS
    // MTE2 reads the peer peaks. Its handoff to Vector also
    // orders the prefix update after this lane's peak store.
    wait_flag_dev(PIPE_MTE2, 9);
#else
    wait_flag_dev(PIPE_S, 9);
#endif
    to_ub(Remote, (bytes)peaks, 256);
    order<PIPE_MTE2, PIPE_V>();
    prior((__ubuf__ float *)Remote + lane * 8, (__ubuf__ float *)Stats, k);
    if constexpr (Window)
        wait_intra_block(PIPE_V, 2);
    recurrence<1>((__ubuf__ float *)(Score + 2048), (__ubuf__ int32_t *)(Ids + 512),
                  (__ubuf__ uint16_t *)(P + 1280), (__ubuf__ float *)(Stats + 1024));
#endif
    order<PIPE_V, PIPE_MTE3>();
    copy_ubuf_to_cbuf((block)(uint64_t)(W + 4096 + lane * 128), (row)(P + 1280), 0, 8, 4, 1, 12);
    set_intra_block(PIPE_MTE3, 7);
    store_stat<1>(y + k * Pitch, lane);
#ifdef AO_DENOM_AHEAD
    // No PV results enter the denominator. Its five input records
    // have their own release before the two pending FIX notifications.
    ffts_cross_core_sync(PIPE_MTE3, (8u << 8) | 1u);
#endif
#ifdef AO_TRIG_AHEAD
    // The 34 KiB raw window has already been decoded by Q_B. Preload
    // the sink and the inverse rotation while both PV results arrive.
    static_assert(fold::Sin + 128 < Ids && PeakSlot == 12);
    to_ub(fold::Sink, (bytes)arg<float>(args, 5), 32);
    to_ub(fold::Cos, (bytes)(arg<float>(args, 6) + token * 32), 128);
    to_ub(fold::Sin, (bytes)(arg<float>(args, 7) + token * 32), 128);
#endif
    if constexpr (Window) {
        wait_intra_block(PIPE_MTE3, 11);
        to_gm((bytes)(y + lane * 2048), Value, 1, 8192, 8192);
    }
    wait_intra_block(PIPE_MTE3, 12);
    to_gm((bytes)(y + k * Pitch + lane * 2048), Value + 8192, 1, 8192, 8192);
    set_intra_block(PIPE_MTE3, 0);
}
#endif
} // namespace fast::prefix

namespace fast::ao {
#ifdef __DAV_CUBE__
constexpr int K = 4096, N = 64, Step = 512;
constexpr int X = 0, Sx = K * 16, Sw = Sx + K / 2, Weight = Sw + K * N / 32;
static_assert(Weight + K * N <= dense::StageB);
#ifdef AO_STAGE_A
__aicore__ inline void stage_weight(int i) {
    const int b = (i & 1) * Step * N;
    load_cbuf_to_cb((__cb__ int8_t *)(uint64_t)b, (__cbuf__ int8_t *)Weight, i * (Step / 16), 0, Step / 16,
                    N / 32, K / 16, N / 16, true);
    load_cbuf_to_cb_mx(b / 16, (__cbuf__ void *)Sw, 0, i * (Step / 64), N / 16, Step / 64, K / 64, Step / 64);
}
#endif
__aicore__ inline void begin(args_t args, int tile) {
#ifdef AO_STAGE_A
    // The QK and PV instructions have retired. The mixed blocks that
    // read WO_A into L1 during attention can fill both L0B banks now,
    // while the AIVs are reducing and requantizing the five PV strips.
    if ((tile & 3) < 2) {
        stage_weight(0);
        stage_weight(1);
    }
#endif
#if !defined(AO_EAGER_A) && !defined(AO_SHARD)
    if (tile < 16) {
        to_l1(Sw, arg(args, 9) + tile * (K * N / 32), K * N / 32);
        to_l1(Weight, arg(args, 8) + tile * K * N, K * N, 6);
    }
#endif
#ifndef AO_OVERLAP_B
#ifdef AO_DEFER_B
    if ((tile & 3) >= 2)
#endif
        dense::cache_b(arg(args, 10), arg(args, 11), tile);
#endif
}
#ifdef STACK_DRAFT_CHAIN
template <bool Draft = false>
#endif
__aicore__ inline void first(args_t args
#ifdef AO_DEFER_B
                             ,
                             int tile
#endif
) {
    SetLoop3Para();
    set_mte2_nz_para((16ULL << 32) | (1ULL << 16) | 1);
#ifdef STACK_DRAFT_CHAIN
    if constexpr (Draft) {
        copy_gm_to_cbuf_multi_nd2nz((block)X, arg(args, 11), 0, K, 0, 7, K, 0, false);
        set_mte2_nz_para((uint64_t(K / 64) << 32) | (1ULL << 16) | 1);
        copy_gm_to_cbuf_multi_dn2nz((__cbuf__ uint16_t *)Sx, (__gm__ uint16_t *)arg(args, 12), 0, K / 32, 0,
                                    K / 64, 7, 0, false);
    } else {
#endif
#ifdef SWA_STAGE
        copy_gm_to_cbuf_multi_nd2nz((block)X, arg(args, 10), 0, K, 0, 8, K, 0, false);
        set_mte2_nz_para((uint64_t(K / 64) << 32) | (1ULL << 16) | 1);
        copy_gm_to_cbuf_multi_dn2nz((__cbuf__ uint16_t *)Sx, (__gm__ uint16_t *)arg(args, 11), 0, K / 32, 0,
                                    K / 64, 8, 0, false);
#elif defined(SPARK_STAGE)
    copy_gm_to_cbuf_multi_nd2nz((block)X, arg(args, 11), 0, K, 0, 7, K, 0, false);
    set_mte2_nz_para((uint64_t(K / 64) << 32) | (1ULL << 16) | 1);
    copy_gm_to_cbuf_multi_dn2nz((__cbuf__ uint16_t *)Sx, (__gm__ uint16_t *)arg(args, 12), 0, K / 32, 0,
                                K / 64, 7, 0, false);
#else
#ifdef AO_STAGE_A
        // The two leading weight panels are already in L0B. Transfer
        // all scale pairs, then let the first K512 start while the
        // remaining 3584 columns are still moving into L1.
        set_mte2_nz_para((uint64_t(K / 64) << 32) | (1ULL << 16) | 1);
        copy_gm_to_cbuf_multi_dn2nz((__cbuf__ uint16_t *)Sx, (__gm__ uint16_t *)arg(args, 15), 0, K / 32, 0,
                                    K / 64, 8, 0, false);
        set_mte2_nz_para((16ULL << 32) | (1ULL << 16) | 1);
        auto input = arg(args, 14);
        copy_gm_to_cbuf_multi_nd2nz((block)X, input, 0, K, 0, 8, Step, 0, false);
        order<PIPE_MTE2, PIPE_MTE1>();
        copy_gm_to_cbuf_multi_nd2nz((block)(Step * 16), input + Step, 0, K, 0, 8, K - Step, 0, false);
        signal<PIPE_MTE2, PIPE_MTE1>(4);
#else
    copy_gm_to_cbuf_multi_nd2nz((block)X, arg(args, 14), 0, K, 0, 8, K, 0, false);
#ifdef AO_HEAD_FOLD
    set_mte2_nz_para((uint64_t(K / 64) << 32) | (1ULL << 16) | 1);
    copy_gm_to_cbuf_multi_dn2nz((__cbuf__ uint16_t *)Sx, (__gm__ uint16_t *)arg(args, 15), 0, K / 32, 0,
                                K / 64, 8, 0, false);
#else
    to_l1(Sx, arg(args, 15), K / 2);
#endif
#endif
#endif
#ifdef STACK_DRAFT_CHAIN
    }
#endif
#ifdef AO_STAGE_A
    constexpr bool Stream = !Draft;
#else
    constexpr bool Stream = false;
#endif
    if constexpr (!Stream)
        order<PIPE_MTE2, PIPE_MTE1>();
#ifdef AO_DEFER_B
    // B and its scales have disjoint L1 storage. The WO_A activation
    // above must not wait for the WO_B weights. project_b closes MTE2.
    if constexpr (!Draft)
        dense::cache_b(arg(args, 10), arg(args, 11), tile);
#endif
#ifdef AO_STAGE_A
#pragma unroll
#endif
    for (int i = 0; i < K / Step; i++) {
        const int p = i & 1, b = p * Step * N;
        if constexpr (Stream)
            if (i == 1)
                take<PIPE_MTE2, PIPE_MTE1>(4);
#ifdef AO_QK_PAIR
        constexpr bool BatchA = !Stream;
#else
        constexpr bool BatchA = false;
#endif
        const int a = (BatchA ? i : p) * Step * 16;
        if constexpr (BatchA)
            if (!(i % 4))
                a_packets<Step, 4>(a, X + i * Step * 16, Sx + i * Step / 2);
        if (i >= 2)
            take<PIPE_M, PIPE_MTE1>(p);
        if constexpr (!BatchA)
            a_panel<Step>(a, X + i * Step * 16, Sx + i * Step / 2);
#ifdef AO_STAGE_A
        if (i >= 2)
            stage_weight(i);
#else
        load_cbuf_to_cb((__cb__ int8_t *)(uint64_t)b, (__cbuf__ int8_t *)Weight, i * (Step / 16), 0,
                        Step / 16, N / 32, K / 16, N / 16, true);
        load_cbuf_to_cb_mx(b / 16, (__cbuf__ void *)Sw, 0, i * (Step / 64), N / 16, Step / 64, K / 64,
                           Step / 64);
#endif
        order<PIPE_MTE1, PIPE_M>(p);
        dot<Step, N>(0, a, b, !i);
        if (i + 2 < K / Step)
            signal<PIPE_M, PIPE_MTE1>(p);
    }
    order<PIPE_M, PIPE_FIX>();
    // Only the first Vector lane writes this entire panel. Wait for
    // its two stores before the WO_B cross-core barrier.
    give_result<N, 8, 0>(dense::Result, 0);
    set_intra_block(PIPE_FIX, 1);
    if constexpr (Stream) {
        // L0B belongs to WO_A until its last multiply has retired.
        // The data-and-scale handoff to the Vector lane is independent.
        order<PIPE_M, PIPE_MTE1>(6);
        dense::preload_b();
    }
    // FFTS 12 is posted by FIX after the scale and data writer has
    // acknowledged its stores. The draft retains the scalar handoff.
    if constexpr (Stream)
        wait_intra_block(PIPE_FIX, 2);
    else
        wait_intra_block(PIPE_S, 2);
}
#endif
} // namespace fast::ao

#ifndef SPARK_STAGE
extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
    using namespace fast;
    auto old = get_ctrl();
    int tile = get_block_idx(args), token = tile / 4, k = tile % 4 + 1;
#ifdef AO_EAGER_A
    int col = k <= 2 ? token * 2 + k - 1 : 16;
#else
    int col = tile;
#endif
#ifdef __DAV_CUBE__
    set_ctrl(sbitset0(old, 51));
    if (k == 4)
        prefix::cube_job<true>(args, token, k);
    else
        prefix::cube_job<false>(args, token, k);
    pipe_barrier(PIPE_ALL);
#ifdef STACK_DETAIL_CLOCKS
    inner_clock<5, 1>(args, tile);
#endif
    ao::begin(args, tile);
#ifdef AO_STAGE_A
    if (col >= 16)
        dense::preload_b();
#endif
#ifdef AO_STAGE_A
    recv2<PIPE_MTE2>(4);
#else
    recv2<PIPE_S>(4);
#endif
#ifdef STACK_DETAIL_CLOCKS
    inner_clock<5, 3>(args, tile);
#endif
#if defined(AO_DEFER_B)
    if (col < 16)
        ao::first(args, tile);
#else
    if (col < 16)
        ao::first(args);
#endif
#ifdef STACK_DETAIL_CLOCKS
    inner_clock<5, 4>(args, tile);
#endif
    ffts_cross_core_sync(PIPE_FIX, (12u << 8) | 1u);
#ifdef AO_STAGE_A
    // Both MTE2 reads in project_b consume the published panels.
    wait_flag_dev(PIPE_MTE2, 12);
#else
    wait_flag_dev(PIPE_S, 12);
#endif
#ifdef STACK_DETAIL_CLOCKS
    inner_clock<5, 8>(args, tile);
#endif
#ifdef AO_STAGE_A
    dense::project_b<true>(arg(args, 16), arg(args, 17));
#else
    dense::project_b(arg(args, 16), arg(args, 17));
#endif
#if defined(STRIPE_OUTPUT) || defined(OWNER_OUTPUT)
    // The activation and partial HC workspaces are below this point
    // once the output projection starts. Each sibling gets four rows.
    give_result<160, 8>(down::Total, 0);
    send2<PIPE_FIX>(5);
#else
    dense::store<5120, 160>(arg<bfloat16_t>(args, 18), tile);
#endif
#else
    int lane = get_sub_block_id(args), i = tile * 2 + lane;
    set_ctrl(sbitset1(old, 60));
    if (k == 4)
        prefix::lane_job<true, 12>(args, token, k, lane);
    else
        prefix::lane_job<false, 12>(args, token, k, lane);
#ifdef AO_DENOM_AHEAD
    ffts_cross_core_sync(PIPE_MTE3, (10u << 8) | 1u);
#ifdef STACK_INDEXED_ENTRY
    wait_flag_dev(PIPE_MTE2, 8);
#else
    wait_flag_dev(PIPE_S, 8);
    order<PIPE_S, PIPE_MTE2>(3);
#endif
    fold::before_head(args, token, lane * 4 + tile % 4);
#ifdef STACK_INDEXED_ENTRY
    wait_flag_dev(PIPE_MTE2, 10);
#else
    wait_flag_dev(PIPE_S, 10);
    order<PIPE_S, PIPE_MTE2>(3);
#endif
#else
    pipe_barrier(PIPE_ALL);
    ffts_cross_core_sync(PIPE_MTE3, (10u << 8) | 1u);
    wait_flag_dev(PIPE_S, 10);
#endif
#ifdef AO_HEAD_FOLD
    fold::head(args, token, lane * 4 + tile % 4);
#else
    if (i % 8 == 7)
        fold::stripe<true, 13, 5, 14>(args, i);
    else
        fold::stripe<false, 13, 5, 14>(args, i);
#endif
    ffts_cross_core_sync(PIPE_MTE3, (11u << 8) | 1u);
#ifdef STACK_INDEXED_ENTRY
    wait_flag_dev(PIPE_MTE3, 11);
    set_intra_block(PIPE_MTE3, 4);
#else
    wait_flag_dev(PIPE_S, 11);
    set_intra_block(PIPE_S, 4);
#endif
    if (col < 16 && !lane)
        dense::publish_wo_a(arg(args, 16), arg(args, 17), col);
#endif
    pipe_barrier(PIPE_ALL);
    set_ctrl(old);
}
#endif
