// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Fixed B1 q8 compression. Lane t owns the output of query t and
// the state commit for its predecessor. Lane 0 consumes the old entry
// before committing query 7 to the same ring slot. Keep the history and
// replacement in separate UB pages, including when the first row is odd.
#define POOL_LATENT
#include "kv_live.hpp"
namespace fast::pool {
namespace input {
// Single rows end at IndexGain. Paired rows also consume the score
// projection and ring state. Both signatures end in the same three caches.
enum : int { Source, Gamma, Slots, Cosine, Sine, IndexWeight, IndexGain, Scores, Positions, Blocks, State };
} // namespace input

// The two siblings each write one normalized 512-column row into a
// disjoint NZ row of this Cube's L1. The projected key returns via FIX.
constexpr int Key = 24576, KeyGain = 25088, KeyBytes = 25344, KeyScale = 25408;
#ifdef __DAV_CUBE__
__aicore__ inline void project(args_t a) {
    constexpr int K = 512, N = 32, Weight = K * 16 * 2;
    SetLoop3Para();
    to_l1(Weight, (bytes)arg<uint16_t>(a, input::IndexWeight), K * 128 * 2, 6);
    order<PIPE_MTE2, PIPE_MTE1>();
    recv2<PIPE_MTE1>(3);
    load_cbuf_to_ca((__ca__ uint16_t *)0, (__cbuf__ uint16_t *)0, 0, 0, 1, K / 16, 1, 1, false);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int page = i % 2;
        auto b = (__cb__ uint16_t *)(uint64_t)(page * K * N * 2);
        if (i >= 2)
            take<PIPE_M, PIPE_MTE1>(page);
        load_cbuf_to_cb(b, (__cbuf__ uint16_t *)Weight, 0, i * (N / 16), K / 16, N / 16, K / 16,
                        N / 16, true);
        order<PIPE_MTE1, PIPE_M>(page);
        mad((__cc__ float *)(uint64_t)(i * 16 * N * 4), (__ca__ bfloat16_t *)0, (__cb__ bfloat16_t *)b,
            16, K, N, 0, false, false, true);
        if (i < 2)
            signal<PIPE_M, PIPE_MTE1>(page);
    }
    order<PIPE_M, PIPE_FIX>();
    give_result<128, 2>(Key, 0);
    send2<PIPE_FIX>(4);
}
#endif
#ifdef __DAV_VEC__
constexpr int Previous = 0, Old = 4096, Current = 8192, Input = 12288, Gain = 13312;
constexpr int Cos = 14336, Sin = 14592, Latent = 14848, Payload = 15872, Factors = 16128;
constexpr int Repeat = 16384;
static_assert(Old + 4096 <= Current && Current + 4096 <= Input && Factors + 64 <= Repeat);

__aicore__ inline void pair(__ubuf__ float *before, __ubuf__ float *now, __ubuf__ bfloat16_t *out) {
    __VEC_SCOPE__ {
        auto p = pset_b32(PAT_ALL);
        for (uint16_t i = 0; i < 8; ++i) {
            vector_f32 a, b, hi, x, y, den, val;
            vlds(a, before, 512 + i * 64, NORM);
            vlds(b, now, 512 + i * 64, NORM);
            vmax(hi, a, b, p, MODE_ZEROING);
            vsub(a, a, hi, p, MODE_ZEROING);
            vsub(b, b, hi, p, MODE_ZEROING);
            vexp(a, a, p, MODE_ZEROING);
            vexp(b, b, p, MODE_ZEROING);
            vadd(den, a, b, p, MODE_ZEROING);
            vlds(x, before, i * 64, NORM);
            vlds(y, now, i * 64, NORM);
            vdiv(a, a, den, p, MODE_ZEROING);
            vdiv(b, b, den, p, MODE_ZEROING);
            vmul(x, x, a, p, MODE_ZEROING);
            vmul(y, y, b, p, MODE_ZEROING);
            vadd(val, x, y, p, MODE_ZEROING);
            vector_bf16 rounded;
            vcvt(rounded, val, p, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(rounded, out, i * 64, PK_B32, p);
        }
    }
}
// C1A rows and index keys round halfway cases to even. C2A cache
// rows use strict comparisons at all seven E2M1 thresholds.
#define MAGNITUDE_BIN(t, v, cmp)                        \
    cmp(hit, magnitude, t, p);                            \
    vbr(next, v);                                         \
    vsel(code, next, code, hit)
#define PACK_MAGNITUDES(even_ties)                        \
    MAGNITUDE_BIN(.25f, 1, vcmps_gt);                     \
    if constexpr (even_ties) {                            \
        MAGNITUDE_BIN(.75f, 2, vcmps_ge);                 \
    } else {                                              \
        MAGNITUDE_BIN(.75f, 2, vcmps_gt);                 \
    }                                                     \
    MAGNITUDE_BIN(1.25f, 3, vcmps_gt);                    \
    if constexpr (even_ties) {                            \
        MAGNITUDE_BIN(1.75f, 4, vcmps_ge);                \
    } else {                                              \
        MAGNITUDE_BIN(1.75f, 4, vcmps_gt);                \
    }                                                     \
    MAGNITUDE_BIN(2.5f, 5, vcmps_gt);                     \
    if constexpr (even_ties) {                            \
        MAGNITUDE_BIN(3.5f, 6, vcmps_ge);                 \
    } else {                                              \
        MAGNITUDE_BIN(3.5f, 6, vcmps_gt);                 \
    }                                                     \
    MAGNITUDE_BIN(5.f, 7, vcmps_gt);

template <bool Even>
__aicore__ inline void quantize(__ubuf__ bfloat16_t *x, __ubuf__ float *c, __ubuf__ float *s, row dst,
                                __ubuf__ bfloat16_t *scales, __ubuf__ float *all_scale) {
    __VEC_SCOPE__ {
        auto p = pset_b32(PAT_ALL);
        auto lo = pset_b32(PAT_VL32);
        vector_u32 i, group;
        vci((vector_s32 &)i, 0, INC_ORDER);
        vshrs(group, i, (uint16_t)4, p, MODE_ZEROING);
        MaskReg part[4];
#pragma unroll
        for (uint16_t n = 0; n < 4; ++n)
            vcmps_eq(part[n], group, uint32_t(n), p);
        vector_s32 sign_mask;
        vbr(sign_mask, 8);
        for (uint16_t k = 0; k < 8; ++k) {
            vector_bf16 bf;
            vector_f32 z;
            vlds(bf, x, k * 64, UNPK_B16);
            vcvt(z, bf, p, PART_EVEN);
            if (k == 7) {
                vector_f32 a, b, co, si, u, v, t0, t1, other;
                vlds(co, c, 0, NORM);
                vlds(si, s, 0, NORM);
                vdintlv(a, b, z, z);
                vmul(u, a, co, lo, MODE_ZEROING);
                vmul(t0, b, si, lo, MODE_ZEROING);
                vmul(v, a, si, lo, MODE_ZEROING);
                vmul(t1, b, co, lo, MODE_ZEROING);
                vsub(u, u, t0, lo, MODE_ZEROING);
                vadd(v, v, t1, lo, MODE_ZEROING);
                vintlv(z, other, u, v);
                vcvt(bf, z, p, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(z, bf, p, PART_EVEN);
            }
            vector_f32 magnitude, y, scale;
            vabs(magnitude, z, p, MODE_ZEROING);
            vbr(scale, 0.f);
#pragma unroll
            for (uint16_t n = 0; n < 4; ++n) {
                vector_f32 peak, value;
                vcmax(peak, magnitude, part[n], MODE_ZEROING);
                vdup(value, peak, p, POS_LOWEST, MODE_ZEROING);
                vsel(scale, value, scale, part[n]);
            }
            vmuls(scale, scale, 1.f / 6.f, p, MODE_ZEROING);
            vmaxs(scale, scale, 1.f / 512.f, p, MODE_ZEROING);
            vcvt(bf, scale, p, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(scale, bf, p, PART_EVEN);
            vsts(scale, all_scale, k * 64, NORM_B32, p);
            vdiv(y, z, scale, p, MODE_ZEROING);
            vabs(magnitude, y, p, MODE_ZEROING);
            vector_s32 code, next, sign, even, odd;
            MaskReg hit;
            vbr(code, 0);
            PACK_MAGNITUDES(Even)
            vshrs(sign, (vector_s32 &)y, (uint16_t)28, p, MODE_ZEROING);
            vand(sign, sign, sign_mask, p, MODE_ZEROING);
            vor(code, code, sign, p, MODE_ZEROING);
            vdintlv(even, odd, code, code);
            vshls(odd, odd, (uint16_t)4, lo, MODE_ZEROING);
            vor(even, even, odd, lo, MODE_ZEROING);
            vsts((vector_u8 &)even, dst, k * 32, PK4_B32, lo);
        }
        mem_bar(VST_VLD);
        vector_f32 selected;
        vector_bf16 bf;
        vshls(i, i, (uint16_t)4, p, MODE_ZEROING);
        vgather2((vector_u32 &)selected, (__ubuf__ uint32_t *)all_scale, i, lo);
        vcvt(bf, selected, lo, ROUND_R, RS_DISABLE, PART_EVEN);
        vsts(bf, scales, 0, PK_B32, lo);
    }
}

// C1A accumulates eight squares per lane and then reduces 64 lanes.
// C2A continues to use the folded reduction and Newton correction.
__aicore__ inline void single() {
    __VEC_SCOPE__ {
        auto p = pset_b32(PAT_ALL);
        auto first = pset_b32(PAT_VL1);
        vector_f32 sum, one, inv, x;
        vbr(sum, 0.f);
        vbr(one, 1.f);
        for (uint16_t i = 0; i < 8; ++i) {
            vector_bf16 bf;
            vlds(bf, (__ubuf__ bfloat16_t *)Input, i * 64, UNPK_B16);
            vcvt(x, bf, p, PART_EVEN);
            vmul(x, x, x, p, MODE_ZEROING);
            vadd(sum, sum, x, p, MODE_ZEROING);
        }
        vcadd(sum, sum, p, MODE_ZEROING);
        vmuls(sum, sum, 1.f / 512, first, MODE_ZEROING);
        vadds(sum, sum, 1.e-20f, first, MODE_ZEROING);
        vsqrt(sum, sum, first, MODE_ZEROING);
        vdiv(sum, one, sum, first, MODE_ZEROING);
        vdup(inv, sum, p, POS_LOWEST, MODE_ZEROING);
        for (uint16_t i = 0; i < 8; ++i) {
            vector_bf16 bf;
            vector_f32 weight;
            vlds(bf, (__ubuf__ bfloat16_t *)Input, i * 64, UNPK_B16);
            vcvt(x, bf, p, PART_EVEN);
            vlds(bf, (__ubuf__ bfloat16_t *)Gain, i * 64, UNPK_B16);
            vcvt(weight, bf, p, PART_EVEN);
            vmul(x, x, inv, p, MODE_ZEROING);
            vmul(x, x, weight, p, MODE_ZEROING);
            vcvt(bf, x, p, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(bf, (__ubuf__ bfloat16_t *)Latent, i * 64, PK_B32, p);
        }
    }
}

__aicore__ inline void encode_key() {
    __VEC_SCOPE__ {
        auto p = pset_b32(PAT_ALL);
        auto lo = pset_b32(PAT_VL32);
        MaskReg hi;
        pnot(hi, lo, p);
        vector_f32 x[2], squares[2], one, inv;
#pragma unroll
        for (uint16_t i = 0; i < 2; ++i) {
            vector_bf16 bf;
            vlds(x[i], (__ubuf__ float *)Key, i * 64, NORM);
            vcvt(bf, x[i], p, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(x[i], bf, p, PART_EVEN);
            vmul(squares[i], x[i], x[i], p, MODE_ZEROING);
            vcadd(squares[i], squares[i], p, MODE_ZEROING);
            vdup(squares[i], squares[i], p, POS_LOWEST, MODE_ZEROING);
        }
        vbr(one, 1.f);
        vadd(inv, squares[0], squares[1], p, MODE_ZEROING);
        vmuls(inv, inv, 1.f / 128, p, MODE_ZEROING);
        vadds(inv, inv, 1.e-20f, p, MODE_ZEROING);
        vsqrt(inv, inv, p, MODE_ZEROING);
        vdiv(inv, one, inv, p, MODE_ZEROING);

        vector_s32 sign_mask, halves[2];
        vbr(sign_mask, 8);
#pragma unroll
        for (uint16_t i = 0; i < 2; ++i) {
            vector_bf16 bf;
            vector_f32 w, z, magnitude;
            vlds(bf, (__ubuf__ bfloat16_t *)KeyGain, i * 64, UNPK_B16);
            vcvt(w, bf, p, PART_EVEN);
            vmul(z, x[i], inv, p, MODE_ZEROING);
            vmul(z, z, w, p, MODE_ZEROING);
            vcvt(bf, z, p, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(z, bf, p, PART_EVEN);
            if (i) {
                vector_f32 co, si, a, b, y, t, u, v, unused;
                vlds(co, (__ubuf__ float *)Cos, 0, NORM);
                vlds(si, (__ubuf__ float *)Sin, 0, NORM);
                vdintlv(a, b, z, z);
                vmul(y, a, co, lo, MODE_ZEROING);
                vmul(t, b, si, lo, MODE_ZEROING);
                vmul(u, a, si, lo, MODE_ZEROING);
                vmul(v, b, co, lo, MODE_ZEROING);
                vsub(y, y, t, lo, MODE_ZEROING);
                vadd(u, u, v, lo, MODE_ZEROING);
                vintlv(z, unused, y, u);
                vcvt(bf, z, p, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(z, bf, p, PART_EVEN);
            }
            vector_f32 left, right, scale;
            vector_s32 e, factor, other;
            vector_u32 at;
            vabs(magnitude, z, p, MODE_ZEROING);
            vcmax(left, magnitude, lo, MODE_ZEROING);
            vcmax(right, magnitude, hi, MODE_ZEROING);
            vdup(left, left, p, POS_LOWEST, MODE_ZEROING);
            vdup(right, right, p, POS_LOWEST, MODE_ZEROING);
            vsel(scale, left, right, lo);
            vmaxs(scale, scale, 6.f * 0x1p-126f, p, MODE_ZEROING);
            vmuls(scale, scale, 1.f / 6.f, p, MODE_ZEROING);
            vadds(e, (vector_s32 &)scale, 8388607, p, MODE_ZEROING);
            vshrs(e, e, (uint16_t)23, p, MODE_ZEROING);
            vshls(factor, e, (uint16_t)23, p, MODE_ZEROING);
            vbr(at, 32u);
            vselr((vector_u32 &)other, (vector_u32 &)e, at);
            vshls(other, other, (uint16_t)8, p, MODE_ZEROING);
            vor(halves[i], e, other, p, MODE_ZEROING);
            vdiv(z, z, (vector_f32 &)factor, p, MODE_ZEROING);
            vabs(magnitude, z, p, MODE_ZEROING);
            vector_s32 code, next, sign, even, odd;
            MaskReg hit;
            vbr(code, 0);
            PACK_MAGNITUDES(true)
            vshrs(sign, (vector_s32 &)z, (uint16_t)28, p, MODE_ZEROING);
            vand(sign, sign, sign_mask, p, MODE_ZEROING);
            vor(code, code, sign, p, MODE_ZEROING);
            vdintlv(even, odd, code, code);
            vshls(odd, odd, (uint16_t)4, lo, MODE_ZEROING);
            vor(even, even, odd, lo, MODE_ZEROING);
            vsts((vector_u8 &)even, (row)KeyBytes, i * 32, PK4_B32, lo);
        }
        vector_s32 word;
        vshls(word, halves[1], (uint16_t)16, p, MODE_ZEROING);
        vor(word, word, halves[0], p, MODE_ZEROING);
        vsts(word, (__ubuf__ int32_t *)KeyScale, 0, ONEPT_B32, pset_b32(PAT_VL1));
    }
}
#undef PACK_MAGNITUDES
#undef MAGNITUDE_BIN

// Eight consecutive tokens have distinct live offsets in either
// 128-row C1A pages or 64-row C2A pages, including at page boundaries.
// Only paired rows need the ring and the three extra projection inputs.
template <bool Paired> __aicore__ inline void run(args_t a, int t, int lane) {
    constexpr int Cache = Paired ? input::State + 1 : input::IndexGain + 1;
    const int64_t slot = int64_t(ld_dev(arg<uint64_t>(a, input::Slots) + t, 0));
    int pos = 0, saved = -1, block_id = -1;
    bytes ring = nullptr;
    if constexpr (Paired) {
        const int prev = (t + 7) & 7;
        block_id = int(ld_dev(arg<uint32_t>(a, input::Blocks), 0));
        pos = int(ld_dev(arg<uint32_t>(a, input::Positions) + t, 0));
        saved = int(ld_dev(arg<uint32_t>(a, input::Positions) + prev, 0));
        ring = (bytes)(arg<float>(a, input::State) + block_id * 8 * 1024);
        to_ub(Previous, (bytes)(arg<float>(a, input::Source) + prev * 512), 2048);
        to_ub(Previous + 2048, (bytes)(arg<float>(a, input::Scores) + prev * 512), 2048);
    }
    const bool live = !Paired || (pos >= 0 && (pos & 1) && block_id >= 0);
    if (live) {
        if constexpr (Paired) {
            if (!t)
                to_ub(Old, ring + ((pos - 1) & 7) * 4096, 4096);
            to_ub(Current, (bytes)(arg<float>(a, input::Source) + t * 512), 2048);
            to_ub(Current + 2048, (bytes)(arg<float>(a, input::Scores) + t * 512), 2048);
        } else {
            to_ub(Input, (bytes)(arg<bfloat16_t>(a, input::Source) + t * 512), 1024);
        }
        to_ub(Gain, (bytes)arg<bfloat16_t>(a, input::Gamma), 1024);
        to_ub(Cos, (bytes)(arg<float>(a, input::Cosine) + t * 32), 128);
        to_ub(Sin, (bytes)(arg<float>(a, input::Sine) + t * 32), 128);
        to_ub(KeyGain, (bytes)arg<bfloat16_t>(a, input::IndexGain), 256);
        order<PIPE_MTE2, PIPE_V>();
        if constexpr (Paired) {
            pair((__ubuf__ float *)(uint64_t)(t ? Previous : Old), (__ubuf__ float *)Current,
                 (__ubuf__ bfloat16_t *)Input);
            live_kv::encode((__ubuf__ bfloat16_t *)Input, (__ubuf__ bfloat16_t *)Gain, (__ubuf__ float *)Cos,
                            (__ubuf__ float *)Sin, (row)Latent);
        } else {
            single();
        }
    } else {
        __VEC_SCOPE__ {
            vector_u8 blank;
            vbr(blank, (uint8_t)0);
            for (uint16_t j = 0; j < 4; ++j)
                vsts(blank, (row)Latent, j * 256, NORM_B8, pset_b8(PAT_ALL));
        }
    }

    order<PIPE_V, PIPE_MTE3>();
    copy_ubuf_to_cbuf((block)(uint64_t)(lane * 32), (row)Latent, 0, 32, 1, 0, 15);
    set_intra_block(PIPE_MTE3, 3);
    if (live && slot >= 0) {
        quantize<!Paired>((__ubuf__ bfloat16_t *)Latent, (__ubuf__ float *)Cos, (__ubuf__ float *)Sin,
                          (row)Payload, (__ubuf__ bfloat16_t *)Factors, (__ubuf__ float *)Repeat);
        order<PIPE_V, PIPE_MTE3>();
        to_gm(arg(a, Cache) + slot * 320, Payload, 1, 320, 320);
    }
    if constexpr (Paired) {
        if (block_id >= 0 && saved >= 0) {
            order<PIPE_MTE2, PIPE_MTE3>();
            to_gm(ring + (saved & 7) * 4096, Previous, 1, 4096, 4096);
        }
    }
    wait_intra_block(PIPE_V, 4);
    if (live && slot >= 0) {
        encode_key();
        order<PIPE_V, PIPE_MTE3>();
        to_gm(arg(a, Cache + 1) + slot * 64, KeyBytes, 1, 64, 64);
        to_gm(arg(a, Cache + 2) + slot * 4, KeyScale, 1, 4, 4);
    }
}
#endif
} // namespace fast::pool

extern "C" __aicore__ void kernel_entry(__gm__ int64_t *a) {
    auto old = get_ctrl();
#ifdef __DAV_CUBE__
    set_ctrl(sbitset0(old, 51));
    fast::pool::project(a);
#else
    set_ctrl(sbitset1(old, 60));
    const int lane = get_sub_block_id(a);
    const int t = 2 * get_block_idx(a) + lane;
    // The one-to-one projection is BF16, the paired projection is FP32.
    if (reinterpret_cast<__gm__ Tensor *>(a[0])->dtype == DataType::FLOAT32)
        fast::pool::run<true>(a, t, lane);
    else
        fast::pool::run<false>(a, t, lane);
#endif
    pipe_barrier(PIPE_ALL);
    set_ctrl(old);
}
