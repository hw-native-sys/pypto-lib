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
            // The compressor rounds halfway magnitudes down. Preserve
            // the strict comparisons, including the sign of zero.
            vector_s32 code, next, sign, even, odd;
            MaskReg hit;
            vbr(code, 0);
#define POOL_BIN(t, v)                                                                                       \
    vcmps_gt(hit, magnitude, t, p);                                                                          \
    vbr(next, v);                                                                                            \
    vsel(code, next, code, hit)
            POOL_BIN(.25f, 1);
            POOL_BIN(.75f, 2);
            POOL_BIN(1.25f, 3);
            POOL_BIN(1.75f, 4);
            POOL_BIN(2.5f, 5);
            POOL_BIN(3.5f, 6);
            POOL_BIN(5.f, 7);
#undef POOL_BIN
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
__aicore__ inline void run(args_t a, int t) {
    const int prev = (t + 7) & 7;
    const int block_id = int(ld_dev(arg<uint32_t>(a, 4), 0));
    const int pos = int(ld_dev(arg<uint32_t>(a, 2) + t, 0));
    const int saved = int(ld_dev(arg<uint32_t>(a, 2) + prev, 0));
    auto ring = (bytes)(arg<float>(a, 8) + block_id * 8 * 1024);
    to_ub(Previous, (bytes)(arg<float>(a, 0) + prev * 512), 2048);
    to_ub(Previous + 2048, (bytes)(arg<float>(a, 1) + prev * 512), 2048);
    auto output = (bytes)(arg<bfloat16_t>(a, 9) + t * 512);
    if (pos >= 0 && (pos & 1) && block_id >= 0) {
        if (!t)
            to_ub(Old, ring + ((pos - 1) & 7) * 4096, 4096);
        to_ub(Current, (bytes)(arg<float>(a, 0) + t * 512), 2048);
        to_ub(Current + 2048, (bytes)(arg<float>(a, 1) + t * 512), 2048);
        to_ub(Gain, (bytes)arg<bfloat16_t>(a, 3), 1024);
        to_ub(Cos, (bytes)(arg<float>(a, 6) + t * 32), 128);
        to_ub(Sin, (bytes)(arg<float>(a, 7) + t * 32), 128);
        auto slot = (int64_t)ld_dev(arg<uint64_t>(a, 5) + t, 0);
        order<PIPE_MTE2, PIPE_V>();
        pair((__ubuf__ float *)(uint64_t)(t ? Previous : Old), (__ubuf__ float *)Current,
             (__ubuf__ bfloat16_t *)Input);
        live_kv::encode((__ubuf__ bfloat16_t *)Input, (__ubuf__ bfloat16_t *)Gain, (__ubuf__ float *)Cos,
                        (__ubuf__ float *)Sin, (row)Latent);
        order<PIPE_V, PIPE_MTE3>();
        to_gm(output, Latent, 1, 1024, 1024);
        if (slot >= 0) {
            quantize((__ubuf__ bfloat16_t *)Latent, (__ubuf__ float *)Cos, (__ubuf__ float *)Sin,
                     (row)Payload, (__ubuf__ bfloat16_t *)Factors, (__ubuf__ float *)Repeat);
            order<PIPE_V, PIPE_MTE3>();
            to_gm(arg(a, 10) + slot * 320, Payload, 1, 320, 320);
        }
    } else {
        __VEC_SCOPE__ {
            vector_u8 blank;
            vbr(blank, (uint8_t)0);
            for (uint16_t j = 0; j < 4; ++j)
                vsts(blank, (row)Latent, j * 256, NORM_B8, pset_b8(PAT_ALL));
        }
        order<PIPE_V, PIPE_MTE3>();
        to_gm(output, Latent, 1, 1024, 1024);
    }
    if (block_id >= 0 && saved >= 0) {
        order<PIPE_MTE2, PIPE_MTE3>();
        to_gm(ring + (saved & 7) * 4096, Previous, 1, 4096, 4096);
    }
}
#endif
} // namespace fast::pool
extern "C" __aicore__ void kernel_entry(__gm__ int64_t *a) {
#ifdef __DAV_VEC__
    auto old = get_ctrl();
    set_ctrl(sbitset1(old, 60));
    fast::pool::run(a, get_block_idx(a));
    pipe_barrier(PIPE_ALL);
    set_ctrl(old);
#endif
}
