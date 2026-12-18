// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#if !defined(POOL_LATENT) && !defined(STATIC_LAYER_FRAME)
#define MX_UPWARD
#endif
// One live target row per AIV. The eight window slots are distinct at
// q_seq_len=8. Keep the four rounded partial sums and the compensated
// inverse root, then round before RoPE and again before the group-32 map.
#include "core.hpp"
#include "ocp.hpp"
namespace fast::live_kv {
#ifdef __DAV_VEC__
constexpr int X = 0, Gain = 1024, Cos = 2048, Sin = 2304, Packed = 2560;
__aicore__ inline void encode(__ubuf__ bfloat16_t *x, __ubuf__ bfloat16_t *weight, __ubuf__ float *c,
                              __ubuf__ float *s, row result) {
    __VEC_SCOPE__ {
        auto full = pset_b32(PAT_ALL);
        vector_s32 packed_rows, row_ids;
        vbr(packed_rows, 0);
        vci(row_ids, 0, INC_ORDER);
        vector_f32 sums, one, tmp, other, variance;
        vbr(sums, 0.f);
        vbr(one, 1.f);
        for (uint16_t j = 0; j < 4; ++j) {
            vector_bf16 a, b;
            vector_f32 low, high;
            vlds(a, x, j * 64, UNPK_B16);
            vlds(b, x, j * 64 + 256, UNPK_B16);
            vcvt(low, a, full, PART_EVEN);
            vcvt(high, b, full, PART_EVEN);
            vmul(low, low, low, full, MODE_ZEROING);
            vmul(high, high, high, full, MODE_ZEROING);
            vadd(low, low, high, full, MODE_ZEROING);
            vcadd(tmp, low, full, MODE_ZEROING);
            vdup(other, tmp, full, POS_LOWEST, MODE_ZEROING);
            MaskReg select;
            vcmps_eq(select, row_ids, (int32_t)j, full);
            vsel(sums, other, sums, select);
        }
        vcadd(tmp, sums, pset_b32(PAT_VL4), MODE_ZEROING);
        vdup(variance, tmp, full, POS_LOWEST, MODE_ZEROING);
        vmuls(variance, variance, 1.f / 512.f, full, MODE_ZEROING);
        // Both the 1017 compressor and window KV use the checkpoint
        // RMSNorm epsilon. The HC Sinkhorn regularizer is independent.
        vadds(variance, variance, 1.e-20f, full, MODE_ZEROING);
        vector_f32 recip, inv, root, correction, error, scale;
        vdiv(recip, one, variance, full, MODE_ZEROING);
        vsqrt(root, recip, full, MODE_ZEROING);
        vmuls(tmp, variance, -.5f, full, MODE_ZEROING);
        vmul(tmp, tmp, root, full, MODE_ZEROING);
        vbr(scale, 1.5f);
        vmula(scale, tmp, root, full);
        vmul(inv, root, scale, full, MODE_ZEROING);
        vmuls(tmp, variance, -1.f, full, MODE_ZEROING);
        correction = one;
        vmula(correction, tmp, recip, full);
        vmuls(other, inv, -1.f, full, MODE_ZEROING);
        error = recip;
        vmula(error, other, inv, full);
        vmula(correction, variance, error, full);
        vmul(correction, correction, inv, full, MODE_ZEROING);
        vbr(scale, .5f);
        vmula(inv, correction, scale, full);
        MaskReg inf, zero;
        vcmps_eq(inf, (vector_u32 &)variance, 2139095040U, full);
        vcmps_eq(zero, (vector_u32 &)variance, 0U, full);
        vbr(other, 0.f);
        vsel(inv, other, inv, inf);
        vbr((vector_u32 &)other, 2139095040U);
        vsel(inv, other, inv, zero);
        for (uint16_t j = 0; j < 8; ++j) {
            vector_bf16 a, b;
            vector_f32 value, g;
            vlds(a, x, j * 64, UNPK_B16);
            vlds(b, weight, j * 64, UNPK_B16);
            vcvt(value, a, full, PART_EVEN);
            vcvt(g, b, full, PART_EVEN);
            vmul(value, value, inv, full, MODE_ZEROING);
            vmul(value, value, g, full, MODE_ZEROING);
            vcvt(a, value, full, ROUND_R, RS_DISABLE, PART_EVEN);
#ifdef POOL_LATENT
            vsts(a, (__ubuf__ bfloat16_t *)result, j * 64, PK_B32, full);
#else
            vcvt(value, a, full, PART_EVEN);
            if (j == 7) {
                auto lo = pset_b32(PAT_VL32);
                vector_f32 co, si, re, im, u, v, t, hi;
                vlds(co, c, 0, NORM);
                vlds(si, s, 0, NORM);
                vdintlv(re, im, value, value);
                vmul(u, re, co, lo, MODE_ZEROING);
                vmul(t, im, si, lo, MODE_ZEROING);
                vsub(u, u, t, lo, MODE_ZEROING);
                vmul(v, re, si, lo, MODE_ZEROING);
                vmul(t, im, co, lo, MODE_ZEROING);
                vadd(v, v, t, lo, MODE_ZEROING);
                vintlv(value, hi, u, v);
                vcvt(b, value, full, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(value, b, full, PART_EVEN);
            }
            QUANT_AND_MAP(value, result, j, j)
#endif
        }
#ifndef POOL_LATENT
        // Expand both biased exponent bytes directly into BF16 scale words.
        vector_u32 bytes0, bytes1, mask;
        vbr(mask, 255U);
        vand(bytes0, (vector_u32 &)packed_rows, mask, full, MODE_ZEROING);
        vshrs(bytes1, (vector_u32 &)packed_rows, (uint16_t)8, full, MODE_ZEROING);
        vshls(bytes0, bytes0, (uint16_t)7, full, MODE_ZEROING);
        vshls(bytes1, bytes1, (uint16_t)23, full, MODE_ZEROING);
        vor(bytes0, bytes0, bytes1, full, MODE_ZEROING);
        vsts(bytes0, (__ubuf__ uint32_t *)(result + 512), 0, NORM_B32, pset_b32(PAT_VL8));
#endif
    }
}
constexpr int Staged = 32768, Slot = Staged + 3328;
__aicore__ inline void preload(args_t args, int row_id) {
    to_ub(Staged + Gain, (bytes)arg<bfloat16_t>(args, 1), 1024);
    to_ub(Staged + Cos, (bytes)(arg<float>(args, 2) + row_id * 32), 128);
    to_ub(Staged + Sin, (bytes)(arg<float>(args, 3) + row_id * 32), 128);
    to_ub(Slot, (bytes)(arg<uint64_t>(args, 4) + row_id), 8);
}
template <bool Preloaded = false> __aicore__ inline void run(args_t args, int row_id) {
    if (row_id >= 8)
        return;
    int64_t slot;
    if constexpr (Preloaded) {
        order<PIPE_MTE2, PIPE_S>(3);
        slot = *((volatile __ubuf__ int64_t *)Slot);
    } else
        slot = (int64_t)ld_dev(arg<uint64_t>(args, 4) + row_id, 0);
    if (slot < 0)
        return;
    auto old = get_ctrl();
    set_ctrl(sbitset1(old, 60));
    to_ub(X, (bytes)(arg<bfloat16_t>(args, 0) + row_id * 512), 1024);
    if constexpr (!Preloaded) {
        to_ub(Gain, (bytes)arg<bfloat16_t>(args, 1), 1024);
        to_ub(Cos, (bytes)(arg<float>(args, 2) + row_id * 32), 128);
        to_ub(Sin, (bytes)(arg<float>(args, 3) + row_id * 32), 128);
    }
    order<PIPE_MTE2, PIPE_V>();
    constexpr int at = Preloaded ? Staged : 0;
    encode((__ubuf__ bfloat16_t *)X, (__ubuf__ bfloat16_t *)(at + Gain), (__ubuf__ float *)(at + Cos),
           (__ubuf__ float *)(at + Sin), (row)Packed);
    order<PIPE_V, PIPE_MTE3>();
    to_gm(arg(args, 5) + slot * 544, Packed, 1, 544, 544);
    pipe_barrier(PIPE_ALL);
    set_ctrl(old);
}
#endif
} // namespace fast::live_kv

#if !defined(POOL_LATENT) && !defined(STATIC_LAYER_FRAME)
extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
#ifdef __DAV_VEC__
    fast::live_kv::run(args, get_block_idx(args));
#endif
}
#endif
