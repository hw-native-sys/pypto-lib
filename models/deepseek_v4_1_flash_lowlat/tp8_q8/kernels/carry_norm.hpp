// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#define MX_BF16_PEAK
// Forty AIV lanes handle 128 columns each. Each lane still writes
// complete contiguous scale pairs for all the live rows of a token block.

#define MX_UPWARD

#include "ocp.hpp"
namespace fast::norm {
#ifdef __DAV_VEC__
constexpr int Part = 128;
constexpr int D = 5120, Tiles = D / Part, Pitch = 20 * 16, Groups = Part / 64;
constexpr int Rows = 8;
constexpr int X = 0, G = 4096, Sq = 4608, Norm = 16384, Data = 20480, Scale = 22528;
__aicore__ inline void residual(__ubuf__ float *sums, __ubuf__ float *inv, uint16_t n) {
    __VEC_SCOPE__ {
        auto full = pset_b32(PAT_ALL);
        auto first = pset_b32(PAT_VL1);
        vector_s32 id, ix;
        vci(id, 0, INC_ORDER);
        vshls(ix, id, (uint16_t)4, full, MODE_ZEROING);
        MaskReg live;
        vcmps_lt(live, id, 20, full);
        vector_f32 one, blank;
        vbr(one, 1.f);
        vbr(blank, 1e10f);
        vsts(blank, inv, 0, NORM_B32, pset_b32(PAT_VL16));
        mem_bar(VST_VST);
        for (uint16_t row = 0; row < n; ++row) {
            vector_f32 tiles, total, variance;
            vgather2((vector_u32 &)tiles, (__ubuf__ uint32_t *)(sums + row * Pitch + 1), (vector_u32 &)ix,
                     live);
            vcadd(total, tiles, live, MODE_ZEROING);
            vmuls(variance, total, 1.f / (D * 4), first, MODE_ZEROING);
            vadds(variance, variance, 1e-20f, first, MODE_ZEROING);
            vdiv(variance, one, variance, first, MODE_ZEROING);
            vsqrt(variance, variance, first, MODE_ZEROING);
            vsts(variance, inv, row, ONEPT_B32, first);
        }
    }
}
template <bool Store>
__aicore__ inline void transform(__ubuf__ bfloat16_t *x, __ubuf__ bfloat16_t *g, __ubuf__ float *sums,
                                 __ubuf__ bfloat16_t *out, row data, __ubuf__ uint16_t *codes, uint16_t n) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        vector_s32 packed_rows, row_ids, offset;
        vbr(packed_rows, 0);
        vci(row_ids, 0, INC_ORDER);
        vshls(offset, row_ids, (uint16_t)4, all, MODE_ZEROING);
        MaskReg active;
        vcmps_lt(active, row_ids, 20, all);
        vector_f32 one, ntiles;
        vbr(one, 1.f);
        vbr(ntiles, 20.f);
#ifdef STACK_SHORT_RMS
        vector_f32 all_sums;
        vbr(all_sums, 1.f);
#endif
        for (uint16_t r = 0; r < n; ++r) {
            vector_f32 v, origin, delta, total, tmp, inverse;
            vgather2((vector_u32 &)v, (__ubuf__ uint32_t *)(sums + r * Pitch), (vector_u32 &)offset, active);
            vcmin(tmp, v, active, MODE_ZEROING);
            vdup(origin, tmp, all, POS_LOWEST, MODE_ZEROING);
            vsub(delta, v, origin, active, MODE_ZEROING);
            vcadd(tmp, delta, active, MODE_ZEROING);
            vdup(total, tmp, all, POS_LOWEST, MODE_ZEROING);
            vmula(total, origin, ntiles, all);
#ifdef STACK_SHORT_RMS
            // Keep each row's 20-tile reduction unchanged. Only the
            // elementwise reciprocal and square root run across rows.
            MaskReg here;
            vcmps_eq(here, row_ids, (int32_t)r, all);
            vsel(all_sums, total, all_sums, here);
        }
        vector_f32 whole;
        vmuls(whole, all_sums, 1.f / D, all, MODE_ZEROING);
        vadds(whole, whole, 1e-20f, all, MODE_ZEROING);
        vdiv(whole, one, whole, all, MODE_ZEROING);
        vsqrt(whole, whole, all, MODE_ZEROING);
        for (uint16_t r = 0; r < n; ++r) {
            vector_u32 idx;
            vector_f32 inverse;
            vbr(idx, uint32_t(r));
            vselr((vector_u32 &)inverse, (vector_u32 &)whole, idx);
#else
            vmuls(tmp, total, 1.f / D, all, MODE_ZEROING);
            vadds(tmp, tmp, 1e-20f, all, MODE_ZEROING);
            vdiv(tmp, one, tmp, all, MODE_ZEROING);
            vsqrt(inverse, tmp, all, MODE_ZEROING);
#endif
            for (uint16_t i = 0; i < Groups; ++i) {
                int pos = r * Part + i * 64;
                vector_bf16 b, w;
                vector_f32 value, gamma;
                vlds(b, x, pos, UNPK_B16);
                vlds(w, g, i * 64, UNPK_B16);
                vcvt(value, b, all, PART_EVEN);
                vcvt(gamma, w, all, PART_EVEN);
                vmul(value, value, inverse, all, MODE_ZEROING);
                vmul(value, value, gamma, all, MODE_ZEROING);
                vcvt(b, value, all, ROUND_R, RS_DISABLE, PART_EVEN);
                if constexpr (Store)
                    vsts(b, out, pos, PK_B32, all);
                vcvt(value, b, all, PART_EVEN);
                QUANT_AND_MAP(value, data, (r * Groups + i), (i * 16 + r))
            }
        }
        vsts((vector_u16 &)packed_rows, codes, 0, PK_B32, all);
    }
}
template <bool Store> __aicore__ inline void strip(args_t args, int id, int active) {
    int first = (id / Tiles) * Rows;
    if (first >= active)
        return;
    int n = active - first < Rows ? active - first : Rows;
    int col = id % Tiles;
    int start = first * D + col * Part;
    to_ub(Sq, (bytes)(arg<float>(args, 1) + first * Pitch), Pitch * n * 4);
    to_ub(G, (bytes)(arg<bfloat16_t>(args, 2) + col * Part), Part * 2);
    copy_gm_to_ubuf_align_v2((row)X, (bytes)(arg<bfloat16_t>(args, 0) + start), 0, n, Part * 2, 0, 0, false,
                             0, D * 2, Part * 2);
    order<PIPE_MTE2, PIPE_V>();
    transform<Store>((__ubuf__ bfloat16_t *)X, (__ubuf__ bfloat16_t *)G, (__ubuf__ float *)Sq,
                     (__ubuf__ bfloat16_t *)Norm, (row)Data, (__ubuf__ uint16_t *)Scale, n);
    order<PIPE_V, PIPE_MTE3>();
    if constexpr (Store)
        to_gm((bytes)(arg<bfloat16_t>(args, 3) + start), Norm, n, Part * 2, D * 2);
    to_gm(arg(args, 4) + start, Data, n, Part, D);
    copy_ubuf_to_gm_align_v2(arg(args, 5) + col * Groups * 32 + first * 2, (row)Scale, 0, Groups, n * 2, 0,
                             32, 32);
}
#endif
} // namespace fast::norm
extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
#ifdef __DAV_VEC__
    using namespace fast;
    using namespace fast::norm;
    int worker = get_block_idx(args);
    int n = (int)args[7];
    n = n > 8 ? 8 : n < 0 ? 0 : n;
    auto ctrl = get_ctrl();
    set_ctrl(sbitset1(ctrl, 60));
    if (worker == Tiles * ((8 + Rows - 1) / Rows)) {
        if (n)
            to_ub(Sq, (bytes)arg<float>(args, 1), Pitch * n * 4);
        order<PIPE_MTE2, PIPE_V>();
        residual((__ubuf__ float *)Sq, (__ubuf__ float *)Norm, n);
        order<PIPE_V, PIPE_MTE3>();
        to_gm((bytes)arg<float>(args, 6), Norm, 1, 64, 64);
    } else if (args[8])
        strip<true>(args, worker, n);
    else
        strip<false>(args, worker, n);
    pipe_barrier(PIPE_ALL);
    set_ctrl(ctrl);
#endif
}
