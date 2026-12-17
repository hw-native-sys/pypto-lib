// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
// Included into fast::mesh after the row transport and HC fold.
// One AIV owns a 512- or 768-element part of one row. Retain its BF16
// collapse in UB. Exchange only the two FP32 partials per 256 columns.
constexpr int rms_g = 61440, rms_part = rms_g + P * 2, rms_bf = rms_part + 20 * 64;
constexpr int rms_code = rms_bf + P * 2, rms_y = rms_code + 3 * 128, rms_inv = rms_y + P;
static_assert(stats + 2048 < rms_g && rms_inv + 256 < 192 * 1024);

constexpr int rms_count = 23, rms_window = 11;

__aicore__ inline void finish_gate(int worker) {
    ffts_cross_core_sync(PIPE_MTE3, (12u << 8) | 1u);
    wait_flag_dev(PIPE_S, 12);
    if (worker >= 56)
        set_intra_block(PIPE_S, 5);
    order<PIPE_S, PIPE_MTE2>(4);
}

__aicore__ inline void map_row(__ubuf__ bfloat16_t *x, __ubuf__ bfloat16_t *gamma, __ubuf__ float *partial,
                               __ubuf__ bfloat16_t *out, row payload, __ubuf__ uint16_t *codes,
                               __ubuf__ float *inv, uint16_t tiles) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        auto first = pset_b32(PAT_VL1);
        vector_s32 row_ids, offset;
        vci(row_ids, 0, INC_ORDER);
        vshls(offset, row_ids, (uint16_t)4, all, MODE_ZEROING);
        MaskReg live;
        vcmps_lt(live, row_ids, 20, all);
        vector_f32 one, parts, v, lo, delta, tmp, origin, total, inverse, variance, blank;
        vbr(one, 1.f);
        vbr(parts, 20.f);
        vbr(blank, 1e10f);
        vsts(blank, inv, 16, NORM_B32, pset_b32(PAT_VL16));
        vgather2((vector_u32 &)v, (__ubuf__ uint32_t *)partial, (vector_u32 &)offset, live);
        vgather2((vector_u32 &)variance, (__ubuf__ uint32_t *)(partial + 1), (vector_u32 &)offset, live);
        vcmin(lo, v, live, MODE_ZEROING);
        vcadd(tmp, variance, live, MODE_ZEROING);
        vdup(origin, lo, all, POS_LOWEST, MODE_ZEROING);
        vsub(delta, v, origin, live, MODE_ZEROING);
        vmuls(variance, tmp, 1.f / (D * 4), first, MODE_ZEROING);
        vcadd(tmp, delta, live, MODE_ZEROING);
        vdup(total, tmp, all, POS_LOWEST, MODE_ZEROING);
        vmula(total, origin, parts, all);
        vadds(variance, variance, 1e-20f, first, MODE_ZEROING);
        vmuls(tmp, total, 1.f / D, all, MODE_ZEROING);
        vadds(tmp, tmp, 1e-20f, all, MODE_ZEROING);
        vdiv(variance, one, variance, first, MODE_ZEROING);
        vdiv(tmp, one, tmp, all, MODE_ZEROING);
        vsqrt(variance, variance, first, MODE_ZEROING);
        vsqrt(inverse, tmp, all, MODE_ZEROING);
        vsts(variance, inv, 0, ONEPT_B32, first);
        vector_s32 packed_rows;
        vbr(packed_rows, 0);
        for (uint16_t b = 0; b < tiles; b++) {
            for (uint16_t u = 0; u < 4; u++) {
                int i = b * 4 + u;
                vector_bf16 before, weight;
                vector_f32 value, w;
                vlds(before, x, i * 64, UNPK_B16);
                vlds(weight, gamma, i * 64, UNPK_B16);
                vcvt(value, before, all, PART_EVEN);
                vcvt(w, weight, all, PART_EVEN);
                vmul(value, value, inverse, all, MODE_ZEROING);
                vmul(value, value, w, all, MODE_ZEROING);
                vcvt(before, value, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vsts(before, out, i * 64, PK_B32, all);
                vcvt(value, before, all, PART_EVEN);
                QUANT_AND_MAP(value, payload, i, i)
            }
        }
        vsts((vector_u16 &)packed_rows, codes, 0, PK_B32, pset_b32(PAT_VL16));
    }
}

// The preceding exchange leaves its own collapsed row and gamma in
// this lane's UB. The global reduction still uses the original 20 tiles.
// Only the private scale layout differs from the external PyPTO ABI.
template <bool Store> __aicore__ inline void normalize_row(args_t a, int worker, int rows) {
    const int token = worker / 8, lane = worker % 8;
    if (token >= rows)
        return;
    const int strip = lane < 4 ? 3 * lane : 2 * lane + 4;
    const int blocks = lane < 4 ? 3 : 2;
    const int width = blocks * 256, start = token * D + strip * 256;
    auto ctrl = get_ctrl();
    set_ctrl(sbitset1(ctrl, 60));
    to_ub(rms_part, (bytes)(arg<float>(a, 1) + token * 20 * 16), 20 * 64);
    order<PIPE_MTE2, PIPE_V>();
    map_row((__ubuf__ bfloat16_t *)collapsed, (__ubuf__ bfloat16_t *)rms_g, (__ubuf__ float *)rms_part,
            (__ubuf__ bfloat16_t *)rms_bf, (row)rms_y, (__ubuf__ uint16_t *)rms_code,
            (__ubuf__ float *)rms_inv, blocks);
    order<PIPE_V, PIPE_MTE3>();
    if constexpr (Store)
        to_gm((bytes)(arg<bfloat16_t>(a, 3) + start), rms_bf, 1, width * 2, width * 2);
    to_gm(arg(a, 4) + start, rms_y, 1, width, width);
    to_gm(arg(a, 5) + start / 32, rms_code, 1, width / 32, width / 32);
    if (!lane)
        to_gm((bytes)(arg<float>(a, 6) + token), rms_inv, 1, 4, 4);
    if (worker == 1)
        to_gm((bytes)(arg<float>(a, 6) + rows), rms_inv + 64, 1, (16 - rows) * 4, (16 - rows) * 4);
    pipe_barrier(PIPE_ALL);
    set_ctrl(ctrl);
}
