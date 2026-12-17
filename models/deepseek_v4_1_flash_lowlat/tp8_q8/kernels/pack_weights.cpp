// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#include "core.hpp"

namespace fast::pack {
#ifdef __DAV_VEC__
// Each register covers 32 K by 16 N packed values. Pull one 8-byte strip
// from each K row, then pair columns n and n+8 for direct expansion into L0B.
template <bool down> __aicore__ inline void tile_group(row src, row dst, int part) {
    __VEC_SCOPE__ {
        auto p8 = pset_b8(PAT_ALL);
        auto p16 = pset_b16(PAT_ALL);
        vector_u16 index, within, mask;
        vci((vector_s16 &)index, (int16_t)0, INC_ORDER);
        vdup(mask, (uint16_t)3, p16, MODE_ZEROING);
        vand(within, index, mask, p16, MODE_ZEROING);
        vshrs(index, index, (uint16_t)2, p16, MODE_ZEROING);
        vshls(index, index, (uint16_t)(down ? 6 : 5), p16, MODE_ZEROING);
        vadd(index, index, within, p16, MODE_ZEROING);
        vector_u8 lane, a, b, col, col8, lowMask, highMask;
        vci((vector_s8 &)lane, (int8_t)0, INC_ORDER);
        vshrs(a, lane, (uint16_t)6, p8, MODE_ZEROING);
        vshls(b, lane, (uint16_t)3, p8, MODE_ZEROING);
        vor(col, b, a, p8, MODE_ZEROING);
        vadds(col8, col, (uint8_t)4, p8, MODE_ZEROING);
        vdup(lowMask, (uint8_t)15, p8, MODE_ZEROING);
        vdup(highMask, (uint8_t)240, p8, MODE_ZEROING);
        MaskReg upper;
        vshls(b, lane, (uint16_t)2, p8, MODE_ZEROING);
        vcmps_lt(upper, (vector_s8 &)b, (int8_t)0, p8);
        constexpr int Rows = down ? 10 : 4, Cols = down ? 10 : 8, Count = down ? 1 : 8;
        for (uint16_t chunk = 0; chunk < Count; ++chunk) {
            for (uint16_t k = 0; k < Rows; ++k) {
                for (uint16_t j = 0; j < Cols; ++j) {
                    int strip = part * 10 + j;
                    int base = down ? ((strip / 16 * 320 + k * 32) * 128 + strip % 16 * 8)
                                    : (chunk * 8192 + k * 2048 + j * 8);
                    int out = chunk * 8192 + (k * Cols + j) * 256;
                    vector_u16 data;
                    vgather2(data, (__ubuf__ uint16_t *)(src + base), index, p16);
                    vector_u8 l, h, e0, e1, o0, o1, y;
                    vselr(l, (vector_u8 &)data, col);
                    vselr(h, (vector_u8 &)data, col8);
                    vand(e0, l, lowMask, p8, MODE_ZEROING);
                    vshls(e1, h, (uint16_t)4, p8, MODE_ZEROING);
                    vor(e0, e0, e1, p8, MODE_ZEROING);
                    vshrs(o0, l, (uint16_t)4, p8, MODE_ZEROING);
                    vand(o1, h, highMask, p8, MODE_ZEROING);
                    vor(o0, o0, o1, p8, MODE_ZEROING);
                    vsel(y, o0, e0, upper);
                    vsts(y, dst, out, NORM_B8, p8);
                }
            }
        }
    }
}
__aicore__ inline void convert13(bytes x, bytes y, int e, int id) {
    // One block consumes 8 K packets, i.e. 1/25 of an expert.
    for (int i = id; i < 25 * e; i += 64) {
        if (i % 25 >= 20) {
            // Own the two halves of one tail strip together, including its
            // padding. The sources and destinations are the same two disjoint
            // 32 KiB intervals; no other worker will visit either interval.
            constexpr int half = 32768, side = 5 * half;
            int64_t at = (int64_t)(i / 25 * 25 + 20) * 65536 + (i % 5) * half;
            to_ub(0, x + at, half);
            to_ub(half, x + at + side, half);
            order<PIPE_MTE2, PIPE_V>();
            tile_group<false>((row)0, (row)65536, 0);
            order<PIPE_V, PIPE_MTE3>();
            for (int k = 0; k < 8; ++k) {
                auto src = (row)(uint64_t)(65536 + (k % 2) * half + (k / 2) * 8192);
                auto dest = y + at + k * 4096;
                copy_ubuf_to_gm_align_v2(dest, src, 0, 8, 512, 0, 512, 1024);
                copy_ubuf_to_gm_align_v2(dest + side, src + 512, 0, 8, 512, 0, 512, 1024);
            }
            order<PIPE_MTE3, PIPE_MTE2>();
            continue;
        }
        // The two input ranges are also the two in-place destinations.
        // Each has four 8 KiB strips. Interleave their strips before
        // decode so each sibling can send two complete K256 panels.
        constexpr int Half = 32768, Side = 5 * Half, Sub = Half / 4;
        const int64_t at = (int64_t)(i / 5) * 2 * Side + (i % 5) * Half;
        to_ub(0, x + at, Half);
        to_ub(Half, x + at + Side, Half);
        order<PIPE_MTE2, PIPE_V>();
        tile_group<false>((row)0, (row)65536, 0);
        order<PIPE_V, PIPE_MTE3>();
#pragma unroll
        for (int lane = 0; lane < 2; ++lane) {
            const int input = 65536 + lane * 2 * Sub;
            auto output = y + at + lane * Side;
            to_gm(output, input, 2, Sub, 2 * Sub);
            to_gm(output + Sub, input + Half, 2, Sub, 2 * Sub);
        }
        order<PIPE_MTE3, PIPE_MTE2>();
    }
}
__aicore__ inline void convert2(bytes x, bytes y, int e, int id) {
    // LCM(256,160) = 1280. Read five old panels before replacing any of
    // them. Eight disjoint 160-column panels exactly cover the same bytes.
    for (int i = id; i < 4 * e; i += 64) {
        auto off = (int64_t)i * 204800;
        to_ub(0, x + off, 204800);
        order<PIPE_MTE2, PIPE_V>();
        for (int part = 0; part < 8; part++) {
            tile_group<true>((row)0, (row)204800, part);
            order<PIPE_V, PIPE_MTE3>();
            to_gm(y + off + part * 25600, 204800, 1, 25600, 25600);
            order<PIPE_MTE3, PIPE_V>();
        }
        order<PIPE_V, PIPE_MTE2>();
    }
}
#endif
} // namespace fast::pack

extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
#ifdef __DAV_VEC__
    using namespace fast;
    int lane = get_block_idx(args);
    int n = (int)args[2];
    auto w13 = arg(args, 0);
    auto w2 = arg(args, 1);
    pack::convert13(w13, w13, n, lane);
    pipe_barrier(PIPE_ALL);
    pack::convert2(w2, w2, n, lane);
    pipe_barrier(PIPE_ALL);
#endif
}
