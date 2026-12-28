/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// The projection kernels that use this header retain their original DeepGEMM-Ascend notices.
#pragma once

#include <pto/pto-inst.hpp>

namespace index_query {
using namespace pto;

inline constexpr int kHeadsPerGroup = 16;

// Share a token's rotary coefficients across a contiguous group of heads. Each
// half-head produces two UE8M0 bytes and 32 bytes of packed E2M1 data.
template <int Rows = 1, int HeadsPerRow = kHeadsPerGroup>
__tf__ __aicore__ inline void quantize_query_heads(
    __ubuf__ bfloat16_t* src, __ubuf__ float* cosine, __ubuf__ float* sine,
    __ubuf__ uint8_t* dst, __ubuf__ int32_t* scales, uint16_t heads, bool dense) {
    __VEC_SCOPE__ {
        const auto full = pset_b32(PAT_ALL);
        uint32_t half_count = 32, input_count = 64;
        const auto lower = plt_b32(half_count, POST_UPDATE);
        const auto input_b16 = plt_b16(input_count, POST_UPDATE);
        MaskReg upper;
        pnot(upper, lower, full);
        RegTensor<float> cosv, sinv;
        if constexpr (Rows == 1) {
            vlds(cosv, cosine, 0, NORM);
            vlds(sinv, sine, 0, NORM);
        }
        for (uint16_t head = 0; head < heads; ++head) {
            // Dense panels can cover several tokens. Scatter into a
            // sixteen-head stripe so each 32-byte scale segment has one writer.
            const uint32_t row = Rows == 1 ? 0 : head / HeadsPerRow;
            const uint32_t local = Rows == 1 ? head : head % HeadsPerRow;
            if constexpr (Rows > 1) {
                vlds(cosv, cosine, row * 32, NORM);
                vlds(sinv, sine, row * 32, NORM);
            }
            #pragma unroll
            for (uint16_t segment = 0; segment < 2; ++segment) {
                RegTensor<bfloat16_t> bf, rounded, discard;
                RegTensor<float> values;
                vlds(bf, src, head * 128 + segment * 64, UNPK_B16);
                vcvt(values, bf, full, PART_EVEN);
                if (segment == 1) {
                    RegTensor<float> even, odd, a, b, real, imag, unused;
                    vdintlv(even, odd, values, values);
                    vmul(a, even, cosv, lower, MODE_ZEROING);
                    vmul(b, odd, sinv, lower, MODE_ZEROING);
                    vsub(real, a, b, lower, MODE_ZEROING);
                    vmul(a, even, sinv, lower, MODE_ZEROING);
                    vmul(b, odd, cosv, lower, MODE_ZEROING);
                    vadd(imag, a, b, lower, MODE_ZEROING);
                    vintlv(values, unused, real, imag);
                    vcvt(bf, values, full, ROUND_R, RS_DISABLE, PART_EVEN);
                    vcvt(values, bf, full, PART_EVEN);
                }
                RegTensor<float> magnitude, lo, hi, maximum, inverse;
                RegTensor<int32_t> exponent, bits, inverse_exponent, second;
                vabs(magnitude, values, full);
                vcmax(lo, magnitude, lower);
                vcmax(hi, magnitude, upper);
                vdup(lo, lo, full, POS_LOWEST, MODE_ZEROING);
                vdup(hi, hi, full, POS_LOWEST, MODE_ZEROING);
                vsel(maximum, lo, hi, lower);
                vmaxs(maximum, maximum, 7.052966104933725e-38f, full, MODE_ZEROING);
                vmuls(maximum, maximum, 1.0f / 6.0f, full, MODE_ZEROING);
                vadds(bits, reinterpret_cast<RegTensor<int32_t>&>(maximum), 8388607, full, MODE_ZEROING);
                vshrs(exponent, bits, 23, full, MODE_ZEROING);
                vdup(inverse_exponent, 254, full, MODE_ZEROING);
                vsub(inverse_exponent, inverse_exponent, exponent, full, MODE_ZEROING);
                vshls(reinterpret_cast<RegTensor<int32_t>&>(inverse), inverse_exponent, 23, full, MODE_ZEROING);
                vmul(values, values, inverse, full, MODE_ZEROING);
                vcvt(bf, values, full, ROUND_R, RS_DISABLE, PART_EVEN);
                vdintlv(rounded, discard, bf, bf);
                vector_f4e2m1x2 fp4;
                vcvt(fp4, rounded, input_b16, ROUND_R, PART_P0);
                vsts(reinterpret_cast<RegTensor<uint8_t>&>(fp4), dst, (row * kHeadsPerGroup + local) * 64 + segment * 32, PK4_B32, input_b16);
                // Dense has two scale planes; sparse keeps all four UE8M0 bytes of a head together.
                const uint32_t pair = dense ? ((segment * Rows + row) * (kHeadsPerGroup * 2) + local * 2)
                                            : head * 4 + segment * 2;
                vdup(second, exponent, full, POS_HIGHEST, MODE_ZEROING);
                vsts(exponent, scales, pair, ONEPT_B32, full);
                vsts(second, scales, pair + 1, ONEPT_B32, full);
            }
        }
    }
}

// The standalone Indexer and the mixed Decode task have different tensor layouts.
// Share the double-buffered pipeline while keeping their DMA addressing at the call sites.
template <class Load, class Store>
__aicore__ inline void publish(int tokens, int worker, int workers, bool dense, Load load, Store store) {
    // Own 16 heads per work item so that a dense scale write spans an entire 32-byte segment.
    constexpr int heads = kHeadsPerGroup, groups = 32 / heads;
    // Separate input and output credits let the next load overlap FP4 cast and writeback.
    __ubuf__ bfloat16_t inputs[2][heads * 128];
    __ubuf__ float cosines[2][64], sines[2][64];
    __ubuf__ uint8_t payloads[2][heads * 64], scale_bytes[2][64];
    __ubuf__ int32_t exponents[64];
    for (int slot = 0; slot < 2; ++slot) {
        set_flag(PIPE_V, PIPE_MTE2, event_t(slot));
        set_flag(PIPE_MTE3, PIPE_V, event_t(slot));
    }
    int iteration = 0;
    for (int work = worker; work < tokens * groups; work += workers) {
        const int slot = iteration++ & 1;
        event_t ready = event_t(slot);
        auto src = inputs[slot];
        auto cosine = cosines[slot];
        auto sine = sines[slot];
        auto packed = payloads[slot];
        auto codes = scale_bytes[slot];
        wait_flag(PIPE_V, PIPE_MTE2, ready);
        const int token = work / groups, head = work % groups * heads;
        load(token, head, src, cosine, sine);
        set_flag(PIPE_MTE2, PIPE_V, ready);
        wait_flag(PIPE_MTE2, PIPE_V, ready);
        wait_flag(PIPE_MTE3, PIPE_V, ready);
        quantize_query_heads(src, cosine, sine, packed, exponents, heads, dense);
        set_flag(PIPE_V, PIPE_MTE2, ready);
        Tile<TileType::Vec, int32_t, 1, 64> exp;
        Tile<TileType::Vec, uint8_t, 1, 64> bytes;
        TASSIGN(exp, reinterpret_cast<uintptr_t>(exponents));
        TASSIGN(bytes, reinterpret_cast<uintptr_t>(codes));
        TCVT(bytes, exp, RoundMode::CAST_RINT);
        set_flag(PIPE_V, PIPE_MTE3, ready);
        wait_flag(PIPE_V, PIPE_MTE3, ready);
        const int row = token * 32 + head;
        store(row, packed, codes);
        set_flag(PIPE_MTE3, PIPE_V, ready);
    }
    for (int slot = 0; slot < 2; ++slot) {
        wait_flag(PIPE_V, PIPE_MTE2, event_t(slot));
        wait_flag(PIPE_MTE3, PIPE_V, event_t(slot));
    }
}
}  // namespace index_query
