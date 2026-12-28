// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include "activation.hpp"
#include "window.hpp"

namespace kimi_moe {
#ifdef __DAV_VEC__
using namespace kimi_pair;

// Round after SiTU and form two independent group-32 scales per register.
// Store a compact row of exponent bytes alongside the E4M3 payload.
template <int K, bool AfterActivation = false>
__aicore__ inline void pack(__ubuf__ BF *src, Buffer dst, __ubuf__ uint16_t *codes, uint16_t rows = 1) {
    static_assert(K % 128 == 0);
    uint16_t pairs = rows * (K / 64);
    __VEC_SCOPE__ {
        // The compiler can combine SiTU and packing into one vector function.
        // Finish the BF16 stores before reading the activation from UB.
        if constexpr (AfterActivation)
            mem_bar(VST_VLD);
        auto all = pset_b32(PAT_ALL);
        auto first = pset_b32(PAT_VL32);
        vector_bool second;
        pnot(second, first, all);
#pragma unroll 4
        for (uint16_t j = 0; j < pairs; ++j) {
            vector_bf16 raw;
            vector_f32 value, magnitude, low, high;
            vlds(raw, src, j * 64, UNPK_B16);
            vcvt(value, raw, all, PART_EVEN);
            vabs(magnitude, value, all, MODE_ZEROING);
            vcmax(low, magnitude, first, MODE_ZEROING);
            vcmax(high, magnitude, second, MODE_ZEROING);
            vector_s32 lo, hi, a, b, scale, inverse;
            vshrs(lo, (vector_s32 &)low, (uint16_t)23, all, MODE_ZEROING);
            vshrs(hi, (vector_s32 &)high, (uint16_t)23, all, MODE_ZEROING);
            vmaxs(lo, lo, 8, all, MODE_ZEROING);
            vmaxs(hi, hi, 8, all, MODE_ZEROING);
            vadds(lo, lo, -8, all, MODE_ZEROING);
            vadds(hi, hi, -8, all, MODE_ZEROING);
            vdup(a, lo, all, POS_LOWEST, MODE_ZEROING);
            vdup(b, hi, all, POS_LOWEST, MODE_ZEROING);
            vsel(scale, a, b, first);
            vbr(inverse, 254);
            vsub(inverse, inverse, scale, all, MODE_ZEROING);
            vshls(inverse, inverse, (uint16_t)23, all, MODE_ZEROING);
            vmul(value, value, (vector_f32 &)inverse, all, MODE_ZEROING);
            vmins(value, value, 448.f, all, MODE_ZEROING);
            vmaxs(value, value, -448.f, all, MODE_ZEROING);
            vector_f8e4m3 q;
            vcvt(q, value, all, ROUND_R, RS_ENABLE, PART_P0);
            vsts((vector_u8 &)q, dst, j * 64, PK4_B32, all);
            vshls(b, b, (uint16_t)8, all, MODE_ZEROING);
            vor(a, a, b, all, MODE_ZEROING);
            // One halfword holds the two E8M0 scales in channel order.
            vsts((vector_u16 &)a, codes, j, ONEPT_B16, pset_b16(PAT_VL1));
        }
    }
}

template <int K, bool Activate, bool Split = true, bool MX = true>
__aicore__ inline void quantize(__gm__ BF *src, Bytes dst, Bytes scales, int rows, int worker, int step) {
    constexpr int Region = 81920;
    constexpr int Gap = kimi_activation::TileSlots;
    static_assert(K % 128 == 0);
    for (int row = worker; row < rows; row += step) {
        int bank = (row / step) & 1;
        auto ev = static_cast<event_t>(bank);
        auto input = reinterpret_cast<__ubuf__ BF *>(bank * Region);
        auto output = reinterpret_cast<Buffer>(bank * Region + 49152);
        auto codes = reinterpret_cast<__ubuf__ uint16_t *>(output + K);
        if (row >= 2 * step)
            wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
        if constexpr (Activate) {
            read_rows((Buffer)input, (Bytes)(src + row * 2 * K), 1, 2 * K, 0);
            read_rows((Buffer)(input + Gap), (Bytes)(src + row * 2 * K + K), 1, 2 * K, 0);
        } else {
            read_rows((Buffer)input, (Bytes)(src + row * K), 1, 2 * K, 0);
        }
        set_flag(PIPE_MTE2, PIPE_V, ev);
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        if constexpr (Activate) {
            kimi_activation::activate<Split>(input, K / 128);
            if constexpr (MX)
                pack<K, true>(input + 2 * Gap, output, codes);
        } else {
            pack<K>(input, output, codes);
        }
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        if constexpr (MX) {
            write_rows(dst + row * K, output, 1, K, 0);
            write_rows(scales + row * K / 32, (Buffer)codes, 1, K / 32, 0);
        } else {
            static_assert(Activate);
            write_rows(dst + row * K * 2, (Buffer)(input + 2 * Gap), 1, K * 2, 0);
        }
        if (row + 2 * step < rows)
            set_flag(PIPE_MTE3, PIPE_MTE2, ev);
    }
}
#endif
} // namespace kimi_moe
