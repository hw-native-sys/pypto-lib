// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include <cstdint>
#include "shape.hpp"

namespace kimi_activation {
using BF = bfloat16_t;
#ifdef __DAV_VEC__

constexpr int Columns = 256;
constexpr int Rows = 32;
constexpr int TileSlots = Columns * Rows;
static_assert(Columns % 128 == 0);
constexpr int Pitch = 3 * TileSlots;
static_assert(Pitch * sizeof(BF) * 2 <= 192 * 1024);

// K3.1 SiTU uses a bounded tanh on both gate and up and a sigmoid
// on the original gate. The split MC2 operators round each branch.
// All supported widths are multiples of 128, including the last tile.
// Count pairs of 64-element vectors so the unrolled loop has no tail.
template <bool Split = true, int Gap = TileSlots, int Result = 2 * TileSlots>
__aicore__ inline void activate(__ubuf__ BF *src, uint16_t pairs) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        vector_f32 one;
        vbr(one, 1.f);
#pragma unroll 2
        for (uint16_t i = 0; i < static_cast<uint16_t>(pairs * 2); ++i) {
            vector_bf16 a, b, packed;
            vector_f32 gate, up, g, u, exp_g, exp_u, denom_g, denom_u, sigmoid;
            vlds(a, src, i * 64, UNPK_B16);
            vlds(b, src, Gap + i * 64, UNPK_B16);
            vcvt(gate, a, all, PART_EVEN);
            vcvt(up, b, all, PART_EVEN);
            if constexpr (kimi_moe::Flash) {
                // K3.2 Flash uses SiLU(gate) * up with a single BF16 rounding.
                vmuls(sigmoid, gate, -1.f, all, MODE_ZEROING);
                vexp(sigmoid, sigmoid, all, MODE_ZEROING);
                vadds(sigmoid, sigmoid, 1.f, all, MODE_ZEROING);
                vdiv(g, gate, sigmoid, all, MODE_ZEROING);
                vmuls(u, up, 1.f, all, MODE_ZEROING);
            } else if constexpr (Split) {
                vector_f32 four, cap;
                vbr(four, 4.f);
                vbr(cap, 25.f);
                vmuls(denom_g, gate, -0.5f, all, MODE_ZEROING);
                vmuls(denom_u, up, -0.08f, all, MODE_ZEROING);
                vmuls(sigmoid, gate, -1.f, all, MODE_ZEROING);
                vexp(denom_g, denom_g, all, MODE_ZEROING);
                vexp(denom_u, denom_u, all, MODE_ZEROING);
                vexp(sigmoid, sigmoid, all, MODE_ZEROING);
                vadds(denom_g, denom_g, 1.f, all, MODE_ZEROING);
                vadds(denom_u, denom_u, 1.f, all, MODE_ZEROING);
                vadds(sigmoid, sigmoid, 1.f, all, MODE_ZEROING);
                vdiv(g, four, denom_g, all, MODE_ZEROING);
                vdiv(u, cap, denom_u, all, MODE_ZEROING);
                vmuls(g, g, 2.f, all, MODE_ZEROING);
                vmuls(u, u, 2.f, all, MODE_ZEROING);
                vadds(g, g, -4.f, all, MODE_ZEROING);
                vadds(u, u, -25.f, all, MODE_ZEROING);
                vdiv(g, g, sigmoid, all, MODE_ZEROING);
                vcvt(a, g, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(b, u, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(g, a, all, PART_EVEN);
                vcvt(u, b, all, PART_EVEN);
            } else {
                vmuls(g, gate, 0.25f, all, MODE_ZEROING);
                vmuls(u, up, 0.04f, all, MODE_ZEROING);
                vmins(g, g, 8.8f, all, MODE_ZEROING);
                vmaxs(g, g, -8.8f, all, MODE_ZEROING);
                vmins(u, u, 8.8f, all, MODE_ZEROING);
                vmaxs(u, u, -8.8f, all, MODE_ZEROING);
                vmuls(g, g, 2.f, all, MODE_ZEROING);
                vmuls(u, u, 2.f, all, MODE_ZEROING);
                vmuls(gate, gate, -1.f, all, MODE_ZEROING);
                vexp(exp_g, g, all, MODE_ZEROING);
                vexp(exp_u, u, all, MODE_ZEROING);
                vexp(sigmoid, gate, all, MODE_ZEROING);
                vadd(denom_g, exp_g, one, all, MODE_ZEROING);
                vadd(denom_u, exp_u, one, all, MODE_ZEROING);
                vadd(sigmoid, sigmoid, one, all, MODE_ZEROING);
                vsub(g, exp_g, one, all, MODE_ZEROING);
                vsub(u, exp_u, one, all, MODE_ZEROING);
                vdiv(g, g, denom_g, all, MODE_ZEROING);
                vdiv(u, u, denom_u, all, MODE_ZEROING);
                vdiv(sigmoid, one, sigmoid, all, MODE_ZEROING);
                vmuls(g, g, 4.f, all, MODE_ZEROING);
                vmuls(u, u, 25.f, all, MODE_ZEROING);
                vmul(g, g, sigmoid, all, MODE_ZEROING);
            }
            vmul(g, g, u, all, MODE_ZEROING);
            vcvt(packed, g, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(packed, src, Result + i * 64, PK_B32, all);
        }
    }
}
#endif
} // namespace kimi_activation
