// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once

#include <pto/pto-inst.hpp>

#if defined(__DAV_VEC__)
namespace dsv41::mk2 {
using namespace pto;

constexpr int NzK = 128;
constexpr int NzPanel = 32;
constexpr int NzFractalRows = 16;
constexpr int NzHalfBytes = 256;
constexpr int NzLutUb = 192 * 1024 - NzHalfBytes;
using NzLut = Tile<TileType::Vec, uint8_t, 1, NzHalfBytes>;
constexpr int W13LutStart = NzLutUb - NzHalfBytes;

template <bool Dual = false>
__tf__ __aicore__ inline void init_nz_lut(typename NzLut::TileDType __out__ arg)
{
    auto* ub = (__ubuf__ uint8_t*)__cce_get_tile_ptr(arg);
    __VEC_SCOPE__ {
        const MaskReg mask = pset_b8(PAT_ALL);
        RegTensor<uint8_t> table;
        buildFp4E2M1ToE4M3Lut(table, mask);
        vsts(table, ub, 0, NORM_B8, mask);
        if constexpr (Dual) {
            RegTensor<uint8_t> lane, high_index, high;
            vci((RegTensor<int8_t>&)lane, static_cast<int8_t>(0), INC_ORDER);
            vshrs(high_index, lane, static_cast<uint16_t>(4), mask, MODE_ZEROING);
            vselr(high, table, high_index);
            vsts(high, ub - NzHalfBytes, 0, NORM_B8, mask);
        }
    }
}

template <int K, int N, int Unroll, typename Output, typename Input, bool Dual = false>
__tf__ __aicore__ inline void expand_nz_fp4(typename Output::TileDType __out__ out_arg,
                                           typename Input::TileDType __in__ in_arg,
                                           typename NzLut::TileDType __in__ lut_arg)
{
    static_assert(K % NzK == 0);
    static_assert(N % NzPanel == 0);
    static_assert(NzK % (Unroll * NzFractalRows) == 0);
    constexpr int Fractals = NzK / NzFractalRows;
    constexpr int OutputPitch = (K + 1) * NzPanel;
    auto* dst = (__ubuf__ uint8_t*)__cce_get_tile_ptr(out_arg);
    auto* src = (__ubuf__ uint8_t*)__cce_get_tile_ptr(in_arg);
    auto* lut = (__ubuf__ uint8_t*)__cce_get_tile_ptr(lut_arg);
    __VEC_SCOPE__ {
        const MaskReg mask = pset_b8(PAT_ALL);
        RegTensor<uint8_t> table, high_table;
        vlds(table, lut, 0, NORM);
        if constexpr (Dual) vlds(high_table, lut - NzHalfBytes, 0, NORM);
        for (uint16_t phase = 0; phase < K / NzK; ++phase) {
            for (uint16_t panel = 0; panel < N / NzPanel; ++panel) {
                const uint32_t src_base = (phase * N / NzPanel + panel) * Fractals * NzHalfBytes;
                const uint32_t dst_base = panel * OutputPitch + phase * NzK * NzPanel;
                for (uint16_t group = 0; group < Fractals / Unroll; ++group) {
                    constexpr uint16_t LoadAhead = Dual && K == 128 &&
                        (N == 256 || N == 320 || (N == 160 && Unroll == 4)) ? 2 : 1;
#pragma unroll
                    for (uint16_t u = 0; u < Unroll; u += LoadAhead) {
                        RegTensor<uint8_t> packed[LoadAhead];
#pragma unroll
                        for (uint16_t i = 0; i < LoadAhead; ++i) {
                            const uint32_t offset = (group * Unroll + u + i) * NzHalfBytes;
                            vlds(packed[i], src, src_base + offset, NORM);
                        }
#pragma unroll
                        for (uint16_t i = 0; i < LoadAhead; ++i) {
                            RegTensor<uint8_t> high_index, first, second;
                            const uint32_t offset = (group * Unroll + u + i) * NzHalfBytes;
                            vselr(first, table, packed[i]);
                            if constexpr (Dual) {
                                vselr(second, high_table, packed[i]);
                            } else {
                                vshrs(high_index, packed[i], static_cast<uint16_t>(4), mask, MODE_ZEROING);
                                vselr(second, table, high_index);
                            }
                            vsts(first, dst, dst_base + 2 * offset, NORM_B8, mask);
                            vsts(second, dst, dst_base + 2 * offset + NzHalfBytes, NORM_B8, mask);
                        }
                    }
                }
            }
        }
    }
}
}  // namespace dsv41::mk2
#endif
