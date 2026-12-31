// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include "contracts/scatter.hpp"

namespace moe_workspace {
namespace shape = lowlat::moe::hybrid;

// All offsets are relative to the 512-byte aligned workspace except for
// the existing raw mix/weight bindings. The two phases reuse the low end.
constexpr int Masks = 780288;
constexpr int Y4 = Masks + 512;
constexpr int YScale = Y4 + shape::Relay::Pitch * 160;
constexpr int Plan = YScale + shape::Rows * 10;
constexpr int ScratchEnd = Plan + sizeof(shape::Plan);
static_assert(Plan % 64 == 0 && sizeof(shape::Plan) == 192);
static_assert(shape::Rows == 768 && ScratchEnd + 511 <= 1249792);
constexpr int Lut = 1256448;
constexpr int Schedule = Lut + 1536;
constexpr int Packet = Schedule + sizeof(shape::RankSchedule);
constexpr int PacketBytes = 640, Select = 512, Compact = 576;
constexpr int WorkspaceBytes = Packet + 40 * PacketBytes + 512;
static_assert(sizeof(shape::RankSchedule) == 49152 && WorkspaceBytes == 1333248);

#ifdef __CCE_AICORE__
#define MOE_SCALAR_INLINE __aicore__ inline
#else
#define MOE_SCALAR_INLINE inline
#endif

// Signed radix-8 digits in units of 1/512. Both E4M3FN NaNs map to zero.
// Preserve the checkpoint table's signed zeros and tie choices.
MOE_SCALAR_INLINE uint64_t digits(unsigned raw) {
    const unsigned mag = raw & 127;
    if (mag == 127) return 0;
    const int exp = mag >> 3;
    int units = exp ? (8 + (mag & 7)) << (exp - 1) : mag;
    uint64_t codes = 0;
    for (int c = 0; c < 6; ++c) {
        int d = c == 5 ? units : ((units + 3) & 7) - 3;
        if (d == 4 && (c == 4 ? units == 44 : units > 32)) d = -4;
        if (c == 4 && (units == 40 || units == 56)) d = 8;
        units = (units - d) >> 3;
        const int abs_d = d < 0 ? -d : d;
        const int code = abs_d <= 4 ? abs_d : (abs_d == 6 ? 5 : 6);
        codes |= uint64_t(code | ((d < 0) ^ (raw >= 128) ? 8 : 0)) << (8 * c);
    }
    return codes;
}
#undef MOE_SCALAR_INLINE
} // namespace moe_workspace
