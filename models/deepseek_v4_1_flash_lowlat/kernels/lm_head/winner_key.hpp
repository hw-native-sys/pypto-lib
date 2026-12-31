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

namespace head_vote {
constexpr uint32_t Valid = 0x80000000u;

// Ordered FP32 magnitude in the high word, smaller token first on ties.
// Both signed zeros have the same score. The low word omits the ready bit.
#ifdef __CCE_AICORE__
__aicore__
#endif
inline constexpr uint64_t greedy_key(uint64_t pair) {
    uint32_t bits = static_cast<uint32_t>(pair >> 32);
    if (bits == 0x80000000u)
        bits = 0;
    const uint32_t flip = (0u - (bits >> 31)) | 0x80000000u;
    return (static_cast<uint64_t>(bits ^ flip) << 32) | (~static_cast<uint32_t>(pair) & ~Valid);
}
} // namespace head_vote
