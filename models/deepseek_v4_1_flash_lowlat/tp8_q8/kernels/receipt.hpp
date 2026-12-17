// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include "core.hpp"

namespace fast {
#ifdef __DAV_VEC__
using words = __gm__ uint32_t *;
// Tag every aligned 64-bit value with the same positive, increasing state
// position. The host checks every value. It never infers visibility of all
// eight token IDs from observing just one notification on a separate line.
__aicore__ inline void publish_tokens(words dst, words src, uint32_t count, uint32_t pos) {
    const uint64_t tag = uint64_t(pos) << 32;
    auto slot = (__gm__ uint64_t *)dst;
#pragma unroll
    for (int j = 0; j < 8; ++j)
        st_dev(tag | uint64_t(ld_dev(src + j, 0)), slot + j, 0);
    st_dev(tag | uint64_t(count), slot + 8, 0);
    dsb(DSB_DDR);
}
#endif
} // namespace fast
