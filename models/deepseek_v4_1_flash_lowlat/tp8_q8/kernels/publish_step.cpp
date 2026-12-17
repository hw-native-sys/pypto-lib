// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// One local writer, one 128-byte line per sending rank, outside all PyPTO
// payloads. Wait for every rank to retire its cross-rank signals before
// the *next* autoregressive step can send any new notifications.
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
extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
#ifdef __DAV_VEC__
    using namespace fast;
    constexpr int context = 4;
    auto ctx = (__gm__ uint64_t *)args[context];
    int me = (int)args[context + 1], world = (int)args[context + 2];
    uint32_t epoch = (uint32_t)args[context + 3];
    uint64_t first = (uint64_t)args[context + 4];
    auto own = (__gm__ uint32_t *)(ctx[2 + me] + first);
    constexpr uint32_t error = 0x80000000u;
    epoch &= ~error;
    to_ub(0, (bytes)(own + 512), 256);
    order<PIPE_MTE2, PIPE_V>();
    __VEC_SCOPE__ {
        vector_u32 words, any;
        auto all = pset_b32(PAT_ALL);
        auto head = pset_b32(PAT_VL1);
        vlds(words, (__ubuf__ uint32_t *)0, 0, NORM);
        vcmax(any, words, all, MODE_ZEROING);
        vsts(any, (__ubuf__ uint32_t *)256, 0, ONEPT_B32, head);
    }
    order<PIPE_V, PIPE_S>();
    bool invalid = *((volatile __ubuf__ uint32_t *)256) != 0;
    auto report = epoch | (invalid ? error : 0u);
    for (int peer = 0; peer < world; ++peer) {
        auto dst = (__gm__ uint32_t *)(ctx[2 + peer] + first);
        st_dev(report, dst + 32 * me, 0);
    }
    dsb(DSB_DDR);
    auto start = get_sys_cnt();
    for (int src = 0; src < world; ++src) {
        uint32_t received;
        while (((received = ld_dev(own + 32 * src, 0)) & ~error) != epoch) {
            if (get_sys_cnt() - start > 10000000UL) {
                // Sticky failure for host-side validation after timing.
                st_dev(epoch, own + 1023, 0);
                st_dev(0u, arg<uint32_t>(args, 1), 0);
                dsb(DSB_DDR);
                return;
            }
        }
        invalid = invalid || (received & error);
    }
    if (invalid) {
        st_dev(error | epoch, own + 1023, 0);
        dsb(DSB_DDR);
    }
    if (!me) {
        auto box = (words)args[context + 5];
        auto count = ld_dev(arg<uint32_t>(args, 1), 0);
        if (invalid)
            count = 0;
        auto position = ld_dev(arg<uint32_t>(args, 3) + 2, 0);
        publish_tokens(box + 32 * (epoch - 1), arg<uint32_t>(args, 2), count, position);
    }
    pipe_barrier(PIPE_ALL);
#endif
}
