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

namespace kimi_pair {
using Bytes = __gm__ uint8_t *;
using Words = __gm__ uint32_t *;
using Buffer = __ubuf__ uint8_t *;
using BF = bfloat16_t;

// Each worker owns four isolated cache lines. All operations reuse the
// same payload area. A new sender waits for the matching worker in the
// peer's next kernel, after *all* of the previous kernel's readers exit.
constexpr int Line = 128;
constexpr int Header = 64 * 4 * Line;

template <pipe_t A, pipe_t B> __aicore__ inline void order() {
    set_flag(A, B, EVENT_ID0);
    wait_flag(A, B, EVENT_ID0);
}

__aicore__ inline bool meet(Words local, Words remote, uint32_t epoch, int stage) {
    st_dev(epoch, remote, 0);
    dsb(DSB_DDR);
    uint64_t start = get_sys_cnt();
    while (ld_dev(local, 0) != epoch) {
        if (get_sys_cnt() - start > 500000000ULL) {
            st_dev(static_cast<uint32_t>(stage), local + (3 - stage) * (Line / 4), 0);
            dsb(DSB_DDR);
            return false;
        }
    }
    dsb(DSB_DDR);
    return true;
}

__aicore__ inline void read_rows(Buffer ub, Bytes x, int n, int bytes, int pitch) {
    copy_gm_to_ubuf_align_v2(ub, x, 0, n, bytes, 0, 0, false, 0, pitch, bytes);
}

__aicore__ inline void write_rows(Bytes y, Buffer ub, int n, int bytes, int pitch) {
    copy_ubuf_to_gm_align_v2(y, ub, 0, n, bytes, 0, pitch, bytes);
}


// A ticket is private to one worker. The caller may use another worker's
// incoming data only after a local grid barrier or a kernel boundary.
struct Window {
    Bytes self;
    Bytes peer;
    Words clock;
    Words target;
    uint32_t epoch;

    __aicore__ inline bool acquire(__gm__ uint64_t *ctx, int rank, int id) {
        self = reinterpret_cast<Bytes>(ctx[2 + rank]);
        peer = reinterpret_cast<Bytes>(ctx[3 - rank]);
        clock = reinterpret_cast<Words>(self + id * 4 * Line);
        target = reinterpret_cast<Words>(peer + id * 4 * Line);
        self += Header;
        peer += Header;
        if (ld_dev(clock + 3 * Line / 4, 0) != 0)
            return false;
        epoch = ld_dev(clock, 0) + 1;
        st_dev(epoch, clock, 0);
        dsb(DSB_DDR);
        if (!meet(clock + Line / 4, target + Line / 4, epoch, 1))
            return false;
        order<PIPE_S, PIPE_MTE2>();
        return true;
    }

    __aicore__ inline bool publish() {
        order<PIPE_MTE3, PIPE_S>();
        dsb(DSB_DDR);
        if (!meet(clock + Line / 2, target + Line / 2, epoch, 2))
            return false;
        order<PIPE_S, PIPE_MTE2>();
        return true;
    }
};
}  // namespace kimi_pair
