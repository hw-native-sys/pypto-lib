// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Compare the live state of each worker to the same chunk on its previous
// rank. The ring covers every rank. No reduction, hashing or FP arithmetic
// is used for equality. An error is sticky until the host clears the group.
#include "core.hpp"
namespace fast::replica {
#ifdef __DAV_VEC__
constexpr int Slice = 18432;
constexpr int Mine = 0, Other = Slice, Flag = 2 * Slice;
constexpr int Workers = 64;
constexpr int Region = Workers * Slice + 4096;
using u32 = __gm__ uint32_t *;

__aicore__ inline void clear_small(int base) {
    auto start = (__ubuf__ uint32_t *)(uint64_t)base;
    __VEC_SCOPE__ {
        vector_u32 zero;
        vbr(zero, 0u);
        auto all = pset_b32(PAT_ALL);
        for (uint16_t j = 0; j < 3; ++j)
            vsts(zero, start, j * 64, NORM_B32, all);
    }
}

__aicore__ inline void compare(uint16_t tiles) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        auto head = pset_b32(PAT_VL1);
        vector_f32 error, one, any;
        vbr(error, 0.f);
        vbr(one, 1.f);
        for (uint16_t i = 0; i < tiles; ++i) {
            vector_u32 a, b;
            MaskReg match;
            vlds(a, (__ubuf__ uint32_t *)Mine, i * 64, NORM);
            vlds(b, (__ubuf__ uint32_t *)Other, i * 64, NORM);
            vcmp_eq(match, a, b, all);
            vsel(error, error, one, match);
        }
        vcmax(any, error, all, MODE_ZEROING);
        vsts(any, (__ubuf__ float *)Flag, 0, ONEPT_B32, head);
    }
}

__aicore__ inline void run(args_t args) {
    const int i = get_block_idx(args);
    constexpr int Context = 19;
    auto ctx = (__gm__ uint64_t *)args[Context];
    const int rank = args[Context + 1], world = args[Context + 2];
    const uint64_t signal = args[Context + 3];
    // Each worker must still visit every rank. An odd stride is relatively
    // prime to each of the supported group sizes (2, 4, 8).
    const int peer = (rank + 1 + 2 * i) & (world - 1);
    auto base = (bytes)(ctx[2 + rank] + signal);
    auto next = (bytes)(ctx[2 + peer] + signal);
    // Derive from the last completed rendezvous. The next gate depends
    // on every block in this task, including all reads of this local word.
    uint32_t epoch = 1 + (ld_dev((u32)base + rank * 32, 0) & 0x7fffffffu);
    auto target = next - Region + i * Slice;
    auto source = base - Region + i * Slice;
    auto ready = (u32)(next - 4096 + i * 64);
    auto arrived = (u32)(base - 4096 + i * 64);
    auto fault = (u32)(base + 2048 + i * 4);
    uint32_t n = ld_dev(arg<uint32_t>(args, 0), 0);
    uint32_t count = ld_dev(arg<uint32_t>(args, 11), 0);
    bool bad = n != 8 || count < 1 || count > n;
    // Even an invalid local width must finish the exchange safely.
    if (bad) {
        n = 8;
        count = 1;
    }
    int cursor = 0;
    if (i < int(n) * 8) {
        to_ub(0, arg(args, 1) + i * 10240, 10240);   // FP32 x_hc
        to_ub(10240, arg(args, 2) + i * 3840, 3840); // BF16 target hidden
        cursor = 14080;
    }
    to_ub(cursor, arg(args, 3) + i * 1536, 1536); // whole compressor state pool
    cursor += 1536;
    // Jobs 56..60 have no draft rows to compare. Each owns one of
    // five local signal planes. The check already follows draft commit,
    // and its existing MTE3 retirement precedes the receipt rendezvous.
    if (i >= 56 && i < 61) {
        constexpr int Pad = Flag + 256;
        __VEC_SCOPE__ {
            vector_u32 zero;
            vbr(zero, 0u);
            vsts(zero, (__ubuf__ uint32_t *)Pad, 0, NORM_B32, pset_b32(PAT_ALL));
        }
        order<PIPE_V, PIPE_MTE3>(4);
        auto p = arg(args, 14 + i - 56);
        // The Engram gather records a timeout in its local rank slot.
        // Lookup and vocabulary shards use slot zero. Check before reset.
        if (i >= 57 && (ld_dev((u32)p + (i == 57 ? rank : 0), 0) & 0x80000000u))
            bad = true;
        order<PIPE_S, PIPE_MTE3>(5);
        if (i == 56 || i == 58) {
            // Mesh and lookup use a 32-word pitch. Leave their other
            // columns intact, as in the original per-peer assignments.
            copy_ubuf_to_gm_align_v2(p, (row)Pad, 0, 8, 4, 0, 128, 32);
        } else
            to_gm(p, Pad, 1, 32, 32);
    }
    if (i < 56) {
        to_ub(cursor, arg(args, 4) + i * 1280, 1280); // seven draft head rows
        cursor += 1280;
    }
    if (i == 0) {
        clear_small(cursor);
        order<PIPE_V, PIPE_MTE2>(4);
        to_ub(cursor, arg(args, 0), 4);
        to_ub(cursor + 32, arg(args, 5), int(n) * 16); // pre_mix
        to_ub(cursor + 160, arg(args, 6), int(n) * 4); // position_ids
        to_ub(cursor + 192, arg(args, 7), 64);         // state_tokens
        to_ub(cursor + 256, arg(args, 8), 36);         // first nine state_meta words
        to_ub(cursor + 320, arg(args, 9), 28);         // draft_ids
        to_ub(cursor + 352, arg(args, 10), 28);        // confidences
        to_ub(cursor + 384, arg(args, 11), 4);
        to_ub(cursor + 416, arg(args, 12), int(count) * 4);
        cursor += 768;
    }
    static_assert(14080 + 1536 + 1280 + 768 <= Slice);
    order<PIPE_MTE2, PIPE_MTE3>();
    to_gm(target, Mine, 1, cursor, cursor);
    order<PIPE_MTE3, PIPE_S>(5);
    dsb(DSB_DDR);
    st_dev(epoch, ready, 0);
    dsb(DSB_DDR);
    auto begin = get_sys_cnt();
    while (ld_dev(arrived, 0) != epoch) {
        if (get_sys_cnt() - begin > 10000000UL) {
            st_dev(2u, fault, 0);
            dsb(DSB_DDR);
            return;
        }
    }
    dsb(DSB_DDR);
    order<PIPE_S, PIPE_MTE2>(6);
    to_ub(Other, source, cursor);
    order<PIPE_MTE2, PIPE_V>();
    compare(cursor / 256);
    order<PIPE_V, PIPE_S>();
    if (bad || *((volatile __ubuf__ uint32_t *)Flag)) {
        // Reuse the failed comparison's two private copies. No extra
        // reads or writes of the model, and no work on the common path.
        uint32_t code = 1;
        if (!bad) {
            auto a = (volatile __ubuf__ uint32_t *)Mine;
            auto b = (volatile __ubuf__ uint32_t *)Other;
            for (int p = 0; p < cursor / 4; ++p)
                if (a[p] != b[p]) {
                    code = 65536u + (uint32_t)(4 * p);
                    break;
                }
        }
        st_dev(code, fault, 0);
        dsb(DSB_DDR);
    }
    pipe_barrier(PIPE_ALL);
}
#endif
} // namespace fast::replica
extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
#ifdef __DAV_VEC__
    fast::replica::run(args);
#endif
}
