// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// The compact group reads the accepted window from the head context.
#pragma once

#if defined(__DAV_VEC__) && defined(DSPARK_BOUND_EMBED)
namespace draft_group {
using namespace pto;
enum Input { Tables = 7, Cos, Sin, Slots = 12, ContextCos, ContextSin, QueryCos, QuerySin, Context = 29 };
static_assert(QuerySin == 16);
constexpr int D = 5120, Strip = D / 16;

template <class T>
__aicore__ inline __gm__ T* input(__gm__ int64_t* raw, int id) {
    auto* t = reinterpret_cast<__gm__ Tensor*>(raw[id]);
    return reinterpret_cast<__gm__ T*>(t->buffer.addr) + t->start_offset;
}

// The head writes one word next to the immutable LUT. All three layers
// need the position for KV gathering. Only D0 consumes the high word.
__aicore__ inline uint64_t accepted_window(__gm__ int64_t* args) {
    const auto raw = reinterpret_cast<uint64_t>(input<uint8_t>(args, Context));
    const auto base = (raw + 511) & ~uint64_t(511);
    return ld_dev(reinterpret_cast<__gm__ uint64_t*>(base + AcceptedWindow), 0);
}

using Indices = Vec<int32_t, 7, 192>;
// At most three physical pages cover 128 history and seven new tokens.
// All seven queries share the same non-causal DSpark attention window.
__tf__ __aicore__ inline void window_indices(Indices::TileDType __out__ dest, int offset, int count,
                                            int p0, int p1, int p2) {
    auto* out = (__ubuf__ int32_t*)__cce_get_tile_ptr(dest);
    __VEC_SCOPE__ {
        const auto all = pset_b32(PAT_ALL);
        vector_s32 lane, invalid;
        vci(lane, 0, INC_ORDER);
        vbr(invalid, -1);
        for (uint16_t i = 0; i < 192; i += 64) {
            vector_s32 idx, pos, a, b, c, selected;
            MaskReg first, second, live;
            vadds(idx, lane, static_cast<int>(i), all, MODE_ZEROING);
            vadds(pos, idx, offset, all, MODE_ZEROING);
            vcmps_lt(live, idx, count, all);
            vcmps_lt(first, pos, 128, all);
            vcmps_lt(second, pos, 256, all);
            vadds(a, pos, p0 * 128, all, MODE_ZEROING);
            vadds(b, pos, (p1 - 1) * 128, all, MODE_ZEROING);
            vadds(c, pos, (p2 - 2) * 128, all, MODE_ZEROING);
            vsel(selected, b, c, second);
            vsel(selected, a, selected, first);
            vsel(selected, selected, invalid, live);
            for (uint16_t r = 0; r < 7; ++r) vsts(selected, out, r * 192 + i, NORM_B32, all);
        }
    }
}

__aicore__ inline void angles(__gm__ int64_t* args, int r, int position, bool live) {
    Vec<float, 1, 32> c, s;
    TASSIGN(c, 0);
    TASSIGN(s, 128);
    if (live) {
        mega_sync::load_vec<float, 1, 32>(c, 0, input<float>(args, Cos) + position * 32);
        mega_sync::load_vec<float, 1, 32>(s, 128, input<float>(args, Sin) + position * 32);
        PtoSetWaitFlag<PIPE_MTE2, PIPE_MTE3>();
    } else {
        TEXPANDS(c, 0.0f);
        TEXPANDS(s, 0.0f);
        mega_sync::computed();
    }
    if (r != 7) {
        mega_sync::store_vec<float, 1, 32>(input<float>(args, r < 8 ? QueryCos : ContextCos) + (r % 8) * 32, c);
        mega_sync::store_vec<float, 1, 32>(input<float>(args, r < 8 ? QuerySin : ContextSin) + (r % 8) * 32, s);
    }
    mega_sync::store_vec<float, 1, 32>(input<float>(args, 17) + r * 32, c);
    mega_sync::store_vec<float, 1, 32>(input<float>(args, 18) + r * 32, s);
}

__aicore__ inline int physical(__gm__ uint32_t* table, int page, int pages) {
    return static_cast<int32_t>(ld_dev(table + page % pages, 0));
}

__aicore__ __attribute__((noinline, minsize, section(".text.cold"))) void prepare(__gm__ int64_t* args, int v) {
    if (v < 16) {
        // HC640 produces the eight live/padded rows directly. No consumer
        // reads the leading streams until the Dense handoff.
        const int col = v * Strip;
        Vec<float, 32, Strip> pad;
        TASSIGN(pad, 0);
        TEXPANDS(pad, 0.0f);
        mega_sync::computed();
        mega_sync::store_vec<float, 32, Strip, D>(input<float>(args, 25) + 32 * D + col, pad);
        mega_sync::store_vec<float, 32, Strip, D>(input<float>(args, 30) + 32 * D + col, pad);
    } else if (v < 59) {
        const auto window = accepted_window(args);
        const int first = static_cast<uint32_t>(window);
        const int accepted = static_cast<int>(window >> 32);
        const int limit = reinterpret_cast<__gm__ Tensor*>(args[Cos])->shapes[0];
        auto* t = reinterpret_cast<__gm__ Tensor*>(args[Tables]);
        const int pages = t->shapes[2];
        const bool valid = first > 0 && pages >= 2;
        const int row = v % 8, pos = first - accepted + row;
        const bool live = row < accepted && pos >= 0 && pos < limit;
        if (v < 32) {
            const int q = first + row;
            angles(args, v - 16, v < 24 ? q : pos, v < 24 ? first > 0 && row < 7 && q < limit : live);
        } else {
            const int layer = v < 56 ? (v - 32) / 8 : v - 56;
            auto* table = input<uint32_t>(args, Tables) + layer * t->strides[0];
            if (v < 56) {
                int64_t ctx = -1, query = -1;
                if (live && pages >= 2) {
                    const int page = physical(table, pos / 128, pages);
                    if (page >= 0) ctx = page * 128 + pos % 128;
                }
                if (valid && row < 7) {
                    const int q = first + row;
                    query = physical(table, q / 128, pages) * 128 + q % 128;
                }
                auto* slots = input<uint64_t>(args, 19) + layer * 16 + row;
                st_dev(static_cast<uint64_t>(query), slots, 0);
                st_dev(static_cast<uint64_t>(ctx), slots + 8, 0);
                st_dev(static_cast<uint64_t>(ctx), input<uint64_t>(args, Slots) + layer * 8 + row, 0);
                dsb(DSB_DDR);
            } else {
                const int start = first > 128 ? first - 128 : 0;
                const int n = valid ? first - start + 7 : 0;
                const int p = start / 128;
                const int a = valid ? physical(table, p, pages) : 0;
                const int b = valid && start % 128 + n > 128 ? physical(table, p + 1, pages) : 0;
                const int c = valid && start % 128 + n > 256 ? physical(table, p + 2, pages) : 0;
                Indices ids;
                TASSIGN(ids, 0);
                window_indices(ids.data(), start % 128, n, a, b, c);
                mega_sync::computed();
                mega_sync::store_vec<int32_t, 7, 192>(input<int32_t>(args, 20) + layer * 16 * 192, ids);
            }
        }
    }
    // Both scalar slot stores and MTE3 index/rotary stores precede the
    // vote. Consume it once on S and release the two UB reuse paths.
    mega_sync::aiv_barrier_ddr<6>();
    PtoSetWaitFlag<PIPE_S, PIPE_MTE2>(EVENT_ID7, EVENT_ID7);
    PtoSetWaitFlag<PIPE_S, PIPE_V>(EVENT_ID7, EVENT_ID7);
}
} // namespace draft_group
#endif
