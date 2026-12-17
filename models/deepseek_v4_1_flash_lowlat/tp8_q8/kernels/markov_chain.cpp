// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Local candidate barrier followed by direct V1-to-L1 feedback.

// Seven sequential proposals. A Cube keeps its 512-row vocabulary panel in
// L1. Its first vector lane finds the winner of this panel, the second
// reduces the 32 local candidates and sends it to one destination. Only
// rank-0 *within each chip* (local block zero) commits the global choice.
#include "core.hpp"
#include "score_inbox.hpp"
namespace fast::next {
constexpr int W = 16160, K = 256, Part = 512, Last = W - 31 * Part, Tokens = 7;
static_assert(Last == 288 && Last % 16 == 0);
constexpr int A = Part * K * 2;
constexpr int RankArg = 8;
#ifdef __DAV_CUBE__
__aicore__ inline void run(args_t args, int tile) {
    int rank = (int)args[RankArg], group = (int)args[RankArg + 1];
    int n = tile == 31 ? Last : Part;
    SetLoop3Para();
    set_mte2_nz_para((uint64_t(Part) << 32) | (1ULL << 16) | 1);
    auto matrix = arg<uint16_t>(args, 3) + (rank * W + tile * Part) * K;
    copy_gm_to_cbuf_multi_nd2nz((__cbuf__ uint16_t *)0, matrix, 0, K * 2, 0, n, K, 0, false);
    set_mte2_nz_para((16ULL << 32) | (1ULL << 16) | 1);
    auto anchor = arg<int64_t>(args, 1);
    dcci((__gm__ void *)anchor, cache_line_t::SINGLE_CACHE_LINE);
    int token = (int)*(volatile __gm__ int64_t *)anchor;
    auto seq = arg<int32_t>(args, 7);
    for (int t = 0; t < Tokens; ++t) {
        if (!t) {
            const int valid = (unsigned)token < 129280 ? token : 0;
            auto in = arg<uint16_t>(args, 2) + K * valid;
            copy_gm_to_cbuf_multi_nd2nz((__cbuf__ uint16_t *)A, in, 0, 0, 0, 16, K, 0, false);
            order<PIPE_MTE2, PIPE_MTE1>();
        } else
            wait_intra_block(PIPE_MTE1, 16 + 5);
        load_cbuf_to_ca((__ca__ uint16_t *)0, (__cbuf__ uint16_t *)A, 0, 0, 1, K / 16, 1, 1, false);
        // The entire vocabulary shard stays in L1 for all seven
        // iterations. Split independent columns, never the K reduction.
        constexpr int Panel = 64;
        for (int c = 0; c < n; c += Panel) {
            const int slot = (c / Panel) & 1;
            const int width = n - c < Panel ? n - c : Panel;
            auto b = (__cb__ uint16_t *)(uint64_t)(slot * Panel * K * 2);
            if (c >= 2 * Panel)
                take<PIPE_M, PIPE_MTE1>(slot);
            load_cbuf_to_cb(b, (__cbuf__ uint16_t *)0, c / 16, 0, width / 16, K / 16, Part / 16, width / 16,
                            false);
            order<PIPE_MTE1, PIPE_M>(slot);
            mad((__cc__ float *)(uint64_t)(16 * c * 4), (__ca__ bfloat16_t *)0, (__cb__ bfloat16_t *)b, 16, K,
                width, 0, false, false, true);
            if (c + 2 * Panel < n)
                signal<PIPE_M, PIPE_MTE1>(slot);
        }
        order<PIPE_M, PIPE_FIX>();
        give_result<Part, 1, 0>(0, 0);
        set_intra_block(PIPE_FIX, 2);
    }
    wait_intra_block(PIPE_S, 16 + 6);
}
#endif
#ifdef __DAV_VEC__
constexpr int Bias = 32 * 1024, Winner = 48 * 1024;
using words = __gm__ uint64_t *;
// Independent input rows avoid the need for a second rendezvous in
// each recurrence. A fast block never overwrites the preceding scores.
__aicore__ inline bytes candidate_row(args_t a, int t) {
    return (bytes)arg<bfloat16_t>(a, 5) + 4096 + t * 1024;
}
template <int Tag> __aicore__ inline void join() {
    ffts_cross_core_sync(PIPE_MTE3, (Tag << 8) | 1u);
    wait_flag_dev(PIPE_S, Tag);
}
__aicore__ inline void select(__ubuf__ float *values, __ubuf__ bfloat16_t *base, __ubuf__ uint32_t *dst,
                              int off, int n) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        auto one = pset_b32(PAT_VL1);
        vector_f32 best, high, goal;
        vector_s32 ids, winner, final_id;
        vci(ids, 0, INC_ORDER);
        vbr(winner, 0);
        vbr(best, -3.402823466e38f);
        for (uint16_t j = 0; j < 8; ++j) {
            vector_f32 previous, combined;
            vector_bf16 b;
            MaskReg active, improved;
            vlds(b, base, j * 64, UNPK_B16);
            vcvt(previous, b, all, PART_EVEN);
            vlds(combined, values, j * 64, NORM);
            vadd(combined, previous, combined, all, MODE_ZEROING);
            vcmps_lt(active, ids, n, all);
            vcmp_gt(improved, combined, best, active);
            vsel(best, combined, best, improved);
            vsel(winner, ids, winner, improved);
            vadds(ids, ids, 64, all, MODE_ZEROING);
        }
        vcmax(high, best, all, MODE_ZEROING);
        vdup(goal, high, all, POS_LOWEST, MODE_ZEROING);
        MaskReg equal;
        vcmp_eq(equal, best, goal, all);
        vcmin(final_id, winner, equal, MODE_ZEROING);
        vadds(final_id, final_id, off, one, MODE_ZEROING);
        vsts((vector_u32 &)high, dst, 0, ONEPT_B32, one);
        vsts((vector_u32 &)final_id, dst, 1, ONEPT_B32, one);
    }
}
__aicore__ inline void local(args_t args, int tile) {
    int n = tile == 31 ? Last : Part;
    auto base = arg<bfloat16_t>(args, 0) + tile * Part;
    copy_gm_to_ubuf_align_v2((row)Bias, (bytes)base, 0, 7, 2 * n, 0, 0, false, 0, 2 * W, 2 * Part);
    order<PIPE_MTE2, PIPE_V>();
    for (int t = 0; t < Tokens; ++t) {
        wait_intra_block(PIPE_V, 2);
        select((__ubuf__ float *)0, (__ubuf__ bfloat16_t *)Bias + Part * t, (__ubuf__ uint32_t *)Winner,
               tile * Part, n);
        order<PIPE_V, PIPE_MTE3>();
        to_gm(candidate_row(args, t) + tile * 32, Winner, 1, 8, 8);
        join<12>();
    }
    join<13>();
}
__aicore__ inline void reduce(__ubuf__ uint32_t *pairs, __ubuf__ uint32_t *dst) {
    __VEC_SCOPE__ {
        auto live = pset_b32(PAT_VL32);
        auto one = pset_b32(PAT_VL1);
        vector_s32 rows, ids, id;
        vector_f32 scores, peak, level;
        vci(rows, 0, INC_ORDER);
        vshls(rows, rows, (uint16_t)3, live, MODE_ZEROING);
        vgather2((vector_u32 &)scores, pairs, (vector_u32 &)rows, live);
        vgather2((vector_u32 &)ids, pairs + 1, (vector_u32 &)rows, live);
        vcmax(peak, scores, live, MODE_ZEROING);
        vdup(level, peak, live, POS_LOWEST, MODE_ZEROING);
        MaskReg equal;
        vcmp_eq(equal, scores, level, live);
        vcmin(id, ids, equal, MODE_ZEROING);
        vsts((vector_u32 &)peak, dst, 0, ONEPT_B32, one);
        vsts((vector_u32 &)id, dst, 1, ONEPT_B32, one);
    }
}
__aicore__ inline void global(args_t args, int tile) {
    const int me = (int)args[RankArg];
    auto ctx = (words)args[RankArg + 2];
    auto src = (words)arg<bfloat16_t>(args, 5);
    auto out = tile < 8 ? (words)(ctx[2 + tile] - ctx[2 + me] + (uint64_t)src) : src;
    auto seq = arg<uint32_t>(args, 7);
    auto pair = (volatile __ubuf__ uint32_t *)Winner;
    int pos = fresh_count(arg<int32_t>(args, 4));
    constexpr int Feed = 8192;
    if (tile < Tokens)
        scores::zero_pad();
    for (int t = 0; t < Tokens; ++t) {
        const int at = t * 64;
        uint32_t tag = (((uint32_t(pos) * 8 + t + 2) % 32767) + 1) << 17;
        join<12>();
        if (tile < 8) {
            to_ub(0, candidate_row(args, t), 1024);
            order<PIPE_MTE2, PIPE_V>();
            reduce((__ubuf__ uint32_t *)0, (__ubuf__ uint32_t *)Winner);
            order<PIPE_V, PIPE_S>();
            const uint64_t v = (uint64_t(pair[0]) << 32) | tag | (pair[1] + me * W);
            st_dev(v, out + at + me * 8, 0);
            dsb(DSB_DDR);
        }
        const int token = scores::receive<false>(src + at, tag);
        if (!tile) {
            st_dev((uint32_t)token, seq + 8 * t, 0);
            dsb(DSB_DDR);
        }
        if (t + 1 < Tokens) {
            // V1 supplies its own cube's next M=1 operand. Preserve
            // the first row of each NZ K fragment, the only live row.
            const int valid = (unsigned)token < 129280 ? token : 0;
            to_ub(Feed, (bytes)(arg<uint16_t>(args, 2) + K * valid), 2 * K);
            order<PIPE_MTE2, PIPE_MTE3>();
            copy_ubuf_to_cbuf((block)A, (row)Feed, 0, 16, 1, 0, 15);
            set_intra_block(PIPE_MTE3, 5);
        }
    }
    // All 32 V1 readers must finish before relinquishing the seven
    // inboxes. No new step can start before this kernel retires.
    join<13>();
    if (tile < Tokens) {
        order<PIPE_V, PIPE_MTE3>();
        to_gm((bytes)(src + tile * 64), scores::Zeros, 1, 512, 512);
    }
    set_intra_block(PIPE_MTE3, 6);
}
#endif
} // namespace fast::next
extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
    using namespace fast;
    int tile = get_block_idx(args);
    auto old = get_ctrl();
#ifdef __DAV_CUBE__
    set_ctrl(sbitset0(old, 51));
    next::run(args, tile);
#else
    if (!get_sub_block_id(args))
        next::local(args, tile);
    else
        next::global(args, tile);
#endif
    pipe_barrier(PIPE_ALL);
    set_ctrl(old);
}
