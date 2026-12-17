// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// The projection remains in V0's UB for all seven Markov iterations.
// The last vector rendezvous releases the proposal IDs and confidence
// calculation. Publish the one-hot vectors directly into request state.

#include "vocab.hpp"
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
constexpr int RankArg = 9;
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
using BaseLogit = float;
static_assert(Bias + 8 * Part * 4 <= Winner);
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
__aicore__ inline void select(__ubuf__ float *values, __ubuf__ BaseLogit *base, __ubuf__ uint32_t *dst,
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
            // Preserve the BF16 rounding boundary before the Markov sum.
            vector_f32 acc;
            vlds(acc, base, j * 64, NORM);
            vcvt(b, acc, all, ROUND_R, RS_DISABLE, PART_EVEN);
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
    wait_intra_block(PIPE_V, 6);
    for (int t = 0; t < Tokens; ++t) {
        wait_intra_block(PIPE_V, 2);
        select((__ubuf__ float *)0, (__ubuf__ BaseLogit *)Bias + Part * t, (__ubuf__ uint32_t *)Winner,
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
    auto seq = (__gm__ uint32_t *)((bytes)src + 16384);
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
#include "core.hpp"

namespace fast::proposals {
#ifdef __DAV_VEC__
constexpr int Hidden = 5120, K = 256, V = 129280, W = V / 8;
constexpr int Weight = 16384, Into = Weight + (Hidden + K) * 4;
__aicore__ inline void zero_row(__ubuf__ float *out) {
    __VEC_SCOPE__ {
        auto alle = pset_b32(PAT_ALL);
        vector_f32 zero;
        vbr(zero, 0.f);
        for (uint16_t i = 0; i < (W + 63) / 64; i++)
            vsts(zero, out, 64 * i, NORM_B32, alle);
    }
}
__aicore__ inline void confidence(__ubuf__ bfloat16_t *row0, __ubuf__ float *weight, __ubuf__ float *out) {
    __VEC_SCOPE__ {
        auto mask = pset_b32(PAT_ALL);
        vector_f32 sum, fp, w, term, total, one;
        vbr(sum, 0.f);
        for (uint16_t i = 0; i < 84; i++) {
            vector_bf16 frag;
            vlds(frag, row0, i * 64, UNPK_B16);
            vcvt(fp, frag, mask, PART_EVEN);
            vlds(w, weight, i * 64, NORM);
            vmul(term, fp, w, mask, MODE_ZEROING);
            vadd(sum, sum, term, mask, MODE_ZEROING);
        }
        vcadd(total, sum, mask, MODE_ZEROING);
        vmuls(total, total, -1.f, mask, MODE_ZEROING);
        vexp(total, total, mask, MODE_ZEROING);
        vadds(total, total, 1.f, mask, MODE_ZEROING);
        vbr(one, 1.f);
        vdiv(total, one, total, mask, MODE_ZEROING);
        vsts(total, out, 0, ONEPT_B32, pset_b32(PAT_VL1));
    }
}
__aicore__ inline void materialize(args_t args) {
    int block = get_block_idx(args);
    auto tokens = arg<int32_t>(args, 0);
    if (block < 56) {
        int step = block / 8, col = (block % 8) * W;
        zero_row((__ubuf__ float *)0);
        int word = fresh_count(tokens + step * 8) - col;
        order<PIPE_V, PIPE_S>();
        if ((unsigned)word < W)
            *((__ubuf__ float *)(uintptr_t)(word * 4)) = 1.f;
        order<PIPE_S, PIPE_MTE3>();
        to_gm((bytes)(arg<float>(args, 7) + step * V + col), 0, 1, 4 * W, 4 * W);
    } else if (block < 63) {
        int step = block - 56;
        int prior = 0;
        if (!step) {
            auto anchor = arg<int64_t>(args, 1);
            dcci((__gm__ void *)anchor, cache_line_t::SINGLE_CACHE_LINE);
            prior = (int)*anchor;
        } else
            prior = fresh_count(tokens + 8 * (step - 1));
        if ((unsigned)prior >= V)
            prior = 0;
        to_ub(0, (bytes)(arg<bfloat16_t>(args, 2) + step * Hidden), Hidden * 2);
        to_ub(Hidden * 2, (bytes)(arg<bfloat16_t>(args, 3) + prior * K), K * 2);
        to_ub(Weight, (bytes)arg<float>(args, 4), (Hidden + K) * 4);
        order<PIPE_MTE2, PIPE_V>();
        confidence((__ubuf__ bfloat16_t *)0, (__ubuf__ float *)Weight, (__ubuf__ float *)Into);
        order<PIPE_V, PIPE_MTE3>();
        to_gm((bytes)(arg<float>(args, 6) + step), Into, 1, 4, 4);
        st_dev((uint32_t)fresh_count(tokens + 8 * step), (__gm__ uint32_t *)(arg<int32_t>(args, 5) + step),
               0);
        dsb(DSB_DDR);
    }
}
#endif
} // namespace fast::proposals
namespace fast::draft_head {
#ifdef __DAV_VEC__
__aicore__ inline void publish(args_t a, int worker) {
    using namespace proposals;
    auto seq = (__gm__ int32_t *)((bytes)arg<bfloat16_t>(a, 10) + 16384);
    if (worker < 56) {
        auto meta = arg<uint32_t>(a, 11);
        // Same generation, vacancy and capacity guard as commit_drafts.
        if (ld_dev(arg<uint32_t>(a, 3), 0) != 0 || ld_dev(meta, 0) != 1 ||
            ld_dev(meta + 1, 0) != ld_dev(arg<uint32_t>(a, 4), 0) || ld_dev(meta + 4, 0) != 0 ||
            ld_dev(meta + 2, 0) + 7 >= ld_dev(meta + 5, 0))
            return;
        const int step = worker / 8, col = (worker & 7) * W;
        zero_row((__ubuf__ float *)0);
        int offset = fresh_count(seq + step * 8) - col;
        order<PIPE_V, PIPE_S>();
        if ((unsigned)offset < W)
            *((__ubuf__ float *)(uint64_t)(offset * 4)) = 1.f;
        order<PIPE_S, PIPE_MTE3>();
        to_gm((bytes)(meta + 16 + step * V + col), 0, 1, W * 4, W * 4);
    } else if (worker < 63) {
        const int step = worker - 56;
        int prior = step ? fresh_count(seq + 8 * (step - 1)) : (int)ld_dev(arg<uint64_t>(a, 6), 0);
        if ((unsigned)prior >= V)
            prior = 0;
        to_ub(0, (bytes)(arg<bfloat16_t>(a, 1) + step * Hidden), Hidden * 2);
        to_ub(Hidden * 2, (bytes)(arg<bfloat16_t>(a, 7) + prior * K), K * 2);
        to_ub(Weight, (bytes)arg<float>(a, 2), (Hidden + K) * 4);
        order<PIPE_MTE2, PIPE_V>();
        confidence((__ubuf__ bfloat16_t *)0, (__ubuf__ float *)Weight, (__ubuf__ float *)Into);
        order<PIPE_V, PIPE_MTE3>();
        to_gm((bytes)(arg<float>(a, 13) + step), Into, 1, 4, 4);
        st_dev((uint32_t)fresh_count(seq + 8 * step), arg<uint32_t>(a, 12) + step, 0);
        dsb(DSB_DDR);
    }
}
#endif
} // namespace fast::draft_head
extern "C" __aicore__ void kernel_entry(__gm__ int64_t *a) {
    using namespace fast;
    const int tile = get_block_idx(a);
    auto ctrl = get_ctrl();
#ifdef __DAV_CUBE__
    set_ctrl(sbitset0(ctrl, 51));
    vocab::project(arg(a, 5), arg(a, 0), tile);
    give_result<vocab::Columns, 8, 0>(32 * 1024, 0);
    set_intra_block(PIPE_FIX, 6);
    pipe_barrier(PIPE_ALL);
    next::run(a + 5, tile);
#else
    const int lane = get_sub_block_id(a);
    if (lane)
        next::global(a + 5, tile);
    else
        next::local(a + 5, tile);
    // join<13> above protects the final token, including tile zero's
    // scalar publication. Keep the still-live score clears disjoint.
    static_assert(((proposals::W + 63) / 64) * 256 <= scores::Zeros);
    draft_head::publish(a, tile * 2 + lane);
#endif
    pipe_barrier(PIPE_ALL);
    set_ctrl(ctrl);
}
