// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// The verification head only needs the argmax after BF16 rounding.
// Each vocabulary producer posts one candidate per row, with the
// lowest global ID settling exact ties. Keep the original acceptance.

#include "vocab.hpp"
#define PROJECT_DRAFT_CONTEXT
#include "draft_exchange.hpp"
#include "score_inbox.hpp"

namespace fast::scores {
#ifdef __DAV_VEC__
constexpr int Width = 2048, Tail = Shard - 7 * Width;
static_assert(Tail == 1824);
using Logit = float;
template <int Count> __aicore__ inline void stripe(__ubuf__ Logit *data, __ubuf__ uint32_t *out, int origin) {
    __VEC_SCOPE__ {
        auto p = pset_b32(PAT_ALL);
        auto one = pset_b32(PAT_VL1);
        vector_f32 peak, high, level;
        vector_s32 index, best, selected;
        vci(index, 0, INC_ORDER);
        vbr(best, 0);
        vbr(peak, -3.402823466e+38f);
        for (uint16_t j = 0; j < (Count + 63) / 64; ++j) {
            vector_bf16 raw;
            vector_f32 v;
            // Match the original projection's BF16 store before argmax.
            vector_f32 acc;
            vlds(acc, data, 64 * j, NORM);
            vcvt(raw, acc, p, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(v, raw, p, PART_EVEN);
            MaskReg active, take;
            vcmps_lt(active, index, Count, p);
            vcmp_gt(take, v, peak, active);
            vsel(peak, v, peak, take);
            vsel(best, index, best, take);
            vadds(index, index, 64, p, MODE_ZEROING);
        }
        vcmax(high, peak, p, MODE_ZEROING);
        vdup(level, high, p, POS_LOWEST, MODE_ZEROING);
        MaskReg same;
        vcmp_eq(same, peak, level, p);
        vcmin(selected, best, same, MODE_ZEROING);
        vadds(selected, selected, origin, one, MODE_ZEROING);
        vsts((vector_u32 &)selected, out, 0, ONEPT_B32, one);
        vsts((vector_u32 &)high, out, 1, ONEPT_B32, one);
    }
}
#endif
} // namespace fast::scores
namespace fast::target_arg {
enum : int {
    Selected,
    Weight,
    Proposals,
    Positions,
    Hidden,
    Projection,
    ProjectionScales,
    Window,
    Decisions,
    Payload,
    Codes,
    Columns,
    Rank,
    Size,
    Context
};
} // namespace fast::target_arg
namespace fast::head {
#ifdef __DAV_VEC__
constexpr int Candidates = 8192, Partial = 16384;
__aicore__ inline void select(args_t a, int tile, int lane) {
    using namespace scores;
    int i = 2 * tile + lane, token = i / 8, peer = i & 7, me = (int)a[target_arg::Rank];
    auto win = (__gm__ uint64_t *)arg<bfloat16_t>(a, target_arg::Window);
    auto ctx = (__gm__ uint64_t *)a[target_arg::Context];
    auto remote = (__gm__ uint64_t *)(ctx[2 + peer] - ctx[2 + me] + (uint64_t)win);
    const int first = me * Shard + tile * vocab::Columns;
    int pos = fresh_count(arg<int32_t>(a, target_arg::Positions));
    uint32_t tag = (((uint32_t(pos) * 8 + 1) % 32767) + 1) << 17;
    if (!peer)
        zero_pad();
    wait_intra_block(PIPE_V, 1);
    for (int row_id = 0; row_id < 4; ++row_id) {
        auto src = (__ubuf__ float *)(uint64_t)(row_id * vocab::Columns * 4);
        auto dst = (__ubuf__ uint32_t *)(uint64_t)(Partial + row_id * 32);
        if (tile == 31)
            stripe<vocab::Last>(src, dst, first);
        else
            stripe<vocab::Columns>(src, dst, first);
    }
    order<PIPE_V, PIPE_MTE3>();
    auto scratch = (bytes)win + Candidates;
    copy_ubuf_to_gm_align_v2(scratch + lane * 4096 + tile * 32, (row)Partial, 0, 4, 8, 0, 1024, 32);
    ffts_cross_core_sync(PIPE_MTE3, (11u << 8) | 1u);
    wait_flag_dev(PIPE_S, 11);
    to_ub(Candidates, scratch + token * 1024, 1024);
    order<PIPE_MTE2, PIPE_V>();
    auto chosen = (__ubuf__ uint32_t *)Pick;
    best<3, 32>((__ubuf__ uint32_t *)Candidates, chosen);
    order<PIPE_V, PIPE_S>();
    const uint64_t pair = (uint64_t(chosen[1]) << 32) | tag | chosen[0];
    st_dev(pair, remote + token * 64 + me * 8, 0);
    dsb(DSB_DDR);
    if (!peer) {
        const int id = receive(win + token * 64, tag);
        auto proposal = arg<int32_t>(a, target_arg::Proposals) + token * 8;
        dcci((__gm__ void *)proposal, cache_line_t::SINGLE_CACHE_LINE);
        auto answer = (__ubuf__ int32_t *)Zeros;
        answer[0] = id;
        answer[1] = proposal[1] < 0 ? 0 : (id == proposal[0] ? 1 : -1);
        order<PIPE_S, PIPE_MTE3>();
        to_gm((bytes)(arg<int32_t>(a, target_arg::Decisions) + token * 8), Zeros, 1, 32, 32);
    }
}
#endif
} // namespace fast::head
extern "C" __aicore__ void kernel_entry(__gm__ int64_t *a) {
    using namespace fast;
    int tile = get_block_idx(a);
#ifdef __DAV_CUBE__
    auto ctrl = get_ctrl();
    set_ctrl(sbitset0(ctrl, 51));
    vocab::project(arg(a, target_arg::Selected), arg(a, target_arg::Weight), tile);
    // Each AIV receives four contiguous rows. The last tile's inactive
    // columns are masked by stripe before they enter the reduction.
    give_result<vocab::Columns, 8, 1>(0, 0);
    send2<PIPE_FIX>(1);
    pipe_barrier(PIPE_ALL);
    draft_context::project<target_arg::Hidden, target_arg::Payload>(a, tile);
    pipe_barrier(PIPE_ALL);
    set_ctrl(ctrl);
#else
    int lane = get_sub_block_id(a);
    draft_context::pack<target_arg::Hidden, target_arg::Payload>(a, tile, lane);
    head::select(a, tile, lane);
    pipe_barrier(PIPE_ALL);
#endif
}
