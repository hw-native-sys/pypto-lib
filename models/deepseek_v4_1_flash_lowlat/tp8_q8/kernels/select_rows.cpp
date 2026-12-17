// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#include "score_inbox.hpp"

namespace fast::scores {
#ifdef __DAV_VEC__
constexpr int Width = 2048, Tail = Shard - 7 * Width;
static_assert(Tail == 1824);
template <int Count>
__aicore__ inline void stripe(__ubuf__ bfloat16_t *data, __ubuf__ uint32_t *out, int origin) {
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
            vlds(raw, data, 64 * j, UNPK_B16);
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

extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
#ifdef __DAV_VEC__
    using namespace fast;
    using namespace fast::scores;
    // Eight stripes per live verification row. Each logit is loaded
    // once. The same eight workers then distribute the local winner.
    int worker = get_block_idx(args), token = worker / 8, peer = worker % 8;
    int me = (int)args[5], pos = fresh_count(arg<int32_t>(args, 2));
    uint32_t tag = (((uint32_t(pos) * 8 + 1) % 32767) + 1) << 17;
    auto win = (__gm__ uint64_t *)arg<bfloat16_t>(args, 3);
    auto ctx = (__gm__ uint64_t *)args[8];
    auto dest = (__gm__ uint64_t *)(ctx[peer + 2] - ctx[me + 2] + (uint64_t)win);
    auto local = (bytes)win + 8192 + token * 512;
    int first = peer * Width;
    to_ub(0, (bytes)(arg<bfloat16_t>(args, 0) + token * Shard + first), 2 * (peer == 7 ? Tail : Width));
    if (!peer)
        zero_pad();
    order<PIPE_MTE2, PIPE_V>();
    auto out = (__ubuf__ uint32_t *)Pick;
    if (peer == 7)
        stripe<Tail>((__ubuf__ bfloat16_t *)0, out, me * Shard + first);
    else
        stripe<Width>((__ubuf__ bfloat16_t *)0, out, me * Shard + first);
    order<PIPE_V, PIPE_MTE3>();
    to_gm(local + peer * 64, Pick, 1, 8, 8);
    ffts_cross_core_sync(PIPE_MTE3, (11u << 8) | 1u);
    wait_flag_dev(PIPE_S, 11);
    to_ub(Mail, local, 512);
    order<PIPE_MTE2, PIPE_V>();
    best<4>((__ubuf__ uint32_t *)Mail, out);
    order<PIPE_V, PIPE_S>();
    uint64_t pair = (uint64_t(out[1]) << 32) | tag | out[0];
    st_dev(pair, dest + (token * 8 + me) * 8, 0);
    dsb(DSB_DDR);
    if (!peer) {
        int chosen = receive(win + token * 64, tag);
        auto proposal = arg<int32_t>(args, 1) + token * 8;
        dcci((__gm__ void *)proposal, cache_line_t::SINGLE_CACHE_LINE);
        int answer = proposal[1] < 0 ? 0 : (chosen == proposal[0] ? 1 : -1);
        auto row0 = (__ubuf__ int32_t *)Zeros;
        row0[0] = chosen;
        row0[1] = answer;
        order<PIPE_S, PIPE_MTE3>();
        to_gm((bytes)(arg<int32_t>(args, 4) + token * 8), Zeros, 1, 32, 32);
    }
    pipe_barrier(PIPE_ALL);
#endif
}
