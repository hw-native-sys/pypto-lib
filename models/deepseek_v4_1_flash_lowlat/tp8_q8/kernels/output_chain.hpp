// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#if !defined(OUTPUT_COMPONENTS)
#define MX_UPWARD
#endif
// A fixed full-cluster cohort. Half of the cube lanes project 64 columns
// of WO_A, all 32 prefetch WO_B in parallel. No K reductions are split.
#define CHAIN_O

#include "dense.hpp"
namespace fast::dense {
#ifdef __DAV_CUBE__
__aicore__ inline void project_b(bytes x, bytes sx) {
    constexpr int N = 160, K = O, Step = 128;
    constexpr int X = 0, S = K * 16, Per = Step * N;
    SetLoop3Para();
    set_mte2_nz_para((16ULL << 32) | (1ULL << 16) | 1);
    copy_gm_to_cbuf_multi_nd2nz((block)X, x, 0, K, 0, 8, K, 0, false);
    to_l1(S, sx, K / 2);
    order<PIPE_MTE2, PIPE_MTE1>();
    for (int k = 0; k < K / Step; k++) {
        int p = k & 1;
        int a = p * Step * 16, b = p * Per;
        if (k >= 2)
            take<PIPE_M, PIPE_MTE1>(p);
        a_panel<Step>(a, X + k * Step * 16, S + k * Step / 2);
        load_cbuf_to_cb((__cb__ int8_t *)(uint64_t)b, (__cbuf__ int8_t *)StageB, k * (Step / 16), 0,
                        Step / 16, N / 32, K / 16, N / 16, true);
        load_cbuf_to_cb_mx(b / 16, (__cbuf__ void *)StageScale, 0, k * Step / 64, N / 16, Step / 64, K / 64,
                           Step / 64);
        order<PIPE_MTE1, PIPE_M>(p);
        dot<Step, N>(0, a, b, !k);
        if (k + 2 < K / Step)
            signal<PIPE_M, PIPE_MTE1>(p);
    }
    order<PIPE_M, PIPE_FIX>();
}
#endif
} // namespace fast::dense
#ifndef OUTPUT_COMPONENTS
extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
    using namespace fast;
    using namespace fast::dense;
    int tile = get_block_idx(args);
    auto old = get_ctrl();
#ifdef __DAV_CUBE__
    set_ctrl(sbitset0(old, 51));
    if (tile < 16) {
        project<H, 64, 512>(arg(args, 0), arg(args, 1), arg(args, 2), arg(args, 3), tile, arg(args, 4),
                            arg(args, 5));
        post<64>();
    } else {
        cache_b(arg(args, 4), arg(args, 5), tile);
    }
    // All vector stores completed before their associated cube gets here.
    // The PyPTO call is always sync_start=True with exactly 32 MIX blocks.
    // Use a same-type barrier distinct from the runtime's own calendar IDs.
    ffts_cross_core_sync(PIPE_FIX, (12u << 8) | 1u);
    wait_flag_dev(PIPE_S, 12);
    project_b(arg(args, 6), arg(args, 7));
    store<D, 160>(arg<bfloat16_t>(args, 8), tile);
#else
    if (tile < 16) {
        int lane = get_sub_block_id(args);
        wait_intra_block(PIPE_V, 1);
        requant((__ubuf__ float *)Result, (row)Out, (__ubuf__ uint16_t *)Stat);
        order<PIPE_V, PIPE_MTE3>();
        to_gm(arg(args, 6) + lane * 4 * O + tile * 64, Out, 4, 64, O);
        to_gm(arg(args, 7) + tile * 32 + lane * 8, Stat, 1, 8, 8);
        set_intra_block(PIPE_MTE3, 2);
    }
#endif
    pipe_barrier(PIPE_ALL);
    set_ctrl(old);
}
#endif
