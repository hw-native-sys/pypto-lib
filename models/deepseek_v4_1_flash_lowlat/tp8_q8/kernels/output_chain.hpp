// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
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
#ifdef AO_QK_PAIR
    a_packets<Step, K / Step>(0, X, S);
#endif
    for (int k = 0; k < K / Step; k++) {
        int p = k & 1;
#ifdef AO_QK_PAIR
        int a = k * Step * 16, b = p * Per;
        if (k >= 2)
            take<PIPE_M, PIPE_MTE1>(p);
#else
        int a = p * Step * 16, b = p * Per;
        if (k >= 2)
            take<PIPE_M, PIPE_MTE1>(p);
        a_panel<Step>(a, X + k * Step * 16, S + k * Step / 2);
#endif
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
