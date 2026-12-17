// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
// Four AICs project the four HC residual planes independently. Their
// weights start moving while AIVs are still doing the TP exchange.
// Six 512 x 32 FP32 weights and four 16 x 512 FP32 activation pages
// fill L1 exactly. The accumulator sees the original twenty K=256 MADs.
#include "core.hpp"
namespace fast::early_hc {
#ifdef __DAV_CUBE__
constexpr int K = 5120, D = K * 4, Block = 512, W = 32 * Block * 4, X = 16 * Block * 4;
constexpr int NW = 6, NX = 4, Offset = NW * W, Stages = K / Block;
static_assert(Offset + NX * X <= 512 * 1024 && Stages == 10);

__aicore__ inline void load_w(__gm__ uint32_t *m, int group) {
    auto target = (__cbuf__ uint32_t *)(uint64_t)((group % NW) * W);
    set_mte2_nz_para((32ULL << 32) | (1ULL << 16) | 1);
    copy_gm_to_cbuf_multi_nd2nz(target, m + group * Block, 0, D * 4, 0, 24, Block, 0, false);
}
__aicore__ inline void load_x(__gm__ uint32_t *m, int group) {
    auto target = (__cbuf__ uint32_t *)(uint64_t)(Offset + (group % NX) * X);
    set_mte2_nz_para((16ULL << 32) | (1ULL << 16) | 1);
    copy_gm_to_cbuf_multi_nd2nz(target, m + group * Block, 0, D * 4, 0, 16, Block, 0, false);
    signal<PIPE_MTE2, PIPE_MTE1>(group % NX);
}
__aicore__ inline void project(__gm__ uint32_t *residual, __gm__ uint32_t *weights, __gm__ float *partials,
                               int plane, bool ready = false) {
    auto x = residual + plane * K;
    auto w = weights + plane * K;
    auto acc = (__cc__ float *)0;
    SetLoop3Para();
    if (!ready) {
#pragma unroll
        for (int i = 0; i < NW; ++i)
            load_w(w, i);
        recv2<PIPE_MTE2>(5);
    }
#pragma unroll
    for (int i = 0; i < NX; ++i)
        load_x(x, i);
    for (int g = 0; g < Stages; ++g) {
        int slot = g % NX;
        take<PIPE_MTE2, PIPE_MTE1>(slot);
        auto ap = (__cbuf__ uint32_t *)(uint64_t)(Offset + slot * X);
        auto bp = (__cbuf__ uint32_t *)(uint64_t)((g % NW) * W);
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            auto a = (__ca__ uint32_t *)(uint64_t)(p * 16 * 256 * 4);
            auto b = (__cb__ uint32_t *)(uint64_t)(p * 32 * 256 * 4);
            if (g)
                take<PIPE_M, PIPE_MTE1>(p);
            load_cbuf_to_ca(a, ap, 0, p * 32, 1, 32, 1, 1, false);
            load_cbuf_to_cb(b, bp, 0, p * 32, 2, 32, 2, 2, false);
            if (p && g + NX < Stages)
                signal<PIPE_MTE1, PIPE_MTE2>(slot);
            order<PIPE_MTE1, PIPE_M>(p);
            mad(acc, (__ca__ float *)a, (__cb__ float *)b, 16, 256, 24, 0, false, false, !g && !p);
            if (g + 1 < Stages)
                signal<PIPE_M, PIPE_MTE1>(p);
        }
        if (g + NX < Stages) {
            take<PIPE_MTE1, PIPE_MTE2>(slot);
            load_x(x, g + NX);
            // A release for load_x(g+NW) will be enqueued later on the
            // same MTE2 pipe, so the weight is visible before the MAD.
            if (g + NW < Stages)
                load_w(w, g + NW);
        }
    }
    order<PIPE_M, PIPE_FIX>();
    constexpr uint64_t shape = (32ULL << 32) | (16ULL << 16) | (24ULL << 4);
    copy_matrix_cc_to_gm(partials + plane * 16 * 32, acc, shape, (1ULL << 43) | 16);
}
#endif
} // namespace fast::early_hc
