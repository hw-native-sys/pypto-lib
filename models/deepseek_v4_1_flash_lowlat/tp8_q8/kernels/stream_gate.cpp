// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#include "core.hpp"

namespace fast::route {
#ifdef __DAV_CUBE__
// This branch shares 32 cubes with the shared expert. Load a contiguous
// group of 32 expert rows and walk L0 in steps of 512 input features.
constexpr int D = 5120, N = 32, K = 512, B = D * 16 * 2;
template <int E> __aicore__ inline void score(args_t args, int col) {
    static_assert(B + N * D * 2 <= 512 * 1024);
    auto w = arg<uint16_t>(args, 1) + col * D;
    SetLoop3Para();
    set_mte2_nz_para((16ULL << 32) | (1ULL << 16) | 1);
    copy_gm_to_cbuf_multi_nd2nz((__cbuf__ uint16_t *)0, arg<uint16_t>(args, 0), 0, D * 2, 0, 8, D, 0, false);
    set_mte2_nz_para(((uint64_t)N << 32) | (1ULL << 16) | 1);
#pragma unroll
    for (int i = 0; i < 5; i++) {
        auto at = (__cbuf__ uint16_t *)(uint64_t)(B + i * 1024 * N * 2);
        copy_gm_to_cbuf_multi_nd2nz(at, w + i * 1024, 0, D * 2, 0, N, 1024, 0, false);
        signal<PIPE_MTE2, PIPE_MTE1>(i);
    }
    for (int k = 0; k < D / K; k++) {
        int p = k & 1;
        int a = p * 16 * K * 2, b = p * N * K * 2;
        if (!p)
            take<PIPE_MTE2, PIPE_MTE1>(k / 2);
        if (k >= 2)
            take<PIPE_M, PIPE_MTE1>(p);
        load_cbuf_to_ca((__ca__ uint16_t *)(uint64_t)a, (__cbuf__ uint16_t *)0, 0, k * (K / 16), 1, K / 16, 1,
                        1, false);
        load_cbuf_to_cb((__cb__ uint16_t *)(uint64_t)b, (__cbuf__ uint16_t *)B, 0, k * (K / 16), N / 16,
                        K / 16, N / 16, N / 16, false);
        order<PIPE_MTE1, PIPE_M>(p);
        mad((__cc__ float *)0, (__ca__ bfloat16_t *)(uint64_t)a, (__cb__ bfloat16_t *)(uint64_t)b, 16, K, N,
            0, false, false, k == 0);
        if (k + 2 < D / K)
            signal<PIPE_M, PIPE_MTE1>(p);
    }
    order<PIPE_M, PIPE_FIX>();
    constexpr uint64_t shape = (uint64_t(E) << 32) | (8ULL << 16) | (uint64_t(N) << 4);
    copy_matrix_cc_to_gm(arg<float>(args, 2) + col, (__cc__ float *)0, shape, (1ULL << 43) | 16);
}
#endif
} // namespace fast::route

extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
#ifdef __DAV_CUBE__
    auto old = get_ctrl();
    set_ctrl(sbitset0(old, 51));
    int col = get_block_idx(args) * 32;
    if (args[3] == 384)
        fast::route::score<384>(args, col);
    else
        fast::route::score<128>(args, col);
    pipe_barrier(PIPE_ALL);
    set_ctrl(old);
#endif
}
