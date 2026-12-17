// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Project four 5120-wide HC residual channels. The K=256 accumulation
// order and the four output partials match hc_linear. Split only the
// independent columns. A smaller stream is used for the last 8 mixers.
#include "core.hpp"
namespace fast::hc {
#ifdef __DAV_CUBE__
constexpr int K = 5120, D = K * 4, L0 = 256;
constexpr int N = 32, Workers = 4;
constexpr int Width = 512, Pitch = Width * (16 + N) * 4, Depth = 3;
static_assert(Depth * Pitch <= 512 * 1024 && 2 * L0 * N * 4 <= 65536);
template <int Col, int Count> __aicore__ inline void partial(args_t args, int split) {
    auto x = arg<uint32_t>(args, 0) + split * K;
    auto mat = arg<uint32_t>(args, 1) + Col * D + split * K;
    auto acc = (__cc__ float *)0;
    SetLoop3Para();
    constexpr int Groups = K / Width;
    for (int g = 0; g < Groups + Depth - 1; g++) {
        if (g < Groups) {
            int page = g % Depth;
            int addr = page * Pitch;
            if (g >= Depth)
                take<PIPE_MTE1, PIPE_MTE2>(page);
            set_mte2_nz_para((16ULL << 32) | (1ULL << 16) | 1);
            copy_gm_to_cbuf_multi_nd2nz((__cbuf__ uint32_t *)(uint64_t)addr, x + g * Width, 0, D * 4, 0, 16,
                                        Width, 0, false);
            set_mte2_nz_para((uint64_t(N) << 32) | (1ULL << 16) | 1);
            copy_gm_to_cbuf_multi_nd2nz((__cbuf__ uint32_t *)(uint64_t)(addr + 16 * Width * 4),
                                        mat + g * Width, 0, D * 4, 0, Count, Width, 0, false);
            signal<PIPE_MTE2, PIPE_MTE1>(page);
        }
        if (g >= Depth - 1) {
            int i = g - (Depth - 1);
            int page = i % Depth;
            int addr = page * Pitch;
            take<PIPE_MTE2, PIPE_MTE1>(page);
#pragma unroll
            for (int p = 0; p < 2; p++) {
                auto a = (__ca__ uint32_t *)(uint64_t)(p * 16 * L0 * 4);
                auto b = (__cb__ uint32_t *)(uint64_t)(p * N * L0 * 4);
                if (i)
                    take<PIPE_M, PIPE_MTE1>(p);
                load_cbuf_to_ca(a, (__cbuf__ uint32_t *)(uint64_t)addr, 0, p * (L0 / 8), 1, L0 / 8, 1, 1,
                                false);
                load_cbuf_to_cb(b, (__cbuf__ uint32_t *)(uint64_t)(addr + 16 * Width * 4), 0, p * (L0 / 8),
                                N / 16, L0 / 8, N / 16, N / 16, false);
                if (p && i + Depth < Groups)
                    signal<PIPE_MTE1, PIPE_MTE2>(page);
                order<PIPE_MTE1, PIPE_M>(p);
                mad(acc, (__ca__ float *)a, (__cb__ float *)b, 16, L0, Count, 0, false, false, i == 0 && !p);
                if (i + 1 < Groups)
                    signal<PIPE_M, PIPE_MTE1>(p);
            }
        }
    }
    order<PIPE_M, PIPE_FIX>();
    constexpr uint64_t shape = (32ULL << 32) | (16ULL << 16) | (uint64_t(Count) << 4);
    copy_matrix_cc_to_gm(arg<float>(args, 2) + split * 16 * 32 + Col, acc, shape, (1ULL << 43) | 16);
}
#endif
} // namespace fast::hc
extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
#ifdef __DAV_CUBE__
    using namespace fast;
    int id = get_block_idx(args);
    auto old = get_ctrl();
    set_ctrl(sbitset1(sbitset1(sbitset0(old, 51), 46), 47));
    hc::partial<0, 24>(args, id);
    pipe_barrier(PIPE_ALL);
    set_ctrl(old);
#endif
}
