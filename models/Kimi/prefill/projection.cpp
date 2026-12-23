// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#include "block.hpp"

namespace cp {
// The input is ND and the output-major weights are packed as [K/16,N,16].
// Keep panel ownership across tile boundaries. MTE2, MTE1 and Fixpipe
// release only the buffer just consumed, including at a partial final tile.
template <int M, int N, int Depth, int Panel>
__aicore__ inline void matmul(__gm__ BF *x, __gm__ BF *w, __gm__ BF *y, int tokens, int width) {
    constexpr int K = M > 128 || N > 128 ? 64 : 128;
    constexpr int Cslots = M * N * 4 <= 131072 ? 2 : 1;
    static_assert(Depth % Panel == 0 && Panel % K == 0);
    static_assert(Cslots * M * N * sizeof(float) <= 256 * 1024);
    static_assert(2 * (M > N ? M : N) * K * sizeof(BF) <= 64 * 1024);
    static_assert(2 * Panel * (M + N) * 2 <= 512 * 1024);
    set_loop3_para(1);
    set_mte2_nz_para((uint64_t(M) << 32) | (1ULL << 16) | 1);
    for (int i = 0; i < 2; ++i) {
        auto e = static_cast<event_t>(i);
        set_flag(PIPE_MTE1, PIPE_MTE2, e);
        set_flag(PIPE_M, PIPE_MTE1, e);
        if (i < Cslots)
            set_flag(PIPE_FIX, PIPE_M, e);
    }
    int ntiles = width / N;
    int mtiles = (tokens + M - 1) / M;
    int count = ntiles * mtiles;
    int seq = 0;
    for (int job = get_block_idx(); job < count; job += get_block_num(), ++seq) {
        int row = job / ntiles * M, col = job % ntiles * N;
        int valid = tokens - row < M ? tokens - row : M;
        int cs = seq % Cslots;
        auto fc = static_cast<event_t>(cs);
        auto c0 = (__cc__ float *)(uintptr_t)(cs * M * N * 4);
        for (int k = 0; k < Depth; k += Panel) {
            int bank = (seq * (Depth / Panel) + k / Panel) & 1;
            auto ev = static_cast<event_t>(bank);
            auto a1 = (__cbuf__ uint16_t *)(uintptr_t)(bank * (M + N) * Panel * 2);
            auto b1 = a1 + M * Panel;
            wait_flag(PIPE_MTE1, PIPE_MTE2, ev);
            copy_gm_to_cbuf_multi_nd2nz(a1, (__gm__ uint16_t *)(x + row * Depth + k), 0, Depth * 2, 0, valid, Panel,
                                        0, false);
            copy_gm_to_cbuf_align_v2((__cbuf__ uint8_t *)b1, (__gm__ uint8_t *)(w + k * width + col * 16), 0,
                                     Panel / 16, N * 32, 0, 0, false, 0, width * 32, N * 32);
            set_flag(PIPE_MTE2, PIPE_MTE1, ev);
            wait_flag(PIPE_MTE2, PIPE_MTE1, ev);
            for (int j = 0; j < Panel; j += K) {
                int slot = ((k + j) / K) & 1;
                auto id = static_cast<event_t>(slot);
                auto a0 = (__ca__ uint16_t *)(uintptr_t)(slot * 32768);
                auto b0 = (__cb__ uint16_t *)(uintptr_t)(slot * 32768);
                wait_flag(PIPE_M, PIPE_MTE1, id);
                load_cbuf_to_ca(a0, a1 + j * M, 0, 0, M / 16, K / 16, M / 16, M / 16, false);
                load_cbuf_to_cb(b0, b1 + j * N, 0, 0, N / 16, K / 16, N / 16, N / 16, false);
                if (j + K == Panel)
                    set_flag(PIPE_MTE1, PIPE_MTE2, ev);
                set_flag(PIPE_MTE1, PIPE_M, id);
                wait_flag(PIPE_MTE1, PIPE_M, id);
                if (k + j == 0)
                    wait_flag(PIPE_FIX, PIPE_M, fc);

                mad(c0, (__ca__ BF *)a0, (__cb__ BF *)b0, M, K, N, 0, false, false, k + j == 0);
                set_flag(PIPE_M, PIPE_MTE1, id);
            }
        }
        sync<PIPE_M, PIPE_FIX>();
        uint64_t shape = (uint64_t(width) << 32) | (uint64_t(valid) << 16) | (uint64_t(N) << 4);
        constexpr uint64_t mode = uint64_t(QuantMode_t::F322BF16);
        constexpr uint64_t ctrl = (1ULL << 43) | ((mode & 31) << 34) | (((mode >> 5) & 1) << 29) | M;
        copy_matrix_cc_to_gm(y + row * width + col, c0, shape, ctrl);
        set_flag(PIPE_FIX, PIPE_M, fc);
    }
    for (int i = 0; i < 2; ++i) {
        auto e = static_cast<event_t>(i);
        wait_flag(PIPE_MTE1, PIPE_MTE2, e);
        wait_flag(PIPE_M, PIPE_MTE1, e);
        if (i < Cslots)
            wait_flag(PIPE_FIX, PIPE_M, e);
    }
    pipe_barrier(PIPE_ALL);
}
} // namespace cp

extern "C" __global__ __cube__ void kimi_projection(__gm__ BF *x, __gm__ BF *w, __gm__ BF *y, int tokens, int width,
                                                    int depth) {
    if (width == 16)
        cp::matmul<128, 16, 7168, 512>(x, w, y, tokens, width);
    else if (width == 128)
        cp::matmul<128, 128, 7168, 512>(x, w, y, tokens, width);
    else if (depth == 128)
        cp::matmul<256, 256, 128, 128>(x, w, y, tokens, width);
    else if (depth == 768)
        cp::matmul<128, 256, 768, 256>(x, w, y, tokens, width);
    else
        cp::matmul<256, 256, 7168, 256>(x, w, y, tokens, width);
}
extern "C" void run_projection(void *stream, BF *x, BF *w, BF *y, int tokens, int width, int depth, int workers) {
    int n = width <= 128 ? width : 256;
    int m = width <= 128 || depth == 768 ? 128 : 256;
    int tasks = ((tokens + m - 1) / m) * (width / n);
    int blocks = tasks < workers ? tasks : workers;
    kimi_projection<<<blocks, nullptr, stream>>>(x, w, y, tokens, width, depth);
}
