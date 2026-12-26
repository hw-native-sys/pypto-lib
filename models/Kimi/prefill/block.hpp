// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include "../cce.hpp"

namespace cp {
constexpr int Heads = 6, Dim = 128, Width = Heads * Dim, Chunk = 64;

__aicore__ inline __cbuf__ uint16_t *l1(int address) { return (__cbuf__ uint16_t *)(uintptr_t)address; }

#ifdef __DAV_CUBE__
template <int M, int K> __aicore__ inline void fetch(int dst, __gm__ BF *src, int stride, int valid = M) {
    if (valid < M) {
        uint64_t cfg = (uint64_t(valid) << 32) | (uint64_t(M - valid) << 16) | (K / 16);
        create_cbuf_matrix(l1(dst) + valid * 16, cfg, 0);
    }
    set_mte2_nz_para((uint64_t(M) << 32) | (1ULL << 16) | 1);
    copy_gm_to_cbuf_multi_nd2nz(l1(dst), (__gm__ uint16_t *)src, 0, stride * 2, 0, valid, K, 0, false);
}

// Left and right refer to the physical NZ matrices. Right is transposed
// by MAD unless B is transposed when it moves into L0B.
template <int M, int N, int K, bool AT = false, bool BT = false>
__aicore__ inline void product(int dst, int left, int right, bool initialize = true) {
    auto a = (__ca__ uint16_t *)0;
    auto b = (__cb__ uint16_t *)0;
    if constexpr (AT)
        load_cbuf_to_ca(a, l1(left), 0, 0, K / 16, M / 16, K / 16, M / 16, true);
    else
        load_cbuf_to_ca(a, l1(left), 0, 0, M / 16, K / 16, M / 16, M / 16, false);
    if constexpr (BT)
        load_cbuf_to_cb(b, l1(right), 0, 0, K / 16, N / 16, K / 16, N / 16, true);
    else
        load_cbuf_to_cb(b, l1(right), 0, 0, N / 16, K / 16, N / 16, N / 16, false);
    sync<PIPE_MTE1, PIPE_M>();
    mad((__cc__ float *)(uintptr_t)dst, (__ca__ BF *)a, (__cb__ BF *)b, M, K, N, 0, false, false, initialize);
    sync<PIPE_M, PIPE_MTE1>();
}

// Unit flags order MAD and FIX directly on the scan path. The preparation
// kernel uses explicit synchronization before each store.
template <int M, int N, bool Unit = false> __aicore__ inline void to_vec(int dst, int src, int stride = N) {
    if constexpr (!Unit)
        sync<PIPE_M, PIPE_FIX>();
    copy_matrix_cc_to_ub(ub<float>(dst), (__cc__ float *)(uintptr_t)src, 0, N, M, stride, M, 1, false, 0,
                         Unit ? 3 : 0, QuantMode_t::NoQuant, 0, false, true, 0, 0, false, false, 0, false, false,
                         false, false, false, false);
}

template <int M, int N, bool Unit = false>
__aicore__ inline void publish(__gm__ BF *dst, int src, int stride, int rows = M) {
    if constexpr (!Unit)
        sync<PIPE_M, PIPE_FIX>();
    uint64_t shape = (uint64_t(stride) << 32) | (uint64_t(rows) << 16) | (uint64_t(N) << 4);
    constexpr uint64_t mode = uint64_t(QuantMode_t::F322BF16);
    constexpr uint64_t ctrl =
        (1ULL << 43) | (Unit ? (3ULL << 32) : 0) | ((mode & 31) << 34) | (((mode >> 5) & 1) << 29) | M;
    copy_matrix_cc_to_gm(dst, (__cc__ float *)(uintptr_t)src, shape, ctrl);
}

template <pipe_t Pipe> __aicore__ inline void both(int id) {
    set_intra_block(Pipe, id);
    set_intra_block(Pipe, id + 16);
}
template <pipe_t Pipe> __aicore__ inline void join(int id) {
    wait_intra_block(Pipe, id);
    wait_intra_block(Pipe, id + 16);
}
#endif
#ifdef __DAV_VEC__
__aicore__ inline void to_l1(int dst, __ubuf__ BF *src, int panels, int rows, int src_padding, int dst_padding) {
    copy_ubuf_to_cbuf((__cbuf__ uint8_t *)l1(dst), (__ubuf__ uint8_t *)src, 0, panels, rows, src_padding,
                      dst_padding);
}
#endif
} // namespace cp
