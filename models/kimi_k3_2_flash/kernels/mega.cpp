// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#include "verify.hpp"

template <int Heads, int S>
__global__ __aicore__ __mix__(1, 2) void mega(
    __gm__ uint8_t *x, __gm__ uint8_t *xs, __gm__ uint8_t *wc, __gm__ uint8_t *wcs, __gm__ BF *gain,
    __gm__ uint8_t *wqk, __gm__ uint8_t *wqks, __gm__ uint8_t *wv, __gm__ uint8_t *wvs, __gm__ BF *wa,
    __gm__ BF *wb, __gm__ BF *wbet, __gm__ uint8_t *wg, __gm__ uint8_t *wgs, __gm__ float *norm, __gm__ uint8_t *wo,
    __gm__ uint8_t *wos, __gm__ float *filter, __gm__ BF *pool, __gm__ float *state, __gm__ float *u,
    __gm__ half *k, __gm__ float *d, __gm__ int *ids, __gm__ int *accepted, __gm__ float *a, __gm__ float *bias,
    __gm__ BF *out, __gm__ uint8_t *scratch, float scale, float lower, float eps, int batch, int blocks,
    int64_t conv_pitch, int64_t state_pitch, int64_t u_pitch, int64_t k_pitch, int64_t d_pitch) {
    Grid grid{int(get_block_idx()), int(get_block_num()), int(get_subblockid())};
    compute_verify<Heads, S>(grid, (__gm__ BF *)scratch, x, xs, wc, wcs, gain, wqk, wqks, wv, wvs, wa, wb, wbet, wg,
                             wgs, norm, wo, wos, filter, pool, state, u, k, d, ids, accepted, a, bias, out,
                             scratch + batch * S * Latent * sizeof(BF), scale, lower, eps, batch, blocks,
                             conv_pitch, state_pitch, u_pitch, k_pitch, d_pitch);
}

extern "C" void run_mega(void *stream, uint8_t *x, uint8_t *xs, uint8_t *wc, uint8_t *wcs, BF *gain, uint8_t *wqk,
                         uint8_t *wqks, uint8_t *wv, uint8_t *wvs, BF *wa, BF *wb, BF *wbet, uint8_t *wg,
                         uint8_t *wgs, float *norm, uint8_t *wo, uint8_t *wos, float *filter, BF *pool,
                         float *state, float *u, half *k, float *d, int *ids, int *accepted, float *a, float *bias,
                         BF *out, uint8_t *scratch, float scale, float lower, float eps, int64_t batch,
                         int64_t blocks, int64_t conv_pitch, int64_t state_pitch, int64_t u_pitch, int64_t k_pitch,
                         int64_t d_pitch, int64_t heads, int64_t steps, int workers) {
    auto launch = [&](auto h, auto s) {
        mega<decltype(h)::value, decltype(s)::value><<<workers, nullptr, stream>>>(
            x, xs, wc, wcs, gain, wqk, wqks, wv, wvs, wa, wb, wbet, wg, wgs, norm, wo, wos, filter, pool, state, u,
            k, d, ids, accepted, a, bias, out, scratch, scale, lower, eps, batch, blocks, conv_pitch, state_pitch,
            u_pitch, k_pitch, d_pitch);
    };
    if (heads == 64)
        launch(std::integral_constant<int, 64>{}, std::integral_constant<int, 8>{});
    else if (steps == 4)
        launch(std::integral_constant<int, 8>{}, std::integral_constant<int, 4>{});
    else
        launch(std::integral_constant<int, 8>{}, std::integral_constant<int, 8>{});
}
