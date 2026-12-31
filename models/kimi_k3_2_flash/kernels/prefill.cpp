// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#include "prefill.hpp"

template <int Heads>
__global__ __aicore__ __mix__(1, 2) void prefill(
    __gm__ uint8_t *x, __gm__ uint8_t *xs, __gm__ uint8_t *wc, __gm__ uint8_t *wcs, __gm__ BF *gain,
    __gm__ uint8_t *wqk, __gm__ uint8_t *wqks, __gm__ uint8_t *wv, __gm__ uint8_t *wvs, __gm__ BF *wa,
    __gm__ BF *wb, __gm__ BF *wbet, __gm__ uint8_t *wg, __gm__ uint8_t *wgs, __gm__ float *norm, __gm__ uint8_t *wo,
    __gm__ uint8_t *wos, __gm__ float *filter, __gm__ float *a, __gm__ float *bias, __gm__ BF *previous,
    __gm__ float *initial, __gm__ BF *out, __gm__ BF *history, __gm__ float *final, __gm__ uint8_t *scratch,
    float scale, float lower, float eps, int tokens) {
    Grid grid{int(get_block_idx()), int(get_block_num()), int(get_subblockid())};
    auto latent = (__gm__ BF *)scratch;
    int64_t capacity = (int64_t(tokens) + prompt::Panel - 1) / prompt::Panel * prompt::Panel;
    prompt::compute<Heads>(grid, x, xs, wc, wcs, gain, wqk, wqks, wv, wvs, wa, wb, wbet, wg, wgs, norm, wo, wos,
                           filter, a, bias, previous, initial, out, history, final, latent,
                           scratch + capacity * Latent * sizeof(BF), scale, lower, eps, tokens);
}

extern "C" void run_prefill(void *stream, uint8_t *x, uint8_t *xs, uint8_t *wc, uint8_t *wcs, BF *gain,
                            uint8_t *wqk, uint8_t *wqks, uint8_t *wv, uint8_t *wvs, BF *wa, BF *wb, BF *wbet,
                            uint8_t *wg, uint8_t *wgs, float *norm, uint8_t *wo, uint8_t *wos, float *filter,
                            float *a, float *bias, BF *previous, float *initial, BF *out, BF *history,
                            float *final, uint8_t *scratch, float scale, float lower, float eps, int64_t tokens,
                            int64_t heads, int workers) {
    if (heads == 8)
        prefill<8><<<workers, nullptr, stream>>>(x, xs, wc, wcs, gain, wqk, wqks, wv, wvs, wa, wb, wbet, wg, wgs,
            norm, wo, wos, filter, a, bias, previous, initial, out, history, final, scratch, scale, lower, eps, tokens);
    else
        prefill<64><<<workers, nullptr, stream>>>(x, xs, wc, wcs, gain, wqk, wqks, wv, wvs, wa, wb, wbet, wg, wgs,
            norm, wo, wos, filter, a, bias, previous, initial, out, history, final, scratch, scale, lower, eps, tokens);
}
