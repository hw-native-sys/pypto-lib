// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#include "verify.hpp"

extern "C" __global__ __aicore__ __mix__(1, 2) void kimi_mega(
    __gm__ BF *x, __gm__ BF *wqkv, __gm__ BF *wa, __gm__ BF *wb, __gm__ BF *wbeta, __gm__ BF *wg,
    __gm__ float *norm, __gm__ BF *wo, __gm__ BF *filter, __gm__ BF *pool, __gm__ float *state, __gm__ half *u,
    __gm__ half *k, __gm__ float *d_out, __gm__ int32_t *ids, __gm__ int32_t *accepted, __gm__ float *a_log,
    __gm__ float *bias, __gm__ BF *out, __gm__ BF *scratch, float lower, float eps, int groups) {
    Grid grid{int(get_block_idx()), int(get_block_num()), int(get_subblockid())};
    compute_verify(grid, x, wqkv, wa, wb, wbeta, wg, norm, wo, filter, pool, state, u, k, d_out, ids, accepted,
                   a_log, bias, out, scratch, lower, eps, groups);
}

extern "C" void run_mega(void *stream, BF *x, BF *wqkv, BF *wa, BF *wb, BF *wbeta, BF *wg, float *norm, BF *wo,
                         BF *filter, BF *pool, float *state, half *u, half *k, float *d, int *ids, int *accepted,
                         float *a, float *bias, BF *out, BF *scratch, float lower, float eps, int groups,
                         int workers) {
    kimi_mega<<<workers, nullptr, stream>>>(x, wqkv, wa, wb, wbeta, wg, norm, wo, filter, pool, state, u, k, d, ids,
                                            accepted, a, bias, out, scratch, lower, eps, groups);
}
