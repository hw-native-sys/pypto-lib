// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// RMS before attention at starts without a preceding collapsed row.
// Parallelize across tokens. Reinterpret one token's 20480 values as
// twenty independent 1024-wide rows and fold their sums in order.
#include "core.hpp"
namespace fast::planes {
#ifdef __DAV_VEC__
constexpr int K = 1024, Length = 20 * K, Square = 96 * 1024, Scratch = 128 * 1024;
constexpr int Sums = 160 * 1024, Arg = Sums + 256, Temp = Arg + 256, Result = Temp + 256;
using Values = Tile<TileType::Vec, float, 8, K, BLayout::RowMajor, -1, -1>;
using Partial = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1>;
using Row = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1>;

__aicore__ inline void reduce(int j) {
    const int rows = j == 2 ? 4 : 8;
    Values x(rows, K), sq(rows, K), tmp(8, K);
    Partial partial(rows, 1);
    TASSIGN(x, (uint64_t)(j * 8 * K * 4));
    TASSIGN(sq, Square);
    TASSIGN(tmp, Scratch);
    TASSIGN(partial, (uint64_t)(Sums + j * 32));
    TMUL(sq, x, x);
    TROWSUM(partial, sq, tmp);
}
__aicore__ inline void rms(__ubuf__ float *parts, __ubuf__ float *arg) {
    __VEC_SCOPE__ {
        auto p = pset_b32(PAT_VL8);
        vector_f32 sum;
        vbr(sum, 0.f);
        for (uint16_t j = 0; j < 20; ++j) {
            vector_f32 next;
            vlds(next, parts, j, BRC_B32);
            vadd(sum, sum, next, p, MODE_ZEROING);
        }
        vmuls(sum, sum, 1.f / 20480.f, p, MODE_ZEROING);
        vadds(sum, sum, 1.e-20f, p, MODE_ZEROING);
        vsts(sum, arg, 0, NORM_B32, p);
    }
}
#endif
} // namespace fast::planes
extern "C" __aicore__ void kernel_entry(__gm__ int64_t *a) {
#ifdef __DAV_VEC__
    using namespace fast;
    using namespace fast::planes;
    const int row = get_block_idx(a);
    if (row >= (int)a[2])
        return;
    to_ub(0, arg(a, 0) + row * Length * 4, Length * 4);
    order<PIPE_MTE2, PIPE_V>();
    for (int j = 0; j < 3; ++j)
        reduce(j);
    rms((__ubuf__ float *)Sums, (__ubuf__ float *)Arg);
    Row x(1, 8), y(1, 8), tmp(1, 8);
    TASSIGN(x, Arg);
    TASSIGN(y, Result);
    TASSIGN(tmp, Temp);
    TRSQRT<pto::RsqrtAlgorithm::HIGH_PRECISION>(y, x, tmp);
    order<PIPE_V, PIPE_MTE3>();
    to_gm(arg(a, 1) + row * 4, Result, 1, 4, 4);
    pipe_barrier(PIPE_ALL);
#endif
}
