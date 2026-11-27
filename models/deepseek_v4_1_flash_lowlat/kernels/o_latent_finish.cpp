// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include "activation_mxfp8_m16.hpp"

using namespace dsv41;

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
#ifdef __DAV_VEC__
    auto* partials = data<float>(args, 0);
    auto* active = data<int32_t>(args, 1);
    auto* output = data<F>(args, 2);
    auto* scales = data<uint8_t>(args, 3);
    const int n = args[4];
    dcci(active, SINGLE_CACHE_LINE);
    const int rows = active[0];
    Vec64<float> first, second;
    Vec64<bfloat16_t> bf;
    Vec64<F> fp;
    ScalePair code;
    Tile<TileType::Vec, float, 1, M> weights;
    TASSIGN(first, 0);
    TASSIGN(second, 4096);
    TASSIGN(bf, 8192);
    TASSIGN(fp, 10240);
    TASSIGN(code, 11264);
    TASSIGN(weights, 11296);
    using Partial = GM<float, M, KTile>;
    using Output = GM<F, M, KTile>;
    for (int item = get_block_idx(args); item < n / KTile; item += get_block_num(args)) {
        const int col = item * KTile;
        Partial low(partials + col, typename Partial::Shape(M, KTile), typename Partial::Stride(M, n));
        Partial high(partials + M * n + col, typename Partial::Shape(M, KTile), typename Partial::Stride(M, n));
        TLOAD(first, low);
        TLOAD(second, high);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        TADD(first, first, second);
        TCVT(bf, first, RoundMode::CAST_RINT);
        pipe_barrier(PIPE_ALL);
        quantize_panel<false, false>(fp.data(), code.data(), bf.data(), bf.data(), weights.data(), rows, KTile);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        Output dst(output + col, typename Output::Shape(M, KTile), typename Output::Stride(M, n));
        GM<uint8_t, 1, M * Groups> code_dst(scales + col / Group * M);
        TSTORE(dst, fp);
        TSTORE(code_dst, code);
        pipe_barrier(PIPE_ALL);
    }
#endif
}
