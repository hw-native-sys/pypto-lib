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
    const int k = args[7], n = args[8], groups = args[9];
    const int panels = n / KTile;
    constexpr int Ready = 0;
    constexpr int Done = 1;
    for (int item = get_block_idx(args); item < groups * panels; item += get_block_num(args)) {
        const int group = item / panels;
        const int col = (item % panels) * KTile;
#ifdef __DAV_CUBE__
        Acc<KTile> acc;
        TASSIGN(acc, 0);
        project_fp8_acc(acc, data<F>(args, 0) + group * M * k, data<S>(args, 1) + group * M * k / Group,
                       data<F>(args, 2) + group * k * n, data<S>(args, 3) + group * k * n / Group, k, n, col);
        Tile<TileType::Vec, bfloat16_t, M, KTile> bf;
        TASSIGN(bf, 0);
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        TINSERT<Tile<TileType::Vec, bfloat16_t, M, KTile>, Acc<KTile>, AccToVecMode::SingleModeVec0>(bf, acc, 0, 0);
        set_intra_block(PIPE_FIX, Ready);
        wait_intra_block(PIPE_FIX, Done);
#elif defined(__DAV_VEC__)
        auto* counts = data<int32_t>(args, 4);
        dcci(counts, SINGLE_CACHE_LINE);
        const int rows = counts[0];
        Tile<TileType::Vec, bfloat16_t, M, KTile> bf;
        Vec64<F> fp;
        ScalePair code;
        Tile<TileType::Vec, float, 1, M> weights;
        TASSIGN(bf, 0);
        TASSIGN(fp, 2048);
        TASSIGN(code, 3072);
        TASSIGN(weights, 3104);
        wait_intra_block(PIPE_V, Ready);
        quantize_panel<false, false>(fp.data(), code.data(), bf.data(), bf.data(), weights.data(), rows, KTile);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        const int offset = group * n + col;
        const int width = groups * n;
        using Out = GM<F, M, KTile>;
        Out output(data<F>(args, 5) + offset, typename Out::Shape(M, KTile), typename Out::Stride(M, width));
        GM<uint8_t, 1, M * Groups> scales(data<uint8_t>(args, 6) + offset / Group * M);
        TSTORE(output, fp);
        TSTORE(scales, code);
        set_intra_block(PIPE_MTE3, Done);
#endif
        pipe_barrier(PIPE_ALL);
    }
}
