// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FIT FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include "resident_kernel_entry.hpp"
#include "activation_mxfp8_m16.hpp"

using namespace dsv41;

DSV41_KERNEL_ENTRY(__gm__ int64_t* args)
{
    auto* gate = data<bfloat16_t>(args, 0);
    auto* up = data<bfloat16_t>(args, 1);
    auto* weights = data<float>(args, 2);
    auto* counts = data<int32_t>(args, 3);
    auto* payload = data<F>(args, 4);
    auto* scale = data<uint8_t>(args, 5);
    const int width = args[6], valid = args[7];
    const int rows = static_cast<int>(__builtin_cce_ld_dev(reinterpret_cast<__gm__ uint32_t*>(counts), 0));
    if (rows == 0) return;

    constexpr int BfBytes = M * KTile * sizeof(bfloat16_t);
    constexpr int WeightUb = 2 * BfBytes;
    constexpr int PayloadUb = WeightUb + M * sizeof(float);
    constexpr int ScaleUb = PayloadUb + M * KTile;
    using Weights = Tile<TileType::Vec, float, 1, M>;
    using Padding = Tile<TileType::Vec, uint8_t, M, KTile, BLayout::RowMajor, DYNAMIC, KTile>;
    Vec64<bfloat16_t> g, u;
    Weights w;
    Vec64<F> q;
    ScalePair codes;
    TASSIGN(g, 0);
    TASSIGN(u, BfBytes);
    TASSIGN(w, WeightUb);
    TASSIGN(q, PayloadUb);
    TASSIGN(codes, ScaleUb);
    for (int panel = get_block_idx(args); panel < width / KTile; panel += get_block_num(args)) {
        const int col = panel * KTile;
        const int columns = valid - col;
        const int live = columns > 0 ? rows : 0;
        if (live > 0) {
            GM<bfloat16_t, M, KTile> gate_in(gate + col, {M, KTile}, {M, width});
            GM<bfloat16_t, M, KTile> up_in(up + col, {M, KTile}, {M, width});
            GM<float, 1, M> weights_in(weights, {1, M}, {1, M});
            TLOAD(g, gate_in);
            TLOAD(u, up_in);
            TLOAD(w, weights_in);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }
        if (live < M) {
            Padding zero(M - live);
            TASSIGN(zero, PayloadUb + live * KTile);
            TEXPANDS(zero, static_cast<uint8_t>(0));
            TEXPANDS(codes, static_cast<uint8_t>(ScaleOne));
        }
        if (live > 0)
            quantize_panel<true, true>(q.data(), codes.data(), g.data(), u.data(), w.data(), live,
                                             columns < KTile ? columns : KTile);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        GM<F, M, KTile> out(payload + col, {M, KTile}, {M, width});
        GM<uint8_t, 1, M * Groups> codes_out(scale + col / Group * M, {1, M * Groups}, {1, M * Groups});
        TSTORE(out, q);
        TSTORE(codes_out, codes);
        if (panel + get_block_num(args) < width / KTile) pipe_barrier(PIPE_ALL);
    }
}
