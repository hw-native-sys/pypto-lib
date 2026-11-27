// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include "activation_mxfp8_m16.hpp"
#include "expert_routed_kernels_m16.hpp"

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
    auto* values = data<bfloat16_t>(args, 0);
    auto* counts = data<int32_t>(args, 1);
    auto* ids = data<int32_t>(args, 2);
    auto* weights = data<float>(args, 3);
    auto* payload = data<F>(args, 4);
    auto* scale = data<uint8_t>(args, 5);
    const int n = args[6], valid = args[7], limit = args[8];
    dcci(counts + limit, SINGLE_CACHE_LINE);
    const int active = counts[limit];
    acquire_route_ids(counts, active);
    const int panels = n / KTile;
    using BfRow = Tile<TileType::Vec, bfloat16_t, 1, KTile>;
    using WeightRow = Tile<TileType::Vec, float, 1, M>;
    using Padding = Tile<TileType::Vec, uint8_t, M, KTile, BLayout::RowMajor, DYNAMIC, KTile>;
    constexpr int BfBytes = M * KTile * sizeof(bfloat16_t);
    constexpr int WeightUb = 2 * BfBytes;
    constexpr int PayloadUb = WeightUb + M * sizeof(float);
    constexpr int ScaleUb = PayloadUb + M * KTile;
    for (int item = get_block_idx(args); item < active * panels; item += get_block_num(args)) {
        const int slot = item / panels, col = item % panels * KTile;
        const int routes = counts[slot], columns = valid - col;
        auto* source = values + slot * 2 * M * n + col;
        auto* tokens = ids + slot * M;
        dcci(tokens, SINGLE_CACHE_LINE);
        WeightRow route;
        Vec64<bfloat16_t> gate, up;
        Vec64<F> quant;
        ScalePair codes;
        TASSIGN(route, WeightUb);
        TASSIGN(gate, 0);
        TASSIGN(up, BfBytes);
        TASSIGN(quant, PayloadUb);
        TASSIGN(codes, ScaleUb);
        if (columns > 0) {
            GM<float, 1, M> src(weights + slot * M, {1, M}, {1, M});
            TLOAD(route, src);
            for (int row = 0; row < routes; ++row) {
                BfRow gate_row, up_row;
                TASSIGN(gate_row, row * KTile * sizeof(bfloat16_t));
                TASSIGN(up_row, BfBytes + row * KTile * sizeof(bfloat16_t));
                GM<bfloat16_t, 1, KTile> gate_in(source + tokens[row] * n, {1, KTile}, {1, KTile});
                GM<bfloat16_t, 1, KTile> up_in(source + (M + tokens[row]) * n, {1, KTile}, {1, KTile});
                TLOAD(gate_row, gate_in);
                TLOAD(up_row, up_in);
            }
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }
        const int live = columns > 0 ? routes : 0;
        if (live < M) {
            Padding zero(M - live);
            TASSIGN(zero, PayloadUb + live * KTile);
            TEXPANDS(zero, static_cast<uint8_t>(0));
            TEXPANDS(codes, static_cast<uint8_t>(ScaleOne));
        }
        if (live > 0)
            quantize_panel<true, true, true>(quant.data(), codes.data(), gate.data(), up.data(), route.data(),
                                             live, columns < KTile ? columns : KTile);
        const int index = slot * M * n;
        GM<F, M, KTile> output(payload + index + col, {M, KTile}, {M, n});
        GM<uint8_t, 1, M * Groups> scales(scale + index / Group + col / Group * M,
                                            {1, M * Groups}, {1, M * Groups});
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        TSTORE(output, quant);
        TSTORE(scales, codes);
        pipe_barrier(PIPE_ALL);
    }
}
