// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once
#include "expert_routed_mxfp4_m16.hpp"

using namespace dsv41;

namespace {
constexpr int ActivationReady = 5;
constexpr int ActivationFree = 6;

#ifdef __DAV_CUBE__
struct IndexedActivation {
    __aicore__ inline void operator()(MatNZ<F, M, KTile>&, MatAS<KTile>&, int)
    {
        wait_intra_block(PIPE_MTE1, ActivationReady);
    }
    __aicore__ inline void release() { set_intra_block(PIPE_MTE1, ActivationFree); }
};
#endif

#ifdef __DAV_VEC__
struct PrepareIndexedActivation {
    __gm__ F* payload;
    __gm__ uint8_t* scales;
    __gm__ int32_t* tokens;
    int rows;
    int k;

    __aicore__ inline void operator()(int offset)
    {
        using Row = Tile<TileType::Vec, int8_t, 1, KTile>;
        using ND = Tile<TileType::Vec, int8_t, M, KTile>;
        using NZ = Tile<TileType::Vec, int8_t, M, KTile, BLayout::ColMajor, M, KTile,
                        SLayout::RowMajor, 512, PadValue::Null, CompactMode::RowPlusOne>;
        using Codes = Tile<TileType::Vec, int8_t, 1, M * Groups>;
        using GlobalRow = GlobalTensor<int8_t, Shape<1, 1, 1, 1, KTile>, pto::Stride<1, 1, 1, 1, 1>>;
        using GlobalCodes = GlobalTensor<uint8_t, Shape<1, 1, 1, 1, M * Groups>, pto::Stride<1, 1, 1, 1, 1>>;
        Row row;
        ND nd;
        NZ nz;
        Codes packed_codes, out_codes;
        Tile<TileType::Vec, uint8_t, 1, M * Groups> raw_codes;
        TASSIGN(nd, 8192);
        TASSIGN(nz, 9216);
        TASSIGN(packed_codes, 10304);
        TASSIGN(raw_codes, 10304);
        TASSIGN(out_codes, 10336);
        TEXPANDS(nd, static_cast<int8_t>(0));
        TEXPANDS(out_codes, static_cast<int8_t>(ScaleOne));
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
        GlobalCodes sg(scales + offset / Group * M);
        TLOAD(raw_codes, sg);
        dcci(tokens, SINGLE_CACHE_LINE);
        for (int r = 0; r < rows; ++r) {
            int token = tokens[r];
            TASSIGN(row, 8192 + r * KTile);
            GlobalRow source(reinterpret_cast<__gm__ int8_t*>(payload) + token * k + offset);
            TLOAD(row, source);
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID6);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID6);
        for (int r = 0; r < rows; ++r) {
            int token = tokens[r];
            out_codes.SetValue(2 * r, packed_codes.GetValue(2 * token));
            out_codes.SetValue(2 * r + 1, packed_codes.GetValue(2 * token + 1));
        }
        TMOV(nz, nd);
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID6);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID6);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
        MatNZ<int8_t, M, KTile> a;
        Tile<TileType::Mat, int8_t, 1, M * Groups> code;
        TASSIGN(a, AData);
        TASSIGN(code, AScale);
        TINSERT(a, nz, 0, 0);
        TINSERT(code, out_codes, 0, 0);
        set_intra_block(PIPE_MTE3, ActivationReady);
        wait_intra_block(PIPE_MTE3, ActivationFree);
        pipe_barrier(PIPE_ALL);
    }
};
#endif
}  // namespace

template <bool W13>
__aicore__ inline void run_routed(__gm__ int64_t* args)
{
    auto* a = data<F>(args, 0);
    auto* asc = data<uint8_t>(args, 1);
    auto* b = data<uint8_t>(args, 2);
    auto* bsc = data<S>(args, 3);
    auto* ids = data<int32_t>(args, 4);
    auto* counts = data<int32_t>(args, 5);
    auto* tokens = data<int32_t>(args, 6);
    constexpr int ScalarBase = W13 ? 11 : 8;
    int k = args[ScalarBase], n = args[ScalarBase + 1];
    int width = args[ScalarBase + 2], begin = args[ScalarBase + 3];
    int count_index = args[ScalarBase + 4];
    dcci(counts + count_index, SINGLE_CACHE_LINE);
    int active = counts[count_index];
    int projections = W13 ? 2 : 1;
    int paired_panels = (width + Lanes * Panel - 1) / (Lanes * Panel);
    int panels_per_cluster = active * projections * paired_panels < get_block_num(args) ? 1 : Lanes;
    int panel_width = panels_per_cluster * Panel;
    int panels = (width + panel_width - 1) / panel_width;
    int items_per_slot = projections * panels;
    for (int work = get_block_idx(args); work < active * items_per_slot; work += get_block_num(args)) {
        int slot = work / items_per_slot;
        int within = (work % panels) * panel_width;
        bool up = W13 && (work / panels) % 2 != 0;
        dcci(ids + slot, SINGLE_CACHE_LINE);
        int expert = ids[slot];
        if (expert < 0) continue;
        int col = begin + within;
        int panel_end = col + panel_width < begin + width ? col + panel_width : begin + width;
#ifdef __DAV_CUBE__
        Acc<Panel> acc[Lanes];
        TASSIGN(acc[0], 0);
        TASSIGN(acc[1], M * Panel * sizeof(float));
        if constexpr (W13) {
            IndexedActivation load;
            auto* weight_scale = up ? data<S>(args, 9) : bsc;
            project_fp4(acc, weight_scale + expert * (k / Group) * n, k, panel_end, col, load, n);
            auto* out = data<bfloat16_t>(args, up ? 10 : 7) + slot * M * width + within;
            for (int lane = 0; lane < Lanes && col + lane * Panel < panel_end; ++lane) {
                store_acc<bfloat16_t, Panel>(acc[lane], out + lane * Panel, width);
            }
        } else {
            LoadGMActivation load{a + slot * M * k,
                                  reinterpret_cast<__gm__ S*>(asc + slot * M * (k / Group)), k};
            project_fp4(acc, bsc + expert * (k / Group) * n, k, panel_end, col, load, n);
            auto* out = data<float>(args, 7) + slot * M * width + within;
            for (int lane = 0; lane < Lanes && col + lane * Panel < panel_end; ++lane) {
                store_acc<float, Panel>(acc[lane], out + lane * Panel, width);
            }
        }
#elif defined(__DAV_VEC__)
        auto* weight = (up ? data<uint8_t>(args, 8) : b) + expert * k * (n / 2);
        if constexpr (W13) {
            dcci(counts + slot, SINGLE_CACHE_LINE);
            PrepareIndexedActivation prepare{a, asc, tokens + slot * M, counts[slot], k};
            produce_fp4(weight, k, panel_end, col, prepare, n);
        } else {
            NoActivation prepare;
            produce_fp4(weight, k, panel_end, col, prepare, n);
        }
#endif
    }
}
