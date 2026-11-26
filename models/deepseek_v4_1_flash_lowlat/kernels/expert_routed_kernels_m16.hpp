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
#include "routed_panels.hpp"

using namespace dsv41;

template <bool W13, int NT>
__aicore__ inline void run_packed_panel(
    __gm__ int64_t* args, int slot, int expert, int k, int n,
    int width, int within, int col, bool up)
{
#ifdef __DAV_CUBE__
    auto* payload = data<F>(args, 0) + slot * M * k;
    auto* scale = data<S>(args, 1) + slot * M * (k / Group);
    auto* weight_scale = data<S>(args, up ? 9 : 3) + expert * (k / Group) * n;
    if constexpr (W13) {
        auto* out = data<bfloat16_t>(args, up ? 10 : 7) + slot * M * width + within;
        stream_projection<NT>(payload, scale, weight_scale, out, k, n, col, width);
    } else {
        auto* out = data<float>(args, 7) + slot * M * width + within;
        stream_projection<NT>(payload, scale, weight_scale, out, k, n, col, width);
    }
#elif defined(__DAV_VEC__)
    auto* weight = data<uint8_t>(args, up ? 8 : 2) + (expert * n + col) * (k / 2);
    stream_weight<NT>(weight, k);
#endif
}

template <bool W13>
__aicore__ inline void run_packed(__gm__ int64_t* args, int k, int n, int width, int begin, int active, int packed_width)
{
    auto* ids = data<int32_t>(args, 4);
    const int band_panels = (packed_width + 255) / 256 + (packed_width % 256 == 192);
    const int panels = (width / packed_width) * band_panels;
    const int projections = W13 ? 2 : 1;
    for (int work = get_block_idx(args); work < active * projections * panels; work += get_block_num(args)) {
        const int slot = work / (projections * panels);
        const bool up = W13 && (work / panels) % 2 != 0;
        const int panel = work % panels;
        const int band = panel / band_panels;
        const int in_band = (panel % band_panels) * 256;
        const int band_col = in_band < packed_width ? in_band : packed_width - 64;
        const int within = band * packed_width + band_col;
        const int nt = panel_width(packed_width - band_col);
        dcci(ids + slot, SINGLE_CACHE_LINE);
        const int expert = ids[slot];
        if (expert < 0) continue;
        if (nt == 256) run_packed_panel<W13, 256>(args, slot, expert, k, n, width, within, begin + within, up);
        else if (nt == 128) run_packed_panel<W13, 128>(args, slot, expert, k, n, width, within, begin + within, up);
        else run_packed_panel<W13, 64>(args, slot, expert, k, n, width, within, begin + within, up);
    }
}

template <bool W13>
__aicore__ inline void run_routed(__gm__ int64_t* args)
{
    auto* a = data<F>(args, 0);
    auto* asc = data<uint8_t>(args, 1);
    auto* b = data<uint8_t>(args, 2);
    auto* bsc = data<S>(args, 3);
    auto* ids = data<int32_t>(args, 4);
    auto* counts = data<int32_t>(args, 5);
    constexpr int ScalarBase = W13 ? 11 : 8;
    int k = args[ScalarBase], n = args[ScalarBase + 1];
    int width = args[ScalarBase + 2], begin = args[ScalarBase + 3];
    int count_index = args[ScalarBase + 4];
    dcci(counts + count_index, SINGLE_CACHE_LINE);
    int active = counts[count_index];
    auto* weight_desc = reinterpret_cast<__gm__ Tensor*>(args[2]);
    if (weight_desc->ndims == 2) {
        const int packed_width = W13 ? width : args[ScalarBase + 5];
        run_packed<W13>(args, k, n, width, begin, active, packed_width);
        return;
    }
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
            LoadGMActivation load{a + slot * M * k,
                                  reinterpret_cast<__gm__ S*>(asc + slot * M * (k / Group)), k};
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
        NoActivation prepare;
        produce_fp4(weight, k, panel_end, col, prepare, n);
#endif
    }
}
