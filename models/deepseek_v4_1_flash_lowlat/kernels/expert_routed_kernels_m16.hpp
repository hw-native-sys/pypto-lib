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

constexpr int RouteIdsPerCacheLine = 64 / sizeof(int32_t);

__aicore__ inline void acquire_route_ids(__gm__ int32_t* ids, int active)
{
    for (int first = 0; first < active; first += RouteIdsPerCacheLine)
        dcci(ids + first, SINGLE_CACHE_LINE);
}

template <int NT>
__aicore__ inline void run_packed_panel(
    __gm__ int64_t* args, int slot, int expert, int k, int n, int width, int within, int col)
{
#ifdef __DAV_CUBE__
    auto* payload = data<F>(args, 0) + slot * M * k;
    auto* scale = data<S>(args, 1) + slot * M * (k / Group);
    auto* weight_scale = data<S>(args, 3) + expert * (k / Group) * n;
    auto* out = data<float>(args, 7) + slot * M * width + within;
    stream_projection<NT>(payload, scale, weight_scale, out, k, n, col, width);
#elif defined(__DAV_VEC__)
    auto* weight = data<uint8_t>(args, 2) + (expert * n + col) * (k / 2);
    stream_weight<NT>(weight, k);
#endif
}

__aicore__ inline void run_packed(__gm__ int64_t* args, __gm__ int32_t* ids, int k, int n, int width,
                                  int begin, int active, int packed_width)
{
    const int band_panels = (packed_width + 255) / 256 + (packed_width % 256 == 192);
    const int panels = (width / packed_width) * band_panels;
    const int workers = get_block_num(args);
    for (int work = get_block_idx(args); work < active * panels; work += workers) {
        const int slot = work / panels;
        const int panel = work % panels;
        const int band = panel / band_panels;
        const int in_band = (panel % band_panels) * 256;
        const int band_col = in_band < packed_width ? in_band : packed_width - 64;
        const int within = band * packed_width + band_col;
        const int nt = panel_width(packed_width - band_col);
        const int expert = ids[slot];
        if (expert < 0) continue;
        if (nt == 256) run_packed_panel<256>(args, slot, expert, k, n, width, within, begin + within);
        else if (nt == 128) run_packed_panel<128>(args, slot, expert, k, n, width, within, begin + within);
        else run_packed_panel<64>(args, slot, expert, k, n, width, within, begin + within);
    }
}

__aicore__ inline void run_routed(__gm__ int64_t* args)
{
    auto* ids = data<int32_t>(args, 4);
    auto* counts = data<int32_t>(args, 5);
    const int k = args[8], n = args[9], width = args[10], begin = args[11], count_index = args[12];
    dcci(counts + count_index, SINGLE_CACHE_LINE);
    const int active = counts[count_index];
    acquire_route_ids(ids, active);
    auto* weight_desc = reinterpret_cast<__gm__ Tensor*>(args[2]);
    if (weight_desc->ndims == 2) {
        run_packed(args, ids, k, n, width, begin, active, args[13]);
        return;
    }
    int paired_panels = (width + Lanes * Panel - 1) / (Lanes * Panel);
    int panels_per_cluster = active * paired_panels < get_block_num(args) ? 1 : Lanes;
    int panel_width = panels_per_cluster * Panel;
    int panels = (width + panel_width - 1) / panel_width;
    const int workers = get_block_num(args);
    for (int work = get_block_idx(args); work < active * panels; work += workers) {
        int slot = work / panels;
        int within = (work % panels) * panel_width;
        int expert = ids[slot];
        if (expert < 0) continue;
        int col = begin + within;
        int panel_end = col + panel_width < begin + width ? col + panel_width : begin + width;
#ifdef __DAV_CUBE__
        Acc<Panel> acc[Lanes];
        TASSIGN(acc[0], 0);
        TASSIGN(acc[1], M * Panel * sizeof(float));
        LoadGMActivation load{data<F>(args, 0) + slot * M * k,
                              data<S>(args, 1) + slot * M * (k / Group), k};
        auto* weight_scale = data<S>(args, 3) + expert * (k / Group) * n;
        project_fp4(acc, weight_scale, k, panel_end, col, load, n);
        auto* out = data<float>(args, 7) + slot * M * width + within;
        for (int lane = 0; lane < Lanes && col + lane * Panel < panel_end; ++lane)
            store_acc<float, Panel>(acc[lane], out + lane * Panel, width);
#elif defined(__DAV_VEC__)
        auto* weight = data<uint8_t>(args, 2) + expert * k * (n / 2);
        NoActivation prepare;
        produce_fp4(weight, k, panel_end, col, prepare, n);
#endif
    }
}
