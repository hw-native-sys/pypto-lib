// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "optionb_native_device.hpp"
#include "kernels/mk_aux_markov_resident.hpp"

#ifdef __DAV_VEC__
#include "optionb_native_generated_draft.hpp"
#endif

namespace dsv41::mk2 {
__aicore__ inline void run_draft_moe(__gm__ int64_t *args, int block, int role)
{
    constexpr int DraftRows = 5, DraftExperts = 128, DraftTop = 3, DraftPanels = DraftExperts / 64;
    Lane lane(args, block, role);
    auto *a = lane.args;
    lane.stamps[0] = get_sys_cnt();
#ifdef __DAV_VEC__
    if (role == 1) {
        mk2_normalize::mk2_rms_entry(lane.packet(a[Collapsed], a[Squares], a[Gamma], a[Active], a[Normalized],
            a[InputPayload], a[InputScales], DraftRows, 1, __builtin_bit_cast(uint32_t, 0.000001f)));
    } else {
        stage_shared_weights(lane);
    }
#endif
    lane.join(1);
#ifdef __DAV_CUBE__
    if (block < 4 * DraftPanels) {
        const int split = block / DraftPanels;
        const int col = block % DraftPanels * 64;
        mk2_gate_cube::score_panel<64, DraftPanels>(data<bfloat16_t>(a, Normalized),
            data<bfloat16_t>(a, RouterWeight) + col * Width,
            data<float>(a, GateParts) + split * M * DraftExperts + col, split * (Width / 4));
    }
    if (block < SharedProjectionTiles) {
        mk2_shared_cube::mk2_shared_w13_entry(lane.packet(a[InputPayload], a[InputScales], a[SharedW1], a[SharedS1],
            a[SharedW3], a[SharedS3], a[SharedGate], a[SharedUp], Width, SharedWidth));
    }
#endif
    lane.join(2);
#ifdef __DAV_VEC__
    if (role == 1) {
        if (block == Router) {
            mk2_route::mk2_route_entry(lane.packet(a[GateParts], a[Bias], a[Active], a[Ids], a[Weights], a[ExpertIds],
                a[Counts], a[Tokens], a[RouteWeights], a[Reverse], DraftRows, DraftExperts, DraftTop, RouteSlots, 0,
                __builtin_bit_cast(uint32_t, 1.5f), 8, lane.rank));
        } else if (block < SharedWidth / KTile) {
            mk2_shared_activation::mk2_shared_activate_entry(lane.packet(a[SharedGate], a[SharedUp], a[Ones],
                a[Active], a[SharedPayload], a[SharedScales], SharedWidth, 288));
        }
    }
#endif
    lane.join(3);
#ifdef __DAV_VEC__
    NzLut lut;
    TASSIGN(lut, NzLutUb);
    init_nz_lut(lut.data());
#endif
    routed_up(lane);
#ifdef __DAV_CUBE__
    if (block < SharedDownTiles) {
        mk2_shared_down::mk2_shared_w2_entry(lane.packet(a[SharedPayload], a[SharedScales], a[SharedW2],
            a[SharedS2], a[SharedOutput], Width));
    }
#endif
    lane.join(4);
    w2_continuous_entry(lane.packet(a[RoutedPayload], a[RoutedScales], a[RoutedW2], a[RoutedS2],
        a[ExpertIds], a[Counts], a[Reverse], a[SharedOutput], a[Wire], RoutedWidth, Width, RouteSlots,
        LocalWidth, DraftRows, DraftTop, 1));
    lane.complete();
}
} // namespace dsv41::mk2

namespace optionb {
using dsv41::aux::pointer;

#ifdef __DAV_VEC__
#define get_block_idx(args) get_block_idx()
#define get_block_num(args) 6
namespace draft_publish {
#define kernel_entry optionb_draft_publish
#include "kernels/window_publish.cpp"
#undef kernel_entry
}
#undef get_block_idx
#undef get_block_num
#endif

struct DraftArgs {
    dsv41::aux::Mesh main;
    uint64_t stage;
    uint64_t main_quant;
    uint64_t main_project;
    uint64_t main_partial;
    uint64_t main_gather;
    uint64_t main_rms;
    uint64_t context_quant;
    uint64_t context_project[3];
    uint64_t context_publish[3];
    uint64_t embed;
    uint64_t identity;
    uint64_t layers;
    uint64_t head;
    uint64_t markov;
    uint64_t enabled;
};
static_assert(sizeof(DraftArgs) == 200);

struct DraftMoe {
    __aicore__ inline void operator()(__gm__ int64_t *args, int cluster, int role) const
    {
        dsv41::mk2::run_draft_moe(args, cluster, role);
    }
};

__aicore__ inline void run_draft(const __gm__ DraftArgs &a, int cluster, int role,
                                uint64_t &body, uint64_t &head, uint64_t &markov)
{
    auto *enabled = pointer<int32_t>(a.enabled);
    dcci(enabled, SINGLE_CACHE_LINE);
    if (*enabled != 1) return;
    const auto start = get_sys_cnt();
#ifdef __DAV_VEC__
    draft_staging::optionb_draft_staging(pointer<int64_t>(a.stage));
    if (role == 2 && cluster == 0) draft_identity::optionb_draft_identity(pointer<int64_t>(a.identity));
#endif
    join();
#ifdef __DAV_VEC__
    if (role == 1) dsv41::aux::engram_quant::optionb_engram_quant(pointer<int64_t>(a.main_quant));
    if (role == 2 && cluster < 5) draft_embed::optionb_draft_embed(pointer<int64_t>(a.embed));
#endif
    join();
#ifdef __DAV_CUBE__
    dsv41::aux::engram_project::optionb_engram_project(pointer<int64_t>(a.main_project));
#endif
    join();
#ifdef __DAV_VEC__
    if (role == 2)
        dsv41::aux::send<1920>(a.main, pointer<int32_t>(a.main_partial), a.main.phase, cluster);
    if (role == 1 && cluster < 8) {
        if (cluster == a.main.rank || dsv41::aux::wait_peer(a.main, a.main.phase, cluster, cluster))
            draft_gather::optionb_draft_gather(pointer<int64_t>(a.main_gather));
    }
#endif
    join();
#ifdef __DAV_VEC__
    if (role == 1 && cluster < 16) draft_rms::optionb_draft_rms(pointer<int64_t>(a.main_rms));
#endif
    join();
#ifdef __DAV_VEC__
    if (role == 1) dsv41::aux::engram_quant::optionb_engram_quant(pointer<int64_t>(a.context_quant));
#endif
    join();
    for (int layer = 0; layer < 3; ++layer) {
#ifdef __DAV_CUBE__
        dsv41::aux::engram_project::optionb_engram_project(pointer<int64_t>(a.context_project[layer]));
#endif
        join();
#ifdef __DAV_VEC__
        if (role == 1 && cluster < 6)
            draft_publish::optionb_draft_publish(pointer<int64_t>(a.context_publish[layer]));
#endif
        join();
    }
    const auto *layers = pointer<const LayerPacket>(a.layers);
    for (int layer = 0; layer < 3; ++layer) {
        run_layer(layers[layer], cluster, role, FullAttention{}, DraftMoe{}, 5);
    }
    const auto lm = get_sys_cnt();
    dsv41::aux::run_lm_head(*pointer<const dsv41::aux::LmHeadArgs>(a.head));
    const auto sampling = get_sys_cnt();
    dsv41::aux::run_markov(*pointer<const dsv41::aux::MarkovArgs>(a.markov));
    body = lm - start;
    head = sampling - lm;
    markov = get_sys_cnt() - sampling;
}
} // namespace optionb
