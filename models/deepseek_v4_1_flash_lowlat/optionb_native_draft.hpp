// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "optionb_native_unified.hpp"
#include "kernels/mk_aux_markov_resident.hpp"

#ifdef __DAV_VEC__
#include "optionb_native_generated_draft.hpp"
#endif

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
static_assert(sizeof(DraftArgs) == 192);

__aicore__ inline void run_draft(const __gm__ DraftArgs &a, int cluster, int role,
                                uint64_t &body, uint64_t &head, uint64_t &markov, uint64_t &context, uint64_t notice, uint32_t epoch, uint64_t squares)
{
    auto *enabled = pointer<int32_t>(a.enabled);
    dcci(enabled, SINGLE_CACHE_LINE);
    if (*enabled != 1) return;
    const auto start = get_sys_cnt();
#ifdef __DAV_VEC__
    if (role == 2 && cluster == 0) draft_identity::optionb_draft_identity(pointer<int64_t>(a.identity));
    if (role == 2 && cluster < 5) draft_embed::optionb_draft_embed(pointer<int64_t>(a.embed));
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
    dsv41::aux::engram_quant_parallel::optionb_engram_quant_parallel(pointer<int64_t>(a.context_quant));
#endif
    join();
    for (int layer = 0; layer <= 3; ++layer) {
#ifdef __DAV_CUBE__
        if (layer < 3)
            dsv41::aux::engram_project::optionb_engram_project(pointer<int64_t>(a.context_project[layer]));
#endif
#ifdef __DAV_VEC__
        if (layer > 0 && role == 1 && cluster < 6)
            draft_publish::optionb_draft_publish(pointer<int64_t>(a.context_publish[layer - 1]));
#endif
        join();
    }
    context = get_sys_cnt() - start;
    const auto *layers = pointer<const ResidentLayerPacket>(a.layers);
    for (int layer = 0; layer < 3; ++layer) {
        const uint64_t next = layers[layer].next_norm ? layers[layer + 1].base.mk1 : 0;
        resident_layer<5, 128>(layers[layer], cluster, role, notice, epoch + 2 * layer,
                                  squares, NoSourceBridge{}, 0, 0, next);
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
