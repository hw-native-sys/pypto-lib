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
#include "kernels/phase2_codec.hpp"

#ifdef __DAV_VEC__
#include "optionb_native_generated_draft.hpp"
#endif

namespace optionb {
using dsv41::aux::pointer;

#ifdef __DAV_VEC__
#define get_block_idx(args) (get_block_idx() % 6)
#define get_block_num(args) 6
namespace draft_publish {
#define kernel_entry optionb_draft_publish
#include "kernels/window_publish.cpp"
#undef kernel_entry
}
#undef get_block_idx
#undef get_block_num
#endif

#if defined(__DAV_CUBE__) && defined(DSPARK_OPTIONB_DRAFT_LOOKAHEAD)
namespace draft_context_project {
using ::dsv41::GM;
#define get_block_idx(args) (get_block_idx() % 8)
#define get_block_num(args) 8
#define kernel_entry project
#include "kernels/mxfp8_projection_m16.cpp"
#undef kernel_entry
#undef get_block_idx
#undef get_block_num
}
#endif

#if defined(__DAV_VEC__) && defined(DSPARK_OPTIONB_DRAFT_LOOKAHEAD)
namespace draft_context_quant {
using ::dsv41::GM;
#define get_block_idx(args) (2 * get_block_idx() + get_subblockid() - 1)
#define get_block_num(args) 63
#define kernel_entry quantize
#include "kernels/activation_mxfp8_m16.cpp"
#undef kernel_entry
#undef get_block_idx
#undef get_block_num
}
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
    uint64_t main_full;
    uint64_t main_rms_all;
    uint64_t context_quant_all;
    uint64_t head_slabs;
};
static_assert(sizeof(DraftArgs) == 224);

#ifdef DSPARK_OPTIONB_DRAFT_LOOKAHEAD
struct DraftDuringAccept {
    uint64_t packet;

    __aicore__ inline void prepare(int, int) const
    {
#ifdef __DAV_VEC__
        if (packet) {
            const auto &a = *pointer<const DraftArgs>(packet);
            draft_context_quant::quantize(pointer<int64_t>(a.context_quant_all));
        }
#endif
    }

    __aicore__ inline void project(int block, int) const
    {
#ifdef __DAV_CUBE__
        if (packet && block < 24) {
            const auto &a = *pointer<const DraftArgs>(packet);
            draft_context_project::project(pointer<int64_t>(a.context_project[block / 8]));
        }
#endif
    }
};
#endif

#if defined(__DAV_VEC__) && defined(DSPARK_OPTIONB_DRAFT_LOOKAHEAD)
__aicore__ inline void draft_exchange(const __gm__ DraftArgs &a, int block)
{
    using namespace pto;
    const auto &mesh = a.main;
    if (block < 7) {
        dsv41::aux::send<1920>(mesh, pointer<int32_t>(a.main_partial), mesh.phase, block);
    } else if (block >= 8 && block < 16) {
        const int peer = block - 8;
        if (peer != mesh.rank && !dsv41::aux::wait_peer(mesh, mesh.phase, peer, block)) return;
        auto *source = peer == mesh.rank ? pointer<bfloat16_t>(a.main_partial)
            : reinterpret_cast<__gm__ bfloat16_t *>(dsv41::aux::payload_slot<1920>(mesh, mesh.phase, peer));
        Tile<TileType::Vec, bfloat16_t, 6, 640> tile;
        TASSIGN(tile, 0);
        dsv41::GM<bfloat16_t, 6, 640> src(source, {6, 640}, {6, 640});
        dsv41::GM<bfloat16_t, 6, 640> dst(pointer<bfloat16_t>(a.main_full) + peer * 640, {6, 640}, {6, 5120});
        TLOAD<TLoadL2Hint::NotAllocDrop>(tile, src);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        TSTORE(dst, tile);
        pipe_barrier(PIPE_ALL);
    }
}
#endif

__aicore__ inline void run_draft(const __gm__ DraftArgs &a, int cluster, int role,
                                uint64_t &body, uint64_t &head, uint64_t &markov, uint64_t &context, uint64_t notice, uint32_t epoch, uint64_t squares)
{
    auto *enabled = pointer<int32_t>(a.enabled);
    dcci(enabled, SINGLE_CACHE_LINE);
    const int mode = *enabled;
    if (mode == dsv41::DraftDisabled) return;
    const auto start = get_sys_cnt();
    const auto *layers = pointer<const ResidentLayerPacket>(a.layers);
#if defined(__DAV_CUBE__) && defined(DSPARK_OPTIONB_EARLY_SETUP)
    prime_attention(layers[0].base.mk1, cluster);
#endif
#ifdef __DAV_VEC__
    if (role == 2 && cluster == 0) draft_identity::optionb_draft_identity(pointer<int64_t>(a.identity));
    if (role == 2 && cluster < 5) {
#ifdef DSPARK_OPTIONB_WIDE_EMBED
        embed_row(pointer<int64_t>(a.embed), cluster);
#else
        draft_embed::optionb_draft_embed(pointer<int64_t>(a.embed));
#endif
    }
#endif
#ifndef DSPARK_OPTIONB_DRAFT_LOOKAHEAD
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
#endif
#ifdef DSPARK_OPTIONB_DRAFT_LOOKAHEAD
#ifdef __DAV_VEC__
    if (cluster < 18 && role == 1)
        draft_publish::optionb_draft_publish(pointer<int64_t>(a.context_publish[cluster / 6]));
#endif
    join();
#else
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
#endif
    context = get_sys_cnt() - start;
    if (mode == dsv41::DraftSeedContext) {
        body = context;
        return;
    }
    for (int layer = 0; layer < 3; ++layer) {
        const uint64_t next = layers[layer].next_norm ? layers[layer + 1].base.mk1 : 0;
#ifdef DSPARK_OPTIONB_EARLY_SETUP
        const bool primed = layer == 0;
#else
        constexpr bool primed = false;
#endif
        resident_layer<5, 128>(layers[layer], cluster, role, notice, epoch + 2 * layer,
                                  squares, NoSourceBridge{}, 0, 0, next, {}, primed);
    }
    const auto lm = get_sys_cnt();
    dsv41::aux::run_lm_head(*pointer<const dsv41::aux::LmHeadArgs>(a.head), a.head_slabs);
    const auto sampling = get_sys_cnt();
    dsv41::aux::run_markov(*pointer<const dsv41::aux::MarkovArgs>(a.markov));
    body = lm - start;
    head = sampling - lm;
    markov = get_sys_cnt() - sampling;
}
} // namespace optionb
