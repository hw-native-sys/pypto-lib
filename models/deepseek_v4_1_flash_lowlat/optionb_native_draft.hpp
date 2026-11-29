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
    constexpr int Rows = 6, Shard = 640, Width = 5120;
    constexpr int Words = Rows * Shard * sizeof(bfloat16_t) / sizeof(int32_t);
    const auto &mesh = a.main;
    if (block < 8 || block >= 16) return;
    const int peer = block - 8;
    auto *own = pointer<bfloat16_t>(a.main_partial);
    auto *slot = dsv41::aux::payload_slot<Words>(mesh, mesh.phase, peer);
    const bool local = peer == mesh.rank;
    if (!local && !dsv41::aux::wait_peer(mesh, mesh.phase, peer, block)) return;
    auto *source = local ? own : reinterpret_cast<__gm__ bfloat16_t *>(dsv41::aux::peer_address(slot, mesh, peer));

    Tile<TileType::Vec, bfloat16_t, Rows, Shard> tile;
    TASSIGN(tile, 0);
    dsv41::GM<bfloat16_t, Rows, Shard> src(source, {Rows, Shard}, {Rows, Shard});
    TLOAD<TLoadL2Hint::NotAllocDrop>(tile, src);
    PtoSetWaitFlag<PIPE_MTE2, PIPE_MTE3>();
    dsv41::GM<bfloat16_t, Rows, Shard> dst(pointer<bfloat16_t>(a.main_full) + peer * Shard,
                                          {Rows, Shard}, {Rows, Width});
    TSTORE(dst, tile);
    if (local) {
        // One owner copies the complete shard to the rank-symmetric window
        // before any peer may load it.
        dsv41::GM<bfloat16_t, Rows, Shard> published(reinterpret_cast<__gm__ bfloat16_t *>(slot),
                                                    {Rows, Shard}, {Rows, Shard});
        TSTORE<TStoreL2Hint::NotAllocClean>(published, tile);
        pipe_barrier(PIPE_MTE3);
        dsb(DSB_DDR);
        auto *flag = dsv41::aux::flag_slot(mesh, mesh.phase, mesh.rank);
        for (int receiver = 0; receiver < mesh.ranks; ++receiver) {
            if (receiver == mesh.rank) continue;
            dsv41::GM<int32_t, 1, 1> ready(dsv41::aux::peer_address(flag, mesh, receiver));
            pto::comm::TNOTIFY(ready, mesh.epoch, pto::comm::NotifyOp::Set);
        }
    }
    pipe_barrier(PIPE_MTE3);
}
#endif

__aicore__ inline void run_draft(const __gm__ DraftArgs &a, int cluster, int role,
                                uint64_t &body, uint64_t &head, uint64_t &markov, uint64_t &context, uint64_t notice, uint32_t epoch, uint64_t squares)
{
    auto *enabled = pointer<int32_t>(a.enabled);
    dcci(enabled, SINGLE_CACHE_LINE);
    const int mode = *enabled;
    if (mode == dsv41::DraftDisabled) return;
    const auto& markov_args = *pointer<const dsv41::aux::MarkovArgs>(a.markov);
    const bool stream_first = mode == dsv41::DraftPropose;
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
    if (stream_first && role == 2 && cluster == 0) {
        pipe_barrier(PIPE_ALL);
        dsv41::aux::markov_embed(markov_args, 0);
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
    if (mode == dsv41::DraftSeedContext) {
        join();
    } else {
#ifdef __DAV_VEC__
        // Vector setup needs the embeddings and context. Cube joins the
        // same work at the first resident layer's input preparation.
        dsb(DSB_DDR);
        pto::SYNCALL<pto::SyncCoreType::AIVOnly>();
#endif
    }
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
    const auto& lm_args = *pointer<const dsv41::aux::LmHeadArgs>(a.head);
    if (stream_first) {
        dsv41::aux::run_lm_head(lm_args, a.head_slabs,
                               dsv41::aux::DraftFirstMarkov{pointer<int64_t>(markov_args.score[0])});
    } else {
        dsv41::aux::run_lm_head(lm_args, a.head_slabs);
    }
    const auto sampling = get_sys_cnt();
    dsv41::aux::run_markov(markov_args, stream_first);
    body = lm - start;
    head = sampling - lm;
    markov = get_sys_cnt() - sampling;
}
} // namespace optionb
