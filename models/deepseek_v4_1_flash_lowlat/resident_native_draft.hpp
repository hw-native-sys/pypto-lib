// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "resident_native_unified.hpp"
#include "kernels/mk_aux_markov_resident.hpp"
#include "kernels/phase2_codec.hpp"

#ifdef __DAV_VEC__
#include "resident_native_generated_draft.hpp"
#endif

namespace resident {
using dsv41::aux::pointer;

#if defined(__DAV_VEC__) && defined(DSPARK_RESIDENT_PYPTO_LEAVES)
__aicore__ inline void prepare_draft_context(__gm__ int64_t *args, int row)
{
    set_atomic_none();
    set_mask_norm();
    set_vector_mask(-1, -1);
    ::pypto_direct::draft_context_rms(
        dsv41::data<int32_t>(args, 0), dsv41::data<bfloat16_t>(args, 1),
        dsv41::data<bfloat16_t>(args, 2), dsv41::data<bfloat16_t>(args, 3), row);
}
#endif

#ifdef __DAV_VEC__
#define get_block_idx(args) (get_block_idx() % 6)
#define get_block_num(args) 6
namespace draft_publish {
#define kernel_entry resident_draft_publish
#include "kernels/window_publish.cpp"
#undef kernel_entry
}
#undef get_block_idx
#undef get_block_num
#endif

#if defined(__DAV_CUBE__) && defined(DSPARK_RESIDENT_DRAFT_LOOKAHEAD)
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

#if defined(__DAV_VEC__) && defined(DSPARK_RESIDENT_DRAFT_LOOKAHEAD)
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

#ifdef DSPARK_RESIDENT_DRAFT_LOOKAHEAD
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
        if (packet) {
            const auto &a = *pointer<const DraftArgs>(packet);
            if (block < 24) draft_context_project::project(pointer<int64_t>(a.context_project[block / 8]));
            pipe_barrier(PIPE_ALL);
            // The whole-cycle Draft packet and its Accept packet are bound together.
            prime_attention(pointer<const ResidentLayerPacket>(a.layers)[0].base.mk1, block);
        }
#endif
    }
};
#endif

#if defined(__DAV_VEC__) && defined(DSPARK_RESIDENT_DRAFT_LOOKAHEAD)
__aicore__ __attribute__((noinline)) void draft_exchange(const __gm__ DraftArgs &a, int block)
{
    using namespace pto;
    using namespace dsv41::aux;
    constexpr int Rows = 6, Shard = 640, Width = 5120;
    constexpr int Words = Rows * Shard * sizeof(bfloat16_t) / sizeof(int32_t);
    const auto &mesh = a.main;
    if (block < 8 || block >= 16) return;
    const int peer = block - 8;
    auto *own = pointer<bfloat16_t>(a.main_partial);
    auto *slot = dsv41::aux::payload_slot<Words>(mesh, mesh.phase, peer);
    const bool local = peer == mesh.rank;
    if (!local && !dsv41::aux::wait_aux_peer(mesh, mesh.phase, peer, block)) return;
    if (!local) PtoSetWaitFlag<PIPE_S, PIPE_MTE2>();
    auto *source = local ? own : reinterpret_cast<__gm__ bfloat16_t *>(dsv41::aux::peer_address(slot, mesh, peer));

#ifdef DSPARK_RESIDENT_PYPTO_LEAVES
    ::pypto_direct::draft_context_gather(source, pointer<bfloat16_t>(a.main_full),
                                         reinterpret_cast<__gm__ bfloat16_t *>(slot), peer * Shard, local);
#else
    Tile<TileType::Vec, bfloat16_t, Rows, Shard> tile;
    TASSIGN(tile, 0);
    dsv41::GM<bfloat16_t, Rows, Shard> src(source, {Rows, Shard}, {Rows, Shard});
    TLOAD<TLoadL2Hint::NotAllocKeep>(tile, src);
    PtoSetWaitFlag<PIPE_MTE2, PIPE_MTE3>();
    dsv41::GM<bfloat16_t, Rows, Shard> dst(pointer<bfloat16_t>(a.main_full) + peer * Shard,
                                          {Rows, Shard}, {Rows, Width});
    TSTORE(dst, tile);
#endif
    if (local) {
        // One owner copies the complete shard to the rank-symmetric window
        // before any peer may load it.
#ifndef DSPARK_RESIDENT_PYPTO_LEAVES
        constexpr uint8_t WtShare = 12;  // asc_store_l2_cache_mode::WT_SHARE_FIRST_VICTIM
        pto_copy_ubuf_to_gm_align_v2(reinterpret_cast<__gm__ bfloat16_t *>(slot), (__ubuf__ bfloat16_t *)tile.data(),
                                     0, Rows, Shard * sizeof(bfloat16_t), WtShare,
                                     Shard * sizeof(bfloat16_t), Shard * sizeof(bfloat16_t));
#endif
        pipe_barrier(PIPE_ALL);
        dsb(DSB_DDR);
        auto* flag = flag_slot(mesh, mesh.phase, mesh.rank);
        for (int link = 0; link < mesh.ranks - 1; ++link) {
            const int receiver = link + (link >= mesh.rank);
            dsv41::GM<int32_t, 1, 1> ready(peer_address(flag, mesh, receiver));
            pto::comm::TNOTIFY(ready, static_cast<int32_t>(mesh.epoch), pto::comm::NotifyOp::Set);
        }
    }
    retire_aux_stores();
}
#endif

#ifdef __DAV_VEC__
using DraftEmbed = pto::Tile<pto::TileType::Vec, float, 1, 5120>;

__tf__ __aicore__ inline void draft_embedding_squares(DraftEmbed::TileDType __in__ embedding,
                                                     resident_prepare::Reduced::TileDType __out__ output)
{
    auto *value = (__ubuf__ float *)__cce_get_tile_ptr(embedding);
    auto *result = (__ubuf__ float *)__cce_get_tile_ptr(output);
    __VEC_SCOPE__ {
        const auto full = pset_b32(PAT_ALL);
        RegTensor<float> sums, chunk, square, zero;
        vbr(sums, 0.0f);
        vbr(zero, 0.0f);
        for (uint16_t col = 0; col < 5120; col += 64) {
            vlds(chunk, value, col, NORM);
            vmul(square, chunk, chunk, full, MODE_ZEROING);
            vadd(sums, sums, square, full, MODE_ZEROING);
        }
        vcadd(sums, sums, full, MODE_ZEROING);
        vsel(sums, sums, zero, pset_b32(PAT_VL1));
        vsts(sums, result, 0, NORM_B32, pset_b32(PAT_VL32));
    }
}

__aicore__ inline void prepare_draft_embedding(__gm__ int64_t *args, __gm__ const uint64_t *input, int row)
{
    using namespace pto;
    constexpr int Width = 5120, Streams = 4, Vocab = 129280;
    auto *ids = dsv41::data<uint32_t>(args, 0);
    const int id = static_cast<int32_t>(__builtin_cce_ld_dev(ids + row, 0));
    const int token = id < 0 ? 0 : id < Vocab ? id : Vocab - 1;
    auto *weights = dsv41::data<bfloat16_t>(args, 2);
    auto *residual = pointer<float>(input[0]) + row * Streams * Width;
    auto *collapsed = pointer<float>(input[2]) + row * Width;
    auto *statistics = pointer<float>(input[3]) + row * 32;
    Tile<TileType::Vec, bfloat16_t, 1, Width> word;
    DraftEmbed value;
    resident_prepare::Reduced sums;
    TASSIGN(word, 0);
    TASSIGN(value, Width * sizeof(bfloat16_t));
    TASSIGN(sums, Width * (sizeof(bfloat16_t) + sizeof(float)));
    dsv41::GM<bfloat16_t, 1, Width> source(weights + token * Width);
    TLOAD(word, source);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    // The initial HC coefficient selects stream zero. All four streams start equal.
#ifdef DSPARK_RESIDENT_PYPTO_LEAVES
    static_assert(Width * sizeof(bfloat16_t) == ::pypto_direct::prepare_embedding_offsets[1]);
    static_assert(Width * (sizeof(bfloat16_t) + sizeof(float)) == ::pypto_direct::prepare_embedding_offsets[2]);
    ::pypto_direct::prepare_embedding(reinterpret_cast<__ubuf__ bfloat16_t *>(word.data()));
#else
    TCVT(value, word, RoundMode::CAST_NONE);
    draft_embedding_squares(value.data(), sums.data());
#endif
#ifdef DSPARK_RESIDENT_PYPTO_LEAVES
    static_assert(::pypto_direct::draft_embedding_publish_ub_offsets[0] == ::pypto_direct::prepare_embedding_offsets[1]);
    static_assert(::pypto_direct::draft_embedding_publish_ub_offsets[1] == ::pypto_direct::prepare_embedding_offsets[2]);
    ::pypto_direct::draft_embedding_publish(residual, collapsed, statistics);
#else
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    for (int channel = 0; channel < Streams; ++channel) {
        dsv41::GM<float, 1, Width> out(residual + channel * Width);
        TSTORE(out, value);
    }
    dsv41::GM<float, 1, Width> z(collapsed);
    dsv41::GM<float, 1, 32> stats(statistics);
    TSTORE(z, value);
    TSTORE(stats, sums);
#endif
    pipe_barrier(PIPE_MTE3);
    dsb(DSB_DDR);
}
#endif

__aicore__ inline void run_draft_layer(const __gm__ ResidentLayerPacket &layer, int block, int role,
                                      uint64_t notice, uint32_t epoch, uint64_t squares, uint64_t next,
                                      bool first)
{
    constexpr int Rows = 5;
    const auto &base = layer.base;
    if (first) hc_fresh_squares(base.attention_hc, block, role);
    __gm__ bfloat16_t *wire = nullptr;
#ifdef __DAV_CUBE__
    wire = mesh_wire<Rows>(base.attention_post);
#endif
    resident_attention(base.mk1, block, Rows, !first, 0, HcMergeHook{base.attention_hc, notice, epoch, !first},
                       NoSourceBridge{}, first, wire);
    release_wire();
    mesh_resident<Rows, Rows>(base.attention_send, base.attention_post, layer.attention_norm, block, role,
        notice, epoch, squares, 0, MeshPublish::BeforeResidual);
    dsv41::mk2::resident_moe<128, Rows>(base.mk2, block, role, true,
        HcMergeHook{base.ffn_hc, notice, epoch + 1, true}, Lookahead{}, base.moe_post);
    release_wire_aiv();
    const auto publish = layer.next_norm ? MeshPublish::BeforeResidual : MeshPublish::Join;
    mesh_resident<Rows, Rows>(base.moe_send, base.moe_post, layer.next_norm, block, role, notice, epoch + 1,
                             layer.next_norm ? squares : 0, 0, publish, next);
}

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
#ifdef __DAV_VEC__
    if (role == 2 && cluster == 0) draft_identity::resident_draft_identity(pointer<int64_t>(a.identity));
    if (role == 2 && cluster < 5) {
#ifdef DSPARK_RESIDENT_WIDE_EMBED
        prepare_draft_embedding(pointer<int64_t>(a.embed),
            pointer<const uint64_t>(layers[0].base.prepare_input), cluster);
#else
        draft_embed::resident_draft_embed(pointer<int64_t>(a.embed));
#endif
    }
    if (stream_first && role == 2 && cluster == 0) {
        pipe_barrier(PIPE_ALL);
        dsv41::aux::markov_embed(markov_args, 0);
    }
#endif
#ifndef DSPARK_RESIDENT_DRAFT_LOOKAHEAD
    join();
#ifdef __DAV_VEC__
    if (role == 2)
        dsv41::aux::send_aux<1920>(a.main, pointer<int32_t>(a.main_partial), a.main.phase, cluster);
    if (role == 1 && cluster < 8) {
        if (cluster == a.main.rank || dsv41::aux::wait_aux_peer(a.main, a.main.phase, cluster, cluster))
            draft_gather::resident_draft_gather(pointer<int64_t>(a.main_gather));
    }
#endif
    join();
#ifdef __DAV_VEC__
    if (role == 1 && cluster < 16) {
#ifdef DSPARK_RESIDENT_PYPTO_LEAVES
        prepare_draft_context(pointer<int64_t>(a.main_rms), cluster);
#else
        draft_rms::resident_draft_rms(pointer<int64_t>(a.main_rms));
#endif
    }
#endif
    join();
#ifdef __DAV_VEC__
    dsv41::aux::engram_quant_parallel::resident_engram_quant_parallel(pointer<int64_t>(a.context_quant));
#endif
    join();
#endif
#ifdef DSPARK_RESIDENT_DRAFT_LOOKAHEAD
#ifdef __DAV_VEC__
    if (cluster < 18 && role == 1)
        draft_publish::resident_draft_publish(pointer<int64_t>(a.context_publish[cluster / 6]));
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
            dsv41::aux::engram_project::resident_engram_project(pointer<int64_t>(a.context_project[layer]));
#endif
#ifdef __DAV_VEC__
        if (layer > 0 && role == 1 && cluster < 6)
            draft_publish::resident_draft_publish(pointer<int64_t>(a.context_publish[layer - 1]));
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
        run_draft_layer(layers[layer], cluster, role, notice, epoch + 2 * layer,
                        squares, next, layer == 0);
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
} // namespace resident
