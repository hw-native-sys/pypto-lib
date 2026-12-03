// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include <stdint.h>

#ifndef DSPARK_RESIDENT_STOCK_MESH
#define DSPARK_RESIDENT_UB_MESH 1
#endif
#define DSPARK_RESIDENT_SOURCE_OVERLAP 1
#define DSPARK_RESIDENT_DRAFT_LOOKAHEAD 1
#define DSPARK_RESIDENT_FAST_PREPARE 1
#define DSPARK_RESIDENT_PACK_ENGRAM_STATS 1
#define DSPARK_RESIDENT_COMPACT_MERGE 1
#define DSPARK_RESIDENT_LATE_WEIGHT 1
#define DSPARK_RESIDENT_MK2_PUBLISH 1
#define DSPARK_RESIDENT_EARLY_SETUP 1
#define DSPARK_RESIDENT_FAST_ENGRAM 1
#define DSPARK_RESIDENT_WIDE_EMBED 1
#define DSPARK_RESIDENT_SOURCE_SCORE 1
#define DSPARK_RESIDENT_OMIT_UNUSED_RMS 1
#define DSPARK_RESIDENT_SHORT_ROPE 1
#ifndef DSPARK_RESIDENT_RETIRE_LONG_SCORES
#define DSPARK_RESIDENT_RETIRE_LONG_SCORES 1
#endif

namespace resident {
struct LayerPacket {
    uint64_t mk1;
    uint64_t mk2;
    uint64_t attention_hc;
    uint64_t ffn_hc;
    uint64_t attention_send;
    uint64_t attention_post;
    uint64_t moe_send;
    uint64_t moe_post;
    uint64_t prepare_input;
};
struct ResidentLayerPacket {
    LayerPacket base;
    uint64_t attention_norm;
    uint64_t next_norm;
};
static_assert(sizeof(ResidentLayerPacket) == 88);

struct SegmentPacket {
    uint64_t layers;
    uint64_t receipts;
    uint32_t version;
    uint32_t count;
};
static_assert(sizeof(LayerPacket) == 72 && sizeof(SegmentPacket) == 24);
}  // namespace resident

#ifdef __CCE_AICORE__
#include "kernels/mxfp8_projection_m16.hpp"
#if defined(__DAV_VEC__) && defined(DSPARK_RESIDENT_PYPTO_LEAVES)
#include "pypto_direct_prepare_embedding.hpp"
#include "pypto_direct_prepare_target_squares.hpp"
#include "pypto_direct_confidence_exp_plus_one.hpp"
#include "pypto_direct_promote_compressed_row.hpp"
#include "pypto_direct_hc_stream_squares.hpp"
#include "pypto_direct_hc_projection_sum.hpp"
#include "pypto_direct_vocab_rank_fold.hpp"
#include "pypto_direct_lm_head_rms.hpp"
#include "pypto_direct_engram_hidden_squares.hpp"
#include "pypto_direct_engram_gate_denominator.hpp"
#include "pypto_direct_engram_residual.hpp"
#include "pypto_direct_draft_context_rms.hpp"
#include "pypto_direct_draft_context_gather.hpp"
#include "pypto_direct_engram_weighted_dot.hpp"
#include "pypto_direct_markov_tile_fold.hpp"
#include "pypto_direct_hc_prepare_first.hpp"
#include "pypto_direct_hc_prepare_next.hpp"
#include "pypto_direct_source_score_factors.hpp"
#include "pypto_direct_source_latent_squares.hpp"
#include "pypto_direct_source_index_squares.hpp"
#include "pypto_direct_source_latent_normalize.hpp"
#include "pypto_direct_source_index_normalize.hpp"
#include "pypto_direct_draft_embedding_publish.hpp"
#include "pypto_direct_markov_predecessor_copy.hpp"
#include "pypto_direct_markov_tail16.hpp"
#include "pypto_direct_markov_tail32.hpp"
#endif
#if defined(__DAV_CUBE__) && defined(DSPARK_RESIDENT_PYPTO_LEAVES)
#include "pypto_direct_vocab_cube_mad.hpp"
#include "pypto_direct_source_cube_mad.hpp"
#include "pypto_direct_hc_linear_mad.hpp"
#endif
#include "resident_native_hc.hpp"
#include "resident_native_prepare.hpp"
#define MK2_NATIVE
#include "kernels/mk2_moe_resident.hpp"
#undef MK2_NATIVE
#define DSPARK_MK1 1
#include "kernels/mk1_attn_resident.hpp"
#include "kernels/resident_mesh_prenorm.hpp"

namespace resident {
template <typename T>
__aicore__ inline __gm__ T *mesh_data(__gm__ int64_t *args, int index)
{
    return reinterpret_cast<__gm__ T *>(args[index]);
}
}  // namespace resident

#define RESIDENT_FAST
#define RESIDENT_DEVICE_EPOCH
#define RESIDENT_SPLIT_AIV
#define RESIDENT_WIDE_SEND
#define RESIDENT_SKIP_DCCI
#define RESIDENT_SEND_SHARDS
#define RESIDENT_BULK
#define get_block_idx(args) get_block_idx()
#define get_block_num(args) get_block_num()
#ifdef __DAV_VEC__
namespace dsv41::aux {
constexpr int AuxPayloadWords = 8192;

__aicore__ inline void retire_aux_stores()
{
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
    dsb(DSB_DDR);
}

constexpr int AuxSignalWords = 8;

__aicore__ inline __ubuf__ uint32_t* stage_aux_signal(uint32_t epoch)
{
    pto::Tile<pto::TileType::Vec, uint32_t, 1, AuxSignalWords> tile;
    TASSIGN(tile, AuxPayloadWords * sizeof(uint32_t));
    auto* words = (__ubuf__ uint32_t*)tile.data();
    words[0] = epoch;
#pragma unroll
    for (int word = 1; word < AuxSignalWords; ++word) words[word] = 0;
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    return words;
}

__aicore__ inline void order_aux_signals()
{
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID7);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID7);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
}

__aicore__ inline void store_aux_signal(__ubuf__ uint32_t* signal, __gm__ int32_t* flag)
{
    constexpr uint8_t WtShare = 12;  // asc_store_l2_cache_mode::WT_SHARE_FIRST_VICTIM
    pto_copy_ubuf_to_gm_align_v2(reinterpret_cast<__gm__ uint32_t*>(flag), signal, 0, 1,
                               AuxSignalWords * sizeof(uint32_t), WtShare, 0, 0);
}

__aicore__ inline void retire_aux_signal()
{
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID1);
}
}  // namespace dsv41::aux

#define kernel_entry resident_mesh_sender
#include "resident_native_mesh_send.hpp"
#undef kernel_entry
#include "resident_native_mesh_post.hpp"
#endif
#undef get_block_idx
#undef get_block_num

namespace resident {
__aicore__ inline void join()
{
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    pto::SYNCALL<pto::SyncCoreType::Mix>();
}

__aicore__ __attribute__((noinline)) uint64_t mesh(uint64_t send, uint64_t post, int cluster, int role,
          uint64_t notice = 0, uint32_t epoch = 0, uint64_t hc_squares = 0, uint64_t tap = 0)
{
    uint64_t tap_ticks = 0;
#ifdef __DAV_VEC__
    if (role == 2 && cluster < 14)
        resident_mesh_sender(reinterpret_cast<__gm__ int64_t *>(send), notice != 0);
    auto *args = reinterpret_cast<__gm__ int64_t *>(post);
    if (notice && role == 1 && cluster == 0 && !hc_overlap::await(notice, epoch * hc_overlap::CreditsPerEpoch)) {
        auto *fault = mesh_data<uint32_t>(args, 15);
        fault[cluster] = 0xbeef;
        dcci(fault + cluster, SINGLE_CACHE_LINE);
    }
    tap_ticks = dsv41::comm::post_and_collapse(args, role, nullptr, hc_squares, tap, notice != 0);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
#endif
    join();
    return tap_ticks;
}


#ifdef __DAV_VEC__
template <int Columns>
struct PrenormEmitter {
    __gm__ int64_t *args;
    __aicore__ inline void operator()(int col) const
    {
        mk2_normalize::dsv41::finish<Columns, true>(args, col);
    }
};
#endif

__aicore__ inline void emit_prenorm(uint64_t packet, int cluster, int role)
{
    if (!packet) return;
#ifdef __DAV_VEC__
    auto *args = reinterpret_cast<__gm__ int64_t *>(packet);
    dsv41::mesh_prenorm::emit_next_input(cluster, role - 1, PrenormEmitter<64>{args}, PrenormEmitter<128>{args});
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
#endif
    join();
}

struct LayerTicks {
    uint64_t attention;
    uint64_t moe;
    uint64_t hc;
    uint64_t mesh;
};

struct TargetMoe {
    __aicore__ inline void operator()(__gm__ int64_t *packet, int cluster, int role) const
    {
        dsv41::mk2::run_resident_mk2(packet, cluster, role);
    }
};

template <typename Attention, typename Moe = TargetMoe>
__aicore__ inline LayerTicks run_layer(const __gm__ LayerPacket &layer, int cluster, int role,
                                       const Attention &attention, const Moe &moe = Moe{}, int rows = 6)
{
    const uint64_t begin = get_sys_cnt();
    if (layer.prepare_input) {
#ifdef __DAV_VEC__
        if (role == 1 && cluster < rows) {
            resident_prepare::run(reinterpret_cast<__gm__ const uint64_t *>(layer.prepare_input), cluster);
        }
#endif
        join();
    }
    hc_projection(*reinterpret_cast<__gm__ const HcProjectionPacket *>(layer.attention_hc), cluster, role);
    const uint64_t attn_hc = get_sys_cnt();
    attention(layer.mk1, cluster);
    join();
    const uint64_t attn_done = get_sys_cnt();
    mesh(layer.attention_send, layer.attention_post, cluster, role);
    const uint64_t moe_start = get_sys_cnt();
    hc_projection(*reinterpret_cast<__gm__ const HcProjectionPacket *>(layer.ffn_hc), cluster, role);
    const uint64_t moe_hc = get_sys_cnt();
    moe(reinterpret_cast<__gm__ int64_t *>(layer.mk2), cluster, role);
    join();
    const uint64_t moe_done = get_sys_cnt();
    mesh(layer.moe_send, layer.moe_post, cluster, role);
    return {attn_done - attn_hc, moe_done - moe_hc, (attn_hc - begin) + (moe_hc - moe_start),
            (moe_start - attn_done) + (static_cast<uint64_t>(get_sys_cnt()) - moe_done)};
}

struct FullAttention {
    __aicore__ inline void operator()(uint64_t packet, int cluster) const
    {
        dsv41::run_mk1_full(reinterpret_cast<__gm__ const int64_t *>(packet), cluster);
    }
};

__aicore__ __attribute__((noinline)) void run_segment(__gm__ const SegmentPacket *packet, int cluster, int role)
{
    if (packet->version != 2 || packet->count == 0 || packet->count > 40) return;
    const auto *layers = reinterpret_cast<__gm__ const LayerPacket *>(packet->layers);
    auto *receipt = reinterpret_cast<__gm__ uint64_t *>(packet->receipts) + 8 * (3 * cluster + role);
    const auto started = get_sys_cnt();
    uint64_t mk1_ticks = 0;
    uint64_t mk2_ticks = 0;
    uint64_t hc_ticks = 0;
    uint64_t mesh_ticks = 0;
#pragma clang loop unroll(disable)
    for (uint32_t i = 0; i < packet->count; ++i) {
        const auto &layer = layers[i];
        const auto ticks = run_layer(layer, cluster, role, FullAttention{});
        hc_ticks += ticks.hc;
        mk1_ticks += ticks.attention;
        mk2_ticks += ticks.moe;
        mesh_ticks += ticks.mesh;
    }
    receipt[0] = started;
    receipt[1] = get_sys_cnt();
    receipt[2] = 1 + 3 * cluster + role;
    receipt[3] = mk1_ticks;
    receipt[4] = mk2_ticks;
    receipt[5] = mesh_ticks;
    receipt[6] = hc_ticks;
    receipt[7] = packet->count;
    dcci(receipt, SINGLE_CACHE_LINE);
    dsb(DSB_DDR);
}
}  // namespace resident

#ifdef __DAV_VEC__
#include "kernels/mk_aux_shared.hpp"

namespace dsv41::aux {
// Pitches are in words on entry and in bytes in the DMA descriptors.
__aicore__ __attribute__((noinline)) void send_aux_rows(
    __gm__ uint32_t* dst, __gm__ uint32_t* src, __gm__ int32_t* flag,
    uint32_t epoch, int rows, int words, int src_pitch, int dst_pitch)
{
    constexpr uint8_t WtShare = 12;  // asc_store_l2_cache_mode::WT_SHARE_FIRST_VICTIM
    constexpr uint8_t Load = static_cast<uint8_t>(TLoadL2Hint::NormalFirstVictim);
    Tile<TileType::Vec, uint32_t, 1, AuxPayloadWords> wire;
    TASSIGN(wire, 0);
    auto* ub = (__ubuf__ uint32_t*)wire.data();
    auto* signal = stage_aux_signal(epoch);
    for (int col = 0; col < words; col += AuxPayloadWords) {
        const int left = words - col;
        const int chunk = left < AuxPayloadWords ? left : AuxPayloadWords;
        const int bytes = chunk * sizeof(uint32_t);
        const int ub_pitch = (bytes + 31) & ~31;
        pto_copy_gm_to_ubuf_align_v2(
            ub, src + col, 0, rows, bytes, 0, 0, false, Load, src_pitch * sizeof(uint32_t), ub_pitch);
        PtoSetWaitFlag<PIPE_MTE2, PIPE_MTE3>();
        pto_copy_ubuf_to_gm_align_v2(dst + col, ub, 0, rows, bytes, WtShare, dst_pitch * sizeof(uint32_t), ub_pitch);
        if (left > AuxPayloadWords) PtoSetWaitFlag<PIPE_MTE3, PIPE_MTE2>();
    }
    retire_aux_stores();
    order_aux_signals();
    store_aux_signal(signal, flag);
    retire_aux_signal();
}

template <int SlotWords>
__aicore__ inline void send_aux(const __gm__ Mesh& mesh, __gm__ int32_t* input, int phase, int link,
                                int words = SlotWords)
{
    if (link >= mesh.ranks - 1) return;
    const int peer = link + (link >= mesh.rank);
    auto* dst = peer_address(payload_slot<SlotWords>(mesh, phase, mesh.rank), mesh, peer);
    auto* ready = peer_address(flag_slot(mesh, phase, mesh.rank), mesh, peer);
    send_aux_rows(reinterpret_cast<__gm__ uint32_t*>(dst), reinterpret_cast<__gm__ uint32_t*>(input),
                  ready, mesh.epoch, 1, words, SlotWords, SlotWords);
}

__aicore__ __attribute__((noinline)) bool wait_aux_peer(
    const __gm__ Mesh& mesh, int phase, int peer, int worker)
{
    auto* flag = reinterpret_cast<__gm__ uint32_t*>(flag_slot(mesh, phase, peer));
    const uint32_t epoch = mesh.epoch;
    const auto start = get_sys_cnt();
    while (__builtin_cce_ld_dev(flag, 0) != epoch) {
        if (get_sys_cnt() - start > MeshTimeoutTicks) {
            auto* error = pointer<uint32_t>(mesh.fault) + worker * SignalWords;
            __builtin_cce_st_dev(1 + peer, error, 0);
            dsb(DSB_DDR);
            return false;
        }
    }
    dsb(DSB_DDR);
    PtoSetWaitFlag<PIPE_S, PIPE_MTE2>();
    return true;
}
} // namespace dsv41::aux
#endif
#endif
