// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------


#pragma once

#include "mk_aux_lm_head_resident.hpp"

#define get_block_idx(args) get_block_idx()
#define get_block_num(args) get_block_num()
namespace dsv41::aux::markov_projection {
#define kernel_entry mk_aux_markov_projection
#include "markov_score.cpp"
#undef kernel_entry
}
#if defined(__DAV_VEC__)
namespace dsv41::aux::markov_confidence {
#define kernel_entry mk_aux_markov_confidence
#include "vocab_confidence.cpp"
#undef kernel_entry
}
#endif
#undef get_block_idx
#undef get_block_num

namespace dsv41::aux::markov_projection {

constexpr int RetainedColumns = 4 * VocabTile;
constexpr int EmbeddingBytes = 8192;
constexpr int TileWeightBytes = VocabTile * Rank * sizeof(bfloat16_t);
static_assert(EmbeddingBytes + 4 * TileWeightBytes < 512 * 1024);

#ifdef __DAV_CUBE__
template <int NT>
using MarkovWeight = typename VocabPanelPipeline<NT, Rank>::BM;

template <int NT>
__aicore__ inline void prime_panel(__gm__ bfloat16_t* weight, int tile, int base = 0)
{
    for (int part = 0; part < 2; ++part) {
        MarkovWeight<NT> panel;
        TASSIGN(panel, base + EmbeddingBytes + tile * TileWeightBytes + part * Chunk * NT * sizeof(bfloat16_t));
        GM<bfloat16_t, Chunk, NT, Layout::DN> source(weight + part * Chunk, {Chunk, NT}, {Rank, NT});
        TLOAD<TLoadL2Hint::NotAllocKeep>(panel, source);
    }
}

__aicore__ inline void prime(__gm__ int64_t* args)
{
    auto* weight = data<bfloat16_t>(args, 1);
    const int size = args[7];
    const int tasks = (size + VocabTile - 1) / VocabTile;
    int tile = 0;
    for (int task = get_block_idx(); task < tasks; task += get_block_num(), ++tile) {
        const int col = task * VocabTile;
        const int width = size - col;
        if (width == 32) prime_panel<32>(weight + col * Rank, tile);
        else if (width == 64) prime_panel<64>(weight + col * Rank, tile);
        else prime_panel<VocabTile>(weight + col * Rank, tile);
    }
}

template <int NT>
__aicore__ inline void project_retained(Acc<NT>& acc, int tile, int base)
{
    MatNZ<bfloat16_t, M, Chunk> embedding;
    MarkovWeight<NT> panel;
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const auto event = static_cast<event_t>(half);
        TileLeft<bfloat16_t, M, Chunk> a;
        TileRight<bfloat16_t, Chunk, NT> b;
        TASSIGN(a, half * VocabL0SlotBytes);
        TASSIGN(b, half * VocabL0SlotBytes);
        TASSIGN(panel, base + EmbeddingBytes + tile * TileWeightBytes + half * Chunk * NT * sizeof(bfloat16_t));
        TASSIGN(embedding, base + half * M * Chunk * sizeof(bfloat16_t));
        TMOV(a, embedding);
        TMOV(b, panel);
        set_flag(PIPE_MTE1, PIPE_M, event);
        wait_flag(PIPE_MTE1, PIPE_M, event);
        if (half == 0) {
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
#ifdef DSPARK_RESIDENT_PYPTO_LEAVES
            ::pypto_direct::vocab_cube_mad<true>(acc, a, b);
#else
            TMATMUL(acc, a, b);
#endif
        } else {
#ifdef DSPARK_RESIDENT_PYPTO_LEAVES
            ::pypto_direct::vocab_cube_mad<false>(acc, a, b);
#else
            TMATMUL_ACC(acc, acc, a, b);
#endif
        }
    }
}

template <int NT>
__aicore__ inline void publish_bias(Acc<NT>& acc, int tile, bool wait_credit)
{
    using Payload = Tile<TileType::Vec, float, M, NT / 2>;
    Payload logits;
    const int slot = tile % 2;
    const int ready = Ready + 2 * slot;
    const int credit = Free + 2 * slot;
    TASSIGN(logits, slot * M * (VocabTile / 2) * sizeof(float));
    if (wait_credit && tile >= 2) {
        wait_intra_block(PIPE_FIX, credit);
        wait_intra_block(PIPE_FIX, credit + LaneEventOffset);
    }
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    TINSERT<Payload, Acc<NT>, AccToVecMode::DualModeSplitN>(logits, acc, 0, 0);
    set_intra_block(PIPE_FIX, ready);
    set_intra_block(PIPE_FIX, ready + LaneEventOffset);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
}

template <int NT>
__aicore__ inline void score_retained(int tile)
{
    Acc<NT> acc;
    TASSIGN(acc, 0);
    project_retained(acc, tile, 0);
    publish_bias(acc, tile, true);
}

__aicore__ inline void load_embedding(__gm__ int64_t* args, int base)
{
    auto* input = data<bfloat16_t>(args, 0);
    for (int part = 0; part < 2; ++part) {
        MatNZ<bfloat16_t, M, Chunk> embedding;
        TASSIGN(embedding, base + part * M * Chunk * sizeof(bfloat16_t));
        GM<bfloat16_t, M, Chunk> src(input + part * Chunk, {M, Chunk}, {M, Rank});
        TLOAD(embedding, src);
    }
}

__aicore__ inline void run_retained(__gm__ int64_t* args)
{
    auto* enabled = data<int32_t>(args, 5);
    dcci(enabled, SINGLE_CACHE_LINE);
    if (*enabled == 0) return;
    load_embedding(args, 0);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    const int size = args[7];
    const int tasks = (size + VocabTile - 1) / VocabTile;
    int tile = 0;
    for (int task = get_block_idx(); task < tasks; task += get_block_num(), ++tile) {
        const int width = size - task * VocabTile;
        if (width == 32) score_retained<32>(tile);
        else if (width == 64) score_retained<64>(tile);
        else score_retained<VocabTile>(tile);
    }
    for (int slot = 0; slot < 2 && slot < tile; ++slot) {
        const int credit = Free + 2 * slot;
        wait_intra_block(PIPE_FIX, credit);
        wait_intra_block(PIPE_FIX, credit + LaneEventOffset);
    }
    pipe_barrier(PIPE_ALL);
}
#endif

}  // namespace dsv41::aux::markov_projection

namespace dsv41::aux {

struct MarkovArgs {
    Mesh mesh;
    uint64_t score[Steps];
    uint64_t confidence[Steps];
    VocabJoin select[Steps];
    uint64_t embedding;
    uint64_t previous_weight;
    uint64_t anchor;
    uint64_t enabled;
    uint64_t receipt;
};
static_assert(sizeof(MarkovArgs) == 408);

struct DraftFirstMarkov {
    static constexpr bool Enabled = true;
    static constexpr int DraftLogitsUb = 16 * 1024;
    static constexpr int SlotBytes = M * (markov_projection::VocabTile / 2) * sizeof(float);
    __gm__ int64_t* args;

#ifdef __DAV_CUBE__
    // The draft LM uses at most 432 KiB for three activation/weight
    // slots. The predecessor and its current bias weights fit above it.
    static constexpr int MarkovL1 = lm_projection::StreamedVocab<markov_projection::VocabTile, true, true>::ActivationBytes
        + 3 * lm_projection::StreamedVocab<markov_projection::VocabTile, true, true>::WeightPanelBytes;
    static_assert(MarkovL1 + markov_projection::EmbeddingBytes + markov_projection::TileWeightBytes <= 512 * 1024);
    static_assert(MarkovL1 >= lm_projection::StreamedVocab<markov_projection::VocabTile, false, false>::ActivationBytes
        + 2 * lm_projection::StreamedVocab<markov_projection::VocabTile, false, false>::WeightPanelBytes);

    template <int NT>
    __aicore__ inline void stage(int col, int tile) const
    {
        if (tile == 0) markov_projection::load_embedding(args, MarkovL1);
        auto* weight = data<bfloat16_t>(args, 1) + col * markov_projection::Rank;
        markov_projection::prime_panel<NT>(weight, 0, MarkovL1);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
    }

    template <int NT>
    __aicore__ inline void consume_cube(Acc<NT>& logits, int tile) const
    {
        using namespace markov_projection;
        const int slot = tile % 2;
        if (tile >= 2) {
            wait_intra_block(PIPE_FIX, Free + 2 * slot);
            wait_intra_block(PIPE_FIX, Free + 2 * slot + LaneEventOffset);
        }
        using Payload = Tile<TileType::Vec, float, M, NT / 2>;
        Payload base;
        TASSIGN(base, DraftLogitsUb + slot * SlotBytes);
        TINSERT<Payload, Acc<NT>, AccToVecMode::DualModeSplitN>(base, logits, 0, 0);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
        Acc<NT> bias;
        TASSIGN(bias, 0);
        project_retained(bias, 0, MarkovL1);
        publish_bias(bias, tile, false);
        PtoSetWaitFlag<PIPE_MTE1, PIPE_MTE2>();
    }

    __aicore__ inline void retire(int tiles) const
    {
        using namespace markov_projection;
        for (int slot = 0; slot < 2 && slot < tiles; ++slot) {
            wait_intra_block(PIPE_FIX, Free + 2 * slot);
            wait_intra_block(PIPE_FIX, Free + 2 * slot + LaneEventOffset);
        }
    }
#elif defined(__DAV_VEC__)
    template <int NT>
    __aicore__ inline void consume_vector(int col, int tile, WorkerWinners<1>& winners) const
    {
        using namespace markov_projection;
        constexpr int Half = NT / 2;
        const int slot = tile % 2;
        using Payload = Tile<TileType::Vec, float, M, Half>;
        Payload base, bias;
        TASSIGN(base, DraftLogitsUb + slot * SlotBytes);
        TASSIGN(bias, slot * SlotBytes);
        wait_intra_block(PIPE_S, Ready + 2 * slot);
        PtoSetWaitFlag<PIPE_S, PIPE_V>();
        const int token_base = static_cast<int32_t>(args[6]) + col + get_subblockid() * Half;
        winners.update<Half, true>((__ubuf__ float*)bias.data(), (__ubuf__ float*)base.data(), token_base, 1,
                                  tile == 0);
        set_intra_block(PIPE_S, Free + 2 * slot);
    }

    __aicore__ inline void publish(WorkerWinners<1>& winners) const
    {
        winners.publish(data<float>(args, 3), data<int32_t>(args, 4), 2 * get_block_idx() + get_subblockid(),
                        2 * get_block_num(), 1);
    }
#endif
};

#if defined(__DAV_VEC__)
__aicore__ inline int clamp_markov_token(int token)
{
    constexpr int VocabSize = 129280;
    return token < 0 ? 0 : token >= VocabSize ? VocabSize - 1 : token;
}

__aicore__ inline void markov_embed(const __gm__ MarkovArgs& args, int step, int winner = -1)
{
    constexpr int HiddenRank = 256;
    auto* previous = pointer<int32_t>(step == 0 ? args.anchor : args.select[step - 1].winner_ids);
    auto* enabled = pointer<int32_t>(args.enabled);
    if (winner < 0) dcci(previous, SINGLE_CACHE_LINE);
    dcci(enabled, SINGLE_CACHE_LINE);
    auto* embedding = pointer<bfloat16_t>(args.embedding);
    Tile<TileType::Vec, bfloat16_t, M, HiddenRank> zero;
    TASSIGN(zero, 0);
    if (step == 0) {
        TEXPANDS(zero, static_cast<bfloat16_t>(0.0f));
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        GM<bfloat16_t, M, HiddenRank> dst(embedding);
        TSTORE(dst, zero);
        pipe_barrier(PIPE_MTE3);
    }
    if (*enabled == 1) {
        const int token = clamp_markov_token(winner < 0 ? *previous : winner);
#ifdef DSPARK_RESIDENT_PYPTO_LEAVES
        ::pypto_direct::markov_predecessor_copy(pointer<bfloat16_t>(args.previous_weight) + token * HiddenRank,
                                               embedding);
#else
        using Row = Tile<TileType::Vec, bfloat16_t, 1, HiddenRank>;
        Row input;
        TASSIGN(input, 0);
        GM<bfloat16_t, 1, HiddenRank> src(pointer<bfloat16_t>(args.previous_weight) + token * HiddenRank);
        GM<bfloat16_t, 1, HiddenRank> dst(embedding);
        TLOAD(input, src);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        TSTORE(dst, input);
#endif
    }
}
#endif

#if defined(__DAV_CUBE__)
__aicore__ inline bool shared_markov_weights(const __gm__ MarkovArgs& args)
{
    auto* first = pointer<int64_t>(args.score[0]);
    auto* weight = data<bfloat16_t>(first, 1);
    const int words = first[7];
    if (words > Clusters * markov_projection::RetainedColumns) return false;
    for (int step = 1; step < Steps; ++step) {
        auto* next = pointer<int64_t>(args.score[step]);
        if (next[7] != words || data<bfloat16_t>(next, 1) != weight) return false;
    }
    return true;
}
#endif


#if defined(__DAV_VEC__)
__aicore__ inline void confidence_from_predecessor(const __gm__ MarkovArgs& args, int step)
{
    auto *packet = pointer<int64_t>(args.confidence[step]);
    const auto enabled = __builtin_cce_ld_dev(pointer<uint32_t>(args.enabled), 0);
    float probability = 0.0f;
    if (enabled == dsv41::DraftPropose) {
        auto *previous = pointer<uint32_t>(step == 0 ? args.anchor : args.select[step - 1].winner_ids);
        const int token = clamp_markov_token(static_cast<int32_t>(__builtin_cce_ld_dev(previous, 0)));
        auto *embedding = pointer<bfloat16_t>(args.previous_weight) + token * markov_confidence::Rank;
        probability = markov_confidence::compute(dsv41::phase2_data<bfloat16_t>(packet, 0) + step * markov_confidence::Hidden,
                                                 embedding, dsv41::phase2_data<float>(packet, 2));
    }
    auto *out = dsv41::phase2_data<uint32_t>(packet, 4) + step * markov_confidence::ConfidenceStride;
    __builtin_cce_st_dev(__builtin_bit_cast(uint32_t, probability), out, 0);
}

// The winner already resides in scalar registers. Stage only its two valid words.
__aicore__ __attribute__((noinline)) void send_markov_winner(
    const __gm__ Mesh& mesh, VocabWinner winner, int phase, int link)
{
    if (link >= mesh.ranks - 1) return;
    const int peer = link + (link >= mesh.rank);
    auto* dst = peer_address(payload_slot<PairWords>(mesh, phase, mesh.rank), mesh, peer);
    Tile<TileType::Vec, uint32_t, 1, 8> pair;
    TASSIGN(pair, 0);
    auto* payload = (__ubuf__ uint32_t*)pair.data();
    payload[0] = __builtin_bit_cast(uint32_t, winner.score);
    payload[1] = static_cast<uint32_t>(winner.token);
    PtoSetWaitFlag<PIPE_S, PIPE_MTE3>();
    constexpr uint8_t WtShare = 12;  // asc_store_l2_cache_mode::WT_SHARE_FIRST_VICTIM
    pto_copy_ubuf_to_gm_align_v2(reinterpret_cast<__gm__ uint32_t*>(dst), payload, 0, 1, 8, WtShare, 0, 32);
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    GM<int32_t, 1, 1> ready(peer_address(flag_slot(mesh, phase, mesh.rank), mesh, peer));
    pto::comm::TNOTIFY(ready, static_cast<int32_t>(mesh.epoch), pto::comm::NotifyOp::Set);
}

__aicore__ inline VocabWinner receive_markov_winner(const __gm__ Mesh& mesh, VocabWinner winner, int phase)
{
    for (int peer = 0; peer < mesh.ranks; ++peer) {
        if (peer == mesh.rank || !wait_aux_peer(mesh, phase, peer, 0)) continue;
        const auto candidate = load_winner(payload_slot<PairWords>(mesh, phase, peer), true);
        if (candidate.score > winner.score ||
            (candidate.score == winner.score && candidate.token < winner.token)) winner = candidate;
    }
    return winner;
}

__aicore__ inline void overlap_markov_join(const __gm__ MarkovArgs& args, int step)
{
    const int block = get_block_idx();
    const auto& select = args.select[step];
    const auto& mesh = args.mesh;
    auto* packet = pointer<int64_t>(select.fold);
    const int phase = mesh.phase + step;
    if (role() == 1 && (block < mesh.ranks - 1 || block == 0)) {
        // The input is just 64 rank-local winners. Each link folds it
        // independently, which removes the rank-fold rendezvous.
        const auto local = fold_vocab_row(packet);
        if (block == 0) {
            auto* score = pointer<float>(select.scores);
            auto* id = pointer<int32_t>(select.ids);
            *score = local.score;
            *id = local.token;
            dcci(score, SINGLE_CACHE_LINE);
            dcci(id, SINGLE_CACHE_LINE);
            __builtin_cce_st_dev(winner_bits(local), pointer<uint64_t>(select.local), 0);
        }
        send_markov_winner(mesh, local, phase, block);
    }
    // The predecessor table row stays valid while the receiver publishes the next embedding.
    if (role() == 2 && block == 1) confidence_from_predecessor(args, step);
    if (role() == 2 && block == 0) {
        const auto winner = receive_markov_winner(mesh, fold_vocab_row(packet), phase);
        auto* score = pointer<float>(select.winner_scores);
        auto* id = pointer<int32_t>(select.winner_ids);
        *score = winner.score;
        *id = winner.token;
        dcci(score, SINGLE_CACHE_LINE);
        dcci(id, SINGLE_CACHE_LINE);
        if (step + 1 < Steps) markov_embed(args, step + 1, winner.token);
    }
}
#endif

// One 32-triplet native MIX invocation. Each of the five phases owns a
// separate mailbox row so a faster peer cannot overwrite a live winner.
__aicore__ inline void run_markov(const __gm__ MarkovArgs& args, bool first_ready = false)
{
    const auto start = get_sys_cnt();
#if defined(__DAV_CUBE__)
    const bool retain = shared_markov_weights(args);
    if (retain) markov_projection::prime(pointer<int64_t>(args.score[0]));
#endif
#if defined(__DAV_VEC__)
    if (first_ready) overlap_markov_join(args, 0);
    if (!first_ready && role() == 2 && get_block_idx() == 0) markov_embed(args, 0);
#endif
    join();
    for (int step = first_ready ? 1 : 0; step < Steps; ++step) {
#if defined(__DAV_CUBE__)
        if (retain) markov_projection::run_retained(pointer<int64_t>(args.score[step]));
        else
#endif
            markov_projection::mk_aux_markov_projection(pointer<int64_t>(args.score[step]));
        wait_vocab_workers();
#if defined(__DAV_VEC__)
        overlap_markov_join(args, step);
#endif
        join();
    }
    finish(args.receipt, args.mesh.epoch, start);
}

}  // namespace dsv41::aux
