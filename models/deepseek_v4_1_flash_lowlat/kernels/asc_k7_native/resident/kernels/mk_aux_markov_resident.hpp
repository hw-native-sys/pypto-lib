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
constexpr uint32_t ModelVocabSize = 129280;
constexpr int PipelinedBiasUb = 112 * 1024;
constexpr int PipelinedLogitsUb = 128 * 1024;
constexpr int LogitsSlotBytes = M * (VocabTile / 2) * sizeof(float);
static_assert(PipelinedBiasUb + 2 * LogitsSlotBytes <= PipelinedLogitsUb);
static_assert(PipelinedLogitsUb + 4 * LogitsSlotBytes <= 192 * 1024);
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
            TMATMUL(acc, a, b);
        } else {
            TMATMUL_ACC(acc, acc, a, b);
        }
    }
}

template <int NT, int UbBase = 0>
__aicore__ inline void publish_bias(Acc<NT>& acc, int tile, bool wait_credit)
{
    using Payload = Tile<TileType::Vec, float, M, NT / 2>;
    Payload logits;
    const int slot = tile % 2;
    const int ready = Ready + 2 * slot;
    const int credit = Free + 2 * slot;
    TASSIGN(logits, UbBase + slot * LogitsSlotBytes);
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

template <int NT, int UbBase>
__aicore__ inline void score_retained(int tile)
{
    Acc<NT> acc;
    TASSIGN(acc, 0);
    project_retained(acc, tile, 0);
    // Later Draft rounds read the dedicated bias UB; the first fused
    // round and the classic Markov path still publish at offset zero.
    publish_bias<NT, UbBase>(acc, tile, true);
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

__aicore__ inline void load_predecessor(__gm__ bfloat16_t* row)
{
    using Predecessor = Tile<TileType::Mat, bfloat16_t, M, Chunk,
                             BLayout::ColMajor, 1, Chunk, SLayout::RowMajor, 512>;
#pragma unroll
    for (int part = 0; part < 2; ++part) {
        Predecessor embedding;
        TASSIGN(embedding, part * M * Chunk * sizeof(bfloat16_t));
        GM<bfloat16_t, 1, Chunk> source(row + part * Chunk);
        TLOAD(embedding, source);
    }
}

template <int UbBase = 0, bool DirectPredecessor = false>
__aicore__ inline void run_retained(__gm__ int64_t* args, __gm__ bfloat16_t* predecessor = nullptr)
{
    if constexpr (DirectPredecessor) {
        load_predecessor(predecessor);
    } else {
        auto* enabled = data<int32_t>(args, 5);
        dcci(enabled, SINGLE_CACHE_LINE);
        if (*enabled == 0) return;
        load_embedding(args, 0);
    }
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    const int size = args[7];
    const int tasks = (size + VocabTile - 1) / VocabTile;
    int tile = 0;
    for (int task = get_block_idx(); task < tasks; task += get_block_num(), ++tile) {
        const int width = size - task * VocabTile;
        if (width == 32) score_retained<32, UbBase>(tile);
        else if (width == 64) score_retained<64, UbBase>(tile);
        else score_retained<VocabTile, UbBase>(tile);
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

template <int ProposalCount>
struct MarkovPacket {
    Mesh mesh;
    uint64_t score[ProposalCount];
    uint64_t confidence[ProposalCount];
    VocabJoin select[ProposalCount];
    uint64_t embedding;
    uint64_t previous_weight;
    uint64_t anchor;
    uint64_t enabled;
    uint64_t receipt;
};
using MarkovArgs = MarkovPacket<Steps>;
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

    template <int NT, bool Retain = false>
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
        TASSIGN(base, Retain ? PipelinedLogitsUb + tile * SlotBytes : DraftLogitsUb + slot * SlotBytes);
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
    template <int NT, bool Retain = false>
    __aicore__ inline void consume_vector(int col, int tile, WorkerWinners<1>& winners) const
    {
        using namespace markov_projection;
        constexpr int Half = NT / 2;
        const int slot = tile % 2;
        using Payload = Tile<TileType::Vec, float, M, Half>;
        Payload base, bias;
        TASSIGN(base, Retain ? PipelinedLogitsUb + tile * SlotBytes : DraftLogitsUb + slot * SlotBytes);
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

template <int ProposalCount>
__aicore__ inline void markov_embed(const __gm__ MarkovPacket<ProposalCount>& args, int step, int winner = -1)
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
        using Row = Tile<TileType::Vec, bfloat16_t, 1, HiddenRank>;
        Row input;
        TASSIGN(input, 0);
        GM<bfloat16_t, 1, HiddenRank> src(pointer<bfloat16_t>(args.previous_weight) + token * HiddenRank);
        GM<bfloat16_t, 1, HiddenRank> dst(embedding);
        TLOAD(input, src);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        TSTORE(dst, input);
    }
}
#endif

template <int ProposalCount>
__aicore__ inline bool shared_markov_weights(const __gm__ MarkovPacket<ProposalCount>& args)
{
    auto* first = pointer<int64_t>(args.score[0]);
    auto* weight = data<bfloat16_t>(first, 1);
    const int words = first[7];
    if (words > Clusters * markov_projection::RetainedColumns) return false;
    for (int step = 1; step < ProposalCount; ++step) {
        auto* next = pointer<int64_t>(args.score[step]);
        if (next[7] != words || data<bfloat16_t>(next, 1) != weight) return false;
    }
    return true;
}


#if defined(__DAV_VEC__)
template <int ProposalCount>
__aicore__ inline void confidence_from_predecessor(const __gm__ MarkovPacket<ProposalCount>& args, int step)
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
    auto* signal = stage_aux_signal(mesh.epoch);
    PtoSetWaitFlag<PIPE_S, PIPE_MTE3>();
    constexpr uint8_t WtShare = 12;  // asc_store_l2_cache_mode::WT_SHARE_FIRST_VICTIM
    pto_copy_ubuf_to_gm_align_v2(reinterpret_cast<__gm__ uint32_t*>(dst), payload, 0, 1, 8, WtShare, 0, 32);
    retire_aux_stores();
    order_aux_signals();
    store_aux_signal(signal, peer_address(flag_slot(mesh, phase, mesh.rank), mesh, peer));
    retire_aux_signal();
}

__aicore__ inline VocabWinner receive_markov_winner(const __gm__ Mesh& mesh, VocabWinner winner, int phase)
{
    const unsigned ready = available_vocab_peers(mesh, phase, 0);
    for (int peer = 0; peer < mesh.ranks; ++peer) {
        if (!(ready & (1u << peer))) continue;
        const auto candidate = load_winner(payload_slot<PairWords>(mesh, phase, peer), true);
        if (candidate.score > winner.score ||
            (candidate.score == winner.score && candidate.token < winner.token)) winner = candidate;
    }
    return winner;
}

constexpr uint32_t MarkovTokenBits = 17;
constexpr uint32_t MarkovTokenMask = (1u << MarkovTokenBits) - 1;
constexpr uint32_t MarkovTagLimit = (1u << (32 - MarkovTokenBits)) - 1;
static_assert(markov_projection::ModelVocabSize < MarkovTokenMask);

__aicore__ inline uint32_t markov_tag(uint32_t epoch)
{
    return epoch % MarkovTagLimit + 1;
}

__aicore__ inline void send_markov_word(const __gm__ Mesh& mesh, VocabWinner winner, int phase, int link)
{
    if (link >= mesh.ranks - 1) return;
    const int peer = link + (link >= mesh.rank);
    const uint32_t token = static_cast<uint32_t>(winner.token);
    const uint32_t word = (markov_tag(mesh.epoch) << MarkovTokenBits) |
        (token < markov_projection::ModelVocabSize ? token : MarkovTokenMask);
    const uint64_t publication = (static_cast<uint64_t>(word) << 32) | __builtin_bit_cast(uint32_t, winner.score);
    auto* dst = peer_address(payload_slot<PairWords>(mesh, phase, mesh.rank), mesh, peer);
    __builtin_cce_st_dev(publication, reinterpret_cast<__gm__ uint64_t*>(dst), 0);
    dsb(DSB_DDR);
}

__aicore__ __attribute__((noinline)) VocabWinner receive_markov_word(
    const __gm__ Mesh& mesh, VocabWinner winner, int phase)
{
    unsigned pending = ((1u << mesh.ranks) - 1u) & ~(1u << mesh.rank);
    const auto tag = markov_tag(mesh.epoch);
    const auto deadline = get_sys_cnt() + MeshTimeoutTicks;
    unsigned polls = 32;
    while (pending) {
        for (unsigned left = pending; left; left &= left - 1) {
            const int peer = __builtin_ctz(left);
            auto* slot = reinterpret_cast<__gm__ uint64_t*>(payload_slot<PairWords>(mesh, phase, peer));
            const uint64_t publication = __builtin_cce_ld_dev(slot, 0);
            const auto word = static_cast<uint32_t>(publication >> 32);
            if ((word >> MarkovTokenBits) != tag) continue;
            // A new step enters Target TP8 before reusing this round. Clear
            // the consumed slot so tag wrap cannot expose an earlier winner.
            __builtin_cce_st_dev(uint64_t{0}, slot, 0);
            pending &= ~(1u << peer);
            const VocabWinner candidate{__builtin_bit_cast(float, static_cast<uint32_t>(publication)),
                                        static_cast<int>(word & MarkovTokenMask)};
            if (candidate.score > winner.score ||
                (candidate.score == winner.score && candidate.token < winner.token)) winner = candidate;
        }
        if (--polls == 0 && pending) {
            if (get_sys_cnt() >= deadline) {
                __builtin_cce_st_dev(0x400u, pointer<uint32_t>(mesh.fault), 0);
                break;
            }
            polls = 32;
        }
    }
    dsb(DSB_DDR);
    return winner;
}

template <bool PublishReady = false, int ProposalCount>
__aicore__ inline void overlap_markov_join(const __gm__ MarkovPacket<ProposalCount>& args, int step)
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
        if constexpr (PublishReady) send_markov_word(mesh, local, phase, block);
        else send_markov_winner(mesh, local, phase, block);
    }
    // The predecessor table row stays valid while the receiver publishes the next embedding.
    if (role() == 2 && block == 1) confidence_from_predecessor(args, step);
    if (role() == 2 && block == 0) {
        const auto local = fold_vocab_row(packet);
        const auto winner = PublishReady ? receive_markov_word(mesh, local, phase)
                                         : receive_markov_winner(mesh, local, phase);
        const auto score_bits = __builtin_bit_cast(uint32_t, winner.score);
        if (static_cast<uint32_t>(winner.token) >= markov_projection::ModelVocabSize ||
            (score_bits & 0x7f800000u) == 0x7f800000u)
            __builtin_cce_st_dev(0x200u, pointer<uint32_t>(mesh.fault), 0);
        auto* score = pointer<float>(select.winner_scores);
        if constexpr (PublishReady) {
            // IDs are laid out on 64 B boundaries. Publish token and epoch in
            // one aligned store so Cube can read the W1 row directly.
            const uint64_t publication = (static_cast<uint64_t>(mesh.epoch) << 32) |
                static_cast<uint32_t>(winner.token);
            __builtin_cce_st_dev(publication, pointer<uint64_t>(select.winner_ids), 0);
        } else {
            auto* id = pointer<int32_t>(select.winner_ids);
            *id = winner.token;
            dcci(id, SINGLE_CACHE_LINE);
            if (step + 1 < ProposalCount) markov_embed(args, step + 1, winner.token);
        }
        *score = winner.score;
        dcci(score, SINGLE_CACHE_LINE);
    }
}
#endif

#ifdef __DAV_CUBE__
__aicore__ __attribute__((noinline)) uint32_t wait_markov_ready(__gm__ uint64_t* ready, uint32_t epoch,
                                                               __gm__ uint32_t* fault)
{
    const auto limit = get_sys_cnt() + MeshTimeoutTicks;
    uint64_t publication = __builtin_cce_ld_dev(ready, 0);
    while (static_cast<uint32_t>(publication >> 32) != epoch) {
        if (get_sys_cnt() >= limit) {
            __builtin_cce_st_dev(0x100u, fault, 0);
            publication = 0;
            break;
        }
        publication = __builtin_cce_ld_dev(ready, 0);
    }
    // W1 is immutable. The acquire only orders the token load before MTE2.
    PtoSetWaitFlag<PIPE_S, PIPE_MTE2>();
    const auto token = static_cast<uint32_t>(publication);
    return token < markov_projection::ModelVocabSize ? token : 0;
}
#elif defined(__DAV_VEC__)
template <int NT>
__aicore__ inline void fold_retained_draft(__gm__ int64_t* args, int col, int tile, int row,
                                           WorkerWinners<1>& winners)
{
    using namespace markov_projection;
    constexpr int Half = NT / 2;
    const int slot = tile % 2;
    auto* bias = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(PipelinedBiasUb + slot * LogitsSlotBytes));
    auto* logits = reinterpret_cast<__ubuf__ float*>(
        static_cast<uintptr_t>(PipelinedLogitsUb + tile * LogitsSlotBytes)) + row * Half;
    wait_intra_block(PIPE_S, Ready + 2 * slot);
    PtoSetWaitFlag<PIPE_S, PIPE_V>();
    const int token = static_cast<int32_t>(args[6]) + col + get_subblockid() * Half;
    winners.update<Half, true>(bias, logits, token, 1, tile == 0);
    PtoSetWaitFlag<PIPE_V, PIPE_S>();
    set_intra_block(PIPE_S, Free + 2 * slot);
}

__aicore__ inline void fold_retained_draft_row(__gm__ int64_t* args, int row)
{
    using markov_projection::VocabTile;
    WorkerWinners<1> winners;
    const int vocab = args[7];
    const int block = get_block_idx();
    int tile = 0;
    for (int col = block * VocabTile; col < vocab; col += get_block_num() * VocabTile, ++tile) {
        if (vocab - col == 32) fold_retained_draft<32>(args, col, tile, row, winners);
        else fold_retained_draft<VocabTile>(args, col, tile, row, winners);
    }
    winners.publish(data<float>(args, 3), data<int32_t>(args, 4),
                    2 * block + get_subblockid(), 2 * get_block_num(), 1);
}
#endif

template <int ProposalCount>
__aicore__ inline void run_markov_pipelined(const __gm__ MarkovPacket<ProposalCount>& args)
{
    static_assert(ProposalCount == 7);
    // The V7 host binds one shared W2 shard and independent per-row winner
    // buffers. The fused epilogue has already populated row zero's winners.
    constexpr int DraftVocab = 16160;
    if (!shared_markov_weights(args) || pointer<int64_t>(args.score[0])[7] != DraftVocab) {
        if (get_block_idx() == 0 && role() == 1)
            __builtin_cce_st_dev(0x80u, pointer<uint32_t>(args.mesh.fault), 0);
        join();
        return;
    }
#if defined(__DAV_CUBE__)
    markov_projection::prime(pointer<int64_t>(args.score[0]));
#elif defined(__DAV_VEC__)
    overlap_markov_join<true>(args, 0);
#endif
    // Each AIV parks on its own Cube's bias credit. Cube reads the winning
    // predecessor directly from W1 once the previous round publishes its ID.
    for (int step = 1; step < ProposalCount; ++step) {
        auto* score = pointer<int64_t>(args.score[step]);
#if defined(__DAV_CUBE__)
        auto* ready = pointer<uint64_t>(args.select[step - 1].winner_ids);
        const auto token = wait_markov_ready(ready, args.mesh.epoch, pointer<uint32_t>(args.mesh.fault));
        auto* predecessor = pointer<bfloat16_t>(args.previous_weight) + token * markov_projection::Rank;
        markov_projection::run_retained<markov_projection::PipelinedBiasUb, true>(score, predecessor);
#elif defined(__DAV_VEC__)
        fold_retained_draft_row(score, step);
        wait_vocab_workers();
        overlap_markov_join<true>(args, step);
#endif
    }
    join();
}

// One 32-triplet native MIX invocation. Each proposal owns a
// separate mailbox row so a faster peer cannot overwrite a live winner.
template <int ProposalCount>
__aicore__ inline void run_markov(const __gm__ MarkovPacket<ProposalCount>& args, bool first_ready = false)
{
#if !defined(DSPARK_TIMING_OFF) || !DSPARK_TIMING_OFF
    const auto start = args.receipt ? get_sys_cnt() : 0;
#endif
#if defined(__DAV_CUBE__)
    const bool retain = shared_markov_weights(args);
    if (retain) markov_projection::prime(pointer<int64_t>(args.score[0]));
#endif
#if defined(__DAV_VEC__)
    if (first_ready) overlap_markov_join(args, 0);
    if (!first_ready && role() == 2 && get_block_idx() == 0) markov_embed(args, 0);
#endif
    join();
    for (int step = first_ready ? 1 : 0; step < ProposalCount; ++step) {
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
#if !defined(DSPARK_TIMING_OFF) || !DSPARK_TIMING_OFF
    finish(args.receipt, args.mesh.epoch, start);
#endif
}

}  // namespace dsv41::aux
