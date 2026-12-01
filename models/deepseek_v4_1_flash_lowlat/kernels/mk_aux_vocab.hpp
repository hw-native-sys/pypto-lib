// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------


#pragma once

#include "mk_aux_shared.hpp"
#include "vocab_argmax.hpp"
#include "phase2_codec.hpp"

#define get_block_idx(args) get_block_idx()
#define get_block_num(args) get_block_num()
#if defined(__DAV_VEC__)
namespace dsv41::aux::fold_impl {
#define kernel_entry mk_aux_fold_impl
#include "vocab_rank_argmax.cpp"
#undef kernel_entry
}
#endif
#undef get_block_idx
#undef get_block_num

namespace dsv41::aux {

struct VocabJoin {
    uint64_t fold;
    uint64_t scores;
    uint64_t ids;
    uint64_t local;
    uint64_t winner_scores;
    uint64_t winner_ids;
};
static_assert(sizeof(VocabJoin) == 48);

__aicore__ inline void wait_vocab_workers()
{
#if defined(__DAV_VEC__)
    pipe_barrier(PIPE_MTE3);
    dsb(DSB_DDR);
    pto::SYNCALL<pto::SyncCoreType::AIVOnly>();
#endif
}

#if defined(__DAV_VEC__)
struct VocabWinner {
    float score;
    int token;
};

__aicore__ inline VocabWinner load_winner(__gm__ int32_t* pair, bool single)
{
    if (single) {
        const auto words = __builtin_cce_ld_dev(reinterpret_cast<__gm__ uint64_t*>(pair), 0);
        return {__builtin_bit_cast(float, static_cast<uint32_t>(words)), static_cast<int32_t>(words >> 32)};
    }
    dcci(pair, SINGLE_CACHE_LINE);
    return {__builtin_bit_cast(float, pair[0]), pair[1]};
}

__aicore__ inline void send_one_pair(const __gm__ Mesh& mesh, __gm__ int32_t* pair, int phase, int link)
{
    if (link >= mesh.ranks - 1) return;
    const int peer = link + (link >= mesh.rank);
    auto* dst = peer_address(payload_slot<PairWords>(mesh, phase, mesh.rank), mesh, peer);
    auto* wire = reinterpret_cast<__gm__ uint64_t*>(dst);
    __builtin_cce_st_dev(__builtin_cce_ld_dev(reinterpret_cast<__gm__ uint64_t*>(pair), 0), wire, 0);
    dsb(DSB_DDR);
    auto* flag = peer_address(flag_slot(mesh, phase, mesh.rank), mesh, peer);
    __builtin_cce_st_dev(mesh.epoch, flag, 0);
    dsb(DSB_DDR);
}
__aicore__ inline VocabWinner fold_vocab_row(__gm__ int64_t* packet, int row = 0)
{
    if (packet[6] != 0) {
        auto* enabled = data<int32_t>(packet, 2);
        dcci(enabled, SINGLE_CACHE_LINE);
        if (*enabled == 0) return {0.0f, static_cast<int>(packet[5])};
    }
    Tile<TileType::Vec, float, 1, VocabWorkers> scores;
    Tile<TileType::Vec, int32_t, 1, VocabWorkers> ids;
    Tile<TileType::Vec, float, 1, PairWords> score;
    Tile<TileType::Vec, int32_t, 1, PairWords> token;
    TASSIGN(scores, 0);
    TASSIGN(ids, 256);
    TASSIGN(score, 512);
    TASSIGN(token, 576);
    GM<float, 1, VocabWorkers> in_scores(data<float>(packet, 0) + row * VocabWorkers, {1, VocabWorkers}, {1, VocabWorkers});
    GM<int32_t, 1, VocabWorkers> in_ids(data<int32_t>(packet, 1) + row * VocabWorkers, {1, VocabWorkers}, {1, VocabWorkers});
    TLOAD(scores, in_scores);
    TLOAD(ids, in_ids);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
#ifdef DSPARK_RESIDENT_PYPTO_LEAVES
    static_assert(VocabWorkers * sizeof(float) == ::pypto_direct::vocab_rank_fold_offsets[1]);
    static_assert(512 == ::pypto_direct::vocab_rank_fold_offsets[2]);
    static_assert(576 == ::pypto_direct::vocab_rank_fold_offsets[3]);
    ::pypto_direct::vocab_rank_fold((__ubuf__ float*)scores.data());
#else
    argmax_values<false>((__ubuf__ float*)scores.data(), nullptr, (__ubuf__ int32_t*)ids.data(),
                         (__ubuf__ float*)score.data(), (__ubuf__ int32_t*)token.data(), 0, VocabWorkers);
#endif
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    return {score.GetValue(0), token.GetValue(0)};
}

__aicore__ inline uint64_t winner_bits(VocabWinner winner)
{
    return __builtin_bit_cast(uint32_t, winner.score) |
           (static_cast<uint64_t>(static_cast<uint32_t>(winner.token)) << 32);
}

__aicore__ inline void send_winner_value(const __gm__ Mesh& mesh, VocabWinner winner, int phase, int link)
{
    if (link >= mesh.ranks - 1) return;
    const int peer = link + (link >= mesh.rank);
    auto* row = peer_address(payload_slot<PairWords>(mesh, phase, mesh.rank), mesh, peer);
    __builtin_cce_st_dev(winner_bits(winner), reinterpret_cast<__gm__ uint64_t*>(row), 0);
    dsb(DSB_DDR);
    auto* flag = peer_address(flag_slot(mesh, phase, mesh.rank), mesh, peer);
    __builtin_cce_st_dev(mesh.epoch, flag, 0);
    dsb(DSB_DDR);
}

__aicore__ inline unsigned available_vocab_peers(const __gm__ Mesh& mesh, int phase, int worker)
{
    const unsigned remote = ((1u << mesh.ranks) - 1u) & ~(1u << mesh.rank);
    unsigned pending = remote;
    const auto deadline = get_sys_cnt() + MeshTimeoutTicks;
    while (pending && get_sys_cnt() < deadline) {
        unsigned check = pending;
        while (check) {
            const int peer = __builtin_ctz(check);
            const unsigned bit = 1u << peer;
            check &= ~bit;
            auto* flag = reinterpret_cast<__gm__ uint32_t*>(flag_slot(mesh, phase, peer));
            if (__builtin_cce_ld_dev(flag, 0) == mesh.epoch) pending &= ~bit;
        }
    }
    if (pending) {
        auto* fault = pointer<uint32_t>(mesh.fault) + worker * SignalWords;
        __builtin_cce_st_dev(1 + __builtin_ctz(pending), fault, 0);
    }
    dsb(DSB_DDR);
    return remote & ~pending;
}

__aicore__ inline VocabWinner receive_single_row(const __gm__ Mesh& mesh, VocabWinner winner, int phase)
{
    for (int peer = 0; peer < mesh.ranks; ++peer) {
        if (peer == mesh.rank || !wait_peer(mesh, phase, peer, 0)) continue;
        const auto candidate = load_winner(payload_slot<PairWords>(mesh, phase, peer), true);
        if (candidate.score > winner.score ||
            (candidate.score == winner.score && candidate.token < winner.token)) winner = candidate;
    }
    return winner;
}
#endif


__aicore__ inline void vocab_join(const __gm__ VocabJoin& args, const __gm__ Mesh& mesh, int rows, int phase,
                                 bool join_tail = true)
{
#if defined(__DAV_VEC__)
    const int block = get_block_idx();
    if (role() == 1 && block < rows) {
        fold_impl::mk_aux_fold_impl(pointer<int64_t>(args.fold));
        dsb(DSB_DDR);
        auto* score = pointer<int32_t>(args.scores) + block * PairWords;
        auto* id = pointer<int32_t>(args.ids) + block * PairWords;
        auto* pair = pointer<uint64_t>(args.local) + block;
        // Rows share a line. An aligned device store publishes the score and
        // ID together without dirtying adjacent slots in the scalar cache.
        const auto score_bits = static_cast<uint32_t>(__builtin_cce_ld_dev(score, 0));
        const auto token = static_cast<uint32_t>(__builtin_cce_ld_dev(id, 0));
        const uint64_t words = score_bits | (static_cast<uint64_t>(token) << 32);
        __builtin_cce_st_dev(words, pair, 0);
    }
#endif
    join();
#if defined(__DAV_VEC__)
    if (role() == 1) {
        if (rows == 1) send_one_pair(mesh, pointer<int32_t>(args.local), phase, block);
        else
            send<PairWords>(mesh, pointer<int32_t>(args.local), phase, block);
    }
    // The row lanes may wait while other lanes are sending. The transfer
    // phase is finished by the join before any lane enters the next step.
    if (role() == 2 && block < rows) {
        auto* own = pointer<int32_t>(args.local) + 2 * block;
        const bool single = rows == 1;
        const auto local = load_winner(own, single);
        float score = local.score;
        int token = local.token;
        for (int peer = 0; peer < mesh.ranks; ++peer) {
            if (peer == mesh.rank || !wait_peer(mesh, phase, peer, block)) continue;
            auto* pair = payload_slot<PairWords>(mesh, phase, peer) + 2 * block;
            const auto next = load_winner(pair, single);
            const auto other = next.score;
            const int id = next.token;
            if (other > score || (other == score && id < token)) {
                score = other;
                token = id;
            }
        }
        auto* out_id = pointer<int32_t>(args.winner_ids) + block * PairWords;
        auto* out_score = pointer<float>(args.winner_scores) + block * PairWords;
        *out_id = token;
        *out_score = score;
        dcci(out_id, SINGLE_CACHE_LINE);
        dcci(out_score, SINGLE_CACHE_LINE);
    }
#endif
    if (join_tail) join();
}

}  // namespace dsv41::aux
