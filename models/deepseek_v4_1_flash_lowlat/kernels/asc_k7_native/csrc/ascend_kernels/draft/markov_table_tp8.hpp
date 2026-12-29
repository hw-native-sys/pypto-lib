#pragma once
#include <dsv41_k7/draft_if.hpp>
#include <dsv41_k7/moe_draft_local_contract.hpp>
#include "draft_fast_kernels.hpp"

#ifdef __CCE_AICORE__
namespace dsv41_k7::draft::markov_table {

using LocalContract = dsv41_k7::DraftTailContract;
using namespace dsv41;
using namespace dsv41::aux;
using namespace dsv41::aux::markov_projection;

constexpr int Vocabulary = kVocabPerRank;
constexpr int GlobalVocabulary = kMarkovPredecessorRows;
static_assert(Vocabulary % 64 == 32 && GlobalVocabulary % M == 0);
static_assert(GlobalVocabulary == ModelVocabSize);
using Packet = MarkovPacket<kSpecDraftTokens>;

#ifdef __DAV_CUBE__
template <int Columns>
__aicore__ inline void store_panel(__gm__ float* output, int tile)
{
    Acc<Columns> result;
    TASSIGN(result, 0);
    project_retained(result, tile, 0);
    store_acc<float, Columns, M, pto::TStoreL2Hint::NotAllocClean>(result, output, Vocabulary);
}

__aicore__ __attribute__((noinline)) inline void build(
    __gm__ bfloat16_t* previous, __gm__ bfloat16_t* weight, __gm__ float* table, int cluster)
{
    int tile = 0;
    for (int col = cluster * VocabTile; col < Vocabulary; col += kNumClusters * VocabTile, ++tile) {
        if (col + VocabTile <= Vocabulary) prime_panel<VocabTile>(weight + col * Rank, tile);
        else prime_panel<32>(weight + col * Rank, tile);
    }
    for (int row = 0; row < GlobalVocabulary; row += M) {
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            MatNZ<bfloat16_t, M, Chunk> a;
            TASSIGN(a, half * M * Chunk * sizeof(bfloat16_t));
            dsv41::GM<bfloat16_t, M, Chunk> source(previous + row * Rank + half * Chunk, {M, Chunk}, {M, Rank});
            TLOAD(a, source);
        }
        PtoSetWaitFlag<PIPE_MTE2, PIPE_MTE1>();
        int slot = 0;
        for (int col = cluster * VocabTile; col < Vocabulary; col += kNumClusters * VocabTile, ++slot) {
            auto* out = table + int64_t{row} * Vocabulary + col;
            if (col + VocabTile <= Vocabulary) store_panel<VocabTile>(out, slot);
            else store_panel<32>(out, slot);
        }
        PtoSetWaitFlag<PIPE_MTE1, PIPE_MTE2>();
    }
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
}
#endif

#ifdef __DAV_VEC__
using WinnerTile = pto::Tile<pto::TileType::Vec, uint32_t, 1, 8>;
using VocabRowTile = pto::Tile<pto::TileType::Vec, float, 1, Vocabulary>;
using Vec64F32 = pto::Tile<pto::TileType::Vec, float, 1, 64>;
using Vec64I32 = pto::Tile<pto::TileType::Vec, int32_t, 1, 64>;

constexpr int kChunkCols = LocalContract::kMarkovChunkCols;
constexpr int kLastChunkCols = Vocabulary - 3 * kChunkCols;  // 3872
static_assert(kLastChunkCols == 3872 && kLastChunkCols % 64 == 32);
using Chunk4kTile = pto::Tile<pto::TileType::Vec, float, 1, kChunkCols>;
using ChunkTailTile = pto::Tile<pto::TileType::Vec, float, 1, kLastChunkCols>;

// Pipelined 1-AIV 4-chunk argmax over (bias + logits):
//   - Chunk 0..2: 4096 floats (16 KiB) each; Chunk 3: 3872 floats (15.125 KiB).
//   - Accumulates running 64-lane vector (best_vec, id_vec) in UB across chunks,
//     reducing to scalar (token, score) only once on the final chunk!
//   - Exact tie-breaking: keeps lowest token ID on exact float ties (0-ULP bit-exact).
template <bool FirstChunk, bool LastChunk>
__tf__ __aicore__ inline void scan_chunk_vf(
    Chunk4kTile::TileDType __in__ bias_arg,
    Chunk4kTile::TileDType __in__ logits_arg,
    Vec64F32::TileDType best_vec_arg,
    Vec64I32::TileDType id_vec_arg,
    WinnerTile::TileDType __out__ result_arg,
    uint32_t base_col, uint16_t width)
{
    auto* b = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(bias_arg));
    auto* x = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(logits_arg));
    auto* bv = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(best_vec_arg));
    auto* iv = reinterpret_cast<__ubuf__ int32_t*>(__cce_get_tile_ptr(id_vec_arg));
    auto* output = reinterpret_cast<__ubuf__ uint32_t*>(__cce_get_tile_ptr(result_arg));
    __VEC_SCOPE__ {
        const auto full = pset_b32(PAT_ALL);
        const auto tail = pset_b32(PAT_VL32);
        const auto scalar = pset_b32(PAT_VL1);
        RegTensor<float> best, upper, left, right, sum, left1, right1, sum1;
        RegTensor<int32_t> ids, ids1, run, run1;
        const uint16_t half = (width / 128) * 64;  // 2048 for 4096, 1920 for 3872
        vci(run, static_cast<int32_t>(base_col), INC_ORDER);
        vci(run1, static_cast<int32_t>(base_col + half), INC_ORDER);
        vlds(left, b, 0, NORM);
        vlds(right, x, 0, NORM);
        vlds(left1, b, half, NORM);
        vlds(right1, x, half, NORM);
        vadd(best, left, right, full, MODE_ZEROING);
        vadd(upper, left1, right1, full, MODE_ZEROING);
        ids = run;
        ids1 = run1;
        for (uint16_t col = 64; col < half; col += 64) {
            vlds(left, b, col, NORM);
            vlds(left1, b, col + half, NORM);
            vlds(right, x, col, NORM);
            vlds(right1, x, col + half, NORM);
            vadd(sum, left, right, full, MODE_ZEROING);
            vadd(sum1, left1, right1, full, MODE_ZEROING);
            vadds(run, run, 64, full, MODE_ZEROING);
            vadds(run1, run1, 64, full, MODE_ZEROING);
            MaskReg improved, improved1;
            vcmp_gt(improved, sum, best, full);
            vcmp_gt(improved1, sum1, upper, full);
            vsel(ids, run, ids, improved);
            vsel(ids1, run1, ids1, improved1);
            vsel(best, sum, best, improved);
            vsel(upper, sum1, upper, improved1);
        }
        if constexpr (LastChunk) {
            // Tail 32 columns for Chunk 3 (width == 3872 = 2 * 1920 + 32)
            vlds(left1, b, 2 * half, NORM);
            vlds(right1, x, 2 * half, NORM);
            vadd(sum1, left1, right1, tail, MODE_ZEROING);
            vadds(run1, run1, 64, full, MODE_ZEROING);
            MaskReg improved;
            vcmp_gt(improved, sum1, upper, tail);
            vsel(ids1, run1, ids1, improved);
            vsel(upper, sum1, upper, improved);
        }
        // Merge upper into best (upper has higher token IDs -> strictly greater wins).
        MaskReg improved;
        vcmp_gt(improved, upper, best, full);
        vsel(ids, ids1, ids, improved);
        vsel(best, upper, best, improved);

        if constexpr (!FirstChunk) {
            mem_bar(VST_VLD);
            RegTensor<float> prev_b;
            RegTensor<int32_t> prev_id;
            vlds(prev_b, bv, 0, NORM);
            vlds(prev_id, iv, 0, NORM);
            // Current chunk has strictly higher token IDs than prev -> strictly greater wins.
            MaskReg take;
            vcmp_gt(take, best, prev_b, full);
            vsel(ids, ids, prev_id, take);
            vsel(best, best, prev_b, take);
        }
        if constexpr (!LastChunk) {
            vsts(best, bv, 0, NORM_B32, full);
            vsts(ids, iv, 0, NORM_B32, full);
        } else {
            RegTensor<int32_t> invalid, picked;
            vbr(invalid, INT32_MAX);
            vcmax(sum, best, full);
            vdup(sum, sum, full, POS_LOWEST, MODE_ZEROING);
            MaskReg ties;
            vcmp_eq(ties, best, sum, full);
            vsel(ids, ids, invalid, ties);
            vcmin(picked, ids, full, MODE_ZEROING);
            vsts(reinterpret_cast<RegTensor<uint32_t>&>(picked), output, 0, ONEPT_B32, scalar);
            vsts(reinterpret_cast<RegTensor<uint32_t>&>(sum), output + 1, 0, ONEPT_B32, scalar);
        }
    }
}

// Inline per-tile argmax accumulator used during Draft LM Head for Round 0!
// Supports Half == 64 (128-col), Half == 32 (64-col), and Half == 16 (32-col).
template <int Half>
__tf__ __aicore__ inline void merge_markov_tile_vf(
    __ubuf__ float* logits_row0, __ubuf__ float* bias_slice,
    __ubuf__ float* best_score_ub, __ubuf__ int32_t* best_id_ub,
    int32_t base_col, bool first_tile)
{
    static_assert(Half == 64 || Half == 32 || Half == 16);
    __VEC_SCOPE__ {
        const auto full = pset_b32(PAT_ALL);
        MaskReg active;
        if constexpr (Half == 64) active = pset_b32(PAT_ALL);
        else if constexpr (Half == 32) active = pset_b32(PAT_VL32);
        else active = pset_b32(PAT_VL16);
        const auto scalar = pset_b32(PAT_VL1);
        RegTensor<float> best, left, right, sum;
        RegTensor<int32_t> ids, run, invalid, picked;
        vbr(invalid, INT32_MAX);
        vci(run, base_col, INC_ORDER);
        vlds(left, bias_slice, 0, NORM);
        vlds(right, logits_row0, 0, NORM);
        vadd(best, left, right, active, MODE_ZEROING);
        ids = run;
        if constexpr (Half < 64) {
            RegTensor<float> neg_inf;
            vbr(neg_inf, -3.402823466e38f);
            vsel(best, best, neg_inf, active);
        }
        MaskReg ties;
        vcmax(sum, best, full);
        vdup(sum, sum, full, POS_LOWEST, MODE_ZEROING);
        vcmp_eq(ties, best, sum, full);
        vsel(ids, ids, invalid, ties);
        vcmin(picked, ids, full, MODE_ZEROING);

        if (!first_tile) {
            RegTensor<float> prev_s;
            RegTensor<int32_t> prev_id;
            vlds(prev_s, best_score_ub, 0, BRC_B32);
            vlds(prev_id, best_id_ub, 0, BRC_B32);
            MaskReg better, eq, smaller_id, take_new;
            vcmp_gt(better, sum, prev_s, scalar);
            vcmp_eq(eq, sum, prev_s, scalar);
            vcmp_lt(smaller_id, picked, prev_id, scalar);
            pand(take_new, eq, smaller_id, scalar);
            por(take_new, better, take_new, scalar);
            vsel(sum, sum, prev_s, take_new);
            vsel(picked, picked, prev_id, take_new);
        }
        vsts(sum, best_score_ub, 0, ONEPT_B32, scalar);
        vsts(picked, best_id_ub, 0, ONEPT_B32, scalar);
    }
}

using Cand64Tile = Tile<TileType::Vec, float, 1, 64, BLayout::RowMajor, 1, 64>;
using Cand64IdTile = Tile<TileType::Vec, int32_t, 1, 64, BLayout::RowMajor, 1, 64>;

__tf__ __aicore__ inline void fold_64_winners_vf(
    Cand64Tile::TileDType __in__ scores_arg,
    Cand64IdTile::TileDType __in__ ids_arg,
    WinnerTile::TileDType __out__ out_arg)
{
    auto* sc = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(scores_arg));
    auto* id = reinterpret_cast<__ubuf__ int32_t*>(__cce_get_tile_ptr(ids_arg));
    auto* out = reinterpret_cast<__ubuf__ uint32_t*>(__cce_get_tile_ptr(out_arg));
    __VEC_SCOPE__ {
        const auto full = pset_b32(PAT_ALL);
        const auto scalar = pset_b32(PAT_VL1);
        RegTensor<float> vals, best;
        RegTensor<int32_t> ids, invalid, picked;
        vbr(invalid, INT32_MAX);
        vlds(vals, sc, 0, NORM);
        vlds(ids, id, 0, NORM);
        vcmax(best, vals, full);
        vdup(best, best, full, POS_LOWEST, MODE_ZEROING);
        MaskReg ties;
        vcmp_eq(ties, vals, best, full);
        vsel(ids, ids, invalid, ties);
        vcmin(picked, ids, full, MODE_ZEROING);
        vsts(reinterpret_cast<RegTensor<uint32_t>&>(picked), out, 0, ONEPT_B32, scalar);
        vsts(reinterpret_cast<RegTensor<uint32_t>&>(best), out + 1, 0, ONEPT_B32, scalar);
    }
}

__aicore__ __attribute__((noinline)) inline bool wait_markov_winner(
    __gm__ uint64_t* winner_word, __gm__ uint32_t* fault, uint32_t epoch)
{
    const auto deadline = get_sys_cnt() + dsv41::aux::MeshTimeoutTicks;
    for (unsigned polls = 32;;) {
        const uint64_t w = __builtin_cce_ld_dev(winner_word, 0);
        if (static_cast<uint32_t>(w >> 32) == epoch) return true;
        if (--polls == 0) {
            if (get_sys_cnt() >= deadline || __builtin_cce_ld_dev(fault, 0)) return false;
            polls = 32;
        }
    }
}

// Target rows and Markov steps use identical rank-local 64-byte slots.
// Every word is immutable from its tagged publication until our clear.
// Reading a complete snapshot issues the seven independent loads before
// the first score comparison. Each round owns a distinct phase.
static_assert(kTpWorldSize == 8 && PairWords == 16);
__aicore__ inline void send_all(const __gm__ Mesh& mesh, VocabWinner local, int phase)
{
    const unsigned rank = mesh.rank;
    auto* own = payload_slot<PairWords>(mesh,phase,rank);
    const uint32_t id = static_cast<uint32_t>(local.token);
    const uint32_t tag = markov_tag(mesh.epoch) << MarkovTokenBits;
    const uint64_t word = (uint64_t{tag | (id < GlobalVocabulary ? id : MarkovTokenMask)} << 32)
                        | __builtin_bit_cast(uint32_t,local.score);
#pragma unroll
    for (int j = 1; j < kTpWorldSize; ++j) {
        auto* dst = reinterpret_cast<__gm__ uint64_t*>(peer_address(own,mesh,rank ^ j));
        __builtin_cce_st_dev(word,dst,0);
    }
    dsb(DSB_DDR);
}

__aicore__ __attribute__((noinline)) inline VocabWinner receive_all(
    const __gm__ Mesh& mesh, VocabWinner local, int phase)
{
    const auto deadline = get_sys_cnt() + MeshTimeoutTicks;
    const uint32_t tag = markov_tag(mesh.epoch);
    const unsigned rank = mesh.rank;
    auto* base = reinterpret_cast<__gm__ uint64_t*>(payload_slot<PairWords>(mesh,phase,0));
    uint64_t words[7];
    for (unsigned polls = 32;;) {
#pragma unroll
        for (int i = 0; i < 7; ++i)
            words[i] = __builtin_cce_ld_dev(base + (rank ^ (i + 1)) * (PairWords / 2),0);
        uint32_t mismatch = 0;
#pragma unroll
        for (int i = 0; i < 7; ++i)
            mismatch |= static_cast<uint32_t>(words[i] >> (32 + MarkovTokenBits)) ^ tag;
        if (!mismatch) break;
        if (--polls == 0) {
            if (get_sys_cnt() >= deadline) {
                __builtin_cce_st_dev(0x400u,pointer<uint32_t>(mesh.fault),0);
                dsb(DSB_DDR);
                return local;
            }
            polls = 32;
        }
    }
#pragma unroll
    for (int i = 0; i < 7; ++i)
        __builtin_cce_st_dev(uint64_t{0},base + (rank ^ (i + 1)) * (PairWords / 2),0);
#pragma unroll
    for (int i = 0; i < 7; ++i) {
        const float score = __builtin_bit_cast(float,static_cast<uint32_t>(words[i]));
        const int id = static_cast<int>((words[i] >> 32) & MarkovTokenMask);
        if (score > local.score || (score == local.score && id < local.token))
            local = VocabWinner{score,id};
    }
    dsb(DSB_DDR);
    return local;
}

// Fast 1-AIV (c0 role == 2) 4-chunk double-buffered pipelined Markov scanner:
//   - Round 0: instant 64-winner fold (computed inline during Draft LM Head),
//     preloading logits[1] into LogitsUb[0] overlapped with Round-0 HCCS flight!
//   - Rounds 1..6: double-buffered 16 KiB NotAllocKeep bias loads overlapped with
//     4096-float vector argmax AND background prefetch of logits[step + 1] during
//     Chunk 3 + HCCS flight! Zero cross-cluster mailboxes or extra dsb(DSB_DDR).
__aicore__ __attribute__((noinline)) inline void scan_chunked(
    const __gm__ Packet& packet, __gm__ const float* table,
    __gm__ uint32_t* cand_scores, __gm__ uint32_t* cand_ids,
    runtime::TargetTrace* trace, bool inline_round0)
{
    const auto& mesh = packet.mesh;
    auto* score_args = pointer<int64_t>(packet.score[0]);
    auto* logits = data<float>(score_args, 2);
    auto* fault = pointer<uint32_t>(mesh.fault);
    if (mesh.ranks != kTpWorldSize || mesh.rank >= kTpWorldSize ||
        score_args[6] != mesh.rank * Vocabulary || score_args[7] != Vocabulary) {
        if (inline_round0) {
            wait_intra_block(PIPE_S, LocalContract::Intra::kMarkovLocal);
            dsb(DSB_DDR);
        }
        __builtin_cce_st_dev(0x80u, fault, 0);
        return;
    }

    constexpr int LogitsSlotBytes = LocalContract::Ub::kMarkovLogitsSlot;                     // >= 16160 * 4 = 64640 B
    constexpr int LogitsUb0 = 0;                               // 0 .. 64 KiB
    constexpr int LogitsUb1 = LogitsSlotBytes;                 // 64 .. 128 KiB
    constexpr int BiasUb0 = LocalContract::Ub::kMarkovBias0;               // 128 .. 144 KiB
    constexpr int BiasUb1 = BiasUb0 + kChunkCols * 4;          // 144 .. 160 KiB
    constexpr int BiasUb2 = BiasUb1 + kChunkCols * 4;          // 160 .. 176 KiB
    constexpr int BiasUb3 = BiasUb2 + kChunkCols * 4;          // 176 .. 192 KiB
    constexpr int BestVecUb = LocalContract::Ub::kMarkovBest;        // 192 KiB (256 B)
    constexpr int IdVecUb = BestVecUb + 256;                   // 256 B
    constexpr int ResultUb = IdVecUb + 256;                    // 32 B
    constexpr int CandScUb = ResultUb + 64;                    // 256 B
    constexpr int CandIdUb = CandScUb + 256;                   // 256 B
    static_assert(CandIdUb + 256 <= 200 * 1024);

    WinnerTile result;
    Vec64F32 best_vec;
    Vec64I32 id_vec;
    TASSIGN(result, ResultUb);
    TASSIGN(best_vec, BestVecUb);
    TASSIGN(id_vec, IdVecUb);

    const uint32_t base_token = mesh.rank * Vocabulary;
    int token = clamp_markov_token(static_cast<int32_t>(__builtin_cce_ld_dev(pointer<uint32_t>(packet.anchor), 0)));

    auto issue_bias_chunk = [&](int tok, int chunk) __aicore__ {
        const int col = chunk * kChunkCols;
        const int ub_off = BiasUb0 + chunk * kChunkCols * 4;
        const event_t ev = static_cast<event_t>(chunk == 0 ? 0 : chunk == 1 ? 1 : chunk == 2 ? 4 : 5);
        auto* src_ptr = const_cast<__gm__ float*>(table) + int64_t{tok} * Vocabulary + col;
        if (chunk < 3) {
            Chunk4kTile dst;
            TASSIGN(dst, ub_off);
            dsv41::GM<float, 1, kChunkCols> src(src_ptr);
            TLOAD<pto::TLoadL2Hint::NotAllocKeep>(dst, src);
        } else {
            ChunkTailTile dst;
            TASSIGN(dst, ub_off);
            dsv41::GM<float, 1, kLastChunkCols> src(src_ptr);
            TLOAD<pto::TLoadL2Hint::NotAllocKeep>(dst, src);
        }
        set_flag(PIPE_MTE2, PIPE_V, ev);
    };

    auto issue_logits_row = [&](int step_idx, int buf) __aicore__ {
        VocabRowTile dst;
        TASSIGN(dst, buf ? LogitsUb1 : LogitsUb0);
        dsv41::GM<float, 1, Vocabulary> src(logits + step_idx * Vocabulary);
        TLOAD(dst, src);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(2 + buf));
    };

    for (int step = 0; step < kSpecDraftTokens; ++step) {
        const auto start = trace ? trace->begin() : 0;
        uint32_t local_token = 0;
        uint32_t local_score = 0;

        if (step == 0 && inline_round0) {
            Cand64Tile sc_ub;
            Cand64IdTile id_ub;
            TASSIGN(sc_ub, CandScUb);
            TASSIGN(id_ub, CandIdUb);
            dsv41::GM<float, 1, 64> g_sc(reinterpret_cast<__gm__ float*>(cand_scores));
            dsv41::GM<int32_t, 1, 64> g_id(reinterpret_cast<__gm__ int32_t*>(cand_ids));
            TLOAD(sc_ub, g_sc);
            TLOAD(id_ub, g_id);
            PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
            fold_64_winners_vf(sc_ub.data(), id_ub.data(), result.data());
            PtoSetWaitFlag<PIPE_V, PIPE_S>();
            local_token = result.GetValue(0);
            local_score = result.GetValue(1);
        } else {
            const int cur_buf = (step - (inline_round0 ? 1 : 0)) & 1;
            const int logits_base = cur_buf ? LogitsUb1 : LogitsUb0;
            if (step == 0) {
                issue_logits_row(0, 0);
            }
            // Only the non-inline first round still needs the anchor
            // row. Later rounds have already issued all four reads.
            if (step == 0) {
                issue_bias_chunk(token,0);
                issue_bias_chunk(token,1);
                issue_bias_chunk(token,2);
                issue_bias_chunk(token,3);
            }
            if (step + 1 < kSpecDraftTokens) {
                issue_logits_row(step + 1, cur_buf ^ 1);
            }

            // Wait for this step's logits row (already preloaded during previous HCCS flight!).
            wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(2 + cur_buf));

            // Chunk 0 (cols 0..4095)
            wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(LocalContract::Events::k0));
            {
                Chunk4kTile b0, l0;
                TASSIGN(b0, BiasUb0);
                TASSIGN(l0, logits_base);
                scan_chunk_vf<true, false>(b0.data(), l0.data(), best_vec.data(), id_vec.data(),
                                           result.data(), base_token, kChunkCols);
            }
            // Chunk 1 (cols 4096..8191)
            wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(LocalContract::Events::k1));
            {
                Chunk4kTile b1, l1;
                TASSIGN(b1, BiasUb1);
                TASSIGN(l1, logits_base + kChunkCols * 4);
                scan_chunk_vf<false, false>(b1.data(), l1.data(), best_vec.data(), id_vec.data(),
                                            result.data(), base_token + kChunkCols, kChunkCols);
            }
            // Chunk 2 (cols 8192..12287)
            wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(LocalContract::Events::k4));
            {
                Chunk4kTile b2, l2;
                TASSIGN(b2, BiasUb2);
                TASSIGN(l2, logits_base + 2 * kChunkCols * 4);
                scan_chunk_vf<false, false>(b2.data(), l2.data(), best_vec.data(), id_vec.data(),
                                            result.data(), base_token + 2 * kChunkCols, kChunkCols);
            }
            // Chunk 3 (cols 12288..16159) + final scalar reduction
            wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(LocalContract::Events::k5));
            {
                Chunk4kTile b3, l3;
                TASSIGN(b3, BiasUb3);
                TASSIGN(l3, logits_base + 3 * kChunkCols * 4);
                scan_chunk_vf<false, true>(b3.data(), l3.data(), best_vec.data(), id_vec.data(),
                                           result.data(), base_token + 3 * kChunkCols, kLastChunkCols);
            }
            // Release BiasUb0..3 and cur_buf logits bank cleanly for next round.
            set_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(LocalContract::Events::k0));
            wait_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(LocalContract::Events::k0));
            PtoSetWaitFlag<PIPE_V, PIPE_S>();
            local_token = result.GetValue(0);
            local_score = result.GetValue(1);
        }

        const auto local_end = trace ? trace->begin() : 0;
        const int phase = mesh.phase + step;
        const VocabWinner local{__builtin_bit_cast(float, local_score), static_cast<int>(local_token)};
        send_all(mesh,local,phase);
        if (step == 0 && inline_round0) {
            // Retire Draft LM Head GM logits AND preload logits[1] overlapped with Round-0 HCCS!
            wait_intra_block(PIPE_S, LocalContract::Intra::kMarkovLocal);
            dsb(DSB_DDR);
            issue_logits_row(1, 0);
        }
        const auto sent = trace ? trace->begin() : 0;
        const auto winner = receive_all(mesh,local,phase);
        const auto received = trace ? trace->begin() : 0;
        const uint32_t score = __builtin_bit_cast(uint32_t, winner.score);
        const bool valid = static_cast<uint32_t>(winner.token) < GlobalVocabulary &&
                           (score & 0x7f800000u) != 0x7f800000u &&
                           (local_score & 0x7f800000u) != 0x7f800000u;
        if (!valid) __builtin_cce_st_dev(0x200u, fault, 0);
        const uint32_t tok = valid ? static_cast<uint32_t>(winner.token) : 0u;
        token = clamp_markov_token(static_cast<int32_t>(tok));
        // The input is the just-folded global ID. MTE2 is free to issue
        // before this worker publishes the predecessor to confidence.
        if (step + 1 < kSpecDraftTokens) {
            issue_bias_chunk(token,0);
            issue_bias_chunk(token,1);
            issue_bias_chunk(token,2);
            issue_bias_chunk(token,3);
        }
        const uint64_t predecessor = (uint64_t{mesh.epoch} << 32) | tok;
        const auto& select = packet.select[step];
        __builtin_cce_st_dev(predecessor, pointer<uint64_t>(select.winner_ids), 0);
        __builtin_cce_st_dev(score, pointer<uint32_t>(select.winner_scores), 0);
        dsb(DSB_DDR);
        if (trace) {
            trace->end(start,kStageMarkovTableRound,step);
            trace->span(start,local_end,kStageDraftWinnerLocal,step);
            trace->span(local_end,sent,kStageDraftWinnerSent,step);
            trace->span(sent,received,kStageDraftWinnerReceived,step);
        }
    }
    dsb(DSB_DDR);
}

// ============================================================================
// 16-AIV Parallel Cold-HBM Markov Scanner with UB-Resident logits[1..6]
//   - Worker 0: c0 role == 2 (coordinator + cols 0..1023, logs kStageMarkovTableRound)
//   - Workers 1..15: c1..15 role == 1 (cols w*1024 .. min((w+1)*1024, 16160))
//   - Each worker preloads its slice of logits[1..6] (<=24 KiB) ONCE into UB
//     during Round 0's HCCS flight (zero logits GM reads in Rounds 1..6!).
//   - Rounds 1..6: all 16 clusters issue ONE 4 KiB cold bias TLOAD<NotAllocKeep>
//     in parallel across 16 HBM channels, run 16 vector iterations, and publish
//     to 16 private 128B-aligned epoch-tagged slots in cand_scores (zero false sharing).
//   - Exact 0-ULP tie-breaking (lowest token ID wins on exact float ties).
// ============================================================================
    constexpr int kMarkovWorkers = LocalContract::kMarkovWorkers;
    constexpr int kSliceCols = LocalContract::kMarkovSliceCols;
constexpr int kTailSliceCols = Vocabulary - (kMarkovWorkers - 1) * kSliceCols;  // 800
static_assert(kTailSliceCols == 800 && kTailSliceCols % 64 == 32);
using Slice1kTile = pto::Tile<pto::TileType::Vec, float, 1, kSliceCols>;
using SliceTailTile = pto::Tile<pto::TileType::Vec, float, 1, kTailSliceCols>;

template <bool IsTail>
__tf__ __aicore__ inline void scan_slice_vf(
    Slice1kTile::TileDType __in__ bias_arg,
    Slice1kTile::TileDType __in__ logits_arg,
    WinnerTile::TileDType __out__ result_arg,
    uint32_t base_col)
{
    auto* b = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(bias_arg));
    auto* x = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(logits_arg));
    auto* output = reinterpret_cast<__ubuf__ uint32_t*>(__cce_get_tile_ptr(result_arg));
    __VEC_SCOPE__ {
        const auto full = pset_b32(PAT_ALL);
        const auto tail = pset_b32(PAT_VL32);
        const auto scalar = pset_b32(PAT_VL1);
        constexpr uint16_t half = IsTail ? 384 : 512;  // 6*64 for 800 (2*384+32), 8*64 for 1024
        RegTensor<float> best, upper, left, right, sum, left1, right1, sum1;
        RegTensor<int32_t> ids, ids1, run, run1;
        vci(run, static_cast<int32_t>(base_col), INC_ORDER);
        vci(run1, static_cast<int32_t>(base_col + half), INC_ORDER);
        vlds(left, b, 0, NORM);
        vlds(right, x, 0, NORM);
        vlds(left1, b, half, NORM);
        vlds(right1, x, half, NORM);
        vadd(best, left, right, full, MODE_ZEROING);
        vadd(upper, left1, right1, full, MODE_ZEROING);
        ids = run;
        ids1 = run1;
        for (uint16_t col = 64; col < half; col += 64) {
            vlds(left, b, col, NORM);
            vlds(left1, b, col + half, NORM);
            vlds(right, x, col, NORM);
            vlds(right1, x, col + half, NORM);
            vadd(sum, left, right, full, MODE_ZEROING);
            vadd(sum1, left1, right1, full, MODE_ZEROING);
            vadds(run, run, 64, full, MODE_ZEROING);
            vadds(run1, run1, 64, full, MODE_ZEROING);
            MaskReg improved, improved1;
            vcmp_gt(improved, sum, best, full);
            vcmp_gt(improved1, sum1, upper, full);
            vsel(ids, run, ids, improved);
            vsel(ids1, run1, ids1, improved1);
            vsel(best, sum, best, improved);
            vsel(upper, sum1, upper, improved1);
        }
        if constexpr (IsTail) {
            vlds(left1, b, 2 * half, NORM);
            vlds(right1, x, 2 * half, NORM);
            vadd(sum1, left1, right1, tail, MODE_ZEROING);
            vadds(run1, run1, 64, full, MODE_ZEROING);
            MaskReg improved;
            vcmp_gt(improved, sum1, upper, tail);
            vsel(ids1, run1, ids1, improved);
            vsel(upper, sum1, upper, improved);
        }
        MaskReg improved;
        vcmp_gt(improved, upper, best, full);
        vsel(ids, ids1, ids, improved);
        vsel(best, upper, best, improved);

        RegTensor<int32_t> invalid, picked;
        vbr(invalid, INT32_MAX);
        vcmax(sum, best, full);
        vdup(sum, sum, full, POS_LOWEST, MODE_ZEROING);
        MaskReg ties;
        vcmp_eq(ties, best, sum, full);
        vsel(ids, ids, invalid, ties);
        vcmin(picked, ids, full, MODE_ZEROING);
        vsts(reinterpret_cast<RegTensor<uint32_t>&>(picked), output, 0, ONEPT_B32, scalar);
        vsts(reinterpret_cast<RegTensor<uint32_t>&>(sum), output + 1, 0, ONEPT_B32, scalar);
    }
}

__aicore__ inline uint32_t markov_worker_tag(uint32_t epoch, int step)
{
    return ((epoch & 0x0fffffffu) << 3) | static_cast<uint32_t>(step);
}

__aicore__ inline void preload_slice_logits(__gm__ float* logits, int worker, int logits_ub_base)
{
    const int col = worker * kSliceCols;
    const bool is_tail = (worker == kMarkovWorkers - 1);
    for (int s = 1; s < kSpecDraftTokens; ++s) {
        const int off = logits_ub_base + (s - 1) * kSliceCols * static_cast<int>(sizeof(float));
        if (!is_tail) {
            Slice1kTile dst;
            TASSIGN(dst, off);
            dsv41::GM<float, 1, kSliceCols> src(logits + s * Vocabulary + col);
            TLOAD(dst, src);
        } else {
            SliceTailTile dst;
            TASSIGN(dst, off);
            dsv41::GM<float, 1, kTailSliceCols> src(logits + s * Vocabulary + col);
            TLOAD(dst, src);
        }
    }
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(LocalContract::Events::k2));
}

__aicore__ __attribute__((noinline)) inline void scan_parallel_worker(
    const __gm__ Packet& packet, __gm__ const float* table,
    __gm__ uint64_t* slots_128b, int worker)
{
    const auto& mesh = packet.mesh;
    auto* score_args = pointer<int64_t>(packet.score[0]);
    auto* logits = data<float>(score_args, 2);
    auto* fault = pointer<uint32_t>(mesh.fault);
    if (mesh.ranks != kTpWorldSize || mesh.rank >= kTpWorldSize ||
        score_args[6] != mesh.rank * Vocabulary || score_args[7] != Vocabulary) {
        return;
    }

    constexpr int LogitsUb = 0;                                             // 6 * 4096 = 24 KiB
    constexpr int BiasUb = (kSpecDraftTokens - 1) * kSliceCols * 4;         // 24 KiB .. 28 KiB
    constexpr int ResultUb = BiasUb + kSliceCols * 4;                       // 28 KiB (32 B)
    static_assert(ResultUb + 64 <= 64 * 1024);

    // Preload all 6 rows of this worker's slice ONCE during Round 0 HCCS flight!
    preload_slice_logits(logits, worker, LogitsUb);

    const uint32_t col = static_cast<uint32_t>(worker * kSliceCols);
    const uint32_t base_token = mesh.rank * Vocabulary + col;
    const bool is_tail = (worker == kMarkovWorkers - 1);
    const uint32_t epoch = mesh.epoch;
    WinnerTile result;
    TASSIGN(result, ResultUb);

    for (int step = 1; step < kSpecDraftTokens; ++step) {
        auto* prev_word = pointer<uint64_t>(packet.select[step - 1].winner_ids);
        if (!wait_markov_winner(prev_word, fault, epoch) || __builtin_cce_ld_dev(fault, 0)) return;
        const uint32_t prev_tok = static_cast<uint32_t>(__builtin_cce_ld_dev(prev_word, 0) & 0xffffffffu);
        const int token = clamp_markov_token(static_cast<int32_t>(prev_tok));
        auto* bias_ptr = const_cast<__gm__ float*>(table) + int64_t{token} * Vocabulary + col;
        if (!is_tail) {
            Slice1kTile b;
            TASSIGN(b, BiasUb);
            dsv41::GM<float, 1, kSliceCols> src(bias_ptr);
            TLOAD<pto::TLoadL2Hint::NotAllocKeep>(b, src);
        } else {
            SliceTailTile b;
            TASSIGN(b, BiasUb);
            dsv41::GM<float, 1, kTailSliceCols> src(bias_ptr);
            TLOAD<pto::TLoadL2Hint::NotAllocKeep>(b, src);
        }
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(LocalContract::Events::k0));
        if (step == 1) wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(LocalContract::Events::k2));
        wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(LocalContract::Events::k0));

        Slice1kTile b_view, l_view;
        TASSIGN(b_view, BiasUb);
        TASSIGN(l_view, LogitsUb + (step - 1) * kSliceCols * 4);
        if (!is_tail) scan_slice_vf<false>(b_view.data(), l_view.data(), result.data(), base_token);
        else scan_slice_vf<true>(b_view.data(), l_view.data(), result.data(), base_token);
        PtoSetWaitFlag<PIPE_V, PIPE_S>();
        const uint32_t local_tok = result.GetValue(0);
        const uint32_t local_sc = result.GetValue(1);
        __gm__ uint64_t* my_slot = slots_128b + worker * 16;  // 16 * 8 B = 128 B stride!
        __builtin_cce_st_dev((uint64_t{local_tok} << 32) | local_sc, my_slot + 0, 0);
        dsb(DSB_DDR);
        const uint32_t tag = markov_worker_tag(epoch, step);
        __builtin_cce_st_dev((uint64_t{tag} << 32) | 1u, my_slot + 1, 0);
        dsb(DSB_DDR);
    }
}

__aicore__ __attribute__((noinline)) inline void scan_parallel_coordinator(
    const __gm__ Packet& packet, __gm__ const float* table,
    __gm__ uint32_t* cand_scores, __gm__ uint32_t* cand_ids,
    runtime::TargetTrace* trace, bool inline_round0)
{
    const auto& mesh = packet.mesh;
    auto* score_args = pointer<int64_t>(packet.score[0]);
    auto* logits = data<float>(score_args, 2);
    auto* fault = pointer<uint32_t>(mesh.fault);
    if (mesh.ranks != kTpWorldSize || mesh.rank >= kTpWorldSize ||
        score_args[6] != mesh.rank * Vocabulary || score_args[7] != Vocabulary) {
        if (inline_round0) {
            wait_intra_block(PIPE_S, LocalContract::Intra::kMarkovLocal);
            dsb(DSB_DDR);
        }
        __builtin_cce_st_dev(0x80u, fault, 0);
        return;
    }

    constexpr int LogitsUb = 0;                                             // 6 * 4096 = 24 KiB
    constexpr int BiasUb = (kSpecDraftTokens - 1) * kSliceCols * 4;         // 24 KiB .. 28 KiB
    constexpr int ResultUb = BiasUb + kSliceCols * 4;                       // 28 KiB (32 B)
    constexpr int CandScUb = ResultUb + 64;                                 // 256 B
    constexpr int CandIdUb = CandScUb + 256;                                // 256 B
    static_assert(CandIdUb + 256 <= 64 * 1024);

    WinnerTile result;
    TASSIGN(result, ResultUb);
    auto* slots_128b = reinterpret_cast<__gm__ uint64_t*>(cand_scores);
    const uint32_t base_token = mesh.rank * Vocabulary;
    const uint32_t epoch = mesh.epoch;
    int token = clamp_markov_token(static_cast<int32_t>(__builtin_cce_ld_dev(pointer<uint32_t>(packet.anchor), 0)));

    for (int step = 0; step < kSpecDraftTokens; ++step) {
        const auto start = trace ? trace->begin() : 0;
        uint32_t local_token = 0;
        uint32_t local_score = 0;

        if (step == 0) {
            // Round 0: fold 64 inline winners from Draft LM Head!
            Cand64Tile sc_ub;
            Cand64IdTile id_ub;
            TASSIGN(sc_ub, CandScUb);
            TASSIGN(id_ub, CandIdUb);
            dsv41::GM<float, 1, 64> g_sc(reinterpret_cast<__gm__ float*>(cand_scores));
            dsv41::GM<int32_t, 1, 64> g_id(reinterpret_cast<__gm__ int32_t*>(cand_ids));
            TLOAD(sc_ub, g_sc);
            TLOAD(id_ub, g_id);
            PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
            fold_64_winners_vf(sc_ub.data(), id_ub.data(), result.data());
            PtoSetWaitFlag<PIPE_V, PIPE_S>();
            local_token = result.GetValue(0);
            local_score = result.GetValue(1);
        } else {
            // Rounds 1..6: scan worker 0's 1024-col slice in parallel with workers 1..15!
            auto* bias_ptr = const_cast<__gm__ float*>(table) + int64_t{token} * Vocabulary;
            Slice1kTile b_tile, l_tile;
            TASSIGN(b_tile, BiasUb);
            TASSIGN(l_tile, LogitsUb + (step - 1) * kSliceCols * 4);
            dsv41::GM<float, 1, kSliceCols> src(bias_ptr);
            TLOAD<pto::TLoadL2Hint::NotAllocKeep>(b_tile, src);
            set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(LocalContract::Events::k0));
            if (step == 1) wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(LocalContract::Events::k2));
            wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(LocalContract::Events::k0));
            scan_slice_vf<false>(b_tile.data(), l_tile.data(), result.data(), base_token);
            PtoSetWaitFlag<PIPE_V, PIPE_S>();
            local_token = result.GetValue(0);
            local_score = result.GetValue(1);
            float best_val = __builtin_bit_cast(float, local_score);

            // Fold workers 1..15 from private 128B-aligned epoch-tagged slots.
            const uint32_t tag = markov_worker_tag(epoch, step);
            for (int w = 1; w < kMarkovWorkers; ++w) {
                __gm__ uint64_t* wslot = slots_128b + w * 16;
                if (!wait_markov_winner(wslot + 1, fault, tag)) break;
                const uint64_t payload = __builtin_cce_ld_dev(wslot + 0, 0);
                const uint32_t wtok = static_cast<uint32_t>(payload >> 32);
                const uint32_t wsc = static_cast<uint32_t>(payload & 0xffffffffu);
                const float wval = __builtin_bit_cast(float, wsc);
                if (wval > best_val || (wval == best_val && wtok < local_token)) {
                    best_val = wval;
                    local_score = wsc;
                    local_token = wtok;
                }
            }
        }

        const int phase = mesh.phase + step;
        const uint32_t tag = markov_tag(epoch) << MarkovTokenBits;
        const uint64_t word = (uint64_t{tag | local_token} << 32) | local_score;
        auto* own = payload_slot<PairWords>(mesh, phase, mesh.rank);
        for (int peer = 0; peer < kTpWorldSize; ++peer) {
            if (peer != mesh.rank)
                __builtin_cce_st_dev(word, reinterpret_cast<__gm__ uint64_t*>(peer_address(own, mesh, peer)), 0);
        }
        dsb(DSB_DDR);
        if (step == 0 && inline_round0) {
            // Retire Draft LM Head GM logits AND preload worker 0's logits[1..6] (24 KiB)
            // into UB overlapped with Round-0 HCCS flight!
            wait_intra_block(PIPE_S, LocalContract::Intra::kMarkovLocal);
            dsb(DSB_DDR);
            preload_slice_logits(logits, 0, LogitsUb);
        }
        const VocabWinner local{__builtin_bit_cast(float, local_score), static_cast<int>(local_token)};
        const auto winner = receive_markov_word(mesh, local, phase);
        const uint32_t score = __builtin_bit_cast(uint32_t, winner.score);
        const bool valid = static_cast<uint32_t>(winner.token) < GlobalVocabulary &&
                           (score & 0x7f800000u) != 0x7f800000u &&
                           (local_score & 0x7f800000u) != 0x7f800000u;
        if (!valid) __builtin_cce_st_dev(0x200u, fault, 0);
        const uint32_t tok = valid ? static_cast<uint32_t>(winner.token) : 0u;
        token = clamp_markov_token(static_cast<int32_t>(tok));
        const uint64_t predecessor = (uint64_t{epoch} << 32) | tok;
        const auto& select = packet.select[step];
        __builtin_cce_st_dev(predecessor, pointer<uint64_t>(select.winner_ids), 0);
        __builtin_cce_st_dev(score, pointer<uint32_t>(select.winner_scores), 0);
        dsb(DSB_DDR);
        if (trace) trace->end(start, kStageMarkovTableRound, step);
    }
    dsb(DSB_DDR);
}

__aicore__ inline void prime(const __gm__ Packet&, __gm__ const float*, runtime::TargetTrace*) {}
#endif

__aicore__ inline void propose(const __gm__ Packet& packet, uint64_t table,
                              uint64_t cand_scores_addr, uint64_t cand_ids_addr,
                              int cluster, int role, runtime::TargetTrace* trace, bool inline_round0,
                              uint64_t promote_args = 0)
{
#ifdef __DAV_VEC__
    if (cluster == 0 && role == 2) {
        scan_chunked(packet, reinterpret_cast<__gm__ const float*>(table),
                     reinterpret_cast<__gm__ uint32_t*>(cand_scores_addr),
                     reinterpret_cast<__gm__ uint32_t*>(cand_ids_addr),
                     trace, inline_round0);
    } else {
        if (inline_round0) {
            wait_intra_block(PIPE_S, LocalContract::Intra::kMarkovLocal);
            dsb(DSB_DDR);
        }
        if (role == 2 && cluster >= 8 && cluster < 8 + kSpecDraftTokens) {
            // Confidence (c8..14 role == 2):
            //   step 0 depends ONLY on args.anchor (runs immediately with 0 wait!)
            //   step 1..6 depend on select[step - 1].winner_ids (step 6 finishes BEFORE Round 6 ends!)
            const int step = cluster - 8;
            const uint32_t epoch = packet.mesh.epoch;
            auto* fault = pointer<uint32_t>(packet.mesh.fault);
            bool ready = true;
            if (step > 0) {
                auto* prev_word = pointer<uint64_t>(packet.select[step - 1].winner_ids);
                ready = wait_markov_winner(prev_word, fault, epoch) && !__builtin_cce_ld_dev(fault, 0);
            }
            if (ready) {
                confidence_from_predecessor(packet, step);
                pto::PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
                dsb(DSB_DDR);
            }
        } else if (role == 1 && promote_args) {
            // Deferred resident_promote overlapped on 32 idle AIV0s (c0..31 role == 1)!
            fast::promote_slice(pointer<const int64_t>(promote_args), cluster, kNumClusters);
            pto::PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
            dsb(DSB_DDR);
        }
    }
    pto::SYNCALL<pto::SyncCoreType::AIVOnly>();
#else
    (void)packet; (void)table; (void)cand_scores_addr; (void)cand_ids_addr;
    (void)cluster; (void)role; (void)trace; (void)inline_round0; (void)promote_args;
#endif
}
}  // namespace dsv41_k7::draft::markov_table
#endif
