// Copyright (c) PyPTO Contributors.
// M5 split: Draft binding prologue, head epilogues and target projection.
#pragma once
// Copyright (c) PyPTO Contributors.
#pragma once

#include "resident_native_target.hpp"
#include "target_stage_bindings.hpp"
#include "target_dispatch.hpp"
#include <dsv41_k7/moe_if.hpp>
#include <dsv41_k7/moe_draft_local_contract.hpp>
#include "draft_lm_k7.hpp"
#include "hc640_k7.hpp"
#include "draft_fast_kernels.hpp"
#include "draft_reuse_mla.hpp"

#ifdef __DAV_VEC__
namespace dsv41_k7::draft::k7_publish {
#define get_block_idx(args) (get_block_idx() % dsv41_k7::kStepRows)
#define get_block_num(args) dsv41_k7::kStepRows
#define kernel_entry publish_window
#include "kernels/window_publish.cpp"
#undef kernel_entry
#undef get_block_num
#undef get_block_idx
}
#endif

namespace dsv41_k7::draft {

// Shared by the L39 H1 lookahead, the regular tail and the draft norm.
// Inlining this reduction adds ~4 KiB to the 80-hop AIV dispatcher.
__aicore__ __attribute__((noinline)) void EngineStages::target_norm(uint64_t packet, int cluster, int role) const {
#if defined(__DAV_VEC__)
    if (role == 1 && cluster < dsv41::M)
        dsv41::aux::lm_rms::mk_aux_lm_rms(dsv41::aux::pointer<int64_t>(bind<HeadPacket>(packet).norm));
#endif
}

__aicore__ inline void EngineStages::draft_norm(uint64_t packet, uint64_t markov, int cluster, int role) const {
    target_norm(packet, cluster, role);
#if defined(__DAV_VEC__)
    if (role == 2 && cluster == 0)
        dsv41::aux::markov_embed(bind<dsv41::aux::MarkovPacket<kSpecDraftTokens>>(markov), 0);
#endif
}

namespace {

using DraftContract = dsv41_k7::DraftTailContract;
using MoeContract = dsv41_k7::TargetMoeContract;

inline constexpr int TargetLogitsBase = DraftContract::Ub::kTargetLogitsBase;
inline constexpr int QuantizedTapsReady = DraftContract::Intra::kQuantizedTapsReady;
inline constexpr int TapProjReady = DraftContract::Intra::kTapProjReady;
inline constexpr int CtxQuantReady = DraftContract::Intra::kCtxQuantReady;
inline constexpr int ContextProjLocal = DraftContract::Intra::kContextProjection;
inline constexpr int AcceptScalarsLocal = DraftContract::Intra::kAcceptScalars;
inline constexpr int TapDoneFfts = DraftContract::Ffts::kTapDone;
inline constexpr int GatherDoneAivFfts = DraftContract::Ffts::kGatherDone;
inline constexpr int CtxQuantDoneAivFfts = DraftContract::Ffts::kCtxQuantDone;
inline constexpr int VocabDoneAivFfts = DraftContract::Ffts::kVocabDone;

// The first ten idle head workers own all of L0 and the front of L1.
// The two late five-tile workers take the tail of L2.
__aicore__ inline int context_kv_panel(int cluster)
{
    if (cluster >= 22) return cluster - 22;
    if (cluster >= 10) return cluster;
    return cluster < 2 ? cluster + 22 : -1;
}

// Tap gather and the row quantizer remain below 48 KiB. Target
// FIX can write both logit slots before V0 and V1 reach their waits.
constexpr int VerificationUb = DraftContract::Ub::kVerification;
static_assert(VerificationUb + 2 * dsv41::aux::lm_projection::LogitsSlotBytes <= 64 * 1024);

struct TargetHeadEpilogue {
    static constexpr bool inline_select = true;
    static constexpr bool stage_bias = false;
    static constexpr bool store_gm = false;
    static constexpr head::Schedule schedule = head::Schedule::TargetWithTap;
    const __gm__ DraftSelectBinding& select;

#ifdef __DAV_CUBE__
    template <int Columns>
    __aicore__ inline void publish(pto::TileAcc<float, head::M, Columns>& logits, int tile) const
    {
        using namespace dsv41::aux::lm_projection;
        using Lane = pto::Tile<pto::TileType::Vec, float, head::M, Columns / 2>;
        Lane local;
        const int slot = tile % 2;
        const int ready = LogitsReady + 2 * slot;
        if (tile >= 2) release_slot(slot);
        TASSIGN(local, VerificationUb + slot * LogitsSlotBytes);
        pto::TINSERT<Lane, pto::TileAcc<float, head::M, Columns>, pto::AccToVecMode::DualModeSplitN>(
            local, logits, 0, 0);
        set_intra_block(PIPE_FIX, ready);
        set_intra_block(PIPE_FIX, ready + LaneEventOffset);
    }

    __aicore__ inline void release_slot(int slot) const
    {
        const int free = dsv41::aux::lm_projection::LogitsFree + 2 * slot;
        wait_intra_block(PIPE_FIX, free);
        wait_intra_block(PIPE_FIX, free + LaneEventOffset);
    }

    __aicore__ inline void retire(int tiles) const
    {
        for (int slot = 0; slot < 2 && slot < tiles; ++slot) release_slot(slot);
    }
#elif defined(__DAV_VEC__)
    template <int Columns>
    __aicore__ inline void update(const __gm__ HeadPacket& packet, int col, int tile,
                                  dsv41::WorkerWinners<kStepRows>& winners) const
    {
        using namespace dsv41::aux::lm_projection;
        constexpr int Half = Columns / 2;
        pto::Tile<pto::TileType::Vec, float, head::M, Half> logits;
        const int slot = tile % 2;
        TASSIGN(logits, VerificationUb + slot * LogitsSlotBytes);
        wait_intra_block(PIPE_S, LogitsReady + 2 * slot);
        pto::PtoSetWaitFlag<PIPE_S, PIPE_V>();
        const int base = packet.rank * kVocabPerRank + col + get_subblockid() * Half;
        merge_tile_winners<Half>(reinterpret_cast<__ubuf__ float*>(logits.data()),
            reinterpret_cast<__ubuf__ float*>(winners.scores.data()),
            reinterpret_cast<__ubuf__ int32_t*>(winners.tokens.data()), base, packet.rows, tile == 0);
        pto::PtoSetWaitFlag<PIPE_V, PIPE_S>();
        set_intra_block(PIPE_S, LogitsFree + 2 * slot);
    }

    __aicore__ inline void consume(const __gm__ HeadPacket& packet, int cluster, int role) const
    {
        dsv41::WorkerWinners<kStepRows> winners;
        const int tiles = head::schedule_tile_count(schedule, cluster);
        for (int tile = 0; tile < tiles; ++tile) {
            int col = 0, width = 128;
            head::schedule_tile_at(schedule, cluster, tile, col, width);
            if (width == 128) update<128>(packet, col, tile, winners);
            else if (width == 64) update<64>(packet, col, tile, winners);
            else update<32>(packet, col, tile, winners);
        }
        winners.publish(dsv41::aux::pointer<float>(select.candidate_scores),
                        dsv41::aux::pointer<int32_t>(select.candidate_ids),
                        2 * cluster + role - 1, 2 * kNumClusters, packet.rows);
    }
#endif
};

struct FirstMarkovEpilogue : dsv41::aux::DraftFirstMarkov {
    static constexpr bool retain_logits = true;
    static constexpr bool inline_select = true;
    static constexpr bool stage_bias = true;
    static constexpr bool store_gm = true;
    static constexpr head::Schedule schedule = head::Schedule::Balanced;

#ifdef __DAV_CUBE__
    static_assert(MarkovL1 >= head::ActBytes + kL1HeadSlots * head::K * head::N * sizeof(bfloat16_t));
    static_assert(dsv41::aux::markov_projection::VocabTile == head::N);

    template <int Columns>
    __aicore__ inline void publish(pto::TileAcc<float, head::M, Columns>& logits, int tile) const {
        consume_cube<Columns, retain_logits>(logits, tile);
    }
#elif defined(__DAV_VEC__)
    __aicore__ inline void consume(const __gm__ HeadPacket&, int cluster, int) const {
        dsv41::WorkerWinners<1> winners;
        int tile = 0;
        for (int col = cluster * head::N; col < kVocabPerRank; col += kNumClusters * head::N, ++tile) {
            if (col + head::N <= kVocabPerRank) consume_vector<head::N, retain_logits>(col, tile, winners);
            else consume_vector<kVocabPerRank % head::N, retain_logits>(col, tile, winners);
        }
        publish(winners);
    }
#endif
};

// Inline Round-0 Markov table argmax overlapped with Draft LM Head projection!
// Reuses DraftSelectBinding::candidate_scores/candidate_ids (dead after Target LM Head).
struct InlineMarkovTable0Epilogue {
    static constexpr bool inline_select = true;
    static constexpr bool stage_bias = false;
    static constexpr bool store_gm = true;
    static constexpr head::Schedule schedule = head::Schedule::Balanced;
    const __gm__ float* table_row;
    __gm__ uint32_t* cand_scores;
    __gm__ uint32_t* cand_ids;

#ifdef __DAV_CUBE__
    template <int Columns>
    __aicore__ inline void publish(pto::TileAcc<float, head::M, Columns>& logits, int tile) const
    {
        using namespace dsv41::aux::lm_projection;
        using Lane = pto::Tile<pto::TileType::Vec, float, head::M, Columns / 2>;
        Lane local;
        const int slot = tile % 2;
        const int ready = LogitsReady + 2 * slot;
        if (tile >= 2) release_slot(slot);
        TASSIGN(local, TargetLogitsBase + slot * LogitsSlotBytes);
        pto::TINSERT<Lane, pto::TileAcc<float, head::M, Columns>, pto::AccToVecMode::DualModeSplitN>(
            local, logits, 0, 0);
        set_intra_block(PIPE_FIX, ready);
        set_intra_block(PIPE_FIX, ready + LaneEventOffset);
    }

    __aicore__ inline void release_slot(int slot) const
    {
        const int free = dsv41::aux::lm_projection::LogitsFree + 2 * slot;
        wait_intra_block(PIPE_FIX, free);
        wait_intra_block(PIPE_FIX, free + LaneEventOffset);
    }

    __aicore__ inline void retire(int tiles) const
    {
        for (int slot = 0; slot < 2 && slot < tiles; ++slot) release_slot(slot);
    }
#elif defined(__DAV_VEC__)
    static constexpr int BiasUb = DraftContract::Ub::kSelectBias;       // 64 * 4 = 256 B
    static constexpr int BestScoreUb = DraftContract::Ub::kSelectBestScore;  // 64 B
    static constexpr int BestIdUb = DraftContract::Ub::kSelectBestId;

    template <int Columns>
    __aicore__ inline void update(const __gm__ HeadPacket& packet, int col, int tile) const
    {
        using namespace dsv41::aux::lm_projection;
        constexpr int Half = Columns / 2;
        const int slot = tile % 2;
        const int sub_col = col + get_subblockid() * Half;
        pto_copy_gm_to_ubuf_align_v2(
            reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(BiasUb)),
            reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ float*>(table_row + sub_col)),
            0, 1, Half * sizeof(float), 0, 0, false,
            static_cast<uint8_t>(pto::TLoadL2Hint::NotAllocKeep), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(DraftContract::Events::k0));
        wait_intra_block(PIPE_S, LogitsReady + 2 * slot);
        pto::PtoSetWaitFlag<PIPE_S, PIPE_V>();
        wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(DraftContract::Events::k0));
        const int32_t base = static_cast<int32_t>(packet.rank * kVocabPerRank + sub_col);
        markov_table::merge_markov_tile_vf<Half>(
            reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(TargetLogitsBase + slot * LogitsSlotBytes)),
            reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(BiasUb)),
            reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(BestScoreUb)),
            reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(BestIdUb)),
            base, tile == 0);
        pto::PtoSetWaitFlag<PIPE_V, PIPE_S>();
        set_intra_block(PIPE_S, LogitsFree + 2 * slot);
    }

    __aicore__ inline void consume(const __gm__ HeadPacket& packet, int cluster, int role) const
    {
        const int tiles = head::schedule_tile_count(schedule, cluster);
        for (int tile = 0; tile < tiles; ++tile) {
            int col = 0, width = 128;
            head::schedule_tile_at(schedule, cluster, tile, col, width);
            if (width == 128) update<128>(packet, col, tile);
            else if (width == 64) update<64>(packet, col, tile);
            else update<32>(packet, col, tile);
        }
        const int worker = 2 * cluster + role - 1;
        const uint32_t best_s = *reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(BestScoreUb));
        const uint32_t best_id = *reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(BestIdUb));
        __builtin_cce_st_dev(best_s, cand_scores + worker, 0);
        __builtin_cce_st_dev(best_id, cand_ids + worker, 0);
        dsb(DSB_DDR);
        pto::SYNCALL<pto::SyncCoreType::AIVOnly>();
    }
#endif
};

}  // namespace

namespace {
#if defined(__DAV_VEC__)
__aicore__ inline void gather_main_context(const __gm__ DraftContextBinding& ctx, uint64_t fault,
                                         int cluster, int role, int first_sender, int first_receiver);
#endif
}  // namespace

__aicore__ void EngineStages::target_project(uint64_t packet, uint64_t head_packet, uint64_t context,
                                            int cluster, int role, runtime::TargetTrace* trace,
                                            uint64_t accept_packet, uint64_t layers) const {
    const auto& ctx = bind<DraftContextBinding>(context);
#if defined(__DAV_VEC__)
    const auto prepare = trace ? trace->begin() : 0;
    fast::prepare_tap(dsv41::aux::pointer<int64_t>(ctx.main_quant),2 * cluster + role - 1);
    pto::PtoSetWaitFlag<PIPE_MTE3,PIPE_S>();
    dsb(DSB_DDR);
    if (trace) trace->end(prepare,kStageDraftTapInput,kTraceNoLayer,2 * cluster + role - 1);
    pto::SYNCALL<pto::SyncCoreType::AIVOnly>();
    if (role == 1 && cluster >= 22) set_intra_block(PIPE_S, QuantizedTapsReady);

    // Pre-arrive c0..21 on {8, 10} BEFORE run_head_k7 (which uses zero AIV FFTS!)
    // so c22..31 finish gather + fused 1-row-per-AIV context_rms_quant_row_hc_scale
    // (~5 us total!) completely overlapped with c0..21's final LM Head tile!
    if (cluster < 22) {
        ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, GatherDoneAivFfts));
        ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, CtxQuantDoneAivFfts));
    }

    // All Tap quantizers have retired. The first LM tile can run
    // concurrently with these private preparations. No data is shared
    // with the Target winners or the two local FIX banks.
    if (cluster == 0 && role == 1) {
        const auto& control = bind<dsv41::aux::AcceptArgs>(accept_packet);
        fast::snapshot_request(dsv41::aux::pointer<const int64_t>(control.accept));
    } else if (role == 2 && cluster < kSpecDraftTokens) {
        const auto& first = bind<DraftLayerPacket>(layers);
        if (first.attention) {
            const auto& attention = bind<DraftAttentionBinding>(first.attention);
            if (attention.mla_v9)
                fast::prime_embedding(dsv41::aux::pointer<int64_t>(ctx.query_embed),
                    dsv41::aux::pointer<const int64_t>(attention.mk1),cluster);
        }
    }

    // Early Tap owners gather and normalize while their first
    // vocabulary panels are in flight. Others pre-voted above.
    if (cluster >= 22) {
        wait_intra_block(PIPE_S, TapProjReady);
        dsb(DSB_DDR);
        if (cluster < 30) {
            gather_main_context(ctx, fault, cluster, role, 22, 22);
            if (role == 2) {
                pto::PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
                dsb(DSB_DDR);
            }
        }
        ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, GatherDoneAivFfts));
        wait_flag_dev(PIPE_S, GatherDoneAivFfts);
        dsb(DSB_DDR);

        const bool healthy = __builtin_cce_ld_dev(dsv41::aux::pointer<uint32_t>(fault), 0) == 0;
        if (healthy && role == 1 && cluster < 30) {
            fast::context_rms_quant_row_hc_scale(
                dsv41::aux::pointer<const int64_t>(ctx.main_rms),
                dsv41::aux::pointer<const int64_t>(ctx.context_quant),
                cluster - 22);
            pto::PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
            dsb(DSB_DDR);
        }
        ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, CtxQuantDoneAivFfts));
        wait_flag_dev(PIPE_S, CtxQuantDoneAivFfts);
        dsb(DSB_DDR);
        // Immediately wake c22..31 AICs to run 10 draft_context_kv panels overlapped with c0..21 LM Head!
        if (role == 2) set_intra_block(PIPE_S, CtxQuantReady);
    }
    // Every owner publishes its own vocabulary partial after the last local tile.
    run_head_k7(bind<HeadPacket>(head_packet), cluster, role, TargetHeadEpilogue{bind<DraftSelectBinding>(packet)});
    pipe_barrier(PIPE_MTE3);
    dsb(DSB_DDR);
    ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, VocabDoneAivFfts));

#elif defined(__DAV_CUBE__)
    // Pre-vote before the long branches diverge. The short owners
    // complete Tap, release the gather and then run two full tiles and one N64.
    if (cluster < 22) {
        ffts_cross_core_sync(PIPE_FIX,pto::getFFTSMsg(0x0,TapDoneFfts));
    } else {
        fast::tap::preload(dsv41::aux::pointer<int64_t>(ctx.main_project),cluster-22);
        const auto before_input = trace ? trace->begin() : 0;
        wait_intra_block(PIPE_S, QuantizedTapsReady);
        if (trace) trace->end(before_input,kStageDraftTapAcquire,kTraceNoLayer);
        dsb(DSB_DDR);
        const auto start = trace ? trace->begin() : 0;
        fast::draft_tap_project_fast(dsv41::aux::pointer<const int64_t>(ctx.main_project), cluster - 22);
        if (trace) trace->end(start, kStageDraftTapProjectWithVocab, kTraceNoLayer);
        dsb(DSB_DDR);
        ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0x0, TapDoneFfts));
        wait_flag_dev(PIPE_S, TapDoneFfts);
        dsb(DSB_DDR);
        set_intra_block(PIPE_S, TapProjReady);
        set_intra_block(PIPE_S, TapProjReady + 16);
    }
#if DSV41_PROFILE_MODE == 1
    const auto head_begin = trace ? trace->begin() : 0;
#endif
    const TargetHeadEpilogue handler{bind<DraftSelectBinding>(packet)};
    if (target_norm_ready)
        run_head_k7<TargetHeadEpilogue, true>(bind<HeadPacket>(head_packet), cluster, role, handler);
    else
        run_head_k7<TargetHeadEpilogue, false>(bind<HeadPacket>(head_packet), cluster, role, handler);

#if DSV41_PROFILE_MODE == 1
    if (trace) trace->end(head_begin,kStageTargetProjectionRetired,kTraceNoLayer);
#endif
    if (cluster < 22) wait_flag_dev(PIPE_S,TapDoneFfts);
#endif
}

__aicore__ void EngineStages::draft_project(uint64_t packet, uint64_t markov, int cluster, int role,
                                           uint64_t table, uint64_t select_scratch, bool weights_primed
#if DSV41_PROFILE_MODE == 1
                                           , runtime::TargetTrace* trace
#endif
                                           ) const {
    if (table && markov && select_scratch) {
#ifdef __DAV_VEC__
        const auto& m = bind<dsv41::aux::MarkovPacket<kSpecDraftTokens>>(markov);
        const auto& sel = bind<DraftSelectBinding>(select_scratch);
        const int anchor = dsv41::aux::clamp_markov_token(static_cast<int32_t>(
            __builtin_cce_ld_dev(dsv41::aux::pointer<uint32_t>(m.anchor), 0)));
        const auto* row = reinterpret_cast<const __gm__ float*>(table) + int64_t{anchor} * kVocabPerRank;
        InlineMarkovTable0Epilogue epilogue{
            row,
            reinterpret_cast<__gm__ uint32_t*>(sel.candidate_scores),
            reinterpret_cast<__gm__ uint32_t*>(sel.candidate_ids),
        };
#else
        InlineMarkovTable0Epilogue epilogue{nullptr, nullptr, nullptr};
#if DSV41_PROFILE_MODE == 1
        const auto head_begin = trace ? trace->begin() : 0;
#endif
#endif
        if (weights_primed) {
            run_head_k7<InlineMarkovTable0Epilogue, true>(bind<HeadPacket>(packet), cluster, role, epilogue);
        } else {
            run_head_k7<InlineMarkovTable0Epilogue, false>(bind<HeadPacket>(packet), cluster, role, epilogue);
        }
#ifdef __DAV_CUBE__
#if DSV41_PROFILE_MODE == 1
        if (trace) trace->end(head_begin,kStageDraftProjectionRetired,kTraceNoLayer);
#endif
        // Retire all 32 AICs' GM Draft LM Head logits for Markov Rounds 1..6
        // without blocking Round 0 (which already finished inline in UB!).
        ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0x0, pto::SYNC_AIC_FLAG));
        wait_flag_dev(PIPE_S, pto::SYNC_AIC_FLAG);
        dsb(DSB_DDR);
        set_intra_block(PIPE_S, DraftContract::Intra::kContextProjection);
        set_intra_block(PIPE_S, DraftContract::Intra::kContextProjection + 16);
#endif
        return;
    }
    if (markov == 0) {
        run_head_k7(bind<HeadPacket>(packet), cluster, role);
        return;
    }
    const auto& args = bind<dsv41::aux::MarkovPacket<kSpecDraftTokens>>(markov);
    const FirstMarkovEpilogue epilogue{{dsv41::aux::pointer<int64_t>(args.score[0])}};
    run_head_k7(bind<HeadPacket>(packet), cluster, role, epilogue);
}

__aicore__ void EngineStages::prime_markov(uint64_t markov, uint64_t table, int cluster, int role,
                                           runtime::TargetTrace* trace) const
{
    (void)markov; (void)table; (void)cluster; (void)role; (void)trace;
}

__aicore__ inline bool EngineStages::propose(uint64_t markov, int cluster, int role, uint64_t table,
                                      runtime::TargetTrace* trace, uint64_t select_scratch,
                                      uint64_t accept_packet) const {
    const auto& args = bind<dsv41::aux::MarkovPacket<kSpecDraftTokens>>(markov);
    const uint64_t promote_args = accept_packet ? bind<dsv41::aux::AcceptArgs>(accept_packet).promote : 0;
    if (table) {
        const auto& sel = bind<DraftSelectBinding>(select_scratch);
        markov_table::propose(args, table, sel.candidate_scores, sel.candidate_ids,
                              cluster, role, trace, true, promote_args);
    } else {
    // The Cube epilogue has retired both UB credits. Publish the rank-local
    // scores before any of the seven links folds the already computed row.
    dsv41::aux::wait_vocab_workers();
    resident::run_markov_k7(args, true);
#ifdef __DAV_VEC__
    if (promote_args) {
        ::resident_state::promote_impl::resident_promote(dsv41::aux::pointer<int64_t>(promote_args));
        pto::PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
        dsb(DSB_DDR);
        pto::SYNCALL<pto::SyncCoreType::AIVOnly>();
    }
#endif
    }
    const bool failed = args.mesh.fault == 0 ||
        __builtin_cce_ld_dev(dsv41::aux::pointer<uint32_t>(args.mesh.fault), 0) != 0;
    if (failed && cluster == 0 && role == 1)
        __builtin_cce_st_dev(0x100u, dsv41::aux::pointer<uint32_t>(fault), 0);
    return !failed;
}

__aicore__ inline void EngineStages::promote_fallback(uint64_t accept_packet, int cluster, int role) const {
#ifdef __DAV_VEC__
    const auto& args = bind<dsv41::aux::AcceptArgs>(accept_packet);
    if (role == 1) {
        auto* accept_args = const_cast<__gm__ int64_t*>(dsv41::aux::pointer<const int64_t>(args.accept));
        const int mode = static_cast<int>(__builtin_cce_ld_dev(
            reinterpret_cast<__gm__ uint32_t*>(dsv41::data<int32_t>(accept_args, 9)), 0));
        if (mode == kDraftDisabled) {
            wait_intra_block(PIPE_S, ContextProjLocal);
            dsb(DSB_DDR);
        }
        fast::promote_slice(dsv41::aux::pointer<const int64_t>(args.promote), cluster, kNumClusters);
    } else if (cluster == 0) {
        fast::accept_slots_and_window_fast(dsv41::aux::pointer<const int64_t>(args.accept));
    } else if (cluster == 1) {
        fast::accept_rotary_fast(dsv41::aux::pointer<const int64_t>(args.accept), false);
    } else if (cluster == 2) {
        fast::accept_rotary_fast(dsv41::aux::pointer<const int64_t>(args.accept), true);
    }
    pto::PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
    dsb(DSB_DDR);
    pto::SYNCALL<pto::SyncCoreType::AIVOnly>();
#else
    (void)accept_packet; (void)cluster; (void)role;
#endif
}

__aicore__ inline void EngineStages::target_select(uint64_t packet, uint64_t head_packet, uint64_t context,
                                            int cluster, int role) const {
    using namespace dsv41::aux;
    const auto& ctx = bind<DraftContextBinding>(context);
#if defined(__DAV_VEC__)
    const auto& plan = bind<DraftSelectBinding>(packet);
    const auto& head = bind<HeadPacket>(head_packet);
    const auto& lm = bind<LmHeadArgs>(plan.native_head);
    const auto& mesh = lm.mesh;
    const auto& sel = lm.select;
    // 1. c0..21 V1 immediately forward CtxQuantReady (already done on c22..31!) to c0..21 AICs
    //    WITHOUT waiting for VocabDoneAivFfts or target_vocab HCCS!
    if (cluster < 22 && role == 2) {
        wait_flag_dev(PIPE_S, GatherDoneAivFfts);
        wait_flag_dev(PIPE_S, CtxQuantDoneAivFfts);
        dsb(DSB_DDR);
        set_intra_block(PIPE_S, CtxQuantReady);
    }
    // 2. Pure 64-bit tagged-word TP8 vocab select on c0..7 role 1!
    wait_flag_dev(PIPE_S, VocabDoneAivFfts);
    dsb(DSB_DDR);
    if (role == 1 && cluster < static_cast<int>(head.rows)) {
        const int row = cluster;
        const auto local = fold_vocab_row(pointer<int64_t>(sel.fold), row);
        __builtin_cce_st_dev(__builtin_bit_cast(uint32_t, local.score), pointer<uint32_t>(sel.scores) + row * PairWords, 0);
        __builtin_cce_st_dev(static_cast<uint32_t>(local.token), pointer<uint32_t>(sel.ids) + row * PairWords, 0);
        __builtin_cce_st_dev(winner_bits(local), pointer<uint64_t>(sel.local) + row, 0);
        if (mesh.ranks != kTpWorldSize || mesh.rank >= kTpWorldSize) {
            __builtin_cce_st_dev(0x10u,pointer<uint32_t>(fault),0);
        } else {
            markov_table::send_all(mesh,local,mesh.phase + row);
            const auto winner = markov_table::receive_all(mesh,local,mesh.phase + row);
            __builtin_cce_st_dev(__builtin_bit_cast(uint32_t, winner.score),
                                 pointer<uint32_t>(sel.winner_scores) + row * PairWords, 0);
            __builtin_cce_st_dev(static_cast<uint32_t>(winner.token),
                                 pointer<uint32_t>(sel.winner_ids) + row * PairWords, 0);
            if (mesh.fault && __builtin_cce_ld_dev(pointer<uint32_t>(mesh.fault), 0))
                __builtin_cce_st_dev(0x10u, pointer<uint32_t>(fault), 0);
        }
    }
    if (cluster < 22 && role == 1) {
        wait_flag_dev(PIPE_S, GatherDoneAivFfts);
        wait_flag_dev(PIPE_S, CtxQuantDoneAivFfts);
    }
    dsb(DSB_DDR);
    pto::SYNCALL<pto::SyncCoreType::AIVOnly>();
#elif defined(__DAV_CUBE__)
    (void)packet; (void)head_packet; (void)role;
    // C2, C3 and C4 each cover one layer's eight context slabs.
    // Pre-arrive on the other cohorts before starting any local work.
    const int panel_id = context_kv_panel(cluster);
    const int producer = panel_id < 0 ? -1 : panel_id / 8;
#pragma unroll
    for (int g = 0; g < kDraftLayers; ++g)
        if (producer != g) ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0, 2 + g));
    const bool packed_ctx = panel_id >= 0 &&
        pointer<const int64_t>(ctx.context_project[panel_id / 8])[13] != 0;
    if (packed_ctx) {
        auto* cp = pointer<int64_t>(ctx.context_project[panel_id / 8]);
        const int p = panel_id % 8;
        reuse_mla::preload_draft_shared(
            dsv41::data<reuse_mla::F8>(cp, 2) + p * 5120 * 64,
            dsv41::data<reuse_mla::E8>(cp, 3) + p * 160 * 64);
    }
    wait_intra_block(PIPE_S, CtxQuantReady + 16);
    dsb(DSB_DDR);
    if (panel_id >= 0) {
        if (packed_ctx) {
            auto* cp = pointer<int64_t>(ctx.context_project[panel_id / 8]);
            const int p = panel_id % 8;
            reuse_mla::run_draft_context_kv(
                dsv41::data<reuse_mla::F8>(cp, 0),
                dsv41::data<reuse_mla::E8>(cp, 1),
                dsv41::data<bfloat16_t>(cp, 4) + p * 64);
        } else {
            fast::draft_context_project_fast(
                pointer<const int64_t>(ctx.context_project[panel_id / 8]), panel_id % 8);
        }
    }
    if (producer >= 0)
        ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0, 2 + producer));
    // Release the actual consumer first. Drain the other two on FIX,
    // independently of S entering accept. Every V0 consumes L12 once,
    // including the disabled and seed-context modes.
    const int consumer = cluster < 24 ? cluster / 8 : 2;
    wait_flag_dev(PIPE_FIX, 2 + consumer);
    set_intra_block(PIPE_FIX, ContextProjLocal);
#pragma unroll
    for (int g = 0; g < kDraftLayers; ++g)
        if (consumer != g) wait_flag_dev(PIPE_FIX, 2 + g);
#endif
}
