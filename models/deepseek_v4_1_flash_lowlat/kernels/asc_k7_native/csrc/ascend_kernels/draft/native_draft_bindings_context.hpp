// Copyright (c) PyPTO Contributors.
// M5 split: Draft context gather, accept and prepare stages.
#pragma once
namespace {

#if defined(__DAV_VEC__)
constexpr int HistoryWindow = DraftContract::kHistoryWindow;
constexpr int KeyPositions = DraftContract::kKeyPositions;
using QueryPositionTile = pto::Tile<pto::TileType::Vec, int32_t, 1, kPaddedRows>;
using KeyPositionTile = pto::Tile<pto::TileType::Vec, int32_t, 1, KeyPositions>;

__tf__ __aicore__ inline void make_context_positions(QueryPositionTile::TileDType __out__ query,
    KeyPositionTile::TileDType __out__ keys, int next)
{
    auto* query_rows = reinterpret_cast<__ubuf__ int32_t*>(__cce_get_tile_ptr(query));
    auto* key_rows = reinterpret_cast<__ubuf__ int32_t*>(__cce_get_tile_ptr(keys));
    __VEC_SCOPE__ {
        uint32_t query_width = kPaddedRows, live_queries = kSpecDraftTokens;
        const auto store_query = plt_b32(query_width, POST_UPDATE);
        const auto active_query = plt_b32(live_queries, POST_UPDATE);
        const auto full = pset_b32(PAT_ALL);
        RegTensor<int32_t> invalid, lanes;
        vbr(invalid, -1);
        vci(lanes, next, INC_ORDER);
        vsel(lanes, lanes, invalid, active_query);
        vsts(lanes, query_rows, 0, NORM_B32, store_query);
        for (uint16_t col = 0; col < KeyPositions; col += 64) {
            uint32_t live_keys = col < HistoryWindow ? 64 : kSpecDraftTokens;
            const auto active_keys = plt_b32(live_keys, POST_UPDATE);
            vci(lanes, next - HistoryWindow + col, INC_ORDER);
            MaskReg nonnegative;
            vcmps_ge(nonnegative, lanes, 0, active_keys);
            vsel(lanes, lanes, invalid, nonnegative);
            vsts(lanes, key_rows, col, NORM_B32, full);
        }
    }
}

__aicore__ inline void publish_context_positions(const __gm__ DraftContextBinding& ctx)
{
    using namespace pto;
    using dsv41::aux::pointer;
    QueryPositionTile query;
    KeyPositionTile keys;
    TASSIGN(query, 0);
    TASSIGN(keys, kPaddedRows * sizeof(int32_t));
    const int next = __builtin_cce_ld_dev(pointer<uint32_t>(ctx.position_word), 0);
    make_context_positions(query.data(), keys.data(), next);
    PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
    dsv41::GM<int32_t, 1, kPaddedRows> q(pointer<int32_t>(ctx.query_positions));
    dsv41::GM<int32_t, 1, KeyPositions> k(pointer<int32_t>(ctx.key_positions));
    TSTORE(q, query);
    TSTORE(k, keys);
}

__aicore__ inline void gather_main_context(const __gm__ DraftContextBinding& ctx, uint64_t fault,
                                         int cluster, int role, int first_sender, int first_receiver) {
    using namespace dsv41::aux;
    constexpr int Shard = kShardedHcCols, Rows = kStepRows;
    constexpr int words = Rows * Shard * sizeof(bfloat16_t) / sizeof(int32_t);
    const auto& mesh = bind<Mesh>(ctx.main_mesh);
    if (role == 1 && cluster >= first_sender && cluster < first_sender + kTpWorldSize - 1)
        send_aux<words>(mesh, pointer<int32_t>(ctx.main_partial), mesh.phase, cluster - first_sender);
    if (role == 2 && cluster >= first_receiver && cluster < first_receiver + kTpWorldSize) {
        const int peer = cluster - first_receiver;
        if (peer == static_cast<int>(mesh.rank) || wait_aux_peer(mesh, mesh.phase, peer, peer)) {
            auto* source = peer == static_cast<int>(mesh.rank) ? pointer<bfloat16_t>(ctx.main_partial) :
                reinterpret_cast<__gm__ bfloat16_t*>(payload_slot<words>(mesh, mesh.phase, peer));
            pto::Tile<pto::TileType::Vec, bfloat16_t, Rows, Shard> tile;
            static_assert(Rows * Shard * sizeof(bfloat16_t) <= TargetLogitsBase);
            TASSIGN(tile, 0);
            dsv41::GM<bfloat16_t, Rows, Shard> src(source);
            dsv41::GM<bfloat16_t, Rows, Shard> dst(pointer<bfloat16_t>(ctx.main_full) + peer * Shard,
                {Rows, Shard}, {Rows, kHiddenSize});
            TLOAD(tile, src);
            set_flag(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(DraftContract::Events::k0));
            wait_flag(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(DraftContract::Events::k0));
            TSTORE(dst, tile);
        } else {
            __builtin_cce_st_dev(0x20u, pointer<uint32_t>(fault), 0);
        }
    }
}

#endif

}  // namespace

__aicore__ inline void EngineStages::accept(uint64_t packet, uint64_t context, int cluster, int role) const {
    const auto& args = bind<dsv41::aux::AcceptArgs>(packet);
    (void)context;
    // The C0 V0 snapshot expires here. ContextProjLocal belongs to the
    // KV readers. V1 can start positions and publish the accepted inputs
    // as soon as it sees the scalar decision.
#ifdef __DAV_VEC__
    if (cluster == 0 && role == 1)
        fast::accept_scalars_fast(dsv41::aux::pointer<const int64_t>(args.accept));
    pto::SYNCALL<pto::SyncCoreType::AIVOnly>();
    if (role == 1) set_intra_block(PIPE_S, AcceptScalarsLocal);
#elif defined(__DAV_CUBE__)
    wait_intra_block(PIPE_S, AcceptScalarsLocal);
    dsb(DSB_DDR);
#endif
}

__aicore__ inline void EngineStages::prepare_context(uint64_t packet, uint64_t first_attention,
                                             uint64_t accept_packet, int mode, int cluster, int role) const {
    const auto& ctx = bind<DraftContextBinding>(packet);
    using namespace dsv41::aux;
    const bool mla_v9_l0 = first_attention != 0 && bind<DraftAttentionBinding>(first_attention).mla_v9 != 0;
#ifdef __DAV_VEC__
    const auto* accept_args = pointer<const int64_t>(bind<AcceptArgs>(accept_packet).accept);
    // Wave 2D overlapped prepare_context:
    //   role == 2 (starts IMMEDIATELY after accept_scalars, overlapped with AIC draft_context_kv!):
    //     c0..6:  fused_draft_embed_and_l0_norm (emits residual + L0 payload + L0 hc_scale directly!)
    //     c7:     positions + draft_identity
    //     c8..10: accept_rotary_fast(false/true) + accept_slots_and_window_fast
    //   role == 1 (waits ContextProjLocal directly, ZERO extra barrier before publish!):
    //     c0..23: draft_context_publish_row_direct (overlapped with AIC reuse_mla::prime(L0)!)
    if (role == 1) {
        wait_intra_block(PIPE_S, ContextProjLocal);
        dsb(DSB_DDR);
        if (cluster < kDraftLayers * kStepRows) {
            fast::draft_context_publish_row_direct(
                pointer<const int64_t>(ctx.context_publish[cluster / kStepRows]),
                accept_args, cluster % kStepRows);
        }
    } else {
        if (mode == kDraftPropose && cluster < kSpecDraftTokens) {
            if (mla_v9_l0) {
                fast::fused_draft_embed_and_l0_norm(
                    pointer<int64_t>(ctx.query_embed),
                    pointer<const uint64_t>(ctx.first_prepare),
                    pointer<const int64_t>(bind<DraftAttentionBinding>(first_attention).mk1),
                    cluster);
            } else {
                resident::prepare_draft_embedding(pointer<int64_t>(ctx.query_embed),
                    pointer<const uint64_t>(ctx.first_prepare), cluster);
            }
        } else if (cluster == 7) {
            if (ctx.position_word && ctx.query_positions && ctx.key_positions)
                publish_context_positions(ctx);
            if (mode == kDraftPropose)
                resident::draft_identity::resident_draft_identity(pointer<int64_t>(ctx.query_identity));
        } else if (cluster == 8) {
            fast::accept_rotary_fast(accept_args, false);
        } else if (cluster == 9) {
            fast::accept_rotary_fast(accept_args, true);
        } else if (cluster == 10) {
            fast::accept_slots_and_window_fast(accept_args);
        }
    }
    if (first_attention && !mla_v9_l0) {
        pto::PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
        dsb(DSB_DDR);
        pto::SYNCALL<pto::SyncCoreType::AIVOnly>();
        const auto* descriptors = pointer<const int64_t>(bind<DraftAttentionBinding>(first_attention).mk1);
        const int64_t input[] = {descriptors[0], descriptors[1], descriptors[2], descriptors[3],
                                 descriptors[4], descriptors[5], descriptors[6]};
        mk1::prepare_front_input(input, cluster);
    }
#elif defined(__DAV_CUBE__)
    (void)accept_packet; (void)mode; (void)mla_v9_l0;
    // Overlap L0 attention weight priming 100% with the single AIV phase!
    if (first_attention) {
        const auto& first = bind<DraftAttentionBinding>(first_attention);
        if (first.mla_v9) reuse_mla::prime(first.mk1, cluster);
        else resident::prime_attention(first.mk1, cluster);
    }
#endif
    // Lightweight AIV->AIC handoff retires KV publish + embed + L0 norm + rotary/window!
#ifdef __DAV_VEC__
    pto::PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
    dsb(DSB_DDR);
    pto::SYNCALL<pto::SyncCoreType::AIVOnly>();
    if (role == 1) set_intra_block(PIPE_S, DraftContract::Intra::kConsumerReady);
#else
    wait_intra_block(PIPE_S, DraftContract::Intra::kConsumerReady);
    dsb(DSB_DDR);
#endif
}
