// Copyright (c) PyPTO Contributors.
// M5 split: Draft MLA attention and MoE stage bridge.
#pragma once
namespace {
struct DraftMlaFront : mk1::NoFrontOverlap {
    __aicore__ void window_history() const {}
};

#if defined(__DAV_CUBE__)
__aicore__ __attribute__((noinline)) void stage_draft_o(const int64_t* back, int block)
{
    PtoSetWaitFlag<PIPE_MTE1, PIPE_MTE2>();
    mk1::prefetch_rebound_output(back, block);
    if (block < mk1::OaOwners) mk1::ob_weights<2, 4, true, true, true>(back, block, true);
}
#endif

__aicore__ __attribute__((noinline)) void draft_mla_v9(
    const __gm__ DraftAttentionBinding& slot, int layer, int block,
    const resident::HcMergeHook& hc, __gm__ bfloat16_t* wire, bool primed
#if DSV41_PROFILE_MODE == 1
    , uint64_t* frontiers
#endif
    )
{
    using namespace dsv41;
    static_assert(kDraftMlaDescriptors == mk1_abi::FullDescriptorCount);
    const auto& source = bind<DraftMlaPacket>(slot.mk1);
    int64_t in[mk1_abi::FullDescriptorCount];
    for (int i = 0; i < mk1_abi::FullDescriptorCount; ++i) in[i] = source.descriptors[i];
    const auto scale = source.merge_scale_rows;
    auto* inverse = reinterpret_cast<__gm__ float*>(source.query_inverse);
    // Layer 0 was normalized into payload + hc_scale during prepare_context (prenorm_ready=true).
    // Layers 1..2 receive direct in-UB InputRmsReady -> SYNC_AIC_FLAG from carried H1!
    // All 3 layers use 20-AIV SplitQNorm + LocalQa + 3-group QbInputGroup + hc_scale::range!
    const bool prenorm_ready = (layer == 0);
    const bool input_rms_ready = true;
    mk1::front<true, true, DraftMlaFront, mk1::NoFrontProbe, true, false, true, true, false>(
        in, block, false, prenorm_ready, primed, {}, true, {}, inverse, input_rms_ready);
#if DSV41_PROFILE_MODE == 1
    if (frontiers) frontiers[0] = get_sys_cnt();
#endif
    auto* window = reinterpret_cast<__gm__ Tensor*>(in[24]);
    const auto rows_dim = static_cast<int64_t>(__builtin_cce_ld_dev(
        reinterpret_cast<__gm__ uint32_t*>(&window->shapes[window->ndims - 2]), 0));
    const int64_t attention[] = {in[19], in[24], in[40], in[41], in[42], in[43], in[44],
        in[26], in[27], in[28], in[29], in[21], in[22], kStepRows, 8, 16,
        rows_dim, rows_dim};
    const int64_t back[] = {in[26], in[27], in[28], in[29], in[30], in[21], in[22], in[3],
        in[31], in[32], in[33], in[34], in[35], in[36], in[37], in[38], in[39]};
    mk1_stage_attend::pre_arrive_attend(block);
    mk1_stage_attend::window_k7({attention, block, mk1::Clusters}, block, true);
    // Producer-driven early dispatch: wake AIV Merge IMMEDIATELY after Window!
    // Overlap hc(block, 0) + stage_draft_o + stage_first_ob_right with AIV Merge (~6 us)!
    mk1_stage_attend::row_attend_ready(block);
#if defined(__DAV_CUBE__)
    PtoSetWaitFlag<PIPE_MTE1, PIPE_MTE2>();
    hc(block, 0);
    stage_draft_o(back, block);
    if (block >= mk1::OaOwners) mk1::stage_first_ob_right();
#endif
#if DSV41_PROFILE_MODE == 1
    if (frontiers) frontiers[1] = get_sys_cnt();
#endif
    const resident::ResidentMerge merge{hc, 0
#if defined(__DAV_VEC__)
        , scale, true
#endif
    };
    mk1::back<true, true, true, true, true, true>(back, block, mk1_stage_attend::PartialHeads,
        true, merge, kStepRows, wire, {}, 0, 0, scale);
    mk1_stage_attend::retire_attend(block);
}
}  // namespace

__aicore__ void EngineStages::attention(uint64_t packet, int layer, int cluster, int role
#if DSV41_PROFILE_MODE == 1
                                       , uint64_t* frontiers
#endif
                                       ) const {
    using namespace dsv41::aux;
    const auto& slot = bind<DraftAttentionBinding>(packet);
    const auto epoch = static_cast<uint32_t>(__builtin_cce_ld_dev(pointer<uint32_t>(slot.hc_epoch), 0)) + 2 * layer;
    __gm__ bfloat16_t* wire = nullptr;
#if defined(__DAV_CUBE__)
    wire = hc640::wire(slot.mesh_post, epoch);
#endif
    const bool primed = layer == 0 || slot.input_ready != 0;
    if (slot.mla_v9) {
        reuse_mla::run(slot, layer, cluster, role, epoch, wire, primed
#if DSV41_PROFILE_MODE == 1
            , frontiers
#endif
        );
        if (pointer<int64_t>(slot.mesh_post)[16] == 1) {
            hc640::publish_attn_wire(cluster);
            return;
        }
    } else {
        if (layer == 0) resident::hc_fresh_squares(slot.hc, cluster, role);
        const resident::HcMergeHook hc{slot.hc, slot.hc_notice, epoch, layer != 0};
        resident::resident_attention(slot.mk1, cluster, kStepRows, false, 0,
            hc, resident::NoSourceBridge{}, false, wire, primed
#if DSV41_PROFILE_MODE == 1
            , frontiers
#endif
            );
    }
    resident::release_wire();
}

__aicore__ __attribute__((noinline)) void EngineStages::collective(
    uint64_t packet, int phase, int cluster, int role, runtime::TargetTrace* trace,
    uint64_t next_head) const {
    const auto& binding = bind<runtime::DraftCollectiveBinding>(packet);
    const auto& slot = binding.layout;
    using namespace dsv41::aux;
    const uint32_t epoch = static_cast<uint32_t>(__builtin_cce_ld_dev(pointer<uint32_t>(slot.hc_epoch), 0));
#if defined(__DAV_CUBE__)
    // The preceding W2 has retired, so the next attention (or Draft LM Head on L2 H1)
    // owns these L1 slots. Its activation is acquired separately after the AIV writers finish.
    // Wave 4 Phase-0 Preload during H0:
    //   c0..3, c14..25: 16-Cube 4-K-split BF16 DraftGate (80 KiB/Cube, 0-ULP exact!)
    //   c4..8:          DraftShared W1 packed L0B N64 panels (338 KiB/Cube)
    //   c9..13:         DraftShared W3 packed L0B N64 panels (338 KiB/Cube)
    //   c28..31:        HC_ffn_fn weights (5/8 preloaded in L1 -> eliminates hc(cluster,0) between W13 & W2!)
    if (binding.next_moe) {
        const auto& next = bind<DraftMoeBinding>(binding.next_moe);
        const int gslot = hc640::gate_slot(cluster);
        if (gslot >= 0) {
            const int split = gslot / 4;
            const int col = (gslot % 4) * 32;
            reuse_mla::preload_draft_gate_splitk(
                reinterpret_cast<__gm__ bfloat16_t*>(next.input.router), col, split * 1280);
        } else if (cluster >= 4 && cluster < 9) {
            const int p = cluster - 4;
            reuse_mla::preload_draft_shared(
                reinterpret_cast<__gm__ reuse_mla::F8*>(next.input.w1) + p * 5120 * 64,
                reinterpret_cast<__gm__ reuse_mla::E8*>(next.input.s1) + p * 160 * 64);
        } else if (cluster >= 9 && cluster < 14) {
            const int p = cluster - 9;
            reuse_mla::preload_draft_shared(
                reinterpret_cast<__gm__ reuse_mla::F8*>(next.input.w3) + p * 5120 * 64,
                reinterpret_cast<__gm__ reuse_mla::E8*>(next.input.s3) + p * 160 * 64);
        } else if (cluster >= 28) {
            const auto* hc_pkt = reinterpret_cast<const __gm__ uint64_t*>(next.hc);
            reuse_mla::preload_hc_ffn(reinterpret_cast<const __gm__ uint64_t*>(hc_pkt[0]), cluster - 28);
        }
    }
    if (binding.next_attention) {
        if (binding.next_attention_packed)
            reuse_mla::prime(binding.next_attention, cluster);
        else
            resident::prime_attention(binding.next_attention, cluster);
    } else if (next_head && slot.normalize) {
        // L2 H1 fused final norm: preload first 4 K=256 weight slabs (~8.2 MB) of Draft LM Head
        // into L1 while AICs wait for draft_head.normalized!
        head::preload_head_k256<head::Schedule::Balanced>(bind<HeadPacket>(next_head), cluster);
    }
#else
    (void)next_head;
#endif
#if defined(__DAV_VEC__)
    if (binding.streamed) {
        hc640::consume(binding, cluster, role, epoch + phase, fault, {trace, phase});
    } else if (cluster == 0 && role == 1) {
        __builtin_cce_st_dev(0x40u, pointer<uint32_t>(fault), 0);
    }
#endif
    const hc640::Trace boundary{trace, phase};
    const auto begin = boundary.begin();
    hc640::retire(role, binding.next_attention && !binding.next_attention_packed, fault);
    boundary.end(begin, kStageDraftHcRetire);
}

#if defined(__DAV_VEC__)
__aicore__ inline bool select_route_row(dsv41::mk2::Lane& lane, int row, uint32_t scale_bits,
    pto::Tile<pto::TileType::Vec, int32_t, 1, kDraftRouteWords>& output)
{
    using namespace dsv41::mk2;
    mk2_route::Table<int32_t, mk2_route::MaxRows, mk2_route::RouteStride> ids(1);
    mk2_route::Table<float, mk2_route::MaxRows, mk2_route::RouteStride> gains(1);
    TASSIGN(ids, mk2_route::IdsUb);
    TASSIGN(gains, mk2_route::WeightsUb);
    mk2_route::select<kDraftExperts, true>(dsv41::data<float>(lane.args, GateParts) + row * kDraftExperts,
        dsv41::data<float>(lane.args, Bias), 1, kDraftTopK, __builtin_bit_cast(float, scale_bits), ids, gains);
    TASSIGN(output, 0);
    bool valid = true;
    for (int choice = 0; choice < kDraftTopK; ++choice) {
        const int id = ids.GetValue(choice);
        const auto gain = __builtin_bit_cast(uint32_t, gains.GetValue(choice));
        const bool legal = static_cast<uint32_t>(id) < kDraftExperts && (gain & 0x7f800000u) != 0x7f800000u;
        output.SetValue(choice, legal ? id : -1);
        output.SetValue(kDraftTopK + choice, legal ? __builtin_bit_cast(int32_t, gain) : 0);
        valid &= legal;
    }
    for (int word = 2 * kDraftTopK; word < kDraftRouteWords; ++word) output.SetValue(word, 0);
    return valid;
}

__aicore__ __attribute__((noinline)) void publish_route_row(dsv41::mk2::Lane& lane, int row,
                                        const __gm__ DraftMoeBinding& slot, uint64_t fault)
{
    using namespace pto;
    Tile<TileType::Vec, int32_t, 1, kDraftRouteWords> output;
    if (!select_route_row(lane, row, slot.route_scale_bits, output))
        __builtin_cce_st_dev(0x80u, dsv41::aux::pointer<uint32_t>(fault), 0);
    dsv41::GM<int32_t, 1, kDraftRouteWords> destination(
        dsv41::aux::pointer<int32_t>(slot.route_rows) + row * kDraftRouteWords);
    PtoSetWaitFlag<PIPE_S, PIPE_MTE3>();
    TSTORE(destination, output);
}

using DraftRouteRows = pto::Tile<pto::TileType::Vec, uint32_t, 1, kSpecDraftTokens * kDraftRouteWords>;

__aicore__ __attribute__((noinline)) void publish_direct_plan(__gm__ int64_t* args, DraftRouteRows& route,
    const uint32_t (&present)[kDraftExperts / 32], const uint8_t (&first)[kDraftExperts],
    const uint8_t (&next)[kDraftRouteEdges])
{
    auto* counts = dsv41::data<uint32_t>(args, 8);
    auto* indices = dsv41::data<uint32_t>(args, 2);
    auto* masks = dsv41::data<uint32_t>(args, 9);
    auto* restore = reinterpret_cast<__gm__ uint64_t*>(dsv41::data<uint32_t>(args, 16));
    auto* geometry = reinterpret_cast<__gm__ uint64_t*>(dsv41::data<uint32_t>(args, 17));
    int active = 0, rows = 0, jobs = 0;
    for (int word = 0; word < kDraftExperts / 32; ++word) {
        for (uint32_t bits = present[word]; bits; bits &= bits - 1) {
            const auto expert = static_cast<uint32_t>(word * 32 + __builtin_ctz(bits));
            uint32_t mask = 0;
            uint32_t gain[kSpecDraftTokens]{};
            for (int edge = first[expert]; edge != kDraftRouteEdges; edge = next[edge]) {
                const int token = edge / kDraftTopK, choice = edge % kDraftTopK;
                mask |= 1u << token;
                gain[token] = route.GetValue(token * kDraftRouteWords + kDraftTopK + choice);
            }
            int packed = 0;
            for (uint32_t left = mask; left; left &= left - 1) {
                const auto token = static_cast<uint32_t>(__builtin_ctz(left));
                const uint64_t pair = (uint64_t{gain[token]} << 32) | token;
                __builtin_cce_st_dev(pair, restore + active * kStepRows + packed, 0);
                ++packed;
            }
            // combine() stops at the first sentinel, so trailing records are dead.
            __builtin_cce_st_dev(uint64_t{UINT32_MAX}, restore + active * kStepRows + packed, 0);
            const int physical = (packed * kTopKExperts + 15) / 16 * 16;
            const uint64_t shape = (uint64_t{static_cast<uint32_t>(rows)} << 32) | static_cast<uint32_t>(physical);
            __builtin_cce_st_dev(shape, geometry + active * kStepRows, 0);
            __builtin_cce_st_dev(expert, indices + active, 0);
            __builtin_cce_st_dev(mask, masks + active, 0);
            rows += physical;
            jobs += packed;
            ++active;
        }
    }
    const uint64_t totals = (uint64_t{static_cast<uint32_t>(jobs)} << 32) | static_cast<uint32_t>(rows);
    __builtin_cce_st_dev(totals, geometry + 1, 0);
    __builtin_cce_st_dev(static_cast<uint32_t>(rows), counts + 1, 0);
    __builtin_cce_st_dev(static_cast<uint32_t>(jobs), counts + 2, 0);
    dsb(DSB_DDR);
    bool valid = active > 0 && jobs == kDraftRouteEdges && rows >= active * 16 && rows <= kDraftW2Rows;
    if (valid) {
        const uint64_t head = __builtin_cce_ld_dev(geometry, 0);
        const uint64_t tail = __builtin_cce_ld_dev(geometry + (active - 1) * kStepRows, 0);
        valid = (head >> 32) == 0 && static_cast<uint32_t>(head) >= 16 &&
                (tail >> 32) + static_cast<uint32_t>(tail) == static_cast<uint32_t>(rows);
    }
    __builtin_cce_st_dev(valid ? static_cast<uint32_t>(active) : 0u, counts, 0);
    dsb(DSB_DDR);
}

__aicore__ __attribute__((noinline)) void compact_draft_routes(__gm__ int64_t* args, uint64_t route_rows, bool pipeline)
{
    using namespace pto;
    constexpr int Edges = kSpecDraftTokens * kDraftTopK;
    constexpr int RowWords = kSpecDraftTokens * kDraftRouteWords;
    DraftRouteRows route;
    TASSIGN(route, 0);
    dsv41::GM<uint32_t, 1, RowWords> source(dsv41::aux::pointer<uint32_t>(route_rows));
    TLOAD(route, source);
    PtoSetWaitFlag<PIPE_MTE2, PIPE_S>();

    // Link the picks for each expert, visiting only the present IDs.
    // Prepend in reverse choice order to preserve the original last gain
    // if the selector ever repeats an expert for the same row.
    uint32_t present[kDraftExperts / 32]{};
    uint8_t first[kDraftExperts], next[Edges];
    for (int edge = Edges - 1; edge >= 0; --edge) {
        const int row = edge / kDraftTopK, choice = edge % kDraftTopK;
        const uint32_t expert = route.GetValue(row * kDraftRouteWords + choice);
        if (expert >= kDraftExperts) continue;
        const uint32_t bit = 1u << (expert % 32);
        auto& bits = present[expert / 32];
        next[edge] = bits & bit ? first[expert] : Edges;
        first[expert] = edge;
        bits |= bit;
    }

    if (pipeline) {
        publish_direct_plan(args, route, present, first, next);
        return;
    }

    constexpr int Aligned = (Edges + 7) / 8 * 8;
    static_assert(Aligned <= dsv41::mk2::RouteSlots && kStepRows <= 16);
    using PackedIds = Tile<TileType::Vec, uint32_t, 1, Aligned>;
    using PackedGains = Tile<TileType::Vec, uint32_t, Aligned, 16, BLayout::RowMajor, DYNAMIC, 16>;
    PackedIds indices, masks;
    int active_rows = 0;
    for (const auto bits : present) active_rows += __builtin_popcount(bits);
    auto* counts = dsv41::data<uint32_t>(args, 8);
    if (!active_rows) {
        __builtin_cce_st_dev(0u, counts, 0);
        dsb(DSB_DDR);
        return;
    }
    PackedGains gains(active_rows);
    TASSIGN(indices, 256);
    TASSIGN(masks, 512);
    TASSIGN(gains, 768);
    TEXPANDS(indices, 0u);
    TEXPANDS(masks, 0u);
    TEXPANDS(gains, 0u);
    PtoSetWaitFlag<PIPE_V, PIPE_S>();
    int active = 0;
    for (int word = 0; word < kDraftExperts / 32; ++word) {
        for (uint32_t bits = present[word]; bits; bits &= bits - 1) {
            const int expert = word * 32 + __builtin_ctz(bits);
            uint32_t mask = 0;
            uint32_t gain[kStepRows]{};
            for (int edge = first[expert]; edge != Edges; edge = next[edge]) {
                const int row = edge / kDraftTopK, choice = edge % kDraftTopK;
                mask |= 1u << row;
                gain[row] = route.GetValue(row * kDraftRouteWords + kDraftTopK + choice);
            }
            indices.SetValue(active, static_cast<uint32_t>(expert));
            masks.SetValue(active, mask);
            for (int row = 0; row < kStepRows; ++row)
                gains.SetValue(active * 16 + row, gain[row]);
            ++active;
        }
    }
    using GainRows = dsv41::GM<uint32_t, DYNAMIC, 16>;
    dsv41::GM<uint32_t, 1, Aligned> indices_gm(dsv41::data<uint32_t>(args, 2));
    dsv41::GM<uint32_t, 1, Aligned> masks_gm(dsv41::data<uint32_t>(args, 9));
    GainRows gains_gm(dsv41::data<uint32_t>(args, 14), {active, 16}, {active, 16});
    PtoSetWaitFlag<PIPE_S, PIPE_MTE3>();
    TSTORE(indices_gm, indices);
    TSTORE(masks_gm, masks);
    TSTORE(gains_gm, gains);
    PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
    __builtin_cce_st_dev(static_cast<uint32_t>(active), counts, 0);
    dsb(DSB_DDR);
}

#endif

__aicore__ uint32_t EngineStages::moe(uint64_t packet, int layer, int cluster, int role
#if DSV41_PROFILE_MODE == 1
                                       , runtime::TargetTrace* trace
#endif
                                       ) const {
    const auto& slot = bind<DraftMoeBinding>(packet);
    using namespace dsv41::mk2;
    if (!slot.route_rows) {
        if (cluster == 0 && role == 1)
            __builtin_cce_st_dev(0x80u, dsv41::aux::pointer<uint32_t>(fault), 0);
        return 0;
    }
    const auto epoch = static_cast<uint32_t>(
        __builtin_cce_ld_dev(dsv41::aux::pointer<uint32_t>(slot.hc_epoch), 0)) + layer * 2 + 1;
    const resident::HcMergeHook hc{slot.hc, slot.hc_notice, epoch, true};

    if (slot.reserved) {
        // Route addresses (C2), input expansion (C7) and Shared Down
        // activation (C10) have independent producers and first readers.
        constexpr int RouteFfts = DraftContract::Ffts::kRoute;
#if DSV41_PROFILE_MODE == 1
        const auto enter = trace ? trace->begin() : 0;
#endif
        constexpr int HcFfnAicFfts = DraftContract::Ffts::kHcFfn;
        constexpr int PrepDoneAicFfts = DraftContract::Ffts::kPrepDone;
        constexpr int GateFfts = DraftContract::Ffts::kGate;
        constexpr int SharedFfts = DraftContract::Ffts::kShared;
        constexpr int SharedActAicFfts = DraftContract::Ffts::kSharedAct;
        constexpr int HcFfnCoeffDoneAiv = DraftContract::Ffts::kHcCoeffDone;
        constexpr int GateLocal = 5;
        constexpr int RouteReadyAivLocal = 6;
        constexpr int RouteDoneLocal = 7;
        constexpr int SharedLocal = 9;
        constexpr int SharedActDoneLocal = 10;
        constexpr int HcFfnLocal = 11;
        constexpr int PrepDoneLocal = 12;
        constexpr int DraftW2Flag = MoeContract::kDraftW2Ffts;
        constexpr int SharedReady = MoeContract::Intra::kSharedReady;
#if defined(__DAV_CUBE__)
        const int gslot = hc640::gate_slot(cluster);
        const bool is_gate = gslot >= 0;
        const bool is_shared = cluster >= 4 && cluster < 14;
        const bool is_hc_ffn = cluster >= 28;
        const bool is_prep_owner = cluster < kSpecDraftTokens;
        const bool is_shared_act_owner = cluster >= 8 && cluster < 13;
        const bool is_hc_coeff_owner = cluster >= 16 && cluster < 23;

        if (cluster) ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0, RouteFfts));
        if (!is_hc_ffn) ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0x0, HcFfnAicFfts));
        if (!is_prep_owner) ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0x0, PrepDoneAicFfts));
        if (!is_gate) ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0x0, GateFfts));
        if (!is_shared) ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0x0, SharedFfts));
        if (!is_shared_act_owner) ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0x0, SharedActAicFfts));

        // H0 released S at the peer gate. Only actual readers take L13,
        // with c26..27 participating solely in the phase-zero votes.
        if (is_gate || is_shared || is_hc_ffn) wait_intra_block(PIPE_MTE2, hc640::OperandReady);
        if (is_gate) {
            const int split = gslot / 4;
            const int col = (gslot % 4) * 32;
            reuse_mla::run_draft_gate_splitk(
                reinterpret_cast<__gm__ bfloat16_t*>(slot.input.bf16),
                reinterpret_cast<__gm__ float*>(slot.input.gate_parts),
                split, col, split * 1280);
            dsb(DSB_DDR);
            ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0x0, GateFfts));
        } else if (is_shared) {
            const bool is_w1 = cluster < 9;
            const int p = is_w1 ? (cluster - 4) : (cluster - 9);
            reuse_mla::run_draft_shared(
                reinterpret_cast<__gm__ reuse_mla::F8*>(slot.input.payload),
                reinterpret_cast<__gm__ reuse_mla::E8*>(slot.input.scale),
                reinterpret_cast<__gm__ bfloat16_t*>(is_w1 ? slot.input.gate : slot.input.up) + p * 64);
            dsb(DSB_DDR);
            ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0x0, SharedFfts));
        } else if (is_hc_ffn) {
            const auto* hc_pkt = reinterpret_cast<const __gm__ uint64_t*>(slot.hc);
            reuse_mla::run_hc_ffn(reinterpret_cast<const __gm__ uint64_t*>(hc_pkt[0]), cluster - 28);
            dsb(DSB_DDR);
            ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0x0, HcFfnAicFfts));
        }

        // Root forwards the seven-row UB plan as soon as its MTE3
        // publication reaches L7. Neither Shared nor HC owns this grant.
        wait_flag_dev(PIPE_FIX, GateFfts);
        if (cluster == 0) {
            set_intra_block(PIPE_FIX, GateLocal);
            wait_intra_block(PIPE_FIX, RouteDoneLocal);
            ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0, RouteFfts));
        }
        if (is_prep_owner) {
            wait_intra_block(PIPE_FIX, PrepDoneLocal + 16);
            ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0, PrepDoneAicFfts));
        }
        wait_flag_dev(PIPE_FIX, SharedFfts);
        if (is_shared_act_owner) set_intra_block(PIPE_FIX, SharedLocal + 16);
        wait_flag_dev(PIPE_FIX, HcFfnAicFfts);
        if (is_hc_coeff_owner) set_intra_block(PIPE_FIX, HcFfnLocal + 16);
        if (is_shared_act_owner) {
            wait_intra_block(PIPE_FIX, SharedActDoneLocal + 16);
            ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0, SharedActAicFfts));
        }
        wait_flag_dev(PIPE_S, RouteFfts);
        dsb(DSB_DDR);
        set_intra_block(PIPE_S, RouteReadyAivLocal);
        set_intra_block(PIPE_S, RouteReadyAivLocal + 16);
#if DSV41_PROFILE_MODE == 1
        if (trace) trace->end(enter, kStageDraftRoutePlan, layer, role);
        const auto start = trace ? trace->begin() : 0;
#endif
        const auto active = dsv41_k7::moe::run_draft_w13_queued(slot.grouped_tp8, cluster);
#if DSV41_PROFILE_MODE == 1
        if (trace) trace->end(start, kStageDraftRouteW13, layer, active);
        const auto down = trace ? trace->begin() : 0;
#endif
        wait_flag_dev(PIPE_S, SharedActAicFfts);
        dsb(DSB_DDR);
        dsv41_k7::moe::run_draft_w2_cube(slot.grouped_tp8, cluster, active);
#if DSV41_PROFILE_MODE == 1
        if (trace) trace->end(down, kStageDraftRouteW2, layer, active);
#endif
        return active;
#elif defined(__DAV_VEC__)
        auto* grouped = stage_args(slot.grouped_tp8);
        const bool is_hc_coeff_owner = (role == 2 && cluster >= 16 && cluster < 23);
        if (!is_hc_coeff_owner) {
            ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, HcFfnCoeffDoneAiv));
        }
        if (role == 1) {
            if (cluster == 0) {
                if (slot.mesh_post) {
                    auto* post = reinterpret_cast<__gm__ int64_t*>(slot.mesh_post);
                    const auto index = post[16] == 1 ? 0 : draft_hc_bank(resident::mesh_expected(post));
                    __builtin_cce_st_dev(uint64_t{index * kStepRows},
                                         reinterpret_cast<__gm__ uint64_t*>(grouped) + 26, 0);
                }
                wait_intra_block(PIPE_S, GateLocal);
                dsb(DSB_DDR);
#if DSV41_PROFILE_MODE == 1
                const auto select = trace ? trace->begin() : 0;
#endif
                fast::draft_select_and_compact_128_ub(
                    reinterpret_cast<__gm__ float*>(slot.input.gate_parts),
                    reinterpret_cast<__gm__ float*>(slot.input.bias),
                    grouped, slot.route_scale_bits, fault, RouteDoneLocal);
#if DSV41_PROFILE_MODE == 1
                if (trace) trace->end(select, kStageDraftTop3, layer, kDraftRouteEdges);
#endif
            }
            wait_intra_block(PIPE_S, RouteReadyAivLocal);
            dsb(DSB_DDR);
#if DSV41_PROFILE_MODE == 1
            if (trace) trace->end(enter, kStageDraftRoutePlan, layer, role);
#endif
            const uint32_t active = dsv41_k7::moe::run_draft_mk2_tp8_s8(slot.grouped_tp8, cluster, role);
            wait_flag_dev(PIPE_S, HcFfnCoeffDoneAiv);
            dsb(DSB_DDR);
            hc640::publish_moe_wire();
            if (cluster == 0 && !active)
                __builtin_cce_st_dev(0x200u, dsv41::aux::pointer<uint32_t>(fault), 0);
            return active;
        }
        // role == 2 (AIV1):
        //   c0..6:  prepare_draft_moe_token_hc_scale (overlapped with Phase 0 Gate+Shared+HC+Top3!)
        //   c8..12: mk2_target_shared_activate_entry (overlapped with Top3+W13!)
        //   c16..22: 7-AIV coeff_cached_moe Sinkhorn (overlapped with W13+W2!)
        if (cluster < kSpecDraftTokens) {
            fast::prepare_draft_moe_token_hc_scale(grouped, cluster);
            set_intra_block(PIPE_S, PrepDoneLocal);
        } else if (cluster >= 8 && cluster < 13) {
            wait_intra_block(PIPE_S, SharedLocal);
            dsb(DSB_DDR);
            mk2_target_shared_activation::mk2_target_shared_activate_entry(stage_args(slot.shared_activation));
            pto::PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
            dsb(DSB_DDR);
            set_intra_block(PIPE_S, SharedActDoneLocal);
        }
        // Coefficients use only the H0 residual projection and its squares.
        // Root Top3 and plan visibility are not inputs to these seven lanes.
        if (is_hc_coeff_owner) {
#if DSV41_PROFILE_MODE == 1
            const auto coeff = trace ? trace->begin() : 0;
#endif
            wait_intra_block(PIPE_S, HcFfnLocal);
            dsb(DSB_DDR);
            const auto saved_ctrl = get_ctrl();
            set_ctrl(sbitset0(saved_ctrl, 60));
            const auto* hc_pkt = reinterpret_cast<const __gm__ uint64_t*>(slot.hc);
            reuse_mla::coeff_cached_moe::draft_coeff_cached_moe_entry(
                reinterpret_cast<__gm__ int64_t*>(hc_pkt[2]));
            set_ctrl(saved_ctrl);
            pto::PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
            dsb(DSB_DDR);
            ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, HcFfnCoeffDoneAiv));
#if DSV41_PROFILE_MODE == 1
            if (trace) trace->end(coeff, kStageDraftEarlyCoeff, layer, cluster - 16);
#endif
        }
        wait_intra_block(PIPE_S, RouteReadyAivLocal);
        dsb(DSB_DDR);
#if DSV41_PROFILE_MODE == 1
        if (trace) trace->end(enter, kStageDraftRoutePlan, layer, role);
#endif
        const uint32_t active = dsv41_k7::moe::run_draft_mk2_tp8_s8(slot.grouped_tp8, cluster, role);
        if (active) {
            wait_flag_dev(PIPE_S, DraftW2Flag);
            wait_flag_dev(PIPE_S, DraftW2Flag + 1);
            wait_intra_block(PIPE_S, SharedReady);
        }
        wait_flag_dev(PIPE_S, HcFfnCoeffDoneAiv);
        dsb(DSB_DDR);
        if (cluster == 16 && slot.hc_notice) {
            const uint32_t expected = epoch * resident::hc_overlap::CreditsPerEpoch;
            __builtin_cce_st_dev(expected, reinterpret_cast<__gm__ uint32_t*>(slot.hc_notice), 0);
            dsb(DSB_DDR);
        }
        hc640::publish_moe_wire();
        return active;
#endif
    }

    Lane lane(stage_args(slot.native_descriptors), cluster, role, true);
#if defined(__DAV_CUBE__)
    gate_and_shared<kDraftExperts, GateOperandState::LoadAll>(lane);
#elif defined(__DAV_VEC__)
    if (role == 2 && cluster < kStepRows)
        dsv41_k7::moe::prepare_draft_moe_token(slot.grouped_tp8, cluster);
#endif
    resident::release_wire();
#if defined(__DAV_VEC__)
    constexpr int DraftRouteCredit = 6;
    if (role == 1 && cluster < kSpecDraftTokens) {
        publish_route_row(lane, cluster, slot, fault);
        pto::PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
        dsb(DSB_DDR);
    }
    ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, DraftRouteCredit));
    if (cluster == Router && role == 1) {
        wait_flag_dev(PIPE_S, DraftRouteCredit);
        auto* grouped = stage_args(slot.grouped_tp8);
        compact_draft_routes(grouped, slot.route_rows, grouped[kPipelineLayoutArg] != 0);
    }
#endif
    hc(cluster, role);
#if defined(__DAV_VEC__)
    if (role == 1 && cluster >= Rows && cluster < Rows + SharedWidth / dsv41::KTile)
        mk2_shared_activation::mk2_shared_activate_entry(stage_args(slot.shared_activation));
    if (cluster != Router || role != 1) wait_flag_dev(PIPE_S, DraftRouteCredit);
#endif
#if defined(__DAV_VEC__)
    if (cluster == 0 && role == 1 && slot.mesh_post) {
        auto* post = reinterpret_cast<__gm__ int64_t*>(slot.mesh_post);
        const auto index = post[16] == 1 ? 0 : draft_hc_bank(resident::mesh_expected(post));
        auto* args = stage_args(slot.grouped_tp8);
        __builtin_cce_st_dev(uint64_t{index * kStepRows},
                             reinterpret_cast<__gm__ uint64_t*>(args) + 26, 0);
    }
#endif
    resident::join();
    const uint32_t active = dsv41_k7::moe::run_draft_mk2_tp8_s8(slot.grouped_tp8, cluster, role);
    resident::release_wire_aiv();
    return active;
}

}  // namespace dsv41_k7::draft
