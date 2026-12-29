#pragma once
#include <dsv41_k7/mla_local_contract.hpp>
namespace grouped {
using namespace ::mk1;
using namespace ::dsv41;
using Hook = ::resident::ResidentMerge;
static_assert(MergePayloadFlag == SourceContract::LocalEvent::merge_payload_flag &&
              ObGroupFlag == SourceContract::LocalEvent::ob_group_flag && ObGroups == 4);
static_assert(OaOwners == 16 && 32 * ObTile == 5120 &&
              MergeReady == SourceContract::LocalEvent::merge_ready &&
              OaOutputReady == SourceContract::LocalEvent::oa_output_ready);
#ifdef __DAV_CUBE__
static_assert(42 * 1024 + 2 * early_o::ActivationPitch <= early_o::OaBase);
static_assert(RouteFKeyBase + 2 * early_o::ObBlockBytes <= 524288);

__aicore__ inline void extraction(const Hook &h, uint64_t t, int sub) {
#if DSV41_PROFILE_MODE == 1
    PtoSetWaitFlag<PIPE_MTE1, PIPE_S>();
    h.phase_end(t, sub);
#endif
}

// Each K1024 has its own pair of head-scale rows. The two K2048
// accumulators are independent, and are combined by the original V0 VF.
__aicore__ __attribute__((noinline)) inline void oa(mk1::StageArgs a, const Hook &h) {
    constexpr int K = 1024;
    auto *x = mk1::data<F>(a, 0);
    auto *rows = reinterpret_cast<__gm__ S *>(a[10]);
    Acc<64> low, high;
    TASSIGN(low, 0);
    TASSIGN(high, 4096);
    MxCubePipeline pipe;
    pipe.start();
#pragma clang loop unroll(disable)
    for (int i = 0; i < 4; ++i) {
        ProjectionStage<64, K, 0, ProjectionSlot, true> stage;
        const int base = i < 2 ? early_o::activation(i) : 42 * 1024 + (i - 2) * early_o::ActivationPitch;
        const int w = early_o::oa_weight(i);
        const int scale = base + decltype(stage)::AScaleOffset;
        TASSIGN(stage.activation, base);
        TASSIGN(stage.activation_scale, scale);
        stage.bind_weight(w);
        TASSIGN(stage.weight_scale, w + early_o::OaWeightBytes);
        ::dsv41::GM<F, M, K> src(x + i * K, {M, K}, {M, 4096});
        const auto start = h.phase_begin();
        wait_flag_dev(PIPE_MTE2, MergePayloadFlag + i);
        TLOAD(stage.activation, src);
        mk1_stage_oa::load_head_scale_rows(rows, i, scale);
        const auto ev = static_cast<event_t>(i);
        set_flag(PIPE_MTE2, PIPE_MTE1, ev);
        wait_flag(PIPE_MTE2, PIPE_MTE1, ev);
        if (i == 2)
            pipe.step = 0;
        auto &acc = i < 2 ? low : high;
        pipe.multiply<64, K, 512>(acc, stage.activation, stage.activation_scale, stage.weight,
                                  stage.weight_scale, 0, 0);
        extraction(h, start, 0xc0 + i);
        pipe.multiply<64, K, 512>(acc, stage.activation, stage.activation_scale, stage.weight,
                                  stage.weight_scale, 512, 512);
    }
    pipe.drain();
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
    using Panel = mk1_stage_oa::FpPanel;
    Panel l, r;
    TASSIGN(l, 2048);
    TASSIGN(r, 6144);
    PtoSetWaitFlag<PIPE_M, PIPE_FIX>();
    TINSERT<Panel, Acc<64>, AccToVecMode::SingleModeVec0>(l, low, 0, 0);
    TINSERT<Panel, Acc<64>, AccToVecMode::SingleModeVec0>(r, high, 0, 0);
    set_intra_block(PIPE_FIX, 0);
}

__aicore__ inline void ob(mk1::StageArgs a, const Hook &h, const Output &dst) {
    const int b = a.block;
    auto *x = mk1::data<F>(a, 12);
    auto *scales = mk1::data<S>(a, 13);
    Acc<ObTile> acc;
    TASSIGN(acc, 0);
    MxCubePipeline pipe;
    pipe.start();
#pragma clang loop unroll(disable)
    for (int i = 0; i < 4; ++i) {
        ObStage<true> stage;
        bind_ob<true, true, true>(stage, i, b < OaOwners);
        ::dsv41::GM<F, M, 256> data(x + i * 256, {M, 256}, {M, 1024});
        ::dsv41::GM<S, M, 8, Layout::MX_A_ZZ> sx(scales + i * 8 * M, {M, 8}, {M, 32});
        const auto start = h.phase_begin();
        if (h.onehop_trace->progress.address)
            record_ob_wait(h.onehop_trace->progress, ObGroupFlag + i);
        wait_flag_dev(PIPE_MTE2, ObGroupFlag + i);
        TLOAD(stage.activation, data);
        TLOAD(stage.activation_scale, sx);
        const auto ev = static_cast<event_t>(i);
        set_flag(PIPE_MTE2, PIPE_MTE1, ev);
        wait_flag(PIPE_MTE2, PIPE_MTE1, ev);
        const bool staged = b >= OaOwners && i == 0;
        pipe.multiply<ObTile, 256, 128>(acc, stage.activation, stage.activation_scale, stage.weight,
                                        stage.weight_scale, 0, 0, staged);
        extraction(h, start, 0xc4 + i);
        pipe.multiply<ObTile, 256, 128>(acc, stage.activation, stage.activation_scale, stage.weight,
                                        stage.weight_scale, 128, 128, staged);
    }
    pipe.drain();
    TileAcc<float, M, ObTile, DYNAMIC> active(8);
    TASSIGN(active, 0);
    ::dsv41::GM<bfloat16_t, 8, ObTile> target(dst.wire + b * ObTile, {8, ObTile}, {8, OHidden});
    PtoSetWaitFlag<PIPE_M, PIPE_FIX>();
    TSTORE<WtShareStoreHint>(target, active);
    PtoSetWaitFlag<PIPE_FIX, PIPE_S>();
    dsb(DSB_DDR);
    publish_target_tile(dst.ready, b, dst.epoch);
    h.onehop_trace->progress.mark(EnginePhasePoint::kAttentionRelease, b);
}
#endif

template <int Role>
__aicore__ __attribute__((noinline, section(".text.hot.source_back"))) inline void
run(const int64_t *in, int b, const Hook &h, Output dst) {
    t8::HotText::remember(h.onehop_trace->hot.back);
    t8::fetch_text<2>();
    const int owner = early_o::oa_logical_owner(b);
    const int64_t work[] = {in[8],
                            in[9],
                            in[10],
                            in[11],
                            in[7],
                            in[12],
                            in[13],
                            4096,
                            1024,
                            1,
                            static_cast<int64_t>(h.scale_rows)};
    const auto start = h.phase_begin();
#ifdef __DAV_CUBE__
    if (h.onehop)
        ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0, SourceContract::LocalEvent::source_heads_ready));
    const int group = b % 4;
    const int latent = pre_arrive_ob_groups(owner);
    for (int i = 0; i < 4; ++i)
        if (i != group)
            ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0, MergePayloadFlag + i));
    if (h.onehop && b < 8) {
        wait_flag_dev(PIPE_S, SourceContract::LocalEvent::source_heads_ready);
        set_intra_block(PIPE_S, 24);
    }
    wait_intra_block(PIPE_FIX, MergeReady);
    wait_intra_block(PIPE_FIX, MergeReady + 16);
    ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0, MergePayloadFlag + group));
    h.phase_end(start, 0x75 + group);
#else
    const int worker = 2 * b + Role - 1;
    const int64_t args[] = {in[0], in[1], in[2], in[3], in[4], in[5], in[6], in[7],
                            in[8], in[9], 8,     8,     8,     16,    4096};
    auto *scales = reinterpret_cast<__gm__ uint8_t *>(h.scale_rows);
    if (h.sparse_parts)
        online::finish({args, worker, 64}, worker, scales);
    else
        mk1_stage_merge::run_row_heads<true>({args, worker, 64}, 0, scales, true);
    exchange::commit();
    h.phase_end(start, 0x6e);
    set_intra_block(PIPE_S, MergeReady);
    if constexpr (Role == 2) {
        if (h.onehop && b < 8) {
            wait_intra_block(PIPE_S, 8);
            h.route_f_coeff(b);
        }
    }
#endif
    h.phase_end(start, 0x61);
    const auto first = h.phase_begin();
    if (b < OaOwners) {
#ifdef __DAV_CUBE__
        oa({work, owner, OaOwners}, h);
#else
        if constexpr (Role == 1) {
            mk1_stage_oa::run<true, true, true, true, true, true, true>({work, owner, OaOwners});
            exchange::commit();
            set_intra_block(PIPE_S, OaOutputReady);
        }
#endif
    }
    h.phase_end(first, 0x62);
    const auto join = h.phase_begin();
#ifdef __DAV_CUBE__
    if (b < OaOwners) {
        wait_intra_block(PIPE_FIX, OaOutputReady);
        ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0, ObGroupFlag + latent));
    } else {
        // Retire MergePayloadFlag tickets while C0..15 run OA so C16..31 exit
        // OB immediately into H0 SYNC_AIC_FLAG.
        for (int i = 0; i < 4; ++i)
            wait_flag_dev(PIPE_S, MergePayloadFlag + i);
    }
    if (h.onehop && b >= 8)
            wait_flag_dev(PIPE_S, SourceContract::LocalEvent::source_heads_ready);
#endif
    h.phase_end(join, 0x63);
#ifdef __DAV_CUBE__
    const auto last = h.phase_begin();
    ob({in, b, 32}, h, dst);
    h.phase_end(last, 0x64);
#endif
}
} // namespace grouped
