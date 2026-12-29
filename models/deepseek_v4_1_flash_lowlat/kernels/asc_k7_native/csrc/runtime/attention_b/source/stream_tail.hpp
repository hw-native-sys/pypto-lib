#pragma once
#include <dsv41_k7/mla_local_contract.hpp>
namespace stream {
constexpr int SourceHeadsReady = SourceContract::LocalEvent::source_heads_ready;
using namespace ::dsv41;
#ifdef __DAV_VEC__
// Window and compressed records have disjoint early/late reads. Each subtree has
// its own exponent frame. The denominator includes the sink only once.
template <int Count>
__tf__ __aicore__ inline void subtree(StatTile::TileDType __in__ input, online::State::TileDType __out__ output,
                                      uint16_t head) {
    auto *stats = (__ubuf__ float *)__cce_get_tile_ptr(input) + head;
    auto *state = (__ubuf__ float *)__cce_get_tile_ptr(output);
    __VEC_SCOPE__ {
        uint32_t count = Count;
        const auto lanes = plt_b32(count, POST_UPDATE);
        const auto one = pset_b32(PAT_VL1);
        RegTensor<uint32_t> off;
        vci((vector_s32 &)off, 0, INC_ORDER);
        vshls(off, off, 4u, lanes, MODE_ZEROING);
        RegTensor<float> peaks, mass, empty, mx, alpha;
        vgather2(peaks, stats, off, lanes);
        vgather2(mass, stats + 8, off, lanes);
        MaskReg live;
        vcmps_gt(live, mass, 0.f, lanes);
        vbr(empty, -3.402823466e38f);
        vsel(peaks, peaks, empty, live);
        vcmax(mx, peaks, lanes, MODE_ZEROING);
        vsts(mx, state, 0, ONEPT_B32, one);
        vdup(mx, mx, lanes, POS_LOWEST, MODE_ZEROING);
        vsub(alpha, peaks, mx, live, MODE_ZEROING);
        vexp(alpha, alpha, live, MODE_ZEROING);
        vsts(alpha, state, 8, NORM_B32, lanes);
        vmul(mass, mass, alpha, live, MODE_ZEROING);
        vcadd(mass, mass, lanes, MODE_ZEROING);
        vsts(mass, state, 1, ONEPT_B32, one);
    }
}

__tf__ __aicore__ inline void combine_window_only(online::State::TileDType __in__ w, online::Row::TileDType __in__ wn,
                                                  mk1_stage_merge::WideRow::TileDType __out__ dst, float sink) {
    auto *a = (__ubuf__ float *)__cce_get_tile_ptr(w);
    auto *p = (__ubuf__ float *)__cce_get_tile_ptr(wn);
    auto *out = (__ubuf__ bfloat16_t *)__cce_get_tile_ptr(dst);
    __VEC_SCOPE__ {
        const auto all = pset_b32(PAT_ALL);
        RegTensor<float> m, x, g, z, inv;
        mem_bar(VST_VLD);
        vlds(m, a, 0, BRC_B32);
        vlds(x, a, 1, BRC_B32);
        vmaxs(g, m, sink, all, MODE_ZEROING);
        vbr(z, sink);
        vsub(z, z, g, all, MODE_ZEROING);
        vexp(z, z, all, MODE_ZEROING);
        MaskReg live_w;
        vcmps_gt(live_w, x, 0.f, all);
        vsub(m, m, g, live_w, MODE_ZEROING);
        vexp(m, m, live_w, MODE_ZEROING);
        vmul(x, x, m, live_w, MODE_ZEROING);
        vadd(z, z, x, all, MODE_ZEROING);
        vbr(inv, 1.f);
        vdiv(inv, inv, z, all, MODE_ZEROING);
        for (uint16_t i = 0; i < 512; i += 64) {
            RegTensor<float> u;
            RegTensor<bfloat16_t> bf;
            vlds(u, p, i, NORM);
            vmul(u, u, m, live_w, MODE_ZEROING);
            vmul(u, u, inv, all, MODE_ZEROING);
            vcvt(bf, u, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(bf, out, i, PK_B32, all);
        }
    }
}

__aicore__ __attribute__((noinline)) inline void window_merge(r::Args args, int b, int lane) {
    const int row = r::token(b), h = (b & 6) + lane;
    const int part = row * r::Splits;
    using WinStats = r::Vec<float, 5, r::Record>;
    using WinVals = r::Vec<float, 5, 512>;
    WinStats stats;
    WinVals vals;
    StatTile sw;
    online::Row vw, nw;
    online::State w;
    mk1_stage_merge::WideRow rounded;
    mk1_stage_merge::WidePayload payload;
    mk1_stage_merge::ScaleRow codes;
    mk1_stage_merge::AngleRow cos, sin;
    TASSIGN(sw, r::MAX_BASE);
    TASSIGN(w, 16384);
    TASSIGN(vw, r::NUM_BASE);
    TASSIGN(nw, 20480);
    TASSIGN(rounded, 24576);
    TASSIGN(payload, 25600);
    TASSIGN(codes, 26112);
    r::load_vec<float, 1, 32>(cos, 4096, r::data<float>(args, r::COSINE) + row * 32);
    r::load_vec<float, 1, 32>(sin, 4096 + 32 * sizeof(float), r::data<float>(args, r::SINE) + row * 32);
    wait_flag_dev(PIPE_MTE2, r::JointStats);
    r::load_vec<float, 5, r::Record>(stats, r::MAX_BASE, r::data<float>(args, r::STATS) + part * r::Record);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    r::load_vec<float, 5, 512, r::PART_STRIDE>(vals, r::NUM_BASE,
                                               r::data<float>(args, r::PARTS) + part * r::PART_STRIDE + h * 512);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    subtree<5>(sw.data(), w.data(), h);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    online::accumulate<5, false>(vw.data(), w.data(), nw.data(), 0);
    combine_window_only(w.data(), nw.data(), rounded.data(), r::data<float>(args, r::SINK)[h]);
    mk1_stage_merge::encode_head(rounded.data(), cos.data(), sin.data(), payload.data(), codes.data());
    r::computed();
    ::dsv41::GlobalRow<r::F8, 512> gm(r::data<r::F8>(args, r::PAYLOAD) + row * 4096 + h * 512);
    ::dsv41::GlobalRow<uint8_t, 32> scale(r::data<uint8_t>(args, r::SCALES) + (h * 16 + row) * 64);
    TSTORE(gm, payload);
    TSTORE(scale, codes);
}

__aicore__ inline void early_window(int b, int lane) {
    StatTile sw;
    online::Row vw, nw;
    online::State w;
    TASSIGN(sw, r::MAX_BASE);
    TASSIGN(w, WinState);
    TASSIGN(vw, r::NUM_BASE);
    TASSIGN(nw, WinSum);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    subtree<5>(sw.data(), w.data(), (b & 6) + lane);
    online::accumulate<5, false>(vw.data(), w.data(), nw.data(), 0);
}

__aicore__ __attribute__((noinline)) inline void head(r::Args args, int b, int lane) {
    const int row = r::token(b), h = (b & 6) + lane;
    const int part = row * r::Splits + 5;
    r::Vec<float, 16, r::Record> stats;
    r::Vec<float, 16, 512> vals;
    StatTile ss;
    online::Row vs, nw, ns;
    online::State w, s;
    mk1_stage_merge::WideRow rounded;
    mk1_stage_merge::WidePayload payload;
    mk1_stage_merge::ScaleRow codes;
    mk1_stage_merge::AngleRow cos, sin;
    TASSIGN(ss, SelectedStats);
    TASSIGN(w, WinState);
    TASSIGN(s, 16640);
    TASSIGN(vs, SelectedValues);
    TASSIGN(nw, WinSum);
    TASSIGN(ns, 22528);
    TASSIGN(rounded, 24576);
    TASSIGN(payload, 25600);
    TASSIGN(codes, 26112);
    r::load_vec<float, 1, 32>(cos, 4096, r::data<float>(args, r::COSINE) + row * 32);
    r::load_vec<float, 1, 32>(sin, 4096 + 32 * sizeof(float), r::data<float>(args, r::SINE) + row * 32);
    wait_flag_dev(PIPE_MTE2, r::JointStats);
    r::load_vec<float, 16, r::Record>(stats, SelectedStats, r::data<float>(args, r::STATS) + part * r::Record);
    r::loaded();
    r::load_vec<float, 16, 512, r::PART_STRIDE>(vals, SelectedValues,
                                                r::data<float>(args, r::PARTS) + part * r::PART_STRIDE + h * 512);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    subtree<16>(ss.data(), s.data(), h);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    online::accumulate<16, false>(vs.data(), s.data(), ns.data(), 0);
    online::combine(w.data(), s.data(), nw.data(), ns.data(), rounded.data(), r::data<float>(args, r::SINK)[h]);
    mk1_stage_merge::encode_head(rounded.data(), cos.data(), sin.data(), payload.data(), codes.data());
    r::computed();
    ::dsv41::GlobalRow<r::F8, 512> gm(r::data<r::F8>(args, r::PAYLOAD) + row * 4096 + h * 512);
    ::dsv41::GlobalRow<uint8_t, 32> scale(r::data<uint8_t>(args, r::SCALES) + (h * 16 + row) * 64);
    TSTORE(gm, payload);
    TSTORE(scale, codes);
}
#endif

template <int Role>
__aicore__ __attribute__((noinline)) inline void run_window_only(r::Args args, int b, Output dst, uint64_t hc,
                                                                 r::Probe probe) {
    const auto saved = get_ctrl();
    const auto start = probe.start();
#ifdef __DAV_CUBE__
    window_cube(args, b);
    probe.end(start, kStageMk1Attend, 0x7d);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
    ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0, r::AllParts));
    wait_flag_dev(PIPE_FIX, r::AllParts);
    set_intra_block(PIPE_FIX, r::PartsReady);
    set_intra_block(PIPE_FIX, r::PartsReady + 16);
    probe.end(start, kStageMk1Attend, 0x62);
    set_ctrl(sbitset0(saved, pto::MAD_MODE_BIT));
    r::source_back(args, b, dst.wire, probe);
    publish_target_tile(dst.ready, b, dst.epoch);
    probe.trace.progress.mark(EnginePhasePoint::kAttentionRelease, b);
#else
    if constexpr (Role == 1) {
        window_vector(args, b);
    }
    wait_intra_block(PIPE_MTE3, r::PartsReady);
    ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0, r::JointStats));
    probe.end(start, kStageMk1Attend, 0x62);
    const auto t = probe.start();
    set_ctrl(sbitset1(saved, 60));
    window_merge(args, b, Role - 1);
    ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0, SourceHeadsReady));
    wait_flag_dev(PIPE_MTE3, SourceHeadsReady);
    probe.end(t, kStageMk1Back, 0x6e);
    if constexpr (Role == 1) {
        if (r::oa_owner(b)) {
            set_intra_block(PIPE_MTE3, r::MergeReady);
            const auto oa = probe.start();
            r::quantize_oa(args, r::oa_tile(b));
            set_intra_block(PIPE_MTE3, r::LatentReady);
            probe.end(oa, kStageMk1Back, 0x71);
        }
    } else if (hc && b < 8) {
        PtoSetWaitFlag<PIPE_MTE3, PIPE_MTE2>();
        set_ctrl(sbitset0(saved, 60));
        target_onehop_coeff(hc, dst.epoch, probe.layer, false, b, Role, probe.trace, true);
    }
    PtoSetWaitFlag<PIPE_V, PIPE_MTE2>();
#endif
    set_ctrl(saved);
}

template <int Role>
__aicore__ __attribute__((noinline)) inline void finish(r::Args args, int b, Output dst, uint64_t hc, r::Probe probe) {
    const auto saved = get_ctrl();
    const auto start = probe.start();
#ifdef __DAV_CUBE__
    set_ctrl(sbitset0(saved, pto::MAD_MODE_BIT));
    compressed_cube(args, b);
    probe.end(start, kStageMk1Attend, 0x62);
    set_ctrl(sbitset0(saved, pto::MAD_MODE_BIT));
    r::source_back(args, b, dst.wire, probe);
    publish_target_tile(dst.ready, b, dst.epoch);
    probe.trace.progress.mark(EnginePhasePoint::kAttentionRelease, b);
#else
    set_ctrl(sbitset1(saved, 60));
    compressed_vector<Role - 1>(args, b);
    probe.end(start, kStageMk1Attend, 0x62);
    const auto t = probe.start();
    head(args, b, Role - 1);
    ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0, SourceHeadsReady));
    wait_flag_dev(PIPE_MTE3, SourceHeadsReady);
    probe.end(t, kStageMk1Back, 0x6e);
    if constexpr (Role == 1) {
        if (r::oa_owner(b)) {
            set_intra_block(PIPE_MTE3, r::MergeReady);
            const auto oa = probe.start();
            r::quantize_oa(args, r::oa_tile(b));
            set_intra_block(PIPE_MTE3, r::LatentReady);
            probe.end(oa, kStageMk1Back, 0x71);
        }
    } else if (hc && b < 8) {
        // V9 covered the earlier HC projections on every Cube. V8
        // frees the encoder's low UB before the coefficient loads.
        PtoSetWaitFlag<PIPE_MTE3, PIPE_MTE2>();
        set_ctrl(sbitset0(saved, 60));
        target_onehop_coeff(hc, dst.epoch, probe.layer, false, b, Role, probe.trace, true);
    }
    PtoSetWaitFlag<PIPE_V, PIPE_MTE2>();
#endif
    set_ctrl(saved);
}
} // namespace stream
