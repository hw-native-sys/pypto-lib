#pragma once

// A fast AIV can send the successor's Mix arrival before its local Cube
// consumes the preceding H1 arrival. Reserve an independent local bit.
constexpr int Hc80H1Local = GlobalIntraFlags::hc_h1_local;
static_assert(Hc80H1Local != pto::SYNC_AIV_FLAG && Hc80H1Local != Hc80ProducerLocal);

#if defined(__DAV_VEC__)
// AIV quorum i covers all eight writers for each row i and i+4. All 64 AIVs
// arrive on every event; unrelated pairs pre-arrive before issuing pulls.
constexpr int kFirstRmsFlag = GlobalIntraFlags::first_rms;
static_assert(kFirstRmsFlag == 0 && kOneHopRowPairs == 4);
static_assert(kFirstRmsFlag + kOneHopRowPairs <= mk1::ObGroupFlag);
static_assert(kTpWorldSize * 8 == dsv41::mesh_prenorm::resident::ArrivalSlots);
static_assert(kFirstRmsFlag == mk1_stage_rms::CarryZFirst);

__aicore__ inline void pre_arrive_rms(int own_pair)
{
#pragma unroll
    for (int step = 1; step < kOneHopRowPairs; ++step)
        ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, kFirstRmsFlag + ((own_pair + step) & 3)));
}

__aicore__ inline void arrive_rms(int own_pair)
{
    ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, kFirstRmsFlag + own_pair));
}

__aicore__ inline void wait_rms(int own_pair)
{
    wait_flag_dev(PIPE_S, kFirstRmsFlag + own_pair);
}

__aicore__ inline void retire_other_rms(int own_pair)
{
#pragma unroll
    for (int step = 1; step < kOneHopRowPairs; ++step)
        wait_flag_dev(PIPE_S, kFirstRmsFlag + ((own_pair + step) & 3));
}

// Primed Source layers L+1 in {2, 8, 20, 24, 28, 32, 36} -> H1 layer in {1, 7, 19, 23, 27, 31, 35}.
// Only these 7 primed layers read norm_data (BF16); the other 30 primed layers only consume FP8+scales.
constexpr uint64_t kSourceNextMask =
    (1ULL << 1) | (1ULL << 7) | (1ULL << 19) | (1ULL << 23) |
    (1ULL << 27) | (1ULL << 31) | (1ULL << 35);

// Cold Draft tap (L36..L38 H1 only): keep out-of-line so 77/80 hops never fetch it into L1I.
__aicore__ __attribute__((noinline, section(".text.unlikely.t8_tap"))) void capture_tap(
    uint64_t tap_addr, int column, int first)
{
    uint64_t tap_ticks = 0;
    resident::MeshTap{tap_addr, tap_ticks}.template capture<kColumns>(
        column, Work::Result, Work::TapScratch, 1, first);
}

// Keep the rounded BF16 in UB and emit the final FP8 and row scales in
// this owner. Gate and Source additionally require a BF16 destination.
__aicore__ inline void publish_row(const Work& work,bool emit_bf,bool retained)
{
    using namespace dsv41::mesh_prenorm::resident;
    using namespace pto;
    using Layout = Work::Layout;
    const auto& rms = work.panel.rms;
    RmsRow<bfloat16_t, kColumns> gain, norm;
    RowSum z;
    StatisticsTile<1, 1> partial;
    RmsRow<dsv41::F, kColumns> payload;
    ScalePanel<kColumns> codes;
    TASSIGN(gain,retained ? h1_feed::Gain : Work::Scratch);
    TASSIGN(z, Work::Contracted);
    TASSIGN(partial, Work::Statistics);
    TASSIGN(norm, Work::Scratch + Layout::Norm);
    TASSIGN(payload, Work::Scratch + Layout::Payload);
    TASSIGN(codes, Work::Scratch + Layout::Scales);
    normalize_rows<kColumns, 1, false, false, 1, true>(
        gain.data(), z.data(), partial.data(), norm.data(), payload.data(), codes.data(),
        rms.active, rms.epsilon, 1, work.first);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    const auto at = work.first * kHiddenSize + work.column;
    if (emit_bf) {
        RowGM<bfloat16_t, kColumns> bf(rms.normalized + at);
        TSTORE(bf, norm);
    }
    RowGM<dsv41::F, kColumns> fp(rms.payload + at);
    TSTORE(fp, payload);
    pto_copy_ubuf_to_gm_align_v2(
        rms.scales + work.worker * hc_scale::Step + work.first * hc_scale::Pitch,
        reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(Work::Scratch + Layout::Scales)),
        0, 1, kColumns / 32, 0, 0, 0);
}

// H0 only. The BF16 reader has no dependency on the ten FP8 blocks.
// Vector FFTS 3 was retired by the old four-way RMS implementation.
// It has no peer-visible state and is disjoint from DenseRms and #10.
constexpr int GateRowReady = GlobalIntraFlags::gate_row_ready;
__aicore__ __attribute__((noinline)) void publish_gate_row(
    const Work& work,int lane,int layer,TargetTrace& trace,uint64_t start)
{
    using namespace dsv41::mesh_prenorm::resident;
    using namespace pto;
    using Layout=Work::Layout;
    const auto& rms=work.panel.rms;
    RmsRow<bfloat16_t,kColumns> gain,norm;
    RowSum z;
    StatisticsTile<1,1> partial;
    RmsRow<dsv41::F,kColumns> payload;
    ScalePanel<kColumns> codes;
    static_assert(Layout::Norm+2*kColumns<=Layout::Payload);
    static_assert(Layout::Payload+kColumns<=Layout::Scales);
    TASSIGN(gain,Work::Scratch);
    TASSIGN(z,Work::Contracted);
    TASSIGN(partial,Work::Statistics);
    TASSIGN(norm,Work::Scratch+Layout::Norm);
    TASSIGN(payload,Work::Scratch+Layout::Payload);
    TASSIGN(codes,Work::Scratch+Layout::Scales);
    normalize_rows<kColumns,1,true,false,1,true>(
        gain.data(),z.data(),partial.data(),norm.data(),payload.data(),codes.data(),
        rms.active,rms.epsilon,1,work.first);
    const auto at=work.first*kHiddenSize+work.column;
    set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);
    wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);
    RowGM<bfloat16_t,kColumns> bf(rms.normalized+at);
    TSTORE(bf,norm);
    ffts_cross_core_sync(PIPE_MTE3,pto::getFFTSMsg(0,GateRowReady));
    // A single ticket per Cube. All other owners retain the full
    // #10 forward below. Neither this quorum nor #10 holds PIPE_S.
    const bool forward=!(lane&1) && route_c::gate_owner(lane/2);
    wait_flag_dev(PIPE_MTE3,GateRowReady);
    if (forward) set_intra_block(PIPE_MTE3,HcAsyncNormLocal);
    trace.end(start,kStageT8GateInput,layer);

    // The two readers of Norm run in parallel. The FP8 VF has its
    // own VST->VLD edge and uses the original rounded BF16 operand.
    const auto pack=trace.begin();
    normalize_rows<kColumns,1,false,true,1,true>(
        gain.data(),z.data(),partial.data(),norm.data(),payload.data(),codes.data(),
        rms.active,rms.epsilon,1,work.first);
    set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);
    wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);
    RowGM<dsv41::F,kColumns> fp(rms.payload+at);
    TSTORE(fp,payload);
    pto_copy_ubuf_to_gm_align_v2(
        rms.scales+work.worker*hc_scale::Step+work.first*hc_scale::Pitch,
        reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(Work::Scratch+Layout::Scales)),
        0,1,kColumns/32,0,0,0);
    trace.end(pack,kStageH0Pack,layer,forward);
}

__aicore__ __attribute__((noinline)) bool pull_and_post(const __gm__ TargetOneHop& packet,
    __gm__ TargetOneHopWindow& local, int lane, uint32_t epoch, uint16_t layer, bool ffn, TargetTrace& trace,
    uint64_t publish_start)
{
    using namespace pto;
    using namespace dsv41;
    static_assert(h1_feed::Remote==Work::RemoteOff && Work::End<h1_feed::Residual);
    const bool streamed = ffn && trace.split_h1;
    const int stripe = lane / kStepRows;
    const int first = (!ffn || streamed) ? h1_feed::row(lane/2,lane&1) : lane%kStepRows;
    const bool borrowed = streamed && first<h1_feed::FirstRows;
    const int column = stripe * kColumns;
    t8::HotText::remember(trace.hot.pull);
    t8::fetch_text<2>();
    mesh_prenorm::resident::ResidentRms rms{};
    if (!ffn || packet.carry_z) {
        const auto& n = packet.rms;
        rms = {addr<float>(n.squares), addr<bfloat16_t>(n.gain), addr<bfloat16_t>(n.norm),
               addr<F>(n.payload), addr<uint8_t>(n.scales),
               static_cast<uint16_t>(__builtin_cce_ld_dev(addr<uint32_t>(n.active), 0)), 1e-20f};
    }
    const mesh_ub::MeshPanel panel{nullptr, nullptr, addr<float>(packet.residual), addr<float>(packet.pre),
        addr<float>(packet.post), addr<float>(packet.mix), addr<float>(packet.output), nullptr,
        rms, static_cast<int>(packet.rank), kTpWorldSize, 0, true};
    Work work{panel, column, stripe, 1, first, kStepRows, first == kStepRows - 1};
    if (!streamed) {
        work.preload_gain();
        work.load_residual();
    }
    const auto base = trace.hc_base;
    if (ffn) publish_w2(packet, local, base, epoch, layer, lane, trace, publish_start);
    namespace feed=h1_feed;
    // A prefix owns all eight sources already. Finish its private FP32
    // computation before either final grant. No output is visible yet.
    if (borrowed && trace.front_loaded) {
        const auto early=trace.begin();
        fold_four();
        post_row(true,true);
        trace.end(early,kStageH1Precompute,layer,first);
    }
    auto start=trace.begin();
    if (!streamed) observe_sets(packet,local,lane,epoch,base,layer,ffn);
    else if (lane==Hc80Publisher*kAivPerCluster+1)
        ffts_cross_core_sync(PIPE_V,pto::getFFTSMsg(0,feed::FullRead));
    else wait_flag_dev(PIPE_MTE2,HcAsyncAivReady);

    const bool high=lane>=32;
    const int peer=packet.rank^(high ? 4 : 0);
    const auto offset=target_hc80_wire(0,base,layer,ffn)+first*(kHiddenSize*2)+2*column;
    const bool first_ok=feed::admit<feed::FullRead,feed::FullOther>(local,lane,epoch,high);
    trace.end(start,kStageHcInputWait,layer,ffn);
    start=trace.begin();
    if (first_ok && !borrowed) {
        feed::pull_four(packet,offset,peer,0,layer,ffn,trace);
        fold_four();
        // Both grants include every local coefficient publisher.
        if (!streamed) work.load_coefficients();
    }
    // Even an aborted reader drains both generations. No remote source
    // enters a DMA until its own four-origin set has been certified.
    const bool last_ok=feed::admit<feed::FullRead,feed::FullOther>(local,lane,epoch,!high);
    const bool ready=first_ok && last_ok;
    if (!ready) pipe_barrier(PIPE_ALL);
    if (!ffn && !(lane&1)) set_intra_block(PIPE_S,Hc80H1Local);
    if (ffn && packet.carry_z) set_intra_block(PIPE_S,Hc80H1Local);
    if (!ready) return false;
    const bool front=first<feed::FirstRows;
    const int own=front ? DenseRms : feed::RmsOther;
    const int other=front ? feed::RmsOther : DenseRms;
    if (!ffn || packet.carry_z) feed::vote(other);
    if (!borrowed) {
        feed::pull_four(packet,offset,peer^4,4,layer,ffn,trace);
        set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
        wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
    }
    trace.end(start, kStageHcOneHopPull, layer, ffn);

    start = trace.begin();
    if (!borrowed) post_row(ffn,streamed);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    if (ffn) t8::HotText::issue<2>(trace.hot.attention);
    else t8::HotText::issue<2>(trace.hot.route);
    if (ffn && !packet.carry_z) {
        // L0, L13 (pre-Engram) and L39 (Tail): no RMS carry; store residual now.
        work.store_residual();
        trace.end(start, kStageHcConsumerExec, layer, 2);
        return true;
    }
    store_dense_rms(work);
    // Only the producers for the same row set gate this statistic load.
    feed::vote(own);
    if (ffn) trace.end(start, kStageHcAsyncCarry, layer, 0);
    store_output(work,ffn);
    if (packet.next_squares) store_row_stats(work, addr<float>(packet.next_squares), kHcTmp);
    trace.end(start, kStageHcConsumerExec, layer, 2 * ffn);
    if (__builtin_expect(packet.tap != 0, 0)) capture_tap(packet.tap, column, first);

    start = trace.begin();
    // Only MTE2 reads the statistics. The dependent MTE2 -> V -> MTE3
    // chain completes before the final #10 or local mk1::InputRmsReady release.
    if (front) wait_flag_dev(PIPE_MTE2,DenseRms);
    else wait_flag_dev(PIPE_MTE2,feed::RmsOther);
    if (ffn) trace.end(start, kStageHcAsyncCarry, layer, 1);
    else trace.end(start, kStageHcInputWait, layer, 2);
    start = trace.begin();
    mesh_prenorm::resident::StatisticsTile<1,1> sums;
    TASSIGN(sums,Work::Statistics);
    mesh_prenorm::resident::RowGM<float,64> stats(panel.rms.squares+64*first);
    TLOAD(sums,stats);
    trace.end(start,kStageHcDenseRms,layer,ffn);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (!ffn) {
        publish_gate_row(work,lane,layer,trace,start);
        static_assert(Work::Scratch + Work::Layout::Payload + 768 <= 64*1024);
        static_assert(Work::Scratch + Work::Layout::Scales + 256 <= 64*1024);
        trace.h0_payload = Work::Scratch + Work::Layout::Payload;
        trace.h0_scales = Work::Scratch + Work::Layout::Scales;
        trace.end(start, kStageHcConsumerExec, layer, 1);
    } else {
        publish_row(work,(kSourceNextMask >> layer)&1u,streamed);
        trace.end(start, kStageHcAsyncCarry, layer, 2);
        const auto drain = trace.begin();
        // Both L1 readers and the next local UB writers must follow
        // the last MTE3 read. Keep S free to enter the next layer.
        set_intra_block(PIPE_MTE3,mk1::InputRmsReady);
        set_flag(PIPE_MTE3,PIPE_MTE2,EVENT_ID6);
        set_flag(PIPE_MTE3,PIPE_V,EVENT_ID6);
        wait_flag(PIPE_MTE3,PIPE_MTE2,EVENT_ID6);
        wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID6);
        trace.end(drain, kStageT8QaInput, layer);
    }
    if (front) wait_flag_dev(PIPE_MTE3,feed::RmsOther);
    else wait_flag_dev(PIPE_MTE3,DenseRms);
    return true;
}

namespace cached_coeff {
#define get_block_idx(args) get_block_idx()
#define get_block_num(args) dsv41_k7::kStepRows
#define DSPARK_RESIDENT_HC_CACHED_PANELS dsv41_k7::runtime::kOneHopSquareParts
#define DSPARK_RESIDENT_HC_SQUARE_PADDING dsv41_k7::runtime::kOneHopSquarePadding
#define kernel_entry onehop_coeff_entry
#include "kernels/hc_sinkhorn.cpp"
#undef kernel_entry
#undef DSPARK_RESIDENT_HC_CACHED_PANELS
#undef DSPARK_RESIDENT_HC_SQUARE_PADDING
#undef get_block_num
#undef get_block_idx
}
#endif
} // namespace
