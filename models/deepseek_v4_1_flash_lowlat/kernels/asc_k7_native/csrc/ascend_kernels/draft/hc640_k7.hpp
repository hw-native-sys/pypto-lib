// Copyright (c) PyPTO Contributors.
// Draft HC640. The peer quorum authorizes only consumption of this epoch.
// In the packed pipeline V0 separately grants each Cube its actual operand.
// H0 Gate and HC read BF16/residual before the input is converted to MX.
// H1 HC needs only the new residual. L2 H1 supplies the final BF16 head.
#pragma once

#include <dsv41_k7/draft_if.hpp>
#include <dsv41_k7/moe_draft_local_contract.hpp>
#include <dsv41_k7/hc_scale.hpp>
#include <dsv41_k7/moe_if.hpp>
#include "target_stage_bindings.hpp"
#include "kernels/mk1_front_syncall.hpp"

namespace dsv41_k7::draft::hc640 {

using LocalContract = dsv41_k7::DraftTailContract;

inline constexpr int ConsumerReady = LocalContract::Intra::kConsumerReady;
inline constexpr int DenseSquares = LocalContract::Ffts::k0;
inline constexpr int EarlyRows = LocalContract::Ffts::k6;
inline constexpr int PackedRows = LocalContract::Ffts::k3;
inline constexpr int OperandReady = LocalContract::Intra::kOperandReady;

__aicore__ inline int gate_slot(int cluster)
{
    if (cluster < 4) return cluster;
    if (cluster >= 14 && cluster < 26) return cluster - 10;
    return -1;
}
inline constexpr int AttnWireReady = LocalContract::Intra::kAttnWireReady;
inline constexpr int MoeWireReady = LocalContract::Intra::kMoeWireReady;

__aicore__ inline void publish_attn_wire(int cluster)
{
#if defined(__DAV_CUBE__)
    ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0x0, pto::SYNC_AIC_FLAG));
    if (cluster < kTpWorldSize) {
        wait_flag_dev(PIPE_S, pto::SYNC_AIC_FLAG);
        dsb(DSB_DDR);
        set_intra_block(PIPE_S, AttnWireReady);
        set_intra_block(PIPE_S, AttnWireReady + 16);
    } else {
        wait_flag_dev(PIPE_FIX, pto::SYNC_AIC_FLAG);
        set_intra_block(PIPE_FIX, AttnWireReady);
        set_intra_block(PIPE_FIX, AttnWireReady + 16);
    }
#else
    (void)cluster;
#endif
}

__aicore__ inline void publish_moe_wire()
{
#if defined(__DAV_VEC__)
    pto::PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
    dsb(DSB_DDR);
    ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, MoeWireReady));
#endif
}

__aicore__ inline __gm__ bfloat16_t* wire(uint64_t packet, uint32_t epoch)
{
    auto* post = dsv41::aux::pointer<int64_t>(packet);
    const auto bank = post[16] == 1 ? 0 : draft_hc_bank(epoch);
    return resident::mesh_data<bfloat16_t>(post, 1) + bank * kStepRows * kHiddenSize;
}

struct Trace {
    runtime::TargetTrace* trace;
    int phase;

    __aicore__ inline uint64_t begin() const {
#if DSV41_PROFILE_MODE == 1
        if (trace) return trace->begin();
#endif
        return 0;
    }
    __aicore__ inline void end(uint64_t start, ProfStageId stage) const {
#if DSV41_PROFILE_MODE == 1
        if (trace) trace->end(start, stage, phase / 2, phase & 1);
#endif
    }
};

#if defined(__DAV_VEC__)
using namespace pto;
constexpr uint32_t Failed = 1u << 31;

struct PeerMemory {
    const __gm__ uint64_t* base;
    int rank;

    template <typename T>
    __aicore__ inline __gm__ T* at(__gm__ T* local, int peer) const
    {
        return reinterpret_cast<__gm__ T*>(reinterpret_cast<uint64_t>(local) + base[peer] - base[rank]);
    }
};

__aicore__ __attribute__((noinline)) bool wait_one_tag(
    __gm__ DraftHc640Tag* tag, __gm__ uint32_t* fault, uint32_t epoch)
{
    auto* flag = reinterpret_cast<__gm__ uint32_t*>(&tag->generation_fault);
    const auto deadline = get_sys_cnt() + dsv41::aux::MeshTimeoutTicks;
    for (unsigned polls = 64;;) {
        const auto observed = static_cast<uint32_t>(__builtin_cce_ld_dev(flag, 0));
        if (observed == epoch) return true;
        if ((observed & ~Failed) > epoch || observed == (epoch | Failed)) return false;
        if (--polls == 0) {
            if (get_sys_cnt() >= deadline || __builtin_cce_ld_dev(fault, 0)) return false;
            polls = 64;
        }
    }
}

using Row640Work = dsv41::mesh_ub::FusedPanelWork<640, 1, true, true, 0, 0, true, 8>;
using Row640Sum = dsv41::mesh_prenorm::resident::RmsRow<float, 640>;
constexpr int kDraftRmsTmp = Row640Work::End;         // 64 B (2 x 32B groups)
constexpr int kDraftHcTmp = kDraftRmsTmp + 64;        // 64 B (2 x 32B aligned groups)
static_assert(Row640Work::RemoteRowBytes == 8 * 1280);
static_assert(Row640Work::ResRowBytes == 4 * 640 * 4);
static_assert(kDraftHcTmp + 64 <= 64 * 1024);

__aicore__ inline void pull_stripe_640(
    __gm__ bfloat16_t* local, const PeerMemory& peers, int peer, int row, int col, int slot)
{
    constexpr auto hint = static_cast<uint8_t>(TLoadL2Hint::NotAllocKeep);
    constexpr int bytes = 640 * sizeof(uint16_t);
    auto* source = reinterpret_cast<__gm__ uint16_t*>(peers.at(local + row * kHiddenSize + col, peer));
    auto* target = reinterpret_cast<__ubuf__ uint16_t*>(
        static_cast<uintptr_t>(Row640Work::RemoteOff + slot * bytes));
    pto_copy_gm_to_ubuf_align_v2(target, source, 0, 1, bytes, 0, 0, false, hint, 0, 0);
}

// Arrival-order partial FP32 wire fold (overlapped with peer gate and bulk pulls 4..7).
template <bool First>
__tf__ __aicore__ void accumulate640_draft(
    Row640Work::RemoteRow::TileDType __in__ src,
    Row640Sum::TileDType sum, bool paired)
{
    auto* wire_p = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(src);
    auto* acc = (__ubuf__ float*)__cce_get_tile_ptr(sum);
    __VEC_SCOPE__ {
        const auto all = pset_b32(PAT_ALL);
        if constexpr (!First) mem_bar(VST_VLD);
        for (uint16_t col = 0; col < 640; col += 64) {
            RegTensor<float> value, next;
            RegTensor<bfloat16_t> bf;
            if constexpr (First) {
                vlds(bf, wire_p, col, UNPK_B16);
                vcvt(value, bf, all, PART_EVEN);
            } else {
                vlds(value, acc, col, NORM);
            }
            if (paired == First) {
                vlds(bf, wire_p, 640 + col, UNPK_B16);
                vcvt(next, bf, all, PART_EVEN);
                vadd(value, value, next, all, MODE_ZEROING);
            }
            if constexpr (!First) {
                #pragma unroll
                for (uint16_t slot = 2; slot < 4; ++slot) {
                    vlds(bf, wire_p, slot * 640 + col, UNPK_B16);
                    vcvt(next, bf, all, PART_EVEN);
                    vadd(value, value, next, all, MODE_ZEROING);
                }
            }
            vsts(value, acc, col, NORM_B32, all);
        }
    }
}

template <bool First>
__aicore__ inline void fold_arrivals_draft(bool paired)
{
    Row640Work::RemoteRow wire_r(8);
    Row640Sum sum;
    TASSIGN(wire_r, Row640Work::RemoteOff);
    TASSIGN(sum, Row640Work::Contracted);
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(LocalContract::Events::k0));
    wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(LocalContract::Events::k0));
    accumulate640_draft<First>(wire_r.data(), sum.data(), paired);
}

// UB in this range previously carried a window tile or W2 results.
// Every role enters here after the producer's last V read and MTE3
// drain. No later reader may reclaim the region until finish640_draft.
constexpr int ProductUb = 112 * 1024;
using Products = Tile<TileType::Vec, float, 16, 640>;
static_assert(ProductUb >= kDraftHcTmp + 64 && ProductUb + 16 * 640 * 4 <= 176 * 1024);

__tf__ __aicore__ inline void local_products(
    Row640Work::ResRow::TileDType __in__ residual, dsv41::comm::Mix::TileDType __in__ mix,
    Products::TileDType __out__ products)
{
    auto* x = (__ubuf__ float*)__cce_get_tile_ptr(residual);
    auto* c = (__ubuf__ float*)__cce_get_tile_ptr(mix);
    auto* y = (__ubuf__ float*)__cce_get_tile_ptr(products);
    __VEC_SCOPE__ {
        const auto all = pset_b32(PAT_ALL);
        for (uint16_t source = 0; source < 4; ++source) {
            RegTensor<float> weight[4];
#pragma unroll
            for (uint16_t target = 0; target < 4; ++target)
                vlds(weight[target], c, source * 4 + target, BRC_B32);
            for (uint16_t col = 0; col < 640; col += 64) {
                RegTensor<float> value, product;
                vlds(value, x, source * 640 + col, NORM);
#pragma unroll
                for (uint16_t target = 0; target < 4; ++target) {
                    vmul(product, value, weight[target], all, MODE_ZEROING);
                    vsts(product, y, (source * 4 + target) * 640 + col, NORM_B32, all);
                }
            }
        }
    }
}

// Complete slots 4..7 FP32 post + single BF16 round + 4-stream residual + 2-group RMS/HC partials.
__tf__ __aicore__ inline void finish640_draft(
    Row640Work::RemoteRow::TileDType __in__ src,
    Products::TileDType __in__ products,
    Row640Work::ResRow::TileDType __out__ result,
    dsv41::comm::PostCoeff::TileDType __in__ post,
    dsv41::comm::PostCoeff::TileDType __in__ prior,
    Row640Sum::TileDType sum)
{
    auto* wire_p = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(src);
    auto* terms = (__ubuf__ float*)__cce_get_tile_ptr(products);
    auto* y = (__ubuf__ float*)__cce_get_tile_ptr(result);
    auto* acc = (__ubuf__ float*)__cce_get_tile_ptr(sum);
    auto* p = (__ubuf__ float*)__cce_get_tile_ptr(post);
    auto* pre = (__ubuf__ float*)__cce_get_tile_ptr(prior);
    auto* rms = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(kDraftRmsTmp));
    auto* hc = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(kDraftHcTmp));
    __VEC_SCOPE__ {
        const auto all = pset_b32(PAT_ALL);
        const auto one = pset_b32(PAT_VL1);
        mem_bar(VST_VLD);
        RegTensor<float> zero;
        vbr(zero, 0.0f);
        for (uint16_t group = 0; group < 2; ++group) {
            RegTensor<float> squares, hc_sum;
            vbr(squares, 0.0f);
            vbr(hc_sum, 0.0f);
            for (uint16_t part = 0; part < 5; ++part) {
                const int col = group * 320 + part * 64;
                RegTensor<float> v, next, coeff, prod, out, left, right;
                RegTensor<bfloat16_t> bf;
                vlds(v, acc, col, NORM);
                #pragma unroll
                for (uint16_t slot = 4; slot < 8; ++slot) {
                    vlds(bf, wire_p, slot * 640 + col, UNPK_B16);
                    vcvt(next, bf, all, PART_EVEN);
                    vadd(v, v, next, all, MODE_ZEROING);
                }
                vcvt(bf, v, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(v, bf, all, PART_EVEN);
                #pragma unroll
                for (uint16_t s = 0; s < 4; ++s) {
                    vlds(coeff, p, s, BRC_B32);
                    vmul(out, v, coeff, all, MODE_ZEROING);
                    // Keep each add in the exact wire, 0, 1, 2, 3 order.
#pragma unroll
                    for (uint16_t source = 0; source < 4; ++source) {
                        vlds(prod, terms, (source * 4 + s) * 640 + col, NORM);
                        vadd(out, out, prod, all, MODE_ZEROING);
                    }
                    vsts(out, y, s * 640 + col, NORM_B32, all);
                    vmula(hc_sum, out, out, all, MODE_ZEROING);
                    vlds(coeff, pre, s, BRC_B32);
                    vmul(prod, out, coeff, all, MODE_ZEROING);
                    if (s == 0) left = prod;
                    else if (s == 1) vadd(left, left, prod, all, MODE_ZEROING);
                    else if (s == 2) right = prod;
                    else vadd(right, right, prod, all, MODE_ZEROING);
                }
                vadd(left, left, right, all, MODE_ZEROING);
                vsts(left, acc, col, NORM_B32, all);
                vmul(left, left, left, all, MODE_ZEROING);
                vadd(squares, squares, left, all, MODE_ZEROING);
                if (part < 3) {
                    vcadd(squares, squares, all, MODE_ZEROING);
                    vsts(squares, rms + group * 4 + part, 0, ONEPT_B32, one);
                    vbr(squares, 0.0f);
                }
            }
            vcadd(squares, squares, all, MODE_ZEROING);
            vsts(squares, rms + group * 4 + 3, 0, ONEPT_B32, one);
            vcadd(hc_sum, hc_sum, all, MODE_ZEROING);
            vsel(hc_sum, hc_sum, zero, one);
            vsts(hc_sum, hc + group * 8, 0, NORM_B32, pset_b32(PAT_VL8));
        }
    }
}

__aicore__ __attribute__((noinline)) void consume_fast(
    const Row640Work& work, __gm__ bfloat16_t* local, const PeerMemory& peers,
    __gm__ DraftHc640Tag* flags, __gm__ uint32_t* fault, uint32_t epoch, int worker,
    Trace trace, uint64_t next_moe, bool next_attention, uint64_t fused_markov,
    int cluster, int role, bool pipeline, bool routed, bool posts_notice, bool packed_attention)
{
    using namespace dsv41::mesh_prenorm::resident;
    using Layout = Row640Work::Layout;
    const bool rms_fp8 = work.panel.rms.payload != nullptr;
    const bool rms_bf_only = (!rms_fp8 && work.panel.rms.normalized != nullptr);
    const bool has_rms = rms_fp8 || rms_bf_only;
    const int row = work.first;
    const int stripe = work.worker;
    const bool early = next_moe || next_attention;
    const bool active_row = (row < kSpecDraftTokens);
    const bool is_observer = worker < kTpWorldSize - 1;
    const int first_peer = peers.rank ^ (is_observer ? (worker + 1) : 0);

    // 7-poller arrival-order peer gate + early local/observed pull & fold overlapped with #14!
    // Dead padding row 7 (always role==2, never observer/poster) skips all remote pulls & compute!
    const auto gate_start = trace.begin();
    bool peer_ok = true;
    if (is_observer) {
        if (!wait_one_tag(&flags[first_peer], fault, epoch)) {
            __builtin_cce_st_dev(0x40u, fault, 0);
            peer_ok = false;
        }
    }
    ffts_cross_core_sync(PIPE_V, pto::getFFTSMsg(0x0, pto::SYNC_AIV_ONLY_ALL));
    Products terms;
    TASSIGN(terms, ProductUb);
    if (active_row) {
        const auto begin = trace.begin();
        Row640Work::ResRow residual;
        dsv41::comm::Mix mix;
        TASSIGN(residual, Row640Work::ResidualOff);
        TASSIGN(mix, Row640Work::MixOff);
        wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(LocalContract::Events::k3));
        local_products(residual.data(), mix.data(), terms.data());
        trace.end(begin, kStageDraftLocalProduct);
    }
    if (is_observer) {
        dsb(DSB_DDR);
        if (peer_ok) pull_stripe_640(local, peers, first_peer, row, work.column, 0);
        if (!posts_notice) {
            if (routed) wait_flag_dev(PIPE_MTE2, MoeWireReady);
            else if (pipeline) wait_intra_block(PIPE_MTE2, AttnWireReady);
        }
        if (peer_ok) {
            pull_stripe_640(local, peers, peers.rank, row, work.column, 1);
            fold_arrivals_draft<true>(true);
        }
    } else {
        if (!posts_notice) {
            if (routed) wait_flag_dev(PIPE_MTE2, MoeWireReady);
            else if (pipeline) wait_intra_block(PIPE_MTE2, AttnWireReady);
        }
        if (active_row) {
            pull_stripe_640(local, peers, peers.rank, row, work.column, 0);
            fold_arrivals_draft<true>(false);
        }
    }
    wait_flag_dev(PIPE_S, pto::SYNC_AIV_ONLY_ALL);
    dsb(DSB_DDR);
    trace.end(gate_start, kStageDraftPipelineGate);

    const bool ready = __builtin_cce_ld_dev(fault, 0) == 0;
    if (worker == 0) {
        constexpr uint32_t All8Order = (0u << 0) | (1u << 3) | (2u << 6) | (3u << 9) |
                                       (4u << 12) | (5u << 15) | (6u << 18) | (7u << 21);
        const uint32_t word = ready ? ((1u << 30) | (uint32_t{kTpWorldSize} << 24) | All8Order) : Failed;
        __builtin_cce_st_dev((uint64_t{epoch} << 32) | word, &flags[0].arrival_release, 0);
        __builtin_cce_st_dev(uint64_t{0}, &flags[1].arrival_release, 0);
    }

    // Release descriptor and weight work after the common fault decision.
    // Data readers have a separate acquire on their MTE2 queues.
    if (early && role == 1) set_intra_block(PIPE_S, ConsumerReady);

    const auto pull_start = trace.begin();
    if (ready && active_row) {
        const unsigned exchange = is_observer ? static_cast<unsigned>(worker + 1) : 0u;
        if (!exchange) pull_stripe_640(local, peers, first_peer ^ 1, row, work.column, 1);
        #pragma unroll
        for (unsigned step = 2; step < 4; ++step)
            pull_stripe_640(local, peers, first_peer ^ static_cast<int>(step == exchange ? 1u : step),
                            row, work.column, static_cast<int>(step));
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(LocalContract::Events::k0));
        // The coefficients were issued with the residual before the peer gate.
        #pragma unroll
        for (unsigned step = 4; step < kTpWorldSize; ++step)
            pull_stripe_640(local, peers, first_peer ^ static_cast<int>(step == exchange ? 1u : step),
                            row, work.column, static_cast<int>(step));
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(LocalContract::Events::k1));
        wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(LocalContract::Events::k0));
        {
            Row640Work::RemoteRow wire_r(8);
            Row640Sum sum;
            TASSIGN(wire_r, Row640Work::RemoteOff);
            TASSIGN(sum, Row640Work::Contracted);
            accumulate640_draft<false>(wire_r.data(), sum.data(), exchange != 0);
        }
        wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(LocalContract::Events::k1));
    }
    trace.end(pull_start, kStageDraftOneHopPull);

    if (!ready) {
        if (!early && role == 1) set_intra_block(PIPE_S, ConsumerReady);
        return;
    }

    const auto post_start = trace.begin();
    // 1. Finish slots 4..7 FP32 post + single BF16 round + 4-stream residual + RMS/HC partials.
    if (active_row) {
        dsv41::comm::PostCoeff p, pre;
        Row640Work::ResRow y;
        Row640Work::RemoteRow wire_r(8);
        Row640Sum sum;
        TASSIGN(p, Row640Work::PostOff);
        TASSIGN(pre, Row640Work::PreOff);

        TASSIGN(y, Row640Work::Result);
        TASSIGN(wire_r, Row640Work::RemoteOff);
        TASSIGN(sum, Row640Work::Contracted);
        finish640_draft(wire_r.data(), terms.data(), y.data(), p.data(), pre.data(), sum.data());
        set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(LocalContract::Events::k0));
        wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(LocalContract::Events::k0));
    }

    if (!has_rms) {
        if (active_row) work.store_residual();
        PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
        dsb(DSB_DDR);
        SYNCALL<SyncCoreType::AIVOnly>();
        if (role == 1) set_intra_block(PIPE_S, ConsumerReady);
        return;
    }

    // Exactly the former 2 x 4 words, in the order of the padded gather.
    // The future HC statistics below have an independent lifetime and layout.
    if (active_row) {
        pto_copy_ubuf_to_gm_align_v2(
            reinterpret_cast<__gm__ uint8_t*>(work.panel.rms.squares + row * 64 + stripe * 8),
            reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(kDraftRmsTmp)),
            0, 1, 32, 0, 0, 0);
    }
    ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0, DenseSquares));
    if (active_row) {
        work.store_residual();
        if (work.panel.next_squares) {
            pto_copy_ubuf_to_gm_align_v2(
                reinterpret_cast<__gm__ uint8_t*>(work.panel.next_squares + row * 64 + stripe * 8),
                reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(kDraftHcTmp)),
                0, 2, 16, 0, 16, 32);
        }
    }
    const bool carried = next_attention && packed_attention;
    const bool hc_reader = (cluster & 7) == 7;
    if (carried) {
        // The four HC Cubes do not read QA payload or exponents.
        ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0, EarlyRows));
        wait_flag_dev(PIPE_MTE3, EarlyRows);
        if (role == 1 && hc_reader) set_intra_block(PIPE_MTE3, OperandReady);
    }
    wait_flag_dev(PIPE_MTE2, DenseSquares);

    // 3. Load row RMS statistics and normalize 640 columns in UB (rows 0..6 only!).
    const auto& rms = work.panel.rms;
    const int offset = row * kHiddenSize + work.column;
    if (active_row) {
        StatisticsTile<1, 1> stats;
        TASSIGN(stats, Row640Work::Statistics);
        RowGM<float, 64> source(rms.squares + row * 64);
        TLOAD(stats, source);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(LocalContract::Events::k0));
        wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(LocalContract::Events::k0));
    }

    RmsRow<bfloat16_t, 640> gain, norm;
    Row640Sum z;
    StatisticsTile<1, 1> partial;
    RmsRow<dsv41::F, 640> payload;
    ScalePanel<640> codes;
    TASSIGN(gain, Row640Work::Scratch);
    TASSIGN(z, Row640Work::Contracted);
    TASSIGN(partial, Row640Work::Statistics);
    TASSIGN(norm, Row640Work::Scratch + Layout::Norm);
    TASSIGN(payload, Row640Work::Scratch + Layout::Payload);
    TASSIGN(codes, Row640Work::Scratch + Layout::Scales);

    if (rms_bf_only) {
        // FUSED L2 H1 -> Draft LM Head! Residual ALREADY committed above!
        if (active_row) {
            normalize_rows<640, 1, true, false, 1, false>(
                gain.data(), z.data(), partial.data(), norm.data(), payload.data(), codes.data(),
                rms.active, rms.epsilon, 1, row);
            set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(LocalContract::Events::k0));
            wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(LocalContract::Events::k0));
            if (row < static_cast<int>(rms.active)) {
                RowGM<bfloat16_t, 640> dst(rms.normalized + offset);
                TSTORE(dst, norm);
            }
        }
        ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, pto::SYNC_AIV_ONLY_ALL));
        trace.end(post_start, kStageDraftDensePost);
        wait_flag_dev(PIPE_S, pto::SYNC_AIV_ONLY_ALL);
        dsb(DSB_DDR);
        if (role == 1) set_intra_block(PIPE_S, ConsumerReady);

        // Only c0 AIV1 overlaps markov_embed(0) with Draft LM Head Tile 0!
        if (cluster == 0 && role == 2 && fused_markov) {
            dsv41::aux::markov_embed(
                *reinterpret_cast<const __gm__ dsv41::aux::MarkovPacket<kSpecDraftTokens>*>(fused_markov), 0);
            PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
            dsb(DSB_DDR);
        }
        return;
    }

    if (next_moe) {
        if (active_row) {
            normalize_rows<640, 1, true, false, 1, true>(
                gain.data(), z.data(), partial.data(), norm.data(), payload.data(), codes.data(),
                rms.active, rms.epsilon, 1, row);
            set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(LocalContract::Events::k0));
            wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(LocalContract::Events::k0));
            RowGM<bfloat16_t, 640> bf_dst(rms.normalized + offset);
            TSTORE(bf_dst, norm);
        }
        ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0, EarlyRows));
        wait_flag_dev(PIPE_MTE3, EarlyRows);
        if (role == 1 && (gate_slot(cluster) >= 0 || cluster >= 28))
            set_intra_block(PIPE_MTE3, OperandReady);
    }
    trace.end(post_start, kStageDraftDensePost);
    const auto pack_start = trace.begin();
    if (active_row) {
        // Both consumers of the H0 BF16 row are read-only. PackOnly
        // consumes the rounded value and the original VST -> VLD edge.
        if (next_moe) {
            normalize_rows<640, 1, false, true, 1, true>(
                gain.data(), z.data(), partial.data(), norm.data(), payload.data(), codes.data(),
                rms.active, rms.epsilon, 1, row);
        } else {
            normalize_rows<640, 1, false, false, 1, true>(
                gain.data(), z.data(), partial.data(), norm.data(), payload.data(), codes.data(),
                rms.active, rms.epsilon, 1, row);
        }
        set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(LocalContract::Events::k0));
        wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(LocalContract::Events::k0));
        RowGM<dsv41::F, 640> fp_dst(rms.payload + offset);
        TSTORE(fp_dst, payload);
        pto_copy_ubuf_to_gm_align_v2(
            rms.scales + stripe * hc_scale::Step + row * hc_scale::Pitch,
            reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(Row640Work::Scratch + Layout::Scales)),
            0, 1, 640 / 32, 0, 0, 0);
    }
    if (next_moe || carried) {
        ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0, PackedRows));
        wait_flag_dev(PIPE_MTE3, PackedRows);
        const bool needs_pack = next_moe ? (cluster >= 4 && cluster < 14) : !hc_reader;
        if (role == 1 && needs_pack) set_intra_block(PIPE_MTE3, OperandReady);
        // In particular V1 c0..6 may immediately read the entire FP8 row.
        // No writer of these UB ranges may overtake the initial stores.
        set_flag(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(LocalContract::Events::k6));
        set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(LocalContract::Events::k6));
        wait_flag(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(LocalContract::Events::k6));
        wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(LocalContract::Events::k6));
        trace.end(pack_start, kStageDraftMxGrant);
        return;
    }
    PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
    dsb(DSB_DDR);
    set_intra_block(PIPE_S, mk1::InputRmsReady);
}

__aicore__ inline void consume(const __gm__ runtime::DraftCollectiveBinding& binding,
    int cluster, int role, uint32_t epoch, uint64_t fault, Trace trace)
{
    using dsv41::data;
    using dsv41::aux::pointer;
    const auto& mesh = binding.layout;
    auto* post = pointer<int64_t>(mesh.post);
    auto* send = pointer<int64_t>(mesh.send);
    const int rank = post[11];
    const PeerMemory peers{pointer<uint64_t>(send[10]) + 2, rank};
    auto* local = wire(mesh.post, epoch);
    const bool pipeline = post[16] == 1;
    auto* flags = pointer<DraftHc640Tag>(binding.streamed) +
        (pipeline ? 0 : draft_hc_bank(epoch) * kTpWorldSize);
    auto* fault_word = pointer<uint32_t>(fault);

    dsv41::mesh_prenorm::resident::ResidentRms rms{};
    uint64_t fused_markov = 0;
    if (mesh.normalize) {
        auto* norm = pointer<int64_t>(mesh.normalize);
        const bool bf_only = (norm[5] == 0);
        if (bf_only) {
            rms = {resident::mesh_data<float>(post, 10), data<bfloat16_t>(norm, 2),
                   data<bfloat16_t>(norm, 4), nullptr, nullptr, static_cast<uint16_t>(norm[7]), kRmsNormEps};
        } else {
            const auto active = static_cast<uint16_t>(
                __builtin_cce_ld_dev(reinterpret_cast<__gm__ uint32_t*>(norm[13]), 0));
            rms = {resident::mesh_data<float>(post, 10),
                   reinterpret_cast<__gm__ bfloat16_t*>(norm[12]), reinterpret_cast<__gm__ bfloat16_t*>(norm[14]),
                   reinterpret_cast<__gm__ dsv41::F*>(norm[15]), reinterpret_cast<__gm__ uint8_t*>(norm[16]),
                   active, kRmsNormEps};
        }
        if (bf_only) fused_markov = static_cast<uint64_t>(norm[11]);
    }
    const int worker = 2 * cluster + role - 1;
    const int stripe = worker / kStepRows;
    const int row = worker % kStepRows;
    const bool defer_residual = mesh.normalize != 0;
    const dsv41::mesh_ub::MeshPanel panel{nullptr, nullptr, resident::mesh_data<float>(post, 3),
        resident::mesh_data<float>(post, 8), resident::mesh_data<float>(post, 4),
        resident::mesh_data<float>(post, 5), resident::mesh_data<float>(post, 7),
        pointer<float>(mesh.squares), rms, rank, kTpWorldSize, 0, defer_residual};
    const Row640Work work{panel, stripe * 640, stripe, 1, row, kStepRows, row == kStepRows - 1};
    // Issue local gain + residual MTE2 loads immediately (rows 0..6 only,
    // 100% overlapped with OB/MoE wire release & PeerGate!).
    if (row < kSpecDraftTokens) {
        if (rms.gamma) dsv41::mesh_prenorm::resident::load_gain<640>(rms, work.column, Row640Work::Scratch);
        work.load_residual();
        work.load_coefficients();
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(LocalContract::Events::k3));
    }

    const bool routed = pipeline && (trace.phase & 1);
    const bool posts_notice = role == 1 && cluster < kTpWorldSize;
    if (posts_notice) {
        if (routed) wait_flag_dev(PIPE_S, MoeWireReady);
        else if (pipeline) wait_intra_block(PIPE_S, AttnWireReady);
        dsb(DSB_DDR);
        auto* destination = peers.at(&flags[rank], cluster);
        const auto status = __builtin_cce_ld_dev(fault_word, 0) ? epoch | Failed : epoch;
        __builtin_cce_st_dev(status, reinterpret_cast<__gm__ uint32_t*>(&destination->generation_fault), 0);
        dsb(DSB_DDR);
    }

    const auto next_moe = binding.next_moe ?
        reinterpret_cast<__gm__ const DraftMoeBinding*>(binding.next_moe)->grouped_tp8 : uint64_t{0};
    const bool next_attn = binding.next_attention != 0;
    consume_fast(work, local, peers, flags, fault_word, epoch, worker, trace,
                 next_moe, next_attn, fused_markov, cluster, role, pipeline, routed, posts_notice, binding.next_attention_packed != 0);
}
#endif

__aicore__ inline void retire(int, bool next_attention = false, uint64_t fault = 0)
{
#if defined(__DAV_CUBE__)
    wait_intra_block(PIPE_S, ConsumerReady);
    dsb(DSB_DDR);
    if (next_attention && (!fault || __builtin_cce_ld_dev(reinterpret_cast<__gm__ uint32_t*>(fault), 0) == 0)) {
        // Non-blocking PIPE_FIX forwarding of InputRmsReady (both AIVs) -> SYNC_AIC_FLAG,
        // consumed directly on PIPE_MTE2 inside next-layer DraftReuseMLA!
        wait_intra_block(PIPE_FIX, mk1::InputRmsReady);
        wait_intra_block(PIPE_FIX, mk1::InputRmsReady + 16);
        ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0x0, pto::SYNC_AIC_FLAG));
    }
#else
    (void)next_attention; (void)fault;
#endif
}

}  // namespace dsv41_k7::draft::hc640
