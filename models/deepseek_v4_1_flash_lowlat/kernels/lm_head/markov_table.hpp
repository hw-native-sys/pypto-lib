// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Resident seven-step Markov scan for the balanced Draft head.
#pragma once
#include "draft_layout.hpp"

namespace lowlat::draft::markov_table {
constexpr int LocalCols = head::Wide;
// Each product lands in a separate V0 slot. The LM tiles stay in
// their packed BF16 form and are widened only by the consuming scan.
constexpr int ProductsUb = 96 * 1024;
constexpr int ProductBytes = LocalCols * sizeof(float);
constexpr int TileReady = 10, RawBase = 57344, RawCols = 7 * 128;
static_assert(ProductsUb + kSpecDraftTokens * ProductBytes <= kAivUbUsableBytes);
static_assert(RawBase + 4 * RawCols * sizeof(BF) <= ProductsUb);
static_assert(PRODUCT_READY + kSpecDraftTokens <= TileReady && TileReady + head::Tiles <= 16);
// Each transition has one V1 writer and one Cube quorum. All Cubes
// acquire the same aligned word after the writer's local FIX receipt.
constexpr int DecisionOwner = TP - 1;
constexpr int FeedbackReady = 14, FeedbackBase = 1;
constexpr int Transitions = kSpecDraftTokens - 1;
static_assert(Transitions == 6 && FeedbackBase + Transitions <= 8);
static_assert(FeedbackReady >= TileReady + head::Tiles && FeedbackReady < mega_sync::AIV1_OFFSET);

// Reuse the upper half of the collapsed buffer after the head handoff.
__aicore__ inline __gm__ Scratch* draft_scratch(Args args)
{
    static_assert(2 * sizeof(Scratch) <= sizeof(lm_head_impl::Workspace::collapsed));
    auto* ws = reinterpret_cast<__gm__ lm_head_impl::Workspace*>(workspace(args));
    return reinterpret_cast<__gm__ Scratch*>(ws->collapsed + 8 * kHiddenSize);
}

static_assert(__builtin_offsetof(Scratch, selected) % 64 == 0 && sizeof(Candidate) == 512);
__aicore__ inline __gm__ uint64_t* feedback(__gm__ Scratch* scratch, int step) {
    return reinterpret_cast<__gm__ uint64_t*>(&scratch->selected[step]);
}

constexpr int FirstReady = 1;
static_assert(FirstReady < PRODUCT_READY);

#ifdef __DAV_VEC__
constexpr int KeyStride = SLOT_BYTES / sizeof(uint64_t);
constexpr int StepStride = TP * KeyStride;
static_assert(DecisionOwner + kSpecDraftTokens < 25);
using WinnerTile = Tile<TileType::Vec, uint32_t, 1, 8>;
using Logits = Tile<TileType::Vec, BF, 1, 4 * RawCols>;
using HalfTile = Tile<TileType::Vec, float, 1, 256>;
using Partial = Tile<TileType::Vec, uint32_t, 1, 128>;
constexpr int PartialsUb = 112 * 1024;
static_assert(ProductsUb + kSpecDraftTokens * ProductBytes <= PartialsUb);
static_assert(PartialsUb + 512 <= kAivUbUsableBytes);

// The lower half can reduce while the upper half is still on Cube.
// Keep one winner per FP32 lane until the second two LM tiles arrive.
template <bool Upper, bool Narrow>
__tf__ __aicore__ inline void scan_half_vf(
    HalfTile::TileDType __in__ bias_arg, Logits::TileDType __in__ logits_arg,
    Partial::TileDType partial_arg, WinnerTile::TileDType __out__ result_arg,
    uint32_t first, uint16_t step)
{
    auto* b = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(bias_arg));
    auto* x = reinterpret_cast<__ubuf__ BF*>(__cce_get_tile_ptr(logits_arg));
    auto* mid = reinterpret_cast<__ubuf__ uint32_t*>(__cce_get_tile_ptr(partial_arg));
    auto* output = reinterpret_cast<__ubuf__ uint32_t*>(__cce_get_tile_ptr(result_arg));
    __VEC_SCOPE__ {
        const auto full = pset_b32(PAT_ALL), tail = pset_b32(PAT_VL32);
        constexpr int offset = Upper ? 2 * RawCols : 0;
        vector_f32 best;
        vector_s32 ids, run;
        vci(run, static_cast<int32_t>(first + (Upper ? 256 : 0)), INC_ORDER);
        if constexpr (Upper) {
            mem_bar(VST_VLD);
            vlds((vector_u32&)best, mid, 0, NORM);
            vlds((vector_u32&)ids, mid, 64, NORM);
        }
#pragma unroll
        for (uint16_t col = 0; col < 256; col += 64) {
            const uint32_t width = Narrow && col >= 128 ? 96 : 128;
            const uint32_t index = offset + (col / 128) * RawCols + step * width + col % 128;
            vector_bf16 raw;
            vector_f32 bias, logit, value;
            vlds(raw, x, index, UNPK_B16);
            vlds(bias, b, col, NORM);
            vcvt(logit, raw, full, PART_EVEN);
            vadd(value, logit, bias, full, MODE_ZEROING);
            if (!Upper && col == 0) {
                best = value;
                ids = run;
            } else {
                MaskReg better;
                vcmp_gt(better, value, best, Narrow && col == 192 ? tail : full);
                vsel(best, value, best, better);
                vsel(ids, run, ids, better);
            }
            vadds(run, run, 64, full, MODE_ZEROING);
        }
        if constexpr (!Upper) {
            vsts((vector_u32&)best, mid, 0, NORM_B32, full);
            vsts((vector_u32&)ids, mid, 64, NORM_B32, full);
        } else {
            vector_s32 invalid, picked;
            vector_f32 peak;
            vbr(invalid, INT32_MAX);
            vcmax(peak, best, full);
            vdup(peak, peak, full, POS_LOWEST, MODE_ZEROING);
            MaskReg ties;
            vcmp_eq(ties, best, peak, full);
            vsel(ids, ids, invalid, ties);
            vcmin(picked, ids, full, MODE_ZEROING);
            const auto scalar = pset_b32(PAT_VL1);
            vsts((vector_u32&)picked, output, 0, ONEPT_B32, scalar);
            vsts((vector_u32&)peak, output + 1, 0, ONEPT_B32, scalar);
        }
    }
}

using SliceTile = Tile<TileType::Vec, float, 1, LocalCols>;

// The last seven clusters own 480 columns. Mask the final upper half-vector.
template <bool IsTail>
__tf__ __aicore__ inline void scan_slice_vf(
    SliceTile::TileDType __in__ bias_arg,
    Logits::TileDType __in__ logits_arg,
    WinnerTile::TileDType __out__ result_arg,
    uint32_t base_col, uint16_t step)
{
    auto* b = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(bias_arg));
    auto* x = reinterpret_cast<__ubuf__ BF*>(__cce_get_tile_ptr(logits_arg));
    auto* output = reinterpret_cast<__ubuf__ uint32_t*>(__cce_get_tile_ptr(result_arg));
    __VEC_SCOPE__ {
        const auto full = pset_b32(PAT_ALL);
        const auto tail = pset_b32(PAT_VL32);
        const auto scalar = pset_b32(PAT_VL1);
        constexpr uint16_t half = LocalCols / 2;
        RegTensor<float> best, upper, left, right, sum, left1, right1, sum1;
        RegTensor<int32_t> ids, ids1, run, run1;
        vci(run, static_cast<int32_t>(base_col), INC_ORDER);
        vci(run1, static_cast<int32_t>(base_col + half), INC_ORDER);
        vector_bf16 lo, hi;
        const uint32_t row = step * 128;
        vlds(left, b, 0, NORM);
        vlds(lo, x, row, UNPK_B16);
        vlds(left1, b, half, NORM);
        vlds(hi, x, 2 * RawCols + row, UNPK_B16);
        vcvt(right, lo, full, PART_EVEN);
        vcvt(right1, hi, full, PART_EVEN);
        vadd(best, left, right, full, MODE_ZEROING);
        vadd(upper, left1, right1, full, MODE_ZEROING);
        ids = run;
        ids1 = run1;
#pragma unroll
        for (uint16_t col = 64; col < half; col += 64) {
            vlds(left, b, col, NORM);
            vlds(left1, b, col + half, NORM);
            const uint32_t off = (col / 128) * RawCols + col % 128;
            const uint32_t upper_row = IsTail && col >= 128 ? step * 96 : row;
            vlds(lo, x, off + row, UNPK_B16);
            vlds(hi, x, 2 * RawCols + off + upper_row, UNPK_B16);
            vcvt(right, lo, full, PART_EVEN);
            vcvt(right1, hi, IsTail && col == half - 64 ? tail : full, PART_EVEN);
            vadd(sum, left, right, full, MODE_ZEROING);
            vadd(sum1, left1, right1, full, MODE_ZEROING);
            vadds(run, run, 64, full, MODE_ZEROING);
            vadds(run1, run1, 64, full, MODE_ZEROING);
            MaskReg improved, improved1;
            vcmp_gt(improved, sum, best, full);
            vcmp_gt(improved1, sum1, upper, IsTail && col == half - 64 ? tail : full);
            vsel(ids, run, ids, improved);
            vsel(ids1, run1, ids1, improved1);
            vsel(best, sum, best, improved);
            vsel(upper, sum1, upper, improved1);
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

// Only the anchor can overlap the first reduction with the last
// two LM tiles. Later steps consume both halves in a single VF.
__aicore__ inline void scan(__gm__ uint64_t* panels, int cluster, int first, int step)
{
    Logits logits;
    WinnerTile result;
    TASSIGN(logits, RawBase);
    TASSIGN(result, RESULT + step * 32);
    if (!step) {
        HalfTile lower, upper;
        Partial mid;
        TASSIGN(lower, ProductsUb);
        TASSIGN(upper, ProductsUb + 1024);
        TASSIGN(mid, PartialsUb);
        wait_intra_block(PIPE_V, TileReady);
        wait_intra_block(PIPE_V, TileReady + 1);
        wait_intra_block(PIPE_V, FirstReady);
        scan_half_vf<false, false>(lower.data(), logits.data(), mid.data(), result.data(), first, 0);
        wait_intra_block(PIPE_V, TileReady + 2);
        wait_intra_block(PIPE_V, TileReady + 3);
        wait_intra_block(PIPE_V, PRODUCT_READY);
        if (cluster < head::FullOwners)
            scan_half_vf<true, false>(upper.data(), logits.data(), mid.data(), result.data(), first, 0);
        else
            scan_half_vf<true, true>(upper.data(), logits.data(), mid.data(), result.data(), first, 0);
    } else {
        SliceTile bias;
        TASSIGN(bias, ProductsUb + step * ProductBytes);
        wait_intra_block(PIPE_V, PRODUCT_READY + step);
        if (cluster < head::FullOwners)
            scan_slice_vf<false>(bias.data(), logits.data(), result.data(), first, step);
        else
            scan_slice_vf<true>(bias.data(), logits.data(), result.data(), first, step);
    }
    const auto event = static_cast<event_t>(step);
    PtoSetWaitFlag<PIPE_V, PIPE_MTE3>(event, event);
    pto_copy_ubuf_to_gm_align_v2(reinterpret_cast<__gm__ uint8_t*>(panels + cluster),
                                 reinterpret_cast<__ubuf__ uint8_t*>(result.data()), 0, 1, 8, 0, 0, 0);
}

// Each step has a single V1 publisher. The local copy uses the
// same atomic tagged key as each of the seven remote contributions.
__aicore__ inline void publish_row(Args args, __gm__ uint64_t* row, int rank, uint64_t key) {
    auto* self = row + rank * KeyStride;
#pragma unroll
    for (int i = 1; i < TP; ++i)
        st_dev(key, peer_address(self, args[WIN_CTX], rank ^ i), 0);
    st_dev(key, self, 0);
    dsb(DSB_DDR);
}

__aicore__ inline uint32_t receive_all(__gm__ uint64_t* slots, int rank) {
    uint64_t words[TP];
#pragma unroll
    for (int i = 0; i < TP; ++i)
        words[i] = ld_dev(slots + (rank ^ i) * KeyStride, 0);
    // Collapse the snapshot before polling. Only an outstanding
    // contributor can be read again. Empty cells were cleared to zero.
    uint64_t best = 0;
    unsigned pending = 0;
#pragma unroll
    for (int i = 0; i < TP; ++i) {
        const uint64_t key = words[i];
        pending |= unsigned(!(key & GREEDY_VALID_BIT)) << i;
        if (key > best) best = key;
    }
    while (pending) {
        const int i = __builtin_ctz(pending);
        auto* cell = slots + (rank ^ i) * KeyStride;
        uint64_t key;
        for (unsigned polls = 0;; ++polls) {
            key = ld_dev(cell, 0);
            if (key & GREEDY_VALID_BIT) break;
            if (polls == 8000000) trap();
        }
        if (key > best) best = key;
        pending &= pending - 1;
    }
    const uint32_t token = ~static_cast<uint32_t>(best) & ~GREEDY_VALID_BIT;
    if (token >= VOCAB) trap();
    return token;
}

// V1 folds use [0, 3360), weight [16384, 37888), scalar result
// [37888, 37920). Keep the hidden row and token embedding above them.
constexpr int ConfidenceUb = 40 * 1024;
static_assert(RESULT + 32 <= ConfidenceUb && ConfidenceUb + (HIDDEN + K) * sizeof(BF) <= RawBase);

constexpr int Panels = 5, Done = 12;
static_assert(Panels + kSpecDraftTokens == Done && kSpecDraftTokens <= 8);

__aicore__ inline void enqueue_fold(__gm__ uint64_t* panels, int step)
{
    const auto event = static_cast<event_t>(step);
    Vec<uint32_t, 1, 64> pairs;
    WinnerTile result;
    TASSIGN(pairs, step * 512);
    TASSIGN(result, step * 512 + 256);
    ND<uint32_t, 1, 64> src(reinterpret_cast<__gm__ uint32_t*>(panels));
    wait_flag_dev(PIPE_MTE2, Panels + step);
    TLOAD<TLoadL2Hint::NotAllocKeep>(pairs, src);
    PtoSetWaitFlag<PIPE_MTE2, PIPE_V>(event, event);
    foldWinnerPairsVF<decltype(pairs), WinnerTile>(result.data(), pairs.data());
    set_flag(PIPE_V, PIPE_S, event);
}

__aicore__ inline uint64_t local_key(int step)
{
    WinnerTile result;
    TASSIGN(result, step * 512 + 256);
    wait_flag(PIPE_V, PIPE_S, static_cast<event_t>(step));
    const uint64_t local = (uint64_t{result.GetValue(1)} << 32) | result.GetValue(0);
    return greedy_key(local) | GREEDY_VALID_BIT;
}

__aicore__ inline void grant_mailboxes(Args args, int cluster, int lane, int rank)
{
    const bool sender = lane && cluster < TP - 1;
    if (sender) {
        // The direct wire follows the full Target stack's peer-map acquire.
        if (!args[fused_tail::DIRECT_FINAL]) {
            refresh_all_peers(args[WIN_CTX]);
            refresh_all_peers(args[SIG_CTX]);
            dsb(DSB_DDR);
        }
        prepare_greedy_mailboxes(args, cluster, rank);
        const int peer = cluster >= rank ? cluster + 1 : cluster;
        auto* ready = tensor_data<int32_t>(args, SIGNAL) + peer * row_stride(args, SIGNAL);
        auto* flag = reinterpret_cast<__gm__ uint32_t*>(ready);
        for (unsigned polls = 0; !ld_dev(flag, 0); ++polls)
            if (polls == 8000000) trap();
        st_dev(uint32_t{0}, flag, 0);
        dsb(DSB_DDR);
    }
}

// Commit metadata once every decision, confidence and mailbox
// publication has retired on its respective owner.
__aicore__ inline void finish(Args args, bool commit)
{
    if (commit) {
        auto* meta = tensor_data<uint32_t>(args, STATE_META);
        st_dev(static_cast<uint32_t>(PROPOSAL_POINT_MASS), meta + STATE_PROPOSAL_FORMAT, 0);
        st_dev(static_cast<uint32_t>(kSpecDraftTokens), meta + 4, 0);
    }
    st_dev(static_cast<uint32_t>(commit), tensor_data<uint32_t>(args, COMMITTED), 0);
    dsb(DSB_DDR);
    publish_handled(args, 1);
}

__aicore__ inline void propose(Args args, int cluster, int lane, int rank, int first)
{
    auto* ws = reinterpret_cast<__gm__ lm_head_impl::Workspace*>(workspace(args));
    auto* scratch = draft_scratch(args);
    const bool sender = lane && cluster < DecisionOwner;
    const int decision = cluster - DecisionOwner;
    const bool writer = lane && decision >= 0 && decision < kSpecDraftTokens;
    const bool anchor_owner = lane && decision == kSpecDraftTokens;
    if (!args[fused_tail::DIRECT_FINAL]) grant_mailboxes(args, cluster, lane, rank);
    const bool commit = (writer || anchor_owner) && can_commit(args);
    auto* slots = reinterpret_cast<__gm__ uint64_t*>(mailbox(args, MAX_MAILBOX_BASE, 0, 0));
    // Peer cells were cleared before granting their senders. Clear the
    // local cell before the first quorum can release its own publisher.
    if (writer) {
        st_dev(uint64_t{0}, slots + decision * StepStride + rank * KeyStride, 0);
        dsb(DSB_DDR);
    }
    const bool confidence = anchor_owner || (writer && decision + 1 < kSpecDraftTokens);
    if (confidence) {
        preload_conf_hidden<ConfidenceUb>(args, anchor_owner ? 0 : decision + 1);
        preload_conf_weight(args);
    }
    if (lane && cluster >= 25 && cluster < 28) clear_prior_signals(args, cluster - 24);

    // Pre-arrive all V1 votes before any per-step work. A confidence
    // reader can no longer block the next scan or any sender.
    if (lane) {
        if (sender || writer) PtoSetWaitFlag<PIPE_S, PIPE_MTE3>(EVENT_ID7, EVENT_ID7);
#pragma unroll
        for (int i = 0; i < kSpecDraftTokens; ++i)
            ffts_cross_core_sync(PIPE_MTE3, getFFTSMsg(0x0, Panels + i));
    }
    if (!lane) {
        // Every output has a unique destination. MTE3 can publish the
        // next step without waiting on a previous panel quorum.
        for (int step = 0; step < kSpecDraftTokens; ++step) {
            scan(ws->cluster_win[step], cluster, first, step);
            ffts_cross_core_sync(PIPE_MTE3, getFFTSMsg(0x0, Panels + step));
        }
#pragma unroll
        for (int i = 0; i < kSpecDraftTokens; ++i) wait_flag_dev(PIPE_MTE3, Panels + i);
    } else {
        // One independent publisher and one decision reader per step.
        // A reader can poll while its partner completes the local fold.
        if (sender) {
            enqueue_fold(ws->cluster_win[cluster], cluster);
            publish_row(args, slots + cluster * StepStride, rank, local_key(cluster));
        }
        uint32_t token = 0;
        if (writer) {
            wait_flag_dev(PIPE_S, Panels + decision);
            dsb(DSB_DDR);
            token = receive_all(slots + decision * StepStride, rank);
            if (decision < Transitions) {
                // Noncommitting requests run the same six transitions.
                st_dev((uint64_t{token} << 32) | GREEDY_VALID_BIT, feedback(scratch, decision), 0);
                dsb(DSB_DDR);
                set_intra_block(PIPE_S, FeedbackReady);
            }
            st_dev(token, tensor_data<uint32_t>(args, DRAFT_IDS) + decision, 0);
            if (commit) st_dev(uint64_t{token}, tensor_data<uint64_t>(args, STATE_TOKENS) + decision + 1, 0);
        }
        if (confidence) {
            if (anchor_owner) token = previous(args, nullptr, 0);
            const int row = anchor_owner ? 0 : decision + 1;
            const float value = confidence_for_token<ConfidenceUb>(args, row, token);
            st_dev(__builtin_bit_cast(uint32_t, value), tensor_data<uint32_t>(args, CONFIDENCES) + row, 0);
        }
#pragma unroll
        for (int i = 0; i < kSpecDraftTokens; ++i)
            if ((!writer || i != decision) && (!sender || i != cluster)) wait_flag_dev(PIPE_MTE3, Panels + i);
    }
    if (lane) mega_sync::aiv_signal_after_scalar<Done>();
    else mega_sync::aiv_signal<Done>();
    if (anchor_owner) {
        mega_sync::aiv_wait<Done, PIPE_S>();
        dsb(DSB_DDR);
        finish(args, commit);
    } else {
        mega_sync::aiv_wait<Done, PIPE_MTE3>();
    }
}
#else
template <int Width>
__aicore__ inline void load_weight(__gm__ BF* weight, int col, int base)
{
    Tile<TileType::Mat, BF, Width, K, BLayout::ColMajor, Width, K, SLayout::RowMajor, 512> panel;
    TASSIGN(panel, base);
    ND<BF, Width, K> src(weight + col * K);
    TLOAD<TLoadL2Hint::NotAllocKeep>(panel, src);
}

constexpr int FirstPanel = 0, SecondPanel = head_projection::XBytes, Embedding = head_projection::WEnd;
constexpr int BiasBase = 2 * head_projection::AccBytes;
constexpr int BankBytes = 16 * LocalCols * sizeof(float);
static_assert(BiasBase + kSpecDraftTokens * BankBytes <= PTO_L0C_SIZE_BYTES);
static_assert(BiasBase == 256 * 16 * sizeof(float));
static_assert(Embedding + 16 * K * sizeof(BF) <= kAicL1Bytes);
static_assert(256 * K * sizeof(BF) == 2 * head_projection::SlotBytes);
static_assert(256 * K * sizeof(BF) <= (head_projection::Steps - head_projection::Depth + 1) * head_projection::Panel * 16 * sizeof(BF));
using EmbeddingTile = Tile<TileType::Mat, BF, 16, K, BLayout::ColMajor, 1, K, SLayout::RowMajor, 512>;

__aicore__ inline void prime_anchor(Args args) {
    EmbeddingTile embedding;
    TASSIGN(embedding, Embedding);
    ND<BF, 1, K> src(tensor_data<BF>(args, MARKOV_W1) + previous(args, nullptr, 0) * K);
    TLOAD(embedding, src);
}

template <int Width, bool Upper = false>
__aicore__ inline void publish_product(int step) {
    constexpr int half = Upper ? 256 : 0;
    Tile<TileType::Acc, float, 16, Width, BLayout::ColMajor, 1, Width, SLayout::RowMajor, 1024> row;
    TASSIGN(row, BiasBase + step * BankBytes + half * 16 * sizeof(float));
    Row<Width> product;
    TASSIGN(product, ProductsUb + step * ProductBytes + half * sizeof(float));
    PtoSetWaitFlag<PIPE_M, PIPE_FIX>();
    TINSERT<decltype(product), decltype(row), AccToVecMode::SingleModeVec0>(product, row, 0, 0);
    constexpr bool lower = !Upper && Width == 256;
    set_intra_block(PIPE_FIX, lower ? FirstReady : PRODUCT_READY + step);
}

__aicore__ inline void project(Args args, int cluster)
{
    auto* w1 = tensor_data<BF>(args, MARKOV_W1);
    auto* scratch = draft_scratch(args);
    EmbeddingTile embedding;
    TASSIGN(embedding, Embedding);
    Transposed<256> first, wide;
    Transposed<224> narrow;
    TASSIGN(first, FirstPanel);
    TASSIGN(wide, SecondPanel);
    TASSIGN(narrow, SecondPanel);
    for (int step = 0; step < kSpecDraftTokens; ++step) {
        if (step) {
            // Only the decision owner's Cube waits locally. Every FIX
            // queue has already published the preceding product to V0.
            const int transition = step - 1;
            if (cluster == DecisionOwner + transition)
                wait_intra_block(PIPE_FIX, FeedbackReady + mega_sync::AIV1_OFFSET);
            const int vote = FeedbackBase + transition;
            ffts_cross_core_sync(PIPE_FIX, getFFTSMsg(0, vote));
            wait_flag_dev(PIPE_S, vote);
            dsb(DSB_DDR);
            const uint64_t result = ld_dev(feedback(scratch, transition), 0);
            const uint32_t token = result >> 32;
            if (!(result & GREEDY_VALID_BIT) || token >= VOCAB) trap();
            ND<BF, 1, K> src(w1 + token * K);
            TLOAD(embedding, src);
            PtoSetWaitFlag<PIPE_MTE2, PIPE_MTE1>();
        } else {
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
        }
        const int dst = 256 + step * LocalCols;
        Left left[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            TASSIGN(left[s], s * 2048);
            TEXTRACT(left[s], embedding, 0, s * 64);
        }
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        if (step) {
            multiply<256, 256, true>(left, first, 0, dst);
        } else {
            multiply<256, 256>(left, first, 0, dst);
            publish_product<256, false>(0);
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
        }
        if (cluster < head::FullOwners) {
            multiply<256, 256>(left, wide, 0, dst + 256);
            if (step) publish_product<512>(step);
            else publish_product<256, true>(0);
        } else {
            multiply<224, 224>(left, narrow, 0, dst + 256);
            if (step) publish_product<480>(step);
            else publish_product<224, true>(0);
        }
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        if (step + 1 < kSpecDraftTokens) {
            // Refill L0B during FIX and the TP8 election. Retire the
            // old W1 extracts before reusing the embedding tile.
            Tile<TileType::Right, BF, 64, 256, BLayout::RowMajor, 64, 256, SLayout::ColMajor, 512> b0, b1;
            TASSIGN(b0, 0);
            TASSIGN(b1, 32768);
            TEXTRACT(b0, first, 0, 0);
            TEXTRACT(b1, first, 64, 0);
            PtoSetWaitFlag<PIPE_MTE1, PIPE_MTE2>(EVENT_ID6, EVENT_ID6);
        }
    }
}
#endif
} // namespace lowlat::draft::markov_table
