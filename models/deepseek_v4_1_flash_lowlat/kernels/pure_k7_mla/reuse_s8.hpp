// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

// TP8 S8 schedule adapted from pure-asc-k7 csrc/ascend_kernels/mla.
// The eight Source tails enter with query and window already published.
// Reuse adds H1, projection, window publication and Sinkhorn in this task.
namespace {
namespace k7_mla {
constexpr int Splits = 5, SplitStride = 8 * 512, Record = 16;
static_assert(STATS_V2 == PARTS + 8 * Splits * SplitStride * sizeof(float));
static_assert(OA_SCALES_V2 >= STATS_V2 + 8 * Splits * Record * sizeof(float));

using attn_v2::oa_owner;
using attn_v2::oa_tile;
using attn_v2::token_of;
using attn_v2::comp_idx_of;
__aicore__ inline bool hc_owner(int block) { return (block & 7) == 7; }
__aicore__ inline int panel(int block) { return block - (block >> 3); }
__aicore__ inline int qb_column(int block) {
    return ((block & ~7) | ((block & 1) << 2) | ((block & 6) >> 1)) * 128;
}
__aicore__ inline bool norm_owner(int block) { return (block & 6) == 0; }
__aicore__ inline bool window_writer(int block) { return (block & 7) == 3 || (block & 7) == 6; }
__aicore__ inline bool window_owner(int block) { return (block & 6) == 4; }

// Independent Cube and Vector FFTS banks. 9/10 on Cube protect OB and
// layer retirement. No MLA vote can alias one on the MoE path.
enum CubeEvent : uint16_t {
    AllNorm = 1, DirectQueries = 2, AllRaw = 3, AllQueries = 4,
    MergeHigh = 5, LatentHigh = 6, AllParts = 7, LatentLow = 8,
    AllCompressed = 12, MergeLow = 13
};
enum VectorEvent : uint16_t { WindowRows = 11, JointStats = 12 };
// The physical IDs are disjoint from MoE on each lane. Within MLA
// a receipt gates each new generation. V0 receives RawLocal before it
// returns QueryReady, ScoreReady before ProbReady, then both PV votes
// before MergeReady. JointStats orders MTE2 behind every score wait.
// The one-shot pipes never issue a free credit. Their only forward
// ticket is retired before the next FIX publication on the same ID.
enum Edge {
    Residual = 10, Normalized = 11, RawLocal = 13, Projection = 14,
    AllRawLocal = 3, NormReady = 5,
    QueryReady = 10, QueryV1 = 9, WindowInserted = 11, WindowV1 = 8,
    ScoreReady = 13, WindowScore = 6, ProbReady = 10, WindowProb = 7,
    CompressedReady = 13, PartsReady = 14, PartsV1 = 6,
    MergeReady = 10, MergeV1 = 9, LatentReady = 11
};
constexpr unsigned Lane0 = (1u << Residual) | (1u << Normalized) | (1u << RawLocal) | (1u << Projection) |
    (1u << QueryReady) | (1u << WindowInserted) | (1u << ScoreReady) | (1u << ProbReady) |
    (1u << CompressedReady) | (1u << PartsReady) | (1u << MergeReady) | (1u << LatentReady);
constexpr unsigned Lane1 = (1u << RawLocal) | (1u << AllRawLocal) | (1u << NormReady) |
    (1u << QueryV1) | (1u << WindowV1) | (1u << WindowScore) | (1u << WindowProb) |
    (1u << CompressedReady) | (1u << PartsV1) | (1u << MergeV1);
template<int Rows>
using LocalPipe = TPipe<Projection, Direction::DIR_C2V, Rows * 64 * sizeof(float), 2, 2, true>;
static_assert(TPipeFreeCredit<2>::kInitialFreeCredits == 0 && TPipeFreeCredit<2>::SyncPeriod == 2);
constexpr unsigned CubeMask = (1u << AllNorm) | (1u << DirectQueries) | (1u << AllRaw) |
    (1u << AllQueries) | (1u << MergeHigh) | (1u << LatentHigh) | (1u << AllParts) |
    (1u << LatentLow) | (1u << AllCompressed) | (1u << MergeLow);
constexpr unsigned VectorMask = (1u << JointStats) | (1u << WindowRows);
static_assert(CubeMask == 0x31fe && VectorMask == 0x1800);
static_assert(LatentReady < reuse_pair::ObTicket && mega_sync::AIV1_OFFSET == 16);

#if defined(__DAV_CUBE__)
#include "reuse_projection_cube.hpp"
#include "reuse_projection_hc.hpp"
namespace score {
#include "reuse_attention.hpp"
#include "reuse_pv.hpp"
}

template <int Event>
__aicore__ inline void forward_to_load() {
    ffts_cross_core_sync(PIPE_FIX, getFFTSMsg(0, Event));
    wait_flag_dev(PIPE_MTE2, Event);
}

__aicore__ inline void front(Args args, int block) {
    const int id = panel(block);
    const int col = qb_column(block);
    if (!norm_owner(block)) mega_sync::aic_signal<AllNorm>();
    ScaleB<1280, 128> scales;
    TASSIGN(scales, QbScale);
    Scale<40, 128, Layout::MX_B_NN> src(data<E8>(args, SQB) + col * 40);
    TLOAD<TLoadL2Hint::NotAllocKeep>(scales, src);
    auto qb = data<F8>(args, WQB) + col * 1280;
    if (hc_owner(block)) {
        raw_panel<1280 * 128>(qb, 0);
        preload_hc<0, 4, HcPreload>(args, block >> 3);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        mega_sync::aic_wait_aiv0<Residual>();
        mega_sync::aic_signal<AllRaw>();
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        project_hc(args, block);
        mega_sync::aic_wait<AllRaw, PIPE_FIX>();
        mega_sync::aic_wait_aiv0<Normalized>();
    } else {
        const int offset = (id < 20 ? id : id - 20) * 64;
        raw_panel<5120 * 64>(data<F8>(args, id < 20 ? WQA : WKV) + offset * 5120, 0);
        ScaleB<5120, 64> sw;
        TASSIGN(sw, 5120 * 64);
        Scale<160, 64, Layout::MX_B_NN> gs(data<E8>(args, id < 20 ? SQA : SKV) + offset * 160);
        TLOAD<TLoadL2Hint::NotAllocKeep>(sw, gs);
        PtoSetWaitFlag<PIPE_MTE2, PIPE_MTE1>();
        stage_rhs_nz<5120, 512, 64, 0, 5120 * 64>();
        mega_sync::aic_wait_aiv0<Residual>();
        mega_sync::aic_wait_aiv0<Normalized>();
        project_panel<5120, 512, 64, QKV_X_BASE>(args, block);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        mega_sync::aic_signal<AllRaw>();
        mega_sync::aic_wait<AllRaw, PIPE_FIX>();
        if (norm_owner(block) || window_writer(block))
            set_intra_block(PIPE_FIX, AllRawLocal + 16);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
        raw_panel<81920>(qb, 0);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
        raw_panel<81920>(qb + 81920, 81920);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        PtoSetWaitFlag<PIPE_MTE2, PIPE_MTE1>();
    }
    stage_rhs_nz<1280, 256, 128, 0, QbScale>();
    if (norm_owner(block)) {
        wait_intra_block(PIPE_FIX, NormReady + 16);
        mega_sync::aic_signal<AllNorm>();
    }
    mega_sync::aic_wait<AllNorm>();
    project_panel<1280, 256, 128, QB_X_BASE>(args, block);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
}

__aicore__ inline void attend(Args args, int block) {
    const bool tail = qb_column(block) % 512 == 384;
    auto q = data<BF>(args, QUERY) + token_of(block) * 4096;
    if (!args.source) forward_to_load<DirectQueries>();
    score::admit_query<0, 384, 0>(q);
    if (!args.source && tail) {
        // Only the rotary tail last writer must relay its local V0
        // publication through FIX before AllQueries can release MTE2.
        wait_intra_block(PIPE_FIX, QueryReady);
        set_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID0);
        forward_to_load<AllQueries>();
        wait_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID0);
    } else {
        if (!args.source) forward_to_load<AllQueries>();
        wait_intra_block(PIPE_MTE1, QueryReady);
    }
    wait_intra_block(PIPE_MTE1, QueryV1 + 16);
    score::admit_query<384, 128, 1>(q);
    if (!args.source) wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
    if (oa_owner(block)) {
        raw_panel<OutputPrefix>(data<F8>(args, WOA) + oa_tile(block) * 4096 * 64, WOA_BASE);
        if (args.source) oa_suffix(args, block);
    } else {
        raw_panel<1024 * 160>(data<F8>(args, WOB) + block * 1024 * 160, WOB_BASE_HI);
        ScaleB<1024, 160> sw;
        TASSIGN(sw, SWB_BASE_HI);
        Scale<32, 160, Layout::MX_B_NN> src(data<E8>(args, SWB) + block * 32 * 160);
        TLOAD<TLoadL2Hint::NotAllocKeep>(sw, src);
    }
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    score::compute_qk<false>();
    if (window_owner(block)) score::compute_qk<true>();
    set_ctrl(sbitset1(get_ctrl(), 51));
    auto parts = data<float>(args, PARTS) + token_of(block) * Splits * SplitStride;
    score::project_values<false>(parts + (1 + comp_idx_of(block)) * SplitStride);
    mega_sync::aic_signal<AllCompressed>();
    if (window_owner(block)) score::project_values<true>(parts);
    else attn_v2::preload_wob_lo(args, block);
    mega_sync::aic_forward_to_aiv<AllCompressed, CompressedReady>();
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
    // On window clusters the O-B input aliases the upper KV bank.
    PtoSetWaitFlag<PIPE_MTE1, PIPE_MTE2>();
}

#include "reuse_out_proj.hpp"

__aicore__ inline void cube_layer(Args args, int block) {
    auto saved = get_ctrl();
    set_ctrl(sbitset0(saved, pto::MAD_MODE_BIT));
    if (args.source) set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    else front(args, block);
    attend(args, block);
    back(args, block, saved);
    set_ctrl(saved);
}
#else
#include "reuse_projection_vector.hpp"
#include "direct_norm.hpp"
namespace kv {
#include "reuse_gather_kv.hpp"
}
#include "reuse_online_merge.hpp"

__aicore__ inline void h1(Args args, int v) {
    auto mix = data<float>(args, MOE_MIX);
    const int hops = args.iteration + 1 == args.count ? args.count - 1 : 0;
    direct_norm<0, 32, 32, Residual, Normalized, mega_sync::AIV_MESH_DONE, mega_sync::AIV_NORM_DONE>(
        args, v, mix, nullptr, hops);
    const int layer = static_cast<int>(args[EPOCH]) / 2;
    if (layer >= 37) capture_stripe(args, v, layer - 37);
    if (v == 0) compute_inv_rms(args, 8);
    PtoSetWaitFlag<PIPE_MTE3, PIPE_MTE2>();
    PtoSetWaitFlag<PIPE_V, PIPE_MTE2>();
}

__aicore__ inline void vector_layer(Args args, int block, const kv::Plan& plan) {
    const int lane = get_sub_block_id(args);
    const bool writer = lane && window_writer(block);
    const bool norm = lane && norm_owner(block);
    const int row = token_of(block);
    const int slot = 2 * (block >> 3) + ((block & 7) == 6);
    if (!args.source) {
        h1(args, block * 2 + lane);
        if (!writer) mega_sync::aiv_signal<WindowRows>();
        if (writer) preload_window(args, slot);
        if (norm) preload_norm(args);
        if (!lane) preload_angles(args, block);
    }
    auto cache = data<uint8_t>(args, COMPRESSED);
    kv::gather_run<false>(cache, plan.compressed[0], 0, lane * 32);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    if (!args.source && (norm || writer)) {
        wait_intra_block(PIPE_MTE2, AllRawLocal);
        if (norm) {
            query_norm_quant(args, row);
            set_intra_block(PIPE_MTE3, NormReady);
        } else {
            publish_window_row(args, slot, 8);
            mega_sync::aiv_signal<WindowRows>();
        }
    }
    kv::gather_run<false>(cache, plan.compressed[1], 1, 64 + lane * 32);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    const auto base = get_ctrl();
    const auto active = sbitset1(base, 60);
    attn_v2::set_ctrl_safe(active);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
    kv::insert_half<false, 0, 0>(lane, !args.source);
    kv::insert_half<false, 1, 1>(lane, false);
    if (!args.source && lane == 0) {
        attn_v2::set_ctrl_safe(base);
        query_rope(args, block);
        attn_v2::set_ctrl_safe(active);
    }
    set_intra_block(PIPE_MTE3, lane ? QueryV1 : QueryReady);
    if (!args.source) mega_sync::aiv_wait<WindowRows, PIPE_MTE2>();
    if (window_owner(block)) {
        auto history = data<uint8_t>(args, WINDOW);
        kv::gather_run<true>(history, plan.window[0], 2, lane * 32);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
        kv::gather_run<true>(history, plan.window[1], 1, 64 + lane * 32);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
        kv::insert_half<true, 0, 2>(lane, false);
        kv::insert_half<true, 1, 1>(lane, false);
        set_intra_block(PIPE_MTE3, lane ? WindowV1 : WindowInserted);
    } else {
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
    }
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);

    auto stats = data<float>(args, STATS_V2) + row * Splits * Record;
    if (lane == 0) {
        kv::publish_softmax<attn_v2::SA_P_L1, ScoreReady, ProbReady, kv::CompressedIds>(
            stats + (1 + comp_idx_of(block)) * Record);
    } else if (window_owner(block)) {
        kv::publish_softmax<attn_v2::SA_WIN_P_L1, WindowScore, WindowProb, kv::WindowIds>(stats);
    }
    mega_sync::aiv_signal<JointStats>();
    merge(args, row * 8 + (block & 6) + lane);
    set_intra_block(PIPE_MTE3, lane ? MergeV1 : MergeReady);
    if (!lane && oa_owner(block)) {
        quantize_oa(args, oa_tile(block), active);
    } else if (!args.source && !lane && hc_owner(block)) {
        PtoSetWaitFlag<PIPE_MTE3, PIPE_MTE2>();
        attn_v2::set_ctrl_safe(base);
        packed_sinkhorn<4>(args, (block >> 3) * 4);
    }
    attn_v2::set_ctrl_safe(base);
}
#endif
} // namespace k7_mla
} // namespace
