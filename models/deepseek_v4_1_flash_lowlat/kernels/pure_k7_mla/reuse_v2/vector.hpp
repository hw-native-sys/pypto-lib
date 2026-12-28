// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
// Delivery and paired rotary projections from pure-asc-k7 5faba80.
// A zero source stride broadcasts one complete linear packet to
// independent activation slots. Only real output records are written.
template <int Copies, int Stride, int Bytes> __aicore__ inline void post_line(InputRef f, int base, int idx, int ub) {
    static_assert(Bytes % 16 == 0 && Stride % 32 == 0);
    auto *out = record(f, base, Stride, 0) + idx * Bytes;
    auto *in = reinterpret_cast<__ubuf__ uint8_t *>(ub);
    pto_copy_ubuf_to_gm_align_v2(out, in, 0, Copies, Bytes,
                                 static_cast<uint8_t>(TStoreL2Hint::NormalFirstVictim), Stride, 0);
}

#include "../reuse_projection_vector.hpp"
#include "../direct_norm.hpp"
#include "ordered.hpp"
#include "../reuse_online_merge.hpp"
#include "native_output.hpp"

using XY = Vec<float, 8, 32>;
using Proj = Vec<float, 8, 128>;
using Rotation = Vec<BF, 8, 64>;
template <int Side>
__tf__ __aicore__ inline void rotate_head(Proj::TileDType __in__ src, XY::TileDType __in__ cos_,
                                          XY::TileDType __in__ sin_, Rotation::TileDType __out__ dst) {
    auto *q = (__ubuf__ float *)__cce_get_tile_ptr(src);
    auto *c = (__ubuf__ float *)__cce_get_tile_ptr(cos_);
    auto *s = (__ubuf__ float *)__cce_get_tile_ptr(sin_);
    auto *y = (__ubuf__ bfloat16_t *)__cce_get_tile_ptr(dst);
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        for (uint16_t i = 0; i < 4; ++i) {
            vector_f32 cosv, sinv, a, b;
            vector_bf16 aa, bb;
            vlds(cosv, c, i * 64, NORM);
            vlds(sinv, s, i * 64, NORM);
            vlds(a, q, i * 256 + Side * 64, NORM);
            vlds(b, q, i * 256 + 128 + Side * 64, NORM);
            vcvt(aa, a, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(bb, b, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(a, aa, all, PART_EVEN);
            vcvt(b, bb, all, PART_EVEN);
            rotateTail(a, b, cosv, sinv, all);
            vcvt(aa, a, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(bb, b, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(aa, y, i * 128, PK_B32, all);
            vsts(bb, y, i * 128 + 64, PK_B32, all);
        }
    }
}

__aicore__ inline void rotate_pair(InputRef f, int b) {
    XY c, s;
    Rotation y0, y1;
    Proj x;
    TASSIGN(x, RotaryUb);
    TASSIGN(y0, 16384);
    TASSIGN(y1, 17408);
    load_vec<float, 8, 32>(c, 20480, data<float>(f, COSINE));
    load_vec<float, 8, 32>(s, 22528, data<float>(f, SINE));
    loaded();
    wait_intra_block(PIPE_V, Projection);
    rotate_head<0>(x.data(), c.data(), s.data(), y0.data());
    rotate_head<1>(x.data(), c.data(), s.data(), y1.data());
    computed();
    auto *y = data<BF>(f, QUERY) + 28672 + (b >> 3) * 128;
    store_vec<BF, 8, 64, 512>(y, y0);
    store_vec<BF, 8, 64, 512>(y + 64, y1);

}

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

__aicore__ inline void vector_stream(Args args, int block, const kv::OrderedPlan& plan) {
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
    }
    if (!args.source) kv::read_segment(plan.compressed[0], 0);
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
    if (!args.source) kv::read_segment(plan.compressed[1], 1);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    const auto base = get_ctrl();
    const auto active = sbitset1(base, 60);
    attn_v2::set_ctrl_safe(active);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
    kv::insert_half<false, 0, 0>(lane, !args.source);
    kv::insert_half<false, 1, 1>(lane, false);
    if (!args.source && lane == 0 && hc_owner(block)) {
        attn_v2::set_ctrl_safe(base);
        rotate_pair(args, block);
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
    // Pre-arrive on the half of O-A that this lane does not produce.
    ffts_cross_core_sync(PIPE_MTE3, getFFTSMsg(0, oa_owner(block) ? LastHeads : Heads));
    mega_sync::aiv_signal<JointStats>();
    merge(args, row * 8 + (block & 6) + lane);
    ffts_cross_core_sync(PIPE_MTE3, getFFTSMsg(0, oa_owner(block) ? Heads : LastHeads));
    wait_flag_dev(PIPE_MTE2, lane ? LastHeads : Heads);
    set_intra_block(PIPE_MTE2, lane ? MergeV1 : MergeReady);

    if (!lane) {
        emit_latent(args, block);
        mega_sync::aiv_signal<PagesReady>();
        mega_sync::aiv_wait<PagesReady, PIPE_MTE2>();
    } else {
        // Only V0 writes pages. V1 can finish the HC coefficients
        // while its Cube consumes the two K2048 O-A operands.
        mega_sync::aiv_signal<PagesReady>();
        if (!args.source && hc_owner(block)) {
            PtoSetWaitFlag<PIPE_MTE3, PIPE_MTE2>();
            attn_v2::set_ctrl_safe(base);
            packed_sinkhorn<4>(args, (block >> 3) * 4);
            attn_v2::set_ctrl_safe(active);
        }
        collect_pages(args, block);
    }
    wait_flag_dev(PIPE_MTE2, lane ? Heads : LastHeads);
    attn_v2::set_ctrl_safe(base);
}
