// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

#include "attention/output_projection.hpp"
#if defined(__DAV_VEC__) && defined(DSPARK_BOUND_EMBED)
namespace draft_group {
__aicore__ inline uint64_t accepted_window(__gm__ int64_t* args);
}
#endif
#include "attention/mla.hpp"
#include "moe/experts.hpp"
#include "embedding.hpp"

#ifdef __DAV_VEC__
namespace lowlat::draft::fast {
__tf__ __aicore__ inline void gate_scores(DraftPartTile::TileDType __in__ raw,
                                        DraftPartTile::TileDType __out__ scores)
{
    auto x = (__ubuf__ float*)__cce_get_tile_ptr(raw);
    auto s = (__ubuf__ float*)__cce_get_tile_ptr(scores);
    __VEC_SCOPE__ {
        MaskReg all = pset_b32(PAT_ALL);
        vector_f32 zero, one;
        vbr(zero, 0.0f);
        vbr(one, 1.0f);
#pragma unroll 2
        for (uint16_t i = 0; i < 14; ++i) {
            vector_f32 value, halfExp, t, p, c, negative, positive, score;
            MaskReg above;
            vlds(value, x, i * 64, NORM);
            vcmps_gt(above, value, 0.0f, all);
            vabs(halfExp, value, all);
            vmuls(halfExp, halfExp, -0.5f, all, MODE_ZEROING);
            vexp(halfExp, halfExp, all, MODE_ZEROING);
            vmul(t, halfExp, halfExp, all, MODE_ZEROING);
            vsub(t, one, t, all, MODE_ZEROING);
            vbr(p, 0.000471802573883906f);
            vbr(c, -0.0004226923920214176f);
            vmula(c, p, t, all, MODE_ZEROING);
            vbr(p, -8.536428504157811e-05f);
            vmula(p, c, t, all, MODE_ZEROING);
            vbr(c, 0.002192076062783599f);
            vmula(c, p, t, all, MODE_ZEROING);
            vbr(p, 0.000292900949716568f);
            vmula(p, c, t, all, MODE_ZEROING);
            vbr(c, 0.004986039828509092f);
            vmula(c, p, t, all, MODE_ZEROING);
            vbr(p, 0.011144610121846199f);
            vmula(p, c, t, all, MODE_ZEROING);
            vbr(c, 0.03287079185247421f);
            vmula(c, p, t, all, MODE_ZEROING);
            vbr(p, 0.11599518358707428f);
            vmula(p, c, t, all, MODE_ZEROING);
            vbr(c, 0.8325546383857727f);
            vmula(c, p, t, all, MODE_ZEROING);
            vmul(negative, halfExp, c, all, MODE_ZEROING);
            vmax(positive, value, zero, all, MODE_ZEROING);
            vmula(positive, negative, negative, all, MODE_ZEROING);
            vsqrt(positive, positive, all, MODE_ZEROING);
            vsel(score, positive, negative, above);
            vsts(score, s, i * 64, NORM_B32, all);
        }

    }
}

// V0 emits the compact W13/W2 commands and ordered restore table.
__aicore__ inline void select_routes(draft_group::Layer<true> args)
{
    using namespace draft_ffn;
    DraftPartTile gate, scores;
    DraftBiasTile bias;
    RouteVec ids, gains;
    TASSIGN(scores, 4096);
    TASSIGN(ids, 7680);
    TASSIGN(gains, 7936);
    mega_sync::load_vec<float, 7, 128>(gate, 0, draft_ffn::data<float>(args, draft_ffn::LOGITS));
    mega_sync::load_vec<float, 1, 128>(bias, 3584, draft_ffn::data<float>(args, draft_ffn::BIAS));
    TEXPANDS(ids, uint32_t{0});
    TEXPANDS(gains, uint32_t{0});
    mega_sync::loaded();
    gate_scores(gate.data(), scores.data());
    seven_rows(scores.data(), bias.data(), ids.data(), gains.data(), 1.5f);
    RouteVec commands;
    RouteTable restore;
    TASSIGN(commands, 8192);
    TASSIGN(restore, 8448);
    TEXPANDS(commands, uint32_t{0});
    TEXPANDS(restore, uint32_t{0});
    compact_edges(ids.data(), gains.data(), restore.data(), commands.data());
    mega_sync::computed();
    mega_sync::store_vec<uint32_t, 1, 64>(draft_ffn::data<uint32_t>(args, draft_ffn::COUNT), commands);
    mega_sync::store_vec<uint32_t, 1, 64>(draft_ffn::data<uint32_t>(args, draft_ffn::COEFF), restore);
}
}  // namespace lowlat::draft::fast

namespace lowlat::draft::reuse_mla {
// All three accepted windows fit on lanes left idle by collapse and HC squares.
// Their MTE3 stores join the same AIV_MESH_DONE as the normalized rows.
__aicore__ inline void publish_context(Args args, int ticket)
{
    const int layer = ticket / 8, row = ticket % 8;
    args.layer = layer;
    args.bank = layer % static_cast<int>(args.raw[35]);
    auto* ws = reinterpret_cast<__gm__ Tensor*>(args.raw[29]);
    auto base = (ws->buffer.addr + ws->start_offset + 511) & ~uint64_t(511);
    auto* projected = reinterpret_cast<__gm__ BF*>(base + draft_group::ContextProjection);
    Vec<int64_t, 1, 8> slots;
    Vec<BF, 1, 512> kv, gamma;
    Vec<float, 1, 32> cos, sin;
    Vec<uint8_t, 1, 544> packed;
    load_vec<int64_t, 1, 8>(slots, 3584, data<int64_t>(args, WINDOW_SLOTS) + 8);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    load_vec<BF, 1, 512>(kv, 0, projected + (layer * 16 + row) * 512);
    load_vec<BF, 1, 512>(gamma, 1024, data<BF>(args, KV_NORM));
    load_vec<float, 1, 32>(cos, 2048, data<float>(args, COSINE) + (8 + row) * 32);
    load_vec<float, 1, 32>(sin, 2304, data<float>(args, SINE) + (8 + row) * 32);
    TASSIGN(packed, 2560);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    const auto slot = slots.GetValue(row);
    bool live = slot >= 0;
    for (int r = row + 1; r < 8; ++r)
        if (slots.GetValue(r) == slot) live = false;
    loaded();
    if (live) {
        windowVF<decltype(packed), decltype(kv), decltype(gamma), decltype(cos)>(
            packed.data(), kv.data(), gamma.data(), cos.data(), sin.data(), 1);
        computed();
        store_vec<uint8_t, 1, 544>(data<uint8_t>(args, WINDOW) + slot * 544, packed);
    }
}

#ifndef DSPARK_BOUND_EMBED
__aicore__ inline void fresh(Args args, int v)
{
    constexpr int active = 7;
    auto* x_hc_src = data<float>(args, X_HC_IN);
    auto* pre_src = data<float>(args, MOE_MIX);
    constexpr auto col_field = COLLAPSED;
    if (v < active) {
        hc_head_norm_row(x_hc_src, pre_src, data<BF>(args, NORM_WEIGHT), data<BF>(args, col_field), v);
    } else if (v < 16) {
        Vec<BF, 1, 5120> zero;
        TASSIGN(zero, 0);
        TEXPANDS(zero, BF(0));
        computed();
        store_vec<BF, 1, 5120>(data<BF>(args, col_field) + v * 5120, zero);
    } else if (v >= 16 && v < 16 + 20) {
        hc_sq_tile(x_hc_src, data<float>(args, SQ), v - 16);
    } else if (v < 60) {
        publish_context(args, v - 36);
    } else {
        Vec<float, 16, 32> zero;
        TASSIGN(zero, 0);
        TEXPANDS(zero, 0.0f);
        computed();
        store_vec<float, 16, 32>(data<float>(args, MIXES) + (v - 60) * 512, zero);
    }

    mega_sync::aiv_signal<mega_sync::AIV_MESH_DONE>();
    mega_sync::aiv_wait<mega_sync::AIV_MESH_DONE, PIPE_MTE2>();
    if (v < 40) {
        const int col = v * 128;
        Tile<TileType::Vec, BF, 16, 128, BLayout::RowMajor, -1, 128> source(active);
        Tile<TileType::Vec, BF, 16, 128, BLayout::RowMajor, 16, 128, SLayout::NoneBox, 512,
             PadValue::Zero> padded;
        static_assert(16 * 128 * 2 <= 29696);
        TASSIGN(source, 0);
        TASSIGN(padded, 0);
        if (active > 0)
            load_rows<BF, 128, 5120>(source, data<BF>(args, col_field) + col, active);
        loaded();
        TFILLPAD<TFillPadMode::InPlace>(padded, source);
        quantize_norm<5120, 0>(args, col, X, SX);

    } else if (v == 40) {
        hc_inv_rms_rows(data<float>(args, SQ), data<float>(args, INV_RMS), active);
    }
    mega_sync::aiv_signal<mega_sync::AIV_NORM_DONE>();
    mega_sync::aiv_forward_to_aic<mega_sync::AIV_NORM_DONE, hc640::OperandReady>((v & 1) == 0);
    mega_sync::drain_mte3<EVENT_ID7>();
}

#endif

__aicore__ inline void consume_attention(Args args, int v)
{
    const int epoch = args[EPOCH];
    auto* tag = hc_tag(args, epoch);
    const uint64_t gen = args.layer ? ld_dev(tag + 16, 0) : 0;
    hc640::consume_fast({
        tag, hc_slot(args, epoch, gen), data<int32_t>(args, MESH_SIGNAL), data<float>(args, X_HC_IN),
        data<float>(args, RESIDUAL), data<float>(args, MOE_MIX), data<float>(args, SQ),
        data<float>(args, INV_RMS), data<BF>(args, NORM_WEIGHT), nullptr,
        data<int8_t>(args, X), data<uint8_t>(args, SX), data<float>(args, MIXES),
        args[WIN_CTX], gen, static_cast<int>(args[RANK]), epoch}, v, false);
}
}  // namespace lowlat::draft::reuse_mla
#endif

namespace draft_ffn {
#ifdef __DAV_VEC__
__aicore__ inline void prepare_moe(Args args, int worker, int lane)
{
    const int epoch = args[EPOCH];
    auto* tag = hc_tag(args, epoch);
    const uint64_t gen = ld_dev(tag + 16, 0);
    lowlat::draft::hc640::consume_fast({
        tag, hc_slot(args, epoch, gen), data<int32_t>(args, MESH_SIGNAL), data<float>(args, X_HC_IN),
        data<float>(args, RESIDUAL), data<float>(args, ATTN_PRE), data<float>(args, SQ),
        data<float>(args, INV_RMS), data<BF>(args, NORM_WEIGHT), data<BF>(args, NORMALIZED),
        data<int8_t>(args, X), data<uint8_t>(args, SX), data<float>(args, MIXES),
        args[WIN_CTX], gen, static_cast<int>(args[RANK]), epoch}, worker * 2 + lane, true);
    direct::hybrid_front::prepare(args, worker * 2 + lane);
    if (lane == 0) {
        mega_sync::aiv_signal<MOE_AIV_SHARED_DONE>();
        if (worker == 0) {
            wait_intra_block(PIPE_MTE2, MOE_LOCAL_GATE_READY);
            lowlat::draft::fast::select_routes(args);
        }
        mega_sync::aiv_signal<MOE_AIV_PLAN_DONE>();
        // MTE3 published every dictionary stripe and the route plan.
        // Forward directly to Cube and queue the V0 plan copy on MTE2.
        mega_sync::aiv_forward_to_aic<MOE_AIV_PLAN_DONE, MOE_LOCAL_PLAN_READY, PIPE_MTE2>(true);
        set_ctrl(sbitset1(get_ctrl(), 60));
    } else {
        // Only the dictionary and route commands feed W13. Release the
        // dictionary before waiting on the separate shared projection.
        mega_sync::aiv_signal<MOE_AIV_PLAN_DONE>();
        if (worker < 5) wait_intra_block(PIPE_MTE2, MOE_LOCAL_SHARED_READY);
        if (worker < 4) shared_swiglu<64>(args, worker, 7);
        if (worker == 4) shared_swiglu<32>(args, 4, 7);
        mega_sync::aiv_signal<MOE_AIV_SHARED_DONE>();
        mega_sync::aiv_forward_to_aic<MOE_AIV_SHARED_DONE, MOE_LOCAL_SHARED_INPUT>(true);
        // These votes depend on no routed activations. V1 owns only
        // the disjoint W2 destinations and token record on this path.
        mega_sync::aiv_wait<MOE_AIV_PLAN_DONE, PIPE_MTE2>();
        direct::preload_restore(args);
        mega_sync::aiv_signal<direct::DraftW2Flag>();
        mega_sync::aiv_signal<direct::DraftW2Flag + 1>();
        if (worker >= 5 && worker < 9) {
            wait_intra_block(PIPE_MTE2, MOE_LOCAL_HC_READY);
            packed_sinkhorn<4>(args, (worker - 5) * 4, data<float>(args, NEXT_MIX));
        }
        mega_sync::aiv_wait<direct::DraftW2Flag, PIPE_MTE3>();
        mega_sync::aiv_wait<direct::DraftW2Flag + 1, PIPE_MTE3>();
        set_ctrl(sbitset1(get_ctrl(), 60));
    }
}
#endif

__aicore__ inline void moe(Args args)
{
    set_atomic_none();
    const int worker = draft_group::ffn_owner(get_block_idx(args));
#if defined(__DAV_CUBE__)
    cube_front(args, worker);
#else
    set_ctrl(sbitset0(get_ctrl(), 60));
    set_mask_norm();
    set_vector_mask(-1, -1);
    const int lane = get_sub_block_id(args);
    prepare_moe(args, worker, lane);
    if (lane == 0) {
#endif
        const direct::DraftLaunch program(args);
#ifdef __DAV_CUBE__
        const uint64_t header = ld_dev(reinterpret_cast<__gm__ uint64_t*>(program.data), 0);
        const int count = static_cast<int>(header), rows = static_cast<int>(header >> 32);
        const unsigned edges = ld_dev(program.data + 2, 0);
#else
        Vec<uint32_t, 1, 32> commands;
        mega_sync::load_vec<uint32_t, 1, 32>(commands, direct::DraftLaunch::PlanUb, program.data);
        PtoSetWaitFlag<PIPE_MTE2, PIPE_S>(EVENT_ID6, EVENT_ID6);
        const int count = program.word(0), rows = program.word(1);
        const unsigned edges = program.word(2);
#endif
        if (count < 3 || count > 21 || edges != 21 ||
            rows < 16 * count || rows > direct::W2BatchRows || rows % 16) trap();
        direct::run(args, worker, program, count, rows);
#ifdef __DAV_CUBE__
        // Non-consumers retire each FFTS vote after their last W2 FIX.
        if (worker != 0) mega_sync::aic_wait<MOE_AIC_GATE_DONE, PIPE_FIX>();
        if (worker >= 5) mega_sync::aic_wait<MOE_AIC_SHARED_DONE, PIPE_FIX>();
        if (worker < 5 || worker >= 9) mega_sync::aic_wait<MOE_AIC_HC_DONE, PIPE_FIX>();
#else
        mega_sync::aiv_wait<MOE_AIV_SHARED_DONE, PIPE_MTE3>();
    } else {
        direct::combine(args, worker);
    }
    publish_draft_hc(args, worker * 2 + lane);
    pipe_barrier(PIPE_ALL);
#endif
}

}  // namespace draft_ffn

namespace lowlat::draft {
struct DraftLayerStages {
    __aicore__ inline void attention(draft_group::Layer<false> args) const
    {
        set_atomic_none();
        const int block = get_block_idx(args);
#ifdef __DAV_CUBE__
        reuse_mla::run_cube(args, block);
        // Only the tag writer needs the scalar join. Other owners
        // retire their votes on FIX while gate panels enter L0B.
        PtoSetWaitFlag<PIPE_MTE1, PIPE_MTE2>(EVENT_ID6, EVENT_ID6);
        PtoSetWaitFlag<PIPE_FIX, PIPE_M>(EVENT_ID6, EVENT_ID6);
        mega_sync::aic_signal<12>();
        if (block == 0) {
            mega_sync::aic_wait<12, PIPE_S>();
            auto* tag = hc_tag(args, args[EPOCH] + 1);
            dsb(DSB_DDR);
            st_dev(ld_dev(tag + 16, 0) + 1, tag, 0);
            dsb(DSB_DDR);
        } else {
            mega_sync::aic_wait<12, PIPE_FIX>();
        }
#else
        const int lane = get_sub_block_id(args);
        const int v = block * 2 + lane;
        set_ctrl(sbitset0(get_ctrl(), 60));
        set_mask_norm();
        set_vector_mask(-1, -1);
#ifdef DSPARK_BOUND_EMBED
        if (args.layer == 0) {
            draft_group::prepare(args.raw, v);
            // The context store reads UB [2560,3104). Fresh HC uses
            // [0,2048) for padding and starts its live rows at 32768.
            // Dense on MTE3 covers the store before any window reads.
            if (v >= 36 && v < 60) reuse_mla::publish_context(args, v - 36);
        }
        reuse_mla::consume_attention(args, v);
#else
        if (args.layer == 0) reuse_mla::fresh(args, v);
        else reuse_mla::consume_attention(args, v);
#endif
        reuse_mla::run_vec(args, block, lane);
#endif
    }
};
}  // namespace lowlat::draft
