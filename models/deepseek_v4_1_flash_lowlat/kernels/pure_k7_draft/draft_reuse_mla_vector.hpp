// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

#include "native_draft_bindings_context.hpp"
#ifdef __DAV_VEC__
namespace dsv41_k7::draft::reuse_mla {
__aicore__ inline void preload_window_pub(Args args, int row)
{
    Vec<int64_t, 1, 8> slots;
    Vec<BF, 1, 512> gamma;
    Vec<float, 1, 32> cos, sin;
    load_vec<int64_t, 1, 8>(slots, 3584, data<int64_t>(args, WINDOW_SLOTS));
    load_vec<BF, 1, 512>(gamma, 1024, data<BF>(args, KV_NORM));
    load_vec<float, 1, 32>(cos, 2048, data<float>(args, COSINE) + row * 32);
    load_vec<float, 1, 32>(sin, 2304, data<float>(args, SINE) + row * 32);
    set_flag(PIPE_MTE2, PIPE_S, static_cast<event_t>(LocalContract::Events::k0));
}

__aicore__ inline void publish_window_row(Args args, int row)
{
    Vec<int64_t, 1, 8> slots;
    TASSIGN(slots, 3584);
    wait_flag(PIPE_MTE2, PIPE_S, static_cast<event_t>(LocalContract::Events::k0));
    const int64_t slot = slots.GetValue(row);
    if (slot < 0) return;
    for (int r = row + 1; r < kSpecDraftTokens; ++r)
        if (slots.GetValue(r) == slot) return;
    Vec<BF, 1, 512> kv, gamma;
    Vec<float, 1, 32> cos, sin;
    Vec<uint8_t, 1, 544> packed;
    load_vec<BF, 1, 512>(kv, 0, data<BF>(args, KV_PROJ) + row * 512);
    TASSIGN(gamma, 1024);
    TASSIGN(cos, 2048);
    TASSIGN(sin, 2304);
    TASSIGN(packed, 2560);
    loaded();
    windowVF<decltype(packed), decltype(kv), decltype(gamma), decltype(cos)>(
        packed.data(), kv.data(), gamma.data(), cos.data(), sin.data(), 1);
    computed();
    store_vec<uint8_t, 1, 544>(data<uint8_t>(args, WINDOW) + slot * 544, packed);
}

// --- Stage 3: RoPE tail C2V consumer ---
__aicore__ inline void preload_rope_angles(Args args)
{
    Vec<float, 8, 32> cos, sin;
    load_vec<float, 8, 32>(cos, 20480, data<float>(args, COSINE));
    load_vec<float, 8, 32>(sin, 22528, data<float>(args, SINE));
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(LocalContract::Events::k3));
}

__aicore__ inline void query_rope(Args args, int block)
{
    const int col = qb_column(block);
    Vec<BF, 8, 128> rounded;
    Vec<float, 8, 32> cos, sin;
    TASSIGN(rounded, 16384);
    TASSIGN(cos, 20480);
    TASSIGN(sin, 22528);
    QBPipe pipe(nullptr, QueryPipeUb, 0);
    Vec<float, 8, 128> raw;
    TPOP<QBPipe, decltype(raw), ONE>(pipe, raw);
    wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(LocalContract::Events::k3));
    draftQueryRopeVF<decltype(raw), decltype(cos), decltype(rounded)>(rounded.data(), raw.data(), cos.data(), sin.data());
    TFREE<QBPipe, ONE>(pipe);
    computed();
    store_vec<BF, 8, 128, 4096>(data<BF>(args, QUERY) + col, rounded);
}

// Each lane owns 96 consecutive physical IDs, split at page boundaries.
// The two halves never write the same 16-row L1 fractal.
constexpr int DIM = 512;
constexpr int KEY_HALF = 96;
constexpr int RAW_UB = LocalContract::Ub::kRaw;
constexpr int NZ_UB = 168 * 1024;
constexpr int GATHER_ID_UB = 204 * 1024;
static_assert(RAW_UB + KEY_HALF * 544 <= NZ_UB);
static_assert(NZ_UB + 2 * 17408 <= GATHER_ID_UB);
static_assert(GATHER_ID_UB + 192 * 4 <= 240 * 1024);
using NzChunk = Tile<TileType::Vec, BF, 16, DIM, BLayout::ColMajor, 16, DIM, SLayout::RowMajor, 512,
                     PadValue::Null, CompactMode::RowPlusOne>;
__aicore__ inline void window_run(__gm__ uint8_t* cache, int slot, int base, int rows)
{
    if (rows <= 0) return;
    Tile<TileType::Vec, uint8_t, KEY_HALF, 544, BLayout::RowMajor, -1, 544> raw(rows);
    TASSIGN(raw, base);
    using ShapeT = Shape<1, 1, 1, -1, 544>;
    using Pitch = pto::Stride<KEY_HALF * 544, KEY_HALF * 544, KEY_HALF * 544, 544, 1>;
    GlobalTensor<uint8_t, ShapeT, Pitch> src(cache + int64_t{slot} * 544, ShapeT(1, 1, 1, rows, 544), Pitch());
    TLOAD(raw, src);
}

using HalfIndices = Vec<int32_t, 1, KEY_HALF>;

// The scalar address and vector validity mask must refer to the same
// completed UB image. Reject an invalid physical page before issuing DMA.
__aicore__ inline void gather_run(__gm__ uint8_t* cache, int slot, int offset, int rows, unsigned pages)
{
    if ((static_cast<unsigned>(slot) >> 7) >= pages || (slot & 127) + rows > 128) trap();
    window_run(cache, slot, RAW_UB + offset * 544, rows);
}

#ifdef DSPARK_BOUND_EMBED
__aicore__ inline void gather_pages(__gm__ uint8_t* cache, HalfIndices& image, int first, int lane, unsigned pages)
{
    if (first <= 0) return;
    const int prefix = first > 128 ? first - 128 : 0;
    const int start = prefix + lane * KEY_HALF;
    const int live = first - start + kSpecDraftTokens;
    const int count = live < KEY_HALF ? live : KEY_HALF;
    for (int offset = 0; offset < count;) {
        const int slot = image.GetValue(offset);
        // Negative pages skip a logical run, even if the next page is live.
        const int left = 128 - ((start + offset) & 127);
        const int n = left < count - offset ? left : count - offset;
        if (slot >= 0) gather_run(cache, slot, offset, n, pages);
        offset += n;
    }
}
#else
__aicore__ inline void gather_pages(__gm__ uint8_t* cache, HalfIndices& image, unsigned pages)
{
    // Without the first query position, discover runs from explicit IDs.
    for (int offset = 0; offset < KEY_HALF;) {
        const int slot = image.GetValue(offset);
        if (slot < 0) {
            ++offset;
            continue;
        }
        const int left = 128 - (slot & 127);
        int n = left < KEY_HALF - offset ? left : KEY_HALF - offset;
        if (image.GetValue(offset + n - 1) != slot + n - 1) n = 1;
        gather_run(cache, slot, offset, n, pages);
        offset += n;
    }
}
#endif

__aicore__ __attribute__((noinline, minsize)) void finish_and_decode_kv(Args args, int row, int lane)
{
    auto* ids = data<int32_t>(args, WINDOW_INDICES) + row * 192 + lane * KEY_HALF;
    HalfIndices image;
    load_vec<int32_t, 1, KEY_HALF>(image, GATHER_ID_UB, ids);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    const auto pages = reinterpret_cast<__gm__ Tensor*>(args[WINDOW])->shapes[1];
#ifdef DSPARK_BOUND_EMBED
    // First is immutable input from the completed target task.
    const int first = ld_dev(draft_group::input<uint32_t>(args.raw, draft_group::First), 0);
#endif
    // Index metadata is immutable. Fetch it ahead of the KV writers,
    // then gate the actual cache reads behind all seven publications.
    mega_sync::aiv_wait<WindowRows, PIPE_MTE2>();
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
#ifdef DSPARK_BOUND_EMBED
    gather_pages(data<uint8_t>(args, WINDOW), image, first, lane, pages);
#else
    gather_pages(data<uint8_t>(args, WINDOW), image, pages);
#endif
    loaded();
    set_ctrl(sbitset1(get_ctrl(), 60));
    // WindowFree is consumed only by the two lanes of each window cluster.
    wait_intra_block(PIPE_MTE3, WindowFree);
    NzChunk nz[2];
    TASSIGN(nz[0], NZ_UB);
    TASSIGN(nz[1], NZ_UB + 17408);
    set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(LocalContract::Events::k5));
    set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(LocalContract::Events::k6));
    for (int c = 0; c < 6; ++c) {
        const int slot = c & 1;
        const auto ev = static_cast<event_t>(5 + slot);
        Vec<int32_t, 1, 16> cid;
        Vec<uint8_t, 16, 544> raw_rows;
        TASSIGN(cid, GATHER_ID_UB + (c * 16) * static_cast<int>(sizeof(int32_t)));
        TASSIGN(raw_rows, RAW_UB + c * 16 * 544);
        wait_flag(PIPE_MTE3, PIPE_V, ev);
        sparse_dequant::decode_nz<false, NzChunk, decltype(raw_rows), decltype(cid)>(
            nz[slot].data(), raw_rows.data(), cid.data());
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        const int index = lane * 6 + c;
        Tile<TileType::Mat, BF, 64, DIM, BLayout::ColMajor, 64, DIM, SLayout::RowMajor> kv_l1;
        TASSIGN(kv_l1, fast::WindowKeys + (index / 4) * 65536);
        TINSERT(kv_l1, nz[slot], (index % 4) * 16, 0);
        set_flag(PIPE_MTE3, PIPE_V, ev);
    }
    wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(LocalContract::Events::k5));
    wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(LocalContract::Events::k6));
}

__aicore__ inline void run_vec(Args args, int block, int lane)
{
    const auto saved = get_ctrl();
    set_ctrl(sbitset0(saved, 60));
    const bool win_pub = lane == 1 && window_writer(block);
    const bool coeff = lane == 1 && coeff_owner(block);
    const bool norm = lane == 0 ? norm_owner_v0(block) : norm_owner_v1(block);
    if (!win_pub) mega_sync::aiv_signal<WindowRows>();
    if (win_pub) preload_window_pub(args, block - 16);
    if (lane == 0) {
        if (is_rope_tail(block)) preload_rope_angles(args);
    }
    if (win_pub) wait_intra_block(PIPE_MTE2, RawLocal);
    if (norm) {
        // The shared row kernel consumes RawLocal, including on the padding owner.
        query_norm_quant_row<RawLocal>(data<BF>(args, Q_NORM), data<BF>(args, Q_PROJ),
                                       data<int8_t>(args, QB_X), data<uint8_t>(args, QB_SX),
                                       lane == 0 ? 7 : block - 24, kSpecDraftTokens);
        set_intra_block(PIPE_MTE3, NormReady);
    } else if (win_pub) {
        publish_window_row(args, block - 16);
        mega_sync::aiv_signal<WindowRows>();
    }
    if (lane == 0) {
        if (is_rope_tail(block)) {
            query_rope(args, block);
            set_intra_block(PIPE_MTE3, QueryReady);
        }
    } else if (coeff) {
        wait_intra_block(PIPE_MTE2, HcProjReady);
        packed_sinkhorn<4>(args, (block - 8) * 4);
    }
    if (window_owner(block)) {
        finish_and_decode_kv(args, block, lane);
        set_intra_block(PIPE_MTE3, WindowKvReady);
        attend_draft<fast::WindowProb, true>(args, block, lane);
        fast::pack_heads(args, block, lane);
    } else {
        mega_sync::aiv_wait<WindowRows, PIPE_MTE2>();
        if (block == 13) fast::pack_heads(args, kSpecDraftTokens, lane);
    }
    set_ctrl(sbitset1(get_ctrl(), 60));
    fast::project_output(args, block, lane);
    set_ctrl(saved);
}
}  // namespace dsv41_k7::draft::reuse_mla
#endif
