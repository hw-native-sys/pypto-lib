// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

namespace tap_schedule {
static_assert(TARGET_ROWS == 8 && TP == 8 && K == 5120);

#ifdef __DAV_CUBE__
__aicore__ inline void cube(Args args, int worker, int rank) {
    static_assert(Verification::TileReady == LM_LOCAL_TILE_BASE);
    auto* weights = tensor_data<BF>(args, W);
    head_projection::prime<true>(weights, worker);
    if (worker >= First) {
        context::run_main_proj<Panel>(args, rank * (32 - First) + worker - First);
        PtoSetWaitFlag<PIPE_MTE1, PIPE_MTE2>(EVENT_ID7, EVENT_ID7);
    }
    mega_sync::aic_signal<TapDone>();
    const bool gather_owner = unsigned(worker - First) < TP;
    if (gather_owner) mega_sync::aic_forward_to_aiv<TapDone, TapReady>();
    mega_sync::aic_wait_aiv0<LM_LOCAL_X_READY, PIPE_MTE2>();
    head_projection::project(workspace_ptr(args)->norm_x, weights, worker, Verification{});
    if (!gather_owner) mega_sync::aic_wait<TapDone, PIPE_FIX>();
    const int panel = kv_panel(worker);
    if (panel >= 0) {
        PtoSetWaitFlag<PIPE_MTE1, PIPE_MTE2>(EVENT_ID7, EVENT_ID7);
        context::run_kv_proj_3layers<false>(args, panel, static_cast<int>(args[BANKS]));
    }
}
#else

// Epoch 81 uses the two-bank mesh, leaving its direct HC slot free.
// All eight senders (including self) publish disjoint 640-column slices.
constexpr int GatherRow = 256 + 2 * (81 - 1) * 16;
static_assert(GatherRow + TARGET_ROWS <= 256 + 2 * 81 * 16);

__aicore__ inline void send_slice(Args args, __gm__ BF* gathered, int peer, int rank) {
    Vec<BF, TARGET_ROWS, Shard> local;
    const int col = rank * Shard;
    auto* projected = context::v_ws<BF>(args, context::PROJ_BF16);
    mega_sync::load_vec<BF, TARGET_ROWS, Shard, K>(local, 0, projected + col);
    if (peer != rank) {
        // The outgoing slice also grants access to our inbound column.
        // No peer sends winners before receiving every slice.
#pragma unroll
        for (int r = 0; r < TARGET_ROWS; ++r) st_dev(uint64_t{0}, winner_slot(args, peer, r), 0);
        dsb(DSB_DDR);
        gathered = peer_address(gathered, args[MESH_WIN_CTX], peer);
    }
    PtoSetWaitFlag<PIPE_MTE2, PIPE_MTE3>();
    mega_sync::store_vec<BF, TARGET_ROWS, Shard, K>(gathered + col, local);
    PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
    dsb(DSB_DDR);
    if (peer != rank) {
        auto* signal = tensor_data<uint32_t>(args, SIGNAL) + rank * row_stride(args, SIGNAL);
        st_dev(uint32_t{1}, peer_address(signal, args[SIG_CTX], peer), 0);
        dsb(DSB_DDR);
    }
}

__aicore__ inline void gather(Args args, int worker, int lane, int rank) {
    const int index = worker - First;
    auto* gathered = tensor_data<BF>(args, MESH_WINDOW) + GatherRow * K;
    if (unsigned(index) < TP) {
        if (lane) {
            wait_intra_block(PIPE_MTE2, TapReady);
            send_slice(args, gathered, rank ^ index, rank);
        } else {
            wait_intra_block(PIPE_S, TapReady);
            if (index < TP - 1) {
                const int peer = rank ^ (index + 1);
                auto* signal = tensor_data<uint32_t>(args, SIGNAL) + peer * row_stride(args, SIGNAL);
                for (unsigned polls = 0; ld_dev(signal, 0) < 1; ++polls)
                    if (polls == 8000000) trap();
            }
        }
        mega_sync::aiv_signal_after_scalar<GatherDone>();
        mega_sync::aiv_wait<GatherDone, PIPE_MTE2>();
        if (!lane)
            context::run_ctx_rms_norm(args, index, TARGET_ROWS, TAP_NORM, gathered);
        mega_sync::aiv_signal<NormDone>();
    } else {
        mega_sync::aiv_signal<GatherDone>();
        mega_sync::aiv_signal<NormDone>();
        mega_sync::aiv_wait<GatherDone, PIPE_MTE3>();
    }
    mega_sync::aiv_forward_to_aic<NormDone, ContextReady>(!lane && kv_panel(worker) >= 0);
}

// V0 owns up to four non-overlapping BF16 tiles. Only the first row is
// needed outside the rank. The other seven go directly to the argmax.
template <int N>
__aicore__ inline void scan(__gm__ Workspace* ws, int tile, int col, int rank, Vec<uint32_t, 1, 16>& res) {
    Vec<BF, TARGET_ROWS, N> logits;
    TASSIGN(logits, Verification::raw(tile));
    wait_intra_block(PIPE_V, LM_LOCAL_TILE_BASE + tile);
    tileRowMaxVF<N, decltype(logits), Vec<uint32_t, 1, 16>>(res.data(), logits.data(), rank * WIDTH + col);
    Vec<BF, 1, N> first;
    TASSIGN(first, Verification::raw(tile));
    mega_sync::computed();
    mega_sync::store_vec<BF, 1, N>(ws->collapsed + col, first);
}

using TileWinners = Vec<uint32_t, 4, 16>;
using RankRows = Vec<uint32_t, 8, 8>;

// Each tile stores eight [score,id] pairs. Fold the eight rows together
// and emit [id,score] at a 32-byte pitch for the strided MTE3 store.
__tf__ __aicore__ inline void fold_tiles(TileWinners::TileDType __in__ scores_arg,
                                         RankRows::TileDType __out__ rows_arg, uint16_t count) {
    auto* scores = reinterpret_cast<__ubuf__ uint32_t*>(__cce_get_tile_ptr(scores_arg));
    auto* rows = reinterpret_cast<__ubuf__ uint32_t*>(__cce_get_tile_ptr(rows_arg));
    __VEC_SCOPE__ {
        mem_bar(VST_VLD);
        const auto live = pset_b32(PAT_VL8);
        vector_u32 lane, even, odd, stride, ids;
        vector_f32 best;
        vci((vector_s32&)lane, 0, INC_ORDER);
        vshls(even, lane, 1u, live, MODE_ZEROING);
        vadds(odd, even, 1u, live, MODE_ZEROING);
        vshls(stride, lane, 3u, live, MODE_ZEROING);
        vgather2((vector_u32&)best, scores, even, live);
        vgather2(ids, scores, odd, live);
#pragma clang loop unroll(disable)
        for (uint16_t tile = 1; tile < count; ++tile) {
            vector_f32 value;
            vector_u32 token;
            MaskReg better, ties, earlier;
            vgather2((vector_u32&)value, scores + tile * 16, even, live);
            vgather2(token, scores + tile * 16, odd, live);
            // A valid negative infinity also beats a NaN-only tile.
            vcmp_gt(better, value, best, live);
            vcmp_eq(ties, value, best, live);
            vcmp_lt(earlier, token, ids, ties);
            por(better, better, earlier, live);
            vsel(best, value, best, better);
            vsel(ids, token, ids, better);
        }
        vscatter(ids, rows, stride, live);
        vscatter((vector_u32&)best, rows + 1, stride, live);
    }
}

__aicore__ inline void local_winners(__gm__ Workspace* ws, int worker, int rank) {
    const int count = head_projection::tiles(true, worker);
    for (int tile = 0; tile < count; ++tile) {
        const auto slice = head_projection::slice(true, worker, tile);
        Vec<uint32_t, 1, 16> result;
        TASSIGN(result, ScoreUb + tile * 64);
        if (slice.width == 128) scan<128>(ws, tile, slice.col, rank, result);
        else scan<32>(ws, tile, slice.col, rank, result);
    }
    TileWinners partial;
    RankRows rows;
    TASSIGN(partial, ScoreUb);
    TASSIGN(rows, WinnerUb);
    fold_tiles(partial.data(), rows.data(), count);
    mega_sync::computed();
    pto_copy_ubuf_to_gm_align_v2(reinterpret_cast<__gm__ uint8_t*>(&ws->cluster_win[0][worker]),
        reinterpret_cast<__ubuf__ uint8_t*>(rows.data()), 0, TARGET_ROWS, 8, 0, 32 * 8, 32);
}

// Epoch 82 has no direct HC producer. Its first two rows are private
// until the group consumes them. One sender handles both rows when
// the two tokens are on the same rank, then advances its phase once.
constexpr int Noise = 128799, Sender = 48;
constexpr int AnchorUb = 144 * 1024, NoiseUb = AnchorUb + K * sizeof(BF);
static_assert(Noise / WIDTH == 7 && Noise % WIDTH == 15679);
static_assert(WinnerUb + 256 <= AnchorUb && NoiseUb + K * sizeof(BF) <= 240 * 1024);

__aicore__ inline void distribute_embedding(Args args, int v, int rank) {
    const bool live = ld_dev(tensor_data<uint32_t>(args, QUERY_POS), 0) && args[TABLE_PAGES] >= 2;
    const int anchor = live ? static_cast<int>(ld_dev(tensor_data<uint64_t>(args, ANCHORS), 0)) : 0;
    const int noise = live ? Noise : 0;
    if (static_cast<unsigned>(anchor) >= VOCAB) trap();
    auto* phase = tensor_data<uint32_t>(args, SIGNAL);
    const int stride = row_stride(args, SIGNAL);
    if (v >= TP) {
        const int owner = (v == TP ? anchor : noise) / WIDTH;
        if (owner != rank) {
            for (unsigned polls = 0; ld_dev(phase + owner * stride, 0) < 3; ++polls)
                if (polls == 8000000) trap();
            dsb(DSB_DDR);
        }
        return;
    }
    if (anchor / WIDTH != rank && noise / WIDTH != rank) return;
    auto* rows = tensor_data<BF>(args, MESH_WINDOW) + context::draft_group::EmbeddingRow * K;
    if (v != rank) {
        rows = peer_address(rows, args[MESH_WIN_CTX], v);
    }
    // Inactive requests use row zero for both destinations. The single
    // MTE2 receipt covers any earlier noise read on this sender as well.
    Vec<BF, 1, K> anchor_row, noise_row;
    if (anchor / WIDTH == rank) {
        auto* source = tensor_data<BF>(args, EMBEDDING_WEIGHT) + (anchor % WIDTH) * K;
        mega_sync::load_vec<BF, 1, K>(anchor_row, AnchorUb, source);
    }
    PtoSetWaitFlag<PIPE_MTE2, PIPE_MTE3>();
    if (anchor / WIDTH == rank) mega_sync::store_vec<BF, 1, K>(rows, anchor_row);
    if (noise / WIDTH == rank) {
        TASSIGN(noise_row, live ? NoiseUb : AnchorUb);
        mega_sync::store_vec<BF, 1, K>(rows + K, noise_row);
    }
    PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
    dsb(DSB_DDR);
    if (v != rank) {
        st_dev(uint32_t{3}, peer_address(phase + rank * stride, args[SIG_CTX], v), 0);
        dsb(DSB_DDR);
    }
}

__aicore__ inline void vector(Args args, int worker, int lane, int rank) {
    const int v = 2 * worker + lane;
    auto* ws = workspace_ptr(args);
    run_fused_mesh_head_norm<true, false>(args, v, TARGET_ROWS);
    mega_sync::aiv_signal<LM_AIV_X_READY>();
    // Quantization of the captured input is independent of head RMS.
    if (v >= 8 && v < 48) context::run_dspark_quant(args, v - 8, TARGET_ROWS);
    mega_sync::aiv_signal<QuantDone>();
    mega_sync::aiv_forward_to_aic<LM_AIV_X_READY, LM_LOCAL_X_READY>(lane == 0);
    mega_sync::aiv_forward_to_aic<QuantDone, InputReady>(!lane && worker >= First);
    gather(args, worker, lane, rank);
    const int sender = v - Sender;
    if (rank == Noise / WIDTH && unsigned(sender) < TP) {
        Vec<BF, 1, K> row;
        auto* source = tensor_data<BF>(args, EMBEDDING_WEIGHT) + (Noise % WIDTH) * K;
        mega_sync::load_vec<BF, 1, K>(row, NoiseUb, source);
    }
    // One table stripe per V1 while V0 consumes the vocabulary tiles.
    if (!lane) local_winners(ws, worker, rank);
    else context::prepare_digit_table(args, worker);
    mega_sync::aiv_signal<LM_AIV_LOCAL_DONE>();
    finish_greedy(args, v, rank, ws, ws->collapsed, 2);
    // The decision readers must retire before V0 mutates the slot.
    mega_sync::aiv_signal<DecisionsDone>();
    constexpr int AnchorReady = 9;
    if (!v) {
        auto* context_base = context::v_ws<uint8_t>(args, context::MAIN_PAYLOAD);
        auto* window = reinterpret_cast<__gm__ uint64_t*>(context_base + context::draft_group::AcceptedWindow);
        accept(args, window, []() __aicore__ {
            mega_sync::aiv_wait<DecisionsDone, PIPE_S>();
            dsb(DSB_DDR);
        }, []() __aicore__ {
            PtoSetWaitFlag<PIPE_S, PIPE_MTE3>();
            mega_sync::aiv_signal<AnchorReady>();
        });
    } else {
        mega_sync::aiv_signal<AnchorReady>();
        mega_sync::aiv_wait<DecisionsDone, PIPE_MTE3>();
        if (v >= 10 && v < 14) {
            auto* progress = tensor_data<int32_t>(args, MESH_SIGNAL) + (4 + v - 10) * 32;
            dcci(progress, SINGLE_CACHE_LINE);
            atomicAdd(progress, 7);
            dcci(progress, SINGLE_CACHE_LINE);
            dsb(DSB_DDR);
        }
    }
    if (sender >= 0 && sender < TP + 2) {
        mega_sync::aiv_wait<AnchorReady, PIPE_S>();
        dsb(DSB_DDR);
        distribute_embedding(args, sender, rank);
    } else {
        mega_sync::aiv_wait<AnchorReady, PIPE_MTE3>();
    }
}
#endif
} // namespace tap_schedule
