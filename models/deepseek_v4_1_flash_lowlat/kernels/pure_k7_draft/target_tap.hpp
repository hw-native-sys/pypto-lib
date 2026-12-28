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
    if (worker < First) {
        mega_sync::aic_signal<TapDone>();
    } else {
        // The ten tap owners take a shorter vocabulary stripe. They
        // retire their last L1 reads before the five LM slots replace it.
        wait_intra_block(PIPE_MTE2, InputReady);
        context::run_main_proj<Panel>(args, rank * 10 + worker - First);
        PtoSetWaitFlag<PIPE_MTE1, PIPE_MTE2>(EVENT_ID7, EVENT_ID7);
        mega_sync::aic_signal<TapDone>();
        mega_sync::aic_forward_to_aiv<TapDone, TapReady>();
    }
    cube_project<true, TARGET_ROWS, true, true>(args, worker, 32);
    if (worker < First) mega_sync::aic_wait<TapDone, PIPE_FIX>();
    const int panel = kv_panel(worker);
    if (panel >= 0) {
        PtoSetWaitFlag<PIPE_MTE1, PIPE_MTE2>(EVENT_ID7, EVENT_ID7);
        wait_intra_block(PIPE_MTE2, ContextReady);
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
        refresh_peers(args[MESH_WIN_CTX], rank, peer);
        refresh_peers(args[SIG_CTX], rank, peer);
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
    if (index >= 0) {
        if (lane) {
            wait_intra_block(PIPE_MTE2, TapReady);
            if (index < TP) send_slice(args, gathered, rank ^ index, rank);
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
        if (!lane && index < TP)
            context::run_ctx_rms_norm(args, index, TARGET_ROWS, TAP_NORM, gathered);
        mega_sync::aiv_signal<NormDone>();
    } else {
        mega_sync::aiv_signal<GatherDone>();
        mega_sync::aiv_signal<NormDone>();
        mega_sync::aiv_wait<GatherDone, PIPE_MTE3>();
    }
    mega_sync::aiv_forward_to_aic<NormDone, ContextReady>(!lane && kv_panel(worker) >= 0);
}

// V0 owns up to six non-overlapping BF16 tiles. Only the first row is
// needed outside the rank. The other seven go directly to the argmax.
template <int N>
__aicore__ inline void scan(__gm__ Workspace* ws, int tile, int col, int rank, Vec<uint32_t, 1, 16>& res) {
    Vec<BF, TARGET_ROWS, N> logits;
    TASSIGN(logits, raw(tile));
    wait_intra_block(PIPE_V, LM_LOCAL_TILE_BASE + tile);
    tileRowMaxVF<N, decltype(logits), Vec<uint32_t, 1, 16>>(res.data(), logits.data(), rank * WIDTH + col);
    Vec<BF, 1, N> first;
    TASSIGN(first, raw(tile));
    mega_sync::computed();
    mega_sync::store_vec<BF, 1, N>(ws->collapsed + col, first);
}

__aicore__ inline void local_winners(__gm__ Workspace* ws, int worker, int rank) {
    float best[TARGET_ROWS];
    int32_t tokens[TARGET_ROWS];
    for (int r = 0; r < TARGET_ROWS; ++r) {
        best[r] = __builtin_bit_cast(float, NEG_INF_BITS);
        tokens[r] = NO_TOKEN;
    }
    for (int tile = 0; tile < tiles(worker); ++tile) {
        int col, width;
        at(worker, tile, col, width);
        Vec<uint32_t, 1, 16> result;
        TASSIGN(result, LogitsUb + 6 * TileBytes + tile * 64);
        if (width == 128) scan<128>(ws, tile, col, rank, result);
        else if (width == 64) scan<64>(ws, tile, col, rank, result);
        else scan<32>(ws, tile, col, rank, result);
        PtoSetWaitFlag<PIPE_V, PIPE_S>();
        for (int r = 0; r < TARGET_ROWS; ++r)
            merge_winner(best[r], tokens[r], __builtin_bit_cast(float, result.GetValue(2 * r)),
                         static_cast<int32_t>(result.GetValue(2 * r + 1)));
    }
    for (int r = 0; r < TARGET_ROWS; ++r)
        st_dev(pack_winner(best[r], tokens[r]), &ws->cluster_win[r][worker], 0);
}

// Epoch 82 has no direct HC producer. Its first two rows are private
// until the group consumes them. One sender handles both rows when
// the two tokens are on the same rank, then advances its phase once.
__aicore__ inline void distribute_embedding(Args args, int v, int rank) {
    constexpr int Noise = 128799;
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
    for (int i = 0; i < 2; ++i) {
        const int id = i ? noise : anchor;
        if (id / WIDTH != rank) continue;
        Vec<BF, 1, K> row;
        auto* source = tensor_data<BF>(args, EMBEDDING_WEIGHT) + (id % WIDTH) * K;
        mega_sync::load_vec<BF, 1, K>(row, i * K * 2, source);
        PtoSetWaitFlag<PIPE_MTE2, PIPE_MTE3>();
        mega_sync::store_vec<BF, 1, K>(rows + i * K, row);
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
    mega_sync::aiv_forward_to_aic<LM_AIV_X_READY, LM_LOCAL_X_READY>(lane == 0);

    // V8..47 can quantize the captured rows while V0..7 normalize.
    if (v >= 8 && v < 48) context::run_dspark_quant(args, v - 8, TARGET_ROWS);
    mega_sync::aiv_signal<QuantDone>();
    mega_sync::aiv_forward_to_aic<QuantDone, InputReady>(!lane && worker >= First);
    gather(args, worker, lane, rank);
    if (!lane) {
        local_winners(ws, worker, rank);
        mega_sync::aiv_signal_after_scalar<LM_AIV_LOCAL_DONE>();
    } else {
        mega_sync::aiv_signal<LM_AIV_LOCAL_DONE>();
    }
    finish_greedy(args, v, rank, ws, ws->collapsed, 2);
    // The decision readers must retire before V0 mutates the slot.
    // Ten spare lanes refresh their peer views during this join.
    mega_sync::aiv_signal<DecisionsDone>();
    constexpr int AnchorReady = 9, Sender = 48;
    const int sender = v - Sender;
    if (sender >= 0 && sender < TP && sender != rank) {
        refresh_peers(args[MESH_WIN_CTX], rank, sender);
        refresh_peers(args[SIG_CTX], rank, sender);
        dsb(DSB_DDR);
    }
    if (!v) {
        mega_sync::aiv_wait<DecisionsDone, PIPE_S>();
        dsb(DSB_DDR);
        accept(args, []() __aicore__ {
            mega_sync::aiv_signal_after_scalar<AnchorReady>();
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
