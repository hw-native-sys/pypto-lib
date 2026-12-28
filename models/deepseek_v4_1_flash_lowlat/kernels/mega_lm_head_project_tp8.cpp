// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// TP8 BF16 LM head with 4-slot K=256 continuous cross-tile ring, double L0C, and fused AIV modes:
//   mode 0: direct projection X_NORM -> OUT (AIVs exit immediately)
//   mode 1: target greedy fused (hc_head_norm overlapped with weight preload -> projection ->
//           inline per-tile AIV0 argmax -> 32-cluster fold + 8-rank exchange + verify + row-0 publish)
//   mode 2: draft fused (hc_head_norm_store overlapped with weight preload -> projection -> OUT)
//   mode 3: mode 1 + fused L39 MoE one-hop mesh all-reduce & HC-post (writes X_HC + ws->norm_x)
//   mode 4: mode 2 + fused Draft-L2 MoE one-hop mesh all-reduce & HC-post (writes COLLAPSED_OUT + ws->norm_x)
// Launch 32 mixed clusters with sync_start=True (zero SYNCALL).
#include "dspark_width.hpp"
#define MEGA_SYNC_ONLY
#include "mega_tp8_args.hpp"
#undef MEGA_SYNC_ONLY
#include <cstdint>
#include <pto/pto-inst.hpp>
#include "tensor.h"
#include "intrinsic.h"
#include "mega_reuse_qkv_vf.hpp"

using namespace pto;
#ifdef K7_TARGET_TAP
#include "pure_k7_draft/target_schedule.hpp"
#endif

namespace {
using Args = __gm__ int64_t*;
using BF = bfloat16_t;

#ifdef K7_TARGET_TAP
enum Arg {
    W, NORM_WEIGHT, ACTIVE_WIDTHS, SLOT_IDS, GENERATIONS,
    MESH_RESIDUAL, MESH_PARTIAL, MESH_HC_MIX,
    TAPS, TAP_WEIGHT, TAP_SCALE, TAP_NORM, CONTEXT_WEIGHT, CONTEXT_SCALE, EMBEDDING_WEIGHT, MESH_WINDOW, MESH_SIGNAL,
    STATE_TOKENS, STATE_META, X_HC, WINNERS_WIN, LOGITS_WIN, SIGNAL,
    DECISIONS, WORKSPACE, CONTEXT_WS, ACCEPT_IDS, ACCEPT_COUNTS, SAMPLED,
    LAST_SAMPLED, ANCHORS, QUERY_POS,
    WIN_CTX, LOGITS_CTX, SIG_CTX, MESH_WIN_CTX, MESH_SIG_CTX, RANK, FIXED, BANKS, TABLE_PAGES
};
static_assert(WORKSPACE == 24 && CONTEXT_WS == 25 && WIN_CTX == 32 && BANKS == 39);
#elif defined(DSPARK_FUSED_FRAME)
using namespace fused_tail;
using Arg = WaveArg;
constexpr Arg X_NORM = DRAFT_X_HC, X_HC = DRAFT_X_HC, PRE_MIX = DRAFT_PRE_MIX;
constexpr Arg NORM_WEIGHT = FINAL_NORM, W = LM_WEIGHT, OUT = BASE_SHARD, COLLAPSED_OUT = HEAD_HIDDEN;
#else
enum Arg {
    // In (0..13)
    X_NORM,
    W,
    PRE_MIX,
    NORM_WEIGHT,
    ACTIVE_WIDTHS,
    SLOT_IDS,
    GENERATIONS,
    STATE_TOKENS,
    STATE_META,
    MESH_RESIDUAL,
    MESH_PARTIAL,
    MESH_HC_MIX,
    MESH_WINDOW,
    MESH_SIGNAL,
    // InOut (14..17)
    X_HC,
    WINNERS_WIN,
    LOGITS_WIN,
    SIGNAL,
    // Out (18..21)
    OUT,
    COLLAPSED_OUT,
    DECISIONS,
    WORKSPACE,
    // Scalar (22..29)
    WIN_CTX,
    LOGITS_CTX,
    SIG_CTX,
    MESH_WIN_CTX,
    MESH_SIG_CTX,
    RANK,
    MESH_EPOCH,
    MODE
};
static_assert(X_NORM == 0 && MESH_RESIDUAL == 9 && X_HC == 14 && WINNERS_WIN == 15);
static_assert(OUT == 18 && WORKSPACE == 21 && WIN_CTX == 22 && MESH_WIN_CTX == 25 && MODE == 29);
#endif

constexpr int M = 16;
constexpr int K = 5120;
constexpr int HC_MULT = 4;
constexpr int TP = 8;
constexpr int VOCAB = 129280;
constexpr int WIDTH = VOCAB / TP; // 16160
constexpr int N_TILE = 128;
constexpr int FULL_TILES = WIDTH / N_TILE; // 126
constexpr int TAIL = WIDTH % N_TILE;       // 32
constexpr int TARGET_ROWS = dspark::WIDTH + 1;
constexpr int DRAFT_ROWS = dspark::WIDTH;
constexpr int WINNER_WORDS = 16;
constexpr int32_t NO_TOKEN = 2147483647;
constexpr uint32_t NEG_INF_BITS = 0xFF800000u;

// FFTS and intra-block ticket IDs (100% single-generation drained before kernel exit).
constexpr uint16_t LM_AIV_X_READY = 0;
constexpr uint16_t LM_AIV_LOCAL_DONE = 1;
constexpr uint16_t LM_AIV_FOLD_DONE = 2;
constexpr uint16_t LM_AIV_MESH_READY = 3;
constexpr uint16_t LM_AIV_MESH_DONE = 4;
constexpr int LM_LOCAL_X_READY = 0;    // V0 -> C (all 32)
constexpr int LM_LOCAL_TILE_BASE = 4;  // C -> V0 (4, 5, 6, 7 for iter 0..3; zero reuse!)

struct Workspace {
    BF norm_x[M * K];             // 163,840 B (512-B multiple)
    BF collapsed[M * K];          // 163,840 B (512-B multiple)
    uint64_t cluster_win[8][32];  // 2,048 B   (512-B multiple)
    uint64_t local_win[64];       // 512 B     (512-B multiple)
};
static_assert(sizeof(Workspace) == 330240);
static_assert(sizeof(Workspace) + 511 <= 360448);

template <class T>
__aicore__ inline __gm__ T* tensor_data(Args args, Arg arg) {
    auto tensor = reinterpret_cast<__gm__ Tensor*>(args[arg]);
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

__aicore__ inline int64_t row_stride(Args args, Arg arg) {
    return reinterpret_cast<__gm__ Tensor*>(args[arg])->strides[0];
}

__aicore__ inline __gm__ Workspace* workspace_ptr(Args args) {
    auto base = reinterpret_cast<uint64_t>(tensor_data<uint8_t>(args, WORKSPACE));
    return reinterpret_cast<__gm__ Workspace*>((base + 511) & ~uint64_t(511));
}

template <class T, int R, int C, int Pitch = C>
using ND = GlobalTensor<T, Shape<1, 1, 1, R, C>, pto::Stride<R * Pitch, R * Pitch, R * Pitch, Pitch, 1>>;

#if defined(__DAV_CUBE__)
constexpr int K_STAGE = 256;
constexpr int STAGES = K / K_STAGE; // 20
constexpr int RING_SLOTS = 5;
constexpr int X_BYTES = M * K * sizeof(BF);                // 163,840 B
constexpr int X_STAGE_BYTES = M * K_STAGE * sizeof(BF);    // 8,192 B
constexpr int B_SLOT_BYTES = K_STAGE * N_TILE * sizeof(BF); // 65,536 B
constexpr int ACC_BYTES = M * N_TILE * sizeof(float);      // 8,192 B
constexpr int L0A_BYTES = M * 256 * sizeof(BF);            // 8,192 B
constexpr int L0B_BYTES = 128 * N_TILE * sizeof(BF);       // 32,768 B
static_assert(FULL_TILES == 126 && TAIL == 32);
static_assert(STAGES == 20 && STAGES * X_STAGE_BYTES == X_BYTES);
static_assert(X_BYTES + RING_SLOTS * B_SLOT_BYTES <= 512 * 1024);
static_assert(2 * ACC_BYTES <= 256 * 1024);
static_assert(2 * L0A_BYTES <= 65536 && 2 * L0B_BYTES <= 65536);

template <int R, int C>
using Mat = Tile<TileType::Mat, BF, R, C, BLayout::ColMajor, R, C, SLayout::RowMajor>;

__aicore__ inline void tile_info(int worker, int workers, int iter, int& tile, bool& is_tail) {
    tile = worker + iter * workers;
    is_tail = (tile == FULL_TILES);
}

__aicore__ inline int cluster_tile_count(int worker, int workers) {
    int total = FULL_TILES + 1; // 127 tiles (0..125 N128, 126 N32)
    return worker < total ? (total - 1 - worker) / workers + 1 : 0;
}

// Balanced Draft schedule from the K=7 native head.
__aicore__ inline int balanced_tile_count(int worker) {
    if (worker < 22)
        return 4;
    if (worker < 25)
        return 6;
    return 5;
}

__aicore__ inline void balanced_tile_info(int worker, int iter, int& col, int& width) {
    constexpr int N128_COLS = 118 * 128;
    constexpr int N64_COLS = N128_COLS + 10 * 64;
    if (iter < 3) {
        col = (iter * 32 + worker) * 128;
        width = 128;
    } else if (iter == 3 && worker < 22) {
        col = (96 + worker) * 128;
        width = 128;
    } else if (iter == 3) {
        col = N128_COLS + (worker - 22) * 64;
        width = 64;
    } else if (iter == 4) {
        col = N64_COLS + (worker - 22) * 32;
        width = 32;
    } else {
        col = N64_COLS + (10 + worker - 22) * 32;
        width = 32;
    }
}

template <int N>
__aicore__ inline void load_w_stage(__gm__ BF* weight, int col, int stage, int slot) {
    using NZ = GlobalTensor<BF, Shape<1, N / 16, K_STAGE / 16, 16, 16>,
                            pto::Stride<K * WIDTH, K * 16, 256, 16, 1>, Layout::NZ>;
    NZ src(weight + static_cast<int64_t>(col) * K + static_cast<int64_t>(stage) * K_STAGE * 16);
    Mat<K_STAGE, N> w;
    TASSIGN(w, X_BYTES + slot * B_SLOT_BYTES);
    TLOAD<pto::TLoadL2Hint::NotAllocKeep>(w, src);
}

template <int LiveRows>
__aicore__ inline void load_x_stage(__gm__ BF* x_gm, int stage) {
    Tile<TileType::Mat, BF, M, K_STAGE, BLayout::ColMajor, LiveRows, K_STAGE, SLayout::RowMajor> x_stage;
    TASSIGN(x_stage, stage * X_STAGE_BYTES);
    ND<BF, LiveRows, K_STAGE, K> x_src(x_gm + stage * K_STAGE);
    TLOAD(x_stage, x_src);
}

template <int N, bool ShortK = false>
__aicore__ inline void compute_stage(Mat<M, K>& x, int stage, int slot, int acc_bank, event_t acc_ev) {
    // Preserve both reduction widths used by the reference BF16 projection (128 for N128, 256 for N32).
    constexpr int K_SUB = N == TAIL && !ShortK ? 256 : 128;
    constexpr int STEPS = K_STAGE / K_SUB;
    static_assert(STEPS * K_SUB == K_STAGE);
    static_assert(M * K_SUB * sizeof(BF) <= L0A_BYTES && K_SUB * N * sizeof(BF) <= L0B_BYTES);
    Mat<K_STAGE, N> w;
    TASSIGN(w, X_BYTES + slot * B_SLOT_BYTES);
    Tile<TileType::Acc, float, M, N, BLayout::ColMajor, M, N, SLayout::RowMajor, 1024> acc;
    TASSIGN(acc, acc_bank * ACC_BYTES);
#pragma unroll
    for (int step = 0; step < STEPS; ++step) {
        const int bank = step & 1;
        const auto flag = static_cast<event_t>(bank);
        const int k = stage * K_STAGE + step * K_SUB;
        Tile<TileType::Left, BF, M, K_SUB, BLayout::ColMajor, M, K_SUB, SLayout::RowMajor> a;
        Tile<TileType::Right, BF, K_SUB, N, BLayout::RowMajor, K_SUB, N, SLayout::ColMajor> b;
        TASSIGN(a, bank * L0A_BYTES);
        TASSIGN(b, bank * L0B_BYTES);
        wait_flag(PIPE_M, PIPE_MTE1, flag);
        TEXTRACT(a, x, 0, k);
        TEXTRACT(b, w, step * K_SUB, 0);
        set_flag(PIPE_MTE1, PIPE_M, flag);
        wait_flag(PIPE_MTE1, PIPE_M, flag);
        if (k == 0) {
            wait_flag(PIPE_FIX, PIPE_M, acc_ev);
            TMATMUL(acc, a, b);
        } else {
            TMATMUL_ACC(acc, acc, a, b);
        }
        set_flag(PIPE_M, PIPE_MTE1, flag);
    }
}

template <int N, int LiveRows, bool SignalAiv, bool Tap>
__aicore__ inline void store_tile(__gm__ BF* out, int col, int iter, int acc_bank, event_t acc_ev) {
    set_flag(PIPE_M, PIPE_FIX, acc_ev);
    wait_flag(PIPE_M, PIPE_FIX, acc_ev);
    Tile<TileType::Acc, float, M, N, BLayout::ColMajor, LiveRows, N, SLayout::RowMajor, 1024> acc;
    TASSIGN(acc, acc_bank * ACC_BYTES);
#ifdef K7_TARGET_TAP
    static_assert(Tap && SignalAiv && LiveRows == 8);
    Tile<TileType::Vec, BF, LiveRows, N> tile;
    TASSIGN(tile, tap_schedule::raw(iter));
    TEXTRACT<decltype(tile), decltype(acc), AccToVecMode::SingleModeVec0>(tile, acc, 0, 0);
#else
    ND<BF, LiveRows, N, WIDTH> dst(out + col);
    TSTORE(dst, acc);
#endif
    if constexpr (SignalAiv)
        set_intra_block(PIPE_FIX, LM_LOCAL_TILE_BASE + iter);
    set_flag(PIPE_FIX, PIPE_M, acc_ev);
}

template <bool Primed, int LiveRows, bool SignalAiv, bool Tap = false>
__aicore__ inline void cube_project(Args args, int worker, int workers) {
#ifdef K7_TARGET_TAP
    auto x_gm = workspace_ptr(args)->norm_x;
    auto weight = tensor_data<BF>(args, W);
    __gm__ BF* out = nullptr;
    const int num_tiles = tap_schedule::tiles(worker);
#else
    auto x_gm = Primed ? workspace_ptr(args)->norm_x : tensor_data<BF>(args, X_NORM);
    auto weight = tensor_data<BF>(args, W);
    auto out = tensor_data<BF>(args, OUT);
    const int num_tiles = SignalAiv ? cluster_tile_count(worker, workers) : balanced_tile_count(worker);
#endif
    const int total_steps = num_tiles * STAGES;

    Mat<M, K> x;
    TASSIGN(x, 0);

    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID5);

    // Every cluster's first tile (iter == 0) has tile = worker < 32 < 126, so width == N_TILE.
    if constexpr (Primed) {
        for (int s = 0; s < RING_SLOTS; ++s) {
            load_w_stage<N_TILE>(weight, worker * N_TILE, s, s);
            set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(s));
        }
        mega_sync::aic_wait_aiv0<LM_LOCAL_X_READY, PIPE_MTE2>();
        load_x_stage<LiveRows>(x_gm, 0);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
        for (int s = 1; s < RING_SLOTS; ++s)
            load_x_stage<LiveRows>(x_gm, s);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
    } else {
        for (int s = 0; s < RING_SLOTS; ++s) {
            load_x_stage<LiveRows>(x_gm, s);
            load_w_stage<N_TILE>(weight, worker * N_TILE, s, s);
            set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(s));
        }
    }

    int slot = 0;
    for (int idx = 0; idx < total_steps; ++idx) {
        const int iter = idx / STAGES;
        const int stage = idx - iter * STAGES;
        const int acc_bank = iter & 1;
        const auto acc_ev = static_cast<event_t>(4 + acc_bank);
        int tile = 0;
        int tile_col = 0;
        int tile_width = N_TILE;
        bool is_tail = false;
#ifdef K7_TARGET_TAP
        tap_schedule::at(worker, iter, tile_col, tile_width);
#else
        if constexpr (SignalAiv) {
            tile_info(worker, workers, iter, tile, is_tail);
            tile_col = tile * N_TILE;
            tile_width = is_tail ? TAIL : N_TILE;
        } else {
            balanced_tile_info(worker, iter, tile_col, tile_width);
            is_tail = tile_width == TAIL;
        }
#endif

        wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
        if constexpr (Primed) {
            if (idx == 0)
                wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
            else if (idx == 1)
                wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
        }

        if (tile_width == 128)
            compute_stage<128>(x, stage, slot, acc_bank, acc_ev);
        else if (tile_width == 64)
            compute_stage<64>(x, stage, slot, acc_bank, acc_ev);
#ifdef K7_TARGET_TAP
        // Only the original final N32 panel used K256. Preserve K128
        // on the new N32 slices cut from the full vocabulary tiles.
        else if (tile_col != WIDTH - TAIL)
            compute_stage<TAIL, true>(x, stage, slot, acc_bank, acc_ev);
#endif
        else
            compute_stage<TAIL>(x, stage, slot, acc_bank, acc_ev);

        const int next_idx = idx + RING_SLOTS;
        if (next_idx < total_steps) {
            set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(slot));
            wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(slot));
            const int n_iter = next_idx / STAGES;
            const int n_stage = next_idx - n_iter * STAGES;
            int n_tile = 0;
            int n_col = 0;
            int n_width = N_TILE;
            bool n_tail = false;
#ifdef K7_TARGET_TAP
            tap_schedule::at(worker, n_iter, n_col, n_width);
#else
            if constexpr (SignalAiv) {
                tile_info(worker, workers, n_iter, n_tile, n_tail);
                n_col = n_tile * N_TILE;
                n_width = n_tail ? TAIL : N_TILE;
            } else {
                balanced_tile_info(worker, n_iter, n_col, n_width);
                n_tail = n_width == TAIL;
            }
#endif
            if (n_iter == 0)
                load_x_stage<LiveRows>(x_gm, n_stage);
            if (n_width == 128)
                load_w_stage<128>(weight, n_col, n_stage, slot);
            else if (n_width == 64)
                load_w_stage<64>(weight, n_col, n_stage, slot);
            else
                load_w_stage<TAIL>(weight, n_col, n_stage, slot);
            set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
        }

        if (stage == STAGES - 1) {
            if (tile_width == 128)
                store_tile<128, LiveRows, SignalAiv, Tap>(out, tile_col, iter, acc_bank, acc_ev);
            else if (tile_width == 64)
                store_tile<64, LiveRows, SignalAiv, Tap>(out, tile_col, iter, acc_bank, acc_ev);
            else
                store_tile<TAIL, LiveRows, SignalAiv, Tap>(out, tile_col, iter, acc_bank, acc_ev);
        }
        if (++slot == RING_SLOTS)
            slot = 0;
    }

    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID5);
}
#endif

#if defined(__DAV_VEC__)
template <class T, int R, int C>
using Vec = Tile<TileType::Vec, T, R, C>;

__aicore__ inline void flush_line(__gm__ void* ptr) {
    dcci(ptr, cache_line_t::SINGLE_CACHE_LINE);
}

template <class T>
__aicore__ inline T fresh(__gm__ T* ptr) {
#ifdef K7_TARGET_TAP
    static_assert(sizeof(T) == 4);
    return static_cast<T>(ld_dev(reinterpret_cast<__gm__ uint32_t*>(ptr), 0));
#else
    flush_line((__gm__ void*)ptr);
    return *reinterpret_cast<volatile __gm__ T*>(ptr);
#endif
}

using mega_sync::peer_address;
using mega_sync::refresh_peers;

// NaN-safe per-row argmax over a [TARGET_ROWS, N] BF16 tile (N in {32, 128}), lowest global ID on ties.
template <int N, class TileT, class ResT>
__tf__ PTO_INTERNAL OP_NAME(TROWARGMAX) OP_TYPE(reduce)
void tileRowMaxVF(typename ResT::TileDType __out__ res_arg, typename TileT::TileDType __in__ tile_arg,
                  int32_t base_token) {
    auto src = (__ubuf__ BF*)__cce_get_tile_ptr(tile_arg);
    auto dst = (__ubuf__ uint32_t*)__cce_get_tile_ptr(res_arg);
    __VEC_SCOPE__ {
        const MaskReg all = pset_b32(PAT_ALL);
        const MaskReg live = (N == 32) ? pset_b32(PAT_VL32) : all;
        const MaskReg one = pset_b32(PAT_VL1);
        vector_u32 neg_bits;
        vbr(neg_bits, NEG_INF_BITS);
        vector_f32 neg_inf = (vector_f32&)neg_bits;
        vector_s32 no_tok;
        vbr(no_tok, NO_TOKEN);
        vector_s32 ids0;
        vci(ids0, base_token, INC_ORDER);
        vector_s32 ids1;
        if constexpr (N == 128)
            vadds(ids1, ids0, 64, all, MODE_ZEROING);

        for (uint16_t r = 0; r < static_cast<uint16_t>(TARGET_ROWS); ++r) {
            const uint32_t row_off = static_cast<uint32_t>(r) * static_cast<uint32_t>(N);
            vector_bf16 raw0;
            vector_f32 val0, best;
            vector_s32 winner;
            MaskReg ok0;
            vlds(raw0, src, row_off, UNPK_B16);
            vcvt(val0, raw0, all, PART_EVEN);
            vcmp_eq(ok0, val0, val0, live);
            vsel(best, val0, neg_inf, ok0);
            vsel(winner, ids0, no_tok, ok0);

            if constexpr (N == 128) {
                vector_bf16 raw1;
                vector_f32 val1;
                MaskReg ok1, was_nan, higher;
                vlds(raw1, src, row_off + 64u, UNPK_B16);
                vcvt(val1, raw1, all, PART_EVEN);
                vcmp_eq(ok1, val1, val1, all);
                vcmp_eq(was_nan, winner, no_tok, ok1);
                vsel(best, val1, best, was_nan);
                vsel(winner, ids1, winner, was_nan);
                vcmp_gt(higher, val1, best, ok1);
                vsel(best, val1, best, higher);
                vsel(winner, ids1, winner, higher);
            }

            vector_f32 peak, level;
            vector_s32 cand, first;
            MaskReg ties;
            vcmax(peak, best, live, MODE_ZEROING);
            vdup(level, peak, live, POS_LOWEST, MODE_ZEROING);
            vcmp_eq(ties, best, level, live);
            vsel(cand, winner, no_tok, ties);
            vcmin(first, cand, live, MODE_ZEROING);
            vsts((vector_u32&)peak, dst, r * 2u, ONEPT_B32, one);
            vsts((vector_u32&)first, dst, r * 2u + 1u, ONEPT_B32, one);
        }
    }
}

__aicore__ inline void merge_winner(float& best_v, int32_t& best_id, float cand_v, int32_t cand_id) {
    if (cand_id == NO_TOKEN)
        return;
    if (best_id == NO_TOKEN || cand_v > best_v || (cand_v == best_v && cand_id < best_id)) {
        best_v = cand_v;
        best_id = cand_id;
    }
}

__aicore__ inline uint64_t pack_winner(float score, int32_t token) {
    return (static_cast<uint64_t>(__builtin_bit_cast(uint32_t, score)) << 32) |
           static_cast<uint32_t>(token);
}

#ifndef K7_TARGET_TAP
__aicore__ inline void run_hc_head_norm(Args args, int v, int active_rows, bool store_collapsed) {
    auto ws = workspace_ptr(args);
    if (v < active_rows) {
        constexpr int X_HC_UB = 0;           // 81,920 B
        constexpr int GAMMA_UB = 81920;      // 10,240 B
        constexpr int PRE_UB = 92160;        // 32 B -> pad to 92,672
        constexpr int COLLAPSED_UB = 92672;  // 10,240 B
        constexpr int FP32_UB = 102912;      // 20,480 B
        constexpr int OUT_UB = 123392;       // 10,240 B
        static_assert(OUT_UB + K * sizeof(BF) <= 240 * 1024);

        Vec<float, HC_MULT, K> x_hc;
        Vec<BF, 1, K> gamma, collapsed, out;
        Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, HC_MULT> pre;
        Vec<float, 1, K> f32;
        TASSIGN(x_hc, X_HC_UB);
        TASSIGN(gamma, GAMMA_UB);
        TASSIGN(pre, PRE_UB);
        TASSIGN(collapsed, COLLAPSED_UB);
        TASSIGN(f32, FP32_UB);
        TASSIGN(out, OUT_UB);

        mega_sync::load_vec<float, HC_MULT, K>(x_hc, X_HC_UB, tensor_data<float>(args, X_HC) + static_cast<int64_t>(v) * HC_MULT * K);
        mega_sync::load_vec<BF, 1, K>(gamma, GAMMA_UB, tensor_data<BF>(args, NORM_WEIGHT));
        mega_sync::load_vec<float, 1, HC_MULT>(pre, PRE_UB, tensor_data<float>(args, PRE_MIX) + static_cast<int64_t>(v) * HC_MULT);
        mega_sync::loaded();

        collapseStreamsVF<decltype(x_hc), decltype(pre), decltype(f32), true, decltype(collapsed)>(
            f32.data(), x_hc.data(), pre.data(), collapsed.data());
        rowRmsNorm5120VF<decltype(f32), decltype(out), true>(out.data(), f32.data(), f32.data(), gamma.data());
        mega_sync::computed();

        if (store_collapsed)
            mega_sync::store_vec<BF, 1, K>(tensor_data<BF>(args, COLLAPSED_OUT) + static_cast<int64_t>(v) * K, collapsed);
        mega_sync::store_vec<BF, 1, K>(ws->norm_x + static_cast<int64_t>(v) * K, out);
        mega_sync::drain_mte3<EVENT_ID0>();
    } else if (v < M) {
        Vec<BF, 1, K> zero;
        TASSIGN(zero, 0);
        TEXPANDS(zero, static_cast<BF>(0.0f));
        mega_sync::computed();
        mega_sync::store_vec<BF, 1, K>(ws->norm_x + static_cast<int64_t>(v) * K, zero);
        mega_sync::drain_mte3<EVENT_ID0>();
    }
}

#endif
#include "pure_k7_draft/head_mesh.hpp"

template <bool WriteXhc, bool StoreCollapsed>
__aicore__ inline void run_fused_mesh_head_norm(Args args, int v, int active_rows) {
    auto ws = workspace_ptr(args);
    const int rank = static_cast<int>(args[RANK]);
#ifdef K7_TARGET_TAP
    constexpr int epoch = 81;
#elif defined(DSPARK_FUSED_FRAME)
    constexpr int epoch = 88;
#else
    const int epoch = static_cast<int>(args[MESH_EPOCH]);
#endif
    const int laneRow = ((epoch - 1) & 1) * 128;
    head_mesh<LM_AIV_MESH_READY>(
        v, rank, epoch, args[MESH_WIN_CTX], tensor_data<BF>(args, MESH_PARTIAL),
        tensor_data<BF>(args, MESH_WINDOW), tensor_data<int32_t>(args, MESH_SIGNAL));

    if (v < 60) {
        const int row_group = v / 20;
        const int col = (v % 20) * 256;
        auto mix = tensor_data<float>(args, MESH_HC_MIX);
        auto win = tensor_data<BF>(args, MESH_WINDOW);
        auto res = tensor_data<float>(args, MESH_RESIDUAL);
        auto xhc = tensor_data<float>(args, X_HC);
#ifdef K7_TARGET_TAP
        static_assert(!StoreCollapsed);
        __gm__ BF* col_out = nullptr;
#else
        auto col_out = tensor_data<BF>(args, COLLAPSED_OUT);
#endif
        if (row_group < 2)
            mesh_hc_post_strip<3, true, WriteXhc, StoreCollapsed>(mix, win, res, xhc, ws->collapsed, col_out, row_group * 3, col, laneRow);
        else if (active_rows >= 8)
            mesh_hc_post_strip<2, true, WriteXhc, StoreCollapsed>(mix, win, res, xhc, ws->collapsed, col_out, 6, col, laneRow);
        else
            mesh_hc_post_strip<1, true, WriteXhc, StoreCollapsed>(mix, win, res, xhc, ws->collapsed, col_out, 6, col, laneRow);
    } else {
        // Overlap pad-row zeroing of ws->norm_x onto idle AIVs 60..63 during mesh_hc_collapse.
        Vec<BF, 1, K> zero;
        TASSIGN(zero, 0);
        TEXPANDS(zero, static_cast<BF>(0.0f));
        mega_sync::computed();
        for (int r = active_rows + (v - 60); r < M; r += 4)
            mega_sync::store_vec<BF, 1, K>(ws->norm_x + static_cast<int64_t>(r) * K, zero);
        mega_sync::drain_mte3<EVENT_ID7>();
    }
    mega_sync::aiv_signal<LM_AIV_MESH_DONE>();
    mega_sync::aiv_wait<LM_AIV_MESH_DONE, PIPE_MTE2>();

    // Stage 0B: per-row folded-square Newton RMSNorm from ws->collapsed -> ws->norm_x.
    if (v < active_rows) {
        Vec<BF, 1, K> col_bf, gamma, out;
        Vec<float, 1, K> f32;
        TASSIGN(f32, 20480);
        TASSIGN(out, 40960);
        mega_sync::load_vec<BF, 1, K>(col_bf, 0, ws->collapsed + static_cast<int64_t>(v) * K);
        mega_sync::load_vec<BF, 1, K>(gamma, 10240, tensor_data<BF>(args, NORM_WEIGHT));
        mega_sync::loaded();
        TCVT(f32, col_bf, RoundMode::CAST_NONE);
        rowRmsNorm5120VF<decltype(f32), decltype(out), true>(out.data(), f32.data(), f32.data(), gamma.data());
        mega_sync::computed();
        mega_sync::store_vec<BF, 1, K>(ws->norm_x + static_cast<int64_t>(v) * K, out);
        mega_sync::drain_mte3<EVENT_ID0>();
    }
}

#ifndef DSPARK_FUSED_FRAME
#ifdef K7_TARGET_TAP
// A whole tagged score/token is a single publication. The peer's tap
// grant already retired the clear for this rank and row. Each sender
// owns one row for every destination, including the local reduction.
constexpr uint32_t WinnerReady = 1u << 31;
static_assert(NO_TOKEN < WinnerReady && VOCAB < NO_TOKEN);
__aicore__ inline __gm__ uint64_t* winner_slot(Args args, int sender, int row) {
    auto* records = tensor_data<int32_t>(args, WINNERS_WIN);
    return reinterpret_cast<__gm__ uint64_t*>(
        records + (sender * TARGET_ROWS + row) * row_stride(args, WINNERS_WIN));
}

__aicore__ inline int32_t exchange_row(Args args, int row, int rank, uint64_t local) {
    auto* src = winner_slot(args, rank, row);
#pragma unroll
    for (int i = 1; i < TP; ++i)
        st_dev(local | WinnerReady, peer_address(src, args[WIN_CTX], rank ^ i), 0);
    dsb(DSB_DDR);

    float score = __builtin_bit_cast(float, static_cast<uint32_t>(local >> 32));
    int32_t token = static_cast<int32_t>(local);
    uint64_t words[TP - 1];
    for (unsigned polls = 0;; ++polls) {
        uint32_t ready = WinnerReady;
#pragma unroll
        for (int i = 1; i < TP; ++i) {
            words[i - 1] = ld_dev(winner_slot(args, rank ^ i, row), 0);
            ready &= static_cast<uint32_t>(words[i - 1]);
        }
        if (ready) break;
        if (polls == 8000000) trap();
    }
#pragma unroll
    for (int i = 0; i < TP - 1; ++i)
        merge_winner(score, token, __builtin_bit_cast(float, static_cast<uint32_t>(words[i] >> 32)),
                     static_cast<int32_t>(words[i] & ~WinnerReady));
    return token == NO_TOKEN ? 0 : token;
}
#endif

__aicore__ inline void finish_greedy(Args args, int v, int rank, __gm__ Workspace* ws,
                                     __gm__ BF* shard, uint32_t phase) {
#ifdef K7_TARGET_TAP
    // Winners can launch independently once all panel stores retire.
    int32_t best_id = 0;
    if (v < TARGET_ROWS) {
        mega_sync::refresh_all_peers(args[WIN_CTX]);
        dsb(DSB_DDR);
    }
#endif
    mega_sync::aiv_wait<LM_AIV_LOCAL_DONE, PIPE_MTE2>();
    if (v < TARGET_ROWS) {
        // Fold 32 cluster winners for row v into ws->local_win[v].
        Vec<uint32_t, 1, 64> pairs;
        TASSIGN(pairs, 0);
        ND<uint32_t, 1, 64> src(reinterpret_cast<__gm__ uint32_t*>(ws->cluster_win[v]));
        TLOAD<pto::TLoadL2Hint::NotAllocKeep>(pairs, src);
        Vec<uint32_t, 1, 8> winner;
        TASSIGN(winner, 256);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        foldWinnerPairsVF<decltype(pairs), decltype(winner)>(winner.data(), pairs.data());
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        const uint64_t word = (uint64_t(winner.GetValue(1)) << 32) | winner.GetValue(0);
#ifdef K7_TARGET_TAP
        best_id = exchange_row(args, v, rank, word);
    }
#else
        st_dev(word, &ws->local_win[v], 0);
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        mega_sync::aiv_signal_after_scalar<LM_AIV_FOLD_DONE>();
    } else {
        mega_sync::aiv_signal<LM_AIV_FOLD_DONE>();
    }
#endif

    if (v >= 8) {
#ifdef K7_TARGET_TAP
        // Forty independent copies cover the first row while the eight
        // winner reducers exchange their records on the other window.
        constexpr int Chunk = 3232;
        static_assert(5 * Chunk == WIDTH && 8 + TP * 5 <= 64);
        if (v < 8 + TP * 5) {
            const int peer = (v - 8) / 5, offset = (v - 8) % 5 * Chunk;
            Vec<BF, 1, Chunk> row;
            mega_sync::load_vec<BF, 1, Chunk>(row, 0, shard + offset);
            auto* dst = tensor_data<BF>(args, LOGITS_WIN) + rank * WIDTH + offset;
            if (peer != rank) {
                refresh_peers(args[LOGITS_CTX], rank, peer);
                dsb(DSB_DDR);
                dst = peer_address(dst, args[LOGITS_CTX], peer);
            }
            PtoSetWaitFlag<PIPE_MTE2, PIPE_MTE3>();
            mega_sync::store_vec<BF, 1, Chunk>(dst, row);
        }
#else
        if (v < 8 + TP) {
            // Publish row 0 BF16 shard to all 8 peers' LOGITS_WIN completely in parallel with
            // AIVs 0..7's WINNERS_WIN HCCS exchange + verification (never stalls WINNERS_WIN!).
            constexpr int PUB_TILE = 3232;
            constexpr int PUB_CHUNKS = WIDTH / PUB_TILE;
            static_assert(PUB_CHUNKS * PUB_TILE == WIDTH);
            const int peer = v - 8;
            auto logits_win = tensor_data<BF>(args, LOGITS_WIN);
            __gm__ BF* dst_base = logits_win + rank * WIDTH;
            if (peer != rank) {
                refresh_peers(args[LOGITS_CTX], rank, peer);
                dsb(DSB_DDR);
                dst_base = peer_address(logits_win, args[LOGITS_CTX], peer) + rank * WIDTH;
            }
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
            for (int c = 0; c < PUB_CHUNKS; ++c) {
                const int bank = c & 1;
                const auto ev = static_cast<event_t>(bank);
                Vec<BF, 1, PUB_TILE> chunk;
                TASSIGN(chunk, bank * 8192);
                wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
                ND<BF, 1, PUB_TILE> src(shard + c * PUB_TILE);
                TLOAD(chunk, src);
                set_flag(PIPE_MTE2, PIPE_MTE3, ev);
                wait_flag(PIPE_MTE2, PIPE_MTE3, ev);
                ND<BF, 1, PUB_TILE> dst(dst_base + c * PUB_TILE);
                TSTORE(dst, chunk);
                set_flag(PIPE_MTE3, PIPE_MTE2, ev);
            }
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
            set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
            dsb(DSB_DDR);
        }
        mega_sync::aiv_wait<LM_AIV_FOLD_DONE, PIPE_MTE3>();
#endif
        return;
    }

#ifndef K7_TARGET_TAP
    // AIVs 0..7 wait for local fold, publish local_win via direct st_dev to 7 remote peers,
    // then wait & verify rows 0..TARGET_ROWS-1 (zero TNOTIFY / zero cache flush).
    mega_sync::aiv_wait<LM_AIV_FOLD_DONE, PIPE_S>();
    dsb(DSB_DDR);
    auto win_gm = tensor_data<int32_t>(args, WINNERS_WIN);
    auto sig_gm = tensor_data<int32_t>(args, SIGNAL);
    const int64_t win_stride = row_stride(args, WINNERS_WIN);
    const int64_t sig_stride = row_stride(args, SIGNAL);

    if (v < TP - 1) {
        const int peer = v >= rank ? v + 1 : v;
        refresh_peers(args[WIN_CTX], rank, peer);
        refresh_peers(args[SIG_CTX], rank, peer);
        dsb(DSB_DDR);
        auto remote_win = peer_address(win_gm, args[WIN_CTX], peer) +
                          static_cast<int64_t>(rank) * TARGET_ROWS * win_stride;
        for (int r = 0; r < TARGET_ROWS; ++r) {
            uint64_t word = ld_dev(&ws->local_win[r], 0);
            st_dev(word, reinterpret_cast<__gm__ uint64_t*>(remote_win + r * win_stride), 0);
        }
        dsb(DSB_DDR);
        auto remote_sig = reinterpret_cast<__gm__ uint32_t*>(
            peer_address(sig_gm, args[SIG_CTX], peer) + static_cast<int64_t>(rank) * sig_stride);
        st_dev(phase, remote_sig, 0);
        dsb(DSB_DDR);
    }

    if (v < TARGET_ROWS) {
        for (int p = 0; p < TP; ++p) {
            if (p == rank)
                continue;
            auto local_sig = reinterpret_cast<__gm__ uint32_t*>(
                sig_gm + static_cast<int64_t>(p) * sig_stride);
            while (ld_dev(local_sig, 0) < phase) {}
        }
        dsb(DSB_DDR);

        uint64_t local_word = ld_dev(&ws->local_win[v], 0);
        float best_v = __builtin_bit_cast(float, static_cast<uint32_t>(local_word >> 32));
        int32_t best_id = static_cast<int32_t>(static_cast<uint32_t>(local_word));
        for (int p = 0; p < TP; ++p) {
            if (p == rank)
                continue;
            auto rec = reinterpret_cast<__gm__ uint64_t*>(
                win_gm + (static_cast<int64_t>(p) * TARGET_ROWS + v) * win_stride);
            uint64_t word = ld_dev(rec, 0);
            float cv = __builtin_bit_cast(float, static_cast<uint32_t>(word >> 32));
            int32_t cid = static_cast<int32_t>(static_cast<uint32_t>(word));
            merge_winner(best_v, best_id, cv, cid);
        }
        if (best_id == NO_TOKEN)
            best_id = 0;
#else
    {
#endif
        const int32_t width = fresh(tensor_data<int32_t>(args, ACTIVE_WIDTHS));
        const int32_t live_rows = width > 1 ? width : 1;
        if (v < live_rows) {
            int32_t flag = 0;
            const int32_t slot = fresh(tensor_data<int32_t>(args, SLOT_IDS));
            if (slot == 0 && v < width - 1) {
                auto meta = tensor_data<int32_t>(args, STATE_META);
                auto tokens = tensor_data<int64_t>(args, STATE_TOKENS);
#ifdef K7_TARGET_TAP
                if (fresh(meta + 1) == fresh(tensor_data<int32_t>(args, GENERATIONS))) {
                    const int32_t proposal = static_cast<int32_t>(
                        ld_dev(reinterpret_cast<__gm__ uint64_t*>(tokens + v + 1), 0));
#else
                flush_line(meta);
                if (meta[1] == fresh(tensor_data<int32_t>(args, GENERATIONS))) {
                    flush_line(tokens);
                    flush_line(tokens + TARGET_ROWS - 1);
                    const int32_t proposal = static_cast<int32_t>(tokens[v + 1]);
#endif
                    flag = (best_id == proposal) ? 1 : -1;
                }
            }
            Vec<int32_t, 1, 8> dec;
            TASSIGN(dec, 4096);
            TEXPANDS(dec, int32_t{0});
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            dec.SetValue(0, best_id);
            dec.SetValue(1, flag);
            set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
            ND<int32_t, 1, 8> dec_dst(tensor_data<int32_t>(args, DECISIONS) + v * 8);
            TSTORE(dec_dst, dec);
        }
    }
}

#ifndef K7_TARGET_TAP
template <int N>
__aicore__ inline void scan_logit_tile(__gm__ BF* shard, int tile, int32_t base_tok, Vec<uint32_t, 1, 16>& res) {
    Vec<BF, TARGET_ROWS, N> buf;
    TASSIGN(buf, 0);
    ND<BF, TARGET_ROWS, N, WIDTH> src(shard + tile * N_TILE);
    TLOAD(buf, src);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    tileRowMaxVF<N, decltype(buf), Vec<uint32_t, 1, 16>>(res.data(), buf.data(), base_tok);
}

__aicore__ inline void aiv_greedy(Args args, int worker, int workers, int lane, bool fuse_mesh) {
    const int v = worker * 2 + lane;
    const int rank = static_cast<int>(args[RANK]);
    auto ws = workspace_ptr(args);

    // Stage 0: Compute hc_head_norm (and optional fused L39 mesh) into ws->norm_x overlapped
    // with Cube's first 4 cold weight slabs.
    if (fuse_mesh) {
        if constexpr (dspark::WIDTH == 7)
            run_fused_mesh_head_norm<true, false>(args, v, TARGET_ROWS);
        else
            run_hc_head_norm(args, v, TARGET_ROWS, false);
    } else {
        run_hc_head_norm(args, v, TARGET_ROWS, false);
    }
    mega_sync::aiv_signal<LM_AIV_X_READY>();
    mega_sync::aiv_forward_to_aic<LM_AIV_X_READY, LM_LOCAL_X_READY>(lane == 0);

    // Stage 1: Lane 0 of each cluster computes running per-row argmax as Cube retires each tile.
    if (lane == 0) {
        auto shard = tensor_data<BF>(args, OUT);
        const int num_tiles = worker < (FULL_TILES + 1) ? (FULL_TILES - worker) / workers + 1 : 0;
        float best_val[TARGET_ROWS];
        int32_t best_id[TARGET_ROWS];
        for (int r = 0; r < TARGET_ROWS; ++r) {
            best_val[r] = __builtin_bit_cast(float, NEG_INF_BITS);
            best_id[r] = NO_TOKEN;
        }
        constexpr int TILE_UB = 0;    // max 8 * 128 * 2 = 2,048 B
        constexpr int RES_UB = 4096;  // 16 * 4 = 64 B
        Vec<uint32_t, 1, 16> res;
        TASSIGN(res, RES_UB);

        for (int iter = 0; iter < num_tiles; ++iter) {
            const int tile = worker + iter * workers;
            const int32_t base_tok = rank * WIDTH + tile * N_TILE;
            wait_intra_block(PIPE_MTE2, LM_LOCAL_TILE_BASE + iter);
            if (tile == FULL_TILES)
                scan_logit_tile<TAIL>(shard, tile, base_tok, res);
            else
                scan_logit_tile<N_TILE>(shard, tile, base_tok, res);
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            for (int r = 0; r < TARGET_ROWS; ++r) {
                float cv = __builtin_bit_cast(float, res.GetValue(r * 2));
                int32_t cid = static_cast<int32_t>(res.GetValue(r * 2 + 1));
                merge_winner(best_val[r], best_id[r], cv, cid);
            }
            set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        }
        for (int r = 0; r < TARGET_ROWS; ++r)
            st_dev(pack_winner(best_val[r], best_id[r]), &ws->cluster_win[r][worker], 0);
        mega_sync::aiv_signal_after_scalar<LM_AIV_LOCAL_DONE>();
    } else {
        mega_sync::aiv_signal<LM_AIV_LOCAL_DONE>();
    }

    finish_greedy(args, v, rank, ws, tensor_data<BF>(args, OUT), 1);
}
#endif
#endif
#endif
} // namespace

#if !defined(K7_TARGET_TAP) && !defined(DSPARK_FUSED_FRAME)
extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    set_atomic_none();
    const int worker = get_block_idx(args);
    const int workers = get_block_num(args);
    const int mode = static_cast<int>(args[MODE]);
#if defined(__DAV_CUBE__)
    const auto saved = get_ctrl();
    set_ctrl(sbitset0(saved, pto::MAD_MODE_BIT));
    // Modes 1..4 alternate target and draft. Keep the dispatch free
    // of relocatable jump tables even for the standalone entry point.
    if (mode < 1 || mode > 4)
        cube_project<false, M, false>(args, worker, workers);
    else if (mode & 1)
        cube_project<true, TARGET_ROWS, true>(args, worker, workers);
    else
        cube_project<true, DRAFT_ROWS, false>(args, worker, workers);
    set_ctrl(saved);
#elif defined(__DAV_VEC__)
    if (mode == 0)
        return;
    set_mask_norm();
    set_vector_mask(-1, -1);
    set_ctrl(sbitset0(get_ctrl(), 60));
    const int lane = get_sub_block_id(args);
    if (mode == 1 || mode == 3) {
        aiv_greedy(args, worker, workers, lane, mode == 3);
    } else if (mode == 2 || mode == 4) {
        if (mode == 4) {
            if constexpr (dspark::WIDTH == 7)
                run_fused_mesh_head_norm<false, true>(args, worker * 2 + lane, DRAFT_ROWS);
            else
                run_hc_head_norm(args, worker * 2 + lane, DRAFT_ROWS, true);
        } else {
            run_hc_head_norm(args, worker * 2 + lane, DRAFT_ROWS, true);
        }
        mega_sync::aiv_signal<LM_AIV_X_READY>();
        mega_sync::aiv_forward_to_aic<LM_AIV_X_READY, LM_LOCAL_X_READY>(lane == 0);
    }
#endif
    pipe_barrier(PIPE_ALL);
}
#endif
