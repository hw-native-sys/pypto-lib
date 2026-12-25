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
#include "mega_sync.hpp"
#include <cstdint>
#include <pto/pto-inst.hpp>
#include "tensor.h"
#include "intrinsic.h"

using namespace pto;

namespace {
using Args = __gm__ int64_t*;
using BF = bfloat16_t;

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

template <int N>
__aicore__ inline void load_w_stage(__gm__ BF* weight, int tile, int stage, int slot) {
    using NZ = GlobalTensor<BF, Shape<1, N / 16, K_STAGE / 16, 16, 16>,
                            pto::Stride<K * WIDTH, K * 16, 256, 16, 1>, Layout::NZ>;
    NZ src(weight + static_cast<int64_t>(tile) * N_TILE * K + static_cast<int64_t>(stage) * K_STAGE * 16);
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

template <int N>
__aicore__ inline void compute_stage(Mat<M, K>& x, int stage, int slot, int acc_bank, event_t acc_ev) {
    // Preserve both reduction widths used by the reference BF16 projection (128 for N128, 256 for N32).
    constexpr int K_SUB = N == TAIL ? 256 : 128;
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

template <int N, int LiveRows, bool SignalAiv>
__aicore__ inline void store_tile(__gm__ BF* out, int tile, int iter, int acc_bank, event_t acc_ev) {
    set_flag(PIPE_M, PIPE_FIX, acc_ev);
    wait_flag(PIPE_M, PIPE_FIX, acc_ev);
    Tile<TileType::Acc, float, M, N, BLayout::ColMajor, LiveRows, N, SLayout::RowMajor, 1024> acc;
    TASSIGN(acc, acc_bank * ACC_BYTES);
    ND<BF, LiveRows, N, WIDTH> dst(out + tile * N_TILE);
    TSTORE(dst, acc);
    if constexpr (SignalAiv)
        set_intra_block(PIPE_FIX, LM_LOCAL_TILE_BASE + iter);
    set_flag(PIPE_FIX, PIPE_M, acc_ev);
}

template <bool Primed, int LiveRows, bool SignalAiv>
__aicore__ inline void cube_project(Args args, int worker, int workers) {
    auto x_gm = Primed ? workspace_ptr(args)->norm_x : tensor_data<BF>(args, X_NORM);
    auto weight = tensor_data<BF>(args, W);
    auto out = tensor_data<BF>(args, OUT);
    const int num_tiles = cluster_tile_count(worker, workers);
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
            load_w_stage<N_TILE>(weight, worker, s, s);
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
            load_w_stage<N_TILE>(weight, worker, s, s);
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
        bool is_tail = false;
        tile_info(worker, workers, iter, tile, is_tail);

        wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
        if constexpr (Primed) {
            if (idx == 0)
                wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
            else if (idx == 1)
                wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
        }

        if (is_tail)
            compute_stage<TAIL>(x, stage, slot, acc_bank, acc_ev);
        else
            compute_stage<N_TILE>(x, stage, slot, acc_bank, acc_ev);

        const int next_idx = idx + RING_SLOTS;
        if (next_idx < total_steps) {
            set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(slot));
            wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(slot));
            const int n_iter = next_idx / STAGES;
            const int n_stage = next_idx - n_iter * STAGES;
            int n_tile = 0;
            bool n_tail = false;
            tile_info(worker, workers, n_iter, n_tile, n_tail);
            if (n_iter == 0)
                load_x_stage<LiveRows>(x_gm, n_stage);
            if (n_tail)
                load_w_stage<TAIL>(weight, n_tile, n_stage, slot);
            else
                load_w_stage<N_TILE>(weight, n_tile, n_stage, slot);
            set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
        }

        if (stage == STAGES - 1) {
            if (is_tail)
                store_tile<TAIL, LiveRows, SignalAiv>(out, tile, iter, acc_bank, acc_ev);
            else
                store_tile<N_TILE, LiveRows, SignalAiv>(out, tile, iter, acc_bank, acc_ev);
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
    flush_line((__gm__ void*)ptr);
    return *reinterpret_cast<volatile __gm__ T*>(ptr);
}

__aicore__ inline void refresh_peers(int64_t handle, int rank, int peer) {
    auto ctx = reinterpret_cast<__gm__ int64_t*>(handle);
    dcci(ctx, cache_line_t::SINGLE_CACHE_LINE);
    dcci(ctx + 2 + rank, cache_line_t::SINGLE_CACHE_LINE);
    dcci(ctx + 2 + peer, cache_line_t::SINGLE_CACHE_LINE);
}

template <class T>
__aicore__ inline __gm__ T* peer_address(__gm__ T* local, int64_t handle, int peer) {
    auto ctx = reinterpret_cast<__gm__ int64_t*>(handle);
    int myRank = static_cast<int>(ctx[0]);
    int64_t delta = ctx[2 + peer] - ctx[2 + myRank];
    return local + delta / static_cast<int64_t>(sizeof(T));
}

// Collapse four FP32 HC streams into BF16 and widened FP32 (bit-exact with hc.py _hc_collapse_rows).
template <class StreamsT, class PreT, class ColT, class F32T>
__tf__ PTO_INTERNAL OP_NAME(TADD) OP_TYPE(element_wise)
void hcCollapseVF(typename ColT::TileDType __out__ col_arg, typename F32T::TileDType __out__ f32_arg,
                  typename StreamsT::TileDType __in__ x_arg, typename PreT::TileDType __in__ pre_arg) {
    auto x = (__ubuf__ float*)__cce_get_tile_ptr(x_arg);
    auto pre = (__ubuf__ float*)__cce_get_tile_ptr(pre_arg);
    auto col = (__ubuf__ BF*)__cce_get_tile_ptr(col_arg);
    auto f32 = (__ubuf__ float*)__cce_get_tile_ptr(f32_arg);
    __VEC_SCOPE__ {
        const MaskReg all = pset_b32(PAT_ALL);
        vector_f32 p0, p1, p2, p3;
        vlds(p0, pre, 0, BRC_B32);
        vlds(p1, pre, 1, BRC_B32);
        vlds(p2, pre, 2, BRC_B32);
        vlds(p3, pre, 3, BRC_B32);
        for (uint16_t c = 0; c < static_cast<uint16_t>(K / 64); ++c) {
            const uint32_t off = static_cast<uint32_t>(c) * 64u;
            vector_f32 s0, s1, s2, s3, widened;
            vector_bf16 rounded;
            vlds(s0, x, off, NORM);
            vlds(s1, x, 5120u + off, NORM);
            vlds(s2, x, 10240u + off, NORM);
            vlds(s3, x, 15360u + off, NORM);
            vmul(s0, s0, p0, all, MODE_ZEROING);
            vmul(s1, s1, p1, all, MODE_ZEROING);
            vmul(s2, s2, p2, all, MODE_ZEROING);
            vmul(s3, s3, p3, all, MODE_ZEROING);
            vadd(s0, s0, s1, all, MODE_ZEROING);
            vadd(s0, s0, s2, all, MODE_ZEROING);
            vadd(s0, s0, s3, all, MODE_ZEROING);
            vcvt(rounded, s0, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(rounded, col, off, PK_B32, all);
            vcvt(widened, rounded, all, PART_EVEN);
            vsts(widened, f32, off, NORM_B32, all);
        }
    }
}

// Folded-square RMSNorm with Newton inverse-root refinement (bit-exact with rmsnorm.py _rms_norm_rows).
template <class F32T, class GammaT, class OutT>
__tf__ PTO_INTERNAL OP_NAME(TMUL) OP_TYPE(element_wise)
void rmsNormFoldedVF(typename OutT::TileDType __out__ out_arg, typename F32T::TileDType __in__ f32_arg,
                     typename GammaT::TileDType __in__ gamma_arg) {
    auto f32 = (__ubuf__ float*)__cce_get_tile_ptr(f32_arg);
    auto gamma = (__ubuf__ BF*)__cce_get_tile_ptr(gamma_arg);
    auto out = (__ubuf__ BF*)__cce_get_tile_ptr(out_arg);
    __VEC_SCOPE__ {
        const MaskReg all = pset_b32(PAT_ALL);
        vector_u32 lane;
        vci((vector_s32&)lane, 0, INC_ORDER);
        vector_f32 partials;
        vbr(partials, 0.0f);
        // fold = 5120 * 4 / 5 = 4096 (64 chunks of 64; first 16 chunks fold in trailing 1024).
        for (uint16_t chunk = 0; chunk < 64u; ++chunk) {
            const uint32_t off = static_cast<uint32_t>(chunk) * 64u;
            vector_f32 v, sq, part;
            vlds(v, f32, off, NORM);
            vmul(sq, v, v, all, MODE_ZEROING);
            if (chunk < 16u) {
                vector_f32 vr, sqr;
                vlds(vr, f32, 4096u + off, NORM);
                vmul(sqr, vr, vr, all, MODE_ZEROING);
                vadd(sq, sq, sqr, all, MODE_ZEROING);
            }
            vcadd(part, sq, all, MODE_ZEROING);
            vdup(part, part, all, POS_LOWEST, MODE_ZEROING);
            MaskReg slot;
            vcmps_eq(slot, lane, static_cast<uint32_t>(chunk), all);
            vsel(partials, part, partials, slot);
        }
        vector_f32 total, variance, one, reciprocal, root, product, factor, inverse;
        vector_f32 negative, correction, error, half, zero;
        vcadd(total, partials, all, MODE_ZEROING);
        vdup(total, total, all, POS_LOWEST, MODE_ZEROING);
        vmuls(variance, total, 1.0f / 5120.0f, all, MODE_ZEROING);
        vadds(variance, variance, 1.0e-6f, all, MODE_ZEROING);
        vbr(one, 1.0f);
        vdiv(reciprocal, one, variance, all, MODE_ZEROING);
        vsqrt(root, reciprocal, all, MODE_ZEROING);
        vmuls(product, variance, -0.5f, all, MODE_ZEROING);
        vmul(product, product, root, all, MODE_ZEROING);
        vbr(factor, 1.5f);
        vmula(factor, product, root, all, MODE_ZEROING);
        vmul(inverse, root, factor, all, MODE_ZEROING);
        vmuls(negative, variance, -1.0f, all, MODE_ZEROING);
        vbr(correction, 1.0f);
        vmula(correction, negative, reciprocal, all, MODE_ZEROING);
        vmuls(negative, inverse, -1.0f, all, MODE_ZEROING);
        error = reciprocal;
        vmula(error, negative, inverse, all, MODE_ZEROING);
        vmula(correction, variance, error, all, MODE_ZEROING);
        vmul(correction, correction, inverse, all, MODE_ZEROING);
        vbr(half, 0.5f);
        vmula(inverse, correction, half, all, MODE_ZEROING);
        MaskReg inf;
        vcmps_eq(inf, (vector_u32&)variance, 0x7f800000u, all);
        vbr(zero, 0.0f);
        vsel(inverse, zero, inverse, inf);

        for (uint16_t c = 0; c < static_cast<uint16_t>(K / 64); ++c) {
            const uint32_t off = static_cast<uint32_t>(c) * 64u;
            vector_f32 val, gain;
            vector_bf16 gb, rounded;
            vlds(val, f32, off, NORM);
            vlds(gb, gamma, off, UNPK_B16);
            vcvt(gain, gb, all, PART_EVEN);
            vmul(val, val, inverse, all, MODE_ZEROING);
            vmul(val, val, gain, all, MODE_ZEROING);
            vcvt(rounded, val, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(rounded, out, off, PK_B32, all);
        }
    }
}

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

// Each cluster emits a token and the bits of its BF16-rounded peak. Fold
// the 32 pairs in registers, preserving the lowest token on equal scores.
template <class Pairs, class Result>
__tf__ PTO_INTERNAL OP_NAME(TROWARGMAX) OP_TYPE(reduce)
void foldClusterWinnersVF(typename Result::TileDType __out__ result, typename Pairs::TileDType __in__ pairs) {
    auto src = (__ubuf__ uint32_t*)__cce_get_tile_ptr(pairs);
    auto dst = (__ubuf__ uint32_t*)__cce_get_tile_ptr(result);
    __VEC_SCOPE__ {
        const auto live = pset_b32(PAT_VL32);
        const auto one = pset_b32(PAT_VL1);
        vector_u32 offsets, ids, winner;
        vector_f32 scores, peak, level;
        vci((vector_s32&)offsets, 0, INC_ORDER);
        vshls(offsets, offsets, 1, live, MODE_ZEROING);
        vgather2(ids, src, offsets, live);
        vgather2((vector_u32&)scores, src + 1, offsets, live);
        vcmax(peak, scores, live, MODE_ZEROING);
        vdup(level, peak, live, POS_LOWEST, MODE_ZEROING);
        MaskReg ties;
        vcmp_eq(ties, scores, level, live);
        vcmin(winner, ids, ties, MODE_ZEROING);
        vsts(winner, dst, 0, ONEPT_B32, one);
        vsts((vector_u32&)peak, dst, 1, ONEPT_B32, one);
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

        ND<float, HC_MULT, K> x_src(tensor_data<float>(args, X_HC) + static_cast<int64_t>(v) * HC_MULT * K);
        ND<BF, 1, K> g_src(tensor_data<BF>(args, NORM_WEIGHT));
        ND<float, 1, HC_MULT> p_src(tensor_data<float>(args, PRE_MIX) + static_cast<int64_t>(v) * HC_MULT);
        TLOAD(x_hc, x_src);
        TLOAD(gamma, g_src);
        TLOAD(pre, p_src);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        hcCollapseVF<decltype(x_hc), decltype(pre), decltype(collapsed), decltype(f32)>(
            collapsed.data(), f32.data(), x_hc.data(), pre.data());
        pipe_barrier(PIPE_ALL);
        rmsNormFoldedVF<decltype(f32), decltype(gamma), decltype(out)>(
            out.data(), f32.data(), gamma.data());
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

        if (store_collapsed) {
            ND<BF, 1, K> col_dst(tensor_data<BF>(args, COLLAPSED_OUT) + static_cast<int64_t>(v) * K);
            TSTORE(col_dst, collapsed);
        }
        ND<BF, 1, K> norm_dst(ws->norm_x + static_cast<int64_t>(v) * K);
        TSTORE(norm_dst, out);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    } else if (v < M) {
        Vec<BF, 1, K> zero;
        TASSIGN(zero, 0);
        TEXPANDS(zero, static_cast<BF>(0.0f));
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        ND<BF, 1, K> norm_dst(ws->norm_x + static_cast<int64_t>(v) * K);
        TSTORE(norm_dst, zero);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    }
}

// Rank-ordered BF16 mesh all-reduce + HC post + HC collapse (bit-exact with mega_hc_mesh.hpp::meshHcPairVF).
template <class StripsT, class StreamsT, class MixT, class CombT, class ColT>
__tf__ PTO_INTERNAL OP_NAME(TADD) OP_TYPE(element_wise)
void meshHcCollapseVF(typename StreamsT::TileDType __out__ hidden_arg, typename ColT::TileDType __out__ col_arg,
                      typename StripsT::TileDType __in__ strips_arg, typename StreamsT::TileDType __in__ res_arg,
                      typename MixT::TileDType __in__ post_arg, typename CombT::TileDType __in__ comb_arg,
                      typename MixT::TileDType __in__ pre_arg) {
    auto src = (__ubuf__ BF*)__cce_get_tile_ptr(strips_arg);
    auto x = (__ubuf__ float*)__cce_get_tile_ptr(res_arg);
    auto p = (__ubuf__ float*)__cce_get_tile_ptr(post_arg);
    auto c = (__ubuf__ float*)__cce_get_tile_ptr(comb_arg);
    auto weights = (__ubuf__ float*)__cce_get_tile_ptr(pre_arg);
    auto dst = (__ubuf__ float*)__cce_get_tile_ptr(hidden_arg);
    auto out = (__ubuf__ BF*)__cce_get_tile_ptr(col_arg);
    __VEC_SCOPE__ {
        const MaskReg all = pset_b32(PAT_ALL);
#pragma unroll
        for (uint16_t row = 0; row < ColT::Rows; ++row) {
            for (uint16_t segment = 0; segment < 4u; ++segment) {
                const uint32_t off = row * 256u + segment * 64u;
                vector_f32 total, attention;
                vbr(total, 0.0f);
#pragma unroll
                for (uint16_t r = 0; r < 8u; ++r) {
                    vector_bf16 part;
                    vector_f32 wide;
                    vlds(part, src, r * (ColT::Rows * 256u) + off, UNPK_B16);
                    vcvt(wide, part, all, PART_EVEN);
                    vadd(total, total, wide, all, MODE_ZEROING);
                }
                vector_bf16 rounded;
                vcvt(rounded, total, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(attention, rounded, all, PART_EVEN);

                const uint32_t base = row * 1024u + segment * 64u;
                vector_f32 r0, r1, r2, r3, combined;
                vlds(r0, x, base, NORM);
                vlds(r1, x, base + 256u, NORM);
                vlds(r2, x, base + 512u, NORM);
                vlds(r3, x, base + 768u, NORM);
                vbr(combined, 0.0f);
#pragma unroll
                for (uint16_t h = 0; h < 4u; ++h) {
                    vector_f32 gain, c0, c1, c2, c3, value, weight, product;
                    vlds(gain, p, row * 8u + h, BRC_B32);
                    vlds(c0, c, row * 16u + h, BRC_B32);
                    vlds(c1, c, row * 16u + 4u + h, BRC_B32);
                    vlds(c2, c, row * 16u + 8u + h, BRC_B32);
                    vlds(c3, c, row * 16u + 12u + h, BRC_B32);
                    vmul(value, attention, gain, all, MODE_ZEROING);
                    vmula(value, r0, c0, all, MODE_ZEROING);
                    vmula(value, r1, c1, all, MODE_ZEROING);
                    vmula(value, r2, c2, all, MODE_ZEROING);
                    vmula(value, r3, c3, all, MODE_ZEROING);
                    vsts(value, dst, base + h * 256u, NORM_B32, all);

                    vlds(weight, weights, row * 8u + h, BRC_B32);
                    vmul(product, value, weight, all, MODE_ZEROING);
                    vadd(combined, combined, product, all, MODE_ZEROING);
                }
                vcvt(rounded, combined, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vsts(rounded, out, off, PK_B32, all);
            }
        }
    }
}

template <int Rows, bool WriteXhc, bool StoreCollapsed>
__aicore__ inline void mesh_hc_collapse_strip(Args args, int start, int col, int laneRow) {
    auto ws = workspace_ptr(args);
    auto mix = tensor_data<float>(args, MESH_HC_MIX);
    auto pre_mix = mix;
    auto post_mix = mix + 64;
    auto comb_mix = mix + 128;
    auto window = tensor_data<BF>(args, MESH_WINDOW);

    Vec<float, Rows * 4, 256> residual, hidden;
    Tile<TileType::Vec, float, Rows, 8, BLayout::RowMajor, Rows, 4> post, pre;
    Vec<float, Rows, 16> comb;
    Vec<BF, 8 * Rows, 256> strips;
    Vec<BF, Rows, 256> collapsed;
    constexpr int RES_UB = 0;
    constexpr int POST_UB = 12288;
    constexpr int COMB_UB = 12800;
    constexpr int PRE_UB = 13312;
    constexpr int STRIPS_UB = 13824;
    constexpr int HID_UB = 26624;
    constexpr int COL_UB = 39424;
    static_assert(Rows <= 3 && COL_UB + 3 * 256 * 2 <= 240 * 1024);

    TASSIGN(residual, RES_UB);
    TASSIGN(post, POST_UB);
    TASSIGN(comb, COMB_UB);
    TASSIGN(pre, PRE_UB);
    TASSIGN(strips, STRIPS_UB);
    TASSIGN(hidden, HID_UB);
    TASSIGN(collapsed, COL_UB);

    ND<float, Rows * 4, 256, K> res_src(tensor_data<float>(args, MESH_RESIDUAL) + start * 20480 + col);
    ND<float, Rows, 4> post_src(post_mix + start * 4);
    ND<float, Rows, 16> comb_src(comb_mix + start * 16);
    ND<float, Rows, 4> pre_src(pre_mix + start * 4);
    GlobalTensor<BF, Shape<1, 1, 8, Rows, 256>, pto::Stride<655360, 655360, 81920, K, 1>> ranks(
        window + (laneRow + start) * K + col);
    TLOAD(residual, res_src);
    TLOAD(post, post_src);
    TLOAD(comb, comb_src);
    TLOAD(pre, pre_src);
    TLOAD<pto::TLoadL2Hint::NotAllocKeep>(strips, ranks);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    meshHcCollapseVF<decltype(strips), decltype(hidden), decltype(post), decltype(comb), decltype(collapsed)>(
        hidden.data(), collapsed.data(), strips.data(), residual.data(), post.data(), comb.data(), pre.data());
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

    if constexpr (WriteXhc) {
        ND<float, Rows * 4, 256, K> x_dst(tensor_data<float>(args, X_HC) + start * 20480 + col);
        TSTORE(x_dst, hidden);
    }
    ND<BF, Rows, 256, K> ws_dst(ws->collapsed + start * K + col);
    TSTORE(ws_dst, collapsed);
    if constexpr (StoreCollapsed) {
        ND<BF, Rows, 256, K> col_dst(tensor_data<BF>(args, COLLAPSED_OUT) + start * K + col);
        TSTORE(col_dst, collapsed);
    }
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
}

template <bool WriteXhc, bool StoreCollapsed>
__aicore__ inline void run_fused_mesh_head_norm(Args args, int v, int active_rows) {
    auto ws = workspace_ptr(args);
    const int rank = static_cast<int>(args[RANK]);
    const int epoch = static_cast<int>(args[MESH_EPOCH]);
    const int bank = (epoch - 1) & 1;
    const int laneRow = bank * 128;
    constexpr int STAMP_ROW = 8;
    constexpr int STAMP_UB = 24576;
    using MeshSignal = ND<int32_t, 1, 1, 32>;

    auto window = tensor_data<BF>(args, MESH_WINDOW);
    auto signals = tensor_data<int32_t>(args, MESH_SIGNAL);
    auto partial_base = tensor_data<BF>(args, MESH_PARTIAL);

    if (v < 60) {
        const int group = v / 15;
        const int strip = v % 15;
        const int send_start = group * 2;
        const int signalOffset = (bank * 4 + group) * 32;
        auto partial = partial_base + send_start * K;
        if (strip < 7) {
            Vec<int32_t, 1, 8> stamp;
            TASSIGN(stamp, STAMP_UB);
            TEXPANDS(stamp, epoch);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            const int peer = strip >= rank ? strip + 1 : strip;
            refresh_peers(args[MESH_WIN_CTX], rank, peer);
            dsb(DSB_DDR);
            Vec<BF, 2, K> stage;
            TASSIGN(stage, 0);
            ND<BF, 2, K> src(partial);
            TLOAD(stage, src);
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            const int myRow = laneRow + rank * 16 + send_start;
            auto row = peer_address(window, args[MESH_WIN_CTX], peer) + myRow * K;
            ND<BF, 2, K> dst(row);
            auto completion = reinterpret_cast<__gm__ int32_t*>(row + STAMP_ROW * K);
            wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            TSTORE(dst, stage);
            set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
            dsb(DSB_DDR);
            set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
            ND<int32_t, 1, 8> sdst(completion);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            TSTORE(sdst, stamp);
            mega_sync::aiv_signal<LM_AIV_MESH_READY>();
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        } else if (strip < 14) {
            const int index = strip - 7;
            const int peer = index >= rank ? index + 1 : index;
            const int row = laneRow + peer * 16 + STAMP_ROW + send_start;
            auto flag = reinterpret_cast<__gm__ int32_t*>(window + row * K);
            MeshSignal ready(flag);
            pto::comm::TWAIT(ready, epoch, pto::comm::WaitCmp::EQ);
            st_dev(uint32_t{0}, reinterpret_cast<__gm__ uint32_t*>(flag), 0);
            mega_sync::aiv_signal_after_scalar<LM_AIV_MESH_READY, EVENT_ID6>();
        } else {
            const int myRow = laneRow + rank * 16 + send_start;
            Vec<BF, 2, K> stage;
            TASSIGN(stage, 0);
            ND<BF, 2, K> src(partial);
            ND<BF, 2, K> dst(window + myRow * K);
            TLOAD(stage, src);
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            TSTORE(dst, stage);
            set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
            dsb(DSB_DDR);
            MeshSignal progress(signals + signalOffset);
            pto::comm::TNOTIFY(progress, 7, pto::comm::NotifyOp::AtomicAdd);
            mega_sync::aiv_signal_after_scalar<LM_AIV_MESH_READY, EVENT_ID6>();
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        }
    } else {
        mega_sync::aiv_signal<LM_AIV_MESH_READY>();
    }
    mega_sync::aiv_wait<LM_AIV_MESH_READY, PIPE_S>();
    dsb(DSB_DDR);
    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID5);
    wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID5);

    if (v < 60) {
        const int row_group = v / 20;
        const int col = (v % 20) * 256;
        if (row_group < 2) {
            mesh_hc_collapse_strip<3, WriteXhc, StoreCollapsed>(args, row_group * 3, col, laneRow);
        } else if (active_rows >= 8) {
            mesh_hc_collapse_strip<2, WriteXhc, StoreCollapsed>(args, 6, col, laneRow);
        } else {
            mesh_hc_collapse_strip<1, WriteXhc, StoreCollapsed>(args, 6, col, laneRow);
        }
    } else {
        // Overlap pad-row zeroing of ws->norm_x onto idle AIVs 60..63 during mesh_hc_collapse.
        Vec<BF, 1, K> zero;
        TASSIGN(zero, 0);
        TEXPANDS(zero, static_cast<BF>(0.0f));
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        for (int r = active_rows + (v - 60); r < M; r += 4) {
            ND<BF, 1, K> norm_dst(ws->norm_x + static_cast<int64_t>(r) * K);
            TSTORE(norm_dst, zero);
        }
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
    }
    mega_sync::aiv_signal<LM_AIV_MESH_DONE>();
    mega_sync::aiv_wait<LM_AIV_MESH_DONE, PIPE_MTE2>();

    // Stage 0B: per-row folded-square Newton RMSNorm from ws->collapsed -> ws->norm_x.
    if (v < active_rows) {
        constexpr int COL_UB = 0;            // 10,240 B
        constexpr int GAMMA_UB = 10240;      // 10,240 B
        constexpr int F32_UB = 20480;        // 20,480 B
        constexpr int OUT_UB = 40960;        // 10,240 B
        Vec<BF, 1, K> col_bf, gamma, out;
        Vec<float, 1, K> f32;
        TASSIGN(col_bf, COL_UB);
        TASSIGN(gamma, GAMMA_UB);
        TASSIGN(f32, F32_UB);
        TASSIGN(out, OUT_UB);
        ND<BF, 1, K> c_src(ws->collapsed + static_cast<int64_t>(v) * K);
        ND<BF, 1, K> g_src(tensor_data<BF>(args, NORM_WEIGHT));
        TLOAD(col_bf, c_src);
        TLOAD(gamma, g_src);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        TCVT(f32, col_bf, RoundMode::CAST_NONE);
        rmsNormFoldedVF<decltype(f32), decltype(gamma), decltype(out)>(
            out.data(), f32.data(), gamma.data());
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        ND<BF, 1, K> norm_dst(ws->norm_x + static_cast<int64_t>(v) * K);
        TSTORE(norm_dst, out);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    }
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
            const bool is_tail = (tile == FULL_TILES);
            const int32_t base_tok = rank * WIDTH + tile * N_TILE;
            wait_intra_block(PIPE_MTE2, LM_LOCAL_TILE_BASE + iter);
            if (is_tail) {
                Vec<BF, TARGET_ROWS, TAIL> buf;
                TASSIGN(buf, TILE_UB);
                ND<BF, TARGET_ROWS, TAIL, WIDTH> src(shard + tile * N_TILE);
                TLOAD(buf, src);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                tileRowMaxVF<TAIL, decltype(buf), decltype(res)>(res.data(), buf.data(), base_tok);
            } else {
                Vec<BF, TARGET_ROWS, N_TILE> buf;
                TASSIGN(buf, TILE_UB);
                ND<BF, TARGET_ROWS, N_TILE, WIDTH> src(shard + tile * N_TILE);
                TLOAD(buf, src);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                tileRowMaxVF<N_TILE, decltype(buf), decltype(res)>(res.data(), buf.data(), base_tok);
            }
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
        foldClusterWinnersVF<decltype(pairs), decltype(winner)>(winner.data(), pairs.data());
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        const uint64_t word = (uint64_t(winner.GetValue(1)) << 32) | winner.GetValue(0);
        st_dev(word, &ws->local_win[v], 0);
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        mega_sync::aiv_signal_after_scalar<LM_AIV_FOLD_DONE>();
    } else {
        mega_sync::aiv_signal<LM_AIV_FOLD_DONE>();
    }

    if (v >= 8) {
        mega_sync::aiv_wait<LM_AIV_FOLD_DONE, PIPE_MTE3>();
        if (v < 8 + TP) {
            // Publish row 0 BF16 shard to all 8 peers' LOGITS_WIN completely in parallel with
            // AIVs 0..7's WINNERS_WIN HCCS exchange + verification (never stalls WINNERS_WIN!).
            constexpr int PUB_TILE = 3232;
            constexpr int PUB_CHUNKS = WIDTH / PUB_TILE;
            static_assert(PUB_CHUNKS * PUB_TILE == WIDTH);
            const int peer = v - 8;
            auto shard = tensor_data<BF>(args, OUT);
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
        return;
    }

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
        st_dev(uint32_t{1}, remote_sig, 0);
        dsb(DSB_DDR);
    }

    if (v < TARGET_ROWS) {
        for (int p = 0; p < TP; ++p) {
            if (p == rank)
                continue;
            auto local_sig = reinterpret_cast<__gm__ uint32_t*>(
                sig_gm + static_cast<int64_t>(p) * sig_stride);
            while (ld_dev(local_sig, 0) == 0) {}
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

        const int32_t width = fresh(tensor_data<int32_t>(args, ACTIVE_WIDTHS));
        const int32_t live_rows = width > 1 ? width : 1;
        if (v < live_rows) {
            int32_t flag = 0;
            const int32_t slot = fresh(tensor_data<int32_t>(args, SLOT_IDS));
            if (slot == 0 && v < width - 1) {
                auto meta = tensor_data<int32_t>(args, STATE_META);
                flush_line(meta);
                if (meta[1] == fresh(tensor_data<int32_t>(args, GENERATIONS))) {
                    auto tokens = tensor_data<int64_t>(args, STATE_TOKENS);
                    flush_line(tokens);
                    flush_line(tokens + TARGET_ROWS - 1);
                    const int32_t proposal = static_cast<int32_t>(tokens[v + 1]);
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
#endif
} // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    set_atomic_none();
    const int worker = get_block_idx(args);
    const int workers = get_block_num(args);
    const int mode = static_cast<int>(args[MODE]);
#if defined(__DAV_CUBE__)
    const auto saved = get_ctrl();
    set_ctrl(sbitset0(saved, pto::MAD_MODE_BIT));
    if (mode == 1 || mode == 3)
        cube_project<true, TARGET_ROWS, true>(args, worker, workers);
    else if (mode == 2 || mode == 4)
        cube_project<true, DRAFT_ROWS, false>(args, worker, workers);
    else
        cube_project<false, M, false>(args, worker, workers);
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
