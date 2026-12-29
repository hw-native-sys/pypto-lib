// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

// K=7, eight rows, TP8 only. Slots match bind_target_model; PARTS uses
// the retired sparse numerator allocation.
#include <pto/pto-inst.hpp>
#include "tensor.h"
#include "intrinsic.h"
#include "runtime/target_dispatch.hpp"
#include "runtime/target_stage_bindings.hpp"
#include <dsv41_k7/mla_local_contract.hpp>
#include "kernel_support/sparse_dequant_vf.hpp"
#include "reuse_qkv_vf.hpp"
#include "reuse_output_vf.hpp"
#include "reuse_out_proj.hpp"

namespace dsv41_k7::runtime::reuse {
using namespace pto;
using BF = bfloat16_t;
using MlaContract = ::dsv41_k7::ReuseMlaContract;
enum Arg {
    X = 5,
    SX,
    WQA,
    SQA,
    WKV,
    SKV,
    Q_PROJ,
    KV_PROJ,
    Q_NORM,
    QB_X = 15,
    QB_SX,
    WQB,
    SQB,
    QUERY,
    KV_NORM,
    COSINE,
    SINE,
    WINDOW_SLOTS,
    WINDOW,
    PARTS = 28,
    STATS,
    SINK = 30,
    PAYLOAD,
    SCALES,
    WOA,
    SWA,
    QUANT,
    SCALES_B,
    WOB,
    SWB,
    WINDOW_INDICES = 40,
    COMPRESSED = 43,
    COMPRESSED_INDICES,
    RESIDUAL,
    FUNCTION,
    MIXES
};
using Field = Arg;
struct View {
    const __gm__ uint64_t *mla;
    const __gm__ uint64_t *hc;
};
using Args = const View &;
template <class T> __aicore__ inline __gm__ T *data(Args args, Arg field) {
    auto address = field >= RESIDUAL ? args.hc[field - RESIDUAL] : args.mla[field];
    auto tensor = reinterpret_cast<const __gm__ Tensor *>(address);
    return reinterpret_cast<__gm__ T *>(tensor->buffer.addr) + tensor->start_offset;
}
__aicore__ inline int qb_column(int block) { return reuse_qb_column(block); }
__aicore__ inline bool hc_owner(int block) {
    return (block & 7) == 7;
}
__aicore__ inline int panel(int block) {
    return block - (block >> 3);
}
__aicore__ inline int token(int block) {
    return (block >> 3) * 2 + (block & 1);
}
__aicore__ inline bool window_tail(int block) {
    return reuse_window_slice(block) == 0;
}
__aicore__ inline bool oa_owner(int block) {
    return (block & 4) == 0;
}
__aicore__ inline int oa_tile(int block) {
    return (block >> 3) * 4 + (block & 3);
}
__aicore__ inline int partition(int block) {
    return token(block) * 5 + 1 + (block & 7) / 2;
}

using F8 = float8_e4m3_t;
using E8 = float8_e8m0_t;
template <class T, int R, int C, int Pitch = C>
using ND = GlobalTensor<T, Shape<1, 1, 1, R, C>, pto::Stride<R * Pitch, R * Pitch, R * Pitch, Pitch, 1>>;
constexpr int C2V = MlaContract::LocalEvent::raw_local;
using OAPipe = TPipe<C2V, Direction::DIR_C2V, 8 * 128 * sizeof(float), 2, 2, true>;
constexpr auto ONE = TileSplitAxis::TILE_NO_SPLIT;

// Every quadrant assigns four clusters to WOA and four to WOB.
constexpr int WOA_BASE = MlaContract::L1::woa_base;
constexpr int SWA_BASE = MlaContract::L1::swa_base;
constexpr int WOB_BASE_HI = MlaContract::L1::wob_base_hi;
constexpr int SWB_BASE_HI = MlaContract::L1::swb_base_hi;
constexpr int GATHER_Q_WIDE = MlaContract::L1::gather_q_wide_base;
constexpr int GATHER_Q_TAIL = MlaContract::L1::gather_q_tail_base;
constexpr int GATHER_P_L1 = MlaContract::L1::gather_p_base;
constexpr int GATHER_KV_LO = MlaContract::L1::gather_kv_lo_base;
constexpr int GATHER_KV_HI = MlaContract::L1::gather_kv_hi_base;
// WOA owners fetch WOB into the retired gather region.
constexpr int WOB_BASE_LO = MlaContract::L1::wob_base_lo;
constexpr int SWB_BASE_LO = MlaContract::L1::swb_base_lo;
constexpr int ACT_BASE = MlaContract::L1::activation_base;
constexpr int SACT_BASE = MlaContract::L1::activation_scales_base;
static_assert(WOA_BASE == 0 && SWA_BASE == 262144 && SWA_BASE + 8192 <= GATHER_Q_WIDE);
static_assert(WOB_BASE_HI == 0 && SWB_BASE_HI == 163840 && SWB_BASE_HI + 5120 <= GATHER_Q_WIDE);
static_assert(GATHER_Q_WIDE == 270336 && GATHER_Q_TAIL == 282624 && GATHER_P_L1 == 286720);
static_assert(GATHER_KV_LO == 294912 && GATHER_KV_HI == 360448);
static_assert(GATHER_KV_HI + 65536 == 425984 && GATHER_KV_HI + 65536 <= 512 * 1024);
static_assert(WOB_BASE_LO == 270336 && SWB_BASE_LO == 434176);
static_assert(ACT_BASE == 439296 && SACT_BASE == 504832);
static_assert(ACT_BASE + 16 * 1024 <= SACT_BASE && 16 * (1024 / 32) <= 2048);
static_assert(SACT_BASE + 2048 == 506880 && SACT_BASE + 2048 <= 512 * 1024);

constexpr int PART_COUNT = MlaContract::Geometry::window_parts;
constexpr int PART_STRIDE = MlaContract::Geometry::split_stride;
constexpr int Splits = MlaContract::Geometry::mla_splits;
constexpr int Record = MlaContract::Geometry::split_record_words;
__aicore__ inline int split_base(int block) {
    return token(block) * Splits + 5 + (block & 6) * 2;
}
template <class T, int R, int C> using Vec = Tile<TileType::Vec, T, R, C>;

namespace gather {
__aicore__ inline int row_stride(Args, Arg arg) {
    return arg == QUERY ? 4096 : 512;
}
constexpr int LOCAL_H = MlaContract::Geometry::local_heads;
constexpr int CUBE_HEADS = MlaContract::Geometry::heads;
constexpr int VEC_HEADS = CUBE_HEADS;
constexpr int DIM = MlaContract::Geometry::head_dim;
constexpr int TILE_KEYS = MlaContract::Geometry::kv_tile_keys;
constexpr int KEY_HALF = MlaContract::Geometry::key_half;
constexpr int HALF_BYTES = KEY_HALF * DIM * sizeof(bfloat16_t);
// Window KV occupies the top 32 KiB and never aliases the QB suffix.
constexpr int WINDOW_KEYS = MlaContract::Geometry::window_keys;
constexpr int WINDOW_KV = MlaContract::L1::window_kv_base;
constexpr int WINDOW_P_L1 = MlaContract::L1::window_p_base;
static_assert(GATHER_KV_HI + HALF_BYTES <= WINDOW_P_L1);
static_assert(WINDOW_P_L1 >= ACT_BASE);
constexpr int VEC_KEYS = 32;
constexpr int QK_WIDTH = 128;
constexpr int QK_CHUNKS = DIM / QK_WIDTH;
static_assert(LOCAL_H * DIM == PART_STRIDE);
static_assert(VEC_HEADS == 16 && LOCAL_H <= VEC_HEADS && KEY_HALF == 2 * VEC_KEYS);
static_assert(QK_CHUNKS * QK_WIDTH == DIM);

// Intra-block IDs are shared by both directions. AIC addresses lane 1 at ID + 16.
constexpr int FLAG_P_READY = MlaContract::LocalEvent::p_ready;
constexpr int FLAG_SCORE_READY = MlaContract::LocalEvent::score_ready;
constexpr int WindowInserted = MlaContract::LocalEvent::window_inserted;
constexpr int HcReleased = MlaContract::LocalEvent::hc_released;
constexpr int SCORE_UB = MlaContract::L0::score_ub;
constexpr int WINDOW_SCORE_UB = MlaContract::L0::window_score_ub;
constexpr int WINDOW_SCORE_READY = MlaContract::LocalEvent::norm_ready;  // V0 only, norm uses V1.
constexpr int WINDOW_P_READY = MlaContract::LocalEvent::hc_released;      // After local HC release and both score handoffs.
static_assert(WINDOW_SCORE_UB + VEC_HEADS * WINDOW_KEYS * sizeof(float) <= SCORE_UB);

template <int R, int C> using Mat = Tile<TileType::Mat, bfloat16_t, R, C, BLayout::ColMajor, R, C, SLayout::RowMajor>;
using Score = Vec<float, VEC_HEADS, KEY_HALF>;

#if defined(__DAV_CUBE__)
constexpr int AIV_BANK = MlaContract::LocalEvent::aiv_bank;
constexpr int EV_L0B_BASE = MlaContract::LocalEvent::ev_l0b_base;
constexpr int QK_ACC_BASE = MlaContract::L0::qk_acc_base;
template <int R, int C>
using TransposedMat = Tile<TileType::Mat, bfloat16_t, R, C, BLayout::RowMajor, R, C, SLayout::ColMajor>;
template <int R, int C> using Left = Tile<TileType::Left, bfloat16_t, R, C, BLayout::ColMajor, R, C, SLayout::RowMajor>;
template <int R, int C>
using Right = Tile<TileType::Right, bfloat16_t, R, C, BLayout::RowMajor, R, C, SLayout::ColMajor>;
template <int R, int C> using Acc = Tile<TileType::Acc, float, R, C, BLayout::ColMajor, R, C, SLayout::RowMajor, 1024>;
template <int C>
using QLoad = Tile<TileType::Mat, bfloat16_t, VEC_HEADS, C, BLayout::ColMajor, DYNAMIC, C, SLayout::RowMajor, 512,
                   PadValue::Zero>;
using KVTile = Mat<KEY_HALF, DIM>;
using KVTranspose = TransposedMat<DIM, KEY_HALF>;
using QKLeft = Left<CUBE_HEADS, QK_WIDTH>;
using QKRight = Right<QK_WIDTH, TILE_KEYS>;
using QKAcc = Acc<CUBE_HEADS, TILE_KEYS>;

template <pipe_t Pipe> __aicore__ inline void signal_both(int flag) {
    set_intra_block(Pipe, flag);
    set_intra_block(Pipe, flag + AIV_BANK);
}

// Both vector lanes use the same eight query heads. Split the columns
// of one score matrix in FIX. Only the lane-local 64 keys reach its UB.
constexpr int QueryBase = MlaContract::L0::query_base;
constexpr int RightBytes = QK_WIDTH * TILE_KEYS * sizeof(BF);
constexpr int ScoreBytes = CUBE_HEADS * TILE_KEYS * sizeof(float);
static_assert(2 * RightBytes == 65536 && QK_ACC_BASE + 2 * ScoreBytes <= 256 * 1024);
static_assert(GATHER_Q_WIDE + CUBE_HEADS * DIM * sizeof(BF) == GATHER_P_L1);
static_assert(QueryBase + CUBE_HEADS * DIM * sizeof(BF) <= 65536);

template<bool LocalKeys = false> __aicore__ inline void start(Args args, int token) {
    // MTE2 has consumed AllQueries. MTE1 independently acquired both local KV halves.
    // Admit the first K extract while the single Q read is outstanding.
    if constexpr (!LocalKeys) set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    using QShape = TileShape2D<bfloat16_t, DYNAMIC, DIM>;
    using QBase = BaseShape2D<bfloat16_t, CUBE_HEADS, DIM>;
    QLoad<DIM> tile(LOCAL_H);
    TASSIGN(tile, GATHER_Q_WIDE);
    auto *q = data<BF>(args, QUERY) + token * row_stride(args, QUERY);
    GlobalTensor<BF, QShape, QBase> tensor(q, QShape(LOCAL_H, DIM));
    TLOAD(tile, tensor);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
}

// Three native QB fragments per head were written directly by FIX.
// The fourth (including 64 rotary columns) has V0 as its last writer.
template<int Offset, int Width, int Event>
__aicore__ inline void admit_query(__gm__ BF *q) {
    static_assert(Offset + Width <= DIM && Offset % QK_WIDTH == 0);
    using Live = Tile<TileType::Mat, BF, CUBE_HEADS, Width, BLayout::ColMajor,
                      LOCAL_H, Width, SLayout::RowMajor, 512, PadValue::Zero>;
    Live part;
    TASSIGN(part, GATHER_Q_WIDE + Offset * CUBE_HEADS * sizeof(BF));
    ND<BF, LOCAL_H, Width, DIM> src(q + Offset);
    TLOAD(part, src);
    set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(Event));
}

template<int Offset, int Width, int Event>
__aicore__ inline void extract_query() {
    constexpr int offset = Offset * CUBE_HEADS * sizeof(BF);
    Mat<CUBE_HEADS, Width> q;
    Left<CUBE_HEADS, Width> resident;
    TASSIGN(q, GATHER_Q_WIDE + offset);
    TASSIGN(resident, QueryBase + offset);
    wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(Event));
    TEXTRACT(resident, q, 0, 0);
}

template <typename DstTile, typename SrcTile>
__tf__ PTO_INTERNAL void extract_qk_right_half(DstTile &dst, SrcTile &src, int half, int chunk) {
    auto *out = (__cb__ BF *)__cce_get_tile_ptr(dst.data()) + half * 1024;
    auto *in = (__cbuf__ BF *)__cce_get_tile_ptr(src.data());
    pto_load_cbuf_to_cb<false>(out, in, 0, chunk * 8, 4, 8, 4, 8);
}

__tf__ __aicore__ inline void store_qk_final(Score::TileDType __out__ dst, QKAcc::TileDType __in__ src) {
    SetLoop3Para();
    auto output = (__ubuf__ float *)__cce_get_tile_ptr(dst);
    auto input = (__cc__ float *)__cce_get_tile_ptr(src);
    constexpr uint8_t dual = GetDualDstCtl<Score, QKAcc, AccToVecMode::DualModeSplitN, QuantMode_t::NoQuant>();
    constexpr uint32_t stride = GetTmovAccDstStride<Score, QKAcc>();
    pto_copy_matrix_cc_to_ub(output, input, 0, TILE_KEYS, CUBE_HEADS, stride, CUBE_HEADS, dual, false, 0, 3,
                             QuantMode_t::NoQuant, 0, false, true, 0, 0, false, false, 0, false, false, false, false,
                             false, false);
}

template <bool Resident = false> __aicore__ inline void compute_qk() {
    set_ctrl(sbitset0(get_ctrl(), 51));
    KVTranspose lo, hi;
    TASSIGN(lo, GATHER_KV_LO);
    TASSIGN(hi, GATHER_KV_HI);
    QKAcc acc;
    TASSIGN(acc, QK_ACC_BASE);
    if constexpr (!Resident) {
        // The local QB MMAD returns both banks. Prime both key tiles
        // while C4 is still protecting the query DMA on the other pipe.
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            QKRight b;
            TASSIGN(b, i * RightBytes);
            extract_qk_right_half(b, lo, 0, i);
            extract_qk_right_half(b, hi, 1, i);
        }
    }
#pragma unroll
    for (int chunk = 0; chunk < QK_CHUNKS; ++chunk) {
        const auto slot = static_cast<event_t>(EV_L0B_BASE + 2 * (chunk & 1));
        QKLeft a;
        QKRight b;
        TASSIGN(a, QueryBase + chunk * CUBE_HEADS * QK_WIDTH * sizeof(BF));
        TASSIGN(b, (chunk & 1) * RightBytes);
        if (chunk >= 2) wait_flag(PIPE_M, PIPE_MTE1, slot);
        if (Resident || chunk >= 2) {
            extract_qk_right_half(b, lo, 0, chunk);
            extract_qk_right_half(b, hi, 1, chunk);
        }
        if constexpr (!Resident) {
            if (chunk == 0) extract_query<0, 384, 0>();
            if (chunk == 3) extract_query<384, 128, 1>();
        }
        set_flag(PIPE_MTE1, PIPE_M, slot);
        wait_flag(PIPE_MTE1, PIPE_M, slot);
        if (chunk == 0)
            TMATMUL<AccPhase::Partial>(acc, a, b);
        else if (chunk + 1 == QK_CHUNKS)
            TMATMUL_ACC<AccPhase::Final>(acc, a, b);
        else
            TMATMUL_ACC<AccPhase::Partial>(acc, a, b);
        set_flag(PIPE_M, PIPE_MTE1, slot);
    }
    Score score;
    TASSIGN(score, SCORE_UB);
    store_qk_final(score.data(), acc.data());
    signal_both<PIPE_FIX>(FLAG_SCORE_READY);
}

using WindowAcc = Acc<CUBE_HEADS, WINDOW_KEYS>;
using WindowScore = Vec<float, CUBE_HEADS, WINDOW_KEYS>;
__tf__ __aicore__ inline void store_window(WindowScore::TileDType __out__ dst, WindowAcc::TileDType __in__ src) {
    SetLoop3Para();
    auto output = (__ubuf__ float *)__cce_get_tile_ptr(dst);
    auto input = (__cc__ float *)__cce_get_tile_ptr(src);
    constexpr auto single = GetDualDstCtl<WindowScore, WindowAcc, AccToVecMode::SingleModeVec0, QuantMode_t::NoQuant>();
    constexpr auto stride = GetTmovAccDstStride<WindowScore, WindowAcc>();
    pto_copy_matrix_cc_to_ub(output, input, 0, WINDOW_KEYS, CUBE_HEADS, stride, CUBE_HEADS, single, false, 0, 3,
                            QuantMode_t::NoQuant, 0, false, true, 0, 0, false, false, 0, false, false, false, false,
                            false, false);
}

// The same Q now covers a whole N32 window slice with one K512 MMAD.
// Refill only the low L0B bank. The other bank is still owned by QK.
__aicore__ inline void window_qk() {
    static_assert(WINDOW_KEYS * DIM * sizeof(BF) == RightBytes);
    TransposedMat<DIM, WINDOW_KEYS> keys;
    Right<DIM, WINDOW_KEYS> b;
    Left<CUBE_HEADS, DIM> a;
    WindowAcc acc;
    WindowScore score;
    TASSIGN(keys, WINDOW_KV);
    TASSIGN(b, 0);
    TASSIGN(a, QueryBase);
    TASSIGN(acc, QK_ACC_BASE + ScoreBytes);
    TASSIGN(score, WINDOW_SCORE_UB);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
    wait_intra_block(PIPE_MTE1, WindowInserted);
    TEXTRACT(b, keys, 0, 0);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);
    TMATMUL<AccPhase::Final>(acc, a, b);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
    store_window(score.data(), acc.data());
    set_intra_block(PIPE_FIX, WINDOW_SCORE_READY);
}

constexpr int PvWidth = DIM / 2;
constexpr int PvBank = KEY_HALF * PvWidth * sizeof(BF);
constexpr int PvResult = VEC_HEADS * DIM * sizeof(float);
constexpr int PvLeft = VEC_HEADS * KEY_HALF * sizeof(BF);
static_assert(PvBank == RightBytes);
static_assert(4 * PvResult <= QK_ACC_BASE && 4 * PvLeft <= QueryBase);
static_assert(LOCAL_H * 2 == VEC_HEADS && LOCAL_H * DIM == PART_STRIDE);

template <int Half> __aicore__ inline void pv_half(__gm__ float *target) {
    KVTile kv;
    TASSIGN(kv, Half ? GATHER_KV_HI : GATHER_KV_LO);
    Right<KEY_HALF, PvWidth> v[2];
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        TASSIGN(v[n], n * PvBank);
        wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(EV_L0B_BASE + 2 * n));
        TEXTRACT(v[n], kv, 0, n * PvWidth);
    }
    Mat<32, KEY_HALF> prob;
    Left<VEC_HEADS, KEY_HALF> p;
    TASSIGN(prob, GATHER_P_L1);
    TASSIGN(p, Half * PvLeft);
    wait_intra_block(PIPE_MTE1, FLAG_P_READY + Half * AIV_BANK);
    TEXTRACT(p, prob, Half * VEC_HEADS, 0);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        Acc<VEC_HEADS, PvWidth> body;
        TASSIGN(body, Half * PvResult + n * (PvResult / 2));
        TMATMUL(body, p, v[n]);
        set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(EV_L0B_BASE + 2 * n));
    }
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
    Acc<VEC_HEADS, DIM> live;
    TASSIGN(live, Half * PvResult);
    ND<float, VEC_HEADS, DIM> gm(target + Half * VEC_HEADS * DIM);
    TSTORE(gm, live);
}

// Only slice zero has two independent eight-head P matrices. Keep
// separate aligned accumulators for split 0 and split 4, sharing V.
__aicore__ inline void window_pv(__gm__ float *out, int block) {
    Mat<WINDOW_KEYS, DIM> kv;
    Mat<2 * VEC_HEADS, WINDOW_KEYS> prob;
    Right<WINDOW_KEYS, DIM> v;
    Left<VEC_HEADS, WINDOW_KEYS> p, extra_p;
    Acc<VEC_HEADS, DIM> acc;
    TASSIGN(kv, WINDOW_KV);
    TASSIGN(prob, WINDOW_P_L1);
    TASSIGN(p, 2 * PvLeft);
    TASSIGN(extra_p, 3 * PvLeft);
    TASSIGN(v, 0);
    TASSIGN(acc, 2 * PvResult);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
    TEXTRACT(v, kv, 0, 0);
    wait_intra_block(PIPE_MTE1, WINDOW_P_READY);
    TEXTRACT(p, prob, 0, 0);
    if (window_tail(block)) TEXTRACT(extra_p, prob, VEC_HEADS, 0);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    TMATMUL(acc, p, v);
    if (window_tail(block)) {
        Acc<VEC_HEADS, DIM> extra;
        TASSIGN(extra, 3 * PvResult);
        TMATMUL(extra, extra_p, v);
    }
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
    using Live = Tile<TileType::Acc, float, VEC_HEADS, DIM, BLayout::ColMajor, LOCAL_H, DIM, SLayout::RowMajor, 1024>;
    Live live;
    TASSIGN(live, 2 * PvResult);
    ND<float, LOCAL_H, DIM> gm(out + reuse_window_slice(block) * PART_STRIDE);
    TSTORE(gm, live);
    if (window_tail(block)) {
        Live tail;
        TASSIGN(tail, 3 * PvResult);
        ND<float, LOCAL_H, DIM> extra(out + 4 * PART_STRIDE);
        TSTORE(extra, tail);
    }
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
}

__aicore__ inline void finish(__gm__ float *target, int block) {
    compute_qk();
    window_qk();
    set_ctrl(sbitset1(get_ctrl(), 51));
    auto *compressed = target + split_base(block) * PART_STRIDE;
    pv_half<0>(compressed);
    pv_half<1>(compressed);
    // Both K64 FIX stores precede this V1-only release. V1 already
    // consumed the score on L29 before returning the P credit on L28.
    set_intra_block(PIPE_FIX, FLAG_SCORE_READY + AIV_BANK);
    window_pv(target + token(block) * Splits * PART_STRIDE, block);
}
#elif defined(__DAV_VEC__)
#include "reuse_gather_kv.hpp"
#include "reuse_score_pv.hpp"
#include "reuse_online_merge.hpp"
#endif
} // namespace gather
} // namespace dsv41_k7::runtime::reuse
