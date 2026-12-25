// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

// TP8 sparse attention, inverse RoPE and MXFP8 output projections.
#include "dspark_width.hpp"
#include "mega_sync.hpp"
#include <cstdint>
#include <pto/pto-inst.hpp>
#include "tensor.h"
#include "intrinsic.h"
#include "sparse_dequant_vf.hpp"
#include "sparse_softmax_vf.hpp"
#include "mega_o_proj_vf.hpp"

using namespace pto;
namespace {
using F8 = float8_e4m3_t;
using E8 = float8_e8m0_t;
using Args = __gm__ int64_t*;
template <class T> __aicore__ inline __gm__ T* data(Args args, Arg arg) {
    auto tensor = reinterpret_cast<__gm__ Tensor*>(args[arg]);
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

template <class T, int R, int C, int Pitch = C>
using ND = GlobalTensor<T, Shape<1, 1, 1, R, C>, pto::Stride<R * Pitch, R * Pitch, R * Pitch, Pitch, 1>>;
template <int R>
using ProjectionPipe = TPipe<0, Direction::DIR_C2V, R * 64 * sizeof(float), 2, 2, true>;
using OAPipe = ProjectionPipe<16>;
constexpr auto ONE = TileSplitAxis::TILE_NO_SPLIT;

// Fine-grained FFTS and intra-cluster ticket map for Reuse MLA / Gather / O-Proj.
// AIV FFTS [0..10] (0..2 owned by mega_hc_mesh.hpp), AIC FFTS [0..1].
constexpr uint16_t ATTN_AIV_QA_DONE = 3;
constexpr uint16_t ATTN_AIV_KV_DONE = 4;
constexpr uint16_t ATTN_AIV_QBNORM_DONE = 5;
constexpr uint16_t ATTN_AIV_WINDOW_DONE = 6;
constexpr uint16_t ATTN_AIV_QUERY_DONE = 7;
constexpr uint16_t ATTN_AIV_PARTS_DONE = 8;
constexpr uint16_t ATTN_AIV_MERGE_DONE = 9;
constexpr uint16_t ATTN_AIV_OA_DONE = 10;
constexpr uint16_t ATTN_AIC_HC_DONE = 0;
constexpr uint16_t ATTN_AIC_PARTS_DONE = 1;
constexpr uint16_t ATTN_AIC_KV_DONE = 2;
constexpr uint16_t ATTN_AIC_QB_DONE = 3;

// Intra-block [0..15] (+16 for AIV1):
// IDs 2 and 6 are completely unused by both gather (0,3..5,7..15) and ProjectionPipe/QBPipe (0,1 on V0).
constexpr int ATTN_LOCAL_QUERY_READY = 2;    // V0 -> C (all 32, before gather::start)
constexpr int ATTN_LOCAL_HC_READY = 2;       // C -> V1 (all 32, flag 18 on C; survives gather)
constexpr int ATTN_LOCAL_KV_STAGED = 6;      // V0 & V1 -> C (all 32, 6 & 22, before gather::finish)
// Pre-gather only (fully drained on all cores before gather begins):
constexpr int ATTN_LOCAL_RESIDUAL_READY = 8; // V0 -> C (HC clusters 28..31 only)
constexpr int ATTN_LOCAL_NORM_READY = 9;     // V0 -> C (Q-A/KV clusters 0..27 only)
constexpr int ATTN_LOCAL_QKV_L1_FREE = 10;   // C -> V0 & V1 (all 32, 10 & 26)
constexpr int ATTN_LOCAL_QBNORM_READY = 11;  // V0 -> C (all 32)
constexpr int ATTN_LOCAL_KV_READY = 12;      // C -> V1 (workers 20..27 only, 28 on C)
// Post-gather only (strictly after gather::finish / attend_vector drain):
constexpr int ATTN_LOCAL_PARTS_C2V = 8;      // C -> V0 & V1 (all 32, 8 & 24, paired/direct only)
constexpr int ATTN_LOCAL_MERGE_READY = 9;    // V0 -> C (all 32)
constexpr int ATTN_LOCAL_OA_READY = 10;      // V0 -> C (all 32)

// Low clusters keep O-A throughout gather. High clusters can preload O-B below Q.
constexpr int WOA_BASE = 0;
constexpr int SWA_BASE = WOA_BASE + 4096 * 64;
constexpr int WOB_BASE_HI = 0;
constexpr int SWB_BASE_HI = WOB_BASE_HI + 1024 * 160;
constexpr int GATHER_Q_WIDE = SWA_BASE + 128 * 64;
constexpr int GATHER_Q_TAIL = GATHER_Q_WIDE + 16 * 384 * 2;
constexpr int GATHER_P_L1 = GATHER_Q_TAIL + 16 * 128 * 2;
constexpr int GATHER_KV_LO = GATHER_P_L1 + 32 * 128 * 2;
constexpr int GATHER_KV_HI = GATHER_KV_LO + 64 * 512 * 2;
// After sync 0 low clusters reuse the gather region for O-B.
constexpr int WOB_BASE_LO = GATHER_Q_WIDE;
constexpr int SWB_BASE_LO = WOB_BASE_LO + 1024 * 160;
constexpr int ACT_BASE = SWB_BASE_LO + 32 * 160;
constexpr int SACT_BASE = ACT_BASE + 16 * 4096;
static_assert(WOA_BASE == 0 && SWA_BASE == 262144 && SWA_BASE + 8192 <= GATHER_Q_WIDE);
static_assert(WOB_BASE_HI == 0 && SWB_BASE_HI == 163840 && SWB_BASE_HI + 5120 <= GATHER_Q_WIDE);
static_assert(GATHER_Q_WIDE == 270336 && GATHER_Q_TAIL == 282624 && GATHER_P_L1 == 286720);
static_assert(GATHER_KV_LO == 294912 && GATHER_KV_HI == 360448);
static_assert(GATHER_KV_HI + 65536 == 425984 && GATHER_KV_HI + 65536 <= 512 * 1024);
static_assert(WOB_BASE_LO == 270336 && SWB_BASE_LO == 434176);
static_assert(ACT_BASE == 439296 && SACT_BASE == 504832);
static_assert(ACT_BASE + 16 * 1024 <= SACT_BASE && 16 * (1024 / 32) <= 2048);
static_assert(SACT_BASE + 2048 == 506880 && SACT_BASE + 2048 <= 512 * 1024);

constexpr int PART_COUNT = 5;
constexpr int PART_STRIDE = 4224;
template <class T, int R, int C> using Vec = Tile<TileType::Vec, T, R, C>;

#ifndef MEGA_PROLOG_ONLY
// The full K=7 reuse batch has 32 compressed partitions and eight
// windows. Pair a window with the same token on clusters 16..23, whose
// low L1 is free until the O-B panel load. Other shapes keep linear IDs.
constexpr int WINDOW_START = 16;
__aicore__ inline bool pair_windows(int rows, int workers) {
    return dspark::WIDTH == 7 && rows == 8 && workers == 32;
}

__aicore__ inline int first_partition(int worker, bool paired) {
    return paired ? (worker % 8) * PART_COUNT + 1 + worker / 8 : worker;
}

__aicore__ inline bool has_window(int worker, bool paired) {
    return paired && worker >= WINDOW_START && worker < WINDOW_START + 8;
}

namespace gather {
constexpr int LOCAL_H = 8;
constexpr int CUBE_HEADS = 32;
constexpr int VEC_HEADS = CUBE_HEADS / 2;
constexpr int DIM = 512;
constexpr int STAT_HEADS = 64;
constexpr int TILE_KEYS = 128;
constexpr int KEY_HALF = 64;
constexpr int HALF_BYTES = KEY_HALF * DIM * sizeof(bfloat16_t);
// The window fits on either side of the resident query and compressed KV.
// On clusters 16..23 the low 192 KiB still belong to Q-B.
constexpr int WINDOW_KV_LO = 192 * 1024;
constexpr int WINDOW_KV_HI = GATHER_KV_HI + HALF_BYTES;
static_assert(WINDOW_KV_LO + HALF_BYTES <= GATHER_Q_WIDE);
static_assert(WINDOW_KV_HI + HALF_BYTES <= 512 * 1024);
constexpr int VEC_KEYS = 32;
constexpr int KEY_CHUNK = 64;
constexpr int QK_CHUNKS = 8;
constexpr int PV_CHUNKS = 8;
static_assert(LOCAL_H * DIM + 2 * STAT_HEADS == PART_STRIDE);
static_assert(VEC_HEADS == 16 && LOCAL_H <= VEC_HEADS && KEY_HALF == 2 * VEC_KEYS);
static_assert(QK_CHUNKS * 64 == DIM && PV_CHUNKS * KEY_CHUNK == DIM);

__aicore__ inline int64_t row_stride(Args args, Arg arg) {
    return reinterpret_cast<__gm__ Tensor*>(args[arg])->strides[0];
}

// Intra-block IDs are shared by both directions. AIC addresses lane 1 at ID + 16.
constexpr int FLAG_KV_FREE = 0;
constexpr int FLAG_P_FREE = 3;
constexpr int FLAG_KV_READY = 4;
constexpr int FLAG_P_READY = 7;
constexpr int FLAG_PV_FREE = 8;
constexpr int FLAG_PV_READY = 10;
constexpr int FLAG_SCORE_FREE = 12;
constexpr int FLAG_SCORE_READY = 13;
constexpr int FINISH_READY = 14;
constexpr int FINISH_ACK = 15;
constexpr int PV_CHANNEL_BYTES = 65536;
constexpr int SCORE_UB = 131072;
// With K=7 reuse, the first pass stages KV before the mixed barrier.
// A paired window can use the retired second PV channel for its scores
// and a separate 8 KiB block of L1 for its softmax probabilities.
constexpr int WINDOW_SCORE_UB = PV_CHANNEL_BYTES;
constexpr int WINDOW_P_L1 = WINDOW_KV_HI + HALF_BYTES;
// The window only runs with both KV tiles already in L1. Its two
// producers can reuse the notification IDs for those transfers.
constexpr int WINDOW_SCORE_READY = FLAG_KV_READY;
constexpr int WINDOW_P_READY = FLAG_KV_READY + 1;
static_assert(WINDOW_P_L1 + CUBE_HEADS * TILE_KEYS * sizeof(bfloat16_t) <= 512 * 1024);
static_assert(WINDOW_SCORE_UB + VEC_HEADS * TILE_KEYS * sizeof(float) <= SCORE_UB);
static_assert(2 * PV_CHANNEL_BYTES == SCORE_UB);

template <int R, int C>
using Mat = Tile<TileType::Mat, bfloat16_t, R, C, BLayout::ColMajor, R, C, SLayout::RowMajor>;
using PTile = Mat<CUBE_HEADS, TILE_KEYS>;
using Score = Vec<float, VEC_HEADS, TILE_KEYS>;

#if defined(__DAV_CUBE__)
constexpr int AIV_BANK = 16;
constexpr int EV_Q_TAIL = 2;
constexpr int EV_L0B_BASE = 4;
constexpr int EV_FIX_QK = 0;
constexpr int PV_ACC_LOCK_BASE = 14;
constexpr int L0_STAGE_BYTES = 16384;
constexpr int PV_ACC_STRIDE = 16384;
constexpr int QK_ACC_BASE = 131072;
static_assert(4 * L0_STAGE_BYTES <= 64 * 1024);
static_assert(CUBE_HEADS * TILE_KEYS * 2 <= L0_STAGE_BYTES && TILE_KEYS * KEY_CHUNK * 2 == L0_STAGE_BYTES);
static_assert(CUBE_HEADS * KEY_CHUNK * sizeof(float) <= PV_ACC_STRIDE);
static_assert(PV_CHUNKS * PV_ACC_STRIDE == QK_ACC_BASE);
static_assert(QK_ACC_BASE + CUBE_HEADS * TILE_KEYS * sizeof(float) <= 256 * 1024);
static_assert(CUBE_HEADS * 256 * sizeof(float) <= PV_CHANNEL_BYTES);

template <int R, int C>
using TransposedMat = Tile<TileType::Mat, bfloat16_t, R, C, BLayout::RowMajor, R, C, SLayout::ColMajor>;
template <int R, int C>
using Left = Tile<TileType::Left, bfloat16_t, R, C, BLayout::ColMajor, R, C, SLayout::RowMajor>;
template <int R, int C>
using Right = Tile<TileType::Right, bfloat16_t, R, C, BLayout::RowMajor, R, C, SLayout::ColMajor>;
template <int R, int C>
using Acc = Tile<TileType::Acc, float, R, C, BLayout::ColMajor, R, C, SLayout::RowMajor, 1024>;
template <int C>
using QLoad = Tile<TileType::Mat, bfloat16_t, VEC_HEADS, C, BLayout::ColMajor, DYNAMIC, C, SLayout::RowMajor,
                   512, PadValue::Zero>;
using QWideView = Mat<VEC_HEADS, 384>;
using QTailView = Mat<VEC_HEADS, 128>;
using KVTile = Mat<KEY_HALF, DIM>;
using KVTranspose = TransposedMat<DIM, KEY_HALF>;
using QKLeft = Left<CUBE_HEADS, 64>;
using QKRight = Right<64, TILE_KEYS>;
using QKAcc = Acc<CUBE_HEADS, TILE_KEYS>;
using PVLeft = Left<CUBE_HEADS, TILE_KEYS>;
using PVRightHalf = Right<KEY_HALF, KEY_CHUNK>;
using PVRight = Right<TILE_KEYS, KEY_CHUNK>;
using PVAcc = Acc<CUBE_HEADS, KEY_CHUNK>;
using Channel = Vec<float, CUBE_HEADS, 256>;

template <pipe_t Pipe>
__aicore__ inline void signal_both(int flag) {
    set_intra_block(Pipe, flag);
    set_intra_block(Pipe, flag + AIV_BANK);
}
template <pipe_t Pipe>
__aicore__ inline void wait_both(int flag) {
    wait_intra_block(Pipe, flag);
    wait_intra_block(Pipe, flag + AIV_BANK);
}

template <int Width>
__aicore__ inline void load_q_component(Args args, int token, int column, int base, event_t event) {
    using QShape = TileShape2D<bfloat16_t, DYNAMIC, Width>;
    using QBase = BaseShape2D<bfloat16_t, CUBE_HEADS, DIM>;
    auto q = data<bfloat16_t>(args, QUERY) + token * row_stride(args, QUERY) + column;
    QLoad<Width> tile(LOCAL_H);
    TASSIGN(tile, base);
    GlobalTensor<bfloat16_t, QShape, QBase> tensor(q, QShape(LOCAL_H, Width));
    wait_flag(PIPE_MTE1, PIPE_MTE2, event);
    TLOAD(tile, tensor);
    set_flag(PIPE_MTE2, PIPE_MTE1, event);
}

// Keep the full Cube tile pitch when extracting each half of the query heads.
template <typename DstTile, typename SrcTile>
__tf__ PTO_INTERNAL void extract_qk_left_half(DstTile& dst, SrcTile& src, int head_half, int q_chunk) {
    __ca__ bfloat16_t* dst_addr = (__ca__ bfloat16_t*)__cce_get_tile_ptr(dst.data()) + head_half * VEC_HEADS * 16;
    __cbuf__ bfloat16_t* src_addr = (__cbuf__ bfloat16_t*)__cce_get_tile_ptr(src.data());
    constexpr int blocks = VEC_HEADS / 16;
    load_cbuf_to_ca(dst_addr, src_addr, 0, q_chunk * 4, blocks, 4, blocks, 2 * blocks, 0);
}
// Each 64-key half retains the destination Right<64,128> N-panel pitch (dstStride=8).
template <typename DstTile, typename SrcTile>
__tf__ PTO_INTERNAL void extract_qk_right_half(DstTile& dst, SrcTile& src, int key_half, int d_chunk) {
    __cb__ bfloat16_t* dst_addr = (__cb__ bfloat16_t*)__cce_get_tile_ptr(dst.data()) + key_half * 1024;
    __cbuf__ bfloat16_t* src_addr = (__cbuf__ bfloat16_t*)__cce_get_tile_ptr(src.data());
    pto_load_cbuf_to_cb<false>(dst_addr, src_addr, 0, d_chunk * 4, 4, 4, 4, 8);
}

__tf__ __aicore__ inline void store_qk_final(
    Score::TileDType __out__ dst, QKAcc::TileDType __in__ src) {
    SetLoop3Para();
    auto output = (__ubuf__ float*)__cce_get_tile_ptr(dst);
    auto input = (__cc__ float*)__cce_get_tile_ptr(src);
    constexpr uint8_t dual = GetDualDstCtl<Score, QKAcc, AccToVecMode::DualModeSplitM, QuantMode_t::NoQuant>();
    constexpr uint32_t stride = GetTmovAccDstStride<Score, QKAcc>();
    pto_copy_matrix_cc_to_ub(
        output, input, 0, TILE_KEYS, CUBE_HEADS, stride, CUBE_HEADS, dual, false, 0, 3,
        QuantMode_t::NoQuant, 0, false, true, 0, 0, false, false, 0, false, false, false, false, false, false);
}

template <bool Staged, bool Second = false>
__aicore__ inline void compute_qk() {
    set_ctrl(sbitset0(get_ctrl(), 51));
    // The inactive upper half of the Cube tile reads the same padded query.
    QWideView wide;
    QTailView tail;
    TASSIGN(wide, GATHER_Q_WIDE);
    TASSIGN(tail, GATHER_Q_TAIL);
    KVTranspose key_lo, key_hi;
    TASSIGN(key_lo, Second ? WINDOW_KV_LO : GATHER_KV_LO);
    TASSIGN(key_hi, Second ? WINDOW_KV_HI : GATHER_KV_HI);
    QKLeft a[4];
    QKRight b[4];
    for (int stage = 0; stage < 4; ++stage) {
        TASSIGN(a[stage], stage * L0_STAGE_BYTES);
        TASSIGN(b[stage], stage * L0_STAGE_BYTES);
    }
    QKAcc acc;
    TASSIGN(acc, QK_ACC_BASE);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(EV_Q_TAIL));
    // The first K=7 reuse wave stages its K/V tiles before sync_mix.
    // A partial second wave still needs the producer/consumer handshake.
    if constexpr (!Staged)
        wait_both<PIPE_MTE1>(FLAG_KV_READY + Second);
    wait_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(EV_FIX_QK));
    for (int chunk = 0; chunk < QK_CHUNKS; ++chunk) {
        const int stage = chunk & 3;
        wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(stage));
        if (chunk < 6) {
            extract_qk_left_half(a[stage], wide, 0, chunk);
            extract_qk_left_half(a[stage], wide, 1, chunk);
        } else {
            extract_qk_left_half(a[stage], tail, 0, chunk - 6);
            extract_qk_left_half(a[stage], tail, 1, chunk - 6);
        }
        set_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(stage));
        wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(EV_L0B_BASE + stage));
        extract_qk_right_half(b[stage], key_lo, 0, chunk);
        extract_qk_right_half(b[stage], key_hi, 1, chunk);
        set_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(EV_L0B_BASE + stage));
        wait_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(stage));
        wait_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(EV_L0B_BASE + stage));
        if (chunk == 0) {
            TMATMUL<AccPhase::Partial>(acc, a[stage], b[stage]);
        } else if (chunk + 1 == QK_CHUNKS) {
            TMATMUL_ACC<AccPhase::Final>(acc, a[stage], b[stage]);
        } else {
            TMATMUL_ACC<AccPhase::Partial>(acc, a[stage], b[stage]);
        }
        set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(stage));
        set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(EV_L0B_BASE + stage));
    }
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(EV_Q_TAIL));
    if constexpr (!Staged)
        wait_both<PIPE_FIX>(FLAG_SCORE_FREE);
    Score score;
    TASSIGN(score, Second ? WINDOW_SCORE_UB : SCORE_UB);
    store_qk_final(score.data(), acc.data());
    signal_both<PIPE_FIX>(Second ? WINDOW_SCORE_READY : FLAG_SCORE_READY);
    set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(EV_FIX_QK));
}

template <bool Staged, bool Direct = false, bool Second = false>
__aicore__ inline void compute_pv(__gm__ float* target = nullptr) {
    set_ctrl(sbitset1(get_ctrl(), 51));
    PTile p_l1;
    KVTile kv_lo, kv_hi;
    TASSIGN(p_l1, Second ? WINDOW_P_L1 : GATHER_P_L1);
    TASSIGN(kv_lo, Second ? WINDOW_KV_LO : GATHER_KV_LO);
    TASSIGN(kv_hi, Second ? WINDOW_KV_HI : GATHER_KV_HI);
    PVLeft p;
    TASSIGN(p, 0);
    PVRightHalf v_lo[4], v_hi[4];
    for (int stage = 0; stage < 4; ++stage) {
        TASSIGN(v_lo[stage], stage * L0_STAGE_BYTES);
        TASSIGN(v_hi[stage], stage * L0_STAGE_BYTES + 8192);
    }
    PVAcc acc[PV_CHUNKS];
    constexpr int compact_stride = CUBE_HEADS * KEY_CHUNK * sizeof(float);
    constexpr int base = Direct && Second ? PV_CHUNKS * compact_stride : 0;
    static_assert(2 * PV_CHUNKS * compact_stride <= QK_ACC_BASE);
    for (int i = 0; i < PV_CHUNKS; ++i)
        TASSIGN(acc[i], base + i * (Direct ? compact_stride : PV_ACC_STRIDE));
    wait_both<PIPE_MTE1>(Second ? WINDOW_P_READY : FLAG_P_READY);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    TEXTRACT(p, p_l1, 0, 0);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    if constexpr (!Staged)
        signal_both<PIPE_MTE1>(FLAG_P_FREE);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    for (int group = 0; group < 2; ++group) {
        Channel channel;
        TASSIGN(channel, group * PV_CHANNEL_BYTES);
        for (int index = 0; index < 4; ++index) {
            const int chunk = group * 4 + index;
            const int stage = chunk & 3;
            wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(EV_L0B_BASE + stage));
            TEXTRACT(v_lo[stage], kv_lo, 0, chunk * KEY_CHUNK);
            TEXTRACT(v_hi[stage], kv_hi, 0, chunk * KEY_CHUNK);
            set_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(EV_L0B_BASE + stage));
            if (!Staged && chunk == PV_CHUNKS - 1)
                signal_both<PIPE_MTE1>(FLAG_KV_FREE);
            wait_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(EV_L0B_BASE + stage));
            PVRight v;
            TASSIGN(v, stage * L0_STAGE_BYTES);
            const int accumulator_lock = PV_ACC_LOCK_BASE + chunk;
            if constexpr (!Direct)
                get_buf(PIPE_M, accumulator_lock, false);
            TMATMUL(acc[chunk], p, v);
            if constexpr (!Direct)
                rls_buf(PIPE_M, accumulator_lock, false);
            set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(EV_L0B_BASE + stage));
            if constexpr (!Direct) {
                if (index == 0) wait_both<PIPE_FIX>(FLAG_PV_FREE + group);
                get_buf(PIPE_FIX, accumulator_lock, false);
                TINSERT<Channel, PVAcc, AccToVecMode::DualModeSplitM>(channel, acc[chunk], 0, index * KEY_CHUNK);
                rls_buf(PIPE_FIX, accumulator_lock, false);
            }
        }
        if constexpr (Direct) {
            // Each partition owns a contiguous 64 KiB bank in L0C. Publish
            // its eight live heads in one Fixpipe store after both groups.
            static_assert(PV_CHUNKS * KEY_CHUNK == DIM);
            if (group == 1) {
                using Active = Tile<TileType::Acc, float, CUBE_HEADS, DIM, BLayout::ColMajor, LOCAL_H,
                                    DIM, SLayout::RowMajor, 1024>;
                Active live;
                TASSIGN(live, base);
                ND<float, LOCAL_H, DIM> gm(target);
                set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
                wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
                TSTORE(gm, live);
            }
        } else {
            signal_both<PIPE_FIX>(FLAG_PV_READY + group);
        }
    }
    // P is live through all eight K=128 MMADs.
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
}

template <bool Staged = false>
__aicore__ inline void start(Args args, int token) {
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(EV_Q_TAIL));
    for (int stage = 0; stage < 4; ++stage) {
        set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(stage));
        set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(EV_L0B_BASE + stage));
    }
    set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(EV_FIX_QK));
    if constexpr (!Staged) {
        signal_both<PIPE_MTE1>(FLAG_KV_FREE);
        signal_both<PIPE_MTE1>(FLAG_P_FREE);
    }
    load_q_component<384>(args, token, 0, GATHER_Q_WIDE, EVENT_ID0);
    load_q_component<128>(args, token, 384, GATHER_Q_TAIL, static_cast<event_t>(EV_Q_TAIL));
}

template <bool Staged = false>
__aicore__ inline void finish(bool dual = false, __gm__ float* target = nullptr, int part = 0) {
    compute_qk<Staged>();
    if (dual) {
        // Both QK products read the same Q. Separate score tiles let
        // the second product run while the first softmax consumes its tile.
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(EV_Q_TAIL));
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(EV_Q_TAIL));
        compute_qk<Staged, true>();
    }
    if (target) {
        compute_pv<Staged, true>(target + part * PART_STRIDE);
        if (dual)
            compute_pv<Staged, true, true>(target + part / PART_COUNT * PART_COUNT * PART_STRIDE);
    } else {
        compute_pv<Staged>();
    }
    for (int stage = 0; stage < 4; ++stage) {
        wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(stage));
        wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(EV_L0B_BASE + stage));
    }
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(EV_Q_TAIL));
    wait_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(EV_FIX_QK));
    if constexpr (!Staged)
        wait_both<PIPE_FIX>(FLAG_SCORE_FREE);
    if (!target) {
        wait_both<PIPE_FIX>(FLAG_PV_FREE);
        wait_both<PIPE_FIX>(FLAG_PV_FREE + 1);
        pipe_barrier(PIPE_ALL);
        wait_both<PIPE_MTE1>(FINISH_ACK);
        pipe_barrier(PIPE_ALL);
        signal_both<PIPE_FIX>(FINISH_READY);
    }
}
#elif defined(__DAV_VEC__)
template <typename T, int R, int C>
using GM = GlobalTensor<T, TileShape2D<T, R, C>, BaseShape2D<T, R, C>>;

// Gather reserves the original 240 KiB UB layout through sync 0.
constexpr int RAW_SLOTS = 3;
constexpr int NZ_SLOTS = 2;
constexpr int SCORE_BYTES = VEC_HEADS * TILE_KEYS * sizeof(float);
constexpr int P_STAGING_UB = 147456;
constexpr int P_STAGING_BYTES = (VEC_HEADS + 1) * TILE_KEYS * sizeof(bfloat16_t);
constexpr int MAX_STATE_UB = 155904;
constexpr int DEN_STATE_UB = 156416;
constexpr int ALPHA_STATE_UB = 156928;
constexpr int STATE_SLOT_STRIDE = 256;
// Raw slots use 32 packed rows with a 544-byte UB row stride.
constexpr int RAW_UB = 157696;
constexpr int RAW_STRIDE = 17408;
constexpr int NZ_UB = 209920;
constexpr int NZ_STRIDE = 17408;
constexpr int GATHER_ID_UB = 244736;
constexpr int GATHER_ID_STRIDE = VEC_KEYS * sizeof(int32_t);
constexpr int SOFTMAX_ID_UB = 245120;
constexpr int UB_USED = 240 * 1024;
static_assert(SCORE_UB + SCORE_BYTES <= P_STAGING_UB);
static_assert(P_STAGING_UB + P_STAGING_BYTES <= MAX_STATE_UB);
static_assert(MAX_STATE_UB + 2 * STATE_SLOT_STRIDE == DEN_STATE_UB);
static_assert(DEN_STATE_UB + 2 * STATE_SLOT_STRIDE == ALPHA_STATE_UB);
static_assert(ALPHA_STATE_UB + 2 * STATE_SLOT_STRIDE <= RAW_UB);
static_assert(RAW_UB + RAW_SLOTS * RAW_STRIDE == NZ_UB);
static_assert(NZ_UB + NZ_SLOTS * NZ_STRIDE == GATHER_ID_UB);
static_assert(GATHER_ID_UB + RAW_SLOTS * GATHER_ID_STRIDE == SOFTMAX_ID_UB);
static_assert(SOFTMAX_ID_UB + TILE_KEYS * sizeof(int32_t) <= UB_USED && UB_USED == 245760);

// AIV in-pipe events.
constexpr int EV_SOFTMAX_ID = 0;
constexpr int EV_RAW0 = 2;
constexpr int EV_RAW1 = 3;
constexpr int EV_RAW2 = 4;
constexpr int EV_NZ0 = 5;
constexpr int EV_NZ1 = 6;
constexpr int EV_P_STAGE = 7;

using State = Vec<float, 1, VEC_HEADS>;
using PStaging = Tile<TileType::Vec, bfloat16_t, VEC_HEADS, TILE_KEYS, BLayout::ColMajor, VEC_HEADS, TILE_KEYS,
                      SLayout::RowMajor, 512, PadValue::Null, CompactMode::RowPlusOne>;
using SoftmaxIds = Vec<int32_t, 1, TILE_KEYS>;
using GatherIds = Vec<int32_t, 1, VEC_KEYS>;
using NzChunk = Tile<TileType::Vec, bfloat16_t, 16, DIM, BLayout::ColMajor, 16, DIM, SLayout::RowMajor, 512,
                     PadValue::Null, CompactMode::RowPlusOne>;
using ChunkIds = Vec<int32_t, 1, 16>;

template <bool FP4>
__aicore__ inline void gather_rows(__gm__ uint8_t* cache, __gm__ const int32_t* indices, int raw_base) {
    constexpr int row_bytes = FP4 ? 320 : 544;
    constexpr uint64_t cache_line_bytes = 64;
    const uint64_t first_line = reinterpret_cast<uint64_t>(indices) & ~(cache_line_bytes - 1);
    const uint64_t last_line = reinterpret_cast<uint64_t>(indices + VEC_KEYS - 1) & ~(cache_line_bytes - 1);
    // Refresh every scalar index cache line, including unaligned tensor views.
    for (uint64_t line = first_line; line <= last_line; line += cache_line_bytes) {
        dcci(reinterpret_cast<__gm__ void*>(line), cache_line_t::SINGLE_CACHE_LINE);
    }
    dsb(DSB_DDR);
    const int first_index = indices[0];
    const int64_t index_step = static_cast<int64_t>(indices[1]) - first_index;
    bool strided = first_index >= 0 && index_step > 0;
    // Coalesce a fully valid arithmetic run into one 32-row transfer.
    for (int row = 2; row < VEC_KEYS && strided; ++row) {
        strided = indices[row] == (int64_t)first_index + (int64_t)row * index_step;
    }
    if (strided) {
        Tile<TileType::Vec, uint8_t, VEC_KEYS, 544, BLayout::RowMajor, VEC_KEYS, row_bytes> rows;
        TASSIGN(rows, raw_base);
        using RowsStride = pto::Stride<1, 1, 1, DYNAMIC, 1>;
        using RowsShape = Shape<1, 1, 1, VEC_KEYS, row_bytes>;
        GlobalTensor<uint8_t, RowsShape, RowsStride> input(
            cache + (int64_t)first_index * row_bytes, RowsShape(),
            RowsStride(1, 1, 1, (int64_t)index_step * row_bytes, 1));
        TLOAD(rows, input);
        return;
    }
    for (int row = 0; row < VEC_KEYS; row += 2) {
        const int a = indices[row];
        const int b = indices[row + 1];
        const int first = a < b ? a : b;
        const int second = a < b ? b : a;
        if (first >= 0 && second > first) {
            Tile<TileType::Vec, uint8_t, 2, 544, BLayout::RowMajor, 2, row_bytes> pair;
            TASSIGN(pair, raw_base + row * 544);
            using PairStride = pto::Stride<1, 1, 1, DYNAMIC, 1>;
            using PairShape = Shape<1, 1, 1, 2, row_bytes>;
            GlobalTensor<uint8_t, PairShape, PairStride> input(
                cache + (int64_t)first * row_bytes, PairShape(),
                PairStride(1, 1, 1, (int64_t)(second - first) * row_bytes, 1));
            TLOAD(pair, input);
        } else {
            for (int index = 0; index < 2; ++index) {
                const int physical = index == 0 ? a : b;
                if (physical < 0) continue;
                Vec<uint8_t, 1, row_bytes> value;
                TASSIGN(value, raw_base + (row + index) * 544);
                GM<uint8_t, 1, row_bytes> input(cache + (int64_t)physical * row_bytes);
                TLOAD(value, input);
            }
        }
    }
}

__aicore__ inline void gather_half(__gm__ uint8_t* cache, __gm__ int32_t* indices, bool compressed, int half) {
    const int raw_base = RAW_UB + half * RAW_STRIDE;
    GatherIds ids;
    TASSIGN(ids, GATHER_ID_UB + half * GATHER_ID_STRIDE);
    GM<int32_t, 1, VEC_KEYS> ids_gm(indices);
    TLOAD(ids, ids_gm);
    if (compressed)
        gather_rows<true>(cache, indices, raw_base);
    else
        gather_rows<false>(cache, indices, raw_base);
}

__aicore__ inline void gather_compressed(Args args, int worker, int lane) {
    int token = worker / PART_COUNT;
    int part = worker % PART_COUNT;
    auto indices = data<int32_t>(args, COMPRESSED_INDICES) + token * row_stride(args, COMPRESSED_INDICES)
                   + (part - 1) * TILE_KEYS + lane * VEC_KEYS;
    auto cache = data<uint8_t>(args, COMPRESSED);
    gather_half(cache, indices, true, 0);
    gather_half(cache, indices + KEY_HALF, true, 1);
}

template <bool Second = false>
__aicore__ inline void dequant_half(bool compressed, int lane, int half) {
    const int raw_base = RAW_UB + half * RAW_STRIDE;
    const int id_base = GATHER_ID_UB + half * GATHER_ID_STRIDE;
    constexpr int low = Second ? WINDOW_KV_LO : GATHER_KV_LO;
    constexpr int high = Second ? WINDOW_KV_HI : GATHER_KV_HI;
    const int kv_base = half == 0 ? low : high;
    NzChunk nz[2];
    TASSIGN(nz[0], NZ_UB);
    TASSIGN(nz[1], NZ_UB + NZ_STRIDE);
    wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(EV_RAW0 + half));
    for (int chunk = 0; chunk < 2; ++chunk) {
        ChunkIds ids;
        Vec<uint8_t, 16, 544> packed_rows;
        TASSIGN(ids, id_base + chunk * 16 * (int)sizeof(int32_t));
        TASSIGN(packed_rows, raw_base + chunk * 16 * 544);
        wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(EV_NZ0 + chunk));
        if (compressed) {
            sparse_dequant::decode_nz<true, NzChunk, decltype(packed_rows), ChunkIds>(
                nz[chunk].data(), packed_rows.data(), ids.data());
        } else {
            sparse_dequant::decode_nz<false, NzChunk, decltype(packed_rows), ChunkIds>(
                nz[chunk].data(), packed_rows.data(), ids.data());
        }
        set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(EV_NZ0 + chunk));
    }
    set_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(EV_RAW0 + half));
    Mat<KEY_HALF, DIM> kv;
    TASSIGN(kv, kv_base);
    for (int chunk = 0; chunk < 2; ++chunk) {
        wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(EV_NZ0 + chunk));
        TINSERT(kv, nz[chunk], lane * VEC_KEYS + chunk * 16, 0);
        set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(EV_NZ0 + chunk));
    }
}

template <bool Staged, bool Second = false>
__aicore__ inline void softmax_publish(__gm__ int32_t* indices, int lane) {
    SoftmaxIds ids;
    TASSIGN(ids, SOFTMAX_ID_UB);
    GM<int32_t, 1, TILE_KEYS> ids_gm(indices);
    wait_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(EV_SOFTMAX_ID));
    TLOAD(ids, ids_gm);
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(EV_SOFTMAX_ID));
    wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(EV_SOFTMAX_ID));
    wait_intra_block(PIPE_V, Second ? WINDOW_SCORE_READY : FLAG_SCORE_READY);
    Score score;
    TASSIGN(score, Second ? WINDOW_SCORE_UB : SCORE_UB);
    State maximum, denominator, next_max, correction;
    TASSIGN(maximum, MAX_STATE_UB);
    TASSIGN(next_max, MAX_STATE_UB + VEC_HEADS * (int)sizeof(float));
    TASSIGN(denominator, DEN_STATE_UB);
    TASSIGN(correction, ALPHA_STATE_UB + STATE_SLOT_STRIDE);
    TEXPANDS(maximum, -1e30f);
    TEXPANDS(denominator, 0.0f);
    wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(EV_P_STAGE));
    PStaging weights;
    TASSIGN(weights, P_STAGING_UB);
    sparse_softmax::update<decltype(weights), decltype(score), decltype(ids), decltype(maximum)>(
        weights.data(), next_max.data(), denominator.data(), correction.data(), score.data(), ids.data(),
        maximum.data(), denominator.data(), lane == 0 ? LOCAL_H : 0);
    TMOV(maximum, next_max);
    if constexpr (!Staged)
        set_intra_block(PIPE_V, FLAG_SCORE_FREE);
    set_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(EV_SOFTMAX_ID));
    set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(EV_P_STAGE));
    PTile p_l1;
    TASSIGN(p_l1, Second ? WINDOW_P_L1 : GATHER_P_L1);
    wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(EV_P_STAGE));
    if constexpr (!Staged)
        wait_intra_block(PIPE_MTE3, FLAG_P_FREE);
    TINSERT(p_l1, weights, lane * VEC_HEADS, 0);
    set_intra_block(PIPE_MTE3, Second ? WINDOW_P_READY : FLAG_P_READY);
    set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(EV_P_STAGE));
}

__aicore__ inline void store_stats(__gm__ float* base, State& maximum, State& denominator) {
    GM<float, 1, VEC_HEADS> max_gm(base + LOCAL_H * DIM);
    GM<float, 1, VEC_HEADS> den_gm(base + LOCAL_H * DIM + STAT_HEADS);
    TSTORE(max_gm, maximum);
    TSTORE(den_gm, denominator);
}

// Lane 0 owns the live heads. Both lanes retire the UB channels when used.
__aicore__ inline void update_pv(__gm__ float* base, int lane, bool direct) {
    State maximum, denominator;
    TASSIGN(maximum, MAX_STATE_UB);
    TASSIGN(denominator, DEN_STATE_UB);
    // With direct Fixpipe stores, only the two softmax statistics need UB.
    if (direct) {
        if (lane == 0) {
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            store_stats(base, maximum, denominator);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        }
        return;
    }
    for (int channel = 0; channel < 2; ++channel) {
        wait_intra_block(PIPE_V, FLAG_PV_READY + channel);
        if (lane == 0) {
            const auto event = static_cast<event_t>(channel);
            set_flag(PIPE_V, PIPE_MTE3, event);
            wait_flag(PIPE_V, PIPE_MTE3, event);
            Tile<TileType::Vec, float, VEC_HEADS, 256, BLayout::RowMajor, DYNAMIC, 256> active(LOCAL_H);
            TASSIGN(active, channel * PV_CHANNEL_BYTES);
            using Shape = TileShape2D<float, DYNAMIC, 256>;
            using Base = BaseShape2D<float, CUBE_HEADS, DIM>;
            GlobalTensor<float, Shape, Base> numerator(base + channel * 256, Shape(LOCAL_H, 256));
            TSTORE(numerator, active);
            if (channel == 0) {
                store_stats(base, maximum, denominator);
            }
            set_flag(PIPE_MTE3, PIPE_V, event);
            wait_flag(PIPE_MTE3, PIPE_V, event);
        }
        set_intra_block(PIPE_V, FLAG_PV_FREE + channel);
    }
}

// decode_metadata builds a contiguous logical window on 128-row pages.
// A 32-row slice touches at most two pages, even across a circular wrap.
__aicore__ inline void window_run(__gm__ uint8_t* cache, int slot, int base, int rows) {
    Tile<TileType::Vec, uint8_t, VEC_KEYS, 544, BLayout::RowMajor, -1, 544> raw(rows);
    TASSIGN(raw, base);
    using ShapeT = Shape<1, 1, 1, -1, 544>;
    using Pitch = pto::Stride<17408, 17408, 17408, 544, 1>;
    GlobalTensor<uint8_t, ShapeT, Pitch> src(cache + (int64_t)slot * 544, ShapeT(1, 1, 1, rows, 544), Pitch());
    TLOAD(raw, src);
}

__aicore__ inline void window_half(__gm__ uint8_t* cache, __gm__ int32_t* ids, int half) {
    dcci(ids, cache_line_t::SINGLE_CACHE_LINE);
    dcci(ids + VEC_KEYS - 1, cache_line_t::SINGLE_CACHE_LINE);
    dsb(DSB_DDR);
    int first = ids[0], last = ids[VEC_KEYS - 1];
    if (first < 0 || last < 0) {
        gather_half(cache, ids, false, half);
        return;
    }
    GatherIds keys;
    TASSIGN(keys, GATHER_ID_UB + half * GATHER_ID_STRIDE);
    GM<int32_t, 1, VEC_KEYS> gm(ids);
    TLOAD(keys, gm);
    int base = RAW_UB + half * RAW_STRIDE;
    if (last == first + VEC_KEYS - 1) {
        window_run(cache, first, base, VEC_KEYS);
    } else {
        int left = 128 - (first & 127);
        if (left < VEC_KEYS && (last & 127) == VEC_KEYS - left - 1) {
            window_run(cache, first, base, left);
            window_run(cache, last - (VEC_KEYS - left - 1), base + left * 544, VEC_KEYS - left);
        } else {
            gather_rows<false>(cache, ids, base);
        }
    }
}

// The caller has retired Q-A, KV and HC. Q-B uses only the low L1 and UB banks.
// Drain both staging slots before the next phase reuses their event IDs.
template <bool Second = false>
__aicore__ inline void prepare_kv(Args args, int worker, int lane) {
    const bool compressed = worker % PART_COUNT != 0;
    auto indices = data<int32_t>(args, WINDOW_INDICES)
                   + (worker / PART_COUNT) * row_stride(args, WINDOW_INDICES) + lane * VEC_KEYS;
    set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(EV_NZ0));
    set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(EV_NZ1));
    for (int half = 0; half < 2; ++half) {
        if (!compressed)
            window_half(data<uint8_t>(args, WINDOW), indices + half * KEY_HALF, half);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(EV_RAW0 + half));
    }
    dequant_half<Second>(compressed, lane, 0);
    dequant_half<Second>(compressed, lane, 1);
    wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(EV_NZ0));
    wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(EV_NZ1));
    wait_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(EV_RAW0));
    wait_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(EV_RAW1));
}

template <bool KvReady>
__aicore__ inline void attend_vector(Args args, int worker, int lane, bool dual = false) {
    constexpr bool staged = KvReady && dspark::WIDTH == 7;
    const int token = worker / PART_COUNT;
    const int part = worker % PART_COUNT;
    const bool compressed = part != 0;
    const Arg source = compressed ? COMPRESSED_INDICES : WINDOW_INDICES;
    auto cache = data<uint8_t>(args, compressed ? COMPRESSED : WINDOW);
    auto indices = data<int32_t>(args, source) + token * row_stride(args, source);
    if (compressed)
        indices += (part - 1) * TILE_KEYS;
    set_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(EV_SOFTMAX_ID));
    set_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(EV_RAW2));
    set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(EV_NZ0));
    set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(EV_NZ1));
    set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(EV_P_STAGE));
    if constexpr (!staged)
        set_intra_block(PIPE_V, FLAG_SCORE_FREE);
    // Paired reuse has no second wave. The mixed barrier publishes both
    // the Cube numerators and the vector statistics before merge.
    const bool direct = KvReady && pair_windows(args[TOKENS], 32);
    if (!direct) {
        set_intra_block(PIPE_V, FLAG_PV_FREE);
        set_intra_block(PIPE_V, FLAG_PV_FREE + 1);
    }

    if constexpr (KvReady) {
        if constexpr (!staged)
            wait_intra_block(PIPE_MTE3, FLAG_KV_FREE);
        set_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(EV_RAW0));
        set_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(EV_RAW1));
    } else {
        gather_half(cache, indices + lane * VEC_KEYS, compressed, 0);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(EV_RAW0));
        gather_half(cache, indices + KEY_HALF + lane * VEC_KEYS, compressed, 1);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(EV_RAW1));
        wait_intra_block(PIPE_MTE3, FLAG_KV_FREE);
        dequant_half(compressed, lane, 0);
        dequant_half(compressed, lane, 1);
    }
    if constexpr (!staged)
        set_intra_block(PIPE_MTE3, FLAG_KV_READY);
    softmax_publish<staged>(indices, lane);
    update_pv(data<float>(args, PARTS) + worker * PART_STRIDE, lane, direct);
    if (dspark::WIDTH == 7 && dual) {
        auto win = data<int32_t>(args, WINDOW_INDICES) + token * row_stride(args, WINDOW_INDICES);
        softmax_publish<true, true>(win, lane);
        update_pv(data<float>(args, PARTS) + token * PART_COUNT * PART_STRIDE, lane, direct);
    }

    wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(EV_P_STAGE));
    wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(EV_NZ0));
    wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(EV_NZ1));
    wait_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(EV_SOFTMAX_ID));
    wait_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(EV_RAW0));
    wait_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(EV_RAW1));
    wait_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(EV_RAW2));
    if constexpr (!staged) {
        wait_intra_block(PIPE_MTE3, FLAG_P_FREE);
        wait_intra_block(PIPE_MTE3, FLAG_KV_FREE);
    }
    if (!direct) {
        pipe_barrier(PIPE_ALL);
        set_intra_block(PIPE_MTE3, FINISH_ACK);
        wait_intra_block(PIPE_V, FINISH_READY);
        pipe_barrier(PIPE_ALL);
    }
}
#endif
} // namespace gather
#endif

#if defined(__DAV_CUBE__)
template <int R, int C, Layout L>
using Scale = GlobalTensor<E8, TileShape2D<E8, R, C, L>, BaseShape2D<E8, R, C, L>, L>;
template <int R, int C> using Mat = Tile<TileType::Mat, F8, R, C, BLayout::ColMajor, R, C, SLayout::RowMajor, 512>;
template <int K>
using ScaleA = Tile<TileType::Mat, E8, 16, K / 32, BLayout::RowMajor, 16, K / 32, SLayout::RowMajor, 32>;
template <int K, int N>
using ScaleB = Tile<TileType::Mat, E8, K / 32, N, BLayout::ColMajor, K / 32, N, SLayout::ColMajor, 32>;
template <int N> using Acc = Tile<TileType::Acc, float, 16, N, BLayout::ColMajor, 16, N, SLayout::RowMajor, 1024>;

template <int K, int N, int Width>
__aicore__ inline void load_panel(Mat<K, N>& w, ScaleB<K, N>& sw, __gm__ F8* weights, __gm__ E8* scales, int panel) {
    using NZ = GlobalTensor<F8, Shape<1, N / 32, K / 16, 16, 32>,
                            pto::Stride<K * Width, K * 32, 512, 32, 1>, Layout::NZ>;
    NZ g(weights + panel * K * N);
    Scale<K / 32, N, Layout::MX_B_NN> gs(scales + panel * (K / 32) * N);
    TLOAD<pto::TLoadL2Hint::NotAllocKeep>(w, g);
    TLOAD<pto::TLoadL2Hint::NotAllocKeep>(sw, gs);
}

template <int K, int Base = ACT_BASE, int ScaleBase = SACT_BASE, int LiveRows = 16>
__aicore__ inline void load_activation(Mat<16, K>& a, ScaleA<K>& sa, __gm__ F8* x, __gm__ E8* scales,
                                       bool scales_first = false) {
    TASSIGN(a, Base);
    TASSIGN(sa, ScaleBase);
    // The fused paths use at most eight rows. Retain the 16-row NZ pitch
    // expected by TEXTRACT and the original group-32 scale layout.
    Tile<TileType::Mat, F8, 16, K, BLayout::ColMajor, LiveRows, K, SLayout::RowMajor, 512> live;
    TASSIGN(live, Base);
    ND<F8, LiveRows, K> gx(x);
    Scale<16, K / 32, Layout::MX_A_ZZ> gs(scales);
    // Alternate payload and scale issue order across adjacent clusters to reduce L2 contention.
    if (!scales_first)
        TLOAD(live, gx);
    TLOAD(sa, gs);
    if (scales_first)
        TLOAD(live, gx);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
}

// L0 MX scale addresses track the operand addresses divided by 16.
template <int FullK, int K, int N>
__aicore__ inline void project(Mat<16, FullK>& x, ScaleA<FullK>& sx, Mat<FullK, N>& w, ScaleB<FullK, N>& sw,
                               Acc<N>& acc, bool weight_ready = false) {
    constexpr int A_BYTES = 16 * K;
    constexpr int B_BYTES = K * N;
    // K640 x N64 and K320 x N128 each occupy 40 KiB of L0B.
    constexpr int Banks = B_BYTES > 32768 ? 1 : 2;
    constexpr int PreloadSteps = FullK / K < Banks ? FullK / K : Banks;
    static_assert(FullK % K == 0 && K % 64 == 0);
    static_assert(Banks * A_BYTES <= 65536 && Banks * B_BYTES <= 65536);
    static_assert(Banks * (A_BYTES / 16) <= 4096 && Banks * (B_BYTES / 16) <= 4096);
    static_assert(16 * N * sizeof(float) <= 256 * 1024);
    static_assert(K % 32 == 0 && N % 32 == 0);
    TASSIGN(acc, 0);
    if (weight_ready) {
        // Pre-stage initial L0B banks from resident L1 weights while activation MTE2 is in flight.
#pragma unroll
        for (int s = 0; s < PreloadSteps; ++s) {
            Tile<TileType::Right, F8, K, N, BLayout::RowMajor, K, N, SLayout::ColMajor, 512> b;
            Tile<TileType::ScaleRight, E8, K / 32, N, BLayout::ColMajor, K / 32, N, SLayout::ColMajor, 32> sb;
            TASSIGN(b, s * B_BYTES);
            TASSIGN(sb, s * (B_BYTES / 16));
            TExtractToB<decltype(b), Mat<FullK, N>, true, false>(b.data(), w.data(), s * K, 0);
            TEXTRACT(sb, sw, s * (K / 32), 0);
        }
    }
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    for (int step = 0; step < FullK / K; ++step) {
        int bank = step % Banks;
        auto flag = static_cast<event_t>(bank);
        Tile<TileType::Left, F8, 16, K, BLayout::ColMajor, 16, K, SLayout::RowMajor, 512> a;
        Tile<TileType::Right, F8, K, N, BLayout::RowMajor, K, N, SLayout::ColMajor, 512> b;
        Tile<TileType::ScaleLeft, E8, 16, K / 32, BLayout::RowMajor, 16, K / 32, SLayout::RowMajor, 32> sa;
        Tile<TileType::ScaleRight, E8, K / 32, N, BLayout::ColMajor, K / 32, N, SLayout::ColMajor, 32> sb;
        TASSIGN(a, bank * A_BYTES);
        TASSIGN(b, bank * B_BYTES);
        TASSIGN(sa, bank * (A_BYTES / 16));
        TASSIGN(sb, bank * (B_BYTES / 16));
        if (step >= Banks)
            wait_flag(PIPE_M, PIPE_MTE1, flag);
        TEXTRACT(a, x, 0, step * K);
        TEXTRACT(sa, sx, 0, step * (K / 32));
        if (!weight_ready || step >= PreloadSteps) {
            // K and N are aligned and the destination contains full B8 fractals.
            TExtractToB<decltype(b), Mat<FullK, N>, true, false>(b.data(), w.data(), step * K, 0);
            TEXTRACT(sb, sw, step * (K / 32), 0);
        }
        set_flag(PIPE_MTE1, PIPE_M, flag);
        wait_flag(PIPE_MTE1, PIPE_M, flag);
        if (step == 0)
            TMATMUL_MX(acc, a, sa, b, sb);
        else
            TMATMUL_MX(acc, acc, a, sa, b, sb);
        if (step + Banks < FullK / K)
            set_flag(PIPE_M, PIPE_MTE1, flag);
    }
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    // Retire final Banks TMATMUL_MX reads of L0A/L0B before any subsequent weight_ready L0B extract.
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
}

#ifndef MEGA_PROLOG_ONLY
template <int LiveRows = 16, bool HasProlog = false>
__aicore__ inline void cube(Args args, int worker, int workers, int preload_mode,
                            __gm__ float* parts = nullptr) {
    Mat<4096, 64> wa;
    ScaleB<4096, 64> sa;
    Mat<1024, 160> wb;
    ScaleB<1024, 160> sb;
    TASSIGN(wa, WOA_BASE);
    TASSIGN(sa, SWA_BASE);
    TASSIGN(wb, worker < 16 ? WOB_BASE_LO : WOB_BASE_HI);
    TASSIGN(sb, worker < 16 ? SWB_BASE_LO : SWB_BASE_HI);

    // Phase 0. Queue Q and its MTE2 events ahead of the weight transfers (or preload weights
    // ahead of ATTN_LOCAL_QUERY_READY when HasProlog overlaps Q-B query_rope and prepare_kv).
    const bool active = worker < args[TOKENS] * PART_COUNT;
    const bool early_b = preload_mode == 1 && worker >= 16 && worker < 32;
    const uint64_t saved_ctrl = get_ctrl();
    constexpr bool staged = dspark::WIDTH == 7 && LiveRows == 8;
    const bool paired = LiveRows == 8 && HasProlog && pair_windows(args[TOKENS], workers);
    if constexpr (HasProlog) {
        if (worker < 16) {
            load_panel<4096, 64, 1024>(wa, sa, data<F8>(args, WOA), data<E8>(args, SWA), worker);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
        } else if (early_b) {
            load_panel<1024, 160, 5120>(wb, sb, data<F8>(args, WOB), data<E8>(args, SWB), worker);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        }
        mega_sync::aic_wait<ATTN_AIC_QB_DONE, PIPE_MTE2>();
        mega_sync::aic_wait_aiv0<ATTN_LOCAL_QUERY_READY, PIPE_MTE2>();
        if (active)
            gather::start<staged>(args, first_partition(worker, paired) / PART_COUNT);
        mega_sync::aic_wait_both<ATTN_LOCAL_KV_STAGED, PIPE_MTE1>();
        if (active)
            gather::finish<staged>(has_window(worker, paired), paired ? parts : nullptr,
                                   first_partition(worker, paired));
    } else {
        if (active)
            gather::start<staged>(args, first_partition(worker, paired) / PART_COUNT);
        if (worker < 16) {
            load_panel<4096, 64, 1024>(wa, sa, data<F8>(args, WOA), data<E8>(args, SWA), worker);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
        } else if (early_b) {
            load_panel<1024, 160, 5120>(wb, sb, data<F8>(args, WOB), data<E8>(args, SWB), worker);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        }
        if (active)
            gather::finish<staged>(has_window(worker, paired), paired ? parts : nullptr,
                                   first_partition(worker, paired));
    }
    if constexpr (dspark::WIDTH == 7) {
        if (!paired && worker + workers < args[TOKENS] * PART_COUNT) {
            gather::start(args, (worker + workers) / PART_COUNT);
            gather::finish();
        }
    }
    set_ctrl(sbitset0(saved_ctrl, pto::MAD_MODE_BIT));
    if (paired) {
        // Publish direct Fixpipe PARTS numerators to AIV merge without waiting on WOB preloads.
        mega_sync::aic_signal<ATTN_AIC_PARTS_DONE>();
        mega_sync::aic_forward_to_aiv<ATTN_AIC_PARTS_DONE, ATTN_LOCAL_PARTS_C2V, true, true>();
    }

    // Phase 1. Gather L1 is free on this cluster. Load remaining O-B panels concurrently with merge.
    // For !HasProlog K=7 (two-wave gather), wait for AIVs to finish Wave 1 gather before loading
    // 5.2 MB of cold-HBM WOB so workers 8..31 never contend with Wave 1 AIV MTE2 KV reads.
    if constexpr (!HasProlog && dspark::WIDTH == 7)
        mega_sync::aic_wait_aiv0<ATTN_LOCAL_PARTS_C2V, PIPE_MTE2>();
    if (worker < 32 && !early_b) {
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        load_panel<1024, 160, 5120>(wb, sb, data<F8>(args, WOB), data<E8>(args, SWB), worker);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
    }

    // Phase 2. One-way AIV -> AIC merge release; reuse gather flags after all AIVs retired gather.
    mega_sync::aic_wait_aiv0<ATTN_LOCAL_MERGE_READY, PIPE_MTE2>();
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
    ProjectionPipe<LiveRows> pipe(nullptr, 0, 0);
    set_intra_block(PIPE_MTE1, 14);
    set_intra_block(PIPE_MTE1, 30);
    if (worker < 16)
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
    for (int tile = worker; tile < 16; tile += workers) {
        if (tile >= workers) {
            pipe_barrier(PIPE_ALL);
            load_panel<4096, 64, 1024>(wa, sa, data<F8>(args, WOA), data<E8>(args, SWA), tile);
        }
        Mat<16, 4096> x;
        ScaleA<4096> sx;
        load_activation<4096, ACT_BASE, SACT_BASE, LiveRows>(
            x, sx, data<F8>(args, PAYLOAD), data<E8>(args, SCALES), (worker & 1) != 0);
        Acc<64> acc;
        project<4096, 512, 64>(x, sx, wa, sa, acc, tile < workers);
        using LiveAcc = Tile<TileType::Acc, float, 16, 64, BLayout::ColMajor, LiveRows, 64, SLayout::RowMajor, 1024>;
        LiveAcc live;
        TASSIGN(live, 0);
        TPUSH<ProjectionPipe<LiveRows>, LiveAcc, ONE>(pipe, live);
    }
    if (worker < 16) {
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
    }

    // Phase 3. One-way AIV -> AIC O-A release; only smaller allocations need a second weight wave.
    mega_sync::aic_wait_aiv0<ATTN_LOCAL_OA_READY, PIPE_MTE2>();
    if (worker < 32)
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
    for (int block = worker; block < 32; block += workers) {
        if (block >= workers) {
            pipe_barrier(PIPE_ALL);
            TASSIGN(wb, block < 16 ? WOB_BASE_LO : WOB_BASE_HI);
            TASSIGN(sb, block < 16 ? SWB_BASE_LO : SWB_BASE_HI);
            load_panel<1024, 160, 5120>(wb, sb, data<F8>(args, WOB), data<E8>(args, SWB), block);
        }
        Mat<16, 1024> x;
        ScaleA<1024> sx;
        load_activation<1024, ACT_BASE, SACT_BASE, LiveRows>(
            x, sx, data<F8>(args, QUANT), data<E8>(args, SCALES_B), (worker & 1) != 0);
        Acc<160> acc;
        project<1024, 128, 160>(x, sx, wb, sb, acc, block < workers);
        ND<bfloat16_t, 16, 160, 5120> out(data<bfloat16_t>(args, PARTIAL) + block * 160);
        TSTORE(out, acc);
    }
}
#endif
#endif

#if defined(__DAV_VEC__) && !defined(MEGA_PROLOG_ONLY)
template <int R, int C> using Rows = Tile<TileType::Vec, float, R, C, BLayout::RowMajor, -1, C>;
using Strip = Vec<float, 16, 64>;

// UB starts with two TPipe slots, followed by the merge inputs and the shared quantizer.
constexpr int NUM_BASE = 2 * 4096;
constexpr int MAX_BASE = NUM_BASE + 80 * 64 * 4;
constexpr int SUM_BASE = MAX_BASE + 80 * 8 * 4;
constexpr int COS_BASE = SUM_BASE + 80 * 8 * 4;
constexpr int SIN_BASE = COS_BASE + 16 * 32 * 4;
constexpr int SINK_BASE = SIN_BASE + 16 * 32 * 4;
constexpr int MERGED_BASE = SINK_BASE + 256;
constexpr int ROUND_BASE = MERGED_BASE + 4096;
constexpr int ABS_BASE = ROUND_BASE + 4096;
constexpr int INV_BASE = ABS_BASE + 256;
constexpr int PACK_BASE = INV_BASE + 256;
constexpr int EXP_BASE = PACK_BASE + 1024;
static_assert(EXP_BASE + 64 <= 240 * 1024);

template <int R, int C, int Pitch>
__aicore__ inline void load_rows(Rows<R, C>& tile, __gm__ float* src, int rows) {
    using Dims = Shape<1, 1, 1, -1, C>;
    using PitchT = pto::Stride<R * Pitch, R * Pitch, R * Pitch, Pitch, 1>;
    GlobalTensor<float, Dims, PitchT> gm(src, Dims(1, 1, 1, rows, C), PitchT());
    TLOAD(tile, gm);
}

template <bool Rope>
__aicore__ inline void merge(Args args, Strip& merged, int w, int rows) {
    using Stats = Rows<80, 8>;
    using Values = Rows<80, 64>;
    using Sink = Vec<float, 1, 8>;
    using Trig = Rows<16, 32>;
    int parts = rows * PART_COUNT;
    Stats maxima(parts), sums(parts);
    Values numerators(parts);
    Sink sink;
    Trig cosine(rows), sine(rows);
    TASSIGN(maxima, MAX_BASE);
    TASSIGN(sums, SUM_BASE);
    TASSIGN(numerators, NUM_BASE);
    TASSIGN(sink, SINK_BASE);
    TASSIGN(cosine, COS_BASE);
    TASSIGN(sine, SIN_BASE);
    ND<float, 1, 8> gsink(data<float>(args, SINK));
    TLOAD(sink, gsink);
    auto src = data<float>(args, PARTS);
    load_rows<80, 8, PART_STRIDE>(maxima, src + 4096, parts);
    load_rows<80, 8, PART_STRIDE>(sums, src + 4160, parts);
    load_rows<80, 64, PART_STRIDE>(numerators, src + w * 64, parts);
    if constexpr (Rope) {
        load_rows<16, 32, 32>(cosine, data<float>(args, COSINE), rows);
        load_rows<16, 32, 32>(sine, data<float>(args, SINE), rows);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    mergeStripVF<Rope, Stats, Sink, Values, Trig, Strip>(
        maxima.data(), sums.data(), sink.data(), numerators.data(), cosine.data(), sine.data(), merged.data(),
        w / 8, rows);
}

template <int Pitch, int LiveRows = 16, class Input>
__aicore__ inline void quantize(Input& input, __gm__ int8_t* payload, __gm__ uint8_t* scales, int strip) {
    Input scratch;
    Vec<float, 1, 64> maximum, inverse;
    Vec<int8_t, LiveRows, 64> packed;
    Tile<TileType::Vec, uint8_t, 1, 64, BLayout::RowMajor, 1, 32, SLayout::NoneBox, 32> exponents;
    TASSIGN(scratch, ROUND_BASE);
    TASSIGN(maximum, ABS_BASE);
    TASSIGN(inverse, INV_BASE);
    TASSIGN(packed, PACK_BASE);
    TASSIGN(exponents, EXP_BASE);
    if constexpr (LiveRows < 16)
        TEXPANDS(exponents, uint8_t{0});
    quantizeStrip(input, scratch, maximum, inverse, packed, exponents);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    ND<int8_t, LiveRows, 64, Pitch> out(payload + strip * 64);
    ND<uint8_t, 1, 32> scale(scales + strip * 32);
    TSTORE(out, packed);
    TSTORE(scale, exponents);
}

struct NoIdleGather {
    __aicore__ static inline void run(Args, int, int) {}
};

struct NoIdleOA {
    __aicore__ static inline void run(Args, int, int) {}
};

template <class OnIdleGather = NoIdleGather, bool KvReady = false, int LiveRows = 16, class OnIdleOA = NoIdleOA>
__aicore__ inline void vector_project(Args args, int worker, int workers) {
    int lane = get_sub_block_id(args);
    int rows = args[TOKENS];
    const bool paired = dspark::WIDTH == 7 && LiveRows == 8 && KvReady && pair_windows(rows, workers);
    if (worker < rows * PART_COUNT) {
        if constexpr (dspark::WIDTH == 7 && LiveRows == 8 && KvReady)
            gather::attend_vector<KvReady>(args, first_partition(worker, paired), lane, has_window(worker, paired));
        else
            gather::attend_vector<KvReady>(args, worker, lane);
    } else
        OnIdleGather::run(args, worker, lane);
    if constexpr (dspark::WIDTH == 7) {
        if (!paired && worker + workers < rows * PART_COUNT)
            gather::attend_vector<false>(args, worker + workers, lane);
    }
    if (paired)
        wait_intra_block(PIPE_MTE3, ATTN_LOCAL_PARTS_C2V);
    mega_sync::aiv_signal<ATTN_AIV_PARTS_DONE>();
    mega_sync::aiv_wait<ATTN_AIV_PARTS_DONE, PIPE_MTE2>();
    if constexpr (!KvReady && dspark::WIDTH == 7) {
        // Release Cube Phase 1 WOB preload right as merge starts (after Wave 1 gather finishes).
        if (lane == 0)
            set_intra_block(PIPE_MTE2, ATTN_LOCAL_PARTS_C2V);
    }

    // Phase 1. Merge five partitions, inverse-rotate the final strip and quantize.
    set_ctrl(sbitset1(get_ctrl(), 60));
    for (int w = worker * 2 + lane; w < 64; w += workers * 2) {
        if (w >= workers * 2)
            pipe_barrier(PIPE_ALL);
        Strip merged;
        TASSIGN(merged, MERGED_BASE);
        if (w % 8 == 7)
            merge<true>(args, merged, w, rows);
        else
            merge<false>(args, merged, w, rows);
        Vec<float, LiveRows, 64> live;
        TASSIGN(live, MERGED_BASE);
        quantize<4096, LiveRows>(live, data<int8_t>(args, PAYLOAD), data<uint8_t>(args, SCALES), w);
    }
    mega_sync::aiv_signal<ATTN_AIV_MERGE_DONE>();
    if (lane == 1) {
        // Retire this AIV's own merge TSTORE from UB before OnIdleOA::run loads into UB.
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
    }
    mega_sync::aiv_forward_to_aic<ATTN_AIV_MERGE_DONE, ATTN_LOCAL_MERGE_READY>(lane == 0);

    // Phase 2. Lane 0 consumes the unsplit O-A accumulator while lane 1 runs idle work (e.g. Sinkhorn).
    ProjectionPipe<LiveRows> pipe(nullptr, 0, 0);
    wait_intra_block(PIPE_MTE3, 14);
    if (lane == 0) {
        for (int tile = worker; tile < 16; tile += workers) {
            if (tile >= workers)
                pipe_barrier(PIPE_ALL);
            Vec<float, LiveRows, 64> acc;
            TPOP<ProjectionPipe<LiveRows>, decltype(acc), ONE>(pipe, acc);
            quantize<1024, LiveRows>(acc, data<int8_t>(args, QUANT), data<uint8_t>(args, SCALES_B), tile);
            TFREE<ProjectionPipe<LiveRows>, ONE>(pipe);
        }
        mega_sync::aiv_signal<ATTN_AIV_OA_DONE>();
        mega_sync::aiv_forward_to_aic<ATTN_AIV_OA_DONE, ATTN_LOCAL_OA_READY>(true);
    } else {
        // Lane 1 writes no O-A quantized inputs; pre-arrive ATTN_AIV_OA_DONE ahead of Sinkhorn.
        mega_sync::aiv_signal<ATTN_AIV_OA_DONE>();
        OnIdleOA::run(args, worker, lane);
        mega_sync::aiv_wait<ATTN_AIV_OA_DONE, PIPE_MTE3>();
    }
}
#endif
} // namespace
