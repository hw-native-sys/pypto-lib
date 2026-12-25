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
#include "mega_o_proj_vf.hpp"

using namespace pto;
namespace {
using BF = bfloat16_t;
using F8 = float8_e4m3_t;
using E8 = float8_e8m0_t;
#ifdef GROUP_DRAFT_ATTN
using Args = draft_group::Layer<false>;
#elif defined(PAIRED_REUSE)
using Args = reuse_pair::LayerArgs;
#else
using Args = __gm__ int64_t*;
#endif
template <class T> __aicore__ inline __gm__ T* data(Args args, Arg arg) {
#ifdef PAIRED_REUSE
    if (arg == HC_MIX)
        return reinterpret_cast<__gm__ T*>(reuse_pair::workspace(args, WORKSPACE) + reuse_pair::MixOffset);
    // Slot 17 carries both 16-row tables, leaving slot 18 for the source prolog.
    static_assert(SINE == reuse_pair::SourceMix);
    if (arg == SINE) {
        auto cs = reinterpret_cast<__gm__ Tensor*>(args[COSINE]);
        return reinterpret_cast<__gm__ T*>(cs->buffer.addr) + cs->start_offset + 16 * 32;
    }
#endif
    auto tensor = reinterpret_cast<__gm__ Tensor*>(args[arg]);
    auto ptr = reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
#ifdef PAIRED_REUSE
    if (arg <= SWB && args.bank)
        ptr += static_cast<uint64_t>(tensor->shapes[0] / 40) * tensor->strides[0] * args.bank;
    if (arg == WINDOW)
        ptr += static_cast<uint64_t>(tensor->shapes[0] / args.count) * tensor->strides[0] * args.iteration;
#elif defined(GROUP_DRAFT_ATTN)
    if (arg >= NORM_WEIGHT && arg <= SWB)
        ptr += static_cast<uint64_t>(tensor->strides[0]) * args.bank;
    if (arg == WINDOW || arg == WINDOW_SLOTS || arg == WINDOW_INDICES)
        ptr += static_cast<uint64_t>(tensor->strides[0]) * args.layer;
#endif
    return ptr;
}

template <class T, int R, int C, int Pitch = C>
using ND = GlobalTensor<T, Shape<1, 1, 1, R, C>, pto::Stride<R * Pitch, R * Pitch, R * Pitch, Pitch, 1>>;
template <int R>
using ProjectionPipe = TPipe<0, Direction::DIR_C2V, R * 64 * sizeof(float), 2, 2, true>;
using OAPipe = ProjectionPipe<16>;
constexpr auto ONE = TileSplitAxis::TILE_NO_SPLIT;

// Shared AIV/AIC FFTS and intra-cluster IDs referenced by SWA/DSpark/Prolog kernels.
constexpr uint16_t ATTN_AIV_QBNORM_DONE = 5;
constexpr uint16_t ATTN_AIV_WINDOW_DONE = 6;
constexpr uint16_t ATTN_AIC_HC_DONE = 0;
constexpr uint16_t ATTN_AIC_QB_DONE = 3;
constexpr int ATTN_LOCAL_RESIDUAL_READY = 8;
constexpr int ATTN_LOCAL_NORM_READY = 9;
constexpr int ATTN_LOCAL_QKV_L1_FREE = 10;
constexpr int ATTN_LOCAL_QBNORM_READY = 11;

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
namespace gather {
constexpr int LOCAL_H = 8;
constexpr int CUBE_HEADS = 32;
constexpr int VEC_HEADS = CUBE_HEADS / 2;
constexpr int DIM = 512;
constexpr int TILE_KEYS = 128;
constexpr int KEY_HALF = 64;
constexpr int VEC_KEYS = 32;
constexpr int SCORE_UB = 131072;

__aicore__ inline int64_t row_stride(Args args, Arg arg) {
    return reinterpret_cast<__gm__ Tensor*>(args[arg])->strides[0];
}

template <int R, int C>
using Mat = Tile<TileType::Mat, bfloat16_t, R, C, BLayout::ColMajor, R, C, SLayout::RowMajor>;

#if defined(__DAV_CUBE__)
constexpr int AIV_BANK = 16;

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
using KVTile = Mat<KEY_HALF, DIM>;
using KVTranspose = TransposedMat<DIM, KEY_HALF>;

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
#elif defined(__DAV_VEC__)
template <typename T, int R, int C>
using GM = GlobalTensor<T, TileShape2D<T, R, C>, BaseShape2D<T, R, C>>;

// Shared high-UB scratch layout for KV gather, dequant, and softmax staging.
constexpr int RAW_SLOTS = 3;
constexpr int NZ_SLOTS = 2;
constexpr int SCORE_BYTES = VEC_HEADS * TILE_KEYS * sizeof(float);
constexpr int P_STAGING_UB = 147456;
constexpr int P_STAGING_BYTES = (VEC_HEADS + 1) * TILE_KEYS * sizeof(bfloat16_t);
constexpr int MAX_STATE_UB = 155904;
constexpr int RAW_UB = 157696;
constexpr int RAW_STRIDE = 17408;
constexpr int NZ_UB = 209920;
constexpr int NZ_STRIDE = 17408;
constexpr int GATHER_ID_UB = 244736;
constexpr int GATHER_ID_STRIDE = VEC_KEYS * sizeof(int32_t);
constexpr int SOFTMAX_ID_UB = 245120;
constexpr int UB_USED = 240 * 1024;
static_assert(SCORE_UB + SCORE_BYTES <= P_STAGING_UB && P_STAGING_UB + P_STAGING_BYTES <= MAX_STATE_UB);
static_assert(MAX_STATE_UB + 64 <= RAW_UB && RAW_UB + RAW_SLOTS * RAW_STRIDE == NZ_UB);
static_assert(NZ_UB + NZ_SLOTS * NZ_STRIDE == GATHER_ID_UB);
static_assert(GATHER_ID_UB + RAW_SLOTS * GATHER_ID_STRIDE == SOFTMAX_ID_UB);
static_assert(SOFTMAX_ID_UB + TILE_KEYS * sizeof(int32_t) <= UB_USED && UB_USED == 245760);

constexpr int EV_RAW0 = 2;
constexpr int EV_RAW1 = 3;
constexpr int EV_RAW2 = 4;
constexpr int EV_NZ0 = 5;
constexpr int EV_NZ1 = 6;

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

template <int FullK, int K, int Offset = 0, class ScaleSrc>
__tf__ PTO_INTERNAL void stage_left_scales(ScaleSrc& src) {
    static_assert(FullK <= 4096 && FullK % K == 0 && K % 64 == 0);
    auto* base = (__cbuf__ void*)__cce_get_tile_ptr(src.data());
    load_cbuf_to_ca_mx(Offset, base, 0, 0, FullK / K, K / 64, K / 64, K / 32);
}

template <int Bytes>
__aicore__ inline void raw_panel(__gm__ F8* src, int base) {
    Tile<TileType::Mat, uint8_t, 1, Bytes, BLayout::RowMajor, 1, Bytes, SLayout::NoneBox> tile;
    TASSIGN(tile, base);
    ND<uint8_t, 1, Bytes> input(reinterpret_cast<__gm__ uint8_t*>(src));
    TLOAD<pto::TLoadL2Hint::NotAllocKeep>(tile, input);
}

template <int K, int N, int Width, int WeightBase = 0>
__aicore__ inline void preload(Args args, Arg weight, Arg scale, int panel) {
    Mat<K, N> w;
    ScaleB<K, N> sw;
    TASSIGN(w, WeightBase);
    TASSIGN(sw, WeightBase + K * N);
    load_panel<K, N, Width>(w, sw, data<F8>(args, weight), data<E8>(args, scale), panel);
}

template <int FullK, int K, int N, int WeightBase, int ScaleBase>
__aicore__ inline void stage_rhs_nz() {
    static_assert(2 * K * N <= 65536 && 2 * (K * N / 16) <= 4096);
    Mat<FullK, N> w;
    ScaleB<FullK, N> sw;
    TASSIGN(w, WeightBase);
    TASSIGN(sw, ScaleBase);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        Tile<TileType::Right, F8, K, N, BLayout::RowMajor, K, N, SLayout::ColMajor, 512> b;
        Tile<TileType::ScaleRight, E8, K / 32, N, BLayout::ColMajor, K / 32, N, SLayout::ColMajor, 32> sb;
        TASSIGN(b, i * K * N);
        TASSIGN(sb, i * (K * N / 16));
        TExtractToB<decltype(b), Mat<FullK, N>, true, false>(b.data(), w.data(), i * K, 0);
        TEXTRACT(sb, sw, i * (K / 32), 0);
    }
}

// 3-batch L0A extraction for K=5120 WQA/WKV with pre-staged L0B banks 0 & 1.
template <int Start, int Width, int Base, int ScaleBase>
__aicore__ inline void qa_left(Mat<16, 5120>& x) {
    static_assert(16 * Width + Base <= 65536 && Start + Width <= 5120);
    Tile<TileType::Left, F8, 16, Width, BLayout::ColMajor, 16, Width, SLayout::RowMajor, 512> a;
    ScaleA<Width> scales;
    TASSIGN(a, Base);
    TASSIGN(scales, ScaleBase + Start / 2);
    TEXTRACT(a, x, 0, Start);
    stage_left_scales<Width, 512, Base / 16>(scales);
}

template <int XBase, int SxBase, bool SupportRowScales = false>
__aicore__ inline void load_activation_split_5120(Mat<16, 5120>& a, ScaleA<5120>& sa, __gm__ F8* x,
                                                  __gm__ E8* scales, bool scales_first, bool row_scales = false) {
    TASSIGN(a, XBase);
    TASSIGN(sa, SxBase);
    Tile<TileType::Mat, F8, 16, 1024, BLayout::ColMajor, 8, 1024, SLayout::RowMajor, 512> lead;
    Tile<TileType::Mat, F8, 16, 4096, BLayout::ColMajor, 8, 4096, SLayout::RowMajor, 512> rest;
    TASSIGN(lead, XBase);
    TASSIGN(rest, XBase + 16 * 1024);
    ND<F8, 8, 1024, 5120> x0(x);
    ND<F8, 8, 4096, 5120> x1(x + 1024);
    Scale<16, 160, Layout::MX_A_ZZ> gs(scales);
    if (!scales_first)
        TLOAD(lead, x0);
    if constexpr (SupportRowScales) {
        if (row_scales)
            mega_sync::load_hc_row_scales<SxBase>(scales);
        else
            TLOAD(sa, gs);
    } else {
        (void)row_scales;
        TLOAD(sa, gs);
    }
    if (scales_first)
        TLOAD(lead, x0);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    TLOAD(rest, x1);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
}

template <int SxBase>
__aicore__ inline void project_wqa_split(Mat<16, 5120>& x, Mat<5120, 64>& w, ScaleB<5120, 64>& sw, Acc<64>& acc) {
    constexpr int K = 512;
    constexpr int N = 64;
    constexpr int A_BYTES = 16 * K;
    constexpr int B_BYTES = K * N;
    TASSIGN(acc, 0);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    for (int step = 0; step < 10; ++step) {
        const int bank = step & 1;
        const auto flag = static_cast<event_t>(bank);
        const int left_slot = (step < 2 ? step : step < 6 ? step + 2 : step - 6) * A_BYTES;
        Tile<TileType::Left, F8, 16, K, BLayout::ColMajor, 16, K, SLayout::RowMajor, 512> a;
        Tile<TileType::Right, F8, K, N, BLayout::RowMajor, K, N, SLayout::ColMajor, 512> b;
        Tile<TileType::ScaleLeft, E8, 16, K / 32, BLayout::RowMajor, 16, K / 32, SLayout::RowMajor, 32> sa;
        Tile<TileType::ScaleRight, E8, K / 32, N, BLayout::ColMajor, K / 32, N, SLayout::ColMajor, 32> sb;
        TASSIGN(a, left_slot);
        TASSIGN(b, bank * B_BYTES);
        TASSIGN(sa, left_slot / 16);
        TASSIGN(sb, bank * (B_BYTES / 16));
        if (step >= 2)
            wait_flag(PIPE_M, PIPE_MTE1, flag);
        if (step == 0) {
            qa_left<0, 1024, 0, SxBase>(x);
        } else if (step == 2) {
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
            qa_left<1024, 2048, 32768, SxBase>(x);
        } else if (step == 6) {
            qa_left<3072, 2048, 0, SxBase>(x);
        }
        if (step >= 2) {
            TExtractToB<decltype(b), Mat<5120, N>, true, false>(b.data(), w.data(), step * K, 0);
            TEXTRACT(sb, sw, step * (K / 32), 0);
        }
        if (step == 4)
            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
        if (step == 9)
            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
        set_flag(PIPE_MTE1, PIPE_M, flag);
        wait_flag(PIPE_MTE1, PIPE_M, flag);
        if (step == 0)
            TMATMUL_MX(acc, a, sa, b, sb);
        else
            TMATMUL_MX(acc, acc, a, sa, b, sb);
        if (step + 2 < 10)
            set_flag(PIPE_M, PIPE_MTE1, flag);
    }
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
}

template <int Base, int SxBase = Base + 16 * 1280>
__aicore__ inline void load_qb_activation(__gm__ F8* qb_x, __gm__ E8* qb_sx, int block, Mat<16, 1280>& x,
                                          ScaleA<1280>& sx) {
    TASSIGN(x, Base);
    TASSIGN(sx, SxBase);
    Tile<TileType::Mat, F8, 16, 1280, BLayout::ColMajor, 8, 1280, SLayout::RowMajor, 512> live;
    TASSIGN(live, Base);
    ND<F8, 8, 1280> gx(qb_x);
    const bool scales_first = (block & 1) != 0;
    if (!scales_first)
        TLOAD(live, gx);
    // 8 rows x 64 B GM row stride, 20 uint16_t scale pairs per row -> MX_A_ZZ directly in L1.
    constexpr uint64_t pairs = 1280 / 64;
    set_mte2_nz_para((pairs << 48) | (pairs << 32) | (1ULL << 16) | 1);
    pto::A5LoadOp<>::template TLoadCubeInstr<pto::Layout::DN>(
        reinterpret_cast<__cbuf__ uint16_t*>(SxBase),
        reinterpret_cast<__gm__ uint16_t*>(qb_sx), 64, pairs, 8, 512);
    if (scales_first)
        TLOAD(live, gx);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
}

template <int FullK, int K, int Half>
__aicore__ inline void extract_group() {
    constexpr int Width = FullK / 2;
    constexpr int Base = Half * 16 * Width;
    static_assert(Base + 16 * Width <= 65536);
    Mat<16, Width> source;
    Tile<TileType::Left, F8, 16, Width, BLayout::ColMajor, 16, Width, SLayout::RowMajor, 512> left;
    TASSIGN(source, ACT_BASE + Base);
    TASSIGN(left, Base);
    wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(Half));
    TEXTRACT(left, source, 0, 0);
    ScaleA<Width> codes;
    TASSIGN(codes, SACT_BASE + Half * (FullK == 4096 ? 1024 : 256));
    stage_left_scales<Width, K, Base / 16>(codes);
}

// Resident-L0A MXFP8 projection assuming L0B banks 0 & 1 are already staged via stage_rhs_nz.
template <int FullK, int K, int N, bool Grouped = false>
__aicore__ inline void project_resident(Mat<16, FullK>& x, ScaleA<FullK>& sx, Mat<FullK, N>& w, ScaleB<FullK, N>& sw,
                                        Acc<N>& acc) {
    constexpr int A_BYTES = 16 * K;
    constexpr int B_BYTES = K * N;
    static_assert(FullK <= 4096 && FullK % K == 0 && K % 64 == 0);
    static_assert(2 * B_BYTES <= 65536 && 2 * (B_BYTES / 16) <= 4096);
    TASSIGN(acc, 0);
    if constexpr (Grouped) {
        extract_group<FullK, K, 0>();
    } else {
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        Tile<TileType::Left, F8, 16, FullK, BLayout::ColMajor, 16, FullK, SLayout::RowMajor, 512> all_a;
        TASSIGN(all_a, 0);
        TEXTRACT(all_a, x, 0, 0);
        stage_left_scales<FullK, K, 0>(sx);
    }
    for (int step = 0; step < FullK / K; ++step) {
        if constexpr (Grouped) {
            if (step == FullK / (2 * K))
                extract_group<FullK, K, 1>();
        }
        const int bank = step & 1;
        const auto flag = static_cast<event_t>(bank);
        Tile<TileType::Left, F8, 16, K, BLayout::ColMajor, 16, K, SLayout::RowMajor, 512> a;
        Tile<TileType::Right, F8, K, N, BLayout::RowMajor, K, N, SLayout::ColMajor, 512> b;
        Tile<TileType::ScaleLeft, E8, 16, K / 32, BLayout::RowMajor, 16, K / 32, SLayout::RowMajor, 32> sa;
        Tile<TileType::ScaleRight, E8, K / 32, N, BLayout::ColMajor, K / 32, N, SLayout::ColMajor, 32> sb;
        TASSIGN(a, step * A_BYTES);
        TASSIGN(b, bank * B_BYTES);
        TASSIGN(sa, step * (A_BYTES / 16));
        TASSIGN(sb, bank * (B_BYTES / 16));
        if (step >= 2) {
            wait_flag(PIPE_M, PIPE_MTE1, flag);
            TExtractToB<decltype(b), Mat<FullK, N>, true, false>(b.data(), w.data(), step * K, 0);
            TEXTRACT(sb, sw, step * (K / 32), 0);
        }
        set_flag(PIPE_MTE1, PIPE_M, flag);
        wait_flag(PIPE_MTE1, PIPE_M, flag);
        if (step == 0)
            TMATMUL_MX(acc, a, sa, b, sb);
        else
            TMATMUL_MX(acc, acc, a, sa, b, sb);
        if (step + 2 < FullK / K)
            set_flag(PIPE_M, PIPE_MTE1, flag);
    }
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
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
    constexpr bool ResidentA = FullK <= 4096;
    if constexpr (ResidentA) {
        Tile<TileType::Left, F8, 16, FullK, BLayout::ColMajor, 16, FullK, SLayout::RowMajor, 512> all_a;
        TASSIGN(all_a, 0);
        TEXTRACT(all_a, x, 0, 0);
        stage_left_scales<FullK, K, 0>(sx);
    }
    for (int step = 0; step < FullK / K; ++step) {
        int bank = step % Banks;
        auto flag = static_cast<event_t>(bank);
        const int a_off = (ResidentA ? step : bank) * A_BYTES;
        Tile<TileType::Left, F8, 16, K, BLayout::ColMajor, 16, K, SLayout::RowMajor, 512> a;
        Tile<TileType::Right, F8, K, N, BLayout::RowMajor, K, N, SLayout::ColMajor, 512> b;
        Tile<TileType::ScaleLeft, E8, 16, K / 32, BLayout::RowMajor, 16, K / 32, SLayout::RowMajor, 32> sa;
        Tile<TileType::ScaleRight, E8, K / 32, N, BLayout::ColMajor, K / 32, N, SLayout::ColMajor, 32> sb;
        TASSIGN(a, a_off);
        TASSIGN(b, bank * B_BYTES);
        TASSIGN(sa, a_off / 16);
        TASSIGN(sb, bank * (B_BYTES / 16));
        if (step >= Banks)
            wait_flag(PIPE_M, PIPE_MTE1, flag);
        if constexpr (!ResidentA) {
            TEXTRACT(a, x, 0, step * K);
            TEXTRACT(sa, sx, 0, step * (K / 32));
        }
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
#endif

#ifndef MEGA_PROLOG_ONLY
namespace attn_v2 {
using BF = bfloat16_t;
constexpr int CUBE_HEADS = 16;
constexpr int LOCAL_H = 8;
constexpr int DIM = 512;
constexpr int TILE_KEYS = 128;
constexpr int KEY_HALF = 64;
constexpr int VEC_KEYS = 32;
constexpr int QK_WIDTH = 128;
constexpr int QK_CHUNKS = DIM / QK_WIDTH;
constexpr int PV_CHUNK_N = 128;
constexpr int PV_CHUNKS = DIM / PV_CHUNK_N;
constexpr int AIV_BANK = 16;

// Quadrant-balanced topology shared by standalone _mega_attn_o_ab_tp8 and Reuse 30L.
__aicore__ inline int token_of(int block) { return (block >> 3) * 2 + (block & 1); }
__aicore__ inline int comp_idx_of(int block) { return (block & 7) / 2; }
__aicore__ inline bool oa_owner(int block) { return (block & 4) == 0; }
__aicore__ inline int oa_tile(int block) { return (block >> 3) * 4 + (block & 3); }
__aicore__ inline bool standalone_has_window(int block) { return (block & 7) >= 6; }

// L1 layout for standalone K=7 paired-window path (fits in 512 KiB with zero aliasing).
constexpr int SA_Q_BASE = GATHER_Q_WIDE;               // 270336 (16 KiB: 16x512 BF16)
constexpr int SA_P_L1 = SA_Q_BASE + 16 * DIM * 2;      // 286720 (4 KiB: 16x128 BF16)
constexpr int SA_WIN_P_L1 = SA_P_L1 + 16 * 128 * 2;    // 290816 (4 KiB: 16x128 BF16)
constexpr int SA_KV_LO = GATHER_KV_LO;                 // 294912 (64 KiB)
constexpr int SA_KV_HI = GATHER_KV_HI;                 // 360448 (64 KiB)
constexpr int SA_WIN_KV_LO = 192 * 1024;               // 196608 (64 KiB, > WOB_BASE_HI + 168960)
constexpr int SA_WIN_KV_HI = SA_KV_HI + 65536;         // 425984 (64 KiB)
static_assert(WOB_BASE_HI + 1024 * 160 + 32 * 160 <= SA_WIN_KV_LO);
static_assert(SA_WIN_KV_LO + 65536 <= SA_Q_BASE);
static_assert(SA_WIN_P_L1 + 16 * 128 * 2 <= SA_KV_LO);
static_assert(SA_WIN_KV_HI + 65536 <= 512 * 1024);

// Fine-grained FFTS & local ticket map (strictly disjoint from OAPipe C2V flags 0, 1 on V0).
enum VEvent : uint16_t { V_JOINT_STATS = 8 };
enum CEvent : uint16_t {
    C_ALL_PARTS = 1,
    C_MERGE_LO = 2,
    C_MERGE_HI = 3,
    C_LATENT_LO = 4,
    C_LATENT_HI = 5,
};
enum LFlag : int {
    L_KV_STAGED = 2,
    L_WIN_KV_STAGED = 3,
    L_SCORE_READY = 4,
    L_WIN_SCORE_READY = 5,
    L_P_READY = 6,
    L_WIN_P_READY = 7,
    L_PARTS_READY = 8,
    L_MERGE_READY = 9,
    L_LATENT_READY = 10,
};

#if defined(__DAV_CUBE__)
constexpr int QUERY_L0A = 16 * 1024;
constexpr int RIGHT_BANK_BYTES = 32 * 1024;
constexpr int QK_ACC_BASE = 192 * 1024;
constexpr int WIN_QK_ACC_BASE = QK_ACC_BASE + CUBE_HEADS * TILE_KEYS * sizeof(float);
static_assert(QUERY_L0A + CUBE_HEADS * DIM * sizeof(BF) <= 64 * 1024);
static_assert(WIN_QK_ACC_BASE + CUBE_HEADS * TILE_KEYS * sizeof(float) <= 256 * 1024);

template <int FullK, int Half, uint16_t Ticket, int LiveRows>
__aicore__ inline void load_group(__gm__ F8* x, __gm__ E8* scales) {
    static_assert(FullK == 4096 || FullK == 1024);
    constexpr int Width = FullK / 2;
    constexpr int Col = Half * Width;
    constexpr int ScaleOffset = SACT_BASE + Half * (FullK == 4096 ? 1024 : 256);
    using Live = Tile<TileType::Mat, F8, 16, Width, BLayout::ColMajor, LiveRows, Width, SLayout::RowMajor, 512>;
    Live live;
    TASSIGN(live, ACT_BASE + 16 * Col);
    ND<F8, LiveRows, Width, FullK> source(x + Col);
    wait_flag_dev(PIPE_MTE2, Ticket);
    TLOAD(live, source);
    if constexpr (FullK == 4096) {
        // Four heads x eight live rows x sixteen scale bytes (64 B GM row stride, 512 B per head).
        constexpr uint64_t headStride = (16 * 16) / 32;
        constexpr uint64_t heads = Width / 512;
        constexpr uint64_t nz = (headStride << 48) | (8ULL << 32) | (1ULL << 16) | heads;
        static_assert(heads * headStride * 32 == 1024);
        set_mte2_nz_para(nz);
        copy_gm_to_cbuf_multi_dn2nz(
            reinterpret_cast<__cbuf__ uint16_t*>(ScaleOffset),
            reinterpret_cast<__gm__ uint16_t*>(scales + Half * 2048), 0, 64,
            static_cast<uint8_t>(pto::TLoadL2Hint::NormalFirstVictim), 8, 8, 512, false);
    } else {
        // SCALES_B is already in MX_A_ZZ order (8 tiles x 32 B = 256 B per half).
        Tile<TileType::Mat, uint8_t, 1, 256, BLayout::RowMajor, 1, 256, SLayout::NoneBox> lines;
        TASSIGN(lines, ScaleOffset);
        ND<uint8_t, 1, 256> bytes(reinterpret_cast<__gm__ uint8_t*>(scales) + Half * 256);
        TLOAD(lines, bytes);
    }
    set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(Half));
}

using QKLeft16 = gather::Left<CUBE_HEADS, QK_WIDTH>;
using QKRight128 = gather::Right<QK_WIDTH, TILE_KEYS>;
using QKAcc16 = gather::Acc<CUBE_HEADS, TILE_KEYS>;
using Score16 = Vec<float, CUBE_HEADS, TILE_KEYS>;

template <typename DstTile, typename SrcTile>
__tf__ PTO_INTERNAL void extract_qk128_right_half(DstTile& dst, SrcTile& src, int half, int chunk) {
    auto* out = (__cb__ BF*)__cce_get_tile_ptr(dst.data()) + half * 1024;
    auto* in = (__cbuf__ BF*)__cce_get_tile_ptr(src.data());
    pto_load_cbuf_to_cb<false>(out, in, 0, chunk * 8, 4, 8, 4, 8);
}

template <bool ToVec1>
__tf__ __aicore__ inline void store_qk16(Score16::TileDType __out__ dst, QKAcc16::TileDType __in__ src) {
    SetLoop3Para();
    auto output = (__ubuf__ float*)__cce_get_tile_ptr(dst);
    auto input = (__cc__ float*)__cce_get_tile_ptr(src);
    constexpr auto mode = ToVec1 ? AccToVecMode::SingleModeVec1 : AccToVecMode::SingleModeVec0;
    constexpr uint8_t dual = GetDualDstCtl<Score16, QKAcc16, mode, QuantMode_t::NoQuant>();
    constexpr uint32_t stride = GetTmovAccDstStride<Score16, QKAcc16>();
    pto_copy_matrix_cc_to_ub(
        output, input, 0, TILE_KEYS, CUBE_HEADS, stride, CUBE_HEADS, dual, ToVec1, 0, 3,
        QuantMode_t::NoQuant, 0, false, true, 0, 0, false, false, 0, false, false, false, false, false, false);
}

// Split-admit query helper (pure-asc-k7 c0e62b8): allows Q[0..384) to start QK chunks 0..2
// overlapped with V0's rotary tail Q[384..512) on a separate release.
template <int Offset, int Width, int Event>
__aicore__ inline void admit_query(__gm__ BF* q, int base) {
    static_assert(Offset + Width <= DIM && Offset % QK_WIDTH == 0);
    using Live = Tile<TileType::Mat, BF, CUBE_HEADS, Width, BLayout::ColMajor,
                      LOCAL_H, Width, SLayout::RowMajor, 512, PadValue::Zero>;
    Live part;
    TASSIGN(part, base + Offset * CUBE_HEADS * (int)sizeof(BF));
    ND<BF, LOCAL_H, Width, DIM> src(q + Offset);
    TLOAD(part, src);
    set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(Event));
}

template <int Offset, int Width, int Event>
__aicore__ inline void extract_query(int q_l1_base) {
    constexpr int byte_off = Offset * CUBE_HEADS * (int)sizeof(BF);
    gather::Mat<CUBE_HEADS, Width> q_l1;
    gather::Left<CUBE_HEADS, Width> resident;
    TASSIGN(q_l1, q_l1_base + byte_off);
    TASSIGN(resident, QUERY_L0A + byte_off);
    wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(Event));
    TEXTRACT(resident, q_l1, 0, 0);
}

__aicore__ inline void load_q16(Args args, int token, int base) {
    auto* q = data<BF>(args, QUERY) + token * gather::row_stride(args, QUERY);
    admit_query<0, DIM, 0>(q, base);
}

// Resident-Q 4-chunk QK (CUBE_HEADS=16, QK_WIDTH=128).
// First call (!Resident) extracts Q into L0A QUERY_L0A and pre-extracts K chunks 0 & 1 ahead of Q MTE2.
// SplitQ=true extracts Q[0..384) on EVENT_ID0 at chunk 0 and Q[384..512) on EVENT_ID1 at chunk 3.
template <bool Resident, bool ToVec1, int KvLo, int KvHi, int AccBase, int ScoreUb, int ScoreFlag, bool SplitQ = false>
__aicore__ inline void compute_qk16(int q_l1_base) {
    set_ctrl(sbitset0(get_ctrl(), 51));
    gather::KVTranspose lo, hi;
    TASSIGN(lo, KvLo);
    TASSIGN(hi, KvHi);
    QKAcc16 acc;
    TASSIGN(acc, AccBase);
    if constexpr (!Resident) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            QKRight128 b;
            TASSIGN(b, i * RIGHT_BANK_BYTES);
            extract_qk128_right_half(b, lo, 0, i);
            extract_qk128_right_half(b, hi, 1, i);
        }
    }
#pragma unroll
    for (int chunk = 0; chunk < QK_CHUNKS; ++chunk) {
        const auto slot = static_cast<event_t>(4 + 2 * (chunk & 1));
        QKLeft16 a;
        QKRight128 b;
        TASSIGN(a, QUERY_L0A + chunk * CUBE_HEADS * QK_WIDTH * sizeof(BF));
        TASSIGN(b, (chunk & 1) * RIGHT_BANK_BYTES);
        if (Resident || chunk >= 2) {
            wait_flag(PIPE_M, PIPE_MTE1, slot);
            extract_qk128_right_half(b, lo, 0, chunk);
            extract_qk128_right_half(b, hi, 1, chunk);
        }
        if constexpr (!Resident) {
            if constexpr (SplitQ) {
                if (chunk == 0)
                    extract_query<0, 384, 0>(q_l1_base);
                else if (chunk == 3)
                    extract_query<384, 128, 1>(q_l1_base);
            } else if (chunk == 0) {
                extract_query<0, DIM, 0>(q_l1_base);
            }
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
    Score16 score;
    TASSIGN(score, ScoreUb);
    store_qk16<ToVec1>(score.data(), acc.data());
    set_intra_block(PIPE_FIX, ToVec1 ? (ScoreFlag + AIV_BANK) : ScoreFlag);
}

// 4-MMAD double-buffered PV for CUBE_HEADS=16, TILE_KEYS=128, DIM=512 (direct Fixpipe TSTORE).
template <int PBase, int KvLo, int KvHi, int AccBase, int PFlag, bool FromVec1>
__aicore__ inline void compute_pv16(__gm__ float* target) {
    set_ctrl(sbitset1(get_ctrl(), 51));
    gather::Mat<CUBE_HEADS, TILE_KEYS> p_l1;
    gather::KVTile kv_lo, kv_hi;
    TASSIGN(p_l1, PBase);
    TASSIGN(kv_lo, KvLo);
    TASSIGN(kv_hi, KvHi);
    gather::Left<CUBE_HEADS, TILE_KEYS> p;
    TASSIGN(p, FromVec1 ? 4096 : 0);
    // Pre-extract first 2 N=128 V chunks into L0B banks 0 & 1 while P softmax completes.
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const auto slot = static_cast<event_t>(4 + 2 * i);
        gather::Right<KEY_HALF, PV_CHUNK_N> v_lo, v_hi;
        TASSIGN(v_lo, i * RIGHT_BANK_BYTES);
        TASSIGN(v_hi, i * RIGHT_BANK_BYTES + 16384);
        wait_flag(PIPE_M, PIPE_MTE1, slot);
        TEXTRACT(v_lo, kv_lo, 0, i * PV_CHUNK_N);
        TEXTRACT(v_hi, kv_hi, 0, i * PV_CHUNK_N);
    }
    wait_intra_block(PIPE_MTE1, FromVec1 ? (PFlag + AIV_BANK) : PFlag);
    TEXTRACT(p, p_l1, 0, 0);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
#pragma unroll
    for (int chunk = 0; chunk < PV_CHUNKS; ++chunk) {
        const int bank = chunk & 1;
        const auto slot = static_cast<event_t>(4 + 2 * bank);
        if (chunk >= 2) {
            gather::Right<KEY_HALF, PV_CHUNK_N> v_lo, v_hi;
            TASSIGN(v_lo, bank * RIGHT_BANK_BYTES);
            TASSIGN(v_hi, bank * RIGHT_BANK_BYTES + 16384);
            wait_flag(PIPE_M, PIPE_MTE1, slot);
            TEXTRACT(v_lo, kv_lo, 0, chunk * PV_CHUNK_N);
            TEXTRACT(v_hi, kv_hi, 0, chunk * PV_CHUNK_N);
            set_flag(PIPE_MTE1, PIPE_M, slot);
            wait_flag(PIPE_MTE1, PIPE_M, slot);
        }
        gather::Right<TILE_KEYS, PV_CHUNK_N> v;
        TASSIGN(v, bank * RIGHT_BANK_BYTES);
        gather::Acc<CUBE_HEADS, PV_CHUNK_N> acc;
        TASSIGN(acc, AccBase + chunk * CUBE_HEADS * PV_CHUNK_N * sizeof(float));
        TMATMUL(acc, p, v);
        set_flag(PIPE_M, PIPE_MTE1, slot);
    }
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
    using LiveAcc = Tile<TileType::Acc, float, CUBE_HEADS, DIM, BLayout::ColMajor, LOCAL_H,
                         DIM, SLayout::RowMajor, 1024>;
    LiveAcc live;
    TASSIGN(live, AccBase);
    ND<float, LOCAL_H, DIM> gm(target);
    TSTORE(gm, live);
}

template <uint16_t CAllParts, uint16_t CMergeLo, uint16_t CMergeHi, uint16_t CLatentLo, uint16_t CLatentHi,
          int LPartsReady, int LMergeReady, int LLatentReady, class OaScaleTag>
__attribute__((always_inline)) __aicore__ inline void run_oa_ob_cube(Args args, int block, uint64_t saved_ctrl,
                                                                     OaScaleTag oa_scale_tag, __gm__ BF* output) {
    const bool oa = oa_owner(block);
    Mat<4096, 64> wa;
    ScaleB<4096, 64> sa;
    Mat<1024, 160> wb;
    ScaleB<1024, 160> sb;
    TASSIGN(wa, WOA_BASE);
    TASSIGN(sa, SWA_BASE);
    TASSIGN(wb, oa ? WOB_BASE_LO : WOB_BASE_HI);
    TASSIGN(sb, oa ? SWB_BASE_LO : SWB_BASE_HI);
    // Retire own PV Fixpipe L0C [0..64 KiB) read BEFORE CAllParts, and start OA's cold-HBM WOB_BASE_LO
    // DMA immediately (overlapped with win_owner's 2nd QK/PV, stage_rhs_nz<4096>, Merge, and O-A!).
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
    if (oa) {
        load_panel<1024, 160, 5120>(wb, sb, data<F8>(args, WOB), data<E8>(args, SWB), block);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
    }

    set_ctrl(sbitset0(saved_ctrl, pto::MAD_MODE_BIT));
    mega_sync::aic_signal<CAllParts>();
    mega_sync::aic_forward_to_aiv<CAllParts, LPartsReady, true, true>();

    // Pre-arrive non-owned grouped tickets and stage WOA/WOB into L0B concurrently with WOB_BASE_LO DMA.
    if (oa)
        mega_sync::aic_signal<CMergeHi>();
    else
        mega_sync::aic_signal<CMergeLo>();
    if (!oa || block >= 16)
        mega_sync::aic_signal<CLatentLo>();
    if (!oa || block < 16)
        mega_sync::aic_signal<CLatentHi>();

    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    if (oa)
        stage_rhs_nz<4096, 512, 64, WOA_BASE, SWA_BASE>();
    else
        stage_rhs_nz<1024, 128, 160, WOB_BASE_HI, SWB_BASE_HI>();

    mega_sync::aic_wait_both<LMergeReady, PIPE_FIX>();
    if (oa)
        mega_sync::aic_signal<CMergeLo>();
    else
        mega_sync::aic_signal<CMergeHi>();

    // O-A on 16 quadrant-balanced clusters with grouped early half-K admission.
    auto* oa_scales = reinterpret_cast<__gm__ E8*>(data<BF>(args, oa_scale_tag));
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
    if (oa) {
        Mat<16, 4096> x;
        ScaleA<4096> sx;
        TASSIGN(x, ACT_BASE);
        TASSIGN(sx, SACT_BASE);
        load_group<4096, 0, CMergeLo, 8>(data<F8>(args, PAYLOAD), oa_scales);
        load_group<4096, 1, CMergeHi, 8>(data<F8>(args, PAYLOAD), oa_scales);
        Acc<64> acc;
        project_resident<4096, 512, 64, true>(x, sx, wa, sa, acc);
        using LiveAcc = Tile<TileType::Acc, float, 16, 64, BLayout::ColMajor, 8, 64, SLayout::RowMajor, 1024>;
        LiveAcc live;
        TASSIGN(live, 0);
        {
            ProjectionPipe<8> pipe(nullptr, 0, 0);
            TPUSH<ProjectionPipe<8>, LiveAcc, ONE>(pipe, live);
        }
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        stage_rhs_nz<1024, 128, 160, WOB_BASE_LO, SWB_BASE_LO>();
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        mega_sync::aic_wait_aiv0<LLatentReady, PIPE_FIX>();
        if (block < 16)
            mega_sync::aic_signal<CLatentLo>();
        else
            mega_sync::aic_signal<CLatentHi>();
    } else {
        mega_sync::aic_wait<CMergeLo, PIPE_FIX>();
        mega_sync::aic_wait<CMergeHi, PIPE_FIX>();
    }

    // O-B on all 32 clusters with grouped early half-K admission (writes all 16 rows of PARTIAL).
    Mat<16, 1024> x;
    ScaleA<1024> sx;
    TASSIGN(x, ACT_BASE);
    TASSIGN(sx, SACT_BASE);
    load_group<1024, 0, CLatentLo, 16>(data<F8>(args, QUANT), data<E8>(args, SCALES_B));
    load_group<1024, 1, CLatentHi, 16>(data<F8>(args, QUANT), data<E8>(args, SCALES_B));
    Acc<160> acc;
    project_resident<1024, 128, 160, true>(x, sx, wb, sb, acc);
    ND<BF, 16, 160, 5120> out(output + block * 160);
    TSTORE(out, acc);
}

template <bool FullBatch = true, class PartsTag, class PartialTag>
__aicore__ inline void standalone_cube(Args args, int block, PartsTag parts_tag, PartialTag partial_tag,
                                       __gm__ BF* output, int active = 8) {
    const uint64_t saved_ctrl = get_ctrl();
    const bool oa = oa_owner(block);
    const bool has_win = standalone_has_window(block);
    const int tok = token_of(block);
    const int cidx = comp_idx_of(block);
    const int tile = oa_tile(block);
    const bool live_tok = FullBatch || tok < active;
    Mat<4096, 64> wa;
    ScaleB<4096, 64> sa;
    Mat<1024, 160> wb;
    ScaleB<1024, 160> sb;
    TASSIGN(wa, WOA_BASE);
    TASSIGN(sa, SWA_BASE);
    TASSIGN(wb, oa ? WOB_BASE_LO : WOB_BASE_HI);
    TASSIGN(sb, oa ? SWB_BASE_LO : SWB_BASE_HI);

    // Phase 0. Load Q first, then preload WOA (16 OA clusters) or WOB (16 non-OA clusters).
    if (FullBatch || live_tok)
        load_q16(args, tok, SA_Q_BASE);
    if (oa)
        load_panel<4096, 64, 1024>(wa, sa, data<F8>(args, WOA), data<E8>(args, SWA), tile);
    else
        load_panel<1024, 160, 5120>(wb, sb, data<F8>(args, WOB), data<E8>(args, SWB), block);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);

    // Compact 4096-stride layout for K=7 full batch; 4224-stride layout for partial/K=5 inspection.
    constexpr int split_stride = FullBatch ? 4096 : PART_STRIDE;
    static_assert(8 * 5 * 4096 + 8 * 5 * 16 <= 8 * 5 * PART_STRIDE);
    if (FullBatch || live_tok) {
        mega_sync::aic_wait_both<L_KV_STAGED, PIPE_MTE1>();
        compute_qk16<false, false, SA_KV_LO, SA_KV_HI, QK_ACC_BASE, gather::SCORE_UB, L_SCORE_READY>(SA_Q_BASE);
        if (has_win) {
            mega_sync::aic_wait_both<L_WIN_KV_STAGED, PIPE_MTE1>();
            compute_qk16<true, true, SA_WIN_KV_LO, SA_WIN_KV_HI, WIN_QK_ACC_BASE, gather::SCORE_UB, L_WIN_SCORE_READY>(
                SA_Q_BASE);
        }
        auto* parts = data<float>(args, parts_tag);
        compute_pv16<SA_P_L1, SA_KV_LO, SA_KV_HI, 0, L_P_READY, false>(parts + (tok * 5 + 1 + cidx) * split_stride);
        if (has_win)
            compute_pv16<SA_WIN_P_L1, SA_WIN_KV_LO, SA_WIN_KV_HI, 32768, L_WIN_P_READY, true>(
                parts + (tok * 5) * split_stride);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
    }

    run_oa_ob_cube<C_ALL_PARTS, C_MERGE_LO, C_MERGE_HI, C_LATENT_LO, C_LATENT_HI,
                   L_PARTS_READY, L_MERGE_READY, L_LATENT_READY>(
        args, block, saved_ctrl, partial_tag, output);
}
#endif

#if defined(__DAV_VEC__)
__aicore__ inline void set_ctrl_safe(uint64_t val) {
    set_flag(PIPE_V, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
    set_ctrl(val);
}

// Single-pass 128-key softmax for 8 live heads directly into RowPlusOne NZ PStaging + (max[8], sum[8]) stats.
template <typename Weights, typename Stats, typename Scores, typename Ids>
__tf__ __aicore__ inline void softmax128_vf(
    typename Weights::TileDType __out__ weights, typename Stats::TileDType __out__ stats,
    typename Scores::TileDType __in__ scores, typename Ids::TileDType __in__ indices) {
    auto p = (__ubuf__ uint16_t*)__cce_get_tile_ptr(weights);
    auto st = (__ubuf__ float*)__cce_get_tile_ptr(stats);
    auto qk = (__ubuf__ float*)__cce_get_tile_ptr(scores);
    auto ids = (__ubuf__ int32_t*)__cce_get_tile_ptr(indices);
    constexpr int aligned_rows = (Weights::Rows + 15) / 16 * 16;
    constexpr int store_rows = aligned_rows + (Weights::Compact == CompactMode::RowPlusOne ? 1 : 0);
    __VEC_SCOPE__ {
        MaskReg all = pset_b32(PAT_ALL);
        MaskReg all16 = pset_b16(PAT_ALL);
        MaskReg one = pset_b32(PAT_VL1);
        RegTensor<int32_t> i0, i1;
        RegTensor<float> zero, invalid;
        vbr(zero, 0.0f);
        vbr(invalid, -1e30f);
        vlds(i0, ids, 0, NORM);
        vlds(i1, ids, 64, NORM);
        MaskReg valid0, valid1;
        vcmps_ge(valid0, i0, 0, all);
        vcmps_ge(valid1, i1, 0, all);
        for (uint16_t h = 0; h < LOCAL_H; ++h) {
            RegTensor<float> x0, x1, mx, s0;
            vlds(x0, qk, h * 128, NORM);
            vlds(x1, qk, h * 128 + 64, NORM);
            vmuls(x0, x0, 0.0441941731f, all, MODE_ZEROING);
            vmuls(x1, x1, 0.0441941731f, all, MODE_ZEROING);
            vsel(x0, x0, invalid, valid0);
            vsel(x1, x1, invalid, valid1);
            vmax(mx, x0, x1, all, MODE_ZEROING);
            vcmax(mx, mx, all, MODE_ZEROING);
            vdup(mx, mx, all, POS_LOWEST, MODE_ZEROING);
            vsub(x0, x0, mx, all, MODE_ZEROING);
            vsub(x1, x1, mx, all, MODE_ZEROING);
            vexp(x0, x0, all, MODE_ZEROING);
            vexp(x1, x1, all, MODE_ZEROING);
            vsel(x0, x0, zero, valid0);
            vsel(x1, x1, zero, valid1);
            vadd(s0, x0, x1, all, MODE_ZEROING);
            vcadd(s0, s0, all, MODE_ZEROING);
            vsts(mx, st, h, ONEPT_B32, one);
            vsts(s0, st, h + 8, ONEPT_B32, one);
            RegTensor<BF> b0, b1, packed, unused;
            vcvt(b0, x0, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(b1, x1, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vdintlv(packed, unused, b0, b1);
            auto target = p + h * 16;
            vsstb((RegTensor<uint16_t>&)packed, target, (uint32_t)(store_rows << 16), all16, POST_UPDATE);
        }
        RegTensor<uint16_t> z16;
        vbr(z16, static_cast<uint16_t>(0));
        for (uint16_t h = LOCAL_H; h < CUBE_HEADS; ++h) {
            auto target = p + h * 16;
            vsstb(z16, target, (uint32_t)(store_rows << 16), all16, POST_UPDATE);
        }
    }
}

// Compute joint softmax rescaling factors alpha[0..Splits-1] and reciprocal denominator in UB.
// CompactLayout=true: stats[p] is 16 floats (max[0..7], sum[0..7]).
// CompactLayout=false: stats_m[p] is 8 floats (max[0..7]), stats_l[p] is 8 floats (sum[0..7]).
template <int Splits, bool CompactLayout, class StatsM, class StatsL, class Sink, class Factors>
__tf__ __aicore__ inline void jointFactors_vf(
    typename StatsM::TileDType __in__ stats_m, typename StatsL::TileDType __in__ stats_l,
    typename Sink::TileDType __in__ sinks, typename Factors::TileDType __out__ factors, uint16_t head) {
    auto m = (__ubuf__ float*)__cce_get_tile_ptr(stats_m) + head;
    auto l = CompactLayout ? (m + 8) : ((__ubuf__ float*)__cce_get_tile_ptr(stats_l) + head);
    auto sk = (__ubuf__ float*)__cce_get_tile_ptr(sinks);
    auto f = (__ubuf__ float*)__cce_get_tile_ptr(factors);
    __VEC_SCOPE__ {
        uint32_t parts = Splits;
        MaskReg all = pset_b32(PAT_ALL), active = CreatePredicate<float>(parts), nonempty;
        vector_u32 lane, offsets, first;
        vector_f32 zero, sink, maximum, sum, peak, alpha, total;
        vci((vector_s32&)lane, 0, INC_ORDER);
        vshls(offsets, lane, CompactLayout ? 4u : 3u, all, MODE_ZEROING);
        vbr(first, 0u);
        vbr(zero, 0.0f);
        vlds(sink, sk, head, BRC_B32);
        vgather2(maximum, m, offsets, active);
        vgather2(sum, l, offsets, active);
        vcmps_gt(nonempty, sum, 0.0f, active);
        vsel(maximum, maximum, sink, nonempty);
        vcmax(peak, maximum, active, MODE_ZEROING);
        vselr((vector_u32&)peak, (vector_u32&)peak, first);
        vmax(peak, peak, sink, all, MODE_ZEROING);
        vsub(alpha, maximum, peak, active, MODE_ZEROING);
        vexp(alpha, alpha, active, MODE_ZEROING);
        vsel(alpha, alpha, zero, nonempty);
        vmul(sum, sum, alpha, active, MODE_ZEROING);
        vcadd(total, sum, active, MODE_ZEROING);
        vselr((vector_u32&)total, (vector_u32&)total, first);
        vsts(alpha, f, 0, NORM_B32, all);
        vector_f32 mass, weight;
        vsub(mass, sink, peak, all, MODE_ZEROING);
        vexp(mass, mass, all, MODE_ZEROING);
        vadd(total, total, mass, all, MODE_ZEROING);
        vbr(weight, 1.0f);
        vdiv(weight, weight, total, all, MODE_ZEROING);
        vsts(weight, f, 64, NORM_B32, all);
    }
}

// Merge Splits x 512 contiguous numerators, apply inverse RoPE on [448..512), and encode OCP MXFP8 in registers.
template <int Splits, class Factors, class Values, class Trig, class OutPayload, class OutScales>
__tf__ __aicore__ inline void mergeRopeQuant512_vf(
    typename Factors::TileDType __in__ factors, typename Values::TileDType __in__ numerators,
    typename Trig::TileDType __in__ cosine, typename Trig::TileDType __in__ sine,
    typename OutPayload::TileDType __out__ payload, typename OutScales::TileDType __out__ scales) {
    auto f = (__ubuf__ float*)__cce_get_tile_ptr(factors);
    auto x = (__ubuf__ float*)__cce_get_tile_ptr(numerators);
    auto c = (__ubuf__ float*)__cce_get_tile_ptr(cosine);
    auto s = (__ubuf__ float*)__cce_get_tile_ptr(sine);
    auto dst = (__ubuf__ uint8_t*)__cce_get_tile_ptr(payload);
    auto sc = (__ubuf__ uint16_t*)__cce_get_tile_ptr(scales);
    __VEC_SCOPE__ {
        MaskReg all = pset_b32(PAT_ALL), low = pset_b32(PAT_VL32), high;
        pnot(high, low, all);
        const MaskReg one16 = pset_b16(PAT_VL1);
        vector_f32 acc[8], reciprocal;
        mem_bar(VST_VLD);
        vlds(reciprocal, f, 64, NORM);
#pragma unroll
        for (uint16_t t = 0; t < 8; ++t) vbr(acc[t], 0.0f);
        for (uint16_t p = 0; p < Splits; ++p) {
            vector_f32 factor;
            vlds(factor, f, p, BRC_B32);
#pragma unroll
            for (uint16_t t = 0; t < 8; ++t) {
                vector_f32 value;
                vlds(value, x, p * 512 + t * 64, NORM);
                vmul(value, value, factor, all, MODE_ZEROING);
                vadd(acc[t], acc[t], value, all, MODE_ZEROING);
            }
        }
#pragma unroll
        for (uint16_t t = 0; t < 8; ++t)
            vmul(acc[t], acc[t], reciprocal, all, MODE_ZEROING);

        // Inverse RoPE on trailing 64 columns (acc[7]), rounding to BF16 before rotation.
        {
            vector_u32 lane, partner, pair, one;
            MaskReg even;
            vci((vector_s32&)lane, 0, INC_ORDER);
            vbr(one, 1u);
            vxor(partner, lane, one, all);
            vshrs(pair, lane, 1, all, MODE_ZEROING);
            vcmp_gt(even, partner, lane, all);
            vector_bf16 rounded;
            vector_f32 cosv, sinv, swapped, real, imag;
            vcvt(rounded, acc[7], all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(acc[7], rounded, all, PART_EVEN);
            vgather2(cosv, c, pair, all);
            vgather2(sinv, s, pair, all);
            vmuls(sinv, sinv, -1.0f, all, MODE_ZEROING);
            vselr((vector_u32&)swapped, (vector_u32&)acc[7], partner);
            vmul(acc[7], acc[7], cosv, all, MODE_ZEROING);
            vmul(swapped, swapped, sinv, all, MODE_ZEROING);
            vsub(real, acc[7], swapped, all, MODE_ZEROING);
            vadd(imag, swapped, acc[7], all, MODE_ZEROING);
            vsel(acc[7], real, imag, even);
        }

        // In-register OCP MXFP8 quantization (f32Emax=8, sign-only zero for shared_exp==0).
        vector_s32 exp_mask, emax8, exp_max254, zero_i32;
        vbr(exp_mask, 0x7F800000);
        vbr(emax8, 8);
        vbr(exp_max254, 254);
        vbr(zero_i32, 0);
#pragma unroll
        for (uint16_t t = 0; t < 8; ++t) {
            vector_bf16 rounded;
            vcvt(rounded, acc[t], all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(acc[t], rounded, all, PART_EVEN);
            vector_f32 mag, lo, hi, mx, scaled;
            vabs(mag, acc[t], all);
            vcmax(lo, mag, low);
            vcmax(hi, mag, high);
            vdup(lo, lo, all, POS_LOWEST, MODE_ZEROING);
            vdup(hi, hi, all, POS_LOWEST, MODE_ZEROING);
            vsel(mx, lo, hi, low);
            vector_s32 exp_raw, sh_exp, recip;
            MaskReg is_zero;
            vand(exp_raw, (vector_s32&)mx, exp_mask, all, MODE_ZEROING);
            vshrs(exp_raw, exp_raw, 23, all, MODE_ZEROING);
            vsub(sh_exp, exp_raw, emax8, all);
            vsub(recip, exp_max254, sh_exp, all);
            vshls(recip, recip, 23, all);
            vcmps_le(is_zero, exp_raw, 8, all);
            vsel(sh_exp, zero_i32, sh_exp, is_zero);
            vsel(recip, zero_i32, recip, is_zero);
            vmul(scaled, acc[t], (vector_f32&)recip, all, MODE_ZEROING);
            vector_f8e4m3 fp8;
            vcvt(fp8, scaled, all, ROUND_R, RS_ENABLE, PART_P0);
            vsts((vector_u8&)fp8, dst, t * 64, PK4_B32, all);
            vector_u32 e0, e1;
            vdup(e0, (vector_u32&)sh_exp, all, POS_LOWEST, MODE_ZEROING);
            vdup(e1, (vector_u32&)sh_exp, all, POS_HIGHEST, MODE_ZEROING);
            vshls(e1, e1, 8u, all, MODE_ZEROING);
            vor(e0, e0, e1, all);
            vsts((RegTensor<uint16_t>&)e0, sc, t, ONEPT_B16, one16);
        }
    }
}

// In-register OCP MXFP8 quantization for 8x64 O-A output -> 16x64 FP8 (zero-padded rows 8..15) + 32B MX_A_ZZ scales.
template <class Input, class OutPayload, class OutScales>
__tf__ __aicore__ inline void encodeOcp8x64_vf(
    typename Input::TileDType __in__ input, typename OutPayload::TileDType __out__ payload,
    typename OutScales::TileDType __out__ scales) {
    auto src = (__ubuf__ float*)__cce_get_tile_ptr(input);
    auto dst = (__ubuf__ uint8_t*)__cce_get_tile_ptr(payload);
    auto sc = (__ubuf__ uint16_t*)__cce_get_tile_ptr(scales);
    __VEC_SCOPE__ {
        MaskReg all = pset_b32(PAT_ALL), low = pset_b32(PAT_VL32), high;
        pnot(high, low, all);
        const MaskReg one16 = pset_b16(PAT_VL1);
        vector_s32 exp_mask, emax8, exp_max254, zero_i32;
        vbr(exp_mask, 0x7F800000);
        vbr(emax8, 8);
        vbr(exp_max254, 254);
        vbr(zero_i32, 0);
        for (uint16_t r = 0; r < 8; ++r) {
            vector_f32 value, mag, lo, hi, mx, scaled;
            vector_bf16 rounded;
            vlds(value, src, r * 64, NORM);
            vcvt(rounded, value, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(value, rounded, all, PART_EVEN);
            vabs(mag, value, all);
            vcmax(lo, mag, low);
            vcmax(hi, mag, high);
            vdup(lo, lo, all, POS_LOWEST, MODE_ZEROING);
            vdup(hi, hi, all, POS_LOWEST, MODE_ZEROING);
            vsel(mx, lo, hi, low);
            vector_s32 exp_raw, sh_exp, recip;
            MaskReg is_zero;
            vand(exp_raw, (vector_s32&)mx, exp_mask, all, MODE_ZEROING);
            vshrs(exp_raw, exp_raw, 23, all, MODE_ZEROING);
            vsub(sh_exp, exp_raw, emax8, all);
            vsub(recip, exp_max254, sh_exp, all);
            vshls(recip, recip, 23, all);
            vcmps_le(is_zero, exp_raw, 8, all);
            vsel(sh_exp, zero_i32, sh_exp, is_zero);
            vsel(recip, zero_i32, recip, is_zero);
            vmul(scaled, value, (vector_f32&)recip, all, MODE_ZEROING);
            vector_f8e4m3 fp8;
            vcvt(fp8, scaled, all, ROUND_R, RS_ENABLE, PART_P0);
            vsts((vector_u8&)fp8, dst, r * 64, PK4_B32, all);
            vector_u32 e0, e1;
            vdup(e0, (vector_u32&)sh_exp, all, POS_LOWEST, MODE_ZEROING);
            vdup(e1, (vector_u32&)sh_exp, all, POS_HIGHEST, MODE_ZEROING);
            vshls(e1, e1, 8u, all, MODE_ZEROING);
            vor(e0, e0, e1, all);
            vsts((RegTensor<uint16_t>&)e0, sc, r, ONEPT_B16, one16);
        }
        // Zero-pad rows 8..15 for payload and scales (so 16-row O-B never sees uninitialized padding).
        vector_u32 z32;
        vbr(z32, 0u);
        for (uint16_t r = 8; r < 16; ++r) {
            vsts(z32, (__ubuf__ uint32_t*)(dst + r * 64), 0, NORM_B32, pset_b32(PAT_VL16));
            vsts((RegTensor<uint16_t>&)z32, sc, r, ONEPT_B16, one16);
        }
    }
}

template <int KvLo, int KvHi, int L1FreeFlag = -1, bool PreSignaledRaw = false, int Slot0 = 0, int Slot1 = 1>
__aicore__ inline void decode_pair_to_l1(bool compressed, int lane) {
    static_assert(Slot0 >= 0 && Slot0 < gather::RAW_SLOTS && Slot1 >= 0 && Slot1 < gather::RAW_SLOTS && Slot0 != Slot1);
    set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(gather::EV_NZ0));
    set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(gather::EV_NZ1));
    if constexpr (!PreSignaledRaw) {
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(gather::EV_RAW0 + Slot0));
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(gather::EV_RAW0 + Slot1));
    }
    for (int half = 0; half < 2; ++half) {
        const int slot = (half == 0) ? Slot0 : Slot1;
        const int raw_base = gather::RAW_UB + slot * gather::RAW_STRIDE;
        const int id_base = gather::GATHER_ID_UB + slot * gather::GATHER_ID_STRIDE;
        const auto raw_ev = static_cast<event_t>(gather::EV_RAW0 + slot);
        const int kv_base = half == 0 ? KvLo : KvHi;
        gather::NzChunk nz[2];
        TASSIGN(nz[0], gather::NZ_UB);
        TASSIGN(nz[1], gather::NZ_UB + gather::NZ_STRIDE);
        wait_flag(PIPE_MTE2, PIPE_V, raw_ev);
        for (int chunk = 0; chunk < 2; ++chunk) {
            gather::ChunkIds ids;
            Vec<uint8_t, 16, 544> packed_rows;
            TASSIGN(ids, id_base + chunk * 16 * (int)sizeof(int32_t));
            TASSIGN(packed_rows, raw_base + chunk * 16 * 544);
            wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(gather::EV_NZ0 + chunk));
            if (compressed) {
                sparse_dequant::decode_nz<true, gather::NzChunk, decltype(packed_rows), gather::ChunkIds>(
                    nz[chunk].data(), packed_rows.data(), ids.data());
            } else {
                sparse_dequant::decode_nz<false, gather::NzChunk, decltype(packed_rows), gather::ChunkIds>(
                    nz[chunk].data(), packed_rows.data(), ids.data());
            }
            set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(gather::EV_NZ0 + chunk));
        }
        set_flag(PIPE_V, PIPE_MTE2, raw_ev);
        // Decode only touches UB; wait for Cube L1 release right before the first L1 TINSERT!
        if constexpr (L1FreeFlag >= 0) {
            if (half == 0)
                wait_intra_block(PIPE_MTE3, L1FreeFlag);
        }
        gather::Mat<KEY_HALF, DIM> kv;
        TASSIGN(kv, kv_base);
        for (int chunk = 0; chunk < 2; ++chunk) {
            wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(gather::EV_NZ0 + chunk));
            TINSERT(kv, nz[chunk], lane * VEC_KEYS + chunk * 16, 0);
            set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(gather::EV_NZ0 + chunk));
        }
    }
    wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(gather::EV_NZ0));
    wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(gather::EV_NZ1));
    wait_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(gather::EV_RAW0 + Slot0));
    wait_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(gather::EV_RAW0 + Slot1));
}

template <int PBase, int ScoreFlag, int PFlag, bool CompactStats = true>
__aicore__ inline void publish_softmax128_compact(__gm__ int32_t* indices, __gm__ float* stat_dst) {
    using PStaging16 = Tile<TileType::Vec, BF, CUBE_HEADS, TILE_KEYS, BLayout::ColMajor, CUBE_HEADS, TILE_KEYS,
                            SLayout::RowMajor, 512, PadValue::Null, CompactMode::RowPlusOne>;
    gather::SoftmaxIds ids;
    TASSIGN(ids, gather::SOFTMAX_ID_UB);
    gather::GM<int32_t, 1, TILE_KEYS> ids_gm(indices);
    TLOAD(ids, ids_gm);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_intra_block(PIPE_V, ScoreFlag);
    Vec<float, CUBE_HEADS, TILE_KEYS> score;
    PStaging16 weights;
    Vec<float, 1, 16> stats;
    TASSIGN(score, gather::SCORE_UB);
    TASSIGN(weights, gather::P_STAGING_UB);
    TASSIGN(stats, gather::MAX_STATE_UB);
    softmax128_vf<PStaging16, decltype(stats), decltype(score), gather::SoftmaxIds>(
        weights.data(), stats.data(), score.data(), ids.data());
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
    gather::Mat<CUBE_HEADS, TILE_KEYS> p_l1;
    TASSIGN(p_l1, PBase);
    TINSERT(p_l1, weights, 0, 0);
    set_intra_block(PIPE_MTE3, PFlag);
    if constexpr (CompactStats) {
        gather::GM<float, 1, 16> gm_st(stat_dst);
        TSTORE(gm_st, stats);
    } else {
        Vec<float, 1, 8> mx, sm;
        TASSIGN(mx, gather::MAX_STATE_UB);
        TASSIGN(sm, gather::MAX_STATE_UB + 8 * sizeof(float));
        gather::GM<float, 1, 8> gm_m(stat_dst + 4096);
        gather::GM<float, 1, 8> gm_l(stat_dst + 4160);
        TSTORE(gm_m, mx);
        TSTORE(gm_l, sm);
    }
}

constexpr int M_FACTORS_UB = 8192;
constexpr int M_SINK_UB = 8704;
constexpr int M_COS_UB = 8960;
constexpr int M_SIN_UB = 9216;
constexpr int M_STAT_M_UB = 9472;
constexpr int M_STAT_L_UB = 9984;
constexpr int M_PARTS_UB = 16384;    // up to 8 splits x 512 x 4 = 16384 B -> ends at 32768
constexpr int M_PACK_UB = 32768;     // 512 B payload (or 1024 B for 16x64 OA quant)
constexpr int M_EXP_UB = 34816;      // 64 B scales
static_assert(M_PARTS_UB + 8 * 512 * 4 <= M_PACK_UB && M_EXP_UB + 64 <= 65536);

template <bool FullBatch, bool CompactLayout, uint16_t VJointStats, int LPartsReady, int LMergeReady,
          class OaScaleTag>
__attribute__((always_inline)) __aicore__ inline void run_merge_vector(const Args& args, int block, int lane, int active,
                                                                       __gm__ float* parts_base, __gm__ float* stats_base,
                                                                       OaScaleTag oa_scale_tag, uint64_t ctrl1) {
    constexpr int split_stride = CompactLayout ? 4096 : PART_STRIDE;
    constexpr int stat_record = 16;
    const int row = token_of(block);
    const int head = (block & 6) + lane;
    if (FullBatch || row < active) {
        Vec<float, 1, 8> sink;
        Vec<float, 1, 32> cos_v, sin_v;
        Vec<float, 2, 64> factors;
        TASSIGN(sink, M_SINK_UB);
        TASSIGN(cos_v, M_COS_UB);
        TASSIGN(sin_v, M_SIN_UB);
        TASSIGN(factors, M_FACTORS_UB);
        {
            ND<float, 1, 8> gsink(data<float>(args, SINK));
            ND<float, 1, 32> gcos(data<float>(args, COSINE) + row * 32);
            ND<float, 1, 32> gsin(data<float>(args, SINE) + row * 32);
            TLOAD(sink, gsink);
            TLOAD(cos_v, gcos);
            TLOAD(sin_v, gsin);
        }
        mega_sync::aiv_wait<VJointStats, PIPE_MTE2>();
        if constexpr (CompactLayout) {
            Vec<float, 5, stat_record> stat_rec;
            TASSIGN(stat_rec, M_STAT_M_UB);
            {
                ND<float, 5, stat_record> gm_st(stats_base + row * 5 * stat_record);
                TLOAD(stat_rec, gm_st);
            }
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            jointFactors_vf<5, true, decltype(stat_rec), decltype(stat_rec), decltype(sink), decltype(factors)>(
                stat_rec.data(), stat_rec.data(), sink.data(), factors.data(), head);
        } else {
            Vec<float, 5, 8> stat_m, stat_l;
            TASSIGN(stat_m, M_STAT_M_UB);
            TASSIGN(stat_l, M_STAT_L_UB);
            using StatGm = GlobalTensor<float, Shape<1, 1, 1, 5, 8>,
                                        pto::Stride<5 * split_stride, 5 * split_stride, 5 * split_stride,
                                                    split_stride, 1>>;
            StatGm gm_m(parts_base + row * 5 * split_stride + 4096);
            StatGm gm_l(parts_base + row * 5 * split_stride + 4160);
            TLOAD(stat_m, gm_m);
            TLOAD(stat_l, gm_l);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            jointFactors_vf<5, false, decltype(stat_m), decltype(stat_l), decltype(sink), decltype(factors)>(
                stat_m.data(), stat_l.data(), sink.data(), factors.data(), head);
        }
        wait_intra_block(PIPE_MTE2, LPartsReady);
        Vec<float, 5, 512> numerators;
        TASSIGN(numerators, M_PARTS_UB);
        {
            using NumGm = GlobalTensor<float, Shape<1, 1, 1, 5, 512>,
                                       pto::Stride<5 * split_stride, 5 * split_stride, 5 * split_stride,
                                                   split_stride, 1>>;
            NumGm gm_num(parts_base + row * 5 * split_stride + head * 512);
            TLOAD(numerators, gm_num);
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        Vec<int8_t, 1, 512> pay;
        Vec<uint8_t, 1, 64> exp_rec;
        TASSIGN(pay, M_PACK_UB);
        TASSIGN(exp_rec, M_EXP_UB);
        TEXPANDS(exp_rec, uint8_t{0});
        set_ctrl_safe(static_cast<uint64_t>(1) << 50);
        mergeRopeQuant512_vf<5, decltype(factors), decltype(numerators), decltype(cos_v),
                             decltype(pay), decltype(exp_rec)>(
            factors.data(), numerators.data(), cos_v.data(), sin_v.data(), pay.data(), exp_rec.data());
        set_ctrl_safe(ctrl1);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        {
            ND<int8_t, 1, 512> out_pay(data<int8_t>(args, PAYLOAD) + row * 4096 + head * 512);
            auto* oa_scales = reinterpret_cast<__gm__ uint8_t*>(data<BF>(args, oa_scale_tag));
            ND<uint8_t, 1, 64> out_sc(oa_scales + (head * 8 + row) * 64);
            TSTORE(out_pay, pay);
            TSTORE(out_sc, exp_rec);
        }
    } else if constexpr (!FullBatch) {
        mega_sync::aiv_wait<VJointStats, PIPE_MTE3>();
        wait_intra_block(PIPE_MTE3, LPartsReady);
        Vec<int8_t, 1, 512> pay;
        Vec<uint8_t, 1, 64> exp_rec;
        TASSIGN(pay, M_PACK_UB);
        TASSIGN(exp_rec, M_EXP_UB);
        TEXPANDS(pay, int8_t{0});
        TEXPANDS(exp_rec, uint8_t{0});
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        ND<int8_t, 1, 512> out_pay(data<int8_t>(args, PAYLOAD) + row * 4096 + head * 512);
        auto* oa_scales = reinterpret_cast<__gm__ uint8_t*>(data<BF>(args, oa_scale_tag));
        ND<uint8_t, 1, 64> out_sc(oa_scales + (head * 8 + row) * 64);
        TSTORE(out_pay, pay);
        TSTORE(out_sc, exp_rec);
    }
    set_intra_block(PIPE_MTE3, LMergeReady);
}

template <int LLatentReady>
__attribute__((always_inline)) __aicore__ inline void run_oa_quant_vector(const Args& args, int block, uint64_t ctrl1) {
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
    ProjectionPipe<8> pipe(nullptr, 0, 0);
    Vec<float, 8, 64> acc;
    TPOP<ProjectionPipe<8>, decltype(acc), ONE>(pipe, acc);
    Vec<int8_t, 16, 64> q_out;
    Vec<uint8_t, 1, 32> sc_out;
    TASSIGN(q_out, M_PACK_UB);
    TASSIGN(sc_out, M_EXP_UB);
    set_ctrl_safe(static_cast<uint64_t>(1) << 50);
    encodeOcp8x64_vf<decltype(acc), decltype(q_out), decltype(sc_out)>(acc.data(), q_out.data(), sc_out.data());
    set_ctrl_safe(ctrl1);
    TFREE<ProjectionPipe<8>, ONE>(pipe);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    const int tile = oa_tile(block);
    ND<int8_t, 16, 64, 1024> gm_q(data<int8_t>(args, QUANT) + tile * 64);
    ND<uint8_t, 1, 32> gm_sc(data<uint8_t>(args, SCALES_B) + tile * 32);
    TSTORE(gm_q, q_out);
    TSTORE(gm_sc, sc_out);
    set_intra_block(PIPE_MTE3, LLatentReady);
}

template <bool FullBatch = true, class PartsTag, class PartialTag, class CompTag, class CompIdxTag>
__aicore__ inline void standalone_vector(Args args, int block, PartsTag parts_tag, PartialTag partial_tag,
                                         CompTag comp_tag, CompIdxTag comp_idx_tag, int active = 8) {
    const int lane = get_sub_block_id(args);
    const int tok = token_of(block);
    const int cidx = comp_idx_of(block);
    const bool has_win = standalone_has_window(block);
    const bool live_tok = FullBatch || tok < active;
    const uint64_t saved_ctrl = get_ctrl();
    const uint64_t ctrl1 = sbitset1(saved_ctrl, 60);
    set_ctrl_safe(ctrl1);

    constexpr int SA_SPLIT_STRIDE = 4096;
    constexpr int SA_STAT_RECORD = 16;
    static_assert(8 * 5 * SA_SPLIT_STRIDE + 8 * 5 * SA_STAT_RECORD <= 8 * 5 * PART_STRIDE);

    // Phase 0. Gather + decode compressed KV (all active clusters) + paired window KV + softmax128.
    auto* comp_ids = data<int32_t>(args, comp_idx_tag) + tok * gather::row_stride(args, comp_idx_tag)
                     + cidx * TILE_KEYS;
    auto* win_ids = data<int32_t>(args, WINDOW_INDICES) + tok * gather::row_stride(args, WINDOW_INDICES);
    if (FullBatch || live_tok) {
        gather::gather_half(data<uint8_t>(args, comp_tag), comp_ids + lane * VEC_KEYS, true, 0);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(gather::EV_RAW0));
        gather::gather_half(data<uint8_t>(args, comp_tag), comp_ids + KEY_HALF + lane * VEC_KEYS, true, 1);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(gather::EV_RAW1));
        if (has_win) {
            gather::window_half(data<uint8_t>(args, WINDOW), win_ids + lane * VEC_KEYS, 2);
            set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(gather::EV_RAW2));
        }
        decode_pair_to_l1<SA_KV_LO, SA_KV_HI, -1, true, 0, 1>(true, lane);
        set_intra_block(PIPE_MTE3, L_KV_STAGED);

        if (has_win) {
            gather::window_half(data<uint8_t>(args, WINDOW), win_ids + KEY_HALF + lane * VEC_KEYS, 1);
            set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(gather::EV_RAW1));
            decode_pair_to_l1<SA_WIN_KV_LO, SA_WIN_KV_HI, -1, true, 2, 1>(false, lane);
            set_intra_block(PIPE_MTE3, L_WIN_KV_STAGED);
        }
    }
    auto* parts_base = data<float>(args, parts_tag);
    auto* stats_base = parts_base + 8 * 5 * SA_SPLIT_STRIDE;
    if (FullBatch || live_tok) {
        if (lane == 0) {
            auto* dst = FullBatch ? (stats_base + (tok * 5 + 1 + cidx) * SA_STAT_RECORD)
                                  : (parts_base + (tok * 5 + 1 + cidx) * PART_STRIDE);
            publish_softmax128_compact<SA_P_L1, L_SCORE_READY, L_P_READY, FullBatch>(comp_ids, dst);
        } else if (has_win) {
            auto* dst = FullBatch ? (stats_base + (tok * 5) * SA_STAT_RECORD)
                                  : (parts_base + (tok * 5) * PART_STRIDE);
            publish_softmax128_compact<SA_WIN_P_L1, L_WIN_SCORE_READY, L_WIN_P_READY, FullBatch>(win_ids, dst);
        }
    }
    mega_sync::aiv_signal<V_JOINT_STATS>();

    run_merge_vector<FullBatch, FullBatch, V_JOINT_STATS, L_PARTS_READY, L_MERGE_READY>(
        args, block, lane, active, parts_base, stats_base, partial_tag, ctrl1);
    if (lane == 0 && oa_owner(block))
        run_oa_quant_vector<L_LATENT_READY>(args, block, ctrl1);
    set_ctrl_safe(saved_ctrl);
}
#endif
} // namespace attn_v2
#endif

#if defined(__DAV_VEC__) && !defined(MEGA_PROLOG_ONLY)
using Strip = Vec<float, 16, 64>;
// Shared UB offsets for SWA/DSpark attention strip quantization and O-A latent encoding.
constexpr int NUM_BASE = 2 * 4096;
constexpr int COS_BASE = NUM_BASE + 80 * 64 * 4 + 2 * 80 * 8 * 4;
constexpr int SIN_BASE = COS_BASE + 16 * 32 * 4;
constexpr int MERGED_BASE = SIN_BASE + 16 * 32 * 4 + 256;
constexpr int ROUND_BASE = MERGED_BASE + 4096;
constexpr int ABS_BASE = ROUND_BASE + 4096;
constexpr int INV_BASE = ABS_BASE + 256;
constexpr int PACK_BASE = INV_BASE + 256;
constexpr int EXP_BASE = PACK_BASE + 1024;
static_assert(EXP_BASE + 64 <= 240 * 1024);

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
#endif
} // namespace
