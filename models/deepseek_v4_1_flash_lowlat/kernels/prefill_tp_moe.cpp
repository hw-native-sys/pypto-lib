// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#if defined(__CCE_AICORE__) && !defined(NDEBUG)
#define NDEBUG
#endif

// Grouped TP MoE. Each specialization has a separate persistent-executor entry.
#define ASCENDC_DUMP 0
#define ASCENDC_TILING_KEY_VAR_IMPL 0
#include <cstdint>
#include <c_api/asc_simd.h>
#include <c_api/atomic/datamove_atomic.h>
#include <c_api/cache_ctrl/cache_ctrl.h>
#include "tensor.h"
#include "intrinsic.h"
#include <pto/pto-inst.hpp>
#include "routed_nz_vf.hpp"

namespace {
using namespace pto;
using Args = __gm__ int64_t*;
using F8 = float8_e4m3_t;
using E8 = float8_e8m0_t;
constexpr int D = 5120, M = 64, TOPK = 6, E = MOE_EXPERTS;
constexpr int K2 = MOE_PADDED_K, PANELS = K2 / 64;
constexpr int N2 = MOE_NZ ? 160 : 256;
constexpr int K_PACKET = K2 == 320 ? 320 : 192;
constexpr auto BOTH = TileSplitAxis::TILE_UP_DOWN;
static_assert(K2 % K_PACKET == 0 && (!MOE_NZ || K2 == 320));

template <class T>
__aicore__ inline __gm__ T* ptr(Args args, int i) {
    auto t = reinterpret_cast<__gm__ Tensor*>(args[i]);
    return reinterpret_cast<__gm__ T*>(t->buffer.addr) + t->start_offset;
}

template <class T, int Rows, int Cols>
using Vec = Tile<TileType::Vec, T, Rows, Cols>;

template <pipe_t From, pipe_t To>
__aicore__ inline void fence(event_t event = EVENT_ID7) {
    set_flag(From, To, event);
    wait_flag(From, To, event);
}

#if defined(__DAV_VEC__)
template <class T>
__aicore__ inline __ubuf__ T* ub(int address) {
    return reinterpret_cast<__ubuf__ T*>(static_cast<uint64_t>(address));
}

template <class T>
__aicore__ inline void read_ub(__ubuf__ T* to, __gm__ T* from, int count) {
    asc_copy_gm2ub_align(to, from, 1, count * sizeof(T), 0, 0, false,
                         asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 0, 0);
}

template <class T>
__aicore__ inline void write_gm(__gm__ T* to, __ubuf__ T* from, int count) {
    asc_copy_ub2gm_align(to, from, 1, count * sizeof(T), asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 0, 0);
}

#if defined(MOE_HISTOGRAM) || defined(MOE_ROUTE_SORT)
// A shard covers at most 512 tokens. Keep the bins aligned for vector prefix sums.
constexpr int BINS = (E + 63) / 64 * 64, MAX_ROUTES = 512 * TOPK;
constexpr int MAX_TILES = 32768 * TOPK / M + E;
constexpr int HIST = 0, TOTAL = 64 * BINS * 4, BEFORE = TOTAL + BINS * 4;
constexpr int START = BEFORE + BINS * 4, CURSOR = START + BINS * 4;
constexpr int IDS = CURSOR + BINS * 4, WEIGHTS = IDS + MAX_ROUTES * 4;
constexpr int TOKENS = WEIGHTS + MAX_ROUTES * 4, PACKED = TOKENS + (MAX_ROUTES + 8 * E) * 4;
constexpr int OFFSETS = PACKED + (MAX_ROUTES + 8 * E) * 4;
constexpr int TILES = OFFSETS + (BINS + 8) * 4;
static_assert(TILES + (MAX_TILES + 1) * 16 <= 240 * 1024);

__aicore__ inline void histogram(Args args, int shard, int begin, int count) {
    auto ids = ub<int32_t>(IDS);
    auto bins = ub<int32_t>(HIST);
    if (count)
        read_ub(ids, ptr<int32_t>(args, 0) + begin, count);
    for (int i = 0; i < BINS; ++i)
        bins[i] = 0;
    fence<PIPE_MTE2, PIPE_S>();
    for (int i = 0; i < count; ++i)
        ++bins[ids[i]];
    dsb(DSB_UB);
    fence<PIPE_S, PIPE_MTE3>();
    write_gm(ptr<int32_t>(args, 1) + shard * BINS, bins, BINS);
}

__aicore__ inline void route_sort(Args args, int shard, int shards, int begin, int count) {
    auto ids = ub<int32_t>(IDS);
    auto weights = ub<float>(WEIGHTS);
    auto hist = ub<int32_t>(HIST);
    read_ub(hist, ptr<int32_t>(args, 2), shards * BINS);
    if (count) {
        read_ub(ids, ptr<int32_t>(args, 0) + begin, count);
        read_ub(weights, ptr<float>(args, 1) + begin, count);
    }
    Vec<int32_t, 1, BINS> before, total, part;
    TASSIGN(before, BEFORE);
    TASSIGN(total, TOTAL);
    TEXPANDS(before, 0);
    TEXPANDS(total, 0);
    fence<PIPE_MTE2, PIPE_V>();
    for (int i = 0; i < shards; ++i) {
        TASSIGN(part, i * BINS * 4);
        TADD(total, total, part);
        if (i < shard)
            TADD(before, before, part);
    }
    fence<PIPE_V, PIPE_S>();
    auto offsets = ub<int32_t>(OFFSETS);
    auto desc = ub<int32_t>(TILES);
    auto starts = ub<int32_t>(START);
    auto cursors = ub<int32_t>(CURSOR);
    auto local = hist + shard * BINS;
    int routes = 0, slots = 0, tiles = 0, scale_row = 0;
    for (int expert = 0; expert < E; ++expert) {
        int length = ub<int32_t>(TOTAL)[expert];
        offsets[expert] = routes;
        starts[expert] = slots;
        cursors[expert] = slots;
        slots += (local[expert] + 7) & ~7;
        if (shard == 0) {
            for (int row = 0; row < length; row += M) {
                auto tile = desc + 4 * (++tiles);
                tile[0] = expert;
                tile[1] = routes + row;
                tile[2] = length - row < M ? length - row : M;
                tile[3] = scale_row + row;
            }
            // Only the MX_A_ZZ scale stream has a 16-row expert alignment.
            scale_row += (length + 15) & ~15;
        }
        routes += length;
    }
    offsets[E] = routes;
    desc[0] = tiles;
    desc[1] = routes;
    desc[2] = scale_row;
    desc[3] = shards;
    auto tokens = ub<int32_t>(TOKENS);
    auto packed = ub<float>(PACKED);
    for (int i = 0; i < count; ++i) {
        int dst = cursors[ids[i]]++;
        tokens[dst] = (begin + i) / TOPK;
        packed[dst] = weights[i];
    }
    dsb(DSB_UB);
    fence<PIPE_S, PIPE_MTE3>();
    if (shard == 0) {
        write_gm(ptr<int32_t>(args, 3), offsets, E + 1);
        write_gm(ptr<int32_t>(args, 6), desc, 4 * (tiles + 1));
    }
    for (int expert = 0; expert < E; ++expert) {
        if (local[expert]) {
            int dst = offsets[expert] + ub<int32_t>(BEFORE)[expert];
            write_gm(ptr<int32_t>(args, 4) + dst, tokens + starts[expert], local[expert]);
            write_gm(ptr<float>(args, 5) + dst, packed + starts[expert], local[expert]);
        }
    }
}
#endif
#endif

#ifdef MOE_SHARED
#define MOE_W13
#endif
#if defined(MOE_W13) || defined(MOE_W2)
#ifdef MOE_W13
constexpr int K = D, N = 128, PACKET = 256;
#else
constexpr int K = K2, N = N2, PACKET = K_PACKET;
#endif
constexpr int PACKET_BYTES = PACKET * N, RESULT_BYTES = M / 2 * N * 4;
constexpr int DEPTH = 4, X_BASE = DEPTH * PACKET_BYTES;
constexpr int SX_BASE = X_BASE + M * K, SW_BASE = SX_BASE + M * K / 32;
constexpr int SW_STRIDE = (K / 32 * N + 511) / 512 * 512;
static_assert(SW_BASE + 2 * SW_STRIDE <= 512 * 1024);
constexpr int RAW = PACKET_BYTES / 4;
constexpr int EXPANDED = ((PACKET / 2 + 1) * N + 511) / 512 * 512;
constexpr int RESULT_BASE = 2 * (RAW + EXPANDED);
using WeightPipe = TPipe<0, Direction::DIR_V2C, PACKET_BYTES, DEPTH>;
using ResultPipe = TPipe<2, Direction::DIR_C2V, RESULT_BYTES, 2>;

struct Job {
    int expert, row, length, scale_row;
};

__aicore__ inline Job job_at(__gm__ int32_t* plan, int index) {
    auto entry = plan + 4 * (index + 1);
    dcci(entry, cache_line_t::SINGLE_CACHE_LINE);
    dsb(DSB_DDR);
    return {entry[0], entry[1], entry[2], entry[3]};
}

#if defined(__DAV_CUBE__)
template <int Rows, int Cols>
using Mat = Tile<TileType::Mat, F8, Rows, Cols, BLayout::ColMajor, Rows, Cols, SLayout::RowMajor, 512>;
template <int Rows, int Cols, Layout L>
using Scale = GlobalTensor<E8, TileShape2D<E8, Rows, Cols, L>, BaseShape2D<E8, Rows, Cols, L>, L>;
using ScaleA = Tile<TileType::Mat, E8, M, K / 32, BLayout::RowMajor, M, K / 32, SLayout::RowMajor, 32>;
using ScaleB = Tile<TileType::Mat, E8, K / 32, N, BLayout::ColMajor, K / 32, N, SLayout::ColMajor, 32>;
using Acc = Tile<TileType::Acc, float, M, N, BLayout::ColMajor, M, N, SLayout::RowMajor, 1024>;

template <int Step>
__aicore__ inline void mad(Mat<M, K>& x, ScaleA& sx, Mat<PACKET, N>& w, ScaleB& sw,
                           Acc& acc, int k, int wk, int bank) {
    // A5 mad_mx infers each scale address from its L0 operand address / 16.
    // This bank pitch is independent of the number of live E8M0 bytes.
    constexpr int L0_PITCH = 32768, SCALE_PITCH = L0_PITCH / 16;
    static_assert(M * Step <= L0_PITCH && Step * N <= L0_PITCH);
    static_assert(2 * SCALE_PITCH <= PTO_SCALELEFT_SIZE_BYTES && 2 * SCALE_PITCH <= PTO_SCALERIGHT_SIZE_BYTES);
    Tile<TileType::Left, F8, M, Step, BLayout::ColMajor, M, Step, SLayout::RowMajor, 512> a;
    Tile<TileType::Right, F8, Step, N, BLayout::RowMajor, Step, N, SLayout::ColMajor, 512> b;
    Tile<TileType::ScaleLeft, E8, M, Step / 32, BLayout::RowMajor, M, Step / 32, SLayout::RowMajor, 32> sa;
    Tile<TileType::ScaleRight, E8, Step / 32, N, BLayout::ColMajor, Step / 32, N, SLayout::ColMajor, 32> sb;
    TASSIGN(a, bank * L0_PITCH);
    TASSIGN(b, bank * L0_PITCH);
    TASSIGN(sa, bank * SCALE_PITCH);
    TASSIGN(sb, bank * SCALE_PITCH);
    auto ev = static_cast<event_t>(bank);
    wait_flag(PIPE_M, PIPE_MTE1, ev);
    TEXTRACT(a, x, 0, k);
    TEXTRACT(sa, sx, 0, k / 32);
    if constexpr (Step == PACKET)
        TMOV(b, w);
    else
        TEXTRACT(b, w, wk, 0);
    TEXTRACT(sb, sw, k / 32, 0);
    fence<PIPE_MTE1, PIPE_M>(ev);
    if (k == 0)
        TMATMUL_MX(acc, a, sa, b, sb);
    else
        TMATMUL_MX(acc, acc, a, sa, b, sb);
    set_flag(PIPE_M, PIPE_MTE1, ev);
}

#ifdef MOE_SHARED
// Place the two NZ strips side by side in L1. The TP8 final strip has just one 32-column block.
template <int Width>
__aicore__ inline void shared_scales(Args args, int col, int bank) {
    for (int half = 0; half < 2; ++half) {
        int offset = half * 64 * (D / 32);
        Tile<TileType::Mat, E8, D / 32, Width, BLayout::ColMajor, D / 32, Width, SLayout::ColMajor, 32> panel;
        TASSIGN(panel, SW_BASE + bank * SW_STRIDE + offset);
        Scale<D / 32, Width, Layout::MX_B_NN> source(ptr<E8>(args, 3 + 2 * half) + col * 64 * (D / 32));
        TLOAD(panel, source);
    }
}

template <int Width>
__aicore__ inline void shared_strips(Args args, int col, int k, int base) {
    using NZ = GlobalTensor<F8, Shape<1, Width / 32, PACKET / 16, 16, 32>,
                            pto::Stride<D * Width, D * 32, 512, 32, 1>, Layout::NZ>;
    for (int half = 0; half < 2; ++half) {
        Mat<PACKET, Width> part;
        TASSIGN(part, base + half * PACKET * 64);
        NZ source(ptr<F8>(args, 2 + 2 * half) + col * 64 * D + k * 32);
        TLOAD(part, source);
    }
}
#endif

__aicore__ inline void project(Args args, Job job, WeightPipe& weights, ResultPipe& results) {
    Mat<M, K> x;
    ScaleA sx;
    TASSIGN(x, X_BASE);
    TASSIGN(sx, SX_BASE);
#ifdef MOE_W13
    constexpr int columns = PANELS;
    wait_intra_block(PIPE_MTE1, 8);
    wait_intra_block(PIPE_MTE1, 24);
#else
    constexpr int columns = D / N;
    using Input = Tile<TileType::Mat, F8, M, K, BLayout::ColMajor, -1, K, SLayout::RowMajor, 512>;
    Input live(job.length);
    TASSIGN(live, X_BASE);
    GlobalTensor<F8, Shape<1, 1, 1, -1, K>, pto::Stride<M * K, M * K, M * K, K, 1>>
        gx(ptr<F8>(args, 0) + job.row * K, Shape<1, 1, 1, -1, K>(job.length));
    Scale<M, K / 32, Layout::MX_A_ZZ> gs(ptr<E8>(args, 1) + job.scale_row * (K / 32));
    TLOAD(live, gx);
    TLOAD(sx, gs);
#endif
    int step = 0;
    for (int col = 0; col < columns; ++col) {
        int bank = col & 1;
        auto ev = static_cast<event_t>(bank);
        ScaleB sw;
        TASSIGN(sw, SW_BASE + bank * SW_STRIDE);
        wait_flag(PIPE_MTE1, PIPE_MTE2, ev);
#ifdef MOE_SHARED
        bool tail = K2 == 320 && col == PANELS - 1;
        if (tail)
            shared_scales<32>(args, col, bank);
        else
            shared_scales<64>(args, col, bank);
#else
        auto base = ptr<E8>(args, 3) + (job.expert * columns + col) * (K / 32 * N);
        Scale<K / 32, N, Layout::MX_B_NN> gs(base);
        TLOAD(sw, gs);
#endif
        fence<PIPE_MTE2, PIPE_MTE1>(ev);
        Acc acc;
        TASSIGN(acc, bank * M * N * 4);
        wait_flag(PIPE_FIX, PIPE_M, ev);
        for (int k = 0; k < K; k += PACKET) {
            Mat<PACKET, N> w;
#ifdef MOE_SHARED
            int slot = step & 1;
            auto event = static_cast<event_t>(2 + slot);
            wait_flag(PIPE_MTE1, PIPE_MTE2, event);
            TASSIGN(w, slot * PACKET_BYTES);
            if (tail)
                shared_strips<32>(args, col, k, slot * PACKET_BYTES);
            else
                shared_strips<64>(args, col, k, slot * PACKET_BYTES);
            fence<PIPE_MTE2, PIPE_MTE1>(event);
#else
            TPOP<WeightPipe, Mat<PACKET, N>, BOTH>(weights, w);
#endif
            if constexpr (PACKET == 256) {
                mad<256>(x, sx, w, sw, acc, k, 0, step++ & 1);
            } else {
                mad<128>(x, sx, w, sw, acc, k, 0, step++ & 1);
                if constexpr (PACKET == 320)
                    mad<128>(x, sx, w, sw, acc, k + 128, 128, step++ & 1);
                mad<64>(x, sx, w, sw, acc, k + PACKET - 64, PACKET - 64, step++ & 1);
            }
#ifdef MOE_SHARED
            set_flag(PIPE_MTE1, PIPE_MTE2, event);
#else
            TFREE<WeightPipe, BOTH>(weights);
#endif
        }
        set_flag(PIPE_MTE1, PIPE_MTE2, ev);
        fence<PIPE_M, PIPE_FIX>(ev);
        TPUSH<ResultPipe, Acc, BOTH>(results, acc);
        set_flag(PIPE_FIX, PIPE_M, ev);
    }
#ifdef MOE_W13
    set_intra_block(PIPE_MTE1, 9);
    set_intra_block(PIPE_MTE1, 25);
#else
    fence<PIPE_MTE1, PIPE_MTE2>();
#endif
}
#endif

#if defined(__DAV_VEC__)
constexpr int WORK = RESULT_BASE + 2 * RESULT_BYTES + 512;
constexpr int META = 232 * 1024;
constexpr int TABLE = META + 1024;
using Tables = Vec<uint8_t, 1, 512>;
using Raw = Vec<uint8_t, 1, RAW>;
using Expanded = Tile<TileType::Vec, F8, PACKET / 2, N, BLayout::ColMajor, PACKET / 2, N,
                      SLayout::RowMajor, 512, PadValue::Null, CompactMode::RowPlusOne>;
using Result = Vec<float, M / 2, N>;
static_assert(WORK + RESULT_BYTES <= META && TABLE + 512 <= 240 * 1024);

// In the NZ layout each 256-byte strip already contains one 16 x 32 FP4 block.
template <class Out, class In, class Lut>
__tf__ PTO_INTERNAL OP_NAME(TCVT) OP_TYPE(element_wise) void expand_nz(
    typename Out::TileDType __out__ dst, typename In::TileDType __in__ src, typename Lut::TileDType __in__ tables) {
    auto output = (__ubuf__ uint8_t*)__cce_get_tile_ptr(dst);
    auto input = (__ubuf__ uint8_t*)__cce_get_tile_ptr(src);
    auto lut = (__ubuf__ uint8_t*)__cce_get_tile_ptr(tables);
    __VEC_SCOPE__ {
        MaskReg mask = pset_b8(PAT_ALL);
        RegTensor<uint8_t> low, high;
        vlds(low, lut, 0, NORM);
        vlds(high, lut, 256, NORM);
        for (uint16_t n = 0; n < Out::Cols / 32; ++n) {
#pragma unroll 2
            for (uint16_t k = 0; k < Out::Rows / 16; ++k) {
                RegTensor<uint8_t> bytes, a, b;
                vlds(bytes, input, n * Out::Rows * 16 + k * 256, NORM);
                vselr(a, low, bytes);
                vselr(b, high, bytes);
                vsts(a, b, output, n * (Out::Rows + 1) * 32 + k * 512, INTLV_B8, mask);
            }
        }
    }
}

__aicore__ inline void push_packet(WeightPipe& pipe, __gm__ uint8_t* source) {
    int bank = pipe.prod.tileIndex & 1;
    auto ev = static_cast<event_t>(bank);
    wait_flag(PIPE_V, PIPE_MTE2, ev);
    read_ub(ub<uint8_t>(bank * RAW), source, RAW);
    fence<PIPE_MTE2, PIPE_V>(ev);
    wait_flag(PIPE_MTE3, PIPE_V, ev);
    Expanded expanded;
    TASSIGN(expanded, 2 * RAW + bank * EXPANDED);
#if MOE_NZ
    Tables tables;
    Raw raw;
    TASSIGN(tables, TABLE);
    TASSIGN(raw, bank * RAW);
    expand_nz<Expanded, Raw, Tables>(expanded.data(), raw.data(), tables.data());
#else
    Vec<float4_e2m1x2_t, PACKET / 2, N> packed;
    TASSIGN(packed, bank * RAW);
    TCVT(expanded, packed, RoundMode::CAST_NONE);
#endif
    set_flag(PIPE_V, PIPE_MTE2, ev);
    fence<PIPE_V, PIPE_MTE3>(ev);
    TPUSH<WeightPipe, Expanded, BOTH>(pipe, expanded);
    set_flag(PIPE_MTE3, PIPE_V, ev);
}

#ifdef MOE_W13
// Two 16-row gathers per lane. The UB staging area retires before the first weight packet.
__aicore__ inline void gather(Args args, Job job, int lane) {
    constexpr int ROWS = 16, X_BYTES = ROWS * D, SCALE_BYTES = ROWS * (D / 32);
    constexpr int S_BASE = 2 * X_BYTES, ZZ_BASE = S_BASE + SCALE_BYTES;
    static_assert(ZZ_BASE + SCALE_BYTES + 512 <= META);
#ifndef MOE_SHARED
    auto ids = ub<int32_t>(META);
    read_ub(ids, ptr<int32_t>(args, 4) + job.row, job.length);
    fence<PIPE_MTE2, PIPE_S>();
#endif
    for (int part = 0; part < 2; ++part) {
        int first = lane * (M / 2) + part * ROWS;
        if (first >= job.length)
            break;
        Vec<uint8_t, ROWS, D> rows;
        Vec<uint8_t, ROWS, D / 32> scales;
        Vec<uint8_t, 1, 512> tmp;
        Tile<TileType::Vec, uint8_t, ROWS, D, BLayout::ColMajor, ROWS, D, SLayout::RowMajor, 512> nz;
        Tile<TileType::Vec, uint8_t, ROWS, D / 32, BLayout::RowMajor, ROWS, D / 32, SLayout::RowMajor, 32> zz;
        TASSIGN(rows, 0);
        TASSIGN(nz, X_BYTES);
        TASSIGN(scales, S_BASE);
        TASSIGN(zz, ZZ_BASE);
        TASSIGN(tmp, ZZ_BASE + SCALE_BYTES);
#ifdef MOE_SHARED
        int live = job.length - first < ROWS ? job.length - first : ROWS;
        read_ub(ub<uint8_t>(0), ptr<uint8_t>(args, 0) + (job.row + first) * D, live * D);
        read_ub(ub<uint8_t>(S_BASE), ptr<uint8_t>(args, 1) + (job.row + first) * (D / 32), live * (D / 32));
#else
        for (int i = 0; i < ROWS && first + i < job.length; ++i) {
            int token = ids[first + i];
            read_ub(ub<uint8_t>(i * D), ptr<uint8_t>(args, 0) + token * D, D);
            read_ub(ub<uint8_t>(S_BASE + i * (D / 32)), ptr<uint8_t>(args, 1) + token * (D / 32), D / 32);
        }
#endif
        fence<PIPE_MTE2, PIPE_V>();
        TMOV(nz, rows);
        TMOV(zz, scales, tmp);
        fence<PIPE_V, PIPE_MTE3>();
        auto dst = (__cbuf__ uint8_t*)(uint64_t)(X_BASE + first * 32);
        auto sf = (__cbuf__ uint8_t*)(uint64_t)(SX_BASE + first * (D / 32));
        copy_ubuf_to_cbuf(dst, ub<uint8_t>(X_BYTES), 0, D / 32, ROWS, 0, M - ROWS);
        copy_ubuf_to_cbuf(sf, ub<uint8_t>(ZZ_BASE), 0, 1, SCALE_BYTES / 32, 0, 0);
        fence<PIPE_MTE3, PIPE_MTE2>();
        fence<PIPE_MTE3, PIPE_V>();
    }
    set_intra_block(PIPE_MTE3, 8);
}

__aicore__ inline void swiglu(Args args, Job job, int lane, int col, ResultPipe& results) {
    int slot = results.cons.tileIndex & 1;
    Result result;
    TPOP<ResultPipe, Result, BOTH>(results, result);
    for (int part = 0; part < 2; ++part) {
        int first = lane * M / 2 + 16 * part;
        if (first >= job.length)
            break;
        int live = job.length - first < 16 ? job.length - first : 16;
        Vec<float, 16, 128> gate_up;
        Vec<float, 16, 64> scratch;
        Vec<float, 1, 32> maxima, inverse;
        Vec<int8_t, 16, 64> q, padded, unused;
        Vec<uint8_t, 1, 32> codes, low, high;
        TASSIGN(gate_up, RESULT_BASE + slot * RESULT_BYTES + part * 16 * 128 * 4);
        TASSIGN(scratch, WORK);
        TASSIGN(maxima, WORK + 4096);
        TASSIGN(inverse, WORK + 4352);
        TASSIGN(q, WORK + 4608);
        TASSIGN(codes, WORK + 5632);
        TASSIGN(padded, WORK + 5888);
        TASSIGN(unused, WORK + 6912);
        TASSIGN(low, WORK + 7936);
        TASSIGN(high, WORK + 7968);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
        gateMx(gate_up, scratch, maxima, inverse, q, codes, live);
        const bool tail = K2 == 320 && col == PANELS - 1;
        if (tail)
            splitTwinMxVF<decltype(q), decltype(codes)>(padded.data(), unused.data(), low.data(), high.data(),
                                                        q.data(), codes.data());
        fence<PIPE_V, PIPE_MTE3>(EVENT_ID4);
        auto dst = ptr<uint8_t>(args, 6) + (job.row + first) * K2 + col * 64;
        auto sf = ptr<uint8_t>(args, 7) + (job.scale_row + first) * (K2 / 32) + col * 32;
        asc_copy_ub2gm_align(dst, ub<uint8_t>(WORK + (tail ? 5888 : 4608)), live, 64,
                             asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, K2, 64);
        write_gm(sf, ub<uint8_t>(WORK + (tail ? 7936 : 5632)), 32);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
    }
    TFREE<ResultPipe, BOTH>(results);
}
#else
template <class TileData, class Coeff>
__tf__ PTO_INTERNAL OP_NAME(TMUL) OP_TYPE(element_wise) void weight_rows(
    typename TileData::TileDType __out__ dst, typename TileData::TileDType __in__ src,
    typename Coeff::TileDType __in__ coefficients, uint16_t rows) {
    auto out = (__ubuf__ float*)__cce_get_tile_ptr(dst);
    auto values = (__ubuf__ float*)__cce_get_tile_ptr(src);
    auto coeff = (__ubuf__ float*)__cce_get_tile_ptr(coefficients);
    __VEC_SCOPE__ {
        for (uint16_t row = 0; row < rows; ++row) {
            vector_f32 weight;
            vlds(weight, coeff, row, BRC_B32);
            uint32_t remaining = TileData::Cols;
#pragma unroll
            for (uint16_t col = 0; col < TileData::Cols; col += 64) {
                auto mask = CreatePredicate<float>(remaining);
                vector_f32 x, y;
                vlds(x, values, row * TileData::Cols + col, NORM);
                vmul(y, x, weight, mask, MODE_ZEROING);
                vsts(y, out, row * TileData::Cols + col, NORM_B32, mask);
            }
        }
    }
}

__aicore__ inline void scatter(Args args, int live, int col, ResultPipe& results) {
    Result result, weighted;
    Vec<float, 1, M / 2> coeff;
    TASSIGN(weighted, WORK);
    TASSIGN(coeff, META + 256);
    TPOP<ResultPipe, Result, BOTH>(results, result);
    if (live > 0)
        weight_rows<Result, decltype(coeff)>(weighted.data(), result.data(), coeff.data(), live);
    TFREE<ResultPipe, BOTH>(results);
    if (live > 0) {
        fence<PIPE_V, PIPE_MTE3>();
        auto ids = ub<int32_t>(META);
        auto out = ptr<float>(args, 7) + col * N;
        asc_set_atomic_add_float();
        for (int row = 0; row < live; ++row)
            write_gm(out + ids[row] * D, ub<float>(WORK + row * N * 4), N);
        fence<PIPE_MTE3, PIPE_S>();
        asc_set_atomic_none();
    }
}
#endif

__aicore__ inline void feed(Args args, Job job, WeightPipe& weights, ResultPipe& results) {
    int lane = get_sub_block_id(args);
#ifdef MOE_W13
    constexpr int columns = PANELS;
    wait_intra_block(PIPE_MTE3, 9);
    gather(args, job, lane);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
#else
    constexpr int columns = D / N;
    int first = lane * M / 2;
    int live = job.length - first < M / 2 ? job.length - first : M / 2;
    if (live > 0) {
        read_ub(ub<int32_t>(META), ptr<int32_t>(args, 4) + job.row + first, live);
        read_ub(ub<float>(META + 256), ptr<float>(args, 5) + job.row + first, live);
        fence<PIPE_MTE2, PIPE_S>();
        fence<PIPE_MTE2, PIPE_V>();
    }
#endif
#ifdef MOE_SHARED
    for (int col = 0; col < columns; ++col)
        swiglu(args, job, lane, col, results);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
#else
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    for (int col = 0; col < columns; ++col) {
        auto panel = ptr<uint8_t>(args, 2) + (int64_t(job.expert) * columns + col) * (K * N / 2);
        for (int packet = 0; packet < K / PACKET; ++packet) {
#ifdef MOE_W13
            int strip = lane * (K / PACKET) + packet;
#else
            int strip = 2 * packet + lane;
#endif
            push_packet(weights, panel + strip * RAW);
        }
        // Feed one panel ahead of the result consumer.
        if (col > 0) {
#ifdef MOE_W13
            swiglu(args, job, lane, col - 1, results);
#else
            scatter(args, live, col - 1, results);
#endif
        }
    }
#ifdef MOE_W13
    swiglu(args, job, lane, columns - 1, results);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
#else
    scatter(args, live, columns - 1, results);
#endif
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
#endif
    fence<PIPE_V, PIPE_MTE2>();
}
#endif

__aicore__ inline void run_jobs(Args args) {
#ifdef MOE_SHARED
    int rows = static_cast<int>(args[8]);
    int count = (rows + M - 1) / M;
#else
#ifdef MOE_W13
    auto plan = ptr<int32_t>(args, 5);
#else
    auto plan = ptr<int32_t>(args, 6);
#endif
    dcci(plan, cache_line_t::SINGLE_CACHE_LINE);
    dsb(DSB_DDR);
    int count = plan[0];
#endif
    int worker = get_block_idx(args), workers = get_block_num(args);
    WeightPipe weights(nullptr, 0, 0);
    ResultPipe results(nullptr, RESULT_BASE, RESULT_BASE);
#if defined(__DAV_CUBE__)
    set_ctrl(sbitset0(get_ctrl(), pto::MAD_MODE_BIT));
    for (int bank = 0; bank < 2; ++bank) {
        auto ev = static_cast<event_t>(bank);
        set_flag(PIPE_M, PIPE_MTE1, ev);
        set_flag(PIPE_FIX, PIPE_M, ev);
        set_flag(PIPE_MTE1, PIPE_MTE2, ev);
#ifdef MOE_SHARED
        set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(2 + bank));
#endif
    }
#ifdef MOE_W13
    set_intra_block(PIPE_MTE1, 9);
    set_intra_block(PIPE_MTE1, 25);
#endif
#else
#if MOE_NZ && !defined(MOE_SHARED)
    Tables tables;
    TASSIGN(tables, TABLE);
    buildRoutedTables<Tables>(tables.data());
#endif
#endif
    // Adjacent clusters reuse the same expert's panels. All three participants walk the same plan.
    for (int index = worker; index < count; index += workers) {
#ifdef MOE_SHARED
        int start = index * M;
        Job job{0, start, rows - start < M ? rows - start : M, start};
#else
        Job job = job_at(plan, index);
#endif
#if defined(__DAV_CUBE__)
        project(args, job, weights, results);
#else
        feed(args, job, weights, results);
#endif
    }
#if defined(__DAV_CUBE__)
    for (int bank = 0; bank < 2; ++bank) {
        auto ev = static_cast<event_t>(bank);
        wait_flag(PIPE_M, PIPE_MTE1, ev);
        wait_flag(PIPE_FIX, PIPE_M, ev);
        wait_flag(PIPE_MTE1, PIPE_MTE2, ev);
#ifdef MOE_SHARED
        wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(2 + bank));
#endif
    }
#elif defined(MOE_W13)
    wait_intra_block(PIPE_MTE3, 9);
#endif
}
#endif
} // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    const auto ctrl = get_ctrl();
    set_atomic_none();
#if defined(__DAV_VEC__)
    set_ctrl(sbitset1(ctrl, 60));
    set_mask_norm();
    set_vector_mask(-1, -1);
#endif
#if defined(MOE_HISTOGRAM) || defined(MOE_ROUTE_SORT)
#ifdef MOE_HISTOGRAM
    constexpr int scalar = 2;
#else
    constexpr int scalar = 7;
#endif
    int active = args[scalar], shards = args[scalar + 1];
    for (int shard = get_block_idx(args); shard < shards; shard += get_block_num(args)) {
        int begin = active * shard / shards;
        int end = active * (shard + 1) / shards;
#ifdef MOE_HISTOGRAM
        histogram(args, shard, begin * TOPK, (end - begin) * TOPK);
#else
        route_sort(args, shard, shards, begin * TOPK, (end - begin) * TOPK);
#endif
        fence<PIPE_MTE3, PIPE_S>();
    }
#else
    run_jobs(args);
#endif
    pipe_barrier(PIPE_ALL);
    set_ctrl(ctrl);
}
