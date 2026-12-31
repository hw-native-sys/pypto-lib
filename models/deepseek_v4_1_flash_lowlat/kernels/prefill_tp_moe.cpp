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
constexpr int D = 5120, GROUP_ROWS = 256, TOPK = 6, E = MOE_EXPERTS;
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
constexpr int MAX_TILES = 32768 * TOPK / GROUP_ROWS + E;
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
    // Distribute the two-fragment jobs evenly before the shorter tails.
    int full = 0, tails = 0;
    if (shard == 0) {
        for (int expert = 0; expert < E; ++expert)
            tails += (ub<int32_t>(TOTAL)[expert] + GROUP_ROWS / 2 - 1) / GROUP_ROWS;
    }
    int routes = 0, slots = 0, scale_row = 0;
    for (int expert = 0; expert < E; ++expert) {
        int length = ub<int32_t>(TOTAL)[expert];
        offsets[expert] = routes;
        starts[expert] = slots;
        cursors[expert] = slots;
        slots += (local[expert] + 7) & ~7;
        if (shard == 0) {
            for (int row = 0; row < length; row += GROUP_ROWS) {
                int live = length - row < GROUP_ROWS ? length - row : GROUP_ROWS;
                int index = live > GROUP_ROWS / 2 ? ++full : ++tails;
                auto tile = desc + 4 * index;
                tile[0] = expert;
                tile[1] = routes + row;
                tile[2] = live;
                tile[3] = scale_row + row;
            }
            // Only the MX_A_ZZ scale stream has a 16-row expert alignment.
            scale_row += (length + 15) & ~15;
        }
        routes += length;
    }
    offsets[E] = routes;
    desc[0] = tails;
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
        write_gm(ptr<int32_t>(args, 6), desc, 4 * (tails + 1));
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
#if defined(MOE_W13) || defined(MOE_W2) || defined(MOE_SHARED_W2)
#ifdef MOE_W13
// Three columns stay in L0C across four K slabs. Keep all activation scales in L1.
constexpr int M = 128, K = D, N = 128, PACKET = 256, SLAB = 1280;
constexpr int DEPTH = 3, X_ROWS = M, X_BYTES = 2 * M * SLAB, ACC_SLOTS = 3;
constexpr int SW_SLOTS = ACC_SLOTS;
static_assert(D / SLAB == 4 && D % SLAB == 0 && SLAB == 5 * PACKET);
static_assert(PANELS % ACC_SLOTS != 1);
#elif defined(MOE_W2)
// All subtiles in a descriptor share a weight packet. Native W2 has wider columns.
constexpr int M = MOE_NZ ? 128 : 64, K = K2, N = N2, PACKET = K_PACKET, SLAB = K;
constexpr int DEPTH = 4, X_ROWS = GROUP_ROWS, X_BYTES = X_ROWS * K;
constexpr int ACC_SLOTS = GROUP_ROWS / M, SW_SLOTS = 2;
constexpr int COLS_PER_STEP = MOE_NZ ? 2 : 1;
static_assert(D % (COLS_PER_STEP * N) == 0 && (COLS_PER_STEP == 1 || K == PACKET));
#else
constexpr int M = 128, K = K2, N = 256, PACKET = 128, SLAB = K;
constexpr int DEPTH = 2, X_ROWS = M, X_BYTES = M * K, ACC_SLOTS = 2, SW_SLOTS = 2;
#endif
constexpr int PACKET_BYTES = PACKET * N, RESULT_BYTES = M / 2 * N * 4;
constexpr int X_BASE = DEPTH * PACKET_BYTES;
constexpr int SX_BASE = X_BASE + X_BYTES, SW_BASE = SX_BASE + X_ROWS * K / 32;
constexpr int SW_STRIDE = (K / 32 * N + 511) / 512 * 512;
static_assert(SW_BASE + SW_SLOTS * SW_STRIDE <= 512 * 1024);
static_assert(ACC_SLOTS * M * N * 4 <= 256 * 1024);
static_assert(GROUP_ROWS % M == 0 && M % 32 == 0);
#ifndef MOE_SHARED_W2
constexpr int RAW = PACKET_BYTES / 4;
constexpr int EXPANDED = ((PACKET / 2 + 1) * N + 511) / 512 * 512;
constexpr int RESULT_BASE = 2 * (RAW + EXPANDED);
using WeightPipe = TPipe<0, Direction::DIR_V2C, PACKET_BYTES, DEPTH>;
using ResultPipe = TPipe<2, Direction::DIR_C2V, RESULT_BYTES, 2>;
#endif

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

template <int Step, int Height>
__aicore__ inline void mad(Mat<M, SLAB>& x, ScaleA& sx, Mat<Height, N>& w, ScaleB& sw,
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
    TEXTRACT(a, x, 0, k % SLAB);
    TEXTRACT(sa, sx, 0, k / 32);
    if constexpr (Step == Height)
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

#ifndef MOE_W13
// Intermediates use compact payloads and independent M16-aligned MX_A_ZZ scales.
__aicore__ inline void load_hidden(Args args, int row, int scale_row, int live, int part) {
    using Input = Tile<TileType::Mat, F8, M, K, BLayout::ColMajor, -1, K, SLayout::RowMajor, 512>;
    Input x(live);
    ScaleA sx;
    TASSIGN(x, X_BASE + part * M * K);
    TASSIGN(sx, SX_BASE + part * M * K / 32);
    using Rows = Shape<1, 1, 1, -1, K>;
    using Pitch = pto::Stride<M * K, M * K, M * K, K, 1>;
    GlobalTensor<F8, Rows, Pitch> gx(ptr<F8>(args, 0) + row * K, Rows(live), Pitch{});
    using Frag = TileShape2D<E8, DYNAMIC, K / 32, Layout::MX_A_ZZ>;
    using Base = BaseShape2D<E8, M, K / 32, Layout::MX_A_ZZ>;
    GlobalTensor<E8, Frag, Base, Layout::MX_A_ZZ> gs(
        ptr<E8>(args, 1) + scale_row * (K / 32), Frag((live + 15) & ~15, K / 32), Base{});
    TLOAD(x, gx);
    TLOAD(sx, gs);
}
#endif

#ifdef MOE_SHARED_W2
template <int Height>
__aicore__ inline void shared_down_step(Args args, int col, int k, int step, Acc& acc, ScaleB& sw) {
    int slot = step & 1;
    auto ev = static_cast<event_t>(slot + 2);
    wait_flag(PIPE_MTE1, PIPE_MTE2, ev);
    Mat<Height, N> w;
    TASSIGN(w, slot * PACKET_BYTES);
    using NZ = GlobalTensor<F8, Shape<1, N / 32, Height / 16, 16, 32>,
                            pto::Stride<K * N, K * 32, 512, 32, 1>, Layout::NZ>;
    NZ panel(ptr<F8>(args, 2) + col * N * K + k * 32);
    TLOAD(w, panel);
    fence<PIPE_MTE2, PIPE_MTE1>(ev);
    Mat<M, K> x;
    ScaleA sx;
    TASSIGN(x, X_BASE);
    TASSIGN(sx, SX_BASE);
    mad<Height>(x, sx, w, sw, acc, k, 0, slot);
    set_flag(PIPE_MTE1, PIPE_MTE2, ev);
}

__aicore__ inline void shared_down(Args args) {
    constexpr int columns = D / N;
    const int rows = args[5], worker = get_block_idx(args), workers = get_block_num(args);
    const int jobs = (rows + M - 1) / M * columns;
    const int begin = jobs * worker / workers, end = jobs * (worker + 1) / workers;
    int step = 0;
    // Each worker owns a contiguous range of columns and retains X across the row block.
    for (int index = begin; index < end; ++index) {
        int row = index / columns * M, col = index % columns;
        int live = rows - row < M ? rows - row : M;
        int bank = index & 1;
        auto ev = static_cast<event_t>(bank);
        if (index == begin || col == 0) {
            if (index != begin)
                fence<PIPE_MTE1, PIPE_MTE2>();
            load_hidden(args, row, row, live, 0);
        }
        wait_flag(PIPE_MTE1, PIPE_MTE2, ev);
        ScaleB sw;
        TASSIGN(sw, SW_BASE + bank * SW_STRIDE);
        Scale<K / 32, N, Layout::MX_B_NN> scales(ptr<E8>(args, 3) + col * N * (K / 32));
        TLOAD(sw, scales);
        Acc acc;
        TASSIGN(acc, bank * M * N * 4);
        wait_flag(PIPE_FIX, PIPE_M, ev);
        for (int k = 0; k + PACKET <= K; k += PACKET)
            shared_down_step<PACKET>(args, col, k, step++, acc, sw);
        if constexpr (K % PACKET == 64)
            shared_down_step<64>(args, col, K - 64, step++, acc, sw);
        set_flag(PIPE_MTE1, PIPE_MTE2, ev);
        fence<PIPE_M, PIPE_FIX>(ev);
        Tile<TileType::Acc, float, M, N, BLayout::ColMajor, -1, N, SLayout::RowMajor, 1024> valid(live);
        TASSIGN(valid, bank * M * N * 4);
        using Rows = Shape<1, 1, 1, DYNAMIC, N>;
        using Pitch = pto::Stride<M * D, M * D, M * D, D, 1>;
        GlobalTensor<float, Rows, Pitch> out(ptr<float>(args, 4) + row * D + col * N, Rows(live), Pitch{});
        TSTORE(out, valid);
        set_flag(PIPE_FIX, PIPE_M, ev);
    }
}
#endif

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

#ifdef MOE_W13
__aicore__ inline void project(Args args, Job job, WeightPipe& weights, ResultPipe& results) {
    ScaleA sx;
    TASSIGN(sx, SX_BASE);
#ifdef MOE_SHARED
    using Frag = TileShape2D<E8, DYNAMIC, D / 32, Layout::MX_A_ND>;
    using Base = BaseShape2D<E8, M, D / 32, Layout::MX_A_ND>;
    GlobalTensor<E8, Frag, Base, Layout::MX_A_ND> src(
        ptr<E8>(args, 1) + job.row * (D / 32), Frag(job.length, D / 32), Base{});
    Tile<TileType::Mat, E8, M, D / 32, BLayout::RowMajor, -1, D / 32, SLayout::RowMajor, 32> live_sx(job.length);
    TASSIGN(live_sx, SX_BASE);
    TLOAD(live_sx, src);
#endif
    int step = 0;
    for (int base = 0; base < PANELS; base += ACC_SLOTS) {
        int width = PANELS - base < ACC_SLOTS ? PANELS - base : ACC_SLOTS;
        for (int i = 0; i < width; ++i) {
            int col = base + i;
            wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(i));
#ifdef MOE_SHARED
            if (K2 == 320 && col == PANELS - 1)
                shared_scales<32>(args, col, i);
            else
                shared_scales<64>(args, col, i);
#else
            ScaleB sw;
            TASSIGN(sw, SW_BASE + i * SW_STRIDE);
            auto addr = ptr<E8>(args, 3) + (job.expert * PANELS + col) * (K / 32 * N);
            Scale<K / 32, N, Layout::MX_B_NN> scales(addr);
            TLOAD(sw, scales);
#endif
        }
        fence<PIPE_MTE2, PIPE_MTE1>();
        for (int start = 0; start < K; start += SLAB) {
            int slot = (start / SLAB) & 1;
            Mat<M, SLAB> x;
            TASSIGN(x, X_BASE + slot * M * SLAB);
#ifdef MOE_SHARED
            // Shared rows are contiguous. Load directly into NZ on Cube.
            auto xev = static_cast<event_t>(slot + 5);
            wait_flag(PIPE_MTE1, PIPE_MTE2, xev);
            using Rows = Shape<1, 1, 1, DYNAMIC, SLAB>;
            using Pitch = pto::Stride<M * K, M * K, M * K, K, 1>;
            GlobalTensor<F8, Rows, Pitch> gx(ptr<F8>(args, 0) + job.row * K + start, Rows(job.length), Pitch{});
            Tile<TileType::Mat, F8, M, SLAB, BLayout::ColMajor, -1, SLAB, SLayout::RowMajor, 512> live_x(job.length);
            TASSIGN(live_x, X_BASE + slot * M * SLAB);
            TLOAD(live_x, gx);
            fence<PIPE_MTE2, PIPE_MTE1>(xev);
#else
            wait_intra_block(PIPE_MTE1, 8 + slot);
            wait_intra_block(PIPE_MTE1, 24 + slot);
#endif
            for (int i = 0; i < width; ++i) {
                auto ev = static_cast<event_t>(i);
                Acc acc;
                ScaleB sw;
                TASSIGN(acc, i * M * N * 4);
                TASSIGN(sw, SW_BASE + i * SW_STRIDE);
                if (start == 0)
                    wait_flag(PIPE_FIX, PIPE_M, ev);
                for (int k = start; k < start + SLAB; k += PACKET) {
                    Mat<PACKET, N> w;
#ifdef MOE_SHARED
                    int col = base + i;
                    int addr = (step & 1) * PACKET_BYTES;
                    auto wev = static_cast<event_t>(3 + (step & 1));
                    wait_flag(PIPE_MTE1, PIPE_MTE2, wev);
                    TASSIGN(w, addr);
                    if (K2 == 320 && col == PANELS - 1)
                        shared_strips<32>(args, col, k, addr);
                    else
                        shared_strips<64>(args, col, k, addr);
                    fence<PIPE_MTE2, PIPE_MTE1>(wev);
#else
                    TPOP<WeightPipe, Mat<PACKET, N>, BOTH>(weights, w);
#endif
                    mad<PACKET>(x, sx, w, sw, acc, k, 0, step++ & 1);
#ifdef MOE_SHARED
                    set_flag(PIPE_MTE1, PIPE_MTE2, wev);
#else
                    TFREE<WeightPipe, BOTH>(weights);
#endif
                }
                if (start + SLAB == K) {
                    set_flag(PIPE_MTE1, PIPE_MTE2, ev);
                    fence<PIPE_M, PIPE_FIX>(ev);
                    TPUSH<ResultPipe, Acc, BOTH>(results, acc);
                    set_flag(PIPE_FIX, PIPE_M, ev);
                }
            }
#ifdef MOE_SHARED
            set_flag(PIPE_MTE1, PIPE_MTE2, xev);
#else
            set_intra_block(PIPE_MTE1, 10 + slot);
            set_intra_block(PIPE_MTE1, 26 + slot);
#endif
        }
    }
#ifdef MOE_SHARED
    fence<PIPE_MTE1, PIPE_MTE2>();
#else
    set_intra_block(PIPE_MTE1, 12);
    set_intra_block(PIPE_MTE1, 28);
#endif
}
#elif defined(MOE_W2)
__aicore__ inline void down_fragment(Mat<PACKET, N>& w, int part, int col, int k, int slot,
                                    int& step, ResultPipe& results) {
    Mat<M, K> x;
    ScaleA sx;
    ScaleB sw;
    Acc acc;
    auto ev = static_cast<event_t>(slot);
    TASSIGN(x, X_BASE + part * M * K);
    TASSIGN(sx, SX_BASE + part * M * K / 32);
    TASSIGN(sw, SW_BASE + (col & 1) * SW_STRIDE);
    TASSIGN(acc, slot * M * N * 4);
    if (k == 0)
        wait_flag(PIPE_FIX, PIPE_M, ev);
    mad<128>(x, sx, w, sw, acc, k, 0, step++ & 1);
    if constexpr (PACKET == 320)
        mad<128>(x, sx, w, sw, acc, k + 128, 128, step++ & 1);
    mad<64>(x, sx, w, sw, acc, k + PACKET - 64, PACKET - 64, step++ & 1);
    if (k + PACKET == K) {
        fence<PIPE_M, PIPE_FIX>(ev);
        TPUSH<ResultPipe, Acc, BOTH>(results, acc);
        set_flag(PIPE_FIX, PIPE_M, ev);
    }
}

__aicore__ inline void project(Args args, Job job, WeightPipe& weights, ResultPipe& results) {
    constexpr int columns = D / N;
    int parts = (job.length + M - 1) / M;
    for (int p = 0; p < parts; ++p) {
        int live = job.length - p * M;
        load_hidden(args, job.row + p * M, job.scale_row + p * M, live < M ? live : M, p);
    }
    int step = 0;
    for (int col = 0; col < columns; col += COLS_PER_STEP) {
        for (int i = 0; i < COLS_PER_STEP; ++i) {
            int bank = (col + i) & 1;
            wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(bank));
            ScaleB sw;
            TASSIGN(sw, SW_BASE + bank * SW_STRIDE);
            auto base = ptr<E8>(args, 3) + (job.expert * columns + col + i) * (K / 32 * N);
            Scale<K / 32, N, Layout::MX_B_NN> gs(base);
            TLOAD(sw, gs);
        }
        fence<PIPE_MTE2, PIPE_MTE1>();
        for (int k = 0; k < K; k += PACKET) {
            Mat<PACKET, N> w, next;
            TPOP<WeightPipe, Mat<PACKET, N>, BOTH>(weights, w);
            if constexpr (COLS_PER_STEP == 2)
                TPOP<WeightPipe, Mat<PACKET, N>, BOTH>(weights, next);
            // Reuse each expanded packet for every row fragment before returning its credit.
            for (int p = 0; p < parts; ++p) {
                int slot = (col * parts + p * COLS_PER_STEP) % ACC_SLOTS;
                down_fragment(w, p, col, k, slot, step, results);
                if constexpr (COLS_PER_STEP == 2)
                    down_fragment(next, p, col + 1, k, slot + 1, step, results);
            }
            for (int i = 0; i < COLS_PER_STEP; ++i)
                TFREE<WeightPipe, BOTH>(weights);
        }
        for (int i = 0; i < COLS_PER_STEP; ++i)
            set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>((col + i) & 1));
    }
    fence<PIPE_MTE1, PIPE_MTE2>();
}
#endif
#endif

#if defined(__DAV_VEC__)
constexpr int WORK = RESULT_BASE + 2 * RESULT_BYTES + 512;
constexpr int META = 237 * 1024;
constexpr int TABLE = META + 1024;
using Tables = Vec<uint8_t, 1, 512>;
using Raw = Vec<uint8_t, 1, RAW>;
using Expanded = Tile<TileType::Vec, F8, PACKET / 2, N, BLayout::ColMajor, PACKET / 2, N,
                      SLayout::RowMajor, 512, PadValue::Null, CompactMode::RowPlusOne>;
using Result = Vec<float, M / 2, N>;
static_assert(TABLE + 512 <= 240 * 1024);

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
        constexpr uint16_t strips = Out::Cols / 32, blocks = Out::Rows / 16;
        for (uint16_t n = 0; n < strips; ++n) {
#pragma unroll 2
            for (uint16_t k = 0; k < blocks; ++k) {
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
constexpr int GATHER_BASE = WORK + 8192;
static_assert(GATHER_BASE <= META);
#ifndef MOE_SHARED
// Two UB banks decouple the next ND gather from conversion and the preceding L1 copy.
constexpr int ROWS = 16, DATA_BYTES = ROWS * SLAB, SCALE_BYTES = ROWS * (D / 32);
constexpr int GATHER_BYTES = 2 * DATA_BYTES + 2 * SCALE_BYTES + 512;
static_assert(GATHER_BASE + 2 * GATHER_BYTES <= META);

__aicore__ inline void gather(Args args, Job job, int lane, int start, int part, bool scales_needed) {
    int first = lane * (M / 2) + part * ROWS;
    int slot = (start / SLAB) & 1;
    if (part == 0)
        wait_intra_block(PIPE_MTE3, 10 + slot);
    if (first < job.length) {
        const int base = GATHER_BASE + (part & 1) * GATHER_BYTES;
        const int sf_base = base + 2 * DATA_BYTES;
        auto ev = static_cast<event_t>(5 + (part & 1));
        wait_flag(PIPE_V, PIPE_MTE2, ev);
        auto tokens = ub<int32_t>(META);
        for (int i = 0; i < ROWS && first + i < job.length; ++i) {
            int token = tokens[first + i];
            read_ub(ub<uint8_t>(base + i * SLAB), ptr<uint8_t>(args, 0) + token * D + start, SLAB);
            if (scales_needed)
                read_ub(ub<uint8_t>(sf_base + i * (D / 32)), ptr<uint8_t>(args, 1) + token * (D / 32), D / 32);
        }
        Vec<uint8_t, ROWS, SLAB> rows;
        Tile<TileType::Vec, uint8_t, ROWS, SLAB, BLayout::ColMajor, ROWS, SLAB, SLayout::RowMajor, 512> nz;
        TASSIGN(rows, base);
        TASSIGN(nz, base + DATA_BYTES);
        fence<PIPE_MTE2, PIPE_V>(ev);
        wait_flag(PIPE_MTE3, PIPE_V, ev);
        TMOV(nz, rows);
        if (scales_needed) {
            Vec<uint8_t, ROWS, D / 32> scales;
            Vec<uint8_t, 1, 512> tmp;
            Tile<TileType::Vec, uint8_t, ROWS, D / 32, BLayout::RowMajor, ROWS, D / 32, SLayout::RowMajor, 32> zz;
            TASSIGN(scales, sf_base);
            TASSIGN(zz, sf_base + SCALE_BYTES);
            TASSIGN(tmp, sf_base + 2 * SCALE_BYTES);
            TMOV(zz, scales, tmp);
        }
        set_flag(PIPE_V, PIPE_MTE2, ev);
        fence<PIPE_V, PIPE_MTE3>(ev);
        auto dst = (__cbuf__ uint8_t*)(uint64_t)(X_BASE + slot * M * SLAB + first * 32);
        copy_ubuf_to_cbuf(dst, ub<uint8_t>(base + DATA_BYTES), 0, SLAB / 32, ROWS, 0, M - ROWS);
        if (scales_needed) {
            auto sf = (__cbuf__ uint8_t*)(uint64_t)(SX_BASE + first * (D / 32));
            copy_ubuf_to_cbuf(sf, ub<uint8_t>(sf_base + SCALE_BYTES), 0, 1, SCALE_BYTES / 32, 0, 0);
        }
        set_flag(PIPE_MTE3, PIPE_V, ev);
    }
    if (part == M / (2 * ROWS) - 1)
        set_intra_block(PIPE_MTE3, 8 + slot);
}
#endif

__aicore__ inline void swiglu(Args args, Job job, int lane, int col, ResultPipe& results) {
    int slot = results.cons.tileIndex & 1;
    Result result;
    TPOP<ResultPipe, Result, BOTH>(results, result);
    for (int part = 0; part < M / 32; ++part) {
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
// NZ consumes two consecutive C2V slots and interleaves their rows in a pair of
// 32 x 320 work buffers. Native K320 has wider packets and one 32 x 256 work buffer.
constexpr int DRAIN_ROWS = M / (2 * COLS_PER_STEP), DRAIN_WIDTH = N * COLS_PER_STEP;
constexpr int DRAINS = WORK + 2 * RESULT_BYTES <= META ? 2 : 1;
constexpr int COEFF = META + GROUP_ROWS / 2 * sizeof(int32_t);
static_assert(WORK + DRAINS * RESULT_BYTES <= META);
static_assert(COEFF + GROUP_ROWS / 2 * sizeof(float) <= TABLE);
static_assert(DRAIN_ROWS * DRAIN_WIDTH * sizeof(float) == RESULT_BYTES);
static_assert(COLS_PER_STEP <= DRAINS);
using Panels = Vec<float, M / 2 * COLS_PER_STEP, N>;
using Weighted = Vec<float, DRAIN_ROWS, DRAIN_WIDTH>;
using Coeff = Vec<float, 1, M / 2>;

template <class Out, class In, class Weights>
__tf__ PTO_INTERNAL OP_NAME(TMUL) OP_TYPE(element_wise) void weight_rows(
    typename Out::TileDType __out__ dst, typename In::TileDType __in__ src,
    typename Weights::TileDType __in__ coefficients, uint16_t first, uint16_t rows) {
    auto out = (__ubuf__ float*)__cce_get_tile_ptr(dst);
    auto values = (__ubuf__ float*)__cce_get_tile_ptr(src);
    auto coeff = (__ubuf__ float*)__cce_get_tile_ptr(coefficients);
    __VEC_SCOPE__ {
        constexpr uint16_t panels = Out::Cols / In::Cols, width = In::Cols;
        for (uint16_t row = 0; row < rows; ++row) {
            vector_f32 weight;
            vlds(weight, coeff, first + row, BRC_B32);
#pragma unroll
            for (uint16_t panel = 0; panel < panels; ++panel) {
                uint32_t remaining = width;
#pragma unroll
                for (uint16_t col = 0; col < width; col += 64) {
                    auto mask = CreatePredicate<float>(remaining);
                    vector_f32 x, y;
                    vlds(x, values, (panel * Weights::Cols + first + row) * width + col, NORM);
                    vmul(y, x, weight, mask, MODE_ZEROING);
                    vsts(y, out, row * Out::Cols + panel * width + col, NORM_B32, mask);
                }
            }
        }
    }
}

__aicore__ inline void scatter(Args args, int live, int col, int part, ResultPipe& results) {
    int slot = results.cons.tileIndex & 1;
    // Pairs always begin at slot zero. Keep both slots until the final vector read.
    Panels panels;
    Coeff coeff;
    int offset = part * (M / 2) * 4;
    TASSIGN(panels, RESULT_BASE + slot * RESULT_BYTES);
    TASSIGN(coeff, COEFF + offset);
    for (int i = 0; i < COLS_PER_STEP; ++i) {
        Result result;
        TPOP<ResultPipe, Result, BOTH>(results, result);
    }
    for (int first = 0; first < live; first += DRAIN_ROWS) {
        int rows = live - first < DRAIN_ROWS ? live - first : DRAIN_ROWS;
        int bank = (slot + first / DRAIN_ROWS) % DRAINS;
        int work = WORK + bank * RESULT_BYTES;
        auto ev = static_cast<event_t>(4 + bank);
        Weighted weighted;
        TASSIGN(weighted, work);
        wait_flag(PIPE_MTE3, PIPE_V, ev);
        weight_rows<Weighted, Panels, Coeff>(weighted.data(), panels.data(), coeff.data(), first, rows);
        fence<PIPE_V, PIPE_MTE3>(ev);
        auto ids = ub<int32_t>(META + offset) + first;
        auto out = ptr<float>(args, 7) + col * N;
        for (int row = 0; row < rows; ++row)
            write_gm(out + ids[row] * D, ub<float>(work + row * DRAIN_WIDTH * 4), DRAIN_WIDTH);
        set_flag(PIPE_MTE3, PIPE_V, ev);
    }
    for (int i = 0; i < COLS_PER_STEP; ++i)
        TFREE<ResultPipe, BOTH>(results);
}
#endif

#ifndef MOE_SHARED
__aicore__ inline void begin_staging(event_t ev) {
    set_flag(PIPE_V, PIPE_MTE2, ev);
    set_flag(PIPE_MTE3, PIPE_V, ev);
}

__aicore__ inline void end_staging(event_t ev) {
    wait_flag(PIPE_V, PIPE_MTE2, ev);
    wait_flag(PIPE_MTE3, PIPE_V, ev);
}
#endif

__aicore__ inline void feed(Args args, Job job, WeightPipe& weights, ResultPipe& results) {
    int lane = get_sub_block_id(args);
#ifdef MOE_SHARED
    for (int col = 0; col < PANELS; ++col)
        swiglu(args, job, lane, col, results);
#elif defined(MOE_W13)
    read_ub(ub<int32_t>(META), ptr<int32_t>(args, 4) + job.row, job.length);
    fence<PIPE_MTE2, PIPE_S>();
    wait_intra_block(PIPE_MTE3, 12);
    for (int part = 0; part < M / (2 * ROWS); ++part)
        gather(args, job, lane, 0, part, true);
    for (int base = 0; base < PANELS; base += ACC_SLOTS) {
        int width = PANELS - base < ACC_SLOTS ? PANELS - base : ACC_SLOTS;
        for (int start = 0; start < K; start += SLAB) {
            bool last = start + SLAB == K;
            bool prefetch = !last || base + width < PANELS;
            for (int i = 0; i < width; ++i) {
                int col = base + i;
                auto panel = ptr<uint8_t>(args, 2) + (int64_t(job.expert) * PANELS + col) * (K * N / 2);
                // Issue the four gathers for the other L1 bank between weight packets.
                for (int packet = 0; packet < SLAB / PACKET; ++packet) {
                    int strip = lane * (K / PACKET) + start / PACKET + packet;
                    push_packet(weights, panel + strip * RAW);
                    if (prefetch && i < 2 && (packet & 1))
                        gather(args, job, lane, last ? 0 : start + SLAB, i * 2 + packet / 2, false);
                }
                if (last && i > 0)
                    swiglu(args, job, lane, col - 1, results);
            }
        }
        swiglu(args, job, lane, base + width - 1, results);
    }
#else
    constexpr int columns = D / N;
    int parts = (job.length + M - 1) / M;
    for (int p = 0; p < parts; ++p) {
        int first = p * M + lane * (M / 2);
        int live = job.length - first < M / 2 ? job.length - first : M / 2;
        if (live > 0) {
            int offset = p * (M / 2) * 4;
            read_ub(ub<int32_t>(META + offset), ptr<int32_t>(args, 4) + job.row + first, live);
            read_ub(ub<float>(COEFF + offset), ptr<float>(args, 5) + job.row + first, live);
        }
    }
    fence<PIPE_MTE2, PIPE_S>();
    fence<PIPE_MTE2, PIPE_V>();
    // K320 can queue the next panel group in the four-slot weight FIFO.
    constexpr int ahead = K == PACKET ? COLS_PER_STEP : 0;
    static_assert(2 * ahead <= DEPTH);
    for (int col = 0; col < columns + ahead; col += COLS_PER_STEP) {
        if (col < columns) {
            auto panel = ptr<uint8_t>(args, 2) + (int64_t(job.expert) * columns + col) * (K * N / 2);
            for (int packet = 0; packet < COLS_PER_STEP * (K / PACKET); ++packet)
                push_packet(weights, panel + (2 * packet + lane) * RAW);
        }
        if (col >= ahead) {
            for (int p = 0; p < parts; ++p) {
                int remaining = job.length - p * M - lane * (M / 2);
                scatter(args, remaining < M / 2 ? remaining : M / 2, col - ahead, p, results);
            }
        }
    }
    fence<PIPE_V, PIPE_MTE2>();
#endif
}
#endif

#if defined(__DAV_CUBE__)
// Pair every buffer-reuse event even when this worker has no descriptors.
template <bool Begin>
__aicore__ inline void pipeline_events() {
    for (int i = 0; i < 2; ++i) {
        auto ev = static_cast<event_t>(i);
        if constexpr (Begin)
            set_flag(PIPE_M, PIPE_MTE1, ev);
        else
            wait_flag(PIPE_M, PIPE_MTE1, ev);
    }
    for (int i = 0; i < ACC_SLOTS; ++i) {
        auto ev = static_cast<event_t>(i);
        if constexpr (Begin)
            set_flag(PIPE_FIX, PIPE_M, ev);
        else
            wait_flag(PIPE_FIX, PIPE_M, ev);
    }
#ifdef MOE_SHARED
    constexpr int buffers = SW_SLOTS + 4;
#elif defined(MOE_SHARED_W2)
    constexpr int buffers = SW_SLOTS + 2;
#else
    constexpr int buffers = SW_SLOTS;
#endif
    for (int i = 0; i < buffers; ++i) {
        auto ev = static_cast<event_t>(i);
        if constexpr (Begin)
            set_flag(PIPE_MTE1, PIPE_MTE2, ev);
        else
            wait_flag(PIPE_MTE1, PIPE_MTE2, ev);
    }
}
#endif

__aicore__ inline void run_jobs(Args args) {
#if defined(__DAV_CUBE__)
    set_ctrl(sbitset0(get_ctrl(), pto::MAD_MODE_BIT));
    pipeline_events<true>();
#endif
#ifdef MOE_SHARED_W2
    shared_down(args);
#else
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
#if defined(MOE_W13) && !defined(MOE_SHARED)
    // Two activation banks (10,11) and one scale bank (12), with one signal per lane.
    for (int i = 10; i <= 12; ++i) {
        set_intra_block(PIPE_MTE1, i);
        set_intra_block(PIPE_MTE1, i + 16);
    }
#endif
#else
#ifndef MOE_SHARED
#if MOE_NZ
    Tables tables;
    TASSIGN(tables, TABLE);
    buildRoutedTables<Tables>(tables.data());
#endif
    begin_staging(EVENT_ID0);
    begin_staging(EVENT_ID1);
#ifdef MOE_W13
    begin_staging(EVENT_ID5);
    begin_staging(EVENT_ID6);
#else
    // Atomic mode applies to GM destinations only. Weight TPUSH targets L1.
    asc_set_atomic_add_float();
    for (int i = 0; i < DRAINS; ++i)
        set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(4 + i));
#endif
#endif
#ifdef MOE_W13
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
#endif
#endif
    // One descriptor owns up to 256 contiguous rows of a single expert.
    for (int index = worker; index < count; index += workers) {
#ifdef MOE_SHARED
        int start = index * M;
        Job group{0, start, rows - start < M ? rows - start : M, start};
#else
        Job group = job_at(plan, index);
#endif
#ifdef MOE_W13
        constexpr int stride = M;
#else
        constexpr int stride = GROUP_ROWS;
#endif
        for (int first = 0; first < group.length; first += stride) {
            int left = group.length - first;
            Job job{group.expert, group.row + first, left < stride ? left : stride, group.scale_row + first};
#if defined(__DAV_CUBE__)
            project(args, job, weights, results);
#else
            feed(args, job, weights, results);
#endif
        }
    }
#if defined(__DAV_VEC__)
#ifdef MOE_W13
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
#ifndef MOE_SHARED
    for (int i = 10; i <= 12; ++i)
        wait_intra_block(PIPE_MTE3, i);
    end_staging(EVENT_ID5);
    end_staging(EVENT_ID6);
#endif
#else
    for (int i = 0; i < DRAINS; ++i)
        wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(4 + i));
    fence<PIPE_MTE3, PIPE_S>();
    asc_disable_dma_atomic();
#endif
#ifndef MOE_SHARED
    end_staging(EVENT_ID0);
    end_staging(EVENT_ID1);
#endif
#endif
#endif
#if defined(__DAV_CUBE__)
    pipeline_events<false>();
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
