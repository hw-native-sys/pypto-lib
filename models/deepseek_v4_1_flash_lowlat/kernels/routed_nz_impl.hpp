// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

// The three entry points supply their argument indices and FP8 payload offsets.
#include "dspark_width.hpp"
#define MEGA_SYNC_ONLY
#include "mega_tp8_args.hpp"
#undef MEGA_SYNC_ONLY
#include <cstdint>
#include <pto/pto-inst.hpp>
#include "tensor.h"
#include "intrinsic.h"
#include "routed_nz_vf.hpp"

using namespace pto;
namespace {
using F8 = float8_e4m3_t;
using E8 = float8_e8m0_t;
#ifdef GROUP_DRAFT_MOE
using Args = draft_group::Layer<true>;
#elif defined(PAIRED_FFN)
using Args = reuse_pair::LayerArgs;
#else
using Args = __gm__ int64_t*;
#endif
template <class T> __aicore__ inline __gm__ T* data(Args args, Arg arg) {
#ifdef GROUP_DRAFT_MOE
    if (arg >= NORM_WEIGHT && arg <= S3_SHARED) {
        auto table = draft_group::weights(args, draft_group::Workspace, args.layer);
        return reinterpret_cast<__gm__ T*>(table[arg - NORM_WEIGHT]);
    }
    auto tensor = reinterpret_cast<__gm__ Tensor*>(args[arg]);
    if (arg >= ATTN_PRE && arg <= ATTN_COMB) {
        auto mix = reinterpret_cast<__gm__ float*>(tensor->buffer.addr) + tensor->start_offset;
        return reinterpret_cast<__gm__ T*>(mix + (arg - ATTN_PRE) * 16 * 4);
    }
#elif defined(PAIRED_FFN)
    if (arg >= NORM_WEIGHT && arg <= S3_SHARED) {
        const int layer = static_cast<int>(args[EPOCH]) / 2 - 1;
        return reinterpret_cast<__gm__ T*>(reuse_pair::weights(args, WORKSPACE, layer)[arg - NORM_WEIGHT]);
    }
    if (arg >= ATTN_PRE && arg <= ATTN_COMB) {
        if (args.source) {
            auto mix = reinterpret_cast<__gm__ Tensor*>(args[reuse_pair::SourceMix]);
            auto base = reinterpret_cast<__gm__ float*>(mix->buffer.addr) + mix->start_offset;
            return reinterpret_cast<__gm__ T*>(base + (arg - ATTN_PRE) * 16 * 4);
        }
        auto mix = reuse_pair::workspace(args, WORKSPACE) + reuse_pair::MixOffset;
        return reinterpret_cast<__gm__ T*>(mix + (arg - ATTN_PRE) * 256);
    }
    const int index = arg == X_HC_IN ? 28 : static_cast<int>(arg);
    auto tensor = reinterpret_cast<__gm__ Tensor*>(args[index]);
#else
    auto tensor = reinterpret_cast<__gm__ Tensor*>(args[arg]);
#endif
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

template <class T, int R, int C, int Pitch = C>
using ND = GlobalTensor<T, Shape<1, 1, 1, R, C>, pto::Stride<R * Pitch, R * Pitch, R * Pitch, Pitch, 1>>;
template <int R, int C, Layout L>
using Scale = GlobalTensor<E8, TileShape2D<E8, R, C, L>, BaseShape2D<E8, R, C, L>, L>;
template <int R, int C> using Mat = Tile<TileType::Mat, F8, R, C, BLayout::ColMajor, R, C, SLayout::RowMajor, 512>;
template <int K>
using ScaleA = Tile<TileType::Mat, E8, 16, K / 32, BLayout::RowMajor, 16, K / 32, SLayout::RowMajor, 32>;
template <int K, int N>
using ScaleB = Tile<TileType::Mat, E8, K / 32, N, BLayout::ColMajor, K / 32, N, SLayout::ColMajor, 32>;
template <int N> using Acc = Tile<TileType::Acc, float, 16, N, BLayout::ColMajor, 16, N, SLayout::RowMajor, 1024>;
template <class T, int R, int C> using Vec = Tile<TileType::Vec, T, R, C>;

// Routed W2 reuses the W13 ring after publish(). Shared W2 replaces retired X packets.
constexpr int W13_BYTES = 256 * 128;
constexpr int W13_GROUP = 4, W13_DEPTH = 3, W13_CHUNK = W13_GROUP * W13_BYTES;
constexpr int W13_GROUPS = 5120 / (256 * W13_GROUP);
constexpr int X_BASE = W13_DEPTH * W13_CHUNK;
constexpr int SX_BASE = X_BASE + 16 * 5120;
constexpr int SB_BASE = SX_BASE + 16 * 160;
constexpr int S13_BYTES = 160 * 128;
constexpr int ACC_STRIDE = 16384;
constexpr int W2_DEPTH = 6, W2_BANKS = 6;
constexpr int W2_BYTES = 320 * 160, W2_X_BYTES = 16 * 320;
// Each K=7 W13 job stores one 32-byte MX scale block in the spare
// columns of a distinct row. The original 16 x 320 slot holds all eight
// rows at a 384-byte pitch. A single ND-to-NZ load puts those five scale
// blocks immediately after the ten activation blocks in L1.
constexpr bool PACK_W2 = PRELOADED && dspark::WIDTH == 7;
constexpr int PACKED_Y_PITCH = 384;
constexpr int Y_PITCH = PACK_W2 ? PACKED_Y_PITCH : 320;
constexpr int W2_INPUT_STRIDE = PACK_W2 ? W2_X_BYTES + 512 : W2_X_BYTES;
static_assert(8 * PACKED_Y_PITCH <= W2_X_BYTES && PACKED_Y_PITCH >= 320 + 32);
constexpr int W2_BASE = 0;
constexpr int W2_X_BASE = W2_BASE + W2_DEPTH * W2_BYTES;
constexpr int W2_SX_BASE = W2_X_BASE + W2_BANKS * W2_X_BYTES;
constexpr int W2_SB_BASE = W2_SX_BASE + W2_BANKS * 512;
constexpr int W2_SHARED_BASE = X_BASE;
constexpr int W2_SHARED_SB = W2_SHARED_BASE + W2_BYTES;
constexpr int W2_SHARED_X = W2_SHARED_SB + 2048;
constexpr int W2_SHARED_SX = W2_SHARED_X + W2_X_BYTES;
static_assert(W13_GROUPS == 5 && X_BASE == 393216 && SX_BASE == 475136 && SB_BASE == 477696);
static_assert(SB_BASE + 2 * S13_BYTES == 518656 && SB_BASE + 2 * S13_BYTES <= 512 * 1024);
static_assert(W2_SB_BASE + W2_BANKS * 2048 == 353280 && W2_SB_BASE + W2_BANKS * 2048 <= W2_SHARED_BASE);
static_assert(!PACK_W2 || W2_X_BASE + W2_BANKS * W2_INPUT_STRIDE == W2_SB_BASE);
static_assert(W2_SHARED_SX + 512 == 452096 && W2_SHARED_SX + 512 <= X_BASE + 16 * 4096);
static_assert(16 * 160 * sizeof(float) <= ACC_STRIDE);

// A5 C2V slot sizes are per lane. The first result can arrive while finish_gate is still live.
constexpr int W13_RAW_BYTES = W13_CHUNK / 4, W13_EXPAND_BYTES = W13_CHUNK / 2;
constexpr int W13_EXPAND_BASE = 2 * W13_RAW_BYTES;
constexpr int Y_PIPE_BASE = W13_EXPAND_BASE + 2 * W13_EXPAND_BYTES;
constexpr int OUT_ROWS = PRELOADED ? 8 : 16;
constexpr int Y_BYTES = OUT_ROWS * 128 * sizeof(float);
constexpr int GATE_BASE = Y_PIPE_BASE + 2 * Y_BYTES;
constexpr int PER_LANE = OUT_ROWS / 2;
constexpr int OUT_DEPTH = PRELOADED ? 6 : 4;
constexpr int OUT_BYTES = PER_LANE * 160 * sizeof(float);
constexpr int OUT_PIPE_BASE = 221184;
constexpr int OUT_PIPE_END = OUT_PIPE_BASE + OUT_DEPTH * OUT_BYTES;
static_assert(W13_EXPAND_BASE == 65536 && Y_PIPE_BASE == 196608 && GATE_BASE <= 212992);
static_assert(OUT_PIPE_END <= 240 * 1024);
using W13Pipe = TPipe<0, Direction::DIR_V2C, W13_CHUNK, W13_DEPTH, 2, false>;
using YPipe = TPipe<2, Direction::DIR_C2V, Y_BYTES, 2, 2, true>;
using W2Pipe = TPipe<4, Direction::DIR_V2C, W2_BYTES, W2_DEPTH, 2, false>;
using OutPipe = TPipe<6, Direction::DIR_C2V, OUT_BYTES, OUT_DEPTH, 2, false>;
static_assert(W13Pipe::SyncPeriod == 1 && W2Pipe::SyncPeriod == 3);
static_assert(OutPipe::SyncPeriod == OUT_DEPTH / 2);
constexpr auto BOTH = TileSplitAxis::TILE_UP_DOWN;
constexpr auto ONE = TileSplitAxis::TILE_NO_SPLIT;

#ifdef PAIRED_FFN
constexpr bool SPLIT_TAIL = dspark::WIDTH == 7;
#else
constexpr bool SPLIT_TAIL = false;
#endif

// Leave the first six experts complete in wave zero. When all full
// panels and these three twins fit before the final wave, give each
// remaining expert a 64-column job instead of leaving half the grid idle.
__aicore__ inline int single_tail_start(int used) {
#ifdef PAIRED_FFN
    const int full = 4 * used;
    const int boundary = (full + (used + 1) / 2) & ~31;
    const int first = 2 * (boundary - full);
    if (first >= 6 && first < used && used - first <= 32)
        return first;
#endif
    return used;
}

__aicore__ inline int w13_jobs(int used) {
    const int paired = single_tail_start(used);
    return 4 * used + (paired + 1) / 2 + used - paired;
}

// Twin panels issue four scale loads and two gate stores. Swap the tail
// with a run of full panels starting just after the last partial wave
// on the second pass. W2 still reads the original expert slot order.
__aicore__ inline int w13_panel_order(int job, int used) {
    if constexpr (dspark::WIDTH == 7 && PRELOADED) {
        constexpr int clusters = 32;
        const int twins = (used + 1) / 2;
        const int full = 4 * used;
        const int paired = single_tail_start(used);
        if (paired < used) {
            if (job < 29)
                return job;
            if (job < 32)
                return full + job - 29;
            const int boundary = full + paired / 2;
            // Negative indices encode the complement of a single slot.
            if (job >= boundary)
                return ~(paired + job - boundary);
            return job < full + 3 ? job - 3 : job;
        }
        const int first = clusters + (full + twins) % clusters;
        if (first + twins <= full) {
            // Complete the first six experts in wave zero without moving
            // preloaded jobs 0..23. Jobs 29..31 trade with the first three twins.
            if (used >= 16) {
                if (job >= 29 && job < 32)
                    return full + job - 29;
                if (job >= first && job < first + 3)
                    return 29 + job - first;
            }
            if (job >= full)
                return first + job - full;
            if (job >= first && job < first + twins)
                return full + job - first;
        }
    }
    return job;
}

// All workers consume the first gate result during their second job.
__aicore__ inline bool split_y_release(int used, int workers) {
    static_assert(W2_DEPTH == 6 && W2_BANKS == W2_DEPTH);
    return PACK_W2 && workers == 32 && used >= 16;
}

__aicore__ inline int full_w13_panel(Args args, int job) {
    return data<int32_t>(args, IDS)[job / 4] * 5 + job % 4;
}

__aicore__ inline void twin_w13_panels(Args args, int job, int used, int& p0, int& p1) {
    int s0 = 2 * (job - 4 * used);
    // Duplicate the final odd slot on input. Only its first half is published.
    int s1 = s0 + 1 < used ? s0 + 1 : s0;
    auto ids = data<int32_t>(args, IDS);
    p0 = ids[s0] * 5 + 4;
    p1 = ids[s1] * 5 + 4;
}

// Fine-grained FFTS and intra-cluster ticket map for routed/shared MoE kernels.
// AIV FFTS [3..8, 14..15] (disjoint from Reuse/DSpark attention FFTS), AIC FFTS [0, 11, 14].
// Intra-block [0..7] owned by W13Pipe/YPipe/W2Pipe/OutPipe; [8..15] (+16 for AIV1) used below.
constexpr uint16_t MOE_AIV_ROUTE_DONE = 3;
constexpr uint16_t MOE_AIV_PLAN_DONE = 4;
constexpr uint16_t MOE_AIV_SHARED_X_DONE = 5;
constexpr uint16_t MOE_AIV_W13_Y_DONE = 6;
constexpr uint16_t MOE_AIV_BF16_NORM_DONE = 7;
constexpr uint16_t MOE_AIV_Y_PREFIX = 8;
constexpr uint16_t MOE_AIV_MESH_DONE = 14;
constexpr uint16_t MOE_AIV_NORM_DONE = 15;
constexpr uint16_t MOE_AIC_GATE_DONE = 0;
constexpr uint16_t MOE_AIC_SHARED_DONE = 11;
constexpr uint16_t MOE_AIC_HC_DONE = 14;
constexpr int MOE_LOCAL_RESIDUAL_READY = 8; // V0 -> C (HC clusters 22..25 only)
constexpr int MOE_LOCAL_BF16_NORM_READY = 8; // V0 -> C (Gate clusters 0..11 only, disjoint from 22..25)
constexpr int MOE_LOCAL_NORM_READY = 9;     // V0 -> C (all 32 clusters)
constexpr int MOE_LOCAL_GATE_READY = 10;    // C -> V0 (all 32 clusters, drained before route_row)
constexpr int MOE_LOCAL_ROUTE_READY = 10;   // V0 -> C (clusters 0..23 only, strictly after GATE_READY drained)
constexpr int MOE_LOCAL_SHARED_READY = 10;  // C -> V1 (all 32 clusters, +16 on C)
constexpr int MOE_LOCAL_PLAN_READY = 11;    // V0 -> C (all 32 clusters)
constexpr int MOE_LOCAL_HC_READY = 11;      // C -> V1 (all 32 clusters, +16 on C)
constexpr int MOE_LOCAL_SHARED_X_READY = 12; // V0 -> C (all 32 clusters)
constexpr int MOE_LOCAL_W13_L1_FREE = 13;   // C -> V0 & V1 (all 32 clusters, 13 & 29)
constexpr int MOE_LOCAL_Y_REMAINDER = 13;   // V0 -> C (disjoint from ROUTE_READY = 10 on PIPE_S)
constexpr int MOE_LOCAL_Y_READY = 15;       // V0 -> C (all 32 clusters)
static_assert(MOE_AIV_ROUTE_DONE > mega_sync::AIV_NORM_DONE && MOE_AIV_BF16_NORM_DONE < 16);
static_assert(MOE_LOCAL_RESIDUAL_READY >= 8 && MOE_LOCAL_Y_READY < 16);
static_assert(MOE_LOCAL_W13_L1_FREE != 14 && MOE_LOCAL_Y_READY != 14);

#if defined(__DAV_CUBE__)
template <int FullK, int BRows, int K, int N, bool Init>
__aicore__ inline void multiply(Mat<16, FullK>& x, ScaleA<FullK>& sx, Mat<BRows, N>& w, ScaleB<FullK, N>& sw,
                                Acc<N>& result, int k, int wk, int bank) {
    Tile<TileType::Left, F8, 16, K, BLayout::ColMajor, 16, K, SLayout::RowMajor, 512> a;
    Tile<TileType::Right, F8, K, N, BLayout::RowMajor, K, N, SLayout::ColMajor, 512> b;
    Tile<TileType::ScaleLeft, E8, 16, K / 32, BLayout::RowMajor, 16, K / 32, SLayout::RowMajor, 32> sa;
    Tile<TileType::ScaleRight, E8, K / 32, N, BLayout::ColMajor, K / 32, N, SLayout::ColMajor, 32> sb;
    TASSIGN(a, bank * (K >= 320 ? 8192 : 4096));
    TASSIGN(b, bank * 32768);
    // L0 scale bank pitches use physical MX storage, including alignment padding.
    TASSIGN(sa, bank * (K >= 320 ? 512 : 256));
    TASSIGN(sb, bank * 2048);
    auto flag = static_cast<event_t>(bank);
    wait_flag(PIPE_M, PIPE_MTE1, flag);
    TEXTRACT(a, x, 0, k);
    TEXTRACT(sa, sx, 0, k / 32);
    if constexpr (K == BRows)
        TMOV(b, w);
    else
        TEXTRACT(b, w, wk, 0);
    TEXTRACT(sb, sw, k / 32, 0);
    set_flag(PIPE_MTE1, PIPE_M, flag);
    wait_flag(PIPE_MTE1, PIPE_M, flag);
    if constexpr (Init)
        TMATMUL_MX(result, a, sa, b, sb);
    else
        TMATMUL_MX(result, result, a, sa, b, sb);
    set_flag(PIPE_M, PIPE_MTE1, flag);
}

template <int K, int N>
__aicore__ inline void load_panel(Args args, Arg w, Arg s, int col, int base, int scales) {
    Mat<K, N> weight;
    ScaleB<K, N> scale;
    TASSIGN(weight, base);
    TASSIGN(scale, scales);
    GlobalTensor<F8, Shape<1, N / 32, K / 16, 16, 32>, pto::Stride<K * N, K * 32, 512, 32, 1>,
                 Layout::NZ> gm(data<F8>(args, w) + col * K);
    Scale<K / 32, N, Layout::MX_B_NN> gs(data<E8>(args, s) + col * (K / 32));
    if constexpr (PRELOADED) {
        TLOAD<pto::TLoadL2Hint::NotAllocKeep>(weight, gm);
        TLOAD<pto::TLoadL2Hint::NotAllocKeep>(scale, gs);
    } else {
        TLOAD(scale, gs);
        TLOAD<pto::TLoadL2Hint::NotAllocKeep>(weight, gm);
    }
}

__aicore__ inline void load_shared_w2(Args args, int panel) {
    load_panel<320, 160>(args, SHARED_W, SHARED_SW, panel * 160, W2_SHARED_BASE, W2_SHARED_SB);
}

template <class Activation>
__aicore__ inline void bind_w2_inputs(Activation& a, ScaleA<320>& sa, ScaleB<320, 160>& sb, int bank) {
    TASSIGN(a, bank < 0 ? W2_SHARED_X : W2_X_BASE + bank * W2_INPUT_STRIDE);
    constexpr int scale_base = PACK_W2 ? W2_X_BASE + W2_X_BYTES : W2_SX_BASE;
    TASSIGN(sa, bank < 0 ? W2_SHARED_SX : scale_base + bank * (PACK_W2 ? W2_INPUT_STRIDE : 512));
    TASSIGN(sb, bank < 0 ? W2_SHARED_SB : W2_SB_BASE + bank * 2048);
}

__aicore__ inline void load_w2_s2(Args args, int panel, int slot) {
    const int bank = slot % W2_BANKS;
    ScaleB<320, 160> sb;
    TASSIGN(sb, W2_SB_BASE + bank * 2048);
    int expert = data<int32_t>(args, IDS)[slot];
    Scale<10, 160, Layout::MX_B_NN> gsb(data<E8>(args, S2) + (expert * 32 + panel) * 1600);
    TLOAD<pto::TLoadL2Hint::NotAllocKeep>(sb, gsb);
}

__aicore__ inline void load_w2_inputs(Args args, int panel, int slot, bool load_s2 = true) {
    const bool shared = slot < 0;
    const int bank = slot % W2_BANKS;
    // Preloaded kernels have at most eight live rows. TLOAD uses valid rows for N
    // and physical rows for the NZ pitch between 32-column blocks.
    Tile<TileType::Mat, F8, 16, 320, BLayout::ColMajor, OUT_ROWS, 320, SLayout::RowMajor, 512> a;
    ScaleA<320> sa;
    ScaleB<320, 160> sb;
    bind_w2_inputs(a, sa, sb, bank);
    auto src = shared ? data<F8>(args, SHARED_X) + SHARED_X_OFFSET : data<F8>(args, Y) + Y_OFFSET + slot * W2_X_BYTES;
    if (PACK_W2 && !shared) {
        // The last 32-column block supplies five rows of MX scales in L1.
        using Combined = Tile<TileType::Mat, F8, 16, 352, BLayout::ColMajor, 8, 352, SLayout::RowMajor, 512>;
        Combined packet;
        TASSIGN(packet, W2_X_BASE + bank * W2_INPUT_STRIDE);
        ND<F8, 8, 352, PACKED_Y_PITCH> gate(src);
        TLOAD(packet, gate);
    } else {
        ND<F8, OUT_ROWS, 320> ga(src);
        TLOAD(a, ga);
        Scale<16, 10, Layout::MX_A_ZZ> gsa(shared ? data<E8>(args, SHARED_SX) : data<E8>(args, SY) + slot * 160);
        TLOAD(sa, gsa);
    }
    if (!shared && load_s2) {
        int expert = data<int32_t>(args, IDS)[slot];
        Scale<10, 160, Layout::MX_B_NN> gsb(data<E8>(args, S2) + (expert * 32 + panel) * 1600);
        TLOAD<pto::TLoadL2Hint::NotAllocKeep>(sb, gsb);
    }
    set_flag(PIPE_MTE2, PIPE_MTE1, shared ? EVENT_ID6 : static_cast<event_t>(bank));
}

// The input load posts event 6 after all four shared transfers on MTE2.
// When wait_shared_x is true, load_shared_w2 overlaps with shared_swiglu before
// MTE2 waits on MOE_LOCAL_SHARED_X_READY for SHARED_X / SHARED_SX.
__aicore__ inline void stage_shared_w2(Args args, int panel, bool wait_shared_x = false) {
    load_shared_w2(args, panel);
    if constexpr (PRELOADED) {
        if (wait_shared_x)
            mega_sync::aic_wait_aiv0<MOE_LOCAL_SHARED_X_READY, PIPE_MTE2>();
    }
    load_w2_inputs(args, panel, -1);
}

using W2Left = Tile<TileType::Left, F8, 16, 320, BLayout::ColMajor, 16, 320, SLayout::RowMajor, 512>;
using W2LeftScale = Tile<TileType::ScaleLeft, E8, 16, 10, BLayout::RowMajor, 16, 10, SLayout::RowMajor, 32>;

// Split on a 32-column FP8 NZ boundary so both L0B banks use native
// transposed extracts. Preserve contiguous column order in the accumulator.
template <int Half>
__aicore__ inline void w2_half(W2Left& a, W2LeftScale& sa, Mat<320, 160>& w, ScaleB<320, 160>& sw, int acc_base) {
    constexpr int width = Half == 0 ? 96 : 64;
    constexpr int col = Half == 0 ? 0 : 96;
    static_assert(320 * width <= 32768 && 10 * width <= 2048);
    Tile<TileType::Right, F8, 320, width, BLayout::RowMajor, 320, width, SLayout::ColMajor, 512> b;
    Tile<TileType::ScaleRight, E8, 10, width, BLayout::ColMajor, 10, width, SLayout::ColMajor, 32> sb;
    Acc<width> result;
    TASSIGN(b, Half * 32768);
    TASSIGN(sb, Half * 2048);
    TASSIGN(result, acc_base + col * 16 * sizeof(float));
    auto ev = static_cast<event_t>(Half);
    TExtractToB<decltype(b), Mat<320, 160>, true, false>(b.data(), w.data(), 0, col);
    TEXTRACT(sb, sw, 0, col);
    set_flag(PIPE_MTE1, PIPE_M, ev);
    wait_flag(PIPE_MTE1, PIPE_M, ev);
    TMATMUL_MX(result, a, sa, b, sb);
    set_flag(PIPE_M, PIPE_MTE1, ev);
}

template <int Base = X_BASE>
__aicore__ inline void load_x(Args args, Mat<16, 5120>& x, ScaleA<5120>& sx, bool row_scales = false) {
    TASSIGN(x, Base);
    TASSIGN(sx, Base + 16 * 5120);
    // Match W2's eight-row transfer while preserving the 16-row NZ pitch in L1.
    Tile<TileType::Mat, F8, 16, 5120, BLayout::ColMajor, OUT_ROWS, 5120, SLayout::RowMajor, 512> live;
    TASSIGN(live, Base);
    ND<F8, OUT_ROWS, 5120> gx(data<F8>(args, X));
    Scale<16, 160, Layout::MX_A_ZZ> gsx(data<E8>(args, SX));
    TLOAD(live, gx);
    if (row_scales) {
        mega_sync::load_hc_row_scales<Base + 16 * 5120>(data<E8>(args, SX));
    } else {
        TLOAD(sx, gsx);
    }
}

__aicore__ inline void load_s13_quarter(__gm__ E8* src, int dst) {
    ScaleB<5120, 32> sw;
    TASSIGN(sw, dst);
    Scale<160, 32, Layout::MX_B_NN> gsw(src);
    TLOAD<pto::TLoadL2Hint::NotAllocKeep>(sw, gsw);
}

__aicore__ inline void load_s13(Args args, int job, int used, int bank) {
    job = w13_panel_order(job, used);
    auto scales = data<E8>(args, S13);
    int dst = SB_BASE + bank * S13_BYTES;
    if (SPLIT_TAIL && job < 0) {
        const int panel = data<int32_t>(args, IDS)[~job] * 5 + 4;
        const int quarter = 160 * 32;
        auto src = scales + panel * S13_BYTES;
        load_s13_quarter(src, dst);
        load_s13_quarter(src + 2 * quarter, dst + quarter);
    } else if (job < 4 * used) {
        int panel = full_w13_panel(args, job);
        ScaleB<5120, 128> sw;
        TASSIGN(sw, dst);
        Scale<160, 128, Layout::MX_B_NN> gsw(scales + panel * S13_BYTES);
        TLOAD<pto::TLoadL2Hint::NotAllocKeep>(sw, gsw);
    } else {
        // MX_B_NN stores contiguous 16-column blocks. Take two per gate or up strip.
        constexpr int Q = 160 * 32;
        static_assert(4 * Q == S13_BYTES && Q % 512 == 0 && SB_BASE % 512 == 0);
        int p0, p1;
        twin_w13_panels(args, job, used, p0, p1);
        auto src0 = scales + p0 * S13_BYTES;
        auto src1 = scales + p1 * S13_BYTES;
        load_s13_quarter(src0, dst);
        load_s13_quarter(src1, dst + Q);
        load_s13_quarter(src0 + 2 * Q, dst + 2 * Q);
        load_s13_quarter(src1 + 2 * Q, dst + 3 * Q);
    }
    set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(bank));
}

template <int K>
using W13Left = Tile<TileType::Left, F8, 16, K, BLayout::ColMajor, 16, K, SLayout::RowMajor, 512>;
template <int K>
using W13LeftScale = Tile<TileType::ScaleLeft, E8, 16, K / 32, BLayout::RowMajor, 16, K / 32, SLayout::RowMajor, 32>;

constexpr int A_STEP = 16 * 256, SA_STEP = A_STEP / 16;
static_assert(W13Left<1024>::StorageBytes == 16384 && W13LeftScale<1024>::StorageBytes == 512);
static_assert(W13LeftScale<256>::StorageBytes == 128 && SA_STEP == 256);
static_assert(16 * A_STEP <= PTO_L0A_SIZE_BYTES && 16 * SA_STEP <= PTO_SCALELEFT_SIZE_BYTES);
static_assert(A_STEP % PTO_L0A_ALIGN_BYTES == 0 && SA_STEP % PTO_L0A_ALIGN_BYTES == 0);

__aicore__ inline int resident_step(int k) {
    return k >= 16 ? k - 8 : k;
}

__aicore__ inline void load_a_packet(Mat<16, 5120>& x, ScaleA<5120>& sx, int k) {
    W13Left<1024> a;
    int step = resident_step(k);
    TASSIGN(a, step * A_STEP);
    TEXTRACT(a, x, 0, k * 256);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        W13LeftScale<256> sa;
        TASSIGN(sa, (step + i) * SA_STEP);
        TEXTRACT(sa, sx, 0, (k + i) * 8);
    }
}

template <int N>
__aicore__ inline void w13_mad(int k, int a_step, int weight_base, ScaleB<5120, 128>& sw,
                                Acc<N>& acc) {
    int bank = k & 1;
    auto ev = static_cast<event_t>(bank);
    W13Left<256> a;
    W13LeftScale<256> sa;
    Mat<256, N> w;
    Tile<TileType::Right, F8, 256, N, BLayout::RowMajor, 256, N, SLayout::ColMajor, 512> b;
    Tile<TileType::ScaleRight, E8, 8, N, BLayout::ColMajor, 8, N, SLayout::ColMajor, 32> sb;
    TASSIGN(a, a_step * A_STEP);
    TASSIGN(sa, a_step * SA_STEP);
    TASSIGN(w, weight_base);
    TASSIGN(b, bank * W13_BYTES);
    TASSIGN(sb, bank * 2048);
    // The entire K256 panel and its destination are dense. The transpose
    // uses an even number of 16-row blocks and no partial fractals.
    TExtractToB<decltype(b), decltype(w), true, false>(b.data(), w.data(), 0, 0);
    TEXTRACT(sb, sw, k * 8, 0);
    set_flag(PIPE_MTE1, PIPE_M, ev);
    wait_flag(PIPE_MTE1, PIPE_M, ev);
    if (k == 0)
        TMATMUL_MX(acc, a, sa, b, sb);
    else
        TMATMUL_MX(acc, acc, a, sa, b, sb);
    set_flag(PIPE_M, PIPE_MTE1, ev);
}

template <int N>
__aicore__ inline void project_w13_panel(Args args, int worker, int bank, bool last, W13Pipe& w13, YPipe& y,
                                          Mat<16, 5120>& x, ScaleA<5120>& sx, ScaleB<5120, 128>& sw) {
    const auto ev = static_cast<event_t>(bank);
    Acc<N> acc;
    TASSIGN(acc, bank * ACC_STRIDE);
    wait_flag(PIPE_FIX, PIPE_M, ev);
#pragma unroll 1
    for (int group = 0; group < W13_GROUPS; ++group) {
        // Each FIFO entry contains four independent NZ matrices.
        int base = (w13.cons.tileIndex++ % W13_DEPTH) * W13_CHUNK;
        int first = group * W13_GROUP;
        int a_base = resident_step(first);
        w13.cons.wait<BOTH>();
#pragma unroll
        for (int sub = 0; sub < W13_GROUP; ++sub) {
            int k = first + sub;
            wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(sub & 1));
            if (sub == 0 && group >= 2) {
                // At k=16 the bank-zero wait has retired MAD 14 and all packet 2 users.
                load_a_packet(x, sx, k);
                if (group == 3 && last && worker < 32) {
                    // Only packet 4 and the separate X scales remain live in L1.
                    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
                    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
                    stage_shared_w2(args, worker, true);
                }
            }
            w13_mad<N>(k, a_base + sub, base + sub * 256 * N, sw, acc);
        }
        TFREE<W13Pipe, BOTH>(w13);
    }
    set_flag(PIPE_MTE1, PIPE_MTE2, ev);
    set_flag(PIPE_M, PIPE_FIX, ev);
    wait_flag(PIPE_M, PIPE_FIX, ev);
    using GateAcc = Tile<TileType::Acc, float, 16, N, BLayout::ColMajor, OUT_ROWS, N, SLayout::RowMajor, 1024>;
    GateAcc live;
    TASSIGN(live, bank * ACC_STRIDE);
    TPUSH<YPipe, GateAcc, ONE>(y, live);
    set_flag(PIPE_FIX, PIPE_M, ev);
}

__aicore__ inline void project(Args args, int worker, int workers, int used, W13Pipe& w13, YPipe& y,
                               OutPipe& out, bool x_preloaded = false, bool a_preloaded = false,
                               bool s13_preloaded = false) {
    Mat<16, 5120> x;
    ScaleA<5120> sx;
    TASSIGN(x, X_BASE);
    TASSIGN(sx, SX_BASE);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
    const int total_jobs = w13_jobs(used);
    const bool split_y = split_y_release(used, workers);
    if (worker < total_jobs) {
        if (!x_preloaded) {
            load_x(args, x, sx);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
        }
        if (!s13_preloaded)
            load_s13(args, worker, used, 0);
        if (!x_preloaded)
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
        // The first half of L0A stays resident across every W13 job.
        if (!a_preloaded) {
            load_a_packet(x, sx, 0);
            load_a_packet(x, sx, 4);
        }
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    }
    for (int iter = 0, job = worker; job < total_jobs; ++iter, job += workers) {
        int bank = iter & 1;
        auto ev = static_cast<event_t>(bank);
        int next_job = job + workers;
        int next_bank = (iter + 1) & 1;
        auto next_ev = static_cast<event_t>(next_bank);
        ScaleB<5120, 128> sw;
        TASSIGN(sw, SB_BASE + bank * S13_BYTES);
        wait_flag(PIPE_MTE2, PIPE_MTE1, ev);
        if (next_job < total_jobs) {
            wait_flag(PIPE_MTE1, PIPE_MTE2, next_ev);
            load_s13(args, next_job, used, next_bank);
        }
        const bool last = next_job >= total_jobs;
        if (SPLIT_TAIL && w13_panel_order(job, used) < 0)
            project_w13_panel<64>(args, worker, bank, last, w13, y, x, sx, sw);
        else
            project_w13_panel<128>(args, worker, bank, last, w13, y, x, sx, sw);
    }
    if (worker < total_jobs) {
        // The last job releases its bank and leaves the other bank free.
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    }
    // Release W13 L1 [0, 3*W13_CHUNK) to this cluster's AIV0/AIV1 as soon as W13 MTE1 retires.
    // W2_BASE + W2_DEPTH*W2_BYTES (307,200) is strictly below W2_SB_BASE (340,992) and
    // W2_SHARED_BASE (393,216), so zero_w2_tails / feed_w2 overlap safely with Shared W2.
    mega_sync::aic_signal_both<MOE_LOCAL_W13_L1_FREE, PIPE_MTE1>();
    if (worker >= 32) {
        if constexpr (PRELOADED)
            mega_sync::aic_wait_aiv0<MOE_LOCAL_SHARED_X_READY, PIPE_MTE2>();
        mega_sync::aic_wait_aiv0<MOE_LOCAL_Y_READY, PIPE_MTE2>();
    }
    for (int panel = worker; panel < 32; panel += workers) {
        // Restart the weight FIFO at slot zero so short panels reuse the same pre-zeroed tails.
        W2Pipe w2(nullptr, W2_BASE, W2_BASE);
        if (panel != worker)
            pipe_barrier(PIPE_ALL);
        if (worker >= total_jobs || panel != worker)
            stage_shared_w2(args, panel, panel == worker);
        // Preload the first W2_BANKS cold S2 scale panels while Shared W2 and publish() run.
        // W2_SB_BASE is disjoint from both W2_SHARED_* and the W2 weight ring.
        const bool preloaded_s2 = panel == worker && used > 0;
        if (preloaded_s2) {
            if (worker < total_jobs) {
                set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
                wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
            }
            for (int i = 0; i < W2_BANKS && i < used; ++i)
                load_w2_s2(args, panel, i);
        }
        for (int slot = -1; slot < used; ++slot) {
            const int bank = slot % W2_BANKS;
            auto input_ev = slot < 0 ? EVENT_ID6 : static_cast<event_t>(bank);
            Mat<16, 320> x2;
            ScaleA<320> sx2;
            ScaleB<320, 160> sw;
            bind_w2_inputs(x2, sx2, sw, bank);
            int acc_bank = (slot + 1) & 1;
            auto acc_ev = static_cast<event_t>(acc_bank);
            int acc_base = acc_bank * ACC_STRIDE;
            W2Left a;
            W2LeftScale sa;
            TASSIGN(a, acc_bank * 8192);
            TASSIGN(sa, acc_bank * 512);
            wait_flag(PIPE_MTE2, PIPE_MTE1, input_ev);
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
            // Retire both W13 MAD banks before reusing L0A and L0B.
            // Subsequently MAD0 of the previous slot follows both users of this A bank.
            if (slot < 0)
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
            TEXTRACT(a, x2, 0, 0);
            TEXTRACT(sa, sx2, 0, 0);
            Mat<320, 160> w;
            if (slot < 0)
                TASSIGN(w, W2_SHARED_BASE);
            else
                TPOP<W2Pipe, Mat<320, 160>, BOTH>(w2, w);
            wait_flag(PIPE_FIX, PIPE_M, acc_ev);
            w2_half<0>(a, sa, w, sw, acc_base);
            if (slot >= 0)
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
            w2_half<1>(a, sa, w, sw, acc_base);
            if (slot >= 0)
                TFREE<W2Pipe, BOTH>(w2);
            if (slot >= 0 && slot + W2_BANKS < used) {
                set_flag(PIPE_MTE1, PIPE_MTE2, input_ev);
                wait_flag(PIPE_MTE1, PIPE_MTE2, input_ev);
                if (split_y && slot == 0)
                    mega_sync::aic_wait_aiv0<MOE_LOCAL_Y_REMAINDER, PIPE_MTE2>();
                load_w2_inputs(args, panel, slot + W2_BANKS);
            }
            // DualModeSplitM sends the first PER_LANE valid rows to lane 0 and the rest to lane 1.
            using OutAcc =
                Tile<TileType::Acc, float, 16, 160, BLayout::ColMajor, OUT_ROWS, 160, SLayout::RowMajor, 1024>;
            OutAcc out_acc;
            TASSIGN(out_acc, acc_base);
            set_flag(PIPE_M, PIPE_FIX, acc_ev);
            wait_flag(PIPE_M, PIPE_FIX, acc_ev);
            TPUSH<OutPipe, OutAcc, BOTH>(out, out_acc);
            set_flag(PIPE_FIX, PIPE_M, acc_ev);
            if (slot < 0) {
                if (panel == worker) {
                    mega_sync::aic_wait_aiv0<MOE_LOCAL_Y_READY, PIPE_MTE2>();
                    if constexpr (!PRELOADED)
                        dsb(DSB_DDR);
                }
                for (int i = 0; i < W2_BANKS && i < used; ++i)
                    load_w2_inputs(args, panel, i, !preloaded_s2);
            }
        }
    }
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
}
#endif

#if defined(__DAV_VEC__)
// The eight-row gate uses only half of the 4096 bytes before MAX_BASE.
// For sixteen rows use the free space above the last output FIFO slot.
using RoutedTables = Vec<uint8_t, 1, 512>;
constexpr int TABLE_BASE = PRELOADED ? GATE_BASE + 2048 : OUT_PIPE_END;
static_assert(TABLE_BASE >= GATE_BASE + OUT_ROWS * 64 * sizeof(float));
static_assert(!PRELOADED || TABLE_BASE + 512 <= GATE_BASE + 4096);
static_assert(TABLE_BASE + 512 <= 240 * 1024);

using W13Raw = Vec<uint8_t, 1, W13_RAW_BYTES>;
using W13Expand = Vec<uint8_t, 16, 4096>;
static_assert(W13Expand::StorageBytes == W13_EXPAND_BYTES);

__aicore__ inline void w13_job_bases(Args args, int job, int used, int lane, __gm__ uint8_t*& base0,
                                     __gm__ uint8_t*& base1, bool& twin) {
    job = w13_panel_order(job, used);
    twin = (SPLIT_TAIL && job < 0) || job >= 4 * used;
    int p0, p1;
    if (SPLIT_TAIL && job < 0)
        p0 = p1 = data<int32_t>(args, IDS)[~job] * 5 + 4;
    else if (twin)
        twin_w13_panels(args, job, used, p0, p1);
    else
        p0 = p1 = full_w13_panel(args, job);
    auto weights = data<uint8_t>(args, W13);
    constexpr int LaneBytes = W13_GROUPS * W13_RAW_BYTES;
    base0 = weights + (p0 * 2 + lane) * LaneBytes;
    base1 = SPLIT_TAIL && job < 0 ? nullptr : weights + (p1 * 2 + lane) * LaneBytes;
}

// In the K=7 preloaded kernels the W2 output slots remain idle until
// Cube has consumed every W13 packet. Borrow this range for a third
// raw packet while keeping the two expanded packets double buffered.
constexpr int RAW_SLOTS = PRELOADED && dspark::WIDTH == 7 ? 3 : 2;
constexpr int RAW_TAIL = 208 * 1024;
static_assert(RAW_TAIL + W13_RAW_BYTES <= 240 * 1024);
__aicore__ inline int raw_addr(int bank) {
    return bank == 2 ? RAW_TAIL : bank * W13_RAW_BYTES;
}

__aicore__ inline void fetch_w13(__gm__ uint8_t* base0, __gm__ uint8_t* base1, int group, int bank, bool twin) {
    int offset = group * W13_RAW_BYTES;
    auto ev = static_cast<event_t>(bank);
    wait_flag(PIPE_V, PIPE_MTE2, ev);
    if (twin) {
        Vec<uint8_t, 8, 2048> raw0, raw1;
        TASSIGN(raw0, raw_addr(bank));
        TASSIGN(raw1, raw_addr(bank) + W13_RAW_BYTES / 2);
        ND<uint8_t, 8, 2048, 4096> gm0(base0 + offset);
        TLOAD<pto::TLoadL2Hint::NotAllocKeep>(raw0, gm0);
        if (!SPLIT_TAIL || base1) {
            ND<uint8_t, 8, 2048, 4096> gm1(base1 + offset);
            TLOAD<pto::TLoadL2Hint::NotAllocKeep>(raw1, gm1);
        }
    } else {
        W13Raw raw;
        TASSIGN(raw, raw_addr(bank));
        ND<uint8_t, 1, W13_RAW_BYTES> gm(base0 + offset);
        TLOAD<pto::TLoadL2Hint::NotAllocKeep>(raw, gm);
    }
    set_flag(PIPE_MTE2, PIPE_V, ev);
}

__aicore__ inline void feed_w13(W13Pipe& pipe, int index, int lane, bool twin, bool single) {
    const int bank = index % RAW_SLOTS;
    const int output = index & 1;
    auto dest_ev = static_cast<event_t>(output);
    W13Raw raw;
    W13Expand nz;
    int expanded = W13_EXPAND_BASE + output * W13_EXPAND_BYTES;
    TASSIGN(raw, raw_addr(bank));
    TASSIGN(nz, expanded);
    auto ev = static_cast<event_t>(bank);
    wait_flag(PIPE_MTE2, PIPE_V, ev);
    wait_flag(PIPE_MTE3, PIPE_V, dest_ev);
    RoutedTables tables;
    TASSIGN(tables, TABLE_BASE);
    if (single)
        widenW13<false, W13Expand, W13Raw, RoutedTables, 8>(nz.data(), raw.data(), tables.data());
    else if (twin)
        widenW13<true, W13Expand, W13Raw, RoutedTables>(nz.data(), raw.data(), tables.data());
    else
        widenW13<false, W13Expand, W13Raw, RoutedTables>(nz.data(), raw.data(), tables.data());
    set_flag(PIPE_V, PIPE_MTE2, ev);
    set_flag(PIPE_V, PIPE_MTE3, dest_ev);
    wait_flag(PIPE_V, PIPE_MTE3, dest_ev);
    // Keep TPipe credits across jobs. Each lane supplies half of every 8 KiB NZ panel.
    if (W13Pipe::shouldWaitFree(pipe.prod.tileIndex))
        pipe.prod.allocate<BOTH>();
    int ring = pipe.prod.tileIndex++ % W13_DEPTH;
    auto dst = (__cbuf__ uint8_t*)(uint64_t)(ring * W13_CHUNK + lane * 4096);
    copy_ubuf_to_cbuf(dst, (__ubuf__ uint8_t*)(uint64_t)expanded, 0, single ? 8 : 16, 128, 0, 128);
    pipe.prod.record<BOTH>();
    set_flag(PIPE_MTE3, PIPE_V, dest_ev);
}

constexpr int W2_RAW_BASE = 0, W2_RAW_BYTES = W2_BYTES / 4;
constexpr int W2_EXPAND_BASE = W2_RAW_BASE + W2_DEPTH * W2_RAW_BYTES, W2_EXPAND_BYTES = 26624;
// Retain each expanded panel through its MTE3 completion. The W13
// staging buffers have retired before the first W2 expansion.
constexpr int EXPAND_BANKS = 3;
constexpr int SUM_BASE = W2_EXPAND_BASE + EXPAND_BANKS * W2_EXPAND_BYTES;
constexpr int COEFF_BASE = SUM_BASE + OUT_BYTES;
constexpr int MAX_SLOTS = dspark::WIDTH == 5 ? 40 : 48;
constexpr int ROUNDED_BASE = COEFF_BASE + MAX_SLOTS * 16 * sizeof(float);
constexpr int BLANK_BASE = ROUNDED_BASE + PER_LANE * 160 * sizeof(bfloat16_t);
constexpr int BLANK_BYTES = 32 * 160;
static_assert(W2_EXPAND_BASE == 76800 && 5 * 161 * 32 <= W2_EXPAND_BYTES);
static_assert(SUM_BASE <= Y_PIPE_BASE && EXPAND_BANKS <= 4);
static_assert(PER_LANE + 8 <= 16); // Lane 1's coefficient tile stays within its 16-float slot.
static_assert(BLANK_BASE + BLANK_BYTES <= OUT_PIPE_BASE);

__aicore__ inline void fetch_w2(Args args, int panel, int lane, int slot) {
    int expert = data<int32_t>(args, IDS)[slot];
    auto src = data<uint8_t>(args, W2) + ((expert * 32 + panel) * 2 + lane) * W2_RAW_BYTES;
    int bank = slot % W2_DEPTH;
    int base = W2_RAW_BASE + bank * W2_RAW_BYTES;
    if (lane == 0) {
        Vec<uint8_t, 1, W2_RAW_BYTES> raw;
        TASSIGN(raw, base);
        ND<uint8_t, 1, W2_RAW_BYTES> gm(src);
        TLOAD<pto::TLoadL2Hint::NotAllocKeep>(raw, gm);
    } else {
        Vec<uint8_t, 5, 2048> live;
        TASSIGN(live, base);
        ND<uint8_t, 5, 2048, 2560> gm(src);
        TLOAD<pto::TLoadL2Hint::NotAllocKeep>(live, gm);
    }
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(bank));
}

__aicore__ inline void prime_w2(Args args, int panel, int lane, int used) {
    for (int i = 0; i < W2_DEPTH && i < used; ++i)
        fetch_w2(args, panel, lane, i);
}

__aicore__ inline void zero_w2_tails(int used) {
    Vec<uint8_t, 1, BLANK_BYTES> blank;
    TASSIGN(blank, BLANK_BASE);
    TEXPANDS(blank, uint8_t{0});
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
    // Five contiguous 1 KiB zero strips, each followed by 288 live rows in the next NZ panel.
    for (int i = 0; i < W2_DEPTH && i < used; ++i) {
        auto dst = (__cbuf__ uint8_t*)(uint64_t)(W2_BASE + i * W2_BYTES + 288 * 32);
        copy_ubuf_to_cbuf(dst, (__ubuf__ uint8_t*)BLANK_BASE, 0, 5, 32, 0, 288);
    }
}

template <int Live>
__aicore__ inline void feed_w2(Args args, W2Pipe& pipe, int panel, int slot, int used) {
    static_assert(Live == 160 || Live == 128);
    constexpr int lane = Live == 160 ? 0 : 1;
    using Raw = Vec<uint8_t, 1, Live * 160 / 2>;
    // TPUSH derives L1 pitch from physical rows, UB pitch and lane offset from valid rows.
    using NZ = Tile<TileType::Vec, F8, 160, 160, BLayout::ColMajor, Live, 160, SLayout::RowMajor, 512,
                    PadValue::Null, CompactMode::RowPlusOne>;
    int bank = slot % W2_DEPTH;
    int expand_bank = slot % EXPAND_BANKS;
    auto raw_ev = static_cast<event_t>(bank);
    auto expand_ev = static_cast<event_t>(expand_bank);
    Raw raw;
    NZ nz;
    TASSIGN(raw, W2_RAW_BASE + bank * W2_RAW_BYTES);
    TASSIGN(nz, W2_EXPAND_BASE + expand_bank * W2_EXPAND_BYTES);
    wait_flag(PIPE_MTE2, PIPE_V, raw_ev);
    if (slot >= EXPAND_BANKS)
        wait_flag(PIPE_MTE3, PIPE_V, expand_ev);
    RoutedTables tables;
    TASSIGN(tables, TABLE_BASE);
    widenNz<NZ, Raw, RoutedTables>(nz.data(), raw.data(), tables.data());
    if (slot + W2_DEPTH < used) {
        set_flag(PIPE_V, PIPE_MTE2, raw_ev);
        wait_flag(PIPE_V, PIPE_MTE2, raw_ev);
        fetch_w2(args, panel, lane, slot + W2_DEPTH);
    }
    set_flag(PIPE_V, PIPE_MTE3, expand_ev);
    wait_flag(PIPE_V, PIPE_MTE3, expand_ev);
    TPUSH<W2Pipe, NZ, BOTH>(pipe, nz);
    if (slot + EXPAND_BANKS < used)
        set_flag(PIPE_MTE3, PIPE_V, expand_ev);
}

using GateBytes = Vec<int8_t, OUT_ROWS, 64>;
using GateExponents = Tile<TileType::Vec, uint8_t, 1, 32, BLayout::RowMajor, 1, 32, SLayout::NoneBox, 32>;

__aicore__ inline void store_gate(Args args, int slot, int col_panel, GateBytes& packed, GateExponents& exponents) {
    ND<int8_t, OUT_ROWS, 64, Y_PITCH> gy(data<int8_t>(args, Y) + Y_OFFSET + slot * W2_X_BYTES + col_panel * 64);
    auto sy = PACK_W2 ? data<uint8_t>(args, Y) + Y_OFFSET + slot * W2_X_BYTES + col_panel * Y_PITCH + 320
                      : data<uint8_t>(args, SY) + (slot * 5 + col_panel) * 32;
    ND<uint8_t, 1, 32> gsy(sy);
    TSTORE(gy, packed);
    TSTORE(gsy, exponents);
}

__aicore__ inline void finish_gate(Args args, int job, int used, YPipe& y, int active = 16) {
    job = w13_panel_order(job, used);
    Vec<float, OUT_ROWS, 128> pair;
    Vec<float, OUT_ROWS, 64> scratch;
    Vec<float, 1, 32> max_values, inverse;
    GateBytes packed;
    GateExponents exponents;
    // Maxima and packed exponents are each read with a full 256-byte vector load.
    // The quantizer stores 32 masked inverse scales and broadcasts them one at a time.
    constexpr int MAX_BASE = GATE_BASE + 4096, PACKED_BASE = MAX_BASE + 256;
    constexpr int EXP_BASE = PACKED_BASE + 1024, OUT0 = EXP_BASE + 256, OUT1 = OUT0 + 1024;
    constexpr int INV_BASE = OUT1 + 1024, EXP0 = INV_BASE + 128, EXP1 = EXP0 + 32;
    static_assert(EXP1 + 32 <= OUT_PIPE_BASE);
    static_assert(!PRELOADED || EXP1 + 32 <= RAW_TAIL);
    TASSIGN(scratch, GATE_BASE);
    TASSIGN(max_values, MAX_BASE);
    TASSIGN(inverse, INV_BASE);
    TASSIGN(packed, PACKED_BASE);
    TASSIGN(exponents, EXP_BASE);
    if (SPLIT_TAIL && job < 0) {
        Vec<float, OUT_ROWS, 64> single;
        TPOP<YPipe, Vec<float, OUT_ROWS, 64>, ONE>(y, single);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
        gateMx(single, scratch, max_values, inverse, packed, exponents, active);
    } else {
        TPOP<YPipe, Vec<float, OUT_ROWS, 128>, ONE>(y, pair);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
        gateMx(pair, scratch, max_values, inverse, packed, exponents, active);
    }
    TFREE<YPipe, ONE>(y);
    if ((!SPLIT_TAIL || job >= 0) && job < 4 * used) {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
        store_gate(args, job / 4, job % 4, packed, exponents);
    } else {
        int s0 = SPLIT_TAIL && job < 0 ? ~job : 2 * (job - 4 * used);
        int s1 = SPLIT_TAIL && job < 0 ? used : s0 + 1;
        GateBytes out0, out1;
        GateExponents exp0, exp1;
        TASSIGN(out0, OUT0);
        TASSIGN(out1, OUT1);
        TASSIGN(exp0, EXP0);
        TASSIGN(exp1, EXP1);
        splitTwinMxVF<GateBytes, GateExponents>(out0.data(), out1.data(), exp0.data(), exp1.data(),
                                                packed.data(), exponents.data());
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
        store_gate(args, s0, 4, out0, exp0);
        if (s1 < used)
            store_gate(args, s1, 4, out1, exp1);
    }
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
}

template <int R>
__aicore__ inline void sinkhorn(Args args, int start);

__aicore__ inline void activate(Args args, int worker, int workers, int used, W13Pipe& w13, YPipe& y,
                                OutPipe& out, __gm__ bfloat16_t* output, int active = 16,
                                bool w13_preloaded = false) {
    int lane = get_sub_block_id(args);
    RoutedTables tables;
    TASSIGN(tables, TABLE_BASE);
    buildRoutedTables<RoutedTables>(tables.data());
    int live_rows = lane == 0 ? (active < PER_LANE ? active : PER_LANE)
                              : (active > PER_LANE ? (active - PER_LANE < PER_LANE ? active - PER_LANE : PER_LANE) : 0);
    for (int i = 0; i < 2; ++i) {
        if (!w13_preloaded)
            set_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(i));
        set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(i));
    }
    if constexpr (RAW_SLOTS == 3) {
        if (!w13_preloaded)
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    }
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
    const int total_jobs = w13_jobs(used);
    const bool split_y = split_y_release(used, workers);
    if (split_y && lane == 1)
        mega_sync::aiv_signal<MOE_AIV_Y_PREFIX>();
    if (worker < total_jobs) {
        __gm__ uint8_t *base0, *base1;
        bool twin;
        w13_job_bases(args, worker, used, lane, base0, base1, twin);
        if (!w13_preloaded) {
            fetch_w13(base0, base1, 0, 0, twin);
            fetch_w13(base0, base1, 1, 1, twin);
            if constexpr (RAW_SLOTS == 3)
                fetch_w13(base0, base1, 2, 2, twin);
        }
        for (int iter = 0, job = worker; job < total_jobs; ++iter, job += workers) {
            const int next_job = job + workers;
            auto next_base0 = base0;
            auto next_base1 = base1;
            bool next_twin = twin;
            if (next_job < total_jobs)
                w13_job_bases(args, next_job, used, lane, next_base0, next_base1, next_twin);
            for (int g = 0; g < W13_GROUPS; ++g) {
                // Rotate raw and expanded packets independently across job boundaries.
                const int global_g = iter * W13_GROUPS + g;
                feed_w13(w13, global_g, lane, twin, SPLIT_TAIL && base1 == nullptr);
                if (g + RAW_SLOTS < W13_GROUPS)
                    fetch_w13(base0, base1, g + RAW_SLOTS, global_g % RAW_SLOTS, twin);
                else if (next_job < total_jobs)
                    fetch_w13(next_base0, next_base1, g + RAW_SLOTS - W13_GROUPS, global_g % RAW_SLOTS, next_twin);
                // Keep the Cube fed before consuming the previous job on lane zero.
                if (g == RAW_SLOTS - 1 && lane == 0 && job >= workers) {
                    finish_gate(args, job - workers, used, y, active);
                    if (split_y && iter == 1)
                        mega_sync::aiv_signal<MOE_AIV_Y_PREFIX>();
                }
            }
            base0 = next_base0;
            base1 = next_base1;
            twin = next_twin;
        }
    }
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
    for (int i = 0; i < 2; ++i) {
        wait_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(i));
        wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(i));
    }
    if constexpr (RAW_SLOTS == 3)
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    const int rem = total_jobs % workers;
    if (lane == 1) {
        // Lane 1 produces no Y/SY gate stores; pre-arrive W13 Y completion before Sinkhorn and W2 prime.
        mega_sync::aiv_signal<MOE_AIV_W13_Y_DONE>();
        if constexpr (PRELOADED) {
            wait_intra_block(PIPE_MTE2, MOE_LOCAL_HC_READY);
            // Start at the first worker without an extra W13 panel and wrap around the grid.
            int first = worker - rem;
            if (first < 0)
                first += workers;
            for (int job = first; job < 4; job += workers) {
                // Sinkhorn uses the retired W13 raw banks before W2 prefetch.
                // Four 4-row strips align every NEXT_MIX/HC_MIX store on 64-byte boundaries.
                pipe_barrier(PIPE_ALL);
                set_ctrl(sbitset0(get_ctrl(), 60));
                sinkhorn<4>(args, job * 4);
                pipe_barrier(PIPE_ALL);
                set_ctrl(sbitset1(get_ctrl(), 60));
            }
        }
    }
    // W13 weight staging has drained. The six W2 raw slots fit below
    // the gate scratch, so MTE2 can run during the last YPipe wait.
    static_assert(W2_DEPTH * W2_RAW_BYTES <= Y_PIPE_BASE);
    if (worker < 32 && used > 0) {
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
        prime_w2(args, worker, lane, used);
    }
    if (lane == 0) {
        if (worker < total_jobs) {
            int last = worker + ((total_jobs - 1 - worker) / workers) * workers;
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
            finish_gate(args, last, used, y, active);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
        }
        mega_sync::aiv_signal<MOE_AIV_W13_Y_DONE>();
    }
    // One-way AIV -> AIC Y/SY publication without stalling AIVs on Shared W2.
    if (split_y)
        mega_sync::aiv_forward_to_aic<MOE_AIV_Y_PREFIX, MOE_LOCAL_Y_READY>(lane == 0);
    else
        mega_sync::aiv_forward_to_aic<MOE_AIV_W13_Y_DONE, MOE_LOCAL_Y_READY>(lane == 0);
    // Wait only for this cluster's own W13 L1 release before writing W2 tails / W2Pipe into L1.
    wait_intra_block(PIPE_MTE3, MOE_LOCAL_W13_L1_FREE);
    if (lane == 1 && worker < 32 && used > 0)
        zero_w2_tails(used);
    // Load coefficients once per lane with live output rows and a W2 panel.
    if (used > 0 && live_rows > 0 && worker < 32) {
        using ShapeT = pto::Shape<1, 1, 1, -1, 16>;
        constexpr int stride = MAX_SLOTS * 16;
        using Pitch = pto::Stride<stride, stride, stride, 16, 1>;
        GlobalTensor<float, ShapeT, Pitch> gm(data<float>(args, COEFF), ShapeT(1, 1, 1, used, 16), Pitch());
        Tile<TileType::Vec, float, MAX_SLOTS, 16, BLayout::RowMajor, -1, 16> factors(used);
        TASSIGN(factors, COEFF_BASE);
        TLOAD(factors, gm);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
    }
    for (int panel = worker; panel < 32; panel += workers) {
        W2Pipe w2(nullptr, W2_BASE, W2_BASE);
        // Lane one inserts 128 rows at row 160, compensating for TPUSH's valid-row offset.
        if (lane == 1)
            w2.prod.setEntryOffset((160 - 128) * 32);
        if (panel != worker) {
            pipe_barrier(PIPE_ALL);
            prime_w2(args, panel, lane, used);
        }
        using Result = Vec<float, PER_LANE, 160>;
        Result sum, held_val;
        TASSIGN(sum, SUM_BASE);
        // Keep OUT_DEPTH weights ahead of routed accumulation. Shared is always the first result.
        for (int i = 0; i < used + OUT_DEPTH; ++i) {
            if (i < used) {
                if (lane == 0)
                    feed_w2<160>(args, w2, panel, i, used);
                else
                    feed_w2<128>(args, w2, panel, i, used);
                // Retire the full-store ticket before the first W2 free-credit wait.
                if (split_y && i == W2_DEPTH - 1)
                    mega_sync::aiv_forward_to_aic<MOE_AIV_W13_Y_DONE, MOE_LOCAL_Y_REMAINDER>(lane == 0);
            }
            int slot = i - OUT_DEPTH;
            if (slot < -1)
                continue;
            Result value;
            if (slot == -1) {
                TPOP<OutPipe, Result, BOTH>(out, value);
                if (live_rows > 0)
                    TMOV(sum, value);
                TFREE<OutPipe, BOTH>(out);
                continue;
            }
            if constexpr (PRELOADED) {
                if (slot % 2 == 0 && slot + 1 < used) {
                    // Keep the even slot in the UB ring until its partner has been accumulated.
                    TPOP<OutPipe, Result, BOTH>(out, held_val);
                    if (live_rows > 0 && panel == worker && slot == 0)
                        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
                    continue;
                }
                if (slot % 2 == 1) {
                    TPOP<OutPipe, Result, BOTH>(out, value);
                    if (live_rows > 0) {
                        Vec<float, 1, 8> w0, w1;
                        TASSIGN(w0, COEFF_BASE + ((slot - 1) * 16 + lane * PER_LANE) * sizeof(float));
                        TASSIGN(w1, COEFF_BASE + (slot * 16 + lane * PER_LANE) * sizeof(float));
                        weightedAccPair(sum, held_val, w0, value, w1, live_rows);
                    }
                    TFREE<OutPipe, BOTH>(out);
                    TFREE<OutPipe, BOTH>(out);
                    continue;
                }
            }
            // All non-preloaded slots and the unpaired tail of a preloaded panel.
            TPOP<OutPipe, Result, BOTH>(out, value);
            if (live_rows > 0) {
                Vec<float, 1, 8> w0;
                TASSIGN(w0, COEFF_BASE + (slot * 16 + lane * PER_LANE) * sizeof(float));
                if (panel == worker && slot == 0)
                    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
                weightedAcc(sum, value, w0, live_rows);
            }
            TFREE<OutPipe, BOTH>(out);
        }
        Vec<bfloat16_t, PER_LANE, 160> rounded;
        TASSIGN(rounded, ROUNDED_BASE);
        if (live_rows == 0)
            TEXPANDS(rounded, bfloat16_t{0});
        else
            TCVT(rounded, sum, RoundMode::CAST_RINT, SaturationMode::OFF);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
        ND<bfloat16_t, PER_LANE, 160, 5120> gm(output + lane * PER_LANE * 5120 + panel * 160);
        TSTORE(gm, rounded);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
    }
}
#endif
} // namespace
