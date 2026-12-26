// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// TP8 split attention merge, inverse RoPE and MXFP8 output projections.
#include <cstdint>
#include <pto/pto-inst.hpp>
#define MEGA_SYNC_ONLY
#include "mega_tp8_args.hpp"
#undef MEGA_SYNC_ONLY
#include "tensor.h"
#include "intrinsic.h"
#include "mega_o_proj_vf.hpp"

using namespace pto;
namespace {
using F8 = float8_e4m3_t;
using E8 = float8_e8m0_t;
using Args = __gm__ int64_t*;
enum Arg { PARTS, SINK, COSINE, SINE, WOA, SWA, WOB, SWB, PAYLOAD, SCALES, QUANT, SCALES_B, PARTIAL, TOKENS, FUSE_OB };

template <class T> __aicore__ inline __gm__ T* data(Args args, Arg arg) {
    auto tensor = reinterpret_cast<__gm__ Tensor*>(args[arg]);
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

template <class T, int R, int C, int Pitch = C>
using ND = GlobalTensor<T, Shape<1, 1, 1, R, C>, pto::Stride<R * Pitch, R * Pitch, R * Pitch, Pitch, 1>>;
using OAPipe = TPipe<0, Direction::DIR_C2V, 4096, 2, 2, true>;
constexpr auto ONE = TileSplitAxis::TILE_NO_SPLIT;

// Fine-grained AIV -> AIC ticket IDs for standalone merge + O-A + O-B (zero SYNCALL<Mix>).
constexpr uint16_t OPROJ_AIV_MERGE_DONE = 0;
constexpr uint16_t OPROJ_AIV_OA_DONE = 1;
constexpr int OPROJ_LOCAL_MERGE_READY = 8; // V0 -> C (all clusters)
constexpr int OPROJ_LOCAL_OA_READY = 9;    // V0 -> C (all clusters, fuse_ob only)

#if defined(__DAV_CUBE__)
template <int R, int C, Layout L>
using Scale = GlobalTensor<E8, TileShape2D<E8, R, C, L>, BaseShape2D<E8, R, C, L>, L>;
template <int R, int C> using Mat = Tile<TileType::Mat, F8, R, C, BLayout::ColMajor, R, C, SLayout::RowMajor, 512>;
template <int K>
using ScaleA = Tile<TileType::Mat, E8, 16, K / 32, BLayout::RowMajor, 16, K / 32, SLayout::RowMajor, 32>;
template <int K, int N>
using ScaleB = Tile<TileType::Mat, E8, K / 32, N, BLayout::ColMajor, K / 32, N, SLayout::ColMajor, 32>;
template <int N> using Acc = Tile<TileType::Acc, float, 16, N, BLayout::ColMajor, 16, N, SLayout::RowMajor, 1024>;

// L1 holds both weight panels. O-B reuses the O-A activation and scale slots.
constexpr int WOA_BASE = 0;
constexpr int SWA_BASE = WOA_BASE + 4096 * 64;
constexpr int WOB_BASE = SWA_BASE + 128 * 64;
constexpr int SWB_BASE = WOB_BASE + 1024 * 160;
constexpr int ACT_BASE = SWB_BASE + 32 * 160;
constexpr int SACT_BASE = ACT_BASE + 16 * 4096;
static_assert(WOA_BASE == 0 && SWA_BASE == 262144 && WOB_BASE == 270336);
static_assert(SWB_BASE == 434176 && ACT_BASE == 439296 && SACT_BASE == 504832);
static_assert(SACT_BASE + 16 * 128 == 506880 && SACT_BASE + 2048 <= 512 * 1024);

template <int K, int N, int Width>
__aicore__ inline void load_panel(Mat<K, N>& w, ScaleB<K, N>& sw, __gm__ F8* weights, __gm__ E8* scales, int panel) {
    using NZ = GlobalTensor<F8, Shape<1, N / 32, K / 16, 16, 32>,
                            pto::Stride<K * Width, K * 32, 512, 32, 1>, Layout::NZ>;
    NZ g(weights + panel * K * N);
    Scale<K / 32, N, Layout::MX_B_NN> gs(scales + panel * (K / 32) * N);
    TLOAD<pto::TLoadL2Hint::NotAllocKeep>(w, g);
    TLOAD<pto::TLoadL2Hint::NotAllocKeep>(sw, gs);
}

template <int K>
__aicore__ inline void load_activation(Mat<16, K>& a, ScaleA<K>& sa, __gm__ F8* x, __gm__ E8* scales,
                                       bool scales_first = false) {
    TASSIGN(a, ACT_BASE);
    TASSIGN(sa, SACT_BASE);
    ND<F8, 16, K> gx(x);
    Scale<16, K / 32, Layout::MX_A_ZZ> gs(scales);
    if (!scales_first)
        TLOAD(a, gx);
    TLOAD(sa, gs);
    if (scales_first)
        TLOAD(a, gx);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
}

// Both projections take eight K steps. L0 MX scale addresses track the operand addresses divided by 16.
template <int FullK, int K, int N>
__aicore__ inline void project(Mat<16, FullK>& x, ScaleA<FullK>& sx, Mat<FullK, N>& w, ScaleB<FullK, N>& sw,
                               Acc<N>& acc, bool weight_ready = false) {
    constexpr int A_BYTES = 16 * K;
    constexpr int B_BYTES = K * N;
    static_assert(FullK == 8 * K && K % 64 == 0);
    static_assert(K % 32 == 0 && N % 32 == 0);
    static_assert(2 * A_BYTES <= 65536 && 2 * B_BYTES <= 65536);
    static_assert(2 * (A_BYTES / 16) <= 4096 && 2 * (B_BYTES / 16) <= 4096);
    static_assert(16 * N * sizeof(float) <= 256 * 1024);
    TASSIGN(acc, 0);
    if (weight_ready) {
#pragma unroll
        for (int s = 0; s < 2; ++s) {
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
        int bank = step & 1;
        auto flag = static_cast<event_t>(bank);
        Tile<TileType::Left, F8, 16, K, BLayout::ColMajor, 16, K, SLayout::RowMajor, 512> a;
        Tile<TileType::Right, F8, K, N, BLayout::RowMajor, K, N, SLayout::ColMajor, 512> b;
        Tile<TileType::ScaleLeft, E8, 16, K / 32, BLayout::RowMajor, 16, K / 32, SLayout::RowMajor, 32> sa;
        Tile<TileType::ScaleRight, E8, K / 32, N, BLayout::ColMajor, K / 32, N, SLayout::ColMajor, 32> sb;
        TASSIGN(a, bank * A_BYTES);
        TASSIGN(b, bank * B_BYTES);
        TASSIGN(sa, bank * (A_BYTES / 16));
        TASSIGN(sb, bank * (B_BYTES / 16));
        if (step >= 2)
            wait_flag(PIPE_M, PIPE_MTE1, flag);
        TEXTRACT(a, x, 0, step * K);
        TEXTRACT(sa, sx, 0, step * (K / 32));
        if (!weight_ready || step >= 2) {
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
    // Retire final Banks TMATMUL_MX reads of L0A/L0B before any subsequent weight_ready L0B extract.
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
}

__aicore__ inline void cube(Args args, int worker, int workers, bool fuse_ob, OAPipe& pipe) {
    Mat<4096, 64> wa;
    ScaleB<4096, 64> sa;
    Mat<1024, 160> wb;
    ScaleB<1024, 160> sb;
    TASSIGN(wa, WOA_BASE);
    TASSIGN(sa, SWA_BASE);
    TASSIGN(wb, WOB_BASE);
    TASSIGN(sb, SWB_BASE);

    // Preload one weight panel per cluster during the merge.
    if (worker < 16) {
        load_panel<4096, 64, 1024>(wa, sa, data<F8>(args, WOA), data<E8>(args, SWA), worker);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
    } else if (fuse_ob && worker < 32) {
        load_panel<1024, 160, 5120>(wb, sb, data<F8>(args, WOB), data<E8>(args, SWB), worker);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
    }
    mega_sync::aic_wait_aiv0<OPROJ_LOCAL_MERGE_READY, PIPE_MTE2>();
    if (worker < 16)
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);

    for (int tile = worker; tile < 16; tile += workers) {
        if (tile >= workers) {
            pipe_barrier(PIPE_ALL);
            load_panel<4096, 64, 1024>(wa, sa, data<F8>(args, WOA), data<E8>(args, SWA), tile);
        }
        Mat<16, 4096> x;
        ScaleA<4096> sx;
        load_activation<4096>(x, sx, data<F8>(args, PAYLOAD), data<E8>(args, SCALES), (worker & 1) != 0);
        // MTE1 can extract O-A while MTE2 fetches the first O-B panel.
        if (fuse_ob && tile == worker) {
            load_panel<1024, 160, 5120>(wb, sb, data<F8>(args, WOB), data<E8>(args, SWB), worker);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
        }
        Acc<64> acc;
        project<4096, 512, 64>(x, sx, wa, sa, acc, tile < workers);
        TPUSH<OAPipe, Acc<64>, ONE>(pipe, acc);
    }
    if (!fuse_ob)
        return;
    if (worker < 16) {
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
    }
    mega_sync::aic_wait_aiv0<OPROJ_LOCAL_OA_READY, PIPE_MTE2>();

    for (int block = worker; block < 32; block += workers) {
        if (block >= workers) {
            pipe_barrier(PIPE_ALL);
            load_panel<1024, 160, 5120>(wb, sb, data<F8>(args, WOB), data<E8>(args, SWB), block);
        } else if (worker < 32) {
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
        }
        Mat<16, 1024> x;
        ScaleA<1024> sx;
        load_activation<1024>(x, sx, data<F8>(args, QUANT), data<E8>(args, SCALES_B), (worker & 1) != 0);
        Acc<160> acc;
        project<1024, 128, 160>(x, sx, wb, sb, acc, block < workers);
        ND<bfloat16_t, 16, 160, 5120> out(data<bfloat16_t>(args, PARTIAL) + block * 160);
        TSTORE(out, acc);
    }
}
#endif

#if defined(__DAV_VEC__)
template <class T, int R, int C> using Vec = Tile<TileType::Vec, T, R, C>;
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
    int parts = rows * 5;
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
    load_rows<80, 8, 4224>(maxima, src + 4096, parts);
    load_rows<80, 8, 4224>(sums, src + 4160, parts);
    load_rows<80, 64, 4224>(numerators, src + w * 64, parts);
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

template <int Pitch>
__aicore__ inline void quantize(Strip& input, __gm__ int8_t* payload, __gm__ uint8_t* scales, int strip) {
    Strip scratch;
    Vec<float, 1, 64> maximum, inverse;
    Vec<int8_t, 16, 64> packed;
    Tile<TileType::Vec, uint8_t, 1, 64, BLayout::RowMajor, 1, 32, SLayout::NoneBox, 32> exponents;
    TASSIGN(scratch, ROUND_BASE);
    TASSIGN(maximum, ABS_BASE);
    TASSIGN(inverse, INV_BASE);
    TASSIGN(packed, PACK_BASE);
    TASSIGN(exponents, EXP_BASE);
    quantizeStrip(input, scratch, maximum, inverse, packed, exponents);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    ND<int8_t, 16, 64, Pitch> out(payload + strip * 64);
    ND<uint8_t, 1, 32> scale(scales + strip * 32);
    TSTORE(out, packed);
    TSTORE(scale, exponents);
}

__aicore__ inline void vector_project(Args args, int worker, int workers, bool fuse_ob, OAPipe& pipe) {
    int lane = get_sub_block_id(args);
    int rows = args[TOKENS];
    for (int w = worker * 2 + lane; w < 64; w += workers * 2) {
        if (w >= workers * 2)
            pipe_barrier(PIPE_ALL);
        Strip merged;
        TASSIGN(merged, MERGED_BASE);
        if (w % 8 == 7)
            merge<true>(args, merged, w, rows);
        else
            merge<false>(args, merged, w, rows);
        quantize<4096>(merged, data<int8_t>(args, PAYLOAD), data<uint8_t>(args, SCALES), w);
    }
    mega_sync::aiv_signal<OPROJ_AIV_MERGE_DONE>();
    mega_sync::aiv_forward_to_aic<OPROJ_AIV_MERGE_DONE, OPROJ_LOCAL_MERGE_READY>(lane == 0);

    if (lane == 0) {
        for (int tile = worker; tile < 16; tile += workers) {
            if (tile >= workers)
                pipe_barrier(PIPE_ALL);
            Strip acc;
            TPOP<OAPipe, Strip, ONE>(pipe, acc);
            quantize<1024>(acc, data<int8_t>(args, QUANT), data<uint8_t>(args, SCALES_B), tile);
            TFREE<OAPipe, ONE>(pipe);
        }
        if (fuse_ob) {
            mega_sync::aiv_signal<OPROJ_AIV_OA_DONE>();
            mega_sync::aiv_forward_to_aic<OPROJ_AIV_OA_DONE, OPROJ_LOCAL_OA_READY>(true);
        }
    } else if (fuse_ob) {
        mega_sync::aiv_signal<OPROJ_AIV_OA_DONE>();
        mega_sync::aiv_wait<OPROJ_AIV_OA_DONE, PIPE_MTE3>();
    }
}
#endif
} // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    set_atomic_none();
    int worker = get_block_idx(args);
    int workers = get_block_num(args);
    bool fuse_ob = args[FUSE_OB] != 0;
    OAPipe pipe(nullptr, 0, 0);
#if defined(__DAV_CUBE__)
    set_ctrl(sbitset0(get_ctrl(), pto::MAD_MODE_BIT));
    set_intra_block(PIPE_MTE1, 14);
    set_intra_block(PIPE_MTE1, 30);
    cube(args, worker, workers, fuse_ob, pipe);
#elif defined(__DAV_VEC__)
    set_ctrl(sbitset1(get_ctrl(), 60));
    set_mask_norm();
    set_vector_mask(-1, -1);
    wait_intra_block(PIPE_MTE3, 14);
    vector_project(args, worker, workers, fuse_ob, pipe);
#endif
    pipe_barrier(PIPE_ALL);
}
