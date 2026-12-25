// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// TP8 MoE mesh, HC update and reuse attention through the O-B partial.
#include "dspark_width.hpp"
#include <cstdint>
#include <pto/pto-inst.hpp>

namespace {
enum Arg {
    X_HC_IN, MOE_MIX, NORM_WEIGHT, FUNCTION, HC_SCALE, HC_BASE,
    WQA, SQA, Q_NORM, WQB, SQB, WKV, SKV, KV_NORM, SINK,
    WOA, SWA, WOB, SWB, COSINE, SINE, WINDOW_SLOTS, WINDOW_INDICES, COMPRESSED_INDICES,
    COMPRESSED, WINDOW, MESH_WINDOW, MESH_SIGNAL, RESIDUAL, OUT, HC_MIX, WORKSPACE,
    WIN_CTX, SIG_CTX, RANK, EPOCH, TOKENS
};
static_assert(WINDOW == 25 && RESIDUAL == 28 && OUT == 29 && WORKSPACE == 31);
static_assert(WIN_CTX == 32 && SIG_CTX == 33 && RANK == 34 && EPOCH == 35 && TOKENS == 36);

constexpr int aligned(int bytes) { return (bytes + 511) & ~511; }
enum Field {
    COLLAPSED = 0,
    SQ = COLLAPSED + 16 * 5120 * 2,
    X = SQ + 16 * 20 * 16 * 4,
    SX = X + 16 * 5120,
    INV_RMS = SX + 16 * 160,
    Q_PROJ = INV_RMS + aligned(16 * 4),
    Q_SQ = Q_PROJ + 16 * 1280 * 2,
    QB_X = Q_SQ + aligned(20 * 16 * 4),
    QB_SX = QB_X + 16 * 1280,
    KV_PROJ = QB_SX + aligned(16 * 40),
    QUERY = KV_PROJ + 16 * 512 * 2,
    PARTS = QUERY + 16 * 4096 * 2,
    PAYLOAD = PARTS + (dspark::WIDTH + 1) * 5 * 4224 * 4,
    SCALES = PAYLOAD + 16 * 4096,
    QUANT = SCALES + 16 * 128,
    SCALES_B = QUANT + 16 * 1024,
    MIXES = SCALES_B + 16 * 32
};
static_assert(PARTS % 512 == 0);
static_assert(MIXES + 64 * 32 * 4 + 512 == (dspark::WIDTH == 5 ? 1080832 : 1249792));
template <class T> __aicore__ inline __gm__ T* data(__gm__ int64_t* args, Field field);

#if defined(__DAV_CUBE__)
constexpr Arg PARTIAL = OUT;
namespace gather {
// QUERY is a contiguous workspace field. The index tensors retain their descriptor strides.
__aicore__ inline int64_t row_stride(__gm__ int64_t*, Field) { return 4096; }
} // namespace gather
#endif
} // namespace
#include "mega_attn_impl.hpp"
#include "mega_hc_mesh.hpp"
#include "mega_reuse_qkv_vf.hpp"

namespace {
static_assert(PART_COUNT == 5 && PART_STRIDE == 4224);
using QBPipe = TPipe<0, Direction::DIR_C2V, 4096, 2, 2, true>;

#if defined(__DAV_CUBE__)
constexpr int QKV_X_BASE = 337920;
constexpr int QB_X_BASE = 172032;
// Put HC scratch above Q-B. After HC retires, both KV halves can use
// their final L1 addresses on all clusters while Q-B runs.
constexpr int HC_SCRATCH = 192 * 1024;
constexpr int HC_PRELOAD = HC_SCRATCH + HC_WEIGHT_BASE;
static_assert(5120 * 64 + 160 * 64 == QKV_X_BASE && QKV_X_BASE + 16 * (5120 + 160) <= 512 * 1024);
static_assert(1280 * 128 + 40 * 128 <= QB_X_BASE && QB_X_BASE + 16 * (1280 + 40) <= 512 * 1024);
static_assert(QB_X_BASE + 16 * (1280 + 40) <= HC_SCRATCH && HC_SCRATCH <= GATHER_KV_LO);
static_assert(HC_PRELOAD + 4 * HC_WEIGHT_BYTES <= 512 * 1024);
static_assert(QB_X_BASE + 16 * (1280 + 40) <= gather::WINDOW_KV_LO);

template <int K, int N, int Width, int WeightBase = 0>
__aicore__ inline void preload(Args args, Arg weight, Arg scale, int panel) {
    Mat<K, N> w;
    ScaleB<K, N> sw;
    TASSIGN(w, WeightBase);
    TASSIGN(sw, WeightBase + K * N);
    load_panel<K, N, Width>(w, sw, data<F8>(args, weight), data<E8>(args, scale), panel);
}

template <int FullK, int K, int N, int Base, class Pipe, int WeightBase = 0, bool WaitPreloadEv2 = false>
__aicore__ inline void project_panel(Args args, int worker, Field input, Field scales) {
    Mat<FullK, N> w;
    ScaleB<FullK, N> sw;
    TASSIGN(w, WeightBase);
    TASSIGN(sw, WeightBase + FullK * N);
    Mat<16, FullK> x;
    ScaleA<FullK> sx;
    load_activation<FullK, Base, Base + 16 * FullK, 8>(
        x, sx, data<F8>(args, input), data<E8>(args, scales), (worker & 1) != 0);
    if constexpr (WaitPreloadEv2)
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    Acc<N> acc;
    project<FullK, K, N>(x, sx, w, sw, acc, true);
    // Drain the local pipe's free credit before gather reuses the intra-block flags.
    Pipe pipe(nullptr, 0, 0);
    // Q-A, KV and Q-B each have up to eight live rows.
    using LiveAcc = Tile<TileType::Acc, float, 16, N, BLayout::ColMajor, 8, N, SLayout::RowMajor, 1024>;
    LiveAcc live;
    TASSIGN(live, 0);
    TPUSH<Pipe, LiveAcc, ONE>(pipe, live);
}

template <int FullK, int K, int N, int Base, int OutPitch, int WeightBase = 0, bool WaitPreloadEv2 = false>
__aicore__ inline void project_direct(Args args, int worker, Field input, Field scales, __gm__ BF* dst) {
    Mat<FullK, N> w;
    ScaleB<FullK, N> sw;
    TASSIGN(w, WeightBase);
    TASSIGN(sw, WeightBase + FullK * N);
    Mat<16, FullK> x;
    ScaleA<FullK> sx;
    load_activation<FullK, Base, Base + 16 * FullK, 8>(
        x, sx, data<F8>(args, input), data<E8>(args, scales), (worker & 1) != 0);
    if constexpr (WaitPreloadEv2)
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    Acc<N> acc;
    project<FullK, K, N>(x, sx, w, sw, acc, true);
    using LiveAcc = Tile<TileType::Acc, float, 16, N, BLayout::ColMajor, 8, N, SLayout::RowMajor, 1024>;
    LiveAcc live;
    TASSIGN(live, 0);
    ND<BF, 8, N, OutPitch> gm(dst);
    TSTORE(gm, live);
}

__aicore__ inline void reuse_cube(Args args, int worker, int active) {
    // The four HC accumulators remain in L0C across all 10 continuous HC slices.
    const auto saved = get_ctrl();
    set_ctrl(sbitset0(saved, pto::MAD_MODE_BIT));
    HcAcc acc(active);
    TASSIGN(acc, 0);
    if (worker < 28) {
        // Non-HC Cubes pre-arrive ATTN_AIC_HC_DONE upfront; non-KV Cubes pre-arrive ATTN_AIC_KV_DONE.
        mega_sync::aic_signal<ATTN_AIC_HC_DONE>();
        if (worker < 20)
            mega_sync::aic_signal<ATTN_AIC_KV_DONE>();
        if (worker < 20)
            preload<5120, 64, 1280>(args, WQA, SQA, worker);
        else
            preload<5120, 64, 512>(args, WKV, SKV, worker - 20);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        mega_sync::aic_wait_aiv0<ATTN_LOCAL_NORM_READY, PIPE_MTE2>();
        if (worker < 20) {
            project_panel<5120, 512, 64, QKV_X_BASE, ProjectionPipe<8>, 0, true>(args, worker, X, SX);
        } else {
            // Direct Cube Fixpipe TSTORE for WKV eliminates C2V + store_qkv on workers 20..27.
            project_direct<5120, 512, 64, QKV_X_BASE, 512, 0, true>(
                args, worker, X, SX, data<BF>(args, KV_PROJ) + (worker - 20) * 64);
            mega_sync::aic_signal<ATTN_AIC_KV_DONE>();
            mega_sync::aic_forward_to_aiv<ATTN_AIC_KV_DONE, ATTN_LOCAL_KV_READY, false, true>();
        }
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        // Release QKV L1 immediately so AIVs (especially dual clusters 16..23) can insert KV.
        mega_sync::aic_signal_both<ATTN_LOCAL_QKV_L1_FREE, PIPE_MTE1>();
        preload<1280, 128, 4096>(args, WQB, SQB, worker);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        mega_sync::aic_wait_aiv0<ATTN_LOCAL_QBNORM_READY, PIPE_MTE2>();
        if (worker % 4 == 3)
            project_panel<1280, 256, 128, QB_X_BASE, QBPipe, 0, true>(args, worker, QB_X, QB_SX);
        else
            project_direct<1280, 256, 128, QB_X_BASE, 4096, 0, true>(
                args, worker, QB_X, QB_SX, data<BF>(args, QUERY) + worker * 128);
        mega_sync::aic_signal<ATTN_AIC_QB_DONE>();
        if (worker < 20)
            mega_sync::aic_wait<ATTN_AIC_KV_DONE, PIPE_FIX>();
        mega_sync::aic_forward_to_aiv<ATTN_AIC_HC_DONE, ATTN_LOCAL_HC_READY, false, true>();
    } else {
        mega_sync::aic_signal<ATTN_AIC_KV_DONE>();
        preload<1280, 128, 4096>(args, WQB, SQB, worker);
        if (active > 0)
            preload_hc<0, 4, HC_PRELOAD>(args, worker - 28);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        mega_sync::aic_wait_aiv0<ATTN_LOCAL_RESIDUAL_READY, PIPE_MTE2>();
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        // Run all 10 HC slices continuously without mid-projection SYNCALL interruptions.
        if (active > 0) {
            hc_slice<HC_PRELOAD, HC_SCRATCH>(args, worker - 28, active, acc, 0, 4, false);
            hc_slice<-1, HC_SCRATCH>(args, worker - 28, active, acc, 4, 10, true);
        }
        mega_sync::aic_signal<ATTN_AIC_HC_DONE>();
        mega_sync::aic_forward_to_aiv<ATTN_AIC_HC_DONE, ATTN_LOCAL_HC_READY, false, true>();
        mega_sync::aic_signal_both<ATTN_LOCAL_QKV_L1_FREE, PIPE_MTE1>();
        if (active > 0) {
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        }
        mega_sync::aic_wait_aiv0<ATTN_LOCAL_QBNORM_READY, PIPE_MTE2>();
        if (worker % 4 == 3)
            project_panel<1280, 256, 128, QB_X_BASE, QBPipe, 0, false>(args, worker, QB_X, QB_SX);
        else
            project_direct<1280, 256, 128, QB_X_BASE, 4096, 0, false>(
                args, worker, QB_X, QB_SX, data<BF>(args, QUERY) + worker * 128);
        mega_sync::aic_signal<ATTN_AIC_QB_DONE>();
        mega_sync::aic_wait<ATTN_AIC_KV_DONE, PIPE_FIX>();
    }
    // Retire Q-B L1 reads and QBPipe L0C reads before cube<8> loads WOA/WOB and starts gather.
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
    set_ctrl(saved);
}
#endif

#if defined(__DAV_VEC__)
template <int N, class Pipe>
__aicore__ inline void pop_projection(Vec<BF, 8, N>& rounded) {
    Pipe pipe(nullptr, 0, 0);
    Vec<float, 8, N> acc;
    TPOP<Pipe, decltype(acc), ONE>(pipe, acc);
    TASSIGN(rounded, 16384);
    TCVT(rounded, acc, RoundMode::CAST_RINT, SaturationMode::OFF);
    TFREE<Pipe, ONE>(pipe);
}

__aicore__ inline void store_qa(Args args, int worker, int active) {
    Vec<BF, 8, 64> rounded;
    pop_projection<64, ProjectionPipe<8>>(rounded);
    Vec<float, 1, 16> sums;
    TASSIGN(sums, 18432);
    querySquaresVF<decltype(rounded), decltype(sums)>(sums.data(), rounded.data(), active);
    computed();
    store_vec<BF, 8, 64, 1280>(data<BF>(args, Q_PROJ) + worker * 64, rounded);
    store_vec<float, 1, 16>(data<float>(args, Q_SQ) + worker * 16, sums);
}

__aicore__ inline void query_norm_quant(Args args, int strip, int active) {
    const int col = strip * 64;
    Vec<BF, 16, 64> source, normalized;
    Vec<float, 20, 16> sums;
    Vec<BF, 1, 64> gamma;
    TASSIGN(source, 0);
    if (active > 0) {
        Tile<TileType::Vec, BF, 16, 64, BLayout::RowMajor, -1, 64> live(active);
        TASSIGN(live, 0);
        load_rows<BF, 64, 1280>(live, data<BF>(args, Q_PROJ) + col, active);
    }
    load_vec<float, 20, 16>(sums, 2048, data<float>(args, Q_SQ));
    load_vec<BF, 1, 64>(gamma, 3584, data<BF>(args, Q_NORM) + col);
    TASSIGN(normalized, 4096);
    loaded();
    queryNormVF<decltype(source), decltype(sums), decltype(gamma)>(
        normalized.data(), source.data(), sums.data(), gamma.data(), active);
    // A single pair of group-32 exponents per row is already in MX_A_ZZ order (no TMOV transpose).
    Vec<int8_t, 16, 64> packed;
    Vec<BF, 1, 32> maximum, scale;
    Tile<TileType::Vec, uint8_t, 1, 32, BLayout::RowMajor, 1, 32, SLayout::NoneBox, 32> exponents;
    TASSIGN(packed, 6144);
    TASSIGN(maximum, 7168);
    TASSIGN(scale, 7424);
    TASSIGN(exponents, 7680);
    TQUANT<1, MxQuantAlg::OcpMxFp8E4M3>(packed, normalized, &exponents, &maximum, &scale);
    computed();
    store_vec<int8_t, 16, 64, 1280>(data<int8_t>(args, QB_X) + col, packed);
    store_vec<uint8_t, 1, 32>(data<uint8_t>(args, QB_SX) + strip * 32, exponents);
}

__aicore__ inline void publish_window_row(Args args, int row, int active) {
    Vec<int64_t, 1, 8> slots;
    load_vec<int64_t, 1, 8>(slots, 3584, data<int64_t>(args, WINDOW_SLOTS));
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    const int64_t slot = slots.GetValue(row);
    if (slot < 0)
        return;
    // Only the last token targeting a slot publishes its row.
    for (int r = row + 1; r < active; ++r) {
        if (slots.GetValue(r) == slot)
            return;
    }

    Vec<BF, 1, 512> kv, gamma;
    Vec<float, 1, 32> cos, sin;
    Vec<uint8_t, 1, 544> packed;
    load_vec<BF, 1, 512>(kv, 0, data<BF>(args, KV_PROJ) + row * 512);
    load_vec<BF, 1, 512>(gamma, 1024, data<BF>(args, KV_NORM));
    load_vec<float, 1, 32>(cos, 2048, data<float>(args, COSINE) + row * 32);
    load_vec<float, 1, 32>(sin, 2304, data<float>(args, SINE) + row * 32);
    TASSIGN(packed, 2560);
    loaded();
    windowVF<decltype(packed), decltype(kv), decltype(gamma), decltype(cos)>(
        packed.data(), kv.data(), gamma.data(), cos.data(), sin.data(), 1);
    computed();
    store_vec<uint8_t, 1, 544>(data<uint8_t>(args, WINDOW) + slot * 544, packed);
}

__aicore__ inline void query_rope(Args args, int worker) {
    Vec<BF, 8, 128> rounded;
    pop_projection<128, QBPipe>(rounded);
    if (worker % 4 == 3) {
        Vec<float, 8, 32> cos, sin;
        Vec<BF, 8, 64> tail;
        load_vec<float, 8, 32>(cos, 20480, data<float>(args, COSINE));
        load_vec<float, 8, 32>(sin, 22528, data<float>(args, SINE));
        TASSIGN(tail, 24576);
        loaded();
        queryRopeVF<decltype(rounded), decltype(cos), decltype(tail)>(
            tail.data(), rounded.data(), cos.data(), sin.data());
        TINSERT(rounded, tail, 0, 64);
    }
    computed();
    store_vec<BF, 8, 128, 4096>(data<BF>(args, QUERY) + worker * 128, rounded);
}

__aicore__ inline void reuse_vector(Args args, int worker, int active) {
    const int lane = get_sub_block_id(args);
    const int v = worker * 2 + lane;
    auto mix = data<float>(args, MOE_MIX);
    mesh_normalize_tickets<28, 32, 0, 28, ATTN_LOCAL_RESIDUAL_READY, ATTN_LOCAL_NORM_READY>(
        args, v, active, mix, mix + 64, mix + 128);

    // QKV uses low UB addresses. Keep the immutable compressed rows and their
    // IDs above that scratch through both barriers. Window rows are still live.
    static_assert(gather::RAW_UB >= 34304);
    const bool paired = dspark::WIDTH == 7 && pair_windows(active, 32);
    const int part = dspark::WIDTH == 5 ? worker : first_partition(worker, paired);
    const bool has_part = worker < active * PART_COUNT;
    const bool is_window_part = has_part && part % PART_COUNT == 0;
    const bool dual = has_window(worker, paired);
    if (has_part && !is_window_part)
        gather::gather_compressed(args, part, lane);

    // WKV uses direct Cube Fixpipe TSTORE; only Q-A (workers 0..19 lane 0) pops ProjectionPipe.
    if (lane == 0 && worker < 20)
        store_qa(args, worker, active);
    mega_sync::aiv_signal<ATTN_AIV_QA_DONE>();

    // 20-AIV query_norm_quant (v = 0..19, 64 cols each) overlaps with direct-KV publish_window_row
    // (workers 20..27 lane 1, waiting only on ATTN_LOCAL_KV_READY from their own WKV Cubes so
    // lane 0 on all 32 clusters immediately forwards ATTN_LOCAL_QBNORM_READY to WQB).
    if (v < 20) {
        mega_sync::aiv_signal<ATTN_AIV_WINDOW_DONE>();
        mega_sync::aiv_wait<ATTN_AIV_QA_DONE, PIPE_MTE2>();
        query_norm_quant(args, v, active);
        mega_sync::aiv_signal<ATTN_AIV_QBNORM_DONE>();
        // Retire this AIV's own Q-B norm TSTORE before prepare_kv reuses low UB on PIPE_V/PIPE_MTE2.
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
    } else if (lane == 1 && worker >= 20 && worker < 28) {
        const int row = worker - 20;
        mega_sync::aiv_signal<ATTN_AIV_QBNORM_DONE>();
        if (row < active) {
            wait_intra_block(PIPE_MTE2, ATTN_LOCAL_KV_READY);
            publish_window_row(args, row, active);
            mega_sync::aiv_signal<ATTN_AIV_WINDOW_DONE>();
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        } else {
            mega_sync::aiv_signal<ATTN_AIV_WINDOW_DONE>();
            wait_intra_block(PIPE_MTE3, ATTN_LOCAL_KV_READY);
        }
        mega_sync::aiv_wait<ATTN_AIV_QA_DONE, PIPE_MTE3>();
    } else {
        mega_sync::aiv_signal<ATTN_AIV_QBNORM_DONE>();
        mega_sync::aiv_signal<ATTN_AIV_WINDOW_DONE>();
        mega_sync::aiv_wait<ATTN_AIV_QA_DONE, PIPE_MTE3>();
    }
    mega_sync::aiv_forward_to_aic<ATTN_AIV_QBNORM_DONE, ATTN_LOCAL_QBNORM_READY>(lane == 0);

    // Wait only for this cluster's own QKV/HC L1 release before decoding KV into L1.
    wait_intra_block(PIPE_MTE3, ATTN_LOCAL_QKV_L1_FREE);
    if (dual) {
        set_flag(PIPE_V, PIPE_S, EVENT_ID7);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
        set_ctrl(sbitset1(get_ctrl(), 60));
        gather::prepare_kv(args, part, lane);
        mega_sync::aiv_wait<ATTN_AIV_WINDOW_DONE, PIPE_MTE2>();
        gather::prepare_kv<true>(args, part / PART_COUNT * PART_COUNT, lane);
        set_flag(PIPE_V, PIPE_S, EVENT_ID7);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
        set_ctrl(sbitset0(get_ctrl(), 60));
    } else if (has_part) {
        if (is_window_part)
            mega_sync::aiv_wait<ATTN_AIV_WINDOW_DONE, PIPE_MTE2>();
        set_flag(PIPE_V, PIPE_S, EVENT_ID7);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
        set_ctrl(sbitset1(get_ctrl(), 60));
        gather::prepare_kv(args, part, lane);
        set_flag(PIPE_V, PIPE_S, EVENT_ID7);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
        set_ctrl(sbitset0(get_ctrl(), 60));
        if (!is_window_part)
            mega_sync::aiv_wait<ATTN_AIV_WINDOW_DONE, PIPE_MTE3>();
    } else {
        mega_sync::aiv_wait<ATTN_AIV_WINDOW_DONE, PIPE_MTE3>();
    }
    // Notify only this cluster's Cube that its private L1 KV tiles are staged.
    set_intra_block(PIPE_MTE3, ATTN_LOCAL_KV_STAGED);

    // Only the 8 RoPE tail heads (worker % 4 == 3) run query_rope on AIV0; the 24 non-RoPE heads
    // are written directly to QUERY by Cube Fixpipe.
    if (lane == 0 && worker % 4 == 3) {
        if (dual || has_part) {
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        }
        query_rope(args, worker);
    }
    mega_sync::aiv_signal<ATTN_AIV_QUERY_DONE>();
    mega_sync::aiv_forward_to_aic<ATTN_AIV_QUERY_DONE, ATTN_LOCAL_QUERY_READY>(lane == 0);
}

// Run four 64-byte-aligned Sinkhorn strips on idle lane-1 AIVs during O-A so both K=5
// and K=7 hide Sinkhorn completely behind O-A instead of extending past O-B.
struct OASinkhorn {
    __aicore__ static inline void run(Args args, int worker, int) {
        wait_intra_block(PIPE_MTE2, ATTN_LOCAL_HC_READY);
        if (worker < 4) {
            set_flag(PIPE_V, PIPE_S, EVENT_ID7);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
            const auto saved = get_ctrl();
            set_ctrl(sbitset0(saved, 60));
            packed_sinkhorn<4>(args, worker * 4);
            set_flag(PIPE_V, PIPE_S, EVENT_ID7);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
            set_ctrl(saved);
        }
    }
};
#endif
} // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    set_atomic_none();
    const int worker = get_block_idx(args);
    const int active = static_cast<int>(args[TOKENS]);
#if defined(__DAV_CUBE__)
    reuse_cube(args, worker, active);
    if constexpr (dspark::WIDTH == 7)
        cube<8, true>(args, worker, 32, 2, data<float>(args, PARTS));
    else
        cube<8, true>(args, worker, 32, 2);
#elif defined(__DAV_VEC__)
    set_mask_norm();
    set_vector_mask(-1, -1);
    set_ctrl(sbitset0(get_ctrl(), 60));
    reuse_vector(args, worker, active);
    set_flag(PIPE_V, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
    set_ctrl(sbitset1(get_ctrl(), 60));
    set_mask_norm();
    set_vector_mask(-1, -1);
    // INV_RMS and MIXES are published before Gather; O-A leaves lane 1 free for Sinkhorn.
    vector_project<NoIdleGather, true, 8, OASinkhorn>(args, worker, 32);
#endif
    pipe_barrier(PIPE_ALL);
}
