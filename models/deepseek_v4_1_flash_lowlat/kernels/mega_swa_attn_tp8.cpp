// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// TP8 fresh SWA attention (128-key causal sliding window) through the O-B partial.
// Launch 32 mixed clusters with sync_start=True. Reads x_hc directly with zero residual copy,
// zero KV_STAGE GM roundtrip (L1-resident 128-key decode), direct Cube Fixpipe for WKV and
// 24 non-RoPE WQB panels, 8-AIV QNorm, and fine-grained FFTS tickets (zero SYNCALL).
#include "dspark_width.hpp"
#include <cstdint>
#include <pto/pto-inst.hpp>

namespace {
enum Arg {
    X_HC_IN, PRE_MIX, NORM_WEIGHT, FUNCTION, HC_SCALE, HC_BASE,
    WQA, SQA, Q_NORM, WQB, SQB, WKV, SKV, KV_NORM, SINK,
    WOA, SWA, WOB, SWB, COSINE, SINE, WINDOW_SLOTS, WINDOW_INDICES,
    WINDOW, OUT, HC_MIX, WORKSPACE, TOKENS
};
static_assert(WINDOW == 23 && OUT == 24 && HC_MIX == 25 && WORKSPACE == 26 && TOKENS == 27);
constexpr int SWA_MAX_T = dspark::WIDTH + 1;
static_assert(SWA_MAX_T <= 8);

// Unused mesh argument aliases required by mega_hc_mesh.hpp's shared helpers (only hc_slice,
// quantize_norm, and packed_sinkhorn are called here; hc_slice reads X_HC_IN directly).
constexpr Arg RESIDUAL = X_HC_IN;
constexpr Arg MESH_WINDOW = WINDOW;
constexpr Arg MESH_SIGNAL = WINDOW;
constexpr Arg WIN_CTX = TOKENS;
constexpr Arg SIG_CTX = TOKENS;
constexpr Arg RANK = TOKENS;
constexpr Arg EPOCH = TOKENS;

constexpr int aligned(int bytes) { return (bytes + 511) & ~511; }
enum Field {
    COLLAPSED = 0,
    SQ = COLLAPSED + 16 * 5120 * 2,
    X = SQ + 16 * 20 * 16 * 4,
    SX = X + 16 * 5120,
    INV_RMS = SX + 16 * 160,
    Q_PROJ = INV_RMS + aligned(16 * 4),
    QB_X = Q_PROJ + 16 * 1280 * 2 + aligned(20 * 16 * 4),
    QB_SX = QB_X + 16 * 1280,
    KV_PROJ = QB_SX + aligned(16 * 40),
    QUERY = KV_PROJ + 16 * 512 * 2,
    ATTN_OUT = QUERY + 16 * 4096 * 2,
    PAYLOAD = ATTN_OUT + 16 * 4096 * 2,
    SCALES = PAYLOAD + 16 * 4096,
    QUANT = SCALES + 16 * 128,
    SCALES_B = QUANT + 16 * 1024,
    MIXES = SCALES_B + 16 * 32
};
constexpr int WORKSPACE_BYTES = MIXES + 64 * 32 * 4 + 512;
static_assert(QUERY == 349696 && ATTN_OUT == 480768 && PAYLOAD == 611840);
static_assert(MIXES == 696320 && WORKSPACE_BYTES == 705024);
template <class T> __aicore__ inline __gm__ T* data(__gm__ int64_t* args, Field field);

#if defined(__DAV_CUBE__)
constexpr Arg PARTIAL = OUT;
namespace gather {
__aicore__ inline int64_t row_stride(__gm__ int64_t*, Field) { return 4096; }
} // namespace gather
#else
namespace gather {
constexpr Arg COMPRESSED = WINDOW;
constexpr Arg COMPRESSED_INDICES = WINDOW_INDICES;
} // namespace gather
constexpr Field PARTS = ATTN_OUT;
#endif
} // namespace
#include "mega_attn_impl.hpp"
#include "mega_hc_mesh.hpp"
#include "mega_reuse_qkv_vf.hpp"

namespace {
// Distinct, single-generation FFTS and intra-cluster ticket IDs (zero reuse, zero collisions).
constexpr int LOCAL_QA_READY = 1; // C -> V0, clusters 0..7 before any Q-B pipe use.
constexpr uint16_t SWA_AIC_KV_DONE = 1;
constexpr uint16_t SWA_AIC_QUERY_DONE = 2;
constexpr uint16_t SWA_AIV_ATTN_OUT_DONE = 9;
constexpr uint16_t SWA_AIV_PAYLOAD_DONE = 10;
constexpr uint16_t SWA_AIV_OA_DONE = 11;

constexpr int SWA_LOCAL_OA_READY = 2;      // V0 -> C (all 32)
constexpr int SWA_LOCAL_KV_READY = 3;      // C -> V1 (all 32, 19 on C)
constexpr int SCORE_READY = 4;             // C -> V0 & V1 (0..active-1)
constexpr int PROB_READY = 5;              // V0 & V1 -> C (0..active-1)
constexpr int VALUE_READY = 6;             // C -> V0 & V1 (0..active-1)
constexpr int SWA_LOCAL_MIX_ZERO = 7;      // V0 -> C (28..31)
constexpr int SWA_LOCAL_NORM_READY = 8;    // V0 -> C (0..27)
constexpr int SWA_LOCAL_QBNORM_READY = 9;  // V0 -> C (all 32)
constexpr int SWA_LOCAL_ROPE_DONE = 10;    // V0 -> C (worker % 4 == 3)
constexpr int SWA_LOCAL_QB_L1_FREE = 11;   // C -> V0 & V1 (0..active-1, 11 & 27)
constexpr int SWA_LOCAL_KV_L1_READY = 12;  // V0 & V1 -> C (0..active-1, 12 & 28)
constexpr int SWA_LOCAL_PAYLOAD_READY = 13; // V0 -> C (all 32)
// Intra-block 14 (+30) is reserved for OAPipe entry gate (same as mega_dspark_attn_tp8).
constexpr int SWA_LOCAL_HC_READY = 15;     // C -> V0 & V1 (all 32, 15 & 31)

// L1 layout for 128-key (2 x 64) causal SWA on clusters 0..active-1:
// 100% disjoint from WOB_BASE_LO (270336) so WOB preloads before attention.
constexpr int KEY_L1 = 0;
constexpr int QUERY_L1 = KEY_L1 + 2 * 64 * 512 * 2;
constexpr int PROB_L1 = QUERY_L1 + 16 * 512 * 2;
static_assert(QUERY_L1 == 131072 && PROB_L1 == 147456 && PROB_L1 + 2 * 16 * 64 * 2 <= WOB_BASE_LO);

// UB layout for 2-panel SWA attention (strictly below gather::RAW_UB = 157696).
constexpr int SCORE_UB = 0;
constexpr int PROB_UB = 4096;
constexpr int STATE_UB = 8192;
constexpr int SLOTS_UB = 9216;
constexpr int SINK_UB = 10240;
constexpr int VALUE_UB = 12288;
constexpr int RESULT_UB = VALUE_UB + 2 * 4 * 512 * 4;
static_assert(SCORE_UB + 2 * 4 * 64 * 4 <= PROB_UB && PROB_UB + 2 * 5 * 64 * 2 <= STATE_UB);
static_assert(STATE_UB + 2 * 64 * 4 <= SLOTS_UB && SLOTS_UB + 128 * 4 <= SINK_UB);
static_assert(SINK_UB + 8 * 4 <= VALUE_UB && RESULT_UB + 4 * 512 * 2 <= 157696);
#if defined(__DAV_VEC__)
static_assert(RESULT_UB + 4 * 512 * 2 <= gather::RAW_UB);
#endif

using QBPipe = TPipe<0, Direction::DIR_C2V, 4096, 2, 2, true>;

#if defined(__DAV_CUBE__)
__aicore__ inline void swa_prolog_cube(Args args, int worker, int active) {
    qkv_prolog_cube<QBPipe, SWA_AIC_KV_DONE, SWA_AIC_QUERY_DONE, LOCAL_QA_READY, SWA_LOCAL_KV_READY,
                    SWA_LOCAL_NORM_READY, SWA_LOCAL_QBNORM_READY, SWA_LOCAL_MIX_ZERO,
                    SWA_LOCAL_HC_READY, SWA_LOCAL_ROPE_DONE, SWA_LOCAL_QB_L1_FREE>(
        args, worker, active, data<float>(args, X_HC_IN));
}

constexpr int L0_BANK = 32768;
constexpr int PV_BASE = 16384;
static_assert(2 * 16 * 256 * 2 <= 64 * 1024 && 2 * 16 * 64 * 2 <= 64 * 1024);
static_assert(256 * 64 * 2 == L0_BANK && 2 * L0_BANK <= 64 * 1024);
static_assert(2 * 16 * 64 * 4 <= PV_BASE && PV_BASE + 2 * 16 * 512 * 4 <= 256 * 1024);

__aicore__ inline void attention_cube_128() {
    // Both 64-key KV panels were decoded directly into KEY_L1 by this cluster's AIV0 & AIV1,
    // and QUERY was preloaded into QUERY_L1 ahead of SWA_LOCAL_KV_L1_READY.
    gather::Mat<16, 512> padded;
    TASSIGN(padded, QUERY_L1);
    gather::KVTile kv[2];
    for (int j = 0; j < 2; ++j)
        TASSIGN(kv[j], KEY_L1 + j * 65536);

    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    mega_sync::aic_wait_both<SWA_LOCAL_KV_L1_READY, PIPE_MTE1>();

    gather::Left<16, 256> q[2];
    for (int b = 0; b < 2; ++b) {
        TASSIGN(q[b], b * 8192);
        TEXTRACT(q[b], padded, 0, b * 256);
        set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(b));
    }
    for (int j = 0; j < 2; ++j) {
        gather::KVTranspose key;
        gather::Acc<16, 64> score;
        TASSIGN(key, KEY_L1 + j * 65536);
        TASSIGN(score, j * 4096);
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const auto event = static_cast<event_t>(b);
            gather::Right<256, 64> k;
            TASSIGN(k, b * L0_BANK);
            wait_flag(PIPE_M, PIPE_MTE1, event);
            TEXTRACT(k, key, b * 256, 0);
            set_flag(PIPE_MTE1, PIPE_M, event);
            wait_flag(PIPE_MTE1, PIPE_M, event);
            if (b == 0)
                TMATMUL(score, q[b], k);
            else
                TMATMUL_ACC(score, score, q[b], k);
            set_flag(PIPE_M, PIPE_MTE1, event);
        }
    }
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    for (int j = 0; j < 2; ++j)
        send_heads<64>(SCORE_UB + j * 1024, j * 4096);
    gather::signal_both<PIPE_FIX>(SCORE_READY);

    gather::wait_both<PIPE_MTE1>(PROB_READY);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    for (int j = 0; j < 2; ++j) {
        gather::Mat<16, 64> prob;
        gather::Left<16, 64> p;
        TASSIGN(prob, PROB_L1 + j * 2048);
        TASSIGN(p, j * 2048);
        TEXTRACT(p, prob, 0, 0);
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const auto event = static_cast<event_t>(b);
            gather::Right<64, 256> value;
            gather::Acc<16, 256> pv;
            TASSIGN(value, b * L0_BANK);
            TASSIGN(pv, PV_BASE + j * 32768 + b * 16384);
            wait_flag(PIPE_M, PIPE_MTE1, event);
            TEXTRACT(value, kv[j], 0, b * 256);
            set_flag(PIPE_MTE1, PIPE_M, event);
            wait_flag(PIPE_MTE1, PIPE_M, event);
            TMATMUL(pv, p, value);
            set_flag(PIPE_M, PIPE_MTE1, event);
        }
    }
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    for (int j = 0; j < 2; ++j)
        send_heads<512>(VALUE_UB + j * 8192, PV_BASE + j * 32768);
    gather::signal_both<PIPE_FIX>(VALUE_READY);
}

__aicore__ inline void swa_back_cube(Args args, int worker, int active) {
    const auto saved = get_ctrl();
    set_ctrl(sbitset0(saved, pto::MAD_MODE_BIT));
    Mat<4096, 64> wa;
    ScaleB<4096, 64> sa;
    Mat<1024, 160> wb;
    ScaleB<1024, 160> sb;
    TASSIGN(wa, WOA_BASE);
    TASSIGN(sa, SWA_BASE);
    TASSIGN(wb, WOB_BASE_LO);
    TASSIGN(sb, SWB_BASE_LO);

    // Remap O-A from workers 0..15 to workers 16..31 so ALL 16 O-A Cubes preload both
    // WOA (264 KiB) and WOB (165 KiB) and pre-stage L0B banks completely overlapped with attention!
    if (worker < active) {
        load_panel<1024, 160, 5120>(wb, sb, data<F8>(args, WOB), data<E8>(args, SWB), worker);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        mega_sync::aic_wait<SWA_AIC_QUERY_DONE, PIPE_MTE2>();
        gather::QLoad<512> query(8);
        TASSIGN(query, QUERY_L1);
        load_rows<BF, 512, 512>(query, data<BF>(args, QUERY) + worker * 4096, 8);
        set_ctrl(sbitset0(get_ctrl(), 51));
        attention_cube_128();
        set_ctrl(sbitset0(saved, pto::MAD_MODE_BIT));
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        stage_rhs_nz<1024, 128, 160, WOB_BASE_LO, SWB_BASE_LO>();
    } else if (worker >= 16) {
        load_panel<4096, 64, 1024>(wa, sa, data<F8>(args, WOA), data<E8>(args, SWA), worker - 16);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
        load_panel<1024, 160, 5120>(wb, sb, data<F8>(args, WOB), data<E8>(args, SWB), worker);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
        stage_rhs_nz<4096, 512, 64, WOA_BASE, SWA_BASE>();
        mega_sync::aic_wait<SWA_AIC_QUERY_DONE, PIPE_FIX>();
    } else {
        load_panel<1024, 160, 5120>(wb, sb, data<F8>(args, WOB), data<E8>(args, SWB), worker);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        stage_rhs_nz<1024, 128, 160, WOB_BASE_LO, SWB_BASE_LO>();
        mega_sync::aic_wait<SWA_AIC_QUERY_DONE, PIPE_FIX>();
    }

    mega_sync::aic_wait_aiv0<SWA_LOCAL_PAYLOAD_READY, PIPE_MTE2>();
    OAPipe pipe(nullptr, 0, 0);
    set_intra_block(PIPE_MTE1, 14);
    set_intra_block(PIPE_MTE1, 30);
    if (worker >= 16) {
        Mat<16, 4096> x;
        ScaleA<4096> sx;
        load_activation<4096, ACT_BASE, SACT_BASE, 16>(
            x, sx, data<F8>(args, PAYLOAD), data<E8>(args, SCALES), (worker & 1) != 0);
        Acc<64> acc;
        project_resident<4096, 512, 64>(x, sx, wa, sa, acc);
        TPUSH<OAPipe, Acc<64>, ONE>(pipe, acc);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        stage_rhs_nz<1024, 128, 160, WOB_BASE_LO, SWB_BASE_LO>();
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
    }

    mega_sync::aic_wait_aiv0<SWA_LOCAL_OA_READY, PIPE_MTE2>();
    Mat<16, 1024> x;
    ScaleA<1024> sx;
    load_activation<1024, ACT_BASE, SACT_BASE, 16>(
        x, sx, data<F8>(args, QUANT), data<E8>(args, SCALES_B), (worker & 1) != 0);
    Acc<160> acc;
    project_resident<1024, 128, 160>(x, sx, wb, sb, acc);
    ND<BF, 16, 160, 5120> out(data<BF>(args, OUT) + worker * 160);
    TSTORE(out, acc);
    if (worker < 28)
        mega_sync::aic_forward_to_aiv<ATTN_AIC_HC_DONE, SWA_LOCAL_HC_READY, true, true>();
    set_ctrl(saved);
}
#endif

#if defined(__DAV_VEC__)
__aicore__ inline void swa_prolog_vector(Args args, int worker, int active) {
    const int lane = get_sub_block_id(args);
    fresh_hc_normalize<8, false, SWA_LOCAL_MIX_ZERO, SWA_LOCAL_NORM_READY, true>(
        args, worker * 2 + lane, active, data<float>(args, X_HC_IN), data<float>(args, PRE_MIX), COLLAPSED);

    // Query ownership follows token rows. The other lane publishes KV.
    if (lane == 0 && worker < 8) {
        mega_sync::aiv_signal<ATTN_AIV_WINDOW_DONE>();
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        query_norm_quant_row<LOCAL_QA_READY>(data<BF>(args, Q_NORM), data<BF>(args, Q_PROJ),
                                             data<int8_t>(args, QB_X), data<uint8_t>(args, QB_SX), worker, active);
        mega_sync::aiv_signal<ATTN_AIV_QBNORM_DONE>();
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
    } else {
        mega_sync::aiv_signal<ATTN_AIV_QBNORM_DONE>();
        if (lane == 1) {
            wait_intra_block(PIPE_MTE2, SWA_LOCAL_KV_READY);
            if (worker < active) {
                publish_window_row_gm(data<int64_t>(args, WINDOW_SLOTS), data<BF>(args, KV_PROJ),
                                      data<BF>(args, KV_NORM), data<float>(args, COSINE),
                                      data<float>(args, SINE), data<uint8_t>(args, WINDOW), worker, active);
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
                set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
                wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
            }
        }
        mega_sync::aiv_signal<ATTN_AIV_WINDOW_DONE>();
    }
    mega_sync::aiv_forward_to_aic<ATTN_AIV_QBNORM_DONE, SWA_LOCAL_QBNORM_READY>(lane == 0);

    // Only the 8 RoPE tail clusters (worker % 4 == 3) pop QBPipe and signal their Cube.
    if (lane == 0 && (worker & 3) == 3) {
        query_rope_row<QBPipe, false>(data<float>(args, COSINE), data<float>(args, SINE),
                                      data<BF>(args, QUERY), worker);
        set_intra_block(PIPE_MTE3, SWA_LOCAL_ROPE_DONE);
    }
}

__aicore__ inline void swa_load_kv_l1(Args args, int token, int lane) {
    // Decode this token's 128 causal window keys directly into L1 KEY_L1 [0, 131072).
    auto indices = data<int32_t>(args, WINDOW_INDICES) + token * 128 + lane * gather::VEC_KEYS;
    auto cache = data<uint8_t>(args, WINDOW);
    gather::gather_half(cache, indices, false, 0);
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(gather::EV_RAW0));
    gather::gather_half(cache, indices + gather::KEY_HALF, false, 1);
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(gather::EV_RAW1));

    set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(gather::EV_NZ0));
    set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(gather::EV_NZ1));
    wait_intra_block(PIPE_MTE3, SWA_LOCAL_QB_L1_FREE);
    gather::NzChunk nz[2];
    TASSIGN(nz[0], gather::NZ_UB);
    TASSIGN(nz[1], gather::NZ_UB + gather::NZ_STRIDE);
    for (int half = 0; half < 2; ++half) {
        const int raw_base = gather::RAW_UB + half * gather::RAW_STRIDE;
        const int id_base = gather::GATHER_ID_UB + half * gather::GATHER_ID_STRIDE;
        wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(gather::EV_RAW0 + half));
        for (int chunk = 0; chunk < 2; ++chunk) {
            gather::ChunkIds ids;
            Vec<uint8_t, 16, 544> packed_rows;
            TASSIGN(ids, id_base + chunk * 16 * (int)sizeof(int32_t));
            TASSIGN(packed_rows, raw_base + chunk * 16 * 544);
            wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(gather::EV_NZ0 + chunk));
            sparse_dequant::decode_nz<false, gather::NzChunk, decltype(packed_rows), gather::ChunkIds>(
                nz[chunk].data(), packed_rows.data(), ids.data());
            set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(gather::EV_NZ0 + chunk));
        }
        gather::Mat<gather::KEY_HALF, gather::DIM> kv;
        TASSIGN(kv, KEY_L1 + half * 65536);
        for (int chunk = 0; chunk < 2; ++chunk) {
            wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(gather::EV_NZ0 + chunk));
            TINSERT(kv, nz[chunk], lane * gather::VEC_KEYS + chunk * 16, 0);
            set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(gather::EV_NZ0 + chunk));
        }
    }
    wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(gather::EV_NZ0));
    wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(gather::EV_NZ1));
    set_intra_block(PIPE_MTE3, SWA_LOCAL_KV_L1_READY);
}

template <class Score, class Slots, class Sink, class Prob, class State>
__tf__ PTO_INTERNAL OP_NAME(TCVT) OP_TYPE(element_wise)
void swaSoftmaxVF(typename Prob::TileDType __out__ probabilities, typename State::TileDType __out__ state,
                  typename Score::TileDType __in__ scores, typename Slots::TileDType __in__ slots,
                  typename Sink::TileDType __in__ sinks, uint16_t headBase) {
    auto logits = (__ubuf__ float*)__cce_get_tile_ptr(scores);
    auto indices = (__ubuf__ int32_t*)__cce_get_tile_ptr(slots);
    auto bias = (__ubuf__ float*)__cce_get_tile_ptr(sinks) + headBase;
    auto prob = (__ubuf__ uint16_t*)__cce_get_tile_ptr(probabilities);
    auto stats = (__ubuf__ float*)__cce_get_tile_ptr(state);
    __VEC_SCOPE__ {
        MaskReg all = pset_b32(PAT_ALL), one = pset_b32(PAT_VL1), keys = pset_b16(PAT_VL64);
        MaskReg valid0, valid1;
        vector_f32 floor, zero;
        vbr(floor, -1.e30f);
        vbr(zero, 0.0f);
        vector_s32 pos0, pos1;
        vlds(pos0, indices, 0, NORM);
        vlds(pos1, indices, 64, NORM);
        vcmps_ge(valid0, pos0, 0, all);
        vcmps_ge(valid1, pos1, 0, all);
        for (uint16_t head = 0; head < 4; ++head) {
            vector_f32 x0, x1, m0, m1, both, peak, broadcast;
            vlds(x0, logits, head * 64, NORM);
            vlds(x1, logits, 256 + head * 64, NORM);
            vmuls(x0, x0, 0.0441941731f, all, MODE_ZEROING);
            vmuls(x1, x1, 0.0441941731f, all, MODE_ZEROING);
            vsel(m0, x0, floor, valid0);
            vsel(m1, x1, floor, valid1);
            vmax(both, m0, m1, all, MODE_ZEROING);
            vcmax(peak, both, all, MODE_ZEROING);
            vdup(broadcast, peak, all, POS_LOWEST, MODE_ZEROING);

            vector_f32 w0, w1, mass0, mass1, den;
            vsub(w0, m0, broadcast, all, MODE_ZEROING);
            vsub(w1, m1, broadcast, all, MODE_ZEROING);
            vexp(w0, w0, all, MODE_ZEROING);
            vexp(w1, w1, all, MODE_ZEROING);
            vsel(w0, w0, zero, valid0);
            vsel(w1, w1, zero, valid1);
            vcadd(mass0, w0, all, MODE_ZEROING);
            vcadd(mass1, w1, all, MODE_ZEROING);
            vadd(den, mass0, mass1, one, MODE_ZEROING);

            vector_bf16 r0, p0, u0, r1, p1, u1;
            vcvt(r0, w0, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vdintlv(p0, u0, r0, r0);
            auto dst0 = prob + head * 16;
            vsstb((vector_u16&)p0, dst0, uint32_t(5 << 16), keys, POST_UPDATE);
            vcvt(r1, w1, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vdintlv(p1, u1, r1, r1);
            auto dst1 = prob + 320 + head * 16;
            vsstb((vector_u16&)p1, dst1, uint32_t(5 << 16), keys, POST_UPDATE);

            vector_f32 sink, last, keep, extra, scaled, total, inv;
            vlds(sink, bias, head, BRC_B32);
            vmax(last, peak, sink, one, MODE_ZEROING);
            vsub(keep, peak, last, one, MODE_ZEROING);
            vexp(keep, keep, one, MODE_ZEROING);
            vsub(extra, sink, last, one, MODE_ZEROING);
            vexp(extra, extra, one, MODE_ZEROING);
            vmul(scaled, den, keep, one, MODE_ZEROING);
            vadd(total, scaled, extra, one, MODE_ZEROING);
            vmaxs(total, total, 1.0f, one, MODE_ZEROING);
            vdiv(inv, keep, total, one, MODE_ZEROING);
            vsts(inv, stats, head, ONEPT_B32, one);
        }
    }
}

template <class Value, class State, class Output>
__tf__ PTO_INTERNAL OP_NAME(TCVT) OP_TYPE(element_wise)
void combineSwaVF(typename Output::TileDType __out__ result, typename Value::TileDType __in__ values,
                  typename State::TileDType __in__ state) {
    auto src = (__ubuf__ float*)__cce_get_tile_ptr(values);
    auto stats = (__ubuf__ float*)__cce_get_tile_ptr(state);
    auto dst = (__ubuf__ BF*)__cce_get_tile_ptr(result);
    __VEC_SCOPE__ {
        MaskReg all = pset_b32(PAT_ALL);
        for (uint16_t head = 0; head < 4; ++head) {
            vector_f32 inv;
            vlds(inv, stats, head, BRC_B32);
            for (uint16_t chunk = 0; chunk < 8; ++chunk) {
                const uint32_t off = head * 512 + chunk * 64;
                vector_f32 a, b, value;
                vlds(a, src, off, NORM);
                vlds(b, src, off + 2048, NORM);
                vadd(value, a, b, all, MODE_ZEROING);
                vmul(value, value, inv, all, MODE_ZEROING);
                vector_bf16 rounded;
                vcvt(rounded, value, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vsts(rounded, dst, off, PK_B32, all);
            }
        }
    }
}

__aicore__ inline void attend_swa(Args args, int token, int lane) {
    Vec<int32_t, 1, 128> slots;
    Vec<float, 1, 8> sink;
    Vec<float, 8, 64> scores;
    Vec<BF, 2, 320> prob;
    Vec<float, 2, 64> state;
    load_vec<int32_t, 1, 128>(slots, SLOTS_UB, data<int32_t>(args, WINDOW_INDICES) + token * 128);
    load_vec<float, 1, 8>(sink, SINK_UB, data<float>(args, SINK));
    TASSIGN(scores, SCORE_UB);
    TASSIGN(prob, PROB_UB);
    TASSIGN(state, STATE_UB);
    loaded();
    wait_intra_block(PIPE_V, SCORE_READY);
    swaSoftmaxVF<decltype(scores), decltype(slots), decltype(sink), decltype(prob), decltype(state)>(
        prob.data(), state.data(), scores.data(), slots.data(), sink.data(), lane * 4);
    computed();
    // Eight NZ blocks (2 panels x 4 blocks), each with four live rows owned by this lane.
    auto dst = (__cbuf__ uint16_t*)(uint64_t)(PROB_L1 + lane * 4 * 32);
    copy_ubuf_to_cbuf(dst, (__ubuf__ uint16_t*)PROB_UB, 0, 8, 4, 1, 12);
    set_intra_block(PIPE_MTE3, PROB_READY);

    Vec<float, 8, 512> values;
    Vec<BF, 4, 512> result;
    TASSIGN(values, VALUE_UB);
    TASSIGN(result, RESULT_UB);
    wait_intra_block(PIPE_V, VALUE_READY);
    combineSwaVF<decltype(values), decltype(state), decltype(result)>(result.data(), values.data(), state.data());
    computed();
    store_vec<BF, 4, 512>(data<BF>(args, ATTN_OUT) + token * 4096 + lane * 2048, result);
}

__aicore__ inline void swa_back_vector(Args args, int worker, int active) {
    const int lane = get_sub_block_id(args);
    const int v = worker * 2 + lane;
    mega_sync::aiv_wait<ATTN_AIV_WINDOW_DONE, PIPE_MTE2>();
    if (worker < active) {
        if (lane == 0 && (worker & 3) == 3) {
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        }
        swa_load_kv_l1(args, worker, lane);
        attend_swa(args, worker, lane);
        mega_sync::aiv_signal<SWA_AIV_ATTN_OUT_DONE>();
    } else {
        mega_sync::aiv_signal<SWA_AIV_ATTN_OUT_DONE>();
        if (v >= 60 && v < 64) {
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
            wait_intra_block(PIPE_MTE2, SWA_LOCAL_HC_READY);
            set_flag(PIPE_V, PIPE_S, EVENT_ID7);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
            const auto saved = get_ctrl();
            set_ctrl(sbitset0(saved, 60));
            packed_sinkhorn<4>(args, (v - 60) * 4);
            set_flag(PIPE_V, PIPE_S, EVENT_ID7);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
            set_ctrl(saved);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        }
    }
    mega_sync::aiv_wait<SWA_AIV_ATTN_OUT_DONE, PIPE_MTE2>();

    if (v % 8 == 7)
        quantize_attention_strip<true>(data<BF>(args, ATTN_OUT), data<float>(args, COSINE),
                                       data<float>(args, SINE), data<int8_t>(args, PAYLOAD),
                                       data<uint8_t>(args, SCALES), v, active);
    else
        quantize_attention_strip<false>(data<BF>(args, ATTN_OUT), data<float>(args, COSINE),
                                        data<float>(args, SINE), data<int8_t>(args, PAYLOAD),
                                        data<uint8_t>(args, SCALES), v, active);
    mega_sync::aiv_signal<SWA_AIV_PAYLOAD_DONE>();
    mega_sync::aiv_forward_to_aic<SWA_AIV_PAYLOAD_DONE, SWA_LOCAL_PAYLOAD_READY>(lane == 0);

    OAPipe pipe(nullptr, 0, 0);
    wait_intra_block(PIPE_MTE3, 14);
    if (lane == 0) {
        if (worker >= 16) {
            Strip acc;
            TPOP<OAPipe, Strip, ONE>(pipe, acc);
            quantize_latent_row(acc, data<int8_t>(args, QUANT), data<uint8_t>(args, SCALES_B), worker - 16);
            TFREE<OAPipe, ONE>(pipe);
        }
        mega_sync::aiv_signal<SWA_AIV_OA_DONE>();
        mega_sync::aiv_forward_to_aic<SWA_AIV_OA_DONE, SWA_LOCAL_OA_READY>(true);
    } else {
        mega_sync::aiv_signal<SWA_AIV_OA_DONE>();
        mega_sync::aiv_wait<SWA_AIV_OA_DONE, PIPE_MTE3>();
    }
    if (v < 60)
        wait_intra_block(PIPE_MTE3, SWA_LOCAL_HC_READY);
}
#endif
} // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    set_atomic_none();
    const int worker = get_block_idx(args);
    const int tokens = static_cast<int>(args[TOKENS]);
    const int active = tokens < 0 ? 0 : (tokens > SWA_MAX_T ? SWA_MAX_T : tokens);
#if defined(__DAV_CUBE__)
    swa_prolog_cube(args, worker, active);
    swa_back_cube(args, worker, active);
#elif defined(__DAV_VEC__)
    set_mask_norm();
    set_vector_mask(-1, -1);
    set_ctrl(sbitset0(get_ctrl(), 60));
    swa_prolog_vector(args, worker, active);
    set_flag(PIPE_V, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
    set_ctrl(sbitset1(get_ctrl(), 60));
    set_mask_norm();
    set_vector_mask(-1, -1);
    swa_back_vector(args, worker, active);
#endif
    pipe_barrier(PIPE_ALL);
}
