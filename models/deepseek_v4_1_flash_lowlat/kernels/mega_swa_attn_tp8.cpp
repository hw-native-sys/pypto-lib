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
#ifdef PAIRED_REUSE
using namespace fresh;
enum Arg {
    COSINE = 17, SINE, WINDOW_SLOTS, WINDOW_INDICES, X_HC_IN = 28, PRE_MIX = 30, WINDOW = 25,
    MESH_WINDOW = 26, MESH_SIGNAL = 27, OUT = 29, HC_MIX = 24, WORKSPACE = 31,
    WIN_CTX = 32, SIG_CTX, RANK, EPOCH, TOKENS, RESIDUAL = X_HC_IN
};
constexpr int SWA_MAX_T = 8;
#else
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
#endif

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
#ifdef PAIRED_REUSE
template <class T> __aicore__ inline __gm__ T* data(reuse_pair::LayerArgs args, Field field);
#else
template <class T> __aicore__ inline __gm__ T* data(__gm__ int64_t* args, Field field);
#endif

#if defined(__DAV_CUBE__)
constexpr Arg PARTIAL = OUT;
namespace gather {
__aicore__ inline int64_t row_stride(__gm__ int64_t*, Field) { return 4096; }
} // namespace gather
#endif
} // namespace
#include "mega_attn_impl.hpp"
#include "mega_hc_mesh.hpp"
#if defined(PAIRED_REUSE) && defined(__DAV_CUBE__)
namespace {
template <int K, int N, int Width, int WeightBase = 0>
__aicore__ inline void preload(Args args, fresh::Weight weight, fresh::Weight scale, int panel) {
    Mat<K, N> w;
    ScaleB<K, N> sw;
    TASSIGN(w, WeightBase);
    TASSIGN(sw, WeightBase + K * N);
    load_panel<K, N, Width>(w, sw, data<F8>(args, weight), data<E8>(args, scale), panel);
}
} // namespace
#endif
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

__aicore__ inline void swa_back_cube(Args args, int worker, int active) {
#ifdef PAIRED_REUSE
    constexpr bool DirectOutput = true;
#else
    constexpr bool DirectOutput = false;
#endif
    remapped_oa_ob_cube<2, false, 16, KEY_L1, QUERY_L1, PROB_L1, SCORE_UB, VALUE_UB,
                        L0_BANK, PV_BASE, SCORE_READY, PROB_READY, VALUE_READY, SWA_AIC_QUERY_DONE,
                        SWA_LOCAL_KV_L1_READY, SWA_LOCAL_PAYLOAD_READY, SWA_LOCAL_OA_READY, SWA_LOCAL_HC_READY,
                        DirectOutput>(args, worker, active);
}
#endif

#if defined(__DAV_VEC__)
__aicore__ inline void swa_prolog_vector(Args args, int worker, int active) {
    const int lane = get_sub_block_id(args);
    fresh_hc_normalize<8, false, SWA_LOCAL_MIX_ZERO, SWA_LOCAL_NORM_READY, true>(
        args, worker * 2 + lane, active, data<float>(args, X_HC_IN), data<float>(args, PRE_MIX), COLLAPSED);
    qkv_prolog_vector_tail<QBPipe, LOCAL_QA_READY, SWA_LOCAL_KV_READY, SWA_LOCAL_QBNORM_READY,
                           SWA_LOCAL_ROPE_DONE, false, false>(args, worker, lane, active);
}

__aicore__ inline void swa_load_kv_l1(Args args, int token, int lane) {
    // Decode this token's 128 causal window keys directly into L1 KEY_L1 [0, 131072).
    auto indices = data<int32_t>(args, WINDOW_INDICES) + token * 128 + lane * gather::VEC_KEYS;
    auto cache = data<uint8_t>(args, WINDOW);
    gather::gather_half(cache, indices, false, 0);
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(gather::EV_RAW0));
    gather::gather_half(cache, indices + gather::KEY_HALF, false, 1);
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(gather::EV_RAW1));
    split_attention::decode_pair_to_l1<KEY_L1, KEY_L1 + 65536, SWA_LOCAL_QB_L1_FREE, true, 0, 1>(false, lane);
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
    mega_sync::aiv_wait<ATTN_AIV_WINDOW_DONE, PIPE_MTE2>();
    if (worker < active) {
        if (lane == 0 && (worker & 3) == 3) {
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        }
        swa_load_kv_l1(args, worker, lane);
        attend_swa(args, worker, lane);
    }
    mega_sync::aiv_signal<SWA_AIV_ATTN_OUT_DONE>();
    remapped_oa_ob_vector<SWA_AIV_ATTN_OUT_DONE, SWA_AIV_PAYLOAD_DONE, SWA_AIV_OA_DONE,
                          SWA_LOCAL_PAYLOAD_READY, SWA_LOCAL_OA_READY, SWA_LOCAL_HC_READY>(
        args, worker, lane, active, data<BF>(args, ATTN_OUT));
}
#endif
} // namespace

#ifndef PAIRED_REUSE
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
#endif
