// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// DSpark TP8 draft attention through the O-B partial. Launch 32 mixed clusters with sync_start=True.
// OUT carries the previous MoE partial on layers 1 and 2. Layer 0 only reads the embedding and pre-mix.
#include "dspark_width.hpp"
#include <cstdint>
#include <pto/pto-inst.hpp>

namespace {
enum Arg {
    X_HC_IN, MOE_MIX, NORM_WEIGHT, FUNCTION, HC_SCALE, HC_BASE,
    WQA, SQA, Q_NORM, WQB, SQB, WKV, SKV, KV_NORM, SINK,
    WOA, SWA, WOB, SWB, COSINE, SINE, WINDOW_SLOTS, WINDOW_INDICES,
    WINDOW, MESH_WINDOW, MESH_SIGNAL, OUT,
    RESIDUAL, HC_MIX, WORKSPACE,
    WIN_CTX, SIG_CTX, RANK, EPOCH, TOKENS, DO_MESH
};
static_assert(WINDOW == 23 && OUT == 26 && RESIDUAL == 27 && WORKSPACE == 29);
static_assert(WIN_CTX == 30 && SIG_CTX == 31 && RANK == 32 && EPOCH == 33 && TOKENS == 34 && DO_MESH == 35);
constexpr int DRAFT_T = dspark::WIDTH;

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
    KV_STAGE = QUERY + 16 * 4096 * 2,
    ATTN_OUT = KV_STAGE + 192 * 512 * 2,
    PAYLOAD = ATTN_OUT + 16 * 4096 * 2,
    SCALES = PAYLOAD + 16 * 4096,
    QUANT = SCALES + 16 * 128,
    SCALES_B = QUANT + 16 * 1024,
    MIXES = SCALES_B + 16 * 32
};
constexpr int WORKSPACE_BYTES = MIXES + 64 * 32 * 4 + 512;
static_assert(QUERY == 349696 && KV_STAGE == 480768 && ATTN_OUT == 677376);
static_assert(ATTN_OUT - KV_STAGE == 196608 && PAYLOAD == 808448 && MIXES == 892928);
static_assert(WORKSPACE_BYTES == 901632 && WORKSPACE_BYTES <= 1080832);
#ifdef GROUP_DRAFT_ATTN
template <class T> __aicore__ inline __gm__ T* data(draft_group::Layer<false> args, Field field);
#else
template <class T> __aicore__ inline __gm__ T* data(__gm__ int64_t* args, Field field);
#endif

#if defined(__DAV_CUBE__)
constexpr Arg PARTIAL = OUT;
namespace gather {
// QUERY is a contiguous workspace field. The index tensors retain their descriptor strides.
__aicore__ inline int64_t row_stride(__gm__ int64_t*, Field) { return 4096; }
} // namespace gather
#else
// Names required by the unused sparse gather/merge definitions in mega_attn_impl.hpp.
// DSpark has no compressed-cache arguments or five-way partials.
namespace gather {
constexpr Arg COMPRESSED = WINDOW;
constexpr Arg COMPRESSED_INDICES = WINDOW_INDICES;
} // namespace gather
constexpr Field PARTS = ATTN_OUT;
#endif
} // namespace
#include "mega_attn_impl.hpp"
#define DSPARK_HC_PRODUCER
#include "mega_hc_mesh.hpp"
#undef DSPARK_HC_PRODUCER
#include "mega_reuse_qkv_vf.hpp"

namespace {
// Keep intra-cluster transfers clear of the QKV/O pipes (0,1) and attention flags (4..6).
constexpr int LOCAL_QA_READY = 1; // C -> V0, clusters 0..7 before any Q-B pipe use.
constexpr uint16_t DSPARK_AIC_KV_DONE = 1;
constexpr uint16_t DSPARK_AIC_QUERY_DONE = 2;
constexpr int DSPARK_LOCAL_KV_READY = 2;    // C -> V1 (all 32, flag 18 on C)
constexpr int DSPARK_LOCAL_ROPE_DONE = 3;   // V0 -> C (8 RoPE workers (worker & 3) == 3 only)
constexpr int SCORE_READY = 4;
constexpr int PROB_READY = 5;
constexpr int VALUE_READY = 6;
constexpr uint16_t DSPARK_AIV_KV_STAGE_DONE = 8;
constexpr uint16_t DSPARK_AIV_ATTN_OUT_DONE = 9;
constexpr uint16_t DSPARK_AIV_PAYLOAD_DONE = 10;
constexpr uint16_t DSPARK_AIV_OA_DONE = 11;
constexpr int DSPARK_LOCAL_RESIDUAL_READY = 7;  // V0 -> C (HC clusters 28..31 only)
constexpr int DSPARK_LOCAL_NORM_READY = 8;      // V0 -> C (Q-A/KV clusters 0..27 only)
constexpr int DSPARK_LOCAL_QBNORM_READY = 9;    // V0 -> C (all 32)
constexpr int DSPARK_LOCAL_KV_STAGE_READY = 11; // V0 -> C (all 32)
constexpr int DSPARK_LOCAL_PAYLOAD_READY = 12;  // V0 -> C (all 32)
constexpr int DSPARK_LOCAL_OA_READY = 13;       // V0 -> C (all 32)
constexpr int DSPARK_LOCAL_HC_READY = 15;       // C -> V0 & V1 (all 32, 15 & 31)
constexpr int KEY_L1 = 0;
constexpr int QUERY_L1 = KEY_L1 + 3 * 64 * 512 * 2;
constexpr int PROB_L1 = QUERY_L1 + 16 * 512 * 2;
constexpr int SCORE_UB = 0;
constexpr int PROB_UB = 4096;
constexpr int STATE_UB = 8192;
constexpr int SLOTS_UB = 9216;
constexpr int SINK_UB = 10240;
constexpr int VALUE_UB = 12288;
constexpr int RESULT_UB = VALUE_UB + 3 * 4 * 512 * 4;
static_assert(64 * 3 == 192 && DRAFT_T <= 8 && QUERY_L1 == 196608 && PROB_L1 == 212992);
static_assert(PROB_L1 + 3 * 16 * 64 * 2 <= 512 * 1024);
static_assert(SCORE_UB + 3 * 4 * 64 * 4 <= PROB_UB && PROB_UB + 3 * 5 * 64 * 2 <= STATE_UB);
static_assert(STATE_UB + 3 * 64 * 4 <= SLOTS_UB && SLOTS_UB + 192 * 4 <= SINK_UB);
static_assert(SINK_UB + 8 * 4 <= VALUE_UB && RESULT_UB + 4 * 512 * 2 <= 240 * 1024);
static_assert(PROB_L1 + 3 * 16 * 64 * 2 <= WOB_BASE_LO);
using QBPipe = TPipe<0, Direction::DIR_C2V, 4096, 2, 2, true>;

#if defined(__DAV_CUBE__)
__aicore__ inline void reuse_cube(Args args, int worker, int active) {
    auto hc_src = args[DO_MESH] ? data<float>(args, RESIDUAL) : data<float>(args, X_HC_IN);
    qkv_prolog_cube<QBPipe, DSPARK_AIC_KV_DONE, DSPARK_AIC_QUERY_DONE, LOCAL_QA_READY, DSPARK_LOCAL_KV_READY,
                    DSPARK_LOCAL_NORM_READY, DSPARK_LOCAL_QBNORM_READY, DSPARK_LOCAL_RESIDUAL_READY,
                    DSPARK_LOCAL_HC_READY, DSPARK_LOCAL_ROPE_DONE>(args, worker, active, hc_src);
}
#endif

#if defined(__DAV_VEC__)
static_assert(2 * 8192 <= 16384 && 16384 + 16 * 128 * 2 <= 20480);
static_assert(24576 + 16 * 64 * 2 <= 240 * 1024 && 33792 + 64 <= 240 * 1024);
static_assert(47104 + 2 * 256 * 2 <= 240 * 1024 && 10240 + 5120 * 4 <= 240 * 1024);
static_assert(NUM_BASE + 16 * 64 * 2 <= COS_BASE && SIN_BASE + 16 * 32 * 4 <= MERGED_BASE);

__aicore__ inline void reuse_vector(Args args, int worker, int active) {
    const int lane = get_sub_block_id(args);
    const int v = worker * 2 + lane;
    auto mix = data<float>(args, MOE_MIX);
    if (args[DO_MESH])
        mesh_normalize_tickets<28, 32, 0, 28, DSPARK_LOCAL_RESIDUAL_READY, DSPARK_LOCAL_NORM_READY>(
            args, v, active, mix, mix + 64, mix + 128);
    else
        fresh_hc_normalize<DRAFT_T, false, DSPARK_LOCAL_RESIDUAL_READY, DSPARK_LOCAL_NORM_READY, false>(
            args, v, active, data<float>(args, X_HC_IN), mix, COLLAPSED);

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
            wait_intra_block(PIPE_MTE2, DSPARK_LOCAL_KV_READY);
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
    mega_sync::aiv_forward_to_aic<ATTN_AIV_QBNORM_DONE, DSPARK_LOCAL_QBNORM_READY>(lane == 0);

    // Only the 8 RoPE AIV0s wait on QBPipe; all other 56 AIVs roll directly into stage_keys.
    if (lane == 0 && (worker & 3) == 3) {
        query_rope_row<QBPipe, true>(data<float>(args, COSINE), data<float>(args, SINE),
                                     data<BF>(args, QUERY), worker);
        set_intra_block(PIPE_MTE3, DSPARK_LOCAL_ROPE_DONE);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
    }
}

__aicore__ inline void sinkhorn_job(Args args, int job) {
    set_flag(PIPE_V, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
    const auto saved = get_ctrl();
    set_ctrl(sbitset0(saved, 60));
    packed_sinkhorn<4>(args, job * 4);
    set_flag(PIPE_V, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
    set_ctrl(saved);
}

// Construct the positive E4M3FN table in registers, then attach the original sign bit.
template <class Raw, class Decoded>
__tf__ PTO_INTERNAL OP_NAME(TCVT) OP_TYPE(element_wise)
void decodeDraftVF(typename Decoded::TileDType __out__ decoded, typename Raw::TileDType __in__ raw) {
    auto src = (__ubuf__ uint8_t*)__cce_get_tile_ptr(raw);
    auto factors = (__ubuf__ uint16_t*)(src + 512);
    auto out = (__ubuf__ BF*)__cce_get_tile_ptr(decoded);
    __VEC_SCOPE__ {
        MaskReg all8 = pset_b8(PAT_ALL), all16 = pset_b16(PAT_ALL), all32 = pset_b32(PAT_ALL);
        vector_s32 lo, hi;
        vector_f32 lower, upper;
        vector_bf16 first, second, table, unused;
        vci(lo, 0, INC_ORDER);
        vci(hi, 64, INC_ORDER);
        vcvt(lower, (vector_f8e4m3&)lo, all8, PART_P0);
        vcvt(upper, (vector_f8e4m3&)hi, all8, PART_P0);
        vcvt(first, lower, all32, ROUND_R, RS_DISABLE, PART_EVEN);
        vcvt(second, upper, all32, ROUND_R, RS_DISABLE, PART_EVEN);
        vdintlv(table, unused, first, second);
        vector_u16 group, lowBits, signBit;
        vci((vector_s16&)group, 0, INC_ORDER);
        vshrs(group, group, (uint16_t)5, all16, MODE_ZEROING);
        vbr(lowBits, (uint16_t)127);
        vbr(signBit, (uint16_t)32768);
        for (uint16_t row = 0; row < 4; ++row) {
#pragma unroll
            for (uint16_t chunk = 0; chunk < 4; ++chunk) {
                vector_u8 rawCodes;
                vector_u16 magnitude, sign, bits, scale;
                vector_bf16 value;
                vlds(rawCodes, src, row * 544 + chunk * 128, UNPK_B8);
                vand(magnitude, (vector_u16&)rawCodes, lowBits, all16, MODE_ZEROING);
                vshls(sign, (vector_u16&)rawCodes, (uint16_t)8, all16, MODE_ZEROING);
                vand(sign, sign, signBit, all16, MODE_ZEROING);
                vselr(bits, (vector_u16&)table, magnitude);
                vor(bits, bits, sign, all16, MODE_ZEROING);
                vgather2(scale, factors + row * 272 + chunk * 4, group, all16);
                vmul(value, (vector_bf16&)bits, (vector_bf16&)scale, all16, MODE_ZEROING);
                vsts(value, out, row * 512 + chunk * 128, NORM_B16, all16);
            }
        }
    }
}

__aicore__ inline void stage_keys(Args args, int stage_id) {
    // 48 non-RoPE AIVs decode 4 keys each (48 * 4 = 192), completely overlapped with WQB.
    Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 4> ids;
    load_vec<int32_t, 1, 4>(ids, 0, data<int32_t>(args, WINDOW_INDICES) + stage_id * 4);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    Vec<uint8_t, 4, 544> raw;
    Vec<BF, 4, 512> decoded;
    TASSIGN(raw, 256);
    TASSIGN(decoded, 2560);
    static_assert(256 + 4 * 544 <= 2560 && 2560 + 4 * 512 * 2 <= 240 * 1024);
    const int64_t s0 = ids.GetValue(0);
    const int64_t s1 = ids.GetValue(1);
    const int64_t s2 = ids.GetValue(2);
    const int64_t s3 = ids.GetValue(3);
    if (s0 >= 0 && s1 == s0 + 1 && s2 == s0 + 2 && s3 == s0 + 3) {
        ND<uint8_t, 4, 544> gm(data<uint8_t>(args, WINDOW) + s0 * 544);
        TLOAD(raw, gm);
    } else {
        for (int i = 0; i < 4; ++i) {
            const int64_t slot = ids.GetValue(i);
            Vec<uint8_t, 1, 544> line;
            TASSIGN(line, 256 + i * 544);
            if (slot >= 0) {
                ND<uint8_t, 1, 544> gm(data<uint8_t>(args, WINDOW) + slot * 544);
                TLOAD(line, gm);
            } else {
                TEXPANDS(line, uint8_t{0});
            }
        }
    }
    loaded();
    decodeDraftVF<decltype(raw), decltype(decoded)>(decoded.data(), raw.data());
    computed();
    store_vec<BF, 4, 512>(data<BF>(args, KV_STAGE) + stage_id * 4 * 512, decoded);
}

// Each lane receives four heads. The probabilities use four 16-key blocks per panel,
// with one spare row per block in UB and a 16-row pitch in L1.
template <class Score, class Slots, class Sink, class Prob, class State>
__tf__ PTO_INTERNAL OP_NAME(TCVT) OP_TYPE(element_wise)
void draftSoftmaxVF(typename Prob::TileDType __out__ probabilities, typename State::TileDType __out__ state,
                    typename Score::TileDType __in__ scores, typename Slots::TileDType __in__ slots,
                    typename Sink::TileDType __in__ sinks, uint16_t headBase) {
    auto logits = (__ubuf__ float*)__cce_get_tile_ptr(scores);
    auto indices = (__ubuf__ int32_t*)__cce_get_tile_ptr(slots);
    auto bias = (__ubuf__ float*)__cce_get_tile_ptr(sinks) + headBase;
    auto prob = (__ubuf__ uint16_t*)__cce_get_tile_ptr(probabilities);
    auto stats = (__ubuf__ float*)__cce_get_tile_ptr(state);
    __VEC_SCOPE__ {
        MaskReg all = pset_b32(PAT_ALL), one = pset_b32(PAT_VL1), keys = pset_b16(PAT_VL64);
        MaskReg valid[3];
        vector_f32 floor;
        vbr(floor, -1.e30f);
#pragma unroll
        for (uint16_t j = 0; j < 3; ++j) {
            vector_s32 positions;
            vlds(positions, indices, j * 64, NORM);
            vcmps_ge(valid[j], positions, 0, all);
        }
        for (uint16_t head = 0; head < 4; ++head) {
            vector_f32 peak = floor, den;
            vbr(den, 0.0f);
#pragma unroll
            for (uint16_t j = 0; j < 3; ++j) {
                vector_f32 x, masked, panelMax, next, broadcast, weights, mass;
                vlds(x, logits, j * 256 + head * 64, NORM);
                vmuls(x, x, 0.04419417382415922f, all, MODE_ZEROING);
                vsel(masked, x, floor, valid[j]);
                vcmax(panelMax, masked, all, MODE_ZEROING);
                vmax(next, peak, panelMax, one, MODE_ZEROING);
                vdup(broadcast, next, all, POS_LOWEST, MODE_ZEROING);
                vexpdif(weights, x, broadcast, valid[j], PART_ODD);
                vcadd(mass, weights, all, MODE_ZEROING);
                if (j == 0) {
                    den = mass;
                } else {
                    vector_f32 correction, prior;
                    vexpdif(correction, peak, next, one, PART_ODD);
                    vsts(correction, stats, j * 64 + head, ONEPT_B32, one);
                    vmul(prior, den, correction, one, MODE_ZEROING);
                    vadd(den, prior, mass, one, MODE_ZEROING);
                }
                peak = next;
                vector_bf16 rounded, packed, unused;
                vcvt(rounded, weights, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vdintlv(packed, unused, rounded, rounded);
                auto dst = prob + j * 320 + head * 16;
                vsstb((vector_u16&)packed, dst, uint32_t(5 << 16), keys, POST_UPDATE);
            }
            vector_f32 sink, last, keep, extra, scaled, total, inv;
            vlds(sink, bias, head, BRC_B32);
            vmax(last, peak, sink, one, MODE_ZEROING);
            vexpdif(keep, peak, last, one, PART_ODD);
            vexpdif(extra, sink, last, one, PART_ODD);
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
void combineDraftVF(typename Output::TileDType __out__ result, typename Value::TileDType __in__ values,
                    typename State::TileDType __in__ state) {
    auto src = (__ubuf__ float*)__cce_get_tile_ptr(values);
    auto stats = (__ubuf__ float*)__cce_get_tile_ptr(state);
    auto dst = (__ubuf__ BF*)__cce_get_tile_ptr(result);
    __VEC_SCOPE__ {
        MaskReg all = pset_b32(PAT_ALL);
        for (uint16_t head = 0; head < 4; ++head) {
            vector_f32 inv, c1, c2;
            vlds(inv, stats, head, BRC_B32);
            vlds(c1, stats, 64 + head, BRC_B32);
            vlds(c2, stats, 128 + head, BRC_B32);
            for (uint16_t chunk = 0; chunk < 8; ++chunk) {
                const uint32_t off = head * 512 + chunk * 64;
                vector_f32 a, b, c, scaled, value;
                vlds(a, src, off, NORM);
                vlds(b, src, off + 2048, NORM);
                vlds(c, src, off + 4096, NORM);
                vmul(scaled, a, c1, all, MODE_ZEROING);
                vadd(value, scaled, b, all, MODE_ZEROING);
                vmul(scaled, value, c2, all, MODE_ZEROING);
                vadd(value, scaled, c, all, MODE_ZEROING);
                vmul(value, value, inv, all, MODE_ZEROING);
                vector_bf16 rounded;
                vcvt(rounded, value, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vsts(rounded, dst, off, PK_B32, all);
            }
        }
    }
}

__aicore__ inline void attend_draft(Args args, int token, int lane) {
    Vec<int32_t, 1, 192> slots;
    Vec<float, 1, 8> sink;
    Vec<float, 12, 64> scores;
    Vec<BF, 3, 320> prob;
    Vec<float, 3, 64> state;
    load_vec<int32_t, 1, 192>(slots, SLOTS_UB, data<int32_t>(args, WINDOW_INDICES) + token * 192);
    load_vec<float, 1, 8>(sink, SINK_UB, data<float>(args, SINK));
    TASSIGN(scores, SCORE_UB);
    TASSIGN(prob, PROB_UB);
    TASSIGN(state, STATE_UB);
    loaded();
    wait_intra_block(PIPE_V, SCORE_READY);
    draftSoftmaxVF<decltype(scores), decltype(slots), decltype(sink), decltype(prob), decltype(state)>(
        prob.data(), state.data(), scores.data(), slots.data(), sink.data(), lane * 4);
    computed();
    // Twelve NZ blocks, each with four live rows owned by this lane.
    auto dst = (__cbuf__ uint16_t*)(uint64_t)(PROB_L1 + lane * 4 * 32);
    copy_ubuf_to_cbuf(dst, (__ubuf__ uint16_t*)PROB_UB, 0, 12, 4, 1, 12);
    set_intra_block(PIPE_MTE3, PROB_READY);

    Vec<float, 12, 512> values;
    Vec<BF, 4, 512> result;
    TASSIGN(values, VALUE_UB);
    TASSIGN(result, RESULT_UB);
    wait_intra_block(PIPE_V, VALUE_READY);
    combineDraftVF<decltype(values), decltype(state), decltype(result)>(result.data(), values.data(), state.data());
    computed();
    store_vec<BF, 4, 512>(data<BF>(args, ATTN_OUT) + token * 4096 + lane * 2048, result);
}

__aicore__ inline void draft_vector(Args args, int worker, int active) {
    const int lane = get_sub_block_id(args);
    const int v = worker * 2 + lane;
    // Assign 48 non-RoPE AIVs (all 32 lane-1 + first 16 non-RoPE lane-0) to decode 4 keys each,
    // running 100% overlapped with WQB and the 8 RoPE AIV0s.
    int stage_id = -1;
    if (lane == 1) {
        stage_id = worker;
    } else if ((worker & 3) != 3) {
        const int nr = (worker >> 2) * 3 + (worker & 3);
        if (nr < 16)
            stage_id = 32 + nr;
    }
    if (stage_id >= 0) {
        mega_sync::aiv_wait<ATTN_AIV_WINDOW_DONE, PIPE_MTE2>();
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        stage_keys(args, stage_id);
        mega_sync::aiv_signal<DSPARK_AIV_KV_STAGE_DONE>();
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
    } else {
        mega_sync::aiv_wait<ATTN_AIV_WINDOW_DONE, PIPE_MTE3>();
        mega_sync::aiv_signal<DSPARK_AIV_KV_STAGE_DONE>();
    }
    mega_sync::aiv_forward_to_aic<DSPARK_AIV_KV_STAGE_DONE, DSPARK_LOCAL_KV_STAGE_READY>(lane == 0);

    if (worker < active) {
        attend_draft(args, worker, lane);
        mega_sync::aiv_signal<DSPARK_AIV_ATTN_OUT_DONE>();
    } else {
        // Non-attention workers pre-arrive ATTN_OUT completion before Sinkhorn.
        mega_sync::aiv_signal<DSPARK_AIV_ATTN_OUT_DONE>();
        if (v >= 60 && v < 64) {
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
            wait_intra_block(PIPE_MTE2, DSPARK_LOCAL_HC_READY);
            sinkhorn_job(args, v - 60);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        }
    }
    mega_sync::aiv_wait<DSPARK_AIV_ATTN_OUT_DONE, PIPE_MTE2>();

    if (v % 8 == 7)
        quantize_attention_strip<true>(data<BF>(args, ATTN_OUT), data<float>(args, COSINE),
                                       data<float>(args, SINE), data<int8_t>(args, PAYLOAD),
                                       data<uint8_t>(args, SCALES), v, active);
    else
        quantize_attention_strip<false>(data<BF>(args, ATTN_OUT), data<float>(args, COSINE),
                                        data<float>(args, SINE), data<int8_t>(args, PAYLOAD),
                                        data<uint8_t>(args, SCALES), v, active);
    mega_sync::aiv_signal<DSPARK_AIV_PAYLOAD_DONE>();
    mega_sync::aiv_forward_to_aic<DSPARK_AIV_PAYLOAD_DONE, DSPARK_LOCAL_PAYLOAD_READY>(lane == 0);

    OAPipe pipe(nullptr, 0, 0);
    wait_intra_block(PIPE_MTE3, 14);
    if (lane == 0) {
        if (worker >= 16) {
            Strip acc;
            TPOP<OAPipe, Strip, ONE>(pipe, acc);
            quantize_latent_row(acc, data<int8_t>(args, QUANT), data<uint8_t>(args, SCALES_B), worker - 16);
            TFREE<OAPipe, ONE>(pipe);
        }
        mega_sync::aiv_signal<DSPARK_AIV_OA_DONE>();
        mega_sync::aiv_forward_to_aic<DSPARK_AIV_OA_DONE, DSPARK_LOCAL_OA_READY>(true);
    } else {
        mega_sync::aiv_signal<DSPARK_AIV_OA_DONE>();
        mega_sync::aiv_wait<DSPARK_AIV_OA_DONE, PIPE_MTE3>();
    }
    if (v < 60)
        wait_intra_block(PIPE_MTE3, DSPARK_LOCAL_HC_READY);
}
#endif

#if defined(__DAV_CUBE__)
// QK and PV use two 32 KiB L0B banks. Their six independent outputs occupy
// disjoint L0C ranges until the last transfer to each lane has completed.
constexpr int L0_BANK = 32768;
constexpr int PV_BASE = 16384;
static_assert(2 * 16 * 256 * 2 <= 64 * 1024 && 3 * 16 * 64 * 2 <= 64 * 1024);
static_assert(256 * 64 * 2 == L0_BANK && 2 * L0_BANK <= 64 * 1024);
static_assert(3 * 16 * 64 * 4 <= PV_BASE && PV_BASE + 3 * 16 * 512 * 4 <= 256 * 1024);
static_assert(2 * 16 * 256 * 4 <= 64 * 1024 && 2 * 256 * 32 * 4 <= 64 * 1024);

__aicore__ inline void attention_cube(Args args) {
    // Query was preloaded into QUERY_L1 during stage_keys and drained by sync_mix.
    gather::Mat<16, 512> padded;
    TASSIGN(padded, QUERY_L1);
    gather::KVTile kv[3];
    for (int j = 0; j < 3; ++j) {
        TASSIGN(kv[j], KEY_L1 + j * 65536);
        ND<BF, 64, 512> panel(data<BF>(args, KV_STAGE) + j * 64 * 512);
        TLOAD(kv[j], panel);
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(j));
    }

    gather::Left<16, 256> q[2];
    for (int b = 0; b < 2; ++b) {
        TASSIGN(q[b], b * 8192);
        TEXTRACT(q[b], padded, 0, b * 256);
        set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(b));
    }
    for (int j = 0; j < 3; ++j) {
        wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(j));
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
    for (int j = 0; j < 3; ++j)
        send_heads<64>(SCORE_UB + j * 1024, j * 4096);
    gather::signal_both<PIPE_FIX>(SCORE_READY);

    gather::wait_both<PIPE_MTE1>(PROB_READY);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    for (int j = 0; j < 3; ++j) {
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
    for (int j = 0; j < 3; ++j)
        send_heads<512>(VALUE_UB + j * 8192, PV_BASE + j * 32768);
    gather::signal_both<PIPE_FIX>(VALUE_READY);
}

__aicore__ inline void draft_cube(Args args, int worker, int active) {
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
        mega_sync::aic_wait<DSPARK_AIC_QUERY_DONE, PIPE_MTE2>();
        gather::QLoad<512> query(8);
        TASSIGN(query, QUERY_L1);
        load_rows<BF, 512, 512>(query, data<BF>(args, QUERY) + worker * 4096, 8);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
        mega_sync::aic_wait_aiv0<DSPARK_LOCAL_KV_STAGE_READY, PIPE_MTE2>();
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
        set_ctrl(sbitset0(get_ctrl(), 51));
        attention_cube(args);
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
        mega_sync::aic_wait<DSPARK_AIC_QUERY_DONE, PIPE_FIX>();
        mega_sync::aic_wait_aiv0<DSPARK_LOCAL_KV_STAGE_READY, PIPE_FIX>();
    } else {
        load_panel<1024, 160, 5120>(wb, sb, data<F8>(args, WOB), data<E8>(args, SWB), worker);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        stage_rhs_nz<1024, 128, 160, WOB_BASE_LO, SWB_BASE_LO>();
        mega_sync::aic_wait<DSPARK_AIC_QUERY_DONE, PIPE_FIX>();
        mega_sync::aic_wait_aiv0<DSPARK_LOCAL_KV_STAGE_READY, PIPE_FIX>();
    }

    mega_sync::aic_wait_aiv0<DSPARK_LOCAL_PAYLOAD_READY, PIPE_MTE2>();
    OAPipe pipe(nullptr, 0, 0);
    set_intra_block(PIPE_MTE1, 14);
    set_intra_block(PIPE_MTE1, 30);
    if (worker >= 16) {
        Mat<16, 4096> x;
        ScaleA<4096> sx;
        load_activation<4096, ACT_BASE, SACT_BASE, 8>(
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

    mega_sync::aic_wait_aiv0<DSPARK_LOCAL_OA_READY, PIPE_MTE2>();
    Mat<16, 1024> x;
    ScaleA<1024> sx;
    load_activation<1024, ACT_BASE, SACT_BASE, 8>(
        x, sx, data<F8>(args, QUANT), data<E8>(args, SCALES_B), (worker & 1) != 0);
    Acc<160> acc;
    project_resident<1024, 128, 160>(x, sx, wb, sb, acc);
    ND<BF, 16, 160, 5120> out(hc_output(args) + worker * 160);
    TSTORE(out, acc);
    if (worker < 28)
        mega_sync::aic_forward_to_aiv<ATTN_AIC_HC_DONE, DSPARK_LOCAL_HC_READY, true, true>();
    set_ctrl(saved);
}
#endif
} // namespace

#ifdef GROUP_DRAFT_ATTN
__aicore__ inline void run_draft_attention(Args args) {
#else
extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
#endif
    set_atomic_none();
    const int worker = get_block_idx(args);
    const int tokens = static_cast<int>(args[TOKENS]);
    const int active = tokens < 0 ? 0 : (tokens > DRAFT_T ? DRAFT_T : tokens);
#if defined(__DAV_CUBE__)
    reuse_cube(args, worker, active);
    draft_cube(args, worker, active);
    publish_draft_hc(args, worker);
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
    draft_vector(args, worker, active);
#endif
    pipe_barrier(PIPE_ALL);
}
