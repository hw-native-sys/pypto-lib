// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once

#include <pto/pto-inst.hpp>
#include "phase2_codec.hpp"

using namespace pto;
using namespace dsv41;

namespace {
using B = bfloat16_t;
template <typename T, typename Packet>
__aicore__ inline __gm__ T* attend_data(const Packet& args, int index)
{
    auto* tensor = reinterpret_cast<__gm__ Tensor*>(args[index]);
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

constexpr int Heads = 16;
constexpr int Keys = 32;
constexpr int Dim = 512;
constexpr int StatWidth = 16;
constexpr int WindowRows = 133;
constexpr int Window = 128;
constexpr int PackedStride = 544;
constexpr float SoftmaxScale = 0.0441941738f;
constexpr int KeyReady = 0;
constexpr int ScoreReady = 2;
constexpr int ProbReady = 4;
constexpr int GatherFree = 6;
constexpr int SecondAiv = 16;
constexpr int KeyBytes = Keys * Dim * sizeof(B);
constexpr int ProbBytes = Heads * Keys * sizeof(B);
constexpr int QueryBase = 2 * (KeyBytes + ProbBytes);
static_assert(QueryBase + Heads * Dim * sizeof(B) < 96 * 1024);
constexpr int ValidBase = 2048;
constexpr int KeyPositionBase = ValidBase + Keys * sizeof(int32_t);
constexpr int PackedBase = 4096;
constexpr int DecodedBase = PackedBase + Keys * PackedStride;

template <typename T, int R, int C, Layout L = Layout::ND>
using GM = GlobalTensor<T, TileShape2D<T, R, C, L>, BaseShape2D<T, R, C, L>, L>;

template <int R, int C>
using Mat = Tile<TileType::Mat, B, R, C, BLayout::ColMajor, R, C, SLayout::RowMajor>;

using Score = Tile<TileType::Vec, float, Heads, Keys>;
using Prob = Tile<TileType::Vec, B, Heads, Keys>;
using Stat = Tile<TileType::Vec, float, Heads, StatWidth>;
using Mask = Tile<TileType::Vec, int32_t, 1, Keys>;
using Packed = Tile<TileType::Vec, uint8_t, Keys, PackedStride>;
using Decoded = Tile<TileType::Vec, B, Keys, Dim>;
using NZ = Tile<TileType::Vec, B, Keys, Dim, BLayout::ColMajor, Keys, Dim, SLayout::RowMajor,
                512, PadValue::Null, CompactMode::RowPlusOne>;
using ProbNZ = Tile<TileType::Vec, B, Heads, Keys, BLayout::ColMajor, Heads, Keys, SLayout::RowMajor,
                    512, PadValue::Null, CompactMode::RowPlusOne>;

template <int Slot>
constexpr int KeySlot = Slot * KeyBytes;

template <int Slot>
constexpr int ProbSlot = 2 * KeyBytes + Slot * ProbBytes;

template <int Slot>
__aicore__ constexpr int cube_event(int event)
{
    return event + Slot + Slot * SecondAiv;
}

#ifdef __DAV_VEC__
using Active = Tile<TileType::Vec, float, 1, 8>;

__tf__ __aicore__ inline void mask_slots(
    Mask::TileDType __out__ slots_out, Mask::TileDType __in__ slots_arg, Mask::TileDType __in__ keys_arg,
    Active::TileDType __out__ active_arg, int capacity, int window_limit, int position, bool causal)
{
    auto* slots = (__ubuf__ int32_t*)__cce_get_tile_ptr(slots_arg);
    auto* dst = (__ubuf__ int32_t*)__cce_get_tile_ptr(slots_out);
    auto* keys = (__ubuf__ int32_t*)__cce_get_tile_ptr(keys_arg);
    auto* active = (__ubuf__ float*)__cce_get_tile_ptr(active_arg);
    __VEC_SCOPE__ {
        const MaskReg lanes = pset_b32(PAT_VL32);
        const MaskReg one_lane = pset_b32(PAT_VL1);
        RegTensor<int32_t> slot, lane, invalid;
        vlds(slot, slots, 0, NORM);
        vci(lane, 0, INC_ORDER);
        MaskReg effective, range;
        vcmps_ge(effective, slot, 0, lanes);
        vcmps_lt(range, slot, capacity, lanes);
        pand(effective, effective, range, lanes);
        vcmps_lt(range, lane, window_limit, lanes);
        pand(effective, effective, range, lanes);
        if (causal) {
            RegTensor<int32_t> key;
            vlds(key, keys, 0, NORM);
            vcmps_le(range, key, position, lanes);
            pand(effective, effective, range, lanes);
            vcmps_gt(range, key, position - Window, lanes);
            pand(effective, effective, range, lanes);
        }
        vbr(invalid, -1);
        vsel(slot, slot, invalid, effective);
        vsts(slot, dst, 0, NORM_B32, lanes);
        RegTensor<float> live, zero, count;
        vbr(live, 1.0f);
        vbr(zero, 0.0f);
        vsel(count, live, zero, effective);
        vcadd(count, count, lanes, MODE_ZEROING);
        vsts(count, active, 0, ONEPT_B32, one_lane);
        if (causal) {
            RegTensor<int32_t> invalid_lane, start, end, delta, small, large;
            vbr(invalid_lane, Keys);
            vsel(start, lane, invalid_lane, effective);
            vcmin(start, start, lanes);
            vsts((RegTensor<float>&)start, active, 2, ONEPT_B32, one_lane);
            vbr(invalid_lane, -1);
            vsel(end, lane, invalid_lane, effective);
            vcmax(end, end, lanes);
            vsts((RegTensor<float>&)end, active, 3, ONEPT_B32, one_lane);
            vsub(delta, slot, lane, lanes);
            vbr(invalid_lane, 0x7fffffff);
            vsel(small, delta, invalid_lane, effective);
            vcmin(small, small, lanes);
            vsts((RegTensor<float>&)small, active, 4, ONEPT_B32, one_lane);
            vbr(invalid_lane, -0x7fffffff);
            vsel(large, delta, invalid_lane, effective);
            vcmax(large, large, lanes);
            vsts((RegTensor<float>&)large, active, 5, ONEPT_B32, one_lane);
        }
        RegTensor<int32_t> base;
        vdup(base, slot, lanes, POS_LOWEST, MODE_ZEROING);
        vadd(base, base, lane, lanes, MODE_ZEROING);
        MaskReg contiguous;
        vcmp_eq(contiguous, slot, base, lanes);
        pand(contiguous, contiguous, effective, lanes);
        vsel(count, live, zero, contiguous);
        vcadd(count, count, lanes, MODE_ZEROING);
        vsts(count, active, 1, ONEPT_B32, one_lane);
    }
}

template <bool Compressed, typename Packet>
__aicore__ inline bool load_visible_slots(const Packet& args, Mask& valid, int token, int part,
                                             bool& contiguous, int& first_live, int& live_count)
{
    const int capacity = args[16];
    constexpr bool window = !Compressed;
    constexpr bool causal = window;
    const int position = causal ? attend_data<int32_t>(args, 4)[token] : 0;
    const int first = part * Keys;
    const int index = (window ? 0 : token * args[15] * Keys) + first;
    GM<int32_t, 1, Keys> slots(attend_data<int32_t>(args, 2) + index);
    TLOAD(valid, slots);
    Mask keys;
    Active active;
    TASSIGN(keys, KeyPositionBase);
    TASSIGN(active, KeyPositionBase + Keys * sizeof(int32_t));
    if (causal) {
        GM<int32_t, 1, Keys> source(attend_data<int32_t>(args, 3) + first);
        TLOAD(keys, source);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    mask_slots(valid.data(), valid.data(), keys.data(), active.data(), capacity, window ? WindowRows - first : Keys, position, causal);
    set_flag(PIPE_V, PIPE_S, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
    live_count = static_cast<int>(active.GetValue(0));
    if constexpr (causal) {
        auto* summary = reinterpret_cast<__ubuf__ int32_t*>(active.data());
        first_live = summary[2];
        contiguous = summary[3] - first_live + 1 == live_count && summary[4] == summary[5];
    } else {
        first_live = 0;
        contiguous = active.GetValue(1) == Keys;
    }
    return live_count > 0;
}

template <bool FP4>
__tf__ __aicore__ inline void unpack(
    Decoded::TileDType __out__ output, Packed::TileDType __in__ packed, Mask::TileDType __in__ valid)
{
    auto* dest = (__ubuf__ uint16_t*)__cce_get_tile_ptr(output);
    auto* src = (__ubuf__ uint8_t*)__cce_get_tile_ptr(packed);
    auto* mask = (__ubuf__ int32_t*)__cce_get_tile_ptr(valid);
    __VEC_SCOPE__ {
        MaskReg all8 = pset_b8(PAT_ALL);
        MaskReg all16 = pset_b16(PAT_ALL);
        MaskReg all32 = pset_b32(PAT_ALL);
        RegTensor<uint16_t> groups;
        RegTensor<uint32_t> zero;
        vdup(zero, 0u, all32, MODE_ZEROING);
        vci((vector_s16&)groups, 0, INC_ORDER);
        vshrs(groups, groups, (uint16_t)5, all16, MODE_ZEROING);
        for (uint16_t row = 0; row < Keys; ++row) {
            RegTensor<int32_t> slot;
            MaskReg live;
            vlds(slot, mask, row, BRC_B32);
            vcmps_ge(live, slot, 0, all32);
            auto* payload = src + row * PackedStride;
            auto* scale = (__ubuf__ uint16_t*)(payload + (FP4 ? 256 : 512));
            for (uint16_t col = 0; col < Dim; col += 128) {
                RegTensor<bfloat16_t> value, factors;
                if constexpr (FP4) {
                    vector_f4e2m1x2 raw;
                    vlds((RegTensor<uint8_t>&)raw, payload, col / 2, UNPK4_B8);
                    vcvt(value, raw, all8, PART_P0);
                    vlds((RegTensor<uint16_t>&)factors, scale + col / 16, 0, E2B_B16);
                } else {
                    vector_f8e4m3 raw0, raw1;
                    RegTensor<float> low, high;
                    RegTensor<bfloat16_t> low_bf, high_bf, unused;
                    vlds((RegTensor<uint8_t>&)raw0, payload, col, UNPK4_B8);
                    vlds((RegTensor<uint8_t>&)raw1, payload, col + 64, UNPK4_B8);
                    vcvt(low, raw0, all8, PART_P0);
                    vcvt(high, raw1, all8, PART_P0);
                    vcvt(low_bf, low, all32, ROUND_R, RS_DISABLE, PART_EVEN);
                    vcvt(high_bf, high, all32, ROUND_R, RS_DISABLE, PART_EVEN);
                    vdintlv(value, unused, low_bf, high_bf);
                    vgather2((RegTensor<uint16_t>&)factors, scale + col / 32, groups, all16);
                }
                vmul((vector_bf16&)value, (vector_bf16&)value, (vector_bf16&)factors, all16, MODE_ZEROING);
                vsel((RegTensor<uint32_t>&)value, (RegTensor<uint32_t>&)value, zero, live);
                vsts((RegTensor<uint16_t>&)value, dest, row * Dim + col, NORM_B16, all16);
            }
        }
    }
}

__tf__ __aicore__ inline void softmax(
    Score::TileDType __in__ scores, Mask::TileDType __in__ valid,
    Prob::TileDType __out__ probability, Stat::TileDType __out__ statistics)
{
    auto* qk = (__ubuf__ float*)__cce_get_tile_ptr(scores);
    auto* mask = (__ubuf__ int32_t*)__cce_get_tile_ptr(valid);
    auto* prob = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(probability);
    auto* stat = (__ubuf__ float*)__cce_get_tile_ptr(statistics);
    __VEC_SCOPE__ {
        MaskReg lanes = pset_b32(PAT_VL32);
        MaskReg pair = pset_b32(PAT_VL2);
        RegTensor<int32_t> ids;
        RegTensor<float> zero, invalid;
        vlds(ids, mask, 0, NORM);
        MaskReg visible;
        vcmps_ge(visible, ids, 0, lanes);
        vdup(zero, 0.0f, lanes, MODE_ZEROING);
        vdup(invalid, -1e30f, lanes, MODE_ZEROING);
        for (uint16_t head = 0; head < 8; ++head) {
            RegTensor<float> x, max, sum;
            RegTensor<bfloat16_t> bf;
            vlds(x, qk, head * Keys, NORM);
            vmuls(x, x, SoftmaxScale, lanes, MODE_ZEROING);
            vsel(x, x, invalid, visible);
            vcmax(max, x, lanes, MODE_ZEROING);
            vdup(max, max, lanes, POS_LOWEST, MODE_ZEROING);
            vsub(x, x, max, lanes, MODE_ZEROING);
            vexp(x, x, lanes, MODE_ZEROING);
            vsel(x, x, zero, visible);
            vcadd(sum, x, lanes, MODE_ZEROING);
            RegTensor<float> stats, unused;
            vintlv(stats, unused, max, sum);
            vsts(stats, stat, head * StatWidth, NORM_B32, pair);
            vcvt(bf, x, lanes, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(bf, prob, head * Keys, PK_B32, lanes);
        }
        RegTensor<bfloat16_t> empty;
        vbr(empty, 0.0f);
        const MaskReg pad = pset_b16(PAT_VL32);
        for (uint16_t head = 8; head < Heads; ++head) {
            vsts(empty, prob, head * Keys, NORM_B16, pad);
            vsts(zero, stat, head * StatWidth, NORM_B32, pair);
        }
    }
}

template <int Bytes>
__aicore__ inline void load_packed(__gm__ uint8_t* cache, Mask& valid, bool contiguous, int first_live, int live_count)
{
    using Records = Tile<TileType::Vec, uint8_t, Keys, PackedStride, BLayout::RowMajor, DYNAMIC, Bytes>;
    using Shape = TileShape2D<uint8_t, DYNAMIC, Bytes>;
    using Stride = pto::Stride<1, 1, 1, Bytes, 1>;
    if (contiguous) {
        Records dst(live_count);
        TASSIGN(dst, PackedBase + first_live * PackedStride);
        GlobalTensor<uint8_t, Shape, Stride> src(cache + valid.GetValue(first_live) * Bytes, Shape(live_count, Bytes));
        TLOAD(dst, src);
        return;
    }
    if constexpr (Bytes == 320) {
        // A full sparse partition often has scattered IDs. The fixed DMA
        // shape avoids decoding a dynamic Tensor stride for each key.
        if (live_count == Keys) {
            using Row = Tile<TileType::Vec, uint8_t, 1, PackedStride, BLayout::RowMajor, 1, Bytes>;
            for (int row = 0; row < Keys; ++row) {
                Row dst;
                TASSIGN(dst, PackedBase + row * PackedStride);
                GM<uint8_t, 1, Bytes> src(cache + valid.GetValue(row) * Bytes);
                TLOAD(dst, src);
            }
            return;
        }
    }
    for (int row = 0; row < Keys;) {
        const int slot = valid.GetValue(row);
        if (slot < 0) {
            ++row;
            continue;
        }
        int length = 1;
        while (row + length < Keys && valid.GetValue(row + length) == slot + length) {
            ++length;
        }
        Records dst(length);
        TASSIGN(dst, PackedBase + row * PackedStride);
        GlobalTensor<uint8_t, Shape, Stride> src(cache + slot * Bytes, Shape(length, Bytes));
        TLOAD(dst, src);
        row += length;
    }
}

template <int Slot, int StoredHeads, bool Compressed, typename Packet>
__aicore__ inline void vector_attention(const Packet& args, int token, int part, int out_row)
{
    auto* cache = attend_data<uint8_t>(args, 1);
    auto* statistics = attend_data<float>(args, 9) + out_row * StatWidth;
    Mask valid;
    TASSIGN(valid, ValidBase);
    bool contiguous = false;
    int first_live, live_count;
    const bool live = load_visible_slots<Compressed>(args, valid, token, part, contiguous, first_live, live_count);
    Packed packed;
    Decoded decoded;
    NZ key_nz;
    Score scores;
    Prob prob;
    ProbNZ prob_nz;
    Stat stat;
    using KeyMat = Mat<Keys, Dim>;
    using ProbMat = Mat<Heads, Keys>;
    KeyMat key_mat;
    ProbMat prob_mat;
    TASSIGN(scores, 0);
    TASSIGN(packed, PackedBase);
    TASSIGN(decoded, DecodedBase);
    TASSIGN(key_nz, 54272);
    TASSIGN(prob, 90112);
    TASSIGN(prob_nz, 91136);
    TASSIGN(stat, 92672);
    TASSIGN(key_mat, KeySlot<Slot>);
    TASSIGN(prob_mat, ProbSlot<Slot>);

    if (live) {
        if constexpr (Compressed) {
            load_packed<320>(cache, valid, contiguous, first_live, live_count);
        } else {
            load_packed<PackedStride>(cache, valid, contiguous, first_live, live_count);
        }
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        unpack<Compressed>(decoded.data(), packed.data(), valid.data());
    } else {
        // Zero operands give empty partitions the same event sequence as live ones.
        TEXPANDS(decoded, static_cast<B>(0));
    }
    TMOV(key_nz, decoded);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    TINSERT(key_mat, key_nz, 0, 0);
    set_intra_block(PIPE_MTE3, KeyReady + Slot);
    wait_intra_block(PIPE_V, ScoreReady + Slot);
    if (live) {
        softmax(scores.data(), valid.data(), prob.data(), stat.data());
    } else {
        TEXPANDS(prob, static_cast<B>(0));
        TEXPANDS(stat, 0.0f);
    }
    TMOV(prob_nz, prob);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    TINSERT(prob_mat, prob_nz, 0, 0);
    set_intra_block(PIPE_MTE3, ProbReady + Slot);
    Tile<TileType::Vec, float, StoredHeads, StatWidth> stored;
    TASSIGN(stored, 92672);
    GM<float, StoredHeads, StatWidth> stat_mem(statistics);
    TSTORE(stat_mem, stored);
    wait_intra_block(PIPE_MTE3, GatherFree + Slot);
    // UB buffers are reused by the next job on this lane.
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
}
#endif

#ifdef __DAV_CUBE__
template <typename Packet>
__aicore__ inline void stage_attention_query(const Packet& args, int token, int slot)
{
    auto* query = attend_data<B>(args, 0) + token * args[13] * Dim;
    Mat<Heads, Dim> q;
    TASSIGN(q, QueryBase + slot * Heads * Dim * sizeof(B));
    GM<B, Heads, Dim> query_mem(query);
    TLOAD(q, query_mem);
}

template <int Slot, int StoredHeads, typename Packet>
__aicore__ inline void cube_attention(const Packet& args, int token, int out_row, bool load_query,
                                      int query_slot = 0, bool prestaged = false)
{
    auto* result = attend_data<float>(args, 8) + out_row * Dim;
    Mat<Heads, Dim> q;
    TASSIGN(q, QueryBase + query_slot * Heads * Dim * sizeof(B));
    if (load_query && !prestaged) {
        stage_attention_query(args, token, query_slot);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    }
    wait_intra_block(PIPE_S, cube_event<Slot>(KeyReady));
    if (load_query && !prestaged) wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    TileLeft<B, Heads, Dim> left;
    TASSIGN(left, 0);
    if (load_query) TMOV(left, q);
    using TransposedKey = Tile<TileType::Mat, B, Dim, Keys, BLayout::RowMajor, Dim, Keys, SLayout::ColMajor>;
    TransposedKey key;
    TileRight<B, Dim, Keys> right;
    TASSIGN(key, KeySlot<Slot>);
    TASSIGN(right, 0);
    TMOV(right, key);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    TileAcc<float, Heads, Keys> dot;
    TASSIGN(dot, 0);
    TMATMUL<AccPhase::Final>(dot, left, right);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    Score scores;
    TASSIGN(scores, 0);
    constexpr auto Vector = Slot == 1 ? AccToVecMode::SingleModeVec1 : AccToVecMode::SingleModeVec0;
    TMOV<STPhase::Final, Score, TileAcc<float, Heads, Keys>, Vector>(scores, dot);
    set_intra_block(PIPE_FIX, cube_event<Slot>(ScoreReady));
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    wait_intra_block(PIPE_MTE1, cube_event<Slot>(ProbReady));
    Mat<Heads, Keys> p;
    TileLeft<B, Heads, Keys> prob;
    Mat<Keys, Dim> v;
    TileRight<B, Keys, Dim> value;
    TileAcc<float, Heads, Dim> weighted;
    TASSIGN(p, ProbSlot<Slot>);
    // The query remains at L0A base while the value product uses this slot.
    TASSIGN(prob, Heads * Dim * sizeof(B));
    TASSIGN(v, KeySlot<Slot>);
    TASSIGN(value, 0);
    TASSIGN(weighted, 0);
    TMOV(prob, p);
    TEXTRACT(value, v, 0, 0);
    // The vector lane may refill L1 once MTE1 has taken the operands.
    set_intra_block(PIPE_MTE1, cube_event<Slot>(GatherFree));
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    TMATMUL<AccPhase::Final>(weighted, prob, value);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    GM<float, StoredHeads, Dim> out(result);
    TileAcc<float, Heads, Dim, StoredHeads, Dim> stored;
    TASSIGN(stored, 0);
    TSTORE<STPhase::Final>(out, stored);
    // Retire the output before the next job overwrites L0C.
    set_flag(PIPE_FIX, PIPE_S, EVENT_ID1);
    wait_flag(PIPE_FIX, PIPE_S, EVENT_ID1);
}
#endif
}  // namespace
