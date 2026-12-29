// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once

#include "ascend_kernels/select/indexer_resident_plan.hpp"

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
constexpr int WindowCombined = 1024;
constexpr int WindowHistory = 1152;
constexpr int WindowPending = 1280;
constexpr int WindowWrites = 1408;
struct WindowPreparation {
    bool prepared = false;
    bool front_live = false;
    bool tail_live = false;
    bool contiguous = false;
    int first = 0;
    int count = 0;
};
constexpr int KeyPositionBase = ValidBase + Keys * sizeof(int32_t);
constexpr int PackedBase = 4096;
constexpr int DecodedBase = PackedBase + Keys * PackedStride;
constexpr int KeyNzBase = 54272;
constexpr int ProbBase = 90112;
constexpr int ProbNzBase = 91136;
constexpr int StatBase = 92672;
// Second UB key bank fits completely in free high UB [96KB..184KB) for cross-job prefetch.
constexpr int KeyBankStride = 94208;
static_assert(KeyNzBase + KeyBankStride + (Keys + 1) * Dim * sizeof(B) <= 192 * 1024);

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
static_assert(mk1::RouteFKeyBase + 2 * KeyBytes <= 512 * 1024);

template <int Slot>
__aicore__ inline int key_slot(bool isolated)
{
    return (isolated ? mk1::RouteFKeyBase : 0) + KeySlot<Slot>;
}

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
__aicore__ __attribute__((noinline)) bool load_visible_at(const Packet& args, Mask& valid, int token, int part,
                                             bool& contiguous, int& first_live, int& live_count, int bank)
{
    const int bank_offset = bank * KeyBankStride;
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
    TASSIGN(keys, KeyPositionBase + bank_offset);
    TASSIGN(active, KeyPositionBase + Keys * sizeof(int32_t) + bank_offset);
    if (causal) {
        GM<int32_t, 1, Keys> source(attend_data<int32_t>(args, 3) + first);
        TLOAD(keys, source);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    // The union spans the anchor's window and one extra key per later query.
    const int window_rows = Window + args.rows() - 1;
    mask_slots(valid.data(), valid.data(), keys.data(), active.data(), capacity,
               window ? window_rows - first : Keys, position, causal);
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

template <bool Compressed, int Bank = 0, typename Packet>
__aicore__ inline bool load_visible_slots(const Packet& args, Mask& valid, int token, int part,
                                         bool& contiguous, int& first, int& count)
{
    return load_visible_at<Compressed>(args, valid, token, part, contiguous, first, count, Bank);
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

template <int FirstOutputHead = 0>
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
            vsts(bf, prob, (head + FirstOutputHead) * Keys, PK_B32, lanes);
        }
        if constexpr (FirstOutputHead == 0) {
            RegTensor<bfloat16_t> empty;
            vbr(empty, 0.0f);
            const MaskReg pad = pset_b16(PAT_VL32);
            for (uint16_t head = 8; head < Heads; ++head) {
                vsts(empty, prob, head * Keys, NORM_B16, pad);
                vsts(zero, stat, head * StatWidth, NORM_B32, pair);
            }
        }
    }
}

template <int Bytes, int Bank = 0>
__aicore__ inline void load_packed(__gm__ uint8_t* cache, Mask& valid, bool contiguous, int first_live, int live_count)
{
    constexpr int BankOff = Bank * KeyBankStride;
    using Records = Tile<TileType::Vec, uint8_t, Keys, PackedStride, BLayout::RowMajor, DYNAMIC, Bytes>;
    using Shape = TileShape2D<uint8_t, DYNAMIC, Bytes>;
    using Stride = pto::Stride<1, 1, 1, Bytes, 1>;
    if (contiguous) {
        Records dst(live_count);
        TASSIGN(dst, PackedBase + BankOff + first_live * PackedStride);
        GlobalTensor<uint8_t, Shape, Stride> src(cache + valid.GetValue(first_live) * Bytes, Shape(live_count, Bytes));
        if constexpr (Bytes == 320) TLOAD<TLoadL2Hint::NormalLastVictim>(dst, src);
        else TLOAD(dst, src);
        return;
    }
    if constexpr (Bytes == 320) {
        // A full sparse partition often has scattered IDs. The fixed DMA
        // shape avoids decoding a dynamic Tensor stride for each key.
        if (live_count == Keys) {
            using Row = Tile<TileType::Vec, uint8_t, 1, PackedStride, BLayout::RowMajor, 1, Bytes>;
            // A full unroll otherwise clones the scalar issue stream
            // for both sparse tiles and both subblock roles.
#pragma clang loop unroll_count(4)
            for (int row = 0; row < Keys; ++row) {
                Row dst;
                TASSIGN(dst, PackedBase + BankOff + row * PackedStride);
                GM<uint8_t, 1, Bytes> src(cache + valid.GetValue(row) * Bytes);
                TLOAD<TLoadL2Hint::NormalLastVictim>(dst, src);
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
        TASSIGN(dst, PackedBase + BankOff + row * PackedStride);
        GlobalTensor<uint8_t, Shape, Stride> src(cache + slot * Bytes, Shape(length, Bytes));
        if constexpr (Bytes == 320) TLOAD<TLoadL2Hint::NormalLastVictim>(dst, src);
        else TLOAD(dst, src);
        row += length;
    }
}

using ResidentPlan = Tile<TileType::Vec, int32_t, 1, track3::indexer::ResidentPlanWords>;
constexpr int HeldPlanWords = KeyBankStride;
static_assert(StatBase + Heads * StatWidth * sizeof(float) <= HeldPlanWords);
static_assert(HeldPlanWords + track3::indexer::ResidentPlanWords * sizeof(int32_t) <=
              ValidBase + KeyBankStride);

__aicore__ inline void prefetch_first_sparse_plan(__gm__ int32_t* indices, int key_part)
{
    if (!indices) return;
    using namespace track3::indexer;
    ResidentPlan runs;
    TASSIGN(runs, HeldPlanWords);
    GM<int32_t, 1, ResidentPlanWords> run_gm(indices + ResidentIds + key_part * ResidentPlanWords);
    TLOAD(runs, run_gm);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID6);
}

// Both banks use the same scalar DMA-issue loop. The Window prefetch owns
// a separate header slot and is consumed exactly once by sparse AIV0.
__aicore__ __attribute__((noinline)) bool load_planned_sparse(
    __gm__ int32_t* indices, __gm__ uint8_t* cache, int key_part, Mask& valid, int bank, bool prefetched)
{
    using namespace track3::indexer;
    static_assert(KeyPositionBase + ResidentPlanWords * sizeof(int32_t) <= PackedBase);
    const int bank_offset = bank * KeyBankStride;
    ResidentPlan plan;
    GM<int32_t, 1, Keys> slots(indices + key_part * Keys);
    if (prefetched) {
        TASSIGN(plan, HeldPlanWords);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID6);
        TLOAD(valid, slots);
    } else {
        TASSIGN(plan, KeyPositionBase + bank_offset);
        GM<int32_t, 1, ResidentPlanWords> runs(indices + ResidentIds + key_part * ResidentPlanWords);
        TLOAD(valid, slots);
        TLOAD(plan, runs);
        PtoSetWaitFlag<PIPE_MTE2, PIPE_S>();
    }
    auto* packed = reinterpret_cast<__ubuf__ uint8_t*>(PackedBase + bank_offset);
    constexpr uint8_t Hint = static_cast<uint8_t>(TLoadL2Hint::NormalLastVictim);
    bool live = false;
    for (int i = 0; i < track3::mla::KvRunLimit; ++i) {
        const int word = i * 4;
        const int count = plan.GetValue(word + 3);
        if (count == 0) break;
        const int source = plan.GetValue(word);
        const int step = plan.GetValue(word + 1);
        const int dest = plan.GetValue(word + 2);
        pto_copy_gm_to_ubuf_align_v2(packed + dest * PackedStride, cache + source * 320, 0,
                                    count, 320, 0, 0, false, Hint, step * 320, PackedStride);
        live = true;
    }
    if (live) set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(EVENT_ID2 + bank));
    return live;
}

template <int Bank, typename Packet>
__aicore__ inline bool planned_key(const Packet& args, int token, int part, Mask& valid, bool prefetched = false)
{
    return load_planned_sparse(attend_data<int32_t>(args, 2), attend_data<uint8_t>(args, 1),
        token * track3::indexer::ResidentParts + part, valid, Bank, prefetched);
}

template <bool Compressed, int Bank, typename Packet>
__aicore__ inline bool issue_key_load(const Packet& args, int token, int part)
{
    constexpr int BankOff = Bank * KeyBankStride;
    auto* cache = attend_data<uint8_t>(args, 1);
    Mask valid;
    TASSIGN(valid, ValidBase + BankOff);
    if constexpr (Compressed) {
        if (args.planned) return planned_key<Bank>(args, token, part, valid);
    }
    bool contiguous = false;
    int first_live = 0, live_count = 0;
    const bool live = load_visible_slots<Compressed, Bank>(args, valid, token, part, contiguous, first_live, live_count);
    if (live) {
        if constexpr (Compressed) {
            load_packed<320, Bank>(cache, valid, contiguous, first_live, live_count);
        } else {
            load_packed<PackedStride, Bank>(cache, valid, contiguous, first_live, live_count);
        }
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(EVENT_ID2 + Bank));
    }
    return live;
}

template <int Bank, typename Packet>
__aicore__ inline bool issue_preplanned_key(const Packet& args, int token, int part, bool prefetched = false)
{
    Mask valid;
    TASSIGN(valid, ValidBase + Bank * KeyBankStride);
    return planned_key<Bank>(args, token, part, valid, prefetched);
}

template <bool Compressed, int Bank>
__aicore__ inline void decode_key(bool live)
{
    constexpr int BankOff = Bank * KeyBankStride;
    Mask valid;
    Packed packed;
    Decoded decoded;
    NZ key_nz;
    TASSIGN(valid, ValidBase + BankOff);
    TASSIGN(packed, PackedBase + BankOff);
    TASSIGN(decoded, DecodedBase + BankOff);
    TASSIGN(key_nz, KeyNzBase + BankOff);
    if (live) {
        wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(EVENT_ID2 + Bank));
        unpack<Compressed>(decoded.data(), packed.data(), valid.data());
    } else {
        TEXPANDS(decoded, static_cast<B>(0));
    }
    TMOV(key_nz, decoded);
}

__aicore__ inline void insert_key_at(int slot, int bank, bool isolated_keys)
{
    const int BankOff = bank * KeyBankStride;
    NZ key_nz;
    Mat<Keys, Dim> key_mat;
    TASSIGN(key_nz, KeyNzBase + BankOff);
    const int base = isolated_keys ? mk1::RouteFKeyBase : 0;
    TASSIGN(key_mat, base + slot * KeyBytes);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    TINSERT(key_mat, key_nz, 0, 0);
    set_intra_block(PIPE_MTE3, KeyReady + slot);
}

template <int Slot, int Bank>
__aicore__ inline void insert_key(bool isolated_keys = false)
{
    insert_key_at(Slot, Bank, isolated_keys);
}

template <int StoredHeads, typename Packet>
__aicore__ inline void emit_softmax_at(const Packet& args, int out_row, bool live, int slot, int bank)
{
    const int BankOff = bank * KeyBankStride;
    auto* statistics = attend_data<float>(args, 9) + out_row * StatWidth;
    Mask valid;
    Score scores;
    Prob prob;
    ProbNZ prob_nz;
    Stat stat;
    Mat<Heads, Keys> prob_mat;
    TASSIGN(valid, ValidBase + BankOff);
    TASSIGN(scores, 0);
    TASSIGN(prob, ProbBase);
    TASSIGN(prob_nz, ProbNzBase);
    TASSIGN(stat, StatBase);
    TASSIGN(prob_mat, 2 * KeyBytes + slot * ProbBytes);
    wait_intra_block(PIPE_V, ScoreReady + slot);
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
    set_intra_block(PIPE_MTE3, ProbReady + slot);
    Tile<TileType::Vec, float, StoredHeads, StatWidth> stored;
    TASSIGN(stored, StatBase);
    GM<float, StoredHeads, StatWidth> stat_mem(statistics);
    TSTORE(stat_mem, stored);
}

template <int Slot, int StoredHeads, int Bank, typename Packet>
__aicore__ inline void emit_softmax_and_stats(const Packet& args, int out_row, bool live)
{
    emit_softmax_at<StoredHeads>(args, out_row, live, Slot, Bank);
}

template <int StoredHeads, typename Packet>
__aicore__ __attribute__((noinline)) void planned_softmax(
    const Packet& args, int out_row, bool live, int slot, int bank)
{
    emit_softmax_at<StoredHeads>(args, out_row, live, slot, bank);
}

template <int StoredHeads, typename Packet>
__aicore__ __attribute__((noinline)) void vector_planned_stripe(
    const Packet& args, int row, int first, int next, int out0, int out1, int lane, bool prefetched)
{
    const bool live0 = issue_preplanned_key<0>(args, row, first, prefetched);
    decode_key<true, 0>(live0);
    insert_key_at(lane, 0, true);
    const bool live1 = issue_preplanned_key<1>(args, row, next);
    decode_key<true, 1>(live1);
    planned_softmax<StoredHeads>(args, out0, live0, lane, 0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
    wait_intra_block(PIPE_MTE3, GatherFree + lane);
    insert_key_at(lane, 1, true);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
    planned_softmax<StoredHeads>(args, out1, live1, lane, 1);
    wait_intra_block(PIPE_MTE3, GatherFree + lane);
    PtoSetWaitFlag<PIPE_MTE3, PIPE_MTE2>();
    PtoSetWaitFlag<PIPE_MTE3, PIPE_V>();
}

template <int Slot, int StoredHeads, bool Compressed, typename Packet>
__aicore__ inline void vector_attention(const Packet& args, int token, int part, int out_row, bool isolated_keys = false)
{
    const bool live = issue_key_load<Compressed, 0>(args, token, part);
    decode_key<Compressed, 0>(live);
    insert_key<Slot, 0>(isolated_keys);
    emit_softmax_and_stats<Slot, StoredHeads, 0>(args, out_row, live);
    wait_intra_block(PIPE_MTE3, GatherFree + Slot);
    // UB buffers are reused by the next job on this lane.
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
}

// Overlap Job 1's scattered HBM key gathers with Job 0's Cube QK^T and Job 1's FP4 unpack+NZ
// with Job 0's Cube PV using ping-pong UB banks [2KB..90KB) and [96KB..184KB).
template <int Slot, int StoredHeads, bool FirstCompressed, bool SecondCompressed, bool OnlyPlanned = false,
          typename Packet0, typename Packet1>
__aicore__ inline void vector_attention_pair(
    const Packet0& args0, int token0, int part0, int out_row0,
    const Packet1& args1, int token1, int part1, int out_row1, bool isolated_keys = false,
    bool prefetched = false)
{
    const bool live0 = [&]() __aicore__ {
        if constexpr (OnlyPlanned) {
            static_assert(FirstCompressed && SecondCompressed);
            return issue_preplanned_key<0>(args0, token0, part0, prefetched);
        } else
            return issue_key_load<FirstCompressed, 0>(args0, token0, part0);
    }();
    decode_key<FirstCompressed, 0>(live0);
    insert_key<Slot, 0>(isolated_keys);
    // Launch Job 1's 32 scattered HBM gathers immediately while Cube runs Job 0 QK^T.
    const bool live1 = [&]() __aicore__ {
        if constexpr (OnlyPlanned) {
            static_assert(FirstCompressed && SecondCompressed);
            return issue_preplanned_key<1>(args1, token1, part1);
        } else
            return issue_key_load<SecondCompressed, 1>(args1, token1, part1);
    }();
    // On the folded ordinary-layer path, predecode bank 1 while Cube
    // runs the first QK. Bank 0's softmax still uses its original operands.
    if (isolated_keys) decode_key<SecondCompressed, 1>(live1);
    emit_softmax_and_stats<Slot, StoredHeads, 0>(args0, out_row0, live0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
    if (!isolated_keys) decode_key<SecondCompressed, 1>(live1);
    wait_intra_block(PIPE_MTE3, GatherFree + Slot);
    // L1 key slot is now free and Bank 1 key_nz is already ready -> immediate TINSERT.
    insert_key<Slot, 1>(isolated_keys);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
    emit_softmax_and_stats<Slot, StoredHeads, 1>(args1, out_row1, live1);
    wait_intra_block(PIPE_MTE3, GatherFree + Slot);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
}
__tf__ __aicore__ inline void fold_window_slots(Mask::TileDType __out__ result,
                                               Mask::TileDType __in__ front,
                                               Mask::TileDType __in__ tail)
{
    auto* out = (__ubuf__ int32_t*)__cce_get_tile_ptr(result);
    auto* p0 = (__ubuf__ int32_t*)__cce_get_tile_ptr(front);
    auto* p4 = (__ubuf__ int32_t*)__cce_get_tile_ptr(tail);
    __VEC_SCOPE__ {
        MaskReg lanes = pset_b32(PAT_VL32);
        MaskReg valid;
        RegTensor<int32_t> first, last;
        vlds(first, p0, 0, NORM);
        vlds(last, p4, 0, NORM);
        vcmps_ge(valid, first, 0, lanes);
        vsel(first, first, last, valid);
        vsts(first, out, 0, NORM_B32, lanes);
    }
}

using WindowWriteSlots = Tile<TileType::Vec, int32_t, 1, 8>;
static_assert(WindowPending + Keys * sizeof(int32_t) <= WindowWrites);
static_assert(WindowWrites + 8 * sizeof(int32_t) <= ValidBase);

__tf__ __aicore__ void split_window_by_publication(
    Mask::TileDType __in__ valid_arg, WindowWriteSlots::TileDType __in__ slots_arg,
    Mask::TileDType __out__ history_arg, Mask::TileDType __out__ pending_arg)
{
    auto* valid = (__ubuf__ int32_t*)__cce_get_tile_ptr(valid_arg);
    auto* slots = (__ubuf__ int32_t*)__cce_get_tile_ptr(slots_arg);
    auto* history = (__ubuf__ int32_t*)__cce_get_tile_ptr(history_arg);
    auto* pending = (__ubuf__ int32_t*)__cce_get_tile_ptr(pending_arg);
    __VEC_SCOPE__ {
        const auto lanes = pset_b32(PAT_VL32);
        MaskReg match;
        pnot(match, lanes, lanes);
        RegTensor<int32_t> keys, invalid, value;
        vbr(invalid, -1);
        vlds(keys, valid, 0, NORM);
        for (uint16_t slot = 0; slot < 8; ++slot) {
            MaskReg equal;
            RegTensor<int32_t> written;
            vlds(written, slots, slot, BRC_B32);
            vcmp_eq(equal, keys, written, lanes);
            por(match, match, equal, lanes);
        }
        vsel(value, invalid, keys, match);
        vsts(value, history, 0, NORM_B32, lanes);
        vsel(value, keys, invalid, match);
        vsts(value, pending, 0, NORM_B32, lanes);
    }
}

template <typename Packet>
__aicore__ __attribute__((noinline)) WindowPreparation prepare_window_masks(
    const Packet& args, int token, int part)
{
    WindowPreparation result;
    Mask front;
    TASSIGN(front, ValidBase);
    result.front_live = load_visible_slots<false, 0>(args, front, token, part,
        result.contiguous, result.first, result.count);
    if (part == 0) {
        Mask tail, combined;
        TASSIGN(tail, ValidBase + KeyBankStride);
        TASSIGN(combined, WindowCombined);
        result.tail_live = load_visible_slots<false, 1>(args, tail, token, 4,
            result.contiguous, result.first, result.count);
        fold_window_slots(combined.data(), front.data(), tail.data());
        PtoSetWaitFlag<PIPE_V, PIPE_S>();
        result.contiguous = false;
        result.first = 0;
        result.count = 0;
    }
    return result;
}

template <typename Packet>
__aicore__ __attribute__((noinline)) WindowPreparation stage_window_history(
    const Packet& args, __gm__ int32_t* write_slots, int token, int part)
{
    WindowWriteSlots writes;
    TASSIGN(writes, WindowWrites);
    GM<int32_t, 1, 8> writes_gm(write_slots);
    TLOAD(writes, writes_gm);
    auto result = prepare_window_masks(args, token, part);
    // prepare_window_masks waits on its MTE2 input, including the earlier slot load.
    Mask valid, history, pending;
    TASSIGN(valid, part == 0 ? WindowCombined : ValidBase);
    TASSIGN(history, WindowHistory);
    TASSIGN(pending, WindowPending);
    split_window_by_publication(valid.data(), writes.data(), history.data(), pending.data());
    PtoSetWaitFlag<PIPE_V, PIPE_S>();
    load_packed<PackedStride>(attend_data<uint8_t>(args, 1), history, false, 0, 0);
    result.prepared = true;
    return result;
}

// Both Window forms place GK32 in the same bank. Only the visibility
// preparation differs for the folded end groups.
__aicore__ __attribute__((noinline)) void stage_window_key(__gm__ uint8_t* cache, Mask& valid,
    bool live, bool contiguous, int first_live, int count, bool isolated_keys, bool prefetched)
{
    Packed packed;
    Decoded decoded;
    NZ key_nz;
    TASSIGN(packed, PackedBase);
    TASSIGN(decoded, DecodedBase);
    TASSIGN(key_nz, KeyNzBase);
    if (live) {
        if (prefetched) {
            Mask pending;
            TASSIGN(pending, WindowPending);
            load_packed<PackedStride>(cache, pending, false, 0, 0);
        } else {
            load_packed<PackedStride>(cache, valid, contiguous, first_live, count);
        }
        PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
        unpack<false>(decoded.data(), packed.data(), valid.data());
    } else {
        TEXPANDS(decoded, static_cast<B>(0));
    }
    TMOV(key_nz, decoded);
    insert_key<0, 0>(isolated_keys);
}

template <int StoredHeads, typename Packet>
__aicore__ inline void vector_window_single(const Packet& args, int token, int part, int out_row,
    bool isolated_keys, __gm__ int32_t* plan, int key_part, const WindowPreparation* prepared = nullptr)
{
    Mask valid;
    TASSIGN(valid, ValidBase);
    const auto window = prepared && prepared->prepared ? *prepared : prepare_window_masks(args, token, part);
    const bool live = window.front_live;
    stage_window_key(attend_data<uint8_t>(args, 1), valid, live, window.contiguous, window.first,
                     window.count, isolated_keys, window.prepared);
    prefetch_first_sparse_plan(plan, key_part);
    emit_softmax_and_stats<0, StoredHeads, 0>(args, out_row, live);
    wait_intra_block(PIPE_MTE3, GatherFree);
    PtoSetWaitFlag<PIPE_MTE3, PIPE_MTE2>();
    PtoSetWaitFlag<PIPE_MTE3, PIPE_V>();
}

template <int StoredHeads, typename Packet>
__aicore__ inline void vector_window_ends(const Packet& args, int token, int out_row, bool isolated_keys = false,
    __gm__ int32_t* plan = nullptr, int key_part = 0, const WindowPreparation* prepared = nullptr)
{
    Mask front, tail, combined;
    TASSIGN(front, ValidBase);
    TASSIGN(tail, ValidBase + KeyBankStride);
    TASSIGN(combined, WindowCombined);
    const auto window = prepared && prepared->prepared ? *prepared : prepare_window_masks(args, token, 0);
    const bool front_live = window.front_live;
    const bool tail_live = window.tail_live;
    stage_window_key(attend_data<uint8_t>(args, 1), combined, front_live || tail_live,
                     false, 0, 0, isolated_keys, window.prepared);
    prefetch_first_sparse_plan(plan, key_part);
    Score scores;
    Prob prob;
    ProbNZ nz;
    Stat stat;
    Tile<TileType::Vec, float, StoredHeads, StatWidth> stored;
    TASSIGN(scores, 0);
    TASSIGN(prob, ProbBase);
    TASSIGN(nz, ProbNzBase);
    TASSIGN(stat, StatBase);
    TASSIGN(stored, StatBase);
    auto* stats = attend_data<float>(args, 9) + out_row * StatWidth;
    wait_intra_block(PIPE_V, ScoreReady);
    if (front_live) softmax(scores.data(), front.data(), prob.data(), stat.data());
    else {
        TEXPANDS(prob, static_cast<B>(0));
        TEXPANDS(stat, 0.0f);
    }
    PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
    GM<float, StoredHeads, StatWidth> front_out(stats);
    TSTORE(front_out, stored);
    PtoSetWaitFlag<PIPE_MTE3, PIPE_V>();
    if (tail_live) softmax<StoredHeads>(scores.data(), tail.data(), prob.data(), stat.data());
    else TEXPANDS(stat, 0.0f);

    Mat<Heads, Keys> destination;
    TASSIGN(destination, ProbSlot<0>);
    TMOV(nz, prob);
    PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
    TINSERT(destination, nz, 0, 0);
    set_intra_block(PIPE_MTE3, ProbReady);
    GM<float, StoredHeads, StatWidth> tail_out(stats + 4 * StoredHeads * StatWidth);
    TSTORE(tail_out, stored);
    wait_intra_block(PIPE_MTE3, GatherFree);
    PtoSetWaitFlag<PIPE_MTE3, PIPE_MTE2>();
    PtoSetWaitFlag<PIPE_MTE3, PIPE_V>();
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
                                      int query_slot = 0, bool prestaged = false,
                                      bool wait_prev_slot = false, bool set_next_slot = false,
                                      bool defer_final_fix = false, bool isolated_keys = false)
{
    constexpr int LocBase = Slot * Heads * Dim * sizeof(float);
    constexpr int LobBase = Slot * KeyBytes;
    constexpr int LoaProbBase = Heads * Dim * sizeof(B) + Slot * ProbBytes;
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
    TASSIGN(key, key_slot<Slot>(isolated_keys));
    TASSIGN(right, LobBase);
    if (wait_prev_slot) wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(EVENT_ID4 + Slot));
    TMOV(right, key);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    if (wait_prev_slot) wait_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(EVENT_ID2 + Slot));
    TileAcc<float, Heads, Keys> dot;
    TASSIGN(dot, LocBase);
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
    // The query remains at L0A base while the value product uses per-slot L0A/L0B/L0C banks.
    TASSIGN(prob, LoaProbBase);
    TASSIGN(v, key_slot<Slot>(isolated_keys));
    TASSIGN(value, LobBase);
    TASSIGN(weighted, LocBase);
    TMOV(prob, p);
    TEXTRACT(value, v, 0, 0);
    // The vector lane may refill L1 once MTE1 has taken the operands.
    set_intra_block(PIPE_MTE1, cube_event<Slot>(GatherFree));
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    TMATMUL<AccPhase::Final>(weighted, prob, value);
    if (set_next_slot) set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(EVENT_ID4 + Slot));
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    GM<float, StoredHeads, Dim> out(result);
    TileAcc<float, Heads, Dim, StoredHeads, Dim> stored;
    TASSIGN(stored, LocBase);
    TSTORE<STPhase::Final>(out, stored);
    if (set_next_slot) {
        set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(EVENT_ID2 + Slot));
    } else if (!defer_final_fix) {
        // Retire the output before the next job overwrites L0C.
        set_flag(PIPE_FIX, PIPE_S, EVENT_ID1);
        wait_flag(PIPE_FIX, PIPE_S, EVENT_ID1);
    }
}

// The two in-flight sparse jobs use distinct L0B, L0C, and FIX credits.
// Q at L0A base is read-only for both products until the pair retires.
template <int Slot, typename Packet>
__aicore__ inline void cube_sparse_qk(const Packet& args, int token, bool load_query, bool reuse, bool isolated_keys = false)
{
    constexpr int loc = Slot * Heads * Dim * sizeof(float);
    constexpr int lob = Slot * KeyBytes;
    if (load_query) {
        stage_attention_query(args, token, 0);
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(EVENT_ID0 + Slot));
    }
    wait_intra_block(PIPE_S, cube_event<Slot>(KeyReady));
    TileLeft<B, Heads, Dim> left;
    TASSIGN(left, 0);
    if (load_query) {
        wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(EVENT_ID0 + Slot));
        Mat<Heads, Dim> q;
        TASSIGN(q, QueryBase);
        TMOV(left, q);
    }
    using TransposedKey = Tile<TileType::Mat, B, Dim, Keys, BLayout::RowMajor, Dim, Keys, SLayout::ColMajor>;
    TransposedKey key;
    TileRight<B, Dim, Keys> right;
    TASSIGN(key, key_slot<Slot>(isolated_keys));
    TASSIGN(right, lob);
    if (reuse) wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(EVENT_ID4 + Slot));
    TMOV(right, key);
    set_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(EVENT_ID0 + Slot));
    wait_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(EVENT_ID0 + Slot));
    if (reuse) wait_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(EVENT_ID2 + Slot));
    TileAcc<float, Heads, Keys> dot;
    TASSIGN(dot, loc);
    TMATMUL<AccPhase::Final>(dot, left, right);
    set_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(EVENT_ID0 + Slot));
    wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(EVENT_ID0 + Slot));
    Score scores;
    TASSIGN(scores, 0);
    constexpr auto vector = Slot == 1 ? AccToVecMode::SingleModeVec1 : AccToVecMode::SingleModeVec0;
    TMOV<STPhase::Final, Score, TileAcc<float, Heads, Keys>, vector>(scores, dot);
    set_intra_block(PIPE_FIX, cube_event<Slot>(ScoreReady));
    set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(EVENT_ID6 + Slot));
}

template <int Slot, int StoredHeads, typename Packet>
__aicore__ inline void cube_sparse_pv(const Packet& args, int out_row, bool refill, bool isolated_keys = false)
{
    constexpr int loc = Slot * Heads * Dim * sizeof(float);
    constexpr int lob = Slot * KeyBytes;
    constexpr int prob_base = Heads * Dim * sizeof(B) + Slot * ProbBytes;
    wait_intra_block(PIPE_MTE1, cube_event<Slot>(ProbReady));
    Mat<Heads, Keys> p;
    TileLeft<B, Heads, Keys> prob;
    Mat<Keys, Dim> v;
    TileRight<B, Keys, Dim> value;
    TileAcc<float, Heads, Dim> weighted;
    TASSIGN(p, ProbSlot<Slot>);
    TASSIGN(prob, prob_base);
    TASSIGN(v, key_slot<Slot>(isolated_keys));
    TASSIGN(value, lob);
    TASSIGN(weighted, loc);
    TMOV(prob, p);
    TEXTRACT(value, v, 0, 0);
    set_intra_block(PIPE_MTE1, cube_event<Slot>(GatherFree));
    set_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(EVENT_ID0 + Slot));
    wait_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(EVENT_ID0 + Slot));
    wait_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(EVENT_ID6 + Slot));
    TMATMUL<AccPhase::Final>(weighted, prob, value);
    if (refill) set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(EVENT_ID4 + Slot));
    set_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(EVENT_ID0 + Slot));
    wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(EVENT_ID0 + Slot));
    auto* result = attend_data<float>(args, 8) + out_row * Dim;
    GM<float, StoredHeads, Dim> out(result);
    TileAcc<float, Heads, Dim, StoredHeads, Dim> stored;
    TASSIGN(stored, loc);
    TSTORE<STPhase::Final>(out, stored);
    if (refill) set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(EVENT_ID2 + Slot));
}

#endif
}  // namespace
