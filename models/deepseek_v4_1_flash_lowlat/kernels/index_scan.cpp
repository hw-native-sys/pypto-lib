// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include <pto/pto-inst.hpp>
#include "index_candidates.hpp"

using namespace pto;
using namespace dsv41;

namespace {
using F4 = float4_e2m1x2_t;
using S = float8_e8m0_t;
constexpr int Heads = 32;
constexpr int Dim = 128;
constexpr int TokenTile = 16;
constexpr int Coarse = 8;
constexpr int BlocksPerTile = TokenTile / Coarse;
constexpr int Top = 512;
constexpr int Pool = 2048;
constexpr int Scratch = TokenTile * 68;
constexpr int Received = 0;
constexpr int DataReady = 4;
constexpr int ScoresReady = 6;
constexpr int StagingLanes = 2;

template <typename T, int R, int C, Layout L = Layout::ND>
using GM = GlobalTensor<T, TileShape2D<T, R, C, L>, BaseShape2D<T, R, C, L>, L>;
using ResultTile = Tile<TileType::Vec, bfloat16_t, Heads, TokenTile>;
using ScoreTile = Tile<TileType::Vec, bfloat16_t, 1, TokenTile>;
using WeightTile = Tile<TileType::Vec, float, 1, Heads>;

constexpr int KeyPayloadL1 = 16384;
constexpr int KeyScalesL1 = 32768;

#ifdef __DAV_CUBE__
template <int Keys = TokenTile, bool Local = false, bool BothVectors = false>
__aicore__ inline void score_tiles(
    __gm__ int64_t* args, int row, int first, int last, int stride, int first_lane_tiles = 0)
{
    auto* payload = phase2_data<F4>(args, 0) + row * Heads * Dim / 2;
    auto* qscale = phase2_data<S>(args, 1) + row * Heads * 4;
    constexpr int StageBytes = Keys * 68;
    static_assert(Local == (Keys != TokenTile));
    auto* stage = phase2_data<uint8_t>(args, 7) + row * StagingLanes * StageBytes;
    Tile<TileType::Mat, F4, Heads, Dim, BLayout::ColMajor, Heads, Dim, SLayout::RowMajor> q;
    Tile<TileType::Mat, S, Heads, 4, BLayout::RowMajor, Heads, 4, SLayout::RowMajor, 32> qs;
    TASSIGN(q, 0);
    TASSIGN(qs, 8192);
    GM<F4, Heads, Dim> q_mem(payload);
    GM<S, Heads, 4, Layout::MX_A_ND> qs_mem(qscale);
    TLOAD(q, q_mem);
    TLOAD(qs, qs_mem);
    TileLeft<F4, Heads, Dim> left;
    TileLeftScale<S, Heads, 4> left_scale;
    TASSIGN(left, 0);
    TASSIGN(left_scale, GetScaleAddr(left.data()));
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    TEXTRACT(left, q, 0, 0);
    TEXTRACT(left_scale, qs, 0, 0);
    Tile<TileType::Mat, F4, Dim, Keys, BLayout::RowMajor, Dim, Keys, SLayout::ColMajor> k;
    Tile<TileType::Mat, S, 4, Keys, BLayout::ColMajor, 4, Keys, SLayout::ColMajor, 32> ks;
    TileRight<F4, Dim, Keys> right;
    TileRightScale<S, 4, Keys> right_scale;
    TileAcc<float, Heads, Keys> dot;
    using Output = Tile<TileType::Vec, bfloat16_t, Heads, Keys>;
    Output result;
    TASSIGN(k, 16384);
    TASSIGN(ks, 32768);
    TASSIGN(right, 0);
    TASSIGN(right_scale, GetScaleAddr(right.data()));
    TASSIGN(dot, 0);
    int step = 0;
    for (int block = first; block < last; block += (Keys / Coarse) * stride, ++step) {
        const bool second = BothVectors && step >= first_lane_tiles;
        const int slot = (step - (second ? first_lane_tiles : 0)) % StagingLanes;
        const int l1_slot = slot + (second ? StagingLanes : 0);
        auto* payload_stage = stage + slot * StageBytes;
        TASSIGN(result, Received + slot * Heads * Keys * sizeof(bfloat16_t));
        if constexpr (Local) {
            TASSIGN(k, KeyPayloadL1 + l1_slot * Keys * 64);
            TASSIGN(ks, KeyScalesL1 + l1_slot * Keys * 4);
            wait_intra_block(PIPE_MTE1, DataReady + slot + (second ? 16 : 0));
        } else {
            wait_intra_block(PIPE_MTE2, DataReady + slot);
            GM<F4, Dim, Keys, Layout::DN> payload_mem(reinterpret_cast<__gm__ F4*>(payload_stage));
            GM<S, 4, Keys, Layout::MX_B_DN> scale_mem(reinterpret_cast<__gm__ S*>(payload_stage + Keys * 64));
            TLOAD(k, payload_mem);
            TLOAD(ks, scale_mem);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
        }
        if constexpr (Keys != TokenTile) {
            if (step != 0) wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        }
        TMOV(right, k);
        TMOV(right_scale, ks);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
        TMATMUL_MX<AccPhase::Final>(dot, left, left_scale, right, right_scale);
        if constexpr (Keys != TokenTile) {
            // A ready second slot can advance while Cube is still using
            // the first slot's L1 and L0B operands.
            if (block + (Keys / Coarse) * stride < last) {
                set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
            }
        }
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
        if (second) {
            TMOV<STPhase::Final, Output, TileAcc<float, Heads, Keys>, AccToVecMode::SingleModeVec1,
                 ReluPreMode::NormalRelu>(result, dot);
        } else {
            TMOV<STPhase::Final, Output, TileAcc<float, Heads, Keys>, AccToVecMode::SingleModeVec0,
                 ReluPreMode::NormalRelu>(result, dot);
        }
        set_intra_block(PIPE_FIX, ScoresReady + slot + (second ? 16 : 0));
        if constexpr (Keys == TokenTile) {
            if (block + (Keys / Coarse) * stride < last) PtoSetWaitFlag<PIPE_FIX, PIPE_S>();
        }
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
    }
}
#endif

#ifdef __DAV_VEC__
template <int Keys = TokenTile>
__tf__ __aicore__ inline void weight_scores(
    typename Tile<TileType::Vec, bfloat16_t, Heads, Keys>::TileDType __in__ dots,
    WeightTile::TileDType __in__ weights,
    typename Tile<TileType::Vec, bfloat16_t, 1, Keys>::TileDType __out__ result)
{
    auto* score = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(dots);
    auto* weight = (__ubuf__ float*)__cce_get_tile_ptr(weights);
    auto* output = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(result);
    __VEC_SCOPE__ {
        MaskReg keys = Keys == TokenTile ? pset_b32(PAT_VL16) : pset_b32(PAT_ALL);
        RegTensor<float> total;
        RegTensor<bfloat16_t> rounded;
        vdup(total, 0.0f, keys, MODE_ZEROING);
        for (uint16_t head = 0; head < Heads; ++head) {
            RegTensor<bfloat16_t> raw;
            RegTensor<float> dot, factor;
            vlds(raw, score, head * Keys, UNPK_B16);
            vcvt(dot, raw, keys, PART_EVEN);
            vlds(factor, weight, head, BRC_B32);
            vmul(dot, dot, factor, keys, MODE_ZEROING);
            vadd(total, total, dot, keys, MODE_ZEROING);
            vcvt(rounded, total, keys, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(total, rounded, keys, PART_EVEN);
        }
        vsts(rounded, output, 0, PK_B32, keys);
    }
#if defined(DSPARK_RESIDENT_PYPTO_LEAVES) || defined(DSPARK_RESIDENT_RETIRE_LONG_SCORES)
    if constexpr (Keys != TokenTile) {
        // The long-scan packer reloads this UB score row in a separate VF.
        // Its S-to-V event orders the scalar key metadata.
        PtoSetWaitFlag<PIPE_V, PIPE_S>();
    }
#endif
}

constexpr int RawStride = 96;
constexpr int KeyUb = 4096;
constexpr int KeySlotBytes = TokenTile * RawStride + TokenTile * sizeof(uint32_t);
constexpr int HeapUb = KeyUb + StagingLanes * KeySlotBytes;

using RawKeys = Tile<TileType::Vec, uint8_t, TokenTile, RawStride>;
using KeyPayload = Tile<TileType::Vec, uint8_t, TokenTile, RawStride, BLayout::RowMajor, TokenTile, 64>;
using CodeRow = Tile<TileType::Vec, uint32_t, 1, TokenTile>;

__tf__ __aicore__ inline void gather_key_codes(
    CodeRow::TileDType __out__ target, RawKeys::TileDType __in__ keys)
{
    auto* dst = (__ubuf__ uint32_t*)__cce_get_tile_ptr(target);
    auto* src = (__ubuf__ uint32_t*)__cce_get_tile_ptr(keys);
    __VEC_SCOPE__ {
        MaskReg valid = pset_b32(PAT_VL16);
        RegTensor<uint32_t> index, values;
        vci((RegTensor<int32_t>&)index, 0, INC_ORDER);
        vmuls(index, index, RawStride / 4, valid, MODE_ZEROING);
        vadds(index, index, 16, valid, MODE_ZEROING);
        vgather2(values, src, index, valid);
        vsts(values, dst, 0, NORM_B32, valid);
    }
}

template <int Capacity>
using CandidateRow = Tile<TileType::Vec, int32_t, 1, Capacity * 2>;

template <int Capacity>
__tf__ __aicore__ inline void pad_candidates(typename CandidateRow<Capacity>::TileDType __out__ data)
{
    auto* output = (__ubuf__ int32_t*)__cce_get_tile_ptr(data);
    __VEC_SCOPE__ {
        MaskReg full = pset_b32(PAT_ALL);
        RegTensor<int32_t> ids, scores, pad, unused;
        vdup(ids, -1, full, MODE_ZEROING);
        vdup(scores, 0xff80, full, MODE_ZEROING);
        vintlv(pad, unused, ids, scores);
        for (uint16_t word = 0; word < Capacity * 2; word += 64)
            vsts(pad, output, word, NORM_B32, full);
    }
}

struct KeyPlan {
    __gm__ uint8_t* keys;
    __gm__ int32_t* pages;
    __gm__ int32_t* plan;
    int page_rows, page_count, history, anchor, ratio, row, length;
    bool planned;

    __aicore__ inline void stage(int block, int last, int stride, int slot,
                                 int (&logical_block)[BlocksPerTile], int (&logical)[TokenTile],
                                 __gm__ uint8_t* stage) const
    {
        for (int i = 0; i < BlocksPerTile; ++i) {
            const int item = block + i * stride;
            logical_block[i] = item >= last ? -1 : (planned ? plan[item] : item);
        }
        const int base = KeyUb + slot * KeySlotBytes;
        const auto event = static_cast<event_t>(slot);
        RawKeys raw;
        KeyPayload payload;
        CodeRow codes;
        TASSIGN(raw, base);
        TASSIGN(payload, base);
        TASSIGN(codes, base + TokenTile * RawStride);
        TEXPANDS(raw, static_cast<uint8_t>(0));
        set_flag(PIPE_V, PIPE_MTE2, event);
        wait_flag(PIPE_V, PIPE_MTE2, event);
        for (int key = 0; key < TokenTile; ++key) {
            const int block_id = logical_block[key / Coarse];
            const int id = block_id * Coarse + key % Coarse;
            const int physical = block_id >= 0 && id < length
                ? physical_key(id, anchor, ratio, row, page_rows, pages, page_count, history)
                : -1;
            logical[key] = physical < 0 ? -1 : id;
            if (physical >= 0) {
                Tile<TileType::Vec, uint8_t, 1, RawStride, BLayout::RowMajor, 1, 68> fragment;
                TASSIGN(fragment, base + key * RawStride);
                GM<uint8_t, 1, 68> source(keys + physical * 68);
                TLOAD(fragment, source);
            }
        }
        set_flag(PIPE_MTE2, PIPE_V, event);
        wait_flag(PIPE_MTE2, PIPE_V, event);
        gather_key_codes(codes.data(), raw.data());
        set_flag(PIPE_V, PIPE_MTE3, event);
        wait_flag(PIPE_V, PIPE_MTE3, event);
        GM<uint8_t, TokenTile, 64> dest(stage);
        GM<uint32_t, 1, TokenTile> scale(reinterpret_cast<__gm__ uint32_t*>(stage + TokenTile * 64));
        TSTORE(dest, payload);
        TSTORE(scale, codes);
        set_intra_block(PIPE_MTE3, DataReady + slot);
    }
};

template <int Capacity>
__aicore__ inline void store_candidates(CandidateRow<Capacity>& items, __gm__ int32_t* out)
{
    GM<int32_t, 1, Capacity * 2> destination(out);
    TSTORE(destination, items);
}

__aicore__ inline void select_tiles(__gm__ int64_t* args, int row, int length, int first, int last, int stride)
{
    auto* weights = phase2_data<float>(args, 2) + row * Heads;
    auto* request = phase2_data<int32_t>(args, 5);
    auto* plan = phase2_data<int32_t>(args, 6) + row * (Pool + 16);
    auto* stage = phase2_data<uint8_t>(args, 7) + row * StagingLanes * Scratch;
    auto* top = phase2_data<int32_t>(args, 8) + row * Top * 2;
    auto* pool = phase2_data<int32_t>(args, 9) + row * Pool * 2;
    const bool coarse = args[17];
    const int blocks = first < last ? (last - first + stride - 1) / stride : 0;
    const int tiles = (blocks + BlocksPerTile - 1) / BlocksPerTile;
    const bool keep_all_keys = blocks <= Top / Coarse;
    const bool keep_all_blocks = blocks <= Pool;
    CandidateRow<Top> top_items;
    CandidateRow<Pool> pool_items;
    TASSIGN(top_items, HeapUb);
    TASSIGN(pool_items, HeapUb + Top * sizeof(IndexPair));
    pad_candidates<Top>(top_items.data());
    if (coarse) pad_candidates<Pool>(pool_items.data());
    auto* local_top = reinterpret_cast<__ubuf__ IndexPair*>(top_items.data());
    auto* local_pool = reinterpret_cast<__ubuf__ IndexPair*>(pool_items.data());

    ResultTile dots;
    WeightTile factors;
    Tile<TileType::Vec, bfloat16_t, 1, Heads> rounded_factors;
    ScoreTile totals;
    Tile<TileType::Vec, uint16_t, 1, TokenTile> bits;
    constexpr int Factors = Received + StagingLanes * Heads * TokenTile * sizeof(bfloat16_t);
    TASSIGN(factors, Factors);
    TASSIGN(rounded_factors, Factors + Heads * sizeof(float));
    TASSIGN(totals, Factors + Heads * (sizeof(float) + sizeof(bfloat16_t)));
    TASSIGN(bits, Factors + Heads * (sizeof(float) + sizeof(bfloat16_t)));
    if (blocks != 0) {
        GM<float, 1, Heads> source(weights);
        TLOAD(factors, source);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
#ifdef DSPARK_RESIDENT_PYPTO_LEAVES
        static_assert(Heads == 32);
        ::pypto_direct::source_score_factors((__ubuf__ float*)factors.data());
        PtoSetWaitFlag<PIPE_V, PIPE_S>();
#else
        TCVT(rounded_factors, factors, RoundMode::CAST_RINT);
        TCVT(factors, rounded_factors, RoundMode::CAST_NONE);
        TMULS(factors, factors, 0.015625f);
        TCVT(rounded_factors, factors, RoundMode::CAST_RINT);
        TCVT(factors, rounded_factors, RoundMode::CAST_NONE);
#endif
    }
    KeyPlan keys{
        phase2_data<uint8_t>(args, 3), phase2_data<int32_t>(args, 4), plan,
        static_cast<int>(args[11]), static_cast<int>(args[12]), static_cast<int>(args[13]),
        ::dsv41::load_device_i32(request),
        static_cast<int>(args[14]), row, length, args[16] && ::dsv41::load_device_i32(plan + Pool) == 0,
    };
    int logical[StagingLanes][TokenTile];
    int logical_block[StagingLanes][BlocksPerTile];
    for (int slot = 0; slot < StagingLanes && slot < tiles; ++slot) {
        keys.stage(first + slot * BlocksPerTile * stride, last, stride, slot,
                   logical_block[slot], logical[slot], stage + slot * Scratch);
    }
    int top_count = 0, pool_count = 0;
    for (int step = 0; step < tiles; ++step) {
        const int slot = step % StagingLanes;
        TASSIGN(dots, Received + slot * Heads * TokenTile * sizeof(bfloat16_t));
        wait_intra_block(PIPE_V, ScoresReady + slot);
        weight_scores(dots.data(), factors.data(), totals.data());
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        for (int i = 0; i < BlocksPerTile; ++i) {
            const int block_id = logical_block[slot][i];
            if (block_id < 0) continue;
            uint16_t block_score = 0xff80;
            for (int key = i * Coarse; key < (i + 1) * Coarse; ++key) {
                const int id = logical[slot][key];
                if (id < 0) continue;
                const uint16_t total = bits.GetValue(key);
                if ((total & 0x7fffu) > 0x7f80u || total == 0xff80u) continue;
                const IndexPair candidate{id, total};
                if (keep_all_keys) write_pair(local_top, top_count++, candidate);
                else add_pair(local_top, Top, top_count, candidate);
                if (bf16_value(total) > bf16_value(block_score)) block_score = total;
            }
            if (coarse) {
                const bool newest = block_id == (length - 1) / Coarse;
                if (newest || block_score != 0xff80) {
                    if (block_score == 0x7f80) block_score = 0x7f7f;
                    const IndexPair candidate{block_id, newest ? 0x7f80 : block_score};
                    if (keep_all_blocks) write_pair(local_pool, pool_count++, candidate);
                    else add_pair(local_pool, Pool, pool_count, candidate);
                }
            }
        }
        const int next = step + StagingLanes;
        if (next < tiles) {
            keys.stage(first + next * BlocksPerTile * stride, last, stride, slot,
                       logical_block[slot], logical[slot], stage + slot * Scratch);
        }
    }
    if (blocks == 0) {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    } else {
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    }
    store_candidates<Top>(top_items, top);
    if (coarse) store_candidates<Pool>(pool_items, pool);
    pipe_barrier(PIPE_MTE3);
}
#endif
}  // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
    auto* request = phase2_data<int32_t>(args, 5);
    int rank = args[10];
    int ratio = args[14], mode = args[15];
    int row = get_block_idx(args);
    const int req_anchor = ::dsv41::load_device_i32(request);
    const int req_width = ::dsv41::load_device_i32(request + 1);
    if (row >= req_width || (mode == 1 && row % static_cast<int>(args[19]) != rank)) {
#ifdef __DAV_VEC__
        select_tiles(args, row, 0, 0, 0, 1);
#endif
        return;
    }
    int length = (req_anchor + row + 1) / ratio;
    if (length < 0) length = 0;
    // Rotate the surplus tail across rank-local token rows.
    int begin = mode == 2 ? (rank + row) % static_cast<int>(args[19]) : 0;
    int stride = mode == 2 ? static_cast<int>(args[19]) : 1;
    int blocks = (length + Coarse - 1) / Coarse;
    if (args[16]) blocks = ::dsv41::load_device_i32(phase2_data<int32_t>(args, 6) + row * (Pool + 16) + Pool + 1);
#ifdef __DAV_CUBE__
    score_tiles(args, row, begin, blocks, stride);
#elif defined(__DAV_VEC__)
    select_tiles(args, row, length, begin, blocks, stride);
#endif
}
