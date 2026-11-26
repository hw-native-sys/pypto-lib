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
constexpr int Top = 512;
constexpr int Pool = 2048;
constexpr int Scratch = TokenTile * 68;
constexpr int Received = 0;
constexpr int DataReady = 4;
constexpr int ScoresReady = 5;

template <typename T, int R, int C, Layout L = Layout::ND>
using GM = GlobalTensor<T, TileShape2D<T, R, C, L>, BaseShape2D<T, R, C, L>, L>;
using ResultTile = Tile<TileType::Vec, bfloat16_t, Heads, TokenTile>;
using ScoreTile = Tile<TileType::Vec, bfloat16_t, 1, TokenTile>;
using WeightTile = Tile<TileType::Vec, float, 1, Heads>;

#ifdef __DAV_CUBE__
__aicore__ inline void score_tiles(__gm__ int64_t* args, int row, int first, int last, int stride)
{
    auto* payload = phase2_data<F4>(args, 0) + row * Heads * Dim / 2;
    auto* qscale = phase2_data<S>(args, 1) + row * Heads * 4;
    auto* stage = phase2_data<uint8_t>(args, 7) + row * Scratch;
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
    Tile<TileType::Mat, F4, Dim, TokenTile, BLayout::RowMajor, Dim, TokenTile, SLayout::ColMajor> k;
    Tile<TileType::Mat, S, 4, TokenTile, BLayout::ColMajor, 4, TokenTile, SLayout::ColMajor, 32> ks;
    TileRight<F4, Dim, TokenTile> right;
    TileRightScale<S, 4, TokenTile> right_scale;
    TileAcc<float, Heads, TokenTile> dot;
    ResultTile result;
    TASSIGN(k, 16384);
    TASSIGN(ks, 32768);
    TASSIGN(right, 0);
    TASSIGN(right_scale, GetScaleAddr(right.data()));
    TASSIGN(dot, 0);
    TASSIGN(result, Received);
    for (int block = first; block < last; block += stride) {
        wait_intra_block(PIPE_MTE2, DataReady);
        GM<F4, Dim, TokenTile, Layout::DN> payload_mem(reinterpret_cast<__gm__ F4*>(stage));
        GM<S, 4, TokenTile, Layout::MX_B_DN> scale_mem(reinterpret_cast<__gm__ S*>(stage + TokenTile * 64));
        TLOAD(k, payload_mem);
        TLOAD(ks, scale_mem);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
        TMOV(right, k);
        TMOV(right_scale, ks);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
        TMATMUL_MX<AccPhase::Final>(dot, left, left_scale, right, right_scale);
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
        TMOV<STPhase::Final, ResultTile, TileAcc<float, Heads, TokenTile>, AccToVecMode::SingleModeVec0,
             ReluPreMode::NormalRelu>(result, dot);
        set_intra_block(PIPE_FIX, ScoresReady);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
    }
}
#endif

#ifdef __DAV_VEC__
__tf__ __aicore__ inline void weight_scores(
    ResultTile::TileDType __in__ dots, WeightTile::TileDType __in__ weights, ScoreTile::TileDType __out__ result)
{
    auto* score = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(dots);
    auto* weight = (__ubuf__ float*)__cce_get_tile_ptr(weights);
    auto* output = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(result);
    __VEC_SCOPE__ {
        MaskReg keys = pset_b32(PAT_VL16);
        RegTensor<float> total;
        RegTensor<bfloat16_t> rounded;
        vdup(total, 0.0f, keys, MODE_ZEROING);
        for (uint16_t head = 0; head < Heads; ++head) {
            RegTensor<bfloat16_t> raw;
            RegTensor<float> dot, factor;
            vlds(raw, score, head * TokenTile, UNPK_B16);
            vcvt(dot, raw, keys, PART_EVEN);
            vlds(factor, weight, head, BRC_B32);
            vmul(dot, dot, factor, keys, MODE_ZEROING);
            vadd(total, total, dot, keys, MODE_ZEROING);
            vcvt(rounded, total, keys, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(total, rounded, keys, PART_EVEN);
        }
        vsts(rounded, output, 0, PK_B32, keys);
    }
}

__aicore__ inline void select_tiles(__gm__ int64_t* args, int row, int length, int first, int last, int stride)
{
    auto* weights = phase2_data<float>(args, 2) + row * Heads;
    auto* keys = phase2_data<uint8_t>(args, 3);
    auto* pages = phase2_data<int32_t>(args, 4);
    auto* state = phase2_data<int32_t>(args, 5);
    auto* plan = phase2_data<int32_t>(args, 6) + row * (Pool + 16);
    auto* stage = phase2_data<uint8_t>(args, 7) + row * Scratch;
    auto* top = phase2_data<IndexPair>(args, 8) + row * Top;
    auto* pool = phase2_data<IndexPair>(args, 9) + row * Pool;
    int page_rows = args[11], pages_count = args[12], history = args[13], ratio = args[14];
    bool reindex = args[16], coarse = args[17];
    const int blocks = (last - first + stride - 1) / stride;
    const bool keep_all_keys = blocks <= Top / Coarse;
    const bool keep_all_blocks = blocks <= Pool;
    int top_count = 0, pool_count = 0;
    ResultTile dots;
    WeightTile factors;
    ScoreTile totals;
    Tile<TileType::Vec, uint16_t, 1, TokenTile> bits;
    TASSIGN(dots, Received);
    TASSIGN(factors, Heads * TokenTile * sizeof(bfloat16_t));
    TASSIGN(totals, Heads * (TokenTile * sizeof(bfloat16_t) + sizeof(float)));
    TASSIGN(bits, Heads * (TokenTile * sizeof(bfloat16_t) + sizeof(float)));
    for (int head = 0; head < Heads; ++head) {
        float projected = bf16_value(bf16_bits(weights[head]));
        factors.SetValue(head, bf16_value(bf16_bits(projected * 0.015625f)));
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    int anchor = state[0];
    for (int block = first; block < last; block += stride) {
        int logical_block = reindex && plan[Pool] == 0 ? plan[block] : block;
        int logical[Coarse];
        for (int key = 0; key < TokenTile; ++key) {
            int slot = -1;
            if (key < Coarse) {
                int id = logical_block * Coarse + key;
                if (logical_block >= 0 && id < length) {
                    slot = physical_key(id, anchor, ratio, row, page_rows, pages, pages_count, history);
                }
                logical[key] = slot < 0 ? -1 : id;
            }
            auto* source = reinterpret_cast<__gm__ uint32_t*>(keys + (slot < 0 ? 0 : slot) * 68);
            auto* dest = reinterpret_cast<__gm__ uint32_t*>(stage);
            for (int i = 0; i < 16; ++i) dest[key * 16 + i] = slot < 0 ? 0 : source[i];
            dest[TokenTile * 16 + key] = slot < 0 ? 0x7f7f7f7f : source[16];
        }
        flush_row(stage, Scratch);
        set_intra_block(PIPE_S, DataReady);
        wait_intra_block(PIPE_S, ScoresReady);
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        weight_scores(dots.data(), factors.data(), totals.data());
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        uint16_t block_score = 0xff80;
        for (int key = 0; key < Coarse; ++key) {
            if (logical[key] < 0) continue;
            uint16_t total = bits.GetValue(key);
            if ((total & 0x7fffu) > 0x7f80u || total == 0xff80u) continue;
            const IndexPair candidate{logical[key], total};
            if (keep_all_keys) write_pair(top, top_count++, candidate);
            else add_pair(top, Top, top_count, candidate);
            if (bf16_value(total) > bf16_value(block_score)) block_score = total;
        }
        if (coarse) {
            bool newest = logical_block == (length - 1) / Coarse;
            if (newest || block_score != 0xff80) {
                if (block_score == 0x7f80) block_score = 0x7f7f;
                const IndexPair candidate{logical_block, newest ? 0x7f80 : block_score};
                if (keep_all_blocks) write_pair(pool, pool_count++, candidate);
                else add_pair(pool, Pool, pool_count, candidate);
            }
        }
    }
    finish_pairs(top, Top, top_count);
    if (coarse) finish_pairs(pool, Pool, pool_count);
}
#endif
}  // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
    auto* request = phase2_data<int32_t>(args, 5);
    int rank = args[10];
    int ratio = args[14], mode = args[15];
    int row = get_block_idx(args);
    if (row >= request[1] || (mode == 1 && row % static_cast<int>(args[19]) != rank)) {
#ifdef __DAV_VEC__
        finish_pairs(phase2_data<IndexPair>(args, 8) + row * Top, Top, 0);
        if (args[17]) finish_pairs(phase2_data<IndexPair>(args, 9) + row * Pool, Pool, 0);
#endif
        return;
    }
    int length = (request[0] + row + 1) / ratio;
    if (length < 0) length = 0;
    int begin = mode == 2 ? rank : 0;
    int stride = mode == 2 ? static_cast<int>(args[19]) : 1;
    int blocks = (length + Coarse - 1) / Coarse;
    if (args[16]) blocks = phase2_data<int32_t>(args, 6)[row * (Pool + 16) + Pool + 1];
#ifdef __DAV_CUBE__
    score_tiles(args, row, begin, blocks, stride);
#elif defined(__DAV_VEC__)
    select_tiles(args, row, length, begin, blocks, stride);
#endif
}
