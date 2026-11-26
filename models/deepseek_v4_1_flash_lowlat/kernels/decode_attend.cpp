// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include <pto/pto-inst.hpp>
#include "phase2_codec.hpp"

using namespace pto;
using namespace dsv41;

namespace {
using B = bfloat16_t;
constexpr int Heads = 16;
constexpr int Keys = 32;
constexpr int Dim = 512;
constexpr int ValueTile = 128;
constexpr int StatWidth = 16;
constexpr int WindowRows = 133;
constexpr int Window = 128;
constexpr int PackedStride = 544;
constexpr float SoftmaxScale = 0.0441941738f;
constexpr int KeyBase = 0;
constexpr int QueryBase = Keys * Dim * sizeof(B);
constexpr int ProbBase = QueryBase + Heads * Dim * sizeof(B);
constexpr int KeyReady = 0;
constexpr int ScoreReady = 2;
constexpr int ProbReady = 4;
constexpr int GatherFree = 6;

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

enum class Format : int { Window = 0, Draft = 1, Compressed = 2, Union = 3 };

__aicore__ inline bool has_keys(__gm__ int64_t* args, int token, int part, Format format)
{
    auto* slots = phase2_data<int32_t>(args, 2);
    auto* keys = phase2_data<int32_t>(args, 3);
    auto* positions = phase2_data<int32_t>(args, 4);
    const int capacity = args[14];
    const bool window = format == Format::Draft || format == Format::Window;
    const int position = format == Format::Window ? positions[token] : 0;
    const int first = part * Keys;
    if (!window) slots += token * args[13] * Keys;
    for (int key = first; key < first + Keys; ++key) {
        if (window && key >= WindowRows) return false;
        int slot = slots[key];
        if (slot < 0 || slot >= capacity) continue;
        if (format != Format::Window || (keys[key] <= position && keys[key] > position - Window)) return true;
    }
    return false;
}

#ifdef __DAV_VEC__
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
        MaskReg one = pset_b32(PAT_VL1);
        RegTensor<int32_t> ids;
        RegTensor<float> zero, invalid;
        vlds(ids, mask, 0, NORM);
        MaskReg visible;
        vcmps_ge(visible, ids, 0, lanes);
        vdup(zero, 0.0f, lanes, MODE_ZEROING);
        vdup(invalid, -1e30f, lanes, MODE_ZEROING);
        for (uint16_t head = 0; head < Heads; ++head) {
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
            vsts(max, stat, head * StatWidth, ONEPT_B32, one);
            vsts(sum, stat, head * StatWidth + 1, ONEPT_B32, one);
            vcvt(bf, x, lanes, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(bf, prob, head * Keys, PK_B32, lanes);
        }
    }
}

template <int Bytes>
__aicore__ inline void load_record(__gm__ uint8_t* src, int i)
{
    Tile<TileType::Vec, uint8_t, 1, Bytes> row;
    TASSIGN(row, 4096 + i * PackedStride);
    GM<uint8_t, 1, Bytes> gm(src);
    TLOAD(row, gm);
}

__aicore__ inline void vector_attention(__gm__ int64_t* args, int token, int part, int out_row, Format format)
{
    auto* cache = phase2_data<uint8_t>(args, 1);
    auto* slots = phase2_data<int32_t>(args, 2);
    auto* keys = phase2_data<int32_t>(args, 3);
    auto* positions = phase2_data<int32_t>(args, 4);
    auto* union_cache = phase2_data<B>(args, 5);
    auto* remap = phase2_data<int32_t>(args, 6);
    auto* count = phase2_data<int32_t>(args, 7);
    auto* statistics = phase2_data<float>(args, 9) + out_row * StatWidth;
    const bool live = has_keys(args, token, part, format);
    if (!live) {
        Stat empty;
        TASSIGN(empty, 0);
        TEXPANDS(empty, 0.0f);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        GM<float, Heads, StatWidth> gm(statistics);
        TSTORE(gm, empty);
        set_intra_block(PIPE_MTE3, KeyReady);
        pipe_barrier(PIPE_ALL);
        return;
    }
    statistics[2] = 1.0f;
    dcci(statistics, SINGLE_CACHE_LINE);
    dsb(DSB_DDR);
    const int capacity = args[14];
    const bool compressed = format == Format::Compressed || format == Format::Union;
    const bool reused = format == Format::Union && count[0] >= 0;
    int position = format == Format::Window ? positions[token] : 0;
    Packed packed;
    Decoded decoded;
    NZ key_nz;
    Mask valid;
    Score scores;
    Prob prob;
    ProbNZ prob_nz;
    Stat stat;
    using KeyMat = Mat<Keys, Dim>;
    using ProbMat = Mat<Heads, Keys>;
    KeyMat key_mat;
    ProbMat prob_mat;
    TASSIGN(scores, 0);
    TASSIGN(valid, 2048);
    TASSIGN(packed, 4096);
    TASSIGN(decoded, 21504);
    TASSIGN(key_nz, 54272);
    TASSIGN(prob, 90112);
    TASSIGN(prob_nz, 91136);
    TASSIGN(stat, 92672);
    TASSIGN(key_mat, KeyBase);
    TASSIGN(prob_mat, ProbBase);

    for (int i = 0; i < Keys; ++i) {
        const int key = part * Keys + i;
        const int index = compressed ? token * args[13] * Keys + key : key;
        int slot = slots[index];
        if (!compressed && key >= WindowRows) slot = -1;
        if (format == Format::Window && (keys[key] > position || keys[key] <= position - Window)) slot = -1;
        if (slot >= capacity) slot = -1;
        valid.SetValue(i, slot);
        if (reused) {
            Tile<TileType::Vec, B, 1, Dim> row;
            TASSIGN(row, 21504 + i * Dim * sizeof(B));
            if (slot >= 0) {
                GM<B, 1, Dim> gm(union_cache + remap[index] * Dim);
                TLOAD(row, gm);
            } else {
                TEXPANDS(row, static_cast<B>(0));
            }
        } else if (compressed) {
            load_record<320>(cache + (slot < 0 ? 0 : slot) * 320, i);
        } else {
            load_record<544>(cache + (slot < 0 ? 0 : slot) * 544, i);
        }
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (!reused) {
        if (compressed) unpack<true>(decoded.data(), packed.data(), valid.data());
        else unpack<false>(decoded.data(), packed.data(), valid.data());
    }
    TMOV(key_nz, decoded);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    TINSERT(key_mat, key_nz, 0, 0);
    set_intra_block(PIPE_MTE3, KeyReady);
    wait_intra_block(PIPE_V, ScoreReady);
    softmax(scores.data(), valid.data(), prob.data(), stat.data());
    TMOV(prob_nz, prob);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    TINSERT(prob_mat, prob_nz, 0, 0);
    set_intra_block(PIPE_MTE3, ProbReady);
    GM<float, Heads, StatWidth> stat_mem(statistics);
    TSTORE(stat_mem, stat);
    wait_intra_block(PIPE_MTE3, GatherFree);
    pipe_barrier(PIPE_ALL);
}
#endif

#ifdef __DAV_CUBE__
__aicore__ inline void cube_attention(__gm__ int64_t* args, int token, int head, int out_row)
{
    auto* statistics = phase2_data<float>(args, 9) + out_row * StatWidth;
    wait_intra_block(PIPE_S, KeyReady);
    dcci(statistics, SINGLE_CACHE_LINE);
    if (statistics[2] == 0.0f) return;
    int heads = args[11];
    auto* query = phase2_data<B>(args, 0) + (token * heads + head) * Dim;
    auto* result = phase2_data<float>(args, 8) + out_row * Dim;
    Mat<Heads, Dim> q;
    TASSIGN(q, QueryBase);
    GM<B, Heads, Dim> query_mem(query);
    TLOAD(q, query_mem);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    TileLeft<B, Heads, Dim> left;
    TASSIGN(left, 0);
    TMOV(left, q);
    using TransposedKey = Tile<TileType::Mat, B, Dim, Keys, BLayout::RowMajor, Dim, Keys, SLayout::ColMajor>;
    TransposedKey key;
    TileRight<B, Dim, Keys> right;
    TASSIGN(key, KeyBase);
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
    TMOV<STPhase::Final, Score, TileAcc<float, Heads, Keys>, AccToVecMode::SingleModeVec0>(scores, dot);
    set_intra_block(PIPE_FIX, ScoreReady);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    wait_intra_block(PIPE_MTE1, ProbReady);
    Mat<Heads, Keys> p;
    TileLeft<B, Heads, Keys> prob;
    Mat<Keys, Dim> v;
    TileRight<B, Keys, ValueTile> value;
    TileAcc<float, Heads, ValueTile> weighted;
    TASSIGN(p, ProbBase);
    TASSIGN(prob, 0);
    TASSIGN(v, KeyBase);
    TASSIGN(value, 0);
    TASSIGN(weighted, 0);
    TMOV(prob, p);
    for (int col = 0; col < Dim; col += ValueTile) {
        TEXTRACT(value, v, 0, col);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
        TMATMUL<AccPhase::Final>(weighted, prob, value);
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        using GlobalValue = GlobalTensor<float, TileShape2D<float, Heads, ValueTile>,
                                         BaseShape2D<float, Heads, Dim>>;
        GlobalValue out(result + col);
        TSTORE<STPhase::Final>(out, weighted);
        pipe_barrier(PIPE_ALL);
    }
    set_intra_block(PIPE_MTE1, GatherFree);
}
#endif
}  // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
    int rows = args[10], padded = args[12], parts = args[13];
    auto format = static_cast<Format>(args[15]);
    int panels = padded / Heads;
    for (int job = get_block_idx(args); job < rows * parts * panels; job += get_block_num(args)) {
        int token = job / (parts * panels);
        int part = job / panels % parts;
        int head = job % panels * Heads;
#ifdef __DAV_CUBE__
        cube_attention(args, token, head, job * Heads);
#elif defined(__DAV_VEC__)
        vector_attention(args, token, part, job * Heads, format);
#endif
    }
}
