// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#ifndef PREFILL_GATE_REPLAY
#error "Select the Prefill Gate workspace layout"
#endif
#ifndef FUSED_GATE_REPLAY_EXPERTS
#define FUSED_GATE_REPLAY_EXPERTS 384
#endif
#ifndef FUSED_GATE_TOPK
#define FUSED_GATE_TOPK 6
#endif

// The compilation unit selects one core type and one Split-K workspace layout.
#if defined(__DAV_CUBE__) && PREFILL_GATE_REPLAY

#include <cstdint>
#include <pto/pto-inst.hpp>
#include <intrinsic.h>
#include <tensor.h>

using namespace pto;

namespace {
constexpr int M = 96;
constexpr int TileK = 128;
constexpr int Hidden = 5120;
constexpr int Experts = FUSED_GATE_REPLAY_EXPERTS;
constexpr int N = Experts / 4;
constexpr int Slices = 8;
constexpr int PlaneK = Hidden / Slices;
constexpr int Chunks = PlaneK / TileK;
constexpr int Columns = Experts * Slices;
constexpr int ABytes = M * TileK * sizeof(bfloat16_t);
constexpr int BBytes = N * TileK * sizeof(bfloat16_t);
constexpr int AccBytes = M * N * sizeof(float);
static_assert(2 * ABytes + Chunks * BBytes <= 512 * 1024);
static_assert(2 * ABytes <= 64 * 1024);
static_assert(2 * BBytes <= 64 * 1024);
static_assert(2 * AccBytes <= 256 * 1024);

using A = Tile<TileType::Mat, bfloat16_t, M, TileK, BLayout::ColMajor,
               -1, TileK, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>;
using B = Tile<TileType::Mat, bfloat16_t, N, TileK, BLayout::ColMajor,
               N, TileK, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>;
using BT = Tile<TileType::Mat, bfloat16_t, TileK, N, BLayout::RowMajor,
                TileK, N, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>;
using Left = Tile<TileType::Left, bfloat16_t, M, TileK, BLayout::ColMajor,
                  -1, TileK, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>;
using Right = Tile<TileType::Right, bfloat16_t, TileK, N, BLayout::RowMajor,
                   TileK, N, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Normal>;
using Acc = Tile<TileType::Acc, float, M, N, BLayout::ColMajor,
                 -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Normal>;
using InStride = pto::Stride<1, 1, 1, Hidden, 1>;
using InAShape = Shape<1, 1, 1, -1, TileK>;
using InA = GlobalTensor<bfloat16_t, InAShape, InStride, Layout::ND>;
using InB = GlobalTensor<bfloat16_t, Shape<1, 1, 1, N, TileK>, InStride, Layout::ND>;
using OutShape = Shape<1, 1, 1, -1, N>;
using Out = GlobalTensor<float, OutShape, pto::Stride<1, 1, 1, Columns, 1>, Layout::ND>;

#define REPLAY_SLOT_FLAG(op, from, to, slot) \
    if constexpr (slot == 0) {              \
        op(from, to, EVENT_ID0);            \
    } else {                                \
        op(from, to, EVENT_ID1);             \
    }

template <int Slot, int KIndex, bool LoadWeight>
__aicore__ __attribute__((always_inline)) inline void Prefetch(
    __gm__ bfloat16_t* x, __gm__ bfloat16_t* weight, int rows)
{
    A left(rows);
    TASSIGN(left, static_cast<uint64_t>(Slot * ABytes));
    InA source(x, InAShape(1, 1, 1, rows, TileK));
    REPLAY_SLOT_FLAG(wait_flag, PIPE_MTE1, PIPE_MTE2, Slot)
    TLOAD(left, source);
    if constexpr (LoadWeight) {
        B right;
        TASSIGN(right, static_cast<uint64_t>(2 * ABytes + KIndex * BBytes));
        InB weights(weight);
        TLOAD<TLoadL2Hint::NormalLastVictim>(right, weights);
    }
    REPLAY_SLOT_FLAG(set_flag, PIPE_MTE2, PIPE_MTE1, Slot)
}

template <int Index, int WaveParity, int AccSlot, bool FirstWave>
__aicore__ __attribute__((always_inline)) inline void Step(
    Acc& acc, __gm__ bfloat16_t* x, __gm__ bfloat16_t* weight,
    int rows, __gm__ bfloat16_t* next_x, int next_rows)
{
    constexpr int Slot = (WaveParity * Chunks + Index) % 2;
    A lhs(rows);
    BT rhs;
    Left left(rows);
    Right right;
    TASSIGN(lhs, static_cast<uint64_t>(Slot * ABytes));
    TASSIGN(rhs, static_cast<uint64_t>(2 * ABytes + Index * BBytes));
    TASSIGN(left, static_cast<uint64_t>(Slot * ABytes));
    TASSIGN(right, static_cast<uint64_t>(Slot * BBytes));
    REPLAY_SLOT_FLAG(wait_flag, PIPE_MTE2, PIPE_MTE1, Slot)
    REPLAY_SLOT_FLAG(wait_flag, PIPE_M, PIPE_MTE1, Slot)
    TEXTRACT(left, lhs, static_cast<uint16_t>(0), static_cast<uint16_t>(0));
    TEXTRACT(right, rhs, static_cast<uint16_t>(0), static_cast<uint16_t>(0));
    REPLAY_SLOT_FLAG(set_flag, PIPE_MTE1, PIPE_MTE2, Slot)
    REPLAY_SLOT_FLAG(set_flag, PIPE_MTE1, PIPE_M, Slot)
    REPLAY_SLOT_FLAG(wait_flag, PIPE_MTE1, PIPE_M, Slot)
    if constexpr (Index == 0) {
        REPLAY_SLOT_FLAG(wait_flag, PIPE_FIX, PIPE_M, AccSlot)
        TMATMUL(acc, left, right);
    } else {
        TMATMUL_ACC(acc, acc, left, right);
    }
    REPLAY_SLOT_FLAG(set_flag, PIPE_M, PIPE_MTE1, Slot)

    if constexpr (Index + 2 < Chunks) {
        Prefetch<Slot, Index + 2, FirstWave>(x + (Index + 2) * TileK,
                                            weight + (Index + 2) * TileK, rows);
    } else if (next_rows > 0) {
        constexpr int NextK = (Index + 2 - Chunks) * TileK;
        Prefetch<Slot, 0, false>(next_x + NextK, weight, next_rows);
    }
}

template <int WaveParity, int AccSlot, bool FirstWave>
__aicore__ __attribute__((always_inline)) inline void Wave(
    __gm__ bfloat16_t* x, __gm__ bfloat16_t* weight, __gm__ float* partials,
    int rows, __gm__ bfloat16_t* next_x, int next_rows)
{
    Acc acc(rows, N);
    TASSIGN(acc, static_cast<uint64_t>(AccSlot * AccBytes));
    Step<0, WaveParity, AccSlot, FirstWave>(acc, x, weight, rows, next_x, next_rows);
    Step<1, WaveParity, AccSlot, FirstWave>(acc, x, weight, rows, next_x, next_rows);
    Step<2, WaveParity, AccSlot, FirstWave>(acc, x, weight, rows, next_x, next_rows);
    Step<3, WaveParity, AccSlot, FirstWave>(acc, x, weight, rows, next_x, next_rows);
    Step<4, WaveParity, AccSlot, FirstWave>(acc, x, weight, rows, next_x, next_rows);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    Out output(partials, OutShape(1, 1, 1, rows, N));
    TSTORE(output, acc);
    REPLAY_SLOT_FLAG(set_flag, PIPE_FIX, PIPE_M, AccSlot)
}

__aicore__ __attribute__((always_inline)) inline void Project(
    __gm__ bfloat16_t* x, __gm__ bfloat16_t* weight, __gm__ float* partials,
    int active, int plane_rows, int worker)
{
    const int waves = (active + M - 1) / M;
    if (waves == 0) {
        return;
    }
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    const int slice = worker % Slices;
    const int column = worker / Slices * N;
    const int k = slice * PlaneK;
    __gm__ bfloat16_t* w = weight + column * Hidden + k;
    const int first_rows = plane_rows < M ? plane_rows : M;
    Prefetch<0, 0, true>(x + k, w, first_rows);
    Prefetch<1, 1, true>(x + k + TileK, w + TileK, first_rows);
    for (int wave = 0; wave < waves; ++wave) {
        const int row = wave * M;
        const int rows = plane_rows - row < M ? plane_rows - row : M;
        const int next_row = row + M;
        const int next_rows = wave + 1 == waves ? 0 : (plane_rows - next_row < M ? plane_rows - next_row : M);
        auto wave_x = x + row * Hidden + k;
        auto next_x = next_rows > 0 ? x + next_row * Hidden + k : wave_x;
        auto output = partials + row * Columns + slice * Experts + column;
        if (wave == 0) {
            Wave<0, 0, true>(wave_x, w, output, rows, next_x, next_rows);
        } else if (wave % 2 == 0) {
            Wave<0, 0, false>(wave_x, w, output, rows, next_x, next_rows);
        } else {
            Wave<1, 0, false>(wave_x, w, output, rows, next_x, next_rows);
        }
        ffts_cross_core_sync(PIPE_FIX, getFFTSMsg(0, 10));
        wait_flag_dev(PIPE_FIX, 10);
        if (wave > 0) {
            wait_intra_block(PIPE_FIX, 5);
        }
        set_intra_block(PIPE_FIX, 4);
    }
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
}
#undef REPLAY_SLOT_FLAG
}

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
    set_atomic_none();
    set_ctrl(sbitset0(get_ctrl(), pto::MAD_MODE_BIT));
    auto x = reinterpret_cast<__gm__ Tensor*>(args[0]);
    auto w = reinterpret_cast<__gm__ Tensor*>(args[1]);
    auto partials = reinterpret_cast<__gm__ Tensor*>(args[3]);
    Project(reinterpret_cast<__gm__ bfloat16_t*>(x->buffer.addr) + x->start_offset,
            reinterpret_cast<__gm__ bfloat16_t*>(w->buffer.addr) + w->start_offset,
            reinterpret_cast<__gm__ float*>(partials->buffer.addr) + partials->start_offset,
            static_cast<int>(args[6]), partials->shapes[0], get_block_idx(args));
    pipe_barrier(PIPE_ALL);
}

#elif defined(__DAV_VEC__) && PREFILL_GATE_REPLAY
#include <cstdint>
#include <intrinsic.h>
#include "prefill_gate_route_math.hpp"
#include <tensor.h>

namespace deepseek_v41_prefill_gate_replay_aiv {
using namespace pto;
using namespace deepseek_v41_prefill_gate_math;

constexpr int Rows = 3;
constexpr int WaveRows = 96;
constexpr int PartialColumns = Slices * Experts;
constexpr int ScoreElements = Rows * Experts;
constexpr uint64_t ScoreBytes = ScoreElements * sizeof(float);
constexpr int Ready = 4;
constexpr int Credit = 5;

// Route bias uses the pair storage until Score consumes it. The raw and route
// output buffers have independent lifetimes across the MTE2 and MTE3 pipes.
constexpr uint64_t IdAddress = 0;
constexpr uint64_t RegisterStoreBytes = Lanes * sizeof(float);
constexpr uint64_t TokenBiasAddress = IdAddress + ScoreBytes;
constexpr uint64_t ScoreAddress = TokenBiasAddress + ScoreBytes;
constexpr uint64_t BiasedAddress = ScoreAddress + ScoreBytes;
constexpr uint64_t PairAddress = BiasedAddress + ScoreBytes;
constexpr uint64_t SharedBiasAddress = PairAddress + 2 * ScoreBytes;
constexpr uint64_t IndexAddress = SharedBiasAddress + ScoreBytes;
constexpr uint64_t PartialAddress = IndexAddress + RegisterStoreBytes;
constexpr uint64_t WeightAddress = PartialAddress + Rows * PartialColumns * sizeof(float);
constexpr uint64_t OneRowAddress = WeightAddress + RegisterStoreBytes;
static_assert(OneRowAddress + Experts * sizeof(float) <= 192 * 1024);

template <typename T, int R, int C>
using Global = GlobalTensor<T, Shape<1, 1, 1, R, C>, pto::Stride<1, 1, 1, -1, 1>, Layout::ND>;

template <typename T>
__aicore__ inline __gm__ T* TensorData(__gm__ Tensor* tensor)
{
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

__aicore__ inline int RowStride(__gm__ Tensor* tensor)
{
    return tensor->strides[0] ? tensor->strides[0] : tensor->shapes[1];
}

__aicore__ __attribute__((always_inline)) inline void Route(
    __gm__ float* bias, __gm__ float* partials,
    __gm__ int32_t* indices, __gm__ float* weights,
    int active, int plane_rows, int bias_rows, int worker, int bias_stride, int index_stride, int weight_stride)
{
    Vec<uint32_t, 1, Experts> range(1, Experts);
    Vec<uint32_t, Rows, Experts> expert_ids(Rows, Experts);
    TASSIGN(range, TokenBiasAddress);
    TASSIGN(expert_ids, IdAddress);
    TCI<decltype(range), uint32_t, 0>(range, 0);
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    TCOLEXPAND(expert_ids, range);

    ScoreTile<Rows> shared_bias(Rows, Experts);
    TASSIGN(shared_bias, SharedBiasAddress);
    if (bias_rows == 1) {
        Vec<float, 1, Experts> one_row(1, Experts);
        TASSIGN(one_row, OneRowAddress);
        Global<float, 1, Experts> input(
            bias, Shape<1, 1, 1, 1, Experts>(),
            pto::Stride<1, 1, 1, -1, 1>(1, 1, 1, Experts, 1));
        TLOAD(one_row, input);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        TCOLEXPAND(shared_bias, one_row);
    }

    PartialTile<Rows, true> raw(Rows, PartialColumns);
    ScoreTile<Rows> scores(Rows, Experts), biased(Rows, Experts);
    Vec<float, Rows, Experts, PadValue::Min> route_bias(Rows, Experts);
    PairTile<Rows> pairs(Rows, 2 * Experts);
    Vec<float, 1, 2 * ScoreElements> flat_pairs(1, 2 * ScoreElements);
    Vec<float, 1, ScoreElements> flat_biased(1, ScoreElements);
    Vec<uint32_t, 1, ScoreElements> flat_ids(1, ScoreElements);
    IndexTile<Rows> output_indices(Rows, Routes);
    WeightTile<Rows> output_weights(Rows, Routes);
    TASSIGN(raw, PartialAddress);
    TASSIGN(scores, ScoreAddress);
    TASSIGN(biased, BiasedAddress);
    TASSIGN(route_bias, PairAddress);
    TASSIGN(pairs, PairAddress);
    TASSIGN(flat_pairs, PairAddress);
    TASSIGN(flat_biased, BiasedAddress);
    TASSIGN(flat_ids, IdAddress);
    TASSIGN(output_indices, IndexAddress);
    TASSIGN(output_weights, WeightAddress);

    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    const int waves = (active + WaveRows - 1) / WaveRows;
    for (int wave = 0; wave < waves; ++wave) {
        wait_intra_block(PIPE_MTE2, Ready);
        if (wave + 1 < waves) {
            set_intra_block(PIPE_MTE2, Credit);
        }
        const int row = wave * WaveRows + worker * Rows;
        if (row >= active || row >= plane_rows) {
            continue;
        }
        const int physical_rows = plane_rows - row < Rows ? plane_rows - row : Rows;
        const int valid = active - row < physical_rows ? active - row : physical_rows;
        const auto partial_stride = pto::Stride<1, 1, 1, -1, 1>(1, 1, 1, PartialColumns, 1);
        auto partial_rows = partials + row * PartialColumns;
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        if (physical_rows == Rows) {
            Global<float, Rows, PartialColumns> input(
                partial_rows, Shape<1, 1, 1, Rows, PartialColumns>(), partial_stride);
            TLOAD(raw, input);
        } else {
            PartialTile<Rows, true> loaded(physical_rows, PartialColumns);
            TASSIGN(loaded, PartialAddress);
            Global<float, -1, PartialColumns> input(
                partial_rows, Shape<1, 1, 1, -1, PartialColumns>(1, 1, 1, physical_rows, PartialColumns),
                partial_stride);
            TLOAD(loaded, input);
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        if (bias_rows == 1) {
            TFILLPAD(route_bias, shared_bias);
        } else {
            const int remaining = bias_rows > row ? bias_rows - row : 0;
            const int bias_valid = remaining < Rows ? remaining : Rows;
            if (bias_valid > 0) {
                ScoreTile<Rows> loaded(bias_valid, Experts);
                Vec<float, Rows, Experts, PadValue::Min> padded(Rows, Experts);
                TASSIGN(loaded, TokenBiasAddress);
                TASSIGN(padded, TokenBiasAddress);
                Global<float, -1, Experts> input_bias(
                    bias + row * bias_stride,
                    Shape<1, 1, 1, -1, Experts>(1, 1, 1, bias_valid, Experts),
                    pto::Stride<1, 1, 1, -1, 1>(1, 1, 1, bias_stride, 1));
                TLOAD(loaded, input_bias);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
                TFILLPAD<pto::TFillPadMode::InPlace>(padded, loaded);
                TMOV(route_bias, padded);
            } else {
                TEXPANDS(route_bias, -__builtin_inff());
            }
        }
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        if (physical_rows < Rows) {
            PartialTile<Rows, true> loaded(physical_rows, PartialColumns);
            Vec<float, Rows, PartialColumns, PadValue::Zero> padded(Rows, PartialColumns);
            TASSIGN(loaded, PartialAddress);
            TASSIGN(padded, PartialAddress);
            TFILLPAD<pto::TFillPadMode::InPlace>(padded, loaded);
        }
        Score<Rows, true>(raw.data(), route_bias.data(), scores.data(), biased.data());
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);

        TSORT32(flat_pairs, flat_biased, flat_ids);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        output_indices.SetValidShape(valid, Routes);
        output_weights.SetValidShape(valid, Routes);
        Select<Rows>(pairs.data(), scores.data(), output_indices.data(), output_weights.data(), valid);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        const auto shape = Shape<1, 1, 1, -1, Routes>(1, 1, 1, valid, Routes);
        Global<int32_t, -1, Routes> out_i(
            indices + row * index_stride, shape,
            pto::Stride<1, 1, 1, -1, 1>(1, 1, 1, index_stride, 1));
        Global<float, -1, Routes> out_w(
            weights + row * weight_stride, shape,
            pto::Stride<1, 1, 1, -1, 1>(1, 1, 1, weight_stride, 1));
        TSTORE(out_i, output_indices);
        TSTORE(out_w, output_weights);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    }
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
}
} // namespace deepseek_v41_prefill_gate_replay_aiv

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
    using namespace deepseek_v41_prefill_gate_replay_aiv;
    set_atomic_none();
    set_mask_norm();
    set_vector_mask(-1, -1);
    set_ctrl(sbitset1(get_ctrl(), 60));
    auto bias = reinterpret_cast<__gm__ Tensor*>(args[2]);
    auto partials = reinterpret_cast<__gm__ Tensor*>(args[3]);
    auto indices = reinterpret_cast<__gm__ Tensor*>(args[4]);
    auto weights = reinterpret_cast<__gm__ Tensor*>(args[5]);
    Route(TensorData<float>(bias), TensorData<float>(partials), TensorData<int32_t>(indices),
          TensorData<float>(weights), static_cast<int>(args[6]), partials->shapes[0], bias->shapes[0],
          get_block_idx(args),
          RowStride(bias), RowStride(indices), RowStride(weights));
    pipe_barrier(PIPE_ALL);
}

#elif defined(__DAV_CUBE__) && !PREFILL_GATE_REPLAY
#include <cstdint>
#include <pto/pto-inst.hpp>
#include "intrinsic.h"
#include "tensor.h"

using namespace pto;
namespace deepseek_v41_prefill_gate_aic {
constexpr int TokenTile = 128;
constexpr int ExpertTile = 192;
constexpr int Hidden = 5120;
constexpr int Experts = 384;
constexpr int Slices = 8;
constexpr int SliceWidth = Hidden / Slices;
constexpr int LoadK = 128;
constexpr int MadK = 64;
constexpr int Chunks = SliceWidth / LoadK;
constexpr int TokenTilesPerWave = 2;
constexpr int ABytes = TokenTile * LoadK * sizeof(bfloat16_t);
constexpr int BBytes = ExpertTile * LoadK * sizeof(bfloat16_t);
constexpr int LeftBytes = TokenTile * MadK * sizeof(bfloat16_t);
constexpr int RightBytes = ExpertTile * MadK * sizeof(bfloat16_t);
constexpr int AccBytes = TokenTile * ExpertTile * sizeof(float);
static_assert(2 * ABytes + Chunks * BBytes <= 512 * 1024);
static_assert(2 * LeftBytes <= 64 * 1024);
static_assert(2 * RightBytes <= 64 * 1024);
static_assert(2 * AccBytes <= 256 * 1024);

using A = Tile<TileType::Mat, bfloat16_t, TokenTile, LoadK, BLayout::ColMajor,
               -1, LoadK, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>;
using B = Tile<TileType::Mat, bfloat16_t, ExpertTile, LoadK, BLayout::ColMajor,
               ExpertTile, LoadK, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>;
using BT = Tile<TileType::Mat, bfloat16_t, LoadK, ExpertTile, BLayout::RowMajor,
                LoadK, ExpertTile, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>;
using Left = Tile<TileType::Left, bfloat16_t, TokenTile, MadK, BLayout::ColMajor,
                  -1, MadK, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>;
using Right = Tile<TileType::Right, bfloat16_t, MadK, ExpertTile, BLayout::RowMajor,
                   MadK, ExpertTile, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Normal>;
using Acc = Tile<TileType::Acc, float, TokenTile, ExpertTile, BLayout::ColMajor,
                 -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Normal>;
struct InputStrides {
    int activation;
    int weight;
};

template <bool Dense>
using InStride = pto::Stride<1, 1, 1, Dense ? Hidden : -1, 1>;
using InAShape = Shape<1, 1, 1, -1, LoadK>;
template <bool Dense>
using InA = GlobalTensor<bfloat16_t, InAShape, InStride<Dense>, Layout::ND>;
using InBShape = Shape<1, 1, 1, ExpertTile, LoadK>;
template <bool Dense>
using InB = GlobalTensor<bfloat16_t, InBShape, InStride<Dense>, Layout::ND>;
using OutShape = Shape<1, 1, 1, -1, ExpertTile>;
using Out = GlobalTensor<float, OutShape, pto::Stride<1, 1, 1, Experts, 1>, Layout::ND>;

#define GATE_SLOT_EVENT(op, from, to, slot) \
    if constexpr (slot == 0) {              \
        op(from, to, EVENT_ID0);            \
    } else {                                \
        op(from, to, EVENT_ID1);            \
    }

template <bool Dense, int Slot, int WeightIndex, bool LoadWeight>
__aicore__ inline void prefetch(__gm__ bfloat16_t* x, __gm__ bfloat16_t* weight, int rows, InputStrides strides) {
    A left(rows);
    TASSIGN(left, static_cast<uint64_t>(Slot * ABytes));
    InA<Dense> left_src(x, InAShape(1, 1, 1, rows, LoadK),
                          InStride<Dense>(1, 1, 1, strides.activation, 1));
    GATE_SLOT_EVENT(wait_flag, PIPE_MTE1, PIPE_MTE2, Slot)
    TLOAD(left, left_src);
    if constexpr (LoadWeight) {
        B right;
        TASSIGN(right, static_cast<uint64_t>(2 * ABytes + WeightIndex * BBytes));
        InB<Dense> right_src(weight, InBShape(), InStride<Dense>(1, 1, 1, strides.weight, 1));
        TLOAD<TLoadL2Hint::NormalLastVictim>(right, right_src);
    }
    GATE_SLOT_EVENT(set_flag, PIPE_MTE2, PIPE_MTE1, Slot)
}

template <int Half, int Slot, int AccSlot, bool First>
__aicore__ inline void issue(Acc& acc, A& a, BT& b, int rows) {
    Left left(rows);
    Right right;
    TASSIGN(left, static_cast<uint64_t>(Half * LeftBytes));
    TASSIGN(right, static_cast<uint64_t>(Half * RightBytes));
    GATE_SLOT_EVENT(wait_flag, PIPE_M, PIPE_MTE1, Half)
    TEXTRACT(left, a, static_cast<uint16_t>(0), static_cast<uint16_t>(Half * MadK));
    TEXTRACT(right, b, static_cast<uint16_t>(Half * MadK), static_cast<uint16_t>(0));
    if constexpr (Half == 1) {
        GATE_SLOT_EVENT(set_flag, PIPE_MTE1, PIPE_MTE2, Slot)
    }
    GATE_SLOT_EVENT(set_flag, PIPE_MTE1, PIPE_M, Half)
    GATE_SLOT_EVENT(wait_flag, PIPE_MTE1, PIPE_M, Half)
    if constexpr (First) {
        GATE_SLOT_EVENT(wait_flag, PIPE_FIX, PIPE_M, AccSlot)
        TMATMUL(acc, left, right);
    } else {
        TMATMUL_ACC(acc, acc, left, right);
    }
    GATE_SLOT_EVENT(set_flag, PIPE_M, PIPE_MTE1, Half)
}

template <bool Dense, int Index, int WaveParity, int AccSlot, bool FirstWave>
__aicore__ inline void step(Acc& acc, __gm__ bfloat16_t* x, __gm__ bfloat16_t* weight,
                             int rows, __gm__ bfloat16_t* next_x, int next_rows, InputStrides strides) {
    constexpr int Slot = (WaveParity * Chunks + Index) % 2;
    A left(rows);
    BT right;
    TASSIGN(left, static_cast<uint64_t>(Slot * ABytes));
    TASSIGN(right, static_cast<uint64_t>(2 * ABytes + Index * BBytes));
    GATE_SLOT_EVENT(wait_flag, PIPE_MTE2, PIPE_MTE1, Slot)
    issue<0, Slot, AccSlot, Index == 0>(acc, left, right, rows);
    issue<1, Slot, AccSlot, false>(acc, left, right, rows);
    if constexpr (Index + 2 < Chunks) {
        prefetch<Dense, Slot, Index + 2, FirstWave>(x + (Index + 2) * LoadK, weight + (Index + 2) * LoadK, rows, strides);
    } else if (next_rows > 0) {
        constexpr int NextK = (Index + 2 - Chunks) * LoadK;
        prefetch<Dense, Slot, 0, false>(next_x + NextK, weight, next_rows, strides);
    }
}

template <bool Dense, int WaveParity, int AccSlot, bool FirstWave>
__aicore__ inline void wave(__gm__ bfloat16_t* x, __gm__ bfloat16_t* weight,
                             __gm__ float* partials, int rows,
                             __gm__ bfloat16_t* next_x, int next_rows, InputStrides strides) {
    Acc acc(rows, ExpertTile);
    TASSIGN(acc, static_cast<uint64_t>(AccSlot * AccBytes));
    step<Dense, 0, WaveParity, AccSlot, FirstWave>(acc, x, weight, rows, next_x, next_rows, strides);
    step<Dense, 1, WaveParity, AccSlot, FirstWave>(acc, x, weight, rows, next_x, next_rows, strides);
    step<Dense, 2, WaveParity, AccSlot, FirstWave>(acc, x, weight, rows, next_x, next_rows, strides);
    step<Dense, 3, WaveParity, AccSlot, FirstWave>(acc, x, weight, rows, next_x, next_rows, strides);
    step<Dense, 4, WaveParity, AccSlot, FirstWave>(acc, x, weight, rows, next_x, next_rows, strides);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    Out output(partials, OutShape(1, 1, 1, rows, ExpertTile));
    TSTORE(output, acc);
    GATE_SLOT_EVENT(set_flag, PIPE_FIX, PIPE_M, AccSlot)
}

template <bool Dense>
__aicore__ __attribute__((always_inline)) inline void project(__gm__ bfloat16_t* x, __gm__ bfloat16_t* weight,
                                __gm__ float* partials, int active, int input_rows, int plane_rows, int worker, InputStrides strides) {
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
    const int load_rows = input_rows < plane_rows ? input_rows : plane_rows;
    const int tiles = (active + TokenTile - 1) / TokenTile;
    const int waves = (tiles + TokenTilesPerWave - 1) / TokenTilesPerWave;
    const int panel = worker / (2 * Slices);
    const int column = (worker / Slices % 2) * ExpertTile;
    const int slice = worker % Slices;
    const int k = slice * SliceWidth;
    __gm__ bfloat16_t* w = weight + column * strides.weight + k;

    if (panel < tiles) {
        const int row = panel * TokenTile;
        const int rows = load_rows - row < TokenTile ? load_rows - row : TokenTile;
        prefetch<Dense, 0, 0, true>(x + row * strides.activation + k, w, rows, strides);
        prefetch<Dense, 1, 1, true>(x + row * strides.activation + k + LoadK, w + LoadK, rows, strides);
    }
    for (int index = 0; index < waves; ++index) {
        const int tile = index * TokenTilesPerWave + panel;
        if (tile < tiles) {
            const int row = tile * TokenTile;
            const int rows = load_rows - row < TokenTile ? load_rows - row : TokenTile;
            int next_rows = 0;
            __gm__ bfloat16_t* next_x = x;
            if (tile + TokenTilesPerWave < tiles) {
                const int next_row = row + TokenTilesPerWave * TokenTile;
                next_rows = load_rows - next_row < TokenTile ? load_rows - next_row : TokenTile;
                next_x = x + next_row * strides.activation + k;
            }
            __gm__ float* output = partials + (slice * plane_rows + row) * Experts + column;
            if (index == 0) {
                wave<Dense, 0, 0, true>(x + row * strides.activation + k, w, output, rows, next_x, next_rows, strides);
            } else if (index % 2 == 0) {
                wave<Dense, 0, 0, false>(x + row * strides.activation + k, w, output, rows, next_x, next_rows, strides);
            } else {
                wave<Dense, 1, 1, false>(x + row * strides.activation + k, w, output, rows, next_x, next_rows, strides);
            }
        }
        ffts_cross_core_sync(PIPE_FIX, getFFTSMsg(0, 10));
        wait_flag_dev(PIPE_FIX, 10);
        if (index > 0) {
            wait_intra_block(PIPE_FIX, 5);
        }
        set_intra_block(PIPE_FIX, 4);
    }
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
}

#undef GATE_SLOT_EVENT
} // namespace deepseek_v41_prefill_gate_aic

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
    using namespace deepseek_v41_prefill_gate_aic;
    set_atomic_none();
    set_ctrl(sbitset0(get_ctrl(), pto::MAD_MODE_BIT));
    auto activation = reinterpret_cast<__gm__ Tensor*>(args[0]);
    auto weight = reinterpret_cast<__gm__ Tensor*>(args[1]);
    auto partials = reinterpret_cast<__gm__ Tensor*>(args[3]);
    auto x = reinterpret_cast<__gm__ bfloat16_t*>(activation->buffer.addr) + activation->start_offset;
    auto w = reinterpret_cast<__gm__ bfloat16_t*>(weight->buffer.addr) + weight->start_offset;
    auto y = reinterpret_cast<__gm__ float*>(partials->buffer.addr) + partials->start_offset;
    const int active = static_cast<int>(args[6]);
    const int input_rows = activation->shapes[0];
    const int plane_rows = partials->shapes[0] / Slices;
    const int worker = get_block_idx(args);
    const int activation_stride = activation->strides[0] ? activation->strides[0] : activation->shapes[1];
    const int weight_stride = weight->strides[0] ? weight->strides[0] : weight->shapes[1];
    if (activation_stride == Hidden && weight_stride == Hidden) {
        project<true>(x, w, y, active, input_rows, plane_rows, worker, {Hidden, Hidden});
    } else {
        project<false>(x, w, y, active, input_rows, plane_rows, worker, {activation_stride, weight_stride});
    }
    pipe_barrier(PIPE_ALL);
}

#elif defined(__DAV_VEC__) && !PREFILL_GATE_REPLAY
#include <cstdint>
#include <pto/pto-inst.hpp>
#include "prefill_gate_route_math.hpp"
#include <tensor.h>
#include <intrinsic.h>

namespace deepseek_v41_prefill_gate_aiv {
using namespace pto;

constexpr int Experts = 384;
constexpr int Slices = 8;
constexpr int Rows = 8;
constexpr int Routes = 6;
constexpr int RoutePitch = 8;
constexpr int WaveRows = 256;
constexpr int Lanes = 64;
constexpr int ScoreElements = Rows * Experts;
constexpr float RouteScale = 1.5f;

// UB lifetimes match the strided workspace used by the mid Prefill Gate.
constexpr uint64_t IdAddress = 0;
constexpr uint64_t TokenBiasAddress = 12288;
constexpr uint64_t ScoreAddress = 24576;
constexpr uint64_t BiasedAddress = 36864;
constexpr uint64_t PairAddress = 49152;
constexpr uint64_t SharedBiasAddress = 73728;
constexpr uint64_t PartialAddress = 86016;
constexpr uint64_t IndexAddress = 184320;
constexpr uint64_t WeightAddress = 184576;
constexpr uint64_t OneRowAddress = 184832;
static_assert(PartialAddress + sizeof(float) * Slices * ScoreElements == IndexAddress);
static_assert(OneRowAddress + sizeof(float) * Experts <= 192 * 1024);

template <typename T, int R, int C, PadValue Pad = PadValue::Null>
using Vec = Tile<TileType::Vec, T, R, C, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, Pad>;

template <typename T, int R, int C>
using Global = GlobalTensor<T, Shape<1, 1, 1, R, C>, pto::Stride<1, 1, 1, -1, 1>, Layout::ND>;

template <typename T>
__aicore__ inline __gm__ T* TensorData(__gm__ Tensor* tensor)
{
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

using PartialTile = Vec<float, Slices, ScoreElements>;
using ScoreTile = Vec<float, Rows, Experts>;
using PairTile = Vec<float, Rows, 2 * Experts>;
using IndexTile = Vec<int32_t, Rows, RoutePitch>;
using WeightTile = Vec<float, Rows, RoutePitch>;

__aicore__ __attribute__((always_inline)) inline void Route(
    __gm__ float* bias, __gm__ float* partials,
    __gm__ int32_t* indices, __gm__ float* weights,
    int active, int bias_rows, int plane_rows, int worker,
    int bias_stride, int index_stride, int weight_stride)
{
    Vec<uint32_t, 1, Experts> range(1, Experts);
    Vec<uint32_t, Rows, Experts> expert_ids(Rows, Experts);
    TASSIGN(range, TokenBiasAddress);
    TASSIGN(expert_ids, IdAddress);
    TCI<decltype(range), uint32_t, 0>(range, 0);
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    TCOLEXPAND(expert_ids, range);

    ScoreTile shared_bias(Rows, Experts);
    TASSIGN(shared_bias, SharedBiasAddress);
    if (bias_rows == 1) {
        Vec<float, 1, Experts> one_row(1, Experts);
        TASSIGN(one_row, OneRowAddress);
        Global<float, 1, Experts> input(bias, Shape<1, 1, 1, 1, Experts>(), pto::Stride<1, 1, 1, -1, 1>(1, 1, 1, Experts, 1));
        TLOAD(one_row, input);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        TCOLEXPAND(shared_bias, one_row);
    }
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);

    PartialTile raw(Slices, ScoreElements);
    TASSIGN(raw, PartialAddress);
    ScoreTile scores(Rows, Experts), biased(Rows, Experts), token_bias(Rows, Experts);
    TASSIGN(scores, ScoreAddress);
    TASSIGN(biased, BiasedAddress);
    TASSIGN(token_bias, TokenBiasAddress);
    PairTile pairs(Rows, 2 * Experts);
    Vec<float, 1, 2 * ScoreElements> flat_pairs(1, 2 * ScoreElements);
    Vec<float, 1, ScoreElements> flat_biased(1, ScoreElements);
    Vec<uint32_t, 1, ScoreElements> flat_ids(1, ScoreElements);
    TASSIGN(pairs, PairAddress);
    TASSIGN(flat_pairs, PairAddress);
    TASSIGN(flat_biased, BiasedAddress);
    TASSIGN(flat_ids, IdAddress);
    IndexTile output_indices(Rows, Routes);
    WeightTile output_weights(Rows, Routes);
    TASSIGN(output_indices, IndexAddress);
    TASSIGN(output_weights, WeightAddress);
    const int waves = (active + WaveRows - 1) / WaveRows;
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    for (int wave = 0; wave < waves; ++wave) {
        wait_intra_block(PIPE_MTE2, 4);
        if (wave + 1 < waves) {
            set_intra_block(PIPE_MTE2, 5);
        }
        const int row = wave * WaveRows + worker * Rows;
        if (row >= active) {
            continue;
        }
        const int valid = active - row < Rows ? active - row : Rows;
        Global<float, Slices, ScoreElements> source(
            partials + row * Experts,
            Shape<1, 1, 1, Slices, ScoreElements>(),
            pto::Stride<1, 1, 1, -1, 1>(1, 1, 1, plane_rows * Experts, 1));
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        TLOAD(raw, source);
        if (bias_rows != 1) {
            const int remaining = bias_rows > row ? bias_rows - row : 0;
            const int bias_valid = remaining < Rows ? remaining : Rows;
            if (bias_valid > 0) {
                ScoreTile bias_view(bias_valid, Experts);
                TASSIGN(bias_view, TokenBiasAddress);
                Global<float, -1, Experts> bias_source(
                    bias + row * bias_stride,
                    Shape<1, 1, 1, -1, Experts>(1, 1, 1, bias_valid, Experts),
                    pto::Stride<1, 1, 1, -1, 1>(1, 1, 1, bias_stride, 1));
                TLOAD(bias_view, bias_source);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                if (bias_valid < Rows) {
                    Vec<float, Rows, Experts, PadValue::Min> padded(Rows, Experts);
                    TASSIGN(padded, TokenBiasAddress);
                    TFILLPAD<pto::TFillPadMode::InPlace>(padded, bias_view);
                }
            } else {
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                TEXPANDS(token_bias, __builtin_inff() * -1.0f);
            }
            deepseek_v41_prefill_gate_math::Score<Rows, false>(raw.data(), token_bias.data(), scores.data(), biased.data());
        } else {
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            deepseek_v41_prefill_gate_math::Score<Rows, false>(raw.data(), shared_bias.data(), scores.data(), biased.data());
        }
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        TSORT32(flat_pairs, flat_biased, flat_ids);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        output_indices.SetValidShape(valid, Routes);
        output_weights.SetValidShape(valid, Routes);
        deepseek_v41_prefill_gate_math::Select<Rows>(pairs.data(), scores.data(), output_indices.data(), output_weights.data(), valid);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        const auto destination_shape = Shape<1, 1, 1, -1, Routes>(1, 1, 1, valid, Routes);
        Global<int32_t, -1, Routes> out_i(
            indices + row * index_stride, destination_shape,
            pto::Stride<1, 1, 1, -1, 1>(1, 1, 1, index_stride, 1));
        Global<float, -1, Routes> out_w(
            weights + row * weight_stride, destination_shape,
            pto::Stride<1, 1, 1, -1, 1>(1, 1, 1, weight_stride, 1));
        TSTORE(out_i, output_indices);
        TSTORE(out_w, output_weights);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    }
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
}
} // namespace deepseek_v41_prefill_gate_aiv

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
    using namespace deepseek_v41_prefill_gate_aiv;
    set_atomic_none();
    set_mask_norm();
    set_vector_mask(-1, -1);
    set_ctrl(sbitset1(get_ctrl(), 60));
    auto bias = reinterpret_cast<__gm__ Tensor*>(args[2]);
    auto partials = reinterpret_cast<__gm__ Tensor*>(args[3]);
    auto indices = reinterpret_cast<__gm__ Tensor*>(args[4]);
    auto weights = reinterpret_cast<__gm__ Tensor*>(args[5]);
    auto bias_data = TensorData<float>(bias);
    auto partial_data = TensorData<float>(partials);
    auto index_data = TensorData<int32_t>(indices);
    auto weight_data = TensorData<float>(weights);
    const int active = static_cast<int>(args[6]);
    const int bias_rows = bias->shapes[0];
    const int plane_rows = partials->shapes[0] / Slices;
    const int worker = get_block_idx(args);
    const int bias_stride = bias->strides[0] ? bias->strides[0] : bias->shapes[1];
    const int index_stride = indices->strides[0] ? indices->strides[0] : indices->shapes[1];
    const int weight_stride = weights->strides[0] ? weights->strides[0] : weights->shapes[1];
    Route(bias_data, partial_data, index_data, weight_data,
          active, bias_rows, plane_rows, worker, bias_stride, index_stride, weight_stride);
    pipe_barrier(PIPE_ALL);
}

#endif
