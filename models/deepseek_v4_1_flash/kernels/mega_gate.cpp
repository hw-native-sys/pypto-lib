/*
Adapted from DeepGEMM-Ascend mega_gate (fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7).

MIT License

Copyright (c) 2026 DeepSeek

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

// Private to the full-chunk Prefill HC and Gate fusion in mhc.cpp.

#include <cstdint>
#include <intrinsic.h>
#include <tensor.h>

namespace deepseek_v41_gate {
template <typename T>
__aicore__ inline __gm__ T* TensorData(__gm__ Tensor* tensor)
{
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}
} // namespace deepseek_v41_gate

#if defined(__DAV_VEC__)
namespace deepseek_v41_gate_math {
constexpr float RouteScale = 1.5f;

// Evaluate the Gate polynomial in Horner form.
__simd_callee__ inline vector_f32 SqrtSoftplus(vector_f32 logits, vector_f32 zero, vector_f32 one, vector_bool all)
{
    vector_f32 a, t, p, negative, positive, result;
    vector_bool is_positive;
    vcmp_gt(is_positive, logits, zero, all);
    vabs(a, logits, all, MODE_ZEROING);
    vmuls(a, a, -0.5f, all, MODE_ZEROING);
    vexp(a, a, all, MODE_ZEROING);
    vmul(t, a, a, all, MODE_ZEROING);
    vsub(t, one, t, all, MODE_ZEROING);

    constexpr float Coefficients[]{
        -0.0004226923920214176f, -8.536428504157811e-05f, 0.002192076062783599f,
        0.000292900949716568f, 0.004986039828509092f, 0.011144610121846199f,
        0.03287079185247421f, 0.11599518358707428f, 0.8325546383857727f};
    vdup(p, 0.000471802573883906f, all, MODE_ZEROING);
#pragma unroll
    for (const float c : Coefficients) {
        vector_f32 coefficient;
        vdup(coefficient, c, all, MODE_ZEROING);
        vmadd(p, t, coefficient, all, MODE_ZEROING);
    }

    vmul(negative, a, p, all, MODE_ZEROING);
    vmax(positive, logits, zero, all, MODE_ZEROING);
    vmula(positive, negative, negative, all, MODE_ZEROING);
    vsqrt(positive, positive, all, MODE_ZEROING);
    vsel(result, positive, negative, is_positive);
    return result;
}
} // namespace deepseek_v41_gate_math
#endif

#if defined(__DAV_CUBE__) || defined(__DAV_VEC__)
#include <pto/pto-inst.hpp>

#define GATE_SLOT_EVENT(op, from, to, slot) \
    if constexpr (slot == 0) {             \
        op(from, to, EVENT_ID0);           \
    } else {                              \
        op(from, to, EVENT_ID1);           \
    }

namespace deepseek_v41_gate {

struct GateConfig {
    // Split-K starts while HC still owns the lower intra-block flags.
    static constexpr int Projected = 15, Consumed = 14;
    static constexpr int Hidden = 5120;
    static constexpr int Experts = 384;
    static constexpr int Slices = 2;
    static constexpr int Routes = 6;
    static constexpr int RoutePitch = 8;
    static constexpr int TokenTile = FUSED_GATE_TOKEN_TILE;
    static constexpr int ExpertTile = Experts / 2;
    static constexpr int ExpertTiles = Experts / ExpertTile;
    static constexpr int CubeWorkers = deep_gemm::kNumAICores;
    static constexpr int TokenTilesPerWave = CubeWorkers / (ExpertTiles * Slices);
    static constexpr int WaveRows = TokenTile * TokenTilesPerWave;
    static constexpr int LoadK = 128;
    static constexpr int MadK = 64;
    static constexpr int VectorRows = 8;
};

__aicore__ inline int RowStride(__gm__ Tensor* tensor)
{
    return tensor->strides[0] ? tensor->strides[0] : tensor->shapes[1];
}

} // namespace deepseek_v41_gate
#endif

#if defined(__DAV_CUBE__)
namespace deepseek_v41_gate {
using namespace pto;

template <int Ready>
__aicore__ __attribute__((always_inline)) inline void WaitHcRows()
{
    // Every AIV contributes H slices. Release MTE2 only after both lanes
    // on every cluster have completed their MTE3 stores for this half.
    asc_sync_intra_wait(PIPE_MTE2, Ready);
    asc_sync_intra_wait(PIPE_MTE2, Ready + 16);
    asc_sync_inter_arrive(PIPE_MTE2, 4);
    asc_sync_inter_wait(PIPE_MTE2, 4);
}

struct CubeGate : GateConfig {
    static constexpr int SliceWidth = Hidden / Slices;
    static constexpr int Chunks = SliceWidth / LoadK;
    static constexpr int ABytes = TokenTile * LoadK * sizeof(bfloat16_t);
    static constexpr int BBytes = ExpertTile * LoadK * sizeof(bfloat16_t);
    static constexpr int LeftBytes = TokenTile * MadK * sizeof(bfloat16_t);
    static constexpr int RightBytes = ExpertTile * MadK * sizeof(bfloat16_t);
    static constexpr int AccBytes = TokenTile * ExpertTile * sizeof(float);
    // Only the 128-row tile fits two FP32 accumulators in L0C.
    static constexpr int AccSlots = AccBytes <= 128 * 1024 ? 2 : 1;
    static_assert(LoadK == 2 * MadK && SliceWidth % LoadK == 0);
    static_assert(2 * (ABytes + BBytes) <= 512 * 1024);
    static_assert(2 * LeftBytes <= 64 * 1024);
    static_assert(2 * RightBytes <= 64 * 1024);
    static_assert(AccSlots * AccBytes <= 256 * 1024);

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
    using InStride = pto::Stride<1, 1, 1, Hidden, 1>;
    using InAShape = Shape<1, 1, 1, -1, LoadK>;
    using InA = GlobalTensor<bfloat16_t, InAShape, InStride, Layout::ND>;
    using InBShape = Shape<1, 1, 1, ExpertTile, LoadK>;
    using InB = GlobalTensor<bfloat16_t, InBShape, InStride, Layout::ND>;
    using OutShape = Shape<1, 1, 1, -1, ExpertTile>;
    using Out = GlobalTensor<float, OutShape, pto::Stride<1, 1, 1, Experts, 1>, Layout::ND>;

    template <int Slot>
    static __aicore__ __attribute__((always_inline)) inline void Prefetch(
        __gm__ bfloat16_t* x, __gm__ bfloat16_t* weight, int rows)
    {
        A left(rows);
        TASSIGN(left, static_cast<uint64_t>(Slot * ABytes));
        InA source(x, InAShape(1, 1, 1, rows, LoadK), InStride());
        GATE_SLOT_EVENT(wait_flag, PIPE_MTE1, PIPE_MTE2, Slot)
        TLOAD(left, source);
        GATE_SLOT_EVENT(set_flag, PIPE_MTE2, PIPE_MTE1, Slot)

        // Release the activation before the weight so MTE1 can start the first extract.
        B right;
        TASSIGN(right, static_cast<uint64_t>(2 * ABytes + Slot * BBytes));
        InB weights(weight, InBShape(), InStride());
        TLOAD<TLoadL2Hint::NormalLastVictim>(right, weights);
        if constexpr (Slot == 0) {
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        } else {
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
        }
    }

    template <int Fragment, int Slot, int AccSlot, bool First>
    static __aicore__ inline void IssueFragment(Acc& acc, A& lhs, BT& rhs, int rows)
    {
        constexpr uint16_t K = Fragment * MadK;
        Left left(rows);
        Right right;
        TASSIGN(left, static_cast<uint64_t>(Fragment * LeftBytes));
        TASSIGN(right, static_cast<uint64_t>(Fragment * RightBytes));
        GATE_SLOT_EVENT(wait_flag, PIPE_M, PIPE_MTE1, Fragment)
        TEXTRACT(left, lhs, static_cast<uint16_t>(0), K);
        if constexpr (Fragment == 0) {
            if constexpr (Slot == 0) {
                wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
            } else {
                wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
            }
        }
        TEXTRACT(right, rhs, K, static_cast<uint16_t>(0));
        if constexpr (K + MadK == LoadK) {
            GATE_SLOT_EVENT(set_flag, PIPE_MTE1, PIPE_MTE2, Slot)
        }
        GATE_SLOT_EVENT(set_flag, PIPE_MTE1, PIPE_M, Fragment)
        GATE_SLOT_EVENT(wait_flag, PIPE_MTE1, PIPE_M, Fragment)
        if constexpr (First) {
            GATE_SLOT_EVENT(wait_flag, PIPE_FIX, PIPE_M, AccSlot)
            TMATMUL(acc, left, right);
        } else {
            TMATMUL_ACC(acc, acc, left, right);
        }
        GATE_SLOT_EVENT(set_flag, PIPE_M, PIPE_MTE1, Fragment)
    }

    template <int Slot, int AccSlot, bool First>
    static __aicore__ inline void Compute(Acc& acc, int rows)
    {
        A lhs(rows);
        BT rhs;
        TASSIGN(lhs, static_cast<uint64_t>(Slot * ABytes));
        TASSIGN(rhs, static_cast<uint64_t>(2 * ABytes + Slot * BBytes));
        GATE_SLOT_EVENT(wait_flag, PIPE_MTE2, PIPE_MTE1, Slot)
        IssueFragment<0, Slot, AccSlot, First>(acc, lhs, rhs, rows);
        IssueFragment<1, Slot, AccSlot, false>(acc, lhs, rhs, rows);
    }

    template <int AccSlot>
    static __aicore__ inline void StreamChunks(
        Acc& acc, __gm__ bfloat16_t* x, __gm__ bfloat16_t* weight,
        int rows, __gm__ bfloat16_t* next_x, int next_rows)
    {
        static_assert(Chunks >= 4 && Chunks % 2 == 0);
        Compute<0, AccSlot, true>(acc, rows);
        Prefetch<0>(x + 2 * LoadK, weight + 2 * LoadK, rows);
        for (int k = 3 * LoadK; k < SliceWidth - LoadK; k += 2 * LoadK) {
            Compute<1, AccSlot, false>(acc, rows);
            Prefetch<1>(x + k, weight + k, rows);
            Compute<0, AccSlot, false>(acc, rows);
            Prefetch<0>(x + k + LoadK, weight + k + LoadK, rows);
        }
        Compute<1, AccSlot, false>(acc, rows);
        Prefetch<1>(x + SliceWidth - LoadK, weight + SliceWidth - LoadK, rows);
        Compute<0, AccSlot, false>(acc, rows);
        if (next_rows > 0) {
            Prefetch<0>(next_x, weight, next_rows);
        }
        Compute<1, AccSlot, false>(acc, rows);
        if (next_rows > 0) {
            Prefetch<1>(next_x + LoadK, weight + LoadK, next_rows);
        }
    }

    template <int AccSlot>
    static __aicore__ inline void Wave(
        __gm__ bfloat16_t* x, __gm__ bfloat16_t* weight, __gm__ float* partials,
        int rows, __gm__ bfloat16_t* next_x, int next_rows)
    {
        Acc acc(rows, ExpertTile);
        TASSIGN(acc, static_cast<uint64_t>(AccSlot * AccBytes));
        StreamChunks<AccSlot>(acc, x, weight, rows, next_x, next_rows);
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        Out output(partials, OutShape(1, 1, 1, rows, ExpertTile));
        TSTORE(output, acc);
        GATE_SLOT_EVENT(set_flag, PIPE_FIX, PIPE_M, AccSlot)
    }

    static __aicore__ __attribute__((always_inline)) inline void PrimeEvents()
    {
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        if constexpr (AccSlots == 2) {
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void DrainEvents()
    {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        if constexpr (AccSlots == 2) {
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void Project(
        __gm__ bfloat16_t* x, __gm__ bfloat16_t* weight, __gm__ float* partials,
        int active, int worker)
    {
        if (active <= 0) {
            return;
        }
        const int tiles = (active + TokenTile - 1) / TokenTile;
        PrimeEvents();

        const int waves = (tiles + TokenTilesPerWave - 1) / TokenTilesPerWave;
        const int panel = worker / (ExpertTiles * Slices);
        const int column = (worker / Slices % ExpertTiles) * ExpertTile;
        const int slice = worker % Slices;
        const int k = slice * SliceWidth;
        auto* w = weight + column * Hidden + k;

        auto prime = [&](int row, int rows) __aicore__ {
            Prefetch<0>(x + row * Hidden + k, w, rows);
            Prefetch<1>(x + row * Hidden + k + LoadK, w + LoadK, rows);
        };
        WaitHcRows<prefill_reuse::kPrefixReady>();
        if (panel < tiles) {
            const int row = panel * TokenTile;
            prime(row, active - row < TokenTile ? active - row : TokenTile);
        }
        for (int wave = 0; wave < waves; ++wave) {
            const int tile = wave * TokenTilesPerWave + panel;
            if (tile < tiles) {
                const int row = tile * TokenTile;
                const int rows = active - row < TokenTile ? active - row : TokenTile;
                const int next_row = row + WaveRows;
                bool has_next = tile + TokenTilesPerWave < tiles;
                // Do not prefetch a second-half row across the HC handoff.
                if (wave + 1 == waves / 2) {
                    has_next = false;
                }
                if (wave == waves / 2) {
                    WaitHcRows<kProjectionInputReady>();
                    prime(row, rows);
                }
                const int remaining = active - next_row;
                const int next_rows = has_next ? (remaining < TokenTile ? remaining : TokenTile) : 0;
                auto* current_x = x + row * Hidden + k;
                auto* next_x = next_rows > 0 ? x + next_row * Hidden + k : x;
                auto* output = partials + (slice * active + row) * Experts + column;
                // Alternate accumulators to overlap FIX with the next wave's GEMM.
                if (AccSlots == 1 || wave % 2 == 0) {
                    Wave<0>(current_x, w, output, rows, next_x, next_rows);
                } else {
                    Wave<1>(current_x, w, output, rows, next_x, next_rows);
                }
            }
            ffts_cross_core_sync(PIPE_FIX, getFFTSMsg(0, 10));
            wait_flag_dev(PIPE_FIX, 10);
            if (wave > 0) {
                wait_intra_block(PIPE_FIX, Consumed);
                wait_intra_block(PIPE_FIX, Consumed + 16);
            }
            set_intra_block(PIPE_FIX, Projected);
            set_intra_block(PIPE_FIX, Projected + 16);
        }
        DrainEvents();
    }
};

} // namespace deepseek_v41_gate

#elif defined(__DAV_VEC__)

namespace deepseek_v41_gate_math {
using namespace pto;

using deepseek_v41_gate::GateConfig;

constexpr int Experts = GateConfig::Experts;
constexpr int Slices = GateConfig::Slices;
constexpr int Routes = GateConfig::Routes;
constexpr int RoutePitch = GateConfig::RoutePitch;
constexpr uint16_t RouteBits = 3;
constexpr int Lanes = 64;
static_assert(RoutePitch == (1 << RouteBits));

template <typename T, int R, int C, PadValue Pad = PadValue::Null>
using Vec = Tile<TileType::Vec, T, R, C, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, Pad>;

template <int Rows> using PartialTile = Vec<float, Slices, Rows * Experts>;
template <int Rows> using ScoreTile = Vec<float, Rows, Experts>;
template <int Rows> using PairTile = Vec<float, Rows, 2 * Experts>;
template <int Rows> using IndexTile = Vec<int32_t, Rows, RoutePitch>;
template <int Rows> using WeightTile = Vec<float, Rows, RoutePitch>;

template <int Rows>
__tf__ __aicore__ inline void Score(
    typename PartialTile<Rows>::TileDType __in__ raw_tile,
    typename ScoreTile<Rows>::TileDType __in__ bias_tile,
    typename ScoreTile<Rows>::TileDType __out__ unbiased_tile,
    typename ScoreTile<Rows>::TileDType __out__ biased_tile)
{
    auto raw = (__ubuf__ float*)__cce_get_tile_ptr(raw_tile);
    auto bias = (__ubuf__ float*)__cce_get_tile_ptr(bias_tile);
    auto unbiased = (__ubuf__ float*)__cce_get_tile_ptr(unbiased_tile);
    auto biased = (__ubuf__ float*)__cce_get_tile_ptr(biased_tile);
    constexpr uint16_t Segments = Rows * Experts / Lanes;
    static_assert(Slices == 2);
    __VEC_SCOPE__ {
        MaskReg all = pset_b32(PAT_ALL);
        RegTensor<float> zero, one;
        vdup(zero, 0.0f, all, MODE_ZEROING);
        vdup(one, 1.0f, all, MODE_ZEROING);
        for (uint16_t segment = 0; segment < Segments; ++segment) {
            const uint16_t offset = segment * Lanes;
            RegTensor<float> sum, part, bias_values;
            vlds(sum, raw, offset, NORM);
            vlds(part, raw, offset + Rows * Experts, NORM);
            vadd(sum, sum, part, all, MODE_ZEROING);
            vlds(bias_values, bias, offset, NORM);
            auto tail = SqrtSoftplus(sum.reg, zero.reg, one.reg, all);
            vsts(tail, unbiased, offset, NORM_B32, all);
            vadd(tail, tail, bias_values, all, MODE_ZEROING);
            vsts(tail, biased, offset, NORM_B32, all);
        }
    }
}

// Keep the shared expert bias in six registers across all token rows.
#define GATE_SCORE_SHARED_SEGMENT(column, bias_values)      \
    {                                                       \
        const uint16_t offset = row * Experts + column;     \
        RegTensor<float> sum, part;                          \
        vlds(sum, raw, offset, NORM);                        \
        vlds(part, raw, offset + Rows * Experts, NORM);      \
        vadd(sum, sum, part, all, MODE_ZEROING);              \
        auto tail = SqrtSoftplus(sum.reg, zero.reg, one.reg, all); \
        vsts(tail, unbiased, offset, NORM_B32, all);         \
        vadd(tail, tail, bias_values, all, MODE_ZEROING);     \
        vsts(tail, biased, offset, NORM_B32, all);           \
    }

template <int Rows>
__tf__ __aicore__ inline void ScoreShared(
    typename PartialTile<Rows>::TileDType __in__ raw_tile,
    typename ScoreTile<1>::TileDType __in__ bias_tile,
    typename ScoreTile<Rows>::TileDType __out__ unbiased_tile,
    typename ScoreTile<Rows>::TileDType __out__ biased_tile)
{
    auto raw = (__ubuf__ float*)__cce_get_tile_ptr(raw_tile);
    auto bias = (__ubuf__ float*)__cce_get_tile_ptr(bias_tile);
    auto unbiased = (__ubuf__ float*)__cce_get_tile_ptr(unbiased_tile);
    auto biased = (__ubuf__ float*)__cce_get_tile_ptr(biased_tile);
    static_assert(Rows > 0 && Experts == 6 * Lanes);
    __VEC_SCOPE__ {
        MaskReg all = pset_b32(PAT_ALL);
        RegTensor<float> zero, one;
        vdup(zero, 0.0f, all, MODE_ZEROING);
        vdup(one, 1.0f, all, MODE_ZEROING);
        RegTensor<float> bias_0, bias_1, bias_2, bias_3, bias_4, bias_5;
        vlds(bias_0, bias, 0, NORM);
        vlds(bias_1, bias, Lanes, NORM);
        vlds(bias_2, bias, 2 * Lanes, NORM);
        vlds(bias_3, bias, 3 * Lanes, NORM);
        vlds(bias_4, bias, 4 * Lanes, NORM);
        vlds(bias_5, bias, 5 * Lanes, NORM);
        for (uint16_t row = 0; row < Rows; ++row) {
            GATE_SCORE_SHARED_SEGMENT(0, bias_0)
            GATE_SCORE_SHARED_SEGMENT(Lanes, bias_1)
            GATE_SCORE_SHARED_SEGMENT(2 * Lanes, bias_2)
            GATE_SCORE_SHARED_SEGMENT(3 * Lanes, bias_3)
            GATE_SCORE_SHARED_SEGMENT(4 * Lanes, bias_4)
            GATE_SCORE_SHARED_SEGMENT(5 * Lanes, bias_5)
        }
    }
}

#undef GATE_SCORE_SHARED_SEGMENT

template <int Rows>
__tf__ __aicore__ inline void Select(
    typename PairTile<Rows>::TileDType __in__ runs_tile, typename ScoreTile<Rows>::TileDType __in__ unbiased_tile,
    typename IndexTile<Rows>::TileDType __out__ indices_tile, typename WeightTile<Rows>::TileDType __out__ weights_tile,
    int valid_rows)
{
    static_assert(Rows * RoutePitch == Lanes);
    auto runs = (__ubuf__ float*)__cce_get_tile_ptr(runs_tile);
    auto pair_ids = (__ubuf__ uint32_t*)__cce_get_tile_ptr(runs_tile);
    auto unbiased = (__ubuf__ float*)__cce_get_tile_ptr(unbiased_tile);
    auto indices = (__ubuf__ uint32_t*)__cce_get_tile_ptr(indices_tile);
    auto weights = (__ubuf__ float*)__cce_get_tile_ptr(weights_tile);
    __VEC_SCOPE__ {
        MaskReg all = pset_b32(PAT_ALL), live;
        uint32_t valid_lanes = valid_rows * RoutePitch;
        // Predicate by valid_rows. Uninitialized NaNs in padding can make
        // vcgmax/vcmp_eq miss and send vgather2 outside UB.
        MaskReg active = CreatePredicate<uint32_t>(valid_lanes);
        RegTensor<uint32_t> lane, token, run, route_mask, selected, rank_values;
        RegTensor<float> zero;
        vci((vector_s32&)lane, 0, INC_ORDER);
        vshrs(token, lane, RouteBits, all, MODE_ZEROING);
        vdup(route_mask, static_cast<uint32_t>(RoutePitch - 1), all, MODE_ZEROING);
        vand(run, lane, route_mask, all, MODE_ZEROING);
        constexpr int RunsPerHalf = Experts / Lanes;
        static_assert(RunsPerHalf == Routes);
        RegTensor<uint32_t> first, second;
        RegTensor<float> score0, score1;
        vdup(rank_values, static_cast<uint32_t>(RunsPerHalf), all, MODE_ZEROING);
        vcmp_lt(live, run, rank_values, active);
        vmuls(first, token, static_cast<uint32_t>(2 * Experts), live, MODE_ZEROING);
        vmuls(second, run, static_cast<uint32_t>(64), live, MODE_ZEROING);
        vadd(first, first, second, live, MODE_ZEROING);
        vadds(second, first, static_cast<uint32_t>(Experts), live, MODE_ZEROING);
        vgather2(score0, runs, first, live);
        vgather2(score1, runs, second, live);
        RegTensor<float> queued0, queued1;
        RegTensor<uint32_t> next_first, next_second;
        vadds(next_first, first, static_cast<uint32_t>(2), live, MODE_ZEROING);
        vadds(next_second, second, static_cast<uint32_t>(2), live, MODE_ZEROING);
        vgather2(queued0, runs, next_first, live);
        vgather2(queued1, runs, next_second, live);
        vdup(selected, static_cast<uint32_t>(0), all, MODE_ZEROING);

        // Merge the sort32 runs. Lower physical offsets win a tie.
#pragma unroll
        for (uint16_t rank = 0; rank < Routes; ++rank) {
            MaskReg high, tied, slot;
            RegTensor<float> candidate, maximum;
            RegTensor<uint32_t> head, choice, pair_index, expert;
            vcmp_gt(high, score1, score0, live);
            vsel(candidate, score1, score0, high);
            vsel(head, second, first, high);
            vcgmax(maximum, candidate, live, MODE_ZEROING);
            vselr((vector_u32&)maximum, (vector_u32&)maximum, (vector_u32&)token);
            vcmp_eq(tied, candidate, maximum, live);
            vcgmin(choice, head, tied, MODE_ZEROING);
            vselr((vector_u32&)choice, (vector_u32&)choice, (vector_u32&)token);
            vdup(rank_values, static_cast<uint32_t>(rank), all, MODE_ZEROING);
            vcmp_eq(slot, run, rank_values, active);
            vadds(pair_index, choice, static_cast<uint32_t>(1), slot, MODE_ZEROING);
            vgather2(expert, pair_ids, pair_index, slot);
            vsel(selected, expert, selected, slot);

            if (rank + 1 < Routes) {
                MaskReg winning, low, advance0, advance1;
                RegTensor<uint32_t> next;
                vcmp_eq(winning, head, choice, live);
                vadds(next, choice, static_cast<uint32_t>(2), winning, MODE_ZEROING);
                pnot(low, high, live);
                pand(advance0, winning, low, live);
                pand(advance1, winning, high, live);
                vsel(first, next, first, advance0);
                vsel(second, next, second, advance1);
                vsel(score0, queued0, score0, advance0);
                vsel(score1, queued1, score1, advance1);
                if (rank + 2 < Routes) {
                    RegTensor<uint32_t> future;
                    RegTensor<float> future_score;
                    vadds(future, choice, static_cast<uint32_t>(4), winning, MODE_ZEROING);
                    vgather2(future_score, runs, future, winning);
                    vsel(queued0, future_score, queued0, advance0);
                    vsel(queued1, future_score, queued1, advance1);
                }
            }
        }

        RegTensor<uint32_t> score_index, distance, shuffle;
        RegTensor<float> value, sum, shuffled;
        vsts(selected, indices, 0, NORM_B32, all);
        vmuls(score_index, token, static_cast<uint32_t>(Experts), all, MODE_ZEROING);
        vadd(score_index, score_index, selected, all, MODE_ZEROING);
        vgather2(value, unbiased, score_index, live);
        vdup(zero, 0.0f, all, MODE_ZEROING);
        vsel(value, value, zero, live);
        sum = value;
#pragma unroll
        for (uint16_t step = 0; step < RouteBits; ++step) {
            vdup(distance, static_cast<uint32_t>((RoutePitch / 2) >> step), all, MODE_ZEROING);
            vxor(shuffle, lane, distance, all);
            vselr((vector_u32&)shuffled, (vector_u32&)sum, (vector_u32&)shuffle);
            vadd(sum, sum, shuffled, all, MODE_ZEROING);
        }
        MaskReg positive_sum;
        RegTensor<float> one;
        vcmp_gt(positive_sum, sum, zero, all);
        vdup(one, 1.0f, all, MODE_ZEROING);
        vsel(sum, sum, one, positive_sum);
        vdiv(value, value, sum, all, MODE_ZEROING);
        vmuls(value, value, RouteScale, all, MODE_ZEROING);
        vsts(value, weights, 0, NORM_B32, all);
    }
}

} // namespace deepseek_v41_gate_math

namespace deepseek_v41_gate_aiv {
using namespace pto;
using namespace deepseek_v41_gate_math;

template <typename T, int R, int C>
using Global = GlobalTensor<T, Shape<1, 1, 1, R, C>, pto::Stride<1, 1, 1, -1, 1>, Layout::ND>;

constexpr int Rows = GateConfig::VectorRows;
constexpr int ScoreElements = Rows * Experts;

struct Workspace {
    static constexpr uint64_t ScoreBytes = ScoreElements * sizeof(float);
    static constexpr uint64_t PartialBytes = Slices * ScoreBytes;
    static constexpr uint64_t RegisterStoreBytes = Lanes * sizeof(float);
    static constexpr uint64_t IdAddress = 0;
    static constexpr uint64_t TokenBiasAddress = IdAddress + ScoreBytes;
    static constexpr uint64_t ScoreAddress = TokenBiasAddress + ScoreBytes;
    static constexpr uint64_t BiasedAddress = ScoreAddress + ScoreBytes;
    static constexpr uint64_t PairAddress = BiasedAddress + ScoreBytes;
    // Keep the existing UB offsets, including one score tile after the sort pairs.
    static constexpr uint64_t PartialAddress = PairAddress + 3 * ScoreBytes;
    static constexpr uint64_t IndexAddress = PartialAddress + PartialBytes;
    static constexpr uint64_t WeightAddress = IndexAddress + RegisterStoreBytes;
    static constexpr uint64_t OneRowAddress = WeightAddress + RegisterStoreBytes;
    static constexpr uint64_t SecondPartialAddress = OneRowAddress + Experts * sizeof(float);
    static constexpr uint64_t SecondBiasAddress = SecondPartialAddress + PartialBytes;
    template <int Slot>
    static constexpr uint64_t RawSlot = Slot == 0 ? PartialAddress : SecondPartialAddress;
    template <int Slot>
    static constexpr uint64_t BiasSlot = Slot == 0 ? TokenBiasAddress : SecondBiasAddress;
    static_assert(SecondBiasAddress + ScoreBytes <= 192 * 1024);
};

__aicore__ __attribute__((always_inline)) inline void InitExpertIds()
{
    Vec<uint32_t, 1, Experts> range(1, Experts);
    Vec<uint32_t, Rows, Experts> ids(Rows, Experts);
    TASSIGN(range, Workspace::TokenBiasAddress);
    TASSIGN(ids, Workspace::IdAddress);
    TCI<decltype(range), uint32_t, 0>(range, 0);
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    TCOLEXPAND(ids, range);
}

__aicore__ __attribute__((always_inline)) inline void StoreRouteRows(
    __gm__ int32_t* indices, __gm__ float* weights, IndexTile<Rows>& route_indices, WeightTile<Rows>& route_weights,
    int row, int valid, int index_stride, int weight_stride)
{
    const auto shape = Shape<1, 1, 1, -1, Routes>(1, 1, 1, valid, Routes);
    Global<int32_t, -1, Routes> out_i(
        indices + row * index_stride, shape,
        pto::Stride<1, 1, 1, -1, 1>(1, 1, 1, index_stride, 1));
    Global<float, -1, Routes> out_w(
        weights + row * weight_stride, shape,
        pto::Stride<1, 1, 1, -1, 1>(1, 1, 1, weight_stride, 1));
    TSTORE(out_i, route_indices);
    TSTORE(out_w, route_weights);
}

__aicore__ __attribute__((always_inline)) inline void SortAndStoreRoutes(
    ScoreTile<Rows>& scores, __gm__ int32_t* indices, __gm__ float* weights,
    int row, int valid, int index_stride, int weight_stride)
{
    Vec<float, 1, ScoreElements> flat_biased(1, ScoreElements);
    Vec<uint32_t, 1, ScoreElements> flat_ids(1, ScoreElements);
    Vec<float, 1, 2 * ScoreElements> flat_pairs(1, 2 * ScoreElements);
    TASSIGN(flat_biased, Workspace::BiasedAddress);
    TASSIGN(flat_ids, Workspace::IdAddress);
    TASSIGN(flat_pairs, Workspace::PairAddress);
    TSORT32(flat_pairs, flat_biased, flat_ids);

    PairTile<Rows> pairs(Rows, 2 * Experts);
    IndexTile<Rows> output_indices(Rows, Routes);
    WeightTile<Rows> output_weights(Rows, Routes);
    TASSIGN(pairs, Workspace::PairAddress);
    TASSIGN(output_indices, Workspace::IndexAddress);
    TASSIGN(output_weights, Workspace::WeightAddress);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    output_indices.SetValidShape(valid, Routes);
    output_weights.SetValidShape(valid, Routes);
    Select<Rows>(pairs.data(), scores.data(), output_indices.data(), output_weights.data(), valid);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    StoreRouteRows(indices, weights, output_indices, output_weights, row, valid, index_stride, weight_stride);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
}

template <int Slot, bool SharedBias>
__aicore__ __attribute__((always_inline)) inline void PrefetchTile(
    __gm__ float* partials, __gm__ float* bias, int row, int plane_rows, int bias_rows, int bias_stride)
{
    const auto stride = pto::Stride<1, 1, 1, -1, 1>(1, 1, 1, plane_rows * Experts, 1);
    auto* source = partials + row * Experts;
    GATE_SLOT_EVENT(wait_flag, PIPE_V, PIPE_MTE2, Slot)
    if (plane_rows - row >= Rows) {
        PartialTile<Rows> raw(Slices, ScoreElements);
        TASSIGN(raw, Workspace::RawSlot<Slot>);
        Global<float, Slices, ScoreElements> input(
            source, Shape<1, 1, 1, Slices, ScoreElements>(), stride);
        TLOAD(raw, input);
    } else {
        const int columns = (plane_rows - row) * Experts;
        PartialTile<Rows> raw(Slices, columns);
        TASSIGN(raw, Workspace::RawSlot<Slot>);
        Global<float, Slices, -1> input(
            source, Shape<1, 1, 1, Slices, -1>(1, 1, 1, Slices, columns), stride);
        TLOAD(raw, input);
    }
    if constexpr (!SharedBias) {
        if (row < bias_rows) {
            const int rows = bias_rows - row < Rows ? bias_rows - row : Rows;
            ScoreTile<Rows> token_bias(rows, Experts);
            TASSIGN(token_bias, Workspace::BiasSlot<Slot>);
            Global<float, -1, Experts> bias_input(
                bias + row * bias_stride, Shape<1, 1, 1, -1, Experts>(1, 1, 1, rows, Experts),
                pto::Stride<1, 1, 1, -1, 1>(1, 1, 1, bias_stride, 1));
            TLOAD(token_bias, bias_input);
        }
    }
    GATE_SLOT_EVENT(set_flag, PIPE_MTE2, PIPE_V, Slot)
}

template <int Slot, bool SharedBias>
__aicore__ __attribute__((always_inline)) inline void RankTile(
    __gm__ int32_t* indices, __gm__ float* weights, int row, int valid, int plane_rows,
    int bias_rows, int index_stride, int weight_stride)
{
    PartialTile<Rows> raw(Slices, ScoreElements);
    ScoreTile<Rows> scores(Rows, Experts), biased(Rows, Experts);
    TASSIGN(raw, Workspace::RawSlot<Slot>);
    TASSIGN(scores, Workspace::ScoreAddress);
    TASSIGN(biased, Workspace::BiasedAddress);

    GATE_SLOT_EVENT(wait_flag, PIPE_MTE2, PIPE_V, Slot)
    if (plane_rows - row < Rows) {
        PartialTile<Rows> loaded(Slices, (plane_rows - row) * Experts);
        Vec<float, Slices, ScoreElements, PadValue::Zero> padded(Slices, ScoreElements);
        TASSIGN(loaded, Workspace::RawSlot<Slot>);
        TASSIGN(padded, Workspace::RawSlot<Slot>);
        TFILLPAD<pto::TFillPadMode::InPlace>(padded, loaded);
    }
    if constexpr (SharedBias) {
        ScoreTile<1> shared_bias(1, Experts);
        TASSIGN(shared_bias, Workspace::OneRowAddress);
        ScoreShared<Rows>(raw.data(), shared_bias.data(), scores.data(), biased.data());
    } else {
        ScoreTile<Rows> token_bias(Rows, Experts);
        TASSIGN(token_bias, Workspace::BiasSlot<Slot>);
        if (row >= bias_rows) {
            TEXPANDS(token_bias, 0.0f);
        } else if (bias_rows - row < Rows) {
            ScoreTile<Rows> loaded(bias_rows - row, Experts);
            Vec<float, Rows, Experts, PadValue::Zero> padded(Rows, Experts);
            TASSIGN(loaded, Workspace::BiasSlot<Slot>);
            TASSIGN(padded, Workspace::BiasSlot<Slot>);
            TFILLPAD<pto::TFillPadMode::InPlace>(padded, loaded);
        }
        Score<Rows>(raw.data(), token_bias.data(), scores.data(), biased.data());
    }
    GATE_SLOT_EVENT(set_flag, PIPE_V, PIPE_MTE2, Slot)
    SortAndStoreRoutes(scores, indices, weights, row, valid, index_stride, weight_stride);
}

template <bool SharedBias>
__aicore__ __attribute__((always_inline)) inline void RouteTiles(
    __gm__ float* bias, __gm__ float* partials, __gm__ int32_t* indices, __gm__ float* weights,
    int active, int bias_rows, int worker, int bias_stride, int index_stride, int weight_stride)
{
    constexpr int RowsPerWorker = GateConfig::WaveRows / (GateConfig::CubeWorkers * 2);
    static_assert(RowsPerWorker % (2 * Rows) == 0);
    if constexpr (SharedBias) {
        ScoreTile<1> shared_bias(1, Experts);
        TASSIGN(shared_bias, Workspace::OneRowAddress);
        Global<float, 1, Experts> input(
            bias, Shape<1, 1, 1, 1, Experts>(), pto::Stride<1, 1, 1, -1, 1>(1, 1, 1, Experts, 1));
        TLOAD(shared_bias, input);
    }
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    const int waves = (active + GateConfig::WaveRows - 1) / GateConfig::WaveRows;
    for (int wave = 0; wave < waves; ++wave) {
        wait_intra_block(PIPE_MTE2, GateConfig::Projected);
        const int first = wave * GateConfig::WaveRows + worker * RowsPerWorker;
        const int end = first + RowsPerWorker < active ? first + RowsPerWorker : active;
        if (first < end) {
            PrefetchTile<0, SharedBias>(partials, bias, first, active, bias_rows, bias_stride);
            // Alternate buffers so MTE2 loads the next tile while Vec ranks the current one.
            for (int row = first; row < end; row += 2 * Rows) {
                const int next = row + Rows;
                if (next < end) {
                    PrefetchTile<1, SharedBias>(partials, bias, next, active, bias_rows, bias_stride);
                }
                const int valid = end - row < Rows ? end - row : Rows;
                RankTile<0, SharedBias>(
                    indices, weights, row, valid, active, bias_rows, index_stride, weight_stride);
                if (next < end) {
                    const int after = next + Rows;
                    if (after < end) {
                        PrefetchTile<0, SharedBias>(partials, bias, after, active, bias_rows, bias_stride);
                    }
                    const int next_valid = end - next < Rows ? end - next : Rows;
                    RankTile<1, SharedBias>(
                        indices, weights, next, next_valid, active, bias_rows, index_stride, weight_stride);
                }
            }
        }
        if (wave + 1 < waves) {
            set_intra_block(PIPE_MTE3, GateConfig::Consumed);
        }
    }
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
}

__aicore__ __attribute__((always_inline)) inline void Route(
    __gm__ float* bias, __gm__ float* partials, __gm__ int32_t* indices, __gm__ float* weights,
    int active, int bias_rows, int worker, int bias_stride, int index_stride, int weight_stride)
{
    if (active <= 0) {
        return;
    }
    InitExpertIds();
    if (bias_rows == 1) {
        RouteTiles<true>(bias, partials, indices, weights, active, bias_rows, worker,
                         bias_stride, index_stride, weight_stride);
    } else {
        RouteTiles<false>(bias, partials, indices, weights, active, bias_rows, worker,
                          bias_stride, index_stride, weight_stride);
    }
}
} // namespace deepseek_v41_gate_aiv

#endif

#undef GATE_SLOT_EVENT
