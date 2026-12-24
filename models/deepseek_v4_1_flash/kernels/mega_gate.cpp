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

// Specialize the wave and scratch layout at build time.
// Replay uses token-major partials. Mid and Large use strided planes.
// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#if defined(MEGA_GATE_EPLB) || defined(MEGA_MHC_GATE)
#define ASCENDC_DUMP 0
#define ASCENDC_TILING_KEY_VAR_IMPL 0
#endif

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

// Evaluate the Decode Gate polynomial in Horner form.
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

#if !defined(MEGA_GATE_EPLB) && !defined(MEGA_MHC_GATE)
#ifndef FUSED_GATE_REPLAY_EXPERTS
#define FUSED_GATE_REPLAY_EXPERTS 384
#endif
#ifndef FUSED_GATE_REPLAY_M_TILE
#define FUSED_GATE_REPLAY_M_TILE 96
#endif
// Large-mode token tile. 128 keeps two 128x192 FP32 accumulators in L0C so the
// FIX store of one wave overlaps the GEMM of the next wave, and halves the
// number of AIV rows exposed after the last wave.
#ifndef FUSED_GATE_LARGE_TOKEN_TILE
#define FUSED_GATE_LARGE_TOKEN_TILE 128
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

enum class GateMode { Replay, Mid, Large, General };

template <GateMode Mode>
struct GateConfig {
    static constexpr bool Replay = Mode == GateMode::Replay;
    static constexpr bool Mid = Mode == GateMode::Mid;
    static constexpr bool Large = Mode == GateMode::Large;
    static constexpr bool General = Mode == GateMode::General;
    // Split-K starts while HC still owns the lower intra-block flags.
#ifdef MHC_PREFILL_GATE
    static constexpr int Projected = 15, Consumed = 14;
#else
    static constexpr int Projected = 4, Consumed = 5;
#endif
    static constexpr int Hidden = 5120;
    static constexpr int InputExperts = FUSED_GATE_REPLAY_EXPERTS;
    static constexpr int Experts = (InputExperts + 63) / 64 * 64;
    static constexpr bool WholePanel = Replay && InputExperts == 48 && FUSED_GATE_REPLAY_M_TILE == 64;
    static constexpr bool DualSplitKAiv = Mid || Large;
    static constexpr bool SharedBiasOnly = InputExperts != 384;
    static constexpr int Slices = General ? 1 : (Large ? 2 : 8);
    // The wide General selector receives the requested route count independently of the row strides.
    static constexpr int Routes = General ? (InputExperts == 64 ? 3 : -1) : (InputExperts == 128 ? 3 : 6);
    static constexpr int RoutePitch = 8;
    static_assert(Replay || General || InputExperts == 384);
    // Each of four row panels covers all 48 experts with the original eight K slices.
    static constexpr int TokenTile =
        General ? 16 : (Replay ? FUSED_GATE_REPLAY_M_TILE : (Large ? FUSED_GATE_LARGE_TOKEN_TILE : 128));
    static constexpr int ExpertTile = WholePanel ? InputExperts : (General ? 32 : (Replay ? Experts / 4 : Experts / 2));
    static constexpr int ExpertTiles = WholePanel ? 1 : Experts / ExpertTile;
    static constexpr int CubeWorkers = 32;
    // Two accumulators are only affordable when a single tile fits in half of L0C.
    static constexpr bool DoubleAccumulator = Large && TokenTile * (Experts / 2) * 4 <= 128 * 1024;
    static_assert(WholePanel || Experts % ExpertTile == 0);
    static_assert(InputExperts % ExpertTile == 0);
    static constexpr int TokenTilesPerWave = CubeWorkers / (ExpertTiles * Slices);
    static constexpr int WaveRows = TokenTile * TokenTilesPerWave;
    // Load four consecutive K panels together and preserve the FP32 accumulator order.
    static constexpr int LoadK = General ? 512 : 128;
    static constexpr int MadK = Replay || General ? 128 : 64;
    static constexpr int VectorRows = Replay ? WaveRows / CubeWorkers : (Large ? 8 : 4);
};

using ActiveConfig = GateConfig<GateMode::MOE_GATE_MODE>;

__aicore__ inline int RowStride(__gm__ Tensor* tensor)
{
    return tensor->strides[0] ? tensor->strides[0] : tensor->shapes[1];
}

} // namespace deepseek_v41_gate
#endif

#if defined(__DAV_CUBE__)
namespace deepseek_v41_gate {
using namespace pto;

struct InputStrides {
    int activation;
    int weight;
    int weight_rows = 0;
};

#ifdef MHC_PREFILL_GATE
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
#endif

template <typename Config>
struct CubeGate {
    static constexpr int Hidden = Config::Hidden;
    static constexpr int Experts = Config::Experts;
    static constexpr int Slices = Config::Slices;
    static constexpr int TokenTile = Config::TokenTile;
    static constexpr int ExpertTile = Config::ExpertTile;
    static constexpr int TokenTilesPerWave = Config::TokenTilesPerWave;
    static constexpr int LoadK = Config::LoadK;
    static constexpr int MadK = Config::MadK;
    static constexpr int SliceWidth = Hidden / Slices;
    static constexpr int Chunks = SliceWidth / LoadK;
    static constexpr int ExpertTiles = Config::ExpertTiles;
    static constexpr int PartialStride = Config::Replay ? Experts * Slices : Experts;
    static constexpr int ABytes = TokenTile * LoadK * sizeof(bfloat16_t);
    static constexpr int BBytes = ExpertTile * LoadK * sizeof(bfloat16_t);
    static constexpr int LeftBytes = TokenTile * MadK * sizeof(bfloat16_t);
    static constexpr int RightBytes = ExpertTile * MadK * sizeof(bfloat16_t);
    static constexpr bool DoubleOperandsFit = LeftBytes <= 32 * 1024 && RightBytes <= 32 * 1024;
    static constexpr int OperandSlots = DoubleOperandsFit ? 2 : 1;
    static constexpr int AccBytes = TokenTile * ExpertTile * sizeof(float);
    static constexpr bool StreamWeights = Slices < 8;
    static constexpr bool SplitOperandReady = Config::Large;
    static constexpr int WeightSlots = StreamWeights ? 2 : Chunks;
    static constexpr int AccSlots = Config::DoubleAccumulator ? 2 : (Config::Replay || StreamWeights ? 1 : 2);
    static_assert(2 * ABytes + WeightSlots * BBytes <= 512 * 1024);
    static_assert(OperandSlots * LeftBytes <= 64 * 1024);
    static_assert(OperandSlots * RightBytes <= 64 * 1024);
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
    template <bool Dense>
    using InStride = pto::Stride<1, 1, 1, Dense ? Hidden : -1, 1>;
    using InAShape = Shape<1, 1, 1, -1, LoadK>;
    template <bool Dense>
    using InA = GlobalTensor<bfloat16_t, InAShape, InStride<Dense>, Layout::ND>;
    using InBShape = Shape<1, 1, 1, ExpertTile, LoadK>;
    template <bool Dense>
    using InB = GlobalTensor<bfloat16_t, InBShape, InStride<Dense>, Layout::ND>;
    using OutShape = Shape<1, 1, 1, -1, ExpertTile>;
    using Out = GlobalTensor<float, OutShape, pto::Stride<1, 1, 1, PartialStride, 1>, Layout::ND>;

    template <bool Dense, int Slot, int WeightIndex, bool LoadWeight>
    static __aicore__ __attribute__((always_inline)) inline void Prefetch(
        __gm__ bfloat16_t* x, __gm__ bfloat16_t* weight, int rows, InputStrides strides)
    {
        A left(rows);
        TASSIGN(left, static_cast<uint64_t>(Slot * ABytes));
        InA<Dense> source(x, InAShape(1, 1, 1, rows, LoadK), InStride<Dense>(1, 1, 1, strides.activation, 1));
        GATE_SLOT_EVENT(wait_flag, PIPE_MTE1, PIPE_MTE2, Slot)
        TLOAD(left, source);
        if constexpr (SplitOperandReady) {
            GATE_SLOT_EVENT(set_flag, PIPE_MTE2, PIPE_MTE1, Slot)
        }
        if constexpr (LoadWeight) {
            B right;
            TASSIGN(right, static_cast<uint64_t>(2 * ABytes + WeightIndex * BBytes));
            if constexpr (Config::General) {
                using BShape = Shape<1, 1, 1, -1, LoadK>;
                GlobalTensor<bfloat16_t, BShape, InStride<Dense>, Layout::ND> weights(
                    weight, BShape(1, 1, 1, strides.weight_rows, LoadK),
                    InStride<Dense>(1, 1, 1, strides.weight, 1));
                TLOAD<TLoadL2Hint::NormalLastVictim>(right, weights);
            } else {
                InB<Dense> weights(weight, InBShape(), InStride<Dense>(1, 1, 1, strides.weight, 1));
                TLOAD<TLoadL2Hint::NormalLastVictim>(right, weights);
            }
        }
        if constexpr (SplitOperandReady) {
            if constexpr (Slot == 0) {
                set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
            } else {
                set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
            }
        } else {
            GATE_SLOT_EVENT(set_flag, PIPE_MTE2, PIPE_MTE1, Slot)
        }
    }

    template <int Fragment, int Slot, int OperandSlot, int AccSlot, bool First>
    static __aicore__ inline void IssueFragment(Acc& acc, A& lhs, BT& rhs, int rows)
    {
        constexpr uint16_t K = Fragment * MadK;
        Left left(rows);
        Right right;
        TASSIGN(left, static_cast<uint64_t>(OperandSlot * LeftBytes));
        TASSIGN(right, static_cast<uint64_t>(OperandSlot * RightBytes));
        if constexpr (LoadK == MadK) {
            GATE_SLOT_EVENT(wait_flag, PIPE_MTE2, PIPE_MTE1, Slot)
        }
        GATE_SLOT_EVENT(wait_flag, PIPE_M, PIPE_MTE1, OperandSlot)
        TEXTRACT(left, lhs, static_cast<uint16_t>(0), K);
        if constexpr (SplitOperandReady && Fragment == 0 && LoadK != MadK) {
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
        GATE_SLOT_EVENT(set_flag, PIPE_MTE1, PIPE_M, OperandSlot)
        GATE_SLOT_EVENT(wait_flag, PIPE_MTE1, PIPE_M, OperandSlot)
        if constexpr (First) {
            GATE_SLOT_EVENT(wait_flag, PIPE_FIX, PIPE_M, AccSlot)
            TMATMUL(acc, left, right);
        } else {
            TMATMUL_ACC(acc, acc, left, right);
        }
        GATE_SLOT_EVENT(set_flag, PIPE_M, PIPE_MTE1, OperandSlot)
    }

    template <int Slot, int WeightSlot, int AccSlot, bool First>
    static __aicore__ inline void Compute(Acc& acc, int rows)
    {
        A lhs(rows);
        BT rhs;
        TASSIGN(lhs, static_cast<uint64_t>(Slot * ABytes));
        TASSIGN(rhs, static_cast<uint64_t>(2 * ABytes + WeightSlot * BBytes));
        if constexpr (LoadK == MadK) {
            constexpr int OperandSlot = OperandSlots == 2 ? Slot : 0;
            IssueFragment<0, Slot, OperandSlot, AccSlot, First>(acc, lhs, rhs, rows);
        } else {
            constexpr int SecondOperandSlot = OperandSlots == 2 ? 1 : 0;
            GATE_SLOT_EVENT(wait_flag, PIPE_MTE2, PIPE_MTE1, Slot)
            IssueFragment<0, Slot, 0, AccSlot, First>(acc, lhs, rhs, rows);
            IssueFragment<1, Slot, SecondOperandSlot, AccSlot, false>(acc, lhs, rhs, rows);
            if constexpr (LoadK == 4 * MadK) {
                IssueFragment<2, Slot, 0, AccSlot, false>(acc, lhs, rhs, rows);
                IssueFragment<3, Slot, SecondOperandSlot, AccSlot, false>(acc, lhs, rhs, rows);
            }
        }
    }

    template <bool Dense, int Index, int WaveParity, int AccSlot, bool FirstWave>
    static __aicore__ inline void Step(
        Acc& acc, __gm__ bfloat16_t* x, __gm__ bfloat16_t* weight,
        int rows, __gm__ bfloat16_t* next_x, int next_rows, InputStrides strides)
    {
        constexpr int Slot = (WaveParity * Chunks + Index) % 2;
        Compute<Slot, Index, AccSlot, Index == 0>(acc, rows);
        if constexpr (Index + 2 < Chunks) {
            Prefetch<Dense, Slot, Index + 2, FirstWave>(x + (Index + 2) * LoadK,
                                                       weight + (Index + 2) * LoadK, rows, strides);
        } else if (next_rows > 0) {
            constexpr int NextK = (Index + 2 - Chunks) * LoadK;
            Prefetch<Dense, Slot, 0, false>(next_x + NextK, weight, next_rows, strides);
        }
    }

    template <bool Dense, int AccSlot>
    static __aicore__ inline void StreamChunks(
        Acc& acc, __gm__ bfloat16_t* x, __gm__ bfloat16_t* weight,
        int rows, __gm__ bfloat16_t* next_x, int next_rows, InputStrides strides)
    {
        static_assert(Chunks >= 4 && Chunks % 2 == 0);
        Compute<0, 0, AccSlot, true>(acc, rows);
        Prefetch<Dense, 0, 0, true>(x + 2 * LoadK, weight + 2 * LoadK, rows, strides);
        for (int k = 3 * LoadK; k < SliceWidth - LoadK; k += 2 * LoadK) {
            Compute<1, 1, AccSlot, false>(acc, rows);
            Prefetch<Dense, 1, 1, true>(x + k, weight + k, rows, strides);
            Compute<0, 0, AccSlot, false>(acc, rows);
            Prefetch<Dense, 0, 0, true>(x + k + LoadK, weight + k + LoadK, rows, strides);
        }
        Compute<1, 1, AccSlot, false>(acc, rows);
        Prefetch<Dense, 1, 1, true>(x + SliceWidth - LoadK, weight + SliceWidth - LoadK, rows, strides);
        Compute<0, 0, AccSlot, false>(acc, rows);
        if (next_rows > 0) {
            Prefetch<Dense, 0, 0, true>(next_x, weight, next_rows, strides);
        }
        Compute<1, 1, AccSlot, false>(acc, rows);
        if (next_rows > 0) {
            Prefetch<Dense, 1, 1, true>(next_x + LoadK, weight + LoadK, next_rows, strides);
        }
    }

    template <bool Dense, int WaveParity, int AccSlot, bool FirstWave>
    static __aicore__ inline void Wave(
        __gm__ bfloat16_t* x, __gm__ bfloat16_t* weight, __gm__ float* partials,
        int rows, __gm__ bfloat16_t* next_x, int next_rows, InputStrides strides)
    {
        Acc acc(rows, ExpertTile);
        TASSIGN(acc, static_cast<uint64_t>(AccSlot * AccBytes));
        if constexpr (StreamWeights) {
            StreamChunks<Dense, AccSlot>(acc, x, weight, rows, next_x, next_rows, strides);
        } else {
            Step<Dense, 0, WaveParity, AccSlot, FirstWave>(acc, x, weight, rows, next_x, next_rows, strides);
            Step<Dense, 1, WaveParity, AccSlot, FirstWave>(acc, x, weight, rows, next_x, next_rows, strides);
            Step<Dense, 2, WaveParity, AccSlot, FirstWave>(acc, x, weight, rows, next_x, next_rows, strides);
            Step<Dense, 3, WaveParity, AccSlot, FirstWave>(acc, x, weight, rows, next_x, next_rows, strides);
            Step<Dense, 4, WaveParity, AccSlot, FirstWave>(acc, x, weight, rows, next_x, next_rows, strides);
        }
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
        if constexpr (OperandSlots == 2) {
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        }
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
        if constexpr (OperandSlots == 2) {
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        }
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        if constexpr (AccSlots == 2) {
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
        }
    }

    template <bool Dense>
    static __aicore__ __attribute__((always_inline)) inline void Project(
        __gm__ bfloat16_t* x, __gm__ bfloat16_t* weight, __gm__ float* partials,
        int active, int input_rows, int plane_rows, int worker, InputStrides strides)
    {
        // With no waves, single-panel Replay cannot release the prefetch events.
        if (active <= 0) {
            return;
        }
        const int tiles = (active + TokenTile - 1) / TokenTile;
        PrimeEvents();

        const int load_rows = Config::Replay || plane_rows < input_rows ? plane_rows : input_rows;
        constexpr int panels_per_wave = TokenTilesPerWave;
        const int waves = (tiles + panels_per_wave - 1) / panels_per_wave;
        constexpr bool single_panel = Config::Replay && TokenTilesPerWave == 1;
        const int panel = single_panel ? 0 : worker / (ExpertTiles * Slices);
        const int column = (single_panel ? worker / Slices : worker / Slices % ExpertTiles) * ExpertTile;
        const int slice = worker % Slices;
        const int k = slice * SliceWidth;
        // Padded expert panels only participate in the wave rendezvous.
        const bool has_experts = Config::InputExperts == Experts || column < Config::InputExperts;
        auto* w = has_experts ? weight + column * strides.weight + k : weight;

        auto prime = [&](int row, int rows) __aicore__ {
            Prefetch<Dense, 0, 0, true>(x + row * strides.activation + k, w, rows, strides);
            Prefetch<Dense, 1, 1, true>(x + row * strides.activation + k + LoadK, w + LoadK, rows, strides);
        };
#ifdef MHC_PREFILL_GATE
        WaitHcRows<prefill_reuse::kPrefixReady>();
#endif
        if (has_experts && (single_panel || panel < tiles)) {
            const int row = panel * TokenTile;
            prime(row, load_rows - row < TokenTile ? load_rows - row : TokenTile);
        }
        for (int wave = 0; wave < waves; ++wave) {
            const int tile = wave * panels_per_wave + panel;
            if (has_experts && (single_panel || tile < tiles)) {
                const int row = tile * TokenTile;
                const int rows = load_rows - row < TokenTile ? load_rows - row : TokenTile;
                const int next_row = row + panels_per_wave * TokenTile;
                bool has_next = tile + panels_per_wave < tiles;
#ifdef MHC_PREFILL_GATE
                // Do not prefetch a second-half row across the HC handoff.
                if (wave + 1 == waves / 2)
                    has_next = false;
                if (wave == waves / 2) {
                    WaitHcRows<kProjectionInputReady>();
                    prime(row, rows);
                }
#endif
                const int next_rows = has_next ? (load_rows - next_row < TokenTile ? load_rows - next_row : TokenTile) : 0;
                auto* current_x = x + row * strides.activation + k;
                auto* next_x = next_rows > 0 ? x + next_row * strides.activation + k : (Config::Replay ? current_x : x);
                auto* output = Config::Replay ? partials + row * PartialStride + slice * Experts + column
                                               : partials + (slice * plane_rows + row) * Experts + column;
                if constexpr (StreamWeights) {
                    if constexpr (Config::DoubleAccumulator) {
                        // Alternate accumulators so the previous wave's FIX store
                        // overlaps this wave's first fragments.
                        if (wave % 2 == 0) {
                            Wave<Dense, 0, 0, false>(current_x, w, output, rows, next_x, next_rows, strides);
                        } else {
                            Wave<Dense, 0, 1, false>(current_x, w, output, rows, next_x, next_rows, strides);
                        }
                    } else {
                        Wave<Dense, 0, 0, false>(current_x, w, output, rows, next_x, next_rows, strides);
                    }
                } else if (wave == 0) {
                    Wave<Dense, 0, 0, true>(current_x, w, output, rows, next_x, next_rows, strides);
                } else if (wave % 2 == 0) {
                    Wave<Dense, 0, 0, false>(current_x, w, output, rows, next_x, next_rows, strides);
                } else {
                    Wave<Dense, 1, Config::Replay ? 0 : 1, false>(current_x, w, output, rows, next_x, next_rows, strides);
                }
            }
            ffts_cross_core_sync(PIPE_FIX, getFFTSMsg(0, 10));
            wait_flag_dev(PIPE_FIX, 10);
            if (wave > 0) {
                wait_intra_block(PIPE_FIX, Config::Consumed);
                if constexpr (Config::DualSplitKAiv) {
                    wait_intra_block(PIPE_FIX, Config::Consumed + 16);
                }
            }
            set_intra_block(PIPE_FIX, Config::Projected);
            if constexpr (Config::DualSplitKAiv) {
                set_intra_block(PIPE_FIX, Config::Projected + 16);
            }
        }
        DrainEvents();
    }

    static __aicore__ __attribute__((always_inline)) inline void ProjectGeneral(
        __gm__ bfloat16_t* x, __gm__ bfloat16_t* weight, __gm__ float* logits,
        int active, int input_rows, int experts, int worker, int workers, InputStrides strides)
    {
        if (active <= 0) {
            return;
        }
        const int row_tiles = (active + TokenTile - 1) / TokenTile;
        const int expert_tiles = (experts + ExpertTile - 1) / ExpertTile;
        PrimeEvents();
        for (int task = worker; task < row_tiles * expert_tiles; task += workers) {
            const int row = task / expert_tiles * TokenTile;
            const int column = task % expert_tiles * ExpertTile;
            const int rows = input_rows - row < TokenTile ? input_rows - row : TokenTile;
            strides.weight_rows = experts - column < ExpertTile ? experts - column : ExpertTile;
            auto* x_tile = x + row * strides.activation;
            auto* weight_tile = weight + column * strides.weight;
            Prefetch<false, 0, 0, true>(x_tile, weight_tile, rows, strides);
            Prefetch<false, 1, 1, true>(x_tile + LoadK, weight_tile + LoadK, rows, strides);
            Wave<false, 0, 0, false>(x_tile, weight_tile, logits + row * Experts + column,
                                    rows, x_tile, 0, strides);
        }
        DrainEvents();
    }

    static __aicore__ __attribute__((always_inline)) inline void RunGeneral(__gm__ int64_t* args)
    {
        auto activation = reinterpret_cast<__gm__ Tensor*>(args[0]);
        auto weight = reinterpret_cast<__gm__ Tensor*>(args[1]);
        auto logits = reinterpret_cast<__gm__ Tensor*>(args[2]);
        const int active = static_cast<int>(args[3]);
        const int input_rows = activation->shapes[0];
        const int load_rows = input_rows < logits->shapes[0] ? input_rows : logits->shapes[0];
        ProjectGeneral(TensorData<bfloat16_t>(activation), TensorData<bfloat16_t>(weight),
                       TensorData<float>(logits), active, load_rows, weight->shapes[0],
                       get_block_idx(args), get_block_num(args), {RowStride(activation), RowStride(weight)});
    }

    static __aicore__ __attribute__((always_inline)) inline void Run(__gm__ int64_t* args)
    {
        auto activation = reinterpret_cast<__gm__ Tensor*>(args[0]);
        auto weight = reinterpret_cast<__gm__ Tensor*>(args[1]);
        auto partials = reinterpret_cast<__gm__ Tensor*>(args[3]);
        auto* x = TensorData<bfloat16_t>(activation);
        auto* w = TensorData<bfloat16_t>(weight);
        auto* y = TensorData<float>(partials);
        const int active = static_cast<int>(args[6]);
        const int worker = get_block_idx(args);
        const int plane_rows = partials->shapes[0] / (Config::Replay ? 1 : Slices);
        if constexpr (Config::Replay && TokenTile == 96) {
            Project<true>(x, w, y, active, plane_rows, plane_rows, worker, {Hidden, Hidden});
        } else {
            const int input_rows = activation->shapes[0];
            const int activation_stride = RowStride(activation);
            const int weight_stride = RowStride(weight);
            if (activation_stride == Hidden && weight_stride == Hidden) {
                Project<true>(x, w, y, active, input_rows, plane_rows, worker, {Hidden, Hidden});
            } else {
                Project<false>(x, w, y, active, input_rows, plane_rows, worker,
                               {activation_stride, weight_stride});
            }
        }
    }
};

} // namespace deepseek_v41_gate

#ifndef MHC_PREFILL_GATE
extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
    using namespace deepseek_v41_gate;
    const auto saved_ctrl = get_ctrl();
    set_atomic_none();
    set_ctrl(sbitset0(get_ctrl(), pto::MAD_MODE_BIT));
    if constexpr (ActiveConfig::General) {
        CubeGate<ActiveConfig>::RunGeneral(args);
    } else {
        CubeGate<ActiveConfig>::Run(args);
    }
    pipe_barrier(PIPE_ALL);
    set_ctrl(saved_ctrl);
}
#endif

#elif defined(__DAV_VEC__)

namespace deepseek_v41_gate_math {
using namespace pto;

constexpr int Experts = deepseek_v41_gate::ActiveConfig::Experts;
constexpr int InputExperts = deepseek_v41_gate::ActiveConfig::InputExperts;
constexpr int Routes = deepseek_v41_gate::ActiveConfig::Routes;
constexpr int RoutePitch = deepseek_v41_gate::ActiveConfig::RoutePitch;
constexpr uint16_t RouteBits = 3;
constexpr int Lanes = 64;

template <typename T, int R, int C, PadValue Pad = PadValue::Null>
using Vec = Tile<TileType::Vec, T, R, C, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, Pad>;

template <int Rows, bool TokenMajor, int Slices = 8>
using PartialTile = Vec<float, TokenMajor ? Rows : Slices,
                        TokenMajor ? Slices * Experts : Rows * Experts>;
template <int Rows> using ScoreTile = Vec<float, Rows, Experts>;
template <int Rows> using PairTile = Vec<float, Rows, 2 * Experts>;
template <int Rows> using IndexTile = Vec<int32_t, Rows, RoutePitch>;
template <int Rows> using WeightTile = Vec<float, Rows, RoutePitch>;

template <int Rows, bool TokenMajor, int Slices = 8>
__tf__ __aicore__ inline void Score(
    typename PartialTile<Rows, TokenMajor, Slices>::TileDType __in__ raw_tile,
    typename ScoreTile<Rows>::TileDType __in__ bias_tile,
    typename ScoreTile<Rows>::TileDType __out__ unbiased_tile,
    typename ScoreTile<Rows>::TileDType __out__ biased_tile, int expert_count = InputExperts)
{
    auto raw = (__ubuf__ float*)__cce_get_tile_ptr(raw_tile);
    auto bias = (__ubuf__ float*)__cce_get_tile_ptr(bias_tile);
    auto unbiased = (__ubuf__ float*)__cce_get_tile_ptr(unbiased_tile);
    auto biased = (__ubuf__ float*)__cce_get_tile_ptr(biased_tile);
    constexpr uint16_t RowGroups = TokenMajor ? Rows : 1;
    constexpr uint16_t Segments = Rows * Experts / Lanes / RowGroups;
    constexpr uint16_t SliceStride = TokenMajor ? Experts : Rows * Experts;
    __VEC_SCOPE__ {
        MaskReg all = pset_b32(PAT_ALL);
        RegTensor<float> zero, one;
        vdup(zero, 0.0f, all, MODE_ZEROING);
        vdup(one, 1.0f, all, MODE_ZEROING);
        for (uint16_t row = 0; row < RowGroups; ++row) {
            for (uint16_t segment = 0; segment < Segments; ++segment) {
                const uint16_t offset = (row * Segments + segment) * Lanes;
                const uint16_t raw_offset = TokenMajor ? row * Slices * Experts + segment * Lanes : offset;
                RegTensor<float> sum, part, bias_values;
                vlds(sum, raw, raw_offset, NORM);
#pragma unroll
                for (uint16_t slice = 1; slice < static_cast<uint16_t>(Slices); ++slice) {
                    vlds(part, raw, raw_offset + slice * SliceStride, NORM);
                    vadd(sum, sum, part, all, MODE_ZEROING);
                }
                vlds(bias_values, bias, offset, NORM);
                auto tail = SqrtSoftplus(sum.reg, zero.reg, one.reg, all);
                vsts(tail, unbiased, offset, NORM_B32, all);
                vadd(tail, tail, bias_values, all, MODE_ZEROING);
                if constexpr (deepseek_v41_gate::ActiveConfig::General) {
                    const int remaining = expert_count - segment * Lanes;
                    if (remaining < Lanes) {
                        uint32_t active_lanes = remaining > 0 ? remaining : 0;
                        const MaskReg real_experts = CreatePredicate<float>(active_lanes);
                        RegTensor<float> minimum;
                        vdup(minimum, -__builtin_inff(), all, MODE_ZEROING);
                        vsel(tail, tail, minimum, real_experts);
                    }
                } else if constexpr (InputExperts != Experts) {
                    if (segment + 1 == Segments) {
                        uint32_t active_lanes = InputExperts % Lanes;
                        const MaskReg real_experts = CreatePredicate<float>(active_lanes);
                        RegTensor<float> minimum;
                        vdup(minimum, -__builtin_inff(), all, MODE_ZEROING);
                        vsel(tail, tail, minimum, real_experts);
                    }
                }
                vsts(tail, biased, offset, NORM_B32, all);
            }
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
__tf__ __aicore__ inline void ScoreLargeShared(
    typename PartialTile<Rows, false, 2>::TileDType __in__ raw_tile,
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

template <int Rows, bool PrefetchRunHead = false>
__tf__ __aicore__ inline void Select(
    typename PairTile<Rows>::TileDType __in__ runs_tile, typename ScoreTile<Rows>::TileDType __in__ unbiased_tile,
    typename IndexTile<Rows>::TileDType __out__ indices_tile, typename WeightTile<Rows>::TileDType __out__ weights_tile,
    int valid_rows, int topk)
{
    static_assert(!PrefetchRunHead || Rows * RoutePitch == Lanes);
    auto runs = (__ubuf__ float*)__cce_get_tile_ptr(runs_tile);
    auto pair_ids = (__ubuf__ uint32_t*)__cce_get_tile_ptr(runs_tile);
    auto unbiased = (__ubuf__ float*)__cce_get_tile_ptr(unbiased_tile);
    auto indices = (__ubuf__ uint32_t*)__cce_get_tile_ptr(indices_tile);
    auto weights = (__ubuf__ float*)__cce_get_tile_ptr(weights_tile);
    __VEC_SCOPE__ {
        MaskReg all = pset_b32(PAT_ALL), live;
        uint32_t valid_lanes = valid_rows * RoutePitch;
        // Always predicate by valid_rows: on the last partial tile of Large mode
        // (active_tokens % 8 != 0), padding rows in partials can hold uninitialized
        // NaN values that cause vcgmax/vcmp_eq to miss and vgather2 to read UB OOB.
        MaskReg active = CreatePredicate<uint32_t>(valid_lanes);
        RegTensor<uint32_t> lane, token, run, route_mask, selected, rank_values;
        RegTensor<float> zero;
        vci((vector_s32&)lane, 0, INC_ORDER);
        vshrs(token, lane, RouteBits, all, MODE_ZEROING);
        vdup(route_mask, static_cast<uint32_t>(RoutePitch - 1), all, MODE_ZEROING);
        vand(run, lane, route_mask, all, MODE_ZEROING);
        constexpr int RunsPerHalf = Experts / Lanes;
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
        if constexpr (PrefetchRunHead) {
            RegTensor<uint32_t> next_first, next_second;
            vadds(next_first, first, static_cast<uint32_t>(2), live, MODE_ZEROING);
            vadds(next_second, second, static_cast<uint32_t>(2), live, MODE_ZEROING);
            vgather2(queued0, runs, next_first, live);
            vgather2(queued1, runs, next_second, live);
        }
        vdup(selected, static_cast<uint32_t>(0), all, MODE_ZEROING);

        const uint16_t count = Routes > 0 ? Routes : topk;
        // Merge the sort32 runs. Lower physical offsets win a tie.
#pragma unroll
        for (uint16_t rank = 0; rank < count; ++rank) {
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

            if (rank + 1 < count) {
                MaskReg winning, low, advance0, advance1;
                RegTensor<uint32_t> next;
                vcmp_eq(winning, head, choice, live);
                vadds(next, choice, static_cast<uint32_t>(2), winning, MODE_ZEROING);
                if constexpr (PrefetchRunHead) {
                    pnot(low, high, live);
                    pand(advance0, winning, low, live);
                    pand(advance1, winning, high, live);
                    vsel(first, next, first, advance0);
                    vsel(second, next, second, advance1);
                    vsel(score0, queued0, score0, advance0);
                    vsel(score1, queued1, score1, advance1);
                    if (rank + 2 < count) {
                        RegTensor<uint32_t> future;
                        RegTensor<float> future_score;
                        vadds(future, choice, static_cast<uint32_t>(4), winning, MODE_ZEROING);
                        vgather2(future_score, runs, future, winning);
                        vsel(queued0, future_score, queued0, advance0);
                        vsel(queued1, future_score, queued1, advance1);
                    }
                } else {
                    RegTensor<float> next_score;
                    vgather2(next_score, runs, next, winning);
                    pnot(low, high, live);
                    pand(advance0, winning, low, live);
                    pand(advance1, winning, high, live);
                    vsel(first, next, first, advance0);
                    vsel(score0, next_score, score0, advance0);
                    vsel(second, next, second, advance1);
                    vsel(score1, next_score, score1, advance1);
                }
            }
        }

        RegTensor<uint32_t> score_index, distance, shuffle;
        RegTensor<float> value, sum, shuffled;
        vsts(selected, indices, 0, NORM_B32, all);
        vmuls(score_index, token, static_cast<uint32_t>(Experts), all, MODE_ZEROING);
        vadd(score_index, score_index, selected, all, MODE_ZEROING);
        MaskReg selected_slots;
        if constexpr (RunsPerHalf != Routes) {
            vdup(rank_values, static_cast<uint32_t>(count), all, MODE_ZEROING);
            vcmp_lt(selected_slots, run, rank_values, active);
        } else {
            selected_slots = live;
        }
        vgather2(value, unbiased, score_index, selected_slots);
        vdup(zero, 0.0f, all, MODE_ZEROING);
        vsel(value, value, zero, selected_slots);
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
using deepseek_v41_gate::RowStride;
using deepseek_v41_gate::TensorData;

template <typename T, int R, int C>
using Global = GlobalTensor<T, Shape<1, 1, 1, R, C>, pto::Stride<1, 1, 1, -1, 1>, Layout::ND>;

template <typename Config>
struct VectorWorkspace {
    static constexpr uint64_t ScoreBytes = Config::VectorRows * Config::Experts * sizeof(float);
    static constexpr uint64_t PartialBytes = Config::Slices * ScoreBytes;
    static constexpr uint64_t RegisterStoreBytes = Lanes * sizeof(float);
    static constexpr uint64_t IdAddress = 0;
    static constexpr uint64_t TokenBiasAddress = IdAddress + ScoreBytes;
    static constexpr uint64_t ScoreAddress = TokenBiasAddress + ScoreBytes;
    static constexpr uint64_t BiasedAddress = ScoreAddress + ScoreBytes;
    static constexpr uint64_t PairAddress = BiasedAddress + ScoreBytes;
    static constexpr uint64_t SharedBiasAddress = PairAddress + 2 * ScoreBytes;
    static constexpr uint64_t ScratchAddress = SharedBiasAddress + ScoreBytes;
    static constexpr uint64_t PartialAddress = ScratchAddress + (Config::Replay ? RegisterStoreBytes : 0);
    static constexpr uint64_t IndexAddress = ScratchAddress + (Config::Replay ? 0 : PartialBytes);
    static constexpr uint64_t WeightAddress = ScratchAddress + PartialBytes + RegisterStoreBytes;
    static constexpr uint64_t OneRowAddress = WeightAddress + RegisterStoreBytes;
    static constexpr uint64_t SecondPartialAddress = OneRowAddress + Config::Experts * sizeof(float);
    static constexpr uint64_t SecondBiasAddress = SecondPartialAddress + PartialBytes;
    template <int Slot>
    static constexpr uint64_t RawSlot = Slot == 0 ? PartialAddress : SecondPartialAddress;
    template <int Slot>
    static constexpr uint64_t BiasSlot = Slot == 0 ? TokenBiasAddress : SecondBiasAddress;
    static_assert(SecondPartialAddress <= 192 * 1024);
    static_assert(!Config::Large || SecondBiasAddress + ScoreBytes <= 192 * 1024);
};

template <typename Config>
__aicore__ __attribute__((always_inline)) inline void InitExpertIds()
{
    constexpr int Rows = Config::VectorRows;
    constexpr int Experts = Config::Experts;
    using Workspace = VectorWorkspace<Config>;
    Vec<uint32_t, 1, Experts> range(1, Experts);
    Vec<uint32_t, Rows, Experts> ids(Rows, Experts);
    TASSIGN(range, Workspace::TokenBiasAddress);
    TASSIGN(ids, Workspace::IdAddress);
    TCI<decltype(range), uint32_t, 0>(range, 0);
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    TCOLEXPAND(ids, range);
}

template <int Routes, int Rows>
__aicore__ __attribute__((always_inline)) inline void StoreRouteRows(
    __gm__ int32_t* indices, __gm__ float* weights, IndexTile<Rows>& route_indices, WeightTile<Rows>& route_weights,
    int row, int valid, int index_stride, int weight_stride, int topk)
{
    const auto shape = Shape<1, 1, 1, -1, Routes>(1, 1, 1, valid, topk);
    Global<int32_t, -1, Routes> out_i(
        indices + row * index_stride, shape,
        pto::Stride<1, 1, 1, -1, 1>(1, 1, 1, index_stride, 1));
    Global<float, -1, Routes> out_w(
        weights + row * weight_stride, shape,
        pto::Stride<1, 1, 1, -1, 1>(1, 1, 1, weight_stride, 1));
    TSTORE(out_i, route_indices);
    TSTORE(out_w, route_weights);
}

template <typename Config>
__aicore__ __attribute__((always_inline)) inline void LoadSharedBias(
    ScoreTile<Config::VectorRows>& shared_bias, __gm__ float* bias)
{
    constexpr int Experts = Config::Experts;
    constexpr int InputExperts = Config::InputExperts;
    ScoreTile<1> one_row(1, InputExperts);
    TASSIGN(one_row, VectorWorkspace<Config>::OneRowAddress);
    Global<float, 1, InputExperts> input(
        bias, Shape<1, 1, 1, 1, InputExperts>(), pto::Stride<1, 1, 1, -1, 1>(1, 1, 1, InputExperts, 1));
    TLOAD(one_row, input);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if constexpr (InputExperts == Experts) {
        TCOLEXPAND(shared_bias, one_row);
    } else {
        Vec<float, 1, Experts, PadValue::Zero> padded(1, Experts);
        TASSIGN(padded, VectorWorkspace<Config>::OneRowAddress);
        TFILLPAD<pto::TFillPadMode::InPlace>(padded, one_row);
        TCOLEXPAND(shared_bias, padded);
    }
}

template <typename Config, typename BiasTile>
__aicore__ __attribute__((always_inline)) inline void LoadTokenBias(
    BiasTile& tile, __gm__ float* bias, int row, int bias_rows, int bias_stride)
{
    constexpr int Rows = Config::VectorRows;
    constexpr int Experts = Config::Experts;
    // Missing token rows contribute zero correction. Expert masking is separate.
    constexpr auto BiasPad = PadValue::Zero;
    using Workspace = VectorWorkspace<Config>;
    const int remaining = bias_rows > row ? bias_rows - row : 0;
    const int bias_valid = remaining < Rows ? remaining : Rows;
    if (bias_valid > 0) {
        ScoreTile<Rows> loaded(bias_valid, Experts);
        TASSIGN(loaded, Workspace::TokenBiasAddress);
        Global<float, -1, Experts> source(
            bias + row * bias_stride, Shape<1, 1, 1, -1, Experts>(1, 1, 1, bias_valid, Experts),
            pto::Stride<1, 1, 1, -1, 1>(1, 1, 1, bias_stride, 1));
        TLOAD(loaded, source);
        if constexpr (Config::Replay) {
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
            Vec<float, Rows, Experts, BiasPad> padded(Rows, Experts);
            TASSIGN(padded, Workspace::TokenBiasAddress);
            TFILLPAD<pto::TFillPadMode::InPlace>(padded, loaded);
            TMOV(tile, padded);
        } else {
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            if (bias_valid < Rows) {
                Vec<float, Rows, Experts, BiasPad> padded(Rows, Experts);
                TASSIGN(padded, Workspace::TokenBiasAddress);
                TFILLPAD<pto::TFillPadMode::InPlace>(padded, loaded);
            }
        }
    } else {
        if constexpr (!Config::Replay) {
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }
        TEXPANDS(tile, 0.0f);
    }
}

template <typename Config>
__aicore__ __attribute__((always_inline)) inline void SortAndStoreRoutes(
    ScoreTile<Config::VectorRows>& scores, ScoreTile<Config::VectorRows>& biased,
    __gm__ int32_t* indices, __gm__ float* weights, int row, int valid, int index_stride, int weight_stride,
    int topk = Config::Routes)
{
    constexpr int Rows = Config::VectorRows;
    constexpr int Experts = Config::Experts;
    constexpr int Routes = Config::Routes;
    constexpr int ScoreElements = Rows * Experts;
    using Workspace = VectorWorkspace<Config>;
    Vec<float, 1, ScoreElements> flat_biased(1, ScoreElements);
    Vec<uint32_t, 1, ScoreElements> flat_ids(1, ScoreElements);
    Vec<float, 1, 2 * ScoreElements> flat_pairs(1, 2 * ScoreElements);
    TASSIGN(flat_biased, Workspace::BiasedAddress);
    TASSIGN(flat_ids, Workspace::IdAddress);
    TASSIGN(flat_pairs, Workspace::PairAddress);
    TSORT32(flat_pairs, flat_biased, flat_ids);

    PairTile<Rows> pairs(Rows, 2 * Experts);
    IndexTile<Rows> output_indices(Rows, topk);
    WeightTile<Rows> output_weights(Rows, topk);
    TASSIGN(pairs, Workspace::PairAddress);
    TASSIGN(output_indices, Workspace::IndexAddress);
    TASSIGN(output_weights, Workspace::WeightAddress);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    output_indices.SetValidShape(valid, topk);
    output_weights.SetValidShape(valid, topk);
    Select<Rows, Config::Large>(
        pairs.data(), scores.data(), output_indices.data(), output_weights.data(), valid, topk);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    StoreRouteRows<Routes, Rows>(
        indices, weights, output_indices, output_weights, row, valid, index_stride, weight_stride, topk);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
}

template <int Rows>
__aicore__ __attribute__((always_inline)) inline void LoadGeneralScoreTile(
    uint64_t address, __gm__ float* source, int rows, int experts, int stride)
{
    ScoreTile<Rows> loaded(rows, experts);
    TASSIGN(loaded, address);
    Global<float, -1, -1> input(
        source, Shape<1, 1, 1, -1, -1>(1, 1, 1, rows, experts),
        pto::Stride<1, 1, 1, -1, 1>(1, 1, 1, stride, 1));
    TLOAD(loaded, input);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (rows != Rows || experts != Experts) {
        Vec<float, Rows, Experts, PadValue::Zero> padded(Rows, Experts);
        TASSIGN(padded, address);
        TFILLPAD<pto::TFillPadMode::InPlace>(padded, loaded);
    }
}

template <typename Config>
__aicore__ __attribute__((always_inline)) inline void RouteGeneral(
    __gm__ float* bias, __gm__ float* logits, __gm__ int32_t* indices, __gm__ float* weights,
    int active, int experts, int bias_rows, int topk, int worker, int workers,
    int bias_stride, int index_stride, int weight_stride)
{
    if (active <= 0) {
        return;
    }
    constexpr int Rows = Config::VectorRows;
    using Workspace = VectorWorkspace<Config>;

    InitExpertIds<Config>();
    ScoreTile<Rows> route_bias(Rows, Experts);
    ScoreTile<Rows> scores(Rows, Experts), biased(Rows, Experts);
    PartialTile<Rows, true, 1> raw(Rows, Experts);
    TASSIGN(route_bias, Workspace::SharedBiasAddress);
    TASSIGN(scores, Workspace::ScoreAddress);
    TASSIGN(biased, Workspace::BiasedAddress);
    TASSIGN(raw, Workspace::PartialAddress);

    if (bias_rows == 1) {
        LoadGeneralScoreTile<1>(Workspace::OneRowAddress, bias, 1, experts, bias_stride);
        ScoreTile<1> one_row(1, Experts);
        TASSIGN(one_row, Workspace::OneRowAddress);
        TCOLEXPAND(route_bias, one_row);
    }
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    for (int row = worker * Rows; row < active; row += workers * Rows) {
        const int valid = active - row < Rows ? active - row : Rows;
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        LoadGeneralScoreTile<Rows>(Workspace::PartialAddress, logits + row * Experts, valid, experts, Experts);
        if (bias_rows != 1) {
            if (row < bias_rows) {
                const int bias_valid = bias_rows - row < valid ? bias_rows - row : valid;
                LoadGeneralScoreTile<Rows>(
                    Workspace::SharedBiasAddress, bias + row * bias_stride, bias_valid, experts, bias_stride);
            } else {
                TEXPANDS(route_bias, 0.0f);
            }
        }
        Score<Rows, true, 1>(raw.data(), route_bias.data(), scores.data(), biased.data(), experts);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        SortAndStoreRoutes<Config>(
            scores, biased, indices, weights, row, valid, index_stride, weight_stride, topk);
    }
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
}

template <typename Config, int Slot, bool SharedBias>
__aicore__ __attribute__((always_inline)) inline void PrefetchLargeTile(
    __gm__ float* partials, __gm__ float* bias, int row, int plane_rows, int bias_rows, int bias_stride)
{
    constexpr int Rows = Config::VectorRows;
    constexpr int Experts = Config::Experts;
    constexpr int Slices = Config::Slices;
    constexpr int ScoreElements = Rows * Experts;
    using Workspace = VectorWorkspace<Config>;
    const auto stride = pto::Stride<1, 1, 1, -1, 1>(1, 1, 1, plane_rows * Experts, 1);
    auto* source = partials + row * Experts;
    GATE_SLOT_EVENT(wait_flag, PIPE_V, PIPE_MTE2, Slot)
    if (plane_rows - row >= Rows) {
        PartialTile<Rows, false, Slices> raw(Slices, ScoreElements);
        TASSIGN(raw, Workspace::template RawSlot<Slot>);
        Global<float, Slices, ScoreElements> input(
            source, Shape<1, 1, 1, Slices, ScoreElements>(), stride);
        TLOAD(raw, input);
    } else {
        const int columns = (plane_rows - row) * Experts;
        PartialTile<Rows, false, Slices> raw(Slices, columns);
        TASSIGN(raw, Workspace::template RawSlot<Slot>);
        Global<float, Slices, -1> input(
            source, Shape<1, 1, 1, Slices, -1>(1, 1, 1, Slices, columns), stride);
        TLOAD(raw, input);
    }
    if constexpr (!SharedBias) {
        if (row < bias_rows) {
            const int rows = bias_rows - row < Rows ? bias_rows - row : Rows;
            ScoreTile<Rows> token_bias(rows, Experts);
            TASSIGN(token_bias, Workspace::template BiasSlot<Slot>);
            Global<float, -1, Experts> bias_input(
                bias + row * bias_stride, Shape<1, 1, 1, -1, Experts>(1, 1, 1, rows, Experts),
                pto::Stride<1, 1, 1, -1, 1>(1, 1, 1, bias_stride, 1));
            TLOAD(token_bias, bias_input);
        }
    }
    GATE_SLOT_EVENT(set_flag, PIPE_MTE2, PIPE_V, Slot)
}

template <typename Config, int Slot, bool SharedBias>
__aicore__ __attribute__((always_inline)) inline void ScoreLargeTile(
    __gm__ int32_t* indices, __gm__ float* weights, int row, int valid, int plane_rows,
    int bias_rows, int index_stride, int weight_stride)
{
    constexpr int Rows = Config::VectorRows;
    constexpr int Experts = Config::Experts;
    constexpr int Slices = Config::Slices;
    constexpr int ScoreElements = Rows * Experts;
    using Workspace = VectorWorkspace<Config>;
    PartialTile<Rows, false, Slices> raw(Slices, ScoreElements);
    ScoreTile<Rows> scores(Rows, Experts), biased(Rows, Experts);
    TASSIGN(raw, Workspace::template RawSlot<Slot>);
    TASSIGN(scores, Workspace::ScoreAddress);
    TASSIGN(biased, Workspace::BiasedAddress);

    GATE_SLOT_EVENT(wait_flag, PIPE_MTE2, PIPE_V, Slot)
    if (plane_rows - row < Rows) {
        PartialTile<Rows, false, Slices> loaded(Slices, (plane_rows - row) * Experts);
        Vec<float, Slices, ScoreElements, PadValue::Zero> padded(Slices, ScoreElements);
        TASSIGN(loaded, Workspace::template RawSlot<Slot>);
        TASSIGN(padded, Workspace::template RawSlot<Slot>);
        TFILLPAD<pto::TFillPadMode::InPlace>(padded, loaded);
    }
    if constexpr (SharedBias) {
        ScoreTile<1> shared_bias(1, Experts);
        TASSIGN(shared_bias, Workspace::OneRowAddress);
        ScoreLargeShared<Rows>(raw.data(), shared_bias.data(), scores.data(), biased.data());
    } else {
        ScoreTile<Rows> token_bias(Rows, Experts);
        TASSIGN(token_bias, Workspace::template BiasSlot<Slot>);
        if (row >= bias_rows) {
            TEXPANDS(token_bias, 0.0f);
        } else if (bias_rows - row < Rows) {
            ScoreTile<Rows> loaded(bias_rows - row, Experts);
            Vec<float, Rows, Experts, PadValue::Zero> padded(Rows, Experts);
            TASSIGN(loaded, Workspace::template BiasSlot<Slot>);
            TASSIGN(padded, Workspace::template BiasSlot<Slot>);
            TFILLPAD<pto::TFillPadMode::InPlace>(padded, loaded);
        }
        Score<Rows, false, Slices>(raw.data(), token_bias.data(), scores.data(), biased.data());
    }
    GATE_SLOT_EVENT(set_flag, PIPE_V, PIPE_MTE2, Slot)
    SortAndStoreRoutes<Config>(scores, biased, indices, weights, row, valid, index_stride, weight_stride);
}

template <typename Config, bool SharedBias>
__aicore__ __attribute__((always_inline)) inline void RouteLarge(
    __gm__ float* bias, __gm__ float* partials, __gm__ int32_t* indices, __gm__ float* weights,
    int active, int plane_rows, int bias_rows, int worker, int bias_stride, int index_stride, int weight_stride)
{
    constexpr int Rows = Config::VectorRows;
    constexpr int RowsPerWorker = Config::WaveRows / (Config::CubeWorkers * 2);
    static_assert(RowsPerWorker % (2 * Rows) == 0);
    if constexpr (SharedBias) {
        constexpr int Experts = Config::Experts;
        ScoreTile<1> shared_bias(1, Experts);
        TASSIGN(shared_bias, VectorWorkspace<Config>::OneRowAddress);
        Global<float, 1, Experts> input(
            bias, Shape<1, 1, 1, 1, Experts>(), pto::Stride<1, 1, 1, -1, 1>(1, 1, 1, Experts, 1));
        TLOAD(shared_bias, input);
    }
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    const int waves = (active + Config::WaveRows - 1) / Config::WaveRows;
    for (int wave = 0; wave < waves; ++wave) {
        wait_intra_block(PIPE_MTE2, Config::Projected);
        const int first = wave * Config::WaveRows + worker * RowsPerWorker;
        const int end = first + RowsPerWorker < active ? first + RowsPerWorker : active;
        if (first < end) {
            PrefetchLargeTile<Config, 0, SharedBias>(partials, bias, first, plane_rows, bias_rows, bias_stride);
            // Alternate buffers so MTE2 loads the next tile while Vec ranks the current one.
            for (int row = first; row < end; row += 2 * Rows) {
                const int next = row + Rows;
                if (next < end) {
                    PrefetchLargeTile<Config, 1, SharedBias>(partials, bias, next, plane_rows, bias_rows, bias_stride);
                }
                const int valid = end - row < Rows ? end - row : Rows;
                ScoreLargeTile<Config, 0, SharedBias>(
                    indices, weights, row, valid, plane_rows, bias_rows, index_stride, weight_stride);
                if (next < end) {
                    const int after = next + Rows;
                    if (after < end) {
                        PrefetchLargeTile<Config, 0, SharedBias>(partials, bias, after, plane_rows, bias_rows, bias_stride);
                    }
                    const int next_valid = end - next < Rows ? end - next : Rows;
                    ScoreLargeTile<Config, 1, SharedBias>(
                        indices, weights, next, next_valid, plane_rows, bias_rows, index_stride, weight_stride);
                }
            }
        }
        if (wave + 1 < waves) {
            set_intra_block(PIPE_MTE3, Config::Consumed);
        }
    }
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
}

template <typename Config>
__aicore__ __attribute__((always_inline)) inline void Route(
    __gm__ float* bias, __gm__ float* partials, __gm__ int32_t* indices, __gm__ float* weights,
    int active, int plane_rows, int bias_rows, int worker, int bias_stride, int index_stride,
    int weight_stride)
{
    if (active <= 0) {
        return;
    }
    constexpr int Rows = Config::VectorRows;
    constexpr int Experts = Config::Experts;
    constexpr int Slices = Config::Slices;
    constexpr int wave_rows = Config::WaveRows;
    constexpr int PartialColumns = Slices * Experts;
    constexpr int ScoreElements = Rows * Experts;
    using Workspace = VectorWorkspace<Config>;

    InitExpertIds<Config>();
    if constexpr (Config::Large) {
        if (bias_rows == 1) {
            RouteLarge<Config, true>(bias, partials, indices, weights, active, plane_rows,
                                     bias_rows, worker, bias_stride, index_stride, weight_stride);
        } else {
            RouteLarge<Config, false>(bias, partials, indices, weights, active, plane_rows,
                                      bias_rows, worker, bias_stride, index_stride, weight_stride);
        }
    } else {
        const bool use_shared_bias = Config::SharedBiasOnly || bias_rows == 1;
        ScoreTile<Rows> shared_bias(Rows, Experts);
        TASSIGN(shared_bias, Workspace::SharedBiasAddress);
        if (use_shared_bias) {
            LoadSharedBias<Config>(shared_bias, bias);
        }
        if constexpr (!Config::Replay) {
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        }

        PartialTile<Rows, Config::Replay, Slices> raw(Config::Replay ? Rows : Slices,
                                                      Config::Replay ? PartialColumns : ScoreElements);
        ScoreTile<Rows> scores(Rows, Experts), biased(Rows, Experts);
        constexpr auto BiasPad = Config::Replay ? PadValue::Zero : PadValue::Null;
        Vec<float, Rows, Experts, BiasPad> route_bias(Rows, Experts);
        TASSIGN(raw, Workspace::PartialAddress);
        TASSIGN(scores, Workspace::ScoreAddress);
        TASSIGN(biased, Workspace::BiasedAddress);
        if constexpr (Config::Replay) {
            // Token bias can use the pair tile until sorting starts.
            const uint64_t bias_address = use_shared_bias ? Workspace::SharedBiasAddress : Workspace::PairAddress;
            TASSIGN(route_bias, bias_address);
        } else {
            TASSIGN(route_bias, Workspace::TokenBiasAddress);
        }

        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        const int waves = (active + wave_rows - 1) / wave_rows;
        for (int wave = 0; wave < waves; ++wave) {
            wait_intra_block(PIPE_MTE2, 4);
            if (wave + 1 < waves) {
                set_intra_block(PIPE_MTE2, 5);
            }
            const int row = wave * wave_rows + worker * Rows;
            if (row >= active) {
                continue;
            }
            const int physical_rows = Config::Replay && plane_rows - row < Rows ? plane_rows - row : Rows;
            const int valid = active - row < Rows ? active - row : Rows;

            if constexpr (Config::Replay) {
                const auto partial_stride = pto::Stride<1, 1, 1, -1, 1>(1, 1, 1, PartialColumns, 1);
                auto partial_rows = partials + row * PartialColumns;
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
                if (physical_rows == Rows) {
                    Global<float, Rows, PartialColumns> input(
                        partial_rows, Shape<1, 1, 1, Rows, PartialColumns>(), partial_stride);
                    TLOAD(raw, input);
                } else {
                    PartialTile<Rows, true> loaded(physical_rows, PartialColumns);
                    TASSIGN(loaded, Workspace::PartialAddress);
                    Global<float, -1, PartialColumns> input(
                        partial_rows, Shape<1, 1, 1, -1, PartialColumns>(1, 1, 1, physical_rows, PartialColumns),
                        partial_stride);
                    TLOAD(loaded, input);
                }
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                if (!use_shared_bias) {
                    LoadTokenBias<Config>(route_bias, bias, row, bias_rows, bias_stride);
                }
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                if (physical_rows < Rows) {
                    PartialTile<Rows, true> loaded(physical_rows, PartialColumns);
                    Vec<float, Rows, PartialColumns, PadValue::Zero> padded(Rows, PartialColumns);
                    TASSIGN(loaded, Workspace::PartialAddress);
                    TASSIGN(padded, Workspace::PartialAddress);
                    TFILLPAD<pto::TFillPadMode::InPlace>(padded, loaded);
                }
                Score<Rows, true>(raw.data(), route_bias.data(), scores.data(), biased.data());
            } else {
                Global<float, Slices, ScoreElements> source(
                    partials + row * Experts, Shape<1, 1, 1, Slices, ScoreElements>(),
                    pto::Stride<1, 1, 1, -1, 1>(1, 1, 1, plane_rows * Experts, 1));
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
                TLOAD(raw, source);
                if (!use_shared_bias) {
                    LoadTokenBias<Config>(route_bias, bias, row, bias_rows, bias_stride);
                    Score<Rows, false, Slices>(raw.data(), route_bias.data(), scores.data(), biased.data());
                } else {
                    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                    Score<Rows, false, Slices>(raw.data(), shared_bias.data(), scores.data(), biased.data());
                }
            }

            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
            SortAndStoreRoutes<Config>(
                scores, biased, indices, weights, row, valid, index_stride, weight_stride);
        }
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    }
}
} // namespace deepseek_v41_gate_aiv

#ifndef MHC_PREFILL_GATE
extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
    using namespace deepseek_v41_gate;
    const auto saved_ctrl = get_ctrl();
    set_atomic_none();
    set_mask_norm();
    set_vector_mask(-1, -1);
    set_ctrl(sbitset1(get_ctrl(), 60));

    if constexpr (ActiveConfig::General) {
        auto bias = reinterpret_cast<__gm__ Tensor*>(args[0]);
        auto logits = reinterpret_cast<__gm__ Tensor*>(args[1]);
        auto indices = reinterpret_cast<__gm__ Tensor*>(args[2]);
        auto weights = reinterpret_cast<__gm__ Tensor*>(args[3]);
        const int active = static_cast<int>(args[4]);
        const int topk = static_cast<int>(args[5]);
        deepseek_v41_gate_aiv::RouteGeneral<ActiveConfig>(
            TensorData<float>(bias), TensorData<float>(logits), TensorData<int32_t>(indices),
            TensorData<float>(weights), active, bias->shapes[1], bias->shapes[0], topk,
            get_block_idx(args), get_block_num(args), RowStride(bias), RowStride(indices), RowStride(weights));
    } else {
        auto bias = reinterpret_cast<__gm__ Tensor*>(args[2]);
        auto partials = reinterpret_cast<__gm__ Tensor*>(args[3]);
        auto indices = reinterpret_cast<__gm__ Tensor*>(args[4]);
        auto weights = reinterpret_cast<__gm__ Tensor*>(args[5]);
        const int plane_rows = partials->shapes[0] / (ActiveConfig::Replay ? 1 : ActiveConfig::Slices);
        int worker = get_block_idx(args);
        if constexpr (ActiveConfig::DualSplitKAiv) {
            worker = worker * 2 + get_sub_block_id(args);
        }
        const int active = static_cast<int>(args[6]);
        deepseek_v41_gate_aiv::Route<ActiveConfig>(
            TensorData<float>(bias), TensorData<float>(partials), TensorData<int32_t>(indices),
            TensorData<float>(weights), active, plane_rows, bias->shapes[0], worker, RowStride(bias),
            RowStride(indices), RowStride(weights));
    }
    pipe_barrier(PIPE_ALL);
    set_ctrl(saved_ctrl);
}
#endif

#endif

#undef GATE_SLOT_EVENT

#else // MEGA_GATE_EPLB or MEGA_MHC_GATE

#include <type_traits>
#include <utility>
#include <c_api/asc_simd.h>
#include <c_api/cube_compute/cube_compute.h>
#include <c_api/cache_ctrl/cache_ctrl.h>

#ifdef MEGA_MHC_FFN
namespace {
// A full batch spanning at most two shared-expert tiles benefits
// from a fixed gate width and paired route reads during combine.
#ifdef MHC_FIXED_ROWS
constexpr bool kCompactFfn = kFfnTopK == 6 && kFfnRows <= 512;
#else
constexpr bool kCompactFfn = false;
#endif
}
#endif

namespace deep_gemm::mega_gate_pypto {

// Decode-only EPLB routing. The standalone entry is used by draft
// layers and idle ranks. The mixed entry receives its HC workspace
// and produces the same physical IDs without a second launch.

template <typename T1, typename T2>
__aicore__ constexpr auto ceil_div(T1 a, T2 b) -> decltype(a + b) { return (a + b - 1) / b; }

template <typename T1, typename T2>
__aicore__ constexpr auto aligned(T1 a, T2 b) -> decltype(a + b) { return (a + b - 1) / b * b; }

template <typename T>
__aicore__ constexpr T min_val(T a, T b) { return a < b ? a : b; }

inline constexpr uint32_t L1SizeBytes = 512 * 1024;
inline constexpr uint32_t L0ASizeBytes = 64 * 1024;
inline constexpr uint32_t L0BSizeBytes = 64 * 1024;
inline constexpr uint32_t L0CSizeBytes = 256 * 1024;
inline constexpr uint32_t UBSizeBytes = 256 * 1024;
inline constexpr uint32_t FRAC_MN = 16;

template <typename T>
struct gm_ptr {
    uintptr_t addr;
    uint64_t stride_outer;
    uint64_t stride_batch;

    constexpr __aicore__ gm_ptr(uint64_t stride_outer, uintptr_t addr = 0, uint64_t stride_batch = 0)
        : addr(addr), stride_outer(stride_outer), stride_batch(stride_batch) {}

    template <typename U = T>
    __aicore__ __gm__ U* ptr() const {
        return reinterpret_cast<__gm__ U*>(addr);
    }

    constexpr __aicore__ gm_ptr index(uint64_t row, uint64_t col) const {
        gm_ptr r = *this;
        r.addr += sizeof(T) * (row * stride_outer + col);
        return r;
    }

    constexpr __aicore__ gm_ptr batch(uint64_t idx) const {
        gm_ptr r = *this;
        r.addr += idx * stride_batch * sizeof(T);
        return r;
    }
};

template <typename T, typename Dst> struct cvt_pointee { using type = Dst*; };
template <typename T, typename Dst> struct cvt_pointee<__cbuf__ T*, Dst> { using type = __cbuf__ Dst*; };
template <typename T, typename Dst> struct cvt_pointee<__ca__ T*, Dst> { using type = __ca__ Dst*; };
template <typename T, typename Dst> struct cvt_pointee<__cb__ T*, Dst> { using type = __cb__ Dst*; };
template <typename T, typename Dst> struct cvt_pointee<__cc__ T*, Dst> { using type = __cc__ Dst*; };
template <typename T, typename Dst> struct cvt_pointee<__ubuf__ T*, Dst> { using type = __ubuf__ Dst*; };

template <typename PtrT, typename ElemT>
struct operand_ptr {
    uintptr_t addr;
    const uint64_t shape_mn, shape_k;

    constexpr __aicore__ operand_ptr(uint64_t shape_mn, uint64_t shape_k, uintptr_t addr = 0)
        : addr(addr), shape_mn(shape_mn), shape_k(shape_k) {}

    template <typename U = ElemT>
    __aicore__ typename cvt_pointee<PtrT, U>::type ptr() const {
        return reinterpret_cast<typename cvt_pointee<PtrT, U>::type>(addr);
    }

    constexpr __aicore__ uint64_t size_per_stage() const { return shape_mn * shape_k * sizeof(ElemT); }
    constexpr __aicore__ uintptr_t offset(uint32_t n) const { return addr + n * size_per_stage(); }
    constexpr __aicore__ operand_ptr operator[](uint32_t i) const {
        return operand_ptr(shape_mn, shape_k, offset(i));
    }

    constexpr __aicore__ operand_ptr as_mad_aligned(uint64_t mn, uint64_t k) const {
        constexpr uint64_t frac_k = 32 / sizeof(ElemT);
        return operand_ptr(aligned(mn, FRAC_MN), aligned(k, frac_k), addr);
    }
};

template <typename PtrT, typename ElemT>
struct result_ptr {
    uintptr_t addr;
    const uint64_t shape_m, shape_n;

    constexpr __aicore__ result_ptr(uint64_t shape_m, uint64_t shape_n, uintptr_t addr = 0)
        : addr(addr), shape_m(shape_m), shape_n(shape_n) {}

    template <typename U = ElemT>
    __aicore__ typename cvt_pointee<PtrT, U>::type ptr() const {
        return reinterpret_cast<typename cvt_pointee<PtrT, U>::type>(addr);
    }

    constexpr __aicore__ uint64_t size_per_stage() const { return shape_m * shape_n * sizeof(ElemT); }
    constexpr __aicore__ uintptr_t offset(uint32_t n) const { return addr + n * size_per_stage(); }
    constexpr __aicore__ result_ptr operator[](uint32_t i) const {
        return result_ptr(shape_m, shape_n, offset(i));
    }

    constexpr __aicore__ result_ptr as_mad_aligned(uint64_t m, uint64_t n) const {
        return result_ptr(aligned(m, FRAC_MN), aligned(n, FRAC_MN), addr);
    }
};

template <typename T> using l1_ptr = operand_ptr<__cbuf__ T*, T>;
template <typename T> using l0a_ptr = operand_ptr<__ca__ T*, T>;
template <typename T> using l0b_ptr = operand_ptr<__cb__ T*, T>;
template <typename T> using l0c_ptr = result_ptr<__cc__ T*, T>;
template <typename T> using ub_ptr = result_ptr<__ubuf__ T*, T>;

template <pipe_t kSrc, pipe_t kDst>
struct PipeEvent {
    uint32_t base;
};

template <pipe_t kSrc, pipe_t kDst, uint32_t kNumStages = 1>
__aicore__ __forceinline__ void notify(PipeEvent<kSrc, kDst> event, uint32_t stage_idx = 0) {
    #pragma unroll
    for (uint32_t i = 0; i < kNumStages; ++i)
        asc_sync_notify(kSrc, kDst, static_cast<event_t>(event.base + stage_idx + i));
}

template <pipe_t kSrc, pipe_t kDst, uint32_t kNumStages = 1>
__aicore__ __forceinline__ void wait(PipeEvent<kSrc, kDst> event, uint32_t stage_idx = 0) {
    #pragma unroll
    for (uint32_t i = 0; i < kNumStages; ++i)
        asc_sync_wait(kSrc, kDst, static_cast<event_t>(event.base + stage_idx + i));
}

__aicore__ inline void set_intra_block(pipe_t pipe, uint8_t subblock_id, uint8_t flag_id) {
    asc_sync_intra_arrive(pipe, ((subblock_id & 1) << 4) | (flag_id & 0xf));
}

__aicore__ inline void wait_intra_block(pipe_t pipe, uint8_t subblock_id, uint8_t flag_id) {
    if ASCEND_IS_AIV {
        asc_sync_intra_wait(pipe, flag_id & 0xf);
    } else {
        asc_sync_intra_wait(pipe, ((subblock_id & 1) << 4) | (flag_id & 0xf));
    }
}

__aicore__ inline void copy_gm_to_l1(
    l1_ptr<bfloat16_t> dst, gm_ptr<bfloat16_t> src,
    uint32_t actual_mn, uint32_t actual_k,
    asc_load_l2_cache_mode l2_ctrl
) {
    asc_set_gm2l1_nz_para(static_cast<uint64_t>(1) | (static_cast<uint64_t>(1) << 16) |
                          (static_cast<uint64_t>(dst.shape_mn) << 32));
    asc_copy_gm2l1_nd2nz(dst.ptr(), src.ptr(), src.stride_outer * sizeof(bfloat16_t),
                         l2_ctrl, actual_mn, actual_k, 0, false);
}

__aicore__ inline void copy_l1_to_l0a(l0a_ptr<bfloat16_t> dst, l1_ptr<bfloat16_t> src, uint64_t m_idx, uint64_t k_idx) {
    constexpr uint32_t frac_k = 32 / sizeof(bfloat16_t);
    asc_copy_l12l0a(dst.ptr(), src.ptr(), m_idx / FRAC_MN, k_idx / frac_k,
                    dst.shape_mn / FRAC_MN, dst.shape_k / frac_k,
                    src.shape_mn / FRAC_MN, dst.shape_mn / FRAC_MN);
}

__aicore__ inline void copy_l1_to_l0b(l0b_ptr<bfloat16_t> dst, l1_ptr<bfloat16_t> src, uint64_t n_idx, uint64_t k_idx) {
    constexpr uint32_t frac_k = 32 / sizeof(bfloat16_t);
    asc_copy_l12l0b(dst.ptr(), src.ptr(), n_idx / FRAC_MN, k_idx / frac_k,
                    dst.shape_mn / FRAC_MN, dst.shape_k / frac_k,
                    src.shape_mn / FRAC_MN, dst.shape_mn / FRAC_MN);
}

__aicore__ inline void copy_l0c_to_gm(
    __gm__ float* dst, l0c_ptr<float> src,
    uint32_t m_elems, uint32_t n_elems,
    uint64_t dst_stride_elems
) {
    asc_set_l0c2gm_nz2nd(1, 0, 0);
    asc_copy_l0c2gm(dst, src.ptr(), n_elems, m_elems, dst_stride_elems, src.shape_m,
                    asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                    asc_unit_flag_mode::ENABLE_UPDATE, asc_quant_mode::NoQuant,
                    asc_relu_pre_mode::NONE, false, true, false, false);
}

template <typename T>
__aicore__ inline void copy_gm_to_ub_padded(
    ub_ptr<T> dst, gm_ptr<T> src,
    uint32_t valid_rows, uint32_t valid_cols,
    asc_load_l2_cache_mode l2_ctrl = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM
) {
    constexpr uint32_t kBlockElems = 32 / sizeof(T);
    const uint8_t right_padding = static_cast<uint8_t>((kBlockElems - valid_cols % kBlockElems) % kBlockElems);
    asc_copy_gm2ub_align(dst.ptr(), src.ptr(), valid_rows, valid_cols * sizeof(T),
                         0, right_padding, false, l2_ctrl,
                         src.stride_outer * sizeof(T), dst.shape_n * sizeof(T));
}

template <typename T>
__aicore__ inline void copy_ub_to_gm_rows(
    __gm__ T* dst, ub_ptr<T> src,
    uint32_t n_rows, uint32_t n_cols,
    uint64_t dst_stride_bytes
) {
    asc_copy_ub2gm_align(dst, src.ptr(), n_rows, n_cols * sizeof(T),
                         asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                         dst_stride_bytes, src.shape_n * sizeof(T));
}

#if defined(__DAV_VEC__)
// Map the FP32 ranking order to signed keys. Treat NaN as
// negative infinity. Collapse the two zero signs before flipping the
// magnitude bits of negative inputs. INT32_MIN is below negative infinity
// and represents both padding and retired lanes.
__simd_callee__ inline vector_int32_t ranking_key(
    __ubuf__ const float* scores, __ubuf__ const float* bias, bool has_bias,
    uint32_t offset, uint32_t shape_n, vector_int32_t retired, vector_int32_t magnitude
) {
    const auto mask = asc_create_mask_b32(PAT_ALL);
    vector_float negative_inf;
    asc_duplicate_scalar(negative_inf, -__builtin_inff());
    uint32_t remaining = shape_n - offset;
    vector_bool eligible = asc_update_mask_b32(remaining);
    vector_float value;
    asc_loadalign(value, const_cast<__ubuf__ float*>(scores + offset));
    if (has_bias) {
        vector_float ranking_bias;
        asc_loadalign(ranking_bias, const_cast<__ubuf__ float*>(bias + offset));
        asc_add(value, value, ranking_bias, mask);
    }
    vector_bool valid_number;
    asc_eq(valid_number, value, value, eligible);
    asc_select(value, value, negative_inf, valid_number);
    vector_bool is_zero;
    vector_int32_t zero, bits, sign;
    asc_duplicate_scalar(zero, 0);
    asc_eq_scalar(is_zero, value, 0.0f, mask);
    asc_select(bits, zero, reinterpret_cast<vector_int32_t&>(value), is_zero);
    asc_shiftright_scalar(sign, bits, 31, mask);
    asc_and(sign, sign, magnitude, mask);
    asc_xor(bits, bits, sign, mask);
    asc_select(bits, bits, retired, eligible);
    return bits;
}

__simd_callee__ inline void match_key(
    vector_int32_t& winner, vector_int32_t index, vector_int32_t key, vector_int32_t best, vector_bool mask
) {
    vector_bool equal;
    asc_eq(equal, key, best, mask);
    asc_select(winner, index, winner, equal);
}

__simd_callee__ inline void retire_key(
    vector_int32_t& key, vector_int32_t index, vector_int32_t winner, vector_int32_t retired, vector_bool mask
) {
    vector_bool keep;
    asc_ne(keep, index, winner, mask);
    asc_select(key, key, retired, keep);
}

template <uint32_t Groups>
__simd_callee__ inline vector_int32_t select_ranked(
    __ubuf__ const float* scores, __ubuf__ const float* bias, bool has_bias, uint32_t shape_n, uint32_t num_topk
) {
    const auto mask = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lanes, invalid, retired, result;
    asc_arange(lanes, 0);
    asc_duplicate_scalar(invalid, INT32_MAX);
    asc_duplicate_scalar(retired, INT32_MIN);
    asc_duplicate_scalar(result, 0);

    // Keep the six possible chunks in distinct SIMD registers.
    vector_int32_t i1, i2, i3, i4, i5;
    vector_int32_t k0, k1, k2, k3, k4, k5;
    k0 = ranking_key(scores, bias, has_bias, 0, shape_n, retired, invalid);
    if constexpr (Groups > 1) {
        asc_add_scalar(i1, lanes, int32_t(64), mask);
        k1 = ranking_key(scores, bias, has_bias, 64, shape_n, retired, invalid);
    }
    if constexpr (Groups > 2) {
        asc_add_scalar(i2, lanes, int32_t(128), mask);
        k2 = ranking_key(scores, bias, has_bias, 128, shape_n, retired, invalid);
    }
    if constexpr (Groups > 3) {
        asc_add_scalar(i3, lanes, int32_t(192), mask);
        k3 = ranking_key(scores, bias, has_bias, 192, shape_n, retired, invalid);
    }
    if constexpr (Groups > 4) {
        asc_add_scalar(i4, lanes, int32_t(256), mask);
        k4 = ranking_key(scores, bias, has_bias, 256, shape_n, retired, invalid);
    }
    if constexpr (Groups > 5) {
        asc_add_scalar(i5, lanes, int32_t(320), mask);
        k5 = ranking_key(scores, bias, has_bias, 320, shape_n, retired, invalid);
    }

    for (uint32_t slot = 0; slot < num_topk; ++slot) {
        vector_int32_t peak = k0;
        if constexpr (Groups > 1) asc_max(peak, peak, k1, mask);
        if constexpr (Groups > 2) {
            vector_int32_t pair = k2;
            if constexpr (Groups > 3) asc_max(pair, pair, k3, mask);
            asc_max(peak, peak, pair, mask);
        }
        if constexpr (Groups > 4) {
            vector_int32_t pair = k4;
            if constexpr (Groups > 5) asc_max(pair, pair, k5, mask);
            asc_max(peak, peak, pair, mask);
        }
        vector_int32_t best;
        asc_reduce_max(best, peak, mask);
        asc_duplicate(best, best, mask);

        // Later matches in this descending scan have smaller IDs.
        // Reduce the surviving ID in each lane to settle cross-lane ties.
        vector_int32_t winner = invalid;
        if constexpr (Groups > 5) match_key(winner, i5, k5, best, mask);
        if constexpr (Groups > 4) match_key(winner, i4, k4, best, mask);
        if constexpr (Groups > 3) match_key(winner, i3, k3, best, mask);
        if constexpr (Groups > 2) match_key(winner, i2, k2, best, mask);
        if constexpr (Groups > 1) match_key(winner, i1, k1, best, mask);
        match_key(winner, lanes, k0, best, mask);
        asc_reduce_min(winner, winner, mask);
        asc_duplicate(winner, winner, mask);
        vector_bool chosen;
        asc_eq_scalar(chosen, lanes, int32_t(slot), mask);
        asc_select(result, winner, result, chosen);
        if (slot + 1 < num_topk) {
            retire_key(k0, lanes, winner, retired, mask);
            if constexpr (Groups > 1) retire_key(k1, i1, winner, retired, mask);
            if constexpr (Groups > 2) retire_key(k2, i2, winner, retired, mask);
            if constexpr (Groups > 3) retire_key(k3, i3, winner, retired, mask);
            if constexpr (Groups > 4) retire_key(k4, i4, winner, retired, mask);
            if constexpr (Groups > 5) retire_key(k5, i5, winner, retired, mask);
        }
    }
    return result;
}

__simd_callee__ inline vector_int32_t select_topk_inreg(
    __ubuf__ const float* scores, __ubuf__ const float* bias, bool has_row_bias,
    uint32_t shape_n, uint32_t num_topk
) {
    if (shape_n > 320) return select_ranked<6>(scores, bias, has_row_bias, shape_n, num_topk);
    if (shape_n > 256) return select_ranked<5>(scores, bias, has_row_bias, shape_n, num_topk);
    if (shape_n > 192) return select_ranked<4>(scores, bias, has_row_bias, shape_n, num_topk);
    if (shape_n > 128) return select_ranked<3>(scores, bias, has_row_bias, shape_n, num_topk);
    if (shape_n > 64) return select_ranked<2>(scores, bias, has_row_bias, shape_n, num_topk);
    return select_ranked<1>(scores, bias, has_row_bias, shape_n, num_topk);
}

template <uint32_t kOutStride>
__simd_vf__ inline void vf_score_and_select(
    __ubuf__ float* scores,
    __ubuf__ const float* bias,
    __ubuf__ int32_t* out_indices,
    __ubuf__ float* out_weights,
    uint32_t num_rows,
    uint32_t active_columns,
    uint32_t stride,
    uint32_t num_k_splits,
    uint32_t active_topk,
    uint32_t valid_bias_rows,
    uint32_t bias_is_2d,
    __ubuf__ int32_t* l2p,
    __ubuf__ int32_t* replica_count,
    int32_t replicas,
    int32_t seed_base,
    int32_t cursor,
    int32_t peers,
    int32_t slots,
    int32_t peer_recip
) {
#ifdef MEGA_MHC_FFN
    const uint32_t shape_n = kCompactFfn ? kFfnExperts : active_columns;
    const uint32_t num_topk = kCompactFfn ? kFfnTopK : active_topk;
#else
    const uint32_t shape_n = active_columns, num_topk = active_topk;
#endif
    constexpr uint32_t kNumVectorElements = sizeof(vector_float) / sizeof(float);
    const auto mask = asc_create_mask_b32(PAT_ALL);
    uint32_t top_count = num_topk;
    const auto top_mask = asc_update_mask_b32(top_count);
    const int32_t stride_i32 = static_cast<int32_t>(stride);
    vector_float zero, one, route_scale;
    asc_duplicate_scalar(zero, 0.0f);
    asc_duplicate_scalar(one, 1.0f);
    asc_duplicate_scalar(route_scale, deepseek_v41_gate_math::RouteScale);

    // The seed is reduced modulo lcm(1,...,8) before entering the VF. Including
    // the token and lane offsets it is below 2000. For d in [1,8], rounding
    // 65536/d up adds less than 2000/65536 < 1/8 to seed/d, so the integer
    // quotient is exact even on CANN versions without vector integer division.
    vector_int32_t lanes, multipliers;
    asc_arange(lanes, 0);
    asc_duplicate_scalar(multipliers, 1 << 16);
    #pragma clang loop unroll(full)
    for (int32_t d = 2; d <= 8; ++d) {
        vector_bool match;
        vector_int32_t multiplier;
        asc_eq_scalar(match, lanes, d, mask);
        asc_duplicate_scalar(multiplier, ((1 << 16) + d - 1) / d);
        asc_select(multipliers, multiplier, multipliers, match);
    }

    for (uint32_t row_idx = 0; row_idx < num_rows; ++row_idx) {
        auto* row_scores = scores + row_idx * stride;
        #pragma clang loop unroll(disable)
        for (uint32_t expert_idx = 0; expert_idx < shape_n; expert_idx += kNumVectorElements) {
            vector_float value;
            auto* partial_ptr = scores + row_idx * num_k_splits * stride + expert_idx;
            asc_loadalign_postupdate(value, partial_ptr, stride_i32);
            #pragma clang loop unroll(disable)
            for (uint32_t split_idx = 1; split_idx < num_k_splits; ++split_idx) {
                vector_float partial;
                asc_loadalign_postupdate(partial, partial_ptr, stride_i32);
                asc_add(value, value, partial, mask);
            }
            value = deepseek_v41_gate_math::SqrtSoftplus(value, zero, one, mask);
            uint32_t remaining = shape_n - expert_idx;
            asc_storealign(row_scores + expert_idx, value, asc_update_mask_b32(remaining));
        }
        asc_mem_bar(VST_VLD);

        const bool has_row_bias = bias_is_2d ? (row_idx < valid_bias_rows) : (valid_bias_rows > 0);
        const auto* row_bias = bias + (bias_is_2d ? row_idx * stride : 0);
        vector_int32_t selected = select_topk_inreg(row_scores, row_bias, has_row_bias, shape_n, num_topk);

        vector_float weights, denominator;
        vector_bool positive_sum;
        asc_gather(weights, row_scores, reinterpret_cast<vector_uint32_t&>(selected), top_mask);
        if (num_topk == 6 || num_topk == 3) {
            // Match the eight-lane reduction of the unified router. A
            // different association can change a subsequent sampled ID.
            vector_float part;
            vector_int32_t lane, distance, peer;
            asc_select(denominator, weights, zero, top_mask);
            asc_arange(lane, 0);
            #pragma clang loop unroll(full)
            for (uint32_t step = 0; step < 3; ++step) {
                asc_duplicate_scalar(distance, static_cast<int32_t>(4 >> step));
                asc_xor(reinterpret_cast<vector_uint32_t&>(peer), reinterpret_cast<vector_uint32_t&>(lane),
                        reinterpret_cast<vector_uint32_t&>(distance), mask);
                asc_gather(part, denominator, reinterpret_cast<vector_uint32_t&>(peer));
                asc_add(denominator, denominator, part, mask);
            }
        } else {
            asc_reduce_sum(denominator, weights, top_mask);
            asc_duplicate(denominator, denominator, mask);
        }
        asc_gt_scalar(positive_sum, denominator, 0.0f, mask);
        asc_select(denominator, denominator, one, positive_sum);
        asc_div(weights, weights, denominator, top_mask);
        asc_mul(weights, weights, route_scale, top_mask);

        {
            vector_int32_t count, seed, quotient, replica, offset;
            asc_gather(count, replica_count, reinterpret_cast<vector_uint32_t&>(selected), top_mask);
            asc_max_scalar(count, count, 1, top_mask);
            asc_min_scalar(count, count, replicas, top_mask);
            asc_arange(seed, 0);
            asc_mul_scalar(seed, seed, 3, top_mask);
            asc_add_scalar(seed, seed, seed_base + int32_t(row_idx), top_mask);
            asc_gather(quotient, multipliers, reinterpret_cast<vector_uint32_t&>(count));
            asc_mul(quotient, quotient, seed, top_mask);
            asc_shiftright_scalar(quotient, quotient, 16, top_mask);
            asc_mul(replica, quotient, count, top_mask);
            asc_sub(replica, seed, replica, top_mask);
            asc_mul_scalar(offset, selected, replicas, top_mask);
            asc_add(offset, offset, replica, top_mask);
            asc_gather(selected, l2p, reinterpret_cast<vector_uint32_t&>(offset), top_mask);
        }
        if (slots) {
            // Match eplb_map_routes. Only valid physical IDs are balanced.
            // cursor is reduced once per row, so each lane wraps at most once.
            vector_int32_t pos, local, peer, wrapped, physical;
            vector_bool wrap, valid;
            asc_add_scalar(pos, lanes, cursor, top_mask);
            asc_mul_scalar(local, pos, peer_recip, top_mask);
            asc_shiftright_scalar(local, local, 16, top_mask);
            asc_mul_scalar(peer, local, peers, top_mask);
            asc_sub(peer, pos, peer, top_mask);
            asc_gt_scalar(wrap, local, slots - 1, top_mask);
            asc_add_scalar(wrapped, local, -slots, top_mask);
            asc_select(local, wrapped, local, wrap);
            asc_mul_scalar(physical, peer, slots, top_mask);
            asc_add(physical, physical, local, top_mask);
            asc_gt_scalar(valid, selected, -1, top_mask);
            asc_select(selected, physical, selected, valid);
            cursor += int32_t(num_topk);
            if (cursor >= peers * slots)
                cursor -= peers * slots;
        }
        asc_storealign(out_indices + row_idx * kOutStride, selected, top_mask);
        asc_storealign(out_weights + row_idx * kOutStride, weights, top_mask);
    }
}

template <uint32_t kWords>
__simd_vf__ inline void vf_zero_words(__ubuf__ int32_t* dst) {
    constexpr uint32_t kLanes = sizeof(vector_int32_t) / sizeof(int32_t);
    const auto mask = asc_create_mask_b32(PAT_ALL);
    vector_int32_t zeros;
    asc_duplicate_scalar(zeros, 0);
    #pragma unroll
    for (uint32_t i = 0; i < kWords; i += kLanes) {
        uint32_t rem = kWords - i;
        asc_storealign(dst + i, zeros, rem < kLanes ? asc_update_mask_b32(rem) : mask);
    }
}
#endif

constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> kL1Full{0};
constexpr PipeEvent<PIPE_MTE1, PIPE_MTE2> kL1Empty{0};
constexpr PipeEvent<PIPE_MTE1, PIPE_M> kL0AFull{0};
constexpr PipeEvent<PIPE_M, PIPE_MTE1> kL0AEmpty{0};
constexpr PipeEvent<PIPE_MTE1, PIPE_M> kL0BFull{2};
constexpr PipeEvent<PIPE_M, PIPE_MTE1> kL0BEmpty{2};
constexpr PipeEvent<PIPE_FIX, PIPE_M> kL0CEmpty{0};
constexpr PipeEvent<PIPE_MTE2, PIPE_V> kScoresFull{0};
constexpr PipeEvent<PIPE_V, PIPE_MTE3> kResultFull{0};
constexpr PipeEvent<PIPE_MTE3, PIPE_V> kTailReady{0};
constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> kBatchDone{0};

struct TilingConfig {
    uint32_t block_m;
    uint32_t block_n;
    uint32_t num_k_splits;
    uint32_t ks_shift;
    bool pipeline;
};

__aicore__ inline TilingConfig select_tiling(
    uint32_t active, uint32_t shape_n, uint32_t full_k,
    uint32_t num_cores, uint64_t scratch_elems, bool replay
) {
    const uint32_t m_eff = active > 0 ? active : 1u;
    const uint32_t m_pad = (m_eff + 15u) & ~15u;
    const uint32_t n_pad = (shape_n + 15u) & ~15u;
    const uint32_t cores = num_cores > 0 ? num_cores : 1u;

    uint32_t ks_shift = replay ? 3u : 0u;
    while (ks_shift > 0u) {
        const uint32_t ks = 1u << ks_shift;
        const uint32_t shape_k = full_k >> ks_shift;
        if ((full_k & ((ks << 6) - 1u)) == 0u && shape_k >= 512u &&
            (active == 0u || (uint64_t(active) * n_pad << ks_shift) <= scratch_elems))
            break;
        --ks_shift;
    }
    const uint32_t ks = 1u << ks_shift;
    const uint32_t slots = (cores >> ks_shift) > 0u ? (cores >> ks_shift) : 1u;

    uint32_t bn = 16u;
    uint32_t nb = 1u;
    if (n_pad <= 16u) {
        bn = 16u;
        nb = 1u;
    } else if (n_pad <= 32u) {
        if (m_pad == 48u && slots >= 4u) {
            bn = 16u;
            nb = 2u;
        } else {
            bn = 32u;
            nb = 1u;
        }
    } else if (n_pad <= 48u) {
        if (m_pad <= 32u && slots >= 4u) {
            bn = 32u;
            nb = 2u;
        } else {
            bn = 48u;
            nb = 1u;
        }
    } else if (n_pad <= 64u) {
        if (m_pad <= 32u && slots >= 4u) {
            bn = 32u;
            nb = 2u;
        } else {
            bn = 64u;
            nb = 1u;
        }
    } else if (n_pad <= 96u) {
        if (m_pad < (slots << 4) && slots >= 2u) {
            bn = 48u;
            nb = 2u;
        } else {
            bn = 96u;
            nb = 1u;
        }
    } else if (n_pad <= 192u) {
        bn = (slots >= 4u && m_pad <= 64u) ? 48u : (slots >= 2u ? 96u : 192u);
        nb = ceil_div(shape_n, bn);
    } else {
        bn = (slots >= 8u && m_pad <= 64u) ? 48u : (slots >= 4u ? 96u : 192u);
        nb = ceil_div(shape_n, bn);
    }

    const uint32_t max_mb_1wave = slots >= nb ? (slots / nb) : 1u;
    const uint32_t tasks_per_m = nb << ks_shift;
    const uint32_t target_mb = (m_pad >= 192u && cores >= tasks_per_m && m_pad > (max_mb_1wave << 6))
        ? ((m_pad + 63u) >> 6)
        : max_mb_1wave;

    const uint32_t raw_bm = (ceil_div(m_pad, target_mb) + 15u) & ~15u;
    const uint32_t bm = raw_bm <= 16u ? 16u
        : (raw_bm <= 32u ? 32u
        : (raw_bm <= 48u ? 48u
        : (raw_bm <= 64u ? 64u
        : (raw_bm <= 96u ? 96u : 128u))));

    const uint32_t mb = ceil_div(m_eff, bm);
    const uint32_t num_tasks = mb * tasks_per_m;
    const bool can_pipe = (num_tasks > cores) && (mb > 1u) && (cores >= tasks_per_m);
    return {bm, bn, ks, ks_shift, can_pipe};
}

__aicore__ inline void run_mega_gate(
    __gm__ bfloat16_t* x_ptr,
    __gm__ bfloat16_t* w_ptr,
    __gm__ float* bias_ptr,
    uint32_t bias_rows,
    __gm__ float* scratch_ptr,
    uint64_t scratch_elems,
    __gm__ int32_t* out_indices,
    __gm__ float* out_weights,
    uint32_t capacity,
    uint32_t active,
    uint32_t shape_n,
    uint32_t full_k,
    uint32_t num_topk,
    __gm__ int32_t* l2p,
    __gm__ int32_t* replica_count,
    uint32_t replicas,
    int32_t seed,
    uint32_t rank,
    uint32_t peers,
    uint32_t slots,
    uint32_t block_idx,
    uint32_t num_cores
) {
    constexpr uint32_t kMaxBlockM = 128;
    constexpr uint32_t kMaxBlockN = 192;
    constexpr uint32_t kMaxMadN = 128;
    constexpr uint32_t BLOCK_K = 128;
    constexpr uint32_t MAD_K = 128;
    constexpr uint32_t kNumL1Stages = 4;
    constexpr uint32_t kNumL0Stages = 2;
    constexpr uint32_t kNumL0CStages = 2;
    static_assert(kNumL1Stages * uint64_t(kMaxBlockM + kMaxBlockN) * BLOCK_K * sizeof(bfloat16_t) <= L1SizeBytes);
    static_assert(kNumL0Stages * uint64_t(kMaxBlockM) * MAD_K * sizeof(bfloat16_t) <= L0ASizeBytes);
    static_assert(kNumL0Stages * uint64_t(kMaxMadN) * MAD_K * sizeof(bfloat16_t) <= L0BSizeBytes);
    static_assert(kNumL0CStages * uint64_t(kMaxBlockM) * kMaxMadN * sizeof(float) <= L0CSizeBytes);

    // Projection and normalization feed sampling. Preserve the order of
    // additions used by mega_gate, including its unsplit general path.
    const bool target = num_topk == 6 && (shape_n == 48 || shape_n == 96 || shape_n == 192 || shape_n == 384);
    const bool draft = num_topk == 3 && shape_n == 128;
    const bool replay = (target || draft) && bias_rows == 1 && capacity % 16 == 0 && num_cores >= 32;
    const auto tiling = select_tiling(active, shape_n, full_k, num_cores, scratch_elems, replay);
    const uint32_t block_m = tiling.block_m;
    const uint32_t block_n = tiling.block_n;
    const uint32_t num_k_splits = tiling.num_k_splits;
    const uint32_t ks_shift = tiling.ks_shift;
    const bool pipeline = active > 0 && tiling.pipeline;
    const uint32_t shape_k = full_k >> ks_shift;
    const uint32_t stride = aligned(shape_n, FRAC_MN);

    const uint32_t num_m_blocks = active > 0 ? ceil_div(active, block_m) : 0u;
    const uint32_t num_n_blocks = ceil_div(shape_n, block_n);
    const uint32_t tasks_per_m = num_n_blocks << ks_shift;
    const uint32_t num_blocks = num_m_blocks * num_n_blocks;
    const uint32_t num_tasks = num_blocks << ks_shift;
    const uint32_t num_waves = pipeline ? ceil_div(num_tasks, num_cores) : 1u;

    // In the fused path the preceding HC just wrote these activation panels.
#ifdef MEGA_MHC_FFN
    constexpr auto cache_input = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
#else
    constexpr auto cache_input = asc_load_l2_cache_mode::NOTALLOC_KEEP;
#endif
    const auto l2_ctrl_a = (num_n_blocks <= 2u && num_m_blocks > num_n_blocks)
        ? cache_input
        : asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    const auto l2_ctrl_b = (num_m_blocks <= 2u && num_n_blocks > num_m_blocks)
        ? asc_load_l2_cache_mode::NOTALLOC_KEEP
        : asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;

    if ASCEND_IS_AIC {
        constexpr l1_ptr<bfloat16_t> l1a_pool(kMaxBlockM, BLOCK_K, 0);
        constexpr l1_ptr<bfloat16_t> l1b_pool(kMaxBlockN, BLOCK_K, l1a_pool.offset(kNumL1Stages));
        constexpr l0a_ptr<bfloat16_t> l0a(kMaxBlockM, MAD_K, 0);
        constexpr l0b_ptr<bfloat16_t> l0b(kMaxMadN, MAD_K, 0);
        constexpr l0c_ptr<float> l0c(kMaxBlockM, kMaxMadN, 0);

        const gm_ptr<bfloat16_t> gm_a(full_k, reinterpret_cast<uintptr_t>(x_ptr), shape_k);
        const gm_ptr<bfloat16_t> gm_b(full_k, reinterpret_cast<uintptr_t>(w_ptr), shape_k);
        const gm_ptr<float> gm_d(uint64_t(stride) << ks_shift, reinterpret_cast<uintptr_t>(scratch_ptr), stride);

        if (active > 0) {
            notify<PIPE_MTE1, PIPE_MTE2, kNumL1Stages>(kL1Empty);
            notify<PIPE_M, PIPE_MTE1, kNumL0Stages>(kL0AEmpty);
            notify<PIPE_M, PIPE_MTE1, kNumL0Stages>(kL0BEmpty);
            notify<PIPE_FIX, PIPE_M, kNumL0CStages>(kL0CEmpty);
        }

        uint32_t l1_stage_idx = 0;
        uint32_t l0a_stage_idx = 0;
        uint32_t l0b_stage_idx = 0;

#ifdef MEGA_MHC_GATE
        // A cube can keep one complete gate panel if each subsequent
        // wave assigns it the same N block and K split. Activations can
        // still advance through the normal four-stage L1 ring.
        const bool same_panel = num_tasks <= num_cores || (pipeline && num_cores % tasks_per_m == 0);
        const bool keep_panel = same_panel &&
            uint64_t(block_n) * shape_k * sizeof(bfloat16_t) <= L1SizeBytes - l1b_pool.addr;
        const auto wait_for_normalized = [&]() __aicore__ {
            wait_intra_block(PIPE_MTE2, 0, kProjectionInputReady);
            wait_intra_block(PIPE_MTE2, 1, kProjectionInputReady);
        };
        // Retire both credits on idle clusters as well.
        if (block_idx >= num_tasks)
            wait_for_normalized();
#else
        constexpr bool keep_panel = false;
#endif

        const auto run_task = [&](uint32_t task_idx) __aicore__ {
            uint32_t m_block_idx, n_block_idx, k_split_idx;
            if (pipeline) {
                k_split_idx = task_idx & (num_k_splits - 1u);
                n_block_idx = (task_idx >> ks_shift) % num_n_blocks;
                m_block_idx = task_idx / tasks_per_m;
            } else {
                k_split_idx = task_idx / num_blocks;
                const uint32_t mn_idx = task_idx % num_blocks;
                m_block_idx = mn_idx / num_n_blocks;
                n_block_idx = mn_idx % num_n_blocks;
            }
            const uint32_t m_idx = m_block_idx * block_m;
            const uint32_t n_idx = n_block_idx * block_n;
            const uint32_t actual_m = min_val(active - m_idx, block_m);
            const uint32_t actual_n = min_val(shape_n - n_idx, block_n);
            const uint32_t aligned_m = aligned(actual_m, FRAC_MN);
            const uint32_t aligned_n = aligned(actual_n, FRAC_MN);
            const uint32_t mad_n_step = actual_n <= kMaxMadN ? kMaxMadN : 96u;
            const uint32_t num_n_subs = actual_n <= kMaxMadN ? 1u : 2u;
            const auto a = gm_a.batch(k_split_idx).index(m_idx, 0);
            const auto b = gm_b.batch(k_split_idx).index(n_idx, 0);
            const auto d = gm_d.batch(k_split_idx).index(m_idx, n_idx);

#ifdef MEGA_MHC_GATE
            if (task_idx == block_idx) {
                if (keep_panel) {
                    const l1_ptr<bfloat16_t> panel(aligned_n, shape_k, l1b_pool.addr);
                    copy_gm_to_l1(panel, b, actual_n, shape_k, l2_ctrl_b);
                }
                wait_for_normalized();
            }
#endif

            for (uint32_t n_sub = 0; n_sub < num_n_subs; ++n_sub)
                wait<PIPE_FIX, PIPE_M>(kL0CEmpty, n_sub);

            for (uint32_t k_idx = 0; k_idx < shape_k;
                 k_idx += BLOCK_K, l1_stage_idx = (l1_stage_idx + 1) % kNumL1Stages) {
                const uint32_t actual_k = min_val(shape_k - k_idx, BLOCK_K);
                const bool is_last_k = k_idx + BLOCK_K >= shape_k;
                const l1_ptr<bfloat16_t> l1a_tile(aligned_m, BLOCK_K, l1a_pool[l1_stage_idx].addr);
                const l1_ptr<bfloat16_t> l1b_tile(
                    aligned_n, keep_panel ? shape_k : BLOCK_K, keep_panel ? l1b_pool.addr : l1b_pool[l1_stage_idx].addr);
                wait<PIPE_MTE1, PIPE_MTE2>(kL1Empty, l1_stage_idx);
                copy_gm_to_l1(l1a_tile, a.index(0, k_idx), actual_m, actual_k, l2_ctrl_a);
                if (!keep_panel)
                    copy_gm_to_l1(l1b_tile, b.index(0, k_idx), actual_n, actual_k, l2_ctrl_b);
                notify<PIPE_MTE2, PIPE_MTE1>(kL1Full, l1_stage_idx);
                wait<PIPE_MTE2, PIPE_MTE1>(kL1Full, l1_stage_idx);

                const auto l0a_tile = l0a[l0a_stage_idx].as_mad_aligned(actual_m, actual_k);
                wait<PIPE_M, PIPE_MTE1>(kL0AEmpty, l0a_stage_idx);
                copy_l1_to_l0a(l0a_tile, l1a_tile, 0, 0);
                notify<PIPE_MTE1, PIPE_M>(kL0AFull, l0a_stage_idx);
                wait<PIPE_MTE1, PIPE_M>(kL0AFull, l0a_stage_idx);

                const auto unit_flag = is_last_k
                    ? asc_unit_flag_mode::ENABLE_UPDATE
                    : asc_unit_flag_mode::ENABLE_KEEP;

                for (uint32_t n_mad_idx = 0, n_sub = 0; n_mad_idx < actual_n;
                     n_mad_idx += mad_n_step, ++n_sub) {
                    const uint32_t sub_n = min_val(actual_n - n_mad_idx, mad_n_step);
                    const auto l0b_tile = l0b[l0b_stage_idx].as_mad_aligned(sub_n, actual_k);
                    const auto l0c_tile = l0c[n_sub].as_mad_aligned(actual_m, sub_n);
                    wait<PIPE_M, PIPE_MTE1>(kL0BEmpty, l0b_stage_idx);
                    copy_l1_to_l0b(l0b_tile, l1b_tile, n_mad_idx, keep_panel ? k_idx : 0);
                    notify<PIPE_MTE1, PIPE_M>(kL0BFull, l0b_stage_idx);
                    wait<PIPE_MTE1, PIPE_M>(kL0BFull, l0b_stage_idx);
                    asc_mmad(l0c_tile.ptr(), l0a_tile.ptr(), l0b_tile.ptr(),
                             actual_m, actual_k, sub_n, unit_flag, true, false,
                             k_idx == 0);
                    notify<PIPE_M, PIPE_MTE1>(kL0BEmpty, l0b_stage_idx);
                    l0b_stage_idx = (l0b_stage_idx + 1) % kNumL0Stages;

                    if (is_last_k) {
                        copy_l0c_to_gm(d.index(0, n_mad_idx).ptr(), l0c_tile, actual_m, sub_n, d.stride_outer);
                        notify<PIPE_FIX, PIPE_M>(kL0CEmpty, n_sub);
                    }
                }
                notify<PIPE_M, PIPE_MTE1>(kL0AEmpty, l0a_stage_idx);
                l0a_stage_idx = (l0a_stage_idx + 1) % kNumL0Stages;
                notify<PIPE_MTE1, PIPE_MTE2>(kL1Empty, l1_stage_idx);
            }
        };

        if (pipeline) {
            for (uint32_t wave_idx = 0; wave_idx < num_waves; ++wave_idx) {
                const uint8_t flag = static_cast<uint8_t>(wave_idx & 1u);
                if (wave_idx >= 2u) {
                    wait_intra_block(PIPE_FIX, 0, 2u + flag);
                    wait_intra_block(PIPE_FIX, 1, 2u + flag);
                }
                const uint32_t task_idx = wave_idx * num_cores + block_idx;
                if (task_idx < num_tasks)
                    run_task(task_idx);
                asc_sync_inter_arrive(PIPE_FIX, flag);
                asc_sync_inter_wait(PIPE_FIX, flag);
                set_intra_block(PIPE_FIX, 0, flag);
                set_intra_block(PIPE_FIX, 1, flag);
            }
        } else {
            if (active > 0) {
                for (uint32_t task_idx = block_idx; task_idx < num_tasks; task_idx += num_cores)
                    run_task(task_idx);
            }
            asc_sync_inter_arrive(PIPE_FIX, 0);
            asc_sync_inter_wait(PIPE_FIX, 0);
            set_intra_block(PIPE_FIX, 0, 0);
            set_intra_block(PIPE_FIX, 1, 0);
        }

        if (active > 0) {
            wait<PIPE_FIX, PIPE_M, kNumL0CStages>(kL0CEmpty);
            wait<PIPE_MTE1, PIPE_MTE2, kNumL1Stages>(kL1Empty);
            wait<PIPE_M, PIPE_MTE1, kNumL0Stages>(kL0AEmpty);
            wait<PIPE_M, PIPE_MTE1, kNumL0Stages>(kL0BEmpty);
        }
    } else {
#if defined(__DAV_VEC__)
        constexpr uint32_t kMaxBatchRows = 8;
        constexpr uint32_t kMaxSplits = 8;
        constexpr uint32_t kMaxStride = 384;
        constexpr uint32_t kOutStride = 16;

        constexpr uint64_t kScoresOffset = 0;
        constexpr uint64_t kScoresBytes = uint64_t(kMaxBatchRows) * kMaxSplits * kMaxStride * sizeof(float);
        constexpr uint64_t kBiasOffset = aligned(kScoresOffset + kScoresBytes, 256u);
        constexpr uint64_t kBiasBytes = uint64_t(kMaxBatchRows) * kMaxStride * sizeof(float);
        constexpr uint64_t kOutIdxOffset = aligned(kBiasOffset + kBiasBytes, 256u);
        constexpr uint64_t kOutIdxBytes = uint64_t(kMaxBatchRows) * kOutStride * sizeof(int32_t);
        constexpr uint64_t kOutWOffset = aligned(kOutIdxOffset + kOutIdxBytes, 256u);
        constexpr uint64_t kTotalUBBytes = kOutWOffset + uint64_t(kMaxBatchRows) * kOutStride * sizeof(float);
        constexpr uint64_t kReplicaCountOffset = aligned(kTotalUBBytes, 256u);
        constexpr uint64_t kL2POffset = kReplicaCountOffset + kMaxStride * sizeof(int32_t);
        static_assert(kL2POffset + kMaxStride * 8 * sizeof(int32_t) + 16 * 1024 <= UBSizeBytes);
        auto* ub_counts = reinterpret_cast<__ubuf__ int32_t*>(kReplicaCountOffset);
        auto* ub_l2p = reinterpret_cast<__ubuf__ int32_t*>(kL2POffset);
        bool tables_loaded = false;

        const uint32_t aiv_id = asc_get_sub_block_id();
        const uint32_t aiv_idx = block_idx * 2 + aiv_id;
        const uint32_t total_aivs = num_cores * 2;

        const gm_ptr<float> gm_bias(shape_n, reinterpret_cast<uintptr_t>(bias_ptr));
        const gm_ptr<float> gm_d(stride, reinterpret_cast<uintptr_t>(scratch_ptr));
        const ub_ptr<float> ub_scores(kMaxBatchRows * num_k_splits, stride, kScoresOffset);
        const ub_ptr<float> ub_bias(kMaxBatchRows, stride, kBiasOffset);
        constexpr ub_ptr<int32_t> ub_out_idx(kMaxBatchRows, kOutStride, kOutIdxOffset);
        constexpr ub_ptr<float> ub_out_w(kMaxBatchRows, kOutStride, kOutWOffset);

        const bool bias_is_2d = bias_rows > 1;
        bool broadcast_bias_loaded = false;

        // Overlap inactive tail zeroing behind Wave 0 AIC GEMM execution.
        if (active < capacity) {
            const uint32_t first_tail = active + aiv_idx * kMaxBatchRows;
            if (first_tail < capacity) {
                vf_zero_words<kMaxBatchRows * kOutStride>(ub_out_idx.ptr());
                notify<PIPE_V, PIPE_MTE3>(kResultFull);
                wait<PIPE_V, PIPE_MTE3>(kResultFull);
                for (uint32_t tail_row = first_tail; tail_row < capacity;
                     tail_row += total_aivs * kMaxBatchRows) {
                    const uint32_t n_clear = min_val(kMaxBatchRows, capacity - tail_row);
                    copy_ub_to_gm_rows(out_indices + uint64_t(tail_row) * num_topk, ub_out_idx,
                                       n_clear, num_topk, num_topk * sizeof(int32_t));
                    copy_ub_to_gm_rows(out_weights + uint64_t(tail_row) * num_topk,
                                       ub_ptr<float>(kMaxBatchRows, kOutStride, kOutIdxOffset),
                                       n_clear, num_topk, num_topk * sizeof(float));
                }
                notify<PIPE_MTE3, PIPE_V>(kTailReady);
                wait<PIPE_MTE3, PIPE_V>(kTailReady);
            }
        }

        for (uint32_t wave_idx = 0; wave_idx < num_waves; ++wave_idx) {
            const uint8_t flag = static_cast<uint8_t>(wave_idx & 1u);
            const uint32_t begin_tok = (!pipeline || wave_idx == 0)
                ? 0u
                : min_val(active, ((wave_idx * num_cores) / tasks_per_m) * block_m);
            const uint32_t end_tok = (!pipeline || wave_idx + 1 == num_waves)
                ? active
                : min_val(active, (((wave_idx + 1) * num_cores) / tasks_per_m) * block_m);
            const uint32_t wave_tokens = end_tok > begin_tok ? (end_tok - begin_tok) : 0u;
            const uint32_t rows_per_aiv = ceil_div(wave_tokens, total_aivs);
            const uint32_t row_begin = min_val(end_tok, begin_tok + aiv_idx * rows_per_aiv);
            const uint32_t row_end = min_val(end_tok, row_begin + rows_per_aiv);

            if (row_begin < row_end && !tables_loaded) {
                asc_copy_gm2ub_align(ub_counts, replica_count, 1, shape_n * sizeof(int32_t),
                                     0, 0, false, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, 0, 0);
                asc_copy_gm2ub_align(ub_l2p, l2p, 1, shape_n * replicas * sizeof(int32_t),
                                     0, 0, false, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, 0, 0);
                tables_loaded = true;
            }
            if (row_begin < row_end && !bias_is_2d && bias_rows == 1 && !broadcast_bias_loaded) {
                copy_gm_to_ub_padded(ub_bias, gm_bias, 1, shape_n);
                broadcast_bias_loaded = true;
            }
            wait_intra_block(PIPE_MTE2, aiv_id, flag);

            for (uint32_t token_idx = row_begin; token_idx < row_end; token_idx += kMaxBatchRows) {
                const uint32_t num_rows = min_val(kMaxBatchRows, row_end - token_idx);
                uint32_t valid_bias_rows = bias_rows;
                if (bias_is_2d) {
                    valid_bias_rows = token_idx < bias_rows ? min_val(num_rows, bias_rows - token_idx) : 0;
                    if (valid_bias_rows > 0) {
                        copy_gm_to_ub_padded(ub_bias, gm_bias.index(token_idx, 0), valid_bias_rows, shape_n);
                    }
                }
                if (shape_n == stride) {
                    asc_copy_gm2ub_align(ub_scores.ptr(), gm_d.index(uint64_t(token_idx) * num_k_splits, 0).ptr(),
                                         1, num_rows * num_k_splits * stride * sizeof(float),
                                         0, 0, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 0, 0);
                } else {
                    copy_gm_to_ub_padded(ub_scores, gm_d.index(uint64_t(token_idx) * num_k_splits, 0),
                                         num_rows * num_k_splits, shape_n);
                }
                notify<PIPE_MTE2, PIPE_V>(kScoresFull);
                wait<PIPE_MTE2, PIPE_V>(kScoresFull);

                const uint32_t cursor = slots ? (rank * (active * num_topk + 1) + token_idx * num_topk)
                    % (peers * slots) : 0;
                vf_score_and_select<kOutStride>(
                    ub_scores.ptr(), ub_bias.ptr(),
                    ub_out_idx.ptr(), ub_out_w.ptr(),
                    num_rows, shape_n, stride, num_k_splits, num_topk,
                    valid_bias_rows, static_cast<uint32_t>(bias_is_2d),
                    ub_l2p, ub_counts, int32_t(replicas), seed + int32_t(token_idx),
                    cursor, peers, slots, slots ? (65535 / peers + 1) : 0);

                notify<PIPE_V, PIPE_MTE3>(kResultFull);
                wait<PIPE_V, PIPE_MTE3>(kResultFull);
                copy_ub_to_gm_rows(out_indices + uint64_t(token_idx) * num_topk, ub_out_idx,
                                   num_rows, num_topk, num_topk * sizeof(int32_t));
                copy_ub_to_gm_rows(out_weights + uint64_t(token_idx) * num_topk, ub_out_w,
                                   num_rows, num_topk, num_topk * sizeof(float));
                notify<PIPE_MTE3, PIPE_MTE2>(kBatchDone);
                wait<PIPE_MTE3, PIPE_MTE2>(kBatchDone);
            }

            if (pipeline && wave_idx + 2u < num_waves) {
                // An empty lane has no kScoresFull edge from MTE2 to V.
                if (row_begin == row_end)
                    set_intra_block(PIPE_MTE2, aiv_id, 2u + flag);
                else
                    set_intra_block(PIPE_V, aiv_id, 2u + flag);
            }
        }
#endif
    }
}

} // namespace deep_gemm::mega_gate_pypto

namespace {

template <typename T>
__aicore__ inline __gm__ T* gate_data(__gm__ int64_t* slots, uint32_t index) {
    auto* tensor = reinterpret_cast<__gm__ Tensor*>(slots[index]);
    return deepseek_v41_gate::TensorData<T>(tensor);
}

__aicore__ inline int64_t gate_dim(__gm__ int64_t* slots, uint32_t index, uint32_t axis) {
    auto* tensor = reinterpret_cast<__gm__ Tensor*>(slots[index]);
    return tensor->shapes[axis];
}

} // namespace

// Signature:
// 0: x [x_rows, hidden] BF16
// 1: gate_w [n_experts, hidden] BF16
// 2: bias [bias_rows, n_experts] FP32
// EPLB adds two inputs before scratch and passes a layer offset and seed after num_tokens.

#ifdef MEGA_MHC_FFN
// Sharing the output slab and keeping both route arrays at the end
// of scratch puts the entire target FFN within the 32-tensor core ABI.
constexpr uint32_t kFfnOutput = kHcWorkspace - 1;
__aicore__ inline int64_t ffn_scratch_size(__gm__ int64_t* slots) {
    return gate_dim(slots, kHcWorkspace, 0) - 2 * gate_dim(slots, kFfnOutput, 0) * kFfnTopK;
}
__aicore__ inline __gm__ uint32_t* ffn_routes(__gm__ int64_t* slots) {
    return gate_data<uint32_t>(slots, kHcWorkspace) + ffn_scratch_size(slots);
}
#endif

#ifdef MEGA_MHC_GATE
__aicore__ inline void project_gate(__gm__ int64_t* slots) {
    constexpr uint32_t normalized = 14 + kExtraInputs, gate_weight = 9, gate_bias = 10;
    constexpr uint32_t replica_table = 11, counts_table = 12;
    constexpr uint32_t scratch = kHcWorkspace, active_arg = kHcOffsets + 3;
    static_assert(scratch == normalized + 1 && active_arg == scratch + 4 + kGateResults);
#else
extern "C" __aicore__ void kernel_entry(__gm__ int64_t* slots) {
    constexpr uint32_t normalized = 0, gate_weight = 1, gate_bias = 2;
    constexpr uint32_t replica_table = 3, counts_table = 4;
    constexpr uint32_t scratch = 5;
    constexpr uint32_t active_arg = scratch + 3;
#endif
    const int64_t x_rows = gate_dim(slots, normalized, 0);
    const uint32_t shape_n = static_cast<uint32_t>(gate_dim(slots, gate_weight, 0));
    const uint32_t full_k = static_cast<uint32_t>(gate_dim(slots, gate_weight, 1));
    const int64_t bias_rows_raw = gate_dim(slots, gate_bias, 0);
    const int32_t requested = static_cast<int32_t>(slots[active_arg]);
#ifdef MEGA_MHC_FFN
    const int64_t scratch_raw = ffn_scratch_size(slots);
#ifdef MHC_FIXED_ROWS
    constexpr uint32_t max_token = MHC_FIXED_ROWS;
#else
    // Short batches use the planned HC rows. Keep route buffers at
    // full capacity so the expert kernel always finds the same offsets.
    const uint32_t max_token = static_cast<uint32_t>(gate_dim(slots, 0, 0));
#endif
    if (x_rows != kFfnRows || shape_n != kFfnExperts || full_k != 5120 || bias_rows_raw != 1 ||
        requested < 0 || static_cast<uint32_t>(requested) > max_token)
        trap();
    constexpr uint32_t capacity = kFfnRows;
    constexpr uint32_t num_topk = kFfnTopK;
    auto* out_indices = reinterpret_cast<__gm__ int32_t*>(ffn_routes(slots));
    auto* out_weights = reinterpret_cast<__gm__ float*>(ffn_routes(slots) + capacity * num_topk);
#else
    const int64_t scratch_raw = gate_dim(slots, scratch, 0);
    const uint32_t capacity = static_cast<uint32_t>(gate_dim(slots, scratch + 1, 0));
    const uint32_t num_topk = static_cast<uint32_t>(gate_dim(slots, scratch + 1, 1));
#endif
    const uint32_t rank = static_cast<uint32_t>(slots[active_arg + 3]);
    const uint32_t peers = static_cast<uint32_t>(slots[active_arg + 4]);
    const uint32_t local_slots = static_cast<uint32_t>(slots[active_arg + 5]);
    if (local_slots && (rank >= peers || peers > 8 || local_slots > 1024 ||
                        peers * local_slots > 1024 || peers * local_slots < num_topk))
        trap();
    __gm__ int32_t* l2p = nullptr;
    __gm__ int32_t* counts = nullptr;
    uint32_t replicas = 0;
    int32_t seed = 0;
    {
        const int32_t start = static_cast<int32_t>(slots[active_arg + 1]);
        seed = static_cast<int32_t>(slots[active_arg + 2]);
        replicas = static_cast<uint32_t>(gate_dim(slots, replica_table, 1));
        if (start < 0 || seed < 0 || capacity > 1024 || !replicas || replicas > 8 ||
            start + shape_n > gate_dim(slots, replica_table, 0) || start + shape_n > gate_dim(slots, counts_table, 0))
            trap();
        // Reducing by lcm(1,...,8) preserves all replica indices and leaves room for row and lane offsets.
        seed %= 840;
        l2p = gate_data<int32_t>(slots, replica_table) + static_cast<uint64_t>(start) * replicas;
        counts = gate_data<int32_t>(slots, counts_table) + start;
    }

    uint32_t limit = capacity;
    if (x_rows >= 0 && static_cast<uint32_t>(x_rows) < limit)
        limit = static_cast<uint32_t>(x_rows);
    const uint32_t active = requested <= 0 ? 0u : (static_cast<uint32_t>(requested) > limit ? limit : static_cast<uint32_t>(requested));
    const uint32_t bias_rows = bias_rows_raw <= 0 ? 0u : static_cast<uint32_t>(bias_rows_raw);
    const uint64_t scratch_elems = scratch_raw <= 0 ? 0ull : static_cast<uint64_t>(scratch_raw);
    const uint32_t stride = deep_gemm::mega_gate_pypto::aligned(shape_n, deep_gemm::mega_gate_pypto::FRAC_MN);

    if (shape_n == 0 || shape_n > 384 || num_topk == 0 || num_topk > 16 || num_topk > shape_n ||
        full_k == 0 || full_k % 64 != 0 || (active > 0 && scratch_elems < uint64_t(active) * stride))
        trap();

    const uint64_t saved_ctrl = get_ctrl();
    asc_init();
    deep_gemm::mega_gate_pypto::run_mega_gate(
        gate_data<bfloat16_t>(slots, normalized),
        gate_data<bfloat16_t>(slots, gate_weight),
        gate_data<float>(slots, gate_bias),
        bias_rows,
        gate_data<float>(slots, scratch),
        scratch_elems,
#ifdef MEGA_MHC_FFN
        out_indices,
        out_weights,
        capacity,
        active,
        kFfnExperts,
        5120,
#else
        gate_data<int32_t>(slots, scratch + 1),
        gate_data<float>(slots, scratch + 2),
        capacity,
        active,
        shape_n,
        full_k,
#endif
        num_topk,
        l2p,
        counts,
        replicas,
        seed,
        rank,
        peers,
        local_slots,
        get_block_idx(slots),
        get_block_num(slots));
    asc_sync_pipe(PIPE_ALL);
#if defined(__DAV_VEC__)
    constexpr uint64_t unit_loop = (uint64_t{1} << 21) | 1;
    set_loop_size_ubtoout(unit_loop);
    set_loop_size_outtoub(unit_loop);
#endif
    set_ctrl(saved_ctrl);
}

#endif // MEGA_GATE_EPLB or MEGA_MHC_GATE
