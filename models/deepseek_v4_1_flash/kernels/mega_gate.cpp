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

#ifndef FUSED_GATE_REPLAY_EXPERTS
#define FUSED_GATE_REPLAY_EXPERTS 384
#endif
#ifndef FUSED_GATE_REPLAY_M_TILE
#define FUSED_GATE_REPLAY_M_TILE 96
#endif
#ifndef FUSED_GATE_RUNTIME_EXPERTS
#define FUSED_GATE_RUNTIME_EXPERTS 0
#endif
#ifndef FUSED_GATE_TOPK
#define FUSED_GATE_TOPK 6
#endif

#if defined(__DAV_CUBE__) || defined(__DAV_VEC__)
#include <cstdint>
#include <pto/pto-inst.hpp>
#include <intrinsic.h>
#include <tensor.h>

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
    static constexpr bool DualSplitKAiv = Mid || Large;
    static constexpr bool RuntimeExperts = FUSED_GATE_RUNTIME_EXPERTS != 0;
    static constexpr int Hidden = 5120;
    static constexpr int InputExperts = FUSED_GATE_REPLAY_EXPERTS;
    static constexpr int Experts = (InputExperts + 63) / 64 * 64;
    static constexpr bool SharedBiasOnly = InputExperts != 384;
    static constexpr int Slices = General ? 1 : (Large ? 2 : 8);
    static constexpr int Routes = General ? FUSED_GATE_TOPK : (InputExperts == 128 ? 3 : 6);
    static constexpr int RoutePitch = 8;
    static_assert(Replay || InputExperts == 384);
    static_assert(!RuntimeExperts || Replay);
    static constexpr int TokenTile = General ? 16 : (Replay ? FUSED_GATE_REPLAY_M_TILE : (Large ? 256 : 128));
    static constexpr int ExpertTile = General ? 32 : (Replay ? Experts / 4 : Experts / 2);
    static constexpr int CubeWorkers = 32;
    static_assert(Experts % ExpertTile == 0);
    static_assert(InputExperts % ExpertTile == 0);
    static constexpr int TokenTilesPerWave = CubeWorkers / (Experts / ExpertTile * Slices);
    static constexpr int WaveRows = TokenTile * TokenTilesPerWave;
    static constexpr int LoadK = 128;
    static constexpr int MadK = Replay || General ? LoadK : 64;
    static constexpr int VectorRows = Replay ? WaveRows / CubeWorkers : (Large ? 8 : 4);
};

using ActiveConfig = GateConfig<GateMode::MOE_GATE_MODE>;

template <typename T>
__aicore__ inline __gm__ T* TensorData(__gm__ Tensor* tensor)
{
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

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
    static constexpr int ExpertTiles = Experts / ExpertTile;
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
    static constexpr int AccSlots = Config::Replay || StreamWeights ? 1 : 2;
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
                IssueFragment<3, Slot, 0, AccSlot, false>(acc, lhs, rhs, rows);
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

    template <bool Dense>
    static __aicore__ inline void StreamChunks(
        Acc& acc, __gm__ bfloat16_t* x, __gm__ bfloat16_t* weight,
        int rows, __gm__ bfloat16_t* next_x, int next_rows, InputStrides strides)
    {
        static_assert(Chunks >= 4 && Chunks % 2 == 0);
        Compute<0, 0, 0, true>(acc, rows);
        Prefetch<Dense, 0, 0, true>(x + 2 * LoadK, weight + 2 * LoadK, rows, strides);
        for (int k = 3 * LoadK; k < SliceWidth - LoadK; k += 2 * LoadK) {
            Compute<1, 1, 0, false>(acc, rows);
            Prefetch<Dense, 1, 1, true>(x + k, weight + k, rows, strides);
            Compute<0, 0, 0, false>(acc, rows);
            Prefetch<Dense, 0, 0, true>(x + k + LoadK, weight + k + LoadK, rows, strides);
        }
        Compute<1, 1, 0, false>(acc, rows);
        Prefetch<Dense, 1, 1, true>(x + SliceWidth - LoadK, weight + SliceWidth - LoadK, rows, strides);
        Compute<0, 0, 0, false>(acc, rows);
        if (next_rows > 0) {
            Prefetch<Dense, 0, 0, true>(next_x, weight, next_rows, strides);
        }
        Compute<1, 1, 0, false>(acc, rows);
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
            StreamChunks<Dense>(acc, x, weight, rows, next_x, next_rows, strides);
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
        const int tiles = (active + TokenTile - 1) / TokenTile;
        PrimeEvents();

        const int load_rows = Config::Replay || plane_rows < input_rows ? plane_rows : input_rows;
        constexpr int panels_per_wave = TokenTilesPerWave;
        const int waves = (tiles + panels_per_wave - 1) / panels_per_wave;
        const int panel = Config::Replay ? 0 : worker / (ExpertTiles * Slices);
        const int column = (Config::Replay ? worker / Slices : worker / Slices % ExpertTiles) * ExpertTile;
        const int slice = worker % Slices;
        const int k = slice * SliceWidth;
        // Padded expert panels only participate in the wave rendezvous.
        const bool has_experts = Config::InputExperts == Experts || column < Config::InputExperts;
        auto* w = has_experts ? weight + column * strides.weight + k : weight;

        if (has_experts && (Config::Replay || panel < tiles)) {
            const int row = panel * TokenTile;
            const int rows = load_rows - row < TokenTile ? load_rows - row : TokenTile;
            Prefetch<Dense, 0, 0, true>(x + row * strides.activation + k, w, rows, strides);
            Prefetch<Dense, 1, 1, true>(x + row * strides.activation + k + LoadK, w + LoadK, rows, strides);
        }
        for (int wave = 0; wave < waves; ++wave) {
            const int tile = wave * panels_per_wave + panel;
            if (has_experts && (Config::Replay || tile < tiles)) {
                const int row = tile * TokenTile;
                const int rows = load_rows - row < TokenTile ? load_rows - row : TokenTile;
                const int next_row = row + panels_per_wave * TokenTile;
                const bool has_next = tile + panels_per_wave < tiles;
                const int next_rows = has_next ? (load_rows - next_row < TokenTile ? load_rows - next_row : TokenTile) : 0;
                auto* current_x = x + row * strides.activation + k;
                auto* next_x = next_rows > 0 ? x + next_row * strides.activation + k : (Config::Replay ? current_x : x);
                auto* output = Config::Replay ? partials + row * PartialStride + slice * Experts + column
                                               : partials + (slice * plane_rows + row) * Experts + column;
                if constexpr (StreamWeights) {
                    Wave<Dense, 0, 0, false>(current_x, w, output, rows, next_x, next_rows, strides);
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
                wait_intra_block(PIPE_FIX, 5);
                if constexpr (Config::DualSplitKAiv) {
                    wait_intra_block(PIPE_FIX, 21);
                }
            }
            set_intra_block(PIPE_FIX, 4);
            if constexpr (Config::DualSplitKAiv) {
                set_intra_block(PIPE_FIX, 20);
            }
        }
        DrainEvents();
    }

    static __aicore__ __attribute__((always_inline)) inline void ProjectGeneral(
        __gm__ bfloat16_t* x, __gm__ bfloat16_t* weight, __gm__ float* logits,
        int active, int input_rows, int experts, int worker, int workers, InputStrides strides)
    {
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

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
    using namespace deepseek_v41_gate;
    set_atomic_none();
    set_ctrl(sbitset0(get_ctrl(), pto::MAD_MODE_BIT));
    if constexpr (ActiveConfig::General) {
        CubeGate<ActiveConfig>::RunGeneral(args);
    } else {
        CubeGate<ActiveConfig>::Run(args);
    }
    pipe_barrier(PIPE_ALL);
}

#elif defined(__DAV_VEC__)

namespace deepseek_v41_gate_math {
using namespace pto;

constexpr int Experts = deepseek_v41_gate::ActiveConfig::Experts;
constexpr int InputExperts = deepseek_v41_gate::ActiveConfig::InputExperts;
constexpr int Routes = deepseek_v41_gate::ActiveConfig::Routes;
constexpr int RoutePitch = deepseek_v41_gate::ActiveConfig::RoutePitch;
constexpr uint16_t RouteBits = 3;
constexpr int Lanes = 64;
constexpr float RouteScale = 1.5f;

template <typename T, int R, int C, PadValue Pad = PadValue::Null>
using Vec = Tile<TileType::Vec, T, R, C, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, Pad>;

template <int Rows, bool TokenMajor, int Slices = 8>
using PartialTile = Vec<float, TokenMajor ? Rows : Slices,
                        TokenMajor ? Slices * Experts : Rows * Experts>;
template <int Rows> using ScoreTile = Vec<float, Rows, Experts>;
template <int Rows> using PairTile = Vec<float, Rows, 2 * Experts>;
template <int Rows> using IndexTile = Vec<int32_t, Rows, RoutePitch>;
template <int Rows> using WeightTile = Vec<float, Rows, RoutePitch>;

// Evaluate the Decode Gate polynomial in Horner form.
__simd_callee__ inline vector_f32 SqrtSoftplus(vector_f32 logits, vector_f32 zero, vector_f32 one, MaskReg all)
{
    vector_f32 a, t, p, negative, positive, result;
    MaskReg is_positive;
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
    typename IndexTile<Rows>::TileDType __out__ indices_tile, typename WeightTile<Rows>::TileDType __out__ weights_tile, int valid_rows)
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
        MaskReg active;
        if constexpr (PrefetchRunHead) {
            active = all;
        } else {
            active = CreatePredicate<uint32_t>(valid_lanes);
        }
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

        // Merge the sort32 runs. Lower physical offsets win a tie.
#pragma unroll
        for (uint16_t rank = 0; rank < static_cast<uint16_t>(Routes); ++rank) {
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
                if constexpr (PrefetchRunHead) {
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
            vdup(rank_values, static_cast<uint32_t>(Routes), all, MODE_ZEROING);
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
    constexpr auto BiasPad = Config::RuntimeExperts ? PadValue::Zero : PadValue::Min;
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
        TEXPANDS(tile, Config::RuntimeExperts ? 0.0f : -__builtin_inff());
    }
}

template <typename Config>
__aicore__ __attribute__((always_inline)) inline void SortAndStoreRoutes(
    ScoreTile<Config::VectorRows>& scores, ScoreTile<Config::VectorRows>& biased,
    __gm__ int32_t* indices, __gm__ float* weights, int row, int valid, int index_stride, int weight_stride)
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
    IndexTile<Rows> output_indices(Rows, Routes);
    WeightTile<Rows> output_weights(Rows, Routes);
    TASSIGN(pairs, Workspace::PairAddress);
    TASSIGN(output_indices, Workspace::IndexAddress);
    TASSIGN(output_weights, Workspace::WeightAddress);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    output_indices.SetValidShape(valid, Routes);
    output_weights.SetValidShape(valid, Routes);
    Select<Rows, Config::Large>(
        pairs.data(), scores.data(), output_indices.data(), output_weights.data(), valid);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    StoreRouteRows<Routes, Rows>(
        indices, weights, output_indices, output_weights, row, valid, index_stride, weight_stride);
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
    int active, int experts, int bias_rows, int worker, int workers,
    int bias_stride, int index_stride, int weight_stride)
{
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
            scores, biased, indices, weights, row, valid, index_stride, weight_stride);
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
            TEXPANDS(token_bias, -__builtin_inff());
        } else if (bias_rows - row < Rows) {
            ScoreTile<Rows> loaded(bias_rows - row, Experts);
            Vec<float, Rows, Experts, PadValue::Min> padded(Rows, Experts);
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
        wait_intra_block(PIPE_MTE2, 4);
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
            set_intra_block(PIPE_MTE3, 5);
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
        constexpr auto BiasPad = Config::Replay ?
            (Config::RuntimeExperts ? PadValue::Zero : PadValue::Min) : PadValue::Null;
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

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
    using namespace deepseek_v41_gate;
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
        deepseek_v41_gate_aiv::RouteGeneral<ActiveConfig>(
            TensorData<float>(bias), TensorData<float>(logits), TensorData<int32_t>(indices),
            TensorData<float>(weights), active, bias->shapes[1], bias->shapes[0], get_block_idx(args),
            get_block_num(args), RowStride(bias), RowStride(indices), RowStride(weights));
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
}

#endif

#undef GATE_SLOT_EVENT
