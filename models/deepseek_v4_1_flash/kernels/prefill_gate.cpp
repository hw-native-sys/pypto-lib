// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#ifndef PREFILL_GATE_MODE
#error "Select the Prefill Gate tiling"
#endif
#ifndef FUSED_GATE_REPLAY_EXPERTS
#define FUSED_GATE_REPLAY_EXPERTS 384
#endif
#ifndef FUSED_GATE_REPLAY_M_TILE
#define FUSED_GATE_REPLAY_M_TILE 96
#endif
#ifndef FUSED_GATE_TOPK
#define FUSED_GATE_TOPK 6
#endif

#if defined(__DAV_CUBE__) || defined(__DAV_VEC__)
#include <cstdint>
#include <pto/pto-inst.hpp>
#include <intrinsic.h>
#include <tensor.h>

namespace deepseek_v41_prefill_gate {

enum class GateMode { Replay, Mid, Large, Direct };

template <GateMode Mode>
struct GateConfig {
    static constexpr bool Replay = Mode == GateMode::Replay;
    static constexpr bool Large = Mode == GateMode::Large;
    static constexpr bool Direct = Mode == GateMode::Direct;
    static constexpr int Hidden = 5120;
    static constexpr int Experts = Replay || Direct ? FUSED_GATE_REPLAY_EXPERTS : 384;
    static constexpr int Slices = Direct ? 1 : (Large ? 2 : 8);
    static constexpr int Routes = Replay || Direct ? FUSED_GATE_TOPK : 6;
    static constexpr int TokenTile = Replay ? FUSED_GATE_REPLAY_M_TILE : (Large ? 256 : 128);
    static constexpr int ExpertTile = Replay ? Experts / 4 : Experts / 2;
    static constexpr int CubeWorkers = 32;
    static constexpr int TokenTilesPerWave = CubeWorkers / (Experts / ExpertTile * Slices);
    static constexpr int WaveRows = TokenTile * TokenTilesPerWave;
    static constexpr int LoadK = 128;
    static constexpr int MadK = Replay ? LoadK : 64;
    static constexpr int VectorRows = Replay ? WaveRows / CubeWorkers : 8;
    static constexpr int PipeBytes = 0;
};

using ActiveConfig = GateConfig<GateMode::PREFILL_GATE_MODE>;

template <typename Config, int M>
struct DirectTile : Config {
    static constexpr int TokenTile = M;
    static constexpr int ExpertTile = Config::Experts;
    static constexpr int LoadK = Config::Experts <= 128 ? 512 : 256;
    static constexpr bool FullK = Config::Experts == 32;
    static constexpr int MadK = FullK ? LoadK : (Config::Experts <= 128 ? 256 : 64);
    static constexpr int VectorRows = Config::Experts < 128 ? 4 : Config::VectorRows;
    static constexpr int LaneRows = M / 2;
    // Each slot stores one half of the accumulator in each AIV's local UB.
    static constexpr int SlotBytes = LaneRows * ExpertTile * sizeof(float);
    static constexpr int Slots = M > 64 ? 1 : 2;
    static constexpr int PipeBytes = Slots * SlotBytes;
    using Pipe = pto::TPipe<0, pto::Direction::DIR_C2V, SlotBytes, Slots, Slots, false>;
};

template <typename T>
__aicore__ inline __gm__ T* TensorData(__gm__ Tensor* tensor)
{
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

__aicore__ inline int RowStride(__gm__ Tensor* tensor)
{
    return tensor->strides[0] ? tensor->strides[0] : tensor->shapes[1];
}

} // namespace deepseek_v41_prefill_gate
#endif

#if defined(__DAV_CUBE__)
namespace deepseek_v41_prefill_gate {
using namespace pto;

struct InputStrides {
    int activation;
    int weight;
};

#define GATE_SLOT_EVENT(op, from, to, slot) \
    if constexpr (slot == 0) {             \
        op(from, to, EVENT_ID0);           \
    } else {                              \
        op(from, to, EVENT_ID1);           \
    }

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
    static constexpr bool DirectFullK = Config::Direct && LoadK == MadK;
    static constexpr int OperandSlots = !Config::Direct || (DirectFullK && TokenTile <= 32) ? 2 : 1;
    static constexpr int SliceWidth = Hidden / Slices;
    static constexpr int Chunks = SliceWidth / LoadK;
    static constexpr int ExpertTiles = Experts / ExpertTile;
    static constexpr int PartialStride = Config::Replay ? Experts * Slices : Experts;
    static constexpr int ABytes = TokenTile * LoadK * sizeof(bfloat16_t);
    static constexpr int BBytes = ExpertTile * LoadK * sizeof(bfloat16_t);
    static constexpr int LeftBytes = TokenTile * MadK * sizeof(bfloat16_t);
    static constexpr int RightBytes = ExpertTile * MadK * sizeof(bfloat16_t);
    static constexpr int AccBytes = TokenTile * ExpertTile * sizeof(float);
    static constexpr int WeightSlots = Config::Large || Config::Direct ? 2 : Chunks;
    static constexpr int AccSlots = Config::Replay || Config::Large || Config::Direct ? 1 : 2;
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
    static constexpr auto OperandLayout = DirectFullK ? CompactMode::Null : CompactMode::Normal;
    using Left = Tile<TileType::Left, bfloat16_t, TokenTile, MadK, BLayout::ColMajor,
                      -1, MadK, SLayout::RowMajor, 512, PadValue::Null, OperandLayout>;
    using Right = Tile<TileType::Right, bfloat16_t, MadK, ExpertTile, BLayout::RowMajor,
                       MadK, ExpertTile, SLayout::ColMajor, 512, PadValue::Null, OperandLayout>;
    using Acc = Tile<TileType::Acc, float, TokenTile, ExpertTile, BLayout::ColMajor,
                     -1, -1, SLayout::RowMajor, 1024, PadValue::Null,
                     Config::Direct && TokenTile == 16 ? CompactMode::Null : CompactMode::Normal>;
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
        if constexpr (LoadWeight) {
            B right;
            TASSIGN(right, static_cast<uint64_t>(2 * ABytes + WeightIndex * BBytes));
            InB<Dense> weights(weight, InBShape(), InStride<Dense>(1, 1, 1, strides.weight, 1));
            TLOAD<TLoadL2Hint::NormalLastVictim>(right, weights);
        }
        GATE_SLOT_EVENT(set_flag, PIPE_MTE2, PIPE_MTE1, Slot)
    }

    template <int Half, int Slot, int AccSlot, bool First>
    static __aicore__ inline void IssueHalf(Acc& acc, A& lhs, BT& rhs, int rows)
    {
        Left left(rows);
        Right right;
        TASSIGN(left, static_cast<uint64_t>(Half * LeftBytes));
        TASSIGN(right, static_cast<uint64_t>(Half * RightBytes));
        GATE_SLOT_EVENT(wait_flag, PIPE_M, PIPE_MTE1, Half)
        TEXTRACT(left, lhs, static_cast<uint16_t>(0), static_cast<uint16_t>(Half * MadK));
        TEXTRACT(right, rhs, static_cast<uint16_t>(Half * MadK), static_cast<uint16_t>(0));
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

    template <int Slot, int WeightSlot, int AccSlot, bool First>
    static __aicore__ inline void Compute(Acc& acc, int rows)
    {
        A lhs(rows);
        BT rhs;
        TASSIGN(lhs, static_cast<uint64_t>(Slot * ABytes));
        TASSIGN(rhs, static_cast<uint64_t>(2 * ABytes + WeightSlot * BBytes));
        if constexpr (Config::Direct && !DirectFullK) {
            GATE_SLOT_EVENT(wait_flag, PIPE_MTE2, PIPE_MTE1, Slot)
            IssueDirect<0, Slot, First>(acc, lhs, rhs, rows);
            IssueDirect<1, Slot, false>(acc, lhs, rhs, rows);
            if constexpr (LoadK == 4 * MadK) {
                IssueDirect<2, Slot, false>(acc, lhs, rhs, rows);
                IssueDirect<3, Slot, false>(acc, lhs, rhs, rows);
            }
        } else if constexpr (Config::Replay || DirectFullK) {
            constexpr int OperandSlot = OperandSlots == 2 ? Slot : 0;
            Left left(rows);
            Right right;
            TASSIGN(left, static_cast<uint64_t>(OperandSlot * LeftBytes));
            TASSIGN(right, static_cast<uint64_t>(OperandSlot * RightBytes));
            GATE_SLOT_EVENT(wait_flag, PIPE_MTE2, PIPE_MTE1, Slot)
            GATE_SLOT_EVENT(wait_flag, PIPE_M, PIPE_MTE1, OperandSlot)
            if constexpr (DirectFullK) {
                TMOV(left, lhs);
                TMOV(right, rhs);
            } else {
                TEXTRACT(left, lhs, static_cast<uint16_t>(0), static_cast<uint16_t>(0));
                TEXTRACT(right, rhs, static_cast<uint16_t>(0), static_cast<uint16_t>(0));
            }
            GATE_SLOT_EVENT(set_flag, PIPE_MTE1, PIPE_MTE2, Slot)
            GATE_SLOT_EVENT(set_flag, PIPE_MTE1, PIPE_M, OperandSlot)
            GATE_SLOT_EVENT(wait_flag, PIPE_MTE1, PIPE_M, OperandSlot)
            if constexpr (First) {
                GATE_SLOT_EVENT(wait_flag, PIPE_FIX, PIPE_M, AccSlot)
                TMATMUL(acc, left, right);
            } else {
                TMATMUL_ACC(acc, acc, left, right);
            }
            GATE_SLOT_EVENT(set_flag, PIPE_M, PIPE_MTE1, OperandSlot)
        } else {
            GATE_SLOT_EVENT(wait_flag, PIPE_MTE2, PIPE_MTE1, Slot)
            IssueHalf<0, Slot, AccSlot, First>(acc, lhs, rhs, rows);
            IssueHalf<1, Slot, AccSlot, false>(acc, lhs, rhs, rows);
        }
    }

    template <int Fragment, int Slot, bool First>
    static __aicore__ inline void IssueDirect(Acc& acc, A& lhs, BT& rhs, int rows)
    {
        constexpr uint16_t K = Fragment * MadK;
        Left left(rows);
        Right right;
        TASSIGN(left, static_cast<uint64_t>(0));
        TASSIGN(right, static_cast<uint64_t>(0));
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        TEXTRACT(left, lhs, static_cast<uint16_t>(0), K);
        TEXTRACT(right, rhs, K, static_cast<uint16_t>(0));
        if constexpr (K + MadK == LoadK) {
            GATE_SLOT_EVENT(set_flag, PIPE_MTE1, PIPE_MTE2, Slot)
        }
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
        if constexpr (First) {
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
            TMATMUL(acc, left, right);
        } else {
            TMATMUL_ACC(acc, acc, left, right);
        }
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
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
        if constexpr (Config::Large) {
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

    template <bool Dense>
    static __aicore__ __attribute__((always_inline)) inline void Project(
        __gm__ bfloat16_t* x, __gm__ bfloat16_t* weight, __gm__ float* partials,
        int active, int input_rows, int plane_rows, int worker, InputStrides strides)
    {
        const int tiles = (active + TokenTile - 1) / TokenTile;
        if constexpr (Config::Replay) {
            if (tiles == 0) {
                return;
            }
        }
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        if constexpr (AccSlots == 2) {
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
        }

        const int load_rows = Config::Replay || plane_rows < input_rows ? plane_rows : input_rows;
        const int waves = (tiles + TokenTilesPerWave - 1) / TokenTilesPerWave;
        const int panel = Config::Replay ? 0 : worker / (ExpertTiles * Slices);
        const int column = (Config::Replay ? worker / Slices : worker / Slices % ExpertTiles) * ExpertTile;
        const int slice = worker % Slices;
        const int k = slice * SliceWidth;
        auto* w = weight + column * strides.weight + k;

        if (Config::Replay || panel < tiles) {
            const int row = panel * TokenTile;
            const int rows = load_rows - row < TokenTile ? load_rows - row : TokenTile;
            Prefetch<Dense, 0, 0, true>(x + row * strides.activation + k, w, rows, strides);
            Prefetch<Dense, 1, 1, true>(x + row * strides.activation + k + LoadK, w + LoadK, rows, strides);
        }
        for (int wave = 0; wave < waves; ++wave) {
            const int tile = wave * TokenTilesPerWave + panel;
            if (Config::Replay || tile < tiles) {
                const int row = tile * TokenTile;
                const int rows = load_rows - row < TokenTile ? load_rows - row : TokenTile;
                const int next_row = row + TokenTilesPerWave * TokenTile;
                const bool has_next = Config::Replay ? wave + 1 < waves : tile + TokenTilesPerWave < tiles;
                const int next_rows = has_next ? (load_rows - next_row < TokenTile ? load_rows - next_row : TokenTile) : 0;
                auto* current_x = x + row * strides.activation + k;
                auto* next_x = next_rows > 0 ? x + next_row * strides.activation + k : (Config::Replay ? current_x : x);
                auto* output = Config::Replay ? partials + row * PartialStride + slice * Experts + column
                                               : partials + (slice * plane_rows + row) * Experts + column;
                if constexpr (Config::Large) {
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
                if constexpr (Config::Large) {
                    wait_intra_block(PIPE_FIX, 21);
                }
            }
            set_intra_block(PIPE_FIX, 4);
            if constexpr (Config::Large) {
                set_intra_block(PIPE_FIX, 20);
            }
        }
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        if constexpr (AccSlots == 2) {
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
        }
    }

    template <bool Dense>
    static __aicore__ inline void ProjectDirect(
        __gm__ bfloat16_t* x, __gm__ bfloat16_t* weight, int active,
        int input_rows, int worker, int workers, InputStrides strides)
    {
        typename Config::Pipe pipe(nullptr, 0, 0);
        const int tiles = (active + TokenTile - 1) / TokenTile;
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        if constexpr (OperandSlots == 2) {
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        }
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        int load_rows = input_rows;
        if constexpr (Experts < 128) {
            // A short launch can load just the live prefix.
            if (active <= Config::VectorRows && active < load_rows) {
                load_rows = active;
            }
        }
        for (int block = worker; block < tiles; block += workers) {
            const int row = block * TokenTile;
            const int rows = load_rows - row < TokenTile ? load_rows - row : TokenTile;
            auto* panel = x + row * strides.activation;
            Prefetch<Dense, 0, 0, true>(panel, weight, rows, strides);
            Prefetch<Dense, 1, 1, true>(panel + LoadK, weight + LoadK, rows, strides);
            Acc acc(rows, ExpertTile);
            TASSIGN(acc, static_cast<uint64_t>(0));
            StreamChunks<Dense>(acc, panel, weight, rows, panel, 0, strides);
            set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
            wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
            acc.SetValidShape(TokenTile, ExpertTile);
            TPUSH<typename Config::Pipe, Acc, TileSplitAxis::TILE_UP_DOWN>(pipe, acc);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        }
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        if constexpr (OperandSlots == 2) {
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        }
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    }

    static __aicore__ inline void RunDirect(__gm__ int64_t* args)
    {
        auto* activation = reinterpret_cast<__gm__ Tensor*>(args[0]);
        auto* weight = reinterpret_cast<__gm__ Tensor*>(args[1]);
        auto* x = TensorData<bfloat16_t>(activation);
        auto* w = TensorData<bfloat16_t>(weight);
        const int active = static_cast<int>(args[5]);
        const int worker = get_block_idx(args);
        const int workers = get_block_num(args);
        const int x_stride = RowStride(activation);
        const int w_stride = RowStride(weight);
        if (x_stride == Hidden && w_stride == Hidden) {
            ProjectDirect<true>(x, w, active, activation->shapes[0], worker, workers, {Hidden, Hidden});
        } else {
            ProjectDirect<false>(x, w, active, activation->shapes[0], worker, workers, {x_stride, w_stride});
        }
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
                Project<false>(x, w, y, active, input_rows, plane_rows, worker, {activation_stride, weight_stride});
            }
        }
    }
};

template <typename Config>
__aicore__ inline void LaunchDirectCube(__gm__ int64_t* args)
{
    const int tile_rows = static_cast<int>(args[6]);
    if (tile_rows == 16) {
        CubeGate<DirectTile<Config, 16>>::RunDirect(args);
    } else if (tile_rows == 32) {
        CubeGate<DirectTile<Config, 32>>::RunDirect(args);
    } else if (tile_rows == 64) {
        CubeGate<DirectTile<Config, 64>>::RunDirect(args);
    } else if constexpr (Config::Experts < 128) {
        CubeGate<DirectTile<Config, 48>>::RunDirect(args);
    } else if constexpr (Config::Experts == 384) {
        if (tile_rows == 96) {
            CubeGate<DirectTile<Config, 96>>::RunDirect(args);
        } else {
            CubeGate<DirectTile<Config, 128>>::RunDirect(args);
        }
    }
}

#undef GATE_SLOT_EVENT
} // namespace deepseek_v41_prefill_gate

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
    using namespace deepseek_v41_prefill_gate;
    set_atomic_none();
    set_ctrl(sbitset0(get_ctrl(), pto::MAD_MODE_BIT));
    if constexpr (ActiveConfig::Direct) {
        LaunchDirectCube<ActiveConfig>(args);
    } else {
        CubeGate<ActiveConfig>::Run(args);
    }
    pipe_barrier(PIPE_ALL);
}

#elif defined(__DAV_VEC__)

#include "prefill_gate_route_math.hpp"

namespace deepseek_v41_prefill_gate_aiv {
using namespace pto;
using namespace deepseek_v41_prefill_gate_math;
using deepseek_v41_prefill_gate::DirectTile;
using deepseek_v41_prefill_gate::RowStride;
using deepseek_v41_prefill_gate::TensorData;

template <typename T, int R, int C>
using Global = GlobalTensor<T, Shape<1, 1, 1, R, C>, pto::Stride<1, 1, 1, -1, 1>, Layout::ND>;

template <typename Config>
struct VectorWorkspace {
    static constexpr uint64_t ScoreBytes = Config::VectorRows * Config::Experts * sizeof(float);
    static constexpr uint64_t PartialBytes = Config::Direct ? 0 : Config::Slices * ScoreBytes;
    static constexpr uint64_t RegisterStoreBytes = Lanes * sizeof(float);
    static constexpr uint64_t IdAddress = Config::PipeBytes;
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

template <typename Config, typename BiasTile>
__aicore__ __attribute__((always_inline)) inline void LoadTokenBias(
    BiasTile& tile, __gm__ float* bias, int row, int bias_rows, int bias_stride)
{
    constexpr int Rows = Config::VectorRows;
    constexpr int Experts = Config::Experts;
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
            Vec<float, Rows, Experts, PadValue::Min> padded(Rows, Experts);
            TASSIGN(padded, Workspace::TokenBiasAddress);
            TFILLPAD<pto::TFillPadMode::InPlace>(padded, loaded);
            TMOV(tile, padded);
        } else {
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            if (bias_valid < Rows) {
                Vec<float, Rows, Experts, PadValue::Min> padded(Rows, Experts);
                TASSIGN(padded, Workspace::TokenBiasAddress);
                TFILLPAD<pto::TFillPadMode::InPlace>(padded, loaded);
            }
        }
    } else {
        if constexpr (!Config::Replay) {
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }
        TEXPANDS(tile, -__builtin_inff());
    }
}

template <int Rows, int Routes, bool PrefetchRunHead = false>
__aicore__ __attribute__((always_inline)) inline void StoreRoutes(
    PairTile<Rows>& pairs, ScoreTile<Rows>& scores, IndexTile<Rows>& output_indices,
    WeightTile<Rows>& output_weights, __gm__ int32_t* indices, __gm__ float* weights,
    int row, int valid, int index_stride, int weight_stride)
{
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    output_indices.SetValidShape(valid, Routes);
    output_weights.SetValidShape(valid, Routes);
    Select<Rows, PrefetchRunHead>(pairs.data(), scores.data(), output_indices.data(), output_weights.data(), valid);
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

template <typename Config>
__aicore__ inline void RouteDirect(__gm__ int64_t* args)
{
    constexpr int Rows = Config::VectorRows;
    constexpr int Experts = Config::Experts;
    constexpr int Routes = Config::Routes;
    constexpr int TileRows = Config::TokenTile;
    constexpr int LaneRows = Config::LaneRows;
    constexpr int ScoreElements = Rows * Experts;
    using Workspace = VectorWorkspace<Config>;
    using LaneTile = Vec<float, LaneRows, Experts>;

    auto* bias_tensor = reinterpret_cast<__gm__ Tensor*>(args[2]);
    auto* index_tensor = reinterpret_cast<__gm__ Tensor*>(args[3]);
    auto* weight_tensor = reinterpret_cast<__gm__ Tensor*>(args[4]);
    auto* bias = TensorData<float>(bias_tensor);
    auto* indices = TensorData<int32_t>(index_tensor);
    auto* weights = TensorData<float>(weight_tensor);
    const int bias_rows = bias_tensor->shapes[0];
    const int bias_stride = RowStride(bias_tensor);
    const int index_stride = RowStride(index_tensor);
    const int weight_stride = RowStride(weight_tensor);
    const int active = static_cast<int>(args[5]);
    const int worker = get_block_idx(args);
    const int workers = get_block_num(args);
    const int lane_offset = get_sub_block_id(args) * LaneRows;
    const int tiles = (active + TileRows - 1) / TileRows;

    Vec<uint32_t, 1, Experts> range(1, Experts);
    Vec<uint32_t, Rows, Experts> ids(Rows, Experts);
    Vec<uint32_t, 1, ScoreElements> flat_ids(1, ScoreElements);
    TASSIGN(range, Workspace::TokenBiasAddress);
    TASSIGN(ids, Workspace::IdAddress);
    TASSIGN(flat_ids, Workspace::IdAddress);
    TCI<decltype(range), uint32_t, 0>(range, 0);
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    TCOLEXPAND(ids, range);

    ScoreTile<Rows> shared_bias(Rows, Experts), token_bias(Rows, Experts);
    TASSIGN(shared_bias, Workspace::SharedBiasAddress);
    TASSIGN(token_bias, Workspace::TokenBiasAddress);
    bool token_bias_ready = false;
    if constexpr (Experts < 128) {
        // A short launch has only one live score tile in the first lane.
        token_bias_ready = bias_rows > 1 && active <= Rows;
        if (token_bias_ready && lane_offset == 0) {
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            LoadTokenBias<Config>(token_bias, bias, 0, bias_rows, bias_stride);
        }
    }
    const bool load_shared_bias = bias_rows == 1 && (Experts != 32 || worker * TileRows + lane_offset < active);
    if (load_shared_bias) {
        ScoreTile<1> one_row(1, Experts);
        TASSIGN(one_row, Workspace::OneRowAddress);
        Global<float, 1, Experts> input(
            bias, Shape<1, 1, 1, 1, Experts>(), pto::Stride<1, 1, 1, -1, 1>(1, 1, 1, Experts, 1));
        TLOAD(one_row, input);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        TCOLEXPAND(shared_bias, one_row);
    }

    ScoreTile<Rows> scores(Rows, Experts), biased(Rows, Experts);
    PairTile<Rows> pairs(Rows, 2 * Experts);
    Vec<float, 1, 2 * ScoreElements> flat_pairs(1, 2 * ScoreElements);
    Vec<float, 1, ScoreElements> flat_biased(1, ScoreElements);
    IndexTile<Rows> output_indices(Rows, Routes);
    WeightTile<Rows> output_weights(Rows, Routes);
    TASSIGN(scores, Workspace::ScoreAddress);
    TASSIGN(biased, Workspace::BiasedAddress);
    TASSIGN(pairs, Workspace::PairAddress);
    TASSIGN(flat_biased, Workspace::BiasedAddress);
    TASSIGN(flat_pairs, Workspace::PairAddress);
    TASSIGN(output_indices, Workspace::IndexAddress);
    TASSIGN(output_weights, Workspace::WeightAddress);

    typename Config::Pipe pipe(nullptr, 0, 0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    for (int block = worker; block < tiles; block += workers) {
        LaneTile lane(LaneRows, Experts);
        TPOP<typename Config::Pipe, LaneTile, TileSplitAxis::TILE_UP_DOWN>(pipe, lane);
        const int first = block * TileRows + lane_offset;
        const int live = active - first < LaneRows ? active - first : LaneRows;
        for (int offset = 0; offset < live; offset += Rows) {
            PartialTile<Rows, false, 1> raw(1, ScoreElements);
            TASSIGN(raw, reinterpret_cast<uint64_t>(lane.data() + offset * Experts));
            if (bias_rows == 1) {
                Score<Rows, false, 1>(raw.data(), shared_bias.data(), scores.data(), biased.data());
            } else {
                if (!token_bias_ready) {
                    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                    LoadTokenBias<Config>(token_bias, bias, first + offset, bias_rows, bias_stride);
                }
                Score<Rows, false, 1>(raw.data(), token_bias.data(), scores.data(), biased.data());
            }
            TSORT32(flat_pairs, flat_biased, flat_ids);
            const int valid = live - offset < Rows ? live - offset : Rows;
            StoreRoutes<Rows, Routes, true>(
                pairs, scores, output_indices, output_weights, indices, weights, first + offset,
                valid, index_stride, weight_stride);
        }
        // Both AIV lanes retire every Cube tile, including an inactive tail lane.
        TFREE<typename Config::Pipe, TileSplitAxis::TILE_UP_DOWN>(pipe);
    }
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
}

template <typename Config>
__aicore__ inline void LaunchDirectVector(__gm__ int64_t* args)
{
    const int tile_rows = static_cast<int>(args[6]);
    if (tile_rows == 16) {
        RouteDirect<DirectTile<Config, 16>>(args);
    } else if (tile_rows == 32) {
        RouteDirect<DirectTile<Config, 32>>(args);
    } else if (tile_rows == 64) {
        RouteDirect<DirectTile<Config, 64>>(args);
    } else if constexpr (Config::Experts < 128) {
        RouteDirect<DirectTile<Config, 48>>(args);
    } else if constexpr (Config::Experts == 384) {
        if (tile_rows == 96) {
            RouteDirect<DirectTile<Config, 96>>(args);
        } else {
            RouteDirect<DirectTile<Config, 128>>(args);
        }
    }
}

#define GATE_LARGE_SLOT_FLAG(op, from, to, slot) \
    if constexpr (slot == 0) {                  \
        op(from, to, EVENT_ID0);                \
    } else {                                   \
        op(from, to, EVENT_ID1);                \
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
    GATE_LARGE_SLOT_FLAG(wait_flag, PIPE_V, PIPE_MTE2, Slot)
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
    GATE_LARGE_SLOT_FLAG(set_flag, PIPE_MTE2, PIPE_V, Slot)
}

template <typename Config, int Slot, bool SharedBias>
__aicore__ __attribute__((always_inline)) inline void ScoreLargeTile(
    ScoreTile<1>& shared_bias, Vec<uint32_t, 1, Config::VectorRows * Config::Experts>& flat_ids,
    __gm__ int32_t* indices, __gm__ float* weights, int row, int valid, int plane_rows,
    int bias_rows, int index_stride, int weight_stride)
{
    constexpr int Rows = Config::VectorRows;
    constexpr int Experts = Config::Experts;
    constexpr int Slices = Config::Slices;
    constexpr int Routes = Config::Routes;
    constexpr int ScoreElements = Rows * Experts;
    using Workspace = VectorWorkspace<Config>;
    PartialTile<Rows, false, Slices> raw(Slices, ScoreElements);
    ScoreTile<Rows> scores(Rows, Experts), biased(Rows, Experts);
    Vec<float, 1, ScoreElements> flat_biased(1, ScoreElements);
    Vec<float, 1, 2 * ScoreElements> flat_pairs(1, 2 * ScoreElements);
    PairTile<Rows> pairs(Rows, 2 * Experts);
    IndexTile<Rows> output_indices(Rows, Routes);
    WeightTile<Rows> output_weights(Rows, Routes);
    TASSIGN(raw, Workspace::template RawSlot<Slot>);
    TASSIGN(scores, Workspace::ScoreAddress);
    TASSIGN(biased, Workspace::BiasedAddress);
    TASSIGN(flat_biased, Workspace::BiasedAddress);
    TASSIGN(flat_pairs, Workspace::PairAddress);
    TASSIGN(pairs, Workspace::PairAddress);
    TASSIGN(output_indices, Workspace::IndexAddress);
    TASSIGN(output_weights, Workspace::WeightAddress);

    GATE_LARGE_SLOT_FLAG(wait_flag, PIPE_MTE2, PIPE_V, Slot)
    if (plane_rows - row < Rows) {
        PartialTile<Rows, false, Slices> loaded(Slices, (plane_rows - row) * Experts);
        Vec<float, Slices, ScoreElements, PadValue::Zero> padded(Slices, ScoreElements);
        TASSIGN(loaded, Workspace::template RawSlot<Slot>);
        TASSIGN(padded, Workspace::template RawSlot<Slot>);
        TFILLPAD<pto::TFillPadMode::InPlace>(padded, loaded);
    }
    if constexpr (SharedBias) {
        Score<Rows, false, Slices, true>(raw.data(), shared_bias.data(), scores.data(), biased.data());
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
    GATE_LARGE_SLOT_FLAG(set_flag, PIPE_V, PIPE_MTE2, Slot)
    TSORT32(flat_pairs, flat_biased, flat_ids);
    StoreRoutes<Rows, Routes, true>(
        pairs, scores, output_indices, output_weights, indices, weights, row, valid, index_stride, weight_stride);
}

template <typename Config, bool SharedBias>
__aicore__ __attribute__((always_inline)) inline void RouteLarge(
    ScoreTile<1>& shared_bias, Vec<uint32_t, 1, Config::VectorRows * Config::Experts>& flat_ids,
    __gm__ float* bias, __gm__ float* partials, __gm__ int32_t* indices, __gm__ float* weights,
    int active, int plane_rows, int bias_rows, int worker, int bias_stride, int index_stride, int weight_stride)
{
    constexpr int Rows = Config::VectorRows;
    constexpr int RowsPerWorker = Config::WaveRows / (Config::CubeWorkers * 2);
    static_assert(RowsPerWorker % (2 * Rows) == 0);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    const int waves = (active + Config::WaveRows - 1) / Config::WaveRows;
    for (int wave = 0; wave < waves; ++wave) {
        wait_intra_block(PIPE_MTE2, 4);
        const int first = wave * Config::WaveRows + worker * RowsPerWorker;
        const int work_end = active < plane_rows ? active : plane_rows;
        const int end = first + RowsPerWorker < work_end ? first + RowsPerWorker : work_end;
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
                    shared_bias, flat_ids, indices, weights, row, valid, plane_rows,
                    bias_rows, index_stride, weight_stride);
                if (next < end) {
                    const int after = next + Rows;
                    if (after < end) {
                        PrefetchLargeTile<Config, 0, SharedBias>(partials, bias, after, plane_rows, bias_rows, bias_stride);
                    }
                    const int next_valid = end - next < Rows ? end - next : Rows;
                    ScoreLargeTile<Config, 1, SharedBias>(
                        shared_bias, flat_ids, indices, weights, next, next_valid, plane_rows,
                        bias_rows, index_stride, weight_stride);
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

#undef GATE_LARGE_SLOT_FLAG

template <typename Config>
__aicore__ __attribute__((always_inline)) inline void Route(
    __gm__ float* bias, __gm__ float* partials, __gm__ int32_t* indices, __gm__ float* weights,
    int active, int plane_rows, int bias_rows, int worker, int subblock, int bias_stride, int index_stride,
    int weight_stride)
{
    constexpr int Rows = Config::VectorRows;
    constexpr int Experts = Config::Experts;
    constexpr int Routes = Config::Routes;
    constexpr int Slices = Config::Slices;
    constexpr int WaveRows = Config::WaveRows;
    constexpr int PartialColumns = Slices * Experts;
    constexpr int ScoreElements = Rows * Experts;
    using Workspace = VectorWorkspace<Config>;

    Vec<uint32_t, 1, Experts> range(1, Experts);
    Vec<uint32_t, Rows, Experts> expert_ids(Rows, Experts);
    TASSIGN(range, Workspace::TokenBiasAddress);
    TASSIGN(expert_ids, Workspace::IdAddress);
    TCI<decltype(range), uint32_t, 0>(range, 0);
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    TCOLEXPAND(expert_ids, range);

    ScoreTile<Rows> shared_bias(Rows, Experts);
    TASSIGN(shared_bias, Workspace::SharedBiasAddress);
    Vec<float, 1, Experts> one_row(1, Experts);
    if (bias_rows == 1) {
        TASSIGN(one_row, Workspace::OneRowAddress);
        Global<float, 1, Experts> input(
            bias, Shape<1, 1, 1, 1, Experts>(), pto::Stride<1, 1, 1, -1, 1>(1, 1, 1, Experts, 1));
        TLOAD(one_row, input);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        if constexpr (!Config::Large) {
            TCOLEXPAND(shared_bias, one_row);
        }
    }
    if constexpr (Config::Large) {
        Vec<uint32_t, 1, ScoreElements> flat_ids(1, ScoreElements);
        TASSIGN(flat_ids, Workspace::IdAddress);
        const int vector_worker = worker * 2 + subblock;
        if (bias_rows == 1) {
            RouteLarge<Config, true>(one_row, flat_ids, bias, partials, indices, weights, active, plane_rows,
                                     bias_rows, vector_worker, bias_stride, index_stride, weight_stride);
        } else {
            RouteLarge<Config, false>(one_row, flat_ids, bias, partials, indices, weights, active, plane_rows,
                                      bias_rows, vector_worker, bias_stride, index_stride, weight_stride);
        }
    } else {
        if constexpr (!Config::Replay) {
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        }

        PartialTile<Rows, Config::Replay> raw(Config::Replay ? Rows : Slices,
                                              Config::Replay ? PartialColumns : ScoreElements);
        ScoreTile<Rows> scores(Rows, Experts), biased(Rows, Experts);
        constexpr auto BiasPad = Config::Replay ? PadValue::Min : PadValue::Null;
        Vec<float, Rows, Experts, BiasPad> route_bias(Rows, Experts);
        PairTile<Rows> pairs(Rows, 2 * Experts);
        Vec<float, 1, 2 * ScoreElements> flat_pairs(1, 2 * ScoreElements);
        Vec<float, 1, ScoreElements> flat_biased(1, ScoreElements);
        Vec<uint32_t, 1, ScoreElements> flat_ids(1, ScoreElements);
        IndexTile<Rows> output_indices(Rows, Routes);
        WeightTile<Rows> output_weights(Rows, Routes);
        TASSIGN(raw, Workspace::PartialAddress);
        TASSIGN(scores, Workspace::ScoreAddress);
        TASSIGN(biased, Workspace::BiasedAddress);
        // Replay uses the pair tile to hold its padded bias before sorting.
        TASSIGN(route_bias, Config::Replay ? Workspace::PairAddress : Workspace::TokenBiasAddress);
        TASSIGN(pairs, Workspace::PairAddress);
        TASSIGN(flat_pairs, Workspace::PairAddress);
        TASSIGN(flat_biased, Workspace::BiasedAddress);
        TASSIGN(flat_ids, Workspace::IdAddress);
        TASSIGN(output_indices, Workspace::IndexAddress);
        TASSIGN(output_weights, Workspace::WeightAddress);

        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        const int waves = (active + WaveRows - 1) / WaveRows;
        for (int wave = 0; wave < waves; ++wave) {
            wait_intra_block(PIPE_MTE2, 4);
            if (wave + 1 < waves) {
                set_intra_block(PIPE_MTE2, 5);
            }
            const int row = wave * WaveRows + worker * Rows;
            if (row >= active || (Config::Replay && row >= plane_rows)) {
                continue;
            }
            const int physical_rows = Config::Replay && plane_rows - row < Rows ? plane_rows - row : Rows;
            const int valid = active - row < physical_rows ? active - row : physical_rows;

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
                if (bias_rows == 1) {
                    TFILLPAD(route_bias, shared_bias);
                } else {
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
                if (bias_rows != 1) {
                    LoadTokenBias<Config>(route_bias, bias, row, bias_rows, bias_stride);
                    Score<Rows, false>(raw.data(), route_bias.data(), scores.data(), biased.data());
                } else {
                    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                    Score<Rows, false>(raw.data(), shared_bias.data(), scores.data(), biased.data());
                }
            }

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
}
} // namespace deepseek_v41_prefill_gate_aiv

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
    using namespace deepseek_v41_prefill_gate;
    set_atomic_none();
    set_mask_norm();
    set_vector_mask(-1, -1);
    set_ctrl(sbitset1(get_ctrl(), 60));
    if constexpr (ActiveConfig::Direct) {
        deepseek_v41_prefill_gate_aiv::LaunchDirectVector<ActiveConfig>(args);
        pipe_barrier(PIPE_ALL);
        return;
    }
    auto bias = reinterpret_cast<__gm__ Tensor*>(args[2]);
    auto partials = reinterpret_cast<__gm__ Tensor*>(args[3]);
    auto indices = reinterpret_cast<__gm__ Tensor*>(args[4]);
    auto weights = reinterpret_cast<__gm__ Tensor*>(args[5]);
    const int plane_rows = partials->shapes[0] / (ActiveConfig::Replay ? 1 : ActiveConfig::Slices);
    int subblock = 0;
    if constexpr (ActiveConfig::Large) {
        subblock = get_sub_block_id(args);
    }
    deepseek_v41_prefill_gate_aiv::Route<ActiveConfig>(
        TensorData<float>(bias), TensorData<float>(partials), TensorData<int32_t>(indices), TensorData<float>(weights),
        static_cast<int>(args[6]), plane_rows, bias->shapes[0], get_block_idx(args), subblock,
        RowStride(bias), RowStride(indices), RowStride(weights));
    pipe_barrier(PIPE_ALL);
}

#endif
