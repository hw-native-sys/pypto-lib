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
#include "draft_if.hpp"
namespace dsv41_k7::draft {

using LocalContract = dsv41_k7::DraftTailContract;
using namespace pto;

namespace head {
inline constexpr int N = LocalContract::kHeadTileN;
inline constexpr int K = LocalContract::kHeadInputPanelK;
inline constexpr int M = kPaddedRows;
inline constexpr int D = kHiddenSize;

// Every owner runs exactly four tiles. Consecutive vocabulary columns
// also form two K256 Markov panels without cross-cluster gathers.
constexpr int FullOwners = kNumClusters - LocalContract::kHeadN96Tiles;
constexpr int Tiles = 4, Wide = LocalContract::kMarkovSliceCols, Narrow = Wide - 32;
static_assert(LocalContract::kMarkovWorkers == kNumClusters);
static_assert(Tiles * kNumClusters == LocalContract::kHeadN128Tiles + LocalContract::kHeadN96Tiles);
static_assert(FullOwners * Wide + (kNumClusters - FullOwners) * Narrow == kVocabPerRank);
inline constexpr int PanelK = LocalContract::kHeadPanelK;
inline constexpr int SubK = LocalContract::kHeadSubK;
inline constexpr int StepsK256 = D / PanelK;
inline constexpr int RingSlots = LocalContract::kHeadRingSlots;

__aicore__ inline int first_col(int cluster)
{
    return cluster < FullOwners ? cluster * Wide : FullOwners * Wide + (cluster - FullOwners) * Narrow;
}

#ifdef __DAV_CUBE__
inline constexpr int Steps = D / K;
inline constexpr int ActPanelBytes = M * K * sizeof(bfloat16_t);
inline constexpr int ActBytes = Steps * ActPanelBytes;
inline constexpr int L0BankBytes = 32768;
inline constexpr int ActSubBytes = M * SubK * sizeof(bfloat16_t);        // 4 KiB
inline constexpr int ActFullBytes = (D / SubK) * ActSubBytes;            // 160 KiB
inline constexpr int WeightSlotBytes = PanelK * 128 * sizeof(bfloat16_t); // 64 KiB
inline constexpr int AccBankBytes = M * 128 * sizeof(float);              // 8 KiB
static_assert(ActBytes + kL1HeadSlots * K * N * sizeof(bfloat16_t) <= kAicL1Bytes);
static_assert(ActFullBytes + RingSlots * WeightSlotBytes <= kAicL1Bytes);
static_assert(SubK * 128 * sizeof(bfloat16_t) == L0BankBytes);

template <int Rows, int Cols>
using Mat = Tile<TileType::Mat, bfloat16_t, Rows, Cols, BLayout::ColMajor, Rows, Cols, SLayout::RowMajor, 512>;

// The previous layout concatenated 40 NZ matrices of 16x128.
// Each has exactly one M fractal, so two aligned K ranges generate
// the identical L1 offsets for all subpanels, including the K1024 cut.
template<int Width, int Offset>
__aicore__ inline void load_head_rows(__gm__ bfloat16_t* x, uint16_t rows)
{
    static_assert(Offset % SubK == 0 && Width % SubK == 0 && Offset + Width <= D);
    using TileX = Tile<TileType::Mat, bfloat16_t, M, Width, BLayout::ColMajor, DYNAMIC,
                       Width, SLayout::RowMajor, 512, PadValue::Zero>;
    using Extent = Shape<1, 1, 1, DYNAMIC, Width>;
    using Pitch = pto::Stride<M*D,M*D,M*D,D,1>;
    GlobalTensor<bfloat16_t, Extent, Pitch> src(x+Offset, Extent(1,1,1,rows,Width));
    TileX a(rows);
    TASSIGN(a, Offset * M * sizeof(bfloat16_t));
    TLOAD(a,src);
}

// PyPTO supplies standard BF16 NZ slabs with a full D pitch between N16 groups.
template <int Width>
__aicore__ inline void load_nz(__gm__ bfloat16_t* weight, int col, int step, int slot)
{
    Mat<PanelK, Width> panel;
    TASSIGN(panel, ActFullBytes + slot * WeightSlotBytes);
    using Extent = Shape<1, Width / 16, PanelK / 16, 16, 16>;
    using Pitch = pto::Stride<kVocabPerRank * D, D * 16, 256, 16, 1>;
    GlobalTensor<bfloat16_t, Extent, Pitch, Layout::NZ> src(weight + nz_offset(step * PanelK, col));
    TLOAD<TLoadL2Hint::NotAllocKeep>(panel, src);
}

__aicore__ inline void preload_head_k256(const HeadPacket& packet, int cluster)
{
    auto* weight = reinterpret_cast<__gm__ bfloat16_t*>(packet.weights);
    const int col = first_col(cluster);
    for (int idx = 0; idx < RingSlots; ++idx) load_nz<128>(weight, col, idx, idx);
}

template <int Width>
__aicore__ inline void compute_k256_step(int step, int slot, int acc_bank, event_t acc_ev)
{
    TileAcc<float, M, Width> acc;
    TASSIGN(acc, acc_bank * AccBankBytes);
    const int w_base = ActFullBytes + slot * WeightSlotBytes;
    wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
    constexpr int BlockK = SubK;
#pragma unroll
    for (int sub = 0; sub < PanelK / BlockK; ++sub) {
        const auto l0_ev = static_cast<event_t>(sub);
        Mat<M, BlockK> ma;
        Mat<PanelK, Width> mb;
        TileLeft<bfloat16_t, M, BlockK> a;
        TileRight<bfloat16_t, BlockK, Width> b;
        TASSIGN(ma, (step * PanelK + sub * BlockK) * M * sizeof(bfloat16_t));
        TASSIGN(mb, w_base);
        TASSIGN(a, sub * L0BankBytes);
        TASSIGN(b, sub * L0BankBytes);
        wait_flag(PIPE_M, PIPE_MTE1, l0_ev);
        TEXTRACT(a, ma, 0, 0);
        TEXTRACT(b, mb, sub * BlockK, 0);
        set_flag(PIPE_MTE1, PIPE_M, l0_ev);
        wait_flag(PIPE_MTE1, PIPE_M, l0_ev);
        if (step == 0 && sub == 0) {
            wait_flag(PIPE_FIX, PIPE_M, acc_ev);
            TMATMUL(acc, a, b);
        } else {
            TMATMUL_ACC(acc, acc, a, b);
        }
        set_flag(PIPE_M, PIPE_MTE1, l0_ev);
    }
}

// FIX rounds to BF16 at the same boundary as the old GM store. The
// destination is private to this tile and stays live until V0's cast.
template <int Width, typename Epilogue>
__aicore__ inline void publish(int tile, int bank, event_t event)
{
    TileAcc<float, M, Width> acc;
    TASSIGN(acc, bank * AccBankBytes);
    Tile<TileType::Vec, bfloat16_t, 7, Width> logits;
    TASSIGN(logits, Epilogue::raw(tile));
    set_flag(PIPE_M, PIPE_FIX, event);
    wait_flag(PIPE_M, PIPE_FIX, event);
    TEXTRACT<decltype(logits), decltype(acc), AccToVecMode::SingleModeVec0>(logits, acc, 0, 0);
    set_intra_block(PIPE_FIX, Epilogue::TileReady + tile);
    set_flag(PIPE_FIX, PIPE_M, event);
}

template <typename Epilogue>
__aicore__ inline void project_stream_k256(const HeadPacket& packet, int cluster, const Epilogue& epilogue)
{
    auto* x = reinterpret_cast<__gm__ bfloat16_t*>(packet.normalized);
    auto* weight = reinterpret_cast<__gm__ bfloat16_t*>(packet.weights);
    const int col = first_col(cluster);
    const bool narrow = cluster >= FullOwners;
    constexpr int steps = Tiles * StepsK256;
    static_assert(RingSlots == 3);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID5);
    constexpr int lead = RingSlots * PanelK;
    load_head_rows<lead, 0>(x, packet.rows);
    for (int i = 0; i < RingSlots; ++i)
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(i));
    load_head_rows<D - lead, lead>(x, packet.rows);

    for (int i = 0; i < steps; ++i) {
        const int tile = i / StepsK256, step = i % StepsK256;
        const int slot = i % RingSlots, bank = tile & 1;
        const auto event = static_cast<event_t>(4 + bank);
        const bool tail = narrow && tile == Tiles - 1;
        if (tail) compute_k256_step<96>(step, slot, bank, event);
        else compute_k256_step<128>(step, slot, bank, event);
        const int next = i + RingSlots;
        if (next < steps) {
            const auto credit = static_cast<event_t>(slot);
            set_flag(PIPE_MTE1, PIPE_MTE2, credit);
            wait_flag(PIPE_MTE1, PIPE_MTE2, credit);
            const int nt = next / StepsK256, ns = next % StepsK256;
            const int start = col + 128 * nt;
            if (narrow && nt == Tiles - 1) load_nz<96>(weight, start, ns, slot);
            else load_nz<128>(weight, start, ns, slot);
            set_flag(PIPE_MTE2, PIPE_MTE1, credit);
        } else if (next == steps) {
            // The last LM tile has retired at least 128 KiB of activation.
            PtoSetWaitFlag<PIPE_MTE1, PIPE_MTE2>(EVENT_ID6, EVENT_ID6);
            epilogue.prefetch(narrow);
        }
        if (step == StepsK256 - 1) {
            if (tail) publish<96,Epilogue>(tile, bank, event);
            else publish<128,Epilogue>(tile, bank, event);
        }
    }
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID5);
}
#endif
} // namespace head
} // namespace dsv41_k7::draft
