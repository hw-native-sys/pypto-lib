// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
/*
Adapted from DeepGEMM-Ascend.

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

#include <cstdint>
#include <c_api/asc_simd.h>
#include <pto/pto-inst.hpp>
#include <pto/npu/a5/utils.hpp>
#include "tensor.h"
#include "intrinsic.h"

namespace {
using namespace pto;

constexpr int InputWidth = 15360;
constexpr int OutputWidth = 5120;
constexpr int NTile = 160;
constexpr int KTile = 256;
constexpr int MadK = 128;
constexpr int DataBanks = 4;
constexpr int ScaleBanks = 2;
constexpr int Groups = InputWidth / KTile;
constexpr int PairsPerTile = KTile / 64;
constexpr auto ActivationHint = TLoadL2Hint::NormalFirstVictim;
constexpr auto WeightHint = TLoadL2Hint::NotAllocKeep;

using Fp8 = float8_e4m3_t;
using E8m0 = float8_e8m0_t;
using DataShape = Shape<1, 1, 1, DYNAMIC, DYNAMIC>;
using DataStride = pto::Stride<1, 1, 1, DYNAMIC, 1>;

template <typename T>
__aicore__ __gm__ T* data(__gm__ int64_t* args, int i) {
    const auto* tensor = reinterpret_cast<__gm__ Tensor*>(args[i]);
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

template <int Rows, TLoadL2Hint Hint>
__aicore__ inline void loadData(__gm__ Fp8* ptr, unsigned addr) {
    using Tile = pto::Tile<TileType::Mat, Fp8, Rows, KTile, BLayout::ColMajor,
                           DYNAMIC, DYNAMIC, SLayout::RowMajor, 512>;
    Tile tile(Rows, KTile);
    TASSIGN(tile, addr);
    GlobalTensor<Fp8, DataShape, DataStride> gm(ptr, DataShape(Rows, KTile), DataStride(InputWidth));
    TLOAD<Hint>(tile, gm);
}

template <int Rows, int Pairs, TLoadL2Hint Hint>
__aicore__ inline void loadScales(__gm__ int16_t* ptr, int stride, int pairs, unsigned addr) {
    using Tile = pto::Tile<TileType::Mat, E8m0, Pairs * 2, Rows, BLayout::ColMajor,
                           DYNAMIC, DYNAMIC, SLayout::ColMajor, 32>;
    using ScaleShape = Shape<1, 1, DYNAMIC, DYNAMIC, 2>;
    using ScaleStride = pto::Stride<1, 1, DYNAMIC, 2, 1>;
    Tile tile(pairs * 2, Rows);
    TASSIGN(tile, addr);
    GlobalTensor<E8m0, ScaleShape, ScaleStride, Layout::MX_B_ND> gm(
        reinterpret_cast<__gm__ E8m0*>(ptr), ScaleShape(pairs, Rows), ScaleStride(stride * 2));
    TLOAD<Hint>(tile, gm);
}

template <int M, int MadN, int ScaleGroups>
__aicore__ void project(__gm__ int64_t* args, int rows) {
    constexpr int ScalePairs = ScaleGroups * PairsPerTile;
    constexpr int PhysicalN = (MadN + 31) / 32 * 32;
    constexpr int BData = DataBanks * M * KTile;
    constexpr int AScale = BData + DataBanks * NTile * KTile;
    constexpr int BScale = AScale + ScaleBanks * M * ScalePairs * 2;
    static_assert(BScale + ScaleBanks * NTile * ScalePairs * 2 <= 512 * 1024);

    using AMat = Tile<TileType::Mat, Fp8, M, KTile, BLayout::ColMajor,
                      M, KTile, SLayout::RowMajor, 512>;
    using BMat = Tile<TileType::Mat, Fp8, KTile, NTile, BLayout::RowMajor,
                      KTile, NTile, SLayout::ColMajor, 512>;
    using ASMat = Tile<TileType::Mat, E8m0, M, ScalePairs * 2, BLayout::RowMajor,
                       M, ScalePairs * 2, SLayout::RowMajor, 32>;
    using BSMat = Tile<TileType::Mat, E8m0, ScalePairs * 2, NTile, BLayout::ColMajor,
                       ScalePairs * 2, NTile, SLayout::ColMajor, 32>;
    using AOperand = TileLeftCompact<Fp8, M, MadK, DYNAMIC, DYNAMIC>;
    using BOperand = TileRightCompact<Fp8, MadK, PhysicalN, DYNAMIC, DYNAMIC>;
    using ASOperand = TileLeftScaleCompact<E8m0, M, MadK / 32, DYNAMIC, DYNAMIC>;
    using BSOperand = TileRightScaleCompact<E8m0, MadK / 32, PhysicalN, DYNAMIC, DYNAMIC>;
    using Acc = TileAccCompact<float, M, PhysicalN, DYNAMIC, DYNAMIC>;

    auto* payload = data<Fp8>(args, 0);
    auto* weight = data<Fp8>(args, 1);
    auto* scales = data<int16_t>(args, 2);
    auto* weightScales = data<int16_t>(args, 3);
    auto* output = data<bfloat16_t>(args, 4);
    constexpr int ColTiles = OutputWidth / NTile;
    const int tiles = rows / M * ColTiles;
    const int workers = get_block_num(args);

    asc_set_mmad_direction_n();
    for (int tile = get_block_idx(args); tile < tiles; tile += workers) {
        const int row = tile / ColTiles * M;
        const int col = tile % ColTiles * NTile;
        for (int i = 0; i < DataBanks + ScaleBanks; ++i) {
            asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(i));
        }
        asc_sync_notify(PIPE_M, PIPE_MTE1, EVENT_ID0);
        asc_sync_notify(PIPE_M, PIPE_MTE1, EVENT_ID1);

        for (int group = 0; group < Groups; ++group) {
            const int k = group * KTile;
            const int dataBank = group % DataBanks;
            const int scaleBank = group / ScaleGroups % ScaleBanks;
            const int groupInChunk = group % ScaleGroups;
            const auto dataEvent = static_cast<event_t>(dataBank);
            const auto scaleEvent = static_cast<event_t>(DataBanks + scaleBank);
            const unsigned aAddr = dataBank * M * KTile;
            const unsigned bAddr = BData + dataBank * NTile * KTile;
            const unsigned asAddr = AScale + scaleBank * M * ScalePairs * 2;
            const unsigned bsAddr = BScale + scaleBank * NTile * ScalePairs * 2;
            const bool lastGroup = group == Groups - 1;

            asc_sync_wait(PIPE_MTE1, PIPE_MTE2, dataEvent);
            loadData<M, ActivationHint>(payload + static_cast<int64_t>(row) * InputWidth + k, aAddr);
            loadData<NTile, WeightHint>(weight + col * InputWidth + k, bAddr);
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, dataEvent);
            if (groupInChunk == 0) {
                const int remaining = Groups - group;
                const int pairs = (remaining < ScaleGroups ? remaining : ScaleGroups) * PairsPerTile;
                asc_sync_wait(PIPE_MTE1, PIPE_MTE2, scaleEvent);
                loadScales<M, ScalePairs, ActivationHint>(scales + k / 64 * rows + row, rows, pairs, asAddr);
                loadScales<NTile, ScalePairs, WeightHint>(
                    weightScales + k / 64 * OutputWidth + col, OutputWidth, pairs, bsAddr);
                asc_sync_notify(PIPE_MTE2, PIPE_MTE1, scaleEvent);
            }
            asc_sync_wait(PIPE_MTE2, PIPE_MTE1, dataEvent);

            AMat am;
            BMat bm;
            ASMat asmTile;
            BSMat bsm;
            TASSIGN(am, aAddr);
            TASSIGN(bm, bAddr);
            TASSIGN(asmTile, asAddr);
            TASSIGN(bsm, bsAddr);
            for (int n = 0; n < NTile; n += MadN) {
                Acc acc(M, MadN);
                TASSIGN(acc, n * M * sizeof(float));
                for (int half = 0; half < KTile / MadK; ++half) {
                    const auto madEvent = static_cast<event_t>(half);
                    const int kInner = half * MadK;
                    const int scaleInner = (groupInChunk * KTile + kInner) / 32;
                    AOperand a(M, MadK);
                    BOperand b(MadK, MadN);
                    ASOperand as(M, MadK / 32);
                    BSOperand bs(MadK / 32, MadN);
                    TASSIGN(a, half * M * MadK);
                    TASSIGN(b, half * MadN * MadK);
                    TASSIGN(as, GetScaleAddr(a.data()));
                    TASSIGN(bs, GetScaleAddr(b.data()));

                    asc_sync_wait(PIPE_M, PIPE_MTE1, madEvent);
                    if (n == 0) {
                        TEXTRACT(a, am, 0, kInner);
                    }
                    TEXTRACT(b, bm, kInner, n);
                    if (groupInChunk == 0 && n == 0 && half == 0) {
                        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, scaleEvent);
                    }
                    if (n == 0) {
                        TEXTRACT(as, asmTile, 0, scaleInner);
                    }
                    TEXTRACT(bs, bsm, scaleInner, n);
                    asc_sync_notify(PIPE_MTE1, PIPE_M, madEvent);
                    asc_sync_wait(PIPE_MTE1, PIPE_M, madEvent);
                    if (group == 0 && half == 0) {
                        TMATMUL_MX<AccPhase::Partial>(acc, a, as, b, bs);
                    } else if (lastGroup && half == 1) {
                        TMATMUL_MX<AccPhase::Final>(acc, acc, a, as, b, bs);
                    } else {
                        TMATMUL_MX<AccPhase::Partial>(acc, acc, a, as, b, bs);
                    }
                    asc_sync_notify(PIPE_M, PIPE_MTE1, madEvent);
                }
                if (lastGroup) {
                    GlobalTensor<bfloat16_t, DataShape, DataStride> gm(
                        output + static_cast<int64_t>(row) * OutputWidth + col + n, DataShape(M, MadN), DataStride(OutputWidth));
                    TSTORE<TStoreL2Hint::NotAllocClean, STPhase::Final>(gm, acc);
                }
            }
            asc_sync_notify(PIPE_MTE1, PIPE_MTE2, dataEvent);
            if (groupInChunk == ScaleGroups - 1 || lastGroup) {
                asc_sync_notify(PIPE_MTE1, PIPE_MTE2, scaleEvent);
            }
        }
        for (int i = 0; i < DataBanks + ScaleBanks; ++i) {
            asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(i));
        }
        asc_sync_wait(PIPE_M, PIPE_MTE1, EVENT_ID0);
        asc_sync_wait(PIPE_M, PIPE_MTE1, EVENT_ID1);
        if (tile + workers < tiles) {
            // Retire the previous tile's BF16 stores before reusing its accumulator slots.
            asc_sync_notify(PIPE_FIX, PIPE_M, EVENT_ID0);
            asc_sync_wait(PIPE_FIX, PIPE_M, EVENT_ID0);
        }
    }
}
} // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    const int rows = reinterpret_cast<__gm__ Tensor*>(args[0])->shapes[0];
    if (rows == 32) {
        project<32, 160, 60>(args, rows);
    } else if (rows == 64) {
        project<64, 160, 60>(args, rows);
    } else if (rows == 128) {
        project<128, 160, 49>(args, rows);
    } else {
        project<256, 80, 14>(args, rows);
    }
}
