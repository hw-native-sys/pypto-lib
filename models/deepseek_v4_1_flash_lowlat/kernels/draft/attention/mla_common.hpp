// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

#include "../arguments.hpp"
#include "../hc_reduce.hpp"

namespace lowlat::draft::reuse_mla {
using namespace pto;
using LocalContract = DraftTailContract;
using Args = draft_group::Layer<false>;
using ::data;
__aicore__ inline bool hc_owner(int block) { return (block & 7) == 7; }
__aicore__ inline int panel(int block) { return block - (block >> 3); }
// Swap c3 and c12 so none of the fourteen window lanes also has
// to wait for a late rotary QB tile before it can start its gather.
__aicore__ inline int qb_column(int block) { return (block == 3 ? 12 : block == 12 ? 3 : block) * 128; }
__aicore__ inline bool is_rope_tail(int block) { return qb_column(block) % 512 == 384; }
__aicore__ inline bool window_owner(int block) { return block < kSpecDraftTokens; }       // c0..6 (7 tokens)
__aicore__ inline bool coeff_owner(int block) { return block >= 8 && block < 12; }        // c8..11 V1 (four rows per worker)
// One worker per row. c24 V0 supplies the physical padding row so
// every one of the eight QB readers' rows has a well-defined encoding.
__aicore__ inline bool norm_owner_v0(int block) { return block == 24; }
__aicore__ inline bool norm_owner_v1(int block) { return block >= 24 && block < 31; }
__aicore__ inline bool window_writer(int block) { return block >= 16 && block < 23; }     // c16..22 V1 (7 rows)

// Pipe & synchronization IDs (all strictly disjoint per direction).
constexpr int C2V = 0;
constexpr auto ONE = TileSplitAxis::TILE_NO_SPLIT;
// On L0 the producer may reach FIX before the V0 fresh-square reader
// has finished its last MTE2 load. TPipe reserves its first slot without
// waiting for a free credit. Keep both slots out of all HC and KV storage.
constexpr int QueryPipeUb = LocalContract::Ub::kQueryPipe;
constexpr int QuerySlot = 8 * 128 * sizeof(float);
using QBPipe = TPipe<C2V, Direction::DIR_C2V, QuerySlot, 2, 2, true>;

enum LocalEdge {
    RawLocal = LocalContract::Intra::kRawLocal,
    NormReady = LocalContract::Intra::kNormReady,
    QueryReady = LocalContract::Intra::kQueryReady,
    HcProjReady = LocalContract::Intra::kHcProjectionReady,
    WindowKvReady = LocalContract::Intra::kWindowPLow,
};
enum CubeFfts {
    AllNorm = LocalContract::Ffts::k1,
    QueryPrefix = LocalContract::Ffts::k2,
    AllRaw = LocalContract::Ffts::k3,
    AllQueries = LocalContract::Ffts::k4,
    HcProjDone = LocalContract::Ffts::k7,
};
constexpr int WindowRows = LocalContract::Ffts::kVocabDone;
constexpr int QaBytes = LocalContract::L1::kQaBytes;
constexpr int QKV_X_BASE = LocalContract::L1::kQkvXBase;
constexpr int QB_X_BASE = LocalContract::L1::kQbXBase;
constexpr int QbSuffix = 416 * 1024;
constexpr int QbLead = 512 * 128;
constexpr int QbRest = 768 * 128;
constexpr int QbCodes = QbLead;
constexpr int WindowFree = 12;
static_assert(QbSuffix + QbRest == 512 * 1024);
static_assert(QKV_X_BASE + 16 * (5120 + 160) <= QbSuffix);
static_assert(QbCodes + 128 * 40 <= fast::WindowKeys);
static_assert(fast::WindowKeys + 3 * 65536 <= QB_X_BASE);
static_assert(QB_X_BASE + 16 * (1280 + 40) <= QbSuffix);
}  // namespace lowlat::draft::reuse_mla
