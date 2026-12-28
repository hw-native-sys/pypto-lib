// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
constexpr int Splits = 5, SplitStride = 8 * 512, Record = 16;
static_assert(STATS_V2 == PARTS + 8 * Splits * SplitStride * sizeof(float));
static_assert(QUERY >= STATS_V2 + 8 * Splits * Record * sizeof(float));

using attn_v2::oa_owner;
using attn_v2::oa_tile;
using attn_v2::token_of;
using attn_v2::comp_idx_of;
__aicore__ inline bool hc_owner(int block) { return (block & 7) == 7; }
__aicore__ inline int panel(int block) { return block - (block >> 3); }
__aicore__ inline bool norm_owner(int block) { return (block & 6) == 0; }
__aicore__ inline bool window_writer(int block) { return (block & 7) == 3 || (block & 7) == 6; }
__aicore__ inline bool window_owner(int block) { return (block & 6) == 4; }

// Independent Cube and Vector FFTS banks. 9/10 on Cube protect OB and
// layer retirement. No MLA vote can alias one on the MoE path.
enum CubeEvent : uint16_t {
    AllNorm = 1, AllRaw = 3, AllQueries = 4,
    AllParts = 7, AllCompressed = 12
};
// WindowRows is consumed on MTE2 before JointStats and the two
// independent head votes. Only then may V0 publish the next generation
// on flag 11. This leaves both sets of H1 flags disjoint from MLA.
enum VectorEvent : uint16_t { Heads = 9, WindowRows = 11, JointStats = 12, LastHeads = 13, PagesReady = 11 };
// The physical IDs are disjoint from MoE on each lane. Within MLA
// a receipt gates each new generation. V0 receives RawLocal before it
// returns QueryReady, ScoreReady before ProbReady, then both PV votes
// before MergeReady. JointStats orders MTE2 behind every score wait.
// The one-shot pipes never issue a free credit. Their only forward
// ticket is retired before the next FIX publication on the same ID.
enum Edge {
    Residual = 10, Normalized = 11, RawLocal = 13, Projection = 14,
    AllRawLocal = 3, NormReady = 5,
    QueryReady = 10, QueryV1 = 9, WindowInserted = 11, WindowV1 = 8,
    ScoreReady = 13, WindowScore = 6, ProbReady = 10, WindowProb = 7,
    CompressedReady = 13, PartsReady = 14, PartsV1 = 6,
    MergeReady = 10, MergeV1 = 9, Latent = 13
};
constexpr unsigned Lane0 = (1u << Residual) | (1u << Normalized) | (1u << RawLocal) | (1u << Projection) |
    (1u << QueryReady) | (1u << WindowInserted) | (1u << ScoreReady) | (1u << ProbReady) |
    (1u << CompressedReady) | (1u << PartsReady) | (1u << MergeReady);
constexpr unsigned Lane1 = (1u << RawLocal) | (1u << AllRawLocal) | (1u << NormReady) |
    (1u << QueryV1) | (1u << WindowV1) | (1u << WindowScore) | (1u << WindowProb) |
    (1u << CompressedReady) | (1u << PartsV1) | (1u << MergeV1) | (1u << Latent);
template<int Rows>
using LocalPipe = TPipe<Projection, Direction::DIR_C2V, Rows * 64 * sizeof(float), 2, 2, true>;
static_assert(TPipeFreeCredit<2>::kInitialFreeCredits == 0 && TPipeFreeCredit<2>::SyncPeriod == 2);
constexpr unsigned CubeMask = (1u << AllNorm) | (1u << AllRaw) | (1u << AllQueries) |
                              (1u << AllParts) | (1u << AllCompressed);
constexpr unsigned VectorMask = (1u << JointStats) | (1u << WindowRows) | (1u << Heads) |
                                (1u << LastHeads) | (1u << PagesReady);
static_assert((VectorMask & 0x139u) == 0, "Reserve HC prefix and full-set FFTS votes");
static_assert(Latent < reuse_pair::ObTicket && mega_sync::AIV1_OFFSET == 16);
struct L1 {
    static constexpr int qa = 0, a = Bank::qa, sa = a + 16 * 5120;
    static constexpr int qb = 0, bx = 172032;
    static constexpr int oa = Bank::ob, y = Bank::full, sy = y + 16 * 4352;
    static constexpr int out = reuse_pair::ObActivation, out_s = reuse_pair::ObScales;
    static_assert(sa + 16 * 160 <= 524288 && bx >= qb + Bank::qb);
    static_assert(bx + 16 * 1320 <= GATHER_Q_WIDE && sy + 2048 <= 524288);
    static_assert(Bank::ob == reuse_pair::GateBase && out == Bank::ob + 32 * 5120 * 2);
    static_assert(out + 16384 == out_s && out_s + 512 <= 524288);
};
__aicore__ inline int output_tile(int b) { return 2 * oa_tile(b) + int(!oa_owner(b)); }
constexpr int RotaryUb = 53248;
using UpperPipe = LocalPipe<8>;
#ifdef __DAV_CUBE__
#include "cube.hpp"
#else
#include "vector.hpp"
#endif
