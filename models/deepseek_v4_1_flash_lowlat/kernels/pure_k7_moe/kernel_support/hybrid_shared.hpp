// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include "../dsv41_k7/moe_draft_local_contract.hpp"
namespace shared_pipeline {
using namespace mk2_fused;
// Slab four is loaned to Shared Down until its last MTE1 read.
constexpr int SharedBase=shape::WeightL1+(shape::WeightDepth-1)*shape::Record;
static_assert(SW2_L1_SW+1600<=shape::WeightSlab);
static_assert(SharedBase%512==0 && SharedBase+SW2_L1_SW+1600<=512*1024);

template<bool Input=true,bool Weight=true>
__aicore__ inline void load(__gm__ int64_t* args,int w2_col) {
    constexpr int G = SHARED_W2_K / MX_GROUP; // 10
    using MatX = Tile<TileType::Mat, F8, T_PAD, SHARED_W2_K, BLayout::ColMajor, T_PAD, SHARED_W2_K, SLayout::RowMajor, 512>;
    using MatSX = Tile<TileType::Mat, E8, T_PAD, G, BLayout::RowMajor, T_PAD, G, SLayout::RowMajor, 32>;
    using MatSW = Tile<TileType::Mat, E8, G, W2_N, BLayout::ColMajor, G, W2_N, SLayout::ColMajor, 32>;
    MatX mx;  TASSIGN(mx, SharedBase + SW2_L1_X);
    MatSX msx; TASSIGN(msx, SharedBase + SW2_L1_SX);
    MatSW msw; TASSIGN(msw, SharedBase + SW2_L1_SW);

    GlobalTensor<F8, pto::Shape<1, 1, 1, T_PAD, SHARED_W2_K>, pto::Stride<5120, 5120, 5120, SHARED_W2_K, 1>, pto::Layout::ND>
        gx(ptr_of<F8>(args, ARG_SHARED_X));
    GlobalTensor<E8, TileShape2D<E8, T_PAD, G, pto::Layout::MX_A_ZZ>, BaseShape2D<E8, T_PAD, G, pto::Layout::MX_A_ZZ>, pto::Layout::MX_A_ZZ>
        gsx(ptr_of<E8>(args, ARG_SHARED_SX));
    using Raw = Tile<TileType::Mat,uint8_t,1,SHARED_W2_K*W2_N,BLayout::RowMajor,
                     1,SHARED_W2_K*W2_N,SLayout::NoneBox,512>;
    Raw raw; TASSIGN(raw,SharedBase+SW2_L1_W);
    GlobalTensor<uint8_t,Shape<1,1,1,1,SHARED_W2_K*W2_N>,pto::Stride<1,1,1,1,1>,Layout::ND>
        gw(ptr_of<uint8_t>(args, ARG_SHARED_W) + (int64_t)w2_col * SHARED_W2_K);
    GlobalTensor<E8, TileShape2D<E8, G, W2_N, pto::Layout::MX_B_NN>, BaseShape2D<E8, G, W2_N, pto::Layout::MX_B_NN>, pto::Layout::MX_B_NN>
        gsw(ptr_of<E8>(args, ARG_SHARED_SW) + (int64_t)w2_col * G);

    if constexpr (Input) {
        TLOAD(mx, gx);
        TLOAD(msx, gsx);
    }
    if constexpr (Weight) {
        TLOAD<TLoadL2Hint::NotAllocKeep>(raw, gw);
        TLOAD<TLoadL2Hint::NotAllocKeep>(msw, gsw);
    }
    if constexpr (Input) set_flag(PIPE_MTE2,PIPE_MTE1,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k7));
}

// The ten input exponents and five K64 slices fit at once. Keep five
// separate K64 MADs with their original K order and FP32 boundaries.
constexpr int Blocks = SHARED_W2_K / 64;
constexpr int BStep = 64 * W2_N, AStep = T_PAD * 64;
static_assert(Blocks == 5 && Blocks * BStep <= 65536 && Blocks * BStep / 16 <= 4096);
static_assert(Blocks * AStep <= 65536 && Blocks * AStep / 16 <= 4096);
using LeftA = Tile<TileType::Left, F8, T_PAD, 64, BLayout::ColMajor, T_PAD, 64, SLayout::RowMajor, 512>;
using ScaleA = Tile<TileType::ScaleLeft, E8, T_PAD, 2, BLayout::RowMajor, T_PAD, 2, SLayout::RowMajor, 32>;
using RightB = Tile<TileType::Right, F8, 64, W2_N, BLayout::RowMajor, 64, W2_N, SLayout::ColMajor, 512>;
using ScaleB = Tile<TileType::ScaleRight, E8, 2, W2_N, BLayout::ColMajor, 2, W2_N, SLayout::ColMajor, 32>;

__aicore__ inline void stage_weights() {
    constexpr int G = SHARED_W2_K / MX_GROUP;
    // PyPTO supplies NZ [N/32, K, 32]. Transpose each K64 slice on the
    // L1-to-L0B extract. The MX_B_NN scale pairs already follow output columns.
    using MatW = Tile<TileType::Mat, F8, SHARED_W2_K, W2_N, BLayout::ColMajor, SHARED_W2_K, W2_N, SLayout::RowMajor, 512>;
    using MatSW = Tile<TileType::Mat, E8, G, W2_N, BLayout::ColMajor, G, W2_N, SLayout::ColMajor, 32>;
    MatW mw; TASSIGN(mw, SharedBase + SW2_L1_W);
    MatSW msw; TASSIGN(msw, SharedBase + SW2_L1_SW);
    // X4 is queued after the Down weights. Its MTE2 -> MTE1 #6 has
    // been consumed and FFN's final M -> MTE1 returned all of L0B.
#pragma unroll
    for (int i = 0; i < Blocks; ++i) {
        RightB b; TASSIGN(b, i * BStep);
        ScaleB sb; TASSIGN(sb, GetScaleAddr(b.data()));
        TEXTRACT(b, mw, i * 64, 0);
        TEXTRACT(sb, msw, i * 2, 0);
    }
}

__aicore__ inline void compute() {
    constexpr int G = SHARED_W2_K / MX_GROUP;
    using MatX = Tile<TileType::Mat, F8, T_PAD, SHARED_W2_K, BLayout::ColMajor, T_PAD, SHARED_W2_K, SLayout::RowMajor, 512>;
    using MatSX = Tile<TileType::Mat, E8, T_PAD, G, BLayout::RowMajor, T_PAD, G, SLayout::RowMajor, 32>;
    using AccT = Tile<TileType::Acc, float, T_PAD, W2_N, BLayout::ColMajor, T_PAD, W2_N, SLayout::RowMajor, 1024>;
    MatX mx; TASSIGN(mx, SharedBase + SW2_L1_X);
    MatSX msx; TASSIGN(msx, SharedBase + SW2_L1_SX);
    AccT acc; TASSIGN(acc, SW2_L0C_ACC);
    wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k7));
#pragma unroll
    for (int i = 0; i < Blocks; ++i) {
        LeftA a; TASSIGN(a, i * AStep);
        ScaleA sa; TASSIGN(sa, GetScaleAddr(a.data()));
        TEXTRACT(a, mx, 0, i * 64);
        TEXTRACT(sa, msx, 0, i * 2);
    }
    set_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k0));
    wait_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k0));
#pragma unroll
    for (int i = 0; i < Blocks; ++i) {
        LeftA a; TASSIGN(a, i * AStep);
        ScaleA sa; TASSIGN(sa, GetScaleAddr(a.data()));
        RightB b; TASSIGN(b, i * BStep);
        ScaleB sb; TASSIGN(sb, GetScaleAddr(b.data()));
        if (i == 0) TMATMUL_MX(acc, a, sa, b, sb);
        else TMATMUL_MX(acc, acc, a, sa, b, sb);
    }
    set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k0));
    wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k0));
}
} // namespace shared_pipeline
