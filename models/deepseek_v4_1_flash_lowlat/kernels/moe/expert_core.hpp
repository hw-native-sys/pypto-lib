// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Shared W13/W2 primitives and local argument layout.
#pragma once
#include "contracts/router_arguments.hpp"
#include "contracts/route_plan.hpp"
#include "contracts/draft_arguments.hpp"
#include "contracts/local_layout.hpp"
#include "experts/routed_mx4_epilogue.hpp"
#include "trace.hpp"
#if defined(DSV41_MOE_TARGET_LEAF)
#include "contracts/scatter.hpp"
#endif
#include "experts/grouped_w13_adaptive.hpp"


namespace expert_kernels::moe {
using LocalContract = lowlat::TargetMoeContract;
using F4 = float4_e2m1x2_t;
using routed_epilogue::BF16;
using routed_epilogue::E8;
using routed_epilogue::ptr_of;

constexpr int N = LocalContract::kOwnerN, Hidden = LocalContract::kHidden;
constexpr int SmallK = 320, SmallGroups = 9, LargeK = 576;
constexpr int Components = LocalContract::kTopK, Tokens = LocalContract::kTokens,
              MaxRows = LocalContract::kMaxRows, ScaleStride = 32;
static_assert(Components == lowlat::kTopKExperts && Tokens == lowlat::kStepRows);
static_assert(N * lowlat::kNumClusters == lowlat::kHiddenSize);
// Local flags are disjoint from the MIX arrival and release IDs.
constexpr int Ready = grouped_w13::Ready, Free = grouped_w13::Free;
constexpr int SharedReady = LocalContract::Intra::kSharedReady;
constexpr int LaneOffset = LocalContract::kLaneOffset;
#if (defined(DSV41_MOE_TARGET_LEAF) || defined(DSV41_MOE_DRAFT_LEAF))
constexpr int W2Stages = LocalContract::kW2Stages;
#else
constexpr int W2Stages = 6;
#endif
#if (defined(DSV41_MOE_TARGET_LEAF) || defined(DSV41_MOE_DRAFT_LEAF))
// A logical route contributes six rows and can cost at most one M16 block
// after per-expert rounding. There are at most eight tokens times six routes.
#if defined(DSV41_MOE_DRAFT_LEAF)
constexpr int W2BatchRows = LocalContract::kDraftW2BatchRows;
#else
constexpr int W2BatchRows = LocalContract::kW2BatchRows;
#endif
#if defined(DSV41_MOE_DRAFT_LEAF)
constexpr int DraftW13Flag = LocalContract::kDraftW13Ffts;
constexpr int DraftW2Split = LocalContract::kDraftW2Split;
constexpr int DraftW2Flag = LocalContract::kDraftW2Ffts;
constexpr int DraftW2Intra = LocalContract::kDraftW2Intra;
#endif
#endif
#if defined(DSV41_MOE_DRAFT_LEAF)
// W13 Gate and Up are at 0 and 36 KiB. Total must remain outside
// both planes and outside the vector epilogue, even at M48/N192.
constexpr uint64_t RawUb=LocalContract::Ub::kDraftRaw,RawOther=LocalContract::Ub::kDraftRawOther,
                 TotalUb=LocalContract::Ub::kDraftTotal,OutUb=LocalContract::Ub::kDraftOutput;
static_assert(grouped_w13::Epilogue+8*192*9+1792<=RawUb);
static_assert(RawUb+MaxRows*N*4<=RawOther && RawOther+MaxRows*N*4<=TotalUb);
static_assert(TotalUb+Tokens*N*4<=OutUb && OutUb+Tokens*N*2<=190464);
#elif defined(DSV41_MOE_TARGET_LEAF)
// Shared Down writes the initial FP32 totals before the first W13
// result. Retain them above both W13 and the entire live W2 stream.
constexpr uint64_t RawUb = LocalContract::Ub::kDraftRaw, RawOther = LocalContract::Ub::kDraftRawOther;
constexpr uint64_t TotalUb=lowlat::moe::hybrid::TotalStart, OutUb=TotalUb+6144;
static_assert(RawUb + MaxRows*N*4 <= RawOther && RawOther + MaxRows*N*4 <= TotalUb);
static_assert(TotalUb + Tokens*N*4 <= OutUb && OutUb + Tokens*N*2 <= 192*1024);
#else
constexpr uint64_t RawOther = 49152;
static_assert(RawOther + MaxRows*N*4 <= 98304);
constexpr uint64_t RawUb = 0, TotalUb = 32768, OutUb = 38912;
#endif
constexpr uint64_t BMat = 32768, BScale = 81920;
constexpr uint64_t AccL0 = 0;
static_assert(MaxRows*N*sizeof(float) <= TotalUb);
static_assert(BMat + LargeK*N/2 <= BScale);
static_assert(SmallK*N/2 < 32768);

enum Argument {
    Weight, WeightScale, ExpertIndex, Experts = 8, RouteMask,
    RouteWeights = 14, Wire, Restore, CubeRows, Activation, ActivationScale,
    ShardTp = 24, RunW13, WireRow,
};

template <int M>
using Raw = Tile<TileType::Vec, float, M, N, BLayout::RowMajor, M, N, SLayout::NoneBox, 512>;
using Total = Raw<Tokens>;

#if defined(__DAV_CUBE__)
namespace scattered_w2 {
using Panel = lowlat::moe::W2Panel;

__aicore__ inline void configure_tail() {
    // One 160 x 16-byte matrix. ND2NZ supplies the high 16 zeros.
    set_mte2_nz_para((uint64_t{N} << 32) | (uint64_t{1} << 16) | 1);
}

__aicore__ inline void load(__gm__ uint8_t* src, int address) {
    constexpr auto hint = static_cast<uint8_t>(TLoadL2Hint::NotAllocDrop);
    auto* dst = reinterpret_cast<__cbuf__ uint8_t*>(static_cast<uintptr_t>(address));
    pto_copy_gm_to_cbuf_align_v2<uint8_t>(dst + Panel::kScaleOffset, src,
        0, 1, Panel::kHeadBytes, 0, 0, false, hint, 0, 0);
    pto_copy_gm_to_cbuf_multi_nd2nz<uint8_t>(dst + Panel::kTailOffset,
        src + Panel::kHeadBytes, 0, 16, hint, N, 16, 0);
}
} // namespace scattered_w2

__aicore__ inline void shared_down(__gm__ int64_t* args, int owner) {
    // The shared tensors immediately follow the nine routed metadata inputs
    // and the LUT. Shift the argument view by one for the shared projection helper.
    // Full TP8 computes this while AIV compacts W13. W2-only callers still need it.
    if(!args[RunW13]) routed_epilogue::aic_compute_shared_w2_preloaded(args+1, owner*N);
    using SharedAcc = TileAcc<float, 16, N>;
    SharedAcc shared; TASSIGN(shared, routed_epilogue::SW2_L0C_ACC);
    Total total; TASSIGN(total, TotalUb);
    set_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(LocalContract::Events::k4));
    wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(LocalContract::Events::k4));
    TMOV<Total, SharedAcc, AccToVecMode::DualModeSplitM, ReluPreMode::NoRelu>(total, shared);
    set_intra_block(PIPE_FIX, SharedReady);
    set_intra_block(PIPE_FIX, SharedReady+LaneOffset);
    set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(LocalContract::Events::k4));
    wait_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(LocalContract::Events::k4));
}

#endif

#if defined(__DAV_VEC__)
using FinalWireTile=Tile<TileType::Vec,BF16,Tokens,N,BLayout::RowMajor,Tokens,N,SLayout::NoneBox,512>;
__tf__ __aicore__ inline void restore_row(
    Total::TileDType __out__ out_arg, Total::TileDType __in__ total_arg, Raw<MaxRows>::TileDType __in__ raw_arg,
    float coefficient, FinalWireTile::TileDType __out__ final_arg, bool finish) {
    auto* out = (__ubuf__ float*)__cce_get_tile_ptr(out_arg);
    auto* total = (__ubuf__ float*)__cce_get_tile_ptr(total_arg);
    auto* raw = (__ubuf__ float*)__cce_get_tile_ptr(raw_arg);
    auto* wire = (__ubuf__ BF16*)__cce_get_tile_ptr(final_arg);
    __VEC_SCOPE__ {
        const MaskReg full=pset_b32(PAT_ALL), half=pset_b32(PAT_VL32);
        RegTensor<float> a,b,c,x,y,z,pa,pb,pc;
        vdup(a,0.0f,full,MODE_ZEROING);
        vdup(b,0.0f,full,MODE_ZEROING);
        vdup(c,0.0f,full,MODE_ZEROING);
        vlds(pa,total,0,NORM);
        vlds(pb,total,64,NORM);
        vlds(pc,total,128,NORM);
        #pragma clang loop unroll(disable)
        for(uint16_t i=0;i<6;++i){
            const uint16_t offset=i*N;
            vlds(x,raw,offset,NORM);
            vlds(y,raw,offset+64,NORM);
            vlds(z,raw,offset+128,NORM);
            vadd(a,a,x,full);
            vadd(b,b,y,full);
            vadd(c,c,z,half);
        }
        vmuls(x,a,coefficient,full);
        vmuls(y,b,coefficient,full);
        vmuls(z,c,coefficient,half);
        vadd(a,pa,x,full);
        vadd(b,pb,y,full);
        vadd(c,pc,z,half);
        vsts(a,out,0,NORM_B32,full);
        vsts(b,out,64,NORM_B32,full);
        vsts(c,out,128,NORM_B32,half);
        if (finish) {
            RegTensor<BF16> x16,y16,z16;
            vcvt(x16,a,full,ROUND_R,RS_DISABLE,PART_EVEN);
            vcvt(y16,b,full,ROUND_R,RS_DISABLE,PART_EVEN);
            vcvt(z16,c,half,ROUND_R,RS_DISABLE,PART_EVEN);
            vsts(x16,wire,0,PK_B32,full);
            vsts(y16,wire,64,PK_B32,full);
            vsts(z16,wire,128,PK_B32,half);
        }
    }
}

#endif
} // namespace expert_kernels::moe
