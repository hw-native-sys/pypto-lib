// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// M5 split: shared MK2 W13/W2 core primitives and local ABI geometry.
#pragma once
#include "dsv41_k7/moe_if.hpp"
#include "dsv41_k7/moe_p5.hpp"
#include "dsv41_k7/draft_if.hpp"
#include "dsv41_k7/moe_draft_local_contract.hpp"
#include "kernel_support/routed_mx4_epilogue.hpp"
#include "trace.hpp"
#if defined(DSV41_MOE_TARGET_LEAF)
#include "dsv41_k7/moe_scatter.hpp"
#endif
#include "kernel_support/grouped_w13_adaptive.hpp"


namespace track3::moe {
using LocalContract = dsv41_k7::TargetMoeContract;
using F4 = float4_e2m1x2_t;
using mk2_fused::BF16;
using mk2_fused::E8;
using mk2_fused::ptr_of;

constexpr int N = LocalContract::kOwnerN, Hidden = LocalContract::kHidden;
constexpr int SmallK = 320, SmallGroups = 9, LargeK = 576;
constexpr int Components = LocalContract::kTopK, Tokens = LocalContract::kTokens,
              MaxRows = LocalContract::kMaxRows, ScaleStride = 32;
static_assert(Components == dsv41_k7::kTopKExperts && Tokens == dsv41_k7::kStepRows);
static_assert(N * dsv41_k7::kNumClusters == dsv41_k7::kHiddenSize);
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
constexpr uint64_t TotalUb=dsv41_k7::moe::hybrid::TotalStart, OutUb=TotalUb+6144;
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

#if defined(DSV41_MOE_DRAFT_LEAF)
struct DraftLaunch {
    const __gm__ volatile uint32_t* data;
    __aicore__ explicit inline DraftLaunch(__gm__ int64_t* args)
        : data(ptr_of<uint32_t>(args, Experts)) {}
    __aicore__ inline void acquire() const {
        auto* p=const_cast<__gm__ uint32_t*>(data);
        dcci(p, SINGLE_CACHE_LINE);
        dsb(DSB_DDR);
    }
    __aicore__ inline void acquire_tail() const {
        dcci(const_cast<__gm__ uint32_t*>(data)+16,SINGLE_CACHE_LINE);
        dsb(DSB_DDR);
    }
    __aicore__ inline uint32_t read(int slot) const {
        return data[slot+4];
    }
};
#endif

#if defined(DSV41_MOE_TARGET_LEAF)
namespace p5 = dsv41_k7::moe::p5;

__aicore__ __attribute__((noinline)) inline void mark_moe_ticket(
    const dsv41_k7::EngineProgress &progress, uint32_t epoch, uint32_t flag)
{
    progress.mark(dsv41_k7::EnginePhasePoint::kMoeTicket, (epoch << 12) | flag);
}

struct ReadyWords {
    __gm__ uint32_t* words;
    uint32_t epoch;
    dsv41_k7::EngineProgress progress{};

    __aicore__ explicit ReadyWords(__gm__ int64_t* args)
        : words(reinterpret_cast<__gm__ uint32_t*>(args[p5::ControlArg])), epoch(0) {}

    __aicore__ inline uint32_t read(int flag) const {
        return __builtin_cce_ld_dev(words + flag*p5::SignalWords, 0);
    }

    __aicore__ __attribute__((noinline)) inline void publish(int flag, uint32_t value) const {
        __builtin_cce_st_dev(value, words + flag*p5::SignalWords, 0);
        dsb(DSB_DDR);
    }

    __aicore__ inline void wait(int flag) const {
        if (progress.address) mark_moe_ticket(progress, epoch, flag);
        while (read(flag) != epoch) {}
    }
};
#endif

#if defined(DSV41_MOE_TARGET_LEAF) && DSV41_PROFILE_MODE == 1
__aicore__ __attribute__((noinline)) inline void mark_phase(PhaseTrace& trace, dsv41_k7::ProfStageId stage) {
    trace.mark(stage);
}
#else
__aicore__ inline void mark_phase(PhaseTrace& trace, dsv41_k7::ProfStageId stage) {
    trace.mark(stage);
}
#endif

#if defined(__DAV_CUBE__)
#if defined(DSV41_MOE_TARGET_LEAF)
__aicore__ inline uint32_t front_window(__gm__ int64_t* args, int slot) {
    return p5::front_window(ptr_of<int32_t>(args, RouteMask)[slot]);
}

template <int Width>
__aicore__ __attribute__((noinline)) inline void cube_panel_p5(
    __gm__ int64_t* args, int slot, int expert, int col, bool reused, bool scale_tail, bool chain
) {
    const auto window = front_window(args, slot);
    const int row = window >> 8;
    switch (window & 255) {
        case 16: grouped_w13::w13_cube<Width,288,false,16>(args, expert, col, reused, row, scale_tail, chain); break;
        case 32: grouped_w13::w13_cube<Width,288,false,32>(args, expert, col, reused, row, scale_tail, chain); break;
        default: grouped_w13::w13_cube<Width,288,false,48>(args, expert, col, reused, row, scale_tail, chain); break;
    }
}
#endif

#if defined(DSV41_MOE_DRAFT_LEAF)
template <int Rows, int Width, int Step>
__aicore__ __attribute__((noinline)) inline void draft_window_mad(
    __gm__ int64_t* args, int expert, int column, bool reused, int first)
{
    if (reused) {
        set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(LocalContract::Events::k6));
        wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(LocalContract::Events::k6));
    }
    grouped_w13::load_x4<Rows>(args, first);
    grouped_w13::w13_cube<Width, 288, false, Rows, Step>(args, expert, column, reused);
}

template <int Width, int Step = grouped_w13::k192::BlockK<Width>>
__aicore__ __attribute__((noinline)) inline void draft_window_panel(
    __gm__ int64_t* args, int slot, int expert, int column, bool reused, unsigned live_mask=0)
{
    const auto window = dsv41_k7::moe::p5::front_window(live_mask ? live_mask :
        static_cast<int>(__builtin_cce_ld_dev(reinterpret_cast<__gm__ uint32_t*>(ptr_of<int32_t>(args, RouteMask) + slot), 0)));
    const int first = window >> 8;
    switch (window & 255) {
        case 16: draft_window_mad<16, Width, Step>(args, expert, column, reused, first); break;
        case 32: draft_window_mad<32, Width, Step>(args, expert, column, reused, first); break;
        default: draft_window_mad<48, Width, Step>(args, expert, column, reused, first); break;
    }
}
#endif

template <int Width, bool SeparateScales = false>
__aicore__ inline void cube_panel(__gm__ int64_t* args, int slot, int expert, int col, bool reused, bool chain = false) {
#if defined(DSV41_MOE_TARGET_LEAF)
    cube_panel_p5<Width>(args, slot, expert, col, reused, SeparateScales, chain);
#elif defined(DSV41_MOE_DRAFT_LEAF)
    draft_window_panel<Width>(args, slot, expert, col, reused);
#else
    grouped_w13::w13_cube<Width,288,SeparateScales>(args, expert, col, reused);
#endif
}

template <bool NextN96 = false>
__aicore__
#if defined(DSV41_MOE_TARGET_LEAF)
__attribute__((noinline))
#endif
inline void cube_full(__gm__ int64_t* args, int slot, int expert, int next_expert = -1, int next_col = 0) {
#if defined(DSV41_MOE_TARGET_LEAF)
    const auto window = front_window(args, slot);
    const int row = window >> 8;
    switch (window & 255) {
        case 16: grouped_w13::w13_full_cube<NextN96,16>(args, expert, next_expert, next_col, row); break;
        case 32: grouped_w13::w13_full_cube<NextN96,32>(args, expert, next_expert, next_col, row); break;
        default: grouped_w13::w13_full_cube<NextN96,48>(args, expert, next_expert, next_col, row); break;
    }
#else
    grouped_w13::w13_full_cube<NextN96>(args, expert, next_expert, next_col);
#endif
}
#else
__aicore__
#if defined(DSV41_MOE_TARGET_LEAF)
__attribute__((noinline))
#endif
inline void vector_panel(__gm__ int64_t* args, int slot, int col, int panel, uint16_t width
#if defined(DSV41_MOE_TARGET_LEAF)
    , const ReadyWords& ready
#endif
) {
    grouped_w13::w13_vector(args, slot, col, panel, width);
#if defined(DSV41_MOE_TARGET_LEAF)
    ready.publish(p5::panel(slot,panel), ready.epoch);
#endif
}
#endif

using dsv41_k7::moe::p5::w13_job;

template <int M>
using Raw = Tile<TileType::Vec, float, M, N, BLayout::RowMajor, M, N, SLayout::NoneBox, 512>;
using Total = Raw<Tokens>;

#if !(defined(DSV41_MOE_TARGET_LEAF) || defined(DSV41_MOE_DRAFT_LEAF))
namespace tail {
constexpr int Stages = W2Stages, SlotStride = 36864, RingL1 = 65536;
constexpr int BOffset = 8704, SOffset = 34304;
constexpr int WeightPrefix = 20480, WeightTail = 2560;
constexpr int ScaleRows = 10, ScalePrefixCols = 128, ScaleCols = 160;
constexpr int ScalePrefix = ScaleRows*ScalePrefixCols, ScaleTail = N;
constexpr int WeightBytes = WeightPrefix+WeightTail, ScaleBytes = ScalePrefix+ScaleTail;
static_assert(WeightBytes == N*288/2 && ScaleBytes == N*9);
static_assert(RingL1+Stages*SlotStride <= 512*1024);
static_assert(SOffset+ScaleRows*ScaleCols <= SlotStride);

enum class Credit { SendReady, WaitReady, SendFree, WaitFree };

template <Credit Kind, int Id>
__aicore__ inline void act() {
    if constexpr (Kind == Credit::SendReady) set_intra_block(PIPE_MTE3, Id);
    if constexpr (Kind == Credit::WaitReady) wait_intra_block(PIPE_MTE1, Id+LaneOffset);
    if constexpr (Kind == Credit::SendFree) set_intra_block(PIPE_MTE1, Id+LaneOffset);
    if constexpr (Kind == Credit::WaitFree) wait_intra_block(PIPE_MTE3, Id);
}

template <Credit Kind>
__aicore__ inline void stage_credit(int idx) {
    switch (idx) {
        case 0: act<Kind,0>(); break;
        case 1: act<Kind,1>(); break;
        case 2: act<Kind,2>(); break;
        case 3: act<Kind,3>(); break;
        case 4: act<Kind,5>(); break;
        default: act<Kind,15>(); break;
    }
}

#if defined(__DAV_VEC__)
constexpr int RawScaleUb = 32768, PaddedScaleUb = 49152, RawStride = 256, PaddedStride = 320;
using RawScale = Tile<TileType::Vec, uint8_t, 1, RawStride, BLayout::RowMajor,
                      1, ScaleTail, SLayout::NoneBox, 512>;
using PaddedScale = Tile<TileType::Vec, uint8_t, 1, PaddedStride, BLayout::RowMajor,
                         1, PaddedStride, SLayout::NoneBox, 512>;
static_assert(RawScaleUb+MaxRows*RawStride <= PaddedScaleUb);
static_assert(PaddedScaleUb+MaxRows*PaddedStride <= PTO_UBUF_SIZE_BYTES);

__tf__ __aicore__ inline void expand_scale_tails(
    PaddedScale::TileDType __out__ dst_arg, RawScale::TileDType __in__ src_arg, uint16_t count
) {
    auto* dst = (__ubuf__ uint8_t*)__cce_get_tile_ptr(dst_arg);
    auto* src = (__ubuf__ uint8_t*)__cce_get_tile_ptr(src_arg);
    __VEC_SCOPE__ {
        const MaskReg full = pset_b8(PAT_ALL);
        const MaskReg last = pset_b8(PAT_VL64);
        RegTensor<uint8_t> neutral;
        vdup(neutral, static_cast<uint8_t>(127), full, MODE_ZEROING);
        for (uint16_t slot = 0; slot < count; ++slot) {
            RegTensor<uint8_t> real, first, second;
            vlds(real, src, slot*RawStride, NORM);
            vintlv(first, second, real, neutral);
            vsts(first, dst, slot*PaddedStride, NORM_B8, full);
            vsts(second, dst, slot*PaddedStride+256, NORM_B8, last);
        }
    }
}

__aicore__ __attribute__((noinline)) void prepare_scales(__gm__ int64_t* args, int owner, int count) {
    using GM = GlobalTensor<uint8_t, Shape<1,1,1,1,ScaleTail>,
                            pto::Stride<ScaleTail,ScaleTail,ScaleTail,ScaleTail,1>, Layout::ND>;
    const auto* index = ptr_of<int32_t>(args, ExpertIndex);
    auto* scales = ptr_of<uint8_t>(args, WeightScale);
    for (int slot = 0; slot < count; ++slot) {
        RawScale raw; TASSIGN(raw, RawScaleUb+slot*RawStride);
        GM src(scales+(index[slot]*32+owner)*ScaleBytes+ScalePrefix);
        TLOAD(raw, src);
    }
    set_flag(PIPE_MTE2,PIPE_V,static_cast<event_t>(LocalContract::Events::k6));
    wait_flag(PIPE_MTE2,PIPE_V,static_cast<event_t>(LocalContract::Events::k6));
    RawScale raw; TASSIGN(raw, RawScaleUb);
    PaddedScale padded; TASSIGN(padded, PaddedScaleUb);
    expand_scale_tails(padded.data(), raw.data(), static_cast<uint16_t>(count));
    set_flag(PIPE_V,PIPE_MTE3,static_cast<event_t>(LocalContract::Events::k6));
}

__aicore__ __attribute__((noinline)) void publish_scales(int count) {
    using UB = Tile<TileType::Vec,int8_t,ScaleRows,32,BLayout::RowMajor,ScaleRows,32,SLayout::NoneBox,512>;
    using L1 = Tile<TileType::Mat,int8_t,ScaleRows,ScaleCols,BLayout::RowMajor,ScaleRows,ScaleCols,SLayout::NoneBox,512>;
    wait_flag(PIPE_V,PIPE_MTE3,static_cast<event_t>(LocalContract::Events::k6));
    for (int slot = 0; slot < count; ++slot) {
        const int idx = slot%Stages;
        if (slot >= Stages) stage_credit<Credit::WaitFree>(idx);
        UB from; TASSIGN(from, PaddedScaleUb+slot*PaddedStride);
        L1 to; TASSIGN(to, RingL1+idx*SlotStride+SOffset);
        TINSERT(to, from, 0, ScalePrefixCols);
        stage_credit<Credit::SendReady>(idx);
    }
}
#endif
}  // namespace tail

#endif

#if defined(DSV41_MOE_TARGET_LEAF)
namespace scattered_w2 {
constexpr int Payload=dsv41_k7::moe::kW2BurstPanelBytes;
constexpr int ExpertBytes=32*Payload;
constexpr int Pitch=dsv41_k7::moe::hybrid::W2Packet;
constexpr int SlotBytes=512;
static_assert(Payload%32==0 && Pitch>=Payload && Pitch%SlotBytes==0);

struct Source {
    __gm__ uint8_t* weights;
    const __gm__ int32_t* ids;
    __aicore__ explicit inline Source(__gm__ int64_t* args)
        : weights(ptr_of<uint8_t>(args, Weight)), ids(ptr_of<int32_t>(args, ExpertIndex)) {}

    template<TileType Location,int Rows>
    __aicore__ inline void load(int expert,int owner,int address) const {
        static_assert(Rows==1 && Payload==27200 && Pitch==27648 && ExpertBytes==870400);
        auto* src=weights+expert*ExpertBytes+owner*Payload;
        constexpr auto hint=static_cast<uint8_t>(TLoadL2Hint::NotAllocDrop);
        if constexpr (Location==TileType::Mat) {
#ifdef __DAV_CUBE__
            auto* dst=reinterpret_cast<__cbuf__ uint8_t*>(static_cast<uintptr_t>(address));
            pto_copy_gm_to_cbuf_align_v2<uint8_t>(dst,src,0,1,Payload,0,0,false,hint,0,0);
#endif
        } else {
#ifdef __DAV_VEC__
            auto* dst=reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(address));
            pto_copy_gm_to_ubuf_align_v2<uint8_t>(dst,src,0,1,Payload,0,0,false,hint,0,0);
#endif
        }
    }

    template<TileType Location,int Count>
    __aicore__ inline void fetch(int slot,int owner,int address) const {
        // All callers bound the entire group before issuing it. The
        // final unpaired slot is always dispatched with Count == 1.
        static_assert(Count==1 || Count==2 || Count==6);
        for (int i=0;i<Count;i+=2) {
            const int expert=ids[slot+i];
            if constexpr (Count>1) {
                const int next=ids[slot+i+1];
                {
                    load<Location,1>(expert,owner,address+i*Pitch);
                    load<Location,1>(next,owner,address+(i+1)*Pitch);
                }
            } else {
                load<Location,1>(expert,owner,address);
            }
        }
    }
};
}
#endif

#if defined(__DAV_CUBE__)
__aicore__ inline void shared_down(__gm__ int64_t* args, int owner) {
    // The shared tensors immediately follow the nine routed metadata inputs
    // and the LUT. Shift the argument view by one for the V10 helper.
    // Full TP8 computes this while AIV compacts W13. W2-only callers still need it.
    if(!args[RunW13]) mk2_fused::aic_compute_shared_w2_preloaded(args+1, owner*N);
    using SharedAcc = TileAcc<float, 16, N>;
    SharedAcc shared; TASSIGN(shared, mk2_fused::SW2_L0C_ACC);
    Total total; TASSIGN(total, TotalUb);
    set_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(LocalContract::Events::k4));
    wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(LocalContract::Events::k4));
    TMOV<Total, SharedAcc, AccToVecMode::DualModeSplitM, ReluPreMode::NoRelu>(total, shared);
    set_intra_block(PIPE_FIX, SharedReady);
    set_intra_block(PIPE_FIX, SharedReady+LaneOffset);
    set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(LocalContract::Events::k4));
    wait_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(LocalContract::Events::k4));
}

// Direct K320 TP8. The L1 weight ring feeds two L0A/B and L0C banks.
// The five K64 blocks include the same final +0/127 neutral group as AIV1.
namespace down {
constexpr int K = 320, Stages = W2Stages;
// A/SA are resident beyond the ring, so the weight packets need no A/SA gap.
#if defined(DSV41_MOE_TARGET_LEAF)
constexpr int Stride=dsv41_k7::moe::hybrid::W2Packet;
#else
constexpr int Stride=dsv41_k7::moe::kW2BurstPanelBytes;
#endif
constexpr int B=0,SB=K*N/2;
static_assert(Stages == 12 && Stages/2 == 6);
constexpr int RingL1 = 65536;
#if defined(DSV41_MOE_TARGET_LEAF)
// W13 has no N96 tail for U <= 32. Its N128/N160 schedule also
// leaves room for the second W2 panel without touching the Up scales.
constexpr int FirstPanelL1 = 496640, SecondPanelL1 = 468992, RingSlots = Stages - 2;
static_assert(FirstPanelL1 % 512 == 0 && FirstPanelL1 >= grouped_w13::k192::EndL1);
static_assert(SecondPanelL1 % 512 == 0 && SecondPanelL1 >= grouped_w13::k192::UpScaleL1 + 160*(Hidden/32));
static_assert(SecondPanelL1 + Stride <= FirstPanelL1);
static_assert(FirstPanelL1 + Stride <= 512*1024);

__aicore__ inline int early_panels(int count) {
    if (!p5::small_union(count)) return 0;
    return count >= 22 && count <= 25 ? 2 : 1;
}
#else
constexpr int RingSlots = Stages;
#endif

__aicore__ inline int weight_l1(int idx) {
#if defined(DSV41_MOE_DRAFT_LEAF)
    // HC reads [48,124) and [176,252) KiB. Fill the high nine slots
    // after the W13 last extraction, the low three only after HC.
    return idx<9 ? 256*1024+idx*27648 : RingL1+(idx-9)*27648;
#elif defined(DSV41_MOE_TARGET_LEAF)
    return dsv41_k7::moe::hybrid::w2_address(idx);
#else
    return RingL1+idx*Stride;
#endif
}
constexpr int Lookahead = Stages;
static_assert(Lookahead > 0 && Lookahead <= Stages);
static_assert(mk2_fused::SW2_L1_SW + K*N/32 <= RingL1);
static_assert(SB+K*N/32<=Stride && RingL1+Stages*Stride<=512*1024);
static_assert(K*N/2<=32768 && K*N/32<=2048 && MaxRows*N*4<=32768);
template<int M>
using MA=Tile<TileType::Mat,F4,M,K,BLayout::ColMajor,M,K,SLayout::RowMajor,512>;
template<int M>
using MSA=Tile<TileType::Mat,E8,M,K/32,BLayout::RowMajor,M,K/32,SLayout::RowMajor,32>;
using MB=Tile<TileType::Mat,F4,K,N,BLayout::RowMajor,K,N,SLayout::ColMajor,512>;
using MSB=Tile<TileType::Mat,E8,K/32,N,BLayout::ColMajor,K/32,N,SLayout::ColMajor,32>;

struct BurstWeights {
#if defined(DSV41_MOE_TARGET_LEAF)
    scattered_w2::Source source;
    __aicore__ explicit inline BurstWeights(__gm__ int64_t* args)
        : source(args) {}
    template<int Pack>
    __aicore__ inline void fetch_group(int owner,int slot,int idx) const {
        source.fetch<TileType::Mat,Pack>(slot,owner,weight_l1(idx));
    }
    __aicore__ inline void fetch(int owner,int slot,int idx) const { fetch_group<1>(owner,slot,idx); }
#else
    __gm__ uint8_t* payload;
    const __gm__ int32_t* experts;
#if defined(DSV41_MOE_DRAFT_LEAF)
    DraftLaunch plan;
    const bool compact;
    __aicore__ explicit inline BurstWeights(__gm__ int64_t* args,bool direct=false)
        : payload(ptr_of<uint8_t>(args, Weight)), experts(ptr_of<int32_t>(args, ExpertIndex)),
          plan(args), compact(direct) {}
#else
    __aicore__ explicit inline BurstWeights(__gm__ int64_t* args)
        : payload(ptr_of<uint8_t>(args, Weight)), experts(ptr_of<int32_t>(args, ExpertIndex)) {}
#endif

    __aicore__ inline void fetch(int owner, int slot, int idx) const {
    // A byte-preserving packet puts the padded NZ payload and E8M0 beside
    // each other. MTE2 fills both planes with one burst; MTE1 still sees
    // the original NZ and scale addresses. No AIV tail producer is needed.
        constexpr int PanelBytes = dsv41_k7::moe::kW2BurstPanelBytes;
        static_assert(B + K*N/2 == SB && B + PanelBytes <= Stride);
        using Bytes = Tile<TileType::Mat,uint8_t,1,PanelBytes,BLayout::RowMajor,1,PanelBytes,SLayout::NoneBox,512>;
        using GM = GlobalTensor<uint8_t,Shape<1,1,1,1,PanelBytes>,
                                pto::Stride<PanelBytes,PanelBytes,PanelBytes,PanelBytes,1>,Layout::ND>;
        const int panel =
#if defined(DSV41_MOE_DRAFT_LEAF)
            compact ? static_cast<int>(plan.read(slot)&127u)*32+owner :
#endif
            static_cast<int>(__builtin_cce_ld_dev(
            reinterpret_cast<__gm__ uint32_t*>(const_cast<__gm__ int32_t*>(experts + slot)), 0)) * 32 + owner;
        Bytes packet; TASSIGN(packet, weight_l1(idx)+B);
        GM src(payload+panel*PanelBytes);
        TLOAD<TLoadL2Hint::NotAllocDrop>(packet, src);
    }
#endif
};

__aicore__ inline void fetch_weight(__gm__ int64_t* args, int owner, int slot, int idx) {
    BurstWeights(args).fetch(owner, slot, idx);
}

#if defined(DSV41_MOE_DRAFT_LEAF)
constexpr int BatchA=148*1024;
static_assert(Stride==27200 && RingL1+3*27648<=BatchA);
static_assert(BatchA+W2BatchRows*170<=256*1024 && 256*1024+9*27648<=512*1024);
#elif defined(DSV41_MOE_TARGET_LEAF)
constexpr int BatchA = dsv41_k7::moe::hybrid::W2Batch;
#else
constexpr int BatchA = RingL1 + RingSlots*Stride;
#endif
constexpr int BatchScale = BatchA + W2BatchRows*K/2;
static_assert(BatchScale + W2BatchRows*K/32 <= 512*1024);
#if defined(DSV41_MOE_TARGET_LEAF)
static_assert(Stages * Stride <= BatchA);
#endif
using BA = Tile<TileType::Mat,F4,W2BatchRows,K,BLayout::ColMajor,DYNAMIC,K,SLayout::RowMajor,512>;
using BSA = Tile<TileType::Mat,E8,W2BatchRows,K/32,BLayout::RowMajor,DYNAMIC,K/32,SLayout::RowMajor,32>;

__aicore__ __attribute__((noinline)) inline void load_batch_activation(__gm__ int64_t* args, int rows
#if defined(DSV41_MOE_TARGET_LEAF) || defined(DSV41_MOE_DRAFT_LEAF)
    , int first
#endif
) {
    using GMA = GlobalTensor<F4,Shape<1,1,1,DYNAMIC,K>,
                             pto::Stride<W2BatchRows*K,W2BatchRows*K,W2BatchRows*K,K,1>,Layout::ND>;
    using GMSA = GlobalTensor<E8,Shape<1,1,DYNAMIC,K/64,2>,
                              pto::Stride<W2BatchRows*ScaleStride,W2BatchRows*ScaleStride,ScaleStride,2,1>,Layout::MX_A_ND>;
#if !defined(DSV41_MOE_TARGET_LEAF) && !defined(DSV41_MOE_DRAFT_LEAF)
    constexpr int first = 0;
#endif
    // A is NZ with a constant stride between K64 planes. A cohort starts
    // at its row in every plane; SA uses consecutive M16 scale blocks.
    BA a(rows); TASSIGN(a, BatchA + first*32);
    BSA sa(rows); TASSIGN(sa, BatchScale + first*(K/32));
    GMA x(ptr_of<F4>(args, Activation) + first*(K/2), GMA::Shape(rows));
    GMSA sx(ptr_of<E8>(args, ActivationScale) + first*ScaleStride, GMSA::Shape(rows));
    TLOAD(a, x);
    TLOAD(sa, sx);
}

template<int M, bool HybridCredits = false>
__aicore__ inline void project(__gm__ int64_t* args,int slot,int count,int idx,bool sink
    , int owner, int start_row, const BurstWeights& weights, int rows=M
) {
    const int base=weight_l1(idx), bank=slot&1;
    const event_t ev=static_cast<event_t>(bank);
    BA ma(W2BatchRows); TASSIGN(ma, BatchA);
    BSA msa(W2BatchRows); TASSIGN(msa, BatchScale);
    MB mb; TASSIGN(mb,base+B);
    MSB msb; TASSIGN(msb,base+SB);
#if defined(DSV41_MOE_TARGET_LEAF) || defined(DSV41_MOE_DRAFT_LEAF)
    // One compact MX path for the three legal physical row counts.
    // Keep the padded M for both left planes and the L0C source pitch.
    TileLeftCompact<F4,M,K,DYNAMIC> a(rows);
    TileLeftScaleCompact<E8,M,K/32,DYNAMIC> sa(rows);
    using Acc=TileAccCompact<float,M,N,DYNAMIC>;
    Acc acc(rows);
    using Result=Tile<TileType::Vec,float,M,N,BLayout::RowMajor,DYNAMIC,N,SLayout::NoneBox,512>;
    Result tile(rows);
#else
    TileLeft<F4,M,K> a;
    TileLeftScale<E8,M,K/32> sa;
    using Acc=TileAcc<float,M,N>;
    Acc acc;
    using Result=Raw<M>;
    Result tile;
#endif
    TASSIGN(a,bank*32768);
    TASSIGN(sa,GetScaleAddr(a.data()));
    TileRight<F4,K,N> b; TASSIGN(b,bank*32768);
    TileRightScale<E8,K/32,N> sb; TASSIGN(sb,GetScaleAddr(b.data()));
    TASSIGN(acc,bank*32768);
    const event_t credit = static_cast<event_t>(idx/2);
    // The first twelve packets are covered by the batch-ready flag. Each
    // later pair has one producer and one consumer of its readiness flag.
    if (slot >= Stages && (slot & 1) == 0) wait_flag(PIPE_MTE2, PIPE_MTE1, credit);
    if(slot>=2)wait_flag(PIPE_M,PIPE_MTE1,ev);
    TEXTRACT(a,ma,start_row,0);
    TEXTRACT(sa,msa,start_row,0);
    TEXTRACT(b,mb,0,0);
    TEXTRACT(sb,msb,0,0);
    const int next_pair = slot + Stages - 1;
    if ((slot & 1) && next_pair < count) {
        // Both old panels have now been extracted by MTE1. Reuse their
        // slots together and publish only after both incoming DMAs.
        set_flag(PIPE_MTE1, PIPE_MTE2, credit);
        wait_flag(PIPE_MTE1, PIPE_MTE2, credit);
#if defined(DSV41_MOE_TARGET_LEAF)
        if (next_pair+1<count) weights.fetch_group<2>(owner,next_pair,idx-1);
        else weights.fetch(owner,next_pair,idx-1);
#else
        weights.fetch(owner, next_pair, idx-1);
        if (next_pair+1 < count) weights.fetch(owner, next_pair+1, idx);
#endif
        set_flag(PIPE_MTE2, PIPE_MTE1, credit);
    }
    set_flag(PIPE_MTE1,PIPE_M,ev);
    wait_flag(PIPE_MTE1,PIPE_M,ev);
    if(slot>=2)wait_flag(PIPE_FIX,PIPE_M,ev);
    TMATMUL_MX(acc,a,sa,b,sb);
    if(slot+2<count)set_flag(PIPE_M,PIPE_MTE1,ev);
    set_flag(PIPE_M,PIPE_FIX,ev);
    wait_flag(PIPE_M,PIPE_FIX,ev);
    {
        // Retire the older matching UB bank. Hybrid has independent W13
        // and W2 generations with the same FIX bank lifetime.
#if defined(DSV41_MOE_TARGET_LEAF)
        constexpr int credit_free = HybridCredits ? dsv41_k7::moe::hybrid::W2Free : Free;
        constexpr int credit_ready = HybridCredits ? dsv41_k7::moe::hybrid::W2Ready : Ready;
#else
        constexpr int credit_free = Free, credit_ready = Ready;
#endif
        if (!sink && slot >= 2) {
            if (bank) wait_intra_block(PIPE_FIX, credit_free + 2);
            else wait_intra_block(PIPE_FIX, credit_free);
        }
        TASSIGN(tile,bank ? RawOther : RawUb);
        TMOV<Result,Acc,AccToVecMode::SingleModeVec0,ReluPreMode::NoRelu>(tile,acc);
        if (!sink) {
            if (bank) set_intra_block(PIPE_FIX, credit_ready + 2);
            else set_intra_block(PIPE_FIX, credit_ready);
        }
    }
    if(slot+2<count)set_flag(PIPE_FIX,PIPE_M,ev);
}

#if defined(DSV41_MOE_TARGET_LEAF)
__aicore__ inline int group_row_end(__gm__ int64_t* args, int end) {
    const auto* rows = reinterpret_cast<__gm__ uint64_t*>(ptr_of<int32_t>(args, CubeRows));
    const uint64_t tile = rows[(end-1)*8];
    return static_cast<int>(tile >> 32) + static_cast<int>(tile & 0xffffffff);
}

__aicore__ inline void run(__gm__ int64_t* args, int owner, int count,
                           const ReadyWords& ready, bool loaded) {
    const BurstWeights weights(args);
    const auto* rows = reinterpret_cast<__gm__ uint64_t*>(ptr_of<int32_t>(args, CubeRows));
    int earlier_rows = 0;
    for (int first = 0, group = 0; first < count; ++group) {
        const int end = p5::group_end(first, count);
        if (!loaded) ready.wait(p5::GroupBase + group);
        const int end_rows = group_row_end(args, end);
        if (!loaded) load_batch_activation(args, end_rows-earlier_rows, earlier_rows);
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k6));
        wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k6));

        loaded = false;
        for (int slot = first; slot < end; ++slot) {
            if (slot == end-1 && end < count && ready.read(p5::GroupBase + group + 1) == ready.epoch) {
                const int next_rows = group_row_end(args, p5::group_end(end, count));
                load_batch_activation(args, next_rows-end_rows, end_rows);
                loaded = true;
            }
            const uint64_t tile = rows[slot*8];
            const int idx = slot % Stages;
            const int start = static_cast<int>(tile >> 32);
            switch (static_cast<int>(tile & 0xffffffff)) {
                case 16: project<16>(args,slot,count,idx,false,owner,start,weights); break;
                case 32: project<32>(args,slot,count,idx,false,owner,start,weights); break;
                default: project<48>(args,slot,count,idx,false,owner,start,weights); break;
            }
        }
        earlier_rows = end_rows;
        first = end;
    }
}
#else
template<bool program=false>
__aicore__ inline void run(__gm__ int64_t* args,int owner,int count,int batch_rows
) {
    if (count == 0) return;
    const BurstWeights weights(args, program);
    const bool primed = program || args[RunW13] != 0;
    auto* draft_rows = reinterpret_cast<__gm__ uint32_t*>(ptr_of<int32_t>(args, CubeRows));
    const int first_rows = count <= DraftW2Split ? batch_rows : program ?
        static_cast<int>(weights.plan.read(DraftW2Split)>>20) :
        static_cast<int>(__builtin_cce_ld_dev(draft_rows + DraftW2Split * 16 + 1, 0));
    // Orders both A/SA DMAs; a wait on MTE1 alone would race the DMA.
    wait_intra_block(PIPE_MTE2,DraftW2Intra);
    load_batch_activation(args, first_rows, 0);
    for (int i = 0; i < Stages && i < count; ++i) {
        if (!primed) weights.fetch(owner, i, i);
    }
    set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k6));
    wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k6));
    const auto* rows = reinterpret_cast<__gm__ uint64_t*>(ptr_of<int32_t>(args, CubeRows));
#pragma clang loop unroll(disable)
    for (int slot = 0; slot < count; ++slot) {
        if (slot == DraftW2Split) {
            wait_intra_block(PIPE_MTE2, DraftW2Intra + 1);
            load_batch_activation(args, batch_rows - first_rows, first_rows);
            set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k6));
            wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k6));
        }
        const uint32_t cmd=program ? weights.plan.read(slot) : 0;
        const uint64_t tile=program ? ((uint64_t{cmd>>20}<<32) | ((cmd>>14)&63u)) :
            __builtin_cce_ld_dev(const_cast<__gm__ uint64_t*>(rows + slot * 8), 0);
        const int idx = slot % Stages;
        const int start = static_cast<int>(tile >> 32);
        if constexpr (program) {
            project<MaxRows>(args,slot,count,idx,false,owner,start,weights,static_cast<int>(tile & 0xffffffff));
        } else switch (static_cast<int>(tile & 0xffffffff)) {
            case 16: project<16>(args,slot,count,idx,false,owner,start,weights); break;
            case 32: project<32>(args,slot,count,idx,false,owner,start,weights); break;
            default: project<48>(args,slot,count,idx,false,owner,start,weights); break;
        }
    }
}
#endif
#if defined(DSV41_MOE_TARGET_LEAF)
__aicore__ inline bool stage_shared_and_weights(
    __gm__ int64_t* args, int owner, int count, const ReadyWords& ready
) {
    bool first_loaded = false;
    mk2_fused::aic_compute_shared_w2_with_prefetch(args+1, owner*N, [&]() __aicore__ {
        const BurstWeights weights(args);
        // If the prefix is visible, queue its two activation DMAs while
        // Cube computes Shared Down. A late producer never blocks Shared.
        if (count && ready.read(p5::GroupBase) == ready.epoch) {
            load_batch_activation(args, group_row_end(args, p5::group_end(0, count)), 0);
            first_loaded = true;
        }
        const int first = early_panels(count);
        for (int i = first; i < Lookahead && i < count; ++i) weights.fetch(owner, i, i);
    });
    return first_loaded;
}
#else
__aicore__ inline void stage_shared_and_weights(__gm__ int64_t* args, int owner, int count) {
    mk2_fused::aic_compute_shared_w2_with_prefetch(args+1, owner*N, [&]() __aicore__ {
        const BurstWeights weights(args);
        for (int i = 0; i < Lookahead && i < count; ++i) weights.fetch(owner, i, i);
    });
}
#endif
}  // namespace down

#endif

#if defined(__DAV_VEC__)
#if defined(DSV41_MOE_TARGET_LEAF)
using FinalWireTile=Tile<TileType::Vec,BF16,Tokens,N,BLayout::RowMajor,Tokens,N,SLayout::NoneBox,512>;
template<bool Finish=false>
#endif
__tf__ __aicore__ inline void restore_row(
    Total::TileDType __out__ out_arg, Total::TileDType __in__ total_arg,
    Raw<MaxRows>::TileDType __in__ raw_arg, uint16_t packed_row, uint16_t token, float coefficient
#if defined(DSV41_MOE_TARGET_LEAF)
    , FinalWireTile::TileDType __out__ final_arg={}
#endif
) {
    auto* out = (__ubuf__ float*)__cce_get_tile_ptr(out_arg);
    auto* total = (__ubuf__ float*)__cce_get_tile_ptr(total_arg);
    auto* raw = (__ubuf__ float*)__cce_get_tile_ptr(raw_arg);
#if defined(DSV41_MOE_TARGET_LEAF)
    auto* wire = (__ubuf__ BF16*)__cce_get_tile_ptr(final_arg);
#endif
    __VEC_SCOPE__ {
        const MaskReg full=pset_b32(PAT_ALL), half=pset_b32(PAT_VL32);
        RegTensor<float> a,b,c,x,y,z,pa,pb,pc;
        vdup(a,0.0f,full,MODE_ZEROING);
        vdup(b,0.0f,full,MODE_ZEROING);
        vdup(c,0.0f,full,MODE_ZEROING);
        vlds(pa,total,token*N,NORM);
        vlds(pb,total,token*N+64,NORM);
        vlds(pc,total,token*N+128,NORM);
        #pragma unroll
        for(uint16_t i=0;i<6;++i){
            const uint16_t offset=(packed_row*6+i)*N;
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
        vsts(a,out,token*N,NORM_B32,full);
        vsts(b,out,token*N+64,NORM_B32,full);
        vsts(c,out,token*N+128,NORM_B32,half);
#if defined(DSV41_MOE_TARGET_LEAF)
        if constexpr (Finish) {
            RegTensor<BF16> x16,y16,z16;
            vcvt(x16,a,full,ROUND_R,RS_DISABLE,PART_EVEN);
            vcvt(y16,b,full,ROUND_R,RS_DISABLE,PART_EVEN);
            vcvt(z16,c,half,ROUND_R,RS_DISABLE,PART_EVEN);
            vsts(x16,wire,token*N,PK_B32,full);
            vsts(y16,wire,token*N+64,PK_B32,full);
            vsts(z16,wire,token*N+128,PK_B32,half);
        }
#endif
    }
}

constexpr int RouteSlots = 48, CompactWorkers = 64;
constexpr uint64_t CompactMasksUb = 192*1024, CompactPlanUb = CompactMasksUb+256;
using CompactPlan = Tile<TileType::Vec, int32_t, 1, 16, BLayout::RowMajor, 1, 16>;
static_assert(CompactPlanUb+64 <= PTO_UBUF_SIZE_BYTES);
static_assert(RouteSlots*Tokens/CompactWorkers == 6);

__aicore__ inline void plan_live_rows(__gm__ int64_t* args, int owner, int worker, int count, CompactPlan& plan) {
    using Masks = Tile<TileType::Vec,int32_t,1,RouteSlots,BLayout::RowMajor,1,RouteSlots>;
    using GM = GlobalTensor<int32_t,Shape<1,1,1,1,RouteSlots>,
                            pto::Stride<RouteSlots,RouteSlots,RouteSlots,RouteSlots,1>,Layout::ND>;
    Masks masks; TASSIGN(masks, CompactMasksUb);
    GM source(ptr_of<int32_t>(args, RouteMask));
    TLOAD(masks, source);
    set_flag(PIPE_MTE2, PIPE_S, static_cast<event_t>(LocalContract::Events::k7));
    wait_flag(PIPE_MTE2, PIPE_S, static_cast<event_t>(LocalContract::Events::k7));
    int saved = 0;
    int ordinal = worker;
#if (defined(DSV41_MOE_TARGET_LEAF) || defined(DSV41_MOE_DRAFT_LEAF))
    int batch_rows = 0;
#endif
    for (int slot = 0; slot < count; ++slot) {
        unsigned bits = unsigned(masks.GetValue(slot)) & 255;
        bits -= (bits >> 1) & 0x55;
        bits = (bits & 0x33) + ((bits >> 2) & 0x33);
        const int active = (bits + (bits >> 4)) & 15;
#if (defined(DSV41_MOE_TARGET_LEAF) || defined(DSV41_MOE_DRAFT_LEAF))
        if (slot % 32 == owner) plan.SetValue(14 + slot/32, batch_rows);
#endif
        if (ordinal < active) {
            plan.SetValue(1+saved, slot*Tokens+ordinal);
#if (defined(DSV41_MOE_TARGET_LEAF) || defined(DSV41_MOE_DRAFT_LEAF))
            plan.SetValue(8+saved, batch_rows + ordinal*Components);
#endif
            ++saved;
            ordinal += CompactWorkers;
        }
        ordinal -= active;
#if (defined(DSV41_MOE_TARGET_LEAF) || defined(DSV41_MOE_DRAFT_LEAF))
        batch_rows += ((active*Components+15)/16)*16;
#endif
    }
    plan.SetValue(0, saved);
#if (defined(DSV41_MOE_TARGET_LEAF) || defined(DSV41_MOE_DRAFT_LEAF))
    plan.SetValue(7, batch_rows);
#endif
}

// A compact route plan gives each slot its own two cache lines. The first
// mixed join already follows this producer and the existing input split.
__aicore__ __attribute__((noinline)) inline void make_restore_rows(__gm__ int64_t* args, int slot
#if (defined(DSV41_MOE_TARGET_LEAF) || defined(DSV41_MOE_DRAFT_LEAF))
    , CompactPlan& plan
#endif
) {
    using Meta = Tile<TileType::Vec, int32_t, 1, 16, BLayout::RowMajor, 1, 16>;
    using MetaGM = GlobalTensor<int32_t, Shape<1,1,1,1,16>,
                                     pto::Stride<16,16,16,16,1>, Layout::ND>;
    constexpr auto MetaUb = CompactPlanUb + 64;
    static_assert(MetaUb + 128 <= PTO_UBUF_SIZE_BYTES);
    Meta restore, rows;
    TASSIGN(restore, MetaUb);
    TASSIGN(rows, MetaUb + 64);
    TEXPANDS(restore, 0);
    TEXPANDS(rows, 0);
    set_flag(PIPE_V, PIPE_S, static_cast<event_t>(LocalContract::Events::k4));
    wait_flag(PIPE_V, PIPE_S, static_cast<event_t>(LocalContract::Events::k4));
    const int mask = ptr_of<int32_t>(args, RouteMask)[slot];
    auto* gains = ptr_of<int32_t>(args, RouteWeights) + slot*16;
    int packed = 0;
    for (int token = 0; token < Tokens; ++token) {
        if (mask & (1 << token)) {
            restore.SetValue(packed*2, token);
            restore.SetValue(packed*2+1, gains[token]);
            ++packed;
        }
    }
    for(int i=packed;i<Tokens;++i) restore.SetValue(2*i,-1);
    rows.SetValue(0, ((packed*Components+15)/16)*16);
#if (defined(DSV41_MOE_TARGET_LEAF) || defined(DSV41_MOE_DRAFT_LEAF))
    rows.SetValue(1, plan.GetValue(14 + slot/32));
    rows.SetValue(2, plan.GetValue(7));
#endif
    set_flag(PIPE_S, PIPE_MTE3, static_cast<event_t>(LocalContract::Events::k4));
    wait_flag(PIPE_S, PIPE_MTE3, static_cast<event_t>(LocalContract::Events::k4));
    MetaGM dst_restore(ptr_of<int32_t>(args, Restore) + slot*16);
    MetaGM dst_rows(ptr_of<int32_t>(args, CubeRows) + slot*16);
    TSTORE(dst_restore, restore);
    TSTORE(dst_rows, rows);
    set_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(LocalContract::Events::k4));
    wait_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(LocalContract::Events::k4));
    dsb(DSB_DDR);
}

#if !(defined(DSV41_MOE_TARGET_LEAF) || defined(DSV41_MOE_DRAFT_LEAF))
__aicore__ inline void make_restore_rows(__gm__ int64_t* args, int slot, CompactPlan&) {
    make_restore_rows(args, slot);
}
#endif

// The restore table is immutable from RouteReady to the final store.
// Use the same private UB slice and one MTE2 -> S credit per V0.
constexpr uint64_t RestoreTableUb = 192 * 1024;
__aicore__ inline void load_restore_table(__gm__ int64_t* args, int count) {
    constexpr auto RestoreUb = RestoreTableUb;
    auto* restore_gm = reinterpret_cast<__gm__ uint8_t*>(ptr_of<int32_t>(args, Restore));
    pto_copy_gm_to_ubuf_align_v2(reinterpret_cast<__ubuf__ uint8_t*>(RestoreUb),
        restore_gm, 0, 1, count * (2 * Tokens * sizeof(int32_t)), 0, 0, false,
        static_cast<uint8_t>(TLoadL2Hint::NotAllocKeep), 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, static_cast<event_t>(LocalContract::Events::k5));
}

template<bool Staged = false>
__aicore__ inline void combine(__gm__ int64_t* args, int owner, int count) {
    using Out = Tile<TileType::Vec, BF16, Tokens, N, BLayout::RowMajor, Tokens, N, SLayout::NoneBox, 512>;
    using GM = GlobalTensor<BF16, Shape<1,1,1,Tokens,N>,
                                  pto::Stride<Tokens*Hidden,Tokens*Hidden,Tokens*Hidden,Hidden,1>, Layout::ND>;
    constexpr uint64_t RestoreUb = RestoreTableUb;
    auto* restore_ub = reinterpret_cast<__ubuf__ int32_t*>(RestoreUb);
    auto* gain_ub = reinterpret_cast<__ubuf__ float*>(RestoreUb);
    if constexpr (!Staged) load_restore_table(args, count);
    Total total; TASSIGN(total, TotalUb);

    wait_intra_block(PIPE_V, SharedReady);
    wait_flag(PIPE_MTE2, PIPE_S, static_cast<event_t>(LocalContract::Events::k5));
    for (int slot = 0; slot < count; ++slot) {
        Raw<MaxRows> raw; TASSIGN(raw,(slot&1) ? RawOther : RawUb);
        if(slot&1)wait_intra_block(PIPE_V,Ready+2);
        else wait_intra_block(PIPE_V, Ready);
        for (int packed = 0; packed < Tokens; ++packed) {
            const int index = 2*(slot*Tokens + packed);
            const int token = restore_ub[index];
            if (token < 0) break;
            restore_row(total.data(), total.data(), raw.data(), packed, token, gain_ub[index + 1]);
        }
        if(slot&1)set_intra_block(PIPE_V,Free+2);
        else set_intra_block(PIPE_V, Free);
    }
    Out out; TASSIGN(out, OutUb);
    TCVT(out, total, RoundMode::CAST_RINT);
    set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(LocalContract::Events::k0));
    wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(LocalContract::Events::k0));
    auto* destination = ptr_of<BF16>(args, Wire) + __builtin_cce_ld_dev(args + WireRow, 0) * Hidden + owner * N;
#if defined(DSV41_MOE_TARGET_LEAF)
    // The receiving AIVs pull this tile directly after the producer receipt.
    pto_copy_ubuf_to_gm_align_v2(reinterpret_cast<__gm__ uint8_t*>(destination),
        reinterpret_cast<__ubuf__ uint8_t*>(out.data()), 0, Tokens, N * sizeof(BF16), 12,
        Hidden * sizeof(BF16), N * sizeof(BF16));
#else
    GM wire(destination);
    TSTORE(wire, out);
#endif
    set_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(LocalContract::Events::k0));
    wait_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(LocalContract::Events::k0));
    dsb(DSB_DDR);
}
#endif
}  // namespace track3::moe
