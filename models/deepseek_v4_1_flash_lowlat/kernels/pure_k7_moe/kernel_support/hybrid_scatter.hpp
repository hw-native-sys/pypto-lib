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
#include "../dsv41_k7/moe_scatter.hpp"

namespace track3::moe::hybrid_kernel {
namespace shape=dsv41_k7::moe::hybrid;
// All vectors consume Top6 #14 before joining Plan #5.
// This second generation covers the first eight expert activations.
// V0 and V1 consume it before the next H1 generation.
constexpr int EarlyActivation=pto::SYNC_AIV_ONLY_ALL;
constexpr int ActivationSlots=8;
// W2 retains four-slot groups and all twelve independent releases.
// Groups ten and eleven reuse two retired V0 credits. FIX consumes
// RawRelease before group zero. The second activation DMA consumes
// ActivationLocal before MTE1 admits slot eight. V0 waits for groups
// zero through nine before either of these tail flags can be observed.
__aicore__ inline int restore_ticket(int slot) {
    const int group = slot / shape::GroupSlots;
    return group < 10 ? group : group == 10 ? shape::RawRelease : dsv41_k7::runtime::t8::ActivationLocal;
}
static_assert(shape::Slots == 48 && shape::GroupSlots == 4 && shape::RawRelease == 12 &&
              dsv41_k7::runtime::t8::ActivationLocal == 15);
static_assert(shape::EarlySlots==12 && ActivationSlots<shape::EarlySlots && 288*48*8<=RawUb);

struct HybridTrace {
    dsv41_k7::runtime::TargetTrace& trace;
    uint16_t layer, routes;
    uint64_t start;
    __aicore__ inline void mark(dsv41_k7::ProfStageId stage) {
        trace.end(start, stage, layer, routes);
        start=trace.begin();
    }
};

__aicore__ inline const __gm__ shape::OwnerSchedule& schedule_of(
    __gm__ int64_t* args, int count, int owner)
{
    return reinterpret_cast<__gm__ const shape::RankSchedule*>(args[shape::ScheduleArg])->shape[count-1][owner];
}

#include "hybrid_front.hpp"
#include "hybrid_scatter_plan.hpp"
#if defined(__DAV_VEC__)
#ifdef K7_RESIDENT_GROUP
constexpr int LUTUb = hybrid_front::Tables;
#else
constexpr int LUTUb = 233 * 1024;
#endif
using Lut = Tile<TileType::Vec, uint8_t, 1, 1536>;
__aicore__ inline void prepare_lut(__gm__ int64_t* args) {
    using GM=GlobalTensor<uint8_t,Shape<1,1,1,1,1536>,pto::Stride<1536,1536,1536,1536,1>,Layout::ND>;
    Lut lut; TASSIGN(lut,LUTUb);
    GM source(ptr_of<uint8_t>(args,grouped_w13::Lut));
    TLOAD(lut,source);
    set_flag(PIPE_MTE2,PIPE_V,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k5));
    wait_flag(PIPE_MTE2,PIPE_V,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k5));
}

constexpr int DataStride=64;
constexpr int DataUb=224*1024, ScalesUb=228*1024;
static_assert(shape::PrivateResultCap<=TotalUb);
static_assert(grouped_w13::Epilogue+16*1024<=DataUb);
static_assert(DataUb+MaxRows*DataStride<=ScalesUb);
// The UB reservation keeps the original bank spacing. Only the
// first 2 * MaxRows * 32 bytes of data and 2 * MaxRows * 2 bytes of
// E8 pairs are needed. All scale bytes fit one vector register.
static_assert(MaxRows*2*2<=256 && Components==6);
using NdData=Tile<TileType::Vec,uint8_t,MaxRows,DataStride,BLayout::RowMajor,DYNAMIC,DataStride>;
using NdScales=Tile<TileType::Vec,uint8_t,MaxRows,32,BLayout::RowMajor,DYNAMIC,32>;
// Gate and Up are the two private FIX planes for one joint job. Each
// 64-wide load stays inside its own plane even on the final N96 row.
__tf__ __aicore__ inline void project_nd(
    NdData::TileDType __out__ data_arg, NdScales::TileDType __out__ scales_arg,
    grouped_w13::RawReduction::TileDType __in__ gate_arg,
    grouped_w13::RawReduction::TileDType __in__ up_arg,
    Lut::TileDType __in__ lut_arg, uint32_t tokens, uint16_t routes,
    uint16_t width, uint16_t first_row, uint16_t rows) {
    auto* gate=(__ubuf__ float*)__cce_get_tile_ptr(gate_arg);
    auto* up=(__ubuf__ float*)__cce_get_tile_ptr(up_arg);
    auto* data=(__ubuf__ uint8_t*)__cce_get_tile_ptr(data_arg);
    auto* scales=(__ubuf__ uint8_t*)__cce_get_tile_ptr(scales_arg);
    auto* lut=(__ubuf__ uint8_t*)__cce_get_tile_ptr(lut_arg);
    __VEC_SCOPE__ {
        MaskReg all=pset_b32(PAT_ALL),low=pset_b32(PAT_VL32),high;
        pxor(high,all,low,all);
        const auto bytes=pset_b8(PAT_ALL);
        const auto head=pset_b8(PAT_VL32);
        uint32_t nx=width/2-32;
        const auto tail=CreatePredicate<uint8_t>(nx);

        // PART_P0 writes one E4M3 byte per 32-bit lane. A nibble
        // pair uses byte offsets 8*i and 8*i+4 of that register.
        RegTensor<uint8_t> base,even0,odd0,neutral;
        vci((RegTensor<int8_t>&)base,static_cast<int8_t>(0),INC_ORDER);
        vshls(even0,base,static_cast<uint8_t>(3),bytes,MODE_ZEROING);
        vadds(odd0,even0,static_cast<uint8_t>(4),bytes,MODE_ZEROING);
        // A scale block contains sixteen E8 pairs for each K64.
        // A complete job has at most three blocks of two planes.
        RegTensor<uint8_t> scale_row,byte_in_code,local_row,block,bit,lo4,scale_strip;
        vbr(neutral,static_cast<uint8_t>(127));
        scale_strip=neutral;
        vbr(bit,static_cast<uint8_t>(1));
        vand(byte_in_code,base,bit,bytes);
        vshrs(local_row,base,static_cast<uint8_t>(1),bytes,MODE_ZEROING);
        if (width==64) {
            scale_row=local_row;
        } else {
            vbr(lo4,static_cast<uint8_t>(15));
            vand(local_row,local_row,lo4,bytes);
            vshrs(block,base,static_cast<uint8_t>(6),bytes,MODE_ZEROING);
            vshls(block,block,static_cast<uint8_t>(4),bytes,MODE_ZEROING);
            vor(scale_row,block,local_row,bytes);
            vshrs(block,base,static_cast<uint8_t>(5),bytes,MODE_ZEROING);
            vand(block,block,bit,bytes);
            vshls(block,block,static_cast<uint8_t>(1),bytes,MODE_ZEROING);
            vor(byte_in_code,byte_in_code,block,bytes);
        }
        RegTensor<uint8_t> second;
        vadds(second,base,static_cast<uint8_t>(32),bytes,MODE_ZEROING);
        MaskReg first;
        vcmps_lt(first,(RegTensor<int8_t>&)base,static_cast<int8_t>(32),bytes);
        RegTensor<float> upper,lower,one;
        vbr(upper,10.f);vbr(lower,-10.f);vbr(one,1.f);
        RegTensor<int32_t> bias;
        vbr(bias,254);
        for (uint16_t r=0;r<routes;++r) {
            const uint16_t row=((tokens>>(3*r))&7)*Components-first_row;
            RegTensor<uint8_t> even,odd;
            RegTensor<uint32_t> code;
            vbr(code,0u);
            vbr(even,static_cast<uint8_t>(0));vbr(odd,static_cast<uint8_t>(0));
            for (uint16_t p=0;p<width;p+=64) {
                const uint16_t col=p ? width-64 : 0;
                RegTensor<float> g,u,v;
                vbr(g,0.f);vbr(u,0.f);
#pragma unroll 6
                for (uint16_t c=0;c<Components;++c) {
                    RegTensor<float> a,b;
                    const uint32_t offset=(row+c)*width+col;
                    vlds(a,gate,offset,NORM);vlds(b,up,offset,NORM);
                    vadd(g,g,a,all);vadd(u,u,b,all);
                }
                RegTensor<bfloat16_t> bg,bu;
                vcvt(bg,g,all,ROUND_R,RS_DISABLE,PART_EVEN);
                vcvt(bu,u,all,ROUND_R,RS_DISABLE,PART_EVEN);
                vcvt(g,bg,all,PART_EVEN);vcvt(u,bu,all,PART_EVEN);
                vmin(g,g,upper,all);vmin(u,u,upper,all);vmax(u,u,lower,all);
                vmuls(v,g,-1.f,all,MODE_ZEROING);vexp(v,v,all,MODE_ZEROING);
                vadd(v,v,one,all);vdiv(v,one,v,all);
                vmul(v,g,v,all);vmul(v,v,u,all);

                // OCP E4M3. A zero shared exponent uses reciprocal 2^127.
                RegTensor<float> mag,lo,hi,mx;
                vabs(mag,v,all);vcmax(lo,mag,low);vcmax(hi,mag,high);
                vdup(lo,lo,all,POS_LOWEST,MODE_ZEROING);
                vdup(hi,hi,all,POS_LOWEST,MODE_ZEROING);
                vsel(mx,lo,hi,low);
                RegTensor<int32_t> e,recip;
                vshrs(e,(RegTensor<int32_t>&)mx,23,all,MODE_ZEROING);
                vadds(e,e,-8,all,MODE_ZEROING);vmaxs(e,e,0,all,MODE_ZEROING);
                vsub(recip,bias,e,all,MODE_ZEROING);
                vshls(recip,recip,23,all,MODE_ZEROING);
                vmul(v,v,(RegTensor<float>&)recip,all,MODE_ZEROING);
                vector_f8e4m3 q;
                vcvt(q,v,all,ROUND_R,RS_ENABLE,PART_P0);
                RegTensor<uint32_t> e0,e1;
                vdup(e0,(RegTensor<uint32_t>&)e,all,POS_LOWEST,MODE_ZEROING);
                vdup(e1,(RegTensor<uint32_t>&)e,all,POS_HIGHEST,MODE_ZEROING);
                vshls(e1,e1,8u,all,MODE_ZEROING);vor(e0,e0,e1,all);
                // In the 96 case the two vectors overlap one group.
                // Its code is identical. The second vector contributes
                // its upper 32 elements to the final output.
                if (!p) {
                    code=e0;
                    vselr(even,(vector_u8&)q,even0);
                    vselr(odd,(vector_u8&)q,odd0);
                } else {
                    RegTensor<uint8_t> eidx,oidx,x,y;
                    const uint8_t shift=width==96 ? 128 : 0;
                    vadds(eidx,even0,shift,bytes,MODE_ZEROING);
                    vadds(oidx,odd0,shift,bytes,MODE_ZEROING);
                    vselr(x,(vector_u8&)q,eidx);vselr(y,(vector_u8&)q,oidx);
                    vsel(even,even,x,first);vsel(odd,odd,y,first);
                    vshls(e0,e0,static_cast<uint32_t>(col/4),all,MODE_ZEROING);
                    vor(code,code,e0,all);
                }
            }
            // Byte subtraction wraps for earlier rows. Only the six
            // rows belonging to this token can satisfy which < 6.
            RegTensor<uint8_t> which,expanded,adjust;
            MaskReg live,nonzero;
            vadds(which,scale_row,static_cast<uint8_t>(-r*6),bytes,MODE_ZEROING);
            vcmps_lt(live,which,static_cast<uint8_t>(6),bytes);
            vselr(expanded,(vector_u8&)code,byte_in_code);
            vcmps_ne(nonzero,(vector_s8&)expanded,static_cast<int8_t>(0),live);
            vshls(adjust,which,static_cast<uint8_t>(1),bytes,MODE_ZEROING);
            vadd(adjust,adjust,which,bytes);
            vadds(adjust,adjust,static_cast<uint8_t>(-8),bytes,MODE_ZEROING);
            vadd(expanded,expanded,adjust,bytes);
            vsel(scale_strip,expanded,scale_strip,nonzero);
#pragma clang loop unroll(disable)
            for (uint16_t c=0;c<Components;++c) {
                RegTensor<uint8_t> table,a,b;
                vlds(table,lut,c*256,NORM);
                vselr(a,table,even);vselr(b,table,odd);
                vshls(b,b,static_cast<uint8_t>(4),bytes,MODE_ZEROING);
                vor(a,a,b,bytes);
                const uint16_t m=r*Components+c;
                vsts(a,data,m*32,NORM_B8,head);
                if (width!=64) {
                    RegTensor<uint8_t> hi;
                    vselr(hi,a,second);
                    vsts(hi,data,(rows+m)*32,NORM_B8,tail);
                }
            }
        }
        uint32_t length=rows*(width==64 ? 2 : 4);
        vsts(scale_strip,scales,0,NORM_B8,CreatePredicate<uint8_t>(length));
    }
}

__aicore__ __attribute__((always_inline)) inline void project_rows(
    __gm__ int64_t* args,const shape::Job& job,unsigned mask,int j,int first,bool more) {
    const int width=job.width, col=shape::activation_col(width);
    uint32_t order=0;
    uint16_t routes=0;
    do {
        order|=__builtin_ctz(mask)<<(3*routes);
        ++routes;
        mask&=mask-1;
    } while (mask);
    const int rows=p5::physical_rows(routes);
    constexpr int stride=12*1024;
    static_assert(ScalesUb + MaxRows * 32 <= LUTUb);
#ifdef K7_RESIDENT_GROUP
    static_assert(ScalesUb + stride + MaxRows * 32 <= LUTUb);
#else
    static_assert(LUTUb+1536<=DataUb+stride);
#endif
    static_assert(OutUb+Tokens*N*sizeof(BF16)<=192*1024);
    static_assert(ScalesUb+stride+MaxRows*32<=PTO_UBUF_SIZE_BYTES);
    const bool second=j%2!=0;
    const int bank=second ? stride : 0;
    NdData data(rows); TASSIGN(data,DataUb+bank);
    NdScales scales(rows); TASSIGN(scales,ScalesUb+bank);
    Lut lut; TASSIGN(lut,LUTUb);
    grouped_w13::RawReduction gate,up;
    TASSIGN(gate,job.result_base);
    TASSIGN(up,job.result_base+job.m*width*sizeof(float));
    TEXPANDS(data,static_cast<uint8_t>(0));
    grouped_w13::private_ready(j);
    // Match the finite E4M3 saturation mode of PTO TQUANT. Restore it
    // before returning to the resident vector pipeline.
    const auto saved=get_ctrl();
    set_ctrl(uint64_t{1}<<50);
    project_nd(data.data(),scales.data(),gate.data(),up.data(),lut.data(),order,routes,width,job.first_row,rows);
    set_ctrl(saved);
    // Each job owns complete K64 planes including its padding.
    // Values are [5][768][32], scales are [48][5][16][2].
    // first is always M16 aligned. No two jobs own the same DMA byte.
    const int panes=width==64 ? 1 : 2;
    const int pane=col/64;
    auto* a=ptr_of<uint8_t>(args,Activation)+(pane*shape::Rows+first)*32;
    auto* s=ptr_of<uint8_t>(args,ActivationScale)+first*10+pane*32;
    set_flag(PIPE_V,PIPE_MTE3,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k5));
    wait_flag(PIPE_V,PIPE_MTE3,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k5));
    pto_copy_ubuf_to_gm_align_v2(a,reinterpret_cast<__ubuf__ uint8_t*>(data.data()),
        0,panes,rows*32,0,shape::Rows*32,rows*32);
    pto_copy_ubuf_to_gm_align_v2(s,reinterpret_cast<__ubuf__ uint8_t*>(scales.data()),
        0,rows/16,panes*32,0,160,panes*32);
    if (more) set_flag(PIPE_MTE3,PIPE_V,static_cast<event_t>(6+second));
}

constexpr int RestoreUb=192*1024;
using RestoreTile=Tile<TileType::Vec,float,shape::Slots,16>;
static_assert(RestoreUb+shape::Slots*16*sizeof(float)<=PTO_UBUF_SIZE_BYTES);

__aicore__ inline void stage_restore(__gm__ int64_t* args) {
    constexpr int Words=shape::Slots*16;
    using GM=GlobalTensor<float,Shape<1,1,1,shape::Slots,16>,
                         pto::Stride<Words,Words,Words,16,1>,Layout::ND>;
    RestoreTile tile; TASSIGN(tile,RestoreUb);
    static_assert(RestoreUb+Words*sizeof(float)<=DirectMasksUb);
    GM src(ptr_of<float>(args,RouteWeights));
    TLOAD(tile,src);
    set_flag(PIPE_MTE2,PIPE_S,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k7));
}

__aicore__ inline void restore_local(__gm__ int64_t* args,int owner,int count,HybridTrace& timing) {
    RestoreTile rows; TASSIGN(rows,RestoreUb);
    Masks direct; TASSIGN(direct,DirectMasksUb);
    static_assert(Tokens==8 && dsv41_k7::kTargetTopK==6);
    uint32_t remaining=0x66666666u;
    timing.mark(dsv41_k7::kStageMoeScatterRestoreStart);
    // FIX delivers the ordered stream on a single queue. Consume the
    // released contributions directly, without walking six token lists.
    // Moving the three tile bases keeps every VF displacement constant.
    unsigned cursor=0, routed=0;
    for (int slot=0;slot<count;++slot) {
        const auto tick=timing.trace.begin();
        if (slot%shape::GroupSlots==0) {
            wait_intra_block(PIPE_V, restore_ticket(slot));
            cursor=shape::result_address(slot,routed);
        }
        unsigned mask=direct.GetValue(slot) & 255u;
        if (!mask || mask>255u) trap();
        do {
            const unsigned token=__builtin_ctz(mask);
            const unsigned unit=1u<<(token*4);
            const unsigned field=unit*15u;
            if (!(remaining&field)) trap();
            remaining-=unit;
            const float weight=rows.GetValue(slot*16+token);
            Raw<MaxRows> raw; TASSIGN(raw,cursor);
            Total total; TASSIGN(total,TotalUb+token*N*sizeof(float));
            if (remaining&field) {
                restore_row(total.data(),total.data(),raw.data(),0,0,weight);
            } else {
                FinalWireTile row; TASSIGN(row,OutUb+token*N*sizeof(BF16));
                restore_row<true>(total.data(),total.data(),raw.data(),0,0,weight,row.data());
            }
            cursor+=shape::ContributionBytes;
            ++routed;
            mask&=mask-1;
        } while(mask);
        timing.trace.end(tick,dsv41_k7::kStageT8Restore,timing.layer,slot);
    }
    if (remaining || routed!=shape::Slots) trap();
    timing.trace.end(timing.start,dsv41_k7::kStageW2Append,timing.layer,routed);
#if DSV41_PROFILE_MODE == 1
    set_flag(PIPE_V,PIPE_S,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k6));
    wait_flag(PIPE_V,PIPE_S,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k6));
#endif
    timing.mark(dsv41_k7::kStageMoeScatterRestoreDone);
    set_flag(PIPE_V,PIPE_MTE3,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k0));
    wait_flag(PIPE_V,PIPE_MTE3,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k0));
    FinalWireTile out; TASSIGN(out,OutUb);
    auto* wire=ptr_of<BF16>(args,Wire)+args[WireRow]*Hidden+owner*N;
    pto_copy_ubuf_to_gm_align_v2(reinterpret_cast<__gm__ uint8_t*>(wire),
        reinterpret_cast<__ubuf__ uint8_t*>(out.data()),0,Tokens,N*2,12,Hidden*2,N*2);
    // The MTE3 quorum covers exactly the eight BF16 stores. Its
    // publication is independent of the H1 MTE2 lease on low UB.
    timing.mark(dsv41_k7::kStageHybridWire);
    timing.trace.post_wire(timing.layer,1);
    set_flag(PIPE_V,PIPE_MTE2,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k5));
    wait_flag(PIPE_V,PIPE_MTE2,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k5));
}
#endif

#if defined(__DAV_VEC__)
constexpr int VectorW2Packets=6;
// Row-plan publishers use [0,288). The high end is below SharedReady's
// V1 spill. The early DMA must not share a byte with either writer.
// Sinkhorn uses low UB through its 512-word square buffer.
constexpr int W2UbBase=12*1024;
static_assert(9472+512*4<=W2UbBase);
static_assert(VectorW2Packets==dsv41_k7::kTargetTopK);
static_assert(W2UbBase+VectorW2Packets*shape::W2Packet<=TotalUb);
static_assert(W2UbBase>=288 && shape::W2Packet==scattered_w2::Pitch);

// Stable first occurrence means that compact slot j is exactly token
// zero's j-th selection. No U, mask or mutable plan field is read here.
template <bool SignalCube = true>
__aicore__ inline void issue_w2_head(__gm__ int64_t* args,int owner,__gm__ int32_t* row) {
    auto* weights=ptr_of<uint8_t>(args,Weight);
    auto* scales=ptr_of<uint8_t>(args,WeightScale);
    constexpr auto hint=static_cast<uint8_t>(TLoadL2Hint::NotAllocDrop);
    // A single aligned row includes the two unconsumed pad indices.
    // The selector is acquired by vector FFTS before this MTE2 load.
    PlanTile<int32_t,8> selected;
    TASSIGN(selected,1024);
    PlanGm<int32_t,8> input(row);
    TLOAD(selected,input);
    PtoSetWaitFlag<PIPE_MTE2,PIPE_S>();
    if constexpr (SignalCube) {
        // Top6 #14 and row-zero selector are now visible. Forward the local
        // ID-ready ticket before the six W2 DMAs. Generation 2 of InsertLocal
        // only fires after Cube finishes W13 and posts W2PreloadFlag.
        if (shape::is_prefix_owner(owner))
            set_intra_block(PIPE_S,dsv41_k7::runtime::t8::InsertLocal);
    }
#pragma unroll
    for (int i=0;i<VectorW2Packets;++i) {
        const auto expert=static_cast<uint32_t>(selected.GetValue(i));
        if (expert>=dsv41_k7::kTargetExperts) trap();
        constexpr int bytes = dsv41_k7::moe::kW2BurstPanelPayloadBytes;
        const unsigned offset = (expert * shape::Owners + owner) * bytes;
        auto* dst=reinterpret_cast<__ubuf__ uint8_t*>(
            static_cast<uintptr_t>(W2UbBase+i*shape::W2Packet));
        pto_copy_gm_to_ubuf_align_v2<uint8_t>(dst, weights + offset, 0, 1, bytes, 0, 0, false, hint, 0, 0);
        pto_copy_gm_to_ubuf_align_v2<uint8_t>(dst + bytes, scales + offset / 16, 0, 1, bytes / 16,
                                             0, 0, false, hint, 0, 0);
    }
    set_flag(PIPE_MTE2,PIPE_MTE3,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k7));
}

template<int Start,int Count,int Ticket>
__aicore__ inline void insert_head_slice() {
    static_assert(Start+Count<=VectorW2Packets);
    using From=Tile<TileType::Vec,int8_t,Count,shape::W2Packet,BLayout::RowMajor,Count,shape::W2Packet,SLayout::NoneBox,512>;
    using To=Tile<TileType::Mat,int8_t,Count,shape::W2Packet,BLayout::RowMajor,Count,shape::W2Packet,SLayout::NoneBox,512>;
    From from; TASSIGN(from,W2UbBase+Start*shape::W2Packet);
    To to; TASSIGN(to,shape::w2_address(Start));
    TINSERT(to,from,0,0);
    set_intra_block(PIPE_MTE3,Ticket);
}

__aicore__ inline void insert_w2_head() {
    namespace flow=dsv41_k7::runtime::t8;
    wait_flag(PIPE_MTE2,PIPE_MTE3,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k7));
    wait_intra_block(PIPE_MTE3,shape::W2PreloadFlag);
    insert_head_slice<0,2,flow::InsertLocal>();
    insert_head_slice<2,4,flow::InsertRest>();
}
#endif

#if defined(__DAV_CUBE__)
#include "hybrid_shared.hpp"
#include "w2_stream.hpp"
#include "hybrid_scatter_weights.hpp"

// Compact M strides must agree on A, SA, MMAD, L0C and both FIX
// planes. The private result offset is in bytes of the *live* M.
template<int Width,int Step>
__aicore__ __attribute__((noinline)) inline void cube_panel(
    __gm__ int64_t* args,const shape::Job& job,int j,const weight_pipeline::PacketSource& packets) {
    using Gate=weight_pipeline::Acc<2*Width>;
    using RawTile=Tile<TileType::Vec,float,48,Width,BLayout::RowMajor,DYNAMIC,Width,SLayout::NoneBox,512>;
    const int base=job.result_base, plane=job.m*Width*sizeof(float);
    Gate gate(job.m); TASSIGN(gate,base);
    weight_pipeline::multiply<Width,Step>(args,job,j,packets,gate);
    set_flag(PIPE_M,PIPE_MTE1,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k7));
    wait_flag(PIPE_M,PIPE_MTE1,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k7));
    set_flag(PIPE_M,PIPE_FIX,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k2));
    wait_flag(PIPE_M,PIPE_FIX,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k2));
    RawTile dst(job.m);
    TASSIGN(dst,base);
    TEXTRACT<RawTile,Gate,AccToVecMode::SingleModeVec0>(dst,gate,0,0);
    TASSIGN(dst,base+plane);
    TEXTRACT<RawTile,Gate,AccToVecMode::SingleModeVec0>(dst,gate,0,Width);
    grouped_w13::private_ready(j);
}

template<int Width>
__aicore__ inline void run_panel(__gm__ int64_t* args,const shape::Job& job,int j,const weight_pipeline::PacketSource& packets) {
    cube_panel<Width,shape::panel_step(Width)>(args,job,j,packets);
}

// Per-layer, immutable roots only. The mutable data behind ids and the
// route masks must not enter the scalar cache until PlanLocal is acquired.
// Keep the specialized W13 jobs and the first two weight credits intact.
struct W13Dispatch {
    const __gm__ shape::RankSchedule* schedule;
    __gm__ uint8_t* weights;
    __gm__ uint8_t* scales;
    const __gm__ int32_t* ids;
    bool configured;

    __aicore__ explicit inline W13Dispatch(__gm__ int64_t* args) {
        // The binder publishes one immutable packet per layer. A volatile
        // GM dereference here inserts a C310 800-instruction delay. Use a
        // device load for the schedule pointer and the published packet
        // for the other, immutable roots.
        const auto* roots = args;
        schedule = reinterpret_cast<const __gm__ shape::RankSchedule*>(
            __builtin_cce_ld_dev(args + shape::ScheduleArg, 0));
        weights = reinterpret_cast<__gm__ uint8_t*>(roots[grouped_w13::Weight]);
        scales = reinterpret_cast<__gm__ uint8_t*>(roots[grouped_w13::WeightScale]);
        ids = reinterpret_cast<const __gm__ int32_t*>(roots[ExpertIndex]);
        configured = weights && scales && schedule && ids &&
                     roots[dsv41_k7::moe::kW2BurstLayoutArg] == dsv41_k7::moe::kW2BurstLayout &&
                     roots[shape::RecordArg] == shape::Record;
    }

    // Consume V1's pre-Plan ID-ready ticket (generation 1 of InsertLocal #30),
    // then bypass the cache for this generation's row-zero selector.
    // The first two records include both scales. No Compact ID is read.
    // Shared Down owns the fifth slab until both operands have been read.
    __aicore__ inline bool preload_prefix(int owner, const __gm__ int32_t* first_row) const {
        wait_intra_block(PIPE_S, dsv41_k7::runtime::t8::InsertLocal + LaneOffset);
        dsb(DSB_DDR);
        if (!configured) return false;
        const auto spec = shape::prefix_spec(owner);
        const uint32_t expert = __builtin_cce_ld_dev(const_cast<__gm__ int32_t*>(first_row + spec.slot), 0);
        if (expert >= dsv41_k7::kTargetExperts) return false;
        const uint32_t expert_base = expert * weight_pipeline::Expert;
        weight_pipeline::fetch_bytes(weights, scales, expert_base + spec.offset0, spec.packet_bytes, 0);
        weight_pipeline::fetch_bytes(weights, scales, expert_base + spec.offset1, spec.packet_bytes, 1);
        return true;
    }

    __aicore__ inline void drain_preload_abort() const {
        wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k0));
        wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k1));
        pipe_barrier(PIPE_MTE2);
    }

    __aicore__ inline void launch(__gm__ int64_t* args, int owner, int count,
                                  bool preloaded = false) const {
        if (!preloaded) {
            const auto& p = schedule->shape[count-1][owner].packets[0];
            if (p.bytes32) {
                const uint32_t offset = static_cast<uint32_t>(ids[p.slot]) * weight_pipeline::Expert + p.offset;
                weight_pipeline::fetch_bytes(weights, scales, offset, p.bytes32*32, 0);
            }
        }
        shared_pipeline::load<true,false>(args+1,owner*N);
    }
};

#endif

template <int VecRole = 0, typename Coefficients>
__aicore__ inline uint32_t execute(__gm__ int64_t* args,int owner,int role,int count,
                                  HybridTrace& timing, const Coefficients& coeff,
                                  bool preloaded = false) {
    const auto& schedule=schedule_of(args,count,owner);
    const int jobs=schedule.count;
#if defined(__DAV_CUBE__)
    // Like ExpertIndex, the Compact masks are first read after PlanLocal.
    const auto* masks=ptr_of<int32_t>(args,RouteMask);
    timing.mark(dsv41_k7::kStageHybridShared);
    const weight_pipeline::PacketSource packets(args,schedule);
    // Even the narrowest N64 job has five full records. No empty
    // owner may acquire a credit, except for the separate Shared path.
    static_assert(Hidden/shape::packet_k(64,512)==shape::WeightDepth);
    if (jobs) {
        if (!preloaded) packets.fetch(1,1);
        packets.fetch(2,2);
        packets.fetch(3,3);
    }
    shared_pipeline::compute();
    shared_down(args,owner);
    if (jobs) {
        set_flag(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k7));
        wait_flag(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k7));
        packets.fetch(4,4);
    }
    timing.trace.end(timing.start,dsv41_k7::kStageT8JobsStart,timing.layer,count);
    int result_base=0;
    for (int j=0;j<jobs;++j) {
        const auto job=live_job(masks[schedule.jobs[j].slot] & 255u,schedule.jobs[j],result_base);
        if (job.width==96) run_panel<96>(args,job,j,packets);
        else if (job.width==128) run_panel<128>(args,job,j,packets);
        else run_panel<64>(args,job,j,packets);
#if DSV41_PROFILE_MODE == 1
        if (!j) timing.trace.end(timing.start,dsv41_k7::kStageT8FirstJob,timing.layer,count);
#endif
    }
    // Shared reuses L0C after the final FIX has consumed every private result.
    set_flag(PIPE_FIX,PIPE_M,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k2));
    wait_flag(PIPE_FIX,PIPE_M,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k2));
    timing.mark(dsv41_k7::kStageHybridCubeW13);
    // Both L1 writers start only after the last W13 extraction. A
    // zero-job owner follows this same edge after the Shared down read.
    set_intra_block(PIPE_MTE1,shape::W2PreloadFlag+16);
    set_flag(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k6));
    wait_flag(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k6));
    const stream_w2::Panels panels(args,owner);
    panels.admit<6>(count);
    timing.mark(dsv41_k7::kStageHybridSharedDone);
    timing.mark(dsv41_k7::kStageHybridW13);
    namespace flow = dsv41_k7::runtime::t8;
    const auto wait = timing.trace.begin();
    // PlanTicket already made all command words visible to Scalar.
    // Only the activation read needs the cross-owner prefix vote.
    wait_intra_block(PIPE_MTE2, flow::PrefixLocal + 16);
    // V0 returns its local private results on the V pipe. Only FIX
    // needs this edge. Do not hold the first A/SA DMA for the tail.
    wait_intra_block(PIPE_FIX,shape::RawRelease);
    timing.trace.end(wait,dsv41_k7::kStageT8PrefixReady,timing.layer,count);
    timing.trace.end(wait, dsv41_k7::kStageT8Handoff, timing.layer, 3);
    timing.mark(dsv41_k7::kStageHybridReady);
    stream_w2::deliver(args,panels,count,timing);
    // All W2 extractions are queued. The only writer below is MTE2.
    // Run it behind the last extraction, in parallel with M/FIX and
    // vector restore. No L0 reuse until the edges below.
    set_flag(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k6));
    wait_flag(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k6));
    if (timing.trace.prime_mla)
        dsv41_k7::runtime::prime_after_w2(timing.trace, timing.layer, owner);
    // Order subsequent H1 L1/L0 preloads (prime_attention_layout, QA/QB
    // weights, Engram projection) behind the last W2 MTE1/M/FIX reads
    // without stalling PIPE_S in Mode A.
    set_flag(PIPE_M,PIPE_MTE1,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k6));
    wait_flag(PIPE_M,PIPE_MTE1,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k6));
    set_flag(PIPE_FIX,PIPE_M,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k6));
    wait_flag(PIPE_FIX,PIPE_M,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k6));
#if DSV41_PROFILE_MODE == 1
    set_flag(PIPE_FIX,PIPE_S,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k6));
    wait_flag(PIPE_FIX,PIPE_S,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k6));
#endif
    timing.mark(dsv41_k7::kStageHybridW2);
#elif defined(__DAV_VEC__)
    constexpr bool allow_v0 = (VecRole != 2);
    constexpr bool allow_v1 = (VecRole != 1);
    const int vrole = VecRole ? VecRole : role;
    set_mask_norm();
    set_vector_mask(-1,-1);
    if constexpr (allow_v0) {
    if (vrole==1) {
        const auto plan_start=timing.trace.begin();
        // Even an owner with no W13 job restores every compact slot.
        stage_commands(args);
        timing.trace.end(plan_start,dsv41_k7::kStageMoeScatterOwnerPlan,timing.layer);
#ifndef K7_RESIDENT_GROUP
        prepare_lut(args);
#endif
        const auto direct_start=timing.trace.begin();
        stage_restore(args);
        timing.trace.end(direct_start,dsv41_k7::kStageT8DirectRestore,timing.layer,count);
        const int early=schedule.early_jobs;
        // Placement balances the first twelve slots by panel width.
        // An earlier-numbered expert can follow a later one. Signal at
        // the last job required by this owner, including an empty prefix.
        int release=0, producers=0;
        for (int j=0;j<early;++j) {
            if (schedule.jobs[j].slot<ActivationSlots) {
                release=j+1;
                ++producers;
            }
        }
        if (!early)
            timing.trace.end(timing.start,dsv41_k7::kStageT8PrefixJobs,timing.layer,0);
        if (!release) {
            timing.trace.end(timing.start,dsv41_k7::kStageT8ActivationJobs,timing.layer,0);
            ffts_cross_core_sync(PIPE_MTE3,getFFTSMsg(0,EarlyActivation));
        }
        // UB commands remain live through both W13 and W2.
        Masks direct; TASSIGN(direct,DirectMasksUb);
        int result_base=0;
        for (int j=0;j<jobs;++j) {
            const uint32_t command = direct.GetValue(schedule.jobs[j].slot);
            const unsigned mask = command & 255u;
            const auto job=live_job(mask,schedule.jobs[j],result_base);
            if (j>=2) wait_flag(PIPE_MTE3,PIPE_V,static_cast<event_t>(6+(j&1)));
            project_rows(args,job,mask,j,command >> 16,j+2<jobs);
            if (j+1==early)
                timing.trace.end(timing.start,dsv41_k7::kStageT8PrefixJobs,timing.layer,early);
            if (j+1==release) {
                timing.trace.end(timing.start,dsv41_k7::kStageT8ActivationJobs,timing.layer,producers);
                ffts_cross_core_sync(PIPE_MTE3,getFFTSMsg(0,EarlyActivation));
            }
        }
    }
    }
    if constexpr (allow_v1) {
    if (vrole!=1) {
        // The compactor publishes all physical rows before PlanTicket.
        ffts_cross_core_sync(PIPE_MTE3,getFFTSMsg(0,EarlyActivation));
        ffts_cross_core_sync(PIPE_MTE3, getFFTSMsg(0, dsv41_k7::runtime::t8::Activation));
    }
    }
    timing.mark(dsv41_k7::kStageHybridW13);
    namespace flow = dsv41_k7::runtime::t8;
    const auto wait = timing.trace.begin();
    if constexpr (allow_v0) {
        if (vrole==1) {
            // MTE3 retires the ND stores before Activation. V can consume
            // W2 FIX credits independently of the global tail GM release.
            wait_flag_dev(PIPE_MTE3,EarlyActivation);
            ffts_cross_core_sync(PIPE_MTE3,getFFTSMsg(0,flow::Activation));
            wait_flag_dev(PIPE_MTE3,flow::Activation);
            set_intra_block(PIPE_MTE3,flow::ActivationLocal);
        }
    }
    if constexpr (allow_v1) {
        if (vrole!=1) {
            // Coefficients no longer alias the in-flight W2 DMA. Run
            // them while Cube is multiplying W13, before the insert wait.
            coeff(owner,vrole);
            // Coefficients are V1's only H1 output. The original six
            // head inserts run independently of the rank admission.
            timing.trace.post_wire(timing.layer,vrole);
            // Insert on the local last W13 extract independently of
            // other clusters' activations. PrefixLocal now orders only
            // the GM activation DMA. The head already owns its UB.
            wait_flag_dev(PIPE_MTE2,EarlyActivation);
            set_intra_block(PIPE_MTE2,flow::PrefixLocal);
            insert_w2_head();
            // Retain the UB head through TINSERT before H1 can reuse it.
            PtoSetWaitFlag<PIPE_MTE3,PIPE_S>();
            wait_flag_dev(PIPE_S,flow::Activation);
            dsb(DSB_DDR);
        }
    }
    timing.trace.end(wait, dsv41_k7::kStageT8Handoff, timing.layer, 3);
    wait_intra_block(PIPE_V,SharedReady);
    if constexpr (allow_v0) {
    if (vrole==1) {
        // All W13 result reads and the SharedReady wait are ahead
        // of this credit. Only then may FIX reuse UB and local IDs 0..11.
        set_intra_block(PIPE_V,shape::RawRelease);
        wait_flag(PIPE_MTE2,PIPE_S,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k7));
        restore_local(args,owner,count,timing);
    }
    }
#endif
    return static_cast<uint32_t>(count);
}
} // namespace track3::moe::hybrid_kernel
