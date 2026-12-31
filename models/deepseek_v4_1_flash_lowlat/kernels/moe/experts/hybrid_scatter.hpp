// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include "../contracts/local_layout.hpp"
#include "../contracts/synchronization.hpp"

namespace expert_kernels::moe::hybrid_kernel {
namespace shape=lowlat::moe::hybrid;
using shape::sync::DeviceProtocol;
using shape::sync::ActivationSlots;
using shape::sync::EarlyActivation;
namespace route_plan = lowlat::moe::route_plan;
static_assert(shape::EarlySlots==12 && ActivationSlots<shape::EarlySlots && 288*48*8<=RawUb);

struct HybridTrace {
    lowlat::runtime::TargetTrace& trace;
    uint16_t layer, routes;
    uint64_t start;
    __aicore__ inline void mark(lowlat::ProfStageId stage) {
        trace.end(start, stage, layer, routes);
        start=trace.begin();
    }
};

__aicore__ inline const __gm__ shape::Plan& plan_of(__gm__ int64_t* args) {
    return *reinterpret_cast<__gm__ const shape::Plan*>(args[shape::PlanArg]);
}

__aicore__ inline const __gm__ shape::OwnerSchedule& schedule_of(
    __gm__ int64_t* args, int count, int owner)
{
    return reinterpret_cast<__gm__ const shape::RankSchedule*>(args[shape::ScheduleArg])->shape[count-1][owner];
}

#include "hybrid_front.hpp"
#include "hybrid_scatter_plan.hpp"
namespace stream_w2 {
using Relay = shape::Relay;
struct Cut { int rows, slots, live; };

__aicore__ inline Cut split(const __gm__ shape::Plan& plan) {
    const auto eighth = plan.row[ActivationSlots];
    const int slots = Relay::split(eighth);
    const auto word = slots == ActivationSlots ? eighth : plan.row[4];
    return {Relay::scale_row(word), slots, Relay::value_row(word)};
}
} // namespace stream_w2

#if defined(__DAV_VEC__)
using CodesOnly = Tile<TileType::Vec,uint8_t,1,shape::CodeBytes>;
constexpr auto ScaleWork = lowlat::UbRegion::from_size(196 * 1024, shape::CodeBytes);
static_assert(ScaleWork.begin >= CommandUb.end && ScaleWork.end <= 220 * 1024);

// The host checked the common 0x7 high nibble. Reading from the
// back keeps every compressed pair live until the load that uses it.
__tf__ __aicore__ inline void restore_codes(CodesOnly::TileDType __in__ src_arg, uint16_t iterations) {
    auto* data = reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(src_arg));
    __VEC_SCOPE__ {
        const auto all = pset_b8(PAT_ALL);
        RegTensor<uint8_t> base, mask;
        vbr(base,static_cast<uint8_t>(112));
        vbr(mask,static_cast<uint8_t>(15));
#pragma clang loop unroll(disable)
        for (uint16_t i=0; i<iterations; ++i) {
            const int j = iterations - 1 - i;
            RegTensor<uint8_t> a,b,x,y;
            vlds(a,data,j*256,NORM);
            vshrs(b,a,static_cast<uint8_t>(4),all,MODE_ZEROING);
            vand(a,a,mask,all);
            vor(a,a,base,all);
            vor(b,b,base,all);
            vintlv(x,y,a,b);
            vsts(y,data,j*512+256,NORM_B8,all);
            vsts(x,data,j*512,NORM_B8,all);
        }
    }
}

__aicore__ __attribute__((always_inline)) inline void send_codes(
        __gm__ int64_t* args, const __gm__ shape::OwnerSchedule& schedule, int j, int jobs) {
    const auto& desc = schedule.jobs[j];
    Commands commands; TASSIGN(commands, CommandUb.begin);
    const uint32_t expert = shape::Relay::expert(commands.GetValue(desc.slot));
    if (expert >= lowlat::kTargetExperts) trap();
    const auto off = expert * shape::W13ExpertStride + shape::W13Values + shape::panel_col(desc.part) * (Hidden / 32);
    const unsigned bytes = shape::panel_width(desc.part) * (Hidden / 32);
    auto* src = ptr_of<uint8_t>(args,grouped_w13::Weight) + off;
    constexpr auto hint = static_cast<uint8_t>(TLoadL2Hint::NotAllocDrop);
    CodesOnly codes; TASSIGN(codes, ScaleWork.begin);
    auto* buffer = reinterpret_cast<__ubuf__ uint8_t*>(ScaleWork.begin);
    const auto dst = shape::Relay::Scales13.begin + shape::code_bank(j,jobs)*shape::CodeBytes;
    DeviceProtocol{}.produce_codes(j, jobs,
        [&]() __aicore__ {
            pto_copy_gm_to_ubuf_align_v2<uint8_t>(buffer,src,0,1,bytes,0,0,false,hint,0,0);
        },
        [&]() __aicore__ { restore_codes(codes.data(),bytes/256); },
        [&]() __aicore__ {
            copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ uint8_t*>(dst),buffer,0,1,bytes/16,0,0);
        });
}

constexpr int LUTUb = hybrid_front::Tables;
using hybrid_front::Lut;

constexpr int DataStride=64;
constexpr int DataUb=220*1024, ScalesUb=223*1024, NdBank=6*1024;
static_assert(shape::PrivateResultCap<=TotalUb);
static_assert(grouped_w13::Epilogue+16*1024<=DataUb);
static_assert(DataUb+MaxRows*DataStride<=ScalesUb);
// One K64 activation per band, with the high half zero on N32.
static_assert(MaxRows*2<=256 && Components==6);
using NdData=Tile<TileType::Vec,uint8_t,MaxRows,DataStride,BLayout::RowMajor,DYNAMIC,DataStride>;
using NdScales=Tile<TileType::Vec,uint8_t,MaxRows,32,BLayout::RowMajor,DYNAMIC,32>;
// A single FIX emits adjacent Gate and Up vectors in each physical row.
__tf__ __aicore__ inline void project_nd(
    NdData::TileDType __out__ data_arg, NdScales::TileDType __out__ scales_arg,
    grouped_w13::RawReduction::TileDType __in__ gate_arg,
    Lut::TileDType __in__ lut_arg, uint32_t tokens, uint16_t routes,
    uint16_t width, uint16_t first_row, uint16_t rows) {
    auto* gate=(__ubuf__ float*)__cce_get_tile_ptr(gate_arg);
    auto* data=(__ubuf__ uint8_t*)__cce_get_tile_ptr(data_arg);
    auto* scales=(__ubuf__ uint8_t*)__cce_get_tile_ptr(scales_arg);
    auto* lut=(__ubuf__ uint8_t*)__cce_get_tile_ptr(lut_arg);
    __VEC_SCOPE__ {
        MaskReg all=pset_b32(PAT_ALL),low=pset_b32(PAT_VL32),high;
        pxor(high,all,low,all);
        const auto bytes=pset_b8(PAT_ALL);
        const auto head=pset_b8(PAT_VL32);
        RegTensor<uint32_t> up_index;
        vci((RegTensor<int32_t>&)up_index, 32, INC_ORDER);
        RegTensor<float> zeros;
        vbr(zeros,0.f);
        // PART_P0 writes one E4M3 byte per 32-bit lane. A nibble
        // pair uses byte offsets 8*i and 8*i+4 of that register.
        RegTensor<uint8_t> base,even0,odd0,neutral;
        vci((RegTensor<int8_t>&)base,static_cast<int8_t>(0),INC_ORDER);
        vshls(even0,base,static_cast<uint8_t>(3),bytes,MODE_ZEROING);
        vadds(odd0,even0,static_cast<uint8_t>(4),bytes,MODE_ZEROING);
        // A scale block contains sixteen E8 pairs for each K64.
        RegTensor<uint8_t> scale_row,byte_in_code,bit,scale_strip;
        vbr(neutral,static_cast<uint8_t>(127));
        scale_strip=neutral;
        vbr(bit,static_cast<uint8_t>(1));
        vand(byte_in_code,base,bit,bytes);
        vshrs(scale_row,base,static_cast<uint8_t>(1),bytes,MODE_ZEROING);
        RegTensor<float> upper,lower,one;
        vbr(upper,10.f);vbr(lower,-10.f);vbr(one,1.f);
        RegTensor<int32_t> bias;
        vbr(bias,254);
        for (uint16_t r=0;r<routes;++r) {
            const uint16_t row=((tokens>>(3*r))&7)*Components-first_row;
            RegTensor<uint8_t> even,odd;
            RegTensor<uint32_t> code;
            {
                RegTensor<float> g,u,v;
                vbr(g,0.f);vbr(u,0.f);
                if (width==64) {
#pragma clang loop unroll(disable)
                    for (uint16_t c=0; c<Components; ++c) {
                        RegTensor<float> a,b;
                        vlds(a,gate,(row+c)*128,NORM);
                        vlds(b,gate,(row+c)*128+64,NORM);
                        vadd(g,g,a,all);
                        vadd(u,u,b,all);
                    }
                } else {
#pragma clang loop unroll(disable)
                    for (uint16_t c=0; c<Components; ++c) {
                        RegTensor<float> pair;
                        vlds(pair,gate,(row+c)*64,NORM);
                        vadd(g,g,pair,all);
                    }
                    vselr((RegTensor<uint32_t>&)u,(RegTensor<uint32_t>&)g,up_index);
                    vsel(g,g,zeros,low);
                    vsel(u,u,zeros,low);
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
                code=e0;
                vselr(even,(vector_u8&)q,even0);
                vselr(odd,(vector_u8&)q,odd0);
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
            }
        }
        // Round only the end of each expert to an M16 tile. Zero
        // inactive rows here so the relay can over-read the final tile.
        RegTensor<uint8_t> empty;
        vbr(empty,static_cast<uint8_t>(0));
#pragma clang loop unroll(disable)
        for (uint16_t m=routes*Components; m<rows; ++m)
            vsts(empty,data,m*32,NORM_B8,head);
        uint32_t length=rows*2;
        vsts(scale_strip,scales,0,NORM_B8,CreatePredicate<uint8_t>(length));
    }
}

__aicore__ __attribute__((always_inline)) inline void project_rows(
    __gm__ int64_t* args,const shape::Job& job,unsigned mask,int j,uint32_t cmd,int cut,int count,bool more) {
    const int width=job.width, col=job.col;
    uint32_t order=0;
    const uint16_t routes=Relay::routes(cmd);
    unsigned shift=0;
    do {
        order|=__builtin_ctz(mask)<<shift;
        shift+=3;
        mask&=mask-1;
    } while (mask);
    const int rows=route_plan::physical_rows(routes);
    constexpr int stride=NdBank;
    static_assert(ScalesUb+MaxRows*32<=DataUb+stride);
    static_assert(ScalesUb+stride+MaxRows*32<=LUTUb);
    static_assert(LUTUb + 1536 <= lowlat::kAivUbUsableBytes);
    static_assert(OutUb+Tokens*N*sizeof(BF16)<=192*1024);
    const bool second=j%2!=0;
    const int bank=second ? stride : 0;
    NdData data(rows); TASSIGN(data,DataUb+bank);
    NdScales scales(rows); TASSIGN(scales,ScalesUb+bank);
    Lut lut; TASSIGN(lut,LUTUb);
    grouped_w13::RawReduction gate;
    TASSIGN(gate,job.result_base);
    grouped_w13::private_ready(j);
    project_nd(data.data(),scales.data(),gate.data(),lut.data(),order,routes,width,job.first_row,rows);
    const int first=Relay::scale_row(cmd);
    const int value_first=Relay::value_row(cmd)+(job.slot>=cut ? Relay::Gap : 0);
    // Only the last producer in each bank can write beyond its live rows.
    const int length=(job.slot+1==cut||job.slot+1==count)?rows:routes*Components;
    constexpr int panes=1;
    const int pane=col/64;
    auto* a=ptr_of<uint8_t>(args,Activation)+(pane*Relay::Pitch+value_first)*32;
    auto* s=ptr_of<uint8_t>(args,ActivationScale)+first*10+pane*32;
    set_flag(PIPE_V,PIPE_MTE3,static_cast<event_t>(lowlat::TargetMoeContract::Events::k5));
    wait_flag(PIPE_V,PIPE_MTE3,static_cast<event_t>(lowlat::TargetMoeContract::Events::k5));
    pto_copy_ubuf_to_gm_align_v2(a,reinterpret_cast<__ubuf__ uint8_t*>(data.data()),
        0,panes,length*32,0,Relay::Pitch*32,rows*32);
    pto_copy_ubuf_to_gm_align_v2(s,reinterpret_cast<__ubuf__ uint8_t*>(scales.data()),
        0,rows/16,panes*32,0,160,panes*32);
    DeviceProtocol{}.output_stored(j, more);
}

constexpr int RestoreUb=192*1024;
using RestoreTile=Tile<TileType::Vec,float,shape::Slots,16>;
static_assert(RestoreUb+shape::Slots*16*sizeof(float)<=PTO_UBUF_SIZE_BYTES);

__aicore__ inline void stage_restore(__gm__ int64_t* args) {
    constexpr int Words=shape::Slots*16;
    constexpr auto hint=static_cast<uint8_t>(TLoadL2Hint::NormalFirstVictim);
    static_assert(RestoreUb+Words*sizeof(float)<=CommandUb.begin);
    pto_copy_gm_to_ubuf_align_v2<uint8_t>(reinterpret_cast<__ubuf__ uint8_t*>(RestoreUb),
        ptr_of<uint8_t>(args,RouteWeights),0,1,Words*sizeof(float),0,0,false,hint,0,0);
    set_flag(PIPE_MTE2,PIPE_S,static_cast<event_t>(lowlat::TargetMoeContract::Events::k7));
}

__aicore__ inline void restore_local(__gm__ BF16* output,int owner,int count,HybridTrace& timing) {
    RestoreTile rows; TASSIGN(rows,RestoreUb);
    Commands direct; TASSIGN(direct, CommandUb.begin);
    static_assert(Tokens==8 && lowlat::kTargetTopK==6);
    uint32_t remaining=0x66666666u;
    timing.mark(lowlat::kStageMoeScatterRestoreStart);
    // FIX delivers the ordered stream on a single queue. Consume the
    // released contributions directly, without walking six token lists.
    // Moving the three tile bases keeps every VF displacement constant.
    auto consume = [&](int slot, uint64_t tick, unsigned& cursor, unsigned& routed) __aicore__ {
        unsigned mask=Relay::mask(direct.GetValue(slot));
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
            FinalWireTile row; TASSIGN(row,OutUb+token*N*sizeof(BF16));
            restore_row(total.data(),total.data(),raw.data(),weight,row.data(),!(remaining&field));
            cursor+=shape::ContributionBytes;
            ++routed;
            mask&=mask-1;
        } while(mask);
        timing.trace.end(tick,lowlat::kStageT8Restore,timing.layer,slot);
    };
    const auto routed = DeviceProtocol{}.restore(count,
        [&]() __aicore__ { return timing.trace.begin(); }, consume);
    if (remaining || routed!=shape::Slots) trap();
    timing.trace.end(timing.start,lowlat::kStageW2Append,timing.layer,routed);
#if DSV41_PROFILE_MODE == 1
    set_flag(PIPE_V,PIPE_S,static_cast<event_t>(lowlat::TargetMoeContract::Events::k6));
    wait_flag(PIPE_V,PIPE_S,static_cast<event_t>(lowlat::TargetMoeContract::Events::k6));
#endif
    timing.mark(lowlat::kStageMoeScatterRestoreDone);
    set_flag(PIPE_V,PIPE_MTE3,static_cast<event_t>(lowlat::TargetMoeContract::Events::k0));
    wait_flag(PIPE_V,PIPE_MTE3,static_cast<event_t>(lowlat::TargetMoeContract::Events::k0));
    // The complete wire is visible at this HBG task's MTE3 drain.
    auto* wire = output + owner * N;
    pto_copy_ubuf_to_gm_align_v2(reinterpret_cast<__gm__ uint8_t*>(wire),
        reinterpret_cast<__ubuf__ uint8_t*>(OutUb),0,Tokens,N*2,12,Hidden*2,N*2);
    timing.mark(lowlat::kStageHybridWire);
    timing.trace.post_wire(timing.layer,1);
    set_flag(PIPE_V,PIPE_MTE2,static_cast<event_t>(lowlat::TargetMoeContract::Events::k5));
    wait_flag(PIPE_V,PIPE_MTE2,static_cast<event_t>(lowlat::TargetMoeContract::Events::k5));
}
#endif

#if defined(__DAV_VEC__)
constexpr int VectorW2Packets = shape::W2Head;
using Panel = lowlat::moe::W2Panel;
static_assert(9472 + 512 * 4 <= Relay::Head.begin && Relay::Head.end <= TotalUb);
static_assert(VectorW2Packets == lowlat::kTargetTopK);
static_assert(TotalUb + Tokens * N * sizeof(float) <= Relay::Gather.begin);
static_assert(Relay::GatherScale.end <= LUTUb);

// A contiguous K288 packet ends in 160 rows of 16 bytes each.
// Expand the ten 256-byte chunks from back to front inside the same
// slot. Only the low K32 half of each K64 row is live.
using CompactHeads=Tile<TileType::Vec,uint8_t,VectorW2Packets,shape::W2Packet,
    BLayout::RowMajor,VectorW2Packets,shape::W2Packet,SLayout::NoneBox,512>;
__tf__ __aicore__ inline void expand_tail(CompactHeads::TileDType __in__ heads_arg) {
    auto* ptr=reinterpret_cast<__ubuf__ uint16_t*>(__cce_get_tile_ptr(heads_arg));
    __VEC_SCOPE__ {
        const auto all=pset_b16(PAT_ALL);
        RegTensor<uint16_t> lane,group,mask,bit,lo,hi,zero;
        vci((RegTensor<int16_t>&)lane,0,INC_ORDER);
        vbr(bit,static_cast<uint16_t>(8));
        vbr(zero,static_cast<uint16_t>(0));
        vand(mask,lane,bit,all,MODE_ZEROING);
        MaskReg live;
        vcmps_eq(live,mask,static_cast<uint16_t>(0),all);
        vshrs(group,lane,static_cast<uint16_t>(4),all,MODE_ZEROING);
        vshls(group,group,static_cast<uint16_t>(3),all,MODE_ZEROING);
        vsub(lo,lane,group,all,MODE_ZEROING);
        vadds(hi,lo,static_cast<uint16_t>(64),all,MODE_ZEROING);
#pragma clang loop unroll(disable)
        for (uint16_t i=0;i<VectorW2Packets;++i) {
            auto* tail=ptr+i*(shape::W2Packet/2)+Panel::kTailOffset/2;
#pragma clang loop unroll(disable)
            for (uint16_t rev=0;rev<10;++rev) {
                const int j=9-rev;
                RegTensor<uint16_t> row,a,b;
                vlds(row,tail,j*128,NORM);
                vselr(a,row,lo); vselr(b,row,hi);
                vsel(a,a,zero,live); vsel(b,b,zero,live);
                vsts(b,tail,j*256+128,NORM_B16,all);
                vsts(a,tail,j*256,NORM_B16,all);
            }
        }
    }
}

// C0 assigns the six distinct token-zero winners to slots 0..5.
// V1 uses its acquired plan for both the head and the relay. Only
// immutable weight data may use the non-allocating drop hint.
__aicore__ inline void issue_w2_head(__gm__ int64_t* args, int owner) {
    auto* weights = ptr_of<uint8_t>(args, Weight);
    constexpr auto hint = static_cast<uint8_t>(TLoadL2Hint::NotAllocDrop);
    Commands commands;
    TASSIGN(commands, V1Plan.begin);
#pragma clang loop unroll(disable)
    for (int i = 0; i < VectorW2Packets; ++i) {
        if (i == 3) DeviceProtocol{}.reuse_dictionary();
        const auto cmd = commands.GetValue(i);
        const auto expert = static_cast<uint32_t>(Relay::expert(cmd));
        if (!(Relay::mask(cmd) & 1) || expert >= lowlat::kTargetExperts) trap();
        auto* src = weights + expert * Panel::kExpertStride + owner * Panel::kStoredBytes;
        auto* dst = reinterpret_cast<__ubuf__ uint8_t*>(
            Relay::Head.begin + i * shape::W2Packet + Panel::kScaleOffset);
        pto_copy_gm_to_ubuf_align_v2<uint8_t>(dst,src,0,1,Panel::kStoredBytes,0,0,false,hint,0,0);
    }
    CompactHeads heads; TASSIGN(heads, Relay::Head.begin);
    DeviceProtocol{}.head_loaded([&]() __aicore__ { expand_tail(heads.data()); });
}

struct HeadTransfer {
    __gm__ int64_t* args;
    stream_w2::Cut cut;
    int rows;

    template<bool Early>
    __aicore__ inline void gather() const {
        constexpr auto hint = static_cast<uint8_t>(TLoadL2Hint::NormalFirstVictim);
        const int first = Early ? 0 : cut.rows;
        const int length = Early ? cut.rows : rows - cut.rows;
        const int begin = Early ? 0 : cut.live + Relay::Gap;
        const int amount = Early ? cut.live + Relay::Gap : Relay::Pitch - begin;
        auto* x = ptr_of<uint8_t>(args, Activation) + begin * 32;
        auto* sx = ptr_of<uint8_t>(args, ActivationScale) + first * 10;
        pto_copy_gm_to_ubuf_align_v2<uint8_t>(
            reinterpret_cast<__ubuf__ uint8_t*>(Relay::Gather.begin), x,
            0, 5, amount * 32, 0, 0, false, hint, Relay::Pitch * 32, Relay::Capacity * 32);
        pto_copy_gm_to_ubuf_align_v2<uint8_t>(
            reinterpret_cast<__ubuf__ uint8_t*>(Relay::GatherScale.begin), sx,
            0, 1, length * 10, 0, 0, false, hint, 0, 0);
    }

    template<bool Early>
    __aicore__ inline void publish() const {
        const int length = Early ? cut.rows : rows - cut.rows;
        const int amount = Early ? cut.live + Relay::Gap : Relay::Pitch - cut.live - Relay::Gap;
        constexpr auto a = Early ? Relay::Early : Relay::Late;
        constexpr auto sa = Early ? Relay::EarlyScale : Relay::LateScale;
        copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ uint8_t*>(a.begin),
            reinterpret_cast<__ubuf__ uint8_t*>(Relay::Gather.begin),
            0, 5, amount, Relay::Capacity - amount, Relay::Capacity - amount);
        copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ uint8_t*>(sa.begin),
            reinterpret_cast<__ubuf__ uint8_t*>(Relay::GatherScale.begin), 0, 1, length * 10 / 32, 0, 0);
    }

    template<int Start, int Count>
    __aicore__ inline void insert() const {
        static_assert(Start + Count <= VectorW2Packets);
        using From=Tile<TileType::Vec,int8_t,Count,shape::W2Packet,BLayout::RowMajor,Count,shape::W2Packet,SLayout::NoneBox,512>;
        using To=Tile<TileType::Mat,int8_t,Count,shape::W2Packet,BLayout::RowMajor,Count,shape::W2Packet,SLayout::NoneBox,512>;
        constexpr auto src = Relay::Head.sub(Start * shape::W2Packet, Count * shape::W2Packet);
        constexpr auto dst = Relay::Ring.sub(Start * shape::W2Packet, Count * shape::W2Packet);
        From from; TASSIGN(from, src.begin);
        To to; TASSIGN(to, dst.begin);
        TINSERT(to, from, 0, 0);
    }
};

__aicore__ __attribute__((always_inline)) inline void send_activations(__gm__ int64_t* args, int count) {
    Commands cmd; TASSIGN(cmd, V1Plan.begin);
    const auto last = cmd.GetValue(count-1);
    const auto e=cmd.GetValue(ActivationSlots);
    const int slots=Relay::split(e);
    const auto first=slots==ActivationSlots ? e : cmd.GetValue(4);
    const stream_w2::Cut cut{Relay::scale_row(first),slots,Relay::value_row(first)};
    const int rows = Relay::scale_row(last) + route_plan::physical_rows(Relay::routes(last));
    DeviceProtocol{}.v1_insert(HeadTransfer{args,cut,rows}, []() __aicore__ {
        // Pair the final MTE3 read with the lane-local release.
        DeviceProtocol{}.relay_queued();
    });
}
#endif

#if defined(__DAV_CUBE__)
#include "hybrid_shared.hpp"
#include "w2_stream.hpp"
#include "hybrid_scatter_weights.hpp"

// The plan root is immutable. The first access to a live row command
// is after PlanLocal. Only the certified row-zero IDs are used earlier.
struct W13Dispatch {
    const __gm__ shape::RankSchedule* schedule;
    __gm__ uint8_t* weights;
    const __gm__ uint32_t* rows;
    bool configured;

    __aicore__ explicit inline W13Dispatch(__gm__ int64_t* args) {
        const volatile __gm__ int64_t* roots = args;
        schedule = reinterpret_cast<const __gm__ shape::RankSchedule*>(roots[shape::ScheduleArg]);
        weights = reinterpret_cast<__gm__ uint8_t*>(roots[grouped_w13::Weight]);
        rows = reinterpret_cast<const __gm__ uint32_t*>(roots[shape::PlanArg]);
        configured = roots[lowlat::moe::kW2BurstLayoutArg] == lowlat::moe::kW2BurstLayout &&
                     roots[shape::RecordArg] == shape::Record;
    }

    // Each step reuses the same 192-byte, 64-aligned table and separate
    // four-byte U. Invalidate their old scalar cache entries only after
    // C0's MTE3 publication. Packet roots and RankSchedule are immutable.
    __aicore__ inline void refresh_plan(uint64_t count) const {
        constexpr int Line = 64;
        static_assert(sizeof(shape::Plan) == 3 * Line && alignof(shape::Plan) == Line);
        dcci(reinterpret_cast<__gm__ uint32_t*>(count), cache_line_t::SINGLE_CACHE_LINE);
#pragma unroll
        for (int i = 0; i < 3; ++i)
            dcci(const_cast<__gm__ uint32_t*>(rows + i * (Line / sizeof(uint32_t))),
                 cache_line_t::SINGLE_CACHE_LINE);
    }

    // The row-zero selector has an earlier release. Its single ID is
    // read directly from GM without adding a fifth scalar cache entry.
    __aicore__ inline bool preload_prefix(int owner, const __gm__ int32_t* first_row) const {
        DeviceProtocol{}.await_selector();
        dsb(DSB_DDR);
        if (!configured) return false;
        const auto spec = shape::prefix_spec(owner);
        auto* id = reinterpret_cast<__gm__ uint32_t*>(const_cast<__gm__ int32_t*>(first_row + spec.slot));
        const uint32_t expert = __builtin_cce_ld_dev(id, 0);
        if (expert >= lowlat::kTargetExperts) return false;
        const uint32_t expert_base = expert * weight_pipeline::Expert;
        weight_pipeline::fetch_bytes(
            weights + expert_base + spec.offset0, spec.packet_bytes, 0);
        weight_pipeline::fetch_bytes(
            weights + expert_base + spec.offset1, spec.packet_bytes, 1);
        return true;
    }

    __aicore__ inline void drain_preload_abort() const {
        DeviceProtocol{}.record_acquire(0);
        DeviceProtocol{}.record_acquire(1);
        pipe_barrier(PIPE_MTE2);
    }

    __aicore__ inline void launch(__gm__ int64_t* args, int owner, int count,
                                  bool preloaded = false) const {
        if (!preloaded) {
            const auto& row = schedule->shape[count-1][owner];
            if (row.count) {
                const auto& job = row.jobs[0];
                const uint32_t offset = shape::Relay::expert(rows[job.slot])*weight_pipeline::Expert +
                    shape::panel_col(job.part) * Hidden;
                weight_pipeline::fetch_bytes(weights+offset,shape::panel_width(job.part)*shape::SlabK,0);
            }
        }
        shared_pipeline::load<true,false>(args+1,owner*N);
    }
};

#endif

template <int VecRole = 0, typename Coefficients>
__aicore__ inline uint32_t execute(__gm__ int64_t* args,int owner,int role,int count,
                                  HybridTrace& timing, const Coefficients& coeff,
                                  __gm__ BF16* output, bool preloaded = false) {
    const auto& schedule=schedule_of(args,count,owner);
    const int jobs=schedule.count;
#if defined(__DAV_CUBE__)
    const auto* rows=plan_of(args).row;
    timing.mark(lowlat::kStageHybridShared);
    const weight_pipeline::PacketSource packets(args,schedule,owner,count);
    static_assert(Hidden==shape::SlabK*shape::WeightDepth);
    if (jobs) {
        if (!preloaded) packets.fetch(1);
        packets.fetch(2);
        packets.fetch(3);
    }
    shared_pipeline::compute();
    shared_down(args,owner);
    if (jobs) {
        set_flag(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(lowlat::TargetMoeContract::Events::k7));
        wait_flag(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(lowlat::TargetMoeContract::Events::k7));
        packets.fetch(4);
    }
    DeviceProtocol{}.await_dictionary();
    scattered_w2::configure_tail();
    timing.trace.end(timing.start,lowlat::kStageT8JobsStart,timing.layer,count);
    auto panel = [&](int j, int& result_base) __aicore__ {
        const auto job=live_job(shape::Relay::mask(rows[schedule.jobs[j].slot]),schedule.jobs[j],result_base);
        weight_pipeline::cube_panel(job, j, packets);
#if DSV41_PROFILE_MODE == 1
        if (!j) timing.trace.end(timing.start,lowlat::kStageT8FirstJob,timing.layer,count);
#endif
    };
    DeviceProtocol{}.cube_jobs(jobs, panel, [&]() __aicore__ { packets.first_low(); }, [&]() __aicore__ {
        set_flag(PIPE_FIX,PIPE_M,static_cast<event_t>(lowlat::TargetMoeContract::Events::k2));
        wait_flag(PIPE_FIX,PIPE_M,static_cast<event_t>(lowlat::TargetMoeContract::Events::k2));
        timing.mark(lowlat::kStageHybridCubeW13);
    });
    const auto& panels = packets.panels;
    if(count>8) panels.copy(panels.rows[8],shape::ring_address(8));
    if(count>9) panels.copy(panels.rows[9],shape::ring_address(9));
    DeviceProtocol{}.weights_issued<6>(count);
    timing.mark(lowlat::kStageHybridSharedDone);
    timing.mark(lowlat::kStageHybridW13);
    const auto wait = timing.trace.begin();
    DeviceProtocol{}.cube_handoff();
    timing.trace.end(wait,lowlat::kStageT8PrefixReady,timing.layer,count);
    dsb(DSB_DDR);
    timing.trace.end(wait, lowlat::kStageT8Handoff, timing.layer, 3);
    timing.mark(lowlat::kStageHybridReady);
    stream_w2::deliver(args,panels,count,timing);
    // All W2 extractions are queued. The only writer below is MTE2.
    // Return the low cells only after the final row extraction.
    set_flag(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(lowlat::TargetMoeContract::Events::k6));
    wait_flag(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(lowlat::TargetMoeContract::Events::k6));
    // Return the matrix and accumulator banks before the task drain.
    set_flag(PIPE_M,PIPE_MTE1,static_cast<event_t>(lowlat::TargetMoeContract::Events::k6));
    wait_flag(PIPE_M,PIPE_MTE1,static_cast<event_t>(lowlat::TargetMoeContract::Events::k6));
    set_flag(PIPE_FIX,PIPE_M,static_cast<event_t>(lowlat::TargetMoeContract::Events::k6));
    wait_flag(PIPE_FIX,PIPE_M,static_cast<event_t>(lowlat::TargetMoeContract::Events::k6));
#if DSV41_PROFILE_MODE == 1
    set_flag(PIPE_FIX,PIPE_S,static_cast<event_t>(lowlat::TargetMoeContract::Events::k6));
    wait_flag(PIPE_FIX,PIPE_S,static_cast<event_t>(lowlat::TargetMoeContract::Events::k6));
#endif
    timing.mark(lowlat::kStageHybridW2);
#elif defined(__DAV_VEC__)
    constexpr bool allow_v0 = (VecRole != 2);
    constexpr bool allow_v1 = (VecRole != 1);
    const int vrole = VecRole ? VecRole : role;
    if constexpr (allow_v0) {
    if (vrole==1) {
        // Even an owner with no W13 job restores every compact slot.
        auto codes = [&](int j) __aicore__ { send_codes(args,schedule,j,jobs); };
        const auto direct_start=timing.trace.begin();
        stage_restore(args);
        timing.trace.end(direct_start,lowlat::kStageT8DirectRestore,timing.layer,count);
        Commands direct; TASSIGN(direct, CommandUb.begin);
        const int cut = Relay::split(direct.GetValue(ActivationSlots));
        auto project = [&](int j, int& result_base, bool more) __aicore__ {
            const auto command = direct.GetValue(schedule.jobs[j].slot);
            const unsigned mask = Relay::mask(command);
            const auto job=live_job(mask,schedule.jobs[j],result_base);
            DeviceProtocol{}.reuse_output(j);
            project_rows(args, job, mask, j, command, cut, count, more);
        };
        // All projections use the same finite OCP E4M3 mode. Code
        // expansion between them uses only integer vector operations.
        const auto saved=get_ctrl();
        set_ctrl(uint64_t{1}<<50);
        DeviceProtocol{}.vector_jobs(schedule, jobs, project, codes,
            [&](int n) __aicore__ {
                timing.trace.end(timing.start,lowlat::kStageT8PrefixJobs,timing.layer,n);
            },
            [&](int n) __aicore__ {
                timing.trace.end(timing.start,lowlat::kStageT8ActivationJobs,timing.layer,n);
            });
        set_ctrl(saved);
    }
    }
    if constexpr (allow_v1) {
    if (vrole!=1) {
#if DSV41_PROFILE_MODE == 1
        // Sample the real private row words in the original seven V1
        // lanes, including the last live command of the generation.
        const int shard = owner - 24;
        if (shard >= 0 && shard <= 6) {
            const auto start = timing.trace.begin();
            const int slot = shard == 6 ? count - 1 : shard * 8;
            Commands tile;TASSIGN(tile, V1Plan.begin);
            const auto cmd=tile.GetValue(slot);
            if ((slot >= count && cmd) || (slot < count &&
                (!Relay::mask(cmd) || Relay::routes(cmd) != route_plan::route_count(cmd) ||
                 Relay::scale_row(cmd) + route_plan::physical_rows(Relay::routes(cmd)) > shape::Rows))) trap();
            timing.trace.end(start, lowlat::kStageMoeScatterRowPlan, timing.layer, shard);
        }
#endif
        DeviceProtocol{}.v1_activations();
    }
    }
    timing.mark(lowlat::kStageHybridW13);
    const auto wait = timing.trace.begin();
    if constexpr (allow_v0) {
        if (vrole==1) {
            // MTE3 retires the ND stores before Activation. V can consume
            // W2 FIX credits independently of the global tail GM release.
            DeviceProtocol{}.v0_activations();
        }
    }
    if constexpr (allow_v1) {
        if (vrole!=1) {
            // Coefficients no longer alias the in-flight W2 DMA. Run
            // them while Cube is multiplying W13, before the insert wait.
            coeff(owner,vrole);
            timing.trace.post_wire(timing.layer,vrole);
            // Queue two independent activation windows and the six head inserts.
            send_activations(args,count);
            dsb(DSB_DDR);
        }
    }
    timing.trace.end(wait, lowlat::kStageT8Handoff, timing.layer, 3);
    // No local relay credit may escape to the next HBG invocation.
    if constexpr (allow_v1) {
        if (vrole == 2) DeviceProtocol{}.before_h1_compute();
    }
    DeviceProtocol{}.finish_vector(vrole);
    if constexpr (allow_v0) {
    if (vrole==1) {
        wait_flag(PIPE_MTE2,PIPE_S,static_cast<event_t>(lowlat::TargetMoeContract::Events::k7));
        restore_local(output,owner,count,timing);
    }
    }
#endif
    return static_cast<uint32_t>(count);
}
} // namespace expert_kernels::moe::hybrid_kernel
