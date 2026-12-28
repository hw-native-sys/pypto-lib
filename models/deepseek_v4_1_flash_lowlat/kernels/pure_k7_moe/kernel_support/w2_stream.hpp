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
// The seven L1 pair slots and the two L0 banks have separate lifetimes.
// A pair can be refilled as soon as its second MTE1 read has retired.
// Neither M nor FIX depends on the refill address or a later weight.
namespace stream_w2 {
namespace flow=dsv41_k7::runtime::t8;
constexpr int Pairs=7, Depth=2*Pairs;
static_assert(Depth*shape::W2Packet<=down::BatchA && down::BatchScale+shape::Rows*10<=512*1024);
static_assert(ActivationSlots==8 && shape::GroupSlots==4);
using Command=uint32_t;

// V0 stores five native K64 planes of NZ values and contiguous M16
// scale blocks. Both cohorts retain the original fixed L1 offsets.
__aicore__ inline void load_planes(__gm__ int64_t* args,int rows,int first) {
    constexpr int pitch=shape::Rows*32;
    constexpr auto hint=static_cast<uint8_t>(TLoadL2Hint::NormalFirstVictim);
    auto* x=ptr_of<uint8_t>(args,Activation)+first*32;
    auto* sx=ptr_of<uint8_t>(args,ActivationScale)+first*10;
    pto_copy_gm_to_cbuf_align_v2<uint8_t>(
        reinterpret_cast<__cbuf__ uint8_t*>(down::BatchA+first*32),x,
        0,5,rows*32,0,0,false,hint,pitch,pitch);
    pto_copy_gm_to_cbuf_align_v2<uint8_t>(
        reinterpret_cast<__cbuf__ uint8_t*>(down::BatchScale+first*10),sx,
        0,1,rows*10,0,0,false,hint,0,0);
}

struct Panels {
    static constexpr int Bytes = dsv41_k7::moe::kW2BurstPanelPayloadBytes;
    __gm__ uint8_t* base;
    __gm__ uint8_t* scales;
    const __gm__ int32_t* ids;
    __aicore__ inline Panels(__gm__ int64_t* args,int owner):
        base(ptr_of<uint8_t>(args,Weight)+owner*Bytes),
        scales(ptr_of<uint8_t>(args,WeightScale)+owner*(Bytes/16)),
        ids(ptr_of<int32_t>(args,ExpertIndex)) {}

    __aicore__ inline void copy(int expert,int address) const {
        constexpr auto hint=static_cast<uint8_t>(TLoadL2Hint::NotAllocDrop);
        auto* dst=reinterpret_cast<__cbuf__ uint8_t*>(static_cast<uintptr_t>(address));
        const unsigned offset = expert * shape::Owners * Bytes;
        pto_copy_gm_to_cbuf_align_v2<uint8_t>(dst, base + offset, 0, 1, Bytes, 0, 0, false, hint, 0, 0);
        pto_copy_gm_to_cbuf_align_v2<uint8_t>(dst + Bytes, scales + offset / 16, 0, 1, Bytes / 16,
                                             0, 0, false, hint, 0, 0);
    }

    template<int First>
    __aicore__ inline void admit(int count) const {
        if(count>=First+4) {
#pragma unroll
            for(int i=0;i<4;++i) copy(ids[First+i],shape::w2_address(First+i));
        } else {
            for(int i=First;i<count;++i) copy(ids[i],shape::w2_address(i));
        }
    }
};

template<event_t Event>
__aicore__ inline int append(Command command,int slot,int count,int address,int routed) {
    using namespace down;
    constexpr int l0=(Event==dsv41_k7::TargetMoeContract::Events::k0 ? 0 : 32768);
    const unsigned n=(command>>8)&255u;
    if(n-1>=Tokens || routed+n>shape::Slots) trap();
    const unsigned live=Components*n;
    const unsigned m=(live+15u)&~15u;
    const unsigned row=command>>16;
    BA input(W2BatchRows); TASSIGN(input,BatchA);
    BSA scale(W2BatchRows); TASSIGN(scale,BatchScale);
    MB rhs; TASSIGN(rhs,address);
    MSB srhs; TASSIGN(srhs,address+SB);
    TileLeftCompact<F4,MaxRows,K,DYNAMIC> a(m); TASSIGN(a,l0);
    TileLeftScaleCompact<E8,MaxRows,K/32,DYNAMIC> sa(m); TASSIGN(sa,GetScaleAddr(a.data()));
    TileRight<F4,K,N> b; TASSIGN(b,l0);
    TileRightScale<E8,K/32,N> sb; TASSIGN(sb,GetScaleAddr(b.data()));
    using Acc=TileAccCompact<float,MaxRows,N,DYNAMIC>;
    using Result=Tile<TileType::Vec,float,MaxRows,N,BLayout::RowMajor,DYNAMIC,N,SLayout::NoneBox,512>;
    Acc acc(m); TASSIGN(acc,l0);
    Result dst(live); TASSIGN(dst,shape::result_address(slot,routed));
    if(slot>=2) wait_flag(PIPE_M,PIPE_MTE1,Event);
    TEXTRACT(a,input,row,0);
    TEXTRACT(sa,scale,row,0);
    TEXTRACT(b,rhs,0,0);
    TEXTRACT(sb,srhs,0,0);
    set_flag(PIPE_MTE1,PIPE_M,Event);
    wait_flag(PIPE_MTE1,PIPE_M,Event);
    if(slot>=2) wait_flag(PIPE_FIX,PIPE_M,Event);
    TMATMUL_MX(acc,a,sa,b,sb);
    if(slot+2<count) set_flag(PIPE_M,PIPE_MTE1,Event);
    set_flag(PIPE_M,PIPE_FIX,Event);
    wait_flag(PIPE_M,PIPE_FIX,Event);
    TEXTRACT<Result,Acc,AccToVecMode::SingleModeVec0>(dst,acc,0,0);
    if(slot+2<count) set_flag(PIPE_FIX,PIPE_M,Event);
    return routed+n;
}

// Internal linkage keeps this Cube body out of the shared section
// placed before V1 in the mixed image. Check both final images.
__aicore__ __attribute__((noinline)) static void deliver(
    __gm__ int64_t* args,const Panels& panels,int count,HybridTrace& timing) {
    const auto* commands = ptr_of<uint32_t>(args, RouteMask);
    // Zero masks after U carry the final padded height, including U=6,7.
    const int first = commands[ActivationSlots] >> 16;
    load_planes(args,first,0);
    set_flag(PIPE_MTE2,PIPE_MTE1,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k6));
    wait_flag(PIPE_MTE2,PIPE_MTE1,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k6));
    panels.admit<10>(count);
    wait_intra_block(PIPE_MTE1,flow::InsertLocal+16);
    timing.mark(dsv41_k7::kStageHybridW2Inputs);
    // Fewer than six full refill pairs leave too little work to hide
    // the second activation DMA. Give it priority on short streams.
    // Long streams keep the first two weight refills ahead of it.
    const int release = count < Depth+12 ? 0 : 4;
    int routed=0, pair=0;
#pragma clang loop unroll(disable)
    for (int j=0;j<count;j+=2) {
        if(j==2) wait_intra_block(PIPE_MTE1,flow::InsertRest+16);
        if(j==ActivationSlots) wait_flag(PIPE_MTE2,PIPE_MTE1,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k7));
        const auto credit=static_cast<event_t>(pair);
        if(j>=Depth) wait_flag(PIPE_MTE2,PIPE_MTE1,credit);
        const int address=shape::w2_address(pair*2);
        const auto lo = commands[j], hi = commands[j+1];
        routed=append<static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k0)>(lo,j,count,address,routed);
        if(j+1<count) routed=append<static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k1)>(hi,j+1,count,address+shape::W2Packet,routed);
        if((j&2) || j+2>=count) set_intra_block(PIPE_FIX, restore_ticket(j));
        if (j==release) {
            const auto start=timing.trace.begin();
            wait_intra_block(PIPE_MTE2,flow::ActivationLocal);
            if(count>ActivationSlots){
                load_planes(args,(commands[shape::Slots] >> 16) - first,first);
                set_flag(PIPE_MTE2,PIPE_MTE1,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k7));
            }
            timing.trace.end(start,dsv41_k7::kStageT8TailReady,timing.layer,count);
        }
        if(j+Depth<count){
            set_flag(PIPE_MTE1,PIPE_MTE2,credit);
            wait_flag(PIPE_MTE1,PIPE_MTE2,credit);
            panels.copy(panels.ids[j+Depth],address);
            if(j+Depth+1<count) panels.copy(panels.ids[j+Depth+1],address+shape::W2Packet);
            set_flag(PIPE_MTE2,PIPE_MTE1,credit);
        }
        if(++pair==Pairs) pair=0;
    }
    if(routed!=shape::Slots)trap();
    timing.trace.end(timing.start,dsv41_k7::kStageW2Append,timing.layer,routed);
}
} // namespace stream_w2
