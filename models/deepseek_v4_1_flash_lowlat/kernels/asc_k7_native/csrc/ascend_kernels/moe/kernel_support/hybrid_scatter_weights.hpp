// Copyright (c) PyPTO Contributors.
// Static K64 blocks contain adjacent Gate and Up columns. DMA grouping is
// independent of the original accumulation step selected by the plan.
#pragma once
#include <dsv41_k7/moe_draft_local_contract.hpp>
namespace weight_pipeline {
// Each DMA contains a contiguous K slab followed by its scale groups.
// Maintain one address and one MTE2 credit per physical slab.
constexpr int Record=shape::Record;
constexpr int Expert=288*Hidden*17/16;
static_assert(Record%512==0 && shape::WeightDepth==5);

template<int Bytes>
__aicore__ inline void fetch_bytes(__gm__ uint8_t* source,int bytes,int index) {
    using Mat=Tile<TileType::Mat,uint8_t,1,Bytes,BLayout::RowMajor,1,DYNAMIC,SLayout::NoneBox,512>;
    using GM=GlobalTensor<uint8_t,Shape<1,1,1,1,DYNAMIC>,pto::Stride<1,1,1,1,1>,Layout::ND>;
    Mat buffer(bytes); TASSIGN(buffer,shape::WeightL1+index*Record);
    GM gm(source,GM::Shape(bytes));
    TLOAD<TLoadL2Hint::NotAllocDrop>(buffer,gm);
    set_flag(PIPE_MTE2,PIPE_MTE1,static_cast<event_t>(index));
}

struct PacketSource {
    __gm__ uint8_t* weights;
    const __gm__ int32_t* ids;
    const __gm__ shape::OwnerSchedule& schedule;

    __aicore__ PacketSource(__gm__ int64_t* args,const __gm__ shape::OwnerSchedule& source)
        : weights(ptr_of<uint8_t>(args,grouped_w13::Weight)),
          ids(ptr_of<int32_t>(args,ExpertIndex)), schedule(source) {}

    __aicore__ inline void fetch(int ordinal,int index) const {
        // Packet metadata is in units of the original value plane.
        // Two E8M0 bytes follow every 32 value bytes in aggregate.
        const auto& packet=schedule.packets[ordinal];
        const uint32_t offset=static_cast<uint32_t>(ids[packet.slot])*Expert+packet.offset/16*17;
        fetch_bytes<Record>(weights+offset,packet.bytes32*34,index);
    }
};

__aicore__ inline void refill(int packet,const PacketSource& packets,int index) {
    const int next=packet+shape::WeightDepth;
    // Never call into the W2 driver from the K loop. A terminal slab
    // is retained until the common last MTE1 extraction below the loop.
    if (next>=packets.schedule.packet_count) return;
    const auto credit=static_cast<event_t>(index);
    set_flag(PIPE_MTE1,PIPE_MTE2,credit);
    wait_flag(PIPE_MTE1,PIPE_MTE2,credit);
    packets.fetch(next,index);
}

template<int N> using Acc=TileAccCompact<float,48,N,DYNAMIC>;

template<int Width,int Step,int Part>
__aicore__ inline void step(int i,
    int first,int packet_begin,const PacketSource& packets,
    Acc<2*Width>& gate) {
    constexpr int Steps=(Hidden+Step-1)/Step;
    constexpr int PayloadK=shape::packet_k(Width,Step), Group=PayloadK/Step;
    constexpr int G=Hidden/32;
    const int packet=packet_begin+i/Group, phase=i%Group, k=i*Step;
    const int bank=i%2, index=packet%shape::WeightDepth;
    const auto slab_ready=static_cast<event_t>(index);
    const auto a_free=static_cast<event_t>(2+bank);
    if (!phase) wait_flag(PIPE_MTE2,PIPE_MTE1,slab_ready);
    if (i>=2) wait_flag(PIPE_M,PIPE_MTE1,a_free);
    using MatA=Tile<TileType::Mat,F4,48,Hidden,BLayout::ColMajor,48,Hidden,SLayout::RowMajor,512>;
    using MatAS=Tile<TileType::Mat,E8,48,G,BLayout::RowMajor,48,G,SLayout::RowMajor,32>;
    using MatB=Tile<TileType::Mat,F4,PayloadK,2*Width,BLayout::RowMajor,PayloadK,2*Width,SLayout::ColMajor,512>;
    MatA ma; TASSIGN(ma,0);
    MatAS msa; TASSIGN(msa,48*Hidden/2);
    MatB mb; TASSIGN(mb,shape::WeightL1+index*Record);
    TileLeftCompact<F4,48,Part,DYNAMIC> a(gate.GetValidRow()); TASSIGN(a,bank*32768);
    TileLeftScaleCompact<E8,48,Part/32,DYNAMIC> sa(gate.GetValidRow()); TASSIGN(sa,GetScaleAddr(a.data()));
    TEXTRACT(a,ma,first,k);
    TEXTRACT(sa,msa,first,k/32);

    static_assert(Width*Step<=32768 && Group==2);
    static_assert(Step==Part && Hidden%Step==0);
    using MatBoth=Tile<TileType::Mat,E8,Step/32,2*Width,BLayout::ColMajor,Step/32,2*Width,SLayout::ColMajor,32>;
    MatBoth scales;
    static_assert(Hidden%PayloadK==0);
    constexpr int payload=PayloadK;
    TASSIGN(scales,shape::WeightL1+index*Record+payload*Width+phase*(Step*Width/16));
    TileRight<F4,Part,2*Width> values; TASSIGN(values,bank*32768);
    TileRightScale<E8,Part/32,2*Width> exponents;
    TASSIGN(exponents,GetScaleAddr(values.data()));
    TEXTRACT(values,mb,phase*Step,0);
    TEXTRACT(exponents,scales,0,0);
    set_flag(PIPE_MTE1,PIPE_M,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k0));
    if (phase+1==Group || i+1==Steps) refill(packet,packets,index);
    wait_flag(PIPE_MTE1,PIPE_M,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k0));
    if (i) TMATMUL_MX(gate,gate,a,sa,values,exponents);
    else TMATMUL_MX(gate,a,sa,values,exponents);
    if (i+2<Steps) set_flag(PIPE_M,PIPE_MTE1,a_free);
}

template<int Width,int Step>
__aicore__ inline void multiply(__gm__ int64_t* args,const shape::Job& job,int j,const PacketSource& packets,
    Acc<2*Width>& gate) {
    constexpr int Full=Hidden/Step;
    static_assert(Hidden%Step==0 && Full%2==0);
    const int first=job.first_row, packet_begin=job.packet_begin;
#pragma clang loop unroll_count(2)
    for (int i=0;i<Full;++i)
        step<Width,Step,Step>(i,first,packet_begin,packets,gate);
}
} // namespace weight_pipeline
