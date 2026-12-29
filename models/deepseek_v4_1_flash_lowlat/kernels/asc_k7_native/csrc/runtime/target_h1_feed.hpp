// Copyright (c) PyPTO Contributors.
#pragma once
#include "target_stage_bindings.hpp"
#include "target_dispatch.hpp"

#ifdef __CCE_AICORE__
namespace dsv41_k7::runtime::h1_feed {
struct LocalConfig {
    static constexpr int Origins=8, Half=4, Lanes=64;
    static constexpr int FullLow=4, FullHigh=3;
    static constexpr int FrontLow=1, FrontHigh=0, Wire=2;
    // Gate BF16 and DenseRms drain #3/#0 on the previous generation.
    // The next BF16 and RMS stores cannot vote before their own reads.
    static_assert(((1<<FullLow)|(1<<FullHigh)|(1<<FrontLow)|(1<<FrontHigh)|(1<<Wire))==31);
    static_assert(FullLow<GlobalFftsMap::plan && FullHigh<GlobalFftsMap::plan);
    static_assert(Origins==kTpWorldSize && 2*Half==Origins && Lanes==kNumClusters*kAivPerCluster);
    static_assert(sizeof(TargetOneHopWindow::read_done)==Lanes*128);
};

// Each lane checks a separate existing line. There are no status stores
// on success. On error, replicate the same epoch before releasing the
// affected set. The original failure word remains authoritative on exit.
__aicore__ __attribute__((noinline)) inline void poison(__gm__ TargetOneHopWindow& local,
        __gm__ TargetHc80Ring& own,uint64_t seq,uint32_t epoch) {
    __builtin_cce_st_dev(epoch,&local.failure.epoch,0);
    __builtin_cce_st_dev(seq,&own.fault.seq,0);
#pragma clang loop unroll(disable)
    for (int i=0;i<LocalConfig::Lanes;++i)
        __builtin_cce_st_dev(epoch,&local.read_done[i].epoch,0);
    dsb(DSB_DDR);
}
__aicore__ inline bool valid(__gm__ TargetOneHopWindow& local,int lane,uint32_t epoch) {
    return __builtin_cce_ld_dev(&local.read_done[lane].epoch,0)!=epoch;
}

#ifdef __DAV_VEC__
// Per stripe, V1 streams tokens 0..2 and handles token 3 on the final
// window. V0 handles tokens 4..7. Only V1 observers poll remote tags.
constexpr int FirstRows=3, N=640;
constexpr int Remote=256;
// H0 owns the same row and column as the H1 reader. Keep the four
// FP32 streams above the double-buffered W13 scale output through W2.
// The 950DT launch reserves the top 8 KiB. The 256 KiB physical
// address limit from PTO is not an allocation budget for this kernel.
constexpr int Residual=236*1024;
constexpr int Gain=Residual+4*N*4, Post=Gain+N*2, Mix=Post+128, Pre=Mix+128;
constexpr int ParamsReady=8, RmsOther=9;
constexpr int End=Pre+128;
static_assert(Gain==246*1024 && End<=kAivUbUsableBytes);
static_assert(kAivUbUsableBytes<=PTO_UBUF_SIZE_BYTES && Residual%512==0);
static_assert(ParamsReady>GlobalFftsMap::dictionary && RmsOther<GlobalFftsMap::wire_posted);
static_assert(ParamsReady!=RmsOther);
constexpr int PrefixRead=LocalConfig::FrontLow, PrefixOther=LocalConfig::FrontHigh;
constexpr int FullRead=LocalConfig::FullLow, FullOther=LocalConfig::FullHigh;
constexpr int PrefixWire=LocalConfig::Wire;
constexpr int Publisher=GlobalTopology::hc80_publisher_cluster;
constexpr int FrontPublisher=16;
static_assert(kStepRows==8 && kNumClusters==4*kTpWorldSize && Publisher==3);
static_assert((FrontPublisher&3)==0 && FrontPublisher<kNumClusters);
static_assert(PrefixRead!=PrefixWire && PrefixRead!=FullRead && PrefixWire!=FullRead);
static_assert(FullRead<GlobalFftsMap::plan && kHiddenSize==8*N);

__aicore__ inline void vote(int id) { ffts_cross_core_sync(PIPE_MTE3,pto::getFFTSMsg(0,id)); }
template<int Low,int High>
__aicore__ inline bool admit(__gm__ TargetOneHopWindow& local,int lane,uint32_t epoch,bool high) {
    if (high) wait_flag_dev(PIPE_S,High);
    else wait_flag_dev(PIPE_S,Low);
    dsb(DSB_DDR);
    return valid(local,lane,epoch);
}

template<int Low,int High>
__aicore__ inline void subscribe(int origin) {
    // Negative origin means there is no outstanding peer proof.
    if (origin<4) vote(High);
    if (origin<0 || origin>=4) vote(Low);
}

__aicore__ inline int row(int cluster,bool v1) { return (cluster&3)+(v1 ? 0 : 4); }
__aicore__ inline const __gm__ TargetOneHop& packet(uint64_t address) {
    return *reinterpret_cast<const __gm__ TargetOneHop*>(address);
}

__aicore__ inline int logical(int lane) {
    return (lane & ~7)+row(lane/2,lane&1);
}

// Only the eight coefficient producers are late voters. This is an MTE2
// dependency on immutable gain and local coefficients, independent of W2.
__aicore__ inline void parameters(uint64_t address,int cluster,bool v1,int layer,TargetTrace& trace) {
    const auto start=trace.begin();
    const auto& p=packet(address);
    const int col=(cluster/4)*N,token=row(cluster,v1);
    constexpr auto hint=static_cast<uint8_t>(pto::TLoadL2Hint::NormalFirstVictim);
    vote(ParamsReady);
    if (p.carry_z)
        pto_copy_gm_to_ubuf_align_v2(reinterpret_cast<__ubuf__ uint16_t*>(Gain),
            reinterpret_cast<__gm__ uint16_t*>(p.rms.gain)+col,0,1,N*2,0,0,false,hint,0,0);
    wait_flag_dev(PIPE_MTE2,ParamsReady);
    pto_copy_gm_to_ubuf_align_v2(reinterpret_cast<__ubuf__ float*>(Post),
        reinterpret_cast<__gm__ float*>(p.post)+4*token,0,1,16,0,0,false,hint,0,0);
    pto_copy_gm_to_ubuf_align_v2(reinterpret_cast<__ubuf__ float*>(Mix),
        reinterpret_cast<__gm__ float*>(p.mix)+16*token,0,1,64,0,0,false,hint,0,0);
    pto_copy_gm_to_ubuf_align_v2(reinterpret_cast<__ubuf__ float*>(Pre),
        reinterpret_cast<__gm__ float*>(p.pre)+4*token,0,1,16,0,0,false,hint,0,0);
    trace.end(start,kStageH1PrivateInput,layer,token);
}

__aicore__ inline __gm__ TargetHc80Ring& ring(const __gm__ TargetOneHop& p,int peer) {
    return *reinterpret_cast<__gm__ TargetHc80Ring*>(p.ring[peer]);
}
__aicore__ __attribute__((noinline)) inline bool observe(__gm__ uint64_t* ready,
                                                         __gm__ uint64_t* fault,uint64_t seq) {
    for (uint32_t i=GlobalRingContract::wait_attempts;i;--i) {
        if (__builtin_cce_ld_dev(ready,0)>=seq) return true;
        if (!(i&127) && __builtin_cce_ld_dev(fault,0)>=(seq&~uint64_t{255})) break;
    }
    return false;
}

__aicore__ inline void witness(__gm__ uint64_t* p,__gm__ TargetHc80Ring& src,
    __gm__ TargetHc80Ring& own,__gm__ TargetOneHopWindow& local,uint64_t seq,uint32_t epoch) {
    if (!observe(p,&src.fault.seq,seq)) poison(local,own,seq,epoch);
    dsb(DSB_DDR);
}

// Direct ring-to-UB, with no permutation table or staging tile. The
// first source in each set identifies all four XOR sources unambiguously.
__aicore__ inline void pull_four(const __gm__ TargetOneHop& p,uint64_t offset,
        int first,int slot,int layer,bool ffn,TargetTrace& trace) {
    const auto start=trace.begin();
    constexpr auto hint=static_cast<uint8_t>(pto::TLoadL2Hint::NotAllocKeep);
#pragma clang loop unroll(disable)
    for (unsigned i=0;i<4;++i) {
        auto* src=reinterpret_cast<__gm__ uint16_t*>(p.ring[first^i]+offset);
        auto* dst=reinterpret_cast<__ubuf__ uint16_t*>(Remote+(slot+i)*2*N);
        pto_copy_gm_to_ubuf_align_v2(dst,src,0,1,2*N,0,0,false,hint,0,0);
    }
    trace.end(start,slot ? kStageHcOtherSet : kStageHcFirstSet,layer,(ffn<<7)|first);
}

__aicore__ __attribute__((noinline)) inline void receive(uint64_t address,int layer,
    int cluster,uint32_t epoch,TargetTrace& trace) {
    const auto start=trace.begin();
    const auto& p=packet(address);
    const int rank=p.rank;
    auto& own=ring(p,rank);
    auto& local=*reinterpret_cast<__gm__ TargetOneHopWindow*>(p.peers[rank]);
    const auto seq=target_hc80_seq(trace.hc_base,layer,true);
    const int stripe=cluster/4, token=cluster&3;
    const int origin=token==FirstRows ? stripe :
        (cluster==FrontPublisher ? 0 : (token==1 && stripe<7 ? stripe+1 : -1));
    subscribe<FullRead,FullOther>(origin);
    trace.front_loaded=false;
    if (token==FirstRows) {
        // The final witnesses need no prefix reads. C3 alone holds its
        // local-source vote for the WirePosted proof in publish_w2.
        vote(PrefixRead);
        vote(PrefixOther);
        if (cluster!=Publisher) {
            auto& src=ring(p,rank^stripe);
            witness(&src.ready.seq,src,own,local,seq,epoch);
            vote(stripe>=4 ? FullOther : FullRead);
        }
        wait_flag_dev(PIPE_MTE3,PrefixWire);
        wait_flag_dev(PIPE_MTE3,PrefixRead);
        wait_flag_dev(PIPE_MTE3,PrefixOther);
        return;
    }
    subscribe<PrefixRead,PrefixOther>(origin);
    if (cluster==FrontPublisher) {
        wait_flag_dev(PIPE_S,PrefixWire);
        dsb(DSB_DDR);
        if (__builtin_cce_ld_dev(&local.failure.epoch,0)==epoch) poison(local,own,seq,epoch);
        else __builtin_cce_st_dev(seq,&own.done.front,0);
        dsb(DSB_DDR);
        trace.end(start,kStageH1FrontPublish,layer);
    } else {
        wait_flag_dev(PIPE_MTE3,PrefixWire);
        if (origin>0) {
            auto& src=ring(p,rank^origin);
            witness(&src.done.front,src,own,local,seq,epoch);
        }
    }
    if (origin>=0) {
        vote(origin>=4 ? PrefixOther : PrefixRead);
        vote(origin>=4 ? FullOther : FullRead);
    }
    const int lane=2*cluster+1;
    const bool high=cluster>=16;
    const int peer=rank^(high ? 4 : 0);
    const auto offset=target_hc80_wire(0,trace.hc_base,layer,true)+2*(token*kHiddenSize+stripe*N);
    const auto pull=trace.begin();
    const bool first=admit<PrefixRead,PrefixOther>(local,lane,epoch,high);
    if (first) pull_four(p,offset,peer,0,layer,true,trace);
    const bool other=admit<PrefixRead,PrefixOther>(local,lane,epoch,!high);
    if (other) pull_four(p,offset,peer^4,4,layer,true,trace);
    trace.front_loaded=first && other;
    trace.end(pull,kStageH1FrontRead,layer,token);
}
#endif
} // namespace dsv41_k7::runtime::h1_feed
#endif
