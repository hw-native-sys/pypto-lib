#pragma once

constexpr int Hc80Publisher = GlobalTopology::hc80_publisher_cluster;
constexpr int Hc80ProducerLocal = GlobalTopology::hc80_producer_local_flag;
// The same AIV FFTS bit has disjoint lifetimes: H0 norm ends before
// the MoE plan, and H1 producer-ready is drained before H1 post.
constexpr int HcAsyncAivReady = t8::WirePosted;
constexpr int HcAsyncNormLocal = GlobalIntraFlags::hc_async_norm_local;
constexpr int DenseRms = GlobalIntraFlags::dense_rms;
static_assert(Hc80ProducerLocal != pto::SYNC_AIC_FLAG && Hc80ProducerLocal != pto::SYNC_AIV_FLAG);


__aicore__ inline __gm__ TargetHc80Ring& hc80_ring(const __gm__ TargetOneHop& packet, unsigned rank)
{
    return *addr<TargetHc80Ring>(packet.ring[rank]);
}

__aicore__ inline uint64_t hc80_read(__gm__ TargetHc80Tag& tag)
{
    return __builtin_cce_ld_dev(&tag.seq, 0);
}

__aicore__ inline void hc80_write(__gm__ TargetHc80Tag& tag, uint64_t seq)
{
    __builtin_cce_st_dev(seq, &tag.seq, 0);
    dsb(DSB_DDR);
}

__aicore__ __attribute__((noinline)) bool hc80_wait(__gm__ TargetHc80Tag& tag,
    __gm__ TargetHc80Tag& fault, uint64_t seq)
{
    const uint64_t step = seq & ~uint64_t{GlobalRingContract::hc80_generation_mask};
    for (unsigned attempt = 0; attempt < GlobalRingContract::wait_attempts; ++attempt) {
        if (hc80_read(tag) >= seq) return true;
        if (!(attempt & 127u) && hc80_read(fault) >= step) return false;
    }
    return false;
}

#ifdef __DAV_VEC__
#include "target_row640.hpp"
static_assert(Hc80Publisher * kAivPerCluster + 1 == kTpWorldSize - 1);

// Ordinary H0 and the externally seeded standalone H1 each have seven
// single-peer witnesses on V1 C13..19. C3 V1 covers the local publisher.
// A witness contributes to the other set before starting any polling.
__aicore__ inline void observe_sets(const __gm__ TargetOneHop& p,
    __gm__ TargetOneHopWindow& local,int lane,uint32_t epoch,uint32_t base,int layer,bool ffn)
{
    namespace feed=h1_feed;
    const int cluster=lane/2;
    const bool publisher=lane==2*Hc80Publisher+1;
    const int origin=publisher ? 0 : ((lane&1) && cluster>=13 && cluster<=19 ? cluster-12 : -1);
    feed::subscribe<feed::FullRead,feed::FullOther>(origin);
    if (publisher) {
        if (!ffn) wait_intra_block(PIPE_S,Hc80ProducerLocal);
    } else {
        if (ffn) wait_flag_dev(PIPE_MTE3,HcAsyncAivReady);
        else wait_intra_block(PIPE_MTE3,Hc80ProducerLocal);
        if (origin>0) {
            auto& peer=hc80_ring(p,p.rank^origin);
            feed::witness(&peer.ready.seq,peer,hc80_ring(p,p.rank),local,
                          target_hc80_seq(base,layer,ffn),epoch);
        }
    }
    if (origin>=0) feed::vote(origin>=4 ? feed::FullOther : feed::FullRead);
}

__aicore__ inline void publish_w2(const __gm__ TargetOneHop& packet, __gm__ TargetOneHopWindow& local,
    uint32_t base, uint32_t epoch, int layer, int lane, TargetTrace& trace, uint64_t start)
{
    if (lane == Hc80Publisher * kAivPerCluster + 1) {
        const auto publish = trace.begin();
        wait_flag_dev(PIPE_S, HcAsyncAivReady);
        auto& own = hc80_ring(packet, packet.rank);
        const auto seq = target_hc80_seq(base, layer, true);
        if (failed(local, epoch)) h1_feed::poison(local,own,seq,epoch);
        else hc80_write(own.ready, seq);
        trace.end(publish, kStageHcRsPublish, layer, true);
    }
    trace.end(start, kStageHcAsyncEvent, layer, 2);
}

__aicore__ inline void release_h0_input(int lane, int layer, TargetTrace& trace, bool ok)
{
    const auto start = trace.begin();
    // Queue completion directly behind this lane's norm stores. Cube
    // still acquires the full row before Shared. On failure there was
    // no early Gate publication and all 32 consume this #6. Independent
    // V and MTE2 work can now form X4 while #10 is pending on MTE3.
    // #94/0 records enqueue; #132 records the downstream dictionary drain.
    wait_flag_dev(PIPE_MTE3, HcAsyncAivReady);
    if (!(lane&1) && (!ok || !route_c::gate_owner(lane/2)))
        set_intra_block(PIPE_MTE3, HcAsyncNormLocal);
    trace.end(start, kStageHcAsyncEvent, layer, 0);
}
#endif
