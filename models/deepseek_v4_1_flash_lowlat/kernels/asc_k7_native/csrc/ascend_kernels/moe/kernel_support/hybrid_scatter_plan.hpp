// Copyright (c) PyPTO Contributors.
#pragma once
#include <dsv41_k7/moe_draft_local_contract.hpp>

// Immutable packet placement stays in RankSchedule. Each consumer resolves
// its own live row window and private result offset from the compact mask.
__aicore__ inline shape::Job live_job(
    uint32_t mask,const __gm__ shape::Job& source,int& result_base)
{
    if (!mask || mask>255u) trap();
    const int first=(__builtin_ctz(mask)*Components/16)*16;
    const int end=((32-__builtin_clz(mask))*Components+15)/16*16;
    const shape::Job job{source.slot,source.col,source.width,source.step,
                         first,end-first,source.packet_begin,result_base};
    result_base+=2*job.m*job.width*sizeof(float);
    return job;
}

#if defined(__DAV_VEC__)
template<typename T,int Words>
using PlanTile = Tile<TileType::Vec,T,1,Words>;
template<typename T,int Words>
using PlanGm = GlobalTensor<T,Shape<1,1,1,1,Words>,pto::Stride<Words,Words,Words,Words,1>,Layout::ND>;

using Masks = PlanTile<int32_t,64>;

__aicore__ inline void publish_words()
{
    PtoSetWaitFlag<PIPE_MTE3,PIPE_S>();
    dsb(DSB_DDR);
}

// Each selected expert has a disjoint 64 B record and a sole writer.
__aicore__ __attribute__((noinline)) inline void publish_restore_row(__gm__ int64_t* args,int slot)
{
    auto& plan=*reinterpret_cast<__gm__ shape::Plan*>(args[shape::PlanArg]);
    auto* masks=reinterpret_cast<__gm__ uint32_t*>(ptr_of<int32_t>(args,RouteMask));
    const auto mask=__builtin_cce_ld_dev(masks+slot,0)&255u;
    PlanTile<float,8> coeff;
    PlanTile<float,16> restore;
    // The next expert must not reuse an in-flight MTE3 source.
    const int bank = slot / shape::Owners;
    TASSIGN(coeff,1024 + 128*bank);
    TASSIGN(restore,1088 + 128*bank);
    PlanGm<float,8> source(ptr_of<float>(args,RouteWeights)+slot*16);
    TLOAD(coeff,source);
    PtoSetWaitFlag<PIPE_MTE2,PIPE_S>();
    // Keep the eight existing coefficients indexed by token. A single
    // mask replaces eight float-to-int row descriptors and the sentinel.
    restore.SetValue(0,static_cast<float>(mask));
#pragma unroll
    for (int token=0;token<Tokens;++token)
        restore.SetValue(8+token,coeff.GetValue(token));
#pragma unroll
    for (int i=1;i<8;++i) restore.SetValue(i,0.0f);
    PtoSetWaitFlag<PIPE_S,PIPE_MTE3>();
    PlanGm<float,16> output(&plan.restore[slot][0]);
    TSTORE(output,restore);
}

constexpr int PrefixWidth=8;
constexpr int PrefixShards=shape::Slots/PrefixWidth;
constexpr int FirstPrefixCluster=24;
static_assert(FirstPrefixCluster+PrefixShards<shape::Owners);
using PrefixTile=PlanTile<int32_t,PrefixWidth>;
// The private FIX results end below 176128 B, and W13 ND output ends
// below 230 KiB. This local array dies before the W2 restore phase.
constexpr int JobRowsUb=232*1024;
constexpr int DirectMasksUb=195*1024;
static_assert(DirectMasksUb+512<=grouped_w13::Reduced);
static_assert(JobRowsUb+PrefixWidth*sizeof(int32_t)<=PTO_UBUF_SIZE_BYTES);

template<bool ByJob>
__tf__ __aicore__ inline void vector_row_prefix(
    Masks::TileDType __in__ source_arg, PrefixTile::TileDType __out__ rows_arg,
    uint16_t first, uint16_t active,
    uint64_t job_slots)
{
    auto* source=reinterpret_cast<__ubuf__ uint32_t*>(__cce_get_tile_ptr(source_arg));
    auto* rows=reinterpret_cast<__ubuf__ uint32_t*>(__cce_get_tile_ptr(rows_arg));
    __VEC_SCOPE__ {
        const auto full=pset_b32(PAT_ALL);
        const auto one=pset_b32(PAT_VL1);
        const auto group=pset_b32(PAT_VL8);
        RegTensor<uint32_t> mask, limit, tmp, m1, m2, m4, padded, index;
        vbr(limit,255u);
        vbr(m1,0x55u);
        vbr(m2,0x33u);
        vbr(m4,0x0fu);
        vlds(mask,source,0,NORM);
        vand(mask,mask,limit,full,MODE_ZEROING);
        vshrs(tmp,mask,1u,full,MODE_ZEROING);
        vand(tmp,tmp,m1,full,MODE_ZEROING);
        vsub(mask,mask,tmp,full,MODE_ZEROING);
        vshrs(tmp,mask,2u,full,MODE_ZEROING);
        vand(tmp,tmp,m2,full,MODE_ZEROING);
        vand(mask,mask,m2,full,MODE_ZEROING);
        vadd(mask,mask,tmp,full,MODE_ZEROING);
        vshrs(tmp,mask,4u,full,MODE_ZEROING);
        vadd(mask,mask,tmp,full,MODE_ZEROING);
        vand(mask,mask,m4,full,MODE_ZEROING);
        // Round up 6 expanded rows per route to a multiple of 16.
        vmuls(padded,mask,6u,full,MODE_ZEROING);
        vadds(padded,padded,15u,full,MODE_ZEROING);
        vshrs(padded,padded,4u,full,MODE_ZEROING);
        vshls(padded,padded,4u,full,MODE_ZEROING);
        vci((RegTensor<int32_t>&)index,0,INC_ORDER);
        uint32_t live_width=active;
        const auto live=plt_b32(live_width,POST_UPDATE);
        if (first==shape::Slots) {
            RegTensor<uint32_t> sum;
            vcadd(sum,padded,live,MODE_ZEROING);
            vdup(sum,sum,full,POS_LOWEST,MODE_ZEROING);
            vsts(sum,rows,0,NORM_B32,group);
        } else {
#pragma unroll
            for (uint16_t i=0;i<PrefixWidth;++i) {
                const uint32_t slot=ByJob ? ((job_slots>>(6*i))&63u) : first+i;
                uint32_t stop=slot<active ? slot : active;
                const auto prefix=plt_b32(stop,POST_UPDATE);
                MaskReg match;
                vcmps_eq(match,index,slot,live);
                RegTensor<uint32_t> offset,count;
                vcadd(offset,padded,prefix,MODE_ZEROING);
                if constexpr (!ByJob) {
                    // Keep W13 offsets local. Cube acquires both W2 fields
                    // in one word, including a fully defined odd partner.
                    vcadd(count,mask,match,MODE_ZEROING);
                    vshls(count,count,16u,full,MODE_ZEROING);
                    vor(offset,offset,count,full,MODE_ZEROING);
                }
                vsts(offset,rows,i,ONEPT_B32,one);
            }
        }
    }
}

__aicore__ __attribute__((noinline)) inline void publish_row_shard(__gm__ int64_t* args,int count,int shard)
{
    auto& plan=*reinterpret_cast<__gm__ shape::Plan*>(args[shape::PlanArg]);
    Masks masks;
    TASSIGN(masks,0);
    PlanTile<int32_t,shape::Slots> live_masks;
    TASSIGN(live_masks,0);
    PlanGm<int32_t,shape::Slots> source(ptr_of<int32_t>(args,RouteMask));
    TLOAD(live_masks,source);
    PrefixTile rows;
    TASSIGN(rows,256);
    const int first=PrefixWidth*shard;
    PtoSetWaitFlag<PIPE_MTE2,PIPE_V>();
    vector_row_prefix<false>(masks.data(),rows.data(),first,count,0);
    PtoSetWaitFlag<PIPE_V,PIPE_MTE3>();
    if (shard==PrefixShards) {
        PlanGm<int32_t,PrefixWidth> total(plan.padded_rows);
        TSTORE(total,rows);
    } else {
        PlanGm<int32_t,PrefixWidth> row_out(plan.row+first);
        TSTORE(row_out,rows);
    }
}

// Resolve the packed W2 row of each local W13 job in UB. No other W13
// owner reads these values, so the computation can start after the first Mix.
__aicore__ __attribute__((noinline)) inline void prepare_job_rows(
    __gm__ int64_t* args,int count,const __gm__ shape::OwnerSchedule& schedule)
{
    constexpr int mask_base=DirectMasksUb;
    Masks masks; TASSIGN(masks,mask_base);
    PlanTile<int32_t,shape::Slots> live_masks; TASSIGN(live_masks,mask_base);
    PlanGm<int32_t,shape::Slots> source(ptr_of<int32_t>(args,RouteMask));
    PrefixTile rows;
    TASSIGN(rows,JobRowsUb);
    TLOAD(live_masks,source);
    uint64_t job_slots=0;
    const int jobs=schedule.count;
    for (int j=0;j<jobs;++j)
        job_slots|=static_cast<uint64_t>(schedule.jobs[j].slot)<<(6*j);
    PtoSetWaitFlag<PIPE_MTE2,PIPE_V>();
    vector_row_prefix<true>(masks.data(),rows.data(),0,count,job_slots);
    PtoSetWaitFlag<PIPE_V,PIPE_S>();
}
#endif
