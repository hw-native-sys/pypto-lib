// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

// Ordered reduce-scatter, BF16 allgather, and HC update on TP8 peer windows.

#pragma once

#include <cstdint>
#include <pto/pto-inst.hpp>

namespace ordered_rsag {
template<class T, int R, int C, int S>
using Gm = GlobalTensor<T,Shape<1,1,1,R,C>,Stride<R*S,R*S,R*S,S,1>,Layout::ND>;

template<class T,int R,int C>
using Ub = Tile<TileType::Vec,T,R,C,BLayout::RowMajor,-1,-1,SLayout::NoneBox,512,PadValue::Null,CompactMode::Null>;

using Flag=GlobalTensor<int32_t,Shape<1,1,1,1,1>,Stride<1,1,1,1,8>,Layout::DN>;

struct Clocks {
    int64_t packed=0, sent=0, waited=0, reduced=0, gathered=0, gather_ready=0;
};

template<class T>
static __aicore__ inline __gm__ T* remote(__gm__ T* local,__gm__ int64_t* context,int peer) {
    const int rank=static_cast<int32_t>(context[0]);
    const int64_t local_base=context[2+rank];
    return local + (context[2+peer]-local_base)/static_cast<int64_t>(sizeof(T));
}

static __aicore__ inline void signal(__gm__ int32_t* address,int32_t value,bool set=false) {
    Flag f(address);
    pto::comm::TNOTIFY(f,value,set ? pto::comm::NotifyOp::Set : pto::comm::NotifyOp::AtomicAdd);
    pto::SetAtomicNone();
}

static __aicore__ inline void wait(__gm__ int32_t* address,int32_t value) {
    Flag f(address);
    pto::comm::TWAIT(f,value,pto::comm::WaitCmp::GE);
}

static __aicore__ inline void published_ptr(__gm__ void* address) {
    pipe_barrier(PIPE_ALL);
    dcci(address,cache_line_t::SINGLE_CACHE_LINE);
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
}

static __aicore__ inline void published(__gm__ float* address) {
    published_ptr((__gm__ void*)address);
}

template<int R,int C,int S>
static __aicore__ inline void dequant(__gm__ int32_t* in,__gm__ float* tokens,__gm__ float* channels,
                                    __gm__ float* out) {
    static_assert(R*C*4+C*8<=180*1024);
    Ub<float,R,C> bundle(R,C);
    Ub<float,1,C> scale(1,C);
    Ub<int32_t,1,C> ints(1,C);
    TASSIGN(bundle,uint64_t{0});
    TASSIGN(scale,uint64_t{R*C*4});
    TASSIGN(ints,uint64_t{(R+1)*C*4});
    Gm<float,1,C,C> s(channels);
    TLOAD(scale,s);
    for(int row=0;row<R;++row) {
        Gm<int32_t,1,C,C> row_in(in+row*4096);
        TLOAD(ints,row_in);
        set_flag(PIPE_MTE2,PIPE_V,EVENT_ID6);
        wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID6);
        Ub<float,1,C> f(1,C);
        TASSIGN(f,static_cast<uint64_t>(row*C*4));
        TCVT(f,ints,RoundMode::CAST_NONE,SaturationMode::OFF);
        pipe_barrier(PIPE_V);
        TMULS(f,f,tokens[row]);
        pipe_barrier(PIPE_V);
        TMUL(f,f,scale);
        set_flag(PIPE_V,PIPE_MTE2,EVENT_ID6);
        wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID6);
    }
    Gm<float,R,C,S> out_view(out);
    set_flag(PIPE_V,PIPE_MTE3,EVENT_ID6);
    wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID6);
    TSTORE(out_view,bundle);
}

template<int R,int C,int SD,int SS>
static __aicore__ inline void put(__gm__ float* to,__gm__ float* from) {
    Ub<float,R,C> tile(R,C);
    TASSIGN(tile,uint64_t{0});
    Gm<float,R,C,SD> dst(to);
    Gm<float,R,C,SS> src(from);
    pto::comm::TPUT(dst,src,tile);
}

constexpr int StripeWords = 6 * 512;
constexpr int StripeBytes = 4 * StripeWords;
constexpr int RankCount = 8;
constexpr int SourceRows = 24;
constexpr uint64_t ReduceAccumulator = RankCount * StripeBytes;            // 98304
constexpr uint64_t HcInput = ReduceAccumulator + StripeBytes;              // 110592
constexpr uint64_t PostOffset = HcInput + SourceRows * 512 * 4;            // 159744
constexpr uint64_t CombOffset = PostOffset + 128;                          // 159872
constexpr uint64_t BfloatAgOffset = 160256;                                // 512B-aligned, 6144B -> 166400 < 196608
static_assert(CombOffset + 384 <= BfloatAgOffset);
static_assert(BfloatAgOffset + StripeWords * 2 < 192 * 1024);

static __aicore__ inline void consume_load(event_t id) {
    set_flag(PIPE_MTE2,PIPE_V,id);
    wait_flag(PIPE_MTE2,PIPE_V,id);
}

template<class T,int R,int C>
static __aicore__ inline void send_tile_t(__gm__ T* where, Ub<T,R,C>& tile) {
    Gm<T,R,C,C> target(where);
    set_flag(PIPE_V,PIPE_MTE3,EVENT_ID6);
    wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID6);
    TSTORE(target,tile);
}

static __aicore__ inline void dequant_batch(__gm__ int32_t* input,__gm__ float* tokens,
                                           __gm__ float* channels,__gm__ float* out) {
    Ub<int32_t,6,512> ints(6,512);
    Ub<float,6,512> converted(6,512), result(6,512);
    Ub<float,1,512> scale(1,512);
    TASSIGN(ints,uint64_t{0});
    TASSIGN(converted,uint64_t{StripeBytes});
    TASSIGN(result,uint64_t{2*StripeBytes});
    TASSIGN(scale,uint64_t{3*StripeBytes});
    Gm<int32_t,6,512,4096> panel(input);
    Gm<float,1,512,512> scales(channels);
    TLOAD(ints,panel);
    TLOAD(scale,scales);
    consume_load(EVENT_ID6);
    TCVT(converted,ints,RoundMode::CAST_NONE,SaturationMode::OFF);
    pipe_barrier(PIPE_V);
    for(int row=0;row<6;++row) {
        Ub<float,1,512> fragment(1,512);
        TASSIGN(fragment,uint64_t{StripeBytes}+row*2048);
        TMULS(fragment,fragment,tokens[row]);
    }
    pipe_barrier(PIPE_V);
    TCOLEXPANDMUL(result,converted,scale);
    send_tile_t<float,6,512>(out,result);
}

template<bool AddZero>
static __aicore__ inline void accumulate_in_rank_order(__gm__ float* rs,Ub<float,6,512>& sum) {
    Ub<float,24,512> wave0(24,512),wave1(24,512);
    TASSIGN(wave0,uint64_t{0});
    TASSIGN(wave1,uint64_t{4*StripeBytes});
    Gm<float,24,512,512> p0(rs),p1(rs+4*StripeWords);
    TLOAD(wave0,p0);
    set_flag(PIPE_MTE2,PIPE_V,EVENT_ID4);
    TLOAD(wave1,p1);
    set_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);
    wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID4);
    if constexpr(AddZero) {
        TEXPANDS(sum,0.0f);
    } else {
        Ub<float,6,512> first(6,512);
        TASSIGN(first,uint64_t{0});
        TMOV(sum,first);
    }
    for(int rank=AddZero ? 0 : 1; rank<8; ++rank) {
        if(rank==4) wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);
        Ub<float,6,512> addend(6,512);
        TASSIGN(addend,static_cast<uint64_t>(rank)*StripeBytes);
        pipe_barrier(PIPE_V);
        TADD(sum,sum,addend);
    }
    pipe_barrier(PIPE_V);
}

static __aicore__ inline void begin_hc_reads(__gm__ float* src,__gm__ float* post,
                                           __gm__ float* comb,int stripe) {
    Ub<float,24,512> hidden(24,512);
    Ub<float,1,24> post_tile(1,24);
    Ub<float,1,96> comb_tile(1,96);
    TASSIGN(hidden,HcInput);
    TASSIGN(post_tile,PostOffset);
    TASSIGN(comb_tile,CombOffset);
    Gm<float,24,512,4096> hidden_gm(src+stripe*512);
    Gm<float,1,24,24> post_gm(post);
    Gm<float,1,96,96> comb_gm(comb);
    TLOAD(hidden,hidden_gm);
    TLOAD(post_tile,post_gm);
    TLOAD(comb_tile,comb_gm);
    set_flag(PIPE_MTE2,PIPE_S,EVENT_ID6);
    set_flag(PIPE_MTE2,PIPE_V,EVENT_ID7);
}

static __aicore__ inline void hc_update_batched(Ub<float,6,512>& result,__gm__ float* out,int stripe) {
    // Full 24x512 batched OutRegion (0..49152) + ProductRegion (49152..98304):
    // 9 PIPE_V barriers + 4 single 24x512 TADDs instead of 48 barriers + 96 TADDs;
    // mathematically exact identical FP32 addition order for every (token, dst, col).
    constexpr uint64_t OutRegion = 0;
    constexpr uint64_t ProductRegion = SourceRows * 512 * 4;
    static_assert(ProductRegion + SourceRows * 512 * 4 <= ReduceAccumulator);
    Ub<float,1,24> post(1,24);
    Ub<float,1,96> comb(1,96);
    TASSIGN(post,PostOffset);
    TASSIGN(comb,CombOffset);
    wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID6);
    wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID7);
    pipe_barrier(PIPE_V);
    for(int token=0;token<6;++token) {
        Ub<float,1,512> activation(1,512);
        TASSIGN(activation,ReduceAccumulator+token*2048);
        for(int dst=0;dst<4;++dst) {
            Ub<float,1,512> row(1,512);
            TASSIGN(row,OutRegion+(token*4+dst)*2048);
            TMULS(row,activation,post.GetValue(token*4+dst));
        }
    }
    Ub<float,24,512> out_all(24,512), prod_all(24,512);
    TASSIGN(out_all,OutRegion);
    TASSIGN(prod_all,ProductRegion);
    for(int src=0;src<4;++src) {
        for(int token=0;token<6;++token) {
            Ub<float,1,512> hidden(1,512);
            TASSIGN(hidden,HcInput+(token*4+src)*2048);
            for(int dst=0;dst<4;++dst) {
                Ub<float,1,512> product(1,512);
                TASSIGN(product,ProductRegion+(token*4+dst)*2048);
                TMULS(product,hidden,comb.GetValue(token*16+src*4+dst));
            }
        }
        pipe_barrier(PIPE_V);
        TADD(out_all,out_all,prod_all);
        pipe_barrier(PIPE_V);
    }
    Gm<float,24,512,4096> dst(out+stripe*512);
    set_flag(PIPE_V,PIPE_MTE3,EVENT_ID6);
    wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID6);
    TSTORE(dst,out_all);
    pipe_barrier(PIPE_ALL);
}

template<bool Oproj,class Input,bool Timing,bool AddZero,bool BatchDequant>
static __aicore__ inline Clocks exchange(__gm__ float* win,__gm__ Input* input,__gm__ int32_t* bell,
        __gm__ int64_t* wc,__gm__ int64_t* sc,int lane,int64_t lane_row,int expected,int peer,
        __gm__ float* tokens,__gm__ float* channels,__gm__ float* post,__gm__ float* comb,
        __gm__ float* src,__gm__ float* out,int32_t ag_expected=0) {
    Clocks clock;
    const int rank=static_cast<int32_t>(wc[0]);
    // lane_row selects the epoch's bank. Every sender owns a separate rank stripe.
    auto* rs=win+lane_row*4096;
    auto* ag=rs+8*4096;
    auto* scatter=remote(rs,wc,peer)+rank*StripeWords;
    if constexpr(Oproj) {
        if constexpr(BatchDequant) {
            dequant_batch(input+peer*512,tokens,channels+peer*512,scatter);
        } else {
            dequant<6,512,512>(input+peer*512,tokens,channels+peer*512,scatter);
        }
    } else {
        put<6,512,512,4096>(scatter,input+peer*512);
    }
    if constexpr(Timing) clock.packed=get_sys_cnt();
    published(scatter);
    signal(remote(bell,sc,peer)+lane,1);
    if constexpr(Timing) clock.sent=get_sys_cnt();
    begin_hc_reads(src,post,comb,peer);
    wait(bell+lane,expected);
    if constexpr(Timing) clock.waited=get_sys_cnt();

    Ub<float,6,512> sum(6,512);
    TASSIGN(sum,ReduceAccumulator);
    accumulate_in_rank_order<AddZero>(rs,sum);
    if constexpr(Timing) clock.reduced=get_sys_cnt();

    // Deployed model narrows sum via CAST_RINT(FP32->BF16) then CAST_ROUND(BF16->FP32).
    // Performing CAST_RINT before Phase-2 AG halves AG traffic (12 KB FP32 -> 6 KB BF16)
    // with mathematically 0-bit difference.
    Ub<bfloat16_t,6,512> narrowed(6,512);
    TASSIGN(narrowed,BfloatAgOffset);
    TCVT(narrowed,sum,RoundMode::CAST_RINT,SaturationMode::OFF);
    pipe_barrier(PIPE_V);
    if(peer!=rank) {
        auto* target=reinterpret_cast<__gm__ bfloat16_t*>(remote(ag,wc,peer))+rank*StripeWords;
        send_tile_t<bfloat16_t,6,512>(target,narrowed);
        published_ptr((__gm__ void*)target);
        signal(remote(bell,sc,peer)+2+lane,1);
        if constexpr(Timing) clock.gathered=get_sys_cnt();
        wait(bell+2+lane,ag_expected == 0 ? 7*(expected/8) : ag_expected);
        if constexpr(Timing) clock.gather_ready=get_sys_cnt();
        Gm<bfloat16_t,6,512,512> gathered(reinterpret_cast<__gm__ bfloat16_t*>(ag)+peer*StripeWords);
        TLOAD(narrowed,gathered);
        consume_load(EVENT_ID6);
    }
    TCVT(sum,narrowed,RoundMode::CAST_ROUND,SaturationMode::OFF);
    hc_update_batched(sum,out,peer);
    return clock;
}
static __aicore__ inline int32_t next_gather(__gm__ int32_t* counter) {
    // Snapshot before the MIX barrier, then wait for one signal from each peer.
    dcci((__gm__ void*)counter,cache_line_t::SINGLE_CACHE_LINE);
    return *reinterpret_cast<__gm__ volatile int32_t*>(counter) + 7;
}

} // namespace ordered_rsag
