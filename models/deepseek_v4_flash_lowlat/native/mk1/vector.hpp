// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

// MK1 vector phases.

// Ordered reduce-scatter, exact BF16 allgather, and the v24 shared-first fold.

// Ordered reduce-scatter and 6 KB BF16 exact allgather + batched HC update over promoted peer windows.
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

// Keep each token's FP32 additions in the deployed shared-then-routed order.
// Batch across tokens so one vector instruction covers the full 512-column stripe.
static __aicore__ inline void fold_scatter(__gm__ float* scatter, __gm__ bfloat16_t* y,
                                          __gm__ int32_t* order, int active, int peer) {
    constexpr int Columns = 512;
    constexpr int Tokens = 6;
    constexpr int Routes = 6;
    constexpr int Width = 4096;
    constexpr int OrderStride = 8;
    constexpr int InputBytes = Tokens * Columns * sizeof(bfloat16_t);
    constexpr int SumBytes = Tokens * Columns * sizeof(float);

    Ub<float,Tokens,Columns> sum(Tokens,Columns);
    Ub<float,Tokens,Columns> converted(Tokens,Columns);
    TASSIGN(sum,uint64_t{0});
    TASSIGN(converted,uint64_t{SumBytes});
    if (active != 0) {
        constexpr uint64_t LoadBase = 2 * SumBytes;
        constexpr uint64_t OrderBase = LoadBase + (Routes + 1) * InputBytes;
        static_assert(OrderBase + Tokens * Routes * OrderStride * sizeof(int32_t) < 96 * 1024);

        Ub<int32_t,1,Tokens*Routes*OrderStride> mapping(1,Tokens*Routes*OrderStride);
        TASSIGN(mapping,OrderBase);
        Gm<int32_t,1,Tokens*Routes*OrderStride,Tokens*Routes*OrderStride> mapping_gm(order);
        TLOAD(mapping,mapping_gm);
        set_flag(PIPE_MTE2,PIPE_S,EVENT_ID0);

        Ub<bfloat16_t,Tokens,Columns> input(Tokens,Columns);
        TASSIGN(input,LoadBase);
        Gm<bfloat16_t,Tokens,Columns,Width> shared(y + 576 * Width + peer * Columns);
        TLOAD(input,shared);
        set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
        wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID0);
        for (int slot=0; slot<Routes; ++slot) {
            for (int token=0; token<active; ++token) {
                const int index=mapping.GetValue((token * Routes + slot) * OrderStride);
                Ub<bfloat16_t,1,Columns> row(1,Columns);
                TASSIGN(row,LoadBase + (slot + 1) * InputBytes + token * Columns * sizeof(bfloat16_t));
                Gm<bfloat16_t,1,Columns,Columns> routed(y + (index < 0 ? 0 : index) * Width + peer * Columns);
                TLOAD(row,routed);
            }
            set_flag(PIPE_MTE2,PIPE_V,static_cast<event_t>(slot+1));
        }

        wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
        TCVT(sum,input,RoundMode::CAST_ROUND,SaturationMode::OFF);
        for (int slot=0; slot<Routes; ++slot) {
            wait_flag(PIPE_MTE2,PIPE_V,static_cast<event_t>(slot+1));
            TASSIGN(input,LoadBase + (slot + 1) * InputBytes);
            pipe_barrier(PIPE_V);
            TCVT(converted,input,RoundMode::CAST_ROUND,SaturationMode::OFF);
            pipe_barrier(PIPE_V);
            TADD(sum,sum,converted);
        }
    }
    // The baseline stores exact +0 for every inactive row, regardless of stale expert data.
    if (active < Tokens) {
        pipe_barrier(PIPE_V);
        for (int token=active; token<Tokens; ++token) {
            Ub<float,1,Columns> row(1,Columns);
            TASSIGN(row,static_cast<uint64_t>(token) * Columns * sizeof(float));
            TEXPANDS(row,0.0f);
        }
    }
    send_tile_t<float,Tokens,Columns>(scatter,sum);
}

template<bool Oproj,class Input,bool Timing,bool AddZero,bool BatchDequant,bool Fold=false>
static __aicore__ inline Clocks exchange(__gm__ float* win,__gm__ Input* input,__gm__ int32_t* bell,
        __gm__ int64_t* wc,__gm__ int64_t* sc,int lane,int64_t lane_row,int expected,int peer,
        __gm__ float* tokens,__gm__ float* channels,__gm__ float* post,__gm__ float* comb,
        __gm__ float* src,__gm__ float* out,int32_t ag_expected=0,__gm__ int32_t* order=nullptr,int active=0) {
    Clocks clock;
    const int rank=static_cast<int32_t>(wc[0]);
    auto* rs=win+lane_row*4096;
    auto* ag=rs+8*4096;
    auto* scatter=remote(rs,wc,peer)+rank*StripeWords;
    if constexpr(Oproj) {
        if constexpr(BatchDequant) {
            dequant_batch(input+peer*512,tokens,channels+peer*512,scatter);
        } else {
            dequant<6,512,512>(input+peer*512,tokens,channels+peer*512,scatter);
        }
    } else if constexpr(Fold) {
        fold_scatter(scatter,input,order,active,peer);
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
    dcci((__gm__ void*)counter,cache_line_t::SINGLE_CACHE_LINE);
    return *reinterpret_cast<__gm__ volatile int32_t*>(counter) + 7;
}

} // namespace ordered_rsag

// HC pre PTO lowering for the AIV cores.

namespace pre {

template <typename Tensor>
static __aicore__ inline auto PTOAS__GLOBAL_TENSOR_DATA(Tensor &tensor)
    -> decltype(tensor.data()) {
  return tensor.data();
}

enum class PTOAutoSyncTailMode : int {
  kBarrierAll = 0,
  kSetWaitMte3ToSEvent0 = 1,
};

static __aicore__ inline void ptoas_auto_sync_tail(
    PTOAutoSyncTailMode mode = PTOAutoSyncTailMode::kBarrierAll) {
  switch (mode) {
  case PTOAutoSyncTailMode::kSetWaitMte3ToSEvent0:
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    break;
  case PTOAutoSyncTailMode::kBarrierAll:
  default:
    pipe_barrier(PIPE_ALL);
    break;
  }
}

template <typename Ptr>
static __aicore__ inline void PTOAS__DCCI_SINGLE_CACHE_LINE(Ptr ptr) {
  dcci((__gm__ void*)ptr, cache_line_t::SINGLE_CACHE_LINE);
}

static __aicore__ void hc_pre_linear_rms_aiv(__gm__ float* v1, __gm__ float* v2, __gm__ float* v3, __gm__ float* v4, int64_t v5, int64_t v6, int32_t v7, int32_t v8, int32_t v9) {
  using T = float;

  #if defined(__DAV_VEC__)
  set_mask_norm();
  set_vector_mask(-1, -1);

  const int64_t v10 = 0;

  const int64_t v11 = 16384;

  const int64_t v12 = 32768;

  const int64_t v13 = 16384;

  const int64_t v14 = 1;

  const int64_t v15 = 32;

  const int64_t v16 = 8;

  const int64_t v17 = 16;

  const int64_t v18 = 0;

  const int64_t v19 = 2048;

  const int64_t v20 = 4;

  const int64_t v21 = 512;

  const int64_t v22 = 1;

  const int64_t v23 = 1;

  const int64_t v24 = 1;

  int64_t v25 = (int64_t) v5;

  int64_t v26 = v25 * v13;

  int64_t v27 = v24 * v26;

  pto::Shape<1, 1, 1, -1, -1> v28 = pto::Shape<1, 1, 1, -1, -1>(v22, v23, v24, v25, v13);

  pto::Stride<-1, -1, -1, -1, -1> v29 = pto::Stride<-1, -1, -1, -1, -1>(v23 * v27, v27, v26, v13, v14);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v30 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v28, v29);

  const int64_t v31 = 1;

  const int64_t v32 = 0;

  int64_t v33 = v6 / v16;

  bool v34 = v6 < v32;

  bool v35 = v16 < v32;

  bool v36 = v34 == v35;

  int64_t v37 = v6 % v16 != v32 && v34 != v35 ? v33 - v31 : v33;

  int64_t v38 = (int64_t) ((uint64_t) v37 * (uint64_t) v15);

  const int64_t v39 = 1;

  const int64_t v40 = 1;

  const int64_t v41 = 1;

  int64_t v42 = v38 * v16;

  int64_t v43 = v41 * v42;

  pto::Shape<1, 1, 1, -1, -1> v44 = pto::Shape<1, 1, 1, -1, -1>(v39, v40, v41, v38, v16);

  pto::Stride<-1, -1, -1, -1, -1> v45 = pto::Stride<-1, -1, -1, -1, -1>(v40 * v43, v43, v42, v16, v14);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v46 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v4, v44, v45);

  int64_t v47 = (int64_t) v7;

  const int64_t v48 = 1;

  const int64_t v49 = 0;

  int64_t v50 = v47 / v16;

  bool v51 = v47 < v49;

  bool v52 = v16 < v49;

  bool v53 = v51 == v52;

  int64_t v54 = v47 % v16 != v49 && v51 != v52 ? v50 - v48 : v50;

  int64_t v55 = (int64_t) ((uint64_t) v54 * (uint64_t) v17);

  int64_t v56 = v47 % v16;

  int64_t v57 = v56 < v18 ? (int64_t) ((uint64_t) v56 + (uint64_t) v16) : v56;

  int64_t v58 = (int64_t) ((uint64_t) v57 * (uint64_t) v19);

  int64_t v59 = (int64_t) ((uint64_t) ((int64_t) v9) * (uint64_t) v16);

  int64_t v60 = (int64_t) ((uint64_t) v55 + (uint64_t) v59);

  int64_t v61 = (int64_t) ((uint64_t) v5 - (uint64_t) v60);

  int64_t v62 = v61 < v16 ? v61 : v16;

  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  if (v62 > v18) {

    const int64_t v63 = 1;

    const int64_t v64 = 0;

    int64_t v65 = v60 / v16;

    bool v66 = v60 < v64;

    bool v67 = v16 < v64;

    bool v68 = v66 == v67;

    int64_t v69 = v60 % v16 != v64 && v66 != v67 ? v65 - v63 : v65;

    int64_t v70 = (int64_t) ((uint64_t) v69 * (uint64_t) v15);

    int64_t v71 = (int64_t) ((uint64_t) v57 * (uint64_t) v20);

    int64_t v72 = (int64_t) ((uint64_t) v70 + (uint64_t) v71);
    for (int64_t v73 = v18; v73 < v20; v73 += v14) {

      int64_t v74 = (int64_t) ((uint64_t) v73 * (uint64_t) v21);

      int64_t v75 = (int64_t) ((uint64_t) v58 + (uint64_t) v74);

      Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v76 = Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v62, v21);

      uint64_t v77 = (uint64_t) v10;
      TASSIGN(v76, v77);

      int64_t v78 = v60 < v18 ? v18 : v60;

      int64_t v79 = v75 < v18 ? v18 : v75;

      const int64_t v80 = 0;

      __gm__ float* v81 = PTOAS__GLOBAL_TENSOR_DATA(v30);

      const int64_t v82 = 1;

      const int64_t v83 = 1;

      const int64_t v84 = 1;

      int64_t v85 = v62 * v13;

      int64_t v86 = v84 * v85;

      pto::Shape<1, 1, 1, -1, 512> v87 = pto::Shape<1, 1, 1, -1, 512>(v82, v83, v84, v62, v21);

      pto::Stride<-1, -1, -1, -1, -1> v88 = pto::Stride<-1, -1, -1, -1, -1>(v83 * v86, v86, v85, v13, v14);

      GlobalTensor<float, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v89 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v81 + (v80 + v78 * v13 + v79 * v14), v87, v88);
      wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
      TLOAD(v76, v89);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

      Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v90 = Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v62, v21);

      uint64_t v91 = (uint64_t) v10;
      TASSIGN(v90, v91);
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
      TMUL(v90, v76, v76);

      Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v92 = Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v16, v21);

      uint64_t v93 = (uint64_t) v11;
      TASSIGN(v92, v93);

      Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v94 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v62, v14);

      uint64_t v95 = (uint64_t) v12;
      TASSIGN(v94, v95);
      pipe_barrier(PIPE_V);
      wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
      TROWSUM(v94, v90, v92);
      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
      set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);

      Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v96 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v14, v62);

      uint64_t v97 = (uint64_t) v12;
      TASSIGN(v96, v97);

      int64_t v98 = (int64_t) ((uint64_t) v72 + (uint64_t) v73);

      int64_t v99 = v98 < v18 ? v18 : v98;

      const int64_t v100 = 0;

      __gm__ float* v101 = PTOAS__GLOBAL_TENSOR_DATA(v46);

      const int64_t v102 = 1;

      const int64_t v103 = 1;

      const int64_t v104 = 1;

      int64_t v105 = v14 * v16;

      int64_t v106 = v104 * v105;

      pto::Shape<1, 1, 1, 1, -1> v107 = pto::Shape<1, 1, 1, 1, -1>(v102, v103, v104, v14, v62);

      pto::Stride<-1, -1, -1, -1, -1> v108 = pto::Stride<-1, -1, -1, -1, -1>(v103 * v106, v106, v105, v16, v14);

      GlobalTensor<float, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v109 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v101 + (v100 + v99 * v16 + v18 * v14), v107, v108);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
      TSTORE(v109, v96);
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    };
  }
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  #endif // __DAV_VEC__

  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}

}

// HC Sinkhorn and FFN norm PTO lowering with the v24 independent norm loads.

namespace sink {

template <typename Tensor>
static __aicore__ inline auto PTOAS__GLOBAL_TENSOR_DATA(Tensor &tensor)
    -> decltype(tensor.data()) {
  return tensor.data();
}

enum class PTOAutoSyncTailMode : int {
  kBarrierAll = 0,
  kSetWaitMte3ToSEvent0 = 1,
};

static __aicore__ inline void ptoas_auto_sync_tail(
    PTOAutoSyncTailMode mode = PTOAutoSyncTailMode::kBarrierAll) {
  switch (mode) {
  case PTOAutoSyncTailMode::kSetWaitMte3ToSEvent0:
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    break;
  case PTOAutoSyncTailMode::kBarrierAll:
  default:
    pipe_barrier(PIPE_ALL);
    break;
  }
}

template <typename Ptr>
static __aicore__ inline void PTOAS__DCCI_SINGLE_CACHE_LINE(Ptr ptr) {
  dcci((__gm__ void*)ptr, cache_line_t::SINGLE_CACHE_LINE);
}

static __aicore__ void hc_reduce_post_and_sinkhorn(__gm__ float* v1, __gm__ float* v2, __gm__ float* v3, __gm__ float* v4, __gm__ float* v5, __gm__ float* v6, int64_t v7, int64_t v8, float v9, float v10, int32_t v11, int32_t v12) {
  using T = float;

  #if defined(__DAV_VEC__)
  set_mask_norm();
  set_vector_mask(-1, -1);
  const int64_t v13 = 128;
  const int64_t v14 = 32;

  const int64_t v15 = 7840;

  const int64_t v16 = 1280;

  const int64_t v17 = 6656;

  const int64_t v18 = 6944;

  const int64_t v19 = 0;

  const int64_t v20 = 6912;

  const int64_t v21 = 7232;

  const int64_t v22 = 7200;

  const int64_t v23 = 7488;

  const int64_t v24 = 7520;

  const int64_t v25 = 7776;

  const int64_t v26 = 256;

  const int64_t v27 = 7808;

  const int64_t v28 = 512;

  const int64_t v29 = 768;

  const int64_t v30 = 1024;

  const int64_t v31 = 5376;

  const int64_t v32 = 5632;

  const int64_t v33 = 5888;

  const int64_t v34 = 6144;

  const int64_t v35 = 6400;
  const int64_t v36 = 32;

  const int64_t v37 = 1;

  const int64_t v38 = 8;

  const int64_t v39 = 24;

  const int64_t v40 = 6;

  const int64_t v41 = 4;

  const int64_t v42 = 16;

  const int64_t v43 = 0;

  const float v44 = 0.0f;

  const int64_t v45 = 1280;

  const float v46 = 6.10351563E-5f;

  const float v47 = 9.99999997E-7f;

  const int64_t v48 = 192;

  const int32_t v49 = 4;

  const int64_t v50 = 7840;

  const float v51 = 1.0f;

  const float v52 = 2.0f;

  const int32_t v53 = 8;

  const int64_t v54 = 6656;

  const float v55 = 4.0f;

  const float v56 = 8.0f;

  const float v57 = 12.0f;

  const int64_t v58 = 12;
  const int64_t v59 = 128;

  const int64_t v60 = 18;

  const int64_t v61 = 2;

  int64_t v62 = (int64_t) ((uint64_t) v7 * (uint64_t) v38);

  const int64_t v63 = 1;

  const int64_t v64 = 1;

  const int64_t v65 = 1;

  int64_t v66 = v62 * v36;

  int64_t v67 = v65 * v66;

  pto::Shape<1, 1, 1, -1, -1> v68 = pto::Shape<1, 1, 1, -1, -1>(v63, v64, v65, v62, v36);

  pto::Stride<-1, -1, -1, -1, -1> v69 = pto::Stride<-1, -1, -1, -1, -1>(v64 * v67, v67, v66, v36, v37);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v70 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v68, v69);

  const int64_t v71 = 1;

  const int64_t v72 = 0;

  int64_t v73 = v7 / v38;

  bool v74 = v7 < v72;

  bool v75 = v38 < v72;

  bool v76 = v74 == v75;

  int64_t v77 = v7 % v38 != v72 && v74 != v75 ? v73 - v71 : v73;

  int64_t v78 = (int64_t) ((uint64_t) v77 * (uint64_t) v36);

  const int64_t v79 = 1;

  const int64_t v80 = 1;

  const int64_t v81 = 1;

  int64_t v82 = v78 * v38;

  int64_t v83 = v81 * v82;

  pto::Shape<1, 1, 1, -1, -1> v84 = pto::Shape<1, 1, 1, -1, -1>(v79, v80, v81, v78, v38);

  pto::Stride<-1, -1, -1, -1, -1> v85 = pto::Stride<-1, -1, -1, -1, -1>(v80 * v83, v83, v82, v38, v37);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v86 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v84, v85);

  const int64_t v87 = 1;

  const int64_t v88 = 1;

  const int64_t v89 = 1;

  const int64_t v90 = 1;

  int64_t v91 = v39 * v37;

  int64_t v92 = v90 * v91;

  int64_t v93 = v89 * v92;

  pto::Shape<1, 1, 1, 1, -1> v94 = pto::Shape<1, 1, 1, 1, -1>(v87, v88, v89, v90, v39);

  pto::Stride<-1, -1, -1, -1, -1> v95 = pto::Stride<-1, -1, -1, -1, -1>(v88 * v93, v93, v92, v91, v37);

  GlobalTensor<float, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v96 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v94, v95);

  const int64_t v97 = 1;

  const int64_t v98 = 1;

  const int64_t v99 = 1;

  int64_t v100 = v40 * v41;

  int64_t v101 = v99 * v100;

  pto::Shape<1, 1, 1, -1, -1> v102 = pto::Shape<1, 1, 1, -1, -1>(v97, v98, v99, v40, v41);

  pto::Stride<-1, -1, -1, -1, -1> v103 = pto::Stride<-1, -1, -1, -1, -1>(v98 * v101, v101, v100, v41, v37);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v104 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v4, v102, v103);

  const int64_t v105 = 1;

  const int64_t v106 = 1;

  const int64_t v107 = 1;

  int64_t v108 = v37 * v39;

  int64_t v109 = v107 * v108;

  pto::Shape<1, 1, 1, -1, -1> v110 = pto::Shape<1, 1, 1, -1, -1>(v105, v106, v107, v37, v39);

  pto::Stride<-1, -1, -1, -1, -1> v111 = pto::Stride<-1, -1, -1, -1, -1>(v106 * v109, v109, v108, v39, v37);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v112 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v5, v110, v111);

  const int64_t v113 = 1;

  const int64_t v114 = 1;

  const int64_t v115 = 1;

  int64_t v116 = v40 * v42;

  int64_t v117 = v115 * v116;

  pto::Shape<1, 1, 1, -1, -1> v118 = pto::Shape<1, 1, 1, -1, -1>(v113, v114, v115, v40, v42);

  pto::Stride<-1, -1, -1, -1, -1> v119 = pto::Stride<-1, -1, -1, -1, -1>(v114 * v117, v117, v116, v42, v37);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v120 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v6, v118, v119);

  int64_t v121 = (int64_t) v11;

  int64_t v122 = (int64_t) ((uint64_t) v121 * (uint64_t) v38);

  Tile<TileType::Vec, float, 8, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v123 = Tile<TileType::Vec, float, 8, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v36);

  uint64_t v124 = (uint64_t) v15;
  TASSIGN(v123, v124);

  int64_t v125 = v122 < v43 ? v43 : v122;

  __gm__ float* v126 = PTOAS__GLOBAL_TENSOR_DATA(v70);

  const int64_t v127 = 0;

  const int64_t v128 = 32;

  pto::Shape<1, 1, 1, 8, 32> v129 = pto::Shape<1, 1, 1, 8, 32>();

  pto::Stride<256, 256, 256, 32, 1> v130 = pto::Stride<256, 256, 256, 32, 1>();

  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 32>, pto::Stride<256, 256, 256, 32, 1>, pto::Layout::ND> v131 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 32>, pto::Stride<256, 256, 256, 32, 1>, pto::Layout::ND>(v126 + (v127 + v125 * v128), v129, v130);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v123, v131);
  for (int64_t v132 = v37; v132 < v38; v132 += v37) {

    int64_t v133 = (int64_t) ((uint64_t) v132 * (uint64_t) v7);

    int64_t v134 = (int64_t) ((uint64_t) v133 + (uint64_t) v122);

    Tile<TileType::Vec, float, 8, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v135 = Tile<TileType::Vec, float, 8, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v36);

    uint64_t v136 = (uint64_t) v16;
    TASSIGN(v135, v136);

    int64_t v137 = v134 < v43 ? v43 : v134;

    __gm__ float* v138 = PTOAS__GLOBAL_TENSOR_DATA(v70);

    const int64_t v139 = 0;

    const int64_t v140 = 32;

    pto::Shape<1, 1, 1, 8, 32> v141 = pto::Shape<1, 1, 1, 8, 32>();

    pto::Stride<256, 256, 256, 32, 1> v142 = pto::Stride<256, 256, 256, 32, 1>();

    GlobalTensor<float, pto::Shape<1, 1, 1, 8, 32>, pto::Stride<256, 256, 256, 32, 1>, pto::Layout::ND> v143 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 32>, pto::Stride<256, 256, 256, 32, 1>, pto::Layout::ND>(v138 + (v139 + v137 * v140), v141, v142);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    TLOAD(v135, v143);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    Tile<TileType::Vec, float, 8, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v144 = Tile<TileType::Vec, float, 8, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v36);

    uint64_t v145 = (uint64_t) v15;
    TASSIGN(v144, v145);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    TADD(v144, v123, v135);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  }
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);

  int64_t v146 = (int64_t) ((uint64_t) v8 - (uint64_t) v122);

  int64_t v147 = v146 < v38 ? v146 : v38;

  Tile<TileType::Vec, float, 32, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v148 = Tile<TileType::Vec, float, 32, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v38);

  uint64_t v149 = (uint64_t) v16;
  TASSIGN(v148, v149);

  int64_t v150 = (int64_t) ((uint64_t) v121 * (uint64_t) v36);

  int64_t v151 = v150 < v43 ? v43 : v150;

  __gm__ float* v152 = PTOAS__GLOBAL_TENSOR_DATA(v86);

  const int64_t v153 = 0;

  const int64_t v154 = 8;

  pto::Shape<1, 1, 1, 32, 8> v155 = pto::Shape<1, 1, 1, 32, 8>();

  pto::Stride<256, 256, 256, 8, 1> v156 = pto::Stride<256, 256, 256, 8, 1>();

  GlobalTensor<float, pto::Shape<1, 1, 1, 32, 8>, pto::Stride<256, 256, 256, 8, 1>, pto::Layout::ND> v157 = GlobalTensor<float, pto::Shape<1, 1, 1, 32, 8>, pto::Stride<256, 256, 256, 8, 1>, pto::Layout::ND>(v152 + (v153 + v151 * v154), v155, v156);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  TLOAD(v148, v157);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v158 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

  uint64_t v159 = (uint64_t) v17;
  TASSIGN(v158, v159);
  TEXPANDS(v158, v44);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
  for (int64_t v160 = v43; v160 < v36; v160 += v37) {
    int64_t v161 = (int64_t) ((uint64_t) v160 * (uint64_t) v36);

    int64_t v162 = (int64_t) ((uint64_t) v161 + (uint64_t) v45);

    Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v163 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

    uint64_t v164 = (uint64_t) v162;
    TASSIGN(v163, v164);

    int64_t v165 = (int64_t) ((uint64_t) v160 * (uint64_t) v14);

    int64_t v166 = (int64_t) ((uint64_t) v165 + (uint64_t) v16);

    Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, 8, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v167;

    uint64_t v168 = (uint64_t) v166;
    TASSIGN(v167, v168);

    Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v169 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

    uint64_t v170 = (uint64_t) v17;
    TASSIGN(v169, v170);
    pipe_barrier(PIPE_V);
    TADD(v169, v158, v167);
  }

  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v171 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

  uint64_t v172 = (uint64_t) v16;
  TASSIGN(v171, v172);
  pipe_barrier(PIPE_V);
  TMULS(v171, v158, v46);

  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v173 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

  uint64_t v174 = (uint64_t) v16;
  TASSIGN(v173, v174);
  pipe_barrier(PIPE_V);
  TADDS(v173, v171, v47);

  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v175 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

  uint64_t v176 = (uint64_t) v18;
  TASSIGN(v175, v176);

  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v177 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

  uint64_t v178 = (uint64_t) v19;
  TASSIGN(v177, v178);
  pipe_barrier(PIPE_V);
  TRSQRT<pto::RsqrtAlgorithm::HIGH_PRECISION>(v177, v173, v175);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);

  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v179 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v37);

  uint64_t v180 = (uint64_t) v19;
  TASSIGN(v179, v180);

  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v181 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

  uint64_t v182 = (uint64_t) v18;
  TASSIGN(v181, v182);

  __gm__ float* v183 = PTOAS__GLOBAL_TENSOR_DATA(v96);

  unsigned v184 = 4;

  pto::Shape<1, 1, 1, 1, 8> v185 = pto::Shape<1, 1, 1, 1, 8>();

  pto::Stride<8, 8, 8, 8, 1> v186 = pto::Stride<8, 8, 8, 8, 1>();

  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8>, pto::Stride<8, 8, 8, 8, 1>, pto::Layout::ND> v187 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8>, pto::Stride<8, 8, 8, 8, 1>, pto::Layout::ND>(v183 + v184, v185, v186);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
  TLOAD(v181, v187);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v188 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

  uint64_t v189 = (uint64_t) v18;
  TASSIGN(v188, v189);

  Tile<TileType::Vec, float, 1, 192, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v190 = Tile<TileType::Vec, float, 1, 192, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v48);

  uint64_t v191 = (uint64_t) v16;
  TASSIGN(v190, v191);

  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v192 = Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

  uint64_t v193 = (uint64_t) v17;
  TASSIGN(v192, v193);

  Tile<TileType::Vec, float, 1, 192, BLayout::RowMajor, 1, 192, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v194;
  TRESHAPE(v194, v190);

  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 8, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v195;
  TRESHAPE(v195, v192);
  pipe_barrier(PIPE_V);
  TCI<Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 8, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, Tile<TileType::Vec, float, 1, 192, BLayout::RowMajor, 1, 192, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, int32_t, 0>(v195, v49, v194);

  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v196 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

  uint64_t v197 = (uint64_t) v17;
  TASSIGN(v196, v197);
  pipe_barrier(PIPE_V);
  RoundMode v198 = RoundMode::CAST_ROUND;
  SaturationMode v199 = SaturationMode::OFF;
  TCVT(v196, v192, v198, v199);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v200 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v38);

  uint64_t v201 = (uint64_t) v16;
  TASSIGN(v200, v201);
  TEXPANDS(v200, v44);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v202 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v38);

  uint64_t v203 = (uint64_t) v16;
  TASSIGN(v202, v203);
  pipe_barrier(PIPE_V);
  TCOLEXPAND(v202, v196);

  Tile<TileType::Vec, int32_t, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v204 = Tile<TileType::Vec, int32_t, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v38);

  uint64_t v205 = (uint64_t) v16;
  TASSIGN(v204, v205);
  pipe_barrier(PIPE_V);
  RoundMode v206 = RoundMode::CAST_ROUND;
  SaturationMode v207 = SaturationMode::ON;
  TCVT(v204, v202, v206, v207);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v208 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v38);

  uint64_t v209 = (uint64_t) v17;
  TASSIGN(v208, v209);
  for (int64_t v210 = v43; v210 < v38; v210 += v37) {
    int64_t v211 = (int64_t) ((uint64_t) v210 * (uint64_t) v59);

    int64_t v212 = (int64_t) ((uint64_t) v211 + (uint64_t) v50);

    Tile<TileType::Vec, float, 1, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v213 = Tile<TileType::Vec, float, 1, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v36);

    uint64_t v214 = (uint64_t) v212;
    TASSIGN(v213, v214);

    int64_t v215 = (int64_t) ((uint64_t) v210 * (uint64_t) v13);

    int64_t v216 = (int64_t) ((uint64_t) v215 + (uint64_t) v15);

    Tile<TileType::Vec, float, 1, 32, BLayout::RowMajor, 1, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v217;

    uint64_t v218 = (uint64_t) v216;
    TASSIGN(v217, v218);
    int64_t v219 = (int64_t) ((uint64_t) v210 * (uint64_t) v36);

    int64_t v220 = (int64_t) ((uint64_t) v219 + (uint64_t) v45);

    Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v221 = Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

    uint64_t v222 = (uint64_t) v220;
    TASSIGN(v221, v222);

    int64_t v223 = (int64_t) ((uint64_t) v210 * (uint64_t) v14);

    int64_t v224 = (int64_t) ((uint64_t) v223 + (uint64_t) v16);

    Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 8, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v225;

    uint64_t v226 = (uint64_t) v224;
    TASSIGN(v225, v226);

    Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v227 = Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

    uint64_t v228 = (uint64_t) v20;
    TASSIGN(v227, v228);

    Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v229 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

    uint64_t v230 = (uint64_t) v21;
    TASSIGN(v229, v230);
    pipe_barrier(PIPE_V);
    TGATHER(v229, v217, v225, v227);
    pipe_barrier(PIPE_V);
    uint16_t v231 = static_cast<uint16_t>(v210);
    uint16_t v232 = static_cast<uint16_t>(v43);
    TINSERT(v208, v229, v231, v232);
  }

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v233 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v38);

  uint64_t v234 = (uint64_t) v17;
  TASSIGN(v233, v234);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v235 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v38);

  uint64_t v236 = (uint64_t) v16;
  TASSIGN(v235, v236);
  pipe_barrier(PIPE_V);
  TROWEXPANDMUL(v235, v233, v179);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v237 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v38);

  uint64_t v238 = (uint64_t) v16;
  TASSIGN(v237, v238);
  pipe_barrier(PIPE_V);
  TMULS(v237, v235, v9);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v239 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v38);

  uint64_t v240 = (uint64_t) v17;
  TASSIGN(v239, v240);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
  TCOLEXPAND(v239, v188);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v241 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v38);

  uint64_t v242 = (uint64_t) v16;
  TASSIGN(v241, v242);
  pipe_barrier(PIPE_V);
  TADD(v241, v237, v239);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v243 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v38);

  uint64_t v244 = (uint64_t) v16;
  TASSIGN(v243, v244);
  pipe_barrier(PIPE_V);
  TNEG(v243, v241);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v245 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v38);

  uint64_t v246 = (uint64_t) v16;
  TASSIGN(v245, v246);
  pipe_barrier(PIPE_V);
  TEXP(v245, v243);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v247 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v38);

  uint64_t v248 = (uint64_t) v16;
  TASSIGN(v247, v248);
  pipe_barrier(PIPE_V);
  TADDS(v247, v245, v51);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v249 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v38);

  uint64_t v250 = (uint64_t) v17;
  TASSIGN(v249, v250);
  pipe_barrier(PIPE_V);
  TRECIP(v249, v247);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v251 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v38);

  uint64_t v252 = (uint64_t) v16;
  TASSIGN(v251, v252);
  pipe_barrier(PIPE_V);
  TMULS(v251, v249, v52);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v253 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v147, v41);

  uint64_t v254 = (uint64_t) v16;
  TASSIGN(v253, v254);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, 4, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v255 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, 4, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v147);

  uint64_t v256 = (uint64_t) v16;
  TASSIGN(v255, v256);

  const int64_t v257 = 0;

  __gm__ float* v258 = PTOAS__GLOBAL_TENSOR_DATA(v104);

  const int64_t v259 = 1;

  const int64_t v260 = 1;

  const int64_t v261 = 1;

  int64_t v262 = v147 * v41;

  int64_t v263 = v261 * v262;

  pto::Shape<1, 1, 1, -1, 4> v264 = pto::Shape<1, 1, 1, -1, 4>(v259, v260, v261, v147, v41);

  pto::Stride<-1, -1, -1, -1, -1> v265 = pto::Stride<-1, -1, -1, -1, -1>(v260 * v263, v263, v262, v41, v37);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, 4>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v266 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, 4>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v258 + (v257 + v125 * v41 + v43 * v37), v264, v265);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v266, v255);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);

  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v267 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v37);

  uint64_t v268 = (uint64_t) v19;
  TASSIGN(v267, v268);

  Tile<TileType::Vec, float, 1, 192, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v269 = Tile<TileType::Vec, float, 1, 192, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v48);

  uint64_t v270 = (uint64_t) v16;
  TASSIGN(v269, v270);

  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v271 = Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

  uint64_t v272 = (uint64_t) v17;
  TASSIGN(v271, v272);

  Tile<TileType::Vec, float, 1, 192, BLayout::RowMajor, 1, 192, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v273;
  TRESHAPE(v273, v269);

  Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 8, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v274;
  TRESHAPE(v274, v271);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  TCI<Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 8, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, Tile<TileType::Vec, float, 1, 192, BLayout::RowMajor, 1, 192, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, int32_t, 0>(v274, v53, v273);

  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v275 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

  uint64_t v276 = (uint64_t) v17;
  TASSIGN(v275, v276);
  pipe_barrier(PIPE_V);
  RoundMode v277 = RoundMode::CAST_ROUND;
  SaturationMode v278 = SaturationMode::OFF;
  TCVT(v275, v271, v277, v278);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v279 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v38);

  uint64_t v280 = (uint64_t) v16;
  TASSIGN(v279, v280);
  TEXPANDS(v279, v44);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v281 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v38);

  uint64_t v282 = (uint64_t) v16;
  TASSIGN(v281, v282);
  pipe_barrier(PIPE_V);
  TCOLEXPAND(v281, v275);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v283 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v38);

  uint64_t v284 = (uint64_t) v17;
  TASSIGN(v283, v284);
  pipe_barrier(PIPE_V);
  TADDS(v283, v281, v44);

  Tile<TileType::Vec, int32_t, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v285 = Tile<TileType::Vec, int32_t, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v38);

  uint64_t v286 = (uint64_t) v17;
  TASSIGN(v285, v286);
  pipe_barrier(PIPE_V);
  RoundMode v287 = RoundMode::CAST_ROUND;
  SaturationMode v288 = SaturationMode::ON;
  TCVT(v285, v283, v287, v288);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v289 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v38);

  uint64_t v290 = (uint64_t) v18;
  TASSIGN(v289, v290);
  for (int64_t v291 = v43; v291 < v38; v291 += v37) {
    int64_t v292 = (int64_t) ((uint64_t) v291 * (uint64_t) v59);

    int64_t v293 = (int64_t) ((uint64_t) v292 + (uint64_t) v50);

    Tile<TileType::Vec, float, 1, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v294 = Tile<TileType::Vec, float, 1, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v36);

    uint64_t v295 = (uint64_t) v293;
    TASSIGN(v294, v295);

    int64_t v296 = (int64_t) ((uint64_t) v291 * (uint64_t) v13);

    int64_t v297 = (int64_t) ((uint64_t) v296 + (uint64_t) v15);

    Tile<TileType::Vec, float, 1, 32, BLayout::RowMajor, 1, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v298;

    uint64_t v299 = (uint64_t) v297;
    TASSIGN(v298, v299);
    int64_t v300 = (int64_t) ((uint64_t) v291 * (uint64_t) v36);

    int64_t v301 = (int64_t) ((uint64_t) v300 + (uint64_t) v54);

    Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v302 = Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

    uint64_t v303 = (uint64_t) v301;
    TASSIGN(v302, v303);

    int64_t v304 = (int64_t) ((uint64_t) v291 * (uint64_t) v14);

    int64_t v305 = (int64_t) ((uint64_t) v304 + (uint64_t) v17);

    Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 8, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v306;

    uint64_t v307 = (uint64_t) v305;
    TASSIGN(v306, v307);

    Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v308 = Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

    uint64_t v309 = (uint64_t) v22;
    TASSIGN(v308, v309);

    Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v310 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

    uint64_t v311 = (uint64_t) v21;
    TASSIGN(v310, v311);
    pipe_barrier(PIPE_V);
    TGATHER(v310, v298, v306, v308);
    pipe_barrier(PIPE_V);
    uint16_t v312 = static_cast<uint16_t>(v291);
    uint16_t v313 = static_cast<uint16_t>(v43);
    TINSERT(v289, v310, v312, v313);
  }

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v314 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v38);

  uint64_t v315 = (uint64_t) v18;
  TASSIGN(v314, v315);
  v314.SetValidShape(v38, v41);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v316 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v38);

  uint64_t v317 = (uint64_t) v17;
  TASSIGN(v316, v317);
  pipe_barrier(PIPE_V);
  TADDS(v316, v281, v55);

  Tile<TileType::Vec, int32_t, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v318 = Tile<TileType::Vec, int32_t, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v38);

  uint64_t v319 = (uint64_t) v17;
  TASSIGN(v318, v319);
  pipe_barrier(PIPE_V);
  RoundMode v320 = RoundMode::CAST_ROUND;
  SaturationMode v321 = SaturationMode::ON;
  TCVT(v318, v316, v320, v321);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v322 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v38);

  uint64_t v323 = (uint64_t) v21;
  TASSIGN(v322, v323);
  for (int64_t v324 = v43; v324 < v38; v324 += v37) {
    int64_t v325 = (int64_t) ((uint64_t) v324 * (uint64_t) v59);

    int64_t v326 = (int64_t) ((uint64_t) v325 + (uint64_t) v50);

    Tile<TileType::Vec, float, 1, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v327 = Tile<TileType::Vec, float, 1, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v36);

    uint64_t v328 = (uint64_t) v326;
    TASSIGN(v327, v328);

    int64_t v329 = (int64_t) ((uint64_t) v324 * (uint64_t) v13);

    int64_t v330 = (int64_t) ((uint64_t) v329 + (uint64_t) v15);

    Tile<TileType::Vec, float, 1, 32, BLayout::RowMajor, 1, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v331;

    uint64_t v332 = (uint64_t) v330;
    TASSIGN(v331, v332);
    int64_t v333 = (int64_t) ((uint64_t) v324 * (uint64_t) v36);

    int64_t v334 = (int64_t) ((uint64_t) v333 + (uint64_t) v54);

    Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v335 = Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

    uint64_t v336 = (uint64_t) v334;
    TASSIGN(v335, v336);

    int64_t v337 = (int64_t) ((uint64_t) v324 * (uint64_t) v14);

    int64_t v338 = (int64_t) ((uint64_t) v337 + (uint64_t) v17);

    Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 8, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v339;

    uint64_t v340 = (uint64_t) v338;
    TASSIGN(v339, v340);

    Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v341 = Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

    uint64_t v342 = (uint64_t) v23;
    TASSIGN(v341, v342);

    Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v343 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

    uint64_t v344 = (uint64_t) v24;
    TASSIGN(v343, v344);
    pipe_barrier(PIPE_V);
    TGATHER(v343, v331, v339, v341);
    pipe_barrier(PIPE_V);
    uint16_t v345 = static_cast<uint16_t>(v324);
    uint16_t v346 = static_cast<uint16_t>(v43);
    TINSERT(v322, v343, v345, v346);
  }

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v347 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v38);

  uint64_t v348 = (uint64_t) v21;
  TASSIGN(v347, v348);
  v347.SetValidShape(v38, v41);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v349 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v38);

  uint64_t v350 = (uint64_t) v17;
  TASSIGN(v349, v350);
  pipe_barrier(PIPE_V);
  TADDS(v349, v281, v56);

  Tile<TileType::Vec, int32_t, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v351 = Tile<TileType::Vec, int32_t, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v38);

  uint64_t v352 = (uint64_t) v17;
  TASSIGN(v351, v352);
  pipe_barrier(PIPE_V);
  RoundMode v353 = RoundMode::CAST_ROUND;
  SaturationMode v354 = SaturationMode::ON;
  TCVT(v351, v349, v353, v354);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v355 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v38);

  uint64_t v356 = (uint64_t) v24;
  TASSIGN(v355, v356);
  for (int64_t v357 = v43; v357 < v38; v357 += v37) {
    int64_t v358 = (int64_t) ((uint64_t) v357 * (uint64_t) v59);

    int64_t v359 = (int64_t) ((uint64_t) v358 + (uint64_t) v50);

    Tile<TileType::Vec, float, 1, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v360 = Tile<TileType::Vec, float, 1, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v36);

    uint64_t v361 = (uint64_t) v359;
    TASSIGN(v360, v361);

    int64_t v362 = (int64_t) ((uint64_t) v357 * (uint64_t) v13);

    int64_t v363 = (int64_t) ((uint64_t) v362 + (uint64_t) v15);

    Tile<TileType::Vec, float, 1, 32, BLayout::RowMajor, 1, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v364;

    uint64_t v365 = (uint64_t) v363;
    TASSIGN(v364, v365);
    int64_t v366 = (int64_t) ((uint64_t) v357 * (uint64_t) v36);

    int64_t v367 = (int64_t) ((uint64_t) v366 + (uint64_t) v54);

    Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v368 = Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

    uint64_t v369 = (uint64_t) v367;
    TASSIGN(v368, v369);

    int64_t v370 = (int64_t) ((uint64_t) v357 * (uint64_t) v14);

    int64_t v371 = (int64_t) ((uint64_t) v370 + (uint64_t) v17);

    Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 8, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v372;

    uint64_t v373 = (uint64_t) v371;
    TASSIGN(v372, v373);

    Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v374 = Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

    uint64_t v375 = (uint64_t) v25;
    TASSIGN(v374, v375);

    Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v376 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

    uint64_t v377 = (uint64_t) v26;
    TASSIGN(v376, v377);
    pipe_barrier(PIPE_V);
    TGATHER(v376, v364, v372, v374);
    pipe_barrier(PIPE_V);
    uint16_t v378 = static_cast<uint16_t>(v357);
    uint16_t v379 = static_cast<uint16_t>(v43);
    TINSERT(v355, v376, v378, v379);
  }
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v380 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v38);

  uint64_t v381 = (uint64_t) v24;
  TASSIGN(v380, v381);
  v380.SetValidShape(v38, v41);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v382 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v38);

  uint64_t v383 = (uint64_t) v16;
  TASSIGN(v382, v383);
  TADDS(v382, v281, v57);

  Tile<TileType::Vec, int32_t, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v384 = Tile<TileType::Vec, int32_t, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v38);

  uint64_t v385 = (uint64_t) v16;
  TASSIGN(v384, v385);
  pipe_barrier(PIPE_V);
  RoundMode v386 = RoundMode::CAST_ROUND;
  SaturationMode v387 = SaturationMode::ON;
  TCVT(v384, v382, v386, v387);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v388 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v38);

  uint64_t v389 = (uint64_t) v17;
  TASSIGN(v388, v389);
  for (int64_t v390 = v43; v390 < v38; v390 += v37) {
    int64_t v391 = (int64_t) ((uint64_t) v390 * (uint64_t) v59);

    int64_t v392 = (int64_t) ((uint64_t) v391 + (uint64_t) v50);

    Tile<TileType::Vec, float, 1, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v393 = Tile<TileType::Vec, float, 1, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v36);

    uint64_t v394 = (uint64_t) v392;
    TASSIGN(v393, v394);

    int64_t v395 = (int64_t) ((uint64_t) v390 * (uint64_t) v13);

    int64_t v396 = (int64_t) ((uint64_t) v395 + (uint64_t) v15);

    Tile<TileType::Vec, float, 1, 32, BLayout::RowMajor, 1, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v397;

    uint64_t v398 = (uint64_t) v396;
    TASSIGN(v397, v398);
    int64_t v399 = (int64_t) ((uint64_t) v390 * (uint64_t) v36);

    int64_t v400 = (int64_t) ((uint64_t) v399 + (uint64_t) v45);

    Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v401 = Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

    uint64_t v402 = (uint64_t) v400;
    TASSIGN(v401, v402);

    int64_t v403 = (int64_t) ((uint64_t) v390 * (uint64_t) v14);

    int64_t v404 = (int64_t) ((uint64_t) v403 + (uint64_t) v16);

    Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 8, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v405;

    uint64_t v406 = (uint64_t) v404;
    TASSIGN(v405, v406);

    Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v407 = Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

    uint64_t v408 = (uint64_t) v27;
    TASSIGN(v407, v408);

    Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v409 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

    uint64_t v410 = (uint64_t) v26;
    TASSIGN(v409, v410);
    pipe_barrier(PIPE_V);
    TGATHER(v409, v397, v405, v407);
    pipe_barrier(PIPE_V);
    uint16_t v411 = static_cast<uint16_t>(v390);
    uint16_t v412 = static_cast<uint16_t>(v43);
    TINSERT(v388, v409, v411, v412);
  }
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v413 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v38);

  uint64_t v414 = (uint64_t) v17;
  TASSIGN(v413, v414);
  v413.SetValidShape(v38, v41);

  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v415 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v41);

  uint64_t v416 = (uint64_t) v26;
  TASSIGN(v415, v416);

  __gm__ float* v417 = PTOAS__GLOBAL_TENSOR_DATA(v112);

  unsigned v418 = 8;

  pto::Shape<1, 1, 1, 1, 4> v419 = pto::Shape<1, 1, 1, 1, 4>();

  pto::Stride<24, 24, 24, 24, 1> v420 = pto::Stride<24, 24, 24, 24, 1>();

  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 4>, pto::Stride<24, 24, 24, 24, 1>, pto::Layout::ND> v421 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 4>, pto::Stride<24, 24, 24, 24, 1>, pto::Layout::ND>(v417 + v418, v419, v420);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
  TLOAD(v415, v421);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v422 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v41);

  uint64_t v423 = (uint64_t) v28;
  TASSIGN(v422, v423);

  __gm__ float* v424 = PTOAS__GLOBAL_TENSOR_DATA(v112);

  unsigned v425 = 12;

  pto::Shape<1, 1, 1, 1, 4> v426 = pto::Shape<1, 1, 1, 1, 4>();

  pto::Stride<24, 24, 24, 24, 1> v427 = pto::Stride<24, 24, 24, 24, 1>();

  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 4>, pto::Stride<24, 24, 24, 24, 1>, pto::Layout::ND> v428 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 4>, pto::Stride<24, 24, 24, 24, 1>, pto::Layout::ND>(v424 + v425, v426, v427);
  TLOAD(v422, v428);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);

  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v429 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v41);

  uint64_t v430 = (uint64_t) v29;
  TASSIGN(v429, v430);

  __gm__ float* v431 = PTOAS__GLOBAL_TENSOR_DATA(v112);

  unsigned v432 = 16;

  pto::Shape<1, 1, 1, 1, 4> v433 = pto::Shape<1, 1, 1, 1, 4>();

  pto::Stride<24, 24, 24, 24, 1> v434 = pto::Stride<24, 24, 24, 24, 1>();

  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 4>, pto::Stride<24, 24, 24, 24, 1>, pto::Layout::ND> v435 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 4>, pto::Stride<24, 24, 24, 24, 1>, pto::Layout::ND>(v431 + v432, v433, v434);
  TLOAD(v429, v435);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);

  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v436 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v41);

  uint64_t v437 = (uint64_t) v30;
  TASSIGN(v436, v437);

  __gm__ float* v438 = PTOAS__GLOBAL_TENSOR_DATA(v112);

  unsigned v439 = 20;

  pto::Shape<1, 1, 1, 1, 4> v440 = pto::Shape<1, 1, 1, 1, 4>();

  pto::Stride<24, 24, 24, 24, 1> v441 = pto::Stride<24, 24, 24, 24, 1>();

  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 4>, pto::Stride<24, 24, 24, 24, 1>, pto::Layout::ND> v442 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 4>, pto::Stride<24, 24, 24, 24, 1>, pto::Layout::ND>(v438 + v439, v440, v441);
  TLOAD(v436, v442);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v443 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v41);

  uint64_t v444 = (uint64_t) v15;
  TASSIGN(v443, v444);
  TROWEXPANDMUL(v443, v314, v267);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v445 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v41);

  uint64_t v446 = (uint64_t) v15;
  TASSIGN(v445, v446);
  pipe_barrier(PIPE_V);
  TMULS(v445, v443, v10);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v447 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v41);

  uint64_t v448 = (uint64_t) v16;
  TASSIGN(v447, v448);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
  TCOLEXPAND(v447, v415);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v449 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v41);

  uint64_t v450 = (uint64_t) v15;
  TASSIGN(v449, v450);
  pipe_barrier(PIPE_V);
  TADD(v449, v445, v447);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v451 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v41);

  uint64_t v452 = (uint64_t) v16;
  TASSIGN(v451, v452);
  pipe_barrier(PIPE_V);
  TROWEXPANDMUL(v451, v347, v267);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v453 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v41);

  uint64_t v454 = (uint64_t) v16;
  TASSIGN(v453, v454);
  pipe_barrier(PIPE_V);
  TMULS(v453, v451, v10);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v455 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v41);

  uint64_t v456 = (uint64_t) v18;
  TASSIGN(v455, v456);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
  TCOLEXPAND(v455, v422);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v457 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v41);

  uint64_t v458 = (uint64_t) v16;
  TASSIGN(v457, v458);
  pipe_barrier(PIPE_V);
  TADD(v457, v453, v455);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v459 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v41);

  uint64_t v460 = (uint64_t) v18;
  TASSIGN(v459, v460);
  pipe_barrier(PIPE_V);
  TROWEXPANDMUL(v459, v380, v267);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v461 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v41);

  uint64_t v462 = (uint64_t) v18;
  TASSIGN(v461, v462);
  pipe_barrier(PIPE_V);
  TMULS(v461, v459, v10);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v463 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v41);

  uint64_t v464 = (uint64_t) v21;
  TASSIGN(v463, v464);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
  TCOLEXPAND(v463, v429);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v465 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v41);

  uint64_t v466 = (uint64_t) v18;
  TASSIGN(v465, v466);
  pipe_barrier(PIPE_V);
  TADD(v465, v461, v463);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v467 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v41);

  uint64_t v468 = (uint64_t) v21;
  TASSIGN(v467, v468);
  pipe_barrier(PIPE_V);
  TROWEXPANDMUL(v467, v413, v267);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v469 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v41);

  uint64_t v470 = (uint64_t) v21;
  TASSIGN(v469, v470);
  pipe_barrier(PIPE_V);
  TMULS(v469, v467, v10);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v471 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v41);

  uint64_t v472 = (uint64_t) v17;
  TASSIGN(v471, v472);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
  TCOLEXPAND(v471, v436);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v473 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v41);

  uint64_t v474 = (uint64_t) v17;
  TASSIGN(v473, v474);
  pipe_barrier(PIPE_V);
  TADD(v473, v469, v471);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null> v475 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null>(v38, v38);

  uint64_t v476 = (uint64_t) v21;
  TASSIGN(v475, v476);
  pipe_barrier(PIPE_V);
  TFILLPAD(v475, v449);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null> v477 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null>(v38, v38);

  uint64_t v478 = (uint64_t) v16;
  TASSIGN(v477, v478);
  TFILLPAD<pto::TFillPadMode::InPlace>(v477, v457);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null> v479 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null>(v38, v38);

  uint64_t v480 = (uint64_t) v18;
  TASSIGN(v479, v480);
  TFILLPAD<pto::TFillPadMode::InPlace>(v479, v465);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null> v481 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null>(v38, v38);

  uint64_t v482 = (uint64_t) v17;
  TASSIGN(v481, v482);
  TFILLPAD<pto::TFillPadMode::InPlace>(v481, v473);

  Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v483 = Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v59);

  uint64_t v484 = (uint64_t) v15;
  TASSIGN(v483, v484);

  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v485 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v37);

  uint64_t v486 = (uint64_t) v24;
  TASSIGN(v485, v486);
  pipe_barrier(PIPE_V);
  TROWMAX(v485, v475, v483);

  Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v487 = Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v59);

  uint64_t v488 = (uint64_t) v15;
  TASSIGN(v487, v488);

  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v489 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v37);

  uint64_t v490 = (uint64_t) v19;
  TASSIGN(v489, v490);
  pipe_barrier(PIPE_V);
  TROWMAX(v489, v477, v487);

  Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v491 = Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v59);

  uint64_t v492 = (uint64_t) v15;
  TASSIGN(v491, v492);

  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v493 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v37);

  uint64_t v494 = (uint64_t) v26;
  TASSIGN(v493, v494);
  pipe_barrier(PIPE_V);
  TROWMAX(v493, v479, v491);

  Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v495 = Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v59);

  uint64_t v496 = (uint64_t) v15;
  TASSIGN(v495, v496);

  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v497 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v37);

  uint64_t v498 = (uint64_t) v28;
  TASSIGN(v497, v498);
  pipe_barrier(PIPE_V);
  TROWMAX(v497, v481, v495);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null> v499 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null>(v38, v38);

  uint64_t v500 = (uint64_t) v15;
  TASSIGN(v499, v500);
  pipe_barrier(PIPE_V);
  TROWEXPANDSUB(v499, v475, v485);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null> v501 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null>(v38, v38);

  uint64_t v502 = (uint64_t) v21;
  TASSIGN(v501, v502);
  pipe_barrier(PIPE_V);
  TEXP(v501, v499);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null> v503 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null>(v38, v38);

  uint64_t v504 = (uint64_t) v15;
  TASSIGN(v503, v504);
  pipe_barrier(PIPE_V);
  TROWEXPANDSUB(v503, v477, v489);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null> v505 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null>(v38, v38);

  uint64_t v506 = (uint64_t) v16;
  TASSIGN(v505, v506);
  pipe_barrier(PIPE_V);
  TEXP(v505, v503);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null> v507 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null>(v38, v38);

  uint64_t v508 = (uint64_t) v15;
  TASSIGN(v507, v508);
  pipe_barrier(PIPE_V);
  TROWEXPANDSUB(v507, v479, v493);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null> v509 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null>(v38, v38);

  uint64_t v510 = (uint64_t) v18;
  TASSIGN(v509, v510);
  pipe_barrier(PIPE_V);
  TEXP(v509, v507);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null> v511 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null>(v38, v38);

  uint64_t v512 = (uint64_t) v15;
  TASSIGN(v511, v512);
  pipe_barrier(PIPE_V);
  TROWEXPANDSUB(v511, v481, v497);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null> v513 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null>(v38, v38);

  uint64_t v514 = (uint64_t) v17;
  TASSIGN(v513, v514);
  pipe_barrier(PIPE_V);
  TEXP(v513, v511);

  Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v515 = Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v59);

  uint64_t v516 = (uint64_t) v15;
  TASSIGN(v515, v516);

  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v517 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v37);

  uint64_t v518 = (uint64_t) v24;
  TASSIGN(v517, v518);
  pipe_barrier(PIPE_V);
  TROWSUM(v517, v501, v515);

  Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v519 = Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v59);

  uint64_t v520 = (uint64_t) v15;
  TASSIGN(v519, v520);

  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v521 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v37);

  uint64_t v522 = (uint64_t) v19;
  TASSIGN(v521, v522);
  pipe_barrier(PIPE_V);
  TROWSUM(v521, v505, v519);

  Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v523 = Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v59);

  uint64_t v524 = (uint64_t) v15;
  TASSIGN(v523, v524);

  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v525 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v37);

  uint64_t v526 = (uint64_t) v26;
  TASSIGN(v525, v526);
  pipe_barrier(PIPE_V);
  TROWSUM(v525, v509, v523);

  Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v527 = Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v59);

  uint64_t v528 = (uint64_t) v15;
  TASSIGN(v527, v528);

  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v529 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v37);

  uint64_t v530 = (uint64_t) v28;
  TASSIGN(v529, v530);
  pipe_barrier(PIPE_V);
  TROWSUM(v529, v513, v527);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null> v531 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null>(v38, v38);

  uint64_t v532 = (uint64_t) v15;
  TASSIGN(v531, v532);
  pipe_barrier(PIPE_V);
  TROWEXPANDDIV(v531, v501, v517);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null> v533 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null>(v38, v38);

  uint64_t v534 = (uint64_t) v15;
  TASSIGN(v533, v534);
  pipe_barrier(PIPE_V);
  TADDS(v533, v531, v47);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null> v535 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null>(v38, v38);

  uint64_t v536 = (uint64_t) v16;
  TASSIGN(v535, v536);
  TROWEXPANDDIV(v535, v505, v521);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null> v537 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null>(v38, v38);

  uint64_t v538 = (uint64_t) v16;
  TASSIGN(v537, v538);
  pipe_barrier(PIPE_V);
  TADDS(v537, v535, v47);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null> v539 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null>(v38, v38);

  uint64_t v540 = (uint64_t) v18;
  TASSIGN(v539, v540);
  TROWEXPANDDIV(v539, v509, v525);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null> v541 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null>(v38, v38);

  uint64_t v542 = (uint64_t) v18;
  TASSIGN(v541, v542);
  pipe_barrier(PIPE_V);
  TADDS(v541, v539, v47);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null> v543 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null>(v38, v38);

  uint64_t v544 = (uint64_t) v17;
  TASSIGN(v543, v544);
  TROWEXPANDDIV(v543, v513, v529);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null> v545 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null>(v38, v38);

  uint64_t v546 = (uint64_t) v17;
  TASSIGN(v545, v546);
  pipe_barrier(PIPE_V);
  TADDS(v545, v543, v47);
  v533.SetValidShape(v38, v41);
  v537.SetValidShape(v38, v41);
  v541.SetValidShape(v38, v41);
  v545.SetValidShape(v38, v41);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v547 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

  uint64_t v548 = (uint64_t) v15;
  TASSIGN(v547, v548);
  TFILLPAD<pto::TFillPadMode::InPlace>(v547, v533);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v549 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

  uint64_t v550 = (uint64_t) v16;
  TASSIGN(v549, v550);
  TFILLPAD<pto::TFillPadMode::InPlace>(v549, v537);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v551 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

  uint64_t v552 = (uint64_t) v18;
  TASSIGN(v551, v552);
  TFILLPAD<pto::TFillPadMode::InPlace>(v551, v541);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v553 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

  uint64_t v554 = (uint64_t) v17;
  TASSIGN(v553, v554);
  pipe_barrier(PIPE_V);
  TFILLPAD<pto::TFillPadMode::InPlace>(v553, v545);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v555 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

  uint64_t v556 = (uint64_t) v21;
  TASSIGN(v555, v556);
  TADD(v555, v547, v549);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v557 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

  uint64_t v558 = (uint64_t) v24;
  TASSIGN(v557, v558);
  pipe_barrier(PIPE_V);
  TADD(v557, v551, v553);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v559 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

  uint64_t v560 = (uint64_t) v21;
  TASSIGN(v559, v560);
  pipe_barrier(PIPE_V);
  TADD(v559, v555, v557);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v561 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

  uint64_t v562 = (uint64_t) v21;
  TASSIGN(v561, v562);
  pipe_barrier(PIPE_V);
  TADDS(v561, v559, v47);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v563 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

  uint64_t v564 = (uint64_t) v24;
  TASSIGN(v563, v564);
  pipe_barrier(PIPE_V);
  TDIV(v563, v547, v561);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v565 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

  uint64_t v566 = (uint64_t) v19;
  TASSIGN(v565, v566);
  TDIV(v565, v549, v561);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v567 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

  uint64_t v568 = (uint64_t) v18;
  TASSIGN(v567, v568);
  TDIV(v567, v551, v561);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v569 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

  uint64_t v570 = (uint64_t) v17;
  TASSIGN(v569, v570);
  TDIV(v569, v553, v561);
  for (int64_t v571 = v43; v571 < v60; v571 += v61) {

    Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v572 = Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v59);

    uint64_t v573 = (uint64_t) v15;
    TASSIGN(v572, v573);

    Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v574 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v37);

    uint64_t v575 = (uint64_t) v21;
    TASSIGN(v574, v575);
    pipe_barrier(PIPE_V);
    TROWSUM(v574, v563, v572);

    Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v576 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

    uint64_t v577 = (uint64_t) v21;
    TASSIGN(v576, v577);

    Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v578 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

    uint64_t v579 = (uint64_t) v21;
    TASSIGN(v578, v579);
    pipe_barrier(PIPE_V);
    TADDS(v578, v576, v47);

    Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v580 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v37);

    uint64_t v581 = (uint64_t) v21;
    TASSIGN(v580, v581);

    Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v582 = Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v59);

    uint64_t v583 = (uint64_t) v15;
    TASSIGN(v582, v583);

    Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v584 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v37);

    uint64_t v585 = (uint64_t) v26;
    TASSIGN(v584, v585);
    TROWSUM(v584, v565, v582);

    Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v586 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

    uint64_t v587 = (uint64_t) v26;
    TASSIGN(v586, v587);

    Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v588 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

    uint64_t v589 = (uint64_t) v26;
    TASSIGN(v588, v589);
    pipe_barrier(PIPE_V);
    TADDS(v588, v586, v47);

    Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v590 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v37);

    uint64_t v591 = (uint64_t) v26;
    TASSIGN(v590, v591);

    Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v592 = Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v59);

    uint64_t v593 = (uint64_t) v15;
    TASSIGN(v592, v593);

    Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v594 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v37);

    uint64_t v595 = (uint64_t) v28;
    TASSIGN(v594, v595);
    TROWSUM(v594, v567, v592);

    Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v596 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

    uint64_t v597 = (uint64_t) v28;
    TASSIGN(v596, v597);

    Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v598 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

    uint64_t v599 = (uint64_t) v28;
    TASSIGN(v598, v599);
    pipe_barrier(PIPE_V);
    TADDS(v598, v596, v47);

    Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v600 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v37);

    uint64_t v601 = (uint64_t) v28;
    TASSIGN(v600, v601);

    Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v602 = Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v59);

    uint64_t v603 = (uint64_t) v15;
    TASSIGN(v602, v603);

    Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v604 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v37);

    uint64_t v605 = (uint64_t) v29;
    TASSIGN(v604, v605);
    TROWSUM(v604, v569, v602);

    Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v606 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

    uint64_t v607 = (uint64_t) v29;
    TASSIGN(v606, v607);

    Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v608 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

    uint64_t v609 = (uint64_t) v29;
    TASSIGN(v608, v609);
    pipe_barrier(PIPE_V);
    TADDS(v608, v606, v47);

    Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v610 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v37);

    uint64_t v611 = (uint64_t) v29;
    TASSIGN(v610, v611);

    Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v612 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

    uint64_t v613 = (uint64_t) v15;
    TASSIGN(v612, v613);
    TROWEXPANDDIV(v612, v563, v580);

    Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v614 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

    uint64_t v615 = (uint64_t) v21;
    TASSIGN(v614, v615);
    pipe_barrier(PIPE_V);
    TROWEXPANDDIV(v614, v565, v590);

    Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v616 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

    uint64_t v617 = (uint64_t) v26;
    TASSIGN(v616, v617);
    pipe_barrier(PIPE_V);
    TROWEXPANDDIV(v616, v567, v600);

    Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v618 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

    uint64_t v619 = (uint64_t) v28;
    TASSIGN(v618, v619);
    pipe_barrier(PIPE_V);
    TROWEXPANDDIV(v618, v569, v610);

    Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v620 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

    uint64_t v621 = (uint64_t) v29;
    TASSIGN(v620, v621);
    pipe_barrier(PIPE_V);
    TADD(v620, v612, v614);

    Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v622 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

    uint64_t v623 = (uint64_t) v30;
    TASSIGN(v622, v623);
    TADD(v622, v616, v618);

    Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v624 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

    uint64_t v625 = (uint64_t) v29;
    TASSIGN(v624, v625);
    pipe_barrier(PIPE_V);
    TADD(v624, v620, v622);

    Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v626 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

    uint64_t v627 = (uint64_t) v29;
    TASSIGN(v626, v627);
    pipe_barrier(PIPE_V);
    TADDS(v626, v624, v47);

    Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v628 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

    uint64_t v629 = (uint64_t) v15;
    TASSIGN(v628, v629);
    pipe_barrier(PIPE_V);
    TDIV(v628, v612, v626);

    Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v630 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

    uint64_t v631 = (uint64_t) v21;
    TASSIGN(v630, v631);
    TDIV(v630, v614, v626);

    Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v632 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

    uint64_t v633 = (uint64_t) v26;
    TASSIGN(v632, v633);
    TDIV(v632, v616, v626);

    Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v634 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

    uint64_t v635 = (uint64_t) v28;
    TASSIGN(v634, v635);
    TDIV(v634, v618, v626);

    Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v636 = Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v59);

    uint64_t v637 = (uint64_t) v16;
    TASSIGN(v636, v637);

    Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v638 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v37);

    uint64_t v639 = (uint64_t) v31;
    TASSIGN(v638, v639);
    pipe_barrier(PIPE_V);
    TROWSUM(v638, v628, v636);

    Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v640 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

    uint64_t v641 = (uint64_t) v31;
    TASSIGN(v640, v641);

    Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v642 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

    uint64_t v643 = (uint64_t) v31;
    TASSIGN(v642, v643);
    pipe_barrier(PIPE_V);
    TADDS(v642, v640, v47);

    Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v644 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v37);

    uint64_t v645 = (uint64_t) v31;
    TASSIGN(v644, v645);

    Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v646 = Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v59);

    uint64_t v647 = (uint64_t) v16;
    TASSIGN(v646, v647);

    Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v648 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v37);

    uint64_t v649 = (uint64_t) v32;
    TASSIGN(v648, v649);
    TROWSUM(v648, v630, v646);

    Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v650 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

    uint64_t v651 = (uint64_t) v32;
    TASSIGN(v650, v651);

    Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v652 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

    uint64_t v653 = (uint64_t) v32;
    TASSIGN(v652, v653);
    pipe_barrier(PIPE_V);
    TADDS(v652, v650, v47);

    Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v654 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v37);

    uint64_t v655 = (uint64_t) v32;
    TASSIGN(v654, v655);

    Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v656 = Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v59);

    uint64_t v657 = (uint64_t) v16;
    TASSIGN(v656, v657);

    Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v658 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v37);

    uint64_t v659 = (uint64_t) v33;
    TASSIGN(v658, v659);
    TROWSUM(v658, v632, v656);

    Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v660 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

    uint64_t v661 = (uint64_t) v33;
    TASSIGN(v660, v661);

    Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v662 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

    uint64_t v663 = (uint64_t) v33;
    TASSIGN(v662, v663);
    pipe_barrier(PIPE_V);
    TADDS(v662, v660, v47);

    Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v664 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v37);

    uint64_t v665 = (uint64_t) v33;
    TASSIGN(v664, v665);

    Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v666 = Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v59);

    uint64_t v667 = (uint64_t) v16;
    TASSIGN(v666, v667);

    Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v668 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v37);

    uint64_t v669 = (uint64_t) v34;
    TASSIGN(v668, v669);
    TROWSUM(v668, v634, v666);

    Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v670 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

    uint64_t v671 = (uint64_t) v34;
    TASSIGN(v670, v671);

    Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v672 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

    uint64_t v673 = (uint64_t) v34;
    TASSIGN(v672, v673);
    pipe_barrier(PIPE_V);
    TADDS(v672, v670, v47);

    Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v674 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v37);

    uint64_t v675 = (uint64_t) v34;
    TASSIGN(v674, v675);

    Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v676 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

    uint64_t v677 = (uint64_t) v16;
    TASSIGN(v676, v677);
    TROWEXPANDDIV(v676, v628, v644);

    Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v678 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

    uint64_t v679 = (uint64_t) v31;
    TASSIGN(v678, v679);
    pipe_barrier(PIPE_V);
    TROWEXPANDDIV(v678, v630, v654);

    Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v680 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

    uint64_t v681 = (uint64_t) v32;
    TASSIGN(v680, v681);
    pipe_barrier(PIPE_V);
    TROWEXPANDDIV(v680, v632, v664);

    Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v682 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

    uint64_t v683 = (uint64_t) v33;
    TASSIGN(v682, v683);
    pipe_barrier(PIPE_V);
    TROWEXPANDDIV(v682, v634, v674);

    Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v684 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

    uint64_t v685 = (uint64_t) v34;
    TASSIGN(v684, v685);
    pipe_barrier(PIPE_V);
    TADD(v684, v676, v678);

    Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v686 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

    uint64_t v687 = (uint64_t) v35;
    TASSIGN(v686, v687);
    TADD(v686, v680, v682);

    Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v688 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

    uint64_t v689 = (uint64_t) v34;
    TASSIGN(v688, v689);
    pipe_barrier(PIPE_V);
    TADD(v688, v684, v686);

    Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v690 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

    uint64_t v691 = (uint64_t) v34;
    TASSIGN(v690, v691);
    pipe_barrier(PIPE_V);
    TADDS(v690, v688, v47);

    Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v692 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

    uint64_t v693 = (uint64_t) v24;
    TASSIGN(v692, v693);
    pipe_barrier(PIPE_V);
    TDIV(v692, v676, v690);

    Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v694 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

    uint64_t v695 = (uint64_t) v19;
    TASSIGN(v694, v695);
    TDIV(v694, v678, v690);

    Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v696 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

    uint64_t v697 = (uint64_t) v18;
    TASSIGN(v696, v697);
    TDIV(v696, v680, v690);

    Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v698 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

    uint64_t v699 = (uint64_t) v17;
    TASSIGN(v698, v699);
    TDIV(v698, v682, v690);
  }

  Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v700 = Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v59);

  uint64_t v701 = (uint64_t) v15;
  TASSIGN(v700, v701);

  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v702 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v37);

  uint64_t v703 = (uint64_t) v16;
  TASSIGN(v702, v703);
  pipe_barrier(PIPE_V);
  TROWSUM(v702, v563, v700);

  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v704 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

  uint64_t v705 = (uint64_t) v16;
  TASSIGN(v704, v705);

  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v706 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

  uint64_t v707 = (uint64_t) v16;
  TASSIGN(v706, v707);
  pipe_barrier(PIPE_V);
  TADDS(v706, v704, v47);

  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v708 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v37);

  uint64_t v709 = (uint64_t) v16;
  TASSIGN(v708, v709);

  Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v710 = Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v59);

  uint64_t v711 = (uint64_t) v15;
  TASSIGN(v710, v711);

  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v712 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v37);

  uint64_t v713 = (uint64_t) v21;
  TASSIGN(v712, v713);
  TROWSUM(v712, v565, v710);

  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v714 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

  uint64_t v715 = (uint64_t) v21;
  TASSIGN(v714, v715);

  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v716 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

  uint64_t v717 = (uint64_t) v21;
  TASSIGN(v716, v717);
  pipe_barrier(PIPE_V);
  TADDS(v716, v714, v47);

  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v718 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v37);

  uint64_t v719 = (uint64_t) v21;
  TASSIGN(v718, v719);

  Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v720 = Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v59);

  uint64_t v721 = (uint64_t) v15;
  TASSIGN(v720, v721);

  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v722 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v37);

  uint64_t v723 = (uint64_t) v26;
  TASSIGN(v722, v723);
  TROWSUM(v722, v567, v720);

  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v724 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

  uint64_t v725 = (uint64_t) v26;
  TASSIGN(v724, v725);

  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v726 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

  uint64_t v727 = (uint64_t) v26;
  TASSIGN(v726, v727);
  pipe_barrier(PIPE_V);
  TADDS(v726, v724, v47);

  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v728 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v37);

  uint64_t v729 = (uint64_t) v26;
  TASSIGN(v728, v729);

  Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v730 = Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v59);

  uint64_t v731 = (uint64_t) v15;
  TASSIGN(v730, v731);

  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v732 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v37);

  uint64_t v733 = (uint64_t) v28;
  TASSIGN(v732, v733);
  TROWSUM(v732, v569, v730);

  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v734 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

  uint64_t v735 = (uint64_t) v28;
  TASSIGN(v734, v735);

  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v736 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v38);

  uint64_t v737 = (uint64_t) v28;
  TASSIGN(v736, v737);
  pipe_barrier(PIPE_V);
  TADDS(v736, v734, v47);

  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v738 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v37);

  uint64_t v739 = (uint64_t) v28;
  TASSIGN(v738, v739);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v740 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

  uint64_t v741 = (uint64_t) v15;
  TASSIGN(v740, v741);
  TROWEXPANDDIV(v740, v563, v708);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v742 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

  uint64_t v743 = (uint64_t) v16;
  TASSIGN(v742, v743);
  pipe_barrier(PIPE_V);
  TROWEXPANDDIV(v742, v565, v718);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v744 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

  uint64_t v745 = (uint64_t) v18;
  TASSIGN(v744, v745);
  TROWEXPANDDIV(v744, v567, v728);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v746 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

  uint64_t v747 = (uint64_t) v17;
  TASSIGN(v746, v747);
  TROWEXPANDDIV(v746, v569, v738);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v748 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

  uint64_t v749 = (uint64_t) v21;
  TASSIGN(v748, v749);
  pipe_barrier(PIPE_V);
  TADD(v748, v740, v742);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v750 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

  uint64_t v751 = (uint64_t) v24;
  TASSIGN(v750, v751);
  TADD(v750, v744, v746);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v752 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

  uint64_t v753 = (uint64_t) v21;
  TASSIGN(v752, v753);
  pipe_barrier(PIPE_V);
  TADD(v752, v748, v750);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v754 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

  uint64_t v755 = (uint64_t) v21;
  TASSIGN(v754, v755);
  pipe_barrier(PIPE_V);
  TADDS(v754, v752, v47);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v756 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

  uint64_t v757 = (uint64_t) v15;
  TASSIGN(v756, v757);
  pipe_barrier(PIPE_V);
  TDIV(v756, v740, v754);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v758 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

  uint64_t v759 = (uint64_t) v16;
  TASSIGN(v758, v759);
  TDIV(v758, v742, v754);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v760 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

  uint64_t v761 = (uint64_t) v18;
  TASSIGN(v760, v761);
  TDIV(v760, v744, v754);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v762 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

  uint64_t v763 = (uint64_t) v17;
  TASSIGN(v762, v763);
  TDIV(v762, v746, v754);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v764 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

  uint64_t v765 = (uint64_t) v15;
  TASSIGN(v764, v765);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v766 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

  uint64_t v767 = (uint64_t) v16;
  TASSIGN(v766, v767);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v768 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

  uint64_t v769 = (uint64_t) v18;
  TASSIGN(v768, v769);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v770 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v38, v38);

  uint64_t v771 = (uint64_t) v17;
  TASSIGN(v770, v771);
  v764.SetValidShape(v147, v41);
  v766.SetValidShape(v147, v41);
  v768.SetValidShape(v147, v41);
  v770.SetValidShape(v147, v41);

  const int64_t v772 = 0;

  __gm__ float* v773 = PTOAS__GLOBAL_TENSOR_DATA(v120);

  const int64_t v774 = 1;

  const int64_t v775 = 1;

  const int64_t v776 = 1;

  int64_t v777 = v147 * v42;

  int64_t v778 = v776 * v777;

  pto::Shape<1, 1, 1, -1, 4> v779 = pto::Shape<1, 1, 1, -1, 4>(v774, v775, v776, v147, v41);

  pto::Stride<-1, -1, -1, -1, -1> v780 = pto::Stride<-1, -1, -1, -1, -1>(v775 * v778, v778, v777, v42, v37);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, 4>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v781 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, 4>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v773 + (v772 + v125 * v42 + v43 * v37), v779, v780);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
  TSTORE(v781, v764);

  const int64_t v782 = 0;

  __gm__ float* v783 = PTOAS__GLOBAL_TENSOR_DATA(v120);

  const int64_t v784 = 1;

  const int64_t v785 = 1;

  const int64_t v786 = 1;

  int64_t v787 = v147 * v42;

  int64_t v788 = v786 * v787;

  pto::Shape<1, 1, 1, -1, 4> v789 = pto::Shape<1, 1, 1, -1, 4>(v784, v785, v786, v147, v41);

  pto::Stride<-1, -1, -1, -1, -1> v790 = pto::Stride<-1, -1, -1, -1, -1>(v785 * v788, v788, v787, v42, v37);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, 4>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v791 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, 4>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v783 + (v782 + v125 * v42 + v41 * v37), v789, v790);
  pipe_barrier(PIPE_MTE3);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
  TSTORE(v791, v766);

  const int64_t v792 = 0;

  __gm__ float* v793 = PTOAS__GLOBAL_TENSOR_DATA(v120);

  const int64_t v794 = 1;

  const int64_t v795 = 1;

  const int64_t v796 = 1;

  int64_t v797 = v147 * v42;

  int64_t v798 = v796 * v797;

  pto::Shape<1, 1, 1, -1, 4> v799 = pto::Shape<1, 1, 1, -1, 4>(v794, v795, v796, v147, v41);

  pto::Stride<-1, -1, -1, -1, -1> v800 = pto::Stride<-1, -1, -1, -1, -1>(v795 * v798, v798, v797, v42, v37);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, 4>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v801 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, 4>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v793 + (v792 + v125 * v42 + v38 * v37), v799, v800);
  pipe_barrier(PIPE_MTE3);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
  TSTORE(v801, v768);

  const int64_t v802 = 0;

  __gm__ float* v803 = PTOAS__GLOBAL_TENSOR_DATA(v120);

  const int64_t v804 = 1;

  const int64_t v805 = 1;

  const int64_t v806 = 1;

  int64_t v807 = v147 * v42;

  int64_t v808 = v806 * v807;

  pto::Shape<1, 1, 1, -1, 4> v809 = pto::Shape<1, 1, 1, -1, 4>(v804, v805, v806, v147, v41);

  pto::Stride<-1, -1, -1, -1, -1> v810 = pto::Stride<-1, -1, -1, -1, -1>(v805 * v808, v808, v807, v42, v37);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, 4>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v811 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, 4>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v803 + (v802 + v125 * v42 + v58 * v37), v809, v810);
  pipe_barrier(PIPE_MTE3);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
  TSTORE(v811, v770);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  #endif // __DAV_VEC__

  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}

}
namespace norm {

template <typename Tensor>
static __aicore__ inline auto PTOAS__GLOBAL_TENSOR_DATA(Tensor &tensor)
    -> decltype(tensor.data()) {
  return tensor.data();
}

enum class PTOAutoSyncTailMode : int {
  kBarrierAll = 0,
  kSetWaitMte3ToSEvent0 = 1,
};

static __aicore__ inline void ptoas_auto_sync_tail(
    PTOAutoSyncTailMode mode = PTOAutoSyncTailMode::kBarrierAll) {
  switch (mode) {
  case PTOAutoSyncTailMode::kSetWaitMte3ToSEvent0:
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    break;
  case PTOAutoSyncTailMode::kBarrierAll:
  default:
    pipe_barrier(PIPE_ALL);
    break;
  }
}

template <typename Ptr>
static __aicore__ inline void PTOAS__DCCI_SINGLE_CACHE_LINE(Ptr ptr) {
  dcci((__gm__ void*)ptr, cache_line_t::SINGLE_CACHE_LINE);
}

static __aicore__ void hc_mix_ffn_norm(__gm__ float* v1, __gm__ float* v2, __gm__ float* v3, __gm__ float* v4, __gm__ float* v5, __gm__ bfloat16_t* v6, __gm__ float* v7, __gm__ float* v8, __gm__ float* v9, __gm__ int8_t* v10, int64_t v11, int64_t v12, int32_t v13, int32_t v14, float &inv_cache) {
  using T = float;

  #if defined(__DAV_VEC__)
  set_mask_norm();
  set_vector_mask(-1, -1);

  const int64_t v15 = 16416;
  const int64_t v16 = 32;

  const int64_t v17 = 32800;

  const int64_t v18 = 0;

  const int64_t v19 = 49184;
  const int64_t v20 = 32;

  const int64_t v21 = 1;

  const int64_t v22 = 8;

  const int64_t v23 = 3;

  const int64_t v24 = 24;

  const int64_t v25 = 6;

  const int64_t v26 = 16384;

  const int64_t v27 = 4096;

  const int64_t v28 = 16;

  const int64_t v29 = 0;

  const float v30 = 0.0f;

  const float v31 = 6.10351563E-5f;

  const float v32 = 9.99999997E-7f;

  const float v33 = 1.0f;

  const int64_t v34 = 2;

  const int64_t v35 = 512;

  const float v36 = 2.44140625E-4f;

  const float v37 = 9.99999974E-5f;

  const float v38 = 127.0f;

  const float v39 = 0.00787401571f;

  int64_t v40 = (int64_t) ((uint64_t) v12 * (uint64_t) v22);

  const int64_t v41 = 1;

  const int64_t v42 = 1;

  const int64_t v43 = 1;

  int64_t v44 = v40 * v20;

  int64_t v45 = v43 * v44;

  pto::Shape<1, 1, 1, -1, -1> v46 = pto::Shape<1, 1, 1, -1, -1>(v41, v42, v43, v40, v20);

  pto::Stride<-1, -1, -1, -1, -1> v47 = pto::Stride<-1, -1, -1, -1, -1>(v42 * v45, v45, v44, v20, v21);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v48 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v46, v47);

  const int64_t v49 = 1;

  const int64_t v50 = 0;

  int64_t v51 = v12 / v22;

  bool v52 = v12 < v50;

  bool v53 = v22 < v50;

  bool v54 = v52 == v53;

  int64_t v55 = v12 % v22 != v50 && v52 != v53 ? v51 - v49 : v51;

  int64_t v56 = (int64_t) ((uint64_t) v55 * (uint64_t) v20);

  const int64_t v57 = 1;

  const int64_t v58 = 1;

  const int64_t v59 = 1;

  int64_t v60 = v56 * v22;

  int64_t v61 = v59 * v60;

  pto::Shape<1, 1, 1, -1, -1> v62 = pto::Shape<1, 1, 1, -1, -1>(v57, v58, v59, v56, v22);

  pto::Stride<-1, -1, -1, -1, -1> v63 = pto::Stride<-1, -1, -1, -1, -1>(v58 * v61, v61, v60, v22, v21);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v64 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v62, v63);

  const int64_t v65 = 1;

  const int64_t v66 = 1;

  const int64_t v67 = 1;

  const int64_t v68 = 1;

  int64_t v69 = v24 * v21;

  int64_t v70 = v68 * v69;

  int64_t v71 = v67 * v70;

  pto::Shape<1, 1, 1, 1, -1> v72 = pto::Shape<1, 1, 1, 1, -1>(v65, v66, v67, v68, v24);

  pto::Stride<-1, -1, -1, -1, -1> v73 = pto::Stride<-1, -1, -1, -1, -1>(v66 * v71, v71, v70, v69, v21);

  GlobalTensor<float, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v74 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v4, v72, v73);

  const int64_t v75 = 1;

  const int64_t v76 = 1;

  const int64_t v77 = 1;

  int64_t v78 = v25 * v26;

  int64_t v79 = v77 * v78;

  pto::Shape<1, 1, 1, -1, -1> v80 = pto::Shape<1, 1, 1, -1, -1>(v75, v76, v77, v25, v26);

  pto::Stride<-1, -1, -1, -1, -1> v81 = pto::Stride<-1, -1, -1, -1, -1>(v76 * v79, v79, v78, v26, v21);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v82 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v5, v80, v81);

  const int64_t v83 = 1;

  const int64_t v84 = 1;

  const int64_t v85 = 1;

  int64_t v86 = v21 * v27;

  int64_t v87 = v85 * v86;

  pto::Shape<1, 1, 1, -1, -1> v88 = pto::Shape<1, 1, 1, -1, -1>(v83, v84, v85, v21, v27);

  pto::Stride<-1, -1, -1, -1, -1> v89 = pto::Stride<-1, -1, -1, -1, -1>(v84 * v87, v87, v86, v27, v21);

  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v90 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v6, v88, v89);

  const int64_t v91 = 1;

  const int64_t v92 = 1;

  const int64_t v93 = 1;

  int64_t v94 = v28 * v27;

  int64_t v95 = v93 * v94;

  pto::Shape<1, 1, 1, -1, -1> v96 = pto::Shape<1, 1, 1, -1, -1>(v91, v92, v93, v28, v27);

  pto::Stride<-1, -1, -1, -1, -1> v97 = pto::Stride<-1, -1, -1, -1, -1>(v92 * v95, v95, v94, v27, v21);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v98 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v7, v96, v97);

  const int64_t v99 = 1;

  const int64_t v100 = 1;

  const int64_t v101 = 1;

  int64_t v102 = v28 * v21;

  int64_t v103 = v101 * v102;

  pto::Shape<1, 1, 1, -1, -1> v104 = pto::Shape<1, 1, 1, -1, -1>(v99, v100, v101, v28, v21);

  pto::Stride<-1, -1, -1, -1, -1> v105 = pto::Stride<-1, -1, -1, -1, -1>(v100 * v103, v103, v102, v21, v28);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::DN> v106 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::DN>(v8, v104, v105);

  const int64_t v107 = 1;

  const int64_t v108 = 1;

  const int64_t v109 = 1;

  int64_t v110 = v25 * v21;

  int64_t v111 = v109 * v110;

  pto::Shape<1, 1, 1, -1, -1> v112 = pto::Shape<1, 1, 1, -1, -1>(v107, v108, v109, v25, v21);

  pto::Stride<-1, -1, -1, -1, -1> v113 = pto::Stride<-1, -1, -1, -1, -1>(v108 * v111, v111, v110, v21, v25);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::DN> v114 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::DN>(v9, v112, v113);

  const int64_t v115 = 1;

  const int64_t v116 = 1;

  const int64_t v117 = 1;

  int64_t v118 = v25 * v27;

  int64_t v119 = v117 * v118;

  pto::Shape<1, 1, 1, -1, -1> v120 = pto::Shape<1, 1, 1, -1, -1>(v115, v116, v117, v25, v27);

  pto::Stride<-1, -1, -1, -1, -1> v121 = pto::Stride<-1, -1, -1, -1, -1>(v116 * v119, v119, v118, v27, v21);

  GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v122 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v10, v120, v121);

  int64_t v123 = (int64_t) v13;

  const int64_t v124 = 1;

  const int64_t v125 = 0;

  int64_t v126 = v123 / v22;

  bool v127 = v123 < v125;

  bool v128 = v22 < v125;

  bool v129 = v127 == v128;

  int64_t v130 = v123 % v22 != v125 && v127 != v128 ? v126 - v124 : v126;

  int64_t v131 = (int64_t) ((uint64_t) v130 * (uint64_t) v22);

  const int64_t v132 = 1;

  const int64_t v133 = 0;

  int64_t v134 = v131 / v22;

  bool v135 = v131 < v133;

  bool v136 = v22 < v133;

  bool v137 = v135 == v136;

  int64_t v138 = v131 % v22 != v133 && v135 != v136 ? v134 - v132 : v134;

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v139 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v22);

  uint64_t v140 = (uint64_t) v15;
  TASSIGN(v139, v140);

  int64_t v141 = v131 < v29 ? v29 : v131;

  __gm__ float* v142 = PTOAS__GLOBAL_TENSOR_DATA(v48);

  const int64_t v143 = 0;

  const int64_t v144 = 32;

  pto::Shape<1, 1, 1, 8, 8> v145 = pto::Shape<1, 1, 1, 8, 8>();

  pto::Stride<256, 256, 256, 32, 1> v146 = pto::Stride<256, 256, 256, 32, 1>();

  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 8>, pto::Stride<256, 256, 256, 32, 1>, pto::Layout::ND> v147 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 8>, pto::Stride<256, 256, 256, 32, 1>, pto::Layout::ND>(v142 + (v143 + v141 * v144), v145, v146);
  // Eight rank-local HC mix fragments are independent loads. Keep their
  // original left-to-right FP32 sum and queue the independent DMA first.
  constexpr uint64_t MixLoads = 163840;
  ordered_rsag::Ub<float,8,8> mix_fragment(8,8);
  TLOAD(v139, v147);
  for (int chunk=1; chunk<8; ++chunk) {
    TASSIGN(mix_fragment, MixLoads + (chunk-1)*256);
    ordered_rsag::Gm<float,8,8,32> fragment(v142+(v141+chunk*v11)*32);
    TLOAD(mix_fragment, fragment);
  }
  Tile<TileType::Vec, float, 32, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v162(v20, v22);
  TASSIGN(v162, uint64_t{32});

  int64_t v164 = (int64_t) ((uint64_t) v138 * (uint64_t) v20);

  int64_t v165 = v164 < v29 ? v29 : v164;

  __gm__ float* v166 = PTOAS__GLOBAL_TENSOR_DATA(v64);

  const int64_t v167 = 0;

  const int64_t v168 = 8;

  pto::Shape<1, 1, 1, 32, 8> v169 = pto::Shape<1, 1, 1, 32, 8>();

  pto::Stride<256, 256, 256, 8, 1> v170 = pto::Stride<256, 256, 256, 8, 1>();

  GlobalTensor<float, pto::Shape<1, 1, 1, 32, 8>, pto::Stride<256, 256, 256, 8, 1>, pto::Layout::ND> v171 = GlobalTensor<float, pto::Shape<1, 1, 1, 32, 8>, pto::Stride<256, 256, 256, 8, 1>, pto::Layout::ND>(v166 + (v167 + v165 * v168), v169, v170);
  TLOAD(v162, v171);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v172 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v22);

  uint64_t v173 = (uint64_t) v17;
  TASSIGN(v172, v173);
  TEXPANDS(v172, v30);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
  for (int chunk=1; chunk<8; ++chunk) {
    TASSIGN(mix_fragment, MixLoads + (chunk-1)*256);
    pipe_barrier(PIPE_V);
    TADD(v139, v139, mix_fragment);
  }
  for (int64_t v174 = v29; v174 < v20; v174 += v21) {
    int64_t v175 = (int64_t) ((uint64_t) v174 * (uint64_t) v20);

    int64_t v176 = (int64_t) ((uint64_t) v175 + (uint64_t) v20);

    Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v177 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v22);

    uint64_t v178 = (uint64_t) v176;
    TASSIGN(v177, v178);

    int64_t v179 = (int64_t) ((uint64_t) v174 * (uint64_t) v16);

    int64_t v180 = (int64_t) ((uint64_t) v179 + (uint64_t) v16);

    Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, 8, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v181;

    uint64_t v182 = (uint64_t) v180;
    TASSIGN(v181, v182);

    Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v183 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v22);

    uint64_t v184 = (uint64_t) v17;
    TASSIGN(v183, v184);
    pipe_barrier(PIPE_V);
    TADD(v183, v172, v181);
  }

  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v185 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v22);

  uint64_t v186 = (uint64_t) v16;
  TASSIGN(v185, v186);
  pipe_barrier(PIPE_V);
  TMULS(v185, v172, v31);

  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v187 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v22);

  uint64_t v188 = (uint64_t) v16;
  TASSIGN(v187, v188);
  pipe_barrier(PIPE_V);
  TADDS(v187, v185, v32);

  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v189 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v22);

  uint64_t v190 = (uint64_t) v18;
  TASSIGN(v189, v190);

  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v191 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v22);

  uint64_t v192 = (uint64_t) v17;
  TASSIGN(v191, v192);
  pipe_barrier(PIPE_V);
  TRSQRT<pto::RsqrtAlgorithm::HIGH_PRECISION>(v191, v187, v189);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);

  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v193 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v21);

  uint64_t v194 = (uint64_t) v17;
  TASSIGN(v193, v194);

  float v195 = (v3)[v29];

  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v196 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v22);

  uint64_t v197 = (uint64_t) v18;
  TASSIGN(v196, v197);

  __gm__ float* v198 = PTOAS__GLOBAL_TENSOR_DATA(v74);

  pto::Shape<1, 1, 1, 1, 8> v199 = pto::Shape<1, 1, 1, 1, 8>();

  pto::Stride<8, 8, 8, 8, 1> v200 = pto::Stride<8, 8, 8, 8, 1>();

  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8>, pto::Stride<8, 8, 8, 8, 1>, pto::Layout::ND> v201 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8>, pto::Stride<8, 8, 8, 8, 1>, pto::Layout::ND>(v198, v199, v200);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
  TLOAD(v196, v201);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v202 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v22);

  uint64_t v203 = (uint64_t) v18;
  TASSIGN(v202, v203);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v204 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v22);

  uint64_t v205 = (uint64_t) v15;
  TASSIGN(v204, v205);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, 8, 8, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v206;

  uint64_t v207 = (uint64_t) v15;
  TASSIGN(v206, v207);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v208 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v22);

  uint64_t v209 = (uint64_t) v16;
  TASSIGN(v208, v209);
  pipe_barrier(PIPE_V);
  TROWEXPANDMUL(v208, v206, v193);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v210 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v22);

  uint64_t v211 = (uint64_t) v16;
  TASSIGN(v210, v211);
  pipe_barrier(PIPE_V);
  TMULS(v210, v208, v195);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v212 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v22);

  uint64_t v213 = (uint64_t) v15;
  TASSIGN(v212, v213);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
  TCOLEXPAND(v212, v202);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v214 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v22);

  uint64_t v215 = (uint64_t) v16;
  TASSIGN(v214, v215);
  pipe_barrier(PIPE_V);
  TADD(v214, v210, v212);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v216 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v22);

  uint64_t v217 = (uint64_t) v16;
  TASSIGN(v216, v217);
  pipe_barrier(PIPE_V);
  TNEG(v216, v214);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v218 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v22);

  uint64_t v219 = (uint64_t) v16;
  TASSIGN(v218, v219);
  pipe_barrier(PIPE_V);
  TEXP(v218, v216);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v220 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v22);

  uint64_t v221 = (uint64_t) v16;
  TASSIGN(v220, v221);
  pipe_barrier(PIPE_V);
  TADDS(v220, v218, v33);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v222 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v22);

  uint64_t v223 = (uint64_t) v15;
  TASSIGN(v222, v223);
  pipe_barrier(PIPE_V);
  TRECIP(v222, v220);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v224 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v22);

  uint64_t v225 = (uint64_t) v16;
  TASSIGN(v224, v225);
  pipe_barrier(PIPE_V);
  TADDS(v224, v222, v32);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);

  int64_t v226 = (int64_t) ((uint64_t) v123 - (uint64_t) v131);

  int64_t v227 = (int64_t) ((uint64_t) v226 * (uint64_t) v22);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

  float v228 = v224.GetValue(v227);

  float v229 = v224.GetValue((int64_t) ((uint64_t) v227 + (uint64_t) v21));

  float v230 = v224.GetValue((int64_t) ((uint64_t) v227 + (uint64_t) v34));

  float v231 = v224.GetValue((int64_t) ((uint64_t) v227 + (uint64_t) v23));
  set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);

  Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v232 = Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v27);

  uint64_t v233 = (uint64_t) v16;
  TASSIGN(v232, v233);

  int64_t v234 = v123 < v29 ? v29 : v123;

  __gm__ float* v235 = PTOAS__GLOBAL_TENSOR_DATA(v82);

  const int64_t v236 = 0;

  const int64_t v237 = 16384;

  pto::Shape<1, 1, 1, 1, 4096> v238 = pto::Shape<1, 1, 1, 1, 4096>();

  pto::Stride<16384, 16384, 16384, 16384, 1> v239 = pto::Stride<16384, 16384, 16384, 16384, 1>();

  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<16384, 16384, 16384, 16384, 1>, pto::Layout::ND> v240 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<16384, 16384, 16384, 16384, 1>, pto::Layout::ND>(v235 + (v236 + v234 * v237), v238, v239);
  wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
  TLOAD(v232, v240);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

  Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v241 = Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v27);

  uint64_t v242 = (uint64_t) v16;
  TASSIGN(v241, v242);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
  TMULS(v241, v232, v228);

  Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v243 = Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v27);

  uint64_t v244 = (uint64_t) v15;
  TASSIGN(v243, v244);

  __gm__ float* v245 = PTOAS__GLOBAL_TENSOR_DATA(v82);

  const int64_t v246 = 4096;

  const int64_t v247 = 16384;

  pto::Shape<1, 1, 1, 1, 4096> v248 = pto::Shape<1, 1, 1, 1, 4096>();

  pto::Stride<16384, 16384, 16384, 16384, 1> v249 = pto::Stride<16384, 16384, 16384, 16384, 1>();

  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<16384, 16384, 16384, 16384, 1>, pto::Layout::ND> v250 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<16384, 16384, 16384, 16384, 1>, pto::Layout::ND>(v245 + (v246 + v234 * v247), v248, v249);
  TLOAD(v243, v250);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);

  Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v251 = Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v27);

  uint64_t v252 = (uint64_t) v15;
  TASSIGN(v251, v252);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
  TMULS(v251, v243, v229);

  Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v253 = Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v27);

  uint64_t v254 = (uint64_t) v16;
  TASSIGN(v253, v254);
  pipe_barrier(PIPE_V);
  TADD(v253, v241, v251);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);

  Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v255 = Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v27);

  uint64_t v256 = (uint64_t) v15;
  TASSIGN(v255, v256);

  __gm__ float* v257 = PTOAS__GLOBAL_TENSOR_DATA(v82);

  const int64_t v258 = 8192;

  const int64_t v259 = 16384;

  pto::Shape<1, 1, 1, 1, 4096> v260 = pto::Shape<1, 1, 1, 1, 4096>();

  pto::Stride<16384, 16384, 16384, 16384, 1> v261 = pto::Stride<16384, 16384, 16384, 16384, 1>();

  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<16384, 16384, 16384, 16384, 1>, pto::Layout::ND> v262 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<16384, 16384, 16384, 16384, 1>, pto::Layout::ND>(v257 + (v258 + v234 * v259), v260, v261);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
  TLOAD(v255, v262);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);

  Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v263 = Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v27);

  uint64_t v264 = (uint64_t) v15;
  TASSIGN(v263, v264);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
  TMULS(v263, v255, v230);

  Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v265 = Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v27);

  uint64_t v266 = (uint64_t) v17;
  TASSIGN(v265, v266);

  __gm__ float* v267 = PTOAS__GLOBAL_TENSOR_DATA(v82);

  const int64_t v268 = 12288;

  const int64_t v269 = 16384;

  pto::Shape<1, 1, 1, 1, 4096> v270 = pto::Shape<1, 1, 1, 1, 4096>();

  pto::Stride<16384, 16384, 16384, 16384, 1> v271 = pto::Stride<16384, 16384, 16384, 16384, 1>();

  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<16384, 16384, 16384, 16384, 1>, pto::Layout::ND> v272 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<16384, 16384, 16384, 16384, 1>, pto::Layout::ND>(v267 + (v268 + v234 * v269), v270, v271);
  TLOAD(v265, v272);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);

  Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v273 = Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v27);

  uint64_t v274 = (uint64_t) v17;
  TASSIGN(v273, v274);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
  TMULS(v273, v265, v231);

  Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v275 = Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v27);

  uint64_t v276 = (uint64_t) v15;
  TASSIGN(v275, v276);
  pipe_barrier(PIPE_V);
  TADD(v275, v263, v273);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);

  Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v277 = Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v27);

  uint64_t v278 = (uint64_t) v16;
  TASSIGN(v277, v278);
  pipe_barrier(PIPE_V);
  TADD(v277, v253, v275);

  Tile<TileType::Vec, bfloat16_t, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v279 = Tile<TileType::Vec, bfloat16_t, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v27);

  uint64_t v280 = (uint64_t) v15;
  TASSIGN(v279, v280);
  pipe_barrier(PIPE_V);
  RoundMode v281 = RoundMode::CAST_RINT;
  SaturationMode v282 = SaturationMode::OFF;
  TCVT(v279, v277, v281, v282);

  Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v283 = Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v27);

  uint64_t v284 = (uint64_t) v16;
  TASSIGN(v283, v284);
  pipe_barrier(PIPE_V);
  RoundMode v285 = RoundMode::CAST_ROUND;
  SaturationMode v286 = SaturationMode::OFF;
  TCVT(v283, v279, v285, v286);

  Tile<TileType::Vec, bfloat16_t, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v287 = Tile<TileType::Vec, bfloat16_t, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v27);

  uint64_t v288 = (uint64_t) v17;
  TASSIGN(v287, v288);

  __gm__ bfloat16_t* v289 = PTOAS__GLOBAL_TENSOR_DATA(v90);

  pto::Shape<1, 1, 1, 1, 4096> v290 = pto::Shape<1, 1, 1, 1, 4096>();

  pto::Stride<4096, 4096, 4096, 4096, 1> v291 = pto::Stride<4096, 4096, 4096, 4096, 1>();

  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND> v292 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND>(v289, v290, v291);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
  TLOAD(v287, v292);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);

  Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v293 = Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v27);

  uint64_t v294 = (uint64_t) v15;
  TASSIGN(v293, v294);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
  pipe_barrier(PIPE_V);
  RoundMode v295 = RoundMode::CAST_ROUND;
  SaturationMode v296 = SaturationMode::OFF;
  TCVT(v293, v287, v295, v296);

  Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v297 = Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v27);

  uint64_t v298 = (uint64_t) v15;
  TASSIGN(v297, v298);
  pipe_barrier(PIPE_V);
  TMUL(v297, v283, v293);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

  __gm__ float* v299 = PTOAS__GLOBAL_TENSOR_DATA(v98);

  const int64_t v300 = 0;

  const int64_t v301 = 4096;

  pto::Shape<1, 1, 1, 1, 4096> v302 = pto::Shape<1, 1, 1, 1, 4096>();

  pto::Stride<4096, 4096, 4096, 4096, 1> v303 = pto::Stride<4096, 4096, 4096, 4096, 1>();

  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND> v304 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND>(v299 + (v300 + v234 * v301), v302, v303);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v304, v297);

  Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v305 = Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v27);

  uint64_t v306 = (uint64_t) v16;
  TASSIGN(v305, v306);
  pipe_barrier(PIPE_V);
  TMUL(v305, v283, v283);

  Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v307 = Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v35);

  uint64_t v308 = (uint64_t) v16;
  TASSIGN(v307, v308);

  Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v309 = Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v35);

  uint64_t v310 = (uint64_t) v17;
  TASSIGN(v309, v310);

  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v311 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v21);

  uint64_t v312 = (uint64_t) v18;
  TASSIGN(v311, v312);
  pipe_barrier(PIPE_V);
  TROWSUM(v311, v307, v309);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v313 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v22);

  uint64_t v314 = (uint64_t) v16;
  TASSIGN(v313, v314);

  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v315 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v22);

  uint64_t v316 = (uint64_t) v18;
  TASSIGN(v315, v316);
  pipe_barrier(PIPE_V);
  uint16_t v317 = static_cast<uint16_t>(v29);
  uint16_t v318 = static_cast<uint16_t>(v29);
  TINSERT(v313, v315, v317, v318);
  v313.SetValidShape(v21, v22);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v319 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v22);

  uint64_t v320 = (uint64_t) v17;
  TASSIGN(v319, v320);

  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v321 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v21);

  uint64_t v322 = (uint64_t) v18;
  TASSIGN(v321, v322);
  pipe_barrier(PIPE_V);
  TROWSUM(v321, v313, v319);

  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v323 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v21);

  uint64_t v324 = (uint64_t) v18;
  TASSIGN(v323, v324);
  v323.SetValidShape(v21, v21);

  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v325 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v21);

  uint64_t v326 = (uint64_t) v16;
  TASSIGN(v325, v326);
  pipe_barrier(PIPE_V);
  TMULS(v325, v323, v36);

  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v327 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v21);

  uint64_t v328 = (uint64_t) v16;
  TASSIGN(v327, v328);
  pipe_barrier(PIPE_V);
  TADDS(v327, v325, v32);

  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v329 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v21);

  uint64_t v330 = (uint64_t) v16;
  TASSIGN(v329, v330);
  pipe_barrier(PIPE_V);
  TSQRT(v329, v327);

  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v331 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v21);

  uint64_t v332 = (uint64_t) v18;
  TASSIGN(v331, v332);
  pipe_barrier(PIPE_V);
  TRECIP(v331, v329);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);

  __gm__ float* v333 = PTOAS__GLOBAL_TENSOR_DATA(v106);

  const int64_t v334 = 0;

  pto::Shape<1, 1, 1, 1, 1> v335 = pto::Shape<1, 1, 1, 1, 1>();

  pto::Stride<1, 1, 1, 1, 16> v336 = pto::Stride<1, 1, 1, 1, 16>();

  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 16>, pto::Layout::DN> v337 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 16>, pto::Layout::DN>(v333 + (v334 + v234), v335, v336);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
  set_flag(PIPE_V, PIPE_S, EVENT_ID7);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
  inv_cache = v331.GetValue(0);

  Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v338 = Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v27);

  uint64_t v339 = (uint64_t) v16;
  TASSIGN(v338, v339);
  pipe_barrier(PIPE_V);
  TABS(v338, v297);

  Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v340 = Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v35);

  uint64_t v341 = (uint64_t) v16;
  TASSIGN(v340, v341);

  Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v342 = Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v35);

  uint64_t v343 = (uint64_t) v17;
  TASSIGN(v342, v343);

  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v344 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v21);

  uint64_t v345 = (uint64_t) v19;
  TASSIGN(v344, v345);
  pipe_barrier(PIPE_V);
  TROWMAX(v344, v340, v342);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v346 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v22);

  uint64_t v347 = (uint64_t) v16;
  TASSIGN(v346, v347);

  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v348 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v22);

  uint64_t v349 = (uint64_t) v19;
  TASSIGN(v348, v349);
  pipe_barrier(PIPE_V);
  uint16_t v350 = static_cast<uint16_t>(v29);
  uint16_t v351 = static_cast<uint16_t>(v29);
  TINSERT(v346, v348, v350, v351);
  v346.SetValidShape(v21, v22);

  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v352 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v22);

  uint64_t v353 = (uint64_t) v17;
  TASSIGN(v352, v353);

  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v354 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v21);

  uint64_t v355 = (uint64_t) v19;
  TASSIGN(v354, v355);
  pipe_barrier(PIPE_V);
  TROWMAX(v354, v346, v352);

  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v356 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v21);

  uint64_t v357 = (uint64_t) v19;
  TASSIGN(v356, v357);
  v356.SetValidShape(v21, v21);

  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v358 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v21);

  uint64_t v359 = (uint64_t) v16;
  TASSIGN(v358, v359);
  pipe_barrier(PIPE_V);
  TMAXS(v358, v356, v37);

  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v360 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v22);

  uint64_t v361 = (uint64_t) v17;
  TASSIGN(v360, v361);
  TEXPANDS(v360, v38);
  v360.SetValidShape(v21, v21);

  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v362 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v21);

  uint64_t v363 = (uint64_t) v17;
  TASSIGN(v362, v363);
  pipe_barrier(PIPE_V);
  TDIV(v362, v360, v358);
  set_flag(PIPE_V, PIPE_S, EVENT_ID1);

  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v364 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v21);

  uint64_t v365 = (uint64_t) v16;
  TASSIGN(v364, v365);
  pipe_barrier(PIPE_V);
  TMULS(v364, v358, v39);

  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v366 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v21);

  uint64_t v367 = (uint64_t) v16;
  TASSIGN(v366, v367);
  pipe_barrier(PIPE_V);
  TMUL(v366, v364, v331);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);

  __gm__ float* v368 = PTOAS__GLOBAL_TENSOR_DATA(v114);

  const int64_t v369 = 0;

  pto::Shape<1, 1, 1, 1, 1> v370 = pto::Shape<1, 1, 1, 1, 1>();

  pto::Stride<1, 1, 1, 1, 6> v371 = pto::Stride<1, 1, 1, 1, 6>();

  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 6>, pto::Layout::DN> v372 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 6>, pto::Layout::DN>(v368 + (v369 + v234), v370, v371);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
  TSTORE(v372, v366);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID1);

  float v373 = v362.GetValue(v29);

  Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v374 = Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v27);

  uint64_t v375 = (uint64_t) v16;
  TASSIGN(v374, v375);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  TMULS(v374, v297, v373);

  Tile<TileType::Vec, int32_t, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v376 = Tile<TileType::Vec, int32_t, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v27);

  uint64_t v377 = (uint64_t) v16;
  TASSIGN(v376, v377);
  pipe_barrier(PIPE_V);
  RoundMode v378 = RoundMode::CAST_RINT;
  SaturationMode v379 = SaturationMode::ON;
  TCVT(v376, v374, v378, v379);

  Tile<TileType::Vec, half, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v380 = Tile<TileType::Vec, half, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v27);

  uint64_t v381 = (uint64_t) v15;
  TASSIGN(v380, v381);
  pipe_barrier(PIPE_V);
  RoundMode v382 = RoundMode::CAST_ROUND;
  SaturationMode v383 = SaturationMode::OFF;
  TCVT(v380, v376, v382, v383);

  Tile<TileType::Vec, int8_t, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v384 = Tile<TileType::Vec, int8_t, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v27);

  uint64_t v385 = (uint64_t) v16;
  TASSIGN(v384, uint64_t{147456});
  pipe_barrier(PIPE_V);
  RoundMode v386 = RoundMode::CAST_TRUNC;
  SaturationMode v387 = SaturationMode::ON;
  TCVT(v384, v380, v386, v387);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);

  __gm__ int8_t* v388 = PTOAS__GLOBAL_TENSOR_DATA(v122);

  const int64_t v389 = 0;

  const int64_t v390 = 4096;

  pto::Shape<1, 1, 1, 1, 4096> v391 = pto::Shape<1, 1, 1, 1, 4096>();

  pto::Stride<4096, 4096, 4096, 4096, 1> v392 = pto::Stride<4096, 4096, 4096, 4096, 1>();

  GlobalTensor<int8_t, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND> v393 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND>(v388 + (v389 + v234 * v390), v391, v392);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
  TSTORE(v393, v384);
  #endif // __DAV_VEC__

  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}

}

// PTO lowering for the five layer dispatch cases of the router.

namespace route0 {

template <typename Tensor>
static __aicore__ inline auto PTOAS__GLOBAL_TENSOR_DATA(Tensor &tensor)
    -> decltype(tensor.data()) {
  return tensor.data();
}

enum class PTOAutoSyncTailMode : int {
  kBarrierAll = 0,
  kSetWaitMte3ToSEvent0 = 1,
};

static __aicore__ inline void ptoas_auto_sync_tail(
    PTOAutoSyncTailMode mode = PTOAutoSyncTailMode::kBarrierAll) {
  switch (mode) {
  case PTOAutoSyncTailMode::kSetWaitMte3ToSEvent0:
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    break;
  case PTOAutoSyncTailMode::kBarrierAll:
  default:
    pipe_barrier(PIPE_ALL);
    break;
  }
}

template <typename Ptr>
static __aicore__ inline void PTOAS__DCCI_SINGLE_CACHE_LINE(Ptr ptr) {
  dcci((__gm__ void*)ptr, cache_line_t::SINGLE_CACHE_LINE);
}

#if defined(__DAV_VEC__)
namespace lowlat_parallel_route {
constexpr int tokens = 6;
constexpr int topk = 6;
constexpr int id_stride = 16;
constexpr int expert_count = 256;
constexpr int slot_rows = 16;

template <int Rows, int Cols>
using I32Vec = Tile<TileType::Vec, int32_t, Rows, Cols, BLayout::RowMajor,
                    -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>;

static __aicore__ void destinations(__gm__ int32_t *indices, int token, int (&positions)[topk])
{
    I32Vec<tokens, id_stride> ids(tokens, id_stride);
    I32Vec<1, expert_count> slot_by_expert(1, expert_count);
    I32Vec<1, 40> rows_by_slot(1, 40);
    // Disjoint from the original sort, group and activation buffers.
    TASSIGN(ids, uint64_t{65536});
    TASSIGN(slot_by_expert, uint64_t{65920});
    TASSIGN(rows_by_slot, uint64_t{66944});
    using Shape = pto::Shape<1, 1, 1, tokens, id_stride>;
    using Stride = pto::Stride<96, 96, 96, id_stride, 1>;
    GlobalTensor<int32_t, Shape, Stride, pto::Layout::ND> src(indices, Shape(), Stride());
    TLOAD(ids, src);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    TEXPANDS(slot_by_expert, -1);
    TEXPANDS(rows_by_slot, 0);
    set_flag(PIPE_V, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID7);

    int distinct = 0;
    for (int row = 0; row <= token; ++row) {
        for (int k = 0; k < topk; ++k) {
            const int expert = ids.GetValue(row * id_stride + k);
            int slot = slot_by_expert.GetValue(expert);
            if (slot < 0) {
                slot = distinct++;
                slot_by_expert.SetValue(expert, slot);
            }
            const int pos = rows_by_slot.GetValue(slot);
            rows_by_slot.SetValue(slot, pos + 1);
            if (row == token) positions[k] = slot * slot_rows + pos;
        }
    }
}
using Score = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1,
                   SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>;

static __aicore__ inline void score(Score &out, Score &x, float zero, float one, float floor)
{
    Score relu(1, 256), abs_path(1, 256), mask(1, 256), exp_floor(1, 256);
    TASSIGN(relu, uint64_t{65536});
    TASSIGN(abs_path, uint64_t{66560});
    TASSIGN(mask, uint64_t{67584});
    TASSIGN(exp_floor, uint64_t{68608});

    TMAXS(relu, x, zero);
    TABS(abs_path, x);
    TNEG(mask, x);
    TMINS(exp_floor, x, zero);
    pipe_barrier(PIPE_V);
    TNEG(abs_path, abs_path);
    TSUBS(mask, mask, floor);
    TEXP(exp_floor, exp_floor);
    pipe_barrier(PIPE_V);
    TEXP(abs_path, abs_path);
    TMAXS(mask, mask, zero);
    pipe_barrier(PIPE_V);
    TADDS(abs_path, abs_path, one);
    TMINS(mask, mask, one);
    pipe_barrier(PIPE_V);
    TLOG(abs_path, abs_path);
    TMUL(mask, mask, exp_floor);
    pipe_barrier(PIPE_V);
    TADD(relu, relu, abs_path);
    pipe_barrier(PIPE_V);
    TMAX(relu, relu, mask);
    pipe_barrier(PIPE_V);
    TSQRT(out, relu);
}
} // namespace lowlat_parallel_route
#endif

static __aicore__ void route_sort_and_group(__gm__ float* v1, __gm__ float* v2, __gm__ int64_t* v3, __gm__ int32_t* v4, __gm__ int32_t* v5, __gm__ float* v6, __gm__ int32_t* v7, __gm__ int8_t* v8, __gm__ int32_t* v9, __gm__ int8_t* v10, __gm__ float* v11, __gm__ mk1_route::Record* routes, int64_t v17, int32_t v18, __gm__ int64_t* v19, int32_t v20, int32_t v21, float inv_cache) {
  using T = float;

  #if defined(__DAV_VEC__)
  set_mask_norm();
  set_vector_mask(-1, -1);
  const int64_t v22 = 288;
  const int32_t v23 = 6;

  const int64_t v24 = 6848;

  const int64_t v25 = 2560;

  const int64_t v26 = 1376;

  const int64_t v27 = 4928;

  const int64_t v28 = 0;

  const int64_t v29 = 32;

  const int64_t v30 = 1056;

  const int64_t v31 = 1216;

  const int64_t v32 = 6080;

  const int64_t v33 = 6464;

  const int64_t v34 = 16;

  const int64_t v35 = 256;

  const int64_t v36 = 1;

  const int64_t v37 = 6;

  const int64_t v38 = 129280;

  const int64_t v39 = 2;

  const int64_t v40 = 32;

  const int64_t v41 = 592;

  const int64_t v42 = 4096;

  const int64_t v43 = 36;

  const int64_t v44 = 8;

  const int64_t v45 = 40;

  const int64_t v46 = 37;

  const int64_t v47 = 0;

  const float v48 = 0.0f;

  const float v49 = 1.0f;

  const float v50 = 10.0f;

  const int64_t v51 = 128;

  const float v52 = 1.5f;

  const int64_t v53 = 4;

  const int32_t v54 = 1;

  const int32_t v55 = -1;

  const int32_t v56 = 0;

  const int32_t v57 = 256;

  const int32_t v58 = 36;
  const int64_t v59 = 576;

  const int64_t v60 = 1;

  const int64_t v61 = 1;

  const int64_t v62 = 1;

  int64_t v63 = v34 * v35;

  int64_t v64 = v62 * v63;

  pto::Shape<1, 1, 1, -1, -1> v65 = pto::Shape<1, 1, 1, -1, -1>(v60, v61, v62, v34, v35);

  pto::Stride<-1, -1, -1, -1, -1> v66 = pto::Stride<-1, -1, -1, -1, -1>(v61 * v64, v64, v63, v35, v36);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v67 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v65, v66);

  const int64_t v68 = 1;

  const int64_t v69 = 1;

  const int64_t v70 = 1;

  int64_t v71 = v38 * v37;

  int64_t v72 = v70 * v71;

  pto::Shape<1, 1, 1, -1, -1> v73 = pto::Shape<1, 1, 1, -1, -1>(v68, v69, v70, v38, v37);

  pto::Stride<-1, -1, -1, -1, -1> v74 = pto::Stride<-1, -1, -1, -1, -1>(v69 * v72, v72, v71, v37, v36);

  GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v75 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v4, v73, v74);

  const int64_t v76 = 1;

  const int64_t v77 = 1;

  const int64_t v78 = 1;

  int64_t v79 = v37 * v34;

  int64_t v80 = v78 * v79;

  pto::Shape<1, 1, 1, -1, -1> v81 = pto::Shape<1, 1, 1, -1, -1>(v76, v77, v78, v37, v34);

  pto::Stride<-1, -1, -1, -1, -1> v82 = pto::Stride<-1, -1, -1, -1, -1>(v77 * v80, v80, v79, v34, v36);

  GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v83 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v5, v81, v82);

  const int64_t v84 = 1;

  const int64_t v85 = 1;

  const int64_t v86 = 1;

  int64_t v87 = v37 * v34;

  int64_t v88 = v86 * v87;

  pto::Shape<1, 1, 1, -1, -1> v89 = pto::Shape<1, 1, 1, -1, -1>(v84, v85, v86, v37, v34);

  pto::Stride<-1, -1, -1, -1, -1> v90 = pto::Stride<-1, -1, -1, -1, -1>(v85 * v88, v88, v87, v34, v36);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v91 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v6, v89, v90);

  const int64_t v92 = 1;

  const int64_t v93 = 1;

  const int64_t v94 = 1;

  int64_t v95 = v39 * v40;

  int64_t v96 = v94 * v95;

  pto::Shape<1, 1, 1, -1, -1> v97 = pto::Shape<1, 1, 1, -1, -1>(v92, v93, v94, v39, v40);

  pto::Stride<-1, -1, -1, -1, -1> v98 = pto::Stride<-1, -1, -1, -1, -1>(v93 * v96, v96, v95, v40, v36);

  GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v99 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v7, v97, v98);

  const int64_t v100 = 1;

  const int64_t v101 = 1;

  const int64_t v102 = 1;

  int64_t v103 = v41 * v42;

  int64_t v104 = v102 * v103;

  pto::Shape<1, 1, 1, -1, -1> v105 = pto::Shape<1, 1, 1, -1, -1>(v100, v101, v102, v41, v42);

  pto::Stride<-1, -1, -1, -1, -1> v106 = pto::Stride<-1, -1, -1, -1, -1>(v101 * v104, v104, v103, v42, v36);

  GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v107 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v8, v105, v106);

  const int64_t v108 = 1;

  const int64_t v109 = 1;

  const int64_t v110 = 1;

  int64_t v111 = v43 * v44;

  int64_t v112 = v110 * v111;

  pto::Shape<1, 1, 1, -1, -1> v113 = pto::Shape<1, 1, 1, -1, -1>(v108, v109, v110, v43, v44);

  pto::Stride<-1, -1, -1, -1, -1> v114 = pto::Stride<-1, -1, -1, -1, -1>(v109 * v112, v112, v111, v44, v36);

  GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v115 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v9, v113, v114);

  const int64_t v116 = 1;

  const int64_t v117 = 1;

  const int64_t v118 = 1;

  int64_t v119 = v37 * v42;

  int64_t v120 = v118 * v119;

  pto::Shape<1, 1, 1, -1, -1> v121 = pto::Shape<1, 1, 1, -1, -1>(v116, v117, v118, v37, v42);

  pto::Stride<-1, -1, -1, -1, -1> v122 = pto::Stride<-1, -1, -1, -1, -1>(v117 * v120, v120, v119, v42, v36);

  GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v123 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v10, v121, v122);

  const int64_t v124 = 1;

  const int64_t v125 = 1;

  const int64_t v126 = 1;

  int64_t v127 = v36 * v45;

  int64_t v128 = v126 * v127;

  pto::Shape<1, 1, 1, -1, -1> v129 = pto::Shape<1, 1, 1, -1, -1>(v124, v125, v126, v36, v45);

  pto::Stride<-1, -1, -1, -1, -1> v130 = pto::Stride<-1, -1, -1, -1, -1>(v125 * v128, v128, v127, v45, v36);

  const int64_t v132 = 1;

  const int64_t v133 = 1;

  const int64_t v134 = 1;

  int64_t v135 = v36 * v45;

  int64_t v136 = v134 * v135;

  pto::Shape<1, 1, 1, -1, -1> v137 = pto::Shape<1, 1, 1, -1, -1>(v132, v133, v134, v36, v45);

  pto::Stride<-1, -1, -1, -1, -1> v138 = pto::Stride<-1, -1, -1, -1, -1>(v133 * v136, v136, v135, v45, v36);

  const int64_t v140 = 1;

  const int64_t v141 = 1;

  const int64_t v142 = 1;

  int64_t v143 = v46 * v44;

  int64_t v144 = v142 * v143;

  pto::Shape<1, 1, 1, -1, -1> v145 = pto::Shape<1, 1, 1, -1, -1>(v140, v141, v142, v46, v44);

  pto::Stride<-1, -1, -1, -1, -1> v146 = pto::Stride<-1, -1, -1, -1, -1>(v141 * v144, v144, v143, v44, v36);

  const int64_t v148 = 1;

  const int64_t v149 = 1;

  const int64_t v150 = 1;

  int64_t v151 = v46 * v34;

  int64_t v152 = v150 * v151;

  pto::Shape<1, 1, 1, -1, -1> v153 = pto::Shape<1, 1, 1, -1, -1>(v148, v149, v150, v46, v34);

  pto::Stride<-1, -1, -1, -1, -1> v154 = pto::Stride<-1, -1, -1, -1, -1>(v149 * v152, v152, v151, v34, v36);

  const int64_t v156 = 1;

  const int64_t v157 = 1;

  const int64_t v158 = 1;

  int64_t v159 = v46 * v34;

  int64_t v160 = v158 * v159;

  pto::Shape<1, 1, 1, -1, -1> v161 = pto::Shape<1, 1, 1, -1, -1>(v156, v157, v158, v46, v34);

  pto::Stride<-1, -1, -1, -1, -1> v162 = pto::Stride<-1, -1, -1, -1, -1>(v157 * v160, v160, v159, v34, v36);

  int64_t v164 = (int64_t) v20;

  set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
  if (v164 < v37) {

    bool v165 = v164 < v17;
    if (v165) {

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v166 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v35);

      uint64_t v167 = (uint64_t) v24;
      TASSIGN(v166, v167);

      int64_t v168 = v164 < v47 ? v47 : v164;

      __gm__ float* v169 = PTOAS__GLOBAL_TENSOR_DATA(v67);

      const int64_t v170 = 0;

      const int64_t v171 = 256;

      pto::Shape<1, 1, 1, 1, 256> v172 = pto::Shape<1, 1, 1, 1, 256>();

      pto::Stride<256, 256, 256, 256, 1> v173 = pto::Stride<256, 256, 256, 256, 1>();

      GlobalTensor<float, pto::Shape<1, 1, 1, 1, 256>, pto::Stride<256, 256, 256, 256, 1>, pto::Layout::ND> v174 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 256>, pto::Stride<256, 256, 256, 256, 1>, pto::Layout::ND>(v169 + (v170 + v168 * v171), v172, v173);
      TLOAD(v166, v174);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

      float v175 = inv_cache;

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v176 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v35);

      uint64_t v177 = (uint64_t) v24;
      TASSIGN(v176, v177);
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
      TMULS(v176, v166, v175);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v178 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v35);

      uint64_t v179 = (uint64_t) v25;
      TASSIGN(v178, v179);
      pipe_barrier(PIPE_V);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v180 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v35);

      uint64_t v181 = (uint64_t) v26;
      TASSIGN(v180, v181);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v182 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v35);

      uint64_t v183 = (uint64_t) v26;
      TASSIGN(v182, v183);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v184 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v35);

      uint64_t v185 = (uint64_t) v26;
      TASSIGN(v184, v185);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v186 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v35);

      uint64_t v187 = (uint64_t) v26;
      TASSIGN(v186, v187);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v188 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v35);

      uint64_t v189 = (uint64_t) v26;
      TASSIGN(v188, v189);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v190 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v35);

      uint64_t v191 = (uint64_t) v25;
      TASSIGN(v190, v191);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v192 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v35);

      uint64_t v193 = (uint64_t) v26;
      TASSIGN(v192, v193);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v194 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v35);

      uint64_t v195 = (uint64_t) v26;
      TASSIGN(v194, v195);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v196 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v35);

      uint64_t v197 = (uint64_t) v26;
      TASSIGN(v196, v197);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v198 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v35);

      uint64_t v199 = (uint64_t) v26;
      TASSIGN(v198, v199);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v200 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v35);

      uint64_t v201 = (uint64_t) v24;
      TASSIGN(v200, v201);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v202 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v35);

      uint64_t v203 = (uint64_t) v24;
      TASSIGN(v202, v203);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v204 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v35);

      uint64_t v205 = (uint64_t) v24;
      TASSIGN(v204, v205);

      set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v206 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v35);

      uint64_t v207 = (uint64_t) v24;
      TASSIGN(v206, v207);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v208 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v35);

      uint64_t v209 = (uint64_t) v24;
      TASSIGN(v208, v209);

      lowlat_parallel_route::score(v208, v176, v48, v49, v50);
      pipe_barrier(PIPE_V);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v210 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v35);

      uint64_t v211 = (uint64_t) v24;
      TASSIGN(v210, v211);

      int64_t v212 = (v3)[v164];

      Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v213 = Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v37);

      uint64_t v214 = (uint64_t) v26;
      TASSIGN(v213, v214);

      int64_t v215 = v212 < v47 ? v47 : v212;

      __gm__ int32_t* v216 = PTOAS__GLOBAL_TENSOR_DATA(v75);

      const int64_t v217 = 0;

      const int64_t v218 = 6;

      pto::Shape<1, 1, 1, 1, 6> v219 = pto::Shape<1, 1, 1, 1, 6>();

      pto::Stride<6, 6, 6, 6, 1> v220 = pto::Stride<6, 6, 6, 6, 1>();

      GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 6>, pto::Stride<6, 6, 6, 6, 1>, pto::Layout::ND> v221 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 6>, pto::Stride<6, 6, 6, 6, 1>, pto::Layout::ND>(v216 + (v217 + v215 * v218), v219, v220);
      wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
      TLOAD(v213, v221);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
      set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);

      Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v222 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v44);

      uint64_t v223 = (uint64_t) v27;
      TASSIGN(v222, v223);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v224 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v35);

      uint64_t v225 = (uint64_t) v24;
      TASSIGN(v224, v225);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, 1, 256, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v226;

      uint64_t v227 = (uint64_t) v24;
      TASSIGN(v226, v227);

      Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v228 = Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v37);

      uint64_t v229 = (uint64_t) v26;
      TASSIGN(v228, v229);

      Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 8, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v230;

      uint64_t v231 = (uint64_t) v26;
      TASSIGN(v230, v231);

      Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v232 = Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v44);

      uint64_t v233 = (uint64_t) v28;
      TASSIGN(v232, v233);

      Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v234 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v44);

      uint64_t v235 = (uint64_t) v25;
      TASSIGN(v234, v235);
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
      pipe_barrier(PIPE_V);
      TGATHER(v234, v226, v230, v232);
      pipe_barrier(PIPE_V);
      uint16_t v236 = static_cast<uint16_t>(v47);
      uint16_t v237 = static_cast<uint16_t>(v47);
      TINSERT(v222, v234, v236, v237);

      Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v238 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v44);

      uint64_t v239 = (uint64_t) v27;
      TASSIGN(v238, v239);

      Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v240 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v44, v44);

      uint64_t v241 = (uint64_t) v25;
      TASSIGN(v240, v241);
      pipe_barrier(PIPE_V);
      uint16_t v242 = static_cast<uint16_t>(v47);
      uint16_t v243 = static_cast<uint16_t>(v47);
      TINSERT(v240, v238, v242, v243);
      v240.SetValidShape(v36, v37);

      Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v244 = Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v44, v51);

      uint64_t v245 = (uint64_t) v24;
      TASSIGN(v244, v245);

      Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v246 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v36);

      uint64_t v247 = (uint64_t) v27;
      TASSIGN(v246, v247);
      pipe_barrier(PIPE_V);
      TROWSUM(v246, v240, v244);

      Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v248 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v37);

      uint64_t v249 = (uint64_t) v24;
      TASSIGN(v248, v249);
      pipe_barrier(PIPE_V);
      TROWEXPANDDIV(v248, v240, v246);

      Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v250 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v37);

      uint64_t v251 = (uint64_t) v24;
      TASSIGN(v250, v251);
      pipe_barrier(PIPE_V);
      TMULS(v250, v248, v52);
      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
      v213.SetValidShape(v36, v37);

      __gm__ int32_t* v252 = PTOAS__GLOBAL_TENSOR_DATA(v83);

      const int64_t v253 = 0;

      const int64_t v254 = 16;

      pto::Shape<1, 1, 1, 1, 6> v255 = pto::Shape<1, 1, 1, 1, 6>();

      pto::Stride<16, 16, 16, 16, 1> v256 = pto::Stride<16, 16, 16, 16, 1>();

      GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 6>, pto::Stride<16, 16, 16, 16, 1>, pto::Layout::ND> v257 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 6>, pto::Stride<16, 16, 16, 16, 1>, pto::Layout::ND>(v252 + (v253 + v168 * v254), v255, v256);
      wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
      TSTORE(v257, v213);

      Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v258 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v37);

      uint64_t v259 = (uint64_t) v24;
      TASSIGN(v258, v259);

      Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, 6, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v260;

      uint64_t v261 = (uint64_t) v24;
      TASSIGN(v260, v261);

      __gm__ float* v262 = PTOAS__GLOBAL_TENSOR_DATA(v91);

      const int64_t v263 = 0;

      const int64_t v264 = 16;

      pto::Shape<1, 1, 1, 1, 6> v265 = pto::Shape<1, 1, 1, 1, 6>();

      pto::Stride<16, 16, 16, 16, 1> v266 = pto::Stride<16, 16, 16, 16, 1>();

      GlobalTensor<float, pto::Shape<1, 1, 1, 1, 6>, pto::Stride<16, 16, 16, 16, 1>, pto::Layout::ND> v267 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 6>, pto::Stride<16, 16, 16, 16, 1>, pto::Layout::ND>(v262 + (v263 + v168 * v264), v265, v266);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
      TSTORE(v267, v260);
    };
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);

    int64_t v268 = (v19)[v47];

    int64_t v269 = (v19)[(int64_t) ((uint64_t) ((int64_t) (int32_t) v268) + (uint64_t) v39)];

    int64_t v270 = (v19)[(int64_t) ((uint64_t) ((int64_t) v18) + (uint64_t) v39)];

    const int64_t v271 = 1;

    const int64_t v272 = 1;

    const int64_t v273 = 1;

    int64_t v274 = v39 * v40;

    int64_t v275 = v273 * v274;

    pto::Shape<1, 1, 1, -1, -1> v276 = pto::Shape<1, 1, 1, -1, -1>(v271, v272, v273, v39, v40);

    pto::Stride<-1, -1, -1, -1, -1> v277 = pto::Stride<-1, -1, -1, -1, -1>(v272 * v275, v275, v274, v40, v36);

    GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v278 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v7 + (int64_t) ((uint64_t) v270 - (uint64_t) v269) / v53, v276, v277);

    __gm__ int32_t* v279 = PTOAS__GLOBAL_TENSOR_DATA(v278);

    pto::Shape<1, 1, 1, 1, 1> v280 = pto::Shape<1, 1, 1, 1, 1>();

    pto::Stride<32, 32, 32, 32, 1> v281 = pto::Stride<32, 32, 32, 32, 1>();

    GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND> v282 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND>(v279, v280, v281);
    pto::comm::NotifyOp v283 = pto::comm::NotifyOp::AtomicAdd;
    pto::comm::TNOTIFY(v282, v54, v283);
    {

    __gm__ int32_t* v311 = PTOAS__GLOBAL_TENSOR_DATA(v99);

    pto::Shape<1, 1, 1, 1, 1> v312 = pto::Shape<1, 1, 1, 1, 1>();

    pto::Stride<32, 32, 32, 32, 1> v313 = pto::Stride<32, 32, 32, 32, 1>();

    GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND> v314 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND>(v311, v312, v313);
    pto::comm::WaitCmp v315 = pto::comm::WaitCmp::GE;
    pto::comm::TWAIT(v314, v23, v315);
    dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    }
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    if (v165) {
      int route_positions[6];
      lowlat_parallel_route::destinations(v5, v20, route_positions);
      for (int64_t v290 = v47; v290 < v37; v290 += v36) {

        int64_t v291 = (int64_t) ((uint64_t) v164 * (uint64_t) v37);

        int64_t v292 = (int64_t) ((uint64_t) v291 + (uint64_t) v290);

        int32_t v293 = route_positions[v290];

        int64_t v294 = (int64_t) v293;

        Tile<TileType::Vec, int8_t, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v295 = Tile<TileType::Vec, int8_t, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v42);

        uint64_t v296 = (uint64_t) v24;
        TASSIGN(v295, uint64_t{147456});

        int64_t v297 = v164 < v47 ? v47 : v164;

        __gm__ int8_t* v298 = PTOAS__GLOBAL_TENSOR_DATA(v123);

        const int64_t v299 = 0;

        const int64_t v300 = 4096;

        pto::Shape<1, 1, 1, 1, 4096> v301 = pto::Shape<1, 1, 1, 1, 4096>();

        pto::Stride<4096, 4096, 4096, 4096, 1> v302 = pto::Stride<4096, 4096, 4096, 4096, 1>();

        GlobalTensor<int8_t, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND> v303 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND>(v298 + (v299 + v297 * v300), v301, v302);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);

        int64_t v304 = v294 < v47 ? v47 : v294;

        __gm__ int8_t* v305 = PTOAS__GLOBAL_TENSOR_DATA(v107);

        const int64_t v306 = 0;

        const int64_t v307 = 4096;

        pto::Shape<1, 1, 1, 1, 4096> v308 = pto::Shape<1, 1, 1, 1, 4096>();

        pto::Stride<4096, 4096, 4096, 4096, 1> v309 = pto::Stride<4096, 4096, 4096, 4096, 1>();

        GlobalTensor<int8_t, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND> v310 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND>(v305 + (v306 + v304 * v307), v308, v309);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
        TSTORE(v310, v295);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
      };
    };
  } else {

    __gm__ int32_t* v311 = PTOAS__GLOBAL_TENSOR_DATA(v99);

    pto::Shape<1, 1, 1, 1, 1> v312 = pto::Shape<1, 1, 1, 1, 1>();

    pto::Stride<32, 32, 32, 32, 1> v313 = pto::Stride<32, 32, 32, 32, 1>();

    GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND> v314 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND>(v311, v312, v313);
    pto::comm::WaitCmp v315 = pto::comm::WaitCmp::GE;
    pto::comm::TWAIT(v314, v23, v315);
    dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    mk1_route::group(routes, v9, v5, v6, v11, v17, EVENT_ID2);
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);

    Tile<TileType::Vec, int8_t, 6, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v419 = Tile<TileType::Vec, int8_t, 6, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v42);

    uint64_t v420 = (uint64_t) v24;
    TASSIGN(v419, v420);

    __gm__ int8_t* v421 = PTOAS__GLOBAL_TENSOR_DATA(v123);

    pto::Shape<1, 1, 1, 6, 4096> v422 = pto::Shape<1, 1, 1, 6, 4096>();

    pto::Stride<24576, 24576, 24576, 4096, 1> v423 = pto::Stride<24576, 24576, 24576, 4096, 1>();

    GlobalTensor<int8_t, pto::Shape<1, 1, 1, 6, 4096>, pto::Stride<24576, 24576, 24576, 4096, 1>, pto::Layout::ND> v424 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, 6, 4096>, pto::Stride<24576, 24576, 24576, 4096, 1>, pto::Layout::ND>(v421, v422, v423);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);

    __gm__ int8_t* v425 = PTOAS__GLOBAL_TENSOR_DATA(v107);

    unsigned v426 = 2359296;

    pto::Shape<1, 1, 1, 6, 4096> v427 = pto::Shape<1, 1, 1, 6, 4096>();

    pto::Stride<24576, 24576, 24576, 4096, 1> v428 = pto::Stride<24576, 24576, 24576, 4096, 1>();

    GlobalTensor<int8_t, pto::Shape<1, 1, 1, 6, 4096>, pto::Stride<24576, 24576, 24576, 4096, 1>, pto::Layout::ND> v429 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, 6, 4096>, pto::Stride<24576, 24576, 24576, 4096, 1>, pto::Layout::ND>(v425 + v426, v427, v428);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
  }
  wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
  #endif // __DAV_VEC__

  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}

}
namespace route1 {

template <typename Tensor>
static __aicore__ inline auto PTOAS__GLOBAL_TENSOR_DATA(Tensor &tensor)
    -> decltype(tensor.data()) {
  return tensor.data();
}

enum class PTOAutoSyncTailMode : int {
  kBarrierAll = 0,
  kSetWaitMte3ToSEvent0 = 1,
};

static __aicore__ inline void ptoas_auto_sync_tail(
    PTOAutoSyncTailMode mode = PTOAutoSyncTailMode::kBarrierAll) {
  switch (mode) {
  case PTOAutoSyncTailMode::kSetWaitMte3ToSEvent0:
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    break;
  case PTOAutoSyncTailMode::kBarrierAll:
  default:
    pipe_barrier(PIPE_ALL);
    break;
  }
}

template <typename Ptr>
static __aicore__ inline void PTOAS__DCCI_SINGLE_CACHE_LINE(Ptr ptr) {
  dcci((__gm__ void*)ptr, cache_line_t::SINGLE_CACHE_LINE);
}

#if defined(__DAV_VEC__)
namespace lowlat_parallel_route {
constexpr int tokens = 6;
constexpr int topk = 6;
constexpr int id_stride = 16;
constexpr int expert_count = 256;
constexpr int slot_rows = 16;

template <int Rows, int Cols>
using I32Vec = Tile<TileType::Vec, int32_t, Rows, Cols, BLayout::RowMajor,
                    -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>;

static __aicore__ void destinations(__gm__ int32_t *indices, int token, int (&positions)[topk])
{
    I32Vec<tokens, id_stride> ids(tokens, id_stride);
    I32Vec<1, expert_count> slot_by_expert(1, expert_count);
    I32Vec<1, 40> rows_by_slot(1, 40);
    // Disjoint from the original sort, group and activation buffers.
    TASSIGN(ids, uint64_t{65536});
    TASSIGN(slot_by_expert, uint64_t{65920});
    TASSIGN(rows_by_slot, uint64_t{66944});
    using Shape = pto::Shape<1, 1, 1, tokens, id_stride>;
    using Stride = pto::Stride<96, 96, 96, id_stride, 1>;
    GlobalTensor<int32_t, Shape, Stride, pto::Layout::ND> src(indices, Shape(), Stride());
    TLOAD(ids, src);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    TEXPANDS(slot_by_expert, -1);
    TEXPANDS(rows_by_slot, 0);
    set_flag(PIPE_V, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID7);

    int distinct = 0;
    for (int row = 0; row <= token; ++row) {
        for (int k = 0; k < topk; ++k) {
            const int expert = ids.GetValue(row * id_stride + k);
            int slot = slot_by_expert.GetValue(expert);
            if (slot < 0) {
                slot = distinct++;
                slot_by_expert.SetValue(expert, slot);
            }
            const int pos = rows_by_slot.GetValue(slot);
            rows_by_slot.SetValue(slot, pos + 1);
            if (row == token) positions[k] = slot * slot_rows + pos;
        }
    }
}
using Score = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1,
                   SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>;

static __aicore__ inline void score(Score &out, Score &x, float zero, float one, float floor)
{
    Score relu(1, 256), abs_path(1, 256), mask(1, 256), exp_floor(1, 256);
    TASSIGN(relu, uint64_t{65536});
    TASSIGN(abs_path, uint64_t{66560});
    TASSIGN(mask, uint64_t{67584});
    TASSIGN(exp_floor, uint64_t{68608});

    TMAXS(relu, x, zero);
    TABS(abs_path, x);
    TNEG(mask, x);
    TMINS(exp_floor, x, zero);
    pipe_barrier(PIPE_V);
    TNEG(abs_path, abs_path);
    TSUBS(mask, mask, floor);
    TEXP(exp_floor, exp_floor);
    pipe_barrier(PIPE_V);
    TEXP(abs_path, abs_path);
    TMAXS(mask, mask, zero);
    pipe_barrier(PIPE_V);
    TADDS(abs_path, abs_path, one);
    TMINS(mask, mask, one);
    pipe_barrier(PIPE_V);
    TLOG(abs_path, abs_path);
    TMUL(mask, mask, exp_floor);
    pipe_barrier(PIPE_V);
    TADD(relu, relu, abs_path);
    pipe_barrier(PIPE_V);
    TMAX(relu, relu, mask);
    pipe_barrier(PIPE_V);
    TSQRT(out, relu);
}
} // namespace lowlat_parallel_route
#endif

static __aicore__ void route_sort_and_group_0(__gm__ float* v1, __gm__ float* v2, __gm__ int64_t* v3, __gm__ int32_t* v4, __gm__ int32_t* v5, __gm__ float* v6, __gm__ int32_t* v7, __gm__ int8_t* v8, __gm__ int32_t* v9, __gm__ int8_t* v10, __gm__ float* v11, __gm__ mk1_route::Record* routes, int64_t v17, int32_t v18, __gm__ int64_t* v19, int32_t v20, int32_t v21, float inv_cache) {
  using T = float;

  #if defined(__DAV_VEC__)
  set_mask_norm();
  set_vector_mask(-1, -1);
  const int64_t v22 = 288;
  const int32_t v23 = 12;

  const int64_t v24 = 6848;

  const int64_t v25 = 2560;

  const int64_t v26 = 1376;

  const int64_t v27 = 4928;

  const int64_t v28 = 0;

  const int64_t v29 = 32;

  const int64_t v30 = 1056;

  const int64_t v31 = 1216;

  const int64_t v32 = 6080;

  const int64_t v33 = 6464;

  const int64_t v34 = 16;

  const int64_t v35 = 256;

  const int64_t v36 = 1;

  const int64_t v37 = 6;

  const int64_t v38 = 129280;

  const int64_t v39 = 2;

  const int64_t v40 = 32;

  const int64_t v41 = 592;

  const int64_t v42 = 4096;

  const int64_t v43 = 36;

  const int64_t v44 = 8;

  const int64_t v45 = 40;

  const int64_t v46 = 37;

  const int64_t v47 = 0;

  const float v48 = 0.0f;

  const float v49 = 1.0f;

  const float v50 = 10.0f;

  const int64_t v51 = 128;

  const float v52 = 1.5f;

  const int64_t v53 = 4;

  const int32_t v54 = 1;

  const int32_t v55 = 2;

  const int32_t v56 = -1;

  const int32_t v57 = 0;

  const int32_t v58 = 256;

  const int32_t v59 = 36;
  const int64_t v60 = 576;

  const int64_t v61 = 1;

  const int64_t v62 = 1;

  const int64_t v63 = 1;

  int64_t v64 = v34 * v35;

  int64_t v65 = v63 * v64;

  pto::Shape<1, 1, 1, -1, -1> v66 = pto::Shape<1, 1, 1, -1, -1>(v61, v62, v63, v34, v35);

  pto::Stride<-1, -1, -1, -1, -1> v67 = pto::Stride<-1, -1, -1, -1, -1>(v62 * v65, v65, v64, v35, v36);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v68 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v66, v67);

  const int64_t v69 = 1;

  const int64_t v70 = 1;

  const int64_t v71 = 1;

  int64_t v72 = v38 * v37;

  int64_t v73 = v71 * v72;

  pto::Shape<1, 1, 1, -1, -1> v74 = pto::Shape<1, 1, 1, -1, -1>(v69, v70, v71, v38, v37);

  pto::Stride<-1, -1, -1, -1, -1> v75 = pto::Stride<-1, -1, -1, -1, -1>(v70 * v73, v73, v72, v37, v36);

  GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v76 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v4, v74, v75);

  const int64_t v77 = 1;

  const int64_t v78 = 1;

  const int64_t v79 = 1;

  int64_t v80 = v37 * v34;

  int64_t v81 = v79 * v80;

  pto::Shape<1, 1, 1, -1, -1> v82 = pto::Shape<1, 1, 1, -1, -1>(v77, v78, v79, v37, v34);

  pto::Stride<-1, -1, -1, -1, -1> v83 = pto::Stride<-1, -1, -1, -1, -1>(v78 * v81, v81, v80, v34, v36);

  GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v84 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v5, v82, v83);

  const int64_t v85 = 1;

  const int64_t v86 = 1;

  const int64_t v87 = 1;

  int64_t v88 = v37 * v34;

  int64_t v89 = v87 * v88;

  pto::Shape<1, 1, 1, -1, -1> v90 = pto::Shape<1, 1, 1, -1, -1>(v85, v86, v87, v37, v34);

  pto::Stride<-1, -1, -1, -1, -1> v91 = pto::Stride<-1, -1, -1, -1, -1>(v86 * v89, v89, v88, v34, v36);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v92 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v6, v90, v91);

  const int64_t v93 = 1;

  const int64_t v94 = 1;

  const int64_t v95 = 1;

  int64_t v96 = v39 * v40;

  int64_t v97 = v95 * v96;

  pto::Shape<1, 1, 1, -1, -1> v98 = pto::Shape<1, 1, 1, -1, -1>(v93, v94, v95, v39, v40);

  pto::Stride<-1, -1, -1, -1, -1> v99 = pto::Stride<-1, -1, -1, -1, -1>(v94 * v97, v97, v96, v40, v36);

  GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v100 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v7, v98, v99);

  const int64_t v101 = 1;

  const int64_t v102 = 1;

  const int64_t v103 = 1;

  int64_t v104 = v41 * v42;

  int64_t v105 = v103 * v104;

  pto::Shape<1, 1, 1, -1, -1> v106 = pto::Shape<1, 1, 1, -1, -1>(v101, v102, v103, v41, v42);

  pto::Stride<-1, -1, -1, -1, -1> v107 = pto::Stride<-1, -1, -1, -1, -1>(v102 * v105, v105, v104, v42, v36);

  GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v108 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v8, v106, v107);

  const int64_t v109 = 1;

  const int64_t v110 = 1;

  const int64_t v111 = 1;

  int64_t v112 = v43 * v44;

  int64_t v113 = v111 * v112;

  pto::Shape<1, 1, 1, -1, -1> v114 = pto::Shape<1, 1, 1, -1, -1>(v109, v110, v111, v43, v44);

  pto::Stride<-1, -1, -1, -1, -1> v115 = pto::Stride<-1, -1, -1, -1, -1>(v110 * v113, v113, v112, v44, v36);

  GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v116 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v9, v114, v115);

  const int64_t v117 = 1;

  const int64_t v118 = 1;

  const int64_t v119 = 1;

  int64_t v120 = v37 * v42;

  int64_t v121 = v119 * v120;

  pto::Shape<1, 1, 1, -1, -1> v122 = pto::Shape<1, 1, 1, -1, -1>(v117, v118, v119, v37, v42);

  pto::Stride<-1, -1, -1, -1, -1> v123 = pto::Stride<-1, -1, -1, -1, -1>(v118 * v121, v121, v120, v42, v36);

  GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v124 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v10, v122, v123);

  const int64_t v125 = 1;

  const int64_t v126 = 1;

  const int64_t v127 = 1;

  int64_t v128 = v36 * v45;

  int64_t v129 = v127 * v128;

  pto::Shape<1, 1, 1, -1, -1> v130 = pto::Shape<1, 1, 1, -1, -1>(v125, v126, v127, v36, v45);

  pto::Stride<-1, -1, -1, -1, -1> v131 = pto::Stride<-1, -1, -1, -1, -1>(v126 * v129, v129, v128, v45, v36);

  const int64_t v133 = 1;

  const int64_t v134 = 1;

  const int64_t v135 = 1;

  int64_t v136 = v36 * v45;

  int64_t v137 = v135 * v136;

  pto::Shape<1, 1, 1, -1, -1> v138 = pto::Shape<1, 1, 1, -1, -1>(v133, v134, v135, v36, v45);

  pto::Stride<-1, -1, -1, -1, -1> v139 = pto::Stride<-1, -1, -1, -1, -1>(v134 * v137, v137, v136, v45, v36);

  const int64_t v141 = 1;

  const int64_t v142 = 1;

  const int64_t v143 = 1;

  int64_t v144 = v46 * v44;

  int64_t v145 = v143 * v144;

  pto::Shape<1, 1, 1, -1, -1> v146 = pto::Shape<1, 1, 1, -1, -1>(v141, v142, v143, v46, v44);

  pto::Stride<-1, -1, -1, -1, -1> v147 = pto::Stride<-1, -1, -1, -1, -1>(v142 * v145, v145, v144, v44, v36);

  const int64_t v149 = 1;

  const int64_t v150 = 1;

  const int64_t v151 = 1;

  int64_t v152 = v46 * v34;

  int64_t v153 = v151 * v152;

  pto::Shape<1, 1, 1, -1, -1> v154 = pto::Shape<1, 1, 1, -1, -1>(v149, v150, v151, v46, v34);

  pto::Stride<-1, -1, -1, -1, -1> v155 = pto::Stride<-1, -1, -1, -1, -1>(v150 * v153, v153, v152, v34, v36);

  const int64_t v157 = 1;

  const int64_t v158 = 1;

  const int64_t v159 = 1;

  int64_t v160 = v46 * v34;

  int64_t v161 = v159 * v160;

  pto::Shape<1, 1, 1, -1, -1> v162 = pto::Shape<1, 1, 1, -1, -1>(v157, v158, v159, v46, v34);

  pto::Stride<-1, -1, -1, -1, -1> v163 = pto::Stride<-1, -1, -1, -1, -1>(v158 * v161, v161, v160, v34, v36);

  int64_t v165 = (int64_t) v20;

  set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
  if (v165 < v37) {

    bool v166 = v165 < v17;
    if (v166) {

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v167 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v35);

      uint64_t v168 = (uint64_t) v24;
      TASSIGN(v167, v168);

      int64_t v169 = v165 < v47 ? v47 : v165;

      __gm__ float* v170 = PTOAS__GLOBAL_TENSOR_DATA(v68);

      const int64_t v171 = 0;

      const int64_t v172 = 256;

      pto::Shape<1, 1, 1, 1, 256> v173 = pto::Shape<1, 1, 1, 1, 256>();

      pto::Stride<256, 256, 256, 256, 1> v174 = pto::Stride<256, 256, 256, 256, 1>();

      GlobalTensor<float, pto::Shape<1, 1, 1, 1, 256>, pto::Stride<256, 256, 256, 256, 1>, pto::Layout::ND> v175 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 256>, pto::Stride<256, 256, 256, 256, 1>, pto::Layout::ND>(v170 + (v171 + v169 * v172), v173, v174);
      TLOAD(v167, v175);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

      float v176 = inv_cache;

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v177 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v35);

      uint64_t v178 = (uint64_t) v24;
      TASSIGN(v177, v178);
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
      TMULS(v177, v167, v176);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v179 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v35);

      uint64_t v180 = (uint64_t) v25;
      TASSIGN(v179, v180);
      pipe_barrier(PIPE_V);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v181 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v35);

      uint64_t v182 = (uint64_t) v26;
      TASSIGN(v181, v182);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v183 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v35);

      uint64_t v184 = (uint64_t) v26;
      TASSIGN(v183, v184);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v185 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v35);

      uint64_t v186 = (uint64_t) v26;
      TASSIGN(v185, v186);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v187 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v35);

      uint64_t v188 = (uint64_t) v26;
      TASSIGN(v187, v188);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v189 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v35);

      uint64_t v190 = (uint64_t) v26;
      TASSIGN(v189, v190);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v191 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v35);

      uint64_t v192 = (uint64_t) v25;
      TASSIGN(v191, v192);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v193 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v35);

      uint64_t v194 = (uint64_t) v26;
      TASSIGN(v193, v194);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v195 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v35);

      uint64_t v196 = (uint64_t) v26;
      TASSIGN(v195, v196);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v197 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v35);

      uint64_t v198 = (uint64_t) v26;
      TASSIGN(v197, v198);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v199 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v35);

      uint64_t v200 = (uint64_t) v26;
      TASSIGN(v199, v200);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v201 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v35);

      uint64_t v202 = (uint64_t) v24;
      TASSIGN(v201, v202);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v203 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v35);

      uint64_t v204 = (uint64_t) v24;
      TASSIGN(v203, v204);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v205 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v35);

      uint64_t v206 = (uint64_t) v24;
      TASSIGN(v205, v206);

      set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v207 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v35);

      uint64_t v208 = (uint64_t) v24;
      TASSIGN(v207, v208);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v209 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v35);

      uint64_t v210 = (uint64_t) v24;
      TASSIGN(v209, v210);

      lowlat_parallel_route::score(v209, v177, v48, v49, v50);
      pipe_barrier(PIPE_V);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v211 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v35);

      uint64_t v212 = (uint64_t) v24;
      TASSIGN(v211, v212);

      int64_t v213 = (v3)[v165];

      Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v214 = Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v37);

      uint64_t v215 = (uint64_t) v26;
      TASSIGN(v214, v215);

      int64_t v216 = v213 < v47 ? v47 : v213;

      __gm__ int32_t* v217 = PTOAS__GLOBAL_TENSOR_DATA(v76);

      const int64_t v218 = 0;

      const int64_t v219 = 6;

      pto::Shape<1, 1, 1, 1, 6> v220 = pto::Shape<1, 1, 1, 1, 6>();

      pto::Stride<6, 6, 6, 6, 1> v221 = pto::Stride<6, 6, 6, 6, 1>();

      GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 6>, pto::Stride<6, 6, 6, 6, 1>, pto::Layout::ND> v222 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 6>, pto::Stride<6, 6, 6, 6, 1>, pto::Layout::ND>(v217 + (v218 + v216 * v219), v220, v221);
      wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
      TLOAD(v214, v222);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
      set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);

      Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v223 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v44);

      uint64_t v224 = (uint64_t) v27;
      TASSIGN(v223, v224);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v225 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v35);

      uint64_t v226 = (uint64_t) v24;
      TASSIGN(v225, v226);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, 1, 256, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v227;

      uint64_t v228 = (uint64_t) v24;
      TASSIGN(v227, v228);

      Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v229 = Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v37);

      uint64_t v230 = (uint64_t) v26;
      TASSIGN(v229, v230);

      Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 8, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v231;

      uint64_t v232 = (uint64_t) v26;
      TASSIGN(v231, v232);

      Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v233 = Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v44);

      uint64_t v234 = (uint64_t) v28;
      TASSIGN(v233, v234);

      Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v235 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v44);

      uint64_t v236 = (uint64_t) v25;
      TASSIGN(v235, v236);
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
      pipe_barrier(PIPE_V);
      TGATHER(v235, v227, v231, v233);
      pipe_barrier(PIPE_V);
      uint16_t v237 = static_cast<uint16_t>(v47);
      uint16_t v238 = static_cast<uint16_t>(v47);
      TINSERT(v223, v235, v237, v238);

      Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v239 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v44);

      uint64_t v240 = (uint64_t) v27;
      TASSIGN(v239, v240);

      Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v241 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v44, v44);

      uint64_t v242 = (uint64_t) v25;
      TASSIGN(v241, v242);
      pipe_barrier(PIPE_V);
      uint16_t v243 = static_cast<uint16_t>(v47);
      uint16_t v244 = static_cast<uint16_t>(v47);
      TINSERT(v241, v239, v243, v244);
      v241.SetValidShape(v36, v37);

      Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v245 = Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v44, v51);

      uint64_t v246 = (uint64_t) v24;
      TASSIGN(v245, v246);

      Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v247 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v36);

      uint64_t v248 = (uint64_t) v27;
      TASSIGN(v247, v248);
      pipe_barrier(PIPE_V);
      TROWSUM(v247, v241, v245);

      Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v249 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v37);

      uint64_t v250 = (uint64_t) v24;
      TASSIGN(v249, v250);
      pipe_barrier(PIPE_V);
      TROWEXPANDDIV(v249, v241, v247);

      Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v251 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v37);

      uint64_t v252 = (uint64_t) v24;
      TASSIGN(v251, v252);
      pipe_barrier(PIPE_V);
      TMULS(v251, v249, v52);
      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
      v214.SetValidShape(v36, v37);

      __gm__ int32_t* v253 = PTOAS__GLOBAL_TENSOR_DATA(v84);

      const int64_t v254 = 0;

      const int64_t v255 = 16;

      pto::Shape<1, 1, 1, 1, 6> v256 = pto::Shape<1, 1, 1, 1, 6>();

      pto::Stride<16, 16, 16, 16, 1> v257 = pto::Stride<16, 16, 16, 16, 1>();

      GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 6>, pto::Stride<16, 16, 16, 16, 1>, pto::Layout::ND> v258 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 6>, pto::Stride<16, 16, 16, 16, 1>, pto::Layout::ND>(v253 + (v254 + v169 * v255), v256, v257);
      wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
      TSTORE(v258, v214);

      Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v259 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v37);

      uint64_t v260 = (uint64_t) v24;
      TASSIGN(v259, v260);

      Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, 6, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v261;

      uint64_t v262 = (uint64_t) v24;
      TASSIGN(v261, v262);

      __gm__ float* v263 = PTOAS__GLOBAL_TENSOR_DATA(v92);

      const int64_t v264 = 0;

      const int64_t v265 = 16;

      pto::Shape<1, 1, 1, 1, 6> v266 = pto::Shape<1, 1, 1, 1, 6>();

      pto::Stride<16, 16, 16, 16, 1> v267 = pto::Stride<16, 16, 16, 16, 1>();

      GlobalTensor<float, pto::Shape<1, 1, 1, 1, 6>, pto::Stride<16, 16, 16, 16, 1>, pto::Layout::ND> v268 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 6>, pto::Stride<16, 16, 16, 16, 1>, pto::Layout::ND>(v263 + (v264 + v169 * v265), v266, v267);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
      TSTORE(v268, v261);
    };
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);

    int64_t v269 = (v19)[v47];

    int64_t v270 = (v19)[(int64_t) ((uint64_t) ((int64_t) (int32_t) v269) + (uint64_t) v39)];

    int64_t v271 = (v19)[(int64_t) ((uint64_t) ((int64_t) v18) + (uint64_t) v39)];

    const int64_t v272 = 1;

    const int64_t v273 = 1;

    const int64_t v274 = 1;

    int64_t v275 = v39 * v40;

    int64_t v276 = v274 * v275;

    pto::Shape<1, 1, 1, -1, -1> v277 = pto::Shape<1, 1, 1, -1, -1>(v272, v273, v274, v39, v40);

    pto::Stride<-1, -1, -1, -1, -1> v278 = pto::Stride<-1, -1, -1, -1, -1>(v273 * v276, v276, v275, v40, v36);

    GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v279 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v7 + (int64_t) ((uint64_t) v271 - (uint64_t) v270) / v53, v277, v278);

    __gm__ int32_t* v280 = PTOAS__GLOBAL_TENSOR_DATA(v279);

    pto::Shape<1, 1, 1, 1, 1> v281 = pto::Shape<1, 1, 1, 1, 1>();

    pto::Stride<32, 32, 32, 32, 1> v282 = pto::Stride<32, 32, 32, 32, 1>();

    GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND> v283 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND>(v280, v281, v282);
    pto::comm::NotifyOp v284 = pto::comm::NotifyOp::AtomicAdd;
    pto::comm::TNOTIFY(v283, v54, v284);
    {

    __gm__ int32_t* v312 = PTOAS__GLOBAL_TENSOR_DATA(v100);

    pto::Shape<1, 1, 1, 1, 1> v313 = pto::Shape<1, 1, 1, 1, 1>();

    pto::Stride<32, 32, 32, 32, 1> v314 = pto::Stride<32, 32, 32, 32, 1>();

    GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND> v315 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND>(v312, v313, v314);
    pto::comm::WaitCmp v316 = pto::comm::WaitCmp::GE;
    pto::comm::TWAIT(v315, v23, v316);
    dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    }
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    if (v166) {
      int route_positions[6];
      lowlat_parallel_route::destinations(v5, v20, route_positions);
      for (int64_t v291 = v47; v291 < v37; v291 += v36) {

        int64_t v292 = (int64_t) ((uint64_t) v165 * (uint64_t) v37);

        int64_t v293 = (int64_t) ((uint64_t) v292 + (uint64_t) v291);

        int32_t v294 = route_positions[v291];

        int64_t v295 = (int64_t) v294;

        Tile<TileType::Vec, int8_t, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v296 = Tile<TileType::Vec, int8_t, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v36, v42);

        uint64_t v297 = (uint64_t) v24;
        TASSIGN(v296, uint64_t{147456});

        int64_t v298 = v165 < v47 ? v47 : v165;

        __gm__ int8_t* v299 = PTOAS__GLOBAL_TENSOR_DATA(v124);

        const int64_t v300 = 0;

        const int64_t v301 = 4096;

        pto::Shape<1, 1, 1, 1, 4096> v302 = pto::Shape<1, 1, 1, 1, 4096>();

        pto::Stride<4096, 4096, 4096, 4096, 1> v303 = pto::Stride<4096, 4096, 4096, 4096, 1>();

        GlobalTensor<int8_t, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND> v304 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND>(v299 + (v300 + v298 * v301), v302, v303);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);

        int64_t v305 = v295 < v47 ? v47 : v295;

        __gm__ int8_t* v306 = PTOAS__GLOBAL_TENSOR_DATA(v108);

        const int64_t v307 = 0;

        const int64_t v308 = 4096;

        pto::Shape<1, 1, 1, 1, 4096> v309 = pto::Shape<1, 1, 1, 1, 4096>();

        pto::Stride<4096, 4096, 4096, 4096, 1> v310 = pto::Stride<4096, 4096, 4096, 4096, 1>();

        GlobalTensor<int8_t, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND> v311 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND>(v306 + (v307 + v305 * v308), v309, v310);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
        TSTORE(v311, v296);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
      };
    };
  } else {

    __gm__ int32_t* v312 = PTOAS__GLOBAL_TENSOR_DATA(v100);

    pto::Shape<1, 1, 1, 1, 1> v313 = pto::Shape<1, 1, 1, 1, 1>();

    pto::Stride<32, 32, 32, 32, 1> v314 = pto::Stride<32, 32, 32, 32, 1>();

    GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND> v315 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND>(v312, v313, v314);
    pto::comm::WaitCmp v316 = pto::comm::WaitCmp::GE;
    pto::comm::TWAIT(v315, v23, v316);
    dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    mk1_route::group(routes, v9, v5, v6, v11, v17, EVENT_ID2);
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);

    Tile<TileType::Vec, int8_t, 6, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v420 = Tile<TileType::Vec, int8_t, 6, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v42);

    uint64_t v421 = (uint64_t) v24;
    TASSIGN(v420, v421);

    __gm__ int8_t* v422 = PTOAS__GLOBAL_TENSOR_DATA(v124);

    pto::Shape<1, 1, 1, 6, 4096> v423 = pto::Shape<1, 1, 1, 6, 4096>();

    pto::Stride<24576, 24576, 24576, 4096, 1> v424 = pto::Stride<24576, 24576, 24576, 4096, 1>();

    GlobalTensor<int8_t, pto::Shape<1, 1, 1, 6, 4096>, pto::Stride<24576, 24576, 24576, 4096, 1>, pto::Layout::ND> v425 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, 6, 4096>, pto::Stride<24576, 24576, 24576, 4096, 1>, pto::Layout::ND>(v422, v423, v424);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);

    __gm__ int8_t* v426 = PTOAS__GLOBAL_TENSOR_DATA(v108);

    unsigned v427 = 2359296;

    pto::Shape<1, 1, 1, 6, 4096> v428 = pto::Shape<1, 1, 1, 6, 4096>();

    pto::Stride<24576, 24576, 24576, 4096, 1> v429 = pto::Stride<24576, 24576, 24576, 4096, 1>();

    GlobalTensor<int8_t, pto::Shape<1, 1, 1, 6, 4096>, pto::Stride<24576, 24576, 24576, 4096, 1>, pto::Layout::ND> v430 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, 6, 4096>, pto::Stride<24576, 24576, 24576, 4096, 1>, pto::Layout::ND>(v426 + v427, v428, v429);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
  }
  wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
  #endif // __DAV_VEC__

  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}

}
namespace route2 {

template <typename Tensor>
static __aicore__ inline auto PTOAS__GLOBAL_TENSOR_DATA(Tensor &tensor)
    -> decltype(tensor.data()) {
  return tensor.data();
}

enum class PTOAutoSyncTailMode : int {
  kBarrierAll = 0,
  kSetWaitMte3ToSEvent0 = 1,
};

static __aicore__ inline void ptoas_auto_sync_tail(
    PTOAutoSyncTailMode mode = PTOAutoSyncTailMode::kBarrierAll) {
  switch (mode) {
  case PTOAutoSyncTailMode::kSetWaitMte3ToSEvent0:
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    break;
  case PTOAutoSyncTailMode::kBarrierAll:
  default:
    pipe_barrier(PIPE_ALL);
    break;
  }
}

template <typename Ptr>
static __aicore__ inline void PTOAS__DCCI_SINGLE_CACHE_LINE(Ptr ptr) {
  dcci((__gm__ void*)ptr, cache_line_t::SINGLE_CACHE_LINE);
}

#if defined(__DAV_VEC__)
namespace lowlat_parallel_route {
constexpr int tokens = 6;
constexpr int topk = 6;
constexpr int id_stride = 16;
constexpr int expert_count = 256;
constexpr int slot_rows = 16;

template <int Rows, int Cols>
using I32Vec = Tile<TileType::Vec, int32_t, Rows, Cols, BLayout::RowMajor,
                    -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>;

static __aicore__ void destinations(__gm__ int32_t *indices, int token, int (&positions)[topk])
{
    I32Vec<tokens, id_stride> ids(tokens, id_stride);
    I32Vec<1, expert_count> slot_by_expert(1, expert_count);
    I32Vec<1, 40> rows_by_slot(1, 40);
    // Disjoint from the original sort, group and activation buffers.
    TASSIGN(ids, uint64_t{65536});
    TASSIGN(slot_by_expert, uint64_t{65920});
    TASSIGN(rows_by_slot, uint64_t{66944});
    using Shape = pto::Shape<1, 1, 1, tokens, id_stride>;
    using Stride = pto::Stride<96, 96, 96, id_stride, 1>;
    GlobalTensor<int32_t, Shape, Stride, pto::Layout::ND> src(indices, Shape(), Stride());
    TLOAD(ids, src);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    TEXPANDS(slot_by_expert, -1);
    TEXPANDS(rows_by_slot, 0);
    set_flag(PIPE_V, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID7);

    int distinct = 0;
    for (int row = 0; row <= token; ++row) {
        for (int k = 0; k < topk; ++k) {
            const int expert = ids.GetValue(row * id_stride + k);
            int slot = slot_by_expert.GetValue(expert);
            if (slot < 0) {
                slot = distinct++;
                slot_by_expert.SetValue(expert, slot);
            }
            const int pos = rows_by_slot.GetValue(slot);
            rows_by_slot.SetValue(slot, pos + 1);
            if (row == token) positions[k] = slot * slot_rows + pos;
        }
    }
}
using Score = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1,
                   SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>;

static __aicore__ inline void score(Score &out, Score &x, float zero, float one, float floor)
{
    Score relu(1, 256), abs_path(1, 256), mask(1, 256), exp_floor(1, 256);
    TASSIGN(relu, uint64_t{65536});
    TASSIGN(abs_path, uint64_t{66560});
    TASSIGN(mask, uint64_t{67584});
    TASSIGN(exp_floor, uint64_t{68608});

    TMAXS(relu, x, zero);
    TABS(abs_path, x);
    TNEG(mask, x);
    TMINS(exp_floor, x, zero);
    pipe_barrier(PIPE_V);
    TNEG(abs_path, abs_path);
    TSUBS(mask, mask, floor);
    TEXP(exp_floor, exp_floor);
    pipe_barrier(PIPE_V);
    TEXP(abs_path, abs_path);
    TMAXS(mask, mask, zero);
    pipe_barrier(PIPE_V);
    TADDS(abs_path, abs_path, one);
    TMINS(mask, mask, one);
    pipe_barrier(PIPE_V);
    TLOG(abs_path, abs_path);
    TMUL(mask, mask, exp_floor);
    pipe_barrier(PIPE_V);
    TADD(relu, relu, abs_path);
    pipe_barrier(PIPE_V);
    TMAX(relu, relu, mask);
    pipe_barrier(PIPE_V);
    TSQRT(out, relu);
}
} // namespace lowlat_parallel_route
#endif

static __aicore__ void route_sort_and_group_1(__gm__ float* v1, __gm__ float* v2, __gm__ int64_t* v3, __gm__ int32_t* v4, __gm__ int32_t* v5, __gm__ float* v6, __gm__ float* v7, __gm__ int32_t* v8, __gm__ int8_t* v9, __gm__ int32_t* v10, __gm__ int8_t* v11, __gm__ float* v12, __gm__ mk1_route::Record* routes, int64_t v18, int32_t v19, int32_t v20, int32_t v21, __gm__ int64_t* v22, int32_t v23, int32_t v24, float inv_cache) {
  using T = float;

  #if defined(__DAV_VEC__)
  set_mask_norm();
  set_vector_mask(-1, -1);
  const int64_t v25 = 288;
  pto::MrgSortExecutedNumList v26 = pto::MrgSortExecutedNumList{0, 0, 0, 0};
  const int64_t v27 = 576;
  const int32_t v28 = 36;
  const int32_t v29 = 256;
  const int32_t v30 = -1;
  const int32_t v31 = 1;

  const int64_t v32 = 4;
  const int32_t v33 = 64;
  const int64_t v34 = 512;

  const int64_t v35 = 3456;

  const int64_t v36 = 7744;

  const int64_t v37 = 32;

  const int64_t v38 = 5824;

  const int64_t v39 = 2112;

  const int64_t v40 = 0;
  const int64_t v41 = 4480;

  const int64_t v42 = 2080;

  const int64_t v43 = 3136;

  const int64_t v44 = 3296;

  const int64_t v45 = 6976;

  const int64_t v46 = 7360;

  const int64_t v47 = 16;

  const int64_t v48 = 256;

  const int64_t v49 = 1;

  const int64_t v50 = 6;

  const int64_t v51 = 129280;

  const int64_t v52 = 2;

  const int64_t v53 = 32;

  const int64_t v54 = 592;

  const int64_t v55 = 4096;

  const int64_t v56 = 36;

  const int64_t v57 = 8;

  const int64_t v58 = 40;

  const int64_t v59 = 37;

  const int64_t v60 = 0;

  const int64_t v61 = 3;

  const float v62 = 0.0f;

  const float v63 = 1.0f;

  const float v64 = 10.0f;

  const int64_t v65 = 128;

  const float v66 = 1.5f;

  const float v67 = -3.40282347E+38f;

  const int64_t v68 = 192;
  const int32_t v69 = 0;

  uint32_t v70 = (uint32_t) ((uint32_t) v69);

  const int64_t v71 = 1;

  const int64_t v72 = 1;

  const int64_t v73 = 1;

  int64_t v74 = v47 * v48;

  int64_t v75 = v73 * v74;

  pto::Shape<1, 1, 1, -1, -1> v76 = pto::Shape<1, 1, 1, -1, -1>(v71, v72, v73, v47, v48);

  pto::Stride<-1, -1, -1, -1, -1> v77 = pto::Stride<-1, -1, -1, -1, -1>(v72 * v75, v75, v74, v48, v49);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v78 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v76, v77);

  const int64_t v79 = 1;

  const int64_t v80 = 1;

  const int64_t v81 = 1;

  int64_t v82 = v51 * v50;

  int64_t v83 = v81 * v82;

  pto::Shape<1, 1, 1, -1, -1> v84 = pto::Shape<1, 1, 1, -1, -1>(v79, v80, v81, v51, v50);

  pto::Stride<-1, -1, -1, -1, -1> v85 = pto::Stride<-1, -1, -1, -1, -1>(v80 * v83, v83, v82, v50, v49);

  GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v86 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v4, v84, v85);

  const int64_t v87 = 1;

  const int64_t v88 = 1;

  const int64_t v89 = 1;

  int64_t v90 = v50 * v47;

  int64_t v91 = v89 * v90;

  pto::Shape<1, 1, 1, -1, -1> v92 = pto::Shape<1, 1, 1, -1, -1>(v87, v88, v89, v50, v47);

  pto::Stride<-1, -1, -1, -1, -1> v93 = pto::Stride<-1, -1, -1, -1, -1>(v88 * v91, v91, v90, v47, v49);

  GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v94 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v5, v92, v93);

  const int64_t v95 = 1;

  const int64_t v96 = 1;

  const int64_t v97 = 1;

  int64_t v98 = v50 * v47;

  int64_t v99 = v97 * v98;

  pto::Shape<1, 1, 1, -1, -1> v100 = pto::Shape<1, 1, 1, -1, -1>(v95, v96, v97, v50, v47);

  pto::Stride<-1, -1, -1, -1, -1> v101 = pto::Stride<-1, -1, -1, -1, -1>(v96 * v99, v99, v98, v47, v49);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v102 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v6, v100, v101);

  const int64_t v103 = 1;

  const int64_t v104 = 1;

  const int64_t v105 = 1;

  const int64_t v106 = 1;

  int64_t v107 = v48 * v49;

  int64_t v108 = v106 * v107;

  int64_t v109 = v105 * v108;

  pto::Shape<1, 1, 1, 1, -1> v110 = pto::Shape<1, 1, 1, 1, -1>(v103, v104, v105, v106, v48);

  pto::Stride<-1, -1, -1, -1, -1> v111 = pto::Stride<-1, -1, -1, -1, -1>(v104 * v109, v109, v108, v107, v49);

  GlobalTensor<float, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v112 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v7, v110, v111);

  const int64_t v113 = 1;

  const int64_t v114 = 1;

  const int64_t v115 = 1;

  int64_t v116 = v52 * v53;

  int64_t v117 = v115 * v116;

  pto::Shape<1, 1, 1, -1, -1> v118 = pto::Shape<1, 1, 1, -1, -1>(v113, v114, v115, v52, v53);

  pto::Stride<-1, -1, -1, -1, -1> v119 = pto::Stride<-1, -1, -1, -1, -1>(v114 * v117, v117, v116, v53, v49);

  GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v120 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v8, v118, v119);

  const int64_t v121 = 1;

  const int64_t v122 = 1;

  const int64_t v123 = 1;

  int64_t v124 = v54 * v55;

  int64_t v125 = v123 * v124;

  pto::Shape<1, 1, 1, -1, -1> v126 = pto::Shape<1, 1, 1, -1, -1>(v121, v122, v123, v54, v55);

  pto::Stride<-1, -1, -1, -1, -1> v127 = pto::Stride<-1, -1, -1, -1, -1>(v122 * v125, v125, v124, v55, v49);

  GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v128 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v9, v126, v127);

  const int64_t v129 = 1;

  const int64_t v130 = 1;

  const int64_t v131 = 1;

  int64_t v132 = v56 * v57;

  int64_t v133 = v131 * v132;

  pto::Shape<1, 1, 1, -1, -1> v134 = pto::Shape<1, 1, 1, -1, -1>(v129, v130, v131, v56, v57);

  pto::Stride<-1, -1, -1, -1, -1> v135 = pto::Stride<-1, -1, -1, -1, -1>(v130 * v133, v133, v132, v57, v49);

  GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v136 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v10, v134, v135);

  const int64_t v137 = 1;

  const int64_t v138 = 1;

  const int64_t v139 = 1;

  int64_t v140 = v50 * v55;

  int64_t v141 = v139 * v140;

  pto::Shape<1, 1, 1, -1, -1> v142 = pto::Shape<1, 1, 1, -1, -1>(v137, v138, v139, v50, v55);

  pto::Stride<-1, -1, -1, -1, -1> v143 = pto::Stride<-1, -1, -1, -1, -1>(v138 * v141, v141, v140, v55, v49);

  GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v144 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v11, v142, v143);

  const int64_t v145 = 1;

  const int64_t v146 = 1;

  const int64_t v147 = 1;

  int64_t v148 = v49 * v58;

  int64_t v149 = v147 * v148;

  pto::Shape<1, 1, 1, -1, -1> v150 = pto::Shape<1, 1, 1, -1, -1>(v145, v146, v147, v49, v58);

  pto::Stride<-1, -1, -1, -1, -1> v151 = pto::Stride<-1, -1, -1, -1, -1>(v146 * v149, v149, v148, v58, v49);

  const int64_t v153 = 1;

  const int64_t v154 = 1;

  const int64_t v155 = 1;

  int64_t v156 = v49 * v58;

  int64_t v157 = v155 * v156;

  pto::Shape<1, 1, 1, -1, -1> v158 = pto::Shape<1, 1, 1, -1, -1>(v153, v154, v155, v49, v58);

  pto::Stride<-1, -1, -1, -1, -1> v159 = pto::Stride<-1, -1, -1, -1, -1>(v154 * v157, v157, v156, v58, v49);

  const int64_t v161 = 1;

  const int64_t v162 = 1;

  const int64_t v163 = 1;

  int64_t v164 = v59 * v57;

  int64_t v165 = v163 * v164;

  pto::Shape<1, 1, 1, -1, -1> v166 = pto::Shape<1, 1, 1, -1, -1>(v161, v162, v163, v59, v57);

  pto::Stride<-1, -1, -1, -1, -1> v167 = pto::Stride<-1, -1, -1, -1, -1>(v162 * v165, v165, v164, v57, v49);

  const int64_t v169 = 1;

  const int64_t v170 = 1;

  const int64_t v171 = 1;

  int64_t v172 = v59 * v47;

  int64_t v173 = v171 * v172;

  pto::Shape<1, 1, 1, -1, -1> v174 = pto::Shape<1, 1, 1, -1, -1>(v169, v170, v171, v59, v47);

  pto::Stride<-1, -1, -1, -1, -1> v175 = pto::Stride<-1, -1, -1, -1, -1>(v170 * v173, v173, v172, v47, v49);

  const int64_t v177 = 1;

  const int64_t v178 = 1;

  const int64_t v179 = 1;

  int64_t v180 = v59 * v47;

  int64_t v181 = v179 * v180;

  pto::Shape<1, 1, 1, -1, -1> v182 = pto::Shape<1, 1, 1, -1, -1>(v177, v178, v179, v59, v47);

  pto::Stride<-1, -1, -1, -1, -1> v183 = pto::Stride<-1, -1, -1, -1, -1>(v178 * v181, v181, v180, v47, v49);

  Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v185 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

  uint64_t v186 = (uint64_t) v35;
  TASSIGN(v185, v186);

  __gm__ float* v187 = PTOAS__GLOBAL_TENSOR_DATA(v112);

  pto::Shape<1, 1, 1, 1, 256> v188 = pto::Shape<1, 1, 1, 1, 256>();

  pto::Stride<256, 256, 256, 256, 1> v189 = pto::Stride<256, 256, 256, 256, 1>();

  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 256>, pto::Stride<256, 256, 256, 256, 1>, pto::Layout::ND> v190 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 256>, pto::Stride<256, 256, 256, 256, 1>, pto::Layout::ND>(v187, v188, v189);
  set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
  TLOAD(v185, v190);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

  int64_t v191 = (int64_t) v23;

  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  if (v191 < v50) {

    bool v192 = v191 < v18;
    if (v192) {

      if ((int64_t) v19 < v61) {

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v193 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v194 = (uint64_t) v36;
        TASSIGN(v193, v194);

        int64_t v195 = v191 < v60 ? v60 : v191;

        __gm__ float* v196 = PTOAS__GLOBAL_TENSOR_DATA(v78);

        const int64_t v197 = 0;

        const int64_t v198 = 256;

        pto::Shape<1, 1, 1, 1, 256> v199 = pto::Shape<1, 1, 1, 1, 256>();

        pto::Stride<256, 256, 256, 256, 1> v200 = pto::Stride<256, 256, 256, 256, 1>();

        GlobalTensor<float, pto::Shape<1, 1, 1, 1, 256>, pto::Stride<256, 256, 256, 256, 1>, pto::Layout::ND> v201 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 256>, pto::Stride<256, 256, 256, 256, 1>, pto::Layout::ND>(v196 + (v197 + v195 * v198), v199, v200);
        TLOAD(v193, v201);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

        float v202 = inv_cache;

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v203 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v204 = (uint64_t) v36;
        TASSIGN(v203, v204);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        TMULS(v203, v193, v202);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v205 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v206 = (uint64_t) v37;
        TASSIGN(v205, v206);
        pipe_barrier(PIPE_V);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v207 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v208 = (uint64_t) v38;
        TASSIGN(v207, v208);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v209 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v210 = (uint64_t) v38;
        TASSIGN(v209, v210);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v211 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v212 = (uint64_t) v38;
        TASSIGN(v211, v212);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v213 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v214 = (uint64_t) v38;
        TASSIGN(v213, v214);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v215 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v216 = (uint64_t) v38;
        TASSIGN(v215, v216);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v217 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v218 = (uint64_t) v37;
        TASSIGN(v217, v218);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v219 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v220 = (uint64_t) v38;
        TASSIGN(v219, v220);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v221 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v222 = (uint64_t) v38;
        TASSIGN(v221, v222);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v223 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v224 = (uint64_t) v38;
        TASSIGN(v223, v224);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v225 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v226 = (uint64_t) v38;
        TASSIGN(v225, v226);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v227 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v228 = (uint64_t) v36;
        TASSIGN(v227, v228);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v229 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v230 = (uint64_t) v36;
        TASSIGN(v229, v230);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v231 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v232 = (uint64_t) v36;
        TASSIGN(v231, v232);

        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v233 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v234 = (uint64_t) v36;
        TASSIGN(v233, v234);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v235 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v236 = (uint64_t) v36;
        TASSIGN(v235, v236);

        lowlat_parallel_route::score(v235, v203, v62, v63, v64);
        pipe_barrier(PIPE_V);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v237 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v238 = (uint64_t) v36;
        TASSIGN(v237, v238);

        int64_t v239 = (v3)[v191];

        Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v240 = Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v50);

        uint64_t v241 = (uint64_t) v38;
        TASSIGN(v240, v241);

        int64_t v242 = v239 < v60 ? v60 : v239;

        __gm__ int32_t* v243 = PTOAS__GLOBAL_TENSOR_DATA(v86);

        const int64_t v244 = 0;

        const int64_t v245 = 6;

        pto::Shape<1, 1, 1, 1, 6> v246 = pto::Shape<1, 1, 1, 1, 6>();

        pto::Stride<6, 6, 6, 6, 1> v247 = pto::Stride<6, 6, 6, 6, 1>();

        GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 6>, pto::Stride<6, 6, 6, 6, 1>, pto::Layout::ND> v248 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 6>, pto::Stride<6, 6, 6, 6, 1>, pto::Layout::ND>(v243 + (v244 + v242 * v245), v246, v247);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        TLOAD(v240, v248);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

        Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v249 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v57);

        uint64_t v250 = (uint64_t) v39;
        TASSIGN(v249, v250);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v251 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v252 = (uint64_t) v36;
        TASSIGN(v251, v252);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, 1, 256, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v253;

        uint64_t v254 = (uint64_t) v36;
        TASSIGN(v253, v254);

        Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v255 = Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v50);

        uint64_t v256 = (uint64_t) v38;
        TASSIGN(v255, v256);

        Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 8, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v257;

        uint64_t v258 = (uint64_t) v38;
        TASSIGN(v257, v258);

        Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v259 = Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v57);

        uint64_t v260 = (uint64_t) v40;
        TASSIGN(v259, v260);

        Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v261 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v57);

        uint64_t v262 = (uint64_t) v37;
        TASSIGN(v261, v262);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        pipe_barrier(PIPE_V);
        TGATHER(v261, v253, v257, v259);
        pipe_barrier(PIPE_V);
        uint16_t v263 = static_cast<uint16_t>(v60);
        uint16_t v264 = static_cast<uint16_t>(v60);
        TINSERT(v249, v261, v263, v264);

        Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v265 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v57);

        uint64_t v266 = (uint64_t) v39;
        TASSIGN(v265, v266);

        Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v267 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v57, v57);

        uint64_t v268 = (uint64_t) v37;
        TASSIGN(v267, v268);
        pipe_barrier(PIPE_V);
        uint16_t v269 = static_cast<uint16_t>(v60);
        uint16_t v270 = static_cast<uint16_t>(v60);
        TINSERT(v267, v265, v269, v270);
        v267.SetValidShape(v49, v50);

        Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v271 = Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v57, v65);

        uint64_t v272 = (uint64_t) v36;
        TASSIGN(v271, v272);

        Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v273 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v49);

        uint64_t v274 = (uint64_t) v39;
        TASSIGN(v273, v274);
        pipe_barrier(PIPE_V);
        TROWSUM(v273, v267, v271);

        Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v275 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v50);

        uint64_t v276 = (uint64_t) v36;
        TASSIGN(v275, v276);
        pipe_barrier(PIPE_V);
        TROWEXPANDDIV(v275, v267, v273);

        Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v277 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v50);

        uint64_t v278 = (uint64_t) v36;
        TASSIGN(v277, v278);
        pipe_barrier(PIPE_V);
        TMULS(v277, v275, v66);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        v240.SetValidShape(v49, v50);

        __gm__ int32_t* v279 = PTOAS__GLOBAL_TENSOR_DATA(v94);

        const int64_t v280 = 0;

        const int64_t v281 = 16;

        pto::Shape<1, 1, 1, 1, 6> v282 = pto::Shape<1, 1, 1, 1, 6>();

        pto::Stride<16, 16, 16, 16, 1> v283 = pto::Stride<16, 16, 16, 16, 1>();

        GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 6>, pto::Stride<16, 16, 16, 16, 1>, pto::Layout::ND> v284 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 6>, pto::Stride<16, 16, 16, 16, 1>, pto::Layout::ND>(v279 + (v280 + v195 * v281), v282, v283);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        TSTORE(v284, v240);

        Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v285 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v50);

        uint64_t v286 = (uint64_t) v36;
        TASSIGN(v285, v286);

        Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, 6, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v287;

        uint64_t v288 = (uint64_t) v36;
        TASSIGN(v287, v288);

        __gm__ float* v289 = PTOAS__GLOBAL_TENSOR_DATA(v102);

        const int64_t v290 = 0;

        const int64_t v291 = 16;

        pto::Shape<1, 1, 1, 1, 6> v292 = pto::Shape<1, 1, 1, 1, 6>();

        pto::Stride<16, 16, 16, 16, 1> v293 = pto::Stride<16, 16, 16, 16, 1>();

        GlobalTensor<float, pto::Shape<1, 1, 1, 1, 6>, pto::Stride<16, 16, 16, 16, 1>, pto::Layout::ND> v294 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 6>, pto::Stride<16, 16, 16, 16, 1>, pto::Layout::ND>(v289 + (v290 + v195 * v291), v292, v293);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        TSTORE(v294, v287);
      } else {

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v295 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v296 = (uint64_t) v36;
        TASSIGN(v295, v296);

        int64_t v297 = v191 < v60 ? v60 : v191;

        __gm__ float* v298 = PTOAS__GLOBAL_TENSOR_DATA(v78);

        const int64_t v299 = 0;

        const int64_t v300 = 256;

        pto::Shape<1, 1, 1, 1, 256> v301 = pto::Shape<1, 1, 1, 1, 256>();

        pto::Stride<256, 256, 256, 256, 1> v302 = pto::Stride<256, 256, 256, 256, 1>();

        GlobalTensor<float, pto::Shape<1, 1, 1, 1, 256>, pto::Stride<256, 256, 256, 256, 1>, pto::Layout::ND> v303 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 256>, pto::Stride<256, 256, 256, 256, 1>, pto::Layout::ND>(v298 + (v299 + v297 * v300), v301, v302);
        TLOAD(v295, v303);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

        float v304 = inv_cache;

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v305 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v306 = (uint64_t) v36;
        TASSIGN(v305, v306);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
        TMULS(v305, v295, v304);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v307 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v308 = (uint64_t) v37;
        TASSIGN(v307, v308);
        pipe_barrier(PIPE_V);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v309 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v310 = (uint64_t) v38;
        TASSIGN(v309, v310);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v311 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v312 = (uint64_t) v38;
        TASSIGN(v311, v312);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v313 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v314 = (uint64_t) v38;
        TASSIGN(v313, v314);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v315 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v316 = (uint64_t) v38;
        TASSIGN(v315, v316);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v317 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v318 = (uint64_t) v38;
        TASSIGN(v317, v318);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v319 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v320 = (uint64_t) v37;
        TASSIGN(v319, v320);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v321 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v322 = (uint64_t) v38;
        TASSIGN(v321, v322);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v323 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v324 = (uint64_t) v38;
        TASSIGN(v323, v324);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v325 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v326 = (uint64_t) v38;
        TASSIGN(v325, v326);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v327 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v328 = (uint64_t) v38;
        TASSIGN(v327, v328);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v329 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v330 = (uint64_t) v36;
        TASSIGN(v329, v330);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v331 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v332 = (uint64_t) v36;
        TASSIGN(v331, v332);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v333 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v334 = (uint64_t) v36;
        TASSIGN(v333, v334);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v335 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v336 = (uint64_t) v36;
        TASSIGN(v335, v336);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v337 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v338 = (uint64_t) v38;
        TASSIGN(v337, v338);

        lowlat_parallel_route::score(v337, v305, v62, v63, v64);
        pipe_barrier(PIPE_V);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v339 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v340 = (uint64_t) v38;
        TASSIGN(v339, v340);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v341 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v342 = (uint64_t) v35;
        TASSIGN(v341, v342);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v343 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v344 = (uint64_t) v37;
        TASSIGN(v343, v344);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v345 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v346 = (uint64_t) v36;
        TASSIGN(v345, v346);
        pipe_barrier(PIPE_V);
        TEXPANDS(v345, v67);
        pipe_barrier(PIPE_V);
        uint16_t v347 = static_cast<uint16_t>(v60);
        uint16_t v348 = static_cast<uint16_t>(v60);
        TINSERT(v343, v345, v347, v348);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v349 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v350 = (uint64_t) v36;
        TASSIGN(v349, v350);
        pipe_barrier(PIPE_V);
        TADD(v349, v339, v341);
        pipe_barrier(PIPE_V);
        uint16_t v351 = static_cast<uint16_t>(v60);
        uint16_t v352 = static_cast<uint16_t>(v60);
        TINSERT(v343, v349, v351, v352);

        Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v353 = Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v57);

        uint64_t v354 = (uint64_t) v39;
        TASSIGN(v353, v354);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v355 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v356 = (uint64_t) v37;
        TASSIGN(v355, v356);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, 1, 256, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v357;

        uint64_t v358 = (uint64_t) v37;
        TASSIGN(v357, v358);

        Tile<TileType::Vec, float, 1, 192, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v359 = Tile<TileType::Vec, float, 1, 192, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v68);

        uint64_t v360 = (uint64_t) v36;
        TASSIGN(v359, v360);

        Tile<TileType::Vec, uint32_t, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v361 = Tile<TileType::Vec, uint32_t, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v362 = (uint64_t) v35;
        TASSIGN(v361, v362);

        Tile<TileType::Vec, float, 1, 192, BLayout::RowMajor, 1, 192, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v363;
        TRESHAPE(v363, v359);

        Tile<TileType::Vec, uint32_t, 1, 256, BLayout::RowMajor, 1, 256, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v364;
        TRESHAPE(v364, v361);
        pipe_barrier(PIPE_V);
        TCI<Tile<TileType::Vec, uint32_t, 1, 256, BLayout::RowMajor, 1, 256, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, Tile<TileType::Vec, float, 1, 192, BLayout::RowMajor, 1, 192, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, uint32_t, 0>(v364, v70, v363);

        Tile<TileType::Vec, float, 1, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v365 = Tile<TileType::Vec, float, 1, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v34);

        uint64_t v366 = (uint64_t) v36;
        TASSIGN(v365, v366);

        Tile<TileType::Vec, float, 1, 512, BLayout::RowMajor, 1, 512, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v367;
        TRESHAPE(v367, v365);
        pipe_barrier(PIPE_V);
        TSORT32(v367, v357, v364);

        Tile<TileType::Vec, float, 1, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v368 = Tile<TileType::Vec, float, 1, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v34);

        uint64_t v369 = (uint64_t) v35;
        TASSIGN(v368, v369);
        pipe_barrier(PIPE_V);
        TMRGSORT(v368, v365, v33);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v370 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v371 = (uint64_t) v35;
        TASSIGN(v370, v371);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, 1, 256, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v372;

        uint64_t v373 = (uint64_t) v35;
        TASSIGN(v372, v373);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v374 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v375 = (uint64_t) v41;
        TASSIGN(v374, v375);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, 1, 256, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v376;

        uint64_t v377 = (uint64_t) v41;
        TASSIGN(v376, v377);

        Tile<TileType::Vec, float, 1, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v378 = Tile<TileType::Vec, float, 1, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v34);

        uint64_t v379 = (uint64_t) v36;
        TASSIGN(v378, v379);

        Tile<TileType::Vec, float, 1, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v380 = Tile<TileType::Vec, float, 1, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v34);

        uint64_t v381 = (uint64_t) v37;
        TASSIGN(v380, v381);
        pipe_barrier(PIPE_V);
        TMRGSORT<Tile<TileType::Vec, float, 1, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, Tile<TileType::Vec, float, 1, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, 1, 256, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, 1, 256, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, false>(v380, v26, v378, v372, v376);

        Tile<TileType::Vec, float, 1, 16, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v382 = Tile<TileType::Vec, float, 1, 16, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v47);

        uint64_t v383 = (uint64_t) v37;
        TASSIGN(v382, v383);

        Tile<TileType::Vec, float, 1, 16, BLayout::RowMajor, 1, 16, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v384;

        uint64_t v385 = (uint64_t) v37;
        TASSIGN(v384, v385);

        Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v386 = Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v57);

        uint64_t v387 = (uint64_t) v36;
        TASSIGN(v386, v387);
        pipe_barrier(PIPE_V);
        TGATHER<Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, Tile<TileType::Vec, float, 1, 16, BLayout::RowMajor, 1, 16, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, MaskPattern::P1010>(v386, v384);

        Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 8, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v388;

        uint64_t v389 = (uint64_t) v39;
        TASSIGN(v388, v389);
        pipe_barrier(PIPE_V);
        TMOV(v388, v386);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);

        Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v390 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v57);

        uint64_t v391 = (uint64_t) v36;
        TASSIGN(v390, v391);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v392 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v48);

        uint64_t v393 = (uint64_t) v38;
        TASSIGN(v392, v393);

        Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, 1, 256, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v394;

        uint64_t v395 = (uint64_t) v38;
        TASSIGN(v394, v395);

        Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v396 = Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v57);

        uint64_t v397 = (uint64_t) v39;
        TASSIGN(v396, v397);

        Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 8, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v398;

        uint64_t v399 = (uint64_t) v39;
        TASSIGN(v398, v399);

        Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v400 = Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v57);

        uint64_t v401 = (uint64_t) v42;
        TASSIGN(v400, v401);

        Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v402 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v57);

        uint64_t v403 = (uint64_t) v35;
        TASSIGN(v402, v403);
        pipe_barrier(PIPE_V);
        TGATHER(v402, v394, v398, v400);
        pipe_barrier(PIPE_V);
        uint16_t v404 = static_cast<uint16_t>(v60);
        uint16_t v405 = static_cast<uint16_t>(v60);
        TINSERT(v390, v402, v404, v405);

        Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v406 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v57);

        uint64_t v407 = (uint64_t) v36;
        TASSIGN(v406, v407);

        Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v408 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v57, v57);

        uint64_t v409 = (uint64_t) v35;
        TASSIGN(v408, v409);
        pipe_barrier(PIPE_V);
        uint16_t v410 = static_cast<uint16_t>(v60);
        uint16_t v411 = static_cast<uint16_t>(v60);
        TINSERT(v408, v406, v410, v411);
        v408.SetValidShape(v49, v50);

        Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v412 = Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v57, v65);

        uint64_t v413 = (uint64_t) v36;
        TASSIGN(v412, v413);

        Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v414 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v49);

        uint64_t v415 = (uint64_t) v37;
        TASSIGN(v414, v415);
        pipe_barrier(PIPE_V);
        TROWSUM(v414, v408, v412);

        Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v416 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v50);

        uint64_t v417 = (uint64_t) v36;
        TASSIGN(v416, v417);
        pipe_barrier(PIPE_V);
        TROWEXPANDDIV(v416, v408, v414);

        Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v418 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v50);

        uint64_t v419 = (uint64_t) v36;
        TASSIGN(v418, v419);
        pipe_barrier(PIPE_V);
        TMULS(v418, v416, v66);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        v353.SetValidShape(v49, v50);

        __gm__ int32_t* v420 = PTOAS__GLOBAL_TENSOR_DATA(v94);

        const int64_t v421 = 0;

        const int64_t v422 = 16;

        pto::Shape<1, 1, 1, 1, 6> v423 = pto::Shape<1, 1, 1, 1, 6>();

        pto::Stride<16, 16, 16, 16, 1> v424 = pto::Stride<16, 16, 16, 16, 1>();

        GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 6>, pto::Stride<16, 16, 16, 16, 1>, pto::Layout::ND> v425 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 6>, pto::Stride<16, 16, 16, 16, 1>, pto::Layout::ND>(v420 + (v421 + v297 * v422), v423, v424);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        TSTORE(v425, v353);

        Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v426 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v50);

        uint64_t v427 = (uint64_t) v36;
        TASSIGN(v426, v427);

        Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, 6, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v428;

        uint64_t v429 = (uint64_t) v36;
        TASSIGN(v428, v429);

        __gm__ float* v430 = PTOAS__GLOBAL_TENSOR_DATA(v102);

        const int64_t v431 = 0;

        const int64_t v432 = 16;

        pto::Shape<1, 1, 1, 1, 6> v433 = pto::Shape<1, 1, 1, 1, 6>();

        pto::Stride<16, 16, 16, 16, 1> v434 = pto::Stride<16, 16, 16, 16, 1>();

        GlobalTensor<float, pto::Shape<1, 1, 1, 1, 6>, pto::Stride<16, 16, 16, 16, 1>, pto::Layout::ND> v435 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 6>, pto::Stride<16, 16, 16, 16, 1>, pto::Layout::ND>(v430 + (v431 + v297 * v432), v433, v434);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        TSTORE(v435, v428);
      };
    };
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);

    int64_t v436 = (v22)[v60];

    int64_t v437 = (v22)[(int64_t) ((uint64_t) ((int64_t) (int32_t) v436) + (uint64_t) v52)];

    int64_t v438 = (v22)[(int64_t) ((uint64_t) ((int64_t) v20) + (uint64_t) v52)];

    const int64_t v439 = 1;

    const int64_t v440 = 1;

    const int64_t v441 = 1;

    int64_t v442 = v52 * v53;

    int64_t v443 = v441 * v442;

    pto::Shape<1, 1, 1, -1, -1> v444 = pto::Shape<1, 1, 1, -1, -1>(v439, v440, v441, v52, v53);

    pto::Stride<-1, -1, -1, -1, -1> v445 = pto::Stride<-1, -1, -1, -1, -1>(v440 * v443, v443, v442, v53, v49);

    GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v446 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v8 + (int64_t) ((uint64_t) v438 - (uint64_t) v437) / v32, v444, v445);

    __gm__ int32_t* v447 = PTOAS__GLOBAL_TENSOR_DATA(v446);

    pto::Shape<1, 1, 1, 1, 1> v448 = pto::Shape<1, 1, 1, 1, 1>();

    pto::Stride<32, 32, 32, 32, 1> v449 = pto::Stride<32, 32, 32, 32, 1>();

    GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND> v450 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND>(v447, v448, v449);
    pto::comm::NotifyOp v451 = pto::comm::NotifyOp::AtomicAdd;
    pto::comm::TNOTIFY(v450, v31, v451);
    {

    __gm__ int32_t* v479 = PTOAS__GLOBAL_TENSOR_DATA(v120);

    pto::Shape<1, 1, 1, 1, 1> v480 = pto::Shape<1, 1, 1, 1, 1>();

    pto::Stride<32, 32, 32, 32, 1> v481 = pto::Stride<32, 32, 32, 32, 1>();

    GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND> v482 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND>(v479, v480, v481);

    int64_t v483 = (int64_t) ((uint64_t) ((int64_t) v21) * (uint64_t) v50);

    int32_t v484 = (int32_t) v483;
    pto::comm::WaitCmp v485 = pto::comm::WaitCmp::GE;
    pto::comm::TWAIT(v482, v484, v485);
    dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    }
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    if (v192) {
      int route_positions[6];
      lowlat_parallel_route::destinations(v5, v23, route_positions);
      for (int64_t v458 = v60; v458 < v50; v458 += v49) {

        int64_t v459 = (int64_t) ((uint64_t) v191 * (uint64_t) v50);

        int64_t v460 = (int64_t) ((uint64_t) v459 + (uint64_t) v458);

        int32_t v461 = route_positions[v458];

        int64_t v462 = (int64_t) v461;

        Tile<TileType::Vec, int8_t, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v463 = Tile<TileType::Vec, int8_t, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v55);

        uint64_t v464 = (uint64_t) v36;
        TASSIGN(v463, uint64_t{147456});

        int64_t v465 = v191 < v60 ? v60 : v191;

        __gm__ int8_t* v466 = PTOAS__GLOBAL_TENSOR_DATA(v144);

        const int64_t v467 = 0;

        const int64_t v468 = 4096;

        pto::Shape<1, 1, 1, 1, 4096> v469 = pto::Shape<1, 1, 1, 1, 4096>();

        pto::Stride<4096, 4096, 4096, 4096, 1> v470 = pto::Stride<4096, 4096, 4096, 4096, 1>();

        GlobalTensor<int8_t, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND> v471 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND>(v466 + (v467 + v465 * v468), v469, v470);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);

        int64_t v472 = v462 < v60 ? v60 : v462;

        __gm__ int8_t* v473 = PTOAS__GLOBAL_TENSOR_DATA(v128);

        const int64_t v474 = 0;

        const int64_t v475 = 4096;

        pto::Shape<1, 1, 1, 1, 4096> v476 = pto::Shape<1, 1, 1, 1, 4096>();

        pto::Stride<4096, 4096, 4096, 4096, 1> v477 = pto::Stride<4096, 4096, 4096, 4096, 1>();

        GlobalTensor<int8_t, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND> v478 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND>(v473 + (v474 + v472 * v475), v476, v477);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
        TSTORE(v478, v463);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
      };
    };
  } else {

    __gm__ int32_t* v479 = PTOAS__GLOBAL_TENSOR_DATA(v120);

    pto::Shape<1, 1, 1, 1, 1> v480 = pto::Shape<1, 1, 1, 1, 1>();

    pto::Stride<32, 32, 32, 32, 1> v481 = pto::Stride<32, 32, 32, 32, 1>();

    GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND> v482 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND>(v479, v480, v481);

    int64_t v483 = (int64_t) ((uint64_t) ((int64_t) v21) * (uint64_t) v50);

    int32_t v484 = (int32_t) v483;
    pto::comm::WaitCmp v485 = pto::comm::WaitCmp::GE;
    pto::comm::TWAIT(v482, v484, v485);
    dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    mk1_route::group(routes, v10, v5, v6, v12, v18, EVENT_ID3);
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);

    Tile<TileType::Vec, int8_t, 6, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v589 = Tile<TileType::Vec, int8_t, 6, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v50, v55);

    uint64_t v590 = (uint64_t) v36;
    TASSIGN(v589, v590);

    __gm__ int8_t* v591 = PTOAS__GLOBAL_TENSOR_DATA(v144);

    pto::Shape<1, 1, 1, 6, 4096> v592 = pto::Shape<1, 1, 1, 6, 4096>();

    pto::Stride<24576, 24576, 24576, 4096, 1> v593 = pto::Stride<24576, 24576, 24576, 4096, 1>();

    GlobalTensor<int8_t, pto::Shape<1, 1, 1, 6, 4096>, pto::Stride<24576, 24576, 24576, 4096, 1>, pto::Layout::ND> v594 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, 6, 4096>, pto::Stride<24576, 24576, 24576, 4096, 1>, pto::Layout::ND>(v591, v592, v593);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);

    __gm__ int8_t* v595 = PTOAS__GLOBAL_TENSOR_DATA(v128);

    unsigned v596 = 2359296;

    pto::Shape<1, 1, 1, 6, 4096> v597 = pto::Shape<1, 1, 1, 6, 4096>();

    pto::Stride<24576, 24576, 24576, 4096, 1> v598 = pto::Stride<24576, 24576, 24576, 4096, 1>();

    GlobalTensor<int8_t, pto::Shape<1, 1, 1, 6, 4096>, pto::Stride<24576, 24576, 24576, 4096, 1>, pto::Layout::ND> v599 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, 6, 4096>, pto::Stride<24576, 24576, 24576, 4096, 1>, pto::Layout::ND>(v595 + v596, v597, v598);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
  }
  wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
  #endif // __DAV_VEC__

  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}

}
namespace route3 {

template <typename Tensor>
static __aicore__ inline auto PTOAS__GLOBAL_TENSOR_DATA(Tensor &tensor)
    -> decltype(tensor.data()) {
  return tensor.data();
}

enum class PTOAutoSyncTailMode : int {
  kBarrierAll = 0,
  kSetWaitMte3ToSEvent0 = 1,
};

static __aicore__ inline void ptoas_auto_sync_tail(
    PTOAutoSyncTailMode mode = PTOAutoSyncTailMode::kBarrierAll) {
  switch (mode) {
  case PTOAutoSyncTailMode::kSetWaitMte3ToSEvent0:
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    break;
  case PTOAutoSyncTailMode::kBarrierAll:
  default:
    pipe_barrier(PIPE_ALL);
    break;
  }
}

template <typename Ptr>
static __aicore__ inline void PTOAS__DCCI_SINGLE_CACHE_LINE(Ptr ptr) {
  dcci((__gm__ void*)ptr, cache_line_t::SINGLE_CACHE_LINE);
}

#if defined(__DAV_VEC__)
namespace lowlat_parallel_route {
constexpr int tokens = 6;
constexpr int topk = 6;
constexpr int id_stride = 16;
constexpr int expert_count = 256;
constexpr int slot_rows = 16;

template <int Rows, int Cols>
using I32Vec = Tile<TileType::Vec, int32_t, Rows, Cols, BLayout::RowMajor,
                    -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>;

static __aicore__ void destinations(__gm__ int32_t *indices, int token, int (&positions)[topk])
{
    I32Vec<tokens, id_stride> ids(tokens, id_stride);
    I32Vec<1, expert_count> slot_by_expert(1, expert_count);
    I32Vec<1, 40> rows_by_slot(1, 40);
    // Disjoint from the original sort, group and activation buffers.
    TASSIGN(ids, uint64_t{65536});
    TASSIGN(slot_by_expert, uint64_t{65920});
    TASSIGN(rows_by_slot, uint64_t{66944});
    using Shape = pto::Shape<1, 1, 1, tokens, id_stride>;
    using Stride = pto::Stride<96, 96, 96, id_stride, 1>;
    GlobalTensor<int32_t, Shape, Stride, pto::Layout::ND> src(indices, Shape(), Stride());
    TLOAD(ids, src);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    TEXPANDS(slot_by_expert, -1);
    TEXPANDS(rows_by_slot, 0);
    set_flag(PIPE_V, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID7);

    int distinct = 0;
    for (int row = 0; row <= token; ++row) {
        for (int k = 0; k < topk; ++k) {
            const int expert = ids.GetValue(row * id_stride + k);
            int slot = slot_by_expert.GetValue(expert);
            if (slot < 0) {
                slot = distinct++;
                slot_by_expert.SetValue(expert, slot);
            }
            const int pos = rows_by_slot.GetValue(slot);
            rows_by_slot.SetValue(slot, pos + 1);
            if (row == token) positions[k] = slot * slot_rows + pos;
        }
    }
}
using Score = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1,
                   SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>;

static __aicore__ inline void score(Score &out, Score &x, float zero, float one, float floor)
{
    Score relu(1, 256), abs_path(1, 256), mask(1, 256), exp_floor(1, 256);
    TASSIGN(relu, uint64_t{65536});
    TASSIGN(abs_path, uint64_t{66560});
    TASSIGN(mask, uint64_t{67584});
    TASSIGN(exp_floor, uint64_t{68608});

    TMAXS(relu, x, zero);
    TABS(abs_path, x);
    TNEG(mask, x);
    TMINS(exp_floor, x, zero);
    pipe_barrier(PIPE_V);
    TNEG(abs_path, abs_path);
    TSUBS(mask, mask, floor);
    TEXP(exp_floor, exp_floor);
    pipe_barrier(PIPE_V);
    TEXP(abs_path, abs_path);
    TMAXS(mask, mask, zero);
    pipe_barrier(PIPE_V);
    TADDS(abs_path, abs_path, one);
    TMINS(mask, mask, one);
    pipe_barrier(PIPE_V);
    TLOG(abs_path, abs_path);
    TMUL(mask, mask, exp_floor);
    pipe_barrier(PIPE_V);
    TADD(relu, relu, abs_path);
    pipe_barrier(PIPE_V);
    TMAX(relu, relu, mask);
    pipe_barrier(PIPE_V);
    TSQRT(out, relu);
}
} // namespace lowlat_parallel_route
#endif

static __aicore__ void route_sort_and_group_2(__gm__ float* v1, __gm__ float* v2, __gm__ float* v3, __gm__ int32_t* v4, __gm__ float* v5, __gm__ int32_t* v6, __gm__ int8_t* v7, __gm__ int32_t* v8, __gm__ int8_t* v9, __gm__ float* v10, __gm__ mk1_route::Record* routes, int64_t v16, int32_t v17, int32_t v18, __gm__ int64_t* v19, int32_t v20, int32_t v21, float inv_cache) {
  using T = float;

  #if defined(__DAV_VEC__)
  set_mask_norm();
  set_vector_mask(-1, -1);
  const int64_t v22 = 288;
  pto::MrgSortExecutedNumList v23 = pto::MrgSortExecutedNumList{0, 0, 0, 0};
  const int64_t v24 = 576;
  const int32_t v25 = 36;
  const int32_t v26 = 256;
  const int32_t v27 = -1;
  const int32_t v28 = 1;

  const int64_t v29 = 4;
  const float v30 = 1.5f;
  const int64_t v31 = 128;
  const int32_t v32 = 64;
  const int64_t v33 = 512;

  const int64_t v34 = 7712;

  const int64_t v35 = 3424;

  const int64_t v36 = 0;

  const int64_t v37 = 5792;

  const int64_t v38 = 2080;
  const int64_t v39 = 4448;

  const int64_t v40 = 2048;

  const int64_t v41 = 3104;

  const int64_t v42 = 3264;

  const int64_t v43 = 6944;

  const int64_t v44 = 7328;

  const int64_t v45 = 16;

  const int64_t v46 = 256;

  const int64_t v47 = 1;

  const int64_t v48 = 6;

  const int64_t v49 = 2;

  const int64_t v50 = 32;

  const int64_t v51 = 592;

  const int64_t v52 = 4096;

  const int64_t v53 = 36;

  const int64_t v54 = 8;

  const int64_t v55 = 40;

  const int64_t v56 = 37;

  const int64_t v57 = 0;

  const float v58 = 0.0f;

  const float v59 = 1.0f;

  const float v60 = 10.0f;

  const float v61 = -3.40282347E+38f;

  const int64_t v62 = 192;
  const int32_t v63 = 0;

  uint32_t v64 = (uint32_t) ((uint32_t) v63);

  const int64_t v65 = 1;

  const int64_t v66 = 1;

  const int64_t v67 = 1;

  int64_t v68 = v45 * v46;

  int64_t v69 = v67 * v68;

  pto::Shape<1, 1, 1, -1, -1> v70 = pto::Shape<1, 1, 1, -1, -1>(v65, v66, v67, v45, v46);

  pto::Stride<-1, -1, -1, -1, -1> v71 = pto::Stride<-1, -1, -1, -1, -1>(v66 * v69, v69, v68, v46, v47);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v72 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v70, v71);

  const int64_t v73 = 1;

  const int64_t v74 = 1;

  const int64_t v75 = 1;

  const int64_t v76 = 1;

  int64_t v77 = v46 * v47;

  int64_t v78 = v76 * v77;

  int64_t v79 = v75 * v78;

  pto::Shape<1, 1, 1, 1, -1> v80 = pto::Shape<1, 1, 1, 1, -1>(v73, v74, v75, v76, v46);

  pto::Stride<-1, -1, -1, -1, -1> v81 = pto::Stride<-1, -1, -1, -1, -1>(v74 * v79, v79, v78, v77, v47);

  GlobalTensor<float, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v82 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v80, v81);

  const int64_t v83 = 1;

  const int64_t v84 = 1;

  const int64_t v85 = 1;

  int64_t v86 = v48 * v45;

  int64_t v87 = v85 * v86;

  pto::Shape<1, 1, 1, -1, -1> v88 = pto::Shape<1, 1, 1, -1, -1>(v83, v84, v85, v48, v45);

  pto::Stride<-1, -1, -1, -1, -1> v89 = pto::Stride<-1, -1, -1, -1, -1>(v84 * v87, v87, v86, v45, v47);

  GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v90 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v4, v88, v89);

  const int64_t v91 = 1;

  const int64_t v92 = 1;

  const int64_t v93 = 1;

  int64_t v94 = v48 * v45;

  int64_t v95 = v93 * v94;

  pto::Shape<1, 1, 1, -1, -1> v96 = pto::Shape<1, 1, 1, -1, -1>(v91, v92, v93, v48, v45);

  pto::Stride<-1, -1, -1, -1, -1> v97 = pto::Stride<-1, -1, -1, -1, -1>(v92 * v95, v95, v94, v45, v47);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v98 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v5, v96, v97);

  const int64_t v99 = 1;

  const int64_t v100 = 1;

  const int64_t v101 = 1;

  int64_t v102 = v49 * v50;

  int64_t v103 = v101 * v102;

  pto::Shape<1, 1, 1, -1, -1> v104 = pto::Shape<1, 1, 1, -1, -1>(v99, v100, v101, v49, v50);

  pto::Stride<-1, -1, -1, -1, -1> v105 = pto::Stride<-1, -1, -1, -1, -1>(v100 * v103, v103, v102, v50, v47);

  GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v106 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v6, v104, v105);

  const int64_t v107 = 1;

  const int64_t v108 = 1;

  const int64_t v109 = 1;

  int64_t v110 = v51 * v52;

  int64_t v111 = v109 * v110;

  pto::Shape<1, 1, 1, -1, -1> v112 = pto::Shape<1, 1, 1, -1, -1>(v107, v108, v109, v51, v52);

  pto::Stride<-1, -1, -1, -1, -1> v113 = pto::Stride<-1, -1, -1, -1, -1>(v108 * v111, v111, v110, v52, v47);

  GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v114 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v7, v112, v113);

  const int64_t v115 = 1;

  const int64_t v116 = 1;

  const int64_t v117 = 1;

  int64_t v118 = v53 * v54;

  int64_t v119 = v117 * v118;

  pto::Shape<1, 1, 1, -1, -1> v120 = pto::Shape<1, 1, 1, -1, -1>(v115, v116, v117, v53, v54);

  pto::Stride<-1, -1, -1, -1, -1> v121 = pto::Stride<-1, -1, -1, -1, -1>(v116 * v119, v119, v118, v54, v47);

  GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v122 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v8, v120, v121);

  const int64_t v123 = 1;

  const int64_t v124 = 1;

  const int64_t v125 = 1;

  int64_t v126 = v48 * v52;

  int64_t v127 = v125 * v126;

  pto::Shape<1, 1, 1, -1, -1> v128 = pto::Shape<1, 1, 1, -1, -1>(v123, v124, v125, v48, v52);

  pto::Stride<-1, -1, -1, -1, -1> v129 = pto::Stride<-1, -1, -1, -1, -1>(v124 * v127, v127, v126, v52, v47);

  GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v130 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v9, v128, v129);

  const int64_t v131 = 1;

  const int64_t v132 = 1;

  const int64_t v133 = 1;

  int64_t v134 = v47 * v55;

  int64_t v135 = v133 * v134;

  pto::Shape<1, 1, 1, -1, -1> v136 = pto::Shape<1, 1, 1, -1, -1>(v131, v132, v133, v47, v55);

  pto::Stride<-1, -1, -1, -1, -1> v137 = pto::Stride<-1, -1, -1, -1, -1>(v132 * v135, v135, v134, v55, v47);

  const int64_t v139 = 1;

  const int64_t v140 = 1;

  const int64_t v141 = 1;

  int64_t v142 = v47 * v55;

  int64_t v143 = v141 * v142;

  pto::Shape<1, 1, 1, -1, -1> v144 = pto::Shape<1, 1, 1, -1, -1>(v139, v140, v141, v47, v55);

  pto::Stride<-1, -1, -1, -1, -1> v145 = pto::Stride<-1, -1, -1, -1, -1>(v140 * v143, v143, v142, v55, v47);

  const int64_t v147 = 1;

  const int64_t v148 = 1;

  const int64_t v149 = 1;

  int64_t v150 = v56 * v54;

  int64_t v151 = v149 * v150;

  pto::Shape<1, 1, 1, -1, -1> v152 = pto::Shape<1, 1, 1, -1, -1>(v147, v148, v149, v56, v54);

  pto::Stride<-1, -1, -1, -1, -1> v153 = pto::Stride<-1, -1, -1, -1, -1>(v148 * v151, v151, v150, v54, v47);

  const int64_t v155 = 1;

  const int64_t v156 = 1;

  const int64_t v157 = 1;

  int64_t v158 = v56 * v45;

  int64_t v159 = v157 * v158;

  pto::Shape<1, 1, 1, -1, -1> v160 = pto::Shape<1, 1, 1, -1, -1>(v155, v156, v157, v56, v45);

  pto::Stride<-1, -1, -1, -1, -1> v161 = pto::Stride<-1, -1, -1, -1, -1>(v156 * v159, v159, v158, v45, v47);

  const int64_t v163 = 1;

  const int64_t v164 = 1;

  const int64_t v165 = 1;

  int64_t v166 = v56 * v45;

  int64_t v167 = v165 * v166;

  pto::Shape<1, 1, 1, -1, -1> v168 = pto::Shape<1, 1, 1, -1, -1>(v163, v164, v165, v56, v45);

  pto::Stride<-1, -1, -1, -1, -1> v169 = pto::Stride<-1, -1, -1, -1, -1>(v164 * v167, v167, v166, v45, v47);

  Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v171 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v47, v46);

  uint64_t v172 = (uint64_t) v34;
  TASSIGN(v171, v172);

  __gm__ float* v173 = PTOAS__GLOBAL_TENSOR_DATA(v82);

  pto::Shape<1, 1, 1, 1, 256> v174 = pto::Shape<1, 1, 1, 1, 256>();

  pto::Stride<256, 256, 256, 256, 1> v175 = pto::Stride<256, 256, 256, 256, 1>();

  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 256>, pto::Stride<256, 256, 256, 256, 1>, pto::Layout::ND> v176 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 256>, pto::Stride<256, 256, 256, 256, 1>, pto::Layout::ND>(v173, v174, v175);
  set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
  TLOAD(v171, v176);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

  int64_t v177 = (int64_t) v20;

  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  if (v177 < v48) {

    bool v178 = v177 < v16;
    if (v178) {

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v179 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v47, v46);

      uint64_t v180 = (uint64_t) v35;
      TASSIGN(v179, v180);

      int64_t v181 = v177 < v57 ? v57 : v177;

      __gm__ float* v182 = PTOAS__GLOBAL_TENSOR_DATA(v72);

      const int64_t v183 = 0;

      const int64_t v184 = 256;

      pto::Shape<1, 1, 1, 1, 256> v185 = pto::Shape<1, 1, 1, 1, 256>();

      pto::Stride<256, 256, 256, 256, 1> v186 = pto::Stride<256, 256, 256, 256, 1>();

      GlobalTensor<float, pto::Shape<1, 1, 1, 1, 256>, pto::Stride<256, 256, 256, 256, 1>, pto::Layout::ND> v187 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 256>, pto::Stride<256, 256, 256, 256, 1>, pto::Layout::ND>(v182 + (v183 + v181 * v184), v185, v186);
      TLOAD(v179, v187);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

      float v188 = inv_cache;

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v189 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v47, v46);

      uint64_t v190 = (uint64_t) v35;
      TASSIGN(v189, v190);
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
      TMULS(v189, v179, v188);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v191 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v47, v46);

      uint64_t v192 = (uint64_t) v36;
      TASSIGN(v191, v192);
      pipe_barrier(PIPE_V);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v193 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v47, v46);

      uint64_t v194 = (uint64_t) v37;
      TASSIGN(v193, v194);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v195 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v47, v46);

      uint64_t v196 = (uint64_t) v37;
      TASSIGN(v195, v196);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v197 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v47, v46);

      uint64_t v198 = (uint64_t) v37;
      TASSIGN(v197, v198);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v199 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v47, v46);

      uint64_t v200 = (uint64_t) v37;
      TASSIGN(v199, v200);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v201 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v47, v46);

      uint64_t v202 = (uint64_t) v37;
      TASSIGN(v201, v202);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v203 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v47, v46);

      uint64_t v204 = (uint64_t) v36;
      TASSIGN(v203, v204);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v205 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v47, v46);

      uint64_t v206 = (uint64_t) v37;
      TASSIGN(v205, v206);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v207 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v47, v46);

      uint64_t v208 = (uint64_t) v37;
      TASSIGN(v207, v208);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v209 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v47, v46);

      uint64_t v210 = (uint64_t) v37;
      TASSIGN(v209, v210);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v211 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v47, v46);

      uint64_t v212 = (uint64_t) v37;
      TASSIGN(v211, v212);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v213 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v47, v46);

      uint64_t v214 = (uint64_t) v35;
      TASSIGN(v213, v214);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v215 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v47, v46);

      uint64_t v216 = (uint64_t) v35;
      TASSIGN(v215, v216);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v217 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v47, v46);

      uint64_t v218 = (uint64_t) v35;
      TASSIGN(v217, v218);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v219 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v47, v46);

      uint64_t v220 = (uint64_t) v35;
      TASSIGN(v219, v220);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v221 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v47, v46);

      uint64_t v222 = (uint64_t) v37;
      TASSIGN(v221, v222);

      lowlat_parallel_route::score(v221, v189, v58, v59, v60);
      pipe_barrier(PIPE_V);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v223 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v47, v46);

      uint64_t v224 = (uint64_t) v37;
      TASSIGN(v223, v224);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v225 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v47, v46);

      uint64_t v226 = (uint64_t) v34;
      TASSIGN(v225, v226);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v227 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v47, v46);

      uint64_t v228 = (uint64_t) v35;
      TASSIGN(v227, v228);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v229 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v47, v46);

      uint64_t v230 = (uint64_t) v36;
      TASSIGN(v229, v230);
      TEXPANDS(v229, v61);
      pipe_barrier(PIPE_V);
      uint16_t v231 = static_cast<uint16_t>(v57);
      uint16_t v232 = static_cast<uint16_t>(v57);
      TINSERT(v227, v229, v231, v232);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v233 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v47, v46);

      uint64_t v234 = (uint64_t) v34;
      TASSIGN(v233, v234);
      TADD(v233, v223, v225);
      pipe_barrier(PIPE_V);
      uint16_t v235 = static_cast<uint16_t>(v57);
      uint16_t v236 = static_cast<uint16_t>(v57);
      TINSERT(v227, v233, v235, v236);

      Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v237 = Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v47, v54);

      uint64_t v238 = (uint64_t) v38;
      TASSIGN(v237, v238);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v239 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v47, v46);

      uint64_t v240 = (uint64_t) v35;
      TASSIGN(v239, v240);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, 1, 256, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v241;

      uint64_t v242 = (uint64_t) v35;
      TASSIGN(v241, v242);

      Tile<TileType::Vec, float, 1, 192, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v243 = Tile<TileType::Vec, float, 1, 192, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v47, v62);

      uint64_t v244 = (uint64_t) v34;
      TASSIGN(v243, v244);

      Tile<TileType::Vec, uint32_t, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v245 = Tile<TileType::Vec, uint32_t, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v47, v46);

      uint64_t v246 = (uint64_t) v36;
      TASSIGN(v245, v246);

      Tile<TileType::Vec, float, 1, 192, BLayout::RowMajor, 1, 192, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v247;
      TRESHAPE(v247, v243);

      Tile<TileType::Vec, uint32_t, 1, 256, BLayout::RowMajor, 1, 256, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v248;
      TRESHAPE(v248, v245);
      pipe_barrier(PIPE_V);
      TCI<Tile<TileType::Vec, uint32_t, 1, 256, BLayout::RowMajor, 1, 256, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, Tile<TileType::Vec, float, 1, 192, BLayout::RowMajor, 1, 192, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, uint32_t, 0>(v248, v64, v247);

      Tile<TileType::Vec, float, 1, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v249 = Tile<TileType::Vec, float, 1, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v47, v33);

      uint64_t v250 = (uint64_t) v34;
      TASSIGN(v249, v250);

      Tile<TileType::Vec, float, 1, 512, BLayout::RowMajor, 1, 512, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v251;
      TRESHAPE(v251, v249);
      pipe_barrier(PIPE_V);
      TSORT32(v251, v241, v248);

      Tile<TileType::Vec, float, 1, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v252 = Tile<TileType::Vec, float, 1, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v47, v33);

      uint64_t v253 = (uint64_t) v35;
      TASSIGN(v252, v253);
      pipe_barrier(PIPE_V);
      TMRGSORT(v252, v249, v32);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v254 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v47, v46);

      uint64_t v255 = (uint64_t) v35;
      TASSIGN(v254, v255);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, 1, 256, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v256;

      uint64_t v257 = (uint64_t) v35;
      TASSIGN(v256, v257);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v258 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v47, v46);

      uint64_t v259 = (uint64_t) v39;
      TASSIGN(v258, v259);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, 1, 256, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v260;

      uint64_t v261 = (uint64_t) v39;
      TASSIGN(v260, v261);

      Tile<TileType::Vec, float, 1, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v262 = Tile<TileType::Vec, float, 1, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v47, v33);

      uint64_t v263 = (uint64_t) v34;
      TASSIGN(v262, v263);

      Tile<TileType::Vec, float, 1, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v264 = Tile<TileType::Vec, float, 1, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v47, v33);

      uint64_t v265 = (uint64_t) v36;
      TASSIGN(v264, v265);
      pipe_barrier(PIPE_V);
      TMRGSORT<Tile<TileType::Vec, float, 1, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, Tile<TileType::Vec, float, 1, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, 1, 256, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, 1, 256, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, false>(v264, v23, v262, v256, v260);

      Tile<TileType::Vec, float, 1, 16, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v266 = Tile<TileType::Vec, float, 1, 16, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v47, v45);

      uint64_t v267 = (uint64_t) v36;
      TASSIGN(v266, v267);

      Tile<TileType::Vec, float, 1, 16, BLayout::RowMajor, 1, 16, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v268;

      uint64_t v269 = (uint64_t) v36;
      TASSIGN(v268, v269);

      Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v270 = Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v47, v54);

      uint64_t v271 = (uint64_t) v34;
      TASSIGN(v270, v271);
      pipe_barrier(PIPE_V);
      TGATHER<Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, Tile<TileType::Vec, float, 1, 16, BLayout::RowMajor, 1, 16, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, MaskPattern::P1010>(v270, v268);

      Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 8, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v272;

      uint64_t v273 = (uint64_t) v38;
      TASSIGN(v272, v273);
      pipe_barrier(PIPE_V);
      TMOV(v272, v270);
      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

      Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v274 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v47, v54);

      uint64_t v275 = (uint64_t) v34;
      TASSIGN(v274, v275);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v276 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v47, v46);

      uint64_t v277 = (uint64_t) v37;
      TASSIGN(v276, v277);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, 1, 256, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v278;

      uint64_t v279 = (uint64_t) v37;
      TASSIGN(v278, v279);

      Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v280 = Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v47, v54);

      uint64_t v281 = (uint64_t) v38;
      TASSIGN(v280, v281);

      Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 8, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v282;

      uint64_t v283 = (uint64_t) v38;
      TASSIGN(v282, v283);

      Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v284 = Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v47, v54);

      uint64_t v285 = (uint64_t) v40;
      TASSIGN(v284, v285);

      Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v286 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v47, v54);

      uint64_t v287 = (uint64_t) v35;
      TASSIGN(v286, v287);
      pipe_barrier(PIPE_V);
      TGATHER(v286, v278, v282, v284);
      pipe_barrier(PIPE_V);
      uint16_t v288 = static_cast<uint16_t>(v57);
      uint16_t v289 = static_cast<uint16_t>(v57);
      TINSERT(v274, v286, v288, v289);

      Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v290 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v47, v54);

      uint64_t v291 = (uint64_t) v34;
      TASSIGN(v290, v291);

      Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v292 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v54, v54);

      uint64_t v293 = (uint64_t) v35;
      TASSIGN(v292, v293);
      pipe_barrier(PIPE_V);
      uint16_t v294 = static_cast<uint16_t>(v57);
      uint16_t v295 = static_cast<uint16_t>(v57);
      TINSERT(v292, v290, v294, v295);
      v292.SetValidShape(v47, v48);

      Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v296 = Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v54, v31);

      uint64_t v297 = (uint64_t) v34;
      TASSIGN(v296, v297);

      Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v298 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v47, v47);

      uint64_t v299 = (uint64_t) v36;
      TASSIGN(v298, v299);
      pipe_barrier(PIPE_V);
      TROWSUM(v298, v292, v296);

      Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v300 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v47, v48);

      uint64_t v301 = (uint64_t) v34;
      TASSIGN(v300, v301);
      pipe_barrier(PIPE_V);
      TROWEXPANDDIV(v300, v292, v298);

      Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v302 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v47, v48);

      uint64_t v303 = (uint64_t) v34;
      TASSIGN(v302, v303);
      pipe_barrier(PIPE_V);
      TMULS(v302, v300, v30);
      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
      v237.SetValidShape(v47, v48);

      __gm__ int32_t* v304 = PTOAS__GLOBAL_TENSOR_DATA(v90);

      const int64_t v305 = 0;

      const int64_t v306 = 16;

      pto::Shape<1, 1, 1, 1, 6> v307 = pto::Shape<1, 1, 1, 1, 6>();

      pto::Stride<16, 16, 16, 16, 1> v308 = pto::Stride<16, 16, 16, 16, 1>();

      GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 6>, pto::Stride<16, 16, 16, 16, 1>, pto::Layout::ND> v309 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 6>, pto::Stride<16, 16, 16, 16, 1>, pto::Layout::ND>(v304 + (v305 + v181 * v306), v307, v308);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
      TSTORE(v309, v237);

      Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v310 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v47, v48);

      uint64_t v311 = (uint64_t) v34;
      TASSIGN(v310, v311);

      Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, 6, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v312;

      uint64_t v313 = (uint64_t) v34;
      TASSIGN(v312, v313);

      __gm__ float* v314 = PTOAS__GLOBAL_TENSOR_DATA(v98);

      const int64_t v315 = 0;

      const int64_t v316 = 16;

      pto::Shape<1, 1, 1, 1, 6> v317 = pto::Shape<1, 1, 1, 1, 6>();

      pto::Stride<16, 16, 16, 16, 1> v318 = pto::Stride<16, 16, 16, 16, 1>();

      GlobalTensor<float, pto::Shape<1, 1, 1, 1, 6>, pto::Stride<16, 16, 16, 16, 1>, pto::Layout::ND> v319 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 6>, pto::Stride<16, 16, 16, 16, 1>, pto::Layout::ND>(v314 + (v315 + v181 * v316), v317, v318);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
      TSTORE(v319, v312);
    };
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);

    int64_t v320 = (v19)[v57];

    int64_t v321 = (v19)[(int64_t) ((uint64_t) ((int64_t) (int32_t) v320) + (uint64_t) v49)];

    int64_t v322 = (v19)[(int64_t) ((uint64_t) ((int64_t) v17) + (uint64_t) v49)];

    const int64_t v323 = 1;

    const int64_t v324 = 1;

    const int64_t v325 = 1;

    int64_t v326 = v49 * v50;

    int64_t v327 = v325 * v326;

    pto::Shape<1, 1, 1, -1, -1> v328 = pto::Shape<1, 1, 1, -1, -1>(v323, v324, v325, v49, v50);

    pto::Stride<-1, -1, -1, -1, -1> v329 = pto::Stride<-1, -1, -1, -1, -1>(v324 * v327, v327, v326, v50, v47);

    GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v330 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v6 + (int64_t) ((uint64_t) v322 - (uint64_t) v321) / v29, v328, v329);

    __gm__ int32_t* v331 = PTOAS__GLOBAL_TENSOR_DATA(v330);

    pto::Shape<1, 1, 1, 1, 1> v332 = pto::Shape<1, 1, 1, 1, 1>();

    pto::Stride<32, 32, 32, 32, 1> v333 = pto::Stride<32, 32, 32, 32, 1>();

    GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND> v334 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND>(v331, v332, v333);
    pto::comm::NotifyOp v335 = pto::comm::NotifyOp::AtomicAdd;
    pto::comm::TNOTIFY(v334, v28, v335);
    {

    __gm__ int32_t* v363 = PTOAS__GLOBAL_TENSOR_DATA(v106);

    pto::Shape<1, 1, 1, 1, 1> v364 = pto::Shape<1, 1, 1, 1, 1>();

    pto::Stride<32, 32, 32, 32, 1> v365 = pto::Stride<32, 32, 32, 32, 1>();

    GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND> v366 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND>(v363, v364, v365);

    int64_t v367 = (int64_t) ((uint64_t) ((int64_t) v18) * (uint64_t) v48);

    int32_t v368 = (int32_t) v367;
    pto::comm::WaitCmp v369 = pto::comm::WaitCmp::GE;
    pto::comm::TWAIT(v366, v368, v369);
    dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    }
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    if (v178) {
      int route_positions[6];
      lowlat_parallel_route::destinations(v4, v20, route_positions);
      for (int64_t v342 = v57; v342 < v48; v342 += v47) {

        int64_t v343 = (int64_t) ((uint64_t) v177 * (uint64_t) v48);

        int64_t v344 = (int64_t) ((uint64_t) v343 + (uint64_t) v342);

        int32_t v345 = route_positions[v342];

        int64_t v346 = (int64_t) v345;

        Tile<TileType::Vec, int8_t, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v347 = Tile<TileType::Vec, int8_t, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v47, v52);

        uint64_t v348 = (uint64_t) v34;
        TASSIGN(v347, uint64_t{147456});

        int64_t v349 = v177 < v57 ? v57 : v177;

        __gm__ int8_t* v350 = PTOAS__GLOBAL_TENSOR_DATA(v130);

        const int64_t v351 = 0;

        const int64_t v352 = 4096;

        pto::Shape<1, 1, 1, 1, 4096> v353 = pto::Shape<1, 1, 1, 1, 4096>();

        pto::Stride<4096, 4096, 4096, 4096, 1> v354 = pto::Stride<4096, 4096, 4096, 4096, 1>();

        GlobalTensor<int8_t, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND> v355 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND>(v350 + (v351 + v349 * v352), v353, v354);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);

        int64_t v356 = v346 < v57 ? v57 : v346;

        __gm__ int8_t* v357 = PTOAS__GLOBAL_TENSOR_DATA(v114);

        const int64_t v358 = 0;

        const int64_t v359 = 4096;

        pto::Shape<1, 1, 1, 1, 4096> v360 = pto::Shape<1, 1, 1, 1, 4096>();

        pto::Stride<4096, 4096, 4096, 4096, 1> v361 = pto::Stride<4096, 4096, 4096, 4096, 1>();

        GlobalTensor<int8_t, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND> v362 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND>(v357 + (v358 + v356 * v359), v360, v361);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        TSTORE(v362, v347);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
      };
    };
  } else {

    __gm__ int32_t* v363 = PTOAS__GLOBAL_TENSOR_DATA(v106);

    pto::Shape<1, 1, 1, 1, 1> v364 = pto::Shape<1, 1, 1, 1, 1>();

    pto::Stride<32, 32, 32, 32, 1> v365 = pto::Stride<32, 32, 32, 32, 1>();

    GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND> v366 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND>(v363, v364, v365);

    int64_t v367 = (int64_t) ((uint64_t) ((int64_t) v18) * (uint64_t) v48);

    int32_t v368 = (int32_t) v367;
    pto::comm::WaitCmp v369 = pto::comm::WaitCmp::GE;
    pto::comm::TWAIT(v366, v368, v369);
    dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    mk1_route::group(routes, v8, v4, v5, v10, v16, EVENT_ID2);
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);

    Tile<TileType::Vec, int8_t, 6, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v473 = Tile<TileType::Vec, int8_t, 6, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v52);

    uint64_t v474 = (uint64_t) v34;
    TASSIGN(v473, v474);

    __gm__ int8_t* v475 = PTOAS__GLOBAL_TENSOR_DATA(v130);

    pto::Shape<1, 1, 1, 6, 4096> v476 = pto::Shape<1, 1, 1, 6, 4096>();

    pto::Stride<24576, 24576, 24576, 4096, 1> v477 = pto::Stride<24576, 24576, 24576, 4096, 1>();

    GlobalTensor<int8_t, pto::Shape<1, 1, 1, 6, 4096>, pto::Stride<24576, 24576, 24576, 4096, 1>, pto::Layout::ND> v478 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, 6, 4096>, pto::Stride<24576, 24576, 24576, 4096, 1>, pto::Layout::ND>(v475, v476, v477);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);

    __gm__ int8_t* v479 = PTOAS__GLOBAL_TENSOR_DATA(v114);

    unsigned v480 = 2359296;

    pto::Shape<1, 1, 1, 6, 4096> v481 = pto::Shape<1, 1, 1, 6, 4096>();

    pto::Stride<24576, 24576, 24576, 4096, 1> v482 = pto::Stride<24576, 24576, 24576, 4096, 1>();

    GlobalTensor<int8_t, pto::Shape<1, 1, 1, 6, 4096>, pto::Stride<24576, 24576, 24576, 4096, 1>, pto::Layout::ND> v483 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, 6, 4096>, pto::Stride<24576, 24576, 24576, 4096, 1>, pto::Layout::ND>(v479 + v480, v481, v482);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
  }
  wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
  #endif // __DAV_VEC__

  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}

}
namespace route4 {

template <typename Tensor>
static __aicore__ inline auto PTOAS__GLOBAL_TENSOR_DATA(Tensor &tensor)
    -> decltype(tensor.data()) {
  return tensor.data();
}

enum class PTOAutoSyncTailMode : int {
  kBarrierAll = 0,
  kSetWaitMte3ToSEvent0 = 1,
};

static __aicore__ inline void ptoas_auto_sync_tail(
    PTOAutoSyncTailMode mode = PTOAutoSyncTailMode::kBarrierAll) {
  switch (mode) {
  case PTOAutoSyncTailMode::kSetWaitMte3ToSEvent0:
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    break;
  case PTOAutoSyncTailMode::kBarrierAll:
  default:
    pipe_barrier(PIPE_ALL);
    break;
  }
}

template <typename Ptr>
static __aicore__ inline void PTOAS__DCCI_SINGLE_CACHE_LINE(Ptr ptr) {
  dcci((__gm__ void*)ptr, cache_line_t::SINGLE_CACHE_LINE);
}

#if defined(__DAV_VEC__)
namespace lowlat_parallel_route {
constexpr int tokens = 6;
constexpr int topk = 6;
constexpr int id_stride = 16;
constexpr int expert_count = 256;
constexpr int slot_rows = 16;

template <int Rows, int Cols>
using I32Vec = Tile<TileType::Vec, int32_t, Rows, Cols, BLayout::RowMajor,
                    -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>;

static __aicore__ void destinations(__gm__ int32_t *indices, int token, int (&positions)[topk])
{
    I32Vec<tokens, id_stride> ids(tokens, id_stride);
    I32Vec<1, expert_count> slot_by_expert(1, expert_count);
    I32Vec<1, 40> rows_by_slot(1, 40);
    // Disjoint from the original sort, group and activation buffers.
    TASSIGN(ids, uint64_t{65536});
    TASSIGN(slot_by_expert, uint64_t{65920});
    TASSIGN(rows_by_slot, uint64_t{66944});
    using Shape = pto::Shape<1, 1, 1, tokens, id_stride>;
    using Stride = pto::Stride<96, 96, 96, id_stride, 1>;
    GlobalTensor<int32_t, Shape, Stride, pto::Layout::ND> src(indices, Shape(), Stride());
    TLOAD(ids, src);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    TEXPANDS(slot_by_expert, -1);
    TEXPANDS(rows_by_slot, 0);
    set_flag(PIPE_V, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID7);

    int distinct = 0;
    for (int row = 0; row <= token; ++row) {
        for (int k = 0; k < topk; ++k) {
            const int expert = ids.GetValue(row * id_stride + k);
            int slot = slot_by_expert.GetValue(expert);
            if (slot < 0) {
                slot = distinct++;
                slot_by_expert.SetValue(expert, slot);
            }
            const int pos = rows_by_slot.GetValue(slot);
            rows_by_slot.SetValue(slot, pos + 1);
            if (row == token) positions[k] = slot * slot_rows + pos;
        }
    }
}
using Score = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1,
                   SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>;

static __aicore__ inline void score(Score &out, Score &x, float zero, float one, float floor)
{
    Score relu(1, 256), abs_path(1, 256), mask(1, 256), exp_floor(1, 256);
    TASSIGN(relu, uint64_t{65536});
    TASSIGN(abs_path, uint64_t{66560});
    TASSIGN(mask, uint64_t{67584});
    TASSIGN(exp_floor, uint64_t{68608});

    TMAXS(relu, x, zero);
    TABS(abs_path, x);
    TNEG(mask, x);
    TMINS(exp_floor, x, zero);
    pipe_barrier(PIPE_V);
    TNEG(abs_path, abs_path);
    TSUBS(mask, mask, floor);
    TEXP(exp_floor, exp_floor);
    pipe_barrier(PIPE_V);
    TEXP(abs_path, abs_path);
    TMAXS(mask, mask, zero);
    pipe_barrier(PIPE_V);
    TADDS(abs_path, abs_path, one);
    TMINS(mask, mask, one);
    pipe_barrier(PIPE_V);
    TLOG(abs_path, abs_path);
    TMUL(mask, mask, exp_floor);
    pipe_barrier(PIPE_V);
    TADD(relu, relu, abs_path);
    pipe_barrier(PIPE_V);
    TMAX(relu, relu, mask);
    pipe_barrier(PIPE_V);
    TSQRT(out, relu);
}
} // namespace lowlat_parallel_route
#endif

static __aicore__ void route_sort_and_group_3(__gm__ float* v1, __gm__ float* v2, __gm__ float* v3, __gm__ int32_t* v4, __gm__ float* v5, __gm__ int32_t* v6, __gm__ int8_t* v7, __gm__ int32_t* v8, __gm__ int8_t* v9, __gm__ float* v10, __gm__ mk1_route::Record* routes, int64_t v16, int32_t v17, __gm__ int64_t* v18, int32_t v19, int32_t v20, float inv_cache) {
  using T = float;

  #if defined(__DAV_VEC__)
  set_mask_norm();
  set_vector_mask(-1, -1);
  const int64_t v21 = 288;
  const int32_t v22 = 258;
  pto::MrgSortExecutedNumList v23 = pto::MrgSortExecutedNumList{0, 0, 0, 0};
  const int64_t v24 = 576;
  const int32_t v25 = 36;
  const int32_t v26 = 256;
  const int32_t v27 = -1;
  const int32_t v28 = 43;
  const int32_t v29 = 1;

  const int64_t v30 = 4;
  const float v31 = 1.5f;
  const int64_t v32 = 128;
  const int32_t v33 = 64;
  const int64_t v34 = 512;

  const int64_t v35 = 7712;

  const int64_t v36 = 3424;

  const int64_t v37 = 0;

  const int64_t v38 = 5792;

  const int64_t v39 = 2080;
  const int64_t v40 = 4448;

  const int64_t v41 = 2048;

  const int64_t v42 = 3104;

  const int64_t v43 = 3264;

  const int64_t v44 = 6944;

  const int64_t v45 = 7328;

  const int64_t v46 = 16;

  const int64_t v47 = 256;

  const int64_t v48 = 1;

  const int64_t v49 = 6;

  const int64_t v50 = 2;

  const int64_t v51 = 32;

  const int64_t v52 = 592;

  const int64_t v53 = 4096;

  const int64_t v54 = 36;

  const int64_t v55 = 8;

  const int64_t v56 = 40;

  const int64_t v57 = 37;

  const int64_t v58 = 0;

  const float v59 = 0.0f;

  const float v60 = 1.0f;

  const float v61 = 10.0f;

  const float v62 = -3.40282347E+38f;

  const int64_t v63 = 192;
  const int32_t v64 = 0;

  uint32_t v65 = (uint32_t) ((uint32_t) v64);

  const int64_t v66 = 1;

  const int64_t v67 = 1;

  const int64_t v68 = 1;

  int64_t v69 = v46 * v47;

  int64_t v70 = v68 * v69;

  pto::Shape<1, 1, 1, -1, -1> v71 = pto::Shape<1, 1, 1, -1, -1>(v66, v67, v68, v46, v47);

  pto::Stride<-1, -1, -1, -1, -1> v72 = pto::Stride<-1, -1, -1, -1, -1>(v67 * v70, v70, v69, v47, v48);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v73 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v71, v72);

  const int64_t v74 = 1;

  const int64_t v75 = 1;

  const int64_t v76 = 1;

  const int64_t v77 = 1;

  int64_t v78 = v47 * v48;

  int64_t v79 = v77 * v78;

  int64_t v80 = v76 * v79;

  pto::Shape<1, 1, 1, 1, -1> v81 = pto::Shape<1, 1, 1, 1, -1>(v74, v75, v76, v77, v47);

  pto::Stride<-1, -1, -1, -1, -1> v82 = pto::Stride<-1, -1, -1, -1, -1>(v75 * v80, v80, v79, v78, v48);

  GlobalTensor<float, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v83 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v81, v82);

  const int64_t v84 = 1;

  const int64_t v85 = 1;

  const int64_t v86 = 1;

  int64_t v87 = v49 * v46;

  int64_t v88 = v86 * v87;

  pto::Shape<1, 1, 1, -1, -1> v89 = pto::Shape<1, 1, 1, -1, -1>(v84, v85, v86, v49, v46);

  pto::Stride<-1, -1, -1, -1, -1> v90 = pto::Stride<-1, -1, -1, -1, -1>(v85 * v88, v88, v87, v46, v48);

  GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v91 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v4, v89, v90);

  const int64_t v92 = 1;

  const int64_t v93 = 1;

  const int64_t v94 = 1;

  int64_t v95 = v49 * v46;

  int64_t v96 = v94 * v95;

  pto::Shape<1, 1, 1, -1, -1> v97 = pto::Shape<1, 1, 1, -1, -1>(v92, v93, v94, v49, v46);

  pto::Stride<-1, -1, -1, -1, -1> v98 = pto::Stride<-1, -1, -1, -1, -1>(v93 * v96, v96, v95, v46, v48);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v99 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v5, v97, v98);

  const int64_t v100 = 1;

  const int64_t v101 = 1;

  const int64_t v102 = 1;

  int64_t v103 = v50 * v51;

  int64_t v104 = v102 * v103;

  pto::Shape<1, 1, 1, -1, -1> v105 = pto::Shape<1, 1, 1, -1, -1>(v100, v101, v102, v50, v51);

  pto::Stride<-1, -1, -1, -1, -1> v106 = pto::Stride<-1, -1, -1, -1, -1>(v101 * v104, v104, v103, v51, v48);

  GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v107 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v6, v105, v106);

  const int64_t v108 = 1;

  const int64_t v109 = 1;

  const int64_t v110 = 1;

  int64_t v111 = v52 * v53;

  int64_t v112 = v110 * v111;

  pto::Shape<1, 1, 1, -1, -1> v113 = pto::Shape<1, 1, 1, -1, -1>(v108, v109, v110, v52, v53);

  pto::Stride<-1, -1, -1, -1, -1> v114 = pto::Stride<-1, -1, -1, -1, -1>(v109 * v112, v112, v111, v53, v48);

  GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v115 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v7, v113, v114);

  const int64_t v116 = 1;

  const int64_t v117 = 1;

  const int64_t v118 = 1;

  int64_t v119 = v54 * v55;

  int64_t v120 = v118 * v119;

  pto::Shape<1, 1, 1, -1, -1> v121 = pto::Shape<1, 1, 1, -1, -1>(v116, v117, v118, v54, v55);

  pto::Stride<-1, -1, -1, -1, -1> v122 = pto::Stride<-1, -1, -1, -1, -1>(v117 * v120, v120, v119, v55, v48);

  GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v123 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v8, v121, v122);

  const int64_t v124 = 1;

  const int64_t v125 = 1;

  const int64_t v126 = 1;

  int64_t v127 = v49 * v53;

  int64_t v128 = v126 * v127;

  pto::Shape<1, 1, 1, -1, -1> v129 = pto::Shape<1, 1, 1, -1, -1>(v124, v125, v126, v49, v53);

  pto::Stride<-1, -1, -1, -1, -1> v130 = pto::Stride<-1, -1, -1, -1, -1>(v125 * v128, v128, v127, v53, v48);

  GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v131 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v9, v129, v130);

  const int64_t v132 = 1;

  const int64_t v133 = 1;

  const int64_t v134 = 1;

  int64_t v135 = v48 * v56;

  int64_t v136 = v134 * v135;

  pto::Shape<1, 1, 1, -1, -1> v137 = pto::Shape<1, 1, 1, -1, -1>(v132, v133, v134, v48, v56);

  pto::Stride<-1, -1, -1, -1, -1> v138 = pto::Stride<-1, -1, -1, -1, -1>(v133 * v136, v136, v135, v56, v48);

  const int64_t v140 = 1;

  const int64_t v141 = 1;

  const int64_t v142 = 1;

  int64_t v143 = v48 * v56;

  int64_t v144 = v142 * v143;

  pto::Shape<1, 1, 1, -1, -1> v145 = pto::Shape<1, 1, 1, -1, -1>(v140, v141, v142, v48, v56);

  pto::Stride<-1, -1, -1, -1, -1> v146 = pto::Stride<-1, -1, -1, -1, -1>(v141 * v144, v144, v143, v56, v48);

  const int64_t v148 = 1;

  const int64_t v149 = 1;

  const int64_t v150 = 1;

  int64_t v151 = v57 * v55;

  int64_t v152 = v150 * v151;

  pto::Shape<1, 1, 1, -1, -1> v153 = pto::Shape<1, 1, 1, -1, -1>(v148, v149, v150, v57, v55);

  pto::Stride<-1, -1, -1, -1, -1> v154 = pto::Stride<-1, -1, -1, -1, -1>(v149 * v152, v152, v151, v55, v48);

  const int64_t v156 = 1;

  const int64_t v157 = 1;

  const int64_t v158 = 1;

  int64_t v159 = v57 * v46;

  int64_t v160 = v158 * v159;

  pto::Shape<1, 1, 1, -1, -1> v161 = pto::Shape<1, 1, 1, -1, -1>(v156, v157, v158, v57, v46);

  pto::Stride<-1, -1, -1, -1, -1> v162 = pto::Stride<-1, -1, -1, -1, -1>(v157 * v160, v160, v159, v46, v48);

  const int64_t v164 = 1;

  const int64_t v165 = 1;

  const int64_t v166 = 1;

  int64_t v167 = v57 * v46;

  int64_t v168 = v166 * v167;

  pto::Shape<1, 1, 1, -1, -1> v169 = pto::Shape<1, 1, 1, -1, -1>(v164, v165, v166, v57, v46);

  pto::Stride<-1, -1, -1, -1, -1> v170 = pto::Stride<-1, -1, -1, -1, -1>(v165 * v168, v168, v167, v46, v48);

  Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v172 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v47);

  uint64_t v173 = (uint64_t) v35;
  TASSIGN(v172, v173);

  __gm__ float* v174 = PTOAS__GLOBAL_TENSOR_DATA(v83);

  pto::Shape<1, 1, 1, 1, 256> v175 = pto::Shape<1, 1, 1, 1, 256>();

  pto::Stride<256, 256, 256, 256, 1> v176 = pto::Stride<256, 256, 256, 256, 1>();

  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 256>, pto::Stride<256, 256, 256, 256, 1>, pto::Layout::ND> v177 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 256>, pto::Stride<256, 256, 256, 256, 1>, pto::Layout::ND>(v174, v175, v176);
  set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
  TLOAD(v172, v177);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

  int64_t v178 = (int64_t) v19;

  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  if (v178 < v49) {

    bool v179 = v178 < v16;
    if (v179) {

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v180 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v47);

      uint64_t v181 = (uint64_t) v36;
      TASSIGN(v180, v181);

      int64_t v182 = v178 < v58 ? v58 : v178;

      __gm__ float* v183 = PTOAS__GLOBAL_TENSOR_DATA(v73);

      const int64_t v184 = 0;

      const int64_t v185 = 256;

      pto::Shape<1, 1, 1, 1, 256> v186 = pto::Shape<1, 1, 1, 1, 256>();

      pto::Stride<256, 256, 256, 256, 1> v187 = pto::Stride<256, 256, 256, 256, 1>();

      GlobalTensor<float, pto::Shape<1, 1, 1, 1, 256>, pto::Stride<256, 256, 256, 256, 1>, pto::Layout::ND> v188 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 256>, pto::Stride<256, 256, 256, 256, 1>, pto::Layout::ND>(v183 + (v184 + v182 * v185), v186, v187);
      TLOAD(v180, v188);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

      float v189 = inv_cache;

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v190 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v47);

      uint64_t v191 = (uint64_t) v36;
      TASSIGN(v190, v191);
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
      TMULS(v190, v180, v189);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v192 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v47);

      uint64_t v193 = (uint64_t) v37;
      TASSIGN(v192, v193);
      pipe_barrier(PIPE_V);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v194 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v47);

      uint64_t v195 = (uint64_t) v38;
      TASSIGN(v194, v195);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v196 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v47);

      uint64_t v197 = (uint64_t) v38;
      TASSIGN(v196, v197);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v198 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v47);

      uint64_t v199 = (uint64_t) v38;
      TASSIGN(v198, v199);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v200 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v47);

      uint64_t v201 = (uint64_t) v38;
      TASSIGN(v200, v201);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v202 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v47);

      uint64_t v203 = (uint64_t) v38;
      TASSIGN(v202, v203);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v204 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v47);

      uint64_t v205 = (uint64_t) v37;
      TASSIGN(v204, v205);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v206 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v47);

      uint64_t v207 = (uint64_t) v38;
      TASSIGN(v206, v207);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v208 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v47);

      uint64_t v209 = (uint64_t) v38;
      TASSIGN(v208, v209);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v210 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v47);

      uint64_t v211 = (uint64_t) v38;
      TASSIGN(v210, v211);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v212 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v47);

      uint64_t v213 = (uint64_t) v38;
      TASSIGN(v212, v213);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v214 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v47);

      uint64_t v215 = (uint64_t) v36;
      TASSIGN(v214, v215);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v216 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v47);

      uint64_t v217 = (uint64_t) v36;
      TASSIGN(v216, v217);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v218 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v47);

      uint64_t v219 = (uint64_t) v36;
      TASSIGN(v218, v219);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v220 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v47);

      uint64_t v221 = (uint64_t) v36;
      TASSIGN(v220, v221);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v222 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v47);

      uint64_t v223 = (uint64_t) v38;
      TASSIGN(v222, v223);

      lowlat_parallel_route::score(v222, v190, v59, v60, v61);
      pipe_barrier(PIPE_V);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v224 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v47);

      uint64_t v225 = (uint64_t) v38;
      TASSIGN(v224, v225);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v226 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v47);

      uint64_t v227 = (uint64_t) v35;
      TASSIGN(v226, v227);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v228 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v47);

      uint64_t v229 = (uint64_t) v36;
      TASSIGN(v228, v229);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v230 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v47);

      uint64_t v231 = (uint64_t) v37;
      TASSIGN(v230, v231);
      TEXPANDS(v230, v62);
      pipe_barrier(PIPE_V);
      uint16_t v232 = static_cast<uint16_t>(v58);
      uint16_t v233 = static_cast<uint16_t>(v58);
      TINSERT(v228, v230, v232, v233);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v234 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v47);

      uint64_t v235 = (uint64_t) v35;
      TASSIGN(v234, v235);
      TADD(v234, v224, v226);
      pipe_barrier(PIPE_V);
      uint16_t v236 = static_cast<uint16_t>(v58);
      uint16_t v237 = static_cast<uint16_t>(v58);
      TINSERT(v228, v234, v236, v237);

      Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v238 = Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v55);

      uint64_t v239 = (uint64_t) v39;
      TASSIGN(v238, v239);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v240 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v47);

      uint64_t v241 = (uint64_t) v36;
      TASSIGN(v240, v241);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, 1, 256, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v242;

      uint64_t v243 = (uint64_t) v36;
      TASSIGN(v242, v243);

      Tile<TileType::Vec, float, 1, 192, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v244 = Tile<TileType::Vec, float, 1, 192, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v63);

      uint64_t v245 = (uint64_t) v35;
      TASSIGN(v244, v245);

      Tile<TileType::Vec, uint32_t, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v246 = Tile<TileType::Vec, uint32_t, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v47);

      uint64_t v247 = (uint64_t) v37;
      TASSIGN(v246, v247);

      Tile<TileType::Vec, float, 1, 192, BLayout::RowMajor, 1, 192, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v248;
      TRESHAPE(v248, v244);

      Tile<TileType::Vec, uint32_t, 1, 256, BLayout::RowMajor, 1, 256, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v249;
      TRESHAPE(v249, v246);
      pipe_barrier(PIPE_V);
      TCI<Tile<TileType::Vec, uint32_t, 1, 256, BLayout::RowMajor, 1, 256, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, Tile<TileType::Vec, float, 1, 192, BLayout::RowMajor, 1, 192, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, uint32_t, 0>(v249, v65, v248);

      Tile<TileType::Vec, float, 1, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v250 = Tile<TileType::Vec, float, 1, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v34);

      uint64_t v251 = (uint64_t) v35;
      TASSIGN(v250, v251);

      Tile<TileType::Vec, float, 1, 512, BLayout::RowMajor, 1, 512, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v252;
      TRESHAPE(v252, v250);
      pipe_barrier(PIPE_V);
      TSORT32(v252, v242, v249);

      Tile<TileType::Vec, float, 1, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v253 = Tile<TileType::Vec, float, 1, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v34);

      uint64_t v254 = (uint64_t) v36;
      TASSIGN(v253, v254);
      pipe_barrier(PIPE_V);
      TMRGSORT(v253, v250, v33);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v255 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v47);

      uint64_t v256 = (uint64_t) v36;
      TASSIGN(v255, v256);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, 1, 256, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v257;

      uint64_t v258 = (uint64_t) v36;
      TASSIGN(v257, v258);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v259 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v47);

      uint64_t v260 = (uint64_t) v40;
      TASSIGN(v259, v260);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, 1, 256, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v261;

      uint64_t v262 = (uint64_t) v40;
      TASSIGN(v261, v262);

      Tile<TileType::Vec, float, 1, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v263 = Tile<TileType::Vec, float, 1, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v34);

      uint64_t v264 = (uint64_t) v35;
      TASSIGN(v263, v264);

      Tile<TileType::Vec, float, 1, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v265 = Tile<TileType::Vec, float, 1, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v34);

      uint64_t v266 = (uint64_t) v37;
      TASSIGN(v265, v266);
      pipe_barrier(PIPE_V);
      TMRGSORT<Tile<TileType::Vec, float, 1, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, Tile<TileType::Vec, float, 1, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, 1, 256, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, 1, 256, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, false>(v265, v23, v263, v257, v261);

      Tile<TileType::Vec, float, 1, 16, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v267 = Tile<TileType::Vec, float, 1, 16, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v46);

      uint64_t v268 = (uint64_t) v37;
      TASSIGN(v267, v268);

      Tile<TileType::Vec, float, 1, 16, BLayout::RowMajor, 1, 16, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v269;

      uint64_t v270 = (uint64_t) v37;
      TASSIGN(v269, v270);

      Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v271 = Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v55);

      uint64_t v272 = (uint64_t) v35;
      TASSIGN(v271, v272);
      pipe_barrier(PIPE_V);
      TGATHER<Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, Tile<TileType::Vec, float, 1, 16, BLayout::RowMajor, 1, 16, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, MaskPattern::P1010>(v271, v269);

      Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 8, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v273;

      uint64_t v274 = (uint64_t) v39;
      TASSIGN(v273, v274);
      pipe_barrier(PIPE_V);
      TMOV(v273, v271);
      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

      Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v275 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v55);

      uint64_t v276 = (uint64_t) v35;
      TASSIGN(v275, v276);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v277 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v47);

      uint64_t v278 = (uint64_t) v38;
      TASSIGN(v277, v278);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, 1, 256, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v279;

      uint64_t v280 = (uint64_t) v38;
      TASSIGN(v279, v280);

      Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v281 = Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v55);

      uint64_t v282 = (uint64_t) v39;
      TASSIGN(v281, v282);

      Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 8, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v283;

      uint64_t v284 = (uint64_t) v39;
      TASSIGN(v283, v284);

      Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v285 = Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v55);

      uint64_t v286 = (uint64_t) v41;
      TASSIGN(v285, v286);

      Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v287 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v55);

      uint64_t v288 = (uint64_t) v36;
      TASSIGN(v287, v288);
      pipe_barrier(PIPE_V);
      TGATHER(v287, v279, v283, v285);
      pipe_barrier(PIPE_V);
      uint16_t v289 = static_cast<uint16_t>(v58);
      uint16_t v290 = static_cast<uint16_t>(v58);
      TINSERT(v275, v287, v289, v290);

      Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v291 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v55);

      uint64_t v292 = (uint64_t) v35;
      TASSIGN(v291, v292);

      Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v293 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v55, v55);

      uint64_t v294 = (uint64_t) v36;
      TASSIGN(v293, v294);
      pipe_barrier(PIPE_V);
      uint16_t v295 = static_cast<uint16_t>(v58);
      uint16_t v296 = static_cast<uint16_t>(v58);
      TINSERT(v293, v291, v295, v296);
      v293.SetValidShape(v48, v49);

      Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v297 = Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v55, v32);

      uint64_t v298 = (uint64_t) v35;
      TASSIGN(v297, v298);

      Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v299 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v48);

      uint64_t v300 = (uint64_t) v37;
      TASSIGN(v299, v300);
      pipe_barrier(PIPE_V);
      TROWSUM(v299, v293, v297);

      Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v301 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v49);

      uint64_t v302 = (uint64_t) v35;
      TASSIGN(v301, v302);
      pipe_barrier(PIPE_V);
      TROWEXPANDDIV(v301, v293, v299);

      Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v303 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v49);

      uint64_t v304 = (uint64_t) v35;
      TASSIGN(v303, v304);
      pipe_barrier(PIPE_V);
      TMULS(v303, v301, v31);
      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
      v238.SetValidShape(v48, v49);

      __gm__ int32_t* v305 = PTOAS__GLOBAL_TENSOR_DATA(v91);

      const int64_t v306 = 0;

      const int64_t v307 = 16;

      pto::Shape<1, 1, 1, 1, 6> v308 = pto::Shape<1, 1, 1, 1, 6>();

      pto::Stride<16, 16, 16, 16, 1> v309 = pto::Stride<16, 16, 16, 16, 1>();

      GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 6>, pto::Stride<16, 16, 16, 16, 1>, pto::Layout::ND> v310 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 6>, pto::Stride<16, 16, 16, 16, 1>, pto::Layout::ND>(v305 + (v306 + v182 * v307), v308, v309);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
      TSTORE(v310, v238);

      Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v311 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v49);

      uint64_t v312 = (uint64_t) v35;
      TASSIGN(v311, v312);

      Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, 6, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v313;

      uint64_t v314 = (uint64_t) v35;
      TASSIGN(v313, v314);

      __gm__ float* v315 = PTOAS__GLOBAL_TENSOR_DATA(v99);

      const int64_t v316 = 0;

      const int64_t v317 = 16;

      pto::Shape<1, 1, 1, 1, 6> v318 = pto::Shape<1, 1, 1, 1, 6>();

      pto::Stride<16, 16, 16, 16, 1> v319 = pto::Stride<16, 16, 16, 16, 1>();

      GlobalTensor<float, pto::Shape<1, 1, 1, 1, 6>, pto::Stride<16, 16, 16, 16, 1>, pto::Layout::ND> v320 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 6>, pto::Stride<16, 16, 16, 16, 1>, pto::Layout::ND>(v315 + (v316 + v182 * v317), v318, v319);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
      TSTORE(v320, v313);
    };
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);

    int64_t v321 = (v18)[v58];

    int64_t v322 = (v18)[(int64_t) ((uint64_t) ((int64_t) (int32_t) v321) + (uint64_t) v50)];

    int64_t v323 = (v18)[(int64_t) ((uint64_t) ((int64_t) v17) + (uint64_t) v50)];

    const int64_t v324 = 1;

    const int64_t v325 = 1;

    const int64_t v326 = 1;

    int64_t v327 = v50 * v51;

    int64_t v328 = v326 * v327;

    pto::Shape<1, 1, 1, -1, -1> v329 = pto::Shape<1, 1, 1, -1, -1>(v324, v325, v326, v50, v51);

    pto::Stride<-1, -1, -1, -1, -1> v330 = pto::Stride<-1, -1, -1, -1, -1>(v325 * v328, v328, v327, v51, v48);

    GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v331 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v6 + (int64_t) ((uint64_t) v323 - (uint64_t) v322) / v30, v329, v330);

    __gm__ int32_t* v332 = PTOAS__GLOBAL_TENSOR_DATA(v331);

    pto::Shape<1, 1, 1, 1, 1> v333 = pto::Shape<1, 1, 1, 1, 1>();

    pto::Stride<32, 32, 32, 32, 1> v334 = pto::Stride<32, 32, 32, 32, 1>();

    GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND> v335 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND>(v332, v333, v334);
    pto::comm::NotifyOp v336 = pto::comm::NotifyOp::AtomicAdd;
    pto::comm::TNOTIFY(v335, v29, v336);
    {

    __gm__ int32_t* v364 = PTOAS__GLOBAL_TENSOR_DATA(v107);

    pto::Shape<1, 1, 1, 1, 1> v365 = pto::Shape<1, 1, 1, 1, 1>();

    pto::Stride<32, 32, 32, 32, 1> v366 = pto::Stride<32, 32, 32, 32, 1>();

    GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND> v367 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND>(v364, v365, v366);
    pto::comm::WaitCmp v368 = pto::comm::WaitCmp::GE;
    pto::comm::TWAIT(v367, v22, v368);
    dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    }
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    if (v179) {
      int route_positions[6];
      lowlat_parallel_route::destinations(v4, v19, route_positions);
      for (int64_t v343 = v58; v343 < v49; v343 += v48) {

        int64_t v344 = (int64_t) ((uint64_t) v178 * (uint64_t) v49);

        int64_t v345 = (int64_t) ((uint64_t) v344 + (uint64_t) v343);

        int32_t v346 = route_positions[v343];

        int64_t v347 = (int64_t) v346;

        Tile<TileType::Vec, int8_t, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v348 = Tile<TileType::Vec, int8_t, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v48, v53);

        uint64_t v349 = (uint64_t) v35;
        TASSIGN(v348, uint64_t{147456});

        int64_t v350 = v178 < v58 ? v58 : v178;

        __gm__ int8_t* v351 = PTOAS__GLOBAL_TENSOR_DATA(v131);

        const int64_t v352 = 0;

        const int64_t v353 = 4096;

        pto::Shape<1, 1, 1, 1, 4096> v354 = pto::Shape<1, 1, 1, 1, 4096>();

        pto::Stride<4096, 4096, 4096, 4096, 1> v355 = pto::Stride<4096, 4096, 4096, 4096, 1>();

        GlobalTensor<int8_t, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND> v356 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND>(v351 + (v352 + v350 * v353), v354, v355);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);

        int64_t v357 = v347 < v58 ? v58 : v347;

        __gm__ int8_t* v358 = PTOAS__GLOBAL_TENSOR_DATA(v115);

        const int64_t v359 = 0;

        const int64_t v360 = 4096;

        pto::Shape<1, 1, 1, 1, 4096> v361 = pto::Shape<1, 1, 1, 1, 4096>();

        pto::Stride<4096, 4096, 4096, 4096, 1> v362 = pto::Stride<4096, 4096, 4096, 4096, 1>();

        GlobalTensor<int8_t, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND> v363 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND>(v358 + (v359 + v357 * v360), v361, v362);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        TSTORE(v363, v348);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
      };
    };
  } else {

    __gm__ int32_t* v364 = PTOAS__GLOBAL_TENSOR_DATA(v107);

    pto::Shape<1, 1, 1, 1, 1> v365 = pto::Shape<1, 1, 1, 1, 1>();

    pto::Stride<32, 32, 32, 32, 1> v366 = pto::Stride<32, 32, 32, 32, 1>();

    GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND> v367 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND>(v364, v365, v366);
    pto::comm::WaitCmp v368 = pto::comm::WaitCmp::GE;
    pto::comm::TWAIT(v367, v22, v368);
    dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    mk1_route::group(routes, v8, v4, v5, v10, v16, EVENT_ID2);
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);

    Tile<TileType::Vec, int8_t, 6, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v472 = Tile<TileType::Vec, int8_t, 6, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v49, v53);

    uint64_t v473 = (uint64_t) v35;
    TASSIGN(v472, v473);

    __gm__ int8_t* v474 = PTOAS__GLOBAL_TENSOR_DATA(v131);

    pto::Shape<1, 1, 1, 6, 4096> v475 = pto::Shape<1, 1, 1, 6, 4096>();

    pto::Stride<24576, 24576, 24576, 4096, 1> v476 = pto::Stride<24576, 24576, 24576, 4096, 1>();

    GlobalTensor<int8_t, pto::Shape<1, 1, 1, 6, 4096>, pto::Stride<24576, 24576, 24576, 4096, 1>, pto::Layout::ND> v477 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, 6, 4096>, pto::Stride<24576, 24576, 24576, 4096, 1>, pto::Layout::ND>(v474, v475, v476);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);

    __gm__ int8_t* v478 = PTOAS__GLOBAL_TENSOR_DATA(v115);

    unsigned v479 = 2359296;

    pto::Shape<1, 1, 1, 6, 4096> v480 = pto::Shape<1, 1, 1, 6, 4096>();

    pto::Stride<24576, 24576, 24576, 4096, 1> v481 = pto::Stride<24576, 24576, 24576, 4096, 1>();

    GlobalTensor<int8_t, pto::Shape<1, 1, 1, 6, 4096>, pto::Stride<24576, 24576, 24576, 4096, 1>, pto::Layout::ND> v482 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, 6, 4096>, pto::Stride<24576, 24576, 24576, 4096, 1>, pto::Layout::ND>(v478 + v479, v480, v481);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
  }
  wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
  #endif // __DAV_VEC__

  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}

}

// Expert Vector PTO lowering, including the wave-two tail partner.

namespace expert {
#if defined(__CPU_SIM) || defined(__COSTMODEL)
#define PYPTO_SPLIT_RUNTIME_LANE_ARG(subblock_id)
#else
#define PYPTO_SPLIT_RUNTIME_LANE_ARG(subblock_id) , subblock_id
#endif

template <typename Tensor>
static __aicore__ inline auto PTOAS__GLOBAL_TENSOR_DATA(Tensor &tensor)
    -> decltype(tensor.data()) {
  return tensor.data();
}

enum class PTOAutoSyncTailMode : int {
  kBarrierAll = 0,
  kSetWaitMte3ToSEvent0 = 1,
};

static __aicore__ inline void ptoas_auto_sync_tail(
    PTOAutoSyncTailMode mode = PTOAutoSyncTailMode::kBarrierAll) {
  switch (mode) {
  case PTOAutoSyncTailMode::kSetWaitMte3ToSEvent0:
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    break;
  case PTOAutoSyncTailMode::kBarrierAll:
  default:
    pipe_barrier(PIPE_ALL);
    break;
  }
}

template <typename Ptr>
static __aicore__ inline void PTOAS__DCCI_SINGLE_CACHE_LINE(Ptr ptr) {
  dcci((__gm__ void*)ptr, cache_line_t::SINGLE_CACHE_LINE);
}

static __aicore__ void exp_routed_balanced_aiv(__gm__ bfloat16_t* v1, __gm__ mk1_route::Record* routes, __gm__ int8_t* v5, __gm__ int8_t* v6, __gm__ int8_t* v7, __gm__ float* v8, __gm__ float* v9, __gm__ int8_t* v12, __gm__ float* v13, __gm__ float* v14, int32_t v15, int32_t v16, int32_t v17, bool run_partner_tail) {
  using T = float;

  #if defined(__DAV_VEC__)
  set_mask_norm();
  set_vector_mask(-1, -1);
  const int32_t v18 = 0;

  const int64_t v19 = 65600;

  const int64_t v20 = 73792;

  const int64_t v21 = 65536;

  const int64_t v22 = 65568;

  const int64_t v23 = 81984;

  const int64_t v24 = 98368;

  const int64_t v25 = 592;

  const int64_t v26 = 4096;

  const int64_t v27 = 1;

  const int64_t v28 = 37;

  const int64_t v29 = 8;

  const int64_t v30 = 257;

  const int64_t v31 = 256;

  const int64_t v32 = 16;

  const int64_t v33 = 24;

  const int64_t v34 = 0;

  const int64_t v35 = 15;

  const float v36 = 10.0f;

  const float v37 = -10.0f;

  const float v38 = 1.0f;

  const float v39 = 9.99999974E-5f;

  const float v40 = 127.0f;

  const int64_t v41 = 2;

  const int64_t v42 = 512;

  const int64_t v43 = 1;

  const int64_t v44 = 1;

  const int64_t v45 = 1;

  int64_t v46 = v25 * v26;

  int64_t v47 = v45 * v46;

  pto::Shape<1, 1, 1, -1, -1> v48 = pto::Shape<1, 1, 1, -1, -1>(v43, v44, v45, v25, v26);

  pto::Stride<-1, -1, -1, -1, -1> v49 = pto::Stride<-1, -1, -1, -1, -1>(v44 * v47, v47, v46, v26, v27);

  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v50 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v48, v49);

  const int64_t v51 = 1;

  const int64_t v52 = 1;

  const int64_t v53 = 1;

  int64_t v54 = v30 * v31;

  int64_t v55 = v53 * v54;

  pto::Shape<1, 1, 1, -1, -1> v56 = pto::Shape<1, 1, 1, -1, -1>(v51, v52, v53, v30, v31);

  pto::Stride<-1, -1, -1, -1, -1> v57 = pto::Stride<-1, -1, -1, -1, -1>(v52 * v55, v55, v54, v31, v27);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v58 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v8, v56, v57);

  const int64_t v59 = 1;

  const int64_t v60 = 1;

  const int64_t v61 = 1;

  int64_t v62 = v30 * v31;

  int64_t v63 = v61 * v62;

  pto::Shape<1, 1, 1, -1, -1> v64 = pto::Shape<1, 1, 1, -1, -1>(v59, v60, v61, v30, v31);

  pto::Stride<-1, -1, -1, -1, -1> v65 = pto::Stride<-1, -1, -1, -1, -1>(v60 * v63, v63, v62, v31, v27);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v66 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v9, v64, v65);

  const int64_t v67 = 1;

  const int64_t v68 = 1;

  const int64_t v69 = 1;

  int64_t v70 = v28 * v32;

  int64_t v71 = v69 * v70;

  pto::Shape<1, 1, 1, -1, -1> v72 = pto::Shape<1, 1, 1, -1, -1>(v67, v68, v69, v28, v32);

  pto::Stride<-1, -1, -1, -1, -1> v73 = pto::Stride<-1, -1, -1, -1, -1>(v68 * v71, v71, v70, v32, v27);

  const int64_t v75 = 1;

  const int64_t v76 = 1;

  const int64_t v77 = 1;

  int64_t v78 = v28 * v32;

  int64_t v79 = v77 * v78;

  pto::Shape<1, 1, 1, -1, -1> v80 = pto::Shape<1, 1, 1, -1, -1>(v75, v76, v77, v28, v32);

  pto::Stride<-1, -1, -1, -1, -1> v81 = pto::Stride<-1, -1, -1, -1, -1>(v76 * v79, v79, v78, v32, v27);

  const int64_t v83 = 1;

  const int64_t v84 = 1;

  const int64_t v85 = 1;

  int64_t v86 = v30 * v26;

  int64_t v87 = v85 * v86;

  pto::Shape<1, 1, 1, -1, -1> v88 = pto::Shape<1, 1, 1, -1, -1>(v83, v84, v85, v30, v26);

  pto::Stride<-1, -1, -1, -1, -1> v89 = pto::Stride<-1, -1, -1, -1, -1>(v84 * v87, v87, v86, v26, v27);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v90 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v13, v88, v89);

  Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v91 = Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v31);

  uint64_t v92 = (uint64_t) v19;
  TASSIGN(v91, v92);

  Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v93 = Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v31);

  uint64_t v94 = (uint64_t) v20;
  TASSIGN(v93, v94);
  auto v95 = TPipe<0, Direction::DIR_BOTH, 32768, 2, 2, false>(v14, v18, v18);

  set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
  set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
  for (int64_t v96 = (int64_t) v15; v96 < (run_partner_tail ? 24 : v28); v96 += v33) {

    const uint32_t route_header = mk1_route::load(routes + v96, v17);
    int32_t v97 = mk1_route::slot(route_header);

    int64_t v98 = (int64_t) v97;

    int32_t v99 = mk1_route::expert(route_header);

    int64_t v100 = (int64_t) v99;

    int32_t v101 = mk1_route::rows(route_header);

    int64_t v102 = (int64_t) ((uint64_t) v98 * (uint64_t) v32);

    int64_t v103 = (int64_t) ((uint64_t) ((int64_t) v101) + (uint64_t) v35);

    const int64_t v104 = 1;

    const int64_t v105 = 0;

    int64_t v106 = v103 / v32;

    bool v107 = v103 < v105;

    bool v108 = v32 < v105;

    bool v109 = v107 == v108;

    for (int64_t v110 = v34; v110 < (v103 % v32 != v105 && v107 != v108 ? v106 - v104 : v106); v110 += v27) {

      int64_t v111 = (int64_t) ((uint64_t) v110 * (uint64_t) v32);

      int64_t v112 = (int64_t) ((uint64_t) v102 + (uint64_t) v111);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v113 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v31);

      uint64_t v114 = (uint64_t) v19;
      TASSIGN(v113, v114);

      int64_t v115 = v100 < v34 ? v34 : v100;

      __gm__ float* v116 = PTOAS__GLOBAL_TENSOR_DATA(v58);

      const int64_t v117 = 0;

      const int64_t v118 = 256;

      pto::Shape<1, 1, 1, 1, 256> v119 = pto::Shape<1, 1, 1, 1, 256>();

      pto::Stride<256, 256, 256, 256, 1> v120 = pto::Stride<256, 256, 256, 256, 1>();

      GlobalTensor<float, pto::Shape<1, 1, 1, 1, 256>, pto::Stride<256, 256, 256, 256, 1>, pto::Layout::ND> v121 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 256>, pto::Stride<256, 256, 256, 256, 1>, pto::Layout::ND>(v116 + (v117 + v115 * v118), v119, v120);
      wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
      TLOAD(v113, v121);

      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v122 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v31);

      uint64_t v123 = (uint64_t) v20;
      TASSIGN(v122, v123);

      __gm__ float* v124 = PTOAS__GLOBAL_TENSOR_DATA(v66);

      const int64_t v125 = 0;

      const int64_t v126 = 256;

      pto::Shape<1, 1, 1, 1, 256> v127 = pto::Shape<1, 1, 1, 1, 256>();

      pto::Stride<256, 256, 256, 256, 1> v128 = pto::Stride<256, 256, 256, 256, 1>();

      GlobalTensor<float, pto::Shape<1, 1, 1, 1, 256>, pto::Stride<256, 256, 256, 256, 1>, pto::Layout::ND> v129 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 256>, pto::Stride<256, 256, 256, 256, 1>, pto::Layout::ND>(v124 + (v125 + v115 * v126), v127, v128);
      TLOAD(v122, v129);

      int64_t v130 = (int64_t) ((uint64_t) ((int64_t) v17) * (uint64_t) v29);

      Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v131 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v29);

      uint64_t v132 = (uint64_t) v21;
      TASSIGN(v131, v132);

      int64_t v133 = v98 < v34 ? v34 : v98;

      int64_t v134 = v130 < v34 ? v34 : v130;

      const int64_t v136 = 0;

      const int64_t v137 = 16;

      pto::Shape<1, 1, 1, 1, 8> v138 = pto::Shape<1, 1, 1, 1, 8>();

      pto::Stride<16, 16, 16, 16, 1> v139 = pto::Stride<16, 16, 16, 16, 1>();

      Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v141 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v27);

      uint64_t v142 = mk1_route::record_ub + 0;
      TASSIGN(v141, v142);

      Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v143 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v29);

      uint64_t v144 = (uint64_t) v22;
      TASSIGN(v143, v144);

      const int64_t v146 = 0;

      const int64_t v147 = 16;

      pto::Shape<1, 1, 1, 1, 8> v148 = pto::Shape<1, 1, 1, 1, 8>();

      pto::Stride<16, 16, 16, 16, 1> v149 = pto::Stride<16, 16, 16, 16, 1>();

      Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v151 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v27);

      uint64_t v152 = (uint64_t) v22;
      TASSIGN(v151, v152);

      const int32_t v153 = 8;

      const int32_t v154 = 256;

      Tile<TileType::Vec, int32_t, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v155 = Tile<TileType::Vec, int32_t, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v153, v154);
      TPOP<TPipe<0, Direction::DIR_BOTH, 32768, 2, 2, false>, Tile<TileType::Vec, int32_t, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, TileSplitAxis::TILE_UP_DOWN>(v95, v155 PYPTO_SPLIT_RUNTIME_LANE_ARG(v17));
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

      const int32_t v156 = 8;

      const int32_t v157 = 256;

      Tile<TileType::Vec, int32_t, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v158 = Tile<TileType::Vec, int32_t, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v156, v157);
      TPOP<TPipe<0, Direction::DIR_BOTH, 32768, 2, 2, false>, Tile<TileType::Vec, int32_t, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, TileSplitAxis::TILE_UP_DOWN>(v95, v158 PYPTO_SPLIT_RUNTIME_LANE_ARG(v17));
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

      Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v159 = Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v31);

      uint64_t v160 = (uint64_t) v23;
      TASSIGN(v159, v160);
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
      RoundMode v161 = RoundMode::CAST_NONE;
      SaturationMode v162 = SaturationMode::OFF;
      TCVT(v159, v155, v161, v162);
      TFREE<TPipe<0, Direction::DIR_BOTH, 32768, 2, 2, false>, TileSplitAxis::TILE_UP_DOWN>(v95);

      Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v163 = Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v31);

      uint64_t v164 = (uint64_t) v24;
      TASSIGN(v163, v164);
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
      RoundMode v165 = RoundMode::CAST_NONE;
      SaturationMode v166 = SaturationMode::OFF;
      TCVT(v163, v158, v165, v166);
      TFREE<TPipe<0, Direction::DIR_BOTH, 32768, 2, 2, false>, TileSplitAxis::TILE_UP_DOWN>(v95);

      Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v167 = Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v31);

      uint64_t v168 = (uint64_t) v23;
      TASSIGN(v167, v168);
      pipe_barrier(PIPE_V);
      TROWEXPANDMUL(v167, v159, v141);

      Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v169 = Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v31);

      uint64_t v170 = (uint64_t) v23;
      TASSIGN(v169, v170);
      pipe_barrier(PIPE_V);
      TCOLEXPANDMUL(v169, v167, v113);

      Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v171 = Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v31);

      uint64_t v172 = (uint64_t) v24;
      TASSIGN(v171, v172);
      TROWEXPANDMUL(v171, v163, v141);

      Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v173 = Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v31);

      uint64_t v174 = (uint64_t) v24;
      TASSIGN(v173, v174);
      pipe_barrier(PIPE_V);
      TCOLEXPANDMUL(v173, v171, v122);

      Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v175 = Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v31);

      uint64_t v176 = (uint64_t) v19;
      TASSIGN(v175, v176);
      TMINS(v175, v169, v36);

      Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v177 = Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v31);

      uint64_t v178 = (uint64_t) v20;
      TASSIGN(v177, v178);
      pipe_barrier(PIPE_V);
      TMINS(v177, v173, v36);

      Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v179 = Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v31);

      uint64_t v180 = (uint64_t) v20;
      TASSIGN(v179, v180);
      pipe_barrier(PIPE_V);
      TMAXS(v179, v177, v37);

      Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v181 = Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v31);

      uint64_t v182 = (uint64_t) v23;
      TASSIGN(v181, v182);
      TNEG(v181, v91);

      Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v183 = Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v31);

      uint64_t v184 = (uint64_t) v23;
      TASSIGN(v183, v184);
      pipe_barrier(PIPE_V);
      TEXP(v183, v181);

      Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v185 = Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v31);

      uint64_t v186 = (uint64_t) v23;
      TASSIGN(v185, v186);
      pipe_barrier(PIPE_V);
      TADDS(v185, v183, v38);

      Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v187 = Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v31);

      uint64_t v188 = (uint64_t) v24;
      TASSIGN(v187, v188);
      pipe_barrier(PIPE_V);
      TRECIP(v187, v185);

      Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v189 = Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v31);

      uint64_t v190 = (uint64_t) v23;
      TASSIGN(v189, v190);
      pipe_barrier(PIPE_V);
      TMUL(v189, v91, v187);

      Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v191 = Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v31);

      uint64_t v192 = (uint64_t) v23;
      TASSIGN(v191, v192);
      pipe_barrier(PIPE_V);
      TMUL(v191, v189, v93);

      Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v193 = Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v29, v31);

      uint64_t v194 = (uint64_t) v23;
      TASSIGN(v193, v194);
      pipe_barrier(PIPE_V);
      TFILLPAD<pto::TFillPadMode::InPlace>(v193, v191);
      v193.SetValidShape(v29, v31);

      Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v195 = Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v29, v31);

      uint64_t v196 = (uint64_t) v24;
      TASSIGN(v195, v196);
      pipe_barrier(PIPE_V);
      TNEG(v195, v193);

      Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v197 = Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v29, v31);

      uint64_t v198 = (uint64_t) v24;
      TASSIGN(v197, v198);
      pipe_barrier(PIPE_V);
      TMAX(v197, v193, v195);

      Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v199 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v29);

      uint64_t v200 = (uint64_t) v20;
      TASSIGN(v199, v200);
      TEXPANDS(v199, v39);

      Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v201 = Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v31);

      uint64_t v202 = (uint64_t) v19;
      TASSIGN(v201, v202);

      Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v203 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v27);

      uint64_t v204 = (uint64_t) v21;
      TASSIGN(v203, v204);
      pipe_barrier(PIPE_V);
      TROWMAX(v203, v197, v201);

      Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v205 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v29);

      uint64_t v206 = (uint64_t) v21;
      TASSIGN(v205, v206);

      Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v207 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v29);

      uint64_t v208 = (uint64_t) v24;
      TASSIGN(v207, v208);
      pipe_barrier(PIPE_V);
      TMAX(v207, v199, v205);

      Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v209 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v29);

      uint64_t v210 = (uint64_t) v19;
      TASSIGN(v209, v210);
      TEXPANDS(v209, v40);

      Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v211 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v29);

      uint64_t v212 = (uint64_t) v24;
      TASSIGN(v211, v212);
      pipe_barrier(PIPE_V);
      TDIV(v211, v209, v207);

      Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v213 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v29);

      uint64_t v214 = (uint64_t) v19;
      TASSIGN(v213, v214);
      pipe_barrier(PIPE_V);
      TRECIP(v213, v211);

      Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v215 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v27);

      uint64_t v216 = (uint64_t) v19;
      TASSIGN(v215, v216);

      Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v217 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v27);

      uint64_t v218 = (uint64_t) v24;
      TASSIGN(v217, v218);

      Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v219 = Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v29, v31);

      uint64_t v220 = (uint64_t) v23;
      TASSIGN(v219, v220);
      TROWEXPANDMUL(v219, v193, v217);

      Tile<TileType::Vec, int32_t, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v221 = Tile<TileType::Vec, int32_t, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v29, v31);

      uint64_t v222 = (uint64_t) v23;
      TASSIGN(v221, v222);
      pipe_barrier(PIPE_V);
      RoundMode v223 = RoundMode::CAST_RINT;
      SaturationMode v224 = SaturationMode::ON;
      TCVT(v221, v219, v223, v224);

      Tile<TileType::Vec, half, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v225 = Tile<TileType::Vec, half, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v29, v31);

      uint64_t v226 = (uint64_t) v24;
      TASSIGN(v225, v226);
      pipe_barrier(PIPE_V);
      RoundMode v227 = RoundMode::CAST_ROUND;
      SaturationMode v228 = SaturationMode::OFF;
      TCVT(v225, v221, v227, v228);

      Tile<TileType::Vec, int8_t, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v229 = Tile<TileType::Vec, int8_t, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v29, v31);

      uint64_t v230 = (uint64_t) v23;
      TASSIGN(v229, v230);
      pipe_barrier(PIPE_V);
      RoundMode v231 = RoundMode::CAST_TRUNC;
      SaturationMode v232 = SaturationMode::ON;
      TCVT(v229, v225, v231, v232);
      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

      Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v233 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v29);

      uint64_t v234 = (uint64_t) v19;
      TASSIGN(v233, v234);

      Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v235 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v29);

      uint64_t v236 = mk1_route::record_ub + 32;
      TASSIGN(v235, v236);

      Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v237 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v29);

      uint64_t v238 = (uint64_t) v21;
      TASSIGN(v237, v238);
      TMUL(v237, v233, v235);
      set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);

      Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v239 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v27);

      uint64_t v240 = (uint64_t) v21;
      TASSIGN(v239, v240);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
      TPUSH<TPipe<0, Direction::DIR_BOTH, 32768, 2, 2, false>, Tile<TileType::Vec, int8_t, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>, TileSplitAxis::TILE_UP_DOWN>(v95, v229 PYPTO_SPLIT_RUNTIME_LANE_ARG(v17));
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
      wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
      wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
      for (int64_t v241 = v34; v241 < v29; v241 += v41) {

        int64_t v242 = (int64_t) ((uint64_t) v241 * (uint64_t) v42);

        int64_t v243 = (int64_t) ((uint64_t) v112 + (uint64_t) v130);

        int64_t v244 = (int64_t) ((uint64_t) v242 + (uint64_t) v42);

        Tile<TileType::Vec, float, 1, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v245 = Tile<TileType::Vec, float, 1, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v42);

        uint64_t v246 = (uint64_t) v19;
        TASSIGN(v245, v246);

        int64_t v247 = v242 < v34 ? v34 : v242;

        __gm__ float* v248 = PTOAS__GLOBAL_TENSOR_DATA(v90);

        const int64_t v249 = 0;

        const int64_t v250 = 4096;

        pto::Shape<1, 1, 1, 1, 512> v251 = pto::Shape<1, 1, 1, 1, 512>();

        pto::Stride<4096, 4096, 4096, 4096, 1> v252 = pto::Stride<4096, 4096, 4096, 4096, 1>();

        GlobalTensor<float, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND> v253 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND>(v248 + (v249 + v115 * v250 + v247), v251, v252);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
        TLOAD(v245, v253);

        Tile<TileType::Vec, float, 1, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v254 = Tile<TileType::Vec, float, 1, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v42);

        uint64_t v255 = (uint64_t) v20;
        TASSIGN(v254, v255);

        int64_t v256 = v244 < v34 ? v34 : v244;

        __gm__ float* v257 = PTOAS__GLOBAL_TENSOR_DATA(v90);

        const int64_t v258 = 0;

        const int64_t v259 = 4096;

        pto::Shape<1, 1, 1, 1, 512> v260 = pto::Shape<1, 1, 1, 1, 512>();

        pto::Stride<4096, 4096, 4096, 4096, 1> v261 = pto::Stride<4096, 4096, 4096, 4096, 1>();

        GlobalTensor<float, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND> v262 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND>(v257 + (v258 + v115 * v259 + v256), v260, v261);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
        TLOAD(v254, v262);

        const int32_t v263 = 8;

        const int32_t v264 = 512;

        Tile<TileType::Vec, int32_t, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v265 = Tile<TileType::Vec, int32_t, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v263, v264);
        TPOP<TPipe<0, Direction::DIR_BOTH, 32768, 2, 2, false>, Tile<TileType::Vec, int32_t, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, TileSplitAxis::TILE_UP_DOWN>(v95, v265 PYPTO_SPLIT_RUNTIME_LANE_ARG(v17));
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

        Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v266 = Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v42);

        uint64_t v267 = (uint64_t) v23;
        TASSIGN(v266, v267);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        RoundMode v268 = RoundMode::CAST_NONE;
        SaturationMode v269 = SaturationMode::OFF;
        TCVT(v266, v265, v268, v269);
        TFREE<TPipe<0, Direction::DIR_BOTH, 32768, 2, 2, false>, TileSplitAxis::TILE_UP_DOWN>(v95);

        Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v270 = Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v42);

        uint64_t v271 = (uint64_t) v23;
        TASSIGN(v270, v271);
        pipe_barrier(PIPE_V);
        TROWEXPANDMUL(v270, v266, v239);

        Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v272 = Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v42);

        uint64_t v273 = (uint64_t) v23;
        TASSIGN(v272, v273);
        pipe_barrier(PIPE_V);
        TCOLEXPANDMUL(v272, v270, v245);

        Tile<TileType::Vec, bfloat16_t, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v274 = Tile<TileType::Vec, bfloat16_t, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v42);

        uint64_t v275 = (uint64_t) v19;
        TASSIGN(v274, v275);
        pipe_barrier(PIPE_V);
        RoundMode v276 = RoundMode::CAST_RINT;
        SaturationMode v277 = SaturationMode::OFF;
        TCVT(v274, v272, v276, v277);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);

        int64_t v278 = v243 < v34 ? v34 : v243;

        __gm__ bfloat16_t* v279 = PTOAS__GLOBAL_TENSOR_DATA(v50);

        const int64_t v280 = 0;

        const int64_t v281 = 4096;

        pto::Shape<1, 1, 1, 8, 512> v282 = pto::Shape<1, 1, 1, 8, 512>();

        pto::Stride<32768, 32768, 32768, 4096, 1> v283 = pto::Stride<32768, 32768, 32768, 4096, 1>();

        GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 8, 512>, pto::Stride<32768, 32768, 32768, 4096, 1>, pto::Layout::ND> v284 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 8, 512>, pto::Stride<32768, 32768, 32768, 4096, 1>, pto::Layout::ND>(v279 + (v280 + v278 * v281 + v247), v282, v283);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        TSTORE(v284, v274);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);

        const int32_t v285 = 8;

        const int32_t v286 = 512;

        Tile<TileType::Vec, int32_t, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v287 = Tile<TileType::Vec, int32_t, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v285, v286);
        TPOP<TPipe<0, Direction::DIR_BOTH, 32768, 2, 2, false>, Tile<TileType::Vec, int32_t, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, TileSplitAxis::TILE_UP_DOWN>(v95, v287 PYPTO_SPLIT_RUNTIME_LANE_ARG(v17));
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

        Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v288 = Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v42);

        uint64_t v289 = (uint64_t) v24;
        TASSIGN(v288, v289);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
        RoundMode v290 = RoundMode::CAST_NONE;
        SaturationMode v291 = SaturationMode::OFF;
        TCVT(v288, v287, v290, v291);
        TFREE<TPipe<0, Direction::DIR_BOTH, 32768, 2, 2, false>, TileSplitAxis::TILE_UP_DOWN>(v95);

        Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v292 = Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v42);

        uint64_t v293 = (uint64_t) v24;
        TASSIGN(v292, v293);
        pipe_barrier(PIPE_V);
        TROWEXPANDMUL(v292, v288, v239);

        Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v294 = Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v42);

        uint64_t v295 = (uint64_t) v24;
        TASSIGN(v294, v295);
        pipe_barrier(PIPE_V);
        TCOLEXPANDMUL(v294, v292, v254);

        Tile<TileType::Vec, bfloat16_t, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v296 = Tile<TileType::Vec, bfloat16_t, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v42);

        uint64_t v297 = (uint64_t) v20;
        TASSIGN(v296, v297);
        pipe_barrier(PIPE_V);
        RoundMode v298 = RoundMode::CAST_RINT;
        SaturationMode v299 = SaturationMode::OFF;
        TCVT(v296, v294, v298, v299);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);

        __gm__ bfloat16_t* v300 = PTOAS__GLOBAL_TENSOR_DATA(v50);

        const int64_t v301 = 0;

        const int64_t v302 = 4096;

        pto::Shape<1, 1, 1, 8, 512> v303 = pto::Shape<1, 1, 1, 8, 512>();

        pto::Stride<32768, 32768, 32768, 4096, 1> v304 = pto::Stride<32768, 32768, 32768, 4096, 1>();

        GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 8, 512>, pto::Stride<32768, 32768, 32768, 4096, 1>, pto::Layout::ND> v305 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 8, 512>, pto::Stride<32768, 32768, 32768, 4096, 1>, pto::Layout::ND>(v300 + (v301 + v278 * v302 + v256), v303, v304);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        pipe_barrier(PIPE_MTE3);
        TSTORE(v305, v296);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
      };
      set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    };
  }
  wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
  wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
  #endif // __DAV_VEC__

  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}
#undef PYPTO_SPLIT_RUNTIME_LANE_ARG

#if defined(__CPU_SIM) || defined(__COSTMODEL)
#define PYPTO_SPLIT_RUNTIME_LANE_ARG(subblock_id)
#else
#define PYPTO_SPLIT_RUNTIME_LANE_ARG(subblock_id) , subblock_id
#endif
static __aicore__ void expert_tail_partner_hard_aiv(__gm__ mk1_route::Record* routes, __gm__ int8_t* v4, __gm__ int8_t* v5, __gm__ int8_t* v6, __gm__ float* v7, __gm__ float* v8, __gm__ float* v10, __gm__ bfloat16_t* v12, __gm__ int8_t* v13, __gm__ float* v14, __gm__ float* v15, int32_t v16, int32_t v17, int32_t v18) {
  using T = float;

  #if defined(__DAV_VEC__)
  set_mask_norm();
  set_vector_mask(-1, -1);
  const int32_t v19 = 0;

  const int64_t v20 = 65568;

  const int64_t v21 = 106528;

  const int64_t v22 = 65536;

  const int64_t v23 = 73760;

  const int64_t v24 = 90144;

  const int64_t v25 = 1;

  const int64_t v26 = 37;

  const int64_t v27 = 8;

  const int64_t v28 = 592;

  const int64_t v29 = 4096;

  const int64_t v30 = 257;

  const int64_t v31 = 256;

  const int64_t v32 = 16;

  const int64_t v33 = 192;

  const int64_t v34 = 23;

  const int64_t v35 = 12;

  const int64_t v36 = 24;

  const int64_t v37 = 0;

  const int64_t v38 = 36;

  const int64_t v39 = 128;

  const float v40 = 10.0f;

  const float v41 = -10.0f;

  const float v42 = 1.0f;

  const float v43 = 9.99999974E-5f;

  const float v44 = 127.0f;

  const int64_t v45 = 4;

  const int64_t v46 = 2;

  const int64_t v47 = 2048;

  const int64_t v48 = 512;

  const int64_t v49 = 1;

  const int64_t v50 = 1;

  const int64_t v51 = 1;

  int64_t v52 = v30 * v31;

  int64_t v53 = v51 * v52;

  pto::Shape<1, 1, 1, -1, -1> v54 = pto::Shape<1, 1, 1, -1, -1>(v49, v50, v51, v30, v31);

  pto::Stride<-1, -1, -1, -1, -1> v55 = pto::Stride<-1, -1, -1, -1, -1>(v50 * v53, v53, v52, v31, v25);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v56 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v7, v54, v55);

  const int64_t v57 = 1;

  const int64_t v58 = 1;

  const int64_t v59 = 1;

  int64_t v60 = v30 * v31;

  int64_t v61 = v59 * v60;

  pto::Shape<1, 1, 1, -1, -1> v62 = pto::Shape<1, 1, 1, -1, -1>(v57, v58, v59, v30, v31);

  pto::Stride<-1, -1, -1, -1, -1> v63 = pto::Stride<-1, -1, -1, -1, -1>(v58 * v61, v61, v60, v31, v25);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v64 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v8, v62, v63);

  const int64_t v65 = 1;

  const int64_t v66 = 1;

  const int64_t v67 = 1;

  int64_t v68 = v26 * v32;

  int64_t v69 = v67 * v68;

  pto::Shape<1, 1, 1, -1, -1> v70 = pto::Shape<1, 1, 1, -1, -1>(v65, v66, v67, v26, v32);

  pto::Stride<-1, -1, -1, -1, -1> v71 = pto::Stride<-1, -1, -1, -1, -1>(v66 * v69, v69, v68, v32, v25);

  const int64_t v73 = 1;

  const int64_t v74 = 1;

  const int64_t v75 = 1;

  int64_t v76 = v33 * v31;

  int64_t v77 = v75 * v76;

  pto::Shape<1, 1, 1, -1, -1> v78 = pto::Shape<1, 1, 1, -1, -1>(v73, v74, v75, v33, v31);

  pto::Stride<-1, -1, -1, -1, -1> v79 = pto::Stride<-1, -1, -1, -1, -1>(v74 * v77, v77, v76, v31, v25);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v80 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v10, v78, v79);

  const int64_t v81 = 1;

  const int64_t v82 = 1;

  const int64_t v83 = 1;

  int64_t v84 = v26 * v32;

  int64_t v85 = v83 * v84;

  pto::Shape<1, 1, 1, -1, -1> v86 = pto::Shape<1, 1, 1, -1, -1>(v81, v82, v83, v26, v32);

  pto::Stride<-1, -1, -1, -1, -1> v87 = pto::Stride<-1, -1, -1, -1, -1>(v82 * v85, v85, v84, v32, v25);

  const int64_t v89 = 1;

  const int64_t v90 = 1;

  const int64_t v91 = 1;

  int64_t v92 = v28 * v29;

  int64_t v93 = v91 * v92;

  pto::Shape<1, 1, 1, -1, -1> v94 = pto::Shape<1, 1, 1, -1, -1>(v89, v90, v91, v28, v29);

  pto::Stride<-1, -1, -1, -1, -1> v95 = pto::Stride<-1, -1, -1, -1, -1>(v90 * v93, v93, v92, v29, v25);

  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v96 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v12, v94, v95);

  const int64_t v97 = 1;

  const int64_t v98 = 1;

  const int64_t v99 = 1;

  int64_t v100 = v30 * v29;

  int64_t v101 = v99 * v100;

  pto::Shape<1, 1, 1, -1, -1> v102 = pto::Shape<1, 1, 1, -1, -1>(v97, v98, v99, v30, v29);

  pto::Stride<-1, -1, -1, -1, -1> v103 = pto::Stride<-1, -1, -1, -1, -1>(v98 * v101, v101, v100, v29, v25);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v104 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v14, v102, v103);
  auto v105 = TPipe<4, Direction::DIR_BOTH, 32768, 2, 2, false>(v15, v19, v19);

  int64_t v106 = (int64_t) v16;

  int64_t v107 = (int64_t) ((uint64_t) v34 - (uint64_t) v106);

  const int64_t v108 = 1;

  const int64_t v109 = 0;

  int64_t v110 = v106 / v35;

  bool v111 = v106 < v109;

  bool v112 = v35 < v109;

  bool v113 = v111 == v112;

  int64_t v114 = v106 % v35 != v109 && v111 != v112 ? v110 - v108 : v110;

  int64_t v115 = v106 < v107 ? v106 : v107;

  int64_t v116 = (int64_t) ((uint64_t) v115 + (uint64_t) v36);
  set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
  set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);

  const uint32_t route_header = mk1_route::load(routes + v116, v18);
    int32_t v117 = mk1_route::slot(route_header);

  int64_t v118 = (int64_t) v117;

  int32_t v119 = mk1_route::expert(route_header);

  int64_t v120 = (int64_t) v119;

  int32_t v121 = mk1_route::rows(route_header);

  const int32_t v122 = 1;

  const int32_t v123 = 0;

  int64_t v124 = (int64_t) ((uint64_t) v114 * (uint64_t) v39);

  int64_t v125 = (int64_t) ((uint64_t) v118 * (uint64_t) v32);

  if ((int64_t) v122 > v37 & (int64_t) v123 == v37) {

    bool v126 = (int64_t) v121 > v37;
    if (v126) {

      Tile<TileType::Vec, float, 1, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v127 = Tile<TileType::Vec, float, 1, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v25, v39);

      uint64_t v128 = (uint64_t) v20;
      TASSIGN(v127, v128);

      int64_t v129 = v120 < v37 ? v37 : v120;

      int64_t v130 = v124 < v37 ? v37 : v124;

      __gm__ float* v131 = PTOAS__GLOBAL_TENSOR_DATA(v56);

      const int64_t v132 = 0;

      const int64_t v133 = 256;

      pto::Shape<1, 1, 1, 1, 128> v134 = pto::Shape<1, 1, 1, 1, 128>();

      pto::Stride<256, 256, 256, 256, 1> v135 = pto::Stride<256, 256, 256, 256, 1>();

      GlobalTensor<float, pto::Shape<1, 1, 1, 1, 128>, pto::Stride<256, 256, 256, 256, 1>, pto::Layout::ND> v136 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 128>, pto::Stride<256, 256, 256, 256, 1>, pto::Layout::ND>(v131 + (v132 + v129 * v133 + v130), v134, v135);
      TLOAD(v127, v136);

      Tile<TileType::Vec, float, 1, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v137 = Tile<TileType::Vec, float, 1, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v25, v39);

      uint64_t v138 = (uint64_t) v21;
      TASSIGN(v137, v138);

      __gm__ float* v139 = PTOAS__GLOBAL_TENSOR_DATA(v64);

      const int64_t v140 = 0;

      const int64_t v141 = 256;

      pto::Shape<1, 1, 1, 1, 128> v142 = pto::Shape<1, 1, 1, 1, 128>();

      pto::Stride<256, 256, 256, 256, 1> v143 = pto::Stride<256, 256, 256, 256, 1>();

      GlobalTensor<float, pto::Shape<1, 1, 1, 1, 128>, pto::Stride<256, 256, 256, 256, 1>, pto::Layout::ND> v144 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 128>, pto::Stride<256, 256, 256, 256, 1>, pto::Layout::ND>(v139 + (v140 + v129 * v141 + v130), v142, v143);
      TLOAD(v137, v144);

      int64_t v145 = (int64_t) ((uint64_t) ((int64_t) v18) * (uint64_t) v27);

      Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v146 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v25, v27);

      uint64_t v147 = (uint64_t) v22;
      TASSIGN(v146, v147);

      int64_t v148 = v118 < v37 ? v37 : v118;

      int64_t v149 = v145 < v37 ? v37 : v145;

      const int64_t v151 = 0;

      const int64_t v152 = 16;

      pto::Shape<1, 1, 1, 1, 8> v153 = pto::Shape<1, 1, 1, 1, 8>();

      pto::Stride<16, 16, 16, 16, 1> v154 = pto::Stride<16, 16, 16, 16, 1>();

      Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v156 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v25);

      uint64_t v157 = mk1_route::record_ub + 0;
      TASSIGN(v156, v157);

      const int32_t v158 = 8;

      const int32_t v159 = 128;

      Tile<TileType::Vec, int32_t, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v160 = Tile<TileType::Vec, int32_t, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v158, v159);
      TPOP<TPipe<4, Direction::DIR_BOTH, 32768, 2, 2, false>, Tile<TileType::Vec, int32_t, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, TileSplitAxis::TILE_UP_DOWN>(v105, v160 PYPTO_SPLIT_RUNTIME_LANE_ARG(v18));
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

      Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v161 = Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v39);

      uint64_t v162 = (uint64_t) v23;
      TASSIGN(v161, v162);
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
      RoundMode v163 = RoundMode::CAST_NONE;
      SaturationMode v164 = SaturationMode::OFF;
      TCVT(v161, v160, v163, v164);
      TFREE<TPipe<4, Direction::DIR_BOTH, 32768, 2, 2, false>, TileSplitAxis::TILE_UP_DOWN>(v105);

      const int32_t v165 = 8;

      const int32_t v166 = 128;

      Tile<TileType::Vec, int32_t, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v167 = Tile<TileType::Vec, int32_t, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v165, v166);
      TPOP<TPipe<4, Direction::DIR_BOTH, 32768, 2, 2, false>, Tile<TileType::Vec, int32_t, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, TileSplitAxis::TILE_UP_DOWN>(v105, v167 PYPTO_SPLIT_RUNTIME_LANE_ARG(v18));
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

      Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v168 = Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v39);

      uint64_t v169 = (uint64_t) v24;
      TASSIGN(v168, v169);
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
      RoundMode v170 = RoundMode::CAST_NONE;
      SaturationMode v171 = SaturationMode::OFF;
      TCVT(v168, v167, v170, v171);
      TFREE<TPipe<4, Direction::DIR_BOTH, 32768, 2, 2, false>, TileSplitAxis::TILE_UP_DOWN>(v105);

      Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v172 = Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v39);

      uint64_t v173 = (uint64_t) v23;
      TASSIGN(v172, v173);
      pipe_barrier(PIPE_V);
      TROWEXPANDMUL(v172, v161, v156);

      Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v174 = Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v39);

      uint64_t v175 = (uint64_t) v23;
      TASSIGN(v174, v175);
      pipe_barrier(PIPE_V);
      TCOLEXPANDMUL(v174, v172, v127);

      Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v176 = Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v39);

      uint64_t v177 = (uint64_t) v24;
      TASSIGN(v176, v177);
      TROWEXPANDMUL(v176, v168, v156);

      Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v178 = Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v39);

      uint64_t v179 = (uint64_t) v24;
      TASSIGN(v178, v179);
      pipe_barrier(PIPE_V);
      TCOLEXPANDMUL(v178, v176, v137);

      Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v180 = Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v39);

      uint64_t v181 = (uint64_t) v23;
      TASSIGN(v180, v181);
      TMINS(v180, v174, v40);

      Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v182 = Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v39);

      uint64_t v183 = (uint64_t) v24;
      TASSIGN(v182, v183);
      pipe_barrier(PIPE_V);
      TMINS(v182, v178, v40);

      Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v184 = Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v39);

      uint64_t v185 = (uint64_t) v24;
      TASSIGN(v184, v185);
      pipe_barrier(PIPE_V);
      TMAXS(v184, v182, v41);

      Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v186 = Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v39);

      uint64_t v187 = (uint64_t) v20;
      TASSIGN(v186, v187);
      TNEG(v186, v180);

      Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v188 = Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v39);

      uint64_t v189 = (uint64_t) v20;
      TASSIGN(v188, v189);
      pipe_barrier(PIPE_V);
      TEXP(v188, v186);

      Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v190 = Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v39);

      uint64_t v191 = (uint64_t) v20;
      TASSIGN(v190, v191);
      pipe_barrier(PIPE_V);
      TADDS(v190, v188, v42);

      Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v192 = Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v39);

      uint64_t v193 = (uint64_t) v21;
      TASSIGN(v192, v193);
      pipe_barrier(PIPE_V);
      TRECIP(v192, v190);

      Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v194 = Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v39);

      uint64_t v195 = (uint64_t) v23;
      TASSIGN(v194, v195);
      pipe_barrier(PIPE_V);
      TMUL(v194, v180, v192);

      Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v196 = Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v39);

      uint64_t v197 = (uint64_t) v23;
      TASSIGN(v196, v197);
      pipe_barrier(PIPE_V);
      TMUL(v196, v194, v184);

      Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v198 = Tile<TileType::Vec, float, 8, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(v27, v39);

      uint64_t v199 = (uint64_t) v23;
      TASSIGN(v198, v199);
      pipe_barrier(PIPE_V);
      TFILLPAD<pto::TFillPadMode::InPlace>(v198, v196);
      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
      v198.SetValidShape(v27, v39);

      int64_t v200 = (int64_t) ((uint64_t) v115 * (uint64_t) v32);

      int64_t v201 = (int64_t) ((uint64_t) v200 + (uint64_t) v145);

      int64_t v202 = v201 < v37 ? v37 : v201;

      __gm__ float* v203 = PTOAS__GLOBAL_TENSOR_DATA(v80);

      const int64_t v204 = 0;

      const int64_t v205 = 256;

      pto::Shape<1, 1, 1, 8, 128> v206 = pto::Shape<1, 1, 1, 8, 128>();

      pto::Stride<2048, 2048, 2048, 256, 1> v207 = pto::Stride<2048, 2048, 2048, 256, 1>();

      GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<2048, 2048, 2048, 256, 1>, pto::Layout::ND> v208 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 128>, pto::Stride<2048, 2048, 2048, 256, 1>, pto::Layout::ND>(v203 + (v204 + v202 * v205 + v130), v206, v207);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
      TSTORE(v208, v198);
      pipe_barrier(PIPE_ALL);
      dsb(DSB_DDR);
    };
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    SYNCALL<SyncCoreType::Mix>();
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    if (v126) {
      dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);

      int64_t v209 = (int64_t) ((uint64_t) ((int64_t) v18) * (uint64_t) v27);

      int64_t v210 = (int64_t) ((uint64_t) v115 * (uint64_t) v32);

      int64_t v211 = (int64_t) ((uint64_t) v210 + (uint64_t) v209);

      Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v212 = Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v31);

      uint64_t v213 = (uint64_t) v23;
      TASSIGN(v212, v213);

      int64_t v214 = v211 < v37 ? v37 : v211;

      __gm__ float* v215 = PTOAS__GLOBAL_TENSOR_DATA(v80);

      const int64_t v216 = 0;

      const int64_t v217 = 256;

      pto::Shape<1, 1, 1, 8, 256> v218 = pto::Shape<1, 1, 1, 8, 256>();

      pto::Stride<2048, 2048, 2048, 256, 1> v219 = pto::Stride<2048, 2048, 2048, 256, 1>();

      GlobalTensor<float, pto::Shape<1, 1, 1, 8, 256>, pto::Stride<2048, 2048, 2048, 256, 1>, pto::Layout::ND> v220 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 256>, pto::Stride<2048, 2048, 2048, 256, 1>, pto::Layout::ND>(v215 + (v216 + v214 * v217), v218, v219);
      TLOAD(v212, v220);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

      Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v221 = Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v31);

      uint64_t v222 = (uint64_t) v24;
      TASSIGN(v221, v222);
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
      TNEG(v221, v212);

      Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v223 = Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v31);

      uint64_t v224 = (uint64_t) v24;
      TASSIGN(v223, v224);
      pipe_barrier(PIPE_V);
      TMAX(v223, v212, v221);

      Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v225 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v25, v27);

      uint64_t v226 = (uint64_t) v21;
      TASSIGN(v225, v226);
      TEXPANDS(v225, v43);

      Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v227 = Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v31);

      uint64_t v228 = (uint64_t) v20;
      TASSIGN(v227, v228);

      Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v229 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v25);

      uint64_t v230 = (uint64_t) v22;
      TASSIGN(v229, v230);
      pipe_barrier(PIPE_V);
      TROWMAX(v229, v223, v227);

      Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v231 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v25, v27);

      uint64_t v232 = (uint64_t) v22;
      TASSIGN(v231, v232);

      Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v233 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v25, v27);

      uint64_t v234 = (uint64_t) v24;
      TASSIGN(v233, v234);
      pipe_barrier(PIPE_V);
      TMAX(v233, v225, v231);

      Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v235 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v25, v27);

      uint64_t v236 = (uint64_t) v20;
      TASSIGN(v235, v236);
      TEXPANDS(v235, v44);

      Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v237 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v25, v27);

      uint64_t v238 = (uint64_t) v24;
      TASSIGN(v237, v238);
      pipe_barrier(PIPE_V);
      TDIV(v237, v235, v233);

      Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v239 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v25, v27);

      uint64_t v240 = (uint64_t) v20;
      TASSIGN(v239, v240);
      pipe_barrier(PIPE_V);
      TRECIP(v239, v237);

      Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v241 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v25);

      uint64_t v242 = (uint64_t) v20;
      TASSIGN(v241, v242);

      Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v243 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v25);

      uint64_t v244 = (uint64_t) v24;
      TASSIGN(v243, v244);

      Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v245 = Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v31);

      uint64_t v246 = (uint64_t) v23;
      TASSIGN(v245, v246);
      TROWEXPANDMUL(v245, v212, v243);

      Tile<TileType::Vec, int32_t, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v247 = Tile<TileType::Vec, int32_t, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v31);

      uint64_t v248 = (uint64_t) v23;
      TASSIGN(v247, v248);
      pipe_barrier(PIPE_V);
      RoundMode v249 = RoundMode::CAST_RINT;
      SaturationMode v250 = SaturationMode::ON;
      TCVT(v247, v245, v249, v250);

      Tile<TileType::Vec, half, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v251 = Tile<TileType::Vec, half, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v31);

      uint64_t v252 = (uint64_t) v24;
      TASSIGN(v251, v252);
      pipe_barrier(PIPE_V);
      RoundMode v253 = RoundMode::CAST_ROUND;
      SaturationMode v254 = SaturationMode::OFF;
      TCVT(v251, v247, v253, v254);

      Tile<TileType::Vec, int8_t, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v255 = Tile<TileType::Vec, int8_t, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v31);

      uint64_t v256 = (uint64_t) v23;
      TASSIGN(v255, v256);
      pipe_barrier(PIPE_V);
      RoundMode v257 = RoundMode::CAST_TRUNC;
      SaturationMode v258 = SaturationMode::ON;
      TCVT(v255, v251, v257, v258);
      set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);

      Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v259 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v25, v27);

      uint64_t v260 = (uint64_t) v24;
      TASSIGN(v259, v260);

      int64_t v261 = v118 < v37 ? v37 : v118;

      int64_t v262 = v209 < v37 ? v37 : v209;

      const int64_t v264 = 0;

      const int64_t v265 = 16;

      pto::Shape<1, 1, 1, 1, 8> v266 = pto::Shape<1, 1, 1, 1, 8>();

      pto::Stride<16, 16, 16, 16, 1> v267 = pto::Stride<16, 16, 16, 16, 1>();

      wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

      Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v269 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v25);

      uint64_t v270 = (uint64_t) v24;
      TASSIGN(v269, v270);

      Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v271 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v25, v27);

      uint64_t v272 = (uint64_t) v20;
      TASSIGN(v271, v272);

      Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v273 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v25, v27);

      uint64_t v274 = mk1_route::record_ub + 32;
      TASSIGN(v273, v274);

      Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v275 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v25, v27);

      uint64_t v276 = (uint64_t) v22;
      TASSIGN(v275, v276);
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
      TMUL(v275, v271, v273);
      set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);

      Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v277 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v25);

      uint64_t v278 = (uint64_t) v22;
      TASSIGN(v277, v278);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
      TPUSH<TPipe<4, Direction::DIR_BOTH, 32768, 2, 2, false>, Tile<TileType::Vec, int8_t, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, TileSplitAxis::TILE_UP_DOWN>(v105, v255 PYPTO_SPLIT_RUNTIME_LANE_ARG(v18));
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
      wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
      wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
      for (int64_t v279 = v37; v279 < v45; v279 += v46) {

        int64_t v280 = (int64_t) ((uint64_t) v114 * (uint64_t) v47);

        int64_t v281 = (int64_t) ((uint64_t) v279 * (uint64_t) v48);

        int64_t v282 = (int64_t) ((uint64_t) v280 + (uint64_t) v281);

        int64_t v283 = (int64_t) ((uint64_t) v125 + (uint64_t) v209);

        int64_t v284 = (int64_t) ((uint64_t) v281 + (uint64_t) v48);

        int64_t v285 = (int64_t) ((uint64_t) v280 + (uint64_t) v284);

        Tile<TileType::Vec, float, 1, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v286 = Tile<TileType::Vec, float, 1, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v25, v48);

        uint64_t v287 = (uint64_t) v20;
        TASSIGN(v286, v287);

        int64_t v288 = v120 < v37 ? v37 : v120;

        int64_t v289 = v282 < v37 ? v37 : v282;

        __gm__ float* v290 = PTOAS__GLOBAL_TENSOR_DATA(v104);

        const int64_t v291 = 0;

        const int64_t v292 = 4096;

        pto::Shape<1, 1, 1, 1, 512> v293 = pto::Shape<1, 1, 1, 1, 512>();

        pto::Stride<4096, 4096, 4096, 4096, 1> v294 = pto::Stride<4096, 4096, 4096, 4096, 1>();

        GlobalTensor<float, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND> v295 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND>(v290 + (v291 + v288 * v292 + v289), v293, v294);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
        TLOAD(v286, v295);

        Tile<TileType::Vec, float, 1, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v296 = Tile<TileType::Vec, float, 1, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v25, v48);

        uint64_t v297 = (uint64_t) v21;
        TASSIGN(v296, v297);

        int64_t v298 = v285 < v37 ? v37 : v285;

        __gm__ float* v299 = PTOAS__GLOBAL_TENSOR_DATA(v104);

        const int64_t v300 = 0;

        const int64_t v301 = 4096;

        pto::Shape<1, 1, 1, 1, 512> v302 = pto::Shape<1, 1, 1, 1, 512>();

        pto::Stride<4096, 4096, 4096, 4096, 1> v303 = pto::Stride<4096, 4096, 4096, 4096, 1>();

        GlobalTensor<float, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND> v304 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND>(v299 + (v300 + v288 * v301 + v298), v302, v303);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
        TLOAD(v296, v304);

        const int32_t v305 = 8;

        const int32_t v306 = 512;

        Tile<TileType::Vec, int32_t, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v307 = Tile<TileType::Vec, int32_t, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v305, v306);
        TPOP<TPipe<4, Direction::DIR_BOTH, 32768, 2, 2, false>, Tile<TileType::Vec, int32_t, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, TileSplitAxis::TILE_UP_DOWN>(v105, v307 PYPTO_SPLIT_RUNTIME_LANE_ARG(v18));
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);

        Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v308 = Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v48);

        uint64_t v309 = (uint64_t) v23;
        TASSIGN(v308, v309);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
        RoundMode v310 = RoundMode::CAST_NONE;
        SaturationMode v311 = SaturationMode::OFF;
        TCVT(v308, v307, v310, v311);
        TFREE<TPipe<4, Direction::DIR_BOTH, 32768, 2, 2, false>, TileSplitAxis::TILE_UP_DOWN>(v105);

        Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v312 = Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v48);

        uint64_t v313 = (uint64_t) v23;
        TASSIGN(v312, v313);
        pipe_barrier(PIPE_V);
        TROWEXPANDMUL(v312, v308, v277);

        Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v314 = Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v48);

        uint64_t v315 = (uint64_t) v23;
        TASSIGN(v314, v315);
        pipe_barrier(PIPE_V);
        TCOLEXPANDMUL(v314, v312, v286);

        Tile<TileType::Vec, bfloat16_t, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v316 = Tile<TileType::Vec, bfloat16_t, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v48);

        uint64_t v317 = (uint64_t) v20;
        TASSIGN(v316, v317);
        pipe_barrier(PIPE_V);
        RoundMode v318 = RoundMode::CAST_RINT;
        SaturationMode v319 = SaturationMode::OFF;
        TCVT(v316, v314, v318, v319);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);

        int64_t v320 = v283 < v37 ? v37 : v283;

        __gm__ bfloat16_t* v321 = PTOAS__GLOBAL_TENSOR_DATA(v96);

        const int64_t v322 = 0;

        const int64_t v323 = 4096;

        pto::Shape<1, 1, 1, 8, 512> v324 = pto::Shape<1, 1, 1, 8, 512>();

        pto::Stride<32768, 32768, 32768, 4096, 1> v325 = pto::Stride<32768, 32768, 32768, 4096, 1>();

        GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 8, 512>, pto::Stride<32768, 32768, 32768, 4096, 1>, pto::Layout::ND> v326 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 8, 512>, pto::Stride<32768, 32768, 32768, 4096, 1>, pto::Layout::ND>(v321 + (v322 + v320 * v323 + v289), v324, v325);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        TSTORE(v326, v316);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);

        const int32_t v327 = 8;

        const int32_t v328 = 512;

        Tile<TileType::Vec, int32_t, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v329 = Tile<TileType::Vec, int32_t, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v327, v328);
        TPOP<TPipe<4, Direction::DIR_BOTH, 32768, 2, 2, false>, Tile<TileType::Vec, int32_t, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, TileSplitAxis::TILE_UP_DOWN>(v105, v329 PYPTO_SPLIT_RUNTIME_LANE_ARG(v18));
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);

        Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v330 = Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v48);

        uint64_t v331 = (uint64_t) v24;
        TASSIGN(v330, v331);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
        RoundMode v332 = RoundMode::CAST_NONE;
        SaturationMode v333 = SaturationMode::OFF;
        TCVT(v330, v329, v332, v333);
        TFREE<TPipe<4, Direction::DIR_BOTH, 32768, 2, 2, false>, TileSplitAxis::TILE_UP_DOWN>(v105);

        Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v334 = Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v48);

        uint64_t v335 = (uint64_t) v24;
        TASSIGN(v334, v335);
        pipe_barrier(PIPE_V);
        TROWEXPANDMUL(v334, v330, v277);

        Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v336 = Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v48);

        uint64_t v337 = (uint64_t) v24;
        TASSIGN(v336, v337);
        pipe_barrier(PIPE_V);
        TCOLEXPANDMUL(v336, v334, v296);

        Tile<TileType::Vec, bfloat16_t, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v338 = Tile<TileType::Vec, bfloat16_t, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v48);

        uint64_t v339 = (uint64_t) v21;
        TASSIGN(v338, v339);
        pipe_barrier(PIPE_V);
        RoundMode v340 = RoundMode::CAST_RINT;
        SaturationMode v341 = SaturationMode::OFF;
        TCVT(v338, v336, v340, v341);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);

        __gm__ bfloat16_t* v342 = PTOAS__GLOBAL_TENSOR_DATA(v96);

        const int64_t v343 = 0;

        const int64_t v344 = 4096;

        pto::Shape<1, 1, 1, 8, 512> v345 = pto::Shape<1, 1, 1, 8, 512>();

        pto::Stride<32768, 32768, 32768, 4096, 1> v346 = pto::Stride<32768, 32768, 32768, 4096, 1>();

        GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 8, 512>, pto::Stride<32768, 32768, 32768, 4096, 1>, pto::Layout::ND> v347 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 8, 512>, pto::Stride<32768, 32768, 32768, 4096, 1>, pto::Layout::ND>(v342 + (v343 + v320 * v344 + v298), v345, v346);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
        pipe_barrier(PIPE_MTE3);
        TSTORE(v347, v338);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
      };
    };
  }
  wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
  wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
  #endif // __DAV_VEC__

  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}
#undef PYPTO_SPLIT_RUNTIME_LANE_ARG

#undef PYPTO_SPLIT_RUNTIME_LANE_ARG

}

// Ordered RS+AG launch adapters for the five layer dispatch cases.

namespace exchange_moe_exchange_hc_fused {

template <typename Tensor>
static __aicore__ inline auto PTOAS__GLOBAL_TENSOR_DATA(Tensor &tensor)
    -> decltype(tensor.data()) {
  return tensor.data();
}

enum class PTOAutoSyncTailMode : int {
  kBarrierAll = 0,
  kSetWaitMte3ToSEvent0 = 1,
};

static __aicore__ inline void ptoas_auto_sync_tail(
    PTOAutoSyncTailMode mode = PTOAutoSyncTailMode::kBarrierAll) {
  switch (mode) {
  case PTOAutoSyncTailMode::kSetWaitMte3ToSEvent0:
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    break;
  case PTOAutoSyncTailMode::kBarrierAll:
  default:
    pipe_barrier(PIPE_ALL);
    break;
  }
}

template <typename Ptr>
static __aicore__ inline void PTOAS__DCCI_SINGLE_CACHE_LINE(Ptr ptr) {
  dcci((__gm__ void*)ptr, cache_line_t::SINGLE_CACHE_LINE);
}

static __aicore__ void moe_exchange_hc_fused(__gm__ float* v1, __gm__ bfloat16_t* v2, __gm__ int32_t* v3, __gm__ float* v4, __gm__ float* v5, __gm__ float* v6, __gm__ float* v7, int64_t v8, __gm__ int64_t* v9, __gm__ int64_t* v10, int32_t v11, int32_t v12, __gm__ int32_t* order, int active) {
  using T = float;

  #if defined(__DAV_VEC__)
  set_mask_norm();
  set_vector_mask(-1, -1);
  const int64_t v13 = 15;
  const int64_t v14 = 14;
  const int64_t v15 = 13;
  const int64_t v16 = 11;
  const int64_t v17 = 10;
  const int64_t v18 = 9;
  const int64_t v19 = 7;
  const int64_t v20 = 5;
  const int64_t v21 = 48;
  const int64_t v22 = 115168;

  const int64_t v23 = 45536;
  const int64_t v24 = 57824;
  const int64_t v25 = 111072;

  const int64_t v26 = 0;

  const int64_t v27 = 96;

  const int64_t v28 = 61920;

  const int64_t v29 = 78304;

  const int64_t v30 = 123360;

  const int64_t v31 = 127456;

  const int64_t v32 = 131552;

  const int64_t v33 = 135648;

  const int64_t v34 = 139744;

  const int64_t v35 = 480;

  const int64_t v36 = 4576;

  const int64_t v37 = 8672;
  const int64_t v38 = 49632;
  const int64_t v39 = 53728;

  const int64_t v40 = 94688;

  const int64_t v41 = 12768;

  const int64_t v42 = 16864;

  const int64_t v43 = 20960;

  const int64_t v44 = 25056;

  const int64_t v45 = 29152;

  const int64_t v46 = 33248;

  const int64_t v47 = 37344;

  const int64_t v48 = 41440;
  const int64_t v49 = 66016;
  const int64_t v50 = 70112;
  const int64_t v51 = 74208;
  const int64_t v52 = 119264;

  const int64_t v53 = 82400;

  const int64_t v54 = 86496;

  const int64_t v55 = 90592;

  const int64_t v56 = 98784;

  const int64_t v57 = 102880;

  const int64_t v58 = 106976;

  const int64_t v59 = 256;

  const int64_t v60 = 4096;

  const int64_t v61 = 1;
  const int64_t v62 = 6;

  const int64_t v63 = 8;

  const int64_t v64 = 24;

  const int64_t v65 = 96;

  const int64_t v66 = 0;

  const int64_t v67 = 2;

  const int64_t v68 = 4;

  const int32_t v69 = 1;

  const int32_t v70 = 8;

  const int64_t v71 = 4;

  const int64_t v72 = 3;

  const int64_t v73 = 1024;

  const int64_t v74 = 16;
  const int64_t v75 = 12;

  const int64_t v76 = 1;

  const int64_t v77 = 1;

  const int64_t v78 = 1;

  int64_t v79 = v59 * v60;

  int64_t v80 = v78 * v79;

  pto::Shape<1, 1, 1, -1, -1> v81 = pto::Shape<1, 1, 1, -1, -1>(v76, v77, v78, v59, v60);

  pto::Stride<-1, -1, -1, -1, -1> v82 = pto::Stride<-1, -1, -1, -1, -1>(v77 * v80, v80, v79, v60, v61);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v83 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v81, v82);

  const int64_t v84 = 1;

  const int64_t v85 = 1;

  const int64_t v86 = 1;

  int64_t v87 = v62 * v60;

  int64_t v88 = v86 * v87;

  pto::Shape<1, 1, 1, -1, -1> v89 = pto::Shape<1, 1, 1, -1, -1>(v84, v85, v86, v62, v60);

  pto::Stride<-1, -1, -1, -1, -1> v90 = pto::Stride<-1, -1, -1, -1, -1>(v85 * v88, v88, v87, v60, v61);

  const int64_t v92 = 1;

  const int64_t v93 = 1;

  const int64_t v94 = 1;

  int64_t v95 = v63 * v61;

  int64_t v96 = v94 * v95;

  pto::Shape<1, 1, 1, -1, -1> v97 = pto::Shape<1, 1, 1, -1, -1>(v92, v93, v94, v63, v61);

  pto::Stride<-1, -1, -1, -1, -1> v98 = pto::Stride<-1, -1, -1, -1, -1>(v93 * v96, v96, v95, v61, v63);

  GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::DN> v99 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::DN>(v3, v97, v98);

  const int64_t v100 = 1;

  const int64_t v101 = 1;

  const int64_t v102 = 1;

  int64_t v103 = v61 * v64;

  int64_t v104 = v102 * v103;

  pto::Shape<1, 1, 1, -1, -1> v105 = pto::Shape<1, 1, 1, -1, -1>(v100, v101, v102, v61, v64);

  pto::Stride<-1, -1, -1, -1, -1> v106 = pto::Stride<-1, -1, -1, -1, -1>(v101 * v104, v104, v103, v64, v61);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v107 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v4, v105, v106);

  const int64_t v108 = 1;

  const int64_t v109 = 1;

  const int64_t v110 = 1;

  int64_t v111 = v61 * v65;

  int64_t v112 = v110 * v111;

  pto::Shape<1, 1, 1, -1, -1> v113 = pto::Shape<1, 1, 1, -1, -1>(v108, v109, v110, v61, v65);

  pto::Stride<-1, -1, -1, -1, -1> v114 = pto::Stride<-1, -1, -1, -1, -1>(v109 * v112, v112, v111, v65, v61);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v115 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v5, v113, v114);

  const int64_t v116 = 1;

  const int64_t v117 = 1;

  const int64_t v118 = 1;

  int64_t v119 = v64 * v60;

  int64_t v120 = v118 * v119;

  pto::Shape<1, 1, 1, -1, -1> v121 = pto::Shape<1, 1, 1, -1, -1>(v116, v117, v118, v64, v60);

  pto::Stride<-1, -1, -1, -1, -1> v122 = pto::Stride<-1, -1, -1, -1, -1>(v117 * v120, v120, v119, v60, v61);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v123 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v6, v121, v122);

  const int64_t v124 = 1;

  const int64_t v125 = 1;

  const int64_t v126 = 1;

  int64_t v127 = v64 * v60;

  int64_t v128 = v126 * v127;

  pto::Shape<1, 1, 1, -1, -1> v129 = pto::Shape<1, 1, 1, -1, -1>(v124, v125, v126, v64, v60);

  pto::Stride<-1, -1, -1, -1, -1> v130 = pto::Stride<-1, -1, -1, -1, -1>(v125 * v128, v128, v127, v60, v61);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v131 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v7, v129, v130);
  ordered_rsag::exchange<false, bfloat16_t, false, false, true, true>(
      v1,v2,v3,v9,v10,(v8>=128),(128*(v8>=128)),v70,v11,nullptr, nullptr,v4,v5,v6,v7,0,order,active);
  #endif // __DAV_VEC__

  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}

}
namespace exchange_moe_exchange_hc_fused_0 {

template <typename Tensor>
static __aicore__ inline auto PTOAS__GLOBAL_TENSOR_DATA(Tensor &tensor)
    -> decltype(tensor.data()) {
  return tensor.data();
}

enum class PTOAutoSyncTailMode : int {
  kBarrierAll = 0,
  kSetWaitMte3ToSEvent0 = 1,
};

static __aicore__ inline void ptoas_auto_sync_tail(
    PTOAutoSyncTailMode mode = PTOAutoSyncTailMode::kBarrierAll) {
  switch (mode) {
  case PTOAutoSyncTailMode::kSetWaitMte3ToSEvent0:
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    break;
  case PTOAutoSyncTailMode::kBarrierAll:
  default:
    pipe_barrier(PIPE_ALL);
    break;
  }
}

template <typename Ptr>
static __aicore__ inline void PTOAS__DCCI_SINGLE_CACHE_LINE(Ptr ptr) {
  dcci((__gm__ void*)ptr, cache_line_t::SINGLE_CACHE_LINE);
}

static __aicore__ void moe_exchange_hc_fused_0(__gm__ float* v1, __gm__ bfloat16_t* v2, __gm__ int32_t* v3, __gm__ float* v4, __gm__ float* v5, __gm__ float* v6, __gm__ float* v7, int64_t v8, __gm__ int64_t* v9, __gm__ int64_t* v10, int32_t v11, int32_t v12, __gm__ int32_t* order, int active) {
  using T = float;

  #if defined(__DAV_VEC__)
  set_mask_norm();
  set_vector_mask(-1, -1);
  const int64_t v13 = 15;
  const int64_t v14 = 14;
  const int64_t v15 = 13;
  const int64_t v16 = 11;
  const int64_t v17 = 10;
  const int64_t v18 = 9;
  const int64_t v19 = 7;
  const int64_t v20 = 5;
  const int64_t v21 = 48;
  const int64_t v22 = 115168;

  const int64_t v23 = 45536;
  const int64_t v24 = 57824;
  const int64_t v25 = 111072;

  const int64_t v26 = 0;

  const int64_t v27 = 96;

  const int64_t v28 = 61920;

  const int64_t v29 = 78304;

  const int64_t v30 = 123360;

  const int64_t v31 = 127456;

  const int64_t v32 = 131552;

  const int64_t v33 = 135648;

  const int64_t v34 = 139744;

  const int64_t v35 = 480;

  const int64_t v36 = 4576;

  const int64_t v37 = 8672;
  const int64_t v38 = 49632;
  const int64_t v39 = 53728;

  const int64_t v40 = 94688;

  const int64_t v41 = 12768;

  const int64_t v42 = 16864;

  const int64_t v43 = 20960;

  const int64_t v44 = 25056;

  const int64_t v45 = 29152;

  const int64_t v46 = 33248;

  const int64_t v47 = 37344;

  const int64_t v48 = 41440;
  const int64_t v49 = 66016;
  const int64_t v50 = 70112;
  const int64_t v51 = 74208;
  const int64_t v52 = 119264;

  const int64_t v53 = 82400;

  const int64_t v54 = 86496;

  const int64_t v55 = 90592;

  const int64_t v56 = 98784;

  const int64_t v57 = 102880;

  const int64_t v58 = 106976;

  const int64_t v59 = 256;

  const int64_t v60 = 4096;

  const int64_t v61 = 1;
  const int64_t v62 = 6;

  const int64_t v63 = 8;

  const int64_t v64 = 24;

  const int64_t v65 = 96;

  const int64_t v66 = 0;

  const int64_t v67 = 2;

  const int64_t v68 = 4;

  const int32_t v69 = 1;

  const int32_t v70 = 8;

  const int64_t v71 = 4;

  const int64_t v72 = 3;

  const int64_t v73 = 1024;

  const int64_t v74 = 128;

  const int64_t v75 = 16;
  const int64_t v76 = 12;

  const int64_t v77 = 1;

  const int64_t v78 = 1;

  const int64_t v79 = 1;

  int64_t v80 = v59 * v60;

  int64_t v81 = v79 * v80;

  pto::Shape<1, 1, 1, -1, -1> v82 = pto::Shape<1, 1, 1, -1, -1>(v77, v78, v79, v59, v60);

  pto::Stride<-1, -1, -1, -1, -1> v83 = pto::Stride<-1, -1, -1, -1, -1>(v78 * v81, v81, v80, v60, v61);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v84 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v82, v83);

  const int64_t v85 = 1;

  const int64_t v86 = 1;

  const int64_t v87 = 1;

  int64_t v88 = v62 * v60;

  int64_t v89 = v87 * v88;

  pto::Shape<1, 1, 1, -1, -1> v90 = pto::Shape<1, 1, 1, -1, -1>(v85, v86, v87, v62, v60);

  pto::Stride<-1, -1, -1, -1, -1> v91 = pto::Stride<-1, -1, -1, -1, -1>(v86 * v89, v89, v88, v60, v61);

  const int64_t v93 = 1;

  const int64_t v94 = 1;

  const int64_t v95 = 1;

  int64_t v96 = v63 * v61;

  int64_t v97 = v95 * v96;

  pto::Shape<1, 1, 1, -1, -1> v98 = pto::Shape<1, 1, 1, -1, -1>(v93, v94, v95, v63, v61);

  pto::Stride<-1, -1, -1, -1, -1> v99 = pto::Stride<-1, -1, -1, -1, -1>(v94 * v97, v97, v96, v61, v63);

  GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::DN> v100 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::DN>(v3, v98, v99);

  const int64_t v101 = 1;

  const int64_t v102 = 1;

  const int64_t v103 = 1;

  int64_t v104 = v61 * v64;

  int64_t v105 = v103 * v104;

  pto::Shape<1, 1, 1, -1, -1> v106 = pto::Shape<1, 1, 1, -1, -1>(v101, v102, v103, v61, v64);

  pto::Stride<-1, -1, -1, -1, -1> v107 = pto::Stride<-1, -1, -1, -1, -1>(v102 * v105, v105, v104, v64, v61);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v108 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v4, v106, v107);

  const int64_t v109 = 1;

  const int64_t v110 = 1;

  const int64_t v111 = 1;

  int64_t v112 = v61 * v65;

  int64_t v113 = v111 * v112;

  pto::Shape<1, 1, 1, -1, -1> v114 = pto::Shape<1, 1, 1, -1, -1>(v109, v110, v111, v61, v65);

  pto::Stride<-1, -1, -1, -1, -1> v115 = pto::Stride<-1, -1, -1, -1, -1>(v110 * v113, v113, v112, v65, v61);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v116 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v5, v114, v115);

  const int64_t v117 = 1;

  const int64_t v118 = 1;

  const int64_t v119 = 1;

  int64_t v120 = v64 * v60;

  int64_t v121 = v119 * v120;

  pto::Shape<1, 1, 1, -1, -1> v122 = pto::Shape<1, 1, 1, -1, -1>(v117, v118, v119, v64, v60);

  pto::Stride<-1, -1, -1, -1, -1> v123 = pto::Stride<-1, -1, -1, -1, -1>(v118 * v121, v121, v120, v60, v61);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v124 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v6, v122, v123);

  const int64_t v125 = 1;

  const int64_t v126 = 1;

  const int64_t v127 = 1;

  int64_t v128 = v64 * v60;

  int64_t v129 = v127 * v128;

  pto::Shape<1, 1, 1, -1, -1> v130 = pto::Shape<1, 1, 1, -1, -1>(v125, v126, v127, v64, v60);

  pto::Stride<-1, -1, -1, -1, -1> v131 = pto::Stride<-1, -1, -1, -1, -1>(v126 * v129, v129, v128, v60, v61);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v132 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v7, v130, v131);
  ordered_rsag::exchange<false, bfloat16_t, false, false, true, true>(
      v1,v2,v3,v9,v10,(v8>=128),(128*(v8>=128)),v70,v11,nullptr, nullptr,v4,v5,v6,v7,0,order,active);
  #endif // __DAV_VEC__

  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}

}
namespace exchange_moe_exchange_hc_fused_1 {

template <typename Tensor>
static __aicore__ inline auto PTOAS__GLOBAL_TENSOR_DATA(Tensor &tensor)
    -> decltype(tensor.data()) {
  return tensor.data();
}

enum class PTOAutoSyncTailMode : int {
  kBarrierAll = 0,
  kSetWaitMte3ToSEvent0 = 1,
};

static __aicore__ inline void ptoas_auto_sync_tail(
    PTOAutoSyncTailMode mode = PTOAutoSyncTailMode::kBarrierAll) {
  switch (mode) {
  case PTOAutoSyncTailMode::kSetWaitMte3ToSEvent0:
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    break;
  case PTOAutoSyncTailMode::kBarrierAll:
  default:
    pipe_barrier(PIPE_ALL);
    break;
  }
}

template <typename Ptr>
static __aicore__ inline void PTOAS__DCCI_SINGLE_CACHE_LINE(Ptr ptr) {
  dcci((__gm__ void*)ptr, cache_line_t::SINGLE_CACHE_LINE);
}

static __aicore__ void moe_exchange_hc_fused_1(__gm__ float* v1, __gm__ bfloat16_t* v2, __gm__ int32_t* v3, __gm__ float* v4, __gm__ float* v5, __gm__ float* v6, __gm__ float* v7, int64_t v8, int64_t v9, int32_t v10, int64_t v11, __gm__ int64_t* v12, __gm__ int64_t* v13, int32_t v14, int32_t v15, __gm__ int32_t* order, int active) {
  using T = float;

  #if defined(__DAV_VEC__)
  set_mask_norm();
  set_vector_mask(-1, -1);
  const int64_t v16 = 15;
  const int64_t v17 = 14;
  const int64_t v18 = 13;
  const int64_t v19 = 11;
  const int64_t v20 = 10;
  const int64_t v21 = 9;
  const int64_t v22 = 7;
  const int64_t v23 = 5;
  const int64_t v24 = 48;
  const int64_t v25 = 115168;

  const int64_t v26 = 45536;
  const int64_t v27 = 57824;
  const int64_t v28 = 111072;

  const int64_t v29 = 0;

  const int64_t v30 = 96;

  const int64_t v31 = 61920;

  const int64_t v32 = 78304;

  const int64_t v33 = 123360;

  const int64_t v34 = 127456;

  const int64_t v35 = 131552;

  const int64_t v36 = 135648;

  const int64_t v37 = 139744;

  const int64_t v38 = 480;

  const int64_t v39 = 4576;

  const int64_t v40 = 8672;
  const int64_t v41 = 49632;
  const int64_t v42 = 53728;

  const int64_t v43 = 94688;

  const int64_t v44 = 12768;

  const int64_t v45 = 16864;

  const int64_t v46 = 20960;

  const int64_t v47 = 25056;

  const int64_t v48 = 29152;

  const int64_t v49 = 33248;

  const int64_t v50 = 37344;

  const int64_t v51 = 41440;
  const int64_t v52 = 66016;
  const int64_t v53 = 70112;
  const int64_t v54 = 74208;
  const int64_t v55 = 119264;

  const int64_t v56 = 82400;

  const int64_t v57 = 86496;

  const int64_t v58 = 90592;

  const int64_t v59 = 98784;

  const int64_t v60 = 102880;

  const int64_t v61 = 106976;

  const int64_t v62 = 256;

  const int64_t v63 = 4096;

  const int64_t v64 = 1;
  const int64_t v65 = 6;

  const int64_t v66 = 8;

  const int64_t v67 = 24;

  const int64_t v68 = 96;

  const int64_t v69 = 0;

  const int64_t v70 = 2;

  const int64_t v71 = 4;

  const int32_t v72 = 1;

  const int64_t v73 = 4;

  const int64_t v74 = 3;

  const int64_t v75 = 1024;

  const int64_t v76 = 16;
  const int64_t v77 = 12;

  const int64_t v78 = 1;

  const int64_t v79 = 1;

  const int64_t v80 = 1;

  int64_t v81 = v62 * v63;

  int64_t v82 = v80 * v81;

  pto::Shape<1, 1, 1, -1, -1> v83 = pto::Shape<1, 1, 1, -1, -1>(v78, v79, v80, v62, v63);

  pto::Stride<-1, -1, -1, -1, -1> v84 = pto::Stride<-1, -1, -1, -1, -1>(v79 * v82, v82, v81, v63, v64);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v85 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v83, v84);

  const int64_t v86 = 1;

  const int64_t v87 = 1;

  const int64_t v88 = 1;

  int64_t v89 = v65 * v63;

  int64_t v90 = v88 * v89;

  pto::Shape<1, 1, 1, -1, -1> v91 = pto::Shape<1, 1, 1, -1, -1>(v86, v87, v88, v65, v63);

  pto::Stride<-1, -1, -1, -1, -1> v92 = pto::Stride<-1, -1, -1, -1, -1>(v87 * v90, v90, v89, v63, v64);

  const int64_t v94 = 1;

  const int64_t v95 = 1;

  const int64_t v96 = 1;

  int64_t v97 = v66 * v64;

  int64_t v98 = v96 * v97;

  pto::Shape<1, 1, 1, -1, -1> v99 = pto::Shape<1, 1, 1, -1, -1>(v94, v95, v96, v66, v64);

  pto::Stride<-1, -1, -1, -1, -1> v100 = pto::Stride<-1, -1, -1, -1, -1>(v95 * v98, v98, v97, v64, v66);

  GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::DN> v101 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::DN>(v3, v99, v100);

  const int64_t v102 = 1;

  const int64_t v103 = 1;

  const int64_t v104 = 1;

  int64_t v105 = v64 * v67;

  int64_t v106 = v104 * v105;

  pto::Shape<1, 1, 1, -1, -1> v107 = pto::Shape<1, 1, 1, -1, -1>(v102, v103, v104, v64, v67);

  pto::Stride<-1, -1, -1, -1, -1> v108 = pto::Stride<-1, -1, -1, -1, -1>(v103 * v106, v106, v105, v67, v64);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v109 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v4, v107, v108);

  const int64_t v110 = 1;

  const int64_t v111 = 1;

  const int64_t v112 = 1;

  int64_t v113 = v64 * v68;

  int64_t v114 = v112 * v113;

  pto::Shape<1, 1, 1, -1, -1> v115 = pto::Shape<1, 1, 1, -1, -1>(v110, v111, v112, v64, v68);

  pto::Stride<-1, -1, -1, -1, -1> v116 = pto::Stride<-1, -1, -1, -1, -1>(v111 * v114, v114, v113, v68, v64);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v117 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v5, v115, v116);

  const int64_t v118 = 1;

  const int64_t v119 = 1;

  const int64_t v120 = 1;

  int64_t v121 = v67 * v63;

  int64_t v122 = v120 * v121;

  pto::Shape<1, 1, 1, -1, -1> v123 = pto::Shape<1, 1, 1, -1, -1>(v118, v119, v120, v67, v63);

  pto::Stride<-1, -1, -1, -1, -1> v124 = pto::Stride<-1, -1, -1, -1, -1>(v119 * v122, v122, v121, v63, v64);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v125 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v6, v123, v124);

  const int64_t v126 = 1;

  const int64_t v127 = 1;

  const int64_t v128 = 1;

  int64_t v129 = v67 * v63;

  int64_t v130 = v128 * v129;

  pto::Shape<1, 1, 1, -1, -1> v131 = pto::Shape<1, 1, 1, -1, -1>(v126, v127, v128, v67, v63);

  pto::Stride<-1, -1, -1, -1, -1> v132 = pto::Stride<-1, -1, -1, -1, -1>(v127 * v130, v130, v129, v63, v64);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v133 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v7, v131, v132);
  ordered_rsag::exchange<false, bfloat16_t, false, false, true, true>(
      v1,v2,v3,v12,v13,v9,v11,v10,v14,nullptr, nullptr,v4,v5,v6,v7,0,order,active);
  #endif // __DAV_VEC__

  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}

}
namespace exchange_moe_exchange_hc_fused_3 {

template <typename Tensor>
static __aicore__ inline auto PTOAS__GLOBAL_TENSOR_DATA(Tensor &tensor)
    -> decltype(tensor.data()) {
  return tensor.data();
}

enum class PTOAutoSyncTailMode : int {
  kBarrierAll = 0,
  kSetWaitMte3ToSEvent0 = 1,
};

static __aicore__ inline void ptoas_auto_sync_tail(
    PTOAutoSyncTailMode mode = PTOAutoSyncTailMode::kBarrierAll) {
  switch (mode) {
  case PTOAutoSyncTailMode::kSetWaitMte3ToSEvent0:
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    break;
  case PTOAutoSyncTailMode::kBarrierAll:
  default:
    pipe_barrier(PIPE_ALL);
    break;
  }
}

template <typename Ptr>
static __aicore__ inline void PTOAS__DCCI_SINGLE_CACHE_LINE(Ptr ptr) {
  dcci((__gm__ void*)ptr, cache_line_t::SINGLE_CACHE_LINE);
}

static __aicore__ void moe_exchange_hc_fused_3(__gm__ float* v1, __gm__ bfloat16_t* v2, __gm__ int32_t* v3, __gm__ float* v4, __gm__ float* v5, __gm__ float* v6, __gm__ float* v7, int64_t v8, __gm__ int64_t* v9, __gm__ int64_t* v10, int32_t v11, int32_t v12, __gm__ int32_t* order, int active) {
  using T = float;

  #if defined(__DAV_VEC__)
  set_mask_norm();
  set_vector_mask(-1, -1);
  const int64_t v13 = 15;
  const int64_t v14 = 14;
  const int64_t v15 = 13;
  const int64_t v16 = 11;
  const int64_t v17 = 10;
  const int64_t v18 = 9;
  const int64_t v19 = 7;
  const int64_t v20 = 5;
  const int64_t v21 = 48;
  const int64_t v22 = 115168;

  const int64_t v23 = 45536;
  const int64_t v24 = 57824;
  const int64_t v25 = 111072;

  const int64_t v26 = 0;

  const int64_t v27 = 96;

  const int64_t v28 = 61920;

  const int64_t v29 = 78304;

  const int64_t v30 = 123360;

  const int64_t v31 = 127456;

  const int64_t v32 = 131552;

  const int64_t v33 = 135648;

  const int64_t v34 = 139744;

  const int64_t v35 = 480;

  const int64_t v36 = 4576;

  const int64_t v37 = 8672;
  const int64_t v38 = 49632;
  const int64_t v39 = 53728;

  const int64_t v40 = 94688;

  const int64_t v41 = 12768;

  const int64_t v42 = 16864;

  const int64_t v43 = 20960;

  const int64_t v44 = 25056;

  const int64_t v45 = 29152;

  const int64_t v46 = 33248;

  const int64_t v47 = 37344;

  const int64_t v48 = 41440;
  const int64_t v49 = 66016;
  const int64_t v50 = 70112;
  const int64_t v51 = 74208;
  const int64_t v52 = 119264;

  const int64_t v53 = 82400;

  const int64_t v54 = 86496;

  const int64_t v55 = 90592;

  const int64_t v56 = 98784;

  const int64_t v57 = 102880;

  const int64_t v58 = 106976;

  const int64_t v59 = 256;

  const int64_t v60 = 4096;

  const int64_t v61 = 1;
  const int64_t v62 = 6;

  const int64_t v63 = 8;

  const int64_t v64 = 24;

  const int64_t v65 = 96;

  const int64_t v66 = 0;

  const int64_t v67 = 2;

  const int64_t v68 = 4;

  const int32_t v69 = 1;

  const int32_t v70 = 176;

  const int64_t v71 = 4;

  const int64_t v72 = 3;

  const int64_t v73 = 1024;

  const int64_t v74 = 16;
  const int64_t v75 = 12;

  const int64_t v76 = 1;

  const int64_t v77 = 1;

  const int64_t v78 = 1;

  int64_t v79 = v59 * v60;

  int64_t v80 = v78 * v79;

  pto::Shape<1, 1, 1, -1, -1> v81 = pto::Shape<1, 1, 1, -1, -1>(v76, v77, v78, v59, v60);

  pto::Stride<-1, -1, -1, -1, -1> v82 = pto::Stride<-1, -1, -1, -1, -1>(v77 * v80, v80, v79, v60, v61);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v83 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v81, v82);

  const int64_t v84 = 1;

  const int64_t v85 = 1;

  const int64_t v86 = 1;

  int64_t v87 = v62 * v60;

  int64_t v88 = v86 * v87;

  pto::Shape<1, 1, 1, -1, -1> v89 = pto::Shape<1, 1, 1, -1, -1>(v84, v85, v86, v62, v60);

  pto::Stride<-1, -1, -1, -1, -1> v90 = pto::Stride<-1, -1, -1, -1, -1>(v85 * v88, v88, v87, v60, v61);

  const int64_t v92 = 1;

  const int64_t v93 = 1;

  const int64_t v94 = 1;

  int64_t v95 = v63 * v61;

  int64_t v96 = v94 * v95;

  pto::Shape<1, 1, 1, -1, -1> v97 = pto::Shape<1, 1, 1, -1, -1>(v92, v93, v94, v63, v61);

  pto::Stride<-1, -1, -1, -1, -1> v98 = pto::Stride<-1, -1, -1, -1, -1>(v93 * v96, v96, v95, v61, v63);

  GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::DN> v99 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::DN>(v3, v97, v98);

  const int64_t v100 = 1;

  const int64_t v101 = 1;

  const int64_t v102 = 1;

  int64_t v103 = v61 * v64;

  int64_t v104 = v102 * v103;

  pto::Shape<1, 1, 1, -1, -1> v105 = pto::Shape<1, 1, 1, -1, -1>(v100, v101, v102, v61, v64);

  pto::Stride<-1, -1, -1, -1, -1> v106 = pto::Stride<-1, -1, -1, -1, -1>(v101 * v104, v104, v103, v64, v61);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v107 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v4, v105, v106);

  const int64_t v108 = 1;

  const int64_t v109 = 1;

  const int64_t v110 = 1;

  int64_t v111 = v61 * v65;

  int64_t v112 = v110 * v111;

  pto::Shape<1, 1, 1, -1, -1> v113 = pto::Shape<1, 1, 1, -1, -1>(v108, v109, v110, v61, v65);

  pto::Stride<-1, -1, -1, -1, -1> v114 = pto::Stride<-1, -1, -1, -1, -1>(v109 * v112, v112, v111, v65, v61);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v115 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v5, v113, v114);

  const int64_t v116 = 1;

  const int64_t v117 = 1;

  const int64_t v118 = 1;

  int64_t v119 = v64 * v60;

  int64_t v120 = v118 * v119;

  pto::Shape<1, 1, 1, -1, -1> v121 = pto::Shape<1, 1, 1, -1, -1>(v116, v117, v118, v64, v60);

  pto::Stride<-1, -1, -1, -1, -1> v122 = pto::Stride<-1, -1, -1, -1, -1>(v117 * v120, v120, v119, v60, v61);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v123 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v6, v121, v122);

  const int64_t v124 = 1;

  const int64_t v125 = 1;

  const int64_t v126 = 1;

  int64_t v127 = v64 * v60;

  int64_t v128 = v126 * v127;

  pto::Shape<1, 1, 1, -1, -1> v129 = pto::Shape<1, 1, 1, -1, -1>(v124, v125, v126, v64, v60);

  pto::Stride<-1, -1, -1, -1, -1> v130 = pto::Stride<-1, -1, -1, -1, -1>(v125 * v128, v128, v127, v60, v61);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v131 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v7, v129, v130);
  ordered_rsag::exchange<false, bfloat16_t, false, false, true, true>(
      v1,v2,v3,v9,v10,(v8>=128),(128*(v8>=128)),v70,v11,nullptr, nullptr,v4,v5,v6,v7,0,order,active);
  #endif // __DAV_VEC__

  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}

}

// Tensor address decoding and signals between the mixed kernel stages.

template<class Type>
static __aicore__ inline __gm__ Type* data(__gm__ int64_t* args, int i) {
    auto* t = reinterpret_cast<__gm__ Tensor*>(args[i]);
    return reinterpret_cast<__gm__ Type*>(t->buffer.addr) + t->start_offset;
}
static __aicore__ inline void release_stage(__gm__ int32_t* flag) {
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    *reinterpret_cast<volatile __gm__ int32_t*>(flag)=1;
    dcci((__gm__ void*)flag,cache_line_t::SINGLE_CACHE_LINE,CACHELINE_OUT);
    dsb(DSB_DDR);
}
static __aicore__ inline void await_stage(__gm__ int32_t* flag) {
    int value;
    do {
        dcci((__gm__ void*)flag,cache_line_t::SINGLE_CACHE_LINE);
        dsb(DSB_DDR);
        value=*reinterpret_cast<volatile __gm__ int32_t*>(flag);
    } while(value != 1);
}
static __aicore__ inline void clear_stage(__gm__ int32_t* flag) {
    *reinterpret_cast<volatile __gm__ int32_t*>(flag)=0;
    dcci((__gm__ void*)flag,cache_line_t::SINGLE_CACHE_LINE,CACHELINE_OUT);
    dsb(DSB_DDR);
}

// Optional private 64-byte ECHO roster producer on physical AIV lane 47.

#if LOWLAT_MK1_ECHO
// Run on an otherwise idle lane while the existing FFN epilogue exchanges.
// Only private next-cycle hints are written. True routing never reads this row.
static __aicore__ __attribute__((noinline)) void publish_next_roster(
    __gm__ int32_t* out, const __gm__ int32_t* indices, int active
) {
    uint8_t votes[256]={};
    uint8_t used[36];
    int count=0;
    const int tokens=active<6 ? active : 6;
    for (int row=0; row<tokens; ++row)
        dcci((__gm__ void*)(indices+16*row), cache_line_t::SINGLE_CACHE_LINE);
    dsb(DSB_DDR);
    for (int row=0; row<tokens; ++row) {
        for (int j=0; j<6; ++j) {
            const int id=indices[16*row+j];
            if (id>=0 && id<256 && !votes[id]++) used[count++]=id;
        }
    }
    out[0]=256;
    int selected=1;
    while (selected<10) {
        int best=-1, frequency=0;
        for (int i=0; i<count; ++i) {
            const int id=used[i], n=votes[id];
            if (n>frequency || (n>0 && n==frequency && id<best)) {
                best=id;
                frequency=n;
            }
        }
        if (best<0) break;
        out[selected++]=best;
        votes[best]=0;
    }
    out[14]=selected;
    out[15]=0x4d4f4552;
    dcci((__gm__ void*)out,cache_line_t::SINGLE_CACHE_LINE,CACHELINE_OUT);
    dsb(DSB_DDR);
}
#endif

// FID 231 mixed launch Vector schedule.

extern "C" __aicore__ __attribute__((always_inline)) void kernel_entry(__gm__ int64_t* args) {
    set_atomic_none();
    const int block=get_block_idx(args);
    const int lane=get_sub_block_id(args);
    auto* x=data<float>(args,0);
    auto* hc_fn=data<float>(args,1);
    auto* hc_scale=data<float>(args,2);
    auto* hc_base=data<float>(args,3);
    auto* gamma=data<bfloat16_t>(args,4);
    auto* gate_w=data<float>(args,5);
    auto* bias=data<float>(args,6);
    auto* ids=data<int64_t>(args,7);
    auto* hash_w=data<int32_t>(args,8);
    auto* w1=data<int8_t>(args,9);
    auto* w3=data<int8_t>(args,10);
    auto* w2=data<int8_t>(args,11);
    auto* w1s=data<float>(args,12);
    auto* w3s=data<float>(args,13);
    auto* w2s=data<float>(args,14);
    auto* route_signal=data<int32_t>(args,15);
    auto* win=data<float>(args,16);
    auto* sig=data<int32_t>(args,17);
    auto* dst=data<float>(args,18);
    auto* arena=data<int8_t>(args,19);
    const int32_t axis=static_cast<int32_t>(args[20]);
    const int32_t active=static_cast<int32_t>(args[21]);
    const int32_t route_layer=static_cast<int32_t>(args[22]);
    const int32_t rank=static_cast<int32_t>(args[23]);
    const int32_t route_epoch=static_cast<int32_t>(args[24]);
    const int64_t my_row=static_cast<int64_t>(args[25]);
    auto* route_ctx=reinterpret_cast<__gm__ int64_t*>(args[26]);
    auto* win_ctx=reinterpret_cast<__gm__ int64_t*>(args[27]);
    auto* sig_ctx=reinterpret_cast<__gm__ int64_t*>(args[28]);
    const int64_t lane_exchange=static_cast<int64_t>(args[29]);
    const int32_t expected=static_cast<int32_t>(args[30]);
    const int64_t lane_base=static_cast<int64_t>(args[31]);
    auto* mix=reinterpret_cast<__gm__ float*>(arena+0);
    auto* rms=reinterpret_cast<__gm__ float*>(arena+16384);
    auto* post=reinterpret_cast<__gm__ float*>(arena+18432);
    auto* comb=reinterpret_cast<__gm__ float*>(arena+18944);
    auto* xg=reinterpret_cast<__gm__ float*>(arena+19456);
    auto* inv=reinterpret_cast<__gm__ float*>(arena+281600);
    auto* scale=reinterpret_cast<__gm__ float*>(arena+282112);
    auto* qx=reinterpret_cast<__gm__ int8_t*>(arena+282624);
    auto* logits=reinterpret_cast<__gm__ float*>(arena+307200);
    auto* indices=reinterpret_cast<__gm__ int32_t*>(arena+323584);
    auto* weights=reinterpret_cast<__gm__ float*>(arena+324096);
    auto* recv=reinterpret_cast<__gm__ int8_t*>(arena+324608);
    auto* routes=reinterpret_cast<__gm__ mk1_route::Record*>(arena+2750976);
    auto* order=reinterpret_cast<__gm__ int32_t*>(arena+2749440);
    auto* y=reinterpret_cast<__gm__ bfloat16_t*>(arena+2758656);
    auto* pipe=reinterpret_cast<__gm__ float*>(arena+7608320);
    auto* half_h=reinterpret_cast<__gm__ float*>(arena+10754048);
    auto* tail_pipe=reinterpret_cast<__gm__ float*>(arena+10950656);
    auto* credit=reinterpret_cast<__gm__ int32_t*>(arena+14194688);
    if(block<8) pre::hc_pre_linear_rms_aiv(x, hc_fn, mix, rms, 6, 16, block, 8, lane);
    SYNCALL<SyncCoreType::Mix>();
    float inv_cache=0.0f;
    if (block<6 && lane==0 && active>0) {
        norm::hc_mix_ffn_norm(mix, rms, hc_scale, hc_base, x, gamma, xg, inv, scale, recv + 2359296, 16, 16, block, 6, inv_cache);
        release_stage(credit+32*block);
    }
    if (block==23 && lane==1) { sink::hc_reduce_post_and_sinkhorn(mix, rms, hc_base, post, hc_base, comb, 16, 6, hc_scale[1], hc_scale[2], 0, 1); }
    if (block<7 && lane==0) {
        await_stage(credit+32*6);
        switch(axis) {
    case 0: route0::route_sort_and_group(logits, inv, ids, hash_w, indices, weights, route_signal, recv, order, qx, scale, routes, active, rank, route_ctx, block, 7, inv_cache); break;
    case 1: route1::route_sort_and_group_0(logits, inv, ids, hash_w, indices, weights, route_signal, recv, order, qx, scale, routes, active, rank, route_ctx, block, 7, inv_cache); break;
    case 2: route2::route_sort_and_group_1(logits, inv, ids, hash_w, indices, weights, bias, route_signal, recv, order, qx, scale, routes, active, route_layer, rank, route_epoch, route_ctx, block, 7, inv_cache); break;
    case 3: route3::route_sort_and_group_2(logits, inv, bias, indices, weights, route_signal, recv, order, qx, scale, routes, active, rank, route_epoch, route_ctx, block, 7, inv_cache); break;
    case 4: route4::route_sort_and_group_3(logits, inv, bias, indices, weights, route_signal, recv, order, qx, scale, routes, active, rank, route_ctx, block, 7, inv_cache); break;
}

    }
    dsb(DSB_DDR);
    SYNCALL<SyncCoreType::Mix>();
    const bool partner = mk1_route::rows(mk1_route::header(routes+24)) > 0 &&
                         mk1_route::rows(mk1_route::header(routes+36)) == 0;
    expert::exp_routed_balanced_aiv(y, routes, recv, w1, w3, w1s, w3s,
          w2, w2s, pipe + block * 32768, block, 24, lane, partner);
    if (partner)
        expert::expert_tail_partner_hard_aiv(routes, recv, w1, w3, w1s, w3s,
            half_h, y, w2, w2s, tail_pipe + block * 32768, block, 24, lane);
    dsb(DSB_DDR);
    SYNCALL<SyncCoreType::Mix>();
#if LOWLAT_MK1_ECHO
    if (block==23 && lane==1 && active>0) {
        auto* next=reinterpret_cast<__gm__ int32_t*>(args[32]);
        if (next!=nullptr) publish_next_roster(next,indices,active);
    }
#endif

    if (block<8 && lane==0) { switch(axis) {
    case 0: exchange_moe_exchange_hc_fused::moe_exchange_hc_fused(win, y, sig, post, comb, x, dst, my_row, win_ctx, sig_ctx, block, 8, order, active); break;
    case 1: exchange_moe_exchange_hc_fused_0::moe_exchange_hc_fused_0(win, y, sig, post, comb, x, dst, my_row, win_ctx, sig_ctx, block, 8, order, active); break;
    case 2: exchange_moe_exchange_hc_fused_1::moe_exchange_hc_fused_1(win, y, sig, post, comb, x, dst, my_row, lane_exchange, expected, lane_base, win_ctx, sig_ctx, block, 8, order, active); break;
    case 3: exchange_moe_exchange_hc_fused_1::moe_exchange_hc_fused_1(win, y, sig, post, comb, x, dst, my_row, lane_exchange, expected, lane_base, win_ctx, sig_ctx, block, 8, order, active); break;
    case 4: exchange_moe_exchange_hc_fused_3::moe_exchange_hc_fused_3(win, y, sig, post, comb, x, dst, my_row, win_ctx, sig_ctx, block, 8, order, active); break;
} }

}
