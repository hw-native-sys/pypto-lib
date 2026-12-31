// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include <pto/pto-inst.hpp>
#include "contracts/router_arguments.hpp"
#include "tensor.h"
#include "intrinsic.h"

namespace lowlat::runtime::native_route {
using namespace pto;
template<typename T,int N> using Vec=Tile<TileType::Vec,T,1,N>;
template<typename T,int N> using Gm=GlobalTensor<T,Shape<1,1,1,1,N>,pto::Stride<N,N,N,N,1>,Layout::ND>;
__aicore__ inline __gm__ int64_t* words(uint64_t address) { return reinterpret_cast<__gm__ int64_t*>(address); }
template<typename T> __aicore__ inline __gm__ T* data(__gm__ int64_t* args,int index) {
    return reinterpret_cast<__gm__ T*>(args[index]);
}
#ifdef __DAV_VEC__
__tf__ __aicore__ inline void score(
    Vec<float,384>::TileDType __in__ logits_arg,Vec<float,384>::TileDType __in__ bias_arg,
    Vec<float,384>::TileDType __out__ scores_arg,Vec<float,384>::TileDType __out__ biased_arg) {
    auto* logits=reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(logits_arg));
    auto* bias=reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(bias_arg));
    auto* scores=reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(scores_arg));
    auto* biased=reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(biased_arg));
    __VEC_SCOPE__ {
        const auto full=pset_b32(PAT_ALL);
#pragma clang loop unroll(disable)
        for(uint16_t offset=0;offset<384;offset+=64) {
            RegTensor<float> x,b,zero,one,t,e,p,c,negative,positive,y;
            vlds(x,logits,offset,NORM);vlds(b,bias,offset,NORM);vbr(zero,0.f);vbr(one,1.f);
            MaskReg sign;vcmps_gt(sign,x,0.f,full);
            vabs(t,x,full);vmuls(t,t,-.5f,full,MODE_ZEROING);vexp(e,t,full,MODE_ZEROING);
            vmul(t,e,e,full,MODE_ZEROING);vsub(t,one,t,full,MODE_ZEROING);
            // Preserve every polynomial coefficient and fused operation.
            vbr(p,4.71802573883906007e-4f);
#define ROUTE_HORNER(value) vbr(c,value); vmula(c,p,t,full,MODE_ZEROING); p=c
            ROUTE_HORNER(-4.22692392021417618e-4f);
            ROUTE_HORNER(-8.53642850415781140e-5f);
            ROUTE_HORNER(2.19207606278359890e-3f);
            ROUTE_HORNER(2.92900949716567993e-4f);
            ROUTE_HORNER(4.98603982850909233e-3f);
            ROUTE_HORNER(1.11446101218461990e-2f);
            ROUTE_HORNER(3.28707918524742126e-2f);
            ROUTE_HORNER(1.15995183587074280e-1f);
            ROUTE_HORNER(8.32554638385772705e-1f);
#undef ROUTE_HORNER
            vmul(negative,e,p,full,MODE_ZEROING);
            vmax(positive,x,zero,full,MODE_ZEROING);vmula(positive,negative,negative,full,MODE_ZEROING);
            vsqrt(positive,positive,full,MODE_ZEROING);vsel(y,positive,negative,sign);
            vsts(y,scores,offset,NORM_B32,full);vadd(y,y,b,full,MODE_ZEROING);vsts(y,biased,offset,NORM_B32,full);
        }
    }
}

__tf__ __aicore__ inline void select_six(
    Vec<float,384>::TileDType __in__ biased_arg,Vec<float,384>::TileDType __in__ scores_arg,
    Vec<int32_t,8>::TileDType __out__ ids_arg,Vec<float,8>::TileDType __out__ gains_arg) {
    auto* biased=reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(biased_arg));
    auto* scores=reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(scores_arg));
    auto* ids=reinterpret_cast<__ubuf__ int32_t*>(__cce_get_tile_ptr(ids_arg));
    auto* gains=reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(gains_arg));
    __VEC_SCOPE__ {
        const auto full=pset_b32(PAT_ALL),eight=pset_b32(PAT_VL8);
        RegTensor<float> candidates[6],selected,negative;
        RegTensor<int32_t> index[6],sentinel,lanes,winners;
        vbr(winners,0); vbr(negative,-3.4028234663852886e38f);
        vbr(sentinel,2147483647); vci(lanes,0,INC_ORDER);
#pragma unroll
        for(uint16_t chunk=0;chunk<6;++chunk) {
            vlds(candidates[chunk],biased,chunk*64,NORM);
            vci(index[chunk],chunk*64,INC_ORDER);
        }
        // Retain the six winners until the single gain gather.
#pragma clang loop unroll(disable)
        for(uint16_t choice=0;choice<6;++choice) {
            // Keep the lower 64-column chunk on equality at every
            // level. The final cross-lane tie still uses the lowest ID.
            RegTensor<float> value[3],maximum,best;
            RegTensor<int32_t> id[3],first,winner;
#pragma unroll
            for(uint16_t j=0;j<3;++j) {
                MaskReg high;
                vcmp_gt(high,candidates[2*j+1],candidates[2*j],full);
                vsel(id[j],index[2*j+1],index[2*j],high);
                vmax(value[j],candidates[2*j],candidates[2*j+1],full,MODE_ZEROING);
            }
            MaskReg high1,high2;
            vcmp_gt(high1,value[1],value[0],full);
            vsel(first,id[1],id[0],high1);
            vmax(maximum,value[0],value[1],full,MODE_ZEROING);
            vcmp_gt(high2,value[2],maximum,full);
            vsel(first,id[2],first,high2);
            vmax(maximum,maximum,value[2],full,MODE_ZEROING);
            vcmax(best,maximum,full,MODE_ZEROING);vdup(best,best,full,POS_LOWEST,MODE_ZEROING);
            MaskReg match;vcmp_eq(match,maximum,best,full);vsel(first,first,sentinel,match);vcmin(winner,first,full,MODE_ZEROING);
            MaskReg output;
            vcmps_eq(output,lanes,choice,eight);
            vdup(winners,winner,output,POS_LOWEST,MODE_MERGING);
            vdup(winner,winner,full,POS_LOWEST,MODE_ZEROING);
#pragma unroll
            for(uint16_t chunk=0;chunk<6;++chunk) {MaskReg chosen;vcmp_eq(chosen,index[chunk],winner,full);vsel(candidates[chunk],negative,candidates[chunk],chosen);}
        }
        vsts(winners,ids,0,NORM_B32,eight);
        // Gather the six unbiased values once. A corrupt score must
        // never turn the sentinel ID into an out-of-range UB load.
        RegTensor<int32_t> safe;
        vmins(safe,winners,383,eight,MODE_ZEROING);
        uint32_t live=6;
        const auto six=CreatePredicate<float>(live);
        mem_bar(VST_VLD);
        RegTensor<float> raw,padding;
        vbr(padding,0.0f);
        vgather2(raw,scores,(RegTensor<uint32_t>&)safe,six);
        vsel(selected,raw,padding,six);
        RegTensor<float> sum=selected,shuffled,unity,zero;RegTensor<uint32_t> offsets,bit;
        // Match the old xor 4/2/1 sum separately in each of eight lanes.
#pragma clang loop unroll(disable)
        for(uint16_t shift=4;shift>0;shift>>=1) {
            vbr(bit,uint32_t(shift));vxor(offsets,(RegTensor<uint32_t>&)lanes,bit,eight,MODE_ZEROING);
            vselr((RegTensor<uint32_t>&)shuffled,(RegTensor<uint32_t>&)sum,offsets);vadd(sum,sum,shuffled,eight,MODE_ZEROING);
        }
        vbr(unity,1.f);vbr(zero,0.f);MaskReg positive;vcmps_gt(positive,sum,0.f,eight);vsel(sum,sum,unity,positive);
        vmuls(selected,selected,1.5f,eight,MODE_ZEROING);vdiv(selected,selected,sum,eight);
        vsts(selected,gains,0,NORM_B32,eight);
    }
}

// Every router transfer is a fixed, contiguous whole number of
// 32-byte blocks except U. Keep its four-byte store separate.
template<class T>
__aicore__ inline void load_row(int offset, __gm__ T* src, int bytes) {
    constexpr auto hint=static_cast<uint8_t>(TLoadL2Hint::NormalFirstVictim);
    pto_copy_gm_to_ubuf_align_v2<uint8_t>(reinterpret_cast<__ubuf__ uint8_t*>(offset),
        reinterpret_cast<__gm__ uint8_t*>(src),0,1,bytes,0,0,false,hint,0,0);
}
template<class T>
__aicore__ inline void store_row(__gm__ T* dst, int offset, int bytes) {
    pto_copy_ubuf_to_gm_align_v2(reinterpret_cast<__gm__ uint8_t*>(dst),
        reinterpret_cast<__ubuf__ uint8_t*>(offset),0,1,bytes,0,0,0);
}

__aicore__ inline __gm__ float* stage_bias(uint64_t packet, int row) {
    auto* args=words(packet);
    load_row(1536,data<float>(args,1),1536);
    return data<float>(args,0)+row*384;
}

template<bool Queued=false>
__aicore__ __attribute__((always_inline)) inline void top6(uint64_t packet,int row,
                                                       __gm__ float* staged=nullptr) {
    set_atomic_none();set_ctrl(sbitset1(get_ctrl(),60));
    auto* args=words(packet);
    Vec<float,384> logits,bias,scores,biased;Vec<int32_t,8> ids;Vec<float,8> gains;
    TASSIGN(logits,0);TASSIGN(bias,1536);TASSIGN(scores,3072);TASSIGN(biased,4608);TASSIGN(ids,6144);TASSIGN(gains,6176);
    if constexpr (!Queued) staged=stage_bias(packet,row);
    load_row(0,staged,1536);
    PtoSetWaitFlag<PIPE_MTE2,PIPE_V>();
    score(logits.data(),bias.data(),scores.data(),biased.data());
    select_six(biased.data(),scores.data(),ids.data(),gains.data());
    PtoSetWaitFlag<PIPE_V,PIPE_MTE3>();
    store_row(data<int32_t>(args,2)+row*8,6144,32);
    store_row(data<float>(args,3)+row*8,6176,32);
    // The resident caller posts #14 on this MTE3 immediately.
    if constexpr (!Queued) {PtoSetWaitFlag<PIPE_MTE3,PIPE_S>();dsb(DSB_DDR);}
}

// Byte tags replace the per-route scalar bridge.
// Each (expert, token) byte has a sole writer; gain bits never enter arithmetic.
using Tags=Vec<uint8_t,3072>;
using Prefix=Vec<uint32_t,64>;
__tf__ __aicore__ inline void compact_init(
    Vec<float,768>::TileDType __out__ coeff_arg,Tags::TileDType __out__ tags_arg,
    Vec<uint32_t,48>::TileDType __out__ cmd_arg) {
    auto* commands=reinterpret_cast<__ubuf__ uint32_t*>(__cce_get_tile_ptr(cmd_arg));
    auto* coeff=reinterpret_cast<__ubuf__ uint32_t*>(__cce_get_tile_ptr(coeff_arg));
    auto* tags=reinterpret_cast<__ubuf__ uint32_t*>(__cce_get_tile_ptr(tags_arg));
    __VEC_SCOPE__ {
        const auto full=pset_b32(PAT_ALL);uint32_t slot_count=48;
        const auto slots=plt_b32(slot_count,POST_UPDATE);
        RegTensor<uint32_t> zero;vbr(zero,0u);
        vsts(zero,commands,0,NORM_B32,slots);
#pragma clang loop unroll(disable)
        for(uint16_t offset=0;offset<768;offset+=64) {
            vsts(zero,coeff,offset,NORM_B32,full);vsts(zero,tags,offset,NORM_B32,full);
        }
    }
}

__tf__ __aicore__ inline void compact_plan(
    Vec<int32_t,64>::TileDType __in__ ids_arg,Vec<float,64>::TileDType __in__ gains_arg,
    Vec<float,768>::TileDType __out__ coeff_arg,Tags::TileDType __out__ tags_arg,
    Prefix::TileDType __out__ prefix_arg,Vec<uint32_t,48>::TileDType __out__ cmd_arg) {
    auto* ids=reinterpret_cast<__ubuf__ uint32_t*>(__cce_get_tile_ptr(ids_arg));
    auto* gains=reinterpret_cast<__ubuf__ uint32_t*>(__cce_get_tile_ptr(gains_arg));
    auto* commands=reinterpret_cast<__ubuf__ uint32_t*>(__cce_get_tile_ptr(cmd_arg));
    auto* coeff=reinterpret_cast<__ubuf__ uint32_t*>(__cce_get_tile_ptr(coeff_arg));
    auto* tags=reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(tags_arg));
    auto* prefix_out=reinterpret_cast<__ubuf__ uint32_t*>(__cce_get_tile_ptr(prefix_arg));
    __VEC_SCOPE__ {
        const auto full=pset_b32(PAT_ALL),low64=pset_b16(PAT_VL64),full16=pset_b16(PAT_ALL);
        RegTensor<uint32_t> lane,row,col,e,zero,seven,checked,maximum,index,code;
        vci((RegTensor<int32_t>&)lane,0,INC_ORDER);vbr(zero,0u);vbr(seven,7u);
        vshrs(row,lane,3u,full,MODE_ZEROING);vand(col,lane,seven,full,MODE_ZEROING);
        MaskReg live,valid;vcmps_lt(live,col,6u,full);vlds(e,ids,0,NORM);
        vsel(checked,e,zero,live);vcmax(maximum,checked,full,MODE_ZEROING);
        vdup(maximum,maximum,full,POS_LOWEST,MODE_ZEROING);vcmps_lt(valid,maximum,384u,full);
        pand(live,live,valid,full);vsel(e,e,zero,live);
        vshls(index,e,3u,full,MODE_ZEROING);vadd(index,index,row,full,MODE_ZEROING);
        vshls(code,lane,1u,full,MODE_ZEROING);vadds(code,code,1u,full,MODE_ZEROING);
        RegTensor<uint16_t> index16,code16;
        vpack(index16,index,LOWER);vpack(code16,code,LOWER);
        MaskReg live16;ppack(live16,live,LOWER);pand(live16,live16,low64,full16);
        vscatter((RegTensor<uint8_t>&)code16,tags,index16,live16);
        mem_bar(VST_VLD);
        RegTensor<uint32_t> lo,hi,next,byte_bits,mask_lo,mask_hi,mask,f,three,shift,words,first,sixtythree;
        vshls(index,e,1u,full,MODE_ZEROING);vadds(next,index,1u,full,MODE_ZEROING);
        vgather2(lo,reinterpret_cast<__ubuf__ uint32_t*>(tags),index,full);
        vgather2(hi,reinterpret_cast<__ubuf__ uint32_t*>(tags),next,full);
        vbr(byte_bits,0x01010101u);vand(mask_lo,lo,byte_bits,full,MODE_ZEROING);vand(mask_hi,hi,byte_bits,full,MODE_ZEROING);
        vmuls(mask_lo,mask_lo,0x01020408u,full,MODE_ZEROING);vmuls(mask_hi,mask_hi,0x10204080u,full,MODE_ZEROING);
        vor(mask,mask_lo,mask_hi,full,MODE_ZEROING);vshrs(mask,mask,24u,full,MODE_ZEROING);
        // C310 does not expose VBCNT. A three-test CTZ on an 8-bit mask
        // uses the same supported vector instructions as the rest of Route.
        RegTensor<uint32_t> remaining=mask,limit,low,shifted,advanced;
        vbr(f,0u);
#pragma clang loop unroll(disable)
        for(uint16_t bit=4;bit>0;bit>>=1) {
            vbr(limit,uint32_t((1u<<bit)-1u));vand(low,remaining,limit,full,MODE_ZEROING);
            MaskReg skip;vcmps_eq(skip,low,0u,full);
            vshrs(shifted,remaining,uint32_t(bit),full,MODE_ZEROING);vsel(remaining,shifted,remaining,skip);
            vadds(advanced,f,uint32_t(bit),full,MODE_ZEROING);vsel(f,advanced,f,skip);
        }
        MaskReg unique,first_half;vcmp_eq(unique,row,f,live);vcmps_lt(first_half,f,4u,live);vsel(words,lo,hi,first_half);
        vbr(three,3u);vand(shift,f,three,full,MODE_ZEROING);vshls(shift,shift,3u,full,MODE_ZEROING);vadds(shift,shift,1u,full,MODE_ZEROING);
        vshr(first,words,(RegTensor<int32_t>&)shift,full,MODE_ZEROING);vbr(sixtythree,63u);vand(first,first,sixtythree,full,MODE_ZEROING);
        RegTensor<uint32_t> prefix,slot,out_slot,weight_index,gain;
        vbr(prefix,0u);vusqz(prefix,unique);vselr(slot,prefix,first);vsel(slot,slot,zero,live);vsel(out_slot,prefix,zero,unique);
        vshls(weight_index,slot,4u,full,MODE_ZEROING);vadd(weight_index,weight_index,row,full,MODE_ZEROING);vlds(gain,gains,0,NORM);
        vscatter(gain,coeff,weight_index,live);
        // M16 block count for six expanded rows per contribution is
        // 1+[n>=3]+[n>=6]. Three exclusive ranks give the first block
        // of every distinct expert in the same pass as the IDs.
        RegTensor<uint32_t> n,tmp,m1,m2,m4,extra,where,cmd;
        vbr(m1,0x55u); vbr(m2,0x33u); vbr(m4,15u);
        vshrs(tmp,mask,1u,full,MODE_ZEROING); vand(tmp,tmp,m1,full,MODE_ZEROING);
        vsub(n,mask,tmp,full,MODE_ZEROING);
        vshrs(tmp,n,2u,full,MODE_ZEROING); vand(tmp,tmp,m2,full,MODE_ZEROING);
        vand(n,n,m2,full,MODE_ZEROING); vadd(n,n,tmp,full,MODE_ZEROING);
        vshrs(tmp,n,4u,full,MODE_ZEROING); vadd(n,n,tmp,full,MODE_ZEROING);
        vand(n,n,m4,full,MODE_ZEROING);
        MaskReg second,third;
        vcmps_ge(second,n,3u,unique); vcmps_ge(third,n,6u,unique);
        vusqz(extra,second); vadd(where,prefix,extra,full,MODE_ZEROING);
        vusqz(extra,third); vadd(where,where,extra,full,MODE_ZEROING);
        // Fold expert IDs into the same plan read as the mask and
        // M16 offset. Inactive lanes cannot publish a command.
        vadds(cmd,n,uint32_t(-1),full,MODE_ZEROING);
        vshls(cmd,cmd,23u,full,MODE_ZEROING);
        vshls(where,where,17u,full,MODE_ZEROING);
        vshls(tmp,e,8u,full,MODE_ZEROING);
        vor(where,where,tmp,full);
        vor(cmd,cmd,where,full); vor(cmd,cmd,mask,full);
        // One exclusive rank per additional contribution. Together
        // these count all routes preceding this slot (0..47).
        RegTensor<uint32_t> preceding=prefix;
#pragma clang loop unroll(disable)
        for (uint16_t z=2;z<=8;++z) {
            MaskReg nth;
            vcmps_ge(nth,n,static_cast<uint32_t>(z),unique);
            vusqz(extra,nth); vadd(preceding,preceding,extra,full,MODE_ZEROING);
        }
        vshls(preceding,preceding,26u,full,MODE_ZEROING);
        vor(cmd,cmd,preceding,full);
        vscatter(cmd,commands,out_slot,unique);
        // Lane 63 is padding. Its exclusive prefix equals union U.
        RegTensor<uint32_t> count;
        vdup(count,prefix,full,POS_HIGHEST,MODE_ZEROING);
        vsts(count,prefix_out,0,NORM_B32,full);
    }
}

template<bool Queued=false>
__aicore__ __attribute__((always_inline)) inline void compact(uint64_t packet,__gm__ uint32_t* rows) {
    auto* args=words(packet);
    Vec<int32_t,64> ids; Vec<float,64> gains;
    Vec<uint32_t,48> cmd;
    Vec<float,768> coeff;Prefix prefix;Tags tags;
    // Compact can initialize tags while Top6 is still storing IDs
    // and gains from [6144,6208). Retain those sources through selector retirement.
    constexpr int base=Queued ? 8192 : 0;
    static_assert(!Queued || (base>=6208 && base+4352+3072<=16*1024));
    constexpr UbRegion commands = UbRegion::from_size(base + 7424, 48 * sizeof(uint32_t));
    static_assert(commands.end <= 16 * 1024);
    TASSIGN(cmd, commands.begin);
    TASSIGN(ids,base); TASSIGN(gains,base+256);
    TASSIGN(coeff,base+1024); TASSIGN(prefix,base+4096); TASSIGN(tags,base+4352);
    load_row(base,data<int32_t>(args,0),256);
    load_row(base+256,data<float>(args,1),256);
    // Separate initialization VF avoids the A5 VST->VSCATTER issue #409.
    compact_init(coeff.data(),tags.data(),cmd.data());
    PtoSetWaitFlag<PIPE_MTE2,PIPE_V>();
    compact_plan(ids.data(),gains.data(),coeff.data(),tags.data(),prefix.data(),cmd.data());
    PtoSetWaitFlag<PIPE_V,PIPE_MTE3>();
    store_row(rows,commands.begin,192);
    store_row(data<float>(args,4),base+1024,3072);
    // Count is exactly four bytes. Its UB source starts on a
    // 32-byte boundary and remains live until the Plan acquire.
    pto_copy_ubuf_to_gm_align_v2(reinterpret_cast<__gm__ uint8_t*>(data<uint32_t>(args,5)),
        reinterpret_cast<__ubuf__ uint8_t*>(prefix.data()),0,1,4,0,0,0);
    if constexpr (!Queued) { PtoSetWaitFlag<PIPE_MTE3,PIPE_S>(); dsb(DSB_DDR); }
}
#endif
}
