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
#if defined(__DAV_VEC__)
namespace hybrid_front {
// Retain each H0 owner's column range through the six LUTs. The
// standalone packet uses 640 columns, direct HC uses 512 or 768.
constexpr int Columns=640, Groups=Columns/32, Parts=6;
#ifdef K7_RESIDENT_GROUP
constexpr int Tables = 244 * 1024;
#else
constexpr int Tables = 64 * 1024;
#endif
constexpr int Values = 64 * 1024 + Parts * 256, Codes = Values + Parts * 768 / 2;
template<int Bytes> using Vec=Tile<TileType::Vec,uint8_t,1,Bytes>;
using Lut=Vec<Parts*256>;
constexpr int Pitch = 768 / 2;
using X4=Vec<Parts*Pitch>;
using SX4=Vec<Parts*32>;

__tf__ __aicore__ inline void encode(X4::TileDType __out__ x_arg, SX4::TileDType __out__ sx_arg,
    Vec<768>::TileDType __in__ payload_arg, Vec<256>::TileDType __in__ scales_arg,
    Lut::TileDType __in__ tables_arg, uint16_t columns) {
    auto* x=reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(x_arg));
    auto* sx=reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(sx_arg));
    auto* fp8=reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(payload_arg));
    auto* scales=reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(scales_arg));
    auto* lut=reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(tables_arg));
    __VEC_SCOPE__ {
        const auto all=pset_b8(PAT_ALL);
        uint32_t tail=(columns-512)/2, groups=columns/32;
        const auto last=CreatePredicate<uint8_t>(tail), valid=CreatePredicate<uint8_t>(groups);
        RegTensor<uint8_t> p,q,r,even,odd,even_tail,odd_tail,orig,neutral;
        MaskReg zero;
        // All callers reserve 768 bytes. The tail mask selects 0, 64
        // or 128 additional packed values after the first full vector.
        mem_bar(VST_VLD);
        vlds(p,fp8,0,NORM);
        vlds(q,fp8,256,NORM);
        vlds(r,fp8,512,NORM);
        vdintlv(even,odd,p,q);
        vdintlv(even_tail,odd_tail,r,r);
        vlds(orig,scales,0,NORM);
        vdup(neutral,static_cast<uint8_t>(127),all,MODE_ZEROING);
        vcmps_eq(zero,(RegTensor<int8_t>&)orig,static_cast<int8_t>(0),all);
#pragma clang loop unroll(disable)
        for (uint16_t c=0;c<Parts;++c) {
            RegTensor<uint8_t> table,lo,hi,out,s;
            vlds(table,lut,c*256,NORM);
            vselr(lo,table,even);
            vselr(hi,table,odd);
            vshls(hi,hi,static_cast<uint16_t>(4),all,MODE_ZEROING);
            vor(out,lo,hi,all,MODE_ZEROING);
            vsts(out,x,c*Pitch,NORM_B8,all);
            vselr(lo,table,even_tail);
            vselr(hi,table,odd_tail);
            vshls(hi,hi,static_cast<uint16_t>(4),all,MODE_ZEROING);
            vor(out,lo,hi,all,MODE_ZEROING);
            vsts(out,x,c*Pitch+256,NORM_B8,last);
            vadds(s,orig,static_cast<uint8_t>(3*c-8),all,MODE_ZEROING);
            vsel(s,neutral,s,zero);
            vsts(s,sx,c*32,NORM_B8,valid);
        }
    }
}

__aicore__ __attribute__((always_inline)) inline void prepare(__gm__ int64_t* args,int lane,
    const dsv41_k7::runtime::TargetTrace& trace,bool lend_ub) {
    const int token=lane%8, stripe=lane/8;
    if (!trace.h0_payload || !trace.h0_scales) trap();
    Vec<768> payload; TASSIGN(payload,trace.h0_payload);
    Vec<256> scales; TASSIGN(scales,trace.h0_scales);
    Lut lut; TASSIGN(lut,Tables);
    X4 x; TASSIGN(x,Values);
    SX4 s; TASSIGN(s,Codes);
#ifndef K7_RESIDENT_GROUP
    using GM=GlobalTensor<uint8_t,Shape<1,1,1,1,1536>,pto::Stride<1536,1536,1536,1536,1>,Layout::ND>;
    GM table(ptr_of<uint8_t>(args,grouped_w13::Lut));
    TLOAD(lut,table);
#endif
    set_flag(PIPE_MTE2,PIPE_V,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k0));
    wait_flag(PIPE_MTE2,PIPE_V,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k0));
    encode(x.data(),s.data(),payload.data(),scales.data(),lut.data(),Columns);
    auto* xp=ptr_of<uint8_t>(args,grouped_w13::X4)+token*Parts*2560+stripe*320;
    auto* sp=ptr_of<uint8_t>(args,grouped_w13::XScale)+token*Parts*160+stripe*20;
    set_flag(PIPE_V,PIPE_MTE3,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k0));
    wait_flag(PIPE_V,PIPE_MTE3,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k0));
    pto_copy_ubuf_to_gm_align_v2(xp,reinterpret_cast<__ubuf__ uint8_t*>(x.data()),0,Parts,320,0,2560,Pitch);
    pto_copy_ubuf_to_gm_align_v2(sp,reinterpret_cast<__ubuf__ uint8_t*>(s.data()),0,Parts,20,0,160,32);
    if (lend_ub) PtoSetWaitFlag<PIPE_MTE3,PIPE_S>();
}
// Direct HC leaves the FP8 tile and its exponent pairs in UB. Issue
// the six GM planes without rereading Shared's activations or waiting
// for another owner. The existing H0 norm vote publishes both views.
__aicore__ inline void expand_stripe(__gm__ uint8_t* base, unsigned v) {
    const int row = v / 8, col = (v % 8 * 5 / 2) * 256;
    const int columns = (2 + (v & 1)) * 256;
    Vec<768> payload;
    Vec<256> scales;
    Lut lut;
    X4 x;
    SX4 s;
    TASSIGN(payload, 55296);
    TASSIGN(scales, 57344);
    TASSIGN(lut, Tables);
    TASSIGN(x, Values);
    TASSIGN(s, Codes);
#ifndef K7_RESIDENT_GROUP
    using GM = GlobalTensor<uint8_t,Shape<1,1,1,1,1536>,pto::Stride<1536,1536,1536,1536,1>>;
    GM table(base + k7_moe::Lut);
    TLOAD(lut, table);
    PtoSetWaitFlag<PIPE_MTE2,PIPE_V>();
#endif
    encode(x.data(), s.data(), payload.data(), scales.data(), lut.data(), columns);
    auto xp = base + k7_moe::X4 + row * Parts * 2560 + col / 2;
    auto sp = base + k7_moe::XScale + row * Parts * 160 + col / 32;
    PtoSetWaitFlag<PIPE_V,PIPE_MTE3>();
    pto_copy_ubuf_to_gm_align_v2(xp, reinterpret_cast<__ubuf__ uint8_t*>(x.data()),
                                 0, Parts, columns / 2, 0, 2560, Pitch);
    pto_copy_ubuf_to_gm_align_v2(sp, reinterpret_cast<__ubuf__ uint8_t*>(s.data()),
                                 0, Parts, columns / 32, 0, 160, 32);
}
} // namespace hybrid_front
#endif
