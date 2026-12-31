// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#if defined(__DAV_VEC__)
namespace hybrid_front {
constexpr int Parts=6, TokensPerLane=4, Rows=Parts*TokensPerLane;
constexpr int Groups=Hidden/64, Full=Rows*Hidden/2;
using lowlat::UbRegion;
using Layout = shape::Relay;
// Reuse retains this table from ID staging. Fresh loads it during H0.
constexpr int Tables = 244 * 1024;
constexpr UbRegion Table = UbRegion::from_size(Tables, Parts * 256);
constexpr UbRegion Codes = UbRegion::from_size(72 * 1024, 4096);
constexpr UbRegion Source = UbRegion::from_size(94 * 1024, TokensPerLane * Hidden);
constexpr UbRegion Values = Source.next(Full);
constexpr UbRegion Scales = Values.next(48 * 160);
static_assert(Groups == 80 && Rows == 24 && Full == 61440);
static_assert(lowlat::contract::all_valid_disjoint_ub(Table, Codes, Source, Values, Scales));
static_assert(Scales.end <= TotalUb);
static_assert(Layout::Head.sub(0, 3 * shape::W2Packet).end <= Source.begin);
static_assert(2 * Full + Scales.size() == Layout::Dictionary.size());
template<int Bytes> using Vec=Tile<TileType::Vec,uint8_t,1,Bytes>;
using Lut=Vec<Parts*256>;
using Raw=Vec<TokensPerLane*Hidden>;
using Out=Vec<Full>;
using SrcCodes=Vec<4096>;
using DstCodes=Vec<48*160>;

// Local NZ contains K64 blocks of 24 rows, eight 32-byte blocks per VF register.
__tf__ __aicore__ inline void encode(Out::TileDType __out__ x_arg,Raw::TileDType __in__ payload_arg,
                                       Lut::TileDType __in__ tables_arg) {
    auto* x=reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(x_arg));
    auto* fp8=reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(payload_arg));
    auto* lut=reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(tables_arg));
    __VEC_SCOPE__ {
        const auto all=pset_b8(PAT_ALL);
#pragma clang loop unroll(disable)
        for(uint16_t t=0;t<TokensPerLane;++t) {
#pragma clang loop unroll(disable)
            for(uint16_t k=0;k<10;++k) {
                RegTensor<uint8_t> a,b,even,odd;
                vlds(a,fp8,t*Hidden+k*512,NORM);
                vlds(b,fp8,t*Hidden+k*512+256,NORM);
                vdintlv(even,odd,a,b);
#pragma clang loop unroll(disable)
                for(uint16_t c=0;c<Parts;++c) {
                    RegTensor<uint8_t> table,lo,hi,out;
                    vlds(table,lut,c*256,NORM);
                    vselr(lo,table,even); vselr(hi,table,odd);
                    vshls(hi,hi,static_cast<uint16_t>(4),all,MODE_ZEROING);
                    vor(out,lo,hi,all,MODE_ZEROING);
                    auto* tile=x+k*8*Rows*32+(t*Parts+c)*32;
                    vsstb(out,tile,static_cast<uint32_t>(Rows<<16),all,POST_UPDATE);
                }
            }
        }
    }
}

// Direct H0 stores [8,160] row-major scales. Standalone pair exchange
// stores [80,16,2]. V0 expands both to the same three M16 MX blocks.
__tf__ __aicore__ inline void scale(DstCodes::TileDType __out__ dst_arg,
                                    SrcCodes::TileDType __in__ src_arg, bool row_major) {
    auto* dst=reinterpret_cast<__ubuf__ uint16_t*>(__cce_get_tile_ptr(dst_arg));
    auto* src=reinterpret_cast<__ubuf__ uint16_t*>(__cce_get_tile_ptr(src_arg));
    __VEC_SCOPE__ {
        uint32_t n=80, count=160;
        const auto live=CreatePredicate<uint16_t>(n), bytes=CreatePredicate<uint8_t>(count);
        RegTensor<uint16_t> id,at,to;
        vci((RegTensor<int16_t>&)id,0,INC_ORDER);
        vmuls(at,id,static_cast<uint16_t>(row_major ? 1 : 16),live,MODE_ZEROING);
        vshls(to,id,static_cast<uint16_t>(4),live,MODE_ZEROING);
        RegTensor<uint8_t> neutral;
        vdup(neutral,static_cast<uint8_t>(127),bytes,MODE_ZEROING);
#pragma clang loop unroll(disable)
        for(uint16_t t=0;t<8;++t) {
            RegTensor<uint16_t> pair;
            vgather2(pair,src+t*(row_major ? Groups : 1),at,live);
            MaskReg zero;
            vcmps_eq(zero,(RegTensor<int8_t>&)pair,static_cast<int8_t>(0),bytes);
#pragma clang loop unroll(disable)
            for(uint16_t c=0;c<Parts;++c) {
                RegTensor<uint8_t> out;
                vadds(out,(RegTensor<uint8_t>&)pair,static_cast<uint8_t>(3*c-8),bytes,MODE_ZEROING);
                vsel(out,neutral,out,zero);
                const unsigned row=t*Parts+c;
                vscatter((RegTensor<uint16_t>&)out,dst+(row/16)*80*16+row%16,to,live);
            }
        }
    }
}

__aicore__ inline void load_lut(__gm__ uint8_t* base) {
    Lut lut;
    TASSIGN(lut, Tables);
    GlobalTensor<uint8_t, Shape<1,1,1,1,1536>, pto::Stride<1536,1536,1536,1536,1>> table(base + moe_workspace::Lut);
    TLOAD(lut, table);
}

// H0 stripe exit. V1 releases its low UB to the route side before
// starting its four-row local expansion. V0 releases it on NormDone.
__aicore__ inline void expand_stripe(__gm__ uint8_t* base, unsigned v) {
#ifndef DSPARK_RESIDENT_GROUP
    load_lut(base);
#endif
    if (v & 1) PtoSetWaitFlag<PIPE_V, PIPE_MTE2>();
}

__aicore__ inline void prepare(__gm__ int64_t* args, bool secondary, bool row_major) {
    constexpr auto hint=static_cast<uint8_t>(TLoadL2Hint::NormalFirstVictim);
    auto* fp8 = ptr_of<uint8_t>(args, grouped_w13::InputFp8) + (secondary ? TokensPerLane * Hidden : 0);
    // V0 acquires NormDone on MTE3, V1 on MTE2.
    if (!secondary) PtoSetWaitFlag<PIPE_MTE3, PIPE_MTE2>();
    pto_copy_gm_to_ubuf_align_v2(reinterpret_cast<__ubuf__ uint8_t*>(Source.begin), fp8,
                                0, 1, TokensPerLane * Hidden, 0, 0, false, hint, 0, 0);
    if (!secondary)
        pto_copy_gm_to_ubuf_align_v2(reinterpret_cast<__ubuf__ uint8_t*>(Codes.begin),
            ptr_of<uint8_t>(args, grouped_w13::InputScale), 0, 1, row_major ? 1280 : 2560,
            0, 0, false, hint, 0, 0);
    DeviceProtocol{}.dictionary_input();
}

__aicore__ inline void insert(bool secondary, bool row_major) {
    Lut lut; TASSIGN(lut, Tables);
    Raw src; TASSIGN(src, Source.begin);
    Out out; TASSIGN(out, Values.begin);
    SrcCodes codes; TASSIGN(codes, Codes.begin);
    DstCodes sc; TASSIGN(sc, Scales.begin);
    // Each K64 block gets 24 rows from V0 and the other 24 from V1.
    // The MTE1 lease covers the FFN last read, even on a rejected Plan.
    DeviceProtocol{}.dictionary(secondary, [&]() __aicore__ {
        encode(out.data(), src.data(), lut.data());
        if (!secondary) scale(sc.data(), codes.data(), row_major);
    }, [=]() __aicore__ {
        const auto first = Layout::Dictionary.begin + (secondary ? Rows * 32 : 0);
        copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ uint8_t*>(first),
            reinterpret_cast<__ubuf__ uint8_t*>(Values.begin), 0, Groups, Rows, 0, Rows);
        if (!secondary) {
            copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ uint8_t*>(Layout::Dictionary.begin + Full * 2),
                reinterpret_cast<__ubuf__ uint8_t*>(Scales.begin), 0, 1, Scales.size() / 32, 0, 0);
        }
    });
}
}
#endif
