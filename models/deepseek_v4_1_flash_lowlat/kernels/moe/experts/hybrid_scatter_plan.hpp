// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include "../contracts/local_layout.hpp"

// Immutable packet placement stays in RankSchedule. Each consumer resolves
// its own live row window and private result offset from the compact mask.
__aicore__ inline shape::Job live_job(
    uint32_t mask,const __gm__ shape::Band& source,int& result_base)
{
    if (!mask || mask>255u) trap();
    const int first=(__builtin_ctz(mask)*Components/16)*16;
    const int end=((32-__builtin_clz(mask))*Components+15)/16*16;
    const shape::Job job{source.slot,shape::panel_col(source.part),shape::panel_width(source.part),
                         first,end-first,result_base};
    result_base+=2*job.m*job.width*sizeof(float);
    return job;
}

#if defined(__DAV_VEC__)
template<typename T,int Words>
using PlanTile = Tile<TileType::Vec,T,1,Words>;
template<typename T,int Words>
using PlanGm = GlobalTensor<T,Shape<1,1,1,1,Words>,pto::Stride<Words,Words,Words,Words,1>,Layout::ND>;

using Relay = shape::Relay;
using Commands = PlanTile<uint32_t, shape::Slots>;
constexpr lowlat::UbRegion CommandUb = lowlat::UbRegion::from_size(195 * 1024, sizeof(shape::Plan));
static_assert(CommandUb.end <= grouped_w13::Reduced);

// Keep V1's calendar between the six weight panels and Shared. Its
// first gather may reuse the high activation UB as soon as it arrives.
constexpr auto V1Plan=Relay::Head.next(sizeof(shape::Plan));
static_assert(V1Plan.end+32<=TotalUb && CommandUb.end+32<=grouped_w13::Reduced);
__aicore__ inline uint32_t prepare_job_rows(__gm__ int64_t* args, uint64_t address, bool secondary) {
    const int base = secondary ? V1Plan.begin : CommandUb.begin;
    constexpr int bytes = sizeof(shape::Plan);
    PlanTile<uint32_t,8> count; TASSIGN(count, base + bytes);
    auto* src = reinterpret_cast<__gm__ uint8_t*>(args[shape::PlanArg]);
    constexpr auto hint=static_cast<uint8_t>(TLoadL2Hint::NormalFirstVictim);
    DeviceProtocol{}.receive_plan(secondary, [&]() __aicore__ {
        // U is a scalar allocation, so its transfer must be exactly four bytes.
        auto* dst = reinterpret_cast<__ubuf__ uint8_t*>(base);
        pto_copy_gm_to_ubuf_align_v2<uint8_t>(dst + bytes,
            reinterpret_cast<__gm__ uint8_t*>(address),0,1,sizeof(uint32_t),0,0,false,hint,0,0);
        pto_copy_gm_to_ubuf_align_v2<uint8_t>(dst, src,0,1,bytes,0,0,false,hint,0,0);
    });
    return count.GetValue(0);
}
#endif
