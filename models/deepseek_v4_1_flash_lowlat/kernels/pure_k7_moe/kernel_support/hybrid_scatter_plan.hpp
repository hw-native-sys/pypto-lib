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

// A single MTE2 transfer supplies all jobs and the later W2 restore.
// The route producer has already assigned every expert's padded row.
constexpr int DirectMasksUb = 195 * 1024;
static_assert(DirectMasksUb + 512 <= grouped_w13::Reduced);

__aicore__ inline void stage_commands(__gm__ int64_t* args) {
    Masks commands;
    TASSIGN(commands, DirectMasksUb);
    PlanGm<int32_t,64> source(ptr_of<int32_t>(args,RouteMask));
    TLOAD(commands, source);
    PtoSetWaitFlag<PIPE_MTE2,PIPE_S>();
}
#endif
