// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

#include <cstddef>

namespace lowlat::moe::route_plan {

inline constexpr int ControlArg = 28;
inline constexpr int Slots = 48;
inline constexpr int Routes = 8;
inline constexpr int Components = 6;
inline constexpr int HeadSlots = 32;
inline constexpr int FrontRows = Slots * 16;
inline constexpr int TokenRows = Routes * Components;
inline constexpr int SignalWords = 16;
inline constexpr int Epoch = 0, HeadReady = 1, TailReady = 2, PanelBase = 3;
inline constexpr int RouteBase = PanelBase + 3 * Slots;
inline constexpr std::size_t ControlBytes = (RouteBase + Slots * Routes) * 64;
inline constexpr int GroupSlots = 6;
inline constexpr int GroupCount = (Slots + GroupSlots - 1) / GroupSlots;
inline constexpr int GroupBase = RouteBase + Slots * Routes;
inline constexpr int MetaBase = GroupBase + GroupCount;
inline constexpr std::size_t GroupControlBytes = (MetaBase + Slots) * 64;

#ifdef __CCE_AICORE__
#define MOE_ROUTE_INLINE __aicore__ inline
#else
#define MOE_ROUTE_INLINE constexpr
#endif
MOE_ROUTE_INLINE int panel(int expert, int index) { return PanelBase + 3 * expert + index; }
MOE_ROUTE_INLINE int route(int expert, int row) { return RouteBase + Routes * expert + row; }
MOE_ROUTE_INLINE int group_end(int first, int count)
{
    return first + GroupSlots < count ? first + GroupSlots : count;
}
MOE_ROUTE_INLINE bool paired_panels(int count, int owner)
{
    return count >= 22 && count <= 25 && owner < 2*count - HeadSlots;
}
MOE_ROUTE_INLINE bool small_union(int count) { return count >= 17 && count <= HeadSlots; }
MOE_ROUTE_INLINE int head_count(int count)
{
    if (small_union(count)) return (count + 1) / 2;
    return count < HeadSlots ? count : HeadSlots;
}
MOE_ROUTE_INLINE int coordinator(int count) { return small_union(count) ? 0 : HeadSlots - 1; }
MOE_ROUTE_INLINE int physical_rows(int routes) { return ((routes * Components + 15) / 16) * 16; }
// Valid slots have at least one route. Use the shortest contiguous
// window in the immutable, token-major input. A window may include
// unselected rows, which the epilogue never reads.
MOE_ROUTE_INLINE unsigned front_window(unsigned mask)
{
    mask &= 255;
    if (!mask) return 0;
    const int first = __builtin_ctz(mask | 256u) * Components;
    const int last = (32 - __builtin_clz(mask | 1u)) * Components;
    const int rows = ((last - first + 15) / 16) * 16;
    const int limit = TokenRows - rows;
    return ((first < limit ? first : limit) << 8) | rows;
}

MOE_ROUTE_INLINE int compact_worker_small(int count, int first, int owner, int role)
{
    if (count >= 26) {
        // Whole N288 jobs. Head owners and idle owners come before
        // tail owners on both vector lanes.
        const int order = owner < first ? owner :
            owner >= count ? owner - (count - first) : owner + (HeadSlots - count);
        return 2 * order + role - 1;
    }
    if (role == 2) return owner;
    // On narrow schedules the wide N192 head panels form the start of
    // the final AIC group. Any head routes beyond AIV1 go there first.
    return HeadSlots + (count <= 21 ? (owner + count) & (HeadSlots - 1) : owner);
}
MOE_ROUTE_INLINE int route_count(unsigned mask)
{
    mask &= 255;
    mask -= (mask >> 1) & 0x55;
    mask = (mask & 0x33) + ((mask >> 2) & 0x33);
    return (mask + (mask >> 4)) & 15;
}
// N96 pairs and single N192 jobs use all owners for the smaller unions.
MOE_ROUTE_INLINE int w13_job(int owner, int count, int wave, bool narrow) {
    const int jobs = 2*count;
    if (!narrow) {
        if (count > 21 && count <= 28) {
            const int paired = jobs-32;
            if (wave > 1) return -1;
            if (owner < paired) return 2*owner + (wave == 0 ? 1 : 0);
            return wave == 0 ? 2*paired + (owner-paired) : -1;
        }
        const int job = owner + 32*wave;
        return job < jobs ? job : -1;
    }
    const int pairs = jobs-32;
    if (wave == 1) return owner < pairs ? 2*(owner+pairs) : -1;
    if (wave > 1) return -1;
    if (owner < pairs) return 2*owner;
    const int small_singles = count-2*pairs;
    const int single = owner-pairs;
    if (single < small_singles) return 2*(2*pairs+single);
    return 2*(single-small_singles)+1;
}

#undef MOE_ROUTE_INLINE

} // namespace lowlat::moe::route_plan
