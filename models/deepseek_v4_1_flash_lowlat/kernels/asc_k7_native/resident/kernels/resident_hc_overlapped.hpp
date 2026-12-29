// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once

#include "../resident_target_geometry.hpp"

#include <cstdint>
#include "intrinsic.h"

#pragma once

#include <cstdint>
#include "intrinsic.h"

namespace resident::hc_overlap {

constexpr int ProjectionGroups = 32;
constexpr int FactorGroups = ::resident::TargetRows;
constexpr int CreditsPerEpoch = ProjectionGroups + FactorGroups;
constexpr int ProjectionDone = 8;
constexpr int SecondVectorEventOffset = 16;

#ifdef __DAV_VEC__
__aicore__ inline bool await(uint64_t address, uint32_t expected)
{
    auto* counter = reinterpret_cast<__gm__ uint32_t*>(address);
    const auto deadline = get_sys_cnt() + 100000000ULL;
    while (get_sys_cnt() < deadline) {
        if (static_cast<uint32_t>(__builtin_cce_ld_dev(counter, 0)) >= expected) return true;
    }
    return false;
}

__aicore__ inline void release(uint64_t address)
{
    __builtin_cce_st_dev(UINT32_C(1), reinterpret_cast<__gm__ uint32_t*>(address + 8), 0);
}
#endif

// Called on spare lanes while the other vector lane performs the producing MK's work.
template <typename Project, typename Finish>
__aicore__ inline void compute(uint64_t notice, uint32_t epoch, int block, int role,
                               Project project, Finish finish)
{
    if (block >= ProjectionGroups) return;
#ifdef __DAV_CUBE__
    project();
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    set_intra_block(PIPE_S, ProjectionDone + SecondVectorEventOffset);
#elif defined(__DAV_VEC__)
    if (role != 2) return;
    wait_intra_block(PIPE_S, ProjectionDone);
    release(notice);
    if (block < FactorGroups && await(notice, (epoch - 1) * CreditsPerEpoch + ProjectionGroups)) {
        finish();
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
        dsb(DSB_DDR);
        release(notice);
    }
#endif
}

}  // namespace resident::hc_overlap
