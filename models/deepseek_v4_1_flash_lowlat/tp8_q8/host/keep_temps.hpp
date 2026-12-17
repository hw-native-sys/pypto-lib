// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
// The layer descriptors keep raw HBG tensor addresses for all eight
// sequential steps. The fallback allocator must retain every tensor.
#include "host_build_graph/host/heap_planner.h"
#include <cstdlib>
using Options = simpler::hbg::HeapPlanOptions;
using Stats = simpler::hbg::HeapPlanStats;
static uint64_t retained_bytes = 0;
extern "C" bool normal_heap(OrchestratorState &, int32_t, const Options &,
                            Stats *) __asm__("__real_" HEAP_PLANNER_NAME);
extern "C" bool observed_heap(OrchestratorState &, int32_t, const Options &,
                              Stats *) __asm__("__wrap_" HEAP_PLANNER_NAME);
extern "C" bool observed_heap(OrchestratorState &state, int32_t total, const Options &flags, Stats *out) {
    Options keep = flags;
    keep.max_host_bytes = 1;
    Stats fallback{};
    if (!normal_heap(state, total, keep, &fallback))
        return false;
    if (fallback.planned_heap_bytes != fallback.raw_heap_bytes || fallback.reused_buffer_count)
        return false;
    retained_bytes = fallback.raw_heap_bytes;
    std::fprintf(stderr, "Observed heap tasks=%d retained=%llu\n", int(total),
                 (unsigned long long)fallback.raw_heap_bytes);
    if (out)
        *out = fallback;
    return true;
}
