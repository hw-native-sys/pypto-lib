// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// A host-side adapter for this pinned build of Simpler. Exercise the
// library's own Calendar placer with observed kernel *occupancy* costs.
// No DAG edge, sync requirement, block count, predicate or handoff is
// replaced. Inputs are checked against the entire active task sequence.
#define build_static_calendar original_static_calendar
#include "calendar_plan.h"
#undef build_static_calendar
#include <cstdio>
#include <cstdlib>
#include <fstream>

using namespace simpler::percounter;
namespace {
using Tasks = std::vector<TaskInput>;
using Costs = std::vector<CalendarRowCost>;

bool load_profile(const char *path, const Tasks &tasks, Costs &cost, int &policy) {
    std::ifstream f(path);
    size_t n = 0, seen = 0;
    uint64_t load = 0;
    if (!(f >> n >> policy) || n == 0 || policy != 1)
        return false;
    for (size_t i = 0; i < tasks.size(); ++i) {
        const auto &t = tasks[i];
        if (t.inline_completed)
            continue;
        if (!t.active_mask) {
            cost.push_back({110, 0});
            continue;
        }
        uint32_t mask = 0;
        int blocks = 0;
        uint64_t duration = 0;
        if (!(f >> blocks >> mask >> duration) || blocks != t.block_num || mask != t.active_mask ||
            duration < 1 || duration > 20000000 || t.subtask_count != __builtin_popcount(mask)) {
            std::fprintf(stderr,
                         "profile mismatch at %zu ordinal %zu actual %d mask %u, expected %d mask %u\n", i,
                         seen, t.block_num, t.active_mask, blocks, mask);
            return false;
        }
        ++seen;
        size_t rows = (size_t)blocks * t.subtask_count;
        cost.insert(cost.end(), rows, CalendarRowCost{duration, 0});
        load += duration;
    }
    std::string extra;
    if (seen != n || f >> extra)
        return false;
    std::fprintf(stderr, "profile matched %zu tasks %zu rows, work %llu, policy %d\n", seen, cost.size(),
                 (unsigned long long)load, policy);
    return true;
}
} // namespace

// The upstream definition is a weak inline function referenced from
// runtime_maker.o. Only the isolated shared object gets this strong symbol.
// CALENDAR_ENTRY is read from that object when the adapter is built.
extern "C" bool profile_calendar(const Tasks &, uint32_t, const Costs &, CalendarPlan *,
                                 const CalendarPlacementOptions &) __asm__(CALENDAR_ENTRY);
extern "C" bool profile_calendar(const Tasks &tasks, uint32_t clusters, const Costs &supplied,
                                 CalendarPlan *output, const CalendarPlacementOptions &original) {
    auto file = std::getenv("LAT_DURATION_TABLE");
    if (!file || !*file || !supplied.empty())
        return original_static_calendar(tasks, clusters, supplied, output, original);
    Costs observed;
    int mode = 0;
    if (!load_profile(file, tasks, observed, mode)) {
        // A changed ABI should not make a calibration into an invalid run.
        // The validator requires a successful profile match for every rank.
        std::fprintf(stderr, "profile bypass for %zu tasks\n", tasks.size());
        return original_static_calendar(tasks, clusters, supplied, output, original);
    }
    auto opts = original;
    opts.stable_mix_blocks = true;
    opts.fill_wait_gaps = true;
    return original_static_calendar(tasks, clusters, observed, output, opts);
}
