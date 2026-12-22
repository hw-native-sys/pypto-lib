// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Six disjoint L1 / L0C stages. Events 0..5 release input storage,
// 6..11 protect results and 12 hands off the shared initialization.
#define DOWN_DEPTH 6
#define ROUTED_READ_HINT 5

#define MX_UPWARD
#define WEIGHT_HIDDEN

// A single mixed kernel does the routed FFN and adds the shared down
// projection. Synchronize the 32 AIC lanes only for the dependence of W2
// on the complete hidden tile. Shared work and W2 expansion can run early.

#define W13_GROUP 4

#include "w13.hpp"
#include "w2.hpp"
extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
    using namespace fast;
    int worker = get_block_idx(args);
    auto ids = arg<int32_t>(args, 6);
#ifdef BOUND_LAYER_VIEWS
    // All siblings have observed the slot scan on FFTS 15.
    // The count is a one-use scalar. Read it without allocating a
    // private cache line. The list has multiple later consumers.
    const int used = int(ld_dev(arg<uint32_t>(args, 7), 0));
#else
    int used = fresh_count(arg<int32_t>(args, 7));
    invalidate_list(ids, used);
#endif
    int jobs = (4 * used + (used + 1) / 2 + 31 - worker) / 32;
    auto old = get_ctrl();
    auto y = arg(args, 13), sy = arg(args, 14);
#ifdef __DAV_CUBE__
    set_ctrl(sbitset0(old, 51));
    up::project<true>(arg(args, 0), arg(args, 1), arg(args, 3), worker, jobs, ids, used
#ifdef W13_EARLY_SCALES
                      ,
                      up::prefix_owner(worker, args[5 - 3 * FrameSlots] == 128)
#endif
#ifdef W2_STAGE_SHARED
                          ,
                      args
#endif
    );
    // Routed W2 activations and their input scales alias W13's third L1 page.
    // Finish its MTE1 reads before loading those inputs.
    pipe_barrier(PIPE_ALL);
#ifdef STACK_OPEN_SHARED
    // The last W13 MAD has consumed both siblings' L1 packets. Reuse
    // the pages for the shared projection during the last activation.
    // W2's shared FIX still follows both acknowledgements so signal
    // 12 cannot be reused until both siblings have consumed it.
    if (!jobs) {
        down::read_shared(arg(args, 9), arg(args, 10), arg(args, 11), arg(args, 12), worker);
        down::prime_scales(arg(args, 5), worker, used, ids, jobs);
    }
    down::start_shared(used);
    // Only FIX publishes the activation barrier and reuses tag 12.
    // Let MTE2 prepare the previously released prefix while FIX waits.
    if (jobs)
        recv2<PIPE_FIX>(13);
#endif
#ifdef STACK_DETAIL_CLOCKS
    inner_clock<17, 11>(args, worker);
#endif
    ffts_cross_core_sync(PIPE_FIX, (12u << 8) | 1u);
#ifdef W2_STAGE_SHARED
    down::publish_shared();
#else
    down::shared(arg(args, 9), arg(args, 10), arg(args, 11), arg(args, 12), worker, used);
#endif
#ifdef W2_WAVE_RELEASE
    if (used >= 15)
        wait_flag_dev(PIPE_MTE2, 13);
    else
        wait_flag_dev(PIPE_MTE2, 12);
#else
    if (used >= 15)
        wait_flag_dev(PIPE_S, 13);
    else
        wait_flag_dev(PIPE_S, 12);
#endif
#ifdef STACK_DETAIL_CLOCKS
    inner_clock<17, 14>(args, worker);
#endif
    down::project<true, true>(y, sy, arg(args, 4), arg(args, 5), worker, used, ids);
#else
    set_ctrl(sbitset1(old, 60));
    int lane = get_sub_block_id(args);
    up::present<true>(arg(args, 2), nullptr, y, sy, worker, lane, jobs, ids, nullptr, used,
                      (bytes)arg<float>(args, 8)
#ifdef PREFETCH_W2_AT_TAIL
                          ,
                      arg(args, 4)
#endif
#ifdef W13_HEAD_START
                          ,
                      up::prefix_owner(worker, args[5 - 3 * FrameSlots] == 128)
#endif
    );
#ifdef STACK_OPEN_SHARED
    if (!jobs)
        pipe_barrier(PIPE_ALL);
#else
    pipe_barrier(PIPE_ALL);
#endif
    down::finish<true, true>(arg(args, 4), (bytes)arg<float>(args, 8), nullptr,
                             (bytes)arg<bfloat16_t>(args, 15), worker, lane, used, ids
#ifdef STACK_LOCAL_FOLD
                             ,
                             args + FrameSlots
#endif
    );
#endif
    pipe_barrier(PIPE_ALL);
    set_ctrl(old);
}
