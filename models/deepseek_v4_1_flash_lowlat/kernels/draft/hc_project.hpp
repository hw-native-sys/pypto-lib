// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

#ifdef __DAV_CUBE__
namespace draft_group {
// Share the two FP32 HC projections across attention and MoE. Four
// preloaded panels precede a streaming pair. The first reuse of banks
// 0 and 1 follows their final MTE1 reads, with no mid-slice drain.
__aicore__ __attribute__((noinline, minsize)) void hc_project(__gm__ float* input, __gm__ float* weight,
                                                    __gm__ float* output, int split, int active) {
    HcAcc acc(active);
    TASSIGN(acc, 0);
    const auto saved = get_ctrl();
    set_ctrl(sbitset1(sbitset1(saved, 46), 47));
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    auto load = [&](int kb) __aicore__ {
        const int bank = kb & 1, col = split * 5120 + kb * 512;
        const auto event = static_cast<event_t>(bank);
        NZMat<float, 16, 512> a(active);
        TASSIGN(a, bank * HC_INPUT_BYTES);
        wait_flag(PIPE_MTE1, PIPE_MTE2, event);
        load_rows<float, 512, 20480>(a, input + col, active);
        if (kb >= 4) {
            NZMat<float, 32, 512> w(24);
            TASSIGN(w, HC_WEIGHT_BASE + bank * HC_WEIGHT_BYTES);
            ND<float, 24, 512, 20480> src(weight + col);
            TLOAD<TLoadL2Hint::NotAllocKeep>(w, src);
        }
        set_flag(PIPE_MTE2, PIPE_MTE1, event);
    };
    load(0);
#pragma clang loop unroll(disable)
    for (int kb = 0; kb < 10; ++kb) {
        if (kb < 9) load(kb + 1);
        const int bank = kb & 1;
        const auto event = static_cast<event_t>(bank);
        NZMat<float, 16, 512> a(active);
        Transposed<float, 512, 32> w(24);
        TASSIGN(a, bank * HC_INPUT_BYTES);
        TASSIGN(w, HC_WEIGHT_BASE + (kb < 4 ? kb : bank) * HC_WEIGHT_BYTES);
        wait_flag(PIPE_MTE2, PIPE_MTE1, event);
        dot_step<float, 512, 256>(a, w, acc, active, 0, kb == 0, 0);
        dot_step<float, 512, 256>(a, w, acc, active, 256, false, 1);
        set_flag(PIPE_MTE1, PIPE_MTE2, event);
    }
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_ctrl(saved);
    PtoSetWaitFlag<PIPE_M, PIPE_FIX>();
    ND<float, 16, 24, 32> dst(output + split * 512);
    TSTORE(dst, acc);
}
} // namespace draft_group
#endif
