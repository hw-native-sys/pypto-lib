/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "prefill_qb.hpp"

namespace qa_prefill {
// The last stripe uses the independent Index-Q weight, scale and output tensors.
struct ReindexQb : QbM144<256, 128, 256, 128, 256, 128> {
    static constexpr int Pitch = 32768, IndexPitch = 4096;
    static constexpr int Columns = offset(Waves - 1), IndexWidth = width(Waves - 1);
    static_assert(Columns * 32 == Pitch && IndexWidth * 32 == IndexPitch);

    struct Stripe {
        bool index;
        int col, pitch;
    };

    static constexpr Stripe describe(int wave) {
        return wave < Waves - 1 ? Stripe{false, offset(wave), Pitch} : Stripe{true, 0, IndexPitch};
    }

    template<int Wave>
    static AICORE inline void project(Weight w, Weight index_w, __gm__ bfloat16_t* q,
                                      __gm__ bfloat16_t* index_q, int col, int index_col, int live) {
        constexpr auto current = describe(Wave);
        constexpr auto next = describe(Wave + 1);
        stripe<Wave, current.pitch>(
            current.index ? index_w : w, current.index ? index_q : q,
            current.index ? index_col : col + current.col, live,
            next.index ? index_w : w, next.index ? index_col : col + next.col);
        if constexpr (Wave + 1 < Waves)
            project<Wave + 1>(w, index_w, q, index_q, col, index_col, live);
    }

    static AICORE inline void run(__gm__ Fp* x, __gm__ Sf* xs, Weight w, Weight index_w,
                                  __gm__ bfloat16_t* q, __gm__ bfloat16_t* index_q, int core, int live) {
        const auto ctrl = get_ctrl();
        set_ctrl(sbitset0(ctrl, pto::MAD_MODE_BIT));
        begin();
        const int col = core * Columns;
        const int index_col = core * IndexWidth;
        A a;
        SA sa;
        load_qb_a<Rows>(x, xs, AS, a, sa);
        for (int i = 0; i < Stages; ++i) {
            load_b<MaxWidth>(w, col, i, 0);
            set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(i));
        }
        project<0>(w, index_w, q, index_q, col, index_col, live);
        end();
        pipe_barrier(PIPE_ALL);
        set_ctrl(ctrl);
    }
};
}  // namespace qa_prefill

extern "C" __aicore__ __attribute__((always_inline)) void kernel_entry(__gm__ int64_t* args) {
    using namespace qa_prefill;
    using TilePlan = ReindexQb;
    auto* x = tensor_data<Fp>(args, 0);
    auto* xs = tensor_data<Sf>(args, 1);
    const Weight w{tensor_data<Fp>(args, 2), tensor_data<Sf>(args, 3)};
    const Weight index_w{tensor_data<Fp>(args, 4), tensor_data<Sf>(args, 5)};
    auto* q = tensor_data<bfloat16_t>(args, 6);
    auto* index_q = tensor_data<bfloat16_t>(args, 7);
    const int active = static_cast<int>(args[8]);
    const int worker = get_block_idx(args);
    const int workers = get_block_num(args);
    constexpr int groups = TilePlan::Pitch / TilePlan::Columns;
    for (int block = worker; block < groups; block += workers) {
        for (int row = 0; row < active; row += TilePlan::Rows) {
            const int live = active - row < TilePlan::Rows ? active - row : TilePlan::Rows;
            TilePlan::run(x + row * QA, xs + row * TilePlan::Groups, w, index_w, q + row * TilePlan::Pitch,
                          index_q + row * TilePlan::IndexPitch, block, live);
        }
    }
}
