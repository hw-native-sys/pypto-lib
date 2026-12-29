// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include "resident_kernel_entry.hpp"
#include "mxfp8_projection_m16.hpp"

using namespace dsv41;

#ifdef __DAV_CUBE__
template <int NT, typename T, pto::TStoreL2Hint L2Hint = pto::TStoreL2Hint::NormalFirstVictim>
__aicore__ inline void run(__gm__ int64_t* args)
{
    int k = args[5];
    int n = args[6];
    int batches = args[7];
    int start = args[10], width = args[11];
    const int splits = args[12];
    const int steps = k / KTile;
    const int tiles = width / NT;
    auto* a = data<F>(args, 0);
    auto* as = data<S>(args, 1);
    auto* b = data<F>(args, 2);
    auto* bs = data<S>(args, 3);
    auto* output = data<T>(args, 4);
    for (int task = get_block_idx(args); task < splits * batches * tiles; task += get_block_num(args)) {
        const int split = task / (batches * tiles);
        const int batch = task / tiles % batches;
        const int col = task % tiles * NT;
        const int begin = split * steps / splits * KTile;
        const int end = (split + 1) * steps / splits * KTile;
        auto* destination = output + (split * batches + batch) * M * width + col;
        if constexpr (NT == 160) {
            Acc<NT> acc;
            TASSIGN(acc, 0);
            project_fp8_acc(acc, a + batch * M * k, as + batch * M * (k / Group), b + batch * k * n,
                            bs + batch * (k / Group) * n, k, n, start + col, begin, end);
            using Output = GM<T, M, NT>;
            Output target(destination, typename Output::Shape(M, NT), typename Output::Stride(M, width));
            set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
            wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
            TSTORE<L2Hint>(target, acc);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        } else {
            project_fp8<NT, T, 0, ProjectionSlots, ProjectionSlot, L2Hint>(a + batch * M * k, as + batch * M * (k / Group), b + batch * k * n,
                            bs + batch * (k / Group) * n, destination, k, n, start + col, width, begin, end);
        }
    }
}
#endif

DSV41_KERNEL_ENTRY(__gm__ int64_t* args)
{
#ifdef __DAV_CUBE__
    if (args[8]) {
        if (args[9] == 160) run<160, float>(args);
        else if (args[9] == 128) run<128, float>(args);
        else run<64, float>(args);
    } else {
        if (args[9] == 160) run<160, bfloat16_t>(args);
        else if (args[9] == 128) run<128, bfloat16_t>(args);
        else run<64, bfloat16_t>(args);
    }
#endif
}
