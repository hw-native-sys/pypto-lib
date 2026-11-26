// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include "mxfp8_projection_m16.hpp"

using namespace dsv41;

#ifdef __DAV_CUBE__
template <int NT, typename T>
__aicore__ inline void run(__gm__ int64_t* args)
{
    int k = args[5];
    int n = args[6];
    int batches = args[7];
    int start = args[10], width = args[11];
    auto* a = data<F>(args, 0);
    auto* as = data<S>(args, 1);
    auto* b = data<F>(args, 2);
    auto* bs = data<S>(args, 3);
    auto* output = data<T>(args, 4);
    for (int task = get_block_idx(args); task < batches * (width / NT); task += get_block_num(args)) {
        int batch = task / (width / NT);
        int col = task % (width / NT) * NT;
        project_fp8<NT>(a + batch * M * k, as + batch * M * (k / Group), b + batch * k * n,
                        bs + batch * (k / Group) * n, output + batch * M * width + col, k, n, start + col, width);
    }
}
#endif

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
#ifdef __DAV_CUBE__
    if (args[8]) {
        if (args[9] == 160) run<160, float>(args);
        else if (args[9] == 128) run<128, float>(args);
        else run<64, float>(args);
    } else {
        if (args[9] == 128) run<128, bfloat16_t>(args);
        else run<64, bfloat16_t>(args);
    }
#endif
}
