// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FIT FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include "mxfp8_projection_m16.hpp"

using namespace dsv41;

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
    auto* a = data<F>(args, 0);
    auto* as = data<S>(args, 1);
    auto* w1 = data<F>(args, 2);
    auto* s1 = data<S>(args, 3);
    auto* w3 = data<F>(args, 4);
    auto* s3 = data<S>(args, 5);
    auto* gate = data<bfloat16_t>(args, 6);
    auto* up = data<bfloat16_t>(args, 7);
    const int k = args[8], n = args[9];
    constexpr int Wide = 2 * KTile;
    const int panels = (n + Wide - 1) / Wide;
    const int workers = get_block_num(args);
    for (int item = get_block_idx(args); item < 2 * panels; item += workers) {
        const int col = item % panels * Wide;
        const bool is_up = item >= panels;
        auto* weight = is_up ? w3 : w1;
        auto* weight_scale = is_up ? s3 : s1;
        auto* out = (is_up ? up : gate) + col;
        if (n - col >= Wide) project_fp8<Wide>(a, as, weight, weight_scale, out, k, n, col, n, 0, k);
        else project_fp8<KTile>(a, as, weight, weight_scale, out, k, n, col, n, 0, k);
    }
}
