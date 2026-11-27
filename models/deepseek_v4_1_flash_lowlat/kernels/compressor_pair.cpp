// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include "bf16_proj_pipeline.hpp"

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
#ifdef __DAV_CUBE__
    auto* x = data<bfloat16_t>(args, 0);
    auto* weight = data<bfloat16_t>(args, 1);
    auto* gate = data<bfloat16_t>(args, 2);
    auto* out = data<float>(args, 3);
    auto* gate_out = data<float>(args, 4);
    const int k = args[5], n = args[6];
    for (int part = get_block_idx(args); part < n / NTile; part += get_block_num(args)) {
        const int col = part * NTile;
        project_tile<true>(x, weight + col, out + col, gate + col, gate_out + col, k, n);
    }
#endif
}
