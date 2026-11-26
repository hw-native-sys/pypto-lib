// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include "phase2_codec.hpp"

using namespace dsv41;

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
#ifdef __DAV_VEC__
    int row = get_block_idx(args);
    auto* logical = phase2_data<int32_t>(args, 0) + row * 512;
    auto* request = phase2_data<int32_t>(args, 1);
    auto* pages = phase2_data<int32_t>(args, 2);
    auto* physical = phase2_data<int32_t>(args, 3) + row * 512;
    for (int i = 0; i < 512; ++i) {
        physical[i] = physical_key(logical[i], request[0], args[7], row, args[4], pages, args[5], args[6]);
    }
    flush_row(physical, 512 * sizeof(int));
#endif
}
