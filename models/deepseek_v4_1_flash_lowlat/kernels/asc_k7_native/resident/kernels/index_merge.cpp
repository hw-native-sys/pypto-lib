// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include "resident_kernel_entry.hpp"
#include "index_merge_common.hpp"

DSV41_KERNEL_ENTRY(__gm__ int64_t* args)
{
#ifdef __DAV_VEC__
    auto* candidates = phase2_data<int32_t>(args, 0);
    auto* request = phase2_data<int32_t>(args, 1);
    auto* pages = phase2_data<int32_t>(args, 2);
    auto* out = phase2_data<int32_t>(args, 3);
    const int row = get_block_idx(args);
    if (args[5] == 512) {
        merge<512>(candidates, request, pages, out, args[4], args[6], args[7], args[8], args[9], args[10], args[11], row);
    } else {
        merge<2048>(candidates, request, pages, out, args[4], args[6], args[7], args[8], args[9], args[10], args[11], row);
    }
#endif
}
