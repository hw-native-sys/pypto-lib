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
    auto* query = phase2_data<float>(args, 0);
    auto* cos = phase2_data<float>(args, 1);
    auto* sin = phase2_data<float>(args, 2);
    auto* packed = phase2_data<uint8_t>(args, 3);
    auto* scales = phase2_data<uint8_t>(args, 4);
    int row = get_block_idx(args);
    for (int head = 0; head < 32; ++head) {
        int item = row * 32 + head;
        encode_fp4<128, 32, true>(query + item * 128, cos + row * 32, sin + row * 32,
                                  packed + item * 64, 2, false, scales + item * 4);
    }
    flush_row(packed + row * 2048, 2048);
    flush_row(scales + row * 128, 128);
#endif
}
