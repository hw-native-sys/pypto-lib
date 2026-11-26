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
    auto* latent = phase2_data<uint16_t>(args, 0);
    auto* index_latent = phase2_data<uint16_t>(args, 1);
    auto* cos = phase2_data<float>(args, 2);
    auto* sin = phase2_data<float>(args, 3);
    auto* state = phase2_data<int32_t>(args, 4);
    auto* kv = phase2_data<uint8_t>(args, 5);
    auto* index = phase2_data<uint8_t>(args, 6);
    int rows = args[7];
    int ratio = args[8];
    int base = args[9];
    int active = state[1] < rows ? state[1] : rows;
    for (int row = 0; row < active; ++row) {
        if (ratio == 2 && ((state[0] + row) & 1) == 0) continue;
        auto* key = kv + (base + row) * 320;
        auto* idx = index + (base + row) * 68;
        encode_fp4<512, 16, false>(latent + row * 512, cos + row * 32, sin + row * 32, key, ratio == 1, true);
        encode_fp4<128, 32, true>(index_latent + row * 128, cos + row * 32, sin + row * 32, idx, true, true);
        flush_row(key, 320);
        flush_row(idx, 68);
    }
#endif
}
