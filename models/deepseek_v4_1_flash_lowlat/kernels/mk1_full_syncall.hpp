// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once

#include "mk1_front_syncall.hpp"
#include "mk1_back_syncall.hpp"
#include "mk1_stage_attend.hpp"

namespace mk1 {
constexpr int FullInputs = 45;

__aicore__ inline void full(const int64_t* input, int block, bool prenorm_ready = false)
{
    const int64_t front_args[] = {input[0], input[1], input[2], input[3], input[4], input[5], input[6], input[7], input[8], input[9], input[10], input[11], input[12], input[13], input[14], input[15], input[16], input[17], input[18], input[19], input[20], input[21], input[22], input[23], input[24], input[25]};
    front(front_args, block, false, prenorm_ready);
    join();

    const auto* window = reinterpret_cast<__gm__ Tensor*>(input[24]);
    const auto* compressed = reinterpret_cast<__gm__ Tensor*>(input[43]);
    dcci(window, SINGLE_CACHE_LINE);
    dcci(compressed, SINGLE_CACHE_LINE);
    const int window_rows = window->shapes[window->ndims - 2];
    const int compressed_rows = compressed->shapes[compressed->ndims - 2];
    const int64_t attention[] = {input[19], input[24], input[40], input[41], input[42], input[43], input[44], input[26], input[27], input[28], input[29], input[21], input[22],
        Rows, Heads, 16, window_rows, compressed_rows};
    mk1_stage_attend::run({attention, block, Clusters});
    const int64_t back_args[] = {input[26], input[27], input[28], input[29], input[30], input[21], input[22], input[3], input[31], input[32], input[33], input[34], input[35], input[36], input[37], input[38], input[39]};
    // The overflow triplets can start O-B when their shorter Attend wave retires.
    const bool weights_ready = block >= Clusters - 2;
#ifdef __DAV_CUBE__
    if (weights_ready) preload_output_weights(back_args, block);
#endif
    join();
    back(back_args, block, mk1_stage_attend::PartialHeads, weights_ready);
}
}
