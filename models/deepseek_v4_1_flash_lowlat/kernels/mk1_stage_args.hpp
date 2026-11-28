// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once

#include "mxfp8_projection_m16.hpp"

namespace mk1 {
constexpr int Clusters = 32;

struct StageArgs {
    const int64_t* values;
    int block;
    int width;

    __aicore__ inline int64_t operator[](int index) const { return values[index]; }
};

__aicore__ inline int get_block_idx(StageArgs args) { return args.block; }
__aicore__ inline int get_block_num(StageArgs args) { return args.width; }

template <typename T>
__aicore__ inline __gm__ T* data(StageArgs args, int index)
{
    auto* tensor = reinterpret_cast<__gm__ Tensor*>(args[index]);
    dcci(tensor, SINGLE_CACHE_LINE);
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

__aicore__ inline float float_arg(int64_t arg)
{
    union Bits {
        uint32_t raw;
        float value;
    };
    Bits result;
    result.raw = static_cast<uint32_t>(arg);
    return result.value;
}

__aicore__ inline void join()
{
    pto::SYNCALL<pto::SyncCoreType::Mix>();
}

}  // namespace mk1
