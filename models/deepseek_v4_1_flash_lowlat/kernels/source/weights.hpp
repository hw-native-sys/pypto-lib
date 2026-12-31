// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include <cstdint>
#include "tensor.h"
#include "intrinsic.h"

namespace source_bank {
enum Weight {
    NORM_WEIGHT, FUNCTION, HC_SCALE, HC_BASE, WQA, SQA, Q_NORM, WQB, SQB, WKV, SKV, KV_NORM,
    INDEX_WQB, INDEX_SQB, INDEX_W, CMP_WKV, CMP_WGATE, CMP_NORM, INDEX_WK, INDEX_NORM
};
constexpr int Words = 24;
static_assert(INDEX_NORM < Words && Words * sizeof(uint64_t) % 64 == 0);

__aicore__ inline __gm__ uint64_t* row(__gm__ int64_t* args, int slot, int source) {
    auto t = reinterpret_cast<__gm__ Tensor*>(args[slot]);
    auto base = reinterpret_cast<__gm__ uint8_t*>(t->buffer.addr) + t->start_offset;
    return reinterpret_cast<__gm__ uint64_t*>(base) + source * Words;
}
} // namespace source_bank
