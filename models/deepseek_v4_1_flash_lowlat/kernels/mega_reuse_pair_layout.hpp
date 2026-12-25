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
#include <pto/pto-inst.hpp>
#include "tensor.h"
#include "intrinsic.h"

namespace reuse_pair {
// The host graph payload is immutable. Each iteration advances only the
// two HC epochs, the weight bank and the window-cache origin.
struct LayerArgs {
    __gm__ int64_t* raw;
    int iteration;
    int bank;
    int count;
    bool source;

    __aicore__ inline operator __gm__ int64_t*() const { return raw; }
    __aicore__ inline int64_t operator[](int index) const {
        return raw[index] + ((index == 35 || index == 37) ? 2 * iteration : 0);
    }
};

constexpr uint16_t LayerDone = 10;
constexpr int SourceMix = 18;
constexpr int Publisher = 7;
constexpr int ObTicket = 14;
static_assert(Publisher % 2 == 1);
constexpr int MixOffset = 1249792;
constexpr int WeightsOffset = MixOffset + 6 * 16 * 4 * sizeof(float);
constexpr int WeightCount = 16;
constexpr int WorkspaceBytes = WeightsOffset + 40 * WeightCount * sizeof(uint64_t);
static_assert(WorkspaceBytes == 1256448);

__aicore__ inline __gm__ uint8_t* workspace(__gm__ int64_t* args, int index) {
    auto t = reinterpret_cast<__gm__ Tensor*>(args[index]);
    return reinterpret_cast<__gm__ uint8_t*>(t->buffer.addr) + t->start_offset;
}

__aicore__ inline __gm__ uint64_t* weights(__gm__ int64_t* args, int index, int layer) {
    auto ptr = workspace(args, index) + WeightsOffset;
    return reinterpret_cast<__gm__ uint64_t*>(ptr) + layer * WeightCount;
}
} // namespace reuse_pair
