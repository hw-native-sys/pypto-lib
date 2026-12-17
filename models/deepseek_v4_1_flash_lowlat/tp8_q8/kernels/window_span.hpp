// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
// A 64-row slice of a consecutive causal window occupies at most two
// 128-token pages. Adjacent physical pages can use one DMA even if a
// page boundary falls inside the slice. Count zero selects a gather.
namespace q8window {
struct Slice {
    int count;
    int second;
};
__aicore__ inline constexpr Slice split(int first, int last) {
    if (first < 0 || last < 0 || first >= 384 || last >= 384)
        return {0, 0};
    if (last == first + 63)
        return {64, 0};
    int n = 128 - (first & 127);
    if (n >= 64 || (last & 127) != 63 - n)
        return {0, 0};
    return {n, last - (63 - n)};
}
} // namespace q8window
