// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include "tensor.h"

namespace block_layout {
// Persistent input weights are graph arguments. Their HBG wrappers are
// task-local, so the binder exports the four fields read by Reuse.
constexpr int WeightViews = 10 * 24 * 8;
constexpr int ViewBytes = 256;
constexpr int BankBytes = WeightViews + 17 * ViewBytes;
static_assert(sizeof(Tensor) <= ViewBytes && WeightViews % alignof(Tensor) == 0);

// Three cos/sin profiles of sixteen 32-float rows each. Entry owns the
// trailing packet area and the two 16-element length vectors.
constexpr int Profile = 2 * 16 * 32 * sizeof(float);
constexpr int Compressed = Profile, Paired = 2 * Profile;
constexpr int HalfLengths = 3 * Profile, FullLengths = HalfLengths + 64;
constexpr int EntryArgs = FullLengths + 64;
static_assert(EntryArgs + 512 <= 128 * 32 * sizeof(float));
} // namespace block_layout
