// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once

#include <pto/pto-inst.hpp>

namespace pto {
// Preserve GlobalTensor's default values without referencing static storage
// from an HBG image. Supply the defaults as local temporaries.
template <typename Element, typename Shape, typename Stride, Layout LayoutType = Layout::ND>
struct AscK7GlobalTensor : GlobalTensor<Element, Shape, Stride, LayoutType> {
    using Base = GlobalTensor<Element, Shape, Stride, LayoutType>;

    __aicore__ inline AscK7GlobalTensor(
        typename Base::DType* data = nullptr, const Shape& shape = Shape{1, 1, 1, 1, 1},
        const Stride& stride = Stride{1, 1, 1, 1, 1})
        : Base(data, shape, stride) {}
};
} // namespace pto
