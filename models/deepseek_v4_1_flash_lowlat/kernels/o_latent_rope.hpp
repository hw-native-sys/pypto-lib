// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once

#include "activation_mxfp8_m16.hpp"

namespace dsv41 {
#ifdef __DAV_VEC__
__aicore__ inline void inverse_rotary_register(RegTensor<float>& value, RegTensor<float> cosine,
                                                       RegTensor<float> sine, MaskReg half)
{
    RegTensor<float> even, odd, a, b, re, im, unused;
    vdintlv(even, odd, value, value);
    vmul(a, even, cosine, half, MODE_ZEROING);
    vmul(b, odd, sine, half, MODE_ZEROING);
    vadd(re, a, b, half, MODE_ZEROING);
    vmul(a, odd, cosine, half, MODE_ZEROING);
    vmul(b, even, sine, half, MODE_ZEROING);
    vsub(im, a, b, half);
    vintlv(value, unused, re, im);
}

#endif
}  // namespace dsv41
