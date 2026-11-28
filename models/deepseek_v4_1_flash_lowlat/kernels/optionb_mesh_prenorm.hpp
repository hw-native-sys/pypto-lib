// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once

#pragma once

#include "mxfp8_projection_m16.hpp"

namespace dsv41::mesh_prenorm {

#ifdef __DAV_VEC__
// Keep each worker's writes aligned to an MX_A_ZZ scale pair.
template <typename Emit64, typename Emit128>
__aicore__ inline void emit_next_input(int block, int vector_lane, Emit64 emit64, Emit128 emit128)
{
    const int panel = (block / 2) * 320 + (block % 2) * 128;
    if (vector_lane == 0) {
        emit64(panel);
    } else if (block % 2 == 0) {
        emit64(panel + 64);
    } else {
        emit128(panel + 64);
    }
}

#endif

}  // namespace dsv41::mesh_prenorm
