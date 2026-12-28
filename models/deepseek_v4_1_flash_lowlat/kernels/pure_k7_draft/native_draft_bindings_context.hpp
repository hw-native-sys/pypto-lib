// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

#ifdef __DAV_VEC__
namespace dsv41_k7::draft::reuse_mla {
using namespace pto;
template <class Projection, class Trig, class Tail>
__tf__ PTO_INTERNAL OP_NAME(TCVT) OP_TYPE(element_wise) void draftQueryRopeVF(typename Tail::TileDType __out__ rotated,
                                                                         typename Projection::TileDType __in__ raw,
                                                                         typename Trig::TileDType __in__ cosine,
                                                                         typename Trig::TileDType __in__ sine) {
    auto q = (__ubuf__ float *)__cce_get_tile_ptr(raw);
    auto dst = (__ubuf__ bfloat16_t *)__cce_get_tile_ptr(rotated);
    auto cos = (__ubuf__ float *)__cce_get_tile_ptr(cosine);
    auto sin = (__ubuf__ float *)__cce_get_tile_ptr(sine);
    __VEC_SCOPE__ {
        MaskReg all = pset_b32(PAT_ALL);
        for (uint16_t pair = 0; pair < static_cast<uint16_t>(Projection::Rows / 2); ++pair) {
            vector_f32 c, s, x0, x1;
            vector_bf16 b0, b1;
            vlds(c, cos, pair * 64, NORM);
            vlds(s, sin, pair * 64, NORM);
            // The first 64 columns pass through. Round the rotary
            // columns to BF16 before rotation as in the original C2V.
            vlds(x0, q, pair * 256, NORM);
            vlds(x1, q, pair * 256 + 128, NORM);
            vcvt(b0, x0, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(b1, x1, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(b0, dst, pair * 256, PK_B32, all);
            vsts(b1, dst, pair * 256 + 128, PK_B32, all);
            vlds(x0, q, pair * 256 + 64, NORM);
            vlds(x1, q, pair * 256 + 192, NORM);
            vcvt(b0, x0, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(b1, x1, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(x0, b0, all, PART_EVEN);
            vcvt(x1, b1, all, PART_EVEN);
            rotateTail(x0, x1, c, s, all);
            vcvt(b0, x0, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(b1, x1, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(b0, dst, pair * 256 + 64, PK_B32, all);
            vsts(b1, dst, pair * 256 + 192, PK_B32, all);
        }
    }
}

}  // namespace dsv41_k7::draft::reuse_mla
#endif
