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

#if defined(__DAV_CUBE__)
namespace {
template <int Base, class T>
__aicore__ inline void load_hc_row_scales(__gm__ T* scales) {
    // Eight rows of 80 scale pairs in GM, sixteen-row MX_A_ZZ pitch in L1.
    constexpr uint64_t pairs = 5120 / 64;
    set_mte2_nz_para((pairs << 48) | (pairs << 32) | (1ULL << 16) | 1);
    pto::A5LoadOp<>::template TLoadCubeInstr<pto::Layout::DN>(
        reinterpret_cast<__cbuf__ uint16_t*>(Base),
        reinterpret_cast<__gm__ uint16_t*>(scales), 160, pairs, 8, 1280);
}
} // namespace
#endif
