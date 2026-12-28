// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include "reuse_v2/packet.hpp"

// The HBG task owns its window views, H1 tickets and HC generation.
// Reuse consumes a packed immutable bank and an invocation-local
// activation area. Source tails skip only QKV and H1.
namespace {
namespace k7_mla {
using reuse_v2::Bank;
using reuse_v2::Delivery;
using InputRef = reuse_pair::LayerArgs;
__aicore__ inline __gm__ uint8_t* record(InputRef f, int base, int stride, int copy) {
    return reinterpret_cast<__gm__ uint8_t*>(f.raw[41]) + base + copy * stride;
}
#if defined(__DAV_CUBE__)
__aicore__ inline __gm__ F8* weights(InputRef f) {
    auto bank = reinterpret_cast<__gm__ Tensor*>(f.raw[WQA]);
    const int offset = f.bank == 0 ? 0 : f.bank - 2;
    return reinterpret_cast<__gm__ F8*>(bank->buffer.addr) + offset * Bank::bytes;
}
#endif
#include "reuse_v2/reuse_v2.hpp"
} // namespace k7_mla
} // namespace
