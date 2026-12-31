// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include "weight_layout.hpp"

// The HBG task owns its window views, H1 tickets and HC generation.
// Reuse consumes a packed immutable bank and an invocation-local
// activation area. Source tails skip only QKV and H1.
namespace {
namespace mla_reuse {
using packed_reuse::Bank;
using packed_reuse::Delivery;
using InputRef = reuse_pair::LayerArgs;
__aicore__ inline __gm__ uint8_t* record(InputRef f, int base, int stride, int copy) {
    return reuse_pair::scratch(f) + base + copy * stride;
}
#if defined(__DAV_CUBE__)
__aicore__ inline __gm__ F8* weights(InputRef f) {
    auto bank = reinterpret_cast<__gm__ Tensor*>(f[WQA]);
    const int offset = f.bank == 0 ? 0 : f.bank - 2;
#ifdef MLA_SOURCE_KIND
    // The Source packet already points past the compressor gains.
    auto base = bank->buffer.addr;
#else
    auto base = bank->buffer.addr + bank->start_offset * sizeof(BF) + packed_reuse::GainBytes;
#endif
    return reinterpret_cast<__gm__ F8*>(base) + offset * Bank::bytes;
}
#endif
#include "attention.hpp"
} // namespace mla_reuse
} // namespace
