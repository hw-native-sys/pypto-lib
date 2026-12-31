// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include "workspace.hpp"

namespace moe_workspace {
#ifdef __CCE_AICORE__
#define MOE_BIND_INLINE __aicore__ inline
#else
#define MOE_BIND_INLINE inline
#endif

// The host solver in contracts/scatter.hpp sets the order. A full-band code
// is 4 * slot + part, the tail is 192 + slot, and 255 is empty.
template<class Words>
MOE_BIND_INLINE void placements(int owner, Words& codes) {
#include "placements.inc"
}
#undef MOE_BIND_INLINE
} // namespace moe_workspace
