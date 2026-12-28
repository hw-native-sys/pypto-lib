// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

namespace kimi_moe {
// Both models use the same MXFP4 panel layout and peer protocol. Only
// K3.1 virtualizes owners that are outside the local group.
#ifdef KIMI_K32_FLASH
constexpr bool Flash = true;
static_assert(KIMI_EP_SIZE == 8);
#else
constexpr bool Flash = false;
#endif
constexpr int Experts = Flash ? 72 : 28;
constexpr int ExpertGroups = Flash ? 8 : 32;
constexpr int Hidden = Flash ? 2048 : 3584;
constexpr int LocalRows = Flash ? 512 : 400;
constexpr int Width = Flash ? 4352 : 7168;
constexpr int Shard = Flash ? 512 : 768;
constexpr int FFN = Flash ? 2048 : 3072;
} // namespace kimi_moe
