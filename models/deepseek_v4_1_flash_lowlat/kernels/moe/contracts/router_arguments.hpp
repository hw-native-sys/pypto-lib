// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "config.hpp"
#include "local_layout.hpp"

namespace lowlat::moe {

struct TargetRouter {
    uint64_t gate;        // normalized BF16, router BF16, FP32 logits
    uint64_t select;      // logits, bias, per-row top-6 IDs and gains
    uint64_t compact;     // IDs, gains, two reserved slots, coefficients, U
    uint64_t union_count;
};
static_assert(sizeof(TargetRouter) == 32);

using W2Panel = TargetMoeContract::W2Panel;
inline constexpr uint64_t kW2BurstLayout = 2;
inline constexpr int kW2BurstLayoutArg = 27;
inline constexpr size_t kW2BurstPanelBytes = W2Panel::kStoredBytes;
inline constexpr int kSharedProjectionTile = 32;
inline constexpr int kSharedProjectionOwners = 2 * kTp8ExpertInter / kSharedProjectionTile;
inline constexpr int kRouterProjectionOwners = kTargetExperts / 32;
static_assert(kSharedProjectionOwners + kRouterProjectionOwners <= kNumClusters);

}  // namespace lowlat::moe
