// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

#include "dsv41_k7/config.hpp"
#include "dsv41_k7/moe_if.hpp"
#include "dsv41_k7/moe_draft_local_contract.hpp"
#include "intrinsic.h"
#include "tensor.h"

namespace dsv41_k7::moe {

static_assert(kTargetExperts % 32 == 0);
static_assert(kTargetTopK == 6 && kRouterPadWidth == 8);
static_assert(dsv41_k7::TargetMoeContract::kTopK == kTargetTopK);
}
// The S8 production selector emits both compact masks and coefficients.
#include "native_route_s8.hpp"
