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
#include "../draft/arguments.hpp"
#include "packed_projection.hpp"

namespace lowlat::draft {
using LocalContract = lowlat::DraftTailContract;
using namespace pto;

namespace head {
using head_projection::first_col;
using head_projection::FullOwners;
using head_projection::Wide;
constexpr int Tiles = 4;
static_assert(LocalContract::kHeadRingSlots == head_projection::Depth);
static_assert(LocalContract::kMarkovWorkers == head_projection::Clusters);
static_assert(LocalContract::kMarkovSliceCols == Wide && kVocabPerRank == head_projection::Vocabulary);
static_assert(FullOwners == head_projection::Clusters - LocalContract::kHeadN96Tiles);
} // namespace head
} // namespace lowlat::draft
