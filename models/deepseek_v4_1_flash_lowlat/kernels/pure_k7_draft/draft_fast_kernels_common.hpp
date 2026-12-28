// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

#include "draft_if.hpp"
namespace dsv41_k7::draft::fast {
using namespace pto;
using Args = draft_group::Layer<false>;
using ::data;
constexpr int Rows = kSpecDraftTokens;
// The two window lanes fill three N64 panels during QB. Q/P replace
// the retired lead. OB stays high while the FFN reuses the low banks.
constexpr int WindowKeys = DraftTailContract::L1::kWindowKeys;
constexpr int WindowQuery = DraftTailContract::L1::kWindowQ;
constexpr int WindowProb = DraftTailContract::L1::kWindowP;
static_assert(WindowProb + 3 * 16 * 64 * sizeof(BF) <= WindowKeys);
using ProjectionL1 = DraftTailContract::L1;
static_assert(WindowKeys + 3 * 65536 == ProjectionL1::kActBase);
static_assert(WOA_BASE == ProjectionL1::kWoaBase && SWA_BASE == ProjectionL1::kSwaBase);
static_assert(ProjectionL1::kWobOaBase == 330 * 1024 && ProjectionL1::kObInput == 495 * 1024);
constexpr int HalfWidth = 4 * 512;
constexpr int ScalePairs = 2 * HalfWidth / 64;
static_assert(ScalePairs == 64 && Rows + 1 == 8);
constexpr int PayloadDone = 10;
constexpr int LatentDone = 8;
constexpr int PayloadReady = 7;
constexpr int LatentReady = 8;
}  // namespace dsv41_k7::draft::fast
