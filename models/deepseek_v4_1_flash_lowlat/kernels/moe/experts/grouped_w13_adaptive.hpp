// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

#include "../contracts/synchronization.hpp"

namespace grouped_w13 {

using LocalContract = lowlat::TargetMoeContract;

using F4 = float4_e2m1x2_t;
using routed_epilogue::E8;
using routed_epilogue::F8;
using routed_epilogue::ptr_of;

constexpr int Hidden = LocalContract::kHidden, Tokens = LocalContract::kTokens,
              Components = LocalContract::kTopK, Rows = Tokens*Components;
#if defined(DSV41_MOE_TARGET_LEAF)
constexpr int FixBankBytes = Rows*128*sizeof(float);
constexpr int GateRaw = 0, UpRaw = 2*FixBankBytes;
constexpr int Reduced=196*1024, ReducedStride=4096, Epilogue=Reduced+2*ReducedStride;
#else
constexpr int GateRaw = 0, UpRaw = 36864;
constexpr int Reduced = 73728, ReducedStride = 12288, Epilogue = 98304;
#endif
constexpr int PanelScaleBytes = 96, ScaleStride = 32;
// Calendar uses 5–10 and PTO SYNCALL uses 11–14. Both W13 handoffs
// retire before the next MIX barrier, so W2 can reuse these local IDs.
constexpr int Ready = LocalContract::Intra::kGroupedReady;
constexpr int Free = LocalContract::Intra::kGroupedFree;

#if defined(DSV41_MOE_TARGET_LEAF)
__aicore__ inline void private_ready(int job) {
#if defined(__DAV_CUBE__)
    lowlat::moe::hybrid::sync::DeviceProtocol{}.private_ready<true>(job);
#else
    lowlat::moe::hybrid::sync::DeviceProtocol{}.private_ready<false>(job);
#endif
}
#endif

enum Argument {
    InputFp8 = 3, InputScale, Weight, WeightScale, Lut, RouteMask = 9, PackedActivation = 18, PackedScale,
    Fp8Scratch, Fp8ScaleScratch, X4, XScale,
};

#if defined(__DAV_VEC__)
using RawReduction = Tile<TileType::Vec, float, Rows, 128>;
#endif
} // namespace grouped_w13
