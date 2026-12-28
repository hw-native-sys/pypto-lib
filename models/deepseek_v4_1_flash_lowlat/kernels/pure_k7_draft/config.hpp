// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include <stdint.h>

namespace dsv41_k7 {

// === Frozen DeepSeek V4.1 Flash (1017) + DSpark K=7 Specification ===
inline constexpr int kSpecDraftTokens    = 7;      // DSpark K=7
inline constexpr int kBatchSize          = 1;
inline constexpr int kStepRows           = 8;      // S = 1 verify + 7 draft = 8
inline constexpr int kHiddenSize         = 5120;
inline constexpr int kTpWorldSize        = 8;      // Pure TP8 on 8x A5 950DT
inline constexpr int kShardedHcCols      = kHiddenSize / kTpWorldSize; // 640 cols/rank
inline constexpr int kTargetLayers       = 40;
inline constexpr int kDraftLayers        = 3;
inline constexpr int kTargetExperts      = 384;
inline constexpr int kDraftExperts       = 128;
inline constexpr int kTargetTopK         = 6;      // Target expert choices per token
inline constexpr int kDraftTopK          = 3;      // Draft expert choices per token
inline constexpr int kRouterPadWidth     = 8;      // Padded router storage width
static_assert(kDraftTopK <= kRouterPadWidth && kTargetTopK <= kRouterPadWidth);

// Compatibility for the Track 3 leaf during the cross-track interface migration.
inline constexpr int kTopKExperts        = kTargetTopK;
inline constexpr int kTopKStorage        = kRouterPadWidth;
inline constexpr int kTp8ExpertInter     = 288;    // 2304 / 8 = 288 (avoid K288->K320 waste!)
inline constexpr int kEngramLayers[2]    = {1, 14};
inline constexpr int kSourceLayers[8]    = {2, 8, 14, 20, 24, 28, 32, 36};
// Match FLASH.rms_norm_eps and the shared PyPTO-Lib Draft normalization kernels.
inline constexpr float kRmsNormEps       = 1.e-6f;

// === Frozen Ascend 950DT (A5, dav-c310) Hardware Constants ===
inline constexpr int kNumClusters        = 32;     // 32 AIC
inline constexpr int kAivPerCluster      = 2;      // 64 AIV total (role 1 & 2; role 0 = AIC)
inline constexpr int kTotalCores         = kNumClusters * (1 + kAivPerCluster); // 96 lanes
inline constexpr int kAicL1Bytes         = 512 * 1024;
inline constexpr int kAivUbUsableBytes   = 248 * 1024;
inline constexpr int kAivL1IBytes        = 16 * 1024;  // Hard hot-loop budget <= 12 KiB!
inline constexpr int kAivHotTextLimit    = 12288;
inline constexpr int kAicL1IBytes        = 32 * 1024;
inline constexpr int kHbmPeakGBps        = 4000;       // 4 TB/s per card

inline constexpr int kBf16Bytes = 2;
inline constexpr int kShardedHcBytes = kStepRows * kShardedHcCols * kBf16Bytes;
inline constexpr int kMoEFractalRows = 16;
inline constexpr int kEngramNgram = 4;
inline constexpr int kEngramWindowTokens = kStepRows + kEngramNgram - 1;
static_assert(kBatchSize == 1 && kStepRows == kSpecDraftTokens + 1 && kStepRows == 8);
static_assert(kStepRows <= kMoEFractalRows && kShardedHcBytes == 10240);
static_assert(kEngramWindowTokens == 11 && kTotalCores == 96);

 // === Quantization Formats (FIXED — NEVER MODIFY MATH) ===
// Weights: MXFP4 (routed MoE), MXFP8 (dense/MLA/shared), BF16 (norms/HC/embed/lm_head), E8M0 group=32.

}  // namespace dsv41_k7
