// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

// Retain the model's four K5120 sums. HC owners hold WQB below the
// double-buffered input and stream the last six HC weights during QA.
constexpr int HcScratch = 1280 * 128;
constexpr int HcPreload = HcScratch + HC_WEIGHT_BASE;
static_assert(HcPreload + 4 * HC_WEIGHT_BYTES <= QbScale);
__aicore__ inline void project_hc(Args args, int block) {
    HcAcc acc(8);
    TASSIGN(acc, 8192);
    hc_slice<HcPreload, HcScratch>(args, block >> 3, 8, acc, 0, 4, false);
    hc_slice<-1, HcScratch>(args, block >> 3, 8, acc, 4, 10, true);
    mega_sync::aic_signal_both<RawLocal, PIPE_MTE1>();
}
