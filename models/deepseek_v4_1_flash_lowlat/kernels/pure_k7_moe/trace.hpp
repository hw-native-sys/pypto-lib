// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

// Keep the leaf's profiling call sites compile-time empty in the text-only runtime.
namespace dsv41_k7 {
enum ProfStageId {
    kStageHybridCubeW13,
    kStageHybridReady,
    kStageHybridShared,
    kStageHybridSharedDone,
    kStageHybridW13,
    kStageHybridW2,
    kStageHybridW2Inputs,
    kStageHybridWire,
    kStageMoeScatterOwnerPlan,
    kStageMoeScatterRestoreDone,
    kStageMoeScatterRestoreStart,
    kStageMoeScatterRowPlan,
    kStageT8ActivationJobs,
    kStageT8DirectRestore,
    kStageT8FirstJob,
    kStageT8Handoff,
    kStageT8JobsStart,
    kStageT8PrefixJobs,
    kStageT8PrefixReady,
    kStageT8Restore,
    kStageT8TailReady,
    kStageW2Append
};
enum class EnginePhasePoint { kMoeTicket };
struct EngineProgress {
    static constexpr uint64_t address = 0;
    __aicore__ void mark(EnginePhasePoint, uint32_t) const {}
};
namespace runtime {
namespace t8 {
constexpr int Activation = 6, PrefixLocal = 11, InsertRest = 12, InsertLocal = 14, ActivationLocal = 15;
}
struct TargetTrace {
    static constexpr bool prime_mla = false;
    static constexpr int h0_payload = 32768, h0_scales = 33792;
    __aicore__ uint64_t begin() const { return 0; }
    __aicore__ void end(uint64_t, ProfStageId, int, int = 0) const {}
    __aicore__ void post_wire(int, int) const {}
};
__aicore__ inline void prime_after_w2(const TargetTrace&, int, int) {}
} // namespace runtime
} // namespace dsv41_k7

namespace track3 {
struct PhaseTrace {
    __aicore__ void mark(dsv41_k7::ProfStageId) const {}
};
} // namespace track3
