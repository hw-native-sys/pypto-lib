// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

// Fine-grained Ascend A5 (dav-c310) FFTS cross-core and intra-cluster ticket primitives.
//
// Hardware invariants verified against pto-isa (pto/npu/a5/SyncAll.hpp) and stock Simpler A5 runtime:
// 1. Same-type FFTS (mode 0x0, baseCount 0x1) requires no set_ffts_base_addr on A5;
//    AIC (32 cores) and AIV (64 cores) have independent 16-flag hardware banks [0..15].
// 2. Every FFTS flag generation must be signaled once and waited once by every core of
//    that type before flag reuse or kernel exit (zero flag leakage across Simpler launches).
// 3. Intra-block events (set_intra_block / wait_intra_block) synchronize an AIC with its
//    cluster's AIV0 (IDs 0..15) and AIV1 (IDs 16..31 on AIC, 0..15 on AIV1).
// 4. Unlike SYNCALL<Mix>, these primitives never issue pipe_barrier(PIPE_ALL) and never
//    force a reverse Cube<->Vector quorum when data flows in only one direction.

#include <cstdint>
#include <pto/pto-inst.hpp>

namespace mega_sync {

constexpr uint16_t AIV1_OFFSET = pto::SYNC_FLAG_ID_MAX;

// Shared AIV FFTS flag IDs used by mega_hc_mesh.hpp across all fused mesh kernels.
constexpr uint16_t AIV_MESH_READY = 0;
constexpr uint16_t AIV_MESH_DONE = 1;
constexpr uint16_t AIV_NORM_DONE = 2;

#if defined(__DAV_CUBE__)
template <uint16_t Flag, pipe_t Pipe = PIPE_FIX>
__aicore__ inline void aic_signal() {
    static_assert(Flag < 16);
    ffts_cross_core_sync(Pipe, pto::getFFTSMsg(0x0, Flag));
}

template <uint16_t Flag, pipe_t Pipe = PIPE_MTE2>
__aicore__ inline void aic_wait() {
    static_assert(Flag < 16);
    wait_flag_dev(Pipe, Flag);
}

// Forward a global AIC FFTS completion to AIV0, AIV1, or both in this cluster.
// Runs on WaitPipe (default PIPE_FIX) so scalar, MTE2, MTE1 and M remain unblocked.
template <uint16_t AicFlag, int LocalFlag, bool ToLane0 = true, bool ToLane1 = true, pipe_t WaitPipe = PIPE_FIX>
__aicore__ inline void aic_forward_to_aiv() {
    static_assert(AicFlag < 16 && LocalFlag >= 0 && LocalFlag < 16);
    wait_flag_dev(WaitPipe, AicFlag);
    if constexpr (ToLane0)
        set_intra_block(WaitPipe, LocalFlag);
    if constexpr (ToLane1)
        set_intra_block(WaitPipe, LocalFlag + AIV1_OFFSET);
}

template <int LocalFlag, pipe_t WaitPipe = PIPE_MTE2>
__aicore__ inline void aic_wait_aiv0() {
    static_assert(LocalFlag >= 0 && LocalFlag < 16);
    wait_intra_block(WaitPipe, LocalFlag);
}

template <int LocalFlag, pipe_t WaitPipe = PIPE_MTE2>
__aicore__ inline void aic_wait_both() {
    static_assert(LocalFlag >= 0 && LocalFlag < 16);
    wait_intra_block(WaitPipe, LocalFlag);
    wait_intra_block(WaitPipe, LocalFlag + AIV1_OFFSET);
}

template <int LocalFlag, pipe_t Pipe = PIPE_MTE1>
__aicore__ inline void aic_signal_both() {
    static_assert(LocalFlag >= 0 && LocalFlag < 16);
    set_intra_block(Pipe, LocalFlag);
    set_intra_block(Pipe, LocalFlag + AIV1_OFFSET);
}

template <int Base, class T>
__aicore__ inline void load_hc_row_scales(__gm__ T* scales) {
    // Eight rows of 80 scale pairs in GM, sixteen-row MX_A_ZZ pitch in L1.
    constexpr uint64_t pairs = 5120 / 64;
    set_mte2_nz_para((pairs << 48) | (pairs << 32) | (1ULL << 16) | 1);
    pto::A5LoadOp<>::template TLoadCubeInstr<pto::Layout::DN>(
        reinterpret_cast<__cbuf__ uint16_t*>(Base),
        reinterpret_cast<__gm__ uint16_t*>(scales), 160, pairs, 8, 1280);
}
#endif

#if defined(__DAV_VEC__)
__aicore__ inline void refresh_peers(int64_t handle, int rank, int peer) {
    auto ctx = reinterpret_cast<__gm__ int64_t*>(handle);
    dcci(ctx, cache_line_t::SINGLE_CACHE_LINE);
    dcci(ctx + 2 + rank, cache_line_t::SINGLE_CACHE_LINE);
    dcci(ctx + 2 + peer, cache_line_t::SINGLE_CACHE_LINE);
}

__aicore__ inline void refresh_all_peers(int64_t handle) {
    auto ctx = reinterpret_cast<__gm__ int64_t*>(handle);
    dcci(ctx, cache_line_t::SINGLE_CACHE_LINE);
    dcci(ctx + 8, cache_line_t::SINGLE_CACHE_LINE);
}

template <class T>
__aicore__ inline __gm__ T* peer_address(__gm__ T* local, int64_t handle, int peer) {
    auto ctx = reinterpret_cast<__gm__ int64_t*>(handle);
    int self = static_cast<int>(ctx[0]);
    int64_t delta = ctx[2 + peer] - ctx[2 + self];
    return local + delta / static_cast<int64_t>(sizeof(T));
}
template <uint16_t Flag, pipe_t Pipe = PIPE_MTE3>
__aicore__ inline void aiv_signal() {
    static_assert(Flag < 16);
    ffts_cross_core_sync(Pipe, pto::getFFTSMsg(0x0, Flag));
}

template <uint16_t Flag, pipe_t Pipe = PIPE_MTE2>
__aicore__ inline void aiv_wait() {
    static_assert(Flag < 16);
    wait_flag_dev(Pipe, Flag);
}

// Order prior scalar stores/waits (PIPE_S + DSB_DDR) ahead of an AIV FFTS signal on PIPE_MTE3.
template <uint16_t Flag, event_t Ev = EVENT_ID7>
__aicore__ inline void aiv_signal_after_scalar() {
    static_assert(Flag < 16);
    dsb(DSB_DDR);
    set_flag(PIPE_S, PIPE_MTE3, Ev);
    wait_flag(PIPE_S, PIPE_MTE3, Ev);
    ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, Flag));
}

// Order prior MTE3 stores and scalar stores/waits ahead of an AIV FFTS barrier with DDR visibility,
// without stalling unrelated PIPE_MTE2 / PIPE_V work via pipe_barrier(PIPE_ALL).
template <uint16_t Flag, event_t Ev = EVENT_ID7>
__aicore__ inline void aiv_barrier_ddr() {
    static_assert(Flag < 16);
    set_flag(PIPE_MTE3, PIPE_S, Ev);
    wait_flag(PIPE_MTE3, PIPE_S, Ev);
    dsb(DSB_DDR);
    set_flag(PIPE_S, PIPE_MTE3, Ev);
    wait_flag(PIPE_S, PIPE_MTE3, Ev);
    ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, Flag));
    wait_flag_dev(PIPE_S, Flag);
    dsb(DSB_DDR);
}

// Non-blocking AIV -> AIC one-way release: forwarding AIV signals its Cube on Pipe (default PIPE_MTE3);
// non-forwarding AIVs drain AivFlag on Pipe without stalling PIPE_S, PIPE_MTE2 or PIPE_V.
template <uint16_t AivFlag, int LocalFlag, pipe_t Pipe = PIPE_MTE3>
__aicore__ inline void aiv_forward_to_aic(bool forward_to_cube) {
    static_assert(AivFlag < 16 && LocalFlag >= 0 && LocalFlag < 16);
    wait_flag_dev(Pipe, AivFlag);
    if (forward_to_cube)
        set_intra_block(Pipe, LocalFlag);
}

// Scalar-ordered AIV -> AIC one-way release for scalar GM metadata (e.g., routing COUNT/IDS).
template <uint16_t AivFlag, int LocalFlag>
__aicore__ inline void aiv_forward_to_aic_scalar(bool forward_to_cube) {
    static_assert(AivFlag < 16 && LocalFlag >= 0 && LocalFlag < 16);
    wait_flag_dev(PIPE_S, AivFlag);
    dsb(DSB_DDR);
    if (forward_to_cube)
        set_intra_block(PIPE_S, LocalFlag);
}
#endif

} // namespace mega_sync
