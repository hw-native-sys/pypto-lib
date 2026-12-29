#include "mode_a_profile_clock.hpp"
// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------


#pragma once

#include "mxfp8_projection_m16.hpp"
#include <pto/comm/pto_comm_inst.hpp>
#include "runtime/target_t8.hpp"

#if defined(__PTO_AUTO__)
#error "Native auxiliary modules require manual hard MIX barriers"
#endif

namespace dsv41::aux {

constexpr int Clusters = 32;
constexpr int Lanes = 96;
constexpr int MaxRanks = 8;
constexpr int PairWords = 16;
constexpr int SignalWords = 32;
constexpr uint64_t MeshTimeoutTicks = 100000000ULL;
constexpr int Steps = 5;

template <typename T>
__aicore__ inline __gm__ T* pointer(uint64_t address)
{
    return reinterpret_cast<__gm__ T*>(address);
}

__aicore__ inline int role()
{
#if defined(__DAV_VEC__)
    return 1 + get_subblockid();
#else
    return 0;
#endif
}

__aicore__ inline void join()
{
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    pto::SYNCALL<pto::SyncCoreType::Mix>();
}

// Caller-owned, rank-symmetric windows. Each phase has its own row of inbox
// slots and epoch flags. A caller may recycle that phase after group completion.
struct Mesh {
    uint64_t inbox;
    uint64_t flags;
    uint64_t context;
    uint64_t fault;
    uint32_t rank;
    uint32_t ranks;
    uint32_t epoch;
    uint32_t phase;
};
static_assert(sizeof(Mesh) == 48);

#if defined(__DAV_VEC__)
template <typename T>
__aicore__ inline __gm__ T* peer_address(__gm__ T* local, const __gm__ Mesh& mesh, int peer)
{
    const auto* windows = pointer<uint64_t>(mesh.context) + 2;
    return pointer<T>(reinterpret_cast<uint64_t>(local) + windows[peer] - windows[mesh.rank]);
}

__aicore__ inline __gm__ int32_t* flag_slot(const __gm__ Mesh& mesh, int phase, int rank)
{
    return pointer<int32_t>(mesh.flags) + (phase * mesh.ranks + rank) * SignalWords;
}

template <int Words>
__aicore__ inline __gm__ int32_t* payload_slot(const __gm__ Mesh& mesh, int phase, int rank)
{
    return pointer<int32_t>(mesh.inbox) + (phase * mesh.ranks + rank) * Words;
}

template <int Words>
__aicore__ inline void send(const __gm__ Mesh& mesh, __gm__ int32_t* input, int phase, int link)
{
    if (link >= mesh.ranks - 1) return;
    const int peer = link + (link >= mesh.rank);
    using Data = GM<int32_t, 1, Words>;
    Data src(input);
    auto* destination = peer_address(payload_slot<Words>(mesh, phase, mesh.rank), mesh, peer);
    Data dst(destination);
    Tile<TileType::Vec, int32_t, 1, Words> wire;
    TASSIGN(wire, 0);
    pto::comm::TPUT(dst, src, wire);
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    GM<int32_t, 1, 1> ready(peer_address(flag_slot(mesh, phase, mesh.rank), mesh, peer));
    pto::comm::TNOTIFY(ready, mesh.epoch, pto::comm::NotifyOp::Set);
}

__aicore__ inline bool wait_peer(const __gm__ Mesh& mesh, int phase, int peer, int worker)
{
    GM<int32_t, 1, 1> flag(flag_slot(mesh, phase, peer));
    const auto start = get_sys_cnt();
    while (!pto::comm::TTEST(flag, mesh.epoch, pto::comm::WaitCmp::EQ)) {
        if (get_sys_cnt() - start > MeshTimeoutTicks) {
            auto* error = pointer<int32_t>(mesh.fault) + worker * SignalWords;
            *error = 1 + peer;
            dcci(error, SINGLE_CACHE_LINE);
            dsb(DSB_DDR);
            return false;
        }
    }
    dsb(DSB_DDR);
    return true;
}
#endif

struct alignas(64) Receipt {
    uint64_t tick_start;
    uint64_t tick_end;
    uint64_t epoch;
    uint64_t reserved[5];
};
static_assert(sizeof(Receipt) == 64);

__aicore__ inline void finish(uint64_t receipts, uint32_t epoch, uint64_t start)
{
    if (receipts == 0) return;
    auto* receipt = pointer<Receipt>(receipts) + get_block_idx() * 3 + role();
    receipt->tick_start = start;
    receipt->tick_end = dsv41_mode_a_profile_tick();
    receipt->epoch = epoch;
    dcci(receipt, SINGLE_CACHE_LINE);
    dsb(DSB_DDR);
}

}  // namespace dsv41::aux
