#include "mode_a_profile_clock.hpp"
// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "kernels/resident_mesh_ub.hpp"

namespace resident {

inline constexpr bool MeshSelfSlot = true;
// The retained split path stages at most three rows per AIV. For
// eight rows use the existing full-row, narrow-stripe receive path.
inline constexpr bool MeshSplitReceive = ::resident::TargetRows <= 6;
inline constexpr bool MeshDraftPacket = true;
inline constexpr int MeshGuardRows = 0;

__aicore__ inline int mesh_expected(__gm__ int64_t *post)
{
    auto *base = mesh_data<int32_t>(post, 6);
    return static_cast<int32_t>(__builtin_cce_ld_dev(reinterpret_cast<__gm__ uint32_t *>(base), 0)) +
           static_cast<int>(post[14]);
}

__aicore__ inline int mesh_slot(__gm__ int64_t *post, int expected)
{
    return (expected - 1) % post[16];
}

template <int PacketRows>
__aicore__ inline __gm__ bfloat16_t *mesh_wire(uint64_t packet)
{
    if constexpr (!MeshSelfSlot) return nullptr;
    auto *post = reinterpret_cast<__gm__ int64_t *>(packet);
    const int slot = mesh_slot(post, mesh_expected(post));
    const int rank = post[11], peers = post[12];
    return mesh_data<bfloat16_t>(post, 1) + (slot * peers + rank) * (PacketRows + MeshGuardRows) * 5120;
}

#ifdef __DAV_CUBE__
__aicore__ inline void prime_attention(uint64_t packet, int block);
#endif
#ifdef __DAV_VEC__
struct AcquireShard {
    __gm__ int32_t *flags;
    __gm__ uint32_t *fault;
    int rank, peers, slot, expected, block, side;

    __aicore__ __attribute__((noinline)) void operator()() const
    {
        const uint64_t deadline = get_sys_cnt() + 100000000ULL;
        unsigned pending = ((1u << peers) - 1u) & ~(1u << rank);
        auto* flag_row = reinterpret_cast<__gm__ uint32_t*>(
            flags + (slot * 3 + side) * peers * dsv41::comm::SignalPitch);
        unsigned until_deadline = 64;
        while (pending != 0) {
            for (unsigned scan = pending; scan != 0; scan &= scan - 1u) {
                const int peer = __builtin_ctz(scan);
                auto* flag = flag_row + peer * dsv41::comm::SignalPitch;
                const auto observed = __builtin_cce_ld_dev(flag, 0);
                if (static_cast<int32_t>(observed) == expected) pending &= ~(1u << peer);
            }
            if (--until_deadline == 0 && pending != 0) {
                if (get_sys_cnt() >= deadline) break;
                until_deadline = 64;
            }
        }
        if (pending) {
            auto *status = fault + block;
            *status = pending;
            dcci(status, SINGLE_CACHE_LINE);
        }
        if constexpr (MeshSplitReceive) dsv41::mesh_ub::signal_acquired_shard();
        else dsv41::mesh_ub::publish_acquired_shard();
    }
};

struct RetireMesh {
    __aicore__ inline void operator()() const
    {
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
        dsb(DSB_DDR);
    }
};

struct MeshTap {
    const uint64_t address;
    uint64_t &ticks;

    template <int Columns>
    __aicore__ inline void capture(int column, int result, int scratch, int count, int first) const
    {
        using namespace pto;
        using namespace dsv41::comm;
#if !defined(DSPARK_TIMING_OFF) || !DSPARK_TIMING_OFF
        const auto started = dsv41_mode_a_profile_tick();
#endif
        auto *packet = reinterpret_cast<__gm__ const uint64_t *>(address);
        auto *request = reinterpret_cast<__gm__ int32_t *>(packet[1]);
        dcci(request, SINGLE_CACHE_LINE);
        auto *out = reinterpret_cast<__gm__ bfloat16_t *>(packet[0]) + column;
        for (int row = 0; row < count && first + row < request[1]; ++row) {
            Residual<Columns> residual;
            Row<float, Columns> sum;
            Row<bfloat16_t, Columns> value;
            TASSIGN(residual, result + row * Streams * Columns * sizeof(float));
            TASSIGN(sum, scratch);
            TASSIGN(value, scratch + Columns * sizeof(float));
            TCOLSUM(sum, residual);
            TMULS(sum, sum, 0.25f);
            TCVT(value, sum, RoundMode::CAST_RINT);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
            RowGM<bfloat16_t, Columns> dest(out + (first + row) * 3 * dsv41::comm::Width);
            TSTORE(dest, value);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
        }
#if !defined(DSPARK_TIMING_OFF) || !DSPARK_TIMING_OFF
        ticks += dsv41_mode_a_profile_tick() - started;
#endif
    }
};
#endif

enum class MeshPublish { Join, BeforeResidual };

template <int PacketRows, int PostRows>
__aicore__ __attribute__((noinline)) uint64_t mesh_resident(
    uint64_t send, uint64_t post, uint64_t normalize, int block, int role, uint64_t notice,
    uint32_t epoch, uint64_t squares, uint64_t tap = 0, MeshPublish publish = MeshPublish::Join, uint64_t next_qkv = 0)
{
    uint64_t ticks = 0;
#ifdef __DAV_VEC__
    auto* send_args = reinterpret_cast<__gm__ int64_t *>(send);
    const bool sends = role == 2 && (block & 1) == 0 && block < 28;
    if (sends)
        resident_mesh_sender(send_args, true, PacketRows, MeshGuardRows, MeshSelfSlot, block >> 1);
    auto *args = reinterpret_cast<__gm__ int64_t *>(post);
    auto *fault = mesh_data<uint32_t>(args, 15);
    if (!hc_overlap::await(notice, epoch * hc_overlap::CreditsPerEpoch)) {
        fault[block] = 0xbeef;
        dcci(fault + block, SINGLE_CACHE_LINE);
    }
    const int expected = mesh_expected(args);
    const int rank = args[11], peers = args[12], slot = mesh_slot(args, expected);
    using dsv41::data;
    dsv41::mesh_prenorm::resident::ResidentRms rms{};
    if (normalize) {
        auto *norm = reinterpret_cast<__gm__ int64_t *>(normalize);
        const bool skip_bf16 = norm[10] != 0;
        rms = {
            mesh_data<float>(args, 10), data<bfloat16_t>(norm, 2), skip_bf16 ? nullptr : data<bfloat16_t>(norm, 4),
            data<dsv41::F>(norm, 5), data<uint8_t>(norm, 6),
            static_cast<uint16_t>(*data<int32_t>(norm, 3)), *reinterpret_cast<__gm__ float *>(norm + 9),
        };
    }
    const dsv41::mesh_ub::MeshPanel panel{
        mesh_data<bfloat16_t>(args, 0), mesh_data<bfloat16_t>(args, 1),
        mesh_data<float>(args, 3), mesh_data<float>(args, 8), mesh_data<float>(args, 4),
        mesh_data<float>(args, 5), mesh_data<float>(args, 7),
        reinterpret_cast<__gm__ float *>(squares), rms, rank, peers, slot, publish == MeshPublish::BeforeResidual,
        normalize ? mesh_data<float>(args, 9) : nullptr,
        reinterpret_cast<const __gm__ int64_t *>(send_args[10]),
    };
    constexpr int RankRows = PacketRows + MeshGuardRows;
    const AcquireShard acquire{mesh_data<int32_t>(args, 2), fault, rank, peers, slot, expected, block, role - 1};
    const MeshTap capture{PacketRows == ::resident::TargetRows ? tap : 0, ticks};
    const int worker = block * 2;
    if constexpr (MeshSplitReceive) {
        constexpr int Half = PacketRows / 2;
        if (role == 1)
            dsv41::mesh_ub::run<Half, 0, RankRows, MeshSelfSlot, false, true>(
                panel, worker, acquire, capture, RetireMesh{});
        else
            dsv41::mesh_ub::run<PostRows - Half, Half, RankRows, MeshSelfSlot, true, true>(
                panel, worker, acquire, capture, RetireMesh{});
    } else {
        dsv41::mesh_ub::run<PostRows, 0, RankRows, MeshSelfSlot, true, false>(
            panel, worker + role - 1, acquire, capture, RetireMesh{});
    }
#else
    // Keep the Cube rendezvous before the next consumer reuses intra-block events.
    // Each AIV continues directly after publishing its own shard arrival.
    if constexpr (MeshSplitReceive) dsv41::mesh_ub::await_acquired_shards();
    else dsv41::mesh_ub::release_acquired_shards();
    if (next_qkv) prime_attention(next_qkv, block);
#endif
    if (publish == MeshPublish::Join) {
        join();
    }
    return ticks;
}
} // namespace resident
