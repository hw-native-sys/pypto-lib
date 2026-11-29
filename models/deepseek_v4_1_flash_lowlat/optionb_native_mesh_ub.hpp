// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "kernels/optionb_mesh_ub.hpp"

namespace optionb {
#ifdef __DAV_CUBE__
__aicore__ inline void prime_attention(uint64_t packet, int block);
#endif
#ifdef __DAV_VEC__
struct AcquireShard {
    __gm__ int32_t *flags;
    __gm__ uint32_t *fault;
    int rank, peers, slot, expected, block, side;

    __aicore__ inline void operator()() const
    {
        const uint64_t deadline = get_sys_cnt() + 8000000;
        unsigned pending = ((1u << peers) - 1u) & ~(1u << rank);
        while (pending != 0 && get_sys_cnt() < deadline) {
            for (int peer = 0; peer < peers; ++peer) {
                const unsigned bit = 1u << peer;
                if (!(pending & bit)) continue;
                auto *flag = flags + ((slot * 3 + side) * peers + peer) * dsv41::comm::SignalPitch;
                dcci(flag, SINGLE_CACHE_LINE);
                if (*reinterpret_cast<__gm__ volatile int32_t *>(flag) == expected) pending &= ~bit;
            }
        }
        if (pending) {
            auto *status = fault + block;
            *status = pending;
            dcci(status, SINGLE_CACHE_LINE);
        }
        dsv41::mesh_ub::publish_acquired_shard();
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

struct JoinMesh {
    const int worker;
    const uint64_t tap;
    uint64_t &ticks;

    template <int Columns>
    __aicore__ inline void capture(int column) const
    {
        using namespace pto;
        using namespace dsv41::comm;
        constexpr int Rows = 6, Width = 5120;
        // These offsets locate the live residual tile named Result in process_mesh_panel.
        using Bank = PostBank<bfloat16_t, Columns>;
        constexpr int Result = Rows * (Bank::Bytes + Columns * sizeof(float) + 3 * 32);
        constexpr int Temp = Result + Rows * Streams * Columns * sizeof(float);
        auto *packet = reinterpret_cast<__gm__ const uint64_t *>(tap);
        auto *request = reinterpret_cast<__gm__ int32_t *>(packet[1]);
        dcci(request, SINGLE_CACHE_LINE);
        auto *out = reinterpret_cast<__gm__ bfloat16_t *>(packet[0]) + column;
        for (int row = 0; row < Rows && row < request[1]; ++row) {
            Residual<Columns> residual;
            Row<float, Columns> sum;
            Row<bfloat16_t, Columns> value;
            TASSIGN(residual, Result + row * Streams * Columns * sizeof(float));
            TASSIGN(sum, Temp);
            TASSIGN(value, Temp + Columns * sizeof(float));
            TCOLSUM(sum, residual);
            TMULS(sum, sum, 0.25f);
            TCVT(value, sum, RoundMode::CAST_RINT);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
            RowGM<bfloat16_t, Columns> dest(out + row * 3 * Width);
            TSTORE(dest, value);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
        }
    }

    __aicore__ inline void operator()() const
    {
        if (tap) {
            const auto started = get_sys_cnt();
            const int column = (worker / 4 * 5 + worker % 4) * 64;
            if (worker % 4 == 3) capture<128>(column);
            else capture<64>(column);
            ticks = get_sys_cnt() - started;
        }
        pto::SYNCALL<pto::SyncCoreType::AIVOnly>();
    }
};
#endif

enum class MeshPublish { Join, AfterResidual, BeforeResidual };

__aicore__ __attribute__((noinline)) uint64_t mesh_resident(
    uint64_t send, uint64_t post, uint64_t normalize, int block, int role, uint64_t notice,
    uint32_t epoch, uint64_t squares, uint64_t tap = 0, MeshPublish publish = MeshPublish::Join, uint64_t next_qkv = 0)
{
    uint64_t ticks = 0;
#ifdef __DAV_VEC__
    if (role == 2 && block < 14)
        optionb_mesh_sender(reinterpret_cast<__gm__ int64_t *>(send), true);
    auto *args = reinterpret_cast<__gm__ int64_t *>(post);
    auto *fault = mesh_data<uint32_t>(args, 15);
    if (!hc_overlap::await(notice, epoch * hc_overlap::CreditsPerEpoch)) {
        fault[block] = 0xbeef;
        dcci(fault + block, SINGLE_CACHE_LINE);
    }
    auto *base = mesh_data<int32_t>(args, 6);
    dcci(base, SINGLE_CACHE_LINE);
    const int expected = base[0] + args[14];
    const int rank = args[11], peers = args[12], slot = (expected - 1) % args[16];
    using dsv41::data;
    dsv41::mesh_prenorm::resident::ResidentRms rms{};
    if (normalize) {
        auto *norm = reinterpret_cast<__gm__ int64_t *>(normalize);
        rms = {
            mesh_data<float>(args, 10), data<bfloat16_t>(norm, 2), data<bfloat16_t>(norm, 4),
            data<dsv41::F>(norm, 5), data<uint8_t>(norm, 6),
            static_cast<uint16_t>(*data<int32_t>(norm, 3)), *reinterpret_cast<__gm__ float *>(norm + 9),
        };
    }
    const dsv41::mesh_ub::MeshPanel panel{
        mesh_data<bfloat16_t>(args, 0), mesh_data<bfloat16_t>(args, 1),
        mesh_data<float>(args, 3), mesh_data<float>(args, 8), mesh_data<float>(args, 4),
        mesh_data<float>(args, 5), mesh_data<float>(args, 7),
        reinterpret_cast<__gm__ float *>(squares), rms, rank, peers, slot, publish == MeshPublish::BeforeResidual,
    };
    const int worker = block * 2 + role - 1;
    // The split post and contraction share this partial join and scale-pair mapping.
    dsv41::mesh_ub::run(panel, worker, nullptr,
        AcquireShard{mesh_data<int32_t>(args, 2), fault, rank, peers, slot, expected, block, role - 1},
        JoinMesh{worker, tap, ticks}, RetireMesh{});
#else
    dsv41::mesh_ub::release_acquired_shards();
#ifdef DSPARK_OPTIONB_LATE_WEIGHT
    if (next_qkv) prime_attention(next_qkv, block);
#endif
#endif
    if (publish == MeshPublish::AfterResidual) {
#ifdef __DAV_VEC__
        dsv41::mesh_publication::publish_rms();
#endif
    } else if (publish == MeshPublish::Join) {
        join();
    }
    return ticks;
}
} // namespace optionb
