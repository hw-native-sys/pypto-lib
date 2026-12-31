// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// The three independent step-entry binders share one code image. Each
// launch width selects its own descriptor layout before any tensor read.
#include <pto/pto-inst.hpp>
#include "tensor.h"
#include "intrinsic.h"
#include "dspark_width.hpp"
#include "target.hpp"
#include "schedule.hpp"
#include "schedule_vf.hpp"
#include "../source/bind_views.hpp"
#include "../draft/bind_views.hpp"

namespace {
#include "target_packet.hpp"
}

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    const int workers = get_block_num(args);
    if (workers == 7) return bind_draft_views(args);
    if (workers == 10) return bind_source_views(args);
    using namespace moe_workspace;
    constexpr int Workers = 15, Layers = 40, MaxPerLane = 3;
    if (workers != Workers) {
        trap();
        return;
    }
    const int lane = get_block_idx(args);
    auto ws = reinterpret_cast<__gm__ Tensor*>(args[16]);
    if (ws->shapes[0] != WorkspaceBytes) {
        trap();
        return;
    }
    auto raw = ws->buffer.addr + ws->start_offset;
    auto base = (raw + 511) & ~uint64_t(511);
    auto table = reinterpret_cast<__gm__ uint64_t*>(base + Lut);
    set_mask_norm();
    set_vector_mask(-1, -1);

    constexpr int RowBytes = 16 * sizeof(uint64_t);
    constexpr int RowsUb = MaxPerLane * 512;
    constexpr int PacketsUb = 2048;
    constexpr int ScheduleRowsUb = 4096;
    static_assert(RowsUb + MaxPerLane * RowBytes <= PacketsUb);
    static_assert(PacketsUb + MaxPerLane * PacketBytes <= ScheduleRowsUb);
    Tile<TileType::Vec, uint64_t, 1, MaxPerLane * 16> rows_ub;
    Tile<TileType::Vec, uint64_t, 1, MaxPerLane * (PacketBytes / 8)> packets_ub;
    Tile<TileType::Vec, uint32_t, 1, MaxPerLane * (PacketBytes / 4)> clear_packets;
    TASSIGN(rows_ub, RowsUb);
    TASSIGN(packets_ub, PacketsUb);
    TASSIGN(clear_packets, PacketsUb);
    TEXPANDS(clear_packets, uint32_t{0});

    // Distinct staging buffers let the next owner's constants issue
    // while V expands this schedule and MTE3 publishes its predecessor.
#pragma clang loop unroll(disable)
    for (int owner = lane; owner < shape::Owners; owner += Workers) {
        const int stage = owner / Workers;
        Codes codes;
        Rows rows;
        TASSIGN(codes, stage * 512);
        TASSIGN(rows, ScheduleRowsUb + stage * shape::Slots * OwnerBytes);
        TEXPANDS(rows, uint32_t{0});
        placements(owner, codes);
        PtoSetWaitFlag<PIPE_V, PIPE_S>();
        PtoSetWaitFlag<PIPE_S, PIPE_V>();
        expand_rows(codes.data(), rows.data());
        PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
        auto dst = reinterpret_cast<__gm__ uint8_t*>(base + Schedule + owner * OwnerBytes);
        pto_copy_ubuf_to_gm_align_v2(dst, reinterpret_cast<__ubuf__ uint8_t*>(rows.data()),
                                     0, shape::Slots, OwnerBytes, 0, shape::Owners * OwnerBytes, OwnerBytes);
#pragma unroll
        for (int c = 0; c < 6; ++c) st_dev(codes.GetValue(shape::Slots + c), table + c * shape::Owners + owner, 0);
    }

    // Fifteen AIVs keep all four step-entry tasks in a single 64-AIV wave
    // (7 + 32 + 10 + 15 = 64). Lanes 0..1 expand three schedule columns and
    // bind two consecutive layers; lanes 2..11 bind three; lanes 12..14 bind two.
    const int layer_count = (lane >= 2 && lane < 12) ? 3 : 2;
    const int first_layer = lane < 2 ? 2 * lane : (lane < 12 ? 3 * lane - 2 : 2 * lane + 10);
    const bool shared = args[17] == 1;
    uint64_t base_addr[16], step_bytes[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        auto t = reinterpret_cast<__gm__ Tensor*>(args[i]);
        const int size = i == 0 || i == 4 ? 2 : i <= 5 ? 4 : 1;
        const uint64_t stride = uint64_t(t->shapes[0] / Layers) * t->strides[0];
        base_addr[i] = t->buffer.addr + uint64_t(t->start_offset) * size;
        step_bytes[i] = shared ? 0 : stride * size;
    }
    PtoSetWaitFlag<PIPE_V, PIPE_S>();
#pragma clang loop unroll(disable)
    for (int s = 0; s < layer_count; ++s) {
        const uint64_t bank = shared ? 0 : uint64_t(first_layer + s);
        uint64_t weights[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            weights[i] = base_addr[i] + bank * step_bytes[i];
            rows_ub.SetValue(s * 16 + i, weights[i]);
        }
        auto ptr = [&](int i) __aicore__ { return reinterpret_cast<__gm__ uint8_t*>(weights[i]); };
        const int pkt_base = s * (PacketBytes / 8);
        auto store = [&](int i, uint64_t word) __aicore__ { packets_ub.SetValue(pkt_base + i, word); };
        fill_packet(store, reinterpret_cast<__gm__ uint8_t*>(base), ptr(5), ptr(6), ptr(7), ptr(8), ptr(9), ptr(12), ptr(13));
    }
    PtoSetWaitFlag<PIPE_S, PIPE_MTE3>();
    auto row_dst = reinterpret_cast<__gm__ uint8_t*>(raw + args[18] + first_layer * RowBytes);
    auto packet_dst = reinterpret_cast<__gm__ uint8_t*>(base + Packet + first_layer * PacketBytes);
    pto_copy_ubuf_to_gm_align_v2(row_dst, reinterpret_cast<__ubuf__ uint8_t*>(rows_ub.data()),
                                 0, 1, layer_count * RowBytes, 0, 0, 0);
    pto_copy_ubuf_to_gm_align_v2(packet_dst, reinterpret_cast<__ubuf__ uint8_t*>(packets_ub.data()),
                                 0, 1, layer_count * PacketBytes, 0, 0, 0);
    PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
    dsb(DSB_DDR);
}
