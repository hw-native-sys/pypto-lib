// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include <pto/pto-inst.hpp>
#include "resident_native_device.hpp"
#include "resident_native_target.hpp"

extern "C" __global__ AICORE void DsparkResidentSegment(__gm__ const resident::SegmentPacket *args)
{
#ifdef __CCE_AICORE__
#ifdef __DAV_VEC__
    const int role = 1 + get_subblockid();
#else
    constexpr int role = 0;
#endif
    if (args->version == resident::TargetVersion) {
        resident::run_target(reinterpret_cast<__gm__ const resident::TargetPacket *>(args), get_block_idx(), role);
    } else if (args->version == resident::CompactTargetVersion) {
        const auto *packet = reinterpret_cast<__gm__ const resident::CompactTargetPacket *>(args);
        resident::run_target(&packet->target, get_block_idx(), role, packet->decode_receipt);
    } else if (args->version == resident::DecodeTargetVersion) {
        const auto *packet = reinterpret_cast<__gm__ const resident::DecodeTargetPacket *>(args);
        resident::run_target(&packet->compact.target, get_block_idx(), role, packet->compact.decode_receipt, packet->upload_flag);
    } else if (args->version == 2) {
        resident::run_segment(args, get_block_idx(), role);
    }
#endif
}

extern "C" void launch_resident_cycle(const resident::SegmentPacket *args, void *stream)
{
    DsparkResidentSegment<<<32, nullptr, stream>>>(args);
}

#ifdef __DAV_VEC__
namespace {
__aicore__ inline void publish_dispatch_receipt(__gm__ resident::DecodeReceipt *receipt,
                                                __gm__ resident::DispatchSlot *slot, uint32_t sequence)
{
    using Payload = pto::Tile<pto::TileType::Vec, int32_t, 1, 32>;
    using Notice = pto::Tile<pto::TileType::Vec, int32_t, 1, 16>;
    Payload data;
    Notice notice;
    TASSIGN(data, 0);
    TASSIGN(notice, sizeof(resident::DecodeReceipt));
    dsv41::GM<int32_t, 1, 32> from(reinterpret_cast<__gm__ int32_t *>(receipt));
    dsv41::GM<int32_t, 1, 32> to(reinterpret_cast<__gm__ int32_t *>(&slot->receipt));
    dsv41::GM<int32_t, 1, 16> ready(reinterpret_cast<__gm__ int32_t *>(&slot->sequence));
    TLOAD(data, from);
    TEXPANDS(notice, static_cast<int32_t>(sequence));
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    TSTORE(to, data);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    dsb(DSB_DDR);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    TSTORE(ready, notice);
    pipe_barrier(PIPE_MTE3);
    dsb(DSB_DDR);
}
} // namespace
#endif

extern "C" __global__ AICORE void DsparkResidentDispatch(__gm__ const resident::DecodeTargetPacket *packet,
                                                        __gm__ resident::DispatchSlot *slots,
                                                        uint32_t first, int32_t limit)
{
#ifdef __CCE_AICORE__
#ifdef __DAV_VEC__
    const int role = 1 + get_subblockid();
#else
    constexpr int role = 0;
#endif
    const int cluster = get_block_idx();
    const auto receipt = packet->compact.decode_receipt;
    const auto flag = packet->upload_flag;
    auto *out = resident::pointer<resident::DecodeReceipt>(receipt);
    for (int cycle = 0; cycle < resident::DispatchBatch; ++cycle) {
        resident::run_target<true>(&packet->compact.target, cluster, role, receipt, flag);
        resident::join();
#ifdef __DAV_VEC__
        if (role == 1 && cluster == 0) {
            const uint32_t sequence = first + cycle;
            publish_dispatch_receipt(out, slots + (sequence - 1) % 2, sequence);
        }
#endif
        const auto next = static_cast<uint64_t>(__builtin_cce_ld_dev(
            reinterpret_cast<__gm__ uint64_t *>(&out->live), 0));
        const auto accepted = static_cast<int32_t>(__builtin_cce_ld_dev(
            reinterpret_cast<__gm__ uint32_t *>(&out->accepted), 0));
        if (!static_cast<uint32_t>(next) || accepted < 1 || static_cast<int32_t>(next >> 32) >= limit) break;
    }
#endif
}

extern "C" void launch_resident_dispatch(const resident::SegmentPacket *packet, void *stream,
                                        void *slots, uint32_t first, int32_t limit)
{
    const auto *target = reinterpret_cast<const resident::DecodeTargetPacket *>(packet);
    DsparkResidentDispatch<<<32, nullptr, stream>>>(target, static_cast<resident::DispatchSlot *>(slots), first, limit);
}
