// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "optionb_host_engram.hpp"
#include "optionb_native_device.hpp"
#include "optionb_native_target.hpp"
#include "percounter_launch_barrier.h"
#include "tensor.h"

#include <cstdio>
#include <time.h>

extern "C" void launch_optionb_cycle(const optionb::SegmentPacket *, void *);

extern "C" uint64_t align_and_launch(int device, const optionb::SegmentPacket *args, void *stream)
{
    if (!simpler::a5::wait_for_percounter_launch_group(device)) {
        return 0;
    }
    timespec now{};
    clock_gettime(CLOCK_MONOTONIC, &now);
    launch_optionb_cycle(args, stream);
    return static_cast<uint64_t>(now.tv_sec) * 1000000000 + now.tv_nsec;
}

extern "C" uint64_t abi_tensor_size()
{
    return sizeof(Tensor);
}

extern "C" int native_mesh_partials()
{
#ifdef DSPARK_OPTIONB_UB_MESH
    return 64;
#else
    return 32;
#endif
}

extern "C" int native_target_packet_version()
{
    return optionb::TargetVersion;
}

extern "C" void fill_tensor_layout(
    Tensor *descriptor, uint64_t address, const uint32_t *shape, uint32_t dims, uint8_t dtype)
{
    *descriptor = simpler::hbg::make_tensor_external(reinterpret_cast<void *>(address), shape, dims,
                                                     static_cast<DataType>(dtype));
}


#include <acl/acl.h>
#include <rt_external_device.h>

extern "C" int make_hc_notice(aclrtCntNotify *handle, uint64_t *address, uint32_t *id)
{
    int rc = aclrtCntNotifyCreate(handle, 0);
    if (rc != 0) return rc;
    rc = aclrtCntNotifyGetId(*handle, id);
    if (rc == 0) {
        rtDevResInfo mapping{0, RT_PROCESS_CP1, RT_RES_TYPE_STARS_CNT_NOTIFY_RECORD, 0, *id};
        uint32_t bytes = 0;
        rtDevResAddrInfo info{address, &bytes};
        rc = rtGetDevResAddress(&mapping, &info);
        if (rc == 0 && (*address == 0 || (*address & 31) != 0 || bytes < 4)) {
            rtReleaseDevResAddress(&mapping);
            rc = -1;
        }
    }
    if (rc != 0) {
        aclrtCntNotifyDestroy(*handle);
        *handle = nullptr;
    }
    return rc;
}

extern "C" int reset_hc_notice(aclrtCntNotify handle, aclrtStream stream)
{
    return aclrtCntNotifyReset(handle, stream);
}

extern "C" int free_hc_notice(aclrtCntNotify handle, uint32_t id)
{
    rtDevResInfo mapping{0, RT_PROCESS_CP1, RT_RES_TYPE_STARS_CNT_NOTIFY_RECORD, 0, id};
    const int rc = rtReleaseDevResAddress(&mapping);
    const int destroy = aclrtCntNotifyDestroy(handle);
    return rc != 0 ? rc : destroy;
}

extern "C" void *open_host_engram(const optionb::host::TableSpan *tables, const int64_t *vocabulary,
                                 const int64_t *multipliers, const int64_t *buckets, int64_t pad)
{
    try {
        return new optionb::host::Engram(tables, vocabulary, multipliers, buckets, pad);
    } catch (const std::exception &error) {
        fprintf(stderr, "Native Engram: %s\n", error.what());
        return nullptr;
    }
}

extern "C" void close_host_engram(optionb::host::Engram *engram)
{
    delete engram;
}

extern "C" int gather_host_engram(const optionb::host::Engram *engram, const int32_t *tokens, int rows,
                                  const int32_t *prior, int prior_count, uint8_t *output, uint64_t *hashes)
{
    return engram->gather(tokens, rows, prior, prior_count, output, hashes) ? 0 : -1;
}

namespace {
struct HostCycle {
    uint8_t *engram = nullptr;
    optionb::DecodeReceipt *receipt = nullptr;

    ~HostCycle()
    {
        if (receipt) aclrtFreeHost(receipt);
        if (engram) aclrtFreeHost(engram);
    }
};

struct HostDecodeSample {
    optionb::DecodeReceipt device;
    uint64_t gather_ns;
    uint64_t upload_and_align_ns;
    uint64_t launch_to_readback_ns;
};
static_assert(sizeof(HostDecodeSample) == 88);

uint64_t monotonic_ns()
{
    timespec now{};
    clock_gettime(CLOCK_MONOTONIC, &now);
    return static_cast<uint64_t>(now.tv_sec) * 1000000000 + now.tv_nsec;
}
} // namespace

extern "C" void *open_host_cycle()
{
    auto cycle = std::make_unique<HostCycle>();
    void *engram;
    if (aclrtMallocHost(&engram, optionb::host::Banks * optionb::host::BankBytes)) return nullptr;
    cycle->engram = static_cast<uint8_t *>(engram);
    void *receipt;
    if (aclrtMallocHost(&receipt, sizeof(optionb::DecodeReceipt))) return nullptr;
    cycle->receipt = static_cast<optionb::DecodeReceipt *>(receipt);
    return cycle.release();
}

extern "C" void close_host_cycle(HostCycle *cycle)
{
    delete cycle;
}

extern "C" int stage_native_engram(HostCycle *cycle, const optionb::host::Engram *engram,
                                   const int32_t *tokens, int rows, const int32_t *prior, int prior_count,
                                   void *device_engram)
{
    constexpr int Bytes = optionb::host::Banks * optionb::host::BankBytes;
    if (!engram->gather(tokens, rows, prior, prior_count, cycle->engram, nullptr)) return -1;
    return aclrtMemcpy(device_engram, Bytes, cycle->engram, Bytes, ACL_MEMCPY_HOST_TO_DEVICE);
}

extern "C" int run_native_decode(
    HostCycle *cycle, const optionb::host::Engram *engram, int device, const optionb::SegmentPacket *packet,
    aclrtStream stream, void *device_engram, const void *device_receipt, int32_t position, int32_t anchor, int32_t eos,
    const int32_t *initial_history, int budget, int32_t *output, int *emitted, HostDecodeSample *samples, int *cycles)
{
    using namespace optionb::host;
    constexpr int Bytes = Banks * BankBytes;
    if (position < 0 || budget < 0 || (eos >= Vocabulary)) return -2;
    std::array<int32_t, History> prior{};
    int prior_count = std::min(position, History);
    std::copy_n(initial_history, prior_count, prior.begin());
    if (anchor == eos && budget > 0) {
        output[(*emitted)++] = eos;
        return 0;
    }

    optionb::DecodeReceipt next{};
    next.position = position;
    next.anchor = anchor;
    next.live = 1;
    while (next.live && *emitted < budget) {
        const auto begin = monotonic_ns();
        const int rows = std::min({next.count + 1, ProbeRows, budget - *emitted});
        std::array<int32_t, ProbeRows> tokens;
        tokens[0] = next.anchor;
        std::copy_n(next.pending, rows - 1, tokens.begin() + 1);
        if (!engram->gather(tokens.data(), rows, prior.data(), prior_count, cycle->engram, nullptr)) return -1;
        const auto staged = monotonic_ns();

        if (!simpler::a5::wait_for_percounter_launch_group(device)) return -3;
        int status = aclrtMemcpyAsync(device_engram, Bytes, cycle->engram, Bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream);
        if (status) return status;
        const auto launched = monotonic_ns();
        launch_optionb_cycle(packet, stream);
        const int copy = aclrtMemcpyAsync(cycle->receipt, sizeof(next), device_receipt, sizeof(next),
                                         ACL_MEMCPY_DEVICE_TO_HOST, stream);
        // Drain any successfully queued command before the pinned arena can be reused or freed.
        status = aclrtSynchronizeStreamWithTimeout(stream, 12000);
        if (copy || status) return copy ? copy : status;
        const auto done = monotonic_ns();

        const auto previous_position = next.position;
        next = *cycle->receipt;
        if (next.accepted < 1 || next.accepted > rows || next.position != previous_position + next.accepted
            || next.count < 0 || next.count > ProbeRows - 1 || next.device_end < next.device_begin)
            return -4;
        samples[(*cycles)++] = {next, staged - begin, launched - staged, done - launched};
        std::copy_n(tokens.begin(), next.accepted, output + *emitted);
        *emitted += next.accepted;
        if (!next.live && next.anchor == eos && output[*emitted - 1] != eos && *emitted < budget)
            output[(*emitted)++] = eos;

        const int retained = std::min(prior_count, std::max(0, History - next.accepted));
        for (int i = 0; i < retained; ++i) prior[i] = prior[prior_count - retained + i];
        const int append = std::min(next.accepted, History);
        std::copy_n(tokens.begin() + next.accepted - append, append, prior.begin() + retained);
        prior_count = retained + append;
    }
    return 0;
}
