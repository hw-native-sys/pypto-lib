/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */

// Simpler exposes its launch barriers through the native API only. Golden uses one
// chip worker per process, with ordered dispatches on one base communicator.
#include <acl/acl.h>
#include <dlfcn.h>

#include <cstdio>

#include "platform_comm/comm.h"
#include "platform_comm/comm_context.h"
#include "worker/runtime_c_api.h"

namespace {
#if DEVICE_GATE
// Peers must choose the same record even when their local lease indices
// differ. A pipelined entry submits one chip call per rank and run.
struct GateRecord {
    CalendarStartGate gate{};
    RuntimeHandle owner{};
};
constexpr size_t kGateCount = PIPELINED ? 2 : 1;
GateRecord gates[kGateCount];

// Model buffers live in dynamic CommDomains. The base pool is private to the
// worker, survives domain resets, and is reclaimed on worker teardown.
bool init_gate(CommHandle comm, uint32_t rank, uint32_t size) {
    constexpr size_t alignment = CALENDAR_START_GATE_ALIGNMENT;
    struct Config {
        CalendarStartGateConfig header;
        uint64_t windows[CALENDAR_START_GATE_MAX_RANKS];
    };
    static_assert(offsetof(Config, windows) == sizeof(CalendarStartGateConfig));
    constexpr size_t arrivals = (CALENDAR_START_GATE_CONFIG_OFFSET + sizeof(Config) + alignment - 1)
                               / alignment * alignment;
    const size_t stride = arrivals + size * alignment;
    const size_t bytes = kGateCount * stride;
    uint64_t device_ctx = 0;
    CommContext ctx{};
    if (comm_alloc_windows(comm, bytes, &device_ctx) != 0 ||
        aclrtMemcpy(&ctx, sizeof(ctx), reinterpret_cast<void *>(device_ctx), sizeof(ctx),
                    ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS ||
        ctx.rankId != rank || ctx.rankNum != size || ctx.winSize < bytes) {
        return false;
    }
    for (uint32_t i = 0; i < size; ++i) {
        if (!ctx.windowsIn[i] || ctx.windowsIn[i] % alignment != 0) return false;
    }
    if (aclrtMemset(reinterpret_cast<void *>(ctx.windowsIn[rank]), bytes, 0, bytes) != ACL_SUCCESS)
        return false;
    for (size_t slot = 0; slot < kGateCount; ++slot) {
        Config config{{rank, size, arrivals}, {}};
        for (uint32_t i = 0; i < size; ++i) {
            config.windows[i] = ctx.windowsIn[i] + slot * stride;
        }
        const auto local = config.windows[rank];
        const auto address = local + CALENDAR_START_GATE_CONFIG_OFFSET;
        if (aclrtMemcpy(reinterpret_cast<void *>(address), sizeof(config), &config, sizeof(config),
                        ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) return false;
        gates[slot] = {{local, address, 0}, nullptr};
    }
    return true;
}
#else
// The worker owns the HCCL stream. The caller stream and notify belong to
// this adapter and survive across the worker's blocking dispatches.
struct StreamGate {
    CommHandle comm;
    aclrtStream release;
    aclrtStream caller;
    aclrtNotify ready;
};
StreamGate gate{};
constexpr int kGateTimeoutMs = 30000;
#endif
}  // namespace

extern "C" CommHandle comm_init(int rank, int size, void *stream, const char *rootinfo) {
    auto init = reinterpret_cast<decltype(&comm_init)>(dlsym(RTLD_NEXT, "comm_init"));
    if (!init || size < 2 || size > static_cast<int>(COMM_MAX_RANK_NUM)) return nullptr;
#if DEVICE_GATE
    aclrtContext context{};
    if (aclrtGetCurrentContext(&context) != ACL_SUCCESS) return nullptr;
    CommHandle comm = init(rank, size, stream, rootinfo);
    if (!comm) return nullptr;
    if (aclrtSetCurrentContext(context) != ACL_SUCCESS || !init_gate(comm, rank, size)) {
        std::fprintf(stderr, "[golden] rank %d failed to initialize the start gate\n", rank);
        // Peers may still be initializing. A unilateral collective destroy
        // would block the parent waiting for the remaining init replies.
        comm_notify_cleanup_failed(comm);
        return nullptr;
    }
    return comm;
#else
    if (!stream || gate.comm) return nullptr;
    gate.comm = init(rank, size, stream, rootinfo);
    gate.release = stream;
    return gate.comm;
#endif
}

#if DEVICE_GATE
extern "C" int simpler_prepare_run(DeviceContextHandle ctx, RuntimeHandle runtime, int32_t callable_id,
                                   const void *args, const CallConfig *config, const NativeRunDescriptor *descriptor) {
    if (!descriptor || !runtime) return PTO_RUNTIME_ERR_INVALID_STATE;
    auto &record = gates[descriptor->run_id % kGateCount];
    if (!record.gate.local_address || record.owner) return PTO_RUNTIME_ERR_INVALID_STATE;
    auto next = record.gate;
    next.epoch = PIPELINED ? descriptor->run_id : next.epoch + 1;
    if (!next.epoch) return PTO_RUNTIME_ERR_INVALID_STATE;
    const int rc = simpler_prepare_run_with_calendar_start_gate(
        ctx, runtime, callable_id, args, config, descriptor, &next);
    // Only a successful prepare owns the record. Retries use the same epoch.
    if (rc == 0) record = {next, runtime};
    return rc;
}

extern "C" int simpler_finalize_run_with_delivery(DeviceContextHandle ctx, RuntimeHandle runtime, int deliver) {
    static auto finalize = reinterpret_cast<decltype(&simpler_finalize_run_with_delivery)>(
        dlsym(RTLD_NEXT, "simpler_finalize_run_with_delivery"));
    if (!finalize) return PTO_RUNTIME_ERR_INTERNAL;
    const int rc = finalize(ctx, runtime, deliver);
    if (rc != 0) return rc;
    GateRecord *record = nullptr;
    for (auto &item : gates) {
        if (item.owner == runtime) record = &item;
    }
    if (!record) return deliver ? PTO_RUNTIME_ERR_INVALID_STATE : rc;
    const auto gate = record->gate;
    if (!deliver) {
        record->owner = nullptr;
        return rc;
    }
    // Verify the completed epoch outside the measured kernel window. A stale
    // signal or a launch path bypassing prepare must never yield a timing.
    uint64_t result[2]{};
    const auto *address = reinterpret_cast<void *>(gate.local_address + CALENDAR_START_GATE_RESULT_OFFSET);
    if (copy_from_device_ctx(ctx, result, address, sizeof(result)) != 0 ||
        !gate.epoch || result[0] != gate.epoch || result[1] != gate.epoch) {
        std::fprintf(stderr, "[golden] missing device start gate completion for epoch %lu\n", gate.epoch);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    record->owner = nullptr;
    return 0;
}
#else
// A joined successor would bypass simpler_launch_run and could consume the
// next dispatch's signal before the previous one has completed.
extern "C" int supports_joined_native_launch_ctx(DeviceContextHandle) { return 0; }

extern "C" int simpler_launch_run(DeviceContextHandle ctx, RuntimeHandle runtime) {
    if (!gate.comm || !runtime) return PTO_RUNTIME_ERR_INVALID_STATE;
    aclrtContext context{};
    if (aclrtGetCurrentContext(&context) != ACL_SUCCESS) return PTO_RUNTIME_ERR_INVALID_STATE;
    if ((!gate.caller && aclrtCreateStream(&gate.caller) != ACL_SUCCESS) ||
        (!gate.ready && aclrtCreateNotify(&gate.ready, 0) != ACL_SUCCESS) ||
        aclrtWaitAndResetNotify(gate.ready, gate.caller, kGateTimeoutMs) != ACL_SUCCESS) {
        std::fprintf(stderr, "[golden] failed to arm the rank start gate\n");
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    // Simpler orders both AICPU and AICore after the caller stream's wait.
    // Only join the collective once both launches have been enqueued. Record
    // on HCCL's own stream so even an asynchronous barrier precedes release.
    const int rc = simpler_launch_run_on_stream(ctx, runtime, gate.caller, nullptr);
    const int barrier = rc == 0 ? comm_barrier(gate.comm) : 0;
    // HCCL can change this thread's ACL context. Also release a failed
    // attempt's local wait so teardown and diagnostic retries can drain it.
    if (aclrtSetCurrentContext(context) != ACL_SUCCESS ||
        aclrtRecordNotify(gate.ready, gate.release) != ACL_SUCCESS || barrier != 0) {
        std::fprintf(stderr, "[golden] failed to release the rank start gate (barrier=%d)\n", barrier);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    if (rc == SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL &&
        aclrtSynchronizeStreamWithTimeout(gate.caller, kGateTimeoutMs) != ACL_SUCCESS) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    return rc;
}

extern "C" int comm_destroy(CommHandle comm) {
    auto destroy = reinterpret_cast<decltype(&comm_destroy)>(dlsym(RTLD_NEXT, "comm_destroy"));
    if (!destroy) return PTO_RUNTIME_ERR_INTERNAL;
    if (comm == gate.comm) {
        if (gate.caller && aclrtDestroyStream(gate.caller) != ACL_SUCCESS) {
            return COMM_RECLAMATION_UNCONFIRMED;
        }
        gate.caller = nullptr;
        if (gate.ready && aclrtDestroyNotify(gate.ready) != ACL_SUCCESS) {
            return COMM_RECLAMATION_UNCONFIRMED;
        }
        gate = {};
    }
    return destroy(comm);
}
#endif
