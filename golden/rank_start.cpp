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
// chip worker per process, with blocking dispatches on one base communicator.
#include <acl/acl.h>
#include <dlfcn.h>

#include <cstdio>
#include <mutex>
#include <optional>

#include "platform_comm/comm.h"
#include "platform_comm/comm_context.h"
#include "worker/runtime_c_api.h"
#include "rank_start_state.h"

namespace {
#if DEVICE_GATE
struct DeviceGateState {
    uint64_t local_base;
    uint64_t config_base;
    uint64_t lane_bytes;
};

DeviceGateState gate{};
std::mutex gate_mutex;
std::optional<golden::DeviceGateRuns<RuntimeHandle>> active_runs;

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
    const size_t lane_bytes = (arrivals + size * alignment + alignment - 1) / alignment * alignment;
    const size_t bytes = lane_bytes * golden::kDeviceGateSlots;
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
    const uint64_t local = ctx.windowsIn[rank];
    // All ranks finish comm_init before the parent can submit any chip work.
    if (aclrtMemset(reinterpret_cast<void *>(local), bytes, 0, bytes) != ACL_SUCCESS) return false;
    for (uint64_t slot = 0; slot < golden::kDeviceGateSlots; ++slot) {
        Config config{{rank, size, arrivals}, {}};
        for (uint32_t i = 0; i < size; ++i) config.windows[i] = ctx.windowsIn[i] + slot * lane_bytes;
        const uint64_t address = local + slot * lane_bytes + CALENDAR_START_GATE_CONFIG_OFFSET;
        if (aclrtMemcpy(reinterpret_cast<void *>(address), sizeof(config), &config, sizeof(config),
                        ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) return false;
    }
    gate = {local, local + CALENDAR_START_GATE_CONFIG_OFFSET, lane_bytes};
    active_runs.emplace(local, lane_bytes);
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
    std::lock_guard<std::mutex> lock(gate_mutex);
    golden::DeviceGateRun run{};
    if (!gate.local_base || !descriptor || !active_runs || !active_runs->candidate(runtime, &run))
        return PTO_RUNTIME_ERR_INVALID_STATE;
    const CalendarStartGate next{
        run.local_address,
        gate.config_base + (run.local_address - gate.local_base),
        run.epoch,
    };
    const int rc = simpler_prepare_run_with_calendar_start_gate(
        ctx, runtime, callable_id, args, config, descriptor, &next);
    if (rc == 0 && !active_runs->commit(runtime, run)) return PTO_RUNTIME_ERR_INTERNAL;
    return rc;
}

extern "C" int simpler_finalize_run_with_delivery(DeviceContextHandle ctx, RuntimeHandle runtime, int deliver) {
    static auto finalize = reinterpret_cast<decltype(&simpler_finalize_run_with_delivery)>(
        dlsym(RTLD_NEXT, "simpler_finalize_run_with_delivery"));
    if (!finalize) return PTO_RUNTIME_ERR_INTERNAL;
    golden::DeviceGateRun run{};
    {
        std::lock_guard<std::mutex> lock(gate_mutex);
        if (!active_runs || !active_runs->find(runtime, &run)) return PTO_RUNTIME_ERR_INVALID_STATE;
    }
    const int rc = finalize(ctx, runtime, deliver);
    if (rc != 0) return rc;
    if (!deliver) {
        std::lock_guard<std::mutex> lock(gate_mutex);
        active_runs->retire(runtime);
        return rc;
    }
    // Verify the completed epoch outside the measured kernel window. A stale
    // signal or a launch path bypassing prepare must never yield a timing.
    uint64_t result[2]{};
    const auto *address = reinterpret_cast<void *>(run.local_address + CALENDAR_START_GATE_RESULT_OFFSET);
    const bool completed = copy_from_device_ctx(ctx, result, address, sizeof(result)) == 0 &&
                           result[0] == run.epoch && result[1] == run.epoch;
    {
        std::lock_guard<std::mutex> lock(gate_mutex);
        active_runs->retire(runtime);
    }
    if (!completed) {
        std::fprintf(stderr, "[golden] missing device start gate completion for epoch %lu\n", run.epoch);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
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
