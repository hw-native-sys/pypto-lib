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

// The HCCL stream barrier uses one chip worker per process, with blocking
// dispatches on one base communicator.
#include <acl/acl.h>
#include <dlfcn.h>

#include <cstdio>

#include "platform_comm/comm.h"
#include "platform_comm/comm_context.h"
#include "worker/runtime_c_api.h"

namespace {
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
}  // namespace

extern "C" CommHandle comm_init(int rank, int size, void *stream, const char *rootinfo) {
    auto init = reinterpret_cast<decltype(&comm_init)>(dlsym(RTLD_NEXT, "comm_init"));
    if (!init || size < 2 || size > static_cast<int>(COMM_MAX_RANK_NUM)) return nullptr;
    if (!stream || gate.comm) return nullptr;
    gate.comm = init(rank, size, stream, rootinfo);
    gate.release = stream;
    return gate.comm;
}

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
