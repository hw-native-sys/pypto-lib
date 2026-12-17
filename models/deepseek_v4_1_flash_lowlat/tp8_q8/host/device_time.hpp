// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
// Record the duration of one already prepared device graph on its own
// stream. Natural request timing never creates or records these events.
class DeviceClock {
    aclrtEvent first = nullptr, last = nullptr;
    std::ofstream trace;
    bool active = false;
    bool ok(int rc, const char *op) {
        if (!rc)
            return true;
        std::fprintf(stderr, "No device event measurement for %s, status %d\n", op, rc);
        active = false;
        return false;
    }

  public:
    DeviceClock() = default;
    DeviceClock(const DeviceClock &) = delete;
    void open(const path &folder) {
        if (!ok(aclrtCreateEventWithFlag(&first, ACL_EVENT_TIME_LINE), "create start") ||
            !ok(aclrtCreateEventWithFlag(&last, ACL_EVENT_TIME_LINE), "create end"))
            return;
        trace.open(folder / "device.tsv");
        trace.precision(10);
        active = true;
    }
    void begin(Bound &op) {
        if (active)
            ok(aclrtRecordEvent(first, op.env.stream), "start");
    }
    void finish(Bound &op) {
        if (active)
            ok(aclrtRecordEvent(last, op.env.stream), "end");
    }
    void observe(int request, int ordinal) {
        if (!active)
            return;
        // The caller already synchronized the stream. Do not synchronize
        // here or in any recovery transaction.
        float ms = 0.f;
        if (ok(aclrtEventElapsedTime(&ms, first, last), "elapsed"))
            trace << request << " " << ordinal << " " << double(ms) * 1000. << "\n";
    }
    ~DeviceClock() {
        if (last)
            aclrtDestroyEvent(last);
        if (first)
            aclrtDestroyEvent(first);
    }
};
