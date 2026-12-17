// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include "hbg.hpp"
#include <thread>
#include <array>
#include <sys/mman.h>
namespace host {
constexpr int MaxReceipts = 8;
// A single page per request, allocated only for rank zero. The device
// writes to it after all input, draft and communication state has committed.
class Mailbox {
    uint32_t *cpu = nullptr;
    void *dev = nullptr;
    static constexpr size_t N = 4096;

  public:
    void open(int device) {
        if (cpu)
            throw std::logic_error("mailbox already open");
        aclrtHostMemMapCapability capability{};
        CHECK(aclrtHostMemMapCapabilities(device, ACL_RT_HAC_TYPE_AIV, &capability));
        if (capability != ACL_RT_HOST_MEM_MAP_SUPPORTED)
            throw std::runtime_error("AIV mapping of host memory is unavailable");
        auto mem = mmap(nullptr, N, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mem == MAP_FAILED)
            throw std::runtime_error("shared receipt memory");
        cpu = (uint32_t *)mem;
        std::memset(cpu, 0, N);
        CHECK(aclrtHostRegister(cpu, N, ACL_HOST_REGISTER_MAPPED, &dev));
        if (!dev)
            throw std::runtime_error("mailbox register returned null");
    }
    void *address() const { return dev; }
    void reset() {
        // Caller has synchronized the previous graph and all ranks.
        if (cpu)
            std::memset(cpu, 0, N);
    }
    void close() {
        if (!cpu)
            return;
        if (dev)
            CHECK(aclrtHostUnregister(cpu));
        if (munmap(cpu, N))
            throw std::runtime_error("receipt memory release");
        dev = nullptr;
        cpu = nullptr;
    }
    int32_t wait(int row, int32_t prev, int32_t *ids, int32_t *n, bool active = false) const {
        static_assert(MaxReceipts * 128 <= N);
        if (!cpu || row < 0 || row >= MaxReceipts)
            throw std::logic_error("mailbox index");
        auto p = reinterpret_cast<uint64_t *>(cpu + 32 * row);
        int64_t stop = time_ns() + 15000000000LL;
        auto read = [&](int id, uint32_t previous) {
            for (uint32_t spin = 1;; spin++) {
                uint64_t current = __atomic_load_n(p + id, __ATOMIC_ACQUIRE);
                if (uint32_t(current >> 32) > previous)
                    return current;
                if (!(spin & 4095)) {
                    if (time_ns() >= stop)
                        throw std::runtime_error("timed out waiting for committed tokens");
                    if (!active)
                        std::this_thread::yield();
                }
            }
        };
        uint64_t item = read(8, uint32_t(prev));
        const uint32_t tag = uint32_t(item >> 32);
        *n = int32_t(item);
        for (int j = 0; j < 8; ++j) {
            uint64_t value = read(j, uint32_t(prev));
            if (uint32_t(value >> 32) != tag)
                throw std::runtime_error("inconsistent token tags");
            ids[j] = int32_t(value);
        }
        return int32_t(tag);
    }
};
} // namespace host
