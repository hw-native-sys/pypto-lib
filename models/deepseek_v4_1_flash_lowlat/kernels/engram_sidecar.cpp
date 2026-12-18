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

#include "aicore/sidecar_device_a5.h"
#include "common/platform_config.h"
#include "tensor.h"

namespace {
using simpler::A5SidecarDevice;
using simpler::A5SidecarMemory;

constexpr int64_t kSubmit = 2;
constexpr int64_t kStatusOffset = 30;
constexpr uint64_t kTimeout = PLATFORM_PROF_SYS_CNT_FREQ / 5;

struct Producer {
    A5SidecarDevice ring;
    SidecarTicket tickets[2]{};
};

static_assert(__is_trivially_copyable(Producer));
static_assert(sizeof(Producer) % sizeof(uint64_t) == 0);
static_assert(sizeof(Producer) <= kStatusOffset * sizeof(uint64_t));

__aicore__ __gm__ uint64_t *data(int64_t arg) {
    auto *tensor = reinterpret_cast<__gm__ Tensor *>(arg);
    return reinterpret_cast<__gm__ uint64_t *>(tensor->buffer.addr) + tensor->start_offset;
}
}  // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
    // Submit and wait have the same argument slots. The producer is saved in
    // device scratch because independent tasks may be dispatched to any AIV.
    auto *tensor = reinterpret_cast<__gm__ Tensor *>(args[0]);
    auto *ring_addr = reinterpret_cast<__gm__ uint64_t *>(tensor->buffer.addr) + tensor->start_offset / 4;
    const auto bank = args[2];
    Producer producer{A5SidecarDevice{A5SidecarMemory{ring_addr}}};
    constexpr int words = sizeof(Producer) / sizeof(uint64_t);
    uint64_t snapshot[words];
    auto *scratch = data(args[1]);
    if (bank == kSubmit) {
        if (producer.ring.sidecar_open() == SidecarResult::READY) {
            for (uint32_t i = 0; i < 2; ++i) {
                if (producer.ring.sidecar_submit(i, nullptr, 0, producer.tickets[i]) != SidecarResult::READY) {
                    break;
                }
            }
        }
        __builtin_memcpy(snapshot, &producer, sizeof(Producer));
        for (int i = 0; i < words; ++i) {
            st_dev(snapshot[i], scratch + i, 0);
        }
        st_dev(static_cast<uint64_t>(0), scratch + kStatusOffset, 0);
        st_dev(static_cast<uint64_t>(0), scratch + kStatusOffset + 1, 0);
        dsb(DSB_DDR);
        return;
    }

    for (int i = 0; i < words; ++i) {
        snapshot[i] = ld_dev(scratch + i, 0);
    }
    __builtin_memcpy(&producer, snapshot, sizeof(Producer));
    uint32_t size = 0;
    int32_t status = 0;
    const auto ticket = producer.tickets[bank];
    const bool ready = producer.ring.sidecar_wait(ticket, nullptr, 0, size, status, kTimeout) ==
                       SidecarResult::READY;
    const bool consumed = ready && producer.ring.sidecar_consume(ticket) == SidecarResult::READY;
    st_dev(static_cast<uint64_t>(consumed), scratch + kStatusOffset + bank, 0);
    dsb(DSB_DDR);
}
