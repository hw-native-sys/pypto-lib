// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

#include "window.hpp"
#include "kernel_operator.h"
#include "comm_api/aicore/asccomm/asccomm.h"

namespace kimi_pair {
// UB_CTP order 5 allows independent writes to execute in parallel while
// preserving completion order. The last write fences prior writes and
// generates the completion record awaited before notifying the peer.
constexpr asc::wqe_entry WriteSegment{5, 0, 0, 0, 0};
constexpr asc::wqe_entry WriteLast{5, 1, 0, 1, 0};

// Each channel has one writer and one matching notification stripe.
// Completion covers the outgoing writes and the corresponding inbound data.
struct Sender {
    Window window;
    asc::asccomm<> link;
    asc::batch_handle<asc::ChannelHandle> queue{};
    int rc;

    __aicore__ inline bool start(__gm__ uint64_t *links, __gm__ uint64_t *ctx, Bytes x, int rank, int group,
                                 int bytes, int cut0, int cut1, uint32_t workspace, bool broadcast,
                                 bool full_gather) {
        const int id = get_block_idx();
        if (!window.acquire(ctx, rank, id))
            return false;
        const uint64_t channel = links[2 * id];
        auto data = reinterpret_cast<Bytes>(links[2 * id + 1]);
        const int offset = id == 0 ? 0 : id == 1 ? cut0 : cut1;
        const int size = (id == 0 ? cut0 : id == 1 ? cut1 : bytes) - offset;
        // A TP16 batch uses 15 write descriptors. The 256 MiB request
        // limit can split a single TP2 block into at most four writes.
        rc = link.init(reinterpret_cast<Buffer>(workspace), 1024);
        auto tasks = reinterpret_cast<Buffer>(workspace + 1024);
        queue = link.make_batch_handle(channel, tasks, 1024, data);
        for (int j = 1; j < group && !rc; ++j) {
            int source = broadcast ? 0 : (j == 1 ? 1 - rank : j);
            // The full gather reserves the peer's own slot. Compact receive
            // buffers contain only the streams sent over the link.
            int target = full_gather ? (j == 1 ? rank : j) : j - 1;
            constexpr int limit = 256 << 20;
            for (int pos = 0; pos < size && !rc; pos += limit) {
                int n = size - pos < limit ? size - pos : limit;
                auto dst = data + target * bytes + offset + pos;
                auto src = x + source * bytes + offset + pos;
                if (j + 1 == group && pos + n == size)
                    rc = link.write_nbi<WriteLast>(queue, dst, src, n);
                else
                    rc = link.write_nbi<WriteSegment>(queue, dst, src, n);
            }
        }
        if (!rc)
            rc = link.batch_commit(queue);
        return true;
    }

    __aicore__ inline void finish() {
        if (!rc)
            rc = link.drain(queue);
        if (rc) {
            st_dev(uint32_t(3), window.clock + 3 * Line / 4, 0);
            dsb(DSB_DDR);
        }
        window.publish();
    }
};
} // namespace kimi_pair
