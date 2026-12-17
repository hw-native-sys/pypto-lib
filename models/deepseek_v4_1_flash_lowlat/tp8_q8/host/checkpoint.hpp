// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
// Included inside namespace host. The shadow stores every byte of every
// mutable *input*, including all history, the original draft and six pools.
// One writer per rank on the inference stream. No background host thread.
class Snapshot {
    struct Piece {
        void *live;
        std::unique_ptr<Allocation> saved;
    };
    std::vector<Piece> pieces;
    int every = 0;
    int prior = 0;
    int32_t position = 0;
    uint64_t bytes = 0;
    void move(Bound &op, bool reverse) {
        for (auto &p : pieces) {
            auto n = p.saved->n;
            auto a = p.live;
            auto b = p.saved->ptr;
            if (reverse)
                std::swap(a, b);
            CHECK(aclrtMemcpyAsync(b, n, a, n, ACL_MEMCPY_DEVICE_TO_DEVICE, op.env.stream));
        }
    }

  public:
    Snapshot(const std::vector<TensorArg> &args, bool active) {
        if (!active)
            return;
        every = 1;
        for (const auto &t : args)
            if (t.action == "state") {
                if (!t.device || t.device->ptr != t.ptr || t.device->n != t.nbytes)
                    throw std::logic_error("checkpoint state view");
                pieces.push_back({t.ptr, std::make_unique<Allocation>(t.nbytes)});
                bytes += t.nbytes;
            }
        if (pieces.size() != 8 || bytes != 140833920ull)
            throw std::logic_error("checkpoint shape " + std::to_string(bytes));
        std::fprintf(stderr, "checkpoint every %d groups, %zu state inputs, %llu bytes\n", every,
                     pieces.size(), (unsigned long long)bytes);
    }
    void begin_request() {
        prior = 0;
        position = 0;
    }
    void save(Bound &op, int group, int32_t delivered) {
        // Group zero can always start from the immutable host snapshot.
        if (!every || !group || group % every)
            return;
        move(op, false);
        prior = group;
        position = delivered;
    }
    int group() const { return prior; }
    void restore(Bound &op, int rank, const TensorArg &state) {
        if (!prior)
            throw std::logic_error("no recovery image");
        move(op, true);
        op.env.sync();
        int32_t header[5]{};
        state.device->read(header, sizeof(header));
        if (header[2] != header[3] || header[4] != 7 || (!rank && header[2] != position))
            throw std::runtime_error("restored cursor mismatch");
    }
};
