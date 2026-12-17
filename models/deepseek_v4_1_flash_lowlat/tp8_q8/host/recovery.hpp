// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
// Included in namespace host. A request can replay at most once. A new
// response may only be appended after checking *every* previous delivery.
// In particular, the start/ready timestamps of previous deliveries are
// retained. Restoring the original snapshot and replaying the prefix are
// fully charged to the gap preceding the next new delivery.
namespace recovery {
inline void require_prefix(const Receipt &old, const Receipt &rebuilt, int j) {
    const int off = j * 16;
    const int n = old.count[off];
    if (n < 1 || n > 8 || n != rebuilt.count[off] ||
        std::memcmp(old.ids + off, rebuilt.ids + off, n * sizeof(int32_t)))
        throw std::runtime_error("cannot recover: committed prefix changed");
}

// Returns the number of correct per-step publications in the invocation.
// A zero-length publication is a negative replica vote. Any other protocol
// or position error is fatal, including a duplicated delivery.
template <class Inbox>
int receive(Inbox &mailbox, int period, int32_t &delivered, Receipt &attempt, const Receipt &original,
            int compare, bool active) {
    for (int j = 0; j < period; ++j) {
        int off = 16 * j;
        int next = mailbox.wait(j, delivered, attempt.ids + off, attempt.count + off, active);
        int n = attempt.count[off];
        if (!n)
            return j;
        if (n < 1 || n > 8 || next != delivered + n)
            throw std::runtime_error("invalid published stream");
        if (j < compare)
            require_prefix(original, attempt, j);
        delivered = next;
        attempt.ready[j] = time_ns();
    }
    return period;
}

inline void merge(Receipt &live, const Receipt &attempt, int first, int period, int eos, uint32_t *stop,
                  uint32_t request) {
    for (int j = first; j < period; ++j) {
        const int off = 16 * j;
        live.count[off] = attempt.count[off];
        std::memcpy(live.ids + off, attempt.ids + off, 8 * sizeof(int32_t));
        for (int k = 0; k < live.count[off]; ++k)
            if (live.ids[off + k] == eos)
                __atomic_store_n(stop, request, __ATOMIC_RELEASE);
        live.ready[j] = attempt.ready[j];
    }
}

template <class Op, class Fence, class Inbox, class Reset>
void transaction(Op &op, Fence &barrier, Inbox &mailbox, std::vector<Receipt> &history, int count, int period,
                 int32_t &delivered, int32_t start, int rank, uint32_t *stop, int eos, int request,
                 bool &used, Reset reset) {
    auto &rec = history.at(count);
    auto *failed = barrier.flags + 16 * (barrier.size + 3);
    int prefix = 0;
    for (;;) {
        op.enqueue();
        if (!prefix && !rec.queued)
            rec.queued = time_ns();
        if (!rank) {
            Receipt attempt{};
            int ok = receive(mailbox, period, delivered, attempt, rec, prefix, true);
            merge(rec, attempt, prefix, ok, eos, stop, request + 1);
            __atomic_store_n(failed, uint32_t(ok), __ATOMIC_RELEASE);
        }
        barrier.after_receipt(period);
        int ok = __atomic_load_n(failed, __ATOMIC_ACQUIRE);
        if (ok == period)
            return;
        op.env.sync();
        barrier.wait();
        if (used || ok < 0 || ok >= period || (count == 0 && ok == 0))
            throw std::runtime_error("replica verification failed at first q8 or after recovery");
        used = true;
        prefix = ok;
        const auto failure_stamp = time_ns();
        const int resume = reset(count * period + ok, failure_stamp);
        if (resume < 0 || resume > count)
            throw std::logic_error("invalid restart group");
        if (!rank)
            mailbox.reset();
        delivered = start;
        if (!rank)
            for (int i = 0; i < resume; ++i)
                for (int j = 0; j < period; ++j)
                    delivered += history[i].count[16 * j];
        barrier.wait();
        for (int i = resume; i < count; ++i) {
            op.enqueue();
            op.env.sync();
            if (!rank) {
                Receipt replay{};
                int n = receive(mailbox, period, delivered, replay, history[i], period, false);
                if (n != period)
                    throw std::runtime_error("replica verification failed in prefix replay");
            }
            barrier.wait();
        }
        if (!rank)
            std::fprintf(
                stderr, "Recovery request %d before q8 %d verified %d prior full groups in %.3f ms\n",
                request, count * period + ok, count - resume, double(time_ns() - failure_stamp) / 1e6);
    }
}
} // namespace recovery
