// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
// Included inside namespace host. Same persistent weight allocations and
// graph, one independent request at a time. Every verified step publishes
// a receipt at the commit rendezvous.
// Charge the entire final dispatch, even if EOS precedes the last slot.
template <class Lookup>
void request_set(Bound &op, Barrier &barrier, const std::vector<TensorArg> &args, Lookup field, int rank,
                 const path &root, const path &output, int period, Mailbox &mailbox, bool streaming,
                 bool diagnostic = false, uint64_t window = 0, uint64_t extent = 0) {
    std::ifstream manifest(root / "requests.txt");
    int cases = 0, limit = 0, eos = 0;
    manifest >> cases >> limit >> eos;
    if (!manifest || cases < 1 || cases > 8 || limit < 2 || limit > 100 || eos != 1)
        throw std::logic_error("bad request set");
    if (period < 1 || period > MaxReceipts || (limit + 1) % period)
        throw std::logic_error("request period");
    auto *stop = barrier.flags + 16 * barrier.size;
    auto *rejected = barrier.flags + 16 * (barrier.size + 4);
    const bool recover = streaming;
    if (!window || extent < 4096 || diagnostic == streaming)
        throw std::logic_error("request mode");
    Snapshot snapshot(args, recover);
    DeviceClock device_clock;
    if (diagnostic) {
        std::filesystem::create_directory(output);
        device_clock.open(output);
        if (!rank)
            __atomic_store_n(stop, 0u, __ATOMIC_RELEASE);
        barrier.wait();
    }
    for (int k = 1; k <= cases; k++) {
        int request = -1, start = -1;
        std::string source;
        manifest >> request >> start >> source;
        if (!manifest || request < 0 || request >= 8)
            throw std::logic_error("invalid source request");
        if (request != k - 1)
            throw std::logic_error("request order changed");
        auto restore = [&] {
            int loaded = 0;
            for (const auto &t : args) {
                t.zero_output();
                if (t.action != "state")
                    continue;
                TensorArg initial = t;
                initial.file = (path(source) / t.name).string();
                if (std::filesystem::file_size(initial.file) != t.nbytes * barrier.size)
                    throw std::runtime_error("state storage changed");
                initial.upload();
                loaded++;
            }
            if (loaded != 8)
                throw std::logic_error("incomplete cache restore");
        };
        restore();
        snapshot.begin_request();
        auto rewind_request = [&](int step, int64_t when) {
            uint32_t marker = 0, slices[64]{};
            CHECK(aclrtMemcpy(&marker, 4, (void *)(window + extent - 4), 4, ACL_MEMCPY_DEVICE_TO_HOST));
            CHECK(aclrtMemcpy(slices, sizeof(slices), (void *)(window + extent - 2048), sizeof(slices),
                              ACL_MEMCPY_DEVICE_TO_HOST));
            // A malformed mailbox or a timeout cannot authorize a state reset.
            if (!(marker & 0x80000000u))
                throw std::runtime_error("missing replica rejection");
            std::ofstream log(output / "recovery.tsv", std::ios::app);
            log << request << " " << step << " " << when << " " << (marker & 0x7fffffffu);
            for (int i = 0; i < 64; ++i) {
                log << " " << slices[i];
                if (slices[i])
                    std::fprintf(stderr, "request %d step %d rank %d lane %d disagreement %u\n", request,
                                 step, rank, i, slices[i]);
            }
            log << " " << snapshot.group() << std::endl;
            if (!log.good())
                throw std::runtime_error("recovery log write");
            barrier.wait();
            CHECK(aclrtMemset((void *)window, extent, 0, extent));
            if (snapshot.group()) {
                for (const auto &t : args)
                    t.zero_output();
                snapshot.restore(op, rank, field("state_meta"));
            } else
                restore();
            return snapshot.group();
        };
        std::vector<Receipt> history((limit + 1) / period);
        const bool receives = rank == 0 && mailbox.address() != nullptr;
        if (receives)
            mailbox.reset();
        int32_t delivered = start;
        int32_t first[16], last[16];
        field("state_meta").device->read(first, sizeof(first));
        if (first[2] != start || first[3] != start || first[4] != 7)
            throw std::logic_error("DSpark7 state");
        barrier.wait();
        int count = 0;
        bool used = false;
        // Stop in the transaction containing EOS. Never issue the next
        // dispatch just to finish a preset number of benchmark rounds.
        for (auto &rec : history) {
            rec.start = time_ns();
            if (recover) {
                snapshot.save(op, count, delivered);
                recovery::transaction(op, barrier, mailbox, history, count, period, delivered, start, rank,
                                      stop, eos, request, used, rewind_request);
            } else {
                if (diagnostic)
                    device_clock.begin(op);
                op.enqueue();
                if (diagnostic)
                    device_clock.finish(op);
                rec.queued = time_ns();
            }
            uint32_t blocked = 0;
            if (receives && !recover) {
                for (int j = 0; j < period; ++j) {
                    const int off = 16 * j;
                    const auto next = mailbox.wait(j, delivered, rec.ids + off, rec.count + off, streaming);
                    if (rec.count[off] < 1 || rec.count[off] > 8 || next != delivered + rec.count[off]) {
                        blocked = j + 1;
                        break;
                    }
                    delivered = next;
                    for (int u = 0; u < rec.count[off]; ++u)
                        if (rec.ids[off + u] == eos)
                            __atomic_store_n(stop, uint32_t(k), __ATOMIC_RELEASE);
                    rec.ready[j] = time_ns();
                }
            }
            if (!rank && !recover)
                __atomic_store_n(rejected, blocked, __ATOMIC_RELEASE);
            if (streaming && !recover)
                barrier.after_receipt(period);
            if (!recover && streaming)
                blocked = __atomic_load_n(rejected, __ATOMIC_ACQUIRE);
            const bool drain = !streaming || &rec == &history.back() || blocked ||
                               __atomic_load_n(stop, __ATOMIC_ACQUIRE) == uint32_t(k);
            if (drain) {
                op.env.sync();
                if (diagnostic)
                    device_clock.observe(request, count);
                rec.synced = time_ns();
            }
            rec.barrier_entry = time_ns();
            if (drain)
                barrier.wait();
            // All ranks finish their streams before any process tears
            // down communication, including synchronized diagnostics.
            if (!recover) {
                blocked = __atomic_load_n(rejected, __ATOMIC_ACQUIRE);
                if (blocked) {
                    std::fprintf(stderr, "Rejected publication request %d step %d rank %d\n", request,
                                 count * period + int(blocked) - 1, rank);
                    // The device has already rejected this group. Save the
                    // existing negative-vote offsets before the window is
                    // released. The successful path never reads these.
                    if (diagnostic && window && extent >= 4096) {
                        uint32_t slices[64]{};
                        auto err = aclrtMemcpy(slices, sizeof(slices), (void *)(window + extent - 2048),
                                               sizeof(slices), ACL_MEMCPY_DEVICE_TO_HOST);
                        if (err == ACL_SUCCESS)
                            for (int i = 0; i < 64; ++i)
                                if (slices[i])
                                    std::fprintf(stderr, "event rejection rank %d lane %d code %u\n", rank, i,
                                                 slices[i]);
                    }
                    barrier.wait();
                    throw std::runtime_error("invalid published stream after coordinated drain");
                }
            }
            bool finished = __atomic_load_n(stop, __ATOMIC_ACQUIRE) == uint32_t(k);
            rec.end = time_ns();
            ++count;
            const bool terminal = finished || &rec == &history.back();
            if (diagnostic || terminal) {
                if (!drain)
                    throw std::logic_error("activation read before end");
                hash_activations(field, output, request, count * period, terminal);
                barrier.wait();
            }
            if (finished)
                break;
        }
        field("state_meta").device->read(last, sizeof(last));
        if (last[2] != last[3] || last[4] != 7)
            throw std::runtime_error("bad final request state");
        barrier.wait();
        std::ofstream log(output / ("req" + std::to_string(request) + ".tsv"));
        std::ofstream phases(output / ("host" + std::to_string(request) + ".tsv"));
        log << first[2] << " " << last[2] << " " << count << "\n";
        int expected = start;
        for (int i = 0; i < count; ++i) {
            const auto &v = history[i];
            phases << v.start << " " << v.queued << " " << v.synced << " " << v.barrier_entry << " " << v.end
                   << "\n";
            log << v.start << " " << v.end;
            for (int p = 0; p < period; p++) {
                log << " " << v.ready[p] << " " << v.count[16 * p];
                for (int j = 0; j < 8; j++)
                    log << " " << v.ids[16 * p + j];
                expected += v.count[16 * p];
            }
            log << "\n";
        }
        if (rank == 0 && expected != last[2])
            throw std::runtime_error("raw ID count disagrees with position");
        if (!log.good())
            throw std::runtime_error("short request log");
        if (rank == 0) {
            std::printf("Serial request %d advanced %d over %d steps including bootstrap\n", request,
                        last[2] - start, count * period);
            std::fflush(stdout);
        }
    }
}
