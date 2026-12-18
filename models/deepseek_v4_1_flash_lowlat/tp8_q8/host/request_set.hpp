// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

// Call only after stream completion. One digest per live field, with an
// independent line per rank. Private activations stay on this machine.
template <class Lookup>
void hash_activations(Lookup field, const path &folder, int request, int stop, bool terminal) {
    int32_t width = 0;
    field("active_widths").device->read(&width, 4);
    if (width != 8)
        throw std::logic_error("invalid activation width");
    std::ofstream log(folder / "integrity.tsv", std::ios::app);
    log << request << " " << stop << " " << width;
    auto add = [&](const char *key, size_t n) {
        auto &t = field(key);
        if (!t.device || t.nbytes < n)
            throw std::logic_error("digest field extent");
        blob data(n);
        t.device->read(data.data(), n);
        unsigned char digest[SHA256_DIGEST_LENGTH];
        if (!SHA256(data.data(), n, digest))
            throw std::runtime_error("activation digest");
        static const char alphabet[] = "0123456789abcdef";
        log << " " << key << "=";
        for (auto c : digest)
            log << alphabet[c >> 4] << alphabet[c & 15];
    };
    add("state_tokens", 64);
    // Include the seven FP32 proposal rows in the terminal digest.
    // The next rejection step consumes this state even when the IDs match.
    add("state_meta", terminal ? field("state_meta").nbytes : 9 * 4);
    add("position_ids", width * 4);
    add("pre_mix", width * 4 * 4);
    add("x_hc", width * 4 * 5120 * 4);
    add("target_hidden_padded", width * 15360 * 2);
    add("draft_head_hidden", 7 * 5120 * 2);
    add("draft_ids", 7 * 4);
    add("confidences", 7 * 4);
    add("state_cache_pool", 3 * 8 * 1024 * 4);
    if (terminal) {
        add("window_cache_pool", field("window_cache_pool").nbytes);
        add("draft_window_cache", field("draft_window_cache").nbytes);
    }
    log << "\n";
    if (!log.good())
        throw std::runtime_error("integrity report");
}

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
        // Compressed and index pools scale with the selected sequence
        // capacity. Each allocation was checked against its view above.
        if (pieces.size() != 8 || !bytes)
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
        if (first[0] != 1 || start < 0 || first[2] != start || first[3] != start || first[4] != 7 ||
            int64_t(start) + int64_t(limit + 2) * 8 > first[5] ||
            uint32_t(first[5]) > field("draft_cos").dims.at(0))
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
