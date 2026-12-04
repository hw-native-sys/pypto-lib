// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "resident_host_engram.hpp"
#include "resident_native_device.hpp"
#include "resident_native_target.hpp"
#include "percounter_launch_barrier.h"
#include "tensor.h"

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <limits>
#include <mutex>
#include <cstdlib>
#include <thread>
#include <time.h>

extern "C" void launch_resident_cycle(const resident::SegmentPacket *, void *);
extern "C" void launch_resident_dispatch(const resident::SegmentPacket *, void *, void *, uint32_t, int32_t);

extern "C" uint64_t align_and_launch(int device, const resident::SegmentPacket *args, void *stream)
{
    if (!simpler::a5::wait_for_percounter_launch_group(device)) {
        return 0;
    }
    timespec now{};
    clock_gettime(CLOCK_MONOTONIC, &now);
    launch_resident_cycle(args, stream);
    return static_cast<uint64_t>(now.tv_sec) * 1000000000 + now.tv_nsec;
}

extern "C" uint64_t abi_tensor_size()
{
    return sizeof(Tensor);
}

extern "C" int native_mesh_partials()
{
#ifdef DSPARK_RESIDENT_UB_MESH
    return 64;
#else
    return 32;
#endif
}

extern "C" int native_target_packet_version()
{
    return resident::TargetVersion;
}

extern "C" int native_moe_replication()
{
    return 1;
}

extern "C" void fill_tensor_layout(
    Tensor *descriptor, uint64_t address, const uint32_t *shape, uint32_t dims, uint8_t dtype)
{
    *descriptor = simpler::hbg::make_tensor_external(reinterpret_cast<void *>(address), shape, dims,
                                                     static_cast<DataType>(dtype));
}


#include <acl/acl.h>
#include <rt_external_device.h>

extern "C" int make_hc_notice(aclrtCntNotify *handle, uint64_t *address, uint32_t *id)
{
    int rc = aclrtCntNotifyCreate(handle, 0);
    if (rc != 0) return rc;
    rc = aclrtCntNotifyGetId(*handle, id);
    if (rc == 0) {
        rtDevResInfo mapping{0, RT_PROCESS_CP1, RT_RES_TYPE_STARS_CNT_NOTIFY_RECORD, 0, *id};
        uint32_t bytes = 0;
        rtDevResAddrInfo info{address, &bytes};
        rc = rtGetDevResAddress(&mapping, &info);
        if (rc == 0 && (*address == 0 || (*address & 31) != 0 || bytes < 4)) {
            rtReleaseDevResAddress(&mapping);
            rc = -1;
        }
    }
    if (rc != 0) {
        aclrtCntNotifyDestroy(*handle);
        *handle = nullptr;
    }
    return rc;
}

extern "C" int reset_hc_notice(aclrtCntNotify handle, aclrtStream stream)
{
    return aclrtCntNotifyReset(handle, stream);
}

extern "C" int free_hc_notice(aclrtCntNotify handle, uint32_t id)
{
    rtDevResInfo mapping{0, RT_PROCESS_CP1, RT_RES_TYPE_STARS_CNT_NOTIFY_RECORD, 0, id};
    const int rc = rtReleaseDevResAddress(&mapping);
    const int destroy = aclrtCntNotifyDestroy(handle);
    return rc != 0 ? rc : destroy;
}

extern "C" void *open_host_engram(const resident::host::TableSpan *tables, const int64_t *vocabulary,
                                 const int64_t *multipliers, const int64_t *buckets, int64_t pad)
{
    try {
        return new resident::host::Engram(tables, vocabulary, multipliers, buckets, pad);
    } catch (const std::exception &error) {
        fprintf(stderr, "Native Engram: %s\n", error.what());
        return nullptr;
    }
}

extern "C" void close_host_engram(resident::host::Engram *engram)
{
    delete engram;
}

extern "C" int gather_host_engram(const resident::host::Engram *engram, const int32_t *tokens, int rows,
                                  const int32_t *prior, int prior_count, uint8_t *output, uint64_t *hashes)
{
    return engram->gather(tokens, rows, prior, prior_count, output, hashes) ? 0 : -1;
}

namespace {
constexpr int StageBytes = resident::host::Banks * resident::host::BankBytes;
struct alignas(64) SharedEngram {
    uint32_t ticket;
    int32_t status, rows, prior_count;
    int32_t tokens[resident::host::ProbeRows];
    int32_t prior[resident::host::History];
    uint32_t retired;
    alignas(64) uint8_t packed[StageBytes];
};
static_assert(sizeof(SharedEngram) == 64 + StageBytes);

class SharedStage {
public:
    explicit SharedStage(const char *file, int slots = 1) : bytes_(slots * sizeof(SharedEngram))
    {
        if (!file) return;
        const int fd = open(file, O_RDWR | O_CLOEXEC | O_NOFOLLOW);
        if (fd < 0) return;
        struct stat metadata {};
        if (fstat(fd, &metadata) != 0 || !S_ISREG(metadata.st_mode) || static_cast<size_t>(metadata.st_size) != bytes_) {
            close(fd);
            return;
        }
        auto *address = mmap(nullptr, bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        close(fd);
        if (address != MAP_FAILED) shared = static_cast<SharedEngram *>(address);
    }

    ~SharedStage() { if (shared) munmap(shared, bytes_); }

    SharedEngram *shared = nullptr;

private:
    size_t bytes_;
};

class ParallelGather {
public:
    ParallelGather(const resident::host::Engram &engram, int rank, bool idle = false) : engram_(engram), idle_(idle)
    {
        if (rank != 0) return;
        try {
            for (size_t i = 0; i < workers_.size(); ++i)
                workers_[i] = std::thread(&ParallelGather::work, this, i);
        } catch (...) {
            stop();
            throw;
        }
    }

    ~ParallelGather() { stop(); }

    void set_idle(bool idle)
    {
        {
            std::lock_guard<std::mutex> lock(wakeup_mutex_);
            idle_.store(idle, std::memory_order_release);
        }
        if (!idle) wakeup_.notify_all();
    }

    bool gather(const int32_t *tokens, int rows, const int32_t *prior, int prior_count, uint8_t *output)
    {
        if (rows == 1) return engram_.gather(tokens, rows, prior, prior_count, output, nullptr);
        if (rows < 1 || rows > resident::host::ProbeRows) return false;
        resident::host::Engram::initialize_output(output, rows);
        tokens_ = tokens;
        prior_ = prior;
        output_ = output;
        rows_ = rows;
        prior_count_ = prior_count;
        remaining_.store(workers_.size(), std::memory_order_relaxed);
        ok_.store(true, std::memory_order_relaxed);
        generation_.fetch_add(1, std::memory_order_release);
        unsigned spins = 0;
        while (remaining_.load(std::memory_order_acquire) != 0) spin(spins);
        return ok_.load(std::memory_order_relaxed);
    }

private:
    static void spin(unsigned &spins)
    {
#if defined(__aarch64__)
        __asm__ volatile("yield" ::: "memory");
#endif
        if ((++spins & 4095) == 0) std::this_thread::yield();
    }

    void work(int partition)
    {
        const int row = partition % resident::host::ProbeRows;
        const int bank = partition / resident::host::ProbeRows;
        unsigned generation = 0, spins = 0;
        while (true) {
            const auto ticket = generation_.load(std::memory_order_acquire);
            if (ticket == generation) {
                if (stopped_.load(std::memory_order_relaxed)) return;
                if (idle_.load(std::memory_order_acquire)) {
                    std::unique_lock<std::mutex> lock(wakeup_mutex_);
                    wakeup_.wait(lock, [this] { return stopped_ || !idle_; });
                } else {
                    spin(spins);
                }
                continue;
            }
            generation = ticket;
            if (stopped_.load(std::memory_order_relaxed)) return;
            const bool active = row < rows_;
            if (active && !engram_.gather(tokens_, rows_, prior_, prior_count_, output_, nullptr, row, bank))
                ok_.store(false, std::memory_order_relaxed);
            remaining_.fetch_sub(1, std::memory_order_acq_rel);
        }
    }

    void stop()
    {
        {
            std::lock_guard<std::mutex> lock(wakeup_mutex_);
            stopped_.store(true, std::memory_order_relaxed);
        }
        generation_.fetch_add(1, std::memory_order_release);
        wakeup_.notify_all();
        for (auto &worker : workers_)
            if (worker.joinable()) worker.join();
    }

    const resident::host::Engram &engram_;
    std::array<std::thread, resident::host::ProbeRows * resident::host::Banks> workers_;
    const int32_t *tokens_ = nullptr, *prior_ = nullptr;
    uint8_t *output_ = nullptr;
    int rows_ = 0, prior_count_ = 0;
    std::atomic<unsigned> generation_{0};
    std::atomic<int> remaining_{0};
    std::atomic<bool> stopped_{false}, ok_{false};
    std::mutex wakeup_mutex_;
    std::condition_variable wakeup_;
    std::atomic<bool> idle_;
};

class DispatchBuffers {
public:
    int open(aclrtStream kernel_stream, aclrtStream upload_stream)
    {
        kernel = kernel_stream;
        upload = upload_stream;
        const auto page = sysconf(_SC_PAGESIZE);
        if (page < static_cast<long>(2 * sizeof(resident::DispatchSlot))) return -7;
        bytes = static_cast<size_t>(page);
        auto *address = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
        if (address == MAP_FAILED) return -7;
        slots = static_cast<resident::DispatchSlot *>(address);
        int rc = aclrtHostRegisterV2(slots, bytes, ACL_HOST_REG_MAPPED);
        if (rc != 0) return rc;
        registered = true;
        rc = aclrtHostGetDevicePointer(slots, &mapped, 0);
        if (rc != 0 || !mapped) return rc != 0 ? rc : -7;
        rc = aclrtMallocHost(reinterpret_cast<void **>(&packed), 2 * slot_bytes);
        if (rc != 0) return rc;
        for (int slot = 0; slot < 2; ++slot) std::memset(packed + slot * slot_bytes + StageBytes, 0, 64);
        return 0;
    }

    ~DispatchBuffers()
    {
        // Keep the allocations mapped when completion is unknown.
        if (drain_kernel() != 0 || drain_upload() != 0) return;
        if (registered && aclrtHostUnregister(slots) != 0) return;
        if (slots) munmap(slots, bytes);
        if (packed) aclrtFreeHost(packed);
    }

    int drain_kernel()
    {
        if (!launched) return 0;
        int rc = aclrtSynchronizeStreamWithTimeout(kernel, 12000);
        if (rc == 0) launched = false;
        return rc;
    }

    int drain_upload()
    {
        if (!queued) return 0;
        const int rc = aclrtSynchronizeStreamWithTimeout(upload, 12000);
        if (rc == 0) queued = false;
        return rc;
    }

    static constexpr size_t slot_bytes = StageBytes + 64;
    resident::DispatchSlot *slots = nullptr;
    uint8_t *packed = nullptr;
    void *mapped = nullptr;
    bool launched = false;
    bool queued = false;

private:
    aclrtStream kernel = nullptr;
    aclrtStream upload = nullptr;
    bool registered = false;
    size_t bytes = 0;
};

struct HostCycle {
    uint8_t *engram = nullptr;
    resident::DecodeReceipt *receipt = nullptr;
    aclrtStream upload = nullptr;
    std::unique_ptr<DispatchBuffers> dispatch;
    std::unique_ptr<ParallelGather> gather;

    ~HostCycle()
    {
        dispatch.reset();
        if (upload) {
            aclrtSynchronizeStreamWithTimeout(upload, 12000);
            aclrtDestroyStream(upload);
        }
        if (receipt) aclrtFreeHost(receipt);
        if (engram) aclrtFreeHost(engram);
    }
};

struct HostDecodeSample {
    resident::DecodeReceipt device;
    uint64_t host_begin_ns;
    uint64_t host_end_ns;
    uint64_t gather_ns;
    uint64_t upload_and_align_ns;
    uint64_t launch_to_readback_ns;
};
static_assert(sizeof(HostDecodeSample) == 168);

uint64_t monotonic_ns()
{
    timespec now{};
    clock_gettime(CLOCK_MONOTONIC, &now);
    return static_cast<uint64_t>(now.tv_sec) * 1000000000 + now.tv_nsec;
}
} // namespace

extern "C" void *open_host_cycle()
{
    auto cycle = std::make_unique<HostCycle>();
    void *engram;
    if (aclrtMallocHost(&engram, StageBytes + 64)) return nullptr;
    cycle->engram = static_cast<uint8_t *>(engram);
    void *receipt;
    if (aclrtMallocHost(&receipt, sizeof(resident::DecodeReceipt))) return nullptr;
    cycle->receipt = static_cast<resident::DecodeReceipt *>(receipt);
    if (aclrtCreateStream(&cycle->upload)) return nullptr;
    std::memset(cycle->engram + StageBytes, 0, 64);
    return cycle.release();
}

extern "C" void close_host_cycle(HostCycle *cycle)
{
    delete cycle;
}

extern "C" int stage_native_engram(HostCycle *cycle, const resident::host::Engram *engram,
                                   const int32_t *tokens, int rows, const int32_t *prior, int prior_count,
                                   void *device_engram)
{
    constexpr int Bytes = resident::host::Banks * resident::host::BankBytes;
    if (!engram->gather(tokens, rows, prior, prior_count, cycle->engram, nullptr)) return -1;
    return aclrtMemcpy(device_engram, Bytes, cycle->engram, Bytes, ACL_MEMCPY_HOST_TO_DEVICE);
}

extern "C" int run_native_decode_staged(
    HostCycle *cycle, const resident::host::Engram *engram, int device, const resident::SegmentPacket *packet,
    aclrtStream stream, void *device_engram, const void *device_receipt, int32_t position, int32_t anchor, int32_t eos,
    const int32_t *initial_history, int budget, int32_t *output, int *emitted, HostDecodeSample *samples, int *cycles,
    const char *shared_path, int rank, void *upload_flag)
{
    using namespace resident::host;
    constexpr int Bytes = Banks * BankBytes;
    if (position < 0 || budget < 0 || (eos >= Vocabulary)) return -2;
    std::array<int32_t, History> prior{};
    int prior_count = std::min(position, History);
    std::copy_n(initial_history, prior_count, prior.begin());
    if (anchor == eos && budget > 0) {
        output[(*emitted)++] = eos;
        return 0;
    }

    SharedStage stage(shared_path);
    std::unique_ptr<ParallelGather> gather;
    if (shared_path) {
        const char *barrier = std::getenv("PERCOUNTER_HOST_BARRIER_PATH");
        if (!stage.shared || !barrier || !*barrier) return -5;
        try {
            if (rank == 0) gather = std::make_unique<ParallelGather>(*engram, rank);
        } catch (...) {
            return -6;
        }
    }
    resident::DecodeReceipt next{};
    next.position = position;
    next.anchor = anchor;
    next.live = 1;
    while (next.live && *emitted < budget) {
        const auto begin = monotonic_ns();
        const int rows = std::min({next.count + 1, ProbeRows, budget - *emitted});
        std::array<int32_t, ProbeRows> tokens;
        tokens[0] = next.anchor;
        std::copy_n(next.pending, rows - 1, tokens.begin() + 1);
        const uint32_t ticket = next.position + 1;
        if (stage.shared) {
            auto &packed = *stage.shared;
            // The launch barrier retires all readers before the next ticket
            // can recycle this shared staging slot.
            if (rank == 0) {
                packed.status = gather->gather(tokens.data(), rows, prior.data(), prior_count, packed.packed);
                packed.rows = rows;
                packed.prior_count = prior_count;
                std::copy_n(tokens.begin(), rows, packed.tokens);
                std::copy_n(prior.begin(), prior_count, packed.prior);
                __atomic_store_n(&packed.ticket, ticket, __ATOMIC_RELEASE);
            } else {
                const auto deadline = begin + 30000000000ULL;
                unsigned spins = 0;
                while (__atomic_load_n(&packed.ticket, __ATOMIC_ACQUIRE) != ticket) {
                    if ((++spins & 255U) == 0 && monotonic_ns() >= deadline) return -5;
#if defined(__aarch64__)
                    __asm__ volatile("yield" ::: "memory");
#endif
                }
            }
            if (!packed.status || packed.rows != rows || packed.prior_count != prior_count
                || !std::equal(tokens.begin(), tokens.begin() + rows, packed.tokens)
                || !std::equal(prior.begin(), prior.begin() + prior_count, packed.prior)) return -1;
            std::memcpy(cycle->engram, packed.packed, sizeof(packed.packed));
        } else if (!engram->gather(tokens.data(), rows, prior.data(), prior_count, cycle->engram, nullptr)) {
            return -1;
        }
        const auto staged = monotonic_ns();

        int status = aclrtMemcpyAsync(device_engram, Bytes, cycle->engram, Bytes,
                                      ACL_MEMCPY_HOST_TO_DEVICE, cycle->upload);
        if (status) return status;
        std::memcpy(cycle->engram + Bytes, &ticket, sizeof(ticket));
        status = aclrtMemcpyAsync(upload_flag, 64, cycle->engram + Bytes, 64, ACL_MEMCPY_HOST_TO_DEVICE, cycle->upload);
        if (status) return status;
        if (!simpler::a5::wait_for_percounter_launch_group(device)) return -3;
        const auto launched = monotonic_ns();
        launch_resident_cycle(packet, stream);
        const int copy = aclrtMemcpyAsync(cycle->receipt, sizeof(next), device_receipt, sizeof(next),
                                         ACL_MEMCPY_DEVICE_TO_HOST, stream);
        // Drain any successfully queued command before the pinned arena can be reused or freed.
        status = aclrtSynchronizeStreamWithTimeout(stream, 12000);
        if (copy || status) return copy ? copy : status;
        const auto done = monotonic_ns();

        const auto previous_position = next.position;
        next = *cycle->receipt;
        if (next.accepted < 1 || next.accepted > rows || next.position != previous_position + next.accepted
            || next.count < 0 || next.count > ProbeRows - 1 || next.device_end < next.device_begin)
            return -4;
        samples[(*cycles)++] = {next, begin, done, staged - begin, launched - staged, done - launched};
        std::copy_n(tokens.begin(), next.accepted, output + *emitted);
        *emitted += next.accepted;
        if (!next.live && next.anchor == eos && output[*emitted - 1] != eos && *emitted < budget)
            output[(*emitted)++] = eos;

        const int retained = std::min(prior_count, std::max(0, History - next.accepted));
        for (int i = 0; i < retained; ++i) prior[i] = prior[prior_count - retained + i];
        const int append = std::min(next.accepted, History);
        std::copy_n(tokens.begin() + next.accepted - append, append, prior.begin() + retained);
        prior_count = retained + append;
    }
    return aclrtSynchronizeStreamWithTimeout(cycle->upload, 12000);
}

namespace {

bool wait_for_word(const uint32_t &word, uint32_t value, uint64_t deadline)
{
    unsigned retries = 0;
    while (__atomic_load_n(&word, __ATOMIC_ACQUIRE) != value) {
        if ((++retries & 255U) == 0 && monotonic_ns() >= deadline) return false;
#if defined(__aarch64__)
        __asm__ volatile("yield" ::: "memory");
#endif
    }
    return true;
}
} // namespace

extern "C" int prepare_native_dispatch(HostCycle *cycle, const resident::host::Engram *engram,
                                        aclrtStream stream, int rank)
{
    auto dispatch = std::make_unique<DispatchBuffers>();
    int status = dispatch->open(stream, cycle->upload);
    if (status) return status;
    try {
        if (rank == 0) cycle->gather = std::make_unique<ParallelGather>(*engram, rank, true);
    } catch (...) {
        return -6;
    }
    cycle->dispatch = std::move(dispatch);
    return 0;
}

extern "C" int run_native_decode_persistent(
    HostCycle *cycle, const resident::host::Engram *engram, int device, const resident::SegmentPacket *packet,
    aclrtStream stream, void *device_engram, const void *, int32_t position, int32_t anchor, int32_t eos,
    const int32_t *initial_history, int budget, int32_t *output, int *emitted, HostDecodeSample *samples, int *cycles,
    const char *shared_path, int rank, void *upload_flag)
{
    using namespace resident::host;
    if (position < 0 || budget < 0 || budget > std::numeric_limits<int32_t>::max() - position
        || eos >= Vocabulary || rank < 0 || rank >= 8) return -2;
    if (budget == 0) return 0;
    if (anchor == eos) {
        output[(*emitted)++] = eos;
        return 0;
    }
    SharedStage stage(shared_path, 2);
    if (!stage.shared) return -5;
    if (!cycle->dispatch || (rank == 0 && !cycle->gather)) return -7;
    auto &dispatch = *cycle->dispatch;
    if (dispatch.launched || dispatch.queued) return -7;
    for (int slot = 0; slot < 2; ++slot)
        __atomic_store_n(&dispatch.slots[slot].sequence, 0, __ATOMIC_RELEASE);
    auto *gather = cycle->gather.get();
    struct ParkGather {
        ParallelGather *workers;
        ~ParkGather() { if (workers) workers->set_idle(true); }
    } park{gather};
    if (gather) gather->set_idle(false);
    int status = 0;

    const int32_t limit = position + budget;
    std::array<int32_t, History> prior{};
    int prior_count = std::min(position, History);
    std::copy_n(initial_history, prior_count, prior.begin());
    resident::DecodeReceipt next{};
    next.position = position;
    next.anchor = anchor;
    next.live = 1;
    auto begin = monotonic_ns();
    while (next.live && *emitted < budget) {
        const auto cycle_index = *cycles;
        const auto slot_index = cycle_index % 2;
        auto &packed = stage.shared[slot_index];
        const int rows = std::min({next.count + 1, ProbeRows, budget - *emitted});
        std::array<int32_t, ProbeRows> tokens;
        tokens[0] = next.anchor;
        std::copy_n(next.pending, rows - 1, tokens.begin() + 1);
        const uint32_t ticket = static_cast<uint32_t>(next.position) + 1;
        const auto deadline = begin + 30000000000ULL;
        if (rank == 0) {
            if (cycle_index >= 2 && !wait_for_word(packed.retired, 0xff, deadline)) return -5;
            __atomic_store_n(&packed.retired, 0, __ATOMIC_RELAXED);
            packed.status = gather->gather(tokens.data(), rows, prior.data(), prior_count, packed.packed);
            packed.rows = rows;
            packed.prior_count = prior_count;
            std::copy_n(tokens.begin(), rows, packed.tokens);
            std::copy_n(prior.begin(), prior_count, packed.prior);
            __atomic_store_n(&packed.ticket, ticket, __ATOMIC_RELEASE);
        } else if (!wait_for_word(packed.ticket, ticket, deadline)) {
            return -5;
        }
        if (!packed.status || packed.rows != rows || packed.prior_count != prior_count
            || !std::equal(tokens.begin(), tokens.begin() + rows, packed.tokens)
            || !std::equal(prior.begin(), prior.begin() + prior_count, packed.prior)) return -1;
        auto *source = dispatch.packed + slot_index * DispatchBuffers::slot_bytes;
        std::memcpy(source, packed.packed, StageBytes);
        const auto staged = monotonic_ns();

        // Submit layer 1 first. Publish a single ticket after both payloads
        // retire so layer 14 can use the same request without another poll.
        for (int bank = 0; bank < Banks; ++bank) {
            const auto offset = bank * BankBytes;
            status = aclrtMemcpyAsync(static_cast<uint8_t *>(device_engram) + offset, BankBytes, source + offset,
                                      BankBytes, ACL_MEMCPY_HOST_TO_DEVICE, cycle->upload);
            if (status) return status;
            dispatch.queued = true;
        }
        auto *notice = source + StageBytes;
        std::memcpy(notice, &ticket, sizeof(ticket));
        status = aclrtMemcpyAsync(upload_flag, 64, notice, 64, ACL_MEMCPY_HOST_TO_DEVICE, cycle->upload);
        if (status) return status;
        if (cycle_index % resident::DispatchBatch == 0) {
            if (!simpler::a5::wait_for_percounter_launch_group(device)) return -3;
            launch_resident_dispatch(packet, stream, dispatch.mapped, cycle_index + 1, limit);
            dispatch.launched = true;
        }
        const auto submitted = monotonic_ns();
        const auto &receipt = dispatch.slots[slot_index];
        // Reusing the payload slot requires the completed receipt of its old
        // consumer. The shared retirement mask includes all eight consumers.
        if (!wait_for_word(receipt.sequence, cycle_index + 1, deadline)) return -7;
        const auto received = receipt.receipt;
        const auto done = monotonic_ns();
        if (received.accepted < 1 || received.accepted > rows || received.position != next.position + received.accepted
            || received.count < 0 || received.count > ProbeRows - 1 || received.device_end < received.device_begin)
            return -4;
        __atomic_fetch_or(&packed.retired, 1u << rank, __ATOMIC_RELEASE);
        next = received;
        samples[(*cycles)++] = {next, begin, done, staged - begin, submitted - staged, done - submitted};
        std::copy_n(tokens.begin(), next.accepted, output + *emitted);
        *emitted += next.accepted;
        if (!next.live && next.anchor == eos && output[*emitted - 1] != eos && *emitted < budget)
            output[(*emitted)++] = eos;

        const int retained = std::min(prior_count, std::max(0, History - next.accepted));
        for (int i = 0; i < retained; ++i) prior[i] = prior[prior_count - retained + i];
        const int append = std::min(next.accepted, History);
        std::copy_n(tokens.begin() + next.accepted - append, append, prior.begin() + retained);
        prior_count = retained + append;
        if (*cycles % resident::DispatchBatch == 0) {
            status = dispatch.drain_kernel();
            if (status) return status;
        }
        begin = done;
    }
    status = dispatch.drain_kernel();
    const int upload = dispatch.drain_upload();
    return status != 0 ? status : upload;
}

#ifdef DSPARK_RESIDENT_PYPTO_BINDING
#include "resident_native_binding.hpp"
#endif
