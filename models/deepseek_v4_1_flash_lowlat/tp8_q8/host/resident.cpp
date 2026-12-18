// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include "hbg.hpp"
#include <thread>
#include <array>
#include <sys/mman.h>
#include "platform_comm/comm.h"
#include "platform_comm/comm_context.h"
#include <fcntl.h>
#include <unistd.h>
#include <sys/syscall.h>
#include <linux/futex.h>
#include <map>
#include <sstream>
#include <cerrno>
#include <openssl/sha.h>
#include <sched.h>

// Rank-local native replay of one PyPTO HBG chip program. All ranks run in
// separate processes on the same host. Disk and H2D are outside the loop.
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

struct Barrier {
    uint32_t *flags;
    int size;
    int me;
    uint32_t epoch = 0;
    uint32_t receipts = 0;
    bool bounded_spin = false;
    Barrier(path out, int rank, int tp) : size(tp), me(rank) {
        int fd = open((out / "barrier").c_str(), O_RDWR);
        if (fd < 0)
            throw std::runtime_error("opening local group file");
        flags = (uint32_t *)mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        close(fd);
        if (flags == MAP_FAILED)
            throw std::runtime_error("barrier mmap");
    }
    void wait(bool uploading = false) {
        auto now = ++epoch;
        __atomic_store_n(flags + me * 16, now, __ATOMIC_RELEASE);
        syscall(SYS_futex, flags + me * 16, FUTEX_WAKE, size, nullptr, nullptr, 0);
        auto stamp = time_ns();
        auto stop = stamp + (uploading ? 105000000000LL : 30000000000LL);
        auto spin = (bounded_spin && !uploading) ? stamp + 150000LL : 0LL;
        for (int p = 0; p < size; ++p) {
            auto *word = flags + 16 * p;
            for (int j = 0;; ++j) {
                auto prior = __atomic_load_n(word, __ATOMIC_ACQUIRE);
                if (prior >= now)
                    break;
                if (j < 64)
                    continue;
                if (spin) {
                    if ((j & 255) || time_ns() < spin)
                        continue;
                    spin = 0;
                }
                if (time_ns() >= stop)
                    throw std::runtime_error("peer missed epoch " + std::to_string(epoch));
                timespec dt{0, 100000000L};
                syscall(SYS_futex, word, FUTEX_WAIT, prior, &dt, nullptr, 0);
            }
        }
    }
    ~Barrier() { munmap(flags, 4096); }
    // Rank zero has consumed every per-step receipt, including the last
    // cross-rank rendezvous. Other ranks may enqueue the next invocation on
    // the same ordered stream. Never get ahead of the EOS decision or reuse
    // a mailbox row that has not been consumed.
    void after_receipt(int period) {
        const auto expected = ++receipts;
        auto *published = flags + 16 * (size + 2);
        if (me == 0) {
            __atomic_store_n(published, expected, __ATOMIC_RELEASE);
            return;
        }
        // Save host CPU time while the current group is executing.
        timespec pause{0, period * 2400000L};
        nanosleep(&pause, nullptr);
        const auto deadline = time_ns() + 15000000000LL;
        for (unsigned n = 1;; n++) {
            uint32_t arrived = __atomic_load_n(published, __ATOMIC_ACQUIRE);
            if (arrived == expected)
                return;
            if (arrived > expected || (!(n & 4095) && time_ns() > deadline))
                throw std::runtime_error("invalid receipt advance");
        }
    }
};
struct Group {
    CommHandle handle = nullptr;
    aclrtStream stream = nullptr;
    uint64_t base = 0;
    uint64_t dev_ctx = 0;
    uint64_t windows[8]{};
    size_t capacity = 0;
    explicit Group(Environment &env, int rank, int tp, const path &out, uint64_t bytes) {
        if (!bytes)
            return;
        CHECK(aclrtCreateStream(&stream));
        handle = comm_init(rank, tp, stream, (out / "comm").c_str());
        if (!handle)
            throw std::runtime_error("comm_init");
        CHECK(aclrtSetCurrentContext(env.current));
        CHECK(comm_alloc_windows(handle, bytes, &dev_ctx));
        CHECK(comm_get_local_window_base(handle, &base));
        CHECK(comm_get_window_size(handle, &capacity));
        if (!base || capacity < bytes)
            throw std::runtime_error("window capacity");
        CommContext h{};
        CHECK(aclrtMemcpy(&h, sizeof(h), (void *)dev_ctx, sizeof(h), ACL_MEMCPY_DEVICE_TO_HOST));
        if (int(h.rankId) != rank || int(h.rankNum) != tp || h.windowsIn[rank] != base)
            throw std::runtime_error("unexpected mapping of communication windows");
        for (int i = 0; i < tp; ++i)
            windows[i] = h.windowsIn[i];
        CHECK(aclrtMemset((void *)base, bytes, 0, bytes));
    }
    void shutdown(Environment &env) {
        if (!handle)
            return;
        CHECK(comm_destroy(handle));
        handle = nullptr;
        CHECK(aclrtSetCurrentContext(env.current));
        CHECK(aclrtDestroyStream(stream));
    }
};

struct TensorArg {
    std::string action, name, file;
    uint64_t offset = 0, nbytes = 0;
    int dtype = -1;
    void *ptr = nullptr;
    std::vector<uint32_t> dims;
    std::shared_ptr<Allocation> device;
    explicit TensorArg(std::istream &in) {
        int n = 0;
        in >> action >> name >> file >> offset >> nbytes >> dtype >> n;
        if (!in || n < 1 || n > MAX_TENSOR_DIMS || nbytes == 0)
            throw std::runtime_error("invalid tensor spec " + name);
        dims.resize(n);
        for (auto &x : dims)
            in >> x;
        if (!in)
            throw std::runtime_error("short shape");
    }
    void attach(Bound &op) const { op.tensor(ptr, dims, static_cast<DataType>(dtype)); }
    void upload() {
        if (file == "-")
            return;
        if (std::filesystem::file_size(file) < nbytes + offset)
            throw std::runtime_error("size " + file);
        auto page = (size_t)sysconf(_SC_PAGESIZE);
        auto skew = offset % page;
        int fd = open(file.c_str(), O_RDONLY);
        if (fd < 0)
            throw std::runtime_error("opening " + file);
        auto p = mmap(nullptr, nbytes + skew, PROT_READ, MAP_SHARED, fd, offset - skew);
        close(fd);
        if (p == MAP_FAILED)
            throw std::runtime_error("mmap " + file);
        constexpr size_t chunk = 128UL << 20;
        for (size_t i = 0; i < nbytes; i += chunk)
            device->write((uint8_t *)p + skew + i, std::min<size_t>(chunk, nbytes - i), i);
        munmap(p, nbytes + skew);
    }
    bool receipt() const { return name == "accepted_ids" || name == "accepted_counts"; }
    void zero_output() const {
        if (action == "scratch" || action == "output")
            CHECK(aclrtMemset(device->ptr, device->n, 0, device->n));
    }
    size_t last_offset(int steps) const { return steps > 1 && receipt() ? 64UL * (steps - 1) : 0; }
};
struct Progress {
    int rank;
    int64_t t0 = time_ns();
    void log(const char *phase) const {
        if (rank == 0) {
            std::printf("[native %7.3f s] %s\n", double(time_ns() - t0) / 1e9, phase);
            std::fflush(stdout);
        }
    }
};
struct Receipt {
    int64_t start = 0, end = 0;
    // Packed source slots use separate cache lines. One read per tensor
    // per launch, even with multiple complete autoregressive steps.
    int32_t count[16 * MaxReceipts]{};
    int32_t ids[16 * MaxReceipts]{};
    int64_t ready[MaxReceipts]{};
    int64_t actual_launch = 0;
    int64_t queued = 0, synced = 0, barrier_entry = 0;
};
#include "request_set.hpp"

int dispatch(int device, int rank, path stack, path folder, path target, int repeats, bool diagnostics) {
    int tp = 0, count = 0, nctx = 0, pack = 0, model = 0;
    uint64_t size = 0;
    Progress progress{rank};
    std::ifstream desc(target / ("plan" + std::to_string(rank) + ".txt"));
    desc >> tp >> count >> nctx >> size >> pack >> model;
    if (!desc || model != 8 || tp != 8 || nctx != 10 || pack != 1 || count != 159 || size != 14118912 ||
        rank < 0 || rank >= tp || repeats < 1 || repeats > 5)
        throw std::runtime_error("invalid TP8 plan");
    path output = target / ("rank" + std::to_string(rank));
    std::filesystem::create_directory(output);
    std::vector<TensorArg> args;
    std::map<std::string, size_t> fields;
    for (int i = 0; i < count; ++i) {
        args.emplace_back(desc);
        fields[args.back().name] = i;
    }
    auto field = [&](const std::string &key) -> TensorArg & { return args.at(fields.at(key)); };
    Barrier barrier(target, rank, tp);
    Environment env(device, stack);
    if (model) {
        uint64_t heaps[] = {2UL << 30, 2UL << 30, 1UL << 30, 512UL << 20};
        for (int i = 0; i < 4; i++) {
            env.config.runtime_env.ring_heap[i] = heaps[i];
            env.config.runtime_env.ring_dep_pool[i] = 131072;
        }
    }
    Group group(env, rank, tp, target, size);
    progress.log("group ready");
    {
        std::map<std::string, std::shared_ptr<Allocation>> allocated;
        std::vector<TensorArg *> upload;
        // A previous job may still be returning HBM to the driver.
        // A complete TP8 shard needs at least 64 GiB before replay.
        size_t available = 0, capacity = 0;
        for (int retry = 0; retry < 12; ++retry) {
            if (aclrtGetMemInfo(ACL_HBM_MEM, &available, &capacity) != 0 || !capacity ||
                available >= (64UL << 30))
                break;
            usleep(250000);
        }
        std::string failure;
        for (auto &arg : args) {
            if (arg.action == "window") {
                if (arg.offset + arg.nbytes > size)
                    throw std::runtime_error("window bounds");
                arg.ptr = (void *)(group.base + arg.offset);
            } else {
                auto key = (arg.file == "-" ? arg.name : arg.file + ":" + std::to_string(arg.offset));
                if (allocated.count(key)) {
                    arg.device = allocated.at(key);
                    if (arg.device->n != arg.nbytes)
                        throw std::runtime_error("alias size");
                } else {
                    try {
                        arg.device = std::make_shared<Allocation>(arg.nbytes + arg.last_offset(model));
                    } catch (const std::exception &e) {
                        failure = arg.name + " (" + std::to_string(arg.nbytes) + " bytes) " + e.what();
                        break;
                    }
                    upload.push_back(&arg);
                    allocated.emplace(key, arg.device);
                }
                arg.ptr = arg.device->ptr;
            }
        }
        // Use a separate part of the shared page for this one-time vote.
        // Do not stream a shard if any peer failed to reserve its buffers.
        auto *votes = barrier.flags + 512;
        __atomic_store_n(votes + rank, failure.empty() ? 1u : 2u, __ATOMIC_RELEASE);
        barrier.wait();
        for (int peer = 0; peer < tp; ++peer) {
            if (__atomic_load_n(votes + peer, __ATOMIC_ACQUIRE) == 1u)
                continue;
            group.shutdown(env);
            args.clear();
            allocated.clear();
            env.close();
            throw std::runtime_error(failure.empty() ? "peer could not reserve model buffers" : failure);
        }
        for (auto *arg : upload)
            arg->upload();
    }
    progress.log("resident");
    for (const auto &t : args)
        t.zero_output();
    // Keep every callable registered and every owning byte buffer alive
    // through the entire sequence.

    Bound initial(env, 1, folder / "weights.bin");
    Bound op(env, 0, folder / "decode.bin");
    for (auto key : {"routed_w13", "routed_w2", "draft_routed_w13", "draft_routed_w2"})
        field(key).attach(initial);
    initial.bind(1);
    initial.eager();
    initial.retire();
    progress.log("repacked");
    Mailbox mailbox;
    if (!rank)
        mailbox.open(device);
    auto verify_gate = [&] {
        uint32_t errors = 0;
        CHECK(aclrtMemcpy(&errors, 4, (void *)(group.base + size - 4), 4, ACL_MEMCPY_DEVICE_TO_HOST));
        if (!errors)
            return;
        if (errors & 0x80000000u) {
            uint32_t flags[64]{};
            CHECK(aclrtMemcpy(flags, sizeof(flags), (void *)(group.base + size - 2048), sizeof(flags),
                              ACL_MEMCPY_DEVICE_TO_HOST));
            for (int i = 0; i < 64; ++i)
                if (flags[i])
                    std::fprintf(stderr, "replica disagreement rank %d lane %d code %u\n", rank, i, flags[i]);
            throw std::runtime_error("replica mismatch, withholding step receipt");
        }
        throw std::runtime_error("request rendezvous timeout");
    };
    if (model && tp == 8) {
        int32_t meta[6]{};
        field("state_meta").device->read(meta, sizeof(meta));
        const auto capacity = field("draft_cos").dims.at(0);
        if (meta[0] != 1 || meta[2] < 0 || meta[2] != meta[3] || meta[4] != 7 || meta[5] <= meta[2] ||
            uint32_t(meta[5]) > capacity)
            throw std::logic_error("invalid B=1 K=7 prefix or position limit");
    }

    auto cost_file = folder / "durations.txt";
    if (setenv("LAT_DURATION_TABLE", cost_file.c_str(), 1))
        throw std::runtime_error("duration table");
    env.config.enable_chip_swimlane = 0;
    env.config.output_prefix[0] = 0;
    for (auto &arg : args)
        arg.attach(op);
    op.args.add_scalar(rank);
    for (int i = 0; i < nctx; ++i)
        op.args.add_scalar(group.dev_ctx);
    op.args.add_scalar((uint64_t)mailbox.address());
    op.attach_frames();
    op.peer_windows = group.windows;
    op.peer_capacity = group.capacity;
    int cursor = 3;
    // A complete eager call binds the resident model. Restore the request
    // after warm-up and before starting the wall clock.
    op.bind(cursor++);
    barrier.wait(true);
    op.eager();
    verify_gate();
    if (model && tp == 8) {
        int32_t width = 0;
        field("active_widths").device->read(&width, sizeof(width));
        if (width != 8)
            throw std::logic_error("incomplete verification warmup");
    }

    op.retire();
    if (diagnostics) {
        auto trace = output / "dfx";
        std::filesystem::create_directory(trace);
        if (trace.string().size() >= sizeof(env.config.output_prefix))
            throw std::runtime_error("path too long");
        std::strcpy(env.config.output_prefix, trace.c_str());
        env.config.enable_chip_swimlane = 1;
        op.bind(cursor++);
        barrier.wait();
        op.eager();
        verify_gate();
        // Only after the independent DFX invocation has completed.
        op.read_stamps(output / "stage_stamps.bin");
        op.retire();
        char msg[1024]{};
        int rc = simpler_flush_diagnostics_ctx(env.ctx, 15000, msg, sizeof(msg));
        if (rc)
            std::fprintf(stderr, "DFX %s\n", msg);
        CHECK(rc);
    }
    env.config.enable_chip_swimlane = 0;
    env.config.output_prefix[0] = 0;
    op.bind(cursor++);
    op.record();
    for (int i = 0; i < repeats; ++i) {
        auto dest = i ? output / ("repeat" + std::to_string(i)) : output;
        if (i)
            std::filesystem::create_directory(dest);
        if (!rank)
            __atomic_store_n(barrier.flags + 16 * tp, 0u, __ATOMIC_RELEASE);
        barrier.wait();
        request_set(op, barrier, args, field, rank, target, dest, model, mailbox, true, false, group.base,
                    size);
    }
    if (diagnostics)
        request_set(op, barrier, args, field, rank, target, output / "checked", model, mailbox, false, true,
                    group.base, size);
    verify_gate();
    op.remove();
    initial.remove();
    mailbox.close();
    progress.log("drained");
    barrier.wait();
    group.shutdown(env);
    args.clear();
    env.close();
    progress.log("closed");
    return 0;
}
} // namespace host
int main(int argc, char **argv) {
    if (argc != 8)
        return 2;
    try {
        return host::dispatch(std::stoi(argv[1]), std::stoi(argv[2]), argv[3], argv[4], argv[5],
                              std::stoi(argv[6]), std::stoi(argv[7]));
    } catch (const std::exception &e) {
        const char *msg = aclGetRecentErrMsg();
        std::fprintf(stderr, "Native rank %s failed: %s, %s\n", argv[2], e.what(), msg ? msg : "");
        return 1;
    }
}
