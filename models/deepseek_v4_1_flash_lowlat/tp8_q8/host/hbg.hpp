// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once

#include <acl/acl.h>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <stdexcept>
#include <vector>
#include <memory>
#include "worker/runtime_c_api.h"
#include "task_interface/task_args.h"
#include "task_interface/call_config.h"
#include "task_interface/chip_callable_layout.h"
#include "reuse_layout.hpp"
#include <cstdint>

// The HBG caller owns the layer table for the lifetime of one recording.
namespace host {
inline void pack_layer(uint64_t *frame, const uint64_t *windows, uint64_t capacity,
                       const uint64_t *bases) {
    constexpr unsigned Short = 24;
    constexpr uint64_t stride = 16u * 5120 * 2;
    using namespace q8frame;
    static_assert(Slots == 2 * Short);
    for (int op = 0; op < Ops; ++op) {
        uint64_t *d = frame + op * Slots;
        for (unsigned a = 0; a < d[44]; ++a) {
            auto slot = d[Short + a];
            if (slot) {
                if (slot > Bases || !bases[slot - 1])
                    throw std::runtime_error("missing HBG allocation");
                d[a] += bases[slot - 1];
            }
        }
        if (op == 8 || op == 18) {
            int rank = int(d[9]);
            uint64_t page = (d[10] - 1) & 1;
            if (rank < 0 || rank >= 8 || d[12] != 8 || d[44] != 9 || d[45] != 6 || d[5] < windows[rank] ||
                d[5] - windows[rank] + 16 * stride > capacity)
                throw std::logic_error("invalid TP layer exchange window");
            uint64_t relative = d[5] - windows[rank] + (page * 8 + rank) * stride;
            for (int peer = 0; peer < 8; ++peer)
                d[15 + peer] = windows[peer] + relative;
        }
        // Keep the original layer bases: the supplied group pointers
        // and all launch signatures remain valid.
        if (op)
            std::memcpy(frame + op * Short, d, Short * sizeof(uint64_t));
    }
}

using blob = std::vector<uint8_t>;
using path = std::filesystem::path;

inline void check(int rc, const char *op) {
    if (!rc)
        return;
    throw std::runtime_error(std::string(op) + " returned " + std::to_string(rc));
}
#define CHECK(action) ::host::check((action), #action)
inline int64_t time_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
inline blob load(const path &f) {
    std::ifstream fd(f, std::ios::binary);
    if (!fd.good())
        throw std::runtime_error("No input " + f.string());
    blob b(std::filesystem::file_size(f));
    if (!fd.read((char *)b.data(), b.size()))
        throw std::runtime_error("Truncated " + f.string());
    return b;
}
struct Environment {
    int device;
    blob cpu, core, dispatcher;
    aclrtStream stream = nullptr;
    aclrtContext current = nullptr;
    CallConfig config{};
    DeviceContextHandle ctx = nullptr;
    explicit Environment(int d, path stack) : device(d) {
        path hbg = stack / "onboard/host_build_graph";
        cpu = load(hbg / "libaicpu_kernel.so");
        core = load(hbg / "aicore_kernel.o");
        dispatcher = load(stack / "dispatcher/libsimpler_aicpu_dispatcher.so");
        CHECK(aclInit(nullptr));
        CHECK(aclrtSetDevice(d));
        CHECK(aclrtGetCurrentContext(&current));
        CHECK(aclrtCreateStream(&stream));
        ctx = create_device_context();
        if (!ctx)
            throw std::runtime_error("No Simpler context");
        // A5 uses one Calendar bucket per registered rank program.
        config.set_outer_calendar_hash(0);
        RuntimeEnv memory{};
        memory.ring_heap[0] = 2ULL << 30;
        memory.ring_dep_pool[0] = 131072;
        CHECK(simpler_kernel_mode_init(ctx, d, cpu.data(), cpu.size(), core.data(), core.size(),
                                       dispatcher.data(), dispatcher.size(), &memory, 1));
    }
    void close() {
        CHECK(finalize_device(ctx));
        destroy_device_context(ctx);
        ctx = nullptr;
        CHECK(aclrtDestroyStream(stream));
        stream = nullptr;
        CHECK(aclrtResetDevice(device));
        CHECK(aclFinalize());
    }
    void sync() const { CHECK(aclrtSynchronizeStreamWithTimeout(stream, 15000)); }
};
struct Allocation {
    void *ptr = nullptr;
    size_t n;
    explicit Allocation(size_t count) : n(count) { CHECK(aclrtMalloc(&ptr, n, ACL_MEM_MALLOC_HUGE_FIRST)); }
    Allocation(const Allocation &) = delete;
    void write(const void *from, size_t size, size_t offset = 0) {
        if (size > n || offset > n - size)
            throw std::out_of_range("H2D bounds");
        CHECK(aclrtMemcpy((uint8_t *)ptr + offset, n - offset, from, size, ACL_MEMCPY_HOST_TO_DEVICE));
    }
    void read(void *to, size_t size, size_t offset = 0) const {
        if (size > n || offset > n - size)
            throw std::out_of_range("D2H bounds");
        CHECK(aclrtMemcpy(to, size, (uint8_t *)ptr + offset, size, ACL_MEMCPY_DEVICE_TO_HOST));
    }
    ~Allocation() {
        if (ptr)
            aclrtFree(ptr);
    }
};
struct Bound {
    Environment &env;
    int id;
    blob image, storage;
    void *run = nullptr;
    bool live = false;
    aclmdlRI model = nullptr;
    ChipStorageTaskArgs args{};
    std::vector<uint64_t> frames;
    std::unique_ptr<Allocation> frame_device;
    std::unique_ptr<Allocation> mesh_trace;
    static constexpr size_t StampBytes = sizeof(uint32_t) * 16 * 96;
    static constexpr size_t MeshStampBytes = sizeof(uint32_t) * 8 * 64;
    size_t trace_bytes = 0, word_bytes = 0;
    int frame_layers = 0;
    const uint64_t *peer_windows = nullptr;
    uint64_t peer_capacity = 0;
    void attach_frames() {
        if (frame_device)
            throw std::logic_error("duplicate layer table");
        frames.resize(q8frame::HostWords);
        frame_layers = q8frame::Layers;
        trace_bytes = StampBytes * frame_layers * q8frame::Steps;
        word_bytes = sizeof(uint64_t) * q8frame::Words;
        frame_device = std::make_unique<Allocation>(word_bytes + trace_bytes);
        args.add_scalar(uint64_t(frame_device->ptr));
        // Only the Host builder reads this caller-owned pointer. Chip
        // tasks receive the device address and the group length.
        args.add_scalar(uint64_t(frames.data()));
    }
    void publish_frames() {
        using namespace q8frame;
        for (int seq = 0; seq < Steps; ++seq) {
            if (frames[seq] != Magic)
                throw std::runtime_error("missing layer descriptors");
            for (int i = 0; i < frame_layers * Ops; ++i) {
                auto *entry = frames.data() + Header + seq * LayerWords * frame_layers + i * Slots;
                const auto layer = i / Ops;
                const bool projected = i % Ops == 5 && (layer < 2 || layer == 40);
                if (projected && (entry[44] != (layer == 40 ? 16 : 15) || entry[45] != 0))
                    throw std::runtime_error("invalid attention projection arguments");
                if (i == 7 && (entry[44] != 11 || entry[45] != 1))
                    throw std::runtime_error("missing Engram exchange views");
                const auto op = i % Ops;
                const bool missing = indexed_start(layer) && op < 8 && op != 3 && op != 5 &&
                                     !index_prologue(layer, op);
                if (missing) {
                    if (entry[47] || entry[44])
                        throw std::runtime_error("unexpected layer prologue");
                } else if (entry[47] != OpMagic + i || entry[44] < 1 || entry[44] + entry[45] > 23)
                    throw std::runtime_error("invalid group argument count");
                if (i % Ops == 0 && env.config.enable_chip_swimlane)
                    entry[23] = uint64_t(frame_device->ptr) + word_bytes +
                                (seq * frame_layers + i / Ops) * StampBytes;
            }
        }
        if (peer_windows) {
            if (env.config.enable_chip_swimlane) {
                mesh_trace = std::make_unique<Allocation>(Steps * frame_layers * 2 * MeshStampBytes);
                CHECK(aclrtMemset(mesh_trace->ptr, mesh_trace->n, 0, mesh_trace->n));
            }
            for (int i = 0; i < Steps * frame_layers; ++i) {
                auto frame = frames.data() + Header + i * LayerWords;
                pack_layer(frame, peer_windows, peer_capacity, frames.data() + Words + (i / Layers) * Bases);
                // The last word follows the eight bound peer pointers.
                // Leave it zero in every ordinary replay.
                if (env.config.enable_chip_swimlane) {
                    auto addr = uint64_t(mesh_trace->ptr) + i * 2 * MeshStampBytes;
                    frame[8 * 24 + 23] = addr;
                    frame[18 * 24 + 23] = addr + MeshStampBytes;
                }
            }
        }
        frame_device->write(frames.data(), word_bytes);
        if (env.config.enable_chip_swimlane)
            CHECK(aclrtMemset((uint8_t *)frame_device->ptr + word_bytes, trace_bytes, 0, trace_bytes));
    }
    void read_stamps(const path &dest) {
        if (!frame_device)
            return;
        blob b(trace_bytes);
        frame_device->read(b.data(), trace_bytes, word_bytes);
        std::ofstream out(dest, std::ios::binary);
        out.write((const char *)b.data(), b.size());
        if (!out.good())
            throw std::runtime_error("short stage timer output");
        if (mesh_trace) {
            b.resize(mesh_trace->n);
            mesh_trace->read(b.data(), b.size());
            if (std::any_of(b.begin(), b.end(), [](auto x) { return x != 0; })) {
                std::ofstream probe(dest.parent_path() / "tp_stamps.bin", std::ios::binary);
                probe.write((const char *)b.data(), b.size());
                if (!probe.good())
                    throw std::runtime_error("short TP timer output");
            }
            mesh_trace.reset();
        }
    }
    Bound(Environment &e, int index, const path &f) : env(e), id(index), image(load(f)) {
        CHECK(simpler_kernel_mode_prepare_callable(e.ctx, id, image.data(), image.size()));
        auto a = get_runtime_alignment();
        storage.resize(get_runtime_size() + a);
        run = (void *)(((uintptr_t)storage.data() + a - 1) & ~(a - 1));
    }
    void tensor(void *addr, const std::vector<uint32_t> &dims, DataType dt) {
        auto t = make_tensor_external(addr, dims.data(), dims.size(), dt, AddressSpace::DEVICE,
                                      TensorTransfer::NONE);
        args.add_tensor(t);
    }

    void bind(int step) {
        auto sig = reinterpret_cast<const ChipCallable *>(image.data());
        if (sig->sig_count() != args.tensor_count())
            throw std::logic_error("tensor signature");
        NativeRunDescriptor dd{};
        dd.generation = dd.run_id = dd.dispatch_id = step;
        if (frame_device)
            std::fill(frames.begin(), frames.end(), uint64_t(0));
        CHECK(simpler_prepare_caller_run(env.ctx, run, id, &args, &env.config, &dd));
        live = true;
        if (frame_device)
            publish_frames();
    }
    void record() {
        CHECK(aclmdlRICaptureBegin(env.stream, ACL_MODEL_RI_CAPTURE_MODE_GLOBAL));
        const int req = simpler_submit_run_on_stream(env.ctx, run, env.stream);
        const int done = aclmdlRICaptureEnd(env.stream, &model);
        CHECK(req);
        CHECK(done);
        if (!model)
            throw std::runtime_error("Empty graph");
    }
    void eager() {
        CHECK(simpler_submit_run_on_stream(env.ctx, run, env.stream));
        env.sync();
    }
    void enqueue() const { CHECK(aclmdlRIExecuteAsync(model, env.stream)); }
    void retire() {
        env.sync();
        if (model) {
            CHECK(aclmdlRIDestroy(model));
            model = nullptr;
        }
        if (live) {
            CHECK(simpler_finalize_run(env.ctx, run));
            live = false;
        }
    }
    void remove() {
        retire();
        mesh_trace.reset();
        frame_device.reset();
        CHECK(simpler_unregister_callable(env.ctx, id));
    }
};
} // namespace host
