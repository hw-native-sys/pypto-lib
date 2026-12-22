// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// CPU-only replay of the HBG orchestration builder. Backing addresses are
// virtual labels, never dereferenced. No device or model bytes are involved.
#include "host_build_graph/runtime.h"
#include "host_build_graph/host/orchestrator.h"
#include "host_build_graph/host/orch_ops.h"
#include "host_build_graph/runtime_core.h"
#include "host_build_graph/shared_memory.h"
#include <dlfcn.h>
#include "host_build_graph/host/heap_planner.h"
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>
#include <unordered_map>
#include <memory>
#include "reuse_layout.hpp"

extern "C" __attribute__((visibility("default"))) int inspect_hbg(const char *image, const char *plan,
                                                                  const char *report, int publish) {
    std::ifstream in(plan);
    int ranks, n, ctx, pack, model;
    size_t region;
    in >> ranks >> n >> ctx >> region >> pack >> model;
    if (!in || n > CHIP_MAX_TENSOR_ARGS || n < 1)
        return 2;
    std::vector<simpler::hbg::Tensor> inputs;
    inputs.reserve(n);
    std::unordered_map<std::string, uint64_t> labels;
    uint64_t cursor = 1ULL << 44;
    ChipTaskArgs args;
    for (int i = 0; i < n; ++i) {
        std::string action, field, file;
        uint64_t start, bytes;
        int dtype, ndim;
        in >> action >> field >> file >> start >> bytes >> dtype >> ndim;
        if (!in || ndim > 12 || !ndim)
            return 3;
        uint32_t dims[12]{};
        for (int j = 0; j < ndim; j++)
            in >> dims[j];
        std::string key = file == "-" ? field : file + ":" + std::to_string(start);
        if (!labels.count(key)) {
            labels[key] = cursor;
            cursor += (bytes + 8191) & ~4095ULL;
        }
        uint64_t addr = action == "window" ? (1ULL << 43) + start : labels.at(key);
        inputs.push_back(
            simpler::hbg::make_tensor_external((void *)addr, dims, ndim, static_cast<DataType>(dtype)));
        args.add_input(inputs.back());
    }
    if (ctx >= 0)
        args.add_scalar(int32_t(0));
    for (int i = 0; i < ctx; ++i)
        args.add_scalar(uint64_t(1) << 42);
    if (publish & 1)
        args.add_scalar(uint64_t(1) << 40);
    std::vector<uint64_t> frames;
    if (publish & 2) {
        frames.resize(q8frame::HostWords);
        args.add_scalar(uint64_t(1) << 39);
        args.add_scalar(uint64_t(frames.data()));
    }
    auto lib = dlopen(image, RTLD_LOCAL | RTLD_NOW);
    if (!lib) {
        std::fprintf(stderr, "dlopen %s\n", dlerror());
        return 4;
    }
    auto bind = (void (*)(OrchContext *))dlsym(lib, "framework_bind_orch_context");
    auto run = (void (*)(const ChipTaskArgs &))dlsym(lib, "aicpu_orchestration_entry");
    auto finish = (void (*)())dlsym(lib, "framework_finish_orch");
    if (!bind || !run || !finish)
        return 5;
    constexpr int max_tasks = CHIP_DEFAULT_GRAPH_TASKS;
    auto size = SharedMemoryHandle::calculate_size(max_tasks);
    void *memory = nullptr;
    if (posix_memalign(&memory, CHIP_ALIGN_SIZE, size))
        return 6;
    std::unique_ptr<void, decltype(&free)> backing(memory, free);
    auto offsets = sm_layout::segment_offsets(max_tasks);
    std::memset(memory, 0, offsets.storage);
    OrchestratorState state{};
    if (!state.init(memory, (void *)HEAP_VIRTUAL_BASE, 1ULL << 38, max_tasks))
        return 7;
    SharedMemoryHandle sm{};
    if (!sm.init(memory, size, max_tasks))
        return 8;
    OrchContext oc{};
    oc.orchestrator = &state;
    oc.retain_graph_config_id = true;
    orch_bind_ops(&oc);
    auto target = *oc.ops;
    target.submit_indirect_task = [](OrchContext *c, const MixedKernels &k, const CoreTaskArgs &a,
                                     const simpler::hbg::IndirectTensorInput *r, uint32_t n) {
        return c->orchestrator->submit_task(k, a, r, n);
    };
    oc.ops = &target;
    state.total_cluster_count = 32;
    state.total_aiv_count = 64;
    bind(&oc);
    rt_scope_begin(&oc);
    run(args);
    rt_scope_end(&oc);
    rt_orchestration_done(&oc);
    finish();
    bind(nullptr);
    auto *t = (ChipTaskStorage *)((uint8_t *)memory + offsets.storage);
    std::ofstream out(report);
    for (int i = 0; i < state.task_allocator.active_count(); ++i) {
        auto &slot = t[i].slot;
        auto &p = t[i].payload;
        out << i << " " << (int)slot.task_kind << " " << slot.logical_block_num;
        for (int k : t[i].task.kernel_id)
            out << " " << k;
        out << " |";
        for (int j = 0; j < p.fanin_count; ++j)
            out << " " << p.fanin_data()[j];
        out << " |";
        for (int j = 0; j < p.tensor_count; ++j) {
            auto &x = p.tensor_data()[j];
            out << " " << x.buffer.addr << "/" << x.start_offset << "/" << x.buffer.size;
        }
        out << " |";
        for (int j = 0; j < p.scalar_count; ++j)
            out << " " << p.scalar_data()[j];
        out << "\n";
    }
    if (!frames.empty()) {
        std::ofstream raw(std::string(report) + ".frames", std::ios::binary);
        raw.write(reinterpret_cast<const char *>(frames.data()), frames.size() * sizeof(uint64_t));
        if (!raw.good())
            return 10;
    }
    if (state.is_fatal()) return 12;
    dlclose(lib);
    return out.good() ? 0 : 9;
}
