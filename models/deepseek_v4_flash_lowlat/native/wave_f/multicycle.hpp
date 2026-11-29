// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once

#include <cstdint>

#include "orchestration_api.h"
#include "request_carry.hpp"
#include "tensor.h"

namespace lowlat::multicycle {

inline constexpr int kDepthMask = 0xff;
inline constexpr int kEosMode = 1 << 8;
inline constexpr int kMaxDepth = 8;
inline constexpr int kVerifyWidth = 6;
inline constexpr int kEosToken = 1;
inline constexpr int kStateWords = 4;
inline constexpr int kControlWords = 16;
inline constexpr uint32_t kRemaining[] = {2};
inline constexpr uint32_t kLastToken[] = {3};

struct Cycle {
    int index;

    int output_row() const { return index; }
    int scratch_bank() const { return index % 2; }
};

struct Commit {
    TaskId state_ready;
    Tensor eos_wire;
    TaskId drafter_cleanup;
    TaskId markov_ready;
    TaskId history_retired;
};

struct StateKernels {
    int publish;
    int wait;
    int finalize;
};

struct StateOperands {
    const Tensor& epoch;
    const Tensor& control;
    const Tensor& emitted;
    const Tensor& local_wire;
    const Tensor& state_window;
    const Tensor& state_signal;
    const Tensor& request_state;
};

inline TaskId submit_state_commit(StateKernels kernels, const StateOperands& tensors, bool eos,
                                  int rank, uint64_t window_ctx, uint64_t signal_ctx, TaskId history_ack) {
    CoreTaskArgs publish;
    publish.add_input(tensors.epoch);
    publish.add_input(tensors.control);
    publish.add_inout(tensors.local_wire);
    publish.add_inout(tensors.state_window);
    publish.add_inout(tensors.state_signal);
    if (eos) {
        publish.add_input(tensors.emitted);
    }
    publish.add_scalar(rank);
    publish.add_scalar(window_ctx);
    publish.add_scalar(signal_ctx);
    publish.set_dependencies(&history_ack, history_ack.is_valid() ? 1 : 0);
    const TaskId sent = rt_submit_aiv_task(kernels.publish, publish).task_id();

    CoreTaskArgs wait;
    wait.add_input(tensors.epoch);
    wait.add_input(tensors.state_signal);
    wait.add_scalar(signal_ctx);
    const TaskId received = rt_submit_aiv_task(kernels.wait, wait).task_id();

    CoreTaskArgs finalize;
    finalize.add_input(tensors.state_window);
    finalize.add_inout(tensors.request_state);
    if (eos) {
        finalize.add_inout(tensors.local_wire);
    }
    finalize.add_scalar(window_ctx);
    const TaskId deps[] = {sent, received};
    finalize.set_dependencies(deps, 2);
    return rt_submit_aiv_task(kernels.finalize, finalize).task_id();
}

inline TaskId join(const TaskId* deps, uint32_t count) {
    CoreTaskArgs args;
    args.set_dependencies(deps, count);
    return rt_submit_dummy_task(args).task_id();
}

inline TaskId exit_fence(const Commit& commit, const Tensor& epoch, const Tensor& arrival, int rank,
                         uint64_t arrival_ctx, int publish_fid, int wait_fid) {
    const TaskId local_deps[] = {commit.drafter_cleanup, commit.markov_ready, commit.history_retired};
    const TaskId local_exit = join(local_deps, 3);
    CoreTaskArgs publish;
    publish.add_input(epoch);
    publish.add_inout(arrival);
    publish.add_scalar(rank);
    publish.add_scalar(arrival_ctx);
    publish.set_dependencies(&local_exit, 1);
    const TaskId sent = rt_submit_aiv_task(publish_fid, publish).task_id();

    CoreTaskArgs wait;
    wait.add_input(epoch);
    wait.add_input(arrival);
    wait.add_scalar(rank);
    wait.add_scalar(arrival_ctx);
    wait.set_dependencies(&sent, 1);
    const TaskId received = rt_submit_aiv_task(wait_fid, wait).task_id();
    const TaskId global_deps[] = {sent, received};
    return join(global_deps, 2);
}

template <typename SubmitCycle, typename SubmitFence>
void run_parent(int policy, const Tensor& state, const Tensor& control, const Tensor& emitted,
                const Tensor* route_arena, SubmitCycle submit_cycle, SubmitFence submit_fence) {
    const int depth = policy & kDepthMask;
    const bool eos = (policy & kEosMode) != 0;
    if (depth < 1 || depth > kMaxDepth || (policy & ~(kEosMode | kDepthMask)) ||
        state.ndims != 1 || state.shapes[0] != kStateWords ||
        control.ndims != 2 || control.shapes[0] < depth || control.shapes[1] != kControlWords ||
        emitted.ndims != 2 || emitted.shapes[0] < depth || emitted.shapes[1] != kVerifyWidth) {
        rt_report_fatal(SIMPLER_ERROR_INVALID_ARGS, "Invalid LowLat parent depth or output shape");
        return;
    }
    if (route_arena != nullptr && (route_arena->ndims != 2 ||
        route_arena->shapes[0] < depth * request_carry::kRows || route_arena->shapes[1] != request_carry::kWords)) {
        rt_report_fatal(SIMPLER_ERROR_INVALID_ARGS, "Invalid LowLat route arena shape");
        return;
    }

    int64_t remaining = get_tensor_data<int64_t>(state, 1, kRemaining);
    if (remaining <= 0 || (eos && get_tensor_data<int64_t>(state, 1, kLastToken) == kEosToken)) {
        return;
    }
    if (route_arena != nullptr) {
        request_carry::initialize_routes(*route_arena, depth);
    }
    TaskId gate = TaskId::invalid();
    for (int index = 0; index < depth; ++index) {
        const Commit commit = submit_cycle(Cycle{index}, eos, gate);
        if (index + 1 == depth) {
            break;
        }
        if (eos || remaining <= kVerifyWidth) {
            // Finalize imports rank zero's terminal bit on every rank. The
            // owner task ties both reads to the committed generation.
            Tensor committed = state;
            committed.owner_task_id = commit.state_ready;
            remaining = get_tensor_data<int64_t>(committed, 1, kRemaining);
            if (remaining <= 0) {
                break;
            }
            if (eos) {
                Tensor wire = commit.eos_wire;
                wire.owner_task_id = commit.state_ready;
                if (get_tensor_data<int64_t>(wire, 1, kLastToken) < 0) {
                    break;
                }
            }
        } else {
            remaining -= kVerifyWidth;
        }
        gate = submit_fence(commit);
    }
}

}  // namespace lowlat::multicycle
