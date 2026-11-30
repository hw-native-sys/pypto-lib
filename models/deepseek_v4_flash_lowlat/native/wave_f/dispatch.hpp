// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once

#include <algorithm>
#include <stdexcept>

#include <cstdint>

#include "orchestration_api.h"
#include "tensor.h"

namespace lowlat::wave_f {

inline constexpr int kCubeBlocks = 24;
inline constexpr int kPackBlocks = 20;

struct MarkovOperands {
    const Tensor& embeddings;
    const Tensor& w2;
    const Tensor& base_logits;
    const Tensor& winners;
    const Tensor& fifo;
    const Tensor& epoch;
    const Tensor& pairs;
    const Tensor& arrivals;
    const Tensor& ids;
    const Tensor& w1;
};

inline TaskId submit_markov(MixedKernels kernels, const MarkovOperands& tensors, int active_chunks,
                            int vocab_start, int rank, int bank, uint64_t pairs_ctx, uint64_t arrivals_ctx,
                            TaskId initial_embedding) {
    CoreTaskArgs args;
    args.add_inout(tensors.embeddings);
    args.add_input(tensors.w2);
    args.add_input(tensors.base_logits);
    args.add_inout(tensors.winners);
    args.add_inout(tensors.fifo);
    args.add_input(tensors.epoch);
    args.add_inout(tensors.pairs);
    args.add_inout(tensors.arrivals);
    args.add_inout(tensors.ids);
    args.add_input(tensors.w1);
    args.add_scalar(active_chunks);
    args.add_scalar(vocab_start);
    args.add_scalar(rank);
    args.add_scalar(bank);
    args.add_scalar(pairs_ctx);
    args.add_scalar(arrivals_ctx);
    const int workers = std::min<int>(kCubeBlocks, rt_available_cluster_count());
    // The eight peer publishers require four mixed clusters.
    if (workers < 4) {
        throw std::runtime_error("Native Markov requires at least four mixed clusters");
    }
    args.launch_spec.set_block_num(workers);
    args.launch_spec.set_require_sync_start(true);
    args.set_allow_early_resolve(true);
    args.set_dependencies(&initial_embedding, 1);
    return rt_submit_task(kernels, args).task_id();
}

struct GatePack {
    TaskId gate;
    TaskId pack;

    TaskId submit_activation(int fid, CoreTaskArgs& consumer) const {
        const TaskId deps[] = {gate, pack};
        consumer.set_dependencies(deps, 2);
        return rt_submit_aiv_task(fid, consumer).task_id();
    }
};

inline GatePack submit_gate_and_pack(MixedKernels gate_kernels, int pack_fid, CoreTaskArgs& route_pack,
                                    const Tensor& route_ids, const Tensor& q8, const Tensor& w1, const Tensor& w3,
                                    const Tensor& gate_dots, const Tensor& up_dots, TaskId routes_ready) {
    CoreTaskArgs gate;
    gate.add_inout(gate_dots);
    gate.add_inout(up_dots);
    gate.add_input(route_ids);
    gate.add_input(q8);
    gate.add_input(w1);
    gate.add_input(w3);
    gate.launch_spec.set_block_num(kCubeBlocks);
    gate.set_allow_early_resolve(true);
    gate.set_dependencies(&routes_ready, 1);
    const TaskId gate_ready = rt_submit_task(gate_kernels, gate).task_id();

    route_pack.launch_spec.set_block_num(kPackBlocks);
    route_pack.set_allow_early_resolve(true);
    route_pack.set_dependencies(&routes_ready, 1);
    const TaskId pack_ready = rt_submit_aiv_task(pack_fid, route_pack).task_id();
    return {gate_ready, pack_ready};
}

}  // namespace lowlat::wave_f
