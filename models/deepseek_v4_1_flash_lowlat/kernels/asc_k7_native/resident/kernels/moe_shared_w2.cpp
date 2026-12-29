// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include "resident_kernel_entry.hpp"
#include "mxfp8_projection_m16.hpp"

using namespace dsv41;

#ifdef __DAV_CUBE__
namespace {
constexpr int InputK = 320;
constexpr int Columns = 320;

__aicore__ inline void project_shared(
    __gm__ F* input, __gm__ S* input_scales, __gm__ F* weights, __gm__ S* weight_scales,
    __gm__ float* output, int n, int col)
{
    ProjectionStage<Columns, InputK, 0, ProjectionSlot> stage;
    stage.prefetch(input, input_scales, weights, weight_scales, InputK, n, col, 0, 0);
    Acc<Columns> acc;
    TASSIGN(acc, 0);
    MxCubePipeline cube;
    cube.start();
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    for (int offset = 0; offset < InputK; offset += KTile) {
        cube.multiply<Columns, InputK, KTile>(acc, stage.activation, stage.activation_scale,
                                             stage.weight, stage.weight_scale, offset, offset);
    }
    cube.drain();
    store_acc<float, Columns>(acc, output + col, n);
}
}  // namespace
#endif

DSV41_KERNEL_ENTRY(__gm__ int64_t* args)
{
#ifdef __DAV_CUBE__
    auto* input = data<F>(args, 0);
    auto* input_scales = data<S>(args, 1);
    auto* weights = data<F>(args, 2);
    auto* weight_scales = data<S>(args, 3);
    auto* output = data<float>(args, 4);
    const int n = args[5];
    for (int col = get_block_idx(args) * Columns; col < n; col += get_block_num(args) * Columns)
        project_shared(input, input_scales, weights, weight_scales, output, n, col);
#endif
}
