// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include "resident_kernel_entry.hpp"
#include "activation_mxfp8_m16.hpp"

using namespace dsv41;

#ifdef __DAV_VEC__
template <bool SwiGLU>
__aicore__ inline void run(__gm__ int64_t* args)
{
    auto* gate = data<bfloat16_t>(args, 0);
    auto* up = data<bfloat16_t>(args, 1);
    auto* weights = data<float>(args, 2);
    auto* counts = data<int32_t>(args, 3);
    auto* payload = data<F>(args, 4);
    auto* scales = data<uint8_t>(args, 5);
    auto* gate_desc = reinterpret_cast<__gm__ Tensor*>(args[0]);
    auto* up_desc = reinterpret_cast<__gm__ Tensor*>(args[1]);
    int gate_stride = gate_desc->strides[gate_desc->ndims - 2];
    int up_stride = up_desc->strides[up_desc->ndims - 2];
    int width = args[6], valid_width = args[7], batches = args[8];
    Vec64<bfloat16_t> gt, ut;
    Tile<TileType::Vec, float, 1, M> wt;
    Vec64<F> dst;
    ScalePair pair;
    TASSIGN(gt, 0);
    TASSIGN(ut, 2048);
    TASSIGN(wt, 4096);
    TASSIGN(dst, 4160);
    TASSIGN(pair, 5184);
    using Input = GM<bfloat16_t, M, KTile>;
    using Output = GM<F, M, KTile>;
    using Weights = GlobalTensor<float, Shape<1, 1, 1, 1, M>, pto::Stride<1, 1, 1, 1, 1>>;
    using Scales = GlobalTensor<uint8_t, Shape<1, 1, 1, 1, M * Groups>, pto::Stride<1, 1, 1, 1, 1>>;
    for (int task = get_block_idx(args); task < batches * (width / KTile); task += get_block_num(args)) {
        int batch = task / (width / KTile);
        int col = task % (width / KTile) * KTile;
        int rows = static_cast<int>(__builtin_cce_ld_dev(reinterpret_cast<__gm__ uint32_t*>(counts + batch), 0));
        if (rows == 0) continue;
        int offset = batch * M * width + col;
        Input gg(gate + batch * M * gate_stride + col,
                 typename Input::Shape(M, KTile), typename Input::Stride(M, gate_stride));
        TLOAD(gt, gg);
        if constexpr (SwiGLU) {
            Input ug(up + batch * M * up_stride + col,
                     typename Input::Shape(M, KTile), typename Input::Stride(M, up_stride));
            TLOAD(ut, ug);
            Weights wg(weights + batch * M);
            TLOAD(wt, wg);
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        int columns = valid_width - col;
        if (columns > KTile) columns = KTile;
        if (columns < 0) columns = 0;
        quantize_panel<SwiGLU>(dst.data(), pair.data(), gt.data(), ut.data(), wt.data(), rows, columns);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        Output out(payload + offset, typename Output::Shape(M, KTile), typename Output::Stride(M, width));
        const int scale_offset = (batch * width + col) / Group * M;
        Scales code(scales + scale_offset);
        TSTORE(out, dst);
        TSTORE(code, pair);
        if (task + get_block_num(args) < batches * (width / KTile)) {
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        }
    }
}
#endif

DSV41_KERNEL_ENTRY(__gm__ int64_t* args)
{
#ifdef __DAV_VEC__
    if (args[9]) run<true>(args);
    else run<false>(args);
#endif
}
