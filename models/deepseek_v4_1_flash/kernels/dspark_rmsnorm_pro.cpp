// Copyright (c) PyPTO Contributors.
// SPDX-License-Identifier: CANN-Open-Software-License-2.0

#ifndef REGISTER_BASE
#define REGISTER_BASE
#endif

#include "dspark_rmsnorm_pro_generated.h"
#include "intrinsic.h"
#include "tensor.h"

namespace {

__aicore__ inline __gm__ bfloat16_t* bf16_data(int64_t slot) {
    auto* desc = reinterpret_cast<__gm__ Tensor*>(slot);
    auto* bytes = reinterpret_cast<__gm__ uint8_t*>(desc);
    dcci(bytes, SINGLE_CACHE_LINE);
    dcci(bytes + 64, SINGLE_CACHE_LINE);
    return reinterpret_cast<__gm__ bfloat16_t*>(desc->buffer.addr) + desc->start_offset;
}

}  // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    auto* source = bf16_data(args[0]);
    auto* weight = bf16_data(args[1]);
    auto* output = bf16_data(args[2]);
    const auto rows = static_cast<int32_t>(args[3]);
    dspark_rmsnorm_pro_impl(source, weight, output, rows, get_block_idx(args), get_block_num(args));
    pipe_barrier(PIPE_ALL);
}
