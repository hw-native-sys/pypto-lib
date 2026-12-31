// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Bind Draft weight bases and quantize the captured context in one AIV-owned stage.

#include <cstdint>

#define kernel_entry context_kernel_entry
#include "mega_dspark_context_kv_tp8.cpp"
#undef kernel_entry

namespace quant_bind_wave {
using Args = __gm__ int64_t*;

enum WaveArg {
    BIND_NORM,
    BIND_FUNCTION,
    BIND_SCALE,
    BIND_BASE,
    BIND_GATE,
    BIND_BIAS,
    BIND_W13,
    BIND_S13,
    BIND_W2,
    BIND_S2,
    BIND_SW1,
    BIND_SS1,
    BIND_SW2,
    BIND_SS2,
    BIND_SW3,
    BIND_SS3,
    TARGET_HIDDEN,
    MAIN_NORM,
    KV_NORM,
    CONTEXT_WORKSPACE,
    ARG_TABLE,
    DRAFT_WORKSPACE,
    TOKENS,
    BANK_SIZE,
};

static_assert(BIND_NORM == 0 && BIND_SS3 == 15 && TARGET_HIDDEN == 16);
static_assert(CONTEXT_WORKSPACE == 19 && ARG_TABLE == 20 && DRAFT_WORKSPACE == 21);
static_assert(TOKENS == 22 && BANK_SIZE == 23);

constexpr int CONTEXT_ARG_WORDS = 11;
constexpr int TABLE_STRIDE_WORDS = 32;

template <class T>
__aicore__ inline __gm__ T* tensor_data(Args args, int index) {
    auto tensor = reinterpret_cast<__gm__ Tensor*>(args[index]);
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

__aicore__ inline void bind_layer(Args args, int layer, int banks) {
    auto workspace = reinterpret_cast<__gm__ Tensor*>(args[DRAFT_WORKSPACE]);
    auto dst = reinterpret_cast<__gm__ uint64_t*>(
                   reinterpret_cast<__gm__ uint8_t*>(workspace->buffer.addr) + workspace->start_offset + 901632) +
               layer * 16;
    const int bank = layer % banks;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        auto tensor = reinterpret_cast<__gm__ Tensor*>(args[i]);
        const int bytes = i == 0 || i == 4 ? 2 : (i <= 5 ? 4 : 1);
        const uint64_t step = static_cast<uint64_t>(tensor->shapes[0] / banks) * tensor->strides[0];
        st_dev(static_cast<uint64_t>(tensor->buffer.addr) +
                   (tensor->start_offset + static_cast<uint64_t>(bank) * step) * bytes,
               dst + i, 0);
    }
}

__aicore__ inline __gm__ int64_t* fill_context_args(Args args) {
    auto base = reinterpret_cast<__gm__ int64_t*>(tensor_data<uint8_t>(args, ARG_TABLE));
#if defined(__DAV_CUBE__)
    const int slice = 64 + get_block_idx(args);
#else
    const int slice = get_block_idx(args);
#endif
    auto table = base + slice * TABLE_STRIDE_WORDS;
    dcci(table, cache_line_t::SINGLE_CACHE_LINE);
    dcci(table + 8, cache_line_t::SINGLE_CACHE_LINE);
    table[0] = args[TARGET_HIDDEN];
    table[1] = args[MAIN_NORM];
    table[2] = args[KV_NORM];
    table[3] = args[MAIN_NORM];
    table[4] = args[MAIN_NORM];
    table[5] = args[MAIN_NORM];
    table[6] = args[MAIN_NORM];
    table[7] = args[CONTEXT_WORKSPACE];
    table[8] = args[TOKENS];
    table[9] = args[BANK_SIZE];
    table[10] = 0;
    dcci(table, cache_line_t::SINGLE_CACHE_LINE);
    dcci(table + 8, cache_line_t::SINGLE_CACHE_LINE);
    dsb(DSB_DDR);
    return table;
}
}  // namespace quant_bind_wave

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    auto context_args = quant_bind_wave::fill_context_args(args);
#if defined(__DAV_VEC__)
    const int worker = get_block_idx(context_args);
    const int banks = static_cast<int>(args[quant_bind_wave::BANK_SIZE]);
    if (worker < 3)
        quant_bind_wave::bind_layer(args, worker, banks);
    const int tokens = static_cast<int>(args[quant_bind_wave::TOKENS]);
    const int active = tokens < 0 ? 0 : (tokens > 16 ? 16 : tokens);
    set_ctrl(sbitset0(get_ctrl(), 60));
    set_mask_norm();
    set_vector_mask(-1, -1);
    if (worker < 40)
        run_dspark_quant(context_args, worker, active);
    set_flag(PIPE_V, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
    pipe_barrier(PIPE_ALL);
#else
    pipe_barrier(PIPE_ALL);
#endif
}
