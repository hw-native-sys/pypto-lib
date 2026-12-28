// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Run the grouped Draft context projection and the three-layer KV window publish in one semantic stage.

#include <cstdint>

#define kernel_entry context_kernel_entry
#include "mega_dspark_context_kv_tp8.cpp"
#undef kernel_entry

namespace tail_wave {
using Args = __gm__ int64_t*;

enum WaveArg {
    TARGET_HIDDEN,
    MAIN_PROJ_WEIGHT,
    MAIN_PROJ_SCALE,
    WKV,
    WKV_SCALE,
    MAIN_NORM_WEIGHT,
    KV_NORM_WEIGHT,
    CONTEXT_ROPE_COS,
    CONTEXT_ROPE_SIN,
    CONTEXT_SLOTS,
    WINDOW_CACHE,
    CONTEXT_WORKSPACE,
    ARG_TABLE,
    TOKENS,
    BANK_SIZE,
};

static_assert(TARGET_HIDDEN == 0 && CONTEXT_WORKSPACE == 11 && ARG_TABLE == 12);
static_assert(TOKENS == 13 && BANK_SIZE == 14);

constexpr int CONTEXT_ARG_WORDS = 11;
constexpr int MODE2_OFFSET = 0;
constexpr int MODE3_OFFSET = CONTEXT_ARG_WORDS;
constexpr int TABLE_STRIDE_WORDS = 32;

template <class T>
__aicore__ inline __gm__ T* tensor_data(Args args, int index) {
    auto tensor = reinterpret_cast<__gm__ Tensor*>(args[index]);
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

__aicore__ inline __gm__ int64_t* argument_table(Args args) {
    auto base = reinterpret_cast<__gm__ int64_t*>(tensor_data<uint8_t>(args, ARG_TABLE));
#if defined(__DAV_CUBE__)
    const int slice = 64 + get_block_idx(args);
#else
    const int slice = get_block_idx(args);
#endif
    auto table = base + slice * TABLE_STRIDE_WORDS;
    dcci(table, cache_line_t::SINGLE_CACHE_LINE);
    dcci(table + 8, cache_line_t::SINGLE_CACHE_LINE);
    dcci(table + 16, cache_line_t::SINGLE_CACHE_LINE);
    return table;
}

__aicore__ inline void fill_mode2(Args args, __gm__ int64_t* table) {
    auto dst = table + MODE2_OFFSET;
    dst[0] = args[MAIN_PROJ_WEIGHT];
    dst[1] = args[MAIN_PROJ_SCALE];
    dst[2] = args[WKV];
    dst[3] = args[WKV_SCALE];
    dst[4] = args[MAIN_NORM_WEIGHT];
    dst[5] = args[MAIN_NORM_WEIGHT];
    dst[6] = args[MAIN_NORM_WEIGHT];
    dst[7] = args[CONTEXT_WORKSPACE];
    dst[8] = args[TOKENS];
    dst[9] = args[BANK_SIZE];
    dst[10] = 2;
}

__aicore__ inline void fill_mode3(Args args, __gm__ int64_t* table) {
    auto dst = table + MODE3_OFFSET;
    dst[0] = args[TARGET_HIDDEN];
    dst[1] = args[MAIN_NORM_WEIGHT];
    dst[2] = args[KV_NORM_WEIGHT];
    dst[3] = args[CONTEXT_ROPE_COS];
    dst[4] = args[CONTEXT_ROPE_SIN];
    dst[5] = args[CONTEXT_SLOTS];
    dst[6] = args[WINDOW_CACHE];
    dst[7] = args[CONTEXT_WORKSPACE];
    dst[8] = args[TOKENS];
    dst[9] = args[BANK_SIZE];
    dst[10] = 3;
}
}  // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    auto table = tail_wave::argument_table(args);
    tail_wave::fill_mode2(args, table);
    tail_wave::fill_mode3(args, table);
    dcci(table, cache_line_t::SINGLE_CACHE_LINE);
    dcci(table + 8, cache_line_t::SINGLE_CACHE_LINE);
    dcci(table + 16, cache_line_t::SINGLE_CACHE_LINE);
    dsb(DSB_DDR);

    ::context_kernel_entry(table + tail_wave::MODE2_OFFSET);

#if defined(__DAV_CUBE__)
    const int cube_worker = get_block_idx(table + tail_wave::MODE2_OFFSET);
    dsb(DSB_DDR);
    set_flag(PIPE_S, PIPE_FIX, EVENT_ID7);
    wait_flag(PIPE_S, PIPE_FIX, EVENT_ID7);
    mega_sync::aic_signal<5>();
    if (cube_worker < 24)
        mega_sync::aic_forward_to_aiv<5, 11, true, false>();
    else
        mega_sync::aic_wait<5, PIPE_FIX>();
#endif

#if defined(__DAV_VEC__)
    const int worker = get_block_idx(table + tail_wave::MODE3_OFFSET);
    const int tokens = static_cast<int>(args[tail_wave::TOKENS]);
    const int active = tokens < 0 ? 0 : (tokens > 16 ? 16 : tokens);
    const int bank_size = static_cast<int>(args[tail_wave::BANK_SIZE]);
    set_ctrl(sbitset0(get_ctrl(), 60));
    set_mask_norm();
    set_vector_mask(-1, -1);
    if (worker < 24) {
        wait_intra_block(PIPE_S, 11);
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID7);
        ::run_ctx_window_publish(table + tail_wave::MODE3_OFFSET, worker, active, bank_size);
    }
    set_flag(PIPE_V, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
    pipe_barrier(PIPE_ALL);
#else
    pipe_barrier(PIPE_ALL);
#endif
}
