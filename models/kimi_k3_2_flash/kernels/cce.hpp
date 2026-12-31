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

using BF = bfloat16_t;

struct Grid {
    int id;
    int workers;
    int lane;
};

template <class T> __aicore__ inline __ubuf__ T *ub(int offset) {
    return (__ubuf__ T *)(uintptr_t)offset;
}

template <pipe_t From, pipe_t To> __aicore__ inline void sync() {
    set_flag(From, To, EVENT_ID0);
    wait_flag(From, To, EVENT_ID0);
}

template <class T> __aicore__ inline void load(__ubuf__ T *dst, __gm__ T *src, int count, int width, int stride) {
    copy_gm_to_ubuf_align_v2((__ubuf__ uint8_t *)dst, (__gm__ uint8_t *)src, 0, count, width * sizeof(T), 0, 0,
                             false, 0, stride * sizeof(T), width * sizeof(T));
}

template <class T> __aicore__ inline void store(__gm__ T *dst, __ubuf__ T *src, int count, int width, int stride) {
    copy_ubuf_to_gm_align_v2((__gm__ uint8_t *)dst, (__ubuf__ uint8_t *)src, 0, count, width * sizeof(T), 0,
                             stride * sizeof(T), width * sizeof(T));
}

constexpr int Hidden = 4352, Latent = 960, DK = 64, DV = 128;

template <int S> __aicore__ inline bool live_request(int slot, int blocks, int count) {
    return slot > 0 && slot < blocks && count >= 0 && count <= S;
}

namespace prompt {
// The last 34 KiB of application UB holds one transposed TP1 head
// or up to eight TP8 slices. Other Prefill stages stay below it.
constexpr int StatePitch = DV + 8;
constexpr int StateBase = 248 * 1024 - StatePitch * DK * sizeof(float);
} // namespace prompt

// A Vector subblock consumes 64 rows of a TP8 head or 128 of a TP1
// head. The TP8 value plane fits above the smaller Q/K and gate tile.
template <int Heads> struct HeadInput {
    static constexpr int Rows = Heads == 8 ? 64 : 128;
    float query[Rows * DK];
    float key[Rows * DK];
    BF gate[Rows * DV];
};

constexpr int InputBase = 248 * 1024 - sizeof(HeadInput<64>);
static_assert(sizeof(HeadInput<8>) + 64 * DV * sizeof(float) <= sizeof(HeadInput<64>));

template <int Heads> __aicore__ inline __ubuf__ HeadInput<Heads> *head_input() {
    return ub<HeadInput<Heads>>(InputBase);
}

__aicore__ inline __ubuf__ float *head_value() {
    return ub<float>(InputBase + sizeof(HeadInput<8>));
}

// In the last full TP8 wave, the eight row ranges each provide
// 32 rows to the first Wo tile and 32 to the second. The two tiles
// are contiguous in scratch. FIX restores their original row order.
struct OutputTail {
    static constexpr int Strips = 8;
    static constexpr int Stride = HeadInput<8>::Rows;
    static constexpr int Chunk = Stride / 2;
    static constexpr int Tile = Chunk * Strips;
    // Each TP1 lane owns a full head. Release 80 contiguous rows
    // and overlap their projection with the remaining 48 rows.
    static constexpr int Tp1Chunk = HeadInput<64>::Rows * 5 / 8;
    static constexpr int Signal = 6, Release = 7;
};

#ifdef __DAV_CUBE__
// Wait for the MX payloads and scales of all heads. Vector workers
// can keep processing the suffix while Cube projects these rows.
__aicore__ inline void wait_for_output_rows() {
    wait_intra_block(PIPE_S, OutputTail::Signal);
    wait_intra_block(PIPE_S, OutputTail::Signal + 16);
    ffts_cross_core_sync(PIPE_FIX, (1u << 8) | 1u);
    wait_flag_dev(PIPE_S, 1);
}
#endif

// The two Vector subblocks release their head input and finish writing
// the previous output. On a full grid the next head can go directly to
// those same subblocks. Only Wo has to wait for outputs from all heads.
__aicore__ inline void end_stage(bool defer_wait = false) {
    pipe_barrier(PIPE_ALL);
#ifdef __DAV_CUBE__
    wait_intra_block(PIPE_S, 0);
    wait_intra_block(PIPE_S, 16);
    ffts_cross_core_sync(PIPE_FIX, (1u << 8) | 1u);
    if (defer_wait)
        return;
    wait_flag_dev(PIPE_S, 1);
    set_intra_block(PIPE_S, 2);
    set_intra_block(PIPE_S, 18);
#elif defined(__DAV_VEC__)
    set_intra_block(PIPE_MTE3, 0);
    if (!defer_wait)
        wait_intra_block(PIPE_S, 2);
#endif
}
