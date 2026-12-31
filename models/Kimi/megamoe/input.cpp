// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#include "shared.hpp"

namespace kimi_input {
using BF = bfloat16_t;
constexpr int Width = 7168;
constexpr int Scale = Width / 32;
constexpr int Channels = 1024;
constexpr int Parts = Width / Channels;
constexpr int Bank = 16384;
static_assert(Parts * Channels == Width && Channels / 32 == 32);
static_assert(Width + Scale <= Bank && Bank * 2 <= 192 * 1024);
} // namespace kimi_input

// A TP8 packet consists of all local E4M3 rows followed by their E8M0
// scales. The two ranges are already in the latent projection's layout.
// Each worker owns 32 scales, so even the scale stores use full blocks.
extern "C" __global__ __vector__ void kimi_mx_packet(__gm__ bfloat16_t *x, __gm__ uint8_t *packet, int rows) {
#ifdef __DAV_VEC__
    kimi_moe::pack_input<4>(x, packet, rows, get_block_idx(), get_block_num());
#endif
}

// AllGather preserves rank order. Separate each rank's two byte ranges
// while the latent projection reads the local packet on the main stream.
extern "C" __global__ __vector__ void kimi_mx_unpack(__gm__ uint8_t *packets, __gm__ uint8_t *data,
                                                       __gm__ uint8_t *scales, int rows) {
#ifdef __DAV_VEC__
    using namespace kimi_input;
    using namespace kimi_pair;
    int step = get_block_num();
    for (int i = get_block_idx(); i < 8 * rows; i += step) {
        int side = (i / step) & 1;
        auto event = static_cast<event_t>(side);
        auto buf = reinterpret_cast<Buffer>(side * Bank);
        int local = i % rows;
        auto packet = packets + (i / rows) * rows * (Width + Scale);
        if (i >= 2 * step)
            wait_flag(PIPE_MTE3, PIPE_MTE2, event);
        read_rows(buf, packet + local * Width, 1, Width, 0);
        read_rows(buf + Width, packet + rows * Width + local * Scale, 1, Scale, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, event);
        wait_flag(PIPE_MTE2, PIPE_MTE3, event);
        write_rows(data + i * Width, buf, 1, Width, 0);
        write_rows(scales + i * Scale, buf + Width, 1, Scale, 0);
        if (i + 2 * step < 8 * rows)
            set_flag(PIPE_MTE3, PIPE_MTE2, event);
    }
    pipe_barrier(PIPE_ALL);
#endif
}

extern "C" void run_mx_packet(void *stream, bfloat16_t *x, uint8_t *packet, int rows, int workers) {
    kimi_mx_packet<<<workers, nullptr, stream>>>(x, packet, rows);
}

extern "C" void run_mx_unpack(void *stream, uint8_t *packets, uint8_t *data, uint8_t *codes, int rows, int workers) {
    kimi_mx_unpack<<<workers, nullptr, stream>>>(packets, data, codes, rows);
}
