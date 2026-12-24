// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#include "window.hpp"

namespace {
using namespace kimi_pair;
constexpr int MaxTile = 8192;

__aicore__ inline void sum_rows(__ubuf__ BF *tiles, __ubuf__ BF *output, uint16_t width, uint16_t peers) {
    uint16_t runs = width / 64;
    __VEC_SCOPE__ {
        auto mask = pset_b32(PAT_ALL);
        for (uint16_t j = 0; j < runs; ++j) {
            vector_bf16 raw, packed;
            vector_f32 acc, partial;
            vlds(raw, tiles, j * 64, UNPK_B16);
            vcvt(acc, raw, mask, PART_EVEN);
            for (uint16_t k = 1; k < peers; ++k) {
                vlds(raw, tiles, k * width + j * 64, UNPK_B16);
                vcvt(partial, raw, mask, PART_EVEN);
                vadd(acc, acc, partial, mask, MODE_ZEROING);
            }
            vcvt(packed, acc, mask, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(packed, output, j * 64, PK_B32, mask);
        }
    }
}

enum Mode { Gather, Scatter, Transpose, Exchange };

template <Mode Op>
__aicore__ inline void transfer(Bytes x, Bytes y, __gm__ uint64_t *ctx, int rank, int group, int bytes, int tile) {
    const int id = get_block_idx();
    const int step = get_block_num() * tile;
    Window window;
    if (!window.acquire(ctx, rank, id))
        return;
    auto tmp = reinterpret_cast<Buffer>(0);
    auto reduced = reinterpret_cast<Buffer>(16 * MaxTile);
    // Logical slots 0 and 1 have physical owners. Slots 2..group-1
    // stand for additional remote streams carried by the same peer.
    for (int base = id * tile; base < bytes; base += step) {
        const int n = bytes - base < tile ? bytes - base : tile;
        if (base >= step)
            order<PIPE_MTE3, PIPE_MTE2>();
        if constexpr (Op == Gather || Op == Exchange) {
            read_rows(tmp, x + base, 1, n, n);
            order<PIPE_MTE2, PIPE_MTE3>();
            for (int j = 0; j < group - 1; ++j)
                write_rows(window.peer + j * bytes + base, tmp, 1, n, n);
        } else {
            read_rows(tmp, x + (1 - rank) * bytes + base, 1, n, n);
            if (group > 2)
                read_rows(tmp + n, x + 2 * bytes + base, group - 2, n, bytes);
            order<PIPE_MTE2, PIPE_MTE3>();
            write_rows(window.peer + base, tmp, group - 1, n, bytes);
        }
        if constexpr (Op == Gather)
            write_rows(y + rank * bytes + base, tmp, 1, n, n);
    }
    if (!window.publish())
        return;
    for (int base = id * tile; base < bytes; base += step) {
        const int n = bytes - base < tile ? bytes - base : tile;
        if (base >= step)
            order<PIPE_MTE3, PIPE_MTE2>();
        if constexpr (Op == Scatter) {
            read_rows(tmp, x + rank * bytes + base, 1, n, n);
            read_rows(tmp + n, window.self + base, group - 1, n, bytes);
            order<PIPE_MTE2, PIPE_V>();
            sum_rows((__ubuf__ BF *)tmp, (__ubuf__ BF *)reduced, n / 2, group);
            order<PIPE_V, PIPE_MTE3>();
            write_rows(y + base, reduced, 1, n, n);
        } else {
            read_rows(tmp, window.self + base, group - 1, n, bytes);
            if constexpr (Op == Transpose)
                read_rows(tmp + (group - 1) * n, x + rank * bytes + base, 1, n, n);
            order<PIPE_MTE2, PIPE_MTE3>();
            if constexpr (Op == Exchange) {
                write_rows(y + base, tmp, 1, n, n);
            } else {
                write_rows(y + (1 - rank) * bytes + base, tmp, 1, n, n);
                if (group > 2)
                    write_rows(y + 2 * bytes + base, tmp + n, group - 2, n, bytes);
                if constexpr (Op == Transpose)
                    write_rows(y + rank * bytes + base, tmp + (group - 1) * n, 1, n, n);
            }
        }
    }
}
}  // namespace

extern "C" __global__ __vector__ void kimi_tp(__gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint64_t *ctx, int rank, int op,
                                               int group, int bytes, int tile) {
    if (op == Gather)
        transfer<Gather>(x, y, ctx, rank, group, bytes, tile);
    else if (op == Scatter)
        transfer<Scatter>(x, y, ctx, rank, group, bytes, tile);
    else if (op == Transpose)
        transfer<Transpose>(x, y, ctx, rank, group, bytes, tile);
    else
        transfer<Exchange>(x, y, ctx, rank, group, bytes, tile);
    pipe_barrier(PIPE_ALL);
}

extern "C" void run_tp(void *stream, uint8_t *x, uint8_t *y, uint64_t *ctx, int rank, int op, int group,
                       int bytes, int tile, int workers) {
    kimi_tp<<<workers, nullptr, stream>>>(x, y, ctx, rank, op, group, bytes, tile);
}
