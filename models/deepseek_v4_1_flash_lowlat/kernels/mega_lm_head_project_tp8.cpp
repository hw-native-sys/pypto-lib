// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// TP8 BF16 LM head with a resident activation and streamed NZ weight panels.
#include <cstdint>
#include <pto/pto-inst.hpp>
#include "tensor.h"
#include "intrinsic.h"

using namespace pto;
#if defined(__DAV_CUBE__)
namespace {
using BF = bfloat16_t;
enum Arg { X, W, OUT };
constexpr int M = 16;
constexpr int K = 5120;
constexpr int WIDTH = 16160;
constexpr int N_TILE = 128;
constexpr int FULL_TILES = WIDTH / N_TILE;
constexpr int TAIL = WIDTH % N_TILE;
constexpr int K_STAGE = 512;
constexpr int STAGES = K / K_STAGE;
constexpr int X_BYTES = M * K * sizeof(BF);
constexpr int X_STAGE_BYTES = M * K_STAGE * sizeof(BF);
constexpr int B_BYTES = K_STAGE * N_TILE * sizeof(BF);
constexpr int ACC_BYTES = M * N_TILE * sizeof(float);
// Keep identical bank addresses across the transition to the narrower tail.
constexpr int L0A_BYTES = M * 256 * sizeof(BF);
constexpr int L0B_BYTES = 128 * N_TILE * sizeof(BF);
static_assert(FULL_TILES == 126 && TAIL == 32);
static_assert(STAGES * K_STAGE == K && STAGES % 2 == 0);
static_assert(X_BYTES == 163840 && STAGES * X_STAGE_BYTES == X_BYTES);
static_assert(X_BYTES + 2 * B_BYTES <= 512 * 1024 && 2 * ACC_BYTES <= 256 * 1024);
static_assert(2 * L0A_BYTES <= 65536 && 2 * L0B_BYTES <= 65536);

__aicore__ inline __gm__ BF* data(__gm__ int64_t* args, Arg arg) {
    auto tensor = reinterpret_cast<__gm__ Tensor*>(args[arg]);
    return reinterpret_cast<__gm__ BF*>(tensor->buffer.addr) + tensor->start_offset;
}

template <int R, int C>
using Mat = Tile<TileType::Mat, BF, R, C, BLayout::ColMajor, R, C, SLayout::RowMajor>;
template <int N, int Pitch>
using ND = GlobalTensor<BF, Shape<1, 1, 1, M, N>, pto::Stride<M * Pitch, M * Pitch, M * Pitch, Pitch, 1>>;

template <int N>
__aicore__ inline void prefetch(__gm__ BF* x_gm, __gm__ BF* weight, int tile, int stage, bool load_x) {
    // pack_bf16_nz stores [N/16, K/16, 16, 16]. Each N block retains the full K pitch.
    using NZ = GlobalTensor<BF, Shape<1, N / 16, K_STAGE / 16, 16, 16>,
                            pto::Stride<K * WIDTH, K * 16, 256, 16, 1>, Layout::NZ>;
    NZ src(weight + tile * N_TILE * K + stage * K_STAGE * 16);
    const int bank = stage & 1;
    const auto flag = static_cast<event_t>(bank);
    Mat<K_STAGE, N> w;
    TASSIGN(w, X_BYTES + bank * B_BYTES);
    wait_flag(PIPE_MTE1, PIPE_MTE2, flag);
    if (load_x) {
        // Stream X one K_STAGE slab at a time on the first tile so Cube starts after
        // 16 KiB of activation traffic instead of waiting for all 160 KiB upfront.
        Mat<M, K_STAGE> x_stage;
        TASSIGN(x_stage, stage * X_STAGE_BYTES);
        ND<K_STAGE, K> x_src(x_gm + stage * K_STAGE);
        TLOAD(x_stage, x_src);
    }
    TLOAD<pto::TLoadL2Hint::NotAllocKeep>(w, src);
    set_flag(PIPE_MTE2, PIPE_MTE1, flag);
}

template <int N>
__aicore__ inline void project(Mat<M, K>& x, __gm__ BF* x_gm, __gm__ BF* weight, __gm__ BF* out,
                               int tile, int next, int iter) {
    // Preserve both reduction widths used by the generated BF16 projection.
    constexpr int K_SUB = N == TAIL ? 256 : 128;
    constexpr int STEPS = K_STAGE / K_SUB;
    static_assert(STEPS * K_SUB == K_STAGE && STEPS % 2 == 0);
    static_assert(M * K_SUB * sizeof(BF) <= L0A_BYTES && K_SUB * N * sizeof(BF) <= L0B_BYTES);
    const int acc_bank = iter & 1;
    const auto acc_ev = static_cast<event_t>(acc_bank);
    Tile<TileType::Acc, float, M, N, BLayout::ColMajor, M, N, SLayout::RowMajor, 1024> acc;
    TASSIGN(acc, acc_bank * ACC_BYTES);
    for (int stage = 0; stage < STAGES; ++stage) {
        // An even stage count leaves bank zero free for the next tile, including the tail.
        if (stage + 1 < STAGES)
            prefetch<N>(x_gm, weight, tile, stage + 1, iter == 0);
        else if (next < FULL_TILES)
            prefetch<N_TILE>(x_gm, weight, next, 0, false);
        else if (next == FULL_TILES)
            prefetch<TAIL>(x_gm, weight, next, 0, false);

        const int bank = stage & 1;
        const auto ready = static_cast<event_t>(bank);
        Mat<K_STAGE, N> w;
        TASSIGN(w, X_BYTES + bank * B_BYTES);
        wait_flag(PIPE_MTE2, PIPE_MTE1, ready);
#pragma unroll
        for (int step = 0; step < STEPS; ++step) {
            const int slot = step & 1;
            const auto flag = static_cast<event_t>(slot);
            const int k = stage * K_STAGE + step * K_SUB;
            Tile<TileType::Left, BF, M, K_SUB, BLayout::ColMajor, M, K_SUB, SLayout::RowMajor> a;
            Tile<TileType::Right, BF, K_SUB, N, BLayout::RowMajor, K_SUB, N, SLayout::ColMajor> b;
            TASSIGN(a, slot * L0A_BYTES);
            TASSIGN(b, slot * L0B_BYTES);
            wait_flag(PIPE_M, PIPE_MTE1, flag);
            TEXTRACT(a, x, 0, k);
            TEXTRACT(b, w, step * K_SUB, 0);
            if (step + 1 == STEPS)
                set_flag(PIPE_MTE1, PIPE_MTE2, ready);
            set_flag(PIPE_MTE1, PIPE_M, flag);
            wait_flag(PIPE_MTE1, PIPE_M, flag);
            if (k == 0) {
                // Ping-pong two L0C banks so tile i's Fixpipe store overlaps tile i+1's MMA.
                wait_flag(PIPE_FIX, PIPE_M, acc_ev);
                TMATMUL(acc, a, b);
            } else {
                TMATMUL_ACC(acc, acc, a, b);
            }
            set_flag(PIPE_M, PIPE_MTE1, flag);
        }
    }
    set_flag(PIPE_M, PIPE_FIX, acc_ev);
    wait_flag(PIPE_M, PIPE_FIX, acc_ev);
    ND<N, WIDTH> dst(out + tile * N_TILE);
    TSTORE(dst, acc);
    set_flag(PIPE_FIX, PIPE_M, acc_ev);
}
} // namespace
#endif

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
#if defined(__DAV_CUBE__)
    set_atomic_none();
    set_ctrl(sbitset0(get_ctrl(), pto::MAD_MODE_BIT));
    const int worker = get_block_idx(args);
    const int workers = get_block_num(args);
    auto x_gm = data(args, X);
    auto weight = data(args, W);
    auto out = data(args, OUT);
    Mat<M, K> x;
    TASSIGN(x, 0);
    for (int bank = 0; bank < 2; ++bank) {
        set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(bank));
        set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(bank));
        set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(bank));
    }
    // At most 32 workers launch, so every first panel has full width.
    prefetch<N_TILE>(x_gm, weight, worker, 0, true);
    int iter = 0;
    int tile = worker;
    for (; tile < FULL_TILES; tile += workers, ++iter)
        project<N_TILE>(x, x_gm, weight, out, tile, tile + workers, iter);
    if (tile == FULL_TILES)
        project<TAIL>(x, x_gm, weight, out, tile, tile + workers, iter);
    for (int bank = 0; bank < 2; ++bank) {
        wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(bank));
        wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(bank));
        wait_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(bank));
    }
    pipe_barrier(PIPE_ALL);
#endif
}
