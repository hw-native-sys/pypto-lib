// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Double-buffered W2 restore with distinct PyPTO payload and scale buffers.
#pragma once

#include "commands.hpp"

namespace draft_ffn::direct {
template <int M>
using Raw = Tile<TileType::Vec, float, M, N, BLayout::RowMajor, M, N, SLayout::NoneBox, 512>;
using Total = Raw<Tokens>;

#ifdef __DAV_CUBE__
constexpr int SW2_L1_X = LocalContract::L1::kSharedX, SW2_L1_SX = LocalContract::L1::kSharedSX;
constexpr int SW2_L1_W = LocalContract::L1::kSharedW, SW2_L1_SW = LocalContract::L1::kSharedSW;
constexpr int SW2_L0C_ACC = 20480;
constexpr int SHARED_W2_K = 320, MX_GROUP = 32, W2_N = N, T_PAD = 16;
static_assert(SW2_L1_SW + N * 10 <= 65536);
// Keep shared W2 in the PyPTO NZ orientation. TEXTRACT transposes into L0B.
template <typename Prefetch>
__aicore__ inline void aic_compute_shared_w2_with_prefetch(Args args, int w2_col, Prefetch prefetch) {
    constexpr int G = SHARED_W2_K / MX_GROUP; // 10
    using MatX =
        Tile<TileType::Mat, F8, T_PAD, SHARED_W2_K, BLayout::ColMajor, T_PAD, SHARED_W2_K, SLayout::RowMajor, 512>;
    using MatSX = Tile<TileType::Mat, E8, T_PAD, G, BLayout::RowMajor, T_PAD, G, SLayout::RowMajor, 32>;
    using MatW =
        Tile<TileType::Mat, F8, SHARED_W2_K, W2_N, BLayout::ColMajor, SHARED_W2_K, W2_N, SLayout::RowMajor, 512>;
    using MatSW = Tile<TileType::Mat, E8, G, W2_N, BLayout::ColMajor, G, W2_N, SLayout::ColMajor, 32>;
    using LeftA = Tile<TileType::Left, F8, T_PAD, 64, BLayout::ColMajor, T_PAD, 64, SLayout::RowMajor, 512>;
    using ScaleA = Tile<TileType::ScaleLeft, E8, T_PAD, 2, BLayout::RowMajor, T_PAD, 2, SLayout::RowMajor, 32>;
    using RightB = Tile<TileType::Right, F8, 64, W2_N, BLayout::RowMajor, 64, W2_N, SLayout::ColMajor, 512>;
    using ScaleB = Tile<TileType::ScaleRight, E8, 2, W2_N, BLayout::ColMajor, 2, W2_N, SLayout::ColMajor, 32>;
    using AccT = Tile<TileType::Acc, float, T_PAD, W2_N, BLayout::ColMajor, T_PAD, W2_N, SLayout::RowMajor, 1024>;

    MatX mx;
    TASSIGN(mx, SW2_L1_X);
    MatSX msx;
    TASSIGN(msx, SW2_L1_SX);
    MatW mw;
    TASSIGN(mw, SW2_L1_W);
    MatSW msw;
    TASSIGN(msw, SW2_L1_SW);

    GlobalTensor<F8, pto::Shape<1, 1, 1, T_PAD, SHARED_W2_K>, pto::Stride<5120, 5120, 5120, SHARED_W2_K, 1>,
                 pto::Layout::ND>
        gx(data<F8>(args, SHARED_X));
    GlobalTensor<E8, TileShape2D<E8, T_PAD, G, pto::Layout::MX_A_ZZ>, BaseShape2D<E8, T_PAD, G, pto::Layout::MX_A_ZZ>,
                 pto::Layout::MX_A_ZZ>
        gsx(data<E8>(args, SHARED_SX));
    GlobalTensor<F8, pto::Shape<1, 5, 20, 16, 32>, pto::Stride<1638400, 10240, 512, 32, 1>, pto::Layout::NZ> gw(
        data<F8>(args, SHARED_W) + (int64_t)w2_col * SHARED_W2_K);
    GlobalTensor<E8, TileShape2D<E8, G, W2_N, pto::Layout::MX_B_NN>, BaseShape2D<E8, G, W2_N, pto::Layout::MX_B_NN>,
                 pto::Layout::MX_B_NN>
        gsw(data<E8>(args, SHARED_SW) + (int64_t)w2_col * G);

    // The shared weights are independent of the V1 SwiGLU grant.
    TLOAD<TLoadL2Hint::NotAllocKeep>(mw, gw);
    TLOAD<TLoadL2Hint::NotAllocKeep>(msw, gsw);
    wait_intra_block(PIPE_MTE2, MOE_LOCAL_SHARED_INPUT + 16);
    TLOAD(mx, gx);
    TLOAD(msx, gsx);
    set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k0));
    prefetch();
    wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k0));

    AccT acc;
    TASSIGN(acc, SW2_L0C_ACC);
    set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k0));
    set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k1));
#pragma clang loop unroll(disable)
    for (int step = 0; step < 5; ++step) {
        const int bank = step & 1;
        const event_t ev = static_cast<event_t>(bank);
        LeftA a;
        TASSIGN(a, bank * 1024);
        ScaleA sa;
        TASSIGN(sa, GetScaleAddr(a.data()));
        RightB b;
        TASSIGN(b, bank * 10240);
        ScaleB sb;
        TASSIGN(sb, GetScaleAddr(b.data()));
        wait_flag(PIPE_M, PIPE_MTE1, ev);
        TEXTRACT(a, mx, 0, step * 64);
        TEXTRACT(sa, msx, 0, step * 2);
        TEXTRACT(b, mw, step * 64, 0);
        TEXTRACT(sb, msw, step * 2, 0);
        set_flag(PIPE_MTE1, PIPE_M, ev);
        wait_flag(PIPE_MTE1, PIPE_M, ev);
        if (step == 0)
            TMATMUL_MX(acc, a, sa, b, sb);
        else
            TMATMUL_MX(acc, acc, a, sa, b, sb);
        set_flag(PIPE_M, PIPE_MTE1, ev);
    }
    wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k0));
    wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k1));
}

__aicore__ inline void shared_down() {
    using SharedAcc = Tile<TileType::Acc, float, 16, N, BLayout::ColMajor, Tokens, N, SLayout::RowMajor, 1024>;
    SharedAcc shared;
    TASSIGN(shared, SW2_L0C_ACC);
    Total total;
    TASSIGN(total, TotalUb);
    PtoSetWaitFlag<PIPE_M, PIPE_FIX>(EVENT_ID4, EVENT_ID4);
    TEXTRACT<Total, SharedAcc, AccToVecMode::SingleModeVec1>(total, shared, 0, 0);
    PtoSetWaitFlag<PIPE_FIX, PIPE_M>(EVENT_ID4, EVENT_ID4);
}

namespace down {
constexpr int K = 320, Stages = LocalContract::kW2Stages;
constexpr int B = 0, SB = K * N / 2, Stride = SB + K * N / 32;
constexpr int RingL1 = 65536;
static_assert(Stages == 12 && K * N / 2 <= 32768 && K * N / 32 <= 2048 && MaxRows * N * 4 <= 32768);
__aicore__ inline int weight_l1(int idx) { return idx < 9 ? 256 * 1024 + idx * 27648 : RingL1 + (idx - 9) * 27648; }
using MB = Tile<TileType::Mat, F4, K, N, BLayout::RowMajor, K, N, SLayout::ColMajor, 512>;
using MSB = Tile<TileType::Mat, E8, K / 32, N, BLayout::ColMajor, K / 32, N, SLayout::ColMajor, 32>;
struct BurstWeights {
    __gm__ uint8_t* payload;
    __gm__ uint8_t* scales;
    // Cache each pair once while W13 retires. Both the fetch ring and
    // the projection loop consume this snapshot of the same plan.
    uint64_t commands[11];
    __aicore__ inline BurstWeights(Args args, const DraftLaunch& plan, int count)
        : payload(data<uint8_t>(args, W2)), scales(data<uint8_t>(args, S2)) {
        auto* pairs = reinterpret_cast<__gm__ uint64_t*>(plan.data + 4);
#pragma unroll
        for (int i = 0; i < 11; ++i)
            if (2 * i < count) commands[i] = ld_dev(pairs + i, 0);
    }
    __aicore__ inline uint32_t read(int slot) const {
        return static_cast<uint32_t>(commands[slot / 2] >> (32 * (slot & 1)));
    }

    __aicore__ inline void fetch(int owner, int slot, int idx) const {
        const int panel = static_cast<int>(read(slot) & 127u) * 32 + owner;
        auto* dst = reinterpret_cast<__cbuf__ uint8_t*>(static_cast<uintptr_t>(weight_l1(idx)));
        constexpr auto hint = static_cast<uint8_t>(TLoadL2Hint::NotAllocDrop);
        pto_copy_gm_to_cbuf_align_v2<uint8_t>(dst, payload + panel * SB, 0, 1, SB, 0, 0, false, hint, 0, 0);
        pto_copy_gm_to_cbuf_align_v2<uint8_t>(dst + SB, scales + panel * 1600, 0, 1, 1600, 0, 0, false, hint, 0, 0);
    }
};
constexpr int BatchA = 148 * 1024;
static_assert(Stride == 27200 && RingL1 + 3 * 27648 <= BatchA);
static_assert(BatchA + W2BatchRows * 170 <= 256 * 1024 && 256 * 1024 + 9 * 27648 <= 512 * 1024);
constexpr int BatchScale = BatchA + W2BatchRows * K / 2;
static_assert(BatchScale + W2BatchRows * K / 32 <= 512 * 1024);
using BA = Tile<TileType::Mat, F4, W2BatchRows, K, BLayout::ColMajor, DYNAMIC, K, SLayout::RowMajor, 512>;
using BSA = Tile<TileType::Mat, E8, W2BatchRows, K / 32, BLayout::RowMajor, DYNAMIC, K / 32, SLayout::RowMajor, 32>;

__aicore__ __attribute__((noinline)) inline void load_batch_activation(Args args, int rows, int first) {
    using GMA = GlobalTensor<F4, Shape<1, 1, 1, DYNAMIC, K>,
                             pto::Stride<W2BatchRows * K, W2BatchRows * K, W2BatchRows * K, K, 1>, Layout::ND>;
    using GMSA = GlobalTensor<E8, Shape<1, 1, DYNAMIC, K / 64, 2>,
                              pto::Stride<W2BatchRows * ScaleStride, W2BatchRows * ScaleStride, ScaleStride, 2, 1>,
                              Layout::MX_A_ND>;
    // A is NZ with a constant stride between K64 planes. A cohort starts
    // at its row in every plane; SA uses consecutive M16 scale blocks.
    BA a(rows);
    TASSIGN(a, BatchA + first * 32);
    BSA sa(rows);
    TASSIGN(sa, BatchScale + first * (K / 32));
    GMA x(data<F4>(args, Y) + first * (K / 2), GMA::Shape(rows));
    GMSA sx(data<E8>(args, YScale) + first * ScaleStride, GMSA::Shape(rows));
    TLOAD(a, x);
    TLOAD(sa, sx);
}

template <int M>
__aicore__ inline void project(int slot, int count, int idx, int owner, int start_row, const BurstWeights& weights,
                               int rows = M) {
    const int base = weight_l1(idx), bank = slot & 1;
    const event_t ev = static_cast<event_t>(bank);
    BA ma(W2BatchRows);
    TASSIGN(ma, BatchA);
    BSA msa(W2BatchRows);
    TASSIGN(msa, BatchScale);
    MB mb;
    TASSIGN(mb, base + B);
    MSB msb;
    TASSIGN(msb, base + SB);
    // One compact MX path for the three legal physical row counts.
    // Keep the padded M for both left planes and the L0C source pitch.
    TileLeftCompact<F4, M, K, DYNAMIC> a(rows);
    TileLeftScaleCompact<E8, M, K / 32, DYNAMIC> sa(rows);
    using Acc = TileAccCompact<float, M, N, DYNAMIC>;
    Acc acc(rows);
    using Result = Tile<TileType::Vec, float, M, N, BLayout::RowMajor, DYNAMIC, N, SLayout::NoneBox, 512>;
    Result tile(rows);
    TASSIGN(a, bank * 32768);
    TASSIGN(sa, GetScaleAddr(a.data()));
    TileRight<F4, K, N> b;
    TASSIGN(b, bank * 32768);
    TileRightScale<E8, K / 32, N> sb;
    TASSIGN(sb, GetScaleAddr(b.data()));
    TASSIGN(acc, bank * 32768);
    const event_t credit = static_cast<event_t>(idx / 2);
    // The first twelve packets are covered by the batch-ready flag. Each
    // later pair has one producer and one consumer of its readiness flag.
    if (slot >= Stages && (slot & 1) == 0) wait_flag(PIPE_MTE2, PIPE_MTE1, credit);
    if (slot >= 2) wait_flag(PIPE_M, PIPE_MTE1, ev);
    TEXTRACT(a, ma, start_row, 0);
    TEXTRACT(sa, msa, start_row, 0);
    TEXTRACT(b, mb, 0, 0);
    TEXTRACT(sb, msb, 0, 0);
    const int next_pair = slot + Stages - 1;
    if ((slot & 1) && next_pair < count) {
        // Both old panels have now been extracted by MTE1. Reuse their
        // slots together and publish only after both incoming DMAs.
        set_flag(PIPE_MTE1, PIPE_MTE2, credit);
        wait_flag(PIPE_MTE1, PIPE_MTE2, credit);
        weights.fetch(owner, next_pair, idx - 1);
        if (next_pair + 1 < count) weights.fetch(owner, next_pair + 1, idx);
        set_flag(PIPE_MTE2, PIPE_MTE1, credit);
    }
    set_flag(PIPE_MTE1, PIPE_M, ev);
    wait_flag(PIPE_MTE1, PIPE_M, ev);
    if (slot >= 2) wait_flag(PIPE_FIX, PIPE_M, ev);
    TMATMUL_MX(acc, a, sa, b, sb);
    if (slot + 2 < count) set_flag(PIPE_M, PIPE_MTE1, ev);
    set_flag(PIPE_M, PIPE_FIX, ev);
    wait_flag(PIPE_M, PIPE_FIX, ev);
    // Each slot has a unique padded row span, so FIX never needs
    // a vector-to-Cube return credit to overwrite a live result.
    TASSIGN(tile, RawUb + start_row * N * sizeof(float));
    TMOV<Result, Acc, AccToVecMode::SingleModeVec1, ReluPreMode::NoRelu>(tile, acc);
    if (slot + 2 < count) set_flag(PIPE_FIX, PIPE_M, ev);
}

__aicore__ inline void run(Args args, int owner, int count, int batch_rows, const BurstWeights& weights) {
    const int first_rows =
        count <= DraftW2Split ? batch_rows : static_cast<int>(weights.read(DraftW2Split) >> 20);
    wait_intra_block(PIPE_MTE2, DraftW2Intra);
    load_batch_activation(args, first_rows, 0);
    PtoSetWaitFlag<PIPE_MTE2, PIPE_MTE1>(EVENT_ID6, EVENT_ID6);
#pragma clang loop unroll(disable)
    for (int slot = 0; slot < count; ++slot) {
        if (slot == DraftW2Split) {
            wait_intra_block(PIPE_MTE2, DraftW2Intra + 1);
            load_batch_activation(args, batch_rows - first_rows, first_rows);
            PtoSetWaitFlag<PIPE_MTE2, PIPE_MTE1>(EVENT_ID6, EVENT_ID6);
        }
        const uint32_t cmd = weights.read(slot);
        project<MaxRows>(slot, count, slot % Stages, owner, cmd >> 20, weights, (cmd >> 14) & 63u);
    }
    // The shared projection precedes all routed results on FIX.
    set_intra_block(PIPE_FIX, RestoreReady + 16);
}
} // namespace down
#else
using Results = Raw<W2BatchRows>;
__simd_callee__ inline void add_route(vector_f32& a, vector_f32& b, vector_f32& c,
    __ubuf__ float* raw, uint16_t row, float weight, MaskReg full, MaskReg half) {
    vector_f32 x, y, z;
    vbr(x, 0.0f);
    vbr(y, 0.0f);
    vbr(z, 0.0f);

#pragma clang loop unroll(disable)
    for (uint16_t i = 0; i < Components; ++i) {
        vector_f32 p, q, r;
        const uint32_t off = (row + i) * N;
        vlds(p, raw, off, NORM);
        vlds(q, raw, off + 64, NORM);
        vlds(r, raw, off + 128, NORM);
        vadd(x, x, p, full);
        vadd(y, y, q, full);
        vadd(z, z, r, half);
    }
    vmuls(x, x, weight, full);
    vmuls(y, y, weight, full);
    vmuls(z, z, weight, half);
    vadd(a, a, x, full);
    vadd(b, b, y, full);
    vadd(c, c, z, half);
}

__tf__ __aicore__ inline void restore_token(Total::TileDType __out__ out_arg,
    Total::TileDType __in__ total_arg, Results::TileDType __in__ raw_arg,
    uint16_t token, uint16_t first, uint16_t second, uint16_t third, float w0, float w1, float w2) {
    auto* out = (__ubuf__ float*)__cce_get_tile_ptr(out_arg);
    auto* total = (__ubuf__ float*)__cce_get_tile_ptr(total_arg);
    auto* raw = (__ubuf__ float*)__cce_get_tile_ptr(raw_arg);
    __VEC_SCOPE__ {
        const auto full = pset_b32(PAT_ALL), half = pset_b32(PAT_VL32);
        vector_f32 a, b, c;
        vlds(a, total, token * N, NORM);
        vlds(b, total, token * N + 64, NORM);
        vlds(c, total, token * N + 128, NORM);
        add_route(a, b, c, raw, first, w0, full, half);
        add_route(a, b, c, raw, second, w1, full, half);
        add_route(a, b, c, raw, third, w2, full, half);
        vsts(a, out, token * N, NORM_B32, full);
        vsts(b, out, token * N + 64, NORM_B32, full);
        vsts(c, out, token * N + 128, NORM_B32, half);
    }
}

__aicore__ inline void preload_restore(Args args) {
    Vec<uint32_t, 1, 64> table;
    mega_sync::load_vec<uint32_t, 1, 64>(table, RestoreTableUb, data<uint32_t>(args, COEFF));
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);
}

__aicore__ inline void combine(Args args, int owner) {
    using Out = Tile<TileType::Vec, BF, Tokens, N, BLayout::RowMajor, Tokens, N, SLayout::NoneBox, 512>;
    using GM = GlobalTensor<BF, Shape<1, 1, 1, Tokens, N>,
                            pto::Stride<Tokens * Hidden, Tokens * Hidden, Tokens * Hidden, Hidden, 1>, Layout::ND>;
    auto* plan = reinterpret_cast<__ubuf__ uint32_t*>(RestoreTableUb);
    auto* gain = reinterpret_cast<__ubuf__ float*>(RestoreTableUb);
    Total total;
    Results raw;
    TASSIGN(total, TotalUb);
    TASSIGN(raw, RawUb);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);
    wait_intra_block(PIPE_V, RestoreReady);
#pragma clang loop unroll(disable)
    for (int token = 0; token < Tokens - 1; ++token) {
        const int i = token * 8;
        restore_token(total.data(), total.data(), raw.data(), token, plan[i], plan[i + 2], plan[i + 4],
                      gain[i + 1], gain[i + 3], gain[i + 5]);
    }
    Out out;
    TASSIGN(out, OutUb);
    TCVT(out, total, RoundMode::CAST_RINT);
    set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(LocalContract::Events::k0));
    wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(LocalContract::Events::k0));
    auto* wire_base = hc_output(args);
#ifdef DSPARK_BOUND_EMBED
    if (args.layer == draft_group::Layers - 1)
        wire_base = data<BF>(args, MESH_WINDOW) + draft_group::FinalWireRow * Hidden;
#endif
    auto* destination = wire_base + owner * N;
    GM wire(destination);
    TSTORE(wire, out);
    // For epochs 84 and 86 publish_draft_hc already joins all MTE3
    // stores on S before the tag writer publishes to the peers.
    if (!direct_hc(args, args[EPOCH] + 1)) {
        PtoSetWaitFlag<PIPE_MTE3, PIPE_S>(EVENT_ID0, EVENT_ID0);
        dsb(DSB_DDR);
    }
}

#endif
} // namespace draft_ffn::direct
