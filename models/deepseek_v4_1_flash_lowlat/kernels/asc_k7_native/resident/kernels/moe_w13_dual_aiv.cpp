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
#include "expert_routed_kernels_m16.hpp"

namespace {
constexpr int InputK = 5120;
constexpr int RawRing = 4;
constexpr int Stages = 2;
constexpr int ResidentStages = 3;
constexpr int E4ResidentStages = 4;
constexpr int WeightStride = 32768;
constexpr int Scale0L1 = 4096;
constexpr int Scale1L1 = Scale0L1 + InputK / Group * 256;
constexpr int WeightBase = 128 * 1024;
constexpr int ActivationBase = WeightBase + 2 * Stages * WeightStride;
constexpr int ResultBase = 132096;
constexpr int PairedRawRing = 6;
constexpr int PairedColumns = 256;
constexpr int PairedK = 128;
constexpr int PairedResultBase =
    PairedRawRing * PairedK * PairedColumns / 2 + Stages * (PairedK + 1) * PairedColumns;

template <int Columns, int Depth>
constexpr int ResidentResultBase = Columns == PairedColumns && Depth == E4ResidentStages ? PairedResultBase : ResultBase;
constexpr int ResultReady = 8;
constexpr int ResultConsumed = 10;
static_assert(FreeEvent + 2 * (E4ResidentStages - 1) < ResultReady);
static_assert(Scale1L1 + InputK / Group * 256 <= WeightBase);
static_assert(ActivationBase + M * InputK <= 512 * 1024);

template <int NT>
constexpr int Slice = NT > 128 ? 128 : 256;

#ifdef __DAV_VEC__
template <int NT>
__aicore__ inline void load_weight(__gm__ uint8_t* weight, int packed, int step, int slot)
{
    constexpr int K = Slice<NT>;
    Tile<TileType::Vec, uint8_t, K, NT / 2> raw;
    TASSIGN(raw, slot * K * NT / 2);
    GM<uint8_t, K, NT / 2> src(weight + step * K * (packed / 2), {K, NT / 2}, {K, packed / 2});
    TLOAD<TLoadL2Hint::NotAllocKeep>(raw, src);
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(slot));
}

template <int NT>
__aicore__ inline void stream_weights(__gm__ uint8_t* weight, int packed, int lane)
{
    constexpr int K = Slice<NT>;
    constexpr int Steps = InputK / K;
    constexpr int ConvertedStride = (K + 1) * NT;
    constexpr int ConvertedBase = RawRing * K * NT / 2;
    static_assert(ConvertedBase + Stages * ConvertedStride <= ResultBase);
    using Packed = Tile<TileType::Vec, float4_e2m1x2_t, K, NT>;
    using NZ = Tile<TileType::Vec, F, K, NT, BLayout::ColMajor, K, NT, SLayout::RowMajor,
                    512, PadValue::Null, CompactMode::RowPlusOne>;
    for (int slot = 0; slot < RawRing; ++slot) load_weight<NT>(weight, packed, slot, slot);
    for (int step = 0; step < Steps; ++step) {
        const int raw_slot = step % RawRing;
        const int stage = step % Stages;
        const auto raw_event = static_cast<event_t>(raw_slot);
        const auto stage_event = static_cast<event_t>(stage);
        Packed raw;
        NZ converted;
        TASSIGN(raw, raw_slot * K * NT / 2);
        TASSIGN(converted, ConvertedBase + stage * ConvertedStride);
        wait_flag(PIPE_MTE2, PIPE_V, raw_event);
        if (step >= Stages) wait_flag(PIPE_MTE3, PIPE_V, stage_event);
        TCVT(converted, raw, RoundMode::CAST_RINT);
        if (step + RawRing < Steps) {
            set_flag(PIPE_V, PIPE_MTE2, raw_event);
            wait_flag(PIPE_V, PIPE_MTE2, raw_event);
            load_weight<NT>(weight, packed, step + RawRing, raw_slot);
        }
        set_flag(PIPE_V, PIPE_MTE3, stage_event);
        wait_flag(PIPE_V, PIPE_MTE3, stage_event);
        if (step >= Stages) wait_intra_block(PIPE_MTE3, FreeEvent + 2 * stage);
        MatNZ<F, K, NT> l1;
        TASSIGN(l1, WeightBase + (lane * Stages + stage) * WeightStride);
        TINSERT(l1, converted, 0, 0);
        set_intra_block(PIPE_MTE3, ReadyEvent + 2 * stage);
        set_flag(PIPE_MTE3, PIPE_V, stage_event);
    }
    for (int stage = 0; stage < Stages; ++stage) {
        wait_intra_block(PIPE_MTE3, FreeEvent + 2 * stage);
        wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(stage));
    }
}

__aicore__ __attribute__((noinline)) void activate_panel(__ubuf__ float* gate, __ubuf__ int32_t* tokens,
    __ubuf__ float* weights, __ubuf__ uint8_t* payload, __ubuf__ uint16_t* codes,
    uint16_t rows, uint16_t cols, int valid)
{
    auto* up = gate + M * cols;
    const uint16_t panels = cols / KTile;
    // Match the FP32-to-BF16 TCVT control state for register rounding.
    const uint64_t ctrl = get_ctrl();
    set_ctrl(sbitset0(sbitset1(ctrl, pto::SAT_MODE_BIT_60), pto::SAT_MODE_BIT_59));
    __VEC_SCOPE__ {
        mem_bar(VST_VST);
        const MaskReg full = pset_b32(PAT_ALL);
        const MaskReg lower = pset_b32(PAT_VL32);
        MaskReg upper;
        pnot(upper, lower, full);
        const MaskReg one = pset_b16(PAT_VL1);
        RegTensor<int32_t> scale_one, max_recip_exponent;
        vdup(scale_one, ScaleOne, full, MODE_ZEROING);
        vdup(max_recip_exponent, 254, full, MODE_ZEROING);
        for (uint16_t row = 0; row < rows; ++row) {
            const int source = tokens[row] * cols;
            RegTensor<float> weight;
            vlds(weight, weights, row, BRC_B32);
            for (uint16_t panel = 0; panel < panels; ++panel) {
                const int local = panel * KTile;
                RegTensor<float> g, u;
                RegTensor<bfloat16_t> rounded;
                vlds(g, gate, source + local, NORM);
                vlds(u, up, source + local, NORM);
                vcvt(rounded, g, full, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(g, rounded, full, PART_EVEN);
                vcvt(rounded, u, full, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(u, rounded, full, PART_EVEN);
                swiglu(g, u, weight, full);
                encode_activation_group(g, payload, codes, row * cols + local, panel * M + row,
                                        valid - local, false, full, lower, upper, one,
                                        scale_one, max_recip_exponent);
            }
        }
    }
    set_ctrl(ctrl);
}

template <int Cols, int OutputBase = ResultBase>
__aicore__ inline void activate_rows(__gm__ int32_t* tokens, __gm__ float* weights, __gm__ F* payload,
                                     __gm__ uint8_t* scales, int n, int col, int rows, int valid,
                                     bool live_only, bool wait_for_reuse)
{
    constexpr int Up = OutputBase + M * Cols * sizeof(float);
    constexpr int RouteUb = Up + M * Cols * sizeof(float);
    constexpr int TokensUb = RouteUb + M * sizeof(float);
    constexpr int PayloadUb = TokensUb + M * sizeof(int32_t);
    constexpr int CodesUb = PayloadUb + M * Cols;
    constexpr int ScaleBytes = M * Cols / Group;
    static_assert(CodesUb + ScaleBytes <= 192 * 1024 - 512);
    using Payload = Tile<TileType::Vec, F, M, Cols, BLayout::RowMajor, DYNAMIC, Cols>;
    using Padding = Tile<TileType::Vec, uint8_t, M, Cols, BLayout::RowMajor, DYNAMIC, Cols>;
    using Codes = Tile<TileType::Vec, uint8_t, 1, ScaleBytes>;
    using WeightRow = Tile<TileType::Vec, float, 1, M>;
    using TokenRow = Tile<TileType::Vec, int32_t, 1, M>;
    const int stored = live_only && rows > 0 ? rows : M;
    Payload quant(stored);
    Codes codes;
    WeightRow route;
    TokenRow indices;
    TASSIGN(quant, PayloadUb);
    TASSIGN(codes, CodesUb);
    TASSIGN(route, RouteUb);
    TASSIGN(indices, TokensUb);
    GM<float, 1, M> route_in(weights, {1, M}, {1, M});
    GM<int32_t, 1, M> token_in(tokens, {1, M}, {1, M});
    TLOAD(route, route_in);
    TLOAD(indices, token_in);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    if (rows < M) TEXPANDS(codes, static_cast<uint8_t>(ScaleOne));
    if (rows < stored) {
        Padding zero(stored - rows);
        TASSIGN(zero, PayloadUb + rows * Cols);
        TEXPANDS(zero, static_cast<uint8_t>(0));
    }
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    wait_intra_block(PIPE_V, ResultReady);
    activate_panel(reinterpret_cast<__ubuf__ float*>(OutputBase), reinterpret_cast<__ubuf__ int32_t*>(TokensUb),
                   reinterpret_cast<__ubuf__ float*>(RouteUb), reinterpret_cast<__ubuf__ uint8_t*>(PayloadUb),
                   reinterpret_cast<__ubuf__ uint16_t*>(CodesUb), rows, Cols, valid - col);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    GM<F, DYNAMIC, Cols> out(payload + col, {stored, Cols}, {M, n});
    GM<uint8_t, 1, ScaleBytes> scale_out(scales + col / Group * M, {1, ScaleBytes}, {1, ScaleBytes});
    TSTORE(out, quant);
    TSTORE(scale_out, codes);
    if (wait_for_reuse) {
        set_intra_block(PIPE_MTE3, ResultConsumed);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
    }
    pipe_barrier(PIPE_MTE3);
}
#endif

#ifdef __DAV_CUBE__
template <int NT, int L1Stages>
__aicore__ inline void project_pair(Acc<NT>& gate, Acc<NT>& up, __gm__ F* input, __gm__ S* input_scale,
                                    __gm__ S* w1_scale, __gm__ S* w3_scale, int n, int col, bool wait_for_reuse)
{
    constexpr int K = Slice<NT>;
    constexpr int Steps = InputK / K;
    constexpr int Cols = NT == KTile ? NT : NT / 2;
    constexpr int FirstK = 1024;
    constexpr int RestK = InputK - FirstK;
    constexpr int FirstG = FirstK / Group;
    constexpr int RestG = RestK / Group;
    constexpr int Q = InputK / Group;
    constexpr int ActivationStart = WeightBase + 2 * L1Stages * WeightStride;
    static_assert(ActivationStart + M * InputK <= 512 * 1024);
    using ActFirst = Tile<TileType::Mat, F, M, FirstK, BLayout::ColMajor, M, FirstK, SLayout::RowMajor, 512>;
    using ActRest = Tile<TileType::Mat, F, M, RestK, BLayout::ColMajor, M, RestK, SLayout::RowMajor, 512>;
    using AsFirst = Tile<TileType::Mat, S, M, FirstG, BLayout::RowMajor, M, FirstG, SLayout::RowMajor, 32>;
    using AsRest = Tile<TileType::Mat, S, M, RestG, BLayout::RowMajor, M, RestG, SLayout::RowMajor, 32>;
    using BsFirst = Tile<TileType::Mat, S, FirstG, NT, BLayout::ColMajor, FirstG, NT, SLayout::ColMajor, 32>;
    using BsRest = Tile<TileType::Mat, S, RestG, NT, BLayout::ColMajor, RestG, NT, SLayout::ColMajor, 32>;
    ActFirst act_first;
    ActRest act_rest;
    AsFirst as_first;
    AsRest as_rest;
    BsFirst s1_first, s3_first;
    BsRest s1_rest, s3_rest;
    TASSIGN(act_first, ActivationStart);
    TASSIGN(act_rest, ActivationStart + M * FirstK);
    TASSIGN(as_first, 0);
    TASSIGN(as_rest, M * FirstG);
    TASSIGN(s1_first, Scale0L1);
    TASSIGN(s1_rest, Scale0L1 + FirstG * NT);
    TASSIGN(s3_first, Scale1L1);
    TASSIGN(s3_rest, Scale1L1 + FirstG * NT);
    {
        GM<F, M, FirstK> src0(input, {M, FirstK}, {M, InputK});
        GM<S, M, FirstG, Layout::MX_A_ZZ> as0(input_scale, {M, FirstG}, {M, Q});
        GM<S, FirstG, NT, Layout::MX_B_NN> b10(w1_scale + col * Q, {FirstG, NT}, {Q, n});
        GM<S, FirstG, NT, Layout::MX_B_NN> b30(w3_scale + col * Q, {FirstG, NT}, {Q, n});
        TLOAD(act_first, src0);
        TLOAD(as_first, as0);
        TLOAD<TLoadL2Hint::NotAllocKeep>(s1_first, b10);
        TLOAD<TLoadL2Hint::NotAllocKeep>(s3_first, b30);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
    }
    {
        GM<F, M, RestK> src1(input + FirstK, {M, RestK}, {M, InputK});
        GM<S, M, RestG, Layout::MX_A_ZZ> as1(input_scale + FirstG * M, {M, RestG}, {M, Q});
        GM<S, RestG, NT, Layout::MX_B_NN> b11(w1_scale + col * Q + FirstG * 16, {RestG, NT}, {Q, n});
        GM<S, RestG, NT, Layout::MX_B_NN> b31(w3_scale + col * Q + FirstG * 16, {RestG, NT}, {Q, n});
        TLOAD(act_rest, src1);
        TLOAD(as_rest, as1);
        TLOAD<TLoadL2Hint::NotAllocKeep>(s1_rest, b11);
        TLOAD<TLoadL2Hint::NotAllocKeep>(s3_rest, b31);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
    }
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    for (int step = 0; step < Steps; ++step) {
        if (step * K == FirstK) wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
        const int stage = step % L1Stages;
        MatNZ<F, K, NT> first, second;
        TASSIGN(first, WeightBase + stage * WeightStride);
        TASSIGN(second, WeightBase + (L1Stages + stage) * WeightStride);
        wait_intra_block(PIPE_MTE1, ReadyEvent + 2 * stage);
        for (int local = 0; local < K; local += StreamL0K) {
            TileLeft<F, M, StreamL0K> a;
            TileLeftScale<S, M, StreamL0K / Group> sa;
            const int k = step * K + local;
            const bool in_first = k < FirstK;
            const int k_off = in_first ? k : k - FirstK;
            TASSIGN(a, ((k / StreamL0K) % 2) * L0Pitch);
            TASSIGN(sa, GetScaleAddr(a.data()));
            // The previous W1 completion also retires W3's use of this A bank.
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
            if (in_first) {
                TEXTRACT(a, act_first, 0, k_off);
                TEXTRACT(sa, as_first, 0, k_off / Group);
            } else {
                TEXTRACT(a, act_rest, 0, k_off);
                TEXTRACT(sa, as_rest, 0, k_off / Group);
            }
            TileRight<F, StreamL0K, NT> b1, b3;
            TileRightScale<S, StreamL0K / Group, NT> s1, s3;
            TASSIGN(b1, 0);
            TASSIGN(b3, L0Pitch);
            TASSIGN(s1, GetScaleAddr(b1.data()));
            TASSIGN(s3, GetScaleAddr(b3.data()));
            TEXTRACT(b1, first, local, 0);
            if (in_first) TEXTRACT(s1, s1_first, k_off / Group, 0);
            else TEXTRACT(s1, s1_rest, k_off / Group, 0);
            // Each AIV can refill its L1 stage as soon as Cube has extracted that operand.
            if (local + StreamL0K == K) set_intra_block(PIPE_MTE1, FreeEvent + 2 * stage);
            set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
            wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
            if (k == 0) TMATMUL_MX(gate, a, sa, b1, s1);
            else TMATMUL_MX(gate, gate, a, sa, b1, s1);
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
            // W1 can already be multiplying while the second AIV inserts W3.
            if (local == 0) wait_intra_block(PIPE_MTE1, ReadyEvent + 2 * stage + LaneEventOffset);
            TEXTRACT(b3, second, local, 0);
            if (in_first) TEXTRACT(s3, s3_first, k_off / Group, 0);
            else TEXTRACT(s3, s3_rest, k_off / Group, 0);
            set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
            wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
            if (k == 0) TMATMUL_MX(up, a, sa, b3, s3);
            else TMATMUL_MX(up, up, a, sa, b3, s3);
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        }
        set_intra_block(PIPE_MTE1, FreeEvent + 2 * stage + LaneEventOffset);
    }
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
    using Result = Tile<TileType::Vec, float, M, Cols>;
    Result first, second;
    constexpr int OutputBase = ResidentResultBase<NT, L1Stages>;
    TASSIGN(first, OutputBase);
    TASSIGN(second, OutputBase + M * Cols * sizeof(float));
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    TEXTRACT<Result, Acc<NT>, AccToVecMode::SingleModeVec0>(first, gate, 0, 0);
    TEXTRACT<Result, Acc<NT>, AccToVecMode::SingleModeVec0>(second, up, 0, 0);
    if constexpr (NT > KTile) {
        TEXTRACT<Result, Acc<NT>, AccToVecMode::SingleModeVec1>(first, gate, 0, Cols);
        TEXTRACT<Result, Acc<NT>, AccToVecMode::SingleModeVec1>(second, up, 0, Cols);
        set_intra_block(PIPE_FIX, ResultReady + LaneEventOffset);
    }
    set_intra_block(PIPE_FIX, ResultReady);
    if (wait_for_reuse) {
        wait_intra_block(PIPE_FIX, ResultConsumed);
        if constexpr (NT > KTile) wait_intra_block(PIPE_FIX, ResultConsumed + LaneEventOffset);
    }
    pipe_barrier(PIPE_FIX);
}
#endif

template <int NT, int L1Stages = Stages>
__aicore__ inline void project(__gm__ int64_t* args, int expert, int slot, int n, int col, int rows,
                                int valid, int packed_col, int packed,
                                bool live_only, bool wait_for_reuse)
{
#ifdef __DAV_CUBE__
    Acc<NT> gate, up;
    TASSIGN(gate, 0);
    TASSIGN(up, M * NT * sizeof(float));
    const int expert_scale = expert * (InputK / Group) * n;
    project_pair<NT, L1Stages>(gate, up, data<F>(args, 0), data<S>(args, 1), data<S>(args, 3) + expert_scale,
                 data<S>(args, 5) + expert_scale, n, col, wait_for_reuse);
#elif defined(__DAV_VEC__)
    const int lane = get_subblockid();
    const int address = (expert * n + packed_col) * (InputK / 2) + (col - packed_col) / 2;
    stream_weights<NT>(data<uint8_t>(args, 2 + 2 * lane) + address, packed, lane);
    if (NT == KTile && lane != 0) {
        pipe_barrier(PIPE_ALL);
        return;
    }
    constexpr int Cols = NT == KTile ? NT : NT / 2;
    const int index = slot * M * n;
    activate_rows<Cols>(data<int32_t>(args, 8) + slot * M, data<float>(args, 9) + slot * M,
                        data<F>(args, 10) + index, data<uint8_t>(args, 11) + index / Group,
                        n, col + lane * Cols, rows, valid, live_only, wait_for_reuse);
#endif
}
}  // namespace

template <int L1Stages>
__aicore__ inline void project_routed_panels(__gm__ int64_t* args, int active, bool resident = false)
{
    auto* ids = data<int32_t>(args, 6);
    auto* counts = data<int32_t>(args, 7);
    const int n = args[12], valid = args[13];
    acquire_route_ids(ids, active);
    acquire_route_ids(counts, active);
    const int workers = get_block_num(args);
    // Split packed panels when the active experts fit in one Cube wave.
    const int narrow = (n + 127) / 128;
    const int tile = active * narrow <= workers ? 128 : 256;
    const int panels = tile == 128 ? narrow : (n + 255) / 256 + (n % 256 == 192);
    for (int item = get_block_idx(args); item < active * panels; item += workers) {
        const int slot = item / panels;
        const int raw_col = item % panels * tile;
        const int col = raw_col < n ? raw_col : n - 64;
        int packed_col = col / 256 * 256;
        if (n - packed_col == 192 && col == n - 64) packed_col = col;
        const int packed = panel_width(n - packed_col);
        const int cols = tile < packed ? tile : packed;
        const bool reuse = !resident || item + workers < active * panels;
        if (cols == 256)
            project<256, L1Stages>(args, ids[slot], slot, n, col, counts[slot], valid, packed_col, packed, resident, reuse);
        else if (cols == 128)
            project<128, L1Stages>(args, ids[slot], slot, n, col, counts[slot], valid, packed_col, packed, resident, reuse);
        else
            project<64, L1Stages>(args, ids[slot], slot, n, col, counts[slot], valid, packed_col, packed, resident, reuse);
    }
}

DSV41_KERNEL_ENTRY(__gm__ int64_t* args)
{
    auto* counts = data<int32_t>(args, 7) + args[14];
    dcci(counts, SINGLE_CACHE_LINE);
    project_routed_panels<Stages>(args, *counts);
}
