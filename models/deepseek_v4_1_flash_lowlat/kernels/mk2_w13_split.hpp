// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------


#pragma once

namespace dsv41::mk2::splitk {

constexpr int InputK = Width;
constexpr int HalfK = InputK / 2;
constexpr int Step = 256;
constexpr int Stages = 2;
constexpr int WeightStride = Step * 192;
constexpr int Scale0L1 = 4096;
constexpr int Scale1L1 = Scale0L1 + InputK / Group * 256;
constexpr int WeightBase = 128 * 1024;
constexpr int ActivationBase = WeightBase + 2 * Stages * WeightStride;
constexpr int ResultBase = 132096;
constexpr int PartialWs = 64 * 1024;
static_assert(PartialWs + 4 * M * RoutedWidth * sizeof(float) <= RouteSlots * M * RoutedWidth);

#ifdef __DAV_VEC__
template <int Columns>
__aicore__ inline void load_raw(__gm__ uint8_t* weight, int slot, int step)
{
    constexpr int Bytes = Step * Columns / 2;
    Tile<TileType::Vec, uint8_t, 1, Bytes> raw;
    TASSIGN(raw, slot * Bytes);
    GM<uint8_t, 1, Bytes> src(weight + step * Bytes, {1, Bytes}, {1, Bytes});
    TLOAD<TLoadL2Hint::NotAllocKeep>(raw, src);
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(slot));
}

template <int Columns>
__aicore__ inline void stream_half(__gm__ uint8_t* weight, int vector_lane)
{
    constexpr int RawSlots = 3;
    constexpr int RawPitch = Step * Columns / 2;
    constexpr int NzPitch = (Step + 1) * Columns;
    constexpr int Steps = HalfK / Step;
    static_assert(RawSlots * RawPitch + Stages * NzPitch <= NzLutUb);
    using Raw = Tile<TileType::Vec, uint8_t, 1, RawPitch>;
    using Nz = Tile<TileType::Vec, F, Step, Columns, BLayout::ColMajor, Step, Columns,
                    SLayout::RowMajor, 512, PadValue::Null, CompactMode::RowPlusOne>;
    NzLut lut;
    TASSIGN(lut, NzLutUb);
    for (int slot = 0; slot < RawSlots; ++slot)
        load_raw<Columns>(weight, slot, slot);
    for (int step = 0; step < Steps; ++step) {
        const int slot = step % RawSlots, stage = step % Stages;
        const auto raw_event = static_cast<event_t>(slot);
        const auto v_event = static_cast<event_t>(stage);
        Raw raw;
        Nz converted;
        TASSIGN(raw, slot * RawPitch);
        TASSIGN(converted, RawSlots * RawPitch + stage * NzPitch);
        wait_flag(PIPE_MTE2, PIPE_V, raw_event);
        if (step >= Stages) wait_flag(PIPE_MTE3, PIPE_V, v_event);
        expand_nz_fp4<Step, Columns, 4, Nz, Raw>(converted.data(), raw.data(), lut.data());
        if (step + RawSlots < Steps) {
            set_flag(PIPE_V, PIPE_MTE2, raw_event);
            wait_flag(PIPE_V, PIPE_MTE2, raw_event);
            load_raw<Columns>(weight, slot, step + RawSlots);
        }
        set_flag(PIPE_V, PIPE_MTE3, v_event);
        wait_flag(PIPE_V, PIPE_MTE3, v_event);
        if (step >= Stages) wait_intra_block(PIPE_MTE3, FreeEvent + 2 * stage);
        MatNZ<F, Step, Columns> l1;
        TASSIGN(l1, WeightBase + (vector_lane * Stages + stage) * WeightStride);
        TINSERT(l1, converted, 0, 0);
        set_intra_block(PIPE_MTE3, ReadyEvent + 2 * stage);
        set_flag(PIPE_MTE3, PIPE_V, v_event);
    }
    for (int stage = 0; stage < Stages; ++stage) {
        wait_intra_block(PIPE_MTE3, FreeEvent + 2 * stage);
        wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(stage));
    }
}
template <int Cols>
__aicore__ inline void quantize_rows(__gm__ int32_t* tokens, __gm__ float* weights, __gm__ F* payload,
                                     __gm__ uint8_t* scales, int n, int col, int rows, int valid)
{
    constexpr int Up = ResultBase + M * Cols * sizeof(float);
    constexpr int BfGate = Up + M * Cols * sizeof(float);
    constexpr int BfUp = BfGate + M * KTile * sizeof(bfloat16_t);
    constexpr int RouteUb = BfUp + M * KTile * sizeof(bfloat16_t);
    constexpr int PayloadUb = RouteUb + M * sizeof(float);
    constexpr int ScaleUb = PayloadUb + M * KTile;
    static_assert(ScaleUb + M * Groups <= 192 * 1024);
    using Input = Tile<TileType::Vec, float, 1, KTile>;
    using BfRow = Tile<TileType::Vec, bfloat16_t, 1, KTile>;
    using WeightRow = Tile<TileType::Vec, float, 1, M>;
    using Padding = Tile<TileType::Vec, uint8_t, M, KTile, BLayout::RowMajor, DYNAMIC, KTile>;
    WeightRow route;
    Vec64<bfloat16_t> gate, up;
    Vec64<F> quant;
    ScalePair codes;
    TASSIGN(route, RouteUb);
    TASSIGN(gate, BfGate);
    TASSIGN(up, BfUp);
    TASSIGN(quant, PayloadUb);
    TASSIGN(codes, ScaleUb);
    dcci(tokens, SINGLE_CACHE_LINE);
    GM<float, 1, M> route_in(weights, {1, M}, {1, M});
    TLOAD(route, route_in);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    for (int local = 0; local < Cols; local += KTile) {
        const int columns = valid - col - local;
        const int live = columns > 0 ? rows : 0;
        for (int row = 0; row < live; ++row) {
            Input gate_in, up_in;
            BfRow gate_row, up_row;
            const int source = (tokens[row] * Cols + local) * sizeof(float);
            const int target = row * KTile * sizeof(bfloat16_t);
            TASSIGN(gate_in, ResultBase + source);
            TASSIGN(up_in, Up + source);
            TASSIGN(gate_row, BfGate + target);
            TASSIGN(up_row, BfUp + target);
            TCVT(gate_row, gate_in, RoundMode::CAST_RINT);
            TCVT(up_row, up_in, RoundMode::CAST_RINT);
        }
        if (live < M) {
            Padding zero(M - live);
            TASSIGN(zero, PayloadUb + live * KTile);
            TEXPANDS(zero, static_cast<uint8_t>(0));
            TEXPANDS(codes, static_cast<uint8_t>(ScaleOne));
        }
        if (live > 0)
            quantize_panel<true, true, true>(quant.data(), codes.data(), gate.data(), up.data(), route.data(),
                                            live, columns < KTile ? columns : KTile);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
        GM<F, M, KTile> out(payload + col + local, {M, KTile}, {M, n});
        GM<uint8_t, 1, M * Groups> scale_out(scales + (col + local) / Group * M,
                                            {1, M * Groups}, {1, M * Groups});
        TSTORE(out, quant);
        TSTORE(scale_out, codes);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
    }
    pipe_barrier(PIPE_MTE3);
}
#endif

#ifdef __DAV_CUBE__
template <int NT>
__aicore__ inline void project_half(Acc<NT>& gate, Acc<NT>& up, __gm__ F* input, __gm__ S* input_scale,
                                    __gm__ S* w1_scale, __gm__ S* w3_scale, int n, int col, int begin)
{
    constexpr int K = Step;
    constexpr int Steps = HalfK / K;
    ActivationStage activation;
    AScaleStage a_scale;
    BScaleStage<NT> first_scale, second_scale;
    TASSIGN(activation, ActivationBase);
    TASSIGN(a_scale, 0);
    TASSIGN(first_scale, Scale0L1);
    TASSIGN(second_scale, Scale1L1);
    activation.SetValidCol(HalfK);
    a_scale.SetValidCol(HalfK / Group);
    first_scale.SetValidRow(HalfK / Group);
    second_scale.SetValidRow(HalfK / Group);
    using ScaleA = GM<S, M, HalfK / Group, Layout::MX_A_ZZ>;
    using ScaleB = GM<S, HalfK / Group, NT, Layout::MX_B_NN>;
    GM<F, M, HalfK> src(input + begin, {M, HalfK}, {M, InputK});
    ScaleA sa(input_scale + begin / Group * M, {M, HalfK / Group}, {M, InputK / Group});
    const int offset = col * (InputK / Group) + (begin / Group) * 16;
    ScaleB s1(w1_scale + offset, {HalfK / Group, NT}, {InputK / Group, n});
    ScaleB s3(w3_scale + offset, {HalfK / Group, NT}, {InputK / Group, n});
    TLOAD(activation, src);
    TLOAD(a_scale, sa);
    TLOAD(first_scale, s1);
    TLOAD(second_scale, s3);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    for (int step = 0; step < Steps; ++step) {
        const int stage = step % Stages;
        MatNZ<F, K, NT> first, second;
        TASSIGN(first, WeightBase + stage * WeightStride);
        TASSIGN(second, WeightBase + (Stages + stage) * WeightStride);
        wait_intra_block(PIPE_MTE1, ReadyEvent + 2 * stage);
        for (int local = 0; local < K; local += StreamL0K) {
            TileLeft<F, M, StreamL0K> a;
            TileLeftScale<S, M, StreamL0K / Group> sa;
            const int k = step * K + local;
            TASSIGN(a, ((k / StreamL0K) % 2) * L0Pitch);
            TASSIGN(sa, GetScaleAddr(a.data()));
            // The previous W1 completion also retires W3's use of this A bank.
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
            TEXTRACT(a, activation, 0, k);
            TEXTRACT(sa, a_scale, 0, k / Group);
            TileRight<F, StreamL0K, NT> b1, b3;
            TileRightScale<S, StreamL0K / Group, NT> s1, s3;
            TASSIGN(b1, 0);
            TASSIGN(b3, L0Pitch);
            TASSIGN(s1, GetScaleAddr(b1.data()));
            TASSIGN(s3, GetScaleAddr(b3.data()));
            TEXTRACT(b1, first, local, 0);
            TEXTRACT(s1, first_scale, k / Group, 0);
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
            TEXTRACT(s3, second_scale, k / Group, 0);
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
}
#endif


template <int Columns>
__aicore__ inline void tile(Lane& lane, int expert, int col, int half)
{
    auto* a = lane.args;
    const int k_begin = half * HalfK;
#ifdef __DAV_CUBE__
    Acc<Columns> gate, up;
    TASSIGN(gate, 0);
    TASSIGN(up, M * Columns * sizeof(float));
    const int expert_scale = expert * (InputK / Group) * RoutedWidth;
    project_half(gate, up, data<F>(a, InputPayload), data<S>(a, InputScales),
        data<S>(a, RoutedS1) + expert_scale, data<S>(a, RoutedS3) + expert_scale,
        RoutedWidth, col, k_begin);
    auto* partials = reinterpret_cast<__gm__ float*>(data<F>(a, RoutedPayload) + PartialWs);
    const int position = half * 2 * M * RoutedWidth + col;
    store_acc(gate, partials + position, RoutedWidth);
    store_acc(up, partials + position + M * RoutedWidth, RoutedWidth);
#elif defined(__DAV_VEC__)
    const int vector_lane = get_subblockid();
    const int arg = vector_lane == 0 ? RoutedW1 : RoutedW3;
    auto* weight = data<uint8_t>(a, arg) + reinterpret_cast<__gm__ Tensor*>(a[arg])->buffer.size / 2;
    weight += (expert * RoutedWidth + col) * (InputK / 2) + k_begin * (Columns / 2);
    stream_half<Columns>(weight, vector_lane);
#endif
}

#ifdef __DAV_VEC__
template <int Columns>
__aicore__ inline void assemble(Lane& lane, int col, int rows)
{
    auto* a = lane.args;
    auto* partials = reinterpret_cast<__gm__ float*>(data<F>(a, RoutedPayload) + PartialWs);
    constexpr int Up = ResultBase + M * Columns * sizeof(float);
    using Values = Tile<TileType::Vec, float, M, Columns>;
    using Global = GM<float, M, Columns>;
    Values gate, up, gate_tail, up_tail;
    TASSIGN(gate, ResultBase);
    TASSIGN(up, Up);
    TASSIGN(gate_tail, 0);
    TASSIGN(up_tail, M * Columns * sizeof(float));
    Global w1(partials + col, {M, Columns}, {M, RoutedWidth});
    Global w3(partials + M * RoutedWidth + col, {M, Columns}, {M, RoutedWidth});
    Global w1_tail(partials + 2 * M * RoutedWidth + col, {M, Columns}, {M, RoutedWidth});
    Global w3_tail(partials + 3 * M * RoutedWidth + col, {M, Columns}, {M, RoutedWidth});
    TLOAD(gate, w1);
    TLOAD(up, w3);
    TLOAD(gate_tail, w1_tail);
    TLOAD(up_tail, w3_tail);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    TADD(gate, gate, gate_tail);
    TADD(up, up, up_tail);
    quantize_rows<Columns>(data<int32_t>(a, Tokens), data<float>(a, RouteWeights),
        data<F>(a, RoutedPayload), data<uint8_t>(a, RoutedScales), RoutedWidth, col, rows, RoutedWidth);
}
#endif

__aicore__ inline bool run(Lane& lane)
{
    auto* counts = data<int32_t>(lane.args, Counts);
    dcci(counts + RouteSlots, SINGLE_CACHE_LINE);
    if (counts[RouteSlots] != 1) return false;
    auto* ids = data<int32_t>(lane.args, ExpertIds);
    acquire_route_ids(ids, 1);
    acquire_route_ids(counts, 1);
    const int panel = lane.block % 16;
    const int col = panel < 12 ? panel * 128 : 1536 + (panel - 12) * 192;
    if (panel < 12) tile<128>(lane, ids[0], col, lane.block / 16);
    else tile<192>(lane, ids[0], col, lane.block / 16);
    lane.join(4);
#ifdef __DAV_VEC__
    if (lane.block < 16) {
        const int sub = get_subblockid();
        if (panel < 12) assemble<64>(lane, col + sub * 64, counts[0]);
        else if (sub == 0) assemble<128>(lane, col, counts[0]);
        else assemble<64>(lane, col + 128, counts[0]);
    }
#endif
    return true;
}

}  // namespace dsv41::mk2::splitk
