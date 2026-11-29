// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

// Included in the resident routed-up namespace after the stock MXFP8
// projection and epilogue helpers.
namespace wide_w13 {
constexpr int K = 128;
constexpr int Steps = InputK / K;
constexpr int PackedColumns = 256;
template <int Columns>
struct Geometry {
    static constexpr int PackedBytes = K * Columns / 2;
    static constexpr int ConvertedBytes = (K + 1) * Columns;
    static constexpr int VectorSlots = Columns == 320 ? 4 : 2;
    static constexpr int OutputBase = Columns == 320
        ? VectorSlots * PackedBytes + Stages * ConvertedBytes : ResultBase;
    static constexpr int Scale1 = Scale0L1 + InputK / Group * Columns;
    static constexpr int Weights = 128 * 1024;
    static constexpr int Activation = Weights + 2 * ResidentStages * K * Columns;
    static constexpr int Left = Columns == 320 ? 128 : Columns / 2;
    static constexpr int Right = Columns - Left;
    static_assert(Scale1 + InputK / Group * Columns <= Weights);
    static_assert(Activation + M * InputK <= 512 * 1024);
};

struct Panel {
    int expert;
    int slot;
    int column;
};

#ifdef __DAV_VEC__
__aicore__ inline void load_fragment(__gm__ uint8_t* weights, int column, int step,
                                     int columns, int ub)
{
    const int packed = column / PackedColumns * PackedColumns;
    const int within = column - packed;
    const int bytes = columns * K / 2;
    auto* address = weights + packed * (InputK / 2) + step * (K * PackedColumns / 2) + within * K / 2;
    using Raw = Tile<TileType::Vec, uint8_t, 1, K * PackedColumns / 2, BLayout::RowMajor, 1, DYNAMIC>;
    Raw raw(bytes);
    TASSIGN(raw, ub);
    GM<uint8_t, 1, DYNAMIC> slice(address, {1, bytes}, {1, bytes});
    TLOAD<TLoadL2Hint::NotAllocKeep>(raw, slice);
}

template <int Columns>
__aicore__ inline void load_panel(__gm__ uint8_t* weights, int column, int step, int slot)
{
    const int first = PackedColumns - column % PackedColumns;
    const int ub = slot * Geometry<Columns>::PackedBytes;
    load_fragment(weights, column, step, first, ub);
    load_fragment(weights, column + first, step, Columns - first, ub + first * K / 2);
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(slot));
}

template <int Columns>
__aicore__ inline void load_pair_fragment(__gm__ uint8_t* weights, int column, int step,
                                          int columns, int ub)
{
    constexpr int Pitch = Geometry<Columns>::PackedBytes;
    constexpr int SourcePitch = K * PackedColumns / 2;
    const int packed = column / PackedColumns * PackedColumns;
    const int bytes = columns * K / 2;
    auto* address = weights + packed * (InputK / 2) + step * SourcePitch + (column - packed) * K / 2;
    // One strided copy reads the same two K128 fragments as two individual copies.
    using RawPair = Tile<TileType::Vec, uint8_t, 2, Pitch, BLayout::RowMajor, 2, DYNAMIC>;
    RawPair raw(bytes);
    TASSIGN(raw, ub);
    GM<uint8_t, 2, DYNAMIC> slice(address, {2, bytes}, {2, SourcePitch});
    TLOAD<TLoadL2Hint::NotAllocKeep>(raw, slice);
}

template <int Columns>
__aicore__ inline void load_pair(__gm__ uint8_t* weights, int column, int step, int pair_slot)
{
    const int first = PackedColumns - column % PackedColumns;
    const int ub = pair_slot * 2 * Geometry<Columns>::PackedBytes;
    load_pair_fragment<Columns>(weights, column, step, first, ub);
    load_pair_fragment<Columns>(weights, column + first, step, Columns - first, ub + first * K / 2);
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(pair_slot));
}

template <int Columns>
__aicore__ inline void stream_panel(__gm__ uint8_t* weight, int col, __gm__ uint8_t* next_weight,
                                    int next_col, int lane, bool primed)
{
    using namespace dsv41::mk2;
    using Layout = Geometry<Columns>;
    constexpr int VectorSlots = Layout::VectorSlots;
    constexpr int PackedBytes = Layout::PackedBytes;
    constexpr int ConvertedBytes = Layout::ConvertedBytes;
    using Raw = Tile<TileType::Vec, uint8_t, 1, PackedBytes>;
    using Converted = Tile<TileType::Vec, F, K, Columns, BLayout::ColMajor, K, Columns,
                           SLayout::RowMajor, 512, PadValue::Null, CompactMode::RowPlusOne>;
    static_assert(VectorSlots * PackedBytes + Stages * ConvertedBytes <= W13LutStart);
    static_assert(Columns != 320 || VectorSlots * PackedBytes + Stages * ConvertedBytes <= Layout::OutputBase);
    NzLut lut;
    TASSIGN(lut, NzLutUb);
    constexpr bool PairedLoads = Columns == 320;
    if constexpr (PairedLoads) {
        static_assert(VectorSlots == 4 && Steps % 2 == 0);
        for (int slot = 0; slot < VectorSlots / 2; ++slot) load_pair<Columns>(weight, col, 2 * slot, slot);
    } else if (!primed) {
        for (int slot = 0; slot < VectorSlots; ++slot) load_panel<Columns>(weight, col, slot, slot);
    }
    for (int step = 0; step < Steps; ++step) {
        const int slot = step % VectorSlots;
        const int stage = step % ResidentStages;
        const int converted_slot = step % Stages;
        const auto raw_event = static_cast<event_t>(PairedLoads ? slot / 2 : slot);
        const auto converted_event = static_cast<event_t>(converted_slot);
        Raw raw;
        Converted converted;
        TASSIGN(raw, slot * PackedBytes);
        TASSIGN(converted, VectorSlots * PackedBytes + converted_slot * ConvertedBytes);
        if (!PairedLoads || step % 2 == 0) wait_flag(PIPE_MTE2, PIPE_V, raw_event);
        if (step >= Stages) wait_flag(PIPE_MTE3, PIPE_V, converted_event);
        expand_nz_fp4<K, Columns, 8, Converted, Raw, true>(converted.data(), raw.data(), lut.data());
        const int future = step + VectorSlots;
        if ((!PairedLoads || step % 2 == 1) && (future < Steps || next_weight)) {
            set_flag(PIPE_V, PIPE_MTE2, raw_event);
            wait_flag(PIPE_V, PIPE_MTE2, raw_event);
            if constexpr (PairedLoads) load_pair<Columns>(weight, col, future - 1, slot / 2);
            else if (future < Steps) load_panel<Columns>(weight, col, future, slot);
            else load_panel<Columns>(next_weight, next_col, future - Steps, slot);
        }
        set_flag(PIPE_V, PIPE_MTE3, converted_event);
        wait_flag(PIPE_V, PIPE_MTE3, converted_event);
        if (step >= ResidentStages) wait_intra_block(PIPE_MTE3, FreeEvent + 2 * stage);
        MatNZ<F, K, Columns> l1;
        TASSIGN(l1, Layout::Weights + (lane * ResidentStages + stage) * K * Columns);
        TINSERT(l1, converted, 0, 0);
        set_intra_block(PIPE_MTE3, ReadyEvent + 2 * stage);
        set_flag(PIPE_MTE3, PIPE_V, converted_event);
    }
    for (int stage = 0; stage < ResidentStages; ++stage)
        wait_intra_block(PIPE_MTE3, FreeEvent + 2 * stage);
    for (int slot = 0; slot < Stages; ++slot)
        wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(slot));
    // Retire both conversion slots before releasing Fixpipe.
    set_intra_block(PIPE_MTE3, ResultConsumed);
}
#endif

#ifdef __DAV_CUBE__
template <int Columns>
__aicore__ inline void wide_project(__gm__ int64_t* args, Panel panel, int n, bool primed)
{
    using Layout = Geometry<Columns>;
    ActivationStage activation;
    AScaleStage a_scale;
    BScaleStage<Columns> scale1, scale3;
    Acc<Columns> gate, up;
    TASSIGN(activation, Layout::Activation);
    TASSIGN(a_scale, 0);
    TASSIGN(scale1, Scale0L1);
    TASSIGN(scale3, Layout::Scale1);
    TASSIGN(gate, 0);
    TASSIGN(up, M * Columns * sizeof(float));
    activation.SetValidCol(InputK);
    auto* input = data<F>(args, 0);
    auto* codes = data<S>(args, 1);
    if (!primed) {
        GM<F, M, InputK> source(input, {M, InputK}, {M, InputK});
        TLOAD(activation, source);
    }
    const int expert_codes = panel.expert * (InputK / Group) * n;
    load_scale_stage<Columns>(a_scale, scale1, codes, data<S>(args, 3) + expert_codes,
                              InputK, n, panel.column, 0, !primed, true);
    load_scale_stage<Columns>(a_scale, scale3, codes, data<S>(args, 5) + expert_codes,
                              InputK, n, panel.column, 0, false, true);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
    constexpr int CubeK = KTile;
    constexpr int BankBytes = L0SlotBytes;
    static_assert(CubeK * Columns <= BankBytes);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    for (int step = 0; step < Steps; ++step) {
        const int stage = step % ResidentStages;
        MatNZ<F, K, Columns> w1, w3;
        TASSIGN(w1, Layout::Weights + stage * K * Columns);
        TASSIGN(w3, Layout::Weights + (ResidentStages + stage) * K * Columns);
        wait_intra_block(PIPE_MTE1, ReadyEvent + 2 * stage);
        for (int local = 0; local < K; local += CubeK) {
            const int k = step * K + local;
            TileLeft<F, M, CubeK> lhs;
            TileLeftScale<S, M, CubeK / Group> lhs_codes;
            TileRight<F, CubeK, Columns> rhs1, rhs3;
            TileRightScale<S, CubeK / Group, Columns> rhs1_codes, rhs3_codes;
            TASSIGN(lhs, local / CubeK * BankBytes);
            TASSIGN(lhs_codes, GetScaleAddr(lhs.data()));
            TASSIGN(rhs1, 0);
            TASSIGN(rhs3, BankBytes);
            TASSIGN(rhs1_codes, GetScaleAddr(rhs1.data()));
            TASSIGN(rhs3_codes, GetScaleAddr(rhs3.data()));
            // The intervening W1 uses the other L0A bank and retires
            // the previous W3 read before this bank is reused.
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
            TEXTRACT(lhs, activation, 0, k);
            TEXTRACT(lhs_codes, a_scale, 0, k / Group);
            TEXTRACT(rhs1, w1, local, 0);
            TEXTRACT(rhs1_codes, scale1, k / Group, 0);
            if (local + CubeK == K) set_intra_block(PIPE_MTE1, FreeEvent + 2 * stage);
            set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
            wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
            if (k == 0) TMATMUL_MX(gate, lhs, lhs_codes, rhs1, rhs1_codes);
            else TMATMUL_MX(gate, gate, lhs, lhs_codes, rhs1, rhs1_codes);
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
            // Load W3 into its own L0B bank while W1 is multiplying.
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
            if (local == 0) wait_intra_block(PIPE_MTE1, ReadyEvent + 2 * stage + LaneEventOffset);
            TEXTRACT(rhs3, w3, local, 0);
            TEXTRACT(rhs3_codes, scale3, k / Group, 0);
            set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
            wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
            if (k == 0) TMATMUL_MX(up, lhs, lhs_codes, rhs3, rhs3_codes);
            else TMATMUL_MX(up, up, lhs, lhs_codes, rhs3, rhs3_codes);
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        }
        set_intra_block(PIPE_MTE1, FreeEvent + 2 * stage + LaneEventOffset);
    }
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
    using Left = Tile<TileType::Vec, float, M, Layout::Left>;
    using Right = Tile<TileType::Vec, float, M, Layout::Right>;
    Left first_left, second_left;
    Right first_right, second_right;
    TASSIGN(first_left, Layout::OutputBase);
    TASSIGN(first_right, Layout::OutputBase);
    TASSIGN(second_left, Layout::OutputBase + M * Layout::Left * sizeof(float));
    TASSIGN(second_right, Layout::OutputBase + M * Layout::Right * sizeof(float));
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_intra_block(PIPE_FIX, ResultConsumed);
    wait_intra_block(PIPE_FIX, ResultConsumed + LaneEventOffset);
    TEXTRACT<Left, Acc<Columns>, AccToVecMode::SingleModeVec0>(first_left, gate, 0, 0);
    TEXTRACT<Left, Acc<Columns>, AccToVecMode::SingleModeVec0>(second_left, up, 0, 0);
    TEXTRACT<Right, Acc<Columns>, AccToVecMode::SingleModeVec1>(first_right, gate, 0, Layout::Left);
    TEXTRACT<Right, Acc<Columns>, AccToVecMode::SingleModeVec1>(second_right, up, 0, Layout::Left);
    set_intra_block(PIPE_FIX, ResultReady);
    set_intra_block(PIPE_FIX, ResultReady + LaneEventOffset);
    wait_intra_block(PIPE_FIX, ResultConsumed);
    wait_intra_block(PIPE_FIX, ResultConsumed + LaneEventOffset);
    pipe_barrier(PIPE_FIX);
}
#endif

template <int Columns>
__aicore__ inline void wide_panel(__gm__ int64_t* args, Panel panel, Panel next, int n,
                                  int rows, bool primed)
{
#ifdef __DAV_VEC__
    const int lane = get_subblockid();
    auto* base = data<uint8_t>(args, 2 + 2 * lane);
    auto* weight = base + panel.expert * n * (InputK / 2);
    auto* prefetch = next.expert >= 0 ? base + next.expert * n * (InputK / 2) : nullptr;
    stream_panel<Columns>(weight, panel.column, prefetch, next.column, lane, primed);
    using Layout = Geometry<Columns>;
    const int offset = panel.slot * M * n;
    auto* tokens = data<int32_t>(args, 8) + panel.slot * M;
    auto* weights = data<float>(args, 9) + panel.slot * M;
    auto* payload = data<F>(args, 10) + offset;
    auto* scales = data<uint8_t>(args, 11) + offset / Group;
    if (lane == 0)
        activate_rows<Layout::Left, Layout::OutputBase>(tokens, weights, payload, scales, n, panel.column, rows, n);
    else
        activate_rows<Layout::Right, Layout::OutputBase>(tokens, weights, payload, scales, n, panel.column + Layout::Left, rows, n);
#else
    wide_project<Columns>(args, panel, n, primed);
#endif
}
} // namespace wide_w13
