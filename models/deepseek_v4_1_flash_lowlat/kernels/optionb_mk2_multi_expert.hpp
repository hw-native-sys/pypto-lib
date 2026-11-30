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
// This flag is consumed before Fixpipe can overwrite the conversion buffers.
constexpr int WeightsRetired = ResultConsumed;
template <int Columns>
struct Geometry {
    static constexpr int PackedBytes = K * Columns / 2;
    static constexpr int ConvertedBytes = (K + 1) * Columns;
    static constexpr int VectorSlots = Columns == 320 ? 4 : 2;
    static constexpr int OutputBase = Columns == 320
        ? VectorSlots * PackedBytes + Stages * ConvertedBytes : ResultBase;
    static constexpr int Scale1 = Scale0L1 + InputK / Group * Columns;
    static constexpr int Depth = Columns == 320 ? E4ResidentStages : ResidentStages;
    static constexpr int Weights = Depth == E4ResidentStages
        ? Scale1 + InputK / Group * Columns : 128 * 1024;
    static constexpr int Activation = Weights + 2 * Depth * K * Columns;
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
__aicore__ __attribute__((noinline)) void stream_panel(__gm__ uint8_t* weight, int col, __gm__ uint8_t* next_weight,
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
        const int stage = step % Layout::Depth;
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
        if ((!PairedLoads || step % 2 == 1) && (future < Steps || (!PairedLoads && next_weight))) {
            set_flag(PIPE_V, PIPE_MTE2, raw_event);
            wait_flag(PIPE_V, PIPE_MTE2, raw_event);
            if constexpr (PairedLoads) load_pair<Columns>(weight, col, future - 1, slot / 2);
            else if (future < Steps) load_panel<Columns>(weight, col, future, slot);
            else load_panel<Columns>(next_weight, next_col, future - Steps, slot);
        }
        set_flag(PIPE_V, PIPE_MTE3, converted_event);
        wait_flag(PIPE_V, PIPE_MTE3, converted_event);
        if (step >= Layout::Depth) wait_intra_block(PIPE_MTE3, FreeEvent + 2 * stage);
        MatNZ<F, K, Columns> l1;
        TASSIGN(l1, Layout::Weights + (lane * Layout::Depth + stage) * K * Columns);
        TINSERT(l1, converted, 0, 0);
        set_intra_block(PIPE_MTE3, ReadyEvent + 2 * stage);
        set_flag(PIPE_MTE3, PIPE_V, converted_event);
    }
    for (int stage = 0; stage < Layout::Depth; ++stage)
        wait_intra_block(PIPE_MTE3, FreeEvent + 2 * stage);
    for (int slot = 0; slot < Stages; ++slot)
        wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(slot));
    // Retire both conversion slots before releasing Fixpipe.
    set_intra_block(PIPE_MTE3, WeightsRetired);
}
#endif

#ifdef __DAV_CUBE__
template <int Columns>
__aicore__ inline void wide_project(__gm__ int64_t* args, Panel panel, int n, bool primed, bool wait_for_reuse)
{
    using Layout = Geometry<Columns>;
    constexpr int FirstK = 1024;
    constexpr int RestK = InputK - FirstK;
    constexpr int FirstG = FirstK / Group;
    constexpr int RestG = RestK / Group;
    constexpr int Q = InputK / Group;
    using ActFirst = Tile<TileType::Mat, F, M, FirstK, BLayout::ColMajor, M, FirstK, SLayout::RowMajor, 512>;
    using ActRest = Tile<TileType::Mat, F, M, RestK, BLayout::ColMajor, M, RestK, SLayout::RowMajor, 512>;
    using AsFirst = Tile<TileType::Mat, S, M, FirstG, BLayout::RowMajor, M, FirstG, SLayout::RowMajor, 32>;
    using AsRest = Tile<TileType::Mat, S, M, RestG, BLayout::RowMajor, M, RestG, SLayout::RowMajor, 32>;
    using BsFirst = Tile<TileType::Mat, S, FirstG, Columns, BLayout::ColMajor, FirstG, Columns, SLayout::ColMajor, 32>;
    using BsRest = Tile<TileType::Mat, S, RestG, Columns, BLayout::ColMajor, RestG, Columns, SLayout::ColMajor, 32>;
    ActFirst act_first;
    ActRest act_rest;
    AsFirst as_first;
    AsRest as_rest;
    BsFirst s1_first, s3_first;
    BsRest s1_rest, s3_rest;
    Acc<Columns> gate, up;
    TASSIGN(act_first, Layout::Activation);
    TASSIGN(act_rest, Layout::Activation + M * FirstK);
    TASSIGN(as_first, 0);
    TASSIGN(as_rest, M * FirstG);
    TASSIGN(s1_first, Scale0L1);
    TASSIGN(s1_rest, Scale0L1 + FirstG * Columns);
    TASSIGN(s3_first, Layout::Scale1);
    TASSIGN(s3_rest, Layout::Scale1 + FirstG * Columns);
    TASSIGN(gate, 0);
    TASSIGN(up, M * Columns * sizeof(float));
    auto* input = data<F>(args, 0);
    auto* codes = data<S>(args, 1);
    const int expert_codes = panel.expert * Q * n;
    auto* ws1 = data<S>(args, 3) + expert_codes + panel.column * Q;
    auto* ws3 = data<S>(args, 5) + expert_codes + panel.column * Q;
    {
        if (!primed) {
            GM<F, M, FirstK> src0(input, {M, FirstK}, {M, InputK});
            GM<S, M, FirstG, pto::Layout::MX_A_ZZ> as0(codes, {M, FirstG}, {M, Q});
            TLOAD(act_first, src0);
            TLOAD(as_first, as0);
        }
        GM<S, FirstG, Columns, pto::Layout::MX_B_NN> b10(ws1, {FirstG, Columns}, {Q, n});
        GM<S, FirstG, Columns, pto::Layout::MX_B_NN> b30(ws3, {FirstG, Columns}, {Q, n});
        TLOAD<TLoadL2Hint::NotAllocKeep>(s1_first, b10);
        TLOAD<TLoadL2Hint::NotAllocKeep>(s3_first, b30);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
    }
    {
        if (!primed) {
            GM<F, M, RestK> src1(input + FirstK, {M, RestK}, {M, InputK});
            GM<S, M, RestG, pto::Layout::MX_A_ZZ> as1(codes + FirstG * M, {M, RestG}, {M, Q});
            TLOAD(act_rest, src1);
            TLOAD(as_rest, as1);
        }
        GM<S, RestG, Columns, pto::Layout::MX_B_NN> b11(ws1 + FirstG * 16, {RestG, Columns}, {Q, n});
        GM<S, RestG, Columns, pto::Layout::MX_B_NN> b31(ws3 + FirstG * 16, {RestG, Columns}, {Q, n});
        TLOAD<TLoadL2Hint::NotAllocKeep>(s1_rest, b11);
        TLOAD<TLoadL2Hint::NotAllocKeep>(s3_rest, b31);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
    }
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
    constexpr int CubeK = KTile;
    constexpr int BankBytes = L0SlotBytes;
    static_assert(CubeK * Columns <= BankBytes);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    for (int step = 0; step < Steps; ++step) {
        if (step * K == FirstK) wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
        const int stage = step % Layout::Depth;
        MatNZ<F, K, Columns> w1, w3;
        TASSIGN(w1, Layout::Weights + stage * K * Columns);
        TASSIGN(w3, Layout::Weights + (Layout::Depth + stage) * K * Columns);
        wait_intra_block(PIPE_MTE1, ReadyEvent + 2 * stage);
        for (int local = 0; local < K; local += CubeK) {
            const int k = step * K + local;
            const bool in_first = k < FirstK;
            const int k_off = in_first ? k : k - FirstK;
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
            if (in_first) {
                TEXTRACT(lhs, act_first, 0, k_off);
                TEXTRACT(lhs_codes, as_first, 0, k_off / Group);
            } else {
                TEXTRACT(lhs, act_rest, 0, k_off);
                TEXTRACT(lhs_codes, as_rest, 0, k_off / Group);
            }
            TEXTRACT(rhs1, w1, local, 0);
            if (in_first) TEXTRACT(rhs1_codes, s1_first, k_off / Group, 0);
            else TEXTRACT(rhs1_codes, s1_rest, k_off / Group, 0);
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
            if (in_first) TEXTRACT(rhs3_codes, s3_first, k_off / Group, 0);
            else TEXTRACT(rhs3_codes, s3_rest, k_off / Group, 0);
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
    wait_intra_block(PIPE_FIX, WeightsRetired);
    wait_intra_block(PIPE_FIX, WeightsRetired + LaneEventOffset);
    if constexpr (Layout::Right > Layout::Left) {
        TEXTRACT<Right, Acc<Columns>, AccToVecMode::SingleModeVec1>(first_right, gate, 0, Layout::Left);
        TEXTRACT<Right, Acc<Columns>, AccToVecMode::SingleModeVec1>(second_right, up, 0, Layout::Left);
        set_intra_block(PIPE_FIX, ResultReady + LaneEventOffset);
        TEXTRACT<Left, Acc<Columns>, AccToVecMode::SingleModeVec0>(first_left, gate, 0, 0);
        TEXTRACT<Left, Acc<Columns>, AccToVecMode::SingleModeVec0>(second_left, up, 0, 0);
        set_intra_block(PIPE_FIX, ResultReady);
    } else {
        TEXTRACT<Left, Acc<Columns>, AccToVecMode::SingleModeVec0>(first_left, gate, 0, 0);
        TEXTRACT<Left, Acc<Columns>, AccToVecMode::SingleModeVec0>(second_left, up, 0, 0);
        TEXTRACT<Right, Acc<Columns>, AccToVecMode::SingleModeVec1>(first_right, gate, 0, Layout::Left);
        TEXTRACT<Right, Acc<Columns>, AccToVecMode::SingleModeVec1>(second_right, up, 0, Layout::Left);
        set_intra_block(PIPE_FIX, ResultReady);
        set_intra_block(PIPE_FIX, ResultReady + LaneEventOffset);
    }
    if (wait_for_reuse) {
        wait_intra_block(PIPE_FIX, ResultConsumed);
        wait_intra_block(PIPE_FIX, ResultConsumed + LaneEventOffset);
    }
    pipe_barrier(PIPE_FIX);
}
#endif

template <int Columns>
__aicore__ inline void wide_panel(__gm__ int64_t* args, Panel panel, Panel next, int n,
                                  int rows, bool primed, bool wait_for_reuse)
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
        activate_rows<Layout::Left, Layout::OutputBase>(tokens, weights, payload, scales, n, panel.column, rows, n, true, wait_for_reuse);
    else
        activate_rows<Layout::Right, Layout::OutputBase>(tokens, weights, payload, scales, n, panel.column + Layout::Left, rows, n, true, wait_for_reuse);
#else
    wide_project<Columns>(args, panel, n, primed, wait_for_reuse);
#endif
}
} // namespace wide_w13
