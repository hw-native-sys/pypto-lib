// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once

#include "expert_routed_kernels_m16.hpp"
#include "mk2_nz_stream.hpp"

namespace dsv41::mk2 {
namespace {
constexpr int RouteStride = 8;
constexpr int MaxRows = 6;
constexpr int MaxRoutes = 36;
constexpr int PackedPanel = 256;
constexpr int PartialsUb = RawSlots * StreamK * PackedPanel / 4 + 2 * (StreamK / 2 + 1) * PackedPanel;
constexpr int PartialsReady = 6;
constexpr int OutputWritten = 8;

struct DownProjection {
    __gm__ F* input;
    __gm__ S* input_scale;
    __gm__ uint8_t* weight;
    __gm__ S* weight_scale;
    __gm__ int32_t* ids;
    __gm__ int32_t* counts;
    __gm__ int32_t* reverse;
    __gm__ float* shared;
    __gm__ float* out;
    int k;
    int width;
    int rows;
    int topk;
    int active;
    bool bf16_wire;
};

#ifdef __DAV_VEC__
__aicore__ inline __gm__ uint8_t* expert_panel(const DownProjection& p, int slot, int col)
{
    return p.weight + (p.ids[slot] * p.width + col) * (p.k / 2);
}

constexpr int PrimedRawSlots = 2;

__aicore__ inline bool prime_w2_weights(__gm__ int64_t* args, int block)
{
    auto* counts = data<int32_t>(args, 5);
    const int slots = args[11], packed_width = args[12], k = args[9];
    if (packed_width != 160 || k < PrimedRawSlots * StreamK || counts[slots] < 1 ||
        (counts[slots] == 4 && block % 8 < 4)) return false;
    const int first = data<int32_t>(args, 4)[0];
    const int width = args[10];
    auto* weight = data<uint8_t>(args, 2) + (first * width + block * packed_width) * (k / 2);
    for (int slot = 0; slot < PrimedRawSlots; ++slot)
        load_down_panel<160, 160>(weight, slot * StreamK, slot);
    return true;
}

template <int NT, int Depth = L1Slots>
__aicore__ inline int stream_experts(const DownProjection& p, int col, bool primed)
{
    const int steps = p.k / StreamK;
    const int total = steps * p.active;
    if (total == 0) return 0;
    constexpr int Ring = DownRingSlots<NT>;
    static_assert(PrimedRawSlots <= Ring && Ring <= 8);
    for (int slot = primed ? PrimedRawSlots : 0; slot < Ring && slot < total; ++slot)
        load_down_panel<NT, NT>(expert_panel(p, slot / steps, col), (slot % steps) * StreamK, slot);
    for (int step = 0; step < total; ++step) {
        const int next = step + Ring;
        auto* panel = next < total ? expert_panel(p, next / steps, col) : nullptr;
        nz_down_insert<NT, NT, Depth>(panel, (next % steps) * StreamK, step, step + 1 == total);
    }
    return total;
}
#endif

constexpr int ResidentDownK = 2304;

#ifdef __DAV_CUBE__

template <int NT, int Depth = L1Slots>
struct ExpertOperands {
    ActivationStage activation;
    AScaleStage activation_scale;
    BScaleStage<NT> weight_scale;

    __aicore__ inline void bind(int bank)
    {
        constexpr int ActivationBytes = M * ResidentDownK;
        constexpr int WeightScaleBytes = ScaleStageK / Group * NT;
        constexpr int ActivationScaleBytes = M * ScaleStageK / Group;
        constexpr int WeightsEnd = WeightL1 + Depth * DownWeightStageK<NT> * NT;
        constexpr int Operands = NT == 160 ? WeightsEnd : ActivationL1;
        constexpr int Scales = Operands + 2 * ActivationBytes;
        static_assert(Scales + 2 * (WeightScaleBytes + ActivationScaleBytes) <= 512 * 1024);
        TASSIGN(activation, Operands + bank * ActivationBytes);
        TASSIGN(weight_scale, Scales + bank * WeightScaleBytes);
        TASSIGN(activation_scale, Scales + 2 * WeightScaleBytes + bank * ActivationScaleBytes);
        activation.SetValidCol(ResidentDownK);
    }

    __aicore__ inline void load(const DownProjection& p, int expert_slot, int col)
    {
        auto* input = p.input + expert_slot * M * ResidentDownK;
        auto* scales = p.input_scale + expert_slot * M * (ResidentDownK / Group);
        auto* weights = p.weight_scale + p.ids[expert_slot] * (ResidentDownK / Group) * p.width;
        const int rows = p.counts[expert_slot];
        using LiveRows = Tile<TileType::Mat, F, M, ScaleStageK, BLayout::ColMajor, DYNAMIC, DYNAMIC,
                              SLayout::RowMajor, 512>;
        LiveRows live(rows, ResidentDownK);
        TASSIGN(live, reinterpret_cast<uint64_t>(activation.data()));
        GM<F, DYNAMIC, ResidentDownK> src(input, {rows, ResidentDownK}, {M, ResidentDownK});
        TLOAD(live, src);
        constexpr auto WeightHint = NT == 160 ? TLoadL2Hint::NotAllocKeep : TLoadL2Hint::NormalFirstVictim;
        load_scale_stage<NT, WeightHint>(activation_scale, weight_scale, scales, weights, ResidentDownK, p.width,
                             col, 0, true, true);
    }
};

template <int NT, int Depth = L1Slots>
__aicore__ inline void prefetch_expert(const DownProjection& p, int slot, int col)
{
    const int bank = slot % 2;
    const auto ready = static_cast<event_t>(EVENT_ID4 + bank);
    if (slot >= 2) wait_flag(PIPE_MTE1, PIPE_MTE2, ready);
    ExpertOperands<NT, Depth> next;
    next.bind(bank);
    next.load(p, slot, col);
    set_flag(PIPE_MTE2, PIPE_MTE1, ready);
}

template <int NT, int Depth = L1Slots>
__aicore__ inline void project_preloaded(Acc<NT>& acc, const DownProjection& p, int slot)
{
    constexpr int Steps = ResidentDownK / StreamK;
    const int bank = slot % 2;
    const auto ready = static_cast<event_t>(EVENT_ID4 + bank);
    ExpertOperands<NT, Depth> live;
    live.bind(bank);
    // These tile views are reconstructed after the load, so restore their K extents.
    live.activation_scale.SetValidCol(ResidentDownK / Group);
    live.weight_scale.SetValidRow(ResidentDownK / Group);
    wait_flag(PIPE_MTE2, PIPE_MTE1, ready);
    for (int step = 0; step < Steps; ++step) {
        const bool last = slot + 1 == p.active && step + 1 == Steps;
        stream_stage<NT, StreamK, Depth, DownWeightStageK<NT>>(
            acc, live.activation, live.activation_scale, live.weight_scale, step * StreamK, slot * Steps + step, last);
    }
    if (slot + 2 < p.active) set_flag(PIPE_MTE1, PIPE_MTE2, ready);
}
#endif

template <int NT, int Depth = L1Slots, bool ReleaseOnAiv = false>
__aicore__ inline void project_panel(const DownProjection& p, int col, const int* row_offsets,
                                      bool overlap_operands, bool primed = false, bool routes_acquired = false)
{
    constexpr int Cols = NT == KTile ? NT : NT / 2;
    constexpr int RowBytes = Cols * sizeof(float);
    constexpr bool PackedStream = NT == 160 && Depth == PackedDownStages;
    // Reuse a weight-ready ID for Cube's result signal only after Cube has consumed all
    // weight-ready flags. The optional AIV acknowledgement follows its drain of all free flags.
    constexpr int Ready = PackedStream ? ReadyEvent : PartialsReady;
    constexpr int Written = PackedStream ? FreeEvent : OutputWritten;
    static_assert(Ready < LaneEventOffset && Written < LaneEventOffset);
    static_assert(!PackedStream || ReadyEvent + 2 * (Depth - 1) < pto::SYNC_AIC_FLAG);
    static_assert(!PackedStream || (down_weight_free_event<Depth>(Depth - 1) == pto::SYNC_AIV_ONLY_ALL + 1 &&
                                    down_weight_free_event<Depth>(Depth - 1) < LaneEventOffset));
    static_assert(PackedStream || FreeEvent + 2 * (Depth - 1) < Ready);
#ifdef __DAV_CUBE__
    using Result = Tile<TileType::Vec, float, M, Cols>;
    constexpr bool DoubleBuffer = NT == 160;
    constexpr int AccumulatorBytes = M * NT * sizeof(float);
    Acc<NT> acc;
    const bool overlap = overlap_operands && p.k == ResidentDownK && p.active > 0;
    if (overlap) {
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        prefetch_expert<NT, Depth>(p, 0, col);
    }
    for (int slot = 0; slot < p.active; ++slot) {
        const int bank = DoubleBuffer ? slot % 2 : 0;
        TASSIGN(acc, bank * AccumulatorBytes);
        // Fixpipe can drain one result while Cube accumulates into the other bank.
        if (DoubleBuffer && slot >= 2) {
            if (bank == 0) wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
            else wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
        }
        if (overlap) {
            if (slot + 1 < p.active) prefetch_expert<NT, Depth>(p, slot + 1, col);
            project_preloaded<NT, Depth>(acc, p, slot);
            if (slot + 1 == p.active) {
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
            }
        } else {
            const int expert = p.ids[slot];
            auto* input = p.input + slot * M * p.k;
            auto* input_scale = p.input_scale + slot * M * (p.k / Group);
            auto* weight_scale = p.weight_scale + expert * (p.k / Group) * p.width;
            const int first_step = slot * (p.k / StreamK);
            const bool final = slot + 1 == p.active;
            stream_projection_acc<NT, Depth, DownWeightStageK<NT>>(acc, input, input_scale, weight_scale, p.k, p.width, col,
                                  false, false, first_step, final);
            // Retire L1 operand reads before the next expert reloads activation and scales.
            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
        }
        Result result;
        TASSIGN(result, PartialsUb + row_offsets[slot] * RowBytes);
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        TEXTRACT<Result, Acc<NT>, AccToVecMode::SingleModeVec0>(result, acc, 0, 0);
        if constexpr (NT > KTile)
            TEXTRACT<Result, Acc<NT>, AccToVecMode::SingleModeVec1>(result, acc, 0, Cols);
        if (bank == 0) set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        else set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
        if constexpr (!DoubleBuffer) wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    }
    set_intra_block(PIPE_FIX, Ready);
    if constexpr (NT > KTile) set_intra_block(PIPE_FIX, Ready + LaneEventOffset);
    if constexpr (DoubleBuffer) {
        if (p.active > 0) wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        if (p.active > 1) wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
    }
    if constexpr (!ReleaseOnAiv) {
        wait_intra_block(PIPE_FIX, Written);
        if constexpr (NT > KTile) wait_intra_block(PIPE_FIX, Written + LaneEventOffset);
    }
    pipe_barrier(PIPE_ALL);
#elif defined(__DAV_VEC__)
    constexpr int SharedUb = PartialsUb + (MaxRoutes + M) * RowBytes;
    constexpr int PackedUb = SharedUb + MaxRows * RowBytes;
    static_assert(DownRingSlots<NT> * StreamK * NT / 4 +
                  2 * (StreamK / 2 + 1) * NT <= PartialsUb);
    static_assert(PackedUb + MaxRows * Cols * sizeof(bfloat16_t) <= W13LutStart);
    using Row = Tile<TileType::Vec, float, 1, Cols>;
    using Output = Tile<TileType::Vec, float, MaxRows, Cols, BLayout::RowMajor, DYNAMIC, Cols>;
    using Packed = Tile<TileType::Vec, bfloat16_t, MaxRows, Cols, BLayout::RowMajor, DYNAMIC, Cols>;
    const int steps = stream_experts<NT, Depth>(p, col, primed);
    constexpr bool PrefetchShared = NT == 160;
    if constexpr (!PrefetchShared) nz_down_retire<NT, Depth>(steps);
    const int lane = get_subblockid();
    if (NT == KTile && lane != 0) return;

    const int offset = col + lane * Cols;
    Output tile(p.rows);
    TASSIGN(tile, SharedUb);
    GM<float, DYNAMIC, Cols> shared(p.shared + offset, {p.rows, Cols}, {p.rows, p.width});
    TLOAD(tile, shared);
    if constexpr (PrefetchShared) {
        // SharedUb follows the entire partials arena, so shared-output DMA can
        // overlap the last routed projection and the weight-stream retire.
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
        nz_down_retire<NT, Depth>(steps);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
    } else {
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }
    wait_intra_block(PIPE_V, Ready);
    for (int row = 0; row < p.rows; ++row) {
        Row acc;
        TASSIGN(acc, SharedUb + row * RowBytes);
        // W13 applies route weights. Accumulate the resulting W2 rows in token top-k order.
        for (int choice = 0; choice < p.topk; ++choice) {
            const int index = p.reverse[row * RouteStride + choice];
            if (index >= 0) {
                const int part_row = row_offsets[index / M] + index % M;
                Row part;
                TASSIGN(part, PartialsUb + part_row * RowBytes);
                TADD(acc, acc, part);
            }
        }
    }
    Packed narrowed(p.rows);
    TASSIGN(narrowed, PackedUb);
    if (p.bf16_wire) TCVT(narrowed, tile, RoundMode::CAST_RINT);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    if (p.bf16_wire) {
        GM<bfloat16_t, DYNAMIC, Cols> out(reinterpret_cast<__gm__ bfloat16_t*>(p.out) + offset,
                                          {p.rows, Cols}, {p.rows, p.width});
        TSTORE<dsv41::WtShareStoreHint>(out, narrowed);
    } else {
        GM<float, DYNAMIC, Cols> out(p.out + offset, {p.rows, Cols}, {p.rows, p.width});
        TSTORE(out, tile);
    }
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
    dsb(DSB_DDR);
    if constexpr (!ReleaseOnAiv) set_intra_block(PIPE_S, Written);
    if (routes_acquired) pipe_barrier(PIPE_MTE3);
    else pipe_barrier(PIPE_ALL);
#endif
}
}  // namespace

template <typename T, bool Bound>
__aicore__ inline __gm__ T* down_descriptor(__gm__ int64_t* args, int index)
{
    if constexpr (!Bound) return data<T>(args, index);
    // Resident packet descriptors are bound once, before the device launch.
    auto* tensor = reinterpret_cast<__gm__ Tensor*>(args[index]);
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

template <bool Bound = false, bool ReleaseOnAiv = false>
__aicore__ __attribute__((noinline)) void w2_continuous_entry(__gm__ int64_t* args, bool overlap_operands = true,
                                           bool primed = false, bool routes_acquired = false,
                                           __gm__ bfloat16_t* wire = nullptr)
{
    auto* counts = down_descriptor<int32_t, Bound>(args, 5);
    const int slots = args[11], packed_width = args[12];
    // The resident W13 stage acquired these same count and ID lines on every lane.
    if (!routes_acquired) dcci(counts + slots, SINGLE_CACHE_LINE);
    DownProjection p{
        down_descriptor<F, Bound>(args, 0), down_descriptor<S, Bound>(args, 1), down_descriptor<uint8_t, Bound>(args, 2), down_descriptor<S, Bound>(args, 3),
        down_descriptor<int32_t, Bound>(args, 4), counts, down_descriptor<int32_t, Bound>(args, 6), down_descriptor<float, Bound>(args, 7),
        wire ? reinterpret_cast<__gm__ float*>(wire) : down_descriptor<float, Bound>(args, 8),
        static_cast<int>(args[9]), static_cast<int>(args[10]), static_cast<int>(args[13]),
        static_cast<int>(args[14]), counts[slots], args[15] != 0,
    };
    if (!routes_acquired) {
        acquire_route_ids(p.ids, p.active);
        acquire_route_ids(p.counts, p.active);
    }
#ifdef __DAV_VEC__
    acquire_route_ids(p.reverse, p.rows * RouteStride);
#endif
    // FIX writes an M16 tile. The next expert overwrites only the preceding tile's padding.
    int row_offsets[MaxRoutes];
    int live_rows = 0;
    for (int slot = 0; slot < p.active; ++slot) {
        row_offsets[slot] = live_rows;
        live_rows += p.counts[slot];
    }

    if (packed_width == 160) {
        const int col = get_block_idx(args) * packed_width;
        project_panel<160, PackedDownStages, ReleaseOnAiv>(p, col, row_offsets,
                                                          overlap_operands, primed, routes_acquired);
        return;
    }

    const int band_panels = (packed_width + 255) / 256 + (packed_width % 256 == 192);
    const int panels = (p.width / packed_width) * band_panels;
    for (int panel = get_block_idx(args); panel < panels; panel += get_block_num(args)) {
        const int band = panel / band_panels;
        const int raw_col = (panel % band_panels) * 256;
        const int col = raw_col < packed_width ? raw_col : packed_width - 64;
        const int output_col = band * packed_width + col;
        const int width = panel_width(packed_width - col);
        if (width == 256) project_panel<256>(p, output_col, row_offsets, overlap_operands);
        else if (width == 128) project_panel<128>(p, output_col, row_offsets, overlap_operands);
    }
}
}  // namespace dsv41::mk2
