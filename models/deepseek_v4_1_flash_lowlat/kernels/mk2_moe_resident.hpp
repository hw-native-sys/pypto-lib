// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once

#include "mk2_moe_abi.hpp"
#include "activation_mxfp8_m16.hpp"
#include "expert_routed_kernels_m16.hpp"

#ifdef __PTO_AUTO__
#error "MK2 hard MIX requires manual SYNCALL instructions"
#endif

#if defined(MK2_NATIVE)
#define get_block_idx(args) get_block_idx()
#define get_block_num(args) get_block_num()
#endif

#include "mk2_nz_stream.hpp"
#include "mk2_w2_continuous.hpp"
#include "mk2_w13_split.hpp"
#ifdef __DAV_CUBE__
#include "mk2_gate_parallel.hpp"
#endif

// Keep the constituent kernels' arithmetic and packing unchanged. These
// callable bodies use the enclosing resident task's logical block index.
#ifdef __DAV_CUBE__
namespace mk2_shared_down {
#define kernel_entry mk2_shared_w2_entry
#include "moe_shared_w2.cpp"
#undef kernel_entry
}
#endif

#ifdef __DAV_VEC__
namespace mk2_normalize {
using namespace ::dsv41;
#define kernel_entry mk2_rms_entry
#include "hc_rms_norm_quant_fast.cpp"
#undef kernel_entry
}
namespace mk2_route {
#define kernel_entry mk2_route_entry
#include "moe_gate_route.cpp"
#undef kernel_entry
}
namespace mk2_shared_activation {
#pragma push_macro("get_block_idx")
#undef get_block_idx
#define get_block_idx(args) (get_block_idx() - 6)
#define kernel_entry mk2_shared_activate_entry
#include "moe_shared_activate.cpp"
#undef kernel_entry
#pragma pop_macro("get_block_idx")
}
#endif

namespace mk2_routed_up {
#define kernel_entry mk2_routed_w13_entry
#include "moe_w13_dual_aiv.cpp"
#undef kernel_entry

#if defined(__DAV_VEC__)
template <int N>
__aicore__ void nz_up_load(__gm__ uint8_t* weight, int packed, int step, int slot)
{
    constexpr int K = Slice<N>;
    constexpr int Phases = K / dsv41::mk2::NzK;
    constexpr int Bytes = dsv41::mk2::NzK * N / 2;
    const int pitch = dsv41::mk2::NzK * packed / 2;
    Tile<TileType::Vec, uint8_t, Phases, Bytes> raw;
    TASSIGN(raw, slot * K * N / 2);
    GM<uint8_t, Phases, Bytes> gm(weight + step * Phases * pitch,
                                 {Phases, Bytes}, {Phases, pitch});
    TLOAD<TLoadL2Hint::NotAllocKeep>(raw, gm);
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(slot));
}

template <int N>
__aicore__ void nz_up_weights(__gm__ uint8_t* weight, __gm__ uint8_t* next, int packed, int lane, bool primed)
{
    using namespace dsv41::mk2;
    constexpr int K = Slice<N>;
    constexpr int Steps = InputK / K;
    constexpr int RawPitch = K * N / 2;
    constexpr int ConvertedPitch = (K + 1) * N;
    constexpr int ConvertedBase = RawRing * RawPitch;
    using Raw = Tile<TileType::Vec, uint8_t, K, N / 2>;
    using NZ = Tile<TileType::Vec, F, K, N, BLayout::ColMajor, K, N,
                    SLayout::RowMajor, 512, PadValue::Null, CompactMode::RowPlusOne>;
    NzLut lut;
    TASSIGN(lut, NzLutUb);
    if (!primed)
        for (int slot = 0; slot < RawRing; ++slot) nz_up_load<N>(weight, packed, slot, slot);
    for (int step = 0; step < Steps; ++step) {
        const int raw_slot = step % RawRing;
        const int stage = step % Stages;
        const auto raw_event = static_cast<event_t>(raw_slot);
        const auto converted_event = static_cast<event_t>(stage);
        Raw raw;
        NZ converted;
        TASSIGN(raw, raw_slot * RawPitch);
        TASSIGN(converted, ConvertedBase + stage * ConvertedPitch);
        wait_flag(PIPE_MTE2, PIPE_V, raw_event);
        if (step >= Stages) wait_flag(PIPE_MTE3, PIPE_V, converted_event);
        expand_nz_fp4<K, N, 4, NZ, Raw>(converted.data(), raw.data(), lut.data());
        const int future = step + RawRing;
        if (future < Steps || next != nullptr) {
            set_flag(PIPE_V, PIPE_MTE2, raw_event);
            wait_flag(PIPE_V, PIPE_MTE2, raw_event);
            if (future < Steps) nz_up_load<N>(weight, packed, future, raw_slot);
            else nz_up_load<N>(next, packed, future - Steps, raw_slot);
        }
        set_flag(PIPE_V, PIPE_MTE3, converted_event);
        wait_flag(PIPE_V, PIPE_MTE3, converted_event);
        if (step >= Stages) wait_intra_block(PIPE_MTE3, FreeEvent + 2 * stage);
        MatNZ<F, K, N> l1;
        TASSIGN(l1, WeightBase + (lane * Stages + stage) * WeightStride);
        TINSERT(l1, converted, 0, 0);
        set_intra_block(PIPE_MTE3, ReadyEvent + 2 * stage);
        set_flag(PIPE_MTE3, PIPE_V, converted_event);
    }
    for (int stage = 0; stage < Stages; ++stage) {
        wait_intra_block(PIPE_MTE3, FreeEvent + 2 * stage);
        wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(stage));
    }
}

template <int N>
__aicore__ void nz_up_tile(__gm__ int64_t* args, int expert, int slot, int n, int col, int rows, int expert_next, int col_next, bool primed)
{
    using dsv41::mk2::NzK;
    const int lane = get_subblockid();
    const int packed_col = col / 256 * 256;
    const int address = (expert * n + packed_col) * (InputK / 2) + (col - packed_col) * (NzK / 2);
    auto* base = data<uint8_t>(args, 2 + 2 * lane);
    __gm__ uint8_t* next = nullptr;
    if (expert_next >= 0) {
        const int packed_next = col_next / 256 * 256;
        const int next_address = (expert_next * n + packed_next) * (InputK / 2) +
                                 (col_next - packed_next) * (NzK / 2);
        next = base + next_address;
    }
    nz_up_weights<N>(base + address, next, 256, lane, primed);
    constexpr int Cols = N / 2;
    const int index = slot * M * n;
    activate_rows<Cols>(data<int32_t>(args, 8) + slot * M, data<float>(args, 9) + slot * M,
        data<F>(args, 10) + index, data<uint8_t>(args, 11) + index / Group,
        n, col + lane * Cols, rows, n);
}

__aicore__ void nz_up_entry(__gm__ int64_t* args)
{
    auto* ids = data<int32_t>(args, 6);
    auto* counts = data<int32_t>(args, 7);
    const int n = args[12], capacity = args[14];
    dcci(counts + capacity, SINGLE_CACHE_LINE);
    const int active = counts[capacity];
    acquire_route_ids(ids, active);
    acquire_route_ids(counts, active);
    const int workers = get_block_num(args);
    const int tile = active * (n / 128) <= workers ? 128 : 256;
    const int panels = n / tile;
    for (int item = get_block_idx(args); item < active * panels; item += workers) {
        const int slot = item / panels;
        const int col = item % panels * tile;
        const int next = item + workers;
        const int expert_next = next < active * panels ? ids[next / panels] : -1;
        const int col_next = next % panels * tile;
        const bool primed = item >= workers;
        if (tile == 128)
            nz_up_tile<128>(args, ids[slot], slot, n, col, counts[slot], expert_next, col_next, primed);
        else
            nz_up_tile<256>(args, ids[slot], slot, n, col, counts[slot], expert_next, col_next, primed);
    }
}
#endif
}

namespace {
using namespace dsv41;
using namespace dsv41::mk2;
constexpr int SharedDownTiles = Width / SharedWidth;

__aicore__ void routed_up(Lane& l)
{
    auto* a = l.args;
    auto* packed = l.packet(a[InputPayload], a[InputScales], a[RoutedW1], a[RoutedS1],
        a[RoutedW3], a[RoutedS3], a[ExpertIds], a[Counts], a[Tokens], a[RouteWeights],
        a[RoutedPayload], a[RoutedScales], RoutedWidth, RoutedWidth, RouteSlots);
#if defined(__DAV_VEC__)
    mk2_routed_up::nz_up_entry(packed);
#else
    mk2_routed_up::mk2_routed_w13_entry(packed);
#endif
}

__aicore__ void routed_down(Lane& l, W2PanelLayout layout)
{
    auto* a = l.args;
    const int columns = layout == W2PanelLayout::Contiguous160 ? Width / Clusters : LocalWidth;
    w2_continuous_entry(l.packet(a[RoutedPayload], a[RoutedScales], a[RoutedW2], a[RoutedS2],
        a[ExpertIds], a[Counts], a[Reverse], a[SharedOutput], a[Wire], RoutedWidth, Width, RouteSlots,
        columns, Rows, 6, 1));
}

#ifdef __DAV_CUBE__
__aicore__ void gate_and_shared_up(Lane& lane)
{
    auto* a = lane.args;
    const int block = lane.block;
    constexpr int GateCubes = 16;
    if (block < GateCubes) {
        constexpr int Panels = 4;
        constexpr int Columns = Experts / Panels;
        const int split = block / Panels;
        const int col = block % Panels * Columns;
        gate_parallel::score_panel<Columns, Panels>(data<bfloat16_t>(a, Normalized),
            data<bfloat16_t>(a, RouterWeight) + col * Width,
            data<float>(a, GateParts) + split * M * Experts + col, split * (Width / 4));
    } else {
        const bool up = block >= 24;
        const int panel = (block - GateCubes) % 8;
        const int col = panel < 2 ? panel * 64 : 128 + (panel - 2) * 32;
        auto* weight = data<F>(a, up ? SharedW3 : SharedW1);
        auto* scale = data<S>(a, up ? SharedS3 : SharedS1);
        auto* output = data<bfloat16_t>(a, up ? SharedUp : SharedGate) + col;
        if (panel < 2)
            project_fp8<64>(data<F>(a, InputPayload), data<S>(a, InputScales), weight, scale,
                output, Width, SharedWidth, col, SharedWidth, 0, Width);
        else
            project_fp8<32>(data<F>(a, InputPayload), data<S>(a, InputScales), weight, scale,
                output, Width, SharedWidth, col, SharedWidth, 0, Width);
    }
}
#elif defined(__DAV_VEC__)
__aicore__ void stage_shared_weights(Lane& lane)
{
    constexpr int Slice = 4096;
    using Prefetch = Tile<TileType::Vec, F, 1, Slice>;
    Prefetch scratch;
    TASSIGN(scratch, 0);
    GM<F, 1, Slice> gate(data<F>(lane.args, SharedW1) + lane.block * Slice, {1, Slice}, {1, Slice});
    GM<F, 1, Slice> up(data<F>(lane.args, SharedW3) + lane.block * Slice, {1, Slice}, {1, Slice});
    TLOAD<TLoadL2Hint::NormalPersistent>(scratch, gate);
    TLOAD<TLoadL2Hint::NormalPersistent>(scratch, up);
}

#endif

#include "mk2_parallel_phases.hpp"

__aicore__ inline void normalize_mk2(Lane& lane, int role)
{
    auto* a = lane.args;
#ifdef __DAV_VEC__
    if (role == 1) {
        mk2_normalize::mk2_rms_entry(lane.packet(a[Collapsed], a[Squares], a[Gamma], a[Active], a[Normalized],
            a[InputPayload], a[InputScales], Rows, 1, __builtin_bit_cast(uint32_t, 0.000001f)));
    } else {
        stage_shared_weights(lane);
    }
#endif
    lane.join(1);
}

__aicore__ void run_mk2(Lane& lane, int role, const Mk2Args* launch = nullptr)
{
    auto* a = lane.args;
    lane.stamps[0] = get_sys_cnt();
    if (launch == nullptr || !launch->prenorm_ready) {
        normalize_mk2(lane, role);
    } else {
        if (launch->normalized != 0) {
            lane.args[Normalized] = launch->normalized;
            lane.args[InputPayload] = launch->input_payload;
            lane.args[InputScales] = launch->input_scales;
        }
        lane.stamps[1] = get_sys_cnt();
    }

#ifdef __DAV_CUBE__
    gate_and_shared_up(lane);
#endif
    lane.join(2);

    route_rows(lane, role);
    lane.join(3);
    if (empty_rank(lane)) {
        shared_only(lane, role);
        lane.complete();
        return;
    }

#if defined(__DAV_VEC__)
    NzLut lut;
    TASSIGN(lut, NzLutUb);
    init_nz_lut(lut.data());
#endif
    const bool split_w13 = launch && launch->split_k_w13 && dsv41::mk2::splitk::run(lane);
    if (!split_w13) routed_up(lane);
#ifdef __DAV_CUBE__
    if (!shared_down_on_idle(lane) && lane.block < SharedDownTiles) {
        mk2_shared_down::mk2_shared_w2_entry(lane.packet(a[SharedPayload], a[SharedScales], a[SharedW2],
            a[SharedS2], a[SharedOutput], Width));
    }
#endif
    lane.join(4);

    routed_down(lane, launch ? launch->w2_layout : W2PanelLayout::Band640);
    lane.complete();
}
}  // namespace

#if defined(MK2_NATIVE)
#undef get_block_idx
#undef get_block_num
#endif

namespace dsv41::mk2 {

// All 32 MIX triplets call this entry in the same layer order. The caller
// owns 30 descriptor slots followed by generation and rank scalars.
__aicore__ inline void run_optionb_mk2(__gm__ int64_t* arguments, int block, int role)
{
    Lane lane(arguments, block, role);
    run_mk2(lane, role);
}

// The caller must publish the BF16 input, MXFP8 payload and scale pairs
// before any lane enters this overload. The raw-input entry stays intact.
__aicore__ inline void run_optionb_mk2(const Mk2Args& launch, int block, int role)
{
    Lane lane(launch.descriptors, block, role, launch.packets_ready);
    run_mk2(lane, role, &launch);
}

}  // namespace dsv41::mk2
