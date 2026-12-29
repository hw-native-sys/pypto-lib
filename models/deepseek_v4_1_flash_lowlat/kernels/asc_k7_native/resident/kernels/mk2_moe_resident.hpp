#include "mode_a_profile_clock.hpp"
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
#include "resident_mesh_prenorm.hpp"
#include "activation_mxfp8_m16.hpp"
#include "expert_routed_kernels_m16.hpp"

#ifdef __PTO_AUTO__
#error "MK2 hard MIX requires manual SYNCALL instructions"
#endif

#define get_block_idx(args) get_block_idx()
#define get_block_num(args) get_block_num()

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
namespace mk2_target_shared_activation {
#pragma push_macro("get_block_idx")
#undef get_block_idx
#define get_block_idx(args) (get_block_idx() - 8)
#define kernel_entry mk2_target_shared_activate_entry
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
__aicore__ __attribute__((noinline)) void nz_up_load(__gm__ uint8_t* weight, int packed, int step, int slot)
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

// A full 256-column panel holds its two consecutive K128 slices contiguously.
__aicore__ __attribute__((noinline)) void nz_up_load_pair(__gm__ uint8_t* weight, int step, int slot)
{
    constexpr int Bytes = 2 * dsv41::mk2::NzK * 256 / 2;
    Tile<TileType::Vec, uint8_t, 1, Bytes> raw;
    TASSIGN(raw, slot * Bytes);
    GM<uint8_t, 1, Bytes> source(weight + step * (Bytes / 2), {1, Bytes}, {1, Bytes});
    TLOAD<TLoadL2Hint::NotAllocKeep>(raw, source);
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(slot));
}

template <int N, int Depth>
__aicore__ __attribute__((noinline)) void nz_up_weights(__gm__ uint8_t* weight, __gm__ uint8_t* next, int packed, int lane, bool primed)
{
    using namespace dsv41::mk2;
    constexpr int K = Slice<N>;
    constexpr int Steps = InputK / K;
    constexpr int Ring = N == PairedColumns ? PairedRawRing : RawRing;
    constexpr int RawPitch = K * N / 2;
    constexpr int ConvertedPitch = (K + 1) * N;
    constexpr int ConvertedBase = Ring * RawPitch;
    static_assert(ConvertedBase + Stages * ConvertedPitch <= ResidentResultBase<N, Depth>);
    static_assert(ResidentResultBase<N, Depth> < W13LutStart);
    using Raw = Tile<TileType::Vec, uint8_t, K, N / 2>;
    using NZ = Tile<TileType::Vec, F, K, N, BLayout::ColMajor, K, N,
                    SLayout::RowMajor, 512, PadValue::Null, CompactMode::RowPlusOne>;
    NzLut lut;
    TASSIGN(lut, NzLutUb);
    constexpr bool Paired = N == 256;
    static_assert(Ring % 2 == 0 && Steps % 2 == 0);
    // Cross-panel prefetch keeps slot order only for an integral number of rings.
    constexpr bool CarryPriming = Steps % Ring == 0;
    if (!CarryPriming || !primed) {
        if constexpr (Paired) {
            for (int slot = 0; slot < Ring / 2; ++slot) nz_up_load_pair(weight, 2 * slot, slot);
        } else {
            for (int slot = 0; slot < Ring; ++slot) nz_up_load<N>(weight, packed, slot, slot);
        }
    }
    for (int step = 0; step < Steps; ++step) {
        const int raw_slot = step % Ring;
        const int stage = step % Depth;
        const int converted_slot = step % Stages;
        const auto raw_event = static_cast<event_t>(Paired ? raw_slot / 2 : raw_slot);
        const auto converted_event = static_cast<event_t>(converted_slot);
        Raw raw;
        NZ converted;
        TASSIGN(raw, raw_slot * RawPitch);
        TASSIGN(converted, ConvertedBase + converted_slot * ConvertedPitch);
        if (!Paired || step % 2 == 0) wait_flag(PIPE_MTE2, PIPE_V, raw_event);
        if (step >= Stages) wait_flag(PIPE_MTE3, PIPE_V, converted_event);
        expand_nz_fp4<K, N, 8, NZ, Raw, true>(converted.data(), raw.data(), lut.data());
        const int future = step + Ring;
        if ((!Paired || step % 2 == 1) && (future < Steps || (CarryPriming && next != nullptr))) {
            set_flag(PIPE_V, PIPE_MTE2, raw_event);
            wait_flag(PIPE_V, PIPE_MTE2, raw_event);
            auto* source = future < Steps ? weight : next;
            const int offset = future < Steps ? future : future - Steps;
            if constexpr (Paired) nz_up_load_pair(source, offset - 1, raw_slot / 2);
            else nz_up_load<N>(source, packed, offset, raw_slot);
        }
        set_flag(PIPE_V, PIPE_MTE3, converted_event);
        wait_flag(PIPE_V, PIPE_MTE3, converted_event);
        if (step >= Depth) wait_intra_block(PIPE_MTE3, FreeEvent + 2 * stage);
        MatNZ<F, K, N> l1;
        TASSIGN(l1, WeightBase + (lane * Depth + stage) * WeightStride);
        TINSERT(l1, converted, 0, 0);
        set_intra_block(PIPE_MTE3, ReadyEvent + 2 * stage);
        set_flag(PIPE_MTE3, PIPE_V, converted_event);
    }
    for (int stage = 0; stage < Depth; ++stage)
        wait_intra_block(PIPE_MTE3, FreeEvent + 2 * stage);
    for (int slot = 0; slot < Stages; ++slot)
        wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(slot));
}

template <int N, int Depth = N == PairedColumns ? E4ResidentStages : ResidentStages>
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
    nz_up_weights<N, Depth>(base + address, next, 256, lane, primed);
    const bool live_only = n == dsv41::mk2::RoutedWidth;
    constexpr int Cols = N / 2;
    const int index = slot * M * n;
    activate_rows<Cols, ResidentResultBase<N, Depth>>(data<int32_t>(args, 8) + slot * M, data<float>(args, 9) + slot * M,
        data<F>(args, 10) + index, data<uint8_t>(args, 11) + index / Group,
        n, col + lane * Cols, rows, n, live_only, !live_only || expert_next >= 0);
}

#endif

#include "resident_mk2_multi_expert.hpp"

__aicore__ inline void run_routed_panels(__gm__ int64_t* args, int active)
{
    // routed_up binds the resident width in both of its packet extents.
    constexpr int n = dsv41::mk2::RoutedWidth;
    static_assert(n % 256 == 0);
    auto* ids = data<int32_t>(args, 6);
    auto* counts = data<int32_t>(args, 7);
    const int workers = get_block_num(args);
    acquire_route_ids(ids, active);
    acquire_route_ids(counts, active);
    const int worker = get_block_idx(args);
    if (workers != dsv41::mk2::Clusters || (active != 4 && active != 5 && active != 8 && active != 11)) {
        const bool narrow = active * (n / 128) <= workers;
        const int tile = narrow ? 128 : 256;
        const int panels = n / tile;
        const int jobs = active * panels;
        for (int item = worker; item < jobs; item += workers) {
            const int slot = item / panels, col = item % panels * tile;
            const int next = item + workers;
            const bool more = next < jobs;
#ifdef __DAV_VEC__
            const int expert = more ? ids[next / panels] : -1;
            const int col_next = next % panels * tile;
            const bool primed = item >= workers;
            if (narrow) nz_up_tile<128>(args, ids[slot], slot, n, col, counts[slot], expert, col_next, primed);
            else nz_up_tile<256>(args, ids[slot], slot, n, col, counts[slot], expert, col_next, primed);
#else
            const int packed_col = col / 256 * 256;
            if (narrow) {
                project<128, ResidentStages>(args, ids[slot], slot, n, col, counts[slot], n, packed_col, 256, true, more);
            } else {
                project<256, E4ResidentStages>(args, ids[slot], slot, n, col, counts[slot], n, packed_col, 256, true, more);
            }
#endif
        }
        return;
    }
    if (active == 4) {
        const int slot = worker / 8;
        const int joint = worker % 8;
        if (joint < 4) {
            wide_w13::wide_panel<320>(args, {ids[slot], slot, joint * 320},
                                           {-1,0,0}, n, counts[slot], false, false);
        } else {
            const int col = 1280 + (joint - 4) * 256;
#ifdef __DAV_VEC__
            nz_up_tile<256, E4ResidentStages>(args, ids[slot], slot, n, col, counts[slot], -1, 0, false);
#else
            project<256, E4ResidentStages>(args, ids[slot], slot, n, col, counts[slot], n, col, 256, true, false);
#endif
        }
        return;
    }
    const int wide = active == 8 || active >= 11 ? 4 : 6;
    const int total_wide = active * wide;
    // Mixed schedules can reuse the result area for a narrow panel.
    int first = worker, count = 1;
    if (active >= 11) {
        const int doubles = total_wide - workers;
        const int singles = workers - doubles;
        first = worker < doubles ? 2 * singles + worker : 2 * (worker - doubles);
        count = worker < doubles ? 1 : 2;
    }
    const bool has_narrow = wide != 6 && first < active * 3;
    for (int job = worker; job < total_wide; job += workers) {
        const int slot = job / wide;
        const int next = job + workers;
        const wide_w13::Panel panel{ids[slot], slot, job % wide * 384};
        const wide_w13::Panel future{
            next < total_wide ? ids[next / wide] : -1, next / wide, next % wide * 384,
        };
        wide_w13::wide_panel<384>(args, panel, future, n, counts[slot], job >= workers, next < total_wide || has_narrow);
    }
    if (wide == 6) return;

    // For the mixed schedule, triplets with one wide panel can take two
    // narrow panels. Triplets with two wide panels take at most one.
    for (int i = 0; i < count && first + i < active * 3; ++i) {
        const int job = first + i;
        const int slot = job / 3;
        const int column = wide * 384 + (job % 3) * 256;
        const int next = job + 1;
        const bool more = i + 1 < count && next < active * 3;
#ifdef __DAV_VEC__
        nz_up_tile<256, E4ResidentStages>(args, ids[slot], slot, n, column, counts[slot], more ? ids[next / 3] : -1,
                        wide * 384 + next % 3 * 256, i != 0);
#else
        project<256, E4ResidentStages>(args, ids[slot], slot, n, column, counts[slot], n, column, 256, true, more);
#endif
    }
}
}

namespace {
using namespace dsv41;
using namespace dsv41::mk2;
constexpr int SharedDownTiles = Width / SharedWidth;

__aicore__ void routed_up(Lane& l, int active)
{
    auto* a = l.args;
    auto* packed = l.packet(a[InputPayload], a[InputScales], a[RoutedW1], a[RoutedS1],
        a[RoutedW3], a[RoutedS3], a[ExpertIds], a[Counts], a[Tokens], a[RouteWeights],
        a[RoutedPayload], a[RoutedScales], RoutedWidth, RoutedWidth, RouteSlots);
    mk2_routed_up::run_routed_panels(packed, active);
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
// Fit all five shared-up K slices in L1 before the inputs arrive.
constexpr int SharedProjectionSlots = Width / NarrowProjectionK;
constexpr int SharedProjectionSlot = 96 * 1024;
static_assert(SharedProjectionSlots * SharedProjectionSlot <= 512 * 1024);

template <int Columns, bool LoadWeight, bool LoadActivation>
__aicore__ inline void shared_initial_panel(__gm__ F* x, __gm__ S* xs, __gm__ F* w, __gm__ S* ws,
                                            int col, int slot)
{
    static_assert(LoadWeight != LoadActivation);
    constexpr int KT = NarrowProjectionK;
    constexpr int GroupsK = KT / Group;
    const int offset = slot * KT, group = offset / Group;
    ProjectionStage<Columns, KT, 0, SharedProjectionSlot> stage;
    stage.bind(slot);
    if constexpr (LoadActivation) {
        using A = GM<F, M, KT>;
        using AS = GM<S, M, GroupsK, Layout::MX_A_ZZ>;
        A ag(x + offset, {M, KT}, {M, Width});
        AS as(xs + group * M, {M, GroupsK}, {M, Width / Group});
        TLOAD(stage.activation, ag);
        TLOAD(stage.activation_scale, as);
    }
    if constexpr (LoadWeight) {
        using B = GM<F, KT, Columns, Layout::NZ>;
        using BS = GM<S, GroupsK, Columns, Layout::MX_B_NN>;
        B bg(w + col * Width + offset * 32, {KT, Columns}, {Width, SharedWidth});
        BS bs(ws + col * (Width / Group) + group * 16, {GroupsK, Columns}, {Width / Group, SharedWidth});
        TLOAD<TLoadL2Hint::NotAllocKeep>(stage.weight, bg);
        TLOAD(stage.weight_scale, bs);
    }
    if constexpr (LoadActivation) set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
}

template <int Columns>
__aicore__ inline void run_shared_staged(Lane& lane, int col, __gm__ F* w, __gm__ S* ws, __gm__ bfloat16_t* out)
{
    constexpr int KT = NarrowProjectionK;
    static_assert(Width == 5 * KT);
    auto* x = data<F>(lane.args, InputPayload);
    auto* xs = data<S>(lane.args, InputScales);
    ProjectionStage<Columns, KT, 0, SharedProjectionSlot> stage;
    Acc<Columns> acc;
    TASSIGN(acc, 0);
    MxCubePipeline cube;
    cube.start();
    for (int i = 0; i < SharedProjectionSlots; ++i)
        shared_initial_panel<Columns, false, true>(x, xs, w, ws, col, i);
    for (int slot = 0; slot < SharedProjectionSlots; ++slot)
        stage.compute(acc, cube, slot);
    cube.drain();
    store_acc(acc, out, SharedWidth);
}

enum class GateOperandState { LoadAll, PrefetchWeights, WeightsStaged };

template <GateOperandState Operands = GateOperandState::LoadAll, int Panels = 4>
__aicore__ void gate_and_shared_up(Lane& lane)
{
    auto* a = lane.args;
    const int block = lane.block;
    constexpr int GateCubes = 4 * Panels;
    if (block < GateCubes) {
        constexpr int Columns = Experts / Panels;
        const int split = block / Panels;
        const int col = block % Panels * Columns;
        auto* weight = data<bfloat16_t>(a, RouterWeight) + col * Width;
        const int begin = split * (Width / 4);
        if constexpr (Operands == GateOperandState::PrefetchWeights) {
            for (int slot = 0; slot < gate_parallel::Stages; ++slot)
                gate_parallel::prefetch<Columns, true, false>(nullptr, weight, begin + slot * gate_parallel::TileK, slot);
        } else {
            gate_parallel::score_panel<Columns, Panels, Operands == GateOperandState::WeightsStaged>(data<bfloat16_t>(a, Normalized), weight,
                data<float>(a, GateParts) + split * M * Experts + col, begin);
        }
    } else {
        constexpr bool Rebalanced = Panels == 3;
        constexpr int SharedPanels = (Clusters - GateCubes) / 2;
        const bool up = block >= GateCubes + SharedPanels;
        const int panel = (block - GateCubes) % SharedPanels;
        const bool wide = !Rebalanced && panel < 2;
        const int col = Rebalanced ? panel * 32 : wide ? panel * 64 : 128 + (panel - 2) * 32;
        auto* weight = data<F>(a, up ? SharedW3 : SharedW1);
        auto* scale = data<S>(a, up ? SharedS3 : SharedS1);
        auto* output = data<bfloat16_t>(a, up ? SharedUp : SharedGate) + col;
        if constexpr (Operands == GateOperandState::PrefetchWeights) {
            for (int slot = 0; slot < SharedProjectionSlots; ++slot) {
                if (wide) shared_initial_panel<64, true, false>(nullptr, nullptr, weight, scale, col, slot);
                else shared_initial_panel<32, true, false>(nullptr, nullptr, weight, scale, col, slot);
            }
            return;
        }
        if constexpr (Operands == GateOperandState::WeightsStaged) {
            if (wide) run_shared_staged<64>(lane, col, weight, scale, output);
            else run_shared_staged<32>(lane, col, weight, scale, output);
            return;
        }
        if (wide)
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
            a[InputPayload], a[InputScales], Rows, 1, __builtin_bit_cast(uint32_t, 1.0e-20f)));
    } else {
        stage_shared_weights(lane);
    }
#endif
    lane.join(1);
}

__aicore__ void run_mk2(Lane& lane, int role, const Mk2Args* launch = nullptr)
{
    auto* a = lane.args;
    lane.stamps[0] = dsv41_mode_a_profile_tick();
    if (launch == nullptr || !launch->prenorm_ready) {
        normalize_mk2(lane, role);
    } else {
        if (launch->normalized != 0) {
            lane.args[Normalized] = launch->normalized;
            lane.args[InputPayload] = launch->input_payload;
            lane.args[InputScales] = launch->input_scales;
        }
        lane.stamps[1] = dsv41_mode_a_profile_tick();
    }

#ifdef __DAV_CUBE__
    if (launch && launch->prenorm_ready && launch->wait_for_prenorm) {
        gate_and_shared_up<GateOperandState::PrefetchWeights>(lane);
        dsv41::mesh_publication::acquire_rms();
        lane.stamps[1] = dsv41_mode_a_profile_tick();
        gate_and_shared_up<GateOperandState::WeightsStaged>(lane);
    } else {
        gate_and_shared_up(lane);
    }
#endif
    lane.join(2);

    route_rows(lane, role);
    lane.join(3);
    const int active = route_count(lane);
    if (active == 0) {
        shared_only(lane, role);
        lane.complete();
        return;
    }

#if defined(__DAV_VEC__)
    NzLut lut;
    TASSIGN(lut, NzLutUb);
    init_nz_lut<true>(lut.data());
#endif
    const bool split_w13 = launch && launch->split_k_w13 && dsv41::mk2::splitk::run(lane);
    if (!split_w13) routed_up(lane, active);
#ifdef __DAV_CUBE__
    if (!shared_down_on_idle(lane, active) && lane.block < SharedDownTiles) {
        mk2_shared_down::mk2_shared_w2_entry(lane.packet(a[SharedPayload], a[SharedScales], a[SharedW2],
            a[SharedS2], a[SharedOutput], Width));
    }
#endif
    lane.join(4);

    routed_down(lane, launch ? launch->w2_layout : W2PanelLayout::Band640);
    lane.complete();
}
}  // namespace

#undef get_block_idx
#undef get_block_num

namespace dsv41::mk2 {

// All 32 MIX triplets call this entry in the same layer order. The caller
// owns 30 descriptor slots followed by generation and rank scalars.
__aicore__ inline void run_resident_mk2(__gm__ int64_t* arguments, int block, int role)
{
    Lane lane(arguments, block, role);
    run_mk2(lane, role);
}

// With prenorm_ready, the caller provides the normalized BF16, MXFP8 and
// scale views. Use wait_for_prenorm if the vector lanes publish those stores
// through mesh_publication; otherwise fence the input before entering MK2.
__aicore__ inline void run_resident_mk2(const Mk2Args& launch, int block, int role)
{
    Lane lane(launch.descriptors, block, role, launch.packets_ready);
    run_mk2(lane, role, &launch);
}

}  // namespace dsv41::mk2
