// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "resident_native_device.hpp"
#ifdef DSPARK_RESIDENT_UB_MESH
#include "resident_native_mesh_ub.hpp"
#endif
#ifdef DSPARK_RESIDENT_COMPACT_MERGE
#include "resident_native_generated_merge.hpp"
#endif

namespace resident {

#ifdef __DAV_CUBE__
namespace index_score {
extern "C" __aicore__ void resident_index_score(__gm__ int64_t *args);
}
#endif

struct Lookahead {
    uint64_t lookup = 0;
    uint64_t quant = 0;
    uint64_t project = 0;
    uint32_t bank = 0;
    uint64_t *lookup_ticks = nullptr;
    uint64_t *projection_ticks = nullptr;
    uint64_t upload_flag = 0;
    uint64_t upload_fault = 0;
    uint32_t upload_ticket = 0;
    uint64_t owned_value_slot = 0;

    __aicore__ inline void prepare() const
    {
#ifdef __DAV_VEC__
        if (!quant) return;
        const auto started = get_sys_cnt();
        auto *quant_args = reinterpret_cast<__gm__ int64_t *>(quant);
        if (lookup) {
            engram_lookup::run(reinterpret_cast<__gm__ int64_t *>(lookup), quant_args, bank);
        } else {
            dsv41::aux::engram_quant_parallel::resident_engram_quant_parallel(quant_args);
        }
        if (lookup_ticks) *lookup_ticks += get_sys_cnt() - started;
#endif
    }

    __aicore__ inline void project_input() const
    {
#ifdef __DAV_CUBE__
        const auto started = get_sys_cnt();
        if (upload_flag) {
            auto *notice = reinterpret_cast<__gm__ uint32_t *>(upload_flag);
            const auto deadline = started + 100000000ULL;
            while (true) {
                dcci(notice, SINGLE_CACHE_LINE);
                if (*reinterpret_cast<__gm__ volatile uint32_t *>(notice) == upload_ticket) break;
                if (get_sys_cnt() >= deadline) {
                    auto *fault = reinterpret_cast<__gm__ uint32_t *>(upload_fault) + get_block_idx();
                    __builtin_cce_st_dev(0xe624u, fault, 0);
                    break;
                }
            }
            dsb(DSB_DDR);
            PtoSetWaitFlag<PIPE_S, PIPE_MTE2>();
        }
        auto* args = reinterpret_cast<__gm__ int64_t *>(project);
        if (owned_value_slot) {
            auto* value = reinterpret_cast<__gm__ bfloat16_t *>(owned_value_slot);
            dsv41::aux::engram_project::project_with_value_slot(args, value);
        } else {
            dsv41::aux::engram_project::project_wt12(args);
        }
        if (projection_ticks) *projection_ticks += get_sys_cnt() - started;
#endif
    }
};

#ifdef __DAV_CUBE__
__aicore__ inline void prime_attention(uint64_t packet, int block)
{
    if (!packet) return;
    const auto *in = reinterpret_cast<__gm__ const int64_t *>(packet);
    const int64_t projection[] = {in[5], in[6], in[7], in[8], in[9], in[10],
        in[11], in[12], in[13], in[3], in[14], in[15], in[16], in[17], in[18], in[19]};
    mk1::qa_packed<true>({projection, block, 32}, block);
}
#endif

// The preceding Mesh has retired the normalized activation and primed Q-A/KV
// weights. Continue with the resident MK1 stages using those same L1 slots.
__aicore__ inline void prefetched_front(const int64_t *in, int block, bool published, bool store_bf16)
{
#ifdef __DAV_CUBE__
    const int64_t projection[] = {in[5], in[6], in[7], in[8], in[9], in[10],
        in[11], in[12], in[13], in[3], in[14], in[15], in[16], in[17], in[18], in[19]};
    const mk1::StageArgs args{projection, block, 32};
#ifdef DSPARK_RESIDENT_UB_MESH
    if (published) dsv41::mesh_publication::acquire_rms();
#endif
    mk1::qa_packed(args, block);
#else
    const int lane = get_subblockid();
    if (lane == 0) {
        const int64_t norm[] = {in[11], in[13], in[3], in[14], in[15], in[16], mk1::Rows, mk1::Eps};
        mk1_stage_qnorm::stage_gain({norm, block, 32});
    }
    if (lane == 1 && block < 2) {
        const mk1::StageArgs tiles{in, block, 32};
        mk1_stage_qnorm::pad_rows(mk1::data<bfloat16_t>(tiles, 14), mk1::data<dsv41::F>(tiles, 15),
                                  mk1::data<uint8_t>(tiles, 16), mk1::Rows, block, store_bf16);
        pipe_barrier(PIPE_MTE3);
    }
#endif
    join();
#ifdef __DAV_CUBE__
    mk1::qb_preload(args, block);
    wait_intra_block(PIPE_S, mk1::QNormReady);
    pto::SYNCALL<pto::SyncCoreType::AICOnly>();
    mk1::qb_compute(args, block);
    if (block % 4 == 3) set_intra_block(PIPE_S, mk1::LocalRopeReady);
#else
    if (lane == 0) {
        const int64_t norm[] = {in[11], in[13], in[3], in[14], in[15], in[16], mk1::Rows, mk1::Eps};
        mk1_stage_qnorm::run({norm, block, 32}, true, store_bf16);
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
        dsb(DSB_DDR);
        set_intra_block(PIPE_S, mk1::QNormReady);
        if (block % 4 == 3) mk1::qb_rotate_tail({in, block, 32});
    } else if (block < mk1::Rows) {
        const int64_t publish[] = {in[12], in[20], in[21], in[22], in[23], in[24], mk1::Rows};
        mk1_stage_publish::run({publish, block, mk1::Rows});
    }
#endif
}

struct WindowDuringSource {
    mk1::StageArgs args;
    int block, rows;
    uint64_t score = 0;

    __aicore__ inline void before_publish() const
    {
        // Index-key projection uses eight Cubes and no AIVs.
        constexpr int IndexKeyCubes = 8;
        constexpr int Groups = mk1_stage_attend::GroupsPerToken;
        const int item = block - IndexKeyCubes;
        if (item < 0 || item >= rows * Groups) return;
#ifdef __DAV_VEC__
        if (get_subblockid() != 0) return;
#endif
        mk1_stage_attend::group_job<0>(args, item / Groups, item % Groups, 0);
    }

    __aicore__ inline void score_index() const
    {
#if defined(__DAV_CUBE__) && defined(DSPARK_RESIDENT_SOURCE_SCORE)
        if (block >= 30) {
            dsv41::aux::source_projection::score_panel(reinterpret_cast<__gm__ int64_t*>(score), block - 30);
        }
#endif
    }

    __aicore__ inline void operator()(bool exchange, bool coarse) const
    {
        constexpr int Groups = mk1_stage_attend::GroupsPerToken;
        constexpr int EarlyPanels = 24;
        const int first = exchange ? (coarse ? 22 : 8) : rows;
        if (block < first) return;
#ifdef __DAV_VEC__
        if (get_subblockid() != 0) return;
#endif
        if (exchange) {
            const int item = EarlyPanels + block - first;
            if (item < rows * Groups)
                mk1_stage_attend::group_job<0>(args, item / Groups, item % Groups, 0);
        } else if (block - first < EarlyPanels) {
            const int item = block - first;
            if (item < rows * Groups)
                mk1_stage_attend::group_job<0>(args, item / Groups, item % Groups, 0);
        }
    }

};

struct NoSourceBridge {
    __aicore__ inline bool operator()(const WindowDuringSource &) const { return false; }
};

__aicore__ inline bool source_qnorm(const NoSourceBridge&) { return false; }

template <typename Bridge>
__aicore__ inline bool source_qnorm(const Bridge& bridge) { return bridge.layer.source != 0; }

struct ResidentMerge {
    static constexpr bool JoinOaProducers = true;

    const HcMergeHook &hc;
    int sparse_parts;
#ifdef DSPARK_RESIDENT_MERGE_ROW_HEAD
    uint64_t scale_rows = 0;
#endif
    __aicore__ inline void operator()(int block, int role) const { hc(block, role); }
    __aicore__ inline void merge(mk1::StageArgs args) const
    {
#ifdef DSPARK_RESIDENT_COMPACT_MERGE
#if defined(__DAV_VEC__) && defined(DSPARK_RESIDENT_MERGE_ROW_HEAD)
        if (scale_rows) {
            mk1_stage_merge::run_row_heads(args, sparse_parts, reinterpret_cast<__gm__ uint8_t*>(scale_rows));
            return;
        }
#endif
        mk1_stage_merge::run_limited(args, sparse_parts);
#else
        mk1_stage_merge::run(args);
#endif
    }
};

__aicore__ inline void bounded_attention(mk1::StageArgs args, int block, int rows, int parts, bool only_sparse)
{
    constexpr int Groups = mk1_stage_attend::GroupsPerToken;
    constexpr int MaxSparse = 16;
    constexpr int Heads = mk1_stage_attend::PartialHeads;
    const int row = block / Groups;
    const bool use_spares = parts == MaxSparse && rows == 6;
    if (row >= rows) {
        if (use_spares) mk1_stage_attend::last_sparse_partitions(args, (block - rows * Groups) * 3);
        return;
    }
    const int group = block % Groups;
    const int local_parts = parts - use_spares;
    const int jobs = 1 + (local_parts + Groups - 1 - group) / Groups;
#ifdef __DAV_CUBE__
    const int first_job = only_sparse ? 1 : 0;
    for (int job = first_job; job < jobs; ++job) {
        const bool wait_prev = (job - 2 >= first_job);
        const bool set_next = (job + 2 < jobs);
        if (job == 1 && only_sparse)
            mk1_stage_attend::partition<true, 1>(args, row, group, true, 0, false, wait_prev, set_next, true);
        else if (job % 2 == 0)
            mk1_stage_attend::group_job<0>(args, row, group, job, wait_prev, set_next, true);
        else
            mk1_stage_attend::group_job<1>(args, row, group, job, wait_prev, set_next, true);
    }
    if (first_job < jobs) {
        set_flag(PIPE_FIX, PIPE_S, EVENT_ID1);
        wait_flag(PIPE_FIX, PIPE_S, EVENT_ID1);
    }
#else
    const int lane = get_subblockid();
    if (lane == 0) {
        if (!only_sparse && jobs >= 3) {
            mk1_stage_attend::partition_pair<false, true, 0>(args, row, group, row, group + Groups);
            for (int job = 4; job < jobs; job += 2)
                mk1_stage_attend::group_job<0>(args, row, group, job);
        } else if (only_sparse && jobs >= 5) {
            mk1_stage_attend::partition_pair<true, true, 0>(args, row, group + Groups, row, group + 3 * Groups);
            for (int job = 6; job < jobs; job += 2)
                mk1_stage_attend::group_job<0>(args, row, group, job);
        } else {
            for (int job = only_sparse ? 2 : 0; job < jobs; job += 2)
                mk1_stage_attend::group_job<0>(args, row, group, job);
        }
    } else {
        if (jobs >= 4) {
            mk1_stage_attend::partition_pair<true, true, 1>(args, row, group, row, group + 2 * Groups);
            for (int job = 5; job < jobs; job += 2)
                mk1_stage_attend::group_job<1>(args, row, group, job);
        } else {
            for (int job = 1; job < jobs; job += 2)
                mk1_stage_attend::group_job<1>(args, row, group, job);
        }
    }
#ifndef DSPARK_RESIDENT_COMPACT_MERGE
    // The Merge ABI retains its committed 16-part stride. Give every
    // unvisited partition zero mass and let Merge mask its numerator.
    pipe_barrier(PIPE_ALL);
    auto *stats = mk1::data<float>(args, 10);
    using Zero = pto::Tile<pto::TileType::Vec, float, Heads, 16>;
    Zero pad;
    TASSIGN(pad, 0);
    TEXPANDS(pad, 0.0f);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
    for (int job = 1 + lane; group + (job - 1) * Groups < MaxSparse; job += 2) {
        const int part = group + (job - 1) * Groups;
        if (part < parts) continue;
        dsv41::GM<float, Heads, 16> dst(stats + (row * MaxSparse + part) * Heads * 16);
        TSTORE(dst, pad);
    }
    pipe_barrier(PIPE_ALL);
#endif
#endif
}

template <typename Bridge>
__aicore__ inline void resident_attention(uint64_t packet, int block, int rows, bool prenorm, int sparse_ratio,
                                          const HcMergeHook &hc, const Bridge &bridge, bool primed, __gm__ bfloat16_t *wire)
{
    auto *source = reinterpret_cast<__gm__ const int64_t *>(packet);
    int64_t in[mk1_abi::FullDescriptorCount];
    for (int i = 0; i < mk1_abi::FullDescriptorCount; ++i) in[i] = source[i];
    if (prenorm) {
        prefetched_front(in, block, true, source_qnorm(bridge));
    } else if (primed) {
        mk1::prepare_front_input(in, block);
#ifdef DSPARK_RESIDENT_UB_MESH
#ifdef __DAV_VEC__
        dsv41::mesh_publication::publish_rms();
#endif
#else
        join();
#endif
        prefetched_front(in, block, true, source_qnorm(bridge));
    } else {
        mk1::front(in, block, false, false);
    }
    join();
    auto *window = reinterpret_cast<__gm__ Tensor *>(in[24]);
    auto *compressed = reinterpret_cast<__gm__ Tensor *>(in[43]);
    dcci(window, SINGLE_CACHE_LINE);
    dcci(compressed, SINGLE_CACHE_LINE);
    const int64_t attention[] = {in[19], in[24], in[40], in[41], in[42], in[43], in[44],
        in[26], in[27], in[28], in[29], in[21], in[22], rows, 8, 16,
        window->shapes[window->ndims - 2], compressed->shapes[compressed->ndims - 2]};
    const int64_t back[] = {in[26], in[27], in[28], in[29], in[30], in[21], in[22], in[3],
        in[31], in[32], in[33], in[34], in[35], in[36], in[37], in[38], in[39]};
    int parts = 0;
    if (sparse_ratio > 0) {
        auto *binding = reinterpret_cast<__gm__ const Tensor *>(in[42]);
        const auto *positions = reinterpret_cast<__gm__ int32_t *>(binding->buffer.addr) + binding->start_offset;
        dcci(positions, SINGLE_CACHE_LINE);
        const int visible = positions[0] + rows;
        const int count = (visible + sparse_ratio * 32 - 1) / (sparse_ratio * 32);
        parts = count < 16 ? count : 16;
    }
    const bool staged_weights = block >= rows * mk1_stage_attend::GroupsPerToken;
    const bool only_sparse = bridge(WindowDuringSource{{attention, block, 32}, block, rows});
#ifdef __DAV_CUBE__
    const bool spare_with_sparse_jobs = staged_weights && parts == 16 && rows == 6;
    static_assert(QueryBase + 3 * Heads * Dim * sizeof(B) <= dsv41::ProjectionSlot);
    if (spare_with_sparse_jobs) mk1::ob_weights<1>(back, block);
#endif
    if (sparse_ratio == 0) {
        const int row = block / mk1_stage_attend::GroupsPerToken;
#ifdef __DAV_VEC__
        if (get_subblockid() == 0)
#endif
        {
            if (row < rows) mk1_stage_attend::group_job<0>(
                {attention, block, 32}, row, block % mk1_stage_attend::GroupsPerToken, 0);
        }
    } else {
        bounded_attention({attention, block, 32}, block, rows, parts, only_sparse);
    }
#ifdef __DAV_CUBE__
    if (spare_with_sparse_jobs) mk1::ob_weights<0, 1>(back, block);
    else if (staged_weights) mk1::preload_output_weights(back, block);
#endif
    join();
    const ResidentMerge merge{hc, parts
#if defined(__DAV_VEC__) && defined(DSPARK_RESIDENT_MERGE_ROW_HEAD)
        , static_cast<uint64_t>(source[mk1_abi::FullDescriptorCount])
#endif
    };
    mk1::back(back, block, mk1_stage_attend::PartialHeads, staged_weights, merge, rows, wire);
}

} // namespace resident

namespace dsv41::mk2 {

struct ResidentMoeStages {
    uint64_t bound;
    uint64_t route;
    uint64_t activate;
    uint64_t routed_down;
    uint64_t split_w13;
    uint64_t replica_factor;
};

__aicore__ inline __gm__ int64_t *stage_args(uint64_t address)
{
    return reinterpret_cast<__gm__ int64_t *>(address);
}

#ifdef __DAV_CUBE__
template <int RoutedExperts, GateOperandState Operands>
__aicore__ inline void gate_and_shared(Lane &lane)
{
    if constexpr (RoutedExperts == Experts) {
        gate_and_shared_up<Operands, 3>(lane);
    } else if (lane.block >= 16) {
        gate_and_shared_up<Operands>(lane);
    } else {
        constexpr int Panels = 4;
        constexpr int Columns = RoutedExperts / Panels;
        const int split = lane.block / Panels;
        const int col = lane.block % Panels * Columns;
        const int begin = split * (Width / 4);
        auto *args = lane.args;
        auto *weight = data<bfloat16_t>(args, RouterWeight) + col * Width;
        if constexpr (Operands == GateOperandState::PrefetchWeights) {
            for (int slot = 0; slot < gate_parallel::Stages; ++slot) {
                gate_parallel::prefetch<Columns, true, false>(nullptr, weight,
                    begin + slot * gate_parallel::TileK, slot);
            }
        } else {
            gate_parallel::score_panel<Columns, Panels, Operands == GateOperandState::WeightsStaged>(
                data<bfloat16_t>(args, Normalized), weight,
                data<float>(args, GateParts) + split * M * RoutedExperts + col, begin);
        }
    }
}
#endif

constexpr int RouteStageReady = 5;
static_assert(SharedDownTiles <= Router);

__aicore__ inline void join_route_stage(int block, int role, bool overlap_shared_down)
{
    const bool signal_here = overlap_shared_down
        ? block == Router : block == Router || (block >= Rows && block < Rows + SharedWidth / KTile);
#ifdef __DAV_CUBE__
    if (signal_here) wait_intra_block(PIPE_S, RouteStageReady);
    pto::SYNCALL<pto::SyncCoreType::AICOnly>();
    set_intra_block(PIPE_S, RouteStageReady);
    set_intra_block(PIPE_S, RouteStageReady + LaneEventOffset);
#else
    if (!overlap_shared_down && role == 1 && signal_here) {
        pipe_barrier(PIPE_ALL);
        dsb(DSB_DDR);
        set_intra_block(PIPE_S, RouteStageReady);
    }
    wait_intra_block(PIPE_S, RouteStageReady);
#endif
}

__aicore__ inline void route_resident_rows(Lane &lane, int role, const __gm__ ResidentMoeStages &stage,
                                           bool full, int replica_factor)
{
    if (full && replica_factor <= 1) {
        route_rows(lane, role);
        return;
    }
    if (full && replica_factor == 2) {
#ifdef __DAV_VEC__
        if (role == 1 && lane.block < Rows) {
            pick_route_row<false>(lane);
        } else if (role == 1 && lane.block < Rows + SharedWidth / KTile) {
            mk2_shared_activation::mk2_shared_activate_entry(stage_args(stage.activate));
            pipe_barrier(PIPE_ALL);
            dsb(DSB_DDR);
        }
        // Publish all route rows and all shared activation panels to their readers.
        pto::SYNCALL<pto::SyncCoreType::AIVOnly>();
        if (role == 1 && lane.block < SharedDownTiles) {
            set_intra_block(PIPE_S, RouteStageReady);
        } else if (role == 1 && lane.block == Router) {
            mk2_route::group_replicated_rows(stage_args(stage.route), replica_factor);
            pipe_barrier(PIPE_ALL);
            dsb(DSB_DDR);
            set_intra_block(PIPE_S, RouteStageReady);
        }
#endif
        return;
    }
#ifdef __DAV_CUBE__
    if (full) {
        if (lane.block < Rows) wait_intra_block(PIPE_S, RowPicked);
        pto::SYNCALL<pto::SyncCoreType::AICOnly>();
        if (lane.block == Router) set_intra_block(PIPE_S, GroupReady);
    }
#elif defined(__DAV_VEC__)
    if (role != 1) return;
    if (full && lane.block < Rows) {
        pick_route_row(lane);
    } else if (lane.block >= Rows && lane.block < Rows + SharedWidth / KTile) {
        mk2_shared_activation::mk2_shared_activate_entry(stage_args(stage.activate));
    } else if (lane.block == Router) {
        auto *args = stage_args(stage.route);
        if (full) {
            wait_intra_block(PIPE_S, GroupReady);
            mk2_route::group_replicated_rows(args, replica_factor);
        } else if (replica_factor > 1) {
            mk2_route::select_and_group<true>(args, replica_factor);
        } else {
            mk2_route::mk2_route_entry(args);
        }
    }
#endif
}

// Caller-owned packets preserve the draft geometry and the live HC schedule.
template <int RoutedExperts, int MeshRows>
__aicore__ __attribute__((noinline)) void resident_moe(uint64_t packet, int block, int role, bool wait_for_prenorm,
                                    const resident::HcMergeHook &hc, const resident::Lookahead &ahead,
                                    uint64_t mesh_post)
{
    auto &stage = *reinterpret_cast<__gm__ const ResidentMoeStages *>(packet);
    Mk2Args launch{stage_args(stage.bound)};
    launch.prenorm_ready = true;
    launch.packets_ready = true;
    launch.split_k_w13 = stage.split_w13 != 0;
    launch.wait_for_prenorm = wait_for_prenorm;
    Lane lane(launch.descriptors, block, role, launch.packets_ready);
    auto *args = lane.args;
#ifdef __DAV_CUBE__
    if (launch.wait_for_prenorm) {
        gate_and_shared<RoutedExperts, GateOperandState::PrefetchWeights>(lane);
        dsv41::mesh_publication::acquire_rms();
        gate_and_shared<RoutedExperts, GateOperandState::WeightsStaged>(lane);
    } else {
        gate_and_shared<RoutedExperts, GateOperandState::LoadAll>(lane);
    }
#endif
#ifdef __DAV_VEC__
    NzLut lut;
    TASSIGN(lut, NzLutUb);
    init_nz_lut<true>(lut.data());
#endif
    const bool defer_main_quant = RoutedExperts == Experts && ahead.quant && !ahead.lookup;
    if (!defer_main_quant) ahead.prepare();
    resident::join();
    const int replica_factor = stage.replica_factor;
    const bool replicated = replica_factor > 1;
    // Stock EP8 has a short grouping phase, so start HC before the row handoff.
    if (!replicated) hc(block, role);
    bool full = false;
    if constexpr (RoutedExperts == Experts) {
        auto *active = data<int32_t>(args, Active);
        dcci(active, SINGLE_CACHE_LINE);
        full = *active == Rows;
    }
    const bool overlap_shared_down = full && replica_factor == 2;
    route_resident_rows(lane, role, stage, full, replica_factor);
    // The replicated router can assign experts while the HC lanes publish coefficients.
    if (replicated) hc(block, role);
#ifdef __DAV_CUBE__
    if (overlap_shared_down && block < SharedDownTiles) {
        wait_intra_block(PIPE_S, RouteStageReady);
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        mk2_shared_down::mk2_shared_w2_entry(lane.packet(
            args[SharedPayload], args[SharedScales], args[SharedW2], args[SharedS2], args[SharedOutput], Width));
        dsb(DSB_DDR);
    }
#endif
    // All rep2 route credits have been published before main quantization starts.
    if (defer_main_quant) ahead.prepare();
    if (replicated && full) join_route_stage(block, role, overlap_shared_down);
    else resident::join();
    const int active = route_count(lane);
    if (full && active == 0) {
        __gm__ bfloat16_t *wire = nullptr;
#ifdef __DAV_VEC__
        if constexpr (resident::MeshSelfSlot) {
            if (role == 1) wire = resident::mesh_wire<MeshRows>(mesh_post);
        }
#endif
        if (defer_main_quant) resident::join();
        shared_only(lane, role, wire);
        return;
    }
    const bool split = launch.split_k_w13 && splitk::run(lane);
    if (!split) routed_up(lane, active);
    bool w2_primed = false;
#ifdef __DAV_VEC__
    // The narrower E=4 W13 triplets can load W2 while the others finish W13.
    if (!split) w2_primed = prime_w2_weights(stage_args(stage.routed_down), block);
#endif
#ifdef __DAV_CUBE__
    if (!overlap_shared_down && !shared_down_on_idle(lane, active, !split) && block < SharedDownTiles)
        mk2_shared_down::mk2_shared_w2_entry(lane.packet(
            args[SharedPayload], args[SharedScales], args[SharedW2], args[SharedS2], args[SharedOutput], Width));
#endif
    resident::join();
    __gm__ bfloat16_t *wire = nullptr;
#ifdef __DAV_VEC__
    wire = resident::mesh_wire<MeshRows>(mesh_post);
#endif
    w2_continuous_entry<true, true>(stage_args(stage.routed_down), true, w2_primed, !split, wire);
}

} // namespace dsv41::mk2

namespace resident {

__aicore__ inline void release_wire()
{
    constexpr int WireReady = 10;
#ifdef __DAV_CUBE__
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    pto::SYNCALL<pto::SyncCoreType::AICOnly>();
    set_intra_block(PIPE_S, WireReady);
    set_intra_block(PIPE_S, WireReady + 16);
#else
    wait_intra_block(PIPE_S, WireReady);
#endif
}

__aicore__ inline void release_wire_aiv()
{
#ifdef __DAV_VEC__
    pto::SYNCALL<pto::SyncCoreType::AIVOnly>();
#endif
}

struct TargetPhaseTimes {
    uint64_t mk1 = 0;
    uint64_t mesh0 = 0;
    uint64_t mk2 = 0;
    uint64_t mesh1 = 0;
};

template <int Rows, int Experts, typename Bridge>
__aicore__ inline uint64_t resident_layer(const __gm__ ResidentLayerPacket &layer, int block, int role,
                                      uint64_t notice, uint32_t epoch, uint64_t squares,
                                      const Bridge &bridge, int sparse_ratio, uint64_t tap = 0, uint64_t next = 0,
                                      const Lookahead &ahead = {}, bool primed = false,
                                      TargetPhaseTimes *timing = nullptr)
{
    const auto &base = layer.base;
    constexpr int MeshRows = MeshDraftPacket ? Rows : 6;
    constexpr int PostRows = MeshSelfSlot ? Rows : MeshRows;
    const auto begin = timing ? get_sys_cnt() : 0;
    const bool prepared = base.prepare_input == 0;
    if (!prepared) {
#ifdef __DAV_VEC__
        if (role == 1 && block < Rows) {
            resident_prepare::run(reinterpret_cast<__gm__ const uint64_t *>(base.prepare_input), block);
        }
#endif
        join();
        hc_fresh_squares(base.attention_hc, block, role);
    }
    __gm__ bfloat16_t *attention_wire = nullptr;
#ifdef __DAV_CUBE__
    attention_wire = mesh_wire<MeshRows>(base.attention_post);
#endif
    resident_attention(base.mk1, block, Rows, prepared, sparse_ratio,
        HcMergeHook{base.attention_hc, notice, epoch, prepared}, bridge, primed, attention_wire);
    release_wire();
    const auto mesh0_begin = timing ? get_sys_cnt() : 0;

#if defined(DSPARK_RESIDENT_UB_MESH) && defined(DSPARK_RESIDENT_MK2_PUBLISH)
    constexpr bool publish_mk2_input = true;
#else
    constexpr bool publish_mk2_input = false;
#endif
#ifdef DSPARK_RESIDENT_UB_MESH
    constexpr auto mesh0_publish = publish_mk2_input ? MeshPublish::BeforeResidual : MeshPublish::Join;
    mesh_resident<MeshRows, PostRows>(base.attention_send, base.attention_post, layer.attention_norm,
                  block, role, notice, epoch, squares, 0, mesh0_publish);
#else
    mesh(base.attention_send, base.attention_post, block, role, notice, epoch, squares);
    emit_prenorm(layer.attention_norm, block, role);
#endif
    const auto mk2_begin = timing ? get_sys_cnt() : 0;
    dsv41::mk2::resident_moe<Experts, MeshRows>(base.mk2, block, role, publish_mk2_input,
        HcMergeHook{base.ffn_hc, notice, epoch + 1, true}, ahead, base.moe_post);
    release_wire_aiv();
    const auto mesh1_begin = timing ? get_sys_cnt() : 0;

#ifdef __DAV_CUBE__
    if (ahead.project) ahead.project_input();
#if !defined(DSPARK_RESIDENT_UB_MESH) || !defined(DSPARK_RESIDENT_LATE_WEIGHT)
    else prime_attention(next, block);
#endif
#endif
#ifdef DSPARK_RESIDENT_UB_MESH
#ifdef DSPARK_RESIDENT_OMIT_UNUSED_RMS
    const uint64_t norm_next = layer.next_norm;
#else
    const uint64_t norm_next = layer.next_norm ? layer.next_norm : layer.attention_norm;
#endif
    const auto mesh1_publish = layer.next_norm ? MeshPublish::BeforeResidual : MeshPublish::Join;
    const auto tap_ticks = mesh_resident<MeshRows, PostRows>(base.moe_send, base.moe_post, norm_next,
                         block, role, notice, epoch + 1, layer.next_norm ? squares : 0, tap, mesh1_publish, next);
#else
    const auto tap_ticks = mesh(base.moe_send, base.moe_post, block, role, notice, epoch + 1,
                                layer.next_norm ? squares : 0, tap);
    emit_prenorm(layer.next_norm, block, role);
#endif
    if (timing) {
        timing->mk1 += mesh0_begin - begin;
        timing->mesh0 += mk2_begin - mesh0_begin;
        timing->mk2 += mesh1_begin - mk2_begin;
        timing->mesh1 += get_sys_cnt() - mesh1_begin;
    }
    return tap_ticks;
}

} // namespace resident
