#include "mode_a_profile_clock.hpp"
// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "runtime/target_dispatch.hpp"

#include "resident_native_device.hpp"
#include "resident_native_mesh_ub.hpp"
#include "resident_native_generated_merge.hpp"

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
        const auto started = dsv41_mode_a_profile_tick();
        auto *quant_args = reinterpret_cast<__gm__ int64_t *>(quant);
        if (lookup) {
            engram_lookup::run(reinterpret_cast<__gm__ int64_t *>(lookup), quant_args, bank);
        } else {
            dsv41::aux::engram_quant_parallel::resident_engram_quant_parallel(quant_args);
        }
        if (lookup_ticks) *lookup_ticks += dsv41_mode_a_profile_tick() - started;
#endif
    }

    __aicore__ inline void project_input() const
    {
#ifdef __DAV_CUBE__
        const auto started = dsv41_mode_a_profile_tick();
        if (upload_flag) {
            auto *notice = reinterpret_cast<__gm__ uint32_t *>(upload_flag);
            const auto deadline = get_sys_cnt() + 100000000ULL;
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
        if (projection_ticks) *projection_ticks += dsv41_mode_a_profile_tick() - started;
#endif
    }
};

#ifdef __DAV_CUBE__
template <bool PackedRight, bool LocalQa = false>
__aicore__ inline void prime_attention_layout(uint64_t packet, int block)
{
    if (!packet) return;
    const auto *in = reinterpret_cast<__gm__ const int64_t *>(packet);
    const int64_t projection[] = {in[5], in[6], in[7], in[8], in[9], in[10],
        in[11], in[12], in[13], in[3], in[14], in[15], in[16], in[17], in[18], in[19]};
    const mk1::StageArgs args{projection, block, 32};
    mk1::qa_packed<true, false, PackedRight, false, LocalQa>(args, block);
    if constexpr (LocalQa) {
        constexpr int last = 2 * mk1::PackedSlot + mk1::PackedQaStage<64, 1024, true>::Scales + 32 * 64;
        static_assert(last <= mk1::EarlyQbHeadBase && mk1::EarlyQbHeadBase + mk1::QbWeightPitch <= 512 * 1024);
        mk1::QbStage<512, PackedRight> head;
        mk1::preload<true, true>(head, mk1::data<dsv41::F>(args, 13), mk1::data<dsv41::S>(args, 14),
                                 block * mk1::QbTile, 0, 0);
    }
}

__aicore__ inline void prime_attention(uint64_t packet, int block)
{
    prime_attention_layout<false>(packet, block);
}
#endif

// The preceding Mesh has retired the normalized activation and primed Q-A/KV
// weights. Continue with the resident MK1 stages using those same L1 slots.
template <bool PackedRight = false>
__aicore__ inline void prefetched_front(const int64_t *in, int block, bool published, bool store_bf16)
{
#ifdef __DAV_CUBE__
    const int64_t projection[] = {in[5], in[6], in[7], in[8], in[9], in[10],
        in[11], in[12], in[13], in[3], in[14], in[15], in[16], in[17], in[18], in[19]};
    const mk1::StageArgs args{projection, block, 32};
    if (published) dsv41::mesh_publication::acquire_rms();
    mk1::qa_packed<false, false, PackedRight>(args, block);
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
    mk1::qb_preload<PackedRight>(args, block);
    wait_intra_block(PIPE_S, mk1::QNormReady);
    pto::SYNCALL<pto::SyncCoreType::AICOnly>();
    mk1::qb_compute<PackedRight>(args, block);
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
    bool source_front = false;
    const WindowPreparation* history = nullptr;
    const int64_t* output_weights = nullptr;
    uint64_t deferred_hc = 0;
    dsv41_k7::runtime::TargetTrace* output_trace = nullptr;
    int output_layer = 0;
    __aicore__ inline bool stream_output() const
    {
        return output_weights != nullptr;
    }
#if DSV41_PROFILE_MODE == 1
    dsv41_k7::runtime::TargetTrace* trace = nullptr;
    uint16_t layer = 0;
#endif

    __aicore__ inline void run_window(int job) const
    {
#ifdef __DAV_VEC__
        if (get_subblockid() != 0) return;
#endif
#if DSV41_PROFILE_MODE == 1
        const auto begin = trace ? trace->begin() : 0;
#endif
        const bool prefetched = history && job == block;
        mk1_stage_attend::window_k7(args, job, prefetched, false, prefetched ? history : nullptr);
#if DSV41_PROFILE_MODE == 1
        if (trace) trace->end(begin, dsv41_k7::kStageMk1Attend, layer, 0x80 | job);
#endif
    }

    __aicore__ inline void before_index_retire() const
    {
        if (block >= ::resident::TargetRows) run_window(block);
    }

    __aicore__ inline void during_local_top() const
    {
        if (block >= 8) run_window(block);
    }

    __aicore__ inline void during_peer_merge() const
    {
        if (block >= 24) run_window(block - 24);
#if defined(__DAV_CUBE__)
        if (stream_output()) {
            // Last Window and index-panel MTE1/FIX users precede the O weights.
            if (deferred_hc)
                dsv41_k7::runtime::target_onehop_project(deferred_hc, output_layer, false, *output_trace);
#if DSV41_PROFILE_MODE == 1
            const auto start = output_trace->begin();
#endif
            PtoSetWaitFlag<PIPE_MTE1, PIPE_MTE2>();
            mk1::prefetch_rebound_output(output_weights, block);
#if DSV41_PROFILE_MODE == 1
            PtoSetWaitFlag<PIPE_MTE2, PIPE_S>();
            output_trace->end(start, dsv41_k7::kStageMk1Attend, output_layer, 0x7d);
#endif
        }
#endif
    }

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
#if defined(__DAV_CUBE__)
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
    uint64_t scale_rows = 0;
    bool fold_window_ends = false;
#if DSV41_PROFILE_MODE == 1
    dsv41_k7::runtime::TargetTrace* trace = nullptr;
    uint16_t layer = 0;
#endif

    uint64_t onehop = 0;
    bool project_in_front = false;
    uint32_t onehop_epoch = 0;
    uint16_t onehop_layer = 0;
    dsv41_k7::runtime::TargetTrace* onehop_trace = nullptr;

    __aicore__ void onehop_projection_ready(int block) const
    {
        if (onehop) dsv41_k7::runtime::target_onehop_projection_ready(onehop, onehop_epoch, block);
    }

    __aicore__ bool route_f_has_projection() const
    {
        return onehop != 0;
    }

    __aicore__ void route_f_coeff(int block) const
    {
        dsv41_k7::runtime::target_onehop_coeff(onehop, onehop_epoch, onehop_layer, false,
                                               block, 2, *onehop_trace, true);
    }

    __aicore__ inline uint64_t phase_begin() const
    {
#if DSV41_PROFILE_MODE == 1
        return trace ? trace->begin() : 0;
#else
        return 0;
#endif
    }

    __aicore__ inline void phase_end(uint64_t start, uint16_t phase) const
    {
#if DSV41_PROFILE_MODE == 1
        if (trace) trace->end(start, dsv41_k7::kStageMk1Back, layer, phase);
#endif
    }

    __aicore__ inline void operator()(int block, int role) const
    {
        hc(block, role);
        if (onehop) {
#ifdef __DAV_CUBE__
            if (!project_in_front)
                dsv41_k7::runtime::target_onehop_project(onehop, onehop_layer, false, *onehop_trace);
#elif defined(__DAV_VEC__)
            dsv41_k7::runtime::target_onehop_coeff(onehop, onehop_epoch, onehop_layer, false,
                                                   block, role, *onehop_trace);
#endif
        }
    }
    template <bool DirectScaleRows = false>
    __aicore__ inline void merge(mk1::StageArgs args) const
    {
#if defined(__DAV_VEC__)
        if (scale_rows) {
            if constexpr (DirectScaleRows) {
                if (project_in_front && sparse_parts == 16) {
                    mk1_stage_merge::run_replay_row_head<true>(args, reinterpret_cast<__gm__ uint8_t*>(scale_rows));
                    return;
                }
            }
            mk1_stage_merge::run_row_heads<DirectScaleRows>(args, sparse_parts, reinterpret_cast<__gm__ uint8_t*>(scale_rows),
                                           fold_window_ends);
            return;
        }
#endif
        mk1_stage_merge::run_limited(args, sparse_parts);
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
#endif
}

#if DSV41_PROFILE_MODE == 1
struct SparsePipelineProbe {
    dsv41_k7::runtime::TargetTrace* trace;
    uint16_t layer;
    __aicore__ uint64_t begin() const { return trace ? trace->begin() : 0; }
    __aicore__ void end(uint64_t start, uint16_t phase) const {
        if (trace) trace->end(start, dsv41_k7::kStageMk1Attend, layer, phase);
    }
};
#endif

struct MlaFrontProbe {
    dsv41_k7::runtime::TargetTrace& trace;
    uint16_t layer;
#if DSV41_PROFILE_MODE == 1
    __aicore__ uint64_t begin() const { return trace.begin(); }
    __aicore__ void end(uint64_t tick, uint16_t phase) const {
        trace.end(tick, dsv41_k7::kStageMlaFrontV7, layer, phase);
    }
#else
    __aicore__ uint64_t begin() const { return 0; }
    __aicore__ void end(uint64_t, uint16_t) const {}
#endif
};

template <typename Bridge>
struct MlaFrontOverlap {
    const Bridge& bridge;
    const int64_t* front;
    int block;
    int rows;
    WindowPreparation* history;
    MlaFrontProbe probe;

    __aicore__ void projection() const {
        bridge.hc_overlap.projection();
#if defined(__DAV_CUBE__)
        if (bridge.layer.source) {
            const auto start = probe.begin();
            dsv41::aux::source_front::preload(dsv41::aux::pointer<int64_t>(bridge.layer.source_query), block);
            probe.end(start, 0xa0);
        }
#endif
    }
    __aicore__ void sidecar() const { bridge.hc_overlap.sidecar(); }
    __aicore__ void coefficients() const { bridge.hc_overlap.coefficients(); }

    __aicore__ void source_after_qb() const {
        if (!bridge.layer.source) return;
        const auto& source = *dsv41::aux::pointer<const dsv41::aux::SourceArgs>(bridge.layer.source);
        using Phase = dsv41_k7::EnginePhasePoint;
        const auto start = probe.begin();
#ifdef __DAV_CUBE__
        bridge.trace.progress.mark(Phase::kSourceProjection, 1);
        dsv41::aux::source_front::project();
        bridge.trace.progress.mark(Phase::kSourceProjection, 2);
        probe.end(start, 0xa1);
        const auto prep = probe.begin();
        dsv41::aux::source_front::prepare<true>(source, bridge.layer.source_score, block);
        bridge.trace.progress.mark(Phase::kSourceProjection, 5);
        probe.end(prep, 0xa2);
#else
        if (get_subblockid() == 1) {
            bridge.trace.progress.mark(Phase::kSourceProjection, 3);
            dsv41::aux::source_front::pack(dsv41::aux::pointer<int64_t>(source.query), block);
            bridge.trace.progress.mark(Phase::kSourceProjection, 4);
            probe.end(start, 0xa3);
        } else if (source.reindex && block < source.rows) {
            dsv41::aux::source_scan::plan_long_scan(dsv41::aux::pointer<int64_t>(source.plan), block);
            probe.end(start, 0xa4);
        }
#endif
    }

    __aicore__ void window_history() const {
#ifdef __DAV_VEC__
        if (!history) return;
        const auto tick = probe.begin();
        auto* window = reinterpret_cast<__gm__ Tensor*>(front[24]);
        dcci(window, SINGLE_CACHE_LINE);
        // History needs only the Window cache and its visibility descriptors.
        const int64_t args[] = {0, front[24], front[40], front[41], front[42],
            0, 0, 0, 0, 0, 0, 0, 0, rows, 0, 0, window->shapes[window->ndims - 2]};
        auto* writes = mk1::data<int32_t>({front, block, mk1::Clusters}, 23);
        *history = mk1_stage_attend::window_history({args, block, mk1::Clusters}, block, writes);
        probe.end(tick, 0x97);
#endif
    }
};

// Keep the common front and the two mutually exclusive back schedules
// separate. All StageArgs remain lane-private. Source uses the same front
// but does not install the ordinary window history.
template<class Overlap>
__aicore__ __attribute__((noinline, section(".text.hot.t8_front"))) inline void
t8_front(const int64_t* in, int block, bool primed, const Overlap& overlap,
         bool isolated, const MlaFrontProbe& probe, __gm__ float* inverse)
{
    dsv41_k7::runtime::t8::HotText::remember(probe.trace.hot.front);
#ifdef __DAV_CUBE__
    dsv41_k7::runtime::t8::fetch_text<3>();
    mk1::front<true, true, Overlap, MlaFrontProbe, true, false, true, true, false, 0>(
        in, block, false, false, primed, overlap, isolated, probe, inverse, !overlap.bridge.hc_overlap.fresh);
#else
    dsv41_k7::runtime::t8::fetch_text<1>();
    mk1::front<true, true, Overlap, MlaFrontProbe, true, false, true, true, false, 1>(
        in, block, false, false, primed, overlap, isolated, probe, inverse, !overlap.bridge.hc_overlap.fresh);
#endif
}

#ifdef __DAV_VEC__
template<class Overlap>
__aicore__ __attribute__((noinline, section(".text.hot.v1.t8_front"))) inline void
t8_front_v1(const int64_t* in, int block, bool primed, const Overlap& overlap,
            bool isolated, const MlaFrontProbe& probe, __gm__ float* inverse)
{
    dsv41_k7::runtime::t8::HotText::remember(probe.trace.hot.front);
    dsv41_k7::runtime::t8::fetch_text<1>();
    mk1::front<true, true, Overlap, MlaFrontProbe, true, false, true, true, false, 2>(
        in, block, false, false, primed, overlap, isolated, probe, inverse, !overlap.bridge.hc_overlap.fresh);
}
#endif

template<class Probe>
__aicore__ __attribute__((noinline, section(".text.hot.t8_sparse"))) inline void
t8_sparse(mk1::StageArgs tiles, int block, bool planned, Probe probe, bool live)
{
#ifdef __DAV_VEC__
    dsv41_k7::runtime::t8::fetch_text<2>();
    mk1_stage_attend::sparse_k7<Probe, false, true, 1>(tiles, block, 16, false, probe, true);
#else
    dsv41_k7::runtime::t8::fetch_text<1>();
    mk1_stage_attend::sparse_k7<Probe, false, true, 0>(tiles, block, 16, false, probe, true);
#endif
}

#ifdef __DAV_VEC__
template<class Probe>
__aicore__ __attribute__((noinline, section(".text.hot.v1.t8_sparse"))) inline void
t8_sparse_v1(mk1::StageArgs tiles, int block, bool planned, Probe probe, bool live)
{
    dsv41_k7::runtime::t8::fetch_text<2>();
    mk1_stage_attend::sparse_k7<Probe, false, true, 2>(tiles, block, 16, false, probe, true);
}
#endif

template<class Probe>
__aicore__ __attribute__((noinline, section(".text.unlikely.t8_partial"))) inline void
t8_partial(mk1::StageArgs tiles, int block, int parts, bool planned, Probe probe, bool live)
{
    mk1_stage_attend::sparse_k7(tiles, block, parts, planned, probe, live);
}

template<class Probe>
__aicore__ __attribute__((noinline, section(".text.unlikely.t8_source"))) inline void
t8_source_sparse(mk1::StageArgs tiles, int block, Probe probe)
{
    mk1_stage_attend::sparse_k7<Probe, true>(tiles, block, 16, true, probe);
}

template<bool Early>
__aicore__ __attribute__((noinline, section(".text.hot.t8_back"))) inline void
t8_back(const int64_t* in, int block, const ResidentMerge& merge, __gm__ bfloat16_t* wire,
        dsv41_k7::EngineProgress progress, uint64_t ready, uint32_t epoch, uint64_t scales)
{
    if constexpr (Early)
        dsv41_k7::runtime::t8::HotText::remember(merge.onehop_trace->hot.back);
    dsv41_k7::runtime::t8::fetch_text<2>();
#ifdef __DAV_VEC__
    mk1::back<true, true, Early, Early, Early, false, ResidentMerge, Early ? 1 : 0>(
        in, block, mk1_stage_attend::PartialHeads, Early,
        merge, ::resident::TargetRows, wire, progress, ready, epoch, scales);
#else
    mk1::back<true, true, Early, Early, Early>(in, block, mk1_stage_attend::PartialHeads, Early,
        merge, ::resident::TargetRows, wire, progress, ready, epoch, scales);
#endif
}

#ifdef __DAV_VEC__
__aicore__ __attribute__((noinline, section(".text.hot.v1.t8_back"))) inline void
t8_back_v1_early(const int64_t* in, int block, const ResidentMerge& merge, __gm__ bfloat16_t* wire,
                 dsv41_k7::EngineProgress progress, uint64_t ready, uint32_t epoch, uint64_t scales)
{
    dsv41_k7::runtime::t8::HotText::remember(merge.onehop_trace->hot.back);
    dsv41_k7::runtime::t8::fetch_text<2>();
    mk1::back<true, true, true, true, true, false, ResidentMerge, 2>(
        in, block, mk1_stage_attend::PartialHeads, true,
        merge, ::resident::TargetRows, wire, progress, ready, epoch, scales);
}
#endif

template <bool FoldTargetWindow = false, bool T8Direct = false, int VecRole = 0, typename Bridge>
__aicore__ inline void resident_attention(uint64_t packet, int block, int rows, bool prenorm, int sparse_ratio,
                                          const HcMergeHook &hc, const Bridge &bridge, bool primed,
                                          __gm__ bfloat16_t *wire, bool weights_primed = false
#if DSV41_PROFILE_MODE == 1
                                          , uint64_t* draft_frontiers = nullptr
#endif
                                          )
{
    auto *source = reinterpret_cast<__gm__ const int64_t *>(packet);
    int64_t in[mk1_abi::FullDescriptorCount];
    for (int i = 0; i < mk1_abi::FullDescriptorCount; ++i) in[i] = source[i];
#if DSV41_PROFILE_MODE == 1
    dsv41_k7::runtime::TargetTrace *target_trace = nullptr;
    uint16_t target_layer = 0;
    if constexpr (FoldTargetWindow) {
        target_trace = &bridge.trace;
        target_layer = bridge.layer_id;
    }
    const auto front_start = target_trace ? target_trace->begin() : 0;
#endif
    if constexpr (FoldTargetWindow)
        bridge.trace.progress.mark(dsv41_k7::EnginePhasePoint::kAttention, 1);
    bool route_f = false;
    if constexpr (FoldTargetWindow) route_f = true;
    const bool isolated_attend_keys = route_f && !source_qnorm(bridge);
    WindowPreparation window_history;
    WindowPreparation* source_window_history = nullptr;
    if constexpr (FoldTargetWindow) {
        if (route_f && !prenorm && !primed && source_qnorm(bridge)) {
            using namespace dsv41::aux;
            const auto& binding = *dsv41::aux::pointer<const SourceArgs>(bridge.layer.source);
            // Live pool_row claims UB on C0-15. At reindex there is no
            // pool writer, and the 24 same-cluster jobs run before scan.
            const int first = binding.reindex ? ::resident::TargetRows : 16;
            if (block >= first && source_scan::long_scan_eligible(binding) &&
                ::dsv41::load_device_i32(dsv41::aux::pointer<int32_t>(binding.request) + 1) == rows)
                source_window_history = &window_history;
        }
    }
    if constexpr (T8Direct) {
        auto* inverse = reinterpret_cast<__gm__ float*>(source[mk1_abi::FullDescriptorCount + 1]);
        const MlaFrontProbe probe{bridge.trace, static_cast<uint16_t>(bridge.layer_id)};
        const MlaFrontOverlap<Bridge> overlap{
            bridge, in, block, rows,
            isolated_attend_keys ? &window_history : source_window_history, probe};
#if defined(__DAV_VEC__)
        if constexpr (VecRole == 2)
            t8_front_v1(in, block, weights_primed, overlap, isolated_attend_keys, probe, inverse);
        else
            t8_front(in, block, weights_primed, overlap, isolated_attend_keys, probe, inverse);
#else
        t8_front(in, block, weights_primed, overlap, isolated_attend_keys, probe, inverse);
#endif
    } else if (prenorm) {
        prefetched_front<FoldTargetWindow>(in, block, true, source_qnorm(bridge));
    } else if (primed) {
        mk1::prepare_front_input(in, block);
#ifdef __DAV_VEC__
        dsv41::mesh_publication::publish_rms();
#endif
        prefetched_front<FoldTargetWindow>(in, block, true, source_qnorm(bridge));
    } else {
        // Draft H1 publishes both prenorm and weights. Target H1 only
        // primes weights; its current layer still computes the input RMS.
        if constexpr (FoldTargetWindow) {
            if (route_f) {
                auto* inverse = reinterpret_cast<__gm__ float*>(source[mk1_abi::FullDescriptorCount + 1]);
                const MlaFrontProbe probe{bridge.trace, static_cast<uint16_t>(bridge.layer_id)};
                const MlaFrontOverlap<Bridge> overlap{
                    bridge, in, block, rows,
                    isolated_attend_keys ? &window_history : source_window_history, probe};
                t8_front(in, block, weights_primed, overlap, isolated_attend_keys, probe, inverse);
            }
            else
                mk1::front<true>(in, block, false, false, weights_primed, bridge.hc_overlap);
        } else
            mk1::front(in, block, false, weights_primed, weights_primed);
    }
    if constexpr (!T8Direct) {
        if (!route_f) join();
    }
#if DSV41_PROFILE_MODE == 1
    if (target_trace)
        target_trace->end(front_start, dsv41_k7::kStageMk1Gather, target_layer, weights_primed ? 0x65 : 0x60);
#endif
    if constexpr (FoldTargetWindow) {
        if (bridge.hc_overlap.producer_failed()) return;
    }
#if DSV41_PROFILE_MODE == 1
    if (draft_frontiers) draft_frontiers[0] = dsv41_mode_a_profile_tick();
#endif
    if constexpr (FoldTargetWindow)
        bridge.trace.progress.mark(dsv41_k7::EnginePhasePoint::kAttention, 2);
    auto *window = reinterpret_cast<__gm__ Tensor *>(in[24]);
    auto *compressed = reinterpret_cast<__gm__ Tensor *>(in[43]);
    dcci(window, SINGLE_CACHE_LINE);
    dcci(compressed, SINGLE_CACHE_LINE);
    const int64_t attention[] = {in[19], in[24], in[40], in[41], in[42], in[43], in[44],
        in[26], in[27], in[28], in[29], in[21], in[22], rows, 8, 16,
        window->shapes[window->ndims - 2], compressed->shapes[compressed->ndims - 2]};
    const int64_t back[] = {in[26], in[27], in[28], in[29], in[30], in[21], in[22], in[3],
        in[31], in[32], in[33], in[34], in[35], in[36], in[37], in[38], in[39]};
    if constexpr (FoldTargetWindow) dsv41_k7::runtime::t8::fetch_text<1>();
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
    if constexpr (FoldTargetWindow)
        bridge.trace.progress.mark(dsv41_k7::EnginePhasePoint::kAttention, 3);
    bool front_source = false;
    if constexpr (FoldTargetWindow) front_source = route_f && !prenorm && !primed && source_qnorm(bridge);
    WindowDuringSource source_window{{attention, block, 32}, block, rows, 0, front_source};
    source_window.history = source_window_history;
    if constexpr (FoldTargetWindow) {
        if (front_source && parts == 16 && rows == ::resident::TargetRows) {
            using namespace dsv41::aux;
            const auto& binding = *pointer<const SourceArgs>(bridge.layer.source);
            if (binding.fine.ranks == MaxRanks && source_scan::long_scan_eligible(binding) &&
                ::dsv41::load_device_i32(pointer<int32_t>(binding.request) + 1) == rows) {
                source_window.output_weights = back;
                source_window.deferred_hc = bridge.hc_overlap.deferred_projection();
                source_window.output_trace = &bridge.trace;
                source_window.output_layer = bridge.layer_id;
            }
        }
    }
    const bool only_sparse = bridge(source_window);
    const bool folded = FoldTargetWindow && rows == ::resident::TargetRows;
    const bool window_row_stream = isolated_attend_keys && folded && !only_sparse;
    const bool source_row_stream = source_window.stream_output();
    const bool row_stream = window_row_stream || source_row_stream;
    const bool early_output = row_stream && parts == 16;
    // Source already retired the folded window at remap. The sparse
    // jobs use the same four clusters per row as ordinary attention.
    const bool row_handoff = row_stream || (folded && only_sparse && front_source && parts == 16);
#ifdef __DAV_CUBE__
    if constexpr (FoldTargetWindow) {
        if (early_output && !source_row_stream) {
            // Q-B has retired and Window has not yet installed its Query.
            // Retire all 32 HC projections before the overlapping O slots.
            const auto boundary = bridge.hc_overlap.deferred_projection();
            if (boundary) dsv41_k7::runtime::target_onehop_project(
                boundary, bridge.layer_id, false, bridge.trace);
        }
    }
#endif
    if (row_handoff) mk1_stage_attend::pre_arrive_attend(block);
#if DSV41_PROFILE_MODE == 1
    const auto attend_start = target_trace ? target_trace->begin() : 0;
#endif
#ifdef __DAV_CUBE__
    const bool spare_with_sparse_jobs = staged_weights && parts == 16 && rows == 6;
    static_assert(QueryBase + 3 * Heads * Dim * sizeof(B) <= dsv41::ProjectionSlot);
    if (spare_with_sparse_jobs) mk1::ob_weights<1, mk1::ObGroups, FoldTargetWindow>(back, block);
#endif
    // Forty window partitions require a second wave on the first eight
    // physical clusters. Keep the per-cluster pipe and L1 ownership.
    if (T8Direct || folded) {
        static_assert(::resident::TargetRows * mk1_stage_attend::K7WindowGroups == mk1::Clusters);
        const mk1::StageArgs tiles{attention, block, mk1::Clusters};
        if (!only_sparse) {
#ifdef __DAV_VEC__
            if constexpr (VecRole != 2) {
                if (VecRole == 1 || get_subblockid() == 0)
                    mk1_stage_attend::window_k7(tiles, block, row_stream, false
                        , isolated_attend_keys ? &window_history : nullptr
                    );
            }
#else
            mk1_stage_attend::window_k7(tiles, block, row_stream, false
                , isolated_attend_keys ? &window_history : nullptr
            );
#endif
            pipe_barrier(PIPE_ALL);
        }
#ifdef __DAV_CUBE__
        if (early_output && !source_row_stream) {
            mk1::prefetch_rebound_output(back, block);
#if DSV41_PROFILE_MODE == 1
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
#endif
        }
#endif
        if constexpr (FoldTargetWindow)
            bridge.trace.progress.mark(dsv41_k7::EnginePhasePoint::kAttention, 4);
        if (parts) {
            // Slot 403 proves low-overhead Sparse on ordinary layers
            // through selected physical IDs. Source owns the plan handle.
            const bool planned = only_sparse;
#if DSV41_PROFILE_MODE == 1
            const SparsePipelineProbe sparse_probe{target_trace, target_layer};
#else
            const mk1_stage_attend::NoSparseProbe sparse_probe{};
#endif
            if (source_row_stream) {
                // Source v7 owns the physical plan, high key banks and
                // independently staged query. Keep out-of-line so 32 non-Source
                // layers never fetch Source-only sparse code into hot I-cache.
                t8_source_sparse(tiles, block, sparse_probe);
            } else
            {
                if (parts == 16
                    && !planned && window_row_stream
                ) {
#ifdef __DAV_VEC__
                    if constexpr (VecRole == 2)
                        t8_sparse_v1(tiles, block, planned, sparse_probe, window_row_stream);
                    else
                        t8_sparse(tiles, block, planned, sparse_probe, window_row_stream);
#else
                    t8_sparse(tiles, block, planned, sparse_probe, window_row_stream);
#endif
                } else {
#if DSV41_PROFILE_MODE == 1
                    if (target_trace) target_trace->end(target_trace->begin(), dsv41_k7::kStageT8Dispatch,
                                                        target_layer, 2);
#endif
                    t8_partial(tiles, block, parts, planned, sparse_probe, window_row_stream);
                }
            }
        }
#if defined(__DAV_CUBE__) && DSV41_PROFILE_MODE == 1
        if (early_output && !source_row_stream && target_trace) {
            const auto wait = target_trace->begin();
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
            target_trace->end(wait, dsv41_k7::kStageMk1Attend, target_layer, 0x6f);
        }
#endif
#ifdef __DAV_CUBE__
        if (early_output && block < mk1::OaOwners) {
            // The local Sparse tail has retired both high Key banks.
            PtoSetWaitFlag<PIPE_MTE1, PIPE_MTE2>();
#if DSV41_PROFILE_MODE == 1
            const auto begin = target_trace ? target_trace->begin() : 0;
#endif
            mk1::ob_weights<2, 4, true, true, true>(back, block, true);
#if DSV41_PROFILE_MODE == 1
            if (target_trace) target_trace->end(begin, dsv41_k7::kStageMk1Attend, target_layer, 0x70);
#endif
        }
#elif defined(__DAV_VEC__)
        if (early_output) {
            const int worker = 2 * block + (VecRole == 1 ? 0 : (VecRole == 2 ? 1 : static_cast<int>(get_subblockid())));
            auto* scales = reinterpret_cast<__gm__ uint8_t*>(source[mk1_abi::FullDescriptorCount]);
            mk1_stage_merge::prepare_replay_padding({back, worker, 2 * mk1::Clusters}, scales);
        }
#endif
    } else
    if constexpr (!T8Direct) {
    if (rows == ::resident::TargetRows) {
        constexpr int groups = mk1_stage_attend::GroupsPerToken;
        for (int job = block; job < rows * groups; job += mk1::Clusters) {
            if (sparse_ratio == 0) {
#ifdef __DAV_VEC__
                if (get_subblockid() != 0) continue;
#endif
                mk1_stage_attend::group_job<0>({attention, block, mk1::Clusters}, job / groups, job % groups, 0);
            } else {
                bounded_attention({attention, block, mk1::Clusters}, job, rows, parts, false);
            }
            pipe_barrier(PIPE_ALL);
        }
    } else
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
    }
#ifdef __DAV_CUBE__
    if constexpr (!T8Direct) {
        if (spare_with_sparse_jobs) mk1::ob_weights<0, 1, FoldTargetWindow>(back, block);
        else if (!early_output && staged_weights) mk1::preload_output_weights<FoldTargetWindow>(back, block);
    }
#endif
    if (row_handoff) {
        mk1_stage_attend::row_attend_ready(block);
#ifdef __DAV_CUBE__
        if (early_output && block >= mk1::OaOwners) mk1::stage_first_ob_right();
#endif
    } else
        join();
#if DSV41_PROFILE_MODE == 1
    if (target_trace) target_trace->end(attend_start, dsv41_k7::kStageMk1Attend, target_layer, 0x60);
#endif
#if DSV41_PROFILE_MODE == 1
    if (draft_frontiers) draft_frontiers[1] = dsv41_mode_a_profile_tick();
#endif
    if constexpr (FoldTargetWindow)
        bridge.trace.progress.mark(dsv41_k7::EnginePhasePoint::kAttention, 5);
    ResidentMerge merge{hc, parts
#if defined(__DAV_VEC__)
        , static_cast<uint64_t>(source[mk1_abi::FullDescriptorCount]), folded
#endif
    };
#if DSV41_PROFILE_MODE == 1
    merge.trace = target_trace;
    merge.layer = target_layer;
#endif
    dsv41_k7::EngineProgress ob_progress{};
    uint64_t producer_ready = 0;
    uint32_t producer_epoch = 0;
    if constexpr (FoldTargetWindow) {
        ob_progress = bridge.trace.progress;
        producer_ready = bridge.producer_ready;
        producer_epoch = bridge.producer_epoch;
        // All attention L1 users have retired at the preceding Mix join.
        // At S8 no output-weight prefetch is live yet on any of the 32 AICs.
        static_assert(dsv41_k7::kStepRows * mk1_stage_attend::GroupsPerToken >= mk1::Clusters);
        merge.onehop = bridge.hc_overlap.deferred_projection();
        merge.project_in_front = early_output;
        merge.onehop_epoch = producer_epoch;
        merge.onehop_layer = bridge.layer_id;
        merge.onehop_trace = &bridge.trace;
        if (early_output) dsv41_k7::runtime::t8::HotText::issue<2>(bridge.trace.hot.back);
    }
    if constexpr (FoldTargetWindow) {
        if (route_f) {
            const auto scales = static_cast<uint64_t>(source[mk1_abi::FullDescriptorCount]);
            static_assert(::resident::TargetRows * mk1_stage_attend::GroupsPerToken >= mk1::Clusters);
            if (early_output) {
#ifdef __DAV_VEC__
                if constexpr (VecRole == 2)
                    t8_back_v1_early(back, block, merge, wire, ob_progress, producer_ready, producer_epoch, scales);
                else
                    t8_back<true>(back, block, merge, wire, ob_progress, producer_ready, producer_epoch, scales);
#else
                t8_back<true>(back, block, merge, wire, ob_progress, producer_ready, producer_epoch, scales);
#endif
            } else
                t8_back<false>(back, block, merge, wire, ob_progress, producer_ready, producer_epoch, scales);
            if (row_handoff) mk1_stage_attend::retire_attend(block);
            return;
        }
    }
    if constexpr (!T8Direct) {
        mk1::back<FoldTargetWindow>(back, block, mk1_stage_attend::PartialHeads, staged_weights,
                                   merge, rows, wire, ob_progress, producer_ready, producer_epoch,
                                   FoldTargetWindow ? static_cast<uint64_t>(source[mk1_abi::FullDescriptorCount]) : 0);
    }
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
    const auto begin = timing ? dsv41_mode_a_profile_tick() : 0;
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
    const auto mesh0_begin = timing ? dsv41_mode_a_profile_tick() : 0;

    constexpr bool publish_mk2_input = true;
    constexpr auto mesh0_publish = publish_mk2_input ? MeshPublish::BeforeResidual : MeshPublish::Join;
    mesh_resident<MeshRows, PostRows>(base.attention_send, base.attention_post, layer.attention_norm,
                  block, role, notice, epoch, squares, 0, mesh0_publish);
    const auto mk2_begin = timing ? dsv41_mode_a_profile_tick() : 0;
    dsv41::mk2::resident_moe<Experts, MeshRows>(base.mk2, block, role, publish_mk2_input,
        HcMergeHook{base.ffn_hc, notice, epoch + 1, true}, ahead, base.moe_post);
    release_wire_aiv();
    const auto mesh1_begin = timing ? dsv41_mode_a_profile_tick() : 0;

#ifdef __DAV_CUBE__
    if (ahead.project) ahead.project_input();
#endif
    const uint64_t norm_next = layer.next_norm;
    const auto mesh1_publish = layer.next_norm ? MeshPublish::BeforeResidual : MeshPublish::Join;
    const auto tap_ticks = mesh_resident<MeshRows, PostRows>(base.moe_send, base.moe_post, norm_next,
                         block, role, notice, epoch + 1, layer.next_norm ? squares : 0, tap, mesh1_publish, next);
    if (timing) {
        timing->mk1 += mesh0_begin - begin;
        timing->mesh0 += mk2_begin - mesh0_begin;
        timing->mk2 += mesh1_begin - mk2_begin;
        timing->mesh1 += dsv41_mode_a_profile_tick() - mesh1_begin;
    }
    return tap_ticks;
}

} // namespace resident
