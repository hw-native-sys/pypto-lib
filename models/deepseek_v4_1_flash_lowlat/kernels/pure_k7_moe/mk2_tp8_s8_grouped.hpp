// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Grouped MoE for the compact Draft layout and standalone replay.
#pragma once
namespace track3::moe {

// args[0..26] use the Track B production leaf ABI. The default build expects
// compact W2 payload/scales (23,040/1,440 B per owner). The padded control
// expects 25,600/1,600 B per owner. Both compute with a K320 Cube operand.
// All 32 Cube + 64 Vector lanes must call the leaf with the same tensor packet.
template <typename PublishStripe>
__aicore__ inline uint32_t run(__gm__ int64_t* args, int owner, int role, const PublishStripe& publish, dsv41_k7::EngineProgress progress = {}) {
    dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
#if defined(DSV41_MOE_DRAFT_LEAF)
    const bool planned = args[dsv41_k7::draft::kPipelineLayoutArg] != 0;
    auto* header = ptr_of<int32_t>(args, Experts);
    const int count = __builtin_cce_ld_dev(header, 0);
    const int batch_rows = planned ? __builtin_cce_ld_dev(header + 1, 0) : 0;
    const int jobs = planned ? __builtin_cce_ld_dev(header + 2, 0) : 0;
    if (planned && (count <= 0 || count > dsv41_k7::draft::kDraftRouteEdges ||
                    jobs < count || jobs > dsv41_k7::draft::kDraftRouteEdges ||
                    batch_rows < count * 16 || batch_rows > W2BatchRows || batch_rows % 16)) {
        write_fault(args, owner, role, -103);
        return 0;
    }
#else
    const int count = ptr_of<int32_t>(args, Experts)[0];
#endif
    if (count < 0 || count > MaxRows) {
        write_fault(args, owner, role, count < 0 ? count : -count);
        return 0;
    }
    PhaseTrace trace(args, owner, role, count);
    progress.mark(dsv41_k7::EnginePhasePoint::kMoeW13, static_cast<uint32_t>(count));
    if (args[RunW13]) {
#if defined(DSV41_MOE_DRAFT_LEAF)
        // The measured small unions can cover each expert in three
        // N96 panels without a second Cube wave.
        const bool single_wave = 3 * count <= 32;
        const bool six_panels = args[dsv41_k7::draft::kPipelineLayoutArg] && count == 5;
        const int micro_slot = owner / 6, micro_panel = owner % 6;
        const int micro_col = micro_panel < 3 ? micro_panel * 64 : 192 + (micro_panel - 3) * 32;

#endif
        const bool narrow = count > 16 && count <= 21;
        const bool whole = count >= 26;
        const int whole_jobs = count < 32 ? count : 32;
        const bool split_tail = count > 32 && count <= 42;
        const int panels = split_tail ? 3 : 2;
        const int tail_job = owner < panels*(count - whole_jobs) ? owner : -1;
        const int first = w13_job(owner, count, 0, narrow);
#if defined(__DAV_CUBE__)
        auto* experts = ptr_of<int32_t>(args, ExpertIndex);
#if defined(DSV41_MOE_DRAFT_LEAF)
        if (six_panels) {
            if (owner < 30) {
                const int expert = experts[micro_slot];
                switch (micro_panel) {
                    case 0: grouped_w13::prime_first_w13<64,0,384>(args, expert); break;
                    case 1: grouped_w13::prime_first_w13<64,64,384>(args, expert); break;
                    case 2: grouped_w13::prime_first_w13<64,128,384>(args, expert); break;
                    case 3: grouped_w13::prime_first_w13<32,192,384>(args, expert); break;
                    case 4: grouped_w13::prime_first_w13<32,224,384>(args, expert); break;
                    case 5: grouped_w13::prime_first_w13<32,256,384>(args, expert); break;
                }
            }
            // The first tile must use the same N slice as the later tiles.
        } else if (single_wave) {
            if (owner < 3 * count) {
                const int expert = experts[owner / 3];
                switch (owner % 3) {
                    case 0: grouped_w13::prime_first_w13<96, 0, 384>(args, expert); break;
                    case 1: grouped_w13::prime_first_w13<96, 96, 384>(args, expert); break;
                    default: grouped_w13::prime_first_w13<96, 192, 384>(args, expert); break;
                }
            }
        } else
#endif
        if (whole) {
            if (owner < whole_jobs) grouped_w13::prime_first_w13<288,0>(args, experts[owner]);
        } else if (first >= 0) {
            const int expert = experts[first/2];
            if (narrow) {
                if (first & 1) grouped_w13::prime_first_w13<192,96>(args, expert);
                else grouped_w13::prime_first_w13<96,0>(args, expert);
            } else {
                if (first & 1) grouped_w13::prime_first_w13<160,128>(args, expert);
                else grouped_w13::prime_first_w13<128,0>(args, expert);
            }
        }
#elif defined(__DAV_VEC__)
        set_mask_norm();
        set_vector_mask(-1, -1);
        CompactPlan plan; TASSIGN(plan, CompactPlanUb);
#if defined(DSV41_MOE_DRAFT_LEAF)
        if (!planned) {
            plan_live_rows(args, owner, owner * 2 + role - 1, count, plan);
            if (role == 2 && owner < count) make_restore_rows(args, owner, plan);
        }
        int panels_left[2] = {};
        if (planned && role == 1) {
            if (six_panels) {
                if (owner < 30) ++panels_left[micro_slot >= DraftW2Split];
            } else if (single_wave) {
                if (owner < 3 * count) ++panels_left[owner / 3 >= DraftW2Split];
            } else {
                for (int wave = 0; wave < 3; ++wave) {
                    const int job = w13_job(owner, count, wave, narrow);
                    if (job < 0) break;
                    ++panels_left[job / 2 >= DraftW2Split];
                }
            }
        }
        if (planned) {
            for (int cohort = 0; cohort < 2; ++cohort)
                if (!panels_left[cohort])
                    ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, DraftW13Flag + cohort));
        }
#endif
        const int worker = owner*2 + (role - 1);
#if !defined(DSV41_MOE_DRAFT_LEAF)
        if (worker < Tokens) grouped_w13::prepare_front(args, worker);
#endif
#endif
#if defined(DSV41_MOE_DRAFT_LEAF) && DSV41_PROFILE_MODE == 1
        mark_phase(trace, dsv41_k7::kStageMk2Routed);
#endif
#if !defined(DSV41_MOE_DRAFT_LEAF)
        SYNCALL<SyncCoreType::Mix>();
#endif
        mark_phase(trace, dsv41_k7::kStageMk2Routed);
#if defined(__DAV_CUBE__)
#if defined(DSV41_MOE_DRAFT_LEAF)
        if (six_panels) {
            if (owner < 30) {
                if (micro_panel < 3)
                    draft_window_panel<64,384>(args, micro_slot, experts[micro_slot], micro_col, false);
                else
                    draft_window_panel<32,384>(args, micro_slot, experts[micro_slot], micro_col, false);
                wait_intra_block(PIPE_FIX, grouped_w13::Free);
#if DSV41_PROFILE_MODE == 1
                if (args[dsv41_k7::draft::kPipelinePanelHitsArg]) {
                    auto* hits = reinterpret_cast<__gm__ uint32_t*>(args[dsv41_k7::draft::kPipelinePanelHitsArg]);
                    __builtin_cce_st_dev(1u, hits + owner * 16, 0);
                }
#endif
            }
        } else if (single_wave) {
            if (owner < 3 * count) {
                // Keep the original N128/N160 path's K384 MADs and K128 tail.
                draft_window_panel<96, 384>(args, owner / 3, experts[owner / 3], (owner % 3) * 96, false);
                wait_intra_block(PIPE_FIX, grouped_w13::Free);
            }
        } else
#endif
        if (whole) {
            if (owner < whole_jobs) {
                grouped_w13::load_x4(args);
                cube_full(args, owner, experts[owner]);
                wait_intra_block(PIPE_FIX, grouped_w13::Free + LaneOffset);
                if (tail_job >= 0) {
                    const int slot = 32 + tail_job / panels;
                    const int expert = experts[slot];
                    if (split_tail) {
                        cube_panel<96>(args, slot, expert, 96*(tail_job%3), true);
                    }
                    else if (tail_job & 1) cube_panel<160>(args, slot, expert, 128, true);
                    else cube_panel<128>(args, slot, expert, 0, true);
                }
                wait_intra_block(PIPE_FIX, grouped_w13::Free);
            }
        } else if (first >= 0) {
#if !defined(DSV41_MOE_DRAFT_LEAF)
            grouped_w13::load_x4(args);
#endif
            constexpr bool chain = false;
            for (int wave = 0; wave < 3; ++wave) {
                const int job = w13_job(owner, count, wave, narrow);
                if (job < 0) break;
                const int expert = experts[job/2];
                if (narrow) {
                    if (job & 1) cube_panel<192>(args, job/2, expert, 96, wave != 0);
                    else cube_panel<96>(args, job/2, expert, 0, wave != 0);
                } else {
                    if (job & 1) cube_panel<160>(args, job/2, expert, 128, wave != 0, chain);
                    else cube_panel<128>(args, job/2, expert, 0, wave != 0, chain);
                }
            }
            wait_intra_block(PIPE_FIX, grouped_w13::Free);
        }
#elif defined(__DAV_VEC__)
#if !defined(DSV41_MOE_DRAFT_LEAF)
        // Build the per-lane work list in private UB while the first W13
        // tiles run. No host plan or cross-core publication is required.
        const int compact_worker = count > 21 && count <= 28 ?
                                   owner + 32*(role - 1) : worker;
        plan_live_rows(args, owner, compact_worker, count, plan);
#endif
        const auto execute_panel = [&](int slot, int col, int panel, uint16_t width) __aicore__ {
            vector_panel(args, slot, col, panel, width
            );
#if defined(DSV41_MOE_DRAFT_LEAF)
            const int cohort = slot >= DraftW2Split;
            if (planned && --panels_left[cohort] == 0) {
                PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
                dsb(DSB_DDR);
                ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, DraftW13Flag + cohort));
            }
#endif
        };
#if defined(DSV41_MOE_DRAFT_LEAF)
        if (six_panels) {
            if (role == 1 && owner < 30)
                execute_panel(micro_slot, micro_col, micro_panel, micro_panel < 3 ? 64 : 32);
        } else if (single_wave) {
            if (role == 1) {
                if (owner < 3 * count) execute_panel(owner / 3, (owner % 3) * 96, owner % 3, 96);
            }
        } else
#endif
        if (whole) {
            if ((role - 1) == 0) {
                if (owner < whole_jobs) execute_panel(owner, 0, 0, 128);
                if (tail_job >= 0) {
                    const int slot = 32 + tail_job/panels;
                    if (split_tail) execute_panel(slot, 96*(tail_job%3), tail_job%3, 96);
                    else if (tail_job & 1) execute_panel(slot, 128, 1, 160);
                    else execute_panel(slot, 0, 0, 128);
                }
            } else {
#if !defined(DSV41_MOE_DRAFT_LEAF)
                for (int slot = owner; slot < count; slot += 32) make_restore_rows(args, slot, plan);
#endif
                if (owner < whole_jobs) execute_panel(owner, 128, 1, 160);
            }
        } else if ((role - 1) == 0) {
            for (int wave = 0; wave < 3; ++wave) {
                const int job = w13_job(owner, count, wave, narrow);
                if (job < 0) break;
                const int slot = job/2;
                if (narrow) {
                    if (job & 1) execute_panel(slot, 96, 1, 192);
                    else execute_panel(slot, 0, 0, 96);
                } else {
                    if (job & 1) execute_panel(slot, 128, 1, 160);
                    else execute_panel(slot, 0, 0, 128);
                }
            }
        } else {
#if !defined(DSV41_MOE_DRAFT_LEAF)
            for (int slot = owner; slot < count; slot += 32) make_restore_rows(args, slot, plan);
#endif
        }
#endif
#if defined(DSV41_MOE_DRAFT_LEAF) && DSV41_PROFILE_MODE == 1
        mark_phase(trace, dsv41_k7::kStageMk2Routed);
#endif
#if defined(__DAV_CUBE__) && defined(DSV41_MOE_DRAFT_LEAF)
        // The local W13 credits have retired. Stage private W2 weights
        // while the remaining workers retire their W13 outputs.
        pipe_barrier(PIPE_ALL);
        down::stage_shared_and_weights(args, owner, count);
#endif
#if defined(DSV41_MOE_DRAFT_LEAF)
#if defined(__DAV_VEC__)
        if (!planned) SYNCALL<SyncCoreType::AIVOnly>();
#endif
#else
        SYNCALL<SyncCoreType::Mix>();
#endif
        mark_phase(trace, dsv41_k7::kStageMk2Routed);
#if defined(__DAV_CUBE__)
#if defined(DSV41_MOE_DRAFT_LEAF)
        // W2 weights are already in the private slots.
#else
        down::stage_shared_and_weights(args, owner, count);
#endif
#elif defined(__DAV_VEC__)
        auto* map = ptr_of<int32_t>(args, Restore);
#if defined(DSV41_MOE_DRAFT_LEAF)
        int own_cohort = -1;
        if (planned) {
            auto* rows = ptr_of<int32_t>(args, CubeRows);
            const bool compact = count && role == 2 && owner < rows[3];
            const int job = compact ? rows[owner / 8 * 16 + 4 + owner % 8] : 0;
            const int slot = job / Tokens;
            if (compact) own_cohort = slot >= DraftW2Split;
            for (int cohort = 0; cohort < 2; ++cohort) {
                if (cohort != own_cohort)
                    ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, DraftW2Flag + cohort));
            }
            if (compact) {
                wait_flag_dev(PIPE_S, DraftW13Flag + own_cohort);
                grouped_w13::compact_token<288,320>(args, slot, job % Tokens, map[2 * job],
                    narrow ? 3 : 4, single_wave, rows[slot * 16 + 1] + (job % Tokens) * Components);
                PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
                dsb(DSB_DDR);
                ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, DraftW2Flag + own_cohort));
            }
        } else {
#endif
#if defined(DSV41_MOE_DRAFT_LEAF)
        const int work = plan.GetValue(7) <= W2BatchRows ? plan.GetValue(0) : 0;
#else
        const int work = plan.GetValue(0);
#endif
#if defined(DSV41_MOE_DRAFT_LEAF)
        int final_job[2] = {-1, -1};
        for (int i = 0; i < work; ++i) {
            const int cohort = plan.GetValue(1+i) / Tokens >= DraftW2Split;
            final_job[cohort] = i;
        }
        for (int cohort = 0; cohort < 2; ++cohort) {
            if (final_job[cohort] < 0)
                ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, DraftW2Flag + cohort));
        }
#endif
        for (int i = 0; i < work; ++i) {
            const int job = plan.GetValue(1+i);
            const int slot = job / Tokens;
            const int token = map[2*job];
#if defined(DSV41_MOE_DRAFT_LEAF)
            const int output_row = plan.GetValue(8+i);
#else
            constexpr int output_row = 0;
#endif
#if defined(DSV41_MOE_DRAFT_LEAF)
            const bool three_panels = single_wave || (split_tail && slot >= 32);
#else
            const bool three_panels = split_tail && slot >= 32;
#endif
            grouped_w13::compact_token<288,320>(
                args, slot, job % Tokens, token, narrow ? 3 : 4, three_panels, output_row);
#if defined(DSV41_MOE_DRAFT_LEAF)
            const int cohort = slot >= DraftW2Split;
            if (i == final_job[cohort]) {
                PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
                dsb(DSB_DDR);
                ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, DraftW2Flag + cohort));
            }
#endif
        }
#if defined(DSV41_MOE_DRAFT_LEAF)
        }
        wait_flag_dev(PIPE_S, DraftW2Flag);
        if (role == 1) set_intra_block(PIPE_S, DraftW2Intra);
        wait_flag_dev(PIPE_S, DraftW2Flag + 1);
        if (role == 1 && count > DraftW2Split) set_intra_block(PIPE_S, DraftW2Intra + 1);
        if (planned) {
            for (int cohort = 0; cohort < 2; ++cohort)
                if (cohort != own_cohort) wait_flag_dev(PIPE_S, DraftW13Flag + cohort);
        }
#endif
        // All six possible pages retire together before publishing compact outputs.
        set_flag(PIPE_MTE3,PIPE_S,static_cast<event_t>(LocalContract::Events::k6));
        wait_flag(PIPE_MTE3,PIPE_S,static_cast<event_t>(LocalContract::Events::k6));
        dsb(DSB_DDR);
#endif
#if defined(DSV41_MOE_DRAFT_LEAF) && DSV41_PROFILE_MODE == 1
        mark_phase(trace, dsv41_k7::kStageMk2Shared);
#endif
#if defined(__DAV_CUBE__) && defined(DSV41_MOE_DRAFT_LEAF)
        wait_intra_block(PIPE_S, DraftW2Intra);
#elif !defined(DSV41_MOE_DRAFT_LEAF)
        SYNCALL<SyncCoreType::Mix>();
#endif
        mark_phase(trace, dsv41_k7::kStageMk2Shared);
    }
    progress.mark(dsv41_k7::EnginePhasePoint::kMoeW2, static_cast<uint32_t>(count));
#if defined(DSV41_MOE_DRAFT_LEAF)
    const int retired_rows = planned ? batch_rows : (count ? ptr_of<int32_t>(args, CubeRows)[2] : 0);
    // The native v4 path validated before any W13/W2 tickets. Retain the
    // legacy row lookup for standalone callers of the older ABI.
    if (!planned && (retired_rows < count*16 || retired_rows > W2BatchRows || retired_rows % 16)) {
        write_fault(args, owner, role, -103);
        return 0;
    }
#endif
#if defined(__DAV_CUBE__)
    shared_down(args, owner);
    down::run(args, owner, count, retired_rows);
    progress.mark(dsv41_k7::EnginePhasePoint::kMoeWire, count > 0 ? Free : 0);
    // The last even and odd slots have no subsequent writer to consume their tickets.
    if (count > 0) wait_intra_block(PIPE_FIX, Free);
    if (count > 1) wait_intra_block(PIPE_FIX, Free+2);
#elif defined(__DAV_VEC__)
    set_mask_norm();
    set_vector_mask(-1, -1);
    if ((role - 1) == 0) {
        combine(args, owner, count);
        publish(ptr_of<BF16>(args, Wire) + args[WireRow] * Hidden, owner, Tokens, N);
    } else {
        wait_intra_block(PIPE_S, SharedReady);
#if !defined(DSV41_MOE_DRAFT_LEAF)
        tail::prepare_scales(args, owner, count);
        tail::publish_scales(count);
#endif
    }
#endif
#if defined(DSV41_MOE_DRAFT_LEAF) && DSV41_PROFILE_MODE == 1
    mark_phase(trace, dsv41_k7::kStageMk2Routed);
#endif
#if defined(DSV41_MOE_DRAFT_LEAF)
    // The H1 notice producers acquire this wire on their own credit.
    if (!args[dsv41_k7::draft::kPipelineLayoutArg]) SYNCALL<SyncCoreType::Mix>();
#else
    SYNCALL<SyncCoreType::Mix>();
#endif
    mark_phase(trace, dsv41_k7::kStageMk2Routed);
    return static_cast<uint32_t>(count);
}

}  // namespace track3::moe
