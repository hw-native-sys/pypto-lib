#include "mode_a_profile_clock.hpp"
// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "resident_native_device.hpp"

#include "resident_native_decode.hpp"

namespace resident {
constexpr uint32_t TargetVersion = 4;
constexpr uint32_t CompactTargetVersion = 5;
constexpr uint32_t DecodeTargetVersion = 6;

struct TargetLayer {
    ResidentLayerPacket layer;
    uint64_t source;
    uint64_t source_query;
    uint64_t source_score;
    uint64_t engram;
    uint64_t tap;
};

struct TargetPacket {
    SegmentPacket prefix;
    uint64_t prepare;
    uint64_t embed;
    uint64_t identity;
    uint64_t head;
    uint64_t epoch_source;
    uint64_t epoch_snapshot;
    uint64_t acceptance;
    uint64_t draft;
    uint64_t commit;
    uint64_t hc_notice;
    uint64_t hc_squares;
    uint64_t hc_epoch;
    uint64_t head_slabs;
};

struct CompactTargetPacket {
    TargetPacket target;
    uint64_t decode_receipt;
};

struct DecodeTargetPacket {
    CompactTargetPacket compact;
    uint64_t upload_flag;
};

struct alignas(64) DispatchSlot {
    DecodeReceipt receipt;
    uint32_t sequence;
};
static_assert(sizeof(DispatchSlot) == 192);
inline constexpr int DispatchBatch = 64;

static_assert(sizeof(DecodeTargetPacket) == 144);
static_assert(sizeof(TargetLayer) == 128 && sizeof(TargetPacket) == 128);
} // namespace resident

#ifdef __CCE_AICORE__
#ifdef __DAV_VEC__
namespace dsv41::aux {
template <int Width>
using GlobalRow = GM<int32_t, 1, Width>;
}
#endif
#include "kernels/mk_aux_source_layer_resident.hpp"
#include "kernels/source_front_resident.hpp"
#include "resident_native_generated_source.hpp"
#include "kernels/mk_aux_lm_head_resident.hpp"
#include "kernels/mk_aux_engram_resident.hpp"
#include "kernels/mk_aux_accept_resident.hpp"
#include "resident_native_draft.hpp"

namespace resident {
using dsv41::aux::pointer;

#ifdef __DAV_CUBE__
#define get_block_idx(args) get_block_idx()
#define get_block_num(args) get_block_num()
namespace index_project {
using ::dsv41::GM;
#define kernel_entry resident_index_project
#include "kernels/mxfp8_projection_m16.cpp"
#undef kernel_entry
}
// The overlapped S6 caller assigns its score projection to one cube.
// The K7 bridge calls on every cube and needs one owner for each N16 panel.
namespace index_score {
#define kernel_entry resident_index_score
#include "kernels/bf16_proj_fast.cpp"
#undef kernel_entry
}
#undef get_block_idx
#undef get_block_num
#endif

struct SourceBridge {
    const __gm__ TargetLayer &layer;
    uint64_t &source_ticks;
    bool measure;

    __aicore__ inline bool operator()(WindowDuringSource window) const
    {
        dsv41::aux::NoSourceTrace trace;
        return run(window, trace);
    }

    template <bool Tp8Window = false, typename Trace>
    __aicore__ inline bool run(WindowDuringSource window, Trace& trace) const
    {
        if (!layer.source) return false;
        const auto started = measure ? dsv41_mode_a_profile_tick() : 0;
        const auto &args = *pointer<const dsv41::aux::SourceArgs>(layer.source);
        const bool sharded = window.args.values && window.rows == ::resident::TargetRows &&
            dsv41::aux::source_scan::long_scan_eligible(args) &&
            ::dsv41::load_device_i32(pointer<int32_t>(args.request) + 1) == ::resident::TargetRows;
#if defined(__DAV_VEC__)
        if (!window.source_front && sharded && args.reindex && dsv41::aux::role() == 1 && get_block_idx() < args.rows)
            dsv41::aux::source_scan::plan_long_scan(pointer<int64_t>(args.plan), get_block_idx());
#endif
#ifdef __DAV_CUBE__
        if (!window.source_front) {
            auto* query = pointer<int64_t>(layer.source_query);
            if constexpr (Tp8Window)
                index_project::run<dsv41::aux::source_front::HeadWidth, float>(query);
            else
                index_project::resident_index_project(query);
        }
#endif
        // Source Q pack/plan writers are vectors. All 32 projections
        // and latent producers already retired at the front AIC fence.
        if (window.source_front) dsv41_k7::runtime::t8::exchange_ready<true>();
        else
            join();
        trace.next(dsv41::aux::SourcePhase::Projection);
        constexpr bool PackedNz = true;
        const uint64_t pending_score = layer.source_score;
        if (sharded) {
            dsv41::aux::run_source_layer<PackedNz, true, Tp8Window>(args, trace, pending_score, window, true);
            if (measure) source_ticks += dsv41_mode_a_profile_tick() - started;
            return true;
        }
        dsv41::aux::run_source_layer<PackedNz, false, Tp8Window>(args, trace, pending_score);
        if (measure) source_ticks += dsv41_mode_a_profile_tick() - started;
        return false;
    }
};

__aicore__ inline void target_head_with_draft(const __gm__ dsv41::aux::LmHeadArgs &head,
                                              uint64_t slabs, uint64_t draft, int block, int role)
{
    using namespace dsv41::aux;
    const auto start = dsv41_mode_a_profile_tick();
#ifdef __DAV_CUBE__
    if (slabs) lm_projection::prime<true, true>(pointer<int64_t>(head.projection), slabs);
    else lm_projection::prime<false, false>(pointer<int64_t>(head.projection), 0);
#elif defined(__DAV_VEC__)
    if (role == 1 && block < dsv41::M) lm_rms::mk_aux_lm_rms(pointer<int64_t>(head.norm));
    if (role == 2 && draft) draft_exchange(*pointer<const DraftArgs>(draft), block);
#endif
    resident::join();
    constexpr int DraftRmsUbFree = 15;
    const bool draft_rms_block = draft && block >= 16 && block < 22;
#ifdef __DAV_VEC__
    if (role == 2 && draft_rms_block) {
        const auto &a = *pointer<const DraftArgs>(draft);
        draft_rms_ahead::resident_draft_rms_ahead(pointer<int64_t>(a.main_rms_all));
        set_intra_block(PIPE_S, DraftRmsUbFree);
    }
#elif defined(__DAV_CUBE__)
    if (draft_rms_block) wait_intra_block(PIPE_S, DraftRmsUbFree + dsv41::LaneEventOffset);
#endif
    if (slabs) lm_projection::run_streamed<true, true>(pointer<int64_t>(head.projection), true, slabs);
    else lm_projection::run_streamed<false, false>(pointer<int64_t>(head.projection), true, 0);
    wait_vocab_workers();
    target_vocab_join(head);
    finish(head.receipt, head.mesh.epoch, start);
}

#ifdef __DAV_VEC__
__aicore__ inline void write_decode_receipt(const __gm__ dsv41::aux::CommitArgs &commit,
                                           __gm__ DecodeReceipt *out, uint64_t begin, uint64_t end,
                                           const TargetPhaseTimes &timing, uint64_t target_core, uint64_t source,
                                           uint64_t draft_layers, uint64_t lm_markov_accept)
{
    auto *state = pointer<int32_t>(commit.state);
    auto *accepted = pointer<int32_t>(commit.acceptance);
    auto *drafts = pointer<int32_t>(commit.drafts);
    dcci(state, SINGLE_CACHE_LINE);
    dcci(accepted, SINGLE_CACHE_LINE);
    out->device_begin = begin;
    out->device_end = end;
    out->live = state[0];
    out->position = state[2];
    out->count = state[4];
    out->anchor = state[5];
    out->accepted = accepted[0];
    out->can_draft = accepted[1];
    // Each pending row is committed by a separate lane. Read from the same
    // published draft rows so the receipt needs no additional full-MIX join.
    for (int row = 0; row < 5; ++row) {
        out->pending[row] = row < out->count ? static_cast<int32_t>(__builtin_cce_ld_dev(
            reinterpret_cast<__gm__ uint32_t *>(drafts + row * 16), 0)) : -1;
    }
    out->target_core_ns = target_core;
    out->mk1_ns = timing.mk1 - source;
    out->mesh0_ns = timing.mesh0;
    out->mk2_ns = timing.mk2;
    out->mesh1_ns = timing.mesh1;
    out->source_ns = source;
    out->draft_layers_ns = draft_layers;
    out->lm_markov_accept_ns = lm_markov_accept;
    const auto covered = timing.mk1 + timing.mesh0 + timing.mk2 + timing.mesh1 + draft_layers + lm_markov_accept;
    out->device_other_ns = end - begin - covered;
    dcci(out, SINGLE_CACHE_LINE);
    dcci(reinterpret_cast<__gm__ uint64_t *>(out) + 8, SINGLE_CACHE_LINE);
}
#endif

template <bool Persistent = false>
__aicore__ __attribute__((noinline)) void run_target(const __gm__ TargetPacket *packet, int cluster, int role,
                                                   uint64_t decode_receipt = 0, uint64_t upload_flag = 0)
{
    if (packet->prefix.count != 40) return;
    auto *layers = pointer<const TargetLayer>(packet->prefix.layers);
    auto *out = pointer<uint64_t>(packet->prefix.receipts) + (3 * cluster + role) * 16;
#ifdef __DAV_VEC__
    const bool measure = !Persistent || (cluster == 0 && role == 1);
#else
    constexpr bool measure = !Persistent;
#endif
    const auto begin = measure ? dsv41_mode_a_profile_tick() : 0;
#if defined(__DAV_CUBE__)
    prime_attention(layers[0].layer.base.mk1, cluster);
#endif
#ifdef __DAV_VEC__
    if (role == 1 && cluster == 0) {
        if constexpr (!Persistent) {
            auto *epoch = pointer<uint32_t>(packet->hc_epoch);
            *epoch = static_cast<uint32_t>(__builtin_cce_ld_dev(pointer<uint32_t>(packet->hc_notice), 0)) /
                     hc_overlap::CreditsPerEpoch + 1;
            dcci(epoch, SINGLE_CACHE_LINE);
        }
    }
    if (role == 2 && cluster >= 12 && cluster < 19) {
        const int offset = (cluster - 12) * 16;
        auto *src = pointer<uint32_t>(packet->epoch_source) + offset;
        auto *dst = pointer<uint32_t>(packet->epoch_snapshot) + offset;
        const auto value = static_cast<uint32_t>(__builtin_cce_ld_dev(src, 0));
        __builtin_cce_st_dev(value, dst, 0);
    }
    if (role == 2 && cluster < 12) {
        auto *epochs = pointer<int32_t>(packet->epoch_source);
        constexpr int source_layers[] = {2, 8, 14, 20, 24, 28, 32, 36};
        if (cluster < 8) {
            dcci(epochs + 16, SINGLE_CACHE_LINE);
            auto *source = pointer<dsv41::aux::SourceArgs>(layers[source_layers[cluster]].source);
            source->fine.epoch = source->coarse.epoch = epochs[16] + cluster;
            dcci(&source->fine, SINGLE_CACHE_LINE);
            dcci(&source->coarse.epoch, SINGLE_CACHE_LINE);
        } else if (cluster == 10) {
            dcci(epochs + 48, SINGLE_CACHE_LINE);
            auto *head = pointer<dsv41::aux::LmHeadArgs>(packet->head);
            head->mesh.epoch = epochs[48];
            dcci(&head->mesh, SINGLE_CACHE_LINE);
        } else if (cluster == 11 && packet->draft) {
            dcci(epochs + 96, SINGLE_CACHE_LINE);
            auto *draft = pointer<DraftArgs>(packet->draft);
            dcci(&draft->main.epoch, SINGLE_CACHE_LINE);
            ++draft->main.epoch;
            draft->main.phase = (draft->main.epoch - 1) % 2;
            dcci(&draft->main, SINGLE_CACHE_LINE);
            auto *markov = pointer<dsv41::aux::MarkovArgs>(draft->markov);
            markov->mesh.epoch = epochs[96];
            dcci(&markov->mesh, SINGLE_CACHE_LINE);
        }
    }
#endif
    dsv41::aux::cycle_prepare<Persistent>(packet->prepare, packet->embed, packet->identity, cluster, role);
    uint32_t hc_epoch;
    if constexpr (Persistent) {
        // Hardware credits from the previous cycle retired at the dispatch
        // join. Layer zero cannot add new credits before its prepare join.
        const auto notice = static_cast<uint32_t>(__builtin_cce_ld_dev(pointer<uint32_t>(packet->hc_notice), 0));
        hc_epoch = notice / hc_overlap::CreditsPerEpoch + 1;
    } else {
        auto *epoch_address = pointer<uint32_t>(packet->hc_epoch);
        dcci(epoch_address, SINGLE_CACHE_LINE);
        hc_epoch = *epoch_address;
    }
    const auto prepared = measure ? dsv41_mode_a_profile_tick() : 0;
    uint32_t upload_ticket = 0;
#ifdef __DAV_CUBE__
    if (upload_flag) {
        const auto &commit = *pointer<const dsv41::aux::CommitArgs>(packet->commit);
        auto *position = pointer<uint32_t>(commit.state) + 2;
        if constexpr (Persistent) {
            upload_ticket = static_cast<uint32_t>(__builtin_cce_ld_dev(position, 0)) + 1;
        } else {
            dcci(position, SINGLE_CACHE_LINE);
            upload_ticket = *position + 1;
        }
    }
#endif
    uint64_t source = 0, engram = 0, taps = 0, engram_lookup = 0, engram_projection = 0;
    TargetPhaseTimes timing{};
    auto *profile = decode_receipt && cluster == 0 && role == 1 ? &timing : nullptr;
#ifdef __DAV_VEC__
    // Cycle preparation retires the AIV writers of this immutable snapshot.
    auto* engram_epoch_word = pointer<uint32_t>(packet->epoch_snapshot) + 32;
    const uint32_t engram_epoch = __builtin_cce_ld_dev(engram_epoch_word, 0);
#else
    constexpr uint32_t engram_epoch = 0;  // Cubes participate only in the joins.
#endif
#pragma clang loop unroll(disable)
    for (uint32_t i = 0; i < 40; ++i) {
        const auto &layer = layers[i];
        const bool primed = i == 0 || layer.engram;
        if (layer.engram) {
            const auto start = measure ? dsv41_mode_a_profile_tick() : 0;
#if defined(__DAV_CUBE__)
            prime_attention(layer.layer.base.mk1, cluster);
#endif
            const auto &engram_args = *pointer<const dsv41::aux::EngramArgs>(layer.engram);
            if constexpr (Persistent) {
                if (layer.layer.base.prepare_input) dsv41::aux::run_engram<true>(engram_args, engram_epoch + engram_args.bank);
                else dsv41::aux::run_engram(engram_args, engram_epoch + engram_args.bank);
            } else {
                dsv41::aux::run_engram(engram_args, engram_epoch + engram_args.bank);
            }
            if (measure) engram += dsv41_mode_a_profile_tick() - start;
        }
        Lookahead ahead{};
        if (i == 0 || i == 13) {
            const auto &input = *pointer<const dsv41::aux::EngramArgs>(layers[i + 1].engram);
            ahead = {input.lookup, input.quantize, input.project, static_cast<uint32_t>(input.bank),
                     measure ? &engram_lookup : nullptr,
                     measure ? &engram_projection : nullptr};
            ahead.owned_value_slot = input.owned_value_slot;
            if (i == 0 && upload_flag) {
                ahead.upload_flag = upload_flag;
                ahead.upload_ticket = upload_ticket;
                ahead.upload_fault = input.values.fault;
            }
        } else if (i == 39 && packet->draft) {
            const auto &input = *pointer<const DraftArgs>(packet->draft);
            ahead = {0, input.main_quant, input.main_project};
        }
        const uint64_t next = layer.layer.next_norm ? layers[i + 1].layer.base.mk1 : 0;
        taps += resident_layer<6, 384>(layer.layer, cluster, role, packet->hc_notice, hc_epoch + 2 * i,
            packet->hc_squares, SourceBridge{layer, source, measure}, i < 2 ? 0 : i < 20 ? 2 : 1, layer.tap, next, ahead,
            primed, profile);
    }
    const auto head = measure ? dsv41_mode_a_profile_tick() : 0;
    target_head_with_draft(*pointer<const dsv41::aux::LmHeadArgs>(packet->head), packet->head_slabs,
                           packet->draft, cluster, role);
    const auto sampled = measure ? dsv41_mode_a_profile_tick() : 0;
    if (packet->acceptance) {
        dsv41::aux::run_accept(*pointer<const dsv41::aux::AcceptArgs>(packet->acceptance), cluster, role,
                               DraftDuringAccept{packet->draft});
    }
    const auto accepted = measure ? dsv41_mode_a_profile_tick() : 0;
    uint64_t draft = 0, draft_lm = 0, markov = 0, draft_context = 0;
    if (packet->draft)
        run_draft(*pointer<const DraftArgs>(packet->draft), cluster, role, draft, draft_lm, markov, draft_context,
                  packet->hc_notice, hc_epoch + 80, packet->hc_squares);
    const auto before_commit = measure ? dsv41_mode_a_profile_tick() : 0;
    if (packet->commit)
        dsv41::aux::commit_cycle(*pointer<const dsv41::aux::CommitArgs>(packet->commit), cluster, role);
    const auto finish = measure ? dsv41_mode_a_profile_tick() : 0;
#ifdef __DAV_VEC__
    if (decode_receipt && packet->commit && cluster == 0 && role == 1) {
        write_decode_receipt(*pointer<const dsv41::aux::CommitArgs>(packet->commit),
                             pointer<DecodeReceipt>(decode_receipt), begin, finish, timing,
                             head - prepared - source - engram - taps, source, draft - draft_context,
                             accepted - head + finish - before_commit + draft_lm + markov);
    }
#endif
    // The persistent caller uses the compact receipt and joins before
    // advancing the epoch. Per-lane timing is needed by standalone replay.
    if constexpr (Persistent) return;
    out[0] = begin;
    out[1] = finish;
    out[2] = 3 * cluster + role + 1;
    out[3] = prepared - begin;
    out[4] = head - prepared - source - engram - taps;
    out[5] = source;
    out[6] = engram;
    out[7] = taps;
    out[8] = sampled - head;
    out[9] = (accepted - sampled) + (finish - before_commit);
    out[10] = draft;
    out[11] = draft_lm;
    out[12] = markov;
    out[13] = draft_context;
    out[14] = engram_lookup;
    out[15] = engram_projection;
    dcci(out, SINGLE_CACHE_LINE);
    dcci(out + 8, SINGLE_CACHE_LINE);
    dsb(DSB_DDR);
}
} // namespace resident
#endif
