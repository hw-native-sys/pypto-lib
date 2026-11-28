// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "optionb_native_device.hpp"

namespace optionb {
constexpr uint32_t TargetVersion = 3;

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
};

static_assert(sizeof(TargetLayer) == 128 && sizeof(TargetPacket) == 120);
} // namespace optionb

#ifdef __CCE_AICORE__
#include "kernels/mk_aux_source_layer_resident.hpp"
#include "kernels/mk_aux_lm_head_resident.hpp"
#include "kernels/mk_aux_engram_resident.hpp"
#include "kernels/mk_aux_accept_resident.hpp"
#include "optionb_native_draft.hpp"

namespace optionb {
using dsv41::aux::pointer;

#ifdef __DAV_CUBE__
#define get_block_idx(args) get_block_idx()
#define get_block_num(args) get_block_num()
namespace index_project {
using ::dsv41::GM;
#define kernel_entry optionb_index_project
#include "kernels/mxfp8_projection_m16.cpp"
#undef kernel_entry
}
namespace index_score {
#define kernel_entry optionb_index_score
#include "kernels/bf16_proj_fast.cpp"
#undef kernel_entry
}
#undef get_block_idx
#undef get_block_num
#endif

struct SourceBridge {
    const __gm__ TargetLayer &layer;
    uint64_t &source_ticks;

    __aicore__ inline void operator()() const
    {
        if (!layer.source) return;
        const auto started = get_sys_cnt();
#ifdef __DAV_CUBE__
        index_project::optionb_index_project(pointer<int64_t>(layer.source_query));
        index_score::optionb_index_score(pointer<int64_t>(layer.source_score));
#endif
        join();
        dsv41::aux::run_source_layer(*pointer<const dsv41::aux::SourceArgs>(layer.source));
        source_ticks += get_sys_cnt() - started;
    }
};

__aicore__ __attribute__((noinline)) void run_target(const __gm__ TargetPacket *packet, int cluster, int role)
{
    if (packet->prefix.count != 40) return;
    auto *layers = pointer<const TargetLayer>(packet->prefix.layers);
    auto *out = pointer<uint64_t>(packet->prefix.receipts) + (3 * cluster + role) * 16;
    const auto begin = get_sys_cnt();
#ifdef __DAV_VEC__
    if (role == 1 && cluster == 0) {
        auto *epoch = pointer<uint32_t>(packet->hc_epoch);
        *epoch = static_cast<uint32_t>(__builtin_cce_ld_dev(pointer<uint32_t>(packet->hc_notice), 0)) /
                 hc_overlap::CreditsPerEpoch + 1;
        dcci(epoch, SINGLE_CACHE_LINE);
        auto *src = pointer<int32_t>(packet->epoch_source);
        auto *dst = pointer<int32_t>(packet->epoch_snapshot);
        for (int i = 0; i < 7; ++i) {
            dcci(src + i * 16, SINGLE_CACHE_LINE);
            dst[i * 16] = src[i * 16];
            dcci(dst + i * 16, SINGLE_CACHE_LINE);
        }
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
        } else if (cluster < 10) {
            dcci(epochs + 32, SINGLE_CACHE_LINE);
            const uint32_t bank = cluster - 8;
            auto *engram = pointer<dsv41::aux::EngramArgs>(layers[bank ? 14 : 1].engram);
            const uint32_t epoch = epochs[32] + bank;
            engram->values.epoch = engram->statistics.epoch = epoch;
            engram->values.phase = engram->statistics.phase = (epoch - 1) % 2;
            dcci(&engram->values, SINGLE_CACHE_LINE);
            dcci(&engram->statistics.epoch, SINGLE_CACHE_LINE);
        } else if (cluster == 10) {
            dcci(epochs + 48, SINGLE_CACHE_LINE);
            auto *head = pointer<dsv41::aux::LmHeadArgs>(packet->head);
            head->mesh.epoch = epochs[48];
            dcci(&head->mesh, SINGLE_CACHE_LINE);
        } else if (packet->draft) {
            dcci(epochs + 64, SINGLE_CACHE_LINE);
            dcci(epochs + 96, SINGLE_CACHE_LINE);
            auto *draft = pointer<DraftArgs>(packet->draft);
            draft->main.epoch = epochs[64];
            draft->main.phase = (epochs[64] - 1) % 2;
            dcci(&draft->main, SINGLE_CACHE_LINE);
            auto *markov = pointer<dsv41::aux::MarkovArgs>(draft->markov);
            markov->mesh.epoch = epochs[96];
            dcci(&markov->mesh, SINGLE_CACHE_LINE);
        }
    }
#endif
    dsv41::aux::cycle_prepare(packet->prepare, packet->embed, packet->identity, cluster, role);
    auto *epoch_address = pointer<uint32_t>(packet->hc_epoch);
    dcci(epoch_address, SINGLE_CACHE_LINE);
    const uint32_t hc_epoch = *epoch_address;
    const auto prepared = get_sys_cnt();
    uint64_t source = 0, engram = 0, taps = 0, engram_lookup = 0, engram_projection = 0;
#pragma clang loop unroll(disable)
    for (uint32_t i = 0; i < 40; ++i) {
        const auto &layer = layers[i];
        if (layer.engram) {
            const auto start = get_sys_cnt();
            dsv41::aux::run_engram(*pointer<const dsv41::aux::EngramArgs>(layer.engram));
            engram += get_sys_cnt() - start;
        }
        Lookahead ahead{};
        if (i == 0 || i == 13) {
            const auto &input = *pointer<const dsv41::aux::EngramArgs>(layers[i + 1].engram);
            ahead = {input.lookup, input.quantize, input.project, static_cast<uint32_t>(input.bank),
                     &engram_lookup, &engram_projection};
        } else if (i == 39 && packet->draft) {
            const auto &input = *pointer<const DraftArgs>(packet->draft);
            ahead = {0, input.main_quant, input.main_project};
        }
        const uint64_t next = layer.layer.next_norm ? layers[i + 1].layer.base.mk1 : 0;
        taps += resident_layer<6, 384>(layer.layer, cluster, role, packet->hc_notice, hc_epoch + 2 * i,
                                          packet->hc_squares, SourceBridge{layer, source}, i < 2 ? 0 : i < 20 ? 2 : 1, layer.tap, next, ahead);
    }
    const auto head = get_sys_cnt();
    dsv41::aux::run_lm_head(*pointer<const dsv41::aux::LmHeadArgs>(packet->head));
    const auto sampled = get_sys_cnt();
    if (packet->acceptance)
        dsv41::aux::run_accept(*pointer<const dsv41::aux::AcceptArgs>(packet->acceptance), cluster, role);
    const auto accepted = get_sys_cnt();
    uint64_t draft = 0, draft_lm = 0, markov = 0, draft_context = 0;
    if (packet->draft)
        run_draft(*pointer<const DraftArgs>(packet->draft), cluster, role, draft, draft_lm, markov, draft_context,
                  packet->hc_notice, hc_epoch + 80, packet->hc_squares);
    const auto before_commit = get_sys_cnt();
    if (packet->commit)
        dsv41::aux::commit_cycle(*pointer<const dsv41::aux::CommitArgs>(packet->commit), cluster, role);
    const auto finish = get_sys_cnt();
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
} // namespace optionb
#endif
