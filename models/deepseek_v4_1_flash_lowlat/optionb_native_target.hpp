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
    LayerPacket layer;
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
};

static_assert(sizeof(TargetLayer) == 112 && sizeof(TargetPacket) == 96);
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

struct SourceAttention {
    const __gm__ TargetLayer &layer;
    uint64_t &source_ticks;

    __aicore__ inline void operator()(uint64_t packet, int cluster) const
    {
        const auto *desc = pointer<const int64_t>(packet);
        dsv41::run_mk1_front(desc, cluster);
        join();
        const auto started = get_sys_cnt();
#ifdef __DAV_CUBE__
        index_project::optionb_index_project(pointer<int64_t>(layer.source_query));
        index_score::optionb_index_score(pointer<int64_t>(layer.source_score));
#endif
        join();
        dsv41::aux::run_source_layer(*pointer<const dsv41::aux::SourceArgs>(layer.source));
        source_ticks += get_sys_cnt() - started;

        const auto *window = pointer<const Tensor>(desc[24]);
        const auto *compressed = pointer<const Tensor>(desc[43]);
        dcci(window, SINGLE_CACHE_LINE);
        dcci(compressed, SINGLE_CACHE_LINE);
        const int64_t attention[] = {
            desc[25], desc[24], desc[40], desc[41], desc[42], desc[43], desc[44], desc[26], desc[27],
            desc[28], desc[29], desc[21], desc[22], 6, 8, 16,
            window->shapes[window->ndims - 2], compressed->shapes[compressed->ndims - 2], 0
        };
#ifdef __DAV_VEC__
        if (get_subblockid() == 0)
#endif
        mk1_stage_attend::run({attention, cluster, 32});
        join();

        // Wave 21A's packed Full suffix stores distinct query and output
        // descriptor lists. Read the Back list from its dedicated GM packet.
        dsv41::run_mk1_back(pointer<const int64_t>(desc[45]), cluster);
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
        auto *src = pointer<int32_t>(packet->epoch_source);
        auto *dst = pointer<int32_t>(packet->epoch_snapshot);
        for (int i = 0; i < 7; ++i) {
            dcci(src + i * 16, SINGLE_CACHE_LINE);
            dst[i * 16] = src[i * 16];
            dcci(dst + i * 16, SINGLE_CACHE_LINE);
        }
        uint32_t source_epoch = dst[16];
        for (int layer = 0; layer < 40; ++layer) {
            if (layers[layer].source) {
                auto *source = pointer<dsv41::aux::SourceArgs>(layers[layer].source);
                source->fine.epoch = source_epoch;
                source->coarse.epoch = source_epoch++;
                dcci(&source->fine, SINGLE_CACHE_LINE);
                dcci(&source->coarse.epoch, SINGLE_CACHE_LINE);
            }
            if (layers[layer].engram) {
                auto *engram = pointer<dsv41::aux::EngramArgs>(layers[layer].engram);
                const auto epoch = dst[32] + engram->bank;
                engram->values.epoch = engram->statistics.epoch = epoch;
                engram->values.phase = engram->statistics.phase = (epoch - 1) % 2;
                dcci(&engram->values, SINGLE_CACHE_LINE);
                dcci(&engram->statistics.epoch, SINGLE_CACHE_LINE);
            }
        }
        auto *head = pointer<dsv41::aux::LmHeadArgs>(packet->head);
        head->mesh.epoch = dst[48];
        dcci(&head->mesh, SINGLE_CACHE_LINE);
        if (packet->draft) {
            auto *draft = pointer<DraftArgs>(packet->draft);
            draft->main.epoch = dst[64];
            draft->main.phase = (dst[64] - 1) % 2;
            dcci(&draft->main, SINGLE_CACHE_LINE);
            auto *markov = pointer<dsv41::aux::MarkovArgs>(draft->markov);
            markov->mesh.epoch = dst[96];
            dcci(&markov->mesh, SINGLE_CACHE_LINE);
        }
    }
#endif
    dsv41::aux::cycle_prepare(packet->prepare, packet->embed, packet->identity, cluster, role);
    const auto prepared = get_sys_cnt();
    uint64_t source = 0, engram = 0, layers_time = 0, taps = 0;
#pragma clang loop unroll(disable)
    for (uint32_t i = 0; i < 40; ++i) {
        const auto &layer = layers[i];
        const auto side = get_sys_cnt();
        if (layer.engram) {
            dsv41::aux::run_engram(*pointer<const dsv41::aux::EngramArgs>(layer.engram));
            engram += get_sys_cnt() - side;
        }
        if (layer.tap) {
            dsv41::aux::capture_tap(layer.tap, cluster, role);
            taps += get_sys_cnt() - side;
        }
        const auto start = get_sys_cnt();
        if (layer.source) run_layer(layer.layer, cluster, role, SourceAttention{layer, source});
        else run_layer(layer.layer, cluster, role, FullAttention{});
        layers_time += get_sys_cnt() - start;
    }
    const auto head = get_sys_cnt();
    dsv41::aux::run_lm_head(*pointer<const dsv41::aux::LmHeadArgs>(packet->head));
    const auto sampled = get_sys_cnt();
    if (packet->acceptance)
        dsv41::aux::run_accept(*pointer<const dsv41::aux::AcceptArgs>(packet->acceptance), cluster, role);
    const auto accepted = get_sys_cnt();
    uint64_t draft = 0, draft_lm = 0, markov = 0;
    if (packet->draft)
        run_draft(*pointer<const DraftArgs>(packet->draft), cluster, role, draft, draft_lm, markov);
    const auto before_commit = get_sys_cnt();
    if (packet->commit)
        dsv41::aux::commit_cycle(*pointer<const dsv41::aux::CommitArgs>(packet->commit), cluster, role);
    const auto finish = get_sys_cnt();
    out[0] = begin;
    out[1] = finish;
    out[2] = 3 * cluster + role + 1;
    out[3] = prepared - begin;
    out[4] = layers_time - source;
    out[5] = source;
    out[6] = engram;
    out[7] = taps;
    out[8] = sampled - head;
    out[9] = (accepted - sampled) + (finish - before_commit);
    out[10] = draft;
    out[11] = draft_lm;
    out[12] = markov;
    dcci(out, SINGLE_CACHE_LINE);
    dcci(out + 8, SINGLE_CACHE_LINE);
    dsb(DSB_DDR);
}
} // namespace optionb
#endif
