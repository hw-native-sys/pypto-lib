// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include <stdint.h>

namespace optionb {
struct LayerPacket {
    uint64_t mk1;
    uint64_t mk2;
    uint64_t attention_hc;
    uint64_t ffn_hc;
    uint64_t attention_send;
    uint64_t attention_post;
    uint64_t moe_send;
    uint64_t moe_post;
    uint64_t prepare_input;
};
struct SegmentPacket {
    uint64_t layers;
    uint64_t receipts;
    uint32_t version;
    uint32_t count;
};
static_assert(sizeof(LayerPacket) == 72 && sizeof(SegmentPacket) == 24);
}  // namespace optionb

#ifdef __CCE_AICORE__
#include "kernels/mxfp8_projection_m16.hpp"
#include "optionb_native_hc.hpp"
#include "optionb_native_prepare.hpp"
#define MK2_NATIVE
#include "kernels/mk2_moe_resident.hpp"
#undef MK2_NATIVE
#define DSPARK_MK1 1
#include "kernels/mk1_attn_resident.hpp"

namespace optionb {
template <typename T>
__aicore__ inline __gm__ T *mesh_data(__gm__ int64_t *args, int index)
{
    return reinterpret_cast<__gm__ T *>(args[index]);
}
}  // namespace optionb

#define OPTIONB_FAST
#define OPTIONB_DEVICE_EPOCH
#define OPTIONB_SPLIT_AIV
#define OPTIONB_WIDE_SEND
#define OPTIONB_SKIP_DCCI
#define OPTIONB_SEND_SHARDS
#define OPTIONB_BULK
#define get_block_idx(args) get_block_idx()
#define get_block_num(args) get_block_num()
#ifdef __DAV_VEC__
#define kernel_entry optionb_mesh_sender
#include "optionb_native_mesh_send.hpp"
#undef kernel_entry
#include "optionb_native_mesh_post.hpp"
#endif
#undef get_block_idx
#undef get_block_num

namespace optionb {
__aicore__ inline void join()
{
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    pto::SYNCALL<pto::SyncCoreType::Mix>();
}

__aicore__ __attribute__((noinline)) void mesh(uint64_t send, uint64_t post, int cluster, int role)
{
#ifdef __DAV_VEC__
    if (role == 2 && cluster < 14)
        optionb_mesh_sender(reinterpret_cast<__gm__ int64_t *>(send));
    dsv41::comm::post_and_collapse(reinterpret_cast<__gm__ int64_t *>(post), role, nullptr);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
#endif
    join();
}


struct LayerTicks {
    uint64_t attention;
    uint64_t moe;
    uint64_t hc;
    uint64_t mesh;
};

struct TargetMoe {
    __aicore__ inline void operator()(__gm__ int64_t *packet, int cluster, int role) const
    {
        dsv41::mk2::run_optionb_mk2(packet, cluster, role);
    }
};

template <typename Attention, typename Moe = TargetMoe>
__aicore__ inline LayerTicks run_layer(const __gm__ LayerPacket &layer, int cluster, int role,
                                       const Attention &attention, const Moe &moe = Moe{}, int rows = 6)
{
    const uint64_t begin = get_sys_cnt();
    if (layer.prepare_input) {
#ifdef __DAV_VEC__
        if (role == 1 && cluster < rows) {
            optionb_prepare::run(reinterpret_cast<__gm__ const uint64_t *>(layer.prepare_input), cluster);
        }
#endif
        join();
    }
    hc_projection(*reinterpret_cast<__gm__ const HcProjectionPacket *>(layer.attention_hc), cluster, role);
    const uint64_t attn_hc = get_sys_cnt();
    attention(layer.mk1, cluster);
    join();
    const uint64_t attn_done = get_sys_cnt();
    mesh(layer.attention_send, layer.attention_post, cluster, role);
    const uint64_t moe_start = get_sys_cnt();
    hc_projection(*reinterpret_cast<__gm__ const HcProjectionPacket *>(layer.ffn_hc), cluster, role);
    const uint64_t moe_hc = get_sys_cnt();
    moe(reinterpret_cast<__gm__ int64_t *>(layer.mk2), cluster, role);
    join();
    const uint64_t moe_done = get_sys_cnt();
    mesh(layer.moe_send, layer.moe_post, cluster, role);
    return {attn_done - attn_hc, moe_done - moe_hc, (attn_hc - begin) + (moe_hc - moe_start),
            (moe_start - attn_done) + (static_cast<uint64_t>(get_sys_cnt()) - moe_done)};
}

struct FullAttention {
    __aicore__ inline void operator()(uint64_t packet, int cluster) const
    {
        dsv41::run_mk1_full(reinterpret_cast<__gm__ const int64_t *>(packet), cluster);
    }
};

__aicore__ __attribute__((noinline)) void run_segment(__gm__ const SegmentPacket *packet, int cluster, int role)
{
    if (packet->version != 2 || packet->count == 0 || packet->count > 40) return;
    const auto *layers = reinterpret_cast<__gm__ const LayerPacket *>(packet->layers);
    auto *receipt = reinterpret_cast<__gm__ uint64_t *>(packet->receipts) + 8 * (3 * cluster + role);
    const auto started = get_sys_cnt();
    uint64_t mk1_ticks = 0;
    uint64_t mk2_ticks = 0;
    uint64_t hc_ticks = 0;
    uint64_t mesh_ticks = 0;
#pragma clang loop unroll(disable)
    for (uint32_t i = 0; i < packet->count; ++i) {
        const auto &layer = layers[i];
        const auto ticks = run_layer(layer, cluster, role, FullAttention{});
        hc_ticks += ticks.hc;
        mk1_ticks += ticks.attention;
        mk2_ticks += ticks.moe;
        mesh_ticks += ticks.mesh;
    }
    receipt[0] = started;
    receipt[1] = get_sys_cnt();
    receipt[2] = 1 + 3 * cluster + role;
    receipt[3] = mk1_ticks;
    receipt[4] = mk2_ticks;
    receipt[5] = mesh_ticks;
    receipt[6] = hc_ticks;
    receipt[7] = packet->count;
    dcci(receipt, SINGLE_CACHE_LINE);
    dsb(DSB_DDR);
}
}  // namespace optionb
#endif
