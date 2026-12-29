// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// One packed native Draft layer per HBG dispatch.
#define ASC_K7_TAIL_COMMON_ONLY
#define ASC_K7_DRAFT_NATIVE
#include "asc_k7_tail_front_tp8.cpp"
#undef ASC_K7_DRAFT_NATIVE
#undef ASC_K7_TAIL_COMMON_ONLY

#pragma clang section rodata=".text.asc_k7.rodata"
#if defined(__DAV_VEC__)
#define GlobalTensor AscK7GlobalTensor
#endif
#include "draft_moe_leaf.cpp"
#undef GlobalTensor
#pragma clang section rodata=""
#undef mk2_fused
#undef grouped_w13
#undef track3
#undef DSV41_MOE_DRAFT_LEAF

namespace {
using namespace asc_k7_tail;

__aicore__ inline void run_layer(const __gm__ EnginePacket& engine, __gm__ AscK7StepCarry* carry,
                                 Worker w, int layer) {
    if (carry->hc_failed || carry->draft_mode != kDraftPropose)
        return;
    const auto& packet = bind<DraftTailPacket>(engine.draft_addr);
    if (capture_fault(packet, carry, w))
        return;
    const auto* layers = dsv41::aux::pointer<const DraftLayerPacket>(packet.draft_layers);
    const auto& current = layers[layer];
    const auto& attn = bind<DraftAttentionBinding>(current.attention);
    const auto& h1 = bind<dsv41_k7::runtime::DraftCollectiveBinding>(current.moe_collective);
    // The production binder uses MLA v9's packed operand handoff. That path
    // has one local OperandReady per cluster instead of a SYNC_AIC_FLAG.
    const bool feeds_next_attention = layer + 1 < kDraftLayers;
    if (!attn.mla_v9 || !h1.streamed ||
        (feeds_next_attention && (!h1.next_attention || !h1.next_attention_packed || !h1.layout.normalize)) ||
        (!feeds_next_attention && h1.next_attention)) {
        fail(carry, w, kBadPacket);
        return;
    }
    const auto epoch = static_cast<uint32_t>(
        __builtin_cce_ld_dev(dsv41::aux::pointer<uint32_t>(attn.hc_epoch), 0)) + 2 * layer;
    __gm__ bfloat16_t* wire = nullptr;
#if defined(__DAV_CUBE__)
    wire = hc640::wire(attn.mesh_post, epoch);
#elif defined(__DAV_VEC__)
    if (layer != 0 && w.role == 1)
        set_intra_block(PIPE_S, hc640::OperandReady);
#endif
    // Every Cube loads its QA/HC and QB suffix in this invocation. GM carries
    // the activation and its scale rows from Context or the previous H1.
    reuse_mla::run(attn, layer, w.cluster, w.role, epoch, wire, false);
    if (dsv41::aux::pointer<int64_t>(attn.mesh_post)[16] == 1)
        hc640::publish_attn_wire(w.cluster);
    else
        resident::release_wire();

    const EngineStages stages{packet.fault};
    stages.collective(current.attention_collective, 2 * layer, w.cluster, w.role, nullptr);
    if (capture_fault(packet, carry, w))
        return;
    stages.moe(current.moe, layer, w.cluster, w.role);

    // Keep the native V-side H1 packet intact to retain the GM carry and the
    // D2 fused head norm. On Cube retire only, without the native next-layer
    // or next-head L1 prime.
#if defined(__DAV_VEC__)
    stages.collective(current.moe_collective, 2 * layer + 1, w.cluster, w.role, nullptr, 0);
#else
    hc640::retire(w.role, false, packet.fault);
#endif
    const bool failed = capture_fault(packet, carry, w);
#if defined(__DAV_CUBE__)
    if (!failed && feeds_next_attention)
        wait_intra_block(PIPE_S, hc640::OperandReady);
#else
    (void)failed;
#endif
}
} // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    if (asc_k7_tail::valid_grid(args)) {
        auto* handles = asc_k7_handles(args);
        auto* carry = asc_k7_carry(args);
        const auto layer = args[2];
        if (layer >= 0 && layer < dsv41_k7::kDraftLayers)
            run_layer(dsv41_k7::draft::bind<dsv41_k7::EnginePacket>(handles[0]), carry,
                      asc_k7_tail::worker(args), static_cast<int>(layer));
        else
            trap();
    }
    asc_k7_exit_fence();
}
