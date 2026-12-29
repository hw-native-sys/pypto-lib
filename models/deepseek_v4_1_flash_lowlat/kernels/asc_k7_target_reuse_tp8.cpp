// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#define DSV41_PROFILE_MODE 0
#define DSPARK_TIMING_OFF 1
#define DSV41_K7_RESIDENT

// Source and SWA share the same native stage sequence and a separate image from Reuse.
#define DSV41_MOE_TARGET_LEAF
#define run_markov_k7 __attribute__((internal_linkage)) run_markov_k7
#define target_prepare __attribute__((internal_linkage)) target_prepare
#define prepare_layer_lookup __attribute__((internal_linkage)) prepare_layer_lookup
#define prepare_layer_projection __attribute__((internal_linkage, noinline)) prepare_layer_projection
#define finish_layer __attribute__((internal_linkage)) finish_layer
#if defined(ASC_K7_TARGET_SOURCE)
#define target_reuse_attention __attribute__((internal_linkage)) target_reuse_attention
#else
#define target_attention __attribute__((internal_linkage)) target_attention
#define target_attention_v1 __attribute__((internal_linkage)) target_attention_v1
#define target_onehop_attention __attribute__((internal_linkage)) target_onehop_attention
#endif

// Keep native read-only tables in the .text payload that Simpler uploads.
#pragma clang section rodata=".text.asc_k7.rodata"
#include "asc_k7_tensor.hpp"
#if defined(__DAV_VEC__)
#define GlobalTensor AscK7GlobalTensor
#endif

// The native headers serve several standalone kernels. Give their leaf
// entry points local linkage so unused implementations are omitted here.
namespace dsv41::aux {
#if defined(__DAV_VEC__)
struct Mesh;
struct VocabWinner;
__aicore__ __attribute__((internal_linkage)) void send_aux_rows(
    __gm__ uint32_t*, __gm__ uint32_t*, __gm__ int32_t*, uint32_t, int, int, int, int);
__aicore__ __attribute__((internal_linkage)) bool wait_aux_peer(const __gm__ Mesh&, int, int, int);
__aicore__ __attribute__((internal_linkage)) unsigned available_vocab_peers(const __gm__ Mesh&, int, int);
__aicore__ __attribute__((internal_linkage)) void send_markov_winner(const __gm__ Mesh&, VocabWinner, int, int);
__aicore__ __attribute__((internal_linkage)) VocabWinner receive_markov_word(const __gm__ Mesh&, VocabWinner, int);
#else
__aicore__ __attribute__((internal_linkage)) uint32_t wait_markov_ready(__gm__ uint64_t*, uint32_t, __gm__ uint32_t*);
#endif
}

#if defined(__DAV_VEC__)
namespace resident_state::prepare_impl {
extern "C" __aicore__ __attribute__((internal_linkage)) void resident_prepare_state(__gm__ int64_t*);
}
namespace resident_state::accept_impl {
extern "C" __aicore__ __attribute__((internal_linkage)) void resident_accept(__gm__ int64_t*);
}
namespace resident_prepare {
__aicore__ __attribute__((internal_linkage)) void finish_collapsed(__gm__ float*, __gm__ float*, int);
}
namespace mk2_routed_up {
__aicore__ __attribute__((internal_linkage)) void nz_up_load_pair(__gm__ uint8_t*, int, int);
}
namespace dsv41_k7::runtime::reuse {
struct View;
__aicore__ __attribute__((internal_linkage)) void quantize_oa(const View&, int);
}
#endif

namespace dsv41_k7::runtime {
class TargetTrace;
__aicore__ __attribute__((internal_linkage)) void target_onehop_project(uint64_t, int, bool, TargetTrace&);
}
namespace dsv41_k7::draft {
struct HeadPacket;
__aicore__ __attribute__((internal_linkage)) void run_head_k7(const __gm__ HeadPacket&, int, int);
}

#include "runtime/native_k7_layers.cpp"
#if !defined(ASC_K7_TARGET_SOURCE)
#include "asc_k7_tail_ahead.hpp"
#endif
#undef GlobalTensor
#pragma clang section rodata=""

#if defined(STREAM_HANDOFF) && STREAM_HANDOFF
#error "The per-layer HBG path owns the Reuse entry and exit receipts."
#endif

#undef prepare_layer_lookup
#undef prepare_layer_projection
#undef finish_layer

namespace dsv41_k7::runtime {
__aicore__ inline bool draft_hc80_overlap(uint64_t address) {
#if !defined(ASC_K7_TARGET_SOURCE)
    using namespace dsv41::aux;
    using namespace dsv41_k7::draft;
    if (!address) return false;
    const auto& packet = *pointer<const DraftTailPacket>(address);
    if (packet.version != kDraftTailAbi || !packet.draft_layers || !packet.draft_context ||
        !packet.target_head || !packet.commit) return false;
    const auto& head = *pointer<const HeadPacket>(packet.target_head);
    const auto& first = *pointer<const DraftLayerPacket>(packet.draft_layers);
    return head.weight_layout == kHeadKPanels && head.weights && first.attention &&
        pointer<const DraftAttentionBinding>(first.attention)->mla_v9;
#else
    return false;
#endif
}

__aicore__ __attribute__((noinline)) inline void draft_target_norm_ahead(uint64_t address, int cluster, int role, TargetTrace&) {
#if !defined(ASC_K7_TARGET_SOURCE)
    using namespace dsv41::aux;
    using namespace dsv41_k7::draft;
    const auto& packet = *pointer<const DraftTailPacket>(address);
    const auto& head_packet = *pointer<const HeadPacket>(packet.target_head);
#if defined(__DAV_VEC__)
    if (role != GlobalTopology::vector_role_v0 || cluster >= kPaddedRows) return;
    lm_rms::mk_aux_lm_rms(pointer<int64_t>(head_packet.norm));
    if (cluster == 0) asc_k7_tail::publish_epochs(packet);
    pto::PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
    dsb(DSB_DDR);
#else
    head::preload_head_k256<head::Schedule::TargetWithTap>(head_packet, cluster);
#endif
#endif
}
} // namespace dsv41_k7::runtime

#include "runtime/engine_leaves.cpp"

#include "intrinsic.h"
#include "asc_k7_hbg_common.hpp"

namespace {
using namespace dsv41_k7;
using namespace dsv41_k7::runtime;

// The stock Simpler Calendar reserves these Mix barrier flags.
// Local flag IDs are compared within a bank. Cube FFTS is a separate namespace.
constexpr int kCalendarVectorToCube = 6;
constexpr int kCalendarCubeToVector = 7;
constexpr int kCalendarCubeBarrier = 8;
static_assert(pto::SYNC_FLAG_ID_MAX == 16 && mk1::InputRmsReady == 10);
static_assert(kCalendarVectorToCube < pto::SYNC_FLAG_ID_MAX &&
              kCalendarCubeToVector < pto::SYNC_FLAG_ID_MAX);
static_assert(kCalendarVectorToCube != mk1::InputRmsReady && kCalendarCubeToVector != mk1::InputRmsReady);
static_assert(kCalendarVectorToCube != Hc80H1Local && kCalendarCubeToVector != Hc80H1Local);
static_assert(mk1::InputRmsReady != Hc80H1Local && mk1::InputRmsReady != HcAsyncNormLocal);
static_assert(pto::SYNC_AIC_FLAG == 11 && kCalendarCubeBarrier != pto::SYNC_AIC_FLAG);

__aicore__ bool accepts_layer(int lid) {
    if (lid < 0 || lid >= kTargetLayers) return false;
#if defined(ASC_K7_TARGET_SOURCE)
    return !reuse_mla(lid);
#else
    return reuse_mla(lid);
#endif
}

template <int Role>
__aicore__ bool run_layer(const __gm__ TargetInputs& inputs, const __gm__ LayerDesc* layers,
                          __gm__ AscK7StepCarry* carry, uint64_t draft, int lid, int cluster) {
    const auto& layer = layers[lid];
    const bool primed = h1_primes_target_layer(lid);
    TargetTrace trace{};
    trace.hc_base = carry->hc_base;

#if defined(ASC_K7_TARGET_SOURCE)
    if (layer.engram_pkt) {
        engram::finish_layer(*reinterpret_cast<const __gm__ engram::LayerPacket*>(layer.engram_pkt));
    }
    if (!primed) {
        target_onehop_attention(layer.attn_hc_pkt, layer.h0_comm_pkt, lid, cluster, Role, trace);
    }
#endif

#if defined(ASC_K7_TARGET_SOURCE)
    const auto& h0 = *reinterpret_cast<const __gm__ TargetOneHop*>(layer.h0_comm_pkt);
    const auto& hc = *reinterpret_cast<const __gm__ TargetOneHopAttention*>(layer.attn_hc_pkt);
    if constexpr (Role == GlobalTopology::vector_role_v1) {
#ifdef __DAV_VEC__
        target_attention_v1(layer.attn_pkt, inputs, lid, cluster, trace, h0.producer_ready,
                            primed, layer.h0_comm_pkt, hc.fresh);
#endif
    } else {
        target_attention(layer.attn_pkt, inputs, lid, cluster, Role, trace, h0.producer_ready,
                         primed, 0, layer.h0_comm_pkt, hc.fresh);
    }
#else
    target_reuse_attention(layer.attn_pkt, layer.h0_comm_pkt, lid, cluster, Role, trace, primed);
#endif

#if defined(__DAV_CUBE__)
    trace.prime_ffn = layer.h1_comm_pkt;
#endif
    const auto h0_fault = target_onehop(layer.h0_comm_pkt, lid, false, cluster, Role, trace, 0,
                                        layer.moe_pkt, layer.h1_comm_pkt);
    const bool owner = cluster == 0 && Role == GlobalTopology::vector_role_v0;
    if (h0_fault & kHcFailedEpoch) {
        if (owner) {
            carry->faults |= h0_fault;
            carry->hc_failed = 1;
            asc_k7_flush_carry(carry);
        }
        return false;
    }

    const int next = lid + 1;
#if defined(ASC_K7_TARGET_SOURCE)
    const uint64_t next_engram = next == kEngramLayers[0] ? layers[next].engram_pkt : 0;
#else
    const uint64_t next_engram = lid == kEngramLayers[1] - 1 ? layers[next].engram_pkt : 0;
#endif
#if defined(__DAV_CUBE__)
    // W2 queues the immutable L1 panels after its last extraction.
    trace.prime_mla = h1_primes_target_layer(next) ? layers[next].attn_pkt : 0;
#endif
    const auto epoch = target_hc_generation(trace.hc_base, lid, true);
    uint32_t active_u;
#if defined(__DAV_VEC__)
    if constexpr (Role == GlobalTopology::vector_role_v1) {
        active_u = run_target_moe_bound_v1(layer.moe_pkt, cluster, trace, 0, epoch, lid, layer.h1_comm_pkt, next_engram);
    } else
#endif
    {
        active_u = run_target_moe_bound(layer.moe_pkt, cluster, Role, trace, 0, epoch, 0, lid,
                                        layer.h1_comm_pkt, next_engram);
    }

#if defined(ASC_K7_TARGET_SOURCE)
    constexpr uint64_t tail = 0;
#else
    const uint64_t tail = next == kTargetLayers ? draft : 0;
#endif
#if defined(__DAV_CUBE__)
    if (next_engram) {
        engram::prepare_layer_projection(*reinterpret_cast<const __gm__ engram::LayerPacket*>(next_engram));
    }
    if (draft_hc80_overlap(tail)) draft_target_norm_ahead(tail, cluster, Role, trace);
#endif
    const auto h1_fault = target_onehop(layer.h1_comm_pkt, lid, true, cluster, Role, trace, 0, 0, 0, tail);
    if (owner) {
        carry->active_u_sum += active_u;
        carry->faults |= h0_fault | h1_fault;
        if (active_u == 0 || active_u > kStepRows * kTargetTopK) carry->faults |= kBadRouteCount;
        carry->hc_fused_hits += (h0_fault == 0) + (h1_fault == 0);
        carry->hc_failed = (h1_fault & kHcFailedEpoch) != 0;
        if (tail && h1_fault == 0) carry->target_norm_ready = draft_hc80_overlap(tail);
        asc_k7_flush_carry(carry);
    }
    // Let the successor's attention MTE2 consume the native H1 FIX receipt.
    // H1 has already queued the MTE3 waits that protect the outgoing UB reads.
    const auto& h1 = *reinterpret_cast<const __gm__ TargetOneHop*>(layer.h1_comm_pkt);
    return h1_fault == 0 && h1.carry_z;
}
}  // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    const int cluster = get_block_idx(args);
#if defined(__DAV_VEC__)
    const int role = 1 + get_sub_block_id(args);
    const bool role_matches = role == 1 + get_subblockid();
#else
    const bool role_matches = true;
#endif
    if (get_block_num(args) != kNumClusters || cluster != get_block_idx() || !role_matches) {
        asc_k7_exit_fence();
        trap();
        return;
    }

    const auto handles = asc_k7_handles(args);
    auto* carry = asc_k7_carry(args);
    bool async_exit = false;
    if (!carry->hc_failed) {
        const int lid = static_cast<int>(args[2]);
        if (!accepts_layer(lid)) {
            asc_k7_exit_fence();
            trap();
            return;
        }
        const auto* engine = reinterpret_cast<const __gm__ EnginePacket*>(handles[0]);
        const auto* inputs = reinterpret_cast<const __gm__ TargetInputs*>(handles[2]);
        const auto* layers = reinterpret_cast<const __gm__ LayerDesc*>(engine->layers_addr);
#if defined(__DAV_VEC__)
        if (role == GlobalTopology::vector_role_v1) {
            async_exit = run_layer<GlobalTopology::vector_role_v1>(*inputs, layers, carry, engine->draft_addr, lid, cluster);
        } else {
            async_exit = run_layer<GlobalTopology::vector_role_v0>(*inputs, layers, carry, engine->draft_addr, lid, cluster);
        }
#else
        async_exit = run_layer<0>(*inputs, layers, carry, engine->draft_addr, lid, cluster);
#endif
    }
    if (!async_exit) asc_k7_exit_fence();
}
