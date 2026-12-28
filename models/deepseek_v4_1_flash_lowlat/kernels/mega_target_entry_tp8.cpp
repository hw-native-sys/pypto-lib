// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// The two fresh layers share a single S8 launch. Engram's second projection
// needs only the precomputed lookup, so Cube can start it on its local W2
// release while Vector finishes the W2 restore and first Engram gate.
#include <cstdint>
#include <pto/pto-inst.hpp>
#include "tensor.h"
#include "intrinsic.h"
#include "pure_k7_moe/target.hpp"
#include "pure_k7_source/weights.hpp"
#include "pure_k7_mla/block_layout.hpp"
#include "routed_nz_vf.hpp"
#include "mega_moe_prolog_vf.hpp"

namespace fresh {
using Raw = __gm__ int64_t*;
enum Slot {
    Ids, Table, Scales, Proj, ProjScale, Tokens, Embedding, NextProj, NextScale, Gain,
    Banks, Positions, FreqCos, FreqSin, Slots, Indices, KvWindow, KvSignal, Mesh, Signal, Hidden, Pre, Attention,
    Prep, NextPrep, Local, Windows, Partial, Mix, Workspace, NextLocal, Angles,
    TableCtx, ScaleCtx, KvCtx, KvSigCtx, MeshCtx, SigCtx, Rank, ShardRows, Active, Vocab, HalfCapacity, FullCapacity
};
static_assert(Angles == 31 && TableCtx == 32 && FullCapacity == 43);
enum Weight {
    NORM_WEIGHT, FUNCTION, HC_SCALE, HC_BASE, WQA, SQA, Q_NORM, WQB, SQB, WKV, SKV, KV_NORM,
    SINK, WOA, SWA, WOB, SWB
};
} // namespace fresh

namespace reuse_pair {
constexpr int LayerDone = 10, SourceMix = 18, Publisher = 7, ObTicket = 13;
constexpr int MixOffset = 1249792;
constexpr int WeightsOffset = MixOffset + 6 * 16 * 4 * sizeof(float);
static_assert(WeightsOffset + 40 * 16 * sizeof(uint64_t) == k7_moe::Lut);

struct LayerArgs {
    fresh::Raw raw;
    int layer;
    int iteration;
    int count;
    static constexpr bool source = false;
    static constexpr int bank = 0;
    __aicore__ inline operator fresh::Raw() const { return raw; }
    // Logical slots used by the grouped attention and FFN headers.
    __aicore__ inline int64_t operator[](int i) const {
        using namespace fresh;
        if (i == 17) return raw[Angles];
        if (i == 19) return raw[Slots];
        if (i == 20) return raw[Indices];
        if (i == 23) return raw[Attention];
        if (i == 24) return raw[Mix];
        if (i == 25) return raw[Windows];
        if (i == 26) return raw[Mesh];
        if (i == 27) return raw[Signal];
        if (i == 28) return raw[Hidden];
        if (i == 29) return raw[Partial];
        if (i == 30) return raw[Pre];
        if (i == 31) return raw[Workspace];
        if (i == 32) return raw[MeshCtx];
        if (i == 33) return raw[SigCtx];
        if (i == 34) return raw[Rank];
        if (i == 35) return 2 * layer + 1;
        if (i == 36) return 8;
        if (i == 37) return 2 * layer + 2;
        if (i == 38) return 48;
        trap();
        return 0;
    }
};

__aicore__ inline __gm__ uint8_t* workspace(LayerArgs args, int slot) {
    auto t = reinterpret_cast<__gm__ Tensor*>(args[slot]);
    return reinterpret_cast<__gm__ uint8_t*>(t->buffer.addr) + t->start_offset;
}
__aicore__ inline __gm__ uint64_t* weights(LayerArgs args, int slot, int layer) {
    return reinterpret_cast<__gm__ uint64_t*>(workspace(args, slot) + WeightsOffset) + layer * 16;
}
} // namespace reuse_pair

namespace fresh {
template<class T> __aicore__ inline __gm__ T* data(reuse_pair::LayerArgs args, Weight w) {
    return reinterpret_cast<__gm__ T*>(source_bank::row(args.raw, Banks, 8 + args.layer)[w]);
}
} // namespace fresh

#define PAIRED_REUSE
#include "mega_swa_attn_tp8.cpp"
#include "pure_k7_mla/direct_hc.hpp"
#undef PAIRED_REUSE
namespace engram {
#define K7_FRESH_ENTRY
#define kernel_entry inline unused_entry
#include "mega_engram_tp8.cpp"
#undef kernel_entry
#undef K7_FRESH_ENTRY
} // namespace engram
namespace ffn {
#define PAIRED_FFN
#define FRESH_FFN
#include "mega_mesh_moe_tp8.cpp"
#undef FRESH_FFN
#undef PAIRED_FFN
} // namespace ffn

namespace fresh {
constexpr uint16_t EntryReady = 12, ObDone = 12, HiddenReady = 8, RestoreDone = 9;
constexpr int EntryLocal = 8;
#if defined(__DAV_VEC__)
// Lanes 24..47 have no first lookup. Produce base, compressed and
// preceding-pair trigonometric rows while lanes 0..23 read Engram.
// The first hidden-state vote publishes both the DMA and scalar results.
__aicore__ inline void profile(Raw args, __gm__ float* dst, unsigned index) {
    const int row = index & 7, kind = index / 8;
    const int pos = engram::raw_data<int32_t>(args, Positions)[row];
    const bool valid = pos >= 0 && (kind != 2 || (pos & 1));
    if (!kind) {
        auto lengths = reinterpret_cast<__gm__ uint32_t*>(dst + block_layout::HalfLengths / 4);
        const int64_t count = pos < 0 ? 0 : int64_t(pos) + 1;
        const int64_t half = count >> 1;
        st_dev(uint32_t(half > args[HalfCapacity] ? args[HalfCapacity] : half), lengths + row, 0);
        st_dev(uint32_t(count > args[FullCapacity] ? args[FullCapacity] : count), lengths + 16 + row, 0);
    }
    Vec<float, 1, 32> cosine, sine;
    TASSIGN(cosine, 81920);
    TASSIGN(sine, 82048);
    auto out = dst + kind * (block_layout::Profile / 4) + row * 32;
    if (valid) {
        const int at = pos - (kind == 2);
        auto c = reinterpret_cast<__gm__ Tensor*>(args[FreqCos]);
        auto s = reinterpret_cast<__gm__ Tensor*>(args[FreqSin]);
        if (unsigned(at) >= c->shapes[1] || unsigned(at) >= s->shapes[1]) trap();
        ND<float, 1, 32> x(engram::raw_data<float>(args, FreqCos) + (kind ? c->strides[0] : 0) + at * 32);
        ND<float, 1, 32> y(engram::raw_data<float>(args, FreqSin) + (kind ? s->strides[0] : 0) + at * 32);
        TLOAD(cosine, x);
        TLOAD(sine, y);
        PtoSetWaitFlag<PIPE_MTE2, PIPE_MTE3>();
        mega_sync::store_vec<float, 1, 32>(out, cosine);
        mega_sync::store_vec<float, 1, 32>(out + 16 * 32, sine);
    } else {
        // Invalid and unpaired positions are identity rotations. Use
        // scalar stores here so no previous DMA contents can escape.
        auto identity = reinterpret_cast<__gm__ uint64_t*>(out);
#pragma unroll 1
        for (int i = 0; i < 16; ++i) {
            st_dev(uint64_t{0x3f8000003f800000}, identity + i, 0);
            st_dev(uint64_t{0}, identity + 256 + i, 0);
        }
    }
}

// Eight disjoint cache lines adapt the two Engram ABIs. Only the descriptors
// of this invocation are referenced and no activation is copied.
__aicore__ inline void pack(Raw a, Raw p, int v) {
    auto put = [=](int i, int64_t val) __aicore__ { st_dev(val, p + i, 0); };
    if (v == 0) {
        for (int i = 0; i < 7; ++i) put(i, a[i]);
        put(7, a[KvWindow]);
    } else if (v == 1) {
        for (int i = 8; i < 16; ++i) put(i, a[KvSignal + i - 8]);
    } else if (v == 2) {
        put(16, a[Local]);
        for (int i = 17; i < 24; ++i) put(i, a[TableCtx + i - 17]);
    } else if (v == 3) {
        put(24, a[ShardRows]); put(25, 6); put(26, 16); put(27, a[Vocab]);
    } else if (v == 4) {
        put(32, a[NextPrep]); put(33, a[NextProj]); put(34, a[NextScale]); put(35, a[Gain]);
        put(36, a[Local]); put(37, a[KvWindow]); put(38, a[KvSignal]); put(39, a[Attention]);
    } else if (v == 5) {
        put(40, a[Partial]); put(41, a[Mix]); put(42, a[Mesh]); put(43, a[Signal]);
        put(44, a[Hidden]); put(45, a[NextLocal]); put(46, a[TableCtx]); put(47, a[ScaleCtx]);
    } else if (v == 6) {
        put(48, a[KvCtx]); put(49, a[KvSigCtx]); put(50, a[MeshCtx]); put(51, a[SigCtx]);
        put(52, a[Rank]); put(53, 0); put(54, a[ShardRows]); put(55, 16);
    } else if (v == 7) {
        put(56, 3); put(57, 5);
    }
}
#endif

__aicore__ inline void run(Raw args) {
    const int worker = get_block_idx(args);
    if (get_block_num(args) != 32 || args[Active] != 8) {
        trap();
        return;
    }
    auto profiles = engram::raw_data<float>(args, Angles);
    auto packet = reinterpret_cast<Raw>(profiles + block_layout::EntryArgs / 4);
    set_atomic_none();
#if defined(__DAV_VEC__)
    const int lane = get_sub_block_id(args);
    const int v = 2 * worker + lane;
    pack(args, packet, v);
    mega_sync::aiv_signal_after_scalar<EntryReady>();
    mega_sync::aiv_forward_to_aic_scalar<EntryReady, EntryLocal>(lane == 0);
#else
    wait_intra_block(PIPE_S, EntryLocal);
#endif
    dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
    dsb(DSB_DDR);
#if defined(__DAV_VEC__)
    // The first hidden-state quorum covers both immutable FFN packets.
    // Epoch 5 cannot advance until the next Source launch.
    if (v < 2) {
        reuse_pair::LayerArgs layer{args, v, 0, 1};
        ffn::bind_target(layer, ffn::target_packet(layer, v));
        PtoSetWaitFlag<PIPE_S, PIPE_MTE3>();
    }
#endif
#pragma unroll 1
    for (int i = 0; i < 2; ++i) {
        reuse_pair::LayerArgs swa{args, i, i, 2};
#if defined(__DAV_CUBE__)
        engram::engram_cube(packet + 32 * i, worker, i == 0);
        if (i == 0) {
            mega_sync::aic_signal<3>();
            if (worker < 7) mega_sync::aic_forward_to_aiv<3, 10, true, false>();
            else mega_sync::aic_wait<3, PIPE_FIX>();
        }
        pipe_barrier(PIPE_ALL);
        swa_prolog_cube(swa, worker, 8);
        swa_back_cube(swa, worker, 8);
        mega_sync::aic_signal<ObDone>();
        mega_sync::aic_wait<ObDone, PIPE_FIX>();
        if (worker == reuse_pair::Publisher / 2)
            set_intra_block(PIPE_FIX, reuse_pair::ObTicket + mega_sync::AIV1_OFFSET);
#else
        set_mask_norm();
        set_vector_mask(-1, -1);
        set_ctrl(sbitset0(get_ctrl(), 60));
        if (i == 0) {
            if (v >= 24 && v < 48) profile(args, profiles, v - 24);
            engram::entry_vector(packet, worker);
        } else {
            mega_sync::aiv_signal<RestoreDone>();
            mega_sync::aiv_wait<RestoreDone, PIPE_S>();
            dsb(DSB_DDR);
            engram::engram_mesh_and_gate(packet + 32, v);
        }
        // Gate stores, distributed embedding and pre-mix must all be visible
        // before the 8 normalization owners and 20 HC square owners load.
        pipe_barrier(PIPE_ALL);
        mega_sync::aiv_signal_after_scalar<HiddenReady>();
        mega_sync::aiv_wait<HiddenReady, PIPE_MTE2>();
        swa_prolog_vector(swa, worker, 8);
        PtoSetWaitFlag<PIPE_V, PIPE_S>();
        set_ctrl(sbitset1(get_ctrl(), 60));
        set_mask_norm();
        set_vector_mask(-1, -1);
        swa_back_vector(swa, worker, 8);
#endif
        // SWA's local pipe IDs are recycled by the FFN. Drain the local
        // queues before reuse. Direct HC performs the remote rendezvous.
        pipe_barrier(PIPE_ALL);
        ffn::run_moe({args, i, 0, 1});
        pipe_barrier(PIPE_ALL);
    }
}
} // namespace fresh

extern "C" __aicore__ __attribute__((minsize)) void kernel_entry(__gm__ int64_t* args) {
    fresh::run(args);
}
