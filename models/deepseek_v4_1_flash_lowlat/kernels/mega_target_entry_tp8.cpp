// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Overlap target embedding exchange with the two independent Engram lookups.
#include "mega_sync.hpp"
#include "tensor.h"
#include "intrinsic.h"

namespace {
enum Input {
    HashIds, Table, Scales, Wkv, Swkv, TokenIds, Embedding,
    KvWindow, KvSignal, MeshWindow, MeshSignal, Hidden, PreMix, Scratch,
    FirstPrep, SecondPrep, LocalKv,
    TableCtx, ScalesCtx, KvCtx, KvSigCtx, MeshCtx, MeshSigCtx, Rank, ShardRows, Tokens, VocabPerRank
};

struct EntryArgs {
    __gm__ int64_t* raw;
    int slot;
    __aicore__ inline int64_t operator[](int arg) const {
#if defined(__DAV_CUBE__)
        if (arg == 0) return raw[FirstPrep];
        if (arg == 1) return raw[Wkv];
        if (arg == 2) return raw[Swkv];
        return raw[LocalKv];
#else
        if (arg <= 2) return raw[arg];
        if (arg == 4) return raw[LocalKv];
        if (arg == 5) return raw[KvWindow];
        if (arg == 6) return raw[KvSignal];
        if (arg == 13) return raw[FirstPrep + slot];
        if (arg >= 14 && arg <= 20) return raw[TableCtx + arg - 14];
        if (arg == 21) return slot;
        if (arg == 22) return raw[ShardRows];
        if (arg == 23) return raw[Tokens];
        return 0;
#endif
    }
};
} // namespace

#define GROUP_TARGET_ENTRY
#include "mega_engram_tp8.cpp"
#undef GROUP_TARGET_ENTRY

namespace {
#if defined(__DAV_VEC__)
static_assert(V_TABLE_CTX == 14 && V_RANK == 20 && V_TOKENS == 23);
constexpr int Active = 8;
constexpr int RowBytes = D * sizeof(BF);
static_assert(Active * RowBytes <= 96 * 1024);

template <class T>
__aicore__ inline __gm__ T* entry_data(__gm__ int64_t* args, Input field) {
    auto t = reinterpret_cast<__gm__ Tensor*>(args[field]);
    return reinterpret_cast<__gm__ T*>(t->buffer.addr) + t->start_offset;
}

__aicore__ inline void send_rows(__gm__ int64_t* args, int peer_index) {
    const int rank = static_cast<int>(args[Rank]);
    const int peer = peer_index + (peer_index >= rank);
    const int64_t width = args[VocabPerRank];
    auto ids = entry_data<int64_t>(args, TokenIds);
    auto weight = entry_data<BF>(args, Embedding);
    dcci(ids, cache_line_t::SINGLE_CACHE_LINE);
    dcci(ids + Active - 1, cache_line_t::SINGLE_CACHE_LINE);
    refresh_peers(args[MeshCtx], rank, peer);
    refresh_peers(args[MeshSigCtx], rank, peer);
    dsb(DSB_DDR);
    auto remote = peer_address(entry_data<BF>(args, MeshWindow), args[MeshCtx], peer) + rank * T_PAD * D;
    auto counters = peer_address(entry_data<int32_t>(args, MeshSignal), args[MeshSigCtx], peer);
    // Only the owner sends a row. The receiver uses the same replicated
    // token ID to pick that one shard and never inspects the other slots.
    for (int row = 0; row < Active; ++row) {
        const int64_t local = ids[row] - rank * width;
        if (local >= 0 && local < width) {
            Vec<BF, 1, D> value;
            TASSIGN(value, row * RowBytes);
            ND<BF, 1, D> src(weight + local * D), dst(remote + row * D);
            TLOAD(value, src);
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            TSTORE(dst, value);
        }
    }
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    dsb(DSB_DDR);
    for (int group = 0; group < Active / 2; ++group) {
        ND<int32_t, 1, 1, 32> progress(counters + group * 32);
        pto::comm::TNOTIFY(progress, 1, pto::comm::NotifyOp::AtomicAdd);
    }
}

__aicore__ inline void receive_row(__gm__ int64_t* args, int row) {
    auto ids = entry_data<int64_t>(args, TokenIds);
    auto hidden = entry_data<float>(args, Hidden);
    auto scratch = entry_data<float>(args, Scratch);
    const int64_t width = args[VocabPerRank];
    dcci(ids + row, cache_line_t::SINGLE_CACHE_LINE);
    dsb(DSB_DDR);
    const int64_t token = ids[row];
    Vec<BF, 1, D> value;
    Vec<float, 1, D> stream, zero;
    TASSIGN(value, 0);
    TASSIGN(stream, 16384);
    TASSIGN(zero, 40960);
    TEXPANDS(zero, 0.0f);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    for (int h = 0; h < HC_MULT; ++h) {
        const int off = ((row + Active) * HC_MULT + h) * D;
        ND<float, 1, D> x(hidden + off), y(scratch + off);
        TSTORE(x, zero);
        TSTORE(y, zero);
    }
    ND<int32_t, 1, 1, 32> arrived(entry_data<int32_t>(args, MeshSignal) + 2 * 32);
    pto::comm::TWAIT(arrived, TP_SIZE - 1, pto::comm::WaitCmp::GE);
    dsb(DSB_DDR);
    if (token >= 0 && token < TP_SIZE * width) {
        const int owner = token / width;
        auto src = owner == args[Rank] ? entry_data<BF>(args, Embedding) + (token - owner * width) * D
                                       : entry_data<BF>(args, MeshWindow) + (owner * T_PAD + row) * D;
        ND<BF, 1, D> gm(src);
        TLOAD(value, gm);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        TCVT(stream, value, RoundMode::CAST_NONE);
    } else {
        TEXPANDS(stream, 0.0f);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    for (int h = 0; h < HC_MULT; ++h) {
        ND<float, 1, D> dst(hidden + (row * HC_MULT + h) * D);
        TSTORE(dst, stream);
    }
}

__aicore__ inline void entry_vector(__gm__ int64_t* args, int worker) {
    const int lane = get_sub_block_id(args);
    const int v = worker * 2 + lane;
    const bool sender = lane == 1 && worker >= 24 && worker < 31;
    if (!sender)
        mega_sync::aiv_signal<4>();
    if (v < N_HASH_COLS)
        lookup_and_quant_feature({args, 0}, v);
    mega_sync::aiv_signal<3>();
    if (sender) {
        mega_sync::aiv_wait<3, PIPE_V>();
        send_rows(args, worker - 24);
        mega_sync::aiv_signal_after_scalar<4>();
    } else {
        mega_sync::aiv_forward_to_aic<3, 9>(lane == 0);
    }
    if (lane == 0 && worker >= 24) {
        mega_sync::aiv_wait<4, PIPE_S>();
        receive_row(args, worker - 24);
    } else {
        mega_sync::aiv_wait<4, PIPE_MTE3>();
        if (v >= N_HASH_COLS && v < 2 * N_HASH_COLS)
            lookup_and_quant_feature({args, 1}, v - N_HASH_COLS);
        if (lane == 0 && worker < 7) {
            wait_intra_block(PIPE_MTE2, 10);
            engram_publish_peer({args, 0}, worker);
        }
        if (v == 63) {
            auto pre = entry_data<uint32_t>(args, PreMix);
            for (int i = 0; i < T_PAD * HC_MULT; ++i)
                st_dev(i % HC_MULT == 0 ? 0x3f800000u : 0u, pre + i, 0);
            dsb(DSB_DDR);
        }
    }
}
#endif
} // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    set_atomic_none();
    const int worker = get_block_idx(args);
#if defined(__DAV_CUBE__)
    engram_cube({args, 0}, worker);
    mega_sync::aic_signal<3>();
    if (worker < 7)
        mega_sync::aic_forward_to_aiv<3, 10, true, false>();
    else
        mega_sync::aic_wait<3, PIPE_FIX>();
#else
    set_mask_norm();
    set_vector_mask(-1, -1);
    set_ctrl(sbitset0(get_ctrl(), 60));
    entry_vector(args, worker);
#endif
    pipe_barrier(PIPE_ALL);
}
