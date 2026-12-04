// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "mk_aux_shared.hpp"

#ifdef __DAV_VEC__
namespace resident_state {
namespace dsv41 {
using ::dsv41::flush_row;
using ::dsv41::load_device_i32;
using ::dsv41::phase2_data;
}
#include "dspark_state.hpp"
#define get_block_idx(args) (2 * get_block_idx() + get_subblockid())
#define get_block_num(args) 64
namespace prepare_impl {
#define kernel_entry resident_prepare_state
#include "resident_native_generated_prepare.hpp"
#undef kernel_entry

// Host-staged Engram binds packed bytes directly to the projection, so
// prepare only the verification window, active rows, token IDs and RoPE.
__aicore__ inline void prepare_host_staged(__gm__ int64_t *args)
{
    auto *state = phase2_data<int32_t>(args, 0);
    auto *control = phase2_data<int32_t>(args, 1);
    auto *pending = phase2_data<int32_t>(args, 2);
    auto *cos = phase2_data<float>(args, 6);
    auto *sin = phase2_data<float>(args, 7);
    auto *request = phase2_data<int32_t>(args, 8);
    auto *ids = phase2_data<int32_t>(args, 9);
    auto *positions = phase2_data<int32_t>(args, 10);
    auto *active = phase2_data<int32_t>(args, 11);
    auto *slots = phase2_data<int32_t>(args, 12);
    auto *window = phase2_data<int32_t>(args, 13);
    auto *key_positions = phase2_data<int32_t>(args, 14);
    auto *target_cos = phase2_data<float>(args, 15);
    auto *target_sin = phase2_data<float>(args, 16);
    auto *cmp_cos = phase2_data<float>(args, 17);
    auto *cmp_sin = phase2_data<float>(args, 18);
    const int rows = args[20];
    const int capacity = args[21];
    const int state_valid = ::dsv41::load_device_i32(state + Valid);
    const int state_gen = ::dsv41::load_device_i32(state + Generation);
    const int state_pos = ::dsv41::load_device_i32(state + Position);
    const int state_limit = ::dsv41::load_device_i32(state + Limit);
    const int state_count = ::dsv41::load_device_i32(state + Count);
    const int ctrl_expected = ::dsv41::load_device_i32(control + Expected);
    const int ctrl_anchor_only = ::dsv41::load_device_i32(control + AnchorOnly);
    const bool valid = state_valid == 1 && state_gen == ctrl_expected &&
                       state_pos >= 0 && state_pos < state_limit && state_pos < capacity;
    const int pos = valid ? state_pos : 0;
    const int limit = min_int(state_limit, capacity);
    const int drafts = min_int(min_int(Spec, max_int(0, state_count)), rows - 1);
    const int width = valid ? (ctrl_anchor_only ? 1 : 1 + min_int(drafts, limit - pos - 1)) : 0;
    const int block = get_block_idx(args);
    if (block == 0) {
        WindowRow indices, keys;
        TokenRow write_slots;
        pto::TASSIGN(indices, 256);
        pto::TASSIGN(keys, 896);
        pto::TASSIGN(write_slots, 1536);
        make_window(indices.data(), keys.data(), write_slots.data(), pos, width);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        TokenGM entry(slots);
        WindowGM window_row(window), pos_out(key_positions);
        pto::TSTORE(entry, write_slots);
        pto::TSTORE(window_row, indices);
        pto::TSTORE(pos_out, keys);
        request[0] = pos;
        request[1] = width;
        active[0] = max_int(1, width);
        for (int row = 0; row < M; ++row) {
            positions[row] = row < width ? pos + row : -1;
            ids[row] = verify_token(state, pending, width, row);
        }
        flush_row(reinterpret_cast<__gm__ uint8_t *>(request), 8 * sizeof(int32_t));
        flush_row(reinterpret_cast<__gm__ uint8_t *>(ids), M * sizeof(int32_t));
        flush_row(reinterpret_cast<__gm__ uint8_t *>(positions), M * sizeof(int32_t));
        flush_row(reinterpret_cast<__gm__ uint8_t *>(active), 8 * sizeof(int32_t));
    }
    pipe_barrier(PIPE_ALL);
    for (int job = block; job < 6 * rows; job += get_block_num(args)) {
        const int row = job % rows;
        const int pack = job / rows;
        const int at = row < width ? pos + row : -1;
        if (pack < 2) {
            const int src = at >= 0 ? pack * capacity + at : -1;
            prepare_rope(cos, sin, src, target_cos + (pack * M + row) * Rope, target_sin + (pack * M + row) * Rope);
        } else {
            const int compressed = pack == 5 ? at : at >= 0 && (at & 1) ? at - 1 : -1;
            const int src = compressed >= 0 ? capacity + compressed : -1;
            const int offset = ((pack - 2) * M + row) * Rope;
            prepare_rope(cos, sin, src, cmp_cos + offset, cmp_sin + offset);
        }
    }
}
}
#undef get_block_num
#define get_block_num(args) 64
namespace promote_impl {
#define kernel_entry resident_promote
#include "dspark_promote.cpp"
#undef kernel_entry
}
#undef get_block_num
#undef get_block_idx
namespace accept_impl {
#define kernel_entry resident_accept
#include "dspark_accept.cpp"
#undef kernel_entry
}
} // namespace resident_state
#include "resident_native_generated_state.hpp"
#ifdef DSPARK_RESIDENT_WIDE_EMBED
#include "../resident_native_embed.hpp"
#endif
#endif

namespace dsv41::aux {
struct AcceptArgs {
    uint64_t accept;
    uint64_t promote;
};

template <bool HostStaged = false>
__aicore__ inline void cycle_prepare(uint64_t prepare, uint64_t embed, uint64_t identity, int cluster, int role)
{
#ifdef __DAV_VEC__
    if constexpr (HostStaged) ::resident_state::prepare_impl::prepare_host_staged(pointer<int64_t>(prepare));
    else ::resident_state::prepare_impl::resident_prepare_state(pointer<int64_t>(prepare));
    if (cluster == 0 && role == 2) cycle_identity::resident_cycle_identity(pointer<int64_t>(identity));
#endif
    if constexpr (HostStaged) {
#ifdef __DAV_VEC__
        dsb(DSB_DDR);
        pto::SYNCALL<pto::SyncCoreType::AIVOnly>();
#endif
    } else {
        join();
    }
#ifdef __DAV_VEC__
    if (cluster < 6 && role == 1) {
#ifdef DSPARK_RESIDENT_WIDE_EMBED
        resident::embed_row(pointer<int64_t>(embed), cluster);
#else
        cycle_embed::resident_cycle_embed(pointer<int64_t>(embed));
#endif
        dsb(DSB_DDR);
    }
#endif
    // Layer zero collapses each row on its embedding lane before its setup join.
}

__aicore__ inline void capture_tap(uint64_t packet, int cluster, int role)
{
#ifdef __DAV_VEC__
    if (cluster < 6 && role == 1) cycle_tap::resident_cycle_tap(pointer<int64_t>(packet));
#endif
    join();
}

struct NoDraftWork {
    __aicore__ inline void prepare(int, int) const {}
    __aicore__ inline void project(int, int) const {}
};

template <typename DraftWork = NoDraftWork>
__aicore__ inline void run_accept(const __gm__ AcceptArgs &args, int cluster, int role, DraftWork draft = {})
{
#ifdef __DAV_VEC__
    if (cluster == 0 && role == 1) ::resident_state::accept_impl::resident_accept(pointer<int64_t>(args.accept));
    else draft.prepare(cluster, role);
#endif
    join();
#ifdef __DAV_CUBE__
    draft.project(cluster, role);
#endif
#ifdef __DAV_VEC__
    ::resident_state::promote_impl::resident_promote(pointer<int64_t>(args.promote));
#endif
    join();
}

struct CommitArgs {
    uint64_t state;
    uint64_t control;
    uint64_t acceptance;
    uint64_t enabled;
    uint64_t pending;
    uint64_t pending_confidence;
    uint64_t drafts;
    uint64_t confidence;
    uint64_t epochs;
    uint64_t epoch_snapshot;
};

#if defined(__DAV_VEC__) && defined(DSPARK_RESIDENT_EARLY_SETUP)
#ifdef DSPARK_RESIDENT_PYPTO_LEAVES
// Typed native visibility boundary for the stale-sensitive commit path.
// Keep element-zero LD_DEV/ST_DEV here until the PyPTO scalar ABI lands.
namespace commit_visibility {
__aicore__ inline uint32_t load(__gm__ uint32_t *word)
{
    return static_cast<uint32_t>(__builtin_cce_ld_dev(word, 0));
}
__aicore__ inline void store(uint32_t value, __gm__ uint32_t *word)
{
    __builtin_cce_st_dev(value, word, 0);
}
}
#define DSPARK_COMMIT_LOAD(word) commit_visibility::load(word)
#define DSPARK_COMMIT_STORE(value, word) commit_visibility::store(value, word)
#else
#define DSPARK_COMMIT_LOAD(word) __builtin_cce_ld_dev(word, 0)
#define DSPARK_COMMIT_STORE(value, word) __builtin_cce_st_dev(value, word, 0)
#endif
#endif

__aicore__ inline void commit_cycle(const __gm__ CommitArgs &args, int cluster, int role)
{
#ifdef __DAV_VEC__
#ifdef DSPARK_RESIDENT_EARLY_SETUP
    if (role == 1 && cluster < 5) {
        auto *state = pointer<uint32_t>(args.state);
        auto *control = pointer<uint32_t>(args.control);
        auto *accepted = pointer<uint32_t>(args.acceptance);
        if (static_cast<int32_t>(DSPARK_COMMIT_LOAD(accepted)) > 0 &&
            DSPARK_COMMIT_LOAD(state + 1) == DSPARK_COMMIT_LOAD(control)) {
            const bool live = DSPARK_COMMIT_LOAD(pointer<uint32_t>(args.enabled)) == 1;
            const int id_offset = cluster * 16, confidence_offset = cluster * 8;
            const uint32_t token = live ? DSPARK_COMMIT_LOAD(pointer<uint32_t>(args.drafts) + id_offset) : UINT32_MAX;
            const uint32_t confidence = live
                ? DSPARK_COMMIT_LOAD(pointer<uint32_t>(args.confidence) + confidence_offset) : 0;
            DSPARK_COMMIT_STORE(token, pointer<uint32_t>(args.pending) + id_offset);
            DSPARK_COMMIT_STORE(confidence, pointer<uint32_t>(args.pending_confidence) + confidence_offset);
            if (cluster == 0) DSPARK_COMMIT_STORE(live ? 5u : 0u, state + 4);
        }
    } else if (role == 2 && cluster < 7) {
        constexpr uint32_t steps[] = {40, 8, 2, 1, 1, 3, 5};
        const int offset = cluster * 16;
        auto *src = pointer<uint32_t>(args.epoch_snapshot) + offset;
        auto *dst = pointer<uint32_t>(args.epochs) + offset;
        const auto value = static_cast<uint32_t>(DSPARK_COMMIT_LOAD(src)) + steps[cluster];
        DSPARK_COMMIT_STORE(value, dst);
    }
#else
    if (cluster == 0 && role == 1) {
        auto *state = pointer<int32_t>(args.state);
        auto *control = pointer<int32_t>(args.control);
        auto *accepted = pointer<int32_t>(args.acceptance);
        auto *enabled = pointer<int32_t>(args.enabled);
        dcci(state, SINGLE_CACHE_LINE);
        dcci(control, SINGLE_CACHE_LINE);
        dcci(accepted, SINGLE_CACHE_LINE);
        dcci(enabled, SINGLE_CACHE_LINE);
        if (*accepted > 0 && state[1] == control[0]) {
            const bool live = *enabled == 1;
            state[4] = live ? 5 : 0;
            dcci(state, SINGLE_CACHE_LINE);
            auto *ids = pointer<int32_t>(args.pending);
            auto *values = pointer<float>(args.pending_confidence);
            auto *drafts = pointer<int32_t>(args.drafts);
            auto *confidence = pointer<float>(args.confidence);
            for (int row = 0; row < 5; ++row) {
                if (live) {
                    dcci(drafts + row * 16, SINGLE_CACHE_LINE);
                    dcci(confidence + row * 8, SINGLE_CACHE_LINE);
                }
                ids[row * 16] = live ? drafts[row * 16] : -1;
                values[row * 8] = live ? confidence[row * 8] : 0.0f;
                dcci(ids + row * 16, SINGLE_CACHE_LINE);
                dcci(values + row * 8, SINGLE_CACHE_LINE);
            }
        }
        constexpr int steps[7] = {40, 8, 2, 1, 1, 3, 5};
        auto *epochs = pointer<int32_t>(args.epochs);
        auto *initial = pointer<int32_t>(args.epoch_snapshot);
        for (int i = 0; i < 7; ++i) {
            epochs[i * 16] = initial[i * 16] + steps[i];
            dcci(epochs + i * 16, SINGLE_CACHE_LINE);
        }
    }
#endif
#endif
    // The queued grid on the same stream starts after every lane retires.
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
}

#if defined(__DAV_VEC__) && defined(DSPARK_RESIDENT_EARLY_SETUP)
#undef DSPARK_COMMIT_LOAD
#undef DSPARK_COMMIT_STORE
#endif
} // namespace dsv41::aux
