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
namespace optionb_state {
namespace dsv41 {
using ::dsv41::flush_row;
using ::dsv41::phase2_data;
}
#include "dspark_state.hpp"
#define get_block_idx(args) (2 * get_block_idx() + get_subblockid())
#define get_block_num(args) 64
namespace prepare_impl {
#define kernel_entry optionb_prepare_state
#include "optionb_native_generated_prepare.hpp"
#undef kernel_entry
}
#undef get_block_num
#define get_block_num(args) 64
namespace promote_impl {
#define kernel_entry optionb_promote
#include "dspark_promote.cpp"
#undef kernel_entry
}
#undef get_block_num
#undef get_block_idx
namespace accept_impl {
#define kernel_entry optionb_accept
#include "dspark_accept.cpp"
#undef kernel_entry
}
} // namespace optionb_state
#include "optionb_native_generated_state.hpp"
#ifdef DSPARK_OPTIONB_WIDE_EMBED
#include "../optionb_native_embed.hpp"
#endif
#endif

namespace dsv41::aux {
struct AcceptArgs {
    uint64_t accept;
    uint64_t promote;
};

__aicore__ inline void cycle_prepare(uint64_t prepare, uint64_t embed, uint64_t identity, int cluster, int role)
{
#ifdef __DAV_VEC__
    ::optionb_state::prepare_impl::optionb_prepare_state(pointer<int64_t>(prepare));
    if (cluster == 0 && role == 2) cycle_identity::optionb_cycle_identity(pointer<int64_t>(identity));
#endif
    join();
#ifdef __DAV_VEC__
    if (cluster < 6 && role == 1) {
#ifdef DSPARK_OPTIONB_WIDE_EMBED
        optionb::embed_row(pointer<int64_t>(embed), cluster);
#else
        cycle_embed::optionb_cycle_embed(pointer<int64_t>(embed));
#endif
        dsb(DSB_DDR);
    }
#endif
    // Layer zero collapses each row on its embedding lane before its setup join.
}

__aicore__ inline void capture_tap(uint64_t packet, int cluster, int role)
{
#ifdef __DAV_VEC__
    if (cluster < 6 && role == 1) cycle_tap::optionb_cycle_tap(pointer<int64_t>(packet));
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
    if (cluster == 0 && role == 1) ::optionb_state::accept_impl::optionb_accept(pointer<int64_t>(args.accept));
    else draft.prepare(cluster, role);
#endif
    join();
#ifdef __DAV_CUBE__
    draft.project(cluster, role);
#endif
#ifdef __DAV_VEC__
    ::optionb_state::promote_impl::optionb_promote(pointer<int64_t>(args.promote));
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

__aicore__ inline void commit_cycle(const __gm__ CommitArgs &args, int cluster, int role)
{
#ifdef __DAV_VEC__
#ifdef DSPARK_OPTIONB_EARLY_SETUP
    if (role == 1 && cluster < 5) {
        auto *state = pointer<uint32_t>(args.state);
        auto *control = pointer<uint32_t>(args.control);
        auto *accepted = pointer<uint32_t>(args.acceptance);
        if (static_cast<int32_t>(__builtin_cce_ld_dev(accepted, 0)) > 0 &&
            __builtin_cce_ld_dev(state + 1, 0) == __builtin_cce_ld_dev(control, 0)) {
            const bool live = __builtin_cce_ld_dev(pointer<uint32_t>(args.enabled), 0) == 1;
            const int id_offset = cluster * 16, confidence_offset = cluster * 8;
            const uint32_t token = live ? __builtin_cce_ld_dev(pointer<uint32_t>(args.drafts) + id_offset, 0) : UINT32_MAX;
            const uint32_t confidence = live
                ? __builtin_cce_ld_dev(pointer<uint32_t>(args.confidence) + confidence_offset, 0) : 0;
            __builtin_cce_st_dev(token, pointer<uint32_t>(args.pending) + id_offset, 0);
            __builtin_cce_st_dev(confidence, pointer<uint32_t>(args.pending_confidence) + confidence_offset, 0);
            if (cluster == 0) __builtin_cce_st_dev(live ? 5u : 0u, state + 4, 0);
        }
    } else if (role == 2 && cluster < 7) {
        constexpr uint32_t steps[] = {40, 8, 2, 1, 1, 3, 5};
        const int offset = cluster * 16;
        auto *src = pointer<uint32_t>(args.epoch_snapshot) + offset;
        auto *dst = pointer<uint32_t>(args.epochs) + offset;
        const auto value = static_cast<uint32_t>(__builtin_cce_ld_dev(src, 0)) + steps[cluster];
        __builtin_cce_st_dev(value, dst, 0);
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
} // namespace dsv41::aux
