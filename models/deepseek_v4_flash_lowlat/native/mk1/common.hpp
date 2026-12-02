// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

// MK1 common phases.

// PTO instruction and runtime types for both MK1 translation units.

#include <cstdint>

#ifndef __gm__
#define __gm__
#endif

#ifndef __aicore__
#if defined(__CPU_SIM)
#define __aicore__
#else
#define __aicore__ [aicore]
#endif
#endif

#include <pto/pto-inst.hpp>
#include "tensor.h"

#include "intrinsic.h"

using namespace pto;

// 64-byte route records shared by the dispatcher and expert kernels.

namespace mk1_route {
struct alignas(64) Record {
    float scales[6];
    uint32_t header;  // expert[15:0], row count[23:16], physical slot[31:24]
    uint32_t tokens;  // six four-bit token indices in expert row order
    float weights[6];
    uint32_t padding[2];
};
static_assert(sizeof(Record) == 64 && alignof(Record) == 64);
static_assert(__builtin_offsetof(Record, header) == 24);
static_assert(__builtin_offsetof(Record, weights) == 32);

static __aicore__ inline int expert(uint32_t word) { return word & 65535; }
static __aicore__ inline int rows(uint32_t word) { return (word >> 16) & 255; }
static __aicore__ inline int slot(uint32_t word) { return word >> 24; }

static __aicore__ inline uint32_t header(__gm__ const Record* record) {
    dcci((__gm__ void*)record, cache_line_t::SINGLE_CACHE_LINE);
    dsb(DSB_DDR);
    return *reinterpret_cast<volatile __gm__ const uint32_t*>(&record->header);
}

#if defined(__DAV_VEC__)
template<class T,int R,int C>
using Ub = Tile<TileType::Vec,T,R,C,BLayout::RowMajor,-1,-1,SLayout::NoneBox,512,PadValue::Null,CompactMode::Null>;
template<class T,int R,int C>
using Gm = GlobalTensor<T,Shape<1,1,1,R,C>,Stride<R*C,R*C,R*C,C,1>,Layout::ND>;

constexpr uint64_t record_ub = 192 * 1024 - sizeof(Record);

static __aicore__ inline uint32_t load(__gm__ Record* record, int lane) {
    Ub<int32_t,1,16> words(1,16);
    TASSIGN(words, record_ub);
    Gm<int32_t,1,16> source(reinterpret_cast<__gm__ int32_t*>(record));
    // This UB address is reused by the next expert in this mixed block.
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
    TLOAD(words, source);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    const auto word = static_cast<uint32_t>(words.GetValue(6));
    // Existing vector views process eight rows. The two metadata words
    // occupy padded rows in lane 0. Lane 1 only covers padded rows.
    words.SetValue(6, 0);
    words.SetValue(7, 0);
    set_flag(PIPE_S, PIPE_V, EVENT_ID7);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
    if (lane != 0) {
        TEXPANDS(words, int32_t{0});
        pipe_barrier(PIPE_V);
    }
    return word;
}

static __aicore__ inline void group(__gm__ Record* route, __gm__ int32_t* inverse,
        __gm__ int32_t* indices, __gm__ float* weights, __gm__ float* scales,
        int active, event_t shared_copy_ready) {
    // The sorting and scatter branches have separate AIV UB. This group
    // branch owns its scratch until it releases the inverse map.
    Ub<int32_t,40,16> words(40,16);
    Ub<float,40,16> numbers(40,16);
    Ub<int32_t,1,256> expert_slots(1,256);
    Ub<int32_t,6,16> ids(6,16);
    Ub<float,6,16> scores(6,16);
    Ub<int32_t,36,8> order(36,8);
    TASSIGN(words, uint64_t{0});
    TASSIGN(numbers, uint64_t{0});
    TASSIGN(expert_slots, uint64_t{2560});
    TASSIGN(ids, uint64_t{3584});
    TASSIGN(scores, uint64_t{3968});
    TASSIGN(order, uint64_t{4352});
    TEXPANDS(words, int32_t{0});
    TEXPANDS(expert_slots, int32_t{-1});
    TEXPANDS(order, int32_t{0});
    Gm<int32_t,6,16> ids_gm(indices);
    Gm<float,6,16> scores_gm(weights);
    TLOAD(ids, ids_gm);
    TLOAD(scores, scores_gm);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    set_flag(PIPE_V, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
    int next = 0;
    uint32_t shared_tokens = 0;
    for (int token = 0; token < active; ++token) {
        const float scale = scales[token];
        for (int pick = 0; pick < 6; ++pick) {
            const int id = ids.GetValue(token * 16 + pick);
            int work = expert_slots.GetValue(id);
            if (work < 0) {
                work = next++;
                expert_slots.SetValue(id, work);
                words.SetValue(work * 16 + 6, (work << 24) | id);
            }
            const int base = work * 16;
            const uint32_t flags = words.GetValue(base + 6);
            const int row = rows(flags);
            words.SetValue(base + 6, flags + (1u << 16));
            words.SetValue(base + 7, words.GetValue(base + 7) | (token << (4 * row)));
            numbers.SetValue(base + row, scale);
            numbers.SetValue(base + 8 + row, scores.GetValue(token * 16 + pick));
            order.SetValue((token * 6 + pick) * 8, base + row);
        }
        numbers.SetValue(36 * 16 + token, scale);
        numbers.SetValue(36 * 16 + 8 + token, 1.0f);
        shared_tokens |= static_cast<uint32_t>(token) << (4 * token);
    }
    if (next != 36) {
        for (int word = 0; word < 16; ++word)
            words.SetValue(next * 16 + word, words.GetValue(36 * 16 + word));
        words.SetValue(36 * 16 + 6, 0);
    }
    words.SetValue(next * 16 + 6, (36u << 24) | (static_cast<uint32_t>(active) << 16) | 256u);
    words.SetValue(next * 16 + 7, shared_tokens);
    Gm<int32_t,40,16> route_gm(reinterpret_cast<__gm__ int32_t*>(route));
    Gm<int32_t,36,8> inverse_gm(inverse);
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID7);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID7);
    TSTORE(route_gm, words);
    TSTORE(inverse_gm, order);
    set_flag(PIPE_MTE3, PIPE_MTE2, shared_copy_ready);
}
#endif
}  // namespace mk1_route
