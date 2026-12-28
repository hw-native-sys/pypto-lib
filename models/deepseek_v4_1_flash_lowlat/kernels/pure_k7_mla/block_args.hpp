// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include "block_layout.hpp"
#ifdef K7_REUSE_V2
#include "reuse_v2/packet.hpp"
#endif

namespace target_block {
using Raw = __gm__ int64_t*;
enum Field {
    Bindings, Profiles, WindowSlots, Requests, Table, WindowIds,
#if K7_SOURCE == 2
    Slots, Starts, Positions, StateTable, Gain, NextKv, KvWindow, KvSignal, State,
#elif K7_SOURCE == 1
    Slots,
#else
    Pool,
#endif
    Hidden, Window, Mesh, Signal, Partial, Residual, Mix, Pre, Workspace, Compressed,
    Keys, Scales,
#if K7_SOURCE == 0
    Capture,
#endif
    Selected, Scratch, Scores,
#if K7_SOURCE == 1
    Blocks, Pool,
#endif
    WinCtx, SigCtx, Rank, Epoch, Index, Active, Banks,
#if K7_SOURCE == 2
    KvCtx, KvSigCtx,
#endif
};
static_assert(WinCtx <= 32 && Banks - WinCtx < 16);
constexpr uint16_t BindingsReady = 13, BindingLocal = 15, GateDone = 12;
constexpr uint16_t QueryComplete = 15, SelectionDone = 13;
constexpr int Count = K7_SOURCE == 2 ? 6 : 4;
constexpr int ArgumentOffset = 676 * 1024;
constexpr int ReuseArgs = 40, GateArgs = 88;
constexpr int Views = ArgumentOffset + 1024;
constexpr int QueryBase = Views + 8 * block_layout::ViewBytes;
constexpr int ScaleBase = QueryBase + 16 * 2048;
constexpr int WeightBase = ScaleBase + 16 * 128;
static_assert(source_task::SineRow < ReuseArgs && ReuseArgs + 42 <= GateArgs);
static_assert(ArgumentOffset >= source_task::CompressOffset + 87040 + 512);
static_assert(WeightBase + 16 * 64 <= 720 * 1024);

__aicore__ inline __gm__ uint8_t* ptr(Raw a, Field slot) {
    auto t = reinterpret_cast<__gm__ Tensor*>(a[slot]);
    return reinterpret_cast<__gm__ uint8_t*>(t->buffer.addr) + t->start_offset;
}

#if defined(__DAV_VEC__)
// These private views are only accessed through buffer.addr and
// start_offset. They never escape this mixed invocation.
__aicore__ inline int64_t view(__gm__ uint8_t* scratch, int i, __gm__ uint8_t* addr) {
    auto t = reinterpret_cast<__gm__ Tensor*>(scratch + Views + i * block_layout::ViewBytes);
    st_dev(reinterpret_cast<uint64_t>(addr), &t->buffer.addr, 0);
    st_dev(uint64_t{0}, &t->start_offset, 0);
    return reinterpret_cast<int64_t>(t);
}

__aicore__ __attribute__((noinline, minsize)) void bind(Raw a, Raw packet, int v) {
    namespace b = block_layout;
    namespace s = source_task;
    auto put = [=](int i, int64_t x) __aicore__ { st_dev(x, packet + i, 0); };
    auto r = [=](int i, int64_t x) __aicore__ { st_dev(x, packet + ReuseArgs + i, 0); };
    auto scratch = ptr(a, Scratch);
    auto profiles = reinterpret_cast<__gm__ uint8_t*>(reinterpret_cast<__gm__ Tensor*>(a[Profiles])->buffer.addr)
                  + reinterpret_cast<__gm__ Tensor*>(a[Profiles])->start_offset * sizeof(float);
    if (v < 17) {
        auto weights = ptr(a, Bindings) + b::WeightViews;
        r(v, reinterpret_cast<int64_t>(weights + v * b::ViewBytes));
    } else if (v == 17) {
        const auto rope = view(scratch, 0, profiles + b::Compressed);
        put(s::Rope, rope);
        r(17, rope);
        r(18, a[WindowSlots]);
        r(19, a[WindowIds]);
        r(20, a[Selected]);
        r(21, a[Compressed]);
#if K7_SOURCE == 0
        // Only the last Reindex group exports L37, L38 and L39.
        r(22, a[Capture]);
#endif
        r(23, a[Hidden]);
    } else if (v == 18) {
        r(24, a[Mix]); r(25, a[Window]); r(26, a[Mesh]); r(27, a[Signal]);
        r(28, a[Residual]); r(29, a[Partial]); r(30, a[Pre]); r(31, a[Workspace]);
    } else if (v == 19) {
        r(32, a[WinCtx]); r(33, a[SigCtx]); r(34, a[Rank]); r(35, a[Epoch]);
        r(36, 8); r(37, a[Epoch] + 1); r(38, 48); r(39, Count); r(40, a[Banks]);
#ifdef K7_REUSE_V2
        // All selection readers retire at SelectionDone. The first
        // head delivery can now reuse the low part of Source scratch.
        static_assert(reuse_v2::Delivery::Bytes <= ArgumentOffset);
        r(41, reinterpret_cast<int64_t>(scratch));
#endif
    } else if (v == 20) {
        put(s::Banks, a[Bindings]); put(s::WindowSlots, a[WindowSlots]); put(s::Requests, a[Requests]);
        put(s::Lengths, view(scratch, 1, profiles + (K7_SOURCE == 2 ? b::HalfLengths : b::FullLengths)));
        put(s::Table, a[Table]); put(s::Hidden, a[Hidden]);
    } else if (v == 21) {
        put(s::Window, a[Window]); put(s::Mesh, a[Mesh]); put(s::Signal, a[Signal]);
        put(s::Partial, a[Partial]); put(s::Residual, a[Residual]); put(s::Mix, a[Mix]);
        put(s::Keys, a[Keys]); put(s::Scales, a[Scales]);
    } else if (v == 22) {
        put(s::Selected, a[Selected]); put(s::Scratch, a[Scratch]); put(s::Scores, a[Scores]);
        put(s::Query, view(scratch, 2, scratch + QueryBase));
        put(s::QueryScale, view(scratch, 3, scratch + ScaleBase));
        put(s::Weights, view(scratch, 4, scratch + WeightBase));
    } else if (v == 23) {
        put(s::WinCtx, a[WinCtx]); put(s::SigCtx, a[SigCtx]); put(s::Rank, a[Rank]); put(s::Epoch, a[Epoch]);
        put(s::Source, a[Index]); put(s::Tokens, 8); put(s::MeshEnabled, a[Epoch] != 29); put(s::SineRow, 16);
    } else if (v == 24) {
#if K7_SOURCE != 0
        put(s::Slots, a[Slots]); put(s::Compressed, a[Compressed]);
#endif
#if K7_SOURCE == 2
        put(s::Starts, a[Starts]); put(s::Positions, a[Positions]); put(s::StateTable, a[StateTable]);
        put(s::State, a[State]); put(s::FreshMix, a[Pre]);
#elif K7_SOURCE == 1
        put(s::Blocks, a[Blocks]); put(s::PoolMask, a[Pool]);
#else
        put(s::PoolMask, a[Pool]);
#endif
    }
#if K7_SOURCE == 2
    if (v == 25) {
        put(s::Cos, view(scratch, 5, profiles + b::Paired));
        put(s::Sin, view(scratch, 6, profiles + b::Paired + b::Profile / 2));
    }
    if (a[Epoch] == 29) {
        auto g = [=](int i, int64_t val) __aicore__ { st_dev(val, packet + GateArgs + i, 0); };
        if (v == 26) {
            g(3, a[Gain]); g(4, a[NextKv]); g(5, a[KvWindow]); g(6, a[KvSignal]); g(7, a[Hidden]);
        } else if (v == 27) {
            g(8, a[Partial]); g(9, a[Mix]); g(10, a[Mesh]); g(11, a[Signal]); g(12, a[Residual]);
        } else if (v == 28) {
            g(16, a[KvCtx]); g(17, a[KvSigCtx]); g(18, a[WinCtx]); g(19, a[SigCtx]);
            g(20, a[Rank]); g(21, 1); g(23, 16); g(24, 29); g(25, 4);
        }
    }
#endif
}
#endif
} // namespace target_block
