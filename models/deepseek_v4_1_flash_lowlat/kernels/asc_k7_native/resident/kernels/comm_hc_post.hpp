// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once

#include "mxfp8_projection_m16.hpp"

#ifdef __DAV_VEC__
namespace dsv41::comm {
constexpr int Width = 5120;
constexpr int Streams = 4;
constexpr int MaxRanks = 8;
enum class Source { Mesh, Gather, Pair };

template <typename Wire, int Columns>
using WirePanel = Tile<TileType::Vec, Wire, 1, Columns>;
template <typename Wire, int Columns>
using Inbox = Tile<TileType::Vec, Wire, MaxRanks, Columns, BLayout::RowMajor, DYNAMIC, Columns>;
template <int Columns>
using Residual = Tile<TileType::Vec, float, Streams, Columns>;
using PostCoeff = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, Streams>;
using Mix = Tile<TileType::Vec, float, 1, Streams * Streams>;

template <typename Wire, int Columns, Source Mode, bool CachedProducts = false, bool Collapse = false,
          bool SelfInInbox = false, int RankCount = 0>
__tf__ __aicore__ void reduce_post(
    typename Residual<Columns>::TileDType __out__ output,
    typename WirePanel<Wire, Columns>::TileDType __in__ partial,
    typename Inbox<Wire, Columns>::TileDType __in__ inbox,
    typename Residual<Columns>::TileDType __in__ residual, PostCoeff::TileDType __in__ post,
    Mix::TileDType __in__ mix, int rank, int tp, int incoming = 0, int collapsed = 0, int partial_sum = 0)
{
    auto* out = (__ubuf__ float*)__cce_get_tile_ptr(output);
    auto* own = (__ubuf__ Wire*)__cce_get_tile_ptr(partial);
    auto* remote = (__ubuf__ Wire*)__cce_get_tile_ptr(inbox);
    auto* x = (__ubuf__ float*)__cce_get_tile_ptr(residual);
    auto* p = (__ubuf__ float*)__cce_get_tile_ptr(post);
    auto* c = (__ubuf__ float*)__cce_get_tile_ptr(mix);
    __VEC_SCOPE__ {
        const MaskReg full = pset_b32(PAT_ALL);
        RegTensor<float> squares;
        if constexpr (Collapse) vbr(squares, 0.0f);
        for (uint16_t at = 0; at < (Columns + 63) / 64; ++at) {
            const int col = at * 64;
            MaskReg lanes = full;
            if constexpr (Columns % 64 == 32) {
                if (col + 64 > Columns) lanes = pset_b32(PAT_VL32);
            }
            RegTensor<float> value, self, x0, x1, x2, x3, coefficient, product, result;
            RegTensor<float> z0, z1, z2, z3;
            static_assert(!SelfInInbox || Mode == Source::Mesh);
            if constexpr (!SelfInInbox) {
                if constexpr (std::is_same_v<Wire, float>) {
                    vlds(self, own, col, NORM);
                } else {
                    RegTensor<bfloat16_t> packed;
                    vlds(packed, own, col, UNPK_B16);
                    vcvt(self, packed, lanes, PART_EVEN);
                }
                value = self;
            }
            if constexpr (Mode != Source::Gather) {
                const int ranks = Mode == Source::Pair ? 2 : (RankCount > 0 ? RankCount : tp);
#pragma unroll
                for (uint16_t source = 0; source < ranks; ++source) {
                    RegTensor<float> next;
                    if (SelfInInbox || source != rank) {
                        const int offset = (Mode == Source::Pair ? 0 : source * Columns) + col;
                        if constexpr (std::is_same_v<Wire, float>) {
                            vlds(next, remote, offset, NORM);
                        } else {
                            RegTensor<bfloat16_t> packed;
                            vlds(packed, remote, offset, UNPK_B16);
                            vcvt(next, packed, lanes, PART_EVEN);
                        }
                    } else {
                        next = self;
                    }
                    if (source == 0) value = next;
                    else vadd(value, value, next, lanes, MODE_ZEROING);
                }
                RegTensor<bfloat16_t> narrowed;
                vcvt(narrowed, value, lanes, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(value, narrowed, lanes, PART_EVEN);
            }
            if constexpr (!CachedProducts) {
                vlds(x0, x, col, NORM);
                vlds(x1, x, Columns + col, NORM);
                vlds(x2, x, 2 * Columns + col, NORM);
                vlds(x3, x, 3 * Columns + col, NORM);
            }
            for (uint16_t stream = 0; stream < Streams; ++stream) {
                vlds(coefficient, p, stream, BRC_B32);
                vmul(result, value, coefficient, lanes, MODE_ZEROING);
                if constexpr (CachedProducts) {
                    for (uint16_t source = 0; source < Streams; ++source) {
                        vlds(product, x, (source * Streams + stream) * Columns + col, NORM);
                        vadd(result, result, product, lanes, MODE_ZEROING);
                    }
                } else {
                    vlds(coefficient, c, stream, BRC_B32);
                    vmul(product, x0, coefficient, lanes, MODE_ZEROING);
                    vadd(result, result, product, lanes, MODE_ZEROING);
                    vlds(coefficient, c, Streams + stream, BRC_B32);
                    vmul(product, x1, coefficient, lanes, MODE_ZEROING);
                    vadd(result, result, product, lanes, MODE_ZEROING);
                    vlds(coefficient, c, 2 * Streams + stream, BRC_B32);
                    vmul(product, x2, coefficient, lanes, MODE_ZEROING);
                    vadd(result, result, product, lanes, MODE_ZEROING);
                    vlds(coefficient, c, 3 * Streams + stream, BRC_B32);
                    vmul(product, x3, coefficient, lanes, MODE_ZEROING);
                    vadd(result, result, product, lanes, MODE_ZEROING);
                }
                vsts(result, out, stream * Columns + col, NORM_B32, lanes);
                if constexpr (Collapse) {
                    auto* pre = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(incoming));
                    vlds(coefficient, pre, stream, BRC_B32);
                    vmul(result, result, coefficient, lanes, MODE_ZEROING);
                    if (stream == 0) z0 = result;
                    else if (stream == 1) z1 = result;
                    else if (stream == 2) z2 = result;
                    else z3 = result;
                }
            }
            if constexpr (Collapse) {
                vadd(z0, z0, z1, lanes, MODE_ZEROING);
                vadd(z2, z2, z3, lanes, MODE_ZEROING);
                vadd(z0, z0, z2, lanes, MODE_ZEROING);
                vsts(z0, reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(collapsed)), col, NORM_B32, lanes);
                vmul(z0, z0, z0, lanes, MODE_ZEROING);
                vadd(squares, squares, z0, full, MODE_ZEROING);
            }
        }
        if constexpr (Collapse) {
            vcadd(squares, squares, full, MODE_ZEROING);
            auto* partial = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(partial_sum));
            vsts(squares, partial, 0, NORM_B32, pset_b32(PAT_VL1));
        }
    }
}

template <int Columns>
__aicore__ inline void add_arrived(RegTensor<float>& value, __ubuf__ bfloat16_t* remote,
                                   unsigned order, int col, MaskReg full)
{
    for (uint16_t left = order >> 24; left; --left, order >>= 3) {
        RegTensor<bfloat16_t> packed;
        RegTensor<float> next;
        vlds(packed, remote, (order & 7u) * Columns + col, UNPK_B16);
        vcvt(next, packed, full, PART_EVEN);
        vadd(value, value, next, full, MODE_ZEROING);
    }
}

template <int Columns>
__tf__ __aicore__ void accumulate_arrived(
    typename WirePanel<bfloat16_t, Columns>::TileDType __in__ inbox,
    typename WirePanel<float, Columns>::TileDType __out__ partial,
    typename WirePanel<float, Columns>::TileDType __in__ previous, unsigned ready, bool earlier)
{
    auto* remote = reinterpret_cast<__ubuf__ bfloat16_t*>(__cce_get_tile_ptr(inbox));
    auto* prior = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(partial));
    auto* prior_input = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(previous));
    __VEC_SCOPE__ {
        const auto full = pset_b32(PAT_ALL);
        for (uint16_t col = 0; col < Columns; col += 64) {
            RegTensor<float> value;
            if (earlier) vlds(value, prior_input, col, NORM);
            else vbr(value, 0.0f);
            add_arrived<Columns>(value, remote, ready, col, full);
            vsts(value, prior, col, NORM_B32, full);
        }
    }
}

template <typename Wire, int Columns, bool SelfInInbox, int RankCount, bool SplitPair, bool PreReduced = false,
          bool Arrival = false>
__tf__ __aicore__ void reduce_post_fused(
    typename Residual<Columns>::TileDType __out__ output,
    typename WirePanel<Wire, Columns>::TileDType __in__ partial,
    typename Inbox<Wire, Columns>::TileDType __in__ inbox,
    typename Residual<Columns>::TileDType __in__ residual,
    PostCoeff::TileDType __in__ post,
    Mix::TileDType __in__ mix,
    PostCoeff::TileDType __in__ prior,
    int contracted_ub, int rms_part_ub, int hc_part_ub,
    int rank, int tp, bool do_hc_sq, unsigned arrived = 0, bool earlier = false)
{
    auto* out = (__ubuf__ float*)__cce_get_tile_ptr(output);
    auto* own = (__ubuf__ Wire*)__cce_get_tile_ptr(partial);
    auto* remote = (__ubuf__ Wire*)__cce_get_tile_ptr(inbox);
    auto* x = (__ubuf__ float*)__cce_get_tile_ptr(residual);
    auto* p = (__ubuf__ float*)__cce_get_tile_ptr(post);
    auto* c = (__ubuf__ float*)__cce_get_tile_ptr(mix);
    auto* pre = (__ubuf__ float*)__cce_get_tile_ptr(prior);
    auto* contracted = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(contracted_ub));
    auto* rms_part = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(rms_part_ub));
    auto* hc_part = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(hc_part_ub));
    static_assert(Columns != 320 || SplitPair);
    constexpr int Tail = Columns == 320 ? 3 : static_cast<int>(SplitPair);
    auto* rms_tail = rms_part + Tail;
    auto* hc_tail = hc_part + Tail;
    __VEC_SCOPE__ {
        const MaskReg full = pset_b32(PAT_ALL);
        const MaskReg one_lane = pset_b32(PAT_VL1);
        RegTensor<float> rms_sq, hc_sq;
        vbr(rms_sq, 0.0f);
        if constexpr (Columns == 320) vbr(hc_sq, 0.0f);
        constexpr int Chunks = Columns / 64;
        for (uint16_t at = 0; at < Chunks; ++at) {
            const int col = at * 64;
            RegTensor<float> value, x0, x1, x2, x3, coefficient, product, result, z01, z23;
            if constexpr (Arrival) {
                static_assert(std::is_same_v<Wire, bfloat16_t> && SelfInInbox && !PreReduced);
                if (earlier) vlds(value, contracted, col, NORM);
                else vbr(value, 0.0f);
                add_arrived<Columns>(value, remote, arrived, col, full);
            } else if constexpr (PreReduced) {
                static_assert(std::is_same_v<Wire, bfloat16_t> && SelfInInbox);
                RegTensor<bfloat16_t> packed;
                vlds(packed, remote, col, UNPK_B16);
                vcvt(value, packed, full, PART_EVEN);
            } else if constexpr (SelfInInbox && RankCount == 8 && std::is_same_v<Wire, bfloat16_t>) {
                // Pipelined 4-wide BF16->FP32 unpack+convert with exact canonical 0..7 FP32
                // summation order (zero ULP drift, hides VLDS->VCVT latency).
                RegTensor<bfloat16_t> p0, p1, p2, p3;
                RegTensor<float> r0, r1, r2, r3;
                vlds(p0, remote, 0 * Columns + col, UNPK_B16);
                vlds(p1, remote, 1 * Columns + col, UNPK_B16);
                vlds(p2, remote, 2 * Columns + col, UNPK_B16);
                vlds(p3, remote, 3 * Columns + col, UNPK_B16);
                vcvt(r0, p0, full, PART_EVEN);
                vcvt(r1, p1, full, PART_EVEN);
                vcvt(r2, p2, full, PART_EVEN);
                vcvt(r3, p3, full, PART_EVEN);
                vadd(value, r0, r1, full, MODE_ZEROING);
                vadd(value, value, r2, full, MODE_ZEROING);
                vadd(value, value, r3, full, MODE_ZEROING);

                vlds(p0, remote, 4 * Columns + col, UNPK_B16);
                vlds(p1, remote, 5 * Columns + col, UNPK_B16);
                vlds(p2, remote, 6 * Columns + col, UNPK_B16);
                vlds(p3, remote, 7 * Columns + col, UNPK_B16);
                vcvt(r0, p0, full, PART_EVEN);
                vcvt(r1, p1, full, PART_EVEN);
                vcvt(r2, p2, full, PART_EVEN);
                vcvt(r3, p3, full, PART_EVEN);
                vadd(value, value, r0, full, MODE_ZEROING);
                vadd(value, value, r1, full, MODE_ZEROING);
                vadd(value, value, r2, full, MODE_ZEROING);
                vadd(value, value, r3, full, MODE_ZEROING);
            } else if constexpr (SelfInInbox && RankCount > 0) {
                #pragma unroll
                for (uint16_t source = 0; source < RankCount; ++source) {
                    RegTensor<float> next;
                    const int offset = source * Columns + col;
                    if constexpr (std::is_same_v<Wire, float>) {
                        vlds(next, remote, offset, NORM);
                    } else {
                        RegTensor<bfloat16_t> packed;
                        vlds(packed, remote, offset, UNPK_B16);
                        vcvt(next, packed, full, PART_EVEN);
                    }
                    if (source == 0) value = next;
                    else vadd(value, value, next, full, MODE_ZEROING);
                }
            } else {
                RegTensor<float> self;
                if constexpr (!SelfInInbox) {
                    if constexpr (std::is_same_v<Wire, float>) {
                        vlds(self, own, col, NORM);
                    } else {
                        RegTensor<bfloat16_t> packed;
                        vlds(packed, own, col, UNPK_B16);
                        vcvt(self, packed, full, PART_EVEN);
                    }
                    value = self;
                }
                const int ranks = RankCount > 0 ? RankCount : tp;
                for (uint16_t source = 0; source < ranks; ++source) {
                    RegTensor<float> next;
                    if (SelfInInbox || source != rank) {
                        const int offset = source * Columns + col;
                        if constexpr (std::is_same_v<Wire, float>) {
                            vlds(next, remote, offset, NORM);
                        } else {
                            RegTensor<bfloat16_t> packed;
                            vlds(packed, remote, offset, UNPK_B16);
                            vcvt(next, packed, full, PART_EVEN);
                        }
                    } else {
                        next = self;
                    }
                    if (source == 0) value = next;
                    else vadd(value, value, next, full, MODE_ZEROING);
                }
            }
            if constexpr (!PreReduced) {
                RegTensor<bfloat16_t> narrowed;
                vcvt(narrowed, value, full, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(value, narrowed, full, PART_EVEN);
            }
            vlds(x0, x, col, NORM);
            vlds(x1, x, Columns + col, NORM);
            vlds(x2, x, 2 * Columns + col, NORM);
            vlds(x3, x, 3 * Columns + col, NORM);
            #pragma unroll
            for (uint16_t stream = 0; stream < Streams; ++stream) {
                vlds(coefficient, p, stream, BRC_B32);
                vmul(result, value, coefficient, full, MODE_ZEROING);
                vlds(coefficient, c, stream, BRC_B32);
                vmul(product, x0, coefficient, full, MODE_ZEROING);
                vadd(result, result, product, full, MODE_ZEROING);
                vlds(coefficient, c, Streams + stream, BRC_B32);
                vmul(product, x1, coefficient, full, MODE_ZEROING);
                vadd(result, result, product, full, MODE_ZEROING);
                vlds(coefficient, c, 2 * Streams + stream, BRC_B32);
                vmul(product, x2, coefficient, full, MODE_ZEROING);
                vadd(result, result, product, full, MODE_ZEROING);
                vlds(coefficient, c, 3 * Streams + stream, BRC_B32);
                vmul(product, x3, coefficient, full, MODE_ZEROING);
                vadd(result, result, product, full, MODE_ZEROING);
                vsts(result, out, stream * Columns + col, NORM_B32, full);
                if constexpr (Columns == 320) {
                    // Fuse HC stream sum-of-squares directly from live register `result`
                    // (zero UB reloads, zero pack_hc_panel, zero extra VF launches).
                    vmula(hc_sq, result, result, full, MODE_ZEROING);
                }
                vlds(coefficient, pre, stream, BRC_B32);
                vmul(product, result, coefficient, full, MODE_ZEROING);
                if (stream == 0) z01 = product;
                else if (stream == 1) vadd(z01, z01, product, full, MODE_ZEROING);
                else if (stream == 2) z23 = product;
                else vadd(z23, z23, product, full, MODE_ZEROING);
            }
            vadd(z01, z01, z23, full, MODE_ZEROING);
            vsts(z01, contracted, col, NORM_B32, full);
            vmul(z01, z01, z01, full, MODE_ZEROING);
            vadd(rms_sq, rms_sq, z01, full, MODE_ZEROING);
            if constexpr (SplitPair) {
                if (at < Tail) {
                    vcadd(rms_sq, rms_sq, full, MODE_ZEROING);
                    vsts(rms_sq, rms_part + at, 0, ONEPT_B32, one_lane);
                    vbr(rms_sq, 0.0f);
                }
            }
        }
        vcadd(rms_sq, rms_sq, full, MODE_ZEROING);
        vsts(rms_sq, rms_tail, 0, ONEPT_B32, one_lane);
        if constexpr (Columns == 320) {
            // Emit one stripe-wide FP32 HC stream sum-of-squares followed by explicit zeros
            // in lanes 1..7 so 64-panel HC Sinkhorn (Target & Draft) sums all 64 slots
            // with 16 B/stripe (4x less L2 false sharing) and zero pack_hc_panel overhead.
            const MaskReg eight_lanes = pset_b32(PAT_VL8);
            RegTensor<float> zero;
            vbr(zero, 0.0f);
            vcadd(hc_sq, hc_sq, full, MODE_ZEROING);
            vsel(hc_sq, hc_sq, zero, one_lane);
            vsts(hc_sq, hc_part, 0, NORM_B32, eight_lanes);
        } else if (do_hc_sq) {
            mem_bar(VST_VLD);
            RegTensor<float> hc_first, hc_rest;
            if constexpr (SplitPair) vbr(hc_first, 0.0f);
            vbr(hc_rest, 0.0f);
            for (uint16_t stream = 0; stream < Streams; ++stream) {
                RegTensor<float> value;
                if constexpr (SplitPair) {
                    vlds(value, out, stream * Columns, NORM);
                    vmula(hc_first, value, value, full, MODE_ZEROING);
                }
                for (uint16_t at = SplitPair ? 1 : 0; at < Chunks; ++at) {
                    vlds(value, out, stream * Columns + at * 64, NORM);
                    vmula(hc_rest, value, value, full, MODE_ZEROING);
                }
            }
            if constexpr (SplitPair) {
                vcadd(hc_first, hc_first, full, MODE_ZEROING);
                vsts(hc_first, hc_part, 0, ONEPT_B32, one_lane);
            }
            vcadd(hc_rest, hc_rest, full, MODE_ZEROING);
            vsts(hc_rest, hc_tail, 0, ONEPT_B32, one_lane);
        }
    }
}

template <typename Wire, int Columns>
struct PostBank {
    static constexpr int PanelBytes = Columns * sizeof(Wire);
    static constexpr int RemoteBytes = MaxRanks * PanelBytes;
    static constexpr int ResidualBytes = Streams * Columns * sizeof(float);
    static constexpr int PostBytes = 32;
    static constexpr int MixBytes = Streams * Streams * sizeof(float);
    static constexpr int Bytes = PanelBytes + RemoteBytes + 2 * ResidualBytes + PostBytes + MixBytes;

    WirePanel<Wire, Columns> own;
    Inbox<Wire, Columns> remote;
    Residual<Columns> residual;
    Residual<Columns> result;
    PostCoeff post;
    Mix mix;

    __aicore__ PostBank(int ranks, int base) : remote(ranks)
    {
        TASSIGN(own, base);
        TASSIGN(remote, base + PanelBytes);
        TASSIGN(residual, base + PanelBytes + RemoteBytes);
        TASSIGN(result, base + PanelBytes + RemoteBytes + ResidualBytes);
        TASSIGN(post, base + PanelBytes + RemoteBytes + 2 * ResidualBytes);
        TASSIGN(mix, base + PanelBytes + RemoteBytes + 2 * ResidualBytes + PostBytes);
    }
};

template <int Columns>
using ResidualGM = GlobalTensor<float, TileShape2D<float, Streams, Columns>, BaseShape2D<float, Streams, Width>>;

template <typename Wire, int Columns, Source Mode, bool LoadRemote = true>
__aicore__ __attribute__((always_inline)) inline void load_panel(PostBank<Wire, Columns>& bank, __gm__ Wire* part, __gm__ Wire* inbox,
                                 __gm__ float* x, __gm__ float* post, __gm__ float* mix,
                                 int rank, int tp, int rows, int lane, int width, int item)
{
    const int row = item / (Width / Columns);
    const int col = item % (Width / Columns) * Columns;
    __gm__ Wire* own_data = part + row * Width + col;
    if constexpr (Mode == Source::Gather) {
        const int owner = col / width;
        const int band_col = col % width;
        own_data = owner == rank ? part + row * width + band_col
                                 : inbox + ((lane * tp + owner) * rows + row) * width + band_col;
    }
    using PanelGM = GlobalTensor<Wire, TileShape2D<Wire, 1, Columns>, BaseShape2D<Wire, 1, Columns>>;
    PanelGM local(own_data);
    ResidualGM<Columns> source(x + row * Streams * Width + col);
    using PostGM = GlobalTensor<float, TileShape2D<float, 1, Streams>, BaseShape2D<float, 1, Streams>>;
    using MixGM = GlobalTensor<float, TileShape2D<float, 1, Streams * Streams>,
                               BaseShape2D<float, 1, Streams * Streams>>;
    PostGM p(post + row * Streams);
    MixGM m(mix + row * Streams * Streams);
    TLOAD(bank.own, local);
    TLOAD(bank.residual, source);
    TLOAD(bank.post, p);
    TLOAD(bank.mix, m);
    if constexpr (Mode != Source::Gather && LoadRemote) {
        if (tp > 1) {
            constexpr int Pitch = Width * sizeof(float) / sizeof(Wire);
            const int first = Mode == Source::Pair ? (rank + 4) % 8 : 0;
            const int ranks = Mode == Source::Pair ? 1 : tp;
            using GM = GlobalTensor<Wire, TileShape2D<Wire, DYNAMIC, Columns>,
                                    BaseShape2D<Wire, DYNAMIC, DYNAMIC>>;
            GM peers(inbox + ((lane * tp + first) * rows + row) * Pitch + col,
                     typename GM::Shape(ranks, Columns), typename GM::Stride(ranks, rows * Pitch));
            TLOAD(bank.remote, peers);
        }
    }
}

template <typename Wire, int Columns, Source Mode, event_t Event>
__aicore__ __attribute__((always_inline)) inline void store_panel(PostBank<Wire, Columns>& bank, __gm__ float* output, int rank, int tp, int item)
{
    wait_flag(PIPE_MTE2, PIPE_V, Event);
    const int local_rank = Mode == Source::Pair ? rank / 4 : rank;
    reduce_post<Wire, Columns, Mode>(bank.result.data(), bank.own.data(), bank.remote.data(),
                                   bank.residual.data(), bank.post.data(), bank.mix.data(), local_rank, tp);
    set_flag(PIPE_V, PIPE_MTE3, Event);
    wait_flag(PIPE_V, PIPE_MTE3, Event);
    ResidualGM<Columns> dst(output + item / (Width / Columns) * Streams * Width +
                            item % (Width / Columns) * Columns);
    TSTORE(dst, bank.result);
}

template <typename Wire, int Columns, Source Mode>
__aicore__ __attribute__((always_inline)) inline void post_entry(__gm__ int64_t* args, int width = Width)
{
    using Carrier = std::conditional_t<Mode == Source::Gather, bfloat16_t, float>;
    auto* part = reinterpret_cast<__gm__ Wire*>(data<Carrier>(args, 0));
    auto* inbox = reinterpret_cast<__gm__ Wire*>(data<Carrier>(args, 1));
    auto* x = data<float>(args, 2);
    auto* post = data<float>(args, 3);
    auto* mix = data<float>(args, 4);
    auto* epoch = data<int32_t>(args, 5);
    auto* output = data<float>(args, 6);
    const int rank = args[7], tp = args[8], rows = args[9];
    dcci(epoch, SINGLE_CACHE_LINE);
    const int lane = (epoch[0] + args[10] - 1) % 2;
    const int workers = get_block_num(args);
    const int items = rows * (Width / Columns);
    const int inbox_ranks = Mode == Source::Mesh ? tp : 1;
    PostBank<Wire, Columns> first(inbox_ranks, 0);
    PostBank<Wire, Columns> second(inbox_ranks, first.Bytes);
    for (int item = get_block_idx(args); item < items; item += 2 * workers) {
        const int next = item + workers;
        load_panel<Wire, Columns, Mode>(first, part, inbox, x, post, mix, rank, tp, rows, lane, width, item);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        if (next < items) {
            load_panel<Wire, Columns, Mode>(second, part, inbox, x, post, mix, rank, tp, rows, lane, width, next);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        }
        store_panel<Wire, Columns, Mode, EVENT_ID0>(first, output, rank, tp, item);
        if (next < items) {
            store_panel<Wire, Columns, Mode, EVENT_ID1>(second, output, rank, tp, next);
        }
        if (item + 2 * workers < items) {
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        }
    }
    pipe_barrier(PIPE_MTE3);
}
}  // namespace dsv41::comm
#endif
