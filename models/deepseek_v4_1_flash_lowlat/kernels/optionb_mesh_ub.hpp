// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once

#include "comm_hc_post.hpp"
#include "optionb_mesh_prenorm.hpp"

namespace dsv41::mesh_ub {

inline constexpr int ShardAcquired = 9;
inline constexpr int BothShardsReady = 10;

#ifdef __DAV_CUBE__
__aicore__ inline void await_acquired_shards()
{
    wait_intra_block(PIPE_S, ShardAcquired);
    wait_intra_block(PIPE_S, ShardAcquired + 16);
}

__aicore__ inline void release_acquired_shards()
{
    await_acquired_shards();
    set_intra_block(PIPE_S, BothShardsReady);
    set_intra_block(PIPE_S, BothShardsReady + 16);
}
#endif

#ifdef __DAV_VEC__
struct MeshPanel {
    __gm__ bfloat16_t* local;
    __gm__ bfloat16_t* inbox;
    __gm__ float* residual;
    __gm__ float* pre;
    __gm__ float* post;
    __gm__ float* mix;
    __gm__ float* output;
    __gm__ float* next_squares;
    mesh_prenorm::resident::ResidentRms rms;
    int rank;
    int peers;
    int slot;
    // A full-MIX join in MK1 or MK2 gates the next residual consumer.
    bool publish_before_residual = false;
    __gm__ float* rms_slots = nullptr;
};

__aicore__ inline void signal_acquired_shard()
{
    dsb(DSB_DDR);
    set_intra_block(PIPE_S, ShardAcquired);
}

__aicore__ inline void publish_acquired_shard()
{
    signal_acquired_shard();
    wait_intra_block(PIPE_S, BothShardsReady);
    dsb(DSB_DDR);
}
#endif

#ifdef __DAV_VEC__
template <int Columns>
__tf__ __aicore__ inline void residual_squares(
    typename dsv41::comm::Residual<Columns>::TileDType __in__ residual,
    pto::Tile<pto::TileType::Vec, float, 1, 8>::TileDType __out__ partial)
{
    auto* x = (__ubuf__ float*)__cce_get_tile_ptr(residual);
    auto* sums = (__ubuf__ float*)__cce_get_tile_ptr(partial);
    __VEC_SCOPE__ {
        mem_bar(VST_VLD);
        const auto lanes = pset_b32(PAT_ALL);
        RegTensor<float> acc, values;
        vbr(acc, 0.0f);
        for (uint16_t i = 0; i < 4 * Columns; i += 64) {
            vlds(values, x, i, NORM);
            vmula(acc, values, values, lanes, MODE_ZEROING);
        }
        vcadd(acc, acc, lanes, MODE_ZEROING);
        vsts(acc, sums, 0, ONEPT_B32, pset_b32(PAT_VL1));
    }
}

template <int Columns>
__tf__ __aicore__ inline void contract_residual_panel(
    typename dsv41::comm::Residual<Columns>::TileDType __in__ residual,
    dsv41::comm::PostCoeff::TileDType __in__ prior, int contracted, int partial)
{
    auto* x = (__ubuf__ float*)__cce_get_tile_ptr(residual);
    auto* pre = (__ubuf__ float*)__cce_get_tile_ptr(prior);
    __VEC_SCOPE__ {
        mem_bar(VST_VLD);
        const auto lanes = pset_b32(PAT_ALL);
        RegTensor<float> squares;
        vbr(squares, 0.0f);
        for (uint16_t col = 0; col < Columns; col += 64) {
            RegTensor<float> x0, x1, x2, x3, c;
            vlds(x0, x, col, NORM);
            vlds(x1, x, Columns + col, NORM);
            vlds(x2, x, 2 * Columns + col, NORM);
            vlds(x3, x, 3 * Columns + col, NORM);
            vlds(c, pre, 0, BRC_B32);
            vmul(x0, x0, c, lanes, MODE_ZEROING);
            vlds(c, pre, 1, BRC_B32);
            vmul(x1, x1, c, lanes, MODE_ZEROING);
            vlds(c, pre, 2, BRC_B32);
            vmul(x2, x2, c, lanes, MODE_ZEROING);
            vlds(c, pre, 3, BRC_B32);
            vmul(x3, x3, c, lanes, MODE_ZEROING);
            vadd(x0, x0, x1, lanes, MODE_ZEROING);
            vadd(x2, x2, x3, lanes, MODE_ZEROING);
            vadd(x0, x0, x2, lanes, MODE_ZEROING);
            vsts(x0, reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(contracted)), col, NORM_B32, lanes);
            vmul(x0, x0, x0, lanes, MODE_ZEROING);
            vadd(squares, squares, x0, lanes, MODE_ZEROING);
        }
        vcadd(squares, squares, lanes, MODE_ZEROING);
        vsts(squares, reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(partial)), 0, NORM_B32, pset_b32(PAT_VL1));
    }
}

template <int Columns, int Count, int First, int RankRows, bool SelfInInbox, int Base>
struct PanelWork {
    using Wire = bfloat16_t;
    using Bank = comm::PostBank<Wire, Columns>;
    using Partial = mesh_prenorm::resident::RmsRow<float, 8>;
    using Output = pto::Tile<pto::TileType::Vec, float, Count * comm::Streams, Columns>;
    using OutputGM = pto::GlobalTensor<float, pto::TileShape2D<float, Count * comm::Streams, Columns>,
                                      pto::BaseShape2D<float, Count * comm::Streams, comm::Width>>;
    static constexpr int Pre = Base + Count * Bank::Bytes;
    static constexpr int Contracted = Pre + Count * 32;
    static constexpr int Partials = Contracted + Count * Columns * sizeof(float);
    static constexpr int HcParts = Partials + Count * 32;
    static constexpr int Result = HcParts + Count * 32;
    static constexpr int Scratch = Result + Count * comm::Streams * Columns * sizeof(float);
    // The tap scratch and the preloaded gains have disjoint addresses.
    static constexpr int TapScratch = Scratch + 12 * 1024;
    static constexpr int End = Scratch + 16 * 1024;
    static_assert(End <= 192 * 1024);

    const MeshPanel& panel;
    int column;
    int worker;

    __aicore__ inline void load_local() const
    {
        using namespace pto;
        using namespace comm;
        using WireGM = GlobalTensor<Wire, TileShape2D<Wire, 1, Columns>, BaseShape2D<Wire, 1, Columns>>;
        using GainGM = GlobalTensor<float, TileShape2D<float, 1, Streams>, BaseShape2D<float, 1, Streams>>;
        using MixGM = GlobalTensor<float, TileShape2D<float, 1, Streams * Streams>,
                                   BaseShape2D<float, 1, Streams * Streams>>;
        for (int row = 0; row < Count; ++row) {
            const int physical = First + row;
            Bank bank(panel.peers, Base + row * Bank::Bytes);
            if constexpr (!SelfInInbox) {
                WireGM part(panel.local + physical * Width + column);
                TLOAD(bank.own, part);
            }
            ResidualGM<Columns> x(panel.residual + physical * Streams * Width + column);
            GainGM p(panel.post + physical * Streams);
            MixGM m(panel.mix + physical * Streams * Streams);
            GainGM h(panel.pre + physical * Streams);
            PostCoeff prior;
            TASSIGN(prior, Pre + row * 32);
            TLOAD(bank.residual, x);
            TLOAD(bank.post, p);
            TLOAD(bank.mix, m);
            TLOAD(prior, h);
        }
    }

    __aicore__ inline void store_residual() const
    {
        using namespace pto;
        Output x;
        TASSIGN(x, Result);
        OutputGM dest(panel.output + First * comm::Streams * comm::Width + column);
        TSTORE(dest, x);
    }

    __aicore__ inline void load_remote() const
    {
        using namespace pto;
        using namespace comm;
        using PeerGM = GlobalTensor<Wire, TileShape2D<Wire, DYNAMIC, Columns>,
                                   BaseShape2D<Wire, DYNAMIC, DYNAMIC>>;
        for (int row = 0; row < Count; ++row) {
            Bank bank(panel.peers, Base + row * Bank::Bytes);
            PeerGM source(panel.inbox + (panel.slot * panel.peers * RankRows + First + row) * Width + column,
                          {panel.peers, Columns}, {panel.peers, RankRows * Width});
            TLOAD<TLoadL2Hint::NotAllocDrop>(bank.remote, source);
        }
    }

    __aicore__ inline void post() const
    {
        using namespace pto;
        using namespace comm;
        constexpr int Workers = mesh_prenorm::resident::ArrivalSlots;
        for (int row = 0; row < Count; ++row) {
            Bank bank(panel.peers, Base + row * Bank::Bytes);
            TASSIGN(bank.result, Result + row * Streams * Columns * sizeof(float));
            reduce_post<Wire, Columns, Source::Mesh, false, false, SelfInInbox, SelfInInbox ? MaxRanks : 0>(
                bank.result.data(), bank.own.data(), bank.remote.data(), bank.residual.data(),
                bank.post.data(), bank.mix.data(), panel.rank, panel.peers);
        }
        Partial partial;
        if (panel.next_squares) {
            for (int row = 0; row < Count; ++row) {
                Bank bank(panel.peers, Base + row * Bank::Bytes);
                TASSIGN(bank.result, Result + row * Streams * Columns * sizeof(float));
                TASSIGN(partial, HcParts + row * 32);
                residual_squares<Columns>(bank.result.data(), partial.data());
            }
        }
        for (int row = 0; row < Count; ++row) {
            Bank bank(panel.peers, Base + row * Bank::Bytes);
            TASSIGN(bank.result, Result + row * Streams * Columns * sizeof(float));
            PostCoeff prior;
            TASSIGN(prior, Pre + row * 32);
            contract_residual_panel<Columns>(bank.result.data(), prior.data(),
                Contracted + row * Columns * sizeof(float), Partials + row * 32);
        }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        if (!panel.publish_before_residual) store_residual();
        if (!panel.rms.payload) return;

        const int index = First * Workers + worker;
        TASSIGN(partial, Partials);
        pto_copy_ubuf_to_gm_align_v2(reinterpret_cast<__gm__ uint8_t*>(panel.rms.squares + index),
            (__ubuf__ uint8_t*)partial.data(), 0, Count, sizeof(float), 0, Workers * sizeof(float), 32);
        if (panel.next_squares) {
            TASSIGN(partial, HcParts);
            pto_copy_ubuf_to_gm_align_v2(reinterpret_cast<__gm__ uint8_t*>(panel.next_squares + index),
                (__ubuf__ uint8_t*)partial.data(), 0, Count, sizeof(float), 0, Workers * sizeof(float), 32);
        }
    }

    static constexpr int Statistics = Scratch + Columns * sizeof(bfloat16_t);

    __aicore__ inline void preload_gain() const
    {
        if (panel.rms.payload) mesh_prenorm::resident::load_gain<Columns>(panel.rms, column, Scratch);
    }

    __aicore__ inline void load_statistics() const
    {
        mesh_prenorm::resident::load_statistics<Count, First>(panel.rms, Statistics);
    }

    template <bool Last>
    __aicore__ inline void normalize(int statistics = Statistics) const
    {
        mesh_prenorm::resident::emit_resident<Columns, Count, First, Last>(
            panel.rms, column, Contracted, Scratch, statistics);
    }

    template <typename Tap>
    __aicore__ inline void capture(const Tap& tap) const
    {
        if (tap.address) tap.template capture<Columns, Count, First>(column, Result, TapScratch);
    }
};

template <int Count, int First, int RankRows, bool SelfInInbox, bool Last, int Columns, int Other = 0,
          typename Acquire, typename Tap, typename Retire>
__aicore__ inline void run_panels(const MeshPanel& panel, int col, int worker,
                                Acquire acquire, const Tap& tap, Retire retire)
{
    using FirstPanel = PanelWork<Columns, Count, First, RankRows, SelfInInbox, 0>;
    FirstPanel first{panel, col, worker};
    first.load_local();
    first.preload_gain();
    if constexpr (Other > 0) {
        PanelWork<Other, Count, First, RankRows, SelfInInbox, FirstPanel::End> second{
            panel, col + Columns, worker + 1};
        second.load_local();
        second.preload_gain();
        acquire();
        first.load_remote();
        second.load_remote();
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        first.post();
        second.post();
        if (!panel.rms.payload) return;
        retire();
        first.capture(tap);
        second.capture(tap);
        pto::SYNCALL<pto::SyncCoreType::AIVOnly>();
        // The two column panels use the same RMS partials for these rows.
        first.load_statistics();
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        first.template normalize<Last>();
        second.template normalize<Last>(FirstPanel::Statistics);
        if (panel.publish_before_residual) {
            mesh_publication::publish_rms();
            first.store_residual();
            second.store_residual();
        }
    } else {
        acquire();
        first.load_remote();
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        first.post();
        if (!panel.rms.payload) return;
        retire();
        first.capture(tap);
        pto::SYNCALL<pto::SyncCoreType::AIVOnly>();
        first.load_statistics();
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        first.template normalize<Last>();
        if (panel.publish_before_residual) {
            mesh_publication::publish_rms();
            first.store_residual();
        }
    }
    retire();
}

template <int Columns, int Count, int First, int RankRows, bool SelfInInbox, bool SplitPair, int Base>
struct FusedPanelWork {
    using Wire = bfloat16_t;
    using OwnRow = comm::WirePanel<Wire, Columns>;
    using RemoteRow = comm::Inbox<Wire, Columns>;
    using ResRow = comm::Residual<Columns>;
    using ResAll = pto::Tile<pto::TileType::Vec, float, Count * comm::Streams, Columns>;
    using ResAllGM = pto::GlobalTensor<float, pto::TileShape2D<float, Count * comm::Streams, Columns>,
                                       pto::BaseShape2D<float, Count * comm::Streams, comm::Width>>;
    using CoeffAll = pto::Tile<pto::TileType::Vec, float, 1, 16, pto::BLayout::RowMajor, 1, Count * comm::Streams>;
    using MixAll = pto::Tile<pto::TileType::Vec, float, 1, 64, pto::BLayout::RowMajor, 1, Count * comm::Streams * comm::Streams>;
    using Partial = mesh_prenorm::resident::RmsRow<float, 8>;

    static constexpr int PartialWords = Columns == 320 ? 4 : SplitPair ? 2 : 1;
    static constexpr int OwnBytes = SelfInInbox ? 256 : Count * Columns * sizeof(Wire);
    static constexpr int RemoteRowBytes = comm::MaxRanks * Columns * sizeof(Wire);
    static constexpr int ResRowBytes = comm::Streams * Columns * sizeof(float);
    static constexpr int OwnOff = Base;
    static constexpr int RemoteOff = OwnOff + OwnBytes;
    static constexpr int ResidualOff = RemoteOff + Count * RemoteRowBytes;
    static constexpr int PostOff = ResidualOff + Count * ResRowBytes;
    static constexpr int MixOff = PostOff + Count * 32 + 64;
    static constexpr int PreOff = MixOff + Count * 64 + 64;
    static constexpr int Contracted = PreOff + Count * 32 + 64;
    static constexpr int Partials = Contracted + Count * Columns * sizeof(float);
    static constexpr int HcParts = Partials + Count * 32;
    static constexpr int Result = HcParts + Count * 32;
    static constexpr int Scratch = Result + Count * ResRowBytes;
    static constexpr int Statistics = Scratch + Columns * sizeof(bfloat16_t);
    static constexpr int TapScratch = Scratch + 12 * 1024;
    static constexpr int End = Scratch + 16 * 1024;
    static_assert(End <= 192 * 1024);
    static_assert(TapScratch + 6 * Columns <= End);
    static_assert(!SplitPair || (Count <= 3 && TapScratch +
        mesh_prenorm::resident::SquareSlots<PartialWords>::Cols * sizeof(float) <= End));
    static constexpr int PadRows = First != 0 ? mesh_prenorm::resident::MaxRows - First - Count : 0;
    static_assert(TapScratch >= Statistics + Count * mesh_prenorm::resident::ArrivalSlots * sizeof(float) +
        (Count + PadRows) * Columns * (sizeof(bfloat16_t) + sizeof(uint8_t)) + Columns / KTile * M * Groups);

    const MeshPanel& panel;
    int column;
    int worker;

    __aicore__ inline void load_local() const
    {
        using namespace pto;
        using namespace comm;
        if constexpr (!SelfInInbox) {
            using WireAll = Tile<TileType::Vec, Wire, Count, Columns>;
            using WireAllGM = GlobalTensor<Wire, TileShape2D<Wire, Count, Columns>, BaseShape2D<Wire, Count, Width>>;
            WireAll own;
            TASSIGN(own, OwnOff);
            WireAllGM src(panel.local + First * Width + column);
            TLOAD(own, src);
        }
        ResAll res;
        TASSIGN(res, ResidualOff);
        ResAllGM res_gm(panel.residual + First * Streams * Width + column);
        TLOAD(res, res_gm);

        using GainGM = GlobalTensor<float, TileShape2D<float, 1, Streams>, BaseShape2D<float, 1, Streams>>;
        using MixGM = GlobalTensor<float, TileShape2D<float, 1, Streams * Streams>,
                                   BaseShape2D<float, 1, Streams * Streams>>;
        for (int row = 0; row < Count; ++row) {
            const int physical = First + row;
            PostCoeff post_t, pre_t;
            Mix mix_t;
            TASSIGN(post_t, PostOff + row * 32);
            TASSIGN(mix_t, MixOff + row * 64);
            TASSIGN(pre_t, PreOff + row * 32);
            GainGM p(panel.post + physical * Streams);
            MixGM m(panel.mix + physical * Streams * Streams);
            GainGM h(panel.pre + physical * Streams);
            TLOAD(post_t, p);
            TLOAD(mix_t, m);
            TLOAD(pre_t, h);
        }
    }

    __aicore__ inline void store_residual() const
    {
        using namespace pto;
        ResAll x;
        TASSIGN(x, Result);
        ResAllGM dest(panel.output + First * comm::Streams * comm::Width + column);
        TSTORE(dest, x);
    }

    __aicore__ inline void load_remote() const
    {
        using namespace pto;
        using namespace comm;
        using PeerGM = GlobalTensor<Wire, TileShape2D<Wire, DYNAMIC, Columns>,
                                   BaseShape2D<Wire, DYNAMIC, DYNAMIC>>;
        for (int row = 0; row < Count; ++row) {
            RemoteRow remote(panel.peers);
            TASSIGN(remote, RemoteOff + row * RemoteRowBytes);
            PeerGM source(panel.inbox + (panel.slot * panel.peers * RankRows + First + row) * Width + column,
                          {panel.peers, Columns}, {panel.peers, RankRows * Width});
            TLOAD<TLoadL2Hint::NotAllocDrop>(remote, source);
        }
    }

    __aicore__ inline void post() const
    {
        using namespace pto;
        using namespace comm;
        const bool do_hc = panel.next_squares != nullptr;
        for (int row = 0; row < Count; ++row) {
            PostCoeff post_t, pre_t;
            Mix mix_t;
            TASSIGN(post_t, PostOff + row * 32);
            TASSIGN(mix_t, MixOff + row * 64);
            TASSIGN(pre_t, PreOff + row * 32);
            OwnRow own;
            RemoteRow remote(panel.peers);
            ResRow residual, result;
            TASSIGN(own, SelfInInbox ? OwnOff : OwnOff + row * Columns * sizeof(Wire));
            TASSIGN(remote, RemoteOff + row * RemoteRowBytes);
            TASSIGN(residual, ResidualOff + row * ResRowBytes);
            TASSIGN(result, Result + row * ResRowBytes);
            reduce_post_fused<Wire, Columns, SelfInInbox, SelfInInbox ? MaxRanks : 0, SplitPair>(
                result.data(), own.data(), remote.data(), residual.data(),
                post_t.data(), mix_t.data(), pre_t.data(),
                Contracted + row * Columns * sizeof(float),
                Partials + row * 32,
                HcParts + row * 32,
                panel.rank, panel.peers, do_hc);
        }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        if (!panel.publish_before_residual) store_residual();
        if (!panel.rms.payload) return;

        if constexpr (SplitPair) {
            using namespace mesh_prenorm::resident;
            PackedSquares<Count, PartialWords> packed;
            Partial partial;
            TASSIGN(packed, TapScratch);
            TASSIGN(partial, Partials);
            pack_squares<Count, PartialWords>(packed.data(), partial.data());
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            mesh_prenorm::resident::RowGM<float, decltype(packed)::Cols> slot(square_half() + worker / PartialWords * SquareSlotWords);
            TSTORE(slot, packed);
        } else {
            store_partials(panel.rms.squares, Partials);
            store_hc_partials();
        }
    }

    __aicore__ inline void store_partials(__gm__ float* output, int source) const
    {
        using namespace pto;
        constexpr int Workers = mesh_prenorm::resident::ArrivalSlots;
        Partial partial;
        TASSIGN(partial, source);
        pto_copy_ubuf_to_gm_align_v2(reinterpret_cast<__gm__ uint8_t*>(output + First * Workers + worker),
            (__ubuf__ uint8_t*)partial.data(), 0, Count, PartialWords * sizeof(float), 0, Workers * sizeof(float), 32);
    }

    __aicore__ inline void store_hc_partials() const
    {
        if (panel.next_squares) store_partials(panel.next_squares, HcParts);
    }

    __aicore__ inline void preload_gain() const
    {
        if (panel.rms.payload) mesh_prenorm::resident::load_gain<Columns>(panel.rms, column, Scratch);
    }

    __aicore__ inline void load_statistics() const
    {
        using namespace mesh_prenorm::resident;
        if constexpr (SplitPair) {
            SquareSlots<PartialWords> slots;
            TASSIGN(slots, TapScratch);
            RowGM<float, decltype(slots)::Cols> source(square_half());
            TLOAD(slots, source);
        } else {
            mesh_prenorm::resident::load_statistics<Count, First>(panel.rms, Statistics);
        }
    }

    __aicore__ inline void unpack_statistics() const
    {
        if constexpr (SplitPair) {
            using namespace mesh_prenorm::resident;
            SquareSlots<PartialWords> slots;
            RmsRow<float, ArrivalSlots> statistics;
            TASSIGN(slots, TapScratch);
            TASSIGN(statistics, Statistics);
            unpack_squares<Count, PartialWords>(statistics.data(), slots.data());
            // The next VF loads the gathered words from UB.
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        }
    }

    __aicore__ inline __gm__ float* square_half() const
    {
        return panel.rms_slots + (First == 0 ? 0 : mesh_prenorm::resident::SquareHalfWords);
    }

    template <bool Last>
    __aicore__ inline void prime_codes() const
    {
        constexpr int PadRows = Last && First + Count < mesh_prenorm::resident::MaxRows
            ? mesh_prenorm::resident::MaxRows - First - Count : 0;
        constexpr int StoreRows = Count + PadRows;
        constexpr int Norm = Columns * sizeof(bfloat16_t) + Count * mesh_prenorm::resident::ArrivalSlots * sizeof(float);
        constexpr int Payload = Norm + StoreRows * Columns * sizeof(bfloat16_t);
        constexpr int Scales = Payload + StoreRows * Columns;
        mesh_prenorm::resident::ScalePanel<Columns> codes;
        TASSIGN(codes, Scratch + Scales);
        pto::TEXPANDS(codes, static_cast<uint8_t>(ScaleOne));
    }

    template <bool Last>
    __aicore__ inline void normalize() const
    {
        mesh_prenorm::resident::emit_resident<Columns, Count, First, Last, true>(
            panel.rms, column, Contracted, Scratch, Statistics);
    }

    template <typename Tap>
    __aicore__ inline void capture(const Tap& tap) const
    {
        if (tap.address) tap.template capture<Columns, Count, First>(column, Result, TapScratch);
    }
};

template <int Count, int First, int RankRows, bool SelfInInbox, bool Last, int Columns, bool SplitPair,
          typename Acquire, typename Tap, typename Retire>
__aicore__ inline void run_fused(const MeshPanel& panel, int col, int worker,
                                 Acquire acquire, const Tap& tap, Retire retire)
{
    FusedPanelWork<Columns, Count, First, RankRows, SelfInInbox, SplitPair, 0> work{panel, col, worker};
    work.load_local();
    work.preload_gain();
    acquire();
    work.load_remote();
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    work.post();
    if (!panel.rms.payload) return;
    retire();
    work.capture(tap);
    pto::SYNCALL<pto::SyncCoreType::AIVOnly>();
    work.load_statistics();
    work.template prime_codes<Last>();
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    work.unpack_statistics();
    work.template normalize<Last>();
    if (panel.publish_before_residual) mesh_publication::publish_rms();
    if constexpr (SplitPair) work.store_hc_partials();
    if (panel.publish_before_residual) work.store_residual();
    retire();
}

template <int Count, int First, int RankRows, bool SelfInInbox, bool Last, bool Split,
          typename Acquire, typename Tap, typename Retire>
__aicore__ inline void run(const MeshPanel& panel, int worker, Acquire acquire, const Tap& tap, Retire retire)
{
    const int base = worker / 4 * 320;
    const int lane = worker % 4;
    if constexpr (Split) {
        if (lane == 0)
            run_fused<Count, First, RankRows, SelfInInbox, Last, 128, true>(panel, base, worker, acquire, tap, retire);
        else
            run_fused<Count, First, RankRows, SelfInInbox, Last, 192, true>(panel, base + 128, worker, acquire, tap, retire);
    } else {
        if (lane == 3)
            run_fused<Count, First, RankRows, SelfInInbox, Last, 128, false>(panel, base + 192, worker, acquire, tap, retire);
        else
            run_fused<Count, First, RankRows, SelfInInbox, Last, 64, false>(
                panel, base + lane * 64, worker, acquire, tap, retire);
    }
}
#endif

}  // namespace dsv41::mesh_ub
