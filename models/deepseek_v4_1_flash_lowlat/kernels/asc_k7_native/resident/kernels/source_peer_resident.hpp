// Exact fine Source all-gather. Each sender owns both epoch banks.
#pragma once

namespace dsv41::aux::source_scan {
#ifdef __DAV_VEC__
constexpr int SourceOffersFlag = 8;
constexpr int SourcePeersFlag = pto::SYNC_AIV_ONLY_ALL;
constexpr int SourcePublishLane = 7;
constexpr int SourceLogicalReady = 9;

#include "source_coarse_resident.hpp"
#include "source_priority_runs.hpp"

__aicore__ inline __gm__ uint32_t* source_ready(const __gm__ Mesh& mesh)
{
    static_assert(SignalWords == dsv41_k7::source_peer_layout::kWordsPerRank);
    static_assert(MaxRanks == dsv41_k7::source_peer_layout::kWorld);
    const auto word = dsv41_k7::source_peer_layout::ready_word(mesh.phase, mesh.epoch);
    return pointer<uint32_t>(mesh.flags) + word;
}

// Private local-L2 per-peer arrival slot in fine.flags. Disjoint from
// ready_word (29, 31) and failure_word (28, 30), 128 B cacheline-isolated per
// peer, and double-buffered by epoch_bank so consecutive steps never alias.
__aicore__ inline __gm__ uint32_t* source_arrival_word(const __gm__ Mesh& mesh, int peer)
{
    const auto bank = dsv41_k7::source_peer_layout::epoch_bank(mesh.epoch, mesh.phase);
    const auto word = (mesh.phase * MaxRanks + static_cast<unsigned>(peer)) * SignalWords + bank;
    return pointer<uint32_t>(mesh.flags) + word;
}

__aicore__ inline void source_arrive(int flag)
{
    ffts_cross_core_sync(PIPE_V, pto::getFFTSMsg(0x0, flag));
}

__aicore__ __attribute__((noinline)) inline bool observe_source_ready(
    const __gm__ Mesh& mesh, int peer, uint32_t epoch)
{
    auto* remote = peer_address(source_ready(mesh), mesh, peer);
    for (uint32_t attempts = 0; attempts < 1000000; ++attempts) {
        if (__builtin_cce_ld_dev(remote, 0) >= epoch) return true;
    }
    return false;
}

__aicore__ inline __gm__ uint32_t* peer_offer(const __gm__ Mesh& mesh, int row, int peer)
{
    auto* own = direct_offer(mesh, row);
    return peer == mesh.rank ? own : peer_address(own, mesh, peer);
}

#if DSV41_PROFILE_MODE == 1
__aicore__ inline uint32_t source_prefix_tail_mask(ScoreSort& sort)
{
    // A real 129th element is needed exactly when it reaches the final
    // 512th priority. Valid priorities include the unique logical ID.
    WordTile<2 * ScoreWords> result;
    TASSIGN(result, 3 * ScoreBytes);
    PtoSetWaitFlag<PIPE_V, PIPE_S>();
    const auto cutoff = __builtin_bit_cast(float, result.GetValue(2 * (Top - 1)));
    uint32_t mask = 0;
    for (unsigned peer = 0; peer < MaxRanks; ++peer) {
        const auto tail = sort.records.GetValue(peer * Top + ScanPage);
        if (tail != InvalidPriority && __builtin_bit_cast(float, tail) >= cutoff) mask |= 1u << peer;
    }
    return mask;
}
#endif

template <bool Physical, typename Trace>
__aicore__ __attribute__((noinline)) inline void merge_source_offers(
    __gm__ int64_t* args, const __gm__ Mesh& mesh, int row, const Trace& trace)
{
    static_assert(MaxRanks == 8 && ScoreWords == MaxRanks * Top);
    ScoreSort sort;
    WordTile<Top> ids;
    TASSIGN(ids, SelectedUb);
    const auto pull = trace.begin_peer();
    for (int hop = 0; hop < MaxRanks; ++hop) {
        const int peer = mesh.rank ^ ((row + hop) & (MaxRanks - 1));
        Tile<TileType::Vec, uint32_t, 1, Top> offer;
        TASSIGN(offer, peer * Top * sizeof(uint32_t));
        GM<uint32_t, 1, Top> source(peer_offer(mesh, row, peer));
        TLOAD<TLoadL2Hint::NotAllocKeep>(offer, source);
    }
    PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
    trace.end_direct_peer(pull, false);
    const auto global = trace.begin_peer();
    if constexpr (Physical) exact_peer_top(sort.records.data(), sort.a.data(), sort.b.data());
    else rank_scores<Top, true, false, 0, Top>(sort.records.data(), sort.ids.data(), sort.keys.data(),
                                          sort.a.data(), sort.b.data(), MaxRanks * Top);
    unpack_priorities(sort.a.data(), ids.data());
    PtoSetWaitFlag<PIPE_V, PIPE_S>();
    WordTile<Top> keys;
    WordTile<2 * Top> a,b;
    TASSIGN(keys, 2 * ScoreBytes);
    TASSIGN(a, 3 * ScoreBytes);
    TASSIGN(b, 5 * ScoreBytes);
#if DSV41_PROFILE_MODE == 1
    const auto tail_mask = source_prefix_tail_mask(sort);
#endif
    sort_selected<Top>(ids.data(), keys.data(), a.data(), b.data(), Top);
    // Compare logical IDs before translating them. A page permutation
    // may reorder physical IDs and cannot participate in the tie break.
    if constexpr (Physical) map_long_fine(args, row, ids);
    GlobalRow<Top> output(phase2_data<int32_t>(args, 3) + row * Top);
    PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
    TSTORE(output, ids);
    trace.end_direct_peer(global, true);
#if DSV41_PROFILE_MODE == 1
    trace.record_source_tail(tail_mask);
#endif
}

// Burst-parallel 7-peer Top-512 merge for fixed S8 physical selection:
// - Overlaps page_table preload AND own-offer UB interleave with SourcePeersFlag
//   wait (zero GM self-reload, zero serialized peer polling/arrival batches).
// - Burst-loads all 7 remote offers concurrently in 1 HCCS wave (~0.58 us/L),
//   then runs depth-2 Suspend vmrgsort4 + fused unpack/key/sort-512/remap (~1.5 us/L).
template <bool LoadOwnFromGm = false, typename Trace>
__aicore__ __attribute__((noinline)) inline bool merge_source_offers_burst(
    __gm__ int64_t* args, const __gm__ Mesh& mesh, int row, __gm__ uint32_t* failure, const Trace& trace)
{
    static_assert(MaxRanks == 8 && ScoreWords == MaxRanks * Top);
    constexpr int PageTableUb = 144 * 1024;
    static_assert(SelectedUb + Top * sizeof(uint32_t) <= PageTableUb);
    static_assert(PageTableUb + PageCapacity * sizeof(int32_t) <= 248 * 1024);

    ScoreSort sort;
    WordTile<Top> ids;
    TASSIGN(ids, SelectedUb);
    ScoreRecords own_src;
    TASSIGN(own_src, SelectedUb);
#if DSV41_PROFILE_MODE == 1
    uint32_t tail_words[MaxRanks];
    if constexpr (!LoadOwnFromGm) {
        PtoSetWaitFlag<PIPE_V, PIPE_S>();
        tail_words[mesh.rank] = static_cast<uint32_t>(ids.GetValue(ScanPage));
    }
#endif
    if constexpr (LoadOwnFromGm) {
        Tile<TileType::Vec, uint32_t, 1, Top> own_load;
        TASSIGN(own_load, SelectedUb);
        GM<uint32_t, 1, Top> own_gm(direct_offer(mesh, row));
        TLOAD<TLoadL2Hint::NotAllocKeep>(own_load, own_gm);
    }

    // Overlap page_table preload + own Top-512 interleave with SourcePeersFlag wait.
    auto* request = phase2_data<int32_t>(args, 1);
    auto* pages = phase2_data<int32_t>(args, 2);
    const int page_rows = args[9], page_count = args[10];
    const int anchor = ::dsv41::load_device_i32(request);
    const bool fast_map = (page_rows == 64 || page_rows == 128) && page_count > 0 && page_count <= PageCapacity;
    if (fast_map) {
        PageTile table(page_count);
        TASSIGN(table, PageTableUb);
        using Shape = TileShape2D<int32_t, 1, DYNAMIC>;
        using Stride = pto::Stride<1, 1, 1, DYNAMIC, 1>;
        GlobalTensor<int32_t, Shape, Stride> page_view(pages, Shape(1, page_count),
                                                      Stride(1, 1, 1, page_count, 1));
        TLOAD(table, page_view);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    }
    if constexpr (LoadOwnFromGm) {
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
#if DSV41_PROFILE_MODE == 1
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
        tail_words[mesh.rank] = static_cast<uint32_t>(ids.GetValue(ScanPage));
#endif
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }
    interleave_offers(own_src.data(), sort.a.data(), Top);

    wait_flag_dev(PIPE_S, SourcePeersFlag);
    dsb(DSB_DDR);
    if (static_cast<uint32_t>(__builtin_cce_ld_dev(failure, 0)) == mesh.epoch) {
        if (fast_map) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
        return false;
    }

    const auto pull = trace.begin_peer();
    int slot = 0;
    for (int hop = 0; hop < MaxRanks; ++hop) {
        const int peer = mesh.rank ^ ((row + hop) & (MaxRanks - 1));
        if (peer == static_cast<int>(mesh.rank)) continue;
        Tile<TileType::Vec, uint32_t, 1, Top> offer;
        TASSIGN(offer, slot * Top * sizeof(uint32_t));
        GM<uint32_t, 1, Top> source(peer_offer(mesh, row, peer));
        TLOAD<TLoadL2Hint::NotAllocKeep>(offer, source);
        ++slot;
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    trace.end_direct_peer(pull, false);

    const auto global = trace.begin_peer();
#if DSV41_PROFILE_MODE == 1
    {
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
        int s2 = 0;
        for (int hop = 0; hop < MaxRanks; ++hop) {
            const int peer = mesh.rank ^ ((row + hop) & (MaxRanks - 1));
            if (peer == static_cast<int>(mesh.rank)) continue;
            Tile<TileType::Vec, uint32_t, 1, Top> offer;
            TASSIGN(offer, s2 * Top * sizeof(uint32_t));
            tail_words[peer] = offer.GetValue(ScanPage);
            ++s2;
        }
    }
#endif
    exact_peer_top_ub_rem7(sort.records.data(), sort.a.data(), sort.b.data());
#if DSV41_PROFILE_MODE == 1
    uint32_t tail_mask = 0;
    {
        WordTile<2 * ScoreWords> res_view;
        TASSIGN(res_view, 3 * ScoreBytes);
        PtoSetWaitFlag<PIPE_V, PIPE_S>();
        const auto cutoff = __builtin_bit_cast(float, res_view.GetValue(2 * (Top - 1)));
        for (unsigned p = 0; p < MaxRanks; ++p) {
            if (tail_words[p] != InvalidPriority && __builtin_bit_cast(float, tail_words[p]) >= cutoff)
                tail_mask |= 1u << p;
        }
    }
#endif
    WordTile<Top> keys;
    WordTile<2 * Top> sa, sb;
    TASSIGN(keys, 2 * ScoreBytes);
    TASSIGN(sa, 3 * ScoreBytes);
    TASSIGN(sb, 5 * ScoreBytes);
    unpack_and_key_priorities(sort.a.data(), ids.data(), keys.data());
    sort_512_keyed(ids.data(), keys.data(), sa.data(), sb.data());
    if (fast_map) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
        PageTile table(page_count);
        TASSIGN(table, PageTableUb);
        extract_and_map_selected(sa.data(), table.data(), ids.data(),
                                 page_rows, page_count, args[11], args[12], anchor, row);
        PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
    } else {
        extract_sorted_ids_only(sa.data(), ids.data());
        PtoSetWaitFlag<PIPE_V, PIPE_S>();
        for (int i = 0; i < Top && ids.GetValue(i) >= 0; ++i)
            ids.SetValue(i, physical_key(ids.GetValue(i), anchor, args[12], row,
                                         page_rows, pages, page_count, args[11]));
        PtoSetWaitFlag<PIPE_S, PIPE_MTE3>();
    }
    GlobalRow<Top> output(phase2_data<int32_t>(args, 3) + row * Top);
    TSTORE(output, ids);
    trace.end_direct_peer(global, true);
#if DSV41_PROFILE_MODE == 1
    trace.record_source_tail(tail_mask);
#endif
    return true;
}

// True arrival-order Top-512 peer merge for fixed S8 physical selection:
// - Retains local rank's own Top-512 already in UB at SelectedUb (zero GM reload).
// - Preloads page_table into UB [144 KiB) immediately, overlapped with peer arrival.
// - Polls local per-peer arrival slots and folds batches of 1..3 ready remote
//   peers via Suspend vmrgsort4 as they arrive (with MTE2 double-buffering when
//   >= 4 peers are ready), preserving exact bit-identical Top-512 order.
// - Fuses unpack+key-prep and sort-extract+page-remap with zero V->S drains.
template <bool LoadOwnFromGm = false, typename Trace>
__aicore__ __attribute__((noinline)) inline bool merge_source_offers_arrival(
    __gm__ int64_t* args, const __gm__ Mesh& mesh, int row, __gm__ uint32_t* failure, const Trace& trace)
{
    static_assert(MaxRanks == 8 && ScoreWords == MaxRanks * Top);
    constexpr int PageTableUb = 144 * 1024;
    static_assert(SelectedUb + Top * sizeof(uint32_t) <= PageTableUb);
    static_assert(PageTableUb + PageCapacity * sizeof(int32_t) <= 248 * 1024);

    const auto pull = trace.begin_peer();
    ScoreSort sort;
    WordTile<Top> ids;
    TASSIGN(ids, SelectedUb);
    ScoreRecords own_src;
    TASSIGN(own_src, SelectedUb);
#if DSV41_PROFILE_MODE == 1
    uint32_t tail_words[MaxRanks];
    if constexpr (!LoadOwnFromGm) {
        PtoSetWaitFlag<PIPE_V, PIPE_S>();
        tail_words[mesh.rank] = static_cast<uint32_t>(ids.GetValue(ScanPage));
    }
#endif
    if constexpr (LoadOwnFromGm) {
        Tile<TileType::Vec, uint32_t, 1, Top> own_load;
        TASSIGN(own_load, SelectedUb);
        GM<uint32_t, 1, Top> own_gm(direct_offer(mesh, row));
        TLOAD<TLoadL2Hint::NotAllocKeep>(own_load, own_gm);
    }

    // Preload page_table into UB [144 KiB) concurrently with remote peer arrival.
    auto* request = phase2_data<int32_t>(args, 1);
    auto* pages = phase2_data<int32_t>(args, 2);
    const int page_rows = args[9], page_count = args[10];
    const int anchor = ::dsv41::load_device_i32(request);
    const bool fast_map = (page_rows == 64 || page_rows == 128) && page_count > 0 && page_count <= PageCapacity;
    if (fast_map) {
        PageTile table(page_count);
        TASSIGN(table, PageTableUb);
        using Shape = TileShape2D<int32_t, 1, DYNAMIC>;
        using Stride = pto::Stride<1, 1, 1, DYNAMIC, 1>;
        GlobalTensor<int32_t, Shape, Stride> page_view(pages, Shape(1, page_count),
                                                      Stride(1, 1, 1, page_count, 1));
        TLOAD(table, page_view);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    }

    constexpr int PairStride = 2 * Top;
    int acc_ub = 3 * ScoreBytes;
    int next_ub = 5 * ScoreBytes;
    // Interleaved staging slots for up to 3 remote peers per merge batch sit at
    // [116 KiB .. 128 KiB), strictly disjoint from acc/next ([48..80K), [80..112K)),
    // SelectedUb ([112..114K)), and PageTableUb ([144..208K)).
    constexpr int BatchPairsUb = 116 * 1024;
    static_assert(SelectedUb + Top * sizeof(uint32_t) <= BatchPairsUb);
    static_assert(BatchPairsUb + 3 * PairStride * sizeof(float) <= PageTableUb);

    const uint32_t epoch = mesh.epoch;
    uint32_t pending = ((1u << MaxRanks) - 1u) & ~(1u << mesh.rank);

    // Fast probe: if all 7 remote peers are already published (1-card or non-earliest
    // rank on 8-card), burst-load all 7 remote offers in parallel and execute the
    // depth-2 tree merge (1 VF + 3 vmrgsort4) with zero self GM reload.
    uint32_t ready_now = 0;
    for (int hop = 1; hop < MaxRanks; ++hop) {
        const int peer = mesh.rank ^ hop;
        if (__builtin_cce_ld_dev(source_arrival_word(mesh, peer), 0) >= epoch)
            ready_now |= 1u << peer;
    }

    if (ready_now == pending) {
        if (static_cast<uint32_t>(__builtin_cce_ld_dev(failure, 0)) == epoch) {
            if (fast_map) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
            return false;
        }
        dsb(DSB_DDR);
        int slot = 0;
        for (int hop = 0; hop < MaxRanks; ++hop) {
            const int peer = mesh.rank ^ ((row + hop) & (MaxRanks - 1));
            if (peer == static_cast<int>(mesh.rank)) continue;
            Tile<TileType::Vec, uint32_t, 1, Top> offer;
            TASSIGN(offer, slot * Top * sizeof(uint32_t));
            GM<uint32_t, 1, Top> source(peer_offer(mesh, row, peer));
            TLOAD<TLoadL2Hint::NotAllocKeep>(offer, source);
            ++slot;
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        exact_peer_top_ub(own_src.data(), sort.records.data(), sort.a.data(), sort.b.data());
#if DSV41_PROFILE_MODE == 1
        PtoSetWaitFlag<PIPE_V, PIPE_S>();
        if constexpr (LoadOwnFromGm)
            tail_words[mesh.rank] = static_cast<uint32_t>(ids.GetValue(ScanPage));
        {
            int s2 = 0;
            for (int hop = 0; hop < MaxRanks; ++hop) {
                const int peer = mesh.rank ^ ((row + hop) & (MaxRanks - 1));
                if (peer == static_cast<int>(mesh.rank)) continue;
                Tile<TileType::Vec, uint32_t, 1, Top> offer;
                TASSIGN(offer, s2 * Top * sizeof(uint32_t));
                tail_words[peer] = offer.GetValue(ScanPage);
                ++s2;
            }
        }
#endif
    } else {
        // True arrival-order streaming path: interleave own Top-512 while waiting
        // and fold ready peers in batches of 1..3 as they arrive over HCCS.
        if constexpr (LoadOwnFromGm) {
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
#if DSV41_PROFILE_MODE == 1
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
            tail_words[mesh.rank] = static_cast<uint32_t>(ids.GetValue(ScanPage));
#endif
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }
        interleave_offers(own_src.data(), sort.a.data(), Top);
        int rec_bank = 0;
        int pre_cnt = 0;
        int pre_peers[3] = {0, 0, 0};
        bool bank_busy[2] = {false, false};

        auto collect_ready = [&](int out_peers[3]) __aicore__ -> int {
            int cnt = 0;
            for (int hop = 0; hop < MaxRanks && cnt < 3; ++hop) {
                const int peer = mesh.rank ^ ((row + hop) & (MaxRanks - 1));
                if (!(pending & (1u << peer))) continue;
                if (__builtin_cce_ld_dev(source_arrival_word(mesh, peer), 0) >= epoch) {
                    out_peers[cnt++] = peer;
                    pending &= ~(1u << peer);
                }
            }
            return cnt;
        };

        auto issue_batch_load = [&](const int peers[3], int cnt, int bank) __aicore__ {
            if (bank_busy[bank]) {
                wait_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(EVENT_ID1 + bank));
                bank_busy[bank] = false;
            }
            const int base_ub = bank * 4 * Top * sizeof(uint32_t);
            for (int k = 0; k < cnt; ++k) {
                Tile<TileType::Vec, uint32_t, 1, Top> offer;
                TASSIGN(offer, base_ub + k * Top * sizeof(uint32_t));
                GM<uint32_t, 1, Top> source(peer_offer(mesh, row, peers[k]));
                TLOAD<TLoadL2Hint::NotAllocKeep>(offer, source);
            }
            set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(EVENT_ID1 + bank));
        };

        auto drain_banks = [&]() __aicore__ {
            for (int b = 0; b < 2; ++b) {
                if (bank_busy[b]) {
                    wait_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(EVENT_ID1 + b));
                    bank_busy[b] = false;
                }
            }
        };

        while (pending || pre_cnt) {
            int cur_cnt = 0;
            int cur_peers[3] = {0, 0, 0};
            int cur_bank = 0;
            if (pre_cnt) {
                cur_cnt = pre_cnt;
                for (int k = 0; k < cur_cnt; ++k) cur_peers[k] = pre_peers[k];
                cur_bank = rec_bank ^ 1;
                pre_cnt = 0;
            } else {
                cur_cnt = collect_ready(cur_peers);
                if (!cur_cnt) continue;
                if (static_cast<uint32_t>(__builtin_cce_ld_dev(failure, 0)) == epoch) {
                    drain_banks();
                    if (fast_map) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
                    return false;
                }
                dsb(DSB_DDR);
                cur_bank = rec_bank;
                rec_bank ^= 1;
                issue_batch_load(cur_peers, cur_cnt, cur_bank);
            }

            if (pending) {
                pre_cnt = collect_ready(pre_peers);
                if (pre_cnt) {
                    if (static_cast<uint32_t>(__builtin_cce_ld_dev(failure, 0)) == epoch) {
                        wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(EVENT_ID1 + cur_bank));
                        drain_banks();
                        if (fast_map) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
                        return false;
                    }
                    dsb(DSB_DDR);
                    issue_batch_load(pre_peers, pre_cnt, rec_bank);
                    rec_bank ^= 1;
                }
            }

            wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(EVENT_ID1 + cur_bank));
#if DSV41_PROFILE_MODE == 1
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
            for (int k = 0; k < cur_cnt; ++k) {
                Tile<TileType::Vec, uint32_t, 1, Top> offer;
                TASSIGN(offer, cur_bank * 4 * Top * sizeof(uint32_t) + k * Top * sizeof(uint32_t));
                tail_words[cur_peers[k]] = offer.GetValue(ScanPage);
            }
#endif
            {
                ScoreRecords batch_in;
                DensePairs acc_in, batch_pairs, acc_out;
                TASSIGN(acc_in, acc_ub);
                TASSIGN(batch_in, cur_bank * 4 * Top * sizeof(uint32_t));
                TASSIGN(batch_pairs, BatchPairsUb);
                TASSIGN(acc_out, next_ub);
                merge_arrival_batch(acc_in.data(), batch_in.data(), batch_pairs.data(), acc_out.data(),
                                    static_cast<uint16_t>(cur_cnt));
            }
            set_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(EVENT_ID1 + cur_bank));
            bank_busy[cur_bank] = true;
            const int tmp_ub = acc_ub;
            acc_ub = next_ub;
            next_ub = tmp_ub;
        }

        drain_banks();
        if (static_cast<uint32_t>(__builtin_cce_ld_dev(failure, 0)) == epoch) {
            if (fast_map) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
            return false;
        }
    }
    trace.end_direct_peer(pull, false);
    const auto global = trace.begin_peer();

    DensePairs merged;
    TASSIGN(merged, acc_ub);
#if DSV41_PROFILE_MODE == 1
    uint32_t tail_mask = 0;
    {
        WordTile<2 * ScoreWords> res_view;
        TASSIGN(res_view, acc_ub);
        PtoSetWaitFlag<PIPE_V, PIPE_S>();
        const auto cutoff = __builtin_bit_cast(float, res_view.GetValue(2 * (Top - 1)));
        for (unsigned p = 0; p < MaxRanks; ++p) {
            if (tail_words[p] != InvalidPriority && __builtin_bit_cast(float, tail_words[p]) >= cutoff)
                tail_mask |= 1u << p;
        }
    }
#endif

    // Fused unpack + key-prep into ids (SelectedUb) and keys (2 * ScoreBytes).
    WordTile<Top> keys;
    WordTile<2 * Top> sa, sb;
    TASSIGN(keys, 2 * ScoreBytes);
    TASSIGN(sa, 3 * ScoreBytes);
    TASSIGN(sb, 5 * ScoreBytes);
    unpack_and_key_priorities(merged.data(), ids.data(), keys.data());

    // 512-element ascending logical-ID sort: 1 VBS32 + 2 VMS4V2 with zero V->S.
    sort_512_keyed(ids.data(), keys.data(), sa.data(), sb.data());

    // Fused sorted-ID extract + logical->physical remap using preloaded page_table.
    if (fast_map) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
        PageTile table(page_count);
        TASSIGN(table, PageTableUb);
        extract_and_map_selected(sa.data(), table.data(), ids.data(),
                                 page_rows, page_count, args[11], args[12], anchor, row);
        PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
    } else {
        extract_sorted_ids_only(sa.data(), ids.data());
        PtoSetWaitFlag<PIPE_V, PIPE_S>();
        for (int i = 0; i < Top && ids.GetValue(i) >= 0; ++i)
            ids.SetValue(i, physical_key(ids.GetValue(i), anchor, args[12], row,
                                         page_rows, pages, page_count, args[11]));
        PtoSetWaitFlag<PIPE_S, PIPE_MTE3>();
    }
    GlobalRow<Top> output(phase2_data<int32_t>(args, 3) + row * Top);
    TSTORE(output, ids);
    trace.end_direct_peer(global, true);
#if DSV41_PROFILE_MODE == 1
    trace.record_source_tail(tail_mask);
#endif
    return true;
}

#endif

template <bool Physical = false, typename Window, typename Trace>
__aicore__ inline void source_direct_exchange(const __gm__ SourceArgs& args, const Window& overlap,
                                               int block, Trace& trace)
{
#ifdef __DAV_VEC__
    const auto& fine = args.fine;
    const unsigned lane = 2 * block + get_subblockid();
    const uint32_t epoch = fine.epoch;
    auto* failure = pointer<uint32_t>(fine.flags) +
        dsv41_k7::source_peer_layout::failure_word(fine.phase, epoch);
    if constexpr (Physical) finish_encoded_scan(args, block);
    else finish_long_scan<true>(args, block);
    if (args.coarse_enabled && role() == 2 && block < args.rows) publish_source_coarse(args, block);
    // The eight row owners and optional coarse writers have separately
    // retired their MTE3 stores before announcing this site.
    PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
    dsb(DSB_DDR);
    source_arrive(SourceOffersFlag);
    if (lane == SourcePublishLane) {
        wait_flag_dev(PIPE_S, SourceOffersFlag);
        dsb(DSB_DDR);
        __builtin_cce_st_dev(epoch, source_ready(fine), 0);
        dsb(DSB_DDR);
    }
    trace.next(SourcePhase::LocalTop, true);
    if (lane < MaxRanks - 1) {
        const auto peer = static_cast<int>(fine.rank ^ (lane + 1));
        if (!observe_source_ready(fine, peer, epoch)) {
            __builtin_cce_st_dev(epoch, failure, 0);
            dsb(DSB_DDR);
        }
    }
    // Window workers pre-arrive. The observers and row merge can make
    // progress while those workers are using their independent UB tiles.
    source_arrive(SourcePeersFlag);
#else
    trace.next(SourcePhase::LocalTop, true);
#endif
    if (args.reindex && !overlap.source_front) overlap.during_local_top();
    overlap.during_peer_merge();
#ifdef __DAV_VEC__
    wait_flag_dev(PIPE_S, SourcePeersFlag);
    if (lane != SourcePublishLane) wait_flag_dev(PIPE_S, SourceOffersFlag);
    dsb(DSB_DDR);
    const bool failed = static_cast<uint32_t>(__builtin_cce_ld_dev(failure, 0)) == epoch;
    if (!failed && role() == 1) {
        if (block < args.rows) merge_source_offers<Physical>(pointer<int64_t>(args.merge_fine), fine, block, trace);
        else if (args.coarse_enabled && block >= M && block - M < args.rows) {
            const auto start = trace.begin_peer();
            const auto row = block - M;
            const bool compact = merge_source_coarse(args, row);
            if (!compact) merge_long_pool<true>(pointer<int64_t>(args.merge_coarse), args.coarse, row);
            trace.record_source_coarse(start, compact);
        }
    }
#endif
    if (overlap.stream_output()) {
#ifdef __DAV_VEC__
        // All eight row owners and the coarse writers publish after
        // their final stores. Only vector readers need this generation.
        PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
        dsb(DSB_DDR);
        source_arrive(SourceLogicalReady);
        wait_flag_dev(PIPE_S, SourceLogicalReady);
        dsb(DSB_DDR);
        if (failed) trap();
#endif
        trace.next(SourcePhase::PeerMerge, true);
#ifdef __DAV_VEC__
        if constexpr (!Physical) {
            publish_long_fine(pointer<int64_t>(args.merge_fine), block, get_subblockid(), true);
            PtoSetWaitFlag<PIPE_MTE3, PIPE_MTE2>();
            dsb(DSB_DDR);
        }
#endif
        trace.next(SourcePhase::Remap, true);
        return;
    }
    if (overlap.source_front) {
        // Only the vector remappers read the merged peer offers.
        // Cube can drain its independent folded Window in parallel.
        dsv41_k7::runtime::t8::vector_fence();
    } else
        join();
#ifdef __DAV_VEC__
    if (failed) trap();
#endif
    trace.next(SourcePhase::PeerMerge, true);
#ifdef __DAV_VEC__
    publish_long_fine(pointer<int64_t>(args.merge_fine), block, get_subblockid());
#endif
    // Window 0..7 may execute on physical clusters 24..31. Its
    // cross-cluster output must commit before the row retirement below.
    if (overlap.source_front) dsv41_k7::runtime::t8::exchange_ready();
    else
        join();
    trace.next(SourcePhase::Remap, true);
}
} // namespace dsv41::aux::source_scan
