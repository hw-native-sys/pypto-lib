#pragma once
#include <dsv41_k7/mla_local_contract.hpp>
// Fixed S8. All eight stripes of query r live on rank r. Only the final
// sorted logical IDs cross the mesh. Page maps remain receiver-local.
namespace exchange {
constexpr int RunLow = SourceContract::LocalEvent::indexed;
constexpr int RunHigh = SourceContract::LocalEvent::main;
constexpr int CurrentKV = SourceContract::LocalEvent::query;
constexpr int PrefixRoot = 8;
static_assert(PrefixRoot >= 8 && (PrefixRoot & 6) != 2 && PrefixRoot < 16);
static_assert(RunHigh < pto::SYNC_AIV_ONLY_ALL && RunLow > SourceContract::LocalEvent::query);

#ifdef __DAV_VEC__
using namespace ::dsv41;
using namespace ::dsv41::aux;
using namespace ::dsv41::aux::source_scan;
constexpr int Parts = 2 * SourceContract::Geometry::local_top_pool;
constexpr int PoolOffset = 1024;
constexpr int PagesUb = SourceContract::UB::pages_base;
static_assert(MaxRanks == 8 && Top == 512 && ScanRows == MaxRanks && ScanProducers == 8);
static_assert(MaxRanks * LongPoolPrefix <= Parts && Parts + 7 * Top <= ScanRows * 1024);
static_assert(PoolOffset + CoarseDrop + Pool <= ScanRows * 1024 && Top + 8 <= PoolOffset);
static_assert(SelectedUb + Top * 4 <= PagesUb && PagesUb + PageCapacity * 4 <= SourceContract::ub_bytes);
static_assert(SourceOffersFlag == SourceLiveIndexReady &&
              SourceOffersFlag == SourceContract::LocalEvent::source_offers);

__aicore__ inline void commit() {
    PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
    dsb(DSB_DDR);
}

// Two phase-private row banks in the original eight-slot export. Leave
// legacy shard banks 0/1 independent, including during single-chip replay.
__aicore__ inline __gm__ int32_t *wire(const __gm__ Mesh &m) {
    return reinterpret_cast<__gm__ int32_t *>(fine_slot(m, 2 + source_epoch_bank(m), 0));
}

__aicore__ inline __gm__ uint32_t *parts(const __gm__ SourceArgs &a) {
    return pointer<uint32_t>(a.local_top) + Parts;
}

// Two more private banks. Each issuer owns a complete 1024-word
// record on every remote rank. The first 512 words are logical IDs.
// In Mode B the exclusion certificate follows the last ID. The producer
// never writes the generation's cache line as part of a payload DMA.
constexpr int DeliveryBank = 4;
constexpr int EpochWord = Top + 32;
static_assert(DeliveryBank + 2 <= MaxRanks && EpochWord + 32 <= 2 * Top);
static_assert(EpochWord % 32 == 0 && Top % 32 == 0);
__aicore__ inline __gm__ int32_t *incoming(const __gm__ Mesh &m, int sender) {
    return reinterpret_cast<__gm__ int32_t *>(fine_slot(m, DeliveryBank + source_epoch_bank(m), sender));
}

// The local producer still exports its own canonical row in bank 2/3.
// Other consumers see it in their local rank's 4/5 bank. Both grants
// order MTE3->S->DDR before the noncached generation write.
__aicore__ inline void deliver(const __gm__ Mesh &m, WordTile<Top> &ids) {
    auto *local = wire(m);
    auto *mail = incoming(m, m.rank);
    aux::GlobalRow<Top> own(local);
    TSTORE<static_cast<pto::TStoreL2Hint>(12)>(own, ids);
#if DSV41_PROFILE_MODE == 1
    constexpr int WordsSent = Top + 8;
#else
    constexpr int WordsSent = Top;
#endif
    WordTile<WordsSent> packet;
    TASSIGN(packet, SelectedUb);
#pragma unroll
    for (int j = 1; j < MaxRanks; ++j) {
        aux::GlobalRow<WordsSent> remote(peer_address(mail, m, m.rank ^ j));
        TSTORE<static_cast<pto::TStoreL2Hint>(12)>(remote, packet);
    }
    commit();
    __builtin_cce_st_dev(m.epoch, source_ready(m), 0);
#pragma unroll
    for (int j = 1; j < MaxRanks; ++j) {
        auto *epoch = peer_address(mail + EpochWord, m, m.rank ^ j);
        __builtin_cce_st_dev(m.epoch, reinterpret_cast<__gm__ uint32_t *>(epoch), 0);
    }
    dsb(DSB_DDR);
}

__aicore__ inline bool await_row(const __gm__ Mesh &m, int sender) {
    const bool own = sender == int(m.rank);
    auto *epoch = own ? source_ready(m) : reinterpret_cast<__gm__ uint32_t *>(incoming(m, sender) + EpochWord);
    const uint32_t expected = m.epoch;
    for (uint32_t attempt = 0; attempt < 1000000; ++attempt) {
        if (__builtin_cce_ld_dev(epoch, 0) == expected) {
            dsb(DSB_DDR);
            return true;
        }
    }
    __builtin_cce_st_dev(expected, pointer<uint32_t>(m.flags) + source_peer_layout::failure_word(m.phase, expected), 0);
    dsb(DSB_DDR);
    return false;
}

#include "archive_merge.hpp"

__aicore__ __attribute__((noinline)) inline void reduce_stripe(const __gm__ SourceArgs &a, int j, bool) {
    const LongScan shape(pointer<int64_t>(a.scan), a.fine.rank, j);
    const int run = wide_split_plan(shape.tiles, 0, a.reindex != 0).max_producer_tiles * LongKeys;
    if (shape.tiles < ScanProducers || run > Top)
        trap();
    const int count = ScanProducers * run;
    ScoreSort sort;
    Tile<TileType::Vec, uint32_t, 1, ProducerWords, BLayout::RowMajor, 1, DYNAMIC> active(count);
    TASSIGN(active, 0);
    ::dsv41::GM<uint32_t, 1, DYNAMIC> src(scan_runs(a, j), {1, count}, {1, count});
    TLOAD(active, src);
    PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
    ScoreRecords ids;
    TASSIGN(ids, SelectedUb);
    merge_encoded_stripes_to_ub(sort.records.data(), sort.a.data(), sort.b.data(), ids.data(), run);
    if (j == 0) {
        // This lane owns the root. Keep its own sorted replies in UB.
        interleave_offers(ids.data(), sort.a.data(), Top);
        PtoSetWaitFlag<PIPE_V, PIPE_MTE2>();
    } else {
        Tile<TileType::Vec, uint32_t, 1, Top> offer;
        TASSIGN(offer, SelectedUb);
        ::dsv41::GM<uint32_t, 1, Top> dst(parts(a) + (j - 1) * Top);
        PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
        TSTORE(dst, offer);
    }
}

// The logical pool is dense except for d = visible - 2048 omissions.
// A single 32-byte record carries the entire ordered d=1..8 ladder.
// Every peer extracts the same prefix and expands it in logical order.
using Holes = WordTile<CoarseDrop>;
using PoolIds = WordTile<Pool>;
constexpr int HolesUb = SelectedUb + Pool * 4;
static_assert(CoarseDrop == 8 && HolesUb + 64 <= PagesUb);

__aicore__ inline void expand_pool(Holes &ladder, PoolIds &ids, int drop) {
    int order[CoarseDrop];
    for (int i = 0; i < drop; ++i) {
        const int id = ladder.GetValue(i);
        int j = i;
        while (j && id < order[j - 1]) {
            order[j] = order[j - 1];
            --j;
        }
        order[j] = id;
    }
    Holes sorted;
    TASSIGN(sorted, HolesUb + 32);
    for (int i = 0; i < drop; ++i)
        sorted.SetValue(i, order[i]);
    PtoSetWaitFlag<PIPE_S, PIPE_V>();
    source_coarse_apply_holes(sorted.data(), ids.data(), drop);
}

#include "coarse_min.hpp"

__aicore__ __attribute__((noinline)) inline bool publish_pool(const __gm__ SourceArgs &a, bool rotated) {
    const int row = a.fine.rank;
    constexpr int Width = LongPoolPrefix * MaxRanks;
    ScoreSort sort;
    PoolIds ids;
    Holes ladder;
    TASSIGN(ids, SelectedUb);
    TASSIGN(ladder, HolesUb);
    const int blocks = source_coarse_blocks(a, row);
    Tile<TileType::Vec, uint32_t, 1, Width> raw;
    Tile<TileType::Vec, uint32_t, 1, ScoreWords - Width> pad;
    TASSIGN(raw, 0);
    TASSIGN(pad, Width * 4);
    ::dsv41::GM<uint32_t, 1, Width> from(pointer<uint32_t>(a.local_top));
    TLOAD(raw, from);
    TEXPANDS(pad, 0xffffffffu);
    PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
    const int drop = blocks - Pool;
    bool compact = false;
    if (drop > 0 && drop <= CoarseDrop) {
        CompactKeys keys;
        Coverage missing;
        TASSIGN(keys, ScoreBytes);
        TASSIGN(missing, HolesUb + 64);
        exclude_eight(sort.records.data(), keys.data(), ladder.data(), missing.data(), row, blocks, rotated);
        PtoSetWaitFlag<PIPE_V, PIPE_S>();
        compact = missing.GetValue(0) == 0;
    }
    if (compact) {
        expand_pool(ladder, ids, drop);
    } else {
        // Out-of-range continuations or non-dense pages retain exact sorting.
        for (int i = 0; i < CoarseDrop; ++i)
            ladder.SetValue(i, -1);
        sort.sort(ScoreWords);
        unpack_ranked<Pool, false>(sort.records.data(), sort.a.data(), ids.data());
        WordTile<Pool> keys;
        WordTile<2 * Pool> lo, hi;
        TASSIGN(keys, 2 * ScoreBytes);
        TASSIGN(lo, 3 * ScoreBytes);
        TASSIGN(hi, 5 * ScoreBytes);
        PtoSetWaitFlag<PIPE_V, PIPE_S>();
        sort_selected<Pool>(ids.data(), keys.data(), lo.data(), hi.data(), Pool);
    }
    auto *pool = phase2_data<int32_t>(pointer<int64_t>(a.merge_coarse), 3);
    auto *out = wire(a.fine) + PoolOffset;
    aux::GlobalRow<CoarseDrop> brief(out);
    PtoSetWaitFlag<PIPE_S, PIPE_MTE3>();
    TSTORE<static_cast<pto::TStoreL2Hint>(12)>(brief, ladder);
    aux::GlobalRow<Pool> local(pool + row * Pool);
    PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
    TSTORE(local, ids);
    if (!compact) {
        aux::GlobalRow<Pool> full(out + CoarseDrop);
        TSTORE<static_cast<pto::TStoreL2Hint>(12)>(full, ids);
    }
    commit();
    __builtin_cce_st_dev(a.coarse.epoch, source_ready(a.coarse), 0);
    dsb(DSB_DDR);
    return compact;
}

__aicore__ __attribute__((noinline)) inline void reduce_row(const __gm__ SourceArgs &a, SourceTrace &phase,
                                                            bool direct) {
    ScoreSort sort;
    WordTile<Top> keys, ids;
    WordTile<2 * Top> sa, sb;
    TASSIGN(ids, SelectedUb);
    TASSIGN(keys, 2 * ScoreBytes);
    TASSIGN(sa, 3 * ScoreBytes);
    TASSIGN(sb, 5 * ScoreBytes);
    const auto pull = phase.begin_peer();
    bool extended = false;
    if (direct) {
        extended = select_exact(a, sort, phase);
    } else {
        wait_flag_dev(PIPE_MTE2, SourceOffersFlag);
        Tile<TileType::Vec, uint32_t, 1, 7 * Top> other;
        TASSIGN(other, 0);
        ::dsv41::GM<uint32_t, 1, 7 * Top> src(parts(a));
        TLOAD(other, src);
        PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
        exact_peer_top_ub_rem7(sort.records.data(), sort.a.data(), sort.b.data());
    }
    phase.end_direct_peer(pull, false);
    const auto global = phase.begin_peer();
#if DSV41_PROFILE_MODE == 1
    auto *out = wire(a.fine);
    // In the direct contract stage 88 reports whether any suffix was
    // consumed, independent of the number of high-priority keys per stripe.
    unsigned mask = extended ? 0xffu : 0u;
    if (!direct) {
        PtoSetWaitFlag<PIPE_V, PIPE_S>();
        const float cut = __builtin_bit_cast(float, sa.GetValue(2 * (Top - 1)));
        for (int j = 0; j < 8; ++j) {
            const uint32_t word =
                j ? sort.records.GetValue((j - 1) * Top + ScanPage) : static_cast<uint32_t>(ids.GetValue(ScanPage));
            if (word != InvalidPriority && __builtin_bit_cast(float, word) >= cut)
                mask |= 1u << j;
        }
    }
    __builtin_cce_st_dev(mask, reinterpret_cast<__gm__ uint32_t *>(out + Top), 0);
    phase.record_source_tail(mask);
    WordTile<8> metadata;
    TASSIGN(metadata, SelectedUb + Top * 4);
    TEXPANDS(metadata, mask);
#endif
    unpack_and_key_priorities(sort.a.data(), ids.data(), keys.data());
    sort_512_keyed(ids.data(), keys.data(), sa.data(), sb.data());
    extract_sorted_ids_only(sa.data(), ids.data());
    PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
    deliver(a.fine, ids);
    phase.end_direct_peer(global, true);
}

__aicore__ inline bool acquire(const __gm__ Mesh &m, int peer) {
    if (!observe_source_ready(m, peer, m.epoch)) {
        __builtin_cce_st_dev(m.epoch, pointer<uint32_t>(m.flags) + source_peer_layout::failure_word(m.phase, m.epoch),
                             0);
        dsb(DSB_DDR);
        return false;
    }
    dsb(DSB_DDR);
    return true;
}

__aicore__ __attribute__((noinline)) inline bool pull_pool(const __gm__ SourceArgs &a, int b, SourceTrace &phase) {
    const auto start = phase.begin_peer();
    const int row = a.fine.rank ^ (b - 16);
    const int drop = source_coarse_blocks(a, row) - Pool;
    if (!acquire(a.coarse, row)) {
        __builtin_cce_st_dev(
            a.fine.epoch,
            pointer<uint32_t>(a.fine.flags) + source_peer_layout::failure_word(a.fine.phase, a.fine.epoch), 0);
        dsb(DSB_DDR);
        return false;
    }
    PoolIds ids;
    Holes ladder;
    TASSIGN(ids, SelectedUb);
    TASSIGN(ladder, HolesUb);
    auto *remote = peer_address(wire(a.fine) + PoolOffset, a.fine, row);
    aux::GlobalRow<CoarseDrop> brief(remote);
    TLOAD<TLoadL2Hint::NotAllocKeep>(ladder, brief);
    PtoSetWaitFlag<PIPE_MTE2, PIPE_S>();
    const bool compact = drop > 0 && drop <= CoarseDrop && ladder.GetValue(0) >= 0;
    if (compact) {
        expand_pool(ladder, ids, drop);
        PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
    } else {
        aux::GlobalRow<Pool> from(remote + CoarseDrop);
        TLOAD<TLoadL2Hint::NotAllocKeep>(ids, from);
        PtoSetWaitFlag<PIPE_MTE2, PIPE_MTE3>();
    }
    aux::GlobalRow<Pool> dst(phase2_data<int32_t>(pointer<int64_t>(a.merge_coarse), 3) + row * Pool);
    TSTORE(dst, ids);
    phase.record_source_coarse(start, compact);
    return true;
}
#endif

__aicore__ __attribute__((noinline)) inline void select_rows(const __gm__ aux::SourceArgs &a, const IndexWindow &w,
                                                             SourceTrace &phase, bool direct) {
#ifdef __DAV_VEC__
    const int b = w.block;
    const int own = b & 4 ? RunHigh : RunLow;
    const int other = b & 4 ? RunLow : RunHigh;
    const bool v1 = get_subblockid() == 1;
    const bool fine = v1 && b < 8;
    const bool root = v1 && b == (direct ? PrefixRoot : 0);
    const bool pool = v1 && a.coarse_enabled && b >= 16 && b < 24;
    if (!direct)
        source_arrive(other);
    commit();
    phase.next(aux::SourcePhase::Scan, true);
    if (direct) {
        // The two disjoint groups have separate grants. Current KV is
        // a dependency of the attention consumer, never of the rank root.
        source_arrive(b < 8 ? RunHigh : RunLow);
        if (!v1 && b < kStepRows && !a.reindex) {
            live::flush_row(a, b);
            commit();
        }
        if (!a.reindex)
            source_arrive(CurrentKV);
        if (!v1)
            w.during_peer_merge();
        wait_flag_dev(PIPE_S, RunLow);
        if (!root)
            wait_flag_dev(PIPE_S, RunHigh);
        dsb(DSB_DDR);
    } else {
        source_arrive(own);
        wait_flag_dev(PIPE_S, own);
        dsb(DSB_DDR);
        if (fine)
            reduce_stripe(a, b, false);
        wait_flag_dev(PIPE_S, other);
        ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0, SourceOffersFlag));
    }
    if (pool && b == 16) {
        dsb(DSB_DDR);
        const auto start = phase.begin_peer();
        const bool dense = publish_pool(a, direct);
        phase.record_source_coarse(start, dense);
    }
    if (!direct && fine && b)
        PtoSetWaitFlag<PIPE_MTE3, PIPE_MTE2>();
#else
    phase.next(aux::SourcePhase::Scan, true);
#endif
    phase.next(aux::SourcePhase::LocalTop, true);
#ifdef __DAV_CUBE__
    w.during_peer_merge();
#else
    if (!direct)
        w.during_peer_merge();
    if (root)
        reduce_row(a, phase, direct);
    // V8 can retire here for the 48 consumers of immutable history.
    if (direct && !a.reindex && b >= 8)
        wait_flag_dev(PIPE_S, SourceLiveIndexReady);
    if (pool && b != 16) {
        if (!pull_pool(a, b, phase))
            trap();
        commit();
    }
    // Each consumer waits on one local generation. For every peer row,
    // profile the second cluster (V1). In the direct path lane 49 publishes.
    auto *args = pointer<int64_t>(a.merge_fine);
    const int count = args[10];
    if (count <= 0 || count > PageCapacity || (args[9] != 64 && args[9] != 128))
        trap();
    PageTile pages(count);
    TASSIGN(pages, PagesUb);
    ::dsv41::GM<int32_t, 1, DYNAMIC> table(phase2_data<int32_t>(args, 2), {1, count}, {1, count});
    TLOAD(pages, table);
    if (!direct && (!fine || b))
        wait_flag_dev(PIPE_S, SourceOffersFlag);
    const int row = reuse::token(b);
    const bool self = row == int(a.fine.rank);
    const bool witness = v1 && (b & 6) == 2 && !self;
    const auto arrival = phase.begin_peer();
    if (!await_row(a.fine, row))
        trap();
    if (witness)
        phase.end_direct_peer(arrival, false);
    const auto mapping = phase.begin_peer();
    const int col = ((b & 6) + int(v1)) * 64;
    auto *wire_ids = self ? wire(a.fine) : incoming(a.fine, row);
#if DSV41_PROFILE_MODE == 1
    if (witness)
        phase.record_source_tail(__builtin_cce_ld_dev(reinterpret_cast<__gm__ uint32_t *>(wire_ids + Top), 0));
#endif
    WordTile<64> ids;
    constexpr int base = reuse::gather::GATHER_ID_UB;
    static_assert(PagesUb + PageCapacity * 4 <= base);
    TASSIGN(ids, base);
    aux::GlobalRow<64> from(wire_ids + col);
    TLOAD<TLoadL2Hint::NotAllocKeep>(ids, from);
    const int anchor = ::dsv41::load_device_i32(phase2_data<int32_t>(args, 1));
    PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
    if (witness)
        phase.end_direct_peer(mapping, true);
    map_selected<64>(ids.data(), pages.data(), 64, args[9], count, args[11], args[12], anchor, row);
    // Retain the mapped IDs in UB for both gather and softmax masking.
    // Reuse reads the disjoint GM slices only after the complete H0.
    PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
    aux::GlobalRow<64> dst(phase2_data<int32_t>(args, 3) + row * Top + col);
    TSTORE(dst, ids);
    PtoSetWaitFlag<PIPE_V, PIPE_S>();
    if (direct && !a.reindex) {
        wait_flag_dev(PIPE_S, CurrentKV);
        dsb(DSB_DDR);
    }
#endif
    phase.next(aux::SourcePhase::PeerMerge, true);
    phase.next(aux::SourcePhase::Remap, true);
}
} // namespace exchange
