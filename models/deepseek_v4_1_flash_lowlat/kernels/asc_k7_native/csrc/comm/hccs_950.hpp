#pragma once

#include "dsv41_k7/comm_if.hpp"
#include <dsv41_k7/global_contract.hpp>
#include <pto/pto-inst.hpp>

namespace dsv41_k7::comm::hccs {
inline constexpr uint32_t kBadPacket = 1u << 24;
inline constexpr uint32_t kBadTransport = 1u << 25;
inline constexpr uint32_t kTimeout = 1u << 26;
inline constexpr int kShardRowBytes = kShardedHcCols * 2;
inline constexpr int kHiddenRowBytes = kHiddenSize * 2;
inline constexpr int kHiddenBytes = kStepRows * kHiddenRowBytes;
inline constexpr int kCacheLine = 128;

#ifdef __DAV_VEC__
struct Fragment {
    int peer;
    int half;
};

__aicore__ inline Fragment fragment(int rank, int lane)
{
    if (lane == kPushRemoteLanes) return {rank, 0};
    // Exact Slot 007 two stripe/XOR-peer assignment, with a separate self lane.
    return {rank ^ (lane % (kTpWorldSize - 1) + 1), lane / (kTpWorldSize - 1)};
}
#endif

#ifdef __CCE_AICORE__
template <typename T>
__aicore__ inline __gm__ T* addr(uint64_t value)
{
    return reinterpret_cast<__gm__ T*>(value);
}

__aicore__ inline bool valid_epoch(uint32_t epoch, uint32_t previous)
{
    return epoch != 0 && previous < epoch;
}

__aicore__ __attribute__((noinline)) inline bool wait_seen(__gm__ WireTag& slot, uint32_t epoch)
{
    constexpr uint32_t tries = GlobalRingContract::wait_attempts;
    for (uint32_t i = 0; i < tries; ++i) {
        const uint32_t seen = __builtin_cce_ld_dev(&slot.epoch, 0);
        if (seen == epoch) return true;
        if (seen > epoch) break;
    }
    return false;
}

__aicore__ inline bool wait_tag(__gm__ WireTag& slot, uint32_t epoch)
{
    if (!wait_seen(slot, epoch)) return false;
    dsb(DSB_DDR);
    return true;
}

__aicore__ inline void set_tag(__gm__ WireTag& slot, uint32_t epoch)
{
    __builtin_cce_st_dev(epoch, &slot.epoch, 0);
    dsb(DSB_DDR);
}

__aicore__ inline void invalidate(__gm__ uint8_t* data, int size)
{
    const auto start = reinterpret_cast<uint64_t>(data);
    const auto end = start + size;
    for (uint64_t line = start & ~(uint64_t{kCacheLine} - 1); line < end; line += kCacheLine)
        dcci(addr<uint8_t>(line), SINGLE_CACHE_LINE);
}
#endif

#if defined(__DAV_VEC__)
struct Transfer {
    int source_offset, dest_offset, line_bytes, lines, source_stride, dest_stride;
};

template <PushPayload Kind>
__aicore__ inline Transfer transfer(int sender, int receiver, int half)
{
    constexpr auto row_split = kStepRows / 2;
    if constexpr (Kind == PushPayload::kScatter) {
        return {half * row_split * kHiddenRowBytes + receiver * kShardRowBytes,
                (sender * kStepRows + half * row_split) * kShardRowBytes,
                kShardRowBytes, row_split, kHiddenRowBytes, kShardRowBytes};
    } else if constexpr (Kind == PushPayload::kCollapse) {
        return {half * row_split * kShardRowBytes,
                half * row_split * kHiddenRowBytes + sender * kShardRowBytes,
                kShardRowBytes, row_split, kShardRowBytes, kHiddenRowBytes};
    } else {
        constexpr int meta = sizeof(HcCompactMeta);
        return {half * meta / 2, sender * meta + half * meta / 2, meta / 2, 1, meta / 2, meta / 2};
    }
}

__aicore__ inline bool valid_view(const __gm__ HcPeerWindow& view)
{
    return view.payload && view.ready && view.retired;
}

__aicore__ inline void wt_copy(__gm__ uint8_t* target, __gm__ uint8_t* source,
                              int lines, int bytes, int source_stride, int target_stride)
{
    auto* ub = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(0));
    constexpr auto load_hint = static_cast<uint8_t>(pto::TLoadL2Hint::NormalFirstVictim);
    constexpr uint8_t wt_share = 12;
    pto_copy_gm_to_ubuf_align_v2(ub, source, 0, lines, bytes, 0, 0, false, load_hint, source_stride, bytes);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    pto_copy_ubuf_to_gm_align_v2(target, ub, 0, lines, bytes, wt_share, target_stride, bytes);
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
}

template <PushPayload Kind, WirePhase Phase>
__aicore__ inline uint32_t push_fragment(const __gm__ HcPushBank& bank, int rank, int peer, int half,
                                         uint32_t epoch, uint32_t previous)
{
    const auto& self = bank.peer[rank];
    const auto& remote = bank.peer[peer];
    if (!valid_view(self) || !valid_view(remote)) return kBadPacket;
    const int local = 2 * peer + half;
    const int foreign = 2 * rank + half;
    const uint32_t fault = kTimeout | (1u << peer);
    if constexpr (Phase == WirePhase::kPublish || Phase == WirePhase::kReserve) {
        if (previous && !wait_tag(addr<WireTag>(self.retired)[local], previous)) return fault;
        if constexpr (Phase == WirePhase::kPublish) {
            if (!bank.source) return kBadPacket;
            const auto t = transfer<Kind>(rank, peer, half);
            wt_copy(addr<uint8_t>(remote.payload) + t.dest_offset, addr<uint8_t>(bank.source) + t.source_offset,
                    t.lines, t.line_bytes, t.source_stride, t.dest_stride);
            set_tag(addr<WireTag>(remote.ready)[foreign], epoch);
        }
    } else {
        if (!wait_tag(addr<WireTag>(self.ready)[local], epoch)) return fault;
        if constexpr (Phase == WirePhase::kAcquire) {
            const auto t = transfer<Kind>(peer, rank, half);
            for (int row = 0; row < t.lines; ++row)
                invalidate(addr<uint8_t>(self.payload) + t.dest_offset + row * t.dest_stride, t.line_bytes);
            dsb(DSB_DDR);
        } else {
            set_tag(addr<WireTag>(remote.retired)[foreign], epoch);
        }
    }
    return 0;
}

template <PushPayload Kind, WirePhase Phase>
__aicore__ inline uint32_t push_lane(const __gm__ HcPushBank& bank, int rank, int lane,
                                     uint32_t epoch, uint32_t previous)
{
    const auto f = fragment(rank, lane);
    uint32_t faults = push_fragment<Kind, Phase>(bank, rank, f.peer, f.half, epoch, previous);
    if (lane == kPushRemoteLanes)
        faults |= push_fragment<Kind, Phase>(bank, rank, rank, 1, epoch, previous);
    return faults;
}

template <PushPayload Kind>
__aicore__ inline uint32_t push_standalone(const __gm__ HccsPush14Packet& p, int lane)
{
    switch (p.phase) {
    case WirePhase::kReserve:
        return push_lane<Kind, WirePhase::kReserve>(p.bank, p.rank, lane, p.epoch, p.previous_bank_epoch);
    case WirePhase::kPublish:
        return push_lane<Kind, WirePhase::kPublish>(p.bank, p.rank, lane, p.epoch, p.previous_bank_epoch);
    case WirePhase::kAcquire:
        return push_lane<Kind, WirePhase::kAcquire>(p.bank, p.rank, lane, p.epoch, 0);
    case WirePhase::kRetire:
        return push_lane<Kind, WirePhase::kRetire>(p.bank, p.rank, lane, p.epoch, 0);
    }
    return kBadPacket;
}

// Identical 32B flat boundaries, XOR peers, and TLOAD/TSTORE as striped pull in Slot 007.
__aicore__ inline void pull_words(__gm__ uint32_t* to, __gm__ uint32_t* from, int words)
{
    using namespace pto;
    constexpr int tile_words = 5120;
    using Tile = pto::Tile<TileType::Vec, uint32_t, 1, tile_words, BLayout::RowMajor, 1, DYNAMIC>;
    using View = GlobalTensor<uint32_t, TileShape2D<uint32_t, 1, DYNAMIC>,
                              BaseShape2D<uint32_t, 1, DYNAMIC>>;
    Tile part(words);
    TASSIGN(part, 0);
    View src(from, {1, words}, {1, words});
    View dst(to, {1, words}, {1, words});
    TLOAD(part, src);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    TSTORE(dst, part);
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
}

__aicore__ inline uint32_t pull_standalone(const __gm__ HccsPull64Packet& p, int lane)
{
    const auto& self = p.peer[p.rank];
    if (!valid_view(self) || !p.inbox) return kBadPacket;
    if (p.phase == WirePhase::kReserve) {
        if (p.previous_bank_epoch && !wait_tag(addr<WireTag>(self.retired)[lane], p.previous_bank_epoch))
            return kTimeout;
        return 0;
    }
    if (p.phase == WirePhase::kPublish) {
        if (!lane) set_tag(*addr<WireTag>(self.ready), p.epoch);
        return 0;
    }
    if (p.phase != WirePhase::kAcquire) return kBadPacket;
    constexpr int peers = kTpWorldSize - 1;
    constexpr int units = kHiddenBytes / 32;
    const int group = lane % peers, stripe = lane / peers;
    const int peer = p.rank ^ (group + 1);
    const int stripes = (kPullLanes + peers - 1 - group) / peers;
    const int first = units * stripe / stripes * 32;
    const int bytes = units * (stripe + 1) / stripes * 32 - first;
    const auto& remote = p.peer[peer];
    if (!valid_view(remote)) return kBadPacket;
    if (!wait_tag(*addr<WireTag>(remote.ready), p.epoch)) return kTimeout | (1u << peer);
    pull_words(addr<uint32_t>(p.inbox + peer * kHiddenBytes + first),
               addr<uint32_t>(remote.payload + first), bytes / 4);
    set_tag(addr<WireTag>(remote.retired)[lane], p.epoch);
    return 0;
}
#endif
} // namespace dsv41_k7::comm::hccs
