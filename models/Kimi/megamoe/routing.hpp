// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include "shape.hpp"
#include "window.hpp"

namespace kimi_moe {
using namespace kimi_pair;
constexpr int Top = 16;
constexpr int Scale = Hidden / 32;
constexpr int Packet = (Hidden + Scale + 31) & ~31;
constexpr int MaxLocalRows = Flash ? LocalRows : 464;
constexpr int Slots = MaxLocalRows * Top;
constexpr int IndexBytes = Slots * sizeof(int);
// Each source has a distinct descriptor and payload region. At least two
// Vector workers participate. A worker receives an aligned descriptor stripe.
constexpr int World = KIMI_EP_SIZE;
static_assert(World == 2 || World == 4 || World == 8);
// The in-place filter reserves a 64-word read lead plus its last
// masked register. A stripe is at most World * Slots / 2 indices.
constexpr int Meta = (World / 2) * IndexBytes + 512;
constexpr int SlotBits = Flash ? 7 : 5;
constexpr int SlotMask = (1 << SlotBits) - 1;
constexpr int Histogram = Flash ? 128 : 64;
constexpr int Counts = Meta + 64 * Histogram * 4;
constexpr int Prefix = Counts + 4 * Histogram;
constexpr int Positions = Prefix + 4 * Histogram;
constexpr int Transfer = Positions + 512;
constexpr int PacketBanks = 8;
static_assert(Transfer + PacketBanks * Packet <= 192 * 1024);
static_assert(Experts <= SlotMask && Experts < Histogram);

// Metadata is packed for the live token count. The final block can
// absorb a short tail without increasing the default symmetric window.
__aicore__ inline int packet_offset(int slots) {
    return (World - 1) * slots * sizeof(int);
}

__aicore__ inline int return_offset(int tokens) {
    return (packet_offset(tokens * Top) + (World - 1) * tokens * Packet + 511) & ~511;
}

#ifdef __DAV_VEC__
__aicore__ inline void converge() {
    pipe_barrier(PIPE_ALL);
    ffts_cross_core_sync(PIPE_MTE3, (12u << 8) | 1u);
    wait_flag_dev(PIPE_S, 12);
}

// Keep all physically backed owners intact. Distribute the other logical
// owners over remote ranks only, so local traffic still reflects EP32.
__aicore__ inline int physical(int group, int source) {
    if (Flash || group < World)
        return group;
    return (source + 1 + (group - World) % (World - 1)) % World;
}

__aicore__ inline Bytes payload(__gm__ uint64_t *ctx, int rank) {
    return reinterpret_cast<Bytes>(ctx[2 + rank]) + Header;
}

// Each pair of ranks owns its arrival and publication counters. The
// second publication epoch covers either a gather suffix or the EP packets.
// An entry fence protects all readers when reusing a window.
enum class Stage { Acquire, Dispatch, Return };

// When GMM2 starts early, only Vector 1 takes part in the
// cross-rank acknowledgement. Its local fences are supplied by Cube.
__aicore__ inline void peers(__gm__ uint64_t *ctx, int rank, Stage stage, int id, int workers) {
    for (int peer = id; peer < World; peer += workers) {
        if (peer == rank)
            continue;
        int ticket = ((rank ^ peer) + (stage == Stage::Return ? 8 : 0)) * Line;
        int index = stage == Stage::Acquire ? 1 : 2;
        auto local = reinterpret_cast<Words>(ctx[2 + rank]) + ticket;
        auto remote = reinterpret_cast<Words>(ctx[2 + peer]) + ticket;
        uint32_t epoch = ld_dev(local, 0);
        if (stage != Stage::Dispatch)
            st_dev(++epoch, local, 0);
        if (!ld_dev(local + 3 * Line / 4, 0))
            meet(local + index * Line / 4, remote + index * Line / 4, epoch, index);
    }
}

__aicore__ inline void rendezvous(__gm__ uint64_t *ctx, int rank, Stage stage) {
    int id = get_block_idx() * 2 + get_subblockid();
    int workers = get_block_num() * 2;
    if (stage != Stage::Acquire) {
        order<PIPE_MTE3, PIPE_S>();
        dsb(DSB_DDR);
        converge();
    }
    peers(ctx, rank, stage, id, workers);
    if (stage == Stage::Acquire)
        converge();
    order<PIPE_S, PIPE_MTE2>();
}

// floor(x/28) == (x*2341)>>16 over 0..895. The lookup table
// changes only the owner. Each original slot still receives a unique row.
__aicore__ inline void translate(__ubuf__ int *ids, __ubuf__ int *delta, uint16_t steps) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        vector_s32 table, factor, bad, zero;
        vlds(table, delta, 0, NORM);
        vbr(factor, 2341);
        vbr(bad, -1);
        vbr(zero, 0);
        for (uint16_t i = 0; i < steps; ++i) {
            vector_s32 raw, group, translated;
            vector_bool valid;
            vlds(raw, ids, i * 64, NORM);
            vcmps_lt(valid, (vector_u32 &)raw, (uint32_t)(Experts * ExpertGroups), all);
            vsel(raw, raw, zero, valid);
            vmul(group, raw, factor, all, MODE_ZEROING);
            vshrs(group, group, (uint16_t)16, all, MODE_ZEROING);
            vselr((vector_u32 &)translated, (vector_u32 &)table, (vector_u32 &)group);
            vadd(translated, translated, raw, all, MODE_ZEROING);
            vsel(translated, translated, bad, valid);
            vsts(translated, ids, i * 64, NORM_B32, all);
        }
    }
}

__aicore__ inline void dispatch(__gm__ uint64_t *ctx, __gm__ BF *latent, Bytes x, Bytes scale,
                                __gm__ int *ids, int rank, int slots, bool acquired = false) {
    int id = get_block_idx() * 2 + get_subblockid();
    int workers = get_block_num() * 2;
    if (!acquired)
        rendezvous(ctx, rank, Stage::Acquire);
    // For small S the first lanes are busy packing tokens.
    int publisher = slots / Top <= 64 ? workers - id - 1 : id;
    if (publisher < World - 1) {
        auto meta = reinterpret_cast<Buffer>(131072);
        read_rows(meta, (Bytes)ids, 1, slots * 4, 0);
        if constexpr (ExpertGroups == World) {
            order<PIPE_MTE2, PIPE_MTE3>();
        } else {
            auto delta = reinterpret_cast<__ubuf__ int *>(176 * 1024);
            for (int g = 0; g < ExpertGroups; ++g)
                delta[g] = (physical(g, rank) - g) * Experts;
            order<PIPE_S, PIPE_V>();
            order<PIPE_MTE2, PIPE_V>();
            translate((__ubuf__ int *)meta, delta, (slots + 63) / 64);
            order<PIPE_V, PIPE_MTE3>();
        }
        for (int peer = publisher + 1; peer < World; peer += workers) {
            int src = World - peer - 1;
            auto dst = payload(ctx, (rank + peer) % World);
            write_rows(dst + src * slots * 4, meta, 1, slots * 4, 0);
        }
    }
    int tokens = slots / Top;
    // At eight ranks, filter packets to endpoints that consume at
    // least one top-k slot. Small launches avoid a second ID load.
    const bool filter = World == 8 && tokens >= 128;
    auto tags = reinterpret_cast<__ubuf__ int *>(65536);
    if (filter && id < tokens) {
        int rows = (tokens - 1 - id) / workers + 1;
        read_rows((Buffer)tags, (Bytes)(ids + id * Top), rows, Top * 4, workers * Top * 4);
        order<PIPE_MTE2, PIPE_S>();
    }
    // Quantize once and publish one copy per destination. The receiver
    // maps all the top-k slots of a token to this packet, even for aliases.
    for (int token = id, j = 0; token < tokens; token += workers, ++j) {
        auto ev = static_cast<event_t>(j & 1);
        auto input = reinterpret_cast<__ubuf__ BF *>((j & 1) * 16384);
        auto output = reinterpret_cast<Buffer>(input + 4096);
        auto codes = reinterpret_cast<__ubuf__ uint16_t *>(output + Hidden);
        if (j >= 2)
            wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
        read_rows((Buffer)input, (Bytes)(latent + token * Hidden), 1, Hidden * 2, 0);
        set_flag(PIPE_MTE2, PIPE_V, ev);
        unsigned used = ~0u;
        if (filter) {
            used = 0;
            for (int k = 0; k < Top; ++k) {
                int expert = tags[j * Top + k];
                if ((unsigned)expert < Experts * ExpertGroups)
                    used |= 1u << physical(expert / Experts, rank);
            }
        }
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        pack<Hidden>(input, output, codes);
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        if ((used >> rank) & 1u) {
            write_rows(x + token * Hidden, output, 1, Hidden, 0);
            write_rows(scale + token * Scale, (Buffer)codes, 1, Scale, 0);
        }
        for (int peer = 1; peer < World; ++peer) {
            int dest = (rank + peer) % World;
            if (!((used >> dest) & 1u))
                continue;
            int row = (World - peer - 1) * tokens + token;
            write_rows(payload(ctx, dest) + packet_offset(slots) + row * Packet, output, 1, Hidden + Scale, 0);
        }
        if (token + 2 * workers < tokens)
            set_flag(PIPE_MTE3, PIPE_MTE2, ev);
    }
    rendezvous(ctx, rank, acquired ? Stage::Return : Stage::Dispatch);
}

// Sum private histograms vertically. An input stripe needs the prefix of
// the stripes before it as well as the total number of rows per expert.
__aicore__ inline void prefix(__ubuf__ int *hist, __ubuf__ int *total, __ubuf__ int *carry,
                              uint16_t first, uint16_t count) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        vector_s32 sum, x;
        vbr(sum, (int32_t)0);
        for (uint16_t i = 0; i < first; ++i) {
            vlds(x, hist, i * Histogram, NORM);
            vadd(sum, sum, x, all, MODE_ZEROING);
        }
        vsts(sum, carry, 0, NORM_B32, all);
        for (uint16_t i = first; i < count; ++i) {
            vlds(x, hist, i * Histogram, NORM);
            vadd(sum, sum, x, all, MODE_ZEROING);
        }
        vsts(sum, total, 0, NORM_B32, all);
    }
}

// Keep stable order within a worker. High bits carry the original top-k
// offset. Only a local expert or the invalid-ID sentinel survives. The
// input starts a full register above the output. Every iteration writes
// at most 64 records and cannot overwrite a future load.
__aicore__ inline void select_local(__ubuf__ int *in, __ubuf__ int *out, int begin, int end, int base) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        vector_align align;
        vector_s32 idx, first, bad;
        vci(idx, begin, INC_ORDER);
        vbr(first, base);
        vbr(bad, Experts);
        sprclr(SPR_AR);
        for (uint16_t j = 0; j < static_cast<uint16_t>((end - begin + 63) / 64); ++j) {
            vector_s32 logical, slot, record, packed;
            vector_bool live, valid, keep;
            vlds(logical, in, j * 64, NORM);
            vcmps_lt(live, idx, end, all);
            vcmps_lt(valid, (vector_u32 &)logical, (uint32_t)(Experts * ExpertGroups), all);
            vsub(slot, logical, first, all, MODE_ZEROING);
            vcmps_lt(keep, (vector_u32 &)slot, (uint32_t)Experts, live);
            vsel(slot, slot, bad, valid);
            pnot(valid, valid, live);
            por(keep, keep, valid, live);
            vshls(record, idx, (uint16_t)SlotBits, all, MODE_ZEROING);
            vor(record, record, slot, all, MODE_ZEROING);
            vsqz(packed, record, keep, MODE_STORED);
            vstur(align, packed, out, POST_UPDATE);
            vadds(idx, idx, 64, all, MODE_ZEROING);
        }
        vstar(align, out);
    }
}

__aicore__ inline void reorder(__gm__ uint64_t *ctx, Bytes x, Bytes scale, __gm__ int *ids, Bytes expanded,
                               Bytes factors, __gm__ int *origin, __gm__ int *scratch, __gm__ int64_t *counts,
                               int rank, int slots) {
    auto local = reinterpret_cast<Bytes>(ctx[2 + rank]) + Header;
    int id = get_block_idx() * 2 + get_subblockid();
    int workers = get_block_num() * 2;
    int begin = id * (World * slots / 8) / workers * 8;
    int end = (id + 1) * (World * slots / 8) / workers * 8;
    auto selected = reinterpret_cast<__ubuf__ int *>(0);
    auto mapped = selected + 64;
    auto histogram = reinterpret_cast<__ubuf__ int *>(Meta);
    auto totals = reinterpret_cast<__ubuf__ int *>(Counts);
    auto prev = reinterpret_cast<__ubuf__ int *>(Prefix);
    auto positions = reinterpret_cast<__ubuf__ int *>(Positions);
    int split = end < slots ? end : slots;
    int remote = begin > slots ? begin : slots;
    if (begin < split)
        read_rows((Buffer)mapped, (Bytes)(ids + begin), 1, (split - begin) * 4, 0);
    if (end > remote) {
        int offset = remote - begin;
        read_rows((Buffer)(mapped + offset), local + (remote - slots) * 4, 1, (end - remote) * 4, 0);
    }
    for (int i = 0; i < Histogram; ++i)
        histogram[i] = 0;
    order<PIPE_MTE2, PIPE_V>();
    select_local(mapped, selected, begin, end, rank * Experts);
    order<PIPE_V, PIPE_S>();
    int count = (int)(get_ar() / 4);
    for (int j = 0; j < count; ++j)
        ++histogram[selected[j] & SlotMask];
    order<PIPE_S, PIPE_MTE3>();
    write_rows((Bytes)(scratch + id * Histogram), (Buffer)histogram, 1, Histogram * 4, 0);
    converge();
    order<PIPE_S, PIPE_MTE2>();
    read_rows((Buffer)histogram, (Bytes)scratch, 1, workers * Histogram * 4, 0);
    order<PIPE_MTE2, PIPE_V>();
    prefix(histogram, totals, prev, id, workers);
    if constexpr (Histogram > 64)
        prefix(histogram + 64, totals + 64, prev + 64, id, workers);
    order<PIPE_V, PIPE_S>();
    int cursor = 0;
    for (int expert = 0; expert < Experts; ++expert) {
        positions[expert] = cursor + prev[expert];
        cursor += totals[expert];
    }
    for (int expert = id; expert < Experts; expert += workers)
        st_dev((uint64_t)totals[expert], (__gm__ uint64_t *)(counts + expert), 0);
    if (id == 0) {
        st_dev((uint32_t)cursor, (Words)(origin + slots * World), 0);
        if (totals[Experts])
            st_dev(3u, (Words)(local - Header + 3 * Line), 0);
    }
    // The sorted row owns a unique return slot. No fetch-add, no static
    // capacity assigned to individual experts and no dropped routes.
    // select_local preserves descriptor order. Consecutive slots with
    // the same source and token share the MX bytes already in UB. Each
    // slot still gets its own sorted row, probability and return address.
    int copied = 0;
    int current = -1;
    auto packet = reinterpret_cast<Buffer>(Transfer);
    for (int j = 0; j < count; ++j) {
        int record = selected[j];
        int expert = record & SlotMask;
        if (expert >= Experts)
            continue;
        int i = record >> SlotBits;
        int row = positions[expert]++;
        st_dev((uint32_t)i, (Words)(origin + row), 0);
        int key = i / Top;
        if (key != current) {
            if (copied)
                set_flag(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>((copied - 1) & (PacketBanks - 1)));
            int index = copied & (PacketBanks - 1);
            auto ev = static_cast<event_t>(index);
            packet = reinterpret_cast<Buffer>(Transfer + index * Packet);
            if (copied >= PacketBanks)
                wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
            if (i < slots) {
                read_rows(packet, x + key * Hidden, 1, Hidden, 0);
                read_rows(packet + Hidden, scale + key * Scale, 1, Scale, 0);
            } else {
                read_rows(packet, local + packet_offset(slots) + (key - slots / Top) * Packet, 1, Hidden + Scale, 0);
            }
            set_flag(PIPE_MTE2, PIPE_MTE3, ev);
            wait_flag(PIPE_MTE2, PIPE_MTE3, ev);
            ++copied;
            current = key;
        }
        write_rows(expanded + row * Hidden, packet, 1, Hidden, 0);
        write_rows(factors + row * Scale, packet + Hidden, 1, Scale, 0);
    }
    if (copied)
        set_flag(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>((copied - 1) & (PacketBanks - 1)));
    for (int k = 0; k < PacketBanks && k < copied; ++k)
        wait_flag(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(k));
    dsb(DSB_DDR);
}

constexpr int ReturnDepth = 4;
template <bool Contiguous = false, bool Stream = false>
__aicore__ inline int return_range(__gm__ uint64_t *ctx, Bytes x, __gm__ int *origin, int rank, int slots,
                                    int active, int id, int step, int issued = 0) {
    constexpr int Width = Hidden * 2;
    constexpr int Depth = ReturnDepth;
    // The stable sort places consecutive rows for the same peer
    // together. Give each sender a contiguous stripe so that different
    // senders can progress on different links at the same time.
    if constexpr (Contiguous) {
        int first = active * id / step, end = active * (id + 1) / step;
        x += first * Width;
        origin += first;
        active = end - first;
        id = 0;
        step = 1;
    }
    int packet = Stream ? issued : 0;
    for (int row = id; row < active && row < World * slots; row += step, ++packet) {
        int slot = ld_dev((Words)(origin + row), 0);
        auto dest = payload(ctx, (rank + slot / slots) % World) + return_offset(slots / Top);
        slot %= slots;
        auto ev = static_cast<event_t>(packet & (Depth - 1));
        auto tile = reinterpret_cast<Buffer>((packet & (Depth - 1)) * Width);
        if (packet >= Depth)
            wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
        read_rows(tile, x + row * Width, 1, Width, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, ev);
        wait_flag(PIPE_MTE2, PIPE_MTE3, ev);
        if (slot >= 0 && slot < slots)
            write_rows(dest + slot * Width, tile, 1, Width, 0);
        if (Stream || row + Depth * step < active)
            set_flag(PIPE_MTE3, PIPE_MTE2, ev);
    }
    if constexpr (Stream) {
        // Release the source after the local reads. The next tile inherits pending peer writes.
        order<PIPE_MTE2, PIPE_S>();
        return packet;
    } else {
        pipe_barrier(PIPE_ALL);
        return 0;
    }
}

template <int Slice, int Stride = Slice>
__aicore__ inline void weighted(__ubuf__ BF *parts, __ubuf__ float *weights, __ubuf__ BF *output) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        vector_f32 sums[Slice / 64];
#pragma unroll
        for (uint16_t j = 0; j < static_cast<uint16_t>(Slice / 64); ++j)
            vbr(sums[j], 0.f);
        for (uint16_t r = 0; r < static_cast<uint16_t>(Top); ++r) {
            vector_f32 weight;
            vlds(weight, weights, r, BRC_B32);
#pragma unroll
            for (uint16_t j = 0; j < static_cast<uint16_t>(Slice / 64); ++j) {
                vector_bf16 y;
                vector_f32 val;
                vlds(y, parts, r * Stride + j * 64, UNPK_B16);
                vcvt(val, y, all, PART_EVEN);
                vmula(sums[j], val, weight, all);
            }
        }
#pragma unroll
        for (uint16_t j = 0; j < static_cast<uint16_t>(Slice / 64); ++j) {
            vector_bf16 packed;
            vcvt(packed, sums[j], all, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(packed, output, j * 64, PK_B32, all);
        }
    }
}

template <int Slice>
__aicore__ inline void fold(__gm__ uint64_t *ctx, __gm__ float *prob, __gm__ BF *out, int rank, int tokens) {
    auto parts = payload(ctx, rank) + return_offset(tokens);
    constexpr int BankSize = Slice == 512 ? 32768 : 65536;
    static_assert((Top + 1) * Slice * 2 + Top * 4 <= BankSize);
    static_assert(Hidden % Slice == 0 && Slice % 64 == 0);
    constexpr int Groups = Hidden / Slice;
    int step = get_block_num() * 2;
    int tasks = tokens * Groups;
    for (int job = (get_block_idx() * 2 + get_subblockid()); job < tasks; job += step) {
        int token = job / Groups;
        int column = (job % Groups) * Slice;
        int pos = token * Hidden + column;
        int side = (job / step) & 1;
        auto ev = static_cast<event_t>(side);
        auto tile = reinterpret_cast<__ubuf__ BF *>(side * BankSize);
        auto result = tile + Top * Slice;
        auto weights = reinterpret_cast<__ubuf__ float *>(result + Slice);
        if (job >= 2 * step)
            wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
        read_rows((Buffer)tile, parts + (token * Top * Hidden + column) * 2, Top, Slice * 2, Hidden * 2);
        read_rows((Buffer)weights, (Bytes)(prob + token * Top), 1, Top * 4, 0);
        set_flag(PIPE_MTE2, PIPE_V, ev);
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        weighted<Slice>(tile, weights, result);
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        write_rows((Bytes)(out + pos), (Buffer)result, 1, Slice * 2, 0);
        if (job + 2 * step < tasks)
            set_flag(PIPE_MTE3, PIPE_MTE2, ev);
    }
}
#endif
}  // namespace kimi_moe
