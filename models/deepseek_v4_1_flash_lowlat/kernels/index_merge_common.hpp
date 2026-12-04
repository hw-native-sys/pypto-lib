// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once

#include <pto/pto-inst.hpp>
#include "index_candidates.hpp"

using namespace dsv41;
using namespace pto;

#ifdef __DAV_VEC__
namespace {
template <int Width>
using WordTile = Tile<TileType::Vec, int32_t, 1, Width>;
template <int Width>
using GlobalRow = GlobalTensor<int32_t, TileShape2D<int32_t, 1, Width>, BaseShape2D<int32_t, 1, Width>>;

template <int Keep>
__aicore__ inline void load_candidates(WordTile<2 * Keep>& tile, __gm__ int32_t* input, event_t event)
{
    GlobalRow<2 * Keep> source(input);
    TLOAD(tile, source);
    set_flag(PIPE_MTE2, PIPE_S, event);
}

template <int Keep>
__tf__ __aicore__ void sort_selected(
    typename WordTile<Keep>::TileDType selected,
    typename WordTile<Keep>::TileDType __out__ keys_arg,
    typename WordTile<2 * Keep>::TileDType __out__ pairs_a_arg,
    typename WordTile<2 * Keep>::TileDType __out__ pairs_b_arg, int count)
{
    auto* ids = (__ubuf__ int32_t*)__cce_get_tile_ptr(selected);
    auto* keys = (__ubuf__ float*)__cce_get_tile_ptr(keys_arg);
    auto* pairs = (__ubuf__ float*)__cce_get_tile_ptr(pairs_a_arg);
    auto* alternate = (__ubuf__ float*)__cce_get_tile_ptr(pairs_b_arg);
    uint16_t size = 32;
    while (size < count) size *= 4;
    __VEC_SCOPE__ {
        MaskReg full = pset_b32(PAT_ALL);
        RegTensor<int32_t> values;
        RegTensor<float> order;
        for (uint16_t offset = 0; offset < size; offset += 64) {
            const MaskReg lanes = size == 32 ? pset_b32(PAT_VL32) : full;
            MaskReg valid;
            vlds(values, ids, offset, NORM);
            vcmps_ge(valid, values, 0, lanes);
            vcvt(order, values, lanes, ROUND_R);
            vneg(order, order, lanes, MODE_ZEROING);
            MaskReg invalid;
            pnot(invalid, valid, lanes);
            vdup(order, -16777216.0f, invalid, MODE_MERGING);
            vsts(order, keys, offset, NORM_B32, lanes);
        }
    }
    PtoSetWaitFlag<PIPE_V, PIPE_S>();
    vbitsort(pairs, keys, (__ubuf__ uint32_t*)ids, size / 32);
    for (int chunk = 32; chunk < size; chunk *= 4) {
        PtoSetWaitFlag<PIPE_V, PIPE_S>();
        const uint64_t length = static_cast<uint64_t>(chunk);
        const uint64_t counts = length | (length << 16) | (length << 32) | (length << 48);
        const uint64_t config = (0xfu << 8) | (size / (4 * chunk));
        __ubuf__ float* sources[4] = {pairs, pairs + 2 * chunk, pairs + 4 * chunk, pairs + 6 * chunk};
        vmrgsort4(alternate, sources, counts, config);
        auto* previous = pairs;
        pairs = alternate;
        alternate = previous;
    }
    PtoSetWaitFlag<PIPE_V, PIPE_S>();
    __VEC_SCOPE__ {
        MaskReg full = pset_b32(PAT_ALL);
        MaskReg half = pset_b32(PAT_VL32);
        for (uint16_t offset = 0; offset < size; offset += 32) {
            RegTensor<int32_t> interleaved, scores, ordered;
            vlds(interleaved, (__ubuf__ int32_t*)pairs, 2 * offset, NORM);
            vdintlv(scores, ordered, interleaved, interleaved);
            vsts(ordered, ids, offset, NORM_B32, half);
        }
    }
}

constexpr int PageCapacity = 16384;
using PageTile = Tile<TileType::Vec, int32_t, 1, PageCapacity, BLayout::RowMajor, 1, DYNAMIC>;

template <int Keep>
__tf__ __aicore__ void map_selected(
    typename WordTile<Keep>::TileDType ids_arg, PageTile::TileDType __in__ pages_arg,
    uint16_t width, int page_rows, int page_count, int history, int ratio, int anchor, int row)
{
    auto* ids = (__ubuf__ int32_t*)__cce_get_tile_ptr(ids_arg);
    auto* pages = (__ubuf__ int32_t*)__cce_get_tile_ptr(pages_arg);
    const int shift = page_rows == 64 ? 6 : 7;
    const int blocks = history / page_rows;
    __VEC_SCOPE__ {
        MaskReg full = pset_b32(PAT_ALL);
        RegTensor<int32_t> page_mask, invalid;
        vbr(page_mask, page_rows - 1);
        vbr(invalid, -1);
        for (uint16_t offset = 0; offset < width; offset += 64) {
            RegTensor<int32_t> logical, last, result, page, block, pos;
            MaskReg valid, historical, inside, visible, nonnegative, provisional;
            vlds(logical, ids, offset, NORM);
            vcmps_ge(valid, logical, 0, full);
            vmuls(last, logical, ratio, full, MODE_ZEROING);
            vadds(last, last, ratio - 1, full, MODE_ZEROING);
            vcmps_ge(provisional, last, anchor, valid);
            vcmps_le(visible, last, anchor + row, provisional);
            vadds(pos, last, history - anchor, full, MODE_ZEROING);
            vsel(result, pos, invalid, visible);
            vcmps_lt(historical, last, anchor, valid);

            vshrs(page, logical, shift, full, MODE_ZEROING);
            vcmps_lt(inside, page, page_count, historical);
            vgather2(block, pages, (RegTensor<uint32_t>&)page, inside);
            vcmps_ge(nonnegative, block, 0, inside);
            vcmps_lt(inside, block, blocks, nonnegative);
            vshls(block, block, shift, full, MODE_ZEROING);
            vand(logical, logical, page_mask, full);
            vadd(pos, block, logical, full, MODE_ZEROING);
            vsel(result, pos, result, inside);
            vsts(result, ids, offset, NORM_B32, full);
        }
    }
}

constexpr int DenseKeep = 512;
constexpr int DenseInputs = 4096;
using DenseRow = Tile<TileType::Vec, int32_t, 1, DenseInputs>;
using DensePairs = Tile<TileType::Vec, int32_t, 1, 2 * DenseInputs>;

__tf__ __aicore__ void double_sort(
    DensePairs::TileDType __in__ input_arg, DenseRow::TileDType __out__ ids_arg,
    DenseRow::TileDType __out__ keys_arg, DensePairs::TileDType __out__ a_arg,
    DensePairs::TileDType __out__ b_arg, WordTile<DenseKeep>::TileDType __out__ result_arg, uint16_t size)
{
    auto* input = (__ubuf__ int32_t*)__cce_get_tile_ptr(input_arg);
    auto* ids = (__ubuf__ int32_t*)__cce_get_tile_ptr(ids_arg);
    auto* keys = (__ubuf__ float*)__cce_get_tile_ptr(keys_arg);
    auto* a = (__ubuf__ float*)__cce_get_tile_ptr(a_arg);
    auto* b = (__ubuf__ float*)__cce_get_tile_ptr(b_arg);
    auto* result = (__ubuf__ int32_t*)__cce_get_tile_ptr(result_arg);
    float cut = 0.0f;
    for (int mode = 0; mode < 2; ++mode) {
        __VEC_SCOPE__ {
            MaskReg all = pset_b32(PAT_ALL);
            MaskReg half = pset_b32(PAT_VL32);
            for (uint16_t offset = 0; offset < size; offset += 32) {
                RegTensor<int32_t> interleaved, item, score;
                RegTensor<float> priority;
                vlds(interleaved, input, 2 * offset, NORM);
                vdintlv(item, score, interleaved, interleaved);
                vshls(score, score, 16, half, MODE_ZEROING);
                MaskReg valid;
                vcmps_ge(valid, item, 0, half);
                if (mode == 0) {
                    priority = (RegTensor<float>&)score;
                    vsts(item, ids, offset, NORM_B32, half);
                } else {
                    MaskReg equal, better;
                    vcmps_eq(equal, (RegTensor<float>&)score, cut, valid);
                    vcmps_gt(better, (RegTensor<float>&)score, cut, valid);
                    vcvt(priority, item, half, ROUND_R);
                    vneg(priority, priority, half, MODE_ZEROING);
                    vadds(priority, priority, 2097152.0f, better, MODE_MERGING);
                    por(valid, equal, better, all);
                }
                MaskReg discard;
                pnot(discard, valid, half);
                vdup(priority, mode == 0 ? -__builtin_inff() : -16777216.0f, discard, MODE_MERGING);
                vsts(priority, keys, offset, NORM_B32, half);
            }
        }
        PtoSetWaitFlag<PIPE_V, PIPE_S>();
        auto* sorted = a;
        auto* tmp = b;
        vbitsort(sorted, keys, (__ubuf__ uint32_t*)ids, size / 32);
        for (int chunk = 32; chunk < size; chunk *= 4) {
            PtoSetWaitFlag<PIPE_V, PIPE_S>();
            const uint64_t length = static_cast<uint64_t>(chunk);
            const bool final_pair = chunk * 2 == size;
            const uint64_t counts = length | (length << 16) | (final_pair ? 0 : (length << 32) | (length << 48));
            const uint64_t config = final_pair ? (0x3u << 8) | 1 : (0xfu << 8) | (size / (4 * chunk));
            __ubuf__ float* sources[4] = {sorted, sorted + 2 * chunk,
                                          final_pair ? sorted : sorted + 4 * chunk,
                                          final_pair ? sorted : sorted + 6 * chunk};
            vmrgsort4(tmp, sources, counts, config);
            auto* previous = sorted;
            sorted = tmp;
            tmp = previous;
        }
        PtoSetWaitFlag<PIPE_V, PIPE_S>();
        if (mode == 0) {
            cut = sorted[2 * (DenseKeep - 1)];
        } else {
            __VEC_SCOPE__ {
                MaskReg half = pset_b32(PAT_VL32);
                for (uint16_t offset = 0; offset < DenseKeep; offset += 32) {
                    RegTensor<int32_t> interleaved, priority, selected, invalid;
                    vlds(interleaved, (__ubuf__ int32_t*)sorted, 2 * offset, NORM);
                    vdintlv(priority, selected, interleaved, interleaved);
                    MaskReg keep;
                    vcmps_gt(keep, (RegTensor<float>&)priority, -16777216.0f, half);
                    vbr(invalid, -1);
                    vsel(selected, selected, invalid, keep);
                    vsts(selected, result, offset, NORM_B32, half);
                }
            }
        }
    }
}

struct ShardEpoch {
    __gm__ int32_t* flags;
    int owner;
    int expected;

    __aicore__ inline void wait(int peer) const
    {
        if (flags == nullptr || peer == owner) return;
        auto* flag = flags + peer * 32;
        while (true) {
            dcci(flag, SINGLE_CACHE_LINE);
            if (*reinterpret_cast<__gm__ volatile int32_t*>(flag) >= expected) break;
        }
    }
};

__aicore__ inline void select_dense(
    __gm__ int32_t* input, int row, int rows, int sources, WordTile<DenseKeep>& result,
    __gm__ int32_t* local, int owner, const ShardEpoch& ready)
{
    using Source = Tile<TileType::Vec, int32_t, 8, 2 * DenseKeep, BLayout::RowMajor, DYNAMIC, 2 * DenseKeep>;
    using Shape = TileShape2D<int32_t, DYNAMIC, 2 * DenseKeep>;
    using Stride = pto::Stride<1, 1, 1, DYNAMIC, 1>;
    Source candidates(sources);
    DenseRow ids, keys;
    DensePairs a, b, pairs;
    constexpr int RowBytes = DenseInputs * sizeof(int32_t);
    TASSIGN(candidates, 0);
    TASSIGN(pairs, 0);
    TASSIGN(ids, 2 * RowBytes);
    TASSIGN(keys, 3 * RowBytes);
    TASSIGN(a, 4 * RowBytes);
    TASSIGN(b, 6 * RowBytes);
    if (ready.flags != nullptr) {
        WordTile<2 * DenseKeep> tile;
        TASSIGN(tile, owner * 2 * DenseKeep * sizeof(int32_t));
        GlobalRow<2 * DenseKeep> own(local + row * 2 * DenseKeep);
        TLOAD(tile, own);
        for (int peer = 0; peer < sources; ++peer) {
            if (peer == owner) continue;
            ready.wait(peer);
            TASSIGN(tile, peer * 2 * DenseKeep * sizeof(int32_t));
            GlobalRow<2 * DenseKeep> source(input + (peer * rows + row) * 2 * DenseKeep);
            TLOAD(tile, source);
        }
    } else {
        GlobalTensor<int32_t, Shape, Stride> source(input + row * 2 * DenseKeep, Shape(sources, 2 * DenseKeep),
                                                   Stride(1, 1, 1, rows * 2 * DenseKeep, 1));
        TLOAD(candidates, source);
        if (owner >= 0) {
            WordTile<2 * DenseKeep> own;
            TASSIGN(own, owner * 2 * DenseKeep * sizeof(int32_t));
            GlobalRow<2 * DenseKeep> own_source(local + row * 2 * DenseKeep);
            TLOAD(own, own_source);
        }
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    double_sort(pairs.data(), ids.data(), keys.data(), a.data(), b.data(), result.data(), sources * DenseKeep);
    PtoSetWaitFlag<PIPE_V, PIPE_S>();
}

template <int Keep>
__aicore__ inline __gm__ int32_t* shard_row(
    __gm__ int32_t* input, __gm__ int32_t* local, int owner, int peer, int row, int rows)
{
    return peer == owner ? local + row * 2 * Keep : input + (peer * rows + row) * 2 * Keep;
}

template <int Keep>
__aicore__ inline void merge(
    __gm__ int32_t* input, __gm__ int32_t* request, __gm__ int32_t* pages, __gm__ int32_t* out,
    int rows, int sources, int page_rows, int page_count, int history, int ratio, bool physical, int row,
    __gm__ int32_t* local = nullptr, int owner = -1, ShardEpoch ready = {nullptr, -1, 0})
{
    out += row * Keep;
    WordTile<2 * Keep> buffers[2], retained;
    WordTile<Keep> result, keys;
    TASSIGN(buffers[0], 0);
    TASSIGN(buffers[1], 2 * Keep * sizeof(int32_t));
    TASSIGN(retained, 4 * Keep * sizeof(int32_t));
    if constexpr (Keep == DenseKeep) TASSIGN(result, 8 * DenseInputs * sizeof(int32_t));
    else TASSIGN(result, 6 * Keep * sizeof(int32_t));
    TASSIGN(keys, 7 * Keep * sizeof(int32_t));
    auto* heap = reinterpret_cast<__ubuf__ IndexPair*>(retained.data());
    auto* ids = reinterpret_cast<__ubuf__ int32_t*>(result.data());
    TEXPANDS(result, -1);
    set_flag(PIPE_V, PIPE_S, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID2);

    int count = 0;
    bool heapified = false;
    const int req_anchor = ::dsv41::load_device_i32(request);
    const int req_width = ::dsv41::load_device_i32(request + 1);
    if (row < req_width) {
        bool sorted = true;
        bool dense = false;
        if constexpr (Keep == DenseKeep) {
            if ((sources == 2 || sources == 4 || sources == 8) && req_anchor / ratio > Keep) {
                select_dense(input, row, rows, sources, result, local, owner, ready);
                int lower = 0, upper = Keep;
                while (lower < upper) {
                    const int middle = (lower + upper) / 2;
                    if (ids[middle] >= 0) lower = middle + 1;
                    else upper = middle;
                }
                count = lower;
                sorted = count < 2;
                dense = true;
            }
        }
        if (!dense) {
            WordTile<2 * Keep> own_candidates;
            const bool preloaded = ready.flags != nullptr;
            if (preloaded) {
                TASSIGN(own_candidates, 8 * Keep * sizeof(int32_t));
                load_candidates<Keep>(own_candidates, local + row * 2 * Keep, EVENT_ID3);
            }
            for (int peer = 0; peer < sources && peer < 2; ++peer) {
                if (preloaded && peer == owner) continue;
                ready.wait(peer);
                load_candidates<Keep>(buffers[peer], shard_row<Keep>(input, local, owner, peer, row, rows),
                                      static_cast<event_t>(peer));
            }
            for (int peer = 0; peer < sources; ++peer) {
                const auto event = static_cast<event_t>(peer % 2);
                const bool own = preloaded && peer == owner;
                wait_flag(PIPE_MTE2, PIPE_S, own ? EVENT_ID3 : event);
                auto* data = reinterpret_cast<__ubuf__ IndexPair*>(
                    own ? own_candidates.data() : buffers[peer % 2].data());
                for (int col = 0; col < Keep; ++col) {
                    const IndexPair value = read_pair(data, col);
                    if (value.id < 0) break;
                    if (!heapified && count < Keep) {
                        write_pair(heap, count++, value);
                        continue;
                    }
                    if (!heapified) {
                        for (int node = count / 2 - 1; node >= 0; --node) {
                            sift(heap, count, read_pair(heap, node), node);
                        }
                        heapified = true;
                    }
                    add_pair(heap, Keep, count, value);
                }
                const int next_peer = peer + 2;
                if (next_peer < sources && !(preloaded && next_peer == owner)) {
                    set_flag(PIPE_S, PIPE_MTE2, event);
                    wait_flag(PIPE_S, PIPE_MTE2, event);
                    ready.wait(next_peer);
                    load_candidates<Keep>(buffers[peer % 2], shard_row<Keep>(input, local, owner, next_peer, row, rows),
                                          event);
                }
            }
            sorted = true;
            for (int i = 0; i < count; ++i) {
                ids[i] = heap[i].id;
                if (i > 0) sorted = sorted && ids[i - 1] < ids[i];
            }
        }
        if (!sorted) {
            set_flag(PIPE_S, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
            sort_selected<Keep>(result.data(), keys.data(), buffers[0].data(), buffers[1].data(), count);
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        }
        if (physical && count > 0) {
            const int anchor = req_anchor;
            if ((page_rows == 64 || page_rows == 128) && page_count <= PageCapacity && page_count > 0) {
                PageTile table(page_count);
                TASSIGN(table, 8 * Keep * sizeof(int32_t));
                using PageShape = TileShape2D<int32_t, 1, DYNAMIC>;
                using PageStride = pto::Stride<1, 1, 1, DYNAMIC, 1>;
                GlobalTensor<int32_t, PageShape, PageStride> source(pages, PageShape(1, page_count),
                                                                    PageStride(1, 1, 1, page_count, 1));
                TLOAD(table, source);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                set_flag(PIPE_S, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                map_selected<Keep>(result.data(), table.data(), (count + 63) / 64 * 64, page_rows,
                                   page_count, history, ratio, anchor, row);
                set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            } else {
                for (int i = 0; i < count; ++i) {
                    ids[i] = physical_key(ids[i], anchor, ratio, row, page_rows, pages, page_count, history);
                }
            }
        }
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    GlobalRow<Keep> dst(out);
    TSTORE(dst, result);
    pipe_barrier(PIPE_MTE3);
}
}  // namespace
#endif
