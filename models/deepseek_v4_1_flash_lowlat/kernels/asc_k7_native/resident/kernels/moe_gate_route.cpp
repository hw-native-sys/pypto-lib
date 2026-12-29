// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FIT FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include "resident_kernel_entry.hpp"
#include "mxfp8_projection_m16.hpp"

using namespace dsv41;

namespace {
constexpr int MaxRows = 6;
constexpr int RouteStride = 8;
constexpr int MaxRoutes = 36;
constexpr int ReverseUb = 65536;
constexpr int IdsUb = ReverseUb + MaxRows * RouteStride * sizeof(int32_t);
constexpr int WeightsUb = IdsUb + MaxRows * RouteStride * sizeof(int32_t);

template <typename T, int R, int C>
using Table = Tile<TileType::Vec, T, R, C, BLayout::RowMajor, DYNAMIC, C>;

template <typename T, int R, int C>
__aicore__ inline void store_table(Table<T, R, C>& tile, __gm__ T* target, int rows)
{
    GM<T, DYNAMIC, C> dst(target, {rows, C}, {rows, C});
    TSTORE(dst, tile);
}

template <int Experts, bool BoundGather>
__tf__ __aicore__ inline void select_topk(
    typename Table<float, MaxRows, Experts>::TileDType __in__ logits_arg,
    typename Table<float, MaxRows, Experts>::TileDType __in__ scores_arg,
    typename Table<int32_t, MaxRows, RouteStride>::TileDType __out__ ids_arg,
    typename Table<float, MaxRows, RouteStride>::TileDType __out__ weights_arg,
    uint16_t rows, uint16_t topk, float route_scale)
{
    auto* logits = (__ubuf__ float*)__cce_get_tile_ptr(logits_arg);
    auto* scores = (__ubuf__ float*)__cce_get_tile_ptr(scores_arg);
    auto* ids = (__ubuf__ int32_t*)__cce_get_tile_ptr(ids_arg);
    auto* weights = (__ubuf__ float*)__cce_get_tile_ptr(weights_arg);
    constexpr int Lanes = 64;
    constexpr int Chunks = Experts / Lanes;
    constexpr float Suppressed = -3.402823e38f;
    __VEC_SCOPE__ {
        const MaskReg full = pset_b32(PAT_ALL);
        const MaskReg one = pset_b32(PAT_VL1);
        const MaskReg route = pset_b32(PAT_VL8);
        RegTensor<float> suppressed, zero, unity;
        RegTensor<int32_t> routes;
        vbr(suppressed, Suppressed);
        vbr(zero, 0.0f);
        vbr(unity, 1.0f);
        vci(routes, 0, INC_ORDER);
        RegTensor<int32_t> indices[Chunks], sentinel;
        vbr(sentinel, 2147483647);
        #pragma unroll
        for (uint16_t chunk = 0; chunk < Chunks; ++chunk)
            vci(indices[chunk], chunk * Lanes, INC_ORDER);
        for (uint16_t row = 0; row < rows; ++row) {
            RegTensor<float> candidates[Chunks];
            #pragma unroll
            for (uint16_t chunk = 0; chunk < Chunks; ++chunk)
                vlds(candidates[chunk], logits, row * Experts + chunk * Lanes, NORM);
            RegTensor<float> sum = zero, selected = zero;
            for (uint16_t choice = 0; choice < topk; ++choice) {
                RegTensor<float> maxima = candidates[0];
                RegTensor<int32_t> first = indices[0];
                #pragma unroll
                for (uint16_t chunk = 1; chunk < Chunks; ++chunk) {
                    MaskReg larger;
                    vcmp_gt(larger, candidates[chunk], maxima, full);
                    vsel(first, indices[chunk], first, larger);
                    vmax(maxima, maxima, candidates[chunk], full, MODE_ZEROING);
                }
                RegTensor<float> best;
                vcmax(best, maxima, full, MODE_ZEROING);
                vdup(best, best, full, POS_LOWEST, MODE_ZEROING);
                MaskReg match;
                vcmp_eq(match, maxima, best, full);
                vsel(first, first, sentinel, match);
                RegTensor<int32_t> winner;
                vcmin(winner, first, full, MODE_ZEROING);
                RegTensor<float> score;
                if constexpr (BoundGather) {
                    // Keep the original winner ID for the caller's fault check.
                    // A non-finite row can leave only the sentinel after vcmin.
                    RegTensor<int32_t> safe;
                    vmins(safe, winner, Experts - 1, one, MODE_ZEROING);
                    vgather2(score, scores + row * Experts, (RegTensor<uint32_t>&)safe, one);
                } else {
                    vgather2(score, scores + row * Experts, (RegTensor<uint32_t>&)winner, one);
                }
                vadd(sum, sum, score, one, MODE_ZEROING);
                vsts(winner, ids, row * RouteStride + choice, ONEPT_B32, one);
                MaskReg output_lane;
                vcmps_eq(output_lane, routes, choice, route);
                vdup(selected, score, output_lane, POS_LOWEST, MODE_MERGING);

                vdup(winner, winner, full, POS_LOWEST, MODE_ZEROING);
                #pragma unroll
                for (uint16_t chunk = 0; chunk < Chunks; ++chunk) {
                    MaskReg chosen;
                    vcmp_eq(chosen, indices[chunk], winner, full);
                    vsel(candidates[chunk], suppressed, candidates[chunk], chosen);
                }
            }
            vdup(sum, sum, route, POS_LOWEST, MODE_ZEROING);
            vdiv(sum, unity, sum, route);
            vmul(selected, selected, sum, route, MODE_ZEROING);
            vmuls(selected, selected, route_scale, route, MODE_ZEROING);
            vsts(selected, weights, row * RouteStride, NORM_B32, route);
        }
    }
}

template <int Experts>
__tf__ __aicore__ inline void score_rows(
    typename Table<float, MaxRows, Experts>::TileDType __in__ first_arg,
    typename Table<float, MaxRows, Experts>::TileDType __in__ second_arg,
    typename Table<float, MaxRows, Experts>::TileDType __in__ third_arg,
    typename Table<float, MaxRows, Experts>::TileDType __in__ fourth_arg,
    typename Tile<TileType::Vec, float, 1, Experts>::TileDType __in__ bias_arg,
    typename Table<float, MaxRows, Experts>::TileDType __out__ logits_arg,
    typename Table<float, MaxRows, Experts>::TileDType __out__ scores_arg,
    uint16_t rows)
{
    auto* one = (__ubuf__ float*)__cce_get_tile_ptr(first_arg);
    auto* two = (__ubuf__ float*)__cce_get_tile_ptr(second_arg);
    auto* three = (__ubuf__ float*)__cce_get_tile_ptr(third_arg);
    auto* four = (__ubuf__ float*)__cce_get_tile_ptr(fourth_arg);
    auto* bias = (__ubuf__ float*)__cce_get_tile_ptr(bias_arg);
    auto* logits = (__ubuf__ float*)__cce_get_tile_ptr(logits_arg);
    auto* scores = (__ubuf__ float*)__cce_get_tile_ptr(scores_arg);
    __VEC_SCOPE__ {
        MaskReg full = pset_b32(PAT_ALL);
        for (uint16_t row = 0; row < rows; ++row) {
            for (uint16_t shift = 0; shift < Experts; shift += 64) {
                const int pos = row * Experts + shift;
                RegTensor<float> x, t, y, z, b;
                vlds(x, one, pos, NORM);
                vlds(t, two, pos, NORM);
                vadd(x, x, t, full, MODE_ZEROING);
                vlds(t, three, pos, NORM);
                vadd(x, x, t, full, MODE_ZEROING);
                vlds(t, four, pos, NORM);
                vadd(x, x, t, full, MODE_ZEROING);
                vabs(y, x, full);
                vmuls(y, y, -1.0f, full, MODE_ZEROING);
                vexp(y, y, full, MODE_ZEROING);
                RegTensor<float> exponential = y;
                vadds(y, y, 1.0f, full, MODE_ZEROING);
                vln(y, y, full, MODE_ZEROING);
                vmaxs(t, x, 0.0f, full, MODE_ZEROING);
                vadd(y, y, t, full, MODE_ZEROING);
                vmuls(z, x, -1.0f, full, MODE_ZEROING);
                vadds(z, z, -10.0f, full, MODE_ZEROING);
                vmaxs(z, z, 0.0f, full, MODE_ZEROING);
                vmins(z, z, 1.0f, full, MODE_ZEROING);
                vmul(z, z, exponential, full, MODE_ZEROING);
                vmax(y, y, z, full, MODE_ZEROING);
                vsqrt(y, y, full, MODE_ZEROING);
                vlds(b, bias, shift, NORM);
                vadd(x, y, b, full, MODE_ZEROING);
                vsts(y, scores, pos, NORM_B32, full);
                vsts(x, logits, pos, NORM_B32, full);
            }
        }
    }
}

template <int Experts, bool BoundGather = false>
__aicore__ inline void select(__gm__ float* logits, __gm__ float* bias, int rows, int topk, float route_scale,
                              Table<int32_t, MaxRows, RouteStride>& indices,
                              Table<float, MaxRows, RouteStride>& weights)
{
    using Scores = Table<float, MaxRows, Experts>;
    constexpr int Bytes = MaxRows * Experts * sizeof(float);
    Scores x(rows), temp(rows), y(rows), second(rows), third(rows);
    TASSIGN(x, 0);
    TASSIGN(temp, Bytes);
    TASSIGN(y, 2 * Bytes);
    TASSIGN(second, 3 * Bytes);
    TASSIGN(third, 4 * Bytes);
    GM<float, DYNAMIC, Experts> first(logits, {rows, Experts}, {M, Experts});
    GM<float, DYNAMIC, Experts> part1(logits + M * Experts, {rows, Experts}, {M, Experts});
    GM<float, DYNAMIC, Experts> part2(logits + 2 * M * Experts, {rows, Experts}, {M, Experts});
    GM<float, DYNAMIC, Experts> part3(logits + 3 * M * Experts, {rows, Experts}, {M, Experts});
    using Bias = Tile<TileType::Vec, float, 1, Experts>;
    Bias bias_row;
    TASSIGN(bias_row, 5 * Bytes);
    GM<float, 1, Experts> bias_src(bias, {1, Experts}, {1, Experts});
    TLOAD(x, first);
    TLOAD(temp, part1);
    TLOAD(second, part2);
    TLOAD(third, part3);
    TLOAD(bias_row, bias_src);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    score_rows<Experts>(x.data(), temp.data(), second.data(), third.data(), bias_row.data(),
                        x.data(), y.data(), rows);

    select_topk<Experts, BoundGather>(x.data(), y.data(), indices.data(), weights.data(), rows, topk, route_scale);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
}
__tf__ __aicore__ inline void scatter_routes(
    Table<int32_t, MaxRows, RouteStride>::TileDType __in__ inverse_arg,
    Table<float, MaxRows, RouteStride>::TileDType __in__ values_arg,
    Table<int32_t, MaxRoutes, M>::TileDType __out__ tokens_arg,
    Table<float, MaxRoutes, M>::TileDType __out__ weights_arg, uint32_t count)
{
    auto* inverse = (__ubuf__ int32_t*)__cce_get_tile_ptr(inverse_arg);
    auto* values = (__ubuf__ float*)__cce_get_tile_ptr(values_arg);
    auto* tokens = (__ubuf__ int32_t*)__cce_get_tile_ptr(tokens_arg);
    auto* weights = (__ubuf__ float*)__cce_get_tile_ptr(weights_arg);
    __VEC_SCOPE__ {
        MaskReg live = plt_b32(count, POST_UPDATE);
        RegTensor<int32_t> address, token;
        RegTensor<float> weight;
        vlds(address, inverse, 0, NORM);
        vlds(weight, values, 0, NORM);
        vci(token, 0, INC_ORDER);
        vshrs(token, token, 3, live, MODE_ZEROING);
        MaskReg selected;
        vcmps_ge(selected, address, 0, live);
        vscatter(token, tokens, (RegTensor<uint32_t>&)address, selected);
        vscatter(weight, weights, (RegTensor<uint32_t>&)address, selected);
    }
}

constexpr int ReplicaExperts = 384;
constexpr int ReplicaRanks = 8;
using ReplicaMap = Table<int32_t, 1, ReplicaExperts>;

__aicore__ inline void assign_replicas(Table<int32_t, MaxRows, RouteStride>& picked,
                                       int live_rows, int topk, int factor,
                                       ReplicaMap& placement, ReplicaMap& owner)
{
    uint32_t present[ReplicaExperts / 32] = {};
    for (int row = 0; row < live_rows; ++row) {
        for (int choice = 0; choice < topk; ++choice) {
            const int expert = picked.GetValue(row * RouteStride + choice);
            present[expert / 32] |= 1U << (expert % 32);
        }
    }

    int experts[MaxRoutes], destinations[MaxRoutes], alternatives[MaxRoutes];
    int loads[ReplicaRanks] = {};
    int used = 0;
    for (int word = 0; word < ReplicaExperts / 32; ++word) {
        uint32_t bits = present[word];
        while (bits) {
            const int expert = word * 32 + __builtin_ctz(bits);
            bits &= bits - 1;
            int rank = 0, alternate = 0;
            if (factor == 2) {
                const int encoding = placement.GetValue(expert);
                rank = encoding & 7;
                alternate = (encoding >> 3) & 7;
                if (loads[alternate] < loads[rank] || (loads[alternate] == loads[rank] && alternate < rank)) {
                    const int primary = rank;
                    rank = alternate;
                    alternate = primary;
                }
            } else {
                for (int peer = 1; peer < ReplicaRanks; ++peer) {
                    if (loads[peer] < loads[rank]) rank = peer;
                }
            }
            ++loads[rank];
            experts[used] = expert;
            destinations[used] = rank;
            alternatives[used++] = alternate;
        }
    }

    if (factor == 2) {
        for (int sweep = 0; sweep < 3; ++sweep) {
            bool changed = false;
            for (int i = 0; i < used; ++i) {
                const int from = destinations[i], to = alternatives[i];
                if (loads[to] + 1 < loads[from]) {
                    destinations[i] = to;
                    alternatives[i] = from;
                    --loads[from];
                    ++loads[to];
                    changed = true;
                }
            }
            if (!changed) break;
        }
        int min_load = loads[0], max_load = loads[0];
        for (int rank = 1; rank < ReplicaRanks; ++rank) {
            if (loads[rank] < min_load) min_load = loads[rank];
            if (loads[rank] > max_load) max_load = loads[rank];
        }
        // A balanced load has no donor for the ordered two-hop swap.
        if (max_load > min_load + 1) {
            uint64_t members[ReplicaRanks] = {};
            for (int i = 0; i < used; ++i) members[destinations[i]] |= 1ULL << i;
            for (int i = 0; i < used; ++i) {
                const int from = destinations[i], via = alternatives[i];
                // A balancing swap preserves or raises the minimum load.
                if (loads[from] <= min_load + 1) continue;
                uint64_t possible = members[via];
                while (possible) {
                    const int j = __builtin_ctzll(possible);
                    possible &= possible - 1;
                    const int to = alternatives[j];
                    if (loads[to] + 1 < loads[from]) {
                        destinations[i] = via;
                        alternatives[i] = from;
                        destinations[j] = to;
                        alternatives[j] = via;
                        --loads[from];
                        ++loads[to];
                        members[from] ^= 1ULL << i;
                        members[via] ^= (1ULL << i) | (1ULL << j);
                        members[to] |= 1ULL << j;
                        break;
                    }
                }
            }
        }
    }
    for (int i = 0; i < used; ++i) owner.SetValue(experts[i], destinations[i]);
}

using LocalRoutes = Table<int32_t, 1, 64>;
using LocalRouteMasks = Table<float, 1, 8>;

__tf__ __aicore__ inline void find_local_routes(
    Table<int32_t, MaxRows, RouteStride>::TileDType __in__ picked_arg,
    ReplicaMap::TileDType __in__ owner_arg, ReplicaMap::TileDType __in__ placement_arg,
    LocalRoutes::TileDType __out__ local_arg,
    LocalRouteMasks::TileDType __out__ masks_arg, int group)
{
    auto* picked = (__ubuf__ int32_t*)__cce_get_tile_ptr(picked_arg);
    auto* owner = (__ubuf__ int32_t*)__cce_get_tile_ptr(owner_arg);
    auto* placement = (__ubuf__ int32_t*)__cce_get_tile_ptr(placement_arg);
    auto* local = (__ubuf__ int32_t*)__cce_get_tile_ptr(local_arg);
    auto* masks = (__ubuf__ float*)__cce_get_tile_ptr(masks_arg);
    __VEC_SCOPE__ {
        constexpr int Chunk = 16;
        constexpr int Routes = MaxRows * RouteStride;
        MaskReg full = pset_b32(PAT_ALL);
        MaskReg one = pset_b32(PAT_VL1);
        uint32_t live = Routes;
        MaskReg valid = plt_b32(live, POST_UPDATE);
        RegTensor<int32_t> expert, entry, rank, slot, position, ones, end;
        vlds(expert, picked, 0, NORM);
        MaskReg found;
        vcmps_ge(found, expert, 0, valid);
        vgather2(rank, owner, (RegTensor<uint32_t>&)expert, found);
        MaskReg on_rank;
        vcmps_eq(on_rank, rank, group, found);
        vgather2(entry, placement, (RegTensor<uint32_t>&)expert, on_rank);
        vshrs(slot, entry, 6, on_rank, MODE_ZEROING);
        vsts(slot, local, 0, NORM_B32, valid);
        vci(position, 0, INC_ORDER);
        RegTensor<int32_t> shift_mask;
        vdup(shift_mask, Chunk - 1, full, MODE_ZEROING);
        vand(end, position, shift_mask, full, MODE_ZEROING);
        vdup(ones, 1, full, MODE_ZEROING);
        RegTensor<uint32_t> bits;
        vshl(bits, (RegTensor<uint32_t>&)ones, end, on_rank, MODE_ZEROING);
#pragma unroll
        for (uint16_t chunk = 0; chunk < Routes / Chunk; ++chunk) {
            MaskReg lo, hi, lanes;
            vcmps_ge(lo, position, chunk * Chunk, valid);
            vcmps_lt(hi, position, (chunk + 1) * Chunk, valid);
            pand(lanes, lo, hi, valid);
            RegTensor<float> sum, zero;
            vcvt(sum, (RegTensor<int32_t>&)bits, full, ROUND_R);
            vdup(zero, 0.0f, full, MODE_ZEROING);
            vsel(sum, sum, zero, lanes);
            vcadd(sum, sum, full, MODE_ZEROING);
            vsts(sum, masks, chunk, ONEPT_B32, one);
        }
    }
}

template <bool Replicated, bool Compact = false>
__aicore__ inline void emit_groups(__gm__ int64_t* args, Table<int32_t, MaxRows, RouteStride>& picked,
                                   Table<float, MaxRows, RouteStride>& values, int live_rows,
                                   int replica_factor)
{
    auto* expert_ids = data<int32_t>(args, 5);
    auto* counts = data<int32_t>(args, 6);
    auto* tokens = data<int32_t>(args, 7);
    auto* route_weights = data<float>(args, 8);
    auto* reverse = data<int32_t>(args, 9);
    const int rows = args[10], topk = args[12], slots = args[13];
    const int groups = args[16], group = args[17] & (groups - 1);
    const int shift = __builtin_ctz(static_cast<uint32_t>(groups));
    Table<int32_t, MaxRows, RouteStride> inverse(rows);
    TASSIGN(inverse, ReverseUb);
    TEXPANDS(inverse, static_cast<int32_t>(-1));
    ReplicaMap placement(1), owner(1);
    if constexpr (Replicated) {
        TASSIGN(placement, 32768);
        TASSIGN(owner, 32768 + ReplicaExperts * sizeof(int32_t));
        if (replica_factor == 2) {
            GM<int32_t, 1, ReplicaExperts> input(data<int32_t>(args, 18), {1, ReplicaExperts}, {1, ReplicaExperts});
            TLOAD(placement, input);
        }
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    }
    Table<int32_t, 1, 64> by_expert(1), lengths(1);
    Table<int32_t, MaxRoutes, M> grouped_tokens(slots);
    Table<float, MaxRoutes, M> grouped_weights(slots);
    TASSIGN(by_expert, 0);
    TASSIGN(lengths, 256);
    TASSIGN(grouped_tokens, 512);
    TASSIGN(grouped_weights, 512 + MaxRoutes * M * sizeof(int32_t));
    TEXPANDS(by_expert, static_cast<int32_t>(-1));
    TEXPANDS(lengths, static_cast<int32_t>(0));
    TEXPANDS(grouped_tokens, static_cast<int32_t>(-1));
    TEXPANDS(grouped_weights, 0.0f);
    Table<int32_t, 1, 384> last_slot(1);
    TASSIGN(last_slot, 512 + 2 * MaxRoutes * M * sizeof(int32_t));
    TEXPANDS(last_slot, static_cast<int32_t>(-1));
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

    if constexpr (Replicated) {
        assign_replicas(picked, live_rows, topk, replica_factor, placement, owner);
    }

    int used = 0;
    if constexpr (Compact) {
        LocalRoutes local(1);
        LocalRouteMasks masks(1);
        TASSIGN(local, 36 * 1024);
        TASSIGN(masks, 36 * 1024 + 256);
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        find_local_routes(picked.data(), owner.data(), placement.data(), local.data(), masks.data(), group);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        for (int chunk = 0; chunk < MaxRows * RouteStride / 16; ++chunk) {
            auto pending = static_cast<uint32_t>(masks.GetValue(chunk));
            while (pending) {
                const int pos = 16 * chunk + __builtin_ctz(pending);
                pending &= pending - 1;
                const int expert = local.GetValue(pos) - 1;
                int slot = last_slot.GetValue(expert);
                if (slot < 0) {
                    slot = used++;
                    by_expert.SetValue(slot, expert);
                    last_slot.SetValue(expert, slot);
                }
                const int lane = lengths.GetValue(slot);
                lengths.SetValue(slot, lane + 1);
                inverse.SetValue(pos, slot * M + lane);
            }
        }
    } else {
        for (int row = 0; row < live_rows; ++row) {
            for (int choice = 0; choice < topk; ++choice) {
                const int pos = row * RouteStride + choice;
                const int global_expert = picked.GetValue(pos);
                int expert;
                if constexpr (Replicated) {
                    if (owner.GetValue(global_expert) != group) continue;
                    expert = replica_factor == 2 ? (placement.GetValue(global_expert) >> 6) - 1 : global_expert;
                } else {
                    if ((global_expert & (groups - 1)) != group) continue;
                    expert = global_expert >> shift;
                }
                int slot = last_slot.GetValue(expert);
                if (slot < 0) {
                    slot = used++;
                    by_expert.SetValue(slot, expert);
                    last_slot.SetValue(expert, slot);
                }
                const int lane = lengths.GetValue(slot);
                lengths.SetValue(slot, lane + 1);
                inverse.SetValue(pos, slot * M + lane);
            }
        }
    }
    lengths.SetValue(slots, used);
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    scatter_routes(inverse.data(), values.data(), grouped_tokens.data(), grouped_weights.data(), rows * RouteStride);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    store_table(by_expert, expert_ids, 1);
    store_table(lengths, counts, 1);
    store_table(grouped_tokens, tokens, slots);
    store_table(grouped_weights, route_weights, slots);
    store_table(inverse, reverse, rows);
    pipe_barrier(PIPE_ALL);
}

template <bool Replicated>
__aicore__ inline void select_and_group(__gm__ int64_t* args, int replica_factor)
{

    auto* logits = data<float>(args, 0);
    auto* bias = data<float>(args, 1);
    auto* active = data<int32_t>(args, 2);
    auto* ids = data<int32_t>(args, 3);
    auto* weights = data<float>(args, 4);
    const int rows = args[10], experts = args[11], topk = args[12];
    const uint32_t bits = args[15];
    const float route_scale = __builtin_bit_cast(float, bits);
    dcci(active, SINGLE_CACHE_LINE);
    const int live_rows = *active < rows ? *active : rows;
    const bool live = live_rows > 0 && (!args[14] || live_rows == rows);

    Table<int32_t, MaxRows, RouteStride> picked(rows);
    Table<float, MaxRows, RouteStride> values(rows);
    TASSIGN(picked, IdsUb);
    TASSIGN(values, WeightsUb);
    TEXPANDS(picked, static_cast<int32_t>(-1));
    TEXPANDS(values, 0.0f);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    if (live) {
        if (experts == 384) select<384>(logits, bias, live_rows, topk, route_scale, picked, values);
        else select<128>(logits, bias, live_rows, topk, route_scale, picked, values);
    }

    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    store_table(picked, ids, rows);
    store_table(values, weights, rows);

    emit_groups<Replicated>(args, picked, values, live ? live_rows : 0, replica_factor);
}

__aicore__ inline void group_replicated_rows(__gm__ int64_t* args, int factor)
{
    const int rows = args[10];
    Table<int32_t, MaxRows, RouteStride> picked(rows);
    Table<float, MaxRows, RouteStride> values(rows);
    TASSIGN(picked, IdsUb);
    TASSIGN(values, WeightsUb);
    GM<int32_t, DYNAMIC, RouteStride> ids(data<int32_t>(args, 3), {rows, RouteStride}, {rows, RouteStride});
    GM<float, DYNAMIC, RouteStride> weights(data<float>(args, 4), {rows, RouteStride}, {rows, RouteStride});
    TLOAD(picked, ids);
    TLOAD(values, weights);
    if (factor == 2 && rows == MaxRows && args[12] == 6) emit_groups<true, true>(args, picked, values, rows, factor);
    else emit_groups<true>(args, picked, values, rows, factor);
}
}  // namespace

DSV41_KERNEL_ENTRY(__gm__ int64_t* args)
{
    select_and_group<false>(args, 1);
}
