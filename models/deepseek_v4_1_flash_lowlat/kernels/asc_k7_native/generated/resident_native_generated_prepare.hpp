// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include <pto/pto-inst.hpp>
#include "dspark_state.hpp"

using namespace dsv41;

#ifdef __DAV_VEC__
namespace {
using RopeRow = pto::Tile<pto::TileType::Vec, float, 1, Rope>;
using RopeGM = pto::GlobalTensor<float, pto::Shape<1, 1, 1, 1, Rope>, pto::Stride<Rope, Rope, Rope, Rope, 1>>;

__aicore__ void prepare_rope(
    __gm__ float* cos, __gm__ float* sin, int index, __gm__ float* target_cos, __gm__ float* target_sin)
{
    RopeRow c, s;
    pto::TASSIGN(c, 0);
    pto::TASSIGN(s, Rope * sizeof(float));
    if (index < 0) {
        pto::TEXPANDS(c, 1.0f);
        pto::TEXPANDS(s, 0.0f);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    } else {
        RopeGM src_cos(cos + index * Rope), src_sin(sin + index * Rope);
        pto::TLOAD(c, src_cos);
        pto::TLOAD(s, src_sin);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    }
    RopeGM dst_cos(target_cos), dst_sin(target_sin);
    pto::TSTORE(dst_cos, c);
    pto::TSTORE(dst_sin, s);
    pipe_barrier(PIPE_ALL);
}

__aicore__ int verify_token(
    __gm__ int32_t* state, __gm__ int32_t* pending, int width, int row)
{
    if (row >= width) return 0;
    if (row > 0) return ::dsv41::load_device_i32(pending + (row - 1) * 16);
    return ::dsv41::load_device_i32(state + Anchor);
}

using WindowRow = pto::Tile<pto::TileType::Vec, int32_t, 1, UnionCarrier>;
using TokenRow = pto::Tile<pto::TileType::Vec, int32_t, 1, M>;
using WindowGM = pto::GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, UnionCarrier>,
                                   pto::Stride<UnionCarrier, UnionCarrier, UnionCarrier, UnionCarrier, 1>>;
using TokenGM = pto::GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, M>, pto::Stride<M, M, M, M, 1>>;

__tf__ __aicore__ void make_window(
    WindowRow::TileDType __out__ index, WindowRow::TileDType __out__ keys,
    TokenRow::TileDType __out__ slots, int pos, int width)
{
    auto* index_row = (__ubuf__ int32_t*)__cce_get_tile_ptr(index);
    auto* key_row = (__ubuf__ int32_t*)__cce_get_tile_ptr(keys);
    auto* dest = (__ubuf__ int32_t*)__cce_get_tile_ptr(slots);
    __VEC_SCOPE__ {
        const MaskReg all = pset_b32(PAT_ALL);
        const MaskReg tokens = pset_b32(PAT_VL16);
        RegTensor<int32_t> lane, invalid, wrap;
        vci(lane, 0, INC_ORDER);
        vbr(invalid, -1);
        vbr(wrap, Window - 1);
        MaskReg valid_rows;
        vcmps_lt(valid_rows, lane, width, tokens);
        RegTensor<int32_t> write_slot;
        vadds(write_slot, lane, Window, tokens, MODE_ZEROING);
        vsel(write_slot, write_slot, invalid, valid_rows);
        vsts(write_slot, dest, 0, NORM_B32, tokens);
        for (uint16_t block = 0; block < UnionCarrier / 32; ++block) {
            const MaskReg lanes = pset_b32(PAT_VL32);
            RegTensor<int32_t> key, committed, provisional, slot;
            vadds(key, lane, pos - Window + 1 + block * 32, all, MODE_ZEROING);
            MaskReg valid, shadow, low;
            vcmps_ge(low, key, 0, lanes);
            vcmps_lt(valid, key, pos + width, low);
            vcmps_ge(shadow, key, pos, lanes);
            vand(committed, key, wrap, lanes, MODE_ZEROING);
            vadds(provisional, key, Window - pos, lanes, MODE_ZEROING);
            vsel(slot, provisional, committed, shadow);
            if (!width) vcmps_lt(valid, lane, 0, lanes);
            vsel(slot, slot, invalid, valid);
            vsel(key, key, invalid, valid);
            vsts(slot, index_row, block * 32, NORM_B32, lanes);
            vsts(key, key_row, block * 32, NORM_B32, lanes);
        }
    }
}
}  // namespace
#endif

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
#ifdef __DAV_VEC__
    auto* state = phase2_data<int32_t>(args, 0);
    auto* control = phase2_data<int32_t>(args, 1);
    auto* pending = phase2_data<int32_t>(args, 2);
    auto* token_map = phase2_data<int32_t>(args, 3);
    auto* multiplier = phase2_data<int64_t>(args, 4);
    auto* buckets = phase2_data<int32_t>(args, 5);
    auto* cos = phase2_data<float>(args, 6);
    auto* sin = phase2_data<float>(args, 7);
    auto* request = phase2_data<int32_t>(args, 8);
    auto* ids = phase2_data<int32_t>(args, 9);
    auto* positions = phase2_data<int32_t>(args, 10);
    auto* active = phase2_data<int32_t>(args, 11);
    auto* slots = phase2_data<int32_t>(args, 12);
    auto* window = phase2_data<int32_t>(args, 13);
    auto* key_positions = phase2_data<int32_t>(args, 14);
    auto* target_cos = phase2_data<float>(args, 15);
    auto* target_sin = phase2_data<float>(args, 16);
    auto* cmp_cos = phase2_data<float>(args, 17);
    auto* cmp_sin = phase2_data<float>(args, 18);
    auto* engram = phase2_data<int32_t>(args, 19);
    int rows = args[20];
    int capacity = args[21];

    const int state_valid = ::dsv41::load_device_i32(state + Valid);
    const int state_gen = ::dsv41::load_device_i32(state + Generation);
    const int state_pos = ::dsv41::load_device_i32(state + Position);
    const int state_limit = ::dsv41::load_device_i32(state + Limit);
    const int state_count = ::dsv41::load_device_i32(state + Count);
    const int ctrl_expected = ::dsv41::load_device_i32(control + Expected);
    const int ctrl_anchor_only = ::dsv41::load_device_i32(control + AnchorOnly);
    bool valid = state_valid == 1 && state_gen == ctrl_expected &&
                 state_pos >= 0 && state_pos < state_limit && state_pos < capacity;
    int pos = valid ? state_pos : 0;
    int limit = min_int(state_limit, capacity);
    int drafts = min_int(min_int(Spec, max_int(0, state_count)), rows - 1);
    int width = valid ? 1 + min_int(drafts, limit - pos - 1) : 0;
    if (ctrl_anchor_only && valid) width = 1;
    const int block = get_block_idx(args);
    const int workers = get_block_num(args);
    if (block == 0) {
    WindowRow indices, keys;
    TokenRow write_slots;
    pto::TASSIGN(indices, 256);
    pto::TASSIGN(keys, 896);
    pto::TASSIGN(write_slots, 1536);
    make_window(indices.data(), keys.data(), write_slots.data(), pos, width);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    for (int layer = block; layer < 1; layer += workers) {
        TokenGM entry(slots + layer * M);
        WindowGM window_row(window + layer * UnionCarrier);
        pto::TSTORE(entry, write_slots);
        pto::TSTORE(window_row, indices);
    }
        WindowGM pos_out(key_positions);
        pto::TSTORE(pos_out, keys);
        request[0] = pos;
        request[1] = width;
        active[0] = max_int(1, width);
        for (int row = 0; row < M; ++row) {
            positions[row] = row < width ? pos + row : -1;
            ids[row] = verify_token(state, pending, width, row);
        }
        flush_row(reinterpret_cast<__gm__ uint8_t*>(request), 8 * sizeof(int32_t));
        flush_row(reinterpret_cast<__gm__ uint8_t*>(ids), M * sizeof(int32_t));
        flush_row(reinterpret_cast<__gm__ uint8_t*>(positions), M * sizeof(int32_t));
        flush_row(reinterpret_cast<__gm__ uint8_t*>(active), 8 * sizeof(int32_t));
    }
    pipe_barrier(PIPE_ALL);
    for (int job = block; job < 6 * rows; job += workers) {
        int row = job % rows;
        int pack = job / rows;
        int at = row < width ? pos + row : -1;
        if (pack < 2) {
            int src = at >= 0 ? pack * capacity + at : -1;
            prepare_rope(cos, sin, src, target_cos + (pack * M + row) * Rope, target_sin + (pack * M + row) * Rope);
        } else {
            int compressed = pack == 5 ? at : at >= 0 && (at & 1) ? at - 1 : -1;
            int src = compressed >= 0 ? capacity + compressed : -1;
            int offset = ((pack - 2) * M + row) * Rope;
            prepare_rope(cos, sin, src, cmp_cos + offset, cmp_sin + offset);
        }
    }
    for (int job = block; job < 6 * rows; job += workers) {
        const int hash_row = job / 3;
        const int group = job % 3 * 8;
        int layer = hash_row / rows;
        int row = hash_row % rows;
        using Hash = pto::Tile<pto::TileType::Vec, int32_t, 1, 8>;
        Hash packed;
        pto::TASSIGN(packed, 0);
        uint64_t products[4];
        bool blocked = false;
        for (int shift = 0; shift < 4; ++shift) {
            int at = row - shift;
            int raw = at < 0 ? choose_token(pending, state, at) : verify_token(state, pending, width, at);
            blocked = blocked || pos + row < shift || raw < 0 || raw >= Vocab;
            int token = blocked ? ::dsv41::load_device_i32(control + Pad) : token_map[raw];
            products[shift] = uint64_t{static_cast<uint32_t>(token)} * multiplier[layer * 4 + shift];
        }
        uint64_t xor_bits = products[0] ^ products[1];
        if (group >= 8) xor_bits ^= products[2];
        if (group >= 16) xor_bits ^= products[3];
        const int64_t rolling = static_cast<int64_t>(xor_bits);
        for (int i = 0; i < 8; ++i) {
            const int feature = group + i;
            const int bucket = (layer * HashColumns + feature) * 2;
            const int prime = buckets[bucket];
            int id = -1;
            if (row < width && prime > 0) {
                const int64_t remainder = rolling % prime;
                id = static_cast<int>(remainder < 0 ? remainder + prime : remainder) + buckets[bucket + 1];
            }
            packed.SetValue(i, id);
        }
        using HashGM = pto::GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 8>,
                                        pto::Stride<HashColumns, HashColumns, HashColumns, HashColumns, 1>>;
        HashGM dst(engram + hash_row * HashColumns + group);
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        pto::TSTORE(dst, packed);
        pipe_barrier(PIPE_ALL);
    }
#endif
}
