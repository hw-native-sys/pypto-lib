// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------


#pragma once

#include "mk_aux_shared.hpp"
#include "phase2_codec.hpp"
#include "bf16_proj_pipeline.hpp"
#include "index_candidates.hpp"
#include "index_merge_common.hpp"

#define get_block_idx(args) get_block_idx()
#define get_block_num(args) get_block_num()
#if defined(__DAV_CUBE__)
namespace dsv41::aux::source_pair {
#define kernel_entry mk_aux_source_pair
#include "compressor_pair.cpp"
#undef kernel_entry
}
namespace dsv41::aux::source_projection {
#define kernel_entry mk_aux_source_projection
#include "bf16_proj_fast.cpp"
#undef kernel_entry
}
#endif
namespace dsv41::aux::source_scan {
#define kernel_entry mk_aux_source_scan
#include "index_scan.cpp"
#undef kernel_entry
}
namespace dsv41::aux::source_scan {
#if defined(__DAV_VEC__)
struct CoalescedKeys {
    __gm__ uint8_t* keys;
    __gm__ int32_t* pages;
    __gm__ int32_t* plan;
    int page_rows, page_count, history, anchor, ratio, row, length;
    bool planned;

    __aicore__ inline void stage(int block, int last, int stride, int slot,
                                 int (&logical_block)[BlocksPerTile], int (&logical)[TokenTile],
                                 __gm__ uint8_t* stage) const
    {
        for (int i = 0; i < BlocksPerTile; ++i) {
            const int item = block + i * stride;
            logical_block[i] = item >= last ? -1 : (planned ? plan[item] : item);
        }
        const int base = KeyUb + slot * KeySlotBytes;
        const auto event = static_cast<event_t>(slot);
        RawKeys raw;
        KeyPayload payload;
        CodeRow codes;
        TASSIGN(raw, base);
        TASSIGN(payload, base);
        TASSIGN(codes, base + TokenTile * RawStride);
        TEXPANDS(raw, static_cast<uint8_t>(0));
        set_flag(PIPE_V, PIPE_MTE2, event);
        wait_flag(PIPE_V, PIPE_MTE2, event);
        int physical[TokenTile];
        for (int key = 0; key < TokenTile; ++key) {
            const int block_id = logical_block[key / Coarse];
            const int id = block_id * Coarse + key % Coarse;
            physical[key] = block_id >= 0 && id < length
                ? physical_key(id, anchor, ratio, row, page_rows, pages, page_count, history)
                : -1;
            logical[key] = physical[key] < 0 ? -1 : id;
        }
        using Records = Tile<TileType::Vec, uint8_t, TokenTile, RawStride, BLayout::RowMajor, DYNAMIC, 68>;
        using Shape = TileShape2D<uint8_t, DYNAMIC, 68>;
        using Stride = pto::Stride<1, 1, 1, 68, 1>;
        for (int key = 0; key < TokenTile;) {
            if (physical[key] < 0) {
                ++key;
                continue;
            }
            int count = 1;
            while (key + count < TokenTile && physical[key + count] == physical[key] + count) ++count;
            Records fragment(count);
            TASSIGN(fragment, base + key * RawStride);
            GlobalTensor<uint8_t, Shape, Stride> source(keys + physical[key] * 68, Shape(count, 68));
            TLOAD(fragment, source);
            key += count;
        }
        set_flag(PIPE_MTE2, PIPE_V, event);
        wait_flag(PIPE_MTE2, PIPE_V, event);
        gather_key_codes(codes.data(), raw.data());
        set_flag(PIPE_V, PIPE_MTE3, event);
        wait_flag(PIPE_V, PIPE_MTE3, event);
        GM<uint8_t, TokenTile, 64> dest(stage);
        GM<uint32_t, 1, TokenTile> scale(reinterpret_cast<__gm__ uint32_t*>(stage + TokenTile * 64));
        TSTORE(dest, payload);
        TSTORE(scale, codes);
        set_intra_block(PIPE_MTE3, DataReady + slot);
    }
};
constexpr int FineScanBitsUb = 28672;

template <int Words>
struct ScanMask {
    Tile<TileType::Vec, uint32_t, 1, Words> bitmap;
    uint32_t bits = 0;
    int word = -1;

    __aicore__ inline void start(int address)
    {
        TASSIGN(bitmap, address);
        TEXPANDS(bitmap, 0u);
    }

    __aicore__ inline void add(int id)
    {
        const int next = id >> 5;
        if (next != word) {
            if (word >= 0) bitmap.SetValue(word, bits);
            word = next;
            bits = 0;
        }
        bits |= 1u << (id & 31);
    }

    __aicore__ inline void store(__gm__ uint32_t* out)
    {
        if (word >= 0) bitmap.SetValue(word, bits);
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
        using Mask = GlobalTensor<uint32_t, TileShape2D<uint32_t, 1, Words>, BaseShape2D<uint32_t, 1, Words>>;
        Mask target(out);
        TSTORE(target, bitmap);
    }
};

__aicore__ inline void select_coalesced(__gm__ int64_t* args, int row, int length, int first, int last, int stride
                                        , __gm__ uint32_t* finest = nullptr
)
{
    auto* weights = phase2_data<float>(args, 2) + row * Heads;
    auto* request = phase2_data<int32_t>(args, 5);
    auto* plan = phase2_data<int32_t>(args, 6) + row * (Pool + 16);
    auto* stage = phase2_data<uint8_t>(args, 7) + row * StagingLanes * Scratch;
    auto* top = phase2_data<int32_t>(args, 8) + row * Top * 2;
    auto* pool = phase2_data<int32_t>(args, 9) + row * Pool * 2;
    const bool coarse = args[17];
    const int blocks = first < last ? (last - first + stride - 1) / stride : 0;
    const int tiles = (blocks + BlocksPerTile - 1) / BlocksPerTile;
    const bool keep_all_keys = blocks <= Top / Coarse;
    const bool keep_all_blocks = blocks <= Pool;
    CandidateRow<Top> top_items;
    CandidateRow<Pool> pool_items;
    TASSIGN(top_items, HeapUb);
    TASSIGN(pool_items, HeapUb + Top * sizeof(IndexPair));
    pad_candidates<Top>(top_items.data());
    if (coarse) pad_candidates<Pool>(pool_items.data());
    ScanMask<32> fine_mask;
    if (finest) fine_mask.start(FineScanBitsUb);
    if (finest) {
        set_flag(PIPE_V, PIPE_S, EVENT_ID3);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
    }
    auto* local_top = reinterpret_cast<__ubuf__ IndexPair*>(top_items.data());
    auto* local_pool = reinterpret_cast<__ubuf__ IndexPair*>(pool_items.data());

    ResultTile dots;
    WeightTile factors;
    Tile<TileType::Vec, bfloat16_t, 1, Heads> rounded_factors;
    ScoreTile totals;
    Tile<TileType::Vec, uint16_t, 1, TokenTile> bits;
    constexpr int Factors = Received + StagingLanes * Heads * TokenTile * sizeof(bfloat16_t);
    TASSIGN(factors, Factors);
    TASSIGN(rounded_factors, Factors + Heads * sizeof(float));
    TASSIGN(totals, Factors + Heads * (sizeof(float) + sizeof(bfloat16_t)));
    TASSIGN(bits, Factors + Heads * (sizeof(float) + sizeof(bfloat16_t)));
    if (blocks != 0) {
        GM<float, 1, Heads> source(weights);
        TLOAD(factors, source);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        TCVT(rounded_factors, factors, RoundMode::CAST_RINT);
        TCVT(factors, rounded_factors, RoundMode::CAST_NONE);
        TMULS(factors, factors, 0.015625f);
        TCVT(rounded_factors, factors, RoundMode::CAST_RINT);
        TCVT(factors, rounded_factors, RoundMode::CAST_NONE);
    }
    CoalescedKeys keys{
        phase2_data<uint8_t>(args, 3), phase2_data<int32_t>(args, 4), plan,
        static_cast<int>(args[11]), static_cast<int>(args[12]), static_cast<int>(args[13]), request[0],
        static_cast<int>(args[14]), row, length, args[16] && plan[Pool] == 0,
    };
    int logical[StagingLanes][TokenTile];
    int logical_block[StagingLanes][BlocksPerTile];
    for (int slot = 0; slot < StagingLanes && slot < tiles; ++slot) {
        keys.stage(first + slot * BlocksPerTile * stride, last, stride, slot,
                   logical_block[slot], logical[slot], stage + slot * Scratch);
    }
    int top_count = 0, pool_count = 0;
    for (int step = 0; step < tiles; ++step) {
        const int slot = step % StagingLanes;
        TASSIGN(dots, Received + slot * Heads * TokenTile * sizeof(bfloat16_t));
        wait_intra_block(PIPE_V, ScoresReady + slot);
        weight_scores(dots.data(), factors.data(), totals.data());
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        for (int i = 0; i < BlocksPerTile; ++i) {
            const int block_id = logical_block[slot][i];
            if (block_id < 0) continue;
            uint16_t block_score = 0xff80;
            for (int key = i * Coarse; key < (i + 1) * Coarse; ++key) {
                const int id = logical[slot][key];
                if (id < 0) continue;
                const uint16_t total = bits.GetValue(key);
                if ((total & 0x7fffu) > 0x7f80u || total == 0xff80u) continue;
                const IndexPair candidate{id, total};
                if (finest) fine_mask.add(id);
                if (keep_all_keys) write_pair(local_top, top_count++, candidate);
                else add_pair(local_top, Top, top_count, candidate);
                if (bf16_value(total) > bf16_value(block_score)) block_score = total;
            }
            if (coarse) {
                const bool newest = block_id == (length - 1) / Coarse;
                if (newest || block_score != 0xff80) {
                    if (block_score == 0x7f80) block_score = 0x7f7f;
                    const IndexPair candidate{block_id, newest ? 0x7f80 : block_score};
                    if (keep_all_blocks) write_pair(local_pool, pool_count++, candidate);
                    else add_pair(local_pool, Pool, pool_count, candidate);
                }
            }
        }
        const int next = step + StagingLanes;
        if (next < tiles) {
            keys.stage(first + next * BlocksPerTile * stride, last, stride, slot,
                       logical_block[slot], logical[slot], stage + slot * Scratch);
        }
    }
    if (blocks == 0) {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    } else {
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    }
    store_candidates<Top>(top_items, top);
    if (coarse) store_candidates<Pool>(pool_items, pool);
    if (finest) fine_mask.store(finest);
    pipe_barrier(PIPE_MTE3);
}
#endif
__aicore__ inline void run_coalesced(__gm__ int64_t* args
#if defined(__DAV_VEC__)
                                     , __gm__ uint32_t* finest = nullptr
#endif
)
{
    auto* request = phase2_data<int32_t>(args, 5);
    int rank = args[10];
    int ratio = args[14], mode = args[15];
    int row = get_block_idx();
    if (row >= request[1] || (mode == 1 && row % static_cast<int>(args[19]) != rank)) {
#ifdef __DAV_VEC__
        select_coalesced(args, row, 0, 0, 0, 1
                         , finest
        );
#endif
        return;
    }
    int length = (request[0] + row + 1) / ratio;
    if (length < 0) length = 0;
    // Rotate the surplus tail across rank-local token rows.
    int begin = mode == 2 ? (rank + row) % static_cast<int>(args[19]) : 0;
    int stride = mode == 2 ? static_cast<int>(args[19]) : 1;
    int blocks = (length + Coarse - 1) / Coarse;
    if (args[16]) blocks = phase2_data<int32_t>(args, 6)[row * (Pool + 16) + Pool + 1];
#ifdef __DAV_CUBE__
    score_tiles(args, row, begin, blocks, stride);
#elif defined(__DAV_VEC__)
    select_coalesced(args, row, length, begin, blocks, stride
                     , finest
    );
#endif
}

}
#if defined(__DAV_VEC__)
namespace dsv41::aux::source_pack {
__aicore__ inline int pack_code(float value, int tie)
{
    const uint32_t bits = float_bits(value);
    const uint32_t mag = bits & 0x7fffffffu;
    const int sign = (bits >> 28) & 8u;
    if (mag > 0x7f800000u) return sign;
    const uint32_t odd = tie != 2;
    const uint32_t even = tie == 0;
    int code;
    if (mag >= 0x3fe00000u + even) {
        if (mag >= 0x40600000u + even) code = mag >= 0x40a00000u + odd ? 7 : 6;
        else code = mag >= 0x40200000u + odd ? 5 : 4;
    } else {
        if (mag >= 0x3f400000u + even) code = mag >= 0x3fa00000u + odd ? 3 : 2;
        else code = mag >= 0x3e800000u + odd ? 1 : 0;
    }
    return code | sign;
}

template <int Width, int Group, bool E8, typename Source, typename Angle, typename Output>
__aicore__ inline void encode_tree(
    Source source, Angle cos, Angle sin, Output dst, int tie, bool round_rope,
    Output separate_scales = nullptr, bool apply_rope = true)
{
    for (int group = 0; group < Width / Group; ++group) {
        float values[Group];
        float maximum = 0.0f;
        for (int i = 0; i < Group; ++i) {
            const int col = group * Group + i;
            values[i] = apply_rope ? rotate_element(source, cos, sin, col, Width, round_rope)
                                   : source_value(source[col]);
            float magnitude = abs_value(values[i]);
            if (magnitude > maximum) maximum = magnitude;
        }
        float scale = maximum / 6.0f;
        if constexpr (E8) {
            uint32_t bits = float_bits(scale);
            uint32_t code = (bits >> 23) + ((bits & 0x7fffffu) != 0);
            if (code < 1) code = 1;
            if (code > 254) code = 254;
            auto* scales = separate_scales ? separate_scales : dst + Width / 2;
            scales[group] = code;
            scale = e8_value(code);
        } else {
            if (scale < 0.001953125f) scale = 0.001953125f;
            uint16_t bits = bf16_bits(scale);
            dst[Width / 2 + group * 2] = bits & 255;
            dst[Width / 2 + group * 2 + 1] = bits >> 8;
            scale = bf16_value(bits);
        }
        float reciprocal = 1.0f / scale;
        for (int i = 0; i < Group; i += 2) {
            dst[(group * Group + i) / 2] =
                pack_code(values[i] * reciprocal, tie) | (pack_code(values[i + 1] * reciprocal, tie) << 4);
        }
    }
}
#define encode_fp4 encode_tree
#define kernel_entry mk_aux_source_pack
#include "compressor_pack.cpp"
#undef kernel_entry
#undef encode_fp4
}
namespace dsv41::aux::source_query {
#define kernel_entry mk_aux_source_query
#include "index_query.cpp"
#undef kernel_entry
}
namespace dsv41::aux::source_plan {
#define kernel_entry mk_aux_source_plan
#include "index_plan.cpp"
#undef kernel_entry
}
namespace dsv41::aux::source_merge {
#define kernel_entry mk_aux_source_merge
#include "index_merge.cpp"
#undef kernel_entry
}
#endif
#undef get_block_idx
#undef get_block_num

namespace dsv41::aux {

struct SourceArgs {
    Mesh fine;
    Mesh coarse;
    uint64_t pair;
    uint64_t latent_projection;
    uint64_t index_projection;
    uint64_t publish;
    uint64_t query;
    uint64_t plan;
    uint64_t scan;
    uint64_t merge_fine;
    uint64_t merge_coarse;
    uint64_t projected;
    uint64_t gates;
    uint64_t gamma;
    uint64_t request;
    uint64_t ring;
    uint64_t provisional;
    uint64_t latent;
    uint64_t projected_index;
    uint64_t index_gamma;
    uint64_t index;
    uint64_t local_top;
    uint64_t local_pool;
    uint64_t receipt;
    uint32_t rows;
    uint32_t ratio;
    uint32_t reindex;
    uint32_t coarse_enabled;
};
static_assert(sizeof(SourceArgs) == 288);

#if defined(__DAV_VEC__)
template <int Width>
__aicore__ inline void normalise(__gm__ bfloat16_t* gain, __gm__ bfloat16_t* output)
{
    Tile<TileType::Vec, float, 1, Width> f, square, gamma;
    Tile<TileType::Vec, bfloat16_t, 1, Width> bf, weight;
    Tile<TileType::Vec, float, Width / 8, 8> panels;
    Tile<TileType::Vec, float, 1, 8> sum;
    TASSIGN(f, 0);
    TASSIGN(square, 8192);
    TASSIGN(panels, 8192);
    TASSIGN(bf, 12288);
    TASSIGN(weight, 14336);
    TASSIGN(gamma, 16384);
    TASSIGN(sum, 20480);
    GM<bfloat16_t, 1, Width> from_gain(gain);
    GM<bfloat16_t, 1, Width> dst(output);
    TLOAD(weight, from_gain);
    TCVT(bf, f, RoundMode::CAST_RINT);
    TCVT(f, bf, RoundMode::CAST_RINT);
    TMUL(square, f, f);
    TCOLSUM(sum, panels);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    float energy = 0;
    for (int i = 0; i < 8; ++i) energy += sum.GetValue(i);
    const float factor = energy * (1.0f / Width) + 0.000001f;
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    TEXPANDS(sum, factor);
    TRSQRT(sum, sum);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    const auto inverse = sum.GetValue(0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    TCVT(gamma, weight, RoundMode::CAST_RINT);
    TMULS(f, f, inverse);
    TMUL(f, f, gamma);
    TCVT(bf, f, RoundMode::CAST_RINT);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    TSTORE(dst, bf);
}

__aicore__ inline void pool_row(const __gm__ SourceArgs& args, int row)
{
    constexpr int Width = 512;
    constexpr int StateRing = 8;
    auto* request = pointer<int32_t>(args.request);
    dcci(request, SINGLE_CACHE_LINE);
    using Line = Tile<TileType::Vec, float, 1, Width>;
    Line current, previous, score, previous_score, high, denom;
    TASSIGN(current, 0);
    TASSIGN(previous, 2048);
    TASSIGN(score, 4096);
    TASSIGN(previous_score, 6144);
    TASSIGN(high, 8192);
    TASSIGN(denom, 10240);
    if (row >= args.rows || row >= request[1]) {
        TEXPANDS(current, 0.0f);
    } else {
        auto* values = pointer<float>(args.projected) + row * Width;
        auto* gates = pointer<float>(args.gates) + row * Width;
        GM<float, 1, Width> cur(values), cur_gate(gates);
        TLOAD(current, cur);
        if (args.ratio == 2) {
            TLOAD(score, cur_gate);
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            auto* provisional = pointer<float>(args.provisional) + row * 2 * Width;
            GM<float, 1, Width> kv(provisional), gate(provisional + Width);
            TSTORE(kv, current);
            TSTORE(gate, score);
            // The pooling operation mutates the same UB rows.
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            if ((request[0] + row) % 2 == 1) {
                auto* state = pointer<float>(args.ring) + ((request[0] - 1) % StateRing) * 2 * Width;
                GM<float, 1, Width> old(row == 0 ? state : values - Width);
                GM<float, 1, Width> old_gate(row == 0 ? state + Width : gates - Width);
                TLOAD(previous, old);
                TLOAD(previous_score, old_gate);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                TMAX(high, previous_score, score);
                TSUB(previous_score, previous_score, high);
                TSUB(score, score, high);
                TEXP(previous_score, previous_score);
                TEXP(score, score);
                TADD(denom, previous_score, score);
                TDIV(previous_score, previous_score, denom);
                TDIV(score, score, denom);
                TMUL(previous, previous, previous_score);
                TMUL(current, current, score);
                TADD(current, previous, current);
            }
        } else {
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }
    }
    normalise<Width>(pointer<bfloat16_t>(args.gamma), pointer<bfloat16_t>(args.latent) + row * Width);
}

__aicore__ inline void index_row(const __gm__ SourceArgs& args, int row)
{
    constexpr int Width = 128;
    Tile<TileType::Vec, float, 1, Width> projected;
    TASSIGN(projected, 0);
    GM<float, 1, Width> src(pointer<float>(args.projected_index) + row * Width);
    TLOAD(projected, src);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    normalise<Width>(pointer<bfloat16_t>(args.index_gamma), pointer<bfloat16_t>(args.index) + row * Width);
}

template <int MaxWords>
__aicore__ inline void send_index(const __gm__ Mesh& mesh, uint64_t local, int words, int link)
{
    if (link >= mesh.ranks - 1) return;
    const int peer = link + (link >= mesh.rank);
    using Data = GM<int32_t, 1, DYNAMIC>;
    auto* row = pointer<int32_t>(mesh.inbox) + (mesh.phase * mesh.ranks + mesh.rank) * words;
    auto* destination = peer_address(row, mesh, peer);
    Data src(pointer<int32_t>(local), {1, words}, {1, words});
    Data dst(destination, {1, words}, {1, words});
    // The 2048-candidate pool can exceed one UB stage at larger row counts.
    using Buffer = Tile<TileType::Vec, int32_t, 1, MaxWords, BLayout::RowMajor, 1, DYNAMIC>;
    Buffer wire(words < MaxWords ? words : MaxWords);
    TASSIGN(wire, 0);
    pto::comm::TPUT(dst, src, wire);
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    GM<int32_t, 1, 1> ready(peer_address(flag_slot(mesh, mesh.phase, mesh.rank), mesh, peer));
    pto::comm::TNOTIFY(ready, mesh.epoch, pto::comm::NotifyOp::Set);
}
// Rank-strided scanning owns complete groups of eight logical keys.
__aicore__ inline int compact_peer_blocks(const __gm__ SourceArgs& args)
{
    if (args.fine.ranks != MaxRanks || pointer<int64_t>(args.scan)[15] != 2) return 0;
    if (args.coarse_enabled != 0 && args.coarse.ranks != args.fine.ranks) return 0;
    auto* request = pointer<int32_t>(args.request);
    const int anchor = __builtin_cce_ld_dev(request, 0);
    const int keys = (anchor + static_cast<int>(args.rows)) / static_cast<int>(args.ratio);
    if (keys <= 0) return 0;
    const int blocks = (keys + 7) / 8;
    if (blocks > 128) return 0;
    if (args.reindex != 0) {
        auto* plan = phase2_data<int32_t>(pointer<int64_t>(args.scan), 6);
        for (int row = 0; row < args.rows; ++row)
            if (static_cast<int32_t>(__builtin_cce_ld_dev(plan + row * (2048 + 16) + 2049, 0)) > blocks) return 0;
    }
    return (blocks + MaxRanks - 1) / MaxRanks;
}

constexpr int FineBitmapWords = 32;
constexpr int PlanCapacity = 2048;
constexpr int PlanStride = PlanCapacity + 16;

// The plan tail is scratch. Certify that a bounded sparse plan is unique
// before switching its rank-strided candidates to a score-free representation.
__aicore__ inline void certify_bitmap_plan(__gm__ int64_t* packet, int row)
{
    auto* plan = phase2_data<int32_t>(packet, 3) + row * PlanStride;
    const int count = __builtin_cce_ld_dev(plan + PlanCapacity + 1, 0);
    bool good = count >= 0 && count <= 64;
    if (good && count > 0) {
        WordTile<64> ids;
        TASSIGN(ids, 0);
        GlobalRow<64> src(plan);
        TLOAD(ids, src);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        int previous = -1;
        for (int i = 0; i < count; ++i) {
            const int id = ids.GetValue(i);
            good &= id > previous;
            previous = id;
        }
    }
    __builtin_cce_st_dev(static_cast<uint64_t>(good),
                         reinterpret_cast<__gm__ uint64_t*>(plan + PlanCapacity + 2), 0);
    dsb(DSB_DDR);
}

__aicore__ inline bool fine_bitmap_eligible(const __gm__ SourceArgs& args, int anchor)
{
    const int last = anchor + static_cast<int>(args.rows);
    if (last / static_cast<int>(args.ratio) <= DenseKeep && args.reindex == 0) return true;
    if (args.reindex == 0) return false;
    auto* plan = phase2_data<int32_t>(pointer<int64_t>(args.scan), 6);
    for (int row = 0; row < args.rows; ++row) {
        const int certified = __builtin_cce_ld_dev(plan + row * PlanStride + PlanCapacity + 2, 0);
        if (certified != 1) return false;
    }
    return true;
}

template <int Keep>
__aicore__ inline __gm__ uint32_t* bitmap_slot(const __gm__ Mesh& mesh, int rank, int rows, int row = 0)
{
    return pointer<uint32_t>(mesh.inbox) + ((mesh.phase * mesh.ranks + rank) * rows + row) * 2 * Keep;
}

template <int Words>
using Bitmap = Tile<TileType::Vec, uint32_t, 1, Words>;
template <int Keep, int Words>
__tf__ __aicore__ inline void decode_bitmap(
    typename Bitmap<Words>::TileDType __in__ bits_arg, typename Bitmap<Words>::TileDType __in__ offsets_arg,
    typename WordTile<Keep>::TileDType __out__ output_arg)
{
    auto* bits = (__ubuf__ uint32_t*)__cce_get_tile_ptr(bits_arg);
    auto* offsets = (__ubuf__ uint32_t*)__cce_get_tile_ptr(offsets_arg);
    auto* out = (__ubuf__ int32_t*)__cce_get_tile_ptr(output_arg);
    __VEC_SCOPE__ {
        const MaskReg all = pset_b32(PAT_VL32);
        RegTensor<uint32_t> one, powers, lower_bits, mask1, mask2, mask4;
        RegTensor<int32_t> lane;
        vbr(one, 1u);
        vbr(mask1, 0x55555555u);
        vbr(mask2, 0x33333333u);
        vbr(mask4, 0x0f0f0f0fu);
        vci(lane, 0, INC_ORDER);
        vshl(powers, one, lane, all, MODE_ZEROING);
        vsub(lower_bits, powers, one, all);
        for (uint16_t word = 0; word < Words; ++word) {
            RegTensor<uint32_t> packed, start, active, count, tmp, other;
            vlds(packed, bits, word, BRC_B32);
            vlds(start, offsets, word, BRC_B32);
            vand(active, packed, powers, all, MODE_ZEROING);
            MaskReg live;
            vcmps_ne(live, active, 0, all);
            // Popcount of the lower bits gives each live ID its unique
            // position inside this word's ascending sequence.
            vand(count, packed, lower_bits, all, MODE_ZEROING);
            vshrs(tmp, count, 1, all, MODE_ZEROING);
            vand(tmp, tmp, mask1, all, MODE_ZEROING);
            vsub(count, count, tmp, all);
            vshrs(tmp, count, 2, all, MODE_ZEROING);
            vand(tmp, tmp, mask2, all, MODE_ZEROING);
            vand(other, count, mask2, all, MODE_ZEROING);
            vadd(count, tmp, other, all, MODE_ZEROING);
            vshrs(tmp, count, 4, all, MODE_ZEROING);
            vadd(count, count, tmp, all, MODE_ZEROING);
            vand(count, count, mask4, all, MODE_ZEROING);
            vmuls(count, count, 0x01010101u, all, MODE_ZEROING);
            vshrs(count, count, 24, all, MODE_ZEROING);
            vadd(count, count, start, all, MODE_ZEROING);
            RegTensor<int32_t> ids;
            vadds(ids, lane, static_cast<int>(word) * 32, all, MODE_ZEROING);
            vscatter(ids, out, count, live);
        }
    }
}

template <int Keep, int Words>
__aicore__ inline void send_bitmap(const __gm__ Mesh& mesh, int rows, int link)
{
    if (link >= mesh.ranks - 1) return;
    const int peer = link + (link >= mesh.rank);
    using Shape = TileShape2D<uint32_t, DYNAMIC, Words>;
    using Data = GlobalTensor<uint32_t, Shape, pto::Stride<1, 1, 1, 2 * Keep, 1>>;
    using TileRows = Tile<TileType::Vec, uint32_t, M, Words, BLayout::RowMajor, DYNAMIC, Words>;
    auto* own = bitmap_slot<Keep>(mesh, mesh.rank, rows);
    Data src(own, Shape(rows, Words));
    Data dst(peer_address(own, mesh, peer), Shape(rows, Words));
    TileRows stage(rows);
    TASSIGN(stage, 0);
    pto::comm::TPUT(dst, src, stage);
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    GM<int32_t, 1, 1> ready(peer_address(flag_slot(mesh, mesh.phase, mesh.rank), mesh, peer));
    pto::comm::TNOTIFY(ready, mesh.epoch, pto::comm::NotifyOp::Set);
}

template <int Words>
using BitmapInput = Tile<TileType::Vec, uint32_t, 1, MaxRanks * Words>;

template <int Words>
__tf__ __aicore__ inline void union_bitmaps(typename BitmapInput<Words>::TileDType input)
{
    auto* bits = (__ubuf__ uint32_t*)__cce_get_tile_ptr(input);
    __VEC_SCOPE__ {
        uint32_t width = Words;
        const MaskReg valid = plt_b32(width, POST_UPDATE);
        RegTensor<uint32_t> combined;
        vlds(combined, bits, 0, NORM);
        for (uint16_t rank = 1; rank < MaxRanks; ++rank) {
            RegTensor<uint32_t> peer;
            vlds(peer, bits, rank * Words, NORM);
            vor(combined, combined, peer, valid, MODE_ZEROING);
        }
        vsts(combined, bits, 0, NORM_B32, valid);
    }
}

template <int Keep, int Words>
__aicore__ inline void merge_bitmap(__gm__ int64_t* args, const __gm__ Mesh& mesh, int row)
{
    auto* request = phase2_data<int32_t>(args, 1);
    auto* out = phase2_data<int32_t>(args, 3) + row * Keep;
    const int rows = args[6];
    WordTile<Keep> result;
    TASSIGN(result, MaxRanks * Words * sizeof(uint32_t));
    TEXPANDS(result, -1);
    if (row < request[1]) {
        BitmapInput<Words> gathered;
        TASSIGN(gathered, 0);
        using Mask = Tile<TileType::Vec, uint32_t, 1, Words>;
        using GmMask = GlobalTensor<uint32_t, TileShape2D<uint32_t, 1, Words>, BaseShape2D<uint32_t, 1, Words>>;
        for (int peer = 0; peer < MaxRanks; ++peer) {
            if (peer != mesh.rank && !wait_peer(mesh, mesh.phase, peer, row + (Keep == 512 ? 0 : 8))) return;
            Mask part;
            TASSIGN(part, peer * Words * sizeof(uint32_t));
            GmMask source(bitmap_slot<Keep>(mesh, peer, rows, row));
            TLOAD(part, source);
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        union_bitmaps<Words>(gathered.data());
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        Bitmap<Words> bits, offsets;
        TASSIGN(bits, 0);
        TASSIGN(offsets, 12288);
        int count = 0;
        for (int word = 0; word < Words; ++word) {
            offsets.SetValue(word, count);
            count += __builtin_popcount(bits.GetValue(word));
        }
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        decode_bitmap<Keep, Words>(bits.data(), offsets.data(), result.data());
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        if (args[13] != 0 && count > 0) {
            auto* pages = phase2_data<int32_t>(args, 2);
            const int page_rows = args[9], page_count = args[10];
            if ((page_rows == 64 || page_rows == 128) && page_count > 0 && page_count <= PageCapacity) {
                PageTile table(page_count);
                TASSIGN(table, 16384);
                using Shape = TileShape2D<int32_t, 1, DYNAMIC>;
                using Stride = pto::Stride<1, 1, 1, DYNAMIC, 1>;
                GlobalTensor<int32_t, Shape, Stride> source(pages, Shape(1, page_count),
                                                           Stride(1, 1, 1, page_count, 1));
                TLOAD(table, source);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                set_flag(PIPE_S, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                map_selected<Keep>(result.data(), table.data(), (count + 63) / 64 * 64,
                                   page_rows, page_count, args[11], args[12], request[0], row);
                set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            } else {
                for (int i = 0; i < count; ++i)
                    result.SetValue(i, physical_key(result.GetValue(i), request[0], args[12], row,
                                                    page_rows, pages, page_count, args[11]));
            }
        }
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    GlobalRow<Keep> destination(out);
    TSTORE(destination, result);
}

template <int Count, int Keep>
__tf__ __aicore__ inline void compact_ids(
    DensePairs::TileDType __in__ values, typename WordTile<Keep>::TileDType __out__ output)
{
    auto* pairs = (__ubuf__ int32_t*)__cce_get_tile_ptr(values);
    auto* ids = (__ubuf__ int32_t*)__cce_get_tile_ptr(output);
    __VEC_SCOPE__ {
        const MaskReg half = pset_b32(PAT_VL32);
        for (uint16_t column = 0; column < Count; column += 32) {
            RegTensor<int32_t> packed, id, score;
            vlds(packed, pairs, 2 * column, NORM);
            vdintlv(id, score, packed, packed);
            vsts(id, ids, column, NORM_B32, half);
        }
    }
}

template <int Keep, int Prefix>
__aicore__ inline void send_compact(const __gm__ Mesh& mesh, uint64_t local, int rows, int link)
{
    if (link >= mesh.ranks - 1) return;
    const int peer = link + (link >= mesh.rank);
    using Shape = TileShape2D<int32_t, DYNAMIC, 2 * Prefix>;
    using Stride = pto::Stride<1, 1, 1, 2 * Keep, 1>;
    using Data = GlobalTensor<int32_t, Shape, Stride>;
    using Buffer = Tile<TileType::Vec, int32_t, M, 2 * Prefix, BLayout::RowMajor, DYNAMIC, 2 * Prefix>;
    auto* row = pointer<int32_t>(mesh.inbox) + (mesh.phase * mesh.ranks + mesh.rank) * rows * 2 * Keep;
    Data src(pointer<int32_t>(local), Shape(rows, 2 * Prefix));
    Data dst(peer_address(row, mesh, peer), Shape(rows, 2 * Prefix));
    Buffer wire(rows);
    TASSIGN(wire, 0);
    pto::comm::TPUT(dst, src, wire);
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    GM<int32_t, 1, 1> ready(peer_address(flag_slot(mesh, mesh.phase, mesh.rank), mesh, peer));
    pto::comm::TNOTIFY(ready, mesh.epoch, pto::comm::NotifyOp::Set);
}

template <int Keep, int Prefix>
__aicore__ inline void merge_compact(__gm__ int64_t* args, const __gm__ Mesh& mesh, int row)
{
    constexpr int Count = MaxRanks * Prefix;
    constexpr int Bytes = DenseInputs * sizeof(int32_t);
    auto* local = phase2_data<int32_t>(args, 0);
    auto* request = phase2_data<int32_t>(args, 1);
    auto* pages = phase2_data<int32_t>(args, 2);
    auto* out = phase2_data<int32_t>(args, 3) + row * Keep;
    const int rows = args[6];
    WordTile<Keep> result, sort_keys;
    DensePairs pairs, a, b;
    DenseRow ids, keys;
    TASSIGN(pairs, 0);
    TASSIGN(ids, 2 * Bytes);
    TASSIGN(keys, 3 * Bytes);
    TASSIGN(a, 4 * Bytes);
    TASSIGN(b, 6 * Bytes);
    TASSIGN(result, 8 * Bytes);
    TASSIGN(sort_keys, 8 * Bytes + Keep * sizeof(int32_t));
    TEXPANDS(result, -1);
    if (row < request[1]) {
        auto* inbox = pointer<int32_t>(mesh.inbox) + mesh.phase * mesh.ranks * rows * 2 * Keep;
        WordTile<2 * Prefix> input;
        TASSIGN(input, mesh.rank * 2 * Prefix * sizeof(int32_t));
        GlobalRow<2 * Prefix> own(local + row * 2 * Keep);
        TLOAD(input, own);
        for (int peer = 0; peer < MaxRanks; ++peer) {
            if (peer == mesh.rank) continue;
            if (!wait_peer(mesh, mesh.phase, peer, row + (Keep == 512 ? 0 : 8))) return;
            TASSIGN(input, peer * 2 * Prefix * sizeof(int32_t));
            GlobalRow<2 * Prefix> src(inbox + (peer * rows + row) * 2 * Keep);
            TLOAD(input, src);
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        if constexpr (Count > Keep) {
            static_assert(Keep == DenseKeep);
            double_sort(pairs.data(), ids.data(), keys.data(), a.data(), b.data(), result.data(), Count);
            sort_selected<Keep>(result.data(), sort_keys.data(), a.data(), b.data(), Keep);
        } else {
            compact_ids<Count, Keep>(pairs.data(), result.data());
            sort_selected<Keep>(result.data(), sort_keys.data(), a.data(), b.data(), Count);
        }
        if (args[13] != 0) {
            const int page_rows = args[9], page_count = args[10];
            if ((page_rows == 64 || page_rows == 128) && page_count > 0 && page_count <= PageCapacity) {
                PageTile table(page_count);
                TASSIGN(table, 0);
                using PageShape = TileShape2D<int32_t, 1, DYNAMIC>;
                using PageStride = pto::Stride<1, 1, 1, DYNAMIC, 1>;
                GlobalTensor<int32_t, PageShape, PageStride> src(pages, PageShape(1, page_count),
                                                               PageStride(1, 1, 1, page_count, 1));
                TLOAD(table, src);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                map_selected<Keep>(result.data(), table.data(), Keep, page_rows, page_count,
                                   args[11], args[12], request[0], row);
            } else {
                set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                auto* selected = (__ubuf__ int32_t*)result.data();
                for (int i = 0; i < Keep && selected[i] >= 0; ++i)
                    selected[i] = physical_key(selected[i], request[0], args[12], row,
                                               page_rows, pages, page_count, args[11]);
                set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
            }
        }
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    GlobalRow<Keep> destination(out);
    TSTORE(destination, result);
}

template <int Keep>
__aicore__ inline void merge_peer_rows(__gm__ int64_t* args, const __gm__ Mesh& mesh, int row)
{
    bool ready = true;
    for (int peer = 0; peer < mesh.ranks; ++peer) {
        if (peer != mesh.rank && !wait_peer(mesh, mesh.phase, peer, row + (Keep == 512 ? 0 : 8)))
            ready = false;
    }
    if (!ready) return;
    auto* local = phase2_data<int32_t>(args, 0);
    auto* request = phase2_data<int32_t>(args, 1);
    auto* pages = phase2_data<int32_t>(args, 2);
    auto* out = phase2_data<int32_t>(args, 3);
    const int rows = args[6];
    auto* inbox = pointer<int32_t>(mesh.inbox) + mesh.phase * mesh.ranks * rows * 2 * Keep;
    ShardEpoch epoch{flag_slot(mesh, mesh.phase, 0), static_cast<int>(mesh.rank), static_cast<int>(mesh.epoch)};
    merge<Keep>(inbox, request, pages, out, rows, mesh.ranks, args[9], args[10], args[11],
                args[12], args[13], row, local, mesh.rank, epoch);
}
#endif



// The controller binds existing Tensor-ABI packets, so the caller can reuse
// the query, projection and packed KV buffers owned by the MK1 split.
__aicore__ inline void run_source_layer(const __gm__ SourceArgs& args)
{
    const auto start = get_sys_cnt();
    const int block = get_block_idx();
#if defined(__DAV_VEC__)
    if (role() == 2 && args.query != 0) source_query::mk_aux_source_query(pointer<int64_t>(args.query));
#endif
    if (args.reindex == 0) {
#if defined(__DAV_CUBE__)
        if (args.ratio == 2) source_pair::mk_aux_source_pair(pointer<int64_t>(args.pair));
        else source_projection::mk_aux_source_projection(pointer<int64_t>(args.latent_projection));
#endif
        join();
#if defined(__DAV_VEC__)
        if (role() == 1 && block < M) pool_row(args, block);
#endif
        join();
#if defined(__DAV_CUBE__)
        source_projection::mk_aux_source_projection(pointer<int64_t>(args.index_projection));
#endif
        join();
#if defined(__DAV_VEC__)
        if (role() == 1 && block < args.rows) index_row(args, block);
#endif
        join();
#if defined(__DAV_VEC__)
        if (role() == 1) source_pack::mk_aux_source_pack(pointer<int64_t>(args.publish));
#endif
    }
#if defined(__DAV_VEC__)
    if (role() == 1 && block < args.rows && args.reindex != 0) {
        auto* packet = pointer<int64_t>(args.plan);
        source_plan::mk_aux_source_plan(packet);
        if (pointer<int32_t>(args.request)[0] < 1153) certify_bitmap_plan(packet, block);
    }
#endif
    join();
#if defined(__DAV_VEC__)
    const bool reindex_mask = args.reindex != 0 && args.rows <= M && args.coarse_enabled == 0;
    const int blocks = reindex_mask ? compact_peer_blocks(args) : 0;
    const int anchor = reindex_mask ? pointer<int32_t>(args.request)[0] : -1;
    const bool fine_bits = blocks > 0 && anchor >= 0 && anchor < 1153 && fine_bitmap_eligible(args, anchor);
#endif
    if (block < args.rows && role() != 2) {
        auto* scan = pointer<int64_t>(args.scan);
#if defined(__DAV_VEC__)
        if (args.reindex != 0) {
            auto* fine_out = fine_bits ? bitmap_slot<512>(args.fine, args.fine.rank, args.rows, block) : nullptr;
            source_scan::run_coalesced(scan, fine_out);
        } else {
            source_scan::mk_aux_source_scan(scan);
        }
#else
        if (args.reindex != 0) source_scan::run_coalesced(scan);
        else source_scan::mk_aux_source_scan(scan);
#endif
    }
    join();

#if defined(__DAV_VEC__)
    if (args.fine.ranks == 1) {
        if (role() == 1 && block < args.rows) {
            source_merge::mk_aux_source_merge(pointer<int64_t>(args.merge_fine));
            if (args.coarse_enabled != 0) source_merge::mk_aux_source_merge(pointer<int64_t>(args.merge_coarse));
        }
    } else {
        const int peer_blocks = reindex_mask ? blocks : compact_peer_blocks(args);
        const int rows = args.rows;
        if (peer_blocks > 0 && rows <= M) {
            if (role() == 2) {
                if (block < MaxRanks) {
                    if (fine_bits) send_bitmap<512, FineBitmapWords>(args.fine, rows, block);
                    else
                    if (peer_blocks <= 8) send_compact<512, 64>(args.fine, args.local_top, rows, block);
                    else send_compact<512, 128>(args.fine, args.local_top, rows, block);
                } else if (args.coarse_enabled != 0) {
                    send_compact<2048, 16>(args.coarse, args.local_pool, rows, block - MaxRanks);
                }
            } else if (block < rows) {
                if (fine_bits) merge_bitmap<512, FineBitmapWords>(pointer<int64_t>(args.merge_fine), args.fine, block);
                else
                if (peer_blocks <= 8) merge_compact<512, 64>(pointer<int64_t>(args.merge_fine), args.fine, block);
                else merge_compact<512, 128>(pointer<int64_t>(args.merge_fine), args.fine, block);
            } else if (args.coarse_enabled != 0 && block >= M && block - M < rows) {
                merge_compact<2048, 16>(pointer<int64_t>(args.merge_coarse), args.coarse, block - M);
            }
        } else
        {
            if (role() == 2) {
                if (block < MaxRanks) {
                    send_index<8192>(args.fine, args.local_top, args.rows * 1024, block);
                } else if (args.coarse_enabled != 0) {
                    send_index<8192>(args.coarse, args.local_pool, args.rows * 4096, block - MaxRanks);
                }
            }
            if (role() == 1) {
                if (block < args.rows) {
                    merge_peer_rows<512>(pointer<int64_t>(args.merge_fine), args.fine, block);
                } else if (args.coarse_enabled != 0 && block >= M && block - M < args.rows) {
                    merge_peer_rows<2048>(pointer<int64_t>(args.merge_coarse), args.coarse, block - M);
                }
            }
        }
    }
#endif
    join();
    finish(args.receipt, args.fine.epoch, start);
}

}  // namespace dsv41::aux
