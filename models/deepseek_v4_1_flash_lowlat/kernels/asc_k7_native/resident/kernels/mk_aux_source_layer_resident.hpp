#include "mode_a_profile_clock.hpp"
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
namespace dsv41::aux::source_projection {
extern "C" __aicore__ void mk_aux_source_projection(__gm__ int64_t* args);
}
namespace dsv41::aux::source_pair {
#define kernel_entry mk_aux_source_pair
#include "compressor_pair.cpp"
#undef kernel_entry

template <int Columns, bool Transposed, bool PackedNz>
struct LatentStage {
    static constexpr int K = 1024;
    static constexpr int ActivationBytes = M * K * sizeof(bfloat16_t);
    static constexpr int SlotBytes = (M + Columns) * K * sizeof(bfloat16_t);
    static constexpr int Slots = Columns == 64 ? 3 : 4;
    static_assert(Slots * SlotBytes <= 512 * 1024);
    using Activation = MatNZ<bfloat16_t, M, K>;
    using Weight = std::conditional_t<Transposed,
        Tile<TileType::Mat, bfloat16_t, K, Columns, BLayout::RowMajor, K, Columns, SLayout::ColMajor>,
        MatNZ<bfloat16_t, K, Columns>>;
    Activation activation;
    Weight weight;

    __aicore__ inline void bind(int slot)
    {
        TASSIGN(activation, slot * SlotBytes);
        TASSIGN(weight, slot * SlotBytes + ActivationBytes);
    }

    __aicore__ inline void load(__gm__ bfloat16_t* input, __gm__ bfloat16_t* panel,
                                int k, int n, int step, int slot)
    {
        bind(slot);
        using X = ::dsv41::GM<bfloat16_t, M, K>;
        static_assert(!Transposed || !PackedNz);
        constexpr auto Storage = PackedNz ? Layout::NZ : Transposed ? Layout::DN : Layout::ND;
        using W = ::dsv41::GM<bfloat16_t, K, Columns, Storage>;
        const int offset = step * K;
        X x(input + offset, {M, K}, {M, k});
        W w(panel + (PackedNz ? offset * 16 : Transposed ? offset : offset * n), {K, Columns},
            {PackedNz || Transposed ? k : K, Transposed ? Columns : n});
        TLOAD(activation, x);
        TLOAD<TLoadL2Hint::NotAllocKeep>(weight, w);
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
    }
};

template <int Columns, bool Transposed, bool PackedNz = false>
__aicore__ inline void latent_panel(__gm__ bfloat16_t* activation, __gm__ bfloat16_t* weight,
                                   __gm__ float* result, int n, int col)
{
    using Stage = LatentStage<Columns, Transposed, PackedNz>;
    constexpr int K = 5120;
    constexpr int KStep = 256;
    constexpr int Stages = K / Stage::K;
    constexpr int Slots = Stage::Slots;
    constexpr int L0Activation = M * KStep * sizeof(bfloat16_t);
    constexpr int L0Weight = Columns * KStep * sizeof(bfloat16_t);
    auto* panel = weight + (PackedNz || Transposed ? col * K : col);
    Stage stage;
    Acc<Columns> output;
    TASSIGN(output, 0);
    for (int slot = 0; slot < Slots; ++slot)
        stage.load(activation, panel, K, n, slot, slot);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    for (int step = 0; step < Stages; ++step) {
        const int slot = step % Slots;
        const auto ready = static_cast<event_t>(slot);
        stage.bind(slot);
        wait_flag(PIPE_MTE2, PIPE_MTE1, ready);
#pragma unroll
        for (int inner = 0; inner < Stage::K / KStep; ++inner) {
            const int half = inner % 2;
            const auto event = static_cast<event_t>(half);
            TileLeft<bfloat16_t, M, KStep> a;
            TileRight<bfloat16_t, KStep, Columns> b;
            TASSIGN(a, half * L0Activation);
            TASSIGN(b, half * L0Weight);
            wait_flag(PIPE_M, PIPE_MTE1, event);
            TEXTRACT(a, stage.activation, 0, inner * KStep);
            TEXTRACT(b, stage.weight, inner * KStep, 0);
            set_flag(PIPE_MTE1, PIPE_M, event);
            wait_flag(PIPE_MTE1, PIPE_M, event);
            if (step == 0 && inner == 0) TMATMUL(output, a, b);
            else TMATMUL_ACC(output, output, a, b);
            set_flag(PIPE_M, PIPE_MTE1, event);
        }
        if (step + Slots < Stages) {
            set_flag(PIPE_MTE1, PIPE_MTE2, ready);
            wait_flag(PIPE_MTE1, PIPE_MTE2, ready);
            stage.load(activation, panel, K, n, step + Slots, slot);
        }
    }
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    store_acc<float, Columns>(output, result + col, n);
}

template <int Columns, bool Paired, bool PackedNz = false>
__aicore__ inline void latent_cover(__gm__ int64_t* args, int col, bool gate, int k, int n)
{
    auto* activation = data<bfloat16_t>(args, 0);
    auto* weight = data<bfloat16_t>(args, gate ? 2 : 1);
    auto* output = data<float>(args, Paired ? (gate ? 4 : 3) : 2);
    if constexpr (PackedNz) {
        latent_panel<Columns, false, true>(activation, weight, output, n, col);
    } else if (transposed_weight(args, 1, k, n)) {
        latent_panel<Columns, true>(activation, weight, output, n, col);
    } else {
        latent_panel<Columns, false>(activation, weight, output, n, col);
    }
}

template <bool Paired, bool SeparateScore = false, bool PackedNz = false>
__aicore__ inline void project_latent(__gm__ int64_t* args, int block)
{
    const int k = args[Paired ? 5 : 3];
    const int n = args[Paired ? 6 : 4];
    if (k != 5120 || n != 512) {
        if constexpr (PackedNz) trap();
        else if constexpr (Paired) mk_aux_source_pair(args);
        else source_projection::mk_aux_source_projection(args);
        return;
    }
    if constexpr (SeparateScore) {
        // The two high triplets own score projection. A wider latent panel
        // on each of two other Cubes covers the omitted column intervals.
        if (block >= 30) return;
        if constexpr (Paired) {
            const bool gate = block >= 15;
            const int panel = block % 15;
            if (panel == 0) latent_cover<64, true, PackedNz>(args, 0, gate, k, n);
            else latent_cover<32, true, PackedNz>(args, 32 * (panel + 1), gate, k, n);
        } else {
            if (block < 2) latent_cover<32, false, PackedNz>(args, 32 * block, false, k, n);
            else latent_cover<16, false, PackedNz>(args, 16 * (block + 2), false, k, n);
        }
    } else {
        constexpr int Columns = Paired ? 32 : 16;
        const bool gate = Paired && block >= 512 / Columns;
        const int col = (block % (512 / Columns)) * Columns;
        latent_cover<Columns, Paired, PackedNz>(args, col, gate, k, n);
    }
}
}
namespace dsv41::aux::source_projection {
#define kernel_entry mk_aux_source_projection
#include "bf16_proj_fast.cpp"
#undef kernel_entry

template <bool PackedNz = false>
__aicore__ inline void score_panel(__gm__ int64_t* args, int panel)
{
    auto* x = data<bfloat16_t>(args, 0);
    auto* weight = data<bfloat16_t>(args, 1);
    auto* out = data<float>(args, 2);
    const int k = args[3];
    const int n = args[4];
    const int col = panel * NTile;
    if (col >= n) return;
    if constexpr (PackedNz) {
        project_tile<false, false, true>(x, weight + col * k, out + col, nullptr, nullptr, k, n);
    } else if (transposed_weight(args, 1, k, n)) {
        project_tile<false, true>(x, weight + col * k, out + col, nullptr, nullptr, k, n);
    } else {
        project_tile<false, false>(x, weight + col, out + col, nullptr, nullptr, k, n);
    }
}

// Preload the single 16 KiB NZ weight panel for index_wk (K=512, N=128) into L1
// while V0 runs pool_row, then finish matmul + TSTORE with ZERO PIPE_ALL.
__aicore__ inline bool preload_score_panel_k512(__gm__ int64_t* args, int panel)
{
    const int k = args[3];
    const int n = args[4];
    const int col = panel * NTile;
    if (k != StageK<false> || col >= n) return false;
    auto* weight = data<bfloat16_t>(args, 1);
    Weight<false, false> w_tile;
    TASSIGN(w_tile, ActivationBytes<false>);
    using W = ::dsv41::GM<bfloat16_t, StageK<false>, NTile, Layout::NZ>;
    W gw(weight + col * k, {StageK<false>, NTile}, {k, n});
    TLOAD<TLoadL2Hint::NotAllocKeep>(w_tile, gw);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
    return true;
}

__aicore__ inline void finish_score_panel_k512(__gm__ int64_t* args, int panel)
{
    auto* x = data<bfloat16_t>(args, 0);
    auto* out = data<float>(args, 2);
    const int k = args[3];
    const int n = args[4];
    const int col = panel * NTile;
    Activation<false> activation;
    Weight<false, false> w_tile;
    TASSIGN(activation, 0);
    TASSIGN(w_tile, ActivationBytes<false>);
    using X = ::dsv41::GM<bfloat16_t, M, StageK<false>>;
    X gx(x, {M, StageK<false>}, {M, k});
    TLOAD(activation, gx);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    Acc<NTile> acc;
    TASSIGN(acc, 0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
#pragma unroll
    for (int inner = 0; inner < StageK<false> / KTileBF16; ++inner) {
        const auto ev = static_cast<event_t>(inner);
        TileLeft<bfloat16_t, M, KTileBF16> a;
        TileRight<bfloat16_t, KTileBF16, NTile> b;
        TASSIGN(a, inner * L0SlotBytesBF16);
        TASSIGN(b, inner * L0SlotBytesBF16);
        wait_flag(PIPE_M, PIPE_MTE1, ev);
        TEXTRACT(a, activation, 0, inner * KTileBF16);
        TEXTRACT(b, w_tile, inner * KTileBF16, 0);
        set_flag(PIPE_MTE1, PIPE_M, ev);
        wait_flag(PIPE_MTE1, PIPE_M, ev);
        if (inner == 0) TMATMUL(acc, a, b);
        else TMATMUL_ACC(acc, acc, a, b);
        set_flag(PIPE_M, PIPE_MTE1, ev);
    }
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    PtoSetWaitFlag<PIPE_MTE1, PIPE_MTE2>();
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    ::dsv41::GM<float, M, NTile> dst(out + col, {M, NTile}, {M, n});
    TSTORE(dst, acc);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
}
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
        TSTORE<dsv41::WtShareStoreHint>(target, bitmap);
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
        static_cast<int>(args[11]), static_cast<int>(args[12]), static_cast<int>(args[13]),
        ::dsv41::load_device_i32(request),
        static_cast<int>(args[14]), row, length, args[16] && ::dsv41::load_device_i32(plan + Pool) == 0,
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
    const int req_anchor = ::dsv41::load_device_i32(request);
    const int req_width = ::dsv41::load_device_i32(request + 1);
    if (row >= req_width || (mode == 1 && row % static_cast<int>(args[19]) != rank)) {
#ifdef __DAV_VEC__
        select_coalesced(args, row, 0, 0, 0, 1
                         , finest
        );
#endif
        return;
    }
    int length = (req_anchor + row + 1) / ratio;
    if (length < 0) length = 0;
    // Rotate the surplus tail across rank-local token rows.
    int begin = mode == 2 ? (rank + row) % static_cast<int>(args[19]) : 0;
    int stride = mode == 2 ? static_cast<int>(args[19]) : 1;
    int blocks = (length + Coarse - 1) / Coarse;
    if (args[16]) blocks = ::dsv41::load_device_i32(phase2_data<int32_t>(args, 6) + row * (Pool + 16) + Pool + 1);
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

__attribute__((noinline))
__aicore__ inline void pack_index_from_ub(__gm__ int64_t* publish, int row, int carrier_ub)
{
    const auto* request = phase2_data<int32_t>(publish, 4);
    const int anchor = ::dsv41::load_device_i32(request);
    const int width = ::dsv41::load_device_i32(request + 1);
    const int ratio = publish[8];
    if (row >= width || (ratio == 2 && ((anchor + row) & 1) == 0)) return;

    Tile<TileType::Vec, uint16_t, 1, 128> carrier;
    Tile<TileType::Vec, float, 1, 32> cos, sin;
    Tile<TileType::Vec, uint8_t, 1, 96, BLayout::RowMajor, 1, 68> packed;
    TASSIGN(carrier, carrier_ub);
    TASSIGN(cos, 256);
    TASSIGN(sin, 384);
    TASSIGN(packed, 512);
    GlobalRow<float, 32> c(phase2_data<float>(publish, 2) + row * 32);
    GlobalRow<float, 32> s(phase2_data<float>(publish, 3) + row * 32);
    TLOAD(cos, c);
    TLOAD(sin, s);
    PtoSetWaitFlag<PIPE_MTE2, PIPE_S>();
    encode_tree<128, 32, true>(carrier.data(), cos.data(), sin.data(), packed.data(), true, true);
    PtoSetWaitFlag<PIPE_S, PIPE_MTE3>();
    const int base = publish[9];
    GlobalRow<uint8_t, 68> output(phase2_data<uint8_t>(publish, 6) + (base + row) * 68);
    TSTORE(output, packed);
}
namespace prescan {
namespace {
constexpr int Chunk = 128;
constexpr int KVChunks = 4;
constexpr int PackedBytes = Chunk / 2;
constexpr int KVScaleBytes = Chunk / 16 * sizeof(uint16_t);
constexpr int IndexScaleBytes = Chunk / 32;
template <typename T, int C>
using GlobalRow = GlobalTensor<T, TileShape2D<T, 1, C>, BaseShape2D<T, 1, C>>;
using Carrier = Tile<TileType::Vec, uint16_t, 1, Chunk>;
using Angle = Tile<TileType::Vec, float, 1, 32>;
using Payload = Tile<TileType::Vec, uint8_t, 1, PackedBytes>;
using ScaleWords = Tile<TileType::Vec, uint32_t, 1, Chunk>;
using IndexRecord = Tile<TileType::Vec, uint8_t, 1, 96, BLayout::RowMajor, 1, PackedBytes + IndexScaleBytes>;

__aicore__ inline void round_bf16(RegTensor<uint32_t>& result, RegTensor<uint32_t> input, MaskReg active)
{
    RegTensor<uint32_t> parity, one, magnitude, limit;
    vshrs(parity, input, 16, active, MODE_ZEROING);
    vbr(one, 1u);
    vand(parity, parity, one, active, MODE_ZEROING);
    vadd(result, input, parity, active, MODE_ZEROING);
    vadds(result, result, 0x7fffu, active, MODE_ZEROING);
    vshrs(result, result, 16, active, MODE_ZEROING);
    vbr(limit, 0x7fffffffu);
    vand(magnitude, input, limit, active, MODE_ZEROING);
    MaskReg nan;
    vcmps_gt(nan, magnitude, 0x7f800000u, active);
    vshrs(parity, input, 16, nan, MODE_ZEROING);
    vbr(one, 0x40u);
    vor(parity, parity, one, nan, MODE_ZEROING);
    vsel(result, parity, result, nan);
}

template <int Group, bool E8, typename Packed, bool MatchScalarRoPE = false, bool PackScales = false>
__tf__ __aicore__ inline void encode_vector(
    Carrier::TileDType __in__ carrier, Angle::TileDType __in__ cosine, Angle::TileDType __in__ sine,
    typename Packed::TileDType __out__ packed, ScaleWords::TileDType __out__ scales, bool rotate, int tie)
{
    auto* src = (__ubuf__ uint16_t*)__cce_get_tile_ptr(carrier);
    auto* cp = (__ubuf__ float*)__cce_get_tile_ptr(cosine);
    auto* sp = (__ubuf__ float*)__cce_get_tile_ptr(sine);
    auto* dst = (__ubuf__ uint8_t*)__cce_get_tile_ptr(packed);
    auto* metadata = (__ubuf__ uint32_t*)__cce_get_tile_ptr(scales);
    __VEC_SCOPE__ {
        mem_bar(VST_VLD);
        MaskReg full = pset_b32(PAT_ALL), half = pset_b32(PAT_VL32);
        RegTensor<int32_t> lanes;
        RegTensor<float> one, six, low_scale;
        RegTensor<uint32_t> sign_mask, abs_mask;
        vci(lanes, 0, INC_ORDER);
        vbr(one, 1.0f);
        vbr(six, 6.0f);
        vbr(low_scale, 0.001953125f);
        vbr(sign_mask, 8u);
        vbr(abs_mask, 0x7fffffffu);
        for (uint16_t segment = 0; segment < 2; ++segment) {
            RegTensor<uint16_t> raw;
            RegTensor<float> values;
            vlds(raw, src, segment * 64, UNPK_B16);
            vshls((RegTensor<uint32_t>&)values, (RegTensor<uint32_t>&)raw, 16, full, MODE_ZEROING);
            if (segment == 1 && rotate) {
                RegTensor<float> c, s, even, odd, a, b, real, imag, unused;
                vlds(c, cp, 0, NORM);
                vlds(s, sp, 0, NORM);
                vdintlv(even, odd, values, values);
                if constexpr (MatchScalarRoPE) {
                    // Slot 078 rounds the sine product in MUL, then fuses
                    // the cosine product and the add in scalar MADD.
                    RegTensor<uint32_t> sign, negative;
                    vbr(sign, 0x80000000u);
                    vxor(negative, (RegTensor<uint32_t>&)odd, sign, half, MODE_ZEROING);
                    vmul(real, (RegTensor<float>&)negative, s, half, MODE_ZEROING);
                    vmula(real, even, c, half, MODE_ZEROING);
                    vmul(imag, even, s, half, MODE_ZEROING);
                    vmula(imag, odd, c, half, MODE_ZEROING);
                } else {
                    vmul(a, even, c, half, MODE_ZEROING);
                    vmul(b, odd, s, half, MODE_ZEROING);
                    vsub(real, a, b, half);
                    vmul(a, odd, c, half, MODE_ZEROING);
                    vmul(b, even, s, half, MODE_ZEROING);
                    vadd(imag, a, b, half, MODE_ZEROING);
                }
                vintlv(values, unused, real, imag);
                RegTensor<uint32_t> bf;
                round_bf16(bf, (RegTensor<uint32_t>&)values, full);
                vshls((RegTensor<uint32_t>&)values, bf, 16, full, MODE_ZEROING);
            }
            RegTensor<float> magnitude, maxima;
            RegTensor<uint32_t> bits;
            vand(bits, (RegTensor<uint32_t>&)values, abs_mask, full, MODE_ZEROING);
            MaskReg numeric;
            vcmps_le(numeric, bits, 0x7f800000u, full);
            MaskReg nan;
            pnot(nan, numeric, full);
            vdup(bits, 0u, nan, MODE_MERGING);
            magnitude = (RegTensor<float>&)bits;
            vbr(maxima, 0.0f);
            for (uint16_t group = 0; group < 64 / Group; ++group) {
                MaskReg past, before, group_mask;
                vcmps_ge(past, lanes, int(group * Group), full);
                vcmps_lt(before, lanes, int((group + 1) * Group), full);
                pand(group_mask, past, before, full);
                RegTensor<float> peak;
                vcmax(peak, magnitude, group_mask);
                vdup(peak, peak, full, POS_LOWEST, MODE_ZEROING);
                vsel(maxima, peak, maxima, group_mask);
            }
            RegTensor<float> scale, inverse, normalized;
            if constexpr (!E8) {
                pto::DivDiffCompensationFloatImpl<float, RegTensor<float>>(scale, maxima, six, full);
            }
            RegTensor<uint32_t> codes;
            if constexpr (E8) {
                RegTensor<uint32_t> mantissa, mask;
                vbr(mask, 0x7fffffu);
                vand(mantissa, (RegTensor<uint32_t>&)maxima, mask, full, MODE_ZEROING);
                vshrs(codes, (RegTensor<uint32_t>&)maxima, 23, full, MODE_ZEROING);
                vmaxs(codes, codes, 2u, full, MODE_ZEROING);
                vadds(codes, codes, 0xfffffffeu, full, MODE_ZEROING);
                MaskReg rounded_up;
                vcmps_gt(rounded_up, mantissa, 0x400000u, full);
                vadds(codes, codes, 1u, rounded_up, MODE_MERGING);
                vmaxs(codes, codes, 1u, full, MODE_ZEROING);
                vmins(codes, codes, 254u, full, MODE_ZEROING);
                MaskReg infinite;
                vcmps_eq(infinite, (RegTensor<uint32_t>&)maxima, 0x7f800000u, full);
                vdup(codes, 254u, infinite, MODE_MERGING);
                vshls((RegTensor<uint32_t>&)scale, codes, 23, full, MODE_ZEROING);
            } else {
                vmax(scale, scale, low_scale, full, MODE_ZEROING);
                round_bf16(codes, (RegTensor<uint32_t>&)scale, full);
                vshls((RegTensor<uint32_t>&)scale, codes, 16, full, MODE_ZEROING);
            }
            if constexpr (E8) {
                vdiv(inverse, one, scale, full, MODE_ZEROING);
            } else {
                pto::DivDiffCompensationFloatImpl<float, RegTensor<float>>(inverse, one, scale, full);
            }
            vmul(normalized, values, inverse, full, MODE_ZEROING);
            RegTensor<uint32_t> mag, level, flags;
            vand(mag, (RegTensor<uint32_t>&)normalized, abs_mask, full, MODE_ZEROING);
            const uint32_t boundaries[7] = {0x3e800000, 0x3f400000, 0x3fa00000, 0x3fe00000,
                                             0x40200000, 0x40600000, 0x40a00000};
            MaskReg finite_or_inf;
            vcmps_le(finite_or_inf, mag, 0x7f800000u, full);
            vbr(level, 0u);
#pragma unroll
            for (uint16_t boundary = 0; boundary < 7; ++boundary) {
                const uint32_t limit = boundaries[boundary] + (tie == 0 || (tie == 1 && (boundary % 2 == 0)));
                MaskReg qualifies;
                vcmps_ge(qualifies, mag, limit, finite_or_inf);
                vdup(level, static_cast<uint32_t>(boundary + 1), qualifies, MODE_MERGING);
            }
            vshrs(flags, (RegTensor<uint32_t>&)normalized, 28, full, MODE_ZEROING);
            vand(flags, flags, sign_mask, full, MODE_ZEROING);
            vor(level, level, flags, full, MODE_ZEROING);
            RegTensor<uint32_t> even, odd, bytes;
            vdintlv(even, odd, level, level);
            vshls(odd, odd, 4, half, MODE_ZEROING);
            vor(bytes, even, odd, half, MODE_ZEROING);
            vsts(bytes, (__ubuf__ uint32_t*)(dst + segment * 32), 0, PK4_B32, half);

            vsts(codes, metadata, segment * 64, NORM_B32, full);
        }
        if constexpr (PackScales) {
            mem_bar(VST_VLD);
            if constexpr (E8) {
                const MaskReg q4 = pset_b32(PAT_VL4);
                RegTensor<uint32_t> gidx, sc;
                vci((RegTensor<int32_t>&)gidx, 0, INC_ORDER);
                vshls(gidx, gidx, 5, q4, MODE_ZEROING);
                vgather2(sc, metadata, gidx, q4);
                vsts(sc, (__ubuf__ uint32_t*)(dst + PackedBytes), 0, PK4_B32, q4);
            } else {
                const MaskReg q8 = pset_b32(PAT_VL8);
                RegTensor<uint32_t> gidx, sc;
                vci((RegTensor<int32_t>&)gidx, 0, INC_ORDER);
                vshls(gidx, gidx, 4, q8, MODE_ZEROING);
                vgather2(sc, metadata, gidx, q8);
                vsts((RegTensor<uint16_t>&)sc, (__ubuf__ uint16_t*)metadata, 0, PK_B32, q8);
            }
        }
    }
}

__aicore__ inline void load_angles(__gm__ int64_t* args, int row, Angle& cc, Angle& ss)
{
    GlobalRow<float, 32> cos(phase2_data<float>(args, 2) + row * 32);
    GlobalRow<float, 32> sin(phase2_data<float>(args, 3) + row * 32);
    TLOAD(cc, cos);
    TLOAD(ss, sin);
}

template <bool MatchScalarRoPE = false, bool AnglesPreloaded = false>
__aicore__ inline void pack_index_row(__gm__ int64_t* args, int row, int carrier_ub = 0,
                                      int cos_ub = 256, int sin_ub = 384)
{
    Carrier carrier;
    Angle cc, ss;
    IndexRecord record;
    ScaleWords scale_words;
    TASSIGN(carrier, carrier_ub);
    TASSIGN(cc, cos_ub);
    TASSIGN(ss, sin_ub);
    TASSIGN(record, 512);
    TASSIGN(scale_words, 640);
    if (!carrier_ub) {
        GlobalRow<uint16_t, Chunk> src(phase2_data<uint16_t>(args, 1) + row * Chunk);
        TLOAD(carrier, src);
    }
    if constexpr (!AnglesPreloaded) {
        load_angles(args, row, cc, ss);
    }
    if (!carrier_ub || !AnglesPreloaded) {
        PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
    }
    encode_vector<32, true, IndexRecord, MatchScalarRoPE, true>(
        carrier.data(), cc.data(), ss.data(), record.data(), scale_words.data(), true, 1);
    PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
    const int dst_row = static_cast<int>(args[9]) + row;
    GlobalRow<uint8_t, PackedBytes + IndexScaleBytes> dst(phase2_data<uint8_t>(args, 6) + dst_row * 68);
    TSTORE(dst, record);
}

template <bool AnglesPreloaded = false>
__aicore__ __attribute__((noinline)) inline void pack_index_vector_from_ub(
    __gm__ int64_t* publish, int row, int carrier_ub, int cos_ub = 256, int sin_ub = 384)
{
    const auto* request = phase2_data<int32_t>(publish, 4);
    const int anchor = ::dsv41::load_device_i32(request);
    const int width = ::dsv41::load_device_i32(request + 1);
    const int ratio = publish[8];
    if (row >= width || (ratio == 2 && ((anchor + row) & 1) == 0)) return;
    pack_index_row<true, AnglesPreloaded>(publish, row, carrier_ub, cos_ub, sin_ub);
}

__aicore__ __attribute__((noinline)) inline void pack_kv_vector_chunk(
    __gm__ int64_t* publish, int block)
{
    const auto* request = phase2_data<int32_t>(publish, 4);
    const int anchor = ::dsv41::load_device_i32(request);
    const int width = ::dsv41::load_device_i32(request + 1);
    const int ratio = publish[8];
    const int active = width < publish[7] ? width : publish[7];
    const int first = ratio == 2 && (anchor & 1) == 0 ? 1 : 0;
    const int row = first + ratio * (block / KVChunks);
    if (row >= active) return;
    const int chunk = block % KVChunks;
    const bool rotate = chunk == KVChunks - 1;

    Carrier carrier;
    Angle cc, ss;
    Payload bytes;
    ScaleWords codes;
    Tile<TileType::Vec, uint8_t, 1, 32, BLayout::RowMajor, 1, KVScaleBytes> scales;
    TASSIGN(carrier, 0);
    TASSIGN(cc, 256);
    TASSIGN(ss, 384);
    TASSIGN(bytes, 512);
    TASSIGN(codes, 640);
    TASSIGN(scales, 640);
    GlobalRow<uint16_t, Chunk> src(phase2_data<uint16_t>(publish, 0) + (row * KVChunks + chunk) * Chunk);
    TLOAD(carrier, src);
    if (rotate) load_angles(publish, row, cc, ss);
    PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
    encode_vector<16, false, Payload, true, true>(
        carrier.data(), cc.data(), ss.data(), bytes.data(), codes.data(), rotate, ratio == 1);
    PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
    auto* record = phase2_data<uint8_t>(publish, 5) + (publish[9] + row) * 320;
    GlobalRow<uint8_t, PackedBytes> payload(record + chunk * PackedBytes);
    GlobalRow<uint8_t, KVScaleBytes> scale_out(record + KVChunks * PackedBytes + chunk * KVScaleBytes);
    TSTORE(payload, bytes);
    TSTORE(scale_out, scales);
}

__aicore__ inline void pack_kv_row(__gm__ int64_t* args, int row)
{
    constexpr int Width = KVChunks * Chunk;
    constexpr int InputBytes = Width * sizeof(uint16_t);
    constexpr int RecordBytes = (PackedBytes + KVScaleBytes) * KVChunks;
    constexpr int RecordUb = InputBytes + 2 * 32 * sizeof(float);
    constexpr int CodesUb = RecordUb + RecordBytes;
    Tile<TileType::Vec, uint16_t, 1, Width> input;
    Tile<TileType::Vec, uint8_t, 1, RecordBytes> record;
    Angle cc, ss;
    TASSIGN(input, 0);
    TASSIGN(cc, InputBytes);
    TASSIGN(ss, InputBytes + 32 * sizeof(float));
    TASSIGN(record, RecordUb);
    GlobalRow<uint16_t, Width> src(phase2_data<uint16_t>(args, 0) + row * Width);
    TLOAD(input, src);
    load_angles(args, row, cc, ss);
    PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
    const int tie = args[8] == 1;
    for (int chunk = 0; chunk < KVChunks; ++chunk) {
        Carrier carrier;
        Payload payload;
        ScaleWords scale_words;
        TASSIGN(carrier, chunk * Chunk * sizeof(uint16_t));
        TASSIGN(payload, RecordUb + chunk * PackedBytes);
        TASSIGN(scale_words, CodesUb + chunk * Chunk * sizeof(uint32_t));
        encode_vector<16, false, Payload>(carrier.data(), cc.data(), ss.data(), payload.data(),
                                          scale_words.data(), chunk == KVChunks - 1, tie);
    }
    PtoSetWaitFlag<PIPE_V, PIPE_S>();
    for (int chunk = 0; chunk < KVChunks; ++chunk) {
        ScaleWords scale_words;
        TASSIGN(scale_words, CodesUb + chunk * Chunk * sizeof(uint32_t));
        for (int group = 0; group < Chunk / 16; ++group) {
            const uint32_t bits = scale_words.GetValue(group * 16);
            const int offset = KVChunks * PackedBytes + chunk * KVScaleBytes + 2 * group;
            record.SetValue(offset, bits & 255u);
            record.SetValue(offset + 1, bits >> 8);
        }
    }
    PtoSetWaitFlag<PIPE_S, PIPE_MTE3>();
    const int dst_row = static_cast<int>(args[9]) + row;
    GlobalRow<uint8_t, RecordBytes> dst(phase2_data<uint8_t>(args, 5) + dst_row * RecordBytes);
    TSTORE(dst, record);
    pipe_barrier(PIPE_MTE3);
}

}  // namespace
}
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
constexpr int NormalisedUb = 12288;

template <int Width>
__tf__ __aicore__ inline void normalise_vf(
    typename Tile<TileType::Vec, float, 1, Width>::TileDType __in__ f_arg,
    typename Tile<TileType::Vec, bfloat16_t, 1, Width>::TileDType __in__ w_arg,
    typename Tile<TileType::Vec, bfloat16_t, 1, Width>::TileDType __out__ out_arg)
{
    static_assert(Width == 512 || Width == 128);
    constexpr int Vecs = Width / 64;
    auto* f = (__ubuf__ float*)__cce_get_tile_ptr(f_arg);
    auto* w = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(w_arg);
    auto* out = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(out_arg);
    __VEC_SCOPE__ {
        const MaskReg all = pset_b32(PAT_ALL);
        const MaskReg one = pset_b32(PAT_VL1);
        RegTensor<float> vals[Vecs];
        RegTensor<float> acc, sq, inv, unity;
        vbr(acc, 0.0f);
#pragma unroll
        for (int k = 0; k < Vecs; ++k) {
            RegTensor<bfloat16_t> bf;
            vlds(vals[k], f, k * 64, NORM);
            vcvt(bf, vals[k], all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(vals[k], bf, all, PART_EVEN);
            vmul(sq, vals[k], vals[k], all, MODE_ZEROING);
            vadd(acc, acc, sq, all, MODE_ZEROING);
        }
        vcadd(acc, acc, all, MODE_ZEROING);
        vmuls(acc, acc, 1.0f / static_cast<float>(Width), one, MODE_ZEROING);
        vadds(acc, acc, 1.0e-20f, one, MODE_ZEROING);
        vsqrt(acc, acc, one, MODE_ZEROING);
        vbr(unity, 1.0f);
        vdiv(inv, unity, acc, one, MODE_ZEROING);
        vdup(inv, inv, all, POS_LOWEST, MODE_ZEROING);
#pragma unroll
        for (int k = 0; k < Vecs; ++k) {
            RegTensor<bfloat16_t> gw, obf;
            RegTensor<float> g, y;
            vlds(gw, w, k * 64, UNPK_B16);
            vcvt(g, gw, all, PART_EVEN);
            vmul(y, vals[k], inv, all, MODE_ZEROING);
            vmul(y, y, g, all, MODE_ZEROING);
            vcvt(obf, y, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(obf, out, k * 64, PK_B32, all);
        }
    }
}

template <int Width, bool Store = true>
__aicore__ inline void normalise(__gm__ bfloat16_t* gain, __gm__ bfloat16_t* output)
{
    Tile<TileType::Vec, float, 1, Width> f;
    Tile<TileType::Vec, bfloat16_t, 1, Width> bf, weight;
    TASSIGN(f, 0);
    TASSIGN(bf, NormalisedUb);
    TASSIGN(weight, 14336);
    GM<bfloat16_t, 1, Width> from_gain(gain);
    TLOAD(weight, from_gain);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    normalise_vf<Width>(f.data(), weight.data(), bf.data());
    if constexpr (Store) {
        GM<bfloat16_t, 1, Width> dst(output);
        PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
        TSTORE(dst, bf);
    }
}

// Fused softmax-gated pair pooling + RMSNorm + BF16 cast in a single VF without
// mutating current/score UB buffers (eliminating MTE3->V stall and 11 UB passes).
template <int Width>
__tf__ __aicore__ inline void pool_and_normalise_vf(
    typename Tile<TileType::Vec, float, 1, Width>::TileDType __in__ cur_arg,
    typename Tile<TileType::Vec, float, 1, Width>::TileDType __in__ prev_arg,
    typename Tile<TileType::Vec, float, 1, Width>::TileDType __in__ sc_arg,
    typename Tile<TileType::Vec, float, 1, Width>::TileDType __in__ psc_arg,
    typename Tile<TileType::Vec, bfloat16_t, 1, Width>::TileDType __in__ w_arg,
    typename Tile<TileType::Vec, bfloat16_t, 1, Width>::TileDType __out__ out_arg)
{
    static_assert(Width == 512);
    constexpr int Vecs = Width / 64;
    auto* cur = (__ubuf__ float*)__cce_get_tile_ptr(cur_arg);
    auto* prev = (__ubuf__ float*)__cce_get_tile_ptr(prev_arg);
    auto* sc = (__ubuf__ float*)__cce_get_tile_ptr(sc_arg);
    auto* psc = (__ubuf__ float*)__cce_get_tile_ptr(psc_arg);
    auto* w = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(w_arg);
    auto* out = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(out_arg);
    __VEC_SCOPE__ {
        const MaskReg all = pset_b32(PAT_ALL);
        const MaskReg one = pset_b32(PAT_VL1);
        RegTensor<float> vals[Vecs];
        RegTensor<float> acc, sq, inv, unity;
        vbr(acc, 0.0f);
#pragma unroll
        for (int k = 0; k < Vecs; ++k) {
            RegTensor<float> c, p, s, ps, hi, es, eps, den, wc, wp;
            RegTensor<bfloat16_t> bf;
            vlds(c, cur, k * 64, NORM);
            vlds(p, prev, k * 64, NORM);
            vlds(s, sc, k * 64, NORM);
            vlds(ps, psc, k * 64, NORM);
            vmax(hi, ps, s, all, MODE_ZEROING);
            vsub(eps, ps, hi, all, MODE_ZEROING);
            vsub(es, s, hi, all, MODE_ZEROING);
            vexp(eps, eps, all, MODE_ZEROING);
            vexp(es, es, all, MODE_ZEROING);
            vadd(den, eps, es, all, MODE_ZEROING);
            vdiv(wp, eps, den, all, MODE_ZEROING);
            vdiv(wc, es, den, all, MODE_ZEROING);
            vmul(p, p, wp, all, MODE_ZEROING);
            vmul(c, c, wc, all, MODE_ZEROING);
            vadd(vals[k], p, c, all, MODE_ZEROING);
            vcvt(bf, vals[k], all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(vals[k], bf, all, PART_EVEN);
            vmul(sq, vals[k], vals[k], all, MODE_ZEROING);
            vadd(acc, acc, sq, all, MODE_ZEROING);
        }
        vcadd(acc, acc, all, MODE_ZEROING);
        vmuls(acc, acc, 1.0f / static_cast<float>(Width), one, MODE_ZEROING);
        vadds(acc, acc, 1.0e-20f, one, MODE_ZEROING);
        vsqrt(acc, acc, one, MODE_ZEROING);
        vbr(unity, 1.0f);
        vdiv(inv, unity, acc, one, MODE_ZEROING);
        vdup(inv, inv, all, POS_LOWEST, MODE_ZEROING);
#pragma unroll
        for (int k = 0; k < Vecs; ++k) {
            RegTensor<bfloat16_t> gw, obf;
            RegTensor<float> g, y;
            vlds(gw, w, k * 64, UNPK_B16);
            vcvt(g, gw, all, PART_EVEN);
            vmul(y, vals[k], inv, all, MODE_ZEROING);
            vmul(y, y, g, all, MODE_ZEROING);
            vcvt(obf, y, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(obf, out, k * 64, PK_B32, all);
        }
    }
}

__aicore__ inline void pool_row(const __gm__ SourceArgs& args, int row)
{
    constexpr int Width = 512;
    constexpr int StateRing = 8;
    auto* request = pointer<int32_t>(args.request);
    dcci(request, SINGLE_CACHE_LINE);
    using Line = Tile<TileType::Vec, float, 1, Width>;
    using BfLine = Tile<TileType::Vec, bfloat16_t, 1, Width>;
    BfLine bf, weight;
    TASSIGN(bf, NormalisedUb);
    TASSIGN(weight, 14336);
    GM<bfloat16_t, 1, Width> dst(pointer<bfloat16_t>(args.latent) + row * Width);
    if (row >= args.rows || row >= request[1]) {
        // Padded rows are identically zero; skip gamma HBM load and RMSNorm compute.
        TEXPANDS(bf, static_cast<bfloat16_t>(0.0f));
        PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
        TSTORE(dst, bf);
        return;
    }
    Line current, previous, score, previous_score;
    TASSIGN(current, 0);
    TASSIGN(previous, 2048);
    TASSIGN(score, 4096);
    TASSIGN(previous_score, 6144);
    auto* values = pointer<float>(args.projected) + row * Width;
    auto* gates = pointer<float>(args.gates) + row * Width;
    GM<float, 1, Width> cur(values), cur_gate(gates);
    GM<bfloat16_t, 1, Width> from_gain(pointer<bfloat16_t>(args.gamma));
    TLOAD(current, cur);
    TLOAD(weight, from_gain);
    if (args.ratio == 2) {
        TLOAD(score, cur_gate);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        const bool odd = (request[0] + row) % 2 == 1;
        if (odd) {
            auto* state = pointer<float>(args.ring) + ((request[0] - 1) % StateRing) * 2 * Width;
            GM<float, 1, Width> old(row == 0 ? state : values - Width);
            GM<float, 1, Width> old_gate(row == 0 ? state + Width : gates - Width);
            TLOAD(previous, old);
            TLOAD(previous_score, old_gate);
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        auto* provisional = pointer<float>(args.provisional) + row * 2 * Width;
        GM<float, 1, Width> kv(provisional), gate(provisional + Width);
        TSTORE(kv, current);
        TSTORE(gate, score);
        // Neither VF mutates current/score in UB, so pool+normalise overlaps TSTORE.
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        if (odd)
            pool_and_normalise_vf<Width>(current.data(), previous.data(), score.data(),
                                         previous_score.data(), weight.data(), bf.data());
        else
            normalise_vf<Width>(current.data(), weight.data(), bf.data());
    } else {
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        normalise_vf<Width>(current.data(), weight.data(), bf.data());
    }
    PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
    TSTORE(dst, bf);
}

template <bool Store = true, bool GainPreloaded = false>
__aicore__ inline void index_row(const __gm__ SourceArgs& args, int row)
{
    constexpr int Width = 128;
    Tile<TileType::Vec, float, 1, Width> projected;
    TASSIGN(projected, 0);
    GM<float, 1, Width> src(pointer<float>(args.projected_index) + row * Width);
    TLOAD(projected, src);
    if constexpr (GainPreloaded) {
        Tile<TileType::Vec, bfloat16_t, 1, Width> bf, weight;
        TASSIGN(bf, NormalisedUb);
        TASSIGN(weight, 14336);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        normalise_vf<Width>(projected.data(), weight.data(), bf.data());
        if constexpr (Store) {
            GM<bfloat16_t, 1, Width> dst(pointer<bfloat16_t>(args.index) + row * Width);
            PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
            TSTORE(dst, bf);
        }
    } else {
        normalise<Width, Store>(pointer<bfloat16_t>(args.index_gamma), pointer<bfloat16_t>(args.index) + row * Width);
    }
}

#endif

#if defined(__DAV_VEC__)
__aicore__ inline void publish_source_rows(const __gm__ SourceArgs& args, int block)
{
    auto* publish = pointer<int64_t>(args.publish);
    const auto* request = phase2_data<int32_t>(publish, 4);
    const int req_anchor = ::dsv41::load_device_i32(request);
    const int req_width = ::dsv41::load_device_i32(request + 1);
    const int active = req_width < args.rows ? req_width : args.rows;
    const int ratio = args.ratio;
    const int first = ratio == 2 && (req_anchor & 1) == 0 ? 1 : 0;
    if (role() == 1) {
        if (block < active && block >= first && (block - first) % ratio == 0)
            source_pack::prescan::pack_index_row(publish, block);
    } else {
        const int row = first + ratio * block;
        if (row < active) source_pack::prescan::pack_kv_row(publish, row);
    }
}

template <int MaxWords>
__aicore__ inline void send_index(const __gm__ Mesh& mesh, uint64_t local, int words, int link)
{
    static_assert(MaxWords == AuxPayloadWords);
    if (link >= mesh.ranks - 1) return;
    const int peer = link + (link >= mesh.rank);
    auto* own = pointer<uint32_t>(mesh.inbox) + (mesh.phase * mesh.ranks + mesh.rank) * words;
    auto* flag = peer_address(flag_slot(mesh, mesh.phase, mesh.rank), mesh, peer);
    send_aux_rows(peer_address(own, mesh, peer), pointer<uint32_t>(local), flag, mesh.epoch, 1, words, words, words);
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
__aicore__ inline void send_bitmap(const __gm__ Mesh& mesh, int rows, int link)
{
    if (link >= mesh.ranks - 1) return;
    const int peer = link + (link >= mesh.rank);
    auto* own = bitmap_slot<Keep>(mesh, mesh.rank, rows);
    auto* flag = peer_address(flag_slot(mesh, mesh.phase, mesh.rank), mesh, peer);
    send_aux_rows(peer_address(own, mesh, peer), own, flag, mesh.epoch, rows, Words, 2 * Keep, 2 * Keep);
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

// The first C1A request has no committed historical keys. Preserve the
// provisional IDs reported by the merge and publish each at most once.
__aicore__ inline void canonicalize_first_c1a_row(
    WordTile<512>& selected, __gm__ int64_t* args, int anchor, int row)
{
    if (anchor != 0 || args[12] != 1 || args[13] == 0 || row < 0 || row >= 32) return;
    PtoSetWaitFlag<PIPE_V, PIPE_S>();
    const int history = args[11];
    uint32_t present = 0;
    bool canonical = true;
    int count = 0;
    for (int i = 0; i < 512; ++i) {
        const int id = selected.GetValue(i);
        if (id < 0) continue;
        const int provisional = id - history;
        if (provisional < 0 || provisional > row) {
            canonical = false;
            continue;
        }
        const uint32_t bit = 1u << provisional;
        canonical &= (present & bit) == 0 && i == count;
        present |= bit;
        ++count;
    }
    if (canonical) return;
    count = 0;
    while (present) {
        const int provisional = __builtin_ctz(present);
        selected.SetValue(count++, history + provisional);
        present &= present - 1;
    }
    for (int i = count; i < 512; ++i) selected.SetValue(i, -1);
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
    const int req_anchor = ::dsv41::load_device_i32(request);
    const int req_width = ::dsv41::load_device_i32(request + 1);
    if (row < req_width) {
        BitmapInput<Words> gathered;
        TASSIGN(gathered, 0);
        using Mask = Tile<TileType::Vec, uint32_t, 1, Words>;
        using GmMask = GlobalTensor<uint32_t, TileShape2D<uint32_t, 1, Words>, BaseShape2D<uint32_t, 1, Words>>;
        for (int peer = 0; peer < MaxRanks; ++peer) {
            if (peer != mesh.rank && !wait_aux_peer(mesh, mesh.phase, peer, row + (Keep == 512 ? 0 : 8))) return;
            Mask part;
            TASSIGN(part, peer * Words * sizeof(uint32_t));
            GmMask source(bitmap_slot<Keep>(mesh, peer, rows, row));
            TLOAD<TLoadL2Hint::NotAllocKeep>(part, source);
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        union_bitmaps<Words>(gathered.data());
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        Bitmap<Words> bits;
        TASSIGN(bits, 0);
        auto* pages = phase2_data<int32_t>(args, 2);
        const int page_rows = args[9], page_count = args[10], history = args[11], ratio = args[12];
        const int anchor = req_anchor;
        int count = 0;
        for (int word = 0; word < Words && count < Keep; ++word) {
            uint32_t remaining = bits.GetValue(word);
            while (remaining && count < Keep) {
                const int logical = 32 * word + __builtin_ctz(remaining);
                remaining &= remaining - 1;
                const int id = args[13] ? physical_key(logical, anchor, ratio, row,
                                                      page_rows, pages, page_count, history) : logical;
                if (id >= 0) result.SetValue(count++, id);
            }
        }
    }
    if constexpr (Keep == 512) canonicalize_first_c1a_row(result, args, req_anchor, row);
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
    auto* own = pointer<uint32_t>(mesh.inbox) + (mesh.phase * mesh.ranks + mesh.rank) * rows * 2 * Keep;
    auto* flag = peer_address(flag_slot(mesh, mesh.phase, mesh.rank), mesh, peer);
    send_aux_rows(peer_address(own, mesh, peer), pointer<uint32_t>(local), flag, mesh.epoch,
                  rows, 2 * Prefix, 2 * Keep, 2 * Keep);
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
    const int req_anchor = ::dsv41::load_device_i32(request);
    const int req_width = ::dsv41::load_device_i32(request + 1);
    if (row < req_width) {
        auto* inbox = pointer<int32_t>(mesh.inbox) + mesh.phase * mesh.ranks * rows * 2 * Keep;
        WordTile<2 * Prefix> input;
        TASSIGN(input, mesh.rank * 2 * Prefix * sizeof(int32_t));
        GlobalRow<2 * Prefix> own(local + row * 2 * Keep);
        TLOAD(input, own);
        for (int peer = 0; peer < MaxRanks; ++peer) {
            if (peer == mesh.rank) continue;
            if (!wait_aux_peer(mesh, mesh.phase, peer, row + (Keep == 512 ? 0 : 8))) return;
            TASSIGN(input, peer * 2 * Prefix * sizeof(int32_t));
            GlobalRow<2 * Prefix> src(inbox + (peer * rows + row) * 2 * Keep);
            TLOAD<TLoadL2Hint::NotAllocKeep>(input, src);
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        if constexpr (Count > Keep) {
            static_assert(Keep == DenseKeep);
            double_sort(pairs.data(), ids.data(), keys.data(), a.data(), b.data(), result.data(), Count);
            PtoSetWaitFlag<PIPE_V, PIPE_S>();
            sort_selected<Keep>(result.data(), sort_keys.data(), a.data(), b.data(), Keep);
        } else {
            compact_ids<Count, Keep>(pairs.data(), result.data());
            PtoSetWaitFlag<PIPE_V, PIPE_S>();
            sort_selected<Keep>(result.data(), sort_keys.data(), a.data(), b.data(), Count);
        }
        if (args[13] != 0) {
            const int page_rows = args[9], page_count = args[10];
            if ((page_rows == 64 || page_rows == 128) && page_count > 0 && page_count <= PageCapacity) {
                PtoSetWaitFlag<PIPE_V, PIPE_S>();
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
                                   args[11], args[12], req_anchor, row);
            } else {
                set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                auto* selected = (__ubuf__ int32_t*)result.data();
                for (int i = 0; i < Keep && selected[i] >= 0; ++i)
                    selected[i] = physical_key(selected[i], req_anchor, args[12], row,
                                               page_rows, pages, page_count, args[11]);
                set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
            }
        }
    }
    if constexpr (Keep == 512) {
        canonicalize_first_c1a_row(result, args, req_anchor, row);
        PtoSetWaitFlag<PIPE_S, PIPE_MTE3>();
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
        if (peer != mesh.rank && !wait_aux_peer(mesh, mesh.phase, peer, row + (Keep == 512 ? 0 : 8)))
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



} // namespace dsv41::aux

#include "resident_16k_indexer.hpp"

namespace dsv41::aux {

enum class SourcePhase : uint16_t { Projection, Prepare, Scan, PeerMerge, LocalTop, Remap };
} // namespace dsv41::aux

#include "source_peer_resident.hpp"

namespace dsv41::aux {

struct NoSourceTrace {
    __aicore__ inline void next(SourcePhase, bool = false) {}
    __aicore__ inline uint64_t begin_peer() const { return 0; }
    __aicore__ inline void end_peer(uint64_t, bool) const {}
    __aicore__ inline void end_direct_peer(uint64_t, bool) const {}
    __aicore__ inline void record_source_tail(unsigned) const {}
    __aicore__ inline void record_source_panels(unsigned) const {}
    __aicore__ inline void record_source_coarse(uint64_t, bool) const {}
    __aicore__ inline void prepare_progress(unsigned) const {}
};

struct NoSourceWindow {
    static constexpr bool source_front = false;
    static constexpr bool stream_output() { return false; }
    __aicore__ inline void before_index_retire() const {}
    __aicore__ inline void during_local_top() const {}
    __aicore__ inline void during_peer_merge() const {}
};

constexpr int SourceIndexProjected = 10;

template <bool PackedNz, typename Window, typename Trace>
__aicore__ __attribute__((noinline)) inline void retire_source_producers(
    const __gm__ SourceArgs& args, const Window& overlap, int block, const Trace& trace, bool stream_scan)
{
    constexpr int PoolReady = 9;
    constexpr int IndexReady = 15;
    static_assert(M == 16 && ::resident::TargetRows == 8);
    const bool pool_owner = block < M;
    const bool wk_owner = block < ::resident::TargetRows;

    trace.prepare_progress(1);
#ifdef __DAV_CUBE__
    // Preload C00..C07's 16 KiB index_wk weight panel into L1 while V0 runs
    // pool_row (zero cold weight fetch after SYNC_AIC_FLAG, zero PIPE_ALL).
    bool wk_preloaded = false;
    if constexpr (PackedNz) {
        if (wk_owner)
            wk_preloaded = source_projection::preload_score_panel_k512(pointer<int64_t>(args.index_projection), block);
    }
    // WK reads the whole M16 input. Wait for the padded rows as well as
    // the live rows before releasing all eight projection owners.
    if (pool_owner) wait_intra_block(PIPE_S, PoolReady);
    ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0x0, pto::SYNC_AIC_FLAG));
    if (wk_owner) {
        trace.prepare_progress(2);
        wait_flag_dev(PIPE_S, pto::SYNC_AIC_FLAG);
        trace.prepare_progress(3);
        if (wk_preloaded)
            source_projection::finish_score_panel_k512(pointer<int64_t>(args.index_projection), block);
        else
            source_projection::score_panel<PackedNz>(pointer<int64_t>(args.index_projection), block);
        PtoSetWaitFlag<PIPE_FIX, PIPE_S>();
        dsb(DSB_DDR);
        ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0x0, SourceIndexProjected));
        trace.prepare_progress(8);
        // This row reads all eight N16 output panels, including other Cubes' writes.
        wait_flag_dev(PIPE_S, SourceIndexProjected);
        set_intra_block(PIPE_S, IndexReady);
    } else {
        ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0x0, SourceIndexProjected));
        trace.prepare_progress(4);
        overlap.before_index_retire();
        if (!stream_scan) {
            trace.prepare_progress(2);
            wait_flag_dev(PIPE_S, pto::SYNC_AIC_FLAG);
            trace.prepare_progress(8);
            wait_flag_dev(PIPE_S, SourceIndexProjected);
        }
    }
#else
    if (role() == 1 && pool_owner) {
        pool_row(args, block);
        PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
        dsb(DSB_DDR);
        set_intra_block(PIPE_S, PoolReady);
    }
    ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, pto::SYNC_AIV_ONLY_ALL));
    if (role() == 1 && !wk_owner) {
        trace.prepare_progress(4);
        overlap.before_index_retire();
    }
    trace.prepare_progress(2);
    wait_flag_dev(PIPE_S, pto::SYNC_AIV_ONLY_ALL);
    if (role() == 2) {
        trace.prepare_progress(5);
        source_pack::prescan::pack_kv_vector_chunk(pointer<int64_t>(args.publish), block);
    } else if (wk_owner) {
        trace.prepare_progress(6);
        // Preload index_gamma + RoPE angles into disjoint UB slots while C00..C07
        // finish score_panel (IndexReady wait ~2 us).
        constexpr int PreCosUb = 15360, PreSinUb = 15488;
        Tile<TileType::Vec, bfloat16_t, 1, 128> pre_gain;
        Tile<TileType::Vec, float, 1, 32> pre_cos, pre_sin;
        TASSIGN(pre_gain, 14336);
        TASSIGN(pre_cos, PreCosUb);
        TASSIGN(pre_sin, PreSinUb);
        GM<bfloat16_t, 1, 128> g_gain(pointer<bfloat16_t>(args.index_gamma));
        auto* publish = pointer<int64_t>(args.publish);
        GM<float, 1, 32> g_cos(phase2_data<float>(publish, 2) + block * 32);
        GM<float, 1, 32> g_sin(phase2_data<float>(publish, 3) + block * 32);
        TLOAD(pre_gain, g_gain);
        TLOAD(pre_cos, g_cos);
        TLOAD(pre_sin, g_sin);
        wait_intra_block(PIPE_S, IndexReady);
        dsb(DSB_DDR);
        index_row<false, true>(args, block);
        source_pack::prescan::pack_index_vector_from_ub<true>(publish, block, NormalisedUb, PreCosUb, PreSinUb);
    }
#endif
    trace.prepare_progress(7);
}


// The controller binds existing Tensor-ABI packets, so the caller can reuse
// the query, projection and packed KV buffers owned by the MK1 split.
template <bool PackedNz = false, bool FixedS8 = false, bool Tp8Window = false,
          typename Trace, typename Window = NoSourceWindow>
__attribute__((noinline))
__aicore__ inline void run_source_layer(const __gm__ SourceArgs& args, Trace& trace, uint64_t pending_score = 0,
                                         const Window& overlap = {}, bool sharded = false)
{
    const auto start = dsv41_mode_a_profile_tick();
    const int block = get_block_idx();
    // The K7 dispatcher admits only eight active rows. Prepare writes the same
    // width into request[1], and resident_attention always supplies the window.
    // SourceBridge therefore takes FixedS8 for every eligible TP8 long scan.
    const bool long_scan = FixedS8 || (!Tp8Window && source_scan::long_scan_eligible(args));
    const bool sharded_path = FixedS8 || sharded;
    const bool stream_scan = FixedS8 && overlap.source_front;
    const bool fused_pack = sharded_path;
#if defined(__DAV_CUBE__)
    if (!overlap.source_front && pending_score && block >= 30)
        source_projection::score_panel<PackedNz>(pointer<int64_t>(pending_score), block - 30);
#endif
#if defined(__DAV_VEC__)
    if (!overlap.source_front && role() == 2 && args.query != 0) source_query::mk_aux_source_query(pointer<int64_t>(args.query));
#endif
    if (args.reindex == 0) {
#if defined(__DAV_CUBE__)
        if (!overlap.source_front) {
        if (pending_score) {
            if (args.ratio == 2) source_pair::project_latent<true, true, PackedNz>(pointer<int64_t>(args.pair), block);
            else source_pair::project_latent<false, true, PackedNz>(pointer<int64_t>(args.latent_projection), block);
        } else {
            if (args.ratio == 2) source_pair::project_latent<true, false, PackedNz>(pointer<int64_t>(args.pair), block);
            else source_pair::project_latent<false, false, PackedNz>(pointer<int64_t>(args.latent_projection), block);
        }
        }
#endif
        if (!overlap.source_front) join();
        if constexpr (FixedS8) {
            retire_source_producers<PackedNz>(args, overlap, block, trace, stream_scan);
#ifdef __DAV_VEC__
            if (stream_scan) {
                PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
                dsb(DSB_DDR);
                ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, source_scan::SourceLiveIndexReady));
            }
#endif
        } else
        {
#if defined(__DAV_VEC__)
        if (role() == 1 && block < M) pool_row(args, block);
#endif
        join();
#if defined(__DAV_CUBE__)
        auto* index = pointer<int64_t>(args.index_projection);
        if constexpr (PackedNz) {
            source_projection::score_panel<true>(index, block);
        } else {
            source_projection::mk_aux_source_projection(index);
        }
#endif
#if defined(__DAV_VEC__)
        if (fused_pack && role() == 2) {
            source_pack::prescan::pack_kv_vector_chunk(pointer<int64_t>(args.publish), block);
        }
#endif
        overlap.before_index_retire();
        join();
#if defined(__DAV_VEC__)
        if (role() == 1 && block < args.rows) {
            index_row(args, block);
            if (fused_pack) {
                source_pack::prescan::pack_index_vector_from_ub(pointer<int64_t>(args.publish), block, NormalisedUb);
            }
        }
#endif
        if (!fused_pack) {
            join();
#if defined(__DAV_VEC__)
            if (role() == 1) source_pack::mk_aux_source_pack(pointer<int64_t>(args.publish));
#endif
        }
        }
    }
#if defined(__DAV_VEC__)
    if (!FixedS8 && role() == 1 && block < args.rows && args.reindex != 0) {
        auto* packet = pointer<int64_t>(args.plan);
        if (long_scan) {
            source_scan::plan_long_scan(packet, block);
        } else {
            source_plan::mk_aux_source_plan(packet);
            if (::dsv41::load_device_i32(pointer<int32_t>(args.request)) < 1153) certify_bitmap_plan(packet, block);
        }
    }
#endif
    if (stream_scan) {
        if (args.reindex) overlap.before_index_retire();
        pipe_barrier(PIPE_ALL);
    } else join();
    trace.next(SourcePhase::Prepare, long_scan);
#if defined(__DAV_VEC__)
    const bool reindex_mask = !FixedS8 && args.reindex != 0 && args.rows <= M && args.coarse_enabled == 0;
    const int blocks = reindex_mask ? compact_peer_blocks(args) : 0;
    const int anchor = reindex_mask ? ::dsv41::load_device_i32(pointer<int32_t>(args.request)) : -1;
    const bool fine_bits = blocks > 0 && anchor >= 0 && anchor < 1153 && fine_bitmap_eligible(args, anchor);
#endif
    if (long_scan) {
        if (sharded_path) {
            auto* scan = pointer<int64_t>(args.scan);
            [[maybe_unused]] const auto panels = source_scan::run_wide_scan(args, block, {}, pointer<uint8_t>(scan[20]), stream_scan && !args.reindex);
#if defined(__DAV_CUBE__) && DSV41_PROFILE_MODE == 1
            trace.record_source_panels(panels);
#endif
        } else
            source_scan::run_long_scan(args, block);
    } else if (block < args.rows && role() != 2) {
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
#if defined(__DAV_CUBE__)
    if (stream_scan && !args.reindex && block >= ::resident::TargetRows) {
        wait_flag_dev(PIPE_S, pto::SYNC_AIC_FLAG);
        wait_flag_dev(PIPE_S, SourceIndexProjected);
    }
#endif
    if (stream_scan) {
        // The per-bank ScoresReady tickets order all vector sort reads.
        // Only the AIV cohort produces the sorted runs consumed by top.
#ifdef __DAV_CUBE__
        pipe_barrier(PIPE_ALL);
        dsb(DSB_DDR);
#endif
        dsv41_k7::runtime::t8::release_vector_stores();
    } else
        join();
    trace.next(SourcePhase::Scan, long_scan);
// TP8 direct exchange begin
    if (long_scan && sharded_path && args.fine.rank < MaxRanks && args.fine.ranks == MaxRanks) {
        source_scan::source_direct_exchange(args, overlap, block, trace);
        finish(args.receipt, args.fine.epoch, start);
        return;
    }
// TP8 direct exchange end
    if (long_scan) {
#if defined(__DAV_VEC__)
        source_scan::finish_long_scan(args, block);
#endif
        if (args.reindex) overlap.during_local_top();
        join();
        trace.next(SourcePhase::LocalTop, true);
    }
    overlap.during_peer_merge();

#if defined(__DAV_VEC__)
    if (!Tp8Window && !FixedS8 && args.fine.ranks == 1) {
        if (role() == 1 && block < args.rows) {
            source_merge::mk_aux_source_merge(pointer<int64_t>(args.merge_fine));
            if (args.coarse_enabled != 0) source_merge::mk_aux_source_merge(pointer<int64_t>(args.merge_coarse));
        }
    } else {
        const int peer_blocks = FixedS8 ? 0 : (reindex_mask ? blocks : compact_peer_blocks(args));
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
                    if (long_scan) source_scan::send_long_prefix(args.fine, block);
                    else send_index<8192>(args.fine, args.local_top, args.rows * 1024, block);
                } else if (args.coarse_enabled != 0) {
                    if (long_scan)
                        source_scan::send_long_pool(args.coarse, block - MaxRanks);
                    else
                        send_index<8192>(args.coarse, args.local_pool, args.rows * 4096, block - MaxRanks);
                }
            }
            if (role() == 1) {
                if (block < args.rows) {
                    if (long_scan)
                        source_scan::merge_long_prefix(pointer<int64_t>(args.merge_fine), args.fine, block, sharded_path, trace);
                    else
                        merge_peer_rows<512>(pointer<int64_t>(args.merge_fine), args.fine, block);
                } else if (args.coarse_enabled != 0 && block >= M && block - M < args.rows) {
                    if (long_scan)
                        source_scan::merge_long_pool(
                            pointer<int64_t>(args.merge_coarse), args.coarse, block - M);
                    else
                        merge_peer_rows<2048>(pointer<int64_t>(args.merge_coarse), args.coarse, block - M);
                }
            }
        }
    }
#endif
    join();
    trace.next(SourcePhase::PeerMerge, long_scan);
    if (sharded_path) {
#if defined(__DAV_VEC__)
        source_scan::publish_long_fine(pointer<int64_t>(args.merge_fine), block, get_subblockid());
#endif
        join();
        trace.next(SourcePhase::Remap, true);
    }
    finish(args.receipt, args.fine.epoch, start);
}

}  // namespace dsv41::aux
