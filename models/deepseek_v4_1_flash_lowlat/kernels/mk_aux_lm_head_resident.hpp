// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------


#pragma once

#include "mk_aux_vocab.hpp"

#define get_block_idx(args) get_block_idx()
#define get_block_num(args) get_block_num()
#if defined(__DAV_VEC__)
namespace dsv41::aux::lm_rms {
#define kernel_entry mk_aux_lm_rms
#include "hc_collapse_rms_quant.cpp"
#undef kernel_entry
}
#endif
namespace dsv41::aux::lm_projection {
#define kernel_entry mk_aux_lm_projection
#include "lm_vocab.cpp"
#undef kernel_entry
}
#undef get_block_idx
#undef get_block_num

namespace dsv41::aux::lm_projection {

struct NoTileConsumer {
    static constexpr bool Enabled = false;
};

#ifdef __DAV_CUBE__
template <int NT, bool Packed, bool Deep>
struct StreamedVocab {
    static constexpr int TransferK = 512;
    static constexpr bool StageActivation = Packed && Deep;
    static constexpr int Slots = StageActivation ? 3 : 2;
    static constexpr int Steps = D / TransferK;
    static constexpr int ActivationPanelBytes = M * TransferK * sizeof(bfloat16_t);
    static constexpr int ActivationBytes = (StageActivation ? Slots : Steps) * ActivationPanelBytes;
    static constexpr int WeightPanelBytes = TransferK * NT * sizeof(bfloat16_t);
    static_assert(ActivationBytes + Slots * WeightPanelBytes <= 512 * 1024);
    using Activation = MatNZ<bfloat16_t, M, TransferK>;
    using Weight = Tile<TileType::Mat, bfloat16_t, TransferK, NT, BLayout::RowMajor,
                        TransferK, NT, SLayout::ColMajor>;

    __aicore__ static void load_weights(__gm__ bfloat16_t* weight, int step, int slot)
    {
        Weight panel;
        TASSIGN(panel, ActivationBytes + slot * WeightPanelBytes);
        using GmWeight = GM<bfloat16_t, TransferK, NT, Layout::DN>;
        if constexpr (Packed) {
            // A ZN weight tile is physically the transpose-view of an NZ tile.
            // The offline slab already has that layout, so MTE2 copies it
            // directly instead of running the dense-to-fractal transform.
            MatNZ<bfloat16_t, NT, TransferK> raw;
            TASSIGN(raw, ActivationBytes + slot * WeightPanelBytes);
            using Source = GM<bfloat16_t, NT, TransferK, Layout::NZ>;
            Source src(weight + step * NT * TransferK, {NT, TransferK}, {NT, TransferK});
            TLOAD<TLoadL2Hint::NotAllocKeep>(raw, src);
            return;
        }
        constexpr int WeightStride = Packed ? TransferK : D;
        const int offset = step * TransferK * (Packed ? NT : 1);
        GmWeight source(weight + offset, {TransferK, NT}, {WeightStride, NT});
        TLOAD<TLoadL2Hint::NotAllocKeep>(panel, source);
    }

    __aicore__ static void prefetch(__gm__ bfloat16_t* hidden, __gm__ bfloat16_t* weight,
                                     int step, int slot, bool first, bool weights_ready)
    {
        if (first || StageActivation) {
            Activation panel;
            TASSIGN(panel, (StageActivation ? slot : step) * ActivationPanelBytes);
            GM<bfloat16_t, M, TransferK> source(hidden + step * TransferK, {M, TransferK}, {M, D});
            TLOAD(panel, source);
        }
        if (!weights_ready) load_weights(weight, step, slot);
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
    }

    __aicore__ static void run(__gm__ bfloat16_t* hidden, __gm__ bfloat16_t* weight, Acc<NT>& acc,
                                 bool first, bool primed, __gm__ bfloat16_t* next_weight)
    {
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
        for (int slot = 0; slot < Slots; ++slot) prefetch(hidden, weight, slot, slot, first, primed);
        for (int step = 0; step < Steps; ++step) {
            const int slot = step % Slots;
            const auto ready = static_cast<event_t>(slot);
            Activation activation;
            Weight panel;
            TASSIGN(activation, (StageActivation ? slot : step) * ActivationPanelBytes);
            TASSIGN(panel, ActivationBytes + slot * WeightPanelBytes);
            wait_flag(PIPE_MTE2, PIPE_MTE1, ready);
#pragma unroll
            for (int inner = 0; inner < TransferK / Chunk; ++inner) {
                const int l0 = (step * (TransferK / Chunk) + inner) % 2;
                const auto use = static_cast<event_t>(l0);
                TileLeft<bfloat16_t, M, Chunk> a;
                TileRight<bfloat16_t, Chunk, NT> b;
                TASSIGN(a, l0 * VocabL0SlotBytes);
                TASSIGN(b, l0 * VocabL0SlotBytes);
                wait_flag(PIPE_M, PIPE_MTE1, use);
                if constexpr (TransferK == Chunk) {
                    TMOV(a, activation);
                    TMOV(b, panel);
                } else {
                    TEXTRACT(a, activation, 0, inner * Chunk);
                    TEXTRACT(b, panel, inner * Chunk, 0);
                }
                set_flag(PIPE_MTE1, PIPE_M, use);
                wait_flag(PIPE_MTE1, PIPE_M, use);
                if (step == 0 && inner == 0) {
                    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
                    TMATMUL(acc, a, b);
                } else {
                    TMATMUL_ACC(acc, acc, a, b);
                }
                set_flag(PIPE_M, PIPE_MTE1, use);
            }
            if (step + Slots < Steps) {
                set_flag(PIPE_MTE1, PIPE_MTE2, ready);
                wait_flag(PIPE_MTE1, PIPE_MTE2, ready);
                prefetch(hidden, weight, step + Slots, slot, first, false);
            } else if (next_weight != nullptr) {
                // The current tile will not read this L1 slot again. Begin
                // the next vocab tile while Fixpipe and its argmax retire.
                set_flag(PIPE_MTE1, PIPE_MTE2, ready);
                wait_flag(PIPE_MTE1, PIPE_MTE2, ready);
                load_weights(next_weight, slot, slot);
            }
        }
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    }
};

// The slab stream concatenates Cubes in block order. Each Cube stores its
// strided vocab tiles in task order and each tile stores ten K512 slabs.
// Within a slab the N rows each have 512 contiguous BF16 elements.
__aicore__ inline int64_t slab_cube_offset(int vocab, int block)
{
    const int tiles = (vocab + VocabTile - 1) / VocabTile;
    const int extra = tiles % Clusters;
    const int preceding_tiles = block * (tiles / Clusters) + (block < extra ? block : extra);
    const int tail_columns = vocab - (tiles - 1) * VocabTile;
    const int tail_block = (tiles - 1) % Clusters;
    const int shortened = block > tail_block ? VocabTile - tail_columns : 0;
    return static_cast<int64_t>(preceding_tiles * VocabTile - shortened) * D;
}

template <bool Packed>
__aicore__ inline __gm__ bfloat16_t* weight_tile(
    __gm__ int64_t* args, uint64_t slabs, int col, int tile)
{
    if constexpr (Packed) {
        return pointer<bfloat16_t>(slabs) + slab_cube_offset(args[7], get_block_idx()) +
               static_cast<int64_t>(tile) * VocabTile * D;
    }
    return data<bfloat16_t>(args, 1) + col * D;
}

template <int NT, bool Packed, bool Deep>
__aicore__ inline void prime_first_tile(__gm__ bfloat16_t* weight)
{
    for (int slot = 0; slot < StreamedVocab<NT, Packed, Deep>::Slots; ++slot)
        StreamedVocab<NT, Packed, Deep>::load_weights(weight, slot, slot);
}

template <bool Packed, bool Deep>
__aicore__ inline void prime(__gm__ int64_t* args, uint64_t slabs)
{
    const int col = get_block_idx() * VocabTile;
    const int width = args[7] - col;
    if (width <= 0) return;
    auto* weight = weight_tile<Packed>(args, slabs, col, 0);
    if (width == 32) prime_first_tile<32, Packed, Deep>(weight);
    else if (width == 64) prime_first_tile<64, Packed, Deep>(weight);
    else prime_first_tile<VocabTile, Packed, Deep>(weight);
}

template <int NT, bool Packed, bool Deep, typename TileConsumer>
__aicore__ inline void streamed_cube(__gm__ int64_t* args, int col, int tile, bool primed, uint64_t slabs,
                                      bool prepare_next, const TileConsumer& consumer)
{
    if constexpr (TileConsumer::Enabled) consumer.template stage<NT>(col, tile);
    Acc<NT> acc;
    TASSIGN(acc, 0);
    auto* hidden = data<bfloat16_t>(args, 0);
    auto* weight = weight_tile<Packed>(args, slabs, col, tile);
    __gm__ bfloat16_t* next = nullptr;
    if (prepare_next) next = weight_tile<Packed>(args, slabs, col + get_block_num() * VocabTile, tile + 1);
    StreamedVocab<NT, Packed, Deep>::run(hidden, weight, acc, tile == 0, primed, next);
    if (args[9] == 2) {
        int rows = args[8];
        TileAcc<float, M, NT, DYNAMIC, NT> prefix(rows);
        TASSIGN(prefix, 0);
        using Shape = TileShape2D<float, DYNAMIC, NT>;
        using RowStride = pto::Stride<1, 1, 1, DYNAMIC, 1>;
        GlobalTensor<float, Shape, RowStride> dst(data<float>(args, 2) + col, Shape(rows, NT),
                                                  RowStride(1, 1, 1, args[7], 1));
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        TSTORE(dst, prefix);
        if constexpr (TileConsumer::Enabled) consumer.template consume_cube<NT>(acc, tile);
        return;
    }
    using Lane = Tile<TileType::Vec, float, M, NT / 2>;
    Lane local;
    const int slot = tile % 2;
    const int ready = LogitsReady + 2 * slot;
    const int free = LogitsFree + 2 * slot;
    TASSIGN(local, slot * LogitsSlotBytes);
    if (tile >= 2) {
        wait_intra_block(PIPE_FIX, free);
        wait_intra_block(PIPE_FIX, free + LaneEventOffset);
    }
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    TINSERT<Lane, Acc<NT>, AccToVecMode::DualModeSplitN>(local, acc, 0, 0);
    set_intra_block(PIPE_FIX, ready);
    set_intra_block(PIPE_FIX, ready + LaneEventOffset);
    if (args[9]) {
        using Global = GM<float, M, NT>;
        Global dst(data<float>(args, 2) + col, typename Global::Shape(M, NT), typename Global::Stride(M, args[7]));
        TSTORE(dst, acc);
    }
}
#endif

template <bool Packed, bool Deep, typename TileConsumer = NoTileConsumer>
__aicore__ inline void run_streamed(__gm__ int64_t* args, bool primed, uint64_t slabs,
                                     const TileConsumer& consumer = {})
{
    if (args[9] == 2) {
#ifdef __DAV_VEC__
        if constexpr (!TileConsumer::Enabled) return;
#endif
        auto* active = data<int32_t>(args, 5);
        dcci(active, SINGLE_CACHE_LINE);
        if (*active != args[8]) return;
    }
    int size = args[7];
    int tasks = (size + VocabTile - 1) / VocabTile;
    int block = get_block_idx();
#ifdef __DAV_VEC__
    WorkerWinners<TileConsumer::Enabled ? 1 : M> winners;
#endif
    int tile = 0;
#ifdef __DAV_CUBE__
    bool next_primed = primed;
#endif
    for (int task = block; task < tasks; task += get_block_num(), ++tile) {
        int col = task * VocabTile;
        int width = size - col;
#ifdef __DAV_CUBE__
        // The last short panel uses a different L1 layout and primes itself.
        const bool prepare_next = Packed && width - get_block_num() * VocabTile >= VocabTile;
        if (width == 32) streamed_cube<32, Packed, Deep>(args, col, tile, next_primed, slabs, false, consumer);
        else if (width == 64) streamed_cube<64, Packed, Deep>(args, col, tile, next_primed, slabs, false, consumer);
        else streamed_cube<VocabTile, Packed, Deep>(args, col, tile, next_primed, slabs, prepare_next, consumer);
        next_primed = prepare_next;
#elif defined(__DAV_VEC__)
        if constexpr (TileConsumer::Enabled) {
            if (width == 32) consumer.template consume_vector<32>(col, tile, winners);
            else if (width == 64) consumer.template consume_vector<64>(col, tile, winners);
            else consumer.template consume_vector<VocabTile>(col, tile, winners);
        } else {
            if (width == 32) vector<32>(args, col, winners, tile);
            else if (width == 64) vector<64>(args, col, winners, tile);
            else vector<VocabTile>(args, col, winners, tile);
        }
#endif
    }
#ifdef __DAV_CUBE__
    if (args[9] != 2) {
        for (int slot = 0; slot < 2 && slot < tile; ++slot) {
            const int free = LogitsFree + 2 * slot;
            wait_intra_block(PIPE_FIX, free);
            wait_intra_block(PIPE_FIX, free + LaneEventOffset);
        }
    }
    if constexpr (TileConsumer::Enabled) consumer.retire(tile);
    pipe_barrier(PIPE_ALL);
#elif defined(__DAV_VEC__)
    if constexpr (TileConsumer::Enabled) consumer.publish(winners);
    else winners.publish(data<float>(args, 3), data<int32_t>(args, 4), block * 2 + get_subblockid(),
                         2 * get_block_num(), args[8]);
#endif
}

}  // namespace dsv41::aux::lm_projection

namespace dsv41::aux {

struct LmHeadArgs {
    Mesh mesh;
    VocabJoin select;
    uint64_t norm;
    uint64_t projection;
    uint64_t receipt;
    uint32_t rows;
    uint32_t emit_draft_logits;
};
static_assert(sizeof(LmHeadArgs) == 128);

// Target projection packet uses full=0. Draft callers set full=2 and bind
// the logits directly to the following Markov invocation.
// A nonzero slab address opts into the offline, bit-preserving repack.
// The projection packet and LmHeadArgs layout are identical on both paths.
template <typename TileConsumer = lm_projection::NoTileConsumer>
__aicore__ inline void run_lm_head(const __gm__ LmHeadArgs& args, uint64_t slabs, const TileConsumer& consumer = {})
{
    const auto start = get_sys_cnt();
#if defined(__DAV_CUBE__)
    if (slabs && args.emit_draft_logits != 0) lm_projection::prime<true, true>(pointer<int64_t>(args.projection), slabs);
    else if (slabs) lm_projection::prime<true, false>(pointer<int64_t>(args.projection), slabs);
    else lm_projection::prime<false, false>(pointer<int64_t>(args.projection), 0);
#endif
#if defined(__DAV_VEC__)
    if (role() == 1 && get_block_idx() < M) lm_rms::mk_aux_lm_rms(pointer<int64_t>(args.norm));
#endif
    join();
    if (slabs && args.emit_draft_logits != 0) lm_projection::run_streamed<true, true>(pointer<int64_t>(args.projection), true, slabs, consumer);
    else if (slabs) lm_projection::run_streamed<true, false>(pointer<int64_t>(args.projection), true, slabs, consumer);
    else lm_projection::run_streamed<false, false>(pointer<int64_t>(args.projection), true, 0, consumer);
    if (args.emit_draft_logits == 0) wait_vocab_workers();
    else join();
    if (args.emit_draft_logits == 0) {
        vocab_join(args.select, args.mesh, args.rows, args.mesh.phase);
    }
    finish(args.receipt, args.mesh.epoch, start);
}

__aicore__ inline void run_lm_head(const __gm__ LmHeadArgs& args)
{
    run_lm_head(args, 0);
}

}  // namespace dsv41::aux
