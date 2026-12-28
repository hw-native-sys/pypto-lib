// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

// The two ID rows and the six-plane FFN table are immutable until the
// next Source launch. Keep them above both the W13 second scale bank
// and the three attention staging buffers, including on window owners.
using namespace gather;
namespace hybrid = ::track3::moe::hybrid_kernel;
constexpr int CompressedIds = hybrid::LUTUb + 1536;
constexpr int WindowIds = CompressedIds + 512;
static_assert(UB_USED <= hybrid::LUTUb && WindowIds + 512 <= 248 * 1024);

struct Run {
    int first;
    int step;
};
struct Plan {
    Run compressed[2];
    Run window[2];
};

#ifdef K7_REUSE_V2
__attribute__((section(".text.source")))
#endif
__aicore__ __attribute__((noinline)) Run inspect(__gm__ int32_t* ids) {
    // The task entry invalidates all scalar lines once before building
    // this plan. Only positive strides with 32 live IDs qualify.
    const int first = ids[0];
    const int step = ids[1] - first;
    if (first < 0 || step <= 0) return {0, 0};
#pragma clang loop unroll(disable)
    for (int i = 2; i < VEC_KEYS; ++i)
        if (ids[i] != first + int64_t(i) * step) return {0, 0};
    return {first, step};
}

__aicore__ inline Plan prepare(Args args, int block, int lane) {
    const int row = token_of(block);
    auto ids = data<int32_t>(args, COMPRESSED_INDICES) + row * gather::row_stride(args, COMPRESSED_INDICES)
               + comp_idx_of(block) * 128;
    auto win = data<int32_t>(args, WINDOW_INDICES) + row * gather::row_stride(args, WINDOW_INDICES);
    SoftmaxIds compressed, window;
    load_vec<int32_t, 1, 128>(compressed, CompressedIds, ids);
    if (window_owner(block)) load_vec<int32_t, 1, 128>(window, WindowIds, win);
    hybrid::Lut lut;
    auto base = data<uint8_t>(args, INV_RMS);
    load_vec<uint8_t, 1, 1536>(lut, hybrid::LUTUb, base + k7_moe::Lut);
    Plan plan{};
    for (int half = 0; half < 2; ++half) {
        const int offset = lane * 32 + half * 64;
        plan.compressed[half] = inspect(ids + offset);
        if (window_owner(block)) plan.window[half] = inspect(win + offset);
    }
    PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
    PtoSetWaitFlag<PIPE_MTE2, PIPE_S>();
    return plan;
}

// Both formats stage one row every 544 bytes. Only the GM row
// length and the retained ID base differ.
__aicore__ __attribute__((noinline, minsize)) void gather_rows_k7(
    __gm__ uint8_t* cache, Run run, int raw, int id_base, int bytes) {
    auto copy = [=](int dst, int first, int step, int rows) __aicore__ {
        pto_copy_gm_to_ubuf_align_v2(reinterpret_cast<__ubuf__ uint8_t*>(raw + dst * 544),
            cache + int64_t(first) * bytes, 0, rows, bytes, 0, 0, false,
            static_cast<uint8_t>(TLoadL2Hint::NormalFirstVictim), int64_t(step) * bytes, 544);
    };
    if (run.step) {
        copy(0, run.first, run.step, VEC_KEYS);
        return;
    }
    GatherIds ids;
    TASSIGN(ids, id_base);
    for (int row = 0; row < VEC_KEYS; row += 2) {
        const int first = ids.GetValue(row);
        const int second = ids.GetValue(row + 1);
        if (first >= 0 && second > first) {
            copy(row, first, second - first, 2);
        } else {
            if (first >= 0) copy(row, first, 0, 1);
            if (second >= 0) copy(row + 1, second, 0, 1);
        }
    }
}

template<bool Window>
__aicore__ inline void gather_run(__gm__ uint8_t* cache, Run run, int slot, int offset) {
    gather_rows_k7(cache, run, RAW_UB + slot * RAW_STRIDE,
                   (Window ? WindowIds : CompressedIds) + offset * sizeof(int32_t), Window ? 544 : 320);
}

// Window reuses raw slot 1 after the second compressed decode. Its first
// half uses slot 2. Only the two NZ staging buffers rotate across all four.
template <bool Window, int Half, int Slot>
__aicore__ inline void insert_half(int lane, bool acquire) {
    const int raw_base = RAW_UB + Slot * RAW_STRIDE;
    const int id_base = (Window ? WindowIds : CompressedIds) + (lane * 32 + Half * 64) * sizeof(int32_t);
    const int kv_base = Window ? (Half ? attn_v2::SA_WIN_KV_HI : attn_v2::SA_WIN_KV_LO)
                               : (Half ? GATHER_KV_HI : GATHER_KV_LO);
    NzChunk nz[2];
    TASSIGN(nz[0], NZ_UB);
    TASSIGN(nz[1], NZ_UB + NZ_STRIDE);
    wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(EV_RAW0 + Slot));
    for (int chunk = 0; chunk < 2; ++chunk) {
        ChunkIds ids;
        Vec<uint8_t, 16, 544> packed_rows;
        TASSIGN(ids, id_base + chunk * 16 * (int)sizeof(int32_t));
        TASSIGN(packed_rows, raw_base + chunk * 16 * 544);
        wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(EV_NZ0 + chunk));
        if constexpr (!Window) {
            sparse_dequant::decode_nz<true, NzChunk, decltype(packed_rows), ChunkIds>(nz[chunk].data(),
                                                                                      packed_rows.data(), ids.data());
        } else {
            sparse_dequant::decode_nz<false, NzChunk, decltype(packed_rows), ChunkIds>(nz[chunk].data(),
                                                                                       packed_rows.data(), ids.data());
        }
        set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(EV_NZ0 + chunk));
    }
    if constexpr (!Window && Half) set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
    // Dequantization only touches high UB. Start both NZ banks before
    // acquiring the former HC weight space on the first L1 insertion.
    if (acquire) wait_intra_block(PIPE_MTE3, RawLocal);
    gather::Mat<KEY_HALF, DIM> kv;
    TASSIGN(kv, kv_base);
    for (int chunk = 0; chunk < 2; ++chunk) {
        wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(EV_NZ0 + chunk));
        TINSERT(kv, nz[chunk], lane * VEC_KEYS + chunk * 16, 0);
        set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(EV_NZ0 + chunk));
    }
}

// Match publish_softmax128_compact with a group-lifetime ID tile.
template<int PBase, int ScoreFlag, int PFlag, int IdBase>
__aicore__ inline void publish_softmax(__gm__ float* stat_dst) {
    constexpr int Heads = attn_v2::CUBE_HEADS;
    using PStaging16 = Tile<TileType::Vec, BF, Heads, TILE_KEYS, BLayout::ColMajor, Heads, TILE_KEYS,
                            SLayout::RowMajor, 512, PadValue::Null, CompactMode::RowPlusOne>;
    SoftmaxIds ids;
    TASSIGN(ids, IdBase);
    wait_intra_block(PIPE_V, ScoreFlag);
    Vec<float, Heads, TILE_KEYS> score;
    PStaging16 weights;
    Vec<float, 1, 16> stats;
    TASSIGN(score, gather::SCORE_UB);
    TASSIGN(weights, gather::P_STAGING_UB);
    TASSIGN(stats, gather::MAX_STATE_UB);
    attn_v2::softmax128_vf<PStaging16, decltype(stats), decltype(score), gather::SoftmaxIds>(
        weights.data(), stats.data(), score.data(), ids.data());
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
    gather::Mat<Heads, TILE_KEYS> p_l1;
    TASSIGN(p_l1, PBase);
    TINSERT(p_l1, weights, 0, 0);
    set_intra_block(PIPE_MTE3, PFlag);
    gather::GM<float, 1, 16> gm_stat(stat_dst);
    TSTORE(gm_stat, stats);
}
