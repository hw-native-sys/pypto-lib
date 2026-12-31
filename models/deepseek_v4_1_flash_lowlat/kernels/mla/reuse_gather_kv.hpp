// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

// Stage the selected IDs and FFN lookup table in the task's high UB.
using namespace gather;
namespace hybrid = ::expert_kernels::moe::hybrid_kernel;
constexpr int CompressedIds = hybrid::LUTUb + 1536;
constexpr int WindowIds = CompressedIds + 512;
static_assert(UB_USED <= hybrid::LUTUb && WindowIds + 512 <= 248 * 1024);
static_assert(hybrid::LUTUb >= 68 * 1024);  // H1 includes the capture stripe at 66 KiB.

struct Run {
    int first;
    int step;
};
struct Plan {
    Run compressed[2];
    Run window[2];
};

#ifdef MLA_PACKED_REUSE
__attribute__((section(".text.source")))
#endif
__aicore__ __attribute__((noinline)) Run inspect(__gm__ int32_t* ids) {
    // Only positive strides with 32 live IDs qualify.
    const int first = ids[0];
    const int step = ids[1] - first;
    if (first < 0 || step <= 0) return {0, 0};
#pragma clang loop unroll(disable)
    for (int i = 2; i < VEC_KEYS; ++i)
        if (ids[i] != first + int64_t(i) * step) return {0, 0};
    return {first, step};
}

struct IdRows {
    __gm__ int32_t* compressed;
    __gm__ int32_t* window;
};

__aicore__ inline IdRows stage_ids(Args args, int block) {
    const int row = token_of(block);
    auto ids = data<int32_t>(args, COMPRESSED_INDICES) + row * gather::row_stride(args, COMPRESSED_INDICES)
               + comp_idx_of(block) * 128;
    auto win = data<int32_t>(args, WINDOW_INDICES) + row * gather::row_stride(args, WINDOW_INDICES);
    SoftmaxIds compressed, window;
    load_vec<int32_t, 1, 128>(compressed, CompressedIds, ids);
    if (window_owner(block)) load_vec<int32_t, 1, 128>(window, WindowIds, win);
    hybrid::Lut lut;
    auto base = data<uint8_t>(args, INV_RMS);
    load_vec<uint8_t, 1, 1536>(lut, hybrid::LUTUb, base + moe_workspace::Lut);
    return {ids, win};
}

__aicore__ inline void wait_ids() {
    PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
    PtoSetWaitFlag<PIPE_MTE2, PIPE_S>();
}

__aicore__ inline Plan prepare(Args args, int block, int lane) {
    const auto ids = stage_ids(args, block);
    Plan plan{};
    for (int half = 0; half < 2; ++half) {
        const int offset = lane * 32 + half * 64;
        plan.compressed[half] = inspect(ids.compressed + offset);
        if (window_owner(block)) plan.window[half] = inspect(ids.window + offset);
    }
    wait_ids();
    return plan;
}

// One disjoint record per vector lane. Scalar device accesses bypass
// the data cache and the Source-to-Reuse graph edge keeps the record live.
#ifdef MLA_PACKED_REUSE
constexpr int PlanBase = 2000 * 1024;
#else
constexpr int PlanBase = 720 * 1024;
#endif
constexpr int PlanStride = 64;

template <class T>
__aicore__ inline T persist_plan(Args args, int block, int lane, T plan) {
    static_assert(sizeof(T) <= PlanStride && sizeof(T) % sizeof(uint64_t) == 0);
    auto gm = reinterpret_cast<__gm__ uint64_t*>(
        reuse_pair::scratch(args) + PlanBase + (2 * block + lane) * PlanStride);
    uint64_t words[sizeof(T) / sizeof(uint64_t)];
    if (args.source) __builtin_memcpy(words, &plan, sizeof(T));
#pragma unroll
    for (int i = 0; i < sizeof(T) / sizeof(uint64_t); ++i) {
        if (args.source)
            st_dev(words[i], gm + i, 0);
        else
            words[i] = ld_dev(gm + i, 0);
    }
    if (args.source) dsb(DSB_DDR);
    else __builtin_memcpy(&plan, words, sizeof(T));
    return plan;
}

// H1 posts readiness before staging metadata. Its low UB remains live
// through normalization. ID and LUT tiles stay above the gather workspace.
template<class T>
__aicore__ inline T h1(Args args, int block, int lane) {
    const int v = 2 * block + lane;
    T plan;
    auto prefetch = [&]() __aicore__ {
        stage_ids(args, block);
        plan = persist_plan(args, block, lane, T{});
    };
    auto mix = data<float>(args, MOE_MIX);
    const int hops = args.iteration + 1 == args.count ? args.count - 1 : 0;
    direct_norm<0, 32, 32, Residual, Normalized, mega_sync::AIV_MESH_DONE, mega_sync::AIV_NORM_DONE>(
        args, v, mix, nullptr, hops, prefetch);
    const int layer = static_cast<int>(args[EPOCH]) / 2;
    if (layer >= 37) capture_stripe(args, v);
    if (v == 0) compute_inv_rms(args, 8);
    PtoSetWaitFlag<PIPE_MTE3, PIPE_MTE2>();
    PtoSetWaitFlag<PIPE_V, PIPE_MTE2>();
    wait_ids();
    return plan;
}

#ifndef MLA_PACKED_REUSE
__aicore__ inline Plan layer_plan(Args args, int block, int lane) {
    if (args.source) return persist_plan(args, block, lane, prepare(args, block, lane));
    return h1<Plan>(args, block, lane);
}
#endif

// Both formats stage one row every 544 bytes. Only the GM row
// length and the retained ID base differ.
__aicore__ __attribute__((noinline, minsize)) void gather_rows(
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
    gather_rows(cache, run, RAW_UB + slot * RAW_STRIDE,
                   (Window ? WindowIds : CompressedIds) + offset * sizeof(int32_t), Window ? 544 : 320);
}

// Window reuses raw slot 1 after the second compressed decode. Its first
// half uses slot 2. Only the two NZ staging buffers rotate across all four.
template <bool Window, int Half, int Slot>
__aicore__ inline void insert_half(int lane, bool acquire) {
    const int raw_base = RAW_UB + Slot * RAW_STRIDE;
    const int id_base = (Window ? WindowIds : CompressedIds) + (lane * 32 + Half * 64) * sizeof(int32_t);
    const int kv_base = Window ? (Half ? split_attention::SA_WIN_KV_HI : split_attention::SA_WIN_KV_LO)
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
    constexpr int Heads = split_attention::CUBE_HEADS;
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
    split_attention::softmax128_vf<PStaging16, decltype(stats), decltype(score), gather::SoftmaxIds>(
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
