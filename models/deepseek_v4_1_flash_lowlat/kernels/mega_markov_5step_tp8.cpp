// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// TP8 Markov proposal and commit. Launch 32 mixed clusters with sync_start.
// Optimizations (zero SYNCALL, zero propose_ffts32):
//   - Two-half L1 W2 preload on Cube so step-0 multiply(col=0..255) overlaps cold W2(col=256..511) load.
//   - Preload all STEPS rows of BASE_SHARD into AIV0 UB FP32 once during Cube cold W2 load.
//   - Single-word stamped st_dev HCCS exchange in greedy mode (zero TNOTIFY, zero ENTIRE_DATA_CACHE flush).
//   - Resident CONF_WEIGHT in UB + fully overlapped confidence(step) on lane 1 during score_panel(step).
//   - Compact greedy commit (skips 3.62 MB store_probs, sets STATE_PROPOSAL_FORMAT = PROPOSAL_POINT_MASS).
//   - Optional fused clear of local decode signal buffers before publish().
#include "dspark_width.hpp"
#include "mega_tp8_args.hpp"

#if defined(__DAV_VEC__)
namespace pto {
// Track the earliest maximum of (base + product) in each lane without UB roundtrip.
template <class Base, class Prod, class Result>
__tf__ PTO_INTERNAL OP_NAME(TROWARGMAX) OP_TYPE(reduce)
void fusedAddFirstMaxVF(typename Result::TileDType __out__ result,
                        typename Base::TileDType __in__ base_arg,
                        typename Prod::TileDType __in__ prod_arg,
                        int width, int col_base) {
    auto bv = (__ubuf__ float*)__cce_get_tile_ptr(base_arg);
    auto pv = (__ubuf__ float*)__cce_get_tile_ptr(prod_arg);
    auto out = (__ubuf__ uint32_t*)__cce_get_tile_ptr(result);
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        auto one = pset_b32(PAT_VL1);
        vector_f32 b0, p0, best, peak, level;
        vector_s32 ids, winner, first;
        vlds(b0, bv, 0, NORM);
        vlds(p0, pv, 0, NORM);
        vadd(best, b0, p0, all, MODE_ZEROING);
        vci(ids, 0, INC_ORDER);
        vci(winner, 0, INC_ORDER);
        const uint16_t chunks = static_cast<uint16_t>((width + 63) / 64);
        for (uint16_t j = 1; j < chunks; ++j) {
            vector_f32 bj, pj, current;
            MaskReg active, improved;
            vlds(bj, bv, j * 64, NORM);
            vlds(pj, pv, j * 64, NORM);
            vadd(current, bj, pj, all, MODE_ZEROING);
            vadds(ids, ids, 64, all, MODE_ZEROING);
            vcmps_lt(active, ids, width, all);
            vcmp_gt(improved, current, best, active);
            vsel(best, current, best, improved);
            vsel(winner, ids, winner, improved);
        }
        vcmax(peak, best, all, MODE_ZEROING);
        vdup(level, peak, all, POS_LOWEST, MODE_ZEROING);
        MaskReg equal;
        vcmp_eq(equal, best, level, all);
        vcmin(first, winner, equal, MODE_ZEROING);
        vadds(first, first, col_base, one, MODE_ZEROING);
        vsts((vector_u32&)peak, out, 0, ONEPT_B32, one);
        vsts((vector_u32&)first, out, 1, ONEPT_B32, one);
    }
}

// Panel pairs are stored as [global ID, maximum bits].
template <class Pairs, class Result>
__tf__ PTO_INTERNAL OP_NAME(TROWARGMAX) OP_TYPE(reduce)
void panelMaxVF(typename Result::TileDType __out__ result, typename Pairs::TileDType __in__ pairs) {
    auto src = (__ubuf__ uint32_t*)__cce_get_tile_ptr(pairs);
    auto dst = (__ubuf__ uint32_t*)__cce_get_tile_ptr(result);
    __VEC_SCOPE__ {
        auto live = pset_b32(PAT_VL32);
        auto one = pset_b32(PAT_VL1);
        vector_u32 offsets, ids, first;
        vector_f32 scores, maximum, level;
        MaskReg equal;
        vci((vector_s32&)offsets, 0, INC_ORDER);
        vshls(offsets, offsets, 1, live, MODE_ZEROING);
        vgather2(ids, src, offsets, live);
        vgather2((vector_u32&)scores, src + 1, offsets, live);
        vcmax(maximum, scores, live, MODE_ZEROING);
        vdup(level, maximum, live, POS_LOWEST, MODE_ZEROING);
        vcmp_eq(equal, scores, level, live);
        vcmin(first, ids, equal, MODE_ZEROING);
        vsts(first, dst, 0, ONEPT_B32, one);
        vsts((vector_u32&)maximum, dst, 1, ONEPT_B32, one);
    }
}

template <class Input, class Weight, class Result>
__tf__ PTO_INTERNAL OP_NAME(TMUL) OP_TYPE(element_wise)
void confidenceVF(typename Result::TileDType __out__ result, typename Input::TileDType __in__ input,
                  typename Weight::TileDType __in__ weight) {
    auto x = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(input);
    auto w = (__ubuf__ float*)__cce_get_tile_ptr(weight);
    auto dst = (__ubuf__ float*)__cce_get_tile_ptr(result);
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        vector_f32 sum, dot, one;
        vbr(sum, 0.0f);
        // 80 hidden fragments followed by four embedding fragments.
        for (uint16_t i = 0; i < 84; ++i) {
            vector_bf16 raw;
            vector_f32 value, scale, product;
            vlds(raw, x, i * 64, UNPK_B16);
            vcvt(value, raw, all, PART_EVEN);
            vlds(scale, w, i * 64, NORM);
            vmul(product, value, scale, all, MODE_ZEROING);
            vadd(sum, sum, product, all, MODE_ZEROING);
        }
        vcadd(dot, sum, all, MODE_ZEROING);
        vmuls(dot, dot, -1.0f, all, MODE_ZEROING);
        vexp(dot, dot, all, MODE_ZEROING);
        vadds(dot, dot, 1.0f, all, MODE_ZEROING);
        vbr(one, 1.0f);
        vdiv(dot, one, dot, all, MODE_ZEROING);
        vsts(dot, dst, 0, ONEPT_B32, pset_b32(PAT_VL1));
    }
}
} // namespace pto
#endif

namespace {
using namespace pto;
enum Arg {
    BASE_SHARD, HEAD_HIDDEN, ANCHOR_IDS, MARKOV_W1, MARKOV_W2, CONF_WEIGHT,
    TEMPERATURES, TOP_KS, TOP_PS, SEEDS, FIRST_POSITIONS, SLOT_IDS, GENERATIONS,
    WINDOW, SIGNAL, STATE_TOKENS, STATE_META, MESH_SIG, ENGRAM_SIG, TARGET_SIG,
    WORKSPACE, DRAFT_IDS, CONFIDENCES, COMMITTED, HANDLED, WIN_CTX, SIG_CTX, RANK, MODE
};
static_assert(MESH_SIG == 17 && WORKSPACE == 20 && HANDLED == 24 && WIN_CTX == 25 && MODE == 28);

constexpr int MODE_FORCE_GREEDY = 1;
constexpr int MODE_COMPACT_GREEDY = 2;
constexpr int MODE_CLEAR_SIGNALS = 4;
constexpr int32_t PROPOSAL_POINT_MASS = 0x44535001;
constexpr int STATE_PROPOSAL_FORMAT = 6;
constexpr int MESH_SIGNAL_ROWS = 2 * ((dspark::WIDTH + 1) / 2);

constexpr int STEPS = dspark::WIDTH;
constexpr int PRODUCT = 34816;
constexpr int PRODUCT_READY = 2;
constexpr int K = 256;
constexpr int PANEL = 512;
constexpr int HALF_PANEL = 256;
constexpr int TAIL = SHARD_SIZE - 31 * PANEL;
static_assert(TAIL == 288);

struct Candidate {
    float maximum;
    int32_t token;
    int32_t pad[126];
};

struct Scalar {
    float value;
    int32_t pad[127];
};

struct Scratch {
    uint64_t panels[32];
    float sub_sums[512];
    Candidate selected[STEPS];
    Scalar confidence[STEPS];
    Scalar partial[STEPS][LANES];
    Scalar norm[STEPS];
};
static_assert(sizeof(Candidate) == 512 && sizeof(Scratch) + 511 <= 131072);

__aicore__ inline __gm__ Scratch* workspace(Args args) {
    auto base = reinterpret_cast<uint64_t>(tensor_data<uint8_t>(args, WORKSPACE));
    return reinterpret_cast<__gm__ Scratch*>((base + 511) & ~uint64_t(511));
}

__aicore__ inline int64_t row_stride(Args args, Arg arg) {
    return reinterpret_cast<__gm__ Tensor*>(args[arg])->strides[0];
}

constexpr uint32_t GREEDY_VALID_BIT = 0x80000000u;
static_assert(VOCAB < GREEDY_VALID_BIT);

__aicore__ inline int previous(Args args, __gm__ Scratch* scratch, int step) {
    int64_t token = step == 0
        ? fresh(tensor_data<int64_t>(args, ANCHOR_IDS))
        : static_cast<int64_t>(static_cast<int32_t>(
              ld_dev(reinterpret_cast<__gm__ uint32_t*>(&scratch->selected[step - 1].token), 0)));
    return token >= 0 && token < VOCAB ? static_cast<int>(token) : 0;
}

// Fine-grained per-step ping-pong FFTS and intra-cluster ticket IDs (zero SYNCALL<Mix>).
// Epilogue sync_vec() uses pto::SYNC_AIV_ONLY_ALL (14), disjoint from [0..7].
constexpr uint16_t MARKOV_AIV_PANELS_BASE = 0; // 0, 1 (score_panel -> exchange_max)
constexpr uint16_t MARKOV_AIV_STEP_BASE = 2;   // 2, 3 (step token ready -> Cube next step)
constexpr uint16_t MARKOV_AIV_MAX_BASE = 4;    // 4, 5 (reduce_max -> exponentiate, stochastic)
constexpr uint16_t MARKOV_AIV_EXP_BASE = 6;    // 6, 7 (exponentiate -> pack_masses, stochastic)
constexpr int MARKOV_LOCAL_STEP_BASE = 8;      // 8, 9 (V0 -> C, step + 1 < STEPS)

#if defined(__DAV_CUBE__)
// L1 holds the NZ W2 panel (two 128 KiB halves for N=512) and a 16-row NZ embedding.
constexpr int HALF_W2_BYTES = HALF_PANEL * K * sizeof(BF); // 131,072 B
constexpr int EMBED_BASE = PANEL * K * sizeof(BF);         // 262,144 B
static_assert(2 * HALF_W2_BYTES == EMBED_BASE && EMBED_BASE + 16 * K * sizeof(BF) <= 512 * 1024);

using Left = Tile<TileType::Left, BF, 16, 64, BLayout::ColMajor, 16, 64, SLayout::RowMajor, 512>;
template <int N>
using Transposed = Tile<TileType::Mat, BF, K, N, BLayout::RowMajor, K, N, SLayout::ColMajor, 512>;

template <int Width, int N, bool PreloadedFirst2 = false>
__aicore__ inline void multiply(Left (&left)[4], Transposed<N>& weight, int src_col, int dst_col) {
    Tile<TileType::Acc, float, 16, Width, BLayout::ColMajor, 16, Width, SLayout::RowMajor, 1024> acc;
    TASSIGN(acc, dst_col * 16 * sizeof(float));
    // Match the 64-wide K reduction order of the reference Markov score cube.
    for (int step = 0; step < 4; ++step) {
        Tile<TileType::Right, BF, 64, Width, BLayout::RowMajor, 64, Width, SLayout::ColMajor, 512> right;
        static_assert(Width * 64 * sizeof(BF) <= 32768);
        int bank = step & 1;
        auto event = static_cast<event_t>(bank);
        TASSIGN(right, bank * 32768);
        if constexpr (!PreloadedFirst2) {
            wait_flag(PIPE_M, PIPE_MTE1, event);
            TEXTRACT(right, weight, step * 64, src_col);
        } else if (step >= 2) {
            wait_flag(PIPE_M, PIPE_MTE1, event);
            TEXTRACT(right, weight, step * 64, src_col);
        } else {
            wait_flag(PIPE_M, PIPE_MTE1, event);
        }
        set_flag(PIPE_MTE1, PIPE_M, event);
        wait_flag(PIPE_MTE1, PIPE_M, event);
        if (step == 0)
            TMATMUL(acc, left[0], right);
        else
            TMATMUL_ACC(acc, acc, left[step], right);
        set_flag(PIPE_M, PIPE_MTE1, event);
    }
}

template <int N>
__aicore__ inline void cube(Args args, int worker, int rank) {
    auto saved = get_ctrl();
    set_ctrl(sbitset0(saved, pto::MAD_MODE_BIT));
    auto scratch = workspace(args);
    int first = rank * SHARD_SIZE + worker * PANEL;
    auto w2_gm = tensor_data<BF>(args, MARKOV_W2);
    auto w1_gm = tensor_data<BF>(args, MARKOV_W1);

    if constexpr (N == PANEL) {
        Tile<TileType::Mat, BF, HALF_PANEL, K, BLayout::ColMajor, HALF_PANEL, K, SLayout::RowMajor, 512> panel0, panel1;
        Transposed<HALF_PANEL> weight0, weight1;
        TASSIGN(panel0, 0);
        TASSIGN(weight0, 0);
        TASSIGN(panel1, HALF_W2_BYTES);
        TASSIGN(weight1, HALF_W2_BYTES);

        // Issue first 128 KiB W2 half + step-0 W1 embedding ahead of second 128 KiB W2 half so
        // step-0 multiply(col=0..255) overlaps cold HBM load of W2(col=256..511).
        ND<BF, HALF_PANEL, K> w2_0(w2_gm + first * K);
        TLOAD<pto::TLoadL2Hint::NotAllocKeep>(panel0, w2_0);
        int token0 = previous(args, scratch, 0);
        ND<BF, 1, K> w1_0(w1_gm + token0 * K);
        Tile<TileType::Mat, BF, 16, K, BLayout::ColMajor, 1, K, SLayout::RowMajor, 512> embedding;
        TASSIGN(embedding, EMBED_BASE);
        TLOAD(embedding, w1_0);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

        ND<BF, HALF_PANEL, K> w2_1(w2_gm + (first + HALF_PANEL) * K);
        TLOAD<pto::TLoadL2Hint::NotAllocKeep>(panel1, w2_1);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);

        for (int step = 0; step < STEPS; ++step) {
            if (step > 0) {
                int token = previous(args, scratch, step);
                ND<BF, 1, K> w1(w1_gm + token * K);
                TLOAD(embedding, w1);
                set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
            }
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
            Left left[4];
            for (int s = 0; s < 4; ++s) {
                TASSIGN(left[s], s * 2048);
                TEXTRACT(left[s], embedding, 0, s * 64);
            }
            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
            if (step == 0)
                multiply<HALF_PANEL, HALF_PANEL, false>(left, weight0, 0, 0);
            else
                multiply<HALF_PANEL, HALF_PANEL, true>(left, weight0, 0, 0);
            if (step == 0)
                wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
            multiply<HALF_PANEL, HALF_PANEL, false>(left, weight1, 0, HALF_PANEL);
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);

            Tile<TileType::Acc, float, 16, N, BLayout::ColMajor, 1, N, SLayout::RowMajor, 1024> first_row;
            TASSIGN(first_row, 0);
            Row<N> product;
            TASSIGN(product, PRODUCT);
            set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
            wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
            TINSERT<decltype(product), decltype(first_row), AccToVecMode::SingleModeVec0>(product, first_row, 0, 0);
            set_intra_block(PIPE_FIX, PRODUCT_READY);
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
            if (step + 1 < STEPS) {
                // Pre-stage next step's first two K=64 L0B banks of weight0 during the HCCS wait.
                Tile<TileType::Right, BF, 64, HALF_PANEL, BLayout::RowMajor, 64, HALF_PANEL, SLayout::ColMajor, 512>
                    r0, r1;
                TASSIGN(r0, 0);
                TASSIGN(r1, 32768);
                TEXTRACT(r0, weight0, 0, 0);
                TEXTRACT(r1, weight0, 64, 0);
                set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
                wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
                if ((step & 1) == 0)
                    mega_sync::aic_wait_aiv0<MARKOV_LOCAL_STEP_BASE, PIPE_S>();
                else
                    mega_sync::aic_wait_aiv0<MARKOV_LOCAL_STEP_BASE + 1, PIPE_S>();
            }
        }
    } else {
        Tile<TileType::Mat, BF, N, K, BLayout::ColMajor, N, K, SLayout::RowMajor, 512> panel;
        Transposed<N> weight;
        TASSIGN(panel, 0);
        TASSIGN(weight, 0);
        ND<BF, N, K> w2(w2_gm + first * K);
        TLOAD<pto::TLoadL2Hint::NotAllocKeep>(panel, w2);
        for (int step = 0; step < STEPS; ++step) {
            int token = previous(args, scratch, step);
            ND<BF, 1, K> w1(w1_gm + token * K);
            Tile<TileType::Mat, BF, 16, K, BLayout::ColMajor, 1, K, SLayout::RowMajor, 512> embedding;
            TASSIGN(embedding, EMBED_BASE);
            TLOAD(embedding, w1);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
            Left left[4];
            for (int s = 0; s < 4; ++s) {
                TASSIGN(left[s], s * 2048);
                TEXTRACT(left[s], embedding, 0, s * 64);
            }
            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
            static_assert(N == 288);
            multiply<256, N>(left, weight, 0, 0);
            multiply<32, N>(left, weight, N - 32, N - 32);
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);

            Tile<TileType::Acc, float, 16, N, BLayout::ColMajor, 1, N, SLayout::RowMajor, 1024> first_row;
            TASSIGN(first_row, 0);
            Row<N> product;
            TASSIGN(product, PRODUCT);
            set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
            wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
            TINSERT<decltype(product), decltype(first_row), AccToVecMode::SingleModeVec0>(product, first_row, 0, 0);
            set_intra_block(PIPE_FIX, PRODUCT_READY);
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
            if (step + 1 < STEPS) {
                set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
                wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
                if ((step & 1) == 0)
                    mega_sync::aic_wait_aiv0<MARKOV_LOCAL_STEP_BASE, PIPE_S>();
                else
                    mega_sync::aic_wait_aiv0<MARKOV_LOCAL_STEP_BASE + 1, PIPE_S>();
            }
        }
    }
    set_ctrl(saved);
}

#elif defined(__DAV_VEC__)

__aicore__ inline void refresh_all_peers(int64_t handle) {
    auto ctx = reinterpret_cast<__gm__ int64_t*>(handle);
    dcci(ctx, cache_line_t::SINGLE_CACHE_LINE);
    dcci(ctx + 8, cache_line_t::SINGLE_CACHE_LINE);
}

__aicore__ inline void publish_handled(Args args, int value) {
    fence();
    auto status = tensor_data<int32_t>(args, HANDLED);
    status[0] = value;
    flush_line(status);
    fence();
}

using Signal = GlobalTensor<int32_t, Shape<1, 1, 1, 1, 1>, pto::Stride<32, 32, 32, 32, 1>>;

// Each round owns a different counter. Messages for a later round cannot
// satisfy the current wait, even if the sending ranks advance unevenly.
__aicore__ inline void notify(Args args, int round, int peer) {
    auto signals = tensor_data<int32_t>(args, SIGNAL);
    Signal remote(peer_address(signals, args[SIG_CTX], peer) + round);
    dsb(DSB_DDR);
    pto::comm::TNOTIFY(remote, 1, pto::comm::NotifyOp::AtomicAdd);
}

__aicore__ inline void wait_peers(Args args, int round, int rows = 1) {
    Signal ready(tensor_data<int32_t>(args, SIGNAL) + round);
    pto::comm::TWAIT(ready, rows * (TP - 1), pto::comm::WaitCmp::GE);
    dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
}

constexpr int EXP_BASE = 0;
constexpr int HIDDEN = 5120;
constexpr int SLOT_BYTES = MASS_STRIDE * sizeof(float);
constexpr int MAX_MAILBOX_BASE = STEPS * VOCAB * sizeof(float) + 512;
constexpr int MASS_MAILBOX_BASE = MAX_MAILBOX_BASE + STEPS * TP * SLOT_BYTES;
constexpr uint32_t PROPOSAL_STREAM = 0x1D7EBC31u;
static_assert(STEPS * VOCAB * sizeof(float) <= MAX_MAILBOX_BASE);
static_assert(MASS_MAILBOX_BASE + STEPS * TP * SLOT_BYTES <= 16 * VOCAB * sizeof(BF));
static_assert(STEPS * LANES <= 64 && SUBS == 505);

__aicore__ inline __gm__ float* exp_row(Args args, int step) {
    auto window = reinterpret_cast<__gm__ uint8_t*>(tensor_data<BF>(args, WINDOW));
    return reinterpret_cast<__gm__ float*>(window + EXP_BASE) + step * VOCAB;
}

__aicore__ inline __gm__ float* mailbox(Args args, int offset, int step, int peer) {
    auto window = reinterpret_cast<__gm__ uint8_t*>(tensor_data<BF>(args, WINDOW));
    return reinterpret_cast<__gm__ float*>(window + offset + (step * TP + peer) * SLOT_BYTES);
}

// UB [0, 32768) stages transfers. Keep scores live above it through the max exchange.
// [40960, 55296) caches all STEPS rows of BASE_SHARD converted to FP32 on lane 0!
constexpr int SCORES = 32768;
constexpr int BIAS = 36864;
constexpr int RESULT = 37888;
constexpr int BASE_FP32_UB = 40960;
constexpr int BASE_RAW_UB = 57344;
static_assert(SHARD_SIZE / 2 * sizeof(float) <= SCORES && SCORES + PANEL * sizeof(float) <= PRODUCT);
static_assert(PRODUCT + PANEL * sizeof(float) <= BIAS && BIAS + PANEL * sizeof(BF) <= RESULT);
static_assert(16384 + (HIDDEN + K) * sizeof(float) <= RESULT);
static_assert(BASE_FP32_UB + STEPS * PANEL * sizeof(float) <= BASE_RAW_UB);
static_assert(BASE_RAW_UB + STEPS * PANEL * sizeof(BF) <= 240 * 1024);

template <int N>
__aicore__ inline void preload_base_shard(Args args, int panel) {
    int col = panel * PANEL;
    auto base_gm = tensor_data<BF>(args, BASE_SHARD) + col;
#pragma unroll
    for (int s = 0; s < STEPS; ++s) {
        Vec<BF, 1, N> raw;
        TASSIGN(raw, BASE_RAW_UB + s * N * sizeof(BF));
        ND<BF, 1, N> src(base_gm + s * SHARD_SIZE);
        TLOAD(raw, src);
    }
    loaded();
#pragma unroll
    for (int s = 0; s < STEPS; ++s) {
        Vec<BF, 1, N> raw;
        Row<N> fp32;
        TASSIGN(raw, BASE_RAW_UB + s * N * sizeof(BF));
        TASSIGN(fp32, BASE_FP32_UB + s * N * sizeof(float));
        TCVT(fp32, raw, RoundMode::CAST_ROUND, SaturationMode::OFF);
    }
    pipe_barrier(PIPE_ALL);
}

template <int N>
__aicore__ inline void score_panel_cached(__gm__ Scratch* scratch, int panel, int step, int rank, bool stochastic) {
    int col = panel * PANEL;
    Row<N> base_row, scores, product;
    Row<(N + 63) / 64 * 64> vectors, base_vec, prod_vec;
    Row<8> result;
    Vec<int32_t, 1, 8> ids;
    TASSIGN(base_row, BASE_FP32_UB + step * N * sizeof(float));
    TASSIGN(base_vec, BASE_FP32_UB + step * N * sizeof(float));
    TASSIGN(scores, SCORES);
    TASSIGN(vectors, SCORES);
    TASSIGN(product, PRODUCT);
    TASSIGN(prod_vec, PRODUCT);
    TASSIGN(result, RESULT);
    TASSIGN(ids, RESULT);
    wait_intra_block(PIPE_V, PRODUCT_READY);
    if (stochastic) {
        TADD(scores, base_row, product);
        firstMaxVF<decltype(vectors), decltype(result)>(result.data(), vectors.data(), N, rank * SHARD_SIZE + col);
    } else {
        fusedAddFirstMaxVF<decltype(base_vec), decltype(prod_vec), decltype(result)>(
            result.data(), base_vec.data(), prod_vec.data(), N, rank * SHARD_SIZE + col);
    }
    scalar_ready();
    st_dev(pack_pair(result.GetValue(0), ids.GetValue(1)), scratch->panels + panel, 0);
}

// One reducer per destination, including the local rank (stochastic path).
__aicore__ inline void exchange_max(Args args, __gm__ Scratch* scratch, int id, int rank, int step) {
    if (id >= TP)
        return;
    Vec<uint32_t, 1, 64> pairs;
    Vec<uint32_t, 1, 8> result;
    TASSIGN(pairs, 0);
    TASSIGN(result, 256);
    ND<uint32_t, 1, 64> src(reinterpret_cast<__gm__ uint32_t*>(scratch->panels));
    TLOAD<pto::TLoadL2Hint::NotAllocKeep>(pairs, src);
    loaded();
    panelMaxVF<decltype(pairs), decltype(result)>(result.data(), pairs.data());
    auto slot = reinterpret_cast<__gm__ uint32_t*>(mailbox(args, MAX_MAILBOX_BASE, step, rank));
    int peer = (rank + id) % TP;
    ND<uint32_t, 1, 8> dst(id == 0 ? slot : peer_address(slot, args[WIN_CTX], peer));
    computed();
    TSTORE(dst, result);
    stores_ready();
    if (id == 0) {
        dsb(DSB_DDR);
    } else {
        notify(args, 2 * step, peer);
    }
}

// The window may contain logits from an earlier dispatch. Each receiver owns
// one column of slots per peer and grants the sender access after the last clear.
__aicore__ inline void prepare_greedy_mailboxes(Args args, int worker, int rank) {
    const int peer = worker >= rank ? worker + 1 : worker;
    for (int step = 0; step < STEPS; ++step) {
        auto slot = reinterpret_cast<__gm__ uint64_t*>(mailbox(args, MAX_MAILBOX_BASE, step, peer));
        st_dev(uint64_t{0}, slot, 0);
    }
    dsb(DSB_DDR);
    auto ready = peer_address(tensor_data<int32_t>(args, SIGNAL), args[SIG_CTX], peer);
    st_dev(uint32_t{1}, reinterpret_cast<__gm__ uint32_t*>(ready + rank * row_stride(args, SIGNAL)), 0);
    dsb(DSB_DDR);
}

// Ordered FP32 magnitude in the high word, smaller token first on ties.
// Both signed zeros have the same score. The low word omits the ready bit.
__aicore__ inline uint64_t greedy_key(uint64_t pair) {
    uint32_t bits = static_cast<uint32_t>(pair >> 32);
    if (bits == 0x80000000u)
        bits = 0;
    const uint32_t flip = (0u - (bits >> 31)) | 0x80000000u;
    return (static_cast<uint64_t>(bits ^ flip) << 32) | (~static_cast<uint32_t>(pair) & ~GREEDY_VALID_BIT);
}

__aicore__ inline uint32_t greedy_winner(__gm__ uint64_t* slots, int rank, uint64_t local) {
    constexpr int stride = SLOT_BYTES / sizeof(uint64_t);
    uint64_t words[TP - 1];
#pragma unroll
    for (int i = 0; i < TP - 1; ++i)
        words[i] = ld_dev(slots + (rank ^ (i + 1)) * stride, 0);

    uint64_t best = greedy_key(local);
#pragma unroll
    for (int i = 0; i < TP - 1; ++i) {
        uint64_t word = words[i];
        while (!(word & GREEDY_VALID_BIT))
            word = ld_dev(slots + (rank ^ (i + 1)) * stride, 0);
        const uint64_t candidate = greedy_key(word);
        best = candidate > best ? candidate : best;
    }
    return ~static_cast<uint32_t>(best) & ~GREEDY_VALID_BIT;
}

// One tagged score per step. The first send consumes the receiver's grant.
__aicore__ inline void exchange_and_reduce_max_greedy(Args args, __gm__ Scratch* scratch, int id, int rank, int step) {
    if (id >= TP)
        return;
    Vec<uint32_t, 1, 64> pairs;
    Vec<uint32_t, 1, 8> result;
    TASSIGN(pairs, 0);
    TASSIGN(result, 256);
    ND<uint32_t, 1, 64> src(reinterpret_cast<__gm__ uint32_t*>(scratch->panels));
    TLOAD<pto::TLoadL2Hint::NotAllocKeep>(pairs, src);
    loaded();
    panelMaxVF<decltype(pairs), decltype(result)>(result.data(), pairs.data());
    scalar_ready();
    const uint32_t local_tok = result.GetValue(0);
    const uint32_t local_score_bits = result.GetValue(1);
    if (id < TP - 1) {
        const int peer = id >= rank ? id + 1 : id;
        if (step == 0) {
            auto ready = tensor_data<int32_t>(args, SIGNAL) + peer * row_stride(args, SIGNAL);
            auto flag = reinterpret_cast<__gm__ uint32_t*>(ready);
            while (ld_dev(flag, 0) == 0) {}
            st_dev(uint32_t{0}, flag, 0);
        }
        const uint64_t tagged =
            (static_cast<uint64_t>(local_score_bits) << 32) | static_cast<uint64_t>(local_tok | GREEDY_VALID_BIT);
        auto local_slot = reinterpret_cast<__gm__ uint64_t*>(mailbox(args, MAX_MAILBOX_BASE, step, rank));
        auto remote_slot = peer_address(local_slot, args[WIN_CTX], peer);
        st_dev(tagged, remote_slot, 0);
        dsb(DSB_DDR);
    } else {
        auto slots = reinterpret_cast<__gm__ uint64_t*>(mailbox(args, MAX_MAILBOX_BASE, step, 0));
        const uint64_t local = (static_cast<uint64_t>(local_score_bits) << 32) | local_tok;
        const uint32_t token = greedy_winner(slots, rank, local);
        // The next invocation clears all seven step-private slots before granting reuse.
        st_dev(token, reinterpret_cast<__gm__ uint32_t*>(&scratch->selected[step].token), 0);
        dsb(DSB_DDR);
    }
}

__aicore__ inline void reduce_max(Args args, int step, __gm__ Candidate* dst) {
    auto slots = reinterpret_cast<__gm__ uint64_t*>(mailbox(args, MAX_MAILBOX_BASE, step, 0));
    uint64_t best = ld_dev(slots, 0);
#pragma unroll
    for (int r = 1; r < TP; ++r) {
        uint64_t pair = ld_dev(slots + r * (SLOT_BYTES / sizeof(uint64_t)), 0);
        if (high_float(pair) > high_float(best))
            best = pair;
    }
    st_dev(__builtin_bit_cast(uint32_t, high_float(best)),
           reinterpret_cast<__gm__ uint32_t*>(&dst->maximum), 0);
    st_dev(static_cast<uint32_t>(best),
           reinterpret_cast<__gm__ uint32_t*>(&dst->token), 0);
    dsb(DSB_DDR);
}

template <int N>
__aicore__ inline void exponentiate(__gm__ Scratch* scratch, __gm__ float* dst, int panel,
                                   float maximum, float temp) {
    Row<N> scores, tmp;
    TASSIGN(scores, SCORES);
    TASSIGN(tmp, PRODUCT);
    TSUBS(tmp, scores, maximum);
    TDIVS(scores, tmp, temp);
    TEXP(tmp, scores);
    Vec<float, N / 32, 32> grid;
    Vec<float, N / 32, 32> rowsum_tmp;
    Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, N / 32, 1> parts;
    TASSIGN(grid, PRODUCT);
    TASSIGN(rowsum_tmp, SCORES);
    TASSIGN(parts, RESULT);
    TROWSUM(parts, grid, rowsum_tmp);
    Row<16> line;
    TASSIGN(line, RESULT);
    ND<float, 1, N> weights(dst + panel * PANEL);
    ND<float, 1, 16> sums(scratch->sub_sums + panel * 16);
    computed();
    TSTORE(weights, tmp);
    TSTORE(sums, line);
}

__aicore__ inline void read_fragment(Args args, __gm__ float* row, int owner, int start, int offset, int n) {
    using Dims = Shape<1, 1, 1, 1, -1>;
    using Steps = pto::Stride<256, 256, 256, 256, 1>;
    auto peer = peer_address(row, args[WIN_CTX], owner);
    GlobalTensor<float, Dims, Steps> src(peer + start, Dims(1, 1, 1, 1, n), Steps());
    Tile<TileType::Vec, float, 1, SAMPLE_TILE, BLayout::RowMajor, 1, -1> fragment(n);
    TASSIGN(fragment, 8192 + offset * 4);
    TLOAD(fragment, src);
}

__aicore__ inline int sample_step(Args args, int step, float draw) {
    Row<512> masses;
    reconstruct(mailbox(args, MASS_MAILBOX_BASE, step, 0), masses);
    float threshold;
    int start = choose_block(masses, draw, threshold);
    int owner = start / SHARD_SIZE;
    int available = (owner + 1) * SHARD_SIZE - start;
    int head = available < SAMPLE_TILE ? available : SAMPLE_TILE;
    auto row = exp_row(args, step);
    read_fragment(args, row, owner, start, 0, head);
    if (head < SAMPLE_TILE)
        read_fragment(args, row, owner + 1, start + head, head, SAMPLE_TILE - head);
    Row<SAMPLE_TILE> weights;
    TASSIGN(weights, 8192);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    return choose_token(weights, start, threshold);
}

// Keep CONF_WEIGHT resident in UB at [16384, 37888) across all STEPS on the confidence worker!
__aicore__ inline void preload_conf_weight(Args args) {
    Row<HIDDEN + K> weights;
    TASSIGN(weights, 16384);
    ND<float, 1, HIDDEN + K> w(tensor_data<float>(args, CONF_WEIGHT));
    TLOAD(weights, w);
    loaded();
}

__aicore__ inline float confidence_cached(Args args, __gm__ Scratch* scratch, int step) {
    int token = previous(args, scratch, step);
    Vec<BF, 1, HIDDEN> hidden;
    Vec<BF, 1, K> embedding;
    Vec<BF, 1, HIDDEN + K> input;
    Row<HIDDEN + K> weights;
    Row<8> result;
    TASSIGN(hidden, 0);
    TASSIGN(embedding, HIDDEN * sizeof(BF));
    TASSIGN(input, 0);
    TASSIGN(weights, 16384);
    TASSIGN(result, RESULT);
    ND<BF, 1, HIDDEN> x(tensor_data<BF>(args, HEAD_HIDDEN) + step * HIDDEN);
    ND<BF, 1, K> w1(tensor_data<BF>(args, MARKOV_W1) + token * K);
    TLOAD(hidden, x);
    TLOAD(embedding, w1);
    loaded();
    confidenceVF<decltype(input), decltype(weights), decltype(result)>(result.data(), input.data(), weights.data());
    scalar_ready();
    float val = result.GetValue(0);
    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    return val;
}

__aicore__ inline void send_exp_row(Args args, int rank, int worker, int step) {
    if (worker < 2 * (TP - 1)) {
        int index = worker / 2;
        int peer = index >= rank ? index + 1 : index;
        auto src = exp_row(args, step) + rank * SHARD_SIZE + (worker % 2) * (SHARD_SIZE / 2);
        put<SHARD_SIZE / 2>(src, args[WIN_CTX], peer);
        stores_ready();
    }
}

__aicore__ inline void store_confidence_cached(Args args, __gm__ Scratch* scratch, int step) {
    float val = confidence_cached(args, scratch, step);
    st_dev(__builtin_bit_cast(uint32_t, val), reinterpret_cast<__gm__ uint32_t*>(&scratch->confidence[step].value), 0);
}

__aicore__ inline float partial_sum(__gm__ float* row, int lane) {
    constexpr int width = LANES * NORM_TILE;
    constexpr int base = 8192;
    static_assert(base + 20 * NORM_TILE * sizeof(float) <= 240 * 1024);
    using Grid = GlobalTensor<float, Shape<1, 1, 1, 20, NORM_TILE>,
                              pto::Stride<VOCAB, VOCAB, VOCAB, width, 1>>;
    Grid src(row + lane * NORM_TILE);
    Vec<float, 20, NORM_TILE> blocks;
    TASSIGN(blocks, base);
    TLOAD(blocks, src);
    Row<NORM_TILE> sum, raw;
    TASSIGN(sum, 0);
    TASSIGN(raw, 3584);
    TEXPANDS(sum, 0.0f);
    loaded();
    for (int b = 0; b < 20; ++b) {
        Row<NORM_TILE> part;
        TASSIGN(part, base + b * NORM_TILE * sizeof(float));
        TADD(sum, sum, part);
    }
    Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, 1> partial;
    TASSIGN(partial, 7168);
    TROWSUM(partial, sum, raw);
    scalar_ready();
    return partial.GetValue(0);
}

__aicore__ inline void normalize(Args args, __gm__ Scratch* scratch, int id) {
    if (id < STEPS * LANES) {
        int step = id / LANES;
        int lane = id % LANES;
        scratch->partial[step][lane].value = partial_sum(exp_row(args, step), lane);
        flush_line(&scratch->partial[step][lane]);
    }
    sync_vec();
    if (id < STEPS) {
        float norm = 0.0f;
        for (int lane = 0; lane < LANES; ++lane) {
            flush_line(&scratch->partial[id][lane]);
            norm = norm + scratch->partial[id][lane].value;
        }
        scratch->norm[id].value = norm;
        flush_line(&scratch->norm[id]);
    }
    sync_vec();
}

__aicore__ inline bool can_commit(Args args) {
    if (fresh(tensor_data<int32_t>(args, SLOT_IDS)) != 0)
        return false;
    int expected = fresh(tensor_data<int32_t>(args, GENERATIONS));
    auto meta = tensor_data<int32_t>(args, STATE_META);
    flush_line(meta);
    return meta[0] == 1 && meta[1] == expected && meta[4] == 0 && int64_t(meta[2]) + STEPS < meta[5];
}

__aicore__ inline void store_probs(Args args, __gm__ Scratch* scratch, int id, bool stochastic) {
    constexpr int WIDTH = LANES * NORM_TILE;
    constexpr int BANK = 26112;
    constexpr int PASSES = (STEPS * 20 + 63) / 64;
    static_assert(WIDTH * sizeof(float) <= BANK && 2 * PASSES * BANK <= 240 * 1024);
    auto probs = reinterpret_cast<__gm__ float*>(tensor_data<int32_t>(args, STATE_META) + 16);
    for (int tile = id; tile < STEPS * 20; tile += 64) {
        Row<WIDTH> raw, values;
        int base = (tile / 64) * 2 * BANK;
        TASSIGN(raw, base);
        TASSIGN(values, base + BANK);
        int step = tile / 20;
        int start = tile % 20 * WIDTH;
        if (stochastic) {
            ND<float, 1, WIDTH> src(exp_row(args, step) + start);
            TLOAD(raw, src);
            flush_line(&scratch->norm[step]);
            loaded();
            TDIVS(values, raw, scratch->norm[step].value);
        } else {
            int token = static_cast<int32_t>(
                ld_dev(reinterpret_cast<__gm__ uint32_t*>(&scratch->selected[step].token), 0));
            int offset = token - start;
            TEXPANDS(values, 0.0f);
            if (offset >= 0 && offset < WIDTH) {
                scalar_ready();
                values.SetValue(offset, 1.0f);
                set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
            }
        }
        ND<float, 1, WIDTH> dst(probs + tile * WIDTH);
        computed();
        TSTORE<pto::TStoreL2Hint::NotAllocClean>(dst, values);
    }
}

__aicore__ inline void clear_prior_signals(Args args, int worker) {
    if (worker == 1) {
        auto ptr = tensor_data<int32_t>(args, MESH_SIG);
        const int64_t stride = row_stride(args, MESH_SIG);
        for (int i = 0; i < MESH_SIGNAL_ROWS; ++i)
            st_dev(uint32_t{0}, reinterpret_cast<__gm__ uint32_t*>(ptr + i * stride), 0);
        dsb(DSB_DDR);
    } else if (worker == 2) {
        auto ptr = tensor_data<int32_t>(args, ENGRAM_SIG);
        const int64_t stride = row_stride(args, ENGRAM_SIG);
        for (int i = 0; i < TP; ++i)
            st_dev(uint32_t{0}, reinterpret_cast<__gm__ uint32_t*>(ptr + i * stride), 0);
        dsb(DSB_DDR);
    } else if (worker == 3) {
        auto ptr = tensor_data<int32_t>(args, TARGET_SIG);
        const int64_t stride = row_stride(args, TARGET_SIG);
        for (int i = 0; i < TP; ++i)
            st_dev(uint32_t{0}, reinterpret_cast<__gm__ uint32_t*>(ptr + i * stride), 0);
        dsb(DSB_DDR);
    }
}

__aicore__ inline void clear_markov_signal(Args args) {
    auto ptr = tensor_data<int32_t>(args, SIGNAL);
    const int64_t stride = row_stride(args, SIGNAL);
    for (int i = 0; i < STEPS * TP; ++i)
        st_dev(uint32_t{0}, reinterpret_cast<__gm__ uint32_t*>(ptr + i * stride), 0);
    dsb(DSB_DDR);
}

__aicore__ inline void publish(Args args, __gm__ Scratch* scratch, bool commit, bool compact_point_mass) {
    auto drafts = tensor_data<int32_t>(args, DRAFT_IDS);
    auto confidences = tensor_data<float>(args, CONFIDENCES);
    auto tokens = tensor_data<int64_t>(args, STATE_TOKENS);
    auto committed = tensor_data<int32_t>(args, COMMITTED);
    if (commit) {
        // Preserve the anchor when updating the draft IDs across up to two cache lines.
        flush_line(tokens);
        flush_line(tokens + STEPS);
    }
    for (int s = 0; s < STEPS; ++s) {
        int token = static_cast<int32_t>(
            ld_dev(reinterpret_cast<__gm__ uint32_t*>(&scratch->selected[s].token), 0));
        float conf = __builtin_bit_cast(
            float, static_cast<uint32_t>(ld_dev(reinterpret_cast<__gm__ uint32_t*>(&scratch->confidence[s].value), 0)));
        drafts[s] = token;
        confidences[s] = conf;
        if (commit)
            tokens[s + 1] = static_cast<int64_t>(token);
    }
    flush_line(drafts);
    flush_line(confidences);
    if (commit) {
        flush_line(tokens);
        flush_line(tokens + STEPS);
    }
    fence();
    if (commit) {
        auto state_meta = tensor_data<int32_t>(args, STATE_META);
        flush_line(state_meta);
        if (compact_point_mass)
            state_meta[STATE_PROPOSAL_FORMAT] = PROPOSAL_POINT_MASS;
        else if (state_meta[STATE_PROPOSAL_FORMAT] == PROPOSAL_POINT_MASS)
            state_meta[STATE_PROPOSAL_FORMAT] = 0;
        state_meta[4] = STEPS;
        flush_line(state_meta);
    }
    committed[0] = commit ? 1 : 0;
    flush_line(committed);
    publish_handled(args, 1);
}

__aicore__ inline void propose(Args args, int worker, int lane, int rank, float temp, int mode) {
    auto scratch = workspace(args);
    int id = 2 * worker + lane;
    const bool force_greedy = (mode & MODE_FORCE_GREEDY) != 0;
    const bool compact_greedy = (mode & MODE_COMPACT_GREEDY) != 0;
    const bool clear_signals = (mode & MODE_CLEAR_SIGNALS) != 0;
    const bool stochastic = (!force_greedy) && (temp >= EPS);
    const bool is_conf_worker = (lane == 1 && worker == 2 * (TP - 1));

    refresh_all_peers(args[WIN_CTX]);
    refresh_all_peers(args[SIG_CTX]);
    dsb(DSB_DDR);

    // Preload all STEPS rows of BASE_SHARD on lane 0 and CONF_WEIGHT on the confidence worker
    // completely overlapped with Cube's 256 KiB cold MARKOV_W2 HBM load!
    if (lane == 0) {
        if (worker == 31)
            preload_base_shard<TAIL>(args, worker);
        else
            preload_base_shard<PANEL>(args, worker);
    } else if (!stochastic && worker < TP - 1) {
        prepare_greedy_mailboxes(args, worker, rank);
    } else if (is_conf_worker) {
        preload_conf_weight(args);
    }

    uint32_t seed = 0;
    uint32_t position = 0;
    if (stochastic && id == 0) {
        seed = fresh(tensor_data<int32_t>(args, SEEDS));
        position = fresh(tensor_data<int32_t>(args, FIRST_POSITIONS));
    }

    for (int step = 0; step < STEPS; ++step) {
        const bool even = (step & 1) == 0;
        if (lane == 0) {
            if (worker == 31)
                score_panel_cached<TAIL>(scratch, worker, step, rank, stochastic);
            else
                score_panel_cached<PANEL>(scratch, worker, step, rank, stochastic);
            if (even)
                mega_sync::aiv_signal_after_scalar<MARKOV_AIV_PANELS_BASE>();
            else
                mega_sync::aiv_signal_after_scalar<MARKOV_AIV_PANELS_BASE + 1>();
            if (worker < TP) {
                if (even)
                    mega_sync::aiv_wait<MARKOV_AIV_PANELS_BASE, PIPE_MTE2>();
                else
                    mega_sync::aiv_wait<MARKOV_AIV_PANELS_BASE + 1, PIPE_MTE2>();
                if (stochastic) {
                    exchange_max(args, scratch, worker, rank, step);
                    if (worker == 0) {
                        wait_peers(args, 2 * step);
                        reduce_max(args, step, &scratch->selected[step]);
                    }
                } else {
                    exchange_and_reduce_max_greedy(args, scratch, worker, rank, step);
                }
            } else {
                if (even)
                    mega_sync::aiv_wait<MARKOV_AIV_PANELS_BASE, PIPE_MTE3>();
                else
                    mega_sync::aiv_wait<MARKOV_AIV_PANELS_BASE + 1, PIPE_MTE3>();
            }
        } else {
            // Lane 1 writes no panel scores; pre-arrive so send_exp_row(step-1), confidence(step),
            // and prior decode signal clears overlap Cube cold W2 load and HCCS exchange!
            if (even)
                mega_sync::aiv_signal<MARKOV_AIV_PANELS_BASE>();
            else
                mega_sync::aiv_signal<MARKOV_AIV_PANELS_BASE + 1>();
            if (step == 0 && clear_signals && worker >= 1 && worker <= 3)
                clear_prior_signals(args, worker);
            if (stochastic && step > 0)
                send_exp_row(args, rank, worker, step - 1);
            if (!stochastic && is_conf_worker)
                store_confidence_cached(args, scratch, step);
            if (even)
                mega_sync::aiv_wait<MARKOV_AIV_PANELS_BASE, PIPE_MTE3>();
            else
                mega_sync::aiv_wait<MARKOV_AIV_PANELS_BASE + 1, PIPE_MTE3>();
        }

        if (stochastic) {
            if (even)
                mega_sync::aiv_barrier_ddr<MARKOV_AIV_MAX_BASE>();
            else
                mega_sync::aiv_barrier_ddr<MARKOV_AIV_MAX_BASE + 1>();
            if (lane == 0) {
                auto dst = exp_row(args, step) + rank * SHARD_SIZE;
                float maximum = __builtin_bit_cast(
                    float,
                    static_cast<uint32_t>(ld_dev(reinterpret_cast<__gm__ uint32_t*>(&scratch->selected[step].maximum), 0)));
                if (worker == 31)
                    exponentiate<TAIL>(scratch, dst, worker, maximum, temp);
                else
                    exponentiate<PANEL>(scratch, dst, worker, maximum, temp);
                if (even)
                    mega_sync::aiv_signal<MARKOV_AIV_EXP_BASE>();
                else
                    mega_sync::aiv_signal<MARKOV_AIV_EXP_BASE + 1>();
            } else {
                if (even)
                    mega_sync::aiv_signal<MARKOV_AIV_EXP_BASE>();
                else
                    mega_sync::aiv_signal<MARKOV_AIV_EXP_BASE + 1>();
            }
            if (lane == 0 && worker < TP) {
                if (even)
                    mega_sync::aiv_wait<MARKOV_AIV_EXP_BASE, PIPE_MTE2>();
                else
                    mega_sync::aiv_wait<MARKOV_AIV_EXP_BASE + 1, PIPE_MTE2>();
                auto payload = mailbox(args, MASS_MAILBOX_BASE, step, rank);
                int peer = (rank + worker) % TP;
                auto dst = worker == 0 ? payload : peer_address(payload, args[WIN_CTX], peer);
                pack_masses(scratch->sub_sums, dst, rank);
                stores_ready();
                if (worker == 0)
                    dsb(DSB_DDR);
                else
                    notify(args, 2 * step + 1, peer);
            } else if (lane == 1 && step == STEPS - 1 && worker < 2 * (TP - 1)) {
                if (even)
                    mega_sync::aiv_wait<MARKOV_AIV_EXP_BASE, PIPE_MTE2>();
                else
                    mega_sync::aiv_wait<MARKOV_AIV_EXP_BASE + 1, PIPE_MTE2>();
                send_exp_row(args, rank, worker, step);
            } else {
                if (even)
                    mega_sync::aiv_wait<MARKOV_AIV_EXP_BASE, PIPE_MTE3>();
                else
                    mega_sync::aiv_wait<MARKOV_AIV_EXP_BASE + 1, PIPE_MTE3>();
            }
            if (is_conf_worker)
                store_confidence_cached(args, scratch, step);
            if (id == 0) {
                float draw = uniform(seed, position + step, PROPOSAL_STREAM);
                wait_peers(args, 2 * step + 1);
                int tok = sample_step(args, step, draw);
                st_dev(static_cast<uint32_t>(tok),
                       reinterpret_cast<__gm__ uint32_t*>(&scratch->selected[step].token), 0);
                dsb(DSB_DDR);
            }
            const bool forward_cube = lane == 0 && step + 1 < STEPS;
            const bool wrote_scalar = id == 0 || (is_conf_worker && step == STEPS - 1);
            const bool need_scalar_wait = step == STEPS - 1 || is_conf_worker;
            if (even) {
                if (wrote_scalar)
                    mega_sync::aiv_signal_after_scalar<MARKOV_AIV_STEP_BASE>();
                else
                    mega_sync::aiv_signal<MARKOV_AIV_STEP_BASE>();
                if (need_scalar_wait) {
                    mega_sync::aiv_wait<MARKOV_AIV_STEP_BASE, PIPE_S>();
                    dsb(DSB_DDR);
                } else {
                    mega_sync::aiv_forward_to_aic<MARKOV_AIV_STEP_BASE, MARKOV_LOCAL_STEP_BASE>(forward_cube);
                }
            } else {
                if (wrote_scalar)
                    mega_sync::aiv_signal_after_scalar<MARKOV_AIV_STEP_BASE + 1>();
                else
                    mega_sync::aiv_signal<MARKOV_AIV_STEP_BASE + 1>();
                if (need_scalar_wait) {
                    mega_sync::aiv_wait<MARKOV_AIV_STEP_BASE + 1, PIPE_S>();
                    dsb(DSB_DDR);
                } else {
                    mega_sync::aiv_forward_to_aic<MARKOV_AIV_STEP_BASE + 1, MARKOV_LOCAL_STEP_BASE + 1>(forward_cube);
                }
            }
        } else {
            // Greedy mode: lane 0 worker == TP - 1 published the selected token.
            // confidence(step) ran overlapped on lane 1 during score_panel/exchange!
            const bool forward_cube = lane == 0 && step + 1 < STEPS;
            const bool wrote_scalar = (lane == 0 && worker == TP - 1) ||
                                      (is_conf_worker && step == STEPS - 1) ||
                                      (step == 0 && clear_signals && lane == 1 && worker >= 1 && worker <= 3);
            const bool need_scalar_wait =
                (step == STEPS - 1 && (id == 0 || !compact_greedy)) || (is_conf_worker && step + 1 < STEPS);
            if (even) {
                if (wrote_scalar)
                    mega_sync::aiv_signal_after_scalar<MARKOV_AIV_STEP_BASE>();
                else
                    mega_sync::aiv_signal<MARKOV_AIV_STEP_BASE>();
                if (need_scalar_wait) {
                    mega_sync::aiv_wait<MARKOV_AIV_STEP_BASE, PIPE_S>();
                    dsb(DSB_DDR);
                } else {
                    mega_sync::aiv_forward_to_aic<MARKOV_AIV_STEP_BASE, MARKOV_LOCAL_STEP_BASE>(forward_cube);
                }
            } else {
                if (wrote_scalar)
                    mega_sync::aiv_signal_after_scalar<MARKOV_AIV_STEP_BASE + 1>();
                else
                    mega_sync::aiv_signal<MARKOV_AIV_STEP_BASE + 1>();
                if (need_scalar_wait) {
                    mega_sync::aiv_wait<MARKOV_AIV_STEP_BASE + 1, PIPE_S>();
                    dsb(DSB_DDR);
                } else {
                    mega_sync::aiv_forward_to_aic<MARKOV_AIV_STEP_BASE + 1, MARKOV_LOCAL_STEP_BASE + 1>(forward_cube);
                }
            }
        }
    }

    if (stochastic) {
        if (id < TP - 1)
            notify(args, 2 * STEPS, id >= rank ? id + 1 : id);
        if (id == 0)
            wait_peers(args, 2 * STEPS);
        sync_vec();
    }
    const bool compact_point_mass = (!stochastic) && compact_greedy;
    const bool commit = can_commit(args);
    if (commit && !compact_point_mass) {
        if (stochastic)
            normalize(args, scratch, id);
        store_probs(args, scratch, id, stochastic);
    }
    if (stochastic && clear_signals && id == 4)
        clear_markov_signal(args);
    if (stochastic || (commit && !compact_point_mass))
        sync_vec();
    if (id == 0)
        publish(args, scratch, commit, compact_point_mass);
}
#endif
} // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    set_atomic_none();
#if defined(__DAV_VEC__)
    set_mask_norm();
    set_vector_mask(-1, -1);
    set_ctrl(sbitset0(get_ctrl(), 60));
#endif
    const int worker = get_block_idx(args);
    const int mode = static_cast<int>(args[MODE]);
    const bool force_greedy = (mode & MODE_FORCE_GREEDY) != 0;
    float temp = 0.0f;
    if (!force_greedy) {
        temp = fresh(tensor_data<float>(args, TEMPERATURES));
        int k = fresh(tensor_data<int32_t>(args, TOP_KS));
        float p = fresh(tensor_data<float>(args, TOP_PS));
        if (filtered(temp, k, p)) {
#if defined(__DAV_VEC__)
            if (worker == 0 && get_sub_block_id(args) == 0)
                publish_handled(args, 0);
#endif
            return;
        }
    }
    int rank = static_cast<int>(args[RANK]);
#if defined(__DAV_CUBE__)
    if (worker == 31)
        cube<TAIL>(args, worker, rank);
    else
        cube<PANEL>(args, worker, rank);
#elif defined(__DAV_VEC__)
    propose(args, worker, get_sub_block_id(args), rank, temp, mode);
#endif
    pipe_barrier(PIPE_ALL);
}
