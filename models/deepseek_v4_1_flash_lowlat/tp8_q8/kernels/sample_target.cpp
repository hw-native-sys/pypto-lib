// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// One full target projection, eight independent filtered distributions,
// and the exact speculative acceptance and correction for every row.
#include "vocab.hpp"
#define PROJECT_DRAFT_CONTEXT
#include "draft_exchange.hpp"
#include "sampling.hpp"

namespace fast::target_arg {
// PyPTO tensor arguments, explicit scalars and communication context.
enum : int {
    Selected,
    Weight,
    Proposals,
    Positions,
    Temperatures,
    TopK,
    TopP,
    Seeds,
    State,
    Hidden,
    Projection,
    ProjectionScales,
    Window,
    Status,
    Scratch,
    Decisions,
    Payload,
    Codes,
    Columns,
    Rank,
    Size,
    Context
};
} // namespace fast::target_arg

namespace fast::verify {
#ifdef __DAV_VEC__
using namespace sample_ops;
constexpr int Rows = 8, V = Vocab, Strips = 8;
static_assert(V == E * Strips * Chunks && V == 505 * 256);
constexpr int Scratch = Rows * V * 2, Notice = Scratch + Rows * filter::Scratch * 4;
constexpr int Partial = Notice + 1024, Mass = Partial + 64 * 32;
static_assert(Mass + Rows * 512 * 4 <= 16 * V * 2);
constexpr int Packed = 8 * 1024, Weights = 68 * 1024, ProposalRow = 160 * 1024;
constexpr int Local = 136 * 1024, Sums = Local + 256, Parts = Sums + 4096, Totals = Parts + 4096;
static_assert(Totals + 4096 <= ProposalRow && ProposalRow + 8 * 256 * 4 <= Positive);
static_assert(Weights + 65536 <= Local && Chunks * E * 4 + 256 < Weights);

__aicore__ inline void round_scores(fp src, __ubuf__ bfloat16_t *out) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        for (uint16_t i = 0; i < 4 * vocab::Columns / 64; ++i) {
            vector_f32 x;
            vector_bf16 y;
            vlds(x, src, i * 64, NORM);
            vcvt(y, x, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(y, out, i * 64, PK_B32, all);
        }
    }
}
__aicore__ inline void publish(args_t a, bytes win, int tile, int lane) {
    const int worker = 2 * tile + lane, rank = int(a[target_arg::Rank]);
    auto ctx = (__gm__ uint64_t *)a[target_arg::Context];
    const uint32_t ticket = ld_dev(arg<uint32_t>(a, target_arg::Positions), 0) + 1;
    wait_intra_block(PIPE_V, 1);
    round_scores((fp)0, (__ubuf__ bfloat16_t *)Packed);
    order<PIPE_V, PIPE_MTE3>();
    // A row is verified on its own rank. Send each 512-column
    // BF16 segment once and let that rank use all 64 Vector lanes.
    int width = (tile == 31 ? vocab::Last : vocab::Columns) * 2;
    int start = (rank * vocab::Shard + tile * vocab::Columns) * 2;
    auto origin = (uint64_t)(win + start) - ctx[2 + rank];
    for (int j = 0; j < 4; ++j) {
        int row_id = (j + rank + tile) & 3;
        auto dst = (bytes)(origin + ctx[2 + lane * 4 + row_id]);
        to_gm(dst, Packed + row_id * vocab::Columns * 2, 1, width, width);
    }
    rendezvous(worker, rank, ctx, win + Notice, arg<uint32_t>(a, target_arg::Status), ticket);
}

// Each lane retains the filtered logits from one residue class of
// 640-column blocks. A row with a near-zero temperature needs the
// first unfiltered maximum in vocabulary order.
__aicore__ inline void prepare(fp x, int lane, int blocks, float peak, bool stochastic) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        if (stochastic) {
            for (uint16_t i = 0; i < blocks * 10; ++i) {
                vector_f32 u;
                vlds(u, x, i * 64, NORM);
                vexp(u, u, all, MODE_ZEROING);
                vsts(u, x, i * 64, NORM_B32, all);
            }
        } else {
            vector_f32 best;
            vector_s32 id, idx, found;
            vbr(best, peak);
            vbr(found, (int32_t)V);
            vci(id, 0, INC_ORDER);
            vadds(id, id, lane * filter::Block, all, MODE_ZEROING);
            for (uint16_t i = 0; i < blocks; ++i) {
                for (uint16_t j = 0; j < 10; ++j) {
                    vector_f32 u;
                    MaskReg match;
                    vlds(u, x, i * filter::Block + j * 64, NORM);
                    vcmp_eq(match, u, best, all);
                    vsel(idx, id, found, match);
                    vmin(found, found, idx, all, MODE_ZEROING);
                    vadds(id, id, 64, all, MODE_ZEROING);
                }
                vadds(id, id, 7 * filter::Block, all, MODE_ZEROING);
            }
            vcmin(found, found, all, MODE_ZEROING);
            vsts(found, (__ubuf__ int32_t *)Local, 0, ONEPT_B32, pset_b32(PAT_VL1));
        }
    }
}

// Each worker owns eight 256-logit tiles, except for the last
// worker, which owns one. A rejected draft uses max(p_weight - q * Z, 0).
__aicore__ inline void tile_masses(fp weights, fp proposal, fp scratch, fp out, int n, float z,
                                   bool correct) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        auto one = pset_b32(PAT_VL1);
        auto half = pset_b32(PAT_VL32);
        if (correct) {
            vector_f32 total, zero;
            vbr(total, z);
            vbr(zero, 0.f);
            for (uint16_t j = 0; j < 4 * n; ++j) {
                vector_f32 x, q, scaled;
                vlds(x, weights, j * 64, NORM);
                vlds(q, proposal, j * 64, NORM);
                vmul(scaled, q, total, all, MODE_ZEROING);
                vsub(x, x, scaled, all, MODE_ZEROING);
                vmax(x, x, zero, all, MODE_ZEROING);
                vsts(x, weights, j * 64, NORM_B32, all);
            }
            mem_bar(VST_VLD);
        }
        for (uint16_t j = 0; j < 8 * n; ++j) {
            vector_f32 x;
            vlds(x, weights, j * 32, NORM);
            vcadd(x, x, half, MODE_ZEROING);
            vsts(x, scratch, j, ONEPT_B32, one);
        }
        mem_bar(VST_VLD);
        vector_s32 id, offset;
        vci(id, 0, INC_ORDER);
        vshls(offset, id, (uint16_t)3, all, MODE_ZEROING);
        MaskReg live;
        vcmps_lt(live, id, n, all);
        vector_f32 total;
        vbr(total, 0.f);
#pragma unroll
        for (uint16_t j = 0; j < 8; ++j) {
            vector_f32 x;
            vgather2((vector_u32 &)x, (__ubuf__ uint32_t *)scratch + j, (vector_u32 &)offset, live);
            vadd(total, total, x, live, MODE_ZEROING);
        }
        vsts(total, out, 0, NORM_B32, all);
    }
}

__aicore__ inline void decision(args_t a, int r, int id, int flag) {
    auto dest = (volatile __ubuf__ int32_t *)Local;
    dest[0] = id;
    dest[1] = flag;
    for (int i = 2; i < 8; ++i)
        dest[i] = 0;
    order<PIPE_S, PIPE_MTE3>();
    to_gm((bytes)(arg<int32_t>(a, target_arg::Decisions) + r * 8), Local, 1, 32, 32);
}
// For rank-local verification the same seven proposals are still shared
// by every rank. Each row has exactly one writer of the acceptance flag
// and the corrected token. A 64-bit ticket makes the two visible together.
constexpr int Results = Mass + Rows * 512 * 4;
static_assert(Results + 8 * 128 <= 16 * V * 2 && V <= (1 << 17));
__aicore__ inline void distribute(args_t a, bytes win, int me, int worker, int id, int flag) {
    auto reports = (__gm__ uint64_t *)(win + Results);
    auto ctx = (__gm__ uint64_t *)a[target_arg::Context];
    uint32_t ticket = 1 + ld_dev(arg<uint32_t>(a, target_arg::Positions), 0);
    if (worker == 0) {
        uint64_t message = (uint64_t(ticket) << 32) | (uint32_t(flag + 1) << 17) | uint32_t(id);
        for (int peer = 0; peer < 8; ++peer) {
            auto dest = (__gm__ uint64_t *)((uint64_t)(reports + me * 16) + ctx[2 + peer] - ctx[2 + me]);
            st_dev(message, dest, 0);
        }
        dsb(DSB_DDR);
    }
    if (worker < 8) {
        auto incoming = reports + worker * 16;
        auto started = get_sys_cnt();
        uint64_t value;
        while (((value = ld_dev(incoming, 0)) >> 32) != ticket) {
            if (get_sys_cnt() - started > 10000000UL) {
                veto(arg<uint32_t>(a, target_arg::Status));
                value = 0;
                break;
            }
        }
        st_dev(uint64_t(0), incoming, 0);
        dsb(DSB_DDR);
        decision(a, worker, int(value & 0x1ffffu), int((value >> 17) & 3u) - 1);
    }
}

__aicore__ inline void verify(args_t a, bytes win, int worker) {
    int r = int(a[target_arg::Rank]), lane = worker % 8;
    auto ts = arg<float>(a, target_arg::Temperatures) + r;
    auto ks = arg<int32_t>(a, target_arg::TopK) + r;
    auto ps = arg<float>(a, target_arg::TopP) + r;
    auto seed = ld_dev(arg<uint32_t>(a, target_arg::Seeds) + r, 0);
    auto pos = ld_dev(arg<uint32_t>(a, target_arg::Positions) + r, 0) + 1;
    auto candidate = arg<uint32_t>(a, target_arg::Proposals) + r * 8;
    int id = int(ld_dev(candidate, 0)), slot = int(ld_dev(candidate + 1, 0)),
        start = int(ld_dev(candidate + 2, 0));
    bool has = slot >= 0;
    if (has && (slot != 0 || unsigned(id) >= V || r >= 7 || start != 16 + r * V)) {
        veto(arg<uint32_t>(a, target_arg::Status));
        has = false;
    }
    auto prior = arg<float>(a, target_arg::State) + (has ? start : 0);
    auto weights = arg<float>(a, target_arg::Scratch) + r * V;
    auto src = win + lane * filter::Block * 2;
    const float peak = filter::process<true>(worker, src, win + Scratch, ts, ks, ps).peak;
    const bool stochastic = ts[0] >= 1.e-5f;
    order<PIPE_V, PIPE_S>();
    if (stochastic) {
        const auto part = filter::stripe(worker);
        const int begin = part.begin, blocks = part.count;
        const int ub = filter::X + begin * filter::Block * 4;
        prepare((fp)(uint64_t)ub, lane, blocks, peak, true);
        order<PIPE_V, PIPE_MTE3>();
        to_gm((bytes)(weights + (8 * begin + lane) * filter::Block), ub, blocks, filter::Block * 4,
              8 * filter::Block * 4);
    } else if (worker < 8) {
        prepare((fp)filter::X, lane, 25 + int(lane < 2), peak, false);
        order<PIPE_V, PIPE_MTE3>();
    }
    sync_vector<14>();
    order<PIPE_S, PIPE_MTE2>();
    float p = 0.f, q = 0.f;
    const int first = worker * 8 * 256, n = worker == 63 ? 1 : 8;
    if (stochastic) {
        if (worker < 8) {
            copy_gm_to_ubuf_align_v2((row)0, (bytes)(weights + lane * E), 0, Chunks, E * 4, 0, 0, false, 0,
                                     8 * E * 4, E * 4);
            order<PIPE_MTE2, PIPE_V>();
            normalizer((fp)0, (fp)Local);
            order<PIPE_V, PIPE_MTE3>();
        }
        to_ub(Weights, (bytes)(weights + first), n * 256 * 4);
        if (has) {
            to_ub(ProposalRow, (bytes)(prior + first), n * 256 * 4);
            p = filter::key(ld_dev((bits)(weights + id), 0));
            q = filter::key(ld_dev((bits)(prior + id), 0));
        }
        order<PIPE_S, PIPE_MTE3>();
    }
    if (worker < 8)
        to_gm(win + Partial + worker * 32, Local, 1, 4, 4);
    sync_vector<15>();
    order<PIPE_S, PIPE_MTE2>();
    to_ub(Sums, win + Partial, 256);
    order<PIPE_MTE2, PIPE_S>();
    bool accepted = false;
    int answer = V;
    if (stochastic) {
        float z = 0.f;
        for (int j = 0; j < 8; ++j)
            z += ((field)Sums)[j * 8];
        accepted = has && uniform(seed, pos, Accept) * (z * q) < p;
        if (!accepted) {
            order<PIPE_S, PIPE_V>();
            tile_masses((fp)Weights, (fp)ProposalRow, (fp)Parts, (fp)Totals, n, z, has);
            order<PIPE_V, PIPE_MTE3>();
            if (has)
                to_gm((bytes)(weights + first), Weights, 1, n * 256 * 4, n * 256 * 4);
            to_gm(win + Mass + worker * 32, Totals, 1, 32, 32);
        } else
            answer = id;
    } else {
        for (int i = 0; i < 8; ++i) {
            int v = ((volatile __ubuf__ int32_t *)Sums)[i * 8];
            if (v < answer)
                answer = v;
        }
        accepted = has && answer == id;
    }
    sync_vector<14>();
    if (!worker && stochastic && !accepted) {
        order<PIPE_S, PIPE_MTE2>();
        to_ub(Sums, win + Mass, 2048);
        order<PIPE_MTE2, PIPE_S>();
        answer =
            categorical(weights, (field)Sums, Weights, uniform(seed, pos, has ? Correction : Target), ks[0]);
    }
    distribute(a, win, r, worker, answer, has ? (accepted ? 1 : -1) : 0);
}

#endif
} // namespace fast::verify

extern "C" __aicore__ void kernel_entry(__gm__ int64_t *a) {
    using namespace fast;
    int tile = get_block_idx(a);
    auto ctrl = get_ctrl();
#ifdef __DAV_CUBE__
    set_ctrl(sbitset0(ctrl, 51));
    vocab::project(arg(a, target_arg::Selected), arg(a, target_arg::Weight), tile);
    give_result<vocab::Columns, 8, 1>(0, 0);
    send2<PIPE_FIX>(1);
    pipe_barrier(PIPE_ALL);
    draft_context::project<target_arg::Hidden, target_arg::Payload>(a, tile);
#else
    int lane = get_sub_block_id(a);
    draft_context::pack<target_arg::Hidden, target_arg::Payload>(a, tile, lane);
    auto win = (bytes)arg<bfloat16_t>(a, target_arg::Window);
    verify::publish(a, win, tile, lane);
    verify::verify(a, win, tile * 2 + lane);
#endif
    pipe_barrier(PIPE_ALL);
    set_ctrl(ctrl);
}
