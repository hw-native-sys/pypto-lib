// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// The local vocabulary projection and Markov W2 shard stay live through
// all seven draws. Each score row gets a distinct TP8 communication page.
#include "vocab.hpp"
#include "sampling.hpp"
#include "score_inbox.hpp"

namespace fast::draft_arg {
// PyPTO tensor arguments, explicit scalars and communication context.
enum : int {
    Weight,
    Hidden,
    ConfidenceWeight,
    Temperatures,
    TopK,
    Selected,
    Anchor,
    W1,
    W2,
    Positions,
    TopP,
    Seeds,
    Slots,
    Generations,
    Window,
    Status,
    State,
    Draft,
    Confidence,
    Scratch,
    Rank,
    Size,
    Context
};
} // namespace fast::draft_arg

namespace fast::sampled {
constexpr int Base = 160 * 1024;
#ifdef __DAV_VEC__
using namespace fast::sample_ops;
using namespace fast::next;
constexpr int V = filter::Vocab, Size = V * 4;
constexpr int Temp = Tokens * Size, Notice = Temp + filter::Scratch * 4, Mass = Notice + 8 * 1024;
constexpr int Feed = 184 * 1024, Score = 188 * 1024, Summed = 196 * 1024;
constexpr int Block = filter::Block, Blocks = filter::Blocks, Pad = 24;
static_assert(Blocks * Block == 505 * 256 && Mass + Blocks * Pad * 4 <= 16 * V * 2);
static_assert(filter::Excluded + 256 <= Base && Base + 8 * Part * 4 <= Feed && Summed + 4096 <= Positive);

__aicore__ inline void combine(fp projected, fp adjustment, fp out) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        for (uint16_t j = 0; j < 8; ++j) {
            vector_f32 base, term, z;
            vector_bf16 rounded;
            vlds(base, projected, j * 64, NORM);
            vcvt(rounded, base, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(base, rounded, all, PART_EVEN);
            vlds(term, adjustment, j * 64, NORM);
            vadd(z, base, term, all, MODE_ZEROING);
            vsts(z, out, j * 64, NORM_B32, all);
        }
    }
}

// Each Cube owns 512 consecutive vocabulary entries (288 on the tail).
// Retire the complete row before publishing the per-sender ready word.
__aicore__ inline void publish(args_t a, bytes win, int worker, int step, uint32_t ticket) {
    const int tile = worker / 2, rank = int(a[draft_arg::Rank]);
    auto ctx = (__gm__ uint64_t *)a[draft_arg::Context];
    const uint64_t here = ctx[2 + rank];
    if (!(worker & 1)) {
        wait_intra_block(PIPE_V, 2);
        combine((fp)Base + step * Part, (fp)0, (fp)Score);
        order<PIPE_V, PIPE_MTE3>();
        const int width = (tile == 31 ? Last : Part) * 4;
        const auto segment = (uint64_t)(win + step * Size + (rank * W + tile * Part) * 4);
        for (int j = 0; j < 8; ++j) {
            const int peer = (j + tile + rank) & 7;
            auto out = (bytes)(segment + ctx[2 + peer] - here);
            to_gm(out, Score, 1, width, width);
        }
    }
    rendezvous(worker, rank, ctx, win + Notice + step * 8 * 128, arg<uint32_t>(a, draft_arg::Status), ticket);
}

// The cooperative search leaves the same scores in every probe team.
// Give each 640-element block to just one worker. Materialize the exact
// FP32 weights for normalization and the 32-value sums for ordered draws.
__aicore__ inline void weights(fp data, fp out, int count) {
    __VEC_SCOPE__ {
        auto p = pset_b32(PAT_ALL);
        auto lo = pset_b32(PAT_VL32);
        auto one = pset_b32(PAT_VL1);
        for (uint16_t i = 0; i < 10 * count; ++i) {
            vector_f32 x;
            vlds(x, data, i * 64, NORM);
            vexp(x, x, p, MODE_ZEROING);
            vsts(x, data, i * 64, NORM_B32, p);
        }
        mem_bar(VST_VLD);
        for (uint16_t i = 0; i < count; ++i) {
            for (uint16_t j = 0; j < 20; ++j) {
                vector_f32 z;
                vlds(z, data, i * Block + j * 32, NORM);
                vcadd(z, z, lo, MODE_ZEROING);
                vsts(z, out, i * Pad + j, ONEPT_B32, one);
            }
        }
    }
}

__aicore__ inline void write_weights(args_t a, bytes win, int worker, int step) {
    const int lane = worker % 8;
    const auto part = filter::stripe(worker);
    const int begin = part.begin, count = part.count;
    int origin = 8 * begin + lane;
    int ub = filter::X + begin * Block * 4;
    order<PIPE_V, PIPE_S>();
    weights((fp)(uint64_t)ub, (fp)filter::Work, count);
    order<PIPE_V, PIPE_MTE3>();
    to_gm((bytes)(arg<float>(a, draft_arg::Scratch) + step * V + origin * Block), ub, count, Block * 4,
          8 * Block * 4);
    to_gm(win + Mass + origin * Pad * 4, filter::Work, count, Pad * 4, 8 * Pad * 4);
    sync_vector<14>();
}

// One 1280-word chunk contributes five masses. Eight ordered 32-value
// partials per mass preserve the summation used by the model's sampler.
__aicore__ inline void panels(__ubuf__ uint32_t *packed, __ubuf__ uint32_t *out) {
    __VEC_SCOPE__ {
        auto p = pset_b32(PAT_ALL);
        vector_s32 id, a, b, indices, offset;
        vci(id, 0, INC_ORDER);
        vshls(a, id, (uint16_t)5, p, MODE_ZEROING);
        vshls(b, id, (uint16_t)4, p, MODE_ZEROING);
        vadd(indices, a, b, p, MODE_ZEROING);
        vshls(a, id, (uint16_t)2, p, MODE_ZEROING);
        vadd(offset, a, id, p, MODE_ZEROING);
#pragma unroll
        for (uint16_t part = 0; part < 2; ++part) {
            MaskReg live;
            vcmps_lt(live, id, part ? 37 : 64, p);
            for (uint16_t block = 0; block < 5; ++block) {
                vector_f32 sum;
                vbr(sum, 0.f);
#pragma unroll
                for (uint16_t i = 0; i < 8; ++i) {
                    vector_f32 x;
                    int pos = block * 8 + i;
                    int col = pos + (pos >= 20 ? 4 : 0);
                    vgather2((vector_u32 &)x, packed + part * 64 * 48 + col, (vector_u32 &)indices, live);
                    vadd(sum, sum, x, live, MODE_ZEROING);
                }
                vscatter((vector_u32 &)sum, out + part * 64 * 5 + block, (vector_u32 &)offset, live);
            }
        }
    }
}

__aicore__ inline void select_one(args_t a, bytes win, int step, float draw) {
    order<PIPE_S, PIPE_MTE2>();
    to_ub(filter::Prob, win + Mass, Blocks * Pad * 4);
    order<PIPE_MTE2, PIPE_V>();
    panels((__ubuf__ uint32_t *)filter::Prob, (__ubuf__ uint32_t *)Summed);
    order<PIPE_V, PIPE_S>();
    const int picked = categorical(arg<float>(a, draft_arg::Scratch) + step * V, (field)Summed, filter::Prob,
                                   draw, arg<int32_t>(a, draft_arg::TopK)[0]);
    st_dev((uint32_t)picked, arg<uint32_t>(a, draft_arg::Draft) + step, 0);
    dsb(DSB_DDR);
}

__aicore__ inline void finish(args_t a, int step) {
    if (step >= Tokens)
        return;
    constexpr int D = proposals::Hidden;
    int prior = step ? int(ld_dev(arg<uint32_t>(a, draft_arg::Draft) + step - 1, 0))
                     : int(ld_dev(arg<uint64_t>(a, draft_arg::Anchor), 0));
    int safe = unsigned(prior) < V ? prior : 0;
    to_ub(0, (bytes)(arg<bfloat16_t>(a, draft_arg::Hidden) + step * D), D * 2);
    to_ub(2 * D, (bytes)(arg<bfloat16_t>(a, draft_arg::W1) + safe * K), 2 * K);
    to_ub(proposals::Weight, (bytes)arg<float>(a, draft_arg::ConfidenceWeight), (D + K) * 4);
    order<PIPE_MTE2, PIPE_V>();
    proposals::confidence((__ubuf__ bfloat16_t *)0, (fp)proposals::Weight, (fp)proposals::Into);
    order<PIPE_V, PIPE_MTE3>();
    to_gm((bytes)(arg<float>(a, draft_arg::Confidence) + step), proposals::Into, 1, 4, 4);
}
// The seven distributions are independent once the seven proposal IDs
// have been sampled. Each group of eight lanes normalizes one row using
// the same 20 x 8 x 808 reduction as the target verification head.
__aicore__ inline void scale_row(fp values, float z) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        vector_f32 denominator;
        vbr(denominator, z);
        for (uint16_t i = 0; i < (Chunks * E + 63) / 64; ++i) {
            vector_f32 row;
            vlds(row, values, i * 64, NORM);
            vdiv(row, row, denominator, all, MODE_ZEROING);
            vsts(row, values, i * 64, NORM_B32, all);
        }
    }
}

__aicore__ inline bool active(args_t a, bits meta) {
    return ld_dev(arg<uint32_t>(a, draft_arg::Slots), 0) == 0 && ld_dev(meta, 0) == 1 &&
           ld_dev(meta + 1, 0) == ld_dev(arg<uint32_t>(a, draft_arg::Generations), 0) &&
           ld_dev(meta + 4, 0) == 0 && ld_dev(meta + 2, 0) + Tokens < ld_dev(meta + 5, 0);
}
__aicore__ inline void store_probs(args_t a, bytes win, int worker, bool stochastic) {
    int r = worker / 8, lane = worker % 8;
    constexpr int Stage = 72 * 1024, Values = 0, Totals = Stage + 256;
    static_assert(E * Chunks * 4 + 256 < Stage && E * Chunks == V / 8);
    auto meta = arg<uint32_t>(a, draft_arg::State);
    const bool save = r < Tokens && active(a, meta);
    order<PIPE_MTE3, PIPE_MTE2>();
    if (save && stochastic) {
        auto src = (bytes)(arg<float>(a, draft_arg::Scratch) + r * V + lane * E);
        copy_gm_to_ubuf_align_v2((row)Values, src, 0, Chunks, E * 4, 0, 0, false, 0, 8 * E * 4, E * 4);
        order<PIPE_MTE2, PIPE_V>();
        normalizer((fp)Values, (fp)Stage);
        order<PIPE_V, PIPE_MTE3>();
        to_gm(win + worker * 32, Stage, 1, 4, 4);
    }
    sync_vector<14>();
    if (!save)
        return;
    auto dest = (bytes)(meta + 16 + r * V + lane * E);
    if (stochastic) {
        order<PIPE_S, PIPE_MTE2>();
        to_ub(Totals, win + r * 256, 256);
        order<PIPE_MTE2, PIPE_S>();
        float z = 0.f;
        for (int j = 0; j < 8; ++j)
            z += ((field)Totals)[8 * j];
        order<PIPE_S, PIPE_V>();
        scale_row((fp)Values, z);
    } else {
        // No activation DMA precedes the one-hot fill. Drain the
        // confidence store before the vector pipeline overwrites it.
        order<PIPE_MTE3, PIPE_V>();
        int id = int(ld_dev(arg<uint32_t>(a, draft_arg::Draft) + r, 0));
        __VEC_SCOPE__ {
            auto all = pset_b32(PAT_ALL);
            vector_f32 zero;
            vbr(zero, 0.f);
            for (uint16_t i = 0; i < (Chunks * E + 63) / 64; ++i)
                vsts(zero, (fp)Values, i * 64, NORM_B32, all);
        }
        if ((id / E) % 8 == lane) {
            order<PIPE_V, PIPE_S>();
            ((field)Values)[(id / (8 * E)) * E + id % E] = 1.f;
            order<PIPE_S, PIPE_MTE3>();
        }
    }
    order<PIPE_V, PIPE_MTE3>();
    to_gm(dest, Values, Chunks, E * 4, 8 * E * 4);
}

// Only the team stripes for the winning residue need to look for
// the unique peak. The owner finds its zero after temperature scaling.
__aicore__ inline void publish_singleton(args_t a, int worker, int step, float peak) {
    const int lane = worker % 8;
    if (((field)filter::Answers)[8 * lane] != peak)
        return;
    const auto part = filter::stripe(worker);
    const int n = part.count, first = part.begin;
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        vector_s32 pos, result;
        vci(pos, 0, INC_ORDER);
        vadds(pos, pos, Block * (lane + 8 * first), all, MODE_ZEROING);
        vbr(result, (int32_t)V);
        for (uint16_t i = 0; i < n; ++i) {
            for (uint16_t j = 0; j < 10; ++j) {
                vector_f32 z;
                MaskReg hit;
                vlds(z, (fp)filter::X, (first + i) * Block + j * 64, NORM);
                vcmps_eq(hit, z, 0.f, all);
                vsel(result, pos, result, hit);
                vadds(pos, pos, 64, all, MODE_ZEROING);
            }
            vadds(pos, pos, 7 * Block, all, MODE_ZEROING);
        }
        vcmin(result, result, all, MODE_ZEROING);
        vsts(result, (__ubuf__ int32_t *)filter::Local, 0, ONEPT_B32, pset_b32(PAT_VL1));
    }
    order<PIPE_V, PIPE_S>();
    const int id = *((volatile __ubuf__ int32_t *)filter::Local);
    if (id == V)
        return;
    st_dev(uint32_t(id), arg<uint32_t>(a, draft_arg::Draft) + step, 0);
    dsb(DSB_DDR);
}

// For a point-mass distribution the score and first maximizing ID are
// sufficient. The decision uses the runtime temperature for this row.
// Other rows still run the full sampling and rejection kernels.
__aicore__ inline int point_proposal(args_t a, bytes win, int worker, int step, uint32_t ticket) {
    const int tile = worker / 2, rank = int(a[draft_arg::Rank]);
    auto ctx = (__gm__ uint64_t *)a[draft_arg::Context];
    auto row_start = win + Size * step;
    // Use the same eight per-draw, per-sender inbox lines as the
    // dense sampler. A single 64-bit store publishes the score, the
    // first maximizing global ID and the nonzero generation together.
    static_assert(32 * Record <= Size && filter::Prob + 32 * Record < Base);
    static_assert(Notice % 8 == 0 && Notice + Tokens * 8 * 128 < Mass);
    auto inbox = (__gm__ uint64_t *)(win + Notice + step * 8 * 128);
    const uint32_t tag = ((ticket % 32767) + 1) << 17;
    if (!(worker & 1)) {
        wait_intra_block(PIPE_V, 2);
        peak_pair<true>((fp)Base + step * Part, (fp)0, (__ubuf__ uint32_t *)Score, rank * W + tile * Part,
                        tile == 31 ? Last : Part);
        order<PIPE_V, PIPE_MTE3>();
        to_gm(row_start + tile * Record, Score, 1, 8, 8);
    }
    sync_vector<11>();
    if (worker < 8) {
        order<PIPE_S, PIPE_MTE2>();
        to_ub(filter::Prob, row_start, 32 * Record);
        order<PIPE_MTE2, PIPE_V>();
        peak_of_pairs<32>((__ubuf__ uint32_t *)filter::Prob, (__ubuf__ uint32_t *)Score);
        order<PIPE_V, PIPE_S>();
        auto best = (volatile __ubuf__ uint32_t *)Score;
        auto remote = (__gm__ uint64_t *)((uint64_t)(inbox + rank * 16) - ctx[2 + rank] + ctx[2 + worker]);
        uint64_t message = (uint64_t(best[0]) << 32) | tag | best[1];
        st_dev(message, remote, 0);
        dsb(DSB_DDR);
    }
    int id = 0;
    if (worker & 1) {
        order<PIPE_S, PIPE_MTE2>();
        id = scores::receive<false, 128>(inbox, tag);
        if ((unsigned)id >= V) {
            veto(arg<uint32_t>(a, draft_arg::Status));
            id = 0;
        }
        if (worker == 1) {
            st_dev((uint32_t)id, arg<uint32_t>(a, draft_arg::Draft) + step, 0);
            dsb(DSB_DDR);
        }
    }
    return id;
}

__aicore__ inline void draw(args_t a, int tile, int lane) {
    auto win = (bytes)arg<bfloat16_t>(a, draft_arg::Window);
    int worker = tile * 2 + lane;
    auto ts = arg<float>(a, draft_arg::Temperatures);
    auto ks = arg<int32_t>(a, draft_arg::TopK);
    auto ps = arg<float>(a, draft_arg::TopP);
    auto seed = ld_dev(arg<uint32_t>(a, draft_arg::Seeds), 0);
    auto pos = ld_dev(arg<uint32_t>(a, draft_arg::Positions), 0);
    dcci((__gm__ void *)ts, cache_line_t::SINGLE_CACHE_LINE);
    const bool sample = ts[0] >= 1.e-5f;
    if (!lane)
        wait_intra_block(PIPE_V, 6);
    int singleton_mask = 0;
    for (int step = 0; step < Tokens; ++step) {
        int point_id = 0;
        if (!sample) {
            point_id = point_proposal(a, win, worker, step, (pos << 3) + step + 1);
        } else {
            publish(a, win, worker, step, (pos << 3) + step + 1);
            auto source = win + Size * step + (worker % 8) * Block * 4;
            const auto result = filter::process<false>(worker, source, win + Temp, ts, ks, ps);
            if (result.singleton) {
                publish_singleton(a, worker, step, result.peak);
                singleton_mask |= 1 << step;
            } else {
                write_weights(a, win, worker, step);
                if (worker == 0)
                    select_one(a, win, step, uniform(seed, pos + step, Proposal));
            }
        }
        if (sample || step + 1 == Tokens) {
            order<PIPE_S, PIPE_MTE3>();
            sync_vector<15>();
        }
        if (lane && step + 1 < Tokens) {
            int id = sample ? (int)ld_dev(arg<uint32_t>(a, draft_arg::Draft) + step, 0) : point_id;
            int safe = unsigned(id) < V ? id : 0;
            to_ub(Feed, (bytes)(arg<uint16_t>(a, draft_arg::W1) + K * safe), K * 2);
            order<PIPE_MTE2, PIPE_MTE3>();
            copy_ubuf_to_cbuf((block)A, (row)Feed, 0, 16, 1, 0, 15);
            set_intra_block(PIPE_MTE3, 5);
        }
    }
    if (lane)
        set_intra_block(PIPE_MTE3, 6);
    // The final barrier covers every local read. Clear the same
    // sender lines before the next invocation or sampler-mode change.
    if (!sample && worker < Tokens * 8) {
        auto flag = (__gm__ uint64_t *)(win + Notice + 128 * worker);
        st_dev(uint64_t(0), flag, 0);
        dsb(DSB_DDR);
    }
    finish(a, worker);
    // The scalar draws are counter based. Skipping a point mass cannot
    // advance another draw. Retain all seven distributions for rejection.
    store_probs(a, win, worker, sample && !(singleton_mask & (1 << (worker / 8))));
}
#endif
} // namespace fast::sampled

extern "C" __aicore__ void kernel_entry(__gm__ int64_t *a) {
    using namespace fast;
    int tile = get_block_idx(a);
    auto ctrl = get_ctrl();
#ifdef __DAV_CUBE__
    set_ctrl(sbitset0(ctrl, 51));
    vocab::project(arg(a, draft_arg::Selected), arg(a, draft_arg::Weight), tile);
    give_result<vocab::Columns, 8, 0>(sampled::Base, 0);
    set_intra_block(PIPE_FIX, 6);
    pipe_barrier(PIPE_ALL);
    next::run<draft_arg::Rank - draft_arg::Selected>(a + draft_arg::Selected, tile);
#else
    sampled::draw(a, tile, get_sub_block_id(a));
#endif
    pipe_barrier(PIPE_ALL);
    set_ctrl(ctrl);
}
