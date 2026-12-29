// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// TP8 sharded target verification and rejection sampling. Launch 64 AIVs with sync_start.
#include "dspark_width.hpp"
#include "mega_tp8_args.hpp"

#if defined(__DAV_VEC__)
namespace {
using namespace pto;
enum Arg {
    SHARD, ACTIVE_WIDTHS, ROW_PROPOSALS, PROPOSAL_STATE, TEMPERATURES, TOP_KS, TOP_PS,
    SEEDS, POSITIONS, WINDOW, SIGNAL, LOGITS_OUT, WORKSPACE, DECISIONS, HANDLED, WIN_CTX, SIG_CTX, RANK
};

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

constexpr int ROWS = dspark::WIDTH + 1;
constexpr uint32_t ACCEPT_STREAM = 0x3569B3A9u;
constexpr uint32_t CORRECTION_STREAM = 0x7114A26Du;
constexpr uint32_t TARGET_STREAM = 0x5823A79Du;

constexpr int LANE_TILE = SHARD_SIZE / LANES;
constexpr int MASS_TILE = 8 * SAMPLE_TILE;
static_assert(LANE_TILE == 2020 && SUBS == 505);

struct Decision {
    float maximum;
    float normalizer;
    int32_t token;
    int32_t flag;
    int32_t needs_sample;
    int32_t pad[123];
};

struct Scratch {
    uint64_t lanes[ROWS][LANES];
    float parts[ROWS][512];
    Decision rows[ROWS];
};
static_assert(sizeof(Scratch) + 511 <= 262144);

struct PairRow {
    uint64_t rows[8];
};

struct Mailboxes {
    PairRow maxima[TP];
    PairRow sums[TP];
    float masses[ROWS][TP][MASS_STRIDE];
    float winning[ROWS][SAMPLE_TILE];
    uint32_t tokens[ROWS][16];
};
static_assert(sizeof(Mailboxes) <= 16 * VOCAB * sizeof(BF));

// UB bank zero also stages full-shard transfers on the filtered path.
constexpr int INPUT = 0;
constexpr int SCORES = 32768;
constexpr int WEIGHTS = 49152;
constexpr int AUX = 57344;
constexpr int PARTIAL = 65536;
static_assert(SHARD_SIZE * sizeof(BF) <= SCORES && SCORES + SHARD_SIZE / 5 * sizeof(float) <= WEIGHTS);
static_assert(MASS_TILE * sizeof(float) <= WEIGHTS - SCORES && MASS_TILE * sizeof(float) <= AUX - WEIGHTS);
static_assert(AUX + MASS_TILE * sizeof(float) <= PARTIAL && PARTIAL + 256 <= 240 * 1024);

__aicore__ inline void exchange(Args args, int worker, int live) {
    int rank = static_cast<int>(args[RANK]);
    auto window = tensor_data<BF>(args, WINDOW);
    // Reserve one worker per (destination, row), including the local destination.
    static_assert(TP * ROWS <= 64);
    const int sends = (TP - 1) * live;
    if (worker < TP * live) {
        bool remote = worker < sends;
        int row = remote ? worker % live : worker - sends;
        ND<BF, 1, SHARD_SIZE> src(tensor_data<BF>(args, SHARD) + row * SHARD_SIZE);
        Vec<BF, 1, SHARD_SIZE> stage;
        TASSIGN(stage, INPUT);
        int offset = row * VOCAB + rank * SHARD_SIZE;
        if (remote) {
            int index = worker / live;
            int peer = index >= rank ? index + 1 : index;
            ND<BF, 1, SHARD_SIZE> dst(peer_address(window, args[WIN_CTX], peer) + offset);
            pto::comm::TPUT(dst, src, stage);
            stores_ready();
            notify(args, 0, peer);
        } else {
            ND<BF, 1, SHARD_SIZE> dst(window + offset);
            TLOAD(stage, src);
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            TSTORE(dst, stage);
        }
    }
    fence();
    wait_peers(args, 0, live);
    sync_vec();
}

__aicore__ inline bool needs_filter(Args args, int live) {
    // Each immutable parameter array fits in one aligned 32-byte block.
    auto temperatures = tensor_data<float>(args, TEMPERATURES);
    auto top_ks = tensor_data<int32_t>(args, TOP_KS);
    auto top_ps = tensor_data<float>(args, TOP_PS);
    flush_line(temperatures);
    flush_line(top_ks);
    flush_line(top_ps);
    for (int row = 0; row < live; ++row) {
        if (filtered(temperatures[row], top_ks[row], top_ps[row]))
            return true;
    }
    return false;
}

template <int N>
using Scores = Tile<TileType::Vec, float, 1, (N + 63) / 64 * 64, BLayout::RowMajor, 1, N>;

template <int N>
__aicore__ inline void convert(__gm__ BF* src, Scores<N>& scores) {
    // Load exactly N elements and pad only the UB strides.
    Tile<TileType::Vec, BF, 1, (N + 15) / 16 * 16, BLayout::RowMajor, 1, N> raw;
    ND<BF, 1, N> gm(src);
    TASSIGN(raw, INPUT);
    TLOAD(raw, gm);
    loaded();
    TASSIGN(scores, SCORES);
    TCVT(scores, raw, RoundMode::CAST_ROUND, SaturationMode::OFF);
}

__aicore__ inline void unpack(Args args, int worker, int live) {
    constexpr int WIDTH = SHARD_SIZE / 5;
    for (int start = worker * WIDTH; start < live * VOCAB; start += 64 * WIDTH) {
        Scores<WIDTH> scores;
        convert<WIDTH>(tensor_data<BF>(args, WINDOW) + start, scores);
        ND<float, 1, WIDTH> dst(tensor_data<float>(args, LOGITS_OUT) + start);
        computed();
        TSTORE(dst, scores);
        pipe_barrier(PIPE_ALL);
    }
}

__aicore__ inline uint64_t lane_max(__gm__ BF* logits, int base) {
    Scores<LANE_TILE> scores;
    convert<LANE_TILE>(logits, scores);
    Row<8> result;
    Vec<int32_t, 1, 8> ids;
    TASSIGN(result, PARTIAL);
    TASSIGN(ids, PARTIAL);
    firstMaxVF<decltype(scores), decltype(result)>(result.data(), scores.data(), LANE_TILE, base);
    scalar_ready();
    return pack_pair(result.GetValue(0), ids.GetValue(1));
}

// Lanes and ranks are contiguous in token order. Keep the first maximum on ties.
__aicore__ inline uint64_t reduce_max(__gm__ uint64_t* slots, int stride = 1) {
    uint64_t best = ld_dev(slots, 0);
    for (int i = 1; i < TP; ++i) {
        uint64_t pair = ld_dev(slots + i * stride, 0);
        if (high_float(pair) > high_float(best))
            best = pair;
    }
    return best;
}

__aicore__ inline uint64_t reduce_sum(__gm__ uint64_t* slots, int stride = 1) {
    float sum = 0.0f;
    uint32_t target = 0;
    for (int i = 0; i < TP; ++i) {
        uint64_t pair = ld_dev(slots + i * stride, 0);
        sum = sum + high_float(pair);
        // Only the lane or rank containing the proposal contributes nonzero low bits.
        target |= static_cast<uint32_t>(pair);
    }
    return pack_pair(sum, target);
}

template <bool Max>
__aicore__ inline void exchange_pairs(Args args, __gm__ Scratch* scratch, __gm__ PairRow* ranks,
                                      int worker, int rank, int live) {
    auto temps = tensor_data<float>(args, TEMPERATURES);
    sync_vec();
    if (worker < live && (Max || temps[worker] >= EPS)) {
        auto lanes = scratch->lanes[worker];
        st_dev(Max ? reduce_max(lanes) : reduce_sum(lanes), &ranks[rank].rows[worker], 0);
    }
    sync_vec();
    if (worker < TP - 1) {
        int peer = worker >= rank ? worker + 1 : worker;
        put<16>(reinterpret_cast<__gm__ float*>(ranks[rank].rows), args[WIN_CTX], peer);
        stores_ready();
        notify(args, Max ? 0 : 1, peer);
    }
    if (worker < live)
        wait_peers(args, Max ? 0 : 1);
}

template <class T>
__aicore__ inline void exponentiate(T& scores, T& weights, float maximum, float temp) {
    TASSIGN(weights, WEIGHTS);
    TSUBS(weights, scores, maximum);
    TDIVS(scores, weights, temp);
    TEXP(weights, scores);
}

__aicore__ inline uint64_t partial_sum(Args args, __gm__ BF* logits, int base, int row, float maximum) {
    Scores<LANE_TILE> scores, weights;
    convert<LANE_TILE>(logits, scores);
    exponentiate(scores, weights, maximum, tensor_data<float>(args, TEMPERATURES)[row]);
    Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, 1> partial;
    TASSIGN(partial, PARTIAL);
    TROWSUM(partial, weights, scores);
    auto proposal = tensor_data<int32_t>(args, ROW_PROPOSALS) + row * 8;
    flush_line(proposal);
    int offset = proposal[1] >= 0 ? proposal[0] - base : -1;
    scalar_ready();
    float target = 0.0f;
    if (offset >= 0 && offset < LANE_TILE)
        target = weights.GetValue(offset);
    return pack_pair(partial.GetValue(0), __builtin_bit_cast(uint32_t, target));
}

__aicore__ inline __gm__ float* draft_row(Args args, __gm__ int32_t* proposal) {
    // Batch one has only slot zero. The offset already includes the state header.
    auto state = tensor_data<int32_t>(args, PROPOSAL_STATE);
    return reinterpret_cast<__gm__ float*>(state + proposal[1] * (16 + dspark::WIDTH * VOCAB) + proposal[2]);
}

__aicore__ inline float draw(Args args, int row, uint32_t stream) {
    return uniform(fresh(tensor_data<int32_t>(args, SEEDS) + row),
                   fresh(tensor_data<int32_t>(args, POSITIONS) + row), stream);
}

__aicore__ inline void finish_max(Args args, __gm__ Decision* result, int row, uint64_t best) {
    result->maximum = high_float(best);
    result->token = static_cast<int32_t>(best);
    result->needs_sample = 0;
    result->flag = 0;
    if (!(tensor_data<float>(args, TEMPERATURES)[row] >= EPS)) {
        auto proposal = tensor_data<int32_t>(args, ROW_PROPOSALS) + row * 8;
        flush_line(proposal);
        if (proposal[1] >= 0)
            result->flag = result->token == proposal[0] ? 1 : -1;
    }
    flush_line(result);
}

__aicore__ inline void accept(Args args, __gm__ Decision* result, int row, uint64_t sums) {
    auto proposal = tensor_data<int32_t>(args, ROW_PROPOSALS) + row * 8;
    flush_line(result);
    flush_line(proposal);
    float norm = high_float(sums);
    result->normalizer = norm;
    if (proposal[1] >= 0) {
        int token = proposal[0];
        float target = __builtin_bit_cast(float, static_cast<uint32_t>(sums));
        // A compact proposal has unit probability at its token and no dense row.
        float draft_scaled = proposal[2] < 0 ? norm : norm * fresh(draft_row(args, proposal) + token);
        float threshold = draw(args, row, ACCEPT_STREAM) * draft_scaled;
        if (threshold < target) {
            result->token = token;
            result->flag = 1;
            flush_line(result);
            return;
        }
        result->flag = -1;
    }
    result->needs_sample = 1;
    flush_line(result);
}

using Dims = Shape<1, 1, 1, 1, -1>;
template <int N>
using Steps = pto::Stride<N, N, N, N, 1>;
template <class T, int N>
using Fragment = Tile<TileType::Vec, T, 1, N, BLayout::RowMajor, 1, -1>;

// start is global. Each fragment is contained entirely in the local shard.
template <int N>
__aicore__ inline void sample_weights(Args args, __gm__ Decision* result, int row, int start,
                                     int n, Fragment<float, N>& weights) {
    auto logits = tensor_data<BF>(args, SHARD) + row * SHARD_SIZE + start % SHARD_SIZE;
    Dims dims(1, 1, 1, 1, n);
    GlobalTensor<BF, Dims, Steps<N>> src(logits, dims, Steps<N>());
    Fragment<BF, N> raw(n);
    Fragment<float, N> scores(n), draft(n);
    TASSIGN(raw, INPUT);
    TASSIGN(scores, SCORES);
    TASSIGN(draft, AUX);
    TLOAD(raw, src);
    if (result->flag < 0) {
        auto proposal = tensor_data<int32_t>(args, ROW_PROPOSALS) + row * 8;
        flush_line(proposal);
        if (proposal[2] < 0) {
            TEXPANDS(draft, 0.0f);
            const int offset = proposal[0] - start;
            if (offset >= 0 && offset < n) {
                scalar_ready();
                draft.SetValue(offset, 1.0f);
                set_flag(PIPE_S, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
            }
        } else {
            GlobalTensor<float, Dims, Steps<N>> gm(draft_row(args, proposal) + start, dims, Steps<N>());
            TLOAD(draft, gm);
        }
    }
    loaded();
    TCVT(scores, raw, RoundMode::CAST_ROUND, SaturationMode::OFF);
    exponentiate(scores, weights, result->maximum, tensor_data<float>(args, TEMPERATURES)[row]);
    if (result->flag < 0) {
        TMULS(scores, draft, result->normalizer);
        TSUB(draft, weights, scores);
        TMAXS(weights, draft, 0.0f);
    }
}

__aicore__ inline void block_masses(Args args, __gm__ Scratch* scratch, int row, int lane, int rank) {
    int offset = lane * MASS_TILE;
    int n = lane == LANES - 1 ? SHARD_SIZE - offset : MASS_TILE;
    Fragment<float, MASS_TILE> weights(n);
    sample_weights<MASS_TILE>(args, &scratch->rows[row], row, rank * SHARD_SIZE + offset, n, weights);
    Tile<TileType::Vec, float, 64, 32, BLayout::RowMajor, -1, 32> grid(n / 32), tmp(n / 32);
    Tile<TileType::Vec, float, 64, 1, BLayout::ColMajor, -1, 1> parts(n / 32);
    Row<64> line;
    TASSIGN(grid, WEIGHTS);
    TASSIGN(tmp, SCORES);
    TASSIGN(parts, PARTIAL);
    TASSIGN(line, PARTIAL);
    TROWSUM(parts, grid, tmp);
    ND<float, 1, 64> dst(scratch->parts[row] + offset / 32);
    computed();
    TSTORE(dst, line);
}

// A whole block has one token producer. Split blocks have two disjoint weight producers.
__aicore__ inline void send_winner(Args args, __gm__ Mailboxes* box, __gm__ Decision* result,
                                  int row, int rank, int start, float threshold) {
    int begin = rank * SHARD_SIZE;
    int end = begin + SHARD_SIZE;
    if (start >= end || start + SAMPLE_TILE <= begin)
        return;
    int first = start < begin ? begin : start;
    int last = start + SAMPLE_TILE > end ? end : start + SAMPLE_TILE;
    int n = last - first;
    Fragment<float, SAMPLE_TILE> weights(n);
    sample_weights<SAMPLE_TILE>(args, result, row, first, n, weights);
    if (n == SAMPLE_TILE) {
        Row<SAMPLE_TILE> full;
        TASSIGN(full, WEIGHTS);
        scalar_ready();
        int token = choose_token(full, start, threshold);
        Vec<uint32_t, 1, 16> out;
        TASSIGN(out, PARTIAL);
        out.SetValue(0, static_cast<uint32_t>(token));
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        for (int peer = 0; peer < TP; ++peer) {
            ND<uint32_t, 1, 16> dst(peer_address(box->tokens[row], args[WIN_CTX], peer));
            TSTORE(dst, out);
        }
        stores_ready();
    } else {
        computed();
        for (int peer = 0; peer < TP; ++peer) {
            auto addr = peer_address(box->winning[row] + (first - start), args[WIN_CTX], peer);
            GlobalTensor<float, Dims, Steps<SAMPLE_TILE>> dst(addr, Dims(1, 1, 1, 1, n), Steps<SAMPLE_TILE>());
            TSTORE(dst, weights);
        }
        stores_ready();
    }
}

__aicore__ inline void sample(Args args, __gm__ Scratch* scratch, __gm__ Mailboxes* box,
                             int worker, int live, int rank, int mask) {
    int row = worker / LANES;
    if (row < live && (mask & (1 << row)))
        block_masses(args, scratch, row, worker % LANES, rank);
    sync_vec();
    bool active = worker < live && (mask & (1 << worker));
    if (active)
        pack_masses(scratch->parts[worker], box->masses[worker][rank], rank);
    sync_vec();
    if (worker < TP - 1) {
        int peer = worker >= rank ? worker + 1 : worker;
        for (int r = 0; r < live; ++r) {
            if (mask & (1 << r))
                put<MASS_PAYLOAD>(box->masses[r][rank], args[WIN_CTX], peer);
        }
        stores_ready();
        notify(args, 2, peer);
    }
    int start = 0;
    float threshold = 0.0f;
    if (active) {
        wait_peers(args, 2);
        Row<512> masses;
        reconstruct(box->masses[worker][0], masses);
        auto result = &scratch->rows[worker];
        float u = draw(args, worker, result->flag < 0 ? CORRECTION_STREAM : TARGET_STREAM);
        start = choose_block(masses, u, threshold);
        send_winner(args, box, result, worker, rank, start, threshold);
    }
    sync_vec();
    if (worker < TP - 1)
        notify(args, 3, worker >= rank ? worker + 1 : worker);
    if (active) {
        wait_peers(args, 3);
        int token;
        if (start / SHARD_SIZE == (start + SAMPLE_TILE - 1) / SHARD_SIZE) {
            token = static_cast<int>(ld_dev(box->tokens[worker], 0));
        } else {
            Row<SAMPLE_TILE> weights;
            TASSIGN(weights, WEIGHTS);
            ND<float, 1, SAMPLE_TILE> src(box->winning[worker]);
            TLOAD(weights, src);
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
            token = choose_token(weights, start, threshold);
        }
        scratch->rows[worker].token = token;
        flush_line(&scratch->rows[worker]);
    }
    sync_vec();
}

__aicore__ inline void verify(Args args, int worker, int live) {
    auto base = reinterpret_cast<uint64_t>(tensor_data<uint8_t>(args, WORKSPACE));
    auto scratch = reinterpret_cast<__gm__ Scratch*>((base + 511) & ~uint64_t(511));
    auto box = reinterpret_cast<__gm__ Mailboxes*>(tensor_data<BF>(args, WINDOW));
    auto temps = tensor_data<float>(args, TEMPERATURES);
    int rank = static_cast<int>(args[RANK]);
    int row = worker / LANES;
    int lane = worker % LANES;
    int offset = lane * LANE_TILE;
    int first = rank * SHARD_SIZE + offset;
    auto shard = tensor_data<BF>(args, SHARD);
    if (row < live) {
        auto logits = shard + row * SHARD_SIZE + offset;
        st_dev(lane_max(logits, first), &scratch->lanes[row][lane], 0);
    }
    exchange_pairs<true>(args, scratch, box->maxima, worker, rank, live);
    if (worker < live)
        finish_max(args, &scratch->rows[worker], worker, reduce_max(&box->maxima[0].rows[worker], 8));
    sync_vec();

    bool stochastic = false;
    for (int r = 0; r < live; ++r)
        stochastic |= temps[r] >= EPS;
    if (stochastic) {
        if (row < live && temps[row] >= EPS) {
            auto logits = shard + row * SHARD_SIZE + offset;
            float maximum = fresh(&scratch->rows[row].maximum);
            st_dev(partial_sum(args, logits, first, row, maximum), &scratch->lanes[row][lane], 0);
        }
        exchange_pairs<false>(args, scratch, box->sums, worker, rank, live);
        if (worker < live && temps[worker] >= EPS)
            accept(args, &scratch->rows[worker], worker, reduce_sum(&box->sums[0].rows[worker], 8));
        sync_vec();

        int mask = 0;
        for (int r = 0; r < live; ++r)
            mask |= fresh(&scratch->rows[r].needs_sample) << r;
        if (mask)
            sample(args, scratch, box, worker, live, rank, mask);
    }

    if (worker == 0) {
        auto decisions = tensor_data<int32_t>(args, DECISIONS);
        for (int r = 0; r < live; ++r) {
            flush_line(&scratch->rows[r]);
            decisions[r * 8] = scratch->rows[r].token;
            decisions[r * 8 + 1] = scratch->rows[r].flag;
            for (int i = 2; i < 8; ++i)
                decisions[r * 8 + i] = 0;
            flush_line(decisions + r * 8);
        }
        publish_handled(args, 1);
    }
}
} // namespace
#endif

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
#if defined(__DAV_VEC__)
    set_atomic_none();
    set_mask_norm();
    set_vector_mask(-1, -1);
    int worker = get_block_idx(args);
    int width = fresh(tensor_data<int32_t>(args, ACTIVE_WIDTHS));
    int live = width < 1 ? 1 : (width > ROWS ? ROWS : width);
    if (needs_filter(args, live)) {
        exchange(args, worker, live);
        unpack(args, worker, live);
        sync_vec();
        if (worker == 0)
            publish_handled(args, 0);
        return;
    }
    verify(args, worker, live);
    pipe_barrier(PIPE_ALL);
#endif
}
