// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.


#include <cassert>
#include <limits>
#include <random>

#include <pto/pto-inst.hpp>
#include "pypto_direct_prepare_embedding.hpp"
#include "pypto_direct_prepare_target_squares.hpp"
#include "pypto_direct_confidence_exp_plus_one.hpp"
#include "pypto_direct_promote_compressed_row.hpp"
#include "pypto_direct_hc_stream_squares.hpp"
#include "pypto_direct_hc_projection_sum.hpp"
#include "pypto_direct_vocab_rank_fold.hpp"
#include "pypto_direct_lm_head_rms.hpp"
#include "pypto_direct_engram_hidden_squares.hpp"
#include "pypto_direct_engram_gate_denominator.hpp"
#include "pypto_direct_engram_residual.hpp"
#include "pypto_direct_draft_context_rms.hpp"
#include "pypto_direct_draft_context_gather.hpp"
#include "pypto_direct_engram_weighted_dot.hpp"
#include "pypto_direct_markov_tile_fold.hpp"
#include "pypto_direct_hc_prepare_first.hpp"
#include "pypto_direct_hc_prepare_next.hpp"
#include "pypto_direct_vocab_cube_mad.hpp"
#include "pypto_direct_source_cube_mad.hpp"
#include "pypto_direct_hc_linear_mad.hpp"
#include "pypto_direct_source_score_factors.hpp"
#include "pypto_direct_source_latent_squares.hpp"
#include "pypto_direct_source_index_squares.hpp"
#include "pypto_direct_source_latent_normalize.hpp"
#include "pypto_direct_source_index_normalize.hpp"
#include "pypto_direct_markov_tail16.hpp"
#include "pypto_direct_markov_tail32.hpp"
#include "pypto_direct_markov_predecessor_copy.hpp"
#include "pypto_direct_draft_embedding_publish.hpp"

namespace {
constexpr int Width = 5120;
constexpr int Lanes = 64;
constexpr int Stats = 32;

float reduce_lanes(RegTensor<float> partial)
{
    RegTensor<float> total;
    vcadd(total, partial, pset_b32(PAT_ALL), MODE_ZEROING);
    return total[0];
}

template <int Rows>
void check_prepare(std::mt19937 &random)
{
    alignas(64) std::array<bfloat16_t, (30720 + Stats * sizeof(float)) / sizeof(bfloat16_t)> ub{};
    auto *wide = reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(ub.data()) + 10240);
    auto *stats = reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(ub.data()) + 30720);
    for (int row = 0; row < Rows; ++row) {
        for (int i = 0; i < Width; ++i) {
            const uint16_t sign = (random() & 1) << 15;
            if (row == 0) ub[i] = sign;
            else if (row == 1 && i % 31 == 0) ub[i] = sign | 0x7f80;
            else if (row == 2) ub[i] = 0x3f80;
            else ub[i] = sign | ((112 + random() % 27) << 7) | (random() % 128);
        }
        std::array<float, Width> expected;
        RegTensor<float> partial{};
        // Same ordered per-lane work as the native TCVT and square accumulation.
        for (int column = 0; column < Width; ++column) {
            const float value = widen(ub[column]);
            expected[column] = value;
            partial[column % Lanes] += value * value;
        }
        std::array<float, Stats> expected_stats{};
        expected_stats[0] = reduce_lanes(partial);

        pypto_direct::prepare_embedding(ub.data());
        assert(std::memcmp(wide, expected.data(), sizeof(expected)) == 0);
        assert(std::memcmp(stats, expected_stats.data(), sizeof(expected_stats)) == 0);

        std::array<float, Lanes + Stats + 1> target{};
        std::memcpy(target.data(), partial.data(), sizeof(partial));
        target.back() = 42.0f;
        pypto_direct::prepare_target_squares(target.data());
        assert(std::memcmp(target.data() + Lanes, expected_stats.data(), sizeof(expected_stats)) == 0);
        assert(target.back() == 42.0f);
    }
}

void check_confidence()
{
    std::array<float, Lanes> values;
    values.fill(std::numeric_limits<float>::signaling_NaN());
    const auto inf = std::numeric_limits<float>::infinity();
    const std::array<float, 8> samples{0.0f, -0.0f, inf, -inf, 1.0f, -1.0f, 1.0f, -80.0f};
    std::memcpy(values.data(), samples.data(), sizeof(samples));
    auto expected = values;
    for (unsigned i = 0; i < samples.size(); ++i) expected[i] = std::exp(samples[i]) + 1.0f;
    pypto_direct::confidence_exp_plus_one(values.data());
    assert(std::memcmp(values.data(), expected.data(), sizeof(values)) == 0);
}

void check_promote(std::mt19937 &random)
{
    std::array<uint8_t, 704> data;
    for (const unsigned offset : {0, 32, 352}) {
        for (auto &byte : data) byte = random();
        auto expected = data;
        std::memmove(expected.data() + offset, expected.data() + 16, 320);
        events.clear();
        pypto_direct::promote_compressed_row(data.data() + 16, data.data() + offset);
        assert(data == expected);
        const std::vector<int> reference{400, 1, 101, 500, 10, 110};
        assert(events == reference);
    }
}

float sample(std::mt19937 &random)
{
    return static_cast<float>(static_cast<int32_t>(random() & 0xffff) - 32768) / 32768.0f;
}

void check_hc(std::mt19937 &random)
{
    std::array<float, 1056> input;
    for (auto &x : input) x = sample(random);
    input[521] = -0.0f;
    RegTensor<float> partial;
    for (int lane = 0; lane < Lanes; ++lane) {
        float low = 0.0f, high = 0.0f;
        for (int block = 0; block < 8; ++block) {
            const float a = input[128 * block + lane];
            const float b = input[128 * block + lane + 64];
            low = std::fma(a, a, low);
            high = std::fma(b, b, high);
        }
        partial[lane] = low + high;
    }
    const auto total = reduce_lanes(partial);
    std::array<float, 8> output;
    output.fill(-42.0f);
    pypto_direct::hc_stream_squares(input.data(), output.data());
    assert(std::memcmp(&output[0], &total, sizeof(total)) == 0);
    assert(std::all_of(output.begin() + 1, output.end(), [](float x) { return x == -42.0f; }));

    for (int splits : {1, 2, 7, 32}) {
        std::array<float, Lanes> projected, expected;
        projected.fill(-42.0f);
        expected = projected;
        for (int lane = 0; lane < 32; ++lane) {
            expected[lane] = input[lane];
            for (int split = 1; split < splits; ++split) expected[lane] += input[split * 32 + lane];
        }
        events.clear();
        pypto_direct::hc_projection_sum(input.data(), projected.data(), splits - 1);
        assert(std::memcmp(projected.data(), expected.data(), sizeof(expected)) == 0);
        assert(events == std::vector<int>{600});
    }

    std::array<float, Width> streams;
    std::array<float, 8> mix;
    for (auto &x : mix) x = sample(random);
    partial.fill(-42.0f);
    RegTensor<float> expected_sums{};
    for (int chunk = 0; chunk < 4; ++chunk) {
        for (auto &x : streams) x = sample(random);
        std::array<float, 1280> collapsed, expected;
        for (int col = 0; col < 1280; ++col) {
            const float p0 = streams[col] * mix[0];
            const float p1 = streams[1280 + col] * mix[1];
            const float p2 = streams[2560 + col] * mix[2];
            const float p3 = streams[3840 + col] * mix[3];
            expected[col] = (p0 + p1) + (p2 + p3);
            expected_sums[col % Lanes] += expected[col] * expected[col];
        }
        events.clear();
        const auto leaf = chunk == 0 ? pypto_direct::hc_prepare_first : pypto_direct::hc_prepare_next;
        leaf(streams.data(), mix.data(), collapsed.data(), partial.data());
        assert(std::memcmp(collapsed.data(), expected.data(), sizeof(expected)) == 0);
        assert(std::memcmp(partial.data(), expected_sums.data(), sizeof(partial)) == 0);
        assert(events == std::vector<int>{600});
    }
}

template <int Rows>
void check_vocab_and_lm(std::mt19937 &random)
{
    constexpr auto inf = std::numeric_limits<float>::infinity();
    alignas(64) std::array<uint8_t, 640> ub;
    auto *scores = reinterpret_cast<float *>(ub.data());
    auto *ids = reinterpret_cast<int32_t *>(ub.data() + 256);
    auto *score = reinterpret_cast<float *>(ub.data() + 512);
    auto *winner = reinterpret_cast<int32_t *>(ub.data() + 576);
    for (int row = 0; row < Rows; ++row) {
        ub.fill(0x15);
        for (int col = 0; col < Lanes; ++col) {
            scores[col] = row == 0 ? -0.0f : row == 1 ? +0.0f : row == 2 ? -inf : sample(random);
            ids[col] = 129279 - col;
        }
        if (row == 3) scores[2] = scores[62] = inf;
        if (row == 4) scores[2] = +0.0f;
        float best = -inf;
        for (int col = 0; col < Lanes; ++col) best = std::fmax(best, scores[col]);
        int token = INT32_MAX;
        for (int col = 0; col < Lanes; ++col)
            if (scores[col] == best) token = std::min(token, ids[col]);
        pypto_direct::vocab_rank_fold(scores);
        assert(std::memcmp(score, &best, sizeof(best)) == 0);
        assert(*winner == token);
        for (int i = 516; i < 576; ++i) assert(ub[i] == 0x15);
        for (int i = 580; i < 640; ++i) assert(ub[i] == 0x15);

        std::array<float, Lanes> bias;
        float best_with_bias = -inf;
        constexpr int first_id = 129280 - Lanes;
        for (int i = 0; i < Lanes; ++i) {
            bias[i] = row == 0 ? -0.0f : row < 5 ? 0.0f : sample(random);
            best_with_bias = std::fmax(best_with_bias, scores[i] + bias[i]);
        }
        int first = 0;
        while (first < Lanes && (scores[first] + bias[first]) != best_with_bias) ++first;
        pypto_direct::markov_tile_fold(scores, bias.data(), score, winner, first_id);
        assert(std::memcmp(score, &best_with_bias, sizeof(best_with_bias)) == 0);
        assert(*winner == first_id + first);

        std::array<float, Width> values;
        std::array<bfloat16_t, Width> weights, result, expected;
        RegTensor<float> partial{};
        for (int i = 0; i < Width; ++i) {
            values[i] = row == 0 ? -0.0f : sample(random);
            weights[i] = narrow(sample(random));
            partial[i % Lanes] += values[i] * values[i];
        }
        const float eps = row == 1 ? 1.0e-5f : 1.0e-6f;
        const float inverse = 1.0f / std::sqrt(reduce_lanes(partial) * (1.0f / Width) + eps);
        for (int i = 0; i < Width; ++i) expected[i] = narrow((values[i] * inverse) * widen(weights[i]));
        pypto_direct::lm_head_rms(partial.data(), values.data(), weights.data(), result.data(), eps);
        assert(result == expected);
    }
}

void check_engram(std::mt19937 &random)
{
    std::array<float, Width> hidden;
    std::array<float, 128> output, expected{};
    for (int i = 0; i < Width; ++i) {
        hidden[i] = sample(random);
        expected[i % 128] += hidden[i] * hidden[i];
    }
    pypto_direct::engram_hidden_squares(hidden.data(), output.data());
    assert(std::memcmp(output.data(), expected.data(), sizeof(expected)) == 0);

    std::array<float, 640> gain, key, product, expected_product;
    for (size_t i = 0; i < gain.size(); ++i) {
        gain[i] = i == 0 ? -0.0f : sample(random);
        key[i] = widen(narrow(sample(random)));
        expected_product[i] = (hidden[i] * gain[i]) * key[i];
    }
    pypto_direct::engram_weighted_dot(hidden.data(), gain.data(), key.data(), product.data());
    assert(std::memcmp(product.data(), expected_product.data(), sizeof(product)) == 0);

    std::array<float, Lanes> gate_panel;
    gate_panel.fill(42.0f);
    const auto inf = std::numeric_limits<float>::infinity();
    for (int i = 0; i < 16; ++i) gate_panel[i] = i == 0 ? -inf : i == 1 ? inf : sample(random);
    auto expected_gate = gate_panel;
    for (int i = 0; i < 16; ++i) expected_gate[i] = std::exp(expected_gate[i]) + 1.0f;
    pypto_direct::engram_gate_denominator(gate_panel.data());
    assert(std::memcmp(gate_panel.data(), expected_gate.data(), sizeof(expected_gate)) == 0);

    for (float gate : {0.0f, -0.0f, 0.5f, 1.0f}) {
        std::array<float, 640> residual, value, updated;
        for (size_t i = 0; i < updated.size(); ++i) {
            residual[i] = i == 0 ? -0.0f : sample(random);
            value[i] = widen(narrow(sample(random)));
            updated[i] = widen(narrow(value[i] * gate + residual[i]));
        }
        pypto_direct::engram_residual(residual.data(), value.data(), gate);
        assert(std::memcmp(residual.data(), updated.data(), sizeof(updated)) == 0);
    }
}

template <int LiveRows>
void check_draft(std::mt19937 &random)
{
    constexpr int ContextRows = 6, TileRows = 16, Shard = 640;
    std::array<int32_t, TileRows> slots;
    slots.fill(-1);
    for (int row = 0; row < LiveRows; ++row) slots[row] = row;
    slots[1] = -1;
    std::array<bfloat16_t, ContextRows * Width> input;
    std::array<bfloat16_t, Width> gain;
    for (auto &x : input) x = narrow(sample(random));
    for (auto &x : gain) x = narrow(sample(random));
    std::array<bfloat16_t, TileRows * Width> actual, expected{};
    actual.fill(0xffff);
    for (int row = 0; row < TileRows; ++row) {
        if (row < ContextRows && slots[row] >= 0) {
            std::array<float, 8> columns{};
            for (int col = 0; col < Width; ++col) {
                const float x = widen(input[row * Width + col]);
                columns[col % 8] += x * x;
            }
            float sum = 0.0f;
            for (const auto value : columns) sum += value;
            const float inv = 1.0f / std::sqrt(1.0e-6f + sum * (1.0f / Width));
            for (int col = 0; col < Width; ++col) {
                const float x = widen(input[row * Width + col]);
                expected[row * Width + col] = narrow((x * inv) * widen(gain[col]));
            }
        }
        pypto_direct::draft_context_rms(slots.data(), input.data(), gain.data(), actual.data(), row);
    }
    assert(actual == expected);

    std::array<bfloat16_t, ContextRows * Shard> block, wire;
    for (auto &x : block) x = static_cast<bfloat16_t>(random());
    for (int peer = 0; peer < 8; ++peer) {
        const bool owner = peer == 3;
        wire.fill(0x5555);
        input.fill(0xaaaa);
        events.clear();
        pypto_direct::draft_context_gather(block.data(), input.data(), wire.data(), peer * Shard, owner);
        for (int row = 0; row < ContextRows; ++row) {
            for (int col = 0; col < Width; ++col) {
                const auto wanted = col / Shard == peer ? block[row * Shard + col % Shard] : 0xaaaa;
                assert(input[row * Width + col] == wanted);
            }
        }
        for (size_t i = 0; i < wire.size(); ++i) assert(wire[i] == (owner ? block[i] : 0x5555));
        auto expected_events = std::vector<int>{400, 1, 101, 500};
        if (owner) expected_events.push_back(500);
        assert(events == expected_events);
    }
}

template <int Width>
void check_source_normalization(std::mt19937 &random)
{
    std::array<float, Width> x, squares, rounded, expected_squares;
    std::array<bfloat16_t, Width> gain, expected, result{};
    constexpr float inverse = 0.173828125f;
    for (int col = 0; col < Width; ++col) {
        x[col] = col == 0 ? -0.0f : sample(random);
        rounded[col] = widen(narrow(x[col]));
        expected_squares[col] = rounded[col] * rounded[col];
        gain[col] = narrow(sample(random));
        expected[col] = narrow((rounded[col] * inverse) * widen(gain[col]));
    }
    if constexpr (Width == 512) {
        pypto_direct::source_latent_squares(x.data(), squares.data());
        pypto_direct::source_latent_normalize(x.data(), gain.data(), result.data(), inverse);
    } else {
        pypto_direct::source_index_squares(x.data(), squares.data());
        pypto_direct::source_index_normalize(x.data(), gain.data(), result.data(), inverse);
    }
    assert(std::memcmp(x.data(), rounded.data(), sizeof(rounded)) == 0);
    assert(std::memcmp(squares.data(), expected_squares.data(), sizeof(squares)) == 0);
    assert(result == expected);
}

void check_source_factors(std::mt19937 &random)
{
    std::array<float, Lanes> factors;
    for (auto &value : factors) value = sample(random);
    factors[3] = -0.0f;
    factors[17] = std::numeric_limits<float>::infinity();
    auto expected = factors;
    for (int lane = 0; lane < 32; ++lane)
        expected[lane] = widen(narrow(widen(narrow(factors[lane])) * 0.015625f));
    pypto_direct::source_score_factors(factors.data());
    assert(std::memcmp(factors.data(), expected.data(), sizeof(expected)) == 0);
}

template <int Count>
void check_markov_tail(std::mt19937 &random)
{
    const auto inf = std::numeric_limits<float>::infinity();
    constexpr int base = 129280 - Count;
    for (int fixture = 0; fixture < 5; ++fixture) {
        std::array<float, Lanes> score, bias, combined;
        std::array<float, 8> score_out;
        std::array<int32_t, 8> token_out;
        score_out.fill(42.0f);
        token_out.fill(-23);
        float maximum = -inf;
        for (int lane = 0; lane < Lanes; ++lane) {
            bias[lane] = fixture == 0 ? -0.0f : 0.0f;
            if (lane >= Count || (fixture == 3 && (lane == 2 || lane == Count - 1))) score[lane] = inf;
            else if (fixture == 0) score[lane] = -0.0f;
            else if (fixture == 1) score[lane] = +0.0f;
            else if (fixture == 2) score[lane] = -inf;
            else score[lane] = sample(random);
            combined[lane] = score[lane] + bias[lane];
            if (lane < Count) maximum = std::fmax(maximum, combined[lane]);
        }
        const auto token = base + (std::find(combined.begin(), combined.begin() + Count, maximum) - combined.begin());
        const auto fold = Count == 16 ? pypto_direct::markov_tail16 : pypto_direct::markov_tail32;
        fold(score.data(), bias.data(), score_out.data(), token_out.data(), base);
        assert(std::memcmp(&score_out[0], &maximum, sizeof(maximum)) == 0);
        assert(token_out[0] == token);
        for (int lane = 1; lane < 8; ++lane) assert(score_out[lane] == 42.0f && token_out[lane] == -23);
    }
}

void check_draft_publication(std::mt19937 &random)
{
    std::array<float, 4 * Width> residual{};
    std::array<float, Width> collapsed, embedding;
    std::array<float, Stats> sums, expected;
    for (auto &x : embedding) x = sample(random);
    for (auto &x : expected) x = sample(random);
    std::memcpy(pto::ub.data() + 10240, embedding.data(), sizeof(embedding));
    std::memcpy(pto::ub.data() + 30720, expected.data(), sizeof(expected));
    events.clear();
    pypto_direct::draft_embedding_publish(residual.data(), collapsed.data(), sums.data());
    for (int channel = 0; channel < 4; ++channel)
        assert(std::memcmp(residual.data() + channel * Width, embedding.data(), sizeof(embedding)) == 0);
    assert(std::memcmp(collapsed.data(), embedding.data(), sizeof(embedding)) == 0);
    assert(std::memcmp(sums.data(), expected.data(), sizeof(expected)) == 0);
    assert((events == std::vector<int>{41, 141, 500, 500, 500, 500, 500, 500}));

    std::array<bfloat16_t, 256> predecessor, next;
    for (auto &x : predecessor) x = random();
    events.clear();
    pypto_direct::markov_predecessor_copy(predecessor.data(), next.data());
    assert(next == predecessor);
    assert((events == std::vector<int>{400, 1, 101, 500}));
}

template <typename T, int K, int N>
void check_cube(std::mt19937 &random, int rows, int columns)
{
    pto::CubeTile<T, 16, K> a;
    pto::CubeTile<T, K, N> b;
    pto::CubeTile<float, 16, N> acc;
    acc.valid_rows = rows;
    acc.valid_cols = columns;
    acc.values.fill(-17.0f);
    auto expected = acc.values;
    auto fill = [&](auto &panel) {
        for (auto &entry : panel.values) {
            if constexpr (std::is_same_v<T, float>) entry = sample(random);
            else entry = narrow(sample(random));
        }
    };
    for (int step = 0; step < 2; ++step) {
        fill(a);
        fill(b);
        for (int row = 0; row < rows; ++row) {
            for (int col = 0; col < columns; ++col) {
                float dot = step == 0 ? 0.0f : expected[row * N + col];
                for (int k = 0; k < K; ++k)
                    dot = std::fma(pto::mad_operand(a.values[row * K + k]),
                                   pto::mad_operand(b.values[k * N + col]), dot);
                expected[row * N + col] = dot;
            }
        }
        if constexpr (std::is_same_v<T, float>) {
            if (step == 0) pypto_direct::hc_linear_mad<true>(acc, a, b);
            else pypto_direct::hc_linear_mad<false>(acc, a, b);
        } else if constexpr (K == 256) {
            if (step == 0) pypto_direct::source_cube_mad<true>(acc, a, b);
            else pypto_direct::source_cube_mad<false>(acc, a, b);
        } else {
            if (step == 0) pypto_direct::vocab_cube_mad<true>(acc, a, b);
            else pypto_direct::vocab_cube_mad<false>(acc, a, b);
        }
        assert(std::memcmp(acc.values.data(), expected.data(), sizeof(expected)) == 0);
    }
}
}

int main()
{
    std::mt19937 random(2026);
    for (int repeat = 0; repeat < 32; ++repeat) {
        check_prepare<5>(random);
        check_prepare<6>(random);
        check_promote(random);
    }
    check_confidence();
    check_source_factors(random);
    check_source_normalization<512>(random);
    check_source_normalization<128>(random);
    check_markov_tail<16>(random);
    check_markov_tail<32>(random);
    check_draft_publication(random);
    check_cube<bfloat16_t, 128, 128>(random, 16, 128);
    check_cube<bfloat16_t, 128, 32>(random, 16, 32);
    check_cube<bfloat16_t, 256, 64>(random, 16, 64);
    check_cube<bfloat16_t, 256, 16>(random, 16, 16);
    check_cube<float, 64, 32>(random, 6, 24);
    for (int repeat = 0; repeat < 8; ++repeat) {
        check_hc(random);
        check_vocab_and_lm<5>(random);
        check_vocab_and_lm<6>(random);
        check_engram(random);
        check_draft<5>(random);
        check_draft<6>(random);
    }
}
