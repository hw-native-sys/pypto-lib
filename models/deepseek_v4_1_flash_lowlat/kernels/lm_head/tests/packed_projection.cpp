// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Standalone CPU test. Build with c++ -O2 -std=c++17 packed_projection.cpp.
#include "../projection_plan.hpp"
#include "../winner_key.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>

#define __aicore__
#include "../acceptance.hpp"
#undef __aicore__

namespace {
using namespace head_projection;

uint64_t tagged(int id, float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return head_vote::greedy_key((uint64_t{bits} << 32) | id) | head_vote::Valid;
}

void layout(bool target) {
    std::array<int, Vocabulary> seen{};
    std::array<int, 24> context{};
    for (int c = 0; c < Clusters; ++c) {
        if (kv_panel(c) >= 0) ++context.at(kv_panel(c));
        std::array<int, Depth> pending{};
        for (int i = 0; i < Depth; ++i) pending[i] = i;
        int count = tiles(target, c);
        for (int t = 0; t < count; ++t) {
            const auto panel = slice(target, c, t);
            if (!target) assert(panel.col == first_col(c) + t * Columns);
            for (int col = panel.col; col < panel.col + panel.width; ++col) ++seen.at(col);
            for (int k = 0; k < Steps; ++k) {
                int& slot = pending.at(k % Depth);
                assert(slot == t * Steps + k);
                slot = slot + Depth < count * Steps ? slot + Depth : -1;
                for (int n = 0; n < panel.width; n += 16) {
                    const int slab = nz_offset(panel.col, k * Panel) + n * Hidden;
                    for (int i : {0, 15, 16, 127, 128, 255}) {
                        const int row = k * Panel + i;
                        const int nz = ((panel.col + n) / 16 * (Hidden / 16) + row / 16) * 256;
                        assert(slab + i * 16 == nz + (row % 16) * 16);
                    }
                }
            }
        }
        for (int live : pending) assert(live == -1);
    }
    for (int hits : seen) assert(hits == 1);
    for (int hits : context) assert(hits == 1);
    assert(slice(true, 0, 3).col == Vocabulary - 32 && slice(true, 0, 3).width == 32);
}

// Scores are exactly representable as BF16. Independent dense and
// tiled elections use the preceding token for each new Markov row.
float score(int id, int row, int previous) {
    const float lm = ((id * 37 + row * 19) % 251 - 125) * 0.125f;
    const float bias = ((id * 17 + previous) % 127 - 63) * 0.03125f;
    return row ? lm + bias : (id % 2 ? -0.0f : 0.0f);
}

void elections(bool target) {
    int dense = 284, packed = dense;
    for (int row = 0; row < (target ? 8 : 7); ++row) {
        float best = -std::numeric_limits<float>::infinity();
        int expected = -1;
        for (int id = 0; id < 8 * Vocabulary; ++id) {
            const float value = score(id, row, dense);
            if (value > best) {
                expected = id;
                best = value;
            }
        }
        std::array<uint64_t, 8> slots{};
        for (int rank = 7; rank >= 0; --rank) {
            uint64_t local = 0;
            for (int c = Clusters - 1; c >= 0; --c) {
                uint64_t winner = 0;
                for (int t = 0; t < tiles(target, c); ++t) {
                    const auto panel = slice(target, c, t);
                    for (int col = 0; col < panel.width; ++col) {
                        const int id = rank * Vocabulary + panel.col + col;
                        winner = std::max(winner, tagged(id, score(id, row, packed)));
                    }
                }
                local = std::max(local, winner);
            }
            slots[rank] = local;
        }
        for (int receiver = 0; receiver < 8; ++receiver) {
            uint64_t winner = 0;
            for (int j = 0; j < 8; ++j) {
                const uint64_t word = slots[receiver ^ j];
                assert(word & head_vote::Valid);
                winner = std::max(winner, word);
            }
            packed = ~uint32_t(winner) & ~head_vote::Valid;
            assert(packed == expected);
        }
        dense = expected;
    }
}
} // namespace

int main() {
    for (bool target : {false, true}) {
        layout(target);
        elections(target);
    }
    for (unsigned matched = 0; matched <= 7; ++matched) {
        for (unsigned eos = 0; eos <= 8; ++eos) {
            const unsigned mask = (1u << matched) - 1;
            const auto verified = tap_schedule::prefix(0, 8, 1, 1, 1, 7, 16384, 32768, 0, mask, 1u << eos);
            const auto forced = tap_schedule::prefix(0, 8, 1, 1, 1, 7, 16384, 32768, 5, mask, 1u << eos);
            assert(verified.rows == int(std::min(matched, eos)) + 1);
            assert(verified.first == (eos <= matched ? 0 : 16384 + verified.rows));
            assert(forced.rows == 6 && forced.first == 16390);
        }
    }
    std::cout << "Packed NZ offsets, five-slot ownership, TP8 elections and EOS passed\n";
}
