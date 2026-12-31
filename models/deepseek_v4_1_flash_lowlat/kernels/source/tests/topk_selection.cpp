// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Standalone CPU test. Build with c++ -O2 -std=c++17 topk_selection.cpp.
#include "../selection.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

namespace {
using namespace source_task;
using Ids = std::vector<int>;

void check(int n, int warmup, int pattern, int visible) {
    std::mt19937 rng(n * 13 + pattern);
    std::vector<uint16_t> keys(n);
    for (auto& k : keys) {
        k = pattern == 0 ? 0xbf80 : pattern == 1 ? 0x7800 + rng() % 5 : 129 + rng() % 65000;
        if (pattern == 3 && rng() % 8) k = 0;
    }
    uint32_t seed = 0;
    if (n > 4096) seed = (original_bits(keys[0]) | (original_bits(keys[1]) << 16)) ^ n;
    const int pages = (n + 2047) / 2048;
    Ids traversal;
    Ids boundaries{0};
    for (int i = 0; i < pages; ++i) {
        const auto range = scan_page(n, i, warmup, seed);
        for (int j = 0; j < range.count; ++j) traversal.push_back(range.start + j);
        boundaries.push_back(traversal.size());
    }
    Ids inverse(n, -1);
    assert(int(traversal.size()) == n);
    for (int i = 0; i < n; ++i) {
        const int id = traversal[i];
        assert(id >= 0 && id < n && inverse[id] < 0);
        inverse[id] = i;
    }

    // Global descending stable sort, followed by the wire traversal.
    Ids expected = traversal;
    expected.erase(std::remove_if(expected.begin(), expected.end(), [&](int i) { return !keys[i]; }), expected.end());
    std::stable_sort(expected.begin(), expected.end(), [&](int i, int j) { return keys[i] > keys[j]; });
    if (expected.size() > Winners) expected.resize(Winners);
    std::sort(expected.begin(), expected.end(), [&](int i, int j) { return inverse[i] < inverse[j]; });

    // Find the threshold, then keep only the earliest ties in each run.
    auto retain = [&](Ids& ids) {
        std::vector<uint16_t> values;
        for (int i : ids) if (keys[i]) values.push_back(keys[i]);
        uint16_t cutoff = 1;
        if (values.size() >= Winners) {
            auto it = values.end() - Winners;
            std::nth_element(values.begin(), it, values.end());
            cutoff = *it;
        }
        int quota = Winners - std::count_if(values.begin(), values.end(), [&](auto k) { return k > cutoff; });
        Ids kept;
        for (int i : ids) if (keys[i] > cutoff || (keys[i] == cutoff && quota-- > 0)) kept.push_back(i);
        ids.swap(kept);
    };
    Ids merged;
    const int count = runs(visible);
    for (int stripe = 0; stripe < count; ++stripe) {
        const int stop = pages * (stripe + 1) / count;
        Ids leaf;
        for (int start = pages * stripe / count; start < stop; start += WavePages) {
            const int end = std::min(stop, start + WavePages);
            leaf.insert(leaf.end(), traversal.begin() + boundaries[start], traversal.begin() + boundaries[end]);
            retain(leaf);
        }
        merged.insert(merged.end(), leaf.begin(), leaf.end());
    }
    if (count > 1) retain(merged);
    assert(merged == expected);
}
} // namespace

int main() {
    std::array<int, Stripes * MergeRows> leaves{};
    std::array<int, MergeRows> rows{};
    for (int worker = 0; worker < 32; ++worker) {
        const int row = merge_row(worker);
        if (unsigned(row) < MergeRows) ++rows.at(row);
        else for (int lane : {0, 1}) ++leaves.at(leaf_index(worker, lane));
    }
    for (int n : leaves) assert(n == 1);
    for (int n : rows) assert(n == 1);
    for (int warmup : {0, 2}) {
        for (int pattern = 0; pattern < 4; ++pattern) {
            for (int n : {0, 1, 511, 512, 513, 2049, 4097, 8193, 16385, Wave - 1, Wave, Wave + 1})
                check(n, warmup, pattern, Wave + 1);
            for (int context : {8192, 16384, 65536, 262144})
                for (int divisor : {1, 2})
                    for (int delta : {-1, 0, 1, 7})
                        check(context / divisor + delta, warmup, pattern, context / divisor + 7);
        }
    }
    std::cout << "Eight merge owners, 48 leaves and 352 ordered Top-512 cases passed\n";
}
