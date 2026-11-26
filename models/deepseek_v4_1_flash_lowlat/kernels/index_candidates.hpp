// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once

#include "phase2_codec.hpp"

namespace dsv41 {
struct IndexPair {
    int id;
    int score;
};

__aicore__ inline IndexPair read_pair(__gm__ IndexPair* base, int i)
{
    return IndexPair{base[i].id, base[i].score};
}

__aicore__ inline void write_pair(__gm__ IndexPair* base, int i, IndexPair value)
{
    base[i].id = value.id;
    base[i].score = value.score;
}

__aicore__ inline bool worse(IndexPair a, IndexPair b)
{
    float x = bf16_value(a.score);
    float y = bf16_value(b.score);
    return x < y || (x == y && a.id > b.id);
}

__aicore__ inline void sift(__gm__ IndexPair* heap, int count, IndexPair value)
{
    int root = 0;
    while (2 * root + 1 < count) {
        int child = 2 * root + 1;
        IndexPair chosen = read_pair(heap, child);
        if (child + 1 < count && worse(read_pair(heap, child + 1), chosen)) {
            ++child;
            chosen = read_pair(heap, child);
        }
        if (!worse(chosen, value)) break;
        write_pair(heap, root, chosen);
        root = child;
    }
    write_pair(heap, root, value);
}

__aicore__ inline void add_pair(__gm__ IndexPair* heap, int capacity, int& count, IndexPair value)
{
    if (count < capacity) {
        int position = count++;
        while (position > 0) {
            int parent = (position - 1) / 2;
            IndexPair current = read_pair(heap, parent);
            if (!worse(value, current)) break;
            write_pair(heap, position, current);
            position = parent;
        }
        write_pair(heap, position, value);
    } else if (worse(read_pair(heap, 0), value)) {
        sift(heap, count, value);
    }
}

__aicore__ inline void finish_pairs(__gm__ IndexPair* heap, int capacity, int count)
{
    for (int i = count; i < capacity; ++i) {
        write_pair(heap, i, IndexPair{-1, 0xff80});
    }
    flush_row(heap, capacity * sizeof(IndexPair));
}

__aicore__ inline void sort_ids(__gm__ int32_t* ids, int count)
{
    for (int end = count / 2 - 1; end >= 0; --end) {
        int pivot = ids[end];
        int root = end;
        while (2 * root + 1 < count) {
            int child = 2 * root + 1;
            if (child + 1 < count && ids[child + 1] > ids[child]) ++child;
            if (ids[child] <= pivot) break;
            ids[root] = ids[child];
            root = child;
        }
        ids[root] = pivot;
    }
    for (int end = count - 1; end > 0; --end) {
        int pivot = ids[end];
        ids[end] = ids[0];
        int root = 0;
        while (2 * root + 1 < end) {
            int child = 2 * root + 1;
            if (child + 1 < end && ids[child + 1] > ids[child]) ++child;
            if (ids[child] <= pivot) break;
            ids[root] = ids[child];
            root = child;
        }
        ids[root] = pivot;
    }
}
}  // namespace dsv41
