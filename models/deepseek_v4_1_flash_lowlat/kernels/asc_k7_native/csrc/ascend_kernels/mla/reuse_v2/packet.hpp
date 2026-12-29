// Copyright (c) PyPTO Contributors.
#pragma once
#include <stdint.h>

namespace dsv41_k7::runtime::reuse_v2 {
// No Tensor walks in the persistent loop. These are addresses, never
// captured activation values. Only immutable weights are rearranged.
struct alignas(64) Frame {
    uint64_t address[48];
    uint64_t coeff, ring, ready, trace, layer, ordered, request, activation;
};
// Original TargetLayer remains at offset zero for shared dispatch and H1.
struct alignas(64) Layer {
    uint64_t target[16];
    Frame frame;
};
// The active M8 FP32 numerators occupy the first 2688 KiB. One
// immutable Source segment per V lane occupies the final 1280 KiB.
struct Ordered {
    static constexpr int width = 320, count = 64, lanes = 64;
    static constexpr int bytes = count * width, size = bytes * lanes;
    static constexpr int end = 4 * 1024 * 1024, base = end - size;
    static_assert(8 * 21 * 8 * 512 * 4 <= base && base % 65536 == 0);
};
static_assert(sizeof(Frame) == 448);

// All records are activation dependent. The storage is private to a
// rank, with a new set of writers for every invocation.
struct Delivery {
    static constexpr int QRow = 1344, HRow = 544, Tile = 512, Guard = 512;
    static constexpr int QCopies = 8, HCopies = 8, LCopies = 8;
    static constexpr int QStride = 8 * QRow + Guard, HStride = 64 * HRow + Guard, LStride = 32 * Tile + Guard;
    static constexpr int Query = 0, Head = QCopies * QStride, Latent = Head + HCopies * HStride;
    static constexpr int Bytes = Latent + LCopies * LStride;
    static_assert(8 * QCopies == 64 && 8 * HCopies == 64);
    static_assert((QStride | HStride | LStride) % 512 == 0);
    static_assert(QRow == 1280 + 64 && HRow == 512 + 32 && Tile == 16 * 32);
};

struct Bank {
    static constexpr int qa = 64 * 5280;
    static constexpr int qb = 128 * 1320;
    static constexpr int oa = 32 * 4224, ob = 160 * 1056, full = oa + ob;
    static constexpr int bytes = 28 * qa + 32 * qb + 32 * full;
    static_assert(full == 304128 && oa == 135168);
};
static_assert(Bank::bytes == 24600576);
} // namespace dsv41_k7::runtime::reuse_v2
