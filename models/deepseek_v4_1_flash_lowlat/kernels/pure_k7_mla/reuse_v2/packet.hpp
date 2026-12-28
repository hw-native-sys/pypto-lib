// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
// Adapted from pure-asc-k7 5faba80. One offline bank per rank and
// layer, plus eight independent consumer groups for each activation.
namespace reuse_v2 {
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

constexpr int GainBytes = 4 * 512 * 2;
static_assert(Bank::bytes % 1024 == 0 && Delivery::Bytes == 507904);
} // namespace reuse_v2
