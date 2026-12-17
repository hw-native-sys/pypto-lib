// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
// No tensor payloads are embedded in the descriptor table. All offsets
// are in the original tensor's units. One row holds one PyPTO operation.
namespace q8frame {
constexpr int Slots = 48, Ops = 19, Steps = 8, Extended = 43;
constexpr int Layers = Extended;
constexpr bool starts_at_exchange(int layer) {
    switch (layer) {
    case 0:
    case 1:
    case 2:
    case 8:
    case 14:
    case 20:
    case 24:
    case 28:
    case 32:
    case 36:
    case 40:
    case 41:
    case 42:
        return true;
    default:
        return false;
    }
}
constexpr bool index_prologue(int layer, int op) {
    const bool indexed = layer == 2 || layer == 8 || layer == 20 || layer == 24 || layer == 28 ||
                         layer == 32 || layer == 36;
    return indexed && (op == 0 || op == 1 || op == 2 || op == 4 || op == 6 || op == 7);
}
constexpr int RowWords = Slots * Ops;
constexpr int LayerWords = RowWords;
constexpr int StepWords = Layers * LayerWords;
constexpr int Header = 64;
constexpr int Words = Header + Steps * StepWords;

constexpr unsigned long long Magic = 0x47524f5550513801ULL;
constexpr unsigned long long OpMagic = 0x716c310000000000ULL;
} // namespace q8frame
