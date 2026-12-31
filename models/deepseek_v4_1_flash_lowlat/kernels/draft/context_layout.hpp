// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

namespace draft_group {
constexpr int AttentionBytes = 901632;
constexpr int ViewOffset = AttentionBytes + 3 * 16 * 8;
constexpr int EmbeddingRow = 256 + 2 * (82 - 1) * 16;
// Final W2 writes this rank's local slot. The next Markov mailbox
// grant publishes the entire slot to its peer for one invocation.
constexpr int FinalWireRow = 256 + 2 * (88 - 1) * 16;
static_assert(FinalWireRow + 8 <= 3072);
constexpr int ContextProjection = 501760;
constexpr int DigitTable = ContextProjection + 3 * 16 * 512 * 2;
constexpr int DigitBytes = 6 * 256;
// Low word is the first draft position, high word is the accepted context length.
constexpr int AcceptedWindow = DigitTable + DigitBytes;
static_assert(AcceptedWindow % 64 == 0);
} // namespace draft_group
