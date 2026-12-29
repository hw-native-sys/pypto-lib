#pragma once

#include <stdint.h>
#include "indexer_if.hpp"
#include "mla_local_contract.hpp"

namespace dsv41_k7::select {
// A compressed source layer publishes keys before the optional B1 ratio-four
// indexer scores them. A source without a Lightning Indexer uses only the
// native source publication packet.
struct SourceStage {
    uint64_t publication;
    uint64_t lightning;
};
static_assert(sizeof(SourceStage) == 16);

using CausalMask = uint8_t;
inline constexpr CausalMask kAllRows = 0xff;

struct SharedPrefix {
    uint32_t length;

#if defined(__CCE_AICORE__)
    __aicore__
#endif
    constexpr CausalMask visible_rows(uint32_t key) const
    {
        if (key < length) return kAllRows;
        const auto row = key - length;
        return row < kStepRows ? static_cast<CausalMask>(kAllRows << row) : 0;
    }
};
static_assert(SharedPrefix{16000}.visible_rows(16000) == 0xff);
static_assert(SharedPrefix{16000}.visible_rows(16007) == 0x80);
}  // namespace dsv41_k7::select
