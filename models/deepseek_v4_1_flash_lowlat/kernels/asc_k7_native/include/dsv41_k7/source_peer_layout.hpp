#pragma once

#include <cstdint>

namespace dsv41_k7::source_peer_layout {
#ifdef __CCE_AICORE__
#define SOURCE_LAYOUT_FN __aicore__ __attribute__((always_inline))
#else
#define SOURCE_LAYOUT_FN
#endif
inline constexpr unsigned kPhaseCount = 8;
inline constexpr unsigned kWorld = 8;
inline constexpr unsigned kWordsPerRank = 32;

SOURCE_LAYOUT_FN constexpr unsigned epoch_bank(uint32_t generation, unsigned phase)
{
    return ((generation - phase - 1u) / kPhaseCount) & 1u;
}

// All exported rank windows carry their own watermark at the same offset.
// The reader translates this offset, not a slot indexed by its own rank.
SOURCE_LAYOUT_FN constexpr unsigned ready_word(unsigned phase, uint32_t generation)
{
    return phase * kWorld * kWordsPerRank + kWordsPerRank - 1 - 2 * epoch_bank(generation, phase);
}

SOURCE_LAYOUT_FN constexpr unsigned failure_word(unsigned phase, uint32_t generation)
{
    return ready_word(phase, generation) - 1;
}
#undef SOURCE_LAYOUT_FN
} // namespace dsv41_k7::source_peer_layout
