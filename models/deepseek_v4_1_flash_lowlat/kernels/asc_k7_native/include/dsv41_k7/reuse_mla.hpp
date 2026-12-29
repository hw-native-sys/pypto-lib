#pragma once
#include "config.hpp"
#include "mla_local_contract.hpp"

namespace dsv41_k7 {

// A single compile-time mask drives the host layout and all three MIX roles.
inline constexpr uint64_t kReuseMask = [] {
    auto mask = ((uint64_t{1} << kTargetLayers) - 1) & ~uint64_t{3};
    for (int layer : kSourceLayers)
        mask &= ~(uint64_t{1} << layer);
    return mask;
}();
static_assert(__builtin_popcountll(kReuseMask) == 30);

#ifdef __CCE_AICORE__
__aicore__
#endif
    inline constexpr bool
    reuse_mla(unsigned layer) {
    return layer < kTargetLayers && ((kReuseMask >> layer) & 1);
}

// Four clusters per token own disjoint window quarters. Keep the
// provisional prefix on local 4/5, away from wide QB and RoPE owners.
#ifdef __CCE_AICORE__
__aicore__
#endif
inline constexpr int reuse_window_slice(int block) {
    const int pair = (block & 6) / 2;
    return pair == 2 ? 0 : pair == 3 ? 3 : pair + 1;
}

inline constexpr int kReuseObWidth = ReuseMlaContract::Geometry::ob_width;
static_assert(32 * kReuseObWidth == kHiddenSize);
#ifdef __CCE_AICORE__
__aicore__
#endif
inline constexpr int reuse_ob_width(int) {
    return kReuseObWidth;
}
#ifdef __CCE_AICORE__
__aicore__
#endif
inline constexpr int reuse_ob_column(int block) {
    return block * kReuseObWidth;
}

// Rotate the three local bits so the two RoPE jobs land on 6 and 7.
// Neither worker has an HC projection to finish after QA retirement.
#ifdef __CCE_AICORE__
__aicore__
#endif
inline constexpr int reuse_qb_column(int block) {
    return ((block & ~7) | ((block & 1) << 2) | ((block & 6) >> 1)) * 128;
}

} // namespace dsv41_k7
