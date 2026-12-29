#pragma once

#include <dsv41_k7/reuse_mla.hpp>
#include <dsv41_k7/mla_local_contract.hpp>
#include <cstddef>
#include <cstring>

namespace dsv41_k7::runtime {

// L0B K32 panels are already in the Cube's extract order. Only the
// eight final N32 tiles need interleaving, two consecutive tiles at a time.
inline void pack_reuse_qa(std::byte *dst, const std::byte *src) {
    constexpr size_t K = ReuseMlaContract::Geometry::hidden,
                     prefix = 1024 * K,
                     fragment = 32 * 32;
    std::memcpy(dst, src, prefix);
    for (size_t pair = 0; pair < 4; ++pair) {
        const size_t offset = prefix + pair * 64 * K;
        for (size_t group = 0; group < K / 32; ++group)
            for (size_t half = 0; half < 2; ++half)
                std::memcpy(dst + offset + (2 * group + half) * fragment,
                            src + offset + half * 32 * K + group * fragment, fragment);
    }
}

// Re-panel only the first 384 Q-B columns of each quadrant. Keep the
// original MX_B_NN scales in column order (both widths are N16 aligned).
inline void pack_reuse_qb(std::byte *dst, const std::byte *src) {
    constexpr size_t K = ReuseMlaContract::Geometry::query_width, tile = 32 * 64;
    for (size_t group = 0; group < 4; ++group) {
        const auto base = group * 1024 * K;
        for (size_t slice = 0; slice < 6; ++slice) {
            for (size_t k = 0; k < K / 32; ++k) {
                const auto from = base + (slice / 2) * K * 128 + (k * 2 + slice % 2) * tile;
                const auto to = base + (slice / 3) * K * 192 + (k * 3 + slice % 3) * tile;
                std::memcpy(dst + to, src + from, tile);
            }
        }
        std::memcpy(dst + base + 384 * K, src + base + 384 * K, (1024 - 384) * K);
    }
}

// Replay adapters take a pack function for each weight. Native N160
// panels already match all OB consumers, so production uploads directly.
inline void pack_reuse_ob(std::byte *dst, const std::byte *src) {
    std::memcpy(dst, src, 1024 * kHiddenSize);
}

} // namespace dsv41_k7::runtime
