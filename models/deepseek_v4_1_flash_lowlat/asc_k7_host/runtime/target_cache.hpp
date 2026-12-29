#pragma once

#include <array>
#include <cstdint>
#include <filesystem>

#include "target_binder.hpp"

namespace dsv41_k7::runtime {

enum class TargetCacheBlock { kWindow, kCompressed, kIndex, kCompressor, kPages, kDraft, kCount };
inline constexpr auto kTargetCacheBlocks = static_cast<size_t>(TargetCacheBlock::kCount);

struct TargetCacheRange {
    uint64_t offset;
    uint64_t bytes;
};

struct TargetCacheImage {
    TargetStateCoverage coverage;
    uint32_t history_capacity;
    std::filesystem::path path;
    std::array<TargetCacheRange, kTargetCacheBlocks> blocks;
    uint64_t bytes;
};

TargetCacheImage plan_target_cache(const std::filesystem::path &manifest, uint32_t rank);

// Each returned address indexes the caller-owned device allocation. Discard
// the allocation on failure, before publishing any packets that reference it.
std::array<uint64_t, kTargetCacheBlocks> upload_target_cache(const TargetCacheImage &image,
                                                            uint64_t device_address, size_t bytes);

}  // namespace dsv41_k7::runtime
