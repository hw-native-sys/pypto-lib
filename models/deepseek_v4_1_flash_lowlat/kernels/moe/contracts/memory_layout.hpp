// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

// Zero-overhead compile-time UB / L1 memory layout contract for Ascend 950DT (dav-c310).
//
// Enforces at compile time:
//   - Distinct, non-interconvertible address-space region types (`UbRegion` vs `L1Region`)
//   - Valid non-empty half-open byte intervals [begin, end) with bounds-checked `sub()`
//   - Hardware capacity bounds: UB <= 248 KiB usable (top 8 KiB reserved), L1 <= 512 KiB
//   - Same-space pairwise disjointness via `all_disjoint(...)`
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "config.hpp"

#if defined(__CCE__) || defined(__CCE_AICORE__)
#define DSV41_CONTRACT_HD __host__ __aicore__
#else
#define DSV41_CONTRACT_HD
#endif

namespace lowlat::contract {

inline constexpr std::size_t kUbUsableBytes = static_cast<std::size_t>(kAivUbUsableBytes);  // 253,952 B; top 8 KiB reserved
inline constexpr std::size_t kUbTotalBytes  = kUbUsableBytes + 8u * 1024u;                  // 262,144 B (256 KiB)
inline constexpr std::size_t kL1TotalBytes  = static_cast<std::size_t>(kAicL1Bytes);        // 524,288 B (512 KiB)

enum class MemSpace : uint8_t {
    kGeneric = 0,
    kUb      = 1,
    kL1      = 2,
};

template <MemSpace Space>
struct MemRegion {
    std::size_t begin = 0;
    std::size_t end   = 0;

    static constexpr MemSpace kSpace = Space;

    DSV41_CONTRACT_HD constexpr std::size_t size() const noexcept { return end > begin ? (end - begin) : 0; }
    DSV41_CONTRACT_HD constexpr bool valid() const noexcept { return begin < end; }
    DSV41_CONTRACT_HD constexpr bool aligned(std::size_t align) const noexcept {
        return align > 0 && (begin % align == 0) && (end % align == 0);
    }
    DSV41_CONTRACT_HD constexpr bool disjoint(MemRegion other) const noexcept {
        return end <= other.begin || other.end <= begin;
    }
    DSV41_CONTRACT_HD constexpr bool overlaps(MemRegion other) const noexcept { return !disjoint(other); }
    DSV41_CONTRACT_HD constexpr bool contains(MemRegion other) const noexcept {
        return valid() && other.valid() && begin <= other.begin && other.end <= end;
    }
    DSV41_CONTRACT_HD constexpr bool fits_ub() const noexcept {
        return (Space == MemSpace::kUb || Space == MemSpace::kGeneric) && valid() && end <= kUbUsableBytes;
    }
    DSV41_CONTRACT_HD constexpr bool fits_l1() const noexcept {
        return (Space == MemSpace::kL1 || Space == MemSpace::kGeneric) && valid() && end <= kL1TotalBytes;
    }

    // Bounds-checked subregion: returns an invalid empty region {0, 0} if [offset, offset + bytes)
    // overflows or escapes the parent region, causing valid()/fits_ub()/fits_l1() to fail statically.
    DSV41_CONTRACT_HD constexpr MemRegion sub(std::size_t offset, std::size_t bytes) const noexcept {
        if (!valid() || bytes == 0 || offset > size() || bytes > size() - offset) {
            return MemRegion{0, 0};
        }
        return MemRegion{begin + offset, begin + offset + bytes};
    }

    DSV41_CONTRACT_HD constexpr MemRegion next(std::size_t bytes, std::size_t align = 32u) const noexcept {
        if (!valid() || bytes == 0) return MemRegion{0, 0};
        const std::size_t mask = align > 0 ? (align - 1u) : 0u;
        const std::size_t start = (align > 1u && (align & mask) == 0u)
            ? ((end + mask) & ~mask)
            : (align > 1u ? (((end + align - 1u) / align) * align) : end);
        if (start < end || bytes > (static_cast<std::size_t>(-1) - start)) return MemRegion{0, 0};
        return MemRegion{start, start + bytes};
    }

    DSV41_CONTRACT_HD constexpr MemRegion<MemSpace::kGeneric> as_generic() const noexcept {
        return MemRegion<MemSpace::kGeneric>{begin, end};
    }

    DSV41_CONTRACT_HD static constexpr MemRegion from_size(std::size_t offset, std::size_t bytes) noexcept {
        if (bytes == 0 || bytes > (static_cast<std::size_t>(-1) - offset)) return MemRegion{0, 0};
        return MemRegion{offset, offset + bytes};
    }
};

// Strongly distinct address-space types: UbRegion and L1Region are NOT implicitly convertible.
using ByteRegion = MemRegion<MemSpace::kGeneric>;
using UbRegion   = MemRegion<MemSpace::kUb>;
using L1Region   = MemRegion<MemSpace::kL1>;

static_assert(!std::is_same<UbRegion, L1Region>::value, "UbRegion and L1Region must be distinct types");
static_assert(!std::is_convertible<L1Region, UbRegion>::value, "L1Region must not convert to UbRegion");
static_assert(!std::is_convertible<UbRegion, L1Region>::value, "UbRegion must not convert to L1Region");
static_assert(!std::is_convertible<ByteRegion, UbRegion>::value, "ByteRegion must not implicitly convert to UbRegion");
static_assert(!std::is_convertible<ByteRegion, L1Region>::value, "ByteRegion must not implicitly convert to L1Region");

// Pairwise disjointness restricted strictly to regions in the SAME address space.
DSV41_CONTRACT_HD constexpr bool all_disjoint() noexcept { return true; }

template <MemSpace Space>
DSV41_CONTRACT_HD constexpr bool all_disjoint(MemRegion<Space>) noexcept {
    return true;
}

template <MemSpace Space, typename... Rest>
DSV41_CONTRACT_HD constexpr bool all_disjoint(MemRegion<Space> head, Rest... tail) noexcept {
    static_assert((std::is_same<Rest, MemRegion<Space>>::value && ...),
                  "all_disjoint requires all regions to belong to the same MemSpace");
    return ((head.disjoint(tail)) && ...) && all_disjoint(tail...);
}

template <typename... Regions>
DSV41_CONTRACT_HD constexpr bool all_fit_ub(Regions... regions) noexcept {
    static_assert((std::is_same<Regions, UbRegion>::value && ...),
                  "all_fit_ub requires UbRegion arguments");
    return (regions.fits_ub() && ...);
}

template <typename... Regions>
DSV41_CONTRACT_HD constexpr bool all_fit_l1(Regions... regions) noexcept {
    static_assert((std::is_same<Regions, L1Region>::value && ...),
                  "all_fit_l1 requires L1Region arguments");
    return (regions.fits_l1() && ...);
}

template <typename... Regions>
DSV41_CONTRACT_HD constexpr bool all_valid_disjoint_ub(Regions... regions) noexcept {
    return all_fit_ub(regions...) && all_disjoint(regions...);
}

template <typename... Regions>
DSV41_CONTRACT_HD constexpr bool all_valid_disjoint_l1(Regions... regions) noexcept {
    return all_fit_l1(regions...) && all_disjoint(regions...);
}

} // namespace lowlat::contract
namespace lowlat {
using contract::L1Region;
using contract::UbRegion;
}
#undef DSV41_CONTRACT_HD
