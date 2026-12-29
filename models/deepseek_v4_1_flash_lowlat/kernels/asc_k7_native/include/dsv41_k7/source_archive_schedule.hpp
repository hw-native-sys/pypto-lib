// Copyright (c) PyPTO Contributors.
#pragma once
#include "mla_local_contract.hpp"

namespace dsv41_k7::source_archive {
#ifdef __CCE_AICORE__
#define DSV41_ARCHIVE_FN __aicore__ inline constexpr
#else
#define DSV41_ARCHIVE_FN inline constexpr
#endif
constexpr int Seed = SourceMlaContract::Geometry::archive_seed;
constexpr int Width = SourceMlaContract::Geometry::wide_keys;
constexpr int MaxExtra = SourceMlaContract::Geometry::long_keys;
constexpr int Gap = SourceMlaContract::Geometry::coarse;
constexpr int Tail = SourceMlaContract::Geometry::long_keys;
constexpr int PanelBytes = Width * 68;
constexpr int ArchivePitch = 2 * PanelBytes;
constexpr int L1Pitch = PanelBytes;

// Each 128-key panel spans 16 groups of eight keys, eight groups apart.
// Its first physical group is panel*128 + stripe. Consecutive producers
// partition the group ordinals without depending on an omission list.
DSV41_ARCHIVE_FN int leading(int ratio) { return ratio == 2 ? 1 : 3; }
DSV41_ARCHIVE_FN int count(int ratio, int producer) { return producer < 4 ? leading(ratio) : 2; }
DSV41_ARCHIVE_FN int first(int ratio, int producer) {
    return (producer < 4 ? producer * leading(ratio) : 4 * leading(ratio) + (producer - 4) * 2);
}
DSV41_ARCHIVE_FN int stripe(int row, int block) { return (row + block) & 7; }
DSV41_ARCHIVE_FN int extra(int length, int ratio, int s) {
    const int n = length - Seed / ratio - s * 8;
    return n < 0 ? 0 : n > 8 ? 8 : n;
}
static_assert(first(2, 6) * Width * 8 == Seed / 2 && first(1, 6) * Width * 8 == Seed);
#undef DSV41_ARCHIVE_FN
} // namespace dsv41_k7::source_archive
