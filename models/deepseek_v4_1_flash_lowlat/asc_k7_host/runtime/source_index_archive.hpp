// Packed FP4 history resident behind the native Source scan.
#pragma once

#include <array>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <dsv41_k7/mla_local_contract.hpp>
#include "ascend_kernels/mla/source_v2_layout.hpp"

namespace dsv41_k7::runtime {
inline constexpr int kSourceArchiveBanks = 4;
inline constexpr int kSourceArchiveOwners = SourceMlaContract::Geometry::max_ranks;
inline constexpr int kSourceArchiveTiles = SourceMlaContract::Geometry::archive_stride;
inline constexpr int kSourceArchiveKeys = SourceMlaContract::Geometry::wide_keys;
inline constexpr int kSourceIndexRecord = SourceMlaContract::Geometry::archive_record_bytes;
inline constexpr int kSourceArchivePanelBytes = kSourceArchiveKeys * kSourceIndexRecord;
inline constexpr size_t kSourceArchiveBankBytes =
    kSourceArchiveOwners * kSourceArchiveTiles * kSourceArchivePanelBytes;

inline constexpr int kSourceRollingSeed = SourceMlaContract::Geometry::archive_seed;
inline constexpr int kSourceRollingKeys = kSourceRollingSeed / kSourceArchiveOwners;
inline constexpr int kSourceRollingPayload = kSourceRollingKeys * 32;
inline constexpr int kSourceRollingScales = kSourceRollingKeys * sizeof(uint32_t);
inline constexpr int kSourceRollingStripe = 2 * (kSourceRollingPayload + kSourceRollingScales);

inline size_t source_archive_bytes(int position, int ratio)
{
    return kSourceArchiveBankBytes +
        (position == kSourceRollingSeed && ratio == 1 ? kSourceArchiveOwners * kSourceRollingStripe : 0);
}

inline void pack_source_rolling_stripe(uint8_t* output, const uint8_t* records, const int32_t* pages, int lane)
{
    constexpr int PageRows = SourceMlaContract::Geometry::page_rows;
    constexpr int KeysPerBlock = 8;
    std::array<uint32_t, kSourceRollingKeys + KeysPerBlock> codes{};
    for (int i = 0; i < kSourceRollingKeys; ++i) {
        const int logical = ((i / KeysPerBlock) * kSourceArchiveOwners + lane) * KeysPerBlock + i % KeysPerBlock;
        const int physical = pages[logical / PageRows] * PageRows + logical % PageRows;
        const auto* record = records + physical * kSourceIndexRecord;
        std::memcpy(output + i * 32, record, 32);
        std::memcpy(output + kSourceRollingPayload + i * 32, record + 32, 32);
        std::memcpy(&codes[i], record + 64, 4);
    }
    // A 16-key scale vector has distinct even and odd 8-key starts.
    for (int phase = 0; phase < 2; ++phase) {
        auto* scales = output + 2 * kSourceRollingPayload + phase * kSourceRollingScales;
        for (int group = 0; group < kSourceRollingKeys / 16; ++group) {
            for (int pair = 0; pair < 8; ++pair) {
                const int key = group * 16 + phase * KeysPerBlock + 2 * pair;
                const uint32_t x = codes[key], y = codes[key + 1];
                const uint32_t lo = (x & 65535u) | (y << 16);
                const uint32_t hi = (x >> 16) | (y & 0xffff0000u);
                std::memcpy(scales + (group * 16 + pair) * 4, &lo, 4);
                std::memcpy(scales + (group * 16 + pair + 8) * 4, &hi, 4);
            }
        }
    }
}

inline bool pack_source_archive_bank(uint8_t* output, const uint8_t* records, const int32_t* pages,
                                    int history, int position, int ratio)
{
    if ((ratio != 1 && ratio != 2) || history <= 0 || position <= 0 || position > history) return false;
    const int page_rows = 128 / ratio;
    const int committed = position / ratio;
    const int live_pages = (committed + page_rows - 1) / page_rows;
    const int physical_pages = history / page_rows;
    if (live_pages > physical_pages) return false;
    std::vector<int> owner(physical_pages, -1);
    for (int page = 0; page < physical_pages; ++page) {
        const int block = pages[page];
        if (block < 0 || block >= physical_pages) {
            if (page < live_pages) return false;
            continue;
        }
        if (owner[block] >= 0 && (page < live_pages || owner[block] < live_pages)) return false;
        owner[block] = page;
    }
    std::fill(output, output + kSourceArchiveBankBytes, 0);
    std::array<uint32_t,kSourceArchiveKeys> raw_scales{};
    for (int lane = 0; lane < kSourceArchiveOwners; ++lane) {
        for (int panel = 0; panel < kSourceArchiveTiles; ++panel) {
            const int start_group = panel * 64 + lane;
            const int last_key = (start_group + 15 * 8) * 8 + 7;
            if (last_key >= committed) break;
            auto* packed = output + (lane * kSourceArchiveTiles + panel) * kSourceArchivePanelBytes;
            for (int i = 0; i < kSourceArchiveKeys; ++i) {
                const int key = (start_group + (i / 8) * 8) * 8 + i % 8;
                const int slot = pages[key / page_rows] * page_rows + key % page_rows;
                const auto* record = records + slot * kSourceIndexRecord;
                std::memcpy(packed + i * 32, record, 32);
                std::memcpy(packed + kSourceArchiveKeys * 32 + i * 32, record + 32, 32);
                std::memcpy(&raw_scales[i], record + 64, 4);
            }
            auto* scales = packed + kSourceArchiveKeys * 64;
            for (int block = 0; block < 8; ++block) {
                for (int pair = 0; pair < 8; ++pair) {
                    const uint32_t x = raw_scales[16 * block + 2 * pair];
                    const uint32_t y = raw_scales[16 * block + 2 * pair + 1];
                    const uint32_t lo = (x & 65535u) | (y << 16);
                    const uint32_t hi = (x >> 16) | (y & 0xffff0000u);
                    std::memcpy(scales + (16 * block + pair) * 4, &lo, 4);
                    std::memcpy(scales + (16 * block + pair + 8) * 4, &hi, 4);
                }
            }
        }
    }
    if (position == kSourceRollingSeed && ratio == 1) {
        auto* rolling = output + kSourceArchiveBankBytes;
        for (int lane = 0; lane < kSourceArchiveOwners; ++lane)
            pack_source_rolling_stripe(rolling + lane * kSourceRollingStripe, records, pages, lane);
    }
    return true;
}

// Preserve the two original archived phases and the long scan's rolling
// suffix. The 16K row owner reads a second permutation of the same bytes.
// Each 8-key group moves together with its two low/high E8 fragments.
inline void append_source_rotation(std::vector<uint8_t> &archive, int ratio)
{
    using R=source_v2::Rotation;
    const auto base=archive.size();
    if ((ratio!=1 && ratio!=2) || base!=size_t(R::First+(ratio==1?R::Extra:0)))
        throw std::logic_error("bad 16K archive geometry");
    constexpr int pitch=kSourceArchivePanelBytes;
    const int panels=16/ratio;
    archive.resize(base+8*panels*pitch);
    for (int lane=0; lane<8; ++lane) {
        for (int p=0; p<panels; ++p) {
            auto *dst=archive.data()+base+(lane*panels+p)*pitch;
            for (int g=0; g<16; ++g) {
                const int old=(lane+g)&7;
                const auto *src=archive.data()+(old*32+2*p)*pitch;
                for (int plane : {0,4096})
                    std::memcpy(dst+plane+g*256,src+plane+g*256,256);
                const int scale=8192+(g/2)*64+(g%2)*16;
                std::memcpy(dst+scale, src+scale,16);
                std::memcpy(dst+scale+32, src+scale+32,16);
            }
        }
    }
}
} // namespace dsv41_k7::runtime
