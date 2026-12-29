#pragma once

#include "runtime/fp4_host_transpose.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace dsv41_k7::runtime {

inline void transpose_w13_nz_tile(const uint8_t* payload, int panel, int row, int column_bytes, uint8_t* dst)
{
    constexpr int Rows = 128, RowBytes = 64, BlockBytes = 16;
    const auto* src = payload + panel * Rows * RowBytes +
        ((column_bytes / BlockBytes) * Rows + row) * BlockBytes + column_bytes % BlockBytes;
    fp4_host::transpose_fp4_tile<BlockBytes>(src, dst, 64);
}

inline const uint8_t* w2_owner_nz_row(const uint8_t* owner, int row, int column_bytes)
{
    constexpr int HalfRows = 160, OwnerRowBytes = 80, BlockBytes = 16;
    return owner + (row / HalfRows) * HalfRows * OwnerRowBytes +
        ((column_bytes / BlockBytes) * HalfRows + row % HalfRows) * BlockBytes + column_bytes % BlockBytes;
}

template <size_t OwnerStride, int TailRows>
void pack_w2_nz_payload(const uint8_t* source, uint8_t* destination)
{
    constexpr int Owners = 32, OwnerN = 160, K = 320, LiveRows = 288, BlockBytes = 16;
    constexpr int OwnerBytes = K * (OwnerN / 2);
    for (int owner = 0; owner < Owners; ++owner) {
        const auto* payload = source + owner * OwnerBytes;
        for (int block = 0; block < OwnerN / (2 * BlockBytes); ++block) {
            const auto* pad = w2_owner_nz_row(payload, LiveRows, block * BlockBytes);
            constexpr int PadBytes = (K - LiveRows) * BlockBytes;
#if defined(__aarch64__)
            auto bits = vdupq_n_u8(0);
            for (int offset = 0; offset < PadBytes; offset += BlockBytes)
                bits = vorrq_u8(bits, vld1q_u8(pad + offset));
            if (vmaxvq_u8(bits) != 0) throw std::runtime_error("1017 W2 padding is not neutral");
#else
            if (std::any_of(pad, pad + PadBytes, [](uint8_t value) { return value != 0; }))
                throw std::runtime_error("1017 W2 padding is not neutral");
#endif
        }
        auto* dst = destination + owner * OwnerStride;
        for (int k = 0; k < LiveRows; k += 64) {
            const int rows = k < 256 ? 64 : TailRows;
            for (int n = 0; n < OwnerN; n += 16) {
                const auto* tile = w2_owner_nz_row(payload, k, n / 2);
                if (k == 128) {
                    // This K64 tile straddles the two physical K160 halves.
                    std::array<uint8_t, 16 * 16> low, high;
                    fp4_host::transpose_fp4_tile<BlockBytes>(tile, low.data(), 32);
                    fp4_host::transpose_fp4_tile<BlockBytes>(
                        w2_owner_nz_row(payload, 160, n / 2), high.data(), 32);
                    for (int col = 0; col < 16; ++col) {
                        std::memcpy(dst + col * 32, low.data() + col * 16, 16);
                        std::memcpy(dst + col * 32 + 16, high.data() + col * 16, 16);
                    }
                } else {
                    fp4_host::transpose_fp4_tile<BlockBytes>(tile, dst, rows);
                }
                dst += 16 * rows / 2;
            }
        }
    }
}

void pack_w13_records_nz(const uint8_t* payload, const uint8_t* scales, uint8_t* dst);
void pack_w2_burst_nz(const uint8_t* payload, const uint8_t* scales, uint8_t* dst);
void pack_draft_strips_nz(const uint8_t* payload, const uint8_t* scales, uint8_t* dst);

#ifdef ASC_K7_NZ_TEST
void pack_draft_strips_reference(const uint8_t* payload, const uint8_t* scales, uint8_t* dst);
#endif

}  // namespace dsv41_k7::runtime

namespace dsv41_k7::runtime {

// Convert the resident NZ layer directly into the existing native L0B layout.
inline std::vector<std::byte> pack_target_mla_l0b_nz(
    std::string_view name, const std::byte* nz, size_t bytes)
{
    struct Geometry { std::string_view name; int k, n, width, tail; };
    constexpr Geometry banks[] = {
        {"wq_a", 5120, 1280, 64, 256}, {"wkv", 5120, 512, 64, 0},
        {"wq_b", 1280, 4096, 128, 0}, {"wo_a", 4096, 1024, 64, 0},
        {"wo_b", 1024, 5120, 160, 0},
    };
    const auto* plan = std::find_if(std::begin(banks), std::end(banks),
                                    [&](const auto& bank) { return bank.name == name; });
    if (plan == std::end(banks) || bytes != static_cast<size_t>(plan->k) * plan->n)
        throw std::invalid_argument("Incorrect NZ Target MLA layer extent");
    std::vector<std::byte> packed(bytes);
    const auto* input = reinterpret_cast<const uint8_t*>(nz);
    auto* output = reinterpret_cast<uint8_t*>(packed.data());
    for (int col = 0; col < plan->n;) {
        const int width = col < plan->n - plan->tail ? plan->width : 32;
        const size_t panel = static_cast<size_t>(col) * plan->k;
        for (int k = 0; k < plan->k; k += 32) {
            for (int n = 0; n < width; n += 16) {
                const auto* src = input + panel + (n / 32) * plan->k * 32 + k * 32 + n % 32;
                auto* dst = output + panel + k * width + n * 32;
#if defined(__aarch64__)
                for (int r = 0; r < 32; r += 8) {
                    for (int c = 0; c < 16; c += 8) {
                        std::array<uint8x8_t, 8> rows;
                        for (int i = 0; i < 8; ++i) rows[i] = vld1_u8(src + (r + i) * 32 + c);
                        fp4_host::transpose8(rows, dst + c * 32 + r, 32);
                    }
                }
#else
                for (int c = 0; c < 16; ++c)
                    for (int r = 0; r < 32; ++r) dst[c * 32 + r] = src[r * 32 + c];
#endif
            }
        }
        col += width;
    }
    return packed;
}

}  // namespace dsv41_k7::runtime
