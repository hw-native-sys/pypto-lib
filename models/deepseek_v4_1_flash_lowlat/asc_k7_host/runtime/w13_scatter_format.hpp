#pragma once
#include "w13_loader.hpp"
#include "fp4_host_transpose.hpp"
#include "nz_pack.hpp"
#include <dsv41_k7/moe_scatter.hpp>
#include <cstring>

namespace dsv41_k7::runtime {

template <bool Nz = false>
inline void pack_w13_scatter_payload(const uint8_t* source, uint8_t* output)
{
    constexpr int original_n = 64, original_k = 256;
    constexpr int half_k = original_k / 2, tile_k = 64, tile_n = 16;
    for (int part = 0; part < moe::hybrid::Panels; ++part) {
        const int width = moe::hybrid::panel_width(part), col = moe::hybrid::panel_col(part);
        for (int k = 0; k < kHiddenSize; k += tile_k) {
            for (int side = 0; side < 2; ++side) {
                auto* dst = output + col * kHiddenSize + k * width + side * width * 32;
                for (int n = col; n < col + width; n += tile_n) {
                    const int panel = (n / original_n * 2 + (k / half_k) % 2) *
                        (kHiddenSize / original_k) + k / original_k;
                    const auto* tile = source + (panel * half_k + k % half_k) * original_n +
                        side * (original_n / 2) + n % original_n / 2;
                    if constexpr (Nz)
                        transpose_w13_nz_tile(source, panel, k % half_k, side * (original_n / 2) + n % original_n / 2, dst);
                    else
                        fp4_host::transpose_fp4_tile<original_n>(tile, dst, tile_k);
                    dst += tile_n * (tile_k / 2);
                }
            }
        }
    }
}

inline void pack_w13_scatter_scales(const uint8_t* source, uint8_t* output)
{
    constexpr int groups = kHiddenSize / 32, tile_n = 16, panel_tiles = 64 / tile_n;
    for (int part = 0; part < moe::hybrid::Panels; ++part) {
        const int width = moe::hybrid::panel_width(part), col = moe::hybrid::panel_col(part);
        for (int side = 0; side < 2; ++side) {
            auto* dst = output + 2 * col * groups + side * width * groups;
            for (int n = col / tile_n; n < (col + width) / tile_n; ++n) {
                const auto index = n / panel_tiles * 2 * panel_tiles + side * panel_tiles + n % panel_tiles;
                std::memcpy(dst, source + index * tile_n * groups, tile_n * groups);
                dst += tile_n * groups;
            }
        }
    }
}

}  // namespace dsv41_k7::runtime
