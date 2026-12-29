#include "w13_loader.hpp"

#include <cstring>
#include <stdexcept>

#include "fp4_host_transpose.hpp"
#include "nz_pack.hpp"

#include "w13_scatter_format.hpp"

namespace dsv41_k7::runtime {

template <bool Nz>
static void pack_w13_payload_impl(const uint8_t* source, uint8_t* destination)
{
    constexpr int original_panel_n = 64;
    constexpr int source_pitch = original_panel_n;
    constexpr int source_k_pair = 256;
    constexpr int source_k_half = source_k_pair / 2;
    constexpr int tile_k = 64;
    constexpr int tile_n = 16;
    static_assert(kHiddenSize % source_k_pair == 0 && kTp8ExpertInter % tile_n == 0);
    for (int half = 0; half < 2; ++half) {
        for (int k = 0; k < kHiddenSize; k += tile_k) {
            for (int n = 0; n < kTp8ExpertInter; n += tile_n) {
                const int panel = (n / original_panel_n * 2 + (k / source_k_half) % 2) *
                    (kHiddenSize / source_k_pair) + k / source_k_pair;
                const auto* tile = source + (panel * source_k_half + k % source_k_half) * source_pitch +
                    half * (original_panel_n / 2) + n % original_panel_n / 2;
                if constexpr (Nz)
                    transpose_w13_nz_tile(source, panel, k % source_k_half,
                                          half * (original_panel_n / 2) + n % original_panel_n / 2, destination);
                else
                    fp4_host::transpose_fp4_tile<source_pitch>(tile, destination, tile_k);
                destination += tile_n * (tile_k / 2);
            }
        }
    }
}

void pack_w13_payload(const uint8_t* source, uint8_t* destination)
{
    pack_w13_payload_impl<false>(source, destination);
}

void pack_w13_payload_nz(const uint8_t* source, uint8_t* destination)
{
    pack_w13_payload_impl<true>(source, destination);
}

void pack_w13_scales(const uint8_t* source, uint8_t* destination)
{
    constexpr int tile = 16;
    constexpr int panel_tiles = 64 / tile;
    constexpr size_t bytes = tile * (kHiddenSize / 32);
    for (int half = 0; half < 2; ++half) {
        for (int n = 0; n < kTp8ExpertInter / tile; ++n) {
            const auto tile_index = n / panel_tiles * 2 * panel_tiles + half * panel_tiles + n % panel_tiles;
            std::memcpy(destination, source + tile_index * bytes, bytes);
            destination += bytes;
        }
    }
}

// Write the final layout directly into the loader's existing pinned
// transfer slot. No full payload or scale temporary and no device pack.
template <bool Nz>
static void pack_w13_records_impl(const uint8_t* payload, const uint8_t* scales, uint8_t* dst)
{
    namespace h = moe::hybrid;
    constexpr int K = kHiddenSize, G = K / 32;
    static_assert(K == 5120 && h::panel_width(0) == 96 && h::panel_step(96) == 320);
    for (int part = 0; part < h::Panels; ++part) {
        const int width = h::panel_width(part), col = h::activation_col(width);
        const int step = h::panel_step(width);
        for (int first = 0; first < K; first += 2 * step) {
            for (int k = first; k < first + 2 * step; k += 64) {
                for (int side = 0; side < 2; ++side) {
                    for (int n = col; n < col + width; n += 16) {
                        const int panel = (n / 64 * 2 + (k / 128) % 2) * (K / 256) + k / 256;
                        const auto* src = payload + (panel * 128 + k % 128) * 64 + side * 32 + (n % 64) / 2;
                        if constexpr (Nz)
                            transpose_w13_nz_tile(payload, panel, k % 128, side * 32 + (n % 64) / 2, dst);
                        else
                            fp4_host::transpose_fp4_tile<64>(src, dst, 64);
                        dst += 512;
                    }
                }
            }
            for (int k = first; k < first + 2 * step; k += step) {
                for (int side = 0; side < 2; ++side) {
                    for (int n = col; n < col + width; n += 16) {
                        const int tile = n / 64 * 8 + side * 4 + (n % 64) / 16;
                        std::memcpy(dst, scales + tile * 16 * G + k / 2, step / 2);
                        dst += step / 2;
                    }
                }
            }
        }
    }
}

void pack_w13_records(const uint8_t* payload, const uint8_t* scales, uint8_t* dst)
{
    pack_w13_records_impl<false>(payload, scales, dst);
}

void pack_w13_records_nz(const uint8_t* payload, const uint8_t* scales, uint8_t* dst)
{
    pack_w13_records_impl<true>(payload, scales, dst);
}

W13LoadStats load_target_w13_records(const Weights& weights, uint32_t rank,
                                    const W13RecordBuffer& destination)
{
    if (rank >= kTpWorldSize || !destination.data ||
        destination.bytes != size_t{kTargetLayers} * kW13RecordLayerBytes)
        throw std::invalid_argument("Invalid Target W13 record bank");
    for (const auto* name : {"routed_w13", "routed_w13_scale"})
        if (!weights.accepts_tensor_carrier(name))
            throw std::runtime_error(std::string("Unapproved Target W13 carrier for ") + name);
    return stream_interleaved_expert_weights(weights, rank, 0, size_t{kTargetLayers} * kTargetExperts,
        {"routed_w13", kW13OriginalExpertBytes, 0, nullptr},
        {"routed_w13_scale", kW13OriginalExpertScaleBytes, 0, nullptr},
        {destination.data, destination.bytes, kW13RecordExpertBytes, weights.routed_nz() ? pack_w13_records_nz : pack_w13_records});
}

W13LoadStats load_target_w13(const Weights& weights, uint32_t rank, uint32_t first_layer,
                            uint32_t layer_count, const W13DeviceBuffers& destination)
{
    if (rank >= kTpWorldSize || first_layer >= kTargetLayers || !layer_count ||
        layer_count > kTargetLayers - first_layer)
        throw std::invalid_argument("Invalid rank or layer range for Target W13");
    for (const auto* name : {"routed_w13", "routed_w13_scale"}) {
        if (!weights.accepts_tensor_carrier(name))
            throw std::runtime_error(std::string("Target W13 requires an approved weight carrier for ") + name);
    }
    const auto payload = weights.routed_nz() ? pack_w13_scatter_payload<true> : pack_w13_scatter_payload<false>;
    constexpr auto scales = pack_w13_scatter_scales;
    return stream_expert_weights(weights, rank, size_t{first_layer} * kTargetExperts,
                                 size_t{layer_count} * kTargetExperts,
                                 {"routed_w13", kW13OriginalExpertBytes, kW13CompactExpertBytes, payload},
                                 {"routed_w13_scale", kW13OriginalExpertScaleBytes, kW13CompactExpertScaleBytes, scales},
                                 destination);
}
}  // namespace dsv41_k7::runtime
