#include "w2_compact_loader.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "fp4_host_transpose.hpp"
#include "nz_pack.hpp"

namespace dsv41_k7::runtime {
namespace {
constexpr int kOriginalK = 320;
constexpr int kOriginalN = 256;
constexpr int kOwnerN = 160;
constexpr int kOwnerCount = kHiddenSize / kOwnerN;
constexpr int kPrefixK = 256;
constexpr int kTailK = kTp8ExpertInter - kPrefixK;
static_assert(kTailK == 32 && kHiddenSize % kOwnerN == 0 && kOwnerN % 16 == 0 &&
              kHiddenSize % kOriginalN == 0);

template <size_t OwnerStride, int TailRows>
void pack_payload(const uint8_t* source, uint8_t* destination)
{
    constexpr int source_pitch = kOriginalN / 2;
    constexpr int panel_bytes = kOriginalK * source_pitch;
    // Every column in the trailing K32 group must be neutral. Check the
    // contiguous tail of each original N256 panel once per expert.
    for (int panel = 0; panel < kHiddenSize / kOriginalN; ++panel) {
        const auto* pad = source + panel * panel_bytes + kTp8ExpertInter * source_pitch;
#if defined(__aarch64__)
        auto bits = vdupq_n_u8(0);
        for (int offset = 0; offset < kTailK * source_pitch; offset += 16)
            bits = vorrq_u8(bits, vld1q_u8(pad + offset));
        if (vmaxvq_u8(bits) != 0) throw std::runtime_error("1017 W2 padding is not neutral");
#else
        if (std::any_of(pad, pad + kTailK * source_pitch, [](uint8_t byte) { return byte != 0; }))
            throw std::runtime_error("1017 W2 padding is not neutral");
#endif
    }
    for (int owner = 0; owner < kOwnerCount; ++owner) {
        auto* at = destination + owner * OwnerStride;
        for (int k = 0; k < kTp8ExpertInter; k += 64) {
            const int rows = k < kPrefixK ? 64 : TailRows;
            for (int col = owner * kOwnerN; col < (owner + 1) * kOwnerN; col += 16) {
                const auto src = source + (col / kOriginalN) * panel_bytes +
                    k * source_pitch + (col % kOriginalN) / 2;
                fp4_host::transpose_fp4_tile<source_pitch>(src, at, rows);
                at += 16 * rows / 2;
            }
        }
    }
}

void validate_range(uint32_t rank, uint32_t layer, uint32_t count)
{
    if (rank >= kTpWorldSize || layer >= kTargetLayers || !count || count > kTargetLayers - layer)
        throw std::invalid_argument("Invalid rank or layer range for Target W2");
}
}  // namespace

void pack_w2_payload(const uint8_t* source, uint8_t* destination)
{
    pack_payload<kW2CompactExpertBytes / kOwnerCount, kTailK>(source, destination);
}

static void pack_w2_payload_nz(const uint8_t* source, uint8_t* destination)
{
    pack_w2_nz_payload<kW2CompactExpertBytes / kOwnerCount, kTailK>(source, destination);
}

void pack_w2_scales(const uint8_t* source, uint8_t* destination)
{
    constexpr int columns = 16;
    constexpr int prefix_groups = kPrefixK / 32;
    constexpr int source_tile = columns * (kOriginalK / 32);
    constexpr int prefix_tile = columns * prefix_groups;
    constexpr int tiles_per_owner = kOwnerN / columns;
    for (int owner = 0; owner < kOwnerCount; ++owner) {
        for (int block = 0; block < tiles_per_owner; ++block) {
            const auto* src = source + (owner * tiles_per_owner + block) * source_tile;
            auto* tail = destination + kOwnerN * prefix_groups + block * columns;
            std::memcpy(destination + block * prefix_tile, src, prefix_tile);
#if defined(__aarch64__)
            const auto pair = vld2q_u8(src + prefix_tile);
            if (vminvq_u8(vceqq_u8(pair.val[1], vdupq_n_u8(127))) != 255)
                throw std::runtime_error("1017 W2 pad scale is not neutral");
            vst1q_u8(tail, pair.val[0]);
#else
            for (int col = 0; col < columns; ++col) {
                if (src[prefix_tile + 2 * col + 1] != 127)
                    throw std::runtime_error("1017 W2 pad scale is not neutral");
                tail[col] = src[prefix_tile + 2 * col];
            }
#endif
        }
        destination += kOwnerN * (kTp8ExpertInter / 32);
    }
}

template <bool Nz>
static void pack_w2_burst_impl(const uint8_t* payload, const uint8_t* scales, uint8_t* destination)
{
    constexpr size_t panel = moe::kW2BurstPanelBytes;
    constexpr size_t payload_bytes = moe::kW2BurstPanelPayloadBytes;
    constexpr size_t scale_bytes = moe::kW2BurstPanelScaleBytes;
    constexpr int columns = 16;
    constexpr int scale_tile_bytes = columns * (kOriginalK / 32);
    constexpr int neutral_pair = columns * (kPrefixK / 32);
    if constexpr (Nz) pack_w2_nz_payload<panel, 64>(payload, destination);
    else pack_payload<panel, 64>(payload, destination);
    for (int owner = 0; owner < kOwnerCount; ++owner) {
        const auto* source = scales + owner * scale_bytes;
        for (int block = 0; block < kOwnerN / columns; ++block) {
            const auto* tail = source + block * scale_tile_bytes + neutral_pair;
#if defined(__aarch64__)
            const auto pair = vld2q_u8(tail);
            if (vminvq_u8(vceqq_u8(pair.val[1], vdupq_n_u8(127))) != 255)
                throw std::runtime_error("1017 W2 pad scale is not neutral");
#else
            for (int col = 0; col < columns; ++col)
                if (tail[2 * col + 1] != 127) throw std::runtime_error("1017 W2 pad scale is not neutral");
#endif
        }
        std::memcpy(destination + owner * panel + payload_bytes, source, scale_bytes);
    }
}

void pack_w2_burst(const uint8_t* payload, const uint8_t* scales, uint8_t* destination)
{
    pack_w2_burst_impl<false>(payload, scales, destination);
}

void pack_w2_burst_nz(const uint8_t* payload, const uint8_t* scales, uint8_t* destination)
{
    pack_w2_burst_impl<true>(payload, scales, destination);
}

W2LoadStats load_target_w2(const Weights& weights, uint32_t rank, uint32_t first_layer,
                          uint32_t layer_count, const W2DeviceBuffers& destination)
{
    validate_range(rank, first_layer, layer_count);
    const auto result = stream_expert_weights(
        weights, rank, size_t{first_layer} * kTargetExperts, size_t{layer_count} * kTargetExperts,
        {"routed_w2", kW2OriginalExpertBytes, kW2CompactExpertBytes, weights.routed_nz() ? pack_w2_payload_nz : pack_w2_payload},
        {"routed_w2_scale", kW2OriginalExpertScaleBytes, kW2CompactExpertScaleBytes, pack_w2_scales},
        {destination.payload, destination.payload_bytes, destination.scales, destination.scale_bytes});
    return {result.experts, result.source_bytes, result.uploaded_bytes, result.wall_seconds};
}

W2LoadStats load_target_w2_burst(const Weights& weights, uint32_t rank, uint32_t first_layer,
                                uint32_t layer_count, const W2BurstDeviceBuffer& destination)
{
    validate_range(rank, first_layer, layer_count);
    for (const auto* name : {"routed_w2", "routed_w2_scale"}) {
        if (!weights.accepts_tensor_carrier(name))
            throw std::invalid_argument(std::string("Interleaved Target W2 requires an approved weight carrier for ") + name);
    }
    const auto result = stream_interleaved_expert_weights(
        weights, rank, size_t{first_layer} * kTargetExperts, size_t{layer_count} * kTargetExperts,
        {"routed_w2", kW2OriginalExpertBytes, 0, nullptr},
        {"routed_w2_scale", kW2OriginalExpertScaleBytes, 0, nullptr},
        {destination.data, destination.bytes, kW2BurstExpertBytes, weights.routed_nz() ? pack_w2_burst_nz : pack_w2_burst});
    return {result.experts, result.source_bytes, result.uploaded_bytes, result.wall_seconds};
}
}  // namespace dsv41_k7::runtime
