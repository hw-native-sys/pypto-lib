// Copyright (c) PyPTO Contributors.
#pragma once
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string_view>

#include <dsv41_k7/moe_draft_local_contract.hpp>

namespace dsv41_k7::runtime {
inline constexpr size_t kTargetGatePanelBytes =
    size_t{dsv41_k7::kTargetExperts} * dsv41_k7::kHiddenSize * sizeof(uint16_t);
inline constexpr size_t kTargetSharedPanelBytes =
    size_t{dsv41_k7::kHiddenSize} * dsv41_k7::kTp8ExpertInter * sizeof(uint8_t);
static_assert(kTargetGatePanelBytes == 3932160);
static_assert(kTargetSharedPanelBytes == 1474560);
inline bool is_moe_panel(std::string_view name)
{
    return name=="shared_w1" || name=="shared_w3" || name=="shared_w2" || name=="gate_weight";
}

// Gate is N x K BF16. The same ND-to-NZ transform as the old preload
// gives consecutive 16-column by K16 tiles for the two right banks.
inline void pack_moe_panel(std::string_view name, const void* src, void* dst, size_t bytes)
{
    auto* out = static_cast<uint8_t*>(dst);
    const auto* in = static_cast<const uint8_t*>(src);
    if (name=="gate_weight") {
        if (bytes!=kTargetGatePanelBytes) throw std::invalid_argument("Gate panel extent");
        for (int n=0;n<384;n+=32)
            for (int k=0;k<5120;k+=16)
                for (int col=n;col<n+32;++col) {
                    std::memcpy(out,in+(col*5120+k)*2,32);
                    out+=32;
                }
        return;
    }
    // Source NZ groups of 32 columns become two N16 by K32 tiles.
    // Shared Down uses five such groups per owner. Scales stay in place.
    const bool down=name=="shared_w2";
    const int K=down ? dsv41_k7::PacketAbiContract::kTargetMoeSharedK : dsv41_k7::kHiddenSize;
    const int N=down ? dsv41_k7::kHiddenSize : dsv41_k7::kTp8ExpertInter;
    const int width=down ? 160 : 32;
    if (!is_moe_panel(name) || bytes!=static_cast<size_t>(K*N))
        throw std::invalid_argument("Shared projection panel extent");
    for (int n=0;n<N;n+=width)
        for (int k=0;k<K;k+=32)
            for (int col=n;col<n+width;++col) {
                const auto* stripe=in+(col/32*K+k)*32+col%32;
                for(int j=0;j<32;++j) *out++=stripe[j*32];
            }
}
} // namespace dsv41_k7::runtime
