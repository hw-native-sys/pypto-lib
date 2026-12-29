#pragma once

#include <cstddef>
#include <cstdint>

#include "weights_mmap.hpp"

namespace dsv41_k7::runtime {

inline constexpr unsigned kExpertLoaderThreads = 16;

struct ExpertWeightBuffers {
    void* payload;
    size_t payload_bytes;
    void* scales;
    size_t scale_bytes;
};

struct ExpertWeightLoadStats {
    size_t experts;
    size_t source_bytes;
    size_t uploaded_bytes;
    double wall_seconds;
};

struct ExpertBankFormat {
    const char* name;
    size_t packed_bytes;
    size_t compact_bytes;
    void (*pack)(const uint8_t*, uint8_t*);
};

struct InterleavedExpertBuffer {
    void* data;
    size_t bytes;
    size_t expert_bytes;
    void (*pack)(const uint8_t* payload, const uint8_t* scales, uint8_t* destination);
};

// Maps the selected range, packs into two pinned slots and retires both H2D
// streams before returning. The caller owns the already selected ACL context.
ExpertWeightLoadStats stream_expert_weights(const Weights& weights, uint32_t rank,
                                           size_t first_expert, size_t expert_count,
                                           const ExpertBankFormat& payload, const ExpertBankFormat& scales,
                                           const ExpertWeightBuffers& destination);
ExpertWeightLoadStats stream_interleaved_expert_weights(const Weights& weights, uint32_t rank,
                                                       size_t first_expert, size_t expert_count,
                                                       const ExpertBankFormat& payload, const ExpertBankFormat& scales,
                                                       const InterleavedExpertBuffer& destination);
}  // namespace dsv41_k7::runtime
