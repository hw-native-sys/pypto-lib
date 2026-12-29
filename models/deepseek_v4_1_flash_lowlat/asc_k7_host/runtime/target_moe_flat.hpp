// Copyright (c) PyPTO Contributors.
#pragma once
#include <cstdint>
#include <limits>
#include <stdexcept>
namespace dsv41_k7::runtime {
// Use the same view as the producer. start_offset is in elements, while
// buffer.size and the extent of a leaf binding are byte counts.
template<class Tensor>
inline uint64_t moe_flat_address(const Tensor& v, uint64_t bytes, uint64_t element_bytes=1) {
    const uint64_t size=v.buffer.size, addr=v.buffer.addr;
    if (!addr || !bytes || !element_bytes || bytes>size ||
        v.start_offset>(size-bytes)/element_bytes ||
        addr>std::numeric_limits<uint64_t>::max()-size)
        throw std::invalid_argument("Invalid Target MoE view");
    return addr+v.start_offset*element_bytes;
}
} // namespace dsv41_k7::runtime
