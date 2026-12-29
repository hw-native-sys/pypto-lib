// Copyright (c) PyPTO Contributors.
#pragma once

#include "ascend_kernels/mla/reuse_v2/packet.hpp"
#include "reuse_pack.hpp"

#include <array>
#include <stdexcept>
#include <string_view>
#include <vector>
#include <utility>

namespace dsv41_k7::runtime::reuse_v2 {
inline constexpr std::array<std::string_view, 10> components = {
    "wq_a", "wq_a_scale", "wkv", "wkv_scale", "wq_b", "wq_b_scale", "wo_a", "wo_a_scale", "wo_b", "wo_b_scale"};
inline bool component(std::string_view name) {
    for (auto key : components)
        if (key == name)
            return true;
    return false;
}

// One contiguous OA N32 per cluster, with both K2048 accumulations.
class Image {
    unsigned seen_ = 0;
    std::vector<std::byte> bytes_{static_cast<size_t>(Bank::bytes)};

  public:
    void append(std::string_view name, const std::byte *src, size_t bytes) {
        unsigned i = 0;
        while (i < components.size() && name != components[i])
            ++i;
        constexpr size_t sizes[] = {1280 * 5120, 512 * 5120, 4096 * 1280, 4096 * 1024, 1024 * 5120};
        const bool codes = (i & 1) != 0;
        if (i >= components.size() || (seen_ & (1u << i)) || bytes != sizes[i / 2] / (codes ? 32 : 1))
            throw std::invalid_argument("invalid Reuse weight component");
        seen_ |= 1u << i;
        std::vector<std::byte> qa;
        if (i == 0) {
            qa.resize(bytes);
            pack_reuse_qa(qa.data(), src);
            src = qa.data();
        }
        auto *dst = bytes_.data();
        constexpr int qb = 28 * Bank::qa, output = qb + 32 * Bank::qb;
        if (i < 4) {
            const int count = i < 2 ? 20 : 8;
            const int start = i < 2 ? 0 : 20 * Bank::qa;
            const int size = bytes / count;
            for (int t = 0; t < count; ++t)
                std::memcpy(dst + start + t * Bank::qa + (codes ? Bank::qa - size : 0), src + t * size, size);
            return;
        }
        if (i < 6) {
            // Group two heads per eight clusters. The eighth receives
            // the two D64 rotary tails, the first seven take the D448 body.
            for (int b = 0; b < 32; ++b) {
                auto *block = dst + qb + b * Bank::qb;
                for (int half = 0; half < 2; ++half) {
                    const int band = (b % 8) * 2 + half;
                    const int part = (b / 8) * 16 + (band >= 14 ? 7 + 8 * half : band + band / 7);
                    if (codes) {
                        std::memcpy(block + 98304 + half * 2560, src + part * 2560, 2560);
                    } else {
                        for (int k = 0; k < 40; ++k) {
                            const int offset = (k * 2 + half) * 2048;
                            const int source = (part / 2 * 80 + 2 * k + (part % 2)) * 2048;
                            std::memcpy(block + offset + (k >= 24 ? 5120 : 0), src + source, 2048);
                        }
                    }
                }
            }
            return;
        }
        for (int b = 0; b < 32; ++b) {
            const int tile = (b / 8) * 4 + b % 4, upper = (b >> 2) & 1;
            auto *target = dst + output + b * Bank::full;
            if (i >= 8) {
                const int count = codes ? 5120 : 163840;
                std::memcpy(target + (codes ? 163840 : 0), src + (tile * 2 + upper) * count, count);
            } else if (codes) {
                std::memcpy(target + Bank::ob + 131072, src + (2 * tile + upper) * 4096, 4096);
            } else {
                for (int k = 0; k < 128; ++k)
                    std::memcpy(target + Bank::ob + k * 1024, src + tile * 262144 + k * 2048 + upper * 1024, 1024);
            }
        }
    }
    std::vector<std::byte> take() && {
        if (seen_ != (1u << components.size()) - 1)
            throw std::logic_error("incomplete Reuse image");
        return std::move(bytes_);
    }
};
} // namespace dsv41_k7::runtime::reuse_v2
