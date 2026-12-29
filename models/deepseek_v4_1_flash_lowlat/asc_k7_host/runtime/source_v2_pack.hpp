#pragma once
#include "ascend_kernels/mla/source_v2_layout.hpp"
#include "reuse_pack.hpp"
#include <array>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace dsv41_k7::runtime::source_v2 {
inline constexpr std::array<std::string_view, 8> components = {"wkv",  "wkv_scale",  "wq_a",       "wq_a_scale",
                                                               "wq_b", "wq_b_scale", "index_wq_b", "index_wq_b_scale"};
inline bool component(std::string_view key) {
    for (auto k : components)
        if (key == k)
            return true;
    return false;
}

class Image {
    unsigned seen_ = 0;
    std::vector<std::byte> bytes_{static_cast<size_t>(Front::bytes)};

    // Producer weights on disk are NZ [N32, K, 32]. Transform complete
    // 32x32 byte squares into the same K32/N16 order as the native main
    // query. No scale, normalization or value conversion occurs here.
    static void index_square(std::byte *out, const std::byte *in) {
        for (int k = 0; k < 32; ++k)
            for (int n = 0; n < 32; ++n)
                out[n * 32 + k] = in[k * 32 + n];
    }

  public:
    void append(std::string_view name, const std::byte *src, size_t bytes) {
        int key = 0;
        while (key < 8 && name != components[key])
            ++key;
        constexpr int tiles[] = {8, 20, 32, 32};
        constexpr int offset[] = {0, 8 * Front::qa, Front::main, Front::index};
        if (key == 8 || (seen_ & (1u << key)))
            throw std::invalid_argument("bad Source operand");
        const bool scale = key & 1;
        const int kind = key / 2;
        const int pitch = kind < 2 ? Front::qa : Front::qb;
        const int width = pitch / 33 * (scale ? 1 : 32);
        if (bytes != size_t(tiles[kind] * width))
            throw std::invalid_argument("Source size");
        seen_ |= 1u << key;
        std::vector<std::byte> temp;
        if (key == 2) {
            temp.resize(bytes);
            pack_reuse_qa(temp.data(), src);
            src = temp.data();
        }
        for (int b = 0; b < tiles[kind]; ++b) {
            const auto *in = src + b * width;
            auto *out = bytes_.data() + offset[kind] + b * pitch + (scale ? pitch - width : 0);
            if (key == 6) {
                for (int k = 0; k < 40; ++k)
                    for (int n = 0; n < 4; ++n)
                        index_square(out + (4 * k + n) * 1024, in + (n * 40 + k) * 1024);
            } else {
                std::memcpy(out, in, width);
            }
        }
    }
    std::vector<std::byte> take() && {
        if (seen_ != 255)
            throw std::invalid_argument("incomplete Source image");
        return std::move(bytes_);
    }
};
} // namespace dsv41_k7::runtime::source_v2
