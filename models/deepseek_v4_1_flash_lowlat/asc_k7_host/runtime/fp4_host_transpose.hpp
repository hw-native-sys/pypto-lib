#pragma once

#include <array>
#include <cstdint>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace dsv41_k7::runtime::fp4_host {
#if defined(__aarch64__)
inline void transpose8(const std::array<uint8x8_t, 8>& input, uint8_t* output, int stride)
{
    const auto t0 = vtrn_u8(input[0], input[1]);
    const auto t1 = vtrn_u8(input[2], input[3]);
    const auto t2 = vtrn_u8(input[4], input[5]);
    const auto t3 = vtrn_u8(input[6], input[7]);
    const auto split16 = [](uint8x8_t a, uint8x8_t b) {
        return vtrn_u16(vreinterpret_u16_u8(a), vreinterpret_u16_u8(b));
    };
    const auto s0 = split16(t0.val[0], t1.val[0]);
    const auto s1 = split16(t0.val[1], t1.val[1]);
    const auto s2 = split16(t2.val[0], t3.val[0]);
    const auto s3 = split16(t2.val[1], t3.val[1]);
    const auto store = [output, stride](uint16x4_t a, uint16x4_t b, int column) {
        const auto packed = vtrn_u32(vreinterpret_u32_u16(a), vreinterpret_u32_u16(b));
        vst1_u8(output + column * stride, vreinterpret_u8_u32(packed.val[0]));
        vst1_u8(output + (column + 4) * stride, vreinterpret_u8_u32(packed.val[1]));
    };
    store(s0.val[0], s2.val[0], 0);
    store(s1.val[0], s3.val[0], 1);
    store(s0.val[1], s2.val[1], 2);
    store(s1.val[1], s3.val[1], 3);
}
#endif

template <int SourcePitch>
inline void transpose_fp4_tile(const uint8_t* source, uint8_t* destination, int source_rows)
{
    const int width = source_rows / 2;
#if defined(__aarch64__)
    const auto low = vdup_n_u8(15);
    const auto high = vdup_n_u8(240);
    for (int k = 0; k < source_rows; k += 16) {
        std::array<uint8x8_t, 8> even, odd;
        const auto* src = source + k * SourcePitch;
        for (int row = 0; row < 8; ++row) {
            const auto first = vld1_u8(src + (2 * row) * SourcePitch);
            const auto second = vld1_u8(src + (2 * row + 1) * SourcePitch);
            even[row] = vorr_u8(vand_u8(first, low), vshl_n_u8(second, 4));
            odd[row] = vorr_u8(vshr_n_u8(first, 4), vand_u8(second, high));
        }
        transpose8(even, destination + k / 2, 2 * width);
        transpose8(odd, destination + width + k / 2, 2 * width);
    }
#else
    for (int n = 0; n < 16; ++n) {
        for (int k = 0; k < source_rows; k += 2) {
            const auto first = source[k * SourcePitch + n / 2];
            const auto second = source[(k + 1) * SourcePitch + n / 2];
            const int shift = (n % 2) * 4;
            destination[n * width + k / 2] = ((first >> shift) & 15) | (((second >> shift) & 15) << 4);
        }
    }
#endif
}

}  // namespace dsv41_k7::runtime::fp4_host
