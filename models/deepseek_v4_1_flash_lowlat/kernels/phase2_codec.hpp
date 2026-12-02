// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once

#include <cstdint>
#include "intrinsic.h"
#include "tensor.h"

namespace dsv41 {
enum DraftMode { DraftDisabled, DraftPropose, DraftSeedContext };

template <typename T>
__aicore__ inline __gm__ T* phase2_data(__gm__ int64_t* args, int i)
{
    auto* tensor = reinterpret_cast<__gm__ Tensor*>(args[i]);
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

__aicore__ inline int32_t load_device_i32(__gm__ const int32_t* ptr)
{
#if defined(__CCE_AICORE__) && !defined(__CPU_SIM) && !defined(__COSTMODEL)
    auto* word = reinterpret_cast<__gm__ uint32_t*>(const_cast<__gm__ int32_t*>(ptr));
    return static_cast<int32_t>(__builtin_cce_ld_dev(word, 0));
#else
    return *ptr;
#endif
}

__aicore__ inline uint32_t float_bits(float value)
{
    union { float f; uint32_t u; } cast{value};
    return cast.u;
}

__aicore__ inline float float_value(uint32_t bits)
{
    union Cast { uint32_t u; float f; };
    Cast cast{bits};
    return cast.f;
}

__aicore__ inline uint16_t bf16_bits(float value)
{
    uint32_t bits = float_bits(value);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return (bits >> 16) | 0x40u;
    return (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
}

__aicore__ inline float bf16_value(uint16_t bits)
{
    return float_value(static_cast<uint32_t>(bits) << 16);
}

__aicore__ inline float abs_value(float value)
{
    return float_value(float_bits(value) & 0x7fffffffu);
}

__aicore__ inline float e8_value(uint8_t code)
{
    if (code == 0) return float_value(0x00400000u);
    return float_value(static_cast<uint32_t>(code) << 23);
}

__aicore__ inline int fp4_code(float value, int tie)
{
    const float boundaries[] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f};
    float magnitude = abs_value(value);
    int code = 0;
    for (int i = 0; i < 7; ++i) {
        if (magnitude > boundaries[i] || (magnitude == boundaries[i] && (tie == 2 || (tie == 1 && ((i + 1) & 1) == 0)))) {
            code = i + 1;
        }
    }
    return code | ((float_bits(value) >> 28) & 8u);
}

__aicore__ inline float fp4_value(int code)
{
    const float levels[] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    return (code & 8) ? -levels[code & 7] : levels[code & 7];
}

__aicore__ inline float source_value(uint16_t value) { return bf16_value(value); }
__aicore__ inline float source_value(float value) { return value; }

template <typename Source, typename Angle>
__aicore__ inline float rotate_element(
    Source source, Angle cos, Angle sin, int col, int width, bool round)
{
    float value = source_value(source[col]);
    if (col >= width - 64) {
        int pair = (col - (width - 64)) / 2;
        float other = source_value(source[col ^ 1]);
        value = value * cos[pair] + ((col & 1) ? other : -other) * sin[pair];
        if (round) value = bf16_value(bf16_bits(value));
    }
    return value;
}

template <int Width, int Group, bool E8, typename Source, typename Angle, typename Output>
__aicore__ inline void encode_fp4(
    Source source, Angle cos, Angle sin, Output dst, int tie, bool round_rope,
    Output separate_scales = nullptr, bool apply_rope = true)
{
    for (int group = 0; group < Width / Group; ++group) {
        float values[Group];
        float maximum = 0.0f;
        for (int i = 0; i < Group; ++i) {
            const int col = group * Group + i;
            values[i] = apply_rope ? rotate_element(source, cos, sin, col, Width, round_rope)
                                   : source_value(source[col]);
            float magnitude = abs_value(values[i]);
            if (magnitude > maximum) maximum = magnitude;
        }
        float scale = maximum / 6.0f;
        if constexpr (E8) {
            uint32_t bits = float_bits(scale);
            uint32_t code = (bits >> 23) + ((bits & 0x7fffffu) != 0);
            if (code < 1) code = 1;
            if (code > 254) code = 254;
            auto* scales = separate_scales ? separate_scales : dst + Width / 2;
            scales[group] = code;
            scale = e8_value(code);
        } else {
            if (scale < 0.001953125f) scale = 0.001953125f;
            uint16_t bits = bf16_bits(scale);
            dst[Width / 2 + group * 2] = bits & 255;
            dst[Width / 2 + group * 2 + 1] = bits >> 8;
            scale = bf16_value(bits);
        }
        float reciprocal = 1.0f / scale;
        for (int i = 0; i < Group; i += 2) {
            dst[(group * Group + i) / 2] =
                fp4_code(values[i] * reciprocal, tie) | (fp4_code(values[i + 1] * reciprocal, tie) << 4);
        }
    }
}

__aicore__ inline void flush_row(__gm__ void* address, int bytes)
{
    uintptr_t base = reinterpret_cast<uintptr_t>(address);
    for (uintptr_t line = base & ~uintptr_t(63); line < base + bytes; line += 64) {
        dcci(reinterpret_cast<__gm__ void*>(line), SINGLE_CACHE_LINE);
    }
}

__aicore__ inline int physical_key(
    int logical, int anchor, int ratio, int row, int page_rows,
    __gm__ int32_t* pages, int page_count, int history_rows)
{
    if (logical < 0) return -1;
    int last = logical * ratio + ratio - 1;
    if (last >= anchor) return last - anchor <= row ? history_rows + last - anchor : -1;
    int page = logical / page_rows;
    if (page >= page_count) return -1;
    int block = pages[page];
    if (block < 0 || block >= history_rows / page_rows) return -1;
    return block * page_rows + logical % page_rows;
}
}  // namespace dsv41
