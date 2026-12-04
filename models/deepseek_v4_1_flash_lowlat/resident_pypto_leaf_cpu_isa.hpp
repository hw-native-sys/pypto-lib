// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.


#pragma once

// Host semantics for the emitted arithmetic and promotion DMA. No CANN symbols
// are linked. Hardware instruction selection is verified in the ELF audit.
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

#define __DAV_VEC__ 1
#define __DAV_CUBE__ 1
#define __tf__
#define __aicore__
#define __ubuf__
#define __gm__
#define __VEC_SCOPE__
#define AICORE

using bfloat16_t = uint16_t;
using MaskReg = uint64_t;
enum { PAT_ALL = 64, PAT_VL1 = 1, PAT_VL8 = 8, PAT_VL16 = 16, PAT_VL32 = 32 };
enum {
    NORM, UNPK_B16, PART_EVEN, MODE_ZEROING, NORM_B32, ONEPT_B32, PK_B32, POS_LOWEST, ROUND_R, RS_DISABLE, INC_ORDER,
    BRC_B32
};
enum { PIPE_MTE2, PIPE_MTE3, PIPE_S, PIPE_ALL, PIPE_V };
enum { EVENT_ID0, EVENT_ID1, VST_VLD };
enum class cache_line_t { SINGLE_CACHE_LINE };

inline std::vector<int> events;
inline void set_flag(int from, int to, int) { events.push_back(10 * from + to); }
inline void wait_flag(int from, int to, int) { events.push_back(100 + 10 * from + to); }
inline void pipe_barrier(int) { events.push_back(200); }
inline void dcci(void *, cache_line_t) { events.push_back(300); }
inline void mem_bar(int) { events.push_back(600); }

template <typename T>
using RegTensor = std::array<T, 64>;
inline MaskReg pset_b32(unsigned pattern) { return pattern == 64 ? UINT64_MAX : (uint64_t{1} << pattern) - 1; }
inline MaskReg pset_b16(unsigned pattern) { return pset_b32(pattern); }
inline bool enabled(MaskReg p, unsigned lane) { return (p >> lane) & 1; }
template <typename T> inline void vbr(RegTensor<T> &out, T value) { out.fill(value); }
inline void vci(RegTensor<int32_t> &out, int32_t base, int)
{
    for (unsigned lane = 0; lane < out.size(); ++lane) out[lane] = base + static_cast<int32_t>(lane);
}

template <typename T>
inline void vlds(RegTensor<T> &out, const T *base, int offset, int dist)
{
    if (dist == BRC_B32) out.fill(base[offset]);
    else std::memcpy(out.data(), base + offset, sizeof(out));
}

inline float widen(bfloat16_t word)
{
    const uint32_t bits = uint32_t(word) << 16;
    float converted;
    std::memcpy(&converted, &bits, sizeof(bits));
    return converted;
}

inline bfloat16_t narrow(float value)
{
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7fffffffu) > 0x7f800000u) return (bits >> 16) | 0x40;
    return (bits + 0x7fffu + ((bits >> 16) & 1)) >> 16;
}

inline void vcvt(RegTensor<float> &out, const RegTensor<bfloat16_t> &in, MaskReg mask, int)
{
    for (unsigned lane = 0; lane < out.size(); ++lane) out[lane] = enabled(mask, lane) ? widen(in[lane]) : 0.0f;
}
inline void vcvt(RegTensor<bfloat16_t> &out, const RegTensor<float> &in, MaskReg mask, int, int, int)
{
    for (unsigned lane = 0; lane < out.size(); ++lane) out[lane] = enabled(mask, lane) ? narrow(in[lane]) : 0;
}
inline void vmul(RegTensor<float> &out, const RegTensor<float> &a, const RegTensor<float> &b, MaskReg mask, int)
{
    for (unsigned lane = 0; lane < out.size(); ++lane) out[lane] = enabled(mask, lane) ? a[lane] * b[lane] : 0.0f;
}
inline void vmula(RegTensor<float> &out, const RegTensor<float> &a, const RegTensor<float> &b, MaskReg mask, int)
{
    for (unsigned lane = 0; lane < out.size(); ++lane)
        out[lane] = enabled(mask, lane) ? std::fma(a[lane], b[lane], out[lane]) : 0.0f;
}
inline void vmuls(RegTensor<float> &out, const RegTensor<float> &in, float scalar, MaskReg mask, int)
{
    for (unsigned lane = 0; lane < out.size(); ++lane) out[lane] = enabled(mask, lane) ? in[lane] * scalar : 0.0f;
}
inline void vsqrt(RegTensor<float> &out, const RegTensor<float> &in, MaskReg mask, int)
{
    for (unsigned lane = 0; lane < out.size(); ++lane) out[lane] = enabled(mask, lane) ? std::sqrt(in[lane]) : 0.0f;
}
inline void vdiv(RegTensor<float> &out, const RegTensor<float> &a, const RegTensor<float> &b, MaskReg mask, int)
{
    for (unsigned lane = 0; lane < out.size(); ++lane) out[lane] = enabled(mask, lane) ? a[lane] / b[lane] : 0.0f;
}
inline void vadd(RegTensor<float> &out, const RegTensor<float> &a, const RegTensor<float> &b, MaskReg mask, int)
{
    for (unsigned lane = 0; lane < out.size(); ++lane) out[lane] = enabled(mask, lane) ? a[lane] + b[lane] : 0.0f;
}
inline void vexp(RegTensor<float> &out, const RegTensor<float> &in, MaskReg mask, int)
{
    for (unsigned lane = 0; lane < out.size(); ++lane) out[lane] = enabled(mask, lane) ? std::exp(in[lane]) : 0.0f;
}
inline void vadds(RegTensor<float> &out, const RegTensor<float> &in, float add, MaskReg mask, int)
{
    for (unsigned lane = 0; lane < out.size(); ++lane) out[lane] = enabled(mask, lane) ? in[lane] + add : 0.0f;
}
inline void vcadd(RegTensor<float> &out, RegTensor<float> values, MaskReg, int)
{
    for (unsigned size = 32; size; size /= 2)
        for (unsigned i = 0; i < size; ++i) values[i] = values[2 * i] + values[2 * i + 1];
    out.fill(0);
    out[0] = values[0];
}
template <typename T> inline void vdup(RegTensor<T> &out, const RegTensor<T> &in, MaskReg, int, int)
{
    out.fill(in[0]);
}
inline void vcmax(RegTensor<float> &out, const RegTensor<float> &in, MaskReg mask)
{
    float maximum = -INFINITY;
    for (unsigned lane = 0; lane < in.size(); ++lane)
        if (enabled(mask, lane)) maximum = std::fmax(maximum, in[lane]);
    out[0] = maximum;
}
inline void vcmin(RegTensor<int32_t> &out, const RegTensor<int32_t> &in, MaskReg mask)
{
    int32_t minimum = INT32_MAX;
    for (unsigned lane = 0; lane < in.size(); ++lane)
        if (enabled(mask, lane)) minimum = std::min(minimum, in[lane]);
    out[0] = minimum;
}

inline void vcmp_eq(MaskReg &result, const RegTensor<float> &a, const RegTensor<float> &b, MaskReg mask)
{
    result = 0;
    for (unsigned lane = 0; lane < a.size(); ++lane)
        if (enabled(mask, lane) && a[lane] == b[lane]) result |= uint64_t{1} << lane;
}

template <typename T>
inline void vsel(RegTensor<T> &out, const RegTensor<T> &first, const RegTensor<T> &second, MaskReg mask)
{
    for (unsigned lane = 0; lane < out.size(); ++lane) out[lane] = enabled(mask, lane) ? first[lane] : second[lane];
}
template <typename T>
inline void vsts(const RegTensor<T> &in, T *base, int offset, int, MaskReg mask)
{
    for (unsigned lane = 0; lane < in.size(); ++lane)
        if (enabled(mask, lane)) base[offset + lane] = in[lane];
}

namespace pto {
enum class TileType { Vec };
enum class Layout { ND };
enum class BLayout { RowMajor };
enum class SLayout { NoneBox };
enum class PadValue { Null };
enum class CompactMode { Null };
enum class RoundMode { CAST_ROUND, CAST_RINT };
enum class SaturationMode { OFF };
enum class TLoadL2Hint { NotAllocKeep, NotAllocDrop };
enum class TStoreL2Hint { NotAllocClean };

template <int64_t... Sizes>
struct Shape {
    std::array<int64_t, sizeof...(Sizes)> extents{Sizes...};
    Shape() = default;
    template <typename... Args> explicit Shape(Args... args) : extents{args...} {}
};
template <int64_t... Sizes>
using Stride = Shape<Sizes...>;

template <typename T, typename S, typename D, Layout L>
struct GlobalTensor {
    T *ptr;
    int64_t row_stride;
    GlobalTensor(T *address, S, D stride) : ptr(address), row_stride(stride.extents[3]) {}
    T *data() const { return ptr; }
};

alignas(64) inline std::array<uint8_t, 256 * 1024> ub;

template <TileType, typename T, int Rows, int Cols, BLayout, int, int, SLayout, int, PadValue, CompactMode>
struct Tile {
    using Element = T;
    static constexpr int rows = Rows, cols = Cols, size = Rows * Cols;
    T *values = nullptr;
    Tile(int64_t, int64_t) {}
    T GetValue(int offset) const { return values[offset]; }
};

template <typename T> void TASSIGN(T &vec, uint64_t offset)
{
    vec.values = reinterpret_cast<typename T::Element *>(ub.data() + offset);
}
template <typename T, typename G> void TLOAD(T &vec, G &input)
{
    events.push_back(400);
    for (int row = 0; row < T::rows; ++row)
        std::copy_n(input.data() + row * input.row_stride, T::cols, vec.values + row * T::cols);
}
template <TLoadL2Hint, typename T, typename G> void TLOAD(T &vec, G &input)
{
    TLOAD(vec, input);
}
template <typename G, typename T> void TSTORE(G &output, const T &vec)
{
    events.push_back(500);
    for (int row = 0; row < T::rows; ++row)
        std::copy_n(vec.values + row * T::cols, T::cols, output.data() + row * output.row_stride);
}
template <TStoreL2Hint, typename G, typename T> void TSTORE(G &output, const T &vec)
{
    TSTORE(output, vec);
}
template <typename T, typename E> void TEXPANDS(T &out, E value)
{
    std::fill_n(out.values, T::size, value);
}
template <typename Out, typename In> void TCVT(Out &out, const In &in, RoundMode, SaturationMode)
{
    for (int lane = 0; lane < Out::size; ++lane) {
        if constexpr (sizeof(typename Out::Element) == 2) out.values[lane] = narrow(in.values[lane]);
        else out.values[lane] = widen(in.values[lane]);
    }
}
template <typename T> void TMUL(T &out, const T &left, const T &right)
{
    for (int lane = 0; lane < T::size; ++lane) out.values[lane] = left.values[lane] * right.values[lane];
}
template <typename T> void TMULS(T &out, const T &in, float factor)
{
    for (int lane = 0; lane < T::size; ++lane) out.values[lane] = in.values[lane] * factor;
}
template <typename T> void TADDS(T &out, const T &in, float add)
{
    for (int lane = 0; lane < T::size; ++lane) out.values[lane] = in.values[lane] + add;
}
template <typename T> void TRSQRT(T &out, const T &in)
{
    for (int lane = 0; lane < T::size; ++lane) out.values[lane] = 1.0f / std::sqrt(in.values[lane]);
}
template <typename Out, typename In> void TCOLSUM(Out &out, const In &in)
{
    std::array<float, In::cols> sum{};
    for (int row = 0; row < In::rows; ++row)
        for (int col = 0; col < In::cols; ++col)
            sum[col] += in.values[row * In::cols + col];
    std::copy(sum.begin(), sum.end(), out.values);
}

template <typename T, int R, int C>
struct CubeTile {
    static constexpr int Rows = R, Cols = C;
    int valid_rows = R, valid_cols = C;
    std::array<T, R * C> values{};
};

inline float mad_operand(bfloat16_t value) { return widen(value); }
inline float mad_operand(float value)
{
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7f800000u) != 0x7f800000u) bits = (bits + 4096) & 0xffffe000u;
    std::memcpy(&value, &bits, sizeof(bits));
    return value;
}

template <bool First, typename Acc, typename Left, typename Right>
void Mad(Acc &acc, const Left &a, const Right &b)
{
    for (int row = 0; row < acc.valid_rows; ++row) {
        for (int col = 0; col < acc.valid_cols; ++col) {
            const auto at = row * Acc::Cols + col;
            float value = First ? 0.0f : acc.values[at];
            for (int k = 0; k < Left::Cols; ++k)
                value = std::fma(mad_operand(a.values[row * Left::Cols + k]),
                                 mad_operand(b.values[k * Right::Cols + col]), value);
            acc.values[at] = value;
        }
    }
}

template <typename Acc, typename Left, typename Right> void TMATMUL(Acc &acc, Left &a, Right &b)
{
    Mad<true>(acc, a, b);
}
template <typename Acc, typename Left, typename Right> void TMATMUL_ACC(Acc &acc, Acc &prior, Left &a, Right &b)
{
    if (&acc != &prior) acc = prior;
    Mad<false>(acc, a, b);
}
}
