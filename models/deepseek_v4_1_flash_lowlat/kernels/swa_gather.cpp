// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Shared FP8 window gather and BF16 dequantization.
#include <cstdint>
#include <pto/pto-inst.hpp>
#include "tensor.h"
#include "intrinsic.h"

using namespace pto;

namespace {
template <typename T, int R, int C>
using Vec = Tile<TileType::Vec, T, R, C>;
template <typename T, int R, int C>
using GM = GlobalTensor<T, TileShape2D<T, R, C>, BaseShape2D<T, R, C>>;

template <typename T>
__aicore__ inline __gm__ T* data(__gm__ int64_t* args, int index) {
    auto tensor = reinterpret_cast<__gm__ Tensor*>(args[index]);
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

#if defined(__DAV_VEC__)
template <int GroupShift, typename Values, typename Scales>
__tf__ __aicore__ inline void multiply_groups(
    typename Values::TileDType __out__ dst, typename Values::TileDType __in__ src,
    typename Scales::TileDType __in__ scales) {
    __ubuf__ float* output = (__ubuf__ float*)__cce_get_tile_ptr(dst);
    __ubuf__ float* input = (__ubuf__ float*)__cce_get_tile_ptr(src);
    __ubuf__ float* factors = (__ubuf__ float*)__cce_get_tile_ptr(scales);
#if defined(__CPU_SIM)
    for (int element = 0; element < Values::Rows * Values::Cols; ++element) {
        output[element] = input[element] * factors[element >> GroupShift];
    }
#else
    __VEC_SCOPE__ {
        RegTensor<uint32_t> index;
        RegTensor<float> value, factor, result;
        MaskReg full = pset_b32(PAT_ALL);
        vci((vector_s32&)index, 0, INC_ORDER);
        vshrs(index, index, (uint32_t)GroupShift, full, MODE_ZEROING);
        for (uint16_t chunk = 0; chunk < Values::Rows * Values::Cols / 64; ++chunk) {
            vlds(value, input, chunk * 64, NORM);
            vgather2(factor, factors + chunk * (64 >> GroupShift), index, full);
            vmul(result, value, factor, full, MODE_ZEROING);
            vsts(result, output, chunk * 64, NORM_B32, full);
        }
    }
#endif
}

constexpr int Rows = 4;
constexpr int Width = 512;
constexpr int ScaleCols = Width / 32;
constexpr int RowBytes = Width + 2 * ScaleCols;
constexpr int MaxKeys = 133;
constexpr int ChunkKeys = 32;

__aicore__ inline void gather(__gm__ int64_t* args)
{
    auto* cache = data<uint8_t>(args, 0);
    auto* slots = data<int32_t>(args, 1);
    auto* out = data<bfloat16_t>(args, 2);
    int pages = args[3];
    int start = args[4];
    Vec<float8_e4m3_t, Rows, Width> payload;
    Vec<bfloat16_t, Rows, ScaleCols> scales;
    Vec<float, Rows, ScaleCols> factors;
    Vec<float, Rows, Width> values;
    Vec<bfloat16_t, Rows, Width> output;
    Vec<bfloat16_t, 1, Width> zero;
    TASSIGN(payload, 0);
    TASSIGN(scales, 2048);
    TASSIGN(factors, 2304);
    TASSIGN(values, 2560);
    TASSIGN(output, 10752);
    TASSIGN(zero, 14848);
    TEXPANDS(zero, static_cast<bfloat16_t>(0));
    pipe_barrier(PIPE_ALL);
    for (int begin = get_block_idx(args) * Rows; begin < ChunkKeys; begin += get_block_num(args) * Rows) {
        dcci(slots + begin, SINGLE_CACHE_LINE);
        int valid[Rows];
        for (int lane = 0; lane < Rows; ++lane) {
            int position = begin + lane;
            int slot = slots[position];
            valid[lane] = (slot >= 0 && slot < pages && start + position < MaxKeys);
            if (!valid[lane]) slot = 0;
            Vec<float8_e4m3_t, 1, Width> row;
            Vec<bfloat16_t, 1, ScaleCols> scale;
            TASSIGN(row, lane * Width);
            TASSIGN(scale, 2048 + lane * 2 * ScaleCols);
            auto* source = cache + slot * RowBytes;
            GM<float8_e4m3_t, 1, Width> src(reinterpret_cast<__gm__ float8_e4m3_t*>(source));
            GM<bfloat16_t, 1, ScaleCols> codes(reinterpret_cast<__gm__ bfloat16_t*>(source + Width));
            TLOAD(row, src);
            TLOAD(scale, codes);
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        TCVT(factors, scales, RoundMode::CAST_RINT);
        TCVT(values, payload, RoundMode::CAST_RINT);
        multiply_groups<5, decltype(values), decltype(factors)>(values.data(), values.data(), factors.data());
        TCVT(output, values, RoundMode::CAST_RINT);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        for (int lane = 0; lane < Rows; ++lane) {
            GM<bfloat16_t, 1, Width> dst(out + (begin + lane) * Width);
            Vec<bfloat16_t, 1, Width> row;
            TASSIGN(row, 10752 + lane * Width * sizeof(bfloat16_t));
            if (valid[lane]) TSTORE(dst, row);
            else TSTORE(dst, zero);
        }
        pipe_barrier(PIPE_ALL);
    }
}
#endif
}  // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
#ifdef __DAV_VEC__
    gather(args);
#endif
}
