// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Launch adapter for the DeepGEMM-Ascend kernel used by DeepInfer.
#define ASCENDC_DUMP 0
#define ASCENDC_TILING_KEY_VAR_IMPL 0

#include "tensor.h"
#include "intrinsic.h"
#include <deep_gemm/fp8_gemm.hpp>

namespace {
using namespace deep_gemm;

constexpr int InputWidth = 15360;
constexpr int OutputWidth = 5120;

template <typename T>
__aicore__ __gm__ T* data(__gm__ int64_t* args, int index) {
    const auto* tensor = reinterpret_cast<__gm__ Tensor*>(args[index]);
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

template <uint32_t M, uint32_t MadN, uint32_t ScaleGroups, uint32_t AccStages>
__aicore__ void project(__gm__ int64_t* args) {
    fp8_gemm_impl<Major::K, Major::K, 0, OutputWidth, InputWidth,
                  M, 160, 256, M, MadN, 128, 4, 2, ScaleGroups, 2, AccStages, 32,
                  asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, asc_load_l2_cache_mode::NOTALLOC_KEEP,
                  asc_store_l2_cache_mode::NOTALLOC_CLEAN, false, GemmType::Normal,
                  float8_e4m3_t, bfloat16_t, epilogue::operators::Identity, 256, true, true>(
        {InputWidth, reinterpret_cast<uintptr_t>(data<float8_e4m3_t>(args, 0))},
        {InputWidth, reinterpret_cast<uintptr_t>(data<float8_e4m3_t>(args, 1))},
        data<int16_t>(args, 2), data<int16_t>(args, 3),
        {OutputWidth, reinterpret_cast<uintptr_t>(data<bfloat16_t>(args, 4))},
        M, OutputWidth, InputWidth, nullptr, 1, {}, get_block_idx(args));
}
} // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    const auto rows = reinterpret_cast<__gm__ Tensor*>(args[0])->shapes[0];
    if (rows == 32) {
        project<32, 160, 60, 1>(args);
    } else if (rows == 64) {
        project<64, 160, 60, 1>(args);
    } else if (rows == 128) {
        project<128, 160, 49, 1>(args);
    } else if (rows == 256) {
        project<256, 80, 14, 2>(args);
    }
}
