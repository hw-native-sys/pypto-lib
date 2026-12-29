// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once

#include "mxfp8_projection_m16.hpp"

namespace mk1 {
constexpr int Clusters = 32;
constexpr int QaPanelUb = 28 * 1024;
constexpr int QaPanelLocal = 4;
constexpr uint16_t MergePayloadFlag = 0;
// Reserve the high L1 key banks above the longest live Q-A/KV and Q-B tiles.
constexpr int RouteFKeyBase = 424 * 1024;
constexpr int QbL1Retired = 15;

namespace early_o {
constexpr int OaWeightBytes = 1024 * 64;
constexpr int OaScaleBytes = 1024 / 32 * 64;
constexpr int OaBlockBytes = OaWeightBytes + OaScaleBytes;
constexpr int ObWeightBytes = 256 * 160;
constexpr int ObScaleBytes = 256 / 32 * 160;
constexpr int ObBlockBytes = ObWeightBytes + ObScaleBytes;
constexpr int DoubleActivationBase = 388 * 1024;
constexpr int ActivationPitch = 16 * 1024 + 512;
constexpr int OaBase = 82 * 1024;
constexpr int SecondObBase = 346 * 1024;
static_assert(OaBase + 4 * OaBlockBytes == SecondObBase);
static_assert(ObBlockBytes <= 64 * 1024);
static_assert(SecondObBase + ObBlockBytes <= DoubleActivationBase);
static_assert(DoubleActivationBase + 2 * ActivationPitch <= RouteFKeyBase);
static_assert(ObBlockBytes <= OaBlockBytes);

__aicore__ inline constexpr int oa_weight(int slot)
{
    return OaBase + slot * OaBlockBytes;
}

__aicore__ inline constexpr int ob_weight(int slot)
{
    // On O-A owners, the last two blocks can load only after the
    // corresponding O-A weights have had their last MTE1 extraction.
    return slot == 0 ? 0 : slot == 1 ? SecondObBase : oa_weight(slot - 2);
}

__aicore__ inline constexpr int activation(int slot)
{
    return DoubleActivationBase + (slot % 2) * ActivationPitch;
}

__aicore__ inline constexpr int oa_logical_owner(int block)
{
    return block < 16 && (block & 4) == 0 ? block ^ 8 : block;
}
} // namespace early_o


struct StageArgs {
    const int64_t* values;
    int block;
    int width;

    __aicore__ inline int64_t operator[](int index) const { return values[index]; }
};

__aicore__ inline int get_block_idx(StageArgs args) { return args.block; }
__aicore__ inline int get_block_num(StageArgs args) { return args.width; }

template <typename T>
__aicore__ inline __gm__ T* data(StageArgs args, int index)
{
    auto* tensor = reinterpret_cast<__gm__ Tensor*>(args[index]);
    dcci(tensor, SINGLE_CACHE_LINE);
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

__aicore__ inline float float_arg(int64_t arg)
{
    union Bits {
        uint32_t raw;
        float value;
    };
    Bits result;
    result.raw = static_cast<uint32_t>(arg);
    return result.value;
}

__aicore__ inline void join()
{
    pto::SYNCALL<pto::SyncCoreType::Mix>();
}

}  // namespace mk1
