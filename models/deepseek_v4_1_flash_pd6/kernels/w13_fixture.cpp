/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "tensor.h"
#include "intrinsic.h"
#include <cstdint>
#include <c_api/asc_simd.h>

// The executable golden uploads a resident W13 pair and two descriptor
// templates. Only the target rank knows the address of the resident bytes.
__aicore__ inline __gm__ uint8_t* fixture_data(__gm__ int64_t* args, uint32_t index)
{
    auto* tensor = reinterpret_cast<__gm__ Tensor*>(args[index]);
    return reinterpret_cast<__gm__ uint8_t*>(tensor->buffer.addr) + tensor->start_offset;
}

extern "C" __aicore__ __attribute__((section(".text"))) void kernel_entry(__gm__ int64_t* args)
{
    const uint64_t base = reinterpret_cast<uint64_t>(fixture_data(args, 0));
    auto* headers = fixture_data(args, 1);
    for (uint32_t i = 0; i < 2; ++i) {
        auto* src = reinterpret_cast<__gm__ uint64_t*>(headers + 128 * i);
        auto* dst = reinterpret_cast<__gm__ uint64_t*>(fixture_data(args, 3 + i));
        asc_store_dev(dst, i == 0 ? base : base + asc_load_dev(src));
        for (uint32_t word = 1; word < 4; ++word) {
            asc_store_dev(dst + word, asc_load_dev(src + word));
        }
    }
    auto* down = reinterpret_cast<__gm__ uint64_t*>(fixture_data(args, 5));
    auto* gate = reinterpret_cast<__gm__ uint64_t*>(headers);
    asc_store_dev(down, reinterpret_cast<uint64_t>(fixture_data(args, 2)));
    asc_store_dev(down + 1, static_cast<uint64_t>(0x4453504b57313302ULL));
    asc_store_dev(down + 2, asc_load_dev(gate + 2) / 2);
    asc_store_dev(down + 3, asc_load_dev(gate + 3));
    asc_sync_pipe(PIPE_ALL);
}
