// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include "phase2_codec.hpp"

using namespace dsv41;

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
#ifdef __DAV_VEC__
    auto* cache = phase2_data<uint8_t>(args, 0);
    auto* slots = phase2_data<int32_t>(args, 1);
    auto* remap = phase2_data<int32_t>(args, 2);
    auto* total = phase2_data<int32_t>(args, 3);
    auto* gathered = phase2_data<uint16_t>(args, 4);
    auto* out = phase2_data<uint16_t>(args, 5);
    auto* flags = phase2_data<int32_t>(args, 6);
    int extent = args[7], capacity = args[8], keys_per_task = args[9], mode = args[10];
    int workers = get_block_num(args);
    if (mode == 1) extent = total[0] < 0 ? 0 : total[0];
    bool use_union = mode == 2 && total[0] >= 0;
    int jobs = (extent + keys_per_task - 1) / keys_per_task;
    for (int job = get_block_idx(args); job < jobs; job += workers) {
        int valid_count = 0;
        for (int part = 0; part < keys_per_task; ++part) {
            int key = job * keys_per_task + part;
            if (key >= extent) break;
            int slot = slots[key];
            bool valid = slot >= 0 && slot < capacity;
            if (valid) ++valid_count;
            auto* row = out + key * 512;
            if (valid && use_union) {
                auto* saved = gathered + remap[key] * 512;
                for (int i = 0; i < 512; ++i) row[i] = saved[i];
            } else if (valid) {
                auto* packed = cache + slot * 320;
                for (int group = 0; group < 32; ++group) {
                    uint16_t scale = packed[256 + 2 * group] | (uint16_t(packed[257 + 2 * group]) << 8);
                    float factor = bf16_value(scale);
                    for (int i = 0; i < 8; ++i) {
                        int col = group * 16 + i * 2;
                        int pair = packed[col / 2];
                        row[col] = bf16_bits(fp4_value(pair & 15) * factor);
                        row[col + 1] = bf16_bits(fp4_value(pair >> 4) * factor);
                    }
                }
            } else {
                for (int i = 0; i < 512; ++i) row[i] = 0;
            }
            flush_row(row, 1024);
        }
        if (mode != 1) {
            flags[job * 16] = valid_count;
            flush_row(flags + job * 16, 64);
        }
    }
#endif
}
