// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include "expert_routed_kernels_m16.hpp"
#include "moe_w13.hpp"

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
    auto* a = data<F>(args, 0);
    auto* as = data<S>(args, 1);
    auto* w1 = data<uint8_t>(args, 2);
    auto* s1 = data<S>(args, 3);
    auto* w3 = data<uint8_t>(args, 4);
    auto* s3 = data<S>(args, 5);
    auto* ids = data<int32_t>(args, 6);
    auto* counts = data<int32_t>(args, 7);
    auto* tokens = data<int32_t>(args, 8);
    auto* weights = data<float>(args, 9);
    auto* payload = data<F>(args, 10);
    auto* scale = data<uint8_t>(args, 11);
    const int k = args[12], n = args[13], valid = args[14], max_routes = args[15];
    dcci(counts + max_routes, SINGLE_CACHE_LINE);
    const int active = counts[max_routes];
    acquire_route_ids(ids, active);
    acquire_route_ids(counts, active);
    const int panels = (n + 255) / 256 + (n % 256 == 192);
    const int workers = get_block_num(args);
    const int expert_bytes = k * n / 2, scale_bytes = k / Group * n;
    bool reuse_a = false;
    for (int item = get_block_idx(args); item < active * panels; item += workers) {
        const int slot = item / panels, expert = ids[slot];
        if (expert < 0 || counts[slot] == 0) continue;
        const int raw_col = item % panels * 256;
        const int col = raw_col < n ? raw_col : n - 64;
        const int rows = counts[slot];
        const int weight_at = expert * expert_bytes, codes_at = expert * scale_bytes;
        const int out_at = slot * M * n;
        // All projections use the original token rows. Only the epilogue reorders the live rows.
        if (n - col >= 256) {
            project_and_activate<256>(a, as, w1 + weight_at, s1 + codes_at, w3 + weight_at, s3 + codes_at,
                tokens + slot * M, weights + slot * M, payload + out_at, scale + out_at / Group,
                k, n, col, rows, valid, reuse_a);
        } else if (n - col >= 128) {
            project_and_activate<128>(a, as, w1 + weight_at, s1 + codes_at, w3 + weight_at, s3 + codes_at,
                tokens + slot * M, weights + slot * M, payload + out_at, scale + out_at / Group,
                k, n, col, rows, valid, reuse_a);
        } else {
            project_and_activate<64>(a, as, w1 + weight_at, s1 + codes_at, w3 + weight_at, s3 + codes_at,
                tokens + slot * M, weights + slot * M, payload + out_at, scale + out_at / Group,
                k, n, col, rows, valid, reuse_a);
        }
        reuse_a = true;
    }
}
