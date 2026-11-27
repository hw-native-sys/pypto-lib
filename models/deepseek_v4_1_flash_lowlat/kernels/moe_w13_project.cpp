// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include "expert_routed_kernels_m16.hpp"

namespace {
template <int NT>
__aicore__ inline void run(__gm__ int64_t* args, int k, int n, int col, int slot, int expert, int stream)
{
#ifdef __DAV_CUBE__
    auto* output = data<bfloat16_t>(args, 8) + (slot * 2 + stream) * M * n + col;
    auto* scales = data<S>(args, 3 + 2 * stream) + expert * (k / Group) * n;
    stream_projection<NT>(data<F>(args, 0), data<S>(args, 1), scales, output, k, n, col, n);
#else
    auto* weight = data<uint8_t>(args, 2 + 2 * stream) + (expert * n + col) * (k / 2);
    stream_weight<NT>(weight, k);
#endif
}
}  // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
    auto* ids = data<int32_t>(args, 6);
    auto* counts = data<int32_t>(args, 7);
    const int k = args[9], n = args[10], limit = args[11];
    dcci(counts + limit, SINGLE_CACHE_LINE);
    const int active = counts[limit];
    acquire_route_ids(ids, active);
    const int panels = (n + 255) / 256 + (n % 256 == 192);
    for (int item = get_block_idx(args); item < 2 * active * panels; item += get_block_num(args)) {
        const int slot = item / (2 * panels);
        const int stream = item / panels % 2;
        const int raw_col = item % panels * 256;
        const int col = raw_col < n ? raw_col : n - 64;
        const int width = panel_width(n - col);
        const int expert = ids[slot];
        if (width == 256) run<256>(args, k, n, col, slot, expert, stream);
        else if (width == 128) run<128>(args, k, n, col, slot, expert, stream);
        else run<64>(args, k, n, col, slot, expert, stream);
    }
}
