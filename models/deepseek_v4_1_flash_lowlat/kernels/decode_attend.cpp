// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include "decode_attend_common.hpp"

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
    int rows = args[12], padded = args[14], parts = args[15];
    auto format = static_cast<Format>(args[17]);
    const int panels = padded / Heads;
    const bool compressed = format == Format::Compressed || format == Format::Union;
    const int workers = get_block_num(args);
    for (int item = get_block_idx(args); item < rows * parts * panels; item += workers) {
        const int panel = item % panels;
        const int tile = item / panels;
        // Spread the live prefix from each query across different clusters.
        const int token = compressed ? tile % rows : tile / parts;
        const int part = compressed ? tile / rows : tile % parts;
        const int job = (token * parts + part) * panels + panel;
        const int head = panel * Heads;
#ifdef __DAV_CUBE__
        cube_attention(args, token, head, job * Heads);
#elif defined(__DAV_VEC__)
        vector_attention(args, token, part, head, job * Heads, format);
#endif
    }
}
