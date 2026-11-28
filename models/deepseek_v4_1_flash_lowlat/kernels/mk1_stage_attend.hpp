// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once
#include "mk1_stage_args.hpp"
#include "mk1_attend_live_heads.hpp"

namespace mk1_stage_attend {
using namespace ::dsv41;


namespace {

constexpr int WindowParts = 5;
constexpr int SparseParts = 16;

template <bool Compressed>
struct PartitionArguments {
    mk1::StageArgs args;

    __aicore__ inline int64_t operator[](int index) const
    {
        if (index == 1) return args[Compressed ? 5 : 1];
        if (index == 2) return args[Compressed ? 6 : 2];
        if (index == 5) return args[0];
        if (index == 6 || index == 7) return args[2];
        if (index == 8) return args[Compressed ? 9 : 7];
        if (index == 9) return args[Compressed ? 10 : 8];
        if (index == 10 || index == 11) return args[index + 1];
        if (index == 13) return args[14];
        if (index == 15) return Compressed ? SparseParts : WindowParts;
        if (index == 16) return args[Compressed ? 17 : 16];
        if (index == 18) return args[18];
        return args[index];
    }
};

template <bool Compressed>
__aicore__ inline void partition(mk1::StageArgs args, int token, int part, int panel, int panels)
{
    constexpr int Parts = Compressed ? SparseParts : WindowParts;
    const int output = ((token * Parts + part) * panels + panel) * Heads;
    PartitionArguments<Compressed> view{args};
#ifdef __DAV_CUBE__
    cube_attention(view, token, panel * Heads, output);
#elif defined(__DAV_VEC__)
    constexpr Format Layout = Compressed ? Format::Compressed : Format::Window;
    vector_attention(view, token, part, panel * Heads, output, Layout);
#endif
}

}  // namespace

__aicore__ inline void run(mk1::StageArgs args)
{
    const int rows = args[13];
    const int panels = args[15] / Heads;
    const int workers = get_block_num(args);
    for (int job = get_block_idx(args); job < rows * (WindowParts + SparseParts) * panels; job += workers) {
        const int item = job / panels;
        const int wave = item / rows;
        const int panel = job % panels;
        const int token = item % rows;
        // Distribute the live sparse prefix alongside the window's partitions.
        if (wave < 2 * WindowParts && wave % 2 == 0) {
            partition<false>(args, token, wave / 2, panel, panels);
        } else {
            const int part = wave < 2 * WindowParts ? wave / 2 : wave - WindowParts;
            partition<true>(args, token, part, panel, panels);
        }
    }
}

}
