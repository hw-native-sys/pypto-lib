// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include <pto/pto-inst.hpp>
#include "phase2_codec.hpp"

using namespace dsv41;
using namespace pto;

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
#ifdef __DAV_VEC__
    auto* query = phase2_data<float>(args, 0);
    auto* cos = phase2_data<float>(args, 1);
    auto* sin = phase2_data<float>(args, 2);
    auto* packed = phase2_data<uint8_t>(args, 3);
    auto* scales = phase2_data<uint8_t>(args, 4);
    constexpr int Heads = 32;
    constexpr int GroupHeads = 8;
    constexpr int Chunks = Heads / GroupHeads;
    constexpr int Width = 128;
    constexpr int PackedBytes = GroupHeads * Width / 2;
    constexpr int ScaleBytes = GroupHeads * Width / 32;
    using Payload = Tile<TileType::Vec, uint8_t, 1, PackedBytes>;
    using Scale = Tile<TileType::Vec, uint8_t, 1, ScaleBytes>;
    using PayloadGM = GlobalTensor<uint8_t, TileShape2D<uint8_t, 1, PackedBytes>,
                                   BaseShape2D<uint8_t, 1, PackedBytes>>;
    using ScaleGM = GlobalTensor<uint8_t, TileShape2D<uint8_t, 1, ScaleBytes>,
                                 BaseShape2D<uint8_t, 1, ScaleBytes>>;
    Payload payload;
    Scale code;
    TASSIGN(payload, 0);
    TASSIGN(code, PackedBytes);
    using Query = Tile<TileType::Vec, float, GroupHeads, Width>;
    using Angle = Tile<TileType::Vec, float, 1, 32>;
    using QueryGM = GlobalTensor<float, TileShape2D<float, GroupHeads, Width>, BaseShape2D<float, GroupHeads, Width>>;
    using AngleGM = GlobalTensor<float, TileShape2D<float, 1, 32>, BaseShape2D<float, 1, 32>>;
    Query values;
    Angle cc, ss;
    TASSIGN(values, PackedBytes + ScaleBytes);
    TASSIGN(cc, PackedBytes + ScaleBytes + GroupHeads * Width * sizeof(float));
    TASSIGN(ss, PackedBytes + ScaleBytes + GroupHeads * Width * sizeof(float) + 128);
    for (int block = get_block_idx(args); block < args[5] * Chunks; block += get_block_num(args)) {
        int row = block / Chunks;
        QueryGM x(query + block * GroupHeads * Width);
        AngleGM c(cos + row * 32), s(sin + row * 32);
        TLOAD(values, x);
        TLOAD(cc, c);
        TLOAD(ss, s);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        for (int head = 0; head < GroupHeads; ++head) {
            encode_fp4<Width, 32, true>(values.data() + head * Width, cc.data(), ss.data(),
                payload.data() + head * Width / 2, 2, false, code.data() + head * Width / 32);
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        PayloadGM out(packed + block * PackedBytes);
        ScaleGM scale(scales + block * ScaleBytes);
        TSTORE(out, payload);
        TSTORE(scale, code);
        pipe_barrier(PIPE_ALL);
    }
#endif
}
