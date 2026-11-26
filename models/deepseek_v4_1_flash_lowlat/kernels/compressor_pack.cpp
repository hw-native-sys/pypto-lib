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

using namespace pto;

using namespace dsv41;

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
#ifdef __DAV_VEC__
    auto* latent = phase2_data<uint16_t>(args, 0);
    auto* index_latent = phase2_data<uint16_t>(args, 1);
    auto* cos = phase2_data<float>(args, 2);
    auto* sin = phase2_data<float>(args, 3);
    auto* state = phase2_data<int32_t>(args, 4);
    auto* kv = phase2_data<uint8_t>(args, 5);
    auto* index = phase2_data<uint8_t>(args, 6);
    int rows = args[7];
    int ratio = args[8];
    int base = args[9];
    int active = state[1] < rows ? state[1] : rows;
    using Latent = Tile<TileType::Vec, uint16_t, 1, 512>;
    using Index = Tile<TileType::Vec, uint16_t, 1, 128>;
    using Trig = Tile<TileType::Vec, float, 1, 32>;
    using Key = Tile<TileType::Vec, uint8_t, 1, 320>;
    using IndexKey = Tile<TileType::Vec, uint8_t, 1, 96, BLayout::RowMajor, 1, 68>;
    Latent a;
    Index b;
    Trig cc, ss;
    Key key;
    IndexKey idx;
    TASSIGN(a, 0);
    TASSIGN(b, 1024);
    TASSIGN(cc, 1280);
    TASSIGN(ss, 1408);
    TASSIGN(key, 1536);
    TASSIGN(idx, 1856);
    using Source = GlobalTensor<uint16_t, TileShape2D<uint16_t, 1, 512>, BaseShape2D<uint16_t, 1, 512>>;
    using IndexSource = GlobalTensor<uint16_t, TileShape2D<uint16_t, 1, 128>, BaseShape2D<uint16_t, 1, 128>>;
    using Angle = GlobalTensor<float, TileShape2D<float, 1, 32>, BaseShape2D<float, 1, 32>>;
    using KV = GlobalTensor<uint8_t, TileShape2D<uint8_t, 1, 320>, BaseShape2D<uint8_t, 1, 320>>;
    using IndexKV = GlobalTensor<uint8_t, TileShape2D<uint8_t, 1, 68>, BaseShape2D<uint8_t, 1, 68>>;
    for (int row = get_block_idx(args); row < active; row += get_block_num(args)) {
        if (ratio == 2 && ((state[0] + row) & 1) == 0) continue;
        Source src(latent + row * 512);
        IndexSource isrc(index_latent + row * 128);
        Angle c(cos + row * 32), s(sin + row * 32);
        TLOAD(a, src);
        TLOAD(b, isrc);
        TLOAD(cc, c);
        TLOAD(ss, s);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        encode_fp4<512, 16, false>(a.data(), cc.data(), ss.data(), key.data(), ratio == 1, true);
        encode_fp4<128, 32, true>(b.data(), cc.data(), ss.data(), idx.data(), true, true);
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        KV out(kv + (base + row) * 320);
        IndexKV iout(index + (base + row) * 68);
        TSTORE(out, key);
        TSTORE(iout, idx);
        pipe_barrier(PIPE_ALL);
    }
#endif
}
