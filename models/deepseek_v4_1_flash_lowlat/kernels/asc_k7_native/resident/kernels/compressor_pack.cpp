// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include "resident_kernel_entry.hpp"
#include <pto/pto-inst.hpp>
#include "phase2_codec.hpp"

using namespace pto;
using namespace dsv41;

#ifdef __DAV_VEC__
namespace {
constexpr int Chunk = 128;
constexpr int KVChunks = 4;
constexpr int TasksPerRow = KVChunks + 1;
constexpr int PackedBytes = Chunk / 2;
constexpr int KVScaleBytes = Chunk / 16 * sizeof(uint16_t);
constexpr int IndexScaleBytes = Chunk / 32;
template <typename T, int C>
using GlobalRow = GlobalTensor<T, TileShape2D<T, 1, C>, BaseShape2D<T, 1, C>>;
}  // namespace
#endif

#ifdef __DAV_VEC__
template <bool KvOnly = false>
__attribute__((noinline))
__aicore__ inline void pack_source_chunks(__gm__ int64_t* args)
{
    auto* latent = phase2_data<uint16_t>(args, 0);
    auto* index_latent = phase2_data<uint16_t>(args, 1);
    auto* cos = phase2_data<float>(args, 2);
    auto* sin = phase2_data<float>(args, 3);
    auto* state = phase2_data<int32_t>(args, 4);
    auto* kv = phase2_data<uint8_t>(args, 5);
    auto* index = phase2_data<uint8_t>(args, 6);
    const int rows = args[7], ratio = args[8], base = args[9];
    const int req_width = ::dsv41::load_device_i32(state + 1);
    const int active = req_width < rows ? req_width : rows;
    const int anchor = ::dsv41::load_device_i32(state), workers = get_block_num(args);
    Tile<TileType::Vec, uint16_t, 1, Chunk> carrier;
    Tile<TileType::Vec, float, 1, 32> cc, ss;
    Tile<TileType::Vec, uint8_t, 1, PackedBytes> payload;
    Tile<TileType::Vec, uint8_t, 1, 32, BLayout::RowMajor, 1, KVScaleBytes> scales;
    Tile<TileType::Vec, uint8_t, 1, 96, BLayout::RowMajor, 1, PackedBytes + IndexScaleBytes> packed_index;
    TASSIGN(carrier, 0);
    TASSIGN(cc, 256);
    TASSIGN(ss, 384);
    TASSIGN(payload, 512);
    TASSIGN(scales, 512 + PackedBytes);
    TASSIGN(packed_index, 512);

    const int first = ratio == 2 && (anchor & 1) == 0 ? 1 : 0;
    constexpr int JobsPerRow = KvOnly ? KVChunks : TasksPerRow;
    const int jobs = ((active + ratio - 1 - first) / ratio) * JobsPerRow;
    for (int job = get_block_idx(args); job < jobs; job += workers) {
        const int row = first + ratio * (job / JobsPerRow);
        const int chunk = job % JobsPerRow;
        const bool is_index = !KvOnly && chunk == KVChunks;
        const bool rotate = chunk >= KVChunks - 1;
        auto* input = is_index ? index_latent + row * Chunk : latent + (row * KVChunks + chunk) * Chunk;
        GlobalRow<uint16_t, Chunk> src(input);
        TLOAD(carrier, src);
        if (rotate) {
            GlobalRow<float, 32> c(cos + row * 32), s(sin + row * 32);
            TLOAD(cc, c);
            TLOAD(ss, s);
        }
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        if (is_index) {
            encode_fp4<Chunk, 32, true>(carrier.data(), cc.data(), ss.data(), packed_index.data(), true, true);
        } else {
            encode_fp4<Chunk, 16, false>(carrier.data(), cc.data(), ss.data(), payload.data(), ratio == 1, true,
                                         scales.data(), rotate);
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        if (is_index) {
            GlobalRow<uint8_t, PackedBytes + IndexScaleBytes> dst(index + (base + row) * 68);
            TSTORE(dst, packed_index);
        } else {
            auto* start = kv + (base + row) * 320;
            GlobalRow<uint8_t, PackedBytes> dst(start + chunk * PackedBytes);
            GlobalRow<uint8_t, KVScaleBytes> code(start + KVChunks * PackedBytes + chunk * KVScaleBytes);
            TSTORE(dst, payload);
            TSTORE(code, scales);
        }
        if (job + workers < jobs) {
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        }
    }
    pipe_barrier(PIPE_MTE3);
}
#endif

DSV41_KERNEL_ENTRY(__gm__ int64_t* args)
{
#ifdef __DAV_VEC__
    pack_source_chunks(args);
#endif
}
