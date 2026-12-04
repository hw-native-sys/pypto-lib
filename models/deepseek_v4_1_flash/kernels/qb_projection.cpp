/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*
 * The matrix multiplication pipeline adapts code from DeepGEMM-Ascend.
 * https://github.com/deepseek-ai/DeepGEMM-Ascend/tree/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7
 * The following notice applies to the adapted portions.
 *
 * MIT License
 *
 * Copyright (c) 2026 DeepSeek
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#include "tensor.h"
#include "intrinsic.h"
#include <c_api/asc_simd.h>

namespace qb_projection {

constexpr unsigned kCols = 32768, kRank = 1280;
constexpr unsigned kTile = 256;
constexpr unsigned kMadN = 128, kMadK = 128;
constexpr unsigned kNTiles = kCols / kTile;
constexpr unsigned kL1Stages = 3, kScaleStages = 2, kL0Stages = 2, kOutputStages = 3;
constexpr unsigned kScaleBytesPerRow = kRank / 32;
constexpr unsigned kDataTileBytes = kTile * kTile;
constexpr unsigned kScaleTileBytes = kTile * kScaleBytesPerRow;
constexpr unsigned kOutputTileBytes = kTile * kMadN * sizeof(bfloat16_t);
constexpr unsigned kL1Weight = kL1Stages * kDataTileBytes;
constexpr unsigned kL1ActivationScale = kL1Weight + kL1Stages * kDataTileBytes;
constexpr unsigned kL1WeightScale = kL1ActivationScale + kScaleStages * kScaleTileBytes;
static_assert(kL1WeightScale + kScaleStages * kScaleTileBytes <= 512 * 1024);
static_assert(kL0Stages * kTile * kMadK <= 64 * 1024);
static_assert(kL0Stages * kMadN * kMadK <= 64 * 1024);
static_assert(2 * kTile * kMadN * sizeof(float) <= 256 * 1024);
static_assert(kOutputStages * kOutputTileBytes <= 256 * 1024);

template <typename T>
__aicore__ inline __gm__ T* tensor_data(__gm__ int64_t* args, unsigned index) {
    auto* tensor = reinterpret_cast<__gm__ Tensor*>(args[index]);
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

struct TileOrigin {
    unsigned row, col;
};

struct TileGrid {
    unsigned first, stride, count;
};

// Swizzle each group of four M blocks across eight N blocks at a time. The
// flat tile number is independent of the number of workers sharing the grid.
__aicore__ inline TileOrigin tile_origin(unsigned block, unsigned count) {
    constexpr unsigned tiles_per_superrow = 4 * kNTiles;
    constexpr unsigned groups_per_superrow = kNTiles / 8;
    if (block >= count / tiles_per_superrow * tiles_per_superrow)
        return {block / kNTiles * kTile, block % kNTiles * kTile};
    unsigned superrow = block / tiles_per_superrow;
    unsigned group = block % tiles_per_superrow / 32;
    unsigned m_local = block % 4;
    unsigned n_local = (block % 32 / 4) ^ m_local;
    if (superrow & 1)
        group = groups_per_superrow - 1 - group;
    return {(superrow * 4 + m_local) * kTile, (group * 8 + n_local) * kTile};
}

__aicore__ inline __ubuf__ bfloat16_t* mailbox(unsigned stage) {
    return reinterpret_cast<__ubuf__ bfloat16_t*>(static_cast<uintptr_t>(stage * kOutputTileBytes));
}

__aicore__ inline unsigned mailbox_flag(unsigned lane, unsigned stage) {
    return (lane << 4) | stage;
}

#if defined(__DAV_CUBE__)
constexpr auto kLoadCache = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;

__aicore__ inline __cbuf__ float8_e4m3_t* l1_data(unsigned base, unsigned stage) {
    return reinterpret_cast<__cbuf__ float8_e4m3_t*>(static_cast<uintptr_t>(base + stage * kDataTileBytes));
}

__aicore__ inline __cbuf__ fp8_e8m0_t* l1_scale(unsigned base, unsigned stage) {
    return reinterpret_cast<__cbuf__ fp8_e8m0_t*>(static_cast<uintptr_t>(base + stage * kScaleTileBytes));
}

__aicore__ inline void load_data(__gm__ float8_e4m3_t* activation, __gm__ uint8_t* weight,
                                 TileOrigin tile, unsigned k, unsigned stage) {
    // A is ND [M,K]. B is already NZ [N/32,K,32], so copy eight K stripes into L1.
    asc_copy_gm2l1_nd2nz(l1_data(0, stage), activation + static_cast<uint64_t>(tile.row) * kRank + k,
                         kRank, kLoadCache, kTile, kTile, 0, false);
    asc_copy_gm2l1_align(reinterpret_cast<__cbuf__ uint8_t*>(l1_data(kL1Weight, stage)),
                        weight + tile.col * kRank + k * 32, kTile / 32, kTile * 32,
                        0, 0, false, kLoadCache, kRank * 32, kTile * 32);
}

__aicore__ inline void load_scale(__gm__ uint8_t* source, unsigned base, unsigned stage) {
    // MX_A_ZZ and MX_B_NN both arrive as [MN/16,K/64,16,2], covering all five K blocks.
    asc_copy_gm2l1_align(reinterpret_cast<__cbuf__ uint8_t*>(l1_scale(base, stage)),
                        source, 1, kScaleTileBytes, 0, 0, false, kLoadCache, 0, 0);
}

__aicore__ inline void compute_panel(unsigned k_block, unsigned panel, unsigned data_stage,
                                     unsigned scale_stage, unsigned output_stage) {
    auto* acc = reinterpret_cast<__cc__ float*>(static_cast<uintptr_t>(panel * kTile * kMadN * sizeof(float)));
    unsigned flag = mailbox_flag(panel, output_stage);
    if (k_block == 0)
        asc_sync_intra_wait(PIPE_FIX, flag);

    for (unsigned half_k = 0; half_k < kTile / kMadK; ++half_k) {
        uintptr_t a_offset = half_k * kTile * kMadK;
        uintptr_t b_offset = half_k * kMadN * kMadK;
        auto* a = reinterpret_cast<__ca__ float8_e4m3_t*>(a_offset);
        auto* b = reinterpret_cast<__cb__ float8_e4m3_t*>(b_offset);
        auto event = static_cast<event_t>(half_k);
        asc_sync_wait(PIPE_M, PIPE_MTE1, event);
        // Both N panels use the same two A subtiles and scale factors in L0A.
        if (panel == 0)
            asc_copy_l12l0a(a, l1_data(0, data_stage), 0, half_k * (kMadK / 32),
                            kTile / 16, kMadK / 32, kTile / 16, kTile / 16);
        asc_copy_l12l0b_transpose(b, l1_data(kL1Weight, data_stage), half_k * (kMadK / 16),
                                  panel * (kMadN / 32), kMadK / 16, kMadN / 32, kTile / 16, kMadN / 16);
        if (k_block == 0 && panel == 0 && half_k == 0)
            asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kL1Stages + scale_stage));
        unsigned scale_pair = k_block * (kTile / 64) + half_k * (kMadK / 64);
        if (panel == 0)
            asc_copy_l12l0a_mx(a_offset / 16, l1_scale(kL1ActivationScale, scale_stage),
                              0, scale_pair, kTile / 16, kMadK / 64, kRank / 64, kMadK / 64);
        asc_copy_l12l0b_mx(b_offset / 16, l1_scale(kL1WeightScale, scale_stage),
                          panel * (kMadN / 16), scale_pair, kMadN / 16, kMadK / 64, kRank / 64, kMadK / 64);
        asc_sync_notify(PIPE_MTE1, PIPE_M, event);
        asc_sync_wait(PIPE_MTE1, PIPE_M, event);
        bool first = k_block == 0 && half_k == 0;
        bool last = k_block + 1 == kRank / kTile && half_k + 1 == kTile / kMadK;
        asc_mmad_mx(acc, a, b, kTile, kMadK, kMadN,
                    last ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP, true, false, first);
        asc_sync_notify(PIPE_M, PIPE_MTE1, event);
    }

    if (k_block + 1 == kRank / kTile) {
        // FIX rounds to BF16 once, then hands each complete N panel to its own AIV.
        asc_copy_l0c2ub(mailbox(output_stage), acc, kMadN, kTile, kMadN, kTile, panel,
                        asc_dual_dst_mode::DUAL_DST_DISABLE, asc_unit_flag_mode::ENABLE_UPDATE,
                        asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE, false, true, false, false);
        asc_sync_intra_arrive(PIPE_FIX, flag);
    }
}

__aicore__ inline void run_cube(__gm__ int64_t* args, TileGrid grid) {
    auto* activation = tensor_data<float8_e4m3_t>(args, 0);
    auto* weight = tensor_data<uint8_t>(args, 1);
    auto* activation_scale = tensor_data<uint8_t>(args, 2);
    auto* weight_scale = tensor_data<uint8_t>(args, 3);
    asc_set_mmad_direction_n();
    // asc_init sets the GM-to-L1 loop counts to one; the NZ geometry is fixed
    // for all activation panels. Aligned weight and scale DMA use separate registers.
    asc_set_gm2l1_nz_para(1, 1, kTile, 0);
    asc_set_l0c2gm_nz2nd(1, 0, 0);
    for (unsigned stage = 0; stage < kL0Stages; ++stage)
        asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(stage));
    for (unsigned stage = 0; stage < kL1Stages + kScaleStages; ++stage)
        asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(stage));

    unsigned data_stage = 0;
    unsigned output_stage = 0;
    unsigned scale_stage = 0;
    for (unsigned block = grid.first; block < grid.count; block += grid.stride) {
        TileOrigin tile = tile_origin(block, grid.count);
        auto scale_event = static_cast<event_t>(kL1Stages + scale_stage);
        for (unsigned k_block = 0; k_block < kRank / kTile; ++k_block) {
            auto data_event = static_cast<event_t>(data_stage);
            asc_sync_wait(PIPE_MTE1, PIPE_MTE2, data_event);
            load_data(activation, weight, tile, k_block * kTile, data_stage);
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, data_event);
            if (k_block == 0) {
                asc_sync_wait(PIPE_MTE1, PIPE_MTE2, scale_event);
                load_scale(activation_scale + static_cast<uint64_t>(tile.row) * kScaleBytesPerRow, kL1ActivationScale, scale_stage);
                load_scale(weight_scale + tile.col * kScaleBytesPerRow, kL1WeightScale, scale_stage);
                asc_sync_notify(PIPE_MTE2, PIPE_MTE1, scale_event);
            }
            asc_sync_wait(PIPE_MTE2, PIPE_MTE1, data_event);
            for (unsigned panel = 0; panel < kTile / kMadN; ++panel)
                compute_panel(k_block, panel, data_stage, scale_stage, output_stage);
            asc_sync_notify(PIPE_MTE1, PIPE_MTE2, data_event);
            data_stage = data_stage + 1 == kL1Stages ? 0 : data_stage + 1;
        }
        asc_sync_notify(PIPE_MTE1, PIPE_MTE2, scale_event);
        scale_stage = (scale_stage + 1) % kScaleStages;
        output_stage = output_stage + 1 == kOutputStages ? 0 : output_stage + 1;
    }
    // Resident workers immediately run other graph kernels. Consume every free
    // L0, L1 and peer-UB credit before returning the hardware event namespace.
    for (unsigned stage = 0; stage < kL0Stages; ++stage)
        asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(stage));
    for (unsigned stage = 0; stage < kL1Stages + kScaleStages; ++stage)
        asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(stage));
    for (unsigned lane = 0; lane < 2; ++lane)
        for (unsigned stage = 0; stage < kOutputStages; ++stage)
            asc_sync_intra_wait(PIPE_FIX, mailbox_flag(lane, stage));
}
#else
__aicore__ inline void run_vector(__gm__ int64_t* args, TileGrid grid) {
    unsigned lane = asc_get_sub_block_id();
    auto* output = tensor_data<bfloat16_t>(args, 4) + static_cast<uint64_t>(args[5]) * kCols;
    for (unsigned stage = 0; stage < kOutputStages; ++stage)
        asc_sync_intra_arrive(PIPE_MTE3, mailbox_flag(lane, stage));
    unsigned stage = 0;
    for (unsigned block = grid.first; block < grid.count; block += grid.stride) {
        TileOrigin tile = tile_origin(block, grid.count);
        auto* dst = output + static_cast<uint64_t>(tile.row) * kCols + tile.col + lane * kMadN;
        // FIX has already converted the panel. MTE3 owns the mailbox until
        // the GM write completes and returns the credit on that same pipe.
        asc_sync_intra_wait(PIPE_MTE3, stage);
        asc_copy_ub2gm_align(dst, mailbox(stage), kTile, kMadN * sizeof(bfloat16_t),
                            asc_store_l2_cache_mode::NOTALLOC_CLEAN, kCols * sizeof(bfloat16_t),
                            kMadN * sizeof(bfloat16_t));
        asc_sync_intra_arrive(PIPE_MTE3, mailbox_flag(lane, stage));
        stage = stage + 1 == kOutputStages ? 0 : stage + 1;
    }
}
#endif
}  // namespace qb_projection

extern "C" __aicore__ __attribute__((always_inline)) void kernel_entry(__gm__ int64_t* args) {
    const uint64_t saved_ctrl = get_ctrl();
    set_atomic_none();
    asc_init();
    unsigned rows = static_cast<unsigned>(args[6]);
    qb_projection::TileGrid grid{static_cast<unsigned>(get_block_idx(args)),
                                 static_cast<unsigned>(get_block_num(args)),
                                 rows / qb_projection::kTile * qb_projection::kNTiles};
#if defined(__DAV_CUBE__)
    qb_projection::run_cube(args, grid);
#else
    qb_projection::run_vector(args, grid);
#endif
    pipe_barrier(PIPE_ALL);
    set_ctrl(saved_ctrl);
}
