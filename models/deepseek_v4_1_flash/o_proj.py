# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
# VPTO register helpers require real A5 device execution.
"""MX32 output projection for DeepSeek V4.1 Flash."""

from __future__ import annotations

import torch

from quant import MX_GROUP, _quantize_mxfp8_activation, decode_e8m0, pack_mx_b_scale
from qkv_proj_rope import golden_rope_interleave as rope_interleave
from gemm import golden_gemm_bf16_via_mxfp8_to_bf16_sequential, golden_mxfp8_linear_grouped_sum


import pypto.language as pl
import pypto.language.distributed as pld

from config import FLASH as M, T_DYN


# model config
LOCAL_H = M.num_attention_heads
LOCAL_O_GROUPS = M.o_groups
LOCAL_O_WIDTH = M.o_groups * M.o_lora_rank
D = M.hidden_size
HEAD_DIM = M.head_dim
O_LORA = M.o_lora_rank
O_GROUP_IN = M.num_attention_heads * M.head_dim // M.o_groups
O_PAD_ROWS = pl.dynamic("O_PAD_ROWS")
O_SCALE_ROWS = pl.dynamic("O_SCALE_ROWS")
WORKERS = 32
PAD_ROWS = 256


@pl.jit.inline(auto_scope=False)
def _quant_panel(
    tile_rows: pl.constexpr,
    rounded: pl.Tile[[tile_rows, 128], pl.BF16, pl.Mem.Vec],  # noqa: F821
    valid_rows: pl.Scalar[pl.INDEX],
    quant_bytes: pl.Tile[[tile_rows * 128], pl.INT8, pl.Mem.Vec],  # noqa: F821
    scale_pairs: pl.Tile[[(tile_rows + 31) // 32 * 64], pl.UINT16, pl.Mem.Vec],  # noqa: F821
    row_codes: pl.Tile[[tile_rows * 4], pl.UINT16, pl.Mem.Vec],  # noqa: F821
    compact_tail: pl.constexpr,
    full_panel: pl.constexpr,
    pair_unroll: pl.constexpr,
):
    flat = pl.reshape(rounded, [tile_rows * 128])
    if tile_rows == 16:
        planes = pl.tile.reshape(scale_pairs, [1, 64])
        first_plane = pl.tile.slice(planes, [1, 32], [0, 0])
        scale_bytes = pl.reinterpret_view(first_plane, pl.UINT8, shape=[64])
    else:
        scale_bytes = pl.reinterpret_view(scale_pairs, pl.UINT8, shape=[tile_rows * 4])
    quant_words = pl.reinterpret_view(quant_bytes, pl.UINT32, shape=[tile_rows * 32])
    if compact_tail:
        scale_blocks = (valid_rows + 15) // 16
    else:
        scale_blocks = tile_rows // 16
    if full_panel:
        pair_count = tile_rows // 2
    else:
        pair_count = (valid_rows + 1) // 2
    with pl.reg_scope(auto_sync=False):
        q_zero_row = pl.reg.broadcast(0, lanes=4, dtype=pl.UINT16)
        # Process two rows as eight independent 32-value MX groups.
        # Only full decode panels have a multiple of four pairs; tails use one.
        for group_id in pl.hardware_loop(pair_count // pair_unroll):
            for sub_id in pl.unroll(pair_unroll):
                q_pair = group_id * pair_unroll + sub_id
                q_values = pl.reg.load(flat, offset=q_pair * 256, lanes=256)
                q_bits = pl.reg.interpret_cast(q_values, dtype=pl.UINT16)
                q_wide_mask = pl.reg.full_mask(lanes=256)
                # BF16 magnitude bits encode ceil(log2(amax / 448)) with an E8M0 floor of 105.
                magnitude = pl.reg.bitwise_and(q_bits, pl.reg.broadcast(32767, lanes=256, dtype=pl.UINT16))
                maxima = pl.reg.reduce_max(magnitude, q_wide_mask, group_size=32)
                q_group_mask = pl.reg.full_mask(lanes=8)
                bounded = pl.reg.maximums(maxima, 14433, q_group_mask)
                exponent = pl.reg.sub(bounded, pl.reg.broadcast(993, lanes=8, dtype=pl.UINT16))
                q_group_shared = pl.reg.bitwise_and(exponent, pl.reg.broadcast(32640, lanes=8, dtype=pl.UINT16))
                q_group_bias = pl.reg.broadcast(32512, lanes=8, dtype=pl.UINT16)
                q_group_inverse = pl.reg.sub(q_group_bias, q_group_shared)
                q_wide_inverse = pl.reg.group_broadcast(q_group_inverse, lanes=256)
                q_wide_reciprocal = pl.reg.interpret_cast(q_wide_inverse, dtype=pl.BF16)
                q_wide_scaled = pl.reg.mul(q_values, q_wide_reciprocal)
                q_wide_float = pl.reg.convert(q_wide_scaled, dtype=pl.FP32)
                q_wide_fp8 = pl.reg.convert(q_wide_float, dtype=pl.FP8E4M3FN, rounding="R", saturate=False)
                q_wide_words = pl.reg.interpret_cast(q_wide_fp8, dtype=pl.UINT32)
                _q_quant_written = pl.reg.store(quant_words, offset=q_pair * 64, value=q_wide_words)
                q_codes = pl.reg.shift_rights(q_group_shared, 7, q_group_mask)
                _row_written = pl.reg.store(row_codes, offset=q_pair * 8, value=q_codes)
        if not full_panel:
            empty = pl.reg.broadcast(0, lanes=128, dtype=pl.INT8)
            pl.reg.mem_bar("VST_VST")
            # Clear padded rows, including the upper half of an odd final pair.
            for inactive in pl.hardware_loop(scale_blocks * 16 - valid_rows):
                pad_row = valid_rows + inactive
                _padding_written = pl.reg.store(quant_bytes, offset=pad_row * 128, value=empty)
                _scales_padded = pl.reg.store(row_codes, offset=pad_row * 4, value=q_zero_row)
        pl.reg.mem_bar("VST_VLD")
        # Pack the four row codes into the two 16-row scale planes.
        q_lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT16)
        q_mask = pl.reg.full_mask(lanes=64)
        q_row_mask = pl.reg.broadcast(15, lanes=64, dtype=pl.UINT16)
        q_row_id = pl.reg.bitwise_and(q_lane, q_row_mask)
        q_row_offset = pl.reg.shift_lefts(q_row_id, 2, q_mask)
        q_plane_mask = pl.reg.broadcast(16, lanes=64, dtype=pl.UINT16)
        q_plane = pl.reg.bitwise_and(q_lane, q_plane_mask)
        q_plane = pl.reg.shift_rights(q_plane, 3, q_mask)
        q_lo_idx = pl.reg.bitwise_or(q_row_offset, q_plane)
        q_hi_idx = pl.reg.adds(q_lo_idx, 1, q_mask)
        q_valid = pl.reg.active_mask(32, lanes=64)
        for q_block in pl.hardware_loop(scale_blocks):
            q_src = pl.reg.load(row_codes, offset=q_block * 64, lanes=64)
            q_lo = pl.reg.gather_lanes(q_src, q_lo_idx)
            q_hi = pl.reg.gather_lanes(q_src, q_hi_idx)
            q_hi = pl.reg.shift_lefts(q_hi, 8, q_mask)
            q_packed = pl.reg.bitwise_or(q_lo, q_hi)
            _scales_stored = pl.reg.store(scale_pairs, offset=q_block * 32, value=q_packed, mask=q_valid)
    quantized = pl.reshape(quant_bytes, [tile_rows, 128])
    quantized = pl.reinterpret_view(quantized, pl.FP8E4M3FN)
    scale = pl.reshape(scale_bytes, [tile_rows // 16, 128 // 2])
    scale = pl.reinterpret_view(scale, pl.FP8E8M0)
    return quantized, scale


@pl.jit.inline(auto_scope=False)
def _quant_panel_nz(
    tile_rows: pl.constexpr,
    rounded: pl.Tile[[tile_rows, 128], pl.BF16, pl.Mem.Vec],  # noqa: F821
    quant_bytes: pl.Tile[[tile_rows * 128], pl.INT8, pl.Mem.Vec],  # noqa: F821
    scale_pairs: pl.Tile[[(tile_rows + 31) // 32 * 64], pl.UINT16, pl.Mem.Vec],  # noqa: F821
    row_codes: pl.Tile[[tile_rows * 4], pl.UINT16, pl.Mem.Vec],  # noqa: F821
    nz_output: pl.Tile[[tile_rows, 64], pl.BF16, pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one)],  # noqa: F821
):
    flat = pl.reshape(rounded, [tile_rows * 128])
    # The standalone projection also type-checks this helper for 16 rows.
    # Keep the 64-lane store capacity and expose only the 32 live pairs.
    if tile_rows == 16:
        planes = pl.tile.reshape(scale_pairs, [1, 64])
        first_plane = pl.tile.slice(planes, [1, 32], [0, 0])
        scale_bytes = pl.reinterpret_view(first_plane, pl.UINT8, shape=[64])
    else:
        scale_bytes = pl.reinterpret_view(scale_pairs, pl.UINT8, shape=[tile_rows * 4])
    quant_words = pl.reinterpret_view(quant_bytes, pl.UINT32, shape=[tile_rows * 32])
    q_bf_flat = pl.tile.reinterpret_view(quant_bytes, pl.BF16, shape=[tile_rows * 64])
    with pl.reg_scope(auto_sync=False):
        # Process two rows as eight independent 32-value MX groups.
        for group_id in pl.hardware_loop(tile_rows // 8):
            for sub_id in pl.unroll(4):
                q_pair = group_id * 4 + sub_id
                q_values = pl.reg.load(flat, offset=q_pair * 256, lanes=256)
                q_bits = pl.reg.interpret_cast(q_values, dtype=pl.UINT16)
                q_wide_mask = pl.reg.full_mask(lanes=256)
                # BF16 magnitude bits encode ceil(log2(amax / 448)) with an E8M0 floor of 105.
                magnitude = pl.reg.bitwise_and(q_bits, pl.reg.broadcast(32767, lanes=256, dtype=pl.UINT16))
                maxima = pl.reg.reduce_max(magnitude, q_wide_mask, group_size=32)
                q_group_mask = pl.reg.full_mask(lanes=8)
                bounded = pl.reg.maximums(maxima, 14433, q_group_mask)
                exponent = pl.reg.sub(bounded, pl.reg.broadcast(993, lanes=8, dtype=pl.UINT16))
                q_group_shared = pl.reg.bitwise_and(exponent, pl.reg.broadcast(32640, lanes=8, dtype=pl.UINT16))
                q_group_bias = pl.reg.broadcast(32512, lanes=8, dtype=pl.UINT16)
                q_group_inverse = pl.reg.sub(q_group_bias, q_group_shared)
                q_wide_inverse = pl.reg.group_broadcast(q_group_inverse, lanes=256)
                q_wide_reciprocal = pl.reg.interpret_cast(q_wide_inverse, dtype=pl.BF16)
                q_wide_scaled = pl.reg.mul(q_values, q_wide_reciprocal)
                q_wide_float = pl.reg.convert(q_wide_scaled, dtype=pl.FP32)
                q_wide_fp8 = pl.reg.convert(q_wide_float, dtype=pl.FP8E4M3FN, rounding="R", saturate=False)
                q_wide_words = pl.reg.interpret_cast(q_wide_fp8, dtype=pl.UINT32)
                _q_quant_written = pl.reg.store(quant_words, offset=q_pair * 64, value=q_wide_words)
                q_codes = pl.reg.shift_rights(q_group_shared, 7, q_group_mask)
                _row_written = pl.reg.store(row_codes, offset=q_pair * 8, value=q_codes)
        # Both the packed scales and NZ repack read the UB scratch written above.
        pl.reg.mem_bar("VST_VLD")
        # Pack the four row codes into the two 16-row scale planes.
        q_lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT16)
        q_mask = pl.reg.full_mask(lanes=64)
        q_row_mask = pl.reg.broadcast(15, lanes=64, dtype=pl.UINT16)
        q_row_id = pl.reg.bitwise_and(q_lane, q_row_mask)
        q_row_offset = pl.reg.shift_lefts(q_row_id, 2, q_mask)
        q_plane_mask = pl.reg.broadcast(16, lanes=64, dtype=pl.UINT16)
        q_plane = pl.reg.bitwise_and(q_lane, q_plane_mask)
        q_plane = pl.reg.shift_rights(q_plane, 3, q_mask)
        q_lo_idx = pl.reg.bitwise_or(q_row_offset, q_plane)
        q_hi_idx = pl.reg.adds(q_lo_idx, 1, q_mask)
        q_valid = pl.reg.active_mask(32, lanes=64)
        for q_block in pl.hardware_loop(tile_rows // 16):
            q_src = pl.reg.load(row_codes, offset=q_block * 64, lanes=64)
            q_lo = pl.reg.gather_lanes(q_src, q_lo_idx)
            q_hi = pl.reg.gather_lanes(q_src, q_hi_idx)
            q_hi = pl.reg.shift_lefts(q_hi, 8, q_mask)
            q_packed = pl.reg.bitwise_or(q_lo, q_hi)
            _scales_stored = pl.reg.store(scale_pairs, offset=q_block * 32, value=q_packed, mask=q_valid)
        for q_row in pl.hardware_loop(tile_rows):
            q_words = pl.reg.load(q_bf_flat, offset=q_row * 64, lanes=64)
            q_written = pl.reg.store(nz_output, offset=q_row * 16, value=q_words, block_stride=tile_rows + 1)
    quantized = pl.reshape(quant_bytes, [tile_rows, 128])
    quantized = pl.reinterpret_view(quantized, pl.FP8E4M3FN)
    scale = pl.reshape(scale_bytes, [tile_rows // 16, 128 // 2])
    scale = pl.reinterpret_view(scale, pl.FP8E8M0)
    return quantized, scale


@pl.jit.incore(level=pl.Level.AIC)
def o_proj_fused_m128_cube(
    x: pl.Tensor,
    xs: pl.Tensor,
    wvs: pl.Tensor,
    wos: pl.Tensor,
    mid: pl.InOut[pl.Tensor],
    ms: pl.InOut[pl.Tensor],
    y: pl.Out[pl.Tensor],
    ROWS: pl.constexpr,
):
    """M-row AIC schedule: two N128 Wv MADs and staged O-B."""
    worker = pl.tile.get_block_idx()
    # The mixed kernel owns only this active prefix of the caller's output.
    live = pl.tensor.dim(y, 0)
    group = worker // 4
    for slot in pl.unroll(4):
        pl.system.set_intra_block(pl.cast(slot, pl.INT32), pipe=pl.PipeType.MTE1)
        pl.system.set_intra_block(pl.cast(16 + slot, pl.INT32), pipe=pl.PipeType.MTE1)
    for bank in pl.unroll(2):
        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
    for stage in pl.unroll(4):
        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage, core_type=pl.KernelType.AIC)
    # Two Wv scale stages (events 4/5), four K1024 chunks.
    for stage in pl.unroll(4, 6):
        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage, core_type=pl.KernelType.AIC)
    scales = pl.tensor.view(wvs, [512, 1024])
    mailbox: pl.Tile[[ROWS, 128], pl.BF16, pl.MemRef("m128_epi", slots=4)[0], pl.Mem.Vec] = pl.tile.create([ROWS, 128], pl.BF16, target_memory=pl.Mem.Vec)
    acc0 = pl.create_tile([ROWS, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)
    acc1 = pl.create_tile([ROWS, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)
    for chunk in pl.unroll(4):
        sf_stage = chunk % 2
        for tick_in_chunk in pl.range(4):
            tick = chunk * 4 + tick_in_chunk
            slot = tick_in_chunk
            k = tick * 256
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, slot, core_type=pl.KernelType.AIC)
            a_in: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("m128_a", slots=4)[slot], pl.Mem.Mat] = pl.load(x, [0, group * 4096 + k], [ROWS, 256], valid_shape=[live, 256], target_memory=pl.Mem.Mat)
            pl.tile.set_validshape(a_in, ROWS, 256)
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, slot, core_type=pl.KernelType.AIC)
            if tick_in_chunk == 0:
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 4 + sf_stage, core_type=pl.KernelType.AIC)
                if sf_stage == 0:
                    a_sf: pl.Tile[[16, ROWS], pl.INT16, pl.MemRef("m128_sfa0"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.load(xs, [group * 64 + k // 64, 0], [16, ROWS], valid_shape=[16, live], target_memory=pl.Mem.Mat)
                    b_sf: pl.Tile[[16, 256], pl.INT16, pl.MemRef("m128_sfb0"), pl.Mem.Mat] = pl.load(scales, [group * 64 + k // 64, worker % 4 * 256], [16, 256], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                else:
                    a_sf: pl.Tile[[16, ROWS], pl.INT16, pl.MemRef("m128_sfa1"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.load(xs, [group * 64 + k // 64, 0], [16, ROWS], valid_shape=[16, live], target_memory=pl.Mem.Mat)
                    b_sf: pl.Tile[[16, 256], pl.INT16, pl.MemRef("m128_sfb1"), pl.Mem.Mat] = pl.load(scales, [group * 64 + k // 64, worker % 4 * 256], [16, 256], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                pl.tile.set_validshape(a_sf, 16, ROWS)
                pl.tile.set_validshape(b_sf, 16, 256)
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 4 + sf_stage, core_type=pl.KernelType.AIC)
            if tick == 15:
                ob_sf: pl.Tile[[128, 160], pl.INT16, pl.MemRef("m128_osf"), pl.Mem.Mat] = pl.load(wos, [0, worker * 160], [128, 160], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 6, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, slot, core_type=pl.KernelType.AIC)
            a_read: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("m128_a", slots=4)[slot], pl.Mem.Mat] = pl.tile.create([ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
            b_read: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("m128_b", slots=4)[slot], pl.Mem.Mat] = pl.tile.create([256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
            if sf_stage == 0:
                a_scale: pl.Tile[[ROWS, 32], pl.FP8E8M0, pl.MemRef("m128_sfa0"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([ROWS, 32], pl.FP8E8M0, target_memory=pl.Mem.Mat)
            else:
                a_scale: pl.Tile[[ROWS, 32], pl.FP8E8M0, pl.MemRef("m128_sfa1"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([ROWS, 32], pl.FP8E8M0, target_memory=pl.Mem.Mat)
            if sf_stage == 0:
                b_scale: pl.Tile[[32, 256], pl.FP8E8M0, pl.MemRef("m128_sfb0"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([32, 256], pl.FP8E8M0, target_memory=pl.Mem.Mat)
            else:
                b_scale: pl.Tile[[32, 256], pl.FP8E8M0, pl.MemRef("m128_sfb1"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([32, 256], pl.FP8E8M0, target_memory=pl.Mem.Mat)
            bt = pl.tile.transpose_view(b_read)
            pl.system.wait_intra_block(pl.cast(slot, pl.INT32), pipe=pl.PipeType.MTE1)
            if tick == 15:
                pl.system.wait_intra_block(9, pipe=pl.PipeType.FIX)
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
            left_nh0_half0: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef("m128_left0"), pl.Mem.Left] = pl.tile.extract(a_read, 0, 0, [ROWS, 128], target_memory=pl.Mem.Left)
            right_nh0_half0: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("m128_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(bt, 0, 0, [128, 128], target_memory=pl.Mem.Right)
            if tick_in_chunk == 0:
                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 4 + sf_stage, core_type=pl.KernelType.AIC)
            ls_nh0_half0: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef("m128_ls", slots=2)[0], pl.Mem.LeftScale] = pl.tile.extract(a_scale, 0, tick_in_chunk * 8, [ROWS, 4], target_memory=pl.Mem.LeftScale)
            rs_nh0_half0: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("m128_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(b_scale, tick_in_chunk * 8, 0, [4, 128], target_memory=pl.Mem.RightScale)
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
            if tick == 0:
                acc0 = pl.matmul_mx(left_nh0_half0, ls_nh0_half0, right_nh0_half0, rs_nh0_half0, acc_phase=pl.AccPhase.Partial)
            else:
                acc0 = pl.matmul_mx_acc(acc0, left_nh0_half0, ls_nh0_half0, right_nh0_half0, rs_nh0_half0, acc_phase=pl.AccPhase.Partial)
            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
            left_nh0_half1: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef("m128_left1"), pl.Mem.Left] = pl.tile.extract(a_read, 0, 128, [ROWS, 128], target_memory=pl.Mem.Left)
            ls_nh0_half1: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef("m128_ls", slots=2)[1], pl.Mem.LeftScale] = pl.tile.extract(a_scale, 0, tick_in_chunk * 8 + 4, [ROWS, 4], target_memory=pl.Mem.LeftScale)
            right_nh0_half1: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("m128_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(bt, 128, 0, [128, 128], target_memory=pl.Mem.Right)
            rs_nh0_half1: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("m128_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(b_scale, tick_in_chunk * 8 + 4, 0, [4, 128], target_memory=pl.Mem.RightScale)
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
            if tick == 15:
                acc0 = pl.matmul_mx_acc(acc0, left_nh0_half1, ls_nh0_half1, right_nh0_half1, rs_nh0_half1, acc_phase=pl.AccPhase.Final)
                pl.tpush_to_aiv(acc0, split=0, dst=mailbox, aiv_subblockid=0, st_phase=pl.STPhase.Final)
                pl.system.set_intra_block(9, pipe=pl.PipeType.FIX)
            else:
                acc0 = pl.matmul_mx_acc(acc0, left_nh0_half1, ls_nh0_half1, right_nh0_half1, rs_nh0_half1, acc_phase=pl.AccPhase.Partial)
            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
            pl.system.set_intra_block(pl.cast(slot, pl.INT32), pipe=pl.PipeType.MTE1)
            pl.system.wait_intra_block(pl.cast(16 + slot, pl.INT32), pipe=pl.PipeType.MTE1)
            if tick == 15:
                pl.system.wait_intra_block(25, pipe=pl.PipeType.FIX)
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
            right_nh1_half0: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("m128_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(bt, 0, 128, [128, 128], target_memory=pl.Mem.Right)
            rs_nh1_half0: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("m128_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(b_scale, tick_in_chunk * 8, 128, [4, 128], target_memory=pl.Mem.RightScale)
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
            if tick == 0:
                acc1 = pl.matmul_mx(left_nh0_half0, ls_nh0_half0, right_nh1_half0, rs_nh1_half0, acc_phase=pl.AccPhase.Partial)
            else:
                acc1 = pl.matmul_mx_acc(acc1, left_nh0_half0, ls_nh0_half0, right_nh1_half0, rs_nh1_half0, acc_phase=pl.AccPhase.Partial)
            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
            right_nh1_half1: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("m128_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(bt, 128, 128, [128, 128], target_memory=pl.Mem.Right)
            rs_nh1_half1: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("m128_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(b_scale, tick_in_chunk * 8 + 4, 128, [4, 128], target_memory=pl.Mem.RightScale)
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
            if tick == 15:
                acc1 = pl.matmul_mx_acc(acc1, left_nh0_half1, ls_nh0_half1, right_nh1_half1, rs_nh1_half1, acc_phase=pl.AccPhase.Final)
                pl.tpush_to_aiv(acc1, split=0, dst=mailbox, aiv_subblockid=1, st_phase=pl.STPhase.Final)
                pl.system.set_intra_block(25, pipe=pl.PipeType.FIX)
            else:
                acc1 = pl.matmul_mx_acc(acc1, left_nh0_half1, ls_nh0_half1, right_nh1_half1, rs_nh1_half1, acc_phase=pl.AccPhase.Partial)
            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
            pl.system.set_intra_block(pl.cast(16 + slot, pl.INT32), pipe=pl.PipeType.MTE1)
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, slot, core_type=pl.KernelType.AIC)
            if tick_in_chunk == 3:
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 4 + sf_stage, core_type=pl.KernelType.AIC)
    for stage in pl.unroll(4):
        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage, core_type=pl.KernelType.AIC)
    for stage in pl.unroll(4, 6):
        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage, core_type=pl.KernelType.AIC)
    # Hand L1 to O-B only after every Wv B slot has been consumed. Publishing these
    # in the prologue would let AIV overwrite Wv B while the last MADs are still reading it.
    for slot in pl.unroll(4):
        pl.system.set_intra_block(pl.cast(4 + slot, pl.INT32), pipe=pl.PipeType.MTE1)
        pl.system.set_intra_block(pl.cast(20 + slot, pl.INT32), pipe=pl.PipeType.MTE1)
    # Slot 0 stays occupied by the on-chip mid of step 0; only slots 1..3 start empty.
    for stage in pl.unroll(1, 4):
        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage, core_type=pl.KernelType.AIC)
    ob_acc = pl.create_tile([ROWS, 160], dtype=pl.FP32, target_memory=pl.Mem.Acc)
    ob_scale: pl.Tile[[256, 160], pl.FP8E8M0, pl.MemRef("m128_osf"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([256, 160], pl.FP8E8M0, target_memory=pl.Mem.Mat)
    # O-B scales were issued from GM on the last Wv block (event 6); MTE1 may read them only now.
    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 6, core_type=pl.KernelType.AIC)
    scale_nz = pl.tensor.view(ms, [ROWS // 16, 4096], offsets=[0, 0])
    if ROWS == 128:
        scale_rows = pl.tensor.view(scale_nz, [512, 64])
    else:
        obs = pl.tensor.view(scale_nz, [ROWS, 256], layout=pl.MX_A_ZZ)
    early_a: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("m128_a", slots=4)[0], pl.Mem.Mat] = pl.tile.create([ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
    # Both AIVs assemble their K-half scales directly into this L1 slot. The two
    # [ROWS,4] halves are contiguous in the L1 scale slot.
    local_scale: pl.Tile[[2 * ROWS, 4], pl.FP8E8M0, pl.MemRef("m128_oas", slots=4)[0], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([2 * ROWS, 4], pl.FP8E8M0, target_memory=pl.Mem.Mat)
    # Both sub-blocks have staged step 0's O-B halves into L1 slot 0 (once per step).
    pl.system.wait_intra_block(pl.cast(4, pl.INT32), pipe=pl.PipeType.MTE1)
    pl.system.wait_intra_block(pl.cast(20, pl.INT32), pipe=pl.PipeType.MTE1)
    for half in pl.unroll(2):
        bank = half
        # Wait until sub-block `half` has staged its K half of mid into L1 slot 0.
        # Sub-block 1 lives at flag id 16 + 11.
        if half == 1:
            pl.system.wait_intra_block(27, pipe=pl.PipeType.MTE1)
        else:
            pl.system.wait_intra_block(11, pipe=pl.PipeType.MTE1)
        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
        left: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef("m128_left_ob", slots=2)[bank], pl.Mem.Left] = pl.tile.extract(early_a, 0, half * 128, [ROWS, 128], target_memory=pl.Mem.Left)
        ob_b_read: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("m128_b", slots=4)[0], pl.Mem.Mat] = pl.tile.create([160, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
        ob_bt = pl.tile.transpose_view(ob_b_read)
        ob_right: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef("m128_right", slots=2)[bank], pl.Mem.Right] = pl.tile.extract(ob_bt, half * 128, 0, [128, 160], target_memory=pl.Mem.Right)
        ob_ls: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef("m128_ls", slots=2)[bank], pl.Mem.LeftScale] = pl.tile.extract(local_scale, half * ROWS, 0, [ROWS, 4], target_memory=pl.Mem.LeftScale)
        ob_rs: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef("m128_rs", slots=2)[bank], pl.Mem.RightScale] = pl.tile.extract(ob_scale, worker * 8 + half * 4, 0, [4, 160], target_memory=pl.Mem.RightScale)
        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
        if half == 0:
            ob_acc = pl.matmul_mx(left, ob_ls, ob_right, ob_rs, acc_phase=pl.AccPhase.Partial)
        else:
            ob_acc = pl.matmul_mx_acc(ob_acc, left, ob_ls, ob_right, ob_rs, acc_phase=pl.AccPhase.Partial)
        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
        if half == 0:
            # Only the first AIV half is needed by the O1.h0 prefetch. Defer the
            # second mid-stored wait until O0.h1 has covered its production window.
            pl.system.wait_intra_block(13, pipe=pl.PipeType.MTE2)
            pl.system.sync_set(0, pipe=pl.PipeType.MTE2, ffts_mode=0, core_type=pl.KernelType.AIC)
            pl.system.sync_wait(0, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1, core_type=pl.KernelType.AIC)
            next_col = (worker + 1) % 32 * 256
            if ROWS == 128:
                next_half_1: pl.Tile[[128, 64], pl.BF16, pl.MemRef("m128_a", slots=4)[1], pl.Mem.Mat] = pl.load(mid, [0, (next_col) // 2], [128, 64], target_memory=pl.Mem.Mat)
            else:
                next_a: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("m128_a", slots=4)[1], pl.Mem.Mat] = pl.tile.create([ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                next_a = pl.tile.gather_row(next_a, mid, [0, 0], [0, next_col], [ROWS, 128])
            if ROWS == 128:
                scale_half = pl.tensor.view(scale_rows, [8, 64], offsets=[(worker + 1) % 32 * 16, 0])
                half_mx = pl.tensor.view(scale_half, [128, 4], layout=pl.MX_A_ZZ)
                next_sf: pl.Tile[[128, 4], pl.FP8E8M0, pl.MemRef("m128_oas", slots=4)[1], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.load(half_mx, [0, 0], [128, 4], valid_shape=[128, 4], target_memory=pl.Mem.Mat)
            else:
                next_sf: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef("m128_oas", slots=4)[1], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.load(obs, [0, (worker + 1) % 32 * 8], [ROWS, 4], valid_shape=[ROWS, 4], target_memory=pl.Mem.Mat)
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
    pl.system.set_intra_block(4, pipe=pl.PipeType.MTE1)
    pl.system.set_intra_block(20, pipe=pl.PipeType.MTE1)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
    for step in pl.unroll(1, 31):
        slot = step % 4
        col = (worker + step) % 32 * 256
        if step == 1:
            pl.system.wait_intra_block(29, pipe=pl.PipeType.MTE2)
            pl.system.sync_set(1, pipe=pl.PipeType.MTE2, ffts_mode=0, core_type=pl.KernelType.AIC)
            pl.system.sync_wait(1, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2, core_type=pl.KernelType.AIC)
            if ROWS == 128:
                next_half_2: pl.Tile[[128, 64], pl.BF16, pl.MemRef("m128_a", slots=4)[2], pl.Mem.Mat] = pl.load(mid, [0, (col + 128) // 2], [128, 64], target_memory=pl.Mem.Mat)
            else:
                next_a: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("m128_a", slots=4)[1], pl.Mem.Mat] = pl.tile.create([ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                next_a = pl.tile.gather_row(next_a, mid, [0, 128], [0, col + 128], [ROWS, 128])
            next_a: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("m128_a", slots=4)[1], pl.Mem.Mat] = pl.tile.create([ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
            if ROWS == 128:
                scale_half = pl.tensor.view(scale_rows, [8, 64], offsets=[(worker + step) % 32 * 16 + 8, 0])
                half_mx = pl.tensor.view(scale_half, [128, 4], layout=pl.MX_A_ZZ)
                next_sf_second: pl.Tile[[128, 4], pl.FP8E8M0, pl.MemRef("m128_oas", slots=4)[2], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.load(half_mx, [0, 0], [128, 4], valid_shape=[128, 4], target_memory=pl.Mem.Mat)
            else:
                next_sf_second: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef("m128_oas", slots=4)[2], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.load(obs, [0, (worker + step) % 32 * 8 + 4], [ROWS, 4], valid_shape=[ROWS, 4], target_memory=pl.Mem.Mat)
            oa_sf_step1: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef("m128_oas", slots=4)[1], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([ROWS, 4], pl.FP8E8M0, target_memory=pl.Mem.Mat)
            pl.tile.set_validshape(oa_sf_step1, ROWS, 4)
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 4, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, slot, core_type=pl.KernelType.AIC)
            pl.system.wait_intra_block(pl.cast(4 + slot, pl.INT32), pipe=pl.PipeType.MTE1)
            pl.system.wait_intra_block(pl.cast(20 + slot, pl.INT32), pipe=pl.PipeType.MTE1)
            ob_b_read: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("m128_b", slots=4)[slot], pl.Mem.Mat] = pl.tile.create([160, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
            ob_bt = pl.tile.transpose_view(ob_b_read)
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
            if ROWS == 128:
                next_half_1: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("m128_a", slots=4)[1], pl.Mem.Mat] = pl.tile.create([128, 128], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                left0: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef("m128_left0"), pl.Mem.Left] = pl.tile.extract(next_half_1, 0, 0, [ROWS, 128], target_memory=pl.Mem.Left)
            else:
                left0: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef("m128_left0"), pl.Mem.Left] = pl.tile.extract(next_a, 0, 0, [ROWS, 128], target_memory=pl.Mem.Left)
            ob_ls0: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef("m128_ls", slots=2)[0], pl.Mem.LeftScale] = pl.tile.extract(oa_sf_step1, 0, 0, [ROWS, 4], target_memory=pl.Mem.LeftScale)
            ob_right0: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef("m128_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(ob_bt, 0, 0, [128, 160], target_memory=pl.Mem.Right)
            ob_rs0: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef("m128_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(ob_scale, col // 64 * 2, 0, [4, 160], target_memory=pl.Mem.RightScale)
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
            ob_acc = pl.matmul_mx_acc(ob_acc, left0, ob_ls0, ob_right0, ob_rs0, acc_phase=pl.AccPhase.Partial)
            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 4, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
            if ROWS == 128:
                next_half_2: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("m128_a", slots=4)[2], pl.Mem.Mat] = pl.tile.create([128, 128], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                left1: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef("m128_left1"), pl.Mem.Left] = pl.tile.extract(next_half_2, 0, 0, [ROWS, 128], target_memory=pl.Mem.Left)
            else:
                left1: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef("m128_left1"), pl.Mem.Left] = pl.tile.extract(next_a, 0, 128, [ROWS, 128], target_memory=pl.Mem.Left)
            ob_ls1: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef("m128_ls", slots=2)[1], pl.Mem.LeftScale] = pl.tile.extract(next_sf_second, 0, 0, [ROWS, 4], target_memory=pl.Mem.LeftScale)
            ob_right1: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef("m128_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(ob_bt, 128, 0, [128, 160], target_memory=pl.Mem.Right)
            ob_rs1: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef("m128_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(ob_scale, col // 64 * 2 + 4, 0, [4, 160], target_memory=pl.Mem.RightScale)
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
            ob_acc = pl.matmul_mx_acc(ob_acc, left1, ob_ls1, ob_right1, ob_rs1, acc_phase=pl.AccPhase.Partial)
            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
        else:
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, slot, core_type=pl.KernelType.AIC)
            if ROWS == 128:
                next_a2: pl.Tile[[128, 128], pl.BF16, pl.MemRef("m128_a", slots=4)[slot], pl.Mem.Mat] = pl.load(mid, [0, (col) // 2], [128, 128], target_memory=pl.Mem.Mat)
            else:
                next_a2: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("m128_a", slots=4)[slot], pl.Mem.Mat] = pl.load(mid, [0, col], [ROWS, 256], target_memory=pl.Mem.Mat)
            if ROWS == 128:
                scale_panel = pl.tensor.view(scale_rows, [16, 64], offsets=[(worker + step) % 32 * 16, 0])
                panel_mx = pl.tensor.view(scale_panel, [256, 4], layout=pl.MX_A_ZZ)
                oa_sf_loaded: pl.Tile[[256, 4], pl.FP8E8M0, pl.MemRef("m128_oas", slots=4)[slot], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.load(panel_mx, [0, 0], [256, 4], valid_shape=[256, 4], target_memory=pl.Mem.Mat)
            else:
                oa_sf_loaded: pl.Tile[[ROWS, 32], pl.FP8E8M0, pl.MemRef("m128_oas", slots=4)[slot], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.load(obs, [0, (worker + step) % 32 * 8], [ROWS, 32], valid_shape=[ROWS, 8], target_memory=pl.Mem.Mat)
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, slot, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, slot, core_type=pl.KernelType.AIC)
            pl.system.wait_intra_block(pl.cast(4 + slot, pl.INT32), pipe=pl.PipeType.MTE1)
            pl.system.wait_intra_block(pl.cast(20 + slot, pl.INT32), pipe=pl.PipeType.MTE1)
            for half in pl.unroll(2):
                bank = half
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                ob_a_read: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("m128_a", slots=4)[slot], pl.Mem.Mat] = pl.tile.create([ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                ob_b_read: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("m128_b", slots=4)[slot], pl.Mem.Mat] = pl.tile.create([160, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                ob_bt = pl.tile.transpose_view(ob_b_read)
                left: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef("m128_left_ob", slots=2)[bank], pl.Mem.Left] = pl.tile.extract(ob_a_read, 0, half * 128, [ROWS, 128], target_memory=pl.Mem.Left)
                ob_right: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef("m128_right", slots=2)[bank], pl.Mem.Right] = pl.tile.extract(ob_bt, half * 128, 0, [128, 160], target_memory=pl.Mem.Right)
                if ROWS == 128:
                    ob_ls: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef("m128_ls_ob", slots=2)[bank], pl.Mem.LeftScale] = pl.tile.extract(oa_sf_loaded, half * 128, 0, [ROWS, 4], target_memory=pl.Mem.LeftScale)
                else:
                    ob_ls: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef("m128_ls_ob", slots=2)[bank], pl.Mem.LeftScale] = pl.tile.extract(oa_sf_loaded, 0, half * 4, [ROWS, 4], target_memory=pl.Mem.LeftScale)
                ob_rs: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef("m128_rs", slots=2)[bank], pl.Mem.RightScale] = pl.tile.extract(ob_scale, col // 64 * 2 + half * 4, 0, [4, 160], target_memory=pl.Mem.RightScale)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                ob_acc = pl.matmul_mx_acc(ob_acc, left, ob_ls, ob_right, ob_rs, acc_phase=pl.AccPhase.Partial)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
        pl.system.set_intra_block(pl.cast(4 + slot, pl.INT32), pipe=pl.PipeType.MTE1)
        pl.system.set_intra_block(pl.cast(20 + slot, pl.INT32), pipe=pl.PipeType.MTE1)
        if step == 1:
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, slot, core_type=pl.KernelType.AIC)
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2, core_type=pl.KernelType.AIC)
        else:
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, slot, core_type=pl.KernelType.AIC)
    slot = 31 % 4
    col = (worker + 31) % 32 * 256
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, slot, core_type=pl.KernelType.AIC)
    if ROWS == 128:
        next_a2: pl.Tile[[128, 128], pl.BF16, pl.MemRef("m128_a", slots=4)[slot], pl.Mem.Mat] = pl.load(mid, [0, (col) // 2], [128, 128], target_memory=pl.Mem.Mat)
    else:
        next_a2: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("m128_a", slots=4)[slot], pl.Mem.Mat] = pl.load(mid, [0, col], [ROWS, 256], target_memory=pl.Mem.Mat)
    if ROWS == 128:
        scale_panel = pl.tensor.view(scale_rows, [16, 64], offsets=[(worker + 31) % 32 * 16, 0])
        panel_mx = pl.tensor.view(scale_panel, [256, 4], layout=pl.MX_A_ZZ)
        next_sf2: pl.Tile[[256, 4], pl.FP8E8M0, pl.MemRef("m128_oas", slots=4)[slot], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.load(panel_mx, [0, 0], [256, 4], valid_shape=[256, 4], target_memory=pl.Mem.Mat)
    else:
        next_sf2: pl.Tile[[ROWS, 32], pl.FP8E8M0, pl.MemRef("m128_oas", slots=4)[slot], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.load(obs, [0, (worker + 31) % 32 * 8], [ROWS, 32], valid_shape=[ROWS, 8], target_memory=pl.Mem.Mat)
    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, slot, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, slot, core_type=pl.KernelType.AIC)
    pl.system.wait_intra_block(pl.cast(4 + slot, pl.INT32), pipe=pl.PipeType.MTE1)
    pl.system.wait_intra_block(pl.cast(20 + slot, pl.INT32), pipe=pl.PipeType.MTE1)
    last_b: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("m128_b", slots=4)[slot], pl.Mem.Mat] = pl.tile.create([160, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
    ob_bt = pl.tile.transpose_view(last_b)
    ob_a_read: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("m128_a", slots=4)[slot], pl.Mem.Mat] = pl.tile.create([ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
    # Finish both K halves on the full N160 accumulator; do not repeat MADs for output fragments.
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
    ob_right0: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef("m128_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(ob_bt, 0, 0, [128, 160], target_memory=pl.Mem.Right)
    ob_rs0: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef("m128_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(ob_scale, col // 64 * 2, 0, [4, 160], target_memory=pl.Mem.RightScale)
    ob_left0: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef("m128_left_ob", slots=2)[0], pl.Mem.Left] = pl.tile.extract(ob_a_read, 0, 0, [ROWS, 128], target_memory=pl.Mem.Left)
    ob_ls0: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef("m128_ls", slots=2)[0], pl.Mem.LeftScale] = pl.tile.extract(next_sf2, 0, 0, [ROWS, 4], target_memory=pl.Mem.LeftScale)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
    ob_acc = pl.matmul_mx_acc(ob_acc, ob_left0, ob_ls0, ob_right0, ob_rs0, acc_phase=pl.AccPhase.Partial)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
    ob_right1: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef("m128_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(ob_bt, 128, 0, [128, 160], target_memory=pl.Mem.Right)
    ob_rs1: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef("m128_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(ob_scale, col // 64 * 2 + 4, 0, [4, 160], target_memory=pl.Mem.RightScale)
    ob_left1: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef("m128_left_ob", slots=2)[1], pl.Mem.Left] = pl.tile.extract(ob_a_read, 0, 128, [ROWS, 128], target_memory=pl.Mem.Left)
    if ROWS == 128:
        ob_ls1: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef("m128_ls", slots=2)[1], pl.Mem.LeftScale] = pl.tile.extract(next_sf2, 128, 0, [ROWS, 4], target_memory=pl.Mem.LeftScale)
    else:
        ob_ls1: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef("m128_ls", slots=2)[1], pl.Mem.LeftScale] = pl.tile.extract(next_sf2, 0, 4, [ROWS, 4], target_memory=pl.Mem.LeftScale)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
    ob_acc = pl.matmul_mx_acc(ob_acc, ob_left1, ob_ls1, ob_right1, ob_rs1)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
    valid = pl.set_validshape(ob_acc, live, 160)
    y = pl.store(valid, [0, worker * 160], y)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
    pl.system.set_intra_block(pl.cast(4 + slot, pl.INT32), pipe=pl.PipeType.MTE1)
    pl.system.set_intra_block(pl.cast(20 + slot, pl.INT32), pipe=pl.PipeType.MTE1)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, slot, core_type=pl.KernelType.AIC)
    for bank in pl.unroll(2):
        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
    for stage in pl.unroll(4):
        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage, core_type=pl.KernelType.AIC)
    pl.system.wait_intra_block(15, pipe=pl.PipeType.MTE1)
    pl.system.wait_intra_block(31, pipe=pl.PipeType.MTE1)
    # Drain PIPE_FIX stores to GM before kernel exit.
    pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.S, 0, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.S, 0, core_type=pl.KernelType.AIC)
    return mid, ms, y


@pl.jit.incore(level=pl.Level.AIV)
def o_proj_fused_m128_vector(
    wv: pl.Tensor,
    wo: pl.Tensor,
    mid: pl.InOut[pl.Tensor],
    ms: pl.InOut[pl.Tensor],
    ROWS: pl.constexpr,
    READS: pl.constexpr,
    BANKS: pl.constexpr,
):
    pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
    worker = pl.tile.get_block_idx()
    lane = pl.tile.get_subblock_idx()
    weight = pl.tensor.view(wv, [LOCAL_O_WIDTH, 4096])
    for stage in pl.unroll(3):
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, stage)
    for stage in pl.unroll(3, 5):
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, stage)
    pl.static_assert(READS == 2 or READS == 3, "expect two or three Wv reads")
    pl.static_assert(BANKS == READS + 2, "reserve two Wv packing slots")
    # Keep separate cursors for raw Wv panels and the two alternating NZ tiles.
    for tick in pl.unroll(READS):
        raw_w: pl.Tile[[128, 256], pl.FP8E4M3FN, pl.MemRef("m128_epi", slots=BANKS)[tick], pl.Mem.Vec] = pl.tile.load(weight, [worker * 256 + lane * 128, tick * 256], [128, 256], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 2 + tick)
    for tick in pl.unroll(16):
        raw_slot = tick % READS
        nz_slot = tick % 2
        l1_slot = tick % 4
        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 2 + raw_slot)
        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 3 + nz_slot)
        raw: pl.Tile[[128, 256], pl.FP8E4M3FN, pl.MemRef("m128_epi", slots=BANKS)[raw_slot], pl.Mem.Vec] = pl.tile.create([128, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Vec)
        packed = pl.tile.reinterpret_view(pl.tile.reinterpret_view(raw, pl.INT8), pl.BF16, shape=[16384])
        # reg.store needs a constant slot index to retain the compact TileView.
        if nz_slot == 0:
            nz: pl.Tile[[128, 128], pl.BF16, pl.MemRef("m128_epi", slots=BANKS)[READS], pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one)] = pl.tile.create([128, 128], pl.BF16, target_memory=pl.Mem.Vec)
        else:
            nz: pl.Tile[[128, 128], pl.BF16, pl.MemRef("m128_epi", slots=BANKS)[READS + 1], pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one)] = pl.tile.create([128, 128], pl.BF16, target_memory=pl.Mem.Vec)
        with pl.reg_scope(auto_sync=False):
            for row in pl.hardware_loop(128):
                words_wv = pl.reg.load(packed, offset=row * 128, lanes=128)
                written_wv = pl.reg.store(nz, offset=row * 16, value=words_wv, block_stride=129)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 2 + raw_slot)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 3 + nz_slot)
        if tick + READS < 16:
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 2 + raw_slot)
            next_raw: pl.Tile[[128, 256], pl.FP8E4M3FN, pl.MemRef("m128_epi", slots=BANKS)[raw_slot], pl.Mem.Vec] = pl.tile.load(weight, [worker * 256 + lane * 128, (tick + READS) * 256], [128, 256], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 2 + raw_slot)
        else:
            # With three reads the last Wv tile consumes event 2 before
            # the third O-B read can post to that event again.
            o_step = tick + READS - 16
            col_k = (worker + o_step) % 32 * 256
            raw_o: pl.Tile[[80, 256], pl.FP8E4M3FN, pl.MemRef("m128_o_raw", slots=READS)[o_step], pl.Mem.Vec] = pl.tile.load(wo, [worker * 160 + lane * 80, col_k], [80, 256], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, o_step)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 3 + nz_slot)
        target: pl.Tile[[256, 128], pl.BF16, pl.MemRef("m128_b", slots=4)[l1_slot], pl.Mem.Mat] = pl.tile.create([256, 128], pl.BF16, target_memory=pl.Mem.Mat)
        pl.system.wait_intra_block(pl.cast(lane * 16 + l1_slot, pl.INT32), pipe=pl.PipeType.MTE3)
        pushed = pl.tile.assemble(target, nz, [lane * 128, 0])
        pl.system.set_intra_block(pl.cast(lane * 16 + l1_slot, pl.INT32), pipe=pl.PipeType.MTE3)
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 3 + nz_slot)
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 2)
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 3)
    if READS == 3:
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 4)
    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 3)
    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 4)
    # Publish the epilogue UB stage before the last Wv MADs.
    pl.system.set_intra_block(pl.cast(9 + lane * 16, pl.INT32), pipe=pl.PipeType.V)
    # Slots 0 and 1 now hold the mailbox and quantization scratch.
    # With three reads, all Wv writes to slots 2..4 have drained, so
    # those slots can stage O-B weights until the final panel.
    pool: pl.Tile[[1, ROWS * 128], pl.BF16, pl.MemRef("m128_epi", slots=BANKS)[0], pl.Mem.Vec] = pl.tile.create([1, ROWS * 128], pl.BF16, target_memory=pl.Mem.Vec)
    mailbox = pl.tile.reshape(pool, [ROWS, 128])
    scratch: pl.Tile[[1, ROWS * 70], pl.BF16, pl.MemRef("m128_epi", slots=BANKS)[1], pl.Mem.Vec] = pl.tile.create([1, ROWS * 70], pl.BF16, target_memory=pl.Mem.Vec)
    raw_q = pl.tile.slice(scratch, [1, ROWS * 64], [0, 0])
    raw_c = pl.tile.slice(scratch, [1, ROWS * 4], [0, ROWS * 66])
    quant = pl.tile.reinterpret_view(raw_q, pl.INT8, shape=[ROWS * 128])
    if ROWS == 16:
        # The permute generates a 64-lane vector even when only 32 lanes are written.
        pad_store: pl.Tile[[1, 64], pl.UINT16, pl.MemRef("m128_sf"), pl.Mem.Vec] = pl.tile.create([1, 64], pl.UINT16, target_memory=pl.Mem.Vec)
        pairs = pl.tile.reshape(pad_store, [64])
    else:
        scale_store: pl.Tile[[1, ROWS * 2], pl.UINT16, pl.MemRef("m128_sf"), pl.Mem.Vec] = pl.tile.create([1, ROWS * 2], pl.UINT16, target_memory=pl.Mem.Vec)
        pairs = pl.tile.reshape(scale_store, [ROWS * 2])
    codes_tmp = pl.tile.reinterpret_view(raw_c, pl.UINT16, shape=[ROWS * 4])
    for step in pl.unroll(2):
        raw_slot = step % READS
        nz_slot = step % 3
        l1_slot = step % 4
        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, raw_slot)
        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, nz_slot)
        pre_raw_o_read: pl.Tile[[80, 256], pl.FP8E4M3FN, pl.MemRef("m128_o_raw", slots=READS)[raw_slot], pl.Mem.Vec] = pl.tile.create([80, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Vec)
        pre_packed_o = pl.tile.reinterpret_view(pl.tile.reinterpret_view(pre_raw_o_read, pl.INT8), pl.BF16, shape=[10240])
        if nz_slot == 0:
            if READS == 3:
                pre_nz_o: pl.Tile[[80, 128], pl.BF16, pl.MemRef("m128_epi", slots=BANKS)[2], pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one)] = pl.tile.create([80, 128], pl.BF16, target_memory=pl.Mem.Vec)
            else:
                pre_nz_o: pl.Tile[[80, 128], pl.BF16, pl.MemRef("m128_o_nz", slots=3)[0], pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one)] = pl.tile.create([80, 128], pl.BF16, target_memory=pl.Mem.Vec)
        elif nz_slot == 1:
            if READS == 3:
                pre_nz_o: pl.Tile[[80, 128], pl.BF16, pl.MemRef("m128_epi", slots=BANKS)[3], pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one)] = pl.tile.create([80, 128], pl.BF16, target_memory=pl.Mem.Vec)
            else:
                pre_nz_o: pl.Tile[[80, 128], pl.BF16, pl.MemRef("m128_o_nz", slots=3)[1], pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one)] = pl.tile.create([80, 128], pl.BF16, target_memory=pl.Mem.Vec)
        else:
            if READS == 3:
                pre_nz_o: pl.Tile[[80, 128], pl.BF16, pl.MemRef("m128_epi", slots=BANKS)[4], pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one)] = pl.tile.create([80, 128], pl.BF16, target_memory=pl.Mem.Vec)
            else:
                pre_nz_o: pl.Tile[[80, 128], pl.BF16, pl.MemRef("m128_o_nz", slots=3)[2], pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one)] = pl.tile.create([80, 128], pl.BF16, target_memory=pl.Mem.Vec)
        with pl.reg_scope(auto_sync=False):
            for row in pl.hardware_loop(80):
                pre_words_o = pl.reg.load(pre_packed_o, offset=row * 128, lanes=128)
                pre_written_o = pl.reg.store(pre_nz_o, offset=row * 16, value=pre_words_o, block_stride=81)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, raw_slot)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, nz_slot)
        if step + READS < 32:
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, raw_slot)
            col_k = (worker + step + READS) % 32 * 256
            pre_next_o: pl.Tile[[80, 256], pl.FP8E4M3FN, pl.MemRef("m128_o_raw", slots=READS)[raw_slot], pl.Mem.Vec] = pl.tile.load(wo, [worker * 160 + lane * 80, col_k], [80, 256], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, raw_slot)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, nz_slot)
        pre_target_o: pl.Tile[[160, 128], pl.BF16, pl.MemRef("m128_b", slots=4)[l1_slot], pl.Mem.Mat] = pl.tile.create([160, 128], pl.BF16, target_memory=pl.Mem.Mat)
        pl.system.wait_intra_block(pl.cast(4 + lane * 16 + l1_slot, pl.INT32), pipe=pl.PipeType.MTE3)
        pre_pushed_o = pl.tile.assemble(pre_target_o, pre_nz_o, [lane * 80, 0])
        pl.system.set_intra_block(pl.cast(4 + lane * 16 + l1_slot, pl.INT32), pipe=pl.PipeType.MTE3)
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, nz_slot)
    pl.system.wait_intra_block(pl.cast(9 + lane * 16, pl.INT32), pipe=pl.PipeType.V)
    pl.tile.mark_remote_written(mailbox)
    if READS == 3:
        q_nz: pl.Tile[[ROWS, 64], pl.BF16, pl.MemRef("m128_q_pack"), pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one)] = pl.tile.create([ROWS, 64], pl.BF16, target_memory=pl.Mem.Vec)
    else:
        q_nz: pl.Tile[[ROWS, 64], pl.BF16, pl.MemRef("m128_epi", slots=BANKS)[2], pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one)] = pl.tile.create([ROWS, 64], pl.BF16, target_memory=pl.Mem.Vec)
    if ROWS == 128:
        q, codes = _quant_panel_nz(ROWS, mailbox, quant, pairs, codes_tmp, q_nz)
    else:
        q, codes = _quant_panel(ROWS, mailbox, ROWS, quant, pairs, codes_tmp, False, True, 4)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 5)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 5)
        q_flat = pl.tile.reshape(q, [ROWS * 128])
        q_bf_flat = pl.tile.reinterpret_view(pl.tile.reinterpret_view(q_flat, pl.INT8), pl.BF16, shape=[ROWS * 64])
        with pl.reg_scope(auto_sync=False):
            for q_row in pl.hardware_loop(ROWS):
                q_words = pl.reg.load(q_bf_flat, offset=q_row * 64, lanes=64)
                q_written = pl.reg.store(q_nz, offset=q_row * 16, value=q_words, block_stride=ROWS + 1)
    pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 5)
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 5)
    target_a: pl.Tile[[ROWS, 128], pl.BF16, pl.MemRef("m128_a", slots=4)[0], pl.Mem.Mat] = pl.tile.create([ROWS, 128], pl.BF16, target_memory=pl.Mem.Mat)
    # The NZ column offset must be a compile-time constant; the lane selects the K half.
    if lane == 0:
        pushed_a = pl.tile.assemble(target_a, q_nz, [0, 0])
    else:
        pushed_a = pl.tile.assemble(target_a, q_nz, [0, 64])
    # Assemble each K-half scale contiguously in L1. The self-mid-ready
    # event covers both activation and scales.
    sf_nz: pl.Tile[[ROWS // 8, 16], pl.BF16, pl.MemRef("m128_sf"), pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major)] = pl.tile.create([ROWS // 8, 16], pl.BF16, target_memory=pl.Mem.Vec)
    own_sf: pl.Tile[[ROWS, 16], pl.BF16, pl.MemRef("m128_oas", slots=4)[0], pl.Mem.Mat] = pl.tile.create([ROWS, 16], pl.BF16, target_memory=pl.Mem.Mat)
    sent_sf = pl.tile.assemble(own_sf, sf_nz, [lane * (ROWS // 8), 0])
    pl.system.set_intra_block(pl.cast(11 + lane * 16, pl.INT32), pipe=pl.PipeType.MTE3)
    if ROWS == 128:
        if lane == 0:
            mid = pl.tile.store(q_nz, [0, (worker % 32) * 128], mid)
        else:
            mid = pl.tile.store(q_nz, [0, (worker % 32) * 128 + 64], mid)
    else:
        mid = pl.store(q, [0, worker * 256 + lane * 128], mid)
    if ROWS == 128:
        scale_nz = pl.tensor.view(ms, [8, 4096], offsets=[0, 0])
        scale_rows = pl.tensor.view(scale_nz, [512, 64])
        scale_rows = pl.store(codes, [(worker * 2 + lane) * 8, 0], scale_rows)
    else:
        ms = pl.store(codes, [0, worker * 128 + lane * 64], ms)
    pl.system.set_intra_block(pl.cast(13 + lane * 16, pl.INT32), pipe=pl.PipeType.MTE3)
    for step in pl.unroll(2, 32):
        raw_slot = step % READS
        nz_slot = step % 3
        l1_slot = step % 4
        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, raw_slot)
        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, nz_slot)
        post_raw_o_read: pl.Tile[[80, 256], pl.FP8E4M3FN, pl.MemRef("m128_o_raw", slots=READS)[raw_slot], pl.Mem.Vec] = pl.tile.create([80, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Vec)
        post_packed_o = pl.tile.reinterpret_view(pl.tile.reinterpret_view(post_raw_o_read, pl.INT8), pl.BF16, shape=[10240])
        if nz_slot == 0:
            if READS == 3:
                post_nz_o: pl.Tile[[80, 128], pl.BF16, pl.MemRef("m128_epi", slots=BANKS)[2], pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one)] = pl.tile.create([80, 128], pl.BF16, target_memory=pl.Mem.Vec)
            else:
                post_nz_o: pl.Tile[[80, 128], pl.BF16, pl.MemRef("m128_o_nz", slots=3)[0], pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one)] = pl.tile.create([80, 128], pl.BF16, target_memory=pl.Mem.Vec)
        elif nz_slot == 1:
            if READS == 3:
                post_nz_o: pl.Tile[[80, 128], pl.BF16, pl.MemRef("m128_epi", slots=BANKS)[3], pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one)] = pl.tile.create([80, 128], pl.BF16, target_memory=pl.Mem.Vec)
            else:
                post_nz_o: pl.Tile[[80, 128], pl.BF16, pl.MemRef("m128_o_nz", slots=3)[1], pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one)] = pl.tile.create([80, 128], pl.BF16, target_memory=pl.Mem.Vec)
        else:
            if READS == 3:
                post_nz_o: pl.Tile[[80, 128], pl.BF16, pl.MemRef("m128_epi", slots=BANKS)[4], pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one)] = pl.tile.create([80, 128], pl.BF16, target_memory=pl.Mem.Vec)
            else:
                post_nz_o: pl.Tile[[80, 128], pl.BF16, pl.MemRef("m128_o_nz", slots=3)[2], pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one)] = pl.tile.create([80, 128], pl.BF16, target_memory=pl.Mem.Vec)
        with pl.reg_scope(auto_sync=False):
            for row in pl.hardware_loop(80):
                post_words_o = pl.reg.load(post_packed_o, offset=row * 128, lanes=128)
                post_written_o = pl.reg.store(post_nz_o, offset=row * 16, value=post_words_o, block_stride=81)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, raw_slot)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, nz_slot)
        if step + READS < 32:
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, raw_slot)
            col_k = (worker + step + READS) % 32 * 256
            post_next_o: pl.Tile[[80, 256], pl.FP8E4M3FN, pl.MemRef("m128_o_raw", slots=READS)[raw_slot], pl.Mem.Vec] = pl.tile.load(wo, [worker * 160 + lane * 80, col_k], [80, 256], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, raw_slot)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, nz_slot)
        post_target_o: pl.Tile[[160, 128], pl.BF16, pl.MemRef("m128_b", slots=4)[l1_slot], pl.Mem.Mat] = pl.tile.create([160, 128], pl.BF16, target_memory=pl.Mem.Mat)
        pl.system.wait_intra_block(pl.cast(4 + lane * 16 + l1_slot, pl.INT32), pipe=pl.PipeType.MTE3)
        post_pushed_o = pl.tile.assemble(post_target_o, post_nz_o, [lane * 80, 0])
        pl.system.set_intra_block(pl.cast(4 + lane * 16 + l1_slot, pl.INT32), pipe=pl.PipeType.MTE3)
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, nz_slot)
    for slot in pl.unroll(4):
        pl.system.wait_intra_block(pl.cast(lane * 16 + slot, pl.INT32), pipe=pl.PipeType.MTE3)
        pl.system.wait_intra_block(pl.cast(4 + lane * 16 + slot, pl.INT32), pipe=pl.PipeType.MTE3)
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 0)
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 1)
    if READS == 3:
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 2)
    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 1)
    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 2)
    pl.system.set_intra_block(pl.cast(15 + lane * 16, pl.INT32), pipe=pl.PipeType.MTE3)
    return mid, ms


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def o_proj_fused_m128_group(
    x: pl.Tensor,
    xs: pl.Tensor,
    wv: pl.Tensor,
    wvs: pl.Tensor,
    wo: pl.Tensor,
    wos: pl.Tensor,
    mid: pl.InOut[pl.Tensor],
    ms: pl.InOut[pl.Tensor],
    y: pl.Out[pl.Tensor],
    ROWS: pl.constexpr,
    READS: pl.constexpr,
    BANKS: pl.constexpr,
):
    mid, ms, y = o_proj_fused_m128_cube(x, xs, wvs, wos, mid, ms, y, ROWS)
    mid, ms = o_proj_fused_m128_vector(wv, wo, mid, ms, ROWS, READS, BANKS)
    return mid, ms, y


@pl.jit.inline(auto_scope=False)
def _m128_pipeline(
    x: pl.Tensor,
    xs: pl.Tensor,
    wv: pl.Tensor,
    wvs: pl.Tensor,
    mid: pl.Tensor,
    ms: pl.Tensor,
    wo: pl.Tensor,
    wos: pl.Tensor,
    y: pl.Tensor,
    deps: pl.Array[1, pl.TASK_ID],
    dep_count: pl.constexpr,
    ROWS: pl.constexpr,
    READS: pl.constexpr,
    BANKS: pl.constexpr,
):
    with pl.spmd(pl.system.available_cluster_count(), sync_start=True, name_hint="o_proj_fused_m128", deps=[deps[i] for i in range(dep_count)]) as ready:
        mid, ms, y = o_proj_fused_m128_group(x, xs, wv, wvs, wo, wos, mid, ms, y, ROWS, READS, BANKS)
    return ready


@pl.jit.incore(level=pl.Level.AIC)
def o_proj_fused_small_cube(
    x: pl.Tensor,
    xs: pl.Tensor,
    wv: pl.Tensor,
    wvs: pl.Tensor,
    wo: pl.Tensor,
    wos: pl.Tensor,
    mid: pl.InOut[pl.Tensor],
    ms: pl.InOut[pl.Tensor],
    active: pl.Scalar[pl.INDEX],
    y: pl.Out[pl.Tensor],
    fused: pl.constexpr,
    run_wv: pl.constexpr,
    ROWS: pl.constexpr,
    OB_ROWS: pl.constexpr,
    STAGES: pl.constexpr,
):
    """Issue grouped Wv and O-B. FIX writes BF16 directly to the two vector lanes."""
    worker = pl.tile.get_block_idx()
    if run_wv:
        weight = pl.tensor.view(wv, [LOCAL_O_WIDTH, 4096])
        scales = pl.tensor.view(wvs, [512, 1024])
        mailbox: pl.Tile[[ROWS, 128], pl.BF16, pl.MemRef("projection_ub"), pl.Mem.Vec] = pl.tile.create(
            [ROWS, 128], pl.BF16, target_memory=pl.Mem.Vec
        )
        for panelid in pl.unroll(1):
            panel = worker
            group = panel // 4
            col = panel * 256
            # ND int16 scale pairs land in L1 in the same byte order as MX_B_NN.
            pairs: pl.Tile[[64, 256], pl.INT16, pl.MemRef("weight_pairs"), pl.Mem.Mat] = pl.load(
                scales, [group * 64, panel % 4 * 256], [64, 256], target_memory=pl.Mem.Mat
            )
            pl.tile.set_validshape(pairs, 64, 256)
            sb: pl.Tile[[128, 256], pl.FP8E8M0, pl.MemRef("weight_pairs"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([128, 256], pl.FP8E8M0, target_memory=pl.Mem.Mat)
            for rowid in pl.unroll(1):
                row = 0
                live = ROWS
                # DeepInfer packs adjacent K32 exponents into one INT16.
                # ND-to-NZ of [K/64, M] produces the MX-A scale bytes in L1.
                xp: pl.Tile[[64, ROWS], pl.INT16, pl.MemRef("x_pairs"), pl.Mem.Mat] = pl.load(
                    xs, [group * 64, row], [64, ROWS], valid_shape=[64, live], target_memory=pl.Mem.Mat
                )
                pl.tile.set_validshape(xp, 64, ROWS)
                sa_read: pl.Tile[[ROWS, 128], pl.FP8E8M0, pl.MemRef("x_pairs"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([ROWS, 128], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                acc = pl.create_tile([ROWS, 256], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                # Prefetch consecutive K=256 L1 tiles. Each feeds two alternating K=128
                # L0 banks. Only signal reuse when another iteration owns the slot.
                # Keep the hot Wv loop compact. The final K block always falls in the peeled tail.
                for wave in pl.range(6):
                    for idx in pl.unroll(3):
                        tick = wave * 3 + idx
                        if tick < 16:
                            write = tick % STAGES
                            if tick >= STAGES:
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, write, core_type=pl.KernelType.AIC)
                            k = tick * 256
                            a_in: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=STAGES)[write], pl.Mem.Mat] = pl.load(x, [row, group * 4096 + k], [ROWS, 256], valid_shape=[live, 256], target_memory=pl.Mem.Mat)
                            pl.tile.set_validshape(a_in, ROWS, 256)
                            b_in: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=STAGES)[write], pl.Mem.Mat] = pl.load(weight, [col, k], [256, 256], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                            pl.tile.set_validshape(b_in, 256, 256)
                            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, write, core_type=pl.KernelType.AIC)
                        if tick >= STAGES:
                            step = tick - STAGES
                            read = step % STAGES
                            ks = step * 8
                            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
                            a_read: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=STAGES)[read], pl.Mem.Mat] = pl.tile.create([ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                            b_read: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=STAGES)[read], pl.Mem.Mat] = pl.tile.create([256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                            bt = pl.tile.transpose_view(b_read)
                            bank = 0
                            if step * 2 + 0 >= 2:
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                            left: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef("wv_left0"), pl.Mem.Left] = pl.tile.extract(a_read, 0, 0 * 128, [ROWS, 128], target_memory=pl.Mem.Left)
                            right: pl.Tile[[128, 256], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[bank], pl.Mem.Right] = pl.tile.extract(bt, 0 * 128, 0, [128, 256], target_memory=pl.Mem.Right)
                            ls: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef("wv_ls0"), pl.Mem.LeftScale] = pl.tile.extract(sa_read, 0, step * 8 + 0 * 4, [ROWS, 4], target_memory=pl.Mem.LeftScale)
                            rs: pl.Tile[[4, 256], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[bank], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 0 * 4, 0, [4, 256], target_memory=pl.Mem.RightScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                            if step * 2 + 0 == 0:
                                if ROWS == 192:
                                    acc = pl.matmul_mx(left, ls, right, rs)
                                else:
                                    acc = pl.matmul_mx(left, ls, right, rs, acc_phase=pl.AccPhase.Partial)
                            else:
                                if ROWS == 192:
                                    acc = pl.matmul_mx_acc(acc, left, ls, right, rs)
                                else:
                                    acc = pl.matmul_mx_acc(acc, left, ls, right, rs, acc_phase=pl.AccPhase.Partial)
                            if step * 2 + 0 + 2 < 32:
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                            bank = 1
                            if step * 2 + 1 >= 2:
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                            left: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef("wv_left1"), pl.Mem.Left] = pl.tile.extract(a_read, 0, 1 * 128, [ROWS, 128], target_memory=pl.Mem.Left)
                            right: pl.Tile[[128, 256], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[bank], pl.Mem.Right] = pl.tile.extract(bt, 1 * 128, 0, [128, 256], target_memory=pl.Mem.Right)
                            ls: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef("wv_ls1"), pl.Mem.LeftScale] = pl.tile.extract(sa_read, 0, step * 8 + 1 * 4, [ROWS, 4], target_memory=pl.Mem.LeftScale)
                            rs: pl.Tile[[4, 256], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[bank], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 1 * 4, 0, [4, 256], target_memory=pl.Mem.RightScale)
                            if step + STAGES < 16:
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, read, core_type=pl.KernelType.AIC)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                            if step * 2 + 1 == 0:
                                if ROWS == 192:
                                    acc = pl.matmul_mx(left, ls, right, rs)
                                else:
                                    acc = pl.matmul_mx(left, ls, right, rs, acc_phase=pl.AccPhase.Partial)
                            else:
                                if ROWS == 192:
                                    acc = pl.matmul_mx_acc(acc, left, ls, right, rs)
                                else:
                                    acc = pl.matmul_mx_acc(acc, left, ls, right, rs, acc_phase=pl.AccPhase.Partial)
                            if step * 2 + 1 + 2 < 32:
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                            if step >= 16 - STAGES:
                                if row + ROWS >= active:
                                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 6, core_type=pl.KernelType.AIC)
                                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 6, core_type=pl.KernelType.AIC)
                                    start = (panel + read) % 32 * 256
                                    ob_start: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=STAGES)[read], pl.Mem.Mat] = pl.load(wo, [panel * 160, start], [160, 256], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                                    pl.tile.set_validshape(ob_start, 160, 256)
                for tick in pl.unroll(18, 16 + STAGES):
                    if tick < 16:
                        write = tick % STAGES
                        if tick >= STAGES:
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, write, core_type=pl.KernelType.AIC)
                        k = tick * 256
                        a_in: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=STAGES)[write], pl.Mem.Mat] = pl.load(x, [row, group * 4096 + k], [ROWS, 256], valid_shape=[live, 256], target_memory=pl.Mem.Mat)
                        pl.tile.set_validshape(a_in, ROWS, 256)
                        b_in: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=STAGES)[write], pl.Mem.Mat] = pl.load(weight, [col, k], [256, 256], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                        pl.tile.set_validshape(b_in, 256, 256)
                        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, write, core_type=pl.KernelType.AIC)
                    if tick >= STAGES:
                        step = tick - STAGES
                        read = step % STAGES
                        ks = step * 8
                        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
                        a_read: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=STAGES)[read], pl.Mem.Mat] = pl.tile.create([ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                        b_read: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=STAGES)[read], pl.Mem.Mat] = pl.tile.create([256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                        bt = pl.tile.transpose_view(b_read)
                        if step == 15:
                            acc0 = pl.tile.slice(acc, [ROWS, 128], [0, 0])
                            acc1 = pl.tile.slice(acc, [ROWS, 128], [0, 128])
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                            left0: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef("wv_left0"), pl.Mem.Left] = pl.tile.extract(a_read, 0, 0, [ROWS, 128], target_memory=pl.Mem.Left)
                            tail_right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(bt, 0, 0, [128, 128], target_memory=pl.Mem.Right)
                            ls0: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef("wv_ls0"), pl.Mem.LeftScale] = pl.tile.extract(sa_read, 0, step * 8 + 0, [ROWS, 4], target_memory=pl.Mem.LeftScale)
                            tail_rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 0, 0, [4, 128], target_memory=pl.Mem.RightScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            if ROWS == 192:
                                acc0 = pl.matmul_mx_acc(acc0, left0, ls0, tail_right, tail_rs)
                            else:
                                acc0 = pl.matmul_mx_acc(acc0, left0, ls0, tail_right, tail_rs, acc_phase=pl.AccPhase.Partial)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                            left1: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef("wv_left1"), pl.Mem.Left] = pl.tile.extract(a_read, 0, 128, [ROWS, 128], target_memory=pl.Mem.Left)
                            tail_right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(bt, 128, 0, [128, 128], target_memory=pl.Mem.Right)
                            ls1: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef("wv_ls1"), pl.Mem.LeftScale] = pl.tile.extract(sa_read, 0, step * 8 + 4, [ROWS, 4], target_memory=pl.Mem.LeftScale)
                            tail_rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 4, 0, [4, 128], target_memory=pl.Mem.RightScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            if ROWS == 192:
                                acc0 = pl.matmul_mx_acc(acc0, left1, ls1, tail_right, tail_rs)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
                                piece00 = pl.tile.slice(acc0, [ROWS // 2, 128], [0 * (ROWS // 2), 0])
                                dst00 = pl.tile.slice(mailbox, [ROWS // 2, 128], [0 * (ROWS // 2), 0])
                                pl.tpush_to_aiv(piece00, split=0, dst=dst00, aiv_subblockid=0)
                                pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                                piece01 = pl.tile.slice(acc0, [ROWS // 2, 128], [1 * (ROWS // 2), 0])
                                dst01 = pl.tile.slice(mailbox, [ROWS // 2, 128], [0 * (ROWS // 2), 0])
                                pl.tpush_to_aiv(piece01, split=0, dst=dst01, aiv_subblockid=1)
                                pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                            else:
                                acc0 = pl.matmul_mx_acc(acc0, left1, ls1, tail_right, tail_rs, acc_phase=pl.AccPhase.Final)
                                pl.tpush_to_aiv(acc0, split=0, dst=mailbox, aiv_subblockid=0, st_phase=pl.STPhase.Final)
                                pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                            tail_right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(bt, 0, 128, [128, 128], target_memory=pl.Mem.Right)
                            tail_rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 0, 128, [4, 128], target_memory=pl.Mem.RightScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            if ROWS == 192:
                                acc1 = pl.matmul_mx_acc(acc1, left0, ls0, tail_right, tail_rs)
                            else:
                                acc1 = pl.matmul_mx_acc(acc1, left0, ls0, tail_right, tail_rs, acc_phase=pl.AccPhase.Partial)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                            tail_right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(bt, 128, 128, [128, 128], target_memory=pl.Mem.Right)
                            tail_rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 4, 128, [4, 128], target_memory=pl.Mem.RightScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            if ROWS == 192:
                                acc1 = pl.matmul_mx_acc(acc1, left1, ls1, tail_right, tail_rs)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 1, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 1, core_type=pl.KernelType.AIC)
                                piece10 = pl.tile.slice(acc1, [ROWS // 2, 128], [0 * (ROWS // 2), 0])
                                dst10 = pl.tile.slice(mailbox, [ROWS // 2, 128], [1 * (ROWS // 2), 0])
                                pl.tpush_to_aiv(piece10, split=0, dst=dst10, aiv_subblockid=0)
                                pl.system.set_intra_block(3, pipe=pl.PipeType.FIX)
                                piece11 = pl.tile.slice(acc1, [ROWS // 2, 128], [1 * (ROWS // 2), 0])
                                dst11 = pl.tile.slice(mailbox, [ROWS // 2, 128], [1 * (ROWS // 2), 0])
                                pl.tpush_to_aiv(piece11, split=0, dst=dst11, aiv_subblockid=1)
                                pl.system.set_intra_block(19, pipe=pl.PipeType.FIX)
                            else:
                                acc1 = pl.matmul_mx_acc(acc1, left1, ls1, tail_right, tail_rs, acc_phase=pl.AccPhase.Final)
                                pl.tpush_to_aiv(acc1, split=0, dst=mailbox, aiv_subblockid=1, st_phase=pl.STPhase.Final)
                                pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                        else:
                            bank = 0
                            if step * 2 + 0 >= 2:
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                            left: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef("wv_left0"), pl.Mem.Left] = pl.tile.extract(a_read, 0, 0 * 128, [ROWS, 128], target_memory=pl.Mem.Left)
                            right: pl.Tile[[128, 256], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[bank], pl.Mem.Right] = pl.tile.extract(bt, 0 * 128, 0, [128, 256], target_memory=pl.Mem.Right)
                            ls: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef("wv_ls0"), pl.Mem.LeftScale] = pl.tile.extract(sa_read, 0, step * 8 + 0 * 4, [ROWS, 4], target_memory=pl.Mem.LeftScale)
                            rs: pl.Tile[[4, 256], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[bank], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 0 * 4, 0, [4, 256], target_memory=pl.Mem.RightScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                            if step * 2 + 0 == 0:
                                if ROWS == 192:
                                    acc = pl.matmul_mx(left, ls, right, rs)
                                else:
                                    acc = pl.matmul_mx(left, ls, right, rs, acc_phase=pl.AccPhase.Partial)
                            else:
                                if ROWS == 192:
                                    acc = pl.matmul_mx_acc(acc, left, ls, right, rs)
                                else:
                                    acc = pl.matmul_mx_acc(acc, left, ls, right, rs, acc_phase=pl.AccPhase.Partial)
                            if step * 2 + 0 + 2 < 32:
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                            bank = 1
                            if step * 2 + 1 >= 2:
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                            left: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef("wv_left1"), pl.Mem.Left] = pl.tile.extract(a_read, 0, 1 * 128, [ROWS, 128], target_memory=pl.Mem.Left)
                            right: pl.Tile[[128, 256], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[bank], pl.Mem.Right] = pl.tile.extract(bt, 1 * 128, 0, [128, 256], target_memory=pl.Mem.Right)
                            ls: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef("wv_ls1"), pl.Mem.LeftScale] = pl.tile.extract(sa_read, 0, step * 8 + 1 * 4, [ROWS, 4], target_memory=pl.Mem.LeftScale)
                            rs: pl.Tile[[4, 256], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[bank], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 1 * 4, 0, [4, 256], target_memory=pl.Mem.RightScale)
                            if step + STAGES < 16:
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, read, core_type=pl.KernelType.AIC)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                            if step * 2 + 1 == 0:
                                if ROWS == 192:
                                    acc = pl.matmul_mx(left, ls, right, rs)
                                else:
                                    acc = pl.matmul_mx(left, ls, right, rs, acc_phase=pl.AccPhase.Partial)
                            else:
                                if ROWS == 192:
                                    acc = pl.matmul_mx_acc(acc, left, ls, right, rs)
                                else:
                                    acc = pl.matmul_mx_acc(acc, left, ls, right, rs, acc_phase=pl.AccPhase.Partial)
                            if step * 2 + 1 + 2 < 32:
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                        if step >= 16 - STAGES:
                            if row + ROWS >= active:
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 6, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 6, core_type=pl.KernelType.AIC)
                                start = (panel + read) % 32 * 256
                                ob_start: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=STAGES)[read], pl.Mem.Mat] = pl.load(wo, [panel * 160, start], [160, 256], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                                pl.tile.set_validshape(ob_start, 160, 256)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 5, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 5, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 5, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 5, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 5, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 5, core_type=pl.KernelType.AIC)

    if fused or not run_wv:
        for panelid in pl.unroll(1):
            panel = worker
            col = panel * 160
            # Alias the loaded int16 ob_pairs as a logical E8M0 scale tile in the same L1 slot.
            ob_pairs: pl.Tile[[128, 160], pl.INT16, pl.MemRef("weight_pairs"), pl.Mem.Mat] = pl.load(
                wos, [0, col], [128, 160], target_memory=pl.Mem.Mat
            )
            pl.tile.set_validshape(ob_pairs, 128, 160)
            if fused:
                pl.system.wait_intra_block(8, pipe=pl.PipeType.MTE2)
                pl.system.wait_intra_block(24, pipe=pl.PipeType.MTE2)
            ob_sb: pl.Tile[[256, 160], pl.FP8E8M0, pl.MemRef("weight_pairs"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([256, 160], pl.FP8E8M0, target_memory=pl.Mem.Mat)
            for rowid in pl.unroll(1):
                row = 0
                band = pl.tensor.view(ms, [OB_ROWS // 16, 4096], offsets=[row // 16, 0])
                obs = pl.tensor.view(band, [OB_ROWS, 256], layout=pl.MX_A_ZZ)
                live = OB_ROWS
                # The local quantized panel is ready before the other clusters rendezvous.
                early_a: pl.Tile[[OB_ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=STAGES)[0], pl.Mem.Mat] = pl.load(mid, [row, panel * 256], [OB_ROWS, 256], target_memory=pl.Mem.Mat)
                pl.tile.set_validshape(early_a, OB_ROWS, 256)
                # The local K block can start before other clusters publish their output.
                local_scale: pl.Tile[[OB_ROWS, 32], pl.FP8E8M0, pl.MemRef("first_scales", slots=STAGES)[0], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.load(obs, [0, panel * 8], [OB_ROWS, 32], valid_shape=[OB_ROWS, 8], target_memory=pl.Mem.Mat)
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_intra_block(10, pipe=pl.PipeType.MTE2)
                pl.system.wait_intra_block(26, pipe=pl.PipeType.MTE2)
                local_b: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=STAGES)[0], pl.Mem.Mat] = pl.tile.create([160, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                local_bt = pl.tile.transpose_view(local_b)
                first_ob_right0: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(local_bt, 0 * 128, 0, [128, 160], target_memory=pl.Mem.Right)
                first_ob_rs0: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(ob_sb, panel * 8 + 0 * 4, 0, [4, 160], target_memory=pl.Mem.RightScale)
                first_ob_left0: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef("wv_left0"), pl.Mem.Left] = pl.tile.extract(early_a, 0, 0 * 128, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                first_ob_ls0: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef("wv_ls0"), pl.Mem.LeftScale] = pl.tile.extract(local_scale, 0, 0 + 0 * 4, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                ob_acc = pl.matmul_mx(first_ob_left0, first_ob_ls0, first_ob_right0, first_ob_rs0, acc_phase=pl.AccPhase.Partial)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                first_ob_right1: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(local_bt, 1 * 128, 0, [128, 160], target_memory=pl.Mem.Right)
                first_ob_rs1: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(ob_sb, panel * 8 + 1 * 4, 0, [4, 160], target_memory=pl.Mem.RightScale)
                first_ob_left1: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef("wv_left1"), pl.Mem.Left] = pl.tile.extract(early_a, 0, 1 * 128, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                first_ob_ls1: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef("wv_ls1"), pl.Mem.LeftScale] = pl.tile.extract(local_scale, 0, 0 + 1 * 4, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                ob_acc = pl.matmul_mx_acc(ob_acc, first_ob_left1, first_ob_ls1, first_ob_right1, first_ob_rs1, acc_phase=pl.AccPhase.Partial)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                # Each K panel owns eight scale bytes per row. Reuse its L1 slot only
                # after both L0 loads have consumed the previous panel.
                for step in pl.unroll(1, 31):
                    if step >= STAGES:
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, step % STAGES, core_type=pl.KernelType.AIC)
                    panel_a: pl.Tile[[OB_ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=STAGES)[step % STAGES], pl.Mem.Mat] = pl.load(mid, [row, (panel + step) % 32 * 256], [OB_ROWS, 256], target_memory=pl.Mem.Mat)
                    pl.tile.set_validshape(panel_a, OB_ROWS, 256)
                    panel_sf: pl.Tile[[OB_ROWS, 32], pl.FP8E8M0, pl.MemRef("first_scales", slots=STAGES)[step % STAGES], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.load(obs, [0, (panel + step) % 32 * 8], [OB_ROWS, 32], valid_shape=[OB_ROWS, 8], target_memory=pl.Mem.Mat)
                    if step >= STAGES:
                        prime_b: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=STAGES)[step % STAGES], pl.Mem.Mat] = pl.load(wo, [col, (panel + step) % 32 * 256], [160, 256], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                        pl.tile.set_validshape(prime_b, 160, 256)
                    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, step % STAGES, core_type=pl.KernelType.AIC)
                    read = step % STAGES
                    if fused:
                        ks = (panel * 8 + step * 8) % 256
                    else:
                        ks = step * 8
                    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
                    prime_a_read: pl.Tile[[OB_ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=STAGES)[read], pl.Mem.Mat] = pl.tile.create([OB_ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                    prime_b_read: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=STAGES)[read], pl.Mem.Mat] = pl.tile.create([160, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                    prime_bt = pl.tile.transpose_view(prime_b_read)
                    bank = 0
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                    prime_right: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[bank], pl.Mem.Right] = pl.tile.extract(prime_bt, 0 * 128, 0, [128, 160], target_memory=pl.Mem.Right)
                    prime_rs: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[bank], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 0 * 4, 0, [4, 160], target_memory=pl.Mem.RightScale)
                    prime_left: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef("wv_left0"), pl.Mem.Left] = pl.tile.extract(prime_a_read, 0, 0 * 128, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                    prime_ls: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef("wv_ls0"), pl.Mem.LeftScale] = pl.tile.extract(panel_sf, 0, 0 + 0 * 4, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                    ob_acc = pl.matmul_mx_acc(ob_acc, prime_left, prime_ls, prime_right, prime_rs, acc_phase=pl.AccPhase.Partial)
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                    bank = 1
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                    prime_right: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[bank], pl.Mem.Right] = pl.tile.extract(prime_bt, 1 * 128, 0, [128, 160], target_memory=pl.Mem.Right)
                    prime_rs: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[bank], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 1 * 4, 0, [4, 160], target_memory=pl.Mem.RightScale)
                    prime_left: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef("wv_left1"), pl.Mem.Left] = pl.tile.extract(prime_a_read, 0, 1 * 128, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                    prime_ls: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef("wv_ls1"), pl.Mem.LeftScale] = pl.tile.extract(panel_sf, 0, 0 + 1 * 4, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                    if step + STAGES < 32:
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, read, core_type=pl.KernelType.AIC)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                    ob_acc = pl.matmul_mx_acc(ob_acc, prime_left, prime_ls, prime_right, prime_rs, acc_phase=pl.AccPhase.Partial)
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                step = 31
                read = step % STAGES
                if fused:
                    ks = (panel * 8 + step * 8) % 256
                else:
                    ks = step * 8
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, read, core_type=pl.KernelType.AIC)
                ob_sa_read: pl.Tile[[OB_ROWS, 32], pl.FP8E8M0, pl.MemRef("first_scales", slots=STAGES)[read], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.load(obs, [0, (panel + step) % 32 * 8], [OB_ROWS, 32], valid_shape=[OB_ROWS, 8], target_memory=pl.Mem.Mat)
                last_a: pl.Tile[[OB_ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=STAGES)[read], pl.Mem.Mat] = pl.load(mid, [row, (panel + step) % 32 * 256], [OB_ROWS, 256], target_memory=pl.Mem.Mat)
                pl.tile.set_validshape(last_a, OB_ROWS, 256)
                last_b: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=STAGES)[read], pl.Mem.Mat] = pl.load(wo, [col, (panel + step) % 32 * 256], [160, 256], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                pl.tile.set_validshape(last_b, 160, 256)
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
                ob_a_read: pl.Tile[[OB_ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=STAGES)[read], pl.Mem.Mat] = pl.tile.create([OB_ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                ob_b_read: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=STAGES)[read], pl.Mem.Mat] = pl.tile.create([160, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                ob_bt = pl.tile.transpose_view(ob_b_read)
                frag0 = pl.tile.slice(ob_acc, [OB_ROWS, 96], [0, 0])
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                ob_right0: pl.Tile[[128, 96], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(ob_bt, 0 * 128, 0, [128, 96], target_memory=pl.Mem.Right)
                ob_rs0: pl.Tile[[4, 96], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 0 * 4, 0, [4, 96], target_memory=pl.Mem.RightScale)
                ob_left0: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef("wv_left0"), pl.Mem.Left] = pl.tile.extract(ob_a_read, 0, 0 * 128, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                ob_ls0: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef("wv_ls0"), pl.Mem.LeftScale] = pl.tile.extract(ob_sa_read, 0, 0 + 0 * 4, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                frag0 = pl.matmul_mx_acc(frag0, ob_left0, ob_ls0, ob_right0, ob_rs0, acc_phase=pl.AccPhase.Partial)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                ob_right1: pl.Tile[[128, 96], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(ob_bt, 1 * 128, 0, [128, 96], target_memory=pl.Mem.Right)
                ob_rs1: pl.Tile[[4, 96], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 1 * 4, 0, [4, 96], target_memory=pl.Mem.RightScale)
                ob_left1: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef("wv_left1"), pl.Mem.Left] = pl.tile.extract(ob_a_read, 0, 1 * 128, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                ob_ls1: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef("wv_ls1"), pl.Mem.LeftScale] = pl.tile.extract(ob_sa_read, 0, 0 + 1 * 4, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                frag0 = pl.matmul_mx_acc(frag0, ob_left1, ob_ls1, ob_right1, ob_rs1, acc_phase=pl.AccPhase.Final)
                y = pl.store(frag0, [row, col + 0], y, st_phase=pl.STPhase.Final)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                frag1 = pl.tile.slice(ob_acc, [OB_ROWS, 64], [0, 96])
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                ob_right0: pl.Tile[[128, 64], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(ob_bt, 0 * 128, 96, [128, 64], target_memory=pl.Mem.Right)
                ob_rs0: pl.Tile[[4, 64], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 0 * 4, 96, [4, 64], target_memory=pl.Mem.RightScale)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                frag1 = pl.matmul_mx_acc(frag1, ob_left0, ob_ls0, ob_right0, ob_rs0, acc_phase=pl.AccPhase.Partial)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                ob_right1: pl.Tile[[128, 64], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(ob_bt, 1 * 128, 96, [128, 64], target_memory=pl.Mem.Right)
                ob_rs1: pl.Tile[[4, 64], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 1 * 4, 96, [4, 64], target_memory=pl.Mem.RightScale)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                frag1 = pl.matmul_mx_acc(frag1, ob_left1, ob_ls1, ob_right1, ob_rs1, acc_phase=pl.AccPhase.Final)
                y = pl.store(frag1, [row, col + 96], y, st_phase=pl.STPhase.Final)
        # The two vector lanes retire only after their cube has published O-B.
        pl.system.set_intra_block(12, pipe=pl.PipeType.FIX)
        pl.system.set_intra_block(28, pipe=pl.PipeType.FIX)
        # Drain PIPE_FIX stores to GM before AIC kernel exit.
        pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.S, 0, core_type=pl.KernelType.AIC)
        pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.S, 0, core_type=pl.KernelType.AIC)
    return mid, ms, y


@pl.jit.incore(level=pl.Level.AIV)
def o_proj_fused_small_vector(
    mid: pl.InOut[pl.Tensor],
    ms: pl.InOut[pl.Tensor],
    active: pl.Scalar[pl.INDEX],
    fused: pl.constexpr,
    ROWS: pl.constexpr,
):
    pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
    worker = pl.tile.get_block_idx()
    lane = pl.tile.get_subblock_idx()
    # FIX addresses peer UB directly. Keep every vector buffer inside
    # one allocation so the mailbox starts at the same base on both cores.
    # Split M across both lanes for each N half only in the 192-row kernel.
    if ROWS == 192:
        pool_half = pl.tile.create([1, ROWS * 198], pl.BF16, target_memory=pl.Mem.Vec)
        raw_q_half = pl.tile.slice(pool_half, [1, ROWS * 32], [0, ROWS * 128])
        raw_s_half = pl.tile.slice(pool_half, [1, ROWS], [0, ROWS * 192])
        raw_c_half = pl.tile.slice(pool_half, [1, ROWS * 2], [0, ROWS * 194])
        quant_half = pl.tile.reinterpret_view(raw_q_half, pl.INT8, shape=[ROWS * 64])
        pairs_half = pl.tile.reinterpret_view(raw_s_half, pl.UINT16, shape=[ROWS])
        codes_tmp_half = pl.tile.reinterpret_view(raw_c_half, pl.UINT16, shape=[ROWS * 2])
        for panelid in pl.unroll(1):
            panel = worker
            for part in pl.unroll(2):
                row = lane * (ROWS // 2)
                live = ROWS // 2
                mailbox_half = pl.tile.reshape(pl.tile.slice(pool_half, [1, ROWS * 64], [0, part * ROWS * 64]), [ROWS // 2, 128])
                pl.system.wait_intra_block(pl.cast(1 + part * 2, pl.INT32), pipe=pl.PipeType.V)
                pl.tile.mark_remote_written(mailbox_half)
                q_half, codes_half = _quant_panel(ROWS // 2, mailbox_half, live, quant_half, pairs_half, codes_tmp_half, False, True, 4)
                pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
                pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
                mid = pl.store(q_half, [row, panel * 256 + part * 128], mid)
                ms = pl.store(codes_half, [row // 16, panel * 128 + part * 64], ms)
                pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
                pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
    else:
        pool = pl.tile.create([1, ROWS * 198], pl.BF16, target_memory=pl.Mem.Vec)
        mailbox = pl.tile.reshape(pl.tile.slice(pool, [1, ROWS * 128], [0, 0]), [ROWS, 128])
        raw_q = pl.tile.slice(pool, [1, ROWS * 64], [0, ROWS * 128])
        raw_s = pl.tile.slice(pool, [1, ROWS * 2], [0, ROWS * 192])
        raw_c = pl.tile.slice(pool, [1, ROWS * 4], [0, ROWS * 194])
        quant = pl.tile.reinterpret_view(raw_q, pl.INT8, shape=[ROWS * 128])
        pairs = pl.tile.reinterpret_view(raw_s, pl.UINT16, shape=[ROWS * 2])
        codes_tmp = pl.tile.reinterpret_view(raw_c, pl.UINT16, shape=[ROWS * 4])
        for panelid in pl.unroll(1):
            panel = worker
            for rowid in pl.unroll(1):
                row = 0
                live = ROWS
                pl.system.wait_intra_block(1, pipe=pl.PipeType.V)
                pl.tile.mark_remote_written(mailbox)
                q, codes = _quant_panel(ROWS, mailbox, live, quant, pairs, codes_tmp, False, True, 4)
                pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
                pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
                mid = pl.store(q, [row, panel * 256 + lane * 128], mid)
                ms = pl.store(codes, [row // 16, panel * 128 + lane * 64], ms)
                pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
                pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
    if fused:
        pl.system.set_intra_block(8, pipe=pl.PipeType.MTE3)
        pl.system.syncall(core_type=pl.KernelType.AIV)
        pl.system.set_intra_block(10, pipe=pl.PipeType.MTE3)
    if fused:
        pl.system.wait_intra_block(12, pipe=pl.PipeType.V)
    return mid, ms


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def o_proj_fused_small_group(
    x: pl.Tensor,
    xs: pl.Tensor,
    wv: pl.Tensor,
    wvs: pl.Tensor,
    wo: pl.Tensor,
    wos: pl.Tensor,
    mid: pl.InOut[pl.Tensor],
    ms: pl.InOut[pl.Tensor],
    active: pl.Scalar[pl.INDEX],
    y: pl.Out[pl.Tensor],
    fused: pl.constexpr,
    run_wv: pl.constexpr,
    ROWS: pl.constexpr,
    OB_ROWS: pl.constexpr,
    STAGES: pl.constexpr,
):
    mid, ms, y = o_proj_fused_small_cube(
        x, xs,
        wv, wvs, wo, wos,
        mid, ms,
        active,
        y,
        fused, run_wv, ROWS, OB_ROWS, STAGES,
    )
    mid, ms = o_proj_fused_small_vector(mid, ms, active, fused, ROWS)
    return mid, ms, y


@pl.jit.inline(auto_scope=False)
def _small_pipeline(
    x: pl.Tensor,
    xs: pl.Tensor,
    wv: pl.Tensor,
    wvs: pl.Tensor,
    mid: pl.Tensor,
    ms: pl.Tensor,
    active: pl.Scalar[pl.INDEX],
    wo: pl.Tensor,
    wos: pl.Tensor,
    y: pl.Tensor,
    fused: pl.constexpr,
    run_wv: pl.constexpr,
    deps: pl.Array[1, pl.TASK_ID],
    dep_count: pl.constexpr,
    ROWS: pl.constexpr,
    OB_ROWS: pl.constexpr,
    STAGES: pl.constexpr,
):
    """Requantize grouped Wv panels and optionally consume them in the same mixed launch."""
    with pl.spmd(pl.system.available_cluster_count(), sync_start=fused, name_hint="o_proj_fused_small",
                 deps=[deps[i] for i in range(dep_count)]) as ready:
        if run_wv:
            mid, ms, y = o_proj_fused_small_group(
                x, xs,
                wv, wvs, wo, wos,
                mid, ms,
                active,
                y,
                fused, run_wv, ROWS, OB_ROWS, STAGES,
            )
        else:
            mid, ms, y = o_proj_fused_small_cube(
                x, xs,
                wv, wvs, wo, wos,
                mid, ms,
                active,
                y,
                fused, run_wv, ROWS, OB_ROWS, STAGES,
            )
    return ready


@pl.jit.incore(level=pl.Level.AIC)
def o_proj_fused_m256_cube(
    x: pl.Tensor,
    xs: pl.Tensor,
    wv: pl.Tensor,
    wvs: pl.Tensor,
    wo: pl.Tensor,
    wos: pl.Tensor,
    mid: pl.InOut[pl.Tensor],
    ms: pl.InOut[pl.Tensor],
    active: pl.Scalar[pl.INDEX],
    y: pl.Out[pl.Tensor],
    fused: pl.constexpr,
    run_wv: pl.constexpr,
    ROWS: pl.constexpr,
    OB_ROWS: pl.constexpr,
):
    """Issue grouped Wv and O-B. FIX writes BF16 directly to the two vector lanes."""
    worker = pl.tile.get_block_idx()
    pl.system.set_intra_block(0, pipe=pl.PipeType.MTE1)
    pl.system.set_intra_block(16, pipe=pl.PipeType.MTE1)
    if run_wv:
        weight = pl.tensor.view(wv, [LOCAL_O_WIDTH, 4096])
        scales = pl.tensor.view(wvs, [512, 1024])
        peer_pool: pl.Tile[[ROWS + 0, 128], pl.BF16, pl.MemRef("projection_ub"), pl.Mem.Vec] = pl.tile.create(
            [ROWS + 0, 128], pl.BF16, target_memory=pl.Mem.Vec
        )
        mailbox = pl.tile.slice(peer_pool, [ROWS, 128], [0, 0])
        for panelid in pl.unroll(1):
            panel = worker
            group = panel // 4
            col = panel * 256
            # Every MX scale pair of this panel stays in L1 for the whole K loop: the
            # ND int16 pairs land in the byte order the scale extracts read (MX-A / MX-B).
            xp: pl.Tile[[64, 256], pl.INT16, pl.MemRef("x_pairs"), pl.Mem.Mat] = pl.load(xs, [group * 64, 0], [64, 256], target_memory=pl.Mem.Mat)
            pl.tile.set_validshape(xp, 64, 256)
            wp: pl.Tile[[64, 256], pl.INT16, pl.MemRef("w_pairs"), pl.Mem.Mat] = pl.load(scales, [group * 64, panel % 4 * 256], [64, 256], target_memory=pl.Mem.Mat)
            pl.tile.set_validshape(wp, 64, 256)
            for rowid in pl.unroll(1):
                row = 0
                live = ROWS
                # One device-side loop, software pipelined three ticks deep: the loads of tick
                # `tick` are issued at its top, tick `tick - 3` is consumed at its bottom.
                acc = pl.create_tile([ROWS, 256], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                for tick in pl.range(19):
                    if tick < 16:
                        write = tick % 3
                        if tick >= 3:
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, write, core_type=pl.KernelType.AIC)
                        ra0: pl.Tile[[256,256],pl.FP8E4M3FN,pl.MemRef("l1a", slots=6)[write],pl.Mem.Mat] = pl.load(x,[0,group*4096+tick*256],[256,256],target_memory=pl.Mem.Mat)
                        if tick > 0:
                            rb_in: pl.Tile[[256,256],pl.FP8E4M3FN,pl.MemRef("l1a", slots=6)[3 + write],pl.Mem.Mat] = pl.load(weight,[col,tick*256],[256,256],target_memory=pl.Mem.Mat,cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                            pl.tile.set_validshape(rb_in,256,256)
                        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, write, core_type=pl.KernelType.AIC)
                    if tick >= 3:
                        step = tick - 3
                        read = step % 3
                        ks = step * 8
                        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
                        ra_read: pl.Tile[[256,256],pl.FP8E4M3FN,pl.MemRef("l1a", slots=6)[read],pl.Mem.Mat] = pl.tile.create([256,256],pl.FP8E4M3FN,target_memory=pl.Mem.Mat)
                        rb: pl.Tile[[256,256],pl.FP8E4M3FN,pl.MemRef("l1a", slots=6)[3 + read],pl.Mem.Mat] = pl.tile.create([256,256],pl.FP8E4M3FN,target_memory=pl.Mem.Mat)
                        bt0 = pl.tile.transpose_view(rb)
                        sa_read: pl.Tile[[ROWS, 128], pl.FP8E8M0, pl.MemRef("x_pairs"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([ROWS, 128], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                        sb: pl.Tile[[128, 256], pl.FP8E8M0, pl.MemRef("w_pairs"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([128, 256], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                        if step > 0:
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                        left0: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef('wv_left0'), pl.Mem.Left] = pl.tile.extract(ra_read, 0, 0, [ROWS, 128], target_memory=pl.Mem.Left)
                        ls0: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef('wv_ls0'), pl.Mem.LeftScale] = pl.tile.extract(sa_read, 0, ks, [ROWS, 4], target_memory=pl.Mem.LeftScale)
                        if step == 0:
                            # the first weight tile was staged into L1 by the vector lanes
                            pl.system.wait_intra_block(0, pipe=pl.PipeType.MTE1)
                            pl.system.wait_intra_block(16, pipe=pl.PipeType.MTE1)
                        tail_right: pl.Tile[[128, 256], pl.FP8E4M3FN, pl.MemRef('proj_right', slots=2)[0], pl.Mem.Right] = pl.tile.extract(bt0, 0, 0, [128, 256], target_memory=pl.Mem.Right)
                        tail_rs: pl.Tile[[4, 256], pl.FP8E8M0, pl.MemRef('proj_rs', slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(sb, ks, 0, [4, 256], target_memory=pl.Mem.RightScale)
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                        if step > 0:
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                        left1: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef('wv_left1'), pl.Mem.Left] = pl.tile.extract(ra_read, 0, 128, [ROWS, 128], target_memory=pl.Mem.Left)
                        if step == 0:
                            pl.system.wait_intra_block(1, pipe=pl.PipeType.MTE1)
                            pl.system.wait_intra_block(17, pipe=pl.PipeType.MTE1)
                        tail_right1: pl.Tile[[128, 256], pl.FP8E4M3FN, pl.MemRef('proj_right', slots=2)[1], pl.Mem.Right] = pl.tile.extract(bt0, 128, 0, [128, 256], target_memory=pl.Mem.Right)
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                        if step == 0:
                            acc = pl.matmul_mx(left0, ls0, tail_right, tail_rs)
                        else:
                            acc = pl.matmul_mx_acc(acc, left0, ls0, tail_right, tail_rs)
                        if step < 15:
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                        ls1: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef('wv_ls1'), pl.Mem.LeftScale] = pl.tile.extract(sa_read, 0, ks + 4, [ROWS, 4], target_memory=pl.Mem.LeftScale)
                        tail_rs1: pl.Tile[[4, 256], pl.FP8E8M0, pl.MemRef('proj_rs', slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 4, 0, [4, 256], target_memory=pl.Mem.RightScale)
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                        if step < 13:
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, read, core_type=pl.KernelType.AIC)
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                        acc = pl.matmul_mx_acc(acc, left1, ls1, tail_right1, tail_rs1)
                        if step < 15:
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                        if step == 15:
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
                            mail0 = pl.tile.slice(mailbox, [128, 128], [0, 0])
                            top0 = pl.tile.slice(acc, [128, 128], [0, 0])
                            pl.tpush_to_aiv(top0, split=0, dst=mail0, aiv_subblockid=0)
                            pl.system.set_intra_block(6, pipe=pl.PipeType.FIX)
                            bottom0 = pl.tile.slice(acc, [128, 128], [128, 0])
                            pl.tpush_to_aiv(bottom0, split=0, dst=mail0, aiv_subblockid=1)
                            pl.system.set_intra_block(22, pipe=pl.PipeType.FIX)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 1, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 1, core_type=pl.KernelType.AIC)
                            mail1 = pl.tile.slice(mailbox, [128, 128], [128, 0])
                            top1 = pl.tile.slice(acc, [128, 128], [0, 128])
                            pl.tpush_to_aiv(top1, split=0, dst=mail1, aiv_subblockid=0)
                            pl.system.set_intra_block(7, pipe=pl.PipeType.FIX)
                            bottom1 = pl.tile.slice(acc, [128, 128], [128, 128])
                            pl.tpush_to_aiv(bottom1, split=0, dst=mail1, aiv_subblockid=1)
                            pl.system.set_intra_block(23, pipe=pl.PipeType.FIX)
                # O-B weight scales for the whole O-B loop; the vector lanes start their O-B
                # staging on #8 / #24, the O-B head waits for the load.
                pl.system.set_intra_block(8, pipe=pl.PipeType.MTE2)
                pl.system.set_intra_block(24, pipe=pl.PipeType.MTE2)
                ob_pairs: pl.Tile[[128, 160], pl.INT16, pl.MemRef("ob_scales"), pl.Mem.Mat] = pl.load(wos, [0, worker * 160], [128, 160], target_memory=pl.Mem.Mat)
                pl.tile.set_validshape(ob_pairs, 128, 160)
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 6, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 5, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 5, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 5, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 5, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 5, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 5, core_type=pl.KernelType.AIC)

    for slot in pl.unroll(3):
        pl.system.set_intra_block(pl.cast(2 + slot, pl.INT32), pipe=pl.PipeType.MTE1)
        pl.system.set_intra_block(pl.cast(18 + slot, pl.INT32), pipe=pl.PipeType.MTE1)
    if fused or not run_wv:
        for panelid in pl.unroll(1):
            panel = worker
            col = panel * 160
            # Alias the loaded int16 ob_pairs as a logical E8M0 scale tile in the same L1 slot.
            ob_sb: pl.Tile[[256, 160], pl.FP8E8M0, pl.MemRef("ob_scales"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([256, 160], pl.FP8E8M0, target_memory=pl.Mem.Mat)
            for rowid in pl.unroll(1):
                row = 0
                band = pl.tensor.view(ms, [OB_ROWS // 16, 4096], offsets=[row // 16, 0])
                mid_live = pl.tensor.view(mid, [256, 8192], offsets=[0, 0])
                mid_bits = mid_live
                mid_nz = pl.tensor.view(mid_bits, [524288, 4], layout=pl.MX_A_ZZ)
                flat_sf = pl.tensor.view(band, [16384, 4], layout=pl.MX_A_ZZ)
                live = OB_ROWS
                ob_acc = pl.create_tile([OB_ROWS, 160], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 6, core_type=pl.KernelType.AIC)
                pl.system.wait_intra_block(pl.cast(2 + 0, pl.INT32), pipe=pl.PipeType.MTE1)
                pl.system.wait_intra_block(pl.cast(18 + 0, pl.INT32), pipe=pl.PipeType.MTE1)
                ob_b_read0: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("l1a", slots=6)[3], pl.Mem.Mat] = pl.tile.create([160, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                ob_bt0 = pl.tile.transpose_view(ob_b_read0)
                ks = (panel * 8 + 0) % 256
                ob_src0: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("l1a", slots=6)[0], pl.Mem.Mat] = pl.tile.create([256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                src_scale0: pl.Tile[[512, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[0], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([512, 4], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                pl.system.wait_intra_block(13, pipe=pl.PipeType.MTE1)
                pl.system.wait_intra_block(29, pipe=pl.PipeType.MTE1)
                ob_left: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef('wv_left0'), pl.Mem.Left] = pl.tile.extract(ob_src0, 0, 0, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                ob_ls: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef('wv_ls0'), pl.Mem.LeftScale] = pl.tile.extract(src_scale0, 0, 0, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                ob_right: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef('proj_right', slots=2)[0], pl.Mem.Right] = pl.tile.extract(ob_bt0, 0, 0, [128, 160], target_memory=pl.Mem.Right)
                ob_rs: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef('proj_rs', slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 0, 0, [4, 160], target_memory=pl.Mem.RightScale)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                ob_acc = pl.matmul_mx(ob_left, ob_ls, ob_right, ob_rs)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_intra_block(10, pipe=pl.PipeType.MTE2)
                pl.system.wait_intra_block(26, pipe=pl.PipeType.MTE2)
                pl.system.sync_set(0, pipe=pl.PipeType.MTE2, ffts_mode=0, core_type=pl.KernelType.AIC)
                pl.system.sync_wait(0, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
                oa1_0: pl.Tile[[8192, 4], pl.FP8E8M0, pl.MemRef("l1a", slots=6)[1], pl.Mem.Mat] = pl.load(mid_nz, [((panel + 1) % 32 * 2 + 0) * 8192, 0], [8192, 4], target_memory=pl.Mem.Mat)
                scale1_0: pl.Tile[[256, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[1], pl.Mem.Mat] = pl.load(flat_sf, [((panel + 1) % 32 * 2 + 0) * 256, 0], [256, 4], target_memory=pl.Mem.Mat)
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 4, core_type=pl.KernelType.AIC)
                pl.system.wait_intra_block(14, pipe=pl.PipeType.MTE1)
                pl.system.wait_intra_block(30, pipe=pl.PipeType.MTE1)
                ob_src01: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("l1a", slots=6)[0], pl.Mem.Mat] = pl.tile.create([256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                src_scale01: pl.Tile[[512, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[0], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([512, 4], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                ob_left1: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef('wv_left1'), pl.Mem.Left] = pl.tile.extract(ob_src01, 0, 128, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                ob_ls1: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef('wv_ls1'), pl.Mem.LeftScale] = pl.tile.extract(src_scale01, 256, 0, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                ob_right1: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef('proj_right', slots=2)[1], pl.Mem.Right] = pl.tile.extract(ob_bt0, 128, 0, [128, 160], target_memory=pl.Mem.Right)
                ob_rs1: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef('proj_rs', slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 4, 0, [4, 160], target_memory=pl.Mem.RightScale)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                pl.system.set_intra_block(pl.cast(2 + 0, pl.INT32), pipe=pl.PipeType.MTE1)
                pl.system.set_intra_block(pl.cast(18 + 0, pl.INT32), pipe=pl.PipeType.MTE1)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                ob_acc = pl.matmul_mx_acc(ob_acc, ob_left1, ob_ls1, ob_right1, ob_rs1)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                pl.system.wait_intra_block(pl.cast(2 + 1, pl.INT32), pipe=pl.PipeType.MTE1)
                pl.system.wait_intra_block(pl.cast(18 + 1, pl.INT32), pipe=pl.PipeType.MTE1)
                ob_b_read1: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("l1a", slots=6)[4], pl.Mem.Mat] = pl.tile.create([160, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                ob_bt1 = pl.tile.transpose_view(ob_b_read1)
                ks = (panel * 8 + 8) % 256
                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 4, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                ob_src1: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("l1a", slots=6)[1], pl.Mem.Mat] = pl.tile.create([256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                src_scale1: pl.Tile[[256, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[1], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([256, 4], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                ob_left: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef('wv_left0'), pl.Mem.Left] = pl.tile.extract(ob_src1, 0, 0, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                ob_ls: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef('wv_ls0'), pl.Mem.LeftScale] = pl.tile.extract(src_scale1, 0, 0, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                ob_right: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef('proj_right', slots=2)[0], pl.Mem.Right] = pl.tile.extract(ob_bt1, 0, 0, [128, 160], target_memory=pl.Mem.Right)
                ob_rs: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef('proj_rs', slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 0, 0, [4, 160], target_memory=pl.Mem.RightScale)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                ob_acc = pl.matmul_mx_acc(ob_acc, ob_left, ob_ls, ob_right, ob_rs)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1, core_type=pl.KernelType.AIC)
                pl.system.wait_intra_block(11, pipe=pl.PipeType.MTE2)
                pl.system.wait_intra_block(27, pipe=pl.PipeType.MTE2)
                pl.system.sync_set(1, pipe=pl.PipeType.MTE2, ffts_mode=0, core_type=pl.KernelType.AIC)
                pl.system.sync_wait(1, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
                oa1_1: pl.Tile[[8192, 4], pl.FP8E8M0, pl.MemRef("l1a", slots=6)[0], pl.Mem.Mat] = pl.load(mid_nz, [((panel + 1) % 32 * 2 + 1) * 8192, 0], [8192, 4], target_memory=pl.Mem.Mat)
                scale1_1: pl.Tile[[256, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[2], pl.Mem.Mat] = pl.load(flat_sf, [((panel + 1) % 32 * 2 + 1) * 256, 0], [256, 4], target_memory=pl.Mem.Mat)
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 5, core_type=pl.KernelType.AIC)
                oa_2: pl.Tile[[16384, 4], pl.FP8E8M0, pl.MemRef("l1a", slots=6)[2], pl.Mem.Mat] = pl.load(mid_nz, [(panel + 2) % 32 * 16384, 0], [16384, 4], target_memory=pl.Mem.Mat)
                sf_2: pl.Tile[[512, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[3], pl.Mem.Mat] = pl.load(flat_sf, [(panel + 2) % 32 * 512, 0], [512, 4], target_memory=pl.Mem.Mat)
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 2, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 5, core_type=pl.KernelType.AIC)
                ob_src11: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("l1a", slots=6)[0], pl.Mem.Mat] = pl.tile.create([256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                src_scale11: pl.Tile[[256, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[2], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([256, 4], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                ob_left1: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef('wv_left1'), pl.Mem.Left] = pl.tile.extract(ob_src11, 0, 0, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                ob_ls1: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef('wv_ls1'), pl.Mem.LeftScale] = pl.tile.extract(src_scale11, 0, 0, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                ob_right1: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef('proj_right', slots=2)[1], pl.Mem.Right] = pl.tile.extract(ob_bt1, 128, 0, [128, 160], target_memory=pl.Mem.Right)
                ob_rs1: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef('proj_rs', slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 4, 0, [4, 160], target_memory=pl.Mem.RightScale)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                pl.system.set_intra_block(pl.cast(2 + 1, pl.INT32), pipe=pl.PipeType.MTE1)
                pl.system.set_intra_block(pl.cast(18 + 1, pl.INT32), pipe=pl.PipeType.MTE1)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                ob_acc = pl.matmul_mx_acc(ob_acc, ob_left1, ob_ls1, ob_right1, ob_rs1)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
                oa_3: pl.Tile[[16384, 4], pl.FP8E8M0, pl.MemRef("l1a", slots=6)[0], pl.Mem.Mat] = pl.load(mid_nz, [(panel + 3) % 32 * 16384, 0], [16384, 4], target_memory=pl.Mem.Mat)
                sf_3: pl.Tile[[512, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[0], pl.Mem.Mat] = pl.load(flat_sf, [(panel + 3) % 32 * 512, 0], [512, 4], target_memory=pl.Mem.Mat)
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1, core_type=pl.KernelType.AIC)
                oa_4: pl.Tile[[16384, 4], pl.FP8E8M0, pl.MemRef("l1a", slots=6)[1], pl.Mem.Mat] = pl.load(mid_nz, [(panel + 4) % 32 * 16384, 0], [16384, 4], target_memory=pl.Mem.Mat)
                sf_4: pl.Tile[[512, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[1], pl.Mem.Mat] = pl.load(flat_sf, [(panel + 4) % 32 * 512, 0], [512, 4], target_memory=pl.Mem.Mat)
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                pl.system.wait_intra_block(pl.cast(2 + 2, pl.INT32), pipe=pl.PipeType.MTE1)
                pl.system.wait_intra_block(pl.cast(18 + 2, pl.INT32), pipe=pl.PipeType.MTE1)
                ob_b_read2: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("l1a", slots=6)[5], pl.Mem.Mat] = pl.tile.create([160, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                ob_bt2 = pl.tile.transpose_view(ob_b_read2)
                ks = (panel * 8 + 16) % 256
                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 2, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                ob_src2: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("l1a", slots=6)[2], pl.Mem.Mat] = pl.tile.create([256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                src_scale2: pl.Tile[[512, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[3], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([512, 4], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                ob_left: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef('wv_left0'), pl.Mem.Left] = pl.tile.extract(ob_src2, 0, 0, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                ob_right: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef('proj_right', slots=2)[0], pl.Mem.Right] = pl.tile.extract(ob_bt2, 0, 0, [128, 160], target_memory=pl.Mem.Right)
                ob_ls: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef('wv_ls0'), pl.Mem.LeftScale] = pl.tile.extract(src_scale2, 0, 0, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                ob_rs: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef('proj_rs', slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 0, 0, [4, 160], target_memory=pl.Mem.RightScale)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                ob_src21: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("l1a", slots=6)[2], pl.Mem.Mat] = pl.tile.create([256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                src_scale21: pl.Tile[[512, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[3], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([512, 4], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                ob_left1: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef('wv_left1'), pl.Mem.Left] = pl.tile.extract(ob_src21, 0, 128, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                ob_right1: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef('proj_right', slots=2)[1], pl.Mem.Right] = pl.tile.extract(ob_bt2, 128, 0, [128, 160], target_memory=pl.Mem.Right)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                ob_acc = pl.matmul_mx_acc(ob_acc, ob_left, ob_ls, ob_right, ob_rs)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                ob_rs1: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef('proj_rs', slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 4, 0, [4, 160], target_memory=pl.Mem.RightScale)
                ob_ls1: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef('wv_ls1'), pl.Mem.LeftScale] = pl.tile.extract(src_scale21, 256, 0, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                pl.system.set_intra_block(pl.cast(2 + 2, pl.INT32), pipe=pl.PipeType.MTE1)
                pl.system.set_intra_block(pl.cast(18 + 2, pl.INT32), pipe=pl.PipeType.MTE1)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                ob_acc = pl.matmul_mx_acc(ob_acc, ob_left1, ob_ls1, ob_right1, ob_rs1)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2, core_type=pl.KernelType.AIC)
                oa_5: pl.Tile[[16384, 4], pl.FP8E8M0, pl.MemRef("l1a", slots=6)[2], pl.Mem.Mat] = pl.load(mid_nz, [(panel + 5) % 32 * 16384, 0], [16384, 4], target_memory=pl.Mem.Mat)
                sf_5: pl.Tile[[512, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[2], pl.Mem.Mat] = pl.load(flat_sf, [(panel + 5) % 32 * 512, 0], [512, 4], target_memory=pl.Mem.Mat)
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 2, core_type=pl.KernelType.AIC)
                pl.system.wait_intra_block(pl.cast(2 + 0, pl.INT32), pipe=pl.PipeType.MTE1)
                pl.system.wait_intra_block(pl.cast(18 + 0, pl.INT32), pipe=pl.PipeType.MTE1)
                ob_b_read3: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("l1a", slots=6)[3], pl.Mem.Mat] = pl.tile.create([160, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                ob_bt3 = pl.tile.transpose_view(ob_b_read3)
                ks = (panel * 8 + 24) % 256
                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                ob_src3: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("l1a", slots=6)[0], pl.Mem.Mat] = pl.tile.create([256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                src_scale3: pl.Tile[[512, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[0], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([512, 4], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                ob_left: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef('wv_left0'), pl.Mem.Left] = pl.tile.extract(ob_src3, 0, 0, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                ob_right: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef('proj_right', slots=2)[0], pl.Mem.Right] = pl.tile.extract(ob_bt3, 0, 0, [128, 160], target_memory=pl.Mem.Right)
                ob_ls: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef('wv_ls0'), pl.Mem.LeftScale] = pl.tile.extract(src_scale3, 0, 0, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                ob_rs: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef('proj_rs', slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 0, 0, [4, 160], target_memory=pl.Mem.RightScale)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                ob_src31: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("l1a", slots=6)[0], pl.Mem.Mat] = pl.tile.create([256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                src_scale31: pl.Tile[[512, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[0], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([512, 4], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                ob_left1: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef('wv_left1'), pl.Mem.Left] = pl.tile.extract(ob_src31, 0, 128, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                ob_right1: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef('proj_right', slots=2)[1], pl.Mem.Right] = pl.tile.extract(ob_bt3, 128, 0, [128, 160], target_memory=pl.Mem.Right)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                ob_acc = pl.matmul_mx_acc(ob_acc, ob_left, ob_ls, ob_right, ob_rs)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                ob_rs1: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef('proj_rs', slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 4, 0, [4, 160], target_memory=pl.Mem.RightScale)
                ob_ls1: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef('wv_ls1'), pl.Mem.LeftScale] = pl.tile.extract(src_scale31, 256, 0, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                pl.system.set_intra_block(pl.cast(2 + 0, pl.INT32), pipe=pl.PipeType.MTE1)
                pl.system.set_intra_block(pl.cast(18 + 0, pl.INT32), pipe=pl.PipeType.MTE1)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                ob_acc = pl.matmul_mx_acc(ob_acc, ob_left1, ob_ls1, ob_right1, ob_rs1)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
                oa_6: pl.Tile[[16384, 4], pl.FP8E8M0, pl.MemRef("l1a", slots=6)[0], pl.Mem.Mat] = pl.load(mid_nz, [(panel + 6) % 32 * 16384, 0], [16384, 4], target_memory=pl.Mem.Mat)
                sf_6: pl.Tile[[512, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[0], pl.Mem.Mat] = pl.load(flat_sf, [(panel + 6) % 32 * 512, 0], [512, 4], target_memory=pl.Mem.Mat)
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_intra_block(pl.cast(2 + 1, pl.INT32), pipe=pl.PipeType.MTE1)
                pl.system.wait_intra_block(pl.cast(18 + 1, pl.INT32), pipe=pl.PipeType.MTE1)
                ob_b_read4: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("l1a", slots=6)[4], pl.Mem.Mat] = pl.tile.create([160, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                ob_bt4 = pl.tile.transpose_view(ob_b_read4)
                ks = (panel * 8 + 32) % 256
                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                ob_src4: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("l1a", slots=6)[1], pl.Mem.Mat] = pl.tile.create([256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                src_scale4: pl.Tile[[512, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[1], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([512, 4], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                ob_left: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef('wv_left0'), pl.Mem.Left] = pl.tile.extract(ob_src4, 0, 0, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                ob_right: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef('proj_right', slots=2)[0], pl.Mem.Right] = pl.tile.extract(ob_bt4, 0, 0, [128, 160], target_memory=pl.Mem.Right)
                ob_ls: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef('wv_ls0'), pl.Mem.LeftScale] = pl.tile.extract(src_scale4, 0, 0, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                ob_rs: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef('proj_rs', slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 0, 0, [4, 160], target_memory=pl.Mem.RightScale)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                ob_src41: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("l1a", slots=6)[1], pl.Mem.Mat] = pl.tile.create([256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                src_scale41: pl.Tile[[512, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[1], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([512, 4], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                ob_left1: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef('wv_left1'), pl.Mem.Left] = pl.tile.extract(ob_src41, 0, 128, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                ob_right1: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef('proj_right', slots=2)[1], pl.Mem.Right] = pl.tile.extract(ob_bt4, 128, 0, [128, 160], target_memory=pl.Mem.Right)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                ob_acc = pl.matmul_mx_acc(ob_acc, ob_left, ob_ls, ob_right, ob_rs)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                ob_rs1: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef('proj_rs', slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 4, 0, [4, 160], target_memory=pl.Mem.RightScale)
                ob_ls1: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef('wv_ls1'), pl.Mem.LeftScale] = pl.tile.extract(src_scale41, 256, 0, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                pl.system.set_intra_block(pl.cast(2 + 1, pl.INT32), pipe=pl.PipeType.MTE1)
                pl.system.set_intra_block(pl.cast(18 + 1, pl.INT32), pipe=pl.PipeType.MTE1)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                ob_acc = pl.matmul_mx_acc(ob_acc, ob_left1, ob_ls1, ob_right1, ob_rs1)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1, core_type=pl.KernelType.AIC)
                oa_7: pl.Tile[[16384, 4], pl.FP8E8M0, pl.MemRef("l1a", slots=6)[1], pl.Mem.Mat] = pl.load(mid_nz, [(panel + 7) % 32 * 16384, 0], [16384, 4], target_memory=pl.Mem.Mat)
                sf_7: pl.Tile[[512, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[1], pl.Mem.Mat] = pl.load(flat_sf, [(panel + 7) % 32 * 512, 0], [512, 4], target_memory=pl.Mem.Mat)
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                for g in pl.range(9):
                    s = 5 + g * 3 + 0
                    pl.system.wait_intra_block(4, pipe=pl.PipeType.MTE1)
                    pl.system.wait_intra_block(20, pipe=pl.PipeType.MTE1)
                    rl_ob_b_read: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("l1a", slots=6)[5], pl.Mem.Mat] = pl.tile.create([160, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                    rl_ob_bt = pl.tile.transpose_view(rl_ob_b_read)
                    rl_ks = (panel * 8 + s * 8) % 256
                    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 2, core_type=pl.KernelType.AIC)
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                    rl_ob_src: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("l1a", slots=6)[2], pl.Mem.Mat] = pl.tile.create([256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                    rl_src_scale: pl.Tile[[512, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[2], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([512, 4], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                    rl_ob_left: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef('wv_left0'), pl.Mem.Left] = pl.tile.extract(rl_ob_src, 0, 0, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                    rl_ob_right: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef('proj_right', slots=2)[0], pl.Mem.Right] = pl.tile.extract(rl_ob_bt, 0, 0, [128, 160], target_memory=pl.Mem.Right)
                    rl_ob_ls: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef('wv_ls0'), pl.Mem.LeftScale] = pl.tile.extract(rl_src_scale, 0, 0, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                    rl_ob_rs: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef('proj_rs', slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(ob_sb, rl_ks, 0, [4, 160], target_memory=pl.Mem.RightScale)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                    rl_ob_src1: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("l1a", slots=6)[2], pl.Mem.Mat] = pl.tile.create([256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                    rl_src_scale1: pl.Tile[[512, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[2], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([512, 4], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                    rl_ob_left1: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef('wv_left1'), pl.Mem.Left] = pl.tile.extract(rl_ob_src1, 0, 128, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                    rl_ob_right1: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef('proj_right', slots=2)[1], pl.Mem.Right] = pl.tile.extract(rl_ob_bt, 128, 0, [128, 160], target_memory=pl.Mem.Right)
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                    ob_acc = pl.matmul_mx_acc(ob_acc, rl_ob_left, rl_ob_ls, rl_ob_right, rl_ob_rs)
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                    rl_ob_rs1: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef('proj_rs', slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(ob_sb, rl_ks + 4, 0, [4, 160], target_memory=pl.Mem.RightScale)
                    rl_ob_ls1: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef('wv_ls1'), pl.Mem.LeftScale] = pl.tile.extract(rl_src_scale1, 256, 0, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                    if g < 8:
                        pl.system.set_intra_block(4, pipe=pl.PipeType.MTE1)
                        pl.system.set_intra_block(20, pipe=pl.PipeType.MTE1)
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                    ob_acc = pl.matmul_mx_acc(ob_acc, rl_ob_left1, rl_ob_ls1, rl_ob_right1, rl_ob_rs1)
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                    if g < 8:
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2, core_type=pl.KernelType.AIC)
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2, core_type=pl.KernelType.AIC)
                        rl_oa: pl.Tile[[16384, 4], pl.FP8E8M0, pl.MemRef("l1a", slots=6)[2], pl.Mem.Mat] = pl.load(mid_nz, [(panel + s + 3) % 32 * 16384, 0], [16384, 4], target_memory=pl.Mem.Mat)
                        rl_sf: pl.Tile[[512, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[2], pl.Mem.Mat] = pl.load(flat_sf, [(panel + s + 3) % 32 * 512, 0], [512, 4], target_memory=pl.Mem.Mat)
                        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 2, core_type=pl.KernelType.AIC)
                    s = 5 + g * 3 + 1
                    pl.system.wait_intra_block(2, pipe=pl.PipeType.MTE1)
                    pl.system.wait_intra_block(18, pipe=pl.PipeType.MTE1)
                    rl_ob_b_read: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("l1a", slots=6)[3], pl.Mem.Mat] = pl.tile.create([160, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                    rl_ob_bt = pl.tile.transpose_view(rl_ob_b_read)
                    rl_ks = (panel * 8 + s * 8) % 256
                    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                    rl_ob_src: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("l1a", slots=6)[0], pl.Mem.Mat] = pl.tile.create([256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                    rl_src_scale: pl.Tile[[512, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[0], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([512, 4], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                    rl_ob_left: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef('wv_left0'), pl.Mem.Left] = pl.tile.extract(rl_ob_src, 0, 0, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                    rl_ob_right: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef('proj_right', slots=2)[0], pl.Mem.Right] = pl.tile.extract(rl_ob_bt, 0, 0, [128, 160], target_memory=pl.Mem.Right)
                    rl_ob_ls: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef('wv_ls0'), pl.Mem.LeftScale] = pl.tile.extract(rl_src_scale, 0, 0, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                    rl_ob_rs: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef('proj_rs', slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(ob_sb, rl_ks, 0, [4, 160], target_memory=pl.Mem.RightScale)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                    rl_ob_src1: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("l1a", slots=6)[0], pl.Mem.Mat] = pl.tile.create([256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                    rl_src_scale1: pl.Tile[[512, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[0], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([512, 4], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                    rl_ob_left1: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef('wv_left1'), pl.Mem.Left] = pl.tile.extract(rl_ob_src1, 0, 128, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                    rl_ob_right1: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef('proj_right', slots=2)[1], pl.Mem.Right] = pl.tile.extract(rl_ob_bt, 128, 0, [128, 160], target_memory=pl.Mem.Right)
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                    ob_acc = pl.matmul_mx_acc(ob_acc, rl_ob_left, rl_ob_ls, rl_ob_right, rl_ob_rs)
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                    rl_ob_rs1: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef('proj_rs', slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(ob_sb, rl_ks + 4, 0, [4, 160], target_memory=pl.Mem.RightScale)
                    rl_ob_ls1: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef('wv_ls1'), pl.Mem.LeftScale] = pl.tile.extract(rl_src_scale1, 256, 0, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                    if g < 8:
                        pl.system.set_intra_block(2, pipe=pl.PipeType.MTE1)
                        pl.system.set_intra_block(18, pipe=pl.PipeType.MTE1)
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                    ob_acc = pl.matmul_mx_acc(ob_acc, rl_ob_left1, rl_ob_ls1, rl_ob_right1, rl_ob_rs1)
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                    if g < 8:
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
                        rl_oa: pl.Tile[[16384, 4], pl.FP8E8M0, pl.MemRef("l1a", slots=6)[0], pl.Mem.Mat] = pl.load(mid_nz, [(panel + s + 3) % 32 * 16384, 0], [16384, 4], target_memory=pl.Mem.Mat)
                        rl_sf: pl.Tile[[512, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[0], pl.Mem.Mat] = pl.load(flat_sf, [(panel + s + 3) % 32 * 512, 0], [512, 4], target_memory=pl.Mem.Mat)
                        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                    s = 5 + g * 3 + 2
                    pl.system.wait_intra_block(3, pipe=pl.PipeType.MTE1)
                    pl.system.wait_intra_block(19, pipe=pl.PipeType.MTE1)
                    rl_ob_b_read: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("l1a", slots=6)[4], pl.Mem.Mat] = pl.tile.create([160, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                    rl_ob_bt = pl.tile.transpose_view(rl_ob_b_read)
                    rl_ks = (panel * 8 + s * 8) % 256
                    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                    rl_ob_src: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("l1a", slots=6)[1], pl.Mem.Mat] = pl.tile.create([256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                    rl_src_scale: pl.Tile[[512, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[1], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([512, 4], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                    rl_ob_left: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef('wv_left0'), pl.Mem.Left] = pl.tile.extract(rl_ob_src, 0, 0, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                    rl_ob_right: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef('proj_right', slots=2)[0], pl.Mem.Right] = pl.tile.extract(rl_ob_bt, 0, 0, [128, 160], target_memory=pl.Mem.Right)
                    rl_ob_ls: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef('wv_ls0'), pl.Mem.LeftScale] = pl.tile.extract(rl_src_scale, 0, 0, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                    rl_ob_rs: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef('proj_rs', slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(ob_sb, rl_ks, 0, [4, 160], target_memory=pl.Mem.RightScale)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                    rl_ob_src1: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("l1a", slots=6)[1], pl.Mem.Mat] = pl.tile.create([256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                    rl_src_scale1: pl.Tile[[512, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[1], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([512, 4], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                    rl_ob_left1: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef('wv_left1'), pl.Mem.Left] = pl.tile.extract(rl_ob_src1, 0, 128, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                    rl_ob_right1: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef('proj_right', slots=2)[1], pl.Mem.Right] = pl.tile.extract(rl_ob_bt, 128, 0, [128, 160], target_memory=pl.Mem.Right)
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                    ob_acc = pl.matmul_mx_acc(ob_acc, rl_ob_left, rl_ob_ls, rl_ob_right, rl_ob_rs)
                    if g < 8:
                        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                    rl_ob_rs1: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef('proj_rs', slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(ob_sb, rl_ks + 4, 0, [4, 160], target_memory=pl.Mem.RightScale)
                    rl_ob_ls1: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef('wv_ls1'), pl.Mem.LeftScale] = pl.tile.extract(rl_src_scale1, 256, 0, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                    if g < 8:
                        pl.system.set_intra_block(3, pipe=pl.PipeType.MTE1)
                        pl.system.set_intra_block(19, pipe=pl.PipeType.MTE1)
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                    ob_acc = pl.matmul_mx_acc(ob_acc, rl_ob_left1, rl_ob_ls1, rl_ob_right1, rl_ob_rs1)
                    if g < 8:
                        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                    if g < 8:
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1, core_type=pl.KernelType.AIC)
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1, core_type=pl.KernelType.AIC)
                        rl_oa: pl.Tile[[16384, 4], pl.FP8E8M0, pl.MemRef("l1a", slots=6)[1], pl.Mem.Mat] = pl.load(mid_nz, [(panel + s + 3) % 32 * 16384, 0], [16384, 4], target_memory=pl.Mem.Mat)
                        rl_sf: pl.Tile[[512, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[1], pl.Mem.Mat] = pl.load(flat_sf, [(panel + s + 3) % 32 * 512, 0], [512, 4], target_memory=pl.Mem.Mat)
                        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
                if panel % 2 == 0:
                    v0 = pl.tile.slice(ob_acc, [OB_ROWS, 128], [0, 0], valid_shape=[live, 128])
                    y = pl.store(v0, [row, col], y)
                    v1 = pl.tile.slice(ob_acc, [OB_ROWS, 32], [0, 128], valid_shape=[live, 32])
                    y = pl.store(v1, [row, col+128], y)
                else:
                    w0 = pl.tile.slice(ob_acc, [OB_ROWS, 32], [0, 0], valid_shape=[live, 32])
                    y = pl.store(w0, [row, col], y)
                    w1 = pl.tile.slice(ob_acc, [OB_ROWS, 128], [0, 32], valid_shape=[live, 128])
                    y = pl.store(w1, [row, col+32], y)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 5, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 5, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 5, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 5, core_type=pl.KernelType.AIC)
        # Drain PIPE_FIX stores to GM before kernel exit.
        pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.S, 0, core_type=pl.KernelType.AIC)
        pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.S, 0, core_type=pl.KernelType.AIC)
    return mid, ms, y


@pl.jit.incore(level=pl.Level.AIV)
def o_proj_fused_m256_vector(
    wv: pl.Tensor,
    wo: pl.Tensor,
    mid: pl.InOut[pl.Tensor],
    ms: pl.InOut[pl.Tensor],
    active: pl.Scalar[pl.INDEX],
    fused: pl.constexpr,
    ROWS: pl.constexpr,
):
    pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
    worker = pl.tile.get_block_idx()
    lane = pl.tile.get_subblock_idx()
    # FIX addresses peer UB directly. Keep every vector buffer inside
    # one allocation so the mailbox starts at the same base on both cores.
    # Mirror the Cube's O-B scale and activation regions below its weight ring.
    weight = pl.tensor.view(wv, [LOCAL_O_WIDTH, 4096])
    first_l1: pl.Tile[[256, 128], pl.BF16, pl.MemRef("l1a", slots=6)[3], pl.Mem.Mat] = pl.tile.create([256, 128], pl.BF16, target_memory=pl.Mem.Mat)
    # The first Wv weight block reaches the Cube's L1 in two K = 128 halves, through the
    # same raw / NZ buffers the O-weight ring uses afterwards. The Cube consumes the
    # first half while the second is still in flight.
    first_raw0: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("b_raw", slots=2)[0], pl.Mem.Vec] = pl.tile.load(weight, [worker * 256 + lane * 128, 0 * 128], [128, 128], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 1)
    first_raw1: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("b_raw", slots=2)[1], pl.Mem.Vec] = pl.tile.load(weight, [worker * 256 + lane * 128, 1 * 128], [128, 128], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 2)
    pl.system.wait_intra_block(0, pipe=pl.PipeType.MTE3)
    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 1)
    first_flat0 = pl.tile.reinterpret_view(pl.tile.reinterpret_view(first_raw0, pl.INT8), pl.BF16, shape=[8192])
    first_nz0: pl.Tile[[128, 64], pl.BF16, pl.MemRef("nz_ring", slots=3)[0], pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one)] = pl.tile.create([128, 64], pl.BF16, target_memory=pl.Mem.Vec)
    with pl.reg_scope(auto_sync=False):
        for wv_row0 in pl.hardware_loop(128):
            wv_words0 = pl.reg.load(first_flat0, offset=wv_row0 * 64, lanes=64)
            wv_saved0 = pl.reg.store(first_nz0, offset=wv_row0 * 16, value=wv_words0, block_stride=129)
    pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 2)
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 2)
    pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 3)
    first_sent = pl.tile.assemble(first_l1, first_nz0, [lane * 128, 0 * 64])
    pl.system.set_intra_block(0, pipe=pl.PipeType.MTE3)
    pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 6)
    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 2)
    first_flat1 = pl.tile.reinterpret_view(pl.tile.reinterpret_view(first_raw1, pl.INT8), pl.BF16, shape=[8192])
    first_nz1: pl.Tile[[128, 64], pl.BF16, pl.MemRef("nz_ring", slots=3)[1], pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one)] = pl.tile.create([128, 64], pl.BF16, target_memory=pl.Mem.Vec)
    with pl.reg_scope(auto_sync=False):
        for wv_row1 in pl.hardware_loop(128):
            wv_words1 = pl.reg.load(first_flat1, offset=wv_row1 * 64, lanes=64)
            wv_saved1 = pl.reg.store(first_nz1, offset=wv_row1 * 16, value=wv_words1, block_stride=129)
    pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 2)
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 2)
    pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 4)
    first_sent = pl.tile.assemble(first_l1, first_nz1, [lane * 128, 1 * 64])
    pl.system.set_intra_block(1, pipe=pl.PipeType.MTE3)
    pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 7)
    pool: pl.Tile[[1, 32768], pl.BF16, pl.MemRef("a_pool"), pl.Mem.Vec] = pl.tile.create([1, 32768], pl.BF16, target_memory=pl.Mem.Vec)
    pl.system.wait_intra_block(8, pipe=pl.PipeType.MTE2)
    nz0: pl.Tile[[80, 128], pl.BF16, pl.MemRef("nz_ring", slots=3)[0], pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one)] = pl.tile.create([80, 128], pl.BF16, target_memory=pl.Mem.Vec)
    nz1: pl.Tile[[80, 128], pl.BF16, pl.MemRef("nz_ring", slots=3)[1], pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one)] = pl.tile.create([80, 128], pl.BF16, target_memory=pl.Mem.Vec)
    nz2: pl.Tile[[80, 128], pl.BF16, pl.MemRef("nz_ring", slots=3)[2], pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one)] = pl.tile.create([80, 128], pl.BF16, target_memory=pl.Mem.Vec)
    for warm in pl.unroll(2):
        col_k = (worker + warm) % 32 * 256
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, warm + 3)
        raw_w: pl.Tile[[80, 256], pl.FP8E4M3FN, pl.MemRef("b_raw", slots=2)[warm], pl.Mem.Vec] = pl.tile.load(wo, [worker * 160 + lane * 80, col_k], [80, 256], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
        pl.tile.set_validshape(raw_w, 80, 256)
        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, warm + 3)
    bank_b = 0 % 2
    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, bank_b + 3)
    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 6)
    raw: pl.Tile[[80, 256], pl.FP8E4M3FN, pl.MemRef("b_raw", slots=2)[bank_b], pl.Mem.Vec] = pl.tile.create([80, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Vec)
    packed_flat = pl.tile.reinterpret_view(pl.tile.reinterpret_view(raw, pl.INT8), pl.BF16, shape=[10240])
    with pl.reg_scope(auto_sync=False):
        for weight_row0 in pl.hardware_loop(80):
            words0 = pl.reg.load(packed_flat, offset=weight_row0 * 128, lanes=128)
            stored0 = pl.reg.store(nz0, offset=weight_row0 * 16, value=words0, block_stride=81)
    pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, bank_b + 3)
    if 0 + 2 < 32:
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, bank_b + 3)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, bank_b + 3)
        k = (worker + 0 + 2) % 32 * 256
        raw_n: pl.Tile[[80, 256], pl.FP8E4M3FN, pl.MemRef("b_raw", slots=2)[bank_b], pl.Mem.Vec] = pl.tile.load(wo, [worker * 160 + lane * 80, k], [80, 256], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
        pl.tile.set_validshape(raw_n, 80, 256)
        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, bank_b + 3)
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, bank_b + 3)
    target: pl.Tile[[160, 128], pl.BF16, pl.MemRef("l1a", slots=6)[3 + 0 % 3], pl.Mem.Mat] = pl.tile.create([160, 128], pl.BF16, target_memory=pl.Mem.Mat)
    pl.system.wait_intra_block(pl.cast(2 + 0 % 3, pl.INT32), pipe=pl.PipeType.MTE3)
    pushed = pl.tile.assemble(target, nz0, [lane * 80, 0])
    pl.system.set_intra_block(pl.cast(2 + 0 % 3, pl.INT32), pipe=pl.PipeType.MTE3)
    if 0 + 3 < 32:
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0 % 3 + 3)
    bank_b = 1 % 2
    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, bank_b + 3)
    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 7)
    raw: pl.Tile[[80, 256], pl.FP8E4M3FN, pl.MemRef("b_raw", slots=2)[bank_b], pl.Mem.Vec] = pl.tile.create([80, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Vec)
    packed_flat = pl.tile.reinterpret_view(pl.tile.reinterpret_view(raw, pl.INT8), pl.BF16, shape=[10240])
    with pl.reg_scope(auto_sync=False):
        for weight_row1 in pl.hardware_loop(80):
            words1 = pl.reg.load(packed_flat, offset=weight_row1 * 128, lanes=128)
            stored1 = pl.reg.store(nz1, offset=weight_row1 * 16, value=words1, block_stride=81)
    pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, bank_b + 3)
    if 1 + 2 < 32:
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, bank_b + 3)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, bank_b + 3)
        k = (worker + 1 + 2) % 32 * 256
        raw_n: pl.Tile[[80, 256], pl.FP8E4M3FN, pl.MemRef("b_raw", slots=2)[bank_b], pl.Mem.Vec] = pl.tile.load(wo, [worker * 160 + lane * 80, k], [80, 256], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
        pl.tile.set_validshape(raw_n, 80, 256)
        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, bank_b + 3)
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, bank_b + 3)
    target: pl.Tile[[160, 128], pl.BF16, pl.MemRef("l1a", slots=6)[3 + 1 % 3], pl.Mem.Mat] = pl.tile.create([160, 128], pl.BF16, target_memory=pl.Mem.Mat)
    pl.system.wait_intra_block(pl.cast(2 + 1 % 3, pl.INT32), pipe=pl.PipeType.MTE3)
    pushed = pl.tile.assemble(target, nz1, [lane * 80, 0])
    pl.system.set_intra_block(pl.cast(2 + 1 % 3, pl.INT32), pipe=pl.PipeType.MTE3)
    if 1 + 3 < 32:
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 1 % 3 + 3)
    mailbox = pl.tile.reshape(pl.tile.slice(pool, [1, 16384], [0, 0 * 16384]), [128, 128])
    pl.system.wait_intra_block(pl.cast(6 + 0, pl.INT32), pipe=pl.PipeType.V)
    pl.tile.mark_remote_written(mailbox)
    flat = pl.tile.reshape(mailbox, [16384])
    q_tmp = pl.tile.slice(mailbox, [64, 128], [0, 0])
    tmp_flat = pl.tile.reshape(q_tmp, [8192])
    quant_words = pl.tile.reinterpret_view(tmp_flat, pl.UINT32, shape=[4096])
    q_nz: pl.Tile[[128, 64], pl.BF16, pl.MemRef("a_q", slots=2)[0], pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one)] = pl.tile.create([128, 64], pl.BF16, target_memory=pl.Mem.Vec)
    pairs2: pl.Tile[[1, 256], pl.UINT16, pl.MemRef("a_s", slots=2)[0], pl.Mem.Vec] = pl.tile.create([1, 256], pl.UINT16, target_memory=pl.Mem.Vec)
    pairs = pl.tile.reshape(pairs2, [256])
    with pl.reg_scope(auto_sync=False):
        for q_pair_pass0 in pl.hardware_loop(64):
            q_values_pass0 = pl.reg.load(flat, offset=q_pair_pass0 * 256, lanes=256)
            q_bits_pass0 = pl.reg.interpret_cast(q_values_pass0, dtype=pl.UINT16)
            q_wide_mask_pass0 = pl.reg.full_mask(lanes=256)
            # BF16 magnitude_pass0 bits encode ceil(log2(amax / 448)) with an E8M0 floor of 105.
            magnitude_pass0 = pl.reg.bitwise_and(q_bits_pass0, pl.reg.broadcast(32767, lanes=256, dtype=pl.UINT16))
            maxima_pass0 = pl.reg.reduce_max(magnitude_pass0, q_wide_mask_pass0, group_size=32)
            q_group_mask_pass0 = pl.reg.full_mask(lanes=8)
            bounded_pass0 = pl.reg.maximums(maxima_pass0, 14433, q_group_mask_pass0)
            exponent_pass0 = pl.reg.sub(bounded_pass0, pl.reg.broadcast(993, lanes=8, dtype=pl.UINT16))
            q_group_shared_pass0 = pl.reg.bitwise_and(exponent_pass0, pl.reg.broadcast(32640, lanes=8, dtype=pl.UINT16))
            q_group_bias_pass0 = pl.reg.broadcast(32512, lanes=8, dtype=pl.UINT16)
            q_group_inverse_pass0 = pl.reg.sub(q_group_bias_pass0, q_group_shared_pass0)
            q_wide_inverse_pass0 = pl.reg.group_broadcast(q_group_inverse_pass0, lanes=256)
            q_wide_reciprocal_pass0 = pl.reg.interpret_cast(q_wide_inverse_pass0, dtype=pl.BF16)
            q_wide_scaled_pass0 = pl.reg.mul(q_values_pass0, q_wide_reciprocal_pass0)
            q_wide_float_pass0 = pl.reg.convert(q_wide_scaled_pass0, dtype=pl.FP32)
            q_wide_fp8_pass0 = pl.reg.convert(q_wide_float_pass0, dtype=pl.FP8E4M3FN, rounding="R", saturate=False)
            q_wide_words_pass0 = pl.reg.interpret_cast(q_wide_fp8_pass0, dtype=pl.UINT32)
            _q_quant_written_pass0 = pl.reg.store(quant_words, offset=q_pair_pass0 * 64, value=q_wide_words_pass0)
            q_codes_pass0 = pl.reg.shift_rights(q_group_shared_pass0, 7, q_group_mask_pass0)
            packed_pass0 = pl.reg.convert(q_codes_pass0, dtype=pl.UINT8, saturate=False)
            packed16_pass0 = pl.reg.interpret_cast(packed_pass0, dtype=pl.UINT16)
            idx_pass0 = pl.reg.index_gen(0, lanes=4, dtype=pl.UINT16)
            mask4_pass0 = pl.reg.full_mask(lanes=4)
            parity_pass0 = pl.reg.bitwise_and(idx_pass0, pl.reg.broadcast(1, lanes=4, dtype=pl.UINT16))
            plane_pass0 = pl.reg.shift_lefts(parity_pass0, 4, mask4_pass0)
            local_row_pass0 = pl.reg.shift_rights(idx_pass0, 1, mask4_pass0)
            sf_idx_pass0 = pl.reg.bitwise_or(plane_pass0, local_row_pass0)
            scattered_pass0 = pl.reg.scatter(pairs, sf_idx_pass0, packed16_pass0, mask4_pass0, base_offset=q_pair_pass0 * 2 + q_pair_pass0 // 8 * 16)
        pl.reg.mem_bar("VST_VLD")
        for rr_pass0 in pl.hardware_loop(128):
            row_words_pass0 = pl.reg.load(tmp_flat, offset=rr_pass0 * 64, lanes=64)
            nz_written_pass0 = pl.reg.store(q_nz, offset=rr_pass0 * 16, value=row_words_pass0, block_stride=129)
    sf_nz: pl.Tile[[16, 16], pl.BF16, pl.MemRef("a_s", slots=2)[0], pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major)] = pl.tile.create([16, 16], pl.BF16, target_memory=pl.Mem.Vec)
    own_q: pl.Tile[[256, 128], pl.BF16, pl.MemRef("l1a", slots=6)[0], pl.Mem.Mat] = pl.tile.create([256, 128], pl.BF16, target_memory=pl.Mem.Mat)
    own_sf: pl.Tile[[256, 16], pl.BF16, pl.MemRef("l1s", slots=4)[0], pl.Mem.Mat] = pl.tile.create([256, 16], pl.BF16, target_memory=pl.Mem.Mat)
    pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
    sent_q = pl.tile.assemble(own_q, q_nz, [lane * 128, 0 * 64])
    sent_sf = pl.tile.assemble(own_sf, sf_nz, [0 * 32 + lane * 16, 0])
    pl.system.set_intra_block(pl.cast(13 + 0, pl.INT32), pipe=pl.PipeType.MTE3)
    q_bytes: pl.Tile[[4, 4128], pl.FP8E8M0, pl.MemRef("a_q", slots=2)[0], pl.Mem.Vec] = pl.tile.create([4, 4128], pl.FP8E8M0, target_memory=pl.Mem.Vec)
    pl.tile.set_validshape(q_bytes, 4, 4096)
    mid_live = pl.tensor.view(mid, [256, 8192], offsets=[0, 0])
    mid_nz = pl.tensor.view(mid_live, [256, 8192])
    mid_nz = pl.store(q_bytes, [worker * 8 + 0 * 4, lane * 4096], mid_nz)
    codes: pl.Tile[[8, 64], pl.FP8E8M0, pl.MemRef("a_s", slots=2)[0], pl.Mem.Vec] = pl.tile.create([8, 64], pl.FP8E8M0, target_memory=pl.Mem.Vec)
    scale_root = pl.tensor.view(ms, [16, 4096], offsets=[0, 0])
    flat_scale = pl.tensor.view(scale_root, [1024, 64])
    flat_scale = pl.store(codes, [worker * 32 + 0 * 16 + lane * 8, 0], flat_scale)
    pl.system.set_intra_block(pl.cast(10 + 0, pl.INT32), pipe=pl.PipeType.MTE3)
    mailbox = pl.tile.reshape(pl.tile.slice(pool, [1, 16384], [0, 1 * 16384]), [128, 128])
    pl.system.wait_intra_block(pl.cast(6 + 1, pl.INT32), pipe=pl.PipeType.V)
    pl.tile.mark_remote_written(mailbox)
    flat = pl.tile.reshape(mailbox, [16384])
    q_tmp = pl.tile.slice(mailbox, [64, 128], [0, 0])
    tmp_flat = pl.tile.reshape(q_tmp, [8192])
    quant_words = pl.tile.reinterpret_view(tmp_flat, pl.UINT32, shape=[4096])
    q_nz: pl.Tile[[128, 64], pl.BF16, pl.MemRef("a_q", slots=2)[1], pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one)] = pl.tile.create([128, 64], pl.BF16, target_memory=pl.Mem.Vec)
    pairs2: pl.Tile[[1, 256], pl.UINT16, pl.MemRef("a_s", slots=2)[1], pl.Mem.Vec] = pl.tile.create([1, 256], pl.UINT16, target_memory=pl.Mem.Vec)
    pairs = pl.tile.reshape(pairs2, [256])
    with pl.reg_scope(auto_sync=False):
        for q_pair_pass1 in pl.hardware_loop(64):
            q_values_pass1 = pl.reg.load(flat, offset=q_pair_pass1 * 256, lanes=256)
            q_bits_pass1 = pl.reg.interpret_cast(q_values_pass1, dtype=pl.UINT16)
            q_wide_mask_pass1 = pl.reg.full_mask(lanes=256)
            # BF16 magnitude_pass1 bits encode ceil(log2(amax / 448)) with an E8M0 floor of 105.
            magnitude_pass1 = pl.reg.bitwise_and(q_bits_pass1, pl.reg.broadcast(32767, lanes=256, dtype=pl.UINT16))
            maxima_pass1 = pl.reg.reduce_max(magnitude_pass1, q_wide_mask_pass1, group_size=32)
            q_group_mask_pass1 = pl.reg.full_mask(lanes=8)
            bounded_pass1 = pl.reg.maximums(maxima_pass1, 14433, q_group_mask_pass1)
            exponent_pass1 = pl.reg.sub(bounded_pass1, pl.reg.broadcast(993, lanes=8, dtype=pl.UINT16))
            q_group_shared_pass1 = pl.reg.bitwise_and(exponent_pass1, pl.reg.broadcast(32640, lanes=8, dtype=pl.UINT16))
            q_group_bias_pass1 = pl.reg.broadcast(32512, lanes=8, dtype=pl.UINT16)
            q_group_inverse_pass1 = pl.reg.sub(q_group_bias_pass1, q_group_shared_pass1)
            q_wide_inverse_pass1 = pl.reg.group_broadcast(q_group_inverse_pass1, lanes=256)
            q_wide_reciprocal_pass1 = pl.reg.interpret_cast(q_wide_inverse_pass1, dtype=pl.BF16)
            q_wide_scaled_pass1 = pl.reg.mul(q_values_pass1, q_wide_reciprocal_pass1)
            q_wide_float_pass1 = pl.reg.convert(q_wide_scaled_pass1, dtype=pl.FP32)
            q_wide_fp8_pass1 = pl.reg.convert(q_wide_float_pass1, dtype=pl.FP8E4M3FN, rounding="R", saturate=False)
            q_wide_words_pass1 = pl.reg.interpret_cast(q_wide_fp8_pass1, dtype=pl.UINT32)
            _q_quant_written_pass1 = pl.reg.store(quant_words, offset=q_pair_pass1 * 64, value=q_wide_words_pass1)
            q_codes_pass1 = pl.reg.shift_rights(q_group_shared_pass1, 7, q_group_mask_pass1)
            packed_pass1 = pl.reg.convert(q_codes_pass1, dtype=pl.UINT8, saturate=False)
            packed16_pass1 = pl.reg.interpret_cast(packed_pass1, dtype=pl.UINT16)
            idx_pass1 = pl.reg.index_gen(0, lanes=4, dtype=pl.UINT16)
            mask4_pass1 = pl.reg.full_mask(lanes=4)
            parity_pass1 = pl.reg.bitwise_and(idx_pass1, pl.reg.broadcast(1, lanes=4, dtype=pl.UINT16))
            plane_pass1 = pl.reg.shift_lefts(parity_pass1, 4, mask4_pass1)
            local_row_pass1 = pl.reg.shift_rights(idx_pass1, 1, mask4_pass1)
            sf_idx_pass1 = pl.reg.bitwise_or(plane_pass1, local_row_pass1)
            scattered_pass1 = pl.reg.scatter(pairs, sf_idx_pass1, packed16_pass1, mask4_pass1, base_offset=q_pair_pass1 * 2 + q_pair_pass1 // 8 * 16)
        pl.reg.mem_bar("VST_VLD")
        for rr_pass1 in pl.hardware_loop(128):
            row_words_pass1 = pl.reg.load(tmp_flat, offset=rr_pass1 * 64, lanes=64)
            nz_written_pass1 = pl.reg.store(q_nz, offset=rr_pass1 * 16, value=row_words_pass1, block_stride=129)
    sf_nz: pl.Tile[[16, 16], pl.BF16, pl.MemRef("a_s", slots=2)[1], pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major)] = pl.tile.create([16, 16], pl.BF16, target_memory=pl.Mem.Vec)
    own_q: pl.Tile[[256, 128], pl.BF16, pl.MemRef("l1a", slots=6)[0], pl.Mem.Mat] = pl.tile.create([256, 128], pl.BF16, target_memory=pl.Mem.Mat)
    own_sf: pl.Tile[[256, 16], pl.BF16, pl.MemRef("l1s", slots=4)[0], pl.Mem.Mat] = pl.tile.create([256, 16], pl.BF16, target_memory=pl.Mem.Mat)
    pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
    sent_q = pl.tile.assemble(own_q, q_nz, [lane * 128, 1 * 64])
    sent_sf = pl.tile.assemble(own_sf, sf_nz, [1 * 32 + lane * 16, 0])
    pl.system.set_intra_block(pl.cast(13 + 1, pl.INT32), pipe=pl.PipeType.MTE3)
    q_bytes: pl.Tile[[4, 4128], pl.FP8E8M0, pl.MemRef("a_q", slots=2)[1], pl.Mem.Vec] = pl.tile.create([4, 4128], pl.FP8E8M0, target_memory=pl.Mem.Vec)
    pl.tile.set_validshape(q_bytes, 4, 4096)
    mid_live = pl.tensor.view(mid, [256, 8192], offsets=[0, 0])
    mid_nz = pl.tensor.view(mid_live, [256, 8192])
    mid_nz = pl.store(q_bytes, [worker * 8 + 1 * 4, lane * 4096], mid_nz)
    codes: pl.Tile[[8, 64], pl.FP8E8M0, pl.MemRef("a_s", slots=2)[1], pl.Mem.Vec] = pl.tile.create([8, 64], pl.FP8E8M0, target_memory=pl.Mem.Vec)
    scale_root = pl.tensor.view(ms, [16, 4096], offsets=[0, 0])
    flat_scale = pl.tensor.view(scale_root, [1024, 64])
    flat_scale = pl.store(codes, [worker * 32 + 1 * 16 + lane * 8, 0], flat_scale)
    pl.system.set_intra_block(pl.cast(10 + 1, pl.INT32), pipe=pl.PipeType.MTE3)
    for wave in pl.unroll(10):
        bank_b = (wave * 3 + 2) % 2
        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, bank_b + 3)
        if (wave * 3 + 2) >= 3:
            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, (wave * 3 + 2) % 3 + 3)
        raw: pl.Tile[[80, 256], pl.FP8E4M3FN, pl.MemRef("b_raw", slots=2)[bank_b], pl.Mem.Vec] = pl.tile.create([80, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Vec)
        packed_flat = pl.tile.reinterpret_view(pl.tile.reinterpret_view(raw, pl.INT8), pl.BF16, shape=[10240])
        with pl.reg_scope(auto_sync=False):
            for next_weight_row2 in pl.hardware_loop(80):
                next_words2 = pl.reg.load(packed_flat, offset=next_weight_row2 * 128, lanes=128)
                next_stored2 = pl.reg.store(nz2, offset=next_weight_row2 * 16, value=next_words2, block_stride=81)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, bank_b + 3)
        if (wave * 3 + 2) + 2 < 32:
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, bank_b + 3)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, bank_b + 3)
            k = (worker + (wave * 3 + 2) + 2) % 32 * 256
            raw_n: pl.Tile[[80, 256], pl.FP8E4M3FN, pl.MemRef("b_raw", slots=2)[bank_b], pl.Mem.Vec] = pl.tile.load(wo, [worker * 160 + lane * 80, k], [80, 256], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
            pl.tile.set_validshape(raw_n, 80, 256)
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, bank_b + 3)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, bank_b + 3)
        target: pl.Tile[[160, 128], pl.BF16, pl.MemRef("l1a", slots=6)[3 + (wave * 3 + 2) % 3], pl.Mem.Mat] = pl.tile.create([160, 128], pl.BF16, target_memory=pl.Mem.Mat)
        pl.system.wait_intra_block(pl.cast(2 + (wave * 3 + 2) % 3, pl.INT32), pipe=pl.PipeType.MTE3)
        pushed = pl.tile.assemble(target, nz2, [lane * 80, 0])
        pl.system.set_intra_block(pl.cast(2 + (wave * 3 + 2) % 3, pl.INT32), pipe=pl.PipeType.MTE3)
        if (wave * 3 + 2) + 3 < 32:
            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, (wave * 3 + 2) % 3 + 3)
        bank_b = (wave * 3 + 3) % 2
        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, bank_b + 3)
        if (wave * 3 + 3) >= 3:
            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, (wave * 3 + 3) % 3 + 3)
        raw: pl.Tile[[80, 256], pl.FP8E4M3FN, pl.MemRef("b_raw", slots=2)[bank_b], pl.Mem.Vec] = pl.tile.create([80, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Vec)
        packed_flat = pl.tile.reinterpret_view(pl.tile.reinterpret_view(raw, pl.INT8), pl.BF16, shape=[10240])
        with pl.reg_scope(auto_sync=False):
            for next_weight_row0 in pl.hardware_loop(80):
                next_words0 = pl.reg.load(packed_flat, offset=next_weight_row0 * 128, lanes=128)
                next_stored0 = pl.reg.store(nz0, offset=next_weight_row0 * 16, value=next_words0, block_stride=81)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, bank_b + 3)
        if (wave * 3 + 3) + 2 < 32:
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, bank_b + 3)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, bank_b + 3)
            k = (worker + (wave * 3 + 3) + 2) % 32 * 256
            raw_n: pl.Tile[[80, 256], pl.FP8E4M3FN, pl.MemRef("b_raw", slots=2)[bank_b], pl.Mem.Vec] = pl.tile.load(wo, [worker * 160 + lane * 80, k], [80, 256], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
            pl.tile.set_validshape(raw_n, 80, 256)
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, bank_b + 3)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, bank_b + 3)
        target: pl.Tile[[160, 128], pl.BF16, pl.MemRef("l1a", slots=6)[3 + (wave * 3 + 3) % 3], pl.Mem.Mat] = pl.tile.create([160, 128], pl.BF16, target_memory=pl.Mem.Mat)
        pl.system.wait_intra_block(pl.cast(2 + (wave * 3 + 3) % 3, pl.INT32), pipe=pl.PipeType.MTE3)
        pushed = pl.tile.assemble(target, nz0, [lane * 80, 0])
        pl.system.set_intra_block(pl.cast(2 + (wave * 3 + 3) % 3, pl.INT32), pipe=pl.PipeType.MTE3)
        if (wave * 3 + 3) + 3 < 32:
            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, (wave * 3 + 3) % 3 + 3)
        bank_b = (wave * 3 + 4) % 2
        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, bank_b + 3)
        if (wave * 3 + 4) >= 3:
            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, (wave * 3 + 4) % 3 + 3)
        raw: pl.Tile[[80, 256], pl.FP8E4M3FN, pl.MemRef("b_raw", slots=2)[bank_b], pl.Mem.Vec] = pl.tile.create([80, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Vec)
        packed_flat = pl.tile.reinterpret_view(pl.tile.reinterpret_view(raw, pl.INT8), pl.BF16, shape=[10240])
        with pl.reg_scope(auto_sync=False):
            for next_weight_row1 in pl.hardware_loop(80):
                next_words1 = pl.reg.load(packed_flat, offset=next_weight_row1 * 128, lanes=128)
                next_stored1 = pl.reg.store(nz1, offset=next_weight_row1 * 16, value=next_words1, block_stride=81)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, bank_b + 3)
        if (wave * 3 + 4) + 2 < 32:
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, bank_b + 3)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, bank_b + 3)
            k = (worker + (wave * 3 + 4) + 2) % 32 * 256
            raw_n: pl.Tile[[80, 256], pl.FP8E4M3FN, pl.MemRef("b_raw", slots=2)[bank_b], pl.Mem.Vec] = pl.tile.load(wo, [worker * 160 + lane * 80, k], [80, 256], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
            pl.tile.set_validshape(raw_n, 80, 256)
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, bank_b + 3)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, bank_b + 3)
        target: pl.Tile[[160, 128], pl.BF16, pl.MemRef("l1a", slots=6)[3 + (wave * 3 + 4) % 3], pl.Mem.Mat] = pl.tile.create([160, 128], pl.BF16, target_memory=pl.Mem.Mat)
        pl.system.wait_intra_block(pl.cast(2 + (wave * 3 + 4) % 3, pl.INT32), pipe=pl.PipeType.MTE3)
        pushed = pl.tile.assemble(target, nz1, [lane * 80, 0])
        pl.system.set_intra_block(pl.cast(2 + (wave * 3 + 4) % 3, pl.INT32), pipe=pl.PipeType.MTE3)
        if (wave * 3 + 4) + 3 < 32:
            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, (wave * 3 + 4) % 3 + 3)

    return mid, ms


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def o_proj_fused_m256_group(
    x: pl.Tensor,
    xs: pl.Tensor,
    wv: pl.Tensor,
    wvs: pl.Tensor,
    wo: pl.Tensor,
    wos: pl.Tensor,
    mid: pl.InOut[pl.Tensor],
    ms: pl.InOut[pl.Tensor],
    active: pl.Scalar[pl.INDEX],
    y: pl.Out[pl.Tensor],
    fused: pl.constexpr,
    run_wv: pl.constexpr,
    ROWS: pl.constexpr,
    OB_ROWS: pl.constexpr,
):
    mid, ms, y = o_proj_fused_m256_cube(x, xs, wv, wvs, wo, wos, mid, ms, active, y, fused, run_wv, ROWS, OB_ROWS)
    mid, ms = o_proj_fused_m256_vector(wv, wo, mid, ms, active, fused, ROWS)
    return mid, ms, y


@pl.jit.inline(auto_scope=False)
def _fused256_pipeline(
    x: pl.Tensor,
    xs: pl.Tensor,
    wv: pl.Tensor,
    wvs: pl.Tensor,
    mid: pl.Tensor,
    ms: pl.Tensor,
    active: pl.Scalar[pl.INDEX],
    wo: pl.Tensor,
    wos: pl.Tensor,
    y: pl.Tensor,
    fused: pl.constexpr,
    run_wv: pl.constexpr,
    deps: pl.Array[1, pl.TASK_ID],
    dep_count: pl.constexpr,
    ROWS: pl.constexpr,
    OB_ROWS: pl.constexpr,
):
    """Fused M=256 decode: Wv, MXFP8 requant and O-B in one 32-cluster launch (rolled O-B loop)."""
    payload = pl.create_tensor([OB_ROWS, LOCAL_O_WIDTH], dtype=pl.FP8E8M0)
    codes = pl.create_tensor([OB_ROWS // 16, LOCAL_O_WIDTH // 2], dtype=pl.FP8E8M0)
    with pl.spmd(pl.system.available_cluster_count(), sync_start=True, name_hint="o_proj_fused_m256",
                 deps=[deps[i] for i in range(dep_count)]) as ready:
        payload, codes, y = o_proj_fused_m256_group(
            x, xs,
            wv, wvs, wo, wos,
            payload, codes,
            active,
            y,
            fused, run_wv, ROWS, OB_ROWS,
        )
    return ready


@pl.jit.incore(level=pl.Level.AIC)
def o_proj_fused_tail_cube(
    x: pl.Tensor,
    xs: pl.Tensor,
    wv: pl.Tensor,
    wvs: pl.Tensor,
    wo: pl.Tensor,
    wos: pl.Tensor,
    mid: pl.InOut[pl.Tensor],
    ms: pl.InOut[pl.Tensor],
    active: pl.Scalar[pl.INDEX],
    y: pl.Out[pl.Tensor],
    fused: pl.constexpr,
    run_wv: pl.constexpr,
    ROWS: pl.constexpr,
    OB_ROWS: pl.constexpr,
    FULL: pl.constexpr,
):
    """Issue grouped Wv and O-B. FIX writes BF16 directly to the two vector lanes."""
    worker = pl.tile.get_block_idx()
    if run_wv:
        weight = pl.tensor.view(wv, [LOCAL_O_WIDTH, 4096])
        scales = pl.tensor.view(wvs, [512, 1024])
        mailbox: pl.Tile[[ROWS, 128], pl.BF16, pl.MemRef("projection_ub"), pl.Mem.Vec] = pl.tile.create(
            [ROWS, 128], pl.BF16, target_memory=pl.Mem.Vec
        )
        for panel in pl.range(worker, WORKERS, pl.tile.get_block_num()):
            group = panel // 4
            col = panel * 256
            # ND int16 scale pairs land in L1 in the same byte order as MX_B_NN.
            pairs: pl.Tile[[64, 256], pl.INT16, pl.MemRef("weight_pairs"), pl.Mem.Mat] = pl.load(
                scales, [group * 64, panel % 4 * 256], [64, 256], target_memory=pl.Mem.Mat
            )
            pl.tile.set_validshape(pairs, 64, 256)
            sb: pl.Tile[[128, 256], pl.FP8E8M0, pl.MemRef("weight_pairs"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([128, 256], pl.FP8E8M0, target_memory=pl.Mem.Mat)
            for row in pl.range(0, active, ROWS):
                if FULL:
                    live = ROWS
                else:
                    live = pl.min(ROWS, active - row)
                # DeepInfer packs adjacent K32 exponents into one INT16.
                # ND-to-NZ of [K/64, M] produces the MX-A scale bytes in L1.
                xp: pl.Tile[[64, ROWS], pl.INT16, pl.MemRef("x_pairs"), pl.Mem.Mat] = pl.load(
                    xs, [group * 64, row], [64, ROWS], valid_shape=[64, live], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NORMAL_FIRST_VICTIM)
                pl.tile.set_validshape(xp, 64, ROWS)
                sa_read: pl.Tile[[ROWS, 128], pl.FP8E8M0, pl.MemRef("x_pairs"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([ROWS, 128], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                if FULL:
                    am = ROWS
                    acc = pl.create_tile([ROWS, 256], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                else:
                    am = (live + 15) // 16 * 16
                    acc_raw: pl.Tile[[ROWS, 256], pl.FP32, pl.MemRef("wv_acc"), pl.Mem.Acc, pl.TileView(compact=pl.CompactMode.normal)] = pl.create_tile([ROWS, 256], dtype=pl.FP32, target_memory=pl.Mem.Acc, compact=True)
                    acc = pl.set_validshape(acc_raw, pl.min(am, ROWS), 256)
                # Prefetch three K=256 L1 tiles. Each feeds two alternating K=128
                # L0 banks. Only signal reuse when another iteration owns the slot.
                for tick in pl.range(19):
                    if tick < 16:
                        write = tick % 3
                        if tick >= 3:
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, write, core_type=pl.KernelType.AIC)
                        k = tick * 256
                        b_in: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[write], pl.Mem.Mat] = pl.load(weight, [col, k], [256, 256], target_memory=pl.Mem.Mat)
                        pl.tile.set_validshape(b_in, 256, 256)
                        a_in: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[write], pl.Mem.Mat] = pl.load(x, [row, group * 4096 + k], [ROWS, 256], valid_shape=[live, 256], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NORMAL_FIRST_VICTIM)
                        pl.tile.set_validshape(a_in, ROWS, 256)
                        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, write, core_type=pl.KernelType.AIC)
                    if tick >= 3:
                        step = tick - 3
                        read = step % 3
                        ks = step * 8
                        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
                        a_read: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[read], pl.Mem.Mat] = pl.tile.create([ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                        b_read: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[read], pl.Mem.Mat] = pl.tile.create([256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                        if not FULL:
                            a_read = pl.set_validshape(a_read, am, 256)
                        bt = pl.tile.transpose_view(b_read)
                        for half in pl.unroll(2):
                            bank = half
                            if step * 2 + half >= 2:
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                            left: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef("proj_left", slots=2)[bank], pl.Mem.Left] = pl.tile.extract(a_read, 0, half * 128, [ROWS, 128], target_memory=pl.Mem.Left)
                            right: pl.Tile[[128, 256], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[bank], pl.Mem.Right] = pl.tile.extract(bt, half * 128, 0, [128, 256], target_memory=pl.Mem.Right)
                            ls: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef("proj_ls", slots=2)[bank], pl.Mem.LeftScale] = pl.tile.extract(sa_read, 0, step * 8 + half * 4, [ROWS, 4], target_memory=pl.Mem.LeftScale)
                            rs: pl.Tile[[4, 256], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[bank], pl.Mem.RightScale] = pl.tile.extract(sb, ks + half * 4, 0, [4, 256], target_memory=pl.Mem.RightScale)
                            if half == 1 and step + 3 < 16:
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, read, core_type=pl.KernelType.AIC)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                            if step * 2 + half == 0:
                                if FULL:
                                    acc = pl.matmul_mx(left, ls, right, rs)
                                else:
                                    acc: pl.Tile[[ROWS, 256], pl.FP32, pl.MemRef("wv_acc"), pl.Mem.Acc, pl.TileView(valid_shape=[pl.min(am, ROWS), 256], compact=pl.CompactMode.normal)] = pl.matmul_mx(left, ls, right, rs)
                            else:
                                if FULL:
                                    acc = pl.matmul_mx_acc(acc, left, ls, right, rs)
                                else:
                                    acc: pl.Tile[[ROWS, 256], pl.FP32, pl.MemRef("wv_acc"), pl.Mem.Acc, pl.TileView(valid_shape=[pl.min(am, ROWS), 256], compact=pl.CompactMode.normal)] = pl.matmul_mx_acc(acc, left, ls, right, rs)
                            if step * 2 + half + 2 < 32:
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                        if step >= 13:
                            if row + ROWS >= active:
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 3, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 3, core_type=pl.KernelType.AIC)
                                start = (panel + read) % 32 * 256
                                ob_start: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[read], pl.Mem.Mat] = pl.load(wo, [panel * 160, start], [160, 256], target_memory=pl.Mem.Mat)
                                pl.tile.set_validshape(ob_start, 160, 256)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
                # The previous panel owns the mailbox until both consumers finish reading.
                if row > 0 or panel != worker:
                    pl.system.wait_intra_block(2, pipe=pl.PipeType.FIX)
                    pl.system.wait_intra_block(18, pipe=pl.PipeType.FIX)
                if FULL:
                    frag0 = pl.tile.slice(acc, [ROWS, 128], [0, 0])
                    pl.tpush_to_aiv(frag0, split=0, dst=mailbox, aiv_subblockid=0)
                    pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                    frag1 = pl.tile.slice(acc, [ROWS, 128], [0, 128])
                    pl.tpush_to_aiv(frag1, split=0, dst=mailbox, aiv_subblockid=1)
                    pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                else:
                    pl.tile.set_validshape(acc, am, 256)
                    if ROWS >= 16:
                        if am == 16:
                            src_16: pl.Tile[[16, 256], pl.FP32, pl.MemRef("wv_acc"), pl.Mem.Acc] = pl.tile.create([16, 256], pl.FP32, target_memory=pl.Mem.Acc)
                            dst_16: pl.Tile[[16, 128], pl.BF16, pl.MemRef("projection_ub"), pl.Mem.Vec] = pl.tile.create([16, 128], pl.BF16, target_memory=pl.Mem.Vec)
                            frag_16 = pl.tile.slice(src_16, [16, 128], [0, 0])
                            pl.tpush_to_aiv(frag_16, split=0, dst=dst_16, aiv_subblockid=0)
                            pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                            frag_16 = pl.tile.slice(src_16, [16, 128], [0, 128])
                            pl.tpush_to_aiv(frag_16, split=0, dst=dst_16, aiv_subblockid=1)
                            pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                    if ROWS >= 32:
                        if am == 32:
                            src_32: pl.Tile[[32, 256], pl.FP32, pl.MemRef("wv_acc"), pl.Mem.Acc] = pl.tile.create([32, 256], pl.FP32, target_memory=pl.Mem.Acc)
                            dst_32: pl.Tile[[32, 128], pl.BF16, pl.MemRef("projection_ub"), pl.Mem.Vec] = pl.tile.create([32, 128], pl.BF16, target_memory=pl.Mem.Vec)
                            frag_32 = pl.tile.slice(src_32, [32, 128], [0, 0])
                            pl.tpush_to_aiv(frag_32, split=0, dst=dst_32, aiv_subblockid=0)
                            pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                            frag_32 = pl.tile.slice(src_32, [32, 128], [0, 128])
                            pl.tpush_to_aiv(frag_32, split=0, dst=dst_32, aiv_subblockid=1)
                            pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                    if ROWS >= 48:
                        if am == 48:
                            src_48: pl.Tile[[48, 256], pl.FP32, pl.MemRef("wv_acc"), pl.Mem.Acc] = pl.tile.create([48, 256], pl.FP32, target_memory=pl.Mem.Acc)
                            dst_48: pl.Tile[[48, 128], pl.BF16, pl.MemRef("projection_ub"), pl.Mem.Vec] = pl.tile.create([48, 128], pl.BF16, target_memory=pl.Mem.Vec)
                            frag_48 = pl.tile.slice(src_48, [48, 128], [0, 0])
                            pl.tpush_to_aiv(frag_48, split=0, dst=dst_48, aiv_subblockid=0)
                            pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                            frag_48 = pl.tile.slice(src_48, [48, 128], [0, 128])
                            pl.tpush_to_aiv(frag_48, split=0, dst=dst_48, aiv_subblockid=1)
                            pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                    if ROWS >= 64:
                        if am == 64:
                            src_64: pl.Tile[[64, 256], pl.FP32, pl.MemRef("wv_acc"), pl.Mem.Acc] = pl.tile.create([64, 256], pl.FP32, target_memory=pl.Mem.Acc)
                            dst_64: pl.Tile[[64, 128], pl.BF16, pl.MemRef("projection_ub"), pl.Mem.Vec] = pl.tile.create([64, 128], pl.BF16, target_memory=pl.Mem.Vec)
                            frag_64 = pl.tile.slice(src_64, [64, 128], [0, 0])
                            pl.tpush_to_aiv(frag_64, split=0, dst=dst_64, aiv_subblockid=0)
                            pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                            frag_64 = pl.tile.slice(src_64, [64, 128], [0, 128])
                            pl.tpush_to_aiv(frag_64, split=0, dst=dst_64, aiv_subblockid=1)
                            pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                    if ROWS >= 80:
                        if am == 80:
                            src_80: pl.Tile[[80, 256], pl.FP32, pl.MemRef("wv_acc"), pl.Mem.Acc] = pl.tile.create([80, 256], pl.FP32, target_memory=pl.Mem.Acc)
                            dst_80: pl.Tile[[80, 128], pl.BF16, pl.MemRef("projection_ub"), pl.Mem.Vec] = pl.tile.create([80, 128], pl.BF16, target_memory=pl.Mem.Vec)
                            frag_80 = pl.tile.slice(src_80, [80, 128], [0, 0])
                            pl.tpush_to_aiv(frag_80, split=0, dst=dst_80, aiv_subblockid=0)
                            pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                            frag_80 = pl.tile.slice(src_80, [80, 128], [0, 128])
                            pl.tpush_to_aiv(frag_80, split=0, dst=dst_80, aiv_subblockid=1)
                            pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                    if ROWS >= 96:
                        if am == 96:
                            src_96: pl.Tile[[96, 256], pl.FP32, pl.MemRef("wv_acc"), pl.Mem.Acc] = pl.tile.create([96, 256], pl.FP32, target_memory=pl.Mem.Acc)
                            dst_96: pl.Tile[[96, 128], pl.BF16, pl.MemRef("projection_ub"), pl.Mem.Vec] = pl.tile.create([96, 128], pl.BF16, target_memory=pl.Mem.Vec)
                            frag_96 = pl.tile.slice(src_96, [96, 128], [0, 0])
                            pl.tpush_to_aiv(frag_96, split=0, dst=dst_96, aiv_subblockid=0)
                            pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                            frag_96 = pl.tile.slice(src_96, [96, 128], [0, 128])
                            pl.tpush_to_aiv(frag_96, split=0, dst=dst_96, aiv_subblockid=1)
                            pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                    if ROWS >= 112:
                        if am == 112:
                            src_112: pl.Tile[[112, 256], pl.FP32, pl.MemRef("wv_acc"), pl.Mem.Acc] = pl.tile.create([112, 256], pl.FP32, target_memory=pl.Mem.Acc)
                            dst_112: pl.Tile[[112, 128], pl.BF16, pl.MemRef("projection_ub"), pl.Mem.Vec] = pl.tile.create([112, 128], pl.BF16, target_memory=pl.Mem.Vec)
                            frag_112 = pl.tile.slice(src_112, [112, 128], [0, 0])
                            pl.tpush_to_aiv(frag_112, split=0, dst=dst_112, aiv_subblockid=0)
                            pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                            frag_112 = pl.tile.slice(src_112, [112, 128], [0, 128])
                            pl.tpush_to_aiv(frag_112, split=0, dst=dst_112, aiv_subblockid=1)
                            pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                    if ROWS >= 128:
                        if am == 128:
                            src_128: pl.Tile[[128, 256], pl.FP32, pl.MemRef("wv_acc"), pl.Mem.Acc] = pl.tile.create([128, 256], pl.FP32, target_memory=pl.Mem.Acc)
                            dst_128: pl.Tile[[128, 128], pl.BF16, pl.MemRef("projection_ub"), pl.Mem.Vec] = pl.tile.create([128, 128], pl.BF16, target_memory=pl.Mem.Vec)
                            frag_128 = pl.tile.slice(src_128, [128, 128], [0, 0])
                            pl.tpush_to_aiv(frag_128, split=0, dst=dst_128, aiv_subblockid=0)
                            pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                            frag_128 = pl.tile.slice(src_128, [128, 128], [0, 128])
                            pl.tpush_to_aiv(frag_128, split=0, dst=dst_128, aiv_subblockid=1)
                            pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                    if ROWS >= 144:
                        if am == 144:
                            src_144: pl.Tile[[144, 256], pl.FP32, pl.MemRef("wv_acc"), pl.Mem.Acc] = pl.tile.create([144, 256], pl.FP32, target_memory=pl.Mem.Acc)
                            dst_144: pl.Tile[[144, 128], pl.BF16, pl.MemRef("projection_ub"), pl.Mem.Vec] = pl.tile.create([144, 128], pl.BF16, target_memory=pl.Mem.Vec)
                            frag_144 = pl.tile.slice(src_144, [144, 128], [0, 0])
                            pl.tpush_to_aiv(frag_144, split=0, dst=dst_144, aiv_subblockid=0)
                            pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                            frag_144 = pl.tile.slice(src_144, [144, 128], [0, 128])
                            pl.tpush_to_aiv(frag_144, split=0, dst=dst_144, aiv_subblockid=1)
                            pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                    if ROWS >= 160:
                        if am == 160:
                            src_160: pl.Tile[[160, 256], pl.FP32, pl.MemRef("wv_acc"), pl.Mem.Acc] = pl.tile.create([160, 256], pl.FP32, target_memory=pl.Mem.Acc)
                            dst_160: pl.Tile[[160, 128], pl.BF16, pl.MemRef("projection_ub"), pl.Mem.Vec] = pl.tile.create([160, 128], pl.BF16, target_memory=pl.Mem.Vec)
                            frag_160 = pl.tile.slice(src_160, [160, 128], [0, 0])
                            pl.tpush_to_aiv(frag_160, split=0, dst=dst_160, aiv_subblockid=0)
                            pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                            frag_160 = pl.tile.slice(src_160, [160, 128], [0, 128])
                            pl.tpush_to_aiv(frag_160, split=0, dst=dst_160, aiv_subblockid=1)
                            pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                    if ROWS >= 176:
                        if am == 176:
                            src_176: pl.Tile[[176, 256], pl.FP32, pl.MemRef("wv_acc"), pl.Mem.Acc] = pl.tile.create([176, 256], pl.FP32, target_memory=pl.Mem.Acc)
                            dst_176: pl.Tile[[176, 128], pl.BF16, pl.MemRef("projection_ub"), pl.Mem.Vec] = pl.tile.create([176, 128], pl.BF16, target_memory=pl.Mem.Vec)
                            frag_176 = pl.tile.slice(src_176, [176, 128], [0, 0])
                            pl.tpush_to_aiv(frag_176, split=0, dst=dst_176, aiv_subblockid=0)
                            pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                            frag_176 = pl.tile.slice(src_176, [176, 128], [0, 128])
                            pl.tpush_to_aiv(frag_176, split=0, dst=dst_176, aiv_subblockid=1)
                            pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                    if ROWS >= 192:
                        if am == 192:
                            src_192: pl.Tile[[192, 256], pl.FP32, pl.MemRef("wv_acc"), pl.Mem.Acc] = pl.tile.create([192, 256], pl.FP32, target_memory=pl.Mem.Acc)
                            dst_192: pl.Tile[[192, 128], pl.BF16, pl.MemRef("projection_ub"), pl.Mem.Vec] = pl.tile.create([192, 128], pl.BF16, target_memory=pl.Mem.Vec)
                            frag_192 = pl.tile.slice(src_192, [192, 128], [0, 0])
                            pl.tpush_to_aiv(frag_192, split=0, dst=dst_192, aiv_subblockid=0)
                            pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                            frag_192 = pl.tile.slice(src_192, [192, 128], [0, 128])
                            pl.tpush_to_aiv(frag_192, split=0, dst=dst_192, aiv_subblockid=1)
                            pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                    if ROWS >= 208:
                        if am == 208:
                            src_208: pl.Tile[[208, 256], pl.FP32, pl.MemRef("wv_acc"), pl.Mem.Acc] = pl.tile.create([208, 256], pl.FP32, target_memory=pl.Mem.Acc)
                            dst_208: pl.Tile[[208, 128], pl.BF16, pl.MemRef("projection_ub"), pl.Mem.Vec] = pl.tile.create([208, 128], pl.BF16, target_memory=pl.Mem.Vec)
                            frag_208 = pl.tile.slice(src_208, [208, 128], [0, 0])
                            pl.tpush_to_aiv(frag_208, split=0, dst=dst_208, aiv_subblockid=0)
                            pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                            frag_208 = pl.tile.slice(src_208, [208, 128], [0, 128])
                            pl.tpush_to_aiv(frag_208, split=0, dst=dst_208, aiv_subblockid=1)
                            pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                    if ROWS >= 224:
                        if am == 224:
                            src_224: pl.Tile[[224, 256], pl.FP32, pl.MemRef("wv_acc"), pl.Mem.Acc] = pl.tile.create([224, 256], pl.FP32, target_memory=pl.Mem.Acc)
                            dst_224: pl.Tile[[224, 128], pl.BF16, pl.MemRef("projection_ub"), pl.Mem.Vec] = pl.tile.create([224, 128], pl.BF16, target_memory=pl.Mem.Vec)
                            frag_224 = pl.tile.slice(src_224, [224, 128], [0, 0])
                            pl.tpush_to_aiv(frag_224, split=0, dst=dst_224, aiv_subblockid=0)
                            pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                            frag_224 = pl.tile.slice(src_224, [224, 128], [0, 128])
                            pl.tpush_to_aiv(frag_224, split=0, dst=dst_224, aiv_subblockid=1)
                            pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                    if ROWS >= 240:
                        if am == 240:
                            src_240: pl.Tile[[240, 256], pl.FP32, pl.MemRef("wv_acc"), pl.Mem.Acc] = pl.tile.create([240, 256], pl.FP32, target_memory=pl.Mem.Acc)
                            dst_240: pl.Tile[[240, 128], pl.BF16, pl.MemRef("projection_ub"), pl.Mem.Vec] = pl.tile.create([240, 128], pl.BF16, target_memory=pl.Mem.Vec)
                            frag_240 = pl.tile.slice(src_240, [240, 128], [0, 0])
                            pl.tpush_to_aiv(frag_240, split=0, dst=dst_240, aiv_subblockid=0)
                            pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                            frag_240 = pl.tile.slice(src_240, [240, 128], [0, 128])
                            pl.tpush_to_aiv(frag_240, split=0, dst=dst_240, aiv_subblockid=1)
                            pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                    if ROWS >= 256:
                        if am == 256:
                            src_256: pl.Tile[[256, 256], pl.FP32, pl.MemRef("wv_acc"), pl.Mem.Acc] = pl.tile.create([256, 256], pl.FP32, target_memory=pl.Mem.Acc)
                            dst_256: pl.Tile[[256, 128], pl.BF16, pl.MemRef("projection_ub"), pl.Mem.Vec] = pl.tile.create([256, 128], pl.BF16, target_memory=pl.Mem.Vec)
                            frag_256 = pl.tile.slice(src_256, [256, 128], [0, 0])
                            pl.tpush_to_aiv(frag_256, split=0, dst=dst_256, aiv_subblockid=0)
                            pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                            frag_256 = pl.tile.slice(src_256, [256, 128], [0, 128])
                            pl.tpush_to_aiv(frag_256, split=0, dst=dst_256, aiv_subblockid=1)
                            pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 5, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 5, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 5, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 5, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 5, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 5, core_type=pl.KernelType.AIC)

    if fused or not run_wv:
        for panel in pl.range(worker, WORKERS, pl.tile.get_block_num()):
            col = panel * 160
            # Alias the loaded int16 ob_pairs as a logical E8M0 scale tile in the same L1 slot.
            ob_pairs: pl.Tile[[128, 160], pl.INT16, pl.MemRef("weight_pairs"), pl.Mem.Mat] = pl.load(
                wos, [0, col], [128, 160], target_memory=pl.Mem.Mat
            )
            pl.tile.set_validshape(ob_pairs, 128, 160)
            if fused:
                if active > OB_ROWS:
                    pl.system.wait_intra_block(9, pipe=pl.PipeType.MTE2)
                    pl.system.wait_intra_block(25, pipe=pl.PipeType.MTE2)
                else:
                    pl.system.wait_intra_block(10, pipe=pl.PipeType.MTE2)
                    pl.system.wait_intra_block(26, pipe=pl.PipeType.MTE2)
            ob_sb: pl.Tile[[256, 160], pl.FP8E8M0, pl.MemRef("weight_pairs"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([256, 160], pl.FP8E8M0, target_memory=pl.Mem.Mat)
            for row in pl.range(0, active, OB_ROWS):
                band = pl.tensor.view(ms, [OB_ROWS // 16, 4096], offsets=[row // 16, 0])
                obs = pl.tensor.view(band, [OB_ROWS, 256], layout=pl.MX_A_ZZ)
                if FULL:
                    live = OB_ROWS
                else:
                    live = pl.min(OB_ROWS, active - row)
                ob_sa_read: pl.Tile[[OB_ROWS, 256], pl.FP8E8M0, pl.MemRef("x_pairs"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.load(obs, [0, 0], [OB_ROWS, 256], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NORMAL_FIRST_VICTIM)
                if FULL:
                    ob_acc = pl.create_tile([OB_ROWS, 160], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                else:
                    ob_acc_raw: pl.Tile[[OB_ROWS, 160], pl.FP32, pl.MemRef("wv_acc"), pl.Mem.Acc, pl.TileView(compact=pl.CompactMode.normal)] = pl.create_tile([OB_ROWS, 160], dtype=pl.FP32, target_memory=pl.Mem.Acc, compact=True)
                    ob_acc = pl.set_validshape(ob_acc_raw, pl.min((live + 15) // 16 * 16, OB_ROWS), 160)
                # Keep the longer O-B loop rolled to limit scalar register pressure.
                if row > 0:
                    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 4, core_type=pl.KernelType.AIC)
                    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 4, core_type=pl.KernelType.AIC)
                if FULL:
                    ticks = 34
                else:
                    ticks = 35
                for tick in pl.range(ticks):
                    if tick < 32 and (row == 0 or tick >= 3):
                        write = (row // OB_ROWS * 32 + tick) % 3
                        if tick >= 3:
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, write, core_type=pl.KernelType.AIC)
                        if fused:
                            k = (panel * 256 + tick * 256) % 8192
                        else:
                            k = tick * 256
                        if FULL:
                            # A contiguous 256 x 256 panel occupies 16,384
                            # groups of four bytes in the MX transfer view.
                            pl.static_assert(OB_ROWS == 256, "expected a full O-B panel")
                            ob_a_in_band = pl.tensor.view(mid, [OB_ROWS, 8192], offsets=[row, 0])
                            ob_a_in_flat = pl.tensor.view(ob_a_in_band, [524288, 4], layout=pl.MX_A_ZZ)
                            ob_a_in_nz: pl.Tile[[16384, 4], pl.FP8E8M0, pl.MemRef("proj_a", slots=3)[write], pl.Mem.Mat] = pl.load(ob_a_in_flat, [k * 64, 0], [16384, 4], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NORMAL_FIRST_VICTIM)
                        else:
                            ob_a_in: pl.Tile[[OB_ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[write], pl.Mem.Mat] = pl.load(mid, [row, k], [OB_ROWS, 256], valid_shape=[live, 256], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NORMAL_FIRST_VICTIM)
                            pl.tile.set_validshape(ob_a_in, OB_ROWS, 256)
                        if row > 0 or tick >= 3:
                            ob_b_in: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[write], pl.Mem.Mat] = pl.load(wo, [col, k], [160, 256], target_memory=pl.Mem.Mat)
                            pl.tile.set_validshape(ob_b_in, 160, 256)
                        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, write, core_type=pl.KernelType.AIC)
                    if tick >= 3:
                        step = tick - 3
                        read = (row // OB_ROWS * 32 + step) % 3
                        if fused:
                            ks = (panel * 8 + step * 8) % 256
                        else:
                            ks = step * 8
                        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
                        ob_a_read: pl.Tile[[OB_ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[read], pl.Mem.Mat] = pl.tile.create([OB_ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                        ob_b_read: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[read], pl.Mem.Mat] = pl.tile.create([160, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                        if not FULL:
                            ob_a_read = pl.set_validshape(ob_a_read, (live + 15) // 16 * 16, 256)
                        ob_bt = pl.tile.transpose_view(ob_b_read)
                        for half in pl.unroll(2):
                            bank = half
                            if step * 2 + half >= 2:
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                            ob_right: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[bank], pl.Mem.Right] = pl.tile.extract(ob_bt, half * 128, 0, [128, 160], target_memory=pl.Mem.Right)
                            ob_rs: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[bank], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + half * 4, 0, [4, 160], target_memory=pl.Mem.RightScale)
                            ob_left: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef("proj_left", slots=2)[bank], pl.Mem.Left] = pl.tile.extract(ob_a_read, 0, half * 128, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                            ob_ls: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef("proj_ls", slots=2)[bank], pl.Mem.LeftScale] = pl.tile.extract(ob_sa_read, 0, ks + half * 4, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                            if half == 1 and step + 3 < 32:
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, read, core_type=pl.KernelType.AIC)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                            if FULL:
                                if step * 2 + half == 0:
                                    ob_acc = pl.matmul_mx(ob_left, ob_ls, ob_right, ob_rs, acc_phase=pl.AccPhase.Partial)
                                else:
                                    ob_acc = pl.matmul_mx_acc(ob_acc, ob_left, ob_ls, ob_right, ob_rs, acc_phase=pl.AccPhase.Partial)
                            else:
                                if step * 2 + half == 0:
                                    ob_acc = pl.matmul_mx(ob_left, ob_ls, ob_right, ob_rs)
                                else:
                                    ob_acc = pl.matmul_mx_acc(ob_acc, ob_left, ob_ls, ob_right, ob_rs)
                            if step * 2 + half + 2 < 64:
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                        if step == 29 and row == 0 and OB_ROWS < active:
                            pl.system.wait_intra_block(10, pipe=pl.PipeType.MTE2)
                            pl.system.wait_intra_block(26, pipe=pl.PipeType.MTE2)
                        if step >= 29 and row + OB_ROWS < active:
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 3, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 3, core_type=pl.KernelType.AIC)
                            next_k2 = (panel + step - 29) % 32 * 256
                            if FULL:
                                ob_next_a_band = pl.tensor.view(mid, [OB_ROWS, 8192], offsets=[row + OB_ROWS, 0])
                                ob_next_a_flat = pl.tensor.view(ob_next_a_band, [524288, 4], layout=pl.MX_A_ZZ)
                                ob_next_a_nz: pl.Tile[[16384, 4], pl.FP8E8M0, pl.MemRef("proj_a", slots=3)[read], pl.Mem.Mat] = pl.load(ob_next_a_flat, [next_k2 * 64, 0], [16384, 4], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NORMAL_FIRST_VICTIM)
                            else:
                                ob_next_a: pl.Tile[[OB_ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[read], pl.Mem.Mat] = pl.load(mid, [row + OB_ROWS, next_k2], [OB_ROWS, 256], valid_shape=[pl.min(OB_ROWS, active - row - OB_ROWS), 256], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NORMAL_FIRST_VICTIM)
                                pl.tile.set_validshape(ob_next_a, OB_ROWS, 256)
                            ob_next_b: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[read], pl.Mem.Mat] = pl.load(wo, [col, next_k2], [160, 256], target_memory=pl.Mem.Mat)
                            pl.tile.set_validshape(ob_next_b, 160, 256)
                            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
                if FULL:
                    # The last K pair hands each column fragment to FIX independently.
                    step = 31
                    read = (row // OB_ROWS * 32 + step) % 3
                    if fused:
                        ks = (panel * 8 + step * 8) % 256
                    else:
                        ks = step * 8
                    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
                    ob_a_read: pl.Tile[[OB_ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[read], pl.Mem.Mat] = pl.tile.create([OB_ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                    ob_b_read: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[read], pl.Mem.Mat] = pl.tile.create([160, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                    ob_bt = pl.tile.transpose_view(ob_b_read)
                    # Split only the last output panel.
                    if row + OB_ROWS < active:
                        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                        wide_right0: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(ob_bt, 0 * 128, 0, [128, 160], target_memory=pl.Mem.Right)
                        wide_rs0: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 0 * 4, 0, [4, 160], target_memory=pl.Mem.RightScale)
                        wide_left0: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef("proj_left", slots=2)[0], pl.Mem.Left] = pl.tile.extract(ob_a_read, 0, 0 * 128, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                        wide_ls0: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef("proj_ls", slots=2)[0], pl.Mem.LeftScale] = pl.tile.extract(ob_sa_read, 0, ks + 0 * 4, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                        ob_end = pl.matmul_mx_acc(ob_acc, wide_left0, wide_ls0, wide_right0, wide_rs0, acc_phase=pl.AccPhase.Partial)
                        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                        wide_right1: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(ob_bt, 1 * 128, 0, [128, 160], target_memory=pl.Mem.Right)
                        wide_rs1: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 1 * 4, 0, [4, 160], target_memory=pl.Mem.RightScale)
                        wide_left1: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef("proj_left", slots=2)[1], pl.Mem.Left] = pl.tile.extract(ob_a_read, 0, 1 * 128, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                        wide_ls1: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef("proj_ls", slots=2)[1], pl.Mem.LeftScale] = pl.tile.extract(ob_sa_read, 0, ks + 1 * 4, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                        ob_out = pl.matmul_mx_acc(ob_end, wide_left1, wide_ls1, wide_right1, wide_rs1, acc_phase=pl.AccPhase.Final)
                        y = pl.store(ob_out, [row, col], y, st_phase=pl.STPhase.Final)
                    else:
                        # Adjacent 160-column panels begin 64 bytes apart modulo 128 bytes.
                        if panel % 2 == 0:
                            ob_frag0_n64 = pl.tile.slice(ob_acc, [OB_ROWS, 64], [0, 0])
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                            ob_right0_n64: pl.Tile[[128, 64], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(ob_bt, 0 * 128, 0, [128, 64], target_memory=pl.Mem.Right)
                            ob_rs0_n64: pl.Tile[[4, 64], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 0 * 4, 0, [4, 64], target_memory=pl.Mem.RightScale)
                            ob_left0_n64: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef("proj_left", slots=2)[0], pl.Mem.Left] = pl.tile.extract(ob_a_read, 0, 0 * 128, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                            ob_ls0_n64: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef("proj_ls", slots=2)[0], pl.Mem.LeftScale] = pl.tile.extract(ob_sa_read, 0, ks + 0 * 4, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            ob_frag0_n64 = pl.matmul_mx_acc(ob_frag0_n64, ob_left0_n64, ob_ls0_n64, ob_right0_n64, ob_rs0_n64, acc_phase=pl.AccPhase.Partial)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                            ob_right1_n64: pl.Tile[[128, 64], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(ob_bt, 1 * 128, 0, [128, 64], target_memory=pl.Mem.Right)
                            ob_rs1_n64: pl.Tile[[4, 64], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 1 * 4, 0, [4, 64], target_memory=pl.Mem.RightScale)
                            ob_left1_n64: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef("proj_left", slots=2)[1], pl.Mem.Left] = pl.tile.extract(ob_a_read, 0, 1 * 128, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                            ob_ls1_n64: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef("proj_ls", slots=2)[1], pl.Mem.LeftScale] = pl.tile.extract(ob_sa_read, 0, ks + 1 * 4, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            ob_frag0_n64 = pl.matmul_mx_acc(ob_frag0_n64, ob_left1_n64, ob_ls1_n64, ob_right1_n64, ob_rs1_n64, acc_phase=pl.AccPhase.Final)
                            y = pl.store(ob_frag0_n64, [row, col + 0], y, st_phase=pl.STPhase.Final)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                            ob_frag1_n64 = pl.tile.slice(ob_acc, [OB_ROWS, 160 - 64], [0, 64])
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                            ob_right0_n64: pl.Tile[[128, 160 - 64], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(ob_bt, 0 * 128, 64, [128, 160 - 64], target_memory=pl.Mem.Right)
                            ob_rs0_n64: pl.Tile[[4, 160 - 64], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 0 * 4, 64, [4, 160 - 64], target_memory=pl.Mem.RightScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            ob_frag1_n64 = pl.matmul_mx_acc(ob_frag1_n64, ob_left0_n64, ob_ls0_n64, ob_right0_n64, ob_rs0_n64, acc_phase=pl.AccPhase.Partial)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                            ob_right1_n64: pl.Tile[[128, 160 - 64], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(ob_bt, 1 * 128, 64, [128, 160 - 64], target_memory=pl.Mem.Right)
                            ob_rs1_n64: pl.Tile[[4, 160 - 64], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 1 * 4, 64, [4, 160 - 64], target_memory=pl.Mem.RightScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            ob_frag1_n64 = pl.matmul_mx_acc(ob_frag1_n64, ob_left1_n64, ob_ls1_n64, ob_right1_n64, ob_rs1_n64, acc_phase=pl.AccPhase.Final)
                            y = pl.store(ob_frag1_n64, [row, col + 64], y, st_phase=pl.STPhase.Final)
                        else:
                            ob_frag0_n96 = pl.tile.slice(ob_acc, [OB_ROWS, 96], [0, 0])
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                            ob_right0_n96: pl.Tile[[128, 96], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(ob_bt, 0 * 128, 0, [128, 96], target_memory=pl.Mem.Right)
                            ob_rs0_n96: pl.Tile[[4, 96], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 0 * 4, 0, [4, 96], target_memory=pl.Mem.RightScale)
                            ob_left0_n96: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef("proj_left", slots=2)[0], pl.Mem.Left] = pl.tile.extract(ob_a_read, 0, 0 * 128, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                            ob_ls0_n96: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef("proj_ls", slots=2)[0], pl.Mem.LeftScale] = pl.tile.extract(ob_sa_read, 0, ks + 0 * 4, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            ob_frag0_n96 = pl.matmul_mx_acc(ob_frag0_n96, ob_left0_n96, ob_ls0_n96, ob_right0_n96, ob_rs0_n96, acc_phase=pl.AccPhase.Partial)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                            ob_right1_n96: pl.Tile[[128, 96], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(ob_bt, 1 * 128, 0, [128, 96], target_memory=pl.Mem.Right)
                            ob_rs1_n96: pl.Tile[[4, 96], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 1 * 4, 0, [4, 96], target_memory=pl.Mem.RightScale)
                            ob_left1_n96: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef("proj_left", slots=2)[1], pl.Mem.Left] = pl.tile.extract(ob_a_read, 0, 1 * 128, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                            ob_ls1_n96: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef("proj_ls", slots=2)[1], pl.Mem.LeftScale] = pl.tile.extract(ob_sa_read, 0, ks + 1 * 4, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            ob_frag0_n96 = pl.matmul_mx_acc(ob_frag0_n96, ob_left1_n96, ob_ls1_n96, ob_right1_n96, ob_rs1_n96, acc_phase=pl.AccPhase.Final)
                            y = pl.store(ob_frag0_n96, [row, col + 0], y, st_phase=pl.STPhase.Final)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                            ob_frag1_n96 = pl.tile.slice(ob_acc, [OB_ROWS, 160 - 96], [0, 96])
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                            ob_right0_n96: pl.Tile[[128, 160 - 96], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(ob_bt, 0 * 128, 96, [128, 160 - 96], target_memory=pl.Mem.Right)
                            ob_rs0_n96: pl.Tile[[4, 160 - 96], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 0 * 4, 96, [4, 160 - 96], target_memory=pl.Mem.RightScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            ob_frag1_n96 = pl.matmul_mx_acc(ob_frag1_n96, ob_left0_n96, ob_ls0_n96, ob_right0_n96, ob_rs0_n96, acc_phase=pl.AccPhase.Partial)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                            ob_right1_n96: pl.Tile[[128, 160 - 96], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(ob_bt, 1 * 128, 96, [128, 160 - 96], target_memory=pl.Mem.Right)
                            ob_rs1_n96: pl.Tile[[4, 160 - 96], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 1 * 4, 96, [4, 160 - 96], target_memory=pl.Mem.RightScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            ob_frag1_n96 = pl.matmul_mx_acc(ob_frag1_n96, ob_left1_n96, ob_ls1_n96, ob_right1_n96, ob_rs1_n96, acc_phase=pl.AccPhase.Final)
                            y = pl.store(ob_frag1_n96, [row, col + 96], y, st_phase=pl.STPhase.Final)
                    if step >= 29 and row + OB_ROWS < active:
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 3, core_type=pl.KernelType.AIC)
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 3, core_type=pl.KernelType.AIC)
                        next_k2 = (panel + step - 29) % 32 * 256
                        ob_next_a_band = pl.tensor.view(mid, [OB_ROWS, 8192], offsets=[row + OB_ROWS, 0])
                        ob_next_a_flat = pl.tensor.view(ob_next_a_band, [524288, 4], layout=pl.MX_A_ZZ)
                        ob_next_a_nz: pl.Tile[[16384, 4], pl.FP8E8M0, pl.MemRef("proj_a", slots=3)[read], pl.Mem.Mat] = pl.load(ob_next_a_flat, [next_k2 * 64, 0], [16384, 4], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NORMAL_FIRST_VICTIM)
                        ob_next_b: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[read], pl.Mem.Mat] = pl.load(wo, [col, next_k2], [160, 256], target_memory=pl.Mem.Mat)
                        pl.tile.set_validshape(ob_next_b, 160, 256)
                        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
                else:
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
                    valid = pl.set_validshape(ob_acc, live, 160)
                    y = pl.store(valid, [row, col], y)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 5, core_type=pl.KernelType.AIC)
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 5, core_type=pl.KernelType.AIC)
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 5, core_type=pl.KernelType.AIC)
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 5, core_type=pl.KernelType.AIC)
                    pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 5, core_type=pl.KernelType.AIC)
                    pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 5, core_type=pl.KernelType.AIC)
        # Publish the last GM store to both vector lanes of this worker.
        pl.system.set_intra_block(12, pipe=pl.PipeType.FIX)
        pl.system.set_intra_block(28, pipe=pl.PipeType.FIX)
        # Drain PIPE_FIX stores to GM before AIC kernel exit.
        pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.S, 0, core_type=pl.KernelType.AIC)
        pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.S, 0, core_type=pl.KernelType.AIC)
    return mid, ms, y


@pl.jit.incore(level=pl.Level.AIV)
def o_proj_fused_tail_vector(
    mid: pl.InOut[pl.Tensor],
    ms: pl.InOut[pl.Tensor],
    active: pl.Scalar[pl.INDEX],
    fused: pl.constexpr,
    ROWS: pl.constexpr,
    OB_ROWS: pl.constexpr,
    FULL: pl.constexpr,
):
    pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
    worker = pl.tile.get_block_idx()
    lane = pl.tile.get_subblock_idx()
    # FIX addresses peer UB directly. Keep every vector buffer inside
    # one allocation so the mailbox starts at the same base on both cores.
    pool = pl.tile.create([1, ROWS * 198], pl.BF16, target_memory=pl.Mem.Vec)
    mailbox = pl.tile.reshape(pl.tile.slice(pool, [1, ROWS * 128], [0, 0]), [ROWS, 128])
    raw_q = pl.tile.slice(pool, [1, ROWS * 64], [0, ROWS * 128])
    raw_s = pl.tile.slice(pool, [1, ROWS * 2], [0, ROWS * 192])
    raw_c = pl.tile.slice(pool, [1, ROWS * 4], [0, ROWS * 194])
    quant = pl.tile.reinterpret_view(raw_q, pl.INT8, shape=[ROWS * 128])
    pairs = pl.tile.reinterpret_view(raw_s, pl.UINT16, shape=[ROWS * 2])
    codes_tmp = pl.tile.reinterpret_view(raw_c, pl.UINT16, shape=[ROWS * 4])
    for panel in pl.range(worker, WORKERS, pl.tile.get_block_num()):
        for row in pl.range(0, active, ROWS):
            live = pl.min(ROWS, active - row)
            pl.system.wait_intra_block(1, pipe=pl.PipeType.V)
            pl.tile.mark_remote_written(mailbox)
            if FULL:
                # Each vector lane packs four NZ columns of 32 bytes.
                pl.static_assert(ROWS == 256, "expected a full Wv panel")
                q_nz: pl.Tile[[ROWS, 64], pl.BF16, pl.MemRef("tail_q_pack"), pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one)] = pl.tile.create([ROWS, 64], pl.BF16, target_memory=pl.Mem.Vec)
                q, codes = _quant_panel_nz(ROWS, mailbox, quant, pairs, codes_tmp, q_nz)
            else:
                q, codes = _quant_panel(ROWS, mailbox, live, quant, pairs, codes_tmp, True, False, 1)
            if row + ROWS < active or panel + pl.tile.get_block_num() < WORKERS:
                pl.system.set_intra_block(2, pipe=pl.PipeType.V)
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
            s_live = pl.set_validshape(codes, (live + 15) // 16, 64)
            if FULL:
                packed: pl.Tile[[4, 8224], pl.FP8E8M0, pl.MemRef("tail_q_pack"), pl.Mem.Vec] = pl.tile.create([4, 8224], pl.FP8E8M0, target_memory=pl.Mem.Vec)
                # Strip the 32-byte UB pad after each 8 KiB column.
                # The two lanes publish adjacent halves of a 64 KiB panel.
                band_data = pl.set_validshape(packed, 4, 8192)
                mid = pl.store(band_data, [row + panel * 8 + lane * 4, 0], mid)
            else:
                q_live = pl.set_validshape(q, live, 128)
                mid = pl.store(q_live, [row, panel * 256 + lane * 128], mid)
            ms = pl.store(s_live, [row // 16, panel * 128 + lane * 64], ms)
            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
            if row + ROWS == OB_ROWS and active > OB_ROWS:
                pl.system.syncall(core_type=pl.KernelType.AIV)
                pl.system.set_intra_block(9, pipe=pl.PipeType.MTE3)
    if fused:
        pl.system.syncall(core_type=pl.KernelType.AIV)
        pl.system.set_intra_block(10, pipe=pl.PipeType.MTE3)
    if fused:
        pl.system.wait_intra_block(12, pipe=pl.PipeType.V)
    return mid, ms


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def o_proj_fused_tail_group(
    x: pl.Tensor,
    xs: pl.Tensor,
    wv: pl.Tensor,
    wvs: pl.Tensor,
    wo: pl.Tensor,
    wos: pl.Tensor,
    mid: pl.InOut[pl.Tensor],
    ms: pl.InOut[pl.Tensor],
    active: pl.Scalar[pl.INDEX],
    y: pl.Out[pl.Tensor],
    fused: pl.constexpr,
    run_wv: pl.constexpr,
    ROWS: pl.constexpr,
    OB_ROWS: pl.constexpr,
    FULL: pl.constexpr,
):
    mid, ms, y = o_proj_fused_tail_cube(x, xs, wv, wvs, wo, wos, mid, ms, active, y, fused, run_wv, ROWS, OB_ROWS, FULL)
    mid, ms = o_proj_fused_tail_vector(mid, ms, active, fused, ROWS, OB_ROWS, FULL)
    return mid, ms, y


@pl.jit.inline(auto_scope=False)
def _tail_pipeline(
    x: pl.Tensor,
    xs: pl.Tensor,
    wv: pl.Tensor,
    wvs: pl.Tensor,
    mid: pl.Tensor,
    ms: pl.Tensor,
    active: pl.Scalar[pl.INDEX],
    wo: pl.Tensor,
    wos: pl.Tensor,
    y: pl.Tensor,
    fused: pl.constexpr,
    run_wv: pl.constexpr,
    deps: pl.Array[1, pl.TASK_ID],
    dep_count: pl.constexpr,
    ROWS: pl.constexpr,
    OB_ROWS: pl.constexpr,
    FULL: pl.constexpr,
):
    """Requantize grouped Wv panels and optionally consume them in the same mixed launch."""
    with pl.spmd(pl.system.available_cluster_count(), sync_start=fused, name_hint="o_proj_fused_tail",
                 deps=[deps[i] for i in range(dep_count)]) as ready:
        if run_wv:
            mid, ms, y = o_proj_fused_tail_group(
                x, xs,
                wv, wvs, wo, wos,
                mid, ms,
                active,
                y,
                fused, run_wv, ROWS, OB_ROWS, FULL,
            )
        else:
            mid, ms, y = o_proj_fused_tail_cube(
                x, xs,
                wv, wvs, wo, wos,
                mid, ms,
                active,
                y,
                fused, run_wv, ROWS, OB_ROWS, FULL,
            )
    return ready


@pl.jit.inline(auto_scope=False)
def _o_proj_prefill_cube(
    x: pl.Tensor,
    scale_storage: pl.Tensor,
    wv: pl.Tensor,
    wvs: pl.Tensor,
    wo: pl.Tensor,
    wos: pl.Tensor,
    mid: pl.InOut[pl.Tensor],
    ms: pl.InOut[pl.Tensor],
    active: pl.Scalar[pl.INDEX],
    y: pl.Out[pl.Tensor],
    fused: pl.constexpr,
    run_wv: pl.constexpr,
    ROWS: pl.constexpr,
    OB_ROWS: pl.constexpr,
):
    """Issue grouped Wv and O-B. FIX writes BF16 directly to the two vector lanes."""
    worker = pl.tile.get_block_idx()
    if run_wv:
        # Both AIVs must have entered this kernel before FIX can write their UB.
        pl.system.wait_intra_block(3, pipe=pl.PipeType.FIX)
        pl.system.wait_intra_block(19, pipe=pl.PipeType.FIX)
        xs = pl.tensor.view(scale_storage, [512, pl.tensor.dim(scale_storage, 0) // 512])
        weight = pl.tensor.view(wv, [LOCAL_O_WIDTH, 4096])
        scales = pl.tensor.view(wvs, [512, 1024])
        mailbox: pl.Tile[[ROWS, 128], pl.BF16, pl.MemRef("projection_ub"), pl.Mem.Vec] = pl.tile.create(
            [ROWS, 128], pl.BF16, target_memory=pl.Mem.Vec
        )
        for panel in pl.range(worker, WORKERS, pl.tile.get_block_num()):
            group = panel // 4
            col = panel * 256
            # ND int16 scale pairs land in L1 in the same byte order as MX_B_NN.
            pairs: pl.Tile[[64, 256], pl.INT16, pl.MemRef("weight_pairs"), pl.Mem.Mat] = pl.load(
                scales, [group * 64, panel % 4 * 256], [64, 256], target_memory=pl.Mem.Mat
            )
            pl.tile.set_validshape(pairs, 64, 256)
            sb: pl.Tile[[128, 256], pl.FP8E8M0, pl.MemRef("weight_pairs"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([128, 256], pl.FP8E8M0, target_memory=pl.Mem.Mat)
            pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1, core_type=pl.KernelType.AIC)
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2, core_type=pl.KernelType.AIC)
            for row in pl.range(0, active, ROWS):
                if (row // ROWS) % 2 == 0:
                    live = pl.min(ROWS, active - row)
                    if live <= 16:
                        tail_mailbox = pl.tile.slice(mailbox, [16, 128], [0, 0])
                        short_acc0 = pl.create_tile([16, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                        short_acc1 = pl.create_tile([16, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                        # Prefetch three K=256 L1 tiles. Each feeds two alternating K=128
                        # L0 banks. Only signal reuse when another iteration owns the slot.
                        for tick in pl.range(19):
                            if tick < 16:
                                write = (tick + (row // ROWS * 1)) % 3
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, write, core_type=pl.KernelType.AIC)
                                if tick == 0:
                                    # DeepInfer packs adjacent K32 exponents into one INT16.
                                    # ND-to-NZ of [K/64, M] produces the MX-A scale bytes in L1.
                                    xp: pl.Tile[[64, ROWS], pl.INT16, pl.MemRef("x_pairs0"), pl.Mem.Mat] = pl.load(
                                        xs, [group * 64, row], [64, ROWS], valid_shape=[64, live], target_memory=pl.Mem.Mat
                                    )
                                    pl.tile.set_validshape(xp, 64, ROWS)
                                k = tick * 256
                                a_in: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[write], pl.Mem.Mat] = pl.load(x, [row, group * 4096 + k], [ROWS, 256], valid_shape=[live, 256], target_memory=pl.Mem.Mat)
                                pl.tile.set_validshape(a_in, ROWS, 256)
                                b_in: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[write], pl.Mem.Mat] = pl.load(weight, [col, k], [256, 256], target_memory=pl.Mem.Mat)
                                pl.tile.set_validshape(b_in, 256, 256)
                                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, write, core_type=pl.KernelType.AIC)
                            if tick >= 3:
                                sa_read: pl.Tile[[ROWS, 128], pl.FP8E8M0, pl.MemRef("x_pairs0"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([ROWS, 128], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                                step = tick - 3
                                read = (step + (row // ROWS * 1)) % 3
                                ks = step * 8
                                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
                                a_read: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[read], pl.Mem.Mat] = pl.tile.create([ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                                b_read: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[read], pl.Mem.Mat] = pl.tile.create([256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                                bt = pl.tile.transpose_view(b_read)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                short_left0: pl.Tile[[16, 128], pl.FP8E4M3FN, pl.MemRef("wv_left0"), pl.Mem.Left] = pl.tile.extract(a_read, 0, 0, [16, 128], target_memory=pl.Mem.Left)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(bt, 0, 0, [128, 128], target_memory=pl.Mem.Right)
                                short_ls0: pl.Tile[[16, 4], pl.FP8E8M0, pl.MemRef("wv_ls0"), pl.Mem.LeftScale] = pl.tile.extract(sa_read, 0, step * 8 + 0, [16, 4], target_memory=pl.Mem.LeftScale)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 0, 0, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                if step == 0:
                                    short_acc0 = pl.matmul_mx(short_left0, short_ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                else:
                                    short_acc0 = pl.matmul_mx_acc(short_acc0, short_left0, short_ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                                short_left1: pl.Tile[[16, 128], pl.FP8E4M3FN, pl.MemRef("wv_left1"), pl.Mem.Left] = pl.tile.extract(a_read, 0, 128, [16, 128], target_memory=pl.Mem.Left)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(bt, 128, 0, [128, 128], target_memory=pl.Mem.Right)
                                short_ls1: pl.Tile[[16, 4], pl.FP8E8M0, pl.MemRef("wv_ls1"), pl.Mem.LeftScale] = pl.tile.extract(sa_read, 0, step * 8 + 4, [16, 4], target_memory=pl.Mem.LeftScale)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 4, 0, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                if step == 15:
                                    if row > 0 or panel != worker:
                                        pl.system.wait_intra_block(2, pipe=pl.PipeType.FIX)
                                    short_acc0 = pl.matmul_mx_acc(short_acc0, short_left1, short_ls1, right, rs, acc_phase=pl.AccPhase.Final)
                                    pl.tpush_to_aiv(short_acc0, split=0, dst=tail_mailbox, aiv_subblockid=0, st_phase=pl.STPhase.Final)
                                    pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                                else:
                                    short_acc0 = pl.matmul_mx_acc(short_acc0, short_left1, short_ls1, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(bt, 0, 128, [128, 128], target_memory=pl.Mem.Right)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 0, 128, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                if step == 0:
                                    short_acc1 = pl.matmul_mx(short_left0, short_ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                else:
                                    short_acc1 = pl.matmul_mx_acc(short_acc1, short_left0, short_ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(bt, 128, 128, [128, 128], target_memory=pl.Mem.Right)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 4, 128, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, read, core_type=pl.KernelType.AIC)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                if step == 15:
                                    if row > 0 or panel != worker:
                                        pl.system.wait_intra_block(18, pipe=pl.PipeType.FIX)
                                    short_acc1 = pl.matmul_mx_acc(short_acc1, short_left1, short_ls1, right, rs, acc_phase=pl.AccPhase.Final)
                                    pl.tpush_to_aiv(short_acc1, split=0, dst=tail_mailbox, aiv_subblockid=1, st_phase=pl.STPhase.Final)
                                    pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                                else:
                                    short_acc1 = pl.matmul_mx_acc(short_acc1, short_left1, short_ls1, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                    elif live <= 80:
                        mid_mailbox = pl.tile.slice(mailbox, [80, 128], [0, 0])
                        medium_acc0 = pl.create_tile([80, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                        medium_acc1 = pl.create_tile([80, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                        # Prefetch three K=256 L1 tiles. Each feeds two alternating K=128
                        # L0 banks. Only signal reuse when another iteration owns the slot.
                        for tick in pl.range(19):
                            if tick < 16:
                                write = (tick + (row // ROWS * 1)) % 3
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, write, core_type=pl.KernelType.AIC)
                                if tick == 0:
                                    # DeepInfer packs adjacent K32 exponents into one INT16.
                                    # ND-to-NZ of [K/64, M] produces the MX-A scale bytes in L1.
                                    xp: pl.Tile[[64, ROWS], pl.INT16, pl.MemRef("x_pairs0"), pl.Mem.Mat] = pl.load(
                                        xs, [group * 64, row], [64, ROWS], valid_shape=[64, live], target_memory=pl.Mem.Mat
                                    )
                                    pl.tile.set_validshape(xp, 64, ROWS)
                                k = tick * 256
                                a_in: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[write], pl.Mem.Mat] = pl.load(x, [row, group * 4096 + k], [ROWS, 256], valid_shape=[live, 256], target_memory=pl.Mem.Mat)
                                pl.tile.set_validshape(a_in, ROWS, 256)
                                b_in: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[write], pl.Mem.Mat] = pl.load(weight, [col, k], [256, 256], target_memory=pl.Mem.Mat)
                                pl.tile.set_validshape(b_in, 256, 256)
                                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, write, core_type=pl.KernelType.AIC)
                            if tick >= 3:
                                sa_read: pl.Tile[[ROWS, 128], pl.FP8E8M0, pl.MemRef("x_pairs0"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([ROWS, 128], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                                step = tick - 3
                                read = (step + (row // ROWS * 1)) % 3
                                ks = step * 8
                                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
                                a_read: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[read], pl.Mem.Mat] = pl.tile.create([ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                                b_read: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[read], pl.Mem.Mat] = pl.tile.create([256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                                bt = pl.tile.transpose_view(b_read)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                medium_left0: pl.Tile[[80, 128], pl.FP8E4M3FN, pl.MemRef("wv_left0"), pl.Mem.Left] = pl.tile.extract(a_read, 0, 0, [80, 128], target_memory=pl.Mem.Left)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(bt, 0, 0, [128, 128], target_memory=pl.Mem.Right)
                                medium_ls0: pl.Tile[[80, 4], pl.FP8E8M0, pl.MemRef("wv_ls0"), pl.Mem.LeftScale] = pl.tile.extract(sa_read, 0, step * 8 + 0, [80, 4], target_memory=pl.Mem.LeftScale)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 0, 0, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                if step == 0:
                                    medium_acc0 = pl.matmul_mx(medium_left0, medium_ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                else:
                                    medium_acc0 = pl.matmul_mx_acc(medium_acc0, medium_left0, medium_ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                                medium_left1: pl.Tile[[80, 128], pl.FP8E4M3FN, pl.MemRef("wv_left1"), pl.Mem.Left] = pl.tile.extract(a_read, 0, 128, [80, 128], target_memory=pl.Mem.Left)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(bt, 128, 0, [128, 128], target_memory=pl.Mem.Right)
                                medium_ls1: pl.Tile[[80, 4], pl.FP8E8M0, pl.MemRef("wv_ls1"), pl.Mem.LeftScale] = pl.tile.extract(sa_read, 0, step * 8 + 4, [80, 4], target_memory=pl.Mem.LeftScale)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 4, 0, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                if step == 15:
                                    if row > 0 or panel != worker:
                                        pl.system.wait_intra_block(2, pipe=pl.PipeType.FIX)
                                    medium_acc0 = pl.matmul_mx_acc(medium_acc0, medium_left1, medium_ls1, right, rs, acc_phase=pl.AccPhase.Final)
                                    pl.tpush_to_aiv(medium_acc0, split=0, dst=mid_mailbox, aiv_subblockid=0, st_phase=pl.STPhase.Final)
                                    pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                                else:
                                    medium_acc0 = pl.matmul_mx_acc(medium_acc0, medium_left1, medium_ls1, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(bt, 0, 128, [128, 128], target_memory=pl.Mem.Right)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 0, 128, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                if step == 0:
                                    medium_acc1 = pl.matmul_mx(medium_left0, medium_ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                else:
                                    medium_acc1 = pl.matmul_mx_acc(medium_acc1, medium_left0, medium_ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(bt, 128, 128, [128, 128], target_memory=pl.Mem.Right)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 4, 128, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, read, core_type=pl.KernelType.AIC)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                if step == 15:
                                    if row > 0 or panel != worker:
                                        pl.system.wait_intra_block(18, pipe=pl.PipeType.FIX)
                                    medium_acc1 = pl.matmul_mx_acc(medium_acc1, medium_left1, medium_ls1, right, rs, acc_phase=pl.AccPhase.Final)
                                    pl.tpush_to_aiv(medium_acc1, split=0, dst=mid_mailbox, aiv_subblockid=1, st_phase=pl.STPhase.Final)
                                    pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                                else:
                                    medium_acc1 = pl.matmul_mx_acc(medium_acc1, medium_left1, medium_ls1, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                    else:
                        acc0 = pl.create_tile([ROWS, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                        acc1 = pl.create_tile([ROWS, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                        # Prefetch three K=256 L1 tiles. Each feeds two alternating K=128
                        # L0 banks. Only signal reuse when another iteration owns the slot.
                        for tick in pl.range(19):
                            if tick < 16:
                                write = (tick + (row // ROWS * 1)) % 3
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, write, core_type=pl.KernelType.AIC)
                                if tick == 0:
                                    # DeepInfer packs adjacent K32 exponents into one INT16.
                                    # ND-to-NZ of [K/64, M] produces the MX-A scale bytes in L1.
                                    xp: pl.Tile[[64, ROWS], pl.INT16, pl.MemRef("x_pairs0"), pl.Mem.Mat] = pl.load(
                                        xs, [group * 64, row], [64, ROWS], valid_shape=[64, live], target_memory=pl.Mem.Mat
                                    )
                                    pl.tile.set_validshape(xp, 64, ROWS)
                                k = tick * 256
                                a_in: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[write], pl.Mem.Mat] = pl.load(x, [row, group * 4096 + k], [ROWS, 256], valid_shape=[live, 256], target_memory=pl.Mem.Mat)
                                pl.tile.set_validshape(a_in, ROWS, 256)
                                b_in: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[write], pl.Mem.Mat] = pl.load(weight, [col, k], [256, 256], target_memory=pl.Mem.Mat)
                                pl.tile.set_validshape(b_in, 256, 256)
                                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, write, core_type=pl.KernelType.AIC)
                            if tick >= 3:
                                sa_read: pl.Tile[[ROWS, 128], pl.FP8E8M0, pl.MemRef("x_pairs0"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([ROWS, 128], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                                step = tick - 3
                                read = (step + (row // ROWS * 1)) % 3
                                ks = step * 8
                                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
                                a_read: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[read], pl.Mem.Mat] = pl.tile.create([ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                                b_read: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[read], pl.Mem.Mat] = pl.tile.create([256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                                bt = pl.tile.transpose_view(b_read)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                left0: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef("wv_left0"), pl.Mem.Left] = pl.tile.extract(a_read, 0, 0, [ROWS, 128], target_memory=pl.Mem.Left)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(bt, 0, 0, [128, 128], target_memory=pl.Mem.Right)
                                ls0: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef("wv_ls0"), pl.Mem.LeftScale] = pl.tile.extract(sa_read, 0, step * 8 + 0, [ROWS, 4], target_memory=pl.Mem.LeftScale)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 0, 0, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                if step == 0:
                                    acc0 = pl.matmul_mx(left0, ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                else:
                                    acc0 = pl.matmul_mx_acc(acc0, left0, ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                                left1: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef("wv_left1"), pl.Mem.Left] = pl.tile.extract(a_read, 0, 128, [ROWS, 128], target_memory=pl.Mem.Left)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(bt, 128, 0, [128, 128], target_memory=pl.Mem.Right)
                                ls1: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef("wv_ls1"), pl.Mem.LeftScale] = pl.tile.extract(sa_read, 0, step * 8 + 4, [ROWS, 4], target_memory=pl.Mem.LeftScale)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 4, 0, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                if step == 15:
                                    if row > 0 or panel != worker:
                                        pl.system.wait_intra_block(2, pipe=pl.PipeType.FIX)
                                    acc0 = pl.matmul_mx_acc(acc0, left1, ls1, right, rs, acc_phase=pl.AccPhase.Final)
                                    pl.tpush_to_aiv(acc0, split=0, dst=mailbox, aiv_subblockid=0, st_phase=pl.STPhase.Final)
                                    pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                                else:
                                    acc0 = pl.matmul_mx_acc(acc0, left1, ls1, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(bt, 0, 128, [128, 128], target_memory=pl.Mem.Right)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 0, 128, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                if step == 0:
                                    acc1 = pl.matmul_mx(left0, ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                else:
                                    acc1 = pl.matmul_mx_acc(acc1, left0, ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(bt, 128, 128, [128, 128], target_memory=pl.Mem.Right)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 4, 128, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, read, core_type=pl.KernelType.AIC)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                if step == 15:
                                    if row > 0 or panel != worker:
                                        pl.system.wait_intra_block(18, pipe=pl.PipeType.FIX)
                                    acc1 = pl.matmul_mx_acc(acc1, left1, ls1, right, rs, acc_phase=pl.AccPhase.Final)
                                    pl.tpush_to_aiv(acc1, split=0, dst=mailbox, aiv_subblockid=1, st_phase=pl.STPhase.Final)
                                    pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                                else:
                                    acc1 = pl.matmul_mx_acc(acc1, left1, ls1, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                else:
                    live = pl.min(ROWS, active - row)
                    if live <= 16:
                        tail_mailbox = pl.tile.slice(mailbox, [16, 128], [0, 0])
                        short_acc0 = pl.create_tile([16, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                        short_acc1 = pl.create_tile([16, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                        # Prefetch three K=256 L1 tiles. Each feeds two alternating K=128
                        # L0 banks. Only signal reuse when another iteration owns the slot.
                        for tick in pl.range(19):
                            if tick < 16:
                                write = (tick + (row // ROWS * 1)) % 3
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, write, core_type=pl.KernelType.AIC)
                                if tick == 0:
                                    # DeepInfer packs adjacent K32 exponents into one INT16.
                                    # ND-to-NZ of [K/64, M] produces the MX-A scale bytes in L1.
                                    xp: pl.Tile[[64, ROWS], pl.INT16, pl.MemRef("x_pairs1"), pl.Mem.Mat] = pl.load(
                                        xs, [group * 64, row], [64, ROWS], valid_shape=[64, live], target_memory=pl.Mem.Mat
                                    )
                                    pl.tile.set_validshape(xp, 64, ROWS)
                                k = tick * 256
                                a_in: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[write], pl.Mem.Mat] = pl.load(x, [row, group * 4096 + k], [ROWS, 256], valid_shape=[live, 256], target_memory=pl.Mem.Mat)
                                pl.tile.set_validshape(a_in, ROWS, 256)
                                b_in: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[write], pl.Mem.Mat] = pl.load(weight, [col, k], [256, 256], target_memory=pl.Mem.Mat)
                                pl.tile.set_validshape(b_in, 256, 256)
                                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, write, core_type=pl.KernelType.AIC)
                            if tick >= 3:
                                sa_read: pl.Tile[[ROWS, 128], pl.FP8E8M0, pl.MemRef("x_pairs1"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([ROWS, 128], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                                step = tick - 3
                                read = (step + (row // ROWS * 1)) % 3
                                ks = step * 8
                                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
                                a_read: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[read], pl.Mem.Mat] = pl.tile.create([ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                                b_read: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[read], pl.Mem.Mat] = pl.tile.create([256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                                bt = pl.tile.transpose_view(b_read)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                short_left0: pl.Tile[[16, 128], pl.FP8E4M3FN, pl.MemRef("wv_left0"), pl.Mem.Left] = pl.tile.extract(a_read, 0, 0, [16, 128], target_memory=pl.Mem.Left)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(bt, 0, 0, [128, 128], target_memory=pl.Mem.Right)
                                short_ls0: pl.Tile[[16, 4], pl.FP8E8M0, pl.MemRef("wv_ls0"), pl.Mem.LeftScale] = pl.tile.extract(sa_read, 0, step * 8 + 0, [16, 4], target_memory=pl.Mem.LeftScale)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 0, 0, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                if step == 0:
                                    short_acc0 = pl.matmul_mx(short_left0, short_ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                else:
                                    short_acc0 = pl.matmul_mx_acc(short_acc0, short_left0, short_ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                                short_left1: pl.Tile[[16, 128], pl.FP8E4M3FN, pl.MemRef("wv_left1"), pl.Mem.Left] = pl.tile.extract(a_read, 0, 128, [16, 128], target_memory=pl.Mem.Left)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(bt, 128, 0, [128, 128], target_memory=pl.Mem.Right)
                                short_ls1: pl.Tile[[16, 4], pl.FP8E8M0, pl.MemRef("wv_ls1"), pl.Mem.LeftScale] = pl.tile.extract(sa_read, 0, step * 8 + 4, [16, 4], target_memory=pl.Mem.LeftScale)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 4, 0, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                if step == 15:
                                    if row > 0 or panel != worker:
                                        pl.system.wait_intra_block(2, pipe=pl.PipeType.FIX)
                                    short_acc0 = pl.matmul_mx_acc(short_acc0, short_left1, short_ls1, right, rs, acc_phase=pl.AccPhase.Final)
                                    pl.tpush_to_aiv(short_acc0, split=0, dst=tail_mailbox, aiv_subblockid=0, st_phase=pl.STPhase.Final)
                                    pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                                else:
                                    short_acc0 = pl.matmul_mx_acc(short_acc0, short_left1, short_ls1, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(bt, 0, 128, [128, 128], target_memory=pl.Mem.Right)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 0, 128, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                if step == 0:
                                    short_acc1 = pl.matmul_mx(short_left0, short_ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                else:
                                    short_acc1 = pl.matmul_mx_acc(short_acc1, short_left0, short_ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(bt, 128, 128, [128, 128], target_memory=pl.Mem.Right)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 4, 128, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, read, core_type=pl.KernelType.AIC)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                if step == 15:
                                    if row > 0 or panel != worker:
                                        pl.system.wait_intra_block(18, pipe=pl.PipeType.FIX)
                                    short_acc1 = pl.matmul_mx_acc(short_acc1, short_left1, short_ls1, right, rs, acc_phase=pl.AccPhase.Final)
                                    pl.tpush_to_aiv(short_acc1, split=0, dst=tail_mailbox, aiv_subblockid=1, st_phase=pl.STPhase.Final)
                                    pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                                else:
                                    short_acc1 = pl.matmul_mx_acc(short_acc1, short_left1, short_ls1, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                    elif live <= 80:
                        mid_mailbox = pl.tile.slice(mailbox, [80, 128], [0, 0])
                        medium_acc0 = pl.create_tile([80, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                        medium_acc1 = pl.create_tile([80, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                        # Prefetch three K=256 L1 tiles. Each feeds two alternating K=128
                        # L0 banks. Only signal reuse when another iteration owns the slot.
                        for tick in pl.range(19):
                            if tick < 16:
                                write = (tick + (row // ROWS * 1)) % 3
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, write, core_type=pl.KernelType.AIC)
                                if tick == 0:
                                    # DeepInfer packs adjacent K32 exponents into one INT16.
                                    # ND-to-NZ of [K/64, M] produces the MX-A scale bytes in L1.
                                    xp: pl.Tile[[64, ROWS], pl.INT16, pl.MemRef("x_pairs1"), pl.Mem.Mat] = pl.load(
                                        xs, [group * 64, row], [64, ROWS], valid_shape=[64, live], target_memory=pl.Mem.Mat
                                    )
                                    pl.tile.set_validshape(xp, 64, ROWS)
                                k = tick * 256
                                a_in: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[write], pl.Mem.Mat] = pl.load(x, [row, group * 4096 + k], [ROWS, 256], valid_shape=[live, 256], target_memory=pl.Mem.Mat)
                                pl.tile.set_validshape(a_in, ROWS, 256)
                                b_in: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[write], pl.Mem.Mat] = pl.load(weight, [col, k], [256, 256], target_memory=pl.Mem.Mat)
                                pl.tile.set_validshape(b_in, 256, 256)
                                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, write, core_type=pl.KernelType.AIC)
                            if tick >= 3:
                                sa_read: pl.Tile[[ROWS, 128], pl.FP8E8M0, pl.MemRef("x_pairs1"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([ROWS, 128], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                                step = tick - 3
                                read = (step + (row // ROWS * 1)) % 3
                                ks = step * 8
                                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
                                a_read: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[read], pl.Mem.Mat] = pl.tile.create([ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                                b_read: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[read], pl.Mem.Mat] = pl.tile.create([256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                                bt = pl.tile.transpose_view(b_read)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                medium_left0: pl.Tile[[80, 128], pl.FP8E4M3FN, pl.MemRef("wv_left0"), pl.Mem.Left] = pl.tile.extract(a_read, 0, 0, [80, 128], target_memory=pl.Mem.Left)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(bt, 0, 0, [128, 128], target_memory=pl.Mem.Right)
                                medium_ls0: pl.Tile[[80, 4], pl.FP8E8M0, pl.MemRef("wv_ls0"), pl.Mem.LeftScale] = pl.tile.extract(sa_read, 0, step * 8 + 0, [80, 4], target_memory=pl.Mem.LeftScale)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 0, 0, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                if step == 0:
                                    medium_acc0 = pl.matmul_mx(medium_left0, medium_ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                else:
                                    medium_acc0 = pl.matmul_mx_acc(medium_acc0, medium_left0, medium_ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                                medium_left1: pl.Tile[[80, 128], pl.FP8E4M3FN, pl.MemRef("wv_left1"), pl.Mem.Left] = pl.tile.extract(a_read, 0, 128, [80, 128], target_memory=pl.Mem.Left)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(bt, 128, 0, [128, 128], target_memory=pl.Mem.Right)
                                medium_ls1: pl.Tile[[80, 4], pl.FP8E8M0, pl.MemRef("wv_ls1"), pl.Mem.LeftScale] = pl.tile.extract(sa_read, 0, step * 8 + 4, [80, 4], target_memory=pl.Mem.LeftScale)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 4, 0, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                if step == 15:
                                    if row > 0 or panel != worker:
                                        pl.system.wait_intra_block(2, pipe=pl.PipeType.FIX)
                                    medium_acc0 = pl.matmul_mx_acc(medium_acc0, medium_left1, medium_ls1, right, rs, acc_phase=pl.AccPhase.Final)
                                    pl.tpush_to_aiv(medium_acc0, split=0, dst=mid_mailbox, aiv_subblockid=0, st_phase=pl.STPhase.Final)
                                    pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                                else:
                                    medium_acc0 = pl.matmul_mx_acc(medium_acc0, medium_left1, medium_ls1, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(bt, 0, 128, [128, 128], target_memory=pl.Mem.Right)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 0, 128, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                if step == 0:
                                    medium_acc1 = pl.matmul_mx(medium_left0, medium_ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                else:
                                    medium_acc1 = pl.matmul_mx_acc(medium_acc1, medium_left0, medium_ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(bt, 128, 128, [128, 128], target_memory=pl.Mem.Right)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 4, 128, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, read, core_type=pl.KernelType.AIC)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                if step == 15:
                                    if row > 0 or panel != worker:
                                        pl.system.wait_intra_block(18, pipe=pl.PipeType.FIX)
                                    medium_acc1 = pl.matmul_mx_acc(medium_acc1, medium_left1, medium_ls1, right, rs, acc_phase=pl.AccPhase.Final)
                                    pl.tpush_to_aiv(medium_acc1, split=0, dst=mid_mailbox, aiv_subblockid=1, st_phase=pl.STPhase.Final)
                                    pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                                else:
                                    medium_acc1 = pl.matmul_mx_acc(medium_acc1, medium_left1, medium_ls1, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                    else:
                        acc0 = pl.create_tile([ROWS, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                        acc1 = pl.create_tile([ROWS, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                        # Prefetch three K=256 L1 tiles. Each feeds two alternating K=128
                        # L0 banks. Only signal reuse when another iteration owns the slot.
                        for tick in pl.range(19):
                            if tick < 16:
                                write = (tick + (row // ROWS * 1)) % 3
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, write, core_type=pl.KernelType.AIC)
                                if tick == 0:
                                    # DeepInfer packs adjacent K32 exponents into one INT16.
                                    # ND-to-NZ of [K/64, M] produces the MX-A scale bytes in L1.
                                    xp: pl.Tile[[64, ROWS], pl.INT16, pl.MemRef("x_pairs1"), pl.Mem.Mat] = pl.load(
                                        xs, [group * 64, row], [64, ROWS], valid_shape=[64, live], target_memory=pl.Mem.Mat
                                    )
                                    pl.tile.set_validshape(xp, 64, ROWS)
                                k = tick * 256
                                a_in: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[write], pl.Mem.Mat] = pl.load(x, [row, group * 4096 + k], [ROWS, 256], valid_shape=[live, 256], target_memory=pl.Mem.Mat)
                                pl.tile.set_validshape(a_in, ROWS, 256)
                                b_in: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[write], pl.Mem.Mat] = pl.load(weight, [col, k], [256, 256], target_memory=pl.Mem.Mat)
                                pl.tile.set_validshape(b_in, 256, 256)
                                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, write, core_type=pl.KernelType.AIC)
                            if tick >= 3:
                                sa_read: pl.Tile[[ROWS, 128], pl.FP8E8M0, pl.MemRef("x_pairs1"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([ROWS, 128], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                                step = tick - 3
                                read = (step + (row // ROWS * 1)) % 3
                                ks = step * 8
                                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
                                a_read: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[read], pl.Mem.Mat] = pl.tile.create([ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                                b_read: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[read], pl.Mem.Mat] = pl.tile.create([256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                                bt = pl.tile.transpose_view(b_read)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                left0: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef("wv_left0"), pl.Mem.Left] = pl.tile.extract(a_read, 0, 0, [ROWS, 128], target_memory=pl.Mem.Left)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(bt, 0, 0, [128, 128], target_memory=pl.Mem.Right)
                                ls0: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef("wv_ls0"), pl.Mem.LeftScale] = pl.tile.extract(sa_read, 0, step * 8 + 0, [ROWS, 4], target_memory=pl.Mem.LeftScale)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 0, 0, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                if step == 0:
                                    acc0 = pl.matmul_mx(left0, ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                else:
                                    acc0 = pl.matmul_mx_acc(acc0, left0, ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                                left1: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef("wv_left1"), pl.Mem.Left] = pl.tile.extract(a_read, 0, 128, [ROWS, 128], target_memory=pl.Mem.Left)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(bt, 128, 0, [128, 128], target_memory=pl.Mem.Right)
                                ls1: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef("wv_ls1"), pl.Mem.LeftScale] = pl.tile.extract(sa_read, 0, step * 8 + 4, [ROWS, 4], target_memory=pl.Mem.LeftScale)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 4, 0, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                if step == 15:
                                    if row > 0 or panel != worker:
                                        pl.system.wait_intra_block(2, pipe=pl.PipeType.FIX)
                                    acc0 = pl.matmul_mx_acc(acc0, left1, ls1, right, rs, acc_phase=pl.AccPhase.Final)
                                    pl.tpush_to_aiv(acc0, split=0, dst=mailbox, aiv_subblockid=0, st_phase=pl.STPhase.Final)
                                    pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                                else:
                                    acc0 = pl.matmul_mx_acc(acc0, left1, ls1, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(bt, 0, 128, [128, 128], target_memory=pl.Mem.Right)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 0, 128, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                if step == 0:
                                    acc1 = pl.matmul_mx(left0, ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                else:
                                    acc1 = pl.matmul_mx_acc(acc1, left0, ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(bt, 128, 128, [128, 128], target_memory=pl.Mem.Right)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 4, 128, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, read, core_type=pl.KernelType.AIC)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                if step == 15:
                                    if row > 0 or panel != worker:
                                        pl.system.wait_intra_block(18, pipe=pl.PipeType.FIX)
                                    acc1 = pl.matmul_mx_acc(acc1, left1, ls1, right, rs, acc_phase=pl.AccPhase.Final)
                                    pl.tpush_to_aiv(acc1, split=0, dst=mailbox, aiv_subblockid=1, st_phase=pl.STPhase.Final)
                                    pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                                else:
                                    acc1 = pl.matmul_mx_acc(acc1, left1, ls1, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2, core_type=pl.KernelType.AIC)
    if fused:
        pl.system.syncall(core_type=pl.KernelType.MIX)
    if fused or not run_wv:
        if ROWS == 128:
            for panel in pl.range(worker, WORKERS, pl.tile.get_block_num()):
                col = panel * 160
                # Alias the loaded int16 ob_pairs as a logical E8M0 scale tile in the same L1 slot.
                ob_pairs: pl.Tile[[128, 160], pl.INT16, pl.MemRef("weight_pairs"), pl.Mem.Mat] = pl.load(
                    wos, [0, col], [128, 160], target_memory=pl.Mem.Mat
                )
                pl.tile.set_validshape(ob_pairs, 128, 160)
                pl.system.barrier(pipe=pl.PipeType.ALL, core_type=pl.KernelType.AIC)
                ob_sb: pl.Tile[[256, 160], pl.FP8E8M0, pl.MemRef("weight_pairs"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([256, 160], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 5, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2, core_type=pl.KernelType.AIC)
                for row in pl.range(0, active, OB_ROWS):
                    live = pl.min(OB_ROWS, active - row)
                    if live <= 16:
                        mini_ob_acc = pl.create_tile([16, 160], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                        # Keep the longer O-B loop rolled to limit scalar register pressure.
                        for tick in pl.range(35):
                            if tick < 32:
                                if tick == 1:
                                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 5, core_type=pl.KernelType.AIC)
                                    band = pl.tensor.view(ms, [OB_ROWS // 16, 4096], offsets=[row // 16, 0])
                                    obs = pl.tensor.view(band, [OB_ROWS, 256], layout=pl.MX_A_ZZ)
                                    osa: pl.Tile[[OB_ROWS, 256], pl.FP8E8M0, pl.MemRef("ob_sf"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.load(obs, [0, 0], [OB_ROWS, 256], target_memory=pl.Mem.Mat)
                                    pl.tile.set_validshape(osa, OB_ROWS, 256)
                                    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 5, core_type=pl.KernelType.AIC)
                                write = (tick + (row // OB_ROWS * 2)) % 3
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, write, core_type=pl.KernelType.AIC)
                                if fused:
                                    k = (panel * 256 + tick * 256) % 8192
                                else:
                                    k = tick * 256
                                ob_a_in: pl.Tile[[OB_ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[write], pl.Mem.Mat] = pl.load(mid, [row, k], [OB_ROWS, 256], valid_shape=[live, 256], target_memory=pl.Mem.Mat)
                                pl.tile.set_validshape(ob_a_in, OB_ROWS, 256)
                                ob_b_in: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[write], pl.Mem.Mat] = pl.load(wo, [col, k], [160, 256], target_memory=pl.Mem.Mat)
                                pl.tile.set_validshape(ob_b_in, 160, 256)
                                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, write, core_type=pl.KernelType.AIC)
                            if tick >= 3:
                                ob_sa_read: pl.Tile[[OB_ROWS, 256], pl.FP8E8M0, pl.MemRef("ob_sf"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([OB_ROWS, 256], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                                step = tick - 3
                                if tick == 3:
                                    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 5, core_type=pl.KernelType.AIC)
                                read = (step + (row // OB_ROWS * 2)) % 3
                                if fused:
                                    ks = (panel * 8 + step * 8) % 256
                                else:
                                    ks = step * 8
                                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
                                ob_a_read: pl.Tile[[OB_ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[read], pl.Mem.Mat] = pl.tile.create([OB_ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                                ob_b_read: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[read], pl.Mem.Mat] = pl.tile.create([160, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                                ob_bt = pl.tile.transpose_view(ob_b_read)
                                for half in pl.unroll(2):
                                    bank = half
                                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                                    mini_ob_left: pl.Tile[[16, 128], pl.FP8E4M3FN, pl.MemRef("proj_left", slots=2)[bank], pl.Mem.Left] = pl.tile.extract(ob_a_read, 0, half * 128, [16, 128], target_memory=pl.Mem.Left)
                                    ob_right: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[bank], pl.Mem.Right] = pl.tile.extract(ob_bt, half * 128, 0, [128, 160], target_memory=pl.Mem.Right)
                                    mini_ob_ls: pl.Tile[[16, 4], pl.FP8E8M0, pl.MemRef("proj_ls", slots=2)[bank], pl.Mem.LeftScale] = pl.tile.extract(ob_sa_read, 0, ks + half * 4, [16, 4], target_memory=pl.Mem.LeftScale)
                                    ob_rs: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[bank], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + half * 4, 0, [4, 160], target_memory=pl.Mem.RightScale)
                                    if half == 1:
                                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, read, core_type=pl.KernelType.AIC)
                                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                                    if step * 2 + half == 0:
                                        pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                        mini_ob_acc = pl.matmul_mx(mini_ob_left, mini_ob_ls, ob_right, ob_rs)
                                    else:
                                        mini_ob_acc = pl.matmul_mx_acc(mini_ob_acc, mini_ob_left, mini_ob_ls, ob_right, ob_rs)
                                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 5, core_type=pl.KernelType.AIC)
                        pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
                        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
                        mini_valid = pl.set_validshape(mini_ob_acc, live, 160)
                        y = pl.store(mini_valid, [row, col], y)
                        pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                    else:
                        ob_acc = pl.create_tile([OB_ROWS, 160], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                        # Keep the longer O-B loop rolled to limit scalar register pressure.
                        for tick in pl.range(35):
                            if tick < 32:
                                if tick == 1:
                                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 5, core_type=pl.KernelType.AIC)
                                    band = pl.tensor.view(ms, [OB_ROWS // 16, 4096], offsets=[row // 16, 0])
                                    obs = pl.tensor.view(band, [OB_ROWS, 256], layout=pl.MX_A_ZZ)
                                    osa: pl.Tile[[OB_ROWS, 256], pl.FP8E8M0, pl.MemRef("ob_sf"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.load(obs, [0, 0], [OB_ROWS, 256], target_memory=pl.Mem.Mat)
                                    pl.tile.set_validshape(osa, OB_ROWS, 256)
                                    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 5, core_type=pl.KernelType.AIC)
                                write = (tick + (row // OB_ROWS * 2)) % 3
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, write, core_type=pl.KernelType.AIC)
                                if fused:
                                    k = (panel * 256 + tick * 256) % 8192
                                else:
                                    k = tick * 256
                                ob_a_in: pl.Tile[[OB_ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[write], pl.Mem.Mat] = pl.load(mid, [row, k], [OB_ROWS, 256], valid_shape=[live, 256], target_memory=pl.Mem.Mat)
                                pl.tile.set_validshape(ob_a_in, OB_ROWS, 256)
                                ob_b_in: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[write], pl.Mem.Mat] = pl.load(wo, [col, k], [160, 256], target_memory=pl.Mem.Mat)
                                pl.tile.set_validshape(ob_b_in, 160, 256)
                                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, write, core_type=pl.KernelType.AIC)
                            if tick >= 3:
                                ob_sa_read: pl.Tile[[OB_ROWS, 256], pl.FP8E8M0, pl.MemRef("ob_sf"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([OB_ROWS, 256], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                                step = tick - 3
                                if tick == 3:
                                    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 5, core_type=pl.KernelType.AIC)
                                read = (step + (row // OB_ROWS * 2)) % 3
                                if fused:
                                    ks = (panel * 8 + step * 8) % 256
                                else:
                                    ks = step * 8
                                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
                                ob_a_read: pl.Tile[[OB_ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[read], pl.Mem.Mat] = pl.tile.create([OB_ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                                ob_b_read: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[read], pl.Mem.Mat] = pl.tile.create([160, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                                ob_bt = pl.tile.transpose_view(ob_b_read)
                                for half in pl.unroll(2):
                                    bank = half
                                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                                    ob_left: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef("proj_left", slots=2)[bank], pl.Mem.Left] = pl.tile.extract(ob_a_read, 0, half * 128, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                                    ob_right: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[bank], pl.Mem.Right] = pl.tile.extract(ob_bt, half * 128, 0, [128, 160], target_memory=pl.Mem.Right)
                                    ob_ls: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef("proj_ls", slots=2)[bank], pl.Mem.LeftScale] = pl.tile.extract(ob_sa_read, 0, ks + half * 4, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                                    ob_rs: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[bank], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + half * 4, 0, [4, 160], target_memory=pl.Mem.RightScale)
                                    if half == 1:
                                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, read, core_type=pl.KernelType.AIC)
                                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                                    if step * 2 + half == 0:
                                        pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                        ob_acc = pl.matmul_mx(ob_left, ob_ls, ob_right, ob_rs)
                                    else:
                                        ob_acc = pl.matmul_mx_acc(ob_acc, ob_left, ob_ls, ob_right, ob_rs)
                                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 5, core_type=pl.KernelType.AIC)
                        pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
                        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
                        valid = pl.set_validshape(ob_acc, live, 160)
                        y = pl.store(valid, [row, col], y)
                        pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 5, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2, core_type=pl.KernelType.AIC)
        else:
            # Stream the two scale halves separately; drain before a short tile
            # switches to a compact accumulator and a masked writeback.
            mt = (active + OB_ROWS - 1) // OB_ROWS
            pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1, core_type=pl.KernelType.AIC)
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2, core_type=pl.KernelType.AIC)
            for task in pl.range(worker, mt * 20, pl.tile.get_block_num()):
                panel = task % 20
                col = panel * 256
                row = task // 20 * OB_ROWS
                live = pl.min(OB_ROWS, active - row)
                if live < OB_ROWS:
                    pl.system.barrier(pipe=pl.PipeType.ALL, core_type=pl.KernelType.AIC)
                if live == OB_ROWS:
                    ob_acc0 = pl.create_tile([OB_ROWS, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                    ob_acc1 = pl.create_tile([OB_ROWS, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)

                    # Keep the longer O-B loop rolled to limit scalar register pressure.
                    for local in pl.range(19):
                        tick = 0 + local
                        if local < 16:
                            write = (tick + (task // pl.tile.get_block_num() * 2)) % 3
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, write, core_type=pl.KernelType.AIC)
                            if local == 0:
                                ob_pairs: pl.Tile[[64, 256], pl.INT16, pl.MemRef("ob_pair_bank0"), pl.Mem.Mat] = pl.load(
                                    wos, [0 * 64, col], [64, 256], target_memory=pl.Mem.Mat
                                )
                                pl.tile.set_validshape(ob_pairs, 64, 256)
                                band = pl.tensor.view(ms, [OB_ROWS // 16, 4096], offsets=[row // 16, 0])
                                obs = pl.tensor.view(band, [OB_ROWS, 256], layout=pl.MX_A_ZZ)
                                osa: pl.Tile[[OB_ROWS, 128], pl.FP8E8M0, pl.MemRef("ob_sf_bank0"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.load(obs, [0, 0 * 128], [OB_ROWS, 128], target_memory=pl.Mem.Mat)
                                pl.tile.set_validshape(osa, OB_ROWS, 128)
                            if fused:
                                k = (panel * 256 + tick * 256) % 8192
                            else:
                                k = tick * 256
                            ob_a_in: pl.Tile[[OB_ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[write], pl.Mem.Mat] = pl.load(mid, [row, k], [OB_ROWS, 256], valid_shape=[live, 256], target_memory=pl.Mem.Mat)
                            pl.tile.set_validshape(ob_a_in, OB_ROWS, 256)
                            ob_b_in: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[write], pl.Mem.Mat] = pl.load(wo, [col, k], [256, 256], target_memory=pl.Mem.Mat)
                            pl.tile.set_validshape(ob_b_in, 256, 256)
                            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, write, core_type=pl.KernelType.AIC)
                        if local >= 3:
                            ob_sb: pl.Tile[[128, 256], pl.FP8E8M0, pl.MemRef("ob_pair_bank0"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([128, 256], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                            ob_sa_read: pl.Tile[[OB_ROWS, 128], pl.FP8E8M0, pl.MemRef("ob_sf_bank0"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([OB_ROWS, 128], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                            step = tick - 3
                            read = (step + (task // pl.tile.get_block_num() * 2)) % 3
                            if fused:
                                ks = (panel * 8 + step * 8) % 256
                            else:
                                ks = (local - 3) * 8
                            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
                            ob_a_read: pl.Tile[[OB_ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[read], pl.Mem.Mat] = pl.tile.create([OB_ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                            ob_b_read: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[read], pl.Mem.Mat] = pl.tile.create([256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                            ob_bt = pl.tile.transpose_view(ob_b_read)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                            ob_left0: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef("obb_left0"), pl.Mem.Left] = pl.tile.extract(ob_a_read, 0, 0, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                            ob_right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(ob_bt, 0, 0, [128, 128], target_memory=pl.Mem.Right)
                            ob_ls0: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef("obb_ls0"), pl.Mem.LeftScale] = pl.tile.extract(ob_sa_read, 0, (local - 3) * 8 + 0, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                            ob_rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 0, 0, [4, 128], target_memory=pl.Mem.RightScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            if step == 0:
                                ob_acc0 = pl.matmul_mx(ob_left0, ob_ls0, ob_right, ob_rs, acc_phase=pl.AccPhase.Partial)
                            else:
                                ob_acc0 = pl.matmul_mx_acc(ob_acc0, ob_left0, ob_ls0, ob_right, ob_rs, acc_phase=pl.AccPhase.Partial)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                            ob_left1: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef("obb_left1"), pl.Mem.Left] = pl.tile.extract(ob_a_read, 0, 128, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                            ob_right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(ob_bt, 128, 0, [128, 128], target_memory=pl.Mem.Right)
                            ob_ls1: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef("obb_ls1"), pl.Mem.LeftScale] = pl.tile.extract(ob_sa_read, 0, (local - 3) * 8 + 4, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                            ob_rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 4, 0, [4, 128], target_memory=pl.Mem.RightScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            if step == 31:
                                ob_acc0 = pl.matmul_mx_acc(ob_acc0, ob_left1, ob_ls1, ob_right, ob_rs, acc_phase=pl.AccPhase.Final)
                                y = pl.store(ob_acc0, [row, col + 0], y, st_phase=pl.STPhase.Final)
                            else:
                                ob_acc0 = pl.matmul_mx_acc(ob_acc0, ob_left1, ob_ls1, ob_right, ob_rs, acc_phase=pl.AccPhase.Partial)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                            ob_right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(ob_bt, 0, 128, [128, 128], target_memory=pl.Mem.Right)
                            ob_rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 0, 128, [4, 128], target_memory=pl.Mem.RightScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            if step == 0:
                                ob_acc1 = pl.matmul_mx(ob_left0, ob_ls0, ob_right, ob_rs, acc_phase=pl.AccPhase.Partial)
                            else:
                                ob_acc1 = pl.matmul_mx_acc(ob_acc1, ob_left0, ob_ls0, ob_right, ob_rs, acc_phase=pl.AccPhase.Partial)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                            ob_right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(ob_bt, 128, 128, [128, 128], target_memory=pl.Mem.Right)
                            ob_rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 4, 128, [4, 128], target_memory=pl.Mem.RightScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, read, core_type=pl.KernelType.AIC)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            if step == 31:
                                ob_acc1 = pl.matmul_mx_acc(ob_acc1, ob_left1, ob_ls1, ob_right, ob_rs, acc_phase=pl.AccPhase.Final)
                                y = pl.store(ob_acc1, [row, col + 128], y, st_phase=pl.STPhase.Final)
                            else:
                                ob_acc1 = pl.matmul_mx_acc(ob_acc1, ob_left1, ob_ls1, ob_right, ob_rs, acc_phase=pl.AccPhase.Partial)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                    for local in pl.range(19):
                        tick = 16 + local
                        if local < 16:
                            write = (tick + (task // pl.tile.get_block_num() * 2)) % 3
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, write, core_type=pl.KernelType.AIC)
                            if local == 0:
                                ob_pairs: pl.Tile[[64, 256], pl.INT16, pl.MemRef("ob_pair_bank1"), pl.Mem.Mat] = pl.load(
                                    wos, [1 * 64, col], [64, 256], target_memory=pl.Mem.Mat
                                )
                                pl.tile.set_validshape(ob_pairs, 64, 256)
                                band = pl.tensor.view(ms, [OB_ROWS // 16, 4096], offsets=[row // 16, 0])
                                obs = pl.tensor.view(band, [OB_ROWS, 256], layout=pl.MX_A_ZZ)
                                osa: pl.Tile[[OB_ROWS, 128], pl.FP8E8M0, pl.MemRef("ob_sf_bank1"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.load(obs, [0, 1 * 128], [OB_ROWS, 128], target_memory=pl.Mem.Mat)
                                pl.tile.set_validshape(osa, OB_ROWS, 128)
                            if fused:
                                k = (panel * 256 + tick * 256) % 8192
                            else:
                                k = tick * 256
                            ob_a_in: pl.Tile[[OB_ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[write], pl.Mem.Mat] = pl.load(mid, [row, k], [OB_ROWS, 256], valid_shape=[live, 256], target_memory=pl.Mem.Mat)
                            pl.tile.set_validshape(ob_a_in, OB_ROWS, 256)
                            ob_b_in: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[write], pl.Mem.Mat] = pl.load(wo, [col, k], [256, 256], target_memory=pl.Mem.Mat)
                            pl.tile.set_validshape(ob_b_in, 256, 256)
                            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, write, core_type=pl.KernelType.AIC)
                        if local >= 3:
                            ob_sb: pl.Tile[[128, 256], pl.FP8E8M0, pl.MemRef("ob_pair_bank1"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([128, 256], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                            ob_sa_read: pl.Tile[[OB_ROWS, 128], pl.FP8E8M0, pl.MemRef("ob_sf_bank1"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([OB_ROWS, 128], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                            step = tick - 3
                            read = (step + (task // pl.tile.get_block_num() * 2)) % 3
                            if fused:
                                ks = (panel * 8 + step * 8) % 256
                            else:
                                ks = (local - 3) * 8
                            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
                            ob_a_read: pl.Tile[[OB_ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[read], pl.Mem.Mat] = pl.tile.create([OB_ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                            ob_b_read: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[read], pl.Mem.Mat] = pl.tile.create([256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                            ob_bt = pl.tile.transpose_view(ob_b_read)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                            ob_left0: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef("obb_left0"), pl.Mem.Left] = pl.tile.extract(ob_a_read, 0, 0, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                            ob_right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(ob_bt, 0, 0, [128, 128], target_memory=pl.Mem.Right)
                            ob_ls0: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef("obb_ls0"), pl.Mem.LeftScale] = pl.tile.extract(ob_sa_read, 0, (local - 3) * 8 + 0, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                            ob_rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 0, 0, [4, 128], target_memory=pl.Mem.RightScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            if step == 0:
                                ob_acc0 = pl.matmul_mx(ob_left0, ob_ls0, ob_right, ob_rs, acc_phase=pl.AccPhase.Partial)
                            else:
                                ob_acc0 = pl.matmul_mx_acc(ob_acc0, ob_left0, ob_ls0, ob_right, ob_rs, acc_phase=pl.AccPhase.Partial)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                            ob_left1: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef("obb_left1"), pl.Mem.Left] = pl.tile.extract(ob_a_read, 0, 128, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                            ob_right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(ob_bt, 128, 0, [128, 128], target_memory=pl.Mem.Right)
                            ob_ls1: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef("obb_ls1"), pl.Mem.LeftScale] = pl.tile.extract(ob_sa_read, 0, (local - 3) * 8 + 4, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                            ob_rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 4, 0, [4, 128], target_memory=pl.Mem.RightScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            if step == 31:
                                ob_acc0 = pl.matmul_mx_acc(ob_acc0, ob_left1, ob_ls1, ob_right, ob_rs, acc_phase=pl.AccPhase.Final)
                                y = pl.store(ob_acc0, [row, col + 0], y, st_phase=pl.STPhase.Final)
                            else:
                                ob_acc0 = pl.matmul_mx_acc(ob_acc0, ob_left1, ob_ls1, ob_right, ob_rs, acc_phase=pl.AccPhase.Partial)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                            ob_right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(ob_bt, 0, 128, [128, 128], target_memory=pl.Mem.Right)
                            ob_rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 0, 128, [4, 128], target_memory=pl.Mem.RightScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            if step == 0:
                                ob_acc1 = pl.matmul_mx(ob_left0, ob_ls0, ob_right, ob_rs, acc_phase=pl.AccPhase.Partial)
                            else:
                                ob_acc1 = pl.matmul_mx_acc(ob_acc1, ob_left0, ob_ls0, ob_right, ob_rs, acc_phase=pl.AccPhase.Partial)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                            ob_right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(ob_bt, 128, 128, [128, 128], target_memory=pl.Mem.Right)
                            ob_rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 4, 128, [4, 128], target_memory=pl.Mem.RightScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, read, core_type=pl.KernelType.AIC)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            if step == 31:
                                ob_acc1 = pl.matmul_mx_acc(ob_acc1, ob_left1, ob_ls1, ob_right, ob_rs, acc_phase=pl.AccPhase.Final)
                                y = pl.store(ob_acc1, [row, col + 128], y, st_phase=pl.STPhase.Final)
                            else:
                                ob_acc1 = pl.matmul_mx_acc(ob_acc1, ob_left1, ob_ls1, ob_right, ob_rs, acc_phase=pl.AccPhase.Partial)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                else:
                    short_ob_acc0 = pl.set_validshape(pl.create_tile([OB_ROWS, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc, compact=True), pl.min((live + 15) // 16 * 16, OB_ROWS), 128)
                    short_ob_acc1 = pl.set_validshape(pl.create_tile([OB_ROWS, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc, compact=True), pl.min((live + 15) // 16 * 16, OB_ROWS), 128)

                    # Keep the longer O-B loop rolled to limit scalar register pressure.
                    for local in pl.range(19):
                        tick = 0 + local
                        if local < 16:
                            write = (tick + (task // pl.tile.get_block_num() * 2)) % 3
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, write, core_type=pl.KernelType.AIC)
                            if local == 0:
                                ob_pairs: pl.Tile[[64, 256], pl.INT16, pl.MemRef("ob_pair_bank0"), pl.Mem.Mat] = pl.load(
                                    wos, [0 * 64, col], [64, 256], target_memory=pl.Mem.Mat
                                )
                                pl.tile.set_validshape(ob_pairs, 64, 256)
                                band = pl.tensor.view(ms, [OB_ROWS // 16, 4096], offsets=[row // 16, 0])
                                obs = pl.tensor.view(band, [OB_ROWS, 256], layout=pl.MX_A_ZZ)
                                osa: pl.Tile[[OB_ROWS, 128], pl.FP8E8M0, pl.MemRef("ob_sf_bank0"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.load(obs, [0, 0 * 128], [OB_ROWS, 128], target_memory=pl.Mem.Mat)
                                pl.tile.set_validshape(osa, OB_ROWS, 128)
                            if fused:
                                k = (panel * 256 + tick * 256) % 8192
                            else:
                                k = tick * 256
                            ob_a_in: pl.Tile[[OB_ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[write], pl.Mem.Mat] = pl.load(mid, [row, k], [OB_ROWS, 256], valid_shape=[live, 256], target_memory=pl.Mem.Mat)
                            pl.tile.set_validshape(ob_a_in, OB_ROWS, 256)
                            ob_b_in: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[write], pl.Mem.Mat] = pl.load(wo, [col, k], [256, 256], target_memory=pl.Mem.Mat)
                            pl.tile.set_validshape(ob_b_in, 256, 256)
                            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, write, core_type=pl.KernelType.AIC)
                        if local >= 3:
                            ob_sb: pl.Tile[[128, 256], pl.FP8E8M0, pl.MemRef("ob_pair_bank0"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([128, 256], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                            ob_sa_read: pl.Tile[[OB_ROWS, 128], pl.FP8E8M0, pl.MemRef("ob_sf_bank0"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([OB_ROWS, 128], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                            step = tick - 3
                            read = (step + (task // pl.tile.get_block_num() * 2)) % 3
                            if fused:
                                ks = (panel * 8 + step * 8) % 256
                            else:
                                ks = (local - 3) * 8
                            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
                            ob_a_read: pl.Tile[[OB_ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[read], pl.Mem.Mat] = pl.tile.create([OB_ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                            ob_b_read: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[read], pl.Mem.Mat] = pl.tile.create([256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                            ob_a_read = pl.set_validshape(ob_a_read, (live + 15) // 16 * 16, 256)
                            ob_bt = pl.tile.transpose_view(ob_b_read)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                            short_ob_left0: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef("obb_left0"), pl.Mem.Left] = pl.tile.extract(ob_a_read, 0, 0, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                            ob_right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(ob_bt, 0, 0, [128, 128], target_memory=pl.Mem.Right)
                            ob_ls0: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef("obb_ls0"), pl.Mem.LeftScale] = pl.tile.extract(ob_sa_read, 0, (local - 3) * 8 + 0, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                            ob_rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 0, 0, [4, 128], target_memory=pl.Mem.RightScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            if step == 0:
                                short_ob_acc0 = pl.matmul_mx(short_ob_left0, ob_ls0, ob_right, ob_rs)
                            else:
                                short_ob_acc0 = pl.matmul_mx_acc(short_ob_acc0, short_ob_left0, ob_ls0, ob_right, ob_rs)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                            short_ob_left1: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef("obb_left1"), pl.Mem.Left] = pl.tile.extract(ob_a_read, 0, 128, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                            ob_right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(ob_bt, 128, 0, [128, 128], target_memory=pl.Mem.Right)
                            ob_ls1: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef("obb_ls1"), pl.Mem.LeftScale] = pl.tile.extract(ob_sa_read, 0, (local - 3) * 8 + 4, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                            ob_rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 4, 0, [4, 128], target_memory=pl.Mem.RightScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            if step == 31:
                                short_ob_acc0 = pl.matmul_mx_acc(short_ob_acc0, short_ob_left1, ob_ls1, ob_right, ob_rs)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
                                final0 = pl.set_validshape(short_ob_acc0, live, 128)
                                y = pl.store(final0, [row, col + 0], y)
                                pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            else:
                                short_ob_acc0 = pl.matmul_mx_acc(short_ob_acc0, short_ob_left1, ob_ls1, ob_right, ob_rs)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                            ob_right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(ob_bt, 0, 128, [128, 128], target_memory=pl.Mem.Right)
                            ob_rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 0, 128, [4, 128], target_memory=pl.Mem.RightScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            if step == 0:
                                short_ob_acc1 = pl.matmul_mx(short_ob_left0, ob_ls0, ob_right, ob_rs)
                            else:
                                short_ob_acc1 = pl.matmul_mx_acc(short_ob_acc1, short_ob_left0, ob_ls0, ob_right, ob_rs)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                            ob_right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(ob_bt, 128, 128, [128, 128], target_memory=pl.Mem.Right)
                            ob_rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 4, 128, [4, 128], target_memory=pl.Mem.RightScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, read, core_type=pl.KernelType.AIC)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            if step == 31:
                                short_ob_acc1 = pl.matmul_mx_acc(short_ob_acc1, short_ob_left1, ob_ls1, ob_right, ob_rs)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 1, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 1, core_type=pl.KernelType.AIC)
                                final1 = pl.set_validshape(short_ob_acc1, live, 128)
                                y = pl.store(final1, [row, col + 128], y)
                                pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 2, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 2, core_type=pl.KernelType.AIC)
                            else:
                                short_ob_acc1 = pl.matmul_mx_acc(short_ob_acc1, short_ob_left1, ob_ls1, ob_right, ob_rs)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                    for local in pl.range(19):
                        tick = 16 + local
                        if local < 16:
                            write = (tick + (task // pl.tile.get_block_num() * 2)) % 3
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, write, core_type=pl.KernelType.AIC)
                            if local == 0:
                                ob_pairs: pl.Tile[[64, 256], pl.INT16, pl.MemRef("ob_pair_bank1"), pl.Mem.Mat] = pl.load(
                                    wos, [1 * 64, col], [64, 256], target_memory=pl.Mem.Mat
                                )
                                pl.tile.set_validshape(ob_pairs, 64, 256)
                                band = pl.tensor.view(ms, [OB_ROWS // 16, 4096], offsets=[row // 16, 0])
                                obs = pl.tensor.view(band, [OB_ROWS, 256], layout=pl.MX_A_ZZ)
                                osa: pl.Tile[[OB_ROWS, 128], pl.FP8E8M0, pl.MemRef("ob_sf_bank1"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.load(obs, [0, 1 * 128], [OB_ROWS, 128], target_memory=pl.Mem.Mat)
                                pl.tile.set_validshape(osa, OB_ROWS, 128)
                            if fused:
                                k = (panel * 256 + tick * 256) % 8192
                            else:
                                k = tick * 256
                            ob_a_in: pl.Tile[[OB_ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[write], pl.Mem.Mat] = pl.load(mid, [row, k], [OB_ROWS, 256], valid_shape=[live, 256], target_memory=pl.Mem.Mat)
                            pl.tile.set_validshape(ob_a_in, OB_ROWS, 256)
                            ob_b_in: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[write], pl.Mem.Mat] = pl.load(wo, [col, k], [256, 256], target_memory=pl.Mem.Mat)
                            pl.tile.set_validshape(ob_b_in, 256, 256)
                            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, write, core_type=pl.KernelType.AIC)
                        if local >= 3:
                            ob_sb: pl.Tile[[128, 256], pl.FP8E8M0, pl.MemRef("ob_pair_bank1"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([128, 256], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                            ob_sa_read: pl.Tile[[OB_ROWS, 128], pl.FP8E8M0, pl.MemRef("ob_sf_bank1"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([OB_ROWS, 128], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                            step = tick - 3
                            read = (step + (task // pl.tile.get_block_num() * 2)) % 3
                            if fused:
                                ks = (panel * 8 + step * 8) % 256
                            else:
                                ks = (local - 3) * 8
                            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
                            ob_a_read: pl.Tile[[OB_ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[read], pl.Mem.Mat] = pl.tile.create([OB_ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                            ob_b_read: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[read], pl.Mem.Mat] = pl.tile.create([256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                            ob_a_read = pl.set_validshape(ob_a_read, (live + 15) // 16 * 16, 256)
                            ob_bt = pl.tile.transpose_view(ob_b_read)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                            short_ob_left0: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef("obb_left0"), pl.Mem.Left] = pl.tile.extract(ob_a_read, 0, 0, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                            ob_right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(ob_bt, 0, 0, [128, 128], target_memory=pl.Mem.Right)
                            ob_ls0: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef("obb_ls0"), pl.Mem.LeftScale] = pl.tile.extract(ob_sa_read, 0, (local - 3) * 8 + 0, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                            ob_rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 0, 0, [4, 128], target_memory=pl.Mem.RightScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            if step == 0:
                                short_ob_acc0 = pl.matmul_mx(short_ob_left0, ob_ls0, ob_right, ob_rs)
                            else:
                                short_ob_acc0 = pl.matmul_mx_acc(short_ob_acc0, short_ob_left0, ob_ls0, ob_right, ob_rs)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                            short_ob_left1: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef("obb_left1"), pl.Mem.Left] = pl.tile.extract(ob_a_read, 0, 128, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                            ob_right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(ob_bt, 128, 0, [128, 128], target_memory=pl.Mem.Right)
                            ob_ls1: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef("obb_ls1"), pl.Mem.LeftScale] = pl.tile.extract(ob_sa_read, 0, (local - 3) * 8 + 4, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                            ob_rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 4, 0, [4, 128], target_memory=pl.Mem.RightScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            if step == 31:
                                short_ob_acc0 = pl.matmul_mx_acc(short_ob_acc0, short_ob_left1, ob_ls1, ob_right, ob_rs)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
                                final0 = pl.set_validshape(short_ob_acc0, live, 128)
                                y = pl.store(final0, [row, col + 0], y)
                                pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            else:
                                short_ob_acc0 = pl.matmul_mx_acc(short_ob_acc0, short_ob_left1, ob_ls1, ob_right, ob_rs)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                            ob_right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(ob_bt, 0, 128, [128, 128], target_memory=pl.Mem.Right)
                            ob_rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 0, 128, [4, 128], target_memory=pl.Mem.RightScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            if step == 0:
                                short_ob_acc1 = pl.matmul_mx(short_ob_left0, ob_ls0, ob_right, ob_rs)
                            else:
                                short_ob_acc1 = pl.matmul_mx_acc(short_ob_acc1, short_ob_left0, ob_ls0, ob_right, ob_rs)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                            ob_right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(ob_bt, 128, 128, [128, 128], target_memory=pl.Mem.Right)
                            ob_rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 4, 128, [4, 128], target_memory=pl.Mem.RightScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, read, core_type=pl.KernelType.AIC)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            if step == 31:
                                short_ob_acc1 = pl.matmul_mx_acc(short_ob_acc1, short_ob_left1, ob_ls1, ob_right, ob_rs)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 1, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 1, core_type=pl.KernelType.AIC)
                                final1 = pl.set_validshape(short_ob_acc1, live, 128)
                                y = pl.store(final1, [row, col + 128], y)
                                pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 2, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 2, core_type=pl.KernelType.AIC)
                            else:
                                short_ob_acc1 = pl.matmul_mx_acc(short_ob_acc1, short_ob_left1, ob_ls1, ob_right, ob_rs)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2, core_type=pl.KernelType.AIC)
        # FIX-to-M protects accumulator reuse, but only FIX-to-S delays task completion.
        pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.S, 0, core_type=pl.KernelType.AIC)
        pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.S, 0, core_type=pl.KernelType.AIC)
    return mid, ms, y


@pl.jit.incore(level=pl.Level.AIC)
def o_proj_a_cube(
    x: pl.Tensor,
    scale_storage: pl.Tensor,
    wv: pl.Tensor,
    wvs: pl.Tensor,
    wo: pl.Tensor,
    wos: pl.Tensor,
    mid: pl.InOut[pl.Tensor],
    ms: pl.InOut[pl.Tensor],
    active: pl.Scalar[pl.INDEX],
    y: pl.Out[pl.Tensor],
    fused: pl.constexpr,
    ROWS: pl.constexpr,
    OB_ROWS: pl.constexpr,
):
    return _o_proj_prefill_cube(x, scale_storage, wv, wvs, wo, wos, mid, ms, active, y, fused, True, ROWS, OB_ROWS)


@pl.jit.incore(level=pl.Level.AIC)
def o_proj_b_cube(
    x: pl.Tensor,
    scale_storage: pl.Tensor,
    wv: pl.Tensor,
    wvs: pl.Tensor,
    wo: pl.Tensor,
    wos: pl.Tensor,
    mid: pl.InOut[pl.Tensor],
    ms: pl.InOut[pl.Tensor],
    active: pl.Scalar[pl.INDEX],
    y: pl.Out[pl.Tensor],
    fused: pl.constexpr,
    ROWS: pl.constexpr,
    OB_ROWS: pl.constexpr,
):
    return _o_proj_prefill_cube(x, scale_storage, wv, wvs, wo, wos, mid, ms, active, y, fused, False, ROWS, OB_ROWS)


@pl.jit.incore(level=pl.Level.AIV)
def o_proj_a_requant(
    mid: pl.InOut[pl.Tensor],
    ms: pl.InOut[pl.Tensor],
    active: pl.Scalar[pl.INDEX],
    fused: pl.constexpr,
    ROWS: pl.constexpr,
):
    pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
    worker = pl.tile.get_block_idx()
    lane = pl.tile.get_subblock_idx()
    # Grant the first write once per lane. Later writes use the mailbox release flag 2.
    pl.system.set_intra_block(3, pipe=pl.PipeType.V)
    # FIX addresses peer UB directly. Keep every vector buffer inside
    # one allocation so the mailbox starts at the same base on both cores.
    pool = pl.tile.create([1, ROWS * 198], pl.BF16, target_memory=pl.Mem.Vec)
    mailbox = pl.tile.reshape(pl.tile.slice(pool, [1, ROWS * 128], [0, 0]), [ROWS, 128])
    raw_q = pl.tile.slice(pool, [1, ROWS * 64], [0, ROWS * 128])
    raw_s = pl.tile.slice(pool, [1, ROWS * 2], [0, ROWS * 192])
    raw_c = pl.tile.slice(pool, [1, ROWS * 4], [0, ROWS * 194])
    quant = pl.tile.reinterpret_view(raw_q, pl.INT8, shape=[ROWS * 128])
    pairs = pl.tile.reinterpret_view(raw_s, pl.UINT16, shape=[ROWS * 2])
    codes_tmp = pl.tile.reinterpret_view(raw_c, pl.UINT16, shape=[ROWS * 4])
    for panel in pl.range(worker, WORKERS, pl.tile.get_block_num()):
        for row in pl.range(0, active, ROWS):
            live = pl.min(ROWS, active - row)
            pl.system.wait_intra_block(1, pipe=pl.PipeType.V)
            pl.tile.mark_remote_written(mailbox)
            q, codes = _quant_panel(ROWS, mailbox, live, quant, pairs, codes_tmp, False, False, 1)
            if row + ROWS < active or panel + pl.tile.get_block_num() < WORKERS:
                pl.system.set_intra_block(2, pipe=pl.PipeType.V)
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
            mid = pl.store(q, [row, panel * 256 + lane * 128], mid)
            ms = pl.store(codes, [row // 16, panel * 128 + lane * 64], ms)
            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
    if fused:
        pl.system.syncall(core_type=pl.KernelType.MIX)
    return mid, ms


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def o_proj_a_group(
    x: pl.Tensor,
    xs: pl.Tensor,
    wv: pl.Tensor,
    wvs: pl.Tensor,
    wo: pl.Tensor,
    wos: pl.Tensor,
    mid: pl.InOut[pl.Tensor],
    ms: pl.InOut[pl.Tensor],
    active: pl.Scalar[pl.INDEX],
    y: pl.Out[pl.Tensor],
    fused: pl.constexpr,
    ROWS: pl.constexpr,
    OB_ROWS: pl.constexpr,
):
    mid, ms, y = o_proj_a_cube(x, xs, wv, wvs, wo, wos, mid, ms, active, y, fused, ROWS, OB_ROWS)
    mid, ms = o_proj_a_requant(mid, ms, active, fused, ROWS)
    return mid, ms, y


@pl.jit.inline(auto_scope=False)
def _pre_pipeline(
    x: pl.Tensor,
    xs: pl.Tensor,
    wv: pl.Tensor,
    wvs: pl.Tensor,
    mid: pl.Tensor,
    ms: pl.Tensor,
    active: pl.Scalar[pl.INDEX],
    wo: pl.Tensor,
    wos: pl.Tensor,
    y: pl.Tensor,
    fused: pl.constexpr,
    run_wv: pl.constexpr,
    deps: pl.Array[1, pl.TASK_ID],
    dep_count: pl.constexpr,
    ROWS: pl.constexpr,
    OB_ROWS: pl.constexpr,
):
    """Requantize grouped Wv panels and optionally consume them in the same mixed launch."""
    # Different prefill chunks can have different scale pitches. Pass a unit-stride view to the shared Cube kernel.
    scale_storage = pl.reshape(xs, [512 * pl.tensor.dim(xs, 1)])
    if run_wv:
        with pl.spmd(pl.system.available_cluster_count(), sync_start=fused, name_hint="o_proj_a",
                     deps=[deps[i] for i in range(dep_count)]) as ready:
            mid, ms, y = o_proj_a_group(
                x, scale_storage,
                wv, wvs, wo, wos,
                mid, ms,
                active,
                y,
                fused, ROWS, OB_ROWS,
            )
    else:
        with pl.spmd(pl.system.available_cluster_count(), sync_start=fused, name_hint="o_proj_b",
                     deps=[deps[i] for i in range(dep_count)]) as ready:
            mid, ms, y = o_proj_b_cube(
                x, scale_storage,
                wv, wvs, wo, wos,
                mid, ms,
                active,
                y,
                fused, ROWS, OB_ROWS,
            )
    return ready


@pl.jit.inline(auto_scope=False)
def _task(
    x: pl.Tensor,
    xs: pl.Tensor,
    wv: pl.Tensor,
    wvs: pl.Tensor,
    mid: pl.Tensor,
    ms: pl.Tensor,
    active: pl.Scalar[pl.INDEX],
    wo: pl.Tensor,
    wos: pl.Tensor,
    y: pl.Tensor,
    fused: pl.constexpr,
    run_wv: pl.constexpr,
    deps: pl.Array[1, pl.TASK_ID],
    dep_count: pl.constexpr,
):
    # The first AIV rendezvous publishes one O-B row block. Before prefetching
    # the second block the cube waits for all remaining rows to be published.
    # M=192 splits each 128-column panel across both vector lanes.
    # Larger batches overlap O-B with quantization of later Wv panels.
    # Returns the task that completes the launch(es) it issued.
    if fused:
        # A third outstanding weight read hides latency through 64 rows.
        # Each setting reserves two more slots for NZ packing.
        if active <= 16:
            ready = _m128_pipeline(x, xs, wv, wvs, mid, ms, wo, wos, y, deps, dep_count, 16, 3, 5)
        elif active <= 32:
            ready = _m128_pipeline(x, xs, wv, wvs, mid, ms, wo, wos, y, deps, dep_count, 32, 3, 5)
        elif active <= 64:
            ready = _m128_pipeline(x, xs, wv, wvs, mid, ms, wo, wos, y, deps, dep_count, 64, 3, 5)
        elif active == 192:
            ready = _small_pipeline(x, xs, wv, wvs, mid, ms, active, wo, wos, y, True, True, deps, dep_count, 192, 192, 3)
        elif active == 256:
            ready = _fused256_pipeline(x, xs, wv, wvs, mid, ms, active, wo, wos, y, True, True, deps, dep_count, 256, 256)
        elif active > 256:
            if active <= 384 or (active > 512 and active <= 576):
                ready = _tail_pipeline(x, xs, wv, wvs, mid, ms, active, wo, wos, y, True, True, deps, dep_count, 192, 192, False)
            else:
                ready = _tail_pipeline(x, xs, wv, wvs, mid, ms, active, wo, wos, y, True, True, deps, dep_count, 256, 256, False)
        elif (active + 191) // 192 * 192 <= (active + 127) // 128 * 128:
            ready = _tail_pipeline(x, xs, wv, wvs, mid, ms, active, wo, wos, y, True, True, deps, dep_count, 192, 192, False)
        else:
            ready = _tail_pipeline(x, xs, wv, wvs, mid, ms, active, wo, wos, y, True, True, deps, dep_count, 128, 256, False)
    else:
        if run_wv:
            if active <= 512:
                ready = _pre_pipeline(x, xs, wv, wvs, mid, ms, active, wo, wos, y, False, run_wv, deps, dep_count, 128, 256)
            else:
                ready = _pre_pipeline(x, xs, wv, wvs, mid, ms, active, wo, wos, y, False, run_wv, deps, dep_count, 256, 256)
        else:
            if active <= 1024:
                ready = _pre_pipeline(x, xs, wv, wvs, mid, ms, active, wo, wos, y, False, run_wv, deps, dep_count, 128, 256)
            else:
                ready = _pre_pipeline(x, xs, wv, wvs, mid, ms, active, wo, wos, y, False, run_wv, deps, dep_count, 256, 256)
    return ready


@pl.jit.inline(auto_scope=False)
def o_proj(
    x: pl.Tensor,
    xs: pl.Tensor,
    wv: pl.Tensor,
    wvs: pl.Tensor,
    wo: pl.Tensor,
    wos: pl.Tensor,
    y: pl.Tensor,
    active_rows: pl.Scalar[pl.INT32],
    prefill: pl.constexpr,
):
    """Fused Wv, MXFP8 requant and O-B; returns y and the task that completes it.

    Decode uses one mixed launch over all 32 clusters (a full-cluster barrier needs every producer
    co-resident). Prefill, or any smaller cluster count, runs Wv with requantization and O-B as two
    dependent launches. Rows at or beyond `active_rows` keep their contents, except that an empty
    projection zeroes every row of y.
    """
    rows = pl.tensor.dim(y, 0)
    active = pl.cast(active_rows, pl.INDEX)
    padded = pl.max(PAD_ROWS, (rows + PAD_ROWS - 1) // PAD_ROWS * PAD_ROWS)
    if active > 0:
        ms = pl.create_tensor([padded // 16, LOCAL_O_WIDTH // 2], dtype=pl.FP8E8M0)
        # Every path stores whole row tiles into the active prefix of y. Naming that prefix as a
        # runtime-shaped window keeps one kernel interface for all callers: a statically shaped y with
        # fewer rows than the largest tile still compiles every dispatch path.
        target = pl.slice(y, [active, D], [0, 0])
        if not prefill and pl.system.available_cluster_count() == WORKERS:
            if active > 64 and active <= 128:
                mid_nz = pl.create_tensor([128, 4096], dtype=pl.BF16, layout=pl.NZ)
                done = _m128_pipeline(x, xs, wv, wvs, mid_nz, ms, wo, wos, target, None, 0, 128, 2, 4)
            elif active > 256 and active % 256 == 0:
                # Keep each 256-row block in the format O-B consumes.
                # The MX view transfers the packed bytes without a second transpose.
                packed_mid = pl.create_tensor([padded, LOCAL_O_WIDTH], dtype=pl.FP8E8M0)
                done = _tail_pipeline(
                    x, xs, wv, wvs, packed_mid, ms, active, wo, wos, target,
                    True, True, None, 0, 256, 256, True,
                )
            else:
                mid = pl.create_tensor([padded, LOCAL_O_WIDTH], dtype=pl.FP8E4M3FN)
                done = _task(x, xs, wv, wvs, mid, ms, active, wo, wos, target, True, True, None, 0)
        else:
            mid = pl.create_tensor([padded, LOCAL_O_WIDTH], dtype=pl.FP8E4M3FN)
            ready = _task(x, xs, wv, wvs, mid, ms, active, wo, wos, target, False, True, None, 0)
            dep = pl.array.create(1, pl.TASK_ID)
            dep[0] = ready
            done = _task(x, xs, wv, wvs, mid, ms, active, wo, wos, target, False, False, dep, 1)
    else:
        # The launch count is also the loop stride, so a smaller allocation still clears every row.
        clusters = pl.system.available_cluster_count()
        with pl.spmd(clusters, name_hint="o_proj_clear") as done:
            worker = pl.tile.get_block_idx()
            for row in pl.range(worker, rows, clusters):
                y[row:row + 1, :] = pl.full([1, D], dtype=pl.BF16, value=0.0)
    return y, done


def grouped_mxfp8_linear(
    grouped: torch.Tensor,
    wo_a: torch.Tensor,
    wo_a_scale: torch.Tensor,
    *,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Evaluate the grouped MXFP8 projection from checkpoint weight rows."""
    wo_a = wo_a.transpose(-1, -2).contiguous()
    weight_scale = decode_e8m0(_weight_codes(wo_a_scale))
    weight_groups = wo_a.float().unflatten(-2, (-1, MX_GROUP))
    result = grouped.new_empty((*grouped.shape[:-1], wo_a.shape[-1]), dtype=output_dtype or grouped.dtype)
    # Bound the independent FP32 dot products to 128 token rows per contraction.
    for start in range(0, grouped.shape[0], 128):
        rows = grouped[start:start + 128]
        activation, activation_scale = _quantize_mxfp8_activation(rows, scale_alg=1)
        partials = torch.einsum("tgmk,gmkr->tgmr", activation.float(), weight_groups)
        partials = partials * activation_scale.unsqueeze(-1) * weight_scale.unsqueeze(0)
        result[start:start + 128] = partials.sum(dim=2)
    return result


def golden_grouped_output(
    grouped: torch.Tensor,
    wo_a: torch.Tensor,
    wo_a_scale: torch.Tensor,
) -> torch.Tensor:
    """Grouped W8A8 MXFP8 output GEMM with one BF16 output cast."""
    return grouped_mxfp8_linear(grouped, wo_a, wo_a_scale, output_dtype=torch.bfloat16)


def golden_o_proj(
    attn_out: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    wo_a: torch.Tensor,
    wo_b: torch.Tensor,
    wo_b_scale: torch.Tensor | None,
    *,
    wo_a_scale: torch.Tensor,
    output_dtype: torch.dtype | None = None,
    sequential_projection: bool = False,
) -> torch.Tensor:
    wo_b = wo_b.T.contiguous()
    if wo_b_scale is not None:
        wo_b_scale = pack_mx_b_scale(_weight_codes(wo_b_scale))
    rope_dim = cos.shape[-1] * 2
    tail = rope_interleave(attn_out[..., -rope_dim:], cos, sin, inverse=True)
    attn_out = torch.cat((attn_out[..., :-rope_dim], tail), dim=-1)
    groups = wo_a.shape[0]
    grouped = attn_out.flatten(-2).unflatten(-1, (groups, -1))
    latent = golden_grouped_output(grouped, wo_a, wo_a_scale)
    if sequential_projection and wo_b_scale is not None:
        projected = golden_gemm_bf16_via_mxfp8_to_bf16_sequential(latent.flatten(-2), wo_b, wo_b_scale, scale_alg=1)
    else:
        projected = golden_mxfp8_linear_grouped_sum(latent.flatten(-2), wo_b, wo_b_scale, output_dtype=torch.bfloat16, scale_alg=1)
    return projected.to(output_dtype or torch.bfloat16)


def _weight_codes(pairs):
    """Expand two adjacent K32 exponents per INT16 into logical [K/32, N] rows."""
    codes = pairs.transpose(-1, -2).contiguous().view(torch.uint8)
    return codes.transpose(-1, -2).contiguous()


@pl.jit.inline(auto_scope=False)
def retire_prefill_signals(
    completion_anchor: pl.Tensor,
    arrived: pld.DistributedTensor,
    group_base: pl.Scalar[pl.INT32],
    group_rank: pl.Scalar[pl.INT32],
    group_size: pl.constexpr,
    projected: pl.constexpr,
):
    """Clear ready and consumed signals at a serialized entry boundary."""
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="o_proj_retire_cp_signals", allow_early_resolve=False):
        if projected:
            anchor = pl.read(completion_anchor, [0, 0])
        else:
            anchor = pl.read(completion_anchor, [0, 0, 0])
        for peer in pl.range(group_size):
            pld.system.notify(
                arrived, peer=group_base + group_rank, offsets=[peer, 0],
                value=0, op=pld.NotifyOp.Set,
            )
        if projected:
            pl.write(completion_anchor, [0, 0], anchor)
        else:
            pl.write(completion_anchor, [0, 0, 0], anchor)
    return completion_anchor


@pl.jit(auto_scope=False)
def o_proj_validation(
    payload: pl.Tensor[[O_PAD_ROWS, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN],
    scales: pl.Tensor[[LOCAL_H * (HEAD_DIM // 64), O_SCALE_ROWS], pl.INT16],
    wo_a: pl.Tensor[[LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], pl.INT16],
    wo_b: pl.Tensor[[D, LOCAL_O_WIDTH], pl.FP8E4M3FN],
    wo_b_scale: pl.Tensor[[LOCAL_O_WIDTH // 64, D], pl.INT16],
    output: pl.InOut[pl.Tensor[[T_DYN, D], pl.BF16]],
    num_tokens: pl.Scalar[pl.INT32],
    prefill: pl.constexpr,
):
    payload.bind_dynamic(0, O_PAD_ROWS)
    scales.bind_dynamic(1, O_SCALE_ROWS)
    output.bind_dynamic(0, T_DYN)
    projected, _done = o_proj(
        payload, scales, wo_a, wo_a_scale, wo_b, wo_b_scale, output, num_tokens, prefill,
    )
    return projected


def build_o_proj_specs(
    active_tokens: int,
    *,
    pad_to_tile: bool,
    prefill: bool,
):
    """Build deterministic output-projection fixtures with padded inactive rows."""
    from golden import ScalarSpec, TensorSpec
    from quant import quantize_o_projection_weight

    tokens = max(16, (active_tokens + 15) // 16 * 16) if pad_to_tile else active_tokens
    padded = max(16, (tokens + 15) // 16 * 16)
    values = {}

    def inputs():
        if not values:
            generator = torch.Generator().manual_seed(17)
            from quant import encode_e8m0
            heads = torch.randn(padded, LOCAL_H, HEAD_DIM, generator=generator).bfloat16()
            # Vary exponents by row: a compact scale-panel stride would reuse another row's codes.
            heads *= torch.exp2((torch.arange(padded) % 5 - 2).float())[:, None, None]
            heads[active_tokens:] = 0
            payload, scale = _quantize_mxfp8_activation(heads, scale_alg=1)
            pairs = encode_e8m0(scale).view(torch.int16).reshape(padded, LOCAL_O_GROUPS, O_GROUP_IN // 64)
            wo_a = torch.randn(LOCAL_O_GROUPS, O_LORA, O_GROUP_IN, generator=generator) / O_GROUP_IN**0.5
            wo_a, wo_a_scale = quantize_o_projection_weight(wo_a.bfloat16())
            wo_b = torch.randn(D, LOCAL_O_WIDTH, generator=generator) / LOCAL_O_WIDTH**0.5
            wo_b, wo_b_scale = quantize_o_projection_weight(wo_b)
            values.update(
                payload=payload.reshape(padded, -1), scales=pairs.reshape(padded, -1).T.contiguous(),
                wo_a=wo_a, wo_a_scale=wo_a_scale, wo_b=wo_b, wo_b_scale=wo_b_scale,
            )
        return values

    shapes = (
        ("payload", [padded, LOCAL_H * HEAD_DIM], torch.float8_e4m3fn),
        ("scales", [LOCAL_H * (HEAD_DIM // 64), padded], torch.int16),
        ("wo_a", [LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], torch.float8_e4m3fn),
        ("wo_a_scale", [LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], torch.int16),
        ("wo_b", [D, LOCAL_O_WIDTH], torch.float8_e4m3fn),
        ("wo_b_scale", [LOCAL_O_WIDTH // 64, D], torch.int16),
    )
    specs = [TensorSpec(name, shape, dtype, init_value=lambda name=name: inputs()[name])
             for name, shape, dtype in shapes]
    return specs + [
        TensorSpec("output", [tokens, D], torch.bfloat16, init_value=13.0),
        ScalarSpec("num_tokens", torch.int32, active_tokens),
    ]


def golden_o_proj_validation(tensors):
    """Project active rows to BF16; an empty projection zeroes every row, other rows keep the sentinel."""
    active = int(tensors["num_tokens"])
    if active == 0:
        tensors["output"].zero_()
        return
    values = tensors["payload"][:active].float().reshape(active, LOCAL_O_GROUPS, O_GROUP_IN // MX_GROUP, MX_GROUP)
    pairs = tensors["scales"][:, :active].T.contiguous().reshape(active, LOCAL_O_GROUPS, -1)
    scales = decode_e8m0(pairs.view(torch.uint8))
    weight = tensors["wo_a"].transpose(-1, -2).contiguous().float().unflatten(-2, (-1, MX_GROUP))
    weight_scale = decode_e8m0(_weight_codes(tensors["wo_a_scale"]))
    latent = torch.empty(active, LOCAL_O_GROUPS, O_LORA, dtype=torch.bfloat16)
    for start in range(0, active, 128):
        block = slice(start, min(start + 128, active))
        dot = torch.einsum("tgmk,gmkr->tgmr", values[block], weight)
        latent[block] = (dot * scales[block].unsqueeze(-1) * weight_scale).sum(dim=2)
    result = golden_gemm_bf16_via_mxfp8_to_bf16_sequential(
        latent.flatten(1), tensors["wo_b"].T.contiguous(), pack_mx_b_scale(_weight_codes(tensors["wo_b_scale"])), scale_alg=1,
    )
    tensors["output"][:active].copy_(result)


def compare_o_proj(
    actual,
    expected,
    *,
    inputs,
    compare,
    **kwargs,
):
    """Check active rows, the final partial group, and that the padding keeps its uploaded sentinel."""

    active = int(inputs["num_tokens"])
    passed, detail = True, "no active rows"
    if active:
        passed, detail = compare(actual[:active], expected[:active], inputs=inputs, **kwargs)
    if passed and active > 128 and active % 128:
        tail = slice(active // 128 * 128, active)
        passed, detail = compare(actual[tail], expected[tail], inputs=inputs, **kwargs)
        if not passed:
            return False, f"final projection rows: {detail}"
    if not torch.equal(actual[active:], expected[active:]):
        return False, "projection wrote beyond the valid output rows"
    return passed, detail


if __name__ == "__main__":
    import argparse
    import functools
    from golden import ratio_allclose, run

    parser = argparse.ArgumentParser(description="V4.1 MX32 output projection validation")
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a5"], default="a5")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--tokens", type=int, help="active rows for a single case")
    parser.add_argument("--unpadded", action="store_true", help="size the output to exactly the active rows")
    parser.add_argument("--prefill", action="store_true", help="exercise consecutive Wv and O-B instead of fused decode")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--runtime-dir", help="replay this precompiled build directory instead of compiling")
    parser.add_argument("--save-data", action="store_true")
    args = parser.parse_args()
    if args.tokens is not None and args.tokens < 0:
        parser.error("tokens must be nonnegative")
    cases = (
        (0, True, False), (1, True, False), (17, True, False), (32, False, False), (64, False, False),
        (72, False, False), (80, False, False), (80, False, True), (81, False, False), (128, False, False),
        (129, True, False), (129, True, True), (256, False, False), (384, False, False),
        (512, False, False), (1025, False, True),
    )
    if args.tokens is not None:
        cases = ((args.tokens, not args.unpadded, args.prefill),)
    elif args.prefill:
        cases = tuple(case for case in cases if case[2])
    if args.runtime_dir is not None and len(cases) != 1:
        parser.error("--runtime-dir replays one case; combine it with --tokens")
    for active, padded, prefill in cases:
        print(f"[O_PROJ] active={active}, padded={padded}, prefill={prefill}", flush=True)
        result = run(
            a5_default_runtime="host_build_graph",
            fn=o_proj_validation.specialize(num_tokens=pl.RUNTIME, prefill=prefill),
            specs=build_o_proj_specs(active, pad_to_tile=padded, prefill=prefill),
            golden_fn=golden_o_proj_validation,
            compare_fn={
                "output": functools.partial(compare_o_proj, compare=ratio_allclose(atol=1e-2, rtol=1.0 / 128)),
            },
            config={
                "backend_type": args.backend_type, "execution_mode": args.execution_mode, "device_id": args.device,
            },
            compile_only=args.compile_only,
            runtime_dir=args.runtime_dir,
            save_data=args.save_data,
        )
        if not result.passed:
            raise SystemExit(result.error or 1)
