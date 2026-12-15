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

# tiling
WORKERS = 32
PAD_ROWS = 256
DEC_TILE = 256
# Two vector lanes each consume a whole number of 16-row MX scale blocks.
DEC_ROW_TILES = tuple(range(32, DEC_TILE + 1, 32))


@pl.jit.inline(auto_scope=False)
def _quant_panel(
    tile_rows: pl.constexpr,
    rounded: pl.Tile[[tile_rows, 128], pl.BF16, pl.Mem.Vec],  # noqa: F821
    valid_rows: pl.Scalar[pl.INDEX],
    quant_bytes: pl.Tile[[tile_rows * 128], pl.INT8, pl.Mem.Vec],  # noqa: F821
    scale_pairs: pl.Tile[[tile_rows * 2], pl.UINT16, pl.Mem.Vec],  # noqa: F821
    row_codes: pl.Tile[[tile_rows * 4], pl.UINT16, pl.Mem.Vec],  # noqa: F821
):
    flat = pl.reshape(rounded, [tile_rows * 128])
    scale_bytes = pl.reinterpret_view(scale_pairs, pl.UINT8, shape=[tile_rows * 4])
    quant_words = pl.reinterpret_view(quant_bytes, pl.UINT32, shape=[tile_rows * 32])
    scale_blocks = (valid_rows + 15) // 16
    pair_count = (valid_rows + 1) // 2
    with pl.reg_scope(auto_sync=False):
        q_zero_row = pl.reg.broadcast(0, lanes=4, dtype=pl.UINT16)
        # Process two rows as eight independent 32-value MX groups.
        for q_pair in pl.hardware_loop(pair_count):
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
            # Store the two adjacent 32-byte scale planes with an explicit unit block stride.
            _scales_stored = pl.reg.store(
                scale_pairs, offset=q_block * 32, value=q_packed, mask=q_valid, block_stride=1
            )
    quantized = pl.reshape(quant_bytes, [tile_rows, 128])
    quantized = pl.reinterpret_view(quantized, pl.FP8E4M3FN)
    scale = pl.reshape(scale_bytes, [tile_rows // 16, 128 // 2])
    scale = pl.reinterpret_view(scale, pl.FP8E8M0)
    return quantized, scale


@pl.jit.inline(auto_scope=False)
def _quantize_nz(
    height: pl.constexpr,
    flat: pl.Tile[[height * 128], pl.BF16, pl.Mem.Vec],  # noqa: F821
    tmp_flat: pl.Tile[[height * 64], pl.BF16, pl.Mem.Vec],  # noqa: F821
    pairs: pl.Tile[[height * 2], pl.UINT16, pl.Mem.Vec],  # noqa: F821
    q_nz: pl.Tile[[height, 64], pl.BF16, pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one)],  # noqa: F821
):
    """Quantize two BF16 rows at a time and pack their MX scales and padded NZ panels."""
    quant_words = pl.tile.reinterpret_view(tmp_flat, pl.UINT32, shape=[height * 32])
    with pl.reg_scope(auto_sync=False):
        for q_pair in pl.hardware_loop(height // 2):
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
            packed = pl.reg.convert(q_codes, dtype=pl.UINT8, saturate=False)
            packed16 = pl.reg.interpret_cast(packed, dtype=pl.UINT16)
            idx = pl.reg.index_gen(0, lanes=4, dtype=pl.UINT16)
            mask4 = pl.reg.full_mask(lanes=4)
            parity = pl.reg.bitwise_and(idx, pl.reg.broadcast(1, lanes=4, dtype=pl.UINT16))
            plane = pl.reg.shift_lefts(parity, 4, mask4)
            local_row = pl.reg.shift_rights(idx, 1, mask4)
            sf_idx = pl.reg.bitwise_or(plane, local_row)
            scattered = pl.reg.scatter(pairs, sf_idx, packed16, mask4, base_offset=q_pair * 2 + q_pair // 8 * 16)
        pl.reg.mem_bar("VST_VLD")
        for rr in pl.hardware_loop(height):
            row_words = pl.reg.load(tmp_flat, offset=rr * 64, lanes=64)
            nz_written = pl.reg.store(q_nz, offset=rr * 16, value=row_words, block_stride=height + 1)
    return q_nz, pairs


@pl.jit.incore(level=pl.Level.AIC)
def _compact_cube(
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
    ROWS: pl.constexpr,
):
    """Reuse the K256 input for both N128 Wv products, then recycle their four slots for O-B."""
    worker = pl.tile.get_block_idx()
    live = pl.min(ROWS, active)
    group = worker // 4
    for slot in pl.unroll(4):
        pl.system.set_intra_block(pl.cast(slot, pl.INT32), pipe=pl.PipeType.MTE1)
        pl.system.set_intra_block(pl.cast(16 + slot, pl.INT32), pipe=pl.PipeType.MTE1)
    # Events 0/1 release the right operands. Events 2/3 release the shared left
    # operand after the second N128 product has consumed it.
    for bank in pl.unroll(2):
        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, bank + 2, core_type=pl.KernelType.AIC)
    for stage in pl.unroll(4):
        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage, core_type=pl.KernelType.AIC)
    # Two Wv scale stages (events 4/5), four K1024 chunks.
    for stage in pl.unroll(4, 6):
        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage, core_type=pl.KernelType.AIC)
    scales = pl.tensor.view(wvs, [512, 1024])
    mailbox: pl.Tile[[ROWS, 128], pl.BF16, pl.MemRef("compact_epi", slots=4)[0], pl.Mem.Vec] = pl.tile.create([ROWS, 128], pl.BF16, target_memory=pl.Mem.Vec)
    acc0 = pl.create_tile([ROWS, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)
    acc1 = pl.create_tile([ROWS, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)
    for chunk in pl.unroll(4):
        sf_stage = chunk % 2
        for tick_in_chunk in pl.range(4):
            tick = chunk * 4 + tick_in_chunk
            slot = tick_in_chunk
            k = tick * 256
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, slot, core_type=pl.KernelType.AIC)
            a_in: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("compact_a", slots=4)[slot], pl.Mem.Mat] = pl.load(x, [0, group * 4096 + k], [ROWS, 256], valid_shape=[live, 256], target_memory=pl.Mem.Mat)
            pl.tile.set_validshape(a_in, ROWS, 256)
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, slot, core_type=pl.KernelType.AIC)
            if tick_in_chunk == 0:
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 4 + sf_stage, core_type=pl.KernelType.AIC)
                if sf_stage == 0:
                    a_sf: pl.Tile[[16, ROWS], pl.INT16, pl.MemRef("compact_sfa0"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.load(xs, [group * 64 + k // 64, 0], [16, ROWS], valid_shape=[16, live], target_memory=pl.Mem.Mat)
                else:
                    a_sf: pl.Tile[[16, ROWS], pl.INT16, pl.MemRef("compact_sfa1"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.load(xs, [group * 64 + k // 64, 0], [16, ROWS], valid_shape=[16, live], target_memory=pl.Mem.Mat)
                if sf_stage == 0:
                    b_sf: pl.Tile[[16, 256], pl.INT16, pl.MemRef("compact_sfb0"), pl.Mem.Mat] = pl.load(scales, [group * 64 + k // 64, worker % 4 * 256], [16, 256], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                else:
                    b_sf: pl.Tile[[16, 256], pl.INT16, pl.MemRef("compact_sfb1"), pl.Mem.Mat] = pl.load(scales, [group * 64 + k // 64, worker % 4 * 256], [16, 256], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                pl.tile.set_validshape(a_sf, 16, ROWS)
                pl.tile.set_validshape(b_sf, 16, 256)
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 4 + sf_stage, core_type=pl.KernelType.AIC)
            if tick == 15:
                ob_sf: pl.Tile[[128, 160], pl.INT16, pl.MemRef("compact_osf"), pl.Mem.Mat] = pl.load(wos, [0, worker * 160], [128, 160], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 6, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, slot, core_type=pl.KernelType.AIC)
            a_read: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("compact_a", slots=4)[slot], pl.Mem.Mat] = pl.tile.create([ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
            b_read: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("compact_b", slots=4)[slot], pl.Mem.Mat] = pl.tile.create([256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
            if sf_stage == 0:
                a_scale: pl.Tile[[ROWS, 32], pl.FP8E8M0, pl.MemRef("compact_sfa0"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([ROWS, 32], pl.FP8E8M0, target_memory=pl.Mem.Mat)
            else:
                a_scale: pl.Tile[[ROWS, 32], pl.FP8E8M0, pl.MemRef("compact_sfa1"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([ROWS, 32], pl.FP8E8M0, target_memory=pl.Mem.Mat)
            if sf_stage == 0:
                b_scale: pl.Tile[[32, 256], pl.FP8E8M0, pl.MemRef("compact_sfb0"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([32, 256], pl.FP8E8M0, target_memory=pl.Mem.Mat)
            else:
                b_scale: pl.Tile[[32, 256], pl.FP8E8M0, pl.MemRef("compact_sfb1"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([32, 256], pl.FP8E8M0, target_memory=pl.Mem.Mat)
            bt = pl.tile.transpose_view(b_read)
            if tick == 15:
                pl.system.wait_intra_block(9, pipe=pl.PipeType.FIX)
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 2 + tick % 2, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
            lhs0: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("compact_left_ob", slots=2)[tick % 2], pl.Mem.Left] = pl.tile.extract(a_read, 0, 0, [ROWS, 256], target_memory=pl.Mem.Left)
            pl.system.wait_intra_block(pl.cast(slot, pl.INT32), pipe=pl.PipeType.MTE1)
            rhs0: pl.Tile[[256, 128], pl.FP8E4M3FN, pl.MemRef("compact_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(bt, 0, 0, [256, 128], target_memory=pl.Mem.Right)
            if tick_in_chunk == 0:
                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 4 + sf_stage, core_type=pl.KernelType.AIC)
            ls0: pl.Tile[[ROWS, 8], pl.FP8E8M0, pl.MemRef("compact_ls", slots=2)[tick % 2], pl.Mem.LeftScale] = pl.tile.extract(a_scale, 0, tick_in_chunk * 8, [ROWS, 8], target_memory=pl.Mem.LeftScale)
            rs0: pl.Tile[[8, 128], pl.FP8E8M0, pl.MemRef("compact_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(b_scale, tick_in_chunk * 8, 0, [8, 128], target_memory=pl.Mem.RightScale)
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
            pl.system.set_intra_block(pl.cast(slot, pl.INT32), pipe=pl.PipeType.MTE1)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
            if tick == 0:
                acc0 = pl.matmul_mx(lhs0, ls0, rhs0, rs0, acc_phase=pl.AccPhase.Partial)
            elif tick == 15:
                acc0 = pl.matmul_mx_acc(acc0, lhs0, ls0, rhs0, rs0, acc_phase=pl.AccPhase.Final)
                pl.tpush_to_aiv(acc0, split=0, dst=mailbox, aiv_subblockid=0, st_phase=pl.STPhase.Final)
                pl.system.set_intra_block(9, pipe=pl.PipeType.FIX)
            else:
                acc0 = pl.matmul_mx_acc(acc0, lhs0, ls0, rhs0, rs0, acc_phase=pl.AccPhase.Partial)
            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
            if tick == 15:
                pl.system.wait_intra_block(25, pipe=pl.PipeType.FIX)
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
            pl.system.wait_intra_block(pl.cast(16 + slot, pl.INT32), pipe=pl.PipeType.MTE1)
            rhs1: pl.Tile[[256, 128], pl.FP8E4M3FN, pl.MemRef("compact_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(bt, 0, 128, [256, 128], target_memory=pl.Mem.Right)
            rs1: pl.Tile[[8, 128], pl.FP8E8M0, pl.MemRef("compact_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(b_scale, tick_in_chunk * 8, 128, [8, 128], target_memory=pl.Mem.RightScale)
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
            pl.system.set_intra_block(pl.cast(16 + slot, pl.INT32), pipe=pl.PipeType.MTE1)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
            if tick == 0:
                acc1 = pl.matmul_mx(lhs0, ls0, rhs1, rs1, acc_phase=pl.AccPhase.Partial)
            elif tick == 15:
                acc1 = pl.matmul_mx_acc(acc1, lhs0, ls0, rhs1, rs1, acc_phase=pl.AccPhase.Final)
                pl.tpush_to_aiv(acc1, split=0, dst=mailbox, aiv_subblockid=1, st_phase=pl.STPhase.Final)
                pl.system.set_intra_block(25, pipe=pl.PipeType.FIX)
            else:
                acc1 = pl.matmul_mx_acc(acc1, lhs0, ls0, rhs1, rs1, acc_phase=pl.AccPhase.Partial)
            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 2 + tick % 2, core_type=pl.KernelType.AIC)
            # Give the vector lanes each weight slot immediately after its last Wv read.
            if tick >= 12:
                pl.system.set_intra_block(pl.cast(4 + slot, pl.INT32), pipe=pl.PipeType.MTE1)
                pl.system.set_intra_block(pl.cast(20 + slot, pl.INT32), pipe=pl.PipeType.MTE1)
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, slot, core_type=pl.KernelType.AIC)
            if tick_in_chunk == 3:
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 4 + sf_stage, core_type=pl.KernelType.AIC)
    for bank in pl.unroll(2):
        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, bank + 2, core_type=pl.KernelType.AIC)
    for stage in pl.unroll(4):
        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage, core_type=pl.KernelType.AIC)
    for stage in pl.unroll(4, 6):
        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage, core_type=pl.KernelType.AIC)
    # Slot 0 holds the local Wv result for O-B. Slots 1 to 3 start empty.
    for stage in pl.unroll(1, 4):
        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage, core_type=pl.KernelType.AIC)
    ob_acc = pl.create_tile([ROWS, 160], dtype=pl.FP32, target_memory=pl.Mem.Acc)
    ob_scale: pl.Tile[[256, 160], pl.FP8E8M0, pl.MemRef("compact_osf"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([256, 160], pl.FP8E8M0, target_memory=pl.Mem.Mat)
    # Event 6 completes the O-B weight scale load issued with the last Wv panel.
    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 6, core_type=pl.KernelType.AIC)
    mid_live = pl.tensor.view(mid, [ROWS, 8192], offsets=[0, 0])
    mid_nz = pl.tensor.view(mid_live, [ROWS * 2048, 4], layout=pl.MX_A_ZZ)
    scale_nz = pl.tensor.view(ms, [ROWS // 16, 4096], offsets=[0, 0])
    obs = pl.tensor.view(scale_nz, [ROWS * 64, 4], layout=pl.MX_A_ZZ)
    early_a: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("compact_a", slots=4)[0], pl.Mem.Mat] = pl.tile.create([ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
    # The vector lanes assemble adjacent [ROWS, 4] scale panels in slot 0.
    local_scale: pl.Tile[[2 * ROWS, 4], pl.FP8E8M0, pl.MemRef("compact_oas", slots=4)[0], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([2 * ROWS, 4], pl.FP8E8M0, target_memory=pl.Mem.Mat)
    # Wait for both weight stripes of the local O-B panel.
    pl.system.wait_intra_block(pl.cast(4, pl.INT32), pipe=pl.PipeType.MTE1)
    pl.system.wait_intra_block(pl.cast(20, pl.INT32), pipe=pl.PipeType.MTE1)
    for half in pl.unroll(2):
        bank = half
        # Each lane signals its local K128 activation and scales independently.
        if half == 1:
            pl.system.wait_intra_block(27, pipe=pl.PipeType.MTE1)
        else:
            pl.system.wait_intra_block(11, pipe=pl.PipeType.MTE1)
        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
        left: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef("compact_left_ob", slots=2)[bank], pl.Mem.Left] = pl.tile.extract(early_a, 0, half * 128, [ROWS, 128], target_memory=pl.Mem.Left)
        ob_b_read: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("compact_b", slots=4)[0], pl.Mem.Mat] = pl.tile.create([160, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
        ob_bt = pl.tile.transpose_view(ob_b_read)
        ob_right: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef("compact_right", slots=2)[bank], pl.Mem.Right] = pl.tile.extract(ob_bt, half * 128, 0, [128, 160], target_memory=pl.Mem.Right)
        ob_ls: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef("compact_ls", slots=2)[bank], pl.Mem.LeftScale] = pl.tile.extract(local_scale, half * ROWS, 0, [ROWS, 4], target_memory=pl.Mem.LeftScale)
        ob_rs: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef("compact_rs", slots=2)[bank], pl.Mem.RightScale] = pl.tile.extract(ob_scale, worker * 8 + half * 4, 0, [4, 160], target_memory=pl.Mem.RightScale)
        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
        if half == 0:
            ob_acc = pl.matmul_mx(left, ob_ls, ob_right, ob_rs, acc_phase=pl.AccPhase.Partial)
        else:
            ob_acc = pl.matmul_mx_acc(ob_acc, left, ob_ls, ob_right, ob_rs, acc_phase=pl.AccPhase.Partial)
        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
        if half == 0:
            # Synchronize both published halves once while the second local MAD is in flight.
            pl.system.wait_intra_block(13, pipe=pl.PipeType.MTE2)
            pl.system.wait_intra_block(29, pipe=pl.PipeType.MTE2)
            pl.system.sync_set(1, pipe=pl.PipeType.MTE2, ffts_mode=0, core_type=pl.KernelType.AIC)
            pl.system.sync_wait(1, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
    pl.system.set_intra_block(4, pipe=pl.PipeType.MTE1)
    pl.system.set_intra_block(20, pipe=pl.PipeType.MTE1)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
    for ob_cycle in pl.range(8):
        for sub in pl.unroll(4):
            step = ob_cycle * 4 + sub + 1
            if step < 31:
                slot = (sub + 1) % 4
                col = (worker + step) % 32 * 256
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, slot, core_type=pl.KernelType.AIC)
                next_a2: pl.Tile[[ROWS * 64, 4], pl.FP8E8M0, pl.MemRef("compact_a", slots=4)[slot], pl.Mem.Mat] = pl.load(mid_nz, [(worker + step) % 32 * (ROWS * 64), 0], [ROWS * 64, 4], target_memory=pl.Mem.Mat)
                oa_sf_loaded: pl.Tile[[2 * ROWS, 4], pl.FP8E8M0, pl.MemRef("compact_oas", slots=4)[slot], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.load(obs, [(worker + step) % 32 * (ROWS * 2), 0], [2 * ROWS, 4], target_memory=pl.Mem.Mat)
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, slot, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, slot, core_type=pl.KernelType.AIC)
                pl.system.wait_intra_block(pl.cast(4 + slot, pl.INT32), pipe=pl.PipeType.MTE1)
                pl.system.wait_intra_block(pl.cast(20 + slot, pl.INT32), pipe=pl.PipeType.MTE1)
                for half in pl.unroll(2):
                    bank = half
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                    ob_a_read: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("compact_a", slots=4)[slot], pl.Mem.Mat] = pl.tile.create([ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                    ob_b_read: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("compact_b", slots=4)[slot], pl.Mem.Mat] = pl.tile.create([160, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                    ob_bt = pl.tile.transpose_view(ob_b_read)
                    left: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef("compact_left_ob", slots=2)[bank], pl.Mem.Left] = pl.tile.extract(ob_a_read, 0, half * 128, [ROWS, 128], target_memory=pl.Mem.Left)
                    ob_right: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef("compact_right", slots=2)[bank], pl.Mem.Right] = pl.tile.extract(ob_bt, half * 128, 0, [128, 160], target_memory=pl.Mem.Right)
                    ob_ls: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef("compact_ls_ob", slots=2)[bank], pl.Mem.LeftScale] = pl.tile.extract(oa_sf_loaded, half * ROWS, 0, [ROWS, 4], target_memory=pl.Mem.LeftScale)
                    ob_rs: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef("compact_rs", slots=2)[bank], pl.Mem.RightScale] = pl.tile.extract(ob_scale, col // 64 * 2 + half * 4, 0, [4, 160], target_memory=pl.Mem.RightScale)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                    ob_acc = pl.matmul_mx_acc(ob_acc, left, ob_ls, ob_right, ob_rs, acc_phase=pl.AccPhase.Partial)
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                pl.system.set_intra_block(pl.cast(4 + slot, pl.INT32), pipe=pl.PipeType.MTE1)
                pl.system.set_intra_block(pl.cast(20 + slot, pl.INT32), pipe=pl.PipeType.MTE1)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, slot, core_type=pl.KernelType.AIC)
    slot = 31 % 4
    col = (worker + 31) % 32 * 256
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, slot, core_type=pl.KernelType.AIC)
    next_a2: pl.Tile[[ROWS * 64, 4], pl.FP8E8M0, pl.MemRef("compact_a", slots=4)[slot], pl.Mem.Mat] = pl.load(mid_nz, [(worker + 31) % 32 * (ROWS * 64), 0], [ROWS * 64, 4], target_memory=pl.Mem.Mat)
    next_sf2: pl.Tile[[2 * ROWS, 4], pl.FP8E8M0, pl.MemRef("compact_oas", slots=4)[slot], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.load(obs, [(worker + 31) % 32 * (ROWS * 2), 0], [2 * ROWS, 4], target_memory=pl.Mem.Mat)
    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, slot, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, slot, core_type=pl.KernelType.AIC)
    pl.system.wait_intra_block(pl.cast(4 + slot, pl.INT32), pipe=pl.PipeType.MTE1)
    pl.system.wait_intra_block(pl.cast(20 + slot, pl.INT32), pipe=pl.PipeType.MTE1)
    last_b: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("compact_b", slots=4)[slot], pl.Mem.Mat] = pl.tile.create([160, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
    ob_bt = pl.tile.transpose_view(last_b)
    ob_a_read: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("compact_a", slots=4)[slot], pl.Mem.Mat] = pl.tile.create([ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
    # Finish both K halves before splitting the N160 result for aligned stores.
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
    ob_right0: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef("compact_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(ob_bt, 0, 0, [128, 160], target_memory=pl.Mem.Right)
    ob_rs0: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef("compact_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(ob_scale, col // 64 * 2, 0, [4, 160], target_memory=pl.Mem.RightScale)
    ob_left0: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef("compact_left_ob", slots=2)[0], pl.Mem.Left] = pl.tile.extract(ob_a_read, 0, 0, [ROWS, 128], target_memory=pl.Mem.Left)
    ob_ls0: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef("compact_ls", slots=2)[0], pl.Mem.LeftScale] = pl.tile.extract(next_sf2, 0, 0, [ROWS, 4], target_memory=pl.Mem.LeftScale)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
    ob_acc = pl.matmul_mx_acc(ob_acc, ob_left0, ob_ls0, ob_right0, ob_rs0, acc_phase=pl.AccPhase.Partial)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
    ob_right1: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef("compact_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(ob_bt, 128, 0, [128, 160], target_memory=pl.Mem.Right)
    ob_rs1: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef("compact_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(ob_scale, col // 64 * 2 + 4, 0, [4, 160], target_memory=pl.Mem.RightScale)
    ob_left1: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef("compact_left_ob", slots=2)[1], pl.Mem.Left] = pl.tile.extract(ob_a_read, 0, 128, [ROWS, 128], target_memory=pl.Mem.Left)
    ob_ls1: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef("compact_ls", slots=2)[1], pl.Mem.LeftScale] = pl.tile.extract(next_sf2, ROWS, 0, [ROWS, 4], target_memory=pl.Mem.LeftScale)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
    ob_acc = pl.matmul_mx_acc(ob_acc, ob_left1, ob_ls1, ob_right1, ob_rs1)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
    # Place the N128 store on a 128-byte boundary for both panel parities.
    if worker % 2 == 0:
        even_main = pl.tile.slice(ob_acc, [ROWS, 128], [0, 0], valid_shape=[live, 128])
        y = pl.store(even_main, [0, worker * 160], y)
        even_edge = pl.tile.slice(ob_acc, [ROWS, 32], [0, 128], valid_shape=[live, 32])
        y = pl.store(even_edge, [0, worker * 160 + 128], y)
    else:
        odd_edge = pl.tile.slice(ob_acc, [ROWS, 32], [0, 0], valid_shape=[live, 32])
        y = pl.store(odd_edge, [0, worker * 160], y)
        odd_main = pl.tile.slice(ob_acc, [ROWS, 128], [0, 32], valid_shape=[live, 128])
        y = pl.store(odd_main, [0, worker * 160 + 32], y)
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
def _compact_vector(
    wv: pl.Tensor,
    wo: pl.Tensor,
    mid: pl.InOut[pl.Tensor],
    ms: pl.InOut[pl.Tensor],
    active: pl.Scalar[pl.INDEX],
    ROWS: pl.constexpr,
):
    pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
    worker = pl.tile.get_block_idx()
    lane = pl.tile.get_subblock_idx()
    weight = pl.tensor.view(wv, [LOCAL_O_WIDTH, 4096])
    for stage in pl.unroll(3):
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, stage)
    for stage in pl.unroll(3, 5):
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, stage)
    for tick in pl.unroll(2):
        raw_w: pl.Tile[[128, 256], pl.FP8E4M3FN, pl.MemRef("compact_epi", slots=4)[tick], pl.Mem.Vec] = pl.tile.load(weight, [worker * 256 + lane * 128, tick * 256], [128, 256], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 2 + tick)
    for cycle in pl.range(8):
        for phase in pl.unroll(2):
            tick = cycle * 2 + phase
            raw_slot = phase % 2
            l1_slot = tick % 4
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 2 + raw_slot)
            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 3 + raw_slot)
            raw: pl.Tile[[128, 256], pl.FP8E4M3FN, pl.MemRef("compact_epi", slots=4)[raw_slot], pl.Mem.Vec] = pl.tile.create([128, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Vec)
            packed = pl.tile.reinterpret_view(pl.tile.reinterpret_view(raw, pl.INT8), pl.BF16, shape=[16384])
            # Select a fixed compact NZ view for each raw slot.
            if raw_slot == 0:
                nz: pl.Tile[[128, 128], pl.BF16, pl.MemRef("compact_epi", slots=4)[2], pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one)] = pl.tile.create([128, 128], pl.BF16, target_memory=pl.Mem.Vec)
            else:
                nz: pl.Tile[[128, 128], pl.BF16, pl.MemRef("compact_epi", slots=4)[3], pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one)] = pl.tile.create([128, 128], pl.BF16, target_memory=pl.Mem.Vec)
            with pl.reg_scope(auto_sync=False):
                for row in pl.hardware_loop(128):
                    words_wv = pl.reg.load(packed, offset=row * 128, lanes=128)
                    written_wv = pl.reg.store(nz, offset=row * 16, value=words_wv, block_stride=129)
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 2 + raw_slot)
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 3 + raw_slot)
            if tick + 2 < 16:
                pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 2 + raw_slot)
                next_raw: pl.Tile[[128, 256], pl.FP8E4M3FN, pl.MemRef("compact_epi", slots=4)[raw_slot], pl.Mem.Vec] = pl.tile.load(weight, [worker * 256 + lane * 128, (tick + 2) * 256], [128, 256], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 2 + raw_slot)
            else:
                o_step = tick + 2 - 16
                col_k = (worker + o_step) % 32 * 256
                raw_o: pl.Tile[[80, 256], pl.FP8E4M3FN, pl.MemRef("compact_o_raw", slots=2)[o_step], pl.Mem.Vec] = pl.tile.load(wo, [worker * 160 + lane * 80, col_k], [80, 256], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, o_step)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 3 + raw_slot)
            target: pl.Tile[[256, 128], pl.BF16, pl.MemRef("compact_b", slots=4)[l1_slot], pl.Mem.Mat] = pl.tile.create([256, 128], pl.BF16, target_memory=pl.Mem.Mat)
            pl.system.wait_intra_block(pl.cast(lane * 16 + l1_slot, pl.INT32), pipe=pl.PipeType.MTE3)
            pushed = pl.tile.assemble(target, nz, [lane * 128, 0])
            pl.system.set_intra_block(pl.cast(lane * 16 + l1_slot, pl.INT32), pipe=pl.PipeType.MTE3)
            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 3 + raw_slot)
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 2)
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 3)
    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 3)
    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 4)
    # Publish the epilogue UB stage before the last Wv MADs.
    pl.system.set_intra_block(pl.cast(9 + lane * 16, pl.INT32), pipe=pl.PipeType.V)
    # Reuse the drained Wv slots for the mailbox and quantization scratch.
    pool: pl.Tile[[1, ROWS * 128], pl.BF16, pl.MemRef("compact_epi", slots=4)[0], pl.Mem.Vec] = pl.tile.create([1, ROWS * 128], pl.BF16, target_memory=pl.Mem.Vec)
    mailbox = pl.tile.reshape(pool, [ROWS, 128])
    scratch: pl.Tile[[1, ROWS * 70], pl.BF16, pl.MemRef("compact_epi", slots=4)[1], pl.Mem.Vec] = pl.tile.create([1, ROWS * 70], pl.BF16, target_memory=pl.Mem.Vec)
    raw_q = pl.tile.slice(scratch, [1, ROWS * 64], [0, 0])
    scale_store: pl.Tile[[1, ROWS * 2], pl.UINT16, pl.MemRef("compact_sf"), pl.Mem.Vec] = pl.tile.create([1, ROWS * 2], pl.UINT16, target_memory=pl.Mem.Vec)
    pairs = pl.tile.reshape(scale_store, [ROWS * 2])
    for step in pl.unroll(2):
        raw_slot = step % 2
        nz_slot = step % 3
        l1_slot = step % 4
        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, raw_slot)
        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, nz_slot)
        pre_raw_o_read: pl.Tile[[80, 256], pl.FP8E4M3FN, pl.MemRef("compact_o_raw", slots=2)[raw_slot], pl.Mem.Vec] = pl.tile.create([80, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Vec)
        pre_packed_o = pl.tile.reinterpret_view(pl.tile.reinterpret_view(pre_raw_o_read, pl.INT8), pl.BF16, shape=[10240])
        if nz_slot == 0:
            pre_nz_o: pl.Tile[[80, 128], pl.BF16, pl.MemRef("compact_o_nz", slots=3)[0], pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one)] = pl.tile.create([80, 128], pl.BF16, target_memory=pl.Mem.Vec)
        elif nz_slot == 1:
            pre_nz_o: pl.Tile[[80, 128], pl.BF16, pl.MemRef("compact_o_nz", slots=3)[1], pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one)] = pl.tile.create([80, 128], pl.BF16, target_memory=pl.Mem.Vec)
        else:
            pre_nz_o: pl.Tile[[80, 128], pl.BF16, pl.MemRef("compact_o_nz", slots=3)[2], pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one)] = pl.tile.create([80, 128], pl.BF16, target_memory=pl.Mem.Vec)
        with pl.reg_scope(auto_sync=False):
            for row in pl.hardware_loop(80):
                pre_words_o = pl.reg.load(pre_packed_o, offset=row * 128, lanes=128)
                pre_written_o = pl.reg.store(pre_nz_o, offset=row * 16, value=pre_words_o, block_stride=81)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, raw_slot)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, nz_slot)
        if step + 2 < 32:
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, raw_slot)
            col_k = (worker + step + 2) % 32 * 256
            pre_next_o: pl.Tile[[80, 256], pl.FP8E4M3FN, pl.MemRef("compact_o_raw", slots=2)[raw_slot], pl.Mem.Vec] = pl.tile.load(wo, [worker * 160 + lane * 80, col_k], [80, 256], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, raw_slot)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, nz_slot)
        pre_target_o: pl.Tile[[160, 128], pl.BF16, pl.MemRef("compact_b", slots=4)[l1_slot], pl.Mem.Mat] = pl.tile.create([160, 128], pl.BF16, target_memory=pl.Mem.Mat)
        pl.system.wait_intra_block(pl.cast(4 + lane * 16 + l1_slot, pl.INT32), pipe=pl.PipeType.MTE3)
        pre_pushed_o = pl.tile.assemble(pre_target_o, pre_nz_o, [lane * 80, 0])
        pl.system.set_intra_block(pl.cast(4 + lane * 16 + l1_slot, pl.INT32), pipe=pl.PipeType.MTE3)
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, nz_slot)
    pl.system.wait_intra_block(pl.cast(9 + lane * 16, pl.INT32), pipe=pl.PipeType.V)
    pl.tile.mark_remote_written(mailbox)
    target_a: pl.Tile[[ROWS, 128], pl.BF16, pl.MemRef("compact_a", slots=4)[0], pl.Mem.Mat] = pl.tile.create([ROWS, 128], pl.BF16, target_memory=pl.Mem.Mat)
    q_nz: pl.Tile[[ROWS, 64], pl.BF16, pl.MemRef("compact_epi", slots=4)[2], pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one)] = pl.tile.create([ROWS, 64], pl.BF16, target_memory=pl.Mem.Vec)
    flat = pl.tile.reshape(mailbox, [ROWS * 128])
    tmp_flat = pl.tile.reshape(raw_q, [ROWS * 64])
    q_nz, pairs = _quantize_nz(ROWS, flat, tmp_flat, pairs, q_nz)
    pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 5)
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 5)
    # The NZ column offset must be a compile-time constant; the lane selects the K half.
    if lane == 0:
        pushed_a = pl.tile.assemble(target_a, q_nz, [0, 0])
    else:
        pushed_a = pl.tile.assemble(target_a, q_nz, [0, 64])
    # Publish each K half after the activation and its scales are both in L1.
    sf_nz: pl.Tile[[ROWS // 8, 16], pl.BF16, pl.MemRef("compact_sf"), pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major)] = pl.tile.create([ROWS // 8, 16], pl.BF16, target_memory=pl.Mem.Vec)
    own_sf: pl.Tile[[ROWS, 16], pl.BF16, pl.MemRef("compact_oas", slots=4)[0], pl.Mem.Mat] = pl.tile.create([ROWS, 16], pl.BF16, target_memory=pl.Mem.Mat)
    sent_sf = pl.tile.assemble(own_sf, sf_nz, [lane * (ROWS // 8), 0])
    pl.system.set_intra_block(pl.cast(11 + lane * 16, pl.INT32), pipe=pl.PipeType.MTE3)
    packed_q: pl.Tile[[4, (ROWS + 1) * 32], pl.FP8E8M0, pl.MemRef("compact_epi", slots=4)[2], pl.Mem.Vec] = pl.tile.create([4, (ROWS + 1) * 32], pl.FP8E8M0, target_memory=pl.Mem.Vec)
    pl.tile.set_validshape(packed_q, 4, ROWS * 32)
    mid_live = pl.tensor.view(mid, [ROWS, 8192], offsets=[0, 0])
    mid_nz = pl.tensor.view(mid_live, [256, ROWS * 32])
    planes = pl.tile.slice(packed_q, [4, ROWS * 32], [0, 0])
    mid_nz = pl.store(planes, [(worker * 2 + lane) * 4, 0], mid_nz)
    codes: pl.Tile[[ROWS // 16, 64], pl.FP8E8M0, pl.MemRef("compact_sf"), pl.Mem.Vec] = pl.tile.create([ROWS // 16, 64], pl.FP8E8M0, target_memory=pl.Mem.Vec)
    scales_live = pl.tensor.view(ms, [ROWS // 16, 4096], offsets=[0, 0])
    scales_flat = pl.tensor.view(scales_live, [4 * ROWS, 64])
    scales_flat = pl.store(codes, [(worker * 2 + lane) * (ROWS // 16), 0], scales_flat)
    pl.system.set_intra_block(pl.cast(13 + lane * 16, pl.INT32), pipe=pl.PipeType.MTE3)
    for wave in pl.range(5):
        for phase in pl.unroll(6):
            step = 2 + wave * 6 + phase
            raw_slot = phase % 2
            nz_slot = (2 + phase) % 3
            l1_slot = step % 4
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, raw_slot)
            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, nz_slot)
            post_raw_o_read: pl.Tile[[80, 256], pl.FP8E4M3FN, pl.MemRef("compact_o_raw", slots=2)[raw_slot], pl.Mem.Vec] = pl.tile.create([80, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Vec)
            post_packed_o = pl.tile.reinterpret_view(pl.tile.reinterpret_view(post_raw_o_read, pl.INT8), pl.BF16, shape=[10240])
            if nz_slot == 0:
                post_nz_o: pl.Tile[[80, 128], pl.BF16, pl.MemRef("compact_o_nz", slots=3)[0], pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one)] = pl.tile.create([80, 128], pl.BF16, target_memory=pl.Mem.Vec)
            elif nz_slot == 1:
                post_nz_o: pl.Tile[[80, 128], pl.BF16, pl.MemRef("compact_o_nz", slots=3)[1], pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one)] = pl.tile.create([80, 128], pl.BF16, target_memory=pl.Mem.Vec)
            else:
                post_nz_o: pl.Tile[[80, 128], pl.BF16, pl.MemRef("compact_o_nz", slots=3)[2], pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one)] = pl.tile.create([80, 128], pl.BF16, target_memory=pl.Mem.Vec)
            with pl.reg_scope(auto_sync=False):
                for row in pl.hardware_loop(80):
                    post_words_o = pl.reg.load(post_packed_o, offset=row * 128, lanes=128)
                    post_written_o = pl.reg.store(post_nz_o, offset=row * 16, value=post_words_o, block_stride=81)
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, raw_slot)
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, nz_slot)
            if step + 2 < 32:
                pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, raw_slot)
                col_k = (worker + step + 2) % 32 * 256
                post_next_o: pl.Tile[[80, 256], pl.FP8E4M3FN, pl.MemRef("compact_o_raw", slots=2)[raw_slot], pl.Mem.Vec] = pl.tile.load(wo, [worker * 160 + lane * 80, col_k], [80, 256], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, raw_slot)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, nz_slot)
            post_target_o: pl.Tile[[160, 128], pl.BF16, pl.MemRef("compact_b", slots=4)[l1_slot], pl.Mem.Mat] = pl.tile.create([160, 128], pl.BF16, target_memory=pl.Mem.Mat)
            pl.system.wait_intra_block(pl.cast(4 + lane * 16 + l1_slot, pl.INT32), pipe=pl.PipeType.MTE3)
            post_pushed_o = pl.tile.assemble(post_target_o, post_nz_o, [lane * 80, 0])
            pl.system.set_intra_block(pl.cast(4 + lane * 16 + l1_slot, pl.INT32), pipe=pl.PipeType.MTE3)
            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, nz_slot)
    for slot in pl.unroll(4):
        pl.system.wait_intra_block(pl.cast(lane * 16 + slot, pl.INT32), pipe=pl.PipeType.MTE3)
        pl.system.wait_intra_block(pl.cast(4 + lane * 16 + slot, pl.INT32), pipe=pl.PipeType.MTE3)
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 0)
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 1)
    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 1)
    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 2)
    pl.system.set_intra_block(pl.cast(15 + lane * 16, pl.INT32), pipe=pl.PipeType.MTE3)
    return mid, ms


@pl.jit.incore(level=pl.Level.AIC)
def _wide_cube(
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
    ROWS: pl.constexpr,
):
    """Feed both vector lanes from Wv, then stream O-B through three L1 slots."""
    worker = pl.tile.get_block_idx()
    pl.system.set_intra_block(0, pipe=pl.PipeType.MTE1)
    pl.system.set_intra_block(16, pipe=pl.PipeType.MTE1)
    weight = pl.tensor.view(wv, [LOCAL_O_WIDTH, 4096])
    scales = pl.tensor.view(wvs, [512, 1024])
    peer_pool: pl.Tile[[ROWS, 128], pl.BF16, pl.MemRef("projection_ub"), pl.Mem.Vec] = pl.tile.create(
        [ROWS, 128], pl.BF16, target_memory=pl.Mem.Vec
    )
    mailbox = pl.tile.slice(peer_pool, [ROWS, 128], [0, 0])
    panel = worker
    group = panel // 4
    col = panel * 256
    live = pl.min(ROWS, active)
    # Issue two panels ahead. Slot reuse is gated by the last MTE1 read.
    acc = pl.create_tile([ROWS, 256], dtype=pl.FP32, target_memory=pl.Mem.Acc)
    for tick in pl.range(16):
        write = tick % 3
        if tick >= 3:
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, write, core_type=pl.KernelType.AIC)
        ra0: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("l1a", slots=6)[write], pl.Mem.Mat] = pl.load(x, [0, group * 4096 + tick * 256], [ROWS, 256], valid_shape=[live, 256], target_memory=pl.Mem.Mat)
        pl.tile.set_validshape(ra0, ROWS, 256)
        if tick > 0:
            rb_in: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("l1a", slots=6)[3 + write], pl.Mem.Mat] = pl.load(weight, [col, tick * 256], [256, 256], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
            pl.tile.set_validshape(rb_in, 256, 256)
        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, write, core_type=pl.KernelType.AIC)
        # Two scale slots alternate at K1024 boundaries. The payload is ready first.
        if tick % 4 == 0:
            xp: pl.Tile[[16, ROWS], pl.INT16, pl.MemRef("x_pairs", slots=2)[tick // 4 % 2], pl.Mem.Mat] = pl.load(
                xs, [group * 64 + tick * 4, 0], [16, ROWS], valid_shape=[16, live], target_memory=pl.Mem.Mat,
            )
            pl.tile.set_validshape(xp, 16, ROWS)
            wp: pl.Tile[[16, 256], pl.INT16, pl.MemRef("w_pairs", slots=2)[tick // 4 % 2], pl.Mem.Mat] = pl.load(scales, [group * 64 + tick * 4, panel % 4 * 256], [16, 256], target_memory=pl.Mem.Mat)
            pl.tile.set_validshape(wp, 16, 256)
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 7, core_type=pl.KernelType.AIC)
        if tick >= 2 and tick < 15:
            step = tick - 2
            read = step % 3
            ks = step % 4 * 8
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
            ra_read: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("l1a", slots=6)[read], pl.Mem.Mat] = pl.tile.create([ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
            rb: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("l1a", slots=6)[3 + read], pl.Mem.Mat] = pl.tile.create([256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
            bt0 = pl.tile.transpose_view(rb)
            if step % 4 == 0:
                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 7, core_type=pl.KernelType.AIC)
            for sf_bank in pl.unroll(2):
                if step // 4 % 2 == sf_bank:
                    if sf_bank == 0:
                        sa_read: pl.Tile[[ROWS, 32], pl.FP8E8M0, pl.MemRef("x_pairs", slots=2)[0], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([ROWS, 32], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                        sb: pl.Tile[[32, 256], pl.FP8E8M0, pl.MemRef("w_pairs", slots=2)[0], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([32, 256], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                    else:
                        sa_read: pl.Tile[[ROWS, 32], pl.FP8E8M0, pl.MemRef("x_pairs", slots=2)[1], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([ROWS, 32], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                        sb: pl.Tile[[32, 256], pl.FP8E8M0, pl.MemRef("w_pairs", slots=2)[1], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([32, 256], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                    if step > 0:
                        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                    left0: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef('wv_left0'), pl.Mem.Left] = pl.tile.extract(ra_read, 0, 0, [ROWS, 128], target_memory=pl.Mem.Left)
                    ls0: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef('wv_ls0'), pl.Mem.LeftScale] = pl.tile.extract(sa_read, 0, ks, [ROWS, 4], target_memory=pl.Mem.LeftScale)
                    if step == 0:
                        # The vector lanes supply the first weight panel.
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
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                    ls1: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef('wv_ls1'), pl.Mem.LeftScale] = pl.tile.extract(sa_read, 0, ks + 4, [ROWS, 4], target_memory=pl.Mem.LeftScale)
                    tail_rs1: pl.Tile[[4, 256], pl.FP8E8M0, pl.MemRef('proj_rs', slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 4, 0, [4, 256], target_memory=pl.Mem.RightScale)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, read, core_type=pl.KernelType.AIC)
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                    acc = pl.matmul_mx_acc(acc, left1, ls1, tail_right1, tail_rs1)
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
    # Finish the three resident K panels by column. Both lanes quantize the first
    # N128 result while Cube accumulates the second, with no further GM loads.
    for side in pl.unroll(2):
        half_acc = pl.tile.slice(acc, [ROWS, 128], [0, side * 128])
        for step in pl.range(13, 16):
            read = step % 3
            ks = step % 4 * 8
            if side == 0:
                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
            ra_read: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("l1a", slots=6)[read], pl.Mem.Mat] = pl.tile.create([ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
            rb: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("l1a", slots=6)[3 + read], pl.Mem.Mat] = pl.tile.create([256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
            bt0 = pl.tile.transpose_view(rb)
            sa_read: pl.Tile[[ROWS, 32], pl.FP8E8M0, pl.MemRef("x_pairs", slots=2)[1], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([ROWS, 32], pl.FP8E8M0, target_memory=pl.Mem.Mat)
            sb: pl.Tile[[32, 256], pl.FP8E8M0, pl.MemRef("w_pairs", slots=2)[1], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([32, 256], pl.FP8E8M0, target_memory=pl.Mem.Mat)
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
            left0: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef('wv_left0'), pl.Mem.Left] = pl.tile.extract(ra_read, 0, 0, [ROWS, 128], target_memory=pl.Mem.Left)
            ls0: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef('wv_ls0'), pl.Mem.LeftScale] = pl.tile.extract(sa_read, 0, ks, [ROWS, 4], target_memory=pl.Mem.LeftScale)
            tile_right0: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(bt0, 0, side * 128, [128, 128], target_memory=pl.Mem.Right)
            tile_rs0: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(sb, ks, side * 128, [4, 128], target_memory=pl.Mem.RightScale)
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
            half_acc = pl.matmul_mx_acc(half_acc, left0, ls0, tile_right0, tile_rs0)
            if side == 0 or step < 15:
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
            left1: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef('wv_left1'), pl.Mem.Left] = pl.tile.extract(ra_read, 0, 128, [ROWS, 128], target_memory=pl.Mem.Left)
            ls1: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef('wv_ls1'), pl.Mem.LeftScale] = pl.tile.extract(sa_read, 0, ks + 4, [ROWS, 4], target_memory=pl.Mem.LeftScale)
            tile_right1: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(bt0, 128, side * 128, [128, 128], target_memory=pl.Mem.Right)
            tile_rs1: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 4, side * 128, [4, 128], target_memory=pl.Mem.RightScale)
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
            half_acc = pl.matmul_mx_acc(half_acc, left1, ls1, tile_right1, tile_rs1)
            if side == 0 or step < 15:
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
        pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, side, core_type=pl.KernelType.AIC)
        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, side, core_type=pl.KernelType.AIC)
        destination = pl.tile.slice(mailbox, [ROWS // 2, 128], [side * (ROWS // 2), 0])
        top = pl.tile.slice(half_acc, [ROWS // 2, 128], [0, 0])
        pl.tpush_to_aiv(top, split=0, dst=destination, aiv_subblockid=0)
        pl.system.set_intra_block(pl.cast(6 + side, pl.INT32), pipe=pl.PipeType.FIX)
        bottom = pl.tile.slice(half_acc, [ROWS // 2, 128], [ROWS // 2, 0])
        pl.tpush_to_aiv(bottom, split=0, dst=destination, aiv_subblockid=1)
        pl.system.set_intra_block(pl.cast(22 + side, pl.INT32), pipe=pl.PipeType.FIX)
    # Start O-B staging on both vector lanes and load all O-B weight scales.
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
    col = panel * 160
    # Read the packed INT16 scale pairs as E8M0 codes in L1.
    ob_sb: pl.Tile[[256, 160], pl.FP8E8M0, pl.MemRef("ob_scales"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([256, 160], pl.FP8E8M0, target_memory=pl.Mem.Mat)
    band = pl.tensor.view(ms, [ROWS // 16, 4096], offsets=[0, 0])
    mid_live = pl.tensor.view(mid, [ROWS, 8192], offsets=[0, 0])
    mid_nz = pl.tensor.view(mid_live, [ROWS * 2048, 4], layout=pl.MX_A_ZZ)
    flat_sf = pl.tensor.view(band, [ROWS * 64, 4], layout=pl.MX_A_ZZ)
    live = pl.min(ROWS, active)
    ob_acc = pl.create_tile([ROWS, 160], dtype=pl.FP32, target_memory=pl.Mem.Acc)
    pl.system.wait_intra_block(10, pipe=pl.PipeType.MTE2)
    pl.system.wait_intra_block(26, pipe=pl.PipeType.MTE2)
    pl.system.sync_set(0, pipe=pl.PipeType.MTE2, ffts_mode=0, core_type=pl.KernelType.AIC)
    pl.system.sync_wait(0, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
    oa1_0: pl.Tile[[ROWS * 32, 4], pl.FP8E8M0, pl.MemRef("l1a", slots=6)[1], pl.Mem.Mat] = pl.load(mid_nz, [((panel + 1) % 32 * 2) * (ROWS * 32), 0], [ROWS * 32, 4], target_memory=pl.Mem.Mat)
    scale1_0: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[1], pl.Mem.Mat] = pl.load(flat_sf, [((panel + 1) % 32 * 2) * ROWS, 0], [ROWS, 4], target_memory=pl.Mem.Mat)
    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 4, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 6, core_type=pl.KernelType.AIC)
    pl.system.wait_intra_block(2, pipe=pl.PipeType.MTE1)
    pl.system.wait_intra_block(18, pipe=pl.PipeType.MTE1)
    ob_b_read0: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("l1a", slots=6)[3], pl.Mem.Mat] = pl.tile.create([160, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
    ob_bt0 = pl.tile.transpose_view(ob_b_read0)
    ks = panel * 8
    ob_src0: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("l1a", slots=6)[0], pl.Mem.Mat] = pl.tile.create([ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
    src_scale0: pl.Tile[[ROWS * 2, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[0], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([ROWS * 2, 4], pl.FP8E8M0, target_memory=pl.Mem.Mat)
    pl.system.wait_intra_block(13, pipe=pl.PipeType.MTE1)
    pl.system.wait_intra_block(29, pipe=pl.PipeType.MTE1)
    ob_left: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef('wv_left0'), pl.Mem.Left] = pl.tile.extract(ob_src0, 0, 0, [ROWS, 128], target_memory=pl.Mem.Left)
    ob_ls: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef('wv_ls0'), pl.Mem.LeftScale] = pl.tile.extract(src_scale0, 0, 0, [ROWS, 4], target_memory=pl.Mem.LeftScale)
    ob_right: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef('proj_right', slots=2)[0], pl.Mem.Right] = pl.tile.extract(ob_bt0, 0, 0, [128, 160], target_memory=pl.Mem.Right)
    ob_rs: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef('proj_rs', slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks, 0, [4, 160], target_memory=pl.Mem.RightScale)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
    ob_acc = pl.matmul_mx(ob_left, ob_ls, ob_right, ob_rs)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
    pl.system.wait_intra_block(14, pipe=pl.PipeType.MTE1)
    pl.system.wait_intra_block(30, pipe=pl.PipeType.MTE1)
    ob_src01: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("l1a", slots=6)[0], pl.Mem.Mat] = pl.tile.create([ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
    src_scale01: pl.Tile[[ROWS * 2, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[0], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([ROWS * 2, 4], pl.FP8E8M0, target_memory=pl.Mem.Mat)
    ob_left1: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef('wv_left1'), pl.Mem.Left] = pl.tile.extract(ob_src01, 0, 128, [ROWS, 128], target_memory=pl.Mem.Left)
    ob_ls1: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef('wv_ls1'), pl.Mem.LeftScale] = pl.tile.extract(src_scale01, ROWS, 0, [ROWS, 4], target_memory=pl.Mem.LeftScale)
    ob_right1: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef('proj_right', slots=2)[1], pl.Mem.Right] = pl.tile.extract(ob_bt0, 128, 0, [128, 160], target_memory=pl.Mem.Right)
    ob_rs1: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef('proj_rs', slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 4, 0, [4, 160], target_memory=pl.Mem.RightScale)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
    pl.system.set_intra_block(2, pipe=pl.PipeType.MTE1)
    pl.system.set_intra_block(18, pipe=pl.PipeType.MTE1)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
    pl.system.wait_intra_block(11, pipe=pl.PipeType.MTE2)
    pl.system.wait_intra_block(27, pipe=pl.PipeType.MTE2)
    pl.system.sync_set(1, pipe=pl.PipeType.MTE2, ffts_mode=0, core_type=pl.KernelType.AIC)
    pl.system.sync_wait(1, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
    oa1_1: pl.Tile[[ROWS * 32, 4], pl.FP8E8M0, pl.MemRef("l1a", slots=6)[0], pl.Mem.Mat] = pl.load(mid_nz, [((panel + 1) % 32 * 2 + 1) * (ROWS * 32), 0], [ROWS * 32, 4], target_memory=pl.Mem.Mat)
    scale1_1: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[2], pl.Mem.Mat] = pl.load(flat_sf, [((panel + 1) % 32 * 2 + 1) * ROWS, 0], [ROWS, 4], target_memory=pl.Mem.Mat)
    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 5, core_type=pl.KernelType.AIC)
    oa_2: pl.Tile[[ROWS * 64, 4], pl.FP8E8M0, pl.MemRef("l1a", slots=6)[2], pl.Mem.Mat] = pl.load(mid_nz, [(panel + 2) % 32 * (ROWS * 64), 0], [ROWS * 64, 4], target_memory=pl.Mem.Mat)
    sf_2: pl.Tile[[ROWS * 2, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[3], pl.Mem.Mat] = pl.load(flat_sf, [(panel + 2) % 32 * (ROWS * 2), 0], [ROWS * 2, 4], target_memory=pl.Mem.Mat)
    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 2, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
    ob_acc = pl.matmul_mx_acc(ob_acc, ob_left1, ob_ls1, ob_right1, ob_rs1)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
    pl.system.wait_intra_block(3, pipe=pl.PipeType.MTE1)
    pl.system.wait_intra_block(19, pipe=pl.PipeType.MTE1)
    ob_b_read1: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("l1a", slots=6)[4], pl.Mem.Mat] = pl.tile.create([160, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
    ob_bt1 = pl.tile.transpose_view(ob_b_read1)
    ks = (panel * 8 + 8) % 256
    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 4, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
    ob_src1: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("l1a", slots=6)[1], pl.Mem.Mat] = pl.tile.create([ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
    src_scale1: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[1], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([ROWS, 4], pl.FP8E8M0, target_memory=pl.Mem.Mat)
    ob_left: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef('wv_left0'), pl.Mem.Left] = pl.tile.extract(ob_src1, 0, 0, [ROWS, 128], target_memory=pl.Mem.Left)
    ob_ls: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef('wv_ls0'), pl.Mem.LeftScale] = pl.tile.extract(src_scale1, 0, 0, [ROWS, 4], target_memory=pl.Mem.LeftScale)
    ob_right: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef('proj_right', slots=2)[0], pl.Mem.Right] = pl.tile.extract(ob_bt1, 0, 0, [128, 160], target_memory=pl.Mem.Right)
    ob_rs: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef('proj_rs', slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks, 0, [4, 160], target_memory=pl.Mem.RightScale)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
    ob_acc = pl.matmul_mx_acc(ob_acc, ob_left, ob_ls, ob_right, ob_rs)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 5, core_type=pl.KernelType.AIC)
    ob_src11: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("l1a", slots=6)[0], pl.Mem.Mat] = pl.tile.create([ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
    src_scale11: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[2], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([ROWS, 4], pl.FP8E8M0, target_memory=pl.Mem.Mat)
    ob_left1: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef('wv_left1'), pl.Mem.Left] = pl.tile.extract(ob_src11, 0, 0, [ROWS, 128], target_memory=pl.Mem.Left)
    ob_ls1: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef('wv_ls1'), pl.Mem.LeftScale] = pl.tile.extract(src_scale11, 0, 0, [ROWS, 4], target_memory=pl.Mem.LeftScale)
    ob_right1: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef('proj_right', slots=2)[1], pl.Mem.Right] = pl.tile.extract(ob_bt1, 128, 0, [128, 160], target_memory=pl.Mem.Right)
    ob_rs1: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef('proj_rs', slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 4, 0, [4, 160], target_memory=pl.Mem.RightScale)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
    pl.system.set_intra_block(3, pipe=pl.PipeType.MTE1)
    pl.system.set_intra_block(19, pipe=pl.PipeType.MTE1)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
    ob_acc = pl.matmul_mx_acc(ob_acc, ob_left1, ob_ls1, ob_right1, ob_rs1)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
    oa_3: pl.Tile[[ROWS * 64, 4], pl.FP8E8M0, pl.MemRef("l1a", slots=6)[0], pl.Mem.Mat] = pl.load(mid_nz, [(panel + 3) % 32 * (ROWS * 64), 0], [ROWS * 64, 4], target_memory=pl.Mem.Mat)
    sf_3: pl.Tile[[ROWS * 2, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[0], pl.Mem.Mat] = pl.load(flat_sf, [(panel + 3) % 32 * (ROWS * 2), 0], [ROWS * 2, 4], target_memory=pl.Mem.Mat)
    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1, core_type=pl.KernelType.AIC)
    oa_4: pl.Tile[[ROWS * 64, 4], pl.FP8E8M0, pl.MemRef("l1a", slots=6)[1], pl.Mem.Mat] = pl.load(mid_nz, [(panel + 4) % 32 * (ROWS * 64), 0], [ROWS * 64, 4], target_memory=pl.Mem.Mat)
    sf_4: pl.Tile[[ROWS * 2, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[1], pl.Mem.Mat] = pl.load(flat_sf, [(panel + 4) % 32 * (ROWS * 2), 0], [ROWS * 2, 4], target_memory=pl.Mem.Mat)
    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
    pl.system.wait_intra_block(4, pipe=pl.PipeType.MTE1)
    pl.system.wait_intra_block(20, pipe=pl.PipeType.MTE1)
    ob_b_read2: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("l1a", slots=6)[5], pl.Mem.Mat] = pl.tile.create([160, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
    ob_bt2 = pl.tile.transpose_view(ob_b_read2)
    ks = (panel * 8 + 16) % 256
    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 2, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
    ob_src2: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("l1a", slots=6)[2], pl.Mem.Mat] = pl.tile.create([ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
    src_scale2: pl.Tile[[ROWS * 2, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[3], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([ROWS * 2, 4], pl.FP8E8M0, target_memory=pl.Mem.Mat)
    ob_left: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef('wv_left0'), pl.Mem.Left] = pl.tile.extract(ob_src2, 0, 0, [ROWS, 128], target_memory=pl.Mem.Left)
    ob_right: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef('proj_right', slots=2)[0], pl.Mem.Right] = pl.tile.extract(ob_bt2, 0, 0, [128, 160], target_memory=pl.Mem.Right)
    ob_ls: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef('wv_ls0'), pl.Mem.LeftScale] = pl.tile.extract(src_scale2, 0, 0, [ROWS, 4], target_memory=pl.Mem.LeftScale)
    ob_rs: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef('proj_rs', slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks, 0, [4, 160], target_memory=pl.Mem.RightScale)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
    ob_src21: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("l1a", slots=6)[2], pl.Mem.Mat] = pl.tile.create([ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
    src_scale21: pl.Tile[[ROWS * 2, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[3], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([ROWS * 2, 4], pl.FP8E8M0, target_memory=pl.Mem.Mat)
    ob_left1: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef('wv_left1'), pl.Mem.Left] = pl.tile.extract(ob_src21, 0, 128, [ROWS, 128], target_memory=pl.Mem.Left)
    ob_right1: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef('proj_right', slots=2)[1], pl.Mem.Right] = pl.tile.extract(ob_bt2, 128, 0, [128, 160], target_memory=pl.Mem.Right)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
    ob_acc = pl.matmul_mx_acc(ob_acc, ob_left, ob_ls, ob_right, ob_rs)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
    ob_rs1: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef('proj_rs', slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 4, 0, [4, 160], target_memory=pl.Mem.RightScale)
    ob_ls1: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef('wv_ls1'), pl.Mem.LeftScale] = pl.tile.extract(src_scale21, ROWS, 0, [ROWS, 4], target_memory=pl.Mem.LeftScale)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
    pl.system.set_intra_block(4, pipe=pl.PipeType.MTE1)
    pl.system.set_intra_block(20, pipe=pl.PipeType.MTE1)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
    ob_acc = pl.matmul_mx_acc(ob_acc, ob_left1, ob_ls1, ob_right1, ob_rs1)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2, core_type=pl.KernelType.AIC)
    oa_5: pl.Tile[[ROWS * 64, 4], pl.FP8E8M0, pl.MemRef("l1a", slots=6)[2], pl.Mem.Mat] = pl.load(mid_nz, [(panel + 5) % 32 * (ROWS * 64), 0], [ROWS * 64, 4], target_memory=pl.Mem.Mat)
    sf_5: pl.Tile[[ROWS * 2, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[2], pl.Mem.Mat] = pl.load(flat_sf, [(panel + 5) % 32 * (ROWS * 2), 0], [ROWS * 2, 4], target_memory=pl.Mem.Mat)
    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 2, core_type=pl.KernelType.AIC)
    pl.system.wait_intra_block(2, pipe=pl.PipeType.MTE1)
    pl.system.wait_intra_block(18, pipe=pl.PipeType.MTE1)
    ob_b_read3: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("l1a", slots=6)[3], pl.Mem.Mat] = pl.tile.create([160, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
    ob_bt3 = pl.tile.transpose_view(ob_b_read3)
    ks = (panel * 8 + 24) % 256
    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
    ob_src3: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("l1a", slots=6)[0], pl.Mem.Mat] = pl.tile.create([ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
    src_scale3: pl.Tile[[ROWS * 2, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[0], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([ROWS * 2, 4], pl.FP8E8M0, target_memory=pl.Mem.Mat)
    ob_left: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef('wv_left0'), pl.Mem.Left] = pl.tile.extract(ob_src3, 0, 0, [ROWS, 128], target_memory=pl.Mem.Left)
    ob_right: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef('proj_right', slots=2)[0], pl.Mem.Right] = pl.tile.extract(ob_bt3, 0, 0, [128, 160], target_memory=pl.Mem.Right)
    ob_ls: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef('wv_ls0'), pl.Mem.LeftScale] = pl.tile.extract(src_scale3, 0, 0, [ROWS, 4], target_memory=pl.Mem.LeftScale)
    ob_rs: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef('proj_rs', slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks, 0, [4, 160], target_memory=pl.Mem.RightScale)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
    ob_src31: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("l1a", slots=6)[0], pl.Mem.Mat] = pl.tile.create([ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
    src_scale31: pl.Tile[[ROWS * 2, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[0], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([ROWS * 2, 4], pl.FP8E8M0, target_memory=pl.Mem.Mat)
    ob_left1: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef('wv_left1'), pl.Mem.Left] = pl.tile.extract(ob_src31, 0, 128, [ROWS, 128], target_memory=pl.Mem.Left)
    ob_right1: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef('proj_right', slots=2)[1], pl.Mem.Right] = pl.tile.extract(ob_bt3, 128, 0, [128, 160], target_memory=pl.Mem.Right)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
    ob_acc = pl.matmul_mx_acc(ob_acc, ob_left, ob_ls, ob_right, ob_rs)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
    ob_rs1: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef('proj_rs', slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 4, 0, [4, 160], target_memory=pl.Mem.RightScale)
    ob_ls1: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef('wv_ls1'), pl.Mem.LeftScale] = pl.tile.extract(src_scale31, ROWS, 0, [ROWS, 4], target_memory=pl.Mem.LeftScale)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
    pl.system.set_intra_block(2, pipe=pl.PipeType.MTE1)
    pl.system.set_intra_block(18, pipe=pl.PipeType.MTE1)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
    ob_acc = pl.matmul_mx_acc(ob_acc, ob_left1, ob_ls1, ob_right1, ob_rs1)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
    oa_6: pl.Tile[[ROWS * 64, 4], pl.FP8E8M0, pl.MemRef("l1a", slots=6)[0], pl.Mem.Mat] = pl.load(mid_nz, [(panel + 6) % 32 * (ROWS * 64), 0], [ROWS * 64, 4], target_memory=pl.Mem.Mat)
    sf_6: pl.Tile[[ROWS * 2, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[0], pl.Mem.Mat] = pl.load(flat_sf, [(panel + 6) % 32 * (ROWS * 2), 0], [ROWS * 2, 4], target_memory=pl.Mem.Mat)
    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
    pl.system.wait_intra_block(3, pipe=pl.PipeType.MTE1)
    pl.system.wait_intra_block(19, pipe=pl.PipeType.MTE1)
    ob_b_read4: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("l1a", slots=6)[4], pl.Mem.Mat] = pl.tile.create([160, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
    ob_bt4 = pl.tile.transpose_view(ob_b_read4)
    ks = (panel * 8 + 32) % 256
    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
    ob_src4: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("l1a", slots=6)[1], pl.Mem.Mat] = pl.tile.create([ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
    src_scale4: pl.Tile[[ROWS * 2, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[1], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([ROWS * 2, 4], pl.FP8E8M0, target_memory=pl.Mem.Mat)
    ob_left: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef('wv_left0'), pl.Mem.Left] = pl.tile.extract(ob_src4, 0, 0, [ROWS, 128], target_memory=pl.Mem.Left)
    ob_right: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef('proj_right', slots=2)[0], pl.Mem.Right] = pl.tile.extract(ob_bt4, 0, 0, [128, 160], target_memory=pl.Mem.Right)
    ob_ls: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef('wv_ls0'), pl.Mem.LeftScale] = pl.tile.extract(src_scale4, 0, 0, [ROWS, 4], target_memory=pl.Mem.LeftScale)
    ob_rs: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef('proj_rs', slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks, 0, [4, 160], target_memory=pl.Mem.RightScale)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
    ob_src41: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("l1a", slots=6)[1], pl.Mem.Mat] = pl.tile.create([ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
    src_scale41: pl.Tile[[ROWS * 2, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[1], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([ROWS * 2, 4], pl.FP8E8M0, target_memory=pl.Mem.Mat)
    ob_left1: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef('wv_left1'), pl.Mem.Left] = pl.tile.extract(ob_src41, 0, 128, [ROWS, 128], target_memory=pl.Mem.Left)
    ob_right1: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef('proj_right', slots=2)[1], pl.Mem.Right] = pl.tile.extract(ob_bt4, 128, 0, [128, 160], target_memory=pl.Mem.Right)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
    ob_acc = pl.matmul_mx_acc(ob_acc, ob_left, ob_ls, ob_right, ob_rs)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
    ob_rs1: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef('proj_rs', slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 4, 0, [4, 160], target_memory=pl.Mem.RightScale)
    ob_ls1: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef('wv_ls1'), pl.Mem.LeftScale] = pl.tile.extract(src_scale41, ROWS, 0, [ROWS, 4], target_memory=pl.Mem.LeftScale)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
    pl.system.set_intra_block(3, pipe=pl.PipeType.MTE1)
    pl.system.set_intra_block(19, pipe=pl.PipeType.MTE1)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
    ob_acc = pl.matmul_mx_acc(ob_acc, ob_left1, ob_ls1, ob_right1, ob_rs1)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1, core_type=pl.KernelType.AIC)
    oa_7: pl.Tile[[ROWS * 64, 4], pl.FP8E8M0, pl.MemRef("l1a", slots=6)[1], pl.Mem.Mat] = pl.load(mid_nz, [(panel + 7) % 32 * (ROWS * 64), 0], [ROWS * 64, 4], target_memory=pl.Mem.Mat)
    sf_7: pl.Tile[[ROWS * 2, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[1], pl.Mem.Mat] = pl.load(flat_sf, [(panel + 7) % 32 * (ROWS * 2), 0], [ROWS * 2, 4], target_memory=pl.Mem.Mat)
    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
    # Steps 5 to 31 rotate through the three slots filled by the prologue.
    for g in pl.range(9):
        for sub in pl.unroll(3):
            s = 5 + g * 3 + sub
            slot = (sub + 2) % 3
            pl.system.wait_intra_block(pl.cast(2 + slot, pl.INT32), pipe=pl.PipeType.MTE1)
            pl.system.wait_intra_block(pl.cast(18 + slot, pl.INT32), pipe=pl.PipeType.MTE1)
            rl_ob_b_read: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("l1a", slots=6)[3 + slot], pl.Mem.Mat] = pl.tile.create([160, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
            rl_ob_bt = pl.tile.transpose_view(rl_ob_b_read)
            rl_ks = (panel * 8 + s * 8) % 256
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, slot, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
            rl_ob_src: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("l1a", slots=6)[slot], pl.Mem.Mat] = pl.tile.create([ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
            # Each static scale view preserves the MX-A layout for the extract.
            if sub == 0:
                rl_src_scale: pl.Tile[[ROWS * 2, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[2], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([ROWS * 2, 4], pl.FP8E8M0, target_memory=pl.Mem.Mat)
            elif sub == 1:
                rl_src_scale: pl.Tile[[ROWS * 2, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[0], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([ROWS * 2, 4], pl.FP8E8M0, target_memory=pl.Mem.Mat)
            else:
                rl_src_scale: pl.Tile[[ROWS * 2, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[1], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([ROWS * 2, 4], pl.FP8E8M0, target_memory=pl.Mem.Mat)
            rl_ob_left: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef('wv_left0'), pl.Mem.Left] = pl.tile.extract(rl_ob_src, 0, 0, [ROWS, 128], target_memory=pl.Mem.Left)
            rl_ob_right: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef('proj_right', slots=2)[0], pl.Mem.Right] = pl.tile.extract(rl_ob_bt, 0, 0, [128, 160], target_memory=pl.Mem.Right)
            rl_ob_ls: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef('wv_ls0'), pl.Mem.LeftScale] = pl.tile.extract(rl_src_scale, 0, 0, [ROWS, 4], target_memory=pl.Mem.LeftScale)
            rl_ob_rs: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef('proj_rs', slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(ob_sb, rl_ks, 0, [4, 160], target_memory=pl.Mem.RightScale)
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
            rl_ob_left1: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef('wv_left1'), pl.Mem.Left] = pl.tile.extract(rl_ob_src, 0, 128, [ROWS, 128], target_memory=pl.Mem.Left)
            rl_ob_right1: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef('proj_right', slots=2)[1], pl.Mem.Right] = pl.tile.extract(rl_ob_bt, 128, 0, [128, 160], target_memory=pl.Mem.Right)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
            ob_acc = pl.matmul_mx_acc(ob_acc, rl_ob_left, rl_ob_ls, rl_ob_right, rl_ob_rs)
            if s < 31:
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
            rl_ob_rs1: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef('proj_rs', slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(ob_sb, rl_ks + 4, 0, [4, 160], target_memory=pl.Mem.RightScale)
            rl_ob_ls1: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef('wv_ls1'), pl.Mem.LeftScale] = pl.tile.extract(rl_src_scale, ROWS, 0, [ROWS, 4], target_memory=pl.Mem.LeftScale)
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
            if g < 8:
                pl.system.set_intra_block(pl.cast(2 + slot, pl.INT32), pipe=pl.PipeType.MTE1)
                pl.system.set_intra_block(pl.cast(18 + slot, pl.INT32), pipe=pl.PipeType.MTE1)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
            ob_acc = pl.matmul_mx_acc(ob_acc, rl_ob_left1, rl_ob_ls1, rl_ob_right1, rl_ob_rs1)
            if s < 31:
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
            if g < 8:
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, slot, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, slot, core_type=pl.KernelType.AIC)
                rl_oa: pl.Tile[[ROWS * 64, 4], pl.FP8E8M0, pl.MemRef("l1a", slots=6)[slot], pl.Mem.Mat] = pl.load(mid_nz, [(panel + s + 3) % 32 * (ROWS * 64), 0], [ROWS * 64, 4], target_memory=pl.Mem.Mat)
                rl_sf: pl.Tile[[ROWS * 2, 4], pl.FP8E8M0, pl.MemRef("l1s", slots=4)[slot], pl.Mem.Mat] = pl.load(flat_sf, [(panel + s + 3) % 32 * (ROWS * 2), 0], [ROWS * 2, 4], target_memory=pl.Mem.Mat)
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, slot, core_type=pl.KernelType.AIC)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
    if panel % 2 == 0:
        v0 = pl.tile.slice(ob_acc, [ROWS, 128], [0, 0], valid_shape=[live, 128])
        y = pl.store(v0, [0, col], y)
        v1 = pl.tile.slice(ob_acc, [ROWS, 32], [0, 128], valid_shape=[live, 32])
        y = pl.store(v1, [0, col + 128], y)
    else:
        w0 = pl.tile.slice(ob_acc, [ROWS, 32], [0, 0], valid_shape=[live, 32])
        y = pl.store(w0, [0, col], y)
        w1 = pl.tile.slice(ob_acc, [ROWS, 128], [0, 32], valid_shape=[live, 128])
        y = pl.store(w1, [0, col + 32], y)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 5, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 5, core_type=pl.KernelType.AIC)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 5, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 5, core_type=pl.KernelType.AIC)
    # Drain PIPE_FIX stores to GM before kernel exit.
    pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.S, 0, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.S, 0, core_type=pl.KernelType.AIC)
    return mid, ms, y


@pl.jit.incore(level=pl.Level.AIV)
def _wide_vector(
    wv: pl.Tensor,
    wo: pl.Tensor,
    mid: pl.InOut[pl.Tensor],
    ms: pl.InOut[pl.Tensor],
    active: pl.Scalar[pl.INDEX],
    ROWS: pl.constexpr,
):
    pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
    worker = pl.tile.get_block_idx()
    lane = pl.tile.get_subblock_idx()
    # The mailbox starts at peer UB offset zero. Both cores use the same L1 ring layout.
    weight = pl.tensor.view(wv, [LOCAL_O_WIDTH, 4096])
    first_l1: pl.Tile[[256, 128], pl.BF16, pl.MemRef("l1a", slots=6)[3], pl.Mem.Mat] = pl.tile.create([256, 128], pl.BF16, target_memory=pl.Mem.Mat)
    # Stage the first Wv block as two K128 halves through the O-B weight buffers.
    first_raw0: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("b_raw", slots=2)[0], pl.Mem.Vec] = pl.tile.load(weight, [worker * 256 + lane * 128, 0], [128, 128], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 1)
    first_raw1: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("b_raw", slots=2)[1], pl.Mem.Vec] = pl.tile.load(weight, [worker * 256 + lane * 128, 128], [128, 128], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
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
    first_sent = pl.tile.assemble(first_l1, first_nz0, [lane * 128, 0])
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
    first_sent = pl.tile.assemble(first_l1, first_nz1, [lane * 128, 64])
    pl.system.set_intra_block(1, pipe=pl.PipeType.MTE3)
    pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 7)
    pool: pl.Tile[[1, ROWS * 128], pl.BF16, pl.MemRef("a_pool"), pl.Mem.Vec] = pl.tile.create([1, ROWS * 128], pl.BF16, target_memory=pl.Mem.Vec)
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
    for step in pl.unroll(2):
        bank_b = step
        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, bank_b + 3)
        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 6 + step)
        raw: pl.Tile[[80, 256], pl.FP8E4M3FN, pl.MemRef("b_raw", slots=2)[bank_b], pl.Mem.Vec] = pl.tile.create([80, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Vec)
        packed_flat = pl.tile.reinterpret_view(pl.tile.reinterpret_view(raw, pl.INT8), pl.BF16, shape=[10240])
        if step == 0:
            nz_head = nz0
        else:
            nz_head = nz1
        with pl.reg_scope(auto_sync=False):
            for weight_row0 in pl.hardware_loop(80):
                words0 = pl.reg.load(packed_flat, offset=weight_row0 * 128, lanes=128)
                stored0 = pl.reg.store(nz_head, offset=weight_row0 * 16, value=words0, block_stride=81)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, bank_b + 3)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, bank_b + 3)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, bank_b + 3)
        k = (worker + step + 2) % 32 * 256
        raw_n: pl.Tile[[80, 256], pl.FP8E4M3FN, pl.MemRef("b_raw", slots=2)[bank_b], pl.Mem.Vec] = pl.tile.load(wo, [worker * 160 + lane * 80, k], [80, 256], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
        pl.tile.set_validshape(raw_n, 80, 256)
        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, bank_b + 3)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, bank_b + 3)
        target: pl.Tile[[160, 128], pl.BF16, pl.MemRef("l1a", slots=6)[3 + step % 3], pl.Mem.Mat] = pl.tile.create([160, 128], pl.BF16, target_memory=pl.Mem.Mat)
        pl.system.wait_intra_block(pl.cast(2 + step % 3, pl.INT32), pipe=pl.PipeType.MTE3)
        pushed = pl.tile.assemble(target, nz_head, [lane * 80, 0])
        pl.system.set_intra_block(pl.cast(2 + step % 3, pl.INT32), pipe=pl.PipeType.MTE3)
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, step % 3 + 3)
    for side in pl.unroll(2):
        mailbox = pl.tile.reshape(pl.tile.slice(pool, [1, ROWS * 64], [0, side * (ROWS * 64)]), [ROWS // 2, 128])
        pl.system.wait_intra_block(pl.cast(6 + side, pl.INT32), pipe=pl.PipeType.V)
        pl.tile.mark_remote_written(mailbox)
        flat = pl.tile.reshape(mailbox, [ROWS * 64])
        q_tmp = pl.tile.slice(mailbox, [ROWS // 4, 128], [0, 0])
        tmp_flat = pl.tile.reshape(q_tmp, [ROWS * 32])
        if side == 0:
            q_nz: pl.Tile[[ROWS // 2, 64], pl.BF16, pl.MemRef("a_q", slots=2)[0], pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one)] = pl.tile.create([ROWS // 2, 64], pl.BF16, target_memory=pl.Mem.Vec)
        else:
            q_nz: pl.Tile[[ROWS // 2, 64], pl.BF16, pl.MemRef("a_q", slots=2)[1], pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one)] = pl.tile.create([ROWS // 2, 64], pl.BF16, target_memory=pl.Mem.Vec)
        pairs2: pl.Tile[[1, ROWS], pl.UINT16, pl.MemRef("a_s", slots=2)[side], pl.Mem.Vec] = pl.tile.create([1, ROWS], pl.UINT16, target_memory=pl.Mem.Vec)
        pairs = pl.tile.reshape(pairs2, [ROWS])
        q_nz, pairs = _quantize_nz(ROWS // 2, flat, tmp_flat, pairs, q_nz)
        if side == 0:
            sf_nz: pl.Tile[[ROWS // 16, 16], pl.BF16, pl.MemRef("a_s", slots=2)[0], pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major)] = pl.tile.create([ROWS // 16, 16], pl.BF16, target_memory=pl.Mem.Vec)
        else:
            sf_nz: pl.Tile[[ROWS // 16, 16], pl.BF16, pl.MemRef("a_s", slots=2)[1], pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major)] = pl.tile.create([ROWS // 16, 16], pl.BF16, target_memory=pl.Mem.Vec)
        own_q: pl.Tile[[ROWS, 128], pl.BF16, pl.MemRef("l1a", slots=6)[0], pl.Mem.Mat] = pl.tile.create([ROWS, 128], pl.BF16, target_memory=pl.Mem.Mat)
        own_sf: pl.Tile[[ROWS, 16], pl.BF16, pl.MemRef("l1s", slots=4)[0], pl.Mem.Mat] = pl.tile.create([ROWS, 16], pl.BF16, target_memory=pl.Mem.Mat)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, side)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, side)
        sent_q = pl.tile.assemble(own_q, q_nz, [lane * (ROWS // 2), side * 64])
        sent_sf = pl.tile.assemble(own_sf, sf_nz, [side * (ROWS // 8) + lane * (ROWS // 16), 0])
        pl.system.set_intra_block(pl.cast(13 + side, pl.INT32), pipe=pl.PipeType.MTE3)
        q_bytes: pl.Tile[[4, (ROWS // 2 + 1) * 32], pl.FP8E8M0, pl.MemRef("a_q", slots=2)[side], pl.Mem.Vec] = pl.tile.create([4, (ROWS // 2 + 1) * 32], pl.FP8E8M0, target_memory=pl.Mem.Vec)
        pl.tile.set_validshape(q_bytes, 4, ROWS * 16)
        mid_live = pl.tensor.view(mid, [ROWS, 8192], offsets=[0, 0])
        mid_nz = pl.tensor.view(mid_live, [256, ROWS * 32])
        mid_nz = pl.store(q_bytes, [worker * 8 + side * 4, lane * (ROWS * 16)], mid_nz)
        codes: pl.Tile[[ROWS // 32, 64], pl.FP8E8M0, pl.MemRef("a_s", slots=2)[side], pl.Mem.Vec] = pl.tile.create([ROWS // 32, 64], pl.FP8E8M0, target_memory=pl.Mem.Vec)
        scale_root = pl.tensor.view(ms, [ROWS // 16, 4096], offsets=[0, 0])
        flat_scale = pl.tensor.view(scale_root, [ROWS * 4, 64])
        flat_scale = pl.store(codes, [worker * (ROWS // 8) + side * (ROWS // 16) + lane * (ROWS // 32), 0], flat_scale)
        pl.system.set_intra_block(pl.cast(10 + side, pl.INT32), pipe=pl.PipeType.MTE3)
    for step in pl.unroll(2, 32):
        bank_b = step % 2
        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, bank_b + 3)
        if step >= 3:
            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, step % 3 + 3)
        raw: pl.Tile[[80, 256], pl.FP8E4M3FN, pl.MemRef("b_raw", slots=2)[bank_b], pl.Mem.Vec] = pl.tile.create([80, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Vec)
        packed_flat = pl.tile.reinterpret_view(pl.tile.reinterpret_view(raw, pl.INT8), pl.BF16, shape=[10240])
        if step % 3 == 0:
            nz_tail = nz0
        elif step % 3 == 1:
            nz_tail = nz1
        else:
            nz_tail = nz2
        with pl.reg_scope(auto_sync=False):
            for next_weight_row2 in pl.hardware_loop(80):
                next_words2 = pl.reg.load(packed_flat, offset=next_weight_row2 * 128, lanes=128)
                next_stored2 = pl.reg.store(nz_tail, offset=next_weight_row2 * 16, value=next_words2, block_stride=81)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, bank_b + 3)
        if step + 2 < 32:
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, bank_b + 3)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, bank_b + 3)
            k = (worker + step + 2) % 32 * 256
            raw_n: pl.Tile[[80, 256], pl.FP8E4M3FN, pl.MemRef("b_raw", slots=2)[bank_b], pl.Mem.Vec] = pl.tile.load(wo, [worker * 160 + lane * 80, k], [80, 256], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
            pl.tile.set_validshape(raw_n, 80, 256)
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, bank_b + 3)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, bank_b + 3)
        target: pl.Tile[[160, 128], pl.BF16, pl.MemRef("l1a", slots=6)[3 + step % 3], pl.Mem.Mat] = pl.tile.create([160, 128], pl.BF16, target_memory=pl.Mem.Mat)
        pl.system.wait_intra_block(pl.cast(2 + step % 3, pl.INT32), pipe=pl.PipeType.MTE3)
        pushed = pl.tile.assemble(target, nz_tail, [lane * 80, 0])
        pl.system.set_intra_block(pl.cast(2 + step % 3, pl.INT32), pipe=pl.PipeType.MTE3)
        if step + 3 < 32:
            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, step % 3 + 3)

    return mid, ms


@pl.jit.incore(level=pl.Level.AIC)
def _tail_cube(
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
    ROWS: pl.constexpr,
):
    """Run grouped Wv, vector requantization and O-B over the live prefix.

    A three-slot L1 pipeline feeds two K=128 L0 banks per K=256 tile. At 256 rows,
    the data tiles use 384 KiB. Wv scales use two 8 KiB tiles per operand. Reusing
    the even input scale slot for the 64 KiB O-B scales leaves 40 KiB for the O-B
    weight scales. The complete layout fits in 512 KiB.
    """
    worker = pl.tile.get_block_idx()
    # Prime both L0 banks once and retire their last releases before the final FIX drain.
    for bank in pl.unroll(2):
        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
    weight = pl.tensor.view(wv, [LOCAL_O_WIDTH, 4096])
    scales = pl.tensor.view(wvs, [512, 1024])
    mailbox: pl.Tile[[ROWS, 128], pl.BF16, pl.MemRef("projection_ub"), pl.Mem.Vec] = pl.tile.create(
        [ROWS, 128], pl.BF16, target_memory=pl.Mem.Vec
    )
    for panel in pl.range(worker, WORKERS, pl.tile.get_block_num()):
        group = panel // 4
        col = panel * 256
        for row in pl.range(0, active, ROWS):
            live = pl.min(ROWS, active - row)
            am = (live + 15) // 16 * 16
            acc_raw: pl.Tile[[ROWS, 256], pl.FP32, pl.MemRef("wv_acc"), pl.Mem.Acc, pl.TileView(compact=pl.CompactMode.normal)] = pl.create_tile([ROWS, 256], dtype=pl.FP32, target_memory=pl.Mem.Acc, compact=True)
            acc = pl.set_validshape(acc_raw, pl.min(am, ROWS), 256)
            # Only the first row tile starts empty. The previous tile loads the first three K blocks
            # of the next row tile. Consume each block two ticks after issuing its load.
            for tick in pl.range(18):
                if tick < 16 and (row == 0 or tick >= 3):
                    write = (row // ROWS * 16 + tick) % 3
                    if tick >= 3:
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, write, core_type=pl.KernelType.AIC)
                    k = tick * 256
                    a_in: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[write], pl.Mem.Mat] = pl.load(x, [row, group * 4096 + k], [ROWS, 256], valid_shape=[live, 256], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NORMAL_FIRST_VICTIM)
                    pl.tile.set_validshape(a_in, ROWS, 256)
                    b_in: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[write], pl.Mem.Mat] = pl.load(weight, [col, k], [256, 256], target_memory=pl.Mem.Mat)
                    pl.tile.set_validshape(b_in, 256, 256)
                    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, write, core_type=pl.KernelType.AIC)
                    # Each INT16 packs two adjacent K=32 exponents. A K=1024 group needs 16 pairs.
                    # Signal the payload before loading scales so MTE1 can start the L0 copies.
                    if tick % 4 == 0:
                        scale_row = group * 64 + tick * 4
                        if tick // 4 % 2 == 0:
                            x_scale_pairs: pl.Tile[[16, ROWS], pl.INT16, pl.MemRef("wv_x_even"), pl.Mem.Mat] = pl.load(xs, [scale_row, row], [16, ROWS], valid_shape=[16, live], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NORMAL_FIRST_VICTIM)
                            pl.tile.set_validshape(x_scale_pairs, 16, ROWS)
                        else:
                            x_scale_pairs: pl.Tile[[16, ROWS], pl.INT16, pl.MemRef("wv_x_odd"), pl.Mem.Mat] = pl.load(xs, [scale_row, row], [16, ROWS], valid_shape=[16, live], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NORMAL_FIRST_VICTIM)
                            pl.tile.set_validshape(x_scale_pairs, 16, ROWS)
                        wv_scale_pairs: pl.Tile[[16, 256], pl.INT16, pl.MemRef("wv_scale", slots=2)[tick // 4 % 2], pl.Mem.Mat] = pl.load(scales, [scale_row, panel % 4 * 256], [16, 256], target_memory=pl.Mem.Mat)
                        pl.tile.set_validshape(wv_scale_pairs, 16, 256)
                        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 6, core_type=pl.KernelType.AIC)
                    if tick == 15 and row + ROWS >= active:
                        # Stage O-B weight scales behind the final Wv payload.
                        ob_pairs: pl.Tile[[128, 160], pl.INT16, pl.MemRef("ob_scale"), pl.Mem.Mat] = pl.load(
                            wos, [0, panel * 160], [128, 160], target_memory=pl.Mem.Mat
                        )
                        pl.tile.set_validshape(ob_pairs, 128, 160)
                if tick >= 2:
                    step = tick - 2
                    read = (row // ROWS * 16 + step) % 3
                    ks = step % 4 * 8
                    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
                    # The scale views have fixed L1 addresses. Only the active stage issues MADs.
                    for scale_stage in pl.unroll(2):
                        if step // 4 % 2 == scale_stage:
                            if scale_stage == 0:
                                sa_read: pl.Tile[[ROWS, 32], pl.FP8E8M0, pl.MemRef("wv_x_even"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([ROWS, 32], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                                sb: pl.Tile[[32, 256], pl.FP8E8M0, pl.MemRef("wv_scale", slots=2)[0], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([32, 256], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                            else:
                                sa_read: pl.Tile[[ROWS, 32], pl.FP8E8M0, pl.MemRef("wv_x_odd"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([ROWS, 32], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                                sb: pl.Tile[[32, 256], pl.FP8E8M0, pl.MemRef("wv_scale", slots=2)[1], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([32, 256], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                            a_read: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[read], pl.Mem.Mat] = pl.tile.create([ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                            b_read: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[read], pl.Mem.Mat] = pl.tile.create([256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                            a_read = pl.set_validshape(a_read, am, 256)
                            bt = pl.tile.transpose_view(b_read)
                            for half in pl.unroll(2):
                                bank = half
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                                left: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef("proj_left", slots=2)[bank], pl.Mem.Left] = pl.tile.extract(a_read, 0, half * 128, [ROWS, 128], target_memory=pl.Mem.Left)
                                right: pl.Tile[[128, 256], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[bank], pl.Mem.Right] = pl.tile.extract(bt, half * 128, 0, [128, 256], target_memory=pl.Mem.Right)
                                if step % 4 == 0 and half == 0:
                                    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 6, core_type=pl.KernelType.AIC)
                                ls: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef("proj_ls", slots=2)[bank], pl.Mem.LeftScale] = pl.tile.extract(sa_read, 0, ks + half * 4, [ROWS, 4], target_memory=pl.Mem.LeftScale)
                                rs: pl.Tile[[4, 256], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[bank], pl.Mem.RightScale] = pl.tile.extract(sb, ks + half * 4, 0, [4, 256], target_memory=pl.Mem.RightScale)
                                if half == 1:
                                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, read, core_type=pl.KernelType.AIC)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                                if step == 0 and half == 0:
                                    acc: pl.Tile[[ROWS, 256], pl.FP32, pl.MemRef("wv_acc"), pl.Mem.Acc, pl.TileView(valid_shape=[pl.min(am, ROWS), 256], compact=pl.CompactMode.normal)] = pl.matmul_mx(left, ls, right, rs)
                                else:
                                    acc: pl.Tile[[ROWS, 256], pl.FP32, pl.MemRef("wv_acc"), pl.Mem.Acc, pl.TileView(valid_shape=[pl.min(am, ROWS), 256], compact=pl.CompactMode.normal)] = pl.matmul_mx_acc(acc, left, ls, right, rs)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                    # Step 11 finishes the last even scale group. Once every vector lane has
                    # published row zero, reuse the even slot for the first O-B scale tile.
                    if step == 11 and row + ROWS >= active and active > ROWS:
                        pl.system.wait_intra_block(9, pipe=pl.PipeType.MTE2)
                        pl.system.wait_intra_block(25, pipe=pl.PipeType.MTE2)
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 4, core_type=pl.KernelType.AIC)
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 4, core_type=pl.KernelType.AIC)
                        band = pl.tensor.view(ms, [ROWS // 16, 4096], offsets=[0, 0])
                        obs = pl.tensor.view(band, [ROWS, 256], layout=pl.MX_A_ZZ)
                        first_sf: pl.Tile[[ROWS, 256], pl.FP8E8M0, pl.MemRef("wv_x_even"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.load(obs, [0, 0], [ROWS, 256], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NORMAL_FIRST_VICTIM)
                    # Refill each outgoing slot with the next Wv tile or the start of O-B.
                    # A single row tile must finish requantization before O-B can read mid.
                    if step >= 13:
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, read, core_type=pl.KernelType.AIC)
                        if row + ROWS < active:
                            next_row = row + ROWS
                            next_live = pl.min(ROWS, active - next_row)
                            next_k = (step - 13) * 256
                            next_b: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[read], pl.Mem.Mat] = pl.load(weight, [col, next_k], [256, 256], target_memory=pl.Mem.Mat)
                            pl.tile.set_validshape(next_b, 256, 256)
                            next_a: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[read], pl.Mem.Mat] = pl.load(x, [next_row, group * 4096 + next_k], [ROWS, 256], valid_shape=[next_live, 256], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NORMAL_FIRST_VICTIM)
                            pl.tile.set_validshape(next_a, ROWS, 256)
                            if step == 13:
                                next_x_pairs: pl.Tile[[16, ROWS], pl.INT16, pl.MemRef("wv_x_even"), pl.Mem.Mat] = pl.load(xs, [group * 64, next_row], [16, ROWS], valid_shape=[16, next_live], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NORMAL_FIRST_VICTIM)
                                pl.tile.set_validshape(next_x_pairs, 16, ROWS)
                                next_wv_pairs: pl.Tile[[16, 256], pl.INT16, pl.MemRef("wv_scale", slots=2)[0], pl.Mem.Mat] = pl.load(scales, [group * 64, panel % 4 * 256], [16, 256], target_memory=pl.Mem.Mat)
                                pl.tile.set_validshape(next_wv_pairs, 16, 256)
                            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
                            if step == 13:
                                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 6, core_type=pl.KernelType.AIC)
                        else:
                            start = (panel + read) % 32 * 256
                            ob_start: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[read], pl.Mem.Mat] = pl.load(wo, [panel * 160, start], [160, 256], target_memory=pl.Mem.Mat)
                            pl.tile.set_validshape(ob_start, 160, 256)
                            if active > ROWS:
                                first_band = pl.tensor.view(mid, [ROWS, 8192], offsets=[0, 0])
                                first_nz = pl.tensor.view(first_band, [ROWS * 2048, 4], layout=pl.MX_A_ZZ)
                                oa_start: pl.Tile[[ROWS * 64, 4], pl.FP8E8M0, pl.MemRef("proj_a", slots=3)[read], pl.Mem.Mat] = pl.load(first_nz, [start // 256 * ROWS * 64, 0], [ROWS * 64, 4], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NORMAL_FIRST_VICTIM)
                                pl.tile.set_validshape(oa_start, ROWS * 64, 4)
                                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
            pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
            # The previous panel owns the mailbox until both consumers finish reading.
            if row > 0 or panel != worker:
                pl.system.wait_intra_block(2, pipe=pl.PipeType.FIX)
                pl.system.wait_intra_block(18, pipe=pl.PipeType.FIX)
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

    for panel in pl.range(worker, WORKERS, pl.tile.get_block_num()):
        col = panel * 160
        if active <= ROWS:
            pl.system.wait_intra_block(10, pipe=pl.PipeType.MTE2)
            pl.system.wait_intra_block(26, pipe=pl.PipeType.MTE2)
        ob_sb: pl.Tile[[256, 160], pl.FP8E8M0, pl.MemRef("ob_scale"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([256, 160], pl.FP8E8M0, target_memory=pl.Mem.Mat)
        for row in pl.range(0, active, ROWS):
            live = pl.min(ROWS, active - row)
            if row > 0 or active <= ROWS:
                band = pl.tensor.view(ms, [ROWS // 16, 4096], offsets=[row // 16, 0])
                obs = pl.tensor.view(band, [ROWS, 256], layout=pl.MX_A_ZZ)
                ob_sa_in: pl.Tile[[ROWS, 256], pl.FP8E8M0, pl.MemRef("wv_x_even"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.load(obs, [0, 0], [ROWS, 256], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NORMAL_FIRST_VICTIM)
            ob_sa_read: pl.Tile[[ROWS, 256], pl.FP8E8M0, pl.MemRef("wv_x_even"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([ROWS, 256], pl.FP8E8M0, target_memory=pl.Mem.Mat)
            ob_acc_raw: pl.Tile[[ROWS, 160], pl.FP32, pl.MemRef("wv_acc"), pl.Mem.Acc, pl.TileView(compact=pl.CompactMode.normal)] = pl.create_tile([ROWS, 160], dtype=pl.FP32, target_memory=pl.Mem.Acc, compact=True)
            ob_acc = pl.set_validshape(ob_acc_raw, pl.min((live + 15) // 16 * 16, ROWS), 160)
            # Keep the O-B loop rolled. The vector lanes have already stored the packed
            # bytes in L1 order, so each activation read is one contiguous K=256 panel.
            # The prefetched payload events for later rows predate their scale loads.
            if row > 0:
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 4, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 4, core_type=pl.KernelType.AIC)
            for tick in pl.range(34):
                # Wv primes row zero when there are multiple row tiles. O-B primes subsequent rows.
                if tick < 32 and (active <= ROWS or tick >= 3):
                    write = (row // ROWS * 32 + tick) % 3
                    if tick >= 3:
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, write, core_type=pl.KernelType.AIC)
                    k = (panel + tick) % 32 * 256
                    mid_band = pl.tensor.view(mid, [ROWS, 8192], offsets=[row, 0])
                    mid_nz = pl.tensor.view(mid_band, [ROWS * 2048, 4], layout=pl.MX_A_ZZ)
                    ob_a_in: pl.Tile[[ROWS * 64, 4], pl.FP8E8M0, pl.MemRef("proj_a", slots=3)[write], pl.Mem.Mat] = pl.load(mid_nz, [k // 256 * ROWS * 64, 0], [ROWS * 64, 4], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NORMAL_FIRST_VICTIM)
                    pl.tile.set_validshape(ob_a_in, ROWS * 64, 4)
                    if row > 0 or tick >= 3:
                        ob_b_in: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[write], pl.Mem.Mat] = pl.load(wo, [col, k], [160, 256], target_memory=pl.Mem.Mat)
                        pl.tile.set_validshape(ob_b_in, 160, 256)
                    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, write, core_type=pl.KernelType.AIC)
                if tick >= 2:
                    step = tick - 2
                    read = (row // ROWS * 32 + step) % 3
                    ks = (panel + step) % 32 * 8
                    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
                    ob_a_read: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[read], pl.Mem.Mat] = pl.tile.create([ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                    ob_b_read: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[read], pl.Mem.Mat] = pl.tile.create([160, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                    ob_a_read = pl.set_validshape(ob_a_read, (live + 15) // 16 * 16, 256)
                    ob_bt = pl.tile.transpose_view(ob_b_read)
                    for half in pl.unroll(2):
                        bank = half
                        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                        ob_right: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[bank], pl.Mem.Right] = pl.tile.extract(ob_bt, half * 128, 0, [128, 160], target_memory=pl.Mem.Right)
                        ob_rs: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[bank], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + half * 4, 0, [4, 160], target_memory=pl.Mem.RightScale)
                        ob_left: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef("proj_left", slots=2)[bank], pl.Mem.Left] = pl.tile.extract(ob_a_read, 0, half * 128, [ROWS, 128], target_memory=pl.Mem.Left)
                        ob_ls: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef("proj_ls", slots=2)[bank], pl.Mem.LeftScale] = pl.tile.extract(ob_sa_read, 0, ks + half * 4, [ROWS, 4], target_memory=pl.Mem.LeftScale)
                        if half == 1:
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, read, core_type=pl.KernelType.AIC)
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                        if step == 0 and half == 0:
                            ob_acc = pl.matmul_mx(ob_left, ob_ls, ob_right, ob_rs)
                        else:
                            ob_acc = pl.matmul_mx_acc(ob_acc, ob_left, ob_ls, ob_right, ob_rs)
                        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                    # The second vector barrier publishes all rows after the first.
                    if step == 29 and row == 0 and ROWS < active:
                        pl.system.wait_intra_block(10, pipe=pl.PipeType.MTE2)
                        pl.system.wait_intra_block(26, pipe=pl.PipeType.MTE2)
                    if step >= 29 and row + ROWS < active:
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, read, core_type=pl.KernelType.AIC)
                        next_k2 = (panel + step - 29) % 32 * 256
                        next_band = pl.tensor.view(mid, [ROWS, 8192], offsets=[row + ROWS, 0])
                        next_nz = pl.tensor.view(next_band, [ROWS * 2048, 4], layout=pl.MX_A_ZZ)
                        ob_next_a: pl.Tile[[ROWS * 64, 4], pl.FP8E8M0, pl.MemRef("proj_a", slots=3)[read], pl.Mem.Mat] = pl.load(next_nz, [next_k2 // 256 * ROWS * 64, 0], [ROWS * 64, 4], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NORMAL_FIRST_VICTIM)
                        pl.tile.set_validshape(ob_next_a, ROWS * 64, 4)
                        ob_next_b: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[read], pl.Mem.Mat] = pl.load(wo, [col, next_k2], [160, 256], target_memory=pl.Mem.Mat)
                        pl.tile.set_validshape(ob_next_b, 160, 256)
                        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
            pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
            # Compact tails have a different accumulator stride. For full tiles, split the
            # 160 BF16 columns at a 128-byte boundary, which alternates every other panel.
            if live < ROWS:
                valid = pl.set_validshape(ob_acc, live, 160)
                y = pl.store(valid, [row, col], y)
            elif panel % 2 == 0:
                major = pl.tile.slice(ob_acc, [ROWS, 128], [0, 0], valid_shape=[live, 128])
                edge = pl.tile.slice(ob_acc, [ROWS, 32], [0, 128], valid_shape=[live, 32])
                y = pl.store(major, [row, col], y)
                y = pl.store(edge, [row, col + 128], y)
            else:
                edge = pl.tile.slice(ob_acc, [ROWS, 32], [0, 0], valid_shape=[live, 32])
                major = pl.tile.slice(ob_acc, [ROWS, 128], [0, 32], valid_shape=[live, 128])
                y = pl.store(edge, [row, col], y)
                y = pl.store(major, [row, col + 32], y)
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 5, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 5, core_type=pl.KernelType.AIC)
            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 5, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 5, core_type=pl.KernelType.AIC)
            pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 5, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 5, core_type=pl.KernelType.AIC)
    for bank in pl.unroll(2):
        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
    # No later L1 refill consumes the three releases from the final O-B row.
    for stage in pl.unroll(3):
        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage, core_type=pl.KernelType.AIC)
    # Publish the last GM store to both vector lanes of this worker.
    pl.system.set_intra_block(12, pipe=pl.PipeType.FIX)
    pl.system.set_intra_block(28, pipe=pl.PipeType.FIX)
    # Drain PIPE_FIX stores to GM before kernel exit.
    pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.S, 0, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.S, 0, core_type=pl.KernelType.AIC)
    return mid, ms, y


@pl.jit.incore(level=pl.Level.AIV)
def _tail_vector(
    mid: pl.InOut[pl.Tensor],
    ms: pl.InOut[pl.Tensor],
    active: pl.Scalar[pl.INDEX],
    ROWS: pl.constexpr,
    HANDOFF: pl.constexpr,
):
    pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
    worker = pl.tile.get_block_idx()
    lane = pl.tile.get_subblock_idx()
    if not HANDOFF:
        # Grant the first staged FIX write once per lane.
        pl.system.set_intra_block(3, pipe=pl.PipeType.V)
    # FIX writes to peer UB offset zero. Keep the mailbox and quantization buffers in
    # the first allocation. The separate NZ staging area follows this workspace.
    pool: pl.Tile[[1, ROWS * 198], pl.BF16, pl.MemRef("a_workspace"), pl.Mem.Vec] = pl.tile.create([1, ROWS * 198], pl.BF16, target_memory=pl.Mem.Vec)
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
            q, codes = _quant_panel(ROWS, mailbox, live, quant, pairs, codes_tmp)
            if row + ROWS < active or panel + pl.tile.get_block_num() < WORKERS:
                pl.system.set_intra_block(2, pipe=pl.PipeType.V)
            if HANDOFF:
                # Four 32-byte NZ columns per lane. BF16 moves pairs of FP8 bytes unchanged.
                # Skip the extra UB bank-padding row when publishing the rounded prefix.
                nz_rows = (live + 15) // 16 * 16
                packed_q = pl.tile.reinterpret_view(quant, pl.BF16, shape=[ROWS * 64])
                nz_panel: pl.Tile[[ROWS, 64], pl.BF16, pl.MemRef("q_pack"), pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one)] = pl.tile.create([ROWS, 64], pl.BF16, target_memory=pl.Mem.Vec)
                with pl.reg_scope(auto_sync=False):
                    pl.reg.mem_bar("VST_VLD")
                    for nz_row in pl.hardware_loop(nz_rows):
                        words = pl.reg.load(packed_q, offset=nz_row * 64, lanes=64)
                        nz_written = pl.reg.store(nz_panel, offset=nz_row * 16, value=words, block_stride=ROWS + 1)
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
            s_live = pl.set_validshape(codes, (live + 15) // 16, 64)
            if HANDOFF:
                q_bytes: pl.Tile[[4, (ROWS + 1) * 32], pl.FP8E8M0, pl.MemRef("q_pack"), pl.Mem.Vec] = pl.tile.create([4, (ROWS + 1) * 32], pl.FP8E8M0, target_memory=pl.Mem.Vec)
                q_output = pl.set_validshape(q_bytes, 4, nz_rows * 32)
                mid_band = pl.tensor.view(mid, [ROWS, 8192], offsets=[row, 0])
                mid_nz = pl.tensor.view(mid_band, [256, ROWS * 32])
                mid_nz = pl.store(q_output, [panel * 8 + lane * 4, 0], mid_nz)
            else:
                # Prefill publishes ND rows for the separate O-B launch.
                q_live = pl.set_validshape(q, live, 128)
                mid = pl.store(q_live, [row, panel * 256 + lane * 128], mid)
            ms = pl.store(s_live, [row // 16, panel * 128 + lane * 64], ms)
            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
            if HANDOFF and row == 0 and active > ROWS:
                pl.system.syncall(core_type=pl.KernelType.AIV)
                pl.system.set_intra_block(9, pipe=pl.PipeType.MTE3)
    if HANDOFF:
        pl.system.syncall(core_type=pl.KernelType.AIV)
        pl.system.set_intra_block(10, pipe=pl.PipeType.MTE3)
        pl.system.wait_intra_block(12, pipe=pl.PipeType.V)
    return mid, ms


@pl.jit.inline(auto_scope=False)
def _stream_vector(
    wv: pl.Tensor,
    wo: pl.Tensor,
    mid: pl.Tensor,
    ms: pl.Tensor,
    active: pl.Scalar[pl.INDEX],
    ROWS: pl.constexpr,
):
    mid, ms = _tail_vector(mid, ms, active, ROWS, True)
    return mid, ms


def _make_decode_kernel(cube, vector):
    """Bind one pair of schedules to the shared decode ABI before tracing."""

    @pl.jit.incore(level=pl.Level.CORE_GROUP)
    def _decode_group(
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
        ROWS: pl.constexpr,
    ):
        mid, ms, y = cube(x, xs, wv, wvs, wo, wos, mid, ms, active, y, ROWS)
        mid, ms = vector(wv, wo, mid, ms, active, ROWS)
        return mid, ms, y

    return _decode_group


_compact = _make_decode_kernel(_compact_cube, _compact_vector)
_wide = _make_decode_kernel(_wide_cube, _wide_vector)
_streamed = _make_decode_kernel(_tail_cube, _stream_vector)


def _make_row_dispatch(tiles):
    """Bind each row tile to its schedule and emit a balanced decision tree.

    PyPTO specializes the leaves when the enclosing graph is built. The runtime
    row count only selects a precompiled launch.
    """
    if len(tiles) == 1:
        rows, kernel = tiles[0]

        @pl.jit.inline(auto_scope=False)
        def launch(
            x: pl.Tensor,
            xs: pl.Tensor,
            wv: pl.Tensor,
            wvs: pl.Tensor,
            wo: pl.Tensor,
            wos: pl.Tensor,
            mid: pl.Tensor,
            ms: pl.Tensor,
            active: pl.Scalar[pl.INDEX],
            y: pl.Tensor,
            size: pl.Scalar[pl.INDEX],
        ):
            with pl.spmd(pl.system.available_cluster_count(), sync_start=True, name_hint="mx_o_projection") as done:
                mid, ms, y = kernel(x, xs, wv, wvs, wo, wos, mid, ms, active, y, rows)
            return done

        return launch

    split = len(tiles) // 2
    limit = tiles[split - 1][0]
    lower = _make_row_dispatch(tiles[:split])
    upper = _make_row_dispatch(tiles[split:])

    @pl.jit.inline(auto_scope=False)
    def select(
        x: pl.Tensor,
        xs: pl.Tensor,
        wv: pl.Tensor,
        wvs: pl.Tensor,
        wo: pl.Tensor,
        wos: pl.Tensor,
        mid: pl.Tensor,
        ms: pl.Tensor,
        active: pl.Scalar[pl.INDEX],
        y: pl.Tensor,
        size: pl.Scalar[pl.INDEX],
    ):
        if size <= limit:
            done = lower(x, xs, wv, wvs, wo, wos, mid, ms, active, y, size)
        else:
            done = upper(x, xs, wv, wvs, wo, wos, mid, ms, active, y, size)
        return done

    return select


# A K256 Wv operand fits a 32 KiB L0A bank for up to half a tile.
# With multiple passes the average live prefix always exceeds half a tile.
_single_pass = _make_row_dispatch(tuple((m, _compact if m <= DEC_TILE // 2 else _wide) for m in DEC_ROW_TILES))
_multi_pass = _make_row_dispatch(tuple((m, _streamed) for m in DEC_ROW_TILES if m > DEC_TILE // 2))


@pl.jit.inline(auto_scope=False)
def _decode(
    x: pl.Tensor,
    xs: pl.Tensor,
    wv: pl.Tensor,
    wvs: pl.Tensor,
    wo: pl.Tensor,
    wos: pl.Tensor,
    y: pl.Tensor,
    active: pl.Scalar[pl.INDEX],
):
    """Choose the fewest passes and the smallest tile that covers their average row count."""
    passes = (active + DEC_TILE - 1) // DEC_TILE
    padded = passes * DEC_TILE
    # An E8M0 carrier preserves the packed FP8 bytes for the MX_A_ZZ load.
    mid = pl.create_tensor([padded, LOCAL_O_WIDTH], dtype=pl.FP8E8M0)
    ms = pl.create_tensor([padded // 16, LOCAL_O_WIDTH // 2], dtype=pl.FP8E8M0)
    if active <= DEC_TILE:
        ready = _single_pass(x, xs, wv, wvs, wo, wos, mid, ms, active, y, active)
    else:
        per_pass = (active + passes - 1) // passes
        ready = _multi_pass(x, xs, wv, wvs, wo, wos, mid, ms, active, y, per_pass)
    return ready


@pl.jit.incore(level=pl.Level.AIC)
def _pre_cube(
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
    run_wv: pl.constexpr,
    ROWS: pl.constexpr,
    OB_ROWS: pl.constexpr,
):
    """Feed both vector lanes from Wv, then stream O-B through three L1 slots."""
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
    if not run_wv:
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


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _pre_group(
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
    run_wv: pl.constexpr,
    ROWS: pl.constexpr,
    OB_ROWS: pl.constexpr,
):
    mid, ms, y = _pre_cube(x, xs, wv, wvs, wo, wos, mid, ms, active, y, run_wv, ROWS, OB_ROWS)
    mid, ms = _tail_vector(mid, ms, active, ROWS, False)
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
    run_wv: pl.constexpr,
    deps: pl.Array[1, pl.TASK_ID],
    dep_count: pl.constexpr,
    ROWS: pl.constexpr,
    OB_ROWS: pl.constexpr,
):
    """Requantize grouped Wv panels or consume them, one prefill launch."""
    # Different prefill chunks can have different scale pitches. Pass a unit-stride view to the shared Cube kernel.
    scale_storage = pl.reshape(xs, [512 * pl.tensor.dim(xs, 1)])
    with pl.spmd(pl.system.available_cluster_count(), sync_start=False, name_hint="mx_o_projection",
                 deps=[deps[i] for i in range(dep_count)]) as ready:
        if run_wv:
            mid, ms, y = _pre_group(
                x, scale_storage,
                wv, wvs, wo, wos,
                mid, ms,
                active,
                y,
                run_wv, ROWS, OB_ROWS,
            )
        else:
            mid, ms, y = _pre_cube(
                x, scale_storage,
                wv, wvs, wo, wos,
                mid, ms,
                active,
                y,
                run_wv, ROWS, OB_ROWS,
            )
    return ready


@pl.jit.inline(auto_scope=False)
def _prefill(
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
    run_wv: pl.constexpr,
    deps: pl.Array[1, pl.TASK_ID],
    dep_count: pl.constexpr,
):
    """Run one prefill launch: Wv with requantization, or O-B over a published mid.

    Either pass tiles 128 rows up to its split point and 256 rows above it. The Wv pass
    also requantizes, so it splits earlier than the O-B pass.
    """
    if run_wv:
        split = 512
    else:
        split = 1024
    if active <= split:
        ready = _pre_pipeline(x, xs, wv, wvs, mid, ms, active, wo, wos, y, run_wv, deps, dep_count, 128, 256)
    else:
        ready = _pre_pipeline(x, xs, wv, wvs, mid, ms, active, wo, wos, y, run_wv, deps, dep_count, 256, 256)
    return ready


@pl.jit.inline(auto_scope=False)
def mx_o_projection(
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
    """Project Wv, requantize to MXFP8 and project O-B. Return y and the completion task.

    Decode uses one mixed launch over all 32 clusters (a full-cluster barrier needs every producer
    co-resident). Prefill, or any smaller cluster count, runs Wv with requantization and O-B as two
    dependent launches. Rows at or beyond `active_rows` keep their contents, except that an empty
    projection zeroes every row of y.
    """
    rows = pl.tensor.dim(y, 0)
    active = pl.cast(active_rows, pl.INDEX)
    if active > 0:
        # Limit every schedule to the runtime prefix of the caller's output.
        target = pl.slice(y, [active, D], [0, 0])
        if not prefill and pl.system.available_cluster_count() == WORKERS:
            done = _decode(x, xs, wv, wvs, wo, wos, target, active)
        else:
            padded = pl.max(PAD_ROWS, (rows + PAD_ROWS - 1) // PAD_ROWS * PAD_ROWS)
            ms = pl.create_tensor([padded // 16, LOCAL_O_WIDTH // 2], dtype=pl.FP8E8M0)
            mid = pl.create_tensor([padded, LOCAL_O_WIDTH], dtype=pl.FP8E4M3FN)
            ready = _prefill(x, xs, wv, wvs, mid, ms, active, wo, wos, target, True, None, 0)
            dep = pl.array.create(1, pl.TASK_ID)
            dep[0] = ready
            done = _prefill(x, xs, wv, wvs, mid, ms, active, wo, wos, target, False, dep, 1)
    else:
        # Clear all output rows on an empty projection.
        clusters = pl.system.available_cluster_count()
        with pl.spmd(clusters, name_hint="mx_o_projection_clear") as done:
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
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_signal_retire", allow_early_resolve=False):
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
    projected, _done = mx_o_projection(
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
        (129, True, False), (129, True, True), (256, False, False), (384, False, False), (1025, False, True),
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
