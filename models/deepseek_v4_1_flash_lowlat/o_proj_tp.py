# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: devices=2
# ci: no-sim
# VPTO register helpers require real A5 device execution.
"""V4.1 inverse RoPE, grouped W8A8 MXFP8 output projection, and HC post."""

from __future__ import annotations

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "models.deepseek_v4_1_flash_lowlat"


from pathlib import Path

import pypto.language as pl
import pypto.language.distributed as pld
import torch
from pypto.runtime import pto_isa_include_dir

from .comm_mesh import (
    MESH_WINDOW_ROWS,
    PULL_ATTENTION_MESH,
    all_reduce_mesh_hc_post_collapse,
    clear_mesh_signals,
    mesh_pull_hc_post_collapse,
    mesh_wire_row,
)
from .config import (
    FLASH as M,
)
from .config import (
    COMPRESSED_CACHE_BYTES,
    LOCAL_H,
    LOCAL_O_GROUPS,
    LOCAL_O_WIDTH,
    T_PAD,
    TP_SIZE,
    WINDOW_CACHE_BYTES,
)
from .gemm import golden_mxfp8_linear_grouped_sum, mx_projection_tile
from .hc import HC_MULT, SINKHORN_T_TILE, hc_sinkhorn, hc_sinkhorn_rows
from .qkv_proj_rope import golden_rope_interleave
from .quant import unpack_fp8_nz, unstack_mx_b_banks
from .sparse_attention import SPARSE_COMPACT_PARTIAL_STRIDE, SPARSE_COMPACT_STAT_OFFSET, WINDOW_KEYS, gather_sparse_attention_partials

# model config
D = M.hidden_size
HEAD_DIM = M.head_dim
ROPE_DIM = M.qk_rope_head_dim
O_LORA = M.o_lora_rank
O_GROUP_IN = M.num_attention_heads * M.head_dim // M.o_groups
INDEX_TOPK = M.index_topk


O_OUT_TILE = 160
# A K512 strip fits at most 128 FP8 columns in the Cube Right buffer.
O_A_TILE = min(128, LOCAL_O_WIDTH // 16)
O_A_OWNERS = LOCAL_O_WIDTH // O_A_TILE
O_A_K_GROUPS = O_GROUP_IN // 32
O_B_K_GROUPS = LOCAL_O_WIDTH // 32
O_MERGE_READY = 10
O_LATENT_READY = 15
O_A_SLOT = T_PAD * O_A_TILE * 4
O_A_SLOTS = 2
O_A_FIFO_BYTES = O_A_SLOT * O_A_SLOTS
O_QUANT_HEADS_PER_GROUP = 8
O_QUANT_LANES = 64                      # FP32 lanes in one 256-byte vector register
O_QUANT_SCALE_GROUPS = HEAD_DIM // 32
O_QUANT_SCALE_COLS = 256                # scale bytes per block row and head
O_QUANT_ROPE_PAIRS = ROPE_DIM // 2
O_QUANT_ROPE_UNROLL = 8
MERGE_STRIPS_PER_HEAD = min(8, 64 // LOCAL_H)
MERGE_STRIP_COLS = HEAD_DIM // MERGE_STRIPS_PER_HEAD
MERGE_STRIP_SCALE_GROUPS = MERGE_STRIP_COLS // 32
MERGE_STRIP_SCALE_BYTES = T_PAD * MERGE_STRIP_SCALE_GROUPS


@pl.jit.inline(auto_scope=False)
def _inverse_rope_tail_loaded(
    cols: pl.constexpr, window: pl.Tile[[T_PAD, cols], pl.BF16, pl.Mem.Vec],  # noqa: F821
    cos_tile: pl.Tile[[T_PAD, O_QUANT_ROPE_PAIRS], pl.FP32, pl.Mem.Vec],
    sin_tile: pl.Tile[[T_PAD, O_QUANT_ROPE_PAIRS], pl.FP32, pl.Mem.Vec],
    rows: pl.Scalar[pl.INT32],
):
    value = pl.tile.reshape(window, [T_PAD * cols])
    cos_flat = pl.tile.reshape(pl.tile.set_validshape(cos_tile, T_PAD, O_QUANT_ROPE_PAIRS), [T_PAD * O_QUANT_ROPE_PAIRS])
    sin_flat = pl.tile.reshape(pl.tile.set_validshape(sin_tile, T_PAD, O_QUANT_ROPE_PAIRS), [T_PAD * O_QUANT_ROPE_PAIRS])
    # Rotate the trailing BF16 pairs and round back to BF16.
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=O_QUANT_LANES)
        lane = pl.reg.index_gen(0, lanes=O_QUANT_LANES, dtype=pl.UINT32)
        one = pl.reg.broadcast(1, lanes=O_QUANT_LANES, dtype=pl.UINT32)
        # ix1 is the partner lane of each (real, imaginary) pair, and
        # pair_index the trig element both lanes of a pair share.
        tmp = pl.reg.shift_rights(lane, 1, full)
        tmp = pl.reg.shift_lefts(tmp, 1, full)
        tmp = pl.reg.sub(lane, tmp)
        tmp = pl.reg.shift_lefts(tmp, 1, full)
        ix1 = pl.reg.add(lane, one)
        ix1 = pl.reg.sub(ix1, tmp)
        pair_index = pl.reg.shift_rights(lane, 1, full)
        even = pl.reg.compare(ix1, lane, full, predicate="gt")
        # Read the eight input rows before writing their rounded RoPE tails.
        # This shares the load-to-store synchronization across the group.
        for row_group in pl.hardware_loop(rows // O_QUANT_ROPE_UNROLL):
            row0 = row_group * O_QUANT_ROPE_UNROLL
            value_offset0 = row0 * cols + (cols - ROPE_DIM)
            trig_base0 = row0 * O_QUANT_ROPE_PAIRS
            cosine0 = pl.reg.gather(cos_flat, pair_index, full, base_offset=trig_base0)
            sine0 = pl.reg.gather(sin_flat, pair_index, full, base_offset=trig_base0)
            raw0 = pl.reg.load(value, offset=value_offset0, lanes=O_QUANT_LANES)
            row1 = row_group * O_QUANT_ROPE_UNROLL + 1
            value_offset1 = row1 * cols + (cols - ROPE_DIM)
            trig_base1 = row1 * O_QUANT_ROPE_PAIRS
            cosine1 = pl.reg.gather(cos_flat, pair_index, full, base_offset=trig_base1)
            sine1 = pl.reg.gather(sin_flat, pair_index, full, base_offset=trig_base1)
            raw1 = pl.reg.load(value, offset=value_offset1, lanes=O_QUANT_LANES)
            row2 = row_group * O_QUANT_ROPE_UNROLL + 2
            value_offset2 = row2 * cols + (cols - ROPE_DIM)
            trig_base2 = row2 * O_QUANT_ROPE_PAIRS
            cosine2 = pl.reg.gather(cos_flat, pair_index, full, base_offset=trig_base2)
            sine2 = pl.reg.gather(sin_flat, pair_index, full, base_offset=trig_base2)
            raw2 = pl.reg.load(value, offset=value_offset2, lanes=O_QUANT_LANES)
            row3 = row_group * O_QUANT_ROPE_UNROLL + 3
            value_offset3 = row3 * cols + (cols - ROPE_DIM)
            trig_base3 = row3 * O_QUANT_ROPE_PAIRS
            cosine3 = pl.reg.gather(cos_flat, pair_index, full, base_offset=trig_base3)
            sine3 = pl.reg.gather(sin_flat, pair_index, full, base_offset=trig_base3)
            raw3 = pl.reg.load(value, offset=value_offset3, lanes=O_QUANT_LANES)
            row4 = row_group * O_QUANT_ROPE_UNROLL + 4
            value_offset4 = row4 * cols + (cols - ROPE_DIM)
            trig_base4 = row4 * O_QUANT_ROPE_PAIRS
            cosine4 = pl.reg.gather(cos_flat, pair_index, full, base_offset=trig_base4)
            sine4 = pl.reg.gather(sin_flat, pair_index, full, base_offset=trig_base4)
            raw4 = pl.reg.load(value, offset=value_offset4, lanes=O_QUANT_LANES)
            row5 = row_group * O_QUANT_ROPE_UNROLL + 5
            value_offset5 = row5 * cols + (cols - ROPE_DIM)
            trig_base5 = row5 * O_QUANT_ROPE_PAIRS
            cosine5 = pl.reg.gather(cos_flat, pair_index, full, base_offset=trig_base5)
            sine5 = pl.reg.gather(sin_flat, pair_index, full, base_offset=trig_base5)
            raw5 = pl.reg.load(value, offset=value_offset5, lanes=O_QUANT_LANES)
            row6 = row_group * O_QUANT_ROPE_UNROLL + 6
            value_offset6 = row6 * cols + (cols - ROPE_DIM)
            trig_base6 = row6 * O_QUANT_ROPE_PAIRS
            cosine6 = pl.reg.gather(cos_flat, pair_index, full, base_offset=trig_base6)
            sine6 = pl.reg.gather(sin_flat, pair_index, full, base_offset=trig_base6)
            raw6 = pl.reg.load(value, offset=value_offset6, lanes=O_QUANT_LANES)
            row7 = row_group * O_QUANT_ROPE_UNROLL + 7
            value_offset7 = row7 * cols + (cols - ROPE_DIM)
            trig_base7 = row7 * O_QUANT_ROPE_PAIRS
            cosine7 = pl.reg.gather(cos_flat, pair_index, full, base_offset=trig_base7)
            sine7 = pl.reg.gather(sin_flat, pair_index, full, base_offset=trig_base7)
            raw7 = pl.reg.load(value, offset=value_offset7, lanes=O_QUANT_LANES)

            sine_negative0 = pl.reg.muls(sine0, -1.0, full)
            rotated0 = pl.reg.convert(raw0, dtype=pl.FP32)
            swapped0 = pl.reg.gather_lanes(rotated0, ix1)
            scaled_real0 = pl.reg.mul(rotated0, cosine0)
            scaled_imag0 = pl.reg.mul(swapped0, sine_negative0)
            real0 = pl.reg.sub(scaled_real0, scaled_imag0)
            imag0 = pl.reg.add(scaled_imag0, scaled_real0)
            result0 = pl.reg.select(even, real0, imag0)
            tail0 = pl.reg.convert(result0, dtype=pl.BF16, rounding="R", saturate=False)
            sine_negative1 = pl.reg.muls(sine1, -1.0, full)
            rotated1 = pl.reg.convert(raw1, dtype=pl.FP32)
            swapped1 = pl.reg.gather_lanes(rotated1, ix1)
            scaled_real1 = pl.reg.mul(rotated1, cosine1)
            scaled_imag1 = pl.reg.mul(swapped1, sine_negative1)
            real1 = pl.reg.sub(scaled_real1, scaled_imag1)
            imag1 = pl.reg.add(scaled_imag1, scaled_real1)
            result1 = pl.reg.select(even, real1, imag1)
            tail1 = pl.reg.convert(result1, dtype=pl.BF16, rounding="R", saturate=False)
            sine_negative2 = pl.reg.muls(sine2, -1.0, full)
            rotated2 = pl.reg.convert(raw2, dtype=pl.FP32)
            swapped2 = pl.reg.gather_lanes(rotated2, ix1)
            scaled_real2 = pl.reg.mul(rotated2, cosine2)
            scaled_imag2 = pl.reg.mul(swapped2, sine_negative2)
            real2 = pl.reg.sub(scaled_real2, scaled_imag2)
            imag2 = pl.reg.add(scaled_imag2, scaled_real2)
            result2 = pl.reg.select(even, real2, imag2)
            tail2 = pl.reg.convert(result2, dtype=pl.BF16, rounding="R", saturate=False)
            sine_negative3 = pl.reg.muls(sine3, -1.0, full)
            rotated3 = pl.reg.convert(raw3, dtype=pl.FP32)
            swapped3 = pl.reg.gather_lanes(rotated3, ix1)
            scaled_real3 = pl.reg.mul(rotated3, cosine3)
            scaled_imag3 = pl.reg.mul(swapped3, sine_negative3)
            real3 = pl.reg.sub(scaled_real3, scaled_imag3)
            imag3 = pl.reg.add(scaled_imag3, scaled_real3)
            result3 = pl.reg.select(even, real3, imag3)
            tail3 = pl.reg.convert(result3, dtype=pl.BF16, rounding="R", saturate=False)
            sine_negative4 = pl.reg.muls(sine4, -1.0, full)
            rotated4 = pl.reg.convert(raw4, dtype=pl.FP32)
            swapped4 = pl.reg.gather_lanes(rotated4, ix1)
            scaled_real4 = pl.reg.mul(rotated4, cosine4)
            scaled_imag4 = pl.reg.mul(swapped4, sine_negative4)
            real4 = pl.reg.sub(scaled_real4, scaled_imag4)
            imag4 = pl.reg.add(scaled_imag4, scaled_real4)
            result4 = pl.reg.select(even, real4, imag4)
            tail4 = pl.reg.convert(result4, dtype=pl.BF16, rounding="R", saturate=False)
            sine_negative5 = pl.reg.muls(sine5, -1.0, full)
            rotated5 = pl.reg.convert(raw5, dtype=pl.FP32)
            swapped5 = pl.reg.gather_lanes(rotated5, ix1)
            scaled_real5 = pl.reg.mul(rotated5, cosine5)
            scaled_imag5 = pl.reg.mul(swapped5, sine_negative5)
            real5 = pl.reg.sub(scaled_real5, scaled_imag5)
            imag5 = pl.reg.add(scaled_imag5, scaled_real5)
            result5 = pl.reg.select(even, real5, imag5)
            tail5 = pl.reg.convert(result5, dtype=pl.BF16, rounding="R", saturate=False)
            sine_negative6 = pl.reg.muls(sine6, -1.0, full)
            rotated6 = pl.reg.convert(raw6, dtype=pl.FP32)
            swapped6 = pl.reg.gather_lanes(rotated6, ix1)
            scaled_real6 = pl.reg.mul(rotated6, cosine6)
            scaled_imag6 = pl.reg.mul(swapped6, sine_negative6)
            real6 = pl.reg.sub(scaled_real6, scaled_imag6)
            imag6 = pl.reg.add(scaled_imag6, scaled_real6)
            result6 = pl.reg.select(even, real6, imag6)
            tail6 = pl.reg.convert(result6, dtype=pl.BF16, rounding="R", saturate=False)
            sine_negative7 = pl.reg.muls(sine7, -1.0, full)
            rotated7 = pl.reg.convert(raw7, dtype=pl.FP32)
            swapped7 = pl.reg.gather_lanes(rotated7, ix1)
            scaled_real7 = pl.reg.mul(rotated7, cosine7)
            scaled_imag7 = pl.reg.mul(swapped7, sine_negative7)
            real7 = pl.reg.sub(scaled_real7, scaled_imag7)
            imag7 = pl.reg.add(scaled_imag7, scaled_real7)
            result7 = pl.reg.select(even, real7, imag7)
            tail7 = pl.reg.convert(result7, dtype=pl.BF16, rounding="R", saturate=False)

            _rotated0 = pl.reg.store(value, offset=value_offset0, value=tail0)
            _rotated1 = pl.reg.store(value, offset=value_offset1, value=tail1)
            _rotated2 = pl.reg.store(value, offset=value_offset2, value=tail2)
            _rotated3 = pl.reg.store(value, offset=value_offset3, value=tail3)
            _rotated4 = pl.reg.store(value, offset=value_offset4, value=tail4)
            _rotated5 = pl.reg.store(value, offset=value_offset5, value=tail5)
            _rotated6 = pl.reg.store(value, offset=value_offset6, value=tail6)
            _rotated7 = pl.reg.store(value, offset=value_offset7, value=tail7)

        for remainder_row in pl.hardware_loop(rows % O_QUANT_ROPE_UNROLL):
            row = rows // O_QUANT_ROPE_UNROLL * O_QUANT_ROPE_UNROLL + remainder_row
            # Match vgather2(cos/sin + row * 32, pair_index, all).
            trig_base = row * O_QUANT_ROPE_PAIRS
            cosine_v = pl.reg.gather(cos_flat, pair_index, full, base_offset=trig_base)
            sine_v = pl.reg.gather(sin_flat, pair_index, full, base_offset=trig_base)
            sine_v = pl.reg.muls(sine_v, -1.0, full)
            raw = pl.reg.load(value, offset=row * cols + (cols - ROPE_DIM), lanes=O_QUANT_LANES)
            rotated = pl.reg.convert(raw, dtype=pl.FP32)
            swapped = pl.reg.gather_lanes(rotated, ix1)
            scaled_real = pl.reg.mul(rotated, cosine_v)
            scaled_imag = pl.reg.mul(swapped, sine_v)
            real = pl.reg.sub(scaled_real, scaled_imag)
            imag = pl.reg.add(scaled_imag, scaled_real)
            rotated = pl.reg.select(even, real, imag)
            raw = pl.reg.convert(rotated, dtype=pl.BF16, rounding="R", saturate=False)
            _rotated = pl.reg.store(value, offset=row * cols + (cols - ROPE_DIM), value=raw)


@pl.jit.inline(auto_scope=False)
def _inverse_rope_tail(
    cols: pl.constexpr, window: pl.Tile[[T_PAD, cols], pl.BF16, pl.Mem.Vec],  # noqa: F821
    cosine: pl.Tensor, sine: pl.Tensor, rows: pl.Scalar[pl.INT32],
):
    cos_tile = pl.load(cosine, [0, 0], [T_PAD, O_QUANT_ROPE_PAIRS],
                       valid_shape=[rows, O_QUANT_ROPE_PAIRS], target_memory=pl.Mem.Vec)
    sin_tile = pl.load(sine, [0, 0], [T_PAD, O_QUANT_ROPE_PAIRS],
                       valid_shape=[rows, O_QUANT_ROPE_PAIRS], target_memory=pl.Mem.Vec)
    _inverse_rope_tail_loaded(cols, window, cos_tile, sin_tile, rows)


@pl.jit.inline(auto_scope=False)
def _quantize_o_tile(
    cols: pl.constexpr, scale_groups: pl.constexpr, scale_bytes: pl.constexpr,
    window: pl.Tile[[T_PAD, cols], pl.BF16, pl.Mem.Vec],  # noqa: F821
    rows: pl.Scalar[pl.INT32], group: pl.Scalar[pl.INDEX],
    payload_col: pl.Scalar[pl.INDEX], scale_col: pl.Scalar[pl.INDEX],
    payload: pl.Tensor, scales: pl.Tensor,
):
    # OCP TQUANT works on 128 BF16 group maxima at a time.
    max_workspace = pl.create_tile([1, ((scale_bytes + 127) // 128) * 128], dtype=pl.BF16)
    scale_workspace = pl.create_tile([1, ((scale_bytes + 127) // 128) * 128], dtype=pl.BF16)
    max_workspace = pl.tile.set_validshape(max_workspace, 1, scale_bytes)
    scale_workspace = pl.tile.set_validshape(scale_workspace, 1, scale_bytes)
    payload_bytes, exponents = pl.tile.quant_mx_raw(window, max_workspace, scale_workspace, group_axis=1)
    zz_tmp = pl.create_tile([1, ((64 + scale_groups + 31) // 32) * 32], dtype=pl.UINT8)
    packed = pl.tmov_x2zz(exponents, zz_tmp, group_axis=1, dst_rows=T_PAD, dst_cols=scale_groups)
    scale_tile = pl.tile.reinterpret_view(packed, pl.FP8E8M0)
    pl.store(pl.reshape(scale_tile, [1, scale_bytes]), [group, scale_col], scales)

    # TQUANT uses a finite reciprocal for scale code zero. Preserve the
    # projection contract by clearing magnitude bits in those groups.
    words = pl.reinterpret_view(payload_bytes, pl.UINT32, shape=[T_PAD * cols // 4])
    with pl.reg_scope():
        groups = pl.reg.full_mask(lanes=8)
        scale_index = pl.reg.index_gen(0, lanes=8, dtype=pl.UINT16)
        keep = pl.reg.broadcast(0xFFFFFFFF, lanes=8, dtype=pl.UINT32)
        sign = pl.reg.broadcast(0x80808080, lanes=8, dtype=pl.UINT32)
        full_words = pl.reg.full_mask(lanes=64)
        for block in pl.hardware_loop((rows * cols + 255) // 256):
            index = pl.cast(block * 8, pl.INDEX)
            scale = pl.reg.gather(exponents, scale_index, groups, base_offset=index)
            scale_u32 = pl.reg.convert(scale, dtype=pl.UINT32)
            nonzero = pl.reg.compares(scale_u32, 0, groups, predicate="ne")
            byte_mask = pl.reg.select(nonzero, keep, sign)
            word_mask = pl.reg.group_broadcast(byte_mask, lanes=64)
            offset = block * 64
            value_words = pl.reg.load(words, offset, lanes=64)
            zeroed_words = pl.reg.bitwise_and(value_words, word_mask, full_words)
            _payload_words = pl.reg.store(words, offset, zeroed_words)
    payload_tile = pl.tile.reinterpret_view(payload_bytes, pl.FP8E4M3FN)
    pl.store(payload_tile, [group * T_PAD, payload_col], payload)


@pl.jit.inline(auto_scope=False)
def _merge_split_partials_strip(
    partials: pl.Tensor, attn_sink: pl.Tensor, head: pl.Scalar[pl.INDEX],
    col0: pl.Scalar[pl.INDEX], num_tokens: pl.Scalar[pl.INT32], split_parts: pl.constexpr,
):
    window = pl.tile.full([T_PAD, MERGE_STRIP_COLS], dtype=pl.BF16, value=0.0)
    values = pl.tile.reshape(window, [T_PAD * MERGE_STRIP_COLS])
    sink_tile = pl.load(attn_sink, [0], [LOCAL_H], target_memory=pl.Mem.Vec)
    # Stage the valid token partitions together. Read only the eight heads sharing an aligned FP32 row.
    valid_parts = pl.cast(num_tokens, pl.INDEX) * split_parts
    first_head = head // 8 * 8
    maxima = pl.load(partials, [0, SPARSE_COMPACT_STAT_OFFSET + first_head], [T_PAD * split_parts, 8],
                     valid_shape=[valid_parts, 8], target_memory=pl.Mem.Vec)
    sums = pl.load(partials, [0, SPARSE_COMPACT_STAT_OFFSET + 64 + first_head], [T_PAD * split_parts, 8],
                   valid_shape=[valid_parts, 8], target_memory=pl.Mem.Vec)
    m_flat = pl.reshape(pl.set_validshape(maxima, T_PAD * split_parts, 8), [T_PAD * split_parts * 8])
    l_flat = pl.reshape(pl.set_validshape(sums, T_PAD * split_parts, 8), [T_PAD * split_parts * 8])
    numerators = pl.load(partials, [0, head * HEAD_DIM + col0], [T_PAD * split_parts, MERGE_STRIP_COLS],
                         valid_shape=[valid_parts, MERGE_STRIP_COLS], target_memory=pl.Mem.Vec)
    numerators = pl.set_validshape(numerators, T_PAD * split_parts, MERGE_STRIP_COLS)
    o_flat = pl.reshape(numerators, [T_PAD * split_parts * MERGE_STRIP_COLS])
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=64)
        active = pl.reg.active_mask(split_parts, lanes=64)
        lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
        offsets = pl.reg.shift_lefts(lane, 3, full)
        first = pl.reg.broadcast(0, lanes=64, dtype=pl.UINT32)
        sink = pl.reg.gather(sink_tile, first, full, base_offset=head)
        zero = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        for t in pl.hardware_loop(pl.cast(num_tokens, pl.INDEX)):
            slot = t * split_parts
            m = pl.reg.gather(m_flat, offsets, active, base_offset=slot * 8 + head % 8)
            l = pl.reg.gather(l_flat, offsets, active, base_offset=slot * 8 + head % 8)
            nonempty = pl.reg.compares(l, 0.0, active, predicate="gt")
            m_eff = pl.reg.select(nonempty, m, sink)
            peak = pl.reg.reduce_max(m_eff, active)
            peak = pl.reg.broadcast(peak, lanes=64, dtype=pl.FP32)
            peak = pl.reg.maximum(peak, sink, full)
            diff = pl.reg.sub(m_eff, peak, active)
            alpha = pl.reg.exp(diff, active)
            alpha = pl.reg.select(nonempty, alpha, zero)
            scaled = pl.reg.mul(l, alpha, active)
            total = pl.reg.reduce_sum(scaled, active, reassoc=True)
            den = pl.reg.broadcast(total, lanes=64, dtype=pl.FP32)
            sink_diff = pl.reg.sub(sink, peak, full)
            sink_mass = pl.reg.exp(sink_diff, full)
            den = pl.reg.add(den, sink_mass, full)
            weights = pl.reg.div(alpha, den, active)
            for chunk in pl.hardware_loop(MERGE_STRIP_COLS // 64):
                acc = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
                for part in pl.unroll(split_parts):
                    index = pl.reg.broadcast(pl.cast(part, pl.UINT32), lanes=64, dtype=pl.UINT32)
                    weight = pl.reg.gather_lanes(weights, index)
                    numerator = pl.reg.load(o_flat, (slot + part) * MERGE_STRIP_COLS + chunk * 64, lanes=64)
                    contribution = pl.reg.mul(numerator, weight, full)
                    acc = pl.reg.add(acc, contribution, full)
                rounded = pl.reg.convert(acc, dtype=pl.BF16, rounding="R", saturate=False)
                _written = pl.reg.store(values, t * MERGE_STRIP_COLS + chunk * 64, rounded)
    return window


@pl.jit.inline(auto_scope=False)
def _inverse_rope_head(
    attended: pl.Tensor, cosine: pl.Tensor, sine: pl.Tensor, num_tokens: pl.Scalar[pl.INT32],
    payload: pl.Tensor, scales: pl.Tensor, head: pl.Scalar[pl.INDEX],
):
    values = pl.load(attended, [0, head * HEAD_DIM], [T_PAD, HEAD_DIM], valid_shape=[num_tokens, HEAD_DIM])
    padded = pl.fillpad(values, pad_value=pl.PadValue.zero)
    window = pl.tile.set_validshape(padded, T_PAD, HEAD_DIM)
    _inverse_rope_tail(HEAD_DIM, window, cosine, sine, num_tokens)
    group = head // O_QUANT_HEADS_PER_GROUP
    local_head = head % O_QUANT_HEADS_PER_GROUP
    _quantize_o_tile(HEAD_DIM, O_QUANT_SCALE_GROUPS, O_QUANT_SCALE_COLS, window, num_tokens, group,
                     local_head * HEAD_DIM, local_head * O_QUANT_SCALE_COLS, payload, scales)
    return payload, scales


@pl.jit.inline(auto_scope=False)
def _inverse_rope_strip(
    attended: pl.Tensor, cosine: pl.Tensor, sine: pl.Tensor, num_tokens: pl.Scalar[pl.INT32],
    payload: pl.Tensor, scales: pl.Tensor, worker: pl.Scalar[pl.INDEX],
):
    head = worker // MERGE_STRIPS_PER_HEAD
    strip = worker % MERGE_STRIPS_PER_HEAD
    col0 = strip * MERGE_STRIP_COLS
    values = pl.load(attended, [0, head * HEAD_DIM + col0], [T_PAD, MERGE_STRIP_COLS], valid_shape=[num_tokens, MERGE_STRIP_COLS])
    padded = pl.fillpad(values, pad_value=pl.PadValue.zero)
    window = pl.tile.set_validshape(padded, T_PAD, MERGE_STRIP_COLS)
    if strip == MERGE_STRIPS_PER_HEAD - 1:
        _inverse_rope_tail(MERGE_STRIP_COLS, window, cosine, sine, num_tokens)
    group = head // O_QUANT_HEADS_PER_GROUP
    local_head = head % O_QUANT_HEADS_PER_GROUP
    payload_col = local_head * HEAD_DIM + col0
    scale_col = local_head * O_QUANT_SCALE_COLS + strip * MERGE_STRIP_SCALE_BYTES
    _quantize_o_tile(MERGE_STRIP_COLS, MERGE_STRIP_SCALE_GROUPS, MERGE_STRIP_SCALE_BYTES,
                     window, num_tokens, group, payload_col, scale_col, payload, scales)
    return payload, scales


@pl.jit.inline(auto_scope=False)
def _inverse_rope_quant(
    attended: pl.Tensor, cosine: pl.Tensor, sine: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32], payload: pl.Tensor, scales: pl.Tensor,
):
    strips = LOCAL_H * MERGE_STRIPS_PER_HEAD
    workers = pl.min(strips, pl.system.available_aiv_count())
    for worker in pl.spmd(workers, name_hint="inverse_rope_quant", allow_early_resolve=True):
        for item in pl.range(worker, strips, pl.tile.get_block_num()):
            _inverse_rope_strip(attended, cosine, sine, num_tokens, payload, scales, item)


@pl.jit.inline(auto_scope=False)
def _merge_o_worker(
    split_partials: pl.Tensor, attn_sink: pl.Tensor, cosine: pl.Tensor, sine: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32], payload: pl.Tensor, scales: pl.Tensor,
    worker: pl.Scalar[pl.INDEX], split_parts: pl.constexpr,
):
    head = worker // MERGE_STRIPS_PER_HEAD
    strip = worker % MERGE_STRIPS_PER_HEAD
    col0 = strip * MERGE_STRIP_COLS
    group = head // O_QUANT_HEADS_PER_GROUP
    local_head = head % O_QUANT_HEADS_PER_GROUP
    if strip == MERGE_STRIPS_PER_HEAD - 1:
        cos_tile = pl.load(cosine, [0, 0], [T_PAD, O_QUANT_ROPE_PAIRS],
                           valid_shape=[num_tokens, O_QUANT_ROPE_PAIRS], target_memory=pl.Mem.Vec)
        sin_tile = pl.load(sine, [0, 0], [T_PAD, O_QUANT_ROPE_PAIRS],
                           valid_shape=[num_tokens, O_QUANT_ROPE_PAIRS], target_memory=pl.Mem.Vec)
        window = _merge_split_partials_strip(split_partials, attn_sink, head, col0, num_tokens, split_parts)
        _inverse_rope_tail_loaded(MERGE_STRIP_COLS, window, cos_tile, sin_tile, num_tokens)
    else:
        window = _merge_split_partials_strip(split_partials, attn_sink, head, col0, num_tokens, split_parts)
    payload_col = local_head * HEAD_DIM + col0
    scale_col = local_head * O_QUANT_SCALE_COLS + strip * MERGE_STRIP_SCALE_BYTES
    _quantize_o_tile(MERGE_STRIP_COLS, MERGE_STRIP_SCALE_GROUPS, MERGE_STRIP_SCALE_BYTES,
                     window, num_tokens, group, payload_col, scale_col, payload, scales)
    return payload, scales


@pl.jit.incore(level=pl.Level.AIC)
def _mk1_back_cube(
    wa: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ], sa: pl.Tensor,
    wb: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ], sb: pl.Tensor,
    payload: pl.Tensor, scales: pl.Tensor, quant: pl.Tensor, scales_b: pl.Tensor,
    partial: pl.Out[pl.Tensor],
):
    pl.func_attr({"split_aiv": True})
    peer = pl.system.import_peer_buffer(name="o_a_result", peer_func="_mk1_back_vec")
    pl.system.aic_initialize_pipe(peer, dir_mask=1, slot_size=O_A_SLOT, slot_num=O_A_SLOTS)
    block = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    # Both vector lanes publish their merge strips before O-A loads them.
    pl.system.wait_intra_block(O_MERGE_READY, pipe=pl.PipeType.MTE2)
    pl.system.wait_intra_block(O_MERGE_READY + 16, pipe=pl.PipeType.MTE2)
    pl.system.syncall(core_type=pl.KernelType.AIC)
    for tile in pl.range(block, O_A_OWNERS, workers):
        group = tile // (O_LORA // O_A_TILE)
        col = tile % (O_LORA // O_A_TILE) * O_A_TILE
        acc = mx_projection_tile(payload, scales, wa, sa, group * T_PAD, group, col,
                                 O_GROUP_IN, 512, O_A_TILE, banks=LOCAL_O_GROUPS, batched_nz=False, scale_slot=0)
        pl.system.tpush_to_aiv(acc, split=0)
    # Each O-B strip reads the full latent from all O-A producers.
    if block < O_A_OWNERS:
        pl.system.wait_intra_block(O_LATENT_READY, pipe=pl.PipeType.MTE2)
    pl.system.syncall(core_type=pl.KernelType.AIC)
    for tile in pl.range(block, D // O_OUT_TILE, workers):
        col = tile * O_OUT_TILE
        out_tile = mx_projection_tile(quant, scales_b, wb, sb, 0, 0, col, LOCAL_O_WIDTH, 256, O_OUT_TILE,
                                 banks=1, batched_nz=False, scale_slot=0)
        pl.store(out_tile, [0, col], partial)
    return partial


@pl.jit.incore(level=pl.Level.AIV)
def _mk1_back_vec(
    attended: pl.Tensor, split_partials: pl.Tensor, attn_sink: pl.Tensor,
    cosine: pl.Tensor, sine: pl.Tensor, num_tokens: pl.Scalar[pl.INT32],
    use_split: pl.Scalar[pl.INT32], split_parts: pl.constexpr,
    inv_rms: pl.Tensor, hc_partials: pl.Tensor, hc_scale: pl.Tensor, hc_base: pl.Tensor,
    pre_mix: pl.InOut[pl.Tensor], post_mix: pl.InOut[pl.Tensor], residual_mix: pl.InOut[pl.Tensor],
    payload: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor],
    quant: pl.Out[pl.Tensor], scales_b: pl.Out[pl.Tensor],
    fuse_hc: pl.constexpr,
):
    pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
    fifo = pl.system.reserve_buffer(name="o_a_result", size=O_A_FIFO_BYTES)
    pl.system.aiv_initialize_pipe(fifo, dir_mask=1, slot_size=O_A_SLOT, slot_num=O_A_SLOTS)
    block = pl.tile.get_block_idx()
    lane = pl.tile.get_subblock_idx()
    worker = 2 * block + lane
    if split_parts != 0:
        if use_split != 0:
            if worker < LOCAL_H * MERGE_STRIPS_PER_HEAD:
                _merge_o_worker(split_partials, attn_sink, cosine, sine, num_tokens, payload, scales, worker, split_parts)
        elif worker < LOCAL_H:
            _inverse_rope_head(attended, cosine, sine, num_tokens, payload, scales, worker)
    elif worker < LOCAL_H:
        _inverse_rope_head(attended, cosine, sine, num_tokens, payload, scales, worker)
    pl.system.barrier(pipe=pl.PipeType.MTE3)
    pl.system.fence()
    pl.system.set_intra_block(O_MERGE_READY, pipe=pl.PipeType.MTE3)
    if lane == 0 and block < O_A_OWNERS:
        for tile in pl.range(block, O_A_OWNERS, pl.tile.get_block_num()):
            acc = pl.system.tpop_from_aic(shape=[T_PAD, O_A_TILE], dtype=pl.FP32, split=0)
            latent = pl.cast(acc, pl.BF16, mode="rint")
            pl.system.tfree_to_aic(acc)
            data, scale = pl.quant_mx(latent, group_axis=1, quant_scale_alg="ocp")
            pl.store(data, [0, tile * O_A_TILE], quant)
            pl.store(pl.tile.reshape(scale, [1, O_A_TILE // 2]), [0, tile * O_A_TILE // 2], scales_b)
        pl.system.barrier(pipe=pl.PipeType.MTE3)
        pl.system.fence()
        pl.system.set_intra_block(O_LATENT_READY, pipe=pl.PipeType.MTE3)
    if fuse_hc:
        if lane == 1:
            tokens = pl.tensor.dim(pre_mix, 0)
            start = block * SINKHORN_T_TILE
            if start < tokens:
                rows = pl.min(SINKHORN_T_TILE, tokens - start)
                hc_sinkhorn_rows(inv_rms, hc_partials, hc_scale, hc_base, pre_mix, post_mix, residual_mix, start, rows)
    return pre_mix, post_mix, residual_mix, payload, scales, quant, scales_b


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _output_projection(
    attended: pl.Tensor, split_partials: pl.Tensor, attn_sink: pl.Tensor,
    wa: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ], sa: pl.Tensor,
    wb: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ], sb: pl.Tensor,
    cosine: pl.Tensor, sine: pl.Tensor, num_tokens: pl.Scalar[pl.INT32],
    use_split: pl.Scalar[pl.INT32], split_parts: pl.constexpr,
    inv_rms: pl.Tensor, hc_partials: pl.Tensor, hc_scale: pl.Tensor, hc_base: pl.Tensor,
    payload: pl.InOut[pl.Tensor], scales: pl.InOut[pl.Tensor],
    quant: pl.InOut[pl.Tensor], scales_b: pl.InOut[pl.Tensor],
    pre_mix: pl.InOut[pl.Tensor], post_mix: pl.InOut[pl.Tensor], residual_mix: pl.InOut[pl.Tensor],
    partial: pl.Out[pl.Tensor],
    fuse_hc: pl.constexpr,
):
    partial = _mk1_back_cube(wa, sa, wb, sb, payload, scales, quant, scales_b, partial)
    pre_mix, post_mix, residual_mix, payload, scales, quant, scales_b = _mk1_back_vec(
        attended, split_partials, attn_sink, cosine, sine, num_tokens,
        use_split, split_parts, inv_rms, hc_partials, hc_scale, hc_base,
        pre_mix, post_mix, residual_mix, payload, scales, quant, scales_b, fuse_hc,
    )
    return payload, scales, quant, scales_b, pre_mix, post_mix, residual_mix, partial


@pl.jit.inline(auto_scope=False)
def _fused_output_projection(
    attended: pl.Tensor, split_partials: pl.Tensor, attn_sink: pl.Tensor,
    wo_a: pl.Tensor, wo_a_scale: pl.Tensor, wo_b: pl.Tensor, wo_b_scale: pl.Tensor,
    cosine: pl.Tensor, sine: pl.Tensor, num_tokens: pl.Scalar[pl.INT32],
    use_split: pl.Scalar[pl.INT32], split_parts: pl.constexpr,
    inv_rms: pl.Tensor, hc_partials: pl.Tensor, hc_scale: pl.Tensor, hc_base: pl.Tensor,
    pre_mix: pl.Tensor, post_mix: pl.Tensor, residual_mix: pl.Tensor, scales_b: pl.Tensor,
    fuse_hc: pl.constexpr,
):
    payload = pl.create_tensor([LOCAL_O_GROUPS * T_PAD, O_GROUP_IN], dtype=pl.FP8E4M3FN)
    scales = pl.create_tensor([LOCAL_O_GROUPS, T_PAD * (O_GROUP_IN // 32)], dtype=pl.FP8E8M0)
    quant = pl.create_tensor([T_PAD, LOCAL_O_WIDTH], dtype=pl.FP8E4M3FN)
    partial = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
    wa: pl.Tensor[[LOCAL_O_GROUPS * O_GROUP_IN, O_LORA], pl.FP8E4M3FN, pl.NZ] = wo_a[:, :]
    wb: pl.Tensor[[LOCAL_O_WIDTH, D], pl.FP8E4M3FN, pl.NZ] = wo_b[:, :]
    if fuse_hc:
        tokens = pl.tensor.dim(pre_mix, 0)
        hc_inv_rms, hc_part, hc_sc, hc_b = inv_rms, hc_partials, hc_scale, hc_base
        out_pre, out_post = pre_mix, post_mix
        out_res = pl.reshape(residual_mix, [tokens, HC_MULT * HC_MULT])
    else:
        hc_inv_rms = pl.create_tensor([1, 1], dtype=pl.FP32)
        hc_part, hc_sc, hc_b = hc_inv_rms, hc_inv_rms, hc_inv_rms
        out_pre = pl.create_tensor([1, 1], dtype=pl.FP32)
        out_post = pl.create_tensor([1, 1], dtype=pl.FP32)
        out_res = pl.create_tensor([1, 1], dtype=pl.FP32)
    with pl.spmd(pl.system.available_cluster_count(), name_hint="output_projection", sync_start=True):
        _output_projection(
            attended, split_partials, attn_sink, wa, wo_a_scale, wb, wo_b_scale,
            cosine, sine, num_tokens, use_split, split_parts,
            hc_inv_rms, hc_part, hc_sc, hc_b, payload, scales, quant, scales_b,
            out_pre, out_post, out_res, partial, fuse_hc,
        )
    return partial


@pl.jit.incore(level=pl.Level.AIC)
def _draft_back_cube(
    wa: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ], sa: pl.Tensor,
    wb: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ], sb: pl.Tensor,
    payload: pl.Tensor, scales: pl.Tensor, quant: pl.Tensor, scales_b: pl.Tensor,
    partial: pl.Out[pl.Tensor],
):
    pl.func_attr({"split_aiv": True})
    peer = pl.system.import_peer_buffer(name="draft_o_a_result", peer_func="_draft_back_vec")
    pl.system.aic_initialize_pipe(peer, dir_mask=1, slot_size=O_A_SLOT, slot_num=O_A_SLOTS)
    block = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    # Both vector lanes publish their merge strips before O-A loads them.
    pl.system.wait_intra_block(O_MERGE_READY, pipe=pl.PipeType.MTE2)
    pl.system.wait_intra_block(O_MERGE_READY + 16, pipe=pl.PipeType.MTE2)
    pl.system.syncall(core_type=pl.KernelType.AIC)
    for tile in pl.range(block, O_A_OWNERS, workers):
        group = tile // (O_LORA // O_A_TILE)
        col = tile % (O_LORA // O_A_TILE) * O_A_TILE
        acc = mx_projection_tile(payload, scales, wa, sa, group * T_PAD, group, col,
                                 O_GROUP_IN, 512, O_A_TILE, banks=LOCAL_O_GROUPS, batched_nz=False, scale_slot=0)
        pl.system.tpush_to_aiv(acc, split=0)
    # Each O-B strip reads the full latent from all O-A producers.
    if block < O_A_OWNERS:
        pl.system.wait_intra_block(O_LATENT_READY, pipe=pl.PipeType.MTE2)
    pl.system.syncall(core_type=pl.KernelType.AIC)
    for tile in pl.range(block, D // O_OUT_TILE, workers):
        col = tile * O_OUT_TILE
        out_tile = mx_projection_tile(quant, scales_b, wb, sb, 0, 0, col, LOCAL_O_WIDTH, 256, O_OUT_TILE,
                                 banks=1, batched_nz=False, scale_slot=0)
        pl.store(out_tile, [0, col], partial)
    return partial


@pl.jit.incore(level=pl.Level.AIV)
def _draft_back_vec(
    attended: pl.Tensor, cosine: pl.Tensor, sine: pl.Tensor, num_tokens: pl.Scalar[pl.INT32],
    payload: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor],
    quant: pl.Out[pl.Tensor], scales_b: pl.Out[pl.Tensor],
):
    pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
    fifo = pl.system.reserve_buffer(name="draft_o_a_result", size=O_A_FIFO_BYTES)
    pl.system.aiv_initialize_pipe(fifo, dir_mask=1, slot_size=O_A_SLOT, slot_num=O_A_SLOTS)
    block = pl.tile.get_block_idx()
    lane = pl.tile.get_subblock_idx()
    worker = 2 * block + lane
    if worker < LOCAL_H * MERGE_STRIPS_PER_HEAD:
        _inverse_rope_strip(attended, cosine, sine, num_tokens, payload, scales, worker)
    pl.system.barrier(pipe=pl.PipeType.MTE3)
    pl.system.fence()
    pl.system.set_intra_block(O_MERGE_READY, pipe=pl.PipeType.MTE3)
    if lane == 0 and block < O_A_OWNERS:
        for tile in pl.range(block, O_A_OWNERS, pl.tile.get_block_num()):
            acc = pl.system.tpop_from_aic(shape=[T_PAD, O_A_TILE], dtype=pl.FP32, split=0)
            latent = pl.cast(acc, pl.BF16, mode="rint")
            pl.system.tfree_to_aic(acc)
            data, scale = pl.quant_mx(latent, group_axis=1, quant_scale_alg="ocp")
            pl.store(data, [0, tile * O_A_TILE], quant)
            pl.store(pl.tile.reshape(scale, [1, O_A_TILE // 2]), [0, tile * O_A_TILE // 2], scales_b)
        pl.system.barrier(pipe=pl.PipeType.MTE3)
        pl.system.fence()
        pl.system.set_intra_block(O_LATENT_READY, pipe=pl.PipeType.MTE3)
    return payload, scales, quant, scales_b


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _draft_back_group(
    attended: pl.Tensor, cosine: pl.Tensor, sine: pl.Tensor, num_tokens: pl.Scalar[pl.INT32],
    wa: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ], sa: pl.Tensor,
    wb: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ], sb: pl.Tensor,
    payload: pl.InOut[pl.Tensor], scales: pl.InOut[pl.Tensor],
    quant: pl.InOut[pl.Tensor], scales_b: pl.InOut[pl.Tensor], partial: pl.Out[pl.Tensor],
):
    partial = _draft_back_cube(wa, sa, wb, sb, payload, scales, quant, scales_b, partial)
    payload, scales, quant, scales_b = _draft_back_vec(attended, cosine, sine, num_tokens, payload, scales, quant, scales_b)
    return payload, scales, quant, scales_b, partial


@pl.jit.inline(auto_scope=False)
def draft_output_projection(
    attended: pl.Tensor, wo_a: pl.Tensor, wo_a_scale: pl.Tensor, wo_b: pl.Tensor, wo_b_scale: pl.Tensor,
    cosine: pl.Tensor, sine: pl.Tensor, num_tokens: pl.Scalar[pl.INT32],
    payload: pl.Tensor, scales: pl.Tensor, quant: pl.Tensor, scales_b: pl.Tensor, partial: pl.Tensor,
):
    wa: pl.Tensor[[LOCAL_O_GROUPS * O_GROUP_IN, O_LORA], pl.FP8E4M3FN, pl.NZ] = wo_a[:, :]
    wb: pl.Tensor[[LOCAL_O_WIDTH, D], pl.FP8E4M3FN, pl.NZ] = wo_b[:, :]
    with pl.spmd(pl.system.available_cluster_count(), name_hint="draft_output_projection", sync_start=True):
        _draft_back_group(
            attended, cosine, sine, num_tokens, wa, wo_a_scale, wb, wo_b_scale,
            payload, scales, quant, scales_b, partial,
        )
    return partial


@pl.jit.incore(level=pl.Level.AIC)
def _mk1_back_cube_wire(
    wa: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ], sa: pl.Tensor,
    wb: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ], sb: pl.Tensor,
    payload: pl.Tensor, scales: pl.Tensor, quant: pl.Tensor, scales_b: pl.Tensor,
    partial: pl.InOut[pld.DistributedTensor[[MESH_WINDOW_ROWS, D], pl.BF16]],
    wire_row: pl.Scalar[pl.INDEX],
    rows: pl.constexpr,
):
    pl.func_attr({"split_aiv": True})
    peer = pl.system.import_peer_buffer(name="o_a_result", peer_func="_mk1_back_vec")
    pl.system.aic_initialize_pipe(peer, dir_mask=1, slot_size=O_A_SLOT, slot_num=O_A_SLOTS)
    block = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    if LOCAL_O_GROUPS == 1 and O_A_OWNERS == 16 and O_GROUP_IN == 4096 and LOCAL_O_WIDTH == 1024 and D // O_OUT_TILE == 32:
        # Two-stage L1 weight preload for the fused output projection:
        # Stage 1 (overlapped with attention merge):
        #   - Clusters 0..15 preload O-A weights and scales (264 KiB) to avoid head-of-line stalls.
        #   - Clusters 16..31 preload O-B weights and scales (165 KiB).
        # Stage 2 (O-A matmul from L1 -> tpush_to_aiv):
        #   - Clusters 0..15 preload O-B weights and scales (165 KiB) while AIVs quantize O-A output.
        # Stage 3 (O-B matmul from L1 -> row-trimmed store directly into mesh_window).
        raw_sa = pl.tensor.view(sa, [sa.shape[0] * sa.shape[1]], layout=pl.ND)
        raw_sb = pl.tensor.view(sb, [sb.shape[0] * sb.shape[1]], layout=pl.ND)
        col_b = block * O_OUT_TILE
        col_panel_b = pl.tensor.view(raw_sb, [O_B_K_GROUPS * O_OUT_TILE], offsets=[col_b * O_B_K_GROUPS])
        scales_nn_b = pl.tensor.view(col_panel_b, [O_B_K_GROUPS, O_OUT_TILE], layout=pl.MX_B_NN)
        if block < O_A_OWNERS:
            col_a = block * O_A_TILE
            col_panel_a = pl.tensor.view(raw_sa, [O_A_K_GROUPS * O_A_TILE], offsets=[col_a * O_A_K_GROUPS])
            scales_nn_a = pl.tensor.view(col_panel_a, [O_A_K_GROUPS, O_A_TILE], layout=pl.MX_B_NN)
            for ki in pl.unroll(8):
                k = ki * 512
                _wa: pl.Tile[
                    [512, O_A_TILE], pl.FP8E4M3FN, pl.MemRef("oa_w", slots=8)[ki], pl.Mem.Mat,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512),
                ] = pl.load(wa, [k, col_a], [512, O_A_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                _sa: pl.Tile[
                    [16, O_A_TILE], pl.FP8E8M0, pl.MemRef("oa_s", slots=8)[ki], pl.Mem.Mat,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32),
                ] = pl.load(scales_nn_a, [ki * 16, 0], [16, O_A_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
        else:
            for ki in pl.unroll(4):
                k = ki * 256
                _wb: pl.Tile[
                    [256, O_OUT_TILE], pl.FP8E4M3FN, pl.MemRef("ob_w", slots=4)[ki], pl.Mem.Mat,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512),
                ] = pl.load(wb, [k, col_b], [256, O_OUT_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                _sb: pl.Tile[
                    [8, O_OUT_TILE], pl.FP8E8M0, pl.MemRef("ob_s", slots=4)[ki], pl.Mem.Mat,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32),
                ] = pl.load(scales_nn_b, [ki * 8, 0], [8, O_OUT_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)

        # Wait on PIPE_S so PIPE_MTE2 streams weights into L1 in parallel with Merge.
        pl.system.wait_intra_block(O_MERGE_READY, pipe=pl.PipeType.S)
        pl.system.wait_intra_block(O_MERGE_READY + 16, pipe=pl.PipeType.S)
        pl.system.syncall(core_type=pl.KernelType.AIC)

        if block < O_A_OWNERS:
            raw_a = pl.tensor.view(scales, [scales.shape[0] * scales.shape[1]], layout=pl.ND)
            scale_band_a = pl.tensor.view(raw_a, [16 * O_A_K_GROUPS], offsets=[0])
            scales_zz_a = pl.tensor.view(scale_band_a, [16, O_A_K_GROUPS], layout=pl.MX_A_ZZ)
            wa0: pl.Tile[[512, O_A_TILE], pl.FP8E4M3FN, pl.MemRef("oa_w", slots=8)[0], pl.Mem.Mat,
                         pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512)] = pl.tile.create([512, O_A_TILE], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
            sa0: pl.Tile[[16, O_A_TILE], pl.FP8E8M0, pl.MemRef("oa_s", slots=8)[0], pl.Mem.Mat,
                         pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([16, O_A_TILE], pl.FP8E8M0, target_memory=pl.Mem.Mat)
            wa1: pl.Tile[[512, O_A_TILE], pl.FP8E4M3FN, pl.MemRef("oa_w", slots=8)[1], pl.Mem.Mat,
                         pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512)] = pl.tile.create([512, O_A_TILE], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
            sa1: pl.Tile[[16, O_A_TILE], pl.FP8E8M0, pl.MemRef("oa_s", slots=8)[1], pl.Mem.Mat,
                         pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([16, O_A_TILE], pl.FP8E8M0, target_memory=pl.Mem.Mat)
            wa2: pl.Tile[[512, O_A_TILE], pl.FP8E4M3FN, pl.MemRef("oa_w", slots=8)[2], pl.Mem.Mat,
                         pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512)] = pl.tile.create([512, O_A_TILE], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
            sa2: pl.Tile[[16, O_A_TILE], pl.FP8E8M0, pl.MemRef("oa_s", slots=8)[2], pl.Mem.Mat,
                         pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([16, O_A_TILE], pl.FP8E8M0, target_memory=pl.Mem.Mat)
            wa3: pl.Tile[[512, O_A_TILE], pl.FP8E4M3FN, pl.MemRef("oa_w", slots=8)[3], pl.Mem.Mat,
                         pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512)] = pl.tile.create([512, O_A_TILE], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
            sa3: pl.Tile[[16, O_A_TILE], pl.FP8E8M0, pl.MemRef("oa_s", slots=8)[3], pl.Mem.Mat,
                         pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([16, O_A_TILE], pl.FP8E8M0, target_memory=pl.Mem.Mat)
            wa4: pl.Tile[[512, O_A_TILE], pl.FP8E4M3FN, pl.MemRef("oa_w", slots=8)[4], pl.Mem.Mat,
                         pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512)] = pl.tile.create([512, O_A_TILE], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
            sa4: pl.Tile[[16, O_A_TILE], pl.FP8E8M0, pl.MemRef("oa_s", slots=8)[4], pl.Mem.Mat,
                         pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([16, O_A_TILE], pl.FP8E8M0, target_memory=pl.Mem.Mat)
            wa5: pl.Tile[[512, O_A_TILE], pl.FP8E4M3FN, pl.MemRef("oa_w", slots=8)[5], pl.Mem.Mat,
                         pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512)] = pl.tile.create([512, O_A_TILE], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
            sa5: pl.Tile[[16, O_A_TILE], pl.FP8E8M0, pl.MemRef("oa_s", slots=8)[5], pl.Mem.Mat,
                         pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([16, O_A_TILE], pl.FP8E8M0, target_memory=pl.Mem.Mat)
            wa6: pl.Tile[[512, O_A_TILE], pl.FP8E4M3FN, pl.MemRef("oa_w", slots=8)[6], pl.Mem.Mat,
                         pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512)] = pl.tile.create([512, O_A_TILE], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
            sa6: pl.Tile[[16, O_A_TILE], pl.FP8E8M0, pl.MemRef("oa_s", slots=8)[6], pl.Mem.Mat,
                         pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([16, O_A_TILE], pl.FP8E8M0, target_memory=pl.Mem.Mat)
            wa7: pl.Tile[[512, O_A_TILE], pl.FP8E4M3FN, pl.MemRef("oa_w", slots=8)[7], pl.Mem.Mat,
                         pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512)] = pl.tile.create([512, O_A_TILE], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
            sa7: pl.Tile[[16, O_A_TILE], pl.FP8E8M0, pl.MemRef("oa_s", slots=8)[7], pl.Mem.Mat,
                         pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([16, O_A_TILE], pl.FP8E8M0, target_memory=pl.Mem.Mat)

            xa0 = pl.load(payload, [0, 0], [16, 512], target_memory=pl.Mem.Mat)
            sxa0 = pl.load(scales_zz_a, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            xa1 = pl.load(payload, [0, 512], [16, 512], target_memory=pl.Mem.Mat)
            sxa1 = pl.load(scales_zz_a, [0, 16], [16, 16], target_memory=pl.Mem.Mat)
            acc = pl.matmul_mx(xa0, sxa0, wa0, sa0)
            xa2 = pl.load(payload, [0, 1024], [16, 512], target_memory=pl.Mem.Mat)
            sxa2 = pl.load(scales_zz_a, [0, 32], [16, 16], target_memory=pl.Mem.Mat)
            acc = pl.matmul_mx_acc(acc, xa1, sxa1, wa1, sa1)
            xa3 = pl.load(payload, [0, 1536], [16, 512], target_memory=pl.Mem.Mat)
            sxa3 = pl.load(scales_zz_a, [0, 48], [16, 16], target_memory=pl.Mem.Mat)
            acc = pl.matmul_mx_acc(acc, xa2, sxa2, wa2, sa2)
            xa4 = pl.load(payload, [0, 2048], [16, 512], target_memory=pl.Mem.Mat)
            sxa4 = pl.load(scales_zz_a, [0, 64], [16, 16], target_memory=pl.Mem.Mat)
            acc = pl.matmul_mx_acc(acc, xa3, sxa3, wa3, sa3)
            xa5 = pl.load(payload, [0, 2560], [16, 512], target_memory=pl.Mem.Mat)
            sxa5 = pl.load(scales_zz_a, [0, 80], [16, 16], target_memory=pl.Mem.Mat)
            acc = pl.matmul_mx_acc(acc, xa4, sxa4, wa4, sa4)
            xa6 = pl.load(payload, [0, 3072], [16, 512], target_memory=pl.Mem.Mat)
            sxa6 = pl.load(scales_zz_a, [0, 96], [16, 16], target_memory=pl.Mem.Mat)
            acc = pl.matmul_mx_acc(acc, xa5, sxa5, wa5, sa5)
            xa7 = pl.load(payload, [0, 3584], [16, 512], target_memory=pl.Mem.Mat)
            sxa7 = pl.load(scales_zz_a, [0, 112], [16, 16], target_memory=pl.Mem.Mat)
            acc = pl.matmul_mx_acc(acc, xa6, sxa6, wa6, sa6)
            acc = pl.matmul_mx_acc(acc, xa7, sxa7, wa7, sa7)
            pl.system.tpush_to_aiv(acc, split=0)

            # Stage 2: preload O-B (165 KiB) into L1 while paired AIV0 quantizes O-A!
            for ki in pl.unroll(4):
                k = ki * 256
                _wb0: pl.Tile[
                    [256, O_OUT_TILE], pl.FP8E4M3FN, pl.MemRef("ob_w", slots=4)[ki], pl.Mem.Mat,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512),
                ] = pl.load(wb, [k, col_b], [256, O_OUT_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                _sb0: pl.Tile[
                    [8, O_OUT_TILE], pl.FP8E8M0, pl.MemRef("ob_s", slots=4)[ki], pl.Mem.Mat,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32),
                ] = pl.load(scales_nn_b, [ki * 8, 0], [8, O_OUT_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
            pl.system.wait_intra_block(O_LATENT_READY, pipe=pl.PipeType.S)

        pl.system.syncall(core_type=pl.KernelType.AIC)

        # Stage 3: O-B compute purely from L1 (ALL 32 AICs have ob_w[0..3] & ob_s[0..3] resident!).
        raw_ab = pl.tensor.view(scales_b, [scales_b.shape[0] * scales_b.shape[1]], layout=pl.ND)
        scale_band_b = pl.tensor.view(raw_ab, [16 * O_B_K_GROUPS], offsets=[0])
        scales_zz_b = pl.tensor.view(scale_band_b, [16, O_B_K_GROUPS], layout=pl.MX_A_ZZ)
        wb0: pl.Tile[[256, O_OUT_TILE], pl.FP8E4M3FN, pl.MemRef("ob_w", slots=4)[0], pl.Mem.Mat,
                     pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512)] = pl.tile.create([256, O_OUT_TILE], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
        sb0: pl.Tile[[8, O_OUT_TILE], pl.FP8E8M0, pl.MemRef("ob_s", slots=4)[0], pl.Mem.Mat,
                     pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([8, O_OUT_TILE], pl.FP8E8M0, target_memory=pl.Mem.Mat)
        wb1: pl.Tile[[256, O_OUT_TILE], pl.FP8E4M3FN, pl.MemRef("ob_w", slots=4)[1], pl.Mem.Mat,
                     pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512)] = pl.tile.create([256, O_OUT_TILE], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
        sb1: pl.Tile[[8, O_OUT_TILE], pl.FP8E8M0, pl.MemRef("ob_s", slots=4)[1], pl.Mem.Mat,
                     pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([8, O_OUT_TILE], pl.FP8E8M0, target_memory=pl.Mem.Mat)
        wb2: pl.Tile[[256, O_OUT_TILE], pl.FP8E4M3FN, pl.MemRef("ob_w", slots=4)[2], pl.Mem.Mat,
                     pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512)] = pl.tile.create([256, O_OUT_TILE], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
        sb2: pl.Tile[[8, O_OUT_TILE], pl.FP8E8M0, pl.MemRef("ob_s", slots=4)[2], pl.Mem.Mat,
                     pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([8, O_OUT_TILE], pl.FP8E8M0, target_memory=pl.Mem.Mat)
        wb3: pl.Tile[[256, O_OUT_TILE], pl.FP8E4M3FN, pl.MemRef("ob_w", slots=4)[3], pl.Mem.Mat,
                     pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512)] = pl.tile.create([256, O_OUT_TILE], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
        sb3: pl.Tile[[8, O_OUT_TILE], pl.FP8E8M0, pl.MemRef("ob_s", slots=4)[3], pl.Mem.Mat,
                     pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([8, O_OUT_TILE], pl.FP8E8M0, target_memory=pl.Mem.Mat)

        xb0 = pl.load(quant, [0, 0], [16, 256], target_memory=pl.Mem.Mat)
        sxb0 = pl.load(scales_zz_b, [0, 0], [16, 8], target_memory=pl.Mem.Mat)
        xb1 = pl.load(quant, [0, 256], [16, 256], target_memory=pl.Mem.Mat)
        sxb1 = pl.load(scales_zz_b, [0, 8], [16, 8], target_memory=pl.Mem.Mat)
        out_acc = pl.matmul_mx(xb0, sxb0, wb0, sb0)
        xb2 = pl.load(quant, [0, 512], [16, 256], target_memory=pl.Mem.Mat)
        sxb2 = pl.load(scales_zz_b, [0, 16], [16, 8], target_memory=pl.Mem.Mat)
        out_acc = pl.matmul_mx_acc(out_acc, xb1, sxb1, wb1, sb1)
        xb3 = pl.load(quant, [0, 768], [16, 256], target_memory=pl.Mem.Mat)
        sxb3 = pl.load(scales_zz_b, [0, 24], [16, 8], target_memory=pl.Mem.Mat)
        out_acc = pl.matmul_mx_acc(out_acc, xb2, sxb2, wb2, sb2)
        out_acc = pl.matmul_mx_acc(out_acc, xb3, sxb3, wb3, sb3)
        active_out = pl.set_validshape(out_acc, rows, O_OUT_TILE)
        pl.store(active_out, [wire_row, col_b], partial)
    else:
        pl.system.wait_intra_block(O_MERGE_READY, pipe=pl.PipeType.MTE2)
        pl.system.wait_intra_block(O_MERGE_READY + 16, pipe=pl.PipeType.MTE2)
        pl.system.syncall(core_type=pl.KernelType.AIC)
        for tile in pl.range(block, O_A_OWNERS, workers):
            group = tile // (O_LORA // O_A_TILE)
            col = tile % (O_LORA // O_A_TILE) * O_A_TILE
            acc = mx_projection_tile(payload, scales, wa, sa, group * T_PAD, group, col,
                                     O_GROUP_IN, 512, O_A_TILE, banks=LOCAL_O_GROUPS, batched_nz=False, scale_slot=0)
            pl.system.tpush_to_aiv(acc, split=0)
        if block < O_A_OWNERS:
            pl.system.wait_intra_block(O_LATENT_READY, pipe=pl.PipeType.MTE2)
        pl.system.syncall(core_type=pl.KernelType.AIC)
        for tile in pl.range(block, D // O_OUT_TILE, workers):
            col = tile * O_OUT_TILE
            out_tile = mx_projection_tile(quant, scales_b, wb, sb, 0, 0, col, LOCAL_O_WIDTH, 256, O_OUT_TILE,
                                     banks=1, batched_nz=False, scale_slot=0)
            pl.store(out_tile, [wire_row, col], partial)
    return partial


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _output_projection_wire(
    attended: pl.Tensor, split_partials: pl.Tensor, attn_sink: pl.Tensor,
    wa: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ], sa: pl.Tensor,
    wb: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ], sb: pl.Tensor,
    cosine: pl.Tensor, sine: pl.Tensor, num_tokens: pl.Scalar[pl.INT32],
    use_split: pl.Scalar[pl.INT32], split_parts: pl.constexpr,
    inv_rms: pl.Tensor, hc_partials: pl.Tensor, hc_scale: pl.Tensor, hc_base: pl.Tensor,
    pre_mix: pl.InOut[pl.Tensor], post_mix: pl.InOut[pl.Tensor], residual_mix: pl.InOut[pl.Tensor],
    payload: pl.InOut[pl.Tensor], scales: pl.InOut[pl.Tensor],
    quant: pl.InOut[pl.Tensor], scales_b: pl.InOut[pl.Tensor],
    partial: pl.InOut[pld.DistributedTensor[[MESH_WINDOW_ROWS, D], pl.BF16]],
    wire_row: pl.Scalar[pl.INDEX], fuse_hc: pl.constexpr, rows: pl.constexpr,
):
    partial = _mk1_back_cube_wire(wa, sa, wb, sb, payload, scales, quant, scales_b, partial, wire_row, rows)
    pre_mix, post_mix, residual_mix, payload, scales, quant, scales_b = _mk1_back_vec(
        attended, split_partials, attn_sink, cosine, sine, num_tokens,
        use_split, split_parts, inv_rms, hc_partials, hc_scale, hc_base,
        pre_mix, post_mix, residual_mix, payload, scales, quant, scales_b, fuse_hc,
    )
    return pre_mix, post_mix, residual_mix, payload, scales, quant, scales_b, partial


@pl.jit.inline(auto_scope=False)
def _fused_output_projection_wire(
    attended: pl.Tensor, split_partials: pl.Tensor, attn_sink: pl.Tensor,
    wo_a: pl.Tensor, wo_a_scale: pl.Tensor, wo_b: pl.Tensor, wo_b_scale: pl.Tensor,
    cosine: pl.Tensor, sine: pl.Tensor, num_tokens: pl.Scalar[pl.INT32],
    use_split: pl.Scalar[pl.INT32], split_parts: pl.constexpr,
    inv_rms: pl.Tensor, hc_partials: pl.Tensor, hc_scale: pl.Tensor, hc_base: pl.Tensor,
    pre_mix: pl.Tensor, post_mix: pl.Tensor, residual_mix: pl.Tensor, scales_b: pl.Tensor,
    fuse_hc: pl.constexpr, partial: pld.DistributedTensor, wire_row: pl.Scalar[pl.INDEX], rows: pl.constexpr,
):
    payload = pl.create_tensor([LOCAL_O_GROUPS * T_PAD, O_GROUP_IN], dtype=pl.FP8E4M3FN)
    scales = pl.create_tensor([LOCAL_O_GROUPS, T_PAD * (O_GROUP_IN // 32)], dtype=pl.FP8E8M0)
    quant = pl.create_tensor([T_PAD, LOCAL_O_WIDTH], dtype=pl.FP8E4M3FN)
    wa: pl.Tensor[[LOCAL_O_GROUPS * O_GROUP_IN, O_LORA], pl.FP8E4M3FN, pl.NZ] = wo_a[:, :]
    wb: pl.Tensor[[LOCAL_O_WIDTH, D], pl.FP8E4M3FN, pl.NZ] = wo_b[:, :]
    if fuse_hc:
        tokens = pl.tensor.dim(pre_mix, 0)
        hc_inv_rms, hc_part, hc_sc, hc_b = inv_rms, hc_partials, hc_scale, hc_base
        out_pre, out_post = pre_mix, post_mix
        out_res = pl.reshape(residual_mix, [tokens, HC_MULT * HC_MULT])
    else:
        hc_inv_rms = pl.create_tensor([1, 1], dtype=pl.FP32)
        hc_part, hc_sc, hc_b = hc_inv_rms, hc_inv_rms, hc_inv_rms
        out_pre = pl.create_tensor([1, 1], dtype=pl.FP32)
        out_post = pl.create_tensor([1, 1], dtype=pl.FP32)
        out_res = pl.create_tensor([1, 1], dtype=pl.FP32)
    with pl.spmd(pl.system.available_cluster_count(), name_hint="output_projection", sync_start=True) as wire_done:
        _output_projection_wire(
            attended, split_partials, attn_sink, wa, wo_a_scale, wb, wo_b_scale,
            cosine, sine, num_tokens, use_split, split_parts,
            hc_inv_rms, hc_part, hc_sc, hc_b, out_pre, out_post, out_res,
            payload, scales, quant, scales_b, partial, wire_row, fuse_hc, rows,
        )
    return wire_done


@pl.jit.inline(auto_scope=False)
def o_proj_hc_post(
    attended: pl.Tensor, wo_a: pl.Tensor, wo_a_scale: pl.Tensor, wo_b: pl.Tensor, wo_b_scale: pl.Tensor,
    cosine: pl.Tensor, sine: pl.Tensor, residual: pl.Tensor, post_mix: pl.Tensor, residual_mix: pl.Tensor,
    output: pl.Tensor, num_tokens: pl.Scalar[pl.INT32],
    mesh_window: pld.DistributedTensor, mesh_signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32], rows: pl.constexpr,
    pre_mix: pl.Tensor, collapsed: pl.Tensor, sq_partials: pl.Tensor, active_only: pl.constexpr,
):
    payload = pl.create_tensor([LOCAL_O_GROUPS * T_PAD, O_GROUP_IN], dtype=pl.FP8E4M3FN)
    scales = pl.create_tensor([LOCAL_O_GROUPS, T_PAD * (O_GROUP_IN // 32)], dtype=pl.FP8E8M0)
    _inverse_rope_quant(attended, cosine, sine, num_tokens, payload, scales)
    scales_b = pl.create_tensor([1, T_PAD * (LOCAL_O_WIDTH // 32)], dtype=pl.FP8E8M0)
    _project_hc_post(
        payload, scales, wo_a, wo_a_scale, wo_b, wo_b_scale, residual, post_mix, residual_mix, output,
        mesh_window, mesh_signal, rank, epoch, rows, pre_mix, collapsed, sq_partials, active_only, scales_b,
    )
    return output, scales_b


@pl.jit.extern(
    core_type="mixed",
    aic_source=Path(__file__).parent / "kernels" / "mk1_attend_back_wire.cpp",
    aiv_source=Path(__file__).parent / "kernels" / "mk1_attend_back_wire.cpp",
    include_dirs=(pto_isa_include_dir(), str(Path(__file__).parent / "kernels")),
    dual_aiv_dispatch=True,
)
def _mk1_attend_back_wire_ext(
    query: pl.Tensor,
    sink: pl.Tensor,
    window: pl.Tensor,
    compressed: pl.Tensor,
    window_indices: pl.Tensor,
    compressed_indices: pl.Tensor,
    wa: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ],
    sa: pl.Tensor,
    wb: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ],
    sb: pl.Tensor,
    cosine: pl.Tensor,
    sine: pl.Tensor,
    partials: pl.InOut[pl.Tensor],
    mesh_window: pl.InOut[pld.DistributedTensor[[MESH_WINDOW_ROWS, D], pl.BF16]],
    payload: pl.Out[pl.Tensor],
    scales: pl.Out[pl.Tensor],
    quant: pl.Out[pl.Tensor],
    scales_b: pl.Out[pl.Tensor],
    num_tokens: pl.Scalar[pl.INT32],
    heads: pl.Scalar[pl.INT32],
    window_keys: pl.Scalar[pl.INT32],
    compressed_keys: pl.Scalar[pl.INT32],
    balanced: pl.Scalar[pl.INT32],
    wire_row: pl.Scalar[pl.INDEX],
    active_rows: pl.Scalar[pl.INT32],
):
    ...


@pl.jit.extern(
    core_type="mixed",
    aic_source=Path(__file__).parent / "kernels" / "mk1_attend_back_wire_strided.cpp",
    aiv_source=Path(__file__).parent / "kernels" / "mk1_attend_back_wire_strided.cpp",
    include_dirs=(pto_isa_include_dir(), str(Path(__file__).parent / "kernels")),
    dual_aiv_dispatch=True,
)
def _mk1_attend_back_wire_strided_ext(
    query: pl.Tensor,
    sink: pl.Tensor,
    window: pl.Tensor,
    compressed: pl.Tensor,
    window_indices: pl.Tensor,
    compressed_indices: pl.Tensor,
    wa: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ],
    sa: pl.Tensor,
    wb: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ],
    sb: pl.Tensor,
    cosine: pl.Tensor,
    sine: pl.Tensor,
    partials: pl.InOut[pl.Tensor],
    mesh_window: pl.InOut[pld.DistributedTensor[[MESH_WINDOW_ROWS, D], pl.BF16]],
    payload: pl.Out[pl.Tensor],
    scales: pl.Out[pl.Tensor],
    quant: pl.Out[pl.Tensor],
    scales_b: pl.Out[pl.Tensor],
    num_tokens: pl.Scalar[pl.INT32],
    heads: pl.Scalar[pl.INT32],
    window_keys: pl.Scalar[pl.INT32],
    compressed_keys: pl.Scalar[pl.INT32],
    balanced: pl.Scalar[pl.INT32],
    wire_row: pl.Scalar[pl.INDEX],
    active_rows: pl.Scalar[pl.INT32],
):
    ...


@pl.jit.inline(auto_scope=False)
def attend_o_proj_hc_post_fused(
    query: pl.Tensor, window_indices: pl.Tensor, window_cache: pl.Tensor,
    compressed_indices: pl.Tensor, compressed_cache: pl.Tensor, attn_sink: pl.Tensor,
    wo_a: pl.Tensor, wo_a_scale: pl.Tensor, wo_b: pl.Tensor, wo_b_scale: pl.Tensor,
    rope_cos: pl.Tensor, rope_sin: pl.Tensor,
    residual: pl.Tensor, post_mix: pl.Tensor, residual_mix: pl.Tensor,
    output: pl.Tensor, num_tokens: pl.Scalar[pl.INT32],
    mesh_window: pld.DistributedTensor, mesh_signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32], rows: pl.constexpr,
    pre_mix: pl.Tensor, collapsed: pl.Tensor, sq_partials: pl.Tensor, active_only: pl.constexpr,
    inv_rms: pl.Tensor, hc_partials: pl.Tensor, hc_scale: pl.Tensor, hc_base: pl.Tensor,
    tokens: pl.Scalar[pl.INDEX],
    compressed_keys: pl.constexpr = INDEX_TOPK,
):
    clusters = pl.system.available_cluster_count()
    fused_attend_supported = (
        PULL_ATTENTION_MESH
        and LOCAL_O_GROUPS == 1
        and O_A_OWNERS == 16
        and O_GROUP_IN == 4096
        and LOCAL_O_WIDTH == 1024
        and compressed_keys == 512
    )
    if fused_attend_supported:
        if (
            clusters >= D // O_OUT_TILE
            and pl.system.available_aiv_count() >= 2 * clusters
            and num_tokens > 0
            and num_tokens * 5 <= pl.min(clusters, 30)
        ):
            hc_sinkhorn(inv_rms, hc_partials, hc_scale, hc_base, pre_mix, post_mix, residual_mix)
            partials = pl.create_tensor([30, SPARSE_COMPACT_PARTIAL_STRIDE], dtype=pl.FP32)
            payload = pl.create_tensor([T_PAD, O_GROUP_IN], dtype=pl.FP8E4M3FN)
            scales = pl.create_tensor([1, T_PAD * (O_GROUP_IN // 32)], dtype=pl.FP8E8M0)
            quant = pl.create_tensor([T_PAD, LOCAL_O_WIDTH], dtype=pl.FP8E4M3FN)
            scales_b = pl.create_tensor([1, T_PAD * (LOCAL_O_WIDTH // 32)], dtype=pl.FP8E8M0)
            wa: pl.Tensor[[LOCAL_O_GROUPS * O_GROUP_IN, O_LORA], pl.FP8E4M3FN, pl.NZ] = wo_a[:, :]
            wb: pl.Tensor[[LOCAL_O_WIDTH, D], pl.FP8E4M3FN, pl.NZ] = wo_b[:, :]
            wire_row = mesh_wire_row(rank, epoch)
            active_rows = pl.min(num_tokens, pl.cast(rows, pl.INT32))
            wire_done = pl.system.task_invalid()
            if clusters == D // O_OUT_TILE:
                with pl.spmd(D // O_OUT_TILE, name_hint="mk1_attend_back_wire", sync_start=True,
                             allow_early_resolve=True) as wire_done:
                    _mk1_attend_back_wire_ext(
                        query, attn_sink, window_cache, compressed_cache,
                        window_indices, compressed_indices,
                        wa, wo_a_scale, wb, wo_b_scale, rope_cos, rope_sin,
                        partials, mesh_window, payload, scales, quant, scales_b,
                        num_tokens, pl.cast(LOCAL_H, pl.INT32),
                        pl.cast(WINDOW_KEYS, pl.INT32), pl.cast(compressed_keys, pl.INT32),
                        pl.cast(4, pl.INT32), wire_row, active_rows,
                    )
            else:
                with pl.spmd(clusters, name_hint="mk1_attend_back_wire_strided", sync_start=True,
                             allow_early_resolve=True) as wire_done:
                    _mk1_attend_back_wire_strided_ext(
                        query, attn_sink, window_cache, compressed_cache,
                        window_indices, compressed_indices,
                        wa, wo_a_scale, wb, wo_b_scale, rope_cos, rope_sin,
                        partials, mesh_window, payload, scales, quant, scales_b,
                        num_tokens, pl.cast(LOCAL_H, pl.INT32),
                        pl.cast(WINDOW_KEYS, pl.INT32), pl.cast(compressed_keys, pl.INT32),
                        pl.cast(4, pl.INT32), wire_row, active_rows,
                    )
            mesh_pull_hc_post_collapse(
                wire_done, residual, post_mix, residual_mix, output,
                mesh_window, mesh_signal, rank, epoch, rows, pre_mix, collapsed, sq_partials,
                active_only, collapse=active_only,
                draft_hidden=collapsed, draft_column=0, draft_rows=0, emit_draft=False,
            )
        else:
            attn_out = pl.create_tensor([tokens, LOCAL_H * HEAD_DIM], dtype=pl.BF16)
            use_split, split_partials = gather_sparse_attention_partials(
                query, window_indices, window_cache, compressed_indices, compressed_cache,
                attn_sink, attn_out, num_tokens, compressed_keys=compressed_keys,
            )
            o_proj_hc_post_partials(
                attn_out, wo_a, wo_a_scale, wo_b, wo_b_scale, rope_cos, rope_sin,
                residual, post_mix, residual_mix, output, num_tokens,
                mesh_window, mesh_signal, rank, epoch, rows,
                pre_mix, collapsed, sq_partials, active_only=active_only,
                split_partials=split_partials, attn_sink=attn_sink, use_split=use_split, split_parts=5,
                inv_rms=inv_rms, hc_partials=hc_partials, hc_scale=hc_scale, hc_base=hc_base, fuse_hc=True,
            )
    else:
        attn_out = pl.create_tensor([tokens, LOCAL_H * HEAD_DIM], dtype=pl.BF16)
        use_split, split_partials = gather_sparse_attention_partials(
            query, window_indices, window_cache, compressed_indices, compressed_cache,
            attn_sink, attn_out, num_tokens, compressed_keys=compressed_keys,
        )
        o_proj_hc_post_partials(
            attn_out, wo_a, wo_a_scale, wo_b, wo_b_scale, rope_cos, rope_sin,
            residual, post_mix, residual_mix, output, num_tokens,
            mesh_window, mesh_signal, rank, epoch, rows,
            pre_mix, collapsed, sq_partials, active_only=active_only,
            split_partials=split_partials, attn_sink=attn_sink, use_split=use_split, split_parts=5,
            inv_rms=inv_rms, hc_partials=hc_partials, hc_scale=hc_scale, hc_base=hc_base, fuse_hc=True,
        )


@pl.jit.inline(auto_scope=False)
def o_proj_hc_post_partials(
    attended: pl.Tensor, wo_a: pl.Tensor, wo_a_scale: pl.Tensor, wo_b: pl.Tensor, wo_b_scale: pl.Tensor,
    cosine: pl.Tensor, sine: pl.Tensor, residual: pl.Tensor, post_mix: pl.Tensor, residual_mix: pl.Tensor,
    output: pl.Tensor, num_tokens: pl.Scalar[pl.INT32],
    mesh_window: pld.DistributedTensor, mesh_signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32], rows: pl.constexpr,
    pre_mix: pl.Tensor, collapsed: pl.Tensor, sq_partials: pl.Tensor, active_only: pl.constexpr,
    split_partials: pl.Tensor, attn_sink: pl.Tensor, use_split: pl.Scalar[pl.INT32], split_parts: pl.constexpr,
    inv_rms: pl.Tensor, hc_partials: pl.Tensor, hc_scale: pl.Tensor, hc_base: pl.Tensor,
    fuse_hc: pl.constexpr,
):
    scales_b = pl.create_tensor([1, T_PAD * (LOCAL_O_WIDTH // 32)], dtype=pl.FP8E8M0)
    if (
        pl.system.available_cluster_count() >= D // O_OUT_TILE
        and pl.system.available_aiv_count() >= 2 * pl.system.available_cluster_count()
    ):
        if PULL_ATTENTION_MESH:
            wire_row = mesh_wire_row(rank, epoch)
            wire_done = _fused_output_projection_wire(
                attended, split_partials, attn_sink, wo_a, wo_a_scale, wo_b, wo_b_scale,
                cosine, sine, num_tokens, use_split, split_parts,
                inv_rms, hc_partials, hc_scale, hc_base, pre_mix, post_mix, residual_mix, scales_b, fuse_hc,
                mesh_window, wire_row, rows,
            )
            mesh_pull_hc_post_collapse(
                wire_done, residual, post_mix, residual_mix, output,
                mesh_window, mesh_signal, rank, epoch, rows, pre_mix, collapsed, sq_partials,
                active_only, collapse=active_only,
                draft_hidden=collapsed, draft_column=0, draft_rows=0, emit_draft=False,
            )
        else:
            partial = _fused_output_projection(
                attended, split_partials, attn_sink, wo_a, wo_a_scale, wo_b, wo_b_scale,
                cosine, sine, num_tokens, use_split, split_parts,
                inv_rms, hc_partials, hc_scale, hc_base, pre_mix, post_mix, residual_mix, scales_b, fuse_hc,
            )
            all_reduce_mesh_hc_post_collapse(
                partial, residual, post_mix, residual_mix, output,
                mesh_window, mesh_signal, rank, epoch, rows, pre_mix, collapsed, sq_partials,
                active_only, collapse=active_only,
                draft_hidden=collapsed, draft_column=0, draft_rows=0, emit_draft=False,
            )
    else:
        if fuse_hc:
            hc_sinkhorn(inv_rms, hc_partials, hc_scale, hc_base, pre_mix, post_mix, residual_mix)
        payload = pl.create_tensor([LOCAL_O_GROUPS * T_PAD, O_GROUP_IN], dtype=pl.FP8E4M3FN)
        scales = pl.create_tensor([LOCAL_O_GROUPS, T_PAD * (O_GROUP_IN // 32)], dtype=pl.FP8E8M0)
        if use_split != 0:
            strips = LOCAL_H * MERGE_STRIPS_PER_HEAD
            workers = pl.min(strips, pl.system.available_aiv_count())
            for worker in pl.spmd(workers, name_hint="merge_inv_rope_quant", allow_early_resolve=True):
                for item in pl.range(worker, strips, pl.tile.get_block_num()):
                    _merge_o_worker(split_partials, attn_sink, cosine, sine, num_tokens,
                                    payload, scales, item, split_parts)
        else:
            _inverse_rope_quant(attended, cosine, sine, num_tokens, payload, scales)
        _project_hc_post(
            payload, scales, wo_a, wo_a_scale, wo_b, wo_b_scale, residual, post_mix, residual_mix, output,
            mesh_window, mesh_signal, rank, epoch, rows, pre_mix, collapsed, sq_partials, active_only, scales_b,
        )
    return output, scales_b


@pl.jit.inline(auto_scope=False)
def stock_output_projection(
    payload: pl.Tensor, scales: pl.Tensor, wo_a: pl.Tensor, wo_a_scale: pl.Tensor,
    wo_b: pl.Tensor, wo_b_scale: pl.Tensor, quant: pl.Tensor, scales_b: pl.Tensor, partial: pl.Tensor,
):
    wa: pl.Tensor[[LOCAL_O_GROUPS * O_GROUP_IN, O_LORA], pl.FP8E4M3FN, pl.NZ] = wo_a[:, :]
    workers = pl.min(pl.system.available_cluster_count(), LOCAL_O_WIDTH // 64)
    for worker in pl.spmd(workers, name_hint="proj_o_a_quant", allow_early_resolve=True):
        for tile in pl.range(worker, LOCAL_O_WIDTH // 64, pl.tile.get_block_num()):
            group = tile // (O_LORA // 64)
            col = tile % (O_LORA // 64) * 64
            acc = mx_projection_tile(
                payload, scales, wa, wo_a_scale, group * T_PAD, group, col,
                O_GROUP_IN, 512, 64, banks=LOCAL_O_GROUPS, batched_nz=False, scale_slot=0,
            )
            latent_vec = pl.tile.move(
                acc, target_memory=pl.Mem.Vec, blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.none_box,
            )
            latent_tile = pl.cast(latent_vec, pl.BF16, mode="rint")
            data, scale = pl.quant_mx(latent_tile, group_axis=1, quant_scale_alg="ocp")
            pl.store(data, [0, tile * 64], quant)
            pl.store(pl.reshape(scale, [1, 32]), [0, tile * 32], scales_b)

    wb: pl.Tensor[[LOCAL_O_WIDTH, D], pl.FP8E4M3FN, pl.NZ] = wo_b[:, :]
    out_workers = pl.min(D // O_OUT_TILE, pl.system.available_cluster_count())
    for worker in pl.spmd(out_workers, name_hint="proj_o_b", allow_early_resolve=True):
        for block in pl.range(worker, D // O_OUT_TILE, pl.tile.get_block_num()):
            col = block * O_OUT_TILE
            partial_tile = mx_projection_tile(
                quant, scales_b, wb, wo_b_scale, 0, 0, col, LOCAL_O_WIDTH, 256, O_OUT_TILE,
                banks=1, batched_nz=False, scale_slot=0,
            )
            pl.store(partial_tile, [0, col], partial)
    return partial


@pl.jit.inline(auto_scope=False)
def _project_hc_post(
    payload: pl.Tensor, scales: pl.Tensor, wo_a: pl.Tensor, wo_a_scale: pl.Tensor, wo_b: pl.Tensor, wo_b_scale: pl.Tensor,
    residual: pl.Tensor, post_mix: pl.Tensor, residual_mix: pl.Tensor, output: pl.Tensor,
    mesh_window: pld.DistributedTensor, mesh_signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32], rows: pl.constexpr,
    pre_mix: pl.Tensor, collapsed: pl.Tensor, sq_partials: pl.Tensor, active_only: pl.constexpr, scales_b: pl.Tensor,
):
    quant = pl.create_tensor([T_PAD, LOCAL_O_WIDTH], dtype=pl.FP8E4M3FN)
    partial = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
    partial = stock_output_projection(payload, scales, wo_a, wo_a_scale, wo_b, wo_b_scale, quant, scales_b, partial)
    all_reduce_mesh_hc_post_collapse(
        partial, residual, post_mix, residual_mix, output, mesh_window, mesh_signal, rank, epoch, rows,
        pre_mix, collapsed, sq_partials, active_only, collapse=active_only,
        draft_hidden=collapsed, draft_column=0, draft_rows=0, emit_draft=False,
    )


def golden_o_latent(attended, cos, sin, wa, sa):
    """Inverse-rotate the head groups and compute the rounded BF16 latent."""
    tail = cos.shape[-1] * 2
    rotated = golden_rope_interleave(attended[..., -tail:], cos, sin, inverse=True)
    x = torch.cat((attended[..., :-tail], rotated), dim=-1)
    groups = x.flatten(-2).unflatten(-1, (-1, O_GROUP_IN))
    wa = unpack_fp8_nz(wa).unflatten(0, (-1, O_GROUP_IN))
    sa = unstack_mx_b_banks(sa, wa.shape[0])
    latent = [golden_mxfp8_linear_grouped_sum(groups[:, i], w, scale,
                                              output_dtype=torch.bfloat16) for i, (w, scale) in enumerate(zip(wa, sa))]
    return torch.cat(latent, -1)


def golden_o_partial(attended, cos, sin, wa, sa, wb, sb):
    latent = golden_o_latent(attended, cos, sin, wa, sa)
    return golden_mxfp8_linear_grouped_sum(latent, unpack_fp8_nz(wb), sb, output_dtype=torch.bfloat16)


# Four tokens need 20 clusters for five-way split attention. Six tokens
# would select whole-token attention on a 24-cluster allocation.
TEST_TOKENS = 4


@pl.jit
def projection_rank(
    query: pl.Tensor[[T_PAD, LOCAL_H * HEAD_DIM], pl.BF16],
    sink: pl.Tensor[[LOCAL_H], pl.FP32],
    window: pl.Tensor[[1, WINDOW_KEYS, 1, WINDOW_CACHE_BYTES], pl.UINT8],
    compressed: pl.Tensor[[1, WINDOW_KEYS, 1, COMPRESSED_CACHE_BYTES], pl.UINT8],
    window_ids: pl.Tensor[[T_PAD, WINDOW_KEYS], pl.INT32],
    compressed_ids: pl.Tensor[[T_PAD, INDEX_TOPK], pl.INT32],
    wa: pl.Tensor[[LOCAL_O_GROUPS * O_GROUP_IN, O_LORA], pl.FP8E4M3FN],
    sa: pl.Tensor[[LOCAL_O_GROUPS * O_GROUP_IN // 32, O_LORA], pl.FP8E8M0],
    wb: pl.Tensor[[LOCAL_O_WIDTH, D], pl.FP8E4M3FN],
    sb: pl.Tensor[[LOCAL_O_WIDTH // 32, D], pl.FP8E8M0],
    cos: pl.Tensor[[T_PAD, ROPE_DIM // 2], pl.FP32],
    sin: pl.Tensor[[T_PAD, ROPE_DIM // 2], pl.FP32],
    residual: pl.Tensor[[T_PAD, HC_MULT, D], pl.FP32],
    post: pl.Tensor[[T_PAD, HC_MULT], pl.FP32],
    comb: pl.Tensor[[T_PAD, HC_MULT, HC_MULT], pl.FP32],
    mesh_window: pld.DistributedTensor,
    mesh_signal: pld.DistributedTensor,
    merged: pl.Out[pl.Tensor[[T_PAD, LOCAL_H * HEAD_DIM], pl.BF16]],
    latent_scales: pl.Out[pl.Tensor[[1, T_PAD * (LOCAL_O_WIDTH // 32)], pl.FP8E8M0]],
    output: pl.Out[pl.Tensor[[T_PAD, HC_MULT, D], pl.FP32]],
    num_tokens: pl.Scalar[pl.INT32],
    rank: pl.Scalar[pl.INT32],
):
    attended = pl.create_tensor([T_PAD, LOCAL_H * HEAD_DIM], dtype=pl.BF16)
    use_split, partials = gather_sparse_attention_partials(
        query, window_ids, window, compressed_ids, compressed, sink, attended, num_tokens, compressed_keys=INDEX_TOPK,
    )
    if use_split != 0:
        strips = LOCAL_H * MERGE_STRIPS_PER_HEAD
        workers = pl.min(strips, pl.system.available_aiv_count())
        for worker in pl.spmd(workers, name_hint="inspect_merged_attention"):
            for item in pl.range(worker, strips, pl.tile.get_block_num()):
                head = item // MERGE_STRIPS_PER_HEAD
                col = item % MERGE_STRIPS_PER_HEAD * MERGE_STRIP_COLS
                strip = _merge_split_partials_strip(partials, sink, head, col, num_tokens, 5)
                pl.store(strip, [0, head * HEAD_DIM + col], merged)
    else:
        workers = pl.min(LOCAL_H, pl.system.available_aiv_count())
        for worker in pl.spmd(workers, name_hint="inspect_whole_attention"):
            for head in pl.range(worker, LOCAL_H, pl.tile.get_block_num()):
                tile = pl.load(attended, [0, head * HEAD_DIM], [T_PAD, HEAD_DIM], valid_shape=[num_tokens, HEAD_DIM])
                pl.store(pl.fillpad(tile, pad_value=pl.PadValue.zero), [0, head * HEAD_DIM], merged)
    output, scales = o_proj_hc_post_partials(
        attended, wa, sa, wb, sb, cos, sin, residual, post, comb, output, num_tokens,
        mesh_window, mesh_signal, rank, 1, TEST_TOKENS, post, attended, comb, False,
        partials, sink, use_split, 5, post, post, post, post, False,
    )
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="inspect_latent_scales"):
        latent_scales[:, :] = scales[:, :]
    anchor = pl.reshape(output, [T_PAD * HC_MULT * D])
    clear_mesh_signals(anchor, mesh_signal)
    return merged, latent_scales, output


@pl.jit.host
def projection_test(
    query: pl.Tensor[[TP_SIZE, T_PAD, LOCAL_H * HEAD_DIM], pl.BF16],
    sink: pl.Tensor[[TP_SIZE, LOCAL_H], pl.FP32],
    window: pl.Tensor[[1, WINDOW_KEYS, 1, WINDOW_CACHE_BYTES], pl.UINT8],
    compressed: pl.Tensor[[1, WINDOW_KEYS, 1, COMPRESSED_CACHE_BYTES], pl.UINT8],
    window_ids: pl.Tensor[[T_PAD, WINDOW_KEYS], pl.INT32],
    compressed_ids: pl.Tensor[[T_PAD, INDEX_TOPK], pl.INT32],
    wa: pl.Tensor[[TP_SIZE, LOCAL_O_GROUPS * O_GROUP_IN, O_LORA], pl.FP8E4M3FN],
    sa: pl.Tensor[[TP_SIZE, LOCAL_O_GROUPS * O_GROUP_IN // 32, O_LORA], pl.FP8E8M0],
    wb: pl.Tensor[[TP_SIZE, LOCAL_O_WIDTH, D], pl.FP8E4M3FN],
    sb: pl.Tensor[[TP_SIZE, LOCAL_O_WIDTH // 32, D], pl.FP8E8M0],
    cos: pl.Tensor[[T_PAD, ROPE_DIM // 2], pl.FP32],
    sin: pl.Tensor[[T_PAD, ROPE_DIM // 2], pl.FP32],
    residual: pl.Tensor[[T_PAD, HC_MULT, D], pl.FP32],
    post: pl.Tensor[[T_PAD, HC_MULT], pl.FP32],
    comb: pl.Tensor[[T_PAD, HC_MULT, HC_MULT], pl.FP32],
    merged: pl.Out[pl.Tensor[[TP_SIZE, T_PAD, LOCAL_H * HEAD_DIM], pl.BF16]],
    latent_scales: pl.Out[pl.Tensor[[TP_SIZE, 1, T_PAD * (LOCAL_O_WIDTH // 32)], pl.FP8E8M0]],
    output: pl.Out[pl.Tensor[[TP_SIZE, T_PAD, HC_MULT, D], pl.FP32]],
):
    mesh_window_buf = pld.alloc_window_buffer([MESH_WINDOW_ROWS, D], dtype=pl.BF16)
    mesh_signal_buf = pld.alloc_window_buffer([TP_SIZE, 32], dtype=pl.INT32)
    for rank in pl.range(TP_SIZE):
        mesh_window = pld.window(mesh_window_buf, [MESH_WINDOW_ROWS, D], dtype=pl.BF16)
        mesh_signal = pld.window(mesh_signal_buf, [TP_SIZE, 32], dtype=pl.INT32)
        projection_rank(
            query[rank], sink[rank], window, compressed, window_ids, compressed_ids, wa[rank], sa[rank], wb[rank],
            sb[rank], cos, sin, residual,
            post, comb, mesh_window, mesh_signal,
            merged[rank], latent_scales[rank], output[rank], TEST_TOKENS, rank, device=rank,
        )


def golden_attention(tensors):
    """Evaluate a single softmax over all selected windows, compressed keys and the sink."""
    from .quant import unpack_fp4_e2m1, unpack_quantized_cache

    keys = []
    masks = []
    for name in ("window", "compressed"):
        ids = tensors[name + "_ids"][:TEST_TOKENS].long()
        data, scale = unpack_quantized_cache(tensors[name][0, :, 0], name == "compressed")
        if name == "compressed":
            data = unpack_fp4_e2m1(data)
        values = data.float() * scale.float().repeat_interleave(HEAD_DIM // scale.shape[-1], -1)
        keys.append(values[ids.clamp_min(0)])
        masks.append(ids < 0)
    kv = torch.cat(keys, 1)
    query = tensors["query"][:, :TEST_TOKENS].unflatten(-1, (LOCAL_H, HEAD_DIM)).float()
    scores = (query @ kv.transpose(1, 2)) * HEAD_DIM**-0.5
    scores.masked_fill_(torch.cat(masks, 1)[:, None, :], -torch.inf)
    sink = tensors["sink"][:, None, :, None].expand(-1, TEST_TOKENS, -1, 1)
    weights = torch.cat((scores, sink), -1).softmax(-1)[..., :-1]
    tensors["merged"].zero_()
    tensors["merged"][:, :TEST_TOKENS] = (weights @ kv).flatten(-2).bfloat16()


def golden_projection(tensors):
    from .comm_mesh import golden_mesh
    from .hc import golden_hc_post
    from .quant import golden_mx_a_codes

    partials = []
    golden_attention(tensors)
    for rank, heads in enumerate(tensors["merged"]):
        weights = [tensors[name][rank] for name in ("wa", "sa", "wb", "sb")]
        latent = golden_o_latent(heads.unflatten(-1, (LOCAL_H, HEAD_DIM)), tensors["cos"], tensors["sin"], *weights[:2])
        latent[TEST_TOKENS:] = 0
        tensors["latent_scales"][rank].view(torch.uint8)[:] = golden_mx_a_codes(latent)
        partials.append(golden_mxfp8_linear_grouped_sum(latent, unpack_fp8_nz(weights[2]), weights[3], output_dtype=torch.bfloat16))
    summed = golden_mesh(partials)
    summed[TEST_TOKENS:] = 0
    tensors["output"][:] = golden_hc_post(summed, tensors["residual"], tensors["post"], tensors["comb"])


def build_tensor_specs():
    from .quant import pack_fp4_e2m1, unpack_quantized_cache
    from .validation import operator_specs, small_fp8, small_scale

    # Positive queries and increasing key scales make each nonempty partition
    # set a new maximum. Its repeated keys have unit weights before BF16 PV.
    rows = torch.arange(T_PAD)[:, None]
    heads = torch.arange(TP_SIZE * LOCAL_H).reshape(TP_SIZE, 1, LOCAL_H)
    gains = ((3 * heads + 5 * rows) % 16 * 2 + 1) / 256
    query = gains.bfloat16().repeat_interleave(HEAD_DIM, dim=-1)
    turns = (rows + torch.arange(ROPE_DIM // 2)) % 4
    cos = torch.tensor([1.0, 0.0, -1.0, 0.0])[turns]
    sin = torch.tensor([0.0, 1.0, 0.0, -1.0])[turns]
    keys = torch.arange(WINDOW_KEYS)[:, None]
    codes = 1 + (keys + torch.arange(HEAD_DIM) // 64) % 7
    key_scales = 2.0 ** (keys // T_PAD - 5)
    window = torch.empty(1, WINDOW_KEYS, 1, WINDOW_CACHE_BYTES, dtype=torch.uint8)
    compressed = torch.empty(1, WINDOW_KEYS, 1, COMPRESSED_CACHE_BYTES, dtype=torch.uint8)
    for cache, fp4 in ((window, False), (compressed, True)):
        data, scales = unpack_quantized_cache(cache, fp4)
        data[0, :, 0] = pack_fp4_e2m1(codes) if fp4 else codes
        scales[0, :, 0] = key_scales
    # Repeated keys give each partition a different mass. The middle partition is empty.
    indices = torch.full((T_PAD, 5, WINDOW_KEYS), -1, dtype=torch.int32)
    for part, count in enumerate((1, 3, 0, 2, 4)):
        indices[:, part, :count] = rows + part * T_PAD
    # Place distinct keys in the upper KV half (col >= 64) on tiles 18 and 19 (token 3, parts 3 and 4).
    indices[TEST_TOKENS - 1, 3, 64] = (TEST_TOKENS - 1) + 3 * T_PAD + 4
    indices[TEST_TOKENS - 1, 4, 65] = (TEST_TOKENS - 1) + 4 * T_PAD + 4
    sink = torch.linspace(-0.75, 0.75, TP_SIZE * LOCAL_H).reshape(TP_SIZE, LOCAL_H)
    initial = dict(query=query, sink=sink, window=window, compressed=compressed, window_ids=indices[:, 0].contiguous(),
                   compressed_ids=indices[:, 1:].flatten(1).contiguous(), cos=cos, sin=sin,
                   residual=torch.randn, post=torch.rand, comb=torch.rand)
    initial["sa"] = lambda: small_scale((TP_SIZE, LOCAL_O_GROUPS * O_GROUP_IN // 32, O_LORA))
    initial["sb"] = lambda: small_scale((TP_SIZE, LOCAL_O_WIDTH // 32, D))
    initial["wa"] = lambda: small_fp8((TP_SIZE, LOCAL_O_GROUPS * O_GROUP_IN, O_LORA))
    initial["wb"] = lambda: small_fp8((TP_SIZE, LOCAL_O_WIDTH, D))
    return operator_specs(projection_test, initial)


FUSED_WIRE_HEADS = 8
FUSED_WIRE_GROUP_IN = FUSED_WIRE_HEADS * HEAD_DIM
FUSED_WIRE_WIDTH = O_LORA
FUSED_WIRE_ROW = 3


@pl.jit
def fused_wire_rank(
    query: pl.Tensor[[T_PAD, FUSED_WIRE_GROUP_IN], pl.BF16],
    sink: pl.Tensor[[FUSED_WIRE_HEADS], pl.FP32],
    window: pl.Tensor[[1, WINDOW_KEYS, 1, WINDOW_CACHE_BYTES], pl.UINT8],
    compressed: pl.Tensor[[1, WINDOW_KEYS, 1, COMPRESSED_CACHE_BYTES], pl.UINT8],
    window_ids: pl.Tensor[[T_PAD, WINDOW_KEYS], pl.INT32],
    compressed_ids: pl.Tensor[[T_PAD, INDEX_TOPK], pl.INT32],
    wa: pl.Tensor[[FUSED_WIRE_GROUP_IN, O_LORA], pl.FP8E4M3FN],
    sa: pl.Tensor[[FUSED_WIRE_GROUP_IN // 32, O_LORA], pl.FP8E8M0],
    wb: pl.Tensor[[FUSED_WIRE_WIDTH, D], pl.FP8E4M3FN],
    sb: pl.Tensor[[FUSED_WIRE_WIDTH // 32, D], pl.FP8E8M0],
    cos: pl.Tensor[[T_PAD, ROPE_DIM // 2], pl.FP32],
    sin: pl.Tensor[[T_PAD, ROPE_DIM // 2], pl.FP32],
    residual: pl.Tensor[[T_PAD, HC_MULT, D], pl.FP32],
    post: pl.Tensor[[T_PAD, HC_MULT], pl.FP32],
    comb: pl.Tensor[[T_PAD, HC_MULT, HC_MULT], pl.FP32],
    mesh_window: pld.DistributedTensor,
    mesh_signal: pld.DistributedTensor,
    wire_partial: pl.Out[pl.Tensor[[T_PAD, D], pl.BF16]],
    reduced_output: pl.Out[pl.Tensor[[T_PAD, HC_MULT, D], pl.FP32]],
    exercised: pl.Out[pl.Tensor[[1], pl.INT32]],
    rank: pl.Scalar[pl.INT32],
):
    """Exercise the TP8-shaped fused attention-to-output wire extern and reduce its output."""
    clusters = pl.system.available_cluster_count()
    aivs = pl.system.available_aiv_count()
    wire_row = pl.cast(FUSED_WIRE_ROW, pl.INDEX)
    with pl.spmd(pl.min(D // O_OUT_TILE, aivs), name_hint="seed_wire_sentinel") as seeded:
        worker = pl.tile.get_block_idx()
        stride = pl.tile.get_block_num()
        sentinel = pl.tile.full([T_PAD, O_OUT_TILE], dtype=pl.BF16, value=7.0)
        for panel in pl.range(worker, D // O_OUT_TILE, stride):
            pl.store(sentinel, [wire_row, panel * O_OUT_TILE], mesh_window)
    padded_partial = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
    if clusters >= 1 and aivs >= 2 * clusters:
        partials = pl.create_tensor([30, FUSED_WIRE_HEADS * HEAD_DIM + 128], dtype=pl.FP32)
        payload = pl.create_tensor([T_PAD, FUSED_WIRE_GROUP_IN], dtype=pl.FP8E4M3FN)
        scales = pl.create_tensor([1, T_PAD * (FUSED_WIRE_GROUP_IN // 32)], dtype=pl.FP8E8M0)
        quant = pl.create_tensor([T_PAD, FUSED_WIRE_WIDTH], dtype=pl.FP8E4M3FN)
        scales_b = pl.create_tensor([1, T_PAD * (FUSED_WIRE_WIDTH // 32)], dtype=pl.FP8E8M0)
        wa_nz: pl.Tensor[[FUSED_WIRE_GROUP_IN, O_LORA], pl.FP8E4M3FN, pl.NZ] = wa[:, :]
        wb_nz: pl.Tensor[[FUSED_WIRE_WIDTH, D], pl.FP8E4M3FN, pl.NZ] = wb[:, :]
        wire_done = pl.system.task_invalid()
        if clusters == D // O_OUT_TILE:
            with pl.spmd(D // O_OUT_TILE, name_hint="mk1_attend_back_wire", sync_start=True,
                         allow_early_resolve=True, deps=[seeded]) as wire_done:
                _mk1_attend_back_wire_ext(
                    query, sink, window, compressed, window_ids, compressed_ids,
                    wa_nz, sa, wb_nz, sb, cos, sin, partials, mesh_window,
                    payload, scales, quant, scales_b,
                    pl.cast(TEST_TOKENS, pl.INT32), pl.cast(FUSED_WIRE_HEADS, pl.INT32),
                    pl.cast(WINDOW_KEYS, pl.INT32), pl.cast(INDEX_TOPK, pl.INT32),
                    pl.cast(4, pl.INT32), wire_row, pl.cast(TEST_TOKENS, pl.INT32),
                )
        else:
            with pl.spmd(clusters, name_hint="mk1_attend_back_wire_strided", sync_start=True,
                         allow_early_resolve=True, deps=[seeded]) as wire_done:
                _mk1_attend_back_wire_strided_ext(
                    query, sink, window, compressed, window_ids, compressed_ids,
                    wa_nz, sa, wb_nz, sb, cos, sin, partials, mesh_window,
                    payload, scales, quant, scales_b,
                    pl.cast(TEST_TOKENS, pl.INT32), pl.cast(FUSED_WIRE_HEADS, pl.INT32),
                    pl.cast(WINDOW_KEYS, pl.INT32), pl.cast(INDEX_TOPK, pl.INT32),
                    pl.cast(4, pl.INT32), wire_row, pl.cast(TEST_TOKENS, pl.INT32),
                )
        with pl.spmd(pl.min(D // O_OUT_TILE, aivs), name_hint="read_wire_partial", deps=[wire_done]):
            worker = pl.tile.get_block_idx()
            stride = pl.tile.get_block_num()
            zero_pad = pl.tile.full([T_PAD - TEST_TOKENS, O_OUT_TILE], dtype=pl.BF16, value=0.0)
            for panel in pl.range(worker, D // O_OUT_TILE, stride):
                col = panel * O_OUT_TILE
                full_tile = pl.load(mesh_window, [wire_row, col], [T_PAD, O_OUT_TILE])
                active_tile = pl.load(mesh_window, [wire_row, col], [TEST_TOKENS, O_OUT_TILE])
                pl.store(full_tile, [0, col], wire_partial)
                pl.store(active_tile, [0, col], padded_partial)
                pl.store(zero_pad, [TEST_TOKENS, col], padded_partial)
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="mark_fused_wire_ran"):
            pl.write(exercised, [0], pl.cast(1, pl.INT32))
    else:
        with pl.spmd(pl.min(D // O_OUT_TILE, aivs), name_hint="zero_wire_skipped", deps=[seeded]):
            worker = pl.tile.get_block_idx()
            stride = pl.tile.get_block_num()
            zeros = pl.tile.full([T_PAD, O_OUT_TILE], dtype=pl.BF16, value=0.0)
            for panel in pl.range(worker, D // O_OUT_TILE, stride):
                col = panel * O_OUT_TILE
                pl.store(zeros, [0, col], wire_partial)
                pl.store(zeros, [0, col], padded_partial)
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="mark_fused_wire_skipped"):
            pl.write(exercised, [0], pl.cast(0, pl.INT32))
    dummy_sq = pl.create_tensor([1, 1], dtype=pl.FP32)
    all_reduce_mesh_hc_post_collapse(
        padded_partial, residual, post, comb, reduced_output, mesh_window, mesh_signal, rank, 2, TEST_TOKENS,
        post, padded_partial, dummy_sq, False, collapse=False,
        draft_hidden=padded_partial, draft_column=0, draft_rows=0, emit_draft=False,
    )
    anchor = pl.reshape(reduced_output, [T_PAD * HC_MULT * D])
    clear_mesh_signals(anchor, mesh_signal)
    return wire_partial, reduced_output, exercised


@pl.jit.host
def fused_wire_test(
    query: pl.Tensor[[TP_SIZE, T_PAD, FUSED_WIRE_GROUP_IN], pl.BF16],
    sink: pl.Tensor[[TP_SIZE, FUSED_WIRE_HEADS], pl.FP32],
    window: pl.Tensor[[1, WINDOW_KEYS, 1, WINDOW_CACHE_BYTES], pl.UINT8],
    compressed: pl.Tensor[[1, WINDOW_KEYS, 1, COMPRESSED_CACHE_BYTES], pl.UINT8],
    window_ids: pl.Tensor[[T_PAD, WINDOW_KEYS], pl.INT32],
    compressed_ids: pl.Tensor[[T_PAD, INDEX_TOPK], pl.INT32],
    wa: pl.Tensor[[TP_SIZE, FUSED_WIRE_GROUP_IN, O_LORA], pl.FP8E4M3FN],
    sa: pl.Tensor[[TP_SIZE, FUSED_WIRE_GROUP_IN // 32, O_LORA], pl.FP8E8M0],
    wb: pl.Tensor[[TP_SIZE, FUSED_WIRE_WIDTH, D], pl.FP8E4M3FN],
    sb: pl.Tensor[[TP_SIZE, FUSED_WIRE_WIDTH // 32, D], pl.FP8E8M0],
    cos: pl.Tensor[[T_PAD, ROPE_DIM // 2], pl.FP32],
    sin: pl.Tensor[[T_PAD, ROPE_DIM // 2], pl.FP32],
    residual: pl.Tensor[[T_PAD, HC_MULT, D], pl.FP32],
    post: pl.Tensor[[T_PAD, HC_MULT], pl.FP32],
    comb: pl.Tensor[[T_PAD, HC_MULT, HC_MULT], pl.FP32],
    wire_partial: pl.Out[pl.Tensor[[TP_SIZE, T_PAD, D], pl.BF16]],
    reduced_output: pl.Out[pl.Tensor[[TP_SIZE, T_PAD, HC_MULT, D], pl.FP32]],
    exercised: pl.Out[pl.Tensor[[TP_SIZE, 1], pl.INT32]],
):
    mesh_window_buf = pld.alloc_window_buffer([MESH_WINDOW_ROWS, D], dtype=pl.BF16)
    mesh_signal_buf = pld.alloc_window_buffer([TP_SIZE, 32], dtype=pl.INT32)
    for rank in pl.range(TP_SIZE):
        mesh_window = pld.window(mesh_window_buf, [MESH_WINDOW_ROWS, D], dtype=pl.BF16)
        mesh_signal = pld.window(mesh_signal_buf, [TP_SIZE, 32], dtype=pl.INT32)
        fused_wire_rank(
            query[rank], sink[rank], window, compressed, window_ids, compressed_ids,
            wa[rank], sa[rank], wb[rank], sb[rank], cos, sin, residual, post, comb,
            mesh_window, mesh_signal, wire_partial[rank], reduced_output[rank], exercised[rank], rank, device=rank,
        )


def build_fused_wire_specs():
    from .quant import pack_fp4_e2m1, unpack_quantized_cache
    from .validation import operator_specs, small_fp8, small_scale

    rows = torch.arange(T_PAD)[:, None]
    heads = torch.arange(TP_SIZE * FUSED_WIRE_HEADS).reshape(TP_SIZE, 1, FUSED_WIRE_HEADS)
    gains = ((3 * heads + 5 * rows) % 16 * 2 + 1) / 256
    query = gains.bfloat16().repeat_interleave(HEAD_DIM, dim=-1)
    turns = (rows + torch.arange(ROPE_DIM // 2)) % 4
    cos = torch.tensor([1.0, 0.0, -1.0, 0.0])[turns]
    sin = torch.tensor([0.0, 1.0, 0.0, -1.0])[turns]
    keys = torch.arange(WINDOW_KEYS)[:, None]
    codes = 1 + (keys + torch.arange(HEAD_DIM) // 64) % 7
    key_scales = 2.0 ** (keys // T_PAD - 5)
    window = torch.empty(1, WINDOW_KEYS, 1, WINDOW_CACHE_BYTES, dtype=torch.uint8)
    compressed = torch.empty(1, WINDOW_KEYS, 1, COMPRESSED_CACHE_BYTES, dtype=torch.uint8)
    for cache, fp4 in ((window, False), (compressed, True)):
        data, scales = unpack_quantized_cache(cache, fp4)
        data[0, :, 0] = pack_fp4_e2m1(codes) if fp4 else codes
        scales[0, :, 0] = key_scales
    indices = torch.full((T_PAD, 5, WINDOW_KEYS), -1, dtype=torch.int32)
    for part, count in enumerate((1, 3, 0, 2, 4)):
        indices[:, part, :count] = rows + part * T_PAD
    # Place distinct keys in the upper KV half (col >= 64) on tiles 18 and 19 (token 3, parts 3 and 4).
    indices[TEST_TOKENS - 1, 3, 64] = (TEST_TOKENS - 1) + 3 * T_PAD + 4
    indices[TEST_TOKENS - 1, 4, 65] = (TEST_TOKENS - 1) + 4 * T_PAD + 4
    sink = torch.linspace(-0.75, 0.75, TP_SIZE * FUSED_WIRE_HEADS).reshape(TP_SIZE, FUSED_WIRE_HEADS)
    initial = dict(
        query=query, sink=sink, window=window, compressed=compressed,
        window_ids=indices[:, 0].contiguous(), compressed_ids=indices[:, 1:].flatten(1).contiguous(),
        cos=cos, sin=sin, residual=torch.randn, post=torch.rand, comb=torch.rand,
    )
    initial["sa"] = lambda: small_scale((TP_SIZE, FUSED_WIRE_GROUP_IN // 32, O_LORA))
    initial["sb"] = lambda: small_scale((TP_SIZE, FUSED_WIRE_WIDTH // 32, D))
    initial["wa"] = lambda: small_fp8((TP_SIZE, FUSED_WIRE_GROUP_IN, O_LORA))
    initial["wb"] = lambda: small_fp8((TP_SIZE, FUSED_WIRE_WIDTH, D))
    return operator_specs(fused_wire_test, initial)


def golden_fused_wire(tensors):
    from .comm_mesh import golden_mesh
    from .hc import golden_hc_post
    from .quant import unpack_fp4_e2m1, unpack_quantized_cache

    keys = []
    masks = []
    for name in ("window", "compressed"):
        ids = tensors[name + "_ids"][:TEST_TOKENS].long()
        data, scale = unpack_quantized_cache(tensors[name][0, :, 0], name == "compressed")
        if name == "compressed":
            data = unpack_fp4_e2m1(data)
        values = data.float() * scale.float().repeat_interleave(HEAD_DIM // scale.shape[-1], -1)
        keys.append(values[ids.clamp_min(0)])
        masks.append(ids < 0)
    kv = torch.cat(keys, 1)
    query = tensors["query"][:, :TEST_TOKENS].unflatten(-1, (FUSED_WIRE_HEADS, HEAD_DIM)).float()
    scores = (query @ kv.transpose(1, 2)) * HEAD_DIM**-0.5
    scores.masked_fill_(torch.cat(masks, 1)[:, None, :], -torch.inf)
    sink = tensors["sink"][:, None, :, None].expand(-1, TEST_TOKENS, -1, 1)
    weights = torch.cat((scores, sink), -1).softmax(-1)[..., :-1]
    attended = (weights @ kv).bfloat16()
    partials = []
    for rank in range(TP_SIZE):
        padded_att = torch.zeros(T_PAD, FUSED_WIRE_HEADS, HEAD_DIM, dtype=torch.bfloat16)
        padded_att[:TEST_TOKENS] = attended[rank]
        wa, sa, wb, sb = (tensors[name][rank] for name in ("wa", "sa", "wb", "sb"))
        latent = golden_o_latent(padded_att, tensors["cos"], tensors["sin"], wa, sa)
        latent[TEST_TOKENS:] = 0
        partial = golden_mxfp8_linear_grouped_sum(latent, unpack_fp8_nz(wb), sb, output_dtype=torch.bfloat16)
        tensors["wire_partial"][rank, :TEST_TOKENS] = partial[:TEST_TOKENS]
        tensors["wire_partial"][rank, TEST_TOKENS:] = 7.0
        partials.append(partial)
    summed = golden_mesh(partials)
    summed[TEST_TOKENS:] = 0
    tensors["reduced_output"][:] = golden_hc_post(summed, tensors["residual"], tensors["post"], tensors["comb"])
    tensors["exercised"].fill_(1)


def _compare_fused_wire_output(actual, expected, *, actual_outputs, rtol=0.012, atol=0.012, **kwargs):
    if not actual_outputs["exercised"].eq(1).all():
        return False, f"fused wire extern was not exercised on all ranks: {actual_outputs['exercised'].tolist()}"
    if actual[:, :TEST_TOKENS].abs().max().item() == 0:
        return False, "fused wire output is unexpectedly zero"
    if actual.ndim == 3:
        if not torch.equal(actual[:, TEST_TOKENS:], expected[:, TEST_TOKENS:]):
            max_diff = (actual[:, TEST_TOKENS:].float() - expected[:, TEST_TOKENS:].float()).abs().max().item()
            return False, f"fused wire inactive sentinel modified (max_diff={max_diff:.6f})"
        active_actual, active_expected = actual[:, :TEST_TOKENS], expected[:, :TEST_TOKENS]
    else:
        active_actual, active_expected = actual, expected
    if not torch.allclose(active_actual.float(), active_expected.float(), rtol=rtol, atol=atol):
        max_diff = (active_actual.float() - active_expected.float()).abs().max().item()
        return False, f"fused wire output mismatch (max_diff={max_diff:.6f})"
    return True, "ok"


def _compare_fused_wire_exercised(actual, expected, **kwargs):
    if actual.eq(1).all():
        return True, "exercised=1"
    return False, f"expected exercised=1 on all ranks, got {actual.tolist()}"


def _o_proj_parser(*, add_help: bool = True):
    import argparse

    parser = argparse.ArgumentParser(add_help=add_help)
    parser.add_argument("--case", choices=("all", "projection", "fused-wire"), default="all")
    return parser


def validate():
    from .validation import exact_fp8_bytes, run_operator

    case_parser = _o_proj_parser(add_help=False)
    case_parser.add_argument("--runtime-dir", type=str, default=None)
    case_parser.add_argument("--golden-data")
    case_args, _ = case_parser.parse_known_args()
    if case_args.case == "all" and (case_args.runtime_dir is not None or case_args.golden_data is not None):
        case_parser.error("--runtime-dir and --golden-data require --case projection or --case fused-wire")
    if case_args.case in ("all", "projection"):
        run_operator(projection_test, build_tensor_specs, golden_projection, rtol=0.012, atol=0.012,
                     compare_fn={"latent_scales": exact_fp8_bytes}, parser=_o_proj_parser())
    if case_args.case in ("all", "fused-wire"):
        run_operator(
            fused_wire_test, build_fused_wire_specs, golden_fused_wire, rtol=0.012, atol=0.012,
            compare_fn={
                "wire_partial": _compare_fused_wire_output,
                "reduced_output": _compare_fused_wire_output,
                "exercised": _compare_fused_wire_exercised,
            },
            parser=_o_proj_parser(),
        )


if __name__ == "__main__":
    validate()
