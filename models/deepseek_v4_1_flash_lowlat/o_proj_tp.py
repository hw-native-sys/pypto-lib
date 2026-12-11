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


import pypto.language as pl
import pypto.language.distributed as pld
import torch

from .comm_mesh import MESH_WINDOW_ROWS, all_reduce_mesh_hc_post_collapse
from .config import (
    FLASH as M,
)
from .config import (
    LOCAL_H,
    LOCAL_O_GROUPS,
    LOCAL_O_WIDTH,
    T_PAD,
    TP_SIZE,
    T,
)
from .gemm import golden_mxfp8_linear_grouped_sum, mx_projection_tile
from .qkv_proj_rope import golden_rope_interleave
from .quant import unpack_fp8_nz, unstack_mx_b_banks
from .sparse_attention import SPARSE_COMPACT_STAT_OFFSET

# model config
D = M.hidden_size
HEAD_DIM = M.head_dim
ROPE_DIM = M.qk_rope_head_dim
O_LORA = M.o_lora_rank
O_GROUP_IN = M.num_attention_heads * M.head_dim // M.o_groups
HC_MULT = M.hc_mult


O_OUT_TILE = 256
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
def _inverse_rope_tail(
    cols: pl.constexpr, window: pl.Tile[[T_PAD, cols], pl.BF16, pl.Mem.Vec],  # noqa: F821
    cosine: pl.Tensor, sine: pl.Tensor, rows: pl.Scalar[pl.INT32],
):
    cos_tile = pl.load(cosine, [0, 0], [T_PAD, O_QUANT_ROPE_PAIRS],
                       valid_shape=[rows, O_QUANT_ROPE_PAIRS], target_memory=pl.Mem.Vec)
    sin_tile = pl.load(sine, [0, 0], [T_PAD, O_QUANT_ROPE_PAIRS],
                       valid_shape=[rows, O_QUANT_ROPE_PAIRS], target_memory=pl.Mem.Vec)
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
    for t in pl.range(num_tokens):
        slot_base = t * split_parts
        maxima = pl.load(partials, [slot_base, SPARSE_COMPACT_STAT_OFFSET], [split_parts, 64], target_memory=pl.Mem.Vec)
        sums = pl.load(partials, [slot_base, SPARSE_COMPACT_STAT_OFFSET + 64], [split_parts, 64], target_memory=pl.Mem.Vec)
        numerators = pl.load(partials, [slot_base, head * HEAD_DIM + col0], [split_parts, MERGE_STRIP_COLS], target_memory=pl.Mem.Vec)
        m_flat = pl.tile.reshape(maxima, [split_parts * 64])
        l_flat = pl.tile.reshape(sums, [split_parts * 64])
        o_flat = pl.tile.reshape(numerators, [split_parts * MERGE_STRIP_COLS])
        with pl.reg_scope():
            full = pl.reg.full_mask(lanes=64)
            active = pl.reg.active_mask(split_parts, lanes=64)
            lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
            offsets = pl.reg.shift_lefts(lane, 6, full)
            m = pl.reg.gather(m_flat, offsets, active, base_offset=head)
            l = pl.reg.gather(l_flat, offsets, active, base_offset=head)
            first = pl.reg.broadcast(0, lanes=64, dtype=pl.UINT32)
            sink = pl.reg.gather(sink_tile, first, full, base_offset=head)
            zero = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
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
                    numerator = pl.reg.load(o_flat, part * MERGE_STRIP_COLS + chunk * 64, lanes=64)
                    contribution = pl.reg.mul(numerator, weight, full)
                    acc = pl.reg.add(acc, contribution, full)
                rounded = pl.reg.convert(acc, dtype=pl.BF16, rounding="R", saturate=False)
                _written = pl.reg.store(values, t * MERGE_STRIP_COLS + chunk * 64, rounded)
    return window


@pl.jit.inline(auto_scope=False)
def _inverse_rope_quant(attended: pl.Tensor, cosine: pl.Tensor, sine: pl.Tensor,
                        num_tokens: pl.Scalar[pl.INT32], payload: pl.Tensor, scales: pl.Tensor):
    for head in pl.spmd(LOCAL_H, name_hint="inverse_rope_quant", allow_early_resolve=True):
        values = pl.load(attended, [0, head * HEAD_DIM], [T_PAD, HEAD_DIM], valid_shape=[num_tokens, HEAD_DIM])
        padded = pl.fillpad(values, pad_value=pl.PadValue.zero)
        window = pl.tile.set_validshape(padded, T_PAD, HEAD_DIM)
        _inverse_rope_tail(HEAD_DIM, window, cosine, sine, num_tokens)
        group = head // O_QUANT_HEADS_PER_GROUP
        local_head = head % O_QUANT_HEADS_PER_GROUP
        _quantize_o_tile(HEAD_DIM, O_QUANT_SCALE_GROUPS, O_QUANT_SCALE_COLS, window, num_tokens, group,
                         local_head * HEAD_DIM, local_head * O_QUANT_SCALE_COLS, payload, scales)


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
    return _project_hc_post(
        payload, scales, wo_a, wo_a_scale, wo_b, wo_b_scale, residual, post_mix, residual_mix, output,
        mesh_window, mesh_signal, rank, epoch, rows, pre_mix, collapsed, sq_partials, active_only,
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
):
    payload = pl.create_tensor([LOCAL_O_GROUPS * T_PAD, O_GROUP_IN], dtype=pl.FP8E4M3FN)
    scales = pl.create_tensor([LOCAL_O_GROUPS, T_PAD * (O_GROUP_IN // 32)], dtype=pl.FP8E8M0)
    if use_split != 0:
        for worker in pl.spmd(LOCAL_H * MERGE_STRIPS_PER_HEAD, name_hint="merge_inv_rope_quant", allow_early_resolve=True):
            head = worker // MERGE_STRIPS_PER_HEAD
            strip = worker % MERGE_STRIPS_PER_HEAD
            col0 = strip * MERGE_STRIP_COLS
            group = head // O_QUANT_HEADS_PER_GROUP
            local_head = head % O_QUANT_HEADS_PER_GROUP
            window = _merge_split_partials_strip(split_partials, attn_sink, head, col0, num_tokens, split_parts)
            if strip == MERGE_STRIPS_PER_HEAD - 1:
                _inverse_rope_tail(MERGE_STRIP_COLS, window, cosine, sine, num_tokens)
            payload_col = local_head * HEAD_DIM + col0
            scale_col = local_head * O_QUANT_SCALE_COLS + strip * MERGE_STRIP_SCALE_BYTES
            _quantize_o_tile(MERGE_STRIP_COLS, MERGE_STRIP_SCALE_GROUPS, MERGE_STRIP_SCALE_BYTES,
                             window, num_tokens, group, payload_col, scale_col, payload, scales)
    else:
        _inverse_rope_quant(attended, cosine, sine, num_tokens, payload, scales)
    return _project_hc_post(
        payload, scales, wo_a, wo_a_scale, wo_b, wo_b_scale, residual, post_mix, residual_mix, output,
        mesh_window, mesh_signal, rank, epoch, rows, pre_mix, collapsed, sq_partials, active_only,
    )


@pl.jit.inline(auto_scope=False)
def _project_hc_post(
    payload: pl.Tensor, scales: pl.Tensor, wo_a: pl.Tensor, wo_a_scale: pl.Tensor, wo_b: pl.Tensor, wo_b_scale: pl.Tensor,
    residual: pl.Tensor, post_mix: pl.Tensor, residual_mix: pl.Tensor, output: pl.Tensor,
    mesh_window: pld.DistributedTensor, mesh_signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32], rows: pl.constexpr,
    pre_mix: pl.Tensor, collapsed: pl.Tensor, sq_partials: pl.Tensor, active_only: pl.constexpr,
):
    quant = pl.create_tensor([T_PAD, LOCAL_O_WIDTH], dtype=pl.FP8E4M3FN)
    scales_b = pl.create_tensor([1, T_PAD * (LOCAL_O_WIDTH // 32)], dtype=pl.FP8E8M0)
    wa: pl.Tensor[[LOCAL_O_GROUPS * O_GROUP_IN, O_LORA], pl.FP8E4M3FN, pl.NZ] = wo_a[:, :]
    workers = pl.min(32, LOCAL_O_WIDTH // 64)
    for worker in pl.spmd(workers, name_hint="proj_o_a_quant", allow_early_resolve=True):
        for base in pl.range(0, LOCAL_O_WIDTH // 64, workers):
            tile = base + worker
            group = tile // (O_LORA // 64)
            col = tile % (O_LORA // 64) * 64
            acc = mx_projection_tile(
                payload, scales, wa, wo_a_scale, group * T_PAD, group, col,
                O_GROUP_IN, 256, 64, banks=LOCAL_O_GROUPS, batched_nz=False, scale_slot=0,
            )
            latent_vec = pl.tile.move(
                acc, target_memory=pl.Mem.Vec, blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.none_box,
            )
            latent_tile = pl.cast(latent_vec, pl.BF16, mode="rint")
            data, scale = pl.quant_mx(latent_tile, group_axis=1, quant_scale_alg="ocp")
            pl.store(data, [0, tile * 64], quant)
            pl.store(pl.reshape(scale, [1, 32]), [0, tile * 32], scales_b)

    partial = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
    wb: pl.Tensor[[LOCAL_O_WIDTH, D], pl.FP8E4M3FN, pl.NZ] = wo_b[:, :]
    for block in pl.spmd(D // O_OUT_TILE, name_hint="proj_o_b", allow_early_resolve=True):
        col = block * O_OUT_TILE
        partial_tile = mx_projection_tile(quant, scales_b, wb, wo_b_scale, 0, 0, col, LOCAL_O_WIDTH, 256, O_OUT_TILE, banks=1, batched_nz=False, scale_slot=0)
        pl.store(partial_tile, [0, col], partial)
    all_reduce_mesh_hc_post_collapse(
        partial, residual, post_mix, residual_mix, output, mesh_window, mesh_signal, rank, epoch, rows,
        pre_mix, collapsed, sq_partials, active_only, collapse=active_only,
    )
    return output, scales_b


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


@pl.jit
def projection_rank(
    attended: pl.Tensor[[T_PAD, LOCAL_H * HEAD_DIM], pl.BF16],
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
    latent_scales: pl.Out[pl.Tensor[[1, T_PAD * (LOCAL_O_WIDTH // 32)], pl.FP8E8M0]],
    output: pl.Out[pl.Tensor[[T_PAD, HC_MULT, D], pl.FP32]],
    rank: pl.Scalar[pl.INT32],
):
    output, scales = o_proj_hc_post(attended, wa, sa, wb, sb, cos, sin, residual, post, comb, output, T,
                          mesh_window, mesh_signal, rank, 1, T, post, attended, comb, active_only=False)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="inspect_latent_scales"):
        latent_scales[:, :] = scales[:, :]
    return latent_scales, output


@pl.jit.host
def projection_test(
    attended: pl.Tensor[[TP_SIZE, T_PAD, LOCAL_H * HEAD_DIM], pl.BF16],
    wa: pl.Tensor[[TP_SIZE, LOCAL_O_GROUPS * O_GROUP_IN, O_LORA], pl.FP8E4M3FN],
    sa: pl.Tensor[[TP_SIZE, LOCAL_O_GROUPS * O_GROUP_IN // 32, O_LORA], pl.FP8E8M0],
    wb: pl.Tensor[[TP_SIZE, LOCAL_O_WIDTH, D], pl.FP8E4M3FN],
    sb: pl.Tensor[[TP_SIZE, LOCAL_O_WIDTH // 32, D], pl.FP8E8M0],
    cos: pl.Tensor[[T_PAD, ROPE_DIM // 2], pl.FP32],
    sin: pl.Tensor[[T_PAD, ROPE_DIM // 2], pl.FP32],
    residual: pl.Tensor[[T_PAD, HC_MULT, D], pl.FP32],
    post: pl.Tensor[[T_PAD, HC_MULT], pl.FP32],
    comb: pl.Tensor[[T_PAD, HC_MULT, HC_MULT], pl.FP32],
    latent_scales: pl.Out[pl.Tensor[[TP_SIZE, 1, T_PAD * (LOCAL_O_WIDTH // 32)], pl.FP8E8M0]],
    output: pl.Out[pl.Tensor[[TP_SIZE, T_PAD, HC_MULT, D], pl.FP32]],
):
    mesh_window_buf = pld.alloc_window_buffer([MESH_WINDOW_ROWS, D], dtype=pl.BF16)
    mesh_signal_buf = pld.alloc_window_buffer([TP_SIZE, 32], dtype=pl.INT32)
    for rank in pl.range(TP_SIZE):
        mesh_window = pld.window(mesh_window_buf, [MESH_WINDOW_ROWS, D], dtype=pl.BF16)
        mesh_signal = pld.window(mesh_signal_buf, [TP_SIZE, 32], dtype=pl.INT32)
        projection_rank(
            attended[rank], wa[rank], sa[rank], wb[rank],
            sb[rank], cos, sin, residual,
            post, comb, mesh_window, mesh_signal,
            latent_scales[rank], output[rank], rank, device=rank,
        )


def golden_projection(tensors):
    from .comm_mesh import golden_mesh
    from .hc import golden_hc_post
    from .quant import golden_mx_a_codes

    partials = []
    for rank, heads in enumerate(tensors["attended"]):
        weights = [tensors[name][rank] for name in ("wa", "sa", "wb", "sb")]
        latent = golden_o_latent(heads.unflatten(-1, (LOCAL_H, HEAD_DIM)), tensors["cos"], tensors["sin"], *weights[:2])
        latent[T:] = 0
        tensors["latent_scales"][rank].view(torch.uint8)[:] = golden_mx_a_codes(latent)
        partials.append(golden_mxfp8_linear_grouped_sum(latent, unpack_fp8_nz(weights[2]), weights[3], output_dtype=torch.bfloat16))
    summed = golden_mesh(partials)
    summed[T:] = 0
    tensors["output"][:] = golden_hc_post(summed, tensors["residual"], tensors["post"], tensors["comb"])


def build_tensor_specs():
    from .validation import operator_specs, small_fp8, small_scale

    angles = torch.randn(T_PAD, ROPE_DIM // 2)
    initial = dict(attended=torch.randn, cos=angles.cos(), sin=angles.sin(), residual=torch.randn,
                   post=torch.rand, comb=torch.rand)
    initial["sa"] = lambda: small_scale((TP_SIZE, LOCAL_O_GROUPS * O_GROUP_IN // 32, O_LORA))
    initial["sb"] = lambda: small_scale((TP_SIZE, LOCAL_O_WIDTH // 32, D))
    initial["wa"] = lambda: small_fp8((TP_SIZE, LOCAL_O_GROUPS * O_GROUP_IN, O_LORA))
    initial["wb"] = lambda: small_fp8((TP_SIZE, LOCAL_O_WIDTH, D))
    return operator_specs(projection_test, initial)


if __name__ == "__main__":
    from .validation import exact_fp8_bytes, run_operator

    run_operator(projection_test, build_tensor_specs, golden_projection, rtol=0.012, atol=0.012,
                 compare_fn={"latent_scales": exact_fp8_bytes})
