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

from pathlib import Path

if __name__ == "__main__" and not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "models.deepseek_v4_1_flash_lowlat"


import pypto.language as pl
import pypto.language.distributed as pld
import torch
from pypto.runtime import pto_isa_include_dir

from .comm_mesh import MESH_SIGNAL_ROWS, MESH_WINDOW_ROWS, all_reduce_mesh_hc_post_collapse, clear_mesh_signals
from .config import (
    FLASH as M,
)
from .config import (
    COMPRESSED_CACHE_BYTES,
    DSPARK_INCLUDE_DIR,
    HAS_OUTER_CALENDAR_HASH,
    DSPARK_SPEC_TOKENS,
    LOCAL_H,
    LOCAL_O_GROUPS,
    LOCAL_O_WIDTH,
    T_PAD,
    TP_SIZE,
    WINDOW_CACHE_BYTES,
)
from .gemm import golden_mxfp8_linear_grouped_sum, mx_projection_tile
from .qkv_proj_rope import golden_rope_interleave
from .quant import unpack_fp8_nz, unstack_mx_b_banks
from .sparse_attention import (
    SPARSE_COMPACT_PARTIAL_STRIDE,
    SPARSE_COMPACT_STAT_OFFSET,
    WINDOW_KEYS,
    gather_sparse_attention_partials,
)

# model config
D = M.hidden_size
HEAD_DIM = M.head_dim
ROPE_DIM = M.qk_rope_head_dim
O_LORA = M.o_lora_rank
O_GROUP_IN = M.num_attention_heads * M.head_dim // M.o_groups
HC_MULT = M.hc_mult
INDEX_TOPK = M.index_topk

# tiling
MEGA_O_PROJ_TP8 = (
    TP_SIZE == 8 and LOCAL_H == 8 and LOCAL_O_GROUPS == 1 and O_LORA == 1024 and D == 5120
    and T_PAD == 16 and HEAD_DIM == 512 and ROPE_DIM == 64 and O_GROUP_IN == 4096
)
MEGA_O_PROJ_FUSE_OB = 1
MEGA_ATTN_TP8 = MEGA_O_PROJ_TP8 and WINDOW_KEYS == 128 and INDEX_TOPK == 512
MEGA_ATTN_KEYS = INDEX_TOPK if MEGA_ATTN_TP8 else -1
MEGA_ATTN_PRELOAD_MODE = 2  # 1 preloads high O-B panels during gather, 2 defers them to merge.
O_OUT_TILE = 160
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


_MESH_REUSE_SOURCE = Path(__file__).parent / "kernels" / "mega_mesh_reuse_attn_tp8.cpp"
MESH_REUSE_WORKSPACE_BYTES = 1080832 if DSPARK_SPEC_TOKENS == 5 else 1249792


@pl.jit.extern(core_type="mixed", aic_source=_MESH_REUSE_SOURCE, aiv_source=_MESH_REUSE_SOURCE,
               include_dirs=(pto_isa_include_dir(), DSPARK_INCLUDE_DIR), dual_aiv_dispatch=True)
def mega_mesh_reuse_attn_tp8(
    attention_hidden: pl.Tensor,
    moe_hc_mix: pl.Tensor,
    attn_norm_weight: pl.Tensor,
    hc_attn_fn: pl.Tensor,
    hc_attn_scale: pl.Tensor,
    hc_attn_base: pl.Tensor,
    wq_a: pl.Tensor,
    wq_a_scale: pl.Tensor,
    q_norm_weight: pl.Tensor,
    wq_b: pl.Tensor,
    wq_b_scale: pl.Tensor,
    wkv: pl.Tensor,
    wkv_scale: pl.Tensor,
    kv_norm_weight: pl.Tensor,
    attn_sink: pl.Tensor,
    wo_a: pl.Tensor,
    wo_a_scale: pl.Tensor,
    wo_b: pl.Tensor,
    wo_b_scale: pl.Tensor,
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    window_slots: pl.Tensor,
    window_indices: pl.Tensor,
    compressed_indices: pl.Tensor,
    compressed_cache: pl.Tensor,
    window_cache: pl.InOut[pl.Tensor],
    mesh_window: pl.InOut[pl.Tensor],
    mesh_signal: pl.InOut[pl.Tensor],
    x_hc: pl.InOut[pl.Tensor],
    partial_bf16: pl.InOut[pl.Tensor],
    attn_hc_mix: pl.Out[pl.Tensor],
    workspace: pl.Out[pl.Tensor],
    win_ctx: pl.Scalar[pl.INT64],
    sig_ctx: pl.Scalar[pl.INT64],
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    tokens: pl.Scalar[pl.INT32],
):
    """Reduce the previous MoE partial and run TP8 reuse attention through O-B."""
    ...


_PAIR_SOURCE = Path(__file__).parent / "kernels" / "mega_reuse_layer_tp8.cpp"


@pl.jit.extern(core_type="mixed", aic_source=_PAIR_SOURCE, aiv_source=_PAIR_SOURCE,
               include_dirs=(pto_isa_include_dir(), DSPARK_INCLUDE_DIR), dual_aiv_dispatch=True)
def mega_reuse_layer_tp8(
    attn_norm_weight: pl.Tensor,
    hc_attn_fn: pl.Tensor,
    hc_attn_scale: pl.Tensor,
    hc_attn_base: pl.Tensor,
    wq_a: pl.Tensor,
    wq_a_scale: pl.Tensor,
    q_norm_weight: pl.Tensor,
    wq_b: pl.Tensor,
    wq_b_scale: pl.Tensor,
    wkv: pl.Tensor,
    wkv_scale: pl.Tensor,
    kv_norm_weight: pl.Tensor,
    attn_sink: pl.Tensor,
    wo_a: pl.Tensor,
    wo_a_scale: pl.Tensor,
    wo_b: pl.Tensor,
    wo_b_scale: pl.Tensor,
    rope_cs: pl.Tensor,
    window_slots: pl.Tensor,
    window_indices: pl.Tensor,
    compressed_indices: pl.Tensor,
    compressed_cache: pl.Tensor,
    target_hidden: pl.InOut[pl.Tensor],
    attention_hidden: pl.InOut[pl.Tensor],
    moe_hc_mix: pl.InOut[pl.Tensor],
    window_cache: pl.InOut[pl.Tensor],
    mesh_window: pl.InOut[pl.Tensor],
    mesh_signal: pl.InOut[pl.Tensor],
    x_hc: pl.InOut[pl.Tensor],
    partial_bf16: pl.InOut[pl.Tensor],
    pre_mix: pl.InOut[pl.Tensor],
    workspace: pl.InOut[pl.Tensor],
    win_ctx: pl.Scalar[pl.INT64],
    sig_ctx: pl.Scalar[pl.INT64],
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    tokens: pl.Scalar[pl.INT32],
    attn_epoch: pl.Scalar[pl.INT32],
    slots: pl.Scalar[pl.INT32],
    layers: pl.Scalar[pl.INT32],
    banks: pl.Scalar[pl.INT32],
):
    """Run a source tail or reuse attention and the packed TP8 MoE for each layer."""
    ...


_MEGA_ATTN_SOURCE = Path(__file__).parent / "kernels" / "mega_attn_tp8.cpp"
_MEGA_O_SOURCE = Path(__file__).parent / "kernels" / "mega_o_proj_tp8.cpp"


@pl.jit.extern(core_type="mixed", aic_source=_MEGA_ATTN_SOURCE, aiv_source=_MEGA_ATTN_SOURCE,
               include_dirs=(pto_isa_include_dir(), DSPARK_INCLUDE_DIR), dual_aiv_dispatch=True)
def _mega_attn_o_ab_tp8(
    query: pl.Tensor,
    window: pl.Tensor,
    compressed: pl.Tensor,
    window_indices: pl.Tensor,
    compressed_indices: pl.Tensor,
    attn_sink: pl.Tensor,
    cosine: pl.Tensor,
    sine: pl.Tensor,
    wo_a: pl.Tensor,
    wo_a_scale: pl.Tensor,
    wo_b: pl.Tensor,
    wo_b_scale: pl.Tensor,
    split_partials: pl.Out[pl.Tensor],
    payload: pl.Out[pl.Tensor],
    scales: pl.Out[pl.Tensor],
    quant: pl.Out[pl.Tensor],
    scales_b: pl.Out[pl.Tensor],
    partial: pl.Out[pl.Tensor],
    num_tokens: pl.Scalar[pl.INT32],
    preload_mode: pl.Scalar[pl.INT32],
):
    """Gather five attention partitions, merge, inverse-rotate and project a TP8 shard."""
    ...


@pl.jit.extern(core_type="mixed", aic_source=_MEGA_O_SOURCE, aiv_source=_MEGA_O_SOURCE,
               include_dirs=(pto_isa_include_dir(),), dual_aiv_dispatch=True)
def _mega_merge_o_ab_tp8(
    split_partials: pl.Tensor,
    attn_sink: pl.Tensor,
    cosine: pl.Tensor,
    sine: pl.Tensor,
    wo_a: pl.Tensor,
    wo_a_scale: pl.Tensor,
    wo_b: pl.Tensor,
    wo_b_scale: pl.Tensor,
    payload: pl.Out[pl.Tensor],
    scales: pl.Out[pl.Tensor],
    quant: pl.Out[pl.Tensor],
    scales_b: pl.Out[pl.Tensor],
    partial: pl.Out[pl.Tensor],
    num_tokens: pl.Scalar[pl.INT32],
    fuse_ob: pl.Scalar[pl.INT32],
):
    """Merge five attention partitions, inverse-rotate and project a TP8 shard."""
    ...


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
    skip_mesh: pl.constexpr = False,
    out_partial: pl.Tensor = None,
    out_post_mix: pl.Tensor = None,
    out_residual_mix: pl.Tensor = None,
):
    payload = pl.create_tensor([LOCAL_O_GROUPS * T_PAD, O_GROUP_IN], dtype=pl.FP8E4M3FN)
    scales = pl.create_tensor([LOCAL_O_GROUPS, T_PAD * (O_GROUP_IN // 32)], dtype=pl.FP8E8M0)
    _inverse_rope_quant(attended, cosine, sine, num_tokens, payload, scales)
    scales_b = pl.create_tensor([1, T_PAD * (LOCAL_O_WIDTH // 32)], dtype=pl.FP8E8M0)
    return _project_hc_post(
        payload, scales, wo_a, wo_a_scale, wo_b, wo_b_scale, residual, post_mix, residual_mix, output,
        mesh_window, mesh_signal, rank, epoch, rows, pre_mix, collapsed, sq_partials, active_only, scales_b,
        skip_mesh=skip_mesh, out_partial=out_partial, out_post_mix=out_post_mix, out_residual_mix=out_residual_mix,
    )


@pl.jit.inline(auto_scope=False)
def mega_sparse_attn_o_proj_hc_post(
    query: pl.Tensor, window_indices: pl.Tensor, window: pl.Tensor,
    compressed_indices: pl.Tensor, compressed: pl.Tensor, attn_sink: pl.Tensor, attended: pl.Tensor,
    wo_a: pl.Tensor, wo_a_scale: pl.Tensor, wo_b: pl.Tensor, wo_b_scale: pl.Tensor,
    cosine: pl.Tensor, sine: pl.Tensor, residual: pl.Tensor, post_mix: pl.Tensor, residual_mix: pl.Tensor,
    output: pl.Tensor, num_tokens: pl.Scalar[pl.INT32],
    mesh_window: pld.DistributedTensor, mesh_signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32], rows: pl.constexpr,
    pre_mix: pl.Tensor, collapsed: pl.Tensor, sq_partials: pl.Tensor, active_only: pl.constexpr,
    compressed_keys: pl.constexpr,
    skip_mesh: pl.constexpr = False,
    out_partial: pl.Tensor = None,
    out_post_mix: pl.Tensor = None,
    out_residual_mix: pl.Tensor = None,
):
    workers = pl.system.available_cluster_count()
    use_mega = pl.cast(0, pl.INT32)
    if compressed_keys == MEGA_ATTN_KEYS:
        if num_tokens > 0 and num_tokens <= 8 and workers == 32:
            use_mega = pl.cast(1, pl.INT32)
        # Keep the inspection buffer live across the runtime branch.
        partials_rows = pl.max(1, num_tokens * 5 * use_mega)
        split_partials = pl.create_tensor([partials_rows, SPARSE_COMPACT_PARTIAL_STRIDE], dtype=pl.FP32)
        use_split = use_mega
        if use_mega == 0:
            gather_sparse_attention_partials(
                query, window_indices, window, compressed_indices, compressed,
                attn_sink, attended, num_tokens, compressed_keys=compressed_keys,
            )
    else:
        use_split, split_partials = gather_sparse_attention_partials(
            query, window_indices, window, compressed_indices, compressed,
            attn_sink, attended, num_tokens, compressed_keys=compressed_keys,
        )

    scales_b = pl.create_tensor([1, T_PAD * (LOCAL_O_WIDTH // 32)], dtype=pl.FP8E8M0)
    if use_mega != 0:
        payload = pl.create_tensor([T_PAD, O_GROUP_IN], dtype=pl.FP8E4M3FN)
        scales = pl.create_tensor([1, T_PAD * (O_GROUP_IN // 32)], dtype=pl.FP8E8M0)
        quant = pl.create_tensor([T_PAD, LOCAL_O_WIDTH], dtype=pl.FP8E4M3FN)
        if skip_mesh:
            partial = out_partial
        else:
            partial = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
        with pl.spmd(workers, name_hint="mega_attn_o_ab", sync_start=True, allow_early_resolve=True):
            _mega_attn_o_ab_tp8(
                query, window, compressed, window_indices, compressed_indices, attn_sink,
                cosine, sine, wo_a, wo_a_scale, wo_b, wo_b_scale,
                split_partials, payload, scales, quant, scales_b, partial,
                num_tokens, pl.cast(MEGA_ATTN_PRELOAD_MODE, pl.INT32),
            )
        if not skip_mesh:
            all_reduce_mesh_hc_post_collapse(
                partial, residual, post_mix, residual_mix, output, mesh_window, mesh_signal, rank, epoch, rows,
                pre_mix, collapsed, sq_partials, active_only, collapse=active_only,
            )
    else:
        o_proj_hc_post_partials(
            attended, wo_a, wo_a_scale, wo_b, wo_b_scale, cosine, sine,
            residual, post_mix, residual_mix, output, num_tokens,
            mesh_window, mesh_signal, rank, epoch, rows,
            pre_mix, collapsed, sq_partials, active_only,
            split_partials, attn_sink, use_split, scales_b, split_parts=(WINDOW_KEYS + compressed_keys) // 128,
            skip_mesh=skip_mesh, out_partial=out_partial, out_post_mix=out_post_mix, out_residual_mix=out_residual_mix,
        )
    return output, scales_b, use_split, split_partials


@pl.jit.inline(auto_scope=False)
def o_proj_hc_post_partials(
    attended: pl.Tensor, wo_a: pl.Tensor, wo_a_scale: pl.Tensor, wo_b: pl.Tensor, wo_b_scale: pl.Tensor,
    cosine: pl.Tensor, sine: pl.Tensor, residual: pl.Tensor, post_mix: pl.Tensor, residual_mix: pl.Tensor,
    output: pl.Tensor, num_tokens: pl.Scalar[pl.INT32],
    mesh_window: pld.DistributedTensor, mesh_signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32], rows: pl.constexpr,
    pre_mix: pl.Tensor, collapsed: pl.Tensor, sq_partials: pl.Tensor, active_only: pl.constexpr,
    split_partials: pl.Tensor, attn_sink: pl.Tensor, use_split: pl.Scalar[pl.INT32],
    scales_b: pl.Tensor, split_parts: pl.constexpr,
    skip_mesh: pl.constexpr = False,
    out_partial: pl.Tensor = None,
    out_post_mix: pl.Tensor = None,
    out_residual_mix: pl.Tensor = None,
):
    payload = pl.create_tensor([LOCAL_O_GROUPS * T_PAD, O_GROUP_IN], dtype=pl.FP8E4M3FN)
    scales = pl.create_tensor([LOCAL_O_GROUPS, T_PAD * (O_GROUP_IN // 32)], dtype=pl.FP8E8M0)
    if MEGA_O_PROJ_TP8 and split_parts == 5:
        if use_split != 0:
            quant = pl.create_tensor([T_PAD, LOCAL_O_WIDTH], dtype=pl.FP8E4M3FN)
            if skip_mesh:
                partial = out_partial
            else:
                partial = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
            workers = pl.system.available_cluster_count()
            with pl.spmd(workers, name_hint="mega_merge_o_ab", sync_start=True, allow_early_resolve=True):
                _mega_merge_o_ab_tp8(
                    split_partials, attn_sink, cosine, sine,
                    wo_a, wo_a_scale, wo_b, wo_b_scale,
                    payload, scales, quant, scales_b, partial,
                    num_tokens, pl.cast(MEGA_O_PROJ_FUSE_OB, pl.INT32),
                )
            if MEGA_O_PROJ_FUSE_OB == 0:
                _proj_o_b(quant, scales_b, wo_b, wo_b_scale, partial)
            if not skip_mesh:
                all_reduce_mesh_hc_post_collapse(
                    partial, residual, post_mix, residual_mix, output, mesh_window, mesh_signal, rank, epoch, rows,
                    pre_mix, collapsed, sq_partials, active_only, collapse=active_only,
                )
        else:
            _inverse_rope_quant(attended, cosine, sine, num_tokens, payload, scales)
            _project_hc_post(
                payload, scales, wo_a, wo_a_scale, wo_b, wo_b_scale, residual, post_mix, residual_mix, output,
                mesh_window, mesh_signal, rank, epoch, rows, pre_mix, collapsed, sq_partials, active_only, scales_b,
                skip_mesh=skip_mesh, out_partial=out_partial, out_post_mix=out_post_mix, out_residual_mix=out_residual_mix,
            )
    else:
        if use_split != 0:
            strips = LOCAL_H * MERGE_STRIPS_PER_HEAD
            for worker in pl.spmd(strips, name_hint="merge_inv_rope_quant", allow_early_resolve=True):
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
        _project_hc_post(
            payload, scales, wo_a, wo_a_scale, wo_b, wo_b_scale, residual, post_mix, residual_mix, output,
            mesh_window, mesh_signal, rank, epoch, rows, pre_mix, collapsed, sq_partials, active_only, scales_b,
            skip_mesh=skip_mesh, out_partial=out_partial, out_post_mix=out_post_mix, out_residual_mix=out_residual_mix,
        )
    return output, scales_b


@pl.jit.inline(auto_scope=False)
def _project_hc_post(
    payload: pl.Tensor, scales: pl.Tensor, wo_a: pl.Tensor, wo_a_scale: pl.Tensor, wo_b: pl.Tensor, wo_b_scale: pl.Tensor,
    residual: pl.Tensor, post_mix: pl.Tensor, residual_mix: pl.Tensor, output: pl.Tensor,
    mesh_window: pld.DistributedTensor, mesh_signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32], rows: pl.constexpr,
    pre_mix: pl.Tensor, collapsed: pl.Tensor, sq_partials: pl.Tensor, active_only: pl.constexpr,
    scales_b: pl.Tensor,
    skip_mesh: pl.constexpr = False,
    out_partial: pl.Tensor = None,
    out_post_mix: pl.Tensor = None,
    out_residual_mix: pl.Tensor = None,
):
    quant = pl.create_tensor([T_PAD, LOCAL_O_WIDTH], dtype=pl.FP8E4M3FN)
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

    if skip_mesh:
        partial = out_partial
    else:
        partial = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
    _proj_o_b(quant, scales_b, wo_b, wo_b_scale, partial)
    if not skip_mesh:
        all_reduce_mesh_hc_post_collapse(
            partial, residual, post_mix, residual_mix, output, mesh_window, mesh_signal, rank, epoch, rows,
            pre_mix, collapsed, sq_partials, active_only, collapse=active_only,
        )
    return output, scales_b


@pl.jit.inline(auto_scope=False)
def _proj_o_b(quant: pl.Tensor, scales_b: pl.Tensor, wo_b: pl.Tensor, wo_b_scale: pl.Tensor, partial: pl.Tensor):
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
    if HAS_OUTER_CALENDAR_HASH:
        pl.system.set_outer_calendar_hash(num_tokens)
    attended = pl.create_tensor([T_PAD, LOCAL_H * HEAD_DIM], dtype=pl.BF16)
    output, scales, use_split, partials = mega_sparse_attn_o_proj_hc_post(
        query, window_ids, window, compressed_ids, compressed, sink, attended,
        wa, sa, wb, sb, cos, sin,
        residual, post, comb, output, num_tokens,
        mesh_window, mesh_signal, rank, 1, TEST_TOKENS,
        post, attended, comb, active_only=False, compressed_keys=INDEX_TOPK, skip_mesh=False,
        out_partial=attended, out_post_mix=post, out_residual_mix=comb,
    )
    if use_split != 0:
        strips = LOCAL_H * MERGE_STRIPS_PER_HEAD
        inspect_workers = pl.min(strips, pl.system.available_aiv_count())
        for worker in pl.spmd(inspect_workers, name_hint="inspect_merged_attention"):
            for index in pl.range(worker, strips, pl.tile.get_block_num()):
                head = index // MERGE_STRIPS_PER_HEAD
                col = index % MERGE_STRIPS_PER_HEAD * MERGE_STRIP_COLS
                strip = _merge_split_partials_strip(partials, sink, head, col, num_tokens, 5)
                pl.store(strip, [0, head * HEAD_DIM + col], merged)
    else:
        for head in pl.spmd(LOCAL_H, name_hint="inspect_whole_attention"):
            tile = pl.load(attended, [0, head * HEAD_DIM], [T_PAD, HEAD_DIM], valid_shape=[num_tokens, HEAD_DIM])
            pl.store(pl.fillpad(tile, pad_value=pl.PadValue.zero), [0, head * HEAD_DIM], merged)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="inspect_latent_scales"):
        latent_scales[:, :] = scales[:, :]
    anchor = pl.reshape(output, [T_PAD * HC_MULT * D])
    clear_mesh_signals(anchor, mesh_signal, MESH_SIGNAL_ROWS)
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
    mesh_signal_buf = pld.alloc_window_buffer([MESH_SIGNAL_ROWS, 32], dtype=pl.INT32)
    for rank in pl.range(TP_SIZE):
        mesh_window = pld.window(mesh_window_buf, [MESH_WINDOW_ROWS, D], dtype=pl.BF16)
        mesh_signal = pld.window(mesh_signal_buf, [MESH_SIGNAL_ROWS, 32], dtype=pl.INT32)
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
    sink = torch.linspace(-0.75, 0.75, TP_SIZE * LOCAL_H).reshape(TP_SIZE, LOCAL_H)
    initial = dict(query=query, sink=sink, window=window, compressed=compressed, window_ids=indices[:, 0].contiguous(),
                   compressed_ids=indices[:, 1:].flatten(1).contiguous(), cos=cos, sin=sin,
                   residual=torch.randn, post=torch.rand, comb=torch.rand)
    initial["sa"] = lambda: small_scale((TP_SIZE, LOCAL_O_GROUPS * O_GROUP_IN // 32, O_LORA))
    initial["sb"] = lambda: small_scale((TP_SIZE, LOCAL_O_WIDTH // 32, D))
    initial["wa"] = lambda: small_fp8((TP_SIZE, LOCAL_O_GROUPS * O_GROUP_IN, O_LORA))
    initial["wb"] = lambda: small_fp8((TP_SIZE, LOCAL_O_WIDTH, D))
    return operator_specs(projection_test, initial)


def validate():
    from .validation import exact_fp8_bytes, run_operator

    run_operator(projection_test, build_tensor_specs, golden_projection, rtol=0.012, atol=0.012,
                 compare_fn={"latent_scales": exact_fp8_bytes})


if __name__ == "__main__":
    validate()
