# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# devices: 1
"""DeepSeek-V4 hc_pre -- hyper-connection pre-mix, unified over decode and prefill."""


from math import gcd

import pypto.language as pl

from config import FLASH as M, DECODE_BATCH, DECODE_SEQ, TP, PREFILL_BATCH, PREFILL_SEQ, MOE_TOKENS
from rmsnorm import rms_norm_apply, rms_norm_inverse


# Dynamic shape variables.
T_DYN = pl.dynamic("T_DYN")  # T = B * S
HC_LINEAR_T_DYN = pl.dynamic("HC_LINEAR_T_DYN")
HC_SPLIT_T_DYN = pl.dynamic("HC_SPLIT_T_DYN")
HC_MIX_T_DYN = pl.dynamic("HC_MIX_T_DYN")

# model config
D = M.hidden_size
HC_MULT = M.hc_mult
MIX_HC = M.mix_hc
HC_DIM = M.hc_dim
HC_DIM_INV = 1.0 / HC_DIM
HC_SINKHORN_ITER = M.hc_sinkhorn_iters
HC_EPS = M.hc_eps
NORM_EPS = M.rms_norm_eps

# tiling
MIX_PAD = 32  # mix_hc (24) padded to a 32-wide cube N / vector row
HC_PAD = 8  # hc (4) padded for 32B-aligned vector ops
T_TILE = 8  # other values miscompare
LINEAR_T_TILE = 64  # cube matmul rows must align to 16 rows
COMB_T_TILE = 8
PREFILL_COMB_T_TILE = 32
PRE_POST_WORKERS = 16
MIX_NORM_WORKERS = 48
RMS_K_TILE = 512
LINEAR_K_TILE = 256
D_TILE = 256
D_SPMD = gcd(1024 if MOE_TOKENS <= 8 else 4096, D)
LINEAR_OK = 4
LINEAR_K_PER_SPLIT = HC_DIM // LINEAR_OK
LINEAR_WORKERS = 16  # bounded hc_pre_linear workers

# pre0..pre3 / row0..row3 are hand-unrolled over the hc lanes.
assert HC_MULT == 4, f"hc_pre is specialized to HC_MULT == 4, got {HC_MULT}"


@pl.jit.inline
def _hc_pre_statistics(
    x: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    hc_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    LINEAR_T_TILE: pl.constexpr,
):
    """Compute HC input inverse RMS and split-K linear partials."""
    t_dim = pl.tensor.dim(x, 0)
    token_tiles = (t_dim + T_TILE - 1) // T_TILE
    t_linear = ((t_dim + LINEAR_T_TILE - 1) // LINEAR_T_TILE) * LINEAR_T_TILE  # pad t_dim up to whole 16-row cube tiles
    x_flat = pl.reshape(x, [t_dim, HC_DIM])

    inv_rms = pl.create_tensor([t_linear, 1], dtype=pl.FP32)

    # rms: full-K sum-of-squares per token-tile -> inv_rms.
    for t in pl.spmd(token_tiles, name_hint="hc_pre_rms", allow_early_resolve=True):
        t0 = t * T_TILE
        valid_rows = pl.min(T_TILE, t_dim - t0)
        sq_sum = pl.full([1, T_TILE], dtype=pl.FP32, value=0.0)
        for kb in pl.pipeline(HC_DIM // RMS_K_TILE, stage=4):
            k0 = kb * RMS_K_TILE
            if valid_rows == T_TILE:
                x_chunk_full = x_flat[t0:t0 + T_TILE, k0:k0 + RMS_K_TILE]
                x_sq_full = pl.mul(x_chunk_full, x_chunk_full)
                x_sq_row_full = pl.reshape(pl.row_sum(x_sq_full), [1, T_TILE])
                sq_sum = pl.add(sq_sum, x_sq_row_full)
            else:
                x_chunk_tail = pl.slice(x_flat, [T_TILE, RMS_K_TILE], [t0, k0], valid_shape=[valid_rows, RMS_K_TILE])
                x_sq_tail = pl.mul(x_chunk_tail, x_chunk_tail)
                x_sq_row_tail = pl.reshape(pl.row_sum(x_sq_tail), [1, T_TILE])
                sq_sum = pl.add(sq_sum, x_sq_row_tail)
        sq_mean = pl.add(pl.mul(sq_sum, HC_DIM_INV), NORM_EPS)
        inv = pl.reshape(pl.rsqrt(sq_mean, high_precision=True), [T_TILE, 1])
        inv_rms[t0:t0 + T_TILE, 0:1] = inv

    # linear: split-K matmul -> per-split partials. The t_dim..t_linear pad rows are
    # zero-filled by valid_shape, never materialized.
    mixes_partials = pl.create_tensor([LINEAR_OK * t_linear, MIX_PAD], dtype=pl.FP32)
    linear_units = (t_linear // LINEAR_T_TILE) * LINEAR_OK
    linear_workers = pl.min(linear_units, LINEAR_WORKERS)
    for linear_worker in pl.spmd(linear_workers, name_hint="hc_pre_linear", allow_early_resolve=True):
        for task in pl.range(linear_worker, linear_units, linear_workers):
            t0 = (task // LINEAR_OK) * LINEAR_T_TILE
            linear_split = task % LINEAR_OK
            k_base = linear_split * LINEAR_K_PER_SPLIT
            t_rows = pl.min(LINEAR_T_TILE, t_dim - t0)  # last row-block spills past t_dim; valid_shape zero-fills the tail
            # Peel the first K tile: pl.matmul stamps the accumulator compact, so mad
            # may write t_rows < LINEAR_T_TILE at the narrowed pitch. A create_tensor
            # accumulator plus init_cond stays uncompact and fails AccCompactValid now
            # that LINEAR_T_TILE spans several 16-row fractals.
            x_linear_first = pl.slice(x_flat, [LINEAR_T_TILE, LINEAR_K_TILE], [t0, k_base], valid_shape=[t_rows, LINEAR_K_TILE])
            w_first = pl.slice(hc_fn, [MIX_PAD, LINEAR_K_TILE], [0, k_base], valid_shape=[MIX_HC, LINEAR_K_TILE])
            acc = pl.matmul(x_linear_first, w_first, b_trans=True, out_dtype=pl.FP32)
            for kb in pl.pipeline(1, LINEAR_K_PER_SPLIT // LINEAR_K_TILE, stage=2):
                k0 = k_base + kb * LINEAR_K_TILE
                x_linear_chunk = pl.slice(x_flat, [LINEAR_T_TILE, LINEAR_K_TILE], [t0, k0], valid_shape=[t_rows, LINEAR_K_TILE])
                w_chunk = pl.slice(hc_fn, [MIX_PAD, LINEAR_K_TILE], [0, k0], valid_shape=[MIX_HC, LINEAR_K_TILE])
                acc = pl.matmul_acc(acc, x_linear_chunk, w_chunk, b_trans=True)
            partial_row0 = linear_split * t_linear + t0
            mixes_partials[partial_row0 : partial_row0 + LINEAR_T_TILE, 0:MIX_PAD] = acc
    return inv_rms, mixes_partials


@pl.jit.inline(auto_scope=False)
def _hc_pre_gate_values(
    mixes_partials: pl.Tensor[[HC_SPLIT_T_DYN, MIX_PAD], pl.FP32],
    inv_rms: pl.Tensor[[HC_LINEAR_T_DYN, 1], pl.FP32],
    hc_base: pl.Tensor[[MIX_HC], pl.FP32],
    t0: pl.Scalar[pl.INDEX],
    t_linear: pl.Scalar[pl.INDEX],
    scale0: pl.Scalar[pl.FP32],
    scale1: pl.Scalar[pl.FP32],
):
    """Reduce split-K partials and compute one eight-row HC gate tile."""
    mix_cols_i32 = pl.tile.arange(HC_MULT, [1, HC_PAD], dtype=pl.INT32)
    mix_cols_f32 = pl.cast(mix_cols_i32, target_type=pl.FP32)
    mix_ones = pl.tile.full([T_TILE, HC_PAD], dtype=pl.FP32, value=1.0)
    mix_grid = pl.col_expand_mul(mix_ones, mix_cols_f32)
    mix_rows_i32 = pl.tile.arange(0, [1, T_TILE], dtype=pl.INT32)
    mix_rows_f32 = pl.cast(mix_rows_i32, target_type=pl.FP32)
    mix_row_offsets = pl.reshape(pl.mul(mix_rows_f32, MIX_PAD), [T_TILE, 1])
    mix_indices = pl.cast(pl.row_expand_add(mix_grid, mix_row_offsets), target_type=pl.INT32)
    mix_gather_tmp = pl.create_tile([T_TILE, HC_PAD], dtype=pl.INT32, target_memory=pl.MemorySpace.Vec)
    mixes_total = pl.load(mixes_partials, [t0, 0], [T_TILE, MIX_PAD], target_memory=pl.MemorySpace.Vec)
    for linear_split in pl.unroll(1, LINEAR_OK):
        partial_t0 = linear_split * t_linear + t0
        partial_tile = pl.load(mixes_partials, [partial_t0, 0], [T_TILE, MIX_PAD], target_memory=pl.MemorySpace.Vec)
        mixes_total = pl.add(mixes_total, partial_tile)
    pre_mix = pl.tile.slice(mixes_total, [T_TILE, HC_PAD], [0, 0])
    post_mix = pl.tile.gather(mixes_total, mix_indices, mix_gather_tmp)
    inv_col = pl.load(inv_rms, [t0, 0], [T_TILE, 1], target_memory=pl.MemorySpace.Vec)
    pre_base_vec = pl.load(hc_base, [0], [HC_PAD], target_memory=pl.MemorySpace.Vec)
    pre_base = pl.reshape(pre_base_vec, [1, HC_PAD])
    pre_scaled = pl.mul(pl.row_expand_mul(pre_mix, inv_col), scale0)
    pre_logits = pl.add(pre_scaled, pl.col_expand(pre_scaled, pre_base))
    pre_sig = pl.recip(pl.add(pl.exp(pl.neg(pre_logits)), 1.0))
    pre_val = pl.add(pre_sig, HC_EPS)
    post_base_vec = pl.load(hc_base, [HC_MULT], [HC_PAD], target_memory=pl.MemorySpace.Vec)
    post_base = pl.reshape(post_base_vec, [1, HC_PAD])
    post_scaled = pl.mul(pl.row_expand_mul(post_mix, inv_col), scale1)
    post_logits = pl.add(post_scaled, pl.col_expand(post_scaled, post_base))
    post_sig = pl.recip(pl.add(pl.exp(pl.neg(post_logits)), 1.0))
    post_pad = pl.mul(post_sig, 2.0)
    return pre_val, post_pad, mixes_total


@pl.jit.inline
def _hc_pre_gates(
    x: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    hc_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_scale: pl.Tensor[[3], pl.FP32],
    hc_base: pl.Tensor[[MIX_HC], pl.FP32],
    pre_val_store: pl.Tensor[[T_DYN, HC_PAD], pl.FP32],
    post: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    comb: pl.Tensor[[T_DYN, HC_MULT * HC_MULT], pl.FP32],
    row_recip: pl.Scalar[pl.BOOL],
    LINEAR_T_TILE: pl.constexpr,
    COMB_T_TILE: pl.constexpr,
):
    """Compute pre/post gates and Sinkhorn combinations with padded linear intermediates."""
    t_dim = pl.tensor.dim(x, 0)
    token_tiles = (t_dim + T_TILE - 1) // T_TILE
    t_linear = ((t_dim + LINEAR_T_TILE - 1) // LINEAR_T_TILE) * LINEAR_T_TILE
    inv_rms, mixes_partials = _hc_pre_statistics(x, hc_fn, LINEAR_T_TILE=LINEAR_T_TILE)
    scale0 = pl.read(hc_scale, [0])
    scale1 = pl.read(hc_scale, [1])
    scale2 = pl.read(hc_scale, [2])

    mixes_raw = pl.create_tensor([t_linear, MIX_PAD], dtype=pl.FP32)

    # split_pre_post: inv_rms-scaled pre gate -> pre_val_store (for mix_x), post gate -> post.
    # Both compute at HC_PAD width; post narrows to HC_MULT via a valid-shape slice (an 8-wide
    # 32B tile, 4 cols valid -- a bare 4-wide slice allocs a 16B tile ptoas rejects). comb gate
    # lives in comb_sinkhorn.
    # Tile-disjoint staging for row-wise gate publication.
    post_tail_store = pl.create_tensor([token_tiles * T_TILE, HC_PAD], dtype=pl.FP32)
    for ob_worker in pl.spmd(pl.min(token_tiles, PRE_POST_WORKERS), name_hint="split_pre_post", allow_early_resolve=True):
        for ob in pl.range(ob_worker, token_tiles, pl.min(token_tiles, PRE_POST_WORKERS)):
            t0 = ob * T_TILE
            valid_rows = pl.min(T_TILE, t_dim - t0)
            pre_val, post_pad, mixes_total = _hc_pre_gate_values(
                mixes_partials, inv_rms, hc_base, t0, t_linear, scale0, scale1,
            )
            pl.store(mixes_total, [t0, 0], mixes_raw)
            pl.store(pre_val, [t0, 0], pre_val_store)
            if MOE_TOKENS <= 8:
                pl.store(post_pad, [t0, 0], post_tail_store)
                for post_row in pl.range(valid_rows):
                    post_value = pl.load(post_tail_store, [t0 + post_row, 0], [1, HC_PAD], valid_shape=[1, HC_MULT])
                    pl.store(post_value, [t0 + post_row, 0], post)

            else:
                if pl.tensor.dim(post, 0) < T_TILE:
                    pl.store(post_pad, [t0, 0], post_tail_store)
                    for post_row in pl.range(valid_rows):
                        post_value = pl.load(post_tail_store, [t0 + post_row, 0], [1, HC_PAD], valid_shape=[1, HC_MULT])
                        pl.store(post_value, [t0 + post_row, 0], post)
                else:
                    if valid_rows == T_TILE:
                        post_full_tile = pl.set_validshape(post_pad, T_TILE, HC_MULT)
                        pl.store(post_full_tile, [t0, 0], post)
                    else:
                        pl.store(post_pad, [t0, 0], post_tail_store)
                        post_tile = pl.load(post_tail_store, [t0, 0], [T_TILE, HC_PAD], valid_shape=[valid_rows, HC_MULT], target_memory=pl.MemorySpace.Vec)
                        pl.store(post_tile, [t0, 0], post)

    _hc_pre_combinations(
        mixes_raw, inv_rms, hc_base, comb, t_dim, scale2, row_recip,
        COMB_T_TILE=COMB_T_TILE, REDUCE_PARTIALS=False,
    )
    return pre_val_store


@pl.jit.inline
def _hc_pre_combinations(
    mixes_raw: pl.Tensor[[HC_MIX_T_DYN, MIX_PAD], pl.FP32],
    inv_rms: pl.Tensor[[HC_LINEAR_T_DYN, 1], pl.FP32],
    hc_base: pl.Tensor[[MIX_HC], pl.FP32],
    comb: pl.Tensor[[T_DYN, HC_MULT * HC_MULT], pl.FP32],
    t_dim: pl.Scalar[pl.INDEX],
    scale2: pl.Scalar[pl.FP32],
    row_recip: pl.Scalar[pl.BOOL],
    COMB_T_TILE: pl.constexpr,
    REDUCE_PARTIALS: pl.constexpr,
):
    """Compute the HC comb softmax and Sinkhorn normalization."""
    t_linear = pl.tensor.dim(mixes_raw, 0) // LINEAR_OK
    token_tiles = (t_dim + COMB_T_TILE - 1) // COMB_T_TILE
    hc_base_2d = pl.reshape(hc_base, [1, MIX_HC])
    # comb_sinkhorn: comb gate from mixes_raw cols 8/12/16/20, softmax, then a
    # column-first 20-iteration Sinkhorn -> comb.
    comb_tail_store = pl.create_tensor([token_tiles * COMB_T_TILE, HC_PAD * HC_MULT], dtype=pl.FP32)
    for ob in pl.spmd(token_tiles, name_hint="comb_sinkhorn", allow_early_resolve=True):
        t0 = ob * COMB_T_TILE
        valid_rows = pl.min(COMB_T_TILE, t_dim - t0)
        inv_col_t = pl.load(inv_rms, [t0, 0], [COMB_T_TILE, 1], valid_shape=[valid_rows, 1], target_memory=pl.MemorySpace.Vec)
        comb_off = HC_MULT * 2
        if REDUCE_PARTIALS:
            mixes_total = pl.load(mixes_raw, [t0, 0], [COMB_T_TILE, MIX_PAD], target_memory=pl.MemorySpace.Vec)
            for linear_split in pl.unroll(1, LINEAR_OK):
                partial_t0 = linear_split * t_linear + t0
                partial_tile = pl.load(
                    mixes_raw, [partial_t0, 0], [COMB_T_TILE, MIX_PAD], target_memory=pl.MemorySpace.Vec,
                )
                mixes_total = pl.add(mixes_total, partial_tile)
            mix_g0 = pl.tile.slice(
                mixes_total, [COMB_T_TILE, HC_PAD], [0, comb_off], valid_shape=[valid_rows, HC_MULT],
            )
            mix_g2 = pl.tile.slice(
                mixes_total, [COMB_T_TILE, HC_PAD], [0, comb_off + 2 * HC_MULT], valid_shape=[valid_rows, HC_MULT],
            )
            # The odd groups start on a 16-byte boundary, so gather them into aligned tiles.
            odd_cols = pl.tile.arange(3 * HC_MULT, [1, HC_PAD], dtype=pl.INT32)
            odd_cols_f32 = pl.cast(odd_cols, target_type=pl.FP32)
            ones = pl.tile.full([COMB_T_TILE, HC_PAD], dtype=pl.FP32, value=1.0)
            odd_grid = pl.col_expand_mul(ones, odd_cols_f32)
            row_ids = pl.tile.arange(0, [1, COMB_T_TILE], dtype=pl.INT32)
            row_ids_f32 = pl.cast(row_ids, target_type=pl.FP32)
            row_offsets = pl.reshape(pl.mul(row_ids_f32, MIX_PAD), [COMB_T_TILE, 1])
            indices1_f32 = pl.row_expand_add(odd_grid, row_offsets)
            indices1 = pl.cast(indices1_f32, target_type=pl.INT32)
            indices3 = pl.cast(pl.add(indices1_f32, 2 * HC_MULT), target_type=pl.INT32)
            gather_tmp = pl.create_tile([COMB_T_TILE, HC_PAD], dtype=pl.INT32, target_memory=pl.MemorySpace.Vec)
            mix_g1 = pl.tile.gather(mixes_total, indices1, gather_tmp)
            mix_g3 = pl.tile.gather(mixes_total, indices3, gather_tmp)
            mix_g1 = pl.set_validshape(mix_g1, valid_rows, HC_MULT)
            mix_g3 = pl.set_validshape(mix_g3, valid_rows, HC_MULT)
        else:
            mix_g0 = pl.load(mixes_raw, [t0, comb_off + 0 * HC_MULT], [COMB_T_TILE, HC_PAD], valid_shape=[valid_rows, HC_MULT], target_memory=pl.MemorySpace.Vec)
            mix_g1 = pl.load(mixes_raw, [t0, comb_off + 1 * HC_MULT], [COMB_T_TILE, HC_PAD], valid_shape=[valid_rows, HC_MULT], target_memory=pl.MemorySpace.Vec)
            mix_g2 = pl.load(mixes_raw, [t0, comb_off + 2 * HC_MULT], [COMB_T_TILE, HC_PAD], valid_shape=[valid_rows, HC_MULT], target_memory=pl.MemorySpace.Vec)
            mix_g3 = pl.load(mixes_raw, [t0, comb_off + 3 * HC_MULT], [COMB_T_TILE, HC_PAD], valid_shape=[valid_rows, HC_MULT], target_memory=pl.MemorySpace.Vec)
        cb0 = pl.load(hc_base_2d, [0, comb_off + 0 * HC_MULT], [1, HC_PAD], valid_shape=[1, HC_MULT], target_memory=pl.MemorySpace.Vec)
        cb1 = pl.load(hc_base_2d, [0, comb_off + 1 * HC_MULT], [1, HC_PAD], valid_shape=[1, HC_MULT], target_memory=pl.MemorySpace.Vec)
        cb2 = pl.load(hc_base_2d, [0, comb_off + 2 * HC_MULT], [1, HC_PAD], valid_shape=[1, HC_MULT], target_memory=pl.MemorySpace.Vec)
        cb3 = pl.load(hc_base_2d, [0, comb_off + 3 * HC_MULT], [1, HC_PAD], valid_shape=[1, HC_MULT], target_memory=pl.MemorySpace.Vec)
        row0 = pl.add(pl.mul(pl.row_expand_mul(mix_g0, inv_col_t), scale2), pl.col_expand(mix_g0, cb0))
        row1 = pl.add(pl.mul(pl.row_expand_mul(mix_g1, inv_col_t), scale2), pl.col_expand(mix_g1, cb1))
        row2 = pl.add(pl.mul(pl.row_expand_mul(mix_g2, inv_col_t), scale2), pl.col_expand(mix_g2, cb2))
        row3 = pl.add(pl.mul(pl.row_expand_mul(mix_g3, inv_col_t), scale2), pl.col_expand(mix_g3, cb3))
        row0_p = pl.fillpad(row0, pad_value=pl.PadValue.min)
        row1_p = pl.fillpad(row1, pad_value=pl.PadValue.min)
        row2_p = pl.fillpad(row2, pad_value=pl.PadValue.min)
        row3_p = pl.fillpad(row3, pad_value=pl.PadValue.min)

        row_max_tmp = pl.create_tile([COMB_T_TILE, HC_PAD], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
        row_sum_tmp = pl.create_tile([COMB_T_TILE, HC_PAD], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
        row0_max = pl.row_max(row0_p, row_max_tmp)
        row1_max = pl.row_max(row1_p, row_max_tmp)
        row2_max = pl.row_max(row2_p, row_max_tmp)
        row3_max = pl.row_max(row3_p, row_max_tmp)
        row0_exp = pl.exp(pl.row_expand_sub(row0_p, row0_max))
        row1_exp = pl.exp(pl.row_expand_sub(row1_p, row1_max))
        row2_exp = pl.exp(pl.row_expand_sub(row2_p, row2_max))
        row3_exp = pl.exp(pl.row_expand_sub(row3_p, row3_max))
        row0_sum = pl.row_sum(row0_exp, row_sum_tmp)
        row1_sum = pl.row_sum(row1_exp, row_sum_tmp)
        row2_sum = pl.row_sum(row2_exp, row_sum_tmp)
        row3_sum = pl.row_sum(row3_exp, row_sum_tmp)
        if row_recip:
            row0_inv = pl.recip(row0_sum)
            row0_prob = pl.row_expand_mul(row0_exp, row0_inv)
            row0_soft = pl.add(row0_prob, HC_EPS)
            row1_inv = pl.recip(row1_sum)
            row1_prob = pl.row_expand_mul(row1_exp, row1_inv)
            row1_soft = pl.add(row1_prob, HC_EPS)
            row2_inv = pl.recip(row2_sum)
            row2_prob = pl.row_expand_mul(row2_exp, row2_inv)
            row2_soft = pl.add(row2_prob, HC_EPS)
            row3_inv = pl.recip(row3_sum)
            row3_prob = pl.row_expand_mul(row3_exp, row3_inv)
            row3_soft = pl.add(row3_prob, HC_EPS)
        else:
            row0_soft = pl.add(pl.row_expand_div(row0_exp, row0_sum), HC_EPS)
            row1_soft = pl.add(pl.row_expand_div(row1_exp, row1_sum), HC_EPS)
            row2_soft = pl.add(pl.row_expand_div(row2_exp, row2_sum), HC_EPS)
            row3_soft = pl.add(pl.row_expand_div(row3_exp, row3_sum), HC_EPS)

        row0_valid = pl.set_validshape(row0_soft, COMB_T_TILE, HC_MULT)
        row1_valid = pl.set_validshape(row1_soft, COMB_T_TILE, HC_MULT)
        row2_valid = pl.set_validshape(row2_soft, COMB_T_TILE, HC_MULT)
        row3_valid = pl.set_validshape(row3_soft, COMB_T_TILE, HC_MULT)
        row0_eff = pl.fillpad(row0_valid, pad_value=pl.PadValue.zero)
        row1_eff = pl.fillpad(row1_valid, pad_value=pl.PadValue.zero)
        row2_eff = pl.fillpad(row2_valid, pad_value=pl.PadValue.zero)
        row3_eff = pl.fillpad(row3_valid, pad_value=pl.PadValue.zero)

        col_sum = pl.add(pl.add(row0_eff, row1_eff), pl.add(row2_eff, row3_eff))
        col_sum = pl.add(col_sum, HC_EPS)
        row0_cur = pl.div(row0_eff, col_sum)
        row1_cur = pl.div(row1_eff, col_sum)
        row2_cur = pl.div(row2_eff, col_sum)
        row3_cur = pl.div(row3_eff, col_sum)

        if REDUCE_PARTIALS:
            row_sum_scratch = pl.create_tile([COMB_T_TILE * HC_MULT, HC_PAD], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
            packed = pl.create_tile([COMB_T_TILE * HC_MULT, HC_PAD], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
            ones = pl.tile.full([COMB_T_TILE, HC_PAD], dtype=pl.FP32, value=1.0)
            row0_dense = pl.mul(ones, row0_cur)
            packed = pl.tile.assemble(packed, row0_dense, [0 * COMB_T_TILE, 0])
            row1_dense = pl.mul(ones, row1_cur)
            packed = pl.tile.assemble(packed, row1_dense, [1 * COMB_T_TILE, 0])
            row2_dense = pl.mul(ones, row2_cur)
            packed = pl.tile.assemble(packed, row2_dense, [2 * COMB_T_TILE, 0])
            row3_dense = pl.mul(ones, row3_cur)
            packed = pl.tile.assemble(packed, row3_dense, [3 * COMB_T_TILE, 0])
            packed_matrices = pl.reshape(packed, [HC_MULT, COMB_T_TILE * HC_PAD])
            for _sk_it in pl.pipeline(HC_SINKHORN_ITER - 1, stage=2):
                stacked_rows = pl.reshape(packed_matrices, [COMB_T_TILE * HC_MULT, HC_PAD])
                row_sums = pl.add(pl.row_sum(stacked_rows, row_sum_scratch), HC_EPS)
                normalized = pl.row_expand_div(stacked_rows, row_sums)
                norm0 = pl.tile.slice(normalized, [COMB_T_TILE, HC_PAD], [0 * COMB_T_TILE, 0])
                norm1 = pl.tile.slice(normalized, [COMB_T_TILE, HC_PAD], [1 * COMB_T_TILE, 0])
                norm2 = pl.tile.slice(normalized, [COMB_T_TILE, HC_PAD], [2 * COMB_T_TILE, 0])
                norm3 = pl.tile.slice(normalized, [COMB_T_TILE, HC_PAD], [3 * COMB_T_TILE, 0])
                pair01 = pl.add(norm0, norm1)
                pair23 = pl.add(norm2, norm3)
                packed_column_sum = pl.add(pair01, pair23)
                packed_column_sum = pl.add(packed_column_sum, HC_EPS)
                denominator = pl.reshape(packed_column_sum, [1, COMB_T_TILE * HC_PAD])
                matrices = pl.reshape(normalized, [HC_MULT, COMB_T_TILE * HC_PAD])
                packed_matrices = pl.col_expand_div(matrices, denominator)
            packed_final = pl.reshape(packed_matrices, [COMB_T_TILE * HC_MULT, HC_PAD])
            row0_slice = pl.tile.slice(packed_final, [COMB_T_TILE, HC_PAD], [0 * COMB_T_TILE, 0])
            row0_cur = pl.mul(ones, row0_slice)
            row1_slice = pl.tile.slice(packed_final, [COMB_T_TILE, HC_PAD], [1 * COMB_T_TILE, 0])
            row1_cur = pl.mul(ones, row1_slice)
            row2_slice = pl.tile.slice(packed_final, [COMB_T_TILE, HC_PAD], [2 * COMB_T_TILE, 0])
            row2_cur = pl.mul(ones, row2_slice)
            row3_slice = pl.tile.slice(packed_final, [COMB_T_TILE, HC_PAD], [3 * COMB_T_TILE, 0])
            row3_cur = pl.mul(ones, row3_slice)
        else:
            row_sum_tmp_iter = pl.create_tile([COMB_T_TILE, HC_PAD], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
            for _sk_it in pl.pipeline(HC_SINKHORN_ITER - 1, stage=2):
                row0_rowsum = pl.add(pl.row_sum(row0_cur, row_sum_tmp_iter), HC_EPS)
                row1_rowsum = pl.add(pl.row_sum(row1_cur, row_sum_tmp_iter), HC_EPS)
                row2_rowsum = pl.add(pl.row_sum(row2_cur, row_sum_tmp_iter), HC_EPS)
                row3_rowsum = pl.add(pl.row_sum(row3_cur, row_sum_tmp_iter), HC_EPS)
                if row_recip:
                    row0_inv = pl.recip(row0_rowsum)
                    row0_norm = pl.row_expand_mul(row0_cur, row0_inv)
                    row1_inv = pl.recip(row1_rowsum)
                    row1_norm = pl.row_expand_mul(row1_cur, row1_inv)
                    row2_inv = pl.recip(row2_rowsum)
                    row2_norm = pl.row_expand_mul(row2_cur, row2_inv)
                    row3_inv = pl.recip(row3_rowsum)
                    row3_norm = pl.row_expand_mul(row3_cur, row3_inv)
                else:
                    row0_norm = pl.row_expand_div(row0_cur, row0_rowsum)
                    row1_norm = pl.row_expand_div(row1_cur, row1_rowsum)
                    row2_norm = pl.row_expand_div(row2_cur, row2_rowsum)
                    row3_norm = pl.row_expand_div(row3_cur, row3_rowsum)
                col_sum = pl.add(pl.add(row0_norm, row1_norm), pl.add(row2_norm, row3_norm))
                col_sum = pl.add(col_sum, HC_EPS)
                row0_cur = pl.div(row0_norm, col_sum)
                row1_cur = pl.div(row1_norm, col_sum)
                row2_cur = pl.div(row2_norm, col_sum)
                row3_cur = pl.div(row3_norm, col_sum)

        if MOE_TOKENS <= 8:
            pl.store(row0_cur, [t0, 0 * HC_PAD], comb_tail_store)
            pl.store(row1_cur, [t0, 1 * HC_PAD], comb_tail_store)
            pl.store(row2_cur, [t0, 2 * HC_PAD], comb_tail_store)
            pl.store(row3_cur, [t0, 3 * HC_PAD], comb_tail_store)
            for comb_row in pl.range(valid_rows):
                for hc_row in pl.unroll(HC_MULT):
                    comb_value = pl.load(comb_tail_store, [t0 + comb_row, hc_row * HC_PAD], [1, HC_PAD], valid_shape=[1, HC_MULT])
                    pl.store(comb_value, [t0 + comb_row, hc_row * HC_MULT], comb)

        else:
            if pl.tensor.dim(comb, 0) < COMB_T_TILE:
                pl.store(row0_cur, [t0, 0 * HC_PAD], comb_tail_store)
                pl.store(row1_cur, [t0, 1 * HC_PAD], comb_tail_store)
                pl.store(row2_cur, [t0, 2 * HC_PAD], comb_tail_store)
                pl.store(row3_cur, [t0, 3 * HC_PAD], comb_tail_store)
                for comb_row in pl.range(valid_rows):
                    for hc_row in pl.unroll(HC_MULT):
                        comb_value = pl.load(comb_tail_store, [t0 + comb_row, hc_row * HC_PAD], [1, HC_PAD], valid_shape=[1, HC_MULT])
                        pl.store(comb_value, [t0 + comb_row, hc_row * HC_MULT], comb)
            else:
                if valid_rows == COMB_T_TILE:
                    row0_out = pl.set_validshape(row0_cur, COMB_T_TILE, HC_MULT)
                    row1_out = pl.set_validshape(row1_cur, COMB_T_TILE, HC_MULT)
                    row2_out = pl.set_validshape(row2_cur, COMB_T_TILE, HC_MULT)
                    row3_out = pl.set_validshape(row3_cur, COMB_T_TILE, HC_MULT)
                    pl.store(row0_out, [t0, 0 * HC_MULT], comb)
                    pl.store(row1_out, [t0, 1 * HC_MULT], comb)
                    pl.store(row2_out, [t0, 2 * HC_MULT], comb)
                    pl.store(row3_out, [t0, 3 * HC_MULT], comb)
                else:
                    pl.store(row0_cur, [t0, 0 * HC_PAD], comb_tail_store)
                    pl.store(row1_cur, [t0, 1 * HC_PAD], comb_tail_store)
                    pl.store(row2_cur, [t0, 2 * HC_PAD], comb_tail_store)
                    pl.store(row3_cur, [t0, 3 * HC_PAD], comb_tail_store)
                    row0_tail = pl.load(comb_tail_store, [t0, 0 * HC_PAD], [COMB_T_TILE, HC_PAD], valid_shape=[valid_rows, HC_MULT], target_memory=pl.MemorySpace.Vec)
                    row1_tail = pl.load(comb_tail_store, [t0, 1 * HC_PAD], [COMB_T_TILE, HC_PAD], valid_shape=[valid_rows, HC_MULT], target_memory=pl.MemorySpace.Vec)
                    row2_tail = pl.load(comb_tail_store, [t0, 2 * HC_PAD], [COMB_T_TILE, HC_PAD], valid_shape=[valid_rows, HC_MULT], target_memory=pl.MemorySpace.Vec)
                    row3_tail = pl.load(comb_tail_store, [t0, 3 * HC_PAD], [COMB_T_TILE, HC_PAD], valid_shape=[valid_rows, HC_MULT], target_memory=pl.MemorySpace.Vec)
                    pl.store(row0_tail, [t0, 0 * HC_MULT], comb)
                    pl.store(row1_tail, [t0, 1 * HC_MULT], comb)
                    pl.store(row2_tail, [t0, 2 * HC_MULT], comb)
                    pl.store(row3_tail, [t0, 3 * HC_MULT], comb)

    return comb


@pl.jit.inline(auto_scope=False)
def _hc_pre_impl(
    x: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    hc_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_scale: pl.Tensor[[3], pl.FP32],
    hc_base: pl.Tensor[[MIX_HC], pl.FP32],
    x_mixed: pl.Out[pl.Tensor[[T_DYN, D], pl.BF16]],
    post: pl.Out[pl.Tensor[[T_DYN, HC_MULT], pl.FP32]],
    comb: pl.Out[pl.Tensor[[T_DYN, HC_MULT * HC_MULT], pl.FP32]],
    LINEAR_T_TILE: pl.constexpr,
    COMB_T_TILE: pl.constexpr,
):
    """Compute HC gates and BF16 pre-mixed activations."""
    x.bind_dynamic(0, T_DYN)
    x_mixed.bind_dynamic(0, T_DYN)
    post.bind_dynamic(0, T_DYN)
    comb.bind_dynamic(0, T_DYN)
    t_dim = pl.tensor.dim(x, 0)
    token_tiles = (t_dim + T_TILE - 1) // T_TILE
    t_linear = ((t_dim + LINEAR_T_TILE - 1) // LINEAR_T_TILE) * LINEAR_T_TILE
    inv_rms, mixes_partials = _hc_pre_statistics(x, hc_fn, LINEAR_T_TILE=LINEAR_T_TILE)
    mixes_raw = pl.create_tensor([t_linear, MIX_PAD], dtype=pl.FP32)
    post_tail_store = pl.create_tensor([token_tiles * T_TILE, HC_PAD], dtype=pl.FP32)
    scale0 = pl.read(hc_scale, [0])
    scale1 = pl.read(hc_scale, [1])
    scale2 = pl.read(hc_scale, [2])
    x_flat = pl.reshape(x, [t_dim, HC_DIM])

    # Each worker owns the gates and all mixed channels of one token tile.
    for blk in pl.spmd(token_tiles, name_hint="mix_x", allow_early_resolve=True):
        t0 = blk * T_TILE
        valid_rows = pl.min(T_TILE, t_dim - t0)
        pre_val, post_pad, mixes_total = _hc_pre_gate_values(
            mixes_partials, inv_rms, hc_base, t0, t_linear, scale0, scale1,
        )
        pl.store(mixes_total, [t0, 0], mixes_raw)
        if pl.tensor.dim(post, 0) < T_TILE:
            pl.store(post_pad, [t0, 0], post_tail_store)
            for post_row in pl.range(valid_rows):
                post_value = pl.load(
                    post_tail_store, [t0 + post_row, 0], [1, HC_PAD],
                    valid_shape=[1, HC_MULT],
                )
                pl.store(post_value, [t0 + post_row, 0], post)
        else:
            post_valid = pl.set_validshape(post_pad, valid_rows, HC_MULT)
            pl.store(post_valid, [t0, 0], post)
        pre_tile_t = pl.tile.transpose(pre_val, 0, 1)
        pre0 = pl.reshape(pre_tile_t[0:1, 0:T_TILE], [T_TILE, 1])
        pre1 = pl.reshape(pre_tile_t[1:2, 0:T_TILE], [T_TILE, 1])
        pre2 = pl.reshape(pre_tile_t[2:3, 0:T_TILE], [T_TILE, 1])
        pre3 = pl.reshape(pre_tile_t[3:4, 0:T_TILE], [T_TILE, 1])
        for db in pl.pipeline(D // D_TILE, stage=2):
            d0 = db * D_TILE
            x0 = pl.load(
                x_flat, [t0, 0 * D + d0], [T_TILE, D_TILE],
                valid_shape=[valid_rows, D_TILE], target_memory=pl.MemorySpace.Vec,
            )
            x1 = pl.load(
                x_flat, [t0, 1 * D + d0], [T_TILE, D_TILE],
                valid_shape=[valid_rows, D_TILE], target_memory=pl.MemorySpace.Vec,
            )
            x2 = pl.load(
                x_flat, [t0, 2 * D + d0], [T_TILE, D_TILE],
                valid_shape=[valid_rows, D_TILE], target_memory=pl.MemorySpace.Vec,
            )
            x3 = pl.load(
                x_flat, [t0, 3 * D + d0], [T_TILE, D_TILE],
                valid_shape=[valid_rows, D_TILE], target_memory=pl.MemorySpace.Vec,
            )
            y0 = pl.row_expand_mul(x0, pre0)
            y1 = pl.row_expand_mul(x1, pre1)
            y2 = pl.row_expand_mul(x2, pre2)
            y3 = pl.row_expand_mul(x3, pre3)
            y_tile = pl.add(pl.add(y0, y1), pl.add(y2, y3))
            y_bf16 = pl.cast(y_tile, target_type=pl.BF16, mode="rint")
            y_valid = pl.set_validshape(y_bf16, valid_rows, D_TILE)
            pl.store(y_valid, [t0, d0], x_mixed)
    _hc_pre_combinations(
        mixes_raw, inv_rms, hc_base, comb, t_dim, scale2, False,
        COMB_T_TILE=COMB_T_TILE, REDUCE_PARTIALS=False,
    )
    return x_mixed


@pl.jit.inline(auto_scope=False)
def hc_pre_gates(
    x: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    hc_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_scale: pl.Tensor[[3], pl.FP32],
    hc_base: pl.Tensor[[MIX_HC], pl.FP32],
    pre_val_store: pl.Tensor[[T_DYN, HC_PAD], pl.FP32],
    post: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    comb: pl.Tensor[[T_DYN, HC_MULT * HC_MULT], pl.FP32],
    row_recip: pl.Scalar[pl.BOOL],
):
    """Compute gates with the shared decode geometry."""
    return _hc_pre_gates(
        x, hc_fn, hc_scale, hc_base, pre_val_store, post, comb, row_recip,
        LINEAR_T_TILE=LINEAR_T_TILE, COMB_T_TILE=COMB_T_TILE,
    )


def _hc_pre(
    x: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    hc_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_scale: pl.Tensor[[3], pl.FP32],
    hc_base: pl.Tensor[[MIX_HC], pl.FP32],
    x_mixed: pl.Out[pl.Tensor[[T_DYN, D], pl.BF16]],
    post: pl.Out[pl.Tensor[[T_DYN, HC_MULT], pl.FP32]],
    comb: pl.Out[pl.Tensor[[T_DYN, HC_MULT * HC_MULT], pl.FP32]],
) -> None:
    """Compute mixed activations with the shared decode geometry."""
    _hc_pre_impl(
        x, hc_fn, hc_scale, hc_base, x_mixed, post, comb,
        LINEAR_T_TILE=LINEAR_T_TILE, COMB_T_TILE=COMB_T_TILE,
    )


hc_pre = pl.jit.inline(_hc_pre)
hc_pre_test = pl.jit(_hc_pre)


@pl.jit.inline(auto_scope=False)
def _hc_pre_prefill_band(
    x: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    hc_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_scale: pl.Tensor[[3], pl.FP32],
    hc_base: pl.Tensor[[MIX_HC], pl.FP32],
    x_mixed: pl.Out[pl.Tensor[[T_DYN, D], pl.BF16]],
    post: pl.Out[pl.Tensor[[T_DYN, HC_MULT], pl.FP32]],
    comb: pl.Out[pl.Tensor[[T_DYN, HC_MULT * HC_MULT], pl.FP32]],
):
    """Compute prefill gates and BF16 pre-mixed activations for one token band."""
    x.bind_dynamic(0, T_DYN)
    x_mixed.bind_dynamic(0, T_DYN)
    post.bind_dynamic(0, T_DYN)
    comb.bind_dynamic(0, T_DYN)
    t_dim = pl.tensor.dim(x, 0)
    token_tiles = (t_dim + T_TILE - 1) // T_TILE
    t_linear = ((t_dim + LINEAR_T_TILE - 1) // LINEAR_T_TILE) * LINEAR_T_TILE
    inv_rms, mixes_partials = _hc_pre_statistics(x, hc_fn, LINEAR_T_TILE=LINEAR_T_TILE)
    scale0 = pl.read(hc_scale, [0])
    scale1 = pl.read(hc_scale, [1])
    scale2 = pl.read(hc_scale, [2])
    post_tail_store = pl.create_tensor([token_tiles * T_TILE, HC_PAD], dtype=pl.FP32)
    _hc_pre_combinations(
        mixes_partials, inv_rms, hc_base, comb, t_dim, scale2,
        row_recip=False, COMB_T_TILE=PREFILL_COMB_T_TILE, REDUCE_PARTIALS=True,
    )
    x_flat = pl.reshape(x, [t_dim, HC_DIM])
    for blk in pl.spmd(token_tiles * (D // D_SPMD), name_hint="mix_x", allow_early_resolve=True):
        t0 = (blk // (D // D_SPMD)) * T_TILE
        d_base = (blk % (D // D_SPMD)) * D_SPMD
        valid_rows = pl.min(T_TILE, t_dim - t0)
        pre_val, post_pad, _mixes_total = _hc_pre_gate_values(
            mixes_partials, inv_rms, hc_base, t0, t_linear, scale0, scale1,
        )
        if d_base == 0:
            if valid_rows == T_TILE:
                post_full = pl.set_validshape(post_pad, T_TILE, HC_MULT)
                pl.store(post_full, [t0, 0], post)
            else:
                pl.store(post_pad, [t0, 0], post_tail_store)
                for post_row in pl.range(valid_rows):
                    row = t0 + post_row
                    post_value = pl.load(post_tail_store, [row, 0], [1, HC_PAD], valid_shape=[1, HC_MULT])
                    pl.store(post_value, [row, 0], post)
        pre_tile_t = pl.transpose(pre_val, axis1=0, axis2=1)
        pre0 = pl.reshape(pre_tile_t[0:1, 0:T_TILE], [T_TILE, 1])
        pre1 = pl.reshape(pre_tile_t[1:2, 0:T_TILE], [T_TILE, 1])
        pre2 = pl.reshape(pre_tile_t[2:3, 0:T_TILE], [T_TILE, 1])
        pre3 = pl.reshape(pre_tile_t[3:4, 0:T_TILE], [T_TILE, 1])
        for db in pl.pipeline(D_SPMD // D_TILE, stage=2):
            d0 = d_base + db * D_TILE
            x0 = pl.tile.load(x_flat, [t0, 0 * D + d0], [T_TILE, D_TILE], valid_shape=[valid_rows, D_TILE])
            x1 = pl.tile.load(x_flat, [t0, 1 * D + d0], [T_TILE, D_TILE], valid_shape=[valid_rows, D_TILE])
            x2 = pl.tile.load(x_flat, [t0, 2 * D + d0], [T_TILE, D_TILE], valid_shape=[valid_rows, D_TILE])
            x3 = pl.tile.load(x_flat, [t0, 3 * D + d0], [T_TILE, D_TILE], valid_shape=[valid_rows, D_TILE])
            y0 = pl.row_expand_mul(x0, pre0)
            y1 = pl.row_expand_mul(x1, pre1)
            y2 = pl.row_expand_mul(x2, pre2)
            y3 = pl.row_expand_mul(x3, pre3)
            y_tile = pl.add(pl.add(y0, y1), pl.add(y2, y3))
            y_bf16 = pl.cast(y_tile, target_type=pl.BF16, mode="rint")
            y_valid = pl.set_validshape(y_bf16, valid_rows, D_TILE)
            pl.store(y_valid, [t0, d0], x_mixed)

    return x_mixed


def _hc_pre_prefill(
    x: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    hc_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_scale: pl.Tensor[[3], pl.FP32],
    hc_base: pl.Tensor[[MIX_HC], pl.FP32],
    x_mixed: pl.Out[pl.Tensor[[T_DYN, D], pl.BF16]],
    post: pl.Out[pl.Tensor[[T_DYN, HC_MULT], pl.FP32]],
    comb: pl.Out[pl.Tensor[[T_DYN, HC_MULT * HC_MULT], pl.FP32]],
) -> None:
    """Compute prefill HC gates and activations in independent token bands."""
    t_dim = pl.tensor.dim(x, 0)
    ROW_TILE = 512
    bands = (t_dim + ROW_TILE - 1) // ROW_TILE
    for band in pl.parallel(bands):
        t0 = band * ROW_TILE
        active_rows = pl.min(ROW_TILE, t_dim - t0)
        x_band = pl.slice(x, [active_rows, HC_MULT, D], [t0, 0, 0])
        mixed_band = pl.slice(x_mixed, [active_rows, D], [t0, 0])
        post_band = pl.slice(post, [active_rows, HC_MULT], [t0, 0])
        comb_band = pl.slice(comb, [active_rows, HC_MULT * HC_MULT], [t0, 0])
        _hc_pre_prefill_band(x_band, hc_fn, hc_scale, hc_base, mixed_band, post_band, comb_band)


hc_pre_prefill_test = pl.jit(_hc_pre_prefill)
_hc_pre_prefill = pl.jit.inline(_hc_pre_prefill)


@pl.jit.inline
def hc_pre_norm(
    x: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    hc_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_scale: pl.Tensor[[3], pl.FP32],
    hc_base: pl.Tensor[[MIX_HC], pl.FP32],
    norm_w: pl.Tensor[[D], pl.BF16],
    post: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    comb: pl.Tensor[[T_DYN, HC_MULT * HC_MULT], pl.FP32],
    x_normed: pl.Tensor[[T_DYN, D], pl.BF16],
    row_recip: pl.Scalar[pl.BOOL],
):
    """Normalize pre-mixed activations with a padded final token tile."""
    t_dim = pl.tensor.dim(x, 0)
    t_linear = ((t_dim + LINEAR_T_TILE - 1) // LINEAR_T_TILE) * LINEAR_T_TILE
    pre_val_store = pl.create_tensor([t_linear, HC_PAD], dtype=pl.FP32)
    inv_rms, mixes_partials = _hc_pre_statistics(x, hc_fn, LINEAR_T_TILE=LINEAR_T_TILE)
    mixes_raw = pl.create_tensor([t_linear, MIX_PAD], dtype=pl.FP32)
    scale0 = pl.read(hc_scale, [0])
    scale1 = pl.read(hc_scale, [1])
    scale2 = pl.read(hc_scale, [2])
    x_flat = pl.reshape(x, [t_dim, HC_DIM])
    mixed_rows = (t_dim + T_TILE - 1) // T_TILE * T_TILE
    x_mixed = pl.create_tensor([mixed_rows, D], dtype=pl.BF16)

    # The RMS statistic includes the intermediate BF16 rounding.
    mix_tiles = (t_dim + T_TILE - 1) // T_TILE
    with pl.spmd(pl.min(mix_tiles, MIX_NORM_WORKERS), name_hint="mix_x_rms_norm", allow_early_resolve=True) as mixed_tid:
        for tile in pl.range(pl.tile.get_block_idx(), mix_tiles, MIX_NORM_WORKERS):
            t0 = tile * T_TILE
            valid_rows = pl.min(T_TILE, t_dim - t0)
            pre_val, post_pad, mixes_total = _hc_pre_gate_values(
                mixes_partials, inv_rms, hc_base, t0, t_linear, scale0, scale1,
            )
            pl.store(mixes_total, [t0, 0], mixes_raw)
            pl.store(pre_val, [t0, 0], pre_val_store)
            post_valid = pl.set_validshape(post_pad, valid_rows, HC_MULT)
            pl.store(post_valid, [t0, 0], post)
            pre_tile = pre_val_store[t0:t0 + T_TILE, 0:HC_PAD]
            pre_tile_t = pl.transpose(pre_tile, axis1=0, axis2=1)
            pre0 = pl.reshape(pre_tile_t[0:1, 0:T_TILE], [T_TILE, 1])
            pre1 = pl.reshape(pre_tile_t[1:2, 0:T_TILE], [T_TILE, 1])
            pre2 = pl.reshape(pre_tile_t[2:3, 0:T_TILE], [T_TILE, 1])
            pre3 = pl.reshape(pre_tile_t[3:4, 0:T_TILE], [T_TILE, 1])
            sq_sum = pl.full([1, T_TILE], dtype=pl.FP32, value=0.0)
            for mix_db in pl.pipeline(D // D_TILE, stage=2):
                d0 = mix_db * D_TILE
                x0_tail = pl.slice(x_flat, [T_TILE, D_TILE], [t0, d0], valid_shape=[valid_rows, D_TILE])
                x0 = pl.set_validshape(x0_tail, T_TILE, D_TILE)
                x1_tail = pl.slice(x_flat, [T_TILE, D_TILE], [t0, D + d0], valid_shape=[valid_rows, D_TILE])
                x1 = pl.set_validshape(x1_tail, T_TILE, D_TILE)
                x2_tail = pl.slice(x_flat, [T_TILE, D_TILE], [t0, 2 * D + d0], valid_shape=[valid_rows, D_TILE])
                x2 = pl.set_validshape(x2_tail, T_TILE, D_TILE)
                x3_tail = pl.slice(x_flat, [T_TILE, D_TILE], [t0, 3 * D + d0], valid_shape=[valid_rows, D_TILE])
                x3 = pl.set_validshape(x3_tail, T_TILE, D_TILE)
                y0 = pl.row_expand_mul(x0, pre0)
                y1 = pl.row_expand_mul(x1, pre1)
                y2 = pl.row_expand_mul(x2, pre2)
                y3 = pl.row_expand_mul(x3, pre3)
                y01 = pl.add(y0, y1)
                y23 = pl.add(y2, y3)
                y = pl.add(y01, y23)
                y_bf16 = pl.cast(y, pl.BF16, mode="rint")
                x_mixed[t0:t0 + T_TILE, d0:d0 + D_TILE] = y_bf16
                y_rounded = pl.cast(y_bf16, pl.FP32)
                y_sq = pl.mul(y_rounded, y_rounded)
                y_sq_sum = pl.row_sum(y_sq)
                y_sq_row = pl.reshape(y_sq_sum, [1, T_TILE])
                sq_sum = pl.add(sq_sum, y_sq_row)
            norm_sq_sum = pl.create_tensor([1, T_TILE], dtype=pl.FP32)
            norm_sq_sum[:, :] = sq_sum
            y_inv = pl.create_tensor([1, T_TILE], dtype=pl.FP32)
            inverse_result = rms_norm_inverse(norm_sq_sum)
            y_inv[:, :] = inverse_result
            for norm_db in pl.pipeline(D // D_TILE, stage=2):
                d0 = norm_db * D_TILE
                mixed_input = x_mixed[t0:t0 + T_TILE, d0:d0 + D_TILE]
                norm_w_input = norm_w[d0:d0 + D_TILE]
                norm_w_row = pl.reshape(norm_w_input, [1, D_TILE])
                normed_bf16 = rms_norm_apply(mixed_input, norm_w_row, y_inv)
                normed_valid = pl.set_validshape(normed_bf16, valid_rows, D_TILE)
                x_normed[t0:t0 + T_TILE, d0:d0 + D_TILE] = normed_valid
    _hc_pre_combinations(
        mixes_raw, inv_rms, hc_base, comb, t_dim, scale2, row_recip,
        COMB_T_TILE=COMB_T_TILE, REDUCE_PARTIALS=False,
    )
    return mixed_tid


def _golden_a2a3_cube_linear(x_flat_2d, hc_fn):
    """Emulate the A2/A3 f32 Cube MAD reduction used by the HC projection."""
    import torch

    cube_acc_k = 4
    group_block = 64
    assert LINEAR_K_PER_SPLIT % cube_acc_k == 0
    groups_per_split = LINEAR_K_PER_SPLIT // cube_acc_k

    t_dim = x_flat_2d.shape[0]
    x_groups = x_flat_2d.reshape(t_dim, 1, LINEAR_OK, groups_per_split, cube_acc_k)
    w_groups = hc_fn.reshape(1, MIX_HC, LINEAR_OK, groups_per_split, cube_acc_k)
    split_mixes = torch.zeros(t_dim, MIX_HC, LINEAR_OK, dtype=torch.float32)
    for group0 in range(0, groups_per_split, group_block):
        x_block = x_groups[..., group0:group0 + group_block, :].double()
        w_block = w_groups[..., group0:group0 + group_block, :].double()
        group_dots = (x_block * w_block).sum(dim=-1)
        for group in range(group_dots.shape[-1]):
            split_mixes = (split_mixes.double() + group_dots[..., group]).float()

    # Match the kernel's ascending split order.
    mixes = torch.zeros(t_dim, MIX_HC, dtype=torch.float32)
    for split in range(LINEAR_OK):
        mixes += split_mixes[..., split]
    return mixes


def golden_hc_pre(tensors):
    """Torch reference matching the target HC-pre reduction and nonlinearities."""
    import torch

    x = tensors["x"].float()  # [T, hc, D]
    hc_fn = tensors["hc_fn"].float()  # [mix_hc, hc*D]
    hc_scale = tensors["hc_scale"].float()  # [3]
    hc_base = tensors["hc_base"].float()  # [mix_hc]

    t_dim = x.shape[0]
    x_flat_2d = x.reshape(t_dim, HC_DIM)

    sq_sum = torch.zeros(t_dim, 1, dtype=torch.float32)
    for k0 in range(0, HC_DIM, RMS_K_TILE):
        x_chunk = x_flat_2d[:, k0:k0 + RMS_K_TILE]
        sq_sum += (x_chunk * x_chunk).sum(dim=1, keepdim=True)
    rsqrt = torch.rsqrt(sq_sum * HC_DIM_INV + NORM_EPS)

    # A2/A3 f32 Cube MAD accumulates four consecutive products before rounding
    # the updated accumulator to FP32.  Reproduce that target-defined reduction
    # instead of using Torch's different reduction tree.
    mixes = _golden_a2a3_cube_linear(x_flat_2d, hc_fn)
    mixes *= rsqrt

    pre = torch.sigmoid(mixes[..., :HC_MULT] * hc_scale[0] + hc_base[:HC_MULT]) + HC_EPS
    post_t = 2 * torch.sigmoid(mixes[..., HC_MULT:HC_MULT * 2] * hc_scale[1]
                               + hc_base[HC_MULT:HC_MULT * 2])
    comb_t = (mixes[..., HC_MULT * 2:] * hc_scale[2] + hc_base[HC_MULT * 2:]
              ).view(t_dim, HC_MULT, HC_MULT)

    comb_t = torch.softmax(comb_t, dim=-1) + HC_EPS
    comb_t = comb_t / (comb_t.sum(-2, keepdim=True) + HC_EPS)
    for _ in range(HC_SINKHORN_ITER - 1):
        comb_t = comb_t / (comb_t.sum(-1, keepdim=True) + HC_EPS)
        comb_t = comb_t / (comb_t.sum(-2, keepdim=True) + HC_EPS)

    y0 = x[:, 0, :] * pre[:, 0:1]
    y1 = x[:, 1, :] * pre[:, 1:2]
    y2 = x[:, 2, :] * pre[:, 2:3]
    y3 = x[:, 3, :] * pre[:, 3:4]
    y = (y0 + y1) + (y2 + y3)

    # Match the kernel's mode="rint" cast (round to nearest, ties to even).
    tensors["x_mixed"][:] = y.to(torch.bfloat16).reshape(t_dim, D)
    tensors["post"][:] = post_t.reshape(t_dim, HC_MULT)
    tensors["comb"][:] = comb_t.reshape(t_dim, HC_MULT * HC_MULT)


def build_tensor_specs(B, S):
    import torch
    from golden import TensorSpec

    T = B * S

    # hc_fn / hc_scale / hc_base copied from DeepSeek-V4-Flash-0731 layer 8.
    def init_x():
        return torch.randn(T, HC_MULT, D) * 0.05
    def init_hc_fn():
        return torch.randn(MIX_HC, HC_DIM) * 0.0509
    def init_hc_scale():
        return torch.tensor([0.075997, 0.032345, 0.226238])
    def init_hc_base():
        return torch.tensor([
            5.9169, -3.6226, -2.9309, -3.3122,
            -3.9082, -0.9381, -3.3257, -2.5300,
            2.0703, -2.5724, 0.1430, -3.9461,
            -3.8868, 3.4623, -3.3815, -2.6056,
            -2.7185, -2.4849, 2.0391, -0.4999,
            -3.5994, -2.7508, -3.3496, 3.1573,
        ])

    return [
        TensorSpec("x", [T, HC_MULT, D], torch.float32, init_value=init_x),
        TensorSpec("hc_fn", [MIX_HC, HC_DIM], torch.float32, init_value=init_hc_fn),
        TensorSpec("hc_scale", [3], torch.float32, init_value=init_hc_scale),
        TensorSpec("hc_base", [MIX_HC], torch.float32, init_value=init_hc_base),
        TensorSpec("x_mixed", [T, D], torch.bfloat16),
        TensorSpec("post", [T, HC_MULT], torch.float32),
        TensorSpec("comb", [T, HC_MULT * HC_MULT], torch.float32),
    ]


if __name__ == "__main__":
    import argparse
    from golden import ratio_allclose, run

    MODES = {
        "decode":     (DECODE_BATCH // TP, DECODE_SEQ),
        "decode_dp":  (DECODE_BATCH, DECODE_SEQ),
        "prefill":    (PREFILL_BATCH, PREFILL_SEQ),
    }
    tail_modes = {f"t{tokens}": (1, tokens) for tokens in (1, T_TILE - 1, T_TILE, T_TILE + 1)}
    MODES.update(tail_modes)
    ALL_MODES = ["decode", "prefill", *tail_modes]

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a2a3", "a5"], default="a2a3")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--mode", choices=[*MODES, "all"], default="all",
                        help="Run a decode, prefill or token-tile boundary case (default: all standard cases).")
    parser.add_argument("--enable-chip-swimlane", type=int, nargs="?", const=1, default=0, choices=range(5))
    parser.add_argument("--runtime-dir", type=str, default=None)
    parser.add_argument("--golden-data", type=str, default=None)
    parser.add_argument("--compile-only", action="store_true", default=False)
    parser.add_argument("--dump-passes", action="store_true", default=False)
    args = parser.parse_args()

    modes_to_run = ALL_MODES if args.mode == "all" else [args.mode]
    cases = [(mode, *MODES[mode]) for mode in modes_to_run]
    if args.mode == "all" and not (args.runtime_dir or args.golden_data or args.enable_chip_swimlane):
        cases.append(("prefill", 1, LINEAR_T_TILE + 1))

    for mode_name, B, S in cases:
        print(f"--- hc_pre {mode_name}: B={B}, S={S} ---")
        result = run(
            fn=hc_pre_prefill_test if mode_name == "prefill" else hc_pre_test,
            specs=build_tensor_specs(B, S),
            golden_fn=golden_hc_pre,
            runtime_dir=args.runtime_dir,
            golden_data=args.golden_data,
            config=dict(
                dump_passes=args.dump_passes,
                backend_type=args.backend_type,
                execution_mode=args.execution_mode,
                device_id=args.device,
                enable_chip_swimlane=args.enable_chip_swimlane,
            ),
            rtol=1e-3,
            atol=1e-3,
            compare_fn={
                "x_mixed": ratio_allclose(atol=1e-4, rtol=1.0 / 128),
                "post":    ratio_allclose(atol=2.5e-5, rtol=5e-3),
                "comb":    ratio_allclose(atol=2.5e-5, rtol=5e-3),
            },
            compile_only=args.compile_only,
        )
        if not result.passed:
            if result.error:
                print(result.error)
            raise SystemExit(1)
