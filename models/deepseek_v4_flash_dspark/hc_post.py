# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DeepSeek-V4 Hyper-Connections post-mix (dynamic shape): combines a sublayer
output with its hc-residual into the next hc-stack via post and comb weights.
Supports both decode and prefill batch/sequence sizes via dynamic-shape tensors."""

# ``hc_post`` writes an output prefix and zero-fills its inactive rows.
# ``hc_post_prefill`` processes only the active prefix of a static prefill tensor
# and deterministically zero-fills its inactive tail.

from math import gcd

import pypto.language as pl

from config import FLASH as M, PREFILL_BATCH, PREFILL_SEQ

# Dynamic shape variables.
T_DYN = pl.dynamic("T_DYN")  # T = B * S
OUT_T_DYN = pl.dynamic("OUT_T_DYN")

# model config
D = M.hidden_size
HC_MULT = M.hc_mult
HC_DIM = M.hc_dim

# tiling
T_TILE = 4
HC_TOKEN_TILE = 8
HC_RESIDENT_F32_ELEMENTS = 8192
HC_MAX_D_TILE = 4096
INACTIVE_FILL_T_TILE = 16
INACTIVE_FILL_D_TILE = 256
assert (PREFILL_BATCH * PREFILL_SEQ) % T_TILE == 0


def _hc_d_tile(hidden_size, hc_mult):
    """Bound each residual bank to 32 KiB and align disjoint output writes."""
    if hidden_size <= 0 or hc_mult <= 0:
        raise ValueError("hidden size and HC multiplier must be positive")
    if hidden_size % 16 != 0:
        raise ValueError("HC hidden size must align FP32 rows to 64-byte cache lines")
    column_bound = min(HC_MAX_D_TILE, HC_RESIDENT_F32_ELEMENTS // hc_mult)
    if column_bound < 16:
        raise ValueError("HC residual budget cannot fit one cache line per input row")
    power_two_bound = 1 << (column_bound.bit_length() - 1)
    return gcd(hidden_size, power_two_bound)


HC_D_TILE = _hc_d_tile(D, HC_MULT)
HC_D_BLOCKS = D // HC_D_TILE


def _hc_post(
    x: pl.Tensor[[T_DYN, D], pl.BF16],
    residual: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    post: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    comb: pl.Tensor[[T_DYN, HC_MULT * HC_MULT], pl.FP32],
    y: pl.Out[pl.Tensor[[OUT_T_DYN, HC_MULT, D], pl.FP32]],
    num_tokens: pl.Scalar[pl.INT32],
    T_TILE: pl.constexpr = HC_TOKEN_TILE,
):
    """Write at most the input row count; a negative count keeps all output rows active."""
    x.bind_dynamic(0, T_DYN)
    residual.bind_dynamic(0, T_DYN)
    post.bind_dynamic(0, T_DYN)
    comb.bind_dynamic(0, T_DYN)
    y.bind_dynamic(0, OUT_T_DYN)
    t_dim = pl.tensor.dim(y, 0)
    active_tokens = t_dim
    if num_tokens >= 0:
        active_tokens = pl.min(t_dim, pl.cast(num_tokens, pl.INDEX))

    y_flat = pl.reshape(y, [t_dim, HC_DIM])

    token_tiles = (t_dim + T_TILE - 1) // T_TILE
    logical_blocks = token_tiles * HC_D_BLOCKS
    workers = pl.min(logical_blocks, pl.system.available_aiv_count())
    for worker in pl.spmd(workers, name_hint="hc_post"):
        for block in pl.range(worker, logical_blocks, pl.tile.get_block_num()):
            token_block = block // HC_D_BLOCKS
            d0 = (block % HC_D_BLOCKS) * HC_D_TILE
            t0 = token_block * T_TILE
            for t in pl.pipeline(t0, t0 + T_TILE, stage=2):
                if t < active_tokens:
                    x_tile = pl.load(
                        x, [t, d0], [1, HC_D_TILE], target_memory=pl.MemorySpace.Vec,
                    )
                    x_row = pl.cast(x_tile, target_type=pl.FP32)
                    # One GM load supplies every output's ordered residual sum.
                    residual_tile = pl.load(
                        residual, [t, 0, d0], [1, HC_MULT, HC_D_TILE],
                        target_memory=pl.MemorySpace.Vec,
                    )
                    residual_bank = pl.reshape(residual_tile, [HC_MULT, HC_D_TILE])
                    for out_h in pl.unroll(HC_MULT):
                        post_w = pl.read(post, [t, out_h])
                        y_row = pl.mul(x_row, post_w)
                        for in_h in pl.unroll(HC_MULT):
                            comb_w = pl.read(comb, [t, in_h * HC_MULT + out_h])
                            res_row = pl.tile.slice(residual_bank, [1, HC_D_TILE], [in_h, 0])
                            y_row = pl.add(y_row, pl.mul(res_row, comb_w))
                        out_d0 = out_h * D + d0
                        y_flat = pl.store(y_row, [t, out_d0], y_flat)
                elif t < t_dim:
                    zero_row = pl.full([1, HC_D_TILE], dtype=pl.FP32, value=0.0)
                    for zero_h in pl.unroll(HC_MULT):
                        zero_d0 = zero_h * D + d0
                        y_flat[t : t + 1, zero_d0 : zero_d0 + HC_D_TILE] = zero_row
    return y


hc_post = pl.jit.inline(_hc_post)


@pl.jit.inline
def hc_post_prefill(
    x: pl.Tensor[[T_DYN, D], pl.BF16],
    residual: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    post: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    comb: pl.Tensor[[T_DYN, HC_MULT * HC_MULT], pl.FP32],
    y: pl.Out[pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32]],
    num_tokens: pl.Scalar[pl.INT32],
):
    """Compute prefill active rows and deterministically pad the static tail."""
    t_dim = pl.tensor.dim(x, 0)
    active_tokens = pl.cast(num_tokens, pl.INDEX)
    if active_tokens < 0:
        active_tokens = pl.cast(0, pl.INDEX)
    if active_tokens > t_dim:
        active_tokens = t_dim

    residual_flat = pl.reshape(residual, [t_dim, HC_DIM])
    y_flat = pl.reshape(y, [t_dim, HC_DIM])
    active_tiles = (active_tokens + T_TILE - 1) // T_TILE

    if active_tokens > 0:
        for block in pl.spmd(active_tiles * HC_MULT, name_hint="hc_post_prefill"):
            token_block = block // HC_MULT
            out_h = block % HC_MULT
            t0 = token_block * T_TILE
            for t in pl.pipeline(t0, t0 + T_TILE, stage=2):
                if t < active_tokens:
                    post_w = pl.read(post, [t, out_h])
                    x_row = pl.cast(x[t : t + 1, 0:D], target_type=pl.FP32)
                    y_row = pl.mul(x_row, post_w)
                    for in_h in pl.pipeline(HC_MULT, stage=4):
                        comb_w = pl.read(comb, [t, in_h * HC_MULT + out_h])
                        res_d = in_h * D
                        res_row = residual_flat[t : t + 1, res_d : res_d + D]
                        y_row = pl.add(y_row, pl.mul(res_row, comb_w))
                    y_flat[t : t + 1, out_h * D : out_h * D + D] = y_row

    inactive_tokens = t_dim - active_tokens
    if inactive_tokens > 0:
        inactive_tiles = (inactive_tokens + INACTIVE_FILL_T_TILE - 1) // INACTIVE_FILL_T_TILE
        for fill_block in pl.spmd(inactive_tiles * HC_MULT, name_hint="hc_post_inactive_pad"):
            fill_tile = fill_block // HC_MULT
            out_h = fill_block % HC_MULT
            fill_t0 = active_tokens + fill_tile * INACTIVE_FILL_T_TILE
            zero = pl.full([1, INACTIVE_FILL_D_TILE], dtype=pl.FP32, value=0.0)
            for fill_dt in pl.range(INACTIVE_FILL_T_TILE):
                fill_t = fill_t0 + fill_dt
                if fill_t < t_dim:
                    for fill_d0 in pl.range(0, D, INACTIVE_FILL_D_TILE):
                        out_d0 = out_h * D + fill_d0
                        y_flat[fill_t : fill_t + 1, out_d0 : out_d0 + INACTIVE_FILL_D_TILE] = zero
    return y


def golden_hc_post(tensors):
    """Torch reference, direct port of model.py Block.hc_post 684-687."""
    import torch

    x        = tensors["x"].float()
    residual = tensors["residual"].float()
    post     = tensors["post"].float()
    comb     = tensors["comb"].float().reshape(-1, HC_MULT, HC_MULT)  # [B, S, HC, HC]

    T = x.shape[0]
    y_fp32 = torch.zeros(T, HC_MULT, D, dtype=torch.float32)
    for out_h in range(HC_MULT):
        y_row = x * post[:, out_h:out_h + 1]
        for in_h in range(HC_MULT):
            y_row = y_row + residual[:, in_h, :] * comb[:, in_h, out_h:out_h + 1]
        y_fp32[:, out_h, :] = y_row
    y = y_fp32  # hc residual stream is FP32 end-to-end: no BF16 rounding

    output_rows = tensors["y"].shape[0]
    num_tokens = int(tensors.get("num_tokens", -1))
    active_rows = output_rows if num_tokens < 0 else min(output_rows, num_tokens)
    tensors["y"][:active_rows] = y[:active_rows]
    tensors["y"][active_rows:] = 0


def golden_hc_post_prefill(tensors):
    """Prefill reference: compute active rows and zero the static tail."""
    golden_hc_post(tensors)
    num_tokens = int(tensors["num_tokens"])
    tensors["y"][num_tokens:] = 0
