# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Entry-launched mHC coefficients, parallel collapse, and band expansion."""

import pypto.language as pl
import pypto.language.distributed as pld
import torch
from golden import ScalarSpec, TensorSpec
from pypto.runtime import pto_isa_include_dir

from models.deepseek_v4_1_flash_lowlat.collectives import (
    LANES, gathered_tile, reduce_scatter_allgather, release_lane, send_partials,
    sum_rank_tile, wait_peers_after, wait_reuse_after,
)
from models.deepseek_v4_1_flash_lowlat.config import D, HC_EPS, HC_ITERS, HC_MIX, HC_MULT, RMS_EPS
from models.deepseek_v4_1_flash_lowlat.decode_shapes import M_TILE
from models.deepseek_v4_1_flash_lowlat.projection import KERNELS
from models.deepseek_v4_1_flash_lowlat.validation import validate

HC_WIDTH = D * HC_MULT
COEFF_TILE = 32
LINEAR_SPLITS = 32
RMS_TILE = 256
POST_TILE = 128
D_INV = 1.0 / D
HC_WIDTH_INV = 1.0 / HC_WIDTH


@pl.jit.inline(auto_scope=False)
def embed_tokens(embedding: pl.Tensor, ids: pl.Tensor, rows: pl.constexpr, vocab_rows: pl.constexpr):
    x = pl.create_tensor([M_TILE, HC_MULT, D], dtype=pl.FP32)
    pre = pl.create_tensor([rows, HC_MULT], dtype=pl.FP32)
    flat = pl.reshape(x, [M_TILE * HC_MULT, D])
    with pl.spmd(rows, name_hint="embed_tokens", allow_early_resolve=True):
        row = pl.tile.get_block_idx()
        token = pl.max(0, pl.min(vocab_rows - 1, pl.read(ids, [row])))
        for col in pl.range(0, D, RMS_TILE):
            value = pl.cast(embedding[token : token + 1, col : col + RMS_TILE], pl.FP32)
            for lane in pl.range(HC_MULT):
                line = row * HC_MULT + lane
                flat[line : line + 1, col : col + RMS_TILE] = value
    with pl.spmd(1, name_hint="embed_identity_mix"):
        rows_base = pl.tile.get_block_idx()
        for row in pl.range(rows_base, rows):
            for lane in pl.range(HC_MULT):
                pl.write(pre, [row, lane], pl.cast(lane == 0, pl.FP32))
    return x, pre


@pl.jit.extern(core_type="aic", source=KERNELS / "hc_linear.cpp", include_dirs=(pto_isa_include_dir(),))
def _hc_linear(
    x: pl.Tensor, weight: pl.Tensor, parts: pl.Out[pl.Tensor],
    rows: pl.Scalar[pl.INDEX], padded: pl.Scalar[pl.INDEX],
) -> pl.Tensor:
    return parts


@pl.jit.extern(core_type="aiv", source=KERNELS / "hc_sinkhorn.cpp", include_dirs=(pto_isa_include_dir(),))
def _hc_sinkhorn(
    logits: pl.Tensor, inverse: pl.Tensor, scale: pl.Tensor, bias: pl.Tensor,
    pre: pl.Out[pl.Tensor], post: pl.Out[pl.Tensor], comb: pl.Out[pl.Tensor],
    rows: pl.Scalar[pl.INDEX], eps: pl.Scalar[pl.FP32], iters: pl.Scalar[pl.INDEX],
) -> tuple[pl.Tensor, pl.Tensor, pl.Tensor]:
    return pre, post, comb


@pl.jit.inline(auto_scope=False)
def hc_project(
    x_hc: pl.Tensor, weight: pl.Tensor, scale: pl.Tensor, bias: pl.Tensor,
    pre: pl.Tensor, post: pl.Tensor, comb: pl.Tensor, rows: pl.constexpr,
):
    """Launch mHC projection independently of the incoming pre-mix."""
    x = pl.reshape(x_hc, [M_TILE, HC_WIDTH])
    parts = pl.create_tensor([LINEAR_SPLITS * M_TILE, COEFF_TILE], dtype=pl.FP32)
    linear_workers = pl.min(LINEAR_SPLITS, pl.system.available_cluster_count())
    with pl.spmd(linear_workers, name_hint="hc_linear") as projected:
        parts = _hc_linear(x, weight, parts, rows, M_TILE)
    inverse = pl.create_tensor([M_TILE, 16], dtype=pl.FP32)
    with pl.spmd(rows, name_hint="hc_stream_rms") as stats:
        row = pl.tile.get_block_idx()
        sumsq = pl.full([1, RMS_TILE], dtype=pl.FP32, value=0.0)
        for k in pl.range(0, HC_WIDTH, RMS_TILE):
            values = x[row : row + 1, k : k + RMS_TILE]
            sumsq = pl.add(sumsq, pl.mul(values, values))
        folded = pl.reshape(sumsq, [RMS_TILE // 8, 8])
        lanes = pl.col_sum(folded)
        squared = pl.cast(0.0, pl.FP32)
        for lane in pl.unroll(8):
            squared = squared + pl.read(lanes, [0, lane])
        rms_value = pl.add(pl.full([1, 8], dtype=pl.FP32, value=0.0), squared * HC_WIDTH_INV + RMS_EPS)
        pl.write(inverse, [row, 0], pl.read(pl.rsqrt(rms_value), [0, 0]))
    logits = pl.create_tensor([M_TILE, COEFF_TILE], dtype=pl.FP32)
    with pl.spmd(rows, name_hint="hc_ordered_projection", deps=[projected]) as combined:
        row = pl.tile.get_block_idx()
        acc = parts[row : row + 1, :]
        for split in pl.range(1, LINEAR_SPLITS):
            source = split * M_TILE + row
            acc = pl.add(acc, parts[source : source + 1, :])
        logits[row : row + 1, :] = acc
    with pl.spmd(rows, name_hint="hc_sinkhorn", deps=[combined, stats]) as ready:
        pre, post, comb = _hc_sinkhorn(logits, inverse, scale, bias, pre, post, comb, rows, HC_EPS, HC_ITERS)
    return pre, post, comb, ready


@pl.jit.inline(auto_scope=False)
def hc_collapse_norm(
    x_hc: pl.Tensor, incoming: pl.Tensor, norm: pl.Tensor, output: pl.Tensor, rows: pl.constexpr,
):
    """Collapse four streams and compute per-token RMS over feature partitions."""
    flat = pl.reshape(x_hc, [M_TILE * HC_MULT, D])
    collapsed = pl.create_tensor([M_TILE, D], dtype=pl.FP32)
    feature_parts = D // RMS_TILE
    partials = pl.create_tensor([M_TILE * feature_parts, 16], dtype=pl.FP32)
    workers = pl.min(M_TILE * feature_parts, 2 * pl.system.available_cluster_count())
    with pl.spmd(workers, name_hint="hc_collapse") as mixed:
        for item in pl.range(pl.tile.get_block_idx(), M_TILE * feature_parts, workers):
            row = item // feature_parts
            col = item % feature_parts * RMS_TILE
            at = row * HC_MULT
            total = pl.full([1, RMS_TILE], dtype=pl.FP32, value=0.0)
            if row < rows:
                p0 = pl.mul(flat[at : at + 1, col : col + RMS_TILE], pl.read(incoming, [row, 0]))
                p1 = pl.mul(flat[at + 1 : at + 2, col : col + RMS_TILE], pl.read(incoming, [row, 1]))
                p2 = pl.mul(flat[at + 2 : at + 3, col : col + RMS_TILE], pl.read(incoming, [row, 2]))
                p3 = pl.mul(flat[at + 3 : at + 4, col : col + RMS_TILE], pl.read(incoming, [row, 3]))
                total = pl.add(pl.add(p0, p1), pl.add(p2, p3))
            collapsed[row : row + 1, col : col + RMS_TILE] = total
            squared = pl.mul(total, total)
            columns = pl.reshape(squared, [RMS_TILE // 8, 8])
            lane_sum = pl.col_sum(columns)
            partial = pl.cast(0.0, pl.FP32)
            for element in pl.unroll(8):
                partial = partial + pl.read(lane_sum, [0, element])
            slot = pl.full([1, 16], dtype=pl.FP32, value=0.0)
            pl.write(slot, [0, 0], partial)
            partials[item : item + 1, :] = slot
    inverse = pl.create_tensor([M_TILE, 16], dtype=pl.FP32)
    with pl.spmd(M_TILE, name_hint="hc_collapse_rms", deps=[mixed]) as stats:
        row = pl.tile.get_block_idx()
        sumsq = pl.cast(0.0, pl.FP32)
        for split in pl.range(feature_parts):
            sumsq = sumsq + pl.read(partials, [row * feature_parts + split, 0])
        rms_value = pl.add(pl.full([1, 8], dtype=pl.FP32, value=0.0), sumsq * D_INV + RMS_EPS)
        pl.write(inverse, [row, 0], pl.read(pl.rsqrt(rms_value), [0, 0]))
    with pl.spmd(workers, name_hint="hc_apply_norm", deps=[stats]) as ready:
        for item in pl.range(pl.tile.get_block_idx(), M_TILE * feature_parts, workers):
            row = item // feature_parts
            col = item % feature_parts * RMS_TILE
            value = collapsed[row : row + 1, col : col + RMS_TILE]
            scaled = pl.mul(value, pl.read(inverse, [row, 0]))
            scaled = pl.mul(scaled, pl.cast(norm[:, col : col + RMS_TILE], pl.FP32))
            output[row : row + 1, col : col + RMS_TILE] = pl.cast(scaled, pl.BF16, mode="rint")
    return output, ready


@pl.jit.inline(auto_scope=False)
def hc_post_band(
    values: pl.Tensor, x_hc: pl.Tensor, post: pl.Tensor, comb: pl.Tensor, output: pl.Tensor,
    rows: pl.constexpr, width: pl.constexpr, source_row: pl.Scalar[pl.INDEX], col: pl.Scalar[pl.INDEX],
    received: pl.Scalar[pl.TASK_ID], mixes: pl.Scalar[pl.TASK_ID],
    epoch_state: pl.Tensor, lane_rows: pl.constexpr,
    epoch_offset: pl.Scalar[pl.INDEX] = 0,
):
    """Consume one BF16 band directly and write its FP32 HC residual update."""
    flat = pl.reshape(x_hc, [M_TILE * HC_MULT, D])
    dst = pl.reshape(output, [M_TILE * HC_MULT, D])
    tiles = width // POST_TILE
    workers = pl.min(rows * tiles, 2 * pl.system.available_cluster_count())
    with pl.spmd(workers, name_hint="hc_post_band", deps=[received, mixes]) as ready:
        band_row = source_row
        if lane_rows > 0:
            epoch = pl.cast(pl.cast(pl.read(epoch_state, [0]) + epoch_offset, pl.INT32), pl.INT32)
            band_row = source_row + (epoch - 1) % LANES * lane_rows
        for item in pl.range(pl.tile.get_block_idx(), rows * tiles, workers):
            row = item // tiles
            c = item % tiles * POST_TILE
            xcol = col + c
            part = pl.cast(values[band_row + row : band_row + row + 1, c : c + POST_TILE], pl.FP32)
            for lane in pl.range(HC_MULT):
                result = pl.mul(part, pl.read(post, [row, lane]))
                for src in pl.range(HC_MULT):
                    position = row * HC_MULT + src
                    val = flat[position : position + 1, xcol : xcol + POST_TILE]
                    weight = pl.read(comb, [row, src * HC_MULT + lane])
                    result = pl.add(result, pl.mul(val, weight))
                pos = row * HC_MULT + lane
                dst[pos : pos + 1, xcol : xcol + POST_TILE] = result
    return ready


@pl.jit.inline(auto_scope=False)
def write_post_tile(
    part: pl.Tile[[1, POST_TILE], pl.BF16], x: pl.Tensor, post: pl.Tensor, comb: pl.Tensor, out: pl.Tensor,
    row: pl.Scalar[pl.INDEX], col: pl.Scalar[pl.INDEX],
):
    at = row * HC_MULT
    value = pl.cast(part, pl.FP32)
    x0 = pl.load(x, [at, col], [1, POST_TILE])
    x1 = pl.load(x, [at + 1, col], [1, POST_TILE])
    x2 = pl.load(x, [at + 2, col], [1, POST_TILE])
    x3 = pl.load(x, [at + 3, col], [1, POST_TILE])
    for stream in pl.range(HC_MULT):
        result = pl.mul(value, pl.read(post, [row, stream]))
        result = pl.add(result, pl.mul(x0, pl.read(comb, [row, stream])))
        result = pl.add(result, pl.mul(x1, pl.read(comb, [row, HC_MULT + stream])))
        result = pl.add(result, pl.mul(x2, pl.read(comb, [row, 2 * HC_MULT + stream])))
        result = pl.add(result, pl.mul(x3, pl.read(comb, [row, 3 * HC_MULT + stream])))
        pl.store(result, [at + stream, col], out)


@pl.jit.inline(auto_scope=False)
def collective_post(
    local: pl.Tensor, x: pl.Tensor, post: pl.Tensor, comb: pl.Tensor, output: pl.Tensor,
    rs: pld.DistributedTensor, ag: pld.DistributedTensor, signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], epoch_state: pl.Tensor, tp: pl.constexpr, rows: pl.constexpr,
    width: pl.constexpr, mode: pl.constexpr, produced: pl.Scalar[pl.TASK_ID],
    mixes: pl.Scalar[pl.TASK_ID], epoch_offset: pl.Scalar[pl.INDEX],
):
    """Apply HC post exactly once per feature after the rank-ordered collective."""
    flat = pl.reshape(x, [M_TILE * HC_MULT, D])
    dst = pl.reshape(output, [M_TILE * HC_MULT, D])
    tiles = D // POST_TILE
    workers = pl.min(rows * tiles, 2 * pl.system.available_cluster_count())
    reusable = wait_reuse_after(signal, rank, epoch_state, tp, 2 * tp, 3 * tp, epoch_offset, produced)
    sent = send_partials(local, rs, signal, rank, epoch_state, 0, tp, rows, width, mode, produced, reusable, epoch_offset)
    consumed = sent
    if mode == "mesh":
        low, high = wait_peers_after(signal, rank, epoch_state, tp, 0, 3 * tp, 0, epoch_offset, sent)
        with pl.spmd(workers, name_hint="mesh_reduce_and_hc_post", deps=[sent, low, high, mixes]) as ready:
            epoch = pl.cast(pl.read(epoch_state, [0]) + epoch_offset, pl.INT32)
            lane = (epoch - 1) % LANES
            for item in pl.range(pl.tile.get_block_idx(), rows * tiles, workers):
                row = item // tiles
                col = item % tiles * POST_TILE
                part = sum_rank_tile(local, rs, rank, row, col, 0, col, lane, tp, rows)
                write_post_tile(part, flat, post, comb, dst, row, col)
        consumed = ready
    else:
        reduced, gathered, low_ag, high_ag = reduce_scatter_allgather(
            local, rs, ag, signal, rank, epoch_state, 0, tp, rows, width, sent, reusable, epoch_offset)
        with pl.spmd(workers, name_hint="ag_hc_post", deps=[gathered, low_ag, high_ag, mixes]) as ready:
            epoch = pl.cast(pl.read(epoch_state, [0]) + epoch_offset, pl.INT32)
            lane = (epoch - 1) % LANES
            for item in pl.range(pl.tile.get_block_idx(), rows * tiles, workers):
                row = item // tiles
                col = item % tiles * POST_TILE
                part = gathered_tile(reduced, ag, rank, row, col, lane, tp, rows, width)
                write_post_tile(part, flat, post, comb, dst, row, col)
        consumed = ready
    release_lane(signal, rank, epoch_state, tp, 2 * tp, 3 * tp, consumed, epoch_offset)


def golden_mixes(x_hc, weight, scale, bias):
    x = x_hc.float().flatten(-2)
    def round_hf32(value):
        return ((value.contiguous().view(torch.int32) + 4096) & -8192).view(torch.float32)
    coeff = (round_hf32(x) @ round_hf32(weight).T) * torch.rsqrt(x.square().mean(-1, keepdim=True) + RMS_EPS)
    pre, post, comb = (coeff * scale.repeat_interleave(torch.tensor([4, 4, 16])) + bias).split((4, 4, 16), -1)
    comb = comb.unflatten(-1, (HC_MULT, HC_MULT)).softmax(-1) + HC_EPS
    for step in range(HC_ITERS):
        if step:
            comb = comb / (comb.sum(-1, keepdim=True) + HC_EPS)
        comb = comb / (comb.sum(-2, keepdim=True) + HC_EPS)
    return pre.sigmoid() + HC_EPS, 2 * post.sigmoid(), comb


def golden_collapse(x_hc, incoming, norm):
    p = x_hc.float() * incoming.unsqueeze(-1)
    x = (p[:, 0] + p[:, 1]) + (p[:, 2] + p[:, 3])
    return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + RMS_EPS) * norm.float()).bfloat16()


def golden_post(values, x_hc, post, comb):
    return post.unsqueeze(-1) * values.float().unsqueeze(1) + comb.transpose(-1, -2) @ x_hc.float()


@pl.jit(auto_scope=False)
def hc_entry(
    x: pl.Tensor, incoming: pl.Tensor, norm: pl.Tensor, weight: pl.Tensor, scale: pl.Tensor,
    bias: pl.Tensor, sublayer: pl.Tensor, collapsed: pl.Out[pl.Tensor], next_pre: pl.Out[pl.Tensor],
    post: pl.Out[pl.Tensor], comb: pl.Out[pl.Tensor], y: pl.Out[pl.Tensor], rows: pl.constexpr,
):
    """Compile the independent HC collapse and next-mix branches."""
    next_pre, post, comb, mixes = hc_project(x, weight, scale, bias, next_pre, post, comb, rows)
    collapsed, _ = hc_collapse_norm(x, incoming, norm, collapsed, rows)
    no_input_dep = pl.system.task_invalid()
    hc_post_band(sublayer, x, post, comb, y, rows, D, 0, 0, no_input_dep, mixes, post[0], 0, 0)
    return collapsed, next_pre, post, comb, y


def build(g):
    return [
        TensorSpec("x", [M_TILE, HC_MULT, D], torch.float32),
        TensorSpec("incoming", [M_TILE, HC_MULT], torch.float32),
        TensorSpec("norm", [1, D], torch.bfloat16),
        TensorSpec("weight", [HC_MIX, HC_WIDTH], torch.float32),
        TensorSpec("scale", [1, 3], torch.float32),
        TensorSpec("bias", [1, HC_MIX], torch.float32),
        TensorSpec("sublayer", [g.rows, D], torch.bfloat16),
        TensorSpec("collapsed", [M_TILE, D], torch.bfloat16),
        TensorSpec("next_pre", [g.rows, HC_MULT], torch.float32),
        TensorSpec("post", [g.rows, HC_MULT], torch.float32),
        TensorSpec("comb", [g.rows, HC_MULT * HC_MULT], torch.float32),
        TensorSpec("y", [M_TILE, HC_MULT, D], torch.float32),
        ScalarSpec("rows", torch.int32, g.rows),
    ]


def check(g):
    rng = torch.Generator().manual_seed(21)
    x = torch.randn(g.rows, HC_MULT, D, generator=rng)
    zeros = torch.zeros(HC_MIX, HC_WIDTH)
    pre, post, comb = golden_mixes(x, zeros, torch.ones(3), torch.zeros(HC_MIX))
    torch.testing.assert_close(pre, torch.full_like(pre, 0.5 + HC_EPS))
    torch.testing.assert_close(post, torch.ones_like(post))
    torch.testing.assert_close(comb, torch.full_like(comb, 0.25), atol=1e-6, rtol=1e-6)
    collapsed = golden_collapse(x, pre, torch.ones(D))
    y = golden_post(collapsed, x, post, comb)
    banded = torch.cat([golden_post(v, r, post, comb) for v, r in zip(collapsed.chunk(g.tp, -1), x.chunk(g.tp, -1))], -1)
    torch.testing.assert_close(y, banded)


if __name__ == "__main__":
    validate(hc_entry, build, check)
