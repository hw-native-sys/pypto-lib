# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Entry-launched mHC coefficients, parallel collapse, and band expansion."""

import os

import pypto.language as pl
import pypto.language.distributed as pld
import torch
from golden import ScalarSpec, TensorSpec
from pypto.runtime import pto_isa_include_dir

from models.deepseek_v4_1_flash_lowlat.collectives import (
    LANES, MESH_DIRECT_BF16, MESH_LOCAL_WORDS, MESH_PACKED, MESH_STRATEGY, MESH_WIRE_WORDS, exchange_mesh, mesh_publish,
    reduce_scatter_allgather, send_mesh_rows, send_overlap_mesh_rows, send_partials,
)
from models.deepseek_v4_1_flash_lowlat.config import D, HC_EPS, HC_ITERS, HC_MIX, HC_MULT, RMS_EPS
from models.deepseek_v4_1_flash_lowlat.decode_shapes import M_TILE
from models.deepseek_v4_1_flash_lowlat.projection import KERNELS, rms_quant
from models.deepseek_v4_1_flash_lowlat.validation import validate

HC_WIDTH = D * HC_MULT
COEFF_TILE = 32
LINEAR_SPLITS = 32
RMS_TILE = 256
POST_TILE = 128
RMS_PANELS = 20
MESH_POLL = os.environ.get("DSPARK_MESH_POLL", "0") == "1"
MESH_POLL_SHARDS = 2
MESH_OVERLAP = MESH_POLL and (MESH_STRATEGY == 0 or MESH_DIRECT_BF16)
SPLIT_RMS = int(
    MESH_POLL and MESH_DIRECT_BF16 and os.environ.get("DSPARK_MOE_LAYOUT") == "ep8"
    and os.environ.get("DSPARK_SPLIT_RMS", "0") == "1"
)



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
    with pl.spmd(1, name_hint="embed_identity_mix", allow_early_resolve=True):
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


@pl.jit.extern(core_type="aiv", source=KERNELS / "hc_stream_rms.cpp", include_dirs=(pto_isa_include_dir(),))
def _hc_stream_rms(x: pl.Tensor, squares: pl.Out[pl.Tensor], rows: pl.Scalar[pl.INDEX]) -> pl.Tensor:
    return squares


@pl.jit.extern(core_type="aiv", source=KERNELS / "hc_sinkhorn.cpp", include_dirs=(pto_isa_include_dir(),))
def _hc_sinkhorn(
    parts: pl.Tensor, squares: pl.Tensor, scale: pl.Tensor, bias: pl.Tensor,
    pre: pl.Out[pl.Tensor], post: pl.Out[pl.Tensor], comb: pl.Out[pl.Tensor],
    rows: pl.Scalar[pl.INDEX], eps: pl.Scalar[pl.FP32], iters: pl.Scalar[pl.INDEX],
    splits: pl.Scalar[pl.INDEX], leading_rows: pl.Scalar[pl.INDEX],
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
    linear_workers = pl.min(16, pl.system.available_cluster_count())
    with pl.spmd(linear_workers, name_hint="hc_linear", allow_early_resolve=True) as projected:
        parts = _hc_linear(x, weight, parts, rows, M_TILE)
    squares = pl.create_tensor([rows, RMS_PANELS], dtype=pl.FP32)
    rms_workers = pl.min(pl.min(rows * RMS_PANELS, 16), pl.system.available_aiv_count())
    with pl.spmd(rms_workers, name_hint="hc_stream_rms", allow_early_resolve=True) as stats:
        squares = _hc_stream_rms(x, squares, rows)
    with pl.spmd(rows, name_hint="hc_sinkhorn", deps=[projected, stats], allow_early_resolve=True) as ready:
        pre, post, comb = _hc_sinkhorn(parts, squares, scale, bias, pre, post, comb, rows,
                                       HC_EPS, HC_ITERS, LINEAR_SPLITS, M_TILE)
    return pre, post, comb, ready


@pl.jit.inline(auto_scope=False)
def hc_collapse_norm(
    x_hc: pl.Tensor, incoming: pl.Tensor, norm: pl.Tensor, output: pl.Tensor, rows: pl.constexpr,
):
    """Collapse and normalize the head input in one vector launch."""
    start = pl.system.task_invalid()
    output, _payload, _scales, ready = rms_quant(x_hc, incoming, norm, norm, output, D, rows, 1, 0, start)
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


@pl.jit.extern(core_type="aiv", source=KERNELS / "mesh_hc_post.cpp", include_dirs=(pto_isa_include_dir(),))
def _mesh_post(
    local: pl.Tensor, rs: pld.DistributedTensor, x: pl.Tensor, post: pl.Tensor, comb: pl.Tensor,
    epoch: pl.Tensor, out: pl.Out[pl.Tensor], rank: pl.Scalar[pl.INT32], tp: pl.Scalar[pl.INDEX],
    rows: pl.Scalar[pl.INDEX], offset: pl.Scalar[pl.INT32], strategy: pl.Scalar[pl.INDEX],
) -> pl.Tensor:
    return out


@pl.jit.extern(core_type="aiv", source=KERNELS / "mesh_poll_hc_post.cpp", include_dirs=(pto_isa_include_dir(),))
def _mesh_poll_post(
    local: pl.Tensor, rs: pld.DistributedTensor, signal: pld.DistributedTensor,
    x: pl.Tensor, post: pl.Tensor, comb: pl.Tensor, epoch: pl.Tensor, out: pl.Out[pl.Tensor],
    rank: pl.Scalar[pl.INT32], tp: pl.Scalar[pl.INDEX], rows: pl.Scalar[pl.INDEX],
    offset: pl.Scalar[pl.INT32], strategy: pl.Scalar[pl.INDEX], shards: pl.Scalar[pl.INDEX],
) -> pl.Tensor:
    return out


@pl.jit.extern(core_type="aiv", source=KERNELS / "mesh_poll_post_rms_stats.cpp", include_dirs=(pto_isa_include_dir(),))
def _mesh_poll_post_rms_stats(
    local: pl.Tensor, rs: pld.DistributedTensor, signal: pld.DistributedTensor,
    x: pl.Tensor, post: pl.Tensor, comb: pl.Tensor, epoch: pl.Tensor, out: pl.Out[pl.Tensor],
    incoming: pl.Tensor, collapsed: pl.Out[pl.Tensor], squares: pl.Out[pl.Tensor],
    rank: pl.Scalar[pl.INT32], tp: pl.Scalar[pl.INDEX], rows: pl.Scalar[pl.INDEX], offset: pl.Scalar[pl.INT32],
) -> tuple[pl.Tensor, pl.Tensor, pl.Tensor]:
    return out, collapsed, squares


@pl.jit.extern(core_type="aiv", source=KERNELS / "ag_hc_post.cpp", include_dirs=(pto_isa_include_dir(),))
def _ag_post(
    local: pl.Tensor, ag: pld.DistributedTensor, x: pl.Tensor, post: pl.Tensor, comb: pl.Tensor,
    epoch: pl.Tensor, out: pl.Out[pl.Tensor], rank: pl.Scalar[pl.INT32], tp: pl.Scalar[pl.INDEX],
    rows: pl.Scalar[pl.INDEX], offset: pl.Scalar[pl.INT32], width: pl.Scalar[pl.INDEX],
) -> pl.Tensor:
    return out


@pl.jit.inline(auto_scope=False)
def collective_post(
    local: pl.Tensor, x: pl.Tensor, post: pl.Tensor, comb: pl.Tensor, output: pl.Tensor,
    rs: pld.DistributedTensor, ag: pld.DistributedTensor, signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], epoch_state: pl.Tensor, tp: pl.constexpr, rows: pl.constexpr,
    width: pl.constexpr, mode: pl.constexpr, produced: pl.Scalar[pl.TASK_ID],
    mixes: pl.Scalar[pl.TASK_ID], epoch_offset: pl.Scalar[pl.INDEX],
    previous: pl.Scalar[pl.TASK_ID] = None,
    next_pre: pl.Tensor = None, collapsed: pl.Tensor = None, squares: pl.Tensor = None,
    prepare_rms: pl.Scalar[pl.INDEX] = 0,
):
    """Apply HC post exactly once per feature after the rank-ordered collective."""
    sent = pl.system.task_invalid()
    if mode == "mesh":
        strategy = MESH_STRATEGY % 2
        if tp == 8:
            strategy = MESH_STRATEGY
        mesh_workers = pl.min(rows * (D // 256), 2 * pl.system.available_cluster_count())
        step = pl.cast(epoch_offset, pl.INT32)
        if MESH_POLL and tp == 8 and (MESH_STRATEGY == 0 or MESH_DIRECT_BF16):
            shards = 0
            if MESH_STRATEGY == 0 and rows >= MESH_POLL_SHARDS:
                shards = MESH_POLL_SHARDS
            slots = pl.system.available_aiv_count()
            recv_workers = pl.min(pl.min(rows * (D // 256), 32), slots)
            if MESH_OVERLAP:
                if MESH_STRATEGY == 0 and rows >= MESH_POLL_SHARDS:
                    sent = send_overlap_mesh_rows(local, rs, signal, rank, epoch_state, tp, rows, MESH_POLL_SHARDS,
                                                  MESH_WIRE_WORDS, produced, epoch_offset, previous)
                else:
                    sent = send_overlap_mesh_rows(local, rs, signal, rank, epoch_state, tp, rows, 1,
                                                  MESH_LOCAL_WORDS, produced, epoch_offset, previous)
                if SPLIT_RMS != 0 and prepare_rms != 0:
                    with pl.spmd(32, name_hint="mesh_post_rms_stats", deps=[produced, mixes], allow_early_resolve=True):
                        _mesh_poll_post_rms_stats(local, rs, signal, x, post, comb, epoch_state, output,
                                                  next_pre, collapsed, squares, rank, tp, rows, step)
                else:
                    with pl.spmd(recv_workers, name_hint="mesh_reduce_and_hc_post", deps=[produced, mixes],
                                 allow_early_resolve=True):
                        _mesh_poll_post(local, rs, signal, x, post, comb, epoch_state, output,
                                        rank, tp, rows, step, strategy, shards)
            else:
                if MESH_STRATEGY == 0 and rows >= MESH_POLL_SHARDS:
                    sent = send_mesh_rows(local, rs, signal, rank, epoch_state, tp, rows, MESH_POLL_SHARDS,
                                          MESH_WIRE_WORDS, produced, epoch_offset)
                else:
                    sent = send_partials(local, rs, signal, rank, epoch_state, 0, tp, rows, width, "mesh",
                                         produced, epoch_offset)
                with pl.spmd(recv_workers, name_hint="mesh_reduce_and_hc_post", deps=[sent, mixes],
                             allow_early_resolve=True):
                    _mesh_poll_post(local, rs, signal, x, post, comb, epoch_state, output,
                                    rank, tp, rows, step, strategy, shards)
        elif MESH_DIRECT_BF16 and tp > 1:
            sent, low, high = exchange_mesh(local, local, rs, signal, rank, epoch_state, 0,
                                            tp, rows, width, produced, epoch_offset, mixes)
            with pl.spmd(mesh_workers, name_hint="mesh_reduce_and_hc_post", deps=[sent, low, high, mixes],
                         allow_early_resolve=True):
                _mesh_post(local, rs, x, post, comb, epoch_state, output, rank, tp, rows, step, 1)
        else:
            wire = pl.create_tensor([rows, MESH_WIRE_WORDS], dtype=pl.FP32)
            group = pl.create_tensor([rows, MESH_WIRE_WORDS], dtype=pl.FP32)
            sent, low, high = mesh_publish(
                local, wire, group, rs, signal, rank, epoch_state, 0, tp, rows, width, produced, epoch_offset, mixes)
            if MESH_STRATEGY >= 2 and tp == 8:
                with pl.spmd(mesh_workers, name_hint="mesh_reduce_and_hc_post", deps=[sent, low, high, mixes],
                             allow_early_resolve=True):
                    _mesh_post(group, rs, x, post, comb, epoch_state, output, rank, tp, rows, step, strategy)
            elif MESH_PACKED:
                with pl.spmd(mesh_workers, name_hint="mesh_reduce_and_hc_post", deps=[sent, low, high, mixes],
                             allow_early_resolve=True):
                    _mesh_post(wire, rs, x, post, comb, epoch_state, output, rank, tp, rows, step, strategy)
            else:
                with pl.spmd(mesh_workers, name_hint="mesh_reduce_and_hc_post", deps=[sent, low, high, mixes],
                             allow_early_resolve=True):
                    _mesh_post(local, rs, x, post, comb, epoch_state, output, rank, tp, rows, step, strategy)
    else:
        sent = send_partials(local, rs, signal, rank, epoch_state, 0, tp, rows, width, "rsag",
                             produced, epoch_offset)
        reduced, gathered, low_ag, high_ag = reduce_scatter_allgather(
            local, rs, ag, signal, rank, epoch_state, 0, tp, rows, width, sent, epoch_offset)
        workers = pl.min(rows * (D // 320), 2 * pl.system.available_cluster_count())
        step = pl.cast(epoch_offset, pl.INT32)
        with pl.spmd(workers, name_hint="ag_hc_post", deps=[gathered, low_ag, high_ag, mixes]):
            output = _ag_post(reduced, ag, x, post, comb, epoch_state, output, rank, tp, rows, step, width)
    return sent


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
