# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# ci: no-sim
"""Banded tensor-parallel MoE with early shared-expert and mHC branches."""

import pypto.language as pl
import pypto.language.distributed as pld
import torch
from golden import ScalarSpec, TensorSpec

from models.deepseek_v4_1_flash_lowlat.collectives import allgather_publish, publish_band, reduce_owner, wait_band
from models.deepseek_v4_1_flash_lowlat.config import D, EXPERTS, HC_MIX, HC_MULT, ROUTE_TOPK
from models.deepseek_v4_1_flash_lowlat.decode_shapes import MAX_ROUTES, M_TILE, SIGNAL_WORDS
from models.deepseek_v4_1_flash_lowlat.expert_routed import routed_band, routed_hidden
from models.deepseek_v4_1_flash_lowlat.expert_shared import shared_hidden
from models.deepseek_v4_1_flash_lowlat.gate import ROUTE_STRIDE, gate, route_group
from models.deepseek_v4_1_flash_lowlat.hc import hc_collapse_norm, hc_post_band, hc_project
from models.deepseek_v4_1_flash_lowlat.projection import project_band, quantize
from models.deepseek_v4_1_flash_lowlat.utils import FP8
from models.deepseek_v4_1_flash_lowlat.validation import validate

COMBINE_TILE = 128
SHARED_TILE = 160


@pl.jit.inline(auto_scope=False)
def combine_band(
    shared: pl.Tensor, experts: pl.Tensor, reverse: pl.Tensor, out: pl.Tensor,
    rows: pl.constexpr, width: pl.constexpr,
    shared_ready: pl.Scalar[pl.TASK_ID], routed_ready: pl.Scalar[pl.TASK_ID],
):
    """Accumulate route entries in top-k order without narrowing W2 partials."""
    flat = pl.reshape(experts, [MAX_ROUTES * M_TILE, width])
    tiles = width // COMBINE_TILE
    workers = pl.min(rows * tiles, 2 * pl.system.available_cluster_count())
    with pl.spmd(workers, name_hint="moe_combine_band", deps=[shared_ready, routed_ready]) as ready:
        for item in pl.range(pl.tile.get_block_idx(), rows * tiles, workers):
            row = item // tiles
            col = item % tiles * COMBINE_TILE
            acc = shared[row : row + 1, col : col + COMBINE_TILE]
            for choice in pl.range(ROUTE_TOPK):
                route = pl.read(reverse, [row, choice])
                if route >= 0:
                    part = flat[route : route + 1, col : col + COMBINE_TILE]
                    acc = pl.add(acc, part)
            out[row : row + 1, col : col + COMBINE_TILE] = acc
    return out, ready


@pl.jit(auto_scope=False)
def moe_rank(
    x: pl.Tensor, incoming: pl.Tensor, norm: pl.Tensor, linear: pl.Tensor,
    coeff_scale: pl.Tensor, coeff_bias: pl.Tensor, ones: pl.Tensor, active: pl.Tensor,
    router: pl.Tensor, router_bias: pl.Tensor,
    shared_w1: pl.Tensor, shared_s1: pl.Tensor, shared_w3: pl.Tensor, shared_s3: pl.Tensor,
    shared_w2: pl.Tensor, shared_s2: pl.Tensor,
    w1: pl.Tensor, s1: pl.Tensor, w3: pl.Tensor, s3: pl.Tensor, w2: pl.Tensor, s2: pl.Tensor,
    next_pre: pl.Out[pl.Tensor], output: pl.Out[pl.Tensor],
    rs: pld.DistributedTensor, rs_signal: pld.DistributedTensor,
    ag: pld.DistributedTensor, ag_signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32],
    tp: pl.constexpr, rows: pl.constexpr, width: pl.constexpr, inter: pl.constexpr, valid: pl.constexpr,
):
    """Overlap independent branches and publish each remote band before the local band."""
    post = pl.create_tensor([rows, HC_MULT], dtype=pl.FP32)
    comb = pl.create_tensor([rows, HC_MULT * HC_MULT], dtype=pl.FP32)
    next_pre, post, comb, mixes = hc_project(x, linear, coeff_scale, coeff_bias, next_pre, post, comb, rows)
    normalized = pl.create_tensor([M_TILE, D], dtype=pl.BF16)
    normalized, norm_ready = hc_collapse_norm(x, incoming, norm, normalized, rows)
    data, scales, quantized = quantize(normalized, ones, active, D, norm_ready)
    h_shared, s_shared, shared_ready = shared_hidden(
        data, scales, ones, active, shared_w1, shared_s1, shared_w3, shared_s3, inter, valid, quantized)
    ids = pl.create_tensor([rows, ROUTE_STRIDE], dtype=pl.INT32)
    weights = pl.create_tensor([rows, ROUTE_STRIDE], dtype=pl.FP32)
    ids, weights, gated = gate(normalized, router, router_bias, ids, weights, rows, norm_ready)
    experts = pl.create_tensor([1, 64], dtype=pl.INT32)
    counts = pl.create_tensor([1, 64], dtype=pl.INT32)
    tokens = pl.create_tensor([MAX_ROUTES, M_TILE], dtype=pl.INT32)
    route_weights = pl.create_tensor([MAX_ROUTES, M_TILE], dtype=pl.FP32)
    reverse = pl.create_tensor([rows, ROUTE_STRIDE], dtype=pl.INT32)
    routed = route_group(ids, weights, experts, counts, tokens, route_weights, reverse, rows, gated)
    h_routed, s_routed, routed_ready = routed_hidden(
        data, scales, w1, s1, w3, s3, experts, counts, tokens, route_weights, inter, valid, routed, quantized)
    local_sent = pl.system.task_invalid()
    for offset in pl.range(1, tp + 1):
        owner = pl.cast((rank + offset) % tp, pl.INT32)
        col = owner * width
        shared = pl.create_tensor([M_TILE, width], dtype=pl.FP32)
        shared, projected_shared = project_band(
            h_shared, s_shared, shared_w2, shared_s2, shared, inter, D, width, SHARED_TILE, col, shared_ready)
        partial = pl.create_tensor([MAX_ROUTES, M_TILE, width], dtype=pl.FP32)
        partial, projected_routed = routed_band(
            h_routed, s_routed, w2, s2, experts, counts, tokens, partial, inter, width, col, routed_ready)
        band = pl.create_tensor([rows, width], dtype=pl.FP32)
        band, combined = combine_band(shared, partial, reverse, band, rows, width, projected_shared, projected_routed)
        local_sent = publish_band(band, rs, rs_signal, rank, owner, epoch, rows, width, combined)
    reduced = pl.create_tensor([rows, width], dtype=pl.BF16)
    reduced, ready = reduce_owner(rs, rs_signal, reduced, rank, epoch, tp, rows, width, local_sent)
    allgather_publish(reduced, ag, ag_signal, rank, epoch, tp, rows, width, COMBINE_TILE, ready)
    for owner in pl.range(tp):
        received = wait_band(ag_signal, owner, epoch)
        hc_post_band(ag, x, post, comb, output, rows, width, owner * rows, owner * width, received, mixes)
    return next_pre, output


@pl.jit.host
def moe_entry(
    x: pl.Tensor, incoming: pl.Tensor, norm: pl.Tensor, linear: pl.Tensor,
    coeff_scale: pl.Tensor, coeff_bias: pl.Tensor, ones: pl.Tensor, active: pl.Tensor,
    router: pl.Tensor, router_bias: pl.Tensor,
    shared_w1: pl.Tensor, shared_s1: pl.Tensor, shared_w3: pl.Tensor, shared_s3: pl.Tensor,
    shared_w2: pl.Tensor, shared_s2: pl.Tensor,
    w1: pl.Tensor, s1: pl.Tensor, w3: pl.Tensor, s3: pl.Tensor, w2: pl.Tensor, s2: pl.Tensor,
    next_pre: pl.Out[pl.Tensor], output: pl.Out[pl.Tensor],
    tp: pl.constexpr, rows: pl.constexpr, width: pl.constexpr, inter: pl.constexpr, valid: pl.constexpr,
):
    """Compile the TP MoE sublayer with an independent band publication DAG."""
    rs_handle = pld.alloc_window_buffer([tp * rows, width], dtype=pl.FP32)
    ag_handle = pld.alloc_window_buffer([tp * rows, width], dtype=pl.BF16)
    rs_sig_handle = pld.alloc_window_buffer([tp, SIGNAL_WORDS], dtype=pl.INT32)
    ag_sig_handle = pld.alloc_window_buffer([tp, SIGNAL_WORDS], dtype=pl.INT32)
    for rank in pl.range(pld.world_size()):
        rs = pld.window(rs_handle, [tp * rows, width], dtype=pl.FP32)
        ag = pld.window(ag_handle, [tp * rows, width], dtype=pl.BF16)
        rs_signal = pld.window(rs_sig_handle, [tp, SIGNAL_WORDS], dtype=pl.INT32)
        ag_signal = pld.window(ag_sig_handle, [tp, SIGNAL_WORDS], dtype=pl.INT32)
        moe_rank(
            x[rank], incoming[rank], norm[rank], linear[rank], coeff_scale[rank], coeff_bias[rank],
            ones[rank], active[rank], router[rank], router_bias[rank],
            shared_w1[rank], shared_s1[rank], shared_w3[rank], shared_s3[rank], shared_w2[rank], shared_s2[rank],
            w1[rank], s1[rank], w3[rank], s3[rank], w2[rank], s2[rank],
            next_pre[rank], output[rank], rs, rs_signal, ag, ag_signal, rank, 1,
            tp, rows, width, inter, valid, device=rank,
        )
    return next_pre, output


def build(g):
    experts, tp = EXPERTS, g.tp
    k = g.inter_pad
    specs = [
        ("x", (M_TILE, HC_MULT, D), torch.float32),
        ("incoming", (M_TILE, HC_MULT), torch.float32),
        ("norm", (1, D), torch.bfloat16),
        ("linear", (HC_MIX, HC_MULT * D), torch.float32),
        ("coeff_scale", (1, 3), torch.float32),
        ("coeff_bias", (1, HC_MIX), torch.float32),
        ("ones", (1, M_TILE), torch.float32),
        ("active", (1, 8), torch.int32),
        ("router", (experts, D), torch.bfloat16),
        ("router_bias", (1, experts), torch.float32),
        ("shared_w1", (D, k), FP8), ("shared_s1", (D // 32, k), torch.uint8),
        ("shared_w3", (D, k), FP8), ("shared_s3", (D // 32, k), torch.uint8),
        ("shared_w2", (k, D), FP8), ("shared_s2", (k // 32, D), torch.uint8),
        ("w1", (experts, D, k // 2), torch.uint8), ("s1", (experts, D // 32, k), torch.uint8),
        ("w3", (experts, D, k // 2), torch.uint8), ("s3", (experts, D // 32, k), torch.uint8),
        ("w2", (experts, k, D // 2), torch.uint8), ("s2", (experts, k // 32, D), torch.uint8),
        ("next_pre", (g.rows, HC_MULT), torch.float32),
        ("output", (M_TILE, HC_MULT, D), torch.float32),
    ]
    scalars = [("tp", tp), ("rows", g.rows), ("width", g.local_d), ("inter", k), ("valid", g.inter_valid)]
    return [
        *(TensorSpec(name, [tp, *shape], dtype) for name, shape, dtype in specs),
        *(ScalarSpec(name, torch.int32, value) for name, value in scalars),
    ]


def check(g):
    from models.deepseek_v4_1_flash_lowlat.collectives import rank_sum
    from models.deepseek_v4_1_flash_lowlat.expert_routed import check as check_routed
    from models.deepseek_v4_1_flash_lowlat.expert_shared import check as check_shared
    from models.deepseek_v4_1_flash_lowlat.hc import golden_post

    check_routed(g)
    check_shared(g)
    rng = torch.Generator().manual_seed(9)
    ranks = torch.randn(g.tp, g.rows, D, generator=rng)
    residual = torch.randn(g.rows, HC_MULT, D, generator=rng)
    post = torch.rand(g.rows, HC_MULT, generator=rng)
    comb = torch.rand(g.rows, HC_MULT, HC_MULT, generator=rng)
    reference = golden_post(rank_sum(ranks).bfloat16(), residual, post, comb)
    output = []
    for p, x in zip(ranks.chunk(g.tp, -1), residual.chunk(g.tp, -1), strict=True):
        band = rank_sum(p).bfloat16()
        output.append(golden_post(band, x, post, comb))
    torch.testing.assert_close(torch.cat(output, -1), reference, rtol=0, atol=0)


if __name__ == "__main__":
    validate(moe_entry, build, check, distributed=True)
