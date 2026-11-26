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

from models.deepseek_v4_1_flash_lowlat.collectives import COMM_MODES, LANES, golden_bands, mesh_band, publish_band, release_lane, wait_reuse_after
from models.deepseek_v4_1_flash_lowlat.config import D, DSPARK_SPEC_TOKENS, EXPERTS, HC_MIX, HC_MULT, ROUTE_TOPK
from models.deepseek_v4_1_flash_lowlat.decode_shapes import MAX_ROUTES, M_TILE, SIGNAL_WORDS, VERIFY_ROWS
from models.deepseek_v4_1_flash_lowlat.expert_routed import routed_band, routed_hidden
from models.deepseek_v4_1_flash_lowlat.expert_shared import shared_hidden
from models.deepseek_v4_1_flash_lowlat.gate import ROUTE_STRIDE, gate, route_group
from models.deepseek_v4_1_flash_lowlat.hc import hc_collapse_norm, hc_post_band, hc_project, rsag_post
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
    route_topk: pl.constexpr, max_routes: pl.constexpr,
):
    """Accumulate route entries in top-k order without narrowing W2 partials."""
    flat = pl.reshape(experts, [max_routes * M_TILE, width])
    tiles = width // COMBINE_TILE
    workers = pl.min(rows * tiles, 2 * pl.system.available_cluster_count())
    with pl.spmd(workers, name_hint="moe_combine_band", deps=[shared_ready, routed_ready], allow_early_resolve=True) as ready:
        for item in pl.range(pl.tile.get_block_idx(), rows * tiles, workers):
            row = item // tiles
            col = item % tiles * COMBINE_TILE
            acc = shared[row : row + 1, col : col + COMBINE_TILE]
            for choice in pl.range(route_topk):
                route = pl.read(reverse, [row, choice])
                if route >= 0:
                    part = flat[route : route + 1, col : col + COMBINE_TILE]
                    acc = pl.add(acc, part)
            out[row : row + 1, col : col + COMBINE_TILE] = acc
    return out, ready


@pl.jit.inline(auto_scope=False)
def moe_partial_band(
    h_shared: pl.Tensor, s_shared: pl.Tensor, shared_w2: pl.Tensor, shared_s2: pl.Tensor,
    h_routed: pl.Tensor, s_routed: pl.Tensor, w2: pl.Tensor, s2: pl.Tensor,
    experts: pl.Tensor, counts: pl.Tensor, tokens: pl.Tensor, reverse: pl.Tensor,
    rows: pl.constexpr, inter: pl.constexpr, width: pl.constexpr, col: pl.Scalar[pl.INDEX],
    shared_ready: pl.Scalar[pl.TASK_ID], routed_ready: pl.Scalar[pl.TASK_ID],
    route_topk: pl.constexpr, max_routes: pl.constexpr,
):
    shared = pl.create_tensor([M_TILE, width], dtype=pl.FP32)
    shared, projected_shared = project_band(
        h_shared, s_shared, shared_w2, shared_s2, shared, inter, D, width, SHARED_TILE, col, shared_ready)
    partial = pl.create_tensor([max_routes, M_TILE, width], dtype=pl.FP32)
    partial, projected_routed = routed_band(
        h_routed, s_routed, w2, s2, experts, counts, tokens, partial, inter, width, col, routed_ready, max_routes)
    band = pl.create_tensor([rows, width], dtype=pl.FP32)
    return combine_band(shared, partial, reverse, band, rows, width, projected_shared, projected_routed, route_topk, max_routes)


@pl.jit.inline(auto_scope=False)
def moe_layer(
    x: pl.Tensor, incoming: pl.Tensor, norm: pl.Tensor, linear: pl.Tensor,
    coeff_scale: pl.Tensor, coeff_bias: pl.Tensor, ones: pl.Tensor, active: pl.Tensor,
    router: pl.Tensor, router_bias: pl.Tensor,
    shared_w1: pl.Tensor, shared_s1: pl.Tensor, shared_w3: pl.Tensor, shared_s3: pl.Tensor,
    shared_w2: pl.Tensor, shared_s2: pl.Tensor,
    w1: pl.Tensor, s1: pl.Tensor, w3: pl.Tensor, s3: pl.Tensor, w2: pl.Tensor, s2: pl.Tensor,
    next_pre: pl.Tensor, output: pl.Tensor,
    rs: pld.DistributedTensor, ag: pld.DistributedTensor, signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], epoch_state: pl.Tensor,
    tp: pl.constexpr, rows: pl.constexpr, width: pl.constexpr, inter: pl.constexpr, valid: pl.constexpr,
    comm_mode: pl.constexpr,
    epoch_offset: pl.Scalar[pl.INDEX] = 0,
    experts_count: pl.constexpr = EXPERTS, route_topk: pl.constexpr = ROUTE_TOPK,
    max_routes: pl.constexpr = MAX_ROUTES,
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
    ids, weights, gated = gate(normalized, router, router_bias, ids, weights, rows, norm_ready,
                               experts_count, route_topk, active, rows == DSPARK_SPEC_TOKENS)
    experts = pl.create_tensor([1, 64], dtype=pl.INT32)
    counts = pl.create_tensor([1, 64], dtype=pl.INT32)
    tokens = pl.create_tensor([max_routes, M_TILE], dtype=pl.INT32)
    route_weights = pl.create_tensor([max_routes, M_TILE], dtype=pl.FP32)
    reverse = pl.create_tensor([rows, ROUTE_STRIDE], dtype=pl.INT32)
    routed = route_group(ids, weights, experts, counts, tokens, route_weights, reverse, rows, gated, route_topk, max_routes)
    h_routed, s_routed, routed_ready = routed_hidden(
        data, scales, w1, s1, w3, s3, experts, counts, tokens, route_weights, inter, valid, routed, quantized, max_routes)
    stride = tp * (tp + 2)
    ack_slot = tp * (tp + 1)
    reusable = wait_reuse_after(signal, rank, epoch_state, tp, ack_slot, stride, epoch_offset, norm_ready)
    consumed = pl.system.task_invalid()
    if comm_mode == "mesh":
        for owner in pl.range(tp):
            col = owner * width
            band, combined = moe_partial_band(
                h_shared, s_shared, shared_w2, shared_s2, h_routed, s_routed, w2, s2,
                experts, counts, tokens, reverse, rows, inter, width, col, shared_ready, routed_ready, route_topk, max_routes)
            reduced = pl.create_tensor([rows, width], dtype=pl.BF16)
            reduced, received = mesh_band(band, rs, signal, reduced, rank, epoch_state, owner,
                                          tp, rows, width, combined, reusable, epoch_offset)
            used = hc_post_band(reduced, x, post, comb, output, rows, width, 0, col, received, mixes, epoch_state, 0, epoch_offset)
            consumed = pl.system.task_dummy(deps=[consumed, used])
    else:
        outbound = pl.system.task_invalid()
        for offset in pl.range(1, tp):
            owner = pl.cast((rank + offset) % tp, pl.INT32)
            col = owner * width
            band, combined = moe_partial_band(
                h_shared, s_shared, shared_w2, shared_s2, h_routed, s_routed, w2, s2,
                experts, counts, tokens, reverse, rows, inter, width, col, shared_ready, routed_ready, route_topk, max_routes)
            sent = publish_band(band, rs, signal, rank, owner, epoch_state, owner * tp,
                         tp, rows, width, combined, reusable, epoch_offset)
            outbound = pl.system.task_dummy(deps=[outbound, sent])
        local_col = rank * width
        local, combined = moe_partial_band(
            h_shared, s_shared, shared_w2, shared_s2, h_routed, s_routed, w2, s2,
            experts, counts, tokens, reverse, rows, inter, width, local_col, shared_ready, routed_ready, route_topk, max_routes)
        consumed = rsag_post(local, x, post, comb, output, rs, ag, signal,
                             rank, epoch_state, tp, rows, width, combined, mixes, reusable, epoch_offset, outbound)
    release_lane(signal, rank, epoch_state, tp, ack_slot, stride, consumed, epoch_offset)
    return next_pre, output


@pl.jit(auto_scope=False)
def moe_rank(
    x: pl.Tensor, incoming: pl.Tensor, norm: pl.Tensor, linear: pl.Tensor,
    coeff_scale: pl.Tensor, coeff_bias: pl.Tensor, ones: pl.Tensor, active: pl.Tensor,
    router: pl.Tensor, router_bias: pl.Tensor,
    shared_w1: pl.Tensor, shared_s1: pl.Tensor, shared_w3: pl.Tensor, shared_s3: pl.Tensor,
    shared_w2: pl.Tensor, shared_s2: pl.Tensor,
    w1: pl.Tensor, s1: pl.Tensor, w3: pl.Tensor, s3: pl.Tensor, w2: pl.Tensor, s2: pl.Tensor,
    next_pre: pl.Out[pl.Tensor], output: pl.Out[pl.Tensor],
    rs: pld.DistributedTensor, ag: pld.DistributedTensor, signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], epoch_state: pl.Tensor,
    tp: pl.constexpr, rows: pl.constexpr, width: pl.constexpr, inter: pl.constexpr, valid: pl.constexpr,
    experts_count: pl.constexpr, route_topk: pl.constexpr, max_routes: pl.constexpr, comm_mode: pl.constexpr,
):
    return moe_layer(
        x, incoming, norm, linear, coeff_scale, coeff_bias, ones, active, router, router_bias,
        shared_w1, shared_s1, shared_w3, shared_s3, shared_w2, shared_s2,
        w1, s1, w3, s3, w2, s2, next_pre, output, rs, ag, signal, rank, epoch_state,
        tp, rows, width, inter, valid, comm_mode, 0, experts_count, route_topk, max_routes,
    )


@pl.jit.host
def moe_entry(
    x: pl.Tensor, incoming: pl.Tensor, norm: pl.Tensor, linear: pl.Tensor,
    coeff_scale: pl.Tensor, coeff_bias: pl.Tensor, ones: pl.Tensor, active: pl.Tensor,
    router: pl.Tensor, router_bias: pl.Tensor,
    shared_w1: pl.Tensor, shared_s1: pl.Tensor, shared_w3: pl.Tensor, shared_s3: pl.Tensor,
    shared_w2: pl.Tensor, shared_s2: pl.Tensor,
    w1: pl.Tensor, s1: pl.Tensor, w3: pl.Tensor, s3: pl.Tensor, w2: pl.Tensor, s2: pl.Tensor,
    next_pre: pl.Out[pl.Tensor], output: pl.Out[pl.Tensor], epoch_state: pl.Tensor,
    tp: pl.constexpr, rows: pl.constexpr, width: pl.constexpr, inter: pl.constexpr, valid: pl.constexpr,
    experts_count: pl.constexpr, route_topk: pl.constexpr, max_routes: pl.constexpr, comm_mode: pl.constexpr,
):
    """Compile the TP MoE sublayer with an independent band publication DAG."""
    rs_rows = LANES * tp * rows
    if comm_mode == "mesh":
        rs_rows = LANES * tp * tp * rows
    ag_rows = LANES * tp * rows
    sig_rows = LANES * tp * (tp + 2)
    rs_handle = pld.alloc_window_buffer([rs_rows, width], dtype=pl.FP32)
    ag_handle = pld.alloc_window_buffer([ag_rows, width], dtype=pl.BF16)
    sig_handle = pld.alloc_window_buffer([sig_rows, SIGNAL_WORDS], dtype=pl.INT32)
    for rank in pl.range(pld.world_size()):
        rs = pld.window(rs_handle, [rs_rows, width], dtype=pl.FP32)
        ag = pld.window(ag_handle, [ag_rows, width], dtype=pl.BF16)
        signal = pld.window(sig_handle, [sig_rows, SIGNAL_WORDS], dtype=pl.INT32)
        moe_rank(
            x[rank], incoming[rank], norm[rank], linear[rank], coeff_scale[rank], coeff_bias[rank],
            ones[rank], active[rank], router[rank], router_bias[rank],
            shared_w1[rank], shared_s1[rank], shared_w3[rank], shared_s3[rank], shared_w2[rank], shared_s2[rank],
            w1[rank], s1[rank], w3[rank], s3[rank], w2[rank], s2[rank],
            next_pre[rank], output[rank], rs, ag, signal, rank, epoch_state[rank], tp, rows, width, inter, valid,
            experts_count, route_topk, max_routes, comm_mode, device=rank,
        )
    return next_pre, output


def build(g):
    experts, tp = g.experts_count, g.tp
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
        ("w1", (experts, D * k // 2), torch.uint8), ("s1", (experts, D // 32, k), torch.uint8),
        ("w3", (experts, D * k // 2), torch.uint8), ("s3", (experts, D // 32, k), torch.uint8),
        ("w2", (experts, k * D // 2), torch.uint8), ("s2", (experts, k // 32, D), torch.uint8),
        ("next_pre", (g.rows, HC_MULT), torch.float32),
        ("output", (M_TILE, HC_MULT, D), torch.float32),
    ]
    scalars = [("tp", tp), ("rows", g.rows), ("width", g.local_d), ("inter", k), ("valid", g.inter_valid), ("experts_count", g.experts_count),
               ("route_topk", g.route_topk), ("max_routes", g.max_routes)]
    return [
        *(TensorSpec(name, [tp, *shape], dtype) for name, shape, dtype in specs),
        TensorSpec("epoch_state", [tp, 1], torch.int32, init_value=torch.ones),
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
    for mode in COMM_MODES:
        received = golden_bands(ranks, mode)
        for result in received:
            torch.testing.assert_close(golden_post(result, residual, post, comb), reference, rtol=0, atol=0)
    output = []
    for p, x in zip(ranks.chunk(g.tp, -1), residual.chunk(g.tp, -1), strict=True):
        band = rank_sum(p).bfloat16()
        output.append(golden_post(band, x, post, comb))
    torch.testing.assert_close(torch.cat(output, -1), reference, rtol=0, atol=0)


if __name__ == "__main__":
    validate(moe_entry, build, check, distributed=True, comm_modes=COMM_MODES,
             row_choices=(*VERIFY_ROWS, DSPARK_SPEC_TOKENS))
