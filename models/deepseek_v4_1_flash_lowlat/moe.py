# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# ci: no-sim
"""Tensor-parallel MoE with early shared-expert and mHC branches."""

import os
from pathlib import Path
from typing import NamedTuple

import pypto.language as pl
import pypto.language.distributed as pld
import torch
from golden import ScalarSpec, TensorSpec
from pypto.runtime import pto_isa_include_dir

from models.deepseek_v4_1_flash_lowlat.collectives import (
    COMM_MODES, LANES, MESH_DIRECT_BF16, MESH_LOCAL_WORDS, golden_bands,
)
from models.deepseek_v4_1_flash_lowlat.config import D, DSPARK_SPEC_TOKENS, EXPERTS, HC_MIX, HC_MULT, ROUTE_TOPK
from models.deepseek_v4_1_flash_lowlat.decode_shapes import (
    MAX_ROUTES, MOE_EXPERT_GROUPS, M_TILE, MX_K_ALIGNMENT, SIGNAL_WORDS, VERIFY_ROWS,
)
from models.deepseek_v4_1_flash_lowlat.expert_routed import routed_hidden
from models.deepseek_v4_1_flash_lowlat.expert_shared import SHARED_W13_CLUSTERS, shared_down, shared_hidden
from models.deepseek_v4_1_flash_lowlat.gate import GATE_SCORE_CLUSTERS, ROUTE_STRIDE, gate_route, gate_scores
from models.deepseek_v4_1_flash_lowlat.hc import POST_TILE, SPLIT_RMS, collective_post, hc_project
from models.deepseek_v4_1_flash_lowlat.projection import KERNELS, rms_input_buffers, rms_quant, rms_quant_prepared
from models.deepseek_v4_1_flash_lowlat.utils import FP8
from models.deepseek_v4_1_flash_lowlat.validation import validate

DIRECT_BF16 = int(MESH_DIRECT_BF16)
PARALLEL_GATE_SHARED = MOE_EXPERT_GROUPS == 8
MOE_GATE_CLUSTERS = 24 if PARALLEL_GATE_SHARED else GATE_SCORE_CLUSTERS
MOE_SHARED_CLUSTERS = SHARED_W13_CLUSTERS // 2 if PARALLEL_GATE_SHARED else SHARED_W13_CLUSTERS

W2_SOURCE = KERNELS / "moe_w2_combine.cpp"


class OptionBMk2(NamedTuple):
    """Device header and packed MXFP4 payloads for one Option B layer and rank."""

    device_header: Path
    w1: torch.Tensor
    w3: torch.Tensor
    w2: torch.Tensor


def _pack_optionb_mk2_payload(source: torch.Tensor, k: int, width: int, band: int) -> torch.Tensor:
    if source.device.type != "cpu" or source.dtype != torch.uint8 or source.ndim != 2:
        raise ValueError("Option B MK2 expects a CPU uint8 [experts, packed bytes] payload")
    if source.shape[1] != k * width // 2:
        raise ValueError("Option B MK2 payload has the wrong packed size")
    experts = source.shape[0]
    packed = torch.empty_like(source, memory_format=torch.contiguous_format)
    for begin in range(0, width, band):
        end = begin + band
        col = begin
        while col < end:
            panel = min(256, end - col)
            first, last = col * k // 2, (col + panel) * k // 2
            raw = source[:, first:last].reshape(experts, k // 128, 8, 16, panel // 32, 16)
            codes = torch.stack((raw & 15, raw >> 4), dim=-1)
            fractals = codes.permute(0, 1, 4, 2, 3, 5, 6).reshape(experts, k // 128, panel // 32, 8, 512)
            packed[:, first:last] = (fractals[..., :256] | (fractals[..., 256:] << 4)).flatten(1)
            col += panel
    return packed


def prepare_optionb_mk2(w1: torch.Tensor, w3: torch.Tensor, w2: torch.Tensor) -> OptionBMk2 | None:
    """Prepare stock panel-packed EP8 weights for the opt-in native layer ABI.

    Bind the returned payloads to the W1, W3 and W2 slots in ``mk2_args``.
    Keep the original E8M0 scales in the scale slots and use ``device_header``
    for the native MIX translation unit. A disabled result leaves ``RunMk2`` clear.
    """
    if os.getenv("DSPARK_MK2", "0") != "1":
        return None
    if any(weight.ndim != 2 for weight in (w1, w3, w2)) or not (w1.shape[0] == w3.shape[0] == w2.shape[0]):
        raise ValueError("Option B MK2 routed payloads must share the same expert axis")
    inter = 2304
    return OptionBMk2(
        KERNELS / "mk2_moe_resident.hpp",
        _pack_optionb_mk2_payload(w1, D, inter, inter),
        _pack_optionb_mk2_payload(w3, D, inter, inter),
        _pack_optionb_mk2_payload(w2, inter, D, D // 8),
    )


@pl.jit.extern(core_type="mixed", aic_source=W2_SOURCE, aiv_source=W2_SOURCE, dual_aiv_dispatch=True,
               include_dirs=(pto_isa_include_dir(),))
def _routed_w2_combine(
    a: pl.Tensor, a_scale: pl.Tensor, w2: pl.Tensor, s2: pl.Tensor, expert_ids: pl.Tensor, counts: pl.Tensor,
    reverse: pl.Tensor, shared: pl.Tensor, out: pl.Out[pl.Tensor],
    inter: pl.Scalar[pl.INDEX], width: pl.Scalar[pl.INDEX], max_routes: pl.Scalar[pl.INDEX],
    packed_width: pl.Scalar[pl.INDEX], rows: pl.Scalar[pl.INDEX], topk: pl.Scalar[pl.INDEX],
    bf16_wire: pl.Scalar[pl.INDEX],
) -> pl.Tensor:
    return out


@pl.jit.inline(auto_scope=False)
def _local_post(
    local: pl.Tensor, x: pl.Tensor, post: pl.Tensor, comb: pl.Tensor, output: pl.Tensor,
    rows: pl.constexpr, produced: pl.Scalar[pl.TASK_ID], mixes: pl.Scalar[pl.TASK_ID],
):
    flat = pl.reshape(x, [M_TILE * HC_MULT, D])
    dst = pl.reshape(output, [M_TILE * HC_MULT, D])
    tiles = D // POST_TILE
    workers = pl.min(rows * tiles, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="moe_local_post", deps=[produced, mixes]):
        for item in pl.range(pl.tile.get_block_idx(), rows * tiles, workers):
            row = item // tiles
            col = item % tiles * POST_TILE
            value = local[row : row + 1, col : col + POST_TILE]
            narrowed = pl.cast(value, pl.BF16, mode="rint")
            part = pl.cast(narrowed, pl.FP32)
            for lane in pl.range(HC_MULT):
                result = pl.mul(part, pl.read(post, [row, lane]))
                for source in pl.range(HC_MULT):
                    line = row * HC_MULT + source
                    stream = flat[line : line + 1, col : col + POST_TILE]
                    weight = pl.read(comb, [row, source * HC_MULT + lane])
                    result = pl.add(result, pl.mul(stream, weight))
                line = row * HC_MULT + lane
                dst[line : line + 1, col : col + POST_TILE] = result
    return output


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
    max_routes: pl.constexpr = MAX_ROUTES, previous: pl.Scalar[pl.TASK_ID] = None,
    prepared: pl.Tensor = None, squares: pl.Tensor = None, use_prepared: pl.Scalar[pl.INDEX] = 0,
    next_z: pl.Tensor = None, next_squares: pl.Tensor = None, prepare_rms: pl.Scalar[pl.INDEX] = 0,
):
    """Overlap shared and routed experts before the rank-ordered reduction."""
    post = pl.create_tensor([rows, HC_MULT], dtype=pl.FP32)
    comb = pl.create_tensor([rows, HC_MULT * HC_MULT], dtype=pl.FP32)
    next_pre, post, comb, mixes = hc_project(x, linear, coeff_scale, coeff_bias, next_pre, post, comb, rows)
    normalized = pl.create_tensor([M_TILE, D], dtype=pl.BF16)
    start = pl.system.task_invalid()
    if SPLIT_RMS != 0:
        normalized, data, scales, quantized = rms_quant_prepared(
            x, incoming, norm, active, normalized, prepared, squares, D, rows, 1, use_prepared)
    else:
        normalized, data, scales, quantized = rms_quant(x, incoming, norm, active, normalized, D, rows, 1, 1, start)
    logits, scored = gate_scores(normalized, router, experts_count, quantized, MOE_GATE_CLUSTERS)
    shared_input = scored
    if PARALLEL_GATE_SHARED:
        shared_input = quantized
    h_shared, s_shared, shared_ready = shared_hidden(
        data, scales, ones, active, shared_w1, shared_s1, shared_w3, shared_s3, inter, valid, shared_input,
        MOE_SHARED_CLUSTERS)
    shared = pl.create_tensor([M_TILE, D], dtype=pl.FP32)
    shared, projected_shared = shared_down(h_shared, s_shared, shared_w2, shared_s2, shared, inter, shared_ready)
    ids = pl.create_tensor([rows, ROUTE_STRIDE], dtype=pl.INT32)
    weights = pl.create_tensor([rows, ROUTE_STRIDE], dtype=pl.FP32)
    experts = pl.create_tensor([1, 64], dtype=pl.INT32)
    counts = pl.create_tensor([1, 64], dtype=pl.INT32)
    tokens = pl.create_tensor([max_routes, M_TILE], dtype=pl.INT32)
    route_weights = pl.create_tensor([max_routes, M_TILE], dtype=pl.FP32)
    reverse = pl.create_tensor([rows, ROUTE_STRIDE], dtype=pl.INT32)
    ids, weights, routed = gate_route(
        logits, router_bias, ids, weights, experts, counts, tokens, route_weights, reverse,
        rows, scored, experts_count, route_topk, max_routes, active, rows == DSPARK_SPEC_TOKENS, MOE_EXPERT_GROUPS, rank)
    h_routed, s_routed, routed_ready = routed_hidden(
        data, scales, w1, s1, w3, s3, experts, counts, tokens, route_weights,
        (valid * MOE_EXPERT_GROUPS + MX_K_ALIGNMENT - 1) // MX_K_ALIGNMENT * MX_K_ALIGNMENT,
        valid * MOE_EXPERT_GROUPS, routed, quantized,
        max_routes, 0)
    wire_words = D
    bf16_wire = 0
    if tp > 1:
        if comm_mode == "mesh":
            wire_words = MESH_LOCAL_WORDS
            bf16_wire = DIRECT_BF16
    wire = pl.create_tensor([rows, wire_words], dtype=pl.FP32)
    routed_inter = (valid * MOE_EXPERT_GROUPS + MX_K_ALIGNMENT - 1) // MX_K_ALIGNMENT * MX_K_ALIGNMENT
    workers = pl.min((D // width) * ((width + 255) // 256), pl.system.available_cluster_count())
    with pl.spmd(workers, name_hint="routed_w2_combine", deps=[routed_ready, projected_shared],
                 allow_early_resolve=True) as produced:
        wire = _routed_w2_combine(
            h_routed, s_routed, w2, s2, experts, counts, reverse, shared, wire,
            routed_inter, D, max_routes, width, rows, route_topk, bf16_wire)
    sent = pl.system.task_invalid()
    if tp == 1:
        output = _local_post(wire, x, post, comb, output, rows, produced, mixes)
    else:
        sent = collective_post(wire, x, post, comb, output, rs, ag, signal, rank, epoch_state,
                        tp + 1 // tp, rows, width // (1 + 1 // tp), comm_mode, produced, mixes, epoch_offset, previous,
                        next_pre, next_z, next_squares, prepare_rms)
    return next_pre, output, sent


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
    start = pl.system.task_invalid()
    z, squares = rms_input_buffers(rows, D)
    next_pre, output, sent = moe_layer(
        x, incoming, norm, linear, coeff_scale, coeff_bias, ones, active, router, router_bias,
        shared_w1, shared_s1, shared_w3, shared_s3, shared_w2, shared_s2,
        w1, s1, w3, s3, w2, s2, next_pre, output, rs, ag, signal, rank, epoch_state,
        tp, rows, width, inter, valid, comm_mode, 0, experts_count, route_topk, max_routes, start,
        z, squares, 0, z, squares, 0,
    )
    return next_pre, output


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
    """Compile the TP MoE sublayer and its collective."""
    rs_rows = LANES * tp * rows
    rs_width = width
    if comm_mode == "mesh":
        rs_width = D
    ag_rows = LANES * tp * rows
    sig_rows = LANES * 3 * tp
    rs_handle = pld.alloc_window_buffer([rs_rows, rs_width], dtype=pl.FP32)
    ag_handle = pld.alloc_window_buffer([ag_rows, width], dtype=pl.BF16)
    sig_handle = pld.alloc_window_buffer([sig_rows, SIGNAL_WORDS], dtype=pl.INT32)
    for rank in pl.range(pld.world_size()):
        rs = pld.window(rs_handle, [rs_rows, rs_width], dtype=pl.FP32)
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
    local_experts, rk = g.routed_experts, g.routed_inter_pad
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
        ("w1", (local_experts, D * rk // 2), torch.uint8), ("s1", (local_experts, D // 32, rk), torch.uint8),
        ("w3", (local_experts, D * rk // 2), torch.uint8), ("s3", (local_experts, D // 32, rk), torch.uint8),
        ("w2", (local_experts, rk * D // 2), torch.uint8), ("s2", (local_experts, rk // 32, D), torch.uint8),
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
