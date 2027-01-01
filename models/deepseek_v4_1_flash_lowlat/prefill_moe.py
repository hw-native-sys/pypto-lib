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
"""Sequence-parallel HC and routing, grouped MXFP4 experts and TP ReduceScatter for prefill."""

import argparse
import sys
from functools import cache
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "models.deepseek_v4_1_flash_lowlat"

import pypto.language as pl
import pypto.language.distributed as pld
import torch
import torch.nn.functional as F
from pypto.ir import DistributedConfig

from .config import (
    D,
    FLASH,
    MOE_INTER_LOCAL,
    N_EXPERTS as CONFIG_EXPERTS,
    ROUTED_NZ,
    ROUTED_W13_PANELS,
    ROUTED_W2_PANEL_BYTES,
    ROUTED_W2_PANELS,
    TP_SIZE,
    W2_K,
)
from .hc import golden_hc_mixes, golden_hc_norm
from .moe_tp import golden_moe_partial, golden_routes
from .prefill_cp_allgather import (
    _acquire_after,
    _publish_ready,
    _wait_peers,
    prefill_cp_ready,
    retire_prefill_signals,
)
from .prefill_utils import (
    FLASH_KERNELS_DIR,
    INCLUDES,
    PREFILL_MAX_TOKENS,
    compare_prefill_rows,
    materialize_kernel_source,
    prefill_head_tail_rows,
)
from .quant import (
    interleave_w13,
    pack_fp4_w13_lanes,
    pack_fp8_nz,
    pack_mx_b_scale,
    pack_mx_b_scale_banks,
    pack_routed_nz,
)
from .validation import operator_specs, small_fp4_indices, small_fp4_panels

HC_MULT = FLASH.hc_mult
HC_DIM = FLASH.hc_dim
MIX_HC = FLASH.mix_hc
TOPK = FLASH.num_experts_per_tok
GROUPS = D // 32

_shape_parser = argparse.ArgumentParser(add_help=False)
_shape_parser.add_argument("--tokens", type=int, help="global token capacity, default 64")
_shape_parser.add_argument("--num-routed-experts", type=int, help="expert count, 6 through 384")
_options = _shape_parser.parse_known_args()[0]
TOKENS = 64 if _options.tokens is None else _options.tokens
# Bound the default correctness case. Explicit shapes and model imports use the configured bank.
_smoke = __name__ == "__main__" and _options.tokens is None and _options.num_routed_experts is None
N_EXPERTS = 12 if _smoke else CONFIG_EXPERTS
if not 1 <= TOKENS <= PREFILL_MAX_TOKENS:
    raise ValueError(f"--tokens must be in [1, {PREFILL_MAX_TOKENS}]")

# Rank-major storage with a global active prefix and complete MX scale blocks.
# Retain the caller's M64 upper bound for descriptors and scale padding.
M_TILE = 64
GATHER_TILE = 8
ROUTE_TILE = GATHER_TILE * TOPK
ROUND_TILE = 4
REDUCE_TILE = 2
SHARED_ROWS = 128
# The composed caller owns the compact FP32 buffer and rounds directly into the TP window.
SCATTER_FP32 = 2
T_LOCAL = max(M_TILE // TP_SIZE, (TOKENS + 16 * TP_SIZE - 1) // (16 * TP_SIZE) * 16)
C = TP_SIZE * T_LOCAL
ROUTE_SHARDS = min(64, (C + 31) // 32)
BINS = (N_EXPERTS + 63) // 64 * 64
MAX_TILES = (C * TOPK + M_TILE - 1) // M_TILE + N_EXPERTS
# The general fused gate limits each replica-table invocation to 1024 rows.
HC_TILE = max(t for t in range(16, min(1024, T_LOCAL) + 1, 16) if T_LOCAL % t == 0)
HC_SCRATCH = max((HC_TILE + 63) // 64 * 64 * 8 * (MIX_HC + 2), HC_TILE * 8 * BINS)

KERNELS = Path(__file__).resolve().parent / "kernels"
_HC_GATE = materialize_kernel_source(
    '#define MEGA_MHC_GATE\n#include "mhc.cpp"\n',
    FLASH_KERNELS_DIR / "mhc.cpp",
    FLASH_KERNELS_DIR / "mega_gate.cpp",
)


def _extern(stage, *, mixed=False):
    defines = (
        f"#define MOE_{stage}\n#define MOE_EXPERTS {N_EXPERTS}\n"
        f"#define MOE_PADDED_K {W2_K}\n#define MOE_NZ {int(ROUTED_NZ)}\n"
    )
    source = materialize_kernel_source(
        defines + '#include "prefill_tp_moe.cpp"\n',
        KERNELS / "prefill_tp_moe.cpp",
        KERNELS / "routed_nz_vf.hpp",
    )
    if stage == "SHARED_W2":
        return pl.jit.extern(core_type="aic", aic_source=source, include_dirs=INCLUDES)
    if mixed:
        return pl.jit.extern(
            core_type="mixed",
            aic_source=source,
            aiv_source=source,
            dual_aiv_dispatch=True,
            include_dirs=INCLUDES,
        )
    return pl.jit.extern(core_type="aiv", aiv_source=source, include_dirs=INCLUDES)


@pl.jit.extern(
    core_type="mixed",
    aic_source=_HC_GATE,
    aiv_source=_HC_GATE,
    dual_aiv_dispatch=True,
    include_dirs=INCLUDES,
)
def _mhc_gate(
    previous: pl.Tensor,
    residual: pl.Tensor,
    pre_mix: pl.Tensor,
    post_mix: pl.Tensor,
    residual_mix: pl.Tensor,
    function: pl.Tensor,
    scale: pl.Tensor,
    base: pl.Tensor,
    norm_weight: pl.Tensor,
    gate_weight: pl.Tensor,
    bias: pl.Tensor,
    logical: pl.Tensor,
    replicas: pl.Tensor,
    payload: pl.InOut[pl.Tensor],
    next_residual: pl.Out[pl.Tensor],
    next_pre_mix: pl.Out[pl.Tensor],
    next_post_mix: pl.Out[pl.Tensor],
    next_residual_mix: pl.Out[pl.Tensor],
    normalized: pl.Out[pl.Tensor],
    scratch: pl.Out[pl.Tensor],
    indices: pl.Out[pl.Tensor],
    weights: pl.Out[pl.Tensor],
    payload_offset: pl.Scalar[pl.INT64],
    scale_offset: pl.Scalar[pl.INT64],
    moe_input: pl.Scalar[pl.INT64],
    active: pl.Scalar[pl.INT32],
    table_offset: pl.Scalar[pl.INT32],
    seed: pl.Scalar[pl.INT32],
    rank: pl.Scalar[pl.INT32],
    peers: pl.Scalar[pl.INT32],
    balanced_slots: pl.Scalar[pl.INT32],
): ...


@_extern("HISTOGRAM")
def _histogram(
    indices: pl.Tensor,
    counts: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT32],
    shards: pl.Scalar[pl.INT32],
): ...


@_extern("ROUTE_SORT")
def prefill_moe_route_sort(
    indices: pl.Tensor,
    weights: pl.Tensor,
    counts: pl.Tensor,
    expert_offsets: pl.Out[pl.Tensor],
    sorted_token_ids: pl.Out[pl.Tensor],
    sorted_weights: pl.Out[pl.Tensor],
    tiles: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT32],
    shards: pl.Scalar[pl.INT32],
): ...


@_extern("W13", mixed=True)
def prefill_moe_w13_swiglu(
    x_fp8: pl.Tensor,
    x_scale: pl.Tensor,
    routed_w13: pl.Tensor,
    routed_w13_scale: pl.Tensor,
    sorted_token_ids: pl.Tensor,
    tiles: pl.Tensor,
    inter_fp8: pl.Out[pl.Tensor],
    inter_scale: pl.Out[pl.Tensor],
): ...


@_extern("W2", mixed=True)
def prefill_moe_w2_scatter(
    inter_fp8: pl.Tensor,
    inter_scale: pl.Tensor,
    routed_w2: pl.Tensor,
    routed_w2_scale: pl.Tensor,
    sorted_token_ids: pl.Tensor,
    sorted_weights: pl.Tensor,
    tiles: pl.Tensor,
    moe_partial_fp32: pl.InOut[pl.Tensor],
): ...


@pl.jit.inline(auto_scope=False)
def local_active_rows(count: pl.Scalar[pl.INT32], cp_rank: pl.Scalar[pl.INT32]):
    """Count head and mirrored tail rows assigned by DualChunkSwap."""
    chunk = (count + 2 * TP_SIZE - 1) // (2 * TP_SIZE)
    head = pl.max(0, pl.min(chunk, count - cp_rank * chunk))
    tail = pl.max(0, pl.min(chunk, count - (2 * TP_SIZE - 1 - cp_rank) * chunk))
    return pl.cast(head + tail, pl.INT32)


@pl.jit.inline(auto_scope=False)
def _shard_offset(count: pl.Scalar[pl.INT32], rank: pl.Scalar[pl.INT32]):
    """Count the head and tail chunks owned by lower ranks."""
    chunk = (count + 2 * TP_SIZE - 1) // (2 * TP_SIZE)
    return pl.min(count, rank * chunk) + pl.max(0, count - (2 * TP_SIZE - rank) * chunk)


@pl.jit.inline(auto_scope=False)
def stage_moe_rows(counts: pl.Tensor, stage: pl.constexpr):
    """Return the largest local shard at this prefill stage."""
    limit = pl.cast(0, pl.INT32)
    for peer in pl.range(TP_SIZE):
        rows = local_active_rows(pl.read(counts, [peer, stage]), pl.cast(peer, pl.INT32))
        limit = pl.max(limit, rows)
    return limit


@_extern("SHARED", mixed=True)
def _shared_w13_swiglu(
    x: pl.Tensor,
    sx: pl.Tensor,
    w1: pl.Tensor,
    s1: pl.Tensor,
    w3: pl.Tensor,
    s3: pl.Tensor,
    hidden: pl.Out[pl.Tensor],
    codes: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT32],
): ...


@_extern("SHARED_W2")
def prefill_shared_w2(
    hidden: pl.Tensor,
    codes: pl.Tensor,
    w2: pl.Tensor,
    s2: pl.Tensor,
    partial: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT32],
): ...


@pl.jit.inline(auto_scope=False)
def _shared_expert(
    x: pl.Tensor,
    row_scales: pl.Tensor,
    w1: pl.Tensor,
    s1: pl.Tensor,
    w2: pl.Tensor,
    s2: pl.Tensor,
    w3: pl.Tensor,
    s3: pl.Tensor,
    partial: pl.Tensor,
    active: pl.Scalar[pl.INT32],
    ready: pl.Scalar[pl.TASK_ID],
):
    """Fuse gate and up with the OCP epilogue and initialize FP32 partials with shared W2."""
    clusters = pl.min(pl.system.available_cluster_count(), pl.system.available_aiv_count() // 2)
    blocks = pl.max(1, (active + SHARED_ROWS - 1) // SHARED_ROWS)
    workers = pl.min(blocks, clusters)
    hidden = pl.create_tensor([C, W2_K], dtype=pl.FP8E4M3FN)
    codes = pl.create_tensor([C, W2_K // 32], dtype=pl.FP8E8M0)
    with pl.spmd(workers, name_hint="prefill_shared_w13", deps=[ready]):
        _shared_w13_swiglu(x, row_scales, w1, s1, w3, s3, hidden, codes, active)

    down_jobs = blocks * (D // 256)
    with pl.spmd(pl.min(down_jobs, pl.system.available_cluster_count()), name_hint="prefill_shared_w2"):
        prefill_shared_w2(hidden, codes, w2, s2, partial, active)
    return partial


@pl.jit.inline(auto_scope=False)
def _round_partial(
    moe_partial_fp32: pl.Tensor,
    partial_bf16: pl.Tensor,
    active: pl.Scalar[pl.INT32],
    rows: pl.constexpr,
    restore_sp: pl.constexpr,
):
    """Round standalone partials and zero padding at the requested SP stride."""
    blocks = (rows // ROUND_TILE) * TP_SIZE
    workers = pl.min(blocks, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="prefill_moe_round") as done:
        for block in pl.range(pl.tile.get_block_idx(), blocks, workers):
            row = block * ROUND_TILE
            if restore_sp:
                owner = pl.cast(row // rows, pl.INT32)
                source = _shard_offset(active, owner) + row % rows
                remaining = local_active_rows(active, owner) - row % rows
            else:
                source = row
                remaining = active - row
            if remaining > 0:
                live = pl.min(ROUND_TILE, remaining)
                value = pl.load(moe_partial_fp32, [source, 0], [ROUND_TILE, D], valid_shape=[live, D])
                rounded = pl.cast(value, pl.BF16, mode="rint")
                padded = pl.fillpad(pl.set_validshape(rounded, live, D), pad_value=pl.PadValue.zero)
                pl.store(pl.set_validshape(padded, ROUND_TILE, D), [row, 0], partial_bf16)
            else:
                zero = pl.tile.full([ROUND_TILE, D], dtype=pl.BF16, value=0.0)
                pl.store(zero, [row, 0], partial_bf16)
    return done


@pl.jit.inline(auto_scope=False)
def prefill_moe_compute(
    x_fp8: pl.Tensor,
    x_scale: pl.Tensor,
    indices: pl.Tensor,
    weights: pl.Tensor,
    routed_w13: pl.Tensor,
    routed_w13_scale: pl.Tensor,
    routed_w2: pl.Tensor,
    routed_w2_scale: pl.Tensor,
    shared_w1: pl.Tensor,
    shared_w1_scale: pl.Tensor,
    shared_w2: pl.Tensor,
    shared_w2_scale: pl.Tensor,
    shared_w3: pl.Tensor,
    shared_w3_scale: pl.Tensor,
    partial_bf16: pl.Tensor,
    active: pl.Scalar[pl.INT32],
    ready: pl.Scalar[pl.TASK_ID],
    restore_sp: pl.constexpr = False,
):
    """Produce compact or SP-restored BF16 partials, or hand compact FP32 directly to ReduceScatter."""
    vectors = pl.min(ROUTE_SHARDS, pl.system.available_aiv_count())
    counts = pl.create_tensor([ROUTE_SHARDS, BINS], dtype=pl.INT32)
    with pl.spmd(vectors, name_hint="prefill_moe_histogram", deps=[ready]):
        _histogram(indices, counts, active, ROUTE_SHARDS)

    expert_offsets = pl.create_tensor([N_EXPERTS + 1], dtype=pl.INT32)
    sorted_token_ids = pl.create_tensor([C * TOPK], dtype=pl.INT32)
    sorted_weights = pl.create_tensor([C * TOPK], dtype=pl.FP32)
    tiles = pl.create_tensor([MAX_TILES + 1, 4], dtype=pl.INT32)
    with pl.spmd(vectors, name_hint="prefill_moe_route_sort"):
        prefill_moe_route_sort(
            indices,
            weights,
            counts,
            expert_offsets,
            sorted_token_ids,
            sorted_weights,
            tiles,
            active,
            ROUTE_SHARDS,
        )

    if restore_sp == SCATTER_FP32:
        moe_partial_fp32 = partial_bf16
    else:
        moe_partial_fp32 = pl.create_tensor([C, D], dtype=pl.FP32)
    moe_partial_fp32 = _shared_expert(
        x_fp8,
        x_scale,
        shared_w1,
        shared_w1_scale,
        shared_w2,
        shared_w2_scale,
        shared_w3,
        shared_w3_scale,
        moe_partial_fp32,
        active,
        ready,
    )
    clusters = pl.min(pl.system.available_cluster_count(), pl.system.available_aiv_count() // 2)
    workers = pl.max(1, pl.min(clusters, pl.min(MAX_TILES, active * TOPK)))
    inter_fp8 = pl.create_tensor([C * TOPK, W2_K], dtype=pl.FP8E4M3FN)
    scale_rows = C * TOPK + N_EXPERTS * 16 + M_TILE
    inter_scale = pl.create_tensor([scale_rows, W2_K // 32], dtype=pl.FP8E8M0)
    with pl.spmd(workers, name_hint="prefill_moe_w13_swiglu", sync_start=True):
        prefill_moe_w13_swiglu(
            x_fp8,
            x_scale,
            routed_w13,
            routed_w13_scale,
            sorted_token_ids,
            tiles,
            inter_fp8,
            inter_scale,
        )
    with pl.spmd(workers, name_hint="prefill_moe_w2_scatter", sync_start=True) as scattered:
        prefill_moe_w2_scatter(
            inter_fp8,
            inter_scale,
            routed_w2,
            routed_w2_scale,
            sorted_token_ids,
            sorted_weights,
            tiles,
            moe_partial_fp32,
        )

    if restore_sp == SCATTER_FP32:
        done = scattered
    else:
        done = _round_partial(moe_partial_fp32, partial_bf16, active, T_LOCAL, restore_sp)
    return done


@pl.jit.inline(auto_scope=False)
def _gather(
    normalized: pl.Tensor,
    ids: pl.Tensor,
    coeff: pl.Tensor,
    x: pld.DistributedTensor,
    sx: pld.DistributedTensor,
    indices: pld.DistributedTensor,
    weights: pld.DistributedTensor,
    arrived: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    active: pl.Scalar[pl.INT32],
):
    """Publish the four streams at compact rank offsets, excluding each SP shard's padding."""
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="moe_acquire", allow_early_resolve=False) as free:
        for peer in pl.range(TP_SIZE):
            pld.system.wait(arrived, [peer, 0], 2 * (epoch - 1), cmp=pld.WaitCmp.Ge)

    routes = pl.reshape(ids, [1, T_LOCAL * TOPK])
    values = pl.reshape(coeff, [1, T_LOCAL * TOPK])
    id_window = pl.tensor.view(indices, [1, C * TOPK])
    weight_window = pl.tensor.view(weights, [1, C * TOPK])
    local = local_active_rows(active, rank)
    base = _shard_offset(active, rank)
    blocks = (local + GATHER_TILE - 1) // GATHER_TILE
    workers = pl.max(1, pl.min(blocks, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="prefill_moe_allgather", deps=[free]) as sent:
        for block in pl.range(pl.tile.get_block_idx(), blocks, workers):
            first = block * GATHER_TILE
            target = base + first
            live = pl.min(GATHER_TILE, local - first)
            width = live * TOPK
            rows = pl.load(normalized, [first, 0], [GATHER_TILE, D], valid_shape=[live, D])
            # Zero rows outside the live shape before raw TQUANT reads the full tile.
            padded = pl.fillpad(rows, pad_value=pl.PadValue.zero)
            tile = pl.set_validshape(padded, GATHER_TILE, D)
            maxima = pl.create_tile([1, GATHER_TILE * GROUPS], dtype=pl.BF16)
            inverse = pl.create_tile([1, GATHER_TILE * GROUPS], dtype=pl.BF16)
            packed, codes = pl.tile.quant_mx_raw(tile, maxima, inverse, group_axis=1, quant_scale_alg="ocp")
            raw = pl.set_validshape(pl.reinterpret_view(packed, pl.UINT8), live, D)
            scales = pl.set_validshape(pl.reshape(codes, [GATHER_TILE, GROUPS]), live, GROUPS)
            route_ids = pl.load(routes, [0, first * TOPK], [1, ROUTE_TILE], valid_shape=[1, width])
            route_weights = pl.load(values, [0, first * TOPK], [1, ROUTE_TILE], valid_shape=[1, width])
            live_ids = pl.set_validshape(route_ids, 1, width)
            live_weights = pl.set_validshape(route_weights, 1, width)
            pl.store(raw, [target, 0], x)
            pl.store(scales, [target, 0], sx)
            pl.store(live_ids, [0, target * TOPK], id_window)
            pl.store(live_weights, [0, target * TOPK], weight_window)
            # Stagger the first link across workers as well as ranks.
            for hop in pl.range(TP_SIZE - 1):
                step = 1 + (block + hop) % (TP_SIZE - 1)
                peer = (rank + step) % TP_SIZE
                pld.tile.remote_store(raw, x, peer, [target, 0])
                pld.tile.remote_store(scales, sx, peer, [target, 0])
                pld.tile.remote_store(live_ids, id_window, peer, [0, target * TOPK])
                pld.tile.remote_store(live_weights, weight_window, peer, [0, target * TOPK])
        pl.system.fence()
    return prefill_cp_ready(arrived, 0, rank, sent, TP_SIZE, epoch * 2 - 1)


@pl.jit.inline(auto_scope=False)
def _round_scatter(
    partial: pl.Tensor,
    window: pld.DistributedTensor,
    arrived: pld.DistributedTensor,
    output: pl.Tensor,
    active: pl.Scalar[pl.INT32],
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    arrived_done: pl.Scalar[pl.TASK_ID],
    rows: pl.constexpr,
):
    """Round live compact rows into their owner's window and sum senders in logical rank order."""
    free = _acquire_after(arrived, epoch, TP_SIZE, arrived_done)
    # Two mirrored chunks bound every owner's live count, independent of physical capacity.
    max_live = 2 * ((active + 2 * TP_SIZE - 1) // (2 * TP_SIZE))
    blocks = ((max_live + ROUND_TILE - 1) // ROUND_TILE) * TP_SIZE
    senders = pl.max(1, pl.min(blocks, pl.system.available_aiv_count()))
    with pl.spmd(senders, name_hint="prefill_moe_round_put", deps=[free]) as sent:
        for block in pl.range(pl.tile.get_block_idx(), blocks, senders):
            peer = pl.cast((rank + 1 + block % TP_SIZE) % TP_SIZE, pl.INT32)
            row = block // TP_SIZE * ROUND_TILE
            remaining = local_active_rows(active, peer) - row
            if remaining > 0:
                source = _shard_offset(active, peer) + row
                live = pl.min(ROUND_TILE, remaining)
                data = pl.load(partial, [source, 0], [ROUND_TILE, D], valid_shape=[live, D])
                rounded = pl.set_validshape(pl.cast(data, pl.BF16, mode="rint"), live, D)
                if peer == rank:
                    pl.store(rounded, [rank * rows + row, 0], window)
                else:
                    pld.tile.remote_store(rounded, window, peer, [rank * rows + row, 0])
        pl.system.fence()
    ready = prefill_cp_ready(arrived, 0, rank, sent, TP_SIZE, 2 * epoch - 1)
    local = local_active_rows(active, rank)
    tasks = rows // REDUCE_TILE
    workers = pl.min(tasks, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="prefill_moe_sum", deps=[ready]) as reduced:
        for block in pl.range(pl.tile.get_block_idx(), tasks, workers):
            row = block * REDUCE_TILE
            total = pl.tile.full([REDUCE_TILE, D], dtype=pl.FP32, value=0.0)
            if row < local:
                live = pl.min(REDUCE_TILE, local - row)
                for sender in pl.range(TP_SIZE):
                    offset = sender * rows + row
                    part = pl.load(window, [offset, 0], [REDUCE_TILE, D], valid_shape=[live, D])
                    values = pl.fillpad(part, pad_value=pl.PadValue.zero)
                    total = pl.add(total, pl.cast(pl.set_validshape(values, REDUCE_TILE, D), pl.FP32))
            pl.store(pl.cast(total, pl.BF16, mode="rint"), [row, 0], output)
    published = _publish_ready(arrived, 0, rank, reduced, TP_SIZE)
    with pl.at(
        level=pl.Level.CORE_GROUP, name_hint="cp_wait_ready", deps=[published], allow_early_resolve=False
    ) as done:
        _wait_peers(arrived, 0, rank, TP_SIZE, 2 * epoch)
        # Keep downstream HC reads ordered after the consumed handshake.
        anchor = pl.load(output, [0, 0], [1, 16])
        pl.store(anchor, [0, 0], output)
    return done


@pl.jit.inline(auto_scope=False)
def prefill_moe(
    previous: pl.Tensor,
    residual: pl.Tensor,
    pre_mix: pl.Tensor,
    post_mix: pl.Tensor,
    residual_mix: pl.Tensor,
    function: pl.Tensor,
    scale: pl.Tensor,
    base: pl.Tensor,
    norm_weight: pl.Tensor,
    next_residual: pl.Tensor,
    next_pre_mix: pl.Tensor,
    next_post_mix: pl.Tensor,
    next_residual_mix: pl.Tensor,
    gate_weight: pl.Tensor,
    correction_bias: pl.Tensor,
    routed_w13: pl.Tensor,
    routed_w13_scale: pl.Tensor,
    routed_w2: pl.Tensor,
    routed_w2_scale: pl.Tensor,
    shared_w1: pl.Tensor,
    shared_w1_scale: pl.Tensor,
    shared_w2: pl.Tensor,
    shared_w2_scale: pl.Tensor,
    shared_w3: pl.Tensor,
    shared_w3_scale: pl.Tensor,
    output: pl.Tensor,
    x: pld.DistributedTensor,
    sx: pld.DistributedTensor,
    indices: pld.DistributedTensor,
    weights: pld.DistributedTensor,
    arrived: pld.DistributedTensor,
    scatter_window: pld.DistributedTensor,
    scatter_arrived: pld.DistributedTensor,
    num_tokens: pl.Scalar[pl.INT32],
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
):
    """Update local HC, gather quantized rows and routes, and reduce each TP slice to its sequence owner."""
    active = pl.cast(pl.min(C, pl.max(0, num_tokens)), pl.INT32)
    table = pl.create_tensor([1, BINS], dtype=pl.INT32)
    ones = pl.create_tensor([1, BINS], dtype=pl.INT32)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_gate_identity"):
        table[:, :] = pl.arange(0, [1, BINS], dtype=pl.INT32)
        ones[:, :] = pl.full([1, BINS], dtype=pl.INT32, value=1)
    logical = pl.reshape(table, [BINS, 1])
    replicas = pl.reshape(ones, [BINS, 1])

    bias = pl.reshape(correction_bias, [1, N_EXPERTS])
    payload = pl.create_tensor([HC_TILE * (D + GROUPS)], dtype=pl.UINT8)
    ids = pl.create_tensor([T_LOCAL, TOPK], dtype=pl.INT32)
    coeff = pl.create_tensor([T_LOCAL, TOPK], dtype=pl.FP32)
    normalized = pl.create_tensor([T_LOCAL, D], dtype=pl.BF16)
    scratch = pl.create_tensor([HC_SCRATCH], dtype=pl.FP32)
    local = local_active_rows(active, rank)
    for start in pl.range(0, T_LOCAL, HC_TILE):
        stop = start + HC_TILE
        live = pl.cast(pl.max(0, pl.min(HC_TILE, local - start)), pl.INT32)
        with pl.spmd(pl.system.available_cluster_count(), sync_start=True, name_hint="prefill_mhc_gate"):
            _mhc_gate(
                previous[start:stop, :],
                residual[start:stop, :, :],
                pre_mix[start:stop, :, :],
                post_mix[start:stop, :, :],
                residual_mix[start:stop, :, :],
                function,
                scale,
                base,
                norm_weight,
                gate_weight,
                bias,
                logical,
                replicas,
                payload,
                next_residual[start:stop, :, :],
                next_pre_mix[start:stop, :, :],
                next_post_mix[start:stop, :, :],
                next_residual_mix[start:stop, :, :],
                normalized[start:stop, :],
                scratch,
                ids[start:stop, :],
                coeff[start:stop, :],
                pl.cast(0, pl.INT64),
                pl.cast(HC_TILE * D, pl.INT64),
                1,
                live,
                0,
                0,
                rank,
                TP_SIZE,
                0,
            )
    received = _gather(normalized, ids, coeff, x, sx, indices, weights, arrived, rank, epoch, active)
    partial = pl.create_tensor([C, D], dtype=pl.FP32)
    computed = prefill_moe_compute(
        x,
        sx,
        indices,
        weights,
        routed_w13,
        routed_w13_scale,
        routed_w2,
        routed_w2_scale,
        shared_w1,
        shared_w1_scale,
        shared_w2,
        shared_w2_scale,
        shared_w3,
        shared_w3_scale,
        partial,
        active,
        received,
        restore_sp=SCATTER_FP32,
    )
    arrived_done = prefill_cp_ready(arrived, 0, rank, computed, TP_SIZE, epoch * 2)
    return _round_scatter(
        partial, scatter_window, scatter_arrived, output, active, rank, epoch, arrived_done, T_LOCAL
    )


@pl.jit
def l2_prefill_moe(
    previous: pl.Tensor[[T_LOCAL, D], pl.BF16],
    residual: pl.Tensor[[T_LOCAL, HC_MULT, D], pl.BF16],
    prev_post_mix: pl.Tensor[[T_LOCAL, HC_MULT, 1], pl.FP32],
    prev_residual_mix: pl.Tensor[[T_LOCAL, HC_MULT, HC_MULT], pl.FP32],
    pre_mix: pl.Tensor[[T_LOCAL, HC_MULT, 1], pl.FP32],
    hc_ffn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[3], pl.FP32],
    hc_ffn_base: pl.Tensor[[MIX_HC], pl.FP32],
    norm_weight: pl.Tensor[[D], pl.BF16],
    gate_weight: pl.Tensor[[N_EXPERTS, D], pl.BF16],
    correction_bias: pl.Tensor[[N_EXPERTS], pl.FP32],
    routed_w13: pl.Tensor[[N_EXPERTS, ROUTED_W13_PANELS, 2, D // 2, 64], pl.UINT8],
    routed_w13_scale: pl.Tensor[[N_EXPERTS, GROUPS * (2 * W2_K)], pl.FP8E8M0],
    routed_w2: pl.Tensor[[N_EXPERTS, ROUTED_W2_PANELS, W2_K, ROUTED_W2_PANEL_BYTES], pl.UINT8],
    routed_w2_scale: pl.Tensor[[N_EXPERTS, (W2_K // 32) * D], pl.FP8E8M0],
    shared_w1: pl.Tensor[[D, MOE_INTER_LOCAL], pl.FP8E4M3FN],
    shared_w1_scale: pl.Tensor[[GROUPS, MOE_INTER_LOCAL], pl.FP8E8M0],
    shared_w2: pl.Tensor[[W2_K, D], pl.FP8E4M3FN],
    shared_w2_scale: pl.Tensor[[W2_K // 32, D], pl.FP8E8M0],
    shared_w3: pl.Tensor[[D, MOE_INTER_LOCAL], pl.FP8E4M3FN],
    shared_w3_scale: pl.Tensor[[GROUPS, MOE_INTER_LOCAL], pl.FP8E8M0],
    num_tokens: pl.Tensor[[1], pl.INT32],
    x: pld.DistributedTensor,
    sx: pld.DistributedTensor,
    indices: pld.DistributedTensor,
    weights: pld.DistributedTensor,
    arrived: pld.DistributedTensor,
    scatter_window: pld.DistributedTensor,
    scatter_arrived: pld.DistributedTensor,
    output: pl.Out[pl.Tensor[[T_LOCAL, D], pl.BF16]],
    next_residual: pl.Out[pl.Tensor[[T_LOCAL, HC_MULT, D], pl.BF16]],
    next_post_mix: pl.Out[pl.Tensor[[T_LOCAL, HC_MULT, 1], pl.FP32]],
    next_residual_mix: pl.Out[pl.Tensor[[T_LOCAL, HC_MULT, HC_MULT], pl.FP32]],
    next_pre_mix: pl.Out[pl.Tensor[[T_LOCAL, HC_MULT, 1], pl.FP32]],
    rank: pl.Scalar[pl.INT32],
):
    active = pl.read(num_tokens, [0])
    pl.system.set_outer_calendar_hash(pl.cast(active, pl.INT64))
    prefill_moe(
        previous,
        residual,
        pre_mix,
        prev_post_mix,
        prev_residual_mix,
        hc_ffn_fn,
        hc_ffn_scale,
        hc_ffn_base,
        norm_weight,
        next_residual,
        next_pre_mix,
        next_post_mix,
        next_residual_mix,
        gate_weight,
        correction_bias,
        routed_w13,
        routed_w13_scale,
        routed_w2,
        routed_w2_scale,
        shared_w1,
        shared_w1_scale,
        shared_w2,
        shared_w2_scale,
        shared_w3,
        shared_w3_scale,
        output,
        x,
        sx,
        indices,
        weights,
        arrived,
        scatter_window,
        scatter_arrived,
        active,
        rank,
        1,
    )
    retire_prefill_signals(output, arrived, 0, rank, TP_SIZE, True)
    retire_prefill_signals(output, scatter_arrived, 0, rank, TP_SIZE, True)


@pl.jit.host
def l3_prefill_moe(
    previous: pl.Tensor[[TP_SIZE, T_LOCAL, D], pl.BF16],
    residual: pl.Tensor[[TP_SIZE, T_LOCAL, HC_MULT, D], pl.BF16],
    prev_post_mix: pl.Tensor[[TP_SIZE, T_LOCAL, HC_MULT, 1], pl.FP32],
    prev_residual_mix: pl.Tensor[[TP_SIZE, T_LOCAL, HC_MULT, HC_MULT], pl.FP32],
    pre_mix: pl.Tensor[[TP_SIZE, T_LOCAL, HC_MULT, 1], pl.FP32],
    hc_ffn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[3], pl.FP32],
    hc_ffn_base: pl.Tensor[[MIX_HC], pl.FP32],
    norm_weight: pl.Tensor[[D], pl.BF16],
    gate_weight: pl.Tensor[[N_EXPERTS, D], pl.BF16],
    correction_bias: pl.Tensor[[N_EXPERTS], pl.FP32],
    routed_w13: pl.Tensor[[TP_SIZE, N_EXPERTS, ROUTED_W13_PANELS, 2, D // 2, 64], pl.UINT8],
    routed_w13_scale: pl.Tensor[[TP_SIZE, N_EXPERTS, GROUPS * (2 * W2_K)], pl.FP8E8M0],
    routed_w2: pl.Tensor[[TP_SIZE, N_EXPERTS, ROUTED_W2_PANELS, W2_K, ROUTED_W2_PANEL_BYTES], pl.UINT8],
    routed_w2_scale: pl.Tensor[[TP_SIZE, N_EXPERTS, (W2_K // 32) * D], pl.FP8E8M0],
    shared_w1: pl.Tensor[[TP_SIZE, D, MOE_INTER_LOCAL], pl.FP8E4M3FN],
    shared_w1_scale: pl.Tensor[[TP_SIZE, GROUPS, MOE_INTER_LOCAL], pl.FP8E8M0],
    shared_w2: pl.Tensor[[TP_SIZE, W2_K, D], pl.FP8E4M3FN],
    shared_w2_scale: pl.Tensor[[TP_SIZE, W2_K // 32, D], pl.FP8E8M0],
    shared_w3: pl.Tensor[[TP_SIZE, D, MOE_INTER_LOCAL], pl.FP8E4M3FN],
    shared_w3_scale: pl.Tensor[[TP_SIZE, GROUPS, MOE_INTER_LOCAL], pl.FP8E8M0],
    num_tokens: pl.Tensor[[1], pl.INT32],
    output: pl.Out[pl.Tensor[[TP_SIZE, T_LOCAL, D], pl.BF16]],
    next_residual: pl.Out[pl.Tensor[[TP_SIZE, T_LOCAL, HC_MULT, D], pl.BF16]],
    next_post_mix: pl.Out[pl.Tensor[[TP_SIZE, T_LOCAL, HC_MULT, 1], pl.FP32]],
    next_residual_mix: pl.Out[pl.Tensor[[TP_SIZE, T_LOCAL, HC_MULT, HC_MULT], pl.FP32]],
    next_pre_mix: pl.Out[pl.Tensor[[TP_SIZE, T_LOCAL, HC_MULT, 1], pl.FP32]],
):
    x_buf = pld.alloc_window_buffer([C, D], dtype=pl.UINT8)
    sx_buf = pld.alloc_window_buffer([C, GROUPS], dtype=pl.UINT8)
    indices_buf = pld.alloc_window_buffer([C, TOPK], dtype=pl.INT32)
    weights_buf = pld.alloc_window_buffer([C, TOPK], dtype=pl.FP32)
    arrived_buf = pld.alloc_window_buffer([TP_SIZE, 16], dtype=pl.INT32)
    scatter_window_buf = pld.alloc_window_buffer([C, D], dtype=pl.BF16)
    scatter_arrived_buf = pld.alloc_window_buffer([TP_SIZE, 16], dtype=pl.INT32)
    for rank in pl.range(TP_SIZE):
        x = pld.window(x_buf, [C, D], dtype=pl.UINT8)
        sx = pld.window(sx_buf, [C, GROUPS], dtype=pl.UINT8)
        indices = pld.window(indices_buf, [C, TOPK], dtype=pl.INT32)
        weights = pld.window(weights_buf, [C, TOPK], dtype=pl.FP32)
        arrived = pld.window(arrived_buf, [TP_SIZE, 16], dtype=pl.INT32)
        scatter_window = pld.window(scatter_window_buf, [C, D], dtype=pl.BF16)
        scatter_arrived = pld.window(scatter_arrived_buf, [TP_SIZE, 16], dtype=pl.INT32)
        l2_prefill_moe(
            previous[rank],
            residual[rank],
            prev_post_mix[rank],
            prev_residual_mix[rank],
            pre_mix[rank],
            hc_ffn_fn,
            hc_ffn_scale,
            hc_ffn_base,
            norm_weight,
            gate_weight,
            correction_bias,
            routed_w13[rank],
            routed_w13_scale[rank],
            routed_w2[rank],
            routed_w2_scale[rank],
            shared_w1[rank],
            shared_w1_scale[rank],
            shared_w2[rank],
            shared_w2_scale[rank],
            shared_w3[rank],
            shared_w3_scale[rank],
            num_tokens,
            x,
            sx,
            indices,
            weights,
            arrived,
            scatter_window,
            scatter_arrived,
            output[rank],
            next_residual[rank],
            next_post_mix[rank],
            next_residual_mix[rank],
            next_pre_mix[rank],
            rank,
            device=rank,
        )


def _golden_hc(tensors, rank):
    """Apply the three BF16 fragments of the incoming HC post, then form the next mixes."""
    previous = tensors["previous"][rank].float().unsqueeze(1)
    residual = tensors["residual"][rank]
    post = tensors["prev_post_mix"][rank].float()
    mix = tensors["prev_residual_mix"][rank].float()
    updated = torch.zeros_like(residual, dtype=torch.float32)
    for _ in range(3):
        mix_part = mix.bfloat16().float()
        post_part = post.bfloat16().float()
        updated += (mix_part.transpose(1, 2).double() @ residual.double()).float()
        updated += post_part * previous
        mix = mix - mix_part
        post = post - post_part
    new = updated.bfloat16()
    tensors["next_residual"][rank].copy_(new)
    pre, post, comb = golden_hc_mixes(
        new, tensors["hc_ffn_fn"], tensors["hc_ffn_scale"], tensors["hc_ffn_base"]
    )
    tensors["next_pre_mix"][rank].copy_(pre.unsqueeze(-1))
    tensors["next_post_mix"][rank].copy_(post.unsqueeze(-1))
    tensors["next_residual_mix"][rank].copy_(comb)
    collapsed = torch.zeros_like(previous[:, 0])
    for stream in range(HC_MULT):
        coefficient = tensors["pre_mix"][rank, :, stream].double()
        collapsed = (collapsed.double() + new[:, stream].double() * coefficient).float()
    return golden_hc_norm(collapsed.bfloat16(), tensors["norm_weight"])


def golden_prefill_moe(tensors):
    """Compute HC on each shard, then route and reduce BF16 TP partials for all active rows."""
    active = int(tensors["num_tokens"])
    if not 0 <= active <= C:
        raise ValueError("num_tokens exceeds physical capacity")
    counts = [len(rows) for rows in prefill_head_tail_rows([active], TP_SIZE)]
    normalized = torch.cat([_golden_hc(tensors, rank)[:count] for rank, count in enumerate(counts)])
    out = tensors["output"]
    out.zero_()
    if not active:
        return
    indices, weights = golden_routes(normalized, tensors["gate_weight"], tensors["correction_bias"], TOPK)
    total = torch.zeros_like(normalized, dtype=torch.float32)
    for rank in range(TP_SIZE):
        routed = [
            tensors[name][rank] for name in ("routed_w13", "routed_w13_scale", "routed_w2", "routed_w2_scale")
        ]
        shared = [tensors[f"shared_w{i}{suffix}"][rank] for i in (1, 2, 3) for suffix in ("", "_scale")]
        total += golden_moe_partial(normalized, indices, weights, routed, shared).float()
    for rank, shard in enumerate(total.bfloat16().split(counts)):
        out[rank, : counts[rank]].copy_(shard)


def build_tensor_specs(num_tokens: int = TOKENS):
    """Build lazy fixtures in the lowlat checkpoint layouts, including padded TP8 scale groups."""
    if not 0 <= num_tokens <= TOKENS:
        raise ValueError("num_tokens exceeds the selected chunk")
    initial = dict(
        previous=torch.randn,
        residual=torch.randn,
        prev_post_mix=torch.rand,
        prev_residual_mix=torch.rand,
        pre_mix=torch.rand,
        hc_ffn_scale=0.2,
        hc_ffn_base=torch.rand,
        norm_weight=1.0,
        num_tokens=num_tokens,
    )
    initial["hc_ffn_fn"] = lambda: torch.randn(MIX_HC, HC_DIM) / HC_DIM**0.5
    initial["gate_weight"] = lambda: (torch.randn(N_EXPERTS, D) / D**0.5).bfloat16()
    initial["correction_bias"] = lambda: torch.linspace(-0.2, 0.2, N_EXPERTS)
    pad = W2_K - MOE_INTER_LOCAL
    e8 = torch.float8_e8m0fnu

    def scale(shape):
        return torch.randint(119, 123, shape, dtype=torch.uint8)

    def shared_weight(down):
        shape = (TP_SIZE, MOE_INTER_LOCAL, D) if down else (TP_SIZE, D, MOE_INTER_LOCAL)
        data = torch.randint(-3, 4, shape, dtype=torch.int8)
        if down:
            data = F.pad(data, (0, 0, 0, pad))
        return pack_fp8_nz(data.to(torch.float8_e4m3fn))

    def shared_scale(down):
        if down:
            data = scale((TP_SIZE, MOE_INTER_LOCAL // 32, D))
            data = F.pad(data, (0, 0, 0, pad // 32), value=127)
        else:
            data = scale((TP_SIZE, GROUPS, MOE_INTER_LOCAL))
        return pack_mx_b_scale(data).view(e8)

    for i in (1, 2, 3):
        initial[f"shared_w{i}"] = lambda down=i == 2: shared_weight(down)
        initial[f"shared_w{i}_scale"] = lambda down=i == 2: shared_scale(down)

    @cache
    def routed_payloads():
        w13 = torch.empty(TP_SIZE, N_EXPERTS, ROUTED_W13_PANELS, 2, D // 2, 64, dtype=torch.uint8)
        w2 = torch.empty(TP_SIZE, N_EXPERTS, ROUTED_W2_PANELS, W2_K, ROUTED_W2_PANEL_BYTES, dtype=torch.uint8)
        for rank in range(TP_SIZE):
            for expert in range(N_EXPERTS):
                gate = small_fp4_indices((D, MOE_INTER_LOCAL), (0, pad))
                up = small_fp4_indices((D, MOE_INTER_LOCAL), (0, pad))
                pair = pack_fp4_w13_lanes(gate, up)
                down = small_fp4_panels((MOE_INTER_LOCAL, D), 256, (0, 0, 0, pad))
                if ROUTED_NZ:
                    pair, down = pack_routed_nz(pair, down)
                w13[rank, expert].copy_(pair)
                w2[rank, expert].copy_(down)
        return w13, w2

    def routed_gate_scale():
        return F.pad(scale((TP_SIZE, N_EXPERTS, GROUPS, MOE_INTER_LOCAL)), (0, pad), value=127)

    def routed_s13():
        return pack_mx_b_scale_banks(interleave_w13(routed_gate_scale(), routed_gate_scale())).view(e8)

    def routed_s2():
        data = scale((TP_SIZE, N_EXPERTS, MOE_INTER_LOCAL // 32, D))
        return pack_mx_b_scale_banks(F.pad(data, (0, 0, 0, pad // 32), value=127)).view(e8)

    initial["routed_w13"] = lambda: routed_payloads()[0]
    initial["routed_w2"] = lambda: routed_payloads()[1]
    initial["routed_w13_scale"] = routed_s13
    initial["routed_w2_scale"] = routed_s2
    return operator_specs(l3_prefill_moe, initial)


def compare_moe_output(actual, expected, *, inputs, **kwargs):
    from golden import ratio_reldiff

    rows = prefill_head_tail_rows([int(inputs["num_tokens"][0])], TP_SIZE)
    compare = ratio_reldiff(diff_thd=3e-3, pct_thd=0.02)
    return compare_prefill_rows(actual, expected, map(len, rows), compare, inputs=inputs, **kwargs)


def main():
    from golden import ratio_allclose, run

    parser = argparse.ArgumentParser(description=__doc__, parents=[_shape_parser])
    parser.add_argument("-p", "--platform", choices=("a5",), default="a5")
    parser.add_argument("--tp", type=int, choices=(2, 4, 8), default=TP_SIZE)
    parser.add_argument("--routed-layout", choices=("native", "nz"), default="nz" if ROUTED_NZ else "native")
    parser.add_argument("--num-tokens", type=int, default=TOKENS)
    parser.add_argument("-d", "--device", default=",".join(map(str, range(TP_SIZE))))
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()
    devices = [int(i) for i in args.device.split(",")]
    if len(devices) != TP_SIZE or len(set(devices)) != TP_SIZE or min(devices) < 0:
        parser.error(f"expected {TP_SIZE} distinct non-negative device IDs")
    if not 0 <= args.num_tokens <= TOKENS:
        parser.error("--num-tokens must fit the selected chunk")
    torch.manual_seed(71)
    compare_mix = ratio_allclose(atol=2.5e-5, rtol=5e-3)
    comparisons = {
        "next_pre_mix": compare_mix,
        "next_post_mix": compare_mix,
        "next_residual_mix": compare_mix,
        "next_residual": ratio_allclose(atol=5e-4, rtol=8e-3),
        "output": compare_moe_output,
    }
    result = run(
        fn=l3_prefill_moe,
        specs=build_tensor_specs(args.num_tokens),
        golden_fn=golden_prefill_moe,
        compare_fn=comparisons,
        config=dict(
            backend_type=args.platform,
            execution_mode=False,
            ring_heap=2 * 1024**3,
            distributed_config=DistributedConfig(device_ids=devices, num_sub_workers=0),
        ),
        compile_only=args.compile_only,
        a5_default_runtime="host_build_graph",
    )
    if not result.passed:
        raise SystemExit(result.error or 1)


if __name__ == "__main__":
    main()
