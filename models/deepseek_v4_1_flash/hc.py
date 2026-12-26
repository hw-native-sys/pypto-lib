# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""V4.1 HC coefficient generation, stream collapse, residual expansion, and final collapse."""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path

import pypto.language as pl
import torch
import torch.nn.functional as F

from config import BLOCK_SIZE, DECODE_BATCH, DSPARK_QUERY_WIDTH, FLASH as M, MOE_TOKENS, T_DYN, WINDOW_CACHE_BYTES
from gate import MEGA_GATE_MAX_SPLITS
from qkv_proj_rope import NATIVE_WEIGHT_BYTES
from rmsnorm import _rms_norm_rows, golden_rms_norm
from kernel_source import materialize_kernel_source


# Dynamic shape variables.
lane_rows = pl.dynamic("lane_rows")

# model config
D = M.hidden_size
HC_MULT = M.hc_mult
HC_DIM = M.hc_dim
MIX_HC = M.mix_hc
HC_DIM_INV = 1.0 / HC_DIM
HC_SINKHORN_ITER = M.hc_sinkhorn_iters
HC_EPS = M.hc_eps
NORM_EPS = M.rms_norm_eps

# tiling
MIX_PAD = 32
PRE_NORM_T_TILE = 4
PRE_NORM_STORE_T_TILE = 2
PADDING_ROW_TILE = 8

LANES = 64
PROJECTION_SPLITS = 16
PROJECTION_K_TILE = 256
PROJECTION_L0_K_TILE = 64

EMBEDDING_NORM_ROW_TILE = 16
EMBEDDING_NORM_MIN_ROWS = 64 * EMBEDDING_NORM_ROW_TILE
EMBEDDING_NORM_SCALE_TILE = 192  # 160 scale bytes per row padded to three 64-lane registers.
CHUNKED_PROJECTION_M_TILE = 128
CHUNKED_PROJECTION_STAGES = HC_DIM // PROJECTION_SPLITS // PROJECTION_K_TILE
CHUNKED_PROJECTION_ROWS = 4096
CHUNKED_PROJECTION_TILES_PER_CORE = CHUNKED_PROJECTION_ROWS // (2 * CHUNKED_PROJECTION_M_TILE)
CHUNKED_PROJECTION_L1_SLOTS = 3
CHUNKED_PROJECTION_LANE_ROWS = CHUNKED_PROJECTION_M_TILE // 2


MHC_SOURCE = Path(__file__).parent / "kernels" / "mhc.cpp"
_CANN = Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest"))
MHC_INCLUDES = tuple(dict.fromkeys(
    path.resolve()
    for path in (
        MHC_SOURCE.parent,
        _CANN / "asc",
        _CANN / "asc/include",
        _CANN / "asc/include/basic_api",
        _CANN / "include",
    )
    if path.is_dir()
))


PROJECT_SOURCE = materialize_kernel_source(
    '#define MHC_QKV\n#include "mhc.cpp"\n', MHC_SOURCE, MHC_SOURCE.parent / "qkv.cpp",
)


@pl.jit.extern(
    core_type="mixed", aic_source=PROJECT_SOURCE, aiv_source=PROJECT_SOURCE,
    dual_aiv_dispatch=True, include_dirs=MHC_INCLUDES,
)
def _mhc_project(
    previous: pl.Tensor, residual: pl.Tensor, pre_mix: pl.Tensor, post_mix: pl.Tensor,
    residual_mix: pl.Tensor, function: pl.Tensor, scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor,
    weights: pl.Tensor, kv_norm: pl.Tensor, rope: pl.Tensor, positions: pl.Tensor, slots: pl.Tensor,
    window: pl.InOut[pl.Tensor], next_residual: pl.Out[pl.Tensor], next_pre: pl.Out[pl.Tensor],
    next_post: pl.Out[pl.Tensor], next_mix: pl.Out[pl.Tensor], payload: pl.Out[pl.Tensor],
    normalized: pl.Out[pl.Tensor], workspace: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor], query: pl.Out[pl.Tensor],
):
    ...


FULL_PROJECT_SOURCE = materialize_kernel_source(
    f'#define MHC_QKV\n#define MHC_FIXED_ROWS {MOE_TOKENS}\n#include "mhc.cpp"\n',
    MHC_SOURCE, MHC_SOURCE.parent / "qkv.cpp",
)


@pl.jit.extern(
    core_type="mixed", aic_source=FULL_PROJECT_SOURCE, aiv_source=FULL_PROJECT_SOURCE,
    dual_aiv_dispatch=True, include_dirs=MHC_INCLUDES,
)
def _mhc_project_full(
    previous: pl.Tensor, residual: pl.Tensor, pre_mix: pl.Tensor, post_mix: pl.Tensor,
    residual_mix: pl.Tensor, function: pl.Tensor, scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor,
    weights: pl.Tensor, kv_norm: pl.Tensor, rope: pl.Tensor, positions: pl.Tensor, slots: pl.Tensor,
    window: pl.InOut[pl.Tensor], next_residual: pl.Out[pl.Tensor], next_pre: pl.Out[pl.Tensor],
    next_post: pl.Out[pl.Tensor], next_mix: pl.Out[pl.Tensor], payload: pl.Out[pl.Tensor],
    normalized: pl.Out[pl.Tensor], workspace: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor], query: pl.Out[pl.Tensor],
):
    ...


@pl.jit.inline(auto_scope=False)
def mhc_project(
    previous: pl.Tensor, residual: pl.Tensor, pre_mix: pl.Tensor, post_mix: pl.Tensor,
    residual_mix: pl.Tensor, function: pl.Tensor, scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor,
    next_residual: pl.Out[pl.Tensor], next_pre: pl.Out[pl.Tensor],
    next_post: pl.Out[pl.Tensor], next_mix: pl.Out[pl.Tensor], normalized: pl.Out[pl.Tensor],
    payload: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor], weights: pl.Tensor, kv_norm: pl.Tensor,
    rope: pl.Tensor, positions: pl.Tensor, slots: pl.Tensor, window: pl.InOut[pl.Tensor], query: pl.Out[pl.Tensor],
):
    """Project HC output into the ordinary query and update the local KV window.

    The BF16, FP8 and scale buffers are scratch after projection.
    The residual and mix tensors remain live for the subsequent FFN.
    """
    rows = pl.tensor.dim(previous, 0)
    workspace_rows = (rows + 63) // 64 * 64
    workspace = pl.create_tensor([workspace_rows * 8 * (MIX_HC + 2)], dtype=pl.FP32)
    if (MOE_TOKENS <= 1024 and rows == MOE_TOKENS and pl.tensor.dim(residual, 0) >= MOE_TOKENS
            and pl.tensor.dim(query, 0) == MOE_TOKENS and pl.system.available_cluster_count() == 32):
        with pl.spmd(pl.system.available_cluster_count(), sync_start=True, name_hint="mhc_project_full"):
            _mhc_project_full(
                previous, residual, pre_mix, post_mix, residual_mix, function, scale, base, norm_weight,
                weights, kv_norm, rope, positions, slots, window, next_residual, next_pre, next_post,
                next_mix, payload, normalized, workspace, scales, query,
            )
    else:
        with pl.spmd(pl.system.available_cluster_count(), sync_start=True, name_hint="mhc_project"):
            _mhc_project(
                previous, residual, pre_mix, post_mix, residual_mix, function, scale, base, norm_weight,
                weights, kv_norm, rope, positions, slots, window, next_residual, next_pre, next_post,
                next_mix, payload, normalized, workspace, scales, query,
            )


MHC_GATE_SOURCE = materialize_kernel_source(
    '#define MEGA_MHC_GATE\n#include "mhc.cpp"\n', MHC_SOURCE, MHC_SOURCE.parent / "mega_gate.cpp",
)


@pl.jit.extern(
    core_type="mixed", aic_source=MHC_GATE_SOURCE, aiv_source=MHC_GATE_SOURCE,
    dual_aiv_dispatch=True, include_dirs=MHC_INCLUDES,
)
def _mhc_gate(
    previous: pl.Tensor, residual: pl.Tensor, pre_mix: pl.Tensor,
    post_mix: pl.Tensor, residual_mix: pl.Tensor, function: pl.Tensor,
    scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor,
    gate_weight: pl.Tensor, bias: pl.Tensor, l2p: pl.Tensor, rc: pl.Tensor,
    moe_workspace: pl.InOut[pl.Tensor],
    next_residual: pl.Out[pl.Tensor], next_pre_mix: pl.Out[pl.Tensor],
    next_post_mix: pl.Out[pl.Tensor], next_residual_mix: pl.Out[pl.Tensor],
    normalized: pl.Out[pl.Tensor], workspace: pl.Out[pl.Tensor],
    indices: pl.Out[pl.Tensor], weights: pl.Out[pl.Tensor],
    payload_offset: pl.Scalar[pl.INT64], scale_offset: pl.Scalar[pl.INT64], moe_input: pl.Scalar[pl.INT64],
    active: pl.Scalar[pl.INT32], table_offset: pl.Scalar[pl.INT32], seed: pl.Scalar[pl.INT32],
    rank: pl.Scalar[pl.INT32], peers: pl.Scalar[pl.INT32], balanced_slots: pl.Scalar[pl.INT32],
):
    ...


@pl.jit.inline(auto_scope=False)
def mhc_gate(
    previous: pl.Tensor, residual: pl.Tensor, pre_mix: pl.Tensor,
    post_mix: pl.Tensor, residual_mix: pl.Tensor, function: pl.Tensor,
    scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor,
    next_residual: pl.Out[pl.Tensor], next_pre_mix: pl.Out[pl.Tensor],
    next_post_mix: pl.Out[pl.Tensor], next_residual_mix: pl.Out[pl.Tensor],
    normalized: pl.Out[pl.Tensor], moe_workspace: pl.InOut[pl.Tensor],
    payload_offset: pl.constexpr, scale_offset: pl.constexpr,
    gate_weight: pl.Tensor, bias: pl.Tensor, l2p: pl.Tensor, rc: pl.Tensor,
    indices: pl.Out[pl.Tensor], weights: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT32], table_offset: pl.Scalar[pl.INT32], seed: pl.Scalar[pl.INT32],
    experts: pl.constexpr, capacity: pl.constexpr,
    rank: pl.Scalar[pl.INT32], peers: pl.constexpr, balanced_slots: pl.constexpr,
):
    """Publish normalized rows and their selected routes using one workspace."""
    rows = pl.tensor.dim(previous, 0)
    mhc_size = (rows + 63) // 64 * 64 * 8 * (MIX_HC + 2)
    gate_size = capacity * MEGA_GATE_MAX_SPLITS * ((experts + 15) // 16 * 16)
    workspace = pl.create_tensor([pl.max(mhc_size, gate_size)], dtype=pl.FP32)
    workers = pl.system.available_cluster_count()
    with pl.spmd(workers, sync_start=True, name_hint="mhc_gate"):
        _mhc_gate(
            previous, residual, pre_mix, post_mix, residual_mix, function, scale, base, norm_weight,
            gate_weight, bias, l2p, rc, moe_workspace, next_residual, next_pre_mix, next_post_mix,
            next_residual_mix, normalized, workspace, indices, weights,
            payload_offset, scale_offset, 1, active, table_offset, seed, rank, peers, balanced_slots,
        )


def _mega_mhc_abi(
    previous: pl.Tensor, residual: pl.Tensor, pre_mix: pl.Tensor,
    post_mix: pl.Tensor, residual_mix: pl.Tensor, function: pl.Tensor,
    scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor,
    next_residual: pl.Out[pl.Tensor], next_pre_mix: pl.Out[pl.Tensor],
    next_post_mix: pl.Out[pl.Tensor], next_residual_mix: pl.Out[pl.Tensor],
    payload: pl.Out[pl.Tensor], normalized: pl.Out[pl.Tensor],
    workspace: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor],
    scale_offset: pl.Scalar[pl.INT64], moe_input: pl.Scalar[pl.INT64],
):
    ...


def _bind_mhc(name: str, rows: int = 0):
    """Publish the standalone HC ABI with a dynamic row count or a checked prefix."""
    source = MHC_SOURCE
    if rows:
        source = materialize_kernel_source(f'#define MHC_FIXED_ROWS {rows}\n#include "mhc.cpp"\n', MHC_SOURCE)
    kernel = pl.jit.extern(
        core_type="mixed", aic_source=source, aiv_source=source, dual_aiv_dispatch=True, include_dirs=MHC_INCLUDES,
    )(_mega_mhc_abi)
    kernel.__name__ = name
    return kernel


# Specialize up to two 256-row tiles. Longer batches use the
# general HC entry to limit the number of active instruction streams.
FIXED_HC_ROW_LIMIT = 512
DRAFT_MHC_ROWS = DECODE_BATCH * DSPARK_QUERY_WIDTH
_mega_mhc = _bind_mhc("_mega_mhc")
_target_mhc = _bind_mhc("_target_mhc", MOE_TOKENS)
_draft_mhc = _bind_mhc("_draft_mhc", DRAFT_MHC_ROWS)


@pl.jit.inline(auto_scope=False)
def mega_mhc(
    previous: pl.Tensor, residual: pl.Tensor, pre_mix: pl.Tensor,
    post_mix: pl.Tensor, residual_mix: pl.Tensor, function: pl.Tensor,
    scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor,
    next_residual: pl.Out[pl.Tensor], next_pre_mix: pl.Out[pl.Tensor],
    next_post_mix: pl.Out[pl.Tensor], next_residual_mix: pl.Out[pl.Tensor],
    normalized: pl.Out[pl.Tensor], payload: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor],
) -> pl.Scalar[pl.TASK_ID]:
    """Publish lazy HC state and normalized activations for the live rows."""
    rows = pl.tensor.dim(previous, 0)
    workspace_rows = (rows + 63) // 64 * 64
    workspace = pl.create_tensor([workspace_rows * 8 * (MIX_HC + 2)], dtype=pl.FP32)
    # FFTS notifications need all available clusters to participate.
    workers = pl.system.available_cluster_count()
    complete = workers == 32 and pl.tensor.dim(residual, 0) >= rows
    ready = pl.system.task_invalid()
    if MOE_TOKENS <= FIXED_HC_ROW_LIMIT and rows == MOE_TOKENS and complete:
        with pl.spmd(workers, sync_start=True, name_hint="target_mhc") as ready:
            _target_mhc(
                previous, residual, pre_mix, post_mix, residual_mix, function, scale, base, norm_weight,
                next_residual, next_pre_mix, next_post_mix, next_residual_mix, payload, normalized, workspace, scales, 0, 0,
            )
    elif DRAFT_MHC_ROWS <= FIXED_HC_ROW_LIMIT and rows == DRAFT_MHC_ROWS and complete:
        with pl.spmd(workers, sync_start=True, name_hint="draft_mhc") as ready:
            _draft_mhc(
                previous, residual, pre_mix, post_mix, residual_mix, function, scale, base, norm_weight,
                next_residual, next_pre_mix, next_post_mix, next_residual_mix, payload, normalized, workspace, scales, 0, 0,
            )
    else:
        with pl.spmd(workers, sync_start=True, name_hint="mega_mhc") as ready:
            _mega_mhc(
                previous, residual, pre_mix, post_mix, residual_mix, function, scale, base, norm_weight,
                next_residual, next_pre_mix, next_post_mix, next_residual_mix, payload, normalized, workspace, scales, 0, 0,
            )
    return ready


# Standalone HC accepts dynamic lengths up to 8K. The full Prefill entry
# specializes MOE_TOKENS to its aligned local capacity before importing HC.
MHC_REPLAY_SOURCE = materialize_kernel_source(
    f'#define MHC_REPLAY\n#define MHC_REPLAY_ROWS {max(MOE_TOKENS, 8192)}\n#include "mhc.cpp"\n', MHC_SOURCE,
)


@pl.jit.extern(
    core_type="mixed", aic_source=MHC_REPLAY_SOURCE, aiv_source=MHC_REPLAY_SOURCE,
    dual_aiv_dispatch=True, include_dirs=MHC_INCLUDES,
)
def _mega_mhc_replay(
    previous: pl.Tensor, residual: pl.Tensor, pre_mix: pl.Tensor,
    post_mix: pl.Tensor, residual_mix: pl.Tensor, function: pl.Tensor,
    scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor, replay_rows: pl.Tensor,
    next_residual: pl.Out[pl.Tensor], next_pre_mix: pl.Out[pl.Tensor],
    next_post_mix: pl.Out[pl.Tensor], next_residual_mix: pl.Out[pl.Tensor],
    payload: pl.Out[pl.Tensor], kv_hidden: pl.Out[pl.Tensor],
    workspace: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor], q_hidden: pl.Out[pl.Tensor],
    encoder_active: pl.Scalar[pl.INT32], decoder_active: pl.Scalar[pl.INT32],
):
    ...


@pl.jit.inline(auto_scope=False)
def mega_mhc_replay(
    previous: pl.Tensor, residual: pl.Tensor, pre_mix: pl.Tensor,
    post_mix: pl.Tensor, residual_mix: pl.Tensor, function: pl.Tensor,
    scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor, replay_rows: pl.Tensor,
    encoder_active: pl.Scalar[pl.INT32], decoder_active: pl.Scalar[pl.INT32],
    next_residual: pl.Out[pl.Tensor], next_pre_mix: pl.Out[pl.Tensor],
    next_post_mix: pl.Out[pl.Tensor], next_residual_mix: pl.Out[pl.Tensor],
    q_hidden: pl.Out[pl.Tensor], kv_hidden: pl.Out[pl.Tensor],
    payload: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor],
):
    """Publish all CP1 KV inputs and compact BF16/MXFP8 queries and HC state at layer 20."""
    rows = pl.tensor.dim(previous, 0)
    workspace_rows = (rows + 63) // 64 * 64
    workspace = pl.create_tensor([workspace_rows * 8 * (MIX_HC + 2)], dtype=pl.FP32)
    with pl.spmd(pl.system.available_cluster_count(), sync_start=True, name_hint="mega_mhc_replay"):
        _mega_mhc_replay(
            previous, residual, pre_mix, post_mix, residual_mix, function, scale, base, norm_weight,
            replay_rows, next_residual, next_pre_mix, next_post_mix, next_residual_mix,
            payload, kv_hidden, workspace, scales, q_hidden, encoder_active, decoder_active,
        )


@pl.jit.extern(
    core_type="mixed", aic_source=MHC_SOURCE, aiv_source=MHC_SOURCE,
    dual_aiv_dispatch=True, include_dirs=MHC_INCLUDES,
)
def _mega_mhc_moe(
    previous: pl.Tensor, residual: pl.Tensor, pre_mix: pl.Tensor,
    post_mix: pl.Tensor, residual_mix: pl.Tensor, function: pl.Tensor,
    scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor,
    moe_workspace: pl.InOut[pl.Tensor],
    next_residual: pl.Out[pl.Tensor], next_pre_mix: pl.Out[pl.Tensor],
    next_post_mix: pl.Out[pl.Tensor], next_residual_mix: pl.Out[pl.Tensor],
    normalized: pl.Out[pl.Tensor],
    workspace: pl.Out[pl.Tensor],
    payload_offset: pl.Scalar[pl.INT64], scale_offset: pl.Scalar[pl.INT64], moe_input: pl.Scalar[pl.INT64],
):
    ...


@pl.jit.inline(auto_scope=False)
def mega_mhc_moe(
    previous: pl.Tensor, residual: pl.Tensor, pre_mix: pl.Tensor,
    post_mix: pl.Tensor, residual_mix: pl.Tensor, function: pl.Tensor,
    scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor,
    next_residual: pl.Out[pl.Tensor], next_pre_mix: pl.Out[pl.Tensor],
    next_post_mix: pl.Out[pl.Tensor], next_residual_mix: pl.Out[pl.Tensor],
    normalized: pl.Out[pl.Tensor], moe_workspace: pl.InOut[pl.Tensor],
    payload_offset: pl.constexpr, scale_offset: pl.constexpr,
):
    """Write row-major MXFP8 directly into the symmetric MegaMoE input window."""
    rows = pl.tensor.dim(previous, 0)
    workspace_rows = (rows + 63) // 64 * 64
    workspace = pl.create_tensor([workspace_rows * 8 * (MIX_HC + 2)], dtype=pl.FP32)
    workers = pl.system.available_cluster_count()
    with pl.spmd(workers, sync_start=True, name_hint="mega_mhc"):
        _mega_mhc_moe(
            previous, residual, pre_mix, post_mix, residual_mix, function, scale, base, norm_weight,
            moe_workspace, next_residual, next_pre_mix, next_post_mix, next_residual_mix, normalized, workspace,
            payload_offset, scale_offset, 1,
        )


@pl.jit.incore(level=pl.Level.AIV)
def _hc_pre_reduce_mix(
    partials: pl.Tensor, squares: pl.Tensor, scale: pl.Tensor, base: pl.Tensor,
    pre: pl.Out[pl.Tensor], post: pl.Out[pl.Tensor], mix: pl.Out[pl.Tensor],
    rows: pl.Scalar[pl.INDEX],
):
    """Reduce split-K projection and compute all three HC mixes in registers."""
    pre_flat = pl.tensor.view(pre, [1, rows * 4])
    post_flat = pl.tensor.view(post, [1, rows * 4])
    out = pl.tensor.view(mix, [rows, 16])
    bias_flat = pl.tensor.view(base, [1, MIX_HC])
    scale_flat = pl.tensor.view(scale, [1, 3])
    blocks = (rows + 3) // 4
    workers = pl.tile.get_block_num()
    worker = pl.tile.get_block_idx()
    bias = pl.reshape(pl.load(bias_flat, [0, 0], [1, 32], valid_shape=[1, MIX_HC], target_memory=pl.Mem.Vec), [32])
    scale_values = pl.reshape(pl.load(scale_flat, [0, 0], [1, 8], valid_shape=[1, 3], target_memory=pl.Mem.Vec), [8])
    for block in pl.range(worker, blocks, workers):
        first = block * 4
        live = pl.min(4, rows - first)
        acc = pl.load(partials, [0, first, 0], [PROJECTION_SPLITS, 4, MIX_HC], target_memory=pl.Mem.Vec)
        flat = pl.reshape(acc, [PROJECTION_SPLITS, 4 * MIX_HC])
        sums = pl.reshape(pl.tile.col_sum(flat), [4 * MIX_HC])
        square_blocks = pl.load(squares, [0, first], [PROJECTION_SPLITS, 8], valid_shape=[PROJECTION_SPLITS, 4], target_memory=pl.Mem.Vec)
        square = pl.reshape(pl.tile.col_sum(square_blocks), [8])
        pre_values = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
        post_values = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
        dest = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
        with pl.reg_scope(auto_sync=False):
            pl.reg.mem_bar("VST_VLD")
            small = pl.reg.active_mask(16, lanes=64)
            full = pl.reg.full_mask(lanes=64)
            lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
            col = pl.reg.bitwise_and(lane, pl.reg.broadcast(3, lanes=64, dtype=pl.UINT32), small)
            tk = pl.reg.shift_rights(lane, 2, small)
            index = pl.reg.add(pl.reg.shift_lefts(tk, 4, small), pl.reg.shift_lefts(tk, 3, small), small)
            index = pl.reg.add(index, col, small)
            post_index = pl.reg.adds(index, 4, small)
            sq = pl.reg.gather(square, tk, small)
            variance = pl.reg.adds(pl.reg.muls(sq, HC_DIM_INV, small), NORM_EPS, small)
            one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
            inverse = pl.reg.sqrt(pl.reg.div(one, variance, small), small)
            b0 = pl.reg.gather(bias, col, small)
            b1 = pl.reg.gather(bias, pl.reg.adds(col, 4, small), small)
            s0 = pl.reg.broadcast(pl.reg.load(scale_values, 0, lanes=1), lanes=64, dtype=pl.FP32)
            s1 = pl.reg.broadcast(pl.reg.load(scale_values, 1, lanes=1), lanes=64, dtype=pl.FP32)
            v0 = pl.reg.mul(pl.reg.gather(sums, index, small), inverse, small)
            v1 = pl.reg.mul(pl.reg.gather(sums, post_index, small), inverse, small)
            pre_val = pl.reg.add(pl.reg.mul(v0, s0, small), b0, small)
            post_val = pl.reg.add(pl.reg.mul(v1, s1, small), b1, small)
            pre_neg = pl.reg.muls(pre_val, -1.0, small)
            post_neg = pl.reg.muls(post_val, -1.0, small)
            pre_exp = pl.reg.exp(pre_neg, small)
            post_exp = pl.reg.exp(post_neg, small)
            pre_denom = pl.reg.adds(pre_exp, 1.0, small)
            post_denom = pl.reg.adds(post_exp, 1.0, small)
            pre_sig = pl.reg.div(one, pre_denom, small)
            post_sig = pl.reg.div(one, post_denom, small)
            _pre = pl.reg.store(pre_values, 0, pl.reg.adds(pre_sig, HC_EPS, small), small)
            _post = pl.reg.store(post_values, 0, pl.reg.muls(post_sig, 2.0, small), small)
            inner = pl.reg.bitwise_and(lane, pl.reg.broadcast(15, lanes=64, dtype=pl.UINT32), full)
            token = pl.reg.bitwise_and(lane, pl.reg.broadcast(48, lanes=64, dtype=pl.UINT32), full)
            tk16 = pl.reg.shift_rights(lane, 4, full)
            comb_index = pl.reg.add(pl.reg.shift_lefts(tk16, 4, full), pl.reg.shift_lefts(tk16, 3, full), full)
            comb_index = pl.reg.add(comb_index, pl.reg.adds(inner, 8, full), full)
            sqw = pl.reg.gather(square, tk16, full)
            varw = pl.reg.adds(pl.reg.muls(sqw, HC_DIM_INV, full), NORM_EPS, full)
            invw = pl.reg.sqrt(pl.reg.div(one, varw, full), full)
            b2 = pl.reg.gather(bias, pl.reg.adds(inner, 8, full), full)
            s2 = pl.reg.broadcast(pl.reg.load(scale_values, 2, lanes=1), lanes=64, dtype=pl.FP32)
            raw = pl.reg.mul(pl.reg.gather(sums, comb_index, full), invw, full)
            value = pl.reg.add(pl.reg.mul(raw, s2, full), b2, full)
            colw = pl.reg.bitwise_and(inner, pl.reg.broadcast(3, lanes=64, dtype=pl.UINT32), full)
            roww = pl.reg.shift_rights(inner, 2, full)
            perm = pl.reg.add(pl.reg.add(token, pl.reg.shift_lefts(colw, 2, full), full), roww, full)
            perm1 = pl.reg.bitwise_xor(lane, pl.reg.broadcast(1, lanes=64, dtype=pl.UINT32), full)
            perm2 = pl.reg.bitwise_xor(lane, pl.reg.broadcast(2, lanes=64, dtype=pl.UINT32), full)
            maximum_pair = pl.reg.maximum(value, pl.reg.gather_lanes(value, perm1), full)
            maximum = pl.reg.maximum(maximum_pair, pl.reg.gather_lanes(maximum_pair, perm2), full)
            value = pl.reg.exp(pl.reg.sub(value, maximum, full), full)
            total_pair = pl.reg.add(value, pl.reg.gather_lanes(value, perm1), full)
            total = pl.reg.add(total_pair, pl.reg.gather_lanes(total_pair, perm2), full)
            value = pl.reg.adds(pl.reg.div(value, total, full), HC_EPS, full)
            tr = pl.reg.gather_lanes(value, perm)
            total_pair = pl.reg.add(tr, pl.reg.gather_lanes(tr, perm1), full)
            total = pl.reg.add(total_pair, pl.reg.gather_lanes(total_pair, perm2), full)
            tr = pl.reg.div(tr, pl.reg.adds(total, HC_EPS, full), full)
            cur = pl.reg.gather_lanes(tr, perm)
            for iteration, (cur,) in pl.hardware_loop(HC_SINKHORN_ITER - 1, init_values=(cur,)):
                total_pair = pl.reg.add(cur, pl.reg.gather_lanes(cur, perm1), full)
                total = pl.reg.add(total_pair, pl.reg.gather_lanes(total_pair, perm2), full)
                cur = pl.reg.div(cur, pl.reg.adds(total, HC_EPS, full), full)
                tr = pl.reg.gather_lanes(cur, perm)
                total_pair = pl.reg.add(tr, pl.reg.gather_lanes(tr, perm1), full)
                total = pl.reg.add(total_pair, pl.reg.gather_lanes(total_pair, perm2), full)
                tr = pl.reg.div(tr, pl.reg.adds(total, HC_EPS, full), full)
                cur = pl.reg.gather_lanes(tr, perm)
                cur = pl.yield_(cur)
            _mix = pl.reg.store(dest, 0, cur, full)
        pre_tile = pl.set_validshape(pl.reshape(pre_values, [1, 64]), 1, live * 4)
        pl.store(pre_tile, [0, first * 4], pre_flat)
        post_tile = pl.set_validshape(pl.reshape(post_values, [1, 64]), 1, live * 4)
        pl.store(post_tile, [0, first * 4], post_flat)
        mix_tile = pl.set_validshape(pl.reshape(dest, [4, 16]), live, 16)
        pl.store(mix_tile, [first, 0], out)


    return pre, post, mix


HC_MX_SCALE_GROUPS = D // 32


@pl.jit.inline
def _hc_quantize_native_row(
    normalized: pl.Tile[[1, D], pl.BF16, pl.Mem.Vec],
    packed: pl.Tile[[16, HC_MX_SCALE_GROUPS], pl.UINT8, pl.Mem.Vec],
    local: pl.Scalar[pl.INDEX],
):
    """Round 32-value BF16 groups upward to their E8M0 scales and store E4M3 bytes."""
    source = pl.reshape(normalized, [D])
    payload_tile = pl.create_tile([D], dtype=pl.INT8, target_memory=pl.Mem.Vec)
    payload_words = pl.reinterpret_view(payload_tile, pl.UINT32, shape=[D // 4])
    packed_flat = pl.reshape(packed, [16 * HC_MX_SCALE_GROUPS])
    with pl.reg_scope(auto_sync=False):
        pl.reg.mem_bar("VST_VLD")
        wide_mask = pl.reg.full_mask(lanes=256)
        group_mask = pl.reg.full_mask(lanes=8)
        # BF16 magnitude bits encode the upward-rounded E8M0 exponent of amax / 448.
        abs_mask = pl.reg.broadcast(32767, lanes=256, dtype=pl.UINT16)
        exp_bias = pl.reg.broadcast(993, lanes=8, dtype=pl.UINT16)
        exp_mask = pl.reg.broadcast(32640, lanes=8, dtype=pl.UINT16)
        inv_bias = pl.reg.broadcast(32512, lanes=8, dtype=pl.UINT16)
        for batch in pl.hardware_loop(D // 256):
            values = pl.reg.load(source, batch * 256, lanes=256)
            bits = pl.reg.interpret_cast(values, dtype=pl.UINT16)
            magnitude = pl.reg.bitwise_and(bits, abs_mask, wide_mask)
            maxima = pl.reg.reduce_max(magnitude, wide_mask, group_size=32)
            bounded = pl.reg.maximums(maxima, 14433, group_mask)
            exponent = pl.reg.sub(bounded, exp_bias, group_mask)
            shared = pl.reg.bitwise_and(exponent, exp_mask, group_mask)
            inv = pl.reg.sub(inv_bias, shared, group_mask)
            reciprocal = pl.reg.interpret_cast(pl.reg.group_broadcast(inv, lanes=256), dtype=pl.BF16)
            scaled = pl.reg.mul(values, reciprocal)
            wide = pl.reg.convert(scaled, dtype=pl.FP32)
            fp8 = pl.reg.convert(wide, dtype=pl.FP8E4M3FN, rounding="R", saturate=False)
            words = pl.reg.interpret_cast(fp8, dtype=pl.UINT32)
            _payload = pl.reg.store(payload_words, batch * 64, words)
            code = pl.reg.shift_rights(shared, 7, group_mask)
            byte_codes = pl.reg.convert(code, dtype=pl.UINT8, saturate=False)
            _codes = pl.reg.store(packed_flat, local * HC_MX_SCALE_GROUPS + batch * 8, byte_codes, group_mask)
    return pl.reshape(payload_tile, [1, D])


@pl.jit.inline
def _hc_collapse_rows(
    x_hc: pl.Tensor,
    pre_mix: pl.Tensor,
    output: pl.Tensor,
    norm_weight: pl.Tensor,
    raw_output: pl.Tensor,
    active_rows: pl.Scalar[pl.INDEX],
    worker_limit: pl.constexpr,
    row_tile: pl.constexpr,
    store_raw: pl.constexpr,
):
    """Normalize the BF16 collapse and optionally retain the raw collapse."""
    tokens = pl.tensor.dim(x_hc, 0)
    x_flat = pl.reshape(x_hc, [tokens, HC_DIM])
    mix_flat = pl.reshape(pre_mix, [1, tokens * HC_MULT])
    work_rows = tokens
    workers = pl.min((work_rows + row_tile - 1) // row_tile, pl.min(worker_limit, pl.system.available_aiv_count()))
    with pl.spmd(
        pl.max(workers, 1),
        name_hint="hc_collapse_norm",
        allow_early_resolve=True,
    ):
        block = pl.tile.get_block_idx()
        gamma = pl.load(norm_weight, [0], [D], target_memory=pl.Mem.Vec)
        for start in pl.range(block * row_tile, tokens, pl.tile.get_block_num() * row_tile):
            rows = pl.min(row_tile, tokens - start)
            mix = pl.load(
                mix_flat, [0, start * HC_MULT], [1, MIX_PAD],
                valid_shape=[1, rows * HC_MULT], target_memory=pl.MemorySpace.Vec,
            )
            for local in pl.pipeline(rows, stage=2):
                row = start + local
                source = pl.load(x_flat, [row, 0], [1, HC_DIM], target_memory=pl.MemorySpace.Vec)
                source = pl.reshape(source, [HC_DIM])
                collapsed = pl.create_tile([D], dtype=pl.BF16, target_memory=pl.MemorySpace.Vec)
                with pl.reg_scope():
                    full = pl.reg.full_mask(lanes=64)
                    mix0 = pl.reg.load(mix, offset=local * HC_MULT, lanes=1)
                    mix1 = pl.reg.load(mix, offset=local * HC_MULT + 1, lanes=1)
                    mix2 = pl.reg.load(mix, offset=local * HC_MULT + 2, lanes=1)
                    mix3 = pl.reg.load(mix, offset=local * HC_MULT + 3, lanes=1)
                    p0 = pl.reg.broadcast(mix0, lanes=64, dtype=pl.FP32)
                    p1 = pl.reg.broadcast(mix1, lanes=64, dtype=pl.FP32)
                    p2 = pl.reg.broadcast(mix2, lanes=64, dtype=pl.FP32)
                    p3 = pl.reg.broadcast(mix3, lanes=64, dtype=pl.FP32)
                    for chunk in pl.hardware_loop(D // 64):
                        offset = chunk * 64
                        stream0 = pl.reg.convert(pl.reg.load(source, offset=offset, lanes=64), dtype=pl.FP32)
                        x0 = pl.reg.mul(stream0, p0, full)
                        stream1 = pl.reg.convert(pl.reg.load(source, offset=D + offset, lanes=64), dtype=pl.FP32)
                        x1 = pl.reg.mul(stream1, p1, full)
                        stream2 = pl.reg.convert(pl.reg.load(source, offset=2 * D + offset, lanes=64), dtype=pl.FP32)
                        x2 = pl.reg.mul(stream2, p2, full)
                        stream3 = pl.reg.convert(pl.reg.load(source, offset=3 * D + offset, lanes=64), dtype=pl.FP32)
                        x3 = pl.reg.mul(stream3, p3, full)
                        value = pl.reg.add(pl.reg.add(pl.reg.add(x0, x1, full), x2, full), x3, full)
                        rounded = pl.reg.convert(value, dtype=pl.BF16, rounding="R", saturate=False)
                        _stored = pl.reg.store(collapsed, offset=offset, value=rounded, mask=full)
                collapsed = pl.reshape(collapsed, [1, D])
                if store_raw:
                    pl.store(collapsed, [row, 0], raw_output)
                if row < active_rows:
                    normalized = _rms_norm_rows(collapsed, gamma, D, 1, D * 4 // 5)
                    normalized = pl.reshape(normalized, [1, D])
                    pl.store(normalized, [row, 0], output)
                else:
                    zero = pl.tile.full([1, D], dtype=pl.BF16, value=0.0)
                    pl.store(zero, [row, 0], output)
                    if store_raw:
                        pl.store(zero, [row, 0], raw_output)
    return output


@pl.jit.inline(auto_scope=False)
def hc_head_norm(
    x_hc: pl.Tensor,
    pre_mix: pl.Tensor,
    norm_weight: pl.Tensor[[D], pl.BF16],
    output: pl.Tensor,
    worker_limit: pl.constexpr,
):
    """Collapse HC streams and normalize their rounded BF16 values."""
    tokens = pl.tensor.dim(x_hc, 0)
    return _hc_collapse_rows(
        x_hc, pre_mix, output, norm_weight, output, tokens, worker_limit, PRE_NORM_T_TILE,
        store_raw=False,
    )


@pl.jit.inline(auto_scope=False)
def hc_head_norm_store(
    x_hc: pl.Tensor,
    pre_mix: pl.Tensor,
    norm_weight: pl.Tensor,
    output: pl.Tensor,
    collapsed: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    worker_limit: pl.constexpr,
):
    """Store collapsed and normalized active rows and zero both padded tails."""
    tokens = pl.tensor.dim(x_hc, 0)
    active_rows = pl.max(pl.min(pl.cast(num_tokens, pl.INDEX), tokens), 0)
    return _hc_collapse_rows(
        x_hc, pre_mix, output, norm_weight, collapsed, active_rows,
        worker_limit, PRE_NORM_STORE_T_TILE, store_raw=True,
    )


@pl.jit.inline
def zero_bf16_padding(x: pl.Tensor, valid_rows: pl.Scalar[pl.INT32]):
    """Zero padding rows beyond the local active token count."""
    tokens = pl.tensor.dim(x, 0)
    if tokens > 0 and valid_rows < tokens:
        tiles = (tokens - valid_rows + PADDING_ROW_TILE - 1) // PADDING_ROW_TILE
        workers = pl.min(pl.min(tiles, 32), pl.system.available_aiv_count())
        for worker in pl.spmd(workers, name_hint="zero_bf16_padding"):
            for first in pl.range(valid_rows + worker * PADDING_ROW_TILE, tokens, workers * PADDING_ROW_TILE):
                if first + PADDING_ROW_TILE <= tokens:
                    x[first : first + PADDING_ROW_TILE, 0:D] = pl.full([PADDING_ROW_TILE, D], dtype=pl.BF16, value=0.0)
                else:
                    for row in pl.range(pl.max(first, valid_rows), tokens):
                        x[row : row + 1, 0:D] = pl.full([1, D], dtype=pl.BF16, value=0.0)


@pl.jit.incore
def _hc_capture(
    row_indices: pl.Tensor,
    residual: pl.InOut[pl.Tensor[[T_DYN, HC_MULT * D], pl.BF16]],
    captured: pl.InOut[pl.Tensor[[T_DYN, 3 * D], pl.BF16]],
    active_rows: pl.Scalar[pl.INT32],
    column: pl.Scalar[pl.INT32],
    launch_rows: pl.Scalar[pl.INDEX],
    clear_suffix: pl.constexpr,
    indexed: pl.constexpr,
):
    """Average the four BF16 residual streams into one captured column."""
    block = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    block_rows = (active_rows + workers - 1) // workers
    first = pl.min(block * block_rows, active_rows)
    last = pl.min(first + block_rows, active_rows)
    for row in pl.pipeline(first, last, 1, stage=2):
        source = row
        if indexed:
            source = pl.cast(pl.read(row_indices, [row]), pl.INDEX)
        view = pl.load(residual, [source, 0], [1, HC_MULT * D], target_memory=pl.Mem.Vec)
        inputs = pl.reshape(view, [HC_MULT * D])
        mean = pl.create_tile([D], dtype=pl.BF16, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            mask = pl.reg.full_mask(lanes=LANES)
            for part in pl.hardware_loop(D // LANES):
                offset = part * LANES
                x0 = pl.reg.convert(pl.reg.load(inputs, offset, lanes=LANES), dtype=pl.FP32)
                x1 = pl.reg.convert(pl.reg.load(inputs, D + offset, lanes=LANES), dtype=pl.FP32)
                x2 = pl.reg.convert(pl.reg.load(inputs, 2 * D + offset, lanes=LANES), dtype=pl.FP32)
                x3 = pl.reg.convert(pl.reg.load(inputs, 3 * D + offset, lanes=LANES), dtype=pl.FP32)
                total = pl.reg.add(x0, x1, mask)
                total = pl.reg.add(total, x2, mask)
                total = pl.reg.add(total, x3, mask)
                average = pl.reg.muls(total, 0.25, mask)
                bf16 = pl.reg.convert(average, dtype=pl.BF16, rounding="R", saturate=False)
                _stored = pl.reg.store(mean, offset, bf16, mask)
        pl.store(pl.reshape(mean, [1, D]), [row, column], captured)
    if clear_suffix:
        for row in pl.range(active_rows + block, launch_rows, workers):
            zero = pl.tile.full([1, D], dtype=pl.BF16, value=0.0)
            pl.store(zero, [row, column], captured)
    return residual, captured


@pl.jit.inline(auto_scope=False)
def hc_capture(
    residual: pl.InOut[pl.Tensor], captured: pl.InOut[pl.Tensor],
    active_rows: pl.Scalar[pl.INT32], column: pl.Scalar[pl.INT32],
    launch_rows: pl.Scalar[pl.INDEX], clear_suffix: pl.constexpr,
):
    """Capture active residual rows and optionally initialize the planned suffix."""
    workers = pl.max(1, pl.min(launch_rows, pl.system.available_aiv_count()))
    row_indices = pl.create_tensor([1], dtype=pl.INT32)
    with pl.spmd(workers, name_hint="hc_capture"):
        _hc_capture(row_indices, residual, captured, active_rows, column, launch_rows, clear_suffix, False)


@pl.jit.inline(auto_scope=False)
def hc_capture_indexed(
    residual: pl.Tensor, captured: pl.Tensor, row_indices: pl.Tensor,
    active_rows: pl.Scalar[pl.INT32], column: pl.Scalar[pl.INT32],
):
    """Capture the selected residual rows in compact order."""
    launch_rows = pl.cast(active_rows, pl.INDEX)
    workers = pl.max(1, pl.min(launch_rows, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="hc_capture_indexed"):
        _hc_capture(row_indices, residual, captured, active_rows, column, launch_rows, False, True)


@pl.jit.inline
def hc_post(
    x: pl.Tensor, residual: pl.Tensor, post: pl.Tensor,
    comb: pl.Tensor, output: pl.Out[pl.Tensor], width: pl.constexpr,
    deps: pl.Array[2, pl.TASK_ID], dep_count: pl.constexpr,
):
    """Accumulate HC_MULT post in FP32 and store the residual in BF16."""
    tokens = pl.tensor.dim(x, 0)
    post = pl.reshape(post, [tokens, HC_MULT])
    comb = pl.reshape(comb, [tokens, HC_MULT * HC_MULT])
    residual = pl.reshape(residual, [tokens * HC_MULT, D])
    out = pl.reshape(output, [tokens * HC_MULT, D])
    tiles = tokens * (D // width)
    workers = pl.min(tiles, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="hc_post", deps=[deps[i] for i in range(dep_count)]):
        block = pl.tile.get_block_idx()
        block_tiles = (tiles + workers - 1) // workers
        # Give idle workers an empty pipeline range, including its stage-2 tail.
        first = pl.min(block * block_tiles, tiles)
        last = pl.min(first + block_tiles, tiles)
        for work in pl.pipeline(first, last, 1, stage=2):
            row = work % tokens
            col = work // tokens * width
            value = pl.reshape(pl.load(x, [row, col], [1, width], target_memory=pl.Mem.Vec), [width])
            streams = pl.load(residual, [row * HC_MULT, col], [HC_MULT, width], target_memory=pl.Mem.Vec)
            streams = pl.reshape(streams, [HC_MULT * width])
            mix = pl.reshape(pl.load(comb, [row, 0], [1, HC_MULT * HC_MULT], target_memory=pl.Mem.Vec), [HC_MULT * HC_MULT])
            weights = pl.load(post, [row, 0], [1, 8], valid_shape=[1, HC_MULT], target_memory=pl.Mem.Vec)
            weights = pl.reshape(weights, [8])
            result = pl.create_tile([HC_MULT * width], dtype=pl.BF16, target_memory=pl.Mem.Vec)
            with pl.reg_scope():
                mask = pl.reg.full_mask(lanes=LANES)
                p0 = pl.reg.broadcast(pl.reg.load(weights, 0, lanes=1), lanes=LANES, dtype=pl.FP32)
                c00 = pl.reg.broadcast(pl.reg.load(mix, 0, lanes=1), lanes=LANES, dtype=pl.FP32)
                c10 = pl.reg.broadcast(pl.reg.load(mix, 4, lanes=1), lanes=LANES, dtype=pl.FP32)
                c20 = pl.reg.broadcast(pl.reg.load(mix, 8, lanes=1), lanes=LANES, dtype=pl.FP32)
                c30 = pl.reg.broadcast(pl.reg.load(mix, 12, lanes=1), lanes=LANES, dtype=pl.FP32)
                p1 = pl.reg.broadcast(pl.reg.load(weights, 1, lanes=1), lanes=LANES, dtype=pl.FP32)
                c01 = pl.reg.broadcast(pl.reg.load(mix, 1, lanes=1), lanes=LANES, dtype=pl.FP32)
                c11 = pl.reg.broadcast(pl.reg.load(mix, 5, lanes=1), lanes=LANES, dtype=pl.FP32)
                c21 = pl.reg.broadcast(pl.reg.load(mix, 9, lanes=1), lanes=LANES, dtype=pl.FP32)
                c31 = pl.reg.broadcast(pl.reg.load(mix, 13, lanes=1), lanes=LANES, dtype=pl.FP32)
                p2 = pl.reg.broadcast(pl.reg.load(weights, 2, lanes=1), lanes=LANES, dtype=pl.FP32)
                c02 = pl.reg.broadcast(pl.reg.load(mix, 2, lanes=1), lanes=LANES, dtype=pl.FP32)
                c12 = pl.reg.broadcast(pl.reg.load(mix, 6, lanes=1), lanes=LANES, dtype=pl.FP32)
                c22 = pl.reg.broadcast(pl.reg.load(mix, 10, lanes=1), lanes=LANES, dtype=pl.FP32)
                c32 = pl.reg.broadcast(pl.reg.load(mix, 14, lanes=1), lanes=LANES, dtype=pl.FP32)
                p3 = pl.reg.broadcast(pl.reg.load(weights, 3, lanes=1), lanes=LANES, dtype=pl.FP32)
                c03 = pl.reg.broadcast(pl.reg.load(mix, 3, lanes=1), lanes=LANES, dtype=pl.FP32)
                c13 = pl.reg.broadcast(pl.reg.load(mix, 7, lanes=1), lanes=LANES, dtype=pl.FP32)
                c23 = pl.reg.broadcast(pl.reg.load(mix, 11, lanes=1), lanes=LANES, dtype=pl.FP32)
                c33 = pl.reg.broadcast(pl.reg.load(mix, 15, lanes=1), lanes=LANES, dtype=pl.FP32)
                for part in pl.hardware_loop(width // LANES):
                    i = part * LANES
                    activation = pl.reg.convert(pl.reg.load(value, i, lanes=LANES), dtype=pl.FP32)
                    r0 = pl.reg.convert(pl.reg.load(streams, i, lanes=LANES), dtype=pl.FP32)
                    r1 = pl.reg.convert(pl.reg.load(streams, width + i, lanes=LANES), dtype=pl.FP32)
                    r2 = pl.reg.convert(pl.reg.load(streams, 2 * width + i, lanes=LANES), dtype=pl.FP32)
                    r3 = pl.reg.convert(pl.reg.load(streams, 3 * width + i, lanes=LANES), dtype=pl.FP32)
                    acc0 = pl.reg.mul(activation, p0, mask)
                    acc0 = pl.reg.mula(acc0, r0, c00, mask)
                    acc0 = pl.reg.mula(acc0, r1, c10, mask)
                    acc0 = pl.reg.mula(acc0, r2, c20, mask)
                    acc0 = pl.reg.mula(acc0, r3, c30, mask)
                    bf0 = pl.reg.convert(acc0, dtype=pl.BF16, rounding="R", saturate=False)
                    _store0 = pl.reg.store(result, 0 * width + i, bf0, mask)
                    acc1 = pl.reg.mul(activation, p1, mask)
                    acc1 = pl.reg.mula(acc1, r0, c01, mask)
                    acc1 = pl.reg.mula(acc1, r1, c11, mask)
                    acc1 = pl.reg.mula(acc1, r2, c21, mask)
                    acc1 = pl.reg.mula(acc1, r3, c31, mask)
                    bf1 = pl.reg.convert(acc1, dtype=pl.BF16, rounding="R", saturate=False)
                    _store1 = pl.reg.store(result, 1 * width + i, bf1, mask)
                    acc2 = pl.reg.mul(activation, p2, mask)
                    acc2 = pl.reg.mula(acc2, r0, c02, mask)
                    acc2 = pl.reg.mula(acc2, r1, c12, mask)
                    acc2 = pl.reg.mula(acc2, r2, c22, mask)
                    acc2 = pl.reg.mula(acc2, r3, c32, mask)
                    bf2 = pl.reg.convert(acc2, dtype=pl.BF16, rounding="R", saturate=False)
                    _store2 = pl.reg.store(result, 2 * width + i, bf2, mask)
                    acc3 = pl.reg.mul(activation, p3, mask)
                    acc3 = pl.reg.mula(acc3, r0, c03, mask)
                    acc3 = pl.reg.mula(acc3, r1, c13, mask)
                    acc3 = pl.reg.mula(acc3, r2, c23, mask)
                    acc3 = pl.reg.mula(acc3, r3, c33, mask)
                    bf3 = pl.reg.convert(acc3, dtype=pl.BF16, rounding="R", saturate=False)
                    _store3 = pl.reg.store(result, 3 * width + i, bf3, mask)
            pl.store(pl.reshape(result, [HC_MULT, width]), [row * HC_MULT, col], out)
    return output


@pl.jit.inline
def _hc_norm_pair(
    source: pl.Tile[[2, D], pl.BF16, pl.Mem.Vec],
    gamma: pl.Tile[[D], pl.BF16, pl.Mem.Vec],
):
    """Normalize two BF16 rows while sharing each gamma vector."""
    x = pl.reshape(source, [2 * D])
    out = pl.create_tile([2 * D], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    with pl.reg_scope(auto_sync=False):
        pl.reg.mem_bar("VST_VLD")
        full = pl.reg.full_mask(lanes=64)
        zero = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        for part, (sum0, sum1) in pl.hardware_loop(D // 64, init_values=(zero, zero)):
            a = pl.reg.convert(pl.reg.load(x, part * 64, lanes=64), dtype=pl.FP32)
            b = pl.reg.convert(pl.reg.load(x, D + part * 64, lanes=64), dtype=pl.FP32)
            sum0 = pl.reg.mula(sum0, a, a, full)
            sum1 = pl.reg.mula(sum1, b, b, full)
            sum0, sum1 = pl.yield_(sum0, sum1)
        total0 = pl.reg.broadcast(pl.reg.reduce_sum(sum0, full, reassoc=True), lanes=64, dtype=pl.FP32)
        total1 = pl.reg.broadcast(pl.reg.reduce_sum(sum1, full, reassoc=True), lanes=64, dtype=pl.FP32)
        variance0 = pl.reg.adds(pl.reg.muls(total0, 1.0 / D, full), NORM_EPS, full)
        variance1 = pl.reg.adds(pl.reg.muls(total1, 1.0 / D, full), NORM_EPS, full)
        one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
        inv0 = pl.reg.sqrt(pl.reg.div(one, variance0, full), full)
        inv1 = pl.reg.sqrt(pl.reg.div(one, variance1, full), full)
        for part in pl.hardware_loop(D // 64):
            offset = part * 64
            value0 = pl.reg.convert(pl.reg.load(x, offset, lanes=64), dtype=pl.FP32)
            value1 = pl.reg.convert(pl.reg.load(x, D + offset, lanes=64), dtype=pl.FP32)
            weight = pl.reg.convert(pl.reg.load(gamma, offset, lanes=64), dtype=pl.FP32)
            scaled0 = pl.reg.mul(pl.reg.mul(value0, inv0, full), weight, full)
            scaled1 = pl.reg.mul(pl.reg.mul(value1, inv1, full), weight, full)
            _w0 = pl.reg.store(out, offset, pl.reg.convert(scaled0, dtype=pl.BF16, rounding="R", saturate=False), full)
            _w1 = pl.reg.store(out, D + offset, pl.reg.convert(scaled1, dtype=pl.BF16, rounding="R", saturate=False), full)
    return pl.reshape(out, [2, D])


@pl.jit.incore(level=pl.Level.AIV)
def _hc_pre_apply_norm_quant(
    x: pl.Tensor, incoming: pl.Tensor, weight: pl.Tensor,
    norm: pl.Out[pl.Tensor], payload: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor],
    row_tile: pl.Scalar[pl.INDEX],
):
    """Fuse BF16 collapse, paired RMS normalization and native MXFP8 quantization."""
    rows = pl.tensor.dim(x, 0)
    input_flat = pl.tensor.view(x, [rows, HC_DIM])
    coeff_flat = pl.tensor.view(incoming, [1, rows * HC_MULT])
    blocks = (rows + row_tile - 1) // row_tile
    workers = pl.tile.get_block_num()
    worker = pl.tile.get_block_idx()
    gamma = pl.load(weight, [0], [D], target_memory=pl.Mem.Vec)
    for block in pl.range(worker, blocks, workers):
        first = block * row_tile
        live = pl.min(row_tile, rows - first)
        packed = pl.tile.full([16, HC_MX_SCALE_GROUPS], dtype=pl.UINT8, value=0)
        for pair in pl.range((live + 1) // 2):
            row = first + pair * 2
            pair_rows = pl.min(2, rows - row)
            source_tile = pl.load(input_flat, [row, 0], [2, HC_DIM],
                                  valid_shape=[pair_rows, HC_DIM], target_memory=pl.Mem.Vec)
            source_padded = pl.tile.fillpad_inplace(source_tile, pad_value=pl.PadValue.zero)
            source_full = pl.set_validshape(source_padded, 2, HC_DIM)
            source = pl.reshape(source_full, [2 * HC_DIM])
            coeff_tile = pl.load(coeff_flat, [0, row * HC_MULT], [1, 8],
                                 valid_shape=[1, pair_rows * HC_MULT], target_memory=pl.Mem.Vec)
            coeff_padded = pl.tile.fillpad_inplace(coeff_tile, pad_value=pl.PadValue.zero)
            coeff_full = pl.set_validshape(coeff_padded, 1, 8)
            coeff = pl.reshape(coeff_full, [8])
            collapsed = pl.create_tile([2 * D], dtype=pl.BF16, target_memory=pl.Mem.Vec)
            with pl.reg_scope(auto_sync=False):
                pl.reg.mem_bar("VST_VLD")
                full = pl.reg.full_mask(lanes=64)
                for j in pl.hardware_loop(2):
                    c0 = pl.reg.broadcast(pl.reg.load(coeff, j * 4, lanes=1), lanes=64, dtype=pl.FP32)
                    c1 = pl.reg.broadcast(pl.reg.load(coeff, j * 4 + 1, lanes=1), lanes=64, dtype=pl.FP32)
                    c2 = pl.reg.broadcast(pl.reg.load(coeff, j * 4 + 2, lanes=1), lanes=64, dtype=pl.FP32)
                    c3 = pl.reg.broadcast(pl.reg.load(coeff, j * 4 + 3, lanes=1), lanes=64, dtype=pl.FP32)
                    for k in pl.hardware_loop(D // 64):
                        offset = j * HC_DIM + k * 64
                        v0 = pl.reg.convert(pl.reg.load(source, offset, lanes=64), dtype=pl.FP32)
                        v1 = pl.reg.convert(pl.reg.load(source, offset + D, lanes=64), dtype=pl.FP32)
                        v2 = pl.reg.convert(pl.reg.load(source, offset + 2 * D, lanes=64), dtype=pl.FP32)
                        v3 = pl.reg.convert(pl.reg.load(source, offset + 3 * D, lanes=64), dtype=pl.FP32)
                        acc = pl.reg.mul(v0, c0, full)
                        acc = pl.reg.mula(acc, v1, c1, full)
                        acc = pl.reg.mula(acc, v2, c2, full)
                        acc = pl.reg.mula(acc, v3, c3, full)
                        bf = pl.reg.convert(acc, dtype=pl.BF16, rounding="R", saturate=False)
                        _v = pl.reg.store(collapsed, j * D + k * 64, bf, full)
            norm_rows = _hc_norm_pair(pl.reshape(collapsed, [2, D]), gamma)
            norm_live = pl.set_validshape(norm_rows, pair_rows, D)
            pl.store(norm_live, [row, 0], norm)
            first_norm = norm_rows[0:1, :]
            first_payload = _hc_quantize_native_row(first_norm, packed, pair * 2)
            pl.store(pl.reinterpret_view(first_payload, pl.FP8E4M3FN), [row, 0], payload)
            if pair_rows == 2:
                second_norm = norm_rows[1:2, :]
                second_payload = _hc_quantize_native_row(second_norm, packed, pair * 2 + 1)
                pl.store(pl.reinterpret_view(second_payload, pl.FP8E4M3FN), [row + 1, 0], payload)
        bytes_2d = pl.reshape(packed, [1, 16 * HC_MX_SCALE_GROUPS])
        scratch = pl.create_tile([1, 64 + HC_MX_SCALE_GROUPS], dtype=pl.UINT8)
        zz = pl.tmov_x2zz(bytes_2d, scratch, group_axis=1, dst_rows=16, dst_cols=HC_MX_SCALE_GROUPS)
        flat_codes = pl.reshape(zz, [D // 64 * 32])
        pairs = pl.reinterpret_view(flat_codes, pl.INT16, shape=[D // 64, 16])
        band = pl.set_validshape(pairs, D // 64, live)
        pl.store(band, [0, first], scales)


    return norm, payload, scales


@pl.jit.incore(level=pl.Level.AIC)
def _hc_pre_projection_aic(
    weight: pl.Tensor, partials: pl.Out[pl.Tensor], row_blocks: pl.Scalar[pl.INDEX],
    row_tile: pl.constexpr, slots: pl.constexpr,
):
    """Consume the shared L1 activation ring with double-buffered L0 panels."""
    worker = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    pitch = row_blocks * row_tile
    partial_flat = pl.tensor.view(partials, [PROJECTION_SPLITS * pitch, MIX_HC])
    for work in pl.range(worker, row_blocks * PROJECTION_SPLITS, workers):
        row = work % row_blocks * row_tile
        split = work // row_blocks
        k_base = split * (HC_DIM // PROJECTION_SPLITS)
        for slot in pl.unroll(slots):
            pl.system.set_intra_block(pl.cast(slot, pl.INT32), pipe=pl.PipeType.MTE1)
            pl.system.set_intra_block(pl.cast(slot + 16, pl.INT32), pipe=pl.PipeType.MTE1)
        acc = pl.tile.create([row_tile, MIX_PAD], pl.FP32, target_memory=pl.Mem.Acc, compact=True)
        for stage in pl.range(HC_DIM // PROJECTION_SPLITS // PROJECTION_K_TILE):
            slot = stage % slots
            w_slot = stage % 2
            # The native weight ring is independent of the AIV activation ring.
            if stage >= 2:
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, w_slot + 4, core_type=pl.KernelType.AIC)
            weights: pl.Tile[[32, PROJECTION_K_TILE], pl.FP32, pl.MemRef("hc_projection_weight", slots=2)[w_slot], pl.Mem.Mat] = pl.load(weight, [0, k_base + stage * PROJECTION_K_TILE], [32, PROJECTION_K_TILE], valid_shape=[24, PROJECTION_K_TILE], target_memory=pl.Mem.Mat)
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, w_slot + 4, core_type=pl.KernelType.AIC)
            activation: pl.Tile[[row_tile, PROJECTION_K_TILE], pl.FP32, pl.MemRef("hc_projection_l1", slots=slots)[slot], pl.Mem.Mat] = pl.tile.create([row_tile, PROJECTION_K_TILE], pl.FP32, target_memory=pl.Mem.Mat)
            transposed = pl.tile.transpose_view(weights)
            pl.system.wait_intra_block(pl.cast(slot + slots, pl.INT32), pipe=pl.PipeType.MTE1)
            pl.system.wait_intra_block(pl.cast(slot + slots + 16, pl.INT32), pipe=pl.PipeType.MTE1)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, w_slot + 4, core_type=pl.KernelType.AIC)
            for inner in pl.range(PROJECTION_K_TILE // PROJECTION_L0_K_TILE):
                l0_slot = inner % 2
                if stage > 0 or inner >= 2:
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, l0_slot, core_type=pl.KernelType.AIC)
                left: pl.Tile[[row_tile, PROJECTION_L0_K_TILE], pl.FP32, pl.MemRef("hc_projection_left", slots=2)[l0_slot], pl.Mem.Left] = pl.tile.extract(activation, 0, inner * PROJECTION_L0_K_TILE, [row_tile, PROJECTION_L0_K_TILE], target_memory=pl.Mem.Left)
                right: pl.Tile[[PROJECTION_L0_K_TILE, MIX_PAD], pl.FP32, pl.MemRef("hc_projection_right", slots=2)[l0_slot], pl.Mem.Right] = pl.tile.extract(transposed, inner * PROJECTION_L0_K_TILE, 0, [PROJECTION_L0_K_TILE, MIX_PAD], target_memory=pl.Mem.Right)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, l0_slot, core_type=pl.KernelType.AIC)
                if inner == PROJECTION_K_TILE // PROJECTION_L0_K_TILE - 1:
                    if stage + slots < (HC_DIM // PROJECTION_SPLITS // PROJECTION_K_TILE):
                        pl.system.set_intra_block(pl.cast(slot, pl.INT32), pipe=pl.PipeType.MTE1)
                        pl.system.set_intra_block(pl.cast(slot + 16, pl.INT32), pipe=pl.PipeType.MTE1)
                    if stage + 2 < (HC_DIM // PROJECTION_SPLITS // PROJECTION_K_TILE):
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, w_slot + 4, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, l0_slot, core_type=pl.KernelType.AIC)
                acc = pl.tile.matmul_acc(acc, left, right, init_cond=(stage == 0 and inner == 0), tf32_mode="round_even")
                if stage < (HC_DIM // PROJECTION_SPLITS // PROJECTION_K_TILE) - 1 or inner < 2:
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, l0_slot, core_type=pl.KernelType.AIC)
        pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 7, core_type=pl.KernelType.AIC)
        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 7, core_type=pl.KernelType.AIC)
        output = pl.set_validshape(acc, row_tile, MIX_HC)
        pl.store(output, [split * pitch + row, 0], partial_flat)
        pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 7, core_type=pl.KernelType.AIC)
        pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 7, core_type=pl.KernelType.AIC)
        # Drain PIPE_FIX stores to GM before kernel exit and before reusing the L0/L1 ring.
        pl.system.barrier(pipe=pl.PipeType.ALL, core_type=pl.KernelType.AIC)
    return partials


@pl.jit.inline
def _hc_pre_projection_convert(
    flat: pl.Tile[[lane_rows * PROJECTION_K_TILE], pl.BF16, pl.Mem.Vec],
    packed: pl.Tile[[lane_rows, 2 * PROJECTION_K_TILE], pl.BF16, pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one)],
    sums: pl.Tile[[lane_rows], pl.FP32, pl.Mem.Vec],
    lane_rows: pl.constexpr,
):
    """Write FP32 NZ bytes through a padded BF16 carrier and accumulate row squares."""
    with pl.reg_scope(auto_sync=False):
        pl.reg.mem_bar("VST_VLD")
        full = pl.reg.full_mask(lanes=64)
        single = pl.reg.full_mask(lanes=1)
        zero = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        for local in pl.hardware_loop(lane_rows):
            for part, (square,) in pl.hardware_loop(PROJECTION_K_TILE // LANES, init_values=(zero,)):
                offset = local * PROJECTION_K_TILE + part * LANES
                b16 = pl.reg.load(flat, offset, lanes=64)
                wide = pl.reg.convert(b16, dtype=pl.FP32)
                carrier = pl.reg.interpret_cast(wide, dtype=pl.BF16)
                nz_offset = part * 128 * (lane_rows + 1) + local * 16
                _written = pl.reg.store(packed, nz_offset, carrier, block_stride=lane_rows + 1)
                square = pl.reg.mula(square, wide, wide, full)
                square = pl.yield_(square)
            sum_value = pl.reg.reduce_sum(square, full, reassoc=True)
            old = pl.reg.load(sums, local, lanes=1)
            total = pl.reg.add(old, sum_value, single)
            _sum = pl.reg.store(sums, local, total, single)


@pl.jit.incore(level=pl.Level.AIV)
def _hc_pre_projection_aiv(
    x: pl.Tensor, squares: pl.Out[pl.Tensor], row_blocks: pl.Scalar[pl.INDEX],
    lane_rows: pl.constexpr, slots: pl.constexpr,
):
    """Prefetch BF16 panels and stream padded NZ bytes into the shared L1 ring."""
    pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
    worker = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    lane = pl.tile.get_subblock_idx()
    rows = pl.tensor.dim(x, 0)
    for work in pl.range(worker, row_blocks * PROJECTION_SPLITS, workers):
        first = work % row_blocks * (2 * lane_rows)
        split = work // row_blocks
        k = split * (HC_DIM // PROJECTION_SPLITS)
        real_row = first + lane * lane_rows
        row = pl.min(real_row, rows - 1)
        active = pl.min(lane_rows, rows - row)
        row_square = pl.tile.full([1, lane_rows], dtype=pl.FP32, value=0.0)
        sums = pl.reshape(row_square, [lane_rows])
        flat_x = pl.tensor.view(x, [rows, HC_DIM])
        for preload in pl.unroll(slots):
            raw_pre: pl.Tile[[lane_rows, PROJECTION_K_TILE], pl.BF16, pl.MemRef("hc_projection_raw", slots=slots)[preload], pl.Mem.Vec] = pl.load(
                flat_x, [row, k + preload * PROJECTION_K_TILE], [lane_rows, PROJECTION_K_TILE],
                valid_shape=[active, PROJECTION_K_TILE], target_memory=pl.Mem.Vec,
            )
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, preload)
        # Fixed NZ buffers retain their RowPlusOne physical view after K-loop unrolling.
        packed0: pl.Tile[[lane_rows, 2 * PROJECTION_K_TILE], pl.BF16, pl.MemRef("hc_projection_nz", slots=2)[0], pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one)] = pl.tile.create(
            [lane_rows, 2 * PROJECTION_K_TILE], pl.BF16, target_memory=pl.Mem.Vec,
        )
        packed1: pl.Tile[[lane_rows, 2 * PROJECTION_K_TILE], pl.BF16, pl.MemRef("hc_projection_nz", slots=2)[1], pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one)] = pl.tile.create(
            [lane_rows, 2 * PROJECTION_K_TILE], pl.BF16, target_memory=pl.Mem.Vec,
        )
        for stage in pl.unroll(HC_DIM // PROJECTION_SPLITS // PROJECTION_K_TILE):
            if stage >= 2:
                pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, stage % 2 + 4)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, stage % slots)
            raw: pl.Tile[[lane_rows, PROJECTION_K_TILE], pl.BF16, pl.MemRef("hc_projection_raw", slots=slots)[stage % slots], pl.Mem.Vec] = pl.tile.create(
                [lane_rows, PROJECTION_K_TILE], pl.BF16, target_memory=pl.Mem.Vec,
            )
            valid = pl.set_validshape(raw, active, PROJECTION_K_TILE)
            padded = pl.tile.fillpad_inplace(valid, pad_value=pl.PadValue.zero)
            full_source = pl.set_validshape(padded, lane_rows, PROJECTION_K_TILE)
            flat = pl.reshape(full_source, [lane_rows * PROJECTION_K_TILE])
            if stage % 2 == 0:
                _hc_pre_projection_convert(flat, packed0, sums, lane_rows)
            else:
                _hc_pre_projection_convert(flat, packed1, sums, lane_rows)
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, stage % 2 + 4)
            if stage + slots < (HC_DIM // PROJECTION_SPLITS // PROJECTION_K_TILE):
                pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, stage % slots)
                pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, stage % slots)
                next_raw: pl.Tile[[lane_rows, PROJECTION_K_TILE], pl.BF16, pl.MemRef("hc_projection_raw", slots=slots)[stage % slots], pl.Mem.Vec] = pl.load(
                    flat_x, [row, k + (stage + slots) * PROJECTION_K_TILE], [lane_rows, PROJECTION_K_TILE],
                    valid_shape=[active, PROJECTION_K_TILE], target_memory=pl.Mem.Vec,
                )
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, stage % slots)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, stage % 2 + 4)
            pl.system.wait_intra_block(pl.cast(stage % slots, pl.INT32), pipe=pl.PipeType.MTE3)
            dest: pl.Tile[[2 * lane_rows, 2 * PROJECTION_K_TILE], pl.BF16, pl.MemRef("hc_projection_l1", slots=slots)[stage % slots], pl.Mem.Mat] = pl.tile.create(
                [2 * lane_rows, 2 * PROJECTION_K_TILE], pl.BF16, target_memory=pl.Mem.Mat,
            )
            if stage % 2 == 0:
                _sent0 = pl.tile.assemble(dest, packed0, [lane * lane_rows, 0])
            else:
                _sent1 = pl.tile.assemble(dest, packed1, [lane * lane_rows, 0])
            pl.system.set_intra_block(pl.cast(stage % slots + slots, pl.INT32), pipe=pl.PipeType.MTE3)
            if stage + 2 < (HC_DIM // PROJECTION_SPLITS // PROJECTION_K_TILE):
                pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, stage % 2 + 4)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 7)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 7)
        pl.store(row_square, [split, real_row], squares)
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 7)
        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 7)
        # Drain PIPE_MTE3 stores to GM before kernel exit and before reusing the raw ring.
        pl.system.barrier(pipe=pl.PipeType.ALL, core_type=pl.KernelType.AIV)
    return squares


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _hc_pre_projection(
    x: pl.Tensor, weight: pl.Tensor, partials: pl.Out[pl.Tensor], squares: pl.Out[pl.Tensor],
    row_blocks: pl.Scalar[pl.INDEX], row_tile: pl.constexpr, slots: pl.constexpr,
):
    partials = _hc_pre_projection_aic(weight, partials, row_blocks, row_tile, slots)
    squares = _hc_pre_projection_aiv(x, squares, row_blocks, row_tile // 2, slots)
    return partials, squares


@pl.jit.inline
def _normalize_pair(
    source: pl.Tile[[2, D], pl.BF16, pl.Mem.Vec], gamma: pl.Tile[[D], pl.BF16, pl.Mem.Vec],
    destination: pl.Tile[[2, D], pl.BF16, pl.Mem.Vec],
):
    """Reduce two rows, refine both inverse RMS values, then apply the shared gamma."""
    x = pl.reshape(source, [2 * D])
    x_bits = pl.reinterpret_view(x, pl.UINT32, shape=[D])
    out = pl.reshape(destination, [2 * D])
    rstd: pl.Tile[[64], pl.FP32, pl.MemRef("h_rstd"), pl.Mem.Vec] = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    with pl.reg_scope(auto_sync=False):
        for row in pl.hardware_loop(2):
            full = pl.reg.full_mask(lanes=64)
            upper_mask = pl.reg.broadcast(4294901760, lanes=64, dtype=pl.UINT32)
            zero = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
            for part, (sum0, sum1, sum2, sum3) in pl.hardware_loop(D // 256, init_values=(zero, zero, zero, zero)):
                offset = row * (D // 2) + part * 128
                lo = pl.reg.load(x_bits, offset, lanes=64)
                hi = pl.reg.load(x_bits, offset + 64, lanes=64)
                x0 = pl.reg.interpret_cast(pl.reg.shift_lefts(lo, 16, full), dtype=pl.FP32)
                x1 = pl.reg.interpret_cast(pl.reg.bitwise_and(lo, upper_mask, full), dtype=pl.FP32)
                x2 = pl.reg.interpret_cast(pl.reg.shift_lefts(hi, 16, full), dtype=pl.FP32)
                x3 = pl.reg.interpret_cast(pl.reg.bitwise_and(hi, upper_mask, full), dtype=pl.FP32)
                sum0 = pl.reg.mula(sum0, x0, x0, full)
                sum1 = pl.reg.mula(sum1, x1, x1, full)
                sum2 = pl.reg.mula(sum2, x2, x2, full)
                sum3 = pl.reg.mula(sum3, x3, x3, full)
                sum0, sum1, sum2, sum3 = pl.yield_(sum0, sum1, sum2, sum3)
            accum = pl.reg.add(pl.reg.add(pl.reg.add(sum0, sum1, full), sum2, full), sum3, full)
            reduced = pl.reg.reduce_sum(accum, full, reassoc=True)
            _ss = pl.reg.store(rstd, row, reduced)
        pl.reg.mem_bar("VST_VLD")
        full = pl.reg.full_mask(lanes=64)
        one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
        total = pl.reg.load(rstd, 0, lanes=64)
        # Compensated sum / 5120 + 1e-6, including the FP32 rounding residual of each constant.
        inv_d_hi = pl.reg.broadcast(0.00019531250291038305, lanes=64, dtype=pl.FP32)
        inv_d_lo = pl.reg.broadcast(-2.9103830348313486e-12, lanes=64, dtype=pl.FP32)
        product = pl.reg.muls(total, 0.00019531250291038305, full)
        variance = pl.reg.adds(product, 9.999999974752427e-07, full)
        virtual_eps = pl.reg.sub(variance, product, full)
        product_sum_error = pl.reg.sub(product, pl.reg.sub(variance, virtual_eps, full), full)
        eps_sum_error = pl.reg.adds(pl.reg.neg(virtual_eps, full), 9.999999974752427e-07, full)
        sum_error = pl.reg.add(product_sum_error, eps_sum_error, full)
        product_error = pl.reg.mula(pl.reg.neg(product, full), total, inv_d_hi, full)
        variance_error = pl.reg.add(product_error, sum_error, full)
        variance_error = pl.reg.mula(variance_error, total, inv_d_lo, full)
        variance_error = pl.reg.adds(variance_error, 2.5247572468697606e-15, full)
        # Select the nearest quotient using the three fused division residuals.
        denominator = pl.reg.sqrt(variance, full)
        z = pl.reg.div(one, denominator, full)
        sign = pl.reg.broadcast(2147483648, lanes=64, dtype=pl.UINT32)
        encoded = pl.reg.bitwise_or(pl.reg.interpret_cast(z, dtype=pl.UINT32), sign, full)
        is_zero = pl.reg.compares(z, 0.0, full, predicate="eq")
        is_nonfinite = pl.reg.compares(encoded, 4286578688, full, predicate="ge")
        special = pl.reg.mask_or(is_nonfinite, is_zero, full)
        opposite = pl.reg.muls(denominator, -1.0, full)
        signed = pl.reg.interpret_cast(z, dtype=pl.INT32)
        previous = pl.reg.interpret_cast(pl.reg.adds(signed, -1, full), dtype=pl.FP32)
        following = pl.reg.interpret_cast(pl.reg.adds(signed, 1, full), dtype=pl.FP32)
        error = pl.reg.abs(pl.reg.mula(one, z, opposite, full), full)
        previous_error = pl.reg.abs(pl.reg.mula(one, previous, opposite, full), full)
        following_error = pl.reg.abs(pl.reg.mula(one, following, opposite, full), full)
        lower = pl.reg.compare(error, previous_error, full, predicate="lt")
        selected_error = pl.reg.select(lower, error, previous_error)
        selected = pl.reg.select(lower, z, previous)
        upper = pl.reg.compare(following_error, selected_error, full, predicate="lt")
        rounded = pl.reg.select(upper, following, selected)
        estimate = pl.reg.select(special, z, rounded)
        squared = pl.reg.mul(estimate, estimate, full)
        square_error = pl.reg.mula(pl.reg.neg(squared, full), estimate, estimate, full)
        neg_v = pl.reg.neg(variance, full)
        neg_err = pl.reg.neg(variance_error, full)
        residual = pl.reg.mula(one, neg_v, squared, full)
        residual = pl.reg.mula(residual, neg_v, square_error, full)
        residual = pl.reg.mula(residual, neg_err, squared, full)
        residual = pl.reg.mula(residual, neg_err, square_error, full)
        refined = pl.reg.mula(estimate, pl.reg.muls(estimate, 0.5, full), residual, full)
        _write_rstd = pl.reg.store(rstd, 0, refined, full)
        pl.reg.mem_bar("VST_VLD")
        for column in pl.hardware_loop(D // 128):
            col = column * 128
            w0 = pl.reg.convert(pl.reg.load(gamma, col, lanes=64), dtype=pl.FP32)
            w1 = pl.reg.convert(pl.reg.load(gamma, col + 64, lanes=64), dtype=pl.FP32)
            off_row0 = col
            inv_row0 = pl.reg.broadcast(pl.reg.load(rstd, 0, lanes=1), lanes=64, dtype=pl.FP32)
            v0_row0 = pl.reg.convert(pl.reg.load(x, off_row0, lanes=64), dtype=pl.FP32)
            v1_row0 = pl.reg.convert(pl.reg.load(x, off_row0 + 64, lanes=64), dtype=pl.FP32)
            scaled0_row0 = pl.reg.mul(pl.reg.mul(v0_row0, inv_row0, full), w0, full)
            scaled1_row0 = pl.reg.mul(pl.reg.mul(v1_row0, inv_row0, full), w1, full)
            bf0_row0 = pl.reg.convert(scaled0_row0, dtype=pl.BF16, rounding="R", saturate=True)
            bf1_row0 = pl.reg.convert(scaled1_row0, dtype=pl.BF16, rounding="R", saturate=True)
            _bf0_row0 = pl.reg.store(out, off_row0, bf0_row0, full)
            _bf1_row0 = pl.reg.store(out, off_row0 + 64, bf1_row0, full)
            off_row1 = D + col
            inv_row1 = pl.reg.broadcast(pl.reg.load(rstd, 1, lanes=1), lanes=64, dtype=pl.FP32)
            v0_row1 = pl.reg.convert(pl.reg.load(x, off_row1, lanes=64), dtype=pl.FP32)
            v1_row1 = pl.reg.convert(pl.reg.load(x, off_row1 + 64, lanes=64), dtype=pl.FP32)
            scaled0_row1 = pl.reg.mul(pl.reg.mul(v0_row1, inv_row1, full), w0, full)
            scaled1_row1 = pl.reg.mul(pl.reg.mul(v1_row1, inv_row1, full), w1, full)
            bf0_row1 = pl.reg.convert(scaled0_row1, dtype=pl.BF16, rounding="R", saturate=True)
            bf1_row1 = pl.reg.convert(scaled1_row1, dtype=pl.BF16, rounding="R", saturate=True)
            _bf0_row1 = pl.reg.store(out, off_row1, bf0_row1, full)
            _bf1_row1 = pl.reg.store(out, off_row1 + 64, bf1_row1, full)
        pl.reg.mem_bar("VST_VLD")
    return pl.reshape(out, [2, D])


@pl.jit.inline
def _quantize_pair(
    normalized: pl.Tile[[2, D], pl.BF16, pl.Mem.Vec], packet: pl.Tile[[2, D], pl.INT8, pl.Mem.Vec],
    packed: pl.Tile[[16 * EMBEDDING_NORM_SCALE_TILE], pl.UINT8, pl.Mem.Vec], pair: pl.Scalar[pl.INDEX],
):
    """Store eight maxima per tile, compute 64 scales at once and convert the two rows to E4M3."""
    src = pl.reshape(normalized, [2 * D])
    words = pl.reinterpret_view(pl.reshape(packet, [2 * D]), pl.UINT32, shape=[2 * D // 4])
    peaks: pl.Tile[[2 * EMBEDDING_NORM_SCALE_TILE], pl.FP32, pl.MemRef("g_peaks"), pl.Mem.Vec] = pl.create_tile([2 * EMBEDDING_NORM_SCALE_TILE], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    inverses = pl.reinterpret_view(peaks, pl.UINT16, shape=[4 * EMBEDDING_NORM_SCALE_TILE])
    with pl.reg_scope(auto_sync=False):
        wide = pl.reg.full_mask(lanes=256)
        signless = pl.reg.broadcast(32767, lanes=256, dtype=pl.UINT16)
        for row in pl.hardware_loop(2):
            for part in pl.hardware_loop(D // 256):
                values = pl.reg.load(src, row * D + part * 256, lanes=256)
                bits = pl.reg.interpret_cast(values, dtype=pl.UINT16)
                absolute = pl.reg.bitwise_and(bits, signless, wide)
                maximum = pl.reg.reduce_max(absolute, wide, group_size=32)
                amax = pl.reg.convert(pl.reg.interpret_cast(maximum, dtype=pl.BF16), dtype=pl.FP32)
                _amax = pl.reg.store(peaks, row * EMBEDDING_NORM_SCALE_TILE + part * 8, amax)
        pl.reg.mem_bar("VST_VLD")
        full = pl.reg.full_mask(lanes=64)
        # Encode the upward-rounded power of two with an E8M0 exponent and its reciprocal.
        mask = pl.reg.broadcast(2139095040, lanes=64, dtype=pl.UINT32)
        inv_bias = pl.reg.broadcast(2130706432, lanes=64, dtype=pl.UINT32)
        for token in pl.hardware_loop(2):
            for batch in pl.hardware_loop(3):
                offset = token * EMBEDDING_NORM_SCALE_TILE + batch * 64
                peak = pl.reg.load(peaks, offset, lanes=64)
                clamped = pl.reg.maximums(peak, 0.0001, full)
                rounded = pl.reg.adds(pl.reg.interpret_cast(clamped, dtype=pl.UINT32), 4229955583, full)
                shared = pl.reg.bitwise_and(rounded, mask, full)
                inv = pl.reg.interpret_cast(pl.reg.sub(inv_bias, shared, full), dtype=pl.FP32)
                code = pl.reg.shift_rights(shared, 23, full)
                reciprocal = pl.reg.convert(inv, dtype=pl.BF16, rounding="R", saturate=True)
                byte_codes = pl.reg.convert(code, dtype=pl.UINT8, saturate=False)
                _inv = pl.reg.store(inverses, offset, pl.reg.interpret_cast(reciprocal, dtype=pl.UINT16))
                _codes = pl.reg.store(packed, pair * (2 * EMBEDDING_NORM_SCALE_TILE) + offset, byte_codes)
        pl.reg.mem_bar("VST_VLD")
        for local in pl.hardware_loop(2):
            for step in pl.hardware_loop(D // 256):
                base = local * D + step * 256
                raw = pl.reg.load(src, base, lanes=256)
                factors = pl.reg.load(inverses, local * EMBEDDING_NORM_SCALE_TILE + step * 8, lanes=8)
                weights = pl.reg.interpret_cast(pl.reg.group_broadcast(factors, lanes=256), dtype=pl.BF16)
                scaled = pl.reg.mul(raw, weights)
                dense = pl.reg.convert(scaled, dtype=pl.FP32)
                bytes_out = pl.reg.convert(dense, dtype=pl.FP8E4M3FN, rounding="R", saturate=True)
                data = pl.reg.interpret_cast(bytes_out, dtype=pl.UINT32)
                _payload = pl.reg.store(words, local * (D // 4) + step * 64, data)
    return packet


@pl.jit.incore(level=pl.Level.AIV)
def hc_embedding_norm_quant(
    x: pl.Tensor, weight: pl.Tensor,
    norm: pl.Out[pl.Tensor], payload: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor],
):
    """Read the first D columns of each flattened HC row. Each block covers 16 whole rows."""
    rows = pl.tensor.dim(x, 0)
    blocks = rows // 16
    workers = pl.tile.get_block_num()
    worker = pl.tile.get_block_idx()
    for bank in pl.unroll(4):
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, bank)
    for bank in pl.unroll(4):
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, bank)
    pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 4)
    indices: pl.Tile[[128], pl.UINT16, pl.MemRef("i_indices"), pl.Mem.Vec] = pl.create_tile([128], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
    with pl.reg_scope(auto_sync=False):
        lane = pl.reg.index_gen(0, lanes=128, dtype=pl.UINT16)
        mask = pl.reg.full_mask(lanes=128)
        select = pl.reg.broadcast(15, lanes=128, dtype=pl.UINT16)
        token = pl.reg.bitwise_and(lane, select, mask)
        field = pl.reg.shift_rights(lane, 4, mask)
        index = pl.reg.add(pl.reg.muls(token, EMBEDDING_NORM_SCALE_TILE // 2, mask), field, mask)
        _index = pl.reg.store(indices, 0, index, mask)
        pl.reg.mem_bar("VST_VLD")
    gamma: pl.Tile[[D], pl.BF16, pl.MemRef("d_gamma"), pl.Mem.Vec] = pl.load(weight, [0], [D], target_memory=pl.Mem.Vec)
    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 4)
    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 4)
    for block in pl.range(worker, blocks, workers):
        first = block * 16
        packed: pl.Tile[[16 * EMBEDDING_NORM_SCALE_TILE], pl.UINT8, pl.MemRef("e_scale_codes"), pl.Mem.Vec] = pl.tile.create(
            [16 * EMBEDDING_NORM_SCALE_TILE], pl.UINT8, target_memory=pl.Mem.Vec,
        )
        for group in pl.range(2):
            for bank in pl.unroll(4):
                pair = group * 4 + bank
                row = first + pair * 2
                pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, bank)
                raw: pl.Tile[[2, D], pl.BF16, pl.MemRef("a_input", slots=4)[bank], pl.Mem.Vec] = pl.load(
                    x, [row, 0], [2, D], target_memory=pl.Mem.Vec,
                )
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, bank)
                pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, bank)
                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, bank)
                bf: pl.Tile[[2, D], pl.BF16, pl.MemRef("b_normalized", slots=4)[bank], pl.Mem.Vec] = pl.tile.create(
                    [2, D], pl.BF16, target_memory=pl.Mem.Vec,
                )
                packet: pl.Tile[[2, D], pl.INT8, pl.MemRef("c_payload", slots=4)[bank], pl.Mem.Vec] = pl.tile.create(
                    [2, D], pl.INT8, target_memory=pl.Mem.Vec,
                )
                bf = _normalize_pair(raw, gamma, bf)
                pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, bank)
                packet = _quantize_pair(bf, packet, packed, pair)
                pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, bank)
                pl.system.barrier(pipe=pl.PipeType.MTE3, core_type=pl.KernelType.AIV)
                pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, bank)
                fp8 = pl.reinterpret_view(packet, pl.FP8E4M3FN)
                pl.store(fp8, [row, 0], payload, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
                pl.system.barrier(pipe=pl.PipeType.MTE3, core_type=pl.KernelType.AIV)
                pl.store(bf, [row, 0], norm, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
                pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, bank)
        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 4)
        # Transpose packed scale pairs into the column-major layout consumed by QA/KV.
        src = pl.reinterpret_view(packed, pl.UINT16, shape=[16 * EMBEDDING_NORM_SCALE_TILE // 2])
        dst: pl.Tile[[1536], pl.UINT16, pl.MemRef("f_scale_words"), pl.Mem.Vec] = pl.tile.create(
            [1536], pl.UINT16, target_memory=pl.Mem.Vec,
        )
        with pl.reg_scope(auto_sync=False):
            gather_index = pl.reg.load(indices, 0, lanes=128)
            all_lanes = pl.reg.full_mask(lanes=128)
            for step in pl.hardware_loop(10):
                values = pl.reg.gather(src, gather_index, all_lanes, base_offset=step * 8)
                _packed = pl.reg.store(dst, step * 128, values, all_lanes)
        scales_out = pl.reinterpret_view(pl.slice(pl.reshape(dst, [EMBEDDING_NORM_SCALE_TILE // 2, 16]), [D // 64, 16], [0, 0]), pl.INT16)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 4)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 4)
        pl.store(scales_out, [0, first], scales, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 4)
    for bank in pl.unroll(4):
        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, bank)
    for bank in pl.unroll(4):
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, bank)
    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 4)
    return norm, payload, scales


@pl.jit.inline
def _extract_activation(slot: pl.Scalar[pl.INDEX], inner: pl.Scalar[pl.INDEX]):
    l0_slot = inner % 2
    l1: pl.Tile[[CHUNKED_PROJECTION_M_TILE, PROJECTION_K_TILE], pl.FP32, pl.MemRef("activation_l1", slots=CHUNKED_PROJECTION_L1_SLOTS)[slot], pl.Mem.Mat] = pl.tile.create(
        [CHUNKED_PROJECTION_M_TILE, PROJECTION_K_TILE], pl.FP32, target_memory=pl.Mem.Mat,
    )
    left: pl.Tile[[CHUNKED_PROJECTION_M_TILE, 64], pl.FP32, pl.MemRef("activation_l0", slots=2)[l0_slot], pl.Mem.Left] = pl.tile.extract(
        l1, 0, inner * 64, [CHUNKED_PROJECTION_M_TILE, 64], target_memory=pl.Mem.Left,
    )
    return pl.set_validshape(left, CHUNKED_PROJECTION_M_TILE, 64)


@pl.jit.inline
def _accumulator(tile_idx: pl.Scalar[pl.INDEX]):
    acc: pl.Tile[[CHUNKED_PROJECTION_M_TILE, 32], pl.FP32, pl.MemRef("token_acc", slots=CHUNKED_PROJECTION_TILES_PER_CORE)[tile_idx], pl.Mem.Acc] = pl.tile.create(
        [CHUNKED_PROJECTION_M_TILE, 32], pl.FP32, target_memory=pl.Mem.Acc,
    )
    return pl.set_validshape(acc, CHUNKED_PROJECTION_M_TILE, MIX_HC)


@pl.jit.inline
def _final_tile(
    tile_idx: pl.Scalar[pl.INDEX], start_slot: pl.Scalar[pl.INDEX],
    right0: pl.Tile[[64, 32], pl.FP32, pl.Mem.Right], right1: pl.Tile[[64, 32], pl.FP32, pl.Mem.Right],
    right2: pl.Tile[[64, 32], pl.FP32, pl.Mem.Right], right3: pl.Tile[[64, 32], pl.FP32, pl.Mem.Right],
):
    """Issue the last four MADs for one tile and pass its Final value to FIX."""
    slot = (start_slot + tile_idx) % CHUNKED_PROJECTION_L1_SLOTS
    acc = _accumulator(tile_idx)
    pl.system.wait_intra_block(pl.cast(slot + CHUNKED_PROJECTION_L1_SLOTS + 16, pl.INT32), pipe=pl.PipeType.MTE1)
    pl.system.wait_intra_block(pl.cast(slot + CHUNKED_PROJECTION_L1_SLOTS, pl.INT32), pipe=pl.PipeType.MTE1)
    l0_slot = 0
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, l0_slot)
    left = _extract_activation(slot, 0)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, l0_slot)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, l0_slot)
    rhs = pl.set_validshape(right0, 64, MIX_HC)
    _updated = pl.tile.matmul_acc(acc, left, rhs, tf32_mode="round_even", acc_phase=pl.AccPhase.Partial)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, l0_slot)
    l0_slot = 1
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, l0_slot)
    left = _extract_activation(slot, 1)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, l0_slot)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, l0_slot)
    rhs = pl.set_validshape(right1, 64, MIX_HC)
    _updated = pl.tile.matmul_acc(acc, left, rhs, tf32_mode="round_even", acc_phase=pl.AccPhase.Partial)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, l0_slot)
    l0_slot = 0
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, l0_slot)
    left = _extract_activation(slot, 2)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, l0_slot)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, l0_slot)
    rhs = pl.set_validshape(right2, 64, MIX_HC)
    _updated = pl.tile.matmul_acc(acc, left, rhs, tf32_mode="round_even", acc_phase=pl.AccPhase.Partial)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, l0_slot)
    l0_slot = 1
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, l0_slot)
    left = _extract_activation(slot, 3)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, l0_slot)
    pl.system.set_intra_block(pl.cast(slot, pl.INT32), pipe=pl.PipeType.MTE1)
    pl.system.set_intra_block(pl.cast(slot + 16, pl.INT32), pipe=pl.PipeType.MTE1)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, l0_slot)
    rhs = pl.set_validshape(right3, 64, MIX_HC)
    finished = pl.tile.matmul_acc(acc, left, rhs, tf32_mode="round_even", acc_phase=pl.AccPhase.Final)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, l0_slot)
    return finished


@pl.jit.incore(level=pl.Level.AIC)
def _project_cube(weight: pl.Tensor, partials: pl.Out[pl.Tensor], rows: pl.Scalar[pl.INDEX]):
    worker = pl.tile.get_block_idx()
    split = worker // 2
    parity = worker % 2
    flat = pl.tensor.view(partials, [PROJECTION_SPLITS * rows, MIX_HC])
    # Prime the three L1 activation slots on both AIV lanes.
    pl.system.set_intra_block(pl.cast(0, pl.INT32), pipe=pl.PipeType.MTE1)
    pl.system.set_intra_block(pl.cast(1, pl.INT32), pipe=pl.PipeType.MTE1)
    pl.system.set_intra_block(pl.cast(2, pl.INT32), pipe=pl.PipeType.MTE1)
    pl.system.set_intra_block(pl.cast(16, pl.INT32), pipe=pl.PipeType.MTE1)
    pl.system.set_intra_block(pl.cast(17, pl.INT32), pipe=pl.PipeType.MTE1)
    pl.system.set_intra_block(pl.cast(18, pl.INT32), pipe=pl.PipeType.MTE1)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 2)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 3)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1)
    for chunk in pl.range((rows + CHUNKED_PROJECTION_ROWS - 1) // CHUNKED_PROJECTION_ROWS):
        chunk_row = chunk * CHUNKED_PROJECTION_ROWS
        live_tiles = pl.min(CHUNKED_PROJECTION_TILES_PER_CORE, (rows - chunk_row) // (CHUNKED_PROJECTION_M_TILE * 2))
        for stage in pl.range(CHUNKED_PROJECTION_STAGES):
            w_slot = (chunk * CHUNKED_PROJECTION_STAGES + stage) % 2
            w_event = w_slot + 2
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, w_slot)
            weight_panel: pl.Tile[[32, PROJECTION_K_TILE], pl.FP32, pl.MemRef("weight_l1", slots=2)[w_slot], pl.Mem.Mat] = pl.load(
                weight, [0, (split * CHUNKED_PROJECTION_STAGES + stage) * PROJECTION_K_TILE], [32, PROJECTION_K_TILE],
                valid_shape=[MIX_HC, PROJECTION_K_TILE], target_memory=pl.Mem.Mat,
            )
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, w_slot)
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, w_event)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, w_slot)
            transposed = pl.tile.transpose_view(weight_panel)
            for inner in pl.range(PROJECTION_K_TILE // 64):
                _right_panel: pl.Tile[[64, 32], pl.FP32, pl.MemRef("weight_l0", slots=8)[w_slot * 4 + inner], pl.Mem.Right] = pl.tile.extract(
                    transposed, inner * 64, 0, [64, 32], target_memory=pl.Mem.Right,
                )
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, w_event)
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, w_slot)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, w_event)

            if stage < CHUNKED_PROJECTION_STAGES - 1:
                for tile_idx in pl.range(live_tiles):
                    slot = (chunk * CHUNKED_PROJECTION_STAGES * CHUNKED_PROJECTION_TILES_PER_CORE + stage * live_tiles + tile_idx) % CHUNKED_PROJECTION_L1_SLOTS
                    pl.system.wait_intra_block(pl.cast(slot + CHUNKED_PROJECTION_L1_SLOTS + 16, pl.INT32), pipe=pl.PipeType.MTE1)
                    pl.system.wait_intra_block(pl.cast(slot + CHUNKED_PROJECTION_L1_SLOTS, pl.INT32), pipe=pl.PipeType.MTE1)
                    acc = _accumulator(tile_idx)
                    for inner in pl.range(4):
                        l0_slot = inner % 2
                        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, l0_slot)
                        left = _extract_activation(slot, inner)
                        right: pl.Tile[[64, 32], pl.FP32, pl.MemRef("weight_l0", slots=8)[w_slot * 4 + inner], pl.Mem.Right] = pl.tile.create(
                            [64, 32], pl.FP32, target_memory=pl.Mem.Right,
                        )
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, l0_slot)
                        if inner == 3:
                            pl.system.set_intra_block(pl.cast(slot, pl.INT32), pipe=pl.PipeType.MTE1)
                            pl.system.set_intra_block(pl.cast(slot + 16, pl.INT32), pipe=pl.PipeType.MTE1)
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, l0_slot)
                        rhs = pl.set_validshape(right, 64, MIX_HC)
                        init = stage == 0 and inner == 0
                        _updated = pl.tile.matmul_acc(acc, left, rhs, init_cond=init, tf32_mode="round_even", acc_phase=pl.AccPhase.Partial)
                        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, l0_slot)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, w_event)
            else:
                right0: pl.Tile[[64, 32], pl.FP32, pl.MemRef("weight_l0", slots=8)[w_slot * 4 + 0], pl.Mem.Right] = pl.tile.create(
                    [64, 32], pl.FP32, target_memory=pl.Mem.Right,
                )
                right1: pl.Tile[[64, 32], pl.FP32, pl.MemRef("weight_l0", slots=8)[w_slot * 4 + 1], pl.Mem.Right] = pl.tile.create(
                    [64, 32], pl.FP32, target_memory=pl.Mem.Right,
                )
                right2: pl.Tile[[64, 32], pl.FP32, pl.MemRef("weight_l0", slots=8)[w_slot * 4 + 2], pl.Mem.Right] = pl.tile.create(
                    [64, 32], pl.FP32, target_memory=pl.Mem.Right,
                )
                right3: pl.Tile[[64, 32], pl.FP32, pl.MemRef("weight_l0", slots=8)[w_slot * 4 + 3], pl.Mem.Right] = pl.tile.create(
                    [64, 32], pl.FP32, target_memory=pl.Mem.Right,
                )
                start_slot = chunk * CHUNKED_PROJECTION_STAGES * CHUNKED_PROJECTION_TILES_PER_CORE + stage * live_tiles
                first = split * rows + chunk_row + parity * CHUNKED_PROJECTION_M_TILE
                # Keep the Final producers and their FIX consumers in one straight-line region.
                if live_tiles == 8:
                    finished0 = _final_tile(0, start_slot, right0, right1, right2, right3)
                    finished1 = _final_tile(1, start_slot, right0, right1, right2, right3)
                    finished2 = _final_tile(2, start_slot, right0, right1, right2, right3)
                    finished3 = _final_tile(3, start_slot, right0, right1, right2, right3)
                    finished4 = _final_tile(4, start_slot, right0, right1, right2, right3)
                    finished5 = _final_tile(5, start_slot, right0, right1, right2, right3)
                    finished6 = _final_tile(6, start_slot, right0, right1, right2, right3)
                    finished7 = _final_tile(7, start_slot, right0, right1, right2, right3)
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, w_event)
                    pl.store(finished0, [first, 0], flat, st_phase=pl.STPhase.Final)
                    pl.store(finished1, [first + 2 * CHUNKED_PROJECTION_M_TILE, 0], flat, st_phase=pl.STPhase.Final)
                    pl.store(finished2, [first + 4 * CHUNKED_PROJECTION_M_TILE, 0], flat, st_phase=pl.STPhase.Final)
                    pl.store(finished3, [first + 6 * CHUNKED_PROJECTION_M_TILE, 0], flat, st_phase=pl.STPhase.Final)
                    pl.store(finished4, [first + 8 * CHUNKED_PROJECTION_M_TILE, 0], flat, st_phase=pl.STPhase.Final)
                    pl.store(finished5, [first + 10 * CHUNKED_PROJECTION_M_TILE, 0], flat, st_phase=pl.STPhase.Final)
                    pl.store(finished6, [first + 12 * CHUNKED_PROJECTION_M_TILE, 0], flat, st_phase=pl.STPhase.Final)
                    pl.store(finished7, [first + 14 * CHUNKED_PROJECTION_M_TILE, 0], flat, st_phase=pl.STPhase.Final)
                else:
                    finished0 = _final_tile(0, start_slot, right0, right1, right2, right3)
                    finished1 = _final_tile(1, start_slot, right0, right1, right2, right3)
                    finished2 = _final_tile(2, start_slot, right0, right1, right2, right3)
                    finished3 = _final_tile(3, start_slot, right0, right1, right2, right3)
                    finished4 = _final_tile(4, start_slot, right0, right1, right2, right3)
                    finished5 = _final_tile(5, start_slot, right0, right1, right2, right3)
                    finished6 = _final_tile(6, start_slot, right0, right1, right2, right3)
                    finished7 = _final_tile(7, start_slot, right0, right1, right2, right3)
                    finished8 = _final_tile(8, start_slot, right0, right1, right2, right3)
                    finished9 = _final_tile(9, start_slot, right0, right1, right2, right3)
                    finished10 = _final_tile(10, start_slot, right0, right1, right2, right3)
                    finished11 = _final_tile(11, start_slot, right0, right1, right2, right3)
                    finished12 = _final_tile(12, start_slot, right0, right1, right2, right3)
                    finished13 = _final_tile(13, start_slot, right0, right1, right2, right3)
                    finished14 = _final_tile(14, start_slot, right0, right1, right2, right3)
                    finished15 = _final_tile(15, start_slot, right0, right1, right2, right3)
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, w_event)
                    pl.store(finished0, [first, 0], flat, st_phase=pl.STPhase.Final)
                    pl.store(finished1, [first + 2 * CHUNKED_PROJECTION_M_TILE, 0], flat, st_phase=pl.STPhase.Final)
                    pl.store(finished2, [first + 4 * CHUNKED_PROJECTION_M_TILE, 0], flat, st_phase=pl.STPhase.Final)
                    pl.store(finished3, [first + 6 * CHUNKED_PROJECTION_M_TILE, 0], flat, st_phase=pl.STPhase.Final)
                    pl.store(finished4, [first + 8 * CHUNKED_PROJECTION_M_TILE, 0], flat, st_phase=pl.STPhase.Final)
                    pl.store(finished5, [first + 10 * CHUNKED_PROJECTION_M_TILE, 0], flat, st_phase=pl.STPhase.Final)
                    pl.store(finished6, [first + 12 * CHUNKED_PROJECTION_M_TILE, 0], flat, st_phase=pl.STPhase.Final)
                    pl.store(finished7, [first + 14 * CHUNKED_PROJECTION_M_TILE, 0], flat, st_phase=pl.STPhase.Final)
                    pl.store(finished8, [first + 16 * CHUNKED_PROJECTION_M_TILE, 0], flat, st_phase=pl.STPhase.Final)
                    pl.store(finished9, [first + 18 * CHUNKED_PROJECTION_M_TILE, 0], flat, st_phase=pl.STPhase.Final)
                    pl.store(finished10, [first + 20 * CHUNKED_PROJECTION_M_TILE, 0], flat, st_phase=pl.STPhase.Final)
                    pl.store(finished11, [first + 22 * CHUNKED_PROJECTION_M_TILE, 0], flat, st_phase=pl.STPhase.Final)
                    pl.store(finished12, [first + 24 * CHUNKED_PROJECTION_M_TILE, 0], flat, st_phase=pl.STPhase.Final)
                    pl.store(finished13, [first + 26 * CHUNKED_PROJECTION_M_TILE, 0], flat, st_phase=pl.STPhase.Final)
                    pl.store(finished14, [first + 28 * CHUNKED_PROJECTION_M_TILE, 0], flat, st_phase=pl.STPhase.Final)
                    pl.store(finished15, [first + 30 * CHUNKED_PROJECTION_M_TILE, 0], flat, st_phase=pl.STPhase.Final)
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 2)
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 3)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1)
    pl.system.barrier(pipe=pl.PipeType.ALL, core_type=pl.KernelType.AIC)
    return partials


@pl.jit.inline
def _convert_panel_first(
    raw: pl.Tile[[CHUNKED_PROJECTION_LANE_ROWS * PROJECTION_K_TILE], pl.BF16, pl.Mem.Vec],
    packed: pl.Tile[[(CHUNKED_PROJECTION_LANE_ROWS + 1) * PROJECTION_K_TILE], pl.FP32, pl.Mem.Vec],
    sums: pl.Tile[[CHUNKED_PROJECTION_TILES_PER_CORE * CHUNKED_PROJECTION_LANE_ROWS], pl.FP32, pl.Mem.Vec],
    token_tile: pl.Scalar[pl.INDEX],
):
    with pl.reg_scope(auto_sync=False):
        mask = pl.reg.full_mask(lanes=64)
        zero = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        zero_bf16 = pl.reg.broadcast(0.0, lanes=128, dtype=pl.BF16)
        row_indices = pl.reg.index_gen(0.0, lanes=64, dtype=pl.FP32)
        one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
        for row, (row_squares, current_row) in pl.hardware_loop(CHUNKED_PROJECTION_LANE_ROWS, init_values=(zero, zero)):
            for panel, (squared,) in pl.hardware_loop(2, init_values=(zero,)):
                offset = row * PROJECTION_K_TILE + panel * 128
                values = pl.reg.load(raw, offset, lanes=128)
                low, high = pl.reg.intlv(zero_bf16, values)
                x0 = pl.reg.interpret_cast(low, dtype=pl.FP32)
                x1 = pl.reg.interpret_cast(high, dtype=pl.FP32)
                squared = pl.reg.add(squared, pl.reg.mul(x0, x0, mask), mask)
                squared = pl.reg.add(squared, pl.reg.mul(x1, x1, mask), mask)
                dest = panel * 128 * (CHUNKED_PROJECTION_LANE_ROWS + 1) + row * 8
                _low = pl.reg.store(packed, dest, x0, block_stride=CHUNKED_PROJECTION_LANE_ROWS + 1)
                _high = pl.reg.store(packed, dest + 64 * (CHUNKED_PROJECTION_LANE_ROWS + 1), x1, block_stride=CHUNKED_PROJECTION_LANE_ROWS + 1)
                squared = pl.yield_(squared)
            row_sum = pl.reg.reduce_sum(squared, mask, reassoc=True)
            broadcast = pl.reg.broadcast(row_sum, lanes=64, dtype=pl.FP32)
            active = pl.reg.compare(row_indices, current_row, mask, predicate="eq")
            updated = pl.reg.select(active, broadcast, row_squares)
            next_row = pl.reg.add(current_row, one, mask)
            row_squares, current_row = pl.yield_(updated, next_row)
        bounded_tile = pl.min(CHUNKED_PROJECTION_TILES_PER_CORE - 1, pl.max(0, token_tile))
        square_offset = bounded_tile * CHUNKED_PROJECTION_LANE_ROWS
        _sums = pl.reg.store(sums, square_offset, row_squares, mask)
    return packed


@pl.jit.inline
def _convert_panel(
    raw: pl.Tile[[CHUNKED_PROJECTION_LANE_ROWS * PROJECTION_K_TILE], pl.BF16, pl.Mem.Vec],
    packed: pl.Tile[[(CHUNKED_PROJECTION_LANE_ROWS + 1) * PROJECTION_K_TILE], pl.FP32, pl.Mem.Vec],
    sums: pl.Tile[[CHUNKED_PROJECTION_TILES_PER_CORE * CHUNKED_PROJECTION_LANE_ROWS], pl.FP32, pl.Mem.Vec],
    token_tile: pl.Scalar[pl.INDEX],
):
    with pl.reg_scope(auto_sync=False):
        pl.reg.mem_bar("VST_VLD")
        mask = pl.reg.full_mask(lanes=64)
        zero = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        zero_bf16 = pl.reg.broadcast(0.0, lanes=128, dtype=pl.BF16)
        row_indices = pl.reg.index_gen(0.0, lanes=64, dtype=pl.FP32)
        one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
        for row, (row_squares, current_row) in pl.hardware_loop(CHUNKED_PROJECTION_LANE_ROWS, init_values=(zero, zero)):
            for panel, (squared,) in pl.hardware_loop(2, init_values=(zero,)):
                offset = row * PROJECTION_K_TILE + panel * 128
                values = pl.reg.load(raw, offset, lanes=128)
                low, high = pl.reg.intlv(zero_bf16, values)
                x0 = pl.reg.interpret_cast(low, dtype=pl.FP32)
                x1 = pl.reg.interpret_cast(high, dtype=pl.FP32)
                squared = pl.reg.add(squared, pl.reg.mul(x0, x0, mask), mask)
                squared = pl.reg.add(squared, pl.reg.mul(x1, x1, mask), mask)
                dest = panel * 128 * (CHUNKED_PROJECTION_LANE_ROWS + 1) + row * 8
                _low = pl.reg.store(packed, dest, x0, block_stride=CHUNKED_PROJECTION_LANE_ROWS + 1)
                _high = pl.reg.store(packed, dest + 64 * (CHUNKED_PROJECTION_LANE_ROWS + 1), x1, block_stride=CHUNKED_PROJECTION_LANE_ROWS + 1)
                squared = pl.yield_(squared)
            row_sum = pl.reg.reduce_sum(squared, mask, reassoc=True)
            broadcast = pl.reg.broadcast(row_sum, lanes=64, dtype=pl.FP32)
            active = pl.reg.compare(row_indices, current_row, mask, predicate="eq")
            updated = pl.reg.select(active, broadcast, row_squares)
            next_row = pl.reg.add(current_row, one, mask)
            row_squares, current_row = pl.yield_(updated, next_row)
        bounded_tile = pl.min(CHUNKED_PROJECTION_TILES_PER_CORE - 1, pl.max(0, token_tile))
        square_offset = bounded_tile * CHUNKED_PROJECTION_LANE_ROWS
        previous = pl.reg.load(sums, square_offset, lanes=64)
        combined = pl.reg.add(row_squares, previous, mask)
        _sums = pl.reg.store(sums, square_offset, combined, mask)
    return packed


@pl.jit.incore(level=pl.Level.AIV)
def _project_vector(x: pl.Tensor, squares: pl.Out[pl.Tensor], rows: pl.Scalar[pl.INDEX]):
    pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
    worker = pl.tile.get_block_idx()
    split = worker // 2
    parity = worker % 2
    lane = pl.tile.get_subblock_idx()
    # Three raw slots feed two NZ slots. Event 2 on MTE3 to V protects the square sums.
    pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 0)
    pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 1)
    pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 2)
    pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
    pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 1)
    pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 2)
    for chunk in pl.range((rows + CHUNKED_PROJECTION_ROWS - 1) // CHUNKED_PROJECTION_ROWS):
        chunk_row = chunk * CHUNKED_PROJECTION_ROWS
        live_tiles = pl.min(CHUNKED_PROJECTION_TILES_PER_CORE, (rows - chunk_row) // (2 * CHUNKED_PROJECTION_M_TILE))
        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 2)
        sum_tiles: pl.Tile[[CHUNKED_PROJECTION_TILES_PER_CORE, CHUNKED_PROJECTION_LANE_ROWS], pl.FP32, pl.MemRef("sum_tiles"), pl.Mem.Vec] = pl.tile.create(
            [CHUNKED_PROJECTION_TILES_PER_CORE, CHUNKED_PROJECTION_LANE_ROWS], pl.FP32, target_memory=pl.Mem.Vec,
        )
        sums = pl.reshape(sum_tiles, [CHUNKED_PROJECTION_TILES_PER_CORE * CHUNKED_PROJECTION_LANE_ROWS])
        for stage in pl.range(CHUNKED_PROJECTION_STAGES):
            column = (split * CHUNKED_PROJECTION_STAGES + stage) * PROJECTION_K_TILE
            for tile_idx in pl.range(live_tiles):
                sequence = chunk * CHUNKED_PROJECTION_STAGES * CHUNKED_PROJECTION_TILES_PER_CORE + stage * live_tiles + tile_idx
                raw_slot = sequence % 3
                nz_slot = sequence % 2
                row = chunk_row + (2 * tile_idx + parity) * CHUNKED_PROJECTION_M_TILE + lane * CHUNKED_PROJECTION_LANE_ROWS
                pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, raw_slot)
                _incoming: pl.Tile[[CHUNKED_PROJECTION_LANE_ROWS, PROJECTION_K_TILE], pl.BF16, pl.MemRef("raw", slots=3)[raw_slot], pl.Mem.Vec] = pl.load(
                    x, [row, column], [CHUNKED_PROJECTION_LANE_ROWS, PROJECTION_K_TILE], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP,
                )
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, raw_slot)
                pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, nz_slot)
                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, raw_slot)
                # Six static VF capture pairs cover the repeating 3-input, 2-output ring.
                for phase in pl.unroll(6):
                    if sequence % 6 == phase:
                        raw: pl.Tile[[CHUNKED_PROJECTION_LANE_ROWS, PROJECTION_K_TILE], pl.BF16, pl.MemRef("raw", slots=3)[phase % 3], pl.Mem.Vec] = pl.tile.create(
                            [CHUNKED_PROJECTION_LANE_ROWS, PROJECTION_K_TILE], pl.BF16, target_memory=pl.Mem.Vec,
                        )
                        packed: pl.Tile[[(CHUNKED_PROJECTION_LANE_ROWS + 1) * PROJECTION_K_TILE], pl.FP32, pl.MemRef("nz", slots=2)[phase % 2], pl.Mem.Vec] = pl.tile.create(
                            [(CHUNKED_PROJECTION_LANE_ROWS + 1) * PROJECTION_K_TILE], pl.FP32, target_memory=pl.Mem.Vec,
                        )
                        flat = pl.reshape(raw, [CHUNKED_PROJECTION_LANE_ROWS * PROJECTION_K_TILE])
                        if stage == 0:
                            _initial = _convert_panel_first(flat, packed, sums, tile_idx)
                        else:
                            _updated = _convert_panel(flat, packed, sums, tile_idx)
                pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, nz_slot)
                pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, raw_slot)
                pl.system.wait_intra_block(pl.cast(raw_slot, pl.INT32), pipe=pl.PipeType.MTE3)
                pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, nz_slot)
                l1: pl.Tile[[CHUNKED_PROJECTION_M_TILE, 2 * PROJECTION_K_TILE], pl.BF16, pl.MemRef("activation_l1", slots=CHUNKED_PROJECTION_L1_SLOTS)[raw_slot], pl.Mem.Mat] = pl.tile.create(
                    [CHUNKED_PROJECTION_M_TILE, 2 * PROJECTION_K_TILE], pl.BF16, target_memory=pl.Mem.Mat,
                )
                # Transfer the FP32 NZ bytes through RowPlusOne BF16 views of the same slots.
                packed0: pl.Tile[[CHUNKED_PROJECTION_LANE_ROWS, 2 * PROJECTION_K_TILE], pl.BF16, pl.MemRef("nz", slots=2)[0], pl.Mem.Vec, pl.TileView(
                    blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512,
                    compact=pl.CompactMode.row_plus_one,
                )] = pl.tile.create([CHUNKED_PROJECTION_LANE_ROWS, 2 * PROJECTION_K_TILE], pl.BF16, target_memory=pl.Mem.Vec)
                packed1: pl.Tile[[CHUNKED_PROJECTION_LANE_ROWS, 2 * PROJECTION_K_TILE], pl.BF16, pl.MemRef("nz", slots=2)[1], pl.Mem.Vec, pl.TileView(
                    blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512,
                    compact=pl.CompactMode.row_plus_one,
                )] = pl.tile.create([CHUNKED_PROJECTION_LANE_ROWS, 2 * PROJECTION_K_TILE], pl.BF16, target_memory=pl.Mem.Vec)
                if nz_slot == 0:
                    _sent0 = pl.tile.assemble(l1, packed0, [lane * CHUNKED_PROJECTION_LANE_ROWS, 0])
                else:
                    _sent1 = pl.tile.assemble(l1, packed1, [lane * CHUNKED_PROJECTION_LANE_ROWS, 0])
                pl.system.set_intra_block(pl.cast(raw_slot + CHUNKED_PROJECTION_L1_SLOTS, pl.INT32), pipe=pl.PipeType.MTE3)
                pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, nz_slot)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 2)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 2)
        for tile_idx in pl.range(live_tiles):
            row = chunk_row + (2 * tile_idx + parity) * CHUNKED_PROJECTION_M_TILE + lane * CHUNKED_PROJECTION_LANE_ROWS
            row_sums = pl.slice(sum_tiles, [1, CHUNKED_PROJECTION_LANE_ROWS], [tile_idx, 0])
            pl.store(row_sums, [split, row], squares)
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 2)
    for slot in pl.unroll(CHUNKED_PROJECTION_L1_SLOTS):
        pl.system.wait_intra_block(pl.cast(slot, pl.INT32), pipe=pl.PipeType.MTE3)
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 0)
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 1)
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 2)
    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 1)
    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 2)
    return squares


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def hc_pre_projection_chunk(
    x: pl.Tensor, weight: pl.Tensor, partials: pl.Out[pl.Tensor], squares: pl.Out[pl.Tensor],
    rows: pl.Scalar[pl.INDEX],
):
    """Project a positive multiple of 2048 HC rows on 32 AICs and 64 AIVs."""
    partials = _project_cube(weight, partials, rows)
    squares = _project_vector(x, squares, rows)
    return partials, squares


@pl.jit.inline(auto_scope=False)
def _hc_pre_weighted_norm(
    x: pl.Tensor, incoming: pl.Tensor, weight: pl.Tensor, norm: pl.Out[pl.Tensor],
    payload: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor],
):
    rows = pl.tensor.dim(x, 0)
    norm_row_tile = 4
    if rows <= 64:
        norm_row_tile = 2
    norm_blocks = (rows + norm_row_tile - 1) // norm_row_tile
    norm_workers = pl.min(norm_blocks, pl.system.available_aiv_count())
    with pl.spmd(norm_workers, name_hint="hc_pre_apply_norm_quant"):
        norm, payload, scales = _hc_pre_apply_norm_quant(x, incoming, weight, norm, payload, scales, norm_row_tile)


@pl.jit.inline(auto_scope=False)
def _hc_pre_reduce(
    partials: pl.Tensor, squares: pl.Tensor, scale: pl.Tensor, base: pl.Tensor,
    pre: pl.Out[pl.Tensor], post: pl.Out[pl.Tensor], mix: pl.Out[pl.Tensor],
):
    # Limit output stores to the live rows, independently of the split-K scratch pitch.
    rows = pl.tensor.dim(pre, 0)
    reduce_workers = pl.min((rows + 3) // 4, pl.system.available_aiv_count())
    with pl.spmd(reduce_workers, name_hint="hc_pre_reduce_mix"):
        pre, post, mix = _hc_pre_reduce_mix(partials, squares, scale, base, pre, post, mix, rows)


@pl.jit.inline(auto_scope=False)
def _hc_pre_project_mix(
    x: pl.Tensor, function: pl.Tensor, scale: pl.Tensor, base: pl.Tensor,
    pre: pl.Out[pl.Tensor], post: pl.Out[pl.Tensor], mix: pl.Out[pl.Tensor],
    projection_row_tile: pl.constexpr,
):
    rows = pl.tensor.dim(x, 0)
    blocks = (rows + projection_row_tile - 1) // projection_row_tile
    project_workers = pl.min(blocks * PROJECTION_SPLITS, pl.system.available_cluster_count())
    project_workers = pl.min(project_workers, pl.system.available_aiv_count() // 2)
    # Each split uses two workers and a whole or half chunk of row tiles.
    half_chunk = CHUNKED_PROJECTION_ROWS // 2
    if rows >= half_chunk and rows % half_chunk == 0 and project_workers >= 32:
        flat_x = pl.reshape(x, [rows, HC_DIM])
        chunks = pl.create_tensor([PROJECTION_SPLITS, rows, MIX_HC], dtype=pl.FP32)
        sums = pl.create_tensor([PROJECTION_SPLITS, rows], dtype=pl.FP32)
        with pl.spmd(32, sync_start=True, name_hint="hc_pre_projection_chunk"):
            partials, squares = hc_pre_projection_chunk(flat_x, function, chunks, sums, rows)
        _hc_pre_reduce(partials, squares, scale, base, pre, post, mix)
    else:
        pitch = blocks * projection_row_tile
        padded = pl.create_tensor([PROJECTION_SPLITS, pitch, MIX_HC], dtype=pl.FP32)
        padded_sums = pl.create_tensor([PROJECTION_SPLITS, pitch], dtype=pl.FP32)
        with pl.spmd(project_workers, name_hint="hc_pre_projection"):
            partial_tiles, square_tiles = _hc_pre_projection(
                x, function, padded, padded_sums, blocks, projection_row_tile, 4 - projection_row_tile // 128,
            )
        _hc_pre_reduce(partial_tiles, square_tiles, scale, base, pre, post, mix)


@pl.jit.inline(auto_scope=False)
def hc_pre(
    x: pl.Tensor, incoming: pl.Tensor, function: pl.Tensor, scale: pl.Tensor, base: pl.Tensor,
    weight: pl.Tensor, pre: pl.Out[pl.Tensor], post: pl.Out[pl.Tensor], mix: pl.Out[pl.Tensor],
    norm: pl.Out[pl.Tensor], payload: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor],
    projection_row_tile: pl.constexpr, identity_mix: pl.Scalar[pl.BOOL],
):
    """Produce HC mixes and QKV activations. Identity mix selects residual stream zero."""
    rows = pl.tensor.dim(x, 0)
    # Use the embedding schedule when there are enough full row tiles to fill the vector cores.
    if identity_mix and rows >= EMBEDDING_NORM_MIN_ROWS and rows % EMBEDDING_NORM_ROW_TILE == 0:
        flat_embedding = pl.reshape(x, [rows, HC_DIM])
        norm_workers = pl.min(rows // EMBEDDING_NORM_ROW_TILE, pl.system.available_aiv_count())
        with pl.spmd(norm_workers, name_hint="hc_embedding_norm_quant"):
            _norm, _payload, _scales = hc_embedding_norm_quant(flat_embedding, weight, norm, payload, scales)
    else:
        _hc_pre_weighted_norm(x, incoming, weight, norm, payload, scales)

    _hc_pre_project_mix(x, function, scale, base, pre, post, mix, projection_row_tile)


def _round_hf32(value: torch.Tensor, *, ties_to_even: bool = False) -> torch.Tensor:
    """Round finite FP32 values to E8M10 using the requested halfway rule."""
    bits = value.contiguous().view(torch.int32)
    bias = 4095 + ((bits >> 13) & 1) if ties_to_even else 4096
    rounded = ((bits + bias) & -8192).view(torch.float32)
    return torch.where(torch.isfinite(value), rounded, value)


def golden_hc_mixes(
    x_hc: torch.Tensor,
    function: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    iterations: int = M.hc_sinkhorn_iters,
    *,
    ties_to_even: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project one HC stream into pre, post, and doubly-stochastic residual mixes."""
    flat = x_hc.flatten(-2).float()
    inverse_rms = torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + M.rms_norm_eps)
    projection_input = _round_hf32(flat, ties_to_even=ties_to_even)
    projection_weight = _round_hf32(function.float(), ties_to_even=ties_to_even)
    mixes = F.linear(projection_input, projection_weight) * inverse_rms
    hc = M.hc_mult
    pre_raw, post_raw, residual_raw = mixes.split((hc, hc, hc * hc), dim=-1)
    pre = torch.sigmoid(pre_raw * scale[0] + base[:hc]) + M.hc_eps
    post = 2 * torch.sigmoid(post_raw * scale[1] + base[hc : 2 * hc])
    residual_base = base[2 * hc :].unflatten(-1, (hc, hc))
    residual = (residual_raw.unflatten(-1, (hc, hc)) * scale[2] + residual_base).softmax(dim=-1)
    residual = residual + M.hc_eps
    residual = residual / (residual.sum(dim=-2, keepdim=True) + M.hc_eps)
    for _ in range(iterations - 1):
        residual = residual / (residual.sum(dim=-1, keepdim=True) + M.hc_eps)
        residual = residual / (residual.sum(dim=-2, keepdim=True) + M.hc_eps)
    return pre, post, residual


def golden_hc_collapse(x: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
    """Collapse four HC streams in recipe order with FP32 products and sums."""
    products = x.float() * pre_mix.float().unsqueeze(-1)
    total = torch.zeros_like(products[..., 0, :])
    for stream in range(M.hc_mult):
        total = total + products[..., stream, :]
    return total.to(x.dtype)


def golden_hc_norm(collapsed: torch.Tensor, norm_weight: torch.Tensor) -> torch.Tensor:
    """Apply the shared CANN RMSNorm reference to collapsed BF16 rows."""
    return golden_rms_norm(collapsed, norm_weight)


def golden_hc_head_norm(x: torch.Tensor, pre_mix: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Collapse four HC streams to BF16 and normalize the resulting rows."""
    collapsed = golden_hc_collapse(x, pre_mix).bfloat16()
    return golden_hc_norm(collapsed, weight)


def golden_hc_post(
    sublayer: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    residual_mix: torch.Tensor,
) -> torch.Tensor:
    """Accumulate in FP32 and store the residual in its input dtype."""
    value = post_mix.float().unsqueeze(-1) * sublayer.float().unsqueeze(-2)
    for stream in range(M.hc_mult):
        source = residual[..., stream, :].double().unsqueeze(-2)
        coefficient = residual_mix[..., stream, :].double().unsqueeze(-1)
        value = (value.double() + source * coefficient).float()
    return value.to(residual.dtype)


_DECODE_HC_FIXTURE_NAMES = (
    "previous", "residual", "prev_post_mix", "prev_residual_mix", "pre_mix",
    "output", "next_residual", "next_post_mix", "next_residual_mix", "next_pre_mix",
)


def decode_attention_fixture_inputs(fixture_names, *, resident_rope=False):
    """Select operands provided by the existing cache and weight fixtures."""
    generated = _DECODE_HC_FIXTURE_NAMES
    if not resident_rope:
        generated = (*generated, "qkv_rope_table", "qkv_positions")
    return [name for name in fixture_names if name not in generated]


def build_decode_attention_hc_specs(specs, fixture_names, seed, *, trim_rows=None):
    """Prepare lazy HC state and native KV metadata for standalone decode."""
    from golden import TensorSpec

    by_name = {spec.name: spec for spec in specs}
    scalar = by_name["num_tokens"]
    active = int(scalar.value)
    cosine = by_name["rope_cos"].create_tensor()
    sine = by_name["rope_sin"].create_tensor()
    slots = by_name["window_slots"].create_tensor()
    rows = cosine.shape[0] if trim_rows is None else trim_rows
    cosine, sine, slots = cosine[:rows], sine[:rows], slots[:rows]
    if trim_rows is not None:
        indices = by_name["window_indices"].create_tensor()[:rows].contiguous()
        by_name["window_indices"] = TensorSpec("window_indices", list(indices.shape), indices.dtype, init_value=indices)
    generator = torch.Generator().manual_seed(seed + 1)
    native_slots = torch.full((rows,), -1, dtype=torch.int32)
    last_writer = {slot: row for row, slot in enumerate(slots[:active].tolist()) if 0 <= slot <= 0x7fffffff}
    for slot, row in last_writer.items():
        native_slots[row] = slot
    values = {
        "previous": torch.randn(rows, D, generator=generator).bfloat16(),
        "residual": torch.randn(rows, HC_MULT, D, generator=generator).bfloat16(),
        "pre_mix": torch.randn(rows, HC_MULT, 1, generator=generator).sigmoid(),
        "prev_post_mix": torch.randn(rows, HC_MULT, 1, generator=generator).sigmoid() * 2,
        "prev_residual_mix": torch.randn(rows, HC_MULT, HC_MULT, generator=generator).softmax(dim=-1),
        "output": torch.zeros(rows, D, dtype=torch.bfloat16),
        "next_residual": torch.zeros(rows, HC_MULT, D, dtype=torch.bfloat16),
        "next_post_mix": torch.zeros(rows, HC_MULT, 1),
        "next_pre_mix": torch.zeros(rows, HC_MULT, 1),
        "next_residual_mix": torch.zeros(rows, HC_MULT, HC_MULT),
        "rope_cos": cosine,
        "rope_sin": sine,
        "window_slots": native_slots,
    }
    if "qkv_rope_table" not in by_name:
        values["qkv_rope_table"] = torch.cat((cosine, sine), dim=1)
        values["qkv_positions"] = torch.arange(rows, dtype=torch.int32)
    for name, value in values.items():
        by_name[name] = TensorSpec(name, list(value.shape), value.dtype, init_value=value)
    return [by_name[name] for name in fixture_names]


def _golden_mega_hc_post(previous, residual, post_mix, residual_mix):
    """Match the two K fragments of each of the three BF16 MADs in mhc.cpp."""
    streams = residual.double()
    x = previous.float().unsqueeze(-2)
    mix = residual_mix.float()
    post = post_mix.float()
    value = torch.zeros_like(residual, dtype=torch.float32)
    for _ in range(3):
        mix_part = mix.bfloat16().float()
        post_part = post.bfloat16().float()
        mix = mix - mix_part
        post = post - post_part
        # Round after the four-stream dot, then accumulate the previous sublayer.
        value += (mix_part.transpose(-1, -2).double() @ streams).float()
        value += post_part.unsqueeze(-1) * x
    return value.to(residual.dtype)


def golden_mega_hc_collapse(x: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
    """Round each Mega HC route FMA once, then round the RMS input to BF16."""
    value = torch.zeros_like(x[..., 0, :], dtype=torch.float32)
    for stream in range(M.hc_mult):
        coefficient = pre_mix[..., stream].double().unsqueeze(-1)
        value = (value.double() + x[..., stream, :].double() * coefficient).float()
    return value.bfloat16()


def golden_mega_mhc(tensors, weights):
    """Validate the incoming BF16 post and next FP32 mixes for local or stacked ranks."""
    residual = _golden_mega_hc_post(
        tensors["previous"], tensors["residual"], tensors["prev_post_mix"].squeeze(-1),
        tensors["prev_residual_mix"],
    )
    tensors["next_residual"].copy_(residual)
    ranked = residual.ndim == 4
    rows = residual if ranked else residual.unsqueeze(0)
    weight_values = tuple(tensors[name] if ranked else tensors[name].unsqueeze(0) for name in weights)
    out_pre = tensors["next_pre_mix"] if ranked else tensors["next_pre_mix"].unsqueeze(0)
    out_post = tensors["next_post_mix"] if ranked else tensors["next_post_mix"].unsqueeze(0)
    out_mix = tensors["next_residual_mix"] if ranked else tensors["next_residual_mix"].unsqueeze(0)
    for rank, local in enumerate(rows):
        pre, post, mix = golden_hc_mixes(local, *(value[rank] for value in weight_values))
        out_pre[rank].copy_(pre.unsqueeze(-1))
        out_post[rank].copy_(post.unsqueeze(-1))
        out_mix[rank].copy_(mix)
    return residual


def golden_decode_attention_hc(tensors, reference_fn, *, swa_outputs=False):
    """Adapt lazy HC state to the decode attention fixture."""
    residual = golden_mega_mhc(tensors, ("hc_attn_fn", "hc_attn_scale", "hc_attn_base"))
    reference = dict(tensors)
    reference["x_hc"] = residual.float()
    reference["pre_mix"] = tensors["pre_mix"].squeeze(-1)
    reference["output"] = torch.empty_like(reference["x_hc"])
    reference["next_pre_mix"] = torch.empty_like(tensors["next_pre_mix"].squeeze(-1))
    if swa_outputs:
        reference["incoming_pre_mix"] = reference["pre_mix"]
        reference["attention_hidden"] = reference["output"]
        reference["attention_pre_mix"] = reference["next_pre_mix"]
    reference_fn(reference)
    tensors["output"].copy_(reference["attention_output"])


def build_stacked_hc_specs(specs, param_names, seed, *, residual_name="hc_input", pre_mix_name="hc_pre_mix"):
    """Prepare stacked rank-local lazy HC inputs for a standalone entry."""
    from golden import TensorSpec

    by_name = {spec.name: spec for spec in specs}
    residual = by_name[residual_name]
    incoming_mix = by_name[pre_mix_name]
    ranks, rows = residual.shape[:2]

    def previous():
        generator = torch.Generator().manual_seed(seed + 1)
        return (0.125 * torch.randn(ranks, rows, D, generator=generator)).bfloat16()
    mix_shape = (ranks, rows, HC_MULT, 1)
    matrix_shape = (ranks, rows, HC_MULT, HC_MULT)
    values = {
        "previous": ((ranks, rows, D), torch.bfloat16, previous),
        "residual": (residual.shape, torch.bfloat16, lambda: residual.create_tensor().bfloat16()),
        "prev_post_mix": (mix_shape, torch.float32, lambda: torch.full(mix_shape, 0.5)),
        "prev_residual_mix": (matrix_shape, torch.float32, lambda: torch.eye(HC_MULT).expand(matrix_shape).contiguous()),
        "pre_mix": (mix_shape, torch.float32, lambda: incoming_mix.create_tensor().unsqueeze(-1).contiguous()),
        "output": ((ranks, rows, D), torch.bfloat16, None),
        "next_residual": (residual.shape, torch.bfloat16, None),
        "next_post_mix": (mix_shape, torch.float32, None),
        "next_residual_mix": (matrix_shape, torch.float32, None),
        "next_pre_mix": (mix_shape, torch.float32, None),
    }
    for name, (shape, dtype, init) in values.items():
        by_name[name] = TensorSpec(name, list(shape), dtype, init_value=init, resident="stacked")
    return [by_name[name] for name in param_names]


def golden_prefill_attention_hc(tensors, reference_fn):
    """Adapt lazy HC state to the stacked attention fixture."""
    residual = golden_mega_mhc(tensors, ("hc_attn_fn", "hc_attn_scale", "hc_attn_base"))
    reference = dict(tensors)
    reference["hc_input"] = residual.float()
    reference["hc_pre_mix"] = tensors["pre_mix"].squeeze(-1)
    reference["attention_projection"] = tensors["output"]
    reference_fn(reference)


def golden_l2_hc_pre(tensors):
    """Compute the four outputs with the incoming mix independent of the next mix."""
    pre_mix, post_mix, residual_mix = golden_hc_mixes(
        tensors["x_hc"], tensors["function"], tensors["scale"], tensors["base"], ties_to_even=True,
    )
    tensors["pre_mix"][:] = pre_mix
    tensors["post_mix"][:] = post_mix
    tensors["residual_mix"][:] = residual_mix
    from quant import quantize_mxfp8_upward_reference

    normalized = golden_hc_head_norm(tensors["x_hc"], tensors["incoming_pre_mix"], tensors["norm_weight"])
    tensors["output"].copy_(normalized)
    payload, scales = quantize_mxfp8_upward_reference(normalized)
    tensors["payload"].copy_(payload)
    tensors["scales"][:, :normalized.shape[0]].copy_(scales.view(torch.int16).T)


def golden_l2_hc_post(tensors):
    """Fill BF16 residual state after fused accumulation."""
    tensors["output"][:] = golden_hc_post(
        tensors["sublayer"], tensors["residual"], tensors["post_mix"], tensors["residual_mix"],
    )


def golden_l2_hc_head_norm(tensors):
    """Fill the expected normalized HC head output."""
    tensors["output"][:] = golden_hc_head_norm(tensors["x_hc"], tensors["pre_mix"], tensors["norm_weight"])


def make_hc_inputs(tokens, seed, case):
    """Seeded HC fixtures with V4.1 layer-1 attention weight statistics."""
    gen = torch.Generator().manual_seed(seed)
    magnitudes = (0.5 + torch.arange(tokens) % 4).reshape(-1, 1, 1)
    x_hc = (torch.randn(tokens, HC_MULT, D, generator=gen) * magnitudes).bfloat16().float()

    # Per-row standard deviations and gate parameters from the V4.1 Flash 1017 checkpoint.
    function_std = torch.tensor([
        0.029376, 0.031490, 0.055490, 0.049310, 0.023323, 0.181760, 0.112393, 0.096347,
        0.033303, 0.034775, 0.035849, 0.039710, 0.033325, 0.030450, 0.034318, 0.033540,
        0.033511, 0.050113, 0.030742, 0.028955, 0.027775, 0.029948, 0.031218, 0.038125,
    ])
    scale = torch.tensor([0.070230, 0.019080, 0.172269])
    base = torch.tensor([
        -2.338990, 2.601740, -2.912670, -3.033931, -0.503342, -0.577662, -3.500769, -2.494710,
        2.750622, -2.458451, -3.305034, -3.223911, -2.937424, 2.832767, -0.933163, -2.659624,
        -2.655424, -1.275563, 2.152474, -3.270429, -2.550060, -2.554717, -2.587215, 2.604832,
    ])

    # Incoming gates use the preceding layer's FFN pre-gate weight statistics.
    incoming_std = torch.tensor([0.041462, 0.027009, 0.054705, 0.025310]) * math.sqrt(HC_DIM) * 0.031293
    incoming_base = torch.tensor([2.531060, -2.808948, -3.796850, -2.947976])
    incoming_logits = torch.randn(tokens, HC_MULT, generator=gen) * incoming_std + incoming_base
    values = {
        "x_hc": x_hc,
        "pre_mix": torch.sigmoid(incoming_logits) + HC_EPS,
        "hc_attn_fn": torch.randn(MIX_HC, HC_DIM, generator=gen) * function_std[:, None],
        "hc_attn_scale": scale,
        "hc_attn_base": base,
        "attn_norm_weight": (torch.randn(D, generator=gen) * 0.001745 + 0.021617).bfloat16(),
    }
    if case == "zero":
        values["x_hc"] = torch.zeros_like(x_hc)
    return values


HC_SCALE_PITCH_DYN = pl.dynamic("HC_SCALE_PITCH_DYN")


@pl.jit
def l2_mega_mhc(
    previous: pl.Tensor[[T_DYN, D], pl.BF16],
    residual: pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16],
    pre_mix: pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32],
    prev_post_mix: pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32],
    prev_residual_mix: pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32],
    hc_attn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[3], pl.FP32],
    hc_attn_base: pl.Tensor[[MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[D], pl.BF16],
    next_residual: pl.InOut[pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16]],
    next_pre_mix: pl.InOut[pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]],
    next_post_mix: pl.InOut[pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]],
    next_residual_mix: pl.InOut[pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32]],
    normalized: pl.InOut[pl.Tensor[[T_DYN, D], pl.BF16]],
    payload: pl.InOut[pl.Tensor[[T_DYN, D], pl.FP8E4M3FN]],
    scales: pl.InOut[pl.Tensor[[D // 64, HC_SCALE_PITCH_DYN], pl.INT16]],
    num_tokens: pl.Scalar[pl.INT32],
):
    """Validate MegaMHC including its native MXFP8 outputs and active-row clamping."""
    previous.bind_dynamic(0, T_DYN)
    scales.bind_dynamic(1, HC_SCALE_PITCH_DYN)
    bucket = pl.cast(pl.tensor.dim(previous, 0), pl.UINT64) * pl.cast(1315423911, pl.UINT64) + pl.cast(num_tokens, pl.UINT64)
    pl.system.set_outer_calendar_hash(bucket)
    if num_tokens < 0:
        mega_mhc(
            previous, residual, pre_mix, prev_post_mix, prev_residual_mix,
            hc_attn_fn, hc_attn_scale, hc_attn_base, attn_norm_weight,
            next_residual, next_pre_mix, next_post_mix, next_residual_mix,
            normalized, payload, scales,
        )
    elif num_tokens > 0:
        mega_mhc(
            previous[:num_tokens, :], residual, pre_mix, prev_post_mix, prev_residual_mix,
            hc_attn_fn, hc_attn_scale, hc_attn_base, attn_norm_weight,
            next_residual, next_pre_mix, next_post_mix, next_residual_mix,
            normalized, payload, scales,
        )


def build_l2_mega_mhc_specs(batch: int = 33, sequence: int = 1, active_rows: int = -1):
    """Build deterministic lazy-HC state and native activation fixtures."""
    from golden import ScalarSpec, TensorSpec

    rows = batch * sequence
    pitch = (rows + 3) // 4 * 4
    generator = torch.Generator().manual_seed(33)
    previous = torch.randn(rows, D, generator=generator).bfloat16()
    residual = torch.randn(rows, HC_MULT, D, generator=generator).bfloat16()
    function = torch.randn(MIX_HC, HC_DIM, generator=generator) * 0.002
    payload_sentinel = torch.full((rows, D), 0x5A, dtype=torch.uint8).view(torch.float8_e4m3fn)
    return [
        TensorSpec("previous", [rows, D], torch.bfloat16, init_value=previous),
        TensorSpec("residual", [rows, HC_MULT, D], torch.bfloat16, init_value=residual),
        TensorSpec("pre_mix", [rows, HC_MULT, 1], torch.float32, init_value=0.5),
        TensorSpec("prev_post_mix", [rows, HC_MULT, 1], torch.float32, init_value=0.5),
        TensorSpec("prev_residual_mix", [rows, HC_MULT, HC_MULT], torch.float32, init_value=0.25),
        TensorSpec("hc_attn_fn", [MIX_HC, HC_DIM], torch.float32, init_value=function),
        TensorSpec("hc_attn_scale", [3], torch.float32, init_value=0.1),
        TensorSpec("hc_attn_base", [MIX_HC], torch.float32, init_value=0.0),
        TensorSpec("attn_norm_weight", [D], torch.bfloat16, init_value=1.0),
        TensorSpec("next_residual", [rows, HC_MULT, D], torch.bfloat16, init_value=-7.0),
        TensorSpec("next_pre_mix", [rows, HC_MULT, 1], torch.float32, init_value=-7.0),
        TensorSpec("next_post_mix", [rows, HC_MULT, 1], torch.float32, init_value=-7.0),
        TensorSpec("next_residual_mix", [rows, HC_MULT, HC_MULT], torch.float32, init_value=-7.0),
        TensorSpec("normalized", [rows, D], torch.bfloat16, init_value=-7.0),
        TensorSpec("payload", [rows, D], torch.float8_e4m3fn, init_value=payload_sentinel),
        TensorSpec("scales", [D // 64, pitch], torch.int16, init_value=0x5A5A),
        ScalarSpec("num_tokens", torch.int32, active_rows, compile_runtime=True),
    ]


def _mega_mhc_active_count(inputs, total_rows: int) -> int:
    requested = int(inputs.get("num_tokens", -1))
    return total_rows if requested < 0 else min(requested, total_rows)


def golden_l2_mega_mhc(tensors):
    """Reference residual, mixes, normalization, and native MXFP8 activations."""
    from quant import quantize_mxfp8_upward_reference

    total_rows = tensors["previous"].shape[0]
    active = _mega_mhc_active_count(tensors, total_rows)
    if active == 0:
        return
    sliced = {
        name: (value[:active] if isinstance(value, torch.Tensor) and name in {
            "previous", "residual", "pre_mix", "prev_post_mix", "prev_residual_mix",
            "next_residual", "next_pre_mix", "next_post_mix", "next_residual_mix",
        } else value)
        for name, value in tensors.items()
    }
    residual = golden_mega_mhc(sliced, ("hc_attn_fn", "hc_attn_scale", "hc_attn_base"))
    normalized = golden_hc_head_norm(residual, sliced["pre_mix"].squeeze(-1), tensors["attn_norm_weight"])
    tensors["normalized"][:active].copy_(normalized)
    payload, scales = quantize_mxfp8_upward_reference(normalized)
    tensors["payload"][:active].copy_(payload)
    tensors["scales"][:, :active].copy_(scales.view(torch.int16).T)


def compare_mega_mhc_payload(actual, expected, *, inputs=None, actual_outputs, **kwargs):
    from quant import quantize_mxfp8_upward_reference

    normalized = actual_outputs.get("normalized", actual_outputs.get("output"))
    active = _mega_mhc_active_count(inputs or {}, normalized.shape[0])
    if active > 0:
        payload, _ = quantize_mxfp8_upward_reference(normalized[:active])
        if not torch.equal(actual[:active].view(torch.uint8), payload.view(torch.uint8)):
            return False, "MXFP8 payload from normalized"
    if not torch.equal(actual[active:].view(torch.uint8), expected[active:].view(torch.uint8)):
        return False, "Inactive MXFP8 payload rows modified"
    return True, "MXFP8 payload from normalized"


def compare_mega_mhc_scales(actual, expected, *, inputs=None, actual_outputs, **kwargs):
    from quant import quantize_mxfp8_upward_reference

    normalized = actual_outputs.get("normalized", actual_outputs.get("output"))
    total_rows = normalized.shape[0]
    expected_pitch = (total_rows + 3) // 4 * 4
    if actual.shape[1] != expected_pitch:
        return False, f"Expected scale pitch {expected_pitch}, got {actual.shape[1]}"
    active = _mega_mhc_active_count(inputs or {}, total_rows)
    if active > 0:
        _, scales = quantize_mxfp8_upward_reference(normalized[:active])
        if not torch.equal(actual[:, :active], scales.view(torch.int16).T):
            return False, "Packed column-major MXFP8 scales"
    aligned_active = (active + 3) // 4 * 4
    if aligned_active < expected_pitch and not torch.equal(actual[:, aligned_active:], expected[:, aligned_active:]):
        return False, "Inactive MXFP8 scale columns modified"
    return True, "Packed column-major MXFP8 scales"


@pl.jit
def _validate_mhc_replay(
    previous: pl.Tensor[[T_DYN, D], pl.BF16],
    residual: pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16],
    pre_mix: pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32],
    prev_post_mix: pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32],
    prev_residual_mix: pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32],
    hc_attn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[3], pl.FP32],
    hc_attn_base: pl.Tensor[[MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[D], pl.BF16],
    replay_rows: pl.Tensor[[T_DYN], pl.INT32],
    next_residual: pl.InOut[pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16]],
    next_pre_mix: pl.InOut[pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]],
    next_post_mix: pl.InOut[pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]],
    next_residual_mix: pl.InOut[pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32]],
    normalized: pl.InOut[pl.Tensor[[T_DYN, D], pl.BF16]],
    payload: pl.InOut[pl.Tensor[[T_DYN, D], pl.FP8E4M3FN]],
    scales: pl.InOut[pl.Tensor[[D // 64, HC_SCALE_PITCH_DYN], pl.INT16]],
    num_tokens: pl.Scalar[pl.INT32],
    decoder_tokens: pl.Scalar[pl.INT32],
    q_hidden: pl.InOut[pl.Tensor[[T_DYN, D], pl.BF16]],
):
    """Check all encoder KV inputs and the compact decoder HC state."""
    previous.bind_dynamic(0, T_DYN)
    scales.bind_dynamic(1, HC_SCALE_PITCH_DYN)
    bucket = pl.cast(pl.tensor.dim(previous, 0), pl.UINT64) * pl.cast(1315423911, pl.UINT64) + pl.cast(num_tokens, pl.UINT64)
    bucket = bucket * pl.cast(1315423911, pl.UINT64) + pl.cast(decoder_tokens, pl.UINT64)
    pl.system.set_outer_calendar_hash(bucket)
    mega_mhc_replay(
        previous, residual, pre_mix, prev_post_mix, prev_residual_mix,
        hc_attn_fn, hc_attn_scale, hc_attn_base, attn_norm_weight,
        replay_rows, num_tokens, decoder_tokens,
        next_residual, next_pre_mix, next_post_mix, next_residual_mix,
        q_hidden, normalized, payload, scales,
    )


def _mhc_replay_specs():
    """Two disjoint tails, a skipped M32, an odd start, a hole and a repeated source."""
    from golden import ScalarSpec, TensorSpec

    rows = 96
    replay = [*range(19, 32), -1, 81, *range(81, 93)]
    indices = torch.full((rows,), -1, dtype=torch.int32)
    indices[:len(replay)] = torch.tensor(replay, dtype=torch.int32)
    specs = build_l2_mega_mhc_specs(rows, active_rows=93)
    first_output = next(i for i, spec in enumerate(specs) if spec.name == "next_residual")
    specs.insert(first_output, TensorSpec("replay_rows", [rows], torch.int32, init_value=indices))
    return [
        *specs,
        ScalarSpec("decoder_tokens", torch.int32, len(replay), compile_runtime=True),
        TensorSpec("q_hidden", [rows, D], torch.bfloat16, init_value=-7.0),
    ]


def _golden_mhc_replay(tensors):
    """Gather from the ordinary full MegaMHC reference, preserving inactive BF16 rows."""
    coeffs = ("next_pre_mix", "next_post_mix", "next_residual_mix")
    full = dict(tensors)
    for name in (*coeffs, "next_residual", "payload", "scales"):
        full[name] = torch.empty_like(tensors[name])
    golden_l2_mega_mhc(full)
    count = int(tensors["decoder_tokens"])
    indices = tensors["replay_rows"][:count].long()
    for name in (*coeffs, "next_residual", "q_hidden"):
        source = full["normalized" if name == "q_hidden" else name]
        selected = source[indices.clamp_min(0)]
        selected[indices < 0] = 0
        tensors[name][:count].copy_(selected)
        if name in coeffs:
            tensors[name][count:].zero_()
    if count:
        from quant import quantize_mxfp8_upward_reference

        payload, scales = quantize_mxfp8_upward_reference(tensors["q_hidden"][:count])
        tensors["payload"][:count].copy_(payload)
        tensors["scales"][:, :count].copy_(scales.view(torch.int16).T)


def _compare_replay_quant(compare):
    """Check the decoder MXFP8 rows against the compact BF16 queries."""
    def check(actual, expected, *, inputs, actual_outputs, **kwargs):
        return compare(
            actual, expected, inputs={"num_tokens": inputs["decoder_tokens"]},
            actual_outputs={"normalized": actual_outputs["q_hidden"]}, **kwargs,
        )

    return check


_MHC_MOE_WINDOW_CAPACITY = 64
_MHC_MOE_PAYLOAD_OFFSET = 512
_MHC_MOE_SCALE_OFFSET = _MHC_MOE_PAYLOAD_OFFSET + _MHC_MOE_WINDOW_CAPACITY * D
_MHC_MOE_WINDOW_BYTES = _MHC_MOE_SCALE_OFFSET + _MHC_MOE_WINDOW_CAPACITY * (D // 32)


@pl.jit
def l2_mega_mhc_moe(
    previous: pl.Tensor[[T_DYN, D], pl.BF16],
    residual: pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16],
    pre_mix: pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32],
    prev_post_mix: pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32],
    prev_residual_mix: pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32],
    hc_attn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[3], pl.FP32],
    hc_attn_base: pl.Tensor[[MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[D], pl.BF16],
    next_residual: pl.InOut[pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16]],
    next_pre_mix: pl.InOut[pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]],
    next_post_mix: pl.InOut[pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]],
    next_residual_mix: pl.InOut[pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32]],
    normalized: pl.InOut[pl.Tensor[[T_DYN, D], pl.BF16]],
    moe_workspace: pl.InOut[pl.Tensor[[_MHC_MOE_WINDOW_BYTES], pl.UINT8]],
    num_tokens: pl.Scalar[pl.INT32],
):
    """Validate MoE-window MegaMHC row-major outputs and active-row clamping."""
    previous.bind_dynamic(0, T_DYN)
    bucket = pl.cast(pl.tensor.dim(previous, 0), pl.UINT64) * pl.cast(1315423911, pl.UINT64) + pl.cast(num_tokens, pl.UINT64)
    pl.system.set_outer_calendar_hash(bucket)
    if num_tokens < 0:
        mega_mhc_moe(
            previous, residual, pre_mix, prev_post_mix, prev_residual_mix,
            hc_attn_fn, hc_attn_scale, hc_attn_base, attn_norm_weight,
            next_residual, next_pre_mix, next_post_mix, next_residual_mix,
            normalized, moe_workspace, _MHC_MOE_PAYLOAD_OFFSET, _MHC_MOE_SCALE_OFFSET,
        )
    elif num_tokens > 0:
        mega_mhc_moe(
            previous[:num_tokens, :], residual, pre_mix, prev_post_mix, prev_residual_mix,
            hc_attn_fn, hc_attn_scale, hc_attn_base, attn_norm_weight,
            next_residual, next_pre_mix, next_post_mix, next_residual_mix,
            normalized, moe_workspace, _MHC_MOE_PAYLOAD_OFFSET, _MHC_MOE_SCALE_OFFSET,
        )


def build_l2_mega_mhc_moe_specs(batch: int = 33, sequence: int = 1, active_rows: int = 16):
    """Build single-device MoE-window MegaMHC fixtures with sentinel tails."""
    from golden import ScalarSpec, TensorSpec

    rows = batch * sequence
    if rows > _MHC_MOE_WINDOW_CAPACITY:
        raise ValueError(f"MoE MegaMHC test window supports up to {_MHC_MOE_WINDOW_CAPACITY} rows, got {rows}")
    generator = torch.Generator().manual_seed(33)
    previous = torch.randn(rows, D, generator=generator).bfloat16()
    residual = torch.randn(rows, HC_MULT, D, generator=generator).bfloat16()
    function = torch.randn(MIX_HC, HC_DIM, generator=generator) * 0.002
    return [
        TensorSpec("previous", [rows, D], torch.bfloat16, init_value=previous),
        TensorSpec("residual", [rows, HC_MULT, D], torch.bfloat16, init_value=residual),
        TensorSpec("pre_mix", [rows, HC_MULT, 1], torch.float32, init_value=0.5),
        TensorSpec("prev_post_mix", [rows, HC_MULT, 1], torch.float32, init_value=0.5),
        TensorSpec("prev_residual_mix", [rows, HC_MULT, HC_MULT], torch.float32, init_value=0.25),
        TensorSpec("hc_attn_fn", [MIX_HC, HC_DIM], torch.float32, init_value=function),
        TensorSpec("hc_attn_scale", [3], torch.float32, init_value=0.1),
        TensorSpec("hc_attn_base", [MIX_HC], torch.float32, init_value=0.0),
        TensorSpec("attn_norm_weight", [D], torch.bfloat16, init_value=1.0),
        TensorSpec("next_residual", [rows, HC_MULT, D], torch.bfloat16, init_value=-7.0),
        TensorSpec("next_pre_mix", [rows, HC_MULT, 1], torch.float32, init_value=-7.0),
        TensorSpec("next_post_mix", [rows, HC_MULT, 1], torch.float32, init_value=-7.0),
        TensorSpec("next_residual_mix", [rows, HC_MULT, HC_MULT], torch.float32, init_value=-7.0),
        TensorSpec("normalized", [rows, D], torch.bfloat16, init_value=-7.0),
        TensorSpec("moe_workspace", [_MHC_MOE_WINDOW_BYTES], torch.uint8, init_value=0x5A),
        ScalarSpec("num_tokens", torch.int32, active_rows, compile_runtime=True),
    ]


def golden_l2_mega_mhc_moe(tensors):
    """Reference active-row MoE-window MegaMHC outputs with sentinel inactive rows."""
    from quant import quantize_mxfp8_upward_reference

    total_rows = tensors["previous"].shape[0]
    active = _mega_mhc_active_count(tensors, total_rows)
    if active == 0:
        return
    sliced = {
        name: (value[:active] if isinstance(value, torch.Tensor) and name in {
            "previous", "residual", "pre_mix", "prev_post_mix", "prev_residual_mix",
            "next_residual", "next_pre_mix", "next_post_mix", "next_residual_mix",
        } else value)
        for name, value in tensors.items()
    }
    residual = golden_mega_mhc(sliced, ("hc_attn_fn", "hc_attn_scale", "hc_attn_base"))
    normalized = golden_hc_head_norm(residual, sliced["pre_mix"].squeeze(-1), tensors["attn_norm_weight"])
    tensors["normalized"][:active].copy_(normalized)
    payload, scales = quantize_mxfp8_upward_reference(normalized)
    window = tensors["moe_workspace"]
    window[_MHC_MOE_PAYLOAD_OFFSET : _MHC_MOE_PAYLOAD_OFFSET + active * D].copy_(payload.view(torch.uint8).reshape(-1))
    window[_MHC_MOE_SCALE_OFFSET : _MHC_MOE_SCALE_OFFSET + active * (D // 32)].copy_(scales.view(torch.uint8).reshape(-1))


def compare_mega_mhc_moe_workspace(actual, expected, *, inputs=None, actual_outputs, **kwargs):
    from quant import quantize_mxfp8_upward_reference

    normalized = actual_outputs["normalized"]
    active = _mega_mhc_active_count(inputs or {}, normalized.shape[0])
    payload_end = _MHC_MOE_PAYLOAD_OFFSET + active * D
    scale_end = _MHC_MOE_SCALE_OFFSET + active * (D // 32)
    if not torch.equal(actual[:_MHC_MOE_PAYLOAD_OFFSET], expected[:_MHC_MOE_PAYLOAD_OFFSET]):
        return False, "MoE workspace header modified"
    if active > 0:
        payload, scales = quantize_mxfp8_upward_reference(normalized[:active])
        if not torch.equal(actual[_MHC_MOE_PAYLOAD_OFFSET:payload_end], payload.view(torch.uint8).reshape(-1)):
            return False, "Row-major MoE MXFP8 payload from normalized"
        if not torch.equal(actual[_MHC_MOE_SCALE_OFFSET:scale_end], scales.view(torch.uint8).reshape(-1)):
            return False, "Row-major MoE MXFP8 scales"
    if not torch.equal(actual[payload_end:_MHC_MOE_SCALE_OFFSET], expected[payload_end:_MHC_MOE_SCALE_OFFSET]):
        return False, "Inactive MoE MXFP8 payload rows modified"
    if not torch.equal(actual[scale_end:], expected[scale_end:]):
        return False, "Inactive MoE MXFP8 scale rows modified"
    return True, "Row-major MoE MXFP8 window"


PROJECT_ROWS = 16
_QUERY_COLS = M.num_attention_heads * M.head_dim


@pl.jit
def _validate_mhc_project(
    previous: pl.Tensor[[T_DYN, D], pl.BF16],
    residual: pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16],
    pre_mix: pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32],
    prev_post_mix: pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32],
    prev_residual_mix: pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32],
    hc_attn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[3], pl.FP32],
    hc_attn_base: pl.Tensor[[MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[D], pl.BF16],
    wqkv: pl.Tensor[[NATIVE_WEIGHT_BYTES], pl.UINT8],
    kv_norm: pl.Tensor[[M.head_dim], pl.BF16],
    rope: pl.Tensor[[T_DYN, M.qk_rope_head_dim], pl.FP32],
    positions: pl.Tensor[[T_DYN], pl.INT32],
    window_slots: pl.Tensor[[T_DYN], pl.INT32],
    window: pl.InOut[pl.Tensor[[1, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    next_residual: pl.Out[pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16]],
    next_pre_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]],
    next_post_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]],
    next_residual_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32]],
    query: pl.Out[pl.Tensor[[T_DYN, _QUERY_COLS], pl.BF16]],
):
    """Check the linked projection and the HC state used by the next FFN."""
    previous.bind_dynamic(0, T_DYN)
    rows = pl.tensor.dim(previous, 0)
    pl.system.set_outer_calendar_hash(rows)
    norm = pl.create_tensor([rows, D], dtype=pl.BF16)
    payload = pl.create_tensor([rows, D], dtype=pl.FP8E4M3FN)
    scales = pl.create_tensor([D // 64, rows], dtype=pl.INT16)
    mhc_project(
        previous, residual, pre_mix, prev_post_mix, prev_residual_mix,
        hc_attn_fn, hc_attn_scale, hc_attn_base, attn_norm_weight,
        next_residual, next_pre_mix, next_post_mix, next_residual_mix, norm, payload, scales,
        wqkv, kv_norm, rope, positions, window_slots, window, query,
    )
    return window, next_residual, next_pre_mix, next_post_mix, next_residual_mix, query


def build_mhc_project_specs(rows=PROJECT_ROWS):
    from golden import TensorSpec
    from qkv_proj_rope import zero_qkv_proj_weights

    specs = build_l2_mega_mhc_specs(rows)
    # Signed unit activations and one-hot projection rows make the
    # intermediate BF16 rounding points exactly representable in MXFP8.
    generator = torch.Generator().manual_seed(744)
    signs = torch.randint(2, (rows, D), generator=generator).bfloat16() * 2 - 1
    specs[0].init_value = signs
    specs[1].init_value = 0.0
    down = M.q_lora_rank + M.head_dim
    packed = zero_qkv_proj_weights((NATIVE_WEIGHT_BYTES,))
    down_values = packed[:down * D].reshape(down, D)
    up_start = down * (D + D // 32)
    up_values = packed[up_start:up_start + _QUERY_COLS * M.q_lora_rank].reshape(_QUERY_COLS, M.q_lora_rank)
    for matrix, stride in ((down_values, 193), (up_values, 29)):
        indices = torch.arange(matrix.shape[0])
        matrix[indices, indices * stride % matrix.shape[1]] = 0x38  # E4M3 encoding of 1.
    packed[-2 * M.q_lora_rank:].view(torch.bfloat16).fill_(0.5)
    # Encode the position in exact quarter turns on different channel pairs.
    half = M.qk_rope_head_dim // 2
    turns = torch.arange(rows)[:, None] >> (torch.arange(half) % 4) & 1
    angles = torch.cat((1 - turns, turns), dim=1).float()
    positions = torch.randperm(rows, generator=generator, dtype=torch.int32)
    return [
        *specs[:9],
        TensorSpec("wqkv", [NATIVE_WEIGHT_BYTES], torch.uint8, init_value=packed),
        TensorSpec("kv_norm", [M.head_dim], torch.bfloat16, init_value=1.0),
        TensorSpec("rope", list(angles.shape), torch.float32, init_value=angles),
        TensorSpec("positions", [rows], torch.int32, init_value=positions),
        TensorSpec("window_slots", [rows], torch.int32, init_value=torch.randperm(BLOCK_SIZE, generator=generator)[:rows].int()),
        TensorSpec("window", [1, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], torch.uint8, init_value=0x5A),
        *specs[9:13],
        TensorSpec("query", [rows, _QUERY_COLS], torch.bfloat16),
    ]


def golden_mhc_project(tensors):
    from qkv_proj_rope import golden_rope_tail
    from quant import pack_quantized_cache, quantize_mxfp8_cache

    state = golden_mega_mhc(tensors, ("hc_attn_fn", "hc_attn_scale", "hc_attn_base"))
    normalized = golden_hc_head_norm(state, tensors["pre_mix"].squeeze(-1), tensors["attn_norm_weight"])
    # Both projections gather signed unit channels. Only KV is rotated before caching.
    latent = normalized[:, torch.arange(M.q_lora_rank) * 193 % D]
    kv = normalized[:, (torch.arange(M.head_dim) + M.q_lora_rank) * 193 % D]
    cos, sin = tensors["rope"][tensors["positions"].long()].chunk(2, dim=1)
    kv = golden_rope_tail(kv, cos, sin)
    tensors["window"][0, tensors["window_slots"].long(), 0] = pack_quantized_cache(*quantize_mxfp8_cache(kv))
    tensors["query"].copy_(latent[:, torch.arange(_QUERY_COLS) * 29 % M.q_lora_rank])



# The equivalent EP64 target routes over 48 experts with a shared bias.
_GATE_ROWS = _MHC_MOE_WINDOW_CAPACITY
_GATE_EXPERTS = M.n_routed_experts // 8
_GATE_TOPK = M.num_experts_per_tok


@pl.jit
def _validate_mhc_gate(
    previous: pl.Tensor[[_GATE_ROWS, D], pl.BF16],
    residual: pl.Tensor[[_GATE_ROWS, HC_MULT, D], pl.BF16],
    pre_mix: pl.Tensor[[_GATE_ROWS, HC_MULT, 1], pl.FP32],
    prev_post_mix: pl.Tensor[[_GATE_ROWS, HC_MULT, 1], pl.FP32],
    prev_residual_mix: pl.Tensor[[_GATE_ROWS, HC_MULT, HC_MULT], pl.FP32],
    hc_attn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[3], pl.FP32],
    hc_attn_base: pl.Tensor[[MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[D], pl.BF16],
    gate_weight: pl.Tensor[[_GATE_EXPERTS, D], pl.BF16],
    gate_bias: pl.Tensor[[1, _GATE_EXPERTS], pl.FP32],
    l2p: pl.Tensor[[_GATE_EXPERTS, 2], pl.INT32],
    counts: pl.Tensor[[_GATE_EXPERTS], pl.INT32],
    next_residual: pl.InOut[pl.Tensor[[_GATE_ROWS, HC_MULT, D], pl.BF16]],
    next_pre_mix: pl.InOut[pl.Tensor[[_GATE_ROWS, HC_MULT, 1], pl.FP32]],
    next_post_mix: pl.InOut[pl.Tensor[[_GATE_ROWS, HC_MULT, 1], pl.FP32]],
    next_residual_mix: pl.InOut[pl.Tensor[[_GATE_ROWS, HC_MULT, HC_MULT], pl.FP32]],
    normalized: pl.InOut[pl.Tensor[[_GATE_ROWS, D], pl.BF16]],
    moe_workspace: pl.InOut[pl.Tensor[[_MHC_MOE_WINDOW_BYTES], pl.UINT8]],
    indices: pl.Out[pl.Tensor[[_GATE_ROWS, _GATE_TOPK], pl.INT32]],
    weights: pl.Out[pl.Tensor[[_GATE_ROWS, _GATE_TOPK], pl.FP32]],
    num_tokens: pl.Scalar[pl.INT32],
):
    """Check that the gate reads freshly normalized rows and clears its route tail."""
    pl.system.set_outer_calendar_hash(num_tokens)
    mhc_gate(
        previous[:num_tokens, :], residual, pre_mix, prev_post_mix, prev_residual_mix,
        hc_attn_fn, hc_attn_scale, hc_attn_base, attn_norm_weight,
        next_residual, next_pre_mix, next_post_mix, next_residual_mix, normalized, moe_workspace,
        _MHC_MOE_PAYLOAD_OFFSET, _MHC_MOE_SCALE_OFFSET,
        gate_weight, gate_bias, l2p, counts, indices, weights, num_tokens, 0, 7, _GATE_EXPERTS, _GATE_ROWS,
        0, 1, 0,
    )
    return next_residual, next_pre_mix, next_post_mix, next_residual_mix, normalized, moe_workspace, indices, weights


def _mhc_gate_specs(active):
    from golden import TensorSpec

    specs = build_l2_mega_mhc_moe_specs(_GATE_ROWS, active_rows=active)
    # Separate the winning scores so small BF16 differences do not change
    # the rank order. The route weights still depend on the HC result.
    matrix = torch.eye(_GATE_EXPERTS, D, dtype=torch.bfloat16) * 0.25
    bias = torch.zeros(1, _GATE_EXPERTS)
    bias[0, :_GATE_TOPK] = 8 * torch.arange(_GATE_TOPK, 0, -1)
    replicas = torch.arange(2 * _GATE_EXPERTS, dtype=torch.int32).reshape(2, -1).T.contiguous()
    return [
        *specs[:9],
        TensorSpec("gate_weight", [_GATE_EXPERTS, D], torch.bfloat16, init_value=matrix),
        TensorSpec("gate_bias", [1, _GATE_EXPERTS], torch.float32, init_value=bias),
        TensorSpec("l2p", [_GATE_EXPERTS, 2], torch.int32, init_value=replicas),
        TensorSpec("counts", [_GATE_EXPERTS], torch.int32, init_value=2),
        *specs[9:-1],
        TensorSpec("indices", [_GATE_ROWS, _GATE_TOPK], torch.int32, init_value=-1),
        TensorSpec("weights", [_GATE_ROWS, _GATE_TOPK], torch.float32, init_value=-1.0),
        specs[-1],
    ]


def _golden_mhc_gate(tensors):
    golden_l2_mega_mhc_moe(tensors)
    active = int(tensors["num_tokens"])
    logits = tensors["normalized"][:active].float() @ tensors["gate_weight"].float().T
    scores = F.softplus(logits).sqrt()
    chosen = torch.argsort(-(scores + tensors["gate_bias"]), dim=1, stable=True)[:, :_GATE_TOPK]
    weights = scores.gather(1, chosen)
    seed = torch.arange(active)[:, None] + 3 * torch.arange(_GATE_TOPK) + 7
    replicas = seed % tensors["counts"][chosen]
    tensors["indices"].zero_()[:active] = tensors["l2p"][chosen, replicas]
    tensors["weights"].zero_()[:active] = weights / weights.sum(1, keepdim=True) * M.routed_scaling_factor


@pl.jit
def l2_hc_pre(
    x_hc: pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16],
    incoming_pre_mix: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    function: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    scale: pl.Tensor[[3], pl.FP32],
    base: pl.Tensor[[MIX_HC], pl.FP32],
    norm_weight: pl.Tensor[[D], pl.BF16],
    output: pl.Out[pl.Tensor[[T_DYN, D], pl.BF16]],
    pre_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT], pl.FP32]],
    post_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT], pl.FP32]],
    residual_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32]],
    payload: pl.Out[pl.Tensor[[T_DYN, D], pl.FP8E4M3FN]],
    scales: pl.Out[pl.Tensor[[D // 64, HC_SCALE_PITCH_DYN], pl.INT16]],
    prefill_layer: pl.constexpr = -1,
) -> None:
    """Validate the shared HcPre computation."""
    x_hc.bind_dynamic(0, T_DYN)
    incoming_pre_mix.bind_dynamic(0, T_DYN)
    output.bind_dynamic(0, T_DYN)
    pre_mix.bind_dynamic(0, T_DYN)
    post_mix.bind_dynamic(0, T_DYN)
    residual_mix.bind_dynamic(0, T_DYN)
    payload.bind_dynamic(0, T_DYN)
    scales.bind_dynamic(1, HC_SCALE_PITCH_DYN)
    pl.system.set_outer_calendar_hash(pl.tensor.dim(x_hc, 0))
    if pl.tensor.dim(x_hc, 0) <= 128:
        hc_pre(
            x_hc, incoming_pre_mix, function, scale, base, norm_weight, pre_mix, post_mix, residual_mix,
            output, payload, scales, 64, prefill_layer == 0,
        )
    else:
        hc_pre(
            x_hc, incoming_pre_mix, function, scale, base, norm_weight, pre_mix, post_mix, residual_mix,
            output, payload, scales, 128, prefill_layer == 0,
        )


def build_l2_hc_pre_specs(batch: int = 33, sequence: int = 1, prefill_layer: int = -1):
    """Build coefficient and independent incoming-mix fixtures."""
    from golden import TensorSpec

    tokens = batch * sequence
    inputs = make_hc_inputs(tokens, seed=3, case="normal")
    if prefill_layer == 0:
        inputs["x_hc"] = inputs["x_hc"][:, :1].expand(-1, HC_MULT, -1).contiguous()
        inputs["pre_mix"].zero_()
        inputs["pre_mix"][:, 0] = 1.0
    pitch = (tokens + 3) // 4 * 4
    return [
        TensorSpec("x_hc", [tokens, HC_MULT, D], torch.bfloat16, init_value=inputs["x_hc"].bfloat16()),
        TensorSpec("incoming_pre_mix", [tokens, HC_MULT], torch.float32, init_value=inputs["pre_mix"]),
        TensorSpec("function", [MIX_HC, HC_DIM], torch.float32, init_value=inputs["hc_attn_fn"]),
        TensorSpec("scale", [3], torch.float32, init_value=inputs["hc_attn_scale"]),
        TensorSpec("base", [MIX_HC], torch.float32, init_value=inputs["hc_attn_base"]),
        TensorSpec("norm_weight", [D], torch.bfloat16, init_value=inputs["attn_norm_weight"]),
        TensorSpec("output", [tokens, D], torch.bfloat16),
        TensorSpec("pre_mix", [tokens, HC_MULT], torch.float32),
        TensorSpec("post_mix", [tokens, HC_MULT], torch.float32),
        TensorSpec("residual_mix", [tokens, HC_MULT, HC_MULT], torch.float32),
        TensorSpec("payload", [tokens, D], torch.float8_e4m3fn),
        TensorSpec("scales", [D // 64, pitch], torch.int16),
    ]


@pl.jit
def l2_hc_post(
    sublayer: pl.Tensor[[T_DYN, D], pl.BF16],
    residual: pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16],
    post_mix: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    residual_mix: pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32],
    output: pl.Out[pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16]],
):
    """Validate HC post mapping and residual mixing."""
    sublayer.bind_dynamic(0, T_DYN)
    residual.bind_dynamic(0, T_DYN)
    post_mix.bind_dynamic(0, T_DYN)
    residual_mix.bind_dynamic(0, T_DYN)
    output.bind_dynamic(0, T_DYN)
    pl.system.set_outer_calendar_hash(pl.tensor.dim(sublayer, 0))
    hc_post(sublayer, residual, post_mix, residual_mix, output, D // 2, None, 0)
    return output


def build_l2_hc_post_specs(batch: int = 33, sequence: int = 1):
    """Build BF16-valued residual streams and nonsymmetric mixing coefficients."""
    from golden import TensorSpec

    tokens = batch * sequence
    generator = torch.Generator().manual_seed(7)

    def init_sublayer():
        return torch.randn(tokens, D, generator=generator).bfloat16()

    def init_residual():
        return torch.randn(tokens, HC_MULT, D, generator=generator).bfloat16()

    def init_post_mix():
        return 2 * torch.sigmoid(torch.randn(tokens, HC_MULT, generator=generator))

    def init_residual_mix():
        mix = torch.rand(tokens, HC_MULT, HC_MULT, generator=generator) + HC_EPS
        for _ in range(HC_SINKHORN_ITER):
            mix = mix / (mix.sum(dim=-1, keepdim=True) + HC_EPS)
            mix = mix / (mix.sum(dim=-2, keepdim=True) + HC_EPS)
        return mix

    return [
        TensorSpec("sublayer", [tokens, D], torch.bfloat16, init_value=init_sublayer),
        TensorSpec("residual", [tokens, HC_MULT, D], torch.bfloat16, init_value=init_residual),
        TensorSpec("post_mix", [tokens, HC_MULT], torch.float32, init_value=init_post_mix),
        TensorSpec("residual_mix", [tokens, HC_MULT, HC_MULT], torch.float32, init_value=init_residual_mix),
        TensorSpec("output", [tokens, HC_MULT, D], torch.bfloat16),
    ]


@pl.jit
def l2_hc_head_norm(
    x_hc: pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16],
    pre_mix: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    norm_weight: pl.Tensor[[D], pl.BF16],
    output: pl.Out[pl.Tensor[[T_DYN, D], pl.BF16]],
):
    """Validate the fused final HC collapse and normalization."""
    x_hc.bind_dynamic(0, T_DYN)
    pre_mix.bind_dynamic(0, T_DYN)
    output.bind_dynamic(0, T_DYN)
    pl.system.set_outer_calendar_hash(pl.tensor.dim(x_hc, 0))
    hc_head_norm(x_hc, pre_mix, norm_weight, output, worker_limit=64)
    return output


def build_l2_hc_head_norm_specs(batch: int = 33, sequence: int = 1):
    """Build deterministic inputs and output for HC head normalization."""
    from golden import TensorSpec

    tokens = batch * sequence
    generator = torch.Generator().manual_seed(3)

    def init_x_hc():
        return torch.randn(tokens, HC_MULT, D, generator=generator).bfloat16()

    def init_pre_mix():
        return torch.rand(tokens, HC_MULT, generator=generator)

    return [
        TensorSpec("x_hc", [tokens, HC_MULT, D], torch.bfloat16, init_value=init_x_hc),
        TensorSpec("pre_mix", [tokens, HC_MULT], torch.float32, init_value=init_pre_mix),
        TensorSpec("norm_weight", [D], torch.bfloat16, init_value=lambda: torch.rand(D, generator=generator).bfloat16()),
        TensorSpec("output", [tokens, D], torch.bfloat16),
    ]


@pl.jit
def l2_hc_capture_indexed(
    residual: pl.Tensor[[3, 8, HC_MULT * D], pl.BF16],
    indices: pl.Tensor[[3], pl.INT32],
    captured: pl.InOut[pl.Tensor[[4, 3 * D], pl.BF16]],
):
    pl.system.set_outer_calendar_hash(0)
    for tap in pl.unroll(3):
        hc_capture_indexed(residual[tap], captured, indices, 3, tap * D)
    return captured


def _indexed_capture_specs(_batch, _sequence):
    from golden import TensorSpec

    row = torch.arange(8, dtype=torch.float32)
    stream = torch.arange(HC_MULT, dtype=torch.float32)
    tap = torch.arange(3, dtype=torch.float32)
    residual = tap[:, None, None, None] * 16 + row[None, :, None, None] + stream[None, None, :, None]
    residual = residual.expand(-1, -1, -1, D).reshape(3, 8, HC_MULT * D).bfloat16()
    return [
        TensorSpec("residual", list(residual.shape), torch.bfloat16, init_value=residual),
        TensorSpec("indices", [3], torch.int32, init_value=torch.tensor([5, 1, 7], dtype=torch.int32)),
        TensorSpec("captured", [4, 3 * D], torch.bfloat16, init_value=-64),
    ]


def _golden_indexed_capture(values):
    selected = values["residual"][:, values["indices"].long()].reshape(3, 3, HC_MULT, D)
    values["captured"][:3] = selected.float().mean(dim=2).transpose(0, 1).flatten(1)


def _check_hc_pre_fast_paths(work_dir, prior_traces):
    """Verify the two optimized schedules from this run's device trace."""
    traces = (Path(work_dir) / "dfx_outputs").glob("merged_swimlane_*.json")
    fresh = [(p.stat().st_mtime_ns, p) for p in traces if p.stat().st_mtime_ns != prior_traces.get(p)]
    if not fresh:
        return "No fresh HCPre device trace was captured"
    _, trace = max(fresh)
    events = json.loads(trace.read_text())["traceEvents"]
    names = {e["name"].split("_spmd(", 1)[0] for e in events if e.get("ph") == "X"}
    expected = {"hc_embedding_norm_quant", "_project_cube", "_project_vector"}
    missing = expected - names
    if missing:
        return f"HCPre fast-path dispatch missing: {', '.join(sorted(missing))}"
    print(f"[HC] Verified embedding Norm and chunked Projection dispatch in {trace}", flush=True)
    return None


if __name__ == "__main__":
    import argparse

    from golden import ratio_allclose, run

    parser = argparse.ArgumentParser(description="DeepSeek V4.1 MegaMHC, HC pre, post, and head validation")
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a5"], default="a5")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--sequence", type=int, default=None)
    parser.add_argument("--op", choices=["megamhc", "pre", "post", "head", "capture", "all"], default="all")
    parser.add_argument("--prefill-layer", type=int, choices=[0, 1, 14], help="prefill HC boundary for --op pre")
    parser.add_argument(
        "--expect-fast-paths", action="store_true", help="verify both HCPre fast paths in a device trace",
    )
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--save-data", action="store_true")
    parser.add_argument("--golden-data")
    parser.add_argument("--runtime-dir")
    parser.add_argument("--enable-chip-swimlane", type=int, choices=[1, 2, 3, 4], default=0)
    args = parser.parse_args()
    if args.prefill_layer is not None and args.op != "pre":
        parser.error("--prefill-layer requires --op pre")
    explicit_shape = args.batch is not None or args.sequence is not None
    args.batch = 33 if args.batch is None else args.batch
    args.sequence = 1 if args.sequence is None else args.sequence
    if args.expect_fast_paths:
        rows = args.batch * args.sequence
        half_chunk = CHUNKED_PROJECTION_ROWS // 2
        if args.op != "pre" or args.prefill_layer != 0 or rows < half_chunk or rows % half_chunk:
            parser.error("--expect-fast-paths requires --op pre --prefill-layer 0 and a positive multiple of 2048 rows")
        if args.compile_only:
            parser.error("--expect-fast-paths requires a device run")
        args.enable_chip_swimlane = max(1, args.enable_chip_swimlane)
    if args.op == "all" and (args.golden_data or args.runtime_dir):
        parser.error("replay requires selecting one --op")
    if args.op == "pre" and args.runtime_dir:
        manifest = Path(args.runtime_dir) / "kernel_config.py"
        if not manifest.is_file():
            parser.error(f"missing HCPre runtime manifest: {manifest}")
        identity_kernel = re.search(
            r"""["']name["']\s*:\s*["']hc_embedding_norm_quant(?:__\d+)?["']""", manifest.read_text(),
        )
        if bool(identity_kernel) != (args.prefill_layer == 0):
            parser.error("HCPre runtime artifact and --prefill-layer disagree on identity mix")
    if args.op == "pre" and args.prefill_layer == 0 and args.golden_data:
        mix_file = Path(args.golden_data) / "in" / "incoming_pre_mix.pt"
        if not mix_file.is_file():
            parser.error(f"missing HCPre replay input: {mix_file}")
        incoming = torch.load(mix_file, map_location="cpu", weights_only=True)
        if not isinstance(incoming, torch.Tensor) or incoming.ndim != 2 or incoming.shape[1] != HC_MULT:
            parser.error(f"invalid HCPre replay mix shape: {mix_file}")
        expected = torch.zeros_like(incoming)
        expected[:, 0] = 1
        if not torch.equal(incoming, expected):
            parser.error("--prefill-layer 0 requires identity incoming_pre_mix in every golden replay row")
    cases = [
        ("megamhc", l2_mega_mhc, build_l2_mega_mhc_specs, golden_l2_mega_mhc),
        ("pre", l2_hc_pre, build_l2_hc_pre_specs, golden_l2_hc_pre),
        ("post", l2_hc_post, build_l2_hc_post_specs, golden_l2_hc_post),
        ("head", l2_hc_head_norm, build_l2_hc_head_norm_specs, golden_l2_hc_head_norm),
        ("capture", l2_hc_capture_indexed, _indexed_capture_specs, _golden_indexed_capture),
    ]
    failures = []
    for name, fn, build_specs, golden_fn in cases:
        if args.op == "all" and name == "head":
            print("[HC] head: skipped in default MegaMHC/pre/post suite; use --op head.", flush=True)
            continue
        if args.op != "all" and args.op != name:
            continue
        print(f"[HC] {name}", flush=True)
        if name == "megamhc":
            mix_compare = ratio_allclose(atol=2.5e-5, rtol=5e-3)
            compare_fn = {
                "next_residual": ratio_allclose(atol=5e-4, rtol=8e-3, max_error_ratio=1e-3),
                "next_pre_mix": mix_compare,
                "next_post_mix": mix_compare,
                "next_residual_mix": mix_compare,
                "normalized": ratio_allclose(atol=0.015, rtol=0.015),
                "payload": compare_mega_mhc_payload,
                "scales": compare_mega_mhc_scales,
            }
        elif name == "pre":
            if args.prefill_layer is not None:
                fn = fn.specialize(prefill_layer=args.prefill_layer)
            compare_fn = {
                "pre_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
                "post_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
                "residual_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
            }
            compare_fn["output"] = ratio_allclose(atol=1e-4, rtol=1.0 / 128)
            compare_fn["payload"] = compare_mega_mhc_payload
            compare_fn["scales"] = compare_mega_mhc_scales
        elif name == "post":
            compare_fn = {"output": ratio_allclose(atol=1e-4, rtol=1.0 / 128)}
        elif name == "capture":
            compare_fn = {"captured": ratio_allclose(atol=0, rtol=0)}
        else:
            compare_fn = {"output": ratio_allclose(atol=1e-4, rtol=1.0 / 128)}
        config = {"backend_type": args.backend_type, "execution_mode": args.execution_mode}
        config.update(device_id=args.device, enable_chip_swimlane=args.enable_chip_swimlane)
        shapes = [(args.batch, args.sequence)]
        if name == "head" and not explicit_shape and not args.golden_data and not args.runtime_dir:
            shapes = [(rows, 1) for rows in (8, 9, 33)]
        default_mhc = name == "megamhc" and not explicit_shape and not args.golden_data and not args.runtime_dir
        if default_mhc and not args.compile_only:
            shapes.extend((rows, 1) for rows in (MOE_TOKENS, DRAFT_MHC_ROWS) if rows <= FIXED_HC_ROW_LIMIT)
        for batch, sequence in shapes:
            active_cases = (-1, 16) if default_mhc and batch == args.batch else (-1,)
            for active_rows in active_cases:
                label = f"rows={batch * sequence}" if active_rows < 0 else f"rows={active_rows}/{batch * sequence}"
                print(f"[HC] {name} {label}", flush=True)
                if name == "megamhc":
                    specs = build_specs(batch, sequence, active_rows=active_rows)
                elif name == "pre" and args.prefill_layer is not None:
                    specs = build_specs(batch, sequence, prefill_layer=args.prefill_layer)
                else:
                    specs = build_specs(batch, sequence)
                prior_traces = {}
                if args.expect_fast_paths and args.runtime_dir:
                    traces = (Path(args.runtime_dir) / "dfx_outputs").glob("merged_swimlane_*.json")
                    prior_traces = {trace: trace.stat().st_mtime_ns for trace in traces}
                result = run(
                    a5_default_runtime="host_build_graph",
                    fn=fn,
                    specs=specs,
                    golden_fn=golden_fn,
                    config=config,
                    rtol=1e-3,
                    atol=1e-3,
                    compare_fn=compare_fn,
                    compile_only=args.compile_only,
                    save_data=args.save_data,
                    golden_data=args.golden_data,
                    runtime_dir=args.runtime_dir,
                )
                if not result.passed:
                    failures.append(f"{name}[{label}]: {result.error or 'validation failed'}")
                elif args.expect_fast_paths:
                    failure = _check_hc_pre_fast_paths(result.work_dir, prior_traces)
                    if failure:
                        failures.append(f"{name}[{label}]: {failure}")
                if args.compile_only:
                    break
        if default_mhc:
            print("[HC] mhc_replay", flush=True)
            replay_result = run(
                a5_default_runtime="host_build_graph",
                fn=_validate_mhc_replay,
                specs=_mhc_replay_specs(),
                golden_fn=_golden_mhc_replay,
                config=config,
                rtol=1e-3,
                atol=1e-3,
                compare_fn={
                    **compare_fn,
                    "q_hidden": compare_fn["normalized"],
                    "payload": _compare_replay_quant(compare_mega_mhc_payload),
                    "scales": _compare_replay_quant(compare_mega_mhc_scales),
                },
                compile_only=args.compile_only,
                save_data=args.save_data,
            )
            if not replay_result.passed:
                failures.append(f"mhc_replay {replay_result.error or 'validation failed'}")
            projection_checks = {
                key: compare_fn[key] for key in ("next_residual", "next_pre_mix", "next_post_mix", "next_residual_mix")
            }
            project_cases = [PROJECT_ROWS]
            if not args.compile_only and PROJECT_ROWS < MOE_TOKENS <= BLOCK_SIZE:
                project_cases.append(MOE_TOKENS)
            for rows in project_cases:
                print(f"[HC] mhc_project rows={rows}", flush=True)
                projection = run(
                    a5_default_runtime="host_build_graph",
                    fn=_validate_mhc_project,
                    specs=build_mhc_project_specs(rows),
                    golden_fn=golden_mhc_project,
                    config=config,
                    rtol=1e-3,
                    atol=1e-3,
                    compare_fn=projection_checks,
                    compile_only=args.compile_only,
                    save_data=args.save_data,
                )
                if not projection.passed:
                    failures.append(f"mhc_project[{rows}]: {projection.error or 'validation failed'}")
            moe_active = 16
            print(f"[HC] megamhc_moe rows={moe_active}/{args.batch * args.sequence}", flush=True)
            moe_compare = {
                "next_residual": compare_fn["next_residual"],
                "next_pre_mix": compare_fn["next_pre_mix"],
                "next_post_mix": compare_fn["next_post_mix"],
                "next_residual_mix": compare_fn["next_residual_mix"],
                "normalized": compare_fn["normalized"],
                "moe_workspace": compare_mega_mhc_moe_workspace,
            }
            moe_result = run(
                a5_default_runtime="host_build_graph",
                fn=l2_mega_mhc_moe,
                specs=build_l2_mega_mhc_moe_specs(args.batch, args.sequence, active_rows=moe_active),
                golden_fn=golden_l2_mega_mhc_moe,
                config=config,
                rtol=1e-3,
                atol=1e-3,
                compare_fn=moe_compare,
                compile_only=args.compile_only,
                save_data=args.save_data,
            )
            if not moe_result.passed:
                failures.append(
                    f"megamhc_moe[rows={moe_active}/{args.batch * args.sequence}]: "
                    f"{moe_result.error or 'validation failed'}"
                )
            gate_active = _GATE_ROWS - 1
            print(f"[HC] mhc_gate rows={gate_active}/{_GATE_ROWS}", flush=True)
            gate_result = run(
                a5_default_runtime="host_build_graph",
                fn=_validate_mhc_gate,
                specs=_mhc_gate_specs(gate_active),
                golden_fn=_golden_mhc_gate,
                config=config,
                rtol=1e-3,
                atol=1e-3,
                compare_fn=moe_compare,
                compile_only=args.compile_only,
                save_data=args.save_data,
            )
            if not gate_result.passed:
                failures.append(f"mhc_gate: {gate_result.error or 'validation failed'}")
    if failures:
        raise SystemExit("; ".join(failures))
