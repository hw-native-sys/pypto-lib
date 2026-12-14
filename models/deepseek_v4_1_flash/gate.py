# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""DeepSeek-V4.1 A5 MoE router: BF16 input, MX quantization, projection, and top-k weights."""

import os
from pathlib import Path

import pypto.language as pl
import torch
import torch.nn.functional as F

from config import (
    DECODE_MAX_TOKENS, DSPARK_N_ROUTED_EXPERTS, DSPARK_NUM_EXPERTS_PER_TOK,
    EP_SIZE, FLASH as M, MOE_TOKENS, N_LOCAL_EXPERTS, PREFILL_MAX_TOKENS,
)
from utils import materialize_kernel_source


# model config
T = MOE_TOKENS
D = M.hidden_size
BIAS_DYN = pl.dynamic("GATE_BIAS_DYN")
ROUTE_ROWS_DYN = pl.dynamic("GATE_ROUTE_ROWS")
PAIR_WIDTH_DYN = pl.dynamic("GATE_PAIR_WIDTH")
SCORE_COLUMNS_DYN = pl.dynamic("GATE_SCORE_COLUMNS")
N_EXPERTS = EP_SIZE * N_LOCAL_EXPERTS
TOPK = M.num_experts_per_tok
ROUTE_SCALE = M.routed_scaling_factor

# tiling
GATE_BIAS_ROW_TILE = 32
GATE_T_TILE = 4
GATE_M_TILE = 16
GATE_GENERAL_N_TILE = 32
GATE_DRAFT_COLUMNS = 64
GATE_FALLBACK_N_TILE = 32
GATE_FALLBACK_K_TILE = 128
GATE_FALLBACK_PAD_SCORE = float("-inf")
GATE_SHORT_ROWS = 512
# Cover the configured Decode extent and the documented 64-request, four-query case.
GATE_NATIVE_DECODE_ROWS = (max(DECODE_MAX_TOKENS, 64 * 4) + GATE_M_TILE - 1) // GATE_M_TILE * GATE_M_TILE
GATE_SPLITK_CLUSTERS = 32
GATE_SPLITK_EXPERTS = 384
GATE_NATIVE_SUPPORTED = D == 5120 and ROUTE_SCALE == 1.5
GATE_SPLITK_REPLAY_M_TILE = 96
GATE_SPLITK_PANEL_M_TILE = 64
GATE_SPLITK_REPLAY_128_M_TILE = 128
GATE_SPLITK_M_TILE = 256
GATE_SPLITK_MID_M_TILE = 128
GATE_SPLITK_SHORT_ROWS = 1024
GATE_SPLITK_SHORT_SLICES = 8
GATE_SPLITK_LARGE_SLICES = 2
GATE_PARTIAL_TOKEN_MAJOR = 0
GATE_PARTIAL_STRIDED = 1
TOPK_PAD = 8
SORT_PAD = TOPK_PAD * 2


MEGA_GATE_MAX_SPLITS = 8
MEGA_GATE_SOURCE = Path(__file__).parent / "kernels" / "mega_gate.cpp"
EPLB_GATE_SOURCE = materialize_kernel_source('#define MEGA_GATE_EPLB\n#include "mega_gate.cpp"\n', MEGA_GATE_SOURCE)
_CANN_GATE = Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest"))
EPLB_GATE_INCLUDES = tuple(dict.fromkeys(
    path.resolve()
    for base in (_CANN_GATE / "compiler", _CANN_GATE, _CANN_GATE / (os.uname().machine + "-linux"))
    for relative in ("asc", "asc/include", "asc/include/basic_api", "include")
    for path in (MEGA_GATE_SOURCE.parent, base / relative)
    if path.is_dir()
))


@pl.jit.extern(
    core_type="mixed", aic_source=EPLB_GATE_SOURCE, aiv_source=EPLB_GATE_SOURCE,
    dual_aiv_dispatch=True, include_dirs=EPLB_GATE_INCLUDES,
)
def _mega_gate_eplb(
    x: pl.Tensor,
    gate_w: pl.Tensor,
    gate_bias: pl.Tensor,
    l2p: pl.Tensor,
    replica_count: pl.Tensor,
    scratch: pl.Out[pl.Tensor],
    indices: pl.Out[pl.Tensor],
    weights: pl.Out[pl.Tensor],
    num_tokens: pl.Scalar[pl.INT32],
    table_start: pl.Scalar[pl.INT32],
    replica_seed: pl.Scalar[pl.INT32],
) -> None:
    ...


@pl.jit.inline(auto_scope=False)
def mega_gate_eplb(
    x: pl.Tensor, gate_w: pl.Tensor, bias: pl.Tensor,
    l2p: pl.Tensor, replica_count: pl.Tensor,
    indices: pl.Tensor, weights: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    table_start: pl.Scalar[pl.INT32], replica_seed: pl.Scalar[pl.INT32],
    n_experts: pl.constexpr, capacity: pl.constexpr,
):
    """Project gate scores, select top-k and publish physical expert IDs."""
    stride = ((n_experts + 15) // 16) * 16
    scratch = pl.create_tensor([capacity * MEGA_GATE_MAX_SPLITS * stride], dtype=pl.FP32)
    with pl.spmd(pl.system.available_cluster_count(), sync_start=True, name_hint="mega_gate_eplb"):
        _mega_gate_eplb(
            x, gate_w, bias, l2p, replica_count, scratch, indices, weights,
            num_tokens, table_start, replica_seed,
        )
    return weights


@pl.jit.inline
def gather_routing_bias(
    source: pl.Tensor,
    row_ids: pl.Tensor,
    output: pl.Tensor,
    ready: pl.Scalar[pl.TASK_ID],
    n_experts: pl.constexpr,
    refresh_row_ids: pl.constexpr = False,
):
    """Gather token routing biases or copy one broadcast expert vector."""
    source_rows = pl.tensor.dim(source, 0) // n_experts
    output_rows = pl.tensor.dim(output, 0) // n_experts
    source_matrix = pl.reshape(source, [source_rows, n_experts])
    output_matrix = pl.reshape(output, [output_rows, n_experts])
    if n_experts % 32 == 0:
        tasks = (output_rows + GATE_BIAS_ROW_TILE - 1) // GATE_BIAS_ROW_TILE
        workers = pl.min(tasks, pl.system.available_aiv_count())
        for worker in pl.spmd(workers, name_hint="gate_bias_gather", deps=[ready]):
            if refresh_row_ids:
                if source_rows > 1:
                    pl.system.cacheinvalid()
            for task in pl.range(worker, tasks, workers):
                begin = task * GATE_BIAS_ROW_TILE
                end = pl.min(begin + GATE_BIAS_ROW_TILE, output_rows)
                if source_rows == 1:
                    shared_bias = pl.load(source_matrix, [0, 0], [1, n_experts], target_memory=pl.Mem.Vec)
                    for row in pl.range(begin, end):
                        pl.store(shared_bias, [row, 0], output_matrix)
                else:
                    row_zero = pl.tile.full([1, n_experts], dtype=pl.FP32, value=0.0)
                    for row in pl.range(begin, end):
                        source_row = pl.cast(0, pl.INT32)
                        if source_rows > 1:
                            source_row = pl.read(row_ids, [row])
                        if source_row >= 0 and source_row < source_rows:
                            token_bias = pl.load(source_matrix, [source_row, 0], [1, n_experts], target_memory=pl.Mem.Vec)
                            pl.store(token_bias, [row, 0], output_matrix)
                        else:
                            pl.store(row_zero, [row, 0], output_matrix)
    else:
        workers = pl.min(output_rows, pl.system.available_aiv_count())
        for worker in pl.spmd(workers, name_hint="gate_bias_gather", deps=[ready]):
            if refresh_row_ids:
                if source_rows > 1:
                    pl.system.cacheinvalid()
            for row in pl.range(worker, output_rows, workers):
                source_row = pl.cast(0, pl.INT32)
                if source_rows > 1:
                    source_row = pl.read(row_ids, [row])
                for column in pl.range(0, n_experts, 32):
                    valid_columns = pl.min(32, n_experts - column)
                    if source_row >= 0 and source_row < source_rows:
                        bias_panel = pl.load(source_matrix, [source_row, column], [1, 32], valid_shape=[1, valid_columns])
                        pl.store(bias_panel, [row, column], output_matrix)
                    else:
                        panel_zero = pl.tile.full([1, 32], dtype=pl.FP32, value=0.0)
                        pl.store(pl.set_validshape(panel_zero, 1, valid_columns), [row, column], output_matrix)
    return output


@pl.jit.inline(auto_scope=False)
def _gate_route_prefixes(
    pairs: pl.Tile[[ROUTE_ROWS_DYN, PAIR_WIDTH_DYN], pl.FP32, pl.Mem.Vec],
    lists: pl.constexpr,
):
    """Merge sorted expert lists into one top-k prefix per row."""
    stride = 256
    prefixes = pl.create_tile([GATE_T_TILE, SORT_PAD], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    for local in pl.unroll(GATE_T_TILE):
        first = pl.tile.slice(pairs, [1, SORT_PAD], [local, 0])
        if lists == 1:
            prefix = first
        else:
            second = pl.tile.slice(pairs, [1, SORT_PAD], [local, stride])
            scratch = pl.create_tile([1, SORT_PAD * 3], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            if lists == 2:
                merged = pl.tile.mrgsort(first, second, tmp=scratch)
            else:
                third = pl.tile.slice(pairs, [1, SORT_PAD], [local, 2 * stride])
                merged = pl.tile.mrgsort(first, second, third, tmp=scratch)
            prefix = pl.tile.slice(merged, [1, SORT_PAD], [0, 0])
        prefixes = pl.tile.assemble(prefixes, prefix, [local, 0])
    return prefixes


@pl.jit.inline(auto_scope=False)
def _gate_expert_ids(columns: pl.constexpr):
    first = pl.cast(0, pl.UINT32)
    ids = pl.tile.arange(first, [1, columns], dtype=pl.UINT32)
    storage = pl.create_tile([GATE_T_TILE, columns], dtype=pl.UINT32, target_memory=pl.Mem.Vec)
    return pl.tile.col_expand(storage, ids)


@pl.jit.inline(auto_scope=False)
def _gate_store_routes(
    columns: pl.constexpr,
    prefixes: pl.Tile[[ROUTE_ROWS_DYN, PAIR_WIDTH_DYN], pl.FP32, pl.Mem.Vec],
    scores: pl.Tile[[ROUTE_ROWS_DYN, SCORE_COLUMNS_DYN], pl.FP32, pl.Mem.Vec],
    indices: pl.Tensor,
    weights: pl.Tensor,
    row: pl.Scalar[pl.INDEX],
    valid_rows: pl.Scalar[pl.INDEX],
    topk: pl.constexpr,
):
    """Gather unbiased scores for the selected expert IDs and normalize their weights."""
    pairs = pl.reshape(prefixes, [GATE_T_TILE * SORT_PAD])
    pair_ids = pl.reinterpret_view(pairs, pl.INT32)
    score_flat = pl.reshape(scores, [GATE_T_TILE * columns])
    index_values = pl.create_tile([1, 64], dtype=pl.INT32, target_memory=pl.Mem.Vec)
    weight_values = pl.create_tile([1, 64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    index_values = pl.reshape(index_values, [64])
    weight_values = pl.reshape(weight_values, [64])
    with pl.reg_scope():
        full = pl.reg.active_mask(GATE_T_TILE * TOPK_PAD, lanes=64)
        lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
        token = pl.reg.shift_rights(lane, 3, full)
        low_bits = pl.reg.broadcast(7, lanes=64, dtype=pl.UINT32)
        selected_column = pl.reg.bitwise_and(lane, low_bits, full)
        selected_mask = pl.reg.compares(selected_column, topk, full, predicate="lt")
        pair_offset = pl.reg.muls(token, SORT_PAD, full)
        pair_offset = pl.reg.add(pair_offset, pl.reg.muls(selected_column, 2, full), full)
        pair_offset = pl.reg.adds(pair_offset, 1, full)
        selected = pl.reg.gather(pair_ids, pair_offset, full)
        _indices_written = pl.reg.store(index_values, 0, selected, full)
        score_offset = pl.reg.muls(token, columns, full)
        score_offset = pl.reg.add(score_offset, pl.reg.interpret_cast(selected, dtype=pl.UINT32), full)
        value = pl.reg.gather(score_flat, score_offset, selected_mask)
        zero = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        value = pl.reg.select(selected_mask, value, zero)
        sum_value = value
        for distance in pl.unroll(3):
            bit = pl.reg.broadcast(pl.cast(4 >> distance, pl.UINT32), lanes=64, dtype=pl.UINT32)
            shuffle_index = pl.reg.bitwise_xor(lane, bit, full)
            shuffled = pl.reg.gather_lanes(sum_value, shuffle_index)
            sum_value = pl.reg.add(sum_value, shuffled, full)
        positive_sum = pl.reg.compares(sum_value, 0.0, full, predicate="gt")
        one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
        sum_value = pl.reg.select(positive_sum, sum_value, one)
        value = pl.reg.div(value, sum_value, full)
        value = pl.reg.muls(value, ROUTE_SCALE, full)
        _weights_written = pl.reg.store(weight_values, 0, value, full)
    index_storage = pl.reshape(index_values, [1, 64])
    weight_storage = pl.reshape(weight_values, [1, 64])
    index_prefix = pl.tile.slice(index_storage, [1, GATE_T_TILE * TOPK_PAD], [0, 0])
    weight_prefix = pl.tile.slice(weight_storage, [1, GATE_T_TILE * TOPK_PAD], [0, 0])
    index_rows = pl.reshape(index_prefix, [GATE_T_TILE, TOPK_PAD])
    weight_rows = pl.reshape(weight_prefix, [GATE_T_TILE, TOPK_PAD])
    pl.store(pl.set_validshape(index_rows, valid_rows, topk), [row, 0], indices)
    pl.store(pl.set_validshape(weight_rows, valid_rows, topk), [row, 0], weights)
    return indices, weights


def _sqrt_softplus_reference(logits):
    """Evaluate the score before rounding to FP32."""
    wide = logits.double()
    softplus = wide.clamp(min=0) + torch.log1p(torch.exp(-wide.abs()))
    return softplus.sqrt().float()


def _normalize_gate_weights(scores):
    """Normalize selected scores, with zero weights for a fully underflowed row."""
    total = scores.sum(dim=-1, keepdim=True)
    denominator = torch.where(total > 0, total, 1.0)
    return scores / denominator * ROUTE_SCALE


def _reference_bias(bias, rows, experts):
    bias = bias.float().reshape(-1, experts)
    if 1 < len(bias) < rows:
        return F.pad(bias, (0, 0, 0, rows - len(bias)))
    return bias[:rows]


def golden_gate_reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    correction_bias: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute sqrt-softplus routing, with bias affecting selection only."""
    logits = F.linear(x.float(), weight.to(torch.bfloat16).float()) / M.gate_temperature
    scores = _sqrt_softplus_reference(logits)
    bias = _reference_bias(correction_bias, x.shape[0], weight.shape[0])
    indices = (scores + bias).topk(M.num_experts_per_tok, dim=-1).indices
    weights = _normalize_gate_weights(scores.gather(-1, indices))
    return weights, indices.to(torch.int32)


def prepare_routing_bias(text_bias, vision_bias, image_mask, capacity):
    """Flatten per-layer token biases in encoder input order, padding with text bias."""
    if text_bias.ndim not in (1, 2) or text_bias.shape != vision_bias.shape:
        raise ValueError("text and vision biases must have matching [experts] or [layers, experts] shapes")
    if text_bias.dtype != torch.float32 or vision_bias.dtype != torch.float32:
        raise ValueError("routing biases must have FP32 dtype")
    if text_bias.device.type != "cpu" or vision_bias.device.type != "cpu":
        raise ValueError("routing bias preparation requires CPU weights")
    mask = torch.as_tensor(image_mask, device="cpu")
    if mask.ndim != 1 or mask.dtype != torch.bool:
        raise ValueError("image_mask must be a one-dimensional boolean sequence")
    if type(capacity) is not int or capacity < max(1, mask.numel()):
        raise ValueError("capacity must be a positive integer covering the image mask")
    padded_mask = torch.zeros(capacity, dtype=torch.bool)
    padded_mask[:mask.numel()] = mask
    text = text_bias.reshape(-1, 1, text_bias.shape[-1])
    vision = vision_bias.reshape_as(text)
    return torch.where(padded_mask[None, :, None], vision, text).flatten().contiguous()


def _gate_splitk_abi(
    xg_buf: pl.Tensor, gate_w: pl.Tensor, bias: pl.Tensor,
    partials: pl.Out[pl.Tensor], indices: pl.Out[pl.Tensor], weights: pl.Out[pl.Tensor],
    active_tokens: pl.Scalar[pl.INDEX],
) -> tuple[pl.Tensor, pl.Tensor, pl.Tensor]:
    return partials, indices, weights


def _gate_general_project_abi(
    x: pl.Tensor, gate_w: pl.Tensor, logits: pl.Out[pl.Tensor], active: pl.Scalar[pl.INDEX],
) -> pl.Tensor:
    return logits


def _gate_general_select_abi(
    bias: pl.Tensor, logits: pl.Tensor, indices: pl.Out[pl.Tensor], weights: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INDEX],
) -> tuple[pl.Tensor, pl.Tensor]:
    return indices, weights


def _gate_external(
    name: str, *, mode: str, experts: int = GATE_SPLITK_EXPERTS,
    replay_m_tile: int = GATE_SPLITK_REPLAY_M_TILE,
    topk: int = TOPK,
    core_type: str = "mixed",
):
    """Bind a routing schedule with a compile-time Cube tile layout."""
    source_file = MEGA_GATE_SOURCE.resolve()
    kernels = source_file.parent
    text = f'#define MOE_GATE_MODE {mode}\n'
    if experts != GATE_SPLITK_EXPERTS:
        text += f'#define FUSED_GATE_REPLAY_EXPERTS {experts}\n'
    if replay_m_tile != GATE_SPLITK_REPLAY_M_TILE:
        text += f'#define FUSED_GATE_REPLAY_M_TILE {replay_m_tile}\n'
    if topk != TOPK:
        text += f'#define FUSED_GATE_TOPK {topk}\n'
    text += f'#include "{source_file.name}"\n'
    source = materialize_kernel_source(text, source_file)
    if core_type == "aic":
        kernel = pl.jit.extern(core_type="aic", aic_source=source, include_dirs=(kernels,))(_gate_general_project_abi)
    elif core_type == "aiv":
        kernel = pl.jit.extern(core_type="aiv", aiv_source=source, include_dirs=(kernels,))(_gate_general_select_abi)
    else:
        kernel = pl.jit.extern(
            core_type="mixed", aic_source=source, aiv_source=source,
            dual_aiv_dispatch=mode in ("Mid", "Large"), include_dirs=(kernels,),
        )(_gate_splitk_abi)
    kernel.__name__ = name
    return kernel


_gate_replay_native = _gate_external("_gate_replay_native", mode="Replay")
_gate_replay_128_native = _gate_external(
    "_gate_replay_128_native", mode="Replay", replay_m_tile=GATE_SPLITK_REPLAY_128_M_TILE,
)
_gate_replay_128_top3 = _gate_external(
    "_gate_replay_128_top3", mode="Replay", experts=128,
)
_gate_replay_48_top6 = _gate_external("_gate_replay_48_top6", mode="Replay", experts=48)
_gate_replay_48_panel = _gate_external(
    "_gate_replay_48_panel", mode="Replay", experts=48, replay_m_tile=GATE_SPLITK_PANEL_M_TILE,
)
_gate_replay_96_top6 = _gate_external("_gate_replay_96_top6", mode="Replay", experts=96)
_gate_replay_192_top6 = _gate_external("_gate_replay_192_top6", mode="Replay", experts=192)
_gate_mid_native = _gate_external("_gate_mid_native", mode="Mid")
_gate_large_native = _gate_external("_gate_large_native", mode="Large")
_gate_draft_project = _gate_external(
    "_gate_draft_project", mode="General", experts=GATE_DRAFT_COLUMNS, core_type="aic",
)
_gate_draft_top3 = _gate_external(
    "_gate_draft_top3", mode="General", experts=GATE_DRAFT_COLUMNS, core_type="aiv", topk=DSPARK_NUM_EXPERTS_PER_TOK,
)
_gate_general_project = _gate_external("_gate_general_project", mode="General", core_type="aic")
_gate_general_top6 = _gate_external("_gate_general_top6", mode="General", core_type="aiv")
_gate_general_top3 = _gate_external(
    "_gate_general_top3", mode="General", core_type="aiv", topk=DSPARK_NUM_EXPERTS_PER_TOK,
)


@pl.jit.inline(auto_scope=False)
def _launch_general_gate(
    xg_buf: pl.Tensor,
    gate_w: pl.Tensor,
    bias: pl.Tensor,
    indices: pl.Tensor,
    weights: pl.Tensor,
    active: pl.Scalar[pl.INDEX],
    clusters: pl.Scalar[pl.INDEX],
    aiv_workers: pl.Scalar[pl.INDEX],
    experts: pl.constexpr,
    topk: pl.constexpr,
):
    """Project expert panels and route active rows using the available workers."""
    row_tiles = (active + GATE_M_TILE - 1) // GATE_M_TILE
    column_tiles = (experts + GATE_GENERAL_N_TILE - 1) // GATE_GENERAL_N_TILE
    cube_workers = pl.min(clusters, row_tiles * column_tiles)
    select_tiles = (active + GATE_T_TILE - 1) // GATE_T_TILE
    select_workers = pl.min(aiv_workers, select_tiles)
    if experts <= GATE_DRAFT_COLUMNS and topk == DSPARK_NUM_EXPERTS_PER_TOK:
        draft_logits = pl.create_tensor([row_tiles * GATE_M_TILE, GATE_DRAFT_COLUMNS], dtype=pl.FP32)
        with pl.spmd(cube_workers, name_hint="gate_project_draft"):
            draft_logits = _gate_draft_project(xg_buf, gate_w, draft_logits, active)
        with pl.spmd(select_workers, name_hint="gate_select_draft"):
            indices, weights = _gate_draft_top3(bias, draft_logits, indices, weights, active)
    else:
        logits = pl.create_tensor([row_tiles * GATE_M_TILE, GATE_SPLITK_EXPERTS], dtype=pl.FP32)
        with pl.spmd(cube_workers, name_hint="gate_project_general"):
            logits = _gate_general_project(xg_buf, gate_w, logits, active)
        with pl.spmd(select_workers, name_hint="gate_select_general"):
            if topk == TOPK:
                indices, weights = _gate_general_top6(bias, logits, indices, weights, active)
            else:
                indices, weights = _gate_general_top3(bias, logits, indices, weights, active)
    return weights


@pl.jit.inline(auto_scope=False)
def _launch_compact_replay(
    xg_buf: pl.Tensor,
    gate_w: pl.Tensor,
    bias: pl.Tensor,
    indices: pl.Tensor,
    weights: pl.Tensor,
    active: pl.Scalar[pl.INDEX],
    experts: pl.constexpr,
):
    """Run token-major Split-K with a workspace sized to the live rows."""
    plane_rows = (active + GATE_M_TILE - 1) // GATE_M_TILE * GATE_M_TILE
    plane_rows = pl.min(pl.tensor.dim(xg_buf, 0), plane_rows)
    # Match the native vector score layout while keeping the input expert width.
    padded_experts = (experts + 63) // 64 * 64
    partials = pl.create_tensor([plane_rows, padded_experts * GATE_SPLITK_SHORT_SLICES], dtype=pl.FP32)
    if experts == 48 and active > GATE_SPLITK_REPLAY_M_TILE:
        with pl.spmd(GATE_SPLITK_CLUSTERS, sync_start=True, name_hint="gate_project_select_panel"):
            _gate_replay_48_panel(xg_buf, gate_w, bias, partials, indices, weights, active)
    else:
        with pl.spmd(GATE_SPLITK_CLUSTERS, sync_start=True, name_hint="gate_project_select_splitk"):
            if experts == DSPARK_N_ROUTED_EXPERTS:
                _gate_replay_128_top3(xg_buf, gate_w, bias, partials, indices, weights, active)
            elif experts == 48:
                _gate_replay_48_top6(xg_buf, gate_w, bias, partials, indices, weights, active)
            elif experts == 96:
                _gate_replay_96_top6(xg_buf, gate_w, bias, partials, indices, weights, active)
            elif experts == 192:
                _gate_replay_192_top6(xg_buf, gate_w, bias, partials, indices, weights, active)
            else:
                _gate_replay_native(xg_buf, gate_w, bias, partials, indices, weights, active)
    return weights


@pl.jit.inline(auto_scope=False)
def _gate_partial_shape(
    plane_rows: pl.Scalar[pl.INDEX],
    k_slices: pl.constexpr,
    partial_layout: pl.constexpr,
):
    """Shape the partials workspace for the selected layout."""
    if partial_layout == GATE_PARTIAL_TOKEN_MAJOR:
        partial_rows = plane_rows
        partial_columns = k_slices * GATE_SPLITK_EXPERTS
    else:
        partial_rows = k_slices * plane_rows
        partial_columns = GATE_SPLITK_EXPERTS
    return partial_rows, partial_columns


@pl.jit.inline(auto_scope=False)
def _gate_splitk(
    xg_buf: pl.Tensor,
    gate_w: pl.Tensor,
    bias: pl.Tensor,
    indices: pl.Tensor,
    weights: pl.Tensor,
    active_tokens: pl.Scalar[pl.INDEX],
    capacity: pl.constexpr,
    m_tile: pl.constexpr,
    k_slices: pl.constexpr,
    partial_layout: pl.constexpr,
):
    """Launch the 384-expert Split-K schedule for the selected partial layout."""
    row_tiles = (active_tokens + m_tile - 1) // m_tile
    plane_rows = pl.min(pl.tensor.dim(xg_buf, 0), row_tiles * m_tile)
    if partial_layout == GATE_PARTIAL_TOKEN_MAJOR:
        if m_tile == GATE_SPLITK_REPLAY_128_M_TILE:
            compact_rows = (active_tokens + GATE_M_TILE - 1) // GATE_M_TILE * GATE_M_TILE
            plane_rows = pl.min(plane_rows, compact_rows)
    elif k_slices == GATE_SPLITK_SHORT_SLICES:
        plane_rows = pl.min(capacity, GATE_SPLITK_SHORT_ROWS)

    partial_rows, partial_columns = _gate_partial_shape(plane_rows, k_slices, partial_layout)
    partials = pl.create_tensor([partial_rows, partial_columns], dtype=pl.FP32)
    with pl.spmd(GATE_SPLITK_CLUSTERS, sync_start=True, name_hint="gate_project_select_splitk"):
        if partial_layout == GATE_PARTIAL_TOKEN_MAJOR:
            if m_tile == GATE_SPLITK_REPLAY_128_M_TILE:
                _gate_replay_128_native(xg_buf, gate_w, bias, partials, indices, weights, active_tokens)
            else:
                _gate_replay_native(xg_buf, gate_w, bias, partials, indices, weights, active_tokens)
        elif k_slices == GATE_SPLITK_SHORT_SLICES:
            _gate_mid_native(xg_buf, gate_w, bias, partials, indices, weights, active_tokens)
        else:
            _gate_large_native(xg_buf, gate_w, bias, partials, indices, weights, active_tokens)
    return weights


def _native_replay_m_tile(capacity: int) -> int:
    """Return the workspace row tile for a tuned Replay launch."""
    if capacity <= GATE_SPLITK_REPLAY_M_TILE:
        return GATE_M_TILE
    replay_tile = GATE_SPLITK_REPLAY_M_TILE
    padded_rows = (GATE_SHORT_ROWS + replay_tile - 1) // replay_tile * replay_tile
    if capacity >= padded_rows or capacity % replay_tile == 0:
        return replay_tile
    if capacity % GATE_SPLITK_REPLAY_128_M_TILE == 0:
        return GATE_SPLITK_REPLAY_128_M_TILE
    return 0


@pl.jit.inline(auto_scope=False)
def _gate_prefill_native(
    xg_buf: pl.Tensor,
    gate_w: pl.Tensor,
    bias: pl.Tensor,
    indices: pl.Tensor,
    weights: pl.Tensor,
    active_tokens: pl.Scalar[pl.INDEX],
    capacity: pl.constexpr,
    replay_m_tile: pl.constexpr,
):
    """Schedule the E384 Top6 Gate for Prefill."""
    if active_tokens <= GATE_SHORT_ROWS:
        if replay_m_tile > 0:
            _gate_splitk(
                xg_buf, gate_w, bias, indices, weights, active_tokens, capacity,
                replay_m_tile, GATE_SPLITK_SHORT_SLICES, GATE_PARTIAL_TOKEN_MAJOR,
            )
        else:
            _launch_compact_replay(
                xg_buf, gate_w, bias, indices, weights, active_tokens, GATE_SPLITK_EXPERTS,
            )
    elif active_tokens <= GATE_SPLITK_SHORT_ROWS:
        _gate_splitk(
            xg_buf, gate_w, bias, indices, weights, active_tokens, capacity,
            GATE_SPLITK_MID_M_TILE, GATE_SPLITK_SHORT_SLICES, GATE_PARTIAL_STRIDED,
        )
    else:
        _gate_splitk(
            xg_buf, gate_w, bias, indices, weights, active_tokens, capacity,
            GATE_SPLITK_M_TILE, GATE_SPLITK_LARGE_SLICES, GATE_PARTIAL_STRIDED,
        )
    return weights


@pl.jit.inline(auto_scope=False)
def _gate_fallback_bias(
    gate_bias: pl.Tensor,
    row: pl.Scalar[pl.INDEX],
    columns: pl.constexpr,
    experts: pl.constexpr,
):
    """Broadcast shared bias or load token bias, with zero for missing rows."""
    bias_rows = pl.tensor.dim(gate_bias, 0)
    if bias_rows == 1:
        shared = pl.load(gate_bias, [0, 0], [1, columns], valid_shape=[1, experts], target_memory=pl.Mem.Vec)
        shared = pl.tile.fillpad(shared)
        shared = pl.set_validshape(shared, 1, columns)
        storage = pl.create_tile([GATE_T_TILE, columns], dtype=pl.FP32, target_memory=pl.Mem.Vec)
        expanded = pl.tile.col_expand(storage, shared)
        bias = pl.tile.fillpad(expanded)
    elif row < bias_rows:
        rows = pl.min(GATE_T_TILE, bias_rows - row)
        token_bias = pl.load(
            gate_bias, [row, 0], [GATE_T_TILE, columns], valid_shape=[rows, experts], target_memory=pl.Mem.Vec,
        )
        token_bias = pl.tile.fillpad(token_bias)
        bias = pl.set_validshape(token_bias, GATE_T_TILE, columns)
    else:
        empty = pl.tile.full([GATE_T_TILE, columns], dtype=pl.FP32, value=0.0)
        bias = pl.tile.fillpad(empty)
    return bias


@pl.jit.inline(auto_scope=False)
def _gate_rank_fallback_tile(
    columns: pl.constexpr,
    raw: pl.Tile[[GATE_T_TILE, SCORE_COLUMNS_DYN], pl.FP32, pl.Mem.Vec],
    gate_bias: pl.Tensor,
    row: pl.Scalar[pl.INDEX],
    experts: pl.constexpr,
):
    """Apply router scores and bias, then select each row's strongest experts."""
    bias = _gate_fallback_bias(gate_bias, row, columns, experts)
    bias_flat = pl.reshape(bias, [GATE_T_TILE * columns])
    raw_flat = pl.reshape(raw, [GATE_T_TILE * columns])
    range_tile = _gate_expert_ids(columns)
    expert_ids = pl.reshape(range_tile, [GATE_T_TILE * columns])
    scores = pl.create_tile([GATE_T_TILE * columns], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    biased = pl.create_tile([GATE_T_TILE * columns], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=64)
        zero = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
        pad_score = pl.reg.broadcast(GATE_FALLBACK_PAD_SCORE, lanes=64, dtype=pl.FP32)
        for segment in pl.hardware_loop(GATE_T_TILE * columns // 64):
            logits = pl.reg.load(raw_flat, segment * 64, lanes=64)
            bias_value = pl.reg.load(bias_flat, segment * 64, lanes=64)
            is_positive = pl.reg.compares(logits, 0.0, full, predicate="gt")
            absolute = pl.reg.abs(logits, full)
            half_argument = pl.reg.muls(absolute, -0.5, full)
            half_exp = pl.reg.exp(half_argument, full)
            square = pl.reg.mul(half_exp, half_exp, full)
            t = pl.reg.sub(one, square, full)
            # Evaluate the native Gate polynomial in Horner order.
            polynomial = pl.reg.broadcast(0.000471802573883906, lanes=64, dtype=pl.FP32)
            coefficient = pl.reg.broadcast(-0.0004226923920214176, lanes=64, dtype=pl.FP32)
            polynomial = pl.reg.mula(coefficient, polynomial, t, full)
            coefficient = pl.reg.broadcast(-8.536428504157811e-05, lanes=64, dtype=pl.FP32)
            polynomial = pl.reg.mula(coefficient, polynomial, t, full)
            coefficient = pl.reg.broadcast(0.002192076062783599, lanes=64, dtype=pl.FP32)
            polynomial = pl.reg.mula(coefficient, polynomial, t, full)
            coefficient = pl.reg.broadcast(0.000292900949716568, lanes=64, dtype=pl.FP32)
            polynomial = pl.reg.mula(coefficient, polynomial, t, full)
            coefficient = pl.reg.broadcast(0.004986039828509092, lanes=64, dtype=pl.FP32)
            polynomial = pl.reg.mula(coefficient, polynomial, t, full)
            coefficient = pl.reg.broadcast(0.011144610121846199, lanes=64, dtype=pl.FP32)
            polynomial = pl.reg.mula(coefficient, polynomial, t, full)
            coefficient = pl.reg.broadcast(0.03287079185247421, lanes=64, dtype=pl.FP32)
            polynomial = pl.reg.mula(coefficient, polynomial, t, full)
            coefficient = pl.reg.broadcast(0.11599518358707428, lanes=64, dtype=pl.FP32)
            polynomial = pl.reg.mula(coefficient, polynomial, t, full)
            coefficient = pl.reg.broadcast(0.8325546383857727, lanes=64, dtype=pl.FP32)
            polynomial = pl.reg.mula(coefficient, polynomial, t, full)
            negative = pl.reg.mul(half_exp, polynomial, full)
            relu = pl.reg.maximum(logits, zero, full)
            positive_sq = pl.reg.mula(relu, negative, negative, full)
            positive = pl.reg.sqrt(positive_sq, full)
            score = pl.reg.select(is_positive, positive, negative)
            _scores_written = pl.reg.store(scores, segment * 64, score)
            selection = pl.reg.add(score, bias_value, full)
            expert = pl.reg.load(expert_ids, segment * 64, lanes=64)
            valid = pl.reg.compares(expert, experts, full, predicate="lt")
            selection = pl.reg.select(valid, selection, pad_score)
            _biased_written = pl.reg.store(biased, segment * 64, selection)
    biased = pl.reshape(biased, [GATE_T_TILE, columns])
    sorted32 = pl.tile.sort32(biased, range_tile)
    sorted_flat = pl.reshape(sorted32, [1, GATE_T_TILE * columns * 2])
    sorted_runs = pl.tile.mrgsort(sorted_flat, block_len=64)
    sorted_runs = pl.reshape(sorted_runs, [GATE_T_TILE, columns * 2])
    prefixes = _gate_route_prefixes(sorted_runs, columns // 128)
    return prefixes, pl.reshape(scores, [GATE_T_TILE, columns])


@pl.jit.incore
def _gate_select_fallback_routes(
    raw_scores: pl.Tensor,
    gate_bias: pl.Tensor,
    indices: pl.Out[pl.Tensor],
    weights: pl.Out[pl.Tensor],
    active_tokens: pl.Scalar[pl.INDEX],
    topk: pl.constexpr,
    columns: pl.constexpr,
    experts: pl.constexpr,
):
    """Select routes for the rows assigned to this AIV block."""
    worker = pl.tile.get_block_idx()
    blocks = (active_tokens + GATE_T_TILE - 1) // GATE_T_TILE
    for block in pl.range(worker, blocks, pl.tile.get_block_num()):
        row = block * GATE_T_TILE
        valid_rows = pl.min(GATE_T_TILE, active_tokens - row)
        raw_tile = pl.load(
            raw_scores, [row, 0], [GATE_T_TILE, columns], valid_shape=[valid_rows, experts], target_memory=pl.Mem.Vec,
        )
        raw = pl.tile.fillpad(raw_tile)
        raw = pl.set_validshape(raw, GATE_T_TILE, columns)
        prefixes, scores = _gate_rank_fallback_tile(columns, raw, gate_bias, row, experts)
        _gate_store_routes(columns, prefixes, scores, indices, weights, row, valid_rows, topk)
    return indices, weights


@pl.jit.incore
def _gate_project_fallback_tiles(
    xg_buf: pl.Tensor[[ROUTE_ROWS_DYN, D], pl.BF16],
    gate_w: pl.Tensor[[SCORE_COLUMNS_DYN, D], pl.BF16],
    logits: pl.Out[pl.Tensor],
    active_tokens: pl.Scalar[pl.INDEX],
    experts: pl.constexpr,
):
    """Project one token and expert tile at a time with a full hidden reduction."""
    worker = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    column_tiles = (experts + GATE_FALLBACK_N_TILE - 1) // GATE_FALLBACK_N_TILE
    row_tiles = (active_tokens + GATE_M_TILE - 1) // GATE_M_TILE
    for block in pl.range(worker, row_tiles * column_tiles, workers):
        row = block // column_tiles * GATE_M_TILE
        column = block % column_tiles * GATE_FALLBACK_N_TILE
        rows = pl.min(GATE_M_TILE, active_tokens - row)
        columns = pl.min(GATE_FALLBACK_N_TILE, experts - column)
        accumulator = pl.create_tile([GATE_M_TILE, GATE_FALLBACK_N_TILE], dtype=pl.FP32, target_memory=pl.Mem.Acc)
        for k in pl.pipeline(0, D, GATE_FALLBACK_K_TILE, stage=2):
            left = pl.load(
                xg_buf, [row, k], [GATE_M_TILE, GATE_FALLBACK_K_TILE],
                valid_shape=[rows, GATE_FALLBACK_K_TILE], target_memory=pl.Mem.Mat,
            )
            right = pl.load(
                gate_w, [column, k], [GATE_FALLBACK_N_TILE, GATE_FALLBACK_K_TILE],
                valid_shape=[columns, GATE_FALLBACK_K_TILE], target_memory=pl.Mem.Mat,
            )
            # The score buffer holds complete Cube tiles, including the last token and expert panels.
            left = pl.set_validshape(left, GATE_M_TILE, GATE_FALLBACK_K_TILE)
            right = pl.set_validshape(right, GATE_FALLBACK_N_TILE, GATE_FALLBACK_K_TILE)
            right = pl.tile.transpose_view(right)
            accumulator = pl.tile.matmul_acc(accumulator, left, right, init_cond=k == 0)
        pl.store(accumulator, [row, column], logits)
    return logits


@pl.jit.inline(auto_scope=False)
def _gate_dsl_fallback(
    xg_buf: pl.Tensor,
    gate_w: pl.Tensor,
    bias: pl.Tensor,
    indices: pl.Tensor,
    weights: pl.Tensor,
    active_tokens: pl.Scalar[pl.INDEX],
    experts: pl.constexpr,
    topk: pl.constexpr,
):
    """Route uncommon shapes using one projection and selection schedule."""
    pl.static_assert(0 < experts and experts <= GATE_SPLITK_EXPERTS, "Gate fallback supports 1 to 384 experts")
    pl.static_assert(0 < topk and topk <= TOPK_PAD and topk <= experts, "Invalid Gate fallback top-k")
    row_tiles = (active_tokens + GATE_M_TILE - 1) // GATE_M_TILE
    column_tiles = (experts + GATE_FALLBACK_N_TILE - 1) // GATE_FALLBACK_N_TILE
    logits = pl.create_tensor([row_tiles * GATE_M_TILE, (experts + 127) // 128 * 128], dtype=pl.FP32)
    cube_workers = pl.min(row_tiles * column_tiles, pl.system.available_cluster_count())
    with pl.spmd(cube_workers, name_hint="gate_dsl_fallback_project"):
        logits = _gate_project_fallback_tiles(xg_buf, gate_w, logits, active_tokens, experts)
    select_tiles = (active_tokens + GATE_T_TILE - 1) // GATE_T_TILE
    aiv_workers = pl.min(select_tiles, pl.system.available_aiv_count())
    with pl.spmd(aiv_workers, name_hint="gate_dsl_fallback_select"):
        indices, weights = _gate_select_fallback_routes(
            logits, bias, indices, weights, active_tokens, topk, (experts + 127) // 128 * 128, experts,
        )
    return weights


@pl.jit.inline
def mega_gate(
    xg_buf: pl.Tensor,
    gate_w: pl.Tensor,
    gate_bias: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    indices: pl.Tensor,
    weights: pl.Tensor,
    n_experts: pl.constexpr,
    topk: pl.constexpr,
    capacity: pl.constexpr,
    fused_prefill: pl.constexpr,
):
    """Write routes for active rows."""
    bias = pl.reshape(gate_bias, [pl.tensor.dim(gate_bias, 0) // n_experts, n_experts])
    row_limit = pl.min(capacity, pl.tensor.dim(xg_buf, 0))
    active_tokens = pl.max(0, pl.min(pl.cast(num_tokens, pl.INDEX), row_limit))
    target_gate = n_experts == GATE_SPLITK_EXPERTS and topk == TOPK
    draft_gate = n_experts == DSPARK_N_ROUTED_EXPERTS and topk == DSPARK_NUM_EXPERTS_PER_TOK
    # EP64-, EP32-, and EP16-equivalent Decode on physical EP8.
    reduced_decode_gate = topk == TOPK and (n_experts == 48 or n_experts == 96 or n_experts == 192)
    aligned_capacity = capacity % GATE_M_TILE == 0
    native_prefill = fused_prefill and target_gate and capacity <= PREFILL_MAX_TOKENS
    native_decode = (
        not fused_prefill and (target_gate or draft_gate or reduced_decode_gate)
        and capacity <= GATE_NATIVE_DECODE_ROWS
    )
    supported_topk = topk == TOPK or topk == DSPARK_NUM_EXPERTS_PER_TOK
    pl.static_assert(0 < n_experts and n_experts <= GATE_SPLITK_EXPERTS, "Gate supports 1 to 384 experts")
    pl.static_assert(0 < topk and topk <= TOPK_PAD and topk <= n_experts, "Invalid Gate top-k")
    if active_tokens > 0:
        if GATE_NATIVE_SUPPORTED and supported_topk:
            clusters = pl.system.available_cluster_count()
            aiv_workers = pl.system.available_aiv_count()
            workers = pl.min(clusters, aiv_workers)
            has_replay_grid = aligned_capacity and workers >= GATE_SPLITK_CLUSTERS
            if native_prefill and has_replay_grid and aiv_workers >= 2 * GATE_SPLITK_CLUSTERS:
                _gate_prefill_native(
                    xg_buf, gate_w, bias, indices, weights, active_tokens,
                    capacity, _native_replay_m_tile(capacity),
                )
            elif native_decode and has_replay_grid and pl.tensor.dim(bias, 0) == 1:
                _launch_compact_replay(
                    xg_buf, gate_w, bias, indices, weights, active_tokens, n_experts,
                )
            else:
                _launch_general_gate(
                    xg_buf, gate_w, bias, indices, weights, active_tokens, clusters, aiv_workers, n_experts, topk,
                )
        else:
            _gate_dsl_fallback(xg_buf, gate_w, bias, indices, weights, active_tokens, n_experts, topk)
    return weights


# Standalone Gate validation
T_PAD = ((T + GATE_M_TILE - 1) // GATE_M_TILE) * GATE_M_TILE
QUANT_TILE = 256
QUANT_TASK_TILE = QUANT_TILE
assert D % QUANT_TASK_TILE == 0
MX_GROUP = 32
MX_SCALE_GROUPS = D // MX_GROUP
QUANT_WORKER_TILE = 24 if T > 80 else 64


@pl.jit.incore
def _gate_quant_vf(
    x: pl.Tensor,
    payload: pl.Out[pl.Tensor],
    scales: pl.Out[pl.Tensor],
) -> tuple[pl.Tensor, pl.Tensor]:
    """Quantize normalized input into group-32 FP8 and MX_A_ZZ scale bytes."""
    rows = pl.tensor.dim(x, 0)
    width = pl.tensor.dim(x, 1)
    chunks = width // QUANT_TILE
    worker = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    iterations = ((rows // GATE_M_TILE) * chunks + workers - 1 - worker) // workers
    for iteration in pl.range(iterations):
        block = worker + iteration * workers
        row = block // chunks * GATE_M_TILE
        column = block % chunks * QUANT_TILE
        source = pl.load(x, [row, column], [GATE_M_TILE, QUANT_TILE], target_memory=pl.Mem.Vec)
        source = pl.reshape(source, [GATE_M_TILE * QUANT_TILE])
        quantized = pl.create_tile([GATE_M_TILE * QUANT_TILE], dtype=pl.INT8, target_memory=pl.Mem.Vec)
        scale_pairs = pl.create_tile([128], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
        with pl.reg_scope(auto_sync=False):
            full = pl.reg.full_mask(lanes=64)
            lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
            first_group = pl.reg.broadcast(0, lanes=64, dtype=pl.UINT32)
            second_group = pl.reg.broadcast(32, lanes=64, dtype=pl.UINT32)
            one_pair = pl.reg.active_mask(1, lanes=128)
            floor = pl.reg.broadcast(1e-4, lanes=64, dtype=pl.FP32)
            lower = pl.reg.broadcast(-448.0, lanes=64, dtype=pl.FP32)
            upper = pl.reg.broadcast(448.0, lanes=64, dtype=pl.FP32)
            bit16 = pl.reg.broadcast(16, lanes=64, dtype=pl.UINT32)
            bit8 = pl.reg.broadcast(8, lanes=64, dtype=pl.UINT32)
            bit4 = pl.reg.broadcast(4, lanes=64, dtype=pl.UINT32)
            bit2 = pl.reg.broadcast(2, lanes=64, dtype=pl.UINT32)
            bit1 = pl.reg.broadcast(1, lanes=64, dtype=pl.UINT32)
            index16 = pl.reg.bitwise_xor(lane, bit16, full)
            index8 = pl.reg.bitwise_xor(lane, bit8, full)
            index4 = pl.reg.bitwise_xor(lane, bit4, full)
            index2 = pl.reg.bitwise_xor(lane, bit2, full)
            index1 = pl.reg.bitwise_xor(lane, bit1, full)
            for local in pl.hardware_loop(GATE_M_TILE):
                for segment in pl.hardware_loop(QUANT_TILE // 64):
                    offset = local * QUANT_TILE + segment * 64
                    raw = pl.reg.load(source, offset, lanes=64)
                    value = pl.reg.convert(raw, dtype=pl.FP32)
                    maximum = pl.reg.abs(value, full)
                    shuffled = pl.reg.gather_lanes(maximum, index16)
                    maximum = pl.reg.maximum(maximum, shuffled, full)
                    shuffled = pl.reg.gather_lanes(maximum, index8)
                    maximum = pl.reg.maximum(maximum, shuffled, full)
                    shuffled = pl.reg.gather_lanes(maximum, index4)
                    maximum = pl.reg.maximum(maximum, shuffled, full)
                    shuffled = pl.reg.gather_lanes(maximum, index2)
                    maximum = pl.reg.maximum(maximum, shuffled, full)
                    shuffled = pl.reg.gather_lanes(maximum, index1)
                    maximum = pl.reg.maximum(maximum, shuffled, full)
                    maximum = pl.reg.maximum(maximum, floor, full)
                    maximum = pl.reg.muls(maximum, 1.0 / 448.0, full)
                    bits = pl.reg.interpret_cast(maximum, dtype=pl.INT32)
                    exponent = pl.reg.adds(bits, 8388607, full)
                    exponent = pl.reg.shift_rights(exponent, 23, full)
                    divisor_bits = pl.reg.shift_lefts(exponent, 23, full)
                    divisor = pl.reg.interpret_cast(divisor_bits, dtype=pl.FP32)
                    value = pl.reg.div(value, divisor, full)
                    value = pl.reg.maximum(value, lower, full)
                    value = pl.reg.minimum(value, upper, full)
                    value = pl.reg.convert(value, dtype=pl.FP8E4M3FN, rounding="R", saturate=False)
                    payload_bytes = pl.reg.interpret_cast(value, dtype=pl.INT8)
                    _payload_written = pl.reg.store(quantized, offset, payload_bytes, full)
                    even_code = pl.reg.gather_lanes(exponent, first_group)
                    odd_code = pl.reg.gather_lanes(exponent, second_group)
                    odd_code = pl.reg.shift_lefts(odd_code, 8, full)
                    pair = pl.reg.bitwise_or(even_code, odd_code, full)
                    pair_position = segment * GATE_M_TILE + local
                    pair_halves = pl.reg.interpret_cast(pair, dtype=pl.UINT16)
                    scalar_pair = pl.reg.reduce_max(pair_halves, one_pair)
                    _scale_written = pl.reg.store(scale_pairs, pair_position, scalar_pair)
            # Complete the vector loads and stores at the VF boundary.
            pl.reg.mem_bar("VV_ALL")
        quantized = pl.reshape(quantized, [GATE_M_TILE, QUANT_TILE])
        quantized = pl.reinterpret_view(quantized, pl.FP8E4M3FN)
        pl.store(quantized, [row, column], payload)
        scale_pairs = pl.reshape(scale_pairs, [1, 128])
        scale_prefix = pl.tile.slice(scale_pairs, [1, GATE_M_TILE * (QUANT_TILE // 64)], [0, 0])
        scale_prefix = pl.reinterpret_view(scale_prefix, pl.UINT8)
        packed = pl.reinterpret_view(scale_prefix, pl.FP8E8M0)
        scale_column = row * (width // MX_GROUP) + (column // MX_GROUP) * GATE_M_TILE
        pl.store(packed, [0, scale_column], scales)
        pl.system.barrier(pipe=pl.PipeType.ALL)
    return payload, scales


@pl.jit.inline
def quantize_expert_input(
    xg_buf: pl.Tensor[[T_PAD, D], pl.BF16],
    x_norm_mx: pl.Tensor[[T_PAD, D], pl.FP8E4M3FN],
    x_norm_scale: pl.Tensor[[1, T_PAD * MX_SCALE_GROUPS], pl.FP8E8M0],
):
    # Keep the quantization view static when the router binds its row dimension.
    quant_input = pl.reshape(xg_buf, [T_PAD, D])
    with pl.spmd(pl.min((T_PAD // GATE_M_TILE) * (D // QUANT_TASK_TILE), QUANT_WORKER_TILE), name_hint="x_norm_mx_quant"):
        x_norm_mx, x_norm_scale = _gate_quant_vf(quant_input, x_norm_mx, x_norm_scale)
    return x_norm_mx, x_norm_scale


@pl.jit.inline
def gate(
    xg_buf: pl.Tensor[[T_PAD, D], pl.BF16],
    gate_w: pl.Tensor,
    gate_bias: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    x_norm_mx: pl.Tensor[[T_PAD, D], pl.FP8E4M3FN],
    x_norm_scale: pl.Tensor[[1, T_PAD * MX_SCALE_GROUPS], pl.FP8E8M0],
    indices: pl.Tensor,
    weights: pl.Tensor,
    n_experts: pl.constexpr = N_EXPERTS,
    topk: pl.constexpr = TOPK,
):
    quantize_expert_input(xg_buf, x_norm_mx, x_norm_scale)
    return mega_gate(xg_buf, gate_w, gate_bias, num_tokens, indices, weights, n_experts, topk, T, False)


_FALLBACK_VALIDATION_EXPERTS = 96


@pl.jit
def l2_gate(
    x_normed: pl.Tensor[[T_PAD, D], pl.BF16],
    gate_w: pl.Tensor[[N_EXPERTS, D], pl.BF16],
    gate_bias: pl.Tensor[[BIAS_DYN], pl.FP32],
    num_tokens: pl.Scalar[pl.INT32],
    x_norm_mx: pl.Out[pl.Tensor[[T_PAD, D], pl.FP8E4M3FN]],
    x_norm_scale: pl.Out[pl.Tensor[[1, T_PAD * MX_SCALE_GROUPS], pl.FP8E8M0]],
    indices: pl.Out[pl.Tensor[[T, TOPK], pl.INT32]],
    weights: pl.Out[pl.Tensor[[T, TOPK], pl.FP32]],
):
    gate_bias.bind_dynamic(0, BIAS_DYN)
    gate(
        x_normed, gate_w, gate_bias,
        num_tokens,
        x_norm_mx, x_norm_scale, indices, weights, n_experts=N_EXPERTS, topk=TOPK,
    )
    return x_norm_mx, x_norm_scale, indices, weights


@pl.jit
def _fallback_gate_validation(
    x_normed: pl.Tensor[[T_PAD, D], pl.BF16],
    gate_w: pl.Tensor[[_FALLBACK_VALIDATION_EXPERTS, D], pl.BF16],
    gate_bias: pl.Tensor[[BIAS_DYN], pl.FP32],
    num_tokens: pl.Scalar[pl.INT32],
    x_norm_mx: pl.Out[pl.Tensor[[T_PAD, D], pl.FP8E4M3FN]],
    x_norm_scale: pl.Out[pl.Tensor[[1, T_PAD * MX_SCALE_GROUPS], pl.FP8E8M0]],
    indices: pl.Out[pl.Tensor[[T, TOPK], pl.INT32]],
    weights: pl.Out[pl.Tensor[[T, TOPK], pl.FP32]],
):
    gate_bias.bind_dynamic(0, BIAS_DYN)
    quantize_expert_input(x_normed, x_norm_mx, x_norm_scale)
    bias_rows = pl.tensor.dim(gate_bias, 0) // _FALLBACK_VALIDATION_EXPERTS
    bias = pl.reshape(gate_bias, [bias_rows, _FALLBACK_VALIDATION_EXPERTS])
    active = pl.max(0, pl.min(pl.cast(num_tokens, pl.INDEX), T))
    if active > 0:
        _gate_dsl_fallback(x_normed, gate_w, bias, indices, weights, active, _FALLBACK_VALIDATION_EXPERTS, TOPK)
    return x_norm_mx, x_norm_scale, indices, weights


_PREFILL_FALLBACK_VALIDATION_CAPACITY = PREFILL_MAX_TOKENS + GATE_M_TILE
_PREFILL_VALIDATION_EXPERTS = M.n_routed_experts
_DECODE_FALLBACK_VALIDATION_CAPACITY = 192


def _make_route_validation(capacity, experts, topk, *, fused_prefill, dsl_fallback=False):
    @pl.jit
    def route_validation(
        x_normed: pl.Tensor[[capacity, D], pl.BF16],
        gate_w: pl.Tensor[[experts, D], pl.BF16],
        gate_bias: pl.Tensor[[BIAS_DYN], pl.FP32],
        num_tokens: pl.Scalar[pl.INT32],
        indices: pl.InOut[pl.Tensor[[capacity, topk], pl.INT32]],
        weights: pl.InOut[pl.Tensor[[capacity, topk], pl.FP32]],
    ):
        gate_bias.bind_dynamic(0, BIAS_DYN)
        if dsl_fallback:
            bias = pl.reshape(gate_bias, [pl.tensor.dim(gate_bias, 0) // experts, experts])
            active_tokens = pl.max(0, pl.min(pl.cast(num_tokens, pl.INDEX), capacity))
            if active_tokens > 0:
                _gate_dsl_fallback(x_normed, gate_w, bias, indices, weights, active_tokens, experts, topk)
        else:
            mega_gate(
                x_normed, gate_w, gate_bias, num_tokens, indices, weights,
                experts, topk, capacity, fused_prefill,
            )
        return indices, weights

    return route_validation


def _golden_gate_scores(tensors, num_tokens):
    """Recompute the host router scores from the immutable gate inputs."""
    import torch

    x_norm = tensors["x_normed"][:num_tokens].cpu().to(torch.bfloat16).float()

    gate_w = tensors["gate_w"].cpu().to(torch.bfloat16).float()
    gate_bias = tensors["gate_bias"].cpu().float()
    logits = x_norm @ gate_w.T
    scores = _sqrt_softplus_reference(logits)
    biased = scores + _reference_bias(gate_bias, num_tokens, gate_w.shape[0])
    return x_norm, scores, biased


def _golden_gate_routes(scores, biased, topk):
    indices = torch.argsort(-biased, dim=-1, stable=True)[:, :topk]
    topk_vals = torch.gather(scores, dim=-1, index=indices)
    weights = _normalize_gate_weights(topk_vals)
    return indices.to(torch.int32), weights


def golden_gate_normalized_core(tensors):
    """Reference routing from normalized BF16 input for active rows."""
    from quant import quantize_mxfp8_upward_e8m0, pack_mx_a_scale

    num_tokens = max(0, min(T, int(tensors.get("num_tokens", T))))
    x_norm, scores, biased = _golden_gate_scores(tensors, num_tokens)
    x_norm_padded = torch.zeros(T_PAD, D, dtype=torch.float32)
    x_norm_padded[:num_tokens] = x_norm
    x_norm_mx, codes = quantize_mxfp8_upward_e8m0(x_norm_padded)
    x_norm_scale = pack_mx_a_scale(codes)
    e8m0 = getattr(torch, "float8_e8m0fnu", None)
    if e8m0 is not None:
        x_norm_scale = x_norm_scale.contiguous().view(e8m0)

    tensors["x_norm_mx"].copy_(x_norm_mx)
    tensors["x_norm_scale"].copy_(x_norm_scale.reshape(1, -1))
    indices, weights = _golden_gate_routes(scores, biased, tensors["indices"].shape[-1])
    tensors["indices"][:num_tokens] = indices
    tensors["weights"][:num_tokens] = weights


def _golden_active_routes(tensors):
    num_tokens = int(tensors["num_tokens"])
    _, scores, biased = _golden_gate_scores(tensors, num_tokens)
    indices, weights = _golden_gate_routes(scores, biased, tensors["indices"].shape[-1])
    tensors["indices"][:num_tokens] = indices
    tensors["weights"][:num_tokens] = weights


def _route_specs(num_tokens, capacity, experts, topk, *, token_bias, score_extremes=False, short_bias=False):
    from golden import ScalarSpec, TensorSpec

    bias_rows = capacity if token_bias else 1
    if short_bias:
        bias_rows = num_tokens // 2 + 1

    def activation():
        if score_extremes:
            value = torch.zeros(capacity, D, dtype=torch.bfloat16)
            value[0, :4096] = 1
            value[1, 4096:4098] = 1
            value[2, 4098] = 1
            value[3, 4099] = 1
            return value
        return torch.randn(capacity, D)

    def gate_weights():
        if score_extremes:
            logits = torch.full((experts,), -22.0)
            logits[:7] = torch.tensor([-16.5, -16.25, -15.5, -15, -14.5, -14, -13.5])
            value = torch.zeros(experts, D, dtype=torch.bfloat16)
            value[:, :4096] = logits[:, None] / 4096
            value[:, 4096] = -22
            value[1:3, 4096] = -6
            value[1, 4097] = -2.0 ** -18
            value[3:8, 4096] = torch.arange(-1, -6, -1)
            value[:, 4098] = -120
            value[:, 4099] = -240
            return value
        return torch.randn(experts, D) / D ** 0.5

    def routing_bias():
        if score_extremes:
            bias = torch.zeros(bias_rows, experts)
            bias[:, 0] = 1e-5
            return bias.flatten()
        if token_bias:
            routes = torch.arange(bias_rows * topk).reshape(bias_rows, topk) % experts
        else:
            routes = torch.arange(topk).reshape(1, topk) * (experts // topk)
        # Keep every real score negative when the native expert panel has padding.
        base = 10.0 if experts % 64 == 0 else -32.0
        scores = (base + 4.0 * torch.arange(topk)).expand(bias_rows, topk)
        return torch.full((bias_rows, experts), base - 20.0).scatter_(1, routes, scores).flatten()

    return [
        TensorSpec("x_normed", [capacity, D], torch.bfloat16, init_value=activation),
        TensorSpec("gate_w", [experts, D], torch.bfloat16, init_value=gate_weights),
        TensorSpec("gate_bias", [bias_rows * experts], torch.float32, init_value=routing_bias),
        ScalarSpec("num_tokens", torch.int32, num_tokens, compile_runtime=True),
        TensorSpec("indices", [capacity, topk], torch.int32, init_value=-1),
        TensorSpec("weights", [capacity, topk], torch.float32, init_value=-1.0),
    ]


# The equivalent EP64 draft has two logical experts per rank and one extra slot.
_EPLB_VALIDATION_CAPACITY = 192
_EPLB_VALIDATION_EXPERTS = DSPARK_N_ROUTED_EXPERTS // 8
_EPLB_VALIDATION_SEED = (1 << 31) - 1 - 1024


@pl.jit
def _eplb_gate_validation(
    x_normed: pl.Tensor[[_EPLB_VALIDATION_CAPACITY, D], pl.BF16],
    gate_w: pl.Tensor[[_EPLB_VALIDATION_EXPERTS, D], pl.BF16],
    gate_bias: pl.Tensor[[_EPLB_VALIDATION_EXPERTS], pl.FP32],
    num_tokens: pl.Scalar[pl.INT32],
    l2p: pl.Tensor[[2 * _EPLB_VALIDATION_EXPERTS, 8], pl.INT32],
    replica_count: pl.Tensor[[2 * _EPLB_VALIDATION_EXPERTS], pl.INT32],
    indices: pl.InOut[pl.Tensor[[_EPLB_VALIDATION_CAPACITY, DSPARK_NUM_EXPERTS_PER_TOK], pl.INT32]],
    weights: pl.InOut[pl.Tensor[[_EPLB_VALIDATION_CAPACITY, DSPARK_NUM_EXPERTS_PER_TOK], pl.FP32]],
):
    """Use the second bank and a seed beyond the range of exact FP32 integers."""
    bias = pl.reshape(gate_bias, [1, _EPLB_VALIDATION_EXPERTS])
    table_start = pl.cast(_EPLB_VALIDATION_EXPERTS, pl.INT32)
    seed = pl.cast(_EPLB_VALIDATION_SEED, pl.INT32)
    mega_gate_eplb(
        x_normed, gate_w, bias, l2p, replica_count, indices, weights,
        num_tokens, table_start, seed, _EPLB_VALIDATION_EXPERTS, _EPLB_VALIDATION_CAPACITY,
    )
    return indices, weights


def _golden_eplb_gate(tensors):
    tensors["indices"].zero_()
    tensors["weights"].zero_()
    _golden_active_routes(tensors)
    active = int(tensors["num_tokens"])
    logical = tensors["indices"][:active].long() + _EPLB_VALIDATION_EXPERTS
    seed = torch.arange(active)[:, None] + 3 * torch.arange(DSPARK_NUM_EXPERTS_PER_TOK) + _EPLB_VALIDATION_SEED
    replica = seed % tensors["replica_count"][logical]
    tensors["indices"][:active] = tensors["l2p"][logical, replica]


def _eplb_gate_specs(num_tokens):
    from golden import TensorSpec

    experts = _EPLB_VALIDATION_EXPERTS
    slots = experts // 8 + 1
    logical = torch.arange(experts, dtype=torch.int32)
    mapping = torch.full((experts, 8), -1, dtype=torch.int32)
    mapping[:, 0] = logical % 8 * slots + logical // 8
    # The shared bias selects experts 0, 5 and 10. Spread the eight spare
    # slots over the first two so the modulo uses divisors 7, 3 and 1.
    mapping[0, 1:7] = torch.arange(1, 7) * slots + slots - 1
    mapping[5, 1:3] = torch.tensor([0, 7]) * slots + slots - 1
    counts = torch.ones(experts, dtype=torch.int32)
    counts[0], counts[5] = 7, 3
    specs = _route_specs(
        num_tokens, _EPLB_VALIDATION_CAPACITY, experts, DSPARK_NUM_EXPERTS_PER_TOK, token_bias=False,
    )
    return [
        *specs[:-2],
        TensorSpec("l2p", [2 * experts, 8], torch.int32, init_value=torch.cat((torch.full_like(mapping, -1), mapping))),
        TensorSpec("replica_count", [2 * experts], torch.int32, init_value=torch.cat((torch.ones_like(counts), counts))),
        *specs[-2:],
    ]


def build_tensor_specs(num_tokens=T, *, token_bias=False, experts=N_EXPERTS):
    import torch
    from golden import ScalarSpec, TensorSpec

    def init_x_normed():
        from rmsnorm import golden_rms_norm

        value = golden_rms_norm(torch.randn(T_PAD, D).to(torch.bfloat16), torch.ones(D))
        value[max(0, min(T, num_tokens)):] = 0
        return value

    def init_gate_w():
        return torch.randn(experts, D) / D ** 0.5

    def init_gate_bias():
        if not token_bias:
            return torch.randn(experts) * 0.1
        bias = torch.full((T_PAD, experts), -10.0)
        for row in range(T_PAD):
            selected = (torch.arange(TOPK) + row * TOPK) % experts
            bias[row, selected] = 10.0
        return bias.flatten()

    # PyTorch CPU has incomplete float8 support for zeros/fill; initialise through
    # a uint8 carrier and view it as FP8 so the harness does not fail before NPU
    # compilation.
    def init_fp8(shape):
        return torch.zeros(shape, dtype=torch.uint8).view(torch.float8_e4m3fn)

    def init_e8m0(shape):
        e8m0 = getattr(torch, "float8_e8m0fnu", None)
        if e8m0 is None:
            return torch.zeros(shape, dtype=torch.uint8)
        return torch.zeros(shape, dtype=torch.uint8).view(e8m0)

    return [
        TensorSpec("x_normed", [T_PAD, D], torch.bfloat16, init_value=init_x_normed),
        TensorSpec("gate_w", [experts, D], torch.bfloat16, init_value=init_gate_w),
        TensorSpec("gate_bias", [T_PAD * experts if token_bias else experts], torch.float32, init_value=init_gate_bias),
        ScalarSpec("num_tokens", torch.int32, num_tokens, compile_runtime=True),
        TensorSpec("x_norm_mx", [T_PAD, D], torch.float8_e4m3fn, init_value=lambda: init_fp8((T_PAD, D))),
        TensorSpec("x_norm_scale", [1, T_PAD * MX_SCALE_GROUPS], getattr(torch, "float8_e8m0fnu", torch.uint8), init_value=lambda: init_e8m0((1, T_PAD * MX_SCALE_GROUPS))),
        TensorSpec("indices", [T, TOPK], torch.int32),
        TensorSpec("weights", [T, TOPK], torch.float32),
    ]


def gate_indices_compare(
    *,
    exact=False,
    exact_rows=None,
    check_inactive=False,
    score_atol=1e-4,
    score_rtol=2e-5,
    max_show=10,
):
    """Compare active expert IDs exactly or with a top-k score tolerance.

    ``topk_pair_compare`` cannot stand in for this: it adjudicates an index
    swap by checking whether the paired *weights* field stays locally
    monotonic, but selection is driven by the biased score
    (``scores + gate_bias``), not by the unbiased ``weights`` the device
    reports. Only the host-recomputed biased score tells us whether a swapped
    pair is a genuine tie at the top-k cutoff.
    """
    import torch

    def cmp(
        actual,
        expected,
        *,
        actual_outputs,
        expected_outputs,
        inputs,
        rtol,
        atol,
    ):
        del actual_outputs, expected_outputs, rtol, atol
        if actual.shape != expected.shape:
            return False, (
                f"    index shape mismatch: {tuple(actual.shape)} vs "
                f"{tuple(expected.shape)}"
            )

        active_tokens = max(0, min(actual.shape[0], int(inputs["num_tokens"])))
        if check_inactive and not torch.equal(actual[active_tokens:], expected[active_tokens:]):
            return False, "    inactive expert IDs differ from the initial output"
        if exact and exact_rows is not None:
            active_tokens = min(active_tokens, exact_rows)
        actual = actual[:active_tokens].cpu()
        expected = expected[:active_tokens].cpu()
        if exact:
            return torch.equal(actual, expected), "    active expert IDs differ from the reference"
        if actual.numel() == 0:
            return True, ""

        actual = actual.to(torch.int64)
        expected = expected.to(torch.int64)
        experts = inputs["gate_w"].shape[0]
        invalid = (actual < 0) | (actual >= experts)
        if invalid.any().item():
            bad = invalid.nonzero(as_tuple=False)
            lines = [
                f"    score route contains {bad.shape[0]} out-of-range id(s); "
                f"valid range is [0, {experts})"
            ]
            for row, pos in bad[:max_show].tolist():
                lines.append(f"      [{row},{pos}] actual={int(actual[row, pos])}")
            return False, "\n".join(lines)

        sorted_ids = torch.sort(actual, dim=-1).values
        duplicate = sorted_ids[:, 1:] == sorted_ids[:, :-1]
        if duplicate.any().item():
            rows = duplicate.any(dim=-1).nonzero(as_tuple=False).flatten()
            lines = [f"    score route contains duplicate ids in {rows.numel()} row(s)"]
            for row in rows[:max_show].tolist():
                lines.append(f"      row {row}: ids={actual[row].tolist()}")
            return False, "\n".join(lines)

        _, scores, biased = _golden_gate_scores(inputs, active_tokens)
        if not torch.isfinite(biased).all().item():
            return False, "    CPU router reference contains NaN or Inf"

        score_error = score_atol + score_rtol * scores.abs()
        actual_biased = torch.gather(biased, dim=-1, index=actual)
        actual_error = torch.gather(score_error, dim=-1, index=actual)
        selected_mask = torch.zeros_like(biased, dtype=torch.bool)
        selected_mask.scatter_(dim=-1, index=actual, value=True)
        omitted_lower = (biased - score_error).masked_fill(
            selected_mask,
            float("-inf"),
        )
        best_omitted_lower, best_omitted_id = omitted_lower.max(dim=-1, keepdim=True)
        selected_upper = actual_biased + actual_error
        selected_floor_upper, selected_floor_pos = selected_upper.min(
            dim=-1,
            keepdim=True,
        )
        omitted_better = best_omitted_lower > selected_floor_upper

        # Top-k denotes an expert set, not an order: device sort may differ from
        # CPU stable sort on near-equal scores, but combine pairs (expert_id,
        # weight), so an identical set must not be reported as a mismatch.
        actual_set = torch.sort(actual, dim=-1).values
        expected_set = torch.sort(expected, dim=-1).values
        set_mismatch = actual_set != expected_set
        if not omitted_better.any().item() and not set_mismatch.any().item():
            return True, ""

        lines = [
            "    score route exceeds the calibrated FP32 top-k ambiguity band "
            f"(score_atol={score_atol:g}, score_rtol={score_rtol:g})"
        ]
        bad_rows = omitted_better.nonzero(as_tuple=False)[:max_show, 0].tolist()
        set_rows = set_mismatch.any(dim=-1).nonzero(as_tuple=False)[:max_show, 0].tolist()
        diagnostic_rows = sorted(set(bad_rows + set_rows))
        cpu_topk = torch.argsort(-biased, dim=-1, stable=True)[:, :actual.shape[1]]
        for row in diagnostic_rows[:max_show]:
            actual_ids = actual[row].tolist()
            cpu_ids = cpu_topk[row].tolist()
            actual_scores = [float(biased[row, i]) for i in actual_ids]
            cpu_scores = [float(biased[row, i]) for i in cpu_ids]
            lines.append(
                f"      diagnostic row {row}: device_ids={actual_ids} "
                f"device_scores={[round(v, 7) for v in actual_scores]} "
                f"cpu_ids={cpu_ids} cpu_scores={[round(v, 7) for v in cpu_scores]}"
            )
        for row in bad_rows:
            omitted_id = int(best_omitted_id[row, 0])
            selected_pos = int(selected_floor_pos[row, 0])
            selected_id = int(actual[row, selected_pos])
            regret = float(biased[row, omitted_id] - biased[row, selected_id])
            budget = float(score_error[row, omitted_id] + actual_error[row, selected_pos])
            lines.append(
                f"      row {row}: omitted id={omitted_id} beats selected "
                f"id={selected_id}; raw_regret={regret:.8g} budget={budget:.8g}"
            )
        shown = len(bad_rows)
        remaining = max_show - shown
        if remaining:
            for row in set_rows[:remaining]:
                lines.append(
                    f"      row {row} selected expert set differs: "
                    f"device={actual[row].tolist()} cpu={expected[row].tolist()}"
                )
        return False, "\n".join(lines)

    cmp.__name__ = f"gate_indices_compare(exact={exact},score_atol={score_atol},score_rtol={score_rtol})"
    return cmp


def mxfp8_activation_value_compare(actual, expected, *, actual_outputs, expected_outputs, **kwargs):
    """Compare MXFP8 activations by dequantised value, not by non-unique bytes.

    quant_mx may scale the payload and the E8M0 scale by the same power of two
    while keeping the dequantised value identical, so the V4.1 gate cannot reuse
    the V4 dual-bitwise comparison.
    """
    import torch

    from quant import decode_e8m0, unpack_mx_a_scale

    def decode(outputs, payload_name):
        payload = outputs[payload_name].cpu().float()
        scale_bytes = outputs["x_norm_scale"].cpu().contiguous().view(torch.uint8)
        scale = unpack_mx_a_scale(scale_bytes.reshape(T_PAD, MX_SCALE_GROUPS))
        scale = decode_e8m0(scale).repeat_interleave(MX_GROUP, dim=-1)
        return payload * scale

    actual_value = decode(actual_outputs, "x_norm_mx")
    expected_value = decode(expected_outputs, "x_norm_mx")
    from golden import ratio_allclose

    check = ratio_allclose(atol=2e-3, rtol=2e-3, max_error_ratio=0.0, max_show=8)
    return check(
        actual_value, expected_value, actual_outputs=actual_outputs, expected_outputs=expected_outputs, **kwargs,
    )


def _route_weights_compare(actual, expected, *, inputs, check_inactive=False, **kwargs):
    from golden import ratio_allclose

    active_tokens = max(0, min(actual.shape[0], int(inputs["num_tokens"])))
    if check_inactive and not torch.equal(actual[active_tokens:], expected[active_tokens:]):
        return False, "    inactive route weights differ from the initial output"
    compare = ratio_allclose(max_error_ratio=0.0, valid_rows=active_tokens)
    return compare(actual, expected, inputs=inputs, **kwargs)


if __name__ == "__main__":
    import argparse
    from functools import partial

    import torch
    from golden.runner import run

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a5"], default="a5")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--num-tokens", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--token-bias", action="store_true")
    parser.add_argument("--enable-chip-swimlane", type=int, nargs="?", const=1, default=0, choices=range(5))
    parser.add_argument("--dump-passes", action="store_true", default=False)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--runtime-dir", type=str, default=None)
    parser.add_argument("--save-data", action="store_true")
    parser.add_argument("--golden-data", type=str, default=None)
    args = parser.parse_args()
    if args.execution_mode:
        parser.error("Gate RegScope kernels require A5 device execution; simulation is unsupported")
    if args.num_tokens is None and (args.runtime_dir or args.save_data or args.golden_data):
        parser.error("--num-tokens is required when saving or replaying a case")
    run_config = dict(
        dump_passes=args.dump_passes,
        backend_type=args.backend_type,
        execution_mode=args.execution_mode,
        device_id=args.device,
        enable_chip_swimlane=args.enable_chip_swimlane,
    )
    counts = [args.num_tokens] if args.num_tokens is not None else [0, 1, T - 1, T]
    if args.compile_only:
        counts = [T if args.num_tokens is None else args.num_tokens]
    cases = [(n, N_EXPERTS, args.token_bias, l2_gate) for n in counts]
    if args.num_tokens is None:
        cases.append((min(72, T), _FALLBACK_VALIDATION_EXPERTS, True, _fallback_gate_validation))
    for active_count, experts, token_bias, entry in cases:
        torch.manual_seed(args.seed)
        print(f"Gate validation: num_tokens={active_count}, experts={experts}", flush=True)

        result = run(
            a5_default_runtime="host_build_graph",
            fn=entry,
            specs=build_tensor_specs(num_tokens=active_count, token_bias=token_bias, experts=experts),
            golden_fn=golden_gate_normalized_core,
            compile_only=args.compile_only,
            runtime_dir=args.runtime_dir,
            save_data=args.save_data,
            golden_data=args.golden_data,
            config=run_config,
            rtol=1e-3,
            atol=1e-3,
            compare_fn={
                # payload/scale may use a different but equivalent E8M0 representation, so
                # compare dequantised values.
                "x_norm_mx": mxfp8_activation_value_compare,
                # The scale is already covered by the combined payload/scale comparator and
                # must not be compared bitwise on its own.
                "x_norm_scale": mxfp8_activation_value_compare,
                "indices": gate_indices_compare(),
                "weights": _route_weights_compare,
            },
        )
        if not result.passed:
            if result.error:
                print(result.error)
            raise SystemExit(1)

    if args.num_tokens is None:
        inout_weights_compare = partial(_route_weights_compare, check_inactive=True)
        decode_capacity = _DECODE_FALLBACK_VALIDATION_CAPACITY
        # Experts, TopK, active rows, per-token bias, extreme scores, forced DSL.
        decode_cases = [
            (_PREFILL_VALIDATION_EXPERTS, TOPK, decode_capacity - 1, True, False, False),
            (DSPARK_N_ROUTED_EXPERTS, DSPARK_NUM_EXPERTS_PER_TOK, 17, False, False, False),
            (160, TOPK, 41, False, False, False),
            (16, DSPARK_NUM_EXPERTS_PER_TOK, decode_capacity, False, False, False),
        ]
        if not args.compile_only:
            decode_cases.extend([
                (DSPARK_N_ROUTED_EXPERTS, DSPARK_NUM_EXPERTS_PER_TOK, GATE_SPLITK_REPLAY_M_TILE + 1, False, False, False),
                (48, TOPK, 32, False, False, False),
                (48, TOPK, GATE_SPLITK_REPLAY_M_TILE, False, False, False),
                (48, TOPK, GATE_SPLITK_REPLAY_M_TILE + 1, False, False, False),
                (48, TOPK, decode_capacity - 1, False, False, False),
                (16, DSPARK_NUM_EXPERTS_PER_TOK, 4, False, True, False),
                (32, DSPARK_NUM_EXPERTS_PER_TOK, 17, True, False, False),
                (64, DSPARK_NUM_EXPERTS_PER_TOK, decode_capacity - 1, False, False, False),
                (_PREFILL_VALIDATION_EXPERTS, TOPK, 4, False, True, False),
                (_PREFILL_VALIDATION_EXPERTS, TOPK, 4, True, True, False),
                (_PREFILL_VALIDATION_EXPERTS, TOPK, 4, True, True, True),
            ])
        decode_runtimes = {}
        for experts, topk, active_count, token_bias, score_extremes, dsl_fallback in decode_cases:
            torch.manual_seed(args.seed)
            bias_mode = "per-token" if token_bias else "shared"
            # Expert scores can tie at the cutoff in the final two active rows of the extremes case.
            index_compare = gate_indices_compare(
                exact=score_extremes or not token_bias, exact_rows=2 if score_extremes else None, check_inactive=True,
            )
            print(
                f"Decode Gate validation: num_tokens={active_count}, capacity={decode_capacity}, "
                f"experts={experts}, topk={topk}, bias={bias_mode}, score_extremes={score_extremes}, "
                f"dsl_fallback={dsl_fallback}",
                flush=True,
            )
            runtime_key = (experts, topk, dsl_fallback)
            result = run(
                a5_default_runtime="host_build_graph",
                fn=_make_route_validation(decode_capacity, experts, topk, fused_prefill=False, dsl_fallback=dsl_fallback),
                specs=_route_specs(
                    active_count, decode_capacity, experts, topk, token_bias=token_bias, score_extremes=score_extremes,
                ),
                golden_fn=_golden_active_routes,
                compile_only=args.compile_only,
                runtime_dir=decode_runtimes.get(runtime_key),
                config=run_config,
                rtol=1e-3,
                atol=0.0 if score_extremes else 1e-3,
                compare_fn={
                    "indices": index_compare,
                    "weights": inout_weights_compare,
                },
            )
            if not result.passed:
                if result.error:
                    print(result.error)
                raise SystemExit(1)
            decode_runtimes[runtime_key] = str(result.work_dir)

        torch.manual_seed(args.seed)
        result = run(
            a5_default_runtime="host_build_graph",
            fn=_eplb_gate_validation,
            specs=_eplb_gate_specs(_EPLB_VALIDATION_CAPACITY - 1),
            golden_fn=_golden_eplb_gate,
            compile_only=args.compile_only,
            config=run_config,
            rtol=1e-3,
            atol=1e-3,
        )
        if not result.passed:
            raise SystemExit(result.error or 1)

        prefill_counts = [280] if args.compile_only else [280, 512, 513, PREFILL_MAX_TOKENS - 1, PREFILL_MAX_TOKENS]
        prefill_cases = [(PREFILL_MAX_TOKENS, active, "per-token") for active in prefill_counts]
        if not args.compile_only:
            prefill_cases.append((PREFILL_MAX_TOKENS, GATE_SPLITK_SHORT_ROWS + 1, "shared"))
            prefill_cases.append((_PREFILL_FALLBACK_VALIDATION_CAPACITY, PREFILL_MAX_TOKENS + 1, "per-token"))
            # Replay, Mid and Large each encounter partial and missing bias tiles.
            for active in (280, GATE_SHORT_ROWS + 1, GATE_SPLITK_SHORT_ROWS + 1):
                prefill_cases.append((PREFILL_MAX_TOKENS, active, "short"))
        prefill_runtimes = {}
        for capacity, active_count, bias_mode in prefill_cases:
            torch.manual_seed(args.seed)
            token_bias = bias_mode != "shared"
            print(
                f"Prefill Gate validation: num_tokens={active_count}, "
                f"capacity={capacity}, experts={_PREFILL_VALIDATION_EXPERTS}, bias={bias_mode}",
                flush=True,
            )
            result = run(
                a5_default_runtime="host_build_graph",
                fn=_make_route_validation(
                    capacity, _PREFILL_VALIDATION_EXPERTS, TOPK, fused_prefill=True,
                    dsl_fallback=capacity > PREFILL_MAX_TOKENS,
                ),
                specs=_route_specs(
                    active_count, capacity, _PREFILL_VALIDATION_EXPERTS, TOPK,
                    token_bias=token_bias, short_bias=bias_mode == "short",
                ),
                golden_fn=_golden_active_routes,
                compile_only=args.compile_only,
                runtime_dir=prefill_runtimes.get(capacity),
                config=run_config,
                rtol=1e-3,
                atol=1e-3,
                compare_fn={
                    "indices": gate_indices_compare(exact=not token_bias, check_inactive=True),
                    "weights": inout_weights_compare,
                },
            )
            if not result.passed:
                if result.error:
                    print(result.error)
                raise SystemExit(1)
            prefill_runtimes[capacity] = str(result.work_dir)
