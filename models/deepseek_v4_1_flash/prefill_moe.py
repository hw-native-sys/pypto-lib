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
"""DeepSeek-V4.1 prefill MoE with local token rows and HC."""

import argparse
import math
import subprocess
import sys
import torch
import pypto.language as pl
import pypto.language.distributed as pld
from pypto.ir import DistributedConfig

import config


def _parse_int_option(flag, default):
    for index, argument in enumerate(sys.argv):
        if argument == flag and index + 1 < len(sys.argv):
            return int(sys.argv[index + 1])
        if argument.startswith(flag + "="):
            return int(argument.split("=", 1)[1])
    return default


if __name__ == "__main__":
    VALIDATION_TOKENS = _parse_int_option("--tokens", 48)
    if not 1 <= VALIDATION_TOKENS <= config.PREFILL_MAX_TOKENS:
        raise ValueError(f"--tokens must be in [1, {config.PREFILL_MAX_TOKENS}]")
    config.set_moe_tokens((VALIDATION_TOKENS + 15) // 16 * 16)
else:
    VALIDATION_TOKENS = config.MOE_TOKENS
_requested_experts = _parse_int_option("--experts-per-rank", None)
_model_local_experts = config.FLASH.n_routed_experts // config.EP_SIZE
_default_experts = 12 if __name__ == "__main__" else _model_local_experts
N_LOCAL_EXPERTS = _default_experts if _requested_experts is None else _requested_experts
if N_LOCAL_EXPERTS <= 0 or not config.FLASH.num_experts_per_tok <= config.EP_SIZE * N_LOCAL_EXPERTS <= 384:
    raise ValueError("--experts-per-rank must give between TopK and 384 total routed experts")


from config import FLASH as M
from config import CP_SIZE, EP_SIZE, SUPPORTED_EP_SIZES, T_DYN
from config import MOE_TOKENS
from mega_moe import (
    MX_PACKED_LANE_COLS, MX_W1_PACKED_ROWS, MX_W2_PACKED_ROWS, MX_W3_PACKED_ROWS,
    MEGAMOE_INCLUDES, MEGAMOE_SOURCE, forward_routed_weight_spec, workspace_layout,
)
from gate import (
    GATE_LARGE_BIG_CAPACITY, GATE_SPLITK_CLUSTERS, GATE_SPLITK_EXPERTS,
    GATE_SPLITK_LARGE_M_TILE, GATE_SPLITK_WIDE_M_TILE, mega_gate, prepare_routing_bias,
)
from kernel_source import materialize_kernel_source
from hc import (
    MHC_INCLUDES, MHC_SOURCE, build_stacked_hc_specs, golden_hc_norm, golden_mega_mhc, mega_mhc_moe,
)


BIAS_DYN = pl.dynamic("PREFILL_MOE_BIAS_DYN")


# model config
D = M.hidden_size
HC_MULT = M.hc_mult
HC_DIM = M.hc_dim
MIX_HC = M.mix_hc
N_EXPERTS = EP_SIZE * N_LOCAL_EXPERTS
TOPK = M.num_experts_per_tok
MOE_INTER = M.moe_intermediate_size
MX_GROUP = M.weight_block_size[0]


MOE_WORKSPACE_BYTES, MOE_INPUT_PAYLOAD_OFFSET, MOE_INPUT_SCALE_OFFSET = workspace_layout(
    EP_SIZE, N_LOCAL_EXPERTS, MOE_TOKENS, TOPK, D, MOE_INTER, input_rows=VALIDATION_TOKENS,
)


@pl.jit.inline(auto_scope=False)
def local_active_rows(count: pl.Scalar[pl.INT32], cp_rank: pl.Scalar[pl.INT32]):
    """Count the live rows in this CP rank's head and mirrored tail."""
    chunk = (count + 2 * CP_SIZE - 1) // (2 * CP_SIZE)
    head = pl.max(0, pl.min(chunk, count - cp_rank * chunk))
    tail = pl.max(0, pl.min(chunk, count - (2 * CP_SIZE - 1 - cp_rank) * chunk))
    return pl.cast(head + tail, pl.INT32)


@pl.jit.inline(auto_scope=False)
def stage_moe_rows(counts: pl.Tensor, stage: pl.constexpr):
    """Use a common live-row bound for each stage, including EP peers with no input."""
    limit = pl.cast(0, pl.INT32)
    for peer in pl.range(EP_SIZE):
        rows = pl.read(counts, [peer, stage])
        if CP_SIZE > 1:
            rows = local_active_rows(rows, pl.cast(peer % CP_SIZE, pl.INT32))
        limit = pl.max(limit, rows)
    return limit


def _megamoe_abi(
    indices: pl.Tensor, x: pl.Tensor, weights: pl.Tensor,
    w1: pl.Tensor, w1_scale: pl.Tensor, w3: pl.Tensor, w3_scale: pl.Tensor,
    w2: pl.Tensor, w2_scale: pl.Tensor,
    shared_w1: pl.Tensor, shared_w1_scale: pl.Tensor,
    shared_w3: pl.Tensor, shared_w3_scale: pl.Tensor,
    shared_w2: pl.Tensor, shared_w2_scale: pl.Tensor,
    workspace: pl.InOut[pld.DistributedTensor], output: pl.Out[pl.Tensor],
    active_tokens: pl.Scalar[pl.INT32],
    prepared_rows: pl.Scalar[pl.INDEX],
    source_row: pl.Scalar[pl.INDEX],
) -> None:
    ...


def _prefill_extern(name, *, skip_tail_zero):
    """Use the Prefill pipeline for both output contracts."""
    text = f'#define MOE_PREFILL_ROWS {MOE_TOKENS}\n'
    if skip_tail_zero:
        text += '#define MOE_SKIP_OUTPUT_TAIL_ZERO 1\n'
    source = materialize_kernel_source(text + '#include "megamoe.cpp"\n', MEGAMOE_SOURCE)
    kernel = pl.jit.extern(
        core_type="mixed", aic_source=source, aiv_source=source,
        dual_aiv_dispatch=True, include_dirs=MEGAMOE_INCLUDES,
    )(_megamoe_abi)
    kernel.__name__ = name
    return kernel


_megamoe_prefill = _prefill_extern("_megamoe_prefill", skip_tail_zero=False)
_megamoe_notail = _prefill_extern("_megamoe_notail", skip_tail_zero=True)


@pl.jit.inline(auto_scope=False)
def prefill_megamoe(
    indices: pl.Tensor, normalized: pl.Tensor, weights: pl.Tensor, output: pl.Tensor,
    routed_w1: pl.Tensor, routed_w1_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
    routed_w2: pl.Tensor, routed_w2_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
    routed_w3: pl.Tensor, routed_w3_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
    shared_w1: pl.Tensor, shared_w1_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
    shared_w2: pl.Tensor, shared_w2_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
    shared_w3: pl.Tensor, shared_w3_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
    moe_workspace: pld.DistributedTensor, num_tokens: pl.Scalar[pl.INT32],
    prev_ready: pl.Scalar[pl.TASK_ID],
    ep_rows: pl.Scalar[pl.INT32], skip_tail_zero: pl.constexpr,
):
    """Launch native MegaMoE on a prepared Prefill chunk."""
    # Use the EP-wide bound so locally idle peers follow the same communication schedule.
    prepared_rows = pl.cast(pl.min(ep_rows, pl.tensor.dim(indices, 0)), pl.INDEX)
    # The workspace InOut dependency orders expert reads after MegaMHC.
    clusters = pl.system.available_cluster_count()
    if skip_tail_zero:
        with pl.spmd(clusters, sync_start=True, name_hint="megamoe", deps=[prev_ready]) as ready:
            _megamoe_notail(
                indices, normalized, weights,
                routed_w1, routed_w1_scale, routed_w3, routed_w3_scale, routed_w2, routed_w2_scale,
                shared_w1, shared_w1_scale, shared_w3, shared_w3_scale, shared_w2, shared_w2_scale,
                moe_workspace, output, num_tokens, prepared_rows, 0,
            )
    else:
        with pl.spmd(clusters, sync_start=True, name_hint="megamoe", deps=[prev_ready]) as ready:
            _megamoe_prefill(
                indices, normalized, weights,
                routed_w1, routed_w1_scale, routed_w3, routed_w3_scale, routed_w2, routed_w2_scale,
                shared_w1, shared_w1_scale, shared_w3, shared_w3_scale, shared_w2, shared_w2_scale,
                moe_workspace, output, num_tokens, prepared_rows, 0,
            )
    return ready


# The full chunk has two equal halves, each covering whole Gate waves.
_GATE_TILE = GATE_SPLITK_WIDE_M_TILE if MOE_TOKENS >= GATE_LARGE_BIG_CAPACITY else GATE_SPLITK_LARGE_M_TILE
_GATE_WAVE = _GATE_TILE * (GATE_SPLITK_CLUSTERS // 4)
_FFN_GATE_SOURCE = materialize_kernel_source(
    f'#define MHC_FIXED_ROWS {MOE_TOKENS}\n#define MHC_PREFILL_GATE\n'
    f'#define FUSED_GATE_TOKEN_TILE {_GATE_TILE}\n#include "mhc.cpp"\n',
    MHC_SOURCE, MHC_SOURCE.parent / "mega_gate.cpp",
)


@pl.jit.extern(
    core_type="mixed", aic_source=_FFN_GATE_SOURCE, aiv_source=_FFN_GATE_SOURCE,
    dual_aiv_dispatch=True, include_dirs=MHC_INCLUDES,
)
def _prefill_mhc_gate(
    previous: pl.Tensor, residual: pl.Tensor, pre_mix: pl.Tensor,
    post_mix: pl.Tensor, residual_mix: pl.Tensor, function: pl.Tensor,
    scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor,
    gate_weight: pl.Tensor, gate_bias: pl.Tensor,
    moe_workspace: pl.InOut[pl.Tensor],
    next_residual: pl.Out[pl.Tensor], next_pre_mix: pl.Out[pl.Tensor],
    next_post_mix: pl.Out[pl.Tensor], next_residual_mix: pl.Out[pl.Tensor],
    normalized: pl.Out[pl.Tensor], workspace: pl.Out[pl.Tensor],
    partials: pl.Out[pl.Tensor], indices: pl.Out[pl.Tensor], weights: pl.Out[pl.Tensor],
    payload_offset: pl.Scalar[pl.INT64], scale_offset: pl.Scalar[pl.INT64], moe_input: pl.Scalar[pl.INT64],
):
    ...


@pl.jit.inline(auto_scope=False)
def _mhc_gate_group(
    previous: pl.Tensor, residual: pl.Tensor, pre_mix: pl.Tensor,
    post_mix: pl.Tensor, residual_mix: pl.Tensor, function: pl.Tensor,
    scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor,
    gate_weight: pl.Tensor, bias: pl.Tensor,
    next_residual: pl.Out[pl.Tensor], next_pre_mix: pl.Out[pl.Tensor],
    next_post_mix: pl.Out[pl.Tensor], next_residual_mix: pl.Out[pl.Tensor],
    normalized: pl.Out[pl.Tensor], indices: pl.Out[pl.Tensor], weights: pl.Out[pl.Tensor],
    moe_workspace: pl.InOut[pl.Tensor], payload_offset: pl.constexpr, scale_offset: pl.constexpr,
):
    """Start the first Gate wave once the first half of the normalized rows is ready."""
    work = pl.create_tensor([MOE_TOKENS * 8 * (MIX_HC + 2)], dtype=pl.FP32)
    partials = pl.create_tensor([MOE_TOKENS * 2, GATE_SPLITK_EXPERTS], dtype=pl.FP32)
    with pl.spmd(GATE_SPLITK_CLUSTERS, sync_start=True, name_hint="prefill_mhc_gate"):
        _prefill_mhc_gate(
            previous, residual, pre_mix, post_mix, residual_mix, function, scale, base, norm_weight,
            gate_weight, bias, moe_workspace, next_residual, next_pre_mix,
            next_post_mix, next_residual_mix, normalized, work, partials, indices, weights,
            payload_offset, scale_offset, 1,
        )


@pl.jit.inline(auto_scope=False)
def prefill_moe(
    previous: pl.Tensor, residual: pl.Tensor, pre_mix: pl.Tensor,
    post_mix: pl.Tensor, residual_mix: pl.Tensor, function: pl.Tensor,
    scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor,
    next_residual: pl.Tensor, next_pre_mix: pl.Tensor, next_post_mix: pl.Tensor, next_residual_mix: pl.Tensor,
    gate_weight: pl.Tensor, correction_bias: pl.Tensor,
    routed_w1: pl.Tensor, routed_w1_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
    routed_w2: pl.Tensor, routed_w2_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
    routed_w3: pl.Tensor, routed_w3_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
    shared_w1: pl.Tensor, shared_w1_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
    shared_w2: pl.Tensor, shared_w2_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
    shared_w3: pl.Tensor, shared_w3_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
    output: pl.Tensor,
    moe_workspace: pld.DistributedTensor, num_tokens: pl.Scalar[pl.INT32],
    ep_rows: pl.Scalar[pl.INT32], prev_ready: pl.Scalar[pl.TASK_ID],
    payload_offset: pl.constexpr, scale_offset: pl.constexpr,
    capacity: pl.constexpr, local_experts: pl.constexpr,
    active_prefix_only: pl.constexpr,
):
    """Normalize the local chunk and issue one MegaMoE on every participating rank."""
    ffn_rows = pl.tensor.dim(previous, 0)
    normalized = pl.create_tensor([ffn_rows, D], dtype=pl.BF16)
    fused_eligible = (
        local_experts * EP_SIZE == GATE_SPLITK_EXPERTS and capacity == MOE_TOKENS
        and MOE_TOKENS % (2 * _GATE_WAVE) == 0
    )
    join_gate = (
        fused_eligible and num_tokens == MOE_TOKENS and ffn_rows == MOE_TOKENS
        and pl.tensor.dim(output, 0) == MOE_TOKENS and pl.tensor.dim(residual, 0) >= MOE_TOKENS
        and pl.system.available_cluster_count() == GATE_SPLITK_CLUSTERS
        and pl.system.available_aiv_count() >= 2 * GATE_SPLITK_CLUSTERS
        and ep_rows > 0
    )
    if not join_gate:
        if active_prefix_only:
            active_mhc_rows = pl.min(num_tokens, ffn_rows)
            if active_mhc_rows > 0:
                mega_mhc_moe(
                    previous[:active_mhc_rows, :], residual, pre_mix, post_mix, residual_mix,
                    function, scale, base, norm_weight,
                    next_residual, next_pre_mix, next_post_mix, next_residual_mix,
                    normalized, moe_workspace, payload_offset, scale_offset,
                )
        else:
            mega_mhc_moe(
                previous, residual, pre_mix, post_mix, residual_mix, function, scale, base, norm_weight,
                next_residual, next_pre_mix, next_post_mix, next_residual_mix,
                normalized, moe_workspace, payload_offset, scale_offset,
            )

    ready = pl.system.task_invalid()
    # Locally idle ranks still serve remote experts.
    if ep_rows > 0:
        with pl.scope():
            rows = pl.min(capacity, pl.min(ffn_rows, pl.tensor.dim(output, 0)))
            active = pl.max(0, pl.min(rows, num_tokens))
            indices = pl.create_tensor([MOE_TOKENS, TOPK], dtype=pl.INT32)
            weights = pl.create_tensor([MOE_TOKENS, TOPK], dtype=pl.FP32)
            if rows == MOE_TOKENS:
                if join_gate:
                    bias_rows = pl.tensor.dim(correction_bias, 0) // GATE_SPLITK_EXPERTS
                    bias = pl.reshape(correction_bias, [bias_rows, GATE_SPLITK_EXPERTS])
                    _mhc_gate_group(
                        previous, residual, pre_mix, post_mix, residual_mix, function, scale, base, norm_weight,
                        gate_weight, bias, next_residual, next_pre_mix, next_post_mix, next_residual_mix,
                        normalized, indices, weights, moe_workspace, payload_offset, scale_offset,
                    )
                else:
                    mega_gate(
                        normalized, gate_weight, correction_bias, active, indices, weights,
                        n_experts=EP_SIZE * local_experts, topk=TOPK, capacity=MOE_TOKENS,
                        fused_prefill=True, max_token=MOE_TOKENS,
                    )
                ready = prefill_megamoe(
                    indices, normalized, weights, output,
                    routed_w1, routed_w1_scale, routed_w2, routed_w2_scale, routed_w3, routed_w3_scale,
                    shared_w1, shared_w1_scale, shared_w2, shared_w2_scale, shared_w3, shared_w3_scale,
                    moe_workspace, active, prev_ready,
                    ep_rows=ep_rows, skip_tail_zero=active_prefix_only,
                )
            else:
                # Pad a short CP chunk to the physical Gate and MegaMoE extent.
                padded_input = pl.create_tensor([MOE_TOKENS, D], dtype=pl.BF16)
                padded_output = pl.create_tensor([MOE_TOKENS, D], dtype=pl.BF16)
                with pl.spmd(32, name_hint="prefill_moe_tail_input"):
                    worker = pl.tile.get_block_idx()
                    for row in pl.range(worker, MOE_TOKENS, 32):
                        if row < rows:
                            padded_input[row:row + 1, :] = normalized[row:row + 1, :]
                        else:
                            padded_input[row:row + 1, :] = pl.full([1, D], dtype=pl.BF16, value=0.0)
                mega_gate(
                    padded_input, gate_weight, correction_bias, active, indices, weights,
                    n_experts=EP_SIZE * local_experts, topk=TOPK, capacity=MOE_TOKENS,
                    fused_prefill=True, max_token=MOE_TOKENS,
                )
                moe_ready = prefill_megamoe(
                    indices, padded_input, weights, padded_output,
                    routed_w1, routed_w1_scale, routed_w2, routed_w2_scale, routed_w3, routed_w3_scale,
                    shared_w1, shared_w1_scale, shared_w2, shared_w2_scale, shared_w3, shared_w3_scale,
                    moe_workspace, active, prev_ready,
                    ep_rows=ep_rows, skip_tail_zero=active_prefix_only,
                )
                with pl.spmd(32, name_hint="prefill_moe_results", deps=[moe_ready]) as copied:
                    worker = pl.tile.get_block_idx()
                    for row in pl.range(worker, rows, 32):
                        output[row:row + 1, :] = padded_output[row:row + 1, :]
                ready = copied
    return ready


@pl.jit(auto_scope=False)
def l2_prefill_megamoe(
    previous: pl.Tensor[[T_DYN, D], pl.BF16],
    residual: pl.Tensor[[VALIDATION_TOKENS, HC_MULT, D], pl.BF16],
    prev_post_mix: pl.Tensor[[VALIDATION_TOKENS, HC_MULT, 1], pl.FP32],
    prev_residual_mix: pl.Tensor[[VALIDATION_TOKENS, HC_MULT, HC_MULT], pl.FP32],
    pre_mix: pl.Tensor[[VALIDATION_TOKENS, HC_MULT, 1], pl.FP32],
    hc_ffn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[3], pl.FP32],
    hc_ffn_base: pl.Tensor[[MIX_HC], pl.FP32],
    norm_weight: pl.Tensor[[D], pl.BF16],
    gate_weight: pl.Tensor[[N_EXPERTS, D], pl.BF16],
    correction_bias: pl.Tensor[[BIAS_DYN], pl.FP32],
    routed_w1: pl.Tensor[[N_LOCAL_EXPERTS, MX_W1_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8],
    routed_w1_scale: pl.Tensor[[N_LOCAL_EXPERTS * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0, pl.MX_B_NN],
    routed_w2: pl.Tensor[[N_LOCAL_EXPERTS, MX_W2_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8],
    routed_w2_scale: pl.Tensor[[N_LOCAL_EXPERTS * (MOE_INTER // MX_GROUP), D], pl.FP8E8M0, pl.MX_B_NN],
    routed_w3: pl.Tensor[[N_LOCAL_EXPERTS, MX_W3_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8],
    routed_w3_scale: pl.Tensor[[N_LOCAL_EXPERTS * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0, pl.MX_B_NN],
    shared_w1: pl.Tensor[[D, MOE_INTER], pl.FP8E4M3FN],
    shared_w1_scale: pl.Tensor[[D // MX_GROUP, MOE_INTER], pl.FP8E8M0, pl.MX_B_NN],
    shared_w2: pl.Tensor[[MOE_INTER, D], pl.FP8E4M3FN],
    shared_w2_scale: pl.Tensor[[MOE_INTER // MX_GROUP, D], pl.FP8E8M0, pl.MX_B_NN],
    shared_w3: pl.Tensor[[D, MOE_INTER], pl.FP8E4M3FN],
    shared_w3_scale: pl.Tensor[[D // MX_GROUP, MOE_INTER], pl.FP8E8M0, pl.MX_B_NN],
    moe_workspace: pld.DistributedTensor,
    num_tokens: pl.Tensor[[EP_SIZE], pl.INT32],
    output: pl.Out[pl.Tensor[[VALIDATION_TOKENS, D], pl.BF16]],
    next_residual: pl.Out[pl.Tensor[[VALIDATION_TOKENS, HC_MULT, D], pl.BF16]],
    next_post_mix: pl.Out[pl.Tensor[[VALIDATION_TOKENS, HC_MULT, 1], pl.FP32]],
    next_residual_mix: pl.Out[pl.Tensor[[VALIDATION_TOKENS, HC_MULT, HC_MULT], pl.FP32]],
    next_pre_mix: pl.Out[pl.Tensor[[VALIDATION_TOKENS, HC_MULT, 1], pl.FP32]],
    ep_rank: pl.Scalar[pl.INT32],
):
    # Keep the HC schedule dynamic for partial tiles and empty ranks.
    previous.bind_dynamic(0, T_DYN)
    correction_bias.bind_dynamic(0, BIAS_DYN)
    num_active = pl.read(num_tokens, [ep_rank])
    pl.system.set_outer_calendar_hash(pl.cast(pl.tensor.dim(correction_bias, 0), pl.INT64) * 1315423911 + num_active)
    prefill_moe(
        previous, residual, pre_mix, prev_post_mix, prev_residual_mix,
        hc_ffn_fn, hc_ffn_scale, hc_ffn_base, norm_weight,
        next_residual, next_pre_mix, next_post_mix, next_residual_mix,
        gate_weight, correction_bias,
        routed_w1, routed_w1_scale, routed_w2, routed_w2_scale, routed_w3, routed_w3_scale,
        shared_w1, shared_w1_scale, shared_w2, shared_w2_scale, shared_w3, shared_w3_scale,
        output, moe_workspace, num_active, VALIDATION_TOKENS, pl.system.task_invalid(),
        payload_offset=MOE_INPUT_PAYLOAD_OFFSET, scale_offset=MOE_INPUT_SCALE_OFFSET,
        capacity=VALIDATION_TOKENS, local_experts=N_LOCAL_EXPERTS, active_prefix_only=False,
    )


@pl.jit.host
def l3_prefill_megamoe(
    previous: pl.Array[EP_SIZE, pl.Tensor[[VALIDATION_TOKENS, D], pl.BF16]],
    residual: pl.Array[EP_SIZE, pl.Tensor[[VALIDATION_TOKENS, HC_MULT, D], pl.BF16]],
    prev_post_mix: pl.Array[EP_SIZE, pl.Tensor[[VALIDATION_TOKENS, HC_MULT, 1], pl.FP32]],
    prev_residual_mix: pl.Array[EP_SIZE, pl.Tensor[[VALIDATION_TOKENS, HC_MULT, HC_MULT], pl.FP32]],
    pre_mix: pl.Array[EP_SIZE, pl.Tensor[[VALIDATION_TOKENS, HC_MULT, 1], pl.FP32]],
    hc_ffn_fn: pl.Array[EP_SIZE, pl.Tensor[[MIX_HC, HC_DIM], pl.FP32]],
    hc_ffn_scale: pl.Array[EP_SIZE, pl.Tensor[[3], pl.FP32]],
    hc_ffn_base: pl.Array[EP_SIZE, pl.Tensor[[MIX_HC], pl.FP32]],
    norm_weight: pl.Array[EP_SIZE, pl.Tensor[[D], pl.BF16]],
    gate_weight: pl.Array[EP_SIZE, pl.Tensor[[N_EXPERTS, D], pl.BF16]],
    correction_bias: pl.Array[EP_SIZE, pl.Tensor[[BIAS_DYN], pl.FP32]],
    routed_w1: pl.Array[EP_SIZE, pl.Tensor[[N_LOCAL_EXPERTS, MX_W1_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8]],
    routed_w1_scale: pl.Array[EP_SIZE, pl.Tensor[[N_LOCAL_EXPERTS * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0]],
    routed_w2: pl.Array[EP_SIZE, pl.Tensor[[N_LOCAL_EXPERTS, MX_W2_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8]],
    routed_w2_scale: pl.Array[EP_SIZE, pl.Tensor[[N_LOCAL_EXPERTS * (MOE_INTER // MX_GROUP), D], pl.FP8E8M0]],
    routed_w3: pl.Array[EP_SIZE, pl.Tensor[[N_LOCAL_EXPERTS, MX_W3_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8]],
    routed_w3_scale: pl.Array[EP_SIZE, pl.Tensor[[N_LOCAL_EXPERTS * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0]],
    shared_w1: pl.Array[EP_SIZE, pl.Tensor[[D, MOE_INTER], pl.FP8E4M3FN]],
    shared_w1_scale: pl.Tensor[[EP_SIZE, D // MX_GROUP, MOE_INTER], pl.FP8E8M0],
    shared_w2: pl.Array[EP_SIZE, pl.Tensor[[MOE_INTER, D], pl.FP8E4M3FN]],
    shared_w2_scale: pl.Tensor[[EP_SIZE, MOE_INTER // MX_GROUP, D], pl.FP8E8M0],
    shared_w3: pl.Array[EP_SIZE, pl.Tensor[[D, MOE_INTER], pl.FP8E4M3FN]],
    shared_w3_scale: pl.Tensor[[EP_SIZE, D // MX_GROUP, MOE_INTER], pl.FP8E8M0],
    num_tokens: pl.Tensor[[EP_SIZE], pl.INT32],
    output: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[VALIDATION_TOKENS, D], pl.BF16]]],
    next_residual: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[VALIDATION_TOKENS, HC_MULT, D], pl.BF16]]],
    next_post_mix: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[VALIDATION_TOKENS, HC_MULT, 1], pl.FP32]]],
    next_residual_mix: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[VALIDATION_TOKENS, HC_MULT, HC_MULT], pl.FP32]]],
    next_pre_mix: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[VALIDATION_TOKENS, HC_MULT, 1], pl.FP32]]],
    moe_epoch: pl.Scalar[pl.INT32],
):
    moe_workspace_buf = pld.alloc_window_buffer([MOE_WORKSPACE_BYTES], dtype=pl.UINT8)
    rank_count = pld.world_size()
    for r in pl.range(rank_count):
        moe_workspace = pld.window(moe_workspace_buf, [MOE_WORKSPACE_BYTES], dtype=pl.UINT8)
        # Per-rank MX_B_NN scale views.
        routed_w1_scale_r: pl.Tensor[[N_LOCAL_EXPERTS * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0, pl.MX_B_NN] = routed_w1_scale[r]
        routed_w2_scale_r: pl.Tensor[[N_LOCAL_EXPERTS * (MOE_INTER // MX_GROUP), D], pl.FP8E8M0, pl.MX_B_NN] = routed_w2_scale[r]
        routed_w3_scale_r: pl.Tensor[[N_LOCAL_EXPERTS * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0, pl.MX_B_NN] = routed_w3_scale[r]
        shared_w1_scale_r: pl.Tensor[[D // MX_GROUP, MOE_INTER], pl.FP8E8M0, pl.MX_B_NN] = shared_w1_scale[r]
        shared_w2_scale_r: pl.Tensor[[MOE_INTER // MX_GROUP, D], pl.FP8E8M0, pl.MX_B_NN] = shared_w2_scale[r]
        shared_w3_scale_r: pl.Tensor[[D // MX_GROUP, MOE_INTER], pl.FP8E8M0, pl.MX_B_NN] = shared_w3_scale[r]
        l2_prefill_megamoe(
            previous[r], residual[r], prev_post_mix[r], prev_residual_mix[r], pre_mix[r],
            hc_ffn_fn[r], hc_ffn_scale[r], hc_ffn_base[r],
            norm_weight[r], gate_weight[r], correction_bias[r],
            routed_w1[r], routed_w1_scale_r, routed_w2[r], routed_w2_scale_r, routed_w3[r], routed_w3_scale_r,
            shared_w1[r], shared_w1_scale_r, shared_w2[r], shared_w2_scale_r, shared_w3[r], shared_w3_scale_r,
            moe_workspace, num_tokens,
            output[r], next_residual[r], next_post_mix[r], next_residual_mix[r], next_pre_mix[r],
            r, device=r,
        )


def _gen_routed_mx_weights_fixture(n_experts, dequant_std, seed_base=0):
    """Generate the packed FP4 device ABI used by the routed kernel."""
    from mega_moe import gen_routed_mxfp4_weights
    return gen_routed_mxfp4_weights(n_experts, dequant_std, seed_base)


def _fp8_dtype():
    return torch.float8_e4m3fn


def _e8m0_dtype():
    return getattr(torch, "float8_e8m0fnu", torch.uint8)


def _normalise_num_tokens(value):
    """Return validated local-token counts for every EP source rank."""
    counts = torch.as_tensor(value, dtype=torch.int32, device="cpu").reshape(-1)
    if counts.numel() == 1:
        counts = counts.repeat(EP_SIZE)
    if counts.numel() != EP_SIZE:
        raise ValueError(
            f"num_tokens must be a scalar or contain {EP_SIZE} counts, "
            f"got shape {tuple(counts.shape)}"
        )
    if bool((counts < 0).any()) or bool((counts > MOE_TOKENS).any()):
        raise ValueError(
            f"num_tokens values must be in [0, {MOE_TOKENS}], "
            f"got {counts.tolist()}"
        )
    return counts.contiguous()


def _route_bias(experts=N_EXPERTS) -> torch.Tensor:
    # Fixed TopK expert ids spread across ranks.
    selected = (torch.arange(TOPK, dtype=torch.int64) * max(1, experts // TOPK))
    selected = torch.remainder(selected, experts)
    bias = torch.full((experts,), -1.0, dtype=torch.float32)
    bias[selected] = 4.0
    return bias


def _build_moe_tensor_specs(num_tokens: int = MOE_TOKENS):
    from functools import cache

    import torch

    from golden.spec import ScalarSpec, TensorSpec
    from mega_moe import ROUTED_DEQUANT_STD
    from quant import generate_mxfp8_weight_kn

    counts = _normalise_num_tokens(num_tokens)
    torch.manual_seed(41)

    x = (torch.randn(EP_SIZE, MOE_TOKENS, D) * 0.25).to(torch.bfloat16)
    norm_weight = torch.ones(EP_SIZE, D, dtype=torch.bfloat16)
    gate_weight = (torch.randn(N_EXPERTS, D) / D ** 0.5)
    gate_weight = gate_weight.unsqueeze(0).expand(EP_SIZE, -1, -1).contiguous()
    correction_bias = _route_bias().unsqueeze(0).expand(EP_SIZE, -1).contiguous()

    routed_w1_shape = (EP_SIZE, N_LOCAL_EXPERTS, MX_W1_PACKED_ROWS, MX_PACKED_LANE_COLS)
    routed_w1_scale_shape = (EP_SIZE, N_LOCAL_EXPERTS * (D // MX_GROUP), MOE_INTER)
    routed_w2_shape = (EP_SIZE, N_LOCAL_EXPERTS, MX_W2_PACKED_ROWS, MX_PACKED_LANE_COLS)
    routed_w2_scale_shape = (EP_SIZE, N_LOCAL_EXPERTS * (MOE_INTER // MX_GROUP), D)
    routed_w3_shape = routed_w1_shape
    routed_w3_scale_shape = routed_w1_scale_shape

    # Cache packed weights and matching scales.
    @cache
    def routed_weights():
        # Tuple order: w1, w1_scale, w3, w3_scale, w2, w2_scale.
        shards = [
            _gen_routed_mx_weights_fixture(
                N_LOCAL_EXPERTS, ROUTED_DEQUANT_STD, seed_base=rank * N_LOCAL_EXPERTS * 3,
            )
            for rank in range(EP_SIZE)
        ]
        return tuple(torch.stack([shard[index] for shard in shards]) for index in range(6))

    @cache
    def shared_weights():
        shared_std = {"w1": 1.71e-2, "w2": 1.68e-2, "w3": 1.70e-2}
        sw1, sw1_s = generate_mxfp8_weight_kn(MOE_INTER, D, shared_std["w1"], chan_cv=0.50, seed=101)
        sw3, sw3_s = generate_mxfp8_weight_kn(MOE_INTER, D, shared_std["w3"], chan_cv=0.50, seed=102)
        sw2, sw2_s = generate_mxfp8_weight_kn(D, MOE_INTER, shared_std["w2"], chan_cv=0.33, seed=103)
        return tuple(
            weight.unsqueeze(0).expand(EP_SIZE, -1, -1).contiguous()
            for weight in (sw1, sw1_s, sw3, sw3_s, sw2, sw2_s)
        )

    fp8 = _fp8_dtype()
    e8m0 = _e8m0_dtype()
    specs = [
        TensorSpec("x", [EP_SIZE, MOE_TOKENS, D], torch.bfloat16, init_value=lambda: x),
        TensorSpec("norm_weight", [EP_SIZE, D], torch.bfloat16, init_value=lambda: norm_weight),
        TensorSpec("gate_weight", [EP_SIZE, N_EXPERTS, D], torch.bfloat16, init_value=lambda: gate_weight),
        TensorSpec("correction_bias", [EP_SIZE, N_EXPERTS], torch.float32, init_value=lambda: correction_bias),
        TensorSpec("routed_w1", list(routed_w1_shape), torch.uint8, init_value=lambda: routed_weights()[0]),
        TensorSpec("routed_w1_scale", list(routed_w1_scale_shape), e8m0, init_value=lambda: routed_weights()[1]),
        TensorSpec("routed_w2", list(routed_w2_shape), torch.uint8, init_value=lambda: routed_weights()[4]),
        TensorSpec("routed_w2_scale", list(routed_w2_scale_shape), e8m0, init_value=lambda: routed_weights()[5]),
        TensorSpec("routed_w3", list(routed_w3_shape), torch.uint8, init_value=lambda: routed_weights()[2]),
        TensorSpec("routed_w3_scale", list(routed_w3_scale_shape), e8m0, init_value=lambda: routed_weights()[3]),
        TensorSpec("shared_w1", [EP_SIZE, D, MOE_INTER], fp8, init_value=lambda: shared_weights()[0]),
        TensorSpec("shared_w1_scale", [EP_SIZE, D // MX_GROUP, MOE_INTER], e8m0, init_value=lambda: shared_weights()[1]),
        TensorSpec("shared_w2", [EP_SIZE, MOE_INTER, D], fp8, init_value=lambda: shared_weights()[4]),
        TensorSpec("shared_w2_scale", [EP_SIZE, MOE_INTER // MX_GROUP, D], e8m0, init_value=lambda: shared_weights()[5]),
        TensorSpec("shared_w3", [EP_SIZE, D, MOE_INTER], fp8, init_value=lambda: shared_weights()[2]),
        TensorSpec("shared_w3_scale", [EP_SIZE, D // MX_GROUP, MOE_INTER], e8m0, init_value=lambda: shared_weights()[3]),
        TensorSpec("output", [EP_SIZE, MOE_TOKENS, D], torch.bfloat16),
        TensorSpec("num_tokens", [EP_SIZE], torch.int32,
                   init_value=lambda: counts),
        ScalarSpec("moe_epoch", torch.int32, 1, compile_runtime=True),
    ]

    for spec in specs:
        if spec.name not in {"x", "output", "num_tokens", "moe_epoch"}:
            spec.resident = "stacked"
    for index, spec in enumerate(specs):
        if spec.name.startswith(("routed_w", "shared_w")):
            specs[index] = forward_routed_weight_spec(spec.name, spec.shape, spec.dtype, spec.init_value, False,
                                                       local_experts=N_LOCAL_EXPERTS)
    return specs


def build_tensor_specs(num_tokens: int = MOE_TOKENS):
    """Build the default HC+MoE integration fixture."""
    import torch
    from golden.spec import TensorSpec

    base_specs = _build_moe_tensor_specs(num_tokens)
    common_specs = [
        spec for spec in base_specs
        if spec.name not in {"x", "output", "num_tokens", "moe_epoch"}
    ]
    runtime_specs = [
        spec for spec in base_specs
        if spec.name in {"num_tokens", "moe_epoch"}
    ]

    generator = torch.Generator().manual_seed(3)
    magnitudes = (0.5 + torch.arange(MOE_TOKENS) % 4).reshape(1, -1, 1, 1)
    # BF16 residual values stored in FP32 with per-token magnitudes.
    x_hc = (torch.randn(EP_SIZE, MOE_TOKENS, HC_MULT, D, generator=generator) * magnitudes).bfloat16().float()
    pre_mix = torch.sigmoid(torch.randn(
        EP_SIZE, MOE_TOKENS, HC_MULT, generator=generator
    )) + M.hc_eps
    hc_ffn_fn = torch.randn(
        MIX_HC, HC_DIM, generator=generator
    ) / math.sqrt(HC_DIM)
    hc_ffn_scale = torch.randn(3, generator=generator)
    hc_ffn_base = torch.randn(MIX_HC, generator=generator)
    hc_ffn_fn = hc_ffn_fn.unsqueeze(0).expand(EP_SIZE, -1, -1).contiguous()
    hc_ffn_scale = hc_ffn_scale.unsqueeze(0).expand(EP_SIZE, -1).contiguous()
    hc_ffn_base = hc_ffn_base.unsqueeze(0).expand(EP_SIZE, -1).contiguous()

    hc_specs = [
        TensorSpec(
            "x_hc", [EP_SIZE, MOE_TOKENS, HC_MULT, D],
            torch.float32, init_value=lambda: x_hc,
        ),
        TensorSpec(
            "pre_mix", [EP_SIZE, MOE_TOKENS, HC_MULT],
            torch.float32, init_value=lambda: pre_mix,
        ),
        TensorSpec(
            "hc_ffn_fn", [EP_SIZE, MIX_HC, HC_DIM],
            torch.float32, init_value=lambda: hc_ffn_fn,
        ),
        TensorSpec(
            "hc_ffn_scale", [EP_SIZE, 3],
            torch.float32, init_value=lambda: hc_ffn_scale,
        ),
        TensorSpec(
            "hc_ffn_base", [EP_SIZE, MIX_HC],
            torch.float32, init_value=lambda: hc_ffn_base,
        ),
    ]
    next_pre_mix_spec = TensorSpec('next_pre_mix', [EP_SIZE, MOE_TOKENS, HC_MULT], torch.float32)
    # MoE ABI order: HC inputs, weights, outputs, runtime inputs.
    output_specs = [next_pre_mix_spec]
    specs = hc_specs + common_specs + output_specs + runtime_specs
    for spec in specs:
        if spec.name in {
            "hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base",
        }:
            spec.resident = "stacked"
    return specs


def _token_routing_bias():
    """Materialize text and vision biases only when the runner requests CPU inputs."""
    text_bias = _route_bias()
    image_rows = torch.arange(VALIDATION_TOKENS) % 3 == 1
    bias = prepare_routing_bias(text_bias, text_bias.roll(TOPK), image_rows, VALIDATION_TOKENS)
    return bias.repeat(EP_SIZE, 1)


def build_chunk_specs(counts, *, token_bias=False, balanced_routing=False):
    """Build independent nonzero prompt rows per rank with bounded MoE weights."""
    specs = build_tensor_specs(MOE_TOKENS)
    generator = torch.Generator().manual_seed(73)
    hidden = torch.randn(EP_SIZE, VALIDATION_TOKENS, HC_MULT, D, generator=generator).bfloat16().float()
    pre = torch.sigmoid(torch.randn(EP_SIZE, VALIDATION_TOKENS, HC_MULT, generator=generator)) + M.hc_eps
    token_names = {"x_hc", "pre_mix", "next_pre_mix"}
    for spec in specs:
        if spec.name in token_names:
            spec.shape[1] = VALIDATION_TOKENS
        if spec.name == "x_hc":
            spec.init_value = hidden
        elif spec.name == "pre_mix":
            spec.init_value = pre
        elif spec.name == "num_tokens":
            spec.init_value = counts
        elif spec.name == "correction_bias" and balanced_routing:
            slots = torch.arange(VALIDATION_TOKENS * TOPK).view(1, VALIDATION_TOKENS, TOPK)
            rank_offsets = torch.arange(EP_SIZE).view(EP_SIZE, 1, 1)
            experts = (slots + rank_offsets) % N_EXPERTS
            bias = torch.full((EP_SIZE, VALIDATION_TOKENS, N_EXPERTS), -1.0, dtype=torch.float32)
            bias.scatter_(2, experts, 4.0)
            spec.shape = [EP_SIZE, VALIDATION_TOKENS * N_EXPERTS]
            spec.init_value = bias.flatten(1)
        elif spec.name == "correction_bias" and token_bias:
            spec.shape = [EP_SIZE, VALIDATION_TOKENS * N_EXPERTS]
            spec.init_value = _token_routing_bias
    return specs


def _golden_moe_core(tensors):
    import torch

    from mega_moe import golden_expert_routed, golden_expert_shared, golden_weight_views
    tensors = golden_weight_views(tensors)
    from gate import golden_gate_normalized_core
    from quant import pack_mx_a_scale, pack_mx_b_scale, unpack_mx_a_scale, unpack_mx_b_scale

    counts = _normalise_num_tokens(tensors.get("num_tokens", MOE_TOKENS))
    fp8 = _fp8_dtype()
    e8m0 = _e8m0_dtype()

    all_indices = []
    all_weights = []
    all_x_mx = []
    all_scale_logical = []
    all_shared = []

    for src in range(EP_SIZE):
        active = int(counts[src])
        x_norm_mx = torch.zeros(MOE_TOKENS, D, dtype=torch.uint8).view(fp8)
        x_norm_scale = torch.zeros(1, MOE_TOKENS * (D // MX_GROUP), dtype=torch.uint8).view(e8m0)
        indices = torch.zeros(MOE_TOKENS, TOPK, dtype=torch.int32)
        weights = torch.zeros(MOE_TOKENS, TOPK, dtype=torch.float32)
        golden_gate_normalized_core({
            "x_normed": (
                tensors["normalized"][src] if "normalized" in tensors
                else golden_hc_norm(tensors["x"][src], tensors["norm_weight"][src])
            ),
            "gate_w": tensors["gate_weight"][src],
            "gate_bias": tensors["correction_bias"][src],
            "num_tokens": active,
            "x_norm_mx": x_norm_mx,
            "x_norm_scale": x_norm_scale,
            "indices": indices,
            "weights": weights,
        })
        shared = torch.zeros(MOE_TOKENS, D, dtype=torch.bfloat16)
        golden_expert_shared({
            "x_local": x_norm_mx,
            "x_local_scale": x_norm_scale,
            "shared_w1": tensors["shared_w1"][src],
            "shared_w1_scale": tensors["shared_w1_scale"][src],
            "shared_w3": tensors["shared_w3"][src],
            "shared_w3_scale": tensors["shared_w3_scale"][src],
            "shared_w2": tensors["shared_w2"][src],
            "shared_w2_scale": tensors["shared_w2_scale"][src],
            "sh": shared,
        })
        all_indices.append(indices[:active])
        all_weights.append(weights[:active])
        all_x_mx.append(x_norm_mx[:active].view(torch.uint8))
        scale_bytes = x_norm_scale.view(torch.uint8).reshape(MOE_TOKENS, D // MX_GROUP)
        all_scale_logical.append(unpack_mx_a_scale(scale_bytes)[:active])
        all_shared.append(shared[:active])

    # Group live routes in rank, token and TopK order. A dense
    # [experts, EP * capacity, D] BF16 buffer would use 960 GiB at EP8 / 32K.
    experts = torch.cat(all_indices).flatten().long()
    weights = torch.cat(all_weights).flatten()
    activations = torch.cat(all_x_mx)
    scales = torch.cat(all_scale_logical)
    sizes = torch.bincount(experts, minlength=N_EXPERTS).tolist()
    slots_by_expert = experts.argsort(stable=True).split(sizes)
    routed = torch.empty(experts.numel(), D, dtype=torch.bfloat16)

    # B scales are packed across all local experts. Recover their logical K
    # rows before selecting an expert and packing its individual matrix.
    for dst in range(EP_SIZE):
        expert_scales = {}
        for name in ("routed_w1", "routed_w3", "routed_w2"):
            packed = tensors[name + "_scale"][dst].view(torch.uint8)
            logical = unpack_mx_b_scale(packed).reshape(N_LOCAL_EXPERTS, -1, packed.shape[-1])
            expert_scales[name] = pack_mx_b_scale(logical).view(e8m0)
        for local in range(N_LOCAL_EXPERTS):
            slots = slots_by_expert[dst * N_LOCAL_EXPERTS + local]
            n = slots.numel()
            if not n:
                continue
            tokens = slots // TOPK
            rows = (n + 15) // 16 * 16
            recv_x = torch.zeros(1, rows, D, dtype=torch.uint8)
            recv_x[0, :n] = activations[tokens]
            recv_scale = torch.zeros(rows, D // MX_GROUP, dtype=torch.uint8)
            recv_scale[:n] = scales[tokens]
            recv_weights = torch.zeros(1, rows, dtype=torch.float32)
            recv_weights[0, :n] = weights[slots]
            recv_y = torch.empty(1, rows, D, dtype=torch.bfloat16)
            inputs = {
                "recv_x": recv_x.view(fp8),
                "recv_mx_scale": pack_mx_a_scale(recv_scale).view(e8m0),
                "recv_weights": recv_weights,
                "recv_expert_count": torch.tensor([[n]], dtype=torch.int32),
                "recv_y": recv_y,
            }
            for name, scale in expert_scales.items():
                inputs[name + "_packed"] = tensors[name][dst, local:local + 1]
                inputs[name + "_scale"] = scale[local]
            golden_expert_routed(inputs)
            routed.index_copy_(0, slots, recv_y[0, :n])

    tensors["output"].zero_()
    for src, local_routes in enumerate(routed.view(-1, TOPK, D).split(counts.tolist())):
        acc = all_shared[src].float()
        for k in range(TOPK):
            acc += local_routes[:, k].float()
        tensors["output"][src, :local_routes.shape[0]] = acc.bfloat16()


def golden_prefill_moe(tensors):
    """Apply the incoming lazy HC state and validate the MoE chunk."""
    # Limit the FP64 HC temporaries to one rank at a time.
    hc_weights = ("hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base")
    hc_names = (
        "previous", "residual", "prev_post_mix", "prev_residual_mix", *hc_weights,
        "next_residual", "next_pre_mix", "next_post_mix", "next_residual_mix",
    )
    rows = tensors["previous"].shape[1]
    chunk = dict(tensors)
    chunk["normalized"] = torch.zeros(EP_SIZE, MOE_TOKENS, D, dtype=torch.bfloat16)
    for rank in range(EP_SIZE):
        local = {name: tensors[name][rank] for name in hc_names}
        residual = golden_mega_mhc(local, hc_weights)
        # PreApply uses the BF16 post result, and RMS uses the BF16-rounded collapse.
        mix = tensors["pre_mix"][rank].squeeze(-1)
        collapsed = residual[:, 0, :].float() * mix[:, 0, None]
        for lane in range(1, HC_MULT):
            collapsed = (collapsed.double() + residual[:, lane, :].double() * mix[:, lane, None].double()).float()
        chunk["normalized"][rank, :rows] = golden_hc_norm(collapsed.bfloat16(), tensors["norm_weight"][rank])

    chunk["output"] = torch.zeros_like(chunk["normalized"])
    if tensors["correction_bias"].shape[1] > N_EXPERTS:
        bias = torch.zeros(EP_SIZE, MOE_TOKENS, N_EXPERTS)
        bias[:, :rows].copy_(tensors["correction_bias"].view(EP_SIZE, rows, N_EXPERTS))
        chunk["correction_bias"] = bias.flatten(1)
    _golden_moe_core(chunk)
    tensors["output"].copy_(chunk["output"][:, :rows])


def main():
    from golden import ratio_allclose, ratio_reldiff, run
    from golden.runner import _bench_enabled
    from mega_moe import compare_active_moe_rows

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a5"], default="a5")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("--ep", type=int, default=EP_SIZE, choices=list(SUPPORTED_EP_SIZES))
    parser.add_argument("-d", "--device", type=str, default=",".join(str(i) for i in range(EP_SIZE)))
    parser.add_argument(
        "--experts-per-rank", type=int, default=N_LOCAL_EXPERTS,
        help="local routed experts; test model has EP times this many total experts",
    )
    parser.add_argument("--tokens", type=int)
    parser.add_argument("--num-tokens", type=int)
    parser.add_argument("--num-tokens-per-rank", help="comma-separated local counts (overrides --num-tokens)")
    parser.add_argument("--moe-epoch", type=int, default=1)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--runtime-dir", type=str, default=None)
    parser.add_argument("--save-data", action="store_true", default=False)
    parser.add_argument("--golden-data", type=str, default=None)
    parser.add_argument("--enable-dep-gen", action="store_true")
    parser.add_argument("--enable-chip-swimlane", type=int, nargs="?", const=1, default=0, choices=range(5))
    parser.add_argument("--dump-passes", action="store_true", default=False)
    parser.add_argument("--log-level", type=str, default=None)
    parser.add_argument("--seed", type=int, default=0)
    routing = parser.add_mutually_exclusive_group()
    routing.add_argument("--token-bias", action="store_true", help="mixed text/vision routing")
    routing.add_argument("--balanced-routing", action="store_true", help="spread token routes evenly across experts")
    args = parser.parse_args()
    try:
        devices = [int(device) for device in args.device.split(",") if device]
        count = args.num_tokens if args.num_tokens is not None else VALIDATION_TOKENS - 1
        if args.num_tokens_per_rank is not None:
            count = [int(value) for value in args.num_tokens_per_rank.split(",")]
        counts = _normalise_num_tokens(count)
    except ValueError as exc:
        parser.error(str(exc))
    if len(devices) != EP_SIZE or len(set(devices)) != EP_SIZE or min(devices) < 0:
        parser.error(f"provide {EP_SIZE} distinct nonnegative device IDs")
    if args.ep != EP_SIZE:
        parser.error("--ep must match the EP size configured before importing the model")
    if bool((counts > VALIDATION_TOKENS).any()):
        parser.error("num_tokens must fit the logical input capacity")

    torch.manual_seed(args.seed)
    entry = l3_prefill_megamoe
    # Compilation and saved-input replay need shapes only. The full 32K HC fixture alone is 20 GiB.
    with torch.device("meta" if args.compile_only or args.golden_data else "cpu"):
        specs = build_chunk_specs(counts, token_bias=args.token_bias, balanced_routing=args.balanced_routing)
    specs = build_stacked_hc_specs(specs, entry.param_names, 73, residual_name="x_hc", pre_mix_name="pre_mix")
    count_spec = next(spec for spec in specs if spec.name == "num_tokens")
    check_boundaries = (
        EP_SIZE == 2 and args.num_tokens is None and args.num_tokens_per_rank is None
        and not (args.compile_only or args.golden_data or args.runtime_dir or args.save_data or _bench_enabled())
    )
    cases = [counts]
    if check_boundaries:
        cases.append(torch.tensor([VALIDATION_TOKENS, 0], dtype=torch.int32))

    config = dict(
        backend_type=args.backend_type, execution_mode=args.execution_mode,
        distributed_config=DistributedConfig(device_ids=devices, num_sub_workers=0),
        dump_passes=args.dump_passes, log_level=args.log_level,
        enable_dep_gen=args.enable_dep_gen, enable_chip_swimlane=args.enable_chip_swimlane,
        ring_heap=2 * 1024**3,
    )
    compare_fn = {
        "next_pre_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
        "next_post_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
        "next_residual_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
        "next_residual": ratio_allclose(atol=5e-4, rtol=8e-3),
    }
    compare_output = ratio_reldiff(diff_thd=3e-3, pct_thd=0.02)
    for active_rows in cases:
        print(f"[Prefill MegaMoE] active rows per rank: {active_rows.tolist()}", flush=True)
        count_spec.init_value = active_rows
        compare_fn["output"] = compare_active_moe_rows(active_rows, compare_output, zero_tail=True)
        result = run(
            a5_default_runtime="host_build_graph",
            fn=entry, specs=specs, golden_fn=golden_prefill_moe, compare_fn=compare_fn, config=config,
            compile_only=args.compile_only, runtime_dir=args.runtime_dir,
            golden_data=args.golden_data, save_data=args.save_data, rtol=1e-3, atol=1e-3,
        )
        if not result.passed:
            raise SystemExit(result.error or 1)

    if check_boundaries and args.tokens is None:
        # Each static output extent needs its own specialization.
        for capacity in (7, 8, 9):
            case = ["--tokens", str(capacity), "--num-tokens", "0"]
            subprocess.run([sys.executable, __file__, *sys.argv[1:], *case], check=True)


if __name__ == "__main__":
    main()
