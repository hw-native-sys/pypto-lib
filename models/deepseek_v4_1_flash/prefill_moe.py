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
    config.set_moe_tokens(_parse_int_option("--tokens", 48))
_requested_experts = _parse_int_option("--experts-per-rank", None)
_model_local_experts = config.FLASH.n_routed_experts // config.EP_SIZE
_default_experts = 12 if __name__ == "__main__" else _model_local_experts
N_LOCAL_EXPERTS = _default_experts if _requested_experts is None else _requested_experts
if N_LOCAL_EXPERTS <= 0 or not config.FLASH.num_experts_per_tok <= config.EP_SIZE * N_LOCAL_EXPERTS <= 384:
    raise ValueError("--experts-per-rank must give between TopK and 384 total routed experts")


from config import FLASH as M
from config import EP_SIZE, SUPPORTED_EP_SIZES
from config import MOE_TOKENS, MOE_RECV_MAX
from mega_moe import (
    MX_PACKED_LANE_COLS, MX_W1_PACKED_ROWS, MX_W2_PACKED_ROWS, MX_W3_PACKED_ROWS,
    forward_routed_weight_spec, megamoe_slab, specialize_prefill_megamoe, workspace_layout,
)
from gate import gather_routing_bias, prepare_routing_bias, mega_gate
from hc import build_stacked_hc_specs, golden_hc_norm, golden_mega_mhc, mega_mhc_moe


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


# Standalone validation shapes.
_entry_parser = argparse.ArgumentParser(add_help=False)
_entry_parser.add_argument("--entry", choices=("local", "slabs"), default="slabs")
_entry_parser.add_argument("--slab-capacity", type=int, default=(2 * MOE_TOKENS + 16))
_entry_options = _entry_parser.parse_known_args()[0]
VALIDATE_SLABS = _entry_options.entry == "slabs"
SLAB_CAPACITY = _entry_options.slab_capacity
VALIDATION_TOKENS = SLAB_CAPACITY if VALIDATE_SLABS else MOE_TOKENS


RECV_MAX = MOE_RECV_MAX


MOE_WORKSPACE_BYTES, MOE_INPUT_PAYLOAD_OFFSET, MOE_INPUT_SCALE_OFFSET = workspace_layout(
    EP_SIZE, N_LOCAL_EXPERTS, MOE_TOKENS, TOPK, D, MOE_INTER, input_rows=VALIDATION_TOKENS,
)


@pl.jit.inline(auto_scope=False)
def prefill_megamoe(
    normalized: pl.Tensor, gate_weight: pl.Tensor, correction_bias: pl.Tensor,
    routed_w1: pl.Tensor, routed_w1_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
    routed_w2: pl.Tensor, routed_w2_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
    routed_w3: pl.Tensor, routed_w3_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
    shared_w1: pl.Tensor, shared_w1_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
    shared_w2: pl.Tensor, shared_w2_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
    shared_w3: pl.Tensor, shared_w3_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
    output: pl.Tensor[[MOE_TOKENS, D], pl.BF16],
    moe_workspace: pld.DistributedTensor, num_tokens: pl.Scalar[pl.INT32],
    source_row: pl.Scalar[pl.INDEX],
    capacity: pl.constexpr, local_experts: pl.constexpr,
):
    indices = pl.create_tensor([MOE_TOKENS, TOPK], dtype=pl.INT32)
    weights = pl.create_tensor([MOE_TOKENS, TOPK], dtype=pl.FP32)
    mega_gate(
        normalized, gate_weight, correction_bias, num_tokens, indices, weights,
        n_experts=EP_SIZE * local_experts, topk=TOPK, capacity=MOE_TOKENS, fused_prefill=True,
    )
    return megamoe_slab(
        indices, normalized, weights, output,
        routed_w1, routed_w1_scale, routed_w3, routed_w3_scale, routed_w2, routed_w2_scale,
        shared_w1, shared_w1_scale, shared_w3, shared_w3_scale, shared_w2, shared_w2_scale,
        moe_workspace, num_tokens, source_row, input_rows=capacity,
    )


@pl.jit.inline(auto_scope=False)
def prefill_megamoe_slabs(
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
    reuse_ready: pl.Scalar[pl.TASK_ID],
    payload_offset: pl.constexpr, scale_offset: pl.constexpr,
    capacity: pl.constexpr, local_experts: pl.constexpr,
    active_mhc_only: pl.constexpr,
):
    """Normalize, publish, and compute fixed-capacity expert slabs."""
    experts = EP_SIZE * local_experts
    ffn_rows = pl.tensor.dim(previous, 0)
    normalized = pl.create_tensor([ffn_rows, D], dtype=pl.BF16)
    if active_mhc_only:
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

    round_completion = pl.array.create(1, pl.TASK_ID)
    round_completion[0] = reuse_ready
    row_ids = pl.create_tensor([MOE_TOKENS], dtype=pl.INT32)
    physical_rows = pl.min(capacity, pl.min(ffn_rows, pl.tensor.dim(output, 0)))
    # All EP ranks participate in the same rounds, including empty slabs.
    for offset in pl.range(0, capacity, MOE_TOKENS):
        rows = pl.max(0, pl.min(MOE_TOKENS, physical_rows - offset))
        active = pl.max(0, pl.min(rows, num_tokens - offset))
        full_slab = rows == MOE_TOKENS
        with pl.scope():
            bias_rows = pl.min(pl.tensor.dim(correction_bias, 0) // experts, MOE_TOKENS)
            bias_tile_rows = bias_rows
            if bias_rows > 1:
                active_bias_rows = pl.min(bias_rows, pl.max(2, active))
                bias_tile_rows = (active_bias_rows + 15) // 16 * 16
            round_bias = pl.create_tensor([bias_tile_rows * experts], dtype=pl.FP32)
            slab_ready = round_completion[0]
            if bias_rows == 1:
                gather_routing_bias(
                    correction_bias, row_ids, round_bias, slab_ready, n_experts=EP_SIZE * local_experts, refresh_row_ids=True,
                )
            else:
                with pl.spmd(1, name_hint="prefill_moe_rows", deps=[slab_ready]) as rows_ready:
                    writer = pl.tile.get_block_idx()
                    for row in pl.range(writer, bias_tile_rows):
                        source_row = pl.cast(-1, pl.INT32)
                        if row < active:
                            source_row = pl.cast(offset + row, pl.INT32)
                        pl.write(row_ids, [row], source_row)
                gather_routing_bias(
                    correction_bias, row_ids, round_bias, rows_ready, n_experts=EP_SIZE * local_experts, refresh_row_ids=True,
                )
            if full_slab:
                round_source = pl.slice(normalized, [MOE_TOKENS, D], [offset, 0])
                round_output = pl.slice(output, [MOE_TOKENS, D], [offset, 0])
            else:
                # The gate's fixed M tile reads a full physical slab.
                round_source = pl.create_tensor([MOE_TOKENS, D], dtype=pl.BF16)
                round_output = pl.create_tensor([MOE_TOKENS, D], dtype=pl.BF16)
                with pl.spmd(32, name_hint="prefill_moe_tail_input"):
                    worker = pl.tile.get_block_idx()
                    for row in pl.range(worker, MOE_TOKENS, 32):
                        if row < rows:
                            round_source[row:row + 1, :] = normalized[offset + row:offset + row + 1, :]
                        else:
                            round_source[row:row + 1, :] = pl.full([1, D], dtype=pl.BF16, value=0.0)
            ready = prefill_megamoe(
                round_source, gate_weight, round_bias,
                routed_w1, routed_w1_scale, routed_w2, routed_w2_scale, routed_w3, routed_w3_scale,
                shared_w1, shared_w1_scale, shared_w2, shared_w2_scale, shared_w3, shared_w3_scale,
                round_output, moe_workspace, active, offset,
                capacity=capacity, local_experts=local_experts,
            )
            if full_slab:
                round_completion[0] = ready
            else:
                with pl.spmd(32, name_hint="prefill_moe_results", deps=[ready]) as copied:
                    worker = pl.tile.get_block_idx()
                    for row in pl.range(worker, rows, 32):
                        output[offset + row:offset + row + 1, :] = round_output[row:row + 1, :]
                round_completion[0] = copied
    return round_completion[0]


@pl.jit(auto_scope=False)
def l2_prefill_megamoe(
    previous: pl.Tensor[[VALIDATION_TOKENS, D], pl.BF16],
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
    correction_bias.bind_dynamic(0, BIAS_DYN)
    num_active = pl.read(num_tokens, [ep_rank])
    if VALIDATE_SLABS:
        started = pl.system.task_dummy(deps=[])
        completed = prefill_megamoe_slabs(
            previous, residual, pre_mix, prev_post_mix, prev_residual_mix,
            hc_ffn_fn, hc_ffn_scale, hc_ffn_base, norm_weight,
            next_residual, next_pre_mix, next_post_mix, next_residual_mix,
            gate_weight, correction_bias,
            routed_w1, routed_w1_scale, routed_w2, routed_w2_scale, routed_w3, routed_w3_scale,
            shared_w1, shared_w1_scale, shared_w2, shared_w2_scale, shared_w3, shared_w3_scale,
            output, moe_workspace, num_active, started,
            payload_offset=MOE_INPUT_PAYLOAD_OFFSET, scale_offset=MOE_INPUT_SCALE_OFFSET,
            capacity=VALIDATION_TOKENS, local_experts=N_LOCAL_EXPERTS, active_mhc_only=False,
        )
    else:
        normalized = pl.create_tensor([MOE_TOKENS, D], dtype=pl.BF16)
        mega_mhc_moe(
            previous, residual, pre_mix, prev_post_mix, prev_residual_mix,
            hc_ffn_fn, hc_ffn_scale, hc_ffn_base, norm_weight,
            next_residual, next_pre_mix, next_post_mix, next_residual_mix,
            normalized, moe_workspace, MOE_INPUT_PAYLOAD_OFFSET, MOE_INPUT_SCALE_OFFSET,
        )
        prefill_megamoe(
            normalized, gate_weight, correction_bias,
            routed_w1, routed_w1_scale, routed_w2, routed_w2_scale, routed_w3, routed_w3_scale,
            shared_w1, shared_w1_scale, shared_w2, shared_w2_scale, shared_w3, shared_w3_scale,
            output, moe_workspace, num_active, 0,
            capacity=VALIDATION_TOKENS, local_experts=N_LOCAL_EXPERTS,
        )


@pl.jit.host
def l3_prefill_megamoe(
    previous: pl.Tensor[[EP_SIZE, VALIDATION_TOKENS, D], pl.BF16],
    residual: pl.Tensor[[EP_SIZE, VALIDATION_TOKENS, HC_MULT, D], pl.BF16],
    prev_post_mix: pl.Tensor[[EP_SIZE, VALIDATION_TOKENS, HC_MULT, 1], pl.FP32],
    prev_residual_mix: pl.Tensor[[EP_SIZE, VALIDATION_TOKENS, HC_MULT, HC_MULT], pl.FP32],
    pre_mix: pl.Tensor[[EP_SIZE, VALIDATION_TOKENS, HC_MULT, 1], pl.FP32],
    hc_ffn_fn: pl.Tensor[[EP_SIZE, MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[EP_SIZE, 3], pl.FP32],
    hc_ffn_base: pl.Tensor[[EP_SIZE, MIX_HC], pl.FP32],
    norm_weight: pl.Tensor[[EP_SIZE, D], pl.BF16],
    gate_weight: pl.Tensor[[EP_SIZE, N_EXPERTS, D], pl.BF16],
    correction_bias: pl.Tensor[[EP_SIZE, BIAS_DYN], pl.FP32],
    routed_w1: pl.Tensor[[EP_SIZE, N_LOCAL_EXPERTS, MX_W1_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8],
    routed_w1_scale: pl.Tensor[[EP_SIZE, N_LOCAL_EXPERTS * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0],
    routed_w2: pl.Tensor[[EP_SIZE, N_LOCAL_EXPERTS, MX_W2_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8],
    routed_w2_scale: pl.Tensor[[EP_SIZE, N_LOCAL_EXPERTS * (MOE_INTER // MX_GROUP), D], pl.FP8E8M0],
    routed_w3: pl.Tensor[[EP_SIZE, N_LOCAL_EXPERTS, MX_W3_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8],
    routed_w3_scale: pl.Tensor[[EP_SIZE, N_LOCAL_EXPERTS * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0],
    shared_w1: pl.Tensor[[EP_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    shared_w1_scale: pl.Tensor[[EP_SIZE, D // MX_GROUP, MOE_INTER], pl.FP8E8M0],
    shared_w2: pl.Tensor[[EP_SIZE, MOE_INTER, D], pl.FP8E4M3FN],
    shared_w2_scale: pl.Tensor[[EP_SIZE, MOE_INTER // MX_GROUP, D], pl.FP8E8M0],
    shared_w3: pl.Tensor[[EP_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    shared_w3_scale: pl.Tensor[[EP_SIZE, D // MX_GROUP, MOE_INTER], pl.FP8E8M0],
    num_tokens: pl.Tensor[[EP_SIZE], pl.INT32],
    output: pl.Out[pl.Tensor[[EP_SIZE, VALIDATION_TOKENS, D], pl.BF16]],
    next_residual: pl.Out[pl.Tensor[[EP_SIZE, VALIDATION_TOKENS, HC_MULT, D], pl.BF16]],
    next_post_mix: pl.Out[pl.Tensor[[EP_SIZE, VALIDATION_TOKENS, HC_MULT, 1], pl.FP32]],
    next_residual_mix: pl.Out[pl.Tensor[[EP_SIZE, VALIDATION_TOKENS, HC_MULT, HC_MULT], pl.FP32]],
    next_pre_mix: pl.Out[pl.Tensor[[EP_SIZE, VALIDATION_TOKENS, HC_MULT, 1], pl.FP32]],
    moe_epoch: pl.Scalar[pl.INT32],
):
    correction_bias.bind_dynamic(1, BIAS_DYN)
    moe_workspace_buf = pld.alloc_window_buffer([MOE_WORKSPACE_BYTES], dtype=pl.UINT8)

    rank_count = pld.world_size()
    for r in pl.range(rank_count):
        moe_workspace = pld.window(moe_workspace_buf, [MOE_WORKSPACE_BYTES], dtype=pl.UINT8)
        # Per-rank MX_B_NN scale views.
        routed_w1_scale_r: pl.Tensor[
            [N_LOCAL_EXPERTS * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0, pl.MX_B_NN
        ] = routed_w1_scale[r]
        routed_w2_scale_r: pl.Tensor[
            [N_LOCAL_EXPERTS * (MOE_INTER // MX_GROUP), D], pl.FP8E8M0, pl.MX_B_NN
        ] = routed_w2_scale[r]
        routed_w3_scale_r: pl.Tensor[
            [N_LOCAL_EXPERTS * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0, pl.MX_B_NN
        ] = routed_w3_scale[r]
        shared_w1_scale_r: pl.Tensor[[D // MX_GROUP, MOE_INTER], pl.FP8E8M0, pl.MX_B_NN] = shared_w1_scale[r]
        shared_w2_scale_r: pl.Tensor[[MOE_INTER // MX_GROUP, D], pl.FP8E8M0, pl.MX_B_NN] = shared_w2_scale[r]
        shared_w3_scale_r: pl.Tensor[[D // MX_GROUP, MOE_INTER], pl.FP8E8M0, pl.MX_B_NN] = shared_w3_scale[r]
        l2_prefill_megamoe(
            previous[r], residual[r], prev_post_mix[r], prev_residual_mix[r], pre_mix[r],
            hc_ffn_fn[r], hc_ffn_scale[r], hc_ffn_base[r],
            norm_weight[r], gate_weight[r], correction_bias[r],
            routed_w1[r], routed_w1_scale_r, routed_w2[r], routed_w2_scale_r,
            routed_w3[r], routed_w3_scale_r, shared_w1[r], shared_w1_scale_r,
            shared_w2[r], shared_w2_scale_r, shared_w3[r], shared_w3_scale_r,
            moe_workspace, num_tokens, output[r], next_residual[r], next_post_mix[r],
            next_residual_mix[r],
            next_pre_mix[r], r, device=r,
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
    counts = torch.as_tensor(value, dtype=torch.int32).reshape(-1)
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



def build_slab_specs(counts, *, token_bias=False, balanced_routing=False):
    """Build independent nonzero prompt rows per rank with bounded MoE weights."""
    specs = build_tensor_specs(MOE_TOKENS)
    generator = torch.Generator().manual_seed(73)
    hidden = torch.randn(EP_SIZE, SLAB_CAPACITY, HC_MULT, D, generator=generator).bfloat16().float()
    pre = torch.sigmoid(torch.randn(EP_SIZE, SLAB_CAPACITY, HC_MULT, generator=generator)) + M.hc_eps
    token_names = {"x_hc", "pre_mix", "next_pre_mix"}
    for spec in specs:
        if spec.name in token_names:
            spec.shape[1] = SLAB_CAPACITY
        if spec.name == "x_hc":
            spec.init_value = hidden
        elif spec.name == "pre_mix":
            spec.init_value = pre
        elif spec.name == "num_tokens":
            spec.init_value = counts
        elif spec.name == "correction_bias" and balanced_routing:
            slots = torch.arange(SLAB_CAPACITY * TOPK).view(1, SLAB_CAPACITY, TOPK)
            rank_offsets = torch.arange(EP_SIZE).view(EP_SIZE, 1, 1)
            experts = (slots + rank_offsets) % N_EXPERTS
            bias = torch.full((EP_SIZE, SLAB_CAPACITY, N_EXPERTS), -1.0, dtype=torch.float32)
            bias.scatter_(2, experts, 4.0)
            spec.shape = [EP_SIZE, SLAB_CAPACITY * N_EXPERTS]
            spec.init_value = bias.flatten(1)
        elif spec.name == "correction_bias" and token_bias:
            text_bias = _route_bias()
            vision_bias = text_bias.roll(TOPK)
            image_rows = torch.arange(SLAB_CAPACITY) % 3 == 1
            bias = prepare_routing_bias(text_bias, vision_bias, image_rows, SLAB_CAPACITY)
            spec.shape = [EP_SIZE, SLAB_CAPACITY * N_EXPERTS]
            spec.init_value = bias.repeat(EP_SIZE, 1)
    return specs


def _golden_moe_core(tensors):
    import torch

    from mega_moe import golden_expert_routed, golden_expert_shared, golden_weight_views
    tensors = golden_weight_views(tensors)
    from gate import golden_gate_normalized_core
    from quant import pack_mx_a_scale, unpack_mx_a_scale

    counts = _normalise_num_tokens(tensors.get("num_tokens", MOE_TOKENS))
    fp8 = _fp8_dtype()
    e8m0 = _e8m0_dtype()

    all_indices = []
    all_weights = []
    all_x_mx = []
    all_scale_packed = []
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
        all_indices.append(indices)
        all_weights.append(weights)
        all_x_mx.append(x_norm_mx)
        scale_bytes = x_norm_scale.view(torch.uint8).reshape(MOE_TOKENS, D // MX_GROUP)
        all_scale_logical.append(unpack_mx_a_scale(scale_bytes))
        all_scale_packed.append(x_norm_scale)
        all_shared.append(shared)

    send_counts = torch.zeros(EP_SIZE, EP_SIZE, N_LOCAL_EXPERTS, dtype=torch.int32)
    for src in range(EP_SIZE):
        for t in range(int(counts[src])):
            for k in range(TOPK):
                eid = int(all_indices[src][t, k].item())
                dst, local_e = divmod(eid, N_LOCAL_EXPERTS)
                send_counts[src, dst, local_e] += 1

    dst_recv_y = []
    for dst in range(EP_SIZE):
        recv_x = torch.zeros(N_LOCAL_EXPERTS, RECV_MAX, D, dtype=torch.uint8).view(fp8)
        recv_scale_logical = torch.zeros(N_LOCAL_EXPERTS * RECV_MAX, D // MX_GROUP, dtype=torch.uint8)
        recv_weights = torch.zeros(N_LOCAL_EXPERTS, RECV_MAX, dtype=torch.float32)
        recv_count = torch.zeros(N_LOCAL_EXPERTS, 1, dtype=torch.int32)
        slot_offsets = torch.zeros(EP_SIZE, N_LOCAL_EXPERTS, dtype=torch.int32)
        running = torch.zeros(N_LOCAL_EXPERTS, dtype=torch.int32)
        for src in range(EP_SIZE):
            slot_offsets[src] = running.clone()
            running = running + send_counts[src, dst]
        recv_count[:, 0] = running

        for src in range(EP_SIZE):
            cursors = torch.zeros(N_LOCAL_EXPERTS, dtype=torch.int32)
            for t in range(int(counts[src])):
                for k in range(TOPK):
                    eid = int(all_indices[src][t, k].item())
                    route_dst, local_e = divmod(eid, N_LOCAL_EXPERTS)
                    if route_dst != dst:
                        continue
                    slot = int(slot_offsets[src, local_e].item() + cursors[local_e].item())
                    cursors[local_e] += 1
                    recv_x[local_e, slot] = all_x_mx[src][t]
                    recv_scale_logical[local_e * RECV_MAX + slot] = all_scale_logical[src][t]
                    recv_weights[local_e, slot] = all_weights[src][t, k]

        recv_y = torch.zeros(N_LOCAL_EXPERTS, RECV_MAX, D, dtype=torch.bfloat16)
        golden_expert_routed({
            "recv_x": recv_x,
            "recv_mx_scale": pack_mx_a_scale(recv_scale_logical).view(e8m0),
            "recv_weights": recv_weights,
            "recv_expert_count": recv_count,
            "routed_w1_packed": tensors["routed_w1"][dst],
            "routed_w1_scale": tensors["routed_w1_scale"][dst],
            "routed_w3_packed": tensors["routed_w3"][dst],
            "routed_w3_scale": tensors["routed_w3_scale"][dst],
            "routed_w2_packed": tensors["routed_w2"][dst],
            "routed_w2_scale": tensors["routed_w2_scale"][dst],
            "recv_y": recv_y,
        })
        dst_recv_y.append(recv_y)

    output = torch.zeros(EP_SIZE, MOE_TOKENS, D, dtype=torch.bfloat16)
    for src in range(EP_SIZE):
        routed = torch.zeros(MOE_TOKENS * TOPK, D, dtype=torch.bfloat16)
        cursors = {}
        for t in range(int(counts[src])):
            for k in range(TOPK):
                eid = int(all_indices[src][t, k].item())
                dst, local_e = divmod(eid, N_LOCAL_EXPERTS)
                src_off = int(send_counts[:src, dst, local_e].sum().item())
                cursor = cursors.get((dst, local_e), 0)
                cursors[(dst, local_e)] = cursor + 1
                routed[t * TOPK + k] = dst_recv_y[dst][local_e, src_off + cursor]
        for t in range(int(counts[src])):
            acc = all_shared[src][t].float()
            for k in range(TOPK):
                acc = acc + routed[t * TOPK + k].float()
            output[src, t] = acc.to(torch.bfloat16)

    tensors["output"][:] = output


def golden_lazy_prefill_moe(tensors):
    """Apply the incoming lazy HC state and validate each expert slab."""
    residual = golden_mega_mhc(tensors, ("hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base"))
    # PreApply uses the BF16 post result, and RMS uses the BF16-rounded collapse.
    mix = tensors["pre_mix"].squeeze(-1)
    collapsed = residual[:, :, 0, :].float() * mix[:, :, 0, None]
    for lane in range(1, HC_MULT):
        collapsed = (collapsed.double() + residual[:, :, lane, :].double() * mix[:, :, lane, None].double()).float()
    collapsed = collapsed.bfloat16()
    normalized = torch.stack([
        golden_hc_norm(collapsed[rank], tensors["norm_weight"][rank])
        for rank in range(EP_SIZE)
    ])
    capacity = normalized.shape[1]
    tensors["output"].zero_()
    for offset in range(0, capacity, MOE_TOKENS):
        rows = min(MOE_TOKENS, capacity - offset)
        slab = dict(tensors)
        slab["normalized"] = torch.zeros(EP_SIZE, MOE_TOKENS, D, dtype=torch.bfloat16)
        slab["normalized"][:, :rows].copy_(normalized[:, offset:offset + rows])
        slab["num_tokens"] = (tensors["num_tokens"] - offset).clamp(0, rows)
        slab["output"] = torch.zeros_like(slab["normalized"])
        if tensors["correction_bias"].shape[1] > N_EXPERTS:
            bias = torch.zeros(EP_SIZE, MOE_TOKENS, N_EXPERTS)
            source_bias = tensors["correction_bias"].view(EP_SIZE, capacity, N_EXPERTS)
            bias[:, :rows].copy_(source_bias[:, offset:offset + rows])
            slab["correction_bias"] = bias.flatten(1)
        _golden_moe_core(slab)
        tensors["output"][:, offset:offset + rows].copy_(slab["output"][:, :rows])


def _compare_local_moe_output(num_tokens):
    """Compare the complete local-token output for every EP rank."""
    from golden.validation import ratio_reldiff

    counts = _normalise_num_tokens(num_tokens)
    base_compare = ratio_reldiff(diff_thd=3e-3, pct_thd=0.02)
    max_abs_diff = 0.25

    def compare_region(actual, expected, **kwargs):
        ok, message = base_compare(actual, expected, **kwargs)
        if not ok:
            return False, message
        actual_f = actual.float()
        expected_f = expected.float()
        abs_diff = (actual_f - expected_f).abs()
        worst_flat = int(abs_diff.flatten().argmax().item())
        worst_abs = float(abs_diff.flatten()[worst_flat].item())
        if worst_abs > max_abs_diff:
            actual_value = float(actual_f.flatten()[worst_flat].item())
            expected_value = float(expected_f.flatten()[worst_flat].item())
            return False, (
                f"    worst absolute diff={worst_abs:.6g} at flat index "
                f"{worst_flat}: actual={actual_value:.8g}, "
                f"expected={expected_value:.8g}; exceeds "
                f"max_abs_diff={max_abs_diff:.6g}"
            )
        return True, ""

    def compare(actual, expected, **kwargs):
        if actual.shape != expected.shape:
            return False, (
                f"    output shape mismatch: actual={tuple(actual.shape)} "
                f"expected={tuple(expected.shape)}"
            )
        # Validate the active prefixes against the fixture counts.
        inputs = kwargs.get("inputs", {})
        if "num_tokens" in inputs:
            try:
                runtime_counts = _normalise_num_tokens(inputs["num_tokens"])
            except (TypeError, ValueError) as exc:
                return False, f"    invalid num_tokens: {exc}"
            if not torch.equal(runtime_counts, counts):
                return False, (
                    "    num_tokens changed between fixture and comparator: "
                    f"expected={counts.tolist()} actual={runtime_counts.tolist()}"
                )
        for rank, active in enumerate(counts.tolist()):
            if active:
                ok, message = compare_region(actual[rank:rank + 1, :active], expected[rank:rank + 1, :active], **kwargs)
                if not ok:
                    return False, (
                        f"    rank {rank} active rows [:{active}] left the "
                        f"MoE budget\n{message}"
                    )
            for row in range(active, MOE_TOKENS):
                ok, message = compare_region(
                    actual[rank:rank + 1, row:row + 1],
                    expected[rank:rank + 1, row:row + 1],
                    **kwargs,
                )
                if not ok:
                    return False, (
                        f"    rank {rank} padded row {row} left the "
                        f"padding budget\n{message}"
                    )
        return True, ""

    compare.__name__ = f"compare_local_moe_output(num_tokens={counts.tolist()})"
    return compare


if __name__ == "__main__":
    from golden import ratio_allclose, ratio_reldiff, run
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
    parser.add_argument("--entry", choices=("local", "slabs"), default=_entry_options.entry)
    parser.add_argument("--slab-capacity", type=int, default=SLAB_CAPACITY)
    parser.add_argument("--tokens", type=int, default=MOE_TOKENS)
    parser.add_argument("--num-tokens", type=int, default=SLAB_CAPACITY - 1 if VALIDATE_SLABS else MOE_TOKENS)
    parser.add_argument(
        "--num-tokens-per-rank", type=str, default=None,
        help="comma-separated local counts (overrides --num-tokens)",
    )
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
    routing.add_argument("--token-bias", action="store_true", help="mixed text/vision routing in slab validation")
    routing.add_argument("--balanced-routing", action="store_true", help="spread slab rows evenly across experts")
    args = parser.parse_args()
    if (args.token_bias or args.balanced_routing) and not VALIDATE_SLABS:
        parser.error("--token-bias and --balanced-routing require --entry slabs")

    torch.manual_seed(args.seed)
    device_ids = [int(d) for d in args.device.split(",") if d != ""]
    if len(device_ids) != EP_SIZE:
        raise SystemExit(f"need exactly {EP_SIZE} device ids for EP{EP_SIZE}, got {device_ids}")
    if args.ep != EP_SIZE:
        raise SystemExit(
            "--ep are parsed by config.py before argparse; run the module "
            "with the desired values, for example `python models/deepseek_v4_1_flash/prefill_moe.py --ep 8 ...`"
        )

    entry = l3_prefill_megamoe
    if args.num_tokens_per_rank is None:
        count_value = args.num_tokens
    else:
        try:
            count_value = [int(value) for value in args.num_tokens_per_rank.split(",")]
        except ValueError as exc:
            raise SystemExit(
                "--num-tokens-per-rank must be comma-separated integers"
            ) from exc
    if VALIDATE_SLABS:
        if SLAB_CAPACITY <= 0:
            parser.error("--slab-capacity must be positive")
        counts = torch.as_tensor(count_value, dtype=torch.int32).reshape(-1)
        if counts.numel() == 1:
            counts = counts.expand(EP_SIZE).clone()
        if counts.numel() != EP_SIZE or bool(((counts < 0) | (counts > SLAB_CAPACITY)).any()):
            parser.error("slab counts must provide an active prefix in [0, capacity] per rank")
        specs = build_slab_specs(counts, token_bias=args.token_bias, balanced_routing=args.balanced_routing)
    else:
        try:
            counts = _normalise_num_tokens(count_value)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        specs = build_tensor_specs(counts)
    specs = build_stacked_hc_specs(specs, entry.param_names, 73, residual_name="x_hc", pre_mix_name="pre_mix")
    if VALIDATE_SLABS:
        output_compare = compare_active_moe_rows(counts, ratio_reldiff(diff_thd=3e-3, pct_thd=0.02), zero_tail=True)
    else:
        output_compare = _compare_local_moe_output(counts)
    compare_fn = {
        "next_pre_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
        "next_post_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
        "next_residual_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
        "next_residual": ratio_allclose(atol=5e-4, rtol=8e-3),
        "output": output_compare,
    }

    result = run(
        a5_default_runtime="host_build_graph",
        fn=entry,
        specs=specs,
        golden_fn=golden_lazy_prefill_moe,
        golden_data=args.golden_data,
        save_data=args.save_data,
        compile_only=args.compile_only,
        runtime_dir=args.runtime_dir,
        config=dict(
            dump_passes=args.dump_passes,
            distributed_config=DistributedConfig(
                device_ids=device_ids,
                num_sub_workers=0,
            ),
            backend_type=args.backend_type,
            execution_mode=args.execution_mode,
            enable_dep_gen=args.enable_dep_gen,
            enable_chip_swimlane=args.enable_chip_swimlane,
            # Resident prefill heap capacity.
            ring_heap=2 * 1024**3,
            log_level=args.log_level,
        ),
        rtol=1e-3,
        atol=1e-3,
        compare_fn=compare_fn,
    )
    if not result.passed:
        raise SystemExit(result.error or 1)


def make_prefill_megamoe(capacity, local_experts, *, reference=False):
    """Bind the Prefill MoE functions to the chunk shape."""
    if not reference:
        return prefill_megamoe, prefill_megamoe_slabs

    native = specialize_prefill_megamoe(local_experts, TOPK, capacity, reference=True)

    @pl.jit.inline(auto_scope=False)
    def prefill_megamoe_reference(
        normalized: pl.Tensor, gate_weight: pl.Tensor, correction_bias: pl.Tensor,
        routed_w1: pl.Tensor, routed_w1_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
        routed_w2: pl.Tensor, routed_w2_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
        routed_w3: pl.Tensor, routed_w3_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
        shared_w1: pl.Tensor, shared_w1_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
        shared_w2: pl.Tensor, shared_w2_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
        shared_w3: pl.Tensor, shared_w3_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
        output: pl.Tensor[[MOE_TOKENS, D], pl.BF16],
        moe_workspace: pld.DistributedTensor, num_tokens: pl.Scalar[pl.INT32],
        source_row: pl.Scalar[pl.INDEX],
    ):
        indices = pl.create_tensor([MOE_TOKENS, TOPK], dtype=pl.INT32)
        weights = pl.create_tensor([MOE_TOKENS, TOPK], dtype=pl.FP32)
        route_tokens(
            normalized, gate_weight, correction_bias, num_tokens, indices, weights,
            n_experts=EP_SIZE * local_experts, topk=TOPK, capacity=MOE_TOKENS, fused_prefill=True,
        )
        # The workspace dependency orders both expert reads after MegaMHC.
        with pl.spmd(pl.system.available_cluster_count(), sync_start=True, name_hint="megamoe") as ready:
            native(
                indices, normalized, weights,
                routed_w1, routed_w1_scale, routed_w3, routed_w3_scale, routed_w2, routed_w2_scale,
                shared_w1, shared_w1_scale, shared_w3, shared_w3_scale, shared_w2, shared_w2_scale,
                moe_workspace, output, num_tokens, source_row,
            )
        return ready

    @pl.jit.inline(auto_scope=False)
    def prefill_megamoe_slabs_reference(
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
        reuse_ready: pl.Scalar[pl.TASK_ID],
        payload_offset: pl.constexpr, scale_offset: pl.constexpr,
        capacity: pl.constexpr, local_experts: pl.constexpr,
        active_mhc_only: pl.constexpr,
    ):
        """Normalize, publish, and run the reference kernel on one full slab."""
        ffn_rows = pl.tensor.dim(previous, 0)
        normalized = pl.create_tensor([ffn_rows, D], dtype=pl.BF16)
        if active_mhc_only:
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

        round_completion = pl.array.create(1, pl.TASK_ID)
        round_completion[0] = reuse_ready
        row_ids = pl.create_tensor([MOE_TOKENS], dtype=pl.INT32)
        physical_rows = pl.min(capacity, pl.min(ffn_rows, pl.tensor.dim(output, 0)))
        for offset in pl.range(0, capacity, MOE_TOKENS):
            rows = pl.max(0, pl.min(MOE_TOKENS, physical_rows - offset))
            active = pl.max(0, pl.min(rows, num_tokens - offset))
            full_slab = rows == MOE_TOKENS
            with pl.scope():
                with pl.spmd(1, name_hint="prefill_moe_rows", deps=[round_completion[0]]) as rows_ready:
                    writer = pl.tile.get_block_idx()
                    for row in pl.range(writer, MOE_TOKENS):
                        source_row = pl.cast(-1, pl.INT32)
                        if row < active:
                            source_row = pl.cast(offset + row, pl.INT32)
                        pl.write(row_ids, [row], source_row)
                bias_rows = pl.min(pl.tensor.dim(correction_bias, 0) // (EP_SIZE * local_experts), MOE_TOKENS)
                bias_tile_rows = bias_rows
                if bias_rows > 1:
                    bias_tile_rows = (bias_rows + 15) // 16 * 16
                round_bias = pl.create_tensor([bias_tile_rows * EP_SIZE * local_experts], dtype=pl.FP32)
                gather_routing_bias(
                    correction_bias, row_ids, round_bias, rows_ready, n_experts=EP_SIZE * local_experts, refresh_row_ids=True,
                )
                if full_slab:
                    round_source = pl.slice(normalized, [MOE_TOKENS, D], [offset, 0])
                    round_output = pl.slice(output, [MOE_TOKENS, D], [offset, 0])
                else:
                    # The gate's fixed M tile reads a full physical slab.
                    round_source = pl.create_tensor([MOE_TOKENS, D], dtype=pl.BF16)
                    round_output = pl.create_tensor([MOE_TOKENS, D], dtype=pl.BF16)
                    with pl.spmd(32, name_hint="prefill_moe_tail_input"):
                        worker = pl.tile.get_block_idx()
                        for row in pl.range(worker, MOE_TOKENS, 32):
                            if row < rows:
                                round_source[row:row + 1, :] = normalized[offset + row:offset + row + 1, :]
                            else:
                                round_source[row:row + 1, :] = pl.full([1, D], dtype=pl.BF16, value=0.0)
                ready = prefill_megamoe_reference(
                    round_source, gate_weight, round_bias,
                    routed_w1, routed_w1_scale, routed_w2, routed_w2_scale, routed_w3, routed_w3_scale,
                    shared_w1, shared_w1_scale, shared_w2, shared_w2_scale, shared_w3, shared_w3_scale,
                    round_output, moe_workspace, active, offset,
                )
                if full_slab:
                    round_completion[0] = ready
                else:
                    with pl.spmd(32, name_hint="prefill_moe_results", deps=[ready]) as copied:
                        worker = pl.tile.get_block_idx()
                        for row in pl.range(worker, rows, 32):
                            output[offset + row:offset + row + 1, :] = round_output[row:row + 1, :]
                    round_completion[0] = copied
        return round_completion[0]

    return prefill_megamoe_reference, prefill_megamoe_slabs_reference
