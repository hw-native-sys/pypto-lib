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
"""Compact active experts and evaluate intermediate-sharded MXFP4 routed and MXFP8 shared projections."""

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "models.deepseek_v4_1_flash_lowlat"


import pypto.language as pl
import pypto.language.distributed as pld
import torch
import torch.nn.functional as F

from .comm_mesh import MESH_SIGNAL_ROWS, MESH_WINDOW_ROWS, all_reduce_mesh_hc_post_collapse, clear_mesh_signals
from .config import (
    D,
    FLASH,
    MOE_INTER_LOCAL,
    ROUTED_INTER_TILE,
    ROUTED_W13_PANEL_BYTES,
    ROUTED_W13_PANELS,
    ROUTED_W2_N_TILE,
    ROUTED_W2_PANEL_BYTES,
    ROUTED_W2_PANELS,
    T,
    T_PAD,
    TP_SIZE,
    W2_K,
)
from .gate import GATE_N_TILE, GATE_T_TILE, _gate_project, reference_routes, route_and_compact, select_compact_resident
from .gemm import mx_projection_tile
from .hc import (
    HC_COL_TILE, HC_PARTIAL_STRIDE, MOE_LINEAR_K_TILE, MOE_LINEAR_T_TILE, hc_linear, hc_moe_norm,
    hc_norm_quant_from_collapsed, hc_sinkhorn,
)
from .qkv_proj_rope import qkv_quant_into
from .quant import (
    MX_GROUP,
    _quantize_mxfp8_activation,
    decode_e8m0,
    golden_mx_a_codes,
    interleave_w13,
    pack_fp4_w13_lanes,
    pack_mx_b_scale_banks,
    split_w13,
    unpack_fp4_w13_lanes,
    unpack_fp4_panels,
    unpack_fp8_nz,
    unpack_mx_b_scale,
)

from .routed_expert import mega_moe

HC_MULT = FLASH.hc_mult
LIMIT = FLASH.swiglu_limit
INTER_TILE = ROUTED_INTER_TILE
SHARED_K_TILE = 640
OUT_TILE = ROUTED_W2_N_TILE
MIX_HC = FLASH.mix_hc
CASE_EXPERTS = 8
FRONTEND_EXPERTS = FLASH.n_routed_experts
FRONTEND_INTERMEDIATE = FLASH.moe_intermediate_size // 8
FRONTEND_WIDTH = (FRONTEND_INTERMEDIATE + INTER_TILE - 1) // INTER_TILE * INTER_TILE
FRONTEND_STEPS = 2
TOPK = FLASH.num_experts_per_tok


@pl.jit.inline(auto_scope=False)
def _shared_projection(
    x: pl.Tensor, x_scale: pl.Tensor, weight: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ], scale: pl.Tensor,
    col: pl.Scalar[pl.INDEX], output: pl.Tensor, n_tile: pl.constexpr, intermediate: pl.constexpr,
):
    if intermediate % n_tile != 0 and col + n_tile > intermediate:
        tail = mx_projection_tile(x, x_scale, weight, scale, 0, 0, col, D, SHARED_K_TILE, 32, banks=1, batched_nz=False, scale_slot=0)
        pl.store(tail, [0, col], output)
    else:
        acc = mx_projection_tile(x, x_scale, weight, scale, 0, 0, col, D, SHARED_K_TILE, n_tile, banks=1, batched_nz=False, scale_slot=0)
        pl.store(acc, [0, col], output)
    return output


@pl.jit.inline(auto_scope=False)
def _shared_swiglu_tile(
    shared_g: pl.Tensor, shared_u: pl.Tensor, col: pl.Scalar[pl.INDEX], inter_tile: pl.constexpr,
    payload: pl.Tensor, backing: pl.Tensor,
):
    g = pl.load(shared_g, [0, col], [T_PAD, inter_tile])
    u = pl.load(shared_u, [0, col], [T_PAD, inter_tile])
    g = pl.minimum(pl.cast(g, pl.FP32), LIMIT)
    u = pl.maximum(pl.minimum(pl.cast(u, pl.FP32), LIMIT), -LIMIT)
    sigmoid = pl.recip(pl.add(pl.exp(pl.mul(g, -1.0)), 1.0))
    hidden_tile = pl.mul(pl.mul(g, sigmoid), u)
    if inter_tile < INTER_TILE:
        padded = pl.tile.full([T_PAD, INTER_TILE], dtype=pl.FP32, value=0.0)
        values = pl.tile.assemble(padded, hidden_tile, [0, 0])
    else:
        values = hidden_tile
    data, scale = pl.quant_mx(values, group_axis=1, quant_scale_alg="ocp")
    pl.store(data, [0, col], payload)
    pl.store(pl.reshape(scale, [1, 32]), [0, col // 2], backing)
    return payload, backing


@pl.jit.inline(auto_scope=False)
def shared_expert_activations(
    x: pl.Tensor, x_scale: pl.Tensor, w1: pl.Tensor, s1: pl.Tensor, w3: pl.Tensor, s3: pl.Tensor,
    payload: pl.Tensor, backing: pl.Tensor, n_tile: pl.constexpr, intermediate: pl.constexpr,
):
    shared_width = (intermediate + INTER_TILE - 1) // INTER_TILE * INTER_TILE
    columns = shared_width // INTER_TILE
    projection_columns = (intermediate + n_tile - 1) // n_tile
    workers = pl.min(pl.system.available_cluster_count(), 2 * projection_columns)
    shared_g = pl.create_tensor([T_PAD, shared_width], dtype=pl.BF16)
    shared_u = pl.create_tensor([T_PAD, shared_width], dtype=pl.BF16)
    w1_nz: pl.Tensor[w1.shape, pl.FP8E4M3FN, pl.NZ] = w1[:]
    w3_nz: pl.Tensor[w3.shape, pl.FP8E4M3FN, pl.NZ] = w3[:]
    for worker in pl.spmd(workers, name_hint="shared_w13", sync_start=True, allow_early_resolve=True):
        for job in pl.range(worker, 2 * projection_columns, pl.tile.get_block_num()):
            col = job % projection_columns * n_tile
            if job < projection_columns:
                _shared_projection(x, x_scale, w1_nz, s1, col, shared_g, n_tile, intermediate)
            else:
                _shared_projection(x, x_scale, w3_nz, s3, col, shared_u, n_tile, intermediate)

    for block in pl.spmd(columns, name_hint="shared_swiglu_quant", allow_early_resolve=True):
        col = block * INTER_TILE
        if intermediate % INTER_TILE != 0 and col + INTER_TILE > intermediate:
            _shared_swiglu_tile(shared_g, shared_u, col, 32, payload, backing)
        else:
            _shared_swiglu_tile(shared_g, shared_u, col, INTER_TILE, payload, backing)
    return payload, backing


@pl.jit.inline(auto_scope=False)
def _resident_moe_frontend(
    collapsed: pl.Tensor, sq_partials: pl.Tensor, norm: pl.Tensor, tokens: pl.Scalar[pl.INT32],
    gate_w: pl.Tensor, bias: pl.Tensor,
    w1: pl.Tensor, s1: pl.Tensor, w3: pl.Tensor, s3: pl.Tensor,
    normalized: pl.Tensor, payload: pl.Tensor, backing: pl.Tensor, inv_rms: pl.Tensor,
    active_experts: pl.Tensor, coefficients: pl.Tensor, count: pl.Tensor, gate_counter: pl.Tensor,
    shared_payload: pl.Tensor, shared_backing: pl.Tensor,
    experts: pl.constexpr, slots: pl.constexpr, intermediate: pl.constexpr,
):
    hc_norm_quant_from_collapsed(
        collapsed, sq_partials, norm, tokens, normalized, payload, backing, inv_rms, gate_counter,
        True, True, init_gate_counter=True,
    )
    shared_expert_activations(
        payload, backing, w1, s1, w3, s3, shared_payload, shared_backing, 32, intermediate,
    )
    logits = _gate_project(normalized, gate_w, pl.cast(tokens, pl.INDEX), experts, GATE_N_TILE)
    select_compact_resident(logits, bias, active_experts, coefficients, count, gate_counter, slots, experts)
    return shared_payload, shared_backing


@pl.jit.inline(auto_scope=False)
def moe_tp(
    residual: pl.Tensor, pre_mix: pl.Tensor, function: pl.Tensor, scale: pl.Tensor, base: pl.Tensor,
    norm: pl.Tensor, gate_w: pl.Tensor, bias: pl.Tensor,
    w13: pl.Tensor, s13: pl.Tensor, w2: pl.Tensor, s2: pl.Tensor,
    shared_w1: pl.Tensor, shared_s1: pl.Tensor, shared_w2: pl.Tensor, shared_s2: pl.Tensor,
    shared_w3: pl.Tensor, shared_s3: pl.Tensor,
    next_mix: pl.Tensor, output: pl.Tensor,
    mesh_window: pld.DistributedTensor, mesh_signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32], tokens: pl.Scalar[pl.INT32],
    experts: pl.constexpr, topk: pl.constexpr, rows: pl.constexpr, slots: pl.constexpr,
    collapsed: pl.Tensor, sq_partials: pl.Tensor, next_collapsed: pl.Tensor, next_sq: pl.Tensor,
    emit_collapse: pl.Scalar[pl.BOOL], active_only: pl.constexpr,
):
    resident_target = active_only and TP_SIZE == 8 and experts == 384 and topk == 6
    active = pl.max(0, pl.min(pl.cast(tokens, pl.INDEX), T_PAD))
    bias_rows = pl.tensor.dim(bias, 0) // experts
    resident = resident_target and active == GATE_T_TILE and slots == 40
    resident = resident and (bias_rows == 1 or bias_rows >= GATE_T_TILE)
    resident = resident and pl.system.available_aiv_count() >= GATE_T_TILE
    normalized = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
    x = pl.create_tensor([T_PAD, D], dtype=pl.FP8E4M3FN)
    backing = pl.create_tensor([1, T_PAD * (D // 32)], dtype=pl.FP8E8M0)
    inv_rms = pl.create_tensor([T_PAD, 1], dtype=pl.FP32)
    active_experts = pl.create_tensor([1, slots], dtype=pl.INT32)
    coefficients = pl.create_tensor([slots, T_PAD], dtype=pl.FP32)
    count = pl.create_tensor([1], dtype=pl.INT32)
    shared_payload = pl.create_tensor([T_PAD, W2_K], dtype=pl.FP8E4M3FN)
    shared_backing = pl.create_tensor([1, T_PAD * (W2_K // MX_GROUP)], dtype=pl.FP8E8M0)
    if resident:
        gate_counter = pl.create_tensor([1, 16], dtype=pl.INT32)
        _resident_moe_frontend(
            collapsed, sq_partials, norm, tokens, gate_w, bias,
            shared_w1, shared_s1, shared_w3, shared_s3,
            normalized, x, backing, inv_rms, active_experts, coefficients, count, gate_counter,
            shared_payload, shared_backing, experts, slots, MOE_INTER_LOCAL,
        )
    else:
        if active_only:
            hc_norm_quant_from_collapsed(
                collapsed, sq_partials, norm, tokens, normalized, x, backing, inv_rms, normalized,
                write_bf16=True, emit_hc_inv_rms=True, init_gate_counter=False,
            )
        else:
            hc_moe_norm(residual, pre_mix, norm, tokens, normalized, inv_rms, active_only=active_only)
            qkv_quant_into(normalized, tokens, x, backing)
        shared_expert_activations(
            x, backing, shared_w1, shared_s1, shared_w3, shared_s3,
            shared_payload, shared_backing, INTER_TILE, MOE_INTER_LOCAL,
        )
        route_and_compact(normalized, gate_w, bias, tokens, active_experts, coefficients, count, slots, experts, topk)
    mixes = hc_linear(residual, function, MOE_LINEAR_T_TILE, MOE_LINEAR_K_TILE)
    post = pl.create_tensor([T_PAD, HC_MULT], dtype=pl.FP32)
    comb = pl.create_tensor([T_PAD, HC_MULT, HC_MULT], dtype=pl.FP32)
    hc_sinkhorn(inv_rms, mixes, scale, base, next_mix, post, comb)

    payload = pl.create_tensor([slots * T_PAD, W2_K], dtype=pl.FP8E4M3FN)
    scales = pl.create_tensor([slots, T_PAD * (W2_K // MX_GROUP)], dtype=pl.FP8E8M0)
    partial_bf16 = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
    shared_nz: pl.Tensor[shared_w2.shape, pl.FP8E4M3FN, pl.NZ] = shared_w2[:]
    with pl.spmd(pl.system.available_cluster_count(), name_hint="mega_moe", sync_start=True, allow_early_resolve=True):
        payload, scales, partial_bf16 = mega_moe(
            x, backing, w13, s13, w2, s2, active_experts, count, coefficients,
            shared_payload, shared_backing, shared_nz, shared_s2, payload, scales, partial_bf16,
        )
    if emit_collapse:
        mesh_done = all_reduce_mesh_hc_post_collapse(
            partial_bf16, residual, post, comb, output, mesh_window, mesh_signal, rank, epoch, rows,
            next_mix, next_collapsed, next_sq, active_only, collapse=True,
        )
    else:
        mesh_done = all_reduce_mesh_hc_post_collapse(
            partial_bf16, residual, post, comb, output, mesh_window, mesh_signal, rank, epoch, rows,
            next_mix, next_collapsed, next_sq, active_only, collapse=False,
        )
    return output, active_experts, coefficients, count, shared_backing, scales, mesh_done


def golden_routes(x, weight, bias, topk):
    return reference_routes(x.float() @ weight.float().T, bias, topk)


def _scaled_weight(weight, scale):
    return weight.float() * decode_e8m0(scale).repeat_interleave(MX_GROUP, 0)


def _shared_weights(shared):
    return [_scaled_weight(unpack_fp8_nz(w), unpack_mx_b_scale(s)) for w, s in zip(shared[::2], shared[1::2])]


def _routed_weights(routed, expert):
    w13, s13, w2, s2 = (bank[expert] for bank in routed)
    gate, up = unpack_fp4_w13_lanes(w13)
    k, n = gate.shape
    sg, su = split_w13(unpack_mx_b_scale(s13.reshape(k // MX_GROUP, 2 * n)))
    down = unpack_fp4_panels(w2)
    sd = unpack_mx_b_scale(s2.reshape(down.shape[0] // MX_GROUP, down.shape[1]))
    return _scaled_weight(gate, sg), _scaled_weight(down, sd), _scaled_weight(up, su)


def golden_swiglu(x, w1, w3, physical_width):
    x8, scale = _quantize_mxfp8_activation(x, scale_alg=0)
    value = (x8.float() * scale.unsqueeze(-1)).flatten(-2)
    g = (value @ w1).bfloat16().float().clamp(max=LIMIT)
    u = (value @ w3).bfloat16().float().clamp(-LIMIT, LIMIT)
    return F.pad(F.silu(g) * u, (0, physical_width - g.shape[-1]))


def golden_expert_partial(x, w1, w2, w3):
    h = golden_swiglu(x, w1, w3, w2.shape[0])
    h8, scale = _quantize_mxfp8_activation(h, scale_alg=0)
    return (h8.float() * scale.unsqueeze(-1)).flatten(-2) @ w2


def golden_moe_partial(x, indices, weights, routed, shared):
    result = golden_expert_partial(x, *_shared_weights(shared))
    for expert in dict.fromkeys(indices.flatten().tolist()):
        rows, routes = (indices == expert).nonzero(as_tuple=True)
        contribution = golden_expert_partial(x[rows], *_routed_weights(routed, expert))
        result.index_add_(0, rows, contribution * weights[rows, routes, None])
    return result.bfloat16()


@pl.jit
def moe_rank(
    residual: pl.Tensor[[T_PAD, HC_MULT, D], pl.FP32],
    mix: pl.Tensor[[T_PAD, HC_MULT], pl.FP32],
    function: pl.Tensor[[MIX_HC, HC_MULT * D], pl.FP32],
    scale: pl.Tensor[[3], pl.FP32],
    base: pl.Tensor[[MIX_HC], pl.FP32],
    norm: pl.Tensor[[D], pl.BF16],
    gate_w: pl.Tensor[[CASE_EXPERTS, D], pl.BF16],
    bias: pl.Tensor[[CASE_EXPERTS], pl.FP32],
    w13: pl.Tensor[[CASE_EXPERTS, ROUTED_W13_PANELS, 2, D // 2, ROUTED_W13_PANEL_BYTES], pl.UINT8],
    s13: pl.Tensor[[CASE_EXPERTS, (D // MX_GROUP) * (2 * W2_K)], pl.FP8E8M0],
    w2: pl.Tensor[[CASE_EXPERTS, ROUTED_W2_PANELS, W2_K, ROUTED_W2_PANEL_BYTES], pl.UINT8],
    s2: pl.Tensor[[CASE_EXPERTS, (W2_K // MX_GROUP) * D], pl.FP8E8M0],
    shared_w1: pl.Tensor[[D, MOE_INTER_LOCAL], pl.FP8E4M3FN],
    shared_s1: pl.Tensor[[(D // 32), MOE_INTER_LOCAL], pl.FP8E8M0],
    shared_w2: pl.Tensor[[W2_K, D], pl.FP8E4M3FN],
    shared_s2: pl.Tensor[[(W2_K // 32), D], pl.FP8E8M0],
    shared_w3: pl.Tensor[[D, MOE_INTER_LOCAL], pl.FP8E4M3FN],
    shared_s3: pl.Tensor[[(D // 32), MOE_INTER_LOCAL], pl.FP8E8M0],
    mesh_window: pld.DistributedTensor,
    mesh_signal: pld.DistributedTensor,
    route_ids: pl.Out[pl.Tensor[[1, 40], pl.INT32]],
    route_coeff: pl.Out[pl.Tensor[[40, T_PAD], pl.FP32]],
    route_count: pl.Out[pl.Tensor[[1], pl.INT32]],
    tail_scales: pl.Out[pl.Tensor[[2, 32], pl.FP8E8M0]],
    next_mix: pl.Out[pl.Tensor[[T_PAD, HC_MULT], pl.FP32]],
    output: pl.Out[pl.Tensor[[T_PAD, HC_MULT, D], pl.FP32]],
    next_collapsed: pl.Out[pl.Tensor[[1, D], pl.BF16]],
    next_sq: pl.Out[pl.Tensor[[1, D // HC_COL_TILE, HC_PARTIAL_STRIDE], pl.FP32]],
    rank: pl.Scalar[pl.INT32],
):
    collapsed = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
    squares = pl.create_tensor([T_PAD, D // HC_COL_TILE, HC_PARTIAL_STRIDE], dtype=pl.FP32)
    output, ids, coeff, count, shared_scales, routed_scales, _ = moe_tp(
        residual, mix, function, scale, base, norm, gate_w, bias, w13, s13, w2, s2,
        shared_w1, shared_s1, shared_w2, shared_s2, shared_w3, shared_s3, next_mix, output,
        mesh_window, mesh_signal, rank, 1, T, CASE_EXPERTS, TOPK, T, 40,
        collapsed, squares, collapsed, squares, True, active_only=False,
    )
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="inspect_expert_routes"):
        route_ids[:, :] = ids[:, :]
        route_coeff[:, :] = coeff[:, :]
        pl.write(route_count, [0], pl.read(count, [0]))
        col = (W2_K - INTER_TILE) // 2
        tail_scales[0:1, :] = shared_scales[0:1, col:col + 32]
        tail_scales[1:2, :] = routed_scales[0:1, col:col + 32]
    decode_mix = pl.create_tensor([T_PAD, HC_MULT], dtype=pl.FP32)
    decode_output = pl.create_tensor([T_PAD, HC_MULT, D], dtype=pl.FP32)
    decode_collapsed = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
    decode_sq = pl.create_tensor([T_PAD, D // HC_COL_TILE, HC_PARTIAL_STRIDE], dtype=pl.FP32)
    moe_tp(
        output, next_mix, function, scale, base, norm, gate_w, bias, w13, s13, w2, s2,
        shared_w1, shared_s1, shared_w2, shared_s2, shared_w3, shared_s3, decode_mix, decode_output,
        mesh_window, mesh_signal, rank, 2, 1, CASE_EXPERTS, TOPK, 1, 40,
        collapsed, squares, decode_collapsed, decode_sq, True, active_only=True,
    )
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="inspect_decode_collapse"):
        next_collapsed[:, :] = decode_collapsed[0:1, :]
        next_sq[:, :, :] = decode_sq[0:1, :, :]
    anchor = pl.reshape(next_collapsed, [D])
    clear_mesh_signals(anchor, mesh_signal, MESH_SIGNAL_ROWS)
    return route_ids, route_coeff, route_count, tail_scales, next_mix, output, next_collapsed, next_sq


@pl.jit
def resident_frontend_test(
    frontend_x: pl.Tensor[[FRONTEND_STEPS, T_PAD, D], pl.BF16],
    frontend_sq: pl.Tensor[[FRONTEND_STEPS, T_PAD, D // HC_COL_TILE, HC_PARTIAL_STRIDE], pl.FP32],
    frontend_gate: pl.Tensor[[FRONTEND_EXPERTS, D], pl.BF16],
    frontend_bias: pl.Tensor[[FRONTEND_EXPERTS], pl.FP32],
    frontend_w1: pl.Tensor[[D, FRONTEND_INTERMEDIATE], pl.FP8E4M3FN],
    frontend_s1: pl.Tensor[[D // MX_GROUP, FRONTEND_INTERMEDIATE], pl.FP8E8M0],
    frontend_w3: pl.Tensor[[D, FRONTEND_INTERMEDIATE], pl.FP8E4M3FN],
    frontend_s3: pl.Tensor[[D // MX_GROUP, FRONTEND_INTERMEDIATE], pl.FP8E8M0],
    norm: pl.Tensor[[D], pl.BF16],
    frontend_ids: pl.Out[pl.Tensor[[FRONTEND_STEPS, 1, 40], pl.INT32]],
    frontend_coeff: pl.Out[pl.Tensor[[FRONTEND_STEPS, 40, T_PAD], pl.FP32]],
    frontend_count: pl.Out[pl.Tensor[[FRONTEND_STEPS, 1], pl.INT32]],
    frontend_credits: pl.Out[pl.Tensor[[FRONTEND_STEPS, 1], pl.INT32]],
    frontend_shared: pl.Out[pl.Tensor[[FRONTEND_STEPS, T_PAD, FRONTEND_WIDTH], pl.FP8E4M3FN]],
    frontend_scales: pl.Out[pl.Tensor[[FRONTEND_STEPS, 1, T_PAD * (FRONTEND_WIDTH // MX_GROUP)], pl.FP8E8M0]],
):
    gate_counter = pl.create_tensor([1, 16], dtype=pl.INT32)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="poison_gate_counter"):
        pl.store(pl.tile.full([1, 16], dtype=pl.INT32, value=23), [0, 0], gate_counter)

    for step in pl.unroll(FRONTEND_STEPS):
        normalized = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
        x = pl.create_tensor([T_PAD, D], dtype=pl.FP8E4M3FN)
        backing = pl.create_tensor([1, T_PAD * (D // MX_GROUP)], dtype=pl.FP8E8M0)
        inv_rms = pl.create_tensor([T_PAD, 1], dtype=pl.FP32)
        shared = pl.create_tensor([T_PAD, FRONTEND_WIDTH], dtype=pl.FP8E4M3FN)
        scales = pl.create_tensor([1, T_PAD * (FRONTEND_WIDTH // MX_GROUP)], dtype=pl.FP8E8M0)
        _resident_moe_frontend(
            frontend_x[step], frontend_sq[step], norm, pl.cast(GATE_T_TILE, pl.INT32),
            frontend_gate, frontend_bias, frontend_w1, frontend_s1, frontend_w3, frontend_s3,
            normalized, x, backing, inv_rms, frontend_ids[step], frontend_coeff[step], frontend_count[step],
            gate_counter, shared, scales, FRONTEND_EXPERTS, 40, FRONTEND_INTERMEDIATE,
        )
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="inspect_resident_frontend"):
            frontend_shared[step, :, :] = shared[:, :]
            frontend_scales[step, :, :] = scales[:, :]
            pl.write(frontend_credits, [step, 0], pl.read(gate_counter, [0, 0]))
    return frontend_ids, frontend_coeff, frontend_count, frontend_credits, frontend_shared, frontend_scales


@pl.jit.host
def resident_frontend_validation(
    frontend_x: pl.Tensor[[FRONTEND_STEPS, T_PAD, D], pl.BF16],
    frontend_sq: pl.Tensor[[FRONTEND_STEPS, T_PAD, D // HC_COL_TILE, HC_PARTIAL_STRIDE], pl.FP32],
    frontend_gate: pl.Tensor[[FRONTEND_EXPERTS, D], pl.BF16],
    frontend_bias: pl.Tensor[[FRONTEND_EXPERTS], pl.FP32],
    frontend_w1: pl.Tensor[[D, FRONTEND_INTERMEDIATE], pl.FP8E4M3FN],
    frontend_s1: pl.Tensor[[D // MX_GROUP, FRONTEND_INTERMEDIATE], pl.FP8E8M0],
    frontend_w3: pl.Tensor[[D, FRONTEND_INTERMEDIATE], pl.FP8E4M3FN],
    frontend_s3: pl.Tensor[[D // MX_GROUP, FRONTEND_INTERMEDIATE], pl.FP8E8M0],
    norm: pl.Tensor[[D], pl.BF16],
    frontend_ids: pl.Out[pl.Tensor[[TP_SIZE, FRONTEND_STEPS, 1, 40], pl.INT32]],
    frontend_coeff: pl.Out[pl.Tensor[[TP_SIZE, FRONTEND_STEPS, 40, T_PAD], pl.FP32]],
    frontend_count: pl.Out[pl.Tensor[[TP_SIZE, FRONTEND_STEPS, 1], pl.INT32]],
    frontend_credits: pl.Out[pl.Tensor[[TP_SIZE, FRONTEND_STEPS, 1], pl.INT32]],
    frontend_shared: pl.Out[pl.Tensor[[TP_SIZE, FRONTEND_STEPS, T_PAD, FRONTEND_WIDTH], pl.FP8E4M3FN]],
    frontend_scales: pl.Out[pl.Tensor[[TP_SIZE, FRONTEND_STEPS, 1, T_PAD * (FRONTEND_WIDTH // MX_GROUP)], pl.FP8E8M0]],
):
    for rank in pl.range(TP_SIZE):
        resident_frontend_test(
            frontend_x, frontend_sq, frontend_gate, frontend_bias,
            frontend_w1, frontend_s1, frontend_w3, frontend_s3, norm,
            frontend_ids[rank], frontend_coeff[rank], frontend_count[rank], frontend_credits[rank],
            frontend_shared[rank], frontend_scales[rank], device=rank,
        )


@pl.jit.host
def moe_test(

    residual: pl.Tensor[[T_PAD, HC_MULT, D], pl.FP32],
    mix: pl.Tensor[[T_PAD, HC_MULT], pl.FP32],
    function: pl.Tensor[[MIX_HC, HC_MULT * D], pl.FP32],
    scale: pl.Tensor[[3], pl.FP32],
    base: pl.Tensor[[MIX_HC], pl.FP32],
    norm: pl.Tensor[[D], pl.BF16],
    gate_w: pl.Tensor[[CASE_EXPERTS, D], pl.BF16],
    bias: pl.Tensor[[CASE_EXPERTS], pl.FP32],
    w13: pl.Tensor[[TP_SIZE, CASE_EXPERTS, ROUTED_W13_PANELS, 2, D // 2, ROUTED_W13_PANEL_BYTES], pl.UINT8],
    s13: pl.Tensor[[TP_SIZE, CASE_EXPERTS, (D // MX_GROUP) * (2 * W2_K)], pl.FP8E8M0],
    w2: pl.Tensor[[TP_SIZE, CASE_EXPERTS, ROUTED_W2_PANELS, W2_K, ROUTED_W2_PANEL_BYTES], pl.UINT8],
    s2: pl.Tensor[[TP_SIZE, CASE_EXPERTS, (W2_K // MX_GROUP) * D], pl.FP8E8M0],
    shared_w1: pl.Tensor[[TP_SIZE, D, MOE_INTER_LOCAL], pl.FP8E4M3FN],
    shared_s1: pl.Tensor[[TP_SIZE, (D // 32), MOE_INTER_LOCAL], pl.FP8E8M0],
    shared_w2: pl.Tensor[[TP_SIZE, W2_K, D], pl.FP8E4M3FN],
    shared_s2: pl.Tensor[[TP_SIZE, (W2_K // 32), D], pl.FP8E8M0],
    shared_w3: pl.Tensor[[TP_SIZE, D, MOE_INTER_LOCAL], pl.FP8E4M3FN],
    shared_s3: pl.Tensor[[TP_SIZE, (D // 32), MOE_INTER_LOCAL], pl.FP8E8M0],
    route_ids: pl.Out[pl.Tensor[[TP_SIZE, 1, 40], pl.INT32]],
    route_coeff: pl.Out[pl.Tensor[[TP_SIZE, 40, T_PAD], pl.FP32]],
    route_count: pl.Out[pl.Tensor[[TP_SIZE, 1], pl.INT32]],
    tail_scales: pl.Out[pl.Tensor[[TP_SIZE, 2, 32], pl.FP8E8M0]],
    next_mix: pl.Out[pl.Tensor[[TP_SIZE, T_PAD, HC_MULT], pl.FP32]],
    output: pl.Out[pl.Tensor[[TP_SIZE, T_PAD, HC_MULT, D], pl.FP32]],
    next_collapsed: pl.Out[pl.Tensor[[TP_SIZE, 1, D], pl.BF16]],
    next_sq: pl.Out[pl.Tensor[[TP_SIZE, 1, D // HC_COL_TILE, HC_PARTIAL_STRIDE], pl.FP32]],
):
    mesh_window_buf = pld.alloc_window_buffer([MESH_WINDOW_ROWS, D], dtype=pl.BF16)
    mesh_signal_buf = pld.alloc_window_buffer([MESH_SIGNAL_ROWS, 32], dtype=pl.INT32)
    for rank in pl.range(TP_SIZE):
        mesh_window = pld.window(mesh_window_buf, [MESH_WINDOW_ROWS, D], dtype=pl.BF16)
        mesh_signal = pld.window(mesh_signal_buf, [MESH_SIGNAL_ROWS, 32], dtype=pl.INT32)
        moe_rank(
            residual, mix, function, scale,
            base, norm, gate_w, bias,
            w13[rank], s13[rank], w2[rank], s2[rank],
            shared_w1[rank], shared_s1[rank],
            shared_w2[rank], shared_s2[rank], shared_w3[rank], shared_s3[rank],
            mesh_window, mesh_signal, route_ids[rank], route_coeff[rank],
            route_count[rank], tail_scales[rank],
            next_mix[rank], output[rank], next_collapsed[rank], next_sq[rank], rank, device=rank,
        )


def golden_resident_frontend(tensors):
    from .hc import golden_hc_norm

    w1 = _scaled_weight(unpack_fp8_nz(tensors["frontend_w1"]), unpack_mx_b_scale(tensors["frontend_s1"]))
    w3 = _scaled_weight(unpack_fp8_nz(tensors["frontend_w3"]), unpack_mx_b_scale(tensors["frontend_s3"]))
    tensors["frontend_ids"].fill_(-1)
    tensors["frontend_coeff"].zero_()
    tensors["frontend_credits"].fill_(GATE_T_TILE - 1)
    for step in range(FRONTEND_STEPS):
        x = golden_hc_norm(tensors["frontend_x"][step, :GATE_T_TILE], tensors["norm"])
        ids, weights = golden_routes(x, tensors["frontend_gate"], tensors["frontend_bias"], TOPK)
        active = list(dict.fromkeys(ids.flatten().tolist()))
        tensors["frontend_ids"][:, step, 0, :len(active)] = torch.tensor(active)
        tensors["frontend_count"][:, step].fill_(len(active))
        for slot, expert in enumerate(active):
            rows, routes = (ids == expert).nonzero(as_tuple=True)
            tensors["frontend_coeff"][:, step, slot, rows] = weights[rows, routes]
        h = golden_swiglu(F.pad(x, (0, 0, 0, T_PAD - GATE_T_TILE)), w1, w3, FRONTEND_WIDTH)
        activation, _ = _quantize_mxfp8_activation(h, scale_alg=0)
        tensors["frontend_shared"][:, step].view(torch.uint8).copy_(activation.reshape_as(h).view(torch.uint8))
        tensors["frontend_scales"][:, step, 0].view(torch.uint8).copy_(golden_mx_a_codes(h))


def golden_moe(tensors):
    from .comm_mesh import golden_mesh
    from .hc import golden_hc_head_norm, golden_hc_mixes, golden_hc_post

    x = tensors["residual"]
    normalized = golden_hc_head_norm(x[:T], tensors["mix"][:T], tensors["norm"])
    indices, weights = golden_routes(normalized, tensors["gate_w"], tensors["bias"], TOPK)
    active = list(dict.fromkeys(indices.flatten().tolist()))
    tensors["route_count"].fill_(len(active))
    tensors["route_ids"].fill_(-1)
    tensors["route_ids"][:, 0, :len(active)] = torch.tensor(active)
    tensors["route_coeff"].zero_()
    for slot, expert in enumerate(active):
        rows, routes = (indices == expert).nonzero(as_tuple=True)
        tensors["route_coeff"][:, slot, rows] = weights[rows, routes]
    padded = F.pad(normalized, (0, 0, 0, T_PAD - T))
    partials = []
    for rank in range(TP_SIZE):
        routed = [tensors[name][rank] for name in ("w13", "s13", "w2", "s2")]
        shared = [tensors[f"shared_{kind}{i}"][rank] for i in (1, 2, 3) for kind in ("w", "s")]
        sw1, _, sw3 = _shared_weights(shared)
        rw1, _, rw3 = _routed_weights(routed, active[0])
        shared_h = golden_swiglu(padded, sw1, sw3, W2_K)
        routed_h = golden_swiglu(padded, rw1, rw3, W2_K)
        for bank, h in enumerate((shared_h, routed_h)):
            tensors["tail_scales"][rank, bank].view(torch.uint8)[:] = golden_mx_a_codes(h[:, -INTER_TILE:])
        partials.append(golden_moe_partial(normalized, indices, weights, routed, shared))
    summed = F.pad(golden_mesh(partials), (0, 0, 0, T_PAD - T))
    pre, post, comb = golden_hc_mixes(x, tensors["function"], tensors["scale"], tensors["base"])
    tensors["next_mix"][:] = pre
    updated = golden_hc_post(summed, x, post, comb)
    tensors["output"][:] = updated

    collapsed, updated = golden_decode_step(tensors, updated[:1], pre[:1])
    tensors["next_collapsed"][:] = collapsed
    tensors["next_sq"].zero_()
    tensors["next_sq"][..., 0] = collapsed.float().reshape(1, -1, HC_COL_TILE).square().sum(-1)
    tensors["next_sq"][..., 1] = updated.reshape(1, HC_MULT, -1, HC_COL_TILE).square().sum((1, 3))


def golden_decode_step(tensors, x, pre):
    from .comm_mesh import golden_mesh
    from .hc import golden_hc_collapse, golden_hc_head_norm, golden_hc_mixes, golden_hc_post

    normalized = golden_hc_head_norm(x, pre, tensors["norm"])
    indices, weights = golden_routes(normalized, tensors["gate_w"], tensors["bias"], TOPK)
    partials = []
    for rank in range(TP_SIZE):
        routed = [tensors[name][rank] for name in ("w13", "s13", "w2", "s2")]
        shared = [tensors[f"shared_{kind}{i}"][rank] for i in (1, 2, 3) for kind in ("w", "s")]
        partials.append(golden_moe_partial(normalized, indices, weights, routed, shared))
    pre, post, comb = golden_hc_mixes(x, tensors["function"], tensors["scale"], tensors["base"])
    updated = golden_hc_post(golden_mesh(partials), x, post, comb)
    collapsed = golden_hc_collapse(updated, pre).bfloat16()
    return collapsed, updated


def compare_decode_collapse(actual, expected, *, actual_outputs, inputs, **kwargs):
    """Check the second quantized step at its validated input, retaining end-to-end square checks."""
    from golden import ratio_allclose

    x = actual_outputs["output"][0, :1]
    pre = actual_outputs["next_mix"][0, :1]
    collapsed, _ = golden_decode_step(inputs, x, pre)
    compare = ratio_allclose(max_error_ratio=0)
    return compare(actual, collapsed.expand_as(expected), actual_outputs=actual_outputs, inputs=inputs, **kwargs)


def resident_frontend_inputs():
    from .quant import pack_fp8_nz, pack_mx_b_scale

    signs = torch.where(torch.arange(GATE_T_TILE) % 2 == 0, 1.0, -1.0)
    collapsed = torch.zeros(FRONTEND_STEPS, T_PAD, D, dtype=torch.bfloat16)
    collapsed[0, :GATE_T_TILE] = signs[:, None]
    collapsed[1, :GATE_T_TILE] = -signs[:, None]
    squares = torch.zeros(FRONTEND_STEPS, T_PAD, D // HC_COL_TILE, HC_PARTIAL_STRIDE)
    squares[:, :GATE_T_TILE, :, 0] = HC_COL_TILE
    gate = torch.zeros(FRONTEND_EXPERTS, D, dtype=torch.bfloat16)
    gate[:, 0] = torch.linspace(-0.75, 0.75, FRONTEND_EXPERTS)
    bias = torch.linspace(-0.02, 0.02, FRONTEND_EXPERTS)
    scales = torch.full((D // MX_GROUP, FRONTEND_INTERMEDIATE), 127, dtype=torch.uint8)
    packed_scales = pack_mx_b_scale(scales).view(torch.float8_e8m0fnu)
    w1 = torch.zeros(D, FRONTEND_INTERMEDIATE)
    w3 = torch.zeros_like(w1)
    columns = torch.arange(FRONTEND_INTERMEDIATE) % 4
    w1[0, :] = (columns + 1) * 0.25
    w3[0, :] = (columns + 2) * 0.25
    return dict(
        frontend_x=collapsed, frontend_sq=squares, frontend_gate=gate, frontend_bias=bias,
        frontend_w1=pack_fp8_nz(w1.to(torch.float8_e4m3fn)), frontend_s1=packed_scales,
        frontend_w3=pack_fp8_nz(w3.to(torch.float8_e4m3fn)), frontend_s3=packed_scales,
    )


def build_resident_frontend_specs():
    from .validation import operator_specs

    initial = resident_frontend_inputs()
    initial["norm"] = 1.0
    return operator_specs(resident_frontend_validation, initial)


def build_tensor_specs():
    from functools import cache

    from .validation import operator_specs, small_fp4_indices, small_fp4_panels, small_fp8, small_scale

    initial = dict(residual=torch.randn, mix=torch.rand, scale=0.2, base=torch.rand, norm=1.0)
    initial["function"] = lambda: torch.randn(MIX_HC, HC_MULT * D) / (HC_MULT * D)**0.5
    initial["gate_w"] = lambda: (torch.randn(CASE_EXPERTS, D) / D**0.5).bfloat16()
    initial["bias"] = torch.linspace(-0.3, 0.3, CASE_EXPERTS)
    pad = W2_K - MOE_INTER_LOCAL
    for i in (1, 2, 3):
        k, n = (W2_K, D) if i == 2 else (D, MOE_INTER_LOCAL)
        initial[f"shared_w{i}"] = lambda shape=(TP_SIZE, k, n): small_fp8(shape)
        initial[f"shared_s{i}"] = lambda shape=(TP_SIZE, k // MX_GROUP, n): small_scale(shape)

    @cache
    def routed_banks():
        prefix = (TP_SIZE, CASE_EXPERTS)

        def gate_up():
            codes = small_fp4_indices((*prefix, D, MOE_INTER_LOCAL), (0, pad))
            scales = torch.randint(119, 123, (*prefix, D // MX_GROUP, MOE_INTER_LOCAL), dtype=torch.uint8)
            return codes, F.pad(scales, (0, pad), value=127)

        w1, s1 = gate_up()
        w2 = small_fp4_panels((*prefix, MOE_INTER_LOCAL, D), OUT_TILE, (0, 0, 0, pad))
        s2 = torch.randint(119, 123, (*prefix, MOE_INTER_LOCAL // MX_GROUP, D), dtype=torch.uint8)
        s2 = F.pad(s2, (0, 0, 0, pad // MX_GROUP), value=127)
        w3, s3 = gate_up()
        return {
            "w13": pack_fp4_w13_lanes(w1, w3),
            "s13": pack_mx_b_scale_banks(interleave_w13(s1, s3)).view(torch.float8_e8m0fnu),
            "w2": w2,
            "s2": pack_mx_b_scale_banks(s2).view(torch.float8_e8m0fnu),
        }

    for name in ("w13", "s13", "w2", "s2"):
        initial[name] = lambda name=name: routed_banks()[name]
    return operator_specs(moe_test, initial)


def validate():
    from golden import ratio_allclose

    from .validation import exact_fp8_bytes, run_operator

    run_operator(moe_test, build_tensor_specs, golden_moe, rtol=0.015, atol=0.015,
                 compare_fn={"output": ratio_allclose(atol=0.015, rtol=0.015, max_error_ratio=1e-4),
                             "tail_scales": exact_fp8_bytes, "next_collapsed": compare_decode_collapse})
    run_operator(
        resident_frontend_validation, build_resident_frontend_specs, golden_resident_frontend,
        rtol=0.015, atol=0.015,
        compare_fn={"frontend_scales": exact_fp8_bytes, "frontend_shared": exact_fp8_bytes},
    )


if __name__ == "__main__":
    validate()
