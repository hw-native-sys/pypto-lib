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

from pathlib import Path

if __name__ == "__main__" and not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "models.deepseek_v4_1_flash_lowlat"

import pypto.language as pl
import pypto.language.distributed as pld
import torch
import torch.nn.functional as F
from pypto.runtime import pto_isa_include_dir

from .comm_mesh import (
    MESH_DIRECT, MESH_SIGNAL_ROWS, MESH_WINDOW_ROWS,
    all_reduce_mesh_hc_post_collapse, clear_mesh_signals, mesh_local_buffers,
)
from .config import (
    D,
    DSPARK_INCLUDE_DIR,
    FLASH,
    HAS_OUTER_CALENDAR_HASH,
    MOE_INTER_LOCAL,
    ROUTED_INTER_TILE,
    ROUTED_NZ,
    ROUTED_W13_PANEL_BYTES,
    ROUTED_W13_PANELS,
    ROUTED_W2_N_TILE,
    ROUTED_W2_PANEL_BYTES,
    ROUTED_W2_PANELS,
    T,
    TARGET_ROUTE_SLOTS,
    T_PAD,
    TP_SIZE,
    W2_K,
)
from .gate import reference_routes, route_and_compact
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
    pack_routed_nz,
    split_w13,
    unpack_fp4_w13_lanes,
    unpack_fp4_panels,
    unpack_fp8_nz,
    unpack_mx_b_scale,
    unpack_routed_nz,
    unpack_target_scales,
)

from models.deepseek_v4_1_flash_lowlat.routed_expert import mega_mesh_moe_tp8, mega_moe, mega_moe_nz

HC_MULT = FLASH.hc_mult
LIMIT = FLASH.swiglu_limit
INTER_TILE = ROUTED_INTER_TILE
SHARED_K_TILE = 640
OUT_TILE = ROUTED_W2_N_TILE
MIX_HC = FLASH.mix_hc
CASE_EXPERTS = 8
TOPK = FLASH.num_experts_per_tok
MESH_MOE_WORKSPACE_BYTES = 737280
# Reuse workspace, LUT, RankSchedule, 40 leaf packets and alignment slack.
TARGET_WORKSPACE_BYTES = 1256448 + 1536 + 48 * 32 * 32 + 40 * 640 + 512


_MESH_MOE_SOURCE = Path(__file__).parent / "kernels" / "mega_mesh_moe_tp8.cpp"


@pl.jit.extern(core_type="mixed", aic_source=_MESH_MOE_SOURCE, aiv_source=_MESH_MOE_SOURCE,
               include_dirs=(pto_isa_include_dir(), DSPARK_INCLUDE_DIR), dual_aiv_dispatch=True)
def mega_mesh_moe_bound_tp8(
    x_hc_in: pl.Tensor,
    attn_pre_mix: pl.Tensor,
    attn_post_mix: pl.Tensor,
    attn_residual_mix: pl.Tensor,
    norm: pl.Tensor,
    function: pl.Tensor,
    hc_scale: pl.Tensor,
    hc_base: pl.Tensor,
    gate_w: pl.Tensor,
    bias: pl.Tensor,
    w13: pl.Tensor,
    s13: pl.Tensor,
    w2: pl.Tensor,
    s2: pl.Tensor,
    shared_w1: pl.Tensor,
    shared_s1: pl.Tensor,
    shared_w2: pl.Tensor,
    shared_s2: pl.Tensor,
    shared_w3: pl.Tensor,
    shared_s3: pl.Tensor,
    mesh_window: pl.InOut[pl.Tensor],
    mesh_signal: pl.InOut[pl.Tensor],
    attention_hidden: pl.InOut[pl.Tensor],
    partial_bf16: pl.InOut[pl.Tensor],
    workspace: pl.InOut[pl.Tensor],
    next_mix: pl.Out[pl.Tensor],
    moe_hc_mix: pl.Out[pl.Tensor],
    win_ctx: pl.Scalar[pl.INT64],
    sig_ctx: pl.Scalar[pl.INT64],
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    tokens: pl.Scalar[pl.INT32],
    slots: pl.Scalar[pl.INT32],
):
    """Consume the bound MoE tables and write the HC and native FP4 MoE results."""
    ...


@pl.jit.inline(auto_scope=False)
def _shared_projection(
    x: pl.Tensor, x_scale: pl.Tensor, weight: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ], scale: pl.Tensor,
    col: pl.Scalar[pl.INDEX], output: pl.Tensor,
):
    if MOE_INTER_LOCAL % INTER_TILE != 0 and col + INTER_TILE > MOE_INTER_LOCAL:
        tail = mx_projection_tile(x, x_scale, weight, scale, 0, 0, col, D, SHARED_K_TILE, 32, banks=1, batched_nz=False, scale_slot=0)
        pl.store(tail, [0, col], output)
    else:
        acc = mx_projection_tile(x, x_scale, weight, scale, 0, 0, col, D, SHARED_K_TILE, INTER_TILE, banks=1, batched_nz=False, scale_slot=0)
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
):
    columns = W2_K // INTER_TILE
    workers = pl.min(2 * columns, pl.system.available_cluster_count())
    shared_g = pl.create_tensor([T_PAD, W2_K], dtype=pl.BF16)
    shared_u = pl.create_tensor([T_PAD, W2_K], dtype=pl.BF16)
    w1_nz: pl.Tensor[w1.shape, pl.FP8E4M3FN, pl.NZ] = w1[:]
    w3_nz: pl.Tensor[w3.shape, pl.FP8E4M3FN, pl.NZ] = w3[:]
    for worker in pl.spmd(workers, name_hint="shared_w13", sync_start=True, allow_early_resolve=True):
        for job in pl.range(worker, 2 * columns, pl.tile.get_block_num()):
            col = job % columns * INTER_TILE
            if job < columns:
                _shared_projection(x, x_scale, w1_nz, s1, col, shared_g)
            else:
                _shared_projection(x, x_scale, w3_nz, s3, col, shared_u)

    payload = pl.create_tensor([T_PAD, W2_K], dtype=pl.FP8E4M3FN)
    backing = pl.create_tensor([1, T_PAD * (W2_K // 32)], dtype=pl.FP8E8M0)
    for block in pl.spmd(columns, name_hint="shared_swiglu_quant", allow_early_resolve=True):
        col = block * INTER_TILE
        if MOE_INTER_LOCAL % INTER_TILE != 0 and col + INTER_TILE > MOE_INTER_LOCAL:
            _shared_swiglu_tile(shared_g, shared_u, col, 32, payload, backing)
        else:
            _shared_swiglu_tile(shared_g, shared_u, col, INTER_TILE, payload, backing)
    return payload, backing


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
    pair_workspace: pl.Tensor,
    fuse_attn_mesh: pl.constexpr = False,
    x_hc_in: pl.Tensor = None,
    attn_partial: pl.Tensor = None,
    attn_post_mix: pl.Tensor = None,
    attn_residual_mix: pl.Tensor = None,
    moe_hc_mix: pl.Tensor = None,
    skip_moe_mesh: pl.Scalar[pl.BOOL] = False,
    projected: pl.Scalar[pl.BOOL] = False,
):
    if fuse_attn_mesh:
        partial_bf16 = attn_partial
        if not projected:
            win_ctx = pld.get_comm_ctx(mesh_window)
            sig_ctx = pld.get_comm_ctx(mesh_signal)
            local_window, local_signal = mesh_local_buffers(mesh_window, mesh_signal)
            attn_epoch = pl.cast(epoch - 1, pl.INT32)
            if MESH_DIRECT:
                with pl.spmd(32, name_hint="mega_mesh_moe_tp8", sync_start=True, allow_early_resolve=True):
                    mega_mesh_moe_bound_tp8(
                        x_hc_in, pre_mix, attn_post_mix, attn_residual_mix,
                        norm, function, scale, base, gate_w, bias,
                        w13, s13, w2, s2, shared_w1, shared_s1, shared_w2, shared_s2, shared_w3, shared_s3,
                        local_window, local_signal, residual, partial_bf16,
                        pair_workspace, next_mix, moe_hc_mix,
                        win_ctx, sig_ctx, rank, attn_epoch, tokens, slots,
                    )
            else:
                workspace = pl.create_tensor([MESH_MOE_WORKSPACE_BYTES], dtype=pl.UINT8)
                with pl.spmd(32, name_hint="mega_mesh_moe_tp8", sync_start=True, allow_early_resolve=True):
                    mega_mesh_moe_tp8(
                        x_hc_in, pre_mix, attn_post_mix, attn_residual_mix,
                        norm, function, scale, base, gate_w, bias,
                        w13, s13, w2, s2, shared_w1, shared_s1, shared_w2, shared_s2, shared_w3, shared_s3,
                        local_window, local_signal, residual, partial_bf16,
                        next_mix, moe_hc_mix, workspace,
                        win_ctx, sig_ctx, rank, attn_epoch, tokens, slots,
                    )
        post = moe_hc_mix[T_PAD : 2 * T_PAD, :]
        comb = pl.reshape(moe_hc_mix[2 * T_PAD : 6 * T_PAD, :], [T_PAD, HC_MULT, HC_MULT])
    else:
        post = pl.create_tensor([T_PAD, HC_MULT], dtype=pl.FP32)
        comb = pl.create_tensor([T_PAD, HC_MULT, HC_MULT], dtype=pl.FP32)
        normalized = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
        backing = pl.create_tensor([1, T_PAD * (D // 32)], dtype=pl.FP8E8M0)
        inv_rms = pl.create_tensor([T_PAD, 1], dtype=pl.FP32)
        active_experts = pl.create_tensor([1, slots], dtype=pl.INT32)
        coefficients = pl.create_tensor([slots, T_PAD], dtype=pl.FP32)
        count = pl.create_tensor([1], dtype=pl.INT32)
        scales = pl.create_tensor([slots, T_PAD * (W2_K // MX_GROUP)], dtype=pl.FP8E8M0)
        partial_bf16 = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
        x = pl.create_tensor([T_PAD, D], dtype=pl.FP8E4M3FN)
        if active_only:
            hc_norm_quant_from_collapsed(
                collapsed, sq_partials, norm, tokens, normalized, x, backing, inv_rms, write_bf16=True, emit_hc_inv_rms=True,
            )
        else:
            hc_moe_norm(residual, pre_mix, norm, tokens, normalized, inv_rms, active_only=active_only)
            qkv_quant_into(normalized, tokens, x, backing)
        shared_payload, shared_backing = shared_expert_activations(
            x, backing, shared_w1, shared_s1, shared_w3, shared_s3,
        )
        route_and_compact(normalized, gate_w, bias, tokens, active_experts, coefficients, count, slots, experts, topk)
        mixes = hc_linear(residual, function, MOE_LINEAR_T_TILE, MOE_LINEAR_K_TILE)
        hc_sinkhorn(inv_rms, mixes, scale, base, next_mix, post, comb)

        payload = pl.create_tensor([slots * T_PAD, W2_K], dtype=pl.FP8E4M3FN)
        if ROUTED_NZ:
            with pl.spmd(pl.system.available_cluster_count(), name_hint="mega_moe_nz", sync_start=True, allow_early_resolve=True):
                mega_moe_nz(
                    x, backing, w13, s13, w2, s2, active_experts, count, coefficients,
                    shared_payload, shared_backing, shared_w2, shared_s2, payload, scales, partial_bf16,
                )
        else:
            shared_nz: pl.Tensor[shared_w2.shape, pl.FP8E4M3FN, pl.NZ] = shared_w2[:]
            with pl.spmd(pl.system.available_cluster_count(), name_hint="mega_moe", sync_start=True, allow_early_resolve=True):
                payload, scales, partial_bf16 = mega_moe(
                    x, backing, w13, s13, w2, s2, active_experts, count, coefficients,
                    shared_payload, shared_backing, shared_nz, shared_s2, payload, scales, partial_bf16,
                )
    if skip_moe_mesh:
        mesh_done = pl.system.task_invalid()
    elif emit_collapse:
        mesh_done = all_reduce_mesh_hc_post_collapse(
            partial_bf16, residual, post, comb, output, mesh_window, mesh_signal, rank, epoch, rows,
            next_mix, next_collapsed, next_sq, active_only, collapse=True,
        )
    else:
        mesh_done = all_reduce_mesh_hc_post_collapse(
            partial_bf16, residual, post, comb, output, mesh_window, mesh_signal, rank, epoch, rows,
            next_mix, next_collapsed, next_sq, active_only, collapse=False,
        )
    if active_only:
        return mesh_done
    else:
        return output, active_experts, coefficients, count, shared_backing, scales, mesh_done


def golden_routes(x, weight, bias, topk):
    return reference_routes(x.float() @ weight.float().T, bias, topk)


def _scaled_weight(weight, scale):
    return weight.float() * decode_e8m0(scale).repeat_interleave(MX_GROUP, 0)


def _shared_weights(shared):
    return [_scaled_weight(unpack_fp8_nz(w), unpack_mx_b_scale(s)) for w, s in zip(shared[::2], shared[1::2])]


def _routed_weights(routed, expert):
    w13, s13, w2, s2 = (bank[expert] for bank in routed)
    if ROUTED_NZ:
        target = MESH_DIRECT and routed[0].shape[0] == 384
        if target:
            s13, s2 = unpack_target_scales(w13, w2)
        w13, w2 = unpack_routed_nz(w13, w2, target=target)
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
    route_ids: pl.Out[pl.Tensor[[1, TARGET_ROUTE_SLOTS], pl.INT32]],
    route_coeff: pl.Out[pl.Tensor[[TARGET_ROUTE_SLOTS, T_PAD], pl.FP32]],
    route_count: pl.Out[pl.Tensor[[1], pl.INT32]],
    tail_scales: pl.Out[pl.Tensor[[2, 32], pl.FP8E8M0]],
    next_mix: pl.Out[pl.Tensor[[T_PAD, HC_MULT], pl.FP32]],
    output: pl.Out[pl.Tensor[[T_PAD, HC_MULT, D], pl.FP32]],
    next_collapsed: pl.Out[pl.Tensor[[1, D], pl.BF16]],
    next_sq: pl.Out[pl.Tensor[[1, D // HC_COL_TILE, HC_PARTIAL_STRIDE], pl.FP32]],
    rank: pl.Scalar[pl.INT32],
):
    if HAS_OUTER_CALENDAR_HASH:
        pl.system.set_outer_calendar_hash(0)
    collapsed = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
    squares = pl.create_tensor([T_PAD, D // HC_COL_TILE, HC_PARTIAL_STRIDE], dtype=pl.FP32)
    # The JIT needs tensor metadata even when the unfused path skips the target workspace.
    pair_workspace = pl.create_tensor([1], dtype=pl.UINT8)
    output, ids, coeff, count, shared_scales, routed_scales, _ = moe_tp(
        residual, mix, function, scale, base, norm, gate_w, bias, w13, s13, w2, s2,
        shared_w1, shared_s1, shared_w2, shared_s2, shared_w3, shared_s3, next_mix, output,
        mesh_window, mesh_signal, rank, 1, T, CASE_EXPERTS, TOPK, T, TARGET_ROUTE_SLOTS,
        collapsed, squares, collapsed, squares, True, active_only=False, fuse_attn_mesh=False,
        x_hc_in=residual, attn_partial=collapsed, attn_post_mix=mix, attn_residual_mix=squares,
        moe_hc_mix=mix, skip_moe_mesh=False, projected=False, pair_workspace=pair_workspace,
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
        mesh_window, mesh_signal, rank, 2, 1, CASE_EXPERTS, TOPK, 1, TARGET_ROUTE_SLOTS,
        collapsed, squares, decode_collapsed, decode_sq, True, active_only=True, fuse_attn_mesh=False,
        x_hc_in=residual, attn_partial=collapsed, attn_post_mix=mix, attn_residual_mix=squares,
        moe_hc_mix=mix, skip_moe_mesh=False, projected=False, pair_workspace=pair_workspace,
    )
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="inspect_decode_collapse"):
        next_collapsed[:, :] = decode_collapsed[0:1, :]
        next_sq[:, :, :] = decode_sq[0:1, :, :]
    anchor = pl.reshape(next_collapsed, [D])
    clear_mesh_signals(anchor, mesh_signal, MESH_SIGNAL_ROWS)
    return route_ids, route_coeff, route_count, tail_scales, next_mix, output, next_collapsed, next_sq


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
    route_ids: pl.Out[pl.Tensor[[TP_SIZE, 1, TARGET_ROUTE_SLOTS], pl.INT32]],
    route_coeff: pl.Out[pl.Tensor[[TP_SIZE, TARGET_ROUTE_SLOTS, T_PAD], pl.FP32]],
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
        w13 = pack_fp4_w13_lanes(w1, w3)
        s13 = pack_mx_b_scale_banks(interleave_w13(s1, s3)).view(torch.float8_e8m0fnu)
        s2 = pack_mx_b_scale_banks(s2).view(torch.float8_e8m0fnu)
        if ROUTED_NZ:
            w13, w2 = pack_routed_nz(w13, w2, target=MESH_DIRECT and CASE_EXPERTS == 384,
                                     w13_scale=s13, w2_scale=s2)
        return {"w13": w13, "s13": s13, "w2": w2, "s2": s2}

    for name in ("w13", "s13", "w2", "s2"):
        initial[name] = lambda name=name: routed_banks()[name]
    return operator_specs(moe_test, initial)


def validate():
    from golden import ratio_allclose

    from .validation import exact_fp8_bytes, run_operator

    run_operator(moe_test, build_tensor_specs, golden_moe, rtol=0.015, atol=0.015,
                 compare_fn={"output": ratio_allclose(atol=0.015, rtol=0.015, max_error_ratio=1e-4),
                             "tail_scales": exact_fp8_bytes, "next_collapsed": compare_decode_collapse})


if __name__ == "__main__":
    validate()
