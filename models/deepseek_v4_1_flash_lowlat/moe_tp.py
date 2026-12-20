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
"""Compact active experts and evaluate MXFP4 routed and MXFP8 shared projections."""

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "models.deepseek_v4_1_flash_lowlat"


from pathlib import Path

import pypto.language as pl
from pypto.runtime import pto_isa_include_dir
import pypto.language.distributed as pld
import torch
import torch.nn.functional as F

from .comm_mesh import (
    MESH_WINDOW_ROWS, all_reduce_mesh_hc_post_collapse, clear_mesh_signals, mesh_pull_hc_post_collapse, mesh_wire_row,
)
from .config import (
    D,
    FLASH,
    HAS_BIND_RESERVED_MAT,
    HAS_CLUSTER_LEASE,
    MOE_INTER_LOCAL,
    MOE_PLACEMENT,
    ROUTED_INTER_TILE,
    ROUTED_W13_PANEL_BYTES,
    ROUTED_W13_PANELS,
    ROUTED_W2_N_TILE,
    ROUTED_W2_PANEL_BYTES,
    ROUTED_W2_PANELS,
    SHARED_W2_K,
    T,
    T_PAD,
    TP_SIZE,
    W2_K,
    add_moe_placement_option,
)
from .gate import (
    GATE_N_TILE, GATE_T_TILE, _gate_project, gate_project_compact_paired_into, reference_routes,
    select_compact, select_compact_draft, select_compact_resident,
)
from .gemm import mx_projection_tile
from .hc import (
    HC_COL_TILE, HC_PARTIAL_STRIDE, MOE_LINEAR_K_TILE, MOE_LINEAR_T_TILE, hc_linear_ffn_partition,
    hc_moe_norm, hc_norm_quant_from_collapsed, hc_norm_quant_with_gate_counter, hc_sinkhorn,
)
from .moe_placement import EP_REP2, FULL, TP, assign_experts, local_expert_count, local_expert_ids, local_expert_slot
from .qkv_proj_rope import qkv_quant_into
from .quant import (
    MX_GROUP,
    _quantize_mxfp8_activation,
    decode_e8m0,
    golden_mx_a_codes,
    pack_fp4_panels,
    pack_mx_b_scale_banks,
    pack_routed_w13,
    pack_routed_w13_scales,
    pack_w2_zn_panels,
    unpack_fp4_panels,
    unpack_fp8_nz,
    unpack_mx_b_scale,
    unpack_routed_w13,
    unpack_w2_zn_panels,
)

from models.deepseek_v4_1_flash_lowlat.routed_expert import (
    W13_WIDE_ENABLED, W2_N, draft_expert_w13_swiglu, expert_w13_swiglu, expert_w2_combine, expert_w2_combine_wire,
    guard_wide_reserved_mat,
)
from models.deepseek_v4_1_flash_lowlat.routed_mx4 import (
    MX4_LUT_BYTES, MX4_ROWS, expert_routed_mx4, expert_routed_mx4_strided, prepare_routed_mx4_sync,
)

HC_MULT = FLASH.hc_mult
LIMIT = FLASH.swiglu_limit
INTER_TILE = ROUTED_INTER_TILE
SHARED_K_TILE = 640
OUT_TILE = ROUTED_W2_N_TILE
MIX_HC = FLASH.mix_hc
CASE_EXPERTS = 8
CASE_LOCAL_EXPERTS = local_expert_count(MOE_PLACEMENT, CASE_EXPERTS, TP_SIZE)
TOPK = FLASH.num_experts_per_tok


@pl.jit.inline(auto_scope=False)
def _shared_projection(
    x: pl.Tensor, x_scale: pl.Tensor, weight: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ], scale: pl.Tensor,
    col: pl.Scalar[pl.INDEX], output: pl.Tensor, n_tile: pl.constexpr,
):
    if MOE_INTER_LOCAL % n_tile != 0 and col + n_tile > MOE_INTER_LOCAL:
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


_SHARED_UB_SOURCE = Path(__file__).with_name("kernels") / "shared_w13_ub.cpp"


@pl.jit.extern(
    core_type="mixed", aic_source=_SHARED_UB_SOURCE, aiv_source=_SHARED_UB_SOURCE,
    include_dirs=(pto_isa_include_dir(),), dual_aiv_dispatch=True,
)
def _shared_w13_ub(
    x: pl.Tensor, sx: pl.Tensor, w1: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ], s1: pl.Tensor,
    w3: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ], s3: pl.Tensor,
    credits: pl.InOut[pl.Tensor], gate_tmp: pl.Out[pl.Tensor], up_tmp: pl.Out[pl.Tensor],
    payload: pl.Out[pl.Tensor], backing: pl.Out[pl.Tensor],
):
    ...


@pl.jit.inline(auto_scope=False)
def shared_expert_activations_local_into(
    x: pl.Tensor, sx: pl.Tensor, w1: pl.Tensor, s1: pl.Tensor, w3: pl.Tensor, s3: pl.Tensor,
    payload: pl.Tensor, backing: pl.Tensor,
):
    gate_tmp = pl.create_tensor([T_PAD, SHARED_W2_K], dtype=pl.BF16)
    up_tmp = pl.create_tensor([T_PAD, SHARED_W2_K], dtype=pl.BF16)
    w1_nz: pl.Tensor[w1.shape, pl.FP8E4M3FN, pl.NZ] = w1[:]
    w3_nz: pl.Tensor[w3.shape, pl.FP8E4M3FN, pl.NZ] = w3[:]
    credits = pl.create_tensor([11, 16], dtype=pl.INT32)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="shared_credit_init"):
        zero = pl.tile.full([11, 16], dtype=pl.INT32, value=0)
        pl.store(zero, [0, 0], credits)
    with pl.spmd(16, name_hint="shared_w13_ub", sync_start=True, allow_early_resolve=True):
        credits, gate_tmp, up_tmp, payload, backing = _shared_w13_ub(
            x, sx, w1_nz, s1, w3_nz, s3, credits, gate_tmp, up_tmp, payload, backing,
        )
    return payload, backing


if HAS_CLUSTER_LEASE:
    @pl.jit.inline(auto_scope=False)
    def shared_expert_activations_pinned_into(
        x: pl.Tensor, sx: pl.Tensor, w1: pl.Tensor, s1: pl.Tensor, w3: pl.Tensor, s3: pl.Tensor,
        payload: pl.Tensor, backing: pl.Tensor,
    ):
        gate_tmp = pl.create_tensor([T_PAD, SHARED_W2_K], dtype=pl.BF16)
        up_tmp = pl.create_tensor([T_PAD, SHARED_W2_K], dtype=pl.BF16)
        w1_nz: pl.Tensor[w1.shape, pl.FP8E4M3FN, pl.NZ] = w1[:]
        w3_nz: pl.Tensor[w3.shape, pl.FP8E4M3FN, pl.NZ] = w3[:]
        credits = pl.create_tensor([11, 16], dtype=pl.INT32)
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="shared_credit_init"):
            zero = pl.tile.full([11, 16], dtype=pl.INT32, value=0)
            pl.store(zero, [0, 0], credits)
        with pl.spmd(16, name_hint="shared_w13_ub_pinned", sync_start=True, allow_early_resolve=True) as shared:
            credits, gate_tmp, up_tmp, payload, backing = _shared_w13_ub(
                x, sx, w1_nz, s1, w3_nz, s3, credits, gate_tmp, up_tmp, payload, backing,
            )
        pl.system.set_task_cluster_pin(shared, 16)
        return payload, backing
else:
    @pl.jit.inline(auto_scope=False)
    def shared_expert_activations_pinned_into(
        x: pl.Tensor, sx: pl.Tensor, w1: pl.Tensor, s1: pl.Tensor, w3: pl.Tensor, s3: pl.Tensor,
        payload: pl.Tensor, backing: pl.Tensor,
    ):
        return shared_expert_activations_local_into(x, sx, w1, s1, w3, s3, payload, backing)


@pl.jit.inline(auto_scope=False)
def shared_expert_activations_into(
    x: pl.Tensor, x_scale: pl.Tensor, w1: pl.Tensor, s1: pl.Tensor, w3: pl.Tensor, s3: pl.Tensor,
    n_tile: pl.constexpr, payload: pl.Tensor, backing: pl.Tensor,
):
    columns = SHARED_W2_K // INTER_TILE
    projection_columns = (MOE_INTER_LOCAL + n_tile - 1) // n_tile
    workers = pl.min(pl.system.available_cluster_count(), 2 * projection_columns)
    shared_g = pl.create_tensor([T_PAD, SHARED_W2_K], dtype=pl.BF16)
    shared_u = pl.create_tensor([T_PAD, SHARED_W2_K], dtype=pl.BF16)
    w1_nz: pl.Tensor[w1.shape, pl.FP8E4M3FN, pl.NZ] = w1[:]
    w3_nz: pl.Tensor[w3.shape, pl.FP8E4M3FN, pl.NZ] = w3[:]
    for worker in pl.spmd(workers, name_hint="shared_w13", allow_early_resolve=True):
        for job in pl.range(worker, 2 * projection_columns, pl.tile.get_block_num()):
            col = job % projection_columns * n_tile
            if job < projection_columns:
                _shared_projection(x, x_scale, w1_nz, s1, col, shared_g, n_tile)
            else:
                _shared_projection(x, x_scale, w3_nz, s3, col, shared_u, n_tile)

    for block in pl.spmd(columns, name_hint="shared_swiglu_quant", allow_early_resolve=True):
        col = block * INTER_TILE
        if MOE_INTER_LOCAL % INTER_TILE != 0 and col + INTER_TILE > MOE_INTER_LOCAL:
            _shared_swiglu_tile(shared_g, shared_u, col, 32, payload, backing)
        else:
            _shared_swiglu_tile(shared_g, shared_u, col, INTER_TILE, payload, backing)
    return payload, backing


@pl.jit.inline(auto_scope=False)
def shared_expert_activations(
    x: pl.Tensor, sx: pl.Tensor, w1: pl.Tensor, s1: pl.Tensor, w3: pl.Tensor, s3: pl.Tensor,
    n_tile: pl.constexpr,
):
    payload = pl.create_tensor([T_PAD, SHARED_W2_K], dtype=pl.FP8E4M3FN)
    backing = pl.create_tensor([1, T_PAD * (SHARED_W2_K // 32)], dtype=pl.FP8E8M0)
    return shared_expert_activations_into(x, sx, w1, s1, w3, s3, n_tile, payload, backing)


@pl.jit.inline(auto_scope=False)
def _moe_tp_impl(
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
    placement: pl.constexpr,
    draft_hidden: pl.Tensor = None, draft_column: pl.Scalar[pl.INDEX] = -1,
    capture_draft: pl.constexpr = False,
    mx4_lut: pl.Tensor[[1, MX4_LUT_BYTES], pl.UINT8] = None, native_mx4: pl.constexpr = False,
):
    resident_target = active_only and TP_SIZE == 8 and placement == EP_REP2 and experts == 384 and topk == 6
    draft_target = active_only and TP_SIZE == 8 and placement == FULL and experts == 128 and topk == 3 and rows == 5
    active = pl.max(0, pl.min(pl.cast(tokens, pl.INDEX), T_PAD))
    resident = resident_target and active == GATE_T_TILE and slots >= 36 and slots <= 64
    resident = resident and pl.system.available_aiv_count() >= GATE_T_TILE
    draft_gate = draft_target and slots == 16 and active == 5 and pl.system.available_aiv_count() >= 6
    normalized = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
    x = pl.create_tensor([T_PAD, D], dtype=pl.FP8E4M3FN)
    backing = pl.create_tensor([1, T_PAD * (D // 32)], dtype=pl.FP8E8M0)
    inv_rms = pl.create_tensor([T_PAD, 1], dtype=pl.FP32)
    gate_counter = pl.create_tensor([1, 16], dtype=pl.INT32)
    if resident_target or draft_target:
        if resident or draft_gate:
            hc_norm_quant_with_gate_counter(
                collapsed, sq_partials, norm, tokens, normalized, x, backing, inv_rms,
                write_bf16=True, emit_hc_inv_rms=True, init_gate_counter=True, gate_counter=gate_counter,
            )
        else:
            hc_norm_quant_from_collapsed(
                collapsed, sq_partials, norm, tokens, normalized, x, backing, inv_rms, write_bf16=True, emit_hc_inv_rms=True,
            )
    elif active_only:
        hc_norm_quant_from_collapsed(
            collapsed, sq_partials, norm, tokens, normalized, x, backing, inv_rms, write_bf16=True, emit_hc_inv_rms=True,
        )
    else:
        hc_moe_norm(residual, pre_mix, norm, tokens, normalized, inv_rms, active_only=active_only)
        qkv_quant_into(normalized, tokens, x, backing)
    partition_ffn = (
        resident
        and MOE_INTER_LOCAL == 288
        and pl.system.available_cluster_count() == 32
        and pl.system.available_aiv_count() >= 32
    )
    active_experts = pl.create_tensor([1, slots], dtype=pl.INT32)
    coefficients = pl.create_tensor([slots, T_PAD], dtype=pl.FP32)
    count = pl.create_tensor([1], dtype=pl.INT32)
    if resident_target:
        if partition_ffn:
            optimized_logits = pl.create_tensor([T_PAD, 384], dtype=pl.FP32)
            gate_project_compact_paired_into(
                normalized, gate_w, bias, optimized_logits, gate_counter,
                active_experts, coefficients, count, slots, experts, rank, audit=False,
            )
        else:
            logits = _gate_project(normalized, gate_w, active, experts, GATE_N_TILE)
            if resident:
                select_compact_resident(logits, bias, active_experts, coefficients, count, gate_counter, slots, experts, rank)
            else:
                select_compact(
                    logits, bias, active, active_experts, coefficients, count, slots, experts, topk,
                    32 if experts <= 32 else ((experts + 127) // 128) * 128, rank, placement,
                )
    elif draft_target:
        logits = _gate_project(normalized, gate_w, active, experts, GATE_N_TILE)
        if draft_gate:
            select_compact_draft(logits, bias, active_experts, coefficients, count, gate_counter, slots, rank)
        else:
            select_compact(
                logits, bias, active, active_experts, coefficients, count, slots, experts, topk,
                32 if experts <= 32 else ((experts + 127) // 128) * 128, rank, placement,
            )
    else:
        logits = _gate_project(normalized, gate_w, active, experts, GATE_N_TILE)
        select_compact(
            logits, bias, active, active_experts, coefficients, count, slots, experts, topk,
            32 if experts <= 32 else ((experts + 127) // 128) * 128, rank, placement,
        )
    shared_payload = pl.create_tensor([T_PAD, SHARED_W2_K], dtype=pl.FP8E4M3FN)
    shared_backing = pl.create_tensor([1, T_PAD * (SHARED_W2_K // 32)], dtype=pl.FP8E8M0)
    if resident_target and MOE_INTER_LOCAL == 288:
        if partition_ffn:
            shared_expert_activations_pinned_into(
                x, backing, shared_w1, shared_s1, shared_w3, shared_s3, shared_payload, shared_backing,
            )
        elif resident:
            shared_expert_activations_into(
                x, backing, shared_w1, shared_s1, shared_w3, shared_s3, 32, shared_payload, shared_backing,
            )
        else:
            shared_expert_activations_into(
                x, backing, shared_w1, shared_s1, shared_w3, shared_s3, INTER_TILE, shared_payload, shared_backing,
            )
    elif draft_target and MOE_INTER_LOCAL == 288:
        if draft_gate and pl.system.available_cluster_count() == 32 and pl.system.available_aiv_count() >= 32:
            shared_expert_activations_local_into(
                x, backing, shared_w1, shared_s1, shared_w3, shared_s3, shared_payload, shared_backing,
            )
        else:
            shared_expert_activations_into(
                x, backing, shared_w1, shared_s1, shared_w3, shared_s3, 32, shared_payload, shared_backing,
            )
    elif draft_target:
        shared_expert_activations_into(
            x, backing, shared_w1, shared_s1, shared_w3, shared_s3, 32, shared_payload, shared_backing,
        )
    elif resident_target:
        if resident:
            shared_expert_activations_into(
                x, backing, shared_w1, shared_s1, shared_w3, shared_s3, 32, shared_payload, shared_backing,
            )
        else:
            shared_expert_activations_into(
                x, backing, shared_w1, shared_s1, shared_w3, shared_s3, INTER_TILE, shared_payload, shared_backing,
            )
    else:
        shared_expert_activations_into(
            x, backing, shared_w1, shared_s1, shared_w3, shared_s3, INTER_TILE, shared_payload, shared_backing,
        )
    mixes = hc_linear_ffn_partition(residual, function, MOE_LINEAR_T_TILE, MOE_LINEAR_K_TILE, partition_ffn)
    post = pl.create_tensor([T_PAD, HC_MULT], dtype=pl.FP32)
    comb = pl.create_tensor([T_PAD, HC_MULT, HC_MULT], dtype=pl.FP32)
    hc_sinkhorn(inv_rms, mixes, scale, base, next_mix, post, comb)

    payload = pl.create_tensor([slots * T_PAD, W2_K], dtype=pl.FP8E4M3FN)
    scales = pl.create_tensor([slots, T_PAD * (W2_K // MX_GROUP)], dtype=pl.FP8E8M0)
    shared_nz: pl.Tensor[shared_w2.shape, pl.FP8E4M3FN, pl.NZ] = shared_w2[:]
    mixed_capacity = pl.min(pl.system.available_cluster_count(), pl.system.available_aiv_count() // 2)
    w2_workers = pl.min(ROUTED_W2_PANELS, mixed_capacity)
    use_pull_mesh = TP_SIZE == 8 and active_only and rows == 6 and placement == EP_REP2 and experts == 384 and topk == 6
    fuse_mx4_supported = native_mx4 and use_pull_mesh and W13_WIDE_ENABLED and W2_N == 160 and ROUTED_W2_PANELS == 32
    wire_ready = pl.system.task_invalid()
    if use_pull_mesh:
        wire_row = mesh_wire_row(rank, epoch)
        if fuse_mx4_supported:
            x4 = pl.create_tensor([MX4_ROWS, D // 2], dtype=pl.UINT8)
            sx4 = pl.create_tensor([MX4_ROWS, D // MX_GROUP], dtype=pl.UINT8)
            h4 = pl.create_tensor([slots * MX4_ROWS, W2_K // 2], dtype=pl.UINT8)
            sh4 = pl.create_tensor([slots * MX4_ROWS, 96], dtype=pl.UINT8)
            if (
                pl.system.available_cluster_count() == ROUTED_W2_PANELS
                and pl.system.available_aiv_count() == 2 * ROUTED_W2_PANELS
            ):
                with pl.spmd(ROUTED_W2_PANELS, name_hint="expert_routed_mx4", sync_start=True) as wire_ready:
                    expert_routed_mx4(
                        mx4_lut, x, backing, w13, s13, w2, s2, active_experts, count, coefficients,
                        shared_payload, shared_backing, shared_nz, shared_s2,
                        payload, scales, mesh_window, wire_row, x4, sx4, h4, sh4,
                    )
            else:
                sync_buf, soft_sync = prepare_routed_mx4_sync(w2_workers)
                with pl.spmd(w2_workers, name_hint="expert_routed_mx4_strided", sync_start=True) as wire_ready:
                    expert_routed_mx4_strided(
                        mx4_lut, x, backing, w13, s13, w2, s2, active_experts, count, coefficients,
                        shared_payload, shared_backing, shared_nz, shared_s2,
                        payload, scales, mesh_window, wire_row, x4, sx4, h4, sh4, sync_buf, soft_sync,
                    )
        else:
            workers = pl.min(mixed_capacity, slots * ROUTED_W13_PANELS)
            with pl.spmd(workers, name_hint="expert_w13_swiglu", sync_start=True, allow_early_resolve=True):
                payload, scales = expert_w13_swiglu(x, backing, w13, s13, active_experts, count, payload, scales)
            with pl.spmd(w2_workers, name_hint="expert_w2_combine", sync_start=True,
                         allow_early_resolve=True) as wire_ready:
                mesh_window = expert_w2_combine_wire(
                    payload, scales, w2, s2, active_experts, count, coefficients,
                    shared_payload, shared_backing, shared_nz, shared_s2, mesh_window, wire_row,
                )
        if capture_draft and draft_column >= 0:
            mesh_done = mesh_pull_hc_post_collapse(
                wire_ready, residual, post, comb, output, mesh_window, mesh_signal, rank, epoch, rows,
                next_mix, next_collapsed, next_sq, active_only, collapse=True,
                draft_hidden=draft_hidden, draft_column=draft_column, draft_rows=active, emit_draft=True,
            )
        elif emit_collapse:
            mesh_done = mesh_pull_hc_post_collapse(
                wire_ready, residual, post, comb, output, mesh_window, mesh_signal, rank, epoch, rows,
                next_mix, next_collapsed, next_sq, active_only, collapse=True,
                draft_hidden=next_collapsed, draft_column=0, draft_rows=0, emit_draft=False,
            )
        else:
            mesh_done = mesh_pull_hc_post_collapse(
                wire_ready, residual, post, comb, output, mesh_window, mesh_signal, rank, epoch, rows,
                next_mix, next_collapsed, next_sq, active_only, collapse=False,
                draft_hidden=next_collapsed, draft_column=0, draft_rows=0, emit_draft=False,
            )
    else:
        if draft_target:
            draft_workers = pl.min(mixed_capacity, slots * 18)
            with pl.spmd(draft_workers, name_hint="draft_expert_w13_swiglu", allow_early_resolve=True):
                payload, scales = draft_expert_w13_swiglu(x, backing, w13, s13, active_experts, count, payload, scales)
        else:
            workers = pl.min(mixed_capacity, slots * ROUTED_W13_PANELS)
            with pl.spmd(workers, name_hint="expert_w13_swiglu", sync_start=True, allow_early_resolve=True):
                payload, scales = expert_w13_swiglu(x, backing, w13, s13, active_experts, count, payload, scales)
        partial_bf16 = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
        with pl.spmd(w2_workers, name_hint="expert_w2_combine", sync_start=True,
                     allow_early_resolve=True) as wire_ready:
            partial_bf16 = expert_w2_combine(
                payload, scales, w2, s2, active_experts, count, coefficients,
                shared_payload, shared_backing, shared_nz, shared_s2, partial_bf16,
            )
        if capture_draft and draft_column >= 0:
            mesh_done = all_reduce_mesh_hc_post_collapse(
                partial_bf16, residual, post, comb, output, mesh_window, mesh_signal, rank, epoch, rows,
                next_mix, next_collapsed, next_sq, active_only, collapse=True,
                draft_hidden=draft_hidden, draft_column=draft_column, draft_rows=active, emit_draft=True,
            )
        elif emit_collapse:
            mesh_done = all_reduce_mesh_hc_post_collapse(
                partial_bf16, residual, post, comb, output, mesh_window, mesh_signal, rank, epoch, rows,
                next_mix, next_collapsed, next_sq, active_only, collapse=True,
                draft_hidden=next_collapsed, draft_column=0, draft_rows=0, emit_draft=False,
            )
        else:
            mesh_done = all_reduce_mesh_hc_post_collapse(
                partial_bf16, residual, post, comb, output, mesh_window, mesh_signal, rank, epoch, rows,
                next_mix, next_collapsed, next_sq, active_only, collapse=False,
                draft_hidden=next_collapsed, draft_column=0, draft_rows=0, emit_draft=False,
            )
    return output, active_experts, coefficients, count, shared_backing, scales, mesh_done, wire_ready


@pl.jit.inline(auto_scope=False)
def moe_tp_with_wire(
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
    placement: pl.constexpr,
    draft_hidden: pl.Tensor = None, draft_column: pl.Scalar[pl.INDEX] = -1,
    capture_draft: pl.constexpr = False,
    mx4_lut: pl.Tensor[[1, MX4_LUT_BYTES], pl.UINT8] = None, native_mx4: pl.constexpr = False,
):
    return _moe_tp_impl(
        residual, pre_mix, function, scale, base,
        norm, gate_w, bias,
        w13, s13, w2, s2,
        shared_w1, shared_s1, shared_w2, shared_s2, shared_w3, shared_s3,
        next_mix, output, mesh_window, mesh_signal,
        rank, epoch, tokens, experts, topk, rows, slots,
        collapsed, sq_partials, next_collapsed, next_sq,
        emit_collapse, active_only, placement,
        draft_hidden=draft_hidden, draft_column=draft_column, capture_draft=capture_draft,
        mx4_lut=mx4_lut, native_mx4=native_mx4,
    )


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
    placement: pl.constexpr,
    draft_hidden: pl.Tensor = None, draft_column: pl.Scalar[pl.INDEX] = -1,
    capture_draft: pl.constexpr = False,
):
    unused_mx4_lut = pl.create_tensor([1, MX4_LUT_BYTES], dtype=pl.UINT8)
    o, ae, co, ct, sb, sc, md, _wr = _moe_tp_impl(
        residual, pre_mix, function, scale, base,
        norm, gate_w, bias,
        w13, s13, w2, s2,
        shared_w1, shared_s1, shared_w2, shared_s2, shared_w3, shared_s3,
        next_mix, output, mesh_window, mesh_signal,
        rank, epoch, tokens, experts, topk, rows, slots,
        collapsed, sq_partials, next_collapsed, next_sq,
        emit_collapse, active_only, placement,
        draft_hidden=draft_hidden, draft_column=draft_column, capture_draft=capture_draft,
        mx4_lut=unused_mx4_lut, native_mx4=False,
    )
    return o, ae, co, ct, sb, sc, md


def golden_routes(x, weight, bias, topk):
    return reference_routes(x.float() @ weight.float().T, bias, topk)


def _scaled_weight(weight, scale):
    return weight.float() * decode_e8m0(scale).repeat_interleave(MX_GROUP, 0)


def _shared_weights(shared):
    return [_scaled_weight(unpack_fp8_nz(w), unpack_mx_b_scale(s)) for w, s in zip(shared[::2], shared[1::2])]


def _routed_weights(routed, expert, *, w2_zn: bool = False):
    w13, s13, w2, s2 = (bank[expert] for bank in routed)
    gate, up, sg, su = unpack_routed_w13(w13, s13)
    if w2_zn:
        w2 = unpack_w2_zn_panels(w2)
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


def golden_moe_partial(x, indices, weights, routed, shared, *, w2_zn: bool = False):
    result = golden_expert_partial(x, *_shared_weights(shared))
    for expert in _active_experts(indices):
        rows, routes = (indices == expert).nonzero(as_tuple=True)
        contribution = golden_expert_partial(x[rows], *_routed_weights(routed, expert, w2_zn=w2_zn))
        result.index_add_(0, rows, contribution * weights[rows, routes, None])
    return result.bfloat16()


def _active_experts(indices):
    return [expert for expert in dict.fromkeys(indices.flatten().tolist()) if expert >= 0]


def local_route_indices(indices, placement, experts, world_size, rank):
    """Map the Torch router's logical IDs to local weight slots."""
    if placement == TP:
        return indices
    local = torch.full_like(indices, -1)
    owners = assign_experts(_active_experts(indices), placement, world_size)
    for expert, owner in owners.items():
        if rank == owner:
            local[indices == expert] = local_expert_slot(expert, rank, placement, experts, world_size)
    return local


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
    w13: pl.Tensor[[CASE_LOCAL_EXPERTS, ROUTED_W13_PANELS, 2, D // 2, ROUTED_W13_PANEL_BYTES], pl.UINT8],
    s13: pl.Tensor[[CASE_LOCAL_EXPERTS, (D // MX_GROUP) * (2 * W2_K)], pl.FP8E8M0],
    w2: pl.Tensor[[CASE_LOCAL_EXPERTS, ROUTED_W2_PANELS, W2_K, ROUTED_W2_PANEL_BYTES], pl.UINT8],
    s2: pl.Tensor[[CASE_LOCAL_EXPERTS, (W2_K // MX_GROUP) * D], pl.FP8E8M0],
    shared_w1: pl.Tensor[[D, MOE_INTER_LOCAL], pl.FP8E4M3FN],
    shared_s1: pl.Tensor[[(D // 32), MOE_INTER_LOCAL], pl.FP8E8M0],
    shared_w2: pl.Tensor[[SHARED_W2_K, D], pl.FP8E4M3FN],
    shared_s2: pl.Tensor[[(SHARED_W2_K // 32), D], pl.FP8E8M0],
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
        collapsed, squares, collapsed, squares, True, active_only=False, placement=MOE_PLACEMENT,
        draft_hidden=collapsed, draft_column=0, capture_draft=False,
    )
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="inspect_expert_routes"):
        route_ids[:, :] = ids[:, :]
        route_coeff[:, :] = coeff[:, :]
        pl.write(route_count, [0], pl.read(count, [0]))
        col = (W2_K - INTER_TILE) // 2
        shared_col = (SHARED_W2_K - INTER_TILE) // 2
        tail_scales[0:1, :] = shared_scales[0:1, shared_col:shared_col + 32]
        if MOE_PLACEMENT == TP or pl.read(count, [0]) > 0:
            tail_scales[1:2, :] = routed_scales[0:1, col:col + 32]
        else:
            tail_scales[1:2, :] = tail_scales[0:1, :]
    decode_mix = pl.create_tensor([T_PAD, HC_MULT], dtype=pl.FP32)
    decode_output = pl.create_tensor([T_PAD, HC_MULT, D], dtype=pl.FP32)
    decode_collapsed = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
    decode_sq = pl.create_tensor([T_PAD, D // HC_COL_TILE, HC_PARTIAL_STRIDE], dtype=pl.FP32)
    moe_tp(
        output, next_mix, function, scale, base, norm, gate_w, bias, w13, s13, w2, s2,
        shared_w1, shared_s1, shared_w2, shared_s2, shared_w3, shared_s3, decode_mix, decode_output,
        mesh_window, mesh_signal, rank, 2, 1, CASE_EXPERTS, TOPK, 1, 40,
        collapsed, squares, decode_collapsed, decode_sq, True, active_only=True, placement=MOE_PLACEMENT,
        draft_hidden=collapsed, draft_column=0, capture_draft=False,
    )
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="inspect_decode_collapse"):
        next_collapsed[:, :] = decode_collapsed[0:1, :]
        next_sq[:, :, :] = decode_sq[0:1, :, :]
    anchor = pl.reshape(next_collapsed, [D])
    clear_mesh_signals(anchor, mesh_signal)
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
    w13: pl.Tensor[[TP_SIZE, CASE_LOCAL_EXPERTS, ROUTED_W13_PANELS, 2, D // 2, ROUTED_W13_PANEL_BYTES], pl.UINT8],
    s13: pl.Tensor[[TP_SIZE, CASE_LOCAL_EXPERTS, (D // MX_GROUP) * (2 * W2_K)], pl.FP8E8M0],
    w2: pl.Tensor[[TP_SIZE, CASE_LOCAL_EXPERTS, ROUTED_W2_PANELS, W2_K, ROUTED_W2_PANEL_BYTES], pl.UINT8],
    s2: pl.Tensor[[TP_SIZE, CASE_LOCAL_EXPERTS, (W2_K // MX_GROUP) * D], pl.FP8E8M0],
    shared_w1: pl.Tensor[[TP_SIZE, D, MOE_INTER_LOCAL], pl.FP8E4M3FN],
    shared_s1: pl.Tensor[[TP_SIZE, (D // 32), MOE_INTER_LOCAL], pl.FP8E8M0],
    shared_w2: pl.Tensor[[TP_SIZE, SHARED_W2_K, D], pl.FP8E4M3FN],
    shared_s2: pl.Tensor[[TP_SIZE, (SHARED_W2_K // 32), D], pl.FP8E8M0],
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
    mesh_signal_buf = pld.alloc_window_buffer([TP_SIZE, 32], dtype=pl.INT32)
    for rank in pl.range(TP_SIZE):
        mesh_window = pld.window(mesh_window_buf, [MESH_WINDOW_ROWS, D], dtype=pl.BF16)
        mesh_signal = pld.window(mesh_signal_buf, [TP_SIZE, 32], dtype=pl.INT32)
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


guard_wide_reserved_mat(moe_rank)
guard_wide_reserved_mat(moe_test)


def golden_moe(tensors):
    from .comm_mesh import golden_mesh
    from .hc import golden_hc_head_norm, golden_hc_mixes, golden_hc_post

    x = tensors["residual"]
    normalized = golden_hc_head_norm(x[:T], tensors["mix"][:T], tensors["norm"])
    indices, weights = golden_routes(normalized, tensors["gate_w"], tensors["bias"], TOPK)
    tensors["route_ids"].fill_(-1)
    tensors["route_coeff"].zero_()
    padded = F.pad(normalized, (0, 0, 0, T_PAD - T))
    partials = []
    for rank in range(TP_SIZE):
        local = local_route_indices(indices, MOE_PLACEMENT, CASE_EXPERTS, TP_SIZE, rank)
        active = _active_experts(local)
        tensors["route_count"][rank].fill_(len(active))
        if active:
            tensors["route_ids"][rank, 0, :len(active)] = torch.tensor(active)
        for slot, expert in enumerate(active):
            rows, routes = (local == expert).nonzero(as_tuple=True)
            tensors["route_coeff"][rank, slot, rows] = weights[rows, routes]
        routed = [tensors[name][rank] for name in ("w13", "s13", "w2", "s2")]
        shared = [tensors[f"shared_{kind}{i}"][rank] for i in (1, 2, 3) for kind in ("w", "s")]
        sw1, _, sw3 = _shared_weights(shared)
        shared_h = golden_swiglu(padded, sw1, sw3, SHARED_W2_K)
        routed_h = shared_h
        if active:
            rw1, _, rw3 = _routed_weights(routed, active[0], w2_zn=OUT_TILE == 160)
            routed_h = golden_swiglu(padded, rw1, rw3, W2_K)
        for bank, h in enumerate((shared_h, routed_h)):
            tensors["tail_scales"][rank, bank].view(torch.uint8)[:] = golden_mx_a_codes(h[:, -INTER_TILE:])
        partials.append(golden_moe_partial(normalized, local, weights, routed, shared, w2_zn=OUT_TILE == 160))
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
        local = local_route_indices(indices, MOE_PLACEMENT, CASE_EXPERTS, TP_SIZE, rank)
        routed = [tensors[name][rank] for name in ("w13", "s13", "w2", "s2")]
        shared = [tensors[f"shared_{kind}{i}"][rank] for i in (1, 2, 3) for kind in ("w", "s")]
        partials.append(golden_moe_partial(normalized, local, weights, routed, shared, w2_zn=OUT_TILE == 160))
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


def build_tensor_specs(*, exact=False):
    from functools import cache

    from .validation import operator_specs, small_fp4_indices, small_fp4_panels, small_fp8, small_scale

    initial = dict(residual=torch.randn, mix=torch.rand, scale=0.2, base=torch.rand, norm=1.0)
    initial["function"] = lambda: torch.randn(MIX_HC, HC_MULT * D) / (HC_MULT * D)**0.5
    initial["gate_w"] = lambda: (torch.randn(CASE_EXPERTS, D) / D**0.5).bfloat16()
    initial["bias"] = torch.linspace(-0.3, 0.3, CASE_EXPERTS)
    if exact:
        initial.update(residual=1.0, mix=0.25, scale=0.0, base=0.0, function=0.0, gate_w=0.0)
    inter = MOE_INTER_LOCAL if MOE_PLACEMENT == TP else W2_K
    pad = W2_K - inter
    for i in (1, 2, 3):
        k, n = (SHARED_W2_K, D) if i == 2 else (D, MOE_INTER_LOCAL)
        initial[f"shared_w{i}"] = 0 if exact else lambda shape=(TP_SIZE, k, n): small_fp8(shape)
        initial[f"shared_s{i}"] = 1.0 if exact else lambda shape=(TP_SIZE, k // MX_GROUP, n): small_scale(shape)

    @cache
    def routed_banks():
        prefix = (TP_SIZE, CASE_EXPERTS) if MOE_PLACEMENT == TP else (CASE_EXPERTS,)
        if exact:
            # One contribution per output column preserves exact BF16 sums across placements.
            w1 = torch.zeros((*prefix, D, W2_K), dtype=torch.uint8)
            down = torch.zeros((*prefix, W2_K, D), dtype=torch.uint8)
            for expert in range(CASE_EXPERTS):
                rank = expert % TP_SIZE
                bank = (rank, expert) if MOE_PLACEMENT == TP else (expert,)
                channel = expert if MOE_PLACEMENT == TP else rank * MOE_INTER_LOCAL + expert
                w1[(*bank, expert, channel)] = 2
                down[(*bank, channel, D - 1 - expert)] = 2
            w3 = w1
            w2 = pack_fp4_panels(down, OUT_TILE)
            if OUT_TILE == 160:
                w2 = pack_w2_zn_panels(w2)
            s1 = s3 = torch.full((*prefix, D // MX_GROUP, W2_K), 127, dtype=torch.uint8)
            s2 = torch.full((*prefix, W2_K // MX_GROUP, D), 127, dtype=torch.uint8)
        else:
            def gate_up():
                codes = small_fp4_indices((*prefix, D, inter), (0, pad))
                scales = torch.randint(119, 123, (*prefix, D // MX_GROUP, inter), dtype=torch.uint8)
                return codes, F.pad(scales, (0, pad), value=127)

            w1, s1 = gate_up()
            w2 = small_fp4_panels((*prefix, inter, D), OUT_TILE, (0, 0, 0, pad))
            if OUT_TILE == 160:
                w2 = pack_w2_zn_panels(w2)
            s2 = torch.randint(119, 123, (*prefix, inter // MX_GROUP, D), dtype=torch.uint8)
            s2 = F.pad(s2, (0, 0, 0, pad // MX_GROUP), value=127)
            w3, s3 = gate_up()
        banks = {
            "w13": pack_routed_w13(w1, w3),
            "s13": pack_routed_w13_scales(s1, s3),
            "w2": w2,
            "s2": pack_mx_b_scale_banks(s2),
        }
        if MOE_PLACEMENT != TP:
            order = torch.tensor([local_expert_ids(MOE_PLACEMENT, CASE_EXPERTS, TP_SIZE, rank)
                                  for rank in range(TP_SIZE)])
            banks = {name: tensor[order] for name, tensor in banks.items()}
        for name in ("s13", "s2"):
            banks[name] = banks[name].view(torch.float8_e8m0fnu)
        return banks

    for name in ("w13", "s13", "w2", "s2"):
        initial[name] = lambda name=name: routed_banks()[name]
    return operator_specs(moe_test, initial)


def validate():
    import argparse

    from golden import ratio_allclose

    from .validation import exact_fp8_bytes, run_operator

    parser = argparse.ArgumentParser()
    add_moe_placement_option(parser)
    parser.add_argument("--exact-fixture", action="store_true")
    exact = parser.parse_known_args()[0].exact_fixture
    output_atol = output_rtol = 0.0 if exact else 0.015

    if W13_WIDE_ENABLED and not HAS_BIND_RESERVED_MAT:
        raise RuntimeError(
            "Wide routed MoE placements require pl.tile.bind_reserved_mat (companion pypto PR #3948)"
        )

    run_operator(moe_test, lambda: build_tensor_specs(exact=exact), golden_moe, rtol=0.015, atol=0.015, parser=parser,
                 compare_fn={"output": ratio_allclose(atol=output_atol, rtol=output_rtol, max_error_ratio=0 if exact else 1e-4),
                             "tail_scales": exact_fp8_bytes, "next_collapsed": compare_decode_collapse})


if __name__ == "__main__":
    validate()
