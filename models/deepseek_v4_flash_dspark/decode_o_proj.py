# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: devices=2
"""DeepSeek-V4 decode output projections and their TP communication."""

from math import gcd
import sys

import config


# TP-derived shapes freeze at import time, so select the TP world before the
# config read below.
_TP_CHOICES = (1, 2, 4)
_TP_DEFAULT = 2


def _parse_tp_argv():
    for index, arg in enumerate(sys.argv):
        if arg == "--tp" and index + 1 < len(sys.argv):
            return int(sys.argv[index + 1])
        if arg.startswith("--tp="):
            return int(arg.split("=", 1)[1])
    return _TP_DEFAULT


TP_SIZE = _parse_tp_argv()
if TP_SIZE not in _TP_CHOICES:
    raise ValueError(f"--tp must be one of {_TP_CHOICES} (got {TP_SIZE})")
config.TP = TP_SIZE

import pypto.language as pl
import pypto.language.distributed as pld

from hc_post import HC_D_BLOCKS, HC_D_TILE

from config import (
    DECODE_TOKENS,
    FLASH as M,
    INT8_AMAX_EPS,
    INT8_SCALE_MAX,
)


# model config
D = M.hidden_size
H = M.num_attention_heads
HEAD_DIM = M.head_dim
O_LORA = M.o_lora_rank
O_GROUPS = M.o_groups
HEADS_PER_GROUP = H // O_GROUPS
O_GROUP_IN = HEADS_PER_GROUP * HEAD_DIM
LOCAL_T = DECODE_TOKENS // TP_SIZE
LOCAL_O_GROUPS = O_GROUPS // TP_SIZE
LOCAL_O_WIDTH = LOCAL_O_GROUPS * O_LORA

# dynamic shape variables
T_DYN = pl.dynamic("T_DYN")

# tiling and collective-native layouts
TOKEN_TILE = 16
COMM_ROW_TILE = 8
ATTENTION_PUBLISH_WORKERS = 48
O_RS_REDUCE_WORKERS = 48   # 128 row blocks; 8 left 40 of 48 AIV idle
O_RS_PUBLISH_WORKERS = 32
O_RS_DEQUANT_WORKERS = 12 * TP_SIZE  # 48 workers across the compact group at TP4
O_RS_PUT_T_TILE = 8
O_RS_D_TILE = gcd(4096, D)
LOCAL_T_PAD = (LOCAL_T + TOKEN_TILE - 1) // TOKEN_TILE * TOKEN_TILE
T_PAD = LOCAL_T_PAD
GROUP_T_PAD = TP_SIZE * LOCAL_T_PAD
ATTENTION_WINDOW_ROWS = LOCAL_O_GROUPS * GROUP_T_PAD
O_WINDOW_ROWS = TP_SIZE * LOCAL_T_PAD


def _token_tile(capacity, ceiling):
    """Largest TOKEN_TILE multiple up to `ceiling` that divides `capacity`."""
    for tile in range(min(ceiling, capacity) // TOKEN_TILE * TOKEN_TILE, 0, -TOKEN_TILE):
        if capacity % tile == 0:
            return tile
    return TOKEN_TILE


# local output projection tiling
A_K_TILE = 256
PROJ_A_MM_N_TILE = 128
PROJ_A_WORKERS = 24
PROJ_A_LARGE_N_TILE = 128
PROJ_A_ROW_TILE = 128  # proj_a token block; one block covers T_PAD, 8 tasks/group
B_K_TILE = 256
# Keep the INT32 proj-b accumulator within the A2/A3 tile buffer.
PROJ_B_MM_T_TILE = _token_tile(T_PAD, 128)
PROJ_B_SMALL_T_TILE = _token_tile(T_PAD, 32)
PROJ_B_MEDIUM_T_TILE = _token_tile(T_PAD, 96)
PROJ_B_MM_N_TILE = 256
PROJ_B_ACT_N_TILE = 512
QUANT_TOKEN_TILE = 8
QUANT_TASK_T_TILE = 32
PROJ_B_D_TILE = 512  # proj_b_mm D chunk per task; coarser starves the 24 AIC cores
PROJ_B_ACT_T_TILE = 8
PROJ_B_ACT_TASK_T_TILE = 32  # proj_b_act token block per task

# TP-sharded output projection tiling
O_A_T_TILE = 128
O_A_K_TILE = 256
O_A_N_TILE = 128
QUANT_T_TILE = 8
O_A_QUANT_TASK_T_TILE = 16
O_A_QUANT_WORKERS = 6 * TP_SIZE  # 24 workers per local O group at TP4
O_B_T_TILE = _token_tile(LOCAL_T_PAD, 128)
O_B_K_TILE = 256
O_B_N_TILE = 256
O_B_D_TILE = 512
ACT_T_TILE = 16
ACT_N_TILE = 512

# fixture
FIXTURE_LOCAL_T = max(1, LOCAL_T - 1)
FIXTURE_RS_LOCAL_T = 7
FIXTURE_OUTPUT_SENTINEL = -7.0

if DECODE_TOKENS % TP_SIZE != 0:
    raise ValueError(f"decode tokens {DECODE_TOKENS} must be divisible by TP size {TP_SIZE}")
if O_GROUPS % TP_SIZE != 0:
    raise ValueError(f"output groups {O_GROUPS} must be divisible by TP size {TP_SIZE}")
if O_GROUP_IN % O_A_K_TILE != 0:
    raise ValueError(f"O-A input {O_GROUP_IN} must be divisible by K tile {O_A_K_TILE}")
if O_LORA % O_A_N_TILE != 0:
    raise ValueError(f"O-A output {O_LORA} must be divisible by N tile {O_A_N_TILE}")
if O_LORA % O_B_K_TILE != 0:
    raise ValueError(f"O-B group width {O_LORA} must be divisible by K tile {O_B_K_TILE}")
if D % O_B_D_TILE != 0 or O_B_D_TILE % O_B_N_TILE != 0:
    raise ValueError("O-B output tiles must divide the hidden dimension")
if D % ACT_N_TILE != 0:
    raise ValueError(f"O-B activation tile {ACT_N_TILE} must divide hidden size {D}")
if D % O_RS_D_TILE != 0:
    raise ValueError(f"O-B ReduceScatter tile {O_RS_D_TILE} must divide hidden size {D}")
if O_RS_REDUCE_WORKERS % TP_SIZE != 0:
    raise ValueError(f"TP size {TP_SIZE} must divide O-B ReduceScatter workers {O_RS_REDUCE_WORKERS}")
if O_RS_PUBLISH_WORKERS % TP_SIZE != 0:
    raise ValueError(f"TP size {TP_SIZE} must divide O-B publish workers {O_RS_PUBLISH_WORKERS}")
if LOCAL_T_PAD % O_B_T_TILE != 0:
    raise ValueError(f"O-B token tile {O_B_T_TILE} must divide local token capacity {LOCAL_T_PAD}")
if GROUP_T_PAD % O_B_T_TILE != 0:
    raise ValueError(f"O-B token tile {O_B_T_TILE} must divide token capacity {GROUP_T_PAD}")
if T_PAD % PROJ_B_MM_T_TILE != 0:
    raise ValueError(
        f"proj_b_mm token tile {PROJ_B_MM_T_TILE} must divide token capacity {T_PAD}"
    )


@pl.jit.inline
def _decode_o_proj_tp1_partials(
    o_packed: pl.Tensor[[O_GROUPS * T_PAD, O_GROUP_IN], pl.BF16],
    wo_a: pl.Tensor[[O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16, pl.NZ],
    wo_b: pl.Tensor[[O_GROUPS, D, O_LORA], pl.INT8, pl.NZ],
    t_dim: pl.Scalar[pl.INDEX],
    heads_dep: pl.Scalar[pl.TASK_ID],
    proj_b_tids: pl.Array[O_GROUPS, pl.TASK_ID],
    ROW_TILE: pl.constexpr,
    A_COL_TILE: pl.constexpr,
):
    """Compute INT32 group partials and their FP32 activation scales."""
    proj_a_rows = (t_dim + PROJ_A_ROW_TILE - 1) // PROJ_A_ROW_TILE
    proj_a_units = proj_a_rows * (O_LORA // A_COL_TILE)
    proj_b_t_rows = (t_dim + ROW_TILE - 1) // ROW_TILE
    proj_b_padded_rows = proj_b_t_rows * ROW_TILE

    # Back-to-back grouped output projection: proj_a[g] -> quant[g] -> proj_b[g]
    # pipelines per group; the per-group amax keeps the quant reduction inside one
    # O_LORA group. manual_scope suppresses auto-dep, so every edge is explicit:
    # proj_a waits on heads_dep, quant[g] on proj_a[g], proj_b[g] on quant[g].
    # proj_b_act combines the group partials with their row scales and is the
    # consolidated attn_out writer.
    o_r_pad = pl.create_tensor([T_PAD, O_GROUPS * O_LORA], dtype=pl.FP32)
    o_r_i8_pad = pl.create_tensor([T_PAD, O_GROUPS * O_LORA], dtype=pl.INT8)
    act_scale_dq = pl.create_tensor([O_GROUPS, T_PAD], dtype=pl.FP32)
    # Per-group INT32 partials: proj_b_mm writes group g's contribution to output
    # channel n at partials[:, g*D + n]. No atomic-add -> no zero-seed.
    partials = pl.create_tensor([T_PAD, O_GROUPS * D], dtype=pl.INT32)

    with pl.manual_scope():
        for g in pl.parallel(O_GROUPS):
            row_base_o = g * T_PAD
            out_col_g = g * O_LORA

            with pl.spmd(pl.min(proj_a_units, PROJ_A_WORKERS), name_hint="proj_a_mm", deps=[heads_dep],
                         allow_early_resolve=True) as pa_tid:
                for pa_unit in pl.range(pl.tile.get_block_idx(), proj_a_units, PROJ_A_WORKERS):
                    pa_rb = pa_unit // (O_LORA // A_COL_TILE)  # row block outermost
                    nf = pa_unit % (O_LORA // A_COL_TILE)
                    pa_r0 = pa_rb * PROJ_A_ROW_TILE
                    pa_rows = pl.min(PROJ_A_ROW_TILE, t_dim - pa_r0)
                    pa_src0 = row_base_o + pa_r0
                    n0 = nf * A_COL_TILE
                    xa_first = pl.slice(o_packed, [PROJ_A_ROW_TILE, A_K_TILE], [pa_src0, 0], valid_shape=[pa_rows, A_K_TILE])
                    wa_first = wo_a[g : g + 1, n0 : n0 + A_COL_TILE, 0 : A_K_TILE]
                    acc_a = pl.matmul(xa_first, wa_first, out_dtype=pl.FP32, b_trans=True)
                    for kb in pl.pipeline(1, O_GROUP_IN // A_K_TILE, stage=4):
                        k0 = kb * A_K_TILE
                        xa_k_chunk = pl.slice(o_packed, [PROJ_A_ROW_TILE, A_K_TILE], [pa_src0, k0], valid_shape=[pa_rows, A_K_TILE])
                        wa_k_chunk = wo_a[g : g + 1, n0 : n0 + A_COL_TILE, k0 : k0 + A_K_TILE]
                        acc_a = pl.matmul_acc(acc_a, xa_k_chunk, wa_k_chunk, b_trans=True)
                    # acc_a is 3D (wo_a keeps its group axis), which subscript-write cannot express.
                    o_r_pad = pl.assemble(o_r_pad, acc_a, [pa_r0, out_col_g + n0])

            col_g = g * O_LORA
            with pl.spmd((t_dim + QUANT_TASK_T_TILE - 1) // QUANT_TASK_T_TILE, name_hint="quant", deps=[pa_tid], allow_early_resolve=True) as q_tid:
                quant_start = pl.tile.get_block_idx() * QUANT_TASK_T_TILE
                quant_end = pl.min(quant_start + QUANT_TASK_T_TILE, t_dim)
                quant_padded_end = (quant_end + QUANT_TOKEN_TILE - 1) // QUANT_TOKEN_TILE * QUANT_TOKEN_TILE
                for qt in pl.pipeline(quant_start, quant_padded_end, QUANT_TOKEN_TILE, stage=2):
                    oc_amax = o_r_pad[qt : qt + QUANT_TOKEN_TILE, col_g : col_g + O_LORA]
                    g_abs = pl.abs(oc_amax)
                    g_row_max = pl.row_max(g_abs)
                    g_row_max = pl.reshape(g_row_max, [1, QUANT_TOKEN_TILE])
                    g_amax_floor = pl.full([1, QUANT_TOKEN_TILE], dtype=pl.FP32, value=INT8_AMAX_EPS)
                    g_amax = pl.maximum(g_amax_floor, g_row_max)
                    g_scale_num = pl.full([1, QUANT_TOKEN_TILE], dtype=pl.FP32, value=INT8_SCALE_MAX)
                    g_sq_row = pl.div(g_scale_num, g_amax)
                    g_scale_dq = pl.mul(g_amax, 1.0 / INT8_SCALE_MAX)
                    act_scale_dq[g : g + 1, qt : qt + QUANT_TOKEN_TILE] = g_scale_dq
                    g_sq_col = pl.reshape(g_sq_row, [QUANT_TOKEN_TILE, 1])
                    oc_q = o_r_pad[qt : qt + QUANT_TOKEN_TILE, col_g : col_g + O_LORA]
                    oq_scaled = pl.row_expand_mul(oc_q, g_sq_col)
                    oq_i32 = pl.cast(oq_scaled, target_type=pl.INT32, mode="rint")
                    oq_half = pl.cast(oq_i32, target_type=pl.FP16, mode="round")
                    oq_i8 = pl.cast(oq_half, target_type=pl.INT8, mode="trunc")
                    o_r_i8_pad[qt : qt + QUANT_TOKEN_TILE, col_g : col_g + O_LORA] = oq_i8
                # Zero complete quantization tiles after the last active tile.
                if quant_start + QUANT_TASK_T_TILE >= t_dim:
                    quant_tail = (t_dim + QUANT_TOKEN_TILE - 1) // QUANT_TOKEN_TILE * QUANT_TOKEN_TILE
                    for zt in pl.range(quant_tail, proj_b_padded_rows, QUANT_TOKEN_TILE):
                        zero_half = pl.full([QUANT_TOKEN_TILE, O_LORA], dtype=pl.FP16, value=0.0)
                        o_r_i8_pad[zt : zt + QUANT_TOKEN_TILE, col_g : col_g + O_LORA] = pl.cast(
                            zero_half, target_type=pl.INT8, mode="trunc")

            if ROW_TILE > 96:
                with pl.spmd(D // PROJ_B_D_TILE, name_hint="proj_b_mm", deps=[q_tid], allow_early_resolve=True) as pb_tid:
                    dc = pl.tile.get_block_idx()
                    d0 = dc * PROJ_B_D_TILE
                    for nf in pl.range(PROJ_B_D_TILE // PROJ_B_MM_N_TILE):
                        n0 = d0 + nf * PROJ_B_MM_N_TILE
                        b_weight_resident = wo_b[g : g + 1, n0 : n0 + PROJ_B_MM_N_TILE, 0:O_LORA]
                        for tb in pl.range(proj_b_t_rows):
                            t0 = tb * ROW_TILE
                            b_act_full = o_r_i8_pad[t0 : t0 + ROW_TILE, col_g : col_g + O_LORA]
                            acc_b = pl.matmul(b_act_full, b_weight_resident, out_dtype=pl.INT32, b_trans=True)
                            acc_b_2d = pl.reshape(acc_b, [ROW_TILE, PROJ_B_MM_N_TILE])
                            partials[t0 : t0 + ROW_TILE, g * D + n0 : g * D + n0 + PROJ_B_MM_N_TILE] = acc_b_2d
                proj_b_tids[g] = pb_tid
            else:
                with pl.spmd(proj_b_t_rows * (D // PROJ_B_D_TILE), name_hint="proj_b_mm", deps=[q_tid], allow_early_resolve=True) as pb_tid:
                    pb_unit = pl.tile.get_block_idx()
                    tb = pb_unit // (D // PROJ_B_D_TILE)
                    dc = pb_unit % (D // PROJ_B_D_TILE)
                    t0 = tb * ROW_TILE
                    d0 = dc * PROJ_B_D_TILE
                    # Both N256 outputs consume the same activation. Keep it in
                    # L1 while streaming weights through the existing K pipeline.
                    activation_l1 = pl.load(
                        o_r_i8_pad, [t0, col_g], [ROW_TILE, O_LORA],
                        target_memory=pl.MemorySpace.Mat,
                    )
                    for nf in pl.range(PROJ_B_D_TILE // PROJ_B_MM_N_TILE):
                        n0 = d0 + nf * PROJ_B_MM_N_TILE
                        resident_acc_b = pl.create_tile(
                            [ROW_TILE, PROJ_B_MM_N_TILE], dtype=pl.INT32,
                            target_memory=pl.MemorySpace.Acc,
                        )
                        for kb in pl.pipeline(0, O_LORA // B_K_TILE, stage=2):
                            wb_k0 = kb * B_K_TILE
                            b_weight_l1 = pl.load(
                                wo_b, [g, n0, wb_k0], [1, PROJ_B_MM_N_TILE, B_K_TILE],
                                target_memory=pl.MemorySpace.Mat,
                            )
                            b_weight_2d = pl.reshape(b_weight_l1, [PROJ_B_MM_N_TILE, B_K_TILE])
                            b_weight_t = pl.tile.transpose_view(b_weight_2d)
                            b_act_l1 = pl.tile.slice(activation_l1, [ROW_TILE, B_K_TILE], [0, wb_k0])
                            # Mat operands retain the compiler's K128 L0 ping-pong.
                            resident_acc_b = pl.tile.matmul_acc(
                                resident_acc_b, b_act_l1, b_weight_t, init_cond=(kb == 0),
                            )
                        partials = pl.store(resident_acc_b, [t0, g * D + n0], partials)
                proj_b_tids[g] = pb_tid

    return partials, act_scale_dq


@pl.jit.inline
def _decode_o_proj_tp1_tiled(
    o_packed: pl.Tensor[[O_GROUPS * T_PAD, O_GROUP_IN], pl.BF16],
    wo_a: pl.Tensor[[O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16, pl.NZ],
    wo_b: pl.Tensor[[O_GROUPS, D, O_LORA], pl.INT8, pl.NZ],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    attn_out: pl.Tensor[[T_DYN, D], pl.BF16],
    heads_dep: pl.Scalar[pl.TASK_ID],
    ROW_TILE: pl.constexpr,
    A_COL_TILE: pl.constexpr,
):
    """Project local-token attention heads into BF16 hidden rows."""
    t_dim = pl.tensor.dim(attn_out, 0)
    act_t_blks = (t_dim + PROJ_B_ACT_TASK_T_TILE - 1) // PROJ_B_ACT_TASK_T_TILE
    proj_b_tids = pl.array.create(O_GROUPS, pl.TASK_ID)
    partials, act_scale_dq = _decode_o_proj_tp1_partials(
        o_packed, wo_a, wo_b, t_dim, heads_dep, proj_b_tids, ROW_TILE, A_COL_TILE,
    )

    # proj_b_act sums the O_GROUPS INT32 partials -- each dequantized by its group's
    # per-row act scale -- then applies the per-channel weight scale -> BF16. Explicit
    # deps on all proj_b_mm tasks bridge manual_scope -> the return's auto-dep.
    with pl.spmd(act_t_blks * (D // PROJ_B_ACT_N_TILE), name_hint="proj_b_act",
                 deps=[proj_b_tids[i] for i in range(O_GROUPS)], allow_early_resolve=True) as _act_tid:
        act_idx = pl.tile.get_block_idx()
        tblk = act_idx // (D // PROJ_B_ACT_N_TILE)  # token block outermost
        nreg = act_idx - tblk * (D // PROJ_B_ACT_N_TILE)
        ob_n0 = nreg * PROJ_B_ACT_N_TILE
        t0 = tblk * PROJ_B_ACT_TASK_T_TILE
        wb_scale = wo_b_scale[ob_n0 : ob_n0 + PROJ_B_ACT_N_TILE]
        wb_scale_chunk = pl.reshape(wb_scale, [1, PROJ_B_ACT_N_TILE])
        for b_tb in pl.range(t0, pl.min(t0 + PROJ_B_ACT_TASK_T_TILE, t_dim), PROJ_B_ACT_T_TILE):
            acc = pl.full([PROJ_B_ACT_T_TILE, PROJ_B_ACT_N_TILE], dtype=pl.FP32, value=0.0)
            for act_g in pl.pipeline(O_GROUPS, stage=2):
                p_col0 = act_g * D + ob_n0
                p_g = partials[b_tb : b_tb + PROJ_B_ACT_T_TILE, p_col0 : p_col0 + PROJ_B_ACT_N_TILE]
                g_scale_row = act_scale_dq[act_g : act_g + 1, b_tb : b_tb + PROJ_B_ACT_T_TILE]
                g_scale = pl.reshape(g_scale_row, [PROJ_B_ACT_T_TILE, 1])
                p_g_f32 = pl.cast(p_g, target_type=pl.FP32, mode="none")
                p_g_scaled = pl.row_expand_mul(p_g_f32, g_scale)
                acc = pl.add(acc, p_g_scaled)
            out_t = pl.col_expand_mul(acc, wb_scale_chunk)
            out_bf16 = pl.cast(out_t, target_type=pl.BF16, mode="rint")
            attn_out[b_tb : b_tb + PROJ_B_ACT_T_TILE, ob_n0 : ob_n0 + PROJ_B_ACT_N_TILE] = out_bf16

    return attn_out


@pl.jit.inline(auto_scope=False)
def decode_o_proj_tp1(
    o_packed: pl.Tensor[[O_GROUPS * T_PAD, O_GROUP_IN], pl.BF16],
    wo_a: pl.Tensor[[O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16, pl.NZ],
    wo_b: pl.Tensor[[O_GROUPS, D, O_LORA], pl.INT8, pl.NZ],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    attn_out: pl.Tensor[[T_DYN, D], pl.BF16],
    heads_dep: pl.Scalar[pl.TASK_ID],
):
    """Project attention outputs with a row tile selected by token count."""
    t_dim = pl.tensor.dim(attn_out, 0)
    if t_dim <= 32:
        attn_out = _decode_o_proj_tp1_tiled(o_packed, wo_a, wo_b, wo_b_scale, attn_out, heads_dep, PROJ_B_SMALL_T_TILE, PROJ_A_MM_N_TILE)
    elif t_dim <= 96:
        attn_out = _decode_o_proj_tp1_tiled(o_packed, wo_a, wo_b, wo_b_scale, attn_out, heads_dep, PROJ_B_MEDIUM_T_TILE, PROJ_A_MM_N_TILE)
    else:
        attn_out = _decode_o_proj_tp1_tiled(o_packed, wo_a, wo_b, wo_b_scale, attn_out, heads_dep, PROJ_B_MM_T_TILE, PROJ_A_LARGE_N_TILE)
    return attn_out


HC_MULT = M.hc_mult
HC_ACT_WORKERS = 48


@pl.jit.inline
def _decode_o_proj_tp1_hc_tiled(
    o_packed: pl.Tensor[[O_GROUPS * T_PAD, O_GROUP_IN], pl.BF16],
    wo_a: pl.Tensor[[O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16, pl.NZ],
    wo_b: pl.Tensor[[O_GROUPS, D, O_LORA], pl.INT8, pl.NZ],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    residual: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    post: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    comb: pl.Tensor[[T_DYN, HC_MULT * HC_MULT], pl.FP32],
    x_out: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    heads_dep: pl.Scalar[pl.TASK_ID],
    ROW_TILE: pl.constexpr,
    A_COL_TILE: pl.constexpr,
):
    """Fuse O-B dequantization, BF16 rounding and FP32 HC post-mix."""
    t_dim = pl.tensor.dim(x_out, 0)
    proj_b_tids = pl.array.create(O_GROUPS, pl.TASK_ID)
    partials, act_scale_dq = _decode_o_proj_tp1_partials(
        o_packed, wo_a, wo_b, t_dim, heads_dep, proj_b_tids, ROW_TILE, A_COL_TILE,
    )

    _decode_o_proj_hc_post(partials, act_scale_dq, wo_b_scale, residual, post, comb, x_out, proj_b_tids)
    return x_out


@pl.jit.inline(auto_scope=False)
def _decode_o_proj_hc_post(
    partials: pl.Tensor[[T_PAD, O_GROUPS * D], pl.INT32],
    act_scale_dq: pl.Tensor[[O_GROUPS, T_PAD], pl.FP32],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    residual: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    post: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    comb: pl.Tensor[[T_DYN, HC_MULT * HC_MULT], pl.FP32],
    x_out: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    proj_b_tids: pl.Array[O_GROUPS, pl.TASK_ID],
):
    """Dequantize projection partials and mix HC rows with bounded UB storage."""
    t_dim = pl.tensor.dim(x_out, 0)
    act_token_tile = pl.max((t_dim * HC_D_BLOCKS + HC_ACT_WORKERS - 1) // HC_ACT_WORKERS, 1)
    act_t_blks = (t_dim + act_token_tile - 1) // act_token_tile
    y_flat = pl.reshape(x_out, [t_dim, HC_MULT * D])
    with pl.spmd(act_t_blks * HC_D_BLOCKS, name_hint="proj_b_act_hc_post",
                 deps=[proj_b_tids[i] for i in range(O_GROUPS)], allow_early_resolve=True) as _act_tid:
        act_idx = pl.tile.get_block_idx()
        t0 = act_idx // HC_D_BLOCKS * act_token_tile
        d0 = act_idx % HC_D_BLOCKS * HC_D_TILE
        wb_scale = pl.load(wo_b_scale, [d0], [HC_D_TILE], target_memory=pl.MemorySpace.Vec)
        wb_scale_row = pl.reshape(wb_scale, [1, HC_D_TILE])
        for t in pl.pipeline(t0, pl.min(t0 + act_token_tile, t_dim), stage=2):
            acc = pl.tile.full([1, HC_D_TILE], dtype=pl.FP32, value=0.0)
            for act_g in pl.pipeline(O_GROUPS, stage=2):
                p_col0 = act_g * D + d0
                p_g = pl.load(partials, [t, p_col0], [1, HC_D_TILE], target_memory=pl.MemorySpace.Vec)
                g_scale = pl.read(act_scale_dq, [act_g, t])
                p_g_f32 = pl.cast(p_g, target_type=pl.FP32, mode="none")
                acc = pl.add(acc, pl.mul(p_g_f32, g_scale))
            out_t = pl.mul(acc, wb_scale_row)
            # Preserve the projection's BF16 rounding before FP32 HC math.
            out_bf16 = pl.cast(out_t, target_type=pl.BF16, mode="rint")
            x_row = pl.cast(out_bf16, target_type=pl.FP32)
            residual_tile = pl.load(
                residual, [t, 0, d0], [1, HC_MULT, HC_D_TILE],
                target_memory=pl.MemorySpace.Vec,
            )
            residual_bank = pl.reshape(residual_tile, [HC_MULT, HC_D_TILE])
            for out_h in pl.unroll(HC_MULT):
                post_w = pl.read(post, [t, out_h])
                y_row = pl.mul(x_row, post_w)
                for in_h in pl.unroll(HC_MULT):
                    comb_w = pl.read(comb, [t, in_h * HC_MULT + out_h])
                    res_row = pl.tile.slice(residual_bank, [1, HC_D_TILE], [in_h, 0])
                    y_row = pl.add(y_row, pl.mul(res_row, comb_w))
                out_d0 = out_h * D + d0
                y_flat = pl.store(y_row, [t, out_d0], y_flat)
    return x_out


@pl.jit.inline(auto_scope=False)
def decode_o_proj_tp1_hc(
    o_packed: pl.Tensor[[O_GROUPS * T_PAD, O_GROUP_IN], pl.BF16],
    wo_a: pl.Tensor[[O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16, pl.NZ],
    wo_b: pl.Tensor[[O_GROUPS, D, O_LORA], pl.INT8, pl.NZ],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    residual: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    post: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    comb: pl.Tensor[[T_DYN, HC_MULT * HC_MULT], pl.FP32],
    x_out: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    heads_dep: pl.Scalar[pl.TASK_ID],
):
    """Fuse TP1 projection and HC post with bounded residual tiles."""
    t_dim = pl.tensor.dim(x_out, 0)
    if t_dim <= 32:
        _decode_o_proj_tp1_hc_tiled(
            o_packed, wo_a, wo_b, wo_b_scale, residual, post, comb, x_out,
            heads_dep, PROJ_B_SMALL_T_TILE, PROJ_A_MM_N_TILE,
        )
    elif t_dim <= 96:
        _decode_o_proj_tp1_hc_tiled(
            o_packed, wo_a, wo_b, wo_b_scale, residual, post, comb, x_out,
            heads_dep, PROJ_B_MEDIUM_T_TILE, PROJ_A_MM_N_TILE,
        )
    else:
        _decode_o_proj_tp1_hc_tiled(
            o_packed, wo_a, wo_b, wo_b_scale, residual, post, comb, x_out,
            heads_dep, PROJ_B_MM_T_TILE, PROJ_A_LARGE_N_TILE,
        )
    return x_out


A2A_STRIP_MAX_ROWS = max(1, (176 * 1024) // (2 * O_GROUP_IN))
A2A_STRIP_COUNT = (GROUP_T_PAD + A2A_STRIP_MAX_ROWS - 1) // A2A_STRIP_MAX_ROWS
A2A_STRIP_ROWS = GROUP_T_PAD // A2A_STRIP_COUNT
A2A_STRIP_EXTRA = GROUP_T_PAD % A2A_STRIP_COUNT
A2A_STRIP_WORKERS = LOCAL_O_GROUPS * A2A_STRIP_COUNT if TP_SIZE == 2 else ATTENTION_PUBLISH_WORKERS


@pl.jit.incore
def o_group_a2a_gather(
    exchange_window: pld.DistributedTensor[[ATTENTION_WINDOW_ROWS, O_GROUP_IN], pl.BF16],
    local_groups_out: pl.Out[pl.Tensor[[ATTENTION_WINDOW_ROWS, O_GROUP_IN], pl.BF16]],
    group_t: pl.Scalar[pl.INT32],
):
    """Copy exchanged attention groups into the local projection buffer."""
    worker = pl.tile.get_block_idx()
    if TP_SIZE == 2:
        local_group = worker // A2A_STRIP_COUNT
        strip = worker % A2A_STRIP_COUNT
        strip_start = strip * A2A_STRIP_ROWS + pl.min(strip, A2A_STRIP_EXTRA)
        if strip_start < group_t:
            copy_row = local_group * GROUP_T_PAD + strip_start
            active = group_t - strip_start
            if strip < A2A_STRIP_EXTRA:
                wide_clip_payload = pl.slice(
                    exchange_window, [A2A_STRIP_ROWS + 1, O_GROUP_IN], [copy_row, 0],
                    valid_shape=[pl.min(active, A2A_STRIP_ROWS + 1), O_GROUP_IN],
                )
                local_groups_out[copy_row : copy_row + A2A_STRIP_ROWS + 1, 0:O_GROUP_IN] = wide_clip_payload
            else:
                narrow_clip_payload = pl.slice(
                    exchange_window, [A2A_STRIP_ROWS, O_GROUP_IN], [copy_row, 0],
                    valid_shape=[pl.min(active, A2A_STRIP_ROWS), O_GROUP_IN],
                )
                local_groups_out[copy_row : copy_row + A2A_STRIP_ROWS, 0:O_GROUP_IN] = narrow_clip_payload
    else:
        for local_group in pl.range(LOCAL_O_GROUPS):
            group_base_row = local_group * GROUP_T_PAD
            for group_row in pl.range(worker, group_t, ATTENTION_PUBLISH_WORKERS):
                copy_row = group_base_row + group_row
                local_groups_out[
                    copy_row : copy_row + 1,
                    0:O_GROUP_IN,
                ] = exchange_window[
                    copy_row : copy_row + 1,
                    0:O_GROUP_IN,
                ]
    return local_groups_out


@pl.jit.incore
def o_group_a2a_subrange_gather(
    local_groups_out: pl.Out[pl.Tensor[[ATTENTION_WINDOW_ROWS, O_GROUP_IN], pl.BF16]],
    exchange_window: pld.DistributedTensor[[ATTENTION_WINDOW_ROWS, O_GROUP_IN], pl.BF16],
    group_t: pl.Scalar[pl.INT32],
    first_strip: pl.Scalar[pl.INT32],
    strip_count: pl.Scalar[pl.INT32],
):
    worker = pl.tile.get_block_idx()
    active_workers = LOCAL_O_GROUPS * strip_count
    if worker < active_workers:
        local_group = worker // pl.max(1, strip_count)
        strip = first_strip + worker % pl.max(1, strip_count)
        strip_start = strip * A2A_STRIP_ROWS + pl.min(strip, A2A_STRIP_EXTRA)
        if strip_start < group_t:
            copy_row = local_group * GROUP_T_PAD + strip_start
            active = group_t - strip_start
            if strip < A2A_STRIP_EXTRA:
                wide_clip_payload = pl.slice(
                    exchange_window, [A2A_STRIP_ROWS + 1, O_GROUP_IN], [copy_row, 0],
                    valid_shape=[pl.min(active, A2A_STRIP_ROWS + 1), O_GROUP_IN],
                )
                local_groups_out[copy_row : copy_row + A2A_STRIP_ROWS + 1, 0:O_GROUP_IN] = wide_clip_payload
            else:
                narrow_clip_payload = pl.slice(
                    exchange_window, [A2A_STRIP_ROWS, O_GROUP_IN], [copy_row, 0],
                    valid_shape=[pl.min(active, A2A_STRIP_ROWS), O_GROUP_IN],
                )
                local_groups_out[copy_row : copy_row + A2A_STRIP_ROWS, 0:O_GROUP_IN] = narrow_clip_payload
    return local_groups_out


@pl.jit.inline
def o_group_a2a_split(
    local_groups_out: pl.Tensor[[ATTENTION_WINDOW_ROWS, O_GROUP_IN], pl.BF16],
    exchange_window: pld.DistributedTensor[[ATTENTION_WINDOW_ROWS, O_GROUP_IN], pl.BF16],
    exchange_signal: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    group_base: pl.Scalar[pl.INT32],
    tp_rank: pl.Scalar[pl.INT32],
    local_t: pl.Scalar[pl.INT32],
    publish_dep: pl.Scalar[pl.TASK_ID],
    publish_count: pl.Scalar[pl.INT32],
):
    """Finish a non-overlapping producer-fused exchange and release its window."""
    group_t = TP_SIZE * local_t
    wide_rows = A2A_STRIP_ROWS + 1
    wide_span = A2A_STRIP_EXTRA * wide_rows
    seam_wide = pl.min(local_t, wide_span)
    seam_narrow = pl.max(0, local_t - wide_span)
    active_wide = pl.min(group_t, wide_span)
    active_narrow = pl.max(0, group_t - wide_span)
    seam_floor = seam_wide // wide_rows + seam_narrow // A2A_STRIP_ROWS
    seam_ceil = (seam_wide + wide_rows - 1) // wide_rows + (seam_narrow + A2A_STRIP_ROWS - 1) // A2A_STRIP_ROWS
    active_ceil = (active_wide + wide_rows - 1) // wide_rows + (active_narrow + A2A_STRIP_ROWS - 1) // A2A_STRIP_ROWS
    if tp_rank == 0:
        self_start = 0
        self_count = seam_floor
        peer_start = seam_floor
        peer_count = active_ceil - seam_floor
    else:
        self_start = seam_ceil
        self_count = active_ceil - seam_ceil
        peer_start = 0
        peer_count = seam_ceil

    if False:
        gather_specialize = pl.create_tensor([ATTENTION_WINDOW_ROWS, O_GROUP_IN], dtype=pl.BF16)
        o_group_a2a_subrange_gather(gather_specialize, exchange_window, group_t, peer_start, peer_count)

    if self_count > 0:
        local_groups_out, self_tid = pl.spmd_submit(
            self.o_group_a2a_subrange_gather,  # noqa: F821 - materialized by @pl.jit
            local_groups_out, pl.no_dep(exchange_window), group_t, self_start, self_count,
            core_num=LOCAL_O_GROUPS * self_count, deps=[publish_dep],
        )
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="o_group_a2a_wait", deps=[publish_dep]) as wait_tid:
            expected = pl.cast(publish_count, pl.INT32)
            for source_tp in pl.range(TP_SIZE):
                if source_tp != tp_rank:
                    pld.system.wait(signal=exchange_signal, offsets=[source_tp, 0], expected=expected, cmp=pld.WaitCmp.Ge)

        local_groups_out, gather_tid = pl.spmd_submit(
            self.o_group_a2a_subrange_gather,  # noqa: F821 - materialized by @pl.jit
            local_groups_out, pl.no_dep(exchange_window), group_t, peer_start, peer_count,
            core_num=LOCAL_O_GROUPS * peer_count, deps=[wait_tid],
            attrs={"arg_directions": [pl.adir.output_existing, pl.adir.no_dep,
                                      pl.adir.scalar, pl.adir.scalar, pl.adir.scalar]},
        )
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="o_group_a2a_complete", deps=[self_tid, gather_tid], no_dep_args=[exchange_signal]):
            completion_anchor = pl.read(local_groups_out, [0, 0])
            for peer_tp in pl.range(TP_SIZE):
                if peer_tp != tp_rank:
                    pld.system.notify(
                        target=exchange_signal,
                        peer=group_base + peer_tp,
                        offsets=[tp_rank, 0],
                        value=1,
                        op=pld.NotifyOp.AtomicAdd,
                    )

            completion_expected = pl.cast(publish_count + 1, pl.INT32)
            for source_tp in pl.range(TP_SIZE):
                if source_tp != tp_rank:
                    pld.system.wait(
                        signal=exchange_signal,
                        offsets=[source_tp, 0],
                        expected=completion_expected,
                        cmp=pld.WaitCmp.Ge,
                    )

            reset_value = pl.cast(-completion_expected, pl.INT32)
            self_rank = group_base + tp_rank
            for source_tp in pl.range(TP_SIZE):
                if source_tp != tp_rank:
                    pld.system.notify(
                        target=exchange_signal,
                        peer=self_rank,
                        offsets=[source_tp, 0],
                        value=reset_value,
                        op=pld.NotifyOp.AtomicAdd,
                    )
            pl.write(local_groups_out, [0, 0], completion_anchor)
    else:
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="o_group_a2a_wait", deps=[publish_dep]) as wait_tid:
            expected = pl.cast(publish_count, pl.INT32)
            for source_tp in pl.range(TP_SIZE):
                if source_tp != tp_rank:
                    pld.system.wait(signal=exchange_signal, offsets=[source_tp, 0], expected=expected, cmp=pld.WaitCmp.Ge)

        group_t = TP_SIZE * local_t
        # Specialize the explicit SPMD callee on a scratch output.
        if False:
            gather_specialize = pl.create_tensor([ATTENTION_WINDOW_ROWS, O_GROUP_IN], dtype=pl.BF16)
            o_group_a2a_gather(gather_specialize, exchange_window, group_t)
        local_groups_out, gather_tid = pl.spmd_submit(
            self.o_group_a2a_gather,  # noqa: F821 - materialized by @pl.jit
            local_groups_out, pl.no_dep(exchange_window), group_t,
            core_num=A2A_STRIP_WORKERS, deps=[wait_tid],
        )

        if TP_SIZE > 1:
            with pl.at(level=pl.Level.CORE_GROUP, name_hint="o_group_a2a_complete", deps=[gather_tid], no_dep_args=[exchange_signal]):
                completion_anchor = pl.read(local_groups_out, [0, 0])
                for peer_tp in pl.range(TP_SIZE):
                    if peer_tp != tp_rank:
                        pld.system.notify(
                            target=exchange_signal,
                            peer=group_base + peer_tp,
                            offsets=[tp_rank, 0],
                            value=1,
                            op=pld.NotifyOp.AtomicAdd,
                        )

                completion_expected = pl.cast(publish_count + 1, pl.INT32)
                for source_tp in pl.range(TP_SIZE):
                    if source_tp != tp_rank:
                        pld.system.wait(
                            signal=exchange_signal,
                            offsets=[source_tp, 0],
                            expected=completion_expected,
                            cmp=pld.WaitCmp.Ge,
                        )

                reset_value = pl.cast(-completion_expected, pl.INT32)
                self_rank = group_base + tp_rank
                for source_tp in pl.range(TP_SIZE):
                    if source_tp != tp_rank:
                        pld.system.notify(
                            target=exchange_signal,
                            peer=self_rank,
                            offsets=[source_tp, 0],
                            value=reset_value,
                            op=pld.NotifyOp.AtomicAdd,
                        )
                pl.write(local_groups_out, [0, 0], completion_anchor)
    return local_groups_out, exchange_signal


@pl.jit.inline
def o_group_a2a(
    local_groups_out: pl.Tensor[[ATTENTION_WINDOW_ROWS, O_GROUP_IN], pl.BF16],
    exchange_window: pld.DistributedTensor[[ATTENTION_WINDOW_ROWS, O_GROUP_IN], pl.BF16],
    exchange_signal: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    group_base: pl.Scalar[pl.INT32],
    tp_rank: pl.Scalar[pl.INT32],
    local_t: pl.Scalar[pl.INT32],
    publish_dep: pl.Scalar[pl.TASK_ID],
    publish_count: pl.Scalar[pl.INT32],
):
    """Finish a non-overlapping producer-fused exchange and release its window."""
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="o_group_a2a_wait", deps=[publish_dep]) as wait_tid:
        expected = pl.cast(publish_count, pl.INT32)
        for source_tp in pl.range(TP_SIZE):
            if source_tp != tp_rank:
                pld.system.wait(signal=exchange_signal, offsets=[source_tp, 0], expected=expected, cmp=pld.WaitCmp.Ge)

    group_t = TP_SIZE * local_t
    # Specialize the explicit SPMD callee on a scratch output.
    if False:
        gather_specialize = pl.create_tensor([ATTENTION_WINDOW_ROWS, O_GROUP_IN], dtype=pl.BF16)
        o_group_a2a_gather(exchange_window, gather_specialize, group_t)
    local_groups_out, gather_tid = pl.spmd_submit(
        self.o_group_a2a_gather,  # noqa: F821 - materialized by @pl.jit
        pl.no_dep(exchange_window),
        local_groups_out,
        group_t,
        core_num=A2A_STRIP_WORKERS, deps=[wait_tid],
    )

    if TP_SIZE > 1:
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="o_group_a2a_complete", deps=[gather_tid], no_dep_args=[exchange_signal]):
            completion_anchor = pl.read(local_groups_out, [0, 0])
            for peer_tp in pl.range(TP_SIZE):
                if peer_tp != tp_rank:
                    pld.system.notify(
                        target=exchange_signal,
                        peer=group_base + peer_tp,
                        offsets=[tp_rank, 0],
                        value=1,
                        op=pld.NotifyOp.AtomicAdd,
                    )

            completion_expected = pl.cast(publish_count + 1, pl.INT32)
            for source_tp in pl.range(TP_SIZE):
                if source_tp != tp_rank:
                    pld.system.wait(
                        signal=exchange_signal,
                        offsets=[source_tp, 0],
                        expected=completion_expected,
                        cmp=pld.WaitCmp.Ge,
                    )

            reset_value = pl.cast(-completion_expected, pl.INT32)
            self_rank = group_base + tp_rank
            for source_tp in pl.range(TP_SIZE):
                if source_tp != tp_rank:
                    pld.system.notify(
                        target=exchange_signal,
                        peer=self_rank,
                        offsets=[source_tp, 0],
                        value=reset_value,
                        op=pld.NotifyOp.AtomicAdd,
                    )
            pl.write(local_groups_out, [0, 0], completion_anchor)
    return local_groups_out, exchange_signal


if TP_SIZE == 2:
    o_group_a2a = o_group_a2a_split


@pl.jit
def l2_o_group_a2a(
    attention_grouped: pl.Tensor[[O_GROUPS * LOCAL_T_PAD, O_GROUP_IN], pl.BF16],
    attention_window: pld.DistributedTensor[[ATTENTION_WINDOW_ROWS, O_GROUP_IN], pl.BF16],
    attention_signal: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    attention_local_groups: pl.InOut[pl.Tensor[[LOCAL_O_GROUPS * GROUP_T_PAD, O_GROUP_IN], pl.BF16]],
    group_base: pl.Scalar[pl.INT32],
    tp_rank: pl.Scalar[pl.INT32],
    local_t: pl.Scalar[pl.INT32],
) -> None:
    """Publish one grouped token tile per O-group, then exchange it on one TP rank."""
    with pl.spmd(ATTENTION_PUBLISH_WORKERS, name_hint="o_group_a2a_fixture_publish") as publish_tid:
        worker = pl.tile.get_block_idx()
        for global_group in pl.range(worker, O_GROUPS, ATTENTION_PUBLISH_WORKERS):
            destination_rank = global_group // LOCAL_O_GROUPS
            local_group = global_group - destination_rank * LOCAL_O_GROUPS
            source_row = global_group * LOCAL_T_PAD
            target_row = local_group * GROUP_T_PAD + tp_rank * local_t
            pld.tensor.put(
                dst=attention_window,
                peer=group_base + destination_rank,
                src=attention_grouped,
                dst_offsets=[target_row, 0],
                src_offsets=[source_row, 0],
                shape=[local_t, O_GROUP_IN],
                chunk_rows=COMM_ROW_TILE,
                chunk_cols=O_GROUP_IN,
            )

        for destination_rank in pl.range(TP_SIZE):
            if destination_rank != tp_rank:
                pld.system.notify(
                    target=attention_signal,
                    peer=group_base + destination_rank,
                    offsets=[tp_rank, 0],
                    value=1,
                    op=pld.NotifyOp.AtomicAdd,
                )

    attention_local_groups, attention_signal = o_group_a2a(
        attention_local_groups,
        attention_window,
        attention_signal,
        group_base,
        tp_rank,
        local_t,
        publish_tid,
        ATTENTION_PUBLISH_WORKERS,
    )


@pl.jit.host
def l3_o_group_a2a(
    attention_grouped: pl.Tensor[[TP_SIZE, O_GROUPS * LOCAL_T_PAD, O_GROUP_IN], pl.BF16],
    attention_local_groups: pl.InOut[pl.Tensor[[TP_SIZE, ATTENTION_WINDOW_ROWS, O_GROUP_IN], pl.BF16]],
    local_t: pl.Scalar[pl.INT32],
):
    """Launch the grouped attention exchange on one TP group."""
    attention_window_buf = pld.alloc_window_buffer([ATTENTION_WINDOW_ROWS, O_GROUP_IN], dtype=pl.BF16)
    attention_signal_buf = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)

    for rank in pl.range(pld.world_size()):
        attention_window = pld.window(attention_window_buf, [ATTENTION_WINDOW_ROWS, O_GROUP_IN], dtype=pl.BF16)
        attention_signal = pld.window(attention_signal_buf, [TP_SIZE, 1], dtype=pl.INT32)
        l2_o_group_a2a(
            attention_grouped[rank],
            attention_window, attention_signal,
            attention_local_groups[rank],
            0, rank, local_t, device=rank,
        )


def build_o_group_a2a_specs(local_t=FIXTURE_LOCAL_T):
    """Build deterministic four-rank inputs with poisoned capacity rows."""
    import torch

    from golden import ScalarSpec, TensorSpec

    if local_t < 1 or local_t > LOCAL_T:
        raise ValueError(f"local_t must be in [1, {LOCAL_T}], got {local_t}")

    def init_attention_grouped():
        shape = (TP_SIZE, O_GROUPS * LOCAL_T_PAD, O_GROUP_IN)
        values = torch.arange(TP_SIZE * O_GROUPS * LOCAL_T_PAD * O_GROUP_IN, dtype=torch.int32)
        values = values.remainder(127).reshape(shape).to(torch.bfloat16)
        grouped = values.reshape(TP_SIZE, O_GROUPS, LOCAL_T_PAD, O_GROUP_IN)
        grouped[:, :, local_t:] = -2000.0
        return grouped.reshape(shape)

    attention_grouped_shape = [TP_SIZE, O_GROUPS * LOCAL_T_PAD, O_GROUP_IN]
    attention_local_shape = [TP_SIZE, LOCAL_O_GROUPS * GROUP_T_PAD, O_GROUP_IN]
    return [
        TensorSpec("attention_grouped", attention_grouped_shape, torch.bfloat16, init_value=init_attention_grouped),
        TensorSpec(
            "attention_local_groups", attention_local_shape, torch.bfloat16,
            init_value=FIXTURE_OUTPUT_SENTINEL, 
        ),
        ScalarSpec("local_t", torch.int32, local_t),
    ]


def golden_o_group_a2a(tensors):
    """Assemble the grouped exchange."""
    import torch

    local_t = int(tensors["local_t"])
    group_t = TP_SIZE * local_t
    grouped = tensors["attention_grouped"].reshape(TP_SIZE, O_GROUPS, LOCAL_T_PAD, O_GROUP_IN)
    exchanged = torch.full_like(tensors["attention_local_groups"], FIXTURE_OUTPUT_SENTINEL)
    for destination_rank in range(TP_SIZE):
        for local_group in range(LOCAL_O_GROUPS):
            global_group = destination_rank * LOCAL_O_GROUPS + local_group
            target_row = local_group * GROUP_T_PAD
            group_rows = grouped[:, global_group, :local_t].reshape(group_t, O_GROUP_IN)
            exchanged[destination_rank, target_row : target_row + group_t] = group_rows
    tensors["attention_local_groups"][:] = exchanged


@pl.jit.incore
def tp_o_rs_reduce(
    reduce_window: pld.DistributedTensor[[O_WINDOW_ROWS, D], pl.BF16],
    local_out: pl.Out[pl.Tensor[[T_DYN, D], pl.BF16]],
    local_t: pl.Scalar[pl.INT32],
):
    """Sum the received O-projection partials for the local tokens."""
    worker = pl.tile.get_block_idx()
    for block in pl.range(worker, local_t * (D // O_RS_D_TILE), O_RS_REDUCE_WORKERS):
        local_row = block // (D // O_RS_D_TILE)
        d_block = block - local_row * (D // O_RS_D_TILE)
        d0 = d_block * O_RS_D_TILE
        own_partial = pl.load(reduce_window, [local_row, d0], [1, O_RS_D_TILE])
        reduce_acc = pl.cast(own_partial, target_type=pl.FP32, mode="none")
        for source_tp in pl.range(1, TP_SIZE):
            source_row = source_tp * LOCAL_T_PAD + local_row
            source_partial = pl.load(reduce_window, [source_row, d0], [1, O_RS_D_TILE])
            source_fp32 = pl.cast(source_partial, target_type=pl.FP32, mode="none")
            reduce_acc = pl.add(reduce_acc, source_fp32)
        reduced = pl.cast(reduce_acc, target_type=pl.BF16, mode="rint")
        pl.store(reduced, [local_row, d0], local_out)
    return local_out


@pl.jit.inline
def o_proj_reduce_scatter(
    attention_local_groups: pl.Tensor[[LOCAL_O_GROUPS, GROUP_T_PAD, O_GROUP_IN], pl.BF16],
    wo_a: pl.Tensor[[LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16, pl.NZ],
    wo_b: pl.Tensor[[LOCAL_O_GROUPS, D, O_LORA], pl.INT8, pl.NZ],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    local_t: pl.Scalar[pl.INT32],
    local_out: pl.Tensor[[T_DYN, D], pl.BF16],
    reduce_window: pld.DistributedTensor[[O_WINDOW_ROWS, D], pl.BF16],
    reduce_signal: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    group_base: pl.Scalar[pl.INT32],
    tp_rank: pl.Scalar[pl.INT32],
):
    """Project O-B tiles directly into their ReduceScatter owner windows."""
    group_t = TP_SIZE * local_t
    o_a_rows = (group_t + O_A_T_TILE - 1) // O_A_T_TILE
    o_b_rows = (group_t + O_B_T_TILE - 1) // O_B_T_TILE
    o_b_group_t = o_b_rows * O_B_T_TILE

    attn_2d = pl.reshape(attention_local_groups, [LOCAL_O_GROUPS * GROUP_T_PAD, O_GROUP_IN])
    # Group rows remain compact across owners through A, quantization, and B.
    publish_all = pl.create_tensor([O_WINDOW_ROWS, D], dtype=pl.BF16)
    put_rows = (local_t + O_RS_PUT_T_TILE - 1) // O_RS_PUT_T_TILE
    group_quant_blocks = (group_t + O_A_QUANT_TASK_T_TILE - 1) // O_A_QUANT_TASK_T_TILE
    group_quant_tiles = (group_t + QUANT_T_TILE - 1) // QUANT_T_TILE
    group_pad_tiles = (o_b_group_t + QUANT_T_TILE - 1) // QUANT_T_TILE
    group_act_rows = (group_t + ACT_T_TILE - 1) // ACT_T_TILE
    pa_blocks = o_a_rows * (O_LORA // O_A_N_TILE)
    pb_blocks = o_b_rows * (D // O_B_D_TILE)
    dq_blocks = group_act_rows * (D // ACT_N_TILE)
    cube_workers = pl.system.available_cluster_count()
    aiv_workers = pl.system.available_aiv_count()
    pa_workers = pl.min(pa_blocks, cube_workers)
    pb_workers = pl.min(pb_blocks, cube_workers)
    quant_work = pl.max(group_quant_blocks, group_pad_tiles - group_quant_tiles)
    quant_workers = pl.min(pl.min(quant_work, O_A_QUANT_WORKERS), aiv_workers)
    dq_workers = pl.min(pl.min(dq_blocks, O_RS_DEQUANT_WORKERS), aiv_workers)
    group_a_fp32 = pl.create_tensor([GROUP_T_PAD, LOCAL_O_WIDTH], dtype=pl.FP32, manual_dep=True)
    group_a_i8 = pl.create_tensor([GROUP_T_PAD, LOCAL_O_WIDTH], dtype=pl.INT8, manual_dep=True)
    group_scale = pl.create_tensor([LOCAL_O_GROUPS, GROUP_T_PAD], dtype=pl.FP32, manual_dep=True)
    group_b_i32 = pl.create_tensor([GROUP_T_PAD, LOCAL_O_GROUPS * D], dtype=pl.INT32)

    for local_group in pl.parallel(LOCAL_O_GROUPS):
        attention_row = local_group * GROUP_T_PAD
        o_a_col = local_group * O_LORA

        with pl.spmd(pa_workers, name_hint="tp_o_a") as pa_tid:
            # Weight reads bypass L2.
            pl.set_cache_policy(wo_a, pl.CachePolicy.BYPASS)
            pa_worker = pl.tile.get_block_idx()
            for pa_unit in pl.range(pa_worker, pa_blocks, pl.tile.get_block_num()):
                pa_rb = pa_unit // (O_LORA // O_A_N_TILE)
                pa_nb = pa_unit % (O_LORA // O_A_N_TILE)
                pa_t0 = pa_rb * O_A_T_TILE
                pa_n0 = pa_nb * O_A_N_TILE
                pa_rows = pl.min(O_A_T_TILE, group_t - pa_t0)
                pa_src = attention_row + pa_t0
                pa_wrow = o_a_col + pa_n0
                pa_x0 = pl.slice(attn_2d, [O_A_T_TILE, O_A_K_TILE], [pa_src, 0], valid_shape=[pa_rows, O_A_K_TILE])
                pa_w0 = wo_a[local_group : local_group + 1, pa_n0 : pa_n0 + O_A_N_TILE, 0:O_A_K_TILE]
                pa_acc = pl.matmul(pa_x0, pa_w0, b_trans=True, out_dtype=pl.FP32)
                for pa_k0 in pl.pipeline(O_A_K_TILE, O_GROUP_IN, O_A_K_TILE, stage=2):
                    pa_xk = pl.slice(attn_2d, [O_A_T_TILE, O_A_K_TILE], [pa_src, pa_k0], valid_shape=[pa_rows, O_A_K_TILE])
                    pa_wk = wo_a[local_group : local_group + 1, pa_n0 : pa_n0 + O_A_N_TILE, pa_k0 : pa_k0 + O_A_K_TILE]
                    pa_acc = pl.matmul_acc(pa_acc, pa_xk, pa_wk, b_trans=True)
                pa_acc_2d = pl.reshape(pa_acc, [O_A_T_TILE, O_A_N_TILE])
                pa_valid = pl.set_validshape(pa_acc_2d, pa_rows, O_A_N_TILE)
                group_a_fp32[pa_t0 : pa_t0 + O_A_T_TILE, pa_wrow : pa_wrow + O_A_N_TILE] = pa_valid

        # Quantization workers own disjoint 16-row scale regions.
        with pl.spmd(quant_workers, name_hint="tp_o_a_quant", deps=[pa_tid]) as q_tid:
            qz_worker = pl.tile.get_block_idx()
            for qz_blk in pl.range(qz_worker, group_quant_blocks, pl.tile.get_block_num()):
                qz_scale_line = pl.full([1, O_A_QUANT_TASK_T_TILE], dtype=pl.FP32, value=0.0)
                for qz_offset in pl.range(0, O_A_QUANT_TASK_T_TILE, QUANT_T_TILE):
                    qz_t = qz_blk * O_A_QUANT_TASK_T_TILE + qz_offset
                    if qz_t < group_t:
                        qz_rows = pl.min(QUANT_T_TILE, group_t - qz_t)
                        qz_tile = group_a_fp32[qz_t:qz_t + QUANT_T_TILE, o_a_col:o_a_col + O_LORA]
                        qz_amax = pl.reshape(pl.row_max(pl.abs(qz_tile)), [1, QUANT_T_TILE])
                        qz_floor = pl.full([1, QUANT_T_TILE], dtype=pl.FP32, value=INT8_AMAX_EPS)
                        qz_amax = pl.maximum(qz_floor, qz_amax)
                        qz_max = pl.full([1, QUANT_T_TILE], dtype=pl.FP32, value=INT8_SCALE_MAX)
                        qz_sq = pl.div(qz_max, qz_amax)
                        qz_sdq = pl.recip(qz_sq)
                        for qz_scale_index in pl.range(QUANT_T_TILE):
                            if qz_scale_index < qz_rows:
                                qz_scale_value = pl.read(qz_sdq, [0, qz_scale_index])
                                pl.write(qz_scale_line, [0, qz_offset + qz_scale_index], qz_scale_value)
                        qz_sq_col = pl.reshape(qz_sq, [QUANT_T_TILE, 1])
                        qz_scaled = pl.row_expand_mul(qz_tile, qz_sq_col)
                        qz_i32 = pl.cast(qz_scaled, target_type=pl.INT32, mode="rint")
                        qz_f16 = pl.cast(qz_i32, target_type=pl.FP16, mode="round")
                        qz_i8 = pl.cast(qz_f16, target_type=pl.INT8, mode="trunc")
                        group_a_i8[qz_t : qz_t + QUANT_T_TILE, o_a_col : o_a_col + O_LORA] = pl.set_validshape(
                            qz_i8, qz_rows, O_LORA
                        )
                qz_line_start = qz_blk * O_A_QUANT_TASK_T_TILE
                group_scale[local_group : local_group + 1, qz_line_start : qz_line_start + O_A_QUANT_TASK_T_TILE] = qz_scale_line
            for qz_pad in pl.range(group_quant_tiles + qz_worker, group_pad_tiles, pl.tile.get_block_num()):
                qz_pt = qz_pad * QUANT_T_TILE
                qz_prows = pl.min(QUANT_T_TILE, o_b_group_t - qz_pt)
                qz_zero = pl.full([QUANT_T_TILE, O_LORA], dtype=pl.FP16, value=0.0)
                qz_zero_i8 = pl.cast(qz_zero, target_type=pl.INT8, mode="trunc")
                group_a_i8[qz_pt : qz_pt + QUANT_T_TILE, o_a_col : o_a_col + O_LORA] = pl.set_validshape(
                    qz_zero_i8, qz_prows, O_LORA
                )

        with pl.spmd(pb_workers, name_hint="tp_o_b", deps=[q_tid]):
            # Weight reads bypass L2.
            pl.set_cache_policy(wo_b, pl.CachePolicy.BYPASS)
            pb_worker = pl.tile.get_block_idx()
            for pb_unit in pl.range(pb_worker, pb_blocks, pl.tile.get_block_num()):
                pb_tb = pb_unit // (D // O_B_D_TILE)
                pb_db = pb_unit % (D // O_B_D_TILE)
                pb_t0 = pb_tb * O_B_T_TILE
                pb_d0 = pb_db * O_B_D_TILE
                for pb_n0 in pl.range(pb_d0, pb_d0 + O_B_D_TILE, O_B_N_TILE):
                    pb_x0 = group_a_i8[pb_t0 : pb_t0 + O_B_T_TILE, o_a_col : o_a_col + O_B_K_TILE]
                    pb_w0 = wo_b[local_group : local_group + 1, pb_n0 : pb_n0 + O_B_N_TILE, 0:O_B_K_TILE]
                    pb_acc = pl.matmul(pb_x0, pb_w0, b_trans=True, out_dtype=pl.INT32)
                    for pb_k0 in pl.pipeline(O_B_K_TILE, O_LORA, O_B_K_TILE, stage=2):
                        pb_bk = o_a_col + pb_k0
                        pb_xk = group_a_i8[pb_t0 : pb_t0 + O_B_T_TILE, pb_bk : pb_bk + O_B_K_TILE]
                        pb_wk = wo_b[local_group : local_group + 1, pb_n0 : pb_n0 + O_B_N_TILE, pb_k0 : pb_k0 + O_B_K_TILE]
                        pb_acc = pl.matmul_acc(pb_acc, pb_xk, pb_wk, b_trans=True)
                    pb_acc_2d = pl.reshape(pb_acc, [O_B_T_TILE, O_B_N_TILE])
                    pb_col = local_group * D + pb_n0
                    group_b_i32[pb_t0 : pb_t0 + O_B_T_TILE, pb_col : pb_col + O_B_N_TILE] = pb_acc_2d

    with pl.spmd(
        dq_workers,
        name_hint="tp_o_b_dequant",
        optimizations=[pl.cross_core_slot(slot_num=2)],
    ):
        dq_worker = pl.tile.get_block_idx()
        for dq_blk in pl.range(dq_worker, dq_blocks, pl.tile.get_block_num()):
            dq_rb = dq_blk // (D // ACT_N_TILE)
            dq_nb = dq_blk - dq_rb * (D // ACT_N_TILE)
            dq_row = dq_rb * ACT_T_TILE
            dq_n0 = dq_nb * ACT_N_TILE
            dq_rows = pl.min(ACT_T_TILE, group_t - dq_row)
            dq_acc = pl.full([ACT_T_TILE, ACT_N_TILE], dtype=pl.FP32, value=0.0)
            for dq_group in pl.pipeline(LOCAL_O_GROUPS, stage=2):
                dq_col = dq_group * D + dq_n0
                dq_i32 = pl.slice(
                    group_b_i32,
                    [ACT_T_TILE, ACT_N_TILE],
                    [dq_row, dq_col],
                    valid_shape=[dq_rows, ACT_N_TILE],
                )
                dq_fp32 = pl.cast(dq_i32, target_type=pl.FP32, mode="none")
                dq_srow = pl.slice(group_scale, [1, ACT_T_TILE], [dq_group, dq_row], valid_shape=[1, dq_rows])
                dq_scol = pl.reshape(dq_srow, [ACT_T_TILE, 1])
                dq_acc = pl.add(dq_acc, pl.row_expand_mul(dq_fp32, dq_scol))
            dq_wscale = pl.reshape(wo_b_scale[dq_n0 : dq_n0 + ACT_N_TILE], [1, ACT_N_TILE])
            dq_bf16 = pl.cast(pl.col_expand_mul(dq_acc, dq_wscale), target_type=pl.BF16, mode="rint")
            publish_all[dq_row : dq_row + ACT_T_TILE, dq_n0 : dq_n0 + ACT_N_TILE] = pl.set_validshape(
                dq_bf16, dq_rows, ACT_N_TILE
            )

    with pl.spmd(
        O_RS_PUBLISH_WORKERS,
        name_hint="tp_o_b_publish",
    ) as publish_tid:
        pub_worker = pl.tile.get_block_idx()
        # Flatten (owner, row block) into one work list: put_rows alone is under
        # the worker count, so an owner-outer loop leaves a third of the workers
        # idle while the rest each issue TP_SIZE puts.
        for pub_blk in pl.range(pub_worker, TP_SIZE * put_rows, O_RS_PUBLISH_WORKERS):
            pub_owner = pub_blk // put_rows
            pub_row_block = pub_blk - pub_owner * put_rows
            pub_owner_row = pub_row_block * O_RS_PUT_T_TILE
            pub_rows = pl.min(O_RS_PUT_T_TILE, local_t - pub_owner_row)
            pub_src_row = pub_owner * local_t + pub_owner_row
            pub_dst_row = tp_rank * LOCAL_T_PAD + pub_owner_row
            pld.tensor.put(
                dst=reduce_window,
                peer=group_base + pub_owner,
                src=publish_all,
                dst_offsets=[pub_dst_row, 0],
                src_offsets=[pub_src_row, 0],
                shape=[pub_rows, D],
                chunk_rows=O_RS_PUT_T_TILE,
                chunk_cols=D,
            )

        for notify_owner in pl.range(TP_SIZE):
            if notify_owner != tp_rank:
                pld.system.notify(
                    target=reduce_signal,
                    peer=group_base + notify_owner,
                    offsets=[tp_rank, 0],
                    value=1,
                    op=pld.NotifyOp.AtomicAdd,
                )

    with pl.at(level=pl.Level.CORE_GROUP, name_hint="tp_o_rs_wait", deps=[publish_tid]) as wait_tid:
        expected = pl.cast(O_RS_PUBLISH_WORKERS, pl.INT32)
        for source_tp in pl.range(TP_SIZE):
            if source_tp != tp_rank:
                pld.system.wait(signal=reduce_signal, offsets=[source_tp, 0], expected=expected, cmp=pld.WaitCmp.Ge)

    # Specialize the explicit SPMD callee on a scratch output.
    if False:
        reduce_output_rows = pl.tensor.dim(local_out, 0)
        reduce_specialize = pl.create_tensor([reduce_output_rows, D], dtype=pl.BF16)
        tp_o_rs_reduce(reduce_window, reduce_specialize, local_t)
    local_out, reduce_tid = pl.spmd_submit(
        self.tp_o_rs_reduce,  # noqa: F821 - materialized by @pl.jit
        pl.no_dep(reduce_window),
        local_out,
        local_t,
        core_num=O_RS_REDUCE_WORKERS, deps=[wait_tid],
    )

    if TP_SIZE > 1:
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="tp_o_rs_complete", deps=[reduce_tid], no_dep_args=[reduce_signal]):
            completion_anchor = pl.read(local_out, [0, 0])
            for peer_tp in pl.range(TP_SIZE):
                if peer_tp != tp_rank:
                    pld.system.notify(
                        target=reduce_signal,
                        peer=group_base + peer_tp,
                        offsets=[tp_rank, 0],
                        value=1,
                        op=pld.NotifyOp.AtomicAdd,
                    )

            completion_expected = pl.cast(O_RS_PUBLISH_WORKERS + 1, pl.INT32)
            for source_tp in pl.range(TP_SIZE):
                if source_tp != tp_rank:
                    pld.system.wait(
                        signal=reduce_signal,
                        offsets=[source_tp, 0],
                        expected=completion_expected,
                        cmp=pld.WaitCmp.Ge,
                    )

            reset_value = pl.cast(-(O_RS_PUBLISH_WORKERS + 1), pl.INT32)
            self_rank = group_base + tp_rank
            for source_tp in pl.range(TP_SIZE):
                if source_tp != tp_rank:
                    pld.system.notify(
                        target=reduce_signal,
                        peer=self_rank,
                        offsets=[source_tp, 0],
                        value=reset_value,
                        op=pld.NotifyOp.AtomicAdd,
                    )
            pl.write(local_out, [0, 0], completion_anchor)
    return local_out, reduce_signal


@pl.jit
def l2_o_proj_reduce_scatter(
    attention: pl.Tensor[[LOCAL_O_GROUPS, GROUP_T_PAD, O_GROUP_IN], pl.BF16],
    wo_a: pl.Tensor[[LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16, pl.NZ],
    wo_b: pl.Tensor[[LOCAL_O_GROUPS, D, O_LORA], pl.INT8, pl.NZ],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    reduce_window: pld.DistributedTensor[[O_WINDOW_ROWS, D], pl.BF16],
    reduce_signal: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    local_out: pl.InOut[pl.Tensor[[LOCAL_T_PAD, D], pl.BF16]],
    local_t: pl.Scalar[pl.INT32],
    tp_rank: pl.Scalar[pl.INT32],
) -> None:
    """Project one rank's O groups and reduce the token rows to their owners."""
    local_out, reduce_signal = o_proj_reduce_scatter(
        attention, wo_a, wo_b, wo_b_scale,
        local_t, local_out, reduce_window, reduce_signal, 0, tp_rank,
    )


@pl.jit.host
def l3_o_proj_reduce_scatter(
    attention: pl.Tensor[[TP_SIZE, LOCAL_O_GROUPS, GROUP_T_PAD, O_GROUP_IN], pl.BF16],
    wo_a: pl.Tensor[[TP_SIZE, LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b: pl.Tensor[[TP_SIZE, LOCAL_O_GROUPS, D, O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[TP_SIZE, D], pl.FP32],
    local_out: pl.InOut[pl.Tensor[[TP_SIZE, LOCAL_T_PAD, D], pl.BF16]],
    local_t: pl.Scalar[pl.INT32],
):
    """Launch output projection and ReduceScatter on one TP group."""
    reduce_buf = pld.alloc_window_buffer([O_WINDOW_ROWS, D], dtype=pl.BF16)
    signal_buf = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    for rank in pl.range(pld.world_size()):
        reduce_window = pld.window(reduce_buf, [O_WINDOW_ROWS, D], dtype=pl.BF16)
        reduce_signal = pld.window(signal_buf, [TP_SIZE, 1], dtype=pl.INT32)
        l2_o_proj_reduce_scatter(
            attention[rank], wo_a[rank], wo_b[rank], wo_b_scale[rank],
            reduce_window, reduce_signal,
            local_out[rank],
            local_t, rank, device=rank,
        )


def golden_decode_o_proj_tp1(o_packed_heads, wo_a, wo_b, wo_b_scale, tokens):
    """Project packed attention rows over the supplied O groups."""
    import torch

    from utils import unpack_nz

    wo_a = unpack_nz(wo_a)
    wo_b_groups = unpack_nz(wo_b)
    groups = wo_a.shape[0]
    attention = o_packed_heads.reshape(groups, -1, O_GROUP_IN)[:, :tokens].float()
    o_a = torch.einsum("gti,gri->gtr", attention, wo_a.float())
    row_amax = o_a.abs().amax(dim=-1, keepdim=True).clamp_min(INT8_AMAX_EPS)
    scale_q = INT8_SCALE_MAX / row_amax
    o_a_i8 = torch.round(o_a * scale_q).to(torch.int32).to(torch.float16).to(torch.int8)
    scale_dq = 1.0 / scale_q
    attn_out = torch.zeros(tokens, D, dtype=torch.float32)
    for group in range(groups):
        group_i32 = o_a_i8[group].to(torch.int32)
        weight_i32 = wo_b_groups[group].to(torch.int32)
        group_partial = group_i32 @ weight_i32.T
        attn_out = attn_out + group_partial.float() * scale_dq[group]
    attn_out = attn_out * wo_b_scale.float().unsqueeze(0)
    return attn_out.to(torch.bfloat16)


def build_o_proj_reduce_scatter_specs(local_t):
    """Build nonzero weights and distinct compact owner rows."""
    import torch

    from golden import ScalarSpec, TensorSpec
    from utils import pack_nz

    attention_shape = [TP_SIZE, LOCAL_O_GROUPS, GROUP_T_PAD, O_GROUP_IN]
    wo_a_shape = [TP_SIZE, LOCAL_O_GROUPS, O_LORA, O_GROUP_IN]
    wo_b_shape = [TP_SIZE, LOCAL_O_GROUPS, D, O_LORA]
    generator = torch.Generator().manual_seed(20261117)

    def init_attention():
        attention = (torch.randn(attention_shape, generator=generator) * 0.1).to(torch.bfloat16)
        attention[:, :, local_t * TP_SIZE:] = -2000.0
        return attention

    def init_wo_a():
        weight = torch.randn(wo_a_shape, generator=generator) / O_GROUP_IN**0.5
        return pack_nz(weight.to(torch.bfloat16))

    def init_wo_b():
        weight = torch.randint(-16, 17, wo_b_shape, dtype=torch.int8, generator=generator)
        return pack_nz(weight)

    return [
        TensorSpec("attention", attention_shape, torch.bfloat16, init_value=init_attention),
        TensorSpec("wo_a", wo_a_shape, torch.bfloat16, init_value=init_wo_a),
        TensorSpec("wo_b", wo_b_shape, torch.int8, init_value=init_wo_b),
        TensorSpec("wo_b_scale", [TP_SIZE, D], torch.float32, init_value=0.015625),
        TensorSpec("local_out", [TP_SIZE, LOCAL_T_PAD, D], torch.bfloat16),
        ScalarSpec("local_t", torch.int32, local_t, compile_runtime=True),
    ]


def golden_o_proj_reduce_scatter(tensors):
    """Sum the BF16 rank partials in FP32 and scatter the compact token rows."""
    import torch

    local_t = int(tensors["local_t"])
    group_t = TP_SIZE * local_t
    partials = [
        golden_decode_o_proj_tp1(
            tensors["attention"][rank], tensors["wo_a"][rank], tensors["wo_b"][rank],
            tensors["wo_b_scale"][rank], group_t,
        )
        for rank in range(TP_SIZE)
    ]
    reduced = partials[0].float()
    for partial in partials[1:]:
        reduced.add_(partial)
    tensors["local_out"][:, :local_t] = reduced.to(torch.bfloat16).reshape(TP_SIZE, local_t, D)


if __name__ == "__main__":
    import argparse

    from golden import ratio_reldiff, run
    from pypto.ir import DistributedConfig

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a2a3", "a5"], default="a2a3")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("--tp", type=int, default=TP_SIZE, choices=list(_TP_CHOICES), help="tensor-parallel world size")
    parser.add_argument("-d", "--device", type=str, default=",".join(str(i) for i in range(TP_SIZE)))
    parser.add_argument("--case", choices=["group-a2a", "reduce-scatter"], help="run only the selected validation case")
    parser.add_argument(
        "--local-t", type=int, default=None,
        help="local token count",
    )
    parser.add_argument("--compile-only", action="store_true", default=False)
    parser.add_argument(
        "--runtime-dir", type=str, default=None,
        help="prebuilt runtime directory",
    )
    parser.add_argument("--dump-passes", action="store_true", default=False)
    args = parser.parse_args()

    if args.tp != TP_SIZE:
        parser.error(f"--tp must remain {TP_SIZE} after import-time specialization")

    device_ids = [int(device) for device in args.device.split(",")]
    if len(device_ids) != TP_SIZE:
        parser.error(f"need exactly {TP_SIZE} devices, got {device_ids}")

    if args.local_t is not None and not 1 <= args.local_t <= LOCAL_T:
        parser.error(f"--local-t must be in [1, {LOCAL_T}], got {args.local_t}")

    cases = [args.case or "group-a2a"]
    if args.case is None and args.local_t is None and args.runtime_dir is None:
        cases.append("reduce-scatter")

    config = dict(
        dump_passes=args.dump_passes,
        distributed_config=DistributedConfig(device_ids=device_ids, num_sub_workers=0),
        backend_type=args.backend_type,
        execution_mode=args.execution_mode,
    )
    for case in cases:
        default_local_t = FIXTURE_RS_LOCAL_T if case == "reduce-scatter" else FIXTURE_LOCAL_T
        local_t = default_local_t if args.local_t is None else args.local_t
        if case == "reduce-scatter":
            fn = l3_o_proj_reduce_scatter
            specs = build_o_proj_reduce_scatter_specs(local_t)
            golden_fn = golden_o_proj_reduce_scatter
            compare_fn = {
                "local_out": ratio_reldiff(4e-3, 0.008, 1.0, valid_rows=local_t, valid_axis=1, zero_tail=True),
            }
        else:
            fn = l3_o_group_a2a
            specs = build_o_group_a2a_specs(local_t)
            golden_fn = golden_o_group_a2a
            compare_fn = None

        print(f"[RUN] {case} (TP{TP_SIZE}, local_t={local_t})")
        result = run(
            fn=fn,
            specs=specs,
            golden_fn=golden_fn,
            compile_only=args.compile_only,
            runtime_dir=args.runtime_dir,
            config=config,
            rtol=0.0,
            atol=0.0,
            compare_fn=compare_fn,
        )
        if not result.passed:
            if result.error:
                print(result.error)
            raise SystemExit(1)
