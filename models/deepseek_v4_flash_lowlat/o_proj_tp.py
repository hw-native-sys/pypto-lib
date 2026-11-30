# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Grouped output projection and tensor-parallel reduction."""

from math import gcd
import sys as _sys

import pypto.language as pl
import pypto.language.distributed as pld


if __package__:
    from .config import FLASH as M, INT8_SCALE_MAX, INT8_AMAX_EPS, _parse_int_argv
    from .decode_shapes import DECODE_BATCH, DECODE_SEQ, TP
    from .fused_tp_epilogue import fused_exchange_hc
    from .hc_post import hc_post as _clean_hc_post
else:
    from config import FLASH as M, INT8_SCALE_MAX, INT8_AMAX_EPS, _parse_int_argv
    from decode_shapes import DECODE_BATCH, DECODE_SEQ, TP
    from fused_tp_epilogue import fused_exchange_hc
    from hc_post import hc_post as _clean_hc_post


# model config
B = DECODE_BATCH
S = DECODE_SEQ
T = B * S
D = M.hidden_size
H = M.num_attention_heads
HEAD_DIM = M.head_dim
O_LORA = M.o_lora_rank
O_GROUPS = M.o_groups
HEADS_PER_GROUP = H // O_GROUPS
O_GROUP_IN = HEADS_PER_GROUP * HEAD_DIM

# tiling -- identical in all three decoders before this module existed
A_K_TILE = 256           # proj_a cube K frag
O_PROJ_GROUPED_PROJ_A_MM_N_TILE = 128   # proj_a cube N frag
MM_T_TILE = 16
T_PAD = ((T + MM_T_TILE - 1) // MM_T_TILE) * MM_T_TILE
B_K_TILE = 256           # proj_b_mm cube K frag
PROJ_B_MM_N_TILE = 256   # proj_b_mm cube N frag; writes grouped INT32 partials
PROJ_B_ACT_N_TILE = 512  # proj_b_act vector N frag; keeps the O_GROUPS-way accumulate inside UB
O_PROJ_GROUPED_PROJ_B_D_TILE = 512      # proj_b_mm D chunk per task; its N frags loop inside the task
# The grouped path processes whole tiles for every supported token count.
QUANT_TOKEN_TILE = gcd(T, 8)



@pl.jit.inline
def o_proj_grouped(
    o_packed: pl.Tensor[[O_GROUPS * T, O_GROUP_IN], pl.BF16],
    merge_tid: pl.Scalar[pl.TASK_ID],
    wo_a: pl.Tensor[[O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b: pl.Tensor[[D, O_GROUPS * O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    attn_out: pl.Tensor[[T, D], pl.BF16],
):
    """Replicated grouped output projection: every card runs all O_GROUPS chains."""
    # Grouped output projection pipelined per group as proj_a[g] -> quant[g] ->
    # proj_b[g]; the per-group amax keeps the quant reduction inside one O_LORA
    # group. manual_scope suppresses auto-dep, so every edge is explicit.
    # proj_b_act combines the group partials and is the sole attn_out writer.
    o_r_pad = pl.create_tensor([T_PAD, O_GROUPS * O_LORA], dtype=pl.FP32)
    o_r_i8_pad = pl.create_tensor([T_PAD, O_GROUPS * O_LORA], dtype=pl.INT8)
    act_scale_dq = pl.create_tensor([O_GROUPS, T], dtype=pl.FP32)
    # Per-group INT32 partials: proj_b_mm writes group g's contribution to output
    # channel n at partials[:, g*D + n]. No atomic-add -> no zero-seed.
    partials = pl.create_tensor([T_PAD, O_GROUPS * D], dtype=pl.INT32)
    proj_b_tids = pl.array.create(O_GROUPS, pl.TASK_ID)

    with pl.manual_scope():
        for g in pl.parallel(O_GROUPS):
            row_base_o = g * T
            out_col_g = g * O_LORA

            with pl.spmd(O_LORA // O_PROJ_GROUPED_PROJ_A_MM_N_TILE, name_hint="proj_a_mm", deps=[merge_tid],
                         allow_early_resolve=True) as pa_tid:
                nf = pl.tile.get_block_idx()
                n0 = nf * O_PROJ_GROUPED_PROJ_A_MM_N_TILE
                xa0_chunk = pl.slice(o_packed, [MM_T_TILE, A_K_TILE], [row_base_o, 0], valid_shape=[T, A_K_TILE])
                wa0_chunk = wo_a[g : g + 1, n0 : n0 + O_PROJ_GROUPED_PROJ_A_MM_N_TILE, 0:A_K_TILE]
                acc_a = pl.matmul(xa0_chunk, wa0_chunk, b_trans=True, out_dtype=pl.FP32)
                for kb in pl.pipeline(1, O_GROUP_IN // A_K_TILE, stage=2):
                    k0 = kb * A_K_TILE
                    xa_k_chunk = pl.slice(o_packed, [MM_T_TILE, A_K_TILE], [row_base_o, k0], valid_shape=[T, A_K_TILE])
                    wa_k_chunk = wo_a[g : g + 1, n0 : n0 + O_PROJ_GROUPED_PROJ_A_MM_N_TILE, k0 : k0 + A_K_TILE]
                    acc_a = pl.matmul_acc(acc_a, xa_k_chunk, wa_k_chunk, b_trans=True)
                # acc_a is 3D (wo_a keeps its group axis), which subscript-write cannot express.
                o_r_pad = pl.assemble(o_r_pad, acc_a, [0, out_col_g + n0])

            col_g = g * O_LORA
            with pl.at(level=pl.Level.CORE_GROUP, name_hint="quant", deps=[pa_tid], allow_early_resolve=True) as q_tid:
                for qt in pl.pipeline(0, T, QUANT_TOKEN_TILE, stage=2):
                    oc_amax = o_r_pad[qt : qt + QUANT_TOKEN_TILE, col_g : col_g + O_LORA]
                    g_abs = pl.abs(oc_amax)
                    g_row_max = pl.row_max(g_abs)
                    g_row_max = pl.reshape(g_row_max, [1, QUANT_TOKEN_TILE])
                    g_amax_floor = pl.full([1, QUANT_TOKEN_TILE], dtype=pl.FP32, value=INT8_AMAX_EPS)
                    g_amax = pl.maximum(g_amax_floor, g_row_max)
                    g_scale_num = pl.full([1, QUANT_TOKEN_TILE], dtype=pl.FP32, value=INT8_SCALE_MAX)
                    g_sq_row = pl.div(g_scale_num, g_amax)
                    act_scale_dq[g : g + 1, qt : qt + QUANT_TOKEN_TILE] = pl.recip(g_sq_row)
                    g_sq_col = pl.reshape(g_sq_row, [QUANT_TOKEN_TILE, 1])
                    oc_q = o_r_pad[qt : qt + QUANT_TOKEN_TILE, col_g : col_g + O_LORA]
                    oq_scaled = pl.row_expand_mul(oc_q, g_sq_col)
                    oq_i32 = pl.cast(oq_scaled, target_type=pl.INT32, mode="rint")
                    oq_half = pl.cast(oq_i32, target_type=pl.FP16, mode="round")
                    oq_i8 = pl.cast(oq_half, target_type=pl.INT8, mode="trunc")
                    o_r_i8_pad[qt : qt + QUANT_TOKEN_TILE, col_g : col_g + O_LORA] = oq_i8
                    if T_PAD > T:
                        zero_half = pl.full([T_PAD - T, O_LORA], dtype=pl.FP16, value=0.0)
                        zero_i8 = pl.cast(zero_half, target_type=pl.INT8, mode="trunc")
                        o_r_i8_pad[T:T_PAD, col_g : col_g + O_LORA] = zero_i8

            with pl.spmd(D // O_PROJ_GROUPED_PROJ_B_D_TILE, name_hint="proj_b_mm", deps=[q_tid], allow_early_resolve=True) as pb_tid:
                dc = pl.tile.get_block_idx()
                d0 = dc * O_PROJ_GROUPED_PROJ_B_D_TILE
                for nf in pl.range(O_PROJ_GROUPED_PROJ_B_D_TILE // PROJ_B_MM_N_TILE):
                    n0 = d0 + nf * PROJ_B_MM_N_TILE
                    acc_b = pl.create_tensor([MM_T_TILE, PROJ_B_MM_N_TILE], dtype=pl.INT32)
                    for kb in pl.pipeline(0, O_LORA // B_K_TILE, stage=2):
                        k0 = col_g + kb * B_K_TILE
                        if kb == 0:
                            b_act = o_r_i8_pad[:, col_g : col_g + B_K_TILE]
                            b_weight = wo_b[n0 : n0 + PROJ_B_MM_N_TILE, col_g : col_g + B_K_TILE]
                            acc_b = pl.matmul(b_act, b_weight, b_trans=True, out_dtype=pl.INT32)
                        else:
                            b_act = o_r_i8_pad[:, k0 : k0 + B_K_TILE]
                            b_weight = wo_b[n0 : n0 + PROJ_B_MM_N_TILE, k0 : k0 + B_K_TILE]
                            acc_b = pl.matmul_acc(acc_b, b_act, b_weight, b_trans=True)
                    partials[0:MM_T_TILE, g * D + n0 : g * D + n0 + PROJ_B_MM_N_TILE] = acc_b
            proj_b_tids[g] = pb_tid

    # proj_b_act sums the O_GROUPS INT32 partials -- each dequantized by its group's
    # per-row act scale -- then applies the per-channel weight scale -> BF16. Explicit
    # deps on all proj_b_mm tasks bridge manual_scope -> the return's auto-dep.
    with pl.spmd(D // PROJ_B_ACT_N_TILE, name_hint="proj_b_act",
                 deps=[proj_b_tids[i] for i in range(O_GROUPS)], allow_early_resolve=True) as _act_tid:
        nreg = pl.tile.get_block_idx()
        ob_n0 = nreg * PROJ_B_ACT_N_TILE
        wb_scale = wo_b_scale[ob_n0 : ob_n0 + PROJ_B_ACT_N_TILE]
        wb_scale_chunk = pl.reshape(wb_scale, [1, PROJ_B_ACT_N_TILE])
        for b_tb in pl.range(0, T, QUANT_TOKEN_TILE):
            acc = pl.full([QUANT_TOKEN_TILE, PROJ_B_ACT_N_TILE], dtype=pl.FP32, value=0.0)
            for act_g in pl.pipeline(O_GROUPS, stage=2):
                p_col0 = act_g * D + ob_n0
                p_g = partials[b_tb : b_tb + QUANT_TOKEN_TILE, p_col0 : p_col0 + PROJ_B_ACT_N_TILE]
                g_scale_row = act_scale_dq[act_g : act_g + 1, b_tb : b_tb + QUANT_TOKEN_TILE]
                g_scale = pl.reshape(g_scale_row, [QUANT_TOKEN_TILE, 1])
                p_g_f32 = pl.cast(p_g, target_type=pl.FP32, mode="none")
                p_g_scaled = pl.row_expand_mul(p_g_f32, g_scale)
                acc = pl.add(acc, p_g_scaled)
            out_t = pl.col_expand_mul(acc, wb_scale_chunk)
            out_bf16 = pl.cast(out_t, target_type=pl.BF16, mode="rint")
            attn_out[b_tb : b_tb + QUANT_TOKEN_TILE, ob_n0 : ob_n0 + PROJ_B_ACT_N_TILE] = out_bf16

    return attn_out


# ci: devices=2



# model config

# Physical ranks own consecutive output-projection groups.
N_RANKS = TP
GROUPS_PER_RANK = O_GROUPS // N_RANKS

# tiling -- carried over from decode_sparse_attn_hca.py so the shard is the only
# variable between the two entries.


# Every block recomputes the full-width amax, so a chunk buys only the quantize
# fan-out and pays a full amax for it. Measured on a2a3 with the PINNED ptoas
# v0.57, fastest-rank median: 69.0 / 69.3 / 69.9 us at 1 / 2 / 4 chunks -- the
# fan-out no longer pays. The two-task form it replaced, whose chunks shared one
# amax through GM, read 71.1 / 70.7 / 72.5 there. Re-sweep on any ptoas bump.
# In the measured TP8 setup a rank owns one group, so quant is on the serial chain instead of
# running beside seven siblings. Its O_LORA columns are the axis it fans out over.
QUANT_CHUNKS = _parse_int_argv("--quant-chunks", 1)
# The publish put moves [T, D] FP32 = 128 KB. With chunk_cols == D it goes as a
# single unbuffered chunk; a smaller chunk plus pipeline=True double-buffers the
# VEC staging tile so one chunk is on the wire while the next loads.
PUT_CHUNK_COLS = _parse_int_argv("--put-chunk-cols", D)
PUT_PIPELINE = any(t == "--put-pipeline" for t in _sys.argv)
QUANT_COL_TILE = O_LORA // QUANT_CHUNKS
assert O_LORA % QUANT_CHUNKS == 0, "--quant-chunks must divide O_LORA"
# Both projections are M-starved at T=8 -- 16 rows against a 4096-deep K -- so they
# are bound by how many cores stream weights, not by cube throughput, and the block
# count is the lever. Measured on a2a3, fastest-rank median, at (proj_a blocks,
# proj_b blocks): 69.4 us at (8, 8), 67.3 at (8, 16), 67.1 at (16, 8), 65.0 at
# (16, 16), 68.2 at (32, 16). The two fan-outs are independent and additive, and
# both turn at 24 -- the AIC count -- because a 32-block grid runs two waves.
O_PROJ_TP_PROJ_A_MM_N_TILE = 64  # proj_a cube N frag; O_LORA // this = 16 blocks
O_PROJ_TP_PROJ_B_D_TILE = 256  # proj_b_mm D chunk per task; D // this = 16 blocks
# proj_b_mm cube N frag; writes INT32 partials. Equal to the D chunk, so each block
# runs one frag: spending the width on blocks beats splitting the frag (16 blocks x
# 2 frags of 128 reads 68.1 us).

# Diagnostic: emit a leading barrier so host dispatch skew is paid BEFORE the
# measured chain instead of inside the reduce barrier. Parsed off argv because
# the kernel graph is frozen at import.
PRE_SYNC = any(t == "--pre-sync" for t in _sys.argv)
# Diagnostic: stream a buffer larger than L2 before the chain, so the projection
# reads its weights cold. Without it this microbenchmark keeps all 100.7 MB of
# wo_a + wo_b resident in the 192 MB L2 across rounds, which is the opposite of
# a full forward, where the MoE between layers evicts everything attention read.
EVICT_L2 = any(t == "--evict-l2" for t in _sys.argv)
EVICT_MB = 256
EVICT_BYTES = EVICT_MB * 1024 * 1024
EVICT_BLOCKS = 24
EVICT_CHUNK = 32768
EVICT_PER_BLOCK = (EVICT_BYTES // EVICT_BLOCKS // 512 * 512) if EVICT_L2 else EVICT_CHUNK
EVICT_TRIPS = (EVICT_PER_BLOCK // EVICT_CHUNK) if EVICT_L2 else 0
# Zero trip count disables the leading barrier without changing the graph.
PRE_SYNC_PEERS = N_RANKS if PRE_SYNC else 0

# All-reduce window: one [T_PAD, D] slot per logical group and lane.
# Two lanes alternate by epoch so a rank can publish call e while a peer still
# reads call e-1, which keeps one barrier per call enough: reaching call e means
# every peer published e-1, hence finished reading e-2. A layer stack calls this
# projection once per CSA layer off one window, so the lanes are what make the
# reuse safe.
REDUCE_LANE_ROWS = O_GROUPS * T_PAD
REDUCE_WINDOW_ROWS = 2 * REDUCE_LANE_ROWS
# D chunk per reduce block, i.e. D // this = 8 blocks. This grid loads all eight
# group slots per block, which keeps it element-bound enough that 8 blocks still pay:
# 1024 reads 65.4 us and 2048 reads 68.7 against 64.9 here.
# Both element-light grids below are per-block fixed-cost bound, not element bound,
# so they want FEWER, wider blocks than a loaded grid does: measured 70.0 / 67.5 /
# 65.3 / 64.8 / 64.7 / 65.3 us at 32 / 16 / 8 / 4 / 2 / 1 dequant blocks, and
# 64.4 / 63.7 / 64.1 at 8 / 4 / 2 reduce blocks.
DEQUANT_N_TILE = 1024  # D // this = 4 dequant blocks
REDUCE_D_TILE = 1024  # D // this = 4 reduce blocks
FIRST_EPOCH = 1
QUANT_ROW_TILE = max(8, T)

assert O_GROUPS % N_RANKS == 0, "TP must divide the output-projection group count"





@pl.jit.inline
def _evict_l2(
    l2_evict: pl.Tensor[[EVICT_BLOCKS, EVICT_PER_BLOCK], pl.INT8],
    l2_evict_sink: pl.Tensor[[EVICT_BLOCKS, EVICT_CHUNK], pl.INT8],
) -> pl.Scalar[pl.TASK_ID]:
    """Stream a buffer larger than L2 so the projection below reads weights cold.

    Trip count is 0 unless --evict-l2, so both variants carry the same graph.
    """
    with pl.spmd(EVICT_BLOCKS, name_hint="l2_evict") as evict_tid:
        eb = pl.tile.get_block_idx()
        for chunk in pl.range(EVICT_TRIPS):
            c0 = chunk * EVICT_CHUNK
            l2_evict_sink[eb : eb + 1, 0:EVICT_CHUNK] = l2_evict[eb : eb + 1, c0 : c0 + EVICT_CHUNK]
    return evict_tid


@pl.jit.inline
def _quant(
    o_r_pad: pl.Tensor[[T_PAD, O_LORA], pl.FP32],
    o_r_i8_pad: pl.Tensor[[T_PAD, O_LORA], pl.INT8],
    act_scale_col: pl.Tensor[[T, 1], pl.FP32],
    pa_tid: pl.Scalar[pl.TASK_ID],
) -> pl.Scalar[pl.TASK_ID]:
    """Row amax over the full O_LORA width, then an INT8 quantize of one chunk.

    Blocks of one spmd cannot read each other's partials, so a chunked amax would
    need a second task to combine them. Re-reading every chunk instead keeps the
    quantize a single task: `max` is associative, so each block lands on the same
    amax, and the extra reads cost less than the task edge and its GM round trip.
    """
    with pl.spmd(QUANT_CHUNKS, name_hint="quant", deps=[pa_tid], allow_early_resolve=True) as q_tid:
        qb = pl.tile.get_block_idx()
        q0 = qb * QUANT_COL_TILE
        g_amax = pl.full([1, QUANT_ROW_TILE], dtype=pl.FP32, value=INT8_AMAX_EPS)
        for pc in pl.unroll(QUANT_CHUNKS):
            p0 = pc * QUANT_COL_TILE
            p_abs = pl.abs(o_r_pad[0:QUANT_ROW_TILE, p0 : p0 + QUANT_COL_TILE])
            g_amax = pl.maximum(g_amax, pl.reshape(pl.row_max(p_abs), [1, QUANT_ROW_TILE]))
        g_scale_num = pl.full([1, QUANT_ROW_TILE], dtype=pl.FP32, value=INT8_SCALE_MAX)
        qd_otp_numerator = g_scale_num
        qd_otp_work = pl.mul(g_amax, 5.421010862427522e-20)
        qd_otp_estimate = pl.div(qd_otp_numerator, qd_otp_work)
        qd_otp_left_split = pl.mul(qd_otp_estimate, 4097.0)
        qd_otp_left_delta = pl.sub(qd_otp_left_split, qd_otp_estimate)
        qd_otp_left_hi = pl.sub(qd_otp_left_split, qd_otp_left_delta)
        qd_otp_left_lo = pl.sub(qd_otp_estimate, qd_otp_left_hi)
        qd_otp_right_split = pl.mul(qd_otp_work, 4097.0)
        qd_otp_right_delta = pl.sub(qd_otp_right_split, qd_otp_work)
        qd_otp_right_hi = pl.sub(qd_otp_right_split, qd_otp_right_delta)
        qd_otp_right_lo = pl.sub(qd_otp_work, qd_otp_right_hi)
        qd_otp_product = pl.mul(qd_otp_estimate, qd_otp_work)
        qd_otp_hi_product = pl.mul(qd_otp_left_hi, qd_otp_right_hi)
        qd_otp_error = pl.sub(qd_otp_hi_product, qd_otp_product)
        qd_otp_hi_lo = pl.mul(qd_otp_left_hi, qd_otp_right_lo)
        qd_otp_error = pl.add(qd_otp_error, qd_otp_hi_lo)
        qd_otp_lo_hi = pl.mul(qd_otp_left_lo, qd_otp_right_hi)
        qd_otp_error = pl.add(qd_otp_error, qd_otp_lo_hi)
        qd_otp_lo_product = pl.mul(qd_otp_left_lo, qd_otp_right_lo)
        qd_otp_error = pl.add(qd_otp_error, qd_otp_lo_product)
        qd_otp_residual_hi = pl.sub(qd_otp_numerator, qd_otp_product)
        qd_otp_residual = pl.sub(qd_otp_residual_hi, qd_otp_error)
        qd_otp_correction = pl.div(qd_otp_residual, qd_otp_work)
        qd_otp_corrected_work = pl.add(qd_otp_estimate, qd_otp_correction)
        g_sq_row = pl.mul(qd_otp_corrected_work, 5.421010862427522e-20)
        # Every block folds to the same scale; one block records it.
        if qb == 0:
            sc_row = g_sq_row
            ones_row = pl.full([1, 8], dtype=pl.FP32, value=1.0)
            ef_work = pl.mul(g_sq_row, 65536.0)
            ef_estimate = pl.div(ones_row, ef_work)
            ef_left_split = pl.mul(ef_estimate, 4097.0)
            ef_left_delta = pl.sub(ef_left_split, ef_estimate)
            ef_left_hi = pl.sub(ef_left_split, ef_left_delta)
            ef_left_lo = pl.sub(ef_estimate, ef_left_hi)
            ef_right_split = pl.mul(ef_work, 4097.0)
            ef_right_delta = pl.sub(ef_right_split, ef_work)
            ef_right_hi = pl.sub(ef_right_split, ef_right_delta)
            ef_right_lo = pl.sub(ef_work, ef_right_hi)
            ef_product = pl.mul(ef_estimate, ef_work)
            ef_hi_product = pl.mul(ef_left_hi, ef_right_hi)
            ef_error = pl.sub(ef_hi_product, ef_product)
            ef_hi_lo = pl.mul(ef_left_hi, ef_right_lo)
            ef_error = pl.add(ef_error, ef_hi_lo)
            ef_lo_hi = pl.mul(ef_left_lo, ef_right_hi)
            ef_error = pl.add(ef_error, ef_lo_hi)
            ef_lo_product = pl.mul(ef_left_lo, ef_right_lo)
            ef_error = pl.add(ef_error, ef_lo_product)
            ef_residual_hi = pl.sub(ones_row, ef_product)
            ef_residual = pl.sub(ef_residual_hi, ef_error)
            ef_correction = pl.div(ef_residual, ef_work)
            ef_corrected_work = pl.add(ef_estimate, ef_correction)
            sc_row = pl.mul(ef_corrected_work, 65536.0)
            scale_carrier = pl.reshape(sc_row, [QUANT_ROW_TILE, 1])
            act_scale_col[0:T, 0:1] = pl.set_validshape(scale_carrier, T, 1)
        g_sq_col = pl.reshape(g_sq_row, [QUANT_ROW_TILE, 1])
        oc_q = o_r_pad[0:QUANT_ROW_TILE, q0 : q0 + QUANT_COL_TILE]
        oq_scaled = pl.row_expand_mul(oc_q, g_sq_col)
        oq_i32 = pl.cast(oq_scaled, target_type=pl.INT32, mode="rint")
        oq_half = pl.cast(oq_i32, target_type=pl.FP16, mode="round")
        oq_i8 = pl.cast(oq_half, target_type=pl.INT8, mode="trunc", saturation_mode="on")
        o_r_i8_pad[0:T, q0 : q0 + QUANT_COL_TILE] = pl.set_validshape(oq_i8, T, QUANT_COL_TILE)
    return q_tid


@pl.jit.inline
def _proj_chain(
    o_packed: pl.Tensor[[O_GROUPS * T, O_GROUP_IN], pl.BF16],
    wo_a_g: pl.Tensor[[1, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b_g: pl.Tensor[[D, O_LORA], pl.INT8],
    o_r_pad: pl.Tensor[[T_PAD, O_LORA], pl.FP32],
    o_r_i8_pad: pl.Tensor[[T_PAD, O_LORA], pl.INT8],
    act_scale_col: pl.Tensor[[T, 1], pl.FP32],
    partial: pl.Tensor[[T_PAD, D], pl.INT32],
    row_base_o: pl.Scalar[pl.INDEX],
    upstream: pl.Scalar[pl.TASK_ID],
    pad_tid: pl.Scalar[pl.TASK_ID],
) -> pl.Scalar[pl.TASK_ID]:
    """One group's proj_a -> quant -> proj_b chain; returns proj_b's TaskId."""
    with pl.spmd(
        O_LORA // O_PROJ_TP_PROJ_A_MM_N_TILE, name_hint="proj_a_mm", deps=[upstream], allow_early_resolve=True
    ) as pa_tid:
        nf = pl.tile.get_block_idx()
        n0 = nf * O_PROJ_TP_PROJ_A_MM_N_TILE
        acc_a = pl.create_tensor([1, MM_T_TILE, O_PROJ_TP_PROJ_A_MM_N_TILE], dtype=pl.FP32)
        for kb in pl.pipeline(0, O_GROUP_IN // A_K_TILE, stage=2):
            k0 = kb * A_K_TILE
            xa_k_chunk = pl.slice(
                o_packed, [MM_T_TILE, A_K_TILE], [row_base_o, k0], valid_shape=[T, A_K_TILE]
            )
            wa_k_chunk = wo_a_g[0:1, n0 : n0 + O_PROJ_TP_PROJ_A_MM_N_TILE, k0 : k0 + A_K_TILE]
            acc_a = pl.matmul_acc(acc_a, xa_k_chunk, wa_k_chunk, b_trans=True, init_cond=(kb == 0))
        # acc_a is 3D (wo_a_g keeps its group axis), which subscript-write cannot express.
        o_r_pad = pl.assemble(o_r_pad, acc_a, [0, n0])

    q_tid = _quant(o_r_pad, o_r_i8_pad, act_scale_col, pa_tid)

    with pl.spmd(
        D // O_PROJ_TP_PROJ_B_D_TILE,
        name_hint="proj_b_mm",
        deps=[q_tid, pad_tid],
        allow_early_resolve=True,
        optimizations=[pl.cross_core_slot(slot_num=2)],
    ) as pb_tid:
        dc = pl.tile.get_block_idx()
        d0 = dc * O_PROJ_TP_PROJ_B_D_TILE
        for nf in pl.range(O_PROJ_TP_PROJ_B_D_TILE // PROJ_B_MM_N_TILE):
            n0 = d0 + nf * PROJ_B_MM_N_TILE
            acc_b = pl.create_tensor([MM_T_TILE, PROJ_B_MM_N_TILE], dtype=pl.INT32)
            for kb in pl.pipeline(0, O_LORA // B_K_TILE, stage=2):
                k0 = kb * B_K_TILE
                acc_b = pl.matmul_acc(
                    acc_b,
                    o_r_i8_pad[:, k0 : k0 + B_K_TILE],
                    wo_b_g[n0 : n0 + PROJ_B_MM_N_TILE, k0 : k0 + B_K_TILE],
                    b_trans=True,
                    init_cond=(kb == 0),
                )
            partial[0:MM_T_TILE, n0 : n0 + PROJ_B_MM_N_TILE] = acc_b
    return pb_tid


# === TP-by-group ============================================================
@pl.jit.inline
def o_proj_tp_core(
    o_packed: pl.Tensor[[O_GROUPS * T, O_GROUP_IN], pl.BF16],
    upstream: pl.Scalar[pl.TASK_ID],
    wo_a_shard: pl.Tensor[[GROUPS_PER_RANK, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b_shard: pl.Tensor[[GROUPS_PER_RANK, D, O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    attn_out: pl.Tensor[[T, D], pl.BF16],
    reduce_window: pld.DistributedTensor[[REDUCE_WINDOW_ROWS, D], pl.FP32],
    reduce_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    sync_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    my_rank: pl.Scalar[pl.INT32],
    # 1-based call id; the signals are monotonic within a dispatch, so waits use
    # `>= oproj_epoch` and `clear_oproj_signals` resets them once at the end.
    oproj_epoch: pl.Scalar[pl.INT32],
):
    """Project this rank's logical groups and reduce them in global group order."""
    o_r_all = pl.create_tensor([GROUPS_PER_RANK * T_PAD, O_LORA], dtype=pl.FP32)
    o_i8_all = pl.create_tensor([GROUPS_PER_RANK * T_PAD, O_LORA], dtype=pl.INT8)
    scale_all = pl.create_tensor([GROUPS_PER_RANK * T, 1], dtype=pl.FP32)
    partial_all = pl.create_tensor([GROUPS_PER_RANK * T_PAD, D], dtype=pl.INT32)
    part_f32 = pl.create_tensor([GROUPS_PER_RANK * T, D], dtype=pl.FP32)
    group_done = pl.array.create(GROUPS_PER_RANK, pl.TASK_ID)
    barrier_out = pl.array.create(1, pl.TASK_ID)
    lane_base = pl.cast(((oproj_epoch - 1) % 2) * REDUCE_LANE_ROWS, pl.INDEX)
    first_group = pl.cast(my_rank, pl.INDEX) * GROUPS_PER_RANK
    wo_b_scale_2d = pl.reshape(wo_b_scale, [1, D])

    with pl.manual_scope():
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="oproj_pre_sync", deps=[upstream]) as sync_tid:
            sync_anchor = pl.read(o_packed, [0, 0])
            for peer in pl.range(PRE_SYNC_PEERS):
                pld.system.notify(target=sync_signal, peer=peer, offsets=[my_rank, 0], value=1, op=pld.NotifyOp.AtomicAdd)
            for src in pl.range(PRE_SYNC_PEERS):
                pld.system.wait(signal=sync_signal, offsets=[src, 0], expected=oproj_epoch, cmp=pld.WaitCmp.Ge)

        for local_group in pl.range(GROUPS_PER_RANK):
            scratch_row = local_group * T_PAD
            scale_row = local_group * T
            group_id = first_group + local_group
            group_a = pl.slice(wo_a_shard, [1, O_LORA, O_GROUP_IN], [local_group, 0, 0])
            group_b_view = pl.slice(wo_b_shard, [1, D, O_LORA], [local_group, 0, 0])
            group_b: pl.Tensor[[D, O_LORA], pl.INT8] = pl.reshape(group_b_view, [D, O_LORA])
            o_r_pad = o_r_all[scratch_row:scratch_row + T_PAD, :]
            o_r_i8_pad = o_i8_all[scratch_row:scratch_row + T_PAD, :]
            act_scale_col = scale_all[scale_row:scale_row + T, :]
            partial = partial_all[scratch_row:scratch_row + T_PAD, :]
            row_base_o = group_id * T
            with pl.at(level=pl.Level.CORE_GROUP, name_hint="quant_pad_zero", deps=[sync_tid], allow_early_resolve=True) as pad_tid:
                zero_half = pl.full([T_PAD - T, O_LORA], dtype=pl.FP16, value=0.0)
                zero_i8 = pl.cast(zero_half, target_type=pl.INT8, mode="trunc", saturation_mode="on")
                o_r_i8_pad[T:T_PAD, 0:O_LORA] = zero_i8
            pb_tid = _proj_chain(
                o_packed, group_a, group_b, o_r_pad, o_r_i8_pad,
                act_scale_col, partial, row_base_o, upstream, pad_tid,
            )
            with pl.spmd(D // DEQUANT_N_TILE, name_hint="oproj_dequant", deps=[pb_tid], allow_early_resolve=True) as dq_tid:
                dq0 = pl.tile.get_block_idx() * DEQUANT_N_TILE
                p_f32 = pl.cast(partial[0:T, dq0:dq0 + DEQUANT_N_TILE], target_type=pl.FP32, mode="none")
                if T < 8:
                    for row in pl.range(T):
                        p_scale = pl.read(act_scale_col, [row, 0])
                        partial_row = p_f32[row:row + 1, :]
                        scaled_row = pl.mul(partial_row, p_scale)
                        channel_row = pl.col_expand_mul(scaled_row, wo_b_scale_2d[0:1, dq0:dq0 + DEQUANT_N_TILE])
                        part_f32[scale_row + row:scale_row + row + 1, dq0:dq0 + DEQUANT_N_TILE] = channel_row
                else:
                    p_act = pl.row_expand_mul(p_f32, act_scale_col[0:T, 0:1])
                    channel = wo_b_scale_2d[0:1, dq0:dq0 + DEQUANT_N_TILE]
                    part_f32[scale_row:scale_row + T, dq0:dq0 + DEQUANT_N_TILE] = pl.col_expand_mul(p_act, channel)
            group_done[local_group] = dq_tid

        with pl.spmd(N_RANKS, name_hint="oproj_publish", deps=[group_done]) as publish_tid:
            peer = pl.tile.get_block_idx()
            for publish_group in pl.range(GROUPS_PER_RANK):
                src_row = publish_group * T
                dst_row = lane_base + (first_group + publish_group) * T_PAD
                pld.tensor.put(
                    dst=reduce_window, peer=peer, src=part_f32,
                    dst_offsets=[dst_row, 0], src_offsets=[src_row, 0], shape=[T, D],
                    chunk_rows=T, chunk_cols=PUT_CHUNK_COLS, pipeline=PUT_PIPELINE,
                )
            pld.system.notify(target=reduce_signal, peer=peer, offsets=[my_rank, 0], value=1, op=pld.NotifyOp.AtomicAdd)

        with pl.at(level=pl.Level.CORE_GROUP, name_hint="oproj_barrier", deps=[publish_tid], allow_early_resolve=True) as barrier_tid:
            for src in pl.range(N_RANKS):
                pld.system.wait(signal=reduce_signal, offsets=[src, 0], expected=oproj_epoch, cmp=pld.WaitCmp.Ge)
        barrier_out[0] = barrier_tid

    with pl.spmd(D // REDUCE_D_TILE, name_hint="oproj_reduce", deps=[barrier_out[0]], allow_early_resolve=True):
        d0 = pl.tile.get_block_idx() * REDUCE_D_TILE
        acc = pl.tile.full([T, REDUCE_D_TILE], dtype=pl.FP32, value=0.0)
        for source_group in pl.range(O_GROUPS):
            source_row = lane_base + source_group * T_PAD
            partial_group = pl.load(reduce_window, [source_row, d0], [T, REDUCE_D_TILE])
            acc = pl.add(acc, partial_group)
        narrowed = pl.cast(acc, target_type=pl.BF16, mode="rint")
        pl.store(narrowed, [0, d0], attn_out)
    return attn_out


@pl.jit.inline
def o_proj_hc_core(
    o_packed: pl.Tensor[[O_GROUPS * T, O_GROUP_IN], pl.BF16],
    upstream: pl.Scalar[pl.TASK_ID],
    wo_a_shard: pl.Tensor[[GROUPS_PER_RANK, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b_shard: pl.Tensor[[GROUPS_PER_RANK, D, O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    x_hc: pl.Tensor[[T, 4, D], pl.FP32],
    post: pl.Tensor[[T, 4], pl.FP32],
    comb: pl.Tensor[[T, 16], pl.FP32],
    x_out: pl.Tensor[[T, 4, D], pl.FP32],
    reduce_window: pld.DistributedTensor[[REDUCE_WINDOW_ROWS, D], pl.FP32],
    reduce_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    sync_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    my_rank: pl.Scalar[pl.INT32],
    # 1-based call id; the signals are monotonic within a dispatch, so waits use
    # `>= oproj_epoch` and `clear_oproj_signals` resets them once at the end.
    oproj_epoch: pl.Scalar[pl.INT32],
):
    attn_out=pl.create_tensor([T,D],dtype=pl.BF16)
    o_proj_tp_core(o_packed,upstream,wo_a_shard,wo_b_shard,wo_b_scale,attn_out,
                   reduce_window,reduce_signal,sync_signal,my_rank,oproj_epoch)
    _clean_hc_post(attn_out,x_hc,post,comb,x_out)
    return x_out


@pl.jit.inline
def _parallel_oproj_hc(
    o_packed: pl.Tensor[[O_GROUPS * T, O_GROUP_IN], pl.BF16],
    upstream: pl.Scalar[pl.TASK_ID],
    wo_a_shard: pl.Tensor[[GROUPS_PER_RANK, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b_shard: pl.Tensor[[GROUPS_PER_RANK, D, O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    x_hc: pl.Tensor[[T, 4, D], pl.FP32],
    post: pl.Tensor[[T, 4], pl.FP32],
    comb: pl.Tensor[[T, 16], pl.FP32],
    x_out: pl.Tensor[[T, 4, D], pl.FP32],
    reduce_window: pld.DistributedTensor[[REDUCE_WINDOW_ROWS, D], pl.FP32],
    reduce_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    sync_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    my_rank: pl.Scalar[pl.INT32],
    # 1-based call id; the signals are monotonic within a dispatch, so waits use
    # `>= oproj_epoch` and `clear_oproj_signals` resets them once at the end.
    oproj_epoch: pl.Scalar[pl.INT32],
):
    o_r_all = pl.create_tensor([GROUPS_PER_RANK * T_PAD, O_LORA], dtype=pl.FP32)
    o_i8_all = pl.create_tensor([GROUPS_PER_RANK * T_PAD, O_LORA], dtype=pl.INT8)
    scale_all = pl.create_tensor([GROUPS_PER_RANK * T, 1], dtype=pl.FP32)
    partial_all = pl.create_tensor([GROUPS_PER_RANK * T_PAD, D], dtype=pl.INT32)
    part_f32 = pl.create_tensor([GROUPS_PER_RANK * T, D], dtype=pl.FP32)
    group_done = pl.array.create(GROUPS_PER_RANK, pl.TASK_ID)
    first_group = pl.cast(my_rank, pl.INDEX) * GROUPS_PER_RANK
    wo_b_scale_2d = pl.reshape(wo_b_scale, [1, D])

    with pl.manual_scope():
        sync_tid = upstream
        if PRE_SYNC_PEERS > 0:
            with pl.at(level=pl.Level.CORE_GROUP, name_hint="oproj_pre_sync", deps=[upstream]) as barrier_tid:
                sync_anchor = pl.read(o_packed, [0, 0])
                for peer in pl.range(PRE_SYNC_PEERS):
                    pld.system.notify(target=sync_signal, peer=peer, offsets=[my_rank, 0], value=1, op=pld.NotifyOp.AtomicAdd)
                for src in pl.range(PRE_SYNC_PEERS):
                    pld.system.wait(signal=sync_signal, offsets=[src, 0], expected=oproj_epoch, cmp=pld.WaitCmp.Ge)

            sync_tid = barrier_tid

        for local_group in pl.range(GROUPS_PER_RANK):
            scratch_row = local_group * T_PAD
            scale_row = local_group * T
            group_id = first_group + local_group
            group_a = pl.slice(wo_a_shard, [1, O_LORA, O_GROUP_IN], [local_group, 0, 0])
            group_b_view = pl.slice(wo_b_shard, [1, D, O_LORA], [local_group, 0, 0])
            group_b: pl.Tensor[[D, O_LORA], pl.INT8] = pl.reshape(group_b_view, [D, O_LORA])
            o_r_pad = o_r_all[scratch_row:scratch_row + T_PAD, :]
            o_r_i8_pad = o_i8_all[scratch_row:scratch_row + T_PAD, :]
            act_scale_col = scale_all[scale_row:scale_row + T, :]
            partial = partial_all[scratch_row:scratch_row + T_PAD, :]
            row_base_o = group_id * T
            with pl.at(level=pl.Level.CORE_GROUP, name_hint="quant_pad_zero", deps=[sync_tid], allow_early_resolve=True) as pad_tid:
                zero_half = pl.full([T_PAD - T, O_LORA], dtype=pl.FP16, value=0.0)
                zero_i8 = pl.cast(zero_half, target_type=pl.INT8, mode="trunc", saturation_mode="on")
                o_r_i8_pad[T:T_PAD, 0:O_LORA] = zero_i8
            pb_tid = _proj_chain(
                o_packed, group_a, group_b, o_r_pad, o_r_i8_pad,
                act_scale_col, partial, row_base_o, upstream, pad_tid,
            )
            with pl.spmd(D // DEQUANT_N_TILE, name_hint="oproj_dequant", deps=[pb_tid], allow_early_resolve=True) as dq_tid:
                dq0 = pl.tile.get_block_idx() * DEQUANT_N_TILE
                p_f32 = pl.cast(partial[0:T, dq0:dq0 + DEQUANT_N_TILE], target_type=pl.FP32, mode="none")
                if T < 8:
                    for row in pl.range(T):
                        p_scale = pl.read(act_scale_col, [row, 0])
                        partial_row = p_f32[row:row + 1, :]
                        scaled_row = pl.mul(partial_row, p_scale)
                        channel_row = pl.col_expand_mul(scaled_row, wo_b_scale_2d[0:1, dq0:dq0 + DEQUANT_N_TILE])
                        part_f32[scale_row + row:scale_row + row + 1, dq0:dq0 + DEQUANT_N_TILE] = channel_row
                else:
                    p_act = pl.row_expand_mul(p_f32, act_scale_col[0:T, 0:1])
                    channel = wo_b_scale_2d[0:1, dq0:dq0 + DEQUANT_N_TILE]
                    part_f32[scale_row:scale_row + T, dq0:dq0 + DEQUANT_N_TILE] = pl.col_expand_mul(p_act, channel)
            group_done[local_group] = dq_tid

    oproj_input_done = group_done[0]
    fused_exchange_hc(part_f32, reduce_window, reduce_signal, x_hc, post, comb, x_out,
                      my_rank, oproj_epoch, oproj_input_done, "oproj_exchange_hc_fused", True)
    return x_out


if T == 6 and GROUPS_PER_RANK == 1 and PRE_SYNC_PEERS == 0 and QUANT_CHUNKS == 1:
    o_proj_hc_core = _parallel_oproj_hc

@pl.jit.inline
def clear_oproj_signals(
    completion_anchor: pl.Tensor[[T, D], pl.BF16],
    reduce_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    sync_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
):
    """Clear this rank's counters after its final projection in this dispatch."""
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="oproj_signal_clear"):
        # The final output depends on this rank observing every peer's final
        # notify, so no peer can issue another one in this dispatch.
        _completion_anchor = pl.read(completion_anchor, [0, 0])
        zero = pl.cast(0, pl.INT32)
        for src in pl.range(N_RANKS):
            pl.write(reduce_signal, [src, 0], zero)
            pl.write(sync_signal, [src, 0], zero)


@pl.jit.inline
def o_proj_tp(
    o_packed: pl.Tensor[[O_GROUPS * T, O_GROUP_IN], pl.BF16],
    wo_a_shard: pl.Tensor[[GROUPS_PER_RANK, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b_shard: pl.Tensor[[GROUPS_PER_RANK, D, O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    l2_evict: pl.Tensor[[EVICT_BLOCKS, EVICT_PER_BLOCK], pl.INT8],
    l2_evict_sink: pl.Tensor[[EVICT_BLOCKS, EVICT_CHUNK], pl.INT8],
    attn_out: pl.Tensor[[T, D], pl.BF16],
    reduce_window: pld.DistributedTensor[[REDUCE_WINDOW_ROWS, D], pl.FP32],
    reduce_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    sync_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    my_rank: pl.Scalar[pl.INT32],
    oproj_epoch: pl.Scalar[pl.INT32],
):
    """Standalone entry: the L2-eviction probe, then the shared projection core."""
    evict_tid = _evict_l2(l2_evict, l2_evict_sink)
    o_proj_tp_core(
        o_packed,
        evict_tid,
        wo_a_shard,
        wo_b_shard,
        wo_b_scale,
        attn_out,
        reduce_window,
        reduce_signal,
        sync_signal,
        my_rank,
        oproj_epoch,
    )
    clear_oproj_signals(attn_out, reduce_signal, sync_signal)
    return attn_out


# === Test entries ===========================================================
@pl.jit
def o_proj_tp_test(
    o_packed: pl.Tensor[[O_GROUPS * T, O_GROUP_IN], pl.BF16],
    wo_a_shard: pl.Tensor[[GROUPS_PER_RANK, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b_shard: pl.Tensor[[GROUPS_PER_RANK, D, O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    l2_evict: pl.Tensor[[EVICT_BLOCKS, EVICT_PER_BLOCK], pl.INT8],
    l2_evict_sink: pl.Tensor[[EVICT_BLOCKS, EVICT_CHUNK], pl.INT8],
    attn_out: pl.Out[pl.Tensor[[T, D], pl.BF16]],
    reduce_window: pld.DistributedTensor[[REDUCE_WINDOW_ROWS, D], pl.FP32],
    reduce_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    sync_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    my_rank: pl.Scalar[pl.INT32],
    oproj_epoch: pl.Scalar[pl.INT32],
):
    return o_proj_tp(o_packed, wo_a_shard, wo_b_shard, wo_b_scale, l2_evict, l2_evict_sink, attn_out, reduce_window, reduce_signal, sync_signal, my_rank, oproj_epoch)


@pl.jit.host
def l3_o_proj_tp(
    o_packed: pl.Tensor[[N_RANKS, O_GROUPS * T, O_GROUP_IN], pl.BF16],
    wo_a_shard: pl.Tensor[[N_RANKS, GROUPS_PER_RANK, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b_shard: pl.Tensor[[N_RANKS, GROUPS_PER_RANK, D, O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[N_RANKS, D], pl.FP32],
    l2_evict: pl.Tensor[[N_RANKS, EVICT_BLOCKS, EVICT_PER_BLOCK], pl.INT8],
    l2_evict_sink: pl.Tensor[[N_RANKS, EVICT_BLOCKS, EVICT_CHUNK], pl.INT8],
    attn_out: pl.Out[pl.Tensor[[N_RANKS, T, D], pl.BF16]],
):
    reduce_window_buf = pld.alloc_window_buffer([REDUCE_WINDOW_ROWS, D], dtype=pl.FP32)
    reduce_signal_buf = pld.alloc_window_buffer([N_RANKS, 1], dtype=pl.INT32)
    sync_signal_buf = pld.alloc_window_buffer([N_RANKS, 1], dtype=pl.INT32)
    for r in pl.range(pld.world_size()):
        reduce_window = pld.window(reduce_window_buf, [REDUCE_WINDOW_ROWS, D], dtype=pl.FP32)
        reduce_signal = pld.window(reduce_signal_buf, [N_RANKS, 1], dtype=pl.INT32)
        sync_signal = pld.window(sync_signal_buf, [N_RANKS, 1], dtype=pl.INT32)
        o_proj_tp_test(o_packed[r], wo_a_shard[r], wo_b_shard[r], wo_b_scale[r], l2_evict[r], l2_evict_sink[r], attn_out[r], reduce_window, reduce_signal, sync_signal, r, FIRST_EPOCH, device=r)


@pl.jit
def o_proj_tp_reuse_test(
    o_packed: pl.Tensor[[O_GROUPS * T, O_GROUP_IN], pl.BF16],
    o_packed_epoch2: pl.Tensor[[O_GROUPS * T, O_GROUP_IN], pl.BF16],
    wo_a_shard: pl.Tensor[[GROUPS_PER_RANK, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b_shard: pl.Tensor[[GROUPS_PER_RANK, D, O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    l2_evict: pl.Tensor[[EVICT_BLOCKS, EVICT_PER_BLOCK], pl.INT8],
    l2_evict_sink: pl.Tensor[[EVICT_BLOCKS, EVICT_CHUNK], pl.INT8],
    attn_out: pl.Out[pl.Tensor[[T, D], pl.BF16]],
    attn_out_epoch2: pl.Out[pl.Tensor[[T, D], pl.BF16]],
    reduce_window: pld.DistributedTensor[[REDUCE_WINDOW_ROWS, D], pl.FP32],
    reduce_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    sync_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    my_rank: pl.Scalar[pl.INT32],
):
    evict_tid = _evict_l2(l2_evict, l2_evict_sink)
    o_proj_tp_core(
        o_packed,
        evict_tid,
        wo_a_shard,
        wo_b_shard,
        wo_b_scale,
        attn_out,
        reduce_window,
        reduce_signal,
        sync_signal,
        my_rank,
        FIRST_EPOCH,
    )
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="oproj_validation_epoch_handoff") as first_done:
        _completed = pl.read(attn_out, [0, 0])
    o_proj_tp_core(
        o_packed_epoch2,
        first_done,
        wo_a_shard,
        wo_b_shard,
        wo_b_scale,
        attn_out_epoch2,
        reduce_window,
        reduce_signal,
        sync_signal,
        my_rank,
        FIRST_EPOCH + 1,
    )
    clear_oproj_signals(attn_out_epoch2, reduce_signal, sync_signal)
    return attn_out_epoch2


@pl.jit.host
def l3_o_proj_tp_reuse(
    o_packed: pl.Tensor[[N_RANKS, O_GROUPS * T, O_GROUP_IN], pl.BF16],
    o_packed_epoch2: pl.Tensor[[N_RANKS, O_GROUPS * T, O_GROUP_IN], pl.BF16],
    wo_a_shard: pl.Tensor[[N_RANKS, GROUPS_PER_RANK, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b_shard: pl.Tensor[[N_RANKS, GROUPS_PER_RANK, D, O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[N_RANKS, D], pl.FP32],
    l2_evict: pl.Tensor[[N_RANKS, EVICT_BLOCKS, EVICT_PER_BLOCK], pl.INT8],
    l2_evict_sink: pl.Tensor[[N_RANKS, EVICT_BLOCKS, EVICT_CHUNK], pl.INT8],
    attn_out: pl.Out[pl.Tensor[[N_RANKS, T, D], pl.BF16]],
    attn_out_epoch2: pl.Out[pl.Tensor[[N_RANKS, T, D], pl.BF16]],
):
    reduce_window_buf = pld.alloc_window_buffer([REDUCE_WINDOW_ROWS, D], dtype=pl.FP32)
    reduce_signal_buf = pld.alloc_window_buffer([N_RANKS, 1], dtype=pl.INT32)
    sync_signal_buf = pld.alloc_window_buffer([N_RANKS, 1], dtype=pl.INT32)
    for r in pl.range(pld.world_size()):
        reduce_window = pld.window(reduce_window_buf, [REDUCE_WINDOW_ROWS, D], dtype=pl.FP32)
        reduce_signal = pld.window(reduce_signal_buf, [N_RANKS, 1], dtype=pl.INT32)
        sync_signal = pld.window(sync_signal_buf, [N_RANKS, 1], dtype=pl.INT32)
        o_proj_tp_reuse_test(o_packed[r], o_packed_epoch2[r], wo_a_shard[r], wo_b_shard[r], wo_b_scale[r], l2_evict[r], l2_evict_sink[r], attn_out[r], attn_out_epoch2[r], reduce_window, reduce_signal, sync_signal, r, device=r)


# === Golden =================================================================
def _golden_o_proj(o_packed, wo_a, wo_b_i8, wo_b_scale):
    """Independent grouped projection reference."""
    import torch

    o_model = o_packed.float().reshape(O_GROUPS, T, O_GROUP_IN)
    # o_packed row g*T + t holds group g's token t, so the einsum is per group.
    o_r_g = torch.einsum("gtd,grd->tgr", o_model, wo_a.float())
    amax_g = o_r_g.abs().amax(dim=-1, keepdim=True).clamp_min(INT8_AMAX_EPS)
    scale_q_g = INT8_SCALE_MAX / amax_g
    o_r_i8_g = torch.round(o_r_g * scale_q_g).to(torch.int32).to(torch.float16).to(torch.int8)
    scale_dq_g = 1.0 / scale_q_g
    wo_b_g = wo_b_i8.reshape(D, O_GROUPS, O_LORA)
    out = torch.zeros(T, D, dtype=torch.float32)
    for g in range(O_GROUPS):
        p_g = o_r_i8_g[:, g].to(torch.int32) @ wo_b_g[:, g].to(torch.int32).T
        out = out + p_g.float() * scale_dq_g[:, g]
    out = out * wo_b_scale.float().unsqueeze(0)
    return out.to(torch.bfloat16)


def projection_weights(tensors):
    """Reconstruct full projection matrices from contiguous per-rank group banks."""
    import torch

    wo_a = torch.cat(list(tensors["wo_a_shard"].unbind(0)), dim=0)
    groups_b = torch.cat(list(tensors["wo_b_shard"].unbind(0)), dim=0)
    wo_b = groups_b.permute(1, 0, 2).reshape(D, O_GROUPS * O_LORA).contiguous()
    return wo_a, wo_b


def golden_tp(tensors):

    wo_a_full, wo_b_full = projection_weights(tensors)
    for r in range(tensors["o_packed"].shape[0]):
        tensors["attn_out"][r] = _golden_o_proj(
            tensors["o_packed"][r],
            wo_a_full,
            wo_b_full,
            tensors["wo_b_scale"][r],
        )


def golden_tp_hc(tensors):
    from models.deepseek_v4_flash_lowlat.hc_post_common import golden_hc_post

    wo_a, wo_b = projection_weights(tensors)
    for rank in range(N_RANKS):
        projection = _golden_o_proj(tensors["o_packed"][rank], wo_a, wo_b, tensors["wo_b_scale"][rank])
        golden_hc_post(dict(x=projection, residual=tensors["x_hc"][rank], post=tensors["post"][rank],
                            comb=tensors["comb"][rank], y=tensors["x_out"][rank]))


def golden_tp_reuse(tensors):
    golden_tp(tensors)
    second = dict(tensors, o_packed=tensors["o_packed_epoch2"], attn_out=tensors["attn_out_epoch2"])
    golden_tp(second)
    tensors["attn_out_epoch2"] = second["attn_out"]


# === Fixture ================================================================
def _base_tensors():
    """One deterministic weight set, so a re-run compares against the same numbers."""
    import torch

    gen = torch.Generator().manual_seed(20260902)
    o_packed = (torch.randn(O_GROUPS * T, O_GROUP_IN, generator=gen) * 0.1).to(torch.bfloat16)
    wo_a = (torch.randn(O_GROUPS, O_LORA, O_GROUP_IN, generator=gen) / O_GROUP_IN**0.5).to(torch.bfloat16)
    wo_b = torch.randint(-127, 128, (D, O_GROUPS * O_LORA), generator=gen, dtype=torch.int32).to(torch.int8)
    wo_b_scale = (torch.rand(D, generator=gen) * 0.001 + 0.0005).to(torch.float32)
    return o_packed, wo_a, wo_b, wo_b_scale


def build_tensor_specs():
    import torch
    from golden import TensorSpec

    o_packed, wo_a, wo_b, wo_b_scale = _base_tensors()
    stack = lambda x: torch.stack([x] * N_RANKS, dim=0)

    specs = [
        TensorSpec(
            "o_packed",
            [N_RANKS, O_GROUPS * T, O_GROUP_IN],
            torch.bfloat16,
            init_value=lambda: stack(o_packed),
        ),
    ]
    specs += [
        # Rank r carries its consecutive logical groups in contiguous banks.
        TensorSpec(
            "wo_a_shard",
            [N_RANKS, GROUPS_PER_RANK, O_LORA, O_GROUP_IN],
            torch.bfloat16,
            init_value=lambda: torch.stack([wo_a[r * GROUPS_PER_RANK : (r + 1) * GROUPS_PER_RANK] for r in range(N_RANKS)], dim=0),
            resident="stacked",
        ),
        TensorSpec(
            "wo_b_shard",
            [N_RANKS, GROUPS_PER_RANK, D, O_LORA],
            torch.int8,
            init_value=lambda: torch.stack(
                [wo_b.reshape(D, O_GROUPS, O_LORA).permute(1, 0, 2)[r * GROUPS_PER_RANK:(r + 1) * GROUPS_PER_RANK] for r in range(N_RANKS)], dim=0
            ),
            resident="stacked",
        ),
        TensorSpec("wo_b_scale", [N_RANKS, D], torch.float32, init_value=lambda: stack(wo_b_scale)),
        # Resident so the stream costs bandwidth, not an upload, every round.
        TensorSpec(
            "l2_evict",
            [N_RANKS, EVICT_BLOCKS, EVICT_PER_BLOCK],
            torch.int8,
            init_value=lambda: torch.ones(N_RANKS, EVICT_BLOCKS, EVICT_PER_BLOCK, dtype=torch.int8),
            resident="stacked",
        ),
        TensorSpec(
            "l2_evict_sink",
            [N_RANKS, EVICT_BLOCKS, EVICT_CHUNK],
            torch.int8,
            init_value=lambda: torch.zeros(N_RANKS, EVICT_BLOCKS, EVICT_CHUNK, dtype=torch.int8),
            resident="stacked",
        ),
        TensorSpec("attn_out", [N_RANKS, T, D], torch.bfloat16),
    ]
    return specs


def build_reuse_tensor_specs():
    import torch
    from golden import TensorSpec

    specs = build_tensor_specs()
    original_packed = specs[0]
    specs.insert(1, TensorSpec(
        "o_packed_epoch2", list(original_packed.shape), torch.bfloat16,
        init_value=lambda: (original_packed.create_tensor().flip(-1) * 0.75).contiguous(),
    ))
    specs.append(TensorSpec("attn_out_epoch2", [N_RANKS, T, D], torch.bfloat16))
    return specs


@pl.jit
def o_proj_hc_test(
    o_packed: pl.Tensor[[O_GROUPS * T, O_GROUP_IN], pl.BF16],
    wo_a_shard: pl.Tensor[[GROUPS_PER_RANK, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b_shard: pl.Tensor[[GROUPS_PER_RANK, D, O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    x_hc: pl.Tensor[[T, 4, D], pl.FP32],
    post: pl.Tensor[[T, 4], pl.FP32],
    comb: pl.Tensor[[T, 16], pl.FP32],
    x_out: pl.Out[pl.Tensor[[T, 4, D], pl.FP32]],
    reduce_window: pld.DistributedTensor[[REDUCE_WINDOW_ROWS, D], pl.FP32],
    reduce_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    sync_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    rank: pl.Scalar[pl.INT32],
):
    upstream = pl.system.task_dummy(deps=[])
    o_proj_hc_core(o_packed, upstream, wo_a_shard, wo_b_shard, wo_b_scale,
                   x_hc, post, comb, x_out, reduce_window, reduce_signal, sync_signal, rank, pl.const(1, pl.INT32))
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="oproj_hc_signal_clear"):
        _completion = pl.read(x_out, [0, 0, 0])
        zero = pl.cast(0, pl.INT32)
        for row in pl.range(N_RANKS):
            pl.write(reduce_signal, [row, 0], zero)
            pl.write(sync_signal, [row, 0], zero)
    return x_out


@pl.jit.host
def l3_o_proj_hc(
    o_packed: pl.Tensor[[N_RANKS, O_GROUPS * T, O_GROUP_IN], pl.BF16],
    wo_a_shard: pl.Tensor[[N_RANKS, GROUPS_PER_RANK, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b_shard: pl.Tensor[[N_RANKS, GROUPS_PER_RANK, D, O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[N_RANKS, D], pl.FP32],
    x_hc: pl.Tensor[[N_RANKS, T, 4, D], pl.FP32],
    post: pl.Tensor[[N_RANKS, T, 4], pl.FP32],
    comb: pl.Tensor[[N_RANKS, T, 16], pl.FP32],
    x_out: pl.Out[pl.Tensor[[N_RANKS, T, 4, D], pl.FP32]],
):
    windows = pld.alloc_window_buffer([REDUCE_WINDOW_ROWS, D], dtype=pl.FP32)
    signals = pld.alloc_window_buffer([N_RANKS, 1], dtype=pl.INT32)
    sync = pld.alloc_window_buffer([N_RANKS, 1], dtype=pl.INT32)
    for rank in pl.range(pld.world_size()):
        window = pld.window(windows, [REDUCE_WINDOW_ROWS, D], dtype=pl.FP32)
        ready = pld.window(signals, [N_RANKS, 1], dtype=pl.INT32)
        synced = pld.window(sync, [N_RANKS, 1], dtype=pl.INT32)
        o_proj_hc_test(o_packed[rank], wo_a_shard[rank], wo_b_shard[rank], wo_b_scale[rank],
                       x_hc[rank], post[rank], comb[rank], x_out[rank], window, ready, synced, rank, device=rank)


def build_hc_tensor_specs():
    import torch
    from golden import TensorSpec

    specs = [spec for spec in build_tensor_specs() if spec.name not in ("attn_out", "l2_evict", "l2_evict_sink")]
    return specs + [
        TensorSpec("x_hc", [N_RANKS, T, 4, D], torch.float32,
                   init_value=lambda: torch.randn(N_RANKS, T, 4, D) * 0.25),
        TensorSpec("post", [N_RANKS, T, 4], torch.float32,
                   init_value=lambda: torch.rand(N_RANKS, T, 4)),
        TensorSpec("comb", [N_RANKS, T, 16], torch.float32,
                   init_value=lambda: torch.rand(N_RANKS, T, 16) * 0.25),
        TensorSpec("x_out", [N_RANKS, T, 4, D], torch.float32),
    ]


if __name__ == "__main__":
    import argparse
    from golden import ratio_allclose, run
    from pypto.ir.distributed_compiled_program import DistributedConfig

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-p", "--platform", type=str, default="a2a3", choices=["a2a3", "a2a3sim", "a5", "a5sim"]
    )
    parser.add_argument(
        "-d",
        "--device",
        type=str,
        default=",".join(str(i) for i in range(N_RANKS)),
        help=f"comma-separated device ids; need at least {N_RANKS}",
    )
    parser.add_argument(
        "--enable-chip-swimlane", type=int, nargs="?", const=1, default=0, choices=(0, 1, 2, 4)
    )
    parser.add_argument("--enable-pmu", nargs="?", const=2, default=0, type=int, choices=[0, 1, 2, 4])
    parser.add_argument("--tp", type=int, default=N_RANKS, choices=[1, 2, 4, 8])
    parser.add_argument("--sim", action="store_true")
    parser.add_argument("--single-epoch", action="store_true", help="Replay the original one-epoch entry and its saved fixtures.")
    parser.add_argument("--golden-data", type=str, default=None)
    parser.add_argument("--save-data", action="store_true", default=False)
    parser.add_argument(
        "--put-chunk-cols",
        type=int,
        default=PUT_CHUNK_COLS,
        help="Column chunk for the publish put; smaller chunks with "
        "--put-pipeline double-buffer the staging tile.",
    )
    parser.add_argument("--put-pipeline", action="store_true", default=False)
    parser.add_argument(
        "--quant-chunks",
        type=int,
        default=QUANT_CHUNKS,
        help="O_LORA column chunks the quantize fans out over; each recomputes the amax.",
    )
    parser.add_argument(
        "--evict-l2",
        action="store_true",
        default=False,
        help=f"Stream {EVICT_MB} MB before the chain so the projection reads weights cold.",
    )
    parser.add_argument(
        "--pre-sync",
        action="store_true",
        default=False,
        help="Emit a leading barrier so dispatch skew is paid before the measured chain.",
    )
    parser.add_argument("--dump-passes", action="store_true", default=False)
    parser.add_argument("--compile-only", action="store_true", default=False)
    parser.add_argument("--spec-tokens", type=int, choices=range(8), default=None)
    parser.add_argument("--hc", action="store_true", help="Validate the TP8/S6 fused HC output.")
    args = parser.parse_args()

    device_ids = [int(d) for d in args.device.split(",")]
    assert len(device_ids) >= N_RANKS, f"need at least {N_RANKS} devices, got {device_ids}"

    if args.hc and o_proj_hc_core is not _parallel_oproj_hc:
        parser.error("--hc requires TP8/S6 with one quantization chunk and no pre-sync")
    if args.hc:
        function, specs, golden = l3_o_proj_hc, build_hc_tensor_specs, golden_tp_hc
        outputs = ["x_out"]
    elif args.single_epoch:
        function, specs, golden = l3_o_proj_tp, build_tensor_specs, golden_tp
        outputs = ["attn_out"]
    else:
        function, specs, golden = l3_o_proj_tp_reuse, build_reuse_tensor_specs, golden_tp_reuse
        outputs = ["attn_out", "attn_out_epoch2"]

    result = run(
        fn=function,
        specs=specs(),
        golden_fn=golden,
        golden_data=args.golden_data,
        save_data=args.save_data,
        compile_only=args.compile_only,
        config=dict(
            dump_passes=args.dump_passes,
            distributed_config=DistributedConfig(device_ids=device_ids[:N_RANKS], num_sub_workers=0),
            backend_type=args.platform.removesuffix("sim"),
            execution_mode=args.sim or args.platform.endswith("sim"),
            enable_chip_swimlane=args.enable_chip_swimlane,
            enable_pmu=args.enable_pmu,
        ),
        rtol=1e-3,
        atol=1e-3,
        compare_fn={name: ratio_allclose(atol=1e-4, rtol=1.0 / 128) for name in outputs},
    )
    if not result.passed:
        if result.error:
            print(result.error)
        raise SystemExit(1)


    if (
        (args.sim or args.platform == "a2a3sim") and args.spec_tokens is None
        and not args.hc and not args.single_epoch and args.golden_data is None
        and not args.compile_only and not args.save_data
    ):
        import subprocess
        from models.deepseek_v4_flash_lowlat.utils import validation_subprocess_command

        subprocess.run(validation_subprocess_command(
            "--platform", "a2a3sim", "--device", ",".join(map(str, range(8))),
            "--tp", "8", "--spec-tokens", "5", "--hc",
        ), check=True)
