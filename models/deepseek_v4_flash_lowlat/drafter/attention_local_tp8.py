# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Project the TP8 Drafter queries and run local attention and output reduction."""

import pypto.language as pl
import pypto.language.distributed as pld
from .qkv_proj_rope import (
    D,
    Q_LORA,
    HEAD_DIM,
    ROPE_DIM,
    ORI_BLOCK_NUM_DYN,
    BLOCK_SIZE,
    BIAS_B_TILE,
    NEG_INF,
    QPROJ_T_PAD,
    Q_ROPE_T_TILE,
    Q_ROPE_WORKERS,
    ROPE_DIM_SCALE,
    q_proj_qr,
    EPS,
    NOPE_DIM,
    QKV_PROJ_ROPE_T_DYN,
    QPROJ_MM_N_TILE,
    QPROJ_M_TILE,
    QPROJ_TAIL_M_TILE,
    Q_DEQUANT_WORKERS,
    Q_ROPE_H_TILE,
)
from .kv_tp8 import draft_kv_projection_tp8, draft_kv_norm_tp8
from .config import FLASH as M


HEADS_LOCAL = 8
QPROJ_TP8_WORKERS = 16

T=5
S=T
B=1
H=16
SWA_HEAD_DIM=M.head_dim
SWA_ROPE_DIM=M.qk_rope_head_dim
SWA_NOPE_DIM=M.nope_head_dim
HEADS_PER_GROUP=8
O_GROUPS=H//HEADS_PER_GROUP
LOCAL_T_PAD=16
SOFTMAX_SCALE=M.softmax_scale
ATTN_K_TILE=64
VISIBLE_ROWS=M.sliding_window+S
SPARSE_BLOCKS=(VISIBLE_ROWS+ATTN_K_TILE-1)//ATTN_K_TILE
INDEX_WIDTH=SPARSE_BLOCKS*ATTN_K_TILE
NUM_QK_CORES=T
QK_PRE_LAUNCH=2
QK_TRANSFER_SLOTS=QK_PRE_LAUNCH+1
QK_SCORE_READY_EVENT=0
QK_PROB_READY_EVENT=1
QK_PV_READY_EVENT=2
H_TILE=8

M_TILE=16
OPROJ_HIDDEN=4096
O_LORA=1024
A_N=128
K=256
B_N=256
Q_ROWS=8

GROUPS = 8
PAIR_COUNT = GROUPS // 2
LIVE_ROWS = 5
BAND = 1024
LANE_ROWS = GROUPS * LIVE_ROWS


@pl.jit.inline
def prepare_live_rope(
    rope_cos: pl.Tensor[[T, ROPE_DIM], pl.BF16],
    rope_sin: pl.Tensor[[T, ROPE_DIM], pl.BF16],
    rope_cos_il: pl.Tensor[[T, ROPE_DIM], pl.FP32],
    rope_sin_signed: pl.Tensor[[T, ROPE_DIM], pl.FP32],
    rope_swap_idx: pl.Tensor[[T, ROPE_DIM], pl.INT32],
):
    """Build the head-invariant interleaved cos / sign-folded sin / swap-index rope rows."""
    t_dim = pl.tensor.dim(rope_cos, 0)
    rope_cos_view = pl.reshape(rope_cos, [t_dim, ROPE_DIM])
    rope_sin_view = pl.reshape(rope_sin, [t_dim, ROPE_DIM])
    # The tail guard below writes the outputs from inside a conditional region.
    # Binding them to the scalar extent keeps the region result off the dynamic
    # symbol, which has no definition in an inlining caller that passes a
    # statically shaped token axis.
    rope_cos_il_view = pl.reshape(rope_cos_il, [t_dim, ROPE_DIM])
    rope_sin_signed_view = pl.reshape(rope_sin_signed, [t_dim, ROPE_DIM])
    rope_swap_idx_view = pl.reshape(rope_swap_idx, [t_dim, ROPE_DIM])

    token_tiles = (t_dim + Q_ROPE_T_TILE - 1) // Q_ROPE_T_TILE
    for qrp_worker in pl.spmd(
        pl.min(Q_ROPE_WORKERS, token_tiles), name_hint="q_rope_prepare", allow_early_resolve=True
    ):
        # The interleave lane, swap index and sign fold only depend on the column
        # index, so they are built once per worker instead of once per tile.
        qrp_ones = pl.full([Q_ROPE_T_TILE, ROPE_DIM], dtype=pl.FP32, value=1.0)
        qrp_idx_i32 = pl.arange(0, [1, ROPE_DIM], dtype=pl.INT32)
        qrp_idx_fp32 = pl.cast(qrp_idx_i32, target_type=pl.FP32)
        qrp_col = pl.col_expand_mul(qrp_ones, qrp_idx_fp32)
        qrp_half = pl.mul(qrp_col, 0.5)
        qrp_dup_i32 = pl.cast(qrp_half, target_type=pl.INT32, mode="trunc")
        qrp_dup_f = pl.cast(qrp_dup_i32, target_type=pl.FP32)
        qrp_dup_idx = pl.cast(qrp_dup_f, target_type=pl.INT32)
        qrp_lane = pl.sub(qrp_col, pl.mul(qrp_dup_f, 2.0))
        qrp_next_col = pl.add(qrp_col, 1.0)
        qrp_lane_offset = pl.mul(qrp_lane, 2.0)
        qrp_swap_f = pl.sub(qrp_next_col, qrp_lane_offset)
        qrp_swap_idx = pl.cast(qrp_swap_f, target_type=pl.INT32)
        qrp_sign = pl.sub(pl.mul(qrp_lane, 2.0), 1.0)
        for qrp_idx in pl.range(qrp_worker, token_tiles, pl.min(Q_ROPE_WORKERS, token_tiles)):
            qrp_t0 = qrp_idx * Q_ROPE_T_TILE
            qrp_valid_rows = pl.min(Q_ROPE_T_TILE, t_dim - qrp_t0)
            if qrp_valid_rows == Q_ROPE_T_TILE:
                qrp_cos_rows_full = rope_cos_view[qrp_t0 : qrp_t0 + Q_ROPE_T_TILE, :]
                qrp_sin_rows_full = rope_sin_view[qrp_t0 : qrp_t0 + Q_ROPE_T_TILE, :]
                qrp_cos_full = pl.cast(qrp_cos_rows_full, target_type=pl.FP32)
                qrp_sin_full = pl.cast(qrp_sin_rows_full, target_type=pl.FP32)
                qrp_cos_il_full = pl.gather(qrp_cos_full, dim=-1, index=qrp_dup_idx)
                qrp_sin_il_full = pl.gather(qrp_sin_full, dim=-1, index=qrp_dup_idx)
                qrp_sin_signed_full = pl.mul(qrp_sin_il_full, qrp_sign)
                rope_cos_il_view[qrp_t0 : qrp_t0 + Q_ROPE_T_TILE, :] = qrp_cos_il_full
                rope_sin_signed_view[qrp_t0 : qrp_t0 + Q_ROPE_T_TILE, :] = qrp_sin_signed_full
                rope_swap_idx_view[qrp_t0 : qrp_t0 + Q_ROPE_T_TILE, :] = qrp_swap_idx
            else:
                qrp_cos_rows_tail = pl.load(
                    rope_cos_view,
                    [qrp_t0, 0],
                    [Q_ROPE_T_TILE, ROPE_DIM],
                    valid_shape=[qrp_valid_rows, ROPE_DIM],
                    target_memory=pl.MemorySpace.Vec,
                )
                qrp_sin_rows_tail = pl.load(
                    rope_sin_view,
                    [qrp_t0, 0],
                    [Q_ROPE_T_TILE, ROPE_DIM],
                    valid_shape=[qrp_valid_rows, ROPE_DIM],
                    target_memory=pl.MemorySpace.Vec,
                )
                qrp_tail_col = pl.col_expand_mul(
                    pl.tile.full([Q_ROPE_T_TILE, ROPE_DIM], dtype=pl.FP32, value=1.0),
                    pl.cast(pl.tile.arange(0, [1, ROPE_DIM], dtype=pl.INT32), target_type=pl.FP32),
                )
                qrp_tail_dup_f = pl.cast(
                    pl.cast(pl.mul(qrp_tail_col, 0.5), target_type=pl.INT32, mode="trunc"),
                    target_type=pl.FP32,
                )
                qrp_tail_lane = pl.sub(qrp_tail_col, pl.mul(qrp_tail_dup_f, 2.0))
                qrp_tail_swap_f = pl.sub(pl.add(qrp_tail_col, 1.0), pl.mul(qrp_tail_lane, 2.0))
                # Row-major flattening offsets stay in fp32: col-expand is defined for
                # half / float only.
                qrp_row_seed = pl.mul(
                    pl.cast(pl.tile.arange(0, [1, Q_ROPE_T_TILE], dtype=pl.INT32), target_type=pl.FP32),
                    ROPE_DIM_SCALE,
                )
                qrp_row_grid = pl.col_expand_mul(
                    pl.tile.full([ROPE_DIM, Q_ROPE_T_TILE], dtype=pl.FP32, value=1.0),
                    qrp_row_seed,
                )
                qrp_row_offset = pl.transpose(qrp_row_grid, axis1=0, axis2=1)
                qrp_dup_idx_tail = pl.cast(pl.add(qrp_tail_dup_f, qrp_row_offset), target_type=pl.INT32)
                qrp_gather_tmp = pl.create_tile(
                    [Q_ROPE_T_TILE, ROPE_DIM],
                    dtype=pl.INT32,
                    target_memory=pl.MemorySpace.Vec,
                )
                qrp_cos_il_tail = pl.tile.gather(
                    pl.cast(qrp_cos_rows_tail, target_type=pl.FP32),
                    qrp_dup_idx_tail,
                    qrp_gather_tmp,
                )
                qrp_sin_il_tail = pl.tile.gather(
                    pl.cast(qrp_sin_rows_tail, target_type=pl.FP32),
                    qrp_dup_idx_tail,
                    qrp_gather_tmp,
                )
                qrp_tail_sign = pl.sub(pl.mul(qrp_tail_lane, 2.0), 1.0)
                qrp_sin_signed_tail = pl.mul(qrp_sin_il_tail, qrp_tail_sign)
                pl.store(
                    pl.set_validshape(qrp_cos_il_tail, qrp_valid_rows, ROPE_DIM),
                    [qrp_t0, 0],
                    rope_cos_il_view,
                )
                pl.store(
                    pl.set_validshape(qrp_sin_signed_tail, qrp_valid_rows, ROPE_DIM),
                    [qrp_t0, 0],
                    rope_sin_signed_view,
                )
                pl.store(
                    pl.set_validshape(
                        pl.cast(qrp_tail_swap_f, target_type=pl.INT32),
                        qrp_valid_rows,
                        ROPE_DIM,
                    ),
                    [qrp_t0, 0],
                    rope_swap_idx_view,
                )


@pl.jit.inline
def attention_local_tp8(
    x: pl.Tensor[[T, D], pl.BF16],
    wq_a: pl.Tensor[[D, Q_LORA], pl.BF16, pl.NZ],
    wq_b: pl.Tensor[[Q_LORA, 8 * HEAD_DIM], pl.INT8, pl.NZ],
    wq_b_scale: pl.Tensor[[8 * HEAD_DIM], pl.FP32],
    wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16],
    gamma_cq: pl.Tensor[[Q_LORA], pl.BF16],
    gamma_ckv: pl.Tensor[[HEAD_DIM], pl.BF16],
    freqs_cos_local: pl.Tensor[[T, ROPE_DIM], pl.BF16],
    freqs_sin_local: pl.Tensor[[T, ROPE_DIM], pl.BF16],
    kv_cache: pl.Tensor[[ORI_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    kv_slot_mapping: pl.Tensor[[T], pl.INT64],
    swa_indices: pl.Tensor[[B, INDEX_WIDTH], pl.INT32],
    swa_lens: pl.Tensor[[B], pl.INT32],
    attn_sink: pl.Tensor[[8], pl.FP32],
    o_packed_heads: pl.Tensor[[O_GROUPS * LOCAL_T_PAD * HEADS_PER_GROUP, HEAD_DIM], pl.BF16],
):
    kv_tokens = T
    rope_cos_il = pl.create_tensor([T, ROPE_DIM], dtype=pl.FP32)
    rope_sin_signed = pl.create_tensor([T, ROPE_DIM], dtype=pl.FP32)
    rope_swap_idx = pl.create_tensor([T, ROPE_DIM], dtype=pl.INT32)
    prepare_live_rope(
        freqs_cos_local,
        freqs_sin_local,
        rope_cos_il,
        rope_sin_signed,
        rope_swap_idx,
    )

    q_work = pl.create_tensor([T, 8, HEAD_DIM], dtype=pl.BF16)
    qr = pl.create_tensor([T, Q_LORA], dtype=pl.INT8)
    qr_scale = pl.create_tensor([T, 1], dtype=pl.FP32)
    qr_i8 = pl.create_tensor([QPROJ_T_PAD,Q_LORA],dtype=pl.INT8)
    qr_dq = pl.create_tensor([QPROJ_T_PAD,1],dtype=pl.FP32,manual_dep=True)
    q_proj_qr(x,wq_a,gamma_cq,qr,qr_scale,qr_i8,qr_dq)
    q_dep = pl.system.task_dummy(deps=[])
    partial = pl.create_tensor([QPROJ_T_PAD,8*HEAD_DIM],dtype=pl.INT32)
    local_rows=pl.const(5,pl.INDEX)
    start=pl.const(0,pl.INDEX)
    q_proj_q_matmul_tp8(wq_b,qr_i8,partial,local_rows,q_dep)
    # The five-row Q dequant already masks the RoPE tail. Q and KV use the
    # same positions on this owner-zero path, so both consume this preparation.
    q_proj_q_dequant_tp8(wq_b_scale,rope_cos_il,rope_sin_signed,q_work,
                        qr_dq,partial,start,local_rows)
    q=pl.slice(q_work,[T,8,HEAD_DIM],[0,0,0])

    # DSA-CP keeps Q on its token owner while every rank updates the complete
    # group KV stream before running attention for its local queries.
    late_dep = pl.system.task_dummy(deps=[])
    kv = pl.create_tensor([T, HEAD_DIM], dtype=pl.BF16)
    query_kv_raw=pl.create_tensor([16,512],dtype=pl.FP32)
    query_base=pl.const(0,pl.INDEX)
    query_rows=pl.const(5,pl.INDEX)
    kv_projected=draft_kv_projection_tp8(x,wkv,query_kv_raw,query_rows,query_base,query_rows,late_dep)
    draft_kv_norm_tp8(query_kv_raw,gamma_ckv,rope_cos_il,rope_sin_signed,
                     rope_swap_idx,kv,query_rows,query_base,query_rows,kv_projected)


    # Commit the block's own KV and build the visible-length mask in one task; the
    # gather below reads those rows back through swa_indices.
    ori_block_num = pl.tensor.dim(kv_cache, 0)
    kv_cache_flat = pl.reshape(kv_cache, [ori_block_num * BLOCK_SIZE, HEAD_DIM])
    sparse_bias = pl.create_tensor([B, INDEX_WIDTH], dtype=pl.FP32)
    sink_matrix=pl.create_tensor([1,16],dtype=pl.FP32)
    actual_sink=pl.reshape(attn_sink,[1,8])
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="dspark_kv_commit_valid_bias", allow_early_resolve=True):
        pl.store(pl.load(actual_sink,[0,0],[1,8]),[0,0],sink_matrix)
        pl.store(pl.tile.full([1,8],dtype=pl.FP32,value=0.0),[0,8],sink_matrix)
        for write_t in pl.range(kv_tokens):
            write_row_i64 = pl.read(kv_slot_mapping, [write_t])
            if write_row_i64 >= 0:
                write_row = pl.cast(write_row_i64, pl.INDEX)
                kv_cache_flat[write_row : write_row + 1, 0:HEAD_DIM] = kv[write_t : write_t + 1, 0:HEAD_DIM]
        v_col = pl.cast(pl.arange(0, [1, INDEX_WIDTH], dtype=pl.INT32), target_type=pl.FP32)
        for v_blk in pl.range((B + BIAS_B_TILE - 1) // BIAS_B_TILE):
            v_b0 = v_blk * BIAS_B_TILE
            v_rows = pl.min(BIAS_B_TILE, B - v_b0)
            v_col_m = pl.col_expand(pl.full([BIAS_B_TILE, INDEX_WIDTH], dtype=pl.FP32, value=0.0), v_col)
            v_lens_i32 = pl.slice(swa_lens, [BIAS_B_TILE], [v_b0], valid_shape=[v_rows])
            v_lens = pl.cast(pl.reshape(v_lens_i32, [BIAS_B_TILE, 1]), target_type=pl.FP32)
            v_valid = pl.minimum(pl.maximum(pl.neg(pl.row_expand_sub(v_col_m, v_lens)), 0.0), 1.0)
            v_idx_i32 = pl.slice(
                swa_indices, [BIAS_B_TILE, INDEX_WIDTH], [v_b0, 0], valid_shape=[v_rows, INDEX_WIDTH]
            )
            v_idx = pl.cast(v_idx_i32, target_type=pl.FP32)
            v_mapped = pl.minimum(pl.maximum(pl.add(v_idx, 1.0), 0.0), 1.0)
            v_valid = pl.mul(v_valid, v_mapped)
            v_bias = pl.mul(pl.sub(v_valid, 1.0), -NEG_INF)
            v_bias = pl.set_validshape(v_bias, v_rows, INDEX_WIDTH)
            sparse_bias[v_b0 : v_b0 + BIAS_B_TILE, 0:INDEX_WIDTH] = v_bias

    # One index row per request: build_dspark_swa_indices repeats it across the
    # block's query rows, so the gather runs B times, not T.
    visible_kv = pl.create_tensor([B * INDEX_WIDTH, HEAD_DIM], dtype=pl.BF16)
    for g_task in pl.spmd(B * SPARSE_BLOCKS, name_hint="dspark_gather_kv", allow_early_resolve=True):
        g_b = g_task // SPARSE_BLOCKS
        g_c0 = (g_task % SPARSE_BLOCKS) * ATTN_K_TILE
        g_base = g_b * INDEX_WIDTH
        if g_c0 < pl.read(swa_lens, [g_b]):
            for g_c in pl.range(g_c0, g_c0 + ATTN_K_TILE):
                g_slot_i32 = pl.read(swa_indices, [g_b, g_c])
                g_dst = g_base + g_c
                if g_slot_i32 >= 0:
                    g_slot = pl.cast(g_slot_i32, pl.INDEX)
                    visible_kv[g_dst : g_dst + 1, 0:HEAD_DIM] = kv_cache_flat[g_slot : g_slot + 1, 0:HEAD_DIM]
                else:
                    visible_kv[g_dst : g_dst + 1, 0:HEAD_DIM] = pl.full(
                        [1, HEAD_DIM], dtype=pl.BF16, value=0.0
                    )

    # Sixteen physical Cube rows carry eight actual heads and eight dummy heads.
    q_flat=pl.reshape(q,[T*8,HEAD_DIM])
    q_pad=pl.create_tensor([T*16,HEAD_DIM],dtype=pl.BF16)
    sink=pl.reshape(sink_matrix,[16])
    with pl.spmd(T,name_hint="draft_tp8_pad_local_q", allow_early_resolve=True):
        token=pl.tile.get_block_idx()
        start=token*16
        source=token*8
        q_pad[start:start+8,:]=q_flat[source:source+8,:]
        q_pad[start+8:start+16,:]=pl.full([8,HEAD_DIM],dtype=pl.BF16,value=0.0)
    padded=pl.reshape(q_pad,[T,16,HEAD_DIM])
    local_attention(padded,visible_kv,sparse_bias,swa_lens,sink,rope_cos_il,rope_sin_signed,rope_swap_idx,o_packed_heads)
    return kv_cache,o_packed_heads


@pl.jit.inline(auto_scope=False)
def q_proj_q_matmul_tp8(
    wq_b: pl.Tensor[[Q_LORA, HEADS_LOCAL * HEAD_DIM], pl.INT8, pl.NZ],
    qr_i8_matmul: pl.Tensor[[QPROJ_T_PAD, Q_LORA], pl.INT8],
    q_proj_i32: pl.Tensor[[QPROJ_T_PAD, HEADS_LOCAL * HEAD_DIM], pl.INT32],
    tile_rows: pl.Scalar[pl.INDEX],
    qproj_dep: pl.Scalar[pl.TASK_ID],
):
    """Project one bounded Q tile and expose its cube task ID."""
    qproj_t_matmul = ((tile_rows + QPROJ_TAIL_M_TILE - 1) // QPROJ_TAIL_M_TILE) * QPROJ_TAIL_M_TILE
    qproj_full_rows = (tile_rows // QPROJ_M_TILE) * QPROJ_M_TILE
    with pl.spmd(
        QPROJ_TP8_WORKERS,
        name_hint="qproj_matmul", allow_early_resolve=True,
        deps=[qproj_dep],
    ) as qproj_tid:
        # Weight reads bypass L2.
        pl.set_cache_policy(wq_b, pl.CachePolicy.BYPASS)
        qproj_worker = pl.tile.get_block_idx()
        for qproj_n_idx in pl.range(
            qproj_worker,
            (HEADS_LOCAL * HEAD_DIM) // QPROJ_MM_N_TILE,
            QPROJ_TP8_WORKERS,
        ):
            w_col0 = qproj_n_idx * QPROJ_MM_N_TILE
            wq_full = wq_b[0:Q_LORA, w_col0 : w_col0 + QPROJ_MM_N_TILE]
            for t0 in pl.range(0, qproj_full_rows, QPROJ_M_TILE):
                qr_full = qr_i8_matmul[t0 : t0 + QPROJ_M_TILE, 0:Q_LORA]
                col_acc = pl.matmul(qr_full, wq_full, out_dtype=pl.INT32)
                q_proj_i32[t0 : t0 + QPROJ_M_TILE, w_col0 : w_col0 + QPROJ_MM_N_TILE] = col_acc

            tail_w_col0 = w_col0
            for tail_t0 in pl.range(qproj_full_rows, qproj_t_matmul, QPROJ_TAIL_M_TILE):
                qproj_tail_rows = pl.min(QPROJ_TAIL_M_TILE, tile_rows - tail_t0)
                qr_i8_tail = pl.slice(
                    qr_i8_matmul,
                    [QPROJ_TAIL_M_TILE, Q_LORA],
                    [tail_t0, 0],
                    valid_shape=[qproj_tail_rows, Q_LORA],
                )
                tail_acc = pl.matmul(qr_i8_tail, wq_full, out_dtype=pl.INT32)
                q_proj_i32[
                    tail_t0 : tail_t0 + QPROJ_TAIL_M_TILE,
                    tail_w_col0 : tail_w_col0 + QPROJ_MM_N_TILE,
                ] = tail_acc
    return qproj_tid


@pl.jit.inline(auto_scope=False)
def q_proj_q_dequant_tp8(
    wq_b_scale: pl.Tensor[[HEADS_LOCAL * HEAD_DIM], pl.FP32],
    rope_cos_il: pl.Tensor[[QKV_PROJ_ROPE_T_DYN, ROPE_DIM], pl.FP32],
    rope_sin_signed: pl.Tensor[[QKV_PROJ_ROPE_T_DYN, ROPE_DIM], pl.FP32],
    q: pl.Tensor[[QKV_PROJ_ROPE_T_DYN, HEADS_LOCAL, HEAD_DIM], pl.BF16],
    qr_scale_pad_store: pl.Tensor[[QPROJ_T_PAD, 1], pl.FP32],
    q_proj_i32: pl.Tensor[[QPROJ_T_PAD, HEADS_LOCAL * HEAD_DIM], pl.INT32],
    tile_base: pl.Scalar[pl.INDEX],
    tile_rows: pl.Scalar[pl.INDEX],
):
    """Dequantize, normalize, and rotate the five live owner-zero rows."""
    t_dim = pl.tensor.dim(q, 0)
    q_flat = pl.reshape(q, [t_dim, HEADS_LOCAL * HEAD_DIM])
    for dq_worker in pl.spmd(
        Q_DEQUANT_WORKERS,
        name_hint="qproj_dequant_rms_nope_rope",
        allow_early_resolve=True,
    ):
        dq_head_tile = Q_ROPE_H_TILE
        if (
            tile_rows >= Q_DEQUANT_WORKERS * Q_ROPE_T_TILE
            and tile_rows % (Q_DEQUANT_WORKERS * Q_ROPE_T_TILE) == 0
        ):
            dq_head_tile = HEADS_LOCAL
        for dq_work in pl.range(
            dq_worker,
            ((tile_rows + Q_ROPE_T_TILE - 1) // Q_ROPE_T_TILE) * (HEADS_LOCAL // dq_head_tile),
            Q_DEQUANT_WORKERS,
        ):
            hg = (dq_work % (HEADS_LOCAL // dq_head_tile)) * dq_head_tile
            tg = (dq_work // (HEADS_LOCAL // dq_head_tile)) * Q_ROPE_T_TILE
            out_tg = tile_base + tg
            valid_tail_rows = tile_rows - tg
            # q_proj and its dequant scale are padded to the cube boundary.
            # Keep the math on a static eight-row tile and crop public stores.
            qr_scale_dq_tail = pl.load(
                qr_scale_pad_store,
                [tg, 0],
                [Q_ROPE_T_TILE, 1],
                target_memory=pl.MemorySpace.Vec,
            )
            q_cos_il_tail = pl.load(
                rope_cos_il,
                [out_tg, 0],
                [Q_ROPE_T_TILE, ROPE_DIM],
                valid_shape=[valid_tail_rows, ROPE_DIM],
                target_memory=pl.MemorySpace.Vec,
            )
            q_sin_signed_tail = pl.load(
                rope_sin_signed,
                [out_tg, 0],
                [Q_ROPE_T_TILE, ROPE_DIM],
                valid_shape=[valid_tail_rows, ROPE_DIM],
                target_memory=pl.MemorySpace.Vec,
            )
            q_col = pl.col_expand_mul(
                pl.tile.full([Q_ROPE_T_TILE, ROPE_DIM], dtype=pl.FP32, value=1.0),
                pl.cast(pl.tile.arange(0, [1, ROPE_DIM], dtype=pl.INT32), target_type=pl.FP32),
            )
            q_dup_f = pl.cast(pl.cast(pl.mul(q_col, 0.5), target_type=pl.INT32, mode="trunc"), pl.FP32)
            q_lane = pl.sub(q_col, pl.mul(q_dup_f, 2.0))
            q_swap_f = pl.sub(pl.add(q_col, 1.0), pl.mul(q_lane, 2.0))
            # Row-major flattening offsets stay in fp32: col-expand is defined
            # for half / float only.
            q_row_seed = pl.mul(
                pl.cast(pl.tile.arange(0, [1, Q_ROPE_T_TILE], dtype=pl.INT32), target_type=pl.FP32),
                ROPE_DIM_SCALE,
            )
            q_row_grid = pl.col_expand_mul(
                pl.tile.full([ROPE_DIM, Q_ROPE_T_TILE], dtype=pl.FP32, value=1.0),
                q_row_seed,
            )
            q_row_offset = pl.transpose(q_row_grid, axis1=0, axis2=1)
            q_swap_idx_tail = pl.cast(pl.add(q_swap_f, q_row_offset), target_type=pl.INT32)
            q_head_reduce_tmp = pl.create_tile(
                [Q_ROPE_T_TILE, HEAD_DIM],
                dtype=pl.FP32,
                target_memory=pl.MemorySpace.Vec,
            )
            q_gather_tmp = pl.create_tile(
                [Q_ROPE_T_TILE, ROPE_DIM],
                dtype=pl.INT32,
                target_memory=pl.MemorySpace.Vec,
            )
            for h_inner_tail in pl.range(dq_head_tile):
                h_tail = hg + h_inner_tail
                h0_tail = h_tail * HEAD_DIM
                q_head_acc_tail = pl.load(
                    q_proj_i32,
                    [tg, h0_tail],
                    [Q_ROPE_T_TILE, HEAD_DIM],
                    target_memory=pl.MemorySpace.Vec,
                )
                q_head_scale_input_tail = pl.load(
                    wq_b_scale,
                    [h0_tail],
                    [HEAD_DIM],
                    target_memory=pl.MemorySpace.Vec,
                )
                q_head_scale_tail = pl.reshape(q_head_scale_input_tail, [1, HEAD_DIM])
                q_head_acc_fp32_tail = pl.cast(q_head_acc_tail, target_type=pl.FP32, mode="none")
                q_head_row_scaled_tail = pl.row_expand_mul(q_head_acc_fp32_tail, qr_scale_dq_tail)
                q_head_dq_tail = pl.col_expand_mul(q_head_row_scaled_tail, q_head_scale_tail)

                q_head_sq_tail = pl.mul(q_head_dq_tail, q_head_dq_tail)
                q_head_sq_sum_tail = pl.row_sum(q_head_sq_tail, q_head_reduce_tmp)
                q_head_inv_rms_tail = pl.recip(
                    pl.sqrt(pl.add(pl.mul(q_head_sq_sum_tail, 1.0 / HEAD_DIM), EPS)),
                )

                q_nope_normed_tail = pl.row_expand_mul(q_head_dq_tail[:, 0:NOPE_DIM], q_head_inv_rms_tail)
                q_nope_bf16_tail = pl.cast(q_nope_normed_tail, target_type=pl.BF16, mode="rint")
                q_nope_valid = pl.set_validshape(q_nope_bf16_tail, valid_tail_rows, NOPE_DIM)
                pl.store(q_nope_valid, [out_tg, h0_tail], q_flat)

                q_rope_chunk_raw_tail = q_head_dq_tail[:, NOPE_DIM:HEAD_DIM]
                q_rope_chunk_tail = pl.row_expand_mul(q_rope_chunk_raw_tail, q_head_inv_rms_tail)
                q_rope_swapped_tail = pl.tile.gather(q_rope_chunk_tail, q_swap_idx_tail, q_gather_tmp)
                q_rope_base_tail = pl.mul(q_rope_chunk_tail, q_cos_il_tail)
                q_rope_delta_tail = pl.mul(q_rope_swapped_tail, q_sin_signed_tail)
                q_rope_rot_tail = pl.add(q_rope_base_tail, q_rope_delta_tail)
                q_rope_bf16_tail = pl.cast(q_rope_rot_tail, target_type=pl.BF16, mode="rint")
                q_rope_valid = pl.set_validshape(q_rope_bf16_tail, valid_tail_rows, ROPE_DIM)
                pl.store(q_rope_valid, [out_tg, h0_tail + NOPE_DIM], q_flat)
    return q


@pl.jit.inline
def local_attention(
    q: pl.Tensor[[T,H,SWA_HEAD_DIM],pl.BF16],
    visible_kv: pl.Tensor[[B*INDEX_WIDTH,SWA_HEAD_DIM],pl.BF16],
    sparse_bias: pl.Tensor[[B,INDEX_WIDTH],pl.FP32],
    swa_lens: pl.Tensor[[B],pl.INT32],
    attn_sink: pl.Tensor[[H],pl.FP32],
    rope_cos_il: pl.Tensor[[T,SWA_ROPE_DIM],pl.FP32],
    rope_sin_signed: pl.Tensor[[T,SWA_ROPE_DIM],pl.FP32],
    rope_swap_idx: pl.Tensor[[T,SWA_ROPE_DIM],pl.INT32],
    o_packed_heads: pl.Out[pl.Tensor[[O_GROUPS*LOCAL_T_PAD*HEADS_PER_GROUP,SWA_HEAD_DIM],pl.BF16]],
):
    q_flat = pl.reshape(q, [T * H, SWA_HEAD_DIM])
    # Save online-softmax state for the fused publish phase after QK/PV.
    sparse_mi = pl.create_tensor([T * H, 1], dtype=pl.FP32)
    sparse_li = pl.create_tensor([T * H, 1], dtype=pl.FP32)
    sparse_oi = pl.create_tensor([T * H, SWA_HEAD_DIM], dtype=pl.FP32)
    attn_sink_col = pl.reshape(attn_sink, [H, 1])
    o_packed_flat = pl.reshape(
        o_packed_heads,
        [O_GROUPS * LOCAL_T_PAD * HEADS_PER_GROUP, SWA_HEAD_DIM],
    )
    transfer_slots = NUM_QK_CORES * QK_TRANSFER_SLOTS
    transfer_heads = transfer_slots * H
    score_transfer = pl.create_tensor([transfer_heads, ATTN_K_TILE], dtype=pl.FP32)
    probability_transfer = pl.create_tensor([transfer_heads, ATTN_K_TILE], dtype=pl.BF16)
    pv_transfer = pl.create_tensor([transfer_heads, SWA_HEAD_DIM], dtype=pl.FP32)
    mi_transfer = pl.create_tensor([transfer_heads, 1], dtype=pl.FP32)
    li_transfer = pl.create_tensor([transfer_heads, 1], dtype=pl.FP32)
    ffts_workspace = pl.create_tensor([256], dtype=pl.INT64)
    with pl.spmd(NUM_QK_CORES, name_hint="dspark_qk_pv", allow_early_resolve=True) as qk_tid:
        qk_core = pl.tile.get_block_idx()
        pl.system.set_ffts(ffts_workspace)
        for qk_t in pl.range(qk_core, T, NUM_QK_CORES):
            qk_b = qk_t // S
            qk_q = pl.load(
                q_flat,
                [qk_t * H, 0],
                [H, SWA_HEAD_DIM],
                target_memory=pl.MemorySpace.Mat,
            )
            for qk_tick in pl.range(SPARSE_BLOCKS + QK_PRE_LAUNCH):
                if qk_tick < SPARSE_BLOCKS:
                    qk_sb = qk_tick
                    if qk_sb * ATTN_K_TILE < pl.read(swa_lens, [qk_b]):
                        qk_slot = qk_core * QK_TRANSFER_SLOTS + qk_sb % QK_TRANSFER_SLOTS
                        qk_kv_row = qk_b * INDEX_WIDTH + qk_sb * ATTN_K_TILE
                        qk_transfer_row = qk_slot * H
                        qk_kv = pl.load(
                            visible_kv,
                            [qk_kv_row, 0],
                            [ATTN_K_TILE, SWA_HEAD_DIM],
                            target_memory=pl.MemorySpace.Mat,
                        )
                        qk_scores = pl.matmul(qk_q, pl.tile.transpose_view(qk_kv), out_dtype=pl.FP32)
                        pl.store(qk_scores, [qk_transfer_row, 0], score_transfer)
                        pl.system.sync_set(
                            QK_SCORE_READY_EVENT,
                            pipe=pl.PipeType.FIX,
                            ffts_mode=2,
                            core_type=pl.KernelType.AIC,
                        )
                if qk_tick >= QK_PRE_LAUNCH:
                    pv_sb = qk_tick - QK_PRE_LAUNCH
                    if pv_sb * ATTN_K_TILE < pl.read(swa_lens, [qk_b]):
                        pv_slot = qk_core * QK_TRANSFER_SLOTS + pv_sb % QK_TRANSFER_SLOTS
                        pv_kv_row = qk_b * INDEX_WIDTH + pv_sb * ATTN_K_TILE
                        pv_transfer_row = pv_slot * H
                        pl.system.sync_wait(
                            QK_PROB_READY_EVENT, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC
                        )
                        pv_probability = pl.load(
                            probability_transfer,
                            [pv_transfer_row, 0],
                            [H, ATTN_K_TILE],
                            target_memory=pl.MemorySpace.Mat,
                        )
                        pv_kv = pl.load(
                            visible_kv,
                            [pv_kv_row, 0],
                            [ATTN_K_TILE, SWA_HEAD_DIM],
                            target_memory=pl.MemorySpace.Mat,
                        )
                        pv_output = pl.matmul(pv_probability, pv_kv, out_dtype=pl.FP32)
                        pl.store(pv_output, [pv_transfer_row, 0], pv_transfer)
                        pl.system.sync_set(
                            QK_PV_READY_EVENT,
                            pipe=pl.PipeType.FIX,
                            ffts_mode=2,
                            core_type=pl.KernelType.AIC,
                        )

            for qk_aiv in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                pl.system.set_ffts(ffts_workspace)
                qk_lane_head = qk_aiv * (H // 2)
                qk_reduce_tmp = pl.create_tile(
                    [H // 2, ATTN_K_TILE], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
                )
                running_m = pl.load(
                    attn_sink_col, [qk_lane_head, 0], [H // 2, 1], target_memory=pl.MemorySpace.Vec
                )
                running_l = pl.tile.muls(running_m, 0.0)
                running_left = pl.tile.full([H // 2, SWA_HEAD_DIM // 2], dtype=pl.FP32, value=0.0)
                running_right = pl.tile.full([H // 2, SWA_HEAD_DIM // 2], dtype=pl.FP32, value=0.0)
                for qk_tick, (m_iter, l_iter, left_iter, right_iter) in pl.range(
                    SPARSE_BLOCKS + QK_PRE_LAUNCH,
                    init_values=(running_m, running_l, running_left, running_right),
                ):
                    if qk_tick < SPARSE_BLOCKS:
                        qk_sb = qk_tick
                        if qk_sb * ATTN_K_TILE < pl.read(swa_lens, [qk_b]):
                            qk_slot = qk_core * QK_TRANSFER_SLOTS + qk_sb % QK_TRANSFER_SLOTS
                            qk_transfer_row = qk_slot * H
                            qk_s0 = qk_sb * ATTN_K_TILE
                            pl.system.sync_wait(
                                QK_SCORE_READY_EVENT, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV
                            )
                            qk_scores_half = pl.load(
                                score_transfer,
                                [qk_transfer_row + qk_lane_head, 0],
                                [H // 2, ATTN_K_TILE],
                                target_memory=pl.MemorySpace.Vec,
                            )
                            qk_bias = pl.load(
                                sparse_bias,
                                [qk_b, qk_s0],
                                [1, ATTN_K_TILE],
                                target_memory=pl.MemorySpace.Vec,
                            )
                            qk_scaled = pl.mul(qk_scores_half, SOFTMAX_SCALE)
                            qk_masked = pl.col_expand_add(qk_scaled, qk_bias)
                            qk_mi = pl.row_max(qk_masked, qk_reduce_tmp)
                            qk_exp = pl.exp(pl.row_expand_sub(qk_masked, qk_mi))
                            qk_li = pl.row_sum(qk_exp, qk_reduce_tmp)
                            qk_probability = pl.cast(qk_exp, target_type=pl.BF16, mode="rint")
                            pl.store(
                                qk_probability, [qk_transfer_row + qk_lane_head, 0], probability_transfer
                            )
                            pl.store(qk_mi, [qk_transfer_row + qk_lane_head, 0], mi_transfer)
                            pl.store(qk_li, [qk_transfer_row + qk_lane_head, 0], li_transfer)
                            pl.system.sync_set(
                                QK_PROB_READY_EVENT,
                                pipe=pl.PipeType.MTE3,
                                ffts_mode=2,
                                core_type=pl.KernelType.AIV,
                            )
                    if qk_tick >= QK_PRE_LAUNCH:
                        pv_sb = qk_tick - QK_PRE_LAUNCH
                        if pv_sb * ATTN_K_TILE < pl.read(swa_lens, [qk_b]):
                            pv_slot = qk_core * QK_TRANSFER_SLOTS + pv_sb % QK_TRANSFER_SLOTS
                            pv_transfer_row = pv_slot * H
                            pl.system.sync_wait(
                                QK_PV_READY_EVENT, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV
                            )
                            pv_m = pl.load(
                                mi_transfer,
                                [pv_transfer_row + qk_lane_head, 0],
                                [H // 2, 1],
                                target_memory=pl.MemorySpace.Vec,
                            )
                            pv_l = pl.load(
                                li_transfer,
                                [pv_transfer_row + qk_lane_head, 0],
                                [H // 2, 1],
                                target_memory=pl.MemorySpace.Vec,
                            )
                            next_m = pl.maximum(m_iter, pv_m)
                            alpha = pl.exp(pl.sub(m_iter, next_m))
                            beta = pl.exp(pl.sub(pv_m, next_m))
                            next_l = pl.add(pl.mul(alpha, l_iter), pl.mul(beta, pv_l))
                            pv_left = pl.load(
                                pv_transfer,
                                [pv_transfer_row + qk_lane_head, 0],
                                [H // 2, SWA_HEAD_DIM // 2],
                                target_memory=pl.MemorySpace.Vec,
                            )
                            next_left = pl.add(
                                pl.row_expand_mul(left_iter, alpha), pl.row_expand_mul(pv_left, beta)
                            )
                            pv_right = pl.load(
                                pv_transfer,
                                [pv_transfer_row + qk_lane_head, SWA_HEAD_DIM // 2],
                                [H // 2, SWA_HEAD_DIM // 2],
                                target_memory=pl.MemorySpace.Vec,
                            )
                            next_right = pl.add(
                                pl.row_expand_mul(right_iter, alpha), pl.row_expand_mul(pv_right, beta)
                            )
                            m_valid, l_valid, left_valid, right_valid = pl.yield_(
                                next_m, next_l, next_left, next_right
                            )
                        else:
                            m_valid, l_valid, left_valid, right_valid = pl.yield_(
                                m_iter, l_iter, left_iter, right_iter
                            )
                        m_after, l_after, left_after, right_after = pl.yield_(
                            m_valid, l_valid, left_valid, right_valid
                        )
                    else:
                        m_after, l_after, left_after, right_after = pl.yield_(
                            m_iter, l_iter, left_iter, right_iter
                        )
                    running_m, running_l, running_left, running_right = pl.yield_(
                        m_after, l_after, left_after, right_after
                    )
                qk_output_row = qk_t * H + qk_lane_head
                pl.store(running_m, [qk_output_row, 0], sparse_mi)
                pl.store(running_l, [qk_output_row, 0], sparse_li)
                pl.store(running_left, [qk_output_row, 0], sparse_oi)
                pl.store(running_right, [qk_output_row, SWA_HEAD_DIM // 2], sparse_oi)

        # Publish this core's completed query rows without launching another task.
        for merge_aiv in pl.split_aiv(2, mode=pl.SplitMode.NONE):
            merge_lane_head0 = merge_aiv * (H // 2)
            merge_swap_col = pl.load(rope_swap_idx, [0, 0], [1, SWA_ROPE_DIM])
            merge_swap_offset = pl.add(pl.cast(merge_swap_col, target_type=pl.FP32), SWA_NOPE_DIM)
            merge_swap_grid = pl.col_expand_add(
                pl.tile.full([H_TILE, SWA_ROPE_DIM], dtype=pl.FP32, value=0.0),
                merge_swap_offset,
            )
            merge_row_ids = pl.tile.arange(0, [1, H_TILE], dtype=pl.INT32)
            merge_row_offsets = pl.reshape(
                pl.mul(pl.cast(merge_row_ids, target_type=pl.FP32), SWA_HEAD_DIM),
                [H_TILE, 1],
            )
            merge_swap_flat = pl.row_expand_add(merge_swap_grid, merge_row_offsets)
            merge_swap_indices = pl.cast(merge_swap_flat, target_type=pl.INT32)
            merge_gather_tmp = pl.create_tile([H_TILE, SWA_ROPE_DIM], dtype=pl.INT32)
            for merge_t in pl.range(qk_core, T, NUM_QK_CORES):
                merge_cos = pl.load(rope_cos_il, [merge_t, 0], [1, SWA_ROPE_DIM])
                merge_sin = pl.load(rope_sin_signed, [merge_t, 0], [1, SWA_ROPE_DIM])
                for merge_tile in pl.unroll((H // 2) // H_TILE):
                    merge_lane_head = merge_tile * H_TILE
                    merge_head0 = merge_lane_head0 + merge_lane_head
                    merge_partial_row0 = merge_t * H + merge_head0
                    merge_m = pl.load(sparse_mi, [merge_partial_row0, 0], [H_TILE, 1])
                    merge_l = pl.load(sparse_li, [merge_partial_row0, 0], [H_TILE, 1])
                    merge_out = pl.load(sparse_oi, [merge_partial_row0, 0], [H_TILE, SWA_HEAD_DIM])
                    merge_sink = pl.load(attn_sink_col, [merge_head0, 0], [H_TILE, 1])
                    merge_sink_exp = pl.exp(pl.sub(merge_sink, merge_m))
                    merge_denom = pl.add(merge_l, merge_sink_exp)
                    merge_normed = pl.row_expand_div(merge_out, merge_denom)
                    merge_normed_bf16 = pl.cast(merge_normed, target_type=pl.BF16, mode="rint")
                    merge_nope = merge_normed_bf16[:, 0:SWA_NOPE_DIM]
                    merge_rope = merge_normed[:, SWA_NOPE_DIM:SWA_HEAD_DIM]
                    merge_swapped = pl.tile.gather(
                        merge_normed,
                        merge_swap_indices,
                        merge_gather_tmp,
                    )
                    inverse_cos = pl.col_expand_mul(merge_rope, merge_cos)
                    inverse_sin = pl.col_expand_mul(merge_swapped, merge_sin)
                    inverse_rope = pl.sub(inverse_cos, inverse_sin)
                    inverse_rope_bf16 = pl.cast(inverse_rope, target_type=pl.BF16, mode="rint")

                    for merge_group in pl.unroll(H_TILE // HEADS_PER_GROUP):
                        group = merge_head0 // HEADS_PER_GROUP + merge_group
                        group_head = merge_group * HEADS_PER_GROUP
                        packed_row = (group * LOCAL_T_PAD + merge_t) * HEADS_PER_GROUP
                        packed_nope = pl.slice(
                            merge_nope,
                            [HEADS_PER_GROUP, SWA_NOPE_DIM],
                            [group_head, 0],
                        )
                        packed_rope = pl.slice(
                            inverse_rope_bf16,
                            [HEADS_PER_GROUP, SWA_ROPE_DIM],
                            [group_head, 0],
                        )
                        pl.store(packed_nope, [packed_row, 0], o_packed_flat)
                        pl.store(packed_rope, [packed_row, SWA_NOPE_DIM], o_packed_flat)

    return o_packed_heads


@pl.jit.inline(auto_scope=False)
def local_o_group(
    packed_heads: pl.Tensor[[T,OPROJ_HIDDEN],pl.BF16],
    wo_a: pl.Tensor[[O_LORA,OPROJ_HIDDEN],pl.BF16,pl.NZ],
    wo_b: pl.Tensor[[OPROJ_HIDDEN,O_LORA],pl.INT8,pl.NZ],
    output: pl.Out[pl.Tensor[[T,OPROJ_HIDDEN],pl.FP32]],
    input_ready: pl.Scalar[pl.TASK_ID],
) -> pl.Scalar[pl.TASK_ID]:
    """Produce FP32 scaled INT32 products before the common channel multiplier."""
    activation=pl.create_tensor([M_TILE,O_LORA],dtype=pl.FP32)
    with pl.spmd(O_LORA//A_N,name_hint="draft_tp8_o_group_a", allow_early_resolve=True,deps=[input_ready]) as a_done:
        first_col=pl.tile.get_block_idx()*A_N
        pl.set_cache_policy(wo_a,pl.CachePolicy.BYPASS)
        first_dot=pl.create_tensor([M_TILE,A_N],dtype=pl.FP32)
        for first_k0 in pl.pipeline(0,OPROJ_HIDDEN,K,stage=2):
            first_x=pl.slice(packed_heads,[M_TILE,K],[0,first_k0],valid_shape=[T,K])
            first_w=wo_a[first_col:first_col+A_N,first_k0:first_k0+K]
            first_dot=pl.matmul_acc(first_dot,first_x,first_w,b_trans=True,init_cond=first_k0==0)
        activation[0:M_TILE,first_col:first_col+A_N]=first_dot
    q8=pl.create_tensor([M_TILE,O_LORA],dtype=pl.INT8)
    scale=pl.create_tensor([1,Q_ROWS],dtype=pl.FP32)
    with pl.at(level=pl.Level.CORE_GROUP,name_hint="draft_tp8_o_group_quant", allow_early_resolve=True,deps=[a_done]) as q_done:
        quant_x=pl.load(activation,[0,0],[Q_ROWS,O_LORA],valid_shape=[T,O_LORA])
        masked=pl.fillpad(quant_x,pad_value=pl.PadValue.zero)
        maximum_tmp=pl.create_tile([Q_ROWS,O_LORA],dtype=pl.FP32)
        absmax=pl.reshape(pl.row_max(pl.abs(masked),maximum_tmp),[1,Q_ROWS])
        safe=pl.maximum(pl.tile.full([1,Q_ROWS],dtype=pl.FP32,value=1e-4),absmax)
        qscale=pl.div(pl.tile.full([1,Q_ROWS],dtype=pl.FP32,value=127.0),safe)
        pl.store(pl.recip(qscale),[0,0],scale)
        y=pl.row_expand_mul(masked,pl.reshape(qscale,[Q_ROWS,1]))
        y32=pl.cast(y,target_type=pl.INT32,mode="rint")
        y16=pl.cast(y32,target_type=pl.FP16,mode="round")
        y8=pl.cast(y16,target_type=pl.INT8,mode="trunc")
        pl.store(pl.set_validshape(y8,T,O_LORA),[0,0],q8)

    partial=pl.create_tensor([M_TILE,OPROJ_HIDDEN],dtype=pl.INT32)
    with pl.spmd(OPROJ_HIDDEN//B_N,name_hint="draft_tp8_o_group_b", allow_early_resolve=True,deps=[q_done]) as b_done:
        second_col=pl.tile.get_block_idx()*B_N
        pl.set_cache_policy(wo_b,pl.CachePolicy.BYPASS)
        second_dot=pl.create_tensor([M_TILE,B_N],dtype=pl.INT32)
        for second_k0 in pl.pipeline(0,O_LORA,K,stage=2):
            second_x=pl.slice(q8,[M_TILE,K],[0,second_k0],valid_shape=[T,K])
            second_w=wo_b[second_col:second_col+B_N,second_k0:second_k0+K]
            second_dot=pl.matmul_acc(second_dot,second_x,second_w,b_trans=True,init_cond=second_k0==0)
        partial[0:M_TILE,second_col:second_col+B_N]=second_dot

    with pl.spmd(OPROJ_HIDDEN//512,name_hint="draft_tp8_o_group_dequant", allow_early_resolve=True,deps=[b_done]) as done:
        dequant_col=pl.tile.get_block_idx()*512
        act=pl.reshape(pl.load(scale,[0,0],[1,Q_ROWS]),[Q_ROWS,1])
        inner=pl.load(partial,[0,dequant_col],[Q_ROWS,512])
        result=pl.row_expand_mul(pl.cast(inner,target_type=pl.FP32,mode="none"),act)
        pl.store(pl.set_validshape(result,T,512),[0,dequant_col],output)
    return done


@pl.jit.inline(auto_scope=False)
def gather_and_round_pairs(
    projected: pl.Tensor[[LIVE_ROWS,OPROJ_HIDDEN],pl.FP32],
    common_weight_scale: pl.Tensor[[OPROJ_HIDDEN],pl.FP32],
    combined: pl.Out[pl.Tensor[[LIVE_ROWS,OPROJ_HIDDEN],pl.BF16]],
    window: pld.DistributedTensor[[2*LANE_ROWS,OPROJ_HIDDEN],pl.FP32],
    signals: pld.DistributedTensor[[GROUPS,32],pl.INT32],
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    producer: pl.Scalar[pl.TASK_ID],
) -> pl.Scalar[pl.TASK_ID]:
    """Transfer unrounded output groups; round each original pair before folding.

    All eight inputs refer to the same five real B=1 draft tokens, in the
    original query order. The caller must keep the shared scale and previous
    lane's real retirement dependency. Epochs are positive and monotone here.
    """
    lane = pl.cast((epoch % 2) * LANE_ROWS,pl.INDEX)
    counter_lane=(epoch-1)%2
    expected=pl.cast(8*((epoch+1)//2),pl.INT32)
    with pl.spmd(GROUPS,name_hint="draft_tp8_publish_o_group_fused", allow_early_resolve=True,deps=[producer]) as done:
        peer = pl.tile.get_block_idx()
        pld.tensor.put(dst=window,peer=peer,src=projected,
                       dst_offsets=[lane+rank*LIVE_ROWS,0],src_offsets=[0,0],
                       shape=[LIVE_ROWS,OPROJ_HIDDEN],chunk_rows=LIVE_ROWS,chunk_cols=OPROJ_HIDDEN)
        pld.system.notify(target=signals,peer=peer,offsets=[counter_lane,0],
                          value=1,op=pld.NotifyOp.AtomicAdd)
        pld.system.wait(signal=signals,offsets=[counter_lane,0],expected=expected,cmp=pld.WaitCmp.Ge)
        col = peer * (OPROJ_HIDDEN // GROUPS)
        weight_scale = pl.load(common_weight_scale,[col],[(OPROJ_HIDDEN // GROUPS)])
        scale = pl.reshape(weight_scale,[1,(OPROJ_HIDDEN // GROUPS)])
        a = pl.load(window,[lane,col],[LIVE_ROWS,(OPROJ_HIDDEN // GROUPS)])
        b = pl.load(window,[lane+LIVE_ROWS,col],[LIVE_ROWS,(OPROJ_HIDDEN // GROUPS)])
        zero = pl.tile.full([LIVE_ROWS,(OPROJ_HIDDEN // GROUPS)],dtype=pl.FP32,value=0.0)
        p0 = pl.col_expand_mul(pl.add(pl.add(zero,a),b),scale)
        accum = pl.cast(pl.cast(p0,target_type=pl.BF16,mode="rint"),target_type=pl.FP32,mode="none")
        for pair in pl.range(1,PAIR_COUNT):
            first = lane + 2*pair*LIVE_ROWS
            left = pl.load(window,[first,col],[LIVE_ROWS,(OPROJ_HIDDEN // GROUPS)])
            right = pl.load(window,[first+LIVE_ROWS,col],[LIVE_ROWS,(OPROJ_HIDDEN // GROUPS)])
            pair_fp32 = pl.col_expand_mul(pl.add(pl.add(zero,left),right),scale)
            pair_bf16 = pl.cast(pair_fp32,target_type=pl.BF16,mode="rint")
            accum = pl.add(accum,pl.cast(pair_bf16,target_type=pl.FP32,mode="none"))
        pl.store(pl.cast(accum,target_type=pl.BF16,mode="rint"),[0,col],combined)
    return done
