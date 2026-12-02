# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Decode sparse attention for SWA, CSA, and HCA."""

if __package__:
    from .o_proj_tp import MM_T_TILE as OP_GROUPED_M_TILE, QUANT_TOKEN_TILE, o_proj_grouped
else:
    from o_proj_tp import MM_T_TILE as OP_GROUPED_M_TILE, QUANT_TOKEN_TILE, o_proj_grouped

import pypto.language as pl
import pypto.language.distributed as pld


if __package__:
    from .decode_shapes import DECODE_CONFIG as M
    from .config import INT8_SCALE_MAX, INT8_AMAX_EPS
else:
    from decode_shapes import DECODE_CONFIG as M
    from config import INT8_SCALE_MAX, INT8_AMAX_EPS
if __package__:
    from .decode_shapes import BLOCK_SIZE, DECODE_BATCH, DECODE_ORI_BLOCK_NUM, DECODE_SEQ, KV_ORI_MAX_BLOCKS, TP
else:
    from decode_shapes import BLOCK_SIZE, DECODE_BATCH, DECODE_ORI_BLOCK_NUM, DECODE_SEQ, KV_ORI_MAX_BLOCKS, TP


# Dynamic shape variables.
ORI_BLOCK_NUM_DYN = pl.dynamic('LOWLAT_TARGET_ORI_BLOCK_NUM_DYN')

# model config
B = DECODE_BATCH
S = DECODE_SEQ
T = B * S
D = M.hidden_size
H = M.num_attention_heads
HEAD_DIM = M.head_dim
ROPE_DIM = M.qk_rope_head_dim
HALF_ROPE = ROPE_DIM // 2
NOPE_DIM = M.nope_head_dim
WIN = M.sliding_window
MAX_SEQ_LEN = M.max_position_embeddings
SOFTMAX_SCALE = M.softmax_scale
O_LORA = M.o_lora_rank
O_GROUPS = M.o_groups
HEADS_PER_GROUP = H // O_GROUPS
# Attention is sharded on the head axis: card `my_rank` computes group
# `my_rank`'s heads only, which are exactly the o_packed rows its own
# o_proj shard consumes. No collective is added -- o_proj_tp already
# all-reduces after the projection.
SWA_H_LOCAL = HEADS_PER_GROUP
O_GROUP_IN = HEADS_PER_GROUP * HEAD_DIM
NEG_INF = -1.0e20

# paged KV cache
ORI_MAX_BLOCKS = KV_ORI_MAX_BLOCKS
ORI_BLOCK_NUM = DECODE_ORI_BLOCK_NUM

# tiling
H_TILE = 8               # == H_LOCAL: one card's head slice is one tile
# TP8 verification splits its six tokens across two independent cohorts.
COHORT_COUNT = 2 if B == 1 and S == 6 and TP == O_GROUPS and HEADS_PER_GROUP == H_TILE else 1
SWA_QK_M_TILE = 8            # qk_pv real M rows == one card's heads
# The cube addresses Acc in 16x16 fractal boxes, so an 8-head slice has to
# occupy a 16-row box with 8 valid rows. That is the shard's tax: half of
# every qk/pv box is padding.
QK_M_BOX = 16
SWA_ATTN_K_TILE = 128
ROPE_TILE = 16
ROPE_INTERLEAVE_TILE = 2 * ROPE_TILE
A_K_TILE = 256           # proj_a cube K frag
PROJ_A_MM_N_TILE = 128   # proj_a cube N frag
MM_T_TILE = 16
T_PAD = ((T + MM_T_TILE - 1) // MM_T_TILE) * MM_T_TILE
B_K_TILE = 256           # proj_b_mm cube K frag
# proj_b_mm cube N frag; Acc = MM_T_TILE*N*4 = 128KB sits exactly on the a2a3 L0C wall.
PROJ_B_MM_N_TILE = 256
PROJ_B_ACT_N_TILE = 512  # proj_b_act vector N frag; keeps the O_GROUPS-way accumulate inside UB
PROJ_B_D_TILE = 512      # proj_b_mm D chunk per task; its N frags loop inside the task
PROJ_B_ACT_T_TILE = 8    # proj_b_act inner token tile for the O_GROUPS-way INT32->FP32 accumulate
PROJ_B_ACT_TASK_T_TILE = 8   # proj_b_act token block per task
SWA_TOPK = WIN               # SWA sparse-K width: sliding window only
SWA_SPARSE_BLOCKS = 1        # the SWA window fits one attention K tile
SWA_PADDED_TOPK = SWA_SPARSE_BLOCKS * SWA_ATTN_K_TILE

assert WIN == BLOCK_SIZE, "a window spans at most two paged blocks only while WIN == BLOCK_SIZE"
assert WIN == SWA_ATTN_K_TILE, f"SWA decode expects WIN ({WIN}) == ATTN_K_TILE ({SWA_ATTN_K_TILE})"


@pl.jit.inline
def prepare_swa_output_rope(
    freqs_cos: pl.Tensor[[T, ROPE_DIM], pl.BF16],
    freqs_sin: pl.Tensor[[T, ROPE_DIM], pl.BF16],
    rope_cos_il: pl.Out[pl.Tensor[[T, ROPE_DIM], pl.FP32]],
    rope_sin_signed: pl.Out[pl.Tensor[[T, ROPE_DIM], pl.FP32]],
    rope_swap_idx: pl.Out[pl.Tensor[[H_TILE, ROPE_DIM], pl.INT32]],
):
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="rope_cs", allow_early_resolve=True) as rope_tid:
        swap_ones = pl.full([H_TILE, ROPE_DIM], dtype=pl.FP32, value=1.0)
        swap_range_i32 = pl.arange(0, [1, ROPE_DIM], dtype=pl.INT32)
        swap_range = pl.cast(swap_range_i32, target_type=pl.FP32)
        swap_col = pl.col_expand_mul(swap_ones, swap_range)
        swap_half = pl.mul(swap_col, 0.5)
        swap_dup_i32 = pl.cast(swap_half, target_type=pl.INT32, mode="trunc")
        swap_dup_f = pl.cast(swap_dup_i32, target_type=pl.FP32)
        swap_lane = pl.sub(swap_col, pl.mul(swap_dup_f, 2.0))
        swap_next = pl.add(swap_col, 1.0)
        swap_stride = pl.mul(swap_lane, 2.0)
        swap_idx_f = pl.sub(swap_next, swap_stride)
        rope_swap_idx[:, :] = pl.cast(swap_idx_f, target_type=pl.INT32)

        cs_ones = pl.full([T, ROPE_INTERLEAVE_TILE], dtype=pl.FP32, value=1.0)
        cs_range_i32 = pl.arange(0, [1, ROPE_INTERLEAVE_TILE], dtype=pl.INT32)
        cs_range = pl.cast(cs_range_i32, target_type=pl.FP32)
        cs_col = pl.col_expand_mul(cs_ones, cs_range)
        cs_half = pl.mul(cs_col, 0.5)
        cs_dup_i32 = pl.cast(cs_half, target_type=pl.INT32, mode="trunc")
        cs_dup_f = pl.cast(cs_dup_i32, target_type=pl.FP32)
        cs_dup_idx = pl.cast(cs_dup_f, target_type=pl.INT32)
        cs_lane = pl.sub(cs_col, pl.mul(cs_dup_f, 2.0))
        cs_sign_base = pl.sub(pl.mul(cs_lane, 2.0), 1.0)
        cs_sign = pl.neg(cs_sign_base)
        for cp in pl.range(HALF_ROPE // ROPE_TILE):
            cp_r0 = cp * ROPE_TILE
            cp_c0 = 2 * cp_r0
            cs_cos = pl.cast(freqs_cos[0:T, cp_r0 : cp_r0 + ROPE_TILE], target_type=pl.FP32)
            cs_sin = pl.cast(freqs_sin[0:T, cp_r0 : cp_r0 + ROPE_TILE], target_type=pl.FP32)
            cs_cos_dup = pl.gather(cs_cos, dim=-1, index=cs_dup_idx)
            cs_sin_dup = pl.gather(cs_sin, dim=-1, index=cs_dup_idx)
            cs_sin_signed = pl.mul(cs_sin_dup, cs_sign)
            rope_cos_il[0:T, cp_c0 : cp_c0 + ROPE_INTERLEAVE_TILE] = cs_cos_dup
            rope_sin_signed[0:T, cp_c0 : cp_c0 + ROPE_INTERLEAVE_TILE] = cs_sin_signed


@pl.jit.inline
def sparse_attn_swa_packed(
    q: pl.Tensor[[T, H, HEAD_DIM], pl.BF16],
    ori_kv: pl.Tensor[[ORI_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    swa_indices: pl.Tensor[[T, WIN], pl.INT32],
    swa_lens: pl.Tensor[[T], pl.INT32],
    sparse_bias: pl.Tensor[[T, SWA_PADDED_TOPK], pl.FP32],
    attn_sink: pl.Tensor[[H], pl.FP32],
    freqs_cos: pl.Tensor[[T, ROPE_DIM], pl.BF16],
    freqs_sin: pl.Tensor[[T, ROPE_DIM], pl.BF16],
    o_packed: pl.Tensor[[O_GROUPS * T, O_GROUP_IN], pl.BF16],
    my_rank: pl.Scalar[pl.INT32],
    rope_cos_il: pl.Tensor[[T, ROPE_DIM], pl.FP32],
    rope_sin_signed: pl.Tensor[[T, ROPE_DIM], pl.FP32],
    rope_swap_idx: pl.Tensor[[H_TILE, ROPE_DIM], pl.INT32],
) -> pl.Scalar[pl.TASK_ID]:
    """Sparse decode attention over the sliding window, and inverse RoPE, up to the packed head output.

    Split out so the output projection can be swapped for the TP-by-group form
    without duplicating the attention body. Returns merge_norm's TaskId, which the
    projection depends on.
    """
    ori_block_num = pl.tensor.dim(ori_kv, 0)
    ori_kv_flat = pl.reshape(ori_kv, [ori_block_num * BLOCK_SIZE, HEAD_DIM])
    # SWA metadata already lowered each logical window row to a physical cache
    # slot. Current decode tokens must be inserted into ori_kv by the caller
    # before this function runs; there is no MTP overlay path here.

    # qk_pv writes per-tile (mi, li, oi) to GM; merge_norm reads them back. Not
    # fused on a2a3: the PV output (Acc) -> online rescale (Vec) needs an
    # unsupported tmov, and a [H_TILE, HEAD_DIM] carry overflows the Vec buffer.
    q_flat = pl.reshape(q, [T * H, HEAD_DIM])
    head_base = pl.cast(my_rank, pl.INDEX) * SWA_H_LOCAL
    # Each merge reads its own partials and publishes its own token rows.
    cohort_tokens = T // COHORT_COUNT
    qk_blocks = T // COHORT_COUNT
    merge_tids = pl.array.create(COHORT_COUNT, pl.TASK_ID)
    for cohort in pl.range(COHORT_COUNT):
        first_token = cohort * cohort_tokens
        first_packed_row = pl.cast(my_rank, pl.INDEX) * T + first_token
        packed_cohort = pl.slice(o_packed, [cohort_tokens, O_GROUP_IN], [first_packed_row, 0])
        cohort_heads = cohort_tokens * HEADS_PER_GROUP
        o_packed_heads = pl.reshape(packed_cohort, [cohort_heads, HEAD_DIM])
        partial_rows = cohort_tokens * QK_M_BOX * SWA_SPARSE_BLOCKS
        sparse_blk_mi = pl.create_tensor([partial_rows, 1], dtype=pl.FP32)
        sparse_blk_li = pl.create_tensor([partial_rows, 1], dtype=pl.FP32)
        sparse_blk_oi = pl.create_tensor([partial_rows, HEAD_DIM], dtype=pl.FP32)

        with pl.spmd(qk_blocks, name_hint="qk_pv", allow_early_resolve=True) as qk_tid:
            qk_local_t = pl.tile.get_block_idx()
            qk_t = first_token + qk_local_t
            qk_token_base = qk_local_t * QK_M_BOX * SWA_SPARSE_BLOCKS
            # A window is WIN consecutive positions and WIN == BLOCK_SIZE, so it is the
            # tail of block P plus the head of block P+1. Assemble both runs into ONE
            # contiguous L1 operand with two bulk DMAs: valid_shape carries the runtime
            # split without touching the tile's allocation, so the cube still sees a
            # single ATTN_K_TILE-column matmul and the KV never round-trips through GM.
            qk_raw0 = pl.read(swa_indices, [qk_t, 0])
            qk_slot0 = pl.max(qk_raw0, 0)
            qk_r = qk_slot0 % BLOCK_SIZE
            qk_head = WIN - qk_r
            qk_raw1 = pl.read(swa_indices, [qk_t, qk_head % WIN])
            qk_blk1 = pl.max(qk_raw1, 0)
            qk_len = pl.min(pl.max(pl.read(swa_lens, [qk_t]), 0), WIN)
            qk_kv = pl.create_l1([SWA_ATTN_K_TILE, HEAD_DIM], pl.BF16)
            qk_src0 = pl.cast(qk_slot0, pl.INDEX)
            qk_fast = pl.cast(0, pl.INT32)
            if qk_raw0 >= 0:
                if qk_len <= qk_head:
                    qk_fast = pl.cast(1, pl.INT32)
                else:
                    if qk_raw1 >= 0:
                        qk_fast = pl.cast(1, pl.INT32)
            if qk_fast == 1:
                qk_kv = pl.gather_row(
                    qk_kv, ori_kv_flat, [0, 0], [qk_src0, 0],
                    [SWA_ATTN_K_TILE, HEAD_DIM], valid_shape=[qk_head, HEAD_DIM],
                )
                if qk_r > 0:
                    qk_src1 = pl.cast(qk_blk1, pl.INDEX)
                    qk_kv = pl.gather_row(
                        qk_kv, ori_kv_flat, [qk_head, 0], [qk_src1, 0],
                        [SWA_ATTN_K_TILE, HEAD_DIM], valid_shape=[qk_r, HEAD_DIM],
                    )
                qk_tail = WIN - qk_len
                if qk_tail > 0:
                    # Fill the masked tail from an initialized visible row.
                    for qk_fill in pl.range(qk_tail):
                        qk_kv = pl.gather_row(qk_kv, ori_kv_flat, [qk_len + qk_fill, 0], [qk_src0, 0], [1, HEAD_DIM])
            else:
                # An unmapped page can occur inside the visible window. Gather the
                # mapped rows individually and use a finite query row for masked
                # positions so an unwritten cache row cannot introduce NaNs.
                qk_filler = pl.cast(qk_t * H + head_base, pl.INDEX)
                for qk_row in pl.range(WIN):
                    qk_index = pl.read(swa_indices, [qk_t, qk_row])
                    if qk_row < qk_len:
                        if qk_index >= 0:
                            qk_src = pl.cast(qk_index, pl.INDEX)
                            qk_kv = pl.gather_row(qk_kv, ori_kv_flat, [qk_row, 0], [qk_src, 0], [1, HEAD_DIM])
                        else:
                            qk_kv = pl.gather_row(qk_kv, q_flat, [qk_row, 0], [qk_filler, 0], [1, HEAD_DIM])
                    else:
                        qk_kv = pl.gather_row(qk_kv, q_flat, [qk_row, 0], [qk_filler, 0], [1, HEAD_DIM])
            for qk_sb in pl.unroll(SWA_SPARSE_BLOCKS):
                qk_s0 = qk_sb * SWA_ATTN_K_TILE
                qk_bias_row = sparse_bias[qk_t : qk_t + 1, qk_s0 : qk_s0 + SWA_ATTN_K_TILE]

                # One head batch per card now, so there is no second batch to reuse
                # the resident KV tile against.
                for qk_hb in pl.pipeline(SWA_H_LOCAL // SWA_QK_M_TILE, stage=2):
                    qk_h0 = qk_hb * SWA_QK_M_TILE
                    qk_head_row = qk_t * H + head_base + qk_h0
                    qk_q_tile = pl.slice(
                        q_flat, [QK_M_BOX, HEAD_DIM], [qk_head_row, 0], valid_shape=[SWA_QK_M_TILE, HEAD_DIM]
                    )
                    qk_raw = pl.matmul(qk_q_tile, qk_kv, b_trans=True, out_dtype=pl.FP32)
                    qk_scaled = pl.mul(qk_raw, SOFTMAX_SCALE)
                    qk_scores = pl.col_expand_add(qk_scaled, qk_bias_row)
                    qk_mi = pl.row_max(qk_scores)
                    # Invalid lanes (NEG_INF bias, zero kv rows) exp to ~0; all-invalid
                    # blocks die in the merge alpha/beta -- no mask multiply needed.
                    qk_exp = pl.exp(pl.row_expand_sub(qk_scores, qk_mi))
                    qk_li = pl.row_sum(qk_exp)
                    qk_exp_bf16 = pl.cast(qk_exp, target_type=pl.BF16, mode="rint")
                    qk_oi = pl.matmul(qk_exp_bf16, qk_kv, out_dtype=pl.FP32)
                    # One head tile per card, so the whole (valid) accumulator stores
                    # straight out -- slicing it to 8 rows would ask the cube for a
                    # partial 16x16 box, which has no address.
                    qk_row = qk_token_base + qk_sb * QK_M_BOX
                    sparse_blk_mi[qk_row : qk_row + QK_M_BOX, 0:1] = qk_mi
                    sparse_blk_li[qk_row : qk_row + QK_M_BOX, 0:1] = qk_li
                    sparse_blk_oi[qk_row : qk_row + QK_M_BOX, 0:HEAD_DIM] = qk_oi

        # One AIV per token/head tile writes the cohort's projection rows.
        merge_blocks = cohort_tokens * (SWA_H_LOCAL // H_TILE)
        with pl.spmd(merge_blocks, name_hint="merge_norm", deps=[qk_tid], allow_early_resolve=True) as merge_tid:
            m_idx = pl.tile.get_block_idx()
            m_local_t = m_idx // (SWA_H_LOCAL // H_TILE)
            m_h_idx = m_idx - m_local_t * (SWA_H_LOCAL // H_TILE)
            m_h0 = m_h_idx * H_TILE
            m_t = m_local_t + first_token
            m_blk_base = m_local_t * QK_M_BOX * SWA_SPARSE_BLOCKS + m_h0
            m_mi = sparse_blk_mi[m_blk_base : m_blk_base + H_TILE, 0:1]
            m_li = sparse_blk_li[m_blk_base : m_blk_base + H_TILE, 0:1]
            m_oi = sparse_blk_oi[m_blk_base : m_blk_base + H_TILE, 0:HEAD_DIM]

            m_h_global = head_base + m_h0
            n_sink = pl.reshape(attn_sink[m_h_global : m_h_global + H_TILE], [H_TILE, 1])
            n_sink_delta = pl.sub(n_sink, m_mi)
            n_sink_exp = pl.exp(n_sink_delta)
            n_denom = pl.add(m_li, n_sink_exp)
            n_normalized = pl.row_expand_div(m_oi, n_denom)
            n_full = n_normalized[0:H_TILE, 0:HEAD_DIM]
            n_bf16 = pl.cast(n_full, target_type=pl.BF16, mode="rint")

            m_rope = n_full[:, NOPE_DIM:HEAD_DIM]
            m_swapped = pl.gather(m_rope, dim=-1, index=rope_swap_idx[:, :])
            m_cos_il = rope_cos_il[m_t : m_t + 1, 0:ROPE_DIM]
            m_sin_signed = rope_sin_signed[m_t : m_t + 1, 0:ROPE_DIM]
            m_rope_cos = pl.col_expand_mul(m_rope, m_cos_il)
            m_swap_sin = pl.col_expand_mul(m_swapped, m_sin_signed)
            m_rot = pl.add(m_rope_cos, m_swap_sin)
            n_rope_bf16 = pl.cast(m_rot, target_type=pl.BF16, mode="rint")

            for m_sg in pl.unroll(H_TILE // HEADS_PER_GROUP):
                m_src_h0 = m_sg * HEADS_PER_GROUP
                n_pack_row = m_local_t
                n_dst_head = n_pack_row * HEADS_PER_GROUP
                o_packed_heads[n_dst_head : n_dst_head + HEADS_PER_GROUP, 0:NOPE_DIM] = n_bf16[
                    m_src_h0 : m_src_h0 + HEADS_PER_GROUP, 0:NOPE_DIM
                ]
                o_packed_heads[n_dst_head : n_dst_head + HEADS_PER_GROUP, NOPE_DIM:HEAD_DIM] = n_rope_bf16[
                    m_src_h0 : m_src_h0 + HEADS_PER_GROUP, 0:ROPE_DIM
                ]

        merge_tids[cohort] = merge_tid
    attention_ready = merge_tids[0]
    if COHORT_COUNT == 2:
        attention_ready = pl.system.task_dummy(deps=[merge_tids])
    return attention_ready


@pl.jit
def sparse_attn_test_swa(
    q: pl.Tensor[[T, H, HEAD_DIM], pl.BF16],
    ori_kv: pl.Tensor[[ORI_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    swa_indices: pl.Tensor[[T, WIN], pl.INT32],
    swa_lens: pl.Tensor[[T], pl.INT32],
    attn_sink: pl.Tensor[[H], pl.FP32],
    freqs_cos: pl.Tensor[[T, ROPE_DIM], pl.BF16],
    freqs_sin: pl.Tensor[[T, ROPE_DIM], pl.BF16],
    wo_a: pl.Tensor[[O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b: pl.Tensor[[D, O_GROUPS * O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    attn_out: pl.Out[pl.Tensor[[T, D], pl.BF16]],
):
    ori_block_num = pl.tensor.dim(ori_kv, 0)
    sparse_bias = pl.create_tensor([T, SWA_PADDED_TOPK], dtype=pl.FP32)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="swa_valid_bias"):
        v_col = pl.cast(pl.arange(0, [1, SWA_ATTN_K_TILE], dtype=pl.INT32), target_type=pl.FP32)
        v_col_m = pl.col_expand(pl.full([T, SWA_ATTN_K_TILE], dtype=pl.FP32, value=0.0), v_col)
        v_lens = pl.cast(pl.reshape(swa_lens[0:T], [T, 1]), target_type=pl.FP32)
        v_valid = pl.minimum(
            pl.maximum(pl.neg(pl.row_expand_sub(v_col_m, v_lens)), 0.0),
            1.0,
        )
        v_indices = pl.cast(swa_indices[0:T, 0:SWA_ATTN_K_TILE], pl.FP32)
        v_mapped = pl.minimum(pl.maximum(pl.add(v_indices, 1.0), 0.0), 1.0)
        v_valid = pl.mul(v_valid, v_mapped)
        sparse_bias[0:T, 0:SWA_ATTN_K_TILE] = pl.mul(pl.sub(v_valid, 1.0), -NEG_INF)
    o_packed = pl.create_tensor([O_GROUPS * T, O_GROUP_IN], dtype=pl.BF16)
    rope_cos_il = pl.create_tensor([T, ROPE_DIM], dtype=pl.FP32)
    rope_sin_signed = pl.create_tensor([T, ROPE_DIM], dtype=pl.FP32)
    rope_swap_idx = pl.create_tensor([H_TILE, ROPE_DIM], dtype=pl.INT32)
    prepare_swa_output_rope(freqs_cos, freqs_sin, rope_cos_il, rope_sin_signed, rope_swap_idx)
    merge_tids = pl.array.create(O_GROUPS, pl.TASK_ID)
    for g in pl.range(O_GROUPS):
        g_tid = sparse_attn_swa_packed(
            q,
            ori_kv,
            swa_indices,
            swa_lens,
            sparse_bias,
            attn_sink,
            freqs_cos,
            freqs_sin,
            o_packed,
            pl.cast(g, pl.INT32),
            rope_cos_il,
            rope_sin_signed,
            rope_swap_idx,
        )
        merge_tids[g] = g_tid
    merge_tid = pl.system.task_dummy(deps=[merge_tids])
    o_proj_grouped(o_packed, merge_tid, wo_a, wo_b, wo_b_scale, attn_out)
    return attn_out


if __package__:
    from .decode_shapes import DECODE_CONFIG as M
    from .config import INT8_SCALE_MAX, INT8_AMAX_EPS
else:
    from decode_shapes import DECODE_CONFIG as M
    from config import INT8_SCALE_MAX, INT8_AMAX_EPS
if __package__:
    from .decode_shapes import (
        DECODE_BATCH,
        DECODE_SEQ,
        BLOCK_SIZE,
        DECODE_CMP_BLOCK_NUM,
        DECODE_ORI_BLOCK_NUM,
        KV_CMP_MAX_BLOCKS,
        KV_ORI_MAX_BLOCKS,
    )
else:
    from decode_shapes import DECODE_BATCH, DECODE_SEQ, BLOCK_SIZE, DECODE_CMP_BLOCK_NUM, DECODE_ORI_BLOCK_NUM, KV_CMP_MAX_BLOCKS, KV_ORI_MAX_BLOCKS


# Dynamic shape variables.
CMP_BLOCK_NUM_DYN = pl.dynamic('LOWLAT_TARGET_CMP_BLOCK_NUM_DYN')

# model config

IDX_TOPK = M.index_topk
CSA_CMP_TOPK = IDX_TOPK
# Token kernels compute all heads; physical ranks own consecutive token ranges.
# The output exchange restores the local projection-group axis.
CSA_H_LOCAL = H
CSA_COMPRESS_RATIO = 4
CSA_CMP_STORAGE_BLOCK_SIZE = BLOCK_SIZE // CSA_COMPRESS_RATIO
COMPRESS_RATIO_INV = 1.0 / CSA_COMPRESS_RATIO
INDEXER_SCORE_LEN = MAX_SEQ_LEN // 4
CSA_CMP_GE_BIAS = 1.0  # raw + 1, folded for the ge clamp

# paged KV cache
CMP_MAX_BLOCKS = KV_CMP_MAX_BLOCKS
CMP_BLOCK_NUM = DECODE_CMP_BLOCK_NUM

# === token shard ===========================================================
# Each physical rank owns consecutive tokens and computes every head of them.
N_RANKS = TP
GROUPS_PER_RANK = O_GROUPS // N_RANKS
TOKENS_PER_RANK = max(T // N_RANKS, 1)
TOKEN_Q_ROWS = TOKENS_PER_RANK * H
TOKEN_O_ROWS = GROUPS_PER_RANK * T
# Q publication assembles every head of each rank's local token range.
Q_SHARD_ROWS = GROUPS_PER_RANK * HEADS_PER_GROUP
# Each output row contains one logical group's heads for one token.
O_SHARD_COLS = HEADS_PER_GROUP * HEAD_DIM

# tiling
# A token kernel gives the cube a full 64-row M, so every qk/pv box is
# 16 valid rows instead of the 8-in-16 the head shard was forced into.
CSA_QK_M_TILE = 16
QK_AIV_TILE = CSA_QK_M_TILE // 2
QK_HEAD_TILES = H // CSA_QK_M_TILE
# K tile. The head shard ran 128 with T * 5 = 40 work items; a token leaves 5,
# so the tile shrinks to keep every lane fed off a single token's rows.
CSA_ATTN_K_TILE = 32
NUM_QK_CORES = 24        # qk_pv dispatch lanes = a2a3 AIC count; re-sweep for other AIC counts
# proj_b_mm cube N frag; Acc = MM_T_TILE*N*4 = 128KB sits exactly on the a2a3 L0C wall.
# Fused amax+quant token tile. 8 keeps the [1, QUANT_TOKEN_TILE] fp32 amax tile
# 32-byte aligned (8*4=32B, the alloc-tile row floor).
CSA_TOPK = WIN + CSA_CMP_TOPK
# Floor to 2: a single sparse-K block miscompiles in pypto (S-stride cross-token
# output mixup); a 2-block build with an all-invalid 2nd block is bit-exact.
CSA_SPARSE_BLOCKS = max(2, (CSA_TOPK + CSA_ATTN_K_TILE - 1) // CSA_ATTN_K_TILE)
CSA_PADDED_TOPK = CSA_SPARSE_BLOCKS * CSA_ATTN_K_TILE
WIN_BLOCKS = WIN // CSA_ATTN_K_TILE   # leading tiles that are pure sliding window
assert WIN % CSA_ATTN_K_TILE == 0, "the window must tile whole so a tile is window or compressed, never both"
# Each token kernel schedules one work item per sparse block.
QK_ITEMS = CSA_SPARSE_BLOCKS
# Page-contiguous runs one sliding-window K tile spans: WIN rows capped by the tile,
# plus a worst-case BLOCK_SIZE - 1 head offset, rounded up to pages.
SWA_TILE_WIN_ROWS = min(CSA_ATTN_K_TILE, WIN)
SWA_RUNS = (SWA_TILE_WIN_ROWS + 2 * (BLOCK_SIZE - 1)) // BLOCK_SIZE


TOKEN_SHARDED = T == O_GROUPS
HEAD_SHARD_LOCAL = HEADS_PER_GROUP
HEAD_SHARD_QK_M_TILE = HEADS_PER_GROUP
HEAD_SHARD_QK_M_BOX = 16
HEAD_SHARD_QK_ITEMS = T * CSA_SPARSE_BLOCKS

@pl.jit.inline
def sparse_attn_csa_head_packed(
    q: pl.Tensor[[T, H, HEAD_DIM], pl.BF16],
    ori_kv: pl.Tensor[[ORI_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    window_swa_indices: pl.Tensor[[T, WIN], pl.INT32],
    cmp_kv: pl.Tensor[[CMP_BLOCK_NUM_DYN, CSA_CMP_STORAGE_BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    cmp_block_table: pl.Tensor[[B, CMP_MAX_BLOCKS], pl.INT32],
    idx_topk: pl.Tensor[[T, INDEXER_SCORE_LEN], pl.INT32],
    position_ids: pl.Tensor[[T, 1], pl.INT32],
    attn_sink: pl.Tensor[[H], pl.FP32],
    o_packed: pl.Tensor[[O_GROUPS * T, O_GROUP_IN], pl.BF16],
    my_rank: pl.Scalar[pl.INT32],
    rope_cos_il: pl.Tensor[[T, ROPE_DIM], pl.FP32],
    rope_sin_signed: pl.Tensor[[T, ROPE_DIM], pl.FP32],
    rope_swap_idx: pl.Tensor[[H_TILE, ROPE_DIM], pl.INT32],
) -> pl.Scalar[pl.TASK_ID]:
    """All real tokens on this rank's eight attention heads, without token exchange."""
    ori_block_num = pl.tensor.dim(ori_kv, 0)
    ori_kv_flat = pl.reshape(ori_kv, [ori_block_num * BLOCK_SIZE, HEAD_DIM])

    with pl.at(level=pl.Level.CORE_GROUP, name_hint="kv_touch", allow_early_resolve=True):
        ori_kv_flat[0:T, 0:HEAD_DIM] = ori_kv_flat[0:T, 0:HEAD_DIM]

    sparse_bias = pl.create_tensor([T, CSA_PADDED_TOPK], dtype=pl.FP32)
    cmp_sparse_indices = pl.create_tensor([T, CSA_CMP_TOPK], dtype=pl.INT32)
    valid_block_mask = pl.create_tensor([T, CSA_SPARSE_BLOCKS], dtype=pl.INT32)
    qk_order = pl.create_tensor([HEAD_SHARD_QK_ITEMS], dtype=pl.INT32)
    with pl.at(
        level=pl.Level.CORE_GROUP, name_hint="csa_slots_build_valid_qk_plan", allow_early_resolve=True
    ) as qk_plan_tid:
        for plan_t in pl.range(T):
            c_raw = pl.cast(idx_topk[plan_t : plan_t + 1, 0:IDX_TOPK], target_type=pl.FP32)
            c_pos = pl.read(position_ids, [plan_t, 0])
            c_pos_i32 = pl.cast((c_pos + 1) // CSA_COMPRESS_RATIO, target_type=pl.INT32)
            c_pos_q = pl.cast(c_pos_i32, target_type=pl.FP32)
            c_upper_b = pl.mul(pl.full([1, IDX_TOPK], dtype=pl.FP32, value=1.0), c_pos_q)
            c_ge = pl.minimum(pl.maximum(pl.add(c_raw, CSA_CMP_GE_BIAS), 0.0), 1.0)
            c_lt = pl.minimum(pl.maximum(pl.sub(c_upper_b, c_raw), 0.0), 1.0)
            c_mask = pl.mul(c_ge, c_lt)
            c_out = pl.sub(pl.mul(c_mask, pl.add(c_raw, 1.0)), 1.0)
            cmp_sparse_indices[plan_t : plan_t + 1, 0:IDX_TOPK] = pl.cast(c_out, target_type=pl.INT32)
            for c_wb in pl.range(WIN_BLOCKS):
                pl.write(valid_block_mask, [plan_t, c_wb], pl.cast(1, pl.INT32))
            c_blocks = pl.reshape(c_mask, [CSA_CMP_TOPK // CSA_ATTN_K_TILE, CSA_ATTN_K_TILE])
            c_blocks_valid = pl.row_max(c_blocks)
            for c_sb in pl.range(WIN_BLOCKS, CSA_SPARSE_BLOCKS):
                c_valid = pl.cast(pl.read(c_blocks_valid, [c_sb - WIN_BLOCKS, 0]), target_type=pl.INT32)
                pl.write(valid_block_mask, [plan_t, c_sb], c_valid)

            v_win_f = pl.cast(window_swa_indices[plan_t : plan_t + 1, 0:WIN], target_type=pl.FP32)
            v_win_valid = pl.minimum(pl.maximum(pl.add(v_win_f, 1.0), 0.0), 1.0)
            sparse_bias[plan_t : plan_t + 1, 0:WIN] = pl.mul(pl.sub(v_win_valid, 1.0), -NEG_INF)
            sparse_bias[plan_t : plan_t + 1, WIN:CSA_TOPK] = pl.mul(pl.minimum(c_out, 0.0), -NEG_INF)
            if CSA_PADDED_TOPK > CSA_TOPK:
                sparse_bias[plan_t : plan_t + 1, CSA_TOPK:CSA_PADDED_TOPK] = pl.full(
                    [1, CSA_PADDED_TOPK - CSA_TOPK], dtype=pl.FP32, value=NEG_INF
                )

        plan_w = pl.cast(0, pl.INDEX)
        for plan_t in pl.unroll(T):
            for plan_sb in pl.unroll(CSA_SPARSE_BLOCKS):
                if pl.read(valid_block_mask, [plan_t, plan_sb]) > 0:
                    pl.write(qk_order, [plan_w], pl.cast(plan_t * CSA_SPARSE_BLOCKS + plan_sb, pl.INT32))
                    plan_w = plan_w + 1
        for plan_t in pl.unroll(T):
            for plan_sb in pl.unroll(CSA_SPARSE_BLOCKS):
                if pl.read(valid_block_mask, [plan_t, plan_sb]) <= 0:
                    pl.write(qk_order, [plan_w], pl.cast(plan_t * CSA_SPARSE_BLOCKS + plan_sb, pl.INT32))
                    plan_w = plan_w + 1

    cmp_block_num = pl.tensor.dim(cmp_kv, 0)
    cmp_kv_flat = pl.reshape(cmp_kv, [cmp_block_num * CSA_CMP_STORAGE_BLOCK_SIZE, HEAD_DIM])
    q_flat = pl.reshape(q, [T * H, HEAD_DIM])
    head_base = pl.cast(my_rank, pl.INDEX) * HEAD_SHARD_LOCAL
    sparse_blk_mi = pl.create_tensor([T * HEAD_SHARD_QK_M_BOX * CSA_SPARSE_BLOCKS, 1], dtype=pl.FP32)
    sparse_blk_li = pl.create_tensor([T * HEAD_SHARD_QK_M_BOX * CSA_SPARSE_BLOCKS, 1], dtype=pl.FP32)
    sparse_blk_oi = pl.create_tensor([T * HEAD_SHARD_QK_M_BOX * CSA_SPARSE_BLOCKS, HEAD_DIM], dtype=pl.FP32)

    with pl.spmd(NUM_QK_CORES, name_hint="qk_pv", deps=[qk_plan_tid], allow_early_resolve=True) as qk_tid:
        qk_core = pl.tile.get_block_idx()
        qk_lane_iters = (HEAD_SHARD_QK_ITEMS - qk_core + NUM_QK_CORES - 1) // NUM_QK_CORES
        for qk_it in pl.range(qk_lane_iters):
            qk_flat = qk_core + qk_it * NUM_QK_CORES
            qk_item = pl.cast(pl.read(qk_order, [qk_flat]), pl.INDEX)
            qk_t = qk_item // CSA_SPARSE_BLOCKS
            qk_sb = qk_item - qk_t * CSA_SPARSE_BLOCKS
            qk_b = qk_t // S
            qk_token_base = qk_t * HEAD_SHARD_QK_M_BOX * CSA_SPARSE_BLOCKS
            qk_s0 = qk_sb * CSA_ATTN_K_TILE
            qk_bias_row = sparse_bias[qk_t : qk_t + 1, qk_s0 : qk_s0 + CSA_ATTN_K_TILE]
            qk_block_valid = pl.read(valid_block_mask, [qk_t, qk_sb])
            if qk_block_valid > 0:
                qk_kv = pl.create_l1([CSA_ATTN_K_TILE, HEAD_DIM], pl.BF16)
                qk_win_rows = pl.min(pl.max(WIN - qk_s0, 0), CSA_ATTN_K_TILE)
                if qk_win_rows > 0:
                    qk_pos = pl.cast(pl.read(position_ids, [qk_t, 0]), pl.INDEX)
                    qk_win_len = pl.min(qk_pos + 1, WIN)
                    qk_win_start = qk_pos - qk_win_len + 1
                    qk_run_rows = pl.min(pl.max(qk_win_len - qk_s0, 0), qk_win_rows)
                    qk_head = (qk_win_start + qk_s0) % BLOCK_SIZE
                    for qk_run in pl.unroll(SWA_RUNS):
                        qk_run_lo = pl.max(qk_run * BLOCK_SIZE - qk_head, 0)
                        qk_run_hi = pl.min((qk_run + 1) * BLOCK_SIZE - qk_head, qk_run_rows)
                        if qk_run_hi > qk_run_lo:
                            qk_run_raw = pl.read(window_swa_indices, [qk_t, qk_s0 + qk_run_lo])
                            qk_run_src = pl.cast(pl.max(qk_run_raw, 0), pl.INDEX)
                            qk_kv = pl.gather_row(
                                qk_kv,
                                ori_kv_flat,
                                [qk_run_lo, 0],
                                [qk_run_src, 0],
                                [CSA_ATTN_K_TILE, HEAD_DIM],
                                valid_shape=[qk_run_hi - qk_run_lo, HEAD_DIM],
                            )
                    qk_tail_n = qk_win_rows - qk_run_rows
                    if qk_tail_n > 0:
                        qk_kv = pl.gather_row(
                            qk_kv,
                            ori_kv_flat,
                            [qk_run_rows, 0],
                            [0, 0],
                            [CSA_ATTN_K_TILE, HEAD_DIM],
                            valid_shape=[qk_tail_n, HEAD_DIM],
                        )
                for qk_r in pl.range(qk_win_rows, CSA_ATTN_K_TILE):
                    qk_cmp_k = qk_s0 + qk_r - WIN
                    if qk_cmp_k < CSA_CMP_TOPK:
                        qk_ridx = pl.read(cmp_sparse_indices, [qk_t, qk_cmp_k])
                        if qk_ridx >= 0:
                            qk_slot = qk_ridx
                            qk_cblk = pl.cast(
                                pl.read(
                                    cmp_block_table,
                                    [qk_b, qk_slot // CSA_CMP_STORAGE_BLOCK_SIZE],
                                ),
                                pl.INDEX,
                            )
                            qk_csrc = qk_cblk * CSA_CMP_STORAGE_BLOCK_SIZE + qk_slot % CSA_CMP_STORAGE_BLOCK_SIZE
                            qk_kv = pl.gather_row(qk_kv, cmp_kv_flat, [qk_r, 0], [qk_csrc, 0], [1, HEAD_DIM])
                        else:
                            qk_kv = pl.gather_row(qk_kv, ori_kv_flat, [qk_r, 0], [0, 0], [1, HEAD_DIM])
                    else:
                        qk_kv = pl.gather_row(qk_kv, ori_kv_flat, [qk_r, 0], [0, 0], [1, HEAD_DIM])

                for qk_hb in pl.pipeline(HEAD_SHARD_LOCAL // HEAD_SHARD_QK_M_TILE, stage=2):
                    qk_h0 = qk_hb * HEAD_SHARD_QK_M_TILE
                    qk_head_row = qk_t * H + head_base + qk_h0
                    qk_q_tile = pl.slice(
                        q_flat,
                        [HEAD_SHARD_QK_M_BOX, HEAD_DIM],
                        [qk_head_row, 0],
                        valid_shape=[HEAD_SHARD_QK_M_TILE, HEAD_DIM],
                    )
                    qk_raw = pl.matmul(qk_q_tile, qk_kv, b_trans=True, out_dtype=pl.FP32)
                    qk_scaled = pl.mul(qk_raw, SOFTMAX_SCALE)
                    qk_scores = pl.col_expand_add(qk_scaled, qk_bias_row)
                    qk_mi = pl.row_max(qk_scores)
                    qk_exp = pl.exp(pl.row_expand_sub(qk_scores, qk_mi))
                    qk_li = pl.row_sum(qk_exp)
                    qk_exp_bf16 = pl.cast(qk_exp, target_type=pl.BF16, mode="rint")
                    qk_oi = pl.matmul(qk_exp_bf16, qk_kv, out_dtype=pl.FP32)
                    qk_row = qk_token_base + qk_sb * HEAD_SHARD_QK_M_BOX
                    sparse_blk_mi[qk_row : qk_row + HEAD_SHARD_QK_M_BOX, 0:1] = qk_mi
                    sparse_blk_li[qk_row : qk_row + HEAD_SHARD_QK_M_BOX, 0:1] = qk_li
                    sparse_blk_oi[qk_row : qk_row + HEAD_SHARD_QK_M_BOX, 0:HEAD_DIM] = qk_oi
            else:
                qk_oi_zero = pl.full([HEAD_SHARD_QK_M_BOX, HEAD_DIM], dtype=pl.FP32, value=0.0)
                qk_row = qk_token_base + qk_sb * HEAD_SHARD_QK_M_BOX
                for qk_hr in pl.range(HEAD_SHARD_QK_M_BOX):
                    pl.write(sparse_blk_mi, [qk_row + qk_hr, 0], -3.0e38)
                    pl.write(sparse_blk_li, [qk_row + qk_hr, 0], 0.0)
                sparse_blk_oi[qk_row : qk_row + HEAD_SHARD_QK_M_BOX, 0:HEAD_DIM] = qk_oi_zero

    with pl.spmd(
        T * (HEAD_SHARD_LOCAL // H_TILE), name_hint="merge_norm", allow_early_resolve=True
    ) as merge_tid:
        m_idx = pl.tile.get_block_idx()
        m_t = m_idx // (HEAD_SHARD_LOCAL // H_TILE)
        m_h_idx = m_idx - m_t * (HEAD_SHARD_LOCAL // H_TILE)
        m_h0 = m_h_idx * H_TILE
        m_blk_base = m_idx * CSA_SPARSE_BLOCKS * HEAD_SHARD_QK_M_BOX
        m_mi = sparse_blk_mi[m_blk_base : m_blk_base + H_TILE, 0:1]
        m_li = sparse_blk_li[m_blk_base : m_blk_base + H_TILE, 0:1]
        m_oi = sparse_blk_oi[m_blk_base : m_blk_base + H_TILE, 0:HEAD_DIM]

        for m_sb in pl.pipeline(1, CSA_SPARSE_BLOCKS, stage=2):
            m_row = m_blk_base + m_sb * HEAD_SHARD_QK_M_BOX
            m_cur_mi = sparse_blk_mi[m_row : m_row + H_TILE, 0:1]
            m_cur_li = sparse_blk_li[m_row : m_row + H_TILE, 0:1]
            m_cur_oi = sparse_blk_oi[m_row : m_row + H_TILE, 0:HEAD_DIM]
            m_mi_new = pl.maximum(m_mi, m_cur_mi)
            m_alpha = pl.exp(pl.sub(m_mi, m_mi_new))
            m_beta = pl.exp(pl.sub(m_cur_mi, m_mi_new))
            m_li = pl.add(pl.mul(m_alpha, m_li), pl.mul(m_beta, m_cur_li))
            m_oi = pl.add(pl.row_expand_mul(m_oi, m_alpha), pl.row_expand_mul(m_cur_oi, m_beta))
            m_mi = m_mi_new

        m_h_global = head_base + m_h0
        n_sink_bias = pl.reshape(attn_sink[m_h_global : m_h_global + H_TILE], [H_TILE, 1])
        n_sink_tile = pl.add(pl.sub(m_mi, m_mi), n_sink_bias)
        n_denom = pl.add(m_li, pl.exp(pl.sub(n_sink_tile, m_mi)))
        n_full = pl.row_expand_div(m_oi, n_denom)[0:H_TILE, 0:HEAD_DIM]
        n_bf16 = pl.cast(n_full, target_type=pl.BF16, mode="rint")

        m_rope = n_full[0:H_TILE, NOPE_DIM:HEAD_DIM]
        m_cos_il = rope_cos_il[m_t : m_t + 1, 0:ROPE_DIM]
        m_sin_signed = rope_sin_signed[m_t : m_t + 1, 0:ROPE_DIM]
        m_swapped = pl.gather(m_rope, dim=-1, index=rope_swap_idx[0:H_TILE, 0:ROPE_DIM])
        m_rot = pl.add(pl.col_expand_mul(m_rope, m_cos_il), pl.col_expand_mul(m_swapped, m_sin_signed))
        n_rope_bf16 = pl.cast(m_rot, target_type=pl.BF16, mode="rint")
        n_full_bf16 = pl.concat(n_bf16[:, :NOPE_DIM], n_rope_bf16)

        for n_hi in pl.unroll(H_TILE):
            n_pack_row = pl.cast(my_rank, pl.INDEX) * T + m_t
            n_col = ((m_h0 + n_hi) % HEADS_PER_GROUP) * HEAD_DIM
            o_packed[n_pack_row : n_pack_row + 1, n_col : n_col + HEAD_DIM] = n_full_bf16[n_hi : n_hi + 1, :]

    return merge_tid


C4_PLAN_COLS = 32


@pl.jit.inline(auto_scope=False)
def _c4_ordered_qk_item(
    descriptors: pl.Tensor[[T, C4_PLAN_COLS], pl.INT32],
    ordinal: pl.Scalar[pl.INDEX],
    first_token: pl.Scalar[pl.INDEX],
    tokens: pl.Scalar[pl.INDEX],
) -> pl.Scalar[pl.INDEX]:
    """Read the original stable valid-first order from per-query descriptors."""
    total_valid = pl.cast(0, pl.INDEX)
    for token in pl.range(first_token, first_token + tokens):
        total_valid = total_valid + pl.cast(pl.read(descriptors, [token, 1]), pl.INDEX)
    item = first_token * CSA_SPARSE_BLOCKS + ordinal
    if total_valid < tokens * CSA_SPARSE_BLOCKS:
        desired_valid = ordinal < total_valid
        valid_flag = pl.cast(1,pl.INT32)
        rest = ordinal
        if not desired_valid:
            rest = ordinal - total_valid
            valid_flag = pl.cast(0,pl.INT32)
        count_before = pl.cast(0, pl.INDEX)
        selected = pl.cast(-1, pl.INDEX)
        for token in pl.range(first_token, first_token + tokens):
            tile_count = pl.cast(pl.read(descriptors, [token, 1]), pl.INDEX)
            if not desired_valid:
                tile_count = CSA_SPARSE_BLOCKS - tile_count
            if count_before <= rest and rest < count_before+tile_count:
                selected = pl.cast(token, pl.INDEX)
            count_before = count_before + tile_count
        if selected >= 0:
            selected_count = pl.cast(0, pl.INDEX)
            for token in pl.range(first_token, first_token + tokens):
                if token < selected:
                    tile_count = pl.cast(pl.read(descriptors, [token, 1]), pl.INDEX)
                    if not desired_valid:
                        tile_count = CSA_SPARSE_BLOCKS - tile_count
                    selected_count = selected_count + tile_count
            mask = pl.read(descriptors, [selected, 0])
            for block in pl.unroll(CSA_SPARSE_BLOCKS):
                active = pl.cast((mask // (1 << block)) % 2,pl.INT32)
                if active == valid_flag:
                    if selected_count == rest:
                        item = selected * CSA_SPARSE_BLOCKS + block
                    selected_count = selected_count+1
    return item


@pl.jit.inline
def sparse_attn_csa_head_with_plan(
    q: pl.Tensor[[T, H, HEAD_DIM], pl.BF16],
    ori_kv: pl.Tensor[[ORI_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    window_swa_indices: pl.Tensor[[T, WIN], pl.INT32],
    cmp_kv: pl.Tensor[[CMP_BLOCK_NUM_DYN, CSA_CMP_STORAGE_BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    cmp_block_table: pl.Tensor[[B, CMP_MAX_BLOCKS], pl.INT32],
    sparse_bias: pl.Tensor[[T,CSA_PADDED_TOPK],pl.FP32],
    cmp_sparse_indices: pl.Tensor[[T,CSA_CMP_TOPK],pl.INT32],
    descriptors: pl.Tensor[[T,C4_PLAN_COLS],pl.INT32],
    position_ids: pl.Tensor[[T,1],pl.INT32],
    qk_plan_tid: pl.Scalar[pl.TASK_ID],
    attn_sink: pl.Tensor[[H], pl.FP32],
    o_packed: pl.Tensor[[O_GROUPS * T, O_GROUP_IN], pl.BF16],
    my_rank: pl.Scalar[pl.INT32],
    rope_cos_il: pl.Tensor[[T, ROPE_DIM], pl.FP32],
    rope_sin_signed: pl.Tensor[[T, ROPE_DIM], pl.FP32],
    rope_swap_idx: pl.Tensor[[H_TILE, ROPE_DIM], pl.INT32],
) -> pl.Scalar[pl.TASK_ID]:
    """All real tokens on this rank's eight attention heads, without token exchange."""
    ori_block_num = pl.tensor.dim(ori_kv, 0)
    ori_kv_flat = pl.reshape(ori_kv, [ori_block_num * BLOCK_SIZE, HEAD_DIM])

    with pl.at(level=pl.Level.CORE_GROUP, name_hint="kv_touch", allow_early_resolve=True):
        ori_kv_flat[0:T, 0:HEAD_DIM] = ori_kv_flat[0:T, 0:HEAD_DIM]

    cmp_block_num = pl.tensor.dim(cmp_kv, 0)
    cmp_kv_flat = pl.reshape(cmp_kv, [cmp_block_num * CSA_CMP_STORAGE_BLOCK_SIZE, HEAD_DIM])
    q_flat = pl.reshape(q, [T * H, HEAD_DIM])
    head_base = pl.cast(my_rank, pl.INDEX) * HEAD_SHARD_LOCAL
    # Each merge reads its own partials and publishes its own token rows.
    cohort_tokens = T // COHORT_COUNT
    qk_blocks = NUM_QK_CORES // COHORT_COUNT
    merge_tids = pl.array.create(COHORT_COUNT, pl.TASK_ID)
    for cohort in pl.range(COHORT_COUNT):
        first_token = cohort * cohort_tokens
        first_packed_row = pl.cast(my_rank, pl.INDEX) * T + first_token
        packed_cohort = pl.slice(o_packed, [cohort_tokens, O_GROUP_IN], [first_packed_row, 0])
        partial_rows = cohort_tokens * HEAD_SHARD_QK_M_BOX * CSA_SPARSE_BLOCKS
        sparse_blk_mi = pl.create_tensor([partial_rows, 1], dtype=pl.FP32)
        sparse_blk_li = pl.create_tensor([partial_rows, 1], dtype=pl.FP32)
        sparse_blk_oi = pl.create_tensor([partial_rows, HEAD_DIM], dtype=pl.FP32)

        with pl.spmd(qk_blocks, name_hint="qk_pv", deps=[qk_plan_tid], allow_early_resolve=True) as qk_tid:
            qk_core = pl.tile.get_block_idx()
            cohort_items = cohort_tokens * CSA_SPARSE_BLOCKS
            qk_lane_iters = (cohort_items - qk_core + qk_blocks - 1) // qk_blocks
            for qk_it in pl.range(qk_lane_iters):
                qk_flat = qk_core + qk_it * qk_blocks
                qk_item = _c4_ordered_qk_item(descriptors, qk_flat, first_token, cohort_tokens)
                qk_t = qk_item // CSA_SPARSE_BLOCKS
                qk_sb = qk_item - qk_t * CSA_SPARSE_BLOCKS
                qk_b = qk_t // S
                qk_token_base = (qk_t - first_token) * HEAD_SHARD_QK_M_BOX * CSA_SPARSE_BLOCKS
                qk_s0 = qk_sb * CSA_ATTN_K_TILE
                qk_bias_row = sparse_bias[qk_t : qk_t + 1, qk_s0 : qk_s0 + CSA_ATTN_K_TILE]
                qk_mask=pl.read(descriptors,[qk_t,0])
                qk_block_valid=pl.cast(0,pl.INT32)
                for bit in pl.unroll(CSA_SPARSE_BLOCKS):
                    if bit==qk_sb:
                        qk_block_valid=pl.cast((qk_mask//(1<<bit))%2,pl.INT32)
                if qk_block_valid > 0:
                    qk_kv = pl.create_l1([CSA_ATTN_K_TILE, HEAD_DIM], pl.BF16)
                    qk_win_rows = pl.min(pl.max(WIN - qk_s0, 0), CSA_ATTN_K_TILE)
                    if qk_win_rows > 0:
                        qk_pos = pl.cast(pl.read(position_ids, [qk_t, 0]), pl.INDEX)
                        qk_win_len = pl.min(qk_pos + 1, WIN)
                        qk_win_start = qk_pos - qk_win_len + 1
                        qk_run_rows = pl.min(pl.max(qk_win_len - qk_s0, 0), qk_win_rows)
                        qk_head = (qk_win_start + qk_s0) % BLOCK_SIZE
                        for qk_run in pl.unroll(SWA_RUNS):
                            qk_run_lo = pl.max(qk_run * BLOCK_SIZE - qk_head, 0)
                            qk_run_hi = pl.min((qk_run + 1) * BLOCK_SIZE - qk_head, qk_run_rows)
                            if qk_run_hi > qk_run_lo:
                                qk_run_raw = pl.read(window_swa_indices, [qk_t, qk_s0 + qk_run_lo])
                                qk_run_src = pl.cast(pl.max(qk_run_raw, 0), pl.INDEX)
                                qk_kv = pl.gather_row(
                                    qk_kv,
                                    ori_kv_flat,
                                    [qk_run_lo, 0],
                                    [qk_run_src, 0],
                                    [CSA_ATTN_K_TILE, HEAD_DIM],
                                    valid_shape=[qk_run_hi - qk_run_lo, HEAD_DIM],
                                )
                        qk_tail_n = qk_win_rows - qk_run_rows
                        if qk_tail_n > 0:
                            qk_kv = pl.gather_row(
                                qk_kv,
                                ori_kv_flat,
                                [qk_run_rows, 0],
                                [0, 0],
                                [CSA_ATTN_K_TILE, HEAD_DIM],
                                valid_shape=[qk_tail_n, HEAD_DIM],
                            )
                    for qk_r in pl.range(qk_win_rows, CSA_ATTN_K_TILE):
                        qk_cmp_k = qk_s0 + qk_r - WIN
                        if qk_cmp_k < CSA_CMP_TOPK:
                            qk_ridx = pl.read(cmp_sparse_indices, [qk_t, qk_cmp_k])
                            if qk_ridx >= 0:
                                qk_slot = qk_ridx
                                qk_cblk = pl.cast(
                                    pl.read(
                                        cmp_block_table,
                                        [qk_b, qk_slot // CSA_CMP_STORAGE_BLOCK_SIZE],
                                    ),
                                    pl.INDEX,
                                )
                                qk_csrc = qk_cblk * CSA_CMP_STORAGE_BLOCK_SIZE + qk_slot % CSA_CMP_STORAGE_BLOCK_SIZE
                                qk_kv = pl.gather_row(qk_kv, cmp_kv_flat, [qk_r, 0], [qk_csrc, 0], [1, HEAD_DIM])
                            else:
                                qk_kv = pl.gather_row(qk_kv, ori_kv_flat, [qk_r, 0], [0, 0], [1, HEAD_DIM])
                        else:
                            qk_kv = pl.gather_row(qk_kv, ori_kv_flat, [qk_r, 0], [0, 0], [1, HEAD_DIM])

                    for qk_hb in pl.pipeline(HEAD_SHARD_LOCAL // HEAD_SHARD_QK_M_TILE, stage=2):
                        qk_h0 = qk_hb * HEAD_SHARD_QK_M_TILE
                        qk_head_row = qk_t * H + head_base + qk_h0
                        qk_q_tile = pl.slice(
                            q_flat,
                            [HEAD_SHARD_QK_M_BOX, HEAD_DIM],
                            [qk_head_row, 0],
                            valid_shape=[HEAD_SHARD_QK_M_TILE, HEAD_DIM],
                        )
                        qk_raw = pl.matmul(qk_q_tile, qk_kv, b_trans=True, out_dtype=pl.FP32)
                        qk_scaled = pl.mul(qk_raw, SOFTMAX_SCALE)
                        qk_scores = pl.col_expand_add(qk_scaled, qk_bias_row)
                        qk_mi = pl.row_max(qk_scores)
                        qk_exp = pl.exp(pl.row_expand_sub(qk_scores, qk_mi))
                        qk_li = pl.row_sum(qk_exp)
                        qk_exp_bf16 = pl.cast(qk_exp, target_type=pl.BF16, mode="rint")
                        qk_oi = pl.matmul(qk_exp_bf16, qk_kv, out_dtype=pl.FP32)
                        qk_row = qk_token_base + qk_sb * HEAD_SHARD_QK_M_BOX
                        sparse_blk_mi[qk_row : qk_row + HEAD_SHARD_QK_M_BOX, 0:1] = qk_mi
                        sparse_blk_li[qk_row : qk_row + HEAD_SHARD_QK_M_BOX, 0:1] = qk_li
                        sparse_blk_oi[qk_row : qk_row + HEAD_SHARD_QK_M_BOX, 0:HEAD_DIM] = qk_oi
                else:
                    qk_oi_zero = pl.full([HEAD_SHARD_QK_M_BOX, HEAD_DIM], dtype=pl.FP32, value=0.0)
                    qk_row = qk_token_base + qk_sb * HEAD_SHARD_QK_M_BOX
                    for qk_hr in pl.range(HEAD_SHARD_QK_M_BOX):
                        pl.write(sparse_blk_mi, [qk_row + qk_hr, 0], -3.0e38)
                        pl.write(sparse_blk_li, [qk_row + qk_hr, 0], 0.0)
                    sparse_blk_oi[qk_row : qk_row + HEAD_SHARD_QK_M_BOX, 0:HEAD_DIM] = qk_oi_zero

        with pl.spmd(
            cohort_tokens * (HEAD_SHARD_LOCAL // H_TILE), name_hint="merge_norm", deps=[qk_tid], allow_early_resolve=True
        ) as merge_tid:
            m_idx = pl.tile.get_block_idx()
            m_local_t = m_idx // (HEAD_SHARD_LOCAL // H_TILE)
            m_h_idx = m_idx - m_local_t * (HEAD_SHARD_LOCAL // H_TILE)
            m_h0 = m_h_idx * H_TILE
            m_t = m_local_t + first_token
            m_blk_base = m_idx * CSA_SPARSE_BLOCKS * HEAD_SHARD_QK_M_BOX
            m_mi = sparse_blk_mi[m_blk_base : m_blk_base + H_TILE, 0:1]
            m_li = sparse_blk_li[m_blk_base : m_blk_base + H_TILE, 0:1]
            m_oi = sparse_blk_oi[m_blk_base : m_blk_base + H_TILE, 0:HEAD_DIM]

            for m_sb in pl.pipeline(1, CSA_SPARSE_BLOCKS, stage=2):
                m_row = m_blk_base + m_sb * HEAD_SHARD_QK_M_BOX
                m_cur_mi = sparse_blk_mi[m_row : m_row + H_TILE, 0:1]
                m_cur_li = sparse_blk_li[m_row : m_row + H_TILE, 0:1]
                m_cur_oi = sparse_blk_oi[m_row : m_row + H_TILE, 0:HEAD_DIM]
                m_mi_new = pl.maximum(m_mi, m_cur_mi)
                m_alpha = pl.exp(pl.sub(m_mi, m_mi_new))
                m_beta = pl.exp(pl.sub(m_cur_mi, m_mi_new))
                m_li = pl.add(pl.mul(m_alpha, m_li), pl.mul(m_beta, m_cur_li))
                m_oi = pl.add(pl.row_expand_mul(m_oi, m_alpha), pl.row_expand_mul(m_cur_oi, m_beta))
                m_mi = m_mi_new

            m_h_global = head_base + m_h0
            n_sink_bias = pl.reshape(attn_sink[m_h_global : m_h_global + H_TILE], [H_TILE, 1])
            n_sink_tile = pl.add(pl.sub(m_mi, m_mi), n_sink_bias)
            n_denom = pl.add(m_li, pl.exp(pl.sub(n_sink_tile, m_mi)))
            n_full = pl.row_expand_div(m_oi, n_denom)[0:H_TILE, 0:HEAD_DIM]
            n_bf16 = pl.cast(n_full, target_type=pl.BF16, mode="rint")

            m_rope = n_full[0:H_TILE, NOPE_DIM:HEAD_DIM]
            m_cos_il = rope_cos_il[m_t : m_t + 1, 0:ROPE_DIM]
            m_sin_signed = rope_sin_signed[m_t : m_t + 1, 0:ROPE_DIM]
            m_swapped = pl.gather(m_rope, dim=-1, index=rope_swap_idx[0:H_TILE, 0:ROPE_DIM])
            m_rot = pl.add(pl.col_expand_mul(m_rope, m_cos_il), pl.col_expand_mul(m_swapped, m_sin_signed))
            n_rope_bf16 = pl.cast(m_rot, target_type=pl.BF16, mode="rint")
            n_full_bf16 = pl.concat(n_bf16[:, :NOPE_DIM], n_rope_bf16)

            for n_hi in pl.unroll(H_TILE):
                n_pack_row = m_local_t
                n_col = ((m_h0 + n_hi) % HEADS_PER_GROUP) * HEAD_DIM
                packed_cohort[n_pack_row : n_pack_row + 1, n_col : n_col + HEAD_DIM] = n_full_bf16[n_hi : n_hi + 1, :]
        merge_tids[cohort] = merge_tid
    attention_ready = merge_tids[0]
    if COHORT_COUNT == 2:
        attention_ready = pl.system.task_dummy(deps=[merge_tids])
    return attention_ready


@pl.jit.inline
def csa_q_all_to_all(
    q: pl.Tensor[[T, H, HEAD_DIM], pl.BF16],
    q_window: pld.DistributedTensor[[TOKEN_Q_ROWS, HEAD_DIM], pl.BF16],
    q_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    my_rank: pl.Scalar[pl.INT32],
    tok_epoch: pl.Scalar[pl.INT32],
) -> pl.Scalar[pl.TASK_ID]:
    """Publish this rank's head groups to every token-owning rank."""
    q_flat = pl.reshape(q, [T * H, HEAD_DIM])
    my_head0 = pl.cast(my_rank, pl.INDEX) * Q_SHARD_ROWS
    with pl.spmd(N_RANKS, name_hint="csa_q_a2a") as q_push_tid:
        peer = pl.tile.get_block_idx()
        for token in pl.range(TOKENS_PER_RANK):
            source_token = peer * TOKENS_PER_RANK + token
            pld.tensor.put(
                dst=q_window, peer=peer, src=q_flat,
                dst_offsets=[token * H + my_head0, 0],
                src_offsets=[source_token * H + my_head0, 0],
                shape=[Q_SHARD_ROWS, HEAD_DIM], chunk_rows=Q_SHARD_ROWS, chunk_cols=HEAD_DIM,
            )
        pld.system.notify(target=q_signal, peer=peer, offsets=[my_rank, 0], value=1, op=pld.NotifyOp.AtomicAdd)
    return q_push_tid


@pl.jit.inline
def prepare_csa_output_rope(
    freqs_cos: pl.Tensor[[T, ROPE_DIM], pl.BF16],
    freqs_sin: pl.Tensor[[T, ROPE_DIM], pl.BF16],
    rope_cos_il: pl.Out[pl.Tensor[[T, ROPE_DIM], pl.FP32]],
    rope_sin_signed: pl.Out[pl.Tensor[[T, ROPE_DIM], pl.FP32]],
    rope_swap_idx: pl.Out[pl.Tensor[[H_TILE, ROPE_DIM], pl.INT32]],
):
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="rope_cs", allow_early_resolve=True):
        sw_ones = pl.full([H_TILE, ROPE_DIM], dtype=pl.FP32, value=1.0)
        sw_idx_f = pl.cast(pl.arange(0, [1, ROPE_DIM], dtype=pl.INT32), target_type=pl.FP32)
        sw_col = pl.col_expand_mul(sw_ones, sw_idx_f)
        sw_dup_i32 = pl.cast(pl.mul(sw_col, 0.5), target_type=pl.INT32, mode="trunc")
        sw_dup_f = pl.cast(sw_dup_i32, target_type=pl.FP32)
        sw_lane = pl.sub(sw_col, pl.mul(sw_dup_f, 2.0))                                           # j%2
        sw_swap_f = pl.sub(pl.add(sw_col, 1.0), pl.mul(sw_lane, 2.0))                             # j^1
        rope_swap_idx[0:H_TILE, 0:ROPE_DIM] = pl.cast(sw_swap_f, target_type=pl.INT32)

        cs_ones = pl.full([T, ROPE_DIM], dtype=pl.FP32, value=1.0)
        cs_idx_f = pl.cast(pl.arange(0, [1, ROPE_DIM], dtype=pl.INT32), target_type=pl.FP32)
        cs_col = pl.col_expand_mul(cs_ones, cs_idx_f)
        cs_dup_i32 = pl.cast(pl.mul(cs_col, 0.5), target_type=pl.INT32, mode="trunc")
        cs_dup_f = pl.cast(cs_dup_i32, target_type=pl.FP32)
        cs_dup_idx = pl.cast(cs_dup_f, target_type=pl.INT32)                                      # j>>1
        cs_lane = pl.sub(cs_col, pl.mul(cs_dup_f, 2.0))                                           # j%2
        cs_sign = pl.neg(pl.sub(pl.mul(cs_lane, 2.0), 1.0))                                       # [+1,-1,...] (conjugate)
        cs_cos = pl.cast(freqs_cos[0:T, 0:HALF_ROPE], target_type=pl.FP32)
        cs_sin = pl.cast(freqs_sin[0:T, 0:HALF_ROPE], target_type=pl.FP32)
        rope_cos_il[0:T, 0:ROPE_DIM] = pl.gather(cs_cos, dim=-1, index=cs_dup_idx)
        cs_sin_il = pl.gather(cs_sin, dim=-1, index=cs_dup_idx)
        rope_sin_signed[0:T, 0:ROPE_DIM] = pl.mul(cs_sin_il, cs_sign)


@pl.jit.inline
def sparse_attn_csa_packed(
    q_window: pld.DistributedTensor[[TOKEN_Q_ROWS, HEAD_DIM], pl.BF16],
    q_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    q_push_tid: pl.Scalar[pl.TASK_ID],
    ori_kv: pl.Tensor[[ORI_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    window_swa_indices: pl.Tensor[[T, WIN], pl.INT32],
    cmp_kv: pl.Tensor[[CMP_BLOCK_NUM_DYN, CSA_CMP_STORAGE_BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    cmp_block_table: pl.Tensor[[B, CMP_MAX_BLOCKS], pl.INT32],
    idx_topk: pl.Tensor[[T, INDEXER_SCORE_LEN], pl.INT32],
    position_ids: pl.Tensor[[T, 1], pl.INT32],
    attn_sink: pl.Tensor[[H], pl.FP32],
    freqs_cos: pl.Tensor[[T, ROPE_DIM], pl.BF16],
    freqs_sin: pl.Tensor[[T, ROPE_DIM], pl.BF16],
    o_packed: pl.Tensor[[O_GROUPS * T, O_GROUP_IN], pl.BF16],
    o_window: pld.DistributedTensor[[TOKEN_O_ROWS, O_SHARD_COLS], pl.BF16],
    o_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    token_id: pl.Scalar[pl.INT32],
    tok_epoch: pl.Scalar[pl.INT32],
    rope_cos_il: pl.Tensor[[T, ROPE_DIM], pl.FP32],
    rope_sin_signed: pl.Tensor[[T, ROPE_DIM], pl.FP32],
    rope_swap_idx: pl.Tensor[[H_TILE, ROPE_DIM], pl.INT32],
) -> pl.Scalar[pl.TASK_ID]:
    """Compute one logical token and publish its projection-group rows."""
    # Compressed index contract: -1 invalid, [0, ...) compressed KV slots.
    ori_block_num = pl.tensor.dim(ori_kv, 0)
    ori_kv_flat = pl.reshape(ori_kv, [ori_block_num * BLOCK_SIZE, HEAD_DIM])
    my_t = pl.cast(token_id, pl.INDEX)

    # WAR marker (pypto-lib#481): a scalar-driven gather_row does not mark ori_kv
    # add_inout, so the layer's KV writeback would lose its WAR edge against the
    # qk_pv gather read. add_inout is param-level, so this no-op self-copy suffices.
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="kv_touch", allow_early_resolve=True):
        ori_kv_flat[0:T, 0:HEAD_DIM] = ori_kv_flat[0:T, 0:HEAD_DIM]

    # This card plans only its own token, so qk_order holds SPARSE_BLOCKS items.
    sparse_bias = pl.create_tensor([1, CSA_PADDED_TOPK], dtype=pl.FP32)
    cmp_sparse_indices = pl.create_tensor([1, CSA_CMP_TOPK], dtype=pl.INT32)
    valid_block_mask = pl.create_tensor([1, CSA_SPARSE_BLOCKS], dtype=pl.INT32)
    qk_order = pl.create_tensor([QK_ITEMS], dtype=pl.INT32)
    with pl.at(
        level=pl.Level.CORE_GROUP, name_hint="csa_slots_build_valid_qk_plan", allow_early_resolve=True
    ) as qk_plan_tid:
        # Compressed slots [0, IDX_TOPK): masked copy for the owning token, keeping
        # raw iff 0 <= raw < floor((pos + 1) / COMPRESS_RATIO), as out = mask*(raw + 1) - 1.
        c_raw = pl.cast(idx_topk[my_t : my_t + 1, 0:IDX_TOPK], target_type=pl.FP32)
        c_pos = pl.read(position_ids, [my_t, 0])
        c_pos_i32 = pl.cast((c_pos + 1) // CSA_COMPRESS_RATIO, target_type=pl.INT32)
        c_pos_q = pl.cast(c_pos_i32, target_type=pl.FP32)
        c_upper_b = pl.mul(pl.full([1, IDX_TOPK], dtype=pl.FP32, value=1.0), c_pos_q)
        c_ge = pl.minimum(pl.maximum(pl.add(c_raw, CSA_CMP_GE_BIAS), 0.0), 1.0)
        c_lt = pl.minimum(pl.maximum(pl.sub(c_upper_b, c_raw), 0.0), 1.0)
        c_mask = pl.mul(c_ge, c_lt)
        c_out = pl.sub(pl.mul(c_mask, pl.add(c_raw, 1.0)), 1.0)
        cmp_sparse_indices[0:1, 0:IDX_TOPK] = pl.cast(c_out, target_type=pl.INT32)
        # Window blocks are always live; compressed blocks from the mask.
        for c_wb in pl.range(WIN_BLOCKS):
            pl.write(valid_block_mask, [0, c_wb], pl.cast(1, pl.INT32))
        c_blocks = pl.reshape(c_mask, [CSA_CMP_TOPK // CSA_ATTN_K_TILE, CSA_ATTN_K_TILE])
        c_blocks_valid = pl.row_max(c_blocks)
        for c_sb in pl.range(WIN_BLOCKS, CSA_SPARSE_BLOCKS):
            c_valid = pl.cast(pl.read(c_blocks_valid, [c_sb - WIN_BLOCKS, 0]), target_type=pl.INT32)
            pl.write(valid_block_mask, [0, c_sb], c_valid)

        # Additive softmax bias (0 valid / NEG_INF invalid) that qk_pv adds onto the
        # scaled scores, so invalid lanes exp to ~0 with no per-block mask multiply.
        v_win_f = pl.cast(window_swa_indices[my_t : my_t + 1, 0:WIN], target_type=pl.FP32)
        # Index contract: raw == -1 invalid, raw >= 0 valid. min(idx, 0) is -1 for
        # invalid / 0 for valid; * -NEG_INF gives NEG_INF / 0.
        v_win_valid = pl.minimum(pl.maximum(pl.add(v_win_f, 1.0), 0.0), 1.0)
        sparse_bias[0:1, 0:WIN] = pl.mul(pl.sub(v_win_valid, 1.0), -NEG_INF)
        sparse_bias[0:1, WIN:CSA_TOPK] = pl.mul(pl.minimum(c_out, 0.0), -NEG_INF)
        if CSA_PADDED_TOPK > CSA_TOPK:
            sparse_bias[0:1, CSA_TOPK:CSA_PADDED_TOPK] = pl.full(
                [1, CSA_PADDED_TOPK - CSA_TOPK], dtype=pl.FP32, value=NEG_INF
            )

        plan_w = pl.cast(0, pl.INDEX)
        # Pass 1: this card's non-empty tiles to the front of qk_order.
        for plan_sb in pl.range(CSA_SPARSE_BLOCKS):
            if pl.read(valid_block_mask, [0, plan_sb]) > 0:
                pl.write(qk_order, [plan_w], pl.cast(plan_sb, pl.INT32))
                plan_w = plan_w + 1
        # Pass 2: empty tiles appended to the tail.
        for plan_sb in pl.range(CSA_SPARSE_BLOCKS):
            if pl.read(valid_block_mask, [0, plan_sb]) <= 0:
                pl.write(qk_order, [plan_w], pl.cast(plan_sb, pl.INT32))
                plan_w = plan_w + 1

    # Land the transposed q before qk_pv reads it. Staged into a plain tensor so
    # the cube slices an ordinary operand; the copy is one [H, HEAD_DIM] tile.
    # Flagged so qk_pv can be staged speculatively: this is a producer-side hint
    # that releases the CONSUMER, not a request to early-dispatch the wait itself,
    # so it does not put a spinning wait ahead of the traffic it waits on. Without
    # it qk_pv has an unflagged direct producer and cannot be early-dispatched at
    # all, the plan scope's own flag notwithstanding.
    q_tok = pl.create_tensor([H, HEAD_DIM], dtype=pl.BF16)
    with pl.at(
        level=pl.Level.CORE_GROUP, name_hint="csa_q_a2a_wait", deps=[q_push_tid], allow_early_resolve=True
    ) as q_wait_tid:
        for q_src in pl.range(N_RANKS):
            pld.system.wait(
                signal=q_signal,
                offsets=[q_src, 0],
                expected=tok_epoch,
                cmp=pld.WaitCmp.Ge,
            )
        pl.store(pl.load(q_window, [(my_t % TOKENS_PER_RANK) * H, 0], [H, HEAD_DIM]), [0, 0], q_tok)

    # One lane per core over this card's own token's K tiles. Each lane gathers a
    # tile into L1 and runs every head against it, so the H axis rides the tile
    # that is already resident instead of costing another gather.
    cmp_block_num = pl.tensor.dim(cmp_kv, 0)
    cmp_kv_flat = pl.reshape(cmp_kv, [cmp_block_num * CSA_CMP_STORAGE_BLOCK_SIZE, HEAD_DIM])
    sparse_blk_mi = pl.create_tensor([CSA_SPARSE_BLOCKS * H, 1], dtype=pl.FP32)
    sparse_blk_li = pl.create_tensor([CSA_SPARSE_BLOCKS * H, 1], dtype=pl.FP32)
    sparse_blk_oi = pl.create_tensor([CSA_SPARSE_BLOCKS * H, HEAD_DIM], dtype=pl.FP32)

    with pl.spmd(
        NUM_QK_CORES, name_hint="qk_pv", deps=[qk_plan_tid, q_wait_tid], allow_early_resolve=True
    ) as qk_tid:
        qk_core = pl.tile.get_block_idx()
        qk_lane_iters = (QK_ITEMS - qk_core + NUM_QK_CORES - 1) // NUM_QK_CORES
        for qk_it in pl.range(qk_lane_iters):
            qk_flat = qk_core + qk_it * NUM_QK_CORES
            qk_sb = pl.cast(pl.read(qk_order, [qk_flat]), pl.INDEX)
            qk_b = my_t // S
            qk_s0 = qk_sb * CSA_ATTN_K_TILE
            for _ in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                qk_bias_row = sparse_bias[0:1, qk_s0 : qk_s0 + CSA_ATTN_K_TILE]
            qk_block_valid = pl.read(valid_block_mask, [0, qk_sb])
            qk_row = qk_sb * H
            if qk_block_valid > 0:
                qk_kv = pl.create_l1([CSA_ATTN_K_TILE, HEAD_DIM], pl.BF16)
                # Sliding-window rows of this tile: all ATTN_K_TILE of them for a
                # window tile, none for a compressed tile.
                qk_win_rows = pl.min(pl.max(WIN - qk_s0, 0), CSA_ATTN_K_TILE)
                if qk_win_rows > 0:
                    # Window rows are consecutive absolute positions and paged KV keeps a
                    # page's positions consecutive, so they form SWA_RUNS page-contiguous
                    # runs -- one multi-row gather each, row count via valid_shape.
                    qk_pos = pl.cast(pl.read(position_ids, [my_t, 0]), pl.INDEX)
                    qk_win_len = pl.min(qk_pos + 1, WIN)
                    qk_win_start = qk_pos - qk_win_len + 1
                    qk_run_rows = pl.min(pl.max(qk_win_len - qk_s0, 0), qk_win_rows)
                    qk_head = (qk_win_start + qk_s0) % BLOCK_SIZE
                    for qk_run in pl.unroll(SWA_RUNS):
                        qk_run_lo = pl.max(qk_run * BLOCK_SIZE - qk_head, 0)
                        qk_run_hi = pl.min((qk_run + 1) * BLOCK_SIZE - qk_head, qk_run_rows)
                        if qk_run_hi > qk_run_lo:
                            qk_run_raw = pl.read(window_swa_indices, [my_t, qk_s0 + qk_run_lo])
                            # An unmapped page (-1) falls back to row 0 like the tail below
                            # -- every such slot is NEG_INF-masked by sparse_bias.
                            qk_run_src = pl.cast(pl.max(qk_run_raw, 0), pl.INDEX)
                            qk_kv = pl.gather_row(
                                qk_kv,
                                ori_kv_flat,
                                [qk_run_lo, 0],
                                [qk_run_src, 0],
                                [CSA_ATTN_K_TILE, HEAD_DIM],
                                valid_shape=[qk_run_hi - qk_run_lo, HEAD_DIM],
                            )
                    qk_tail_n = qk_win_rows - qk_run_rows
                    if qk_tail_n > 0:
                        # Slots past the visible window still need finite data so their
                        # NEG_INF-biased lanes exp to ~0 instead of reading stale L1.
                        qk_kv = pl.gather_row(
                            qk_kv,
                            ori_kv_flat,
                            [qk_run_rows, 0],
                            [0, 0],
                            [CSA_ATTN_K_TILE, HEAD_DIM],
                            valid_shape=[qk_tail_n, HEAD_DIM],
                        )
                # Compressed rows stay per-row: the indexer top-k slots are scattered.
                for qk_r in pl.range(qk_win_rows, CSA_ATTN_K_TILE):
                    qk_cmp_k = qk_s0 + qk_r - WIN
                    if qk_cmp_k < CSA_CMP_TOPK:
                        qk_ridx = pl.read(cmp_sparse_indices, [0, qk_cmp_k])
                        if qk_ridx >= 0:
                            qk_slot = qk_ridx
                            qk_cblk = pl.cast(
                                pl.read(
                                    cmp_block_table,
                                    [qk_b, qk_slot // CSA_CMP_STORAGE_BLOCK_SIZE],
                                ),
                                pl.INDEX,
                            )
                            qk_csrc = qk_cblk * CSA_CMP_STORAGE_BLOCK_SIZE + qk_slot % CSA_CMP_STORAGE_BLOCK_SIZE
                            qk_kv = pl.gather_row(qk_kv, cmp_kv_flat, [qk_r, 0], [qk_csrc, 0], [1, HEAD_DIM])
                        else:
                            qk_kv = pl.gather_row(qk_kv, ori_kv_flat, [qk_r, 0], [0, 0], [1, HEAD_DIM])
                    else:
                        qk_kv = pl.gather_row(qk_kv, ori_kv_flat, [qk_r, 0], [0, 0], [1, HEAD_DIM])

                # All H heads run against the resident tile, QK_M_TILE rows per
                # matmul. One token per card fills the cube's 16-row box exactly,
                # so no box carries padding rows.
                for qk_hb in pl.pipeline(QK_HEAD_TILES, stage=2):
                    qk_h0 = qk_hb * CSA_QK_M_TILE
                    qk_q_tile = q_tok[qk_h0 : qk_h0 + CSA_QK_M_TILE, 0:HEAD_DIM]
                    qk_raw = pl.matmul(qk_q_tile, qk_kv, b_trans=True, out_dtype=pl.FP32)
                    for qk_aiv in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                        qk_shard = pl.aiv_shard(qk_raw)
                        qk_scaled = pl.mul(qk_shard, SOFTMAX_SCALE)
                        qk_scores = pl.col_expand_add(qk_scaled, qk_bias_row)
                        qk_mi = pl.row_max(qk_scores)
                        qk_shifted = pl.row_expand_sub(qk_scores, qk_mi)
                        qk_exp = pl.exp(qk_shifted)
                        qk_li = pl.row_sum(qk_exp)
                        qk_exp_bf16 = pl.cast(qk_exp, target_type=pl.BF16, mode="rint")
                        qk_exp_full = pl.aic_gather(qk_exp_bf16)
                        qk_vrow = qk_row + qk_h0 + pl.cast(qk_aiv * QK_AIV_TILE, pl.INDEX)
                        sparse_blk_mi[qk_vrow : qk_vrow + QK_AIV_TILE, 0:1] = qk_mi
                        sparse_blk_li[qk_vrow : qk_vrow + QK_AIV_TILE, 0:1] = qk_li
                    qk_oi = pl.matmul(qk_exp_full, qk_kv, out_dtype=pl.FP32)
                    qk_hrow = qk_row + qk_h0
                    sparse_blk_oi[qk_hrow : qk_hrow + CSA_QK_M_TILE, 0:HEAD_DIM] = qk_oi
            else:
                for qk_zero_aiv in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                    if qk_zero_aiv == 0:
                        qk_oi_zero = pl.full([CSA_QK_M_TILE, HEAD_DIM], dtype=pl.FP32, value=0.0)
                        for qk_hb in pl.range(QK_HEAD_TILES):
                            qk_hrow = qk_row + qk_hb * CSA_QK_M_TILE
                            for qk_hr in pl.range(CSA_QK_M_TILE):
                                pl.write(sparse_blk_mi, [qk_hrow + qk_hr, 0], -3.0e38)
                                pl.write(sparse_blk_li, [qk_hrow + qk_hr, 0], 0.0)
                            sparse_blk_oi[qk_hrow : qk_hrow + CSA_QK_M_TILE, 0:HEAD_DIM] = qk_oi_zero

    # Online-softmax merge across this token's sparse-K tiles, sink-norm, then fused
    # inverse RoPE, one spmd block per head tile. A block covers exactly one output
    # group, so its store is one contiguous O_GROUP_IN row of the push buffer.
    o_tok = pl.create_tensor([O_GROUPS, O_SHARD_COLS], dtype=pl.BF16)
    with pl.spmd(H // H_TILE, name_hint="merge_norm", allow_early_resolve=True) as merge_tid:
        m_g = pl.tile.get_block_idx()
        m_h0 = m_g * H_TILE
        m_mi = sparse_blk_mi[m_h0 : m_h0 + H_TILE, 0:1]
        m_li = sparse_blk_li[m_h0 : m_h0 + H_TILE, 0:1]
        m_oi = sparse_blk_oi[m_h0 : m_h0 + H_TILE, 0:HEAD_DIM]

        for m_sb in pl.pipeline(1, CSA_SPARSE_BLOCKS, stage=2):
            m_row = m_sb * H + m_h0
            m_cur_mi = sparse_blk_mi[m_row : m_row + H_TILE, 0:1]
            m_cur_li = sparse_blk_li[m_row : m_row + H_TILE, 0:1]
            m_cur_oi = sparse_blk_oi[m_row : m_row + H_TILE, 0:HEAD_DIM]
            m_mi_new = pl.maximum(m_mi, m_cur_mi)
            m_alpha = pl.exp(pl.sub(m_mi, m_mi_new))
            m_beta = pl.exp(pl.sub(m_cur_mi, m_mi_new))
            m_li = pl.add(pl.mul(m_alpha, m_li), pl.mul(m_beta, m_cur_li))
            m_oi = pl.add(pl.row_expand_mul(m_oi, m_alpha), pl.row_expand_mul(m_cur_oi, m_beta))
            m_mi = m_mi_new

        n_sink_bias = pl.reshape(attn_sink[m_h0 : m_h0 + H_TILE], [H_TILE, 1])
        n_sink_tile = pl.add(pl.sub(m_mi, m_mi), n_sink_bias)
        n_denom = pl.add(m_li, pl.exp(pl.sub(n_sink_tile, m_mi)))
        n_full = pl.row_expand_div(m_oi, n_denom)[0:H_TILE, 0:HEAD_DIM]
        n_bf16 = pl.cast(n_full, target_type=pl.BF16, mode="rint")

        # Inverse RoPE on this head-tile's fp32 rope segment. cos_il / sign*sin are
        # head-invariant for this card's token, so col_expand them over the H_TILE
        # head rows; rope_swap_idx (j^1) pairs the interleaved real/imag lanes.
        m_rope = n_full[0:H_TILE, NOPE_DIM:HEAD_DIM]
        m_cos_il = rope_cos_il[my_t : my_t + 1, 0:ROPE_DIM]
        m_sin_signed = rope_sin_signed[my_t : my_t + 1, 0:ROPE_DIM]
        m_swapped = pl.gather(m_rope, dim=-1, index=rope_swap_idx[0:H_TILE, 0:ROPE_DIM])
        m_rot = pl.add(pl.col_expand_mul(m_rope, m_cos_il), pl.col_expand_mul(m_swapped, m_sin_signed))
        n_rope_bf16 = pl.cast(m_rot, target_type=pl.BF16, mode="rint")
        n_full_bf16 = pl.concat(n_bf16[:, :NOPE_DIM], n_rope_bf16)

        for n_hi in pl.unroll(H_TILE):
            n_col = n_hi * HEAD_DIM
            # Nope and inverse-RoPE halves concatenated on chip: one contiguous store.
            o_tok[m_g : m_g + 1, n_col : n_col + HEAD_DIM] = n_full_bf16[n_hi : n_hi + 1, :]

        # Publish this logical group's token row to its physical owner.
        pld.tensor.put(
            dst=o_window,
            peer=m_g // GROUPS_PER_RANK,
            src=o_tok,
            dst_offsets=[(m_g % GROUPS_PER_RANK) * T + my_t, 0],
            src_offsets=[m_g, 0],
            shape=[1, O_SHARD_COLS],
            chunk_rows=1,
            chunk_cols=O_SHARD_COLS,
        )
        pld.system.notify(
            target=o_signal,
            peer=m_g // GROUPS_PER_RANK,
            offsets=[my_t // TOKENS_PER_RANK, 0],
            value=1,
            op=pld.NotifyOp.AtomicAdd,
        )

    return merge_tid


@pl.jit.inline
def csa_o_all_to_all_wait(
    o_window: pld.DistributedTensor[[TOKEN_O_ROWS, O_SHARD_COLS], pl.BF16],
    o_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    o_packed: pl.Tensor[[O_GROUPS * T, O_GROUP_IN], pl.BF16],
    my_rank: pl.Scalar[pl.INT32],
    tok_epoch: pl.Scalar[pl.INT32],
    token_done: pl.Array[TOKENS_PER_RANK, pl.TASK_ID],
) -> pl.Scalar[pl.TASK_ID]:
    """Land every local group after all ranks publish all their token rows."""
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="csa_o_a2a_wait", deps=[token_done], allow_early_resolve=True) as o_wait_tid:
        for source_rank in pl.range(N_RANKS):
            pld.system.wait(
                signal=o_signal, offsets=[source_rank, 0],
                expected=tok_epoch * TOKENS_PER_RANK * GROUPS_PER_RANK, cmp=pld.WaitCmp.Ge,
            )
        for local_group in pl.range(GROUPS_PER_RANK):
            source_row = local_group * T
            group_id = pl.cast(my_rank, pl.INDEX) * GROUPS_PER_RANK + local_group
            landed = pl.load(o_window, [source_row, 0], [T, O_SHARD_COLS])
            pl.store(landed, [group_id * T, 0], o_packed)
    return o_wait_tid


# The replicated single-card `sparse_attn_csa` / `sparse_attn_test` entries are
# dropped in this variant: this leaf uses the layer's communication windows
# and is qualified through the composed distributed entry.


# No `__main__` entry: this variant is exercised only through decode_layer.py,
# which owns the comm windows the token shard is built on.


if __package__:
    from .decode_shapes import DECODE_CONFIG as M
    from .config import INT8_SCALE_MAX, INT8_AMAX_EPS
else:
    from decode_shapes import DECODE_CONFIG as M
    from config import INT8_SCALE_MAX, INT8_AMAX_EPS
if __package__:
    from .decode_shapes import (
        DECODE_BATCH,
        DECODE_SEQ,
        BLOCK_SIZE,
        DECODE_CMP_BLOCK_NUM,
        DECODE_ORI_BLOCK_NUM,
        KV_CMP_MAX_BLOCKS,
        KV_ORI_MAX_BLOCKS,
    )
else:
    from decode_shapes import DECODE_BATCH, DECODE_SEQ, BLOCK_SIZE, DECODE_CMP_BLOCK_NUM, DECODE_ORI_BLOCK_NUM, KV_CMP_MAX_BLOCKS, KV_ORI_MAX_BLOCKS


# Dynamic shape variables.

# model config
# Attention is head-sharded: card `my_rank` computes group `my_rank`'s
# heads, which are exactly the o_packed rows its own o_proj shard reads.
HCA_H_LOCAL = HEADS_PER_GROUP

HCA_COMPRESS_RATIO = 128
HCA_CMP_STORAGE_BLOCK_SIZE = BLOCK_SIZE // HCA_COMPRESS_RATIO

# paged KV cache

# tiling
VALID_TOKEN_TILE = 8
HCA_QK_M_TILE = 8            # qk_pv real M rows == one card's heads
# The cube addresses Acc in 16x16 fractal boxes, so an 8-head slice must
# occupy a 16-row box with 8 valid rows -- half of every qk/pv box is
# padding. That is the shard's tax on this kernel.
HCA_ATTN_K_TILE = 128

# Compressed-cache capacity: the ratio-128 layer has no indexer, so its compressed
# tail is the deterministic full compressed cache, one slot per COMPRESS_RATIO
# tokens. `index_topk` is the ratio-4 indexer's budget and does NOT bound this.
CMP_CAPACITY = MAX_SEQ_LEN // HCA_COMPRESS_RATIO
# Rounded up to a whole sparse block so TOPK needs no padding (PADDED_TOPK == TOPK).
HCA_CMP_TOPK = ((CMP_CAPACITY + HCA_ATTN_K_TILE - 1) // HCA_ATTN_K_TILE) * HCA_ATTN_K_TILE
HCA_TOPK = WIN + HCA_CMP_TOPK    # cache-first window slots + the ratio-128 compressed tail
# Floor to 2: a single sparse-K block miscompiles in pypto (S-stride cross-token
# output mixup); a 2-block build with an all-invalid 2nd block is bit-exact.
HCA_SPARSE_BLOCKS = max(2, (HCA_TOPK + HCA_ATTN_K_TILE - 1) // HCA_ATTN_K_TILE)
HCA_PADDED_TOPK = HCA_SPARSE_BLOCKS * HCA_ATTN_K_TILE
assert WIN == HCA_ATTN_K_TILE, f"HCA window tile requires WIN ({WIN}) == ATTN_K_TILE ({HCA_ATTN_K_TILE})"
assert WIN == BLOCK_SIZE, "a window spans at most two paged blocks only while WIN == BLOCK_SIZE"


@pl.jit.inline
def prepare_hca_output_rope(
    freqs_cos: pl.Tensor[[T, ROPE_DIM], pl.BF16],
    freqs_sin: pl.Tensor[[T, ROPE_DIM], pl.BF16],
    rope_cos_il: pl.Out[pl.Tensor[[T, ROPE_DIM], pl.FP32]],
    rope_sin_signed: pl.Out[pl.Tensor[[T, ROPE_DIM], pl.FP32]],
    rope_swap_idx: pl.Out[pl.Tensor[[H_TILE, ROPE_DIM], pl.INT32]],
):
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="rope_swap", allow_early_resolve=True):
        sw_col = pl.col_expand_mul(
            pl.full([H_TILE, ROPE_DIM], dtype=pl.FP32, value=1.0),
            pl.cast(pl.arange(0, [1, ROPE_DIM], dtype=pl.INT32), target_type=pl.FP32))
        sw_dup_f = pl.cast(pl.cast(pl.mul(sw_col, 0.5), target_type=pl.INT32, mode="trunc"), target_type=pl.FP32)
        sw_lane = pl.sub(sw_col, pl.mul(sw_dup_f, 2.0))                                           # j%2
        rope_swap_idx[0:H_TILE, 0:ROPE_DIM] = pl.cast(
            pl.sub(pl.add(sw_col, 1.0), pl.mul(sw_lane, 2.0)), target_type=pl.INT32)              # j^1
    for cp in pl.spmd(HALF_ROPE // ROPE_TILE, name_hint="rope_cs", allow_early_resolve=True):
        cp_r0 = cp * ROPE_TILE
        cp_c0 = 2 * cp_r0
        cs_col = pl.col_expand_mul(
            pl.full([T, ROPE_INTERLEAVE_TILE], dtype=pl.FP32, value=1.0),
            pl.cast(pl.arange(0, [1, ROPE_INTERLEAVE_TILE], dtype=pl.INT32), target_type=pl.FP32))
        cs_dup_f = pl.cast(pl.cast(pl.mul(cs_col, 0.5), target_type=pl.INT32, mode="trunc"), target_type=pl.FP32)
        cs_dup_idx = pl.cast(cs_dup_f, target_type=pl.INT32)                                      # j>>1
        cs_lane = pl.sub(cs_col, pl.mul(cs_dup_f, 2.0))                                           # j%2
        cs_sign = pl.neg(pl.sub(pl.mul(cs_lane, 2.0), 1.0))                                       # [+1,-1,...] (conjugate)
        cs_cos = pl.cast(freqs_cos[0:T, cp_r0 : cp_r0 + ROPE_TILE], target_type=pl.FP32)
        cs_sin = pl.cast(freqs_sin[0:T, cp_r0 : cp_r0 + ROPE_TILE], target_type=pl.FP32)
        rope_cos_il[0:T, cp_c0 : cp_c0 + ROPE_INTERLEAVE_TILE] = pl.gather(cs_cos, dim=-1, index=cs_dup_idx)
        rope_sin_signed[0:T, cp_c0 : cp_c0 + ROPE_INTERLEAVE_TILE] = pl.mul(
            pl.gather(cs_sin, dim=-1, index=cs_dup_idx), cs_sign)


@pl.jit.inline
def sparse_attn_hca_packed(
    q: pl.Tensor[[T, H, HEAD_DIM], pl.BF16],
    ori_kv: pl.Tensor[[ORI_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    window_swa_indices: pl.Tensor[[T, WIN], pl.INT32],
    window_swa_lens: pl.Tensor[[T], pl.INT32],
    cmp_kv: pl.Tensor[[CMP_BLOCK_NUM_DYN, HCA_CMP_STORAGE_BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    cmp_block_table: pl.Tensor[[B, CMP_MAX_BLOCKS], pl.INT32],
    cmp_seq_lens: pl.Tensor[[T], pl.INT32],
    attn_sink: pl.Tensor[[H], pl.FP32],
    freqs_cos: pl.Tensor[[T, ROPE_DIM], pl.BF16],
    freqs_sin: pl.Tensor[[T, ROPE_DIM], pl.BF16],
    o_packed: pl.Tensor[[O_GROUPS * T, O_GROUP_IN], pl.BF16],
    my_rank: pl.Scalar[pl.INT32],
    rope_cos_il: pl.Tensor[[T, ROPE_DIM], pl.FP32],
    rope_sin_signed: pl.Tensor[[T, ROPE_DIM], pl.FP32],
    rope_swap_idx: pl.Tensor[[H_TILE, ROPE_DIM], pl.INT32],
) -> pl.Scalar[pl.TASK_ID]:
    """Sparse decode attention over the compressed + window cache, and inverse RoPE, up to the packed head output.

    Split out so the output projection can be swapped for the TP-by-group form
    without duplicating the attention body. Returns merge_norm's TaskId, which the
    projection depends on.
    """
    ori_block_num = pl.tensor.dim(ori_kv, 0)
    cmp_block_num = pl.tensor.dim(cmp_kv, 0)
    ori_kv_flat = pl.reshape(ori_kv, [ori_block_num * BLOCK_SIZE, HEAD_DIM])
    cmp_kv_flat = pl.reshape(cmp_kv, [cmp_block_num * HCA_CMP_STORAGE_BLOCK_SIZE, HEAD_DIM])
    cmp_run_bases = pl.create_tensor([B, HCA_CMP_TOPK // HCA_ATTN_K_TILE, 3], dtype=pl.INT32)
    for plan_b in pl.spmd(B, name_hint="hca_page_runs", allow_early_resolve=True):
        plan_last_t = plan_b * S + S - 1
        plan_length = pl.cast(pl.read(cmp_seq_lens, [plan_last_t]), pl.INDEX)
        plan_blocks = (plan_length + HCA_ATTN_K_TILE - 1) // HCA_ATTN_K_TILE
        plan_cols_i32 = pl.arange(0, [1, HCA_ATTN_K_TILE], dtype=pl.INT32)
        plan_cols = pl.cast(plan_cols_i32, target_type=pl.FP32)
        for plan_cb in pl.range(plan_blocks):
            plan_c0 = plan_cb * HCA_ATTN_K_TILE
            plan_rows = pl.min(HCA_ATTN_K_TILE, plan_length - plan_c0)
            plan_first = pl.read(cmp_block_table, [plan_b, plan_c0])
            plan_pages_i32 = pl.slice(
                cmp_block_table, [1, HCA_ATTN_K_TILE], [plan_b, plan_c0], valid_shape=[1, plan_rows]
            )
            plan_pages = pl.cast(plan_pages_i32, target_type=pl.FP32)
            plan_expected = pl.add(plan_cols, pl.cast(plan_first, pl.FP32))
            plan_delta = pl.abs(pl.sub(plan_pages, plan_expected))
            plan_delta_valid = pl.set_validshape(plan_delta, 1, plan_rows)
            plan_delta_padded = pl.fillpad(plan_delta_valid, pad_value=pl.PadValue.zero)
            plan_delta_rows = pl.col_expand(
                pl.full([8, HCA_ATTN_K_TILE], dtype=pl.FP32, value=0.0), plan_delta_padded
            )
            plan_error = pl.row_max(plan_delta_rows)
            plan_base = pl.cast(-1, pl.INT32)
            plan_next_base = pl.cast(-1, pl.INT32)
            plan_split = plan_rows
            physical_limit = cmp_block_num * HCA_CMP_STORAGE_BLOCK_SIZE
            if pl.read(plan_error, [0, 0]) == 0.0:
                if plan_first >= 0 and plan_first + plan_rows <= physical_limit:
                    plan_base = plan_first
            else:
                # Cache pages may wrap inside a block. Find the first logical
                # mismatch, then validate both complete runs before using DMA.
                bad = pl.minimum(plan_delta_padded, 1.0)
                reverse = pl.add(pl.mul(plan_cols, -1.0), 128.0)
                ranked_bad = pl.mul(reverse, bad)
                ranked_rows = pl.col_expand(
                    pl.full([8, HCA_ATTN_K_TILE], dtype=pl.FP32, value=0.0), ranked_bad
                )
                max_rank = pl.cast(pl.read(pl.row_max(ranked_rows), [0, 0]), pl.INT32)
                split = HCA_ATTN_K_TILE - pl.cast(max_rank, pl.INDEX)
                last = pl.read(cmp_block_table, [plan_b, plan_c0 + plan_rows - 1])
                second = pl.cast(last, pl.INDEX) - (plan_rows - split - 1)
                if split > 0 and split < plan_rows and plan_first >= 0 and second >= 0:
                    if plan_first + split <= physical_limit and second + plan_rows - split <= physical_limit:
                        first_mask = pl.minimum(
                            pl.maximum(
                                pl.add(pl.mul(plan_cols, -1.0), pl.cast(pl.cast(split, pl.INT32), pl.FP32)),
                                0.0,
                            ),
                            1.0,
                        )
                        second_offset = pl.cast(pl.cast(second - split, pl.INT32), pl.FP32)
                        gap = pl.cast(pl.cast(plan_first - second + split, pl.INT32), pl.FP32)
                        expected = pl.add(pl.add(plan_cols, second_offset), pl.mul(first_mask, gap))
                        error = pl.abs(pl.sub(plan_pages, expected))
                        masked = pl.fillpad(pl.set_validshape(error, 1, plan_rows), pad_value=pl.PadValue.zero)
                        error_rows = pl.col_expand(
                            pl.full([8, HCA_ATTN_K_TILE], dtype=pl.FP32, value=0.0), masked
                        )
                        if pl.read(pl.row_max(error_rows), [0, 0]) == 0.0:
                            plan_base = plan_first
                            plan_next_base = pl.cast(second, pl.INT32)
                            plan_split = split
            pl.write(cmp_run_bases, [plan_b, plan_cb, 0], plan_base)
            pl.write(cmp_run_bases, [plan_b, plan_cb, 1], plan_next_base)
            pl.write(cmp_run_bases, [plan_b, plan_cb, 2], pl.cast(plan_split, pl.INT32))
    q_flat = pl.reshape(q, [T * H, HEAD_DIM])
    head_base = pl.cast(my_rank, pl.INDEX) * HCA_H_LOCAL
    # Each merge reads its own partials and publishes its own token rows.
    cohort_tokens = T // COHORT_COUNT
    qk_blocks = NUM_QK_CORES // COHORT_COUNT
    merge_tids = pl.array.create(COHORT_COUNT, pl.TASK_ID)
    for cohort in pl.range(COHORT_COUNT):
        first_token = cohort * cohort_tokens
        first_packed_row = pl.cast(my_rank, pl.INDEX) * T + first_token
        packed_cohort = pl.slice(o_packed, [cohort_tokens, O_GROUP_IN], [first_packed_row, 0])
        partial_rows = cohort_tokens * QK_M_BOX * HCA_SPARSE_BLOCKS
        sparse_blk_mi = pl.create_tensor([partial_rows, 1], dtype=pl.FP32)
        sparse_blk_li = pl.create_tensor([partial_rows, 1], dtype=pl.FP32)
        sparse_blk_oi = pl.create_tensor([partial_rows, HEAD_DIM], dtype=pl.FP32)

        with pl.spmd(qk_blocks, name_hint="qk_pv", allow_early_resolve=True) as qk_tid:
            qk_core = pl.tile.get_block_idx()
            for qk_b in pl.range(B):
                if HCA_SPARSE_BLOCKS == 2:
                    qk_request_blocks = pl.cast(HCA_SPARSE_BLOCKS, pl.INDEX)
                else:
                    qk_last_t = qk_b * S + S - 1
                    qk_last_len = pl.cast(pl.read(cmp_seq_lens, [qk_last_t]), pl.INDEX)
                    qk_request_blocks = 1 + (qk_last_len + HCA_ATTN_K_TILE - 1) // HCA_ATTN_K_TILE
                qk_tokens = S // COHORT_COUNT
                qk_items = qk_tokens * qk_request_blocks
                qk_lane_iters = pl.max((qk_items - qk_core + qk_blocks - 1) // qk_blocks, 0)
                for qk_it in pl.range(qk_lane_iters):
                    qk_work = qk_core + qk_it * qk_blocks
                    qk_t = qk_b * S + first_token + qk_work % qk_tokens
                    qk_sb = qk_work // qk_tokens
                    qk_cmp_len = pl.cast(pl.read(cmp_seq_lens, [qk_t]), pl.INDEX)
                    qk_live_blocks = 1 + (qk_cmp_len + HCA_ATTN_K_TILE - 1) // HCA_ATTN_K_TILE
                    qk_cmp_flag = pl.min(qk_sb, 1)
                    qk_window_len = pl.cast(pl.read(window_swa_lens, [qk_t]), pl.INDEX)
                    qk_cmp_rows = pl.min(HCA_ATTN_K_TILE, pl.max(qk_cmp_len - (qk_sb - 1) * HCA_ATTN_K_TILE, 0))
                    qk_valid = (
                        pl.min(WIN, pl.max(qk_window_len, 0)) * (1 - qk_cmp_flag) + qk_cmp_rows * qk_cmp_flag
                    )
                    if qk_sb < qk_live_blocks:
                        qk_token_base = (qk_t - first_token) * QK_M_BOX * HCA_SPARSE_BLOCKS
                        qk_kv = pl.create_l1([HCA_ATTN_K_TILE, HEAD_DIM], pl.BF16)
                        qk_columns = pl.create_tensor([1, HCA_ATTN_K_TILE], dtype=pl.FP32)
                        qk_has_holes = pl.cast(0, pl.INT32)
                        if qk_sb == 0:
                            qk_slot0 = pl.max(pl.read(window_swa_indices, [qk_t, 0]), 0)
                            qk_r = qk_slot0 % BLOCK_SIZE
                            qk_head = WIN - qk_r
                            qk_blk1 = pl.max(pl.read(window_swa_indices, [qk_t, qk_head % WIN]), 0)
                            qk_len = pl.min(pl.max(pl.read(window_swa_lens, [qk_t]), 0), WIN)
                            qk_src0 = pl.cast(qk_slot0, pl.INDEX)
                            qk_kv = pl.gather_row(
                                qk_kv,
                                ori_kv_flat,
                                [0, 0],
                                [qk_src0, 0],
                                [HCA_ATTN_K_TILE, HEAD_DIM],
                                valid_shape=[qk_head, HEAD_DIM],
                            )
                            if qk_r > 0:
                                qk_src1 = pl.cast(qk_blk1, pl.INDEX)
                                qk_kv = pl.gather_row(
                                    qk_kv,
                                    ori_kv_flat,
                                    [qk_head, 0],
                                    [qk_src1, 0],
                                    [HCA_ATTN_K_TILE, HEAD_DIM],
                                    valid_shape=[qk_r, HEAD_DIM],
                                )
                            qk_tail = WIN - qk_len
                            if qk_tail > 0:
                                # Fill the cold-start tail from the oldest visible row.
                                for qk_fill in pl.range(qk_tail):
                                    qk_kv = pl.gather_row(
                                        qk_kv, ori_kv_flat, [qk_len + qk_fill, 0], [qk_src0, 0], [1, HEAD_DIM]
                                    )
                        else:
                            qk_col0 = (qk_sb - 1) * HCA_ATTN_K_TILE
                            qk_base_i32 = pl.read(cmp_run_bases, [qk_b, qk_sb - 1, 0])
                            if qk_base_i32 >= 0:
                                qk_base = pl.cast(qk_base_i32, pl.INDEX)
                                qk_cut = pl.cast(pl.read(cmp_run_bases, [qk_b, qk_sb - 1, 2]), pl.INDEX)
                                run0_rows = pl.min(qk_cut, qk_valid)
                                qk_kv = pl.gather_row(
                                    qk_kv,
                                    cmp_kv_flat,
                                    [0, 0],
                                    [qk_base, 0],
                                    [HCA_ATTN_K_TILE, HEAD_DIM],
                                    valid_shape=[run0_rows, HEAD_DIM],
                                )
                                if run0_rows < qk_valid:
                                    qk_base1 = pl.cast(pl.read(cmp_run_bases, [qk_b, qk_sb - 1, 1]), pl.INDEX)
                                    qk_kv = pl.gather_row(
                                        qk_kv,
                                        cmp_kv_flat,
                                        [run0_rows, 0],
                                        [qk_base1, 0],
                                        [HCA_ATTN_K_TILE, HEAD_DIM],
                                        valid_shape=[qk_valid - run0_rows, HEAD_DIM],
                                    )
                                qk_pad_rows = HCA_ATTN_K_TILE - qk_valid
                                if qk_pad_rows > 0:
                                    qk_pad_src0 = pl.cast(pl.read(window_swa_indices, [qk_t, 0]), pl.INDEX)
                                    qk_pad_head = pl.min(qk_pad_rows, BLOCK_SIZE - qk_pad_src0 % BLOCK_SIZE)
                                    qk_kv = pl.gather_row(
                                        qk_kv,
                                        ori_kv_flat,
                                        [qk_valid, 0],
                                        [qk_pad_src0, 0],
                                        [HCA_ATTN_K_TILE, HEAD_DIM],
                                        valid_shape=[qk_pad_head, HEAD_DIM],
                                    )
                                    if qk_pad_rows > qk_pad_head:
                                        qk_pad_src1 = pl.cast(
                                            pl.read(window_swa_indices, [qk_t, qk_pad_head]), pl.INDEX
                                        )
                                        qk_kv = pl.gather_row(
                                            qk_kv,
                                            ori_kv_flat,
                                            [qk_valid + qk_pad_head, 0],
                                            [qk_pad_src1, 0],
                                            [HCA_ATTN_K_TILE, HEAD_DIM],
                                            valid_shape=[qk_pad_rows - qk_pad_head, HEAD_DIM],
                                        )
                            else:
                                qk_columns[:, :] = pl.full([1, HCA_ATTN_K_TILE], dtype=pl.FP32, value=1.0)
                                qk_first_src = pl.read(cmp_block_table, [qk_b, qk_col0])
                                for qk_cr in pl.range(HCA_ATTN_K_TILE):
                                    qk_cs = qk_first_src
                                    if qk_cr < qk_valid:
                                        qk_cs = pl.read(cmp_block_table, [qk_b, qk_col0 + qk_cr])
                                    if qk_cs >= 0 and qk_cs < cmp_block_num * HCA_CMP_STORAGE_BLOCK_SIZE:
                                        qk_src = pl.cast(qk_cs, pl.INDEX)
                                        qk_kv = pl.gather_row(
                                            qk_kv, cmp_kv_flat, [qk_cr, 0], [qk_src, 0], [1, HEAD_DIM]
                                        )
                                    else:
                                        qk_safe_row = qk_t * H + head_base
                                        qk_kv = pl.gather_row(
                                            qk_kv, q_flat, [qk_cr, 0], [qk_safe_row, 0], [1, HEAD_DIM]
                                        )
                                        if qk_cr < qk_valid:
                                            pl.write(qk_columns, [0, qk_cr], 0.0)
                                            qk_has_holes = pl.cast(1, pl.INT32)
                        for qk_hb in pl.pipeline(HCA_H_LOCAL // HCA_QK_M_TILE, stage=2):
                            qk_h0 = qk_hb * HCA_QK_M_TILE
                            qk_head_row = qk_t * H + head_base + qk_h0
                            qk_q_tile = pl.slice(
                                q_flat, [QK_M_BOX, HEAD_DIM], [qk_head_row, 0], valid_shape=[HCA_QK_M_TILE, HEAD_DIM]
                            )
                            qk_raw = pl.matmul(qk_q_tile, qk_kv, b_trans=True, out_dtype=pl.FP32)
                            qk_scaled = pl.mul(qk_raw, SOFTMAX_SCALE)
                            qk_scores_valid = pl.set_validshape(qk_scaled, HCA_QK_M_TILE, qk_valid)
                            qk_scores_padded = pl.fillpad(qk_scores_valid, pad_value=pl.PadValue.min)
                            qk_scores = pl.set_validshape(qk_scores_padded, HCA_QK_M_TILE, HCA_ATTN_K_TILE)
                            qk_row = qk_token_base + qk_sb * QK_M_BOX
                            if qk_has_holes != 0:
                                qk_bias = pl.mul(pl.sub(qk_columns, 1.0), -NEG_INF)
                                masked_scores = pl.col_expand_add(qk_scores, qk_bias)
                                masked_mi = pl.row_max(masked_scores)
                                masked_exp = pl.exp(pl.row_expand_sub(masked_scores, masked_mi))
                                masked_exp = pl.col_expand_mul(masked_exp, qk_columns)
                                masked_li = pl.row_sum(masked_exp)
                                masked_prob = pl.cast(masked_exp, target_type=pl.BF16, mode="rint")
                                masked_oi = pl.matmul(masked_prob, qk_kv, out_dtype=pl.FP32)
                                sparse_blk_mi[qk_row : qk_row + QK_M_BOX, 0:1] = masked_mi
                                sparse_blk_li[qk_row : qk_row + QK_M_BOX, 0:1] = masked_li
                                sparse_blk_oi[qk_row : qk_row + QK_M_BOX, 0:HEAD_DIM] = masked_oi
                            else:
                                qk_mi = pl.row_max(qk_scores)
                                qk_exp = pl.exp(pl.row_expand_sub(qk_scores, qk_mi))
                                qk_li = pl.row_sum(qk_exp)
                                qk_exp_bf16 = pl.cast(qk_exp, target_type=pl.BF16, mode="rint")
                                qk_oi = pl.matmul(qk_exp_bf16, qk_kv, out_dtype=pl.FP32)
                                sparse_blk_mi[qk_row : qk_row + QK_M_BOX, 0:1] = qk_mi
                                sparse_blk_li[qk_row : qk_row + QK_M_BOX, 0:1] = qk_li
                                sparse_blk_oi[qk_row : qk_row + QK_M_BOX, 0:HEAD_DIM] = qk_oi

        # Online-softmax merge across sparse-K tiles, sink-norm, then fused inverse RoPE.
        # One spmd block per (token, head-tile) -- T*(H//H_TILE) blocks -- so the merge
        # fans out over that many AIVs instead of T blocks each running a serial head-tile
        # loop. The inverse-RoPE rotation + rope-column pack is fused in (was a separate
        # "rope" spmd reading an attn_rope_stage GM round-trip): the head-tile's fp32 rope
        # segment is rotated in UB and packed straight into o_packed's rope columns.
        merge_blocks = cohort_tokens * (HCA_H_LOCAL // H_TILE)
        with pl.spmd(merge_blocks, name_hint="merge_norm", deps=[qk_tid], allow_early_resolve=True) as merge_tid:
            m_idx = pl.tile.get_block_idx()
            m_local_t = m_idx // (HCA_H_LOCAL // H_TILE)
            m_h_idx = m_idx - m_local_t * (HCA_H_LOCAL // H_TILE)
            m_h0 = m_h_idx * H_TILE
            m_t = m_local_t + first_token
            m_blk_base = m_idx * HCA_SPARSE_BLOCKS * QK_M_BOX
            m_mi = sparse_blk_mi[m_blk_base : m_blk_base + H_TILE, 0:1]
            m_li = sparse_blk_li[m_blk_base : m_blk_base + H_TILE, 0:1]
            m_oi = sparse_blk_oi[m_blk_base : m_blk_base + H_TILE, 0:HEAD_DIM]

            # Merge visible KV tiles in their original order.
            m_cmp_len = pl.cast(pl.read(cmp_seq_lens, [m_t]), pl.INDEX)
            m_live_blocks = 1 + (m_cmp_len + HCA_ATTN_K_TILE - 1) // HCA_ATTN_K_TILE
            if HCA_SPARSE_BLOCKS == 2:
                if m_cmp_len > 0:
                    m_row = m_blk_base + QK_M_BOX
                    m_cur_mi = sparse_blk_mi[m_row : m_row + H_TILE, 0:1]
                    m_cur_li = sparse_blk_li[m_row : m_row + H_TILE, 0:1]
                    m_cur_oi = sparse_blk_oi[m_row : m_row + H_TILE, 0:HEAD_DIM]
                    m_mi_new = pl.maximum(m_mi, m_cur_mi)
                    m_alpha = pl.exp(pl.sub(m_mi, m_mi_new))
                    m_beta = pl.exp(pl.sub(m_cur_mi, m_mi_new))
                    m_li = pl.add(pl.mul(m_alpha, m_li), pl.mul(m_beta, m_cur_li))
                    m_oi = pl.add(pl.row_expand_mul(m_oi, m_alpha), pl.row_expand_mul(m_cur_oi, m_beta))
                    m_mi = m_mi_new

            else:
                for m_sb in pl.pipeline(1, m_live_blocks, stage=2):
                    m_row = m_blk_base + m_sb * QK_M_BOX
                    m_cur_mi = sparse_blk_mi[m_row : m_row + H_TILE, 0:1]
                    m_cur_li = sparse_blk_li[m_row : m_row + H_TILE, 0:1]
                    m_cur_oi = sparse_blk_oi[m_row : m_row + H_TILE, 0:HEAD_DIM]
                    m_mi_new = pl.maximum(m_mi, m_cur_mi)
                    m_alpha = pl.exp(pl.sub(m_mi, m_mi_new))
                    m_beta = pl.exp(pl.sub(m_cur_mi, m_mi_new))
                    m_li = pl.add(pl.mul(m_alpha, m_li), pl.mul(m_beta, m_cur_li))
                    m_oi = pl.add(pl.row_expand_mul(m_oi, m_alpha), pl.row_expand_mul(m_cur_oi, m_beta))
                    m_mi = m_mi_new

            m_h_global = head_base + m_h0
            n_sink_bias = pl.reshape(attn_sink[m_h_global : m_h_global + H_TILE], [H_TILE, 1])
            n_sink_tile = pl.add(pl.sub(m_mi, m_mi), n_sink_bias)
            n_denom = pl.add(m_li, pl.exp(pl.sub(n_sink_tile, m_mi)))
            n_full = pl.row_expand_div(m_oi, n_denom)[0:H_TILE, 0:HEAD_DIM]
            n_bf16 = pl.cast(n_full, target_type=pl.BF16, mode="rint")

            # Inverse RoPE on this head-tile's fp32 rope segment. cos_il / sign*sin are
            # head-invariant for token m_t, so col_expand them over the H_TILE head rows;
            # rope_swap_idx (j^1, prebuilt above) pairs the interleaved real/imag lanes.
            # Rounded to bf16 (golden also rounds inverse-RoPE to bf16) and packed into
            # o_packed's rope columns.
            m_rope = n_full[0:H_TILE, NOPE_DIM:HEAD_DIM]
            m_cos_il = rope_cos_il[m_t : m_t + 1, 0:ROPE_DIM]
            m_sin_signed = rope_sin_signed[m_t : m_t + 1, 0:ROPE_DIM]
            m_swapped = pl.gather(m_rope, dim=-1, index=rope_swap_idx[0:H_TILE, 0:ROPE_DIM])
            m_rot = pl.add(pl.col_expand_mul(m_rope, m_cos_il), pl.col_expand_mul(m_swapped, m_sin_signed))
            n_rope_bf16 = pl.cast(m_rot, target_type=pl.BF16, mode="rint")
            n_full_bf16 = pl.concat(n_bf16[:, :NOPE_DIM], n_rope_bf16)

            for n_hi in pl.unroll(H_TILE):
                n_pack_row = m_local_t
                n_col = ((m_h0 + n_hi) % HEADS_PER_GROUP) * HEAD_DIM
                # one HEAD_DIM-wide store per head row instead of two: concat the nope and
                # inverse-RoPE halves on chip so o_packed takes a single contiguous write.
                packed_cohort[n_pack_row : n_pack_row + 1, n_col : n_col + HEAD_DIM] = (
                    n_full_bf16[n_hi : n_hi + 1, :]
                )

        merge_tids[cohort] = merge_tid
    attention_ready = merge_tids[0]
    if COHORT_COUNT == 2:
        attention_ready = pl.system.task_dummy(deps=[merge_tids])
    return attention_ready


@pl.jit
def sparse_attn_test_hca(
    q: pl.Tensor[[T, H, HEAD_DIM], pl.BF16],
    ori_kv: pl.Tensor[[ORI_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    window_swa_indices: pl.Tensor[[T, WIN], pl.INT32],
    window_swa_lens: pl.Tensor[[T], pl.INT32],
    cmp_kv: pl.Tensor[[CMP_BLOCK_NUM_DYN, HCA_CMP_STORAGE_BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    cmp_block_table: pl.Tensor[[B, CMP_MAX_BLOCKS], pl.INT32],
    cmp_sparse_indices: pl.Tensor[[T, HCA_CMP_TOPK], pl.INT32],
    attn_sink: pl.Tensor[[H], pl.FP32],
    freqs_cos: pl.Tensor[[T, ROPE_DIM], pl.BF16],
    freqs_sin: pl.Tensor[[T, ROPE_DIM], pl.BF16],
    wo_a: pl.Tensor[[O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b: pl.Tensor[[D, O_GROUPS * O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    attn_out: pl.Out[pl.Tensor[[T, D], pl.BF16]],
):
    o_packed = pl.create_tensor([O_GROUPS * T, O_GROUP_IN], dtype=pl.BF16)
    rope_cos_il = pl.create_tensor([T, ROPE_DIM], dtype=pl.FP32)
    rope_sin_signed = pl.create_tensor([T, ROPE_DIM], dtype=pl.FP32)
    rope_swap_idx = pl.create_tensor([H_TILE, ROPE_DIM], dtype=pl.INT32)
    prepare_hca_output_rope(freqs_cos, freqs_sin, rope_cos_il, rope_sin_signed, rope_swap_idx)
    cmp_seq_lens = pl.create_tensor([T], dtype=pl.INT32)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="hca_fixture_lengths", allow_early_resolve=True):
        for length_t in pl.range(T):
            length_count = pl.cast(0, pl.INT32)
            for length_k in pl.range(HCA_CMP_TOPK):
                if pl.read(cmp_sparse_indices, [length_t, length_k]) >= 0:
                    length_count = length_count + pl.cast(1, pl.INT32)
            pl.write(cmp_seq_lens, [length_t], length_count)
    merge_tids = pl.array.create(O_GROUPS, pl.TASK_ID)
    for g in pl.range(O_GROUPS):
        g_tid = sparse_attn_hca_packed(
            q,
            ori_kv,
            window_swa_indices,
            window_swa_lens,
            cmp_kv,
            cmp_block_table,
            cmp_seq_lens,
            attn_sink,
            freqs_cos,
            freqs_sin,
            o_packed,
            pl.cast(g, pl.INT32),
            rope_cos_il,
            rope_sin_signed,
            rope_swap_idx,
        )
        merge_tids[g] = g_tid
    merge_tid = pl.system.task_dummy(deps=[merge_tids])
    o_proj_grouped(o_packed, merge_tid, wo_a, wo_b, wo_b_scale, attn_out)
    return attn_out


def golden_sparse_attn_swa(tensors):
    import math

    """Torch reference: sparse_attn decode path followed by grouped o_proj."""
    import torch

    if __package__:
        from .utils import bf16_matmul_fp32, grouped_bf16_matmul_fp32
    else:
        from utils import bf16_matmul_fp32, grouped_bf16_matmul_fp32

    q = tensors["q"].float()
    ori_kv = tensors["ori_kv"].float()
    ori_kv_flat = ori_kv.reshape(ori_kv.shape[0] * BLOCK_SIZE, HEAD_DIM)
    swa_indices = tensors["swa_indices"]
    swa_lens = tensors["swa_lens"]
    attn_sink = tensors["attn_sink"].float()
    cos = tensors["freqs_cos"].float()
    sin = tensors["freqs_sin"].float()
    wo_a = tensors["wo_a"].float()
    wo_b_i8 = tensors["wo_b"]
    wo_b_scale = tensors["wo_b_scale"].float()

    o = torch.zeros(T, H, HEAD_DIM)

    # Per-query-token attention. swa_indices is the authoritative physical
    # cache-row list; invalid tail columns are -1 and swa_lens gives the valid
    # prefix length.
    for t in range(T):
        valid_len = int(swa_lens[t].item())
        valid_slots = [int(v) for v in swa_indices[t, :valid_len].tolist() if int(v) >= 0]
        if not valid_slots:
            continue

        q_t = q[t]

        block_mi = []
        block_li = []
        block_oi = []
        for sb in range(SWA_SPARSE_BLOCKS):
            start = sb * SWA_ATTN_K_TILE
            end = min(start + SWA_ATTN_K_TILE, WIN)
            slots = swa_indices[t, start:end].tolist()
            valid_tile = torch.tensor(
                [start + i < valid_len and int(slot) >= 0 for i, slot in enumerate(slots)],
                dtype=torch.bool,
            )
            if end - start < SWA_ATTN_K_TILE:
                valid_tile = torch.cat(
                    [
                        valid_tile,
                        torch.zeros(SWA_ATTN_K_TILE - (end - start), dtype=torch.bool),
                    ]
                )
            valid_tile = valid_tile.to(device=ori_kv.device)
            kv_tile = torch.zeros(SWA_ATTN_K_TILE, HEAD_DIM, dtype=ori_kv.dtype, device=ori_kv.device)
            for r, slot in enumerate(slots):
                if r >= SWA_ATTN_K_TILE:
                    break
                slot_i = int(slot)
                if slot_i >= 0:
                    kv_tile[r] = ori_kv_flat[slot_i]
            scores = bf16_matmul_fp32(q_t, kv_tile.T) * SOFTMAX_SCALE
            scores = scores.masked_fill(~valid_tile.unsqueeze(0), NEG_INF)
            mi = scores.max(dim=-1, keepdim=True).values
            exp_values = [math.exp(value) for value in (scores - mi).reshape(-1).tolist()]
            exp_scores = torch.tensor(exp_values, dtype=torch.float32, device=scores.device).reshape_as(
                scores
            )
            exp_scores = exp_scores.masked_fill(~valid_tile.unsqueeze(0), 0.0)
            li64 = exp_scores[..., :64] + exp_scores[..., 64:128]
            li32 = li64[..., :32] + li64[..., 32:64]
            li16 = li32[..., :16] + li32[..., 16:32]
            li8 = li16[..., :8] + li16[..., 8:16]
            li4 = li8[..., :4] + li8[..., 4:8]
            li2 = li4[..., :2] + li4[..., 2:4]
            li = li2[..., :1] + li2[..., 1:2]
            oi = bf16_matmul_fp32(exp_scores.to(torch.bfloat16).float(), kv_tile.to(torch.bfloat16).float())
            block_mi.append(mi)
            block_li.append(li)
            block_oi.append(oi)

        score_max = block_mi[0]
        li = block_li[0]
        oi_num = block_oi[0]
        for mi_cur, li_cur, oi_cur in zip(block_mi[1:], block_li[1:], block_oi[1:]):
            score_max_new = torch.maximum(score_max, mi_cur)
            alpha = torch.exp(score_max - score_max_new)
            beta = torch.exp(mi_cur - score_max_new)
            li = alpha * li + beta * li_cur
            oi_num = alpha * oi_num + beta * oi_cur
            score_max = score_max_new

        denom = li + torch.exp(attn_sink.unsqueeze(-1) - score_max)
        o[t] = oi_num / denom

    rope_pair = o[..., NOPE_DIM:].unflatten(-1, (-1, 2))
    rope_even = rope_pair[..., 0]
    rope_odd = rope_pair[..., 1]
    cos_half = cos[:, :HALF_ROPE].unsqueeze(1)
    sin_half = sin[:, :HALF_ROPE].unsqueeze(1)
    inv_even = (rope_even * cos_half + rope_odd * sin_half).to(torch.bfloat16).float()
    inv_odd = (rope_odd * cos_half - rope_even * sin_half).to(torch.bfloat16).float()
    o_rope = torch.stack([inv_even, inv_odd], dim=-1).flatten(-2)
    o = torch.cat([o[..., :NOPE_DIM], o_rope], dim=-1).to(torch.bfloat16)

    seq_per_batch = T // B
    o_model = o.float().view(B, seq_per_batch, O_GROUPS, O_GROUP_IN)
    o_r = grouped_bf16_matmul_fp32(o_model, wo_a)
    # PER-GROUP INT8 activation quant (one amax per O_LORA group, not per full row):
    # this localizes the reduction so proj_a[g]->quant[g]->proj_b[g] can pipeline
    # back-to-back. Each group's INT32 partial is dequantized by its OWN per-row
    # activation scale before the groups are summed (the per-group scale cannot
    # factor out of the K-sum), then the per-channel weight scale is applied.
    o_r_g = o_r.reshape(T, O_GROUPS, O_LORA)
    amax_g = o_r_g.abs().amax(dim=-1, keepdim=True).clamp_min(INT8_AMAX_EPS)  # [T, G, 1]
    scale_q_g = INT8_SCALE_MAX / amax_g
    if tensors.get("tp_projection", False):
        scale_q_g = torch.div(torch.full_like(amax_g, INT8_SCALE_MAX), amax_g)
    o_r_i8_g = torch.round(o_r_g * scale_q_g).to(torch.int32).to(torch.float16).to(torch.int8)
    scale_dq_g = 1.0 / scale_q_g  # [T, G, 1]
    wo_b_g = wo_b_i8.reshape(D, O_GROUPS, O_LORA)
    out = torch.zeros(T, D, dtype=torch.float32)
    for g in range(O_GROUPS):
        p_g = o_r_i8_g[:, g].to(torch.int32) @ wo_b_g[:, g].to(torch.int32).T  # [T, D]
        partial = p_g.float() * scale_dq_g[:, g]
        if tensors.get("tp_projection", False):
            partial = partial * wo_b_scale.unsqueeze(0)
        out = out + partial  # per-row group scale
    if not tensors.get("tp_projection", False):
        out = out * wo_b_scale.unsqueeze(0)  # per-channel weight scale

    tensors["attn_out"][:] = out.to(torch.bfloat16)


def build_tensor_specs_swa(
    causal_regression_fixture: bool = False,
    short_window_fixture: bool = False,
    unmapped_window_fixture: bool = False,
):
    """Build deterministic demo tensors for the merged standalone harness."""
    import torch
    from golden import TensorSpec

    if __package__:
        from .utils import block_table, quant_w_per_channel
    else:
        from utils import block_table, quant_w_per_channel

    def init_q():
        """Initialize the query tensor used by the decode attention stage."""
        q = torch.rand(T, H, HEAD_DIM) - 0.5
        if causal_regression_fixture:
            q[0].fill_(1.0)
        return q

    def init_ori_kv():
        """Initialize the sliding-window KV cache pages."""
        kv = torch.rand(ORI_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM) - 0.5
        if causal_regression_fixture:
            kv[0, WIN - 1, 0].fill_(8.0)
        if unmapped_window_fixture:
            kv[0].fill_(float("nan"))
        return kv

    def init_attn_sink():
        """Initialize the per-head sink logits to zero."""
        return torch.zeros(H)

    def init_ori_block_table():
        """Build the demo block table for the sliding-window cache pages."""
        return block_table(batch=B, table_blocks=ORI_MAX_BLOCKS, physical_blocks=ORI_BLOCK_NUM)

    def init_swa_lens():
        lens = torch.full((T,), WIN, dtype=torch.int32)
        if short_window_fixture:
            lens.fill_(17)
        return lens

    def init_swa_indices():
        """Build physical cache-row indices for the standalone SWA fixture."""
        tbl = init_ori_block_table()
        indices = torch.full((T, WIN), -1, dtype=torch.int32)
        if unmapped_window_fixture:
            half = WIN // 2
            for t in range(T):
                if t % 4 == 0:
                    indices[t, half:] = BLOCK_SIZE + torch.arange(half, dtype=torch.int32)
                elif t % 4 == 1:
                    indices[t, :half] = 2 * BLOCK_SIZE + half + torch.arange(half, dtype=torch.int32)
                elif t % 4 == 3:
                    indices[t, :half] = 3 * BLOCK_SIZE + half + torch.arange(half, dtype=torch.int32)
                    indices[t, half:] = 4 * BLOCK_SIZE + torch.arange(half, dtype=torch.int32)
            return indices
        lens = init_swa_lens()
        for t in range(T):
            b = t // S
            valid_len = int(lens[t].item())
            for w in range(valid_len):
                logical_blk = w // BLOCK_SIZE
                intra = w % BLOCK_SIZE
                blk = int(tbl[b, logical_blk].item())
                if blk >= 0:
                    indices[t, w] = blk * BLOCK_SIZE + intra
        return indices

    def init_cos():
        """Build the split-half cosine table used by the inverse-RoPE reference."""
        angles = torch.arange(T * HALF_ROPE).reshape(T, HALF_ROPE) * 1e-3
        cos_half = torch.cos(angles)
        return torch.cat([cos_half, cos_half], dim=-1)

    def init_sin():
        """Build the split-half sine table used by the inverse-RoPE reference."""
        angles = torch.arange(T * HALF_ROPE).reshape(T, HALF_ROPE) * 1e-3
        sin_half = torch.sin(angles)
        return torch.cat([sin_half, sin_half], dim=-1)

    def init_wo_a():
        """Initialize the grouped first-stage output-projection weights."""
        return (torch.rand(O_GROUPS, O_LORA, O_GROUP_IN) - 0.5) / (O_GROUP_IN**0.5)

    wo_b_bf16 = ((torch.rand(D, O_GROUPS * O_LORA) - 0.5) / ((O_GROUPS * O_LORA) ** 0.5)).to(torch.bfloat16)
    wo_b_i8, wo_b_scale = quant_w_per_channel(wo_b_bf16)

    def init_wo_b():
        """Initialize the second-stage output-projection weights in per-channel INT8 form."""
        return wo_b_i8

    def init_wo_b_scale():
        """Initialize the dequant scales paired with the INT8 second-stage weights."""
        return wo_b_scale

    return [
        TensorSpec("q", [T, H, HEAD_DIM], torch.bfloat16, init_value=init_q),
        TensorSpec(
            "ori_kv", [ORI_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM], torch.bfloat16, init_value=init_ori_kv
        ),
        TensorSpec("swa_indices", [T, WIN], torch.int32, init_value=init_swa_indices),
        TensorSpec("swa_lens", [T], torch.int32, init_value=init_swa_lens),
        TensorSpec("attn_sink", [H], torch.float32, init_value=init_attn_sink),
        TensorSpec("freqs_cos", [T, ROPE_DIM], torch.bfloat16, init_value=init_cos),
        TensorSpec("freqs_sin", [T, ROPE_DIM], torch.bfloat16, init_value=init_sin),
        TensorSpec("wo_a", [O_GROUPS, O_LORA, O_GROUP_IN], torch.bfloat16, init_value=init_wo_a),
        TensorSpec("wo_b", [D, O_GROUPS * O_LORA], torch.int8, init_value=init_wo_b),
        TensorSpec("wo_b_scale", [D], torch.float32, init_value=init_wo_b_scale),
        TensorSpec("attn_out", [T, D], torch.bfloat16),
    ]


def golden_sparse_attn_csa(tensors):
    """Torch reference: sparse_attn decode path followed by grouped o_proj."""
    import torch

    if __package__:
        from .utils import bf16_matmul_fp32, grouped_bf16_matmul_fp32
    else:
        from utils import bf16_matmul_fp32, grouped_bf16_matmul_fp32

    q = tensors["q"].float()
    ori_kv = tensors["ori_kv"].float()
    window_swa_indices = tensors["window_swa_indices"]
    cmp_kv = tensors["cmp_kv"].float()
    cmp_block_table = tensors["cmp_block_table"]
    # Compressed slots: keep raw indexer topk iff 0 <= raw < floor((pos + 1) / COMPRESS_RATIO), else -1.
    raw = tensors["idx_topk"][:, :CSA_CMP_TOPK].to(torch.int64)
    bound = ((tensors["position_ids"][:, 0].to(torch.int64) + 1) // CSA_COMPRESS_RATIO).unsqueeze(1)
    keep = (raw >= 0) & (raw < bound)
    cmp_sparse_indices = torch.where(keep, raw, torch.full_like(raw, -1)).to(torch.int32)
    attn_sink = tensors["attn_sink"].float()
    cos = tensors["freqs_cos"].float()
    sin = tensors["freqs_sin"].float()
    wo_a = tensors["wo_a"].float()
    wo_b_i8 = tensors["wo_b"]
    wo_b_scale = tensors["wo_b_scale"].float()

    o = torch.zeros(T, H, HEAD_DIM)

    # Per-query-token attention. The window prefix is driven by window_swa_indices;
    # cmp_sparse_indices contains compressed-cache slots only.
    for t in range(T):
        b = t // S
        kv_rows = []
        valid = []

        for raw in window_swa_indices[t].tolist():
            slot = int(raw)
            if slot >= 0:
                blk_id = slot // BLOCK_SIZE
                intra = slot % BLOCK_SIZE
                kv_rows.append(ori_kv[blk_id, intra, 0])
                valid.append(True)
            else:
                kv_rows.append(torch.zeros(HEAD_DIM, dtype=ori_kv.dtype))
                valid.append(False)

        for raw in cmp_sparse_indices[t].tolist():
            if raw < 0:
                kv_rows.append(torch.zeros(HEAD_DIM, dtype=ori_kv.dtype))
                valid.append(False)
                continue
            cmp_slot = int(raw)
            block_id = int(cmp_block_table[b, cmp_slot // CSA_CMP_STORAGE_BLOCK_SIZE].item())
            kv_rows.append(cmp_kv[block_id, cmp_slot % CSA_CMP_STORAGE_BLOCK_SIZE, 0])
            valid.append(True)

        if not any(valid):
            continue

        pad_k = CSA_PADDED_TOPK - CSA_TOPK
        if pad_k:
            kv_rows.extend(torch.zeros(HEAD_DIM, dtype=ori_kv.dtype) for _ in range(pad_k))
            valid.extend(False for _ in range(pad_k))

        kv_b = torch.stack(kv_rows, dim=0)
        valid_b = torch.tensor(valid, dtype=torch.bool)
        q_t = q[t]

        block_mi = []
        block_li = []
        block_oi = []
        for tile_start in range(0, CSA_PADDED_TOPK, CSA_ATTN_K_TILE):
            kv_tile = kv_b[tile_start : tile_start + CSA_ATTN_K_TILE]
            valid_tile = valid_b[tile_start : tile_start + CSA_ATTN_K_TILE]
            scores = bf16_matmul_fp32(q_t, kv_tile.T) * SOFTMAX_SCALE
            scores = scores.masked_fill(~valid_tile.unsqueeze(0), NEG_INF)
            mi = scores.max(dim=-1, keepdim=True).values
            # Round exp once to FP32, then use the shared fixed split-half tree.
            exp_scores = torch.exp((scores - mi).double()).float().masked_fill(~valid_tile.unsqueeze(0), 0.0)
            li = exp_scores
            for half_width in (16, 8, 4, 2, 1):
                li = li[:, :half_width] + li[:, half_width : 2 * half_width]
            oi = bf16_matmul_fp32(exp_scores.to(torch.bfloat16).float(), kv_tile.to(torch.bfloat16).float())
            block_mi.append(mi)
            block_li.append(li)
            block_oi.append(oi)

        score_max = block_mi[0]
        li = block_li[0]
        oi_num = block_oi[0]
        for mi_cur, li_cur, oi_cur in zip(block_mi[1:], block_li[1:], block_oi[1:]):
            score_max_new = torch.maximum(score_max, mi_cur)
            alpha = torch.exp((score_max - score_max_new).double()).float()
            beta = torch.exp((mi_cur - score_max_new).double()).float()
            li = alpha * li + beta * li_cur
            oi_num = alpha * oi_num + beta * oi_cur
            score_max = score_max_new

        denom = li + torch.exp((attn_sink.unsqueeze(-1) - score_max).double()).float()
        o[t] = oi_num / denom

    rope_pair = o[..., NOPE_DIM:].unflatten(-1, (-1, 2))
    rope_even = rope_pair[..., 0]
    rope_odd = rope_pair[..., 1]
    cos_half = cos[:, :HALF_ROPE].unsqueeze(1)
    sin_half = sin[:, :HALF_ROPE].unsqueeze(1)
    inv_even = (rope_even * cos_half + rope_odd * sin_half).to(torch.bfloat16).float()
    inv_odd = (rope_odd * cos_half - rope_even * sin_half).to(torch.bfloat16).float()
    o_rope = torch.stack([inv_even, inv_odd], dim=-1).flatten(-2)
    o = torch.cat([o[..., :NOPE_DIM], o_rope], dim=-1).to(torch.bfloat16)

    seq_per_batch = T // B
    o_model = o.float().view(B, seq_per_batch, O_GROUPS, O_GROUP_IN)
    o_r = grouped_bf16_matmul_fp32(o_model, wo_a)
    # PER-GROUP INT8 activation quant: one amax per O_LORA group. Each group's INT32
    # partial is dequantized by its OWN per-row act scale before the groups are summed
    # (the per-group scale cannot factor out of the K-sum), then the channel scale.
    o_r_g = o_r.reshape(T, O_GROUPS, O_LORA)
    amax_g = o_r_g.abs().amax(dim=-1, keepdim=True).clamp_min(INT8_AMAX_EPS)  # [T, G, 1]
    scale_q_g = INT8_SCALE_MAX / amax_g
    if tensors.get("tp_projection", False):
        scale_q_g = torch.div(torch.full_like(amax_g, INT8_SCALE_MAX), amax_g)
    o_r_i8_g = torch.round(o_r_g * scale_q_g).to(torch.int32).to(torch.float16).to(torch.int8)
    scale_dq_g = 1.0 / scale_q_g  # [T, G, 1]
    wo_b_g = wo_b_i8.reshape(D, O_GROUPS, O_LORA)
    out = torch.zeros(T, D, dtype=torch.float32)
    for g in range(O_GROUPS):
        p_g = o_r_i8_g[:, g].to(torch.int32) @ wo_b_g[:, g].to(torch.int32).T  # [T, D]
        partial = p_g.float() * scale_dq_g[:, g]
        if tensors.get("tp_projection", False):
            partial = partial * wo_b_scale.unsqueeze(0)
        out = out + partial  # per-row group scale
    if not tensors.get("tp_projection", False):
        out = out * wo_b_scale.unsqueeze(0)  # per-channel weight scale

    tensors["attn_out"][:] = out.to(torch.bfloat16)


def golden_sparse_attn_hca(tensors):
    """Torch reference: sparse_attn decode path followed by grouped o_proj."""
    import math
    import torch

    if __package__:
        from .utils import bf16_matmul_fp32, grouped_bf16_matmul_fp32
    else:
        from utils import bf16_matmul_fp32, grouped_bf16_matmul_fp32

    q = tensors["q"].float()
    ori_kv = tensors["ori_kv"].float()
    window_swa_indices = tensors["window_swa_indices"]
    cmp_kv = tensors["cmp_kv"].float()
    cmp_rows = cmp_kv.reshape(-1, HEAD_DIM)
    cmp_block_table = tensors["cmp_block_table"]
    cmp_sparse_indices = tensors["cmp_sparse_indices"]
    attn_sink = tensors["attn_sink"].float()
    cos = tensors["freqs_cos"].float()
    sin = tensors["freqs_sin"].float()
    wo_a = tensors["wo_a"].float()
    wo_b_i8 = tensors["wo_b"]
    wo_b_scale = tensors["wo_b_scale"].float()

    o = torch.zeros(T, H, HEAD_DIM)

    # Per-query-token attention. The window prefix is driven by window_swa_indices;
    # cmp_sparse_indices contains compressed-cache slots only.
    for t in range(T):
        b = t // S
        kv_rows = []
        valid = []

        for raw in window_swa_indices[t].tolist():
            slot = int(raw)
            if slot >= 0:
                blk_id = slot // BLOCK_SIZE
                intra = slot % BLOCK_SIZE
                kv_rows.append(ori_kv[blk_id, intra, 0])
                valid.append(True)
            else:
                kv_rows.append(torch.zeros(HEAD_DIM, dtype=ori_kv.dtype))
                valid.append(False)

        for raw in cmp_sparse_indices[t].tolist():
            row = int(cmp_block_table[b, raw].item()) if 0 <= raw < cmp_block_table.shape[1] else -1
            if 0 <= row < cmp_rows.shape[0]:
                kv_rows.append(cmp_rows[row])
                valid.append(True)
            else:
                kv_rows.append(torch.zeros(HEAD_DIM, dtype=ori_kv.dtype))
                valid.append(False)

        if not any(valid):
            continue

        pad_k = HCA_PADDED_TOPK - HCA_TOPK
        if pad_k:
            kv_rows.extend(torch.zeros(HEAD_DIM, dtype=ori_kv.dtype) for _ in range(pad_k))
            valid.extend(False for _ in range(pad_k))

        kv_b = torch.stack(kv_rows, dim=0)
        valid_b = torch.tensor(valid, dtype=torch.bool)
        q_t = q[t]

        block_mi = []
        block_li = []
        block_oi = []
        for tile_start in range(0, HCA_PADDED_TOPK, HCA_ATTN_K_TILE):
            kv_tile = kv_b[tile_start : tile_start + HCA_ATTN_K_TILE]
            valid_tile = valid_b[tile_start : tile_start + HCA_ATTN_K_TILE]
            if not bool(valid_tile.any()):
                # Neutral block statistics in the original merge order.
                block_mi.append(torch.full((H, 1), NEG_INF, dtype=q_t.dtype, device=q_t.device))
                block_li.append(torch.zeros((H, 1), dtype=q_t.dtype, device=q_t.device))
                block_oi.append(torch.zeros((H, HEAD_DIM), dtype=q_t.dtype, device=q_t.device))
                continue
            scores = bf16_matmul_fp32(q_t, kv_tile.T) * SOFTMAX_SCALE
            scores = scores.masked_fill(~valid_tile.unsqueeze(0), NEG_INF)
            mi = scores.max(dim=-1, keepdim=True).values
            exp_values = [math.exp(value) for value in (scores - mi).reshape(-1).tolist()]
            exp_scores = torch.tensor(exp_values, dtype=torch.float32, device=scores.device).reshape_as(
                scores
            )
            exp_scores = exp_scores.masked_fill(~valid_tile.unsqueeze(0), 0.0)
            li64 = exp_scores[..., :64] + exp_scores[..., 64:128]
            li32 = li64[..., :32] + li64[..., 32:64]
            li16 = li32[..., :16] + li32[..., 16:32]
            li8 = li16[..., :8] + li16[..., 8:16]
            li4 = li8[..., :4] + li8[..., 4:8]
            li2 = li4[..., :2] + li4[..., 2:4]
            li = li2[..., :1] + li2[..., 1:2]
            oi = bf16_matmul_fp32(exp_scores.to(torch.bfloat16).float(), kv_tile.to(torch.bfloat16).float())
            block_mi.append(mi)
            block_li.append(li)
            block_oi.append(oi)

        score_max = block_mi[0]
        li = block_li[0]
        oi_num = block_oi[0]
        for mi_cur, li_cur, oi_cur in zip(block_mi[1:], block_li[1:], block_oi[1:]):
            score_max_new = torch.maximum(score_max, mi_cur)
            alpha = torch.exp(score_max - score_max_new)
            beta = torch.exp(mi_cur - score_max_new)
            li = alpha * li + beta * li_cur
            oi_num = alpha * oi_num + beta * oi_cur
            score_max = score_max_new

        denom = li + torch.exp(attn_sink.unsqueeze(-1) - score_max)
        o[t] = oi_num / denom

    rope_pair = o[..., NOPE_DIM:].unflatten(-1, (-1, 2))
    rope_even = rope_pair[..., 0]
    rope_odd = rope_pair[..., 1]
    cos_half = cos[:, :HALF_ROPE].unsqueeze(1)
    sin_half = sin[:, :HALF_ROPE].unsqueeze(1)
    inv_even = (rope_even * cos_half + rope_odd * sin_half).to(torch.bfloat16).float()
    inv_odd = (rope_odd * cos_half - rope_even * sin_half).to(torch.bfloat16).float()
    o_rope = torch.stack([inv_even, inv_odd], dim=-1).flatten(-2)
    o = torch.cat([o[..., :NOPE_DIM], o_rope], dim=-1).to(torch.bfloat16)

    seq_per_batch = T // B
    o_model = o.float().view(B, seq_per_batch, O_GROUPS, O_GROUP_IN)
    o_r = grouped_bf16_matmul_fp32(o_model, wo_a)
    # PER-GROUP INT8 activation quant (one amax per O_LORA group, not per full row):
    # this localizes the reduction so proj_a[g]->quant[g]->proj_b[g] can pipeline
    # back-to-back. Each group's INT32 partial is dequantized by its OWN per-row
    # activation scale before the groups are summed (the per-group scale cannot
    # factor out of the K-sum), then the per-channel weight scale is applied.
    o_r_g = o_r.reshape(T, O_GROUPS, O_LORA)
    amax_g = o_r_g.abs().amax(dim=-1, keepdim=True).clamp_min(INT8_AMAX_EPS)  # [T, G, 1]
    scale_q_g = INT8_SCALE_MAX / amax_g
    if tensors.get("tp_projection", False):
        scale_q_g = torch.div(torch.full_like(amax_g, INT8_SCALE_MAX), amax_g)
    o_r_i8_g = torch.round(o_r_g * scale_q_g).to(torch.int32).to(torch.float16).to(torch.int8)
    scale_dq_g = 1.0 / scale_q_g  # [T, G, 1]
    wo_b_g = wo_b_i8.reshape(D, O_GROUPS, O_LORA)
    out = torch.zeros(T, D, dtype=torch.float32)
    for g in range(O_GROUPS):
        p_g = o_r_i8_g[:, g].to(torch.int32) @ wo_b_g[:, g].to(torch.int32).T  # [T, D]
        partial = p_g.float() * scale_dq_g[:, g]
        if tensors.get("tp_projection", False):
            partial = partial * wo_b_scale.unsqueeze(0)
        out = out + partial  # per-row group scale
    if not tensors.get("tp_projection", False):
        out = out * wo_b_scale.unsqueeze(0)  # per-channel weight scale

    tensors["attn_out"][:] = out.to(torch.bfloat16)

def build_tensor_specs_hca(
    causal_regression_fixture: bool = False,
    short_window_fixture: bool = False,
    mixed_topk_fixture: bool = False,
    cache_window_replacement_fixture: bool = False,
    *,
    full_cmp_tail: bool = False,
    unmapped_compressed_fixture: bool = False,
    replay: bool = False,
):
    """Build deterministic demo tensors for the HCA standalone harness."""
    if HCA_CMP_TOPK == 0:
        raise ValueError(f"HCA validation requires a context capacity of at least {HCA_COMPRESS_RATIO}")
    cmp_valid = min(CMP_CAPACITY, HCA_TOPK - WIN)
    live_counts = [
        cmp_valid if full_cmp_tail or mixed_topk_fixture else min(cmp_valid, HCA_ATTN_K_TILE + query % 2)
        for query in range(T)
    ]
    if short_window_fixture or cache_window_replacement_fixture:
        live_counts = [0] * T
    if causal_regression_fixture:
        live_counts[0] = 0
    max_live = max(live_counts)
    blocks_per_request = (max_live + HCA_CMP_STORAGE_BLOCK_SIZE - 1) // HCA_CMP_STORAGE_BLOCK_SIZE
    if not replay and blocks_per_request > CMP_MAX_BLOCKS:
        raise ValueError(
            f"HCA fixture requires {blocks_per_request} compressed table blocks per request, "
            f"but the table has {CMP_MAX_BLOCKS}"
        )
    if not replay and B * blocks_per_request > CMP_BLOCK_NUM:
        raise ValueError(
            f"HCA fixture requires {B * blocks_per_request} compressed KV pool blocks, "
            f"but the pool has {CMP_BLOCK_NUM}"
        )

    import torch
    from golden import TensorSpec

    if __package__:
        from .utils import block_table, quant_w_per_channel
    else:
        from utils import block_table, quant_w_per_channel

    def init_q():
        """Initialize the query tensor used by the decode attention stage."""
        q = torch.rand(T, H, HEAD_DIM) - 0.5
        if causal_regression_fixture:
            q[0].fill_(1.0)
        return q

    def init_ori_kv():
        """Initialize the sliding-window KV cache pages."""
        kv = torch.rand(ORI_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM) - 0.5
        if unmapped_compressed_fixture:
            kv[0, 0].fill_(float("nan"))
        if causal_regression_fixture:
            kv[0, WIN - 1, 0].fill_(8.0)
        if cache_window_replacement_fixture:
            kv[0, 16, 0].fill_(0.0)
            kv[0, 16, 0, 0] = 4.0
        return kv

    def init_window_swa_lens():
        """Visible window length per token.

        The T tokens of a decode step sit at consecutive positions, so their
        windows grow one row per token. This fixture keeps every window
        left-aligned at position 0 (the short-context regime), which is the
        layout init_window_swa_indices builds below.
        """
        return torch.tensor([WIN - (S - 1) + (t % S) for t in range(T)], dtype=torch.int32)

    def init_window_swa_indices():
        """Build physical cache-row indices for standalone window raw slots."""
        tbl = init_window_block_table()
        lens = init_window_swa_lens()
        indices = torch.full((T, WIN), -1, dtype=torch.int32)
        for t in range(T):
            b = t // S
            for raw in range(int(lens[t].item())):
                blk = int(tbl[b, raw // BLOCK_SIZE].item())
                if blk >= 0:
                    indices[t, raw] = blk * BLOCK_SIZE + raw % BLOCK_SIZE
        return indices

    def init_cmp_kv():
        """Initialize the compressed-cache KV pages."""
        return torch.rand(CMP_BLOCK_NUM, HCA_CMP_STORAGE_BLOCK_SIZE, 1, HEAD_DIM) - 0.5

    def init_attn_sink():
        """Initialize the per-head sink logits to zero."""
        return torch.zeros(H)

    def init_window_block_table():
        """Build the demo block table for the sliding-window cache pages."""
        table = block_table(batch=B, table_blocks=ORI_MAX_BLOCKS, physical_blocks=ORI_BLOCK_NUM)
        if unmapped_compressed_fixture:
            table[:, 0] += 1
        return table

    def init_cmp_block_table():
        """Build the demo block table for the compressed-cache pages."""
        table = block_table(
            batch=B,
            table_blocks=CMP_MAX_BLOCKS,
            physical_blocks=CMP_BLOCK_NUM,
        )
        if unmapped_compressed_fixture:
            if max_live <= HCA_ATTN_K_TILE:
                raise ValueError("The unmapped fixture requires a partially filled second compressed tile")
            table[:, 0] = -1
            table[:, HCA_ATTN_K_TILE] = -1
        return table

    def init_cmp_sparse_indices():
        """Use consecutive queries with one full tile and a partially filled next tile."""
        indices = torch.full((T, HCA_CMP_TOPK), -1, dtype=torch.int32)
        for query, count in enumerate(live_counts):
            indices[query, :count] = torch.arange(count, dtype=torch.int32)
        return indices

    def init_cos():
        """Build the split-half cosine table used by the inverse-RoPE reference."""
        angles = torch.arange(T * HALF_ROPE).reshape(T, HALF_ROPE) * 1e-3
        cos_half = torch.cos(angles)
        return torch.cat([cos_half, cos_half], dim=-1)

    def init_sin():
        """Build the split-half sine table used by the inverse-RoPE reference."""
        angles = torch.arange(T * HALF_ROPE).reshape(T, HALF_ROPE) * 1e-3
        sin_half = torch.sin(angles)
        return torch.cat([sin_half, sin_half], dim=-1)

    def init_wo_a():
        """Initialize the grouped first-stage output-projection weights."""
        return (torch.rand(O_GROUPS, O_LORA, O_GROUP_IN) - 0.5) / (O_GROUP_IN**0.5)

    wo_b_bf16 = ((torch.rand(D, O_GROUPS * O_LORA) - 0.5) / ((O_GROUPS * O_LORA) ** 0.5)).to(torch.bfloat16)
    wo_b_i8, wo_b_scale = quant_w_per_channel(wo_b_bf16)

    def init_wo_b():
        """Initialize the second-stage output-projection weights in per-channel INT8 form."""
        return wo_b_i8

    def init_wo_b_scale():
        """Initialize the dequant scales paired with the INT8 second-stage weights."""
        return wo_b_scale

    return [
        TensorSpec("q", [T, H, HEAD_DIM], torch.bfloat16, init_value=init_q),
        TensorSpec(
            "ori_kv", [ORI_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM], torch.bfloat16, init_value=init_ori_kv
        ),
        TensorSpec("window_swa_indices", [T, WIN], torch.int32, init_value=init_window_swa_indices),
        TensorSpec("window_swa_lens", [T], torch.int32, init_value=init_window_swa_lens),
        TensorSpec(
            "cmp_kv",
            [CMP_BLOCK_NUM, HCA_CMP_STORAGE_BLOCK_SIZE, 1, HEAD_DIM],
            torch.bfloat16,
            init_value=init_cmp_kv,
        ),
        TensorSpec("cmp_block_table", [B, CMP_MAX_BLOCKS], torch.int32, init_value=init_cmp_block_table),
        TensorSpec("cmp_sparse_indices", [T, HCA_CMP_TOPK], torch.int32, init_value=init_cmp_sparse_indices),
        TensorSpec("attn_sink", [H], torch.float32, init_value=init_attn_sink),
        TensorSpec("freqs_cos", [T, ROPE_DIM], torch.bfloat16, init_value=init_cos),
        TensorSpec("freqs_sin", [T, ROPE_DIM], torch.bfloat16, init_value=init_sin),
        TensorSpec("wo_a", [O_GROUPS, O_LORA, O_GROUP_IN], torch.bfloat16, init_value=init_wo_a),
        TensorSpec("wo_b", [D, O_GROUPS * O_LORA], torch.int8, init_value=init_wo_b),
        TensorSpec("wo_b_scale", [D], torch.float32, init_value=init_wo_b_scale),
        TensorSpec("attn_out", [T, D], torch.bfloat16),
    ]


def _validate_grouped_projection_rows():
    if not 0 < T <= OP_GROUPED_M_TILE or T % QUANT_TOKEN_TILE:
        raise ValueError(
            f"o_proj_grouped requires a positive T <= {OP_GROUPED_M_TILE} divisible by {QUANT_TOKEN_TILE}, got {T}"
        )


def validate_swa():
    _validate_grouped_projection_rows()
    import argparse
    from golden import ratio_allclose, run

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", type=str, default="a2a3", choices=["a2a3", "a2a3sim", "a5", "a5sim"])
    parser.add_argument("--sim", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--causal-regression-fixture", action="store_true", default=False,
                        help="Amplify the S=2 future-window-slot regression.")
    parser.add_argument("--short-window-fixture", action="store_true", default=False,
                        help="Use a short-window topk row with valid prefix + -1 padding.")
    parser.add_argument("--unmapped-window-fixture", action="store_true", default=False,
                        help="Exercise unmapped pages in a visible SWA window.")
    parser.add_argument("--golden-data", type=str, default=None)
    parser.add_argument("--enable-chip-swimlane", type=int, nargs="?", const=1, default=0, choices=(0, 1, 2, 4))
    parser.add_argument("--enable-dep-gen", action="store_true", default=False,
                        help="Capture PTO2 dependency edges (deps.json); the swimlane "
                             "converter draws fanout/fanin arrows from the sibling file.")
    parser.add_argument("--enable-pmu", nargs="?", const=2, default=0, type=int, choices=[0, 1, 2, 4])
    parser.add_argument("--dump-passes", action="store_true", default=False)
    parser.add_argument("--compile-only", action="store_true", default=False)
    args = parser.parse_args()

    print(f"TOPK={SWA_TOPK} SPARSE_BLOCKS={SWA_SPARSE_BLOCKS} PADDED_TOPK={SWA_PADDED_TOPK}", flush=True)

    result = run(
        compile_only=args.compile_only,
        fn=sparse_attn_test_swa,
        specs=build_tensor_specs_swa(
            args.causal_regression_fixture,
            args.short_window_fixture,
            args.unmapped_window_fixture,
        ),
        golden_fn=golden_sparse_attn_swa,
        golden_data=args.golden_data,
        config=dict(
            dump_passes=args.dump_passes,
            backend_type=args.platform.removesuffix("sim"),
            execution_mode=args.sim or args.platform.endswith("sim"),
            device_id=args.device,
            enable_chip_swimlane=args.enable_chip_swimlane,
            enable_dep_gen=args.enable_dep_gen,
            enable_pmu=args.enable_pmu,
        ),
        rtol=1e-3,
        atol=1e-3,
        compare_fn={
            "attn_out": ratio_allclose(atol=1e-4, rtol=1.0 / 128),
        },
    )
    if not result.passed:
        if result.error:
            print(result.error)
        raise SystemExit(1)



def validate_hca():
    _validate_grouped_projection_rows()
    import argparse
    import subprocess
    import sys
    from pathlib import Path
    from models.deepseek_v4_flash_lowlat.utils import validation_subprocess_command
    from golden import ratio_allclose, run

    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("-p", "--platform", type=str, default="a2a3", choices=["a2a3", "a2a3sim", "a5", "a5sim"])
    parser.add_argument("--sim", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--causal-regression-fixture", action="store_true", default=False,
                        help="Amplify the S=2 future-window-slot regression.")
    parser.add_argument("--short-window-fixture", action="store_true", default=False,
                        help="Use a short-window topk row with valid prefix + -1 padding.")
    parser.add_argument("--mixed-topk-fixture", action="store_true", default=False,
                        help="Use -1-padded window slots with valid compressed raw indices.")
    parser.add_argument("--cache-window-replacement-fixture", action="store_true", default=False,
                        help="Place a sentinel row inside the cache window prefix.")
    parser.add_argument("--golden-data", type=str, default=None)
    parser.add_argument("--save-data", action="store_true", default=False,
                        help="Freeze generated inputs and the torch golden for later --golden-data replay.")
    parser.add_argument("--enable-chip-swimlane", type=int, nargs="?", const=1, default=0,
                        choices=(0, 1, 2, 4))
    parser.add_argument("--enable-dep-gen", action="store_true", default=False,
                        help="Capture PTO2 dependency edges (deps.json); the swimlane "
                             "converter draws fanout/fanin arrows from the sibling file.")
    parser.add_argument("--enable-pmu", nargs="?", const=2, default=0, type=int, choices=[0, 1, 2, 4])
    parser.add_argument("--dump-passes", action="store_true", default=False)
    parser.add_argument("--compile-only", action="store_true", default=False)
    parser.add_argument("--max-seq-len", type=int, help="Import-time context capacity for HCA validation.")
    parser.add_argument("--full-cmp-tail", action="store_true", help="Validate all visible compressed rows.")
    parser.add_argument("--unmapped-compressed-fixture", action="store_true")
    args = parser.parse_args()
    if args.max_seq_len is None and args.golden_data is None and not args.full_cmp_tail:
        bounded = validation_subprocess_command(*sys.argv[1:], "--operator", "hca", "--max-seq-len", "32768")
        subprocess.run(bounded, check=True)
        explicit_fixture = (
            args.save_data or args.causal_regression_fixture or args.short_window_fixture or args.mixed_topk_fixture
            or args.cache_window_replacement_fixture or args.unmapped_compressed_fixture
        )
        if not explicit_fixture:
            subprocess.run([*bounded, "--unmapped-compressed-fixture"], check=True)
        return

    if args.golden_data is not None:
        import torch

        capacity_inputs = {
            "cmp_block_table": ((B, CMP_MAX_BLOCKS), torch.int32),
            "cmp_kv": ((CMP_BLOCK_NUM, HCA_CMP_STORAGE_BLOCK_SIZE, 1, HEAD_DIM), torch.bfloat16),
            "cmp_sparse_indices": ((T, HCA_CMP_TOPK), torch.int32),
        }
        for name, (shape, dtype) in capacity_inputs.items():
            path = Path(args.golden_data) / "in" / (name + ".pt")
            saved = torch.load(path, map_location="cpu", weights_only=True)
            if tuple(saved.shape) != shape or saved.dtype != dtype:
                parser.error(f"Replay layout for {name} differs. Pass the save-time --max-seq-len.")
            if args.unmapped_compressed_fixture and name == "cmp_block_table":
                if saved.shape[1] <= HCA_ATTN_K_TILE or bool((saved[:, [0, HCA_ATTN_K_TILE]] >= 0).any()):
                    parser.error("The replay must contain both unmapped compressed pages.")

    specs = build_tensor_specs_hca(
        args.causal_regression_fixture,
        args.short_window_fixture,
        args.mixed_topk_fixture,
        args.cache_window_replacement_fixture,
        full_cmp_tail=args.full_cmp_tail,
        unmapped_compressed_fixture=args.unmapped_compressed_fixture,
        replay=args.golden_data is not None,
    )

    print(f"compress_ratio={HCA_COMPRESS_RATIO} -> TOPK={HCA_TOPK} SPARSE_BLOCKS={HCA_SPARSE_BLOCKS} PADDED_TOPK={HCA_PADDED_TOPK}", flush=True)

    result = run(
        compile_only=args.compile_only,
        fn=sparse_attn_test_hca,
        specs=specs,
        golden_fn=golden_sparse_attn_hca,
        golden_data=args.golden_data,
        save_data=args.save_data,
        config=dict(
            dump_passes=args.dump_passes,
            backend_type=args.platform.removesuffix("sim"),
            execution_mode=args.sim or args.platform.endswith("sim"),
            device_id=args.device,
            enable_chip_swimlane=args.enable_chip_swimlane,
            enable_dep_gen=args.enable_dep_gen,
            enable_pmu=args.enable_pmu,
        ),
        rtol=1e-3,
        atol=1e-3,
        compare_fn={
            "attn_out": ratio_allclose(atol=1e-4, rtol=1.0 / 128),
        },
    )
    if not result.passed:
        if result.error:
            print(result.error)
        raise SystemExit(1)


if __name__ == "__main__":
    from models.deepseek_v4_flash_lowlat.utils import run_operator_validations

    run_operator_validations(
        {
            'swa': validate_swa,
            'hca': validate_hca,
        },
        standalone_options={
            "swa": {"--unmapped-window-fixture"},
            "hca": {"--max-seq-len", "--full-cmp-tail", "--mixed-topk-fixture", "--cache-window-replacement-fixture",
                    "--unmapped-compressed-fixture"},
        },
    )
