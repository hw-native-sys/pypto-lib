# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# devices: 1
"""DeepSeek-V4 SWA sparse attention with grouped output projection (decode).

Sliding window only: no compressed cache and no indexer.
"""


import pypto.language as pl

from config import (
    FLASH as M,
    DECODE_BATCH,
    TP,
    DECODE_SEQ,
    BLOCK_SIZE,
    KV_ORI_BLOCK_NUM,
)


# Dynamic shape variables.
T_DYN = pl.dynamic("T_DYN")  # T = B * S
ORI_BLOCK_NUM_DYN = pl.dynamic("ORI_BLOCK_NUM_DYN")
PACKED_HEAD_ROWS_DYN = pl.dynamic("PACKED_HEAD_ROWS_DYN")

# model config
B = DECODE_BATCH // TP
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
O_GROUP_IN = HEADS_PER_GROUP * HEAD_DIM
NEG_INF = -1.0e20

# paged KV cache
ORI_MAX_BLOCKS = (MAX_SEQ_LEN + BLOCK_SIZE - 1) // BLOCK_SIZE
ORI_BLOCK_NUM = KV_ORI_BLOCK_NUM

# tiling
QK_TASKS = 20                        # one AIC and two AIV records per worker
GATHER_RUN = 16          # window sub-tile probed for physical contiguity -> one bulk DMA
GATHER_PARTS = 2
GATHER_PART_ROWS = WIN // GATHER_PARTS
REQUEST_KV_ROWS = WIN + S - 1
H_TILE = 32
QK_PRE_LAUNCH = 1
QK_TRANSFER_SLOTS = QK_PRE_LAUNCH + 1
QK_SCORE_READY_EVENT = 0
QK_PROB_READY_EVENT = 1
QK_PV_READY_EVENT = 2
ATTN_K_TILE = 128
ROPE_TILE = 16
ROPE_INTERLEAVE_TILE = 2 * ROPE_TILE
T_PAD = ((T + 16 - 1) // 16) * 16  # T padded up to the 16-row cube M floor
ROPE_CS_T_TILE = S  # rope cos/sin row block: one request per block
ROPE_CS_WORKERS = 16
BIAS_T_TILE = 8     # swa_valid_bias row block; 32B-aligned FP32 rows
TOPK = WIN               # SWA sparse-K width: sliding window only
SPARSE_BLOCKS = 1        # the SWA window fits one attention K tile
PADDED_TOPK = SPARSE_BLOCKS * ATTN_K_TILE
ATTENTION_PUBLISH_WORKERS = 48
ATTENTION_PUBLISH_T_TILE = 2
LOCAL_O_GROUPS = O_GROUPS // TP
PUBLISH_GROUPS = H_TILE // HEADS_PER_GROUP
GROUP_T_PAD = TP * T_PAD
ATTENTION_WINDOW_ROWS = LOCAL_O_GROUPS * GROUP_T_PAD

if BLOCK_SIZE % GATHER_RUN != 0:
    raise ValueError("a contiguous run must not straddle two paged blocks")
if WIN % (GATHER_PARTS * GATHER_RUN) != 0:
    raise ValueError("the SWA window must contain complete gather partitions")
if WIN != ATTN_K_TILE:
    raise ValueError(f"SWA decode expects WIN ({WIN}) == ATTN_K_TILE ({ATTN_K_TILE})")
if H_TILE % HEADS_PER_GROUP != 0:
    raise ValueError(f"SWA head tile {H_TILE} must contain complete output groups")
if O_GROUPS % TP != 0:
    raise ValueError(f"output groups {O_GROUPS} must be divisible by TP size {TP}")
if T % ATTENTION_PUBLISH_T_TILE != 0:
    raise ValueError("local token capacity must contain complete attention publish tiles")


@pl.jit.inline(auto_scope=False)
def _swa_normalize_pack(
    sparse_blk_mi: pl.Tensor,
    sparse_blk_li: pl.Tensor,
    sparse_blk_oi: pl.Tensor,
    rope_cos_il: pl.Tensor,
    rope_sin_signed: pl.Tensor,
    o_packed_heads: pl.Tensor,
    attn_sink: pl.Tensor[[H], pl.FP32],
    rope_swap_idx: pl.Tensor[[H_TILE, ROPE_DIM], pl.INT32],
    m_t: pl.Scalar[pl.INDEX],
    m_h0: pl.Scalar[pl.INDEX],
):
    """Normalize, inverse-rotate and pack one head tile."""
    m_swap_idx = pl.load(rope_swap_idx, [0, 0], [H_TILE, ROPE_DIM], target_memory=pl.MemorySpace.Vec)
    m_swap_col = pl.cast(m_swap_idx, target_type=pl.FP32)
    m_head_range = pl.cast(pl.tile.arange(0, [1, H_TILE], dtype=pl.INT32), target_type=pl.FP32)
    m_head_offsets = pl.reshape(pl.mul(m_head_range, ROPE_DIM), [H_TILE, 1])
    m_swap_flat = pl.cast(pl.row_expand_add(m_swap_col, m_head_offsets), target_type=pl.INT32)
    m_gather_tmp = pl.create_tile([H_TILE, ROPE_DIM], dtype=pl.INT32, target_memory=pl.MemorySpace.Vec)
    m_sink_raw = pl.load(attn_sink, [m_h0], [H_TILE], target_memory=pl.MemorySpace.Vec)
    m_sink_col = pl.reshape(m_sink_raw, [H_TILE, 1])
    m_blk_base = m_t * H + m_h0
    m_mi = pl.load(sparse_blk_mi, [m_blk_base, 0], [H_TILE, 1], target_memory=pl.MemorySpace.Vec)
    m_li = pl.load(sparse_blk_li, [m_blk_base, 0], [H_TILE, 1], target_memory=pl.MemorySpace.Vec)
    m_oi = pl.load(sparse_blk_oi, [m_blk_base, 0], [H_TILE, HEAD_DIM], target_memory=pl.MemorySpace.Vec)

    n_sink = m_sink_col
    n_sink_delta = pl.sub(n_sink, m_mi)
    n_sink_exp = pl.exp(n_sink_delta)
    n_denom = pl.add(m_li, n_sink_exp)
    n_normalized = pl.row_expand_div(m_oi, n_denom)
    n_full = n_normalized[0:H_TILE, 0:HEAD_DIM]
    n_bf16 = pl.cast(n_full, target_type=pl.BF16, mode="rint")

    m_rope = n_full[:, NOPE_DIM:HEAD_DIM]
    m_swapped = pl.tile.gather(m_rope, m_swap_flat, m_gather_tmp)
    m_cos_il = pl.load(rope_cos_il, [m_t, 0], [1, ROPE_DIM], target_memory=pl.MemorySpace.Vec)
    m_sin_signed = pl.load(rope_sin_signed, [m_t, 0], [1, ROPE_DIM], target_memory=pl.MemorySpace.Vec)
    m_rope_cos = pl.col_expand_mul(m_rope, m_cos_il)
    m_swap_sin = pl.col_expand_mul(m_swapped, m_sin_signed)
    m_rot = pl.add(m_rope_cos, m_swap_sin)
    n_rope_bf16 = pl.cast(m_rot, target_type=pl.BF16, mode="rint")

    n_packed_bf16 = pl.tile.assemble(n_bf16, n_rope_bf16, [0, NOPE_DIM])
    m_g0 = m_h0 // HEADS_PER_GROUP
    for m_sg in pl.unroll(H_TILE // HEADS_PER_GROUP):
        m_src_h0 = m_sg * HEADS_PER_GROUP
        n_pack_row = (m_g0 + m_sg) * T_PAD + m_t
        n_dst_head = n_pack_row * HEADS_PER_GROUP
        n_pack_tile = pl.tile.slice(n_packed_bf16, [HEADS_PER_GROUP, HEAD_DIM], [m_src_h0, 0])
        pl.store(n_pack_tile, [n_dst_head, 0], o_packed_heads)
    return o_packed_heads


@pl.jit.inline(auto_scope=False)
def _sparse_attn_swa(
    q: pl.Tensor[[T_DYN, H, HEAD_DIM], pl.BF16],
    ori_kv: pl.Tensor[[ORI_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    swa_indices: pl.Tensor[[T_DYN, WIN], pl.INT32],
    swa_lens: pl.Tensor[[T_DYN], pl.INT32],
    sparse_bias: pl.Tensor[[T_DYN, PADDED_TOPK], pl.FP32],
    freqs_cos: pl.Tensor[[T_DYN, ROPE_DIM], pl.BF16],
    freqs_sin: pl.Tensor[[T_DYN, ROPE_DIM], pl.BF16],
    attn_sink: pl.Tensor[[H], pl.FP32],
    o_packed_heads: pl.Tensor[[PACKED_HEAD_ROWS_DYN, HEAD_DIM], pl.BF16],
    FUSE_FINAL: pl.constexpr,
):
    """Gather window KV, run QK/PV, and build inverse-RoPE metadata."""
    t_dim = pl.tensor.dim(q, 0)
    t_heads = t_dim * H
    request_count = t_dim // S
    t_blk = t_dim * (H // H_TILE) * SPARSE_BLOCKS * H_TILE
    rope_cs_blocks = t_dim // ROPE_CS_T_TILE
    ori_block_num = pl.tensor.dim(ori_kv, 0)
    ori_kv_flat = pl.reshape(ori_kv, [ori_block_num * BLOCK_SIZE, HEAD_DIM])
    # Consecutive speculative queries share one historical prefix. The caller
    # has already committed every current KV row to ``ori_kv``. Stage token 0's
    # complete valid prefix once per request, then append tokens 1..S-1. Before
    # the window fills every query starts at row 0; after it fills, query i
    # drops only the rows that have slid out of its window.
    swa_kv_flat = pl.create_tensor([request_count * REQUEST_KV_ROWS, HEAD_DIM], dtype=pl.BF16)
    gather_tids = pl.array.create(1, pl.TASK_ID)
    with pl.spmd(request_count * GATHER_PARTS, name_hint="swa_gather_kv", allow_early_resolve=True) as gather_tid:
        g_worker = pl.tile.get_block_idx()
        g_req = g_worker // GATHER_PARTS
        g_part = g_worker % GATHER_PARTS
        g_t0 = g_req * S
        g_base = g_req * REQUEST_KV_ROWS
        g_first_len = pl.read(swa_lens, [g_t0])
        g_part_row0 = g_part * GATHER_PART_ROWS
        if g_part == 0:
            g_zero_rows = pl.full([GATHER_PART_ROWS, HEAD_DIM], dtype=pl.BF16, value=0.0)
            swa_kv_flat[g_base : g_base + GATHER_PART_ROWS, 0 : HEAD_DIM] = g_zero_rows
        else:
            g_zero_tail = pl.full(
                [REQUEST_KV_ROWS - GATHER_PART_ROWS, HEAD_DIM],
                dtype=pl.BF16,
                value=0.0,
            )
            swa_kv_flat[
                g_base + GATHER_PART_ROWS : g_base + REQUEST_KV_ROWS,
                0 : HEAD_DIM,
            ] = g_zero_tail

        for g_sub in pl.range(GATHER_PART_ROWS // GATHER_RUN):
            g_sr0 = g_part_row0 + g_sub * GATHER_RUN
            g_sdst = g_base + g_sr0
            if g_sr0 + GATHER_RUN <= g_first_len:
                g_first = pl.read(swa_indices, [g_t0, g_sr0])
                g_last = pl.read(swa_indices, [g_t0, g_sr0 + GATHER_RUN - 1])
                g_run_ok = ((g_last - g_first) + pl.min(g_first, 0) * GATHER_RUN)
                if g_run_ok == GATHER_RUN - 1:
                    g_run_src = pl.cast(g_first, pl.INDEX)
                    g_run_rows = ori_kv_flat[g_run_src : g_run_src + GATHER_RUN, 0 : HEAD_DIM]
                    swa_kv_flat[g_sdst : g_sdst + GATHER_RUN, 0 : HEAD_DIM] = g_run_rows
                else:
                    g_head_rows = pl.min(BLOCK_SIZE - g_first % BLOCK_SIZE, GATHER_RUN)
                    g_tail_rows = GATHER_RUN - g_head_rows
                    g_split_ok = pl.cast(0, pl.INT32)
                    if g_first >= 0 and g_tail_rows > 0:
                        g_head_last = pl.read(swa_indices, [g_t0, g_sr0 + g_head_rows - 1])
                        g_tail_first = pl.read(swa_indices, [g_t0, g_sr0 + g_head_rows])
                        if g_head_last - g_first == g_head_rows - 1:
                            if g_tail_first >= 0 and g_last - g_tail_first == g_tail_rows - 1:
                                g_split_ok = pl.cast(1, pl.INT32)
                    if g_split_ok == 1:
                        g_head_src = pl.cast(g_first, pl.INDEX)
                        g_tail_src_i32 = pl.read(swa_indices, [g_t0, g_sr0 + g_head_rows])
                        g_tail_src = pl.cast(g_tail_src_i32, pl.INDEX)
                        g_head_tile = pl.load(ori_kv_flat, [g_head_src, 0], [GATHER_RUN, HEAD_DIM], valid_shape=[g_head_rows, HEAD_DIM])
                        g_tail_tile = pl.load(ori_kv_flat, [g_tail_src, 0], [GATHER_RUN, HEAD_DIM], valid_shape=[g_tail_rows, HEAD_DIM])
                        pl.store(g_head_tile, [g_sdst, 0], swa_kv_flat)
                        pl.store(g_tail_tile, [g_sdst + g_head_rows, 0], swa_kv_flat)
                    else:
                        for g_dr in pl.range(GATHER_RUN):
                            g_slot_i32 = pl.read(swa_indices, [g_t0, g_sr0 + g_dr])
                            if g_slot_i32 >= 0:
                                g_slot = pl.cast(g_slot_i32, pl.INDEX)
                                g_dst = g_sdst + g_dr
                                swa_kv_flat[g_dst : g_dst + 1, 0 : HEAD_DIM] = ori_kv_flat[g_slot : g_slot + 1, 0 : HEAD_DIM]
            else:
                for g_dr in pl.range(GATHER_RUN):
                    g_row = g_sr0 + g_dr
                    if g_row < g_first_len:
                        g_slot_i32 = pl.read(swa_indices, [g_t0, g_row])
                        if g_slot_i32 >= 0:
                            g_slot = pl.cast(g_slot_i32, pl.INDEX)
                            g_dst = g_base + g_row
                            swa_kv_flat[g_dst : g_dst + 1, 0 : HEAD_DIM] = ori_kv_flat[g_slot : g_slot + 1, 0 : HEAD_DIM]

        for g_token in pl.unroll(S - 1):
            g_t = g_t0 + g_token + 1
            g_len = pl.read(swa_lens, [g_t])
            g_slot_i32 = pl.read(swa_indices, [g_t, g_len - 1])
            g_dst_row = g_first_len + g_token
            if g_slot_i32 >= 0:
                if g_part == 0 and g_dst_row < GATHER_PART_ROWS:
                    g_slot = pl.cast(g_slot_i32, pl.INDEX)
                    g_dst = g_base + g_dst_row
                    g_slot_row = ori_kv_flat[g_slot : g_slot + 1, 0 : HEAD_DIM]
                    swa_kv_flat[g_dst : g_dst + 1, 0 : HEAD_DIM] = g_slot_row
                if g_part == GATHER_PARTS - 1 and g_dst_row >= GATHER_PART_ROWS:
                    g_slot = pl.cast(g_slot_i32, pl.INDEX)
                    g_dst = g_base + g_dst_row
                    g_slot_row = ori_kv_flat[g_slot : g_slot + 1, 0 : HEAD_DIM]
                    swa_kv_flat[g_dst : g_dst + 1, 0 : HEAD_DIM] = g_slot_row

    gather_tids[0] = gather_tid

    # Head-invariant interleaved cos and signed-sin rows, materialized once
    # alongside qk_pv.
    rope_cos_il = pl.create_tensor([T_PAD, ROPE_DIM], dtype=pl.FP32)
    rope_sin_signed = pl.create_tensor([T_PAD, ROPE_DIM], dtype=pl.FP32)
    rope_swap_idx = pl.create_tensor([H_TILE, ROPE_DIM], dtype=pl.INT32)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="rope_swap", allow_early_resolve=True) as swap_tid:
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

    with pl.spmd(pl.min(rope_cs_blocks, ROPE_CS_WORKERS), name_hint="rope_cs", deps=[swap_tid], allow_early_resolve=True) as rope_tid:
        for cs_block in pl.range(pl.tile.get_block_idx(), rope_cs_blocks, pl.min(rope_cs_blocks, ROPE_CS_WORKERS)):
            cs_rb = cs_block
            cs_t0 = cs_rb * ROPE_CS_T_TILE
            cs_ones = pl.full([ROPE_CS_T_TILE, ROPE_INTERLEAVE_TILE], dtype=pl.FP32, value=1.0)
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
                cs_cos = pl.cast(freqs_cos[cs_t0 : cs_t0 + ROPE_CS_T_TILE, cp_r0 : cp_r0 + ROPE_TILE], target_type=pl.FP32)
                cs_sin = pl.cast(freqs_sin[cs_t0 : cs_t0 + ROPE_CS_T_TILE, cp_r0 : cp_r0 + ROPE_TILE], target_type=pl.FP32)
                cs_cos_dup = pl.gather(cs_cos, dim=-1, index=cs_dup_idx)
                cs_sin_dup = pl.gather(cs_sin, dim=-1, index=cs_dup_idx)
                cs_sin_signed = pl.mul(cs_sin_dup, cs_sign)
                rope_cos_il[cs_t0 : cs_t0 + ROPE_CS_T_TILE, cp_c0 : cp_c0 + ROPE_INTERLEAVE_TILE] = cs_cos_dup
                rope_sin_signed[cs_t0 : cs_t0 + ROPE_CS_T_TILE, cp_c0 : cp_c0 + ROPE_INTERLEAVE_TILE] = cs_sin_signed


    q_flat = pl.reshape(q, [t_heads, HEAD_DIM])
    sparse_blk_mi = pl.create_tensor([t_blk, 1], dtype=pl.FP32)
    sparse_blk_li = pl.create_tensor([t_blk, 1], dtype=pl.FP32)
    sparse_blk_oi = pl.create_tensor([t_blk, HEAD_DIM], dtype=pl.FP32)
    # A window has one K block; overlap QK and PV across successive queries.
    transfer_rows = QK_TASKS * QK_TRANSFER_SLOTS * H
    score_transfer = pl.create_tensor([transfer_rows, ATTN_K_TILE], dtype=pl.FP32)
    probability_transfer = pl.create_tensor([transfer_rows, ATTN_K_TILE], dtype=pl.BF16)
    ffts_workspace = pl.create_tensor([256], dtype=pl.INT64)

    with pl.spmd(QK_TASKS, name_hint="qk_pv", deps=[gather_tids[0], rope_tid], allow_early_resolve=True) as qk_tid:
        qk_task = pl.tile.get_block_idx()
        pl.system.set_ffts(ffts_workspace)
        qk_count = pl.max((t_dim - qk_task + QK_TASKS - 1) // QK_TASKS, 0)
        qk_kv_l1 = pl.create_tile(
            [QK_TRANSFER_SLOTS * ATTN_K_TILE, HEAD_DIM],
            dtype=pl.BF16,
            target_memory=pl.MemorySpace.Mat,
        )
        for qk_tick in pl.range(qk_count + QK_PRE_LAUNCH):
            if qk_tick < qk_count:
                qk_t = qk_task + qk_tick * QK_TASKS
                qk_slot = qk_task * QK_TRANSFER_SLOTS + qk_tick % QK_TRANSFER_SLOTS
                qk_row = qk_slot * H
                qk_request = qk_t // S
                qk_token = qk_t % S
                qk_first_len = pl.read(swa_lens, [qk_request * S])
                qk_drop = pl.max(qk_first_len + qk_token - WIN, 0)
                qk_base = qk_request * REQUEST_KV_ROWS + qk_drop
                qk_q = pl.load(q_flat, [qk_t * H, 0], [H, HEAD_DIM], target_memory=pl.MemorySpace.Mat)
                qk_l1_row = (qk_tick % QK_TRANSFER_SLOTS) * ATTN_K_TILE
                qk_kv_l1 = pl.gather_row(
                    qk_kv_l1,
                    swa_kv_flat,
                    [qk_l1_row, 0],
                    [qk_base, 0],
                    [ATTN_K_TILE, HEAD_DIM],
                )
                qk_kv_l1_t = pl.tile.transpose_view(qk_kv_l1)
                qk_kv_t = pl.tile.slice(qk_kv_l1_t, [HEAD_DIM, ATTN_K_TILE], [0, qk_l1_row])
                qk_scores = pl.matmul(qk_q, qk_kv_t, out_dtype=pl.FP32)
                pl.store(qk_scores, [qk_row, 0], score_transfer)
                pl.system.sync_set(QK_SCORE_READY_EVENT, pipe=pl.PipeType.FIX, ffts_mode=2, core_type=pl.KernelType.AIC)
            if qk_tick >= QK_PRE_LAUNCH:
                pv_item = qk_tick - QK_PRE_LAUNCH
                pv_t = qk_task + pv_item * QK_TASKS
                pv_slot = qk_task * QK_TRANSFER_SLOTS + pv_item % QK_TRANSFER_SLOTS
                pl.system.sync_wait(QK_PROB_READY_EVENT, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
                pv_probability = pl.load(
                    probability_transfer, [pv_slot * H, 0], [H, ATTN_K_TILE], target_memory=pl.MemorySpace.Mat,
                )
                pv_l1_row = (pv_item % QK_TRANSFER_SLOTS) * ATTN_K_TILE
                pv_kv = pl.tile.slice(qk_kv_l1, [ATTN_K_TILE, HEAD_DIM], [pv_l1_row, 0])
                pv_output = pl.matmul(pv_probability, pv_kv, out_dtype=pl.FP32)
                pl.store(pv_output, [pv_t * H, 0], sparse_blk_oi)
                if FUSE_FINAL:
                    pl.system.sync_set(QK_PV_READY_EVENT, pipe=pl.PipeType.FIX, ffts_mode=2, core_type=pl.KernelType.AIC)

        for qk_aiv in pl.split_aiv(2, mode=pl.SplitMode.NONE):
            pl.system.set_ffts(ffts_workspace)
            qk_head = qk_aiv * (H // 2)
            qk_reduce_tmp = pl.create_tile([H // 2, ATTN_K_TILE], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
            qk_vector_count = qk_count
            if FUSE_FINAL:
                qk_vector_count = qk_count + 1
            for qk_item in pl.range(qk_vector_count):
                if qk_item < qk_count:
                    qk_t = qk_task + qk_item * QK_TASKS
                    qk_slot = qk_task * QK_TRANSFER_SLOTS + qk_item % QK_TRANSFER_SLOTS
                    qk_row = qk_slot * H + qk_head
                    pl.system.sync_wait(QK_SCORE_READY_EVENT, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
                    qk_scores_half = pl.load(score_transfer, [qk_row, 0], [H // 2, ATTN_K_TILE], target_memory=pl.MemorySpace.Vec)
                    qk_bias = pl.load(sparse_bias, [qk_t, 0], [1, ATTN_K_TILE], target_memory=pl.MemorySpace.Vec)
                    qk_scores_half = pl.col_expand_add(pl.mul(qk_scores_half, SOFTMAX_SCALE), qk_bias)
                    qk_mi = pl.row_max(qk_scores_half, qk_reduce_tmp)
                    qk_exp = pl.exp(pl.row_expand_sub(qk_scores_half, qk_mi))
                    qk_li = pl.row_sum(qk_exp, qk_reduce_tmp)
                    qk_probability = pl.cast(qk_exp, target_type=pl.BF16, mode="rint")
                    pl.store(qk_probability, [qk_row, 0], probability_transfer)
                    pl.store(qk_mi, [qk_t * H + qk_head, 0], sparse_blk_mi)
                    pl.store(qk_li, [qk_t * H + qk_head, 0], sparse_blk_li)
                    pl.system.sync_set(QK_PROB_READY_EVENT, pipe=pl.PipeType.MTE3, ffts_mode=2, core_type=pl.KernelType.AIV)
                if FUSE_FINAL and qk_item > 0:
                    qk_previous_t = qk_task + (qk_item - 1) * QK_TASKS
                    pl.system.sync_wait(QK_PV_READY_EVENT, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
                    _swa_normalize_pack(
                        sparse_blk_mi, sparse_blk_li, sparse_blk_oi,
                        rope_cos_il, rope_sin_signed, o_packed_heads,
                        attn_sink, rope_swap_idx, qk_previous_t, qk_head,
                    )


    return (
        sparse_blk_mi, sparse_blk_li, sparse_blk_oi,
        rope_cos_il, rope_sin_signed, rope_swap_idx,
        qk_tid, rope_tid,
    )


@pl.jit.inline(auto_scope=False)
def sparse_attn_swa(
    q: pl.Tensor[[T_DYN, H, HEAD_DIM], pl.BF16],
    ori_kv: pl.Tensor[[ORI_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    swa_indices: pl.Tensor[[T_DYN, WIN], pl.INT32],
    swa_lens: pl.Tensor[[T_DYN], pl.INT32],
    sparse_bias: pl.Tensor[[T_DYN, PADDED_TOPK], pl.FP32],
    freqs_cos: pl.Tensor[[T_DYN, ROPE_DIM], pl.BF16],
    freqs_sin: pl.Tensor[[T_DYN, ROPE_DIM], pl.BF16],
):
    """Return SWA statistics and inverse-RoPE metadata."""
    unused_sink = pl.create_tensor([H], dtype=pl.FP32)
    unused_packed = pl.create_tensor([1, HEAD_DIM], dtype=pl.BF16)
    return _sparse_attn_swa(
        q, ori_kv, swa_indices, swa_lens, sparse_bias, freqs_cos, freqs_sin,
        unused_sink, unused_packed, False,
    )


@pl.jit.inline(auto_scope=False)
def sparse_attn_swa_tp1(
    q: pl.Tensor[[T_DYN, H, HEAD_DIM], pl.BF16],
    ori_kv: pl.Tensor[[ORI_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    swa_indices: pl.Tensor[[T_DYN, WIN], pl.INT32],
    swa_lens: pl.Tensor[[T_DYN], pl.INT32],
    sparse_bias: pl.Tensor[[T_DYN, PADDED_TOPK], pl.FP32],
    attn_sink: pl.Tensor[[H], pl.FP32],
    freqs_cos: pl.Tensor[[T_DYN, ROPE_DIM], pl.BF16],
    freqs_sin: pl.Tensor[[T_DYN, ROPE_DIM], pl.BF16],
    o_packed_heads: pl.Tensor[[O_GROUPS * T_PAD * HEADS_PER_GROUP, HEAD_DIM], pl.BF16],
) -> tuple[pl.Tensor, pl.Scalar[pl.TASK_ID]]:
    """Normalize, inverse-rotate and pack heads in the QK/PV task."""
    (_mi, _li, _oi, _cos, _sin, _swap, qk_tid, _rope_tid) = _sparse_attn_swa(
        q, ori_kv, swa_indices, swa_lens, sparse_bias, freqs_cos, freqs_sin,
        attn_sink, o_packed_heads, True,
    )
    return o_packed_heads, qk_tid


@pl.jit
def sparse_attn_swa_test(
    q: pl.Tensor[[T_DYN, H, HEAD_DIM], pl.BF16],
    ori_kv: pl.Tensor[[ORI_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    swa_indices: pl.Tensor[[T_DYN, WIN], pl.INT32],
    swa_lens: pl.Tensor[[T_DYN], pl.INT32],
    attn_sink: pl.Tensor[[H], pl.FP32],
    freqs_cos: pl.Tensor[[T_DYN, ROPE_DIM], pl.BF16],
    freqs_sin: pl.Tensor[[T_DYN, ROPE_DIM], pl.BF16],
    o_packed_heads: pl.Out[pl.Tensor[[O_GROUPS, T_PAD * HEADS_PER_GROUP, HEAD_DIM], pl.BF16]],
):
    q.bind_dynamic(0, T_DYN)
    swa_indices.bind_dynamic(0, T_DYN)
    swa_lens.bind_dynamic(0, T_DYN)
    freqs_cos.bind_dynamic(0, T_DYN)
    freqs_sin.bind_dynamic(0, T_DYN)
    t_dim = pl.tensor.dim(q, 0)
    bias_blocks = t_dim // BIAS_T_TILE
    sparse_bias = pl.create_tensor([t_dim, PADDED_TOPK], dtype=pl.FP32)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="swa_valid_bias"):
        v_col = pl.cast(pl.arange(0, [1, ATTN_K_TILE], dtype=pl.INT32), target_type=pl.FP32)
        for vb in pl.range(bias_blocks):
            v_t0 = vb * BIAS_T_TILE
            v_col_m = pl.col_expand(pl.full([BIAS_T_TILE, ATTN_K_TILE], dtype=pl.FP32, value=0.0), v_col)
            v_lens = pl.cast(pl.reshape(swa_lens[v_t0 : v_t0 + BIAS_T_TILE], [BIAS_T_TILE, 1]), target_type=pl.FP32)
            v_valid = pl.minimum(pl.maximum(pl.neg(pl.row_expand_sub(v_col_m, v_lens)), 0.0), 1.0)
            sparse_bias[v_t0 : v_t0 + BIAS_T_TILE, 0:ATTN_K_TILE] = pl.mul(pl.sub(v_valid, 1.0), -NEG_INF)
    o_packed_flat = pl.reshape(o_packed_heads, [O_GROUPS * T_PAD * HEADS_PER_GROUP, HEAD_DIM])
    o_packed_flat, _ = sparse_attn_swa_tp1(
        q, ori_kv, swa_indices, swa_lens, sparse_bias,
        attn_sink, freqs_cos, freqs_sin,
        o_packed_flat,
    )
    return o_packed_heads


def golden_sparse_attn(tensors):
    """Torch reference for the SWA sparse-attention heads."""
    import torch

    q = tensors["q"].float()
    ori_kv = tensors["ori_kv"].float()
    ori_kv_flat = ori_kv.reshape(ori_kv.shape[0] * BLOCK_SIZE, HEAD_DIM)
    swa_indices = tensors["swa_indices"]
    swa_lens = tensors["swa_lens"]
    attn_sink = tensors["attn_sink"].float()
    cos = tensors["freqs_cos"].float()
    sin = tensors["freqs_sin"].float()

    tokens = q.shape[0]
    o = torch.zeros(tokens, H, HEAD_DIM)

    # Per-query-token attention. swa_indices is the authoritative physical
    # cache-row list; invalid tail columns are -1 and swa_lens gives the valid
    # prefix length.
    for t in range(tokens):
        valid_len = int(swa_lens[t].item())
        valid_slots = [int(v) for v in swa_indices[t, :valid_len].tolist() if int(v) >= 0]
        if not valid_slots:
            continue

        q_t = q[t]

        block_mi = []
        block_li = []
        block_oi = []
        for sb in range(SPARSE_BLOCKS):
            start = sb * ATTN_K_TILE
            end = min(start + ATTN_K_TILE, WIN)
            slots = swa_indices[t, start:end].tolist()
            valid_rows = [start + i < valid_len and int(slot) >= 0 for i, slot in enumerate(slots)]
            valid_tile = torch.tensor(valid_rows, dtype=torch.bool)
            if end - start < ATTN_K_TILE:
                valid_tile = torch.cat([valid_tile, torch.zeros(ATTN_K_TILE - (end - start), dtype=torch.bool)])
            valid_tile = valid_tile.to(device=ori_kv.device)
            kv_tile = torch.zeros(ATTN_K_TILE, HEAD_DIM, dtype=ori_kv.dtype, device=ori_kv.device)
            for r, slot in enumerate(slots):
                if r >= ATTN_K_TILE:
                    break
                slot_i = int(slot)
                if slot_i >= 0:
                    kv_tile[r] = ori_kv_flat[slot_i]
            scores = (q_t @ kv_tile.T) * SOFTMAX_SCALE
            scores = scores.masked_fill(~valid_tile.unsqueeze(0), NEG_INF)
            mi = scores.max(dim=-1, keepdim=True).values
            exp_scores = torch.exp(scores - mi).masked_fill(~valid_tile.unsqueeze(0), 0.0)
            li = exp_scores.sum(dim=-1, keepdim=True)
            oi = exp_scores.to(torch.bfloat16).float() @ kv_tile.to(torch.bfloat16).float()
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

    # Pack as [group, T_PAD, head-in-group, dim]; rows past the runtime token
    # count are capacity padding the kernel never writes.
    packed = tensors["o_packed_heads"].view(O_GROUPS, T_PAD, HEADS_PER_GROUP, HEAD_DIM)
    o_grouped = o.view(tokens, O_GROUPS, HEADS_PER_GROUP, HEAD_DIM)
    packed[:, :tokens] = o_grouped.permute(1, 0, 2, 3).to(torch.bfloat16)

def build_tensor_specs(
    causal_regression_fixture: bool = False,
    short_window_fixture: bool = False,
    batch: int = B,
):
    """Build deterministic demo tensors for the merged standalone harness."""
    tokens = batch * S
    import torch
    from golden import TensorSpec
    from utils import block_table

    def init_q():
        """Initialize the query tensor used by the decode attention stage."""
        q = torch.rand(tokens, H, HEAD_DIM) - 0.5
        if causal_regression_fixture:
            q[0].fill_(1.0)
        return q

    def init_ori_kv():
        """Initialize the sliding-window KV cache pages."""
        kv = torch.rand(ORI_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM) - 0.5
        if causal_regression_fixture:
            # Make token 1's newly appended row dominant. Token 0 must not see
            # it even though both queries consume slices of one request union.
            logical_row = WIN
            table = init_ori_block_table()
            physical_block = int(table[0, logical_row // BLOCK_SIZE].item())
            kv[physical_block, logical_row % BLOCK_SIZE, 0].fill_(8.0)
        return kv

    def init_attn_sink():
        """Initialize the per-head sink logits to zero."""
        return torch.zeros(H)

    def init_ori_block_table():
        """Build the demo block table for the sliding-window cache pages."""
        return block_table(batch=batch, table_blocks=ORI_MAX_BLOCKS, physical_blocks=ORI_BLOCK_NUM)

    def init_swa_lens():
        lens = torch.full((tokens,), WIN, dtype=torch.int32)
        if short_window_fixture:
            for t in range(tokens):
                lens[t] = min(17 + t % S, WIN)
        return lens

    def init_swa_indices():
        """Build physical cache-row indices for the standalone SWA fixture."""
        tbl = init_ori_block_table()
        indices = torch.full((tokens, WIN), -1, dtype=torch.int32)
        lens = init_swa_lens()
        for t in range(tokens):
            b = t // S
            s = t % S
            valid_len = int(lens[t].item())
            for w in range(valid_len):
                logical_row = w if short_window_fixture else s + w
                logical_blk = logical_row // BLOCK_SIZE
                intra = logical_row % BLOCK_SIZE
                blk = int(tbl[b, logical_blk].item())
                if blk >= 0:
                    indices[t, w] = blk * BLOCK_SIZE + intra
        return indices

    def init_cos():
        """Build the split-half cosine table used by the inverse-RoPE reference."""
        angles = torch.arange(tokens * HALF_ROPE).reshape(tokens, HALF_ROPE) * 1e-3
        cos_half = torch.cos(angles)
        return torch.cat([cos_half, cos_half], dim=-1)

    def init_sin():
        """Build the split-half sine table used by the inverse-RoPE reference."""
        angles = torch.arange(tokens * HALF_ROPE).reshape(tokens, HALF_ROPE) * 1e-3
        sin_half = torch.sin(angles)
        return torch.cat([sin_half, sin_half], dim=-1)

    return [
        TensorSpec("q", [tokens, H, HEAD_DIM], torch.bfloat16, init_value=init_q),
        TensorSpec("ori_kv", [ORI_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM], torch.bfloat16, init_value=init_ori_kv),
        TensorSpec("swa_indices", [tokens, WIN], torch.int32, init_value=init_swa_indices),
        TensorSpec("swa_lens", [tokens], torch.int32, init_value=init_swa_lens),
        TensorSpec("attn_sink", [H], torch.float32, init_value=init_attn_sink),
        TensorSpec("freqs_cos", [tokens, ROPE_DIM], torch.bfloat16, init_value=init_cos),
        TensorSpec("freqs_sin", [tokens, ROPE_DIM], torch.bfloat16, init_value=init_sin),
        TensorSpec("o_packed_heads", [O_GROUPS, T_PAD * HEADS_PER_GROUP, HEAD_DIM], torch.bfloat16),
    ]


if __name__ == "__main__":
    import argparse
    from golden import ratio_allclose, run

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a2a3", "a5"], default="a2a3")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument(
        "-b", "--batch", type=int, default=B,
        help=f"runtime request count; a multiple of 4 up to {B} (the compile-time upper bound). "
             "The token axis is pl.dynamic, so one compiled program serves every value.",
    )
    parser.add_argument(
        "--causal-regression-fixture", action="store_true", default=False,
        help="Amplify the S=2 future-window-slot regression.",
    )
    parser.add_argument(
        "--short-window-fixture", action="store_true", default=False,
        help="Use a short-window topk row with valid prefix + -1 padding.",
    )
    parser.add_argument("--save-data", action="store_true", help="Save inputs and golden outputs for replay.")
    parser.add_argument("--golden-data", type=str, default=None)
    parser.add_argument("--enable-chip-swimlane", type=int, nargs="?", const=1, default=0, choices=range(5))
    parser.add_argument(
        "--enable-dep-gen", action="store_true", default=False,
        help="Capture PTO2 dependency edges (deps.json); the swimlane converter draws "
             "fanout/fanin arrows from the sibling file.",
    )
    parser.add_argument("--enable-pmu", nargs="?", const=2, default=0, type=int, choices=[0, 1, 2, 4])
    parser.add_argument("--dump-passes", action="store_true", default=False)
    args = parser.parse_args()
    if args.batch < 4 or args.batch > B or args.batch % 4 != 0:
        parser.error(f"--batch must be a multiple of 4 in [4, {B}], got {args.batch}")

    print(f"TOPK={TOPK} SPARSE_BLOCKS={SPARSE_BLOCKS} PADDED_TOPK={PADDED_TOPK}", flush=True)

    result = run(
        fn=sparse_attn_swa_test,
        specs=build_tensor_specs(args.causal_regression_fixture, args.short_window_fixture, batch=args.batch),
        golden_fn=golden_sparse_attn,
        golden_data=args.golden_data,
        save_data=args.save_data,
        config=dict(
            dump_passes=args.dump_passes,
            backend_type=args.backend_type,
            execution_mode=args.execution_mode,
            device_id=args.device,
            enable_chip_swimlane=args.enable_chip_swimlane,
            enable_dep_gen=args.enable_dep_gen,
            enable_pmu=args.enable_pmu,
        ),
        rtol=1e-3,
        atol=1e-3,
        compare_fn={
            "o_packed_heads": ratio_allclose(
                atol=1e-4, rtol=1.0 / 128,
                valid_rows=args.batch * S * HEADS_PER_GROUP, valid_axis=1,
            ),
        },
    )
    if not result.passed:
        if result.error:
            print(result.error)
        raise SystemExit(1)
