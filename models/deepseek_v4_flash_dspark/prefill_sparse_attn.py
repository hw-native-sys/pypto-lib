# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DeepSeek-V4 token-major prefill sparse attention with grouped output projection."""


import pypto.language as pl

from config import (
    HBG_PROGRAM_CONTEXT_LIMIT,
    BLOCK_SIZE,
    HCA_CMP_STORAGE_BLOCK_SIZE,
    FLASH as M,
    FP32_NEG_INF,
    INT8_AMAX_EPS,
    INT8_SCALE_MAX,
    KV_ORI_BLOCK_NUM,
    PREFILL_BATCH,
    PREFILL_SEQ,
)
from prefill_metadata import REQUESTS_DYN
from prefill_o_proj import pack_o_proj_a_weights

# Longest sequence the model config admits; the host-side bound on token_count.
MAX_SEQ_LEN = M.max_position_embeddings

# Sparse attention's internal physical-row geometry and runtime workspace.
PREFILL_DENSE_TILE = 512
PREFILL_QUERY_TILE = 128
# Records what this kernel needs, NOT what it gets: a single-chip leaf has no
# ring knob, so the run takes the 256 MiB compile default.
PREFILL_RING_HEAP = (1024 * 1024 * 1024,) * 4

# Dynamic shape variables.
T_DYN = pl.dynamic("PREFILL_ATTN_T_DYN")
PACKED_ROWS_DYN = pl.dynamic("PREFILL_PACKED_ROWS_DYN")
SPARSE_ROPE_ROWS = pl.dynamic("PREFILL_SPARSE_ROPE_ROWS")
ORI_BLOCK_NUM_DYN = pl.dynamic("PREFILL_ORI_BLOCK_NUM_DYN")
CMP_BLOCK_NUM_DYN = pl.dynamic("PREFILL_CMP_BLOCK_NUM_DYN")

# model config
B = PREFILL_BATCH
S = PREFILL_SEQ
T = B * S
T_PAD = PREFILL_DENSE_TILE
PROJECTION_PAIR_TILE = 2 * T_PAD
D = M.hidden_size
H = M.num_attention_heads
HEAD_DIM = M.head_dim
ROPE_DIM = M.qk_rope_head_dim
ROPE_HALF = ROPE_DIM // 2
NOPE_DIM = M.nope_head_dim
IDX_TOPK = M.index_topk
WIN = M.sliding_window
TOPK = WIN + IDX_TOPK
SOFTMAX_SCALE = M.softmax_scale
O_LORA = M.o_lora_rank
O_GROUPS = M.o_groups
HEADS_PER_GROUP = H // O_GROUPS
PACKED_HEAD_ROWS = O_GROUPS * T_PAD * HEADS_PER_GROUP
O_GROUP_IN = HEADS_PER_GROUP * HEAD_DIM
SUPPORTED_COMPRESS_RATIOS = (0, 4, 128)
DEFAULT_COMPRESS_RATIO = 4
HCA_COMPRESS_RATIO = 128

# paged KV cache
PREFILL_SPARSE_TOPK = WIN + IDX_TOPK
ORI_BLOCK_NUM = KV_ORI_BLOCK_NUM
CSA_COMPRESSED_PAGE_LIMIT = (MAX_SEQ_LEN // DEFAULT_COMPRESS_RATIO + BLOCK_SIZE - 1) // BLOCK_SIZE
CMP_ROW_CAPACITY_F32 = float(CSA_COMPRESSED_PAGE_LIMIT * BLOCK_SIZE)
CMP_BLOCK_NUM = CSA_COMPRESSED_PAGE_LIMIT

# tiling
HEAD_TILE = 16  # storage / merge head-tile
QK_M_TILE = 64  # head rows cube-batched per QK/PV matmul
NUM_QK_CORES = 24
QK_PRE_LAUNCH = 2
QK_TRANSFER_SLOTS = QK_PRE_LAUNCH + 1
QK_SCORE_READY_EVENT = 0
QK_PROB_READY_EVENT = 1
QK_PV_READY_EVENT = 2
GATHER_TOKEN_TILE = 8
SPARSE_OPT_GATHER_ROW_TILE = 32
SPARSE_RAW_OFFSET_STRIDE = 16
SPARSE_OPT_CMP_GATHER_ROW_TILE = 16
SPARSE_OPT_CMP_GATHER_TOKEN_TILE = 8
CMP_PAGE_SHIFT = BLOCK_SIZE.bit_length() - 1
BIAS_TOKEN_TILE = 16
QUANT_TOKEN_TILE = 8
O_PROJ_PAD_ROWS = 256  # internal physical-tail alignment across Cube, quant and epilogue
ROPE_TILE = 16
ROPE_INTERLEAVE_TILE = 2 * ROPE_TILE
A_K_TILE = 256  # proj_a GM-to-L1 K fragment
B_K_TILE = 128  # proj_b_mm L0 K fragment
B_L1_K_TILE = 512  # proj_b_mm GM-to-L1 K fragment
PROJ_A_MM_N_TILE = 128  # proj_a cube N frag
PROJ_B_MM_N_TILE = 128  # proj_b_mm cube N fragment
PROJ_B_D_TILE = 512  # proj_b_mm D slab per task; its N frags loop inside the task
PROJ_B_ACT_N_TILE = 512  # proj_b_act vector N frag
QUANT_CHUNKS = 4  # quant dispatch width per group
PROJ_B_ACT_T_TILE = 16  # proj_b_act inner token tile for the O_GROUPS-way INT32->FP32 accumulate
PROJ_B_ACT_TASK_T_TILE = 32  # proj_b_act token block per task
ROPE_CS_T_TILE = 8  # rope cos/sin row block
# proj_a / proj_b cube M. Bounded by the 128 KiB L0C Acc (ROW_TILE*N_TILE*4) and by
# T_PAD: a taller row tile reads into the next group's slab and writes past the end
# of the row-indexed scratch.
PROJ_A_ROW_TILE = min(256, T_PAD)
PROJ_B_ROW_TILE = min(256, T_PAD)
O_PROJ_ROW_TILE = max(PROJ_A_ROW_TILE, PROJ_B_ROW_TILE)
# Task-array fan-outs; named because a deps= list comprehension cannot be hoisted
# out of the call (the tracer rejects a bare ListComp statement).
PA_NFRAGS = O_LORA // PROJ_A_MM_N_TILE
PB_DSLABS = D // PROJ_B_D_TILE
PREFILL_ATTN_TILE = 128  # sparse-K rows per compile-time block
PREFILL_ATTN_BLOCKS = (PREFILL_SPARSE_TOPK + PREFILL_ATTN_TILE - 1) // PREFILL_ATTN_TILE
PREFILL_SPARSE_PAD = PREFILL_ATTN_BLOCKS * PREFILL_ATTN_TILE
PREFILL_QUERY_BLOCKS = T_PAD // PREFILL_QUERY_TILE
MASK_ALIGN_ELEMS = 32 // 4
VALID_BLOCK_MASK_COLS = ((PREFILL_ATTN_BLOCKS + MASK_ALIGN_ELEMS - 1) // MASK_ALIGN_ELEMS) * MASK_ALIGN_ELEMS
# Padded sparse-window columns carrying real metadata entries.
SPARSE_BIAS_COLS = min(TOPK, PREFILL_SPARSE_PAD)
SPARSE_CMP_BIAS_COLS = max(0, SPARSE_BIAS_COLS - WIN)

# HCA streaming tiling.
HCA_ATTN_TILE = 128
HCA_CMP_PAGES_PER_WORK = HCA_ATTN_TILE // HCA_CMP_STORAGE_BLOCK_SIZE
HCA_CMP_GATHER_PAGE_TILE = 16
HCA_CMP_GATHER_ROW_TILE = HCA_CMP_GATHER_PAGE_TILE * HCA_CMP_STORAGE_BLOCK_SIZE
HCA_CMP_GATHER_WORKERS = 32
HCA_CMP_MAX_BLOCKS = (MAX_SEQ_LEN // HCA_COMPRESS_RATIO + HCA_CMP_STORAGE_BLOCK_SIZE - 1) // HCA_CMP_STORAGE_BLOCK_SIZE
HCA_CMP_WORK_COUNT = (HCA_CMP_MAX_BLOCKS + HCA_CMP_PAGES_PER_WORK - 1) // HCA_CMP_PAGES_PER_WORK
HCA_CMP_PAD_ROWS = HCA_CMP_WORK_COUNT * HCA_ATTN_TILE
HCA_WORK_VALID_STRIDE = 16  # one 64-byte cache line per INT32 writer
HCA_QUERY_TILE = 128
HCA_LOG_WEIGHT_MARGIN = 32.0
HCA_RAW_QK_CORES = 24
HCA_GATHER_TOKEN_TILE = 8
HCA_OVERLAP_ROW_TILE = 8  # 32-byte FP32 reduction result

assert WIN == PREFILL_ATTN_TILE, (
    f"Sparse prefill expects WIN ({WIN}) == PREFILL_ATTN_TILE ({PREFILL_ATTN_TILE})"
)
assert O_PROJ_PAD_ROWS % PROJ_A_ROW_TILE == 0
assert O_PROJ_PAD_ROWS % PROJ_B_ROW_TILE == 0
assert O_PROJ_PAD_ROWS % QUANT_TOKEN_TILE == 0
assert O_PROJ_PAD_ROWS % PROJ_B_ACT_TASK_T_TILE == 0

@pl.jit.inline(auto_scope=False)
def prepare_sparse_attn_rope(
    freqs_cos: pl.Tensor[[T_DYN, ROPE_DIM], pl.BF16],
    freqs_sin: pl.Tensor[[T_DYN, ROPE_DIM], pl.BF16],
    source_base: pl.Scalar[pl.INDEX],
    rows: pl.Scalar[pl.INDEX],
    active: pl.Scalar[pl.INT32],
):
    """Prepare inverse RoPE coefficients for one local physical query interval."""
    row_blocks = (rows + ROPE_CS_T_TILE - 1) // ROPE_CS_T_TILE
    inverse_rope = pl.create_tensor([row_blocks * ROPE_CS_T_TILE, 2 * ROPE_DIM], dtype=pl.FP32)
    inverse_swap_idx = pl.create_tensor([HEAD_TILE, ROPE_DIM], dtype=pl.INT32)
    ready = pl.array.create(1, pl.TASK_ID)
    if active > 0:
        with pl.spmd(row_blocks * (ROPE_HALF // ROPE_TILE), name_hint="prefill_inverse_rope") as prepared:
            block = pl.tile.get_block_idx()
            cp = block % (ROPE_HALF // ROPE_TILE)
            row_block = block // (ROPE_HALF // ROPE_TILE)
            cp_r0 = cp * ROPE_TILE
            cp_c0 = 2 * cp_r0

            if row_block == 0:
                swap_ones = pl.full([HEAD_TILE, ROPE_DIM], dtype=pl.FP32, value=1.0)
                swap_ramp = pl.cast(pl.arange(0, [1, ROPE_DIM], dtype=pl.INT32), target_type=pl.FP32)
                swap_col = pl.col_expand_mul(swap_ones, swap_ramp)
                swap_dup_i32 = pl.cast(pl.mul(swap_col, 0.5), target_type=pl.INT32, mode="trunc")
                swap_dup_f = pl.cast(swap_dup_i32, target_type=pl.FP32)
                swap_lane = pl.sub(swap_col, pl.mul(swap_dup_f, 2.0))  # j%2
                swap_pair_f = pl.sub(pl.add(swap_col, 1.0), pl.mul(swap_lane, 2.0))  # j^1
                swap_idx = pl.cast(swap_pair_f, target_type=pl.INT32)
                inverse_swap_idx[:, cp_c0 : cp_c0 + ROPE_INTERLEAVE_TILE] = swap_idx[
                    :, cp_c0 : cp_c0 + ROPE_INTERLEAVE_TILE
                ]

            cs_ones = pl.full([ROPE_CS_T_TILE, ROPE_INTERLEAVE_TILE], dtype=pl.FP32, value=1.0)
            cs_ramp_i32 = pl.arange(0, [1, ROPE_INTERLEAVE_TILE], dtype=pl.INT32)
            cs_ramp = pl.cast(cs_ramp_i32, target_type=pl.FP32)
            cs_col = pl.col_expand_mul(cs_ones, cs_ramp)
            cs_dup_i32 = pl.cast(pl.mul(cs_col, 0.5), target_type=pl.INT32, mode="trunc")
            cs_dup_f = pl.cast(cs_dup_i32, target_type=pl.FP32)
            cs_dup_idx = pl.cast(cs_dup_f, target_type=pl.INT32)  # j>>1
            cs_lane = pl.sub(cs_col, pl.mul(cs_dup_f, 2.0))  # j%2
            cs_sign = pl.neg(pl.sub(pl.mul(cs_lane, 2.0), 1.0))  # [+1,-1,...]
            cs_local_t0 = row_block * ROPE_CS_T_TILE
            cs_t0 = source_base + cs_local_t0
            cs_rows = pl.min(ROPE_CS_T_TILE, rows - cs_local_t0)
            cs_cos_rows = pl.slice(
                freqs_cos,
                [ROPE_CS_T_TILE, ROPE_TILE],
                [cs_t0, cp_r0],
                valid_shape=[cs_rows, ROPE_TILE],
            )
            cs_sin_rows = pl.slice(
                freqs_sin,
                [ROPE_CS_T_TILE, ROPE_TILE],
                [cs_t0, cp_r0],
                valid_shape=[cs_rows, ROPE_TILE],
            )
            cs_cos = pl.cast(cs_cos_rows, target_type=pl.FP32)
            cs_sin = pl.cast(cs_sin_rows, target_type=pl.FP32)
            cs_cos_il = pl.gather(cs_cos, dim=-1, index=cs_dup_idx)
            cs_sin_il = pl.gather(cs_sin, dim=-1, index=cs_dup_idx)
            cs_sin_signed = pl.mul(cs_sin_il, cs_sign)
            inverse_rope[
                cs_local_t0 : cs_local_t0 + ROPE_CS_T_TILE,
                cp_c0 : cp_c0 + ROPE_INTERLEAVE_TILE,
            ] = cs_cos_il
            inverse_rope[
                cs_local_t0 : cs_local_t0 + ROPE_CS_T_TILE,
                ROPE_DIM + cp_c0 : ROPE_DIM + cp_c0 + ROPE_INTERLEAVE_TILE,
            ] = cs_sin_signed
        ready[0] = prepared
    else:
        ready[0] = pl.system.task_dummy(deps=[])
    return inverse_rope, inverse_swap_idx, ready[0]


@pl.jit.inline
def _hca_panel_probabilities(
    scores: pl.Tile[[QK_M_TILE // 2, HCA_ATTN_TILE], pl.FP32], visible: pl.Scalar[pl.INDEX],
    tmp: pl.Tile[[QK_M_TILE // 2, HCA_ATTN_TILE], pl.FP32],
):
    scaled = pl.mul(scores, SOFTMAX_SCALE)
    valid = pl.set_validshape(scaled, QK_M_TILE // 2, visible)
    masked = pl.fillpad(valid, pad_value=pl.PadValue.min)
    maximum = pl.row_max(masked, tmp)
    exponentials = pl.exp(pl.row_expand_sub(masked, maximum))
    denominator = pl.row_sum(exponentials, tmp)
    probabilities = pl.cast(exponentials, target_type=pl.BF16, mode="rint")
    return probabilities, maximum, denominator


@pl.jit.inline
def _hca_normalize_and_pack(
    left: pl.Tile[[HEADS_PER_GROUP, HEAD_DIM // 2], pl.FP32],
    right: pl.Tile[[HEADS_PER_GROUP, HEAD_DIM // 2], pl.FP32],
    group_denom: pl.Tile[[HEADS_PER_GROUP, 1], pl.FP32],
    cos_il: pl.Tile[[1, ROPE_DIM], pl.FP32],
    sin_signed: pl.Tile[[1, ROPE_DIM], pl.FP32],
    swap_index: pl.Tile[[HEADS_PER_GROUP, ROPE_DIM], pl.INT32],
    gather_tmp: pl.Tile[[HEADS_PER_GROUP, ROPE_DIM], pl.INT32],
    output_group: pl.Scalar[pl.INDEX],
    dense_row: pl.Scalar[pl.INDEX],
    o_packed_heads: pl.Tensor,
):
    """Normalize and inverse-rotate one group for the output projection."""
    norm_left = pl.row_expand_div(left, group_denom)
    norm_right = pl.row_expand_div(right, group_denom)
    rope = pl.tile.slice(norm_right, [HEADS_PER_GROUP, ROPE_DIM], [0, NOPE_DIM - HEAD_DIM // 2])
    swapped = pl.tile.gather(norm_right, swap_index, gather_tmp)
    rope_cos = pl.col_expand_mul(rope, cos_il)
    swapped_sin = pl.col_expand_mul(swapped, sin_signed)
    rotated = pl.add(rope_cos, swapped_sin)
    left_bf16 = pl.cast(norm_left, target_type=pl.BF16, mode="rint")
    right_bf16 = pl.cast(norm_right, target_type=pl.BF16, mode="rint")
    rot_bf16 = pl.cast(rotated, target_type=pl.BF16, mode="rint")
    right_packed = pl.tile.assemble(right_bf16, rot_bf16, [0, NOPE_DIM - HEAD_DIM // 2])
    left_nd = pl.tile.reshape(left_bf16, [1, 1, HEADS_PER_GROUP, HEAD_DIM // 2])
    right_nd = pl.tile.reshape(right_packed, [1, 1, HEADS_PER_GROUP, HEAD_DIM // 2])
    pl.tile.store(left_nd, [output_group, dense_row, 0, 0], o_packed_heads)
    pl.tile.store(right_nd, [output_group, dense_row, 0, HEAD_DIM // 2], o_packed_heads)


@pl.jit.inline
def _hca_merge_packed_heads(
    running_m: pl.Tile[[QK_M_TILE // 2, 1], pl.FP32], running_l: pl.Tile[[QK_M_TILE // 2, 1], pl.FP32],
    running_left: pl.Tile[[QK_M_TILE // 2, HEAD_DIM // 2], pl.FP32], running_right: pl.Tile[[QK_M_TILE // 2, HEAD_DIM // 2], pl.FP32],
    first_head: pl.Scalar[pl.INDEX], qk_local_t: pl.Scalar[pl.INDEX], dense_query_base: pl.Scalar[pl.INDEX], query_base: pl.Scalar[pl.INDEX],
    attn_sink_col: pl.Tensor, stream_state_m: pl.Tensor, stream_state_l: pl.Tensor, stream_heads: pl.Tensor,
    inverse_rope: pl.Tensor, inverse_swap_idx: pl.Tensor, o_packed_heads: pl.Tensor,
):
    # Merge the raw window with the compressed head halves in vector memory.
    raw_row = qk_local_t * H + first_head
    raw_m = pl.load(stream_state_m, [raw_row, 0], [QK_M_TILE // 2, 1], target_memory=pl.MemorySpace.Vec)
    raw_l = pl.load(stream_state_l, [raw_row, 0], [QK_M_TILE // 2, 1], target_memory=pl.MemorySpace.Vec)
    merged_m = pl.maximum(raw_m, running_m)
    raw_factor = pl.exp(pl.sub(raw_m, merged_m))
    cmp_factor = pl.exp(pl.sub(running_m, merged_m))
    merged_l = pl.add(pl.mul(raw_factor, raw_l), pl.mul(cmp_factor, running_l))
    sink_values = pl.load(attn_sink_col, [first_head, 0], [QK_M_TILE // 2, 1], target_memory=pl.MemorySpace.Vec)
    sink_tile = pl.add(pl.sub(merged_m, merged_m), sink_values)
    denom = pl.add(merged_l, pl.exp(pl.sub(sink_tile, merged_m)))
    dense_row = dense_query_base + qk_local_t
    cos_il = pl.load(inverse_rope, [query_base + qk_local_t, 0], [1, ROPE_DIM], target_memory=pl.MemorySpace.Vec)
    sin_signed = pl.load(inverse_rope, [query_base + qk_local_t, ROPE_DIM], [1, ROPE_DIM], target_memory=pl.MemorySpace.Vec)
    swap = pl.load(inverse_swap_idx, [0, 0], [HEADS_PER_GROUP, ROPE_DIM], target_memory=pl.MemorySpace.Vec)
    head_rows = pl.tile.arange(0, [1, HEADS_PER_GROUP], dtype=pl.INT32)
    head_offsets = pl.reshape(pl.mul(head_rows, HEAD_DIM // 2), [HEADS_PER_GROUP, 1])
    rope_offsets = pl.add(head_offsets, NOPE_DIM - HEAD_DIM // 2)
    swap_index = pl.row_expand_add(swap, rope_offsets)
    gather_tmp = pl.create_tile([HEADS_PER_GROUP, ROPE_DIM], dtype=pl.INT32, target_memory=pl.MemorySpace.Vec)
    for group in pl.range((QK_M_TILE // 2) // HEADS_PER_GROUP):
        local_head = group * HEADS_PER_GROUP
        group_denom = pl.tile.slice(denom, [HEADS_PER_GROUP, 1], [local_head, 0])
        left = pl.tile.slice(running_left, [HEADS_PER_GROUP, HEAD_DIM // 2], [local_head, 0])
        right = pl.tile.slice(running_right, [HEADS_PER_GROUP, HEAD_DIM // 2], [local_head, 0])
        raw_weight = pl.tile.slice(raw_factor, [HEADS_PER_GROUP, 1], [local_head, 0])
        cmp_weight = pl.tile.slice(cmp_factor, [HEADS_PER_GROUP, 1], [local_head, 0])
        raw_left = pl.load(stream_heads, [raw_row + local_head, 0], [HEADS_PER_GROUP, HEAD_DIM // 2])
        raw_right = pl.load(stream_heads, [raw_row + local_head, HEAD_DIM // 2], [HEADS_PER_GROUP, HEAD_DIM // 2])
        scaled_left = pl.row_expand_mul(left, cmp_weight)
        merged_left = pl.add(pl.row_expand_mul(raw_left, raw_weight), scaled_left)
        scaled_right = pl.row_expand_mul(right, cmp_weight)
        merged_right = pl.add(pl.row_expand_mul(raw_right, raw_weight), scaled_right)
        output_group = first_head // HEADS_PER_GROUP + group
        _hca_normalize_and_pack(
            merged_left, merged_right, group_denom, cos_il, sin_signed,
            swap_index, gather_tmp, output_group, dense_row, o_packed_heads,
        )


@pl.jit.inline
def _hca_pack_combined_heads(
    values: pl.Tensor, denominators: pl.Tensor, row: pl.Scalar[pl.INDEX], first_head: pl.Scalar[pl.INDEX],
    qk_local_t: pl.Scalar[pl.INDEX], dense_query_base: pl.Scalar[pl.INDEX], query_base: pl.Scalar[pl.INDEX],
    inverse_rope: pl.Tensor, inverse_swap_idx: pl.Tensor, o_packed_heads: pl.Tensor,
):
    """Normalize the joint value accumulator and pack inverse-rotated O-projection heads."""
    dense_row = dense_query_base + qk_local_t
    cos_il = pl.load(inverse_rope, [query_base + qk_local_t, 0], [1, ROPE_DIM], target_memory=pl.MemorySpace.Vec)
    sin_signed = pl.load(inverse_rope, [query_base + qk_local_t, ROPE_DIM], [1, ROPE_DIM], target_memory=pl.MemorySpace.Vec)
    swap = pl.load(inverse_swap_idx, [0, 0], [HEADS_PER_GROUP, ROPE_DIM], target_memory=pl.MemorySpace.Vec)
    head_rows = pl.tile.arange(0, [1, HEADS_PER_GROUP], dtype=pl.INT32)
    head_offsets = pl.reshape(pl.mul(head_rows, HEAD_DIM // 2), [HEADS_PER_GROUP, 1])
    rope_offsets = pl.add(head_offsets, NOPE_DIM - HEAD_DIM // 2)
    swap_index = pl.row_expand_add(swap, rope_offsets)
    gather_tmp = pl.create_tile([HEADS_PER_GROUP, ROPE_DIM], dtype=pl.INT32, target_memory=pl.MemorySpace.Vec)
    for group in pl.range((QK_M_TILE // 2) // HEADS_PER_GROUP):
        local_head = group * HEADS_PER_GROUP
        group_denom = pl.load(denominators, [row + local_head, 0], [HEADS_PER_GROUP, 1])
        left = pl.load(values, [row + local_head, 0], [HEADS_PER_GROUP, HEAD_DIM // 2])
        right = pl.load(values, [row + local_head, HEAD_DIM // 2], [HEADS_PER_GROUP, HEAD_DIM // 2])
        output_group = first_head // HEADS_PER_GROUP + group
        _hca_normalize_and_pack(
            left, right, group_denom, cos_il, sin_signed,
            swap_index, gather_tmp, output_group, dense_row, o_packed_heads,
        )


@pl.jit.inline(auto_scope=False)
def _hca_short_panel_wave(
    q_flat: pl.Tensor, raw_kv: pl.Tensor, raw_valid: pl.Tensor, raw_offsets: pl.Tensor,
    cmp_work_kv: pl.Tensor, cmp_work_valid: pl.Tensor, position_ids: pl.Tensor, attn_sink_col: pl.Tensor,
    inverse_rope: pl.Tensor, inverse_swap_idx: pl.Tensor, o_packed_heads: pl.Tensor,
    query_base: pl.Scalar[pl.INDEX], request_end: pl.Scalar[pl.INDEX], dense_query_base: pl.Scalar[pl.INDEX],
    raw_ready: pl.Scalar[pl.TASK_ID], last_wave: pl.Array[1, pl.TASK_ID],
) -> pl.Scalar[pl.TASK_ID]:
    """Stream raw-window and compressed scores through one softmax and value accumulation."""
    transfer_rows = HCA_RAW_QK_CORES * QK_TRANSFER_SLOTS * H
    raw_scores = pl.create_tensor([transfer_rows, WIN], dtype=pl.FP32)
    cmp_scores = pl.create_tensor([transfer_rows, HCA_ATTN_TILE], dtype=pl.FP32)
    raw_probs = pl.create_tensor([transfer_rows, WIN], dtype=pl.BF16)
    cmp_probs = pl.create_tensor([transfer_rows, HCA_ATTN_TILE], dtype=pl.BF16)
    cmp_lows = pl.create_tensor([transfer_rows, HCA_ATTN_TILE], dtype=pl.BF16)
    combined_values = pl.create_tensor([transfer_rows, HEAD_DIM], dtype=pl.FP32)
    denominators = pl.create_tensor([transfer_rows, 1], dtype=pl.FP32)
    ffts = pl.create_tensor([256], dtype=pl.INT64)
    with pl.spmd(HCA_RAW_QK_CORES, name_hint="hca_stream_combined_qk_pv", deps=[raw_ready, last_wave[0]], allow_early_resolve=True) as completed:
        worker = pl.tile.get_block_idx()
        pl.system.set_ffts(ffts)
        count = pl.max(
            (pl.min(HCA_QUERY_TILE, pl.max(request_end - query_base, 0)) - worker + HCA_RAW_QK_CORES - 1) // HCA_RAW_QK_CORES, 0,
        )
        has_page = pl.read(cmp_work_valid, [0, 0])
        common_keys = pl.tile.create([HCA_ATTN_TILE, HEAD_DIM], pl.BF16, target_memory=pl.Mem.Mat)
        if has_page > 0:
            common_keys = pl.tile.gather_row(
                common_keys, cmp_work_kv, [0, 0], [0, 0], [HCA_ATTN_TILE, HEAD_DIM],
            )
        for tick in pl.range(count + QK_PRE_LAUNCH):
            if tick < count:
                local = worker + tick * HCA_RAW_QK_CORES
                t = query_base + local
                row = (worker * QK_TRANSFER_SLOTS + tick % QK_TRANSFER_SLOTS) * H
                base = pl.cast(pl.read(raw_offsets, [local, 0]), pl.INDEX)
                q = pl.load(q_flat, [t * H, 0], [H, HEAD_DIM], target_memory=pl.MemorySpace.Mat)
                window = pl.load(raw_kv, [base, 0], [WIN, HEAD_DIM], target_memory=pl.MemorySpace.Mat)
                raw = pl.matmul(q, pl.tile.transpose_view(window), out_dtype=pl.FP32)
                pl.store(raw, [row, 0], raw_scores)
                if has_page > 0 and pl.read(position_ids, [t]) >= HCA_COMPRESS_RATIO - 1:
                    compressed = pl.matmul(q, pl.tile.transpose_view(common_keys), out_dtype=pl.FP32)
                    pl.store(compressed, [row, 0], cmp_scores)
                pl.system.sync_set(QK_SCORE_READY_EVENT, pipe=pl.PipeType.FIX, ffts_mode=2, core_type=pl.KernelType.AIC)
            if tick >= QK_PRE_LAUNCH:
                item = tick - QK_PRE_LAUNCH
                local = worker + item * HCA_RAW_QK_CORES
                row = (worker * QK_TRANSFER_SLOTS + item % QK_TRANSFER_SLOTS) * H
                base = pl.cast(pl.read(raw_offsets, [local, 0]), pl.INDEX)
                pl.system.sync_wait(QK_PROB_READY_EVENT, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
                raw_probability = pl.load(raw_probs, [row, 0], [H, WIN], target_memory=pl.MemorySpace.Mat)
                raw_keys = pl.load(raw_kv, [base, 0], [WIN, HEAD_DIM], target_memory=pl.MemorySpace.Mat)
                value = pl.matmul(raw_probability, raw_keys, out_dtype=pl.FP32)
                if has_page > 0 and pl.read(position_ids, [query_base + local]) >= HCA_COMPRESS_RATIO - 1:
                    cmp_probability = pl.load(cmp_probs, [row, 0], [H, HCA_ATTN_TILE], target_memory=pl.MemorySpace.Mat)
                    value = pl.matmul_acc(value, cmp_probability, common_keys)
                    correction = pl.load(cmp_lows, [row, 0], [H, HCA_ATTN_TILE], target_memory=pl.MemorySpace.Mat)
                    value = pl.matmul_acc(value, correction, common_keys)
                pl.store(value, [row, 0], combined_values)
                pl.system.sync_set(QK_PV_READY_EVENT, pipe=pl.PipeType.FIX, ffts_mode=2, core_type=pl.KernelType.AIC)
        for lane in pl.split_aiv(2, mode=pl.SplitMode.NONE):
            pl.system.set_ffts(ffts)
            head = lane * (H // 2)
            sink = pl.load(attn_sink_col, [head, 0], [H // 2, 1], target_memory=pl.MemorySpace.Vec)
            tmp = pl.create_tile([H // 2, WIN], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
            for vec_tick in pl.range(count + QK_PRE_LAUNCH):
                if vec_tick < count:
                    vec_local = worker + vec_tick * HCA_RAW_QK_CORES
                    vec_row = (worker * QK_TRANSFER_SLOTS + vec_tick % QK_TRANSFER_SLOTS) * H + head
                    visible = pl.min(HCA_ATTN_TILE, (pl.max(pl.read(position_ids, [query_base + vec_local]), -1) + 1) // HCA_COMPRESS_RATIO)
                    pl.system.sync_wait(QK_SCORE_READY_EVENT, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
                    vec_raw = pl.load(raw_scores, [vec_row, 0], [H // 2, WIN], target_memory=pl.MemorySpace.Vec)
                    valid = pl.load(raw_valid, [vec_local, 0], [1, WIN], target_memory=pl.MemorySpace.Vec)
                    bias = pl.mul(pl.sub(valid, 1.0), -FP32_NEG_INF)
                    raw_masked = pl.col_expand_add(pl.mul(vec_raw, SOFTMAX_SCALE), bias)
                    raw_peak = pl.row_max(raw_masked, tmp)
                    raw_exp = pl.col_expand_mul(pl.exp(pl.row_expand_sub(raw_masked, raw_peak)), valid)
                    raw_sum = pl.row_sum(raw_exp, tmp)
                    raw_rounded = pl.cast(pl.cast(raw_exp, target_type=pl.BF16, mode="rint"), target_type=pl.FP32)
                    # Keep the original raw BF16 probabilities when the raw maximum is within 32 logits.
                    # Larger sink or compressed scores shift the reference up to bound both exponentials.
                    base_peak = pl.maximum(raw_peak, pl.sub(sink, HCA_LOG_WEIGHT_MARGIN))
                    if has_page > 0 and visible > 0:
                        comp = pl.load(cmp_scores, [vec_row, 0], [H // 2, HCA_ATTN_TILE], target_memory=pl.MemorySpace.Vec)
                        comp_scaled = pl.mul(comp, SOFTMAX_SCALE)
                        comp_masked = pl.fillpad(pl.set_validshape(comp_scaled, H // 2, visible), pad_value=pl.PadValue.min)
                        comp_peak = pl.row_max(comp_masked, tmp)
                        common_peak = pl.maximum(base_peak, pl.sub(comp_peak, HCA_LOG_WEIGHT_MARGIN))
                        comp_exp = pl.exp(pl.row_expand_sub(comp_masked, comp_peak))
                        comp_factor = pl.exp(pl.sub(comp_peak, common_peak))
                        comp_sum = pl.mul(pl.row_sum(comp_exp, tmp), comp_factor)
                        comp_rounded = pl.cast(pl.cast(comp_exp, target_type=pl.BF16, mode="rint"), target_type=pl.FP32)
                        comp_scaled_p = pl.row_expand_mul(comp_rounded, comp_factor)
                        comp_high = pl.cast(comp_scaled_p, target_type=pl.BF16, mode="rint")
                        pl.store(comp_high, [vec_row, 0], cmp_probs)
                        # Preserve the panel-local BF16 rounding after rescaling to the shared reference.
                        comp_delta = pl.sub(comp_scaled_p, pl.cast(comp_high, target_type=pl.FP32))
                        pl.store(pl.cast(comp_delta, target_type=pl.BF16, mode="rint"), [vec_row, 0], cmp_lows)
                    else:
                        common_peak = base_peak
                        comp_sum = pl.mul(base_peak, 0.0)
                    raw_factor = pl.exp(pl.sub(raw_peak, common_peak))
                    weighted_sum = pl.mul(raw_sum, raw_factor)
                    denom = pl.add(pl.add(weighted_sum, comp_sum), pl.exp(pl.sub(sink, common_peak)))
                    raw_weighted = pl.row_expand_mul(raw_rounded, raw_factor)
                    pl.store(pl.cast(raw_weighted, target_type=pl.BF16, mode="rint"), [vec_row, 0], raw_probs)
                    pl.store(denom, [vec_row, 0], denominators)
                    pl.system.sync_set(QK_PROB_READY_EVENT, pipe=pl.PipeType.MTE3, ffts_mode=2, core_type=pl.KernelType.AIV)
                if vec_tick >= QK_PRE_LAUNCH:
                    vec_item = vec_tick - QK_PRE_LAUNCH
                    vec_local = worker + vec_item * HCA_RAW_QK_CORES
                    vec_row = (worker * QK_TRANSFER_SLOTS + vec_item % QK_TRANSFER_SLOTS) * H + head
                    pl.system.sync_wait(QK_PV_READY_EVENT, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
                    _hca_pack_combined_heads(
                        combined_values, denominators, vec_row, head, vec_local, dense_query_base, query_base,
                        inverse_rope, inverse_swap_idx, o_packed_heads,
                    )
    return completed


@pl.jit.inline(auto_scope=False)
def _hca_streaming_wave(
    q: pl.Tensor[[T_DYN, H, HEAD_DIM], pl.BF16],
    ori_kv: pl.Tensor[[ORI_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    swa_indices: pl.Tensor[[T_DYN, WIN], pl.INT32],
    cmp_work_kv: pl.Tensor[[HCA_CMP_PAD_ROWS, HEAD_DIM], pl.BF16],
    cmp_work_valid: pl.Tensor[[HCA_CMP_WORK_COUNT, HCA_WORK_VALID_STRIDE], pl.INT32],
    position_ids: pl.Tensor[[T_DYN], pl.INT32],
    attn_sink: pl.Tensor[[H], pl.FP32],
    active_rows: pl.Scalar[pl.INDEX],
    o_packed_heads: pl.Tensor[[O_GROUPS, T_PAD, HEADS_PER_GROUP, HEAD_DIM], pl.BF16],
    raw_kv: pl.Tensor[[HCA_QUERY_TILE * WIN, HEAD_DIM], pl.BF16],
    raw_valid: pl.Tensor[[HCA_QUERY_TILE, WIN], pl.FP32],
    raw_offsets: pl.Tensor[[HCA_QUERY_TILE, HCA_WORK_VALID_STRIDE], pl.INT32],
    stream_state_m: pl.Tensor[[HCA_QUERY_TILE * H, 1], pl.FP32],
    stream_state_l: pl.Tensor[[HCA_QUERY_TILE * H, 1], pl.FP32],
    stream_heads: pl.Tensor[[HCA_QUERY_TILE * H, HEAD_DIM], pl.FP32],
    inverse_rope: pl.Tensor[[SPARSE_ROPE_ROWS, 2 * ROPE_DIM], pl.FP32],
    inverse_swap_idx: pl.Tensor[[HEAD_TILE, ROPE_DIM], pl.INT32],
    raw_consumed: pl.Array[1, pl.TASK_ID],
    wave_completion: pl.Array[1, pl.TASK_ID],
    request_offset: pl.Scalar[pl.INDEX],
    tile_base: pl.Scalar[pl.INDEX],
    dense_query_base: pl.Scalar[pl.INDEX],
    panel_count: pl.Scalar[pl.INT32],
):
    """Run one bounded query wave against the raw window and all HCA pages."""
    t_dim = pl.tensor.dim(q, 0)
    ori_block_num = pl.tensor.dim(ori_kv, 0)
    ori_cache_rows = ori_block_num * BLOCK_SIZE
    ori_kv_flat = pl.reshape(ori_kv, [ori_cache_rows, HEAD_DIM])
    query_base = request_offset + tile_base + dense_query_base
    request_end = request_offset + active_rows

    swa_indices_flat = pl.reshape(swa_indices, [1, t_dim * WIN])
    with pl.spmd(
        HCA_QUERY_TILE // HCA_GATHER_TOKEN_TILE,
        name_hint="prefill_hca_stream_raw_gather", deps=[raw_consumed[0]],
    ) as raw_gather_tid:
        gather_block = pl.tile.get_block_idx()
        gather_local_t0 = gather_block * HCA_GATHER_TOKEN_TILE
        reduce_tmp = pl.create_tile([HCA_OVERLAP_ROW_TILE, WIN // HCA_OVERLAP_ROW_TILE], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
        for gather_dt, (prev_dst,) in pl.range(HCA_GATHER_TOKEN_TILE, init_values=(pl.const(0, pl.INDEX),)):
            gather_local_t = gather_local_t0 + gather_dt
            gather_t = query_base + gather_local_t
            gather_dst = gather_local_t * WIN
            if gather_t < request_end:
                raw_indices = pl.load(swa_indices, [gather_t, 0], [1, WIN], target_memory=pl.MemorySpace.Vec)
                raw_indices_f32 = pl.cast(raw_indices, target_type=pl.FP32)
                raw_indices_shifted = pl.add(raw_indices_f32, 1.0)
                raw_indices_nonnegative = pl.maximum(raw_indices_shifted, 0.0)
                raw_valid_tile = pl.minimum(raw_indices_nonnegative, 1.0)
                if gather_dt > 0:
                    # Read the prior window from column one. Its final lane is ignored.
                    prior_start = (gather_t - 1) * WIN + 1
                    prior_shift = pl.load(swa_indices_flat, [0, prior_start], [1, WIN], target_memory=pl.MemorySpace.Vec)
                    index_delta = pl.sub(prior_shift, raw_indices)
                    index_abs = pl.abs(pl.cast(index_delta, target_type=pl.FP32))
                    overlap_errors = pl.fillpad(pl.set_validshape(index_abs, 1, WIN - 1), pad_value=pl.PadValue.zero)
                    error_groups = pl.tile.reshape(overlap_errors, [HCA_OVERLAP_ROW_TILE, WIN // HCA_OVERLAP_ROW_TILE])
                    max_errors = pl.row_max(error_groups, reduce_tmp)
                    all_equal = pl.const(True, pl.BOOL)
                    for group_idx, (group_equal,) in pl.range(HCA_OVERLAP_ROW_TILE, init_values=(all_equal,)):
                        all_equal = pl.yield_(group_equal and pl.tile.read(max_errors, [group_idx, 0]) == 0.0)
                    share = pl.yield_(all_equal)
                else:
                    share = pl.yield_(pl.const(False, pl.BOOL))
                if share:
                    # Reuse the prior 127 staged rows and append one new row.
                    tail_src = pl.tile.read(raw_indices, [0, WIN - 1])
                    if tail_src >= 0:
                        tail_row = pl.cast(tail_src, pl.INDEX)
                        tail_value = pl.load(ori_kv_flat, [tail_row, 0], [1, HEAD_DIM], target_memory=pl.MemorySpace.Vec)
                        pl.store(tail_value, [prev_dst + WIN, 0], raw_kv)
                    else:
                        tail_zero = pl.tile.full([1, HEAD_DIM], dtype=pl.BF16, value=0.0)
                        pl.store(tail_zero, [prev_dst + WIN, 0], raw_kv)
                    raw_start = pl.yield_(prev_dst + 1)
                else:
                    raw_stage = pl.tile.full([WIN, HEAD_DIM], dtype=pl.BF16, value=0.0)
                    for raw_k0 in pl.range(0, WIN, SPARSE_OPT_GATHER_ROW_TILE):
                        raw_first = pl.tile.read(raw_indices, [0, raw_k0])
                        raw_contiguous = raw_first >= 0
                        for raw_ci, (raw_contiguous_iter,) in pl.range(1, SPARSE_OPT_GATHER_ROW_TILE, init_values=(raw_contiguous,)):
                            raw_next = pl.tile.read(raw_indices, [0, raw_k0 + raw_ci])
                            raw_matches = raw_contiguous_iter and raw_next == raw_first + raw_ci
                            raw_contiguous = pl.yield_(raw_matches)
                        if raw_contiguous:
                            raw_src = pl.cast(raw_first, pl.INDEX)
                            raw_stage = pl.tile.gather_row(raw_stage, ori_kv_flat, [raw_k0, 0], [raw_src, 0], [SPARSE_OPT_GATHER_ROW_TILE, HEAD_DIM])
                        else:
                            for raw_ci in pl.range(SPARSE_OPT_GATHER_ROW_TILE):
                                raw_k = raw_k0 + raw_ci
                                raw_row_i32 = pl.tile.read(raw_indices, [0, raw_k])
                                if raw_row_i32 >= 0:
                                    raw_row = pl.cast(raw_row_i32, pl.INDEX)
                                    raw_stage = pl.tile.gather_row(raw_stage, ori_kv_flat, [raw_k, 0], [raw_row, 0], [1, HEAD_DIM])
                    pl.store(raw_stage, [gather_dst, 0], raw_kv)
                    raw_start = pl.yield_(gather_dst)
                pl.write(raw_offsets, [gather_local_t, 0], pl.cast(raw_start, pl.INT32))
                pl.store(raw_valid_tile, [gather_local_t, 0], raw_valid)
                next_dst = pl.yield_(raw_start)
            else:
                next_dst = pl.yield_(prev_dst)
            last_dst = pl.yield_(next_dst)

    # Raw-window online-softmax state.
    q_rows = t_dim * H
    q_flat = pl.reshape(q, [q_rows, HEAD_DIM])
    attn_sink_col = pl.reshape(attn_sink, [H, 1])
    if panel_count <= 1:
        short_done = _hca_short_panel_wave(
            q_flat, raw_kv, raw_valid, raw_offsets, cmp_work_kv, cmp_work_valid, position_ids, attn_sink_col,
            inverse_rope, inverse_swap_idx, o_packed_heads, query_base, request_end, dense_query_base, raw_gather_tid, wave_completion,
        )
        raw_consumed[0] = short_done
        wave_completion[0] = short_done
    else:
        raw_transfer_rows = HCA_RAW_QK_CORES * QK_TRANSFER_SLOTS * H
        raw_score_transfer = pl.create_tensor([raw_transfer_rows, HCA_ATTN_TILE], dtype=pl.FP32)
        raw_probability_transfer = pl.create_tensor([raw_transfer_rows, HCA_ATTN_TILE], dtype=pl.BF16)
        raw_ffts_workspace = pl.create_tensor([256], dtype=pl.INT64)

        with pl.spmd(HCA_RAW_QK_CORES, name_hint="prefill_hca_stream_raw_qk_pv", deps=[raw_gather_tid, wave_completion[0]], allow_early_resolve=True) as raw_heads_tid:
            raw_qk_task = pl.tile.get_block_idx()
            pl.system.set_ffts(raw_ffts_workspace)
            raw_qk_count = pl.max((pl.min(HCA_QUERY_TILE, pl.max(request_end - query_base, 0)) - raw_qk_task + HCA_RAW_QK_CORES - 1) // HCA_RAW_QK_CORES, 0)
            for raw_qk_tick in pl.range(raw_qk_count + QK_PRE_LAUNCH):
                if raw_qk_tick < raw_qk_count:
                    raw_qk_t = raw_qk_task + raw_qk_tick * HCA_RAW_QK_CORES
                    raw_qk_slot = raw_qk_task * QK_TRANSFER_SLOTS + raw_qk_tick % QK_TRANSFER_SLOTS
                    raw_qk_row = raw_qk_slot * H
                    raw_qk_base = pl.cast(pl.read(raw_offsets, [raw_qk_t, 0]), pl.INDEX)
                    raw_qk_q = pl.load(q_flat, [(query_base + raw_qk_t) * H, 0], [H, HEAD_DIM], target_memory=pl.MemorySpace.Mat)
                    raw_qk_kv = pl.load(raw_kv, [raw_qk_base, 0], [HCA_ATTN_TILE, HEAD_DIM], target_memory=pl.MemorySpace.Mat)
                    raw_qk_scores = pl.matmul(raw_qk_q, pl.tile.transpose_view(raw_qk_kv), out_dtype=pl.FP32)
                    pl.store(raw_qk_scores, [raw_qk_row, 0], raw_score_transfer)
                    pl.system.sync_set(QK_SCORE_READY_EVENT, pipe=pl.PipeType.FIX, ffts_mode=2, core_type=pl.KernelType.AIC)
                if raw_qk_tick >= QK_PRE_LAUNCH:
                    raw_pv_item = raw_qk_tick - QK_PRE_LAUNCH
                    raw_pv_t = raw_qk_task + raw_pv_item * HCA_RAW_QK_CORES
                    raw_pv_slot = raw_qk_task * QK_TRANSFER_SLOTS + raw_pv_item % QK_TRANSFER_SLOTS
                    raw_pv_base = pl.cast(pl.read(raw_offsets, [raw_pv_t, 0]), pl.INDEX)
                    pl.system.sync_wait(QK_PROB_READY_EVENT, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
                    raw_pv_probability = pl.load(
                        raw_probability_transfer, [raw_pv_slot * H, 0], [H, HCA_ATTN_TILE], target_memory=pl.MemorySpace.Mat,
                    )
                    raw_pv_kv = pl.load(raw_kv, [raw_pv_base, 0], [HCA_ATTN_TILE, HEAD_DIM], target_memory=pl.MemorySpace.Mat)
                    raw_pv_output = pl.matmul(raw_pv_probability, raw_pv_kv, out_dtype=pl.FP32)
                    pl.store(raw_pv_output, [raw_pv_t * H, 0], stream_heads)

            for raw_qk_aiv in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                pl.system.set_ffts(raw_ffts_workspace)
                raw_qk_head = raw_qk_aiv * (H // 2)
                raw_qk_reduce_tmp = pl.create_tile([H // 2, HCA_ATTN_TILE], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
                for raw_qk_item in pl.range(raw_qk_count):
                    raw_qk_t = raw_qk_task + raw_qk_item * HCA_RAW_QK_CORES
                    raw_qk_slot = raw_qk_task * QK_TRANSFER_SLOTS + raw_qk_item % QK_TRANSFER_SLOTS
                    raw_qk_row = raw_qk_slot * H + raw_qk_head
                    pl.system.sync_wait(QK_SCORE_READY_EVENT, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
                    raw_qk_scores_half = pl.load(raw_score_transfer, [raw_qk_row, 0], [H // 2, HCA_ATTN_TILE], target_memory=pl.MemorySpace.Vec)
                    raw_qk_valid_row = pl.load(raw_valid, [raw_qk_t, 0], [1, HCA_ATTN_TILE], target_memory=pl.MemorySpace.Vec)
                    raw_qk_bias = pl.mul(pl.sub(raw_qk_valid_row, 1.0), -FP32_NEG_INF)
                    raw_qk_scores_half = pl.col_expand_add(pl.mul(raw_qk_scores_half, SOFTMAX_SCALE), raw_qk_bias)
                    raw_qk_mi = pl.row_max(raw_qk_scores_half, raw_qk_reduce_tmp)
                    raw_qk_exp = pl.exp(pl.row_expand_sub(raw_qk_scores_half, raw_qk_mi))
                    raw_qk_exp = pl.col_expand_mul(raw_qk_exp, raw_qk_valid_row)
                    raw_qk_li = pl.row_sum(raw_qk_exp, raw_qk_reduce_tmp)
                    raw_qk_probability = pl.cast(raw_qk_exp, target_type=pl.BF16, mode="rint")
                    pl.store(raw_qk_probability, [raw_qk_row, 0], raw_probability_transfer)
                    pl.store(raw_qk_mi, [raw_qk_t * H + raw_qk_head, 0], stream_state_m)
                    pl.store(raw_qk_li, [raw_qk_t * H + raw_qk_head, 0], stream_state_l)
                    pl.system.sync_set(QK_PROB_READY_EVENT, pipe=pl.PipeType.MTE3, ffts_mode=2, core_type=pl.KernelType.AIV)

        raw_consumed[0] = raw_heads_tid
        general_done = _hca_multi_panel_wave(
            q_flat, cmp_work_kv, cmp_work_valid, position_ids, attn_sink_col,
            stream_state_m, stream_state_l, stream_heads, inverse_rope, inverse_swap_idx, o_packed_heads,
            query_base, request_end, dense_query_base, raw_heads_tid,
        )
        wave_completion[0] = general_done


@pl.jit.inline(auto_scope=False)
def _hca_multi_panel_wave(
    q_flat: pl.Tensor, cmp_work_kv: pl.Tensor, cmp_work_valid: pl.Tensor, position_ids: pl.Tensor, attn_sink_col: pl.Tensor,
    stream_state_m: pl.Tensor, stream_state_l: pl.Tensor, stream_heads: pl.Tensor,
    inverse_rope: pl.Tensor, inverse_swap_idx: pl.Tensor, o_packed_heads: pl.Tensor,
    query_base: pl.Scalar[pl.INDEX], request_end: pl.Scalar[pl.INDEX], dense_query_base: pl.Scalar[pl.INDEX],
    raw_done: pl.Scalar[pl.TASK_ID],
) -> pl.Scalar[pl.TASK_ID]:
    """Pipeline compressed panels for each query."""
    query_rows = pl.min(HCA_QUERY_TILE, pl.max(request_end - query_base, 0))
    query_tasks = query_rows * (H // QK_M_TILE)
    qk_clusters = pl.min(pl.system.available_cluster_count(), pl.system.available_aiv_count() // 2)
    qk_workers = pl.max(1, pl.min(query_tasks, qk_clusters))
    transfer_slots = qk_workers * QK_TRANSFER_SLOTS
    transfer_heads = transfer_slots * QK_M_TILE
    score_transfer = pl.create_tensor([transfer_heads, HCA_ATTN_TILE], dtype=pl.FP32)
    probability_transfer = pl.create_tensor([transfer_heads, HCA_ATTN_TILE], dtype=pl.BF16)
    pv_transfer = pl.create_tensor([transfer_heads, HEAD_DIM], dtype=pl.FP32)
    mi_transfer = pl.create_tensor([transfer_heads, 1], dtype=pl.FP32)
    li_transfer = pl.create_tensor([transfer_heads, 1], dtype=pl.FP32)
    ffts_workspace = pl.create_tensor([256], dtype=pl.INT64)
    with pl.spmd(
        qk_workers, name_hint="prefill_hca_stream_cmp_qk_pv", deps=[raw_done],
        allow_early_resolve=True,
    ) as cmp_qk_tid:
        qk_core = pl.tile.get_block_idx()
        pl.system.set_ffts(ffts_workspace)
        for qk_task in pl.range(qk_core, query_tasks, qk_workers):
            qk_local_t = qk_task // (H // QK_M_TILE)
            qk_head_base = (qk_task % (H // QK_M_TILE)) * QK_M_TILE
            qk_t = query_base + qk_local_t
            qk_position = pl.max(pl.read(position_ids, [qk_t]), -1)
            qk_rows = pl.min(HCA_CMP_MAX_BLOCKS * HCA_CMP_STORAGE_BLOCK_SIZE, (qk_position + 1) // HCA_COMPRESS_RATIO)
            qk_blocks = (qk_rows + HCA_ATTN_TILE - 1) // HCA_ATTN_TILE
            qk_q = pl.load(
                q_flat, [qk_t * H + qk_head_base, 0], [QK_M_TILE, HEAD_DIM], target_memory=pl.MemorySpace.Mat,
            )
            kv_ring = pl.create_tile([QK_TRANSFER_SLOTS * HCA_ATTN_TILE, HEAD_DIM], dtype=pl.BF16, target_memory=pl.MemorySpace.Mat)
            for qk_tick in pl.range(qk_blocks + QK_PRE_LAUNCH):
                if qk_tick < qk_blocks:
                    qk_sb = qk_tick
                    if pl.read(cmp_work_valid, [qk_sb, 0]) > 0:
                        qk_slot = qk_core * QK_TRANSFER_SLOTS + qk_sb % QK_TRANSFER_SLOTS
                        qk_kv_row = qk_sb * HCA_ATTN_TILE
                        qk_transfer_row = qk_slot * QK_M_TILE
                        ring_row = (qk_sb % QK_TRANSFER_SLOTS) * HCA_ATTN_TILE
                        kv_ring = pl.gather_row(kv_ring, cmp_work_kv, [ring_row, 0], [qk_kv_row, 0], [HCA_ATTN_TILE, HEAD_DIM])
                        kv_ring_t = pl.tile.transpose_view(kv_ring)
                        qk_kv = pl.tile.slice(kv_ring_t, [HEAD_DIM, HCA_ATTN_TILE], [0, ring_row])
                        qk_scores = pl.matmul(qk_q, qk_kv, out_dtype=pl.FP32)
                        pl.store(qk_scores, [qk_transfer_row, 0], score_transfer)
                        pl.system.sync_set(
                            QK_SCORE_READY_EVENT, pipe=pl.PipeType.FIX,
                            ffts_mode=2, core_type=pl.KernelType.AIC,
                        )
                if qk_tick >= QK_PRE_LAUNCH:
                    pv_sb = qk_tick - QK_PRE_LAUNCH
                    if pl.read(cmp_work_valid, [pv_sb, 0]) > 0:
                        pv_slot = qk_core * QK_TRANSFER_SLOTS + pv_sb % QK_TRANSFER_SLOTS
                        pv_transfer_row = pv_slot * QK_M_TILE
                        pl.system.sync_wait(QK_PROB_READY_EVENT, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
                        pv_probability = pl.load(
                            probability_transfer, [pv_transfer_row, 0], [QK_M_TILE, HCA_ATTN_TILE],
                            target_memory=pl.MemorySpace.Mat,
                        )
                        pv_ring_row = (pv_sb % QK_TRANSFER_SLOTS) * HCA_ATTN_TILE
                        pv_kv = pl.tile.slice(kv_ring, [HCA_ATTN_TILE, HEAD_DIM], [pv_ring_row, 0])
                        pv_output = pl.matmul(pv_probability, pv_kv, out_dtype=pl.FP32)
                        pl.store(pv_output, [pv_transfer_row, 0], pv_transfer)
                        pl.system.sync_set(
                            QK_PV_READY_EVENT, pipe=pl.PipeType.FIX,
                            ffts_mode=2, core_type=pl.KernelType.AIC,
                        )

            for qk_aiv in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                pl.system.set_ffts(ffts_workspace)
                qk_lane_head = qk_aiv * (QK_M_TILE // 2)
                qk_reduce_tmp = pl.create_tile([QK_M_TILE // 2, HCA_ATTN_TILE], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
                running_m = pl.load(attn_sink_col, [qk_head_base + qk_lane_head, 0], [QK_M_TILE // 2, 1], target_memory=pl.MemorySpace.Vec)
                running_l = pl.tile.muls(running_m, 0.0)
                running_left = pl.tile.full([QK_M_TILE // 2, HEAD_DIM // 2], dtype=pl.FP32, value=0.0)
                running_right = pl.tile.full([QK_M_TILE // 2, HEAD_DIM // 2], dtype=pl.FP32, value=0.0)
                for qk_tick, (m_iter, l_iter, left_iter, right_iter) in pl.range(
                    qk_blocks + QK_PRE_LAUNCH,
                    init_values=(running_m, running_l, running_left, running_right),
                ):
                    if qk_tick < qk_blocks:
                        qk_sb = qk_tick
                        if pl.read(cmp_work_valid, [qk_sb, 0]) > 0:
                            qk_slot = qk_core * QK_TRANSFER_SLOTS + qk_sb % QK_TRANSFER_SLOTS
                            qk_transfer_row = qk_slot * QK_M_TILE
                            pl.system.sync_wait(QK_SCORE_READY_EVENT, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
                            qk_scores_half = pl.load(
                                score_transfer, [qk_transfer_row + qk_lane_head, 0], [QK_M_TILE // 2, HCA_ATTN_TILE],
                                target_memory=pl.MemorySpace.Vec,
                            )
                            qk_valid_rows = pl.min(HCA_ATTN_TILE, qk_rows - qk_sb * HCA_ATTN_TILE)
                            qk_probability, qk_mi, qk_li = _hca_panel_probabilities(qk_scores_half, qk_valid_rows, qk_reduce_tmp)
                            pl.store(qk_probability, [qk_transfer_row + qk_lane_head, 0], probability_transfer)
                            pl.store(qk_mi, [qk_transfer_row + qk_lane_head, 0], mi_transfer)
                            pl.store(qk_li, [qk_transfer_row + qk_lane_head, 0], li_transfer)
                            pl.system.sync_set(
                                QK_PROB_READY_EVENT, pipe=pl.PipeType.MTE3,
                                ffts_mode=2, core_type=pl.KernelType.AIV,
                            )
                    if qk_tick >= QK_PRE_LAUNCH:
                        pv_sb = qk_tick - QK_PRE_LAUNCH
                        if pl.read(cmp_work_valid, [pv_sb, 0]) > 0:
                            pv_slot = qk_core * QK_TRANSFER_SLOTS + pv_sb % QK_TRANSFER_SLOTS
                            pv_transfer_row = pv_slot * QK_M_TILE
                            pl.system.sync_wait(QK_PV_READY_EVENT, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
                            pv_m = pl.load(mi_transfer, [pv_transfer_row + qk_lane_head, 0], [QK_M_TILE // 2, 1], target_memory=pl.MemorySpace.Vec)
                            pv_l = pl.load(li_transfer, [pv_transfer_row + qk_lane_head, 0], [QK_M_TILE // 2, 1], target_memory=pl.MemorySpace.Vec)
                            next_m = pl.maximum(m_iter, pv_m)
                            alpha = pl.exp(pl.sub(m_iter, next_m))
                            beta = pl.exp(pl.sub(pv_m, next_m))
                            next_l = pl.add(pl.mul(alpha, l_iter), pl.mul(beta, pv_l))
                            pv_left = pl.load(
                                pv_transfer, [pv_transfer_row + qk_lane_head, 0], [QK_M_TILE // 2, HEAD_DIM // 2],
                                target_memory=pl.MemorySpace.Vec,
                            )
                            next_left = pl.add(pl.row_expand_mul(left_iter, alpha), pl.row_expand_mul(pv_left, beta))
                            pv_right = pl.load(
                                pv_transfer, [pv_transfer_row + qk_lane_head, HEAD_DIM // 2], [QK_M_TILE // 2, HEAD_DIM // 2],
                                target_memory=pl.MemorySpace.Vec,
                            )
                            next_right = pl.add(pl.row_expand_mul(right_iter, alpha), pl.row_expand_mul(pv_right, beta))
                            m_valid, l_valid, left_valid, right_valid = pl.yield_(next_m, next_l, next_left, next_right)
                        else:
                            m_valid, l_valid, left_valid, right_valid = pl.yield_(m_iter, l_iter, left_iter, right_iter)
                        m_after, l_after, left_after, right_after = pl.yield_(m_valid, l_valid, left_valid, right_valid)
                    else:
                        m_after, l_after, left_after, right_after = pl.yield_(m_iter, l_iter, left_iter, right_iter)
                    running_m, running_l, running_left, running_right = pl.yield_(m_after, l_after, left_after, right_after)
                _hca_merge_packed_heads(
                    running_m, running_l, running_left, running_right, qk_head_base + qk_lane_head, qk_local_t, dense_query_base, query_base,
                    attn_sink_col, stream_state_m, stream_state_l, stream_heads, inverse_rope, inverse_swap_idx, o_packed_heads,
                )

    return cmp_qk_tid


@pl.jit.inline(auto_scope=False)
def _hca_streaming_attn_tile(
    q: pl.Tensor[[T_DYN, H, HEAD_DIM], pl.BF16],
    ori_kv: pl.Tensor[[ORI_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    swa_indices: pl.Tensor[[T_DYN, WIN], pl.INT32],
    cmp_kv: pl.Tensor[[CMP_BLOCK_NUM_DYN, HCA_CMP_STORAGE_BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    cmp_block_table: pl.Tensor[[HCA_CMP_MAX_BLOCKS], pl.INT32],
    position_ids: pl.Tensor[[T_DYN], pl.INT32],
    attn_sink: pl.Tensor[[H], pl.FP32],
    request_offset: pl.Scalar[pl.INDEX],
    active_rows: pl.Scalar[pl.INDEX],
    inverse_rope: pl.Tensor[[SPARSE_ROPE_ROWS, 2 * ROPE_DIM], pl.FP32],
    inverse_swap_idx: pl.Tensor[[HEAD_TILE, ROPE_DIM], pl.INT32],
    inverse_ready: pl.Scalar[pl.TASK_ID],
    wo_a: pl.Tensor[[O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16, pl.NZ],
    wo_b: pl.Tensor[[O_GROUPS, D, O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    attn_out: pl.Tensor[[T_DYN, D], pl.BF16],
    o_packed_heads: pl.Tensor[[O_GROUPS * T_PAD * HEADS_PER_GROUP, HEAD_DIM], pl.BF16],
    packed_init_tid: pl.Scalar[pl.TASK_ID],
    o_proj_weight_dep: pl.Scalar[pl.TASK_ID],
    tile_completion: pl.Array[1, pl.TASK_ID],
    tile_base: pl.Scalar[pl.INDEX],
    tile_rows: pl.Scalar[pl.INDEX],
    panel_count: pl.Scalar[pl.INT32],
):
    """Stream one dense HCA tile through o-proj."""
    cmp_block_num = pl.tensor.dim(cmp_kv, 0)
    cmp_cache_rows = cmp_block_num * HCA_CMP_STORAGE_BLOCK_SIZE
    cmp_kv_flat = pl.reshape(cmp_kv, [cmp_cache_rows, HEAD_DIM])

    with pl.scope():
        # Tile-local HCA workspaces.
        cmp_work_kv = pl.create_tensor([HCA_CMP_PAD_ROWS, HEAD_DIM], dtype=pl.BF16, manual_dep=True)
        cmp_work_valid = pl.create_tensor([HCA_CMP_WORK_COUNT, HCA_WORK_VALID_STRIDE], dtype=pl.INT32, manual_dep=True)
        gather_panels = pl.max(1, pl.min(pl.cast(panel_count, pl.INDEX), HCA_CMP_WORK_COUNT))
        page_tiles = gather_panels * (HCA_CMP_PAGES_PER_WORK // HCA_CMP_GATHER_PAGE_TILE)
        gather_workers = pl.min(page_tiles, HCA_CMP_GATHER_WORKERS)
        with pl.spmd(
            gather_workers, name_hint="prefill_hca_stream_cmp_gather", deps=[packed_init_tid],
        ) as cmp_gather_tid:
            worker = pl.tile.get_block_idx()
            for page_tile in pl.range(worker, page_tiles, HCA_CMP_GATHER_WORKERS):
                first_page = page_tile * HCA_CMP_GATHER_PAGE_TILE
                panel = first_page // HCA_CMP_PAGES_PER_WORK
                first_block = pl.cast(-1, pl.INT32)
                if panel < panel_count:
                    first_block = pl.read(cmp_block_table, [first_page])
                if first_page % HCA_CMP_PAGES_PER_WORK == 0:
                    panel_valid = pl.cast(first_block >= 0 and first_block < cmp_block_num, pl.INT32)
                    pl.write(cmp_work_valid, [panel, 0], panel_valid)
                if panel < panel_count:
                    tile = pl.tile.full([HCA_CMP_GATHER_ROW_TILE, HEAD_DIM], dtype=pl.BF16, value=0.0)
                    for page in pl.range(HCA_CMP_GATHER_PAGE_TILE):
                        block = pl.read(cmp_block_table, [first_page + page])
                        if block >= 0 and block < cmp_block_num:
                            dst = page * HCA_CMP_STORAGE_BLOCK_SIZE
                            src = pl.cast(block, pl.INDEX) * HCA_CMP_STORAGE_BLOCK_SIZE
                            tile = pl.tile.gather_row(
                                tile, cmp_kv_flat, [dst, 0], [src, 0], [HCA_CMP_STORAGE_BLOCK_SIZE, HEAD_DIM],
                            )
                    pl.store(tile, [first_page * HCA_CMP_STORAGE_BLOCK_SIZE, 0], cmp_work_kv)

        # Raw KV is reusable after raw QK/PV. The partial statistics stay live through merge.
        raw_kv = pl.create_tensor([HCA_QUERY_TILE * WIN, HEAD_DIM], dtype=pl.BF16)
        raw_valid = pl.create_tensor([HCA_QUERY_TILE, WIN], dtype=pl.FP32)
        raw_offsets = pl.create_tensor([HCA_QUERY_TILE, HCA_WORK_VALID_STRIDE], dtype=pl.INT32)
        stream_state_m = pl.create_tensor([HCA_QUERY_TILE * H, 1], dtype=pl.FP32)
        stream_state_l = pl.create_tensor([HCA_QUERY_TILE * H, 1], dtype=pl.FP32)
        stream_heads = pl.create_tensor([HCA_QUERY_TILE * H, HEAD_DIM], dtype=pl.FP32)
        wave_completion = pl.array.create(1, pl.TASK_ID)
        wave_ready_tid = pl.system.task_dummy(deps=[cmp_gather_tid, inverse_ready])
        raw_consumed = pl.array.create(1, pl.TASK_ID)
        raw_consumed[0] = wave_ready_tid
        wave_completion[0] = wave_ready_tid
        # Expose heads on the burst axis over the head-major backing buffer.
        packed_head_major: pl.Tensor[
            [O_GROUPS, T_PAD, HEADS_PER_GROUP, HEAD_DIM],
            pl.BF16,
            pl.TensorView(layout=pl.ND, stride=[HEADS_PER_GROUP * T_PAD * HEAD_DIM, HEAD_DIM, T_PAD * HEAD_DIM, 1]),
        ] = pl.reshape(o_packed_heads, [O_GROUPS, T_PAD, HEADS_PER_GROUP, HEAD_DIM])
        for dense_query_base in pl.range(0, tile_rows, HCA_QUERY_TILE):
            _hca_streaming_wave(
                q, ori_kv, swa_indices,
                cmp_work_kv, cmp_work_valid,
                position_ids, attn_sink, active_rows,
                packed_head_major,
                raw_kv, raw_valid, raw_offsets,
                stream_state_m, stream_state_l, stream_heads,
                inverse_rope, inverse_swap_idx,
                raw_consumed, wave_completion, request_offset, tile_base, dense_query_base, panel_count,
            )

        heads_complete_tid = pl.system.task_dummy(deps=[wave_completion[0]])

        # Final query-wave dependency for o-proj.
        act_tid = _sparse_attn_o_proj(
            o_packed_heads,
            wo_a, wo_b, wo_b_scale,
            attn_out,
            request_offset + tile_base, tile_rows,
            heads_complete_tid, pl.system.task_invalid(), o_proj_weight_dep,
            PROJECTION_ROWS=T_PAD, PROJ_A_FENCE=False,
        )
        tile_completion[0] = act_tid


@pl.jit.inline
def _compressed_physical_rows(
    indices: pl.Tile[[1, PREFILL_ATTN_TILE], pl.INT32],
    block_table: pl.Tensor[[REQUESTS_DYN, CSA_COMPRESSED_PAGE_LIMIT], pl.INT32],
    request_id: pl.Scalar[pl.INT32],
    block_num: pl.Scalar[pl.INDEX],
) -> pl.Tile[[1, PREFILL_ATTN_TILE], pl.INT32]:
    """Map compressed indices to physical rows and retain missing entries."""
    index_f32 = pl.cast(indices, target_type=pl.FP32)
    nonnegative = pl.tile.cmps(index_f32, 0.0, cmp_type=5)
    below_capacity = pl.tile.cmps(index_f32, CMP_ROW_CAPACITY_F32, cmp_type=2)
    present = pl.tile.and_(nonnegative, below_capacity)
    safe = pl.tile.select(present, indices, 0)
    page_ids = pl.tile.shrs(safe, CMP_PAGE_SHIFT)
    page_values = pl.cast(page_ids, target_type=pl.FP32)
    groups = pl.reshape(page_values, [MASK_ALIGN_ELEMS, PREFILL_ATTN_TILE // MASK_ALIGN_ELEMS])
    reduce_tmp = pl.create_tile([MASK_ALIGN_ELEMS, PREFILL_ATTN_TILE // MASK_ALIGN_ELEMS], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
    largest = pl.row_max(groups, reduce_tmp)
    last_page_i32 = pl.const(0, pl.INT32)
    for lane, (prior,) in pl.range(MASK_ALIGN_ELEMS, init_values=(last_page_i32,)):
        page = pl.cast(pl.tile.read(largest, [lane, 0]), pl.INT32)
        last_page_i32 = pl.yield_(pl.max(page, prior))
    last_page = pl.cast(last_page_i32, pl.INDEX)
    blocks = pl.load(
        block_table, [request_id, 0], [1, CSA_COMPRESSED_PAGE_LIMIT],
        valid_shape=[1, last_page + 1], target_memory=pl.MemorySpace.Vec,
    )
    blocks = pl.set_validshape(blocks, 1, CSA_COMPRESSED_PAGE_LIMIT)
    tmp = pl.create_tile([1, PREFILL_ATTN_TILE], dtype=pl.INT32, target_memory=pl.MemorySpace.Vec)
    physical_pages = pl.tile.gather(blocks, page_ids, tmp)
    physical_pages = pl.maximum(physical_pages, -1)
    pages_f32 = pl.cast(physical_pages, target_type=pl.FP32)
    block_num_i32 = pl.cast(block_num, pl.INT32)
    in_range = pl.tile.cmps(pages_f32, pl.cast(block_num_i32, pl.FP32), cmp_type=2)
    valid_pages = pl.tile.select(in_range, physical_pages, -1)
    page_rows = pl.tile.shls(valid_pages, CMP_PAGE_SHIFT)
    intra_page = pl.sub(safe, pl.tile.shls(page_ids, CMP_PAGE_SHIFT))
    physical_rows = pl.add(page_rows, intra_page)
    return pl.tile.select(present, physical_rows, -1)


@pl.jit.inline(auto_scope=False)
def _sparse_attn_wave(
    q: pl.Tensor[[T_DYN, H, HEAD_DIM], pl.BF16],
    ori_kv: pl.Tensor[[ORI_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    swa_indices: pl.Tensor[[T_DYN, WIN], pl.INT32],
    cmp_kv: pl.Tensor[[CMP_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    cmp_block_table: pl.Tensor[[REQUESTS_DYN, CSA_COMPRESSED_PAGE_LIMIT], pl.INT32],
    local_request_ids: pl.Tensor[[T_DYN], pl.INT32],
    cmp_indices: pl.Tensor[[T_DYN, IDX_TOPK], pl.INT32],
    valid_block_mask: pl.Tensor[[T_DYN, VALID_BLOCK_MASK_COLS], pl.INT32],
    attn_sink: pl.Tensor[[H], pl.FP32],
    active_rows: pl.Scalar[pl.INDEX],
    o_packed_heads: pl.Tensor[[O_GROUPS, T_PAD, HEADS_PER_GROUP, HEAD_DIM], pl.BF16],
    sparse_kv: pl.Tensor[[PREFILL_QUERY_TILE * PREFILL_SPARSE_PAD, HEAD_DIM], pl.BF16],
    sparse_bias: pl.Tensor[[PREFILL_QUERY_TILE, PREFILL_SPARSE_PAD], pl.FP32],
    raw_offsets: pl.Tensor[[PREFILL_QUERY_TILE, SPARSE_RAW_OFFSET_STRIDE], pl.INT32],
    inverse_rope: pl.Tensor[[SPARSE_ROPE_ROWS, 2 * ROPE_DIM], pl.FP32],
    inverse_swap_idx: pl.Tensor[[HEAD_TILE, ROPE_DIM], pl.INT32],
    prior_wave_tid: pl.Scalar[pl.TASK_ID],
    query_base: pl.Scalar[pl.INDEX],
    dense_query_base: pl.Scalar[pl.INDEX],
) -> pl.Scalar[pl.TASK_ID]:
    """Gather one KV wave and write the normalized, rotated heads."""
    t_dim = pl.tensor.dim(q, 0)
    ori_block_num = pl.tensor.dim(ori_kv, 0)
    ori_kv_flat = pl.reshape(ori_kv, [ori_block_num * BLOCK_SIZE, HEAD_DIM])
    cmp_block_num = pl.tensor.dim(cmp_kv, 0)
    cmp_kv_flat = pl.reshape(cmp_kv, [cmp_block_num * BLOCK_SIZE, HEAD_DIM])
    q_flat = pl.reshape(q, [t_dim * H, HEAD_DIM])
    attn_sink_col = pl.reshape(attn_sink, [H, 1])
    gather_blocks = PREFILL_QUERY_TILE // GATHER_TOKEN_TILE
    gather_cmp_token_blocks = PREFILL_QUERY_TILE // SPARSE_OPT_CMP_GATHER_TOKEN_TILE
    gather_cmp_blocks = gather_cmp_token_blocks * (PREFILL_ATTN_BLOCKS - 1)

    # Stage original-window rows in reverse token-tile order.
    sparse_ori_rows = PREFILL_QUERY_TILE * PREFILL_ATTN_TILE
    sparse_ori_kv = sparse_kv[0:sparse_ori_rows, 0:HEAD_DIM]
    swa_indices_flat = pl.reshape(swa_indices, [1, t_dim * WIN])
    with pl.spmd(
        gather_blocks,
        name_hint="gather_ori_kv",
        deps=[prior_wave_tid],
    ) as gather_ori_tid:
        gather_schedule_block = pl.tile.get_block_idx()
        gather_token_block = gather_blocks - 1 - gather_schedule_block
        gather_local_t0 = gather_token_block * GATHER_TOKEN_TILE
        gather_bias_t0 = query_base + gather_local_t0
        if gather_bias_t0 < t_dim and gather_bias_t0 < active_rows:
            gather_bias_rows = pl.min(GATHER_TOKEN_TILE, pl.min(t_dim, active_rows) - gather_bias_t0)
            gather_bias_win_rows = pl.slice(swa_indices, [GATHER_TOKEN_TILE, WIN], [gather_bias_t0, 0], valid_shape=[gather_bias_rows, WIN])
            gather_bias_win_idx = pl.cast(gather_bias_win_rows, target_type=pl.FP32)
            gather_bias_win_flag = pl.minimum(pl.maximum(pl.add(gather_bias_win_idx, 1.0), 0.0), 1.0)
            gather_bias_win = pl.mul(pl.sub(gather_bias_win_flag, 1.0), -FP32_NEG_INF)
            sparse_bias[gather_local_t0 : gather_local_t0 + GATHER_TOKEN_TILE, 0:WIN] = gather_bias_win
            if SPARSE_CMP_BIAS_COLS > 0:
                gather_bias_cmp_rows = pl.slice(cmp_indices, [GATHER_TOKEN_TILE, SPARSE_CMP_BIAS_COLS], [gather_bias_t0, 0], valid_shape=[gather_bias_rows, SPARSE_CMP_BIAS_COLS])
                gather_bias_cmp_idx = pl.cast(gather_bias_cmp_rows, target_type=pl.FP32)
                gather_bias_cmp_lower = pl.add(gather_bias_cmp_idx, 1.0)
                gather_bias_cmp_neg = pl.neg(gather_bias_cmp_idx)
                gather_bias_cmp_upper = pl.add(gather_bias_cmp_neg, CMP_ROW_CAPACITY_F32)
                gather_bias_cmp_valid = pl.minimum(gather_bias_cmp_lower, gather_bias_cmp_upper)
                gather_bias_cmp_flag = pl.minimum(pl.maximum(gather_bias_cmp_valid, 0.0), 1.0)
                gather_bias_cmp = pl.mul(pl.sub(gather_bias_cmp_flag, 1.0), -FP32_NEG_INF)
                sparse_bias[gather_local_t0 : gather_local_t0 + GATHER_TOKEN_TILE, WIN:SPARSE_BIAS_COLS] = gather_bias_cmp
            if PREFILL_SPARSE_PAD > SPARSE_BIAS_COLS:
                gather_bias_pad = pl.full([GATHER_TOKEN_TILE, PREFILL_SPARSE_PAD - SPARSE_BIAS_COLS], dtype=pl.FP32, value=FP32_NEG_INF)
                sparse_bias[gather_local_t0 : gather_local_t0 + GATHER_TOKEN_TILE, SPARSE_BIAS_COLS:PREFILL_SPARSE_PAD] = gather_bias_pad
        overlap_tmp = pl.create_tile(
            [HCA_OVERLAP_ROW_TILE, WIN // HCA_OVERLAP_ROW_TILE], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec,
        )
        zero_tail = pl.tile.full([1, HEAD_DIM], dtype=pl.BF16, value=0.0)
        for gather_dt, (previous_start,) in pl.range(GATHER_TOKEN_TILE, init_values=(pl.const(0, pl.INDEX),)):
            gather_local_t = gather_local_t0 + gather_dt
            gather_t = query_base + gather_local_t
            if gather_t < t_dim and gather_t < active_rows:
                if pl.read(valid_block_mask, [gather_t, 0]) > 0:
                    block_base = gather_local_t * PREFILL_ATTN_TILE
                    request_id = pl.read(local_request_ids, [gather_t])
                    if request_id >= 0:
                        gather_ori_indices = pl.load(swa_indices, [gather_t, 0], [1, WIN])
                        if gather_dt > 0:
                            prior_query = gather_t - 1
                            prior_req = pl.read(local_request_ids, [prior_query])
                            prior_mask = pl.read(valid_block_mask, [prior_query, 0])
                            if prior_req == request_id and prior_mask > 0:
                                prior_head = prior_query * WIN + 1
                                previous_shifted = pl.load(swa_indices_flat, [0, prior_head], [1, WIN])
                                overlap_delta = pl.sub(previous_shifted, gather_ori_indices)
                                overlap_f32 = pl.cast(overlap_delta, target_type=pl.FP32)
                                overlap_abs = pl.abs(overlap_f32)
                                overlap_valid = pl.set_validshape(overlap_abs, 1, WIN - 1)
                                overlap_errors = pl.fillpad(overlap_valid, pad_value=pl.PadValue.zero)
                                overlap_groups = pl.tile.reshape(overlap_errors, [HCA_OVERLAP_ROW_TILE, WIN // HCA_OVERLAP_ROW_TILE])
                                max_overlap_errors = pl.row_max(overlap_groups, overlap_tmp)
                                overlap_matches = pl.const(True, pl.BOOL)
                                for group, (matched,) in pl.range(HCA_OVERLAP_ROW_TILE, init_values=(overlap_matches,)):
                                    group_equal = pl.tile.read(max_overlap_errors, [group, 0]) == 0.0
                                    overlap_matches = pl.yield_(matched and group_equal)
                                share_prior = pl.yield_(overlap_matches)
                            else:
                                share_prior = pl.yield_(pl.const(False, pl.BOOL))
                            share_raw = pl.yield_(share_prior)
                        else:
                            share_raw = pl.yield_(pl.const(False, pl.BOOL))
                        if share_raw:
                            tail_index = pl.tile.read(gather_ori_indices, [0, WIN - 1])
                            tail_dst = previous_start + WIN
                            if tail_index >= 0:
                                tail_src = pl.cast(tail_index, pl.INDEX)
                                tail_value = pl.load(ori_kv_flat, [tail_src, 0], [1, HEAD_DIM])
                                pl.store(tail_value, [tail_dst, 0], sparse_ori_kv)
                            else:
                                pl.store(zero_tail, [tail_dst, 0], sparse_ori_kv)
                            staged_start = pl.yield_(previous_start + 1)
                        else:
                            stage = pl.tile.full([PREFILL_ATTN_TILE, HEAD_DIM], dtype=pl.BF16, value=0.0)
                            for gather_g0 in pl.range(0, PREFILL_ATTN_TILE, SPARSE_OPT_GATHER_ROW_TILE):
                                gather_first = pl.tile.read(gather_ori_indices, [0, gather_g0])
                                gather_contiguous = gather_first >= 0
                                for gather_ci, (contiguous_iter,) in pl.range(1, SPARSE_OPT_GATHER_ROW_TILE, init_values=(gather_contiguous,)):
                                    gather_next = pl.tile.read(gather_ori_indices, [0, gather_g0 + gather_ci])
                                    gather_matches = contiguous_iter and gather_next == gather_first + gather_ci
                                    gather_contiguous = pl.yield_(gather_matches)
                                if gather_contiguous:
                                    src = pl.cast(gather_first, pl.INDEX)
                                    stage = pl.tile.gather_row(
                                        stage, ori_kv_flat, [gather_g0, 0], [src, 0], [SPARSE_OPT_GATHER_ROW_TILE, HEAD_DIM],
                                    )
                                else:
                                    for gather_ci in pl.range(SPARSE_OPT_GATHER_ROW_TILE):
                                        gather_ki = gather_g0 + gather_ci
                                        gather_raw = pl.tile.read(gather_ori_indices, [0, gather_ki])
                                        if gather_raw >= 0:
                                            src = pl.cast(gather_raw, pl.INDEX)
                                            stage = pl.tile.gather_row(stage, ori_kv_flat, [gather_ki, 0], [src, 0], [1, HEAD_DIM])
                            pl.store(stage, [block_base, 0], sparse_ori_kv)
                            staged_start = pl.yield_(block_base)
                        raw_start = pl.yield_(staged_start)
                    else:
                        invalid_stage = pl.tile.full([PREFILL_ATTN_TILE, HEAD_DIM], dtype=pl.BF16, value=0.0)
                        pl.store(invalid_stage, [block_base, 0], sparse_ori_kv)
                        raw_start = pl.yield_(block_base)
                    pl.write(raw_offsets, [gather_local_t, 0], pl.cast(raw_start, pl.INT32))
                    valid_start = pl.yield_(raw_start)
                else:
                    valid_start = pl.yield_(previous_start)
                next_start = pl.yield_(valid_start)
            else:
                next_start = pl.yield_(previous_start)
            previous_start = pl.yield_(next_start)

    sparse_cmp_kv = sparse_kv[sparse_ori_rows:PREFILL_QUERY_TILE * PREFILL_SPARSE_PAD, 0:HEAD_DIM]
    with pl.spmd(
        gather_cmp_blocks,
        name_hint="gather_cmp_kv",
        deps=[prior_wave_tid],
    ) as gather_cmp_tid:
        gather_block = pl.tile.get_block_idx()
        gather_schedule_block = gather_block // (PREFILL_ATTN_BLOCKS - 1)
        gather_token_block = gather_cmp_token_blocks - 1 - gather_schedule_block
        gather_sb = gather_block - gather_schedule_block * (PREFILL_ATTN_BLOCKS - 1) + 1
        gather_local_t0 = gather_token_block * SPARSE_OPT_CMP_GATHER_TOKEN_TILE
        gather_k0 = gather_sb * PREFILL_ATTN_TILE
        zero_row = pl.tile.full([1, HEAD_DIM], dtype=pl.BF16, value=0.0)
        for gather_dt in pl.range(SPARSE_OPT_CMP_GATHER_TOKEN_TILE):
            gather_local_t = gather_local_t0 + gather_dt
            gather_t = query_base + gather_local_t
            if gather_t < t_dim:
                if gather_t < active_rows:
                    request_id = pl.read(local_request_ids, [gather_t])
                    gather_block_valid = pl.read(valid_block_mask, [gather_t, gather_sb])
                    block_base = ((gather_sb - 1) * PREFILL_QUERY_TILE + gather_local_t) * PREFILL_ATTN_TILE
                    if gather_block_valid > 0:
                        if request_id >= 0:
                            cmp_stage = pl.tile.create([PREFILL_ATTN_TILE, HEAD_DIM], dtype=pl.BF16)
                            gather_cmp_offset = gather_k0 - WIN
                            gather_cmp_cols = pl.min(PREFILL_ATTN_TILE, IDX_TOPK - gather_cmp_offset)
                            gather_indices = pl.load(cmp_indices, [gather_t, gather_cmp_offset], [1, PREFILL_ATTN_TILE], valid_shape=[1, gather_cmp_cols], target_memory=pl.MemorySpace.Vec)
                            gather_indices = pl.fillpad(gather_indices, pad_value=pl.PadValue.min)
                            gather_indices = pl.set_validshape(gather_indices, 1, PREFILL_ATTN_TILE)
                            gather_rows = _compressed_physical_rows(gather_indices, cmp_block_table, request_id, cmp_block_num)
                            for gather_g0 in pl.range(0, PREFILL_ATTN_TILE, SPARSE_OPT_CMP_GATHER_ROW_TILE):
                                gather_first = pl.tile.read(gather_rows, [0, gather_g0])
                                gather_last_offset = SPARSE_OPT_CMP_GATHER_ROW_TILE - 1
                                gather_last = pl.tile.read(gather_rows, [0, gather_g0 + gather_last_offset])
                                gather_endpoints_match = gather_first >= 0 and gather_last == gather_first + gather_last_offset
                                if gather_endpoints_match:
                                    for gather_ci, (contiguous_iter,) in pl.range(1, gather_last_offset, init_values=(gather_endpoints_match,)):
                                        gather_next = pl.tile.read(gather_rows, [0, gather_g0 + gather_ci])
                                        gather_matches = contiguous_iter and gather_next == gather_first + gather_ci
                                        gather_interior_match = pl.yield_(gather_matches)
                                    gather_contiguous = pl.yield_(gather_interior_match)
                                else:
                                    gather_contiguous = pl.yield_(gather_endpoints_match)
                                if gather_contiguous:
                                    src = pl.cast(gather_first, pl.INDEX)
                                    cmp_stage = pl.tile.gather_row(cmp_stage, cmp_kv_flat, [gather_g0, 0], [src, 0], [SPARSE_OPT_CMP_GATHER_ROW_TILE, HEAD_DIM])
                                else:
                                    row_groups = pl.tile.reshape(gather_rows, [PREFILL_ATTN_TILE // SPARSE_OPT_CMP_GATHER_ROW_TILE, SPARSE_OPT_CMP_GATHER_ROW_TILE])
                                    group_index = gather_g0 // SPARSE_OPT_CMP_GATHER_ROW_TILE
                                    group_rows = pl.tile.slice(row_groups, [1, SPARSE_OPT_CMP_GATHER_ROW_TILE], [group_index, 0])
                                    group_f32 = pl.cast(group_rows, target_type=pl.FP32)
                                    negative_rows = pl.tile.cmps(group_f32, 0.0, cmp_type=2)
                                    first_negative = pl.tile.read(negative_rows, [0, 0])
                                    last_negative = pl.tile.read(negative_rows, [0, 1])
                                    group_present = first_negative == 0 and last_negative == 0
                                    if group_present:
                                        group_values = pl.tile.mgather(cmp_kv_flat, group_rows, coalesce="row", gather_oob="undefined")
                                        cmp_stage = pl.tile.assemble(cmp_stage, group_values, [gather_g0, 0])
                                    else:
                                        for gather_ci in pl.range(SPARSE_OPT_CMP_GATHER_ROW_TILE):
                                            gather_ki = gather_g0 + gather_ci
                                            mapped_row = pl.tile.read(gather_rows, [0, gather_ki])
                                            if mapped_row >= 0:
                                                src = pl.cast(mapped_row, pl.INDEX)
                                                cmp_stage = pl.tile.gather_row(cmp_stage, cmp_kv_flat, [gather_ki, 0], [src, 0], [1, HEAD_DIM])
                                            else:
                                                cmp_stage = pl.tile.assemble(cmp_stage, zero_row, [gather_ki, 0])
                            pl.store(cmp_stage, [block_base, 0], sparse_cmp_kv)
                        else:
                            zero_block = pl.tile.full([PREFILL_ATTN_TILE, HEAD_DIM], dtype=pl.BF16, value=0.0)
                            pl.store(zero_block, [block_base, 0], sparse_cmp_kv)

    # Pipeline K blocks and keep the online-softmax state local to each query.
    transfer_slots = NUM_QK_CORES * QK_TRANSFER_SLOTS
    transfer_heads = transfer_slots * H
    score_transfer = pl.create_tensor([transfer_heads, PREFILL_ATTN_TILE], dtype=pl.FP32)
    probability_transfer = pl.create_tensor([transfer_heads, PREFILL_ATTN_TILE], dtype=pl.BF16)
    pv_transfer = pl.create_tensor([transfer_heads, HEAD_DIM], dtype=pl.FP32)
    mi_transfer = pl.create_tensor([transfer_heads, 1], dtype=pl.FP32)
    li_transfer = pl.create_tensor([transfer_heads, 1], dtype=pl.FP32)
    ffts_workspace = pl.create_tensor([256], dtype=pl.INT64)
    with pl.spmd(NUM_QK_CORES, name_hint="qk_pv", deps=[gather_ori_tid, gather_cmp_tid], allow_early_resolve=True) as qk_tid:
        qk_core = pl.tile.get_block_idx()
        pl.system.set_ffts(ffts_workspace)
        qk_rows = pl.min(PREFILL_QUERY_TILE, pl.max(pl.min(t_dim, active_rows) - query_base, 0))
        # Retain each KV block until its delayed PV multiply.
        kv_ring = pl.create_tile([QK_TRANSFER_SLOTS * PREFILL_ATTN_TILE, HEAD_DIM], dtype=pl.BF16, target_memory=pl.MemorySpace.Mat)
        for qk_local_t in pl.range(qk_core, qk_rows, NUM_QK_CORES):
            qk_t = query_base + qk_local_t
            qk_q = pl.load(
                q_flat, [qk_t * H, 0], [H, HEAD_DIM], target_memory=pl.MemorySpace.Mat,
            )
            for qk_tick in pl.range(PREFILL_ATTN_BLOCKS + QK_PRE_LAUNCH):
                if qk_tick < PREFILL_ATTN_BLOCKS:
                    qk_sb = qk_tick
                    if pl.read(valid_block_mask, [qk_t, qk_sb]) > 0:
                        qk_slot = qk_core * QK_TRANSFER_SLOTS + qk_sb % QK_TRANSFER_SLOTS
                        if qk_sb == 0:
                            qk_raw_offset = pl.read(raw_offsets, [qk_local_t, 0])
                            qk_kv_row = pl.yield_(pl.cast(qk_raw_offset, pl.INDEX))
                        else:
                            qk_cmp_offset = (qk_sb * PREFILL_QUERY_TILE + qk_local_t) * PREFILL_ATTN_TILE
                            qk_kv_row = pl.yield_(qk_cmp_offset)
                        qk_transfer_row = qk_slot * H
                        ring_row = (qk_sb % QK_TRANSFER_SLOTS) * PREFILL_ATTN_TILE
                        kv_ring = pl.gather_row(kv_ring, sparse_kv, [ring_row, 0], [qk_kv_row, 0], [PREFILL_ATTN_TILE, HEAD_DIM])
                        kv_ring_t = pl.tile.transpose_view(kv_ring)
                        keys = pl.tile.slice(kv_ring_t, [HEAD_DIM, PREFILL_ATTN_TILE], [0, ring_row])
                        qk_scores = pl.matmul(qk_q, keys, out_dtype=pl.FP32)
                        pl.store(qk_scores, [qk_transfer_row, 0], score_transfer)
                        pl.system.sync_set(
                            QK_SCORE_READY_EVENT, pipe=pl.PipeType.FIX,
                            ffts_mode=2, core_type=pl.KernelType.AIC,
                        )
                if qk_tick >= QK_PRE_LAUNCH:
                    pv_sb = qk_tick - QK_PRE_LAUNCH
                    if pl.read(valid_block_mask, [qk_t, pv_sb]) > 0:
                        pv_slot = qk_core * QK_TRANSFER_SLOTS + pv_sb % QK_TRANSFER_SLOTS
                        pv_transfer_row = pv_slot * H
                        pl.system.sync_wait(QK_PROB_READY_EVENT, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
                        pv_probability = pl.load(
                            probability_transfer, [pv_transfer_row, 0], [H, PREFILL_ATTN_TILE],
                            target_memory=pl.MemorySpace.Mat,
                        )
                        pv_ring_row = (pv_sb % QK_TRANSFER_SLOTS) * PREFILL_ATTN_TILE
                        pv_kv = pl.tile.slice(kv_ring, [PREFILL_ATTN_TILE, HEAD_DIM], [pv_ring_row, 0])
                        pv_output = pl.matmul(pv_probability, pv_kv, out_dtype=pl.FP32)
                        pl.store(pv_output, [pv_transfer_row, 0], pv_transfer)
                        pl.system.sync_set(
                            QK_PV_READY_EVENT, pipe=pl.PipeType.FIX,
                            ffts_mode=2, core_type=pl.KernelType.AIC,
                        )

            for qk_aiv in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                pl.system.set_ffts(ffts_workspace)
                qk_lane_head = qk_aiv * (H // 2)
                qk_reduce_tmp = pl.create_tile([H // 2, PREFILL_ATTN_TILE], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
                running_m = pl.load(attn_sink_col, [qk_lane_head, 0], [H // 2, 1], target_memory=pl.MemorySpace.Vec)
                running_l = pl.tile.muls(running_m, 0.0)
                running_left = pl.tile.full([H // 2, HEAD_DIM // 2], dtype=pl.FP32, value=0.0)
                running_right = pl.tile.full([H // 2, HEAD_DIM // 2], dtype=pl.FP32, value=0.0)
                for qk_tick, (m_iter, l_iter, left_iter, right_iter) in pl.range(
                    PREFILL_ATTN_BLOCKS + QK_PRE_LAUNCH,
                    init_values=(running_m, running_l, running_left, running_right),
                ):
                    if qk_tick < PREFILL_ATTN_BLOCKS:
                        qk_sb = qk_tick
                        if pl.read(valid_block_mask, [qk_t, qk_sb]) > 0:
                            qk_slot = qk_core * QK_TRANSFER_SLOTS + qk_sb % QK_TRANSFER_SLOTS
                            qk_transfer_row = qk_slot * H
                            qk_s0 = qk_sb * PREFILL_ATTN_TILE
                            pl.system.sync_wait(QK_SCORE_READY_EVENT, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
                            qk_scores_half = pl.load(
                                score_transfer, [qk_transfer_row + qk_lane_head, 0], [H // 2, PREFILL_ATTN_TILE],
                                target_memory=pl.MemorySpace.Vec,
                            )
                            qk_bias = pl.load(
                                sparse_bias, [qk_local_t, qk_s0], [1, PREFILL_ATTN_TILE], target_memory=pl.MemorySpace.Vec,
                            )
                            qk_scaled = pl.mul(qk_scores_half, SOFTMAX_SCALE)
                            qk_masked = pl.col_expand_add(qk_scaled, qk_bias)
                            qk_mi = pl.row_max(qk_masked, qk_reduce_tmp)
                            qk_exp = pl.exp(pl.row_expand_sub(qk_masked, qk_mi))
                            qk_li = pl.row_sum(qk_exp, qk_reduce_tmp)
                            qk_probability = pl.cast(qk_exp, target_type=pl.BF16, mode="rint")
                            pl.store(qk_probability, [qk_transfer_row + qk_lane_head, 0], probability_transfer)
                            pl.store(qk_mi, [qk_transfer_row + qk_lane_head, 0], mi_transfer)
                            pl.store(qk_li, [qk_transfer_row + qk_lane_head, 0], li_transfer)
                            pl.system.sync_set(
                                QK_PROB_READY_EVENT, pipe=pl.PipeType.MTE3,
                                ffts_mode=2, core_type=pl.KernelType.AIV,
                            )
                    if qk_tick >= QK_PRE_LAUNCH:
                        pv_sb = qk_tick - QK_PRE_LAUNCH
                        if pl.read(valid_block_mask, [qk_t, pv_sb]) > 0:
                            pv_slot = qk_core * QK_TRANSFER_SLOTS + pv_sb % QK_TRANSFER_SLOTS
                            pv_transfer_row = pv_slot * H
                            pl.system.sync_wait(QK_PV_READY_EVENT, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
                            pv_m = pl.load(mi_transfer, [pv_transfer_row + qk_lane_head, 0], [H // 2, 1], target_memory=pl.MemorySpace.Vec)
                            pv_l = pl.load(li_transfer, [pv_transfer_row + qk_lane_head, 0], [H // 2, 1], target_memory=pl.MemorySpace.Vec)
                            next_m = pl.maximum(m_iter, pv_m)
                            alpha = pl.exp(pl.sub(m_iter, next_m))
                            beta = pl.exp(pl.sub(pv_m, next_m))
                            next_l = pl.add(pl.mul(alpha, l_iter), pl.mul(beta, pv_l))
                            pv_left = pl.load(
                                pv_transfer, [pv_transfer_row + qk_lane_head, 0], [H // 2, HEAD_DIM // 2],
                                target_memory=pl.MemorySpace.Vec,
                            )
                            next_left = pl.add(pl.row_expand_mul(left_iter, alpha), pl.row_expand_mul(pv_left, beta))
                            pv_right = pl.load(
                                pv_transfer, [pv_transfer_row + qk_lane_head, HEAD_DIM // 2], [H // 2, HEAD_DIM // 2],
                                target_memory=pl.MemorySpace.Vec,
                            )
                            next_right = pl.add(pl.row_expand_mul(right_iter, alpha), pl.row_expand_mul(pv_right, beta))
                            m_valid, l_valid, left_valid, right_valid = pl.yield_(next_m, next_l, next_left, next_right)
                        else:
                            m_valid, l_valid, left_valid, right_valid = pl.yield_(m_iter, l_iter, left_iter, right_iter)
                        m_after, l_after, left_after, right_after = pl.yield_(m_valid, l_valid, left_valid, right_valid)
                    else:
                        m_after, l_after, left_after, right_after = pl.yield_(m_iter, l_iter, left_iter, right_iter)
                    running_m, running_l, running_left, running_right = pl.yield_(m_after, l_after, left_after, right_after)
                # Normalize and rotate each group while the FP32 heads are live.
                sink_values = pl.load(attn_sink_col, [qk_lane_head, 0], [H // 2, 1], target_memory=pl.MemorySpace.Vec)
                sink_tile = pl.add(pl.sub(running_m, running_m), sink_values)
                denom = pl.add(running_l, pl.exp(pl.sub(sink_tile, running_m)))
                dense_row = dense_query_base + qk_local_t
                cos_il = pl.load(inverse_rope, [qk_t, 0], [1, ROPE_DIM], target_memory=pl.MemorySpace.Vec)
                sin_signed = pl.load(inverse_rope, [qk_t, ROPE_DIM], [1, ROPE_DIM], target_memory=pl.MemorySpace.Vec)
                swap = pl.load(inverse_swap_idx, [0, 0], [HEADS_PER_GROUP, ROPE_DIM], target_memory=pl.MemorySpace.Vec)
                head_rows = pl.tile.arange(0, [1, HEADS_PER_GROUP], dtype=pl.INT32)
                head_offsets = pl.reshape(pl.mul(head_rows, HEAD_DIM // 2), [HEADS_PER_GROUP, 1])
                rope_offsets = pl.add(head_offsets, NOPE_DIM - HEAD_DIM // 2)
                swap_index = pl.row_expand_add(swap, rope_offsets)
                gather_tmp = pl.create_tile([HEADS_PER_GROUP, ROPE_DIM], dtype=pl.INT32, target_memory=pl.MemorySpace.Vec)
                for group in pl.range((H // 2) // HEADS_PER_GROUP):
                    local_head = group * HEADS_PER_GROUP
                    group_denom = pl.tile.slice(denom, [HEADS_PER_GROUP, 1], [local_head, 0])
                    left = pl.tile.slice(running_left, [HEADS_PER_GROUP, HEAD_DIM // 2], [local_head, 0])
                    right = pl.tile.slice(running_right, [HEADS_PER_GROUP, HEAD_DIM // 2], [local_head, 0])
                    norm_left = pl.row_expand_div(left, group_denom)
                    norm_right = pl.row_expand_div(right, group_denom)
                    rope = pl.tile.slice(norm_right, [HEADS_PER_GROUP, ROPE_DIM], [0, NOPE_DIM - HEAD_DIM // 2])
                    swapped = pl.tile.gather(norm_right, swap_index, gather_tmp)
                    rope_cos = pl.col_expand_mul(rope, cos_il)
                    swapped_sin = pl.col_expand_mul(swapped, sin_signed)
                    rotated = pl.add(rope_cos, swapped_sin)
                    left_bf16 = pl.cast(norm_left, target_type=pl.BF16, mode="rint")
                    right_bf16 = pl.cast(norm_right, target_type=pl.BF16, mode="rint")
                    rot_bf16 = pl.cast(rotated, target_type=pl.BF16, mode="rint")
                    right_packed = pl.tile.assemble(right_bf16, rot_bf16, [0, NOPE_DIM - HEAD_DIM // 2])
                    output_group = qk_lane_head // HEADS_PER_GROUP + group
                    left_nd = pl.tile.reshape(left_bf16, [1, 1, HEADS_PER_GROUP, HEAD_DIM // 2])
                    right_nd = pl.tile.reshape(right_packed, [1, 1, HEADS_PER_GROUP, HEAD_DIM // 2])
                    pl.tile.store(left_nd, [output_group, dense_row, 0, 0], o_packed_heads)
                    pl.tile.store(right_nd, [output_group, dense_row, 0, HEAD_DIM // 2], o_packed_heads)

    return qk_tid


@pl.jit.inline(auto_scope=False)
def _sparse_attn_heads(
    q: pl.Tensor[[T_DYN, H, HEAD_DIM], pl.BF16],
    ori_kv: pl.Tensor[[ORI_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    swa_indices: pl.Tensor[[T_DYN, WIN], pl.INT32],
    cmp_kv: pl.Tensor[[CMP_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    cmp_block_table: pl.Tensor[[REQUESTS_DYN, CSA_COMPRESSED_PAGE_LIMIT], pl.INT32],
    local_request_ids: pl.Tensor[[T_DYN], pl.INT32],
    cmp_indices: pl.Tensor[[T_DYN, IDX_TOPK], pl.INT32],
    valid_block_mask: pl.Tensor[[T_DYN, VALID_BLOCK_MASK_COLS], pl.INT32],
    attn_sink: pl.Tensor[[H], pl.FP32],
    active_rows: pl.Scalar[pl.INDEX],
    inverse_rope: pl.Tensor[[SPARSE_ROPE_ROWS, 2 * ROPE_DIM], pl.FP32],
    inverse_swap_idx: pl.Tensor[[HEAD_TILE, ROPE_DIM], pl.INT32],
    inverse_ready: pl.Scalar[pl.TASK_ID],
    o_packed_heads: pl.Tensor[[O_GROUPS, T_PAD, HEADS_PER_GROUP, HEAD_DIM], pl.BF16],
    packed_init_tid: pl.Scalar[pl.TASK_ID],
    tile_base: pl.Scalar[pl.INDEX],
    tile_rows: pl.Scalar[pl.INDEX],
) -> tuple[pl.Tensor, pl.Scalar[pl.TASK_ID]]:
    """Write one bounded dense tile through serial 128-row waves."""
    # Query waves share their large KV workspace.  Keeping the
    # waves chained lets the allocator recycle it instead of retaining one
    # full sparse workspace per query block.
    wave_tids = pl.array.create(1, pl.TASK_ID)
    with pl.scope():
        sparse_kv = pl.create_tensor(
            [PREFILL_QUERY_TILE * PREFILL_SPARSE_PAD, HEAD_DIM],
            dtype=pl.BF16,
        )
        sparse_bias = pl.create_tensor(
            [PREFILL_QUERY_TILE, PREFILL_SPARSE_PAD],
            dtype=pl.FP32,
        )
        raw_offsets = pl.create_tensor([PREFILL_QUERY_TILE, SPARSE_RAW_OFFSET_STRIDE], dtype=pl.INT32)
        ready_tid = pl.system.task_dummy(deps=[packed_init_tid, inverse_ready])
        wave_tids[0] = ready_tid
        for query_block in pl.unroll(PREFILL_QUERY_BLOCKS):
            dense_query_base = query_block * PREFILL_QUERY_TILE
            query_base = tile_base + dense_query_base
            prior_wave_tid = wave_tids[0]
            wave_tid = prior_wave_tid
            if dense_query_base < tile_rows:
                wave_tid = _sparse_attn_wave(
                    q,
                    ori_kv,
                    swa_indices,
                    cmp_kv,
                    cmp_block_table,
                    local_request_ids,
                    cmp_indices,
                    valid_block_mask,
                    attn_sink,
                    active_rows,
                    o_packed_heads,
                    sparse_kv,
                    sparse_bias,
                    raw_offsets,
                    inverse_rope, inverse_swap_idx,
                    prior_wave_tid,
                    query_base,
                    dense_query_base,
                )
            wave_tids[0] = wave_tid

    return o_packed_heads, wave_tids[0]


@pl.jit.inline
def _proj_b_accumulate_group(
    acc: pl.Tile[[PROJ_B_ACT_T_TILE, PROJ_B_ACT_N_TILE], pl.FP32],
    values: pl.Tile[[PROJ_B_ACT_T_TILE, PROJ_B_ACT_N_TILE], pl.INT32],
    row_scale: pl.Tile[[1, PROJ_B_ACT_T_TILE], pl.FP32],
) -> pl.Tile[[PROJ_B_ACT_T_TILE, PROJ_B_ACT_N_TILE], pl.FP32]:
    values_f32 = pl.cast(values, target_type=pl.FP32, mode="none")
    scale = pl.reshape(row_scale, [PROJ_B_ACT_T_TILE, 1])
    scaled = pl.row_expand_mul(values_f32, scale)
    return pl.add(acc, scaled)


@pl.jit.inline(auto_scope=False)
def _sparse_attn_o_proj(
    o_packed_heads: pl.Tensor[[PACKED_ROWS_DYN, HEAD_DIM], pl.BF16],
    wo_a: pl.Tensor[[O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16, pl.NZ],
    wo_b: pl.Tensor[[O_GROUPS, D, O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    attn_out: pl.Tensor[[T_DYN, D], pl.BF16],
    tile_base: pl.Scalar[pl.INDEX],
    tile_rows: pl.Scalar[pl.INDEX],
    first_heads_dep: pl.Scalar[pl.TASK_ID],
    second_heads_dep: pl.Scalar[pl.TASK_ID],
    weight_dep: pl.Scalar[pl.TASK_ID],
    PROJECTION_ROWS: pl.constexpr,
    PROJ_A_FENCE: pl.constexpr,
) -> pl.Scalar[pl.TASK_ID]:
    """Project one local-token dense tile into BF16 hidden rows."""
    o_packed = pl.reshape(o_packed_heads, [O_GROUPS * PROJECTION_ROWS * HEADS_PER_GROUP, HEAD_DIM])
    wo_b_2d = pl.reshape(wo_b, [O_GROUPS * D, O_LORA])

    # Chain merge, quantization, and projection through explicit task dependencies.
    o_r = pl.create_tensor([O_GROUPS * PROJECTION_ROWS, O_LORA], dtype=pl.FP32)
    o_r_i8 = pl.create_tensor([O_GROUPS * PROJECTION_ROWS, O_LORA], dtype=pl.INT8)
    act_scale_dq = pl.create_tensor([O_GROUPS, PROJECTION_ROWS], dtype=pl.FP32)
    if PROJECTION_ROWS == T_PAD:
        # O-B groups write disjoint columns and the reduction waits on every group.
        partials = pl.create_tensor([PROJECTION_ROWS, O_GROUPS * D], dtype=pl.INT32, manual_dep=True)
    else:
        partials = pl.create_tensor([O_GROUPS * PROJECTION_ROWS, D], dtype=pl.INT32)
    heads_deps = pl.array.create(2, pl.TASK_ID)
    heads_deps[0] = first_heads_dep
    heads_deps[1] = second_heads_dep
    proj_a_tids = pl.array.create(2 * O_GROUPS, pl.TASK_ID)
    quant_tids = pl.array.create(O_GROUPS, pl.TASK_ID)
    proj_b_tids = pl.array.create(O_GROUPS, pl.TASK_ID)
    # Round physical tails up to complete projection tiles; only the final store
    # writes active rows.
    o_compute_rows = ((tile_rows + O_PROJ_ROW_TILE - 1) // O_PROJ_ROW_TILE) * O_PROJ_ROW_TILE
    quant_rows = o_compute_rows // QUANT_TOKEN_TILE
    proj_b_rows = o_compute_rows // PROJ_B_ROW_TILE

    with pl.scope():
        # Each head bank releases its O-A rows independently.
        pa_banks = (o_compute_rows + T_PAD - 1) // T_PAD
        for g in pl.parallel(O_GROUPS):
            group_head = g * HEADS_PER_GROUP * T_PAD
            group_row = g * PROJECTION_ROWS
            proj_a_tids[2 * g + 1] = pl.system.task_invalid()
            for bank in pl.range(pa_banks):
                bank_rows = pl.min(T_PAD, o_compute_rows - bank * T_PAD)
                pa_rows = bank_rows // PROJ_A_ROW_TILE
                pa_blocks = pa_rows * PA_NFRAGS
                packed_group: pl.Tensor[
                    [HEADS_PER_GROUP * T_PAD, HEAD_DIM], pl.BF16, pl.TensorView(stride=[HEAD_DIM, 1])
                ] = pl.slice(
                    o_packed, [HEADS_PER_GROUP * T_PAD, HEAD_DIM],
                    [bank * PACKED_HEAD_ROWS + group_head, 0],
                )
                pa_output = pl.slice(o_r, [bank_rows, O_LORA], [group_row + bank * T_PAD, 0])
                with pl.spmd(pa_blocks, name_hint="proj_a_mm", deps=[heads_deps[bank], weight_dep]) as pa_tid:
                    pa_block = pl.tile.get_block_idx()
                    pa_r0 = (pa_block % pa_rows) * PROJ_A_ROW_TILE
                    pa_n0 = pl.max(pa_block // pa_rows, 0) * PROJ_A_MM_N_TILE
                    acc_a = pl.create_tensor([1, PROJ_A_ROW_TILE, PROJ_A_MM_N_TILE], dtype=pl.FP32)
                    for kb in pl.pipeline(0, O_GROUP_IN, A_K_TILE, stage=2):
                        pa_head0 = pa_r0 + (kb // HEAD_DIM) * T_PAD
                        xa_k = pl.slice(packed_group, [PROJ_A_ROW_TILE, A_K_TILE], [pa_head0, kb % HEAD_DIM])
                        wa_k = wo_a[g : g + 1, pa_n0 : pa_n0 + PROJ_A_MM_N_TILE, kb : kb + A_K_TILE]
                        acc_a = pl.matmul_acc(acc_a, xa_k, wa_k, b_trans=True, init_cond=(kb == 0))
                    pl.assemble(pa_output, acc_a, [pa_r0, pa_n0])
                proj_a_tids[2 * g + bank] = pa_tid

        # quant[g]: per-group amax and symmetric INT8 quant over physical rows.
        for g in pl.parallel(O_GROUPS):
            group_row = g * PROJECTION_ROWS
            quant_input = pl.slice(o_r, [PROJECTION_ROWS, O_LORA], [group_row, 0])
            quant_output = pl.slice(o_r_i8, [PROJECTION_ROWS, O_LORA], [group_row, 0])
            quant_scale_output = pl.slice(act_scale_dq, [1, PROJECTION_ROWS], [g, 0])
            with pl.spmd(
                quant_rows,
                name_hint="quant",
                deps=[proj_a_tids[2 * g], proj_a_tids[2 * g + 1]],
            ) as q_tid:
                qt = pl.tile.get_block_idx() * QUANT_TOKEN_TILE
                oc = pl.load(quant_input, [qt, 0], [QUANT_TOKEN_TILE, O_LORA], target_memory=pl.Mem.Vec)
                neg_oc = pl.neg(oc)
                oc_abs = pl.maximum(oc, neg_oc)
                max_tmp = pl.create_tile([QUANT_TOKEN_TILE, O_LORA], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                row_max = pl.row_max(oc_abs, max_tmp)
                oc_amax = pl.reshape(row_max, [1, QUANT_TOKEN_TILE])
                g_eps = pl.tile.full([1, QUANT_TOKEN_TILE], dtype=pl.FP32, value=INT8_AMAX_EPS)
                g_amax = pl.maximum(g_eps, oc_amax)
                g_scale_num = pl.tile.full([1, QUANT_TOKEN_TILE], dtype=pl.FP32, value=INT8_SCALE_MAX)
                g_sq_row = pl.div(g_scale_num, g_amax)
                dq_scale = pl.recip(g_sq_row)
                pl.store(dq_scale, [0, qt], quant_scale_output)
                g_sq_col = pl.reshape(g_sq_row, [QUANT_TOKEN_TILE, 1])
                oq_scaled = pl.row_expand_mul(oc, g_sq_col)
                oq_i32 = pl.cast(oq_scaled, target_type=pl.INT32, mode="rint")
                oq_half = pl.cast(oq_i32, target_type=pl.FP16, mode="round")
                oq_i8 = pl.cast(oq_half, target_type=pl.INT8, mode="trunc")
                pl.store(oq_i8, [qt, 0], quant_output)
            quant_tids[g] = q_tid

        # Each group projects independent row blocks and output slabs.
        for g in pl.parallel(O_GROUPS):
            group_row = g * PROJECTION_ROWS
            pb_input = pl.slice(o_r_i8, [PROJECTION_ROWS, O_LORA], [group_row, 0])
            group_col = g * D
            if PROJECTION_ROWS != T_PAD:
                pb_output = pl.slice(partials, [PROJECTION_ROWS, D], [group_row, 0])
            with pl.spmd(proj_b_rows * PB_DSLABS, name_hint="proj_b_mm", deps=[quant_tids[g]]) as pb_tid:
                pb_block = pl.tile.get_block_idx()
                if PROJECTION_ROWS == T_PAD:
                    pb_output = pl.tensor.view(partials, [PROJECTION_ROWS, D], offsets=[0, group_col])
                    pb_r0 = (pb_block // PB_DSLABS) * PROJ_B_ROW_TILE
                    pb_slab = (pb_block % PB_DSLABS) * PROJ_B_D_TILE
                else:
                    pb_r0 = (pb_block % proj_b_rows) * PROJ_B_ROW_TILE
                    pb_slab = (pb_block // proj_b_rows) * PROJ_B_D_TILE
                xb_l1 = pl.tile.load(pb_input, [pb_r0, 0], [PROJ_B_ROW_TILE, O_LORA], target_memory=pl.Mem.Mat)
                for frag in pl.range(PROJ_B_D_TILE // PROJ_B_MM_N_TILE):
                    pb_out_n0 = pb_slab + frag * PROJ_B_MM_N_TILE
                    pb_weight_row0 = group_col + pb_out_n0
                    acc_b = pl.tile.create([PROJ_B_ROW_TILE, PROJ_B_MM_N_TILE], pl.INT32, target_memory=pl.Mem.Acc)
                    for kb in pl.pipeline(0, O_LORA, B_L1_K_TILE, stage=2):
                        wb_l1 = pl.tile.load(wo_b_2d, [pb_weight_row0, kb], [PROJ_B_MM_N_TILE, B_L1_K_TILE], target_memory=pl.Mem.Mat)
                        wb_transposed = pl.tile.transpose_view(wb_l1)
                        for ki in pl.pipeline(0, B_L1_K_TILE, B_K_TILE, stage=2):
                            xb_l0 = pl.tile.extract(xb_l1, 0, kb + ki, [PROJ_B_ROW_TILE, B_K_TILE], target_memory=pl.Mem.Left)
                            wb_l0 = pl.tile.extract(wb_transposed, ki, 0, [B_K_TILE, PROJ_B_MM_N_TILE], target_memory=pl.Mem.Right)
                            acc_b = pl.tile.matmul_acc(acc_b, xb_l0, wb_l0, init_cond=(kb == 0 and ki == 0))
                    pl.tile.store(acc_b, [pb_r0, pb_out_n0], pb_output)
            proj_b_tids[g] = pb_tid

    # Dequantize and sum per-group INT32 partials into the BF16 output.
    act_t_blks = (tile_rows + PROJ_B_ACT_TASK_T_TILE - 1) // PROJ_B_ACT_TASK_T_TILE
    act_blocks = (D // PROJ_B_ACT_N_TILE) * act_t_blks
    wb_scale = pl.reshape(wo_b_scale, [1, D])
    with pl.spmd(
        act_blocks, name_hint="proj_b_act",
        deps=[proj_b_tids[i] for i in range(O_GROUPS)],
    ) as act_tid:
        act_idx = pl.tile.get_block_idx()
        nreg = act_idx // act_t_blks
        tblk = act_idx - nreg * act_t_blks
        ob_n0 = nreg * PROJ_B_ACT_N_TILE
        t0 = tblk * PROJ_B_ACT_TASK_T_TILE
        wb_scale_chunk = pl.load(wb_scale, [0, ob_n0], [1, PROJ_B_ACT_N_TILE], target_memory=pl.Mem.Vec)
        for b_tb in pl.range(t0, t0 + PROJ_B_ACT_TASK_T_TILE, PROJ_B_ACT_T_TILE):
            if b_tb < tile_rows:
                out_rows = pl.min(PROJ_B_ACT_T_TILE, tile_rows - b_tb)
                acc = pl.tile.full([PROJ_B_ACT_T_TILE, PROJ_B_ACT_N_TILE], dtype=pl.FP32, value=0.0)
                even_values = pl.load(
                    partials, [b_tb, ob_n0], [PROJ_B_ACT_T_TILE, PROJ_B_ACT_N_TILE], target_memory=pl.Mem.Vec,
                )
                even_scale = pl.load(act_scale_dq, [0, b_tb], [1, PROJ_B_ACT_T_TILE], target_memory=pl.Mem.Vec)
                for pair in pl.unroll(O_GROUPS // 2):
                    odd_group = pair * 2 + 1
                    if PROJECTION_ROWS == T_PAD:
                        odd_row = b_tb
                        odd_col = odd_group * D + ob_n0
                    else:
                        odd_row = odd_group * PROJECTION_ROWS + b_tb
                        odd_col = ob_n0
                    odd_values = pl.load(
                        partials, [odd_row, odd_col], [PROJ_B_ACT_T_TILE, PROJ_B_ACT_N_TILE], target_memory=pl.Mem.Vec,
                    )
                    odd_scale = pl.load(
                        act_scale_dq, [odd_group, b_tb], [1, PROJ_B_ACT_T_TILE], target_memory=pl.Mem.Vec,
                    )
                    acc = _proj_b_accumulate_group(acc, even_values, even_scale)
                    if pair + 1 < O_GROUPS // 2:
                        next_group = odd_group + 1
                        if PROJECTION_ROWS == T_PAD:
                            next_row = b_tb
                            next_col = next_group * D + ob_n0
                        else:
                            next_row = next_group * PROJECTION_ROWS + b_tb
                            next_col = ob_n0
                        even_values = pl.load(
                            partials, [next_row, next_col], [PROJ_B_ACT_T_TILE, PROJ_B_ACT_N_TILE], target_memory=pl.Mem.Vec,
                        )
                        even_scale = pl.load(
                            act_scale_dq, [next_group, b_tb], [1, PROJ_B_ACT_T_TILE], target_memory=pl.Mem.Vec,
                        )
                    acc = _proj_b_accumulate_group(acc, odd_values, odd_scale)
                out_t = pl.col_expand_mul(acc, wb_scale_chunk)
                out_bf16 = pl.cast(out_t, target_type=pl.BF16, mode="rint")
                out_valid = pl.set_validshape(out_bf16, out_rows, PROJ_B_ACT_N_TILE)
                out_t0 = tile_base + b_tb
                pl.store(out_valid, [out_t0, ob_n0], attn_out)

    completion_tid = act_tid
    if PROJ_A_FENCE:
        completion_tid = pl.system.task_dummy(deps=[proj_a_tids[i] for i in range(2 * O_GROUPS)])
    return completion_tid


@pl.jit.inline(auto_scope=False)
def hca_streaming_attn_physical(
    q: pl.Tensor[[T_DYN, H, HEAD_DIM], pl.BF16],
    ori_kv: pl.Tensor[[ORI_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    swa_indices: pl.Tensor[[T_DYN, WIN], pl.INT32],
    cmp_kv: pl.Tensor[[CMP_BLOCK_NUM_DYN, HCA_CMP_STORAGE_BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    cmp_block_table: pl.Tensor[[HCA_CMP_MAX_BLOCKS], pl.INT32],
    position_ids: pl.Tensor[[T_DYN], pl.INT32],
    attn_sink: pl.Tensor[[H], pl.FP32],
    inverse_rope: pl.Tensor[[SPARSE_ROPE_ROWS, 2 * ROPE_DIM], pl.FP32],
    inverse_swap_idx: pl.Tensor[[HEAD_TILE, ROPE_DIM], pl.INT32],
    inverse_ready: pl.Scalar[pl.TASK_ID],
    wo_a: pl.Tensor[[O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16, pl.NZ],
    wo_b: pl.Tensor[[O_GROUPS, D, O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    attn_out: pl.Tensor[[T_DYN, D], pl.BF16],
    cache_ready_dep: pl.Scalar[pl.TASK_ID],
    o_proj_weight_dep: pl.Scalar[pl.TASK_ID],
    request_offset: pl.Scalar[pl.INDEX],
    active_rows: pl.Scalar[pl.INDEX],
):
    """Run ratio-128 attention over streamed history."""
    # One maximum per dense tile, including requests with reordered query positions.
    tile_count = (active_rows + T_PAD - 1) // T_PAD
    if HBG_PROGRAM_CONTEXT_LIMIT == 0:
        panel_counts = pl.create_tensor([tile_count, HCA_WORK_VALID_STRIDE], dtype=pl.INT32)
        positions = pl.reshape(position_ids, [1, pl.tensor.dim(position_ids, 0)])
        with pl.spmd(tile_count, name_hint="prefill_hca_stream_panel_counts"):
            tile = pl.tile.get_block_idx()
            first = tile * T_PAD
            rows = pl.min(T_PAD, active_rows - first)
            ids = pl.load(positions, [0, request_offset + first], [1, T_PAD], valid_shape=[1, rows])
            ids = pl.fillpad(ids, pad_value=pl.PadValue.zero)
            ids = pl.set_validshape(ids, 1, T_PAD)
            capped = pl.minimum(pl.maximum(ids, 0), MAX_SEQ_LEN - 1)
            groups = pl.reshape(pl.cast(capped, pl.FP32), [HCA_OVERLAP_ROW_TILE, T_PAD // HCA_OVERLAP_ROW_TILE])
            tmp = pl.create_tile([HCA_OVERLAP_ROW_TILE, T_PAD // HCA_OVERLAP_ROW_TILE], dtype=pl.FP32)
            maxima = pl.row_max(groups, tmp)
            maximum = pl.const(0, pl.INT32)
            for lane, (previous,) in pl.range(HCA_OVERLAP_ROW_TILE, init_values=(maximum,)):
                maximum = pl.yield_(pl.max(previous, pl.cast(pl.tile.read(maxima, [lane, 0]), pl.INT32)))
            visible = (maximum + 1) // HCA_COMPRESS_RATIO
            panels = (visible + HCA_ATTN_TILE - 1) // HCA_ATTN_TILE
            pl.write(panel_counts, [tile, 0], pl.cast(panels, pl.INT32))
    tile_completion = pl.array.create(2, pl.TASK_ID)
    for slot in pl.unroll(2):
        tile_completion[slot] = cache_ready_dep
    for tile_base in pl.range(0, active_rows, T_PAD):
        with pl.scope():
            tile_rows = pl.min(T_PAD, active_rows - tile_base)
            o_packed_heads = pl.create_tensor(
                [O_GROUPS * T_PAD * HEADS_PER_GROUP, HEAD_DIM], dtype=pl.BF16, manual_dep=True,
            )
            packed_deps = pl.array.create(1, pl.TASK_ID)
            slot = (tile_base // T_PAD) % 2
            packed_deps[0] = tile_completion[slot]
            if tile_rows < T_PAD:
                with pl.spmd(
                    T_PAD * H // PREFILL_QUERY_TILE, name_hint="prefill_hca_stream_packed_init",
                    deps=[tile_completion[slot]],
                ) as padding_tid:
                    packed_row = pl.tile.get_block_idx() * PREFILL_QUERY_TILE
                    packed_zero = pl.full([PREFILL_QUERY_TILE, HEAD_DIM], dtype=pl.BF16, value=0.0)
                    o_packed_heads[packed_row : packed_row + PREFILL_QUERY_TILE, 0:HEAD_DIM] = packed_zero
                packed_deps[0] = padding_tid
            packed_init_tid = packed_deps[0]
            # Device attention already masks each row by its own visible history.
            max_history = HBG_PROGRAM_CONTEXT_LIMIT // HCA_COMPRESS_RATIO
            panel_count = (max_history + HCA_ATTN_TILE - 1) // HCA_ATTN_TILE
            if HBG_PROGRAM_CONTEXT_LIMIT == 0:
                panel_count = pl.read(panel_counts, [tile_base // T_PAD, 0])
            projected = pl.array.create(1, pl.TASK_ID)
            _hca_streaming_attn_tile(
                q, ori_kv, swa_indices,
                cmp_kv, cmp_block_table,
                position_ids, attn_sink, request_offset, active_rows,
                inverse_rope, inverse_swap_idx, inverse_ready,
                wo_a, wo_b, wo_b_scale,
                attn_out,
                o_packed_heads, packed_init_tid, o_proj_weight_dep,
                projected, tile_base, tile_rows, panel_count,
            )
            tile_completion[slot] = projected[0]
    # Publish final o-proj completion outside the manual tile scope.
    with pl.at(
        level=pl.Level.CORE_GROUP, name_hint="prefill_hca_stream_publish", deps=[tile_completion]
    ) as publish_tid:
        completion_anchor = pl.read(attn_out, [request_offset, 0])
        pl.write(attn_out, [request_offset, 0], completion_anchor)
    return publish_tid


@pl.jit.inline(auto_scope=False)
def sparse_attn_project_pair(
    q: pl.Tensor[[T_DYN, H, HEAD_DIM], pl.BF16],
    ori_kv: pl.Tensor[[ORI_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    swa_indices: pl.Tensor[[T_DYN, WIN], pl.INT32],
    cmp_kv: pl.Tensor[[CMP_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    cmp_block_table: pl.Tensor[[REQUESTS_DYN, CSA_COMPRESSED_PAGE_LIMIT], pl.INT32],
    local_request_ids: pl.Tensor[[T_DYN], pl.INT32],
    cmp_indices: pl.Tensor[[T_DYN, IDX_TOPK], pl.INT32],
    valid_block_mask: pl.Tensor[[T_DYN, VALID_BLOCK_MASK_COLS], pl.INT32],
    attn_sink: pl.Tensor[[H], pl.FP32],
    pair_base: pl.Scalar[pl.INDEX],
    pair_rows: pl.Scalar[pl.INDEX],
    inverse_rope: pl.Tensor[[SPARSE_ROPE_ROWS, 2 * ROPE_DIM], pl.FP32],
    inverse_swap_idx: pl.Tensor[[HEAD_TILE, ROPE_DIM], pl.INT32],
    inverse_ready: pl.Scalar[pl.TASK_ID],
    wo_a: pl.Tensor[[O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16, pl.NZ],
    wo_b: pl.Tensor[[O_GROUPS, D, O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    attn_out: pl.Tensor[[T_DYN, D], pl.BF16],
    o_proj_weight_dep: pl.Scalar[pl.TASK_ID],
    completion: pl.Array[1, pl.TASK_ID],
    TRACK_COMPLETION: pl.constexpr,
    PROJ_A_FENCE: pl.constexpr,
):
    """Project a pair of 512-row head tiles."""
    with pl.scope():
        packed_bank = pl.create_tensor([2 * PACKED_HEAD_ROWS, HEAD_DIM], dtype=pl.BF16, manual_dep=True)
        head_tids = pl.array.create(2, pl.TASK_ID)
        head_tids[1] = pl.system.task_invalid()
        for tile_offset in pl.range(0, pair_rows, T_PAD):
            with pl.scope():
                tile_base = pair_base + tile_offset
                tile_rows = pl.min(T_PAD, pair_rows - tile_offset)
                tile_end = tile_base + tile_rows
                rope_end = pl.min(tile_end, pl.tensor.dim(inverse_rope, 0))
                bank_slot = tile_offset // T_PAD
                packed_start = bank_slot * PACKED_HEAD_ROWS
                packed_tile = pl.slice(packed_bank, [PACKED_HEAD_ROWS, HEAD_DIM], [packed_start, 0])
                packed_rows = ((tile_rows + O_PROJ_ROW_TILE - 1) // O_PROJ_ROW_TILE) * O_PROJ_ROW_TILE
                packed_head_blocks = packed_rows // PREFILL_QUERY_TILE
                packed_deps = pl.array.create(1, pl.TASK_ID)
                packed_deps[0] = pl.system.task_dummy(deps=[])
                if tile_rows < T_PAD:
                    blocks = O_GROUPS * HEADS_PER_GROUP * packed_head_blocks
                    with pl.spmd(blocks, name_hint="prefill_sparse_packed_init") as padding_tid:
                        packed_block = pl.tile.get_block_idx()
                        packed_head = packed_block // packed_head_blocks
                        head_start = packed_head * T_PAD
                        block_start = (packed_block % packed_head_blocks) * PREFILL_QUERY_TILE
                        packed_row = head_start + block_start
                        packed_zero = pl.full([PREFILL_QUERY_TILE, HEAD_DIM], dtype=pl.BF16, value=0.0)
                        packed_tile[packed_row : packed_row + PREFILL_QUERY_TILE, 0:HEAD_DIM] = packed_zero
                    packed_deps[0] = padding_tid
                tile_q = q[tile_base:tile_end]
                tile_swa = swa_indices[tile_base:tile_end]
                tile_ids = local_request_ids[tile_base:tile_end]
                tile_topk = cmp_indices[tile_base:tile_end]
                tile_mask = valid_block_mask[tile_base:tile_end]
                tile_rope = inverse_rope[tile_base:rope_end]
                packed_init_tid = packed_deps[0]
                packed_head_major: pl.Tensor[
                    [O_GROUPS, T_PAD, HEADS_PER_GROUP, HEAD_DIM],
                    pl.BF16,
                    pl.TensorView(layout=pl.ND, stride=[HEADS_PER_GROUP * T_PAD * HEAD_DIM, HEAD_DIM, T_PAD * HEAD_DIM, 1]),
                ] = pl.reshape(packed_tile, [O_GROUPS, T_PAD, HEADS_PER_GROUP, HEAD_DIM])
                _heads, tile_ready = _sparse_attn_heads(
                    tile_q, ori_kv, tile_swa, cmp_kv, cmp_block_table,
                    tile_ids, tile_topk, tile_mask, attn_sink, tile_rows,
                    tile_rope, inverse_swap_idx, inverse_ready,
                    packed_head_major, packed_init_tid, pl.const(0, pl.INDEX), tile_rows,
                )
                head_tids[bank_slot] = tile_ready
        projection_tid = _sparse_attn_o_proj(
            packed_bank, wo_a, wo_b, wo_b_scale, attn_out,
            pair_base, pair_rows, head_tids[0], head_tids[1], o_proj_weight_dep,
            PROJECTION_ROWS=PROJECTION_PAIR_TILE, PROJ_A_FENCE=PROJ_A_FENCE,
        )
        if TRACK_COMPLETION:
            completion[0] = projection_tid


@pl.jit.inline(auto_scope=False)
def sparse_attn_compute(
    q: pl.Tensor[[T_DYN, H, HEAD_DIM], pl.BF16],
    ori_kv: pl.Tensor[[ORI_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    swa_indices: pl.Tensor[[T_DYN, WIN], pl.INT32],
    cmp_kv: pl.Tensor[[CMP_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    cmp_block_table: pl.Tensor[[REQUESTS_DYN, CSA_COMPRESSED_PAGE_LIMIT], pl.INT32],
    local_request_ids: pl.Tensor[[T_DYN], pl.INT32],
    cmp_indices: pl.Tensor[[T_DYN, IDX_TOPK], pl.INT32],
    valid_block_mask: pl.Tensor[[T_DYN, VALID_BLOCK_MASK_COLS], pl.INT32],
    attn_sink: pl.Tensor[[H], pl.FP32],
    active_rows: pl.Scalar[pl.INDEX],
    inverse_rope: pl.Tensor[[SPARSE_ROPE_ROWS, 2 * ROPE_DIM], pl.FP32],
    inverse_swap_idx: pl.Tensor[[HEAD_TILE, ROPE_DIM], pl.INT32],
    inverse_ready: pl.Scalar[pl.TASK_ID],
    wo_a: pl.Tensor[[O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16, pl.NZ],
    wo_b: pl.Tensor[[O_GROUPS, D, O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    attn_out: pl.Tensor[[T_DYN, D], pl.BF16],
    o_proj_weight_dep: pl.Scalar[pl.TASK_ID],
):
    """Build and project consecutive dense token pairs."""
    completion = pl.array.create(1, pl.TASK_ID)
    for pair_base in pl.range(0, active_rows, PROJECTION_PAIR_TILE):
        pair_rows = pl.min(PROJECTION_PAIR_TILE, active_rows - pair_base)
        sparse_attn_project_pair(
            q, ori_kv, swa_indices, cmp_kv, cmp_block_table, local_request_ids, cmp_indices, valid_block_mask,
            attn_sink, pair_base, pair_rows, inverse_rope, inverse_swap_idx, inverse_ready,
            wo_a, wo_b, wo_b_scale, attn_out, o_proj_weight_dep, completion,
            TRACK_COMPLETION=False, PROJ_A_FENCE=False,
        )
    return attn_out


@pl.jit.inline
def sparse_attn_physical(
    q: pl.Tensor[[T_DYN, H, HEAD_DIM], pl.BF16],
    ori_kv: pl.Tensor[[ORI_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    swa_indices: pl.Tensor[[T_DYN, WIN], pl.INT32],
    cmp_kv: pl.Tensor[[CMP_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    cmp_block_table: pl.Tensor[[REQUESTS_DYN, CSA_COMPRESSED_PAGE_LIMIT], pl.INT32],
    local_request_ids: pl.Tensor[[T_DYN], pl.INT32],
    cmp_indices: pl.Tensor[[T_DYN, IDX_TOPK], pl.INT32],
    valid_block_mask: pl.Tensor[[T_DYN, VALID_BLOCK_MASK_COLS], pl.INT32],
    attn_sink: pl.Tensor[[H], pl.FP32],
    inverse_rope: pl.Tensor[[SPARSE_ROPE_ROWS, 2 * ROPE_DIM], pl.FP32],
    inverse_swap_idx: pl.Tensor[[HEAD_TILE, ROPE_DIM], pl.INT32],
    inverse_ready: pl.Scalar[pl.TASK_ID],
    wo_a: pl.Tensor[[O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16, pl.NZ],
    wo_b: pl.Tensor[[O_GROUPS, D, O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    attn_out: pl.Tensor[[T_DYN, D], pl.BF16],
    o_proj_weight_dep: pl.Scalar[pl.TASK_ID],
):
    """Run sparse attention over the full physical token dimension."""
    active_rows = pl.tensor.dim(q, 0)
    return sparse_attn_compute(
        q,
        ori_kv,
        swa_indices,
        cmp_kv,
        cmp_block_table,
        local_request_ids,
        cmp_indices,
        valid_block_mask,
        attn_sink,
        active_rows,
        inverse_rope, inverse_swap_idx, inverse_ready,
        wo_a,
        wo_b,
        wo_b_scale,
        attn_out,
        o_proj_weight_dep,
    )


@pl.jit
def prefill_sparse_attn_test(
    q: pl.Tensor[[T_DYN, H, HEAD_DIM], pl.BF16],
    ori_kv: pl.Tensor[[ORI_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    swa_indices: pl.Tensor[[T_DYN, WIN], pl.INT32],
    cmp_kv: pl.Tensor[[CMP_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    cmp_block_table: pl.Tensor[[REQUESTS_DYN, CSA_COMPRESSED_PAGE_LIMIT], pl.INT32],
    local_request_ids: pl.Tensor[[T_DYN], pl.INT32],
    cmp_indices: pl.Tensor[[T_DYN, IDX_TOPK], pl.INT32],
    valid_block_mask: pl.Tensor[[T_DYN, VALID_BLOCK_MASK_COLS], pl.INT32],
    attn_sink: pl.Tensor[[H], pl.FP32],
    freqs_cos: pl.Tensor[[T_DYN, ROPE_DIM], pl.BF16],
    freqs_sin: pl.Tensor[[T_DYN, ROPE_DIM], pl.BF16],
    wo_a: pl.Tensor[[O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b: pl.Tensor[[O_GROUPS, D, O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    attn_out: pl.Out[pl.Tensor[[T_DYN, D], pl.BF16]],
):
    ori_kv.bind_dynamic(0, ORI_BLOCK_NUM_DYN)
    cmp_kv.bind_dynamic(0, CMP_BLOCK_NUM_DYN)
    cmp_block_table.bind_dynamic(0, REQUESTS_DYN)
    q.bind_dynamic(0, T_DYN)
    swa_indices.bind_dynamic(0, T_DYN)
    cmp_indices.bind_dynamic(0, T_DYN)
    local_request_ids.bind_dynamic(0, T_DYN)
    valid_block_mask.bind_dynamic(0, T_DYN)
    freqs_cos.bind_dynamic(0, T_DYN)
    freqs_sin.bind_dynamic(0, T_DYN)
    attn_out.bind_dynamic(0, T_DYN)
    unpacked_weight_dep = pl.system.task_dummy(deps=[])
    wo_a_nz = pl.create_tensor([O_GROUPS, O_LORA, O_GROUP_IN], dtype=pl.BF16, layout=pl.NZ)
    o_proj_weight_dep = pack_o_proj_a_weights(wo_a, wo_a_nz, unpacked_weight_dep)
    inverse_rope, inverse_swap_idx, inverse_ready = prepare_sparse_attn_rope(
        freqs_cos, freqs_sin, pl.const(0, pl.INDEX), pl.tensor.dim(q, 0), pl.const(1, pl.INT32),
    )
    return sparse_attn_physical(
        q,
        ori_kv,
        swa_indices,
        cmp_kv,
        cmp_block_table,
        local_request_ids,
        cmp_indices,
        valid_block_mask,
        attn_sink,
        inverse_rope, inverse_swap_idx, inverse_ready,
        wo_a_nz,
        wo_b,
        wo_b_scale,
        attn_out,
        o_proj_weight_dep,
    )


def golden_prefill_sparse_attn(tensors):
    """Self-contained torch reference for the cache-first sparse-attn entry."""
    import torch

    q = tensors["q"].float()
    token_count = q.shape[0]
    ori_kv = tensors["ori_kv"].float()
    cmp_kv = tensors["cmp_kv"].float()
    cmp_storage_block_size = cmp_kv.shape[1]
    cmp_block_table = tensors["cmp_block_table"]
    local_request_ids = tensors["local_request_ids"]
    swa_indices = tensors["swa_indices"]
    cmp_indices = tensors["cmp_indices"]
    attn_sink = tensors["attn_sink"].float()
    cos = tensors["freqs_cos"].float()
    sin = tensors["freqs_sin"].float()
    wo_a = tensors["wo_a"].float()
    wo_b_i8 = tensors["wo_b"]
    wo_b_scale = tensors["wo_b_scale"].float()

    o = torch.zeros(token_count, H, HEAD_DIM)
    for t in range(token_count):
        request_id = int(local_request_ids[t].item())
        if request_id < 0:
            continue
        gathered = []
        for row_i in swa_indices[t].tolist():
            row = int(row_i)
            if row < 0:
                continue
            gathered.append(ori_kv.reshape(-1, HEAD_DIM)[row])
        for raw_i in cmp_indices[t].tolist():
            cmp_slot = int(raw_i)
            if cmp_slot < 0 or cmp_slot >= cmp_block_table.shape[1] * cmp_storage_block_size:
                continue
            block_id = int(cmp_block_table[request_id, cmp_slot // cmp_storage_block_size].item())
            intra = cmp_slot % cmp_storage_block_size
            if block_id >= 0:
                gathered.append(cmp_kv[block_id, intra, 0])

        if not gathered:
            continue
        kv_rows = torch.stack(gathered, dim=0)

        mi = None
        li = None
        oi = None
        for tile_start in range(0, kv_rows.shape[0], PREFILL_ATTN_TILE):
            kv_tile = kv_rows[tile_start : tile_start + PREFILL_ATTN_TILE]
            scores = (q[t] @ kv_tile.T) * SOFTMAX_SCALE
            cur_mi = scores.max(dim=-1, keepdim=True).values
            exp_scores = torch.exp(scores - cur_mi)
            cur_li = exp_scores.sum(dim=-1, keepdim=True)
            exp_scores_bf16 = exp_scores.to(torch.bfloat16)
            cur_oi = exp_scores_bf16.float() @ kv_tile.to(torch.bfloat16).float()
            if mi is None:
                mi = cur_mi
                li = cur_li
                oi = cur_oi
            else:
                mi_new = torch.maximum(mi, cur_mi)
                alpha = torch.exp(mi - mi_new)
                beta = torch.exp(cur_mi - mi_new)
                li = alpha * li + beta * cur_li
                oi = oi * alpha + cur_oi * beta
                mi = mi_new

        if mi is not None:
            denom = li + torch.exp(attn_sink.unsqueeze(-1) - mi)
            o[t] = oi / denom

    rope_pair = o[..., NOPE_DIM:].unflatten(-1, (-1, 2))
    rope_even = rope_pair[..., 0]
    rope_odd = rope_pair[..., 1]
    cos_half = cos[:, :ROPE_HALF].unsqueeze(1)
    sin_half = sin[:, :ROPE_HALF].unsqueeze(1)
    inv_even = (rope_even * cos_half + rope_odd * sin_half).to(torch.bfloat16).float()
    inv_odd = (rope_odd * cos_half - rope_even * sin_half).to(torch.bfloat16).float()
    o_rope = torch.stack([inv_even, inv_odd], dim=-1).flatten(-2)
    o = torch.cat([o[..., :NOPE_DIM], o_rope], dim=-1).to(torch.bfloat16)

    o_model = o.float().view(token_count, O_GROUPS, O_GROUP_IN)
    o_r = torch.einsum("tgd,grd->tgr", o_model, wo_a)  # [T, G, O_LORA]
    # Per-group INT8 activation quant: one amax per O_LORA group, not per full row. Each
    # group's INT32 partial is dequantized by its own per-row act scale -- the per-group
    # scale cannot factor out of the K-sum -- then the per-channel weight scale is applied.
    o_r_g = o_r.reshape(token_count, O_GROUPS, O_LORA)
    amax_g = o_r_g.abs().amax(dim=-1, keepdim=True).clamp_min(INT8_AMAX_EPS)  # [T, G, 1]
    scale_q_g = INT8_SCALE_MAX / amax_g
    o_r_i8_g = torch.round(o_r_g * scale_q_g).to(torch.int32).to(torch.float16).to(torch.int8)
    scale_dq_g = 1.0 / scale_q_g  # [T, G, 1]
    wo_b_g = wo_b_i8  # already [GROUPS, D, O_LORA]
    out = torch.zeros(token_count, D, dtype=torch.float32)
    for g in range(O_GROUPS):
        p_g = o_r_i8_g[:, g].to(torch.int32) @ wo_b_g[g].to(torch.int32).T  # [T, D]
        out = out + p_g.float() * scale_dq_g[:, g]  # per-row group scale
    out = out * wo_b_scale.unsqueeze(0)  # per-channel weight scale
    tensors["attn_out"][:] = out.to(torch.bfloat16)


def get_prefill_cmp_valid(compress_ratio: int, token_count: int) -> int:
    """Map standalone ratio modes to visible compressed-cache length."""
    if compress_ratio == 0:
        return 0
    if compress_ratio in (4, 128):
        return min(IDX_TOPK, token_count // compress_ratio, CSA_COMPRESSED_PAGE_LIMIT * BLOCK_SIZE)
    raise ValueError(
        f"Unsupported compress_ratio={compress_ratio}; expected one of {SUPPORTED_COMPRESS_RATIOS}"
    )


def build_tensor_specs(
    compress_ratio: int = DEFAULT_COMPRESS_RATIO,
    token_count: int = T,
    ori_block_num: int = ORI_BLOCK_NUM,
    cmp_block_num: int = CMP_BLOCK_NUM,
    *,
    check_cmp_upper_bound: bool = False,
):
    import torch
    from golden import TensorSpec
    from utils import quant_w_per_channel, token_local_rope

    if not 0 < token_count <= MAX_SEQ_LEN:
        raise ValueError(f"token_count must be in [1, {MAX_SEQ_LEN}], got {token_count}")
    if ori_block_num <= 0 or cmp_block_num <= 0:
        raise ValueError("dynamic cache block counts must be positive")
    cmp_valid = get_prefill_cmp_valid(compress_ratio, token_count)
    rope_positions = torch.arange(token_count, dtype=torch.int32)
    shared_rope_cos, shared_rope_sin = token_local_rope(
        M, compress_ratio, rope_positions,
        max_seq_len=MAX_SEQ_LEN, dtype=torch.bfloat16,
    )

    def init_q():
        return ((torch.rand(token_count, H, HEAD_DIM) - 0.5) * 0.05).to(torch.bfloat16)

    def init_ori_kv():
        return ((torch.rand(ori_block_num, BLOCK_SIZE, 1, HEAD_DIM) - 0.5) * 0.05).to(torch.bfloat16)

    def init_cmp_kv():
        return ((torch.rand(cmp_block_num, BLOCK_SIZE, 1, HEAD_DIM) - 0.5) * 0.05).to(torch.bfloat16)

    def init_cmp_block_table():
        table = torch.zeros(1, CSA_COMPRESSED_PAGE_LIMIT, dtype=torch.int32)
        for blk in range(CSA_COMPRESSED_PAGE_LIMIT):
            table[0, blk] = blk % cmp_block_num
        return table

    def init_local_request_ids():
        return torch.zeros(token_count, dtype=torch.int32)

    def init_swa_indices():
        idx = torch.full((token_count, WIN), -1, dtype=torch.int32)
        for t in range(token_count):
            window_start = max(0, t - WIN + 1)
            window = torch.arange(window_start, t + 1, dtype=torch.int32)
            idx[t, : window.numel()] = window
        return idx

    def init_cmp_indices():
        idx = torch.full((token_count, IDX_TOPK), -1, dtype=torch.int32)
        if compress_ratio:
            for t in range(token_count):
                comp_count = min(cmp_valid, (t + 1) // compress_ratio, IDX_TOPK)
                if comp_count > 0:
                    idx[t, :comp_count] = torch.arange(comp_count, dtype=torch.int32)
        if check_cmp_upper_bound and cmp_valid > 0:
            idx[-1, 0] = CSA_COMPRESSED_PAGE_LIMIT * BLOCK_SIZE
        return idx

    def init_valid_block_mask():
        """Flag sparse blocks holding at least one valid index, as the real callers do."""
        mask = torch.zeros(token_count, VALID_BLOCK_MASK_COLS, dtype=torch.int32)
        swa = init_swa_indices()
        cmp = init_cmp_indices()
        for t in range(token_count):
            for sb in range(PREFILL_ATTN_BLOCKS):
                for ki in range(PREFILL_ATTN_TILE):
                    k = sb * PREFILL_ATTN_TILE + ki
                    if k >= SPARSE_BIAS_COLS:
                        continue
                    if k < WIN:
                        raw = int(swa[t, k])
                    elif k - WIN < SPARSE_CMP_BIAS_COLS:
                        raw = int(cmp[t, k - WIN])
                    else:
                        continue
                    if raw >= 0:
                        mask[t, sb] = 1
                        break
        return mask

    def init_attn_sink():
        return torch.zeros(H)

    def init_freqs_cos():
        return shared_rope_cos.clone()

    def init_freqs_sin():
        return shared_rope_sin.clone()

    def init_wo_a():
        return ((torch.rand(O_GROUPS, O_LORA, O_GROUP_IN) - 0.5) * O_GROUP_IN**-0.5).to(torch.bfloat16)

    def init_wo_b():
        return ((torch.rand(D, O_GROUPS * O_LORA) - 0.5) * (O_GROUPS * O_LORA) ** -0.5).to(torch.bfloat16)

    wo_b_i8, wo_b_scale = quant_w_per_channel(init_wo_b())
    # wo_b's group axis matches wo_a's own [GROUPS, ...] convention: fold the
    # flat [D, GROUPS*O_LORA] quant result into [GROUPS, D, O_LORA].
    wo_b_i8_groups = wo_b_i8.reshape(D, O_GROUPS, O_LORA).permute(1, 0, 2).contiguous()

    return [
        TensorSpec("q", [token_count, H, HEAD_DIM], torch.bfloat16, init_value=init_q),
        TensorSpec(
            "ori_kv", [ori_block_num, BLOCK_SIZE, 1, HEAD_DIM], torch.bfloat16, init_value=init_ori_kv
        ),
        TensorSpec("swa_indices", [token_count, WIN], torch.int32, init_value=init_swa_indices),
        TensorSpec(
            "cmp_kv", [cmp_block_num, BLOCK_SIZE, 1, HEAD_DIM], torch.bfloat16, init_value=init_cmp_kv
        ),
        TensorSpec("cmp_block_table", [1, CSA_COMPRESSED_PAGE_LIMIT], torch.int32, init_value=init_cmp_block_table),
        TensorSpec("local_request_ids", [token_count], torch.int32, init_value=init_local_request_ids),
        TensorSpec("cmp_indices", [token_count, IDX_TOPK], torch.int32, init_value=init_cmp_indices),
        TensorSpec(
            "valid_block_mask",
            [token_count, VALID_BLOCK_MASK_COLS],
            torch.int32,
            init_value=init_valid_block_mask,
        ),
        TensorSpec("attn_sink", [H], torch.float32, init_value=init_attn_sink),
        TensorSpec("freqs_cos", [token_count, ROPE_DIM], torch.bfloat16, init_value=init_freqs_cos),
        TensorSpec("freqs_sin", [token_count, ROPE_DIM], torch.bfloat16, init_value=init_freqs_sin),
        TensorSpec("wo_a", [O_GROUPS, O_LORA, O_GROUP_IN], torch.bfloat16, init_value=init_wo_a),
        TensorSpec("wo_b", [O_GROUPS, D, O_LORA], torch.int8, init_value=lambda: wo_b_i8_groups),
        TensorSpec("wo_b_scale", [D], torch.float32, init_value=lambda: wo_b_scale),
        TensorSpec("attn_out", [token_count, D], torch.bfloat16),
    ]


if __name__ == "__main__":
    import argparse
    from golden import ratio_allclose, run

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a2a3", "a5"], default="a2a3")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--compile-only", action="store_true", default=False)
    ratio_choices = list(SUPPORTED_COMPRESS_RATIOS)
    parser.add_argument("--compress-ratio", type=int, default=DEFAULT_COMPRESS_RATIO, choices=ratio_choices)
    parser.add_argument(
        "--tokens", type=int, default=None, help=f"Physical token rows, up to {MAX_SEQ_LEN}."
    )
    parser.add_argument("--ori-block-num", type=int, default=ORI_BLOCK_NUM)
    parser.add_argument("--cmp-block-num", type=int, default=CMP_BLOCK_NUM)
    parser.add_argument("--enable-chip-swimlane", type=int, nargs="?", const=1, default=0, choices=range(5))
    parser.add_argument("--enable-pmu", nargs="?", const=2, default=0, type=int, choices=[0, 1, 2, 4])
    parser.add_argument("--enable-scope-stats", action="store_true", default=False)
    parser.add_argument("--save-data", action="store_true", help="Save inputs and golden outputs for replay.")
    parser.add_argument("--golden-data", type=str, default=None)
    parser.add_argument("--dump-passes", action="store_true", default=False)
    args = parser.parse_args()

    compare = ratio_allclose(atol=1e-4, rtol=1.0 / 128)

    def compare_attn_out(actual, expected, **kwargs):
        valid, detail = compare(actual, expected, **kwargs)
        if valid and actual.shape[0] > T_PAD:
            return compare(actual[T_PAD:T_PAD + 1], expected[T_PAD:T_PAD + 1], **kwargs)
        return valid, detail

    token_counts = [T if args.tokens is None else args.tokens]
    if args.tokens is None and not (args.save_data or args.golden_data):
        token_counts.append(T_PAD + 1)
    for token_count in token_counts:
        specs = build_tensor_specs(
            args.compress_ratio, token_count, args.ori_block_num, args.cmp_block_num,
            check_cmp_upper_bound=args.tokens is None and token_count == T_PAD + 1,
        )
        result = run(
            fn=prefill_sparse_attn_test,
            specs=specs,
            golden_fn=golden_prefill_sparse_attn,
            save_data=args.save_data,
            golden_data=args.golden_data,
            config=dict(
                dump_passes=args.dump_passes,
                backend_type=args.backend_type,
                execution_mode=args.execution_mode,
                device_id=args.device,
                enable_chip_swimlane=args.enable_chip_swimlane,
                enable_pmu=args.enable_pmu,
                enable_scope_stats=args.enable_scope_stats,
                ring_heap=PREFILL_RING_HEAP,
            ),
            rtol=1e-3,
            atol=1e-3,
            compile_only=args.compile_only,
            compare_fn={"attn_out": compare_attn_out},
        )
        if not result.passed:
            if result.error:
                print(result.error)
            raise SystemExit(1)
