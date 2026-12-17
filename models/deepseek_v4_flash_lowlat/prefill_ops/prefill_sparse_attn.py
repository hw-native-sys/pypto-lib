# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# devices: 1
"""DeepSeek-V4 token-major prefill sparse attention with grouped output projection."""


import pypto.language as pl
import pypto.language.distributed as pld
from causal_cache_ready import CAUSAL_READY, CAUSAL_BLOCKS_DYN, CAUSAL_FAMILIES, CAUSAL_REQUIRED_COLS, CAUSAL_QUERY_TILE, causal_query_ready
from echo_prefetch import ECHO_DIAGNOSTICS

from config import (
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
from models.deepseek_v4_flash_lowlat.config import _parse_int_argv

# Longest sequence the model config admits; the host-side bound on token_count.
MAX_SEQ_LEN = M.max_position_embeddings

PREFILL_OPROJ_A_BATCHED = _parse_int_argv("--prefill-oproj-a-batched", 0)
if PREFILL_OPROJ_A_BATCHED not in (0, 1):
    raise ValueError("Prefill O-projection A batching must be zero or one")

PREFILL_OPROJ_B_BATCHED = _parse_int_argv("--prefill-oproj-b-batched", 0)
if PREFILL_OPROJ_B_BATCHED not in (0, 1):
    raise ValueError("Prefill O-projection B batching must be zero or one")

# Sparse attention's internal physical-row geometry and runtime workspace.
PREFILL_DENSE_TILE = 512
PREFILL_QUERY_TILE = 128
# Records what this kernel needs, NOT what it gets: a single-chip leaf has no
# ring knob, so the run takes the 256 MiB compile default.
PREFILL_RING_HEAP = (1024 * 1024 * 1024,) * 4

# Dynamic shape variables.
T_DYN = pl.dynamic("PREFILL_ATTN_T_DYN")
ORI_BLOCK_NUM_DYN = pl.dynamic("PREFILL_ORI_BLOCK_NUM_DYN")
CMP_BLOCK_NUM_DYN = pl.dynamic("PREFILL_CMP_BLOCK_NUM_DYN")

# model config
B = PREFILL_BATCH
S = PREFILL_SEQ
T = B * S
T_PAD = PREFILL_DENSE_TILE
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
O_GROUP_IN = HEADS_PER_GROUP * HEAD_DIM
SUPPORTED_COMPRESS_RATIOS = (0, 4, 128)
DEFAULT_COMPRESS_RATIO = 4
HCA_COMPRESS_RATIO = 128

# paged KV cache
PREFILL_SPARSE_TOPK = WIN + IDX_TOPK
ORI_BLOCK_NUM = KV_ORI_BLOCK_NUM
CMP_MAX_BLOCKS = (MAX_SEQ_LEN // DEFAULT_COMPRESS_RATIO + BLOCK_SIZE - 1) // BLOCK_SIZE
CMP_BLOCK_NUM = CMP_MAX_BLOCKS

# tiling
HEAD_TILE = 16  # storage / merge head-tile
QK_M_TILE = 32  # head rows cube-batched per QK/PV matmul
NUM_QK_CORES = 24
QK_PRE_LAUNCH = 2
QK_TRANSFER_SLOTS = QK_PRE_LAUNCH + 1
QK_SCORE_READY_EVENT = 0
QK_PROB_READY_EVENT = 1
QK_PV_READY_EVENT = 2
GATHER_TOKEN_TILE = 8
SPARSE_OPT_GATHER_ROW_TILE = 32
SPARSE_OPT_CMP_GATHER_ROW_TILE = 16
SPARSE_OPT_CMP_GATHER_TOKEN_TILE = 32
BIAS_TOKEN_TILE = 16
QUANT_TOKEN_TILE = 8
O_PROJ_PAD_ROWS = 256  # internal physical-tail alignment across Cube, quant and epilogue
ROPE_TILE = 16
ROPE_INTERLEAVE_TILE = 2 * ROPE_TILE
A_K_TILE = 256  # proj_a cube K frag
B_K_TILE = 256  # proj_b_mm cube K frag
QUANT_TILE = 512  # quant column tile over O_LORA
PROJ_A_MM_N_TILE = 128  # proj_a cube N frag
PROJ_B_MM_N_TILE = 256  # proj_b_mm cube N frag; Acc = PROJ_B_ROW_TILE*N*4 sits on the a2a3 L0C wall
PROJ_B_D_TILE = 512  # proj_b_mm D slab per task; its N frags loop inside the task
PROJ_B_ACT_N_TILE = 512  # proj_b_act vector N frag
QUANT_CHUNKS = 4  # quant dispatch width per group
PROJ_B_ACT_T_TILE = 16  # proj_b_act inner token tile for the O_GROUPS-way INT32->FP32 accumulate
PROJ_B_ACT_TASK_T_TILE = 32  # proj_b_act token block per task
ROPE_CS_T_TILE = 8  # rope cos/sin row block
# proj_a / proj_b cube M. Bounded by the 128 KiB L0C Acc (ROW_TILE*N_TILE*4) and by
# T_PAD: a taller row tile reads into the next group's slab and writes past the end
# of the row-indexed scratch.
PROJ_A_ROW_TILE = min(128, T_PAD)
PROJ_B_ROW_TILE = min(128, T_PAD)
# Task-array fan-outs; named because a deps= list comprehension cannot be hoisted
# out of the call (the tracer rejects a bare ListComp statement).
PA_NFRAGS = O_LORA // PROJ_A_MM_N_TILE
PA_JOIN_SIZE = 1 if PREFILL_OPROJ_A_BATCHED else PA_NFRAGS
PB_DSLABS = D // PROJ_B_D_TILE
PB_JOIN_SIZE = 1 if PREFILL_OPROJ_B_BATCHED else PB_DSLABS * O_GROUPS
PREFILL_ATTN_TILE = 128  # sparse-K rows per compile-time block
PREFILL_ATTN_BLOCKS = (PREFILL_SPARSE_TOPK + PREFILL_ATTN_TILE - 1) // PREFILL_ATTN_TILE
PREFILL_SPARSE_PAD = PREFILL_ATTN_BLOCKS * PREFILL_ATTN_TILE
PREFILL_QUERY_BLOCKS = T_PAD // PREFILL_QUERY_TILE
PREFILL_QUERY_STATS_ROWS = PREFILL_QUERY_TILE * H
MASK_ALIGN_ELEMS = 32 // 4
VALID_BLOCK_MASK_COLS = ((PREFILL_ATTN_BLOCKS + MASK_ALIGN_ELEMS - 1) // MASK_ALIGN_ELEMS) * MASK_ALIGN_ELEMS
# Padded sparse-window columns carrying real metadata entries.
SPARSE_BIAS_COLS = min(TOPK, PREFILL_SPARSE_PAD)
SPARSE_CMP_BIAS_COLS = max(0, SPARSE_BIAS_COLS - WIN)

# HCA streaming tiling.
HCA_ATTN_TILE = 128
HCA_CMP_PAGES_PER_WORK = HCA_ATTN_TILE // HCA_CMP_STORAGE_BLOCK_SIZE
HCA_CMP_MAX_BLOCKS = (MAX_SEQ_LEN // HCA_COMPRESS_RATIO + HCA_CMP_STORAGE_BLOCK_SIZE - 1) // HCA_CMP_STORAGE_BLOCK_SIZE
HCA_CMP_WORK_COUNT = (HCA_CMP_MAX_BLOCKS + HCA_CMP_PAGES_PER_WORK - 1) // HCA_CMP_PAGES_PER_WORK
HCA_CMP_PAD_ROWS = HCA_CMP_WORK_COUNT * HCA_ATTN_TILE
HCA_WORK_VALID_STRIDE = 16  # one 64-byte cache line per INT32 writer
HCA_QUERY_TILE = 64
HCA_GATHER_TOKEN_TILE = 2
HCA_QUERY_STATS_ROWS = HCA_QUERY_TILE * H
HCA_QK_CORES = HCA_QUERY_TILE * (H // QK_M_TILE)

assert WIN == PREFILL_ATTN_TILE, (
    f"Sparse prefill expects WIN ({WIN}) == PREFILL_ATTN_TILE ({PREFILL_ATTN_TILE})"
)
assert O_PROJ_PAD_ROWS % PROJ_A_ROW_TILE == 0
assert O_PROJ_PAD_ROWS % PROJ_B_ROW_TILE == 0
assert O_PROJ_PAD_ROWS % QUANT_TOKEN_TILE == 0
assert O_PROJ_PAD_ROWS % PROJ_B_ACT_TASK_T_TILE == 0

@pl.jit.inline(auto_scope=False)
def _prepare_sparse_attn_rope(
    freqs_cos: pl.Tensor[[T_DYN, ROPE_DIM], pl.BF16],
    freqs_sin: pl.Tensor[[T_DYN, ROPE_DIM], pl.BF16],
    rope_cos_il: pl.Tensor[[T_PAD, ROPE_DIM], pl.FP32],
    rope_sin_signed: pl.Tensor[[T_PAD, ROPE_DIM], pl.FP32],
    rope_swap_idx: pl.Tensor[[HEAD_TILE, ROPE_DIM], pl.INT32],
    tile_base: pl.Scalar[pl.INDEX],
    tile_rows: pl.Scalar[pl.INDEX],
    input_ready_dep: pl.Scalar[pl.TASK_ID],
) -> pl.Scalar[pl.TASK_ID]:
    """Build one dense tile of inverse-RoPE tables."""
    rope_cs_blocks = (tile_rows + ROPE_CS_T_TILE - 1) // ROPE_CS_T_TILE
    with pl.spmd(ROPE_HALF // ROPE_TILE, name_hint="rope_cs", deps=[input_ready_dep]) as rope_cs_tid:
        cp = pl.tile.get_block_idx()
        cp_r0 = cp * ROPE_TILE
        cp_c0 = 2 * cp_r0

        swap_ones = pl.full([HEAD_TILE, ROPE_DIM], dtype=pl.FP32, value=1.0)
        swap_ramp = pl.cast(pl.arange(0, [1, ROPE_DIM], dtype=pl.INT32), target_type=pl.FP32)
        swap_col = pl.col_expand_mul(swap_ones, swap_ramp)
        swap_dup_i32 = pl.cast(pl.mul(swap_col, 0.5), target_type=pl.INT32, mode="trunc")
        swap_dup_f = pl.cast(swap_dup_i32, target_type=pl.FP32)
        swap_lane = pl.sub(swap_col, pl.mul(swap_dup_f, 2.0))  # j%2
        swap_pair_f = pl.sub(pl.add(swap_col, 1.0), pl.mul(swap_lane, 2.0))  # j^1
        swap_idx = pl.cast(swap_pair_f, target_type=pl.INT32)
        rope_swap_idx[:, cp_c0 : cp_c0 + ROPE_INTERLEAVE_TILE] = swap_idx[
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
        for cs_rb in pl.range(rope_cs_blocks):
            cs_local_t0 = cs_rb * ROPE_CS_T_TILE
            cs_t0 = tile_base + cs_local_t0
            cs_rows = pl.min(ROPE_CS_T_TILE, tile_rows - cs_local_t0)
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
            rope_cos_il[
                cs_local_t0 : cs_local_t0 + ROPE_CS_T_TILE,
                cp_c0 : cp_c0 + ROPE_INTERLEAVE_TILE,
            ] = cs_cos_il
            rope_sin_signed[
                cs_local_t0 : cs_local_t0 + ROPE_CS_T_TILE,
                cp_c0 : cp_c0 + ROPE_INTERLEAVE_TILE,
            ] = cs_sin_signed
    return rope_cs_tid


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
    o_packed_heads: pl.Tensor[[O_GROUPS * T_PAD * HEADS_PER_GROUP, HEAD_DIM], pl.BF16],
    raw_kv: pl.Tensor[[HCA_QUERY_TILE * WIN, HEAD_DIM], pl.BF16],
    raw_valid: pl.Tensor[[HCA_QUERY_TILE, WIN], pl.FP32],
    stream_state_m: pl.Tensor[[HCA_QUERY_TILE * H, 1], pl.FP32],
    stream_state_l: pl.Tensor[[HCA_QUERY_TILE * H, 1], pl.FP32],
    stream_heads: pl.Tensor[[HCA_QUERY_TILE * H, HEAD_DIM], pl.FP32],
    cmp_partial_m: pl.Tensor[[HCA_QUERY_STATS_ROWS, 1], pl.FP32],
    cmp_partial_l: pl.Tensor[[HCA_QUERY_STATS_ROWS, 1], pl.FP32],
    cmp_partial_o: pl.Tensor[[HCA_QUERY_STATS_ROWS, HEAD_DIM], pl.FP32],
    rope_cos_il: pl.Tensor[[T_PAD, ROPE_DIM], pl.FP32],
    rope_sin_signed: pl.Tensor[[T_PAD, ROPE_DIM], pl.FP32],
    wave_completion: pl.Array[1, pl.TASK_ID],
    request_offset: pl.Scalar[pl.INDEX],
    tile_base: pl.Scalar[pl.INDEX],
    dense_query_base: pl.Scalar[pl.INDEX],
):
    """Run one bounded query wave against the raw window and all HCA pages."""
    t_dim = pl.tensor.dim(q, 0)
    ori_block_num = pl.tensor.dim(ori_kv, 0)
    ori_cache_rows = ori_block_num * BLOCK_SIZE
    ori_kv_flat = pl.reshape(ori_kv, [ori_cache_rows, HEAD_DIM])
    query_base = request_offset + tile_base + dense_query_base
    request_end = request_offset + active_rows

    causal_raw_gather_tid_choices = pl.array.create(1, pl.TASK_ID)
    if CAUSAL_READY:
        if False:
            causal_specialize_prefill_hca_stream_raw_gather_raw_kv = pl.create_tensor([HCA_QUERY_TILE * WIN, HEAD_DIM], dtype=pl.BF16)
            causal_specialize_prefill_hca_stream_raw_gather_raw_valid = pl.create_tensor([HCA_QUERY_TILE, WIN], dtype=pl.FP32)
            _causal_reader_prefill_hca_stream_raw_gather(ori_kv_flat, query_base, request_end, swa_indices, causal_specialize_prefill_hca_stream_raw_gather_raw_kv, causal_specialize_prefill_hca_stream_raw_gather_raw_valid)
        (raw_kv, raw_valid), raw_gather_tid_causal = pl.spmd_submit(
            self._causal_reader_prefill_hca_stream_raw_gather,  # noqa: F821 - materialized by @pl.jit
            pl.no_dep(ori_kv_flat), query_base, request_end, swa_indices, raw_kv, raw_valid,
            core_num=HCA_QUERY_TILE // HCA_GATHER_TOKEN_TILE, deps=[wave_completion[0]],
        )
        causal_raw_gather_tid_choices[0] = raw_gather_tid_causal
    else:
        with pl.spmd(
            HCA_QUERY_TILE // HCA_GATHER_TOKEN_TILE,
            name_hint="prefill_hca_stream_raw_gather", deps=[wave_completion[0]],
        ) as raw_gather_tid_global:
            with pl.at(level=pl.Level.CORE_GROUP):
                _causal_prefill_hca_stream_raw_gather_body(ori_kv_flat, query_base, raw_kv, raw_valid, request_end, swa_indices)
        causal_raw_gather_tid_choices[0] = raw_gather_tid_global
    raw_gather_tid = causal_raw_gather_tid_choices[0]

    # Raw-window online-softmax state.
    q_rows = t_dim * H
    q_flat = pl.reshape(q, [q_rows, HEAD_DIM])
    raw_transfer_rows = HCA_QUERY_TILE * QK_TRANSFER_SLOTS * H
    raw_score_transfer = pl.create_tensor([raw_transfer_rows, HCA_ATTN_TILE], dtype=pl.FP32)
    raw_probability_transfer = pl.create_tensor([raw_transfer_rows, HCA_ATTN_TILE], dtype=pl.BF16)
    raw_ffts_workspace = pl.create_tensor([256], dtype=pl.INT64)

    with pl.spmd(HCA_QUERY_TILE, name_hint="prefill_hca_stream_raw_qk_pv", deps=[raw_gather_tid], allow_early_resolve=True) as raw_heads_tid:
        raw_qk_task = pl.tile.get_block_idx()
        pl.system.set_ffts(raw_ffts_workspace)
        raw_qk_count = pl.max((pl.min(HCA_QUERY_TILE, pl.max(request_end - query_base, 0)) - raw_qk_task + HCA_QUERY_TILE - 1) // HCA_QUERY_TILE, 0)
        for raw_qk_tick in pl.range(raw_qk_count + QK_PRE_LAUNCH):
            if raw_qk_tick < raw_qk_count:
                raw_qk_t = raw_qk_task + raw_qk_tick * HCA_QUERY_TILE
                raw_qk_slot = raw_qk_task * QK_TRANSFER_SLOTS + raw_qk_tick % QK_TRANSFER_SLOTS
                raw_qk_row = raw_qk_slot * H
                raw_qk_base = raw_qk_t * WIN
                raw_qk_q = pl.load(q_flat, [(query_base + raw_qk_t) * H, 0], [H, HEAD_DIM], target_memory=pl.MemorySpace.Mat)
                raw_qk_kv = pl.load(raw_kv, [raw_qk_base, 0], [HCA_ATTN_TILE, HEAD_DIM], target_memory=pl.MemorySpace.Mat)
                raw_qk_scores = pl.matmul(raw_qk_q, pl.tile.transpose_view(raw_qk_kv), out_dtype=pl.FP32)
                pl.store(raw_qk_scores, [raw_qk_row, 0], raw_score_transfer)
                pl.system.sync_set(QK_SCORE_READY_EVENT, pipe=pl.PipeType.FIX, ffts_mode=2, core_type=pl.KernelType.AIC)
            if raw_qk_tick >= QK_PRE_LAUNCH:
                raw_pv_item = raw_qk_tick - QK_PRE_LAUNCH
                raw_pv_t = raw_qk_task + raw_pv_item * HCA_QUERY_TILE
                raw_pv_slot = raw_qk_task * QK_TRANSFER_SLOTS + raw_pv_item % QK_TRANSFER_SLOTS
                raw_pv_base = raw_pv_t * WIN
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
                raw_qk_t = raw_qk_task + raw_qk_item * HCA_QUERY_TILE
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

    # Keep compressed block accumulation in the QK/PV task.
    attn_sink_col = pl.reshape(attn_sink, [H, 1])
    transfer_slots = HCA_QK_CORES * QK_TRANSFER_SLOTS
    transfer_heads = transfer_slots * QK_M_TILE
    score_transfer = pl.create_tensor([transfer_heads, HCA_ATTN_TILE], dtype=pl.FP32)
    probability_transfer = pl.create_tensor([transfer_heads, HCA_ATTN_TILE], dtype=pl.BF16)
    pv_transfer = pl.create_tensor([transfer_heads, HEAD_DIM], dtype=pl.FP32)
    mi_transfer = pl.create_tensor([transfer_heads, 1], dtype=pl.FP32)
    li_transfer = pl.create_tensor([transfer_heads, 1], dtype=pl.FP32)
    ffts_workspace = pl.create_tensor([256], dtype=pl.INT64)
    with pl.spmd(HCA_QK_CORES, name_hint="prefill_hca_stream_cmp_qk_pv", deps=[wave_completion[0]], allow_early_resolve=True) as cmp_qk_tid:
        qk_core = pl.tile.get_block_idx()
        pl.system.set_ffts(ffts_workspace)
        qk_local_t = qk_core // (H // QK_M_TILE)
        qk_head_base = (qk_core % (H // QK_M_TILE)) * QK_M_TILE
        qk_t = query_base + qk_local_t
        if qk_t < request_end:
            qk_position = pl.max(pl.read(position_ids, [qk_t]), -1)
            qk_rows = pl.min(HCA_CMP_MAX_BLOCKS * HCA_CMP_STORAGE_BLOCK_SIZE, (qk_position + 1) // HCA_COMPRESS_RATIO)
            qk_blocks = (qk_rows + HCA_ATTN_TILE - 1) // HCA_ATTN_TILE
            qk_q = pl.load(
                q_flat, [qk_t * H + qk_head_base, 0], [QK_M_TILE, HEAD_DIM], target_memory=pl.MemorySpace.Mat,
            )
            for qk_tick in pl.range(qk_blocks + QK_PRE_LAUNCH):
                if qk_tick < qk_blocks:
                    qk_sb = qk_tick
                    if pl.read(cmp_work_valid, [qk_sb, 0]) > 0:
                        qk_slot = qk_core * QK_TRANSFER_SLOTS + qk_sb % QK_TRANSFER_SLOTS
                        qk_kv_row = qk_sb * HCA_ATTN_TILE
                        qk_transfer_row = qk_slot * QK_M_TILE
                        qk_kv = pl.load(
                            cmp_work_kv, [qk_kv_row, 0], [HCA_ATTN_TILE, HEAD_DIM],
                            target_memory=pl.MemorySpace.Mat,
                        )
                        qk_scores = pl.matmul(qk_q, pl.tile.transpose_view(qk_kv), out_dtype=pl.FP32)
                        pl.store(qk_scores, [qk_transfer_row, 0], score_transfer)
                        pl.system.sync_set(
                            QK_SCORE_READY_EVENT, pipe=pl.PipeType.FIX,
                            ffts_mode=2, core_type=pl.KernelType.AIC,
                        )
                if qk_tick >= QK_PRE_LAUNCH:
                    pv_sb = qk_tick - QK_PRE_LAUNCH
                    if pl.read(cmp_work_valid, [pv_sb, 0]) > 0:
                        pv_slot = qk_core * QK_TRANSFER_SLOTS + pv_sb % QK_TRANSFER_SLOTS
                        pv_kv_row = pv_sb * HCA_ATTN_TILE
                        pv_transfer_row = pv_slot * QK_M_TILE
                        pl.system.sync_wait(QK_PROB_READY_EVENT, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
                        pv_probability = pl.load(
                            probability_transfer, [pv_transfer_row, 0], [QK_M_TILE, HCA_ATTN_TILE],
                            target_memory=pl.MemorySpace.Mat,
                        )
                        pv_kv = pl.load(
                            cmp_work_kv, [pv_kv_row, 0], [HCA_ATTN_TILE, HEAD_DIM],
                            target_memory=pl.MemorySpace.Mat,
                        )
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
                            qk_scaled = pl.mul(qk_scores_half, SOFTMAX_SCALE)
                            qk_valid_rows = pl.min(HCA_ATTN_TILE, qk_rows - qk_sb * HCA_ATTN_TILE)
                            qk_valid_scores = pl.set_validshape(qk_scaled, QK_M_TILE // 2, qk_valid_rows)
                            qk_masked = pl.fillpad(qk_valid_scores, pad_value=pl.PadValue.min)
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
                qk_output_row = qk_local_t * H + qk_head_base + qk_lane_head
                pl.store(running_m, [qk_output_row, 0], cmp_partial_m)
                pl.store(running_l, [qk_output_row, 0], cmp_partial_l)
                pl.store(running_left, [qk_output_row, 0], cmp_partial_o)
                pl.store(running_right, [qk_output_row, HEAD_DIM // 2], cmp_partial_o)

    # Raw/compressed online-softmax merge and inverse RoPE.
    with pl.spmd(
        HCA_QUERY_TILE * (H // HEAD_TILE),
        name_hint="prefill_hca_stream_merge_rope_pack", deps=[raw_heads_tid, cmp_qk_tid],
    ) as merge_tid:
        merge_item = pl.tile.get_block_idx()
        merge_local_t = merge_item // (H // HEAD_TILE)
        merge_h_idx = merge_item - merge_local_t * (H // HEAD_TILE)
        merge_t = query_base + merge_local_t
        if merge_t < request_end:
            merge_h0 = merge_h_idx * HEAD_TILE
            merge_stream_row = merge_local_t * H + merge_h0
            merge_m = stream_state_m[merge_stream_row : merge_stream_row + HEAD_TILE, 0:1]
            merge_l = stream_state_l[merge_stream_row : merge_stream_row + HEAD_TILE, 0:1]
            merge_o = stream_heads[merge_stream_row : merge_stream_row + HEAD_TILE, 0:HEAD_DIM]
            merge_cmp_m = cmp_partial_m[merge_stream_row : merge_stream_row + HEAD_TILE, 0:1]
            merge_cmp_l = cmp_partial_l[merge_stream_row : merge_stream_row + HEAD_TILE, 0:1]
            merge_cmp_o = cmp_partial_o[merge_stream_row : merge_stream_row + HEAD_TILE, 0:HEAD_DIM]
            merge_m_new = pl.maximum(merge_m, merge_cmp_m)
            merge_alpha = pl.exp(pl.sub(merge_m, merge_m_new))
            merge_beta = pl.exp(pl.sub(merge_cmp_m, merge_m_new))
            merge_raw_l = pl.mul(merge_alpha, merge_l)
            merge_cmp_l = pl.mul(merge_beta, merge_cmp_l)
            merge_l = pl.add(merge_raw_l, merge_cmp_l)
            merge_raw_o = pl.row_expand_mul(merge_o, merge_alpha)
            merge_cmp_o = pl.row_expand_mul(merge_cmp_o, merge_beta)
            merge_o = pl.add(merge_raw_o, merge_cmp_o)
            merge_m = merge_m_new

            merge_sink = attn_sink_col[merge_h0 : merge_h0 + HEAD_TILE, 0:1]
            merge_sink_tile = pl.add(pl.sub(merge_m, merge_m), merge_sink)
            merge_sink_exp = pl.exp(pl.sub(merge_sink_tile, merge_m))
            merge_denom = pl.add(merge_l, merge_sink_exp)
            merge_full = pl.row_expand_div(merge_o, merge_denom)
            merge_nope_bf16 = pl.cast(merge_full[:, 0:NOPE_DIM], target_type=pl.BF16, mode="rint")

            merge_dense_t = dense_query_base + merge_local_t
            merge_rope = merge_full[:, NOPE_DIM:HEAD_DIM]
            merge_even = pl.gather(merge_rope, mask_pattern=pl.tile.MaskPattern.P0101)
            merge_odd = pl.gather(merge_rope, mask_pattern=pl.tile.MaskPattern.P1010)
            merge_swapped = pl.full([HEAD_TILE, ROPE_DIM], dtype=pl.FP32, value=0.0)
            merge_swapped = pl.tensor.scatter(merge_odd, mask_pattern=pl.tile.MaskPattern.P0101, dst=merge_swapped)
            merge_swapped = pl.tensor.scatter(merge_even, mask_pattern=pl.tile.MaskPattern.P1010, dst=merge_swapped)
            merge_cos = rope_cos_il[merge_dense_t : merge_dense_t + 1, 0:ROPE_DIM]
            merge_sin = rope_sin_signed[merge_dense_t : merge_dense_t + 1, 0:ROPE_DIM]
            merge_main = pl.col_expand_mul(merge_rope, merge_cos)
            merge_swapped = pl.col_expand_mul(merge_swapped, merge_sin)
            merge_rot = pl.add(merge_main, merge_swapped)
            merge_rope_bf16 = pl.cast(merge_rot, target_type=pl.BF16, mode="rint")
            merge_group0 = merge_h0 // HEADS_PER_GROUP
            for merge_subgroup in pl.unroll(HEAD_TILE // HEADS_PER_GROUP):
                merge_src_h0 = merge_subgroup * HEADS_PER_GROUP
                merge_pack_row = (merge_group0 + merge_subgroup) * T_PAD + merge_dense_t
                merge_dst_head = merge_pack_row * HEADS_PER_GROUP
                merge_nope_tile = merge_nope_bf16[merge_src_h0 : merge_src_h0 + HEADS_PER_GROUP, 0:NOPE_DIM]
                merge_rope_tile = merge_rope_bf16[merge_src_h0 : merge_src_h0 + HEADS_PER_GROUP, 0:ROPE_DIM]
                o_packed_heads[merge_dst_head : merge_dst_head + HEADS_PER_GROUP, 0:NOPE_DIM] = merge_nope_tile
                o_packed_heads[merge_dst_head : merge_dst_head + HEADS_PER_GROUP, NOPE_DIM:HEAD_DIM] = merge_rope_tile

    wave_completion[0] = merge_tid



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
    freqs_cos: pl.Tensor[[T_DYN, ROPE_DIM], pl.BF16],
    freqs_sin: pl.Tensor[[T_DYN, ROPE_DIM], pl.BF16],
    wo_a: pl.Tensor[[O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b: pl.Tensor[[O_GROUPS, D, O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    attn_out: pl.Tensor[[T_DYN, D], pl.BF16],
    o_packed_heads: pl.Tensor[[O_GROUPS * T_PAD * HEADS_PER_GROUP, HEAD_DIM], pl.BF16],
    packed_init_tid: pl.Scalar[pl.TASK_ID],
    o_proj_weight_dep: pl.Scalar[pl.TASK_ID],
    tile_completion: pl.Array[1, pl.TASK_ID],
    tile_base: pl.Scalar[pl.INDEX],
    tile_rows: pl.Scalar[pl.INDEX],
):
    """Stream one dense HCA tile through o-proj."""
    cmp_block_num = pl.tensor.dim(cmp_kv, 0)
    cmp_cache_rows = cmp_block_num * HCA_CMP_STORAGE_BLOCK_SIZE
    cmp_kv_flat = pl.reshape(cmp_kv, [cmp_cache_rows, HEAD_DIM])

    with pl.scope():
        tile_cmp_work_count = pl.create_tensor([1], dtype=pl.INT32)
        with pl.at(
            level=pl.Level.CORE_GROUP, name_hint="prefill_hca_stream_cmp_plan", deps=[packed_init_tid],
        ) as cmp_plan_tid:
            # Maximum compressed-history rows for this tile.
            plan_last_t = request_offset + tile_base + tile_rows - 1
            plan_max_pos = pl.read(position_ids, [plan_last_t])
            plan_visible_rows = (plan_max_pos + 1) // HCA_COMPRESS_RATIO
            if plan_visible_rows < 0:
                plan_visible_rows = pl.cast(0, pl.INDEX)
            plan_work_count = (plan_visible_rows + HCA_ATTN_TILE - 1) // HCA_ATTN_TILE
            max_work_count = pl.cast(HCA_CMP_WORK_COUNT, pl.INDEX)
            plan_work_count = pl.min(plan_work_count, max_work_count)
            pl.write(tile_cmp_work_count, [0], pl.cast(plan_work_count, pl.INT32))

        # Tile-local HCA workspaces.
        cmp_work_kv = pl.create_tensor([HCA_CMP_PAD_ROWS, HEAD_DIM], dtype=pl.BF16, manual_dep=True)
        cmp_work_valid = pl.create_tensor([HCA_CMP_WORK_COUNT, HCA_WORK_VALID_STRIDE], dtype=pl.INT32, manual_dep=True)
        with pl.spmd(
            HCA_CMP_WORK_COUNT, name_hint="prefill_hca_stream_cmp_gather", deps=[cmp_plan_tid],
        ) as cmp_gather_tid:
            gather_work = pl.tile.get_block_idx()
            pl.write(cmp_work_valid, [gather_work, 0], pl.cast(0, pl.INT32))
            gather_active_count_i32 = pl.read(tile_cmp_work_count, [0])
            if pl.cast(gather_work, pl.INT32) < gather_active_count_i32:
                gather_dst0 = gather_work * HCA_ATTN_TILE
                for gather_page in pl.range(HCA_CMP_PAGES_PER_WORK):
                    gather_table_col = gather_work * HCA_CMP_PAGES_PER_WORK + gather_page
                    gather_local = gather_page * HCA_CMP_STORAGE_BLOCK_SIZE
                    gather_dst = gather_dst0 + gather_local
                    # Preserve the manually managed workspace identity across gather writes.
                    gather_zero = pl.tile.full([HCA_CMP_STORAGE_BLOCK_SIZE, HEAD_DIM], dtype=pl.BF16, value=0.0)
                    pl.store(gather_zero, [gather_dst, 0], cmp_work_kv)
                    gather_block_i32 = pl.read(cmp_block_table, [gather_table_col])
                    if gather_block_i32 >= 0:
                        if gather_block_i32 < cmp_block_num:
                            if gather_page == 0:
                                pl.write(cmp_work_valid, [gather_work, 0], pl.cast(1, pl.INT32))
                            gather_block = pl.cast(gather_block_i32, pl.INDEX)
                            gather_src = gather_block * HCA_CMP_STORAGE_BLOCK_SIZE
                            gather_page_kv = pl.load(cmp_kv_flat, [gather_src, 0], [HCA_CMP_STORAGE_BLOCK_SIZE, HEAD_DIM])
                            pl.store(gather_page_kv, [gather_dst, 0], cmp_work_kv)

        rope_cos_il = pl.create_tensor([T_PAD, ROPE_DIM], dtype=pl.FP32, manual_dep=True)
        rope_sin_signed = pl.create_tensor([T_PAD, ROPE_DIM], dtype=pl.FP32, manual_dep=True)
        rope_swap_idx = pl.create_tensor([HEAD_TILE, ROPE_DIM], dtype=pl.INT32, manual_dep=True)
        rope_cs_tid = _prepare_sparse_attn_rope(
            freqs_cos, freqs_sin,
            rope_cos_il, rope_sin_signed, rope_swap_idx,
            request_offset + tile_base, tile_rows,
            packed_init_tid,
        )

        # Serial query-wave completion.
        raw_kv = pl.create_tensor([HCA_QUERY_TILE * WIN, HEAD_DIM], dtype=pl.BF16)
        raw_valid = pl.create_tensor([HCA_QUERY_TILE, WIN], dtype=pl.FP32)
        stream_state_m = pl.create_tensor([HCA_QUERY_TILE * H, 1], dtype=pl.FP32)
        stream_state_l = pl.create_tensor([HCA_QUERY_TILE * H, 1], dtype=pl.FP32)
        stream_heads = pl.create_tensor([HCA_QUERY_TILE * H, HEAD_DIM], dtype=pl.FP32)
        cmp_partial_m = pl.create_tensor([HCA_QUERY_STATS_ROWS, 1], dtype=pl.FP32)
        cmp_partial_l = pl.create_tensor([HCA_QUERY_STATS_ROWS, 1], dtype=pl.FP32)
        cmp_partial_o = pl.create_tensor([HCA_QUERY_STATS_ROWS, HEAD_DIM], dtype=pl.FP32)
        wave_completion = pl.array.create(1, pl.TASK_ID)
        wave_completion[0] = pl.system.task_dummy(deps=[cmp_gather_tid, rope_cs_tid])
        for dense_query_base in pl.range(0, tile_rows, HCA_QUERY_TILE):
            _hca_streaming_wave(
                q, ori_kv, swa_indices,
                cmp_work_kv, cmp_work_valid,
                position_ids, attn_sink, active_rows,
                o_packed_heads,
                raw_kv, raw_valid,
                stream_state_m, stream_state_l, stream_heads,
                cmp_partial_m, cmp_partial_l, cmp_partial_o,
                rope_cos_il, rope_sin_signed,
                wave_completion, request_offset, tile_base, dense_query_base,
            )

        heads_complete_tid = pl.system.task_dummy(deps=[wave_completion[0]])

        # Final query-wave dependency for o-proj.
        act_tid = _sparse_attn_o_proj(
            o_packed_heads,
            wo_a, wo_b, wo_b_scale,
            attn_out,
            request_offset + tile_base, tile_rows,
            heads_complete_tid, o_proj_weight_dep,
        )
        tile_completion[0] = act_tid


@pl.jit.inline(auto_scope=False)
def _sparse_gather_raw(
    q: pl.Tensor,
    ori_kv: pl.Tensor,
    swa_indices: pl.Tensor,
    cmp_indices: pl.Tensor,
    valid_block_mask: pl.Tensor,
    local_request_ids: pl.Tensor,
    sparse_kv: pl.Tensor,
    sparse_bias: pl.Tensor,
    prior_merge_tid: pl.Scalar[pl.TASK_ID],
    query_base: pl.Scalar[pl.INDEX],
    active_rows: pl.Scalar[pl.INDEX],
):
    t_dim = pl.tensor.dim(q, 0)
    ori_block_num = pl.tensor.dim(ori_kv, 0)
    ori_kv_flat = pl.reshape(ori_kv, [ori_block_num * BLOCK_SIZE, HEAD_DIM])
    gather_blocks = PREFILL_QUERY_TILE // GATHER_TOKEN_TILE
    causal_gather_ori_tid_choices = pl.array.create(1, pl.TASK_ID)
    if CAUSAL_READY:
        causal_gather_local_request_ids_view = pl.reshape(local_request_ids, [t_dim])
        causal_gather_cmp_indices_view = pl.reshape(cmp_indices, [t_dim, IDX_TOPK])
        causal_gather_valid_block_mask_view = pl.reshape(valid_block_mask, [t_dim, VALID_BLOCK_MASK_COLS])
        causal_gather_swa_indices_view = pl.reshape(swa_indices, [t_dim, WIN])
        if False:
            causal_specialize_gather_ori_kv_sparse_kv = pl.create_tensor([PREFILL_QUERY_TILE * PREFILL_SPARSE_PAD, HEAD_DIM], dtype=pl.BF16)
            causal_specialize_gather_ori_kv_sparse_bias = pl.create_tensor([PREFILL_QUERY_TILE, PREFILL_SPARSE_PAD], dtype=pl.FP32)
            _causal_reader_gather_ori_kv(gather_blocks, query_base, t_dim, active_rows, causal_gather_swa_indices_view, causal_gather_cmp_indices_view, causal_gather_local_request_ids_view, causal_gather_valid_block_mask_view, ori_kv_flat, causal_specialize_gather_ori_kv_sparse_kv, causal_specialize_gather_ori_kv_sparse_bias)
        (sparse_kv, sparse_bias), gather_ori_tid_causal = pl.spmd_submit(
            self._causal_reader_gather_ori_kv,  # noqa: F821 - materialized by @pl.jit
            gather_blocks, query_base, t_dim, active_rows, causal_gather_swa_indices_view, causal_gather_cmp_indices_view, causal_gather_local_request_ids_view, causal_gather_valid_block_mask_view, pl.no_dep(ori_kv_flat), sparse_kv, sparse_bias,
            core_num=gather_blocks, deps=[prior_merge_tid],
        )
        causal_gather_ori_tid_choices[0] = gather_ori_tid_causal
    else:
        with pl.spmd(
            gather_blocks,
            name_hint="gather_ori_kv",
            deps=[prior_merge_tid],
        ) as gather_ori_tid:
            with pl.at(level=pl.Level.CORE_GROUP):
                _causal_gather_ori_kv_body(gather_blocks, query_base, t_dim, active_rows, swa_indices, sparse_bias, cmp_indices, local_request_ids, valid_block_mask, sparse_kv, ori_kv_flat)
        causal_gather_ori_tid_choices[0] = gather_ori_tid
    gather_ori_tid = causal_gather_ori_tid_choices[0]
    return gather_ori_tid


@pl.jit.inline(auto_scope=False)
def _sparse_gather_cmp(
    q: pl.Tensor,
    cmp_kv: pl.Tensor,
    cmp_block_table: pl.Tensor,
    local_request_ids: pl.Tensor,
    cmp_indices: pl.Tensor,
    valid_block_mask: pl.Tensor,
    sparse_kv: pl.Tensor,
    prior_merge_tid: pl.Scalar[pl.TASK_ID],
    query_base: pl.Scalar[pl.INDEX],
    active_rows: pl.Scalar[pl.INDEX],
):
    t_dim = pl.tensor.dim(q, 0)
    cmp_block_num = pl.tensor.dim(cmp_kv, 0)
    cmp_kv_flat = pl.reshape(cmp_kv, [cmp_block_num * BLOCK_SIZE, HEAD_DIM])
    gather_cmp_token_blocks = PREFILL_QUERY_TILE // SPARSE_OPT_CMP_GATHER_TOKEN_TILE
    gather_cmp_blocks = gather_cmp_token_blocks * (PREFILL_ATTN_BLOCKS - 1)
    causal_gather_cmp_tid_choices = pl.array.create(1, pl.TASK_ID)
    if CAUSAL_READY:
        causal_gather_local_request_ids_view = pl.reshape(local_request_ids, [t_dim])
        causal_gather_cmp_indices_view = pl.reshape(cmp_indices, [t_dim, IDX_TOPK])
        causal_gather_valid_block_mask_view = pl.reshape(valid_block_mask, [t_dim, VALID_BLOCK_MASK_COLS])
        if False:
            causal_specialize_gather_cmp_kv_sparse_kv = pl.create_tensor([PREFILL_QUERY_TILE * PREFILL_SPARSE_PAD, HEAD_DIM], dtype=pl.BF16)
            _causal_reader_gather_cmp_kv(gather_cmp_token_blocks, query_base, t_dim, active_rows, causal_gather_local_request_ids_view, causal_gather_valid_block_mask_view, causal_gather_cmp_indices_view, cmp_block_table, cmp_block_num, cmp_kv_flat, causal_specialize_gather_cmp_kv_sparse_kv)
        sparse_kv, gather_cmp_tid_causal = pl.spmd_submit(
            self._causal_reader_gather_cmp_kv,  # noqa: F821 - materialized by @pl.jit
            gather_cmp_token_blocks, query_base, t_dim, active_rows, causal_gather_local_request_ids_view, causal_gather_valid_block_mask_view, causal_gather_cmp_indices_view, cmp_block_table, cmp_block_num, pl.no_dep(cmp_kv_flat), sparse_kv,
            core_num=gather_cmp_blocks, deps=[prior_merge_tid],
        )
        causal_gather_cmp_tid_choices[0] = gather_cmp_tid_causal
    else:
        with pl.spmd(
            gather_cmp_blocks,
            name_hint="gather_cmp_kv",
            deps=[prior_merge_tid],
        ) as gather_cmp_tid:
            with pl.at(level=pl.Level.CORE_GROUP):
                _causal_gather_cmp_kv_body(gather_cmp_token_blocks, query_base, t_dim, active_rows, local_request_ids, valid_block_mask, sparse_kv, cmp_indices, cmp_block_table, cmp_block_num, cmp_kv_flat)
        causal_gather_cmp_tid_choices[0] = gather_cmp_tid
    gather_cmp_tid = causal_gather_cmp_tid_choices[0]
    return gather_cmp_tid


@pl.jit.inline(auto_scope=False)
def _sparse_gather_cmp_echo(
    q: pl.Tensor,
    cmp_kv: pl.Tensor,
    cmp_block_table: pl.Tensor,
    local_request_ids: pl.Tensor,
    cmp_indices: pl.Tensor,
    valid_block_mask: pl.Tensor,
    sparse_kv: pl.Tensor,
    echo_prefetched: pl.Tensor,
    echo_map: pl.Tensor,
    echo_counts: pl.Tensor,
    echo_epoch: pl.Scalar[pl.INT32],
    prior_merge_tid: pl.Scalar[pl.TASK_ID],
    query_base: pl.Scalar[pl.INDEX],
    active_rows: pl.Scalar[pl.INDEX],
):
    t_dim = pl.tensor.dim(q, 0)
    cmp_block_num = pl.tensor.dim(cmp_kv, 0)
    cmp_kv_flat = pl.reshape(cmp_kv, [cmp_block_num * BLOCK_SIZE, HEAD_DIM])
    gather_cmp_token_blocks = PREFILL_QUERY_TILE // SPARSE_OPT_CMP_GATHER_TOKEN_TILE
    gather_cmp_blocks = gather_cmp_token_blocks * (PREFILL_ATTN_BLOCKS - 1)
    causal_gather_cmp_tid_choices = pl.array.create(1, pl.TASK_ID)
    if CAUSAL_READY:
        causal_gather_local_request_ids_view = pl.reshape(local_request_ids, [t_dim])
        causal_gather_cmp_indices_view = pl.reshape(cmp_indices, [t_dim, IDX_TOPK])
        causal_gather_valid_block_mask_view = pl.reshape(valid_block_mask, [t_dim, VALID_BLOCK_MASK_COLS])
        if False:
            causal_specialize_echo_exact_order_cmp_fill_sparse_kv = pl.create_tensor([PREFILL_QUERY_TILE * PREFILL_SPARSE_PAD, HEAD_DIM], dtype=pl.BF16)
            causal_specialize_echo_exact_order_cmp_fill_echo_counts = pl.create_tensor([PREFILL_QUERY_TILE, 16], dtype=pl.INT32)
            _causal_reader_echo_exact_order_cmp_fill(query_base, t_dim, active_rows, causal_gather_local_request_ids_view, causal_gather_valid_block_mask_view, causal_gather_cmp_indices_view, echo_epoch, cmp_block_table, echo_map, cmp_block_num, cmp_kv_flat, echo_prefetched, causal_specialize_echo_exact_order_cmp_fill_sparse_kv, causal_specialize_echo_exact_order_cmp_fill_echo_counts)
        (sparse_kv, echo_counts), gather_cmp_tid_causal = pl.spmd_submit(
            self._causal_reader_echo_exact_order_cmp_fill,  # noqa: F821 - materialized by @pl.jit
            query_base, t_dim, active_rows, causal_gather_local_request_ids_view, causal_gather_valid_block_mask_view, causal_gather_cmp_indices_view, echo_epoch, cmp_block_table, echo_map, cmp_block_num, pl.no_dep(cmp_kv_flat), echo_prefetched, sparse_kv, echo_counts,
            core_num=PREFILL_QUERY_TILE, deps=[prior_merge_tid],
        )
        causal_gather_cmp_tid_choices[0] = gather_cmp_tid_causal
    else:
        with pl.spmd(PREFILL_QUERY_TILE, name_hint="echo_exact_order_cmp_fill", deps=[prior_merge_tid]) as gather_cmp_tid:
            with pl.at(level=pl.Level.CORE_GROUP):
                _causal_echo_exact_order_cmp_fill_body(query_base, t_dim, active_rows, local_request_ids, valid_block_mask, sparse_kv, cmp_indices, echo_counts, echo_epoch, cmp_block_table, echo_map, cmp_block_num, cmp_kv_flat, echo_prefetched)
        causal_gather_cmp_tid_choices[0] = gather_cmp_tid
    gather_cmp_tid = causal_gather_cmp_tid_choices[0]
    return gather_cmp_tid



@pl.jit.inline(auto_scope=False)
def _sparse_attn_compute_wave(
    q: pl.Tensor,
    sparse_kv: pl.Tensor,
    sparse_bias: pl.Tensor,
    valid_block_mask: pl.Tensor,
    attn_sink: pl.Tensor,
    o_packed_heads: pl.Tensor,
    sparse_blk_mi: pl.Tensor,
    sparse_blk_li: pl.Tensor,
    sparse_blk_oi: pl.Tensor,
    rope_cos_il: pl.Tensor,
    rope_sin_signed: pl.Tensor,
    rope_swap_idx: pl.Tensor,
    gather_ori_tid: pl.Scalar[pl.TASK_ID],
    gather_cmp_tid: pl.Scalar[pl.TASK_ID],
    compute_dep: pl.Scalar[pl.TASK_ID],
    query_base: pl.Scalar[pl.INDEX],
    dense_query_base: pl.Scalar[pl.INDEX],
    active_rows: pl.Scalar[pl.INDEX],
):
    t_dim = pl.tensor.dim(q, 0)
    o_packed = pl.reshape(o_packed_heads, [O_GROUPS * T_PAD, O_GROUP_IN])
    q_flat = pl.reshape(q, [t_dim * H, HEAD_DIM])
    attn_sink_col = pl.reshape(attn_sink, [H, 1])

    # Pipeline K blocks and keep the online-softmax state local to each query.
    transfer_slots = NUM_QK_CORES * QK_TRANSFER_SLOTS
    transfer_heads = transfer_slots * H
    score_transfer = pl.create_tensor([transfer_heads, PREFILL_ATTN_TILE], dtype=pl.FP32)
    probability_transfer = pl.create_tensor([transfer_heads, PREFILL_ATTN_TILE], dtype=pl.BF16)
    pv_transfer = pl.create_tensor([transfer_heads, HEAD_DIM], dtype=pl.FP32)
    mi_transfer = pl.create_tensor([transfer_heads, 1], dtype=pl.FP32)
    li_transfer = pl.create_tensor([transfer_heads, 1], dtype=pl.FP32)
    ffts_workspace = pl.create_tensor([256], dtype=pl.INT64)
    with pl.spmd(NUM_QK_CORES, name_hint="qk_pv", deps=[gather_ori_tid, gather_cmp_tid, compute_dep], allow_early_resolve=True) as qk_tid:
        qk_core = pl.tile.get_block_idx()
        pl.system.set_ffts(ffts_workspace)
        qk_rows = pl.min(PREFILL_QUERY_TILE, pl.max(pl.min(t_dim, active_rows) - query_base, 0))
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
                        qk_kv_row = qk_local_t * PREFILL_SPARSE_PAD + qk_sb * PREFILL_ATTN_TILE
                        qk_transfer_row = qk_slot * H
                        qk_kv = pl.load(
                            sparse_kv, [qk_kv_row, 0], [PREFILL_ATTN_TILE, HEAD_DIM],
                            target_memory=pl.MemorySpace.Mat,
                        )
                        qk_scores = pl.matmul(qk_q, pl.tile.transpose_view(qk_kv), out_dtype=pl.FP32)
                        pl.store(qk_scores, [qk_transfer_row, 0], score_transfer)
                        pl.system.sync_set(
                            QK_SCORE_READY_EVENT, pipe=pl.PipeType.FIX,
                            ffts_mode=2, core_type=pl.KernelType.AIC,
                        )
                if qk_tick >= QK_PRE_LAUNCH:
                    pv_sb = qk_tick - QK_PRE_LAUNCH
                    if pl.read(valid_block_mask, [qk_t, pv_sb]) > 0:
                        pv_slot = qk_core * QK_TRANSFER_SLOTS + pv_sb % QK_TRANSFER_SLOTS
                        pv_kv_row = qk_local_t * PREFILL_SPARSE_PAD + pv_sb * PREFILL_ATTN_TILE
                        pv_transfer_row = pv_slot * H
                        pl.system.sync_wait(QK_PROB_READY_EVENT, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
                        pv_probability = pl.load(
                            probability_transfer, [pv_transfer_row, 0], [H, PREFILL_ATTN_TILE],
                            target_memory=pl.MemorySpace.Mat,
                        )
                        pv_kv = pl.load(
                            sparse_kv, [pv_kv_row, 0], [PREFILL_ATTN_TILE, HEAD_DIM],
                            target_memory=pl.MemorySpace.Mat,
                        )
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
                qk_output_row = qk_local_t * H + qk_lane_head
                pl.store(running_m, [qk_output_row, 0], sparse_blk_mi)
                pl.store(running_l, [qk_output_row, 0], sparse_blk_li)
                pl.store(running_left, [qk_output_row, 0], sparse_blk_oi)
                pl.store(running_right, [qk_output_row, HEAD_DIM // 2], sparse_blk_oi)

    # Merge the local statistics and write the global group-major rows.
    with pl.spmd(
        PREFILL_QUERY_TILE,
        name_hint="merge_rope_pack",
        deps=[qk_tid],
    ) as merge_tid:
        m_local_t = pl.tile.get_block_idx()
        m_t = query_base + m_local_t
        if m_t < active_rows:
            m_dense_t = dense_query_base + m_local_t
            m_token_base = m_local_t * H
            m_swap_idx = rope_swap_idx[:, :]
            m_cos_il = rope_cos_il[m_dense_t : m_dense_t + 1, :]
            m_sin_signed = rope_sin_signed[m_dense_t : m_dense_t + 1, :]
            for m_h_idx in pl.range(H // HEAD_TILE):
                m_h0 = m_h_idx * HEAD_TILE
                if m_t < active_rows:
                    m_blk_base = m_token_base + m_h_idx * HEAD_TILE
                    m_mi = sparse_blk_mi[m_blk_base : m_blk_base + HEAD_TILE, :]
                    m_li = sparse_blk_li[m_blk_base : m_blk_base + HEAD_TILE, :]
                    m_oi = sparse_blk_oi[m_blk_base : m_blk_base + HEAD_TILE, :]
                    sink_bias = attn_sink_col[m_h0 : m_h0 + HEAD_TILE, :]
                    sink_tile = pl.add(pl.sub(m_mi, m_mi), sink_bias)
                    denom = pl.add(m_li, pl.exp(pl.sub(sink_tile, m_mi)))
                    n_full = pl.row_expand_div(m_oi, denom)[0:HEAD_TILE, :]
                    n_bf16 = pl.cast(n_full, target_type=pl.BF16, mode="rint")
                else:
                    n_full = pl.full([HEAD_TILE, HEAD_DIM], dtype=pl.FP32, value=0.0)
                    n_bf16 = pl.full([HEAD_TILE, HEAD_DIM], dtype=pl.BF16, value=0.0)

                m_rope = n_full[:, NOPE_DIM:HEAD_DIM]
                m_swapped = pl.gather(m_rope, dim=-1, index=m_swap_idx)
                m_rope_cos = pl.col_expand_mul(m_rope, m_cos_il)
                m_swapped_sin = pl.col_expand_mul(m_swapped, m_sin_signed)
                m_rot = pl.add(m_rope_cos, m_swapped_sin)
                n_rope_bf16 = pl.cast(m_rot, target_type=pl.BF16, mode="rint")

                if HEAD_TILE % HEADS_PER_GROUP == 0:
                    m_g0 = m_h0 // HEADS_PER_GROUP
                    for m_sg in pl.unroll(HEAD_TILE // HEADS_PER_GROUP):
                        m_src_h0 = m_sg * HEADS_PER_GROUP
                        m_pack_row = (m_g0 + m_sg) * T_PAD + m_dense_t
                        m_dst_head = m_pack_row * HEADS_PER_GROUP
                        # Imperative stores keep this persistent buffer at one GM identity
                        # across the 16 statically unrolled waves.
                        pl.assemble(
                            o_packed_heads,
                            n_bf16[
                                m_src_h0 : m_src_h0 + HEADS_PER_GROUP,
                                0:NOPE_DIM,
                            ],
                            [m_dst_head, 0],
                        )
                        pl.assemble(
                            o_packed_heads,
                            n_rope_bf16[
                                m_src_h0 : m_src_h0 + HEADS_PER_GROUP,
                                0:ROPE_DIM,
                            ],
                            [m_dst_head, NOPE_DIM],
                        )
                else:
                    # Store groups crossing a head tile one head at a time.
                    for m_hi in pl.range(HEAD_TILE):
                        m_gh = m_h0 + m_hi
                        m_g = m_gh // HEADS_PER_GROUP
                        m_pack_row = m_g * T_PAD + m_dense_t
                        m_col = (m_gh - m_g * HEADS_PER_GROUP) * HEAD_DIM
                        o_packed[
                            m_pack_row : m_pack_row + 1,
                            m_col : m_col + NOPE_DIM,
                        ] = n_bf16[m_hi : m_hi + 1, 0:NOPE_DIM]
                        m_rope_row = n_rope_bf16[m_hi : m_hi + 1, 0:ROPE_DIM]
                        o_packed[
                            m_pack_row : m_pack_row + 1,
                            m_col + NOPE_DIM : m_col + HEAD_DIM,
                        ] = m_rope_row

    return merge_tid


@pl.jit.inline(auto_scope=False)
def _sparse_attn_wave(
    q: pl.Tensor[[T_DYN, H, HEAD_DIM], pl.BF16],
    ori_kv: pl.Tensor[[ORI_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    swa_indices: pl.Tensor[[T_DYN, WIN], pl.INT32],
    cmp_kv: pl.Tensor[[CMP_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    cmp_block_table: pl.Tensor[[REQUESTS_DYN, CMP_MAX_BLOCKS], pl.INT32],
    local_request_ids: pl.Tensor[[T_DYN], pl.INT32],
    cmp_indices: pl.Tensor[[T_DYN, IDX_TOPK], pl.INT32],
    valid_block_mask: pl.Tensor[[T_DYN, VALID_BLOCK_MASK_COLS], pl.INT32],
    attn_sink: pl.Tensor[[H], pl.FP32],
    active_rows: pl.Scalar[pl.INDEX],
    o_packed_heads: pl.Tensor[[O_GROUPS * T_PAD * HEADS_PER_GROUP, HEAD_DIM], pl.BF16],
    sparse_kv: pl.Tensor[[PREFILL_QUERY_TILE * PREFILL_SPARSE_PAD, HEAD_DIM], pl.BF16],
    sparse_bias: pl.Tensor[[PREFILL_QUERY_TILE, PREFILL_SPARSE_PAD], pl.FP32],
    sparse_blk_mi: pl.Tensor[[PREFILL_QUERY_STATS_ROWS, 1], pl.FP32],
    sparse_blk_li: pl.Tensor[[PREFILL_QUERY_STATS_ROWS, 1], pl.FP32],
    sparse_blk_oi: pl.Tensor[[PREFILL_QUERY_STATS_ROWS, HEAD_DIM], pl.FP32],
    rope_cos_il: pl.Tensor[[T_PAD, ROPE_DIM], pl.FP32],
    rope_sin_signed: pl.Tensor[[T_PAD, ROPE_DIM], pl.FP32],
    rope_swap_idx: pl.Tensor[[HEAD_TILE, ROPE_DIM], pl.INT32],
    prior_merge_tid: pl.Scalar[pl.TASK_ID],
    compute_dep: pl.Scalar[pl.TASK_ID],
    query_base: pl.Scalar[pl.INDEX],
    dense_query_base: pl.Scalar[pl.INDEX],
) -> pl.Scalar[pl.TASK_ID]:
    gather_ori_tid = _sparse_gather_raw(q, ori_kv, swa_indices, cmp_indices, valid_block_mask, local_request_ids, sparse_kv, sparse_bias, prior_merge_tid, query_base, active_rows)
    gather_cmp_tid = _sparse_gather_cmp(q, cmp_kv, cmp_block_table, local_request_ids, cmp_indices, valid_block_mask, sparse_kv, prior_merge_tid, query_base, active_rows)
    merged = _sparse_attn_compute_wave(q, sparse_kv, sparse_bias, valid_block_mask, attn_sink, o_packed_heads, sparse_blk_mi, sparse_blk_li, sparse_blk_oi, rope_cos_il, rope_sin_signed, rope_swap_idx, gather_ori_tid, gather_cmp_tid, compute_dep, query_base, dense_query_base, active_rows)
    return merged


@pl.jit.inline(auto_scope=False)
def _sparse_attn_heads(
    q: pl.Tensor[[T_DYN, H, HEAD_DIM], pl.BF16],
    ori_kv: pl.Tensor[[ORI_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    swa_indices: pl.Tensor[[T_DYN, WIN], pl.INT32],
    cmp_kv: pl.Tensor[[CMP_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    cmp_block_table: pl.Tensor[[REQUESTS_DYN, CMP_MAX_BLOCKS], pl.INT32],
    local_request_ids: pl.Tensor[[T_DYN], pl.INT32],
    cmp_indices: pl.Tensor[[T_DYN, IDX_TOPK], pl.INT32],
    valid_block_mask: pl.Tensor[[T_DYN, VALID_BLOCK_MASK_COLS], pl.INT32],
    attn_sink: pl.Tensor[[H], pl.FP32],
    active_rows: pl.Scalar[pl.INDEX],
    freqs_cos: pl.Tensor[[T_DYN, ROPE_DIM], pl.BF16],
    freqs_sin: pl.Tensor[[T_DYN, ROPE_DIM], pl.BF16],
    o_packed_heads: pl.Tensor[[O_GROUPS * T_PAD * HEADS_PER_GROUP, HEAD_DIM], pl.BF16],
    packed_init_tid: pl.Scalar[pl.TASK_ID],
    tile_base: pl.Scalar[pl.INDEX],
    tile_rows: pl.Scalar[pl.INDEX],
) -> tuple[pl.Tensor, pl.Scalar[pl.TASK_ID]]:
    """Write one bounded dense tile through serial 128-row waves."""
    # Query waves share their large KV/statistics workspace.  Keeping the
    # waves chained lets the allocator recycle it instead of retaining one
    # full sparse workspace per query block.
    merge_tids = pl.array.create(1, pl.TASK_ID)
    with pl.scope():
        sparse_kv = pl.create_tensor(
            [PREFILL_QUERY_TILE * PREFILL_SPARSE_PAD, HEAD_DIM],
            dtype=pl.BF16,
        )
        sparse_bias = pl.create_tensor(
            [PREFILL_QUERY_TILE, PREFILL_SPARSE_PAD],
            dtype=pl.FP32,
        )
        sparse_blk_mi = pl.create_tensor([PREFILL_QUERY_STATS_ROWS, 1], dtype=pl.FP32)
        sparse_blk_li = pl.create_tensor([PREFILL_QUERY_STATS_ROWS, 1], dtype=pl.FP32)
        sparse_blk_oi = pl.create_tensor([PREFILL_QUERY_STATS_ROWS, HEAD_DIM], dtype=pl.FP32)
        rope_cos_il = pl.create_tensor([T_PAD, ROPE_DIM], dtype=pl.FP32, manual_dep=True)
        rope_sin_signed = pl.create_tensor([T_PAD, ROPE_DIM], dtype=pl.FP32, manual_dep=True)
        rope_swap_idx = pl.create_tensor([HEAD_TILE, ROPE_DIM], dtype=pl.INT32, manual_dep=True)
        rope_cs_tid = _prepare_sparse_attn_rope(
            freqs_cos,
            freqs_sin,
            rope_cos_il,
            rope_sin_signed,
            rope_swap_idx,
            tile_base,
            tile_rows,
            packed_init_tid,
        )
        ready_tid = pl.system.task_dummy(deps=[packed_init_tid, rope_cs_tid])
        merge_tids[0] = ready_tid
        for query_block in pl.unroll(PREFILL_QUERY_BLOCKS):
            dense_query_base = query_block * PREFILL_QUERY_TILE
            query_base = tile_base + dense_query_base
            prior_merge_tid = merge_tids[0]
            merge_tid = prior_merge_tid
            if dense_query_base < tile_rows:
                merge_tid = _sparse_attn_wave(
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
                    sparse_blk_mi,
                    sparse_blk_li,
                    sparse_blk_oi,
                    rope_cos_il,
                    rope_sin_signed,
                    rope_swap_idx,
                    prior_merge_tid,
                    prior_merge_tid,
                    query_base,
                    dense_query_base,
                )
            merge_tids[0] = merge_tid

    return o_packed_heads, merge_tids[0]


@pl.jit.inline
def _prefill_o_proj_a_compute(
    o_packed: pl.Tensor[[O_GROUPS * T_PAD, O_GROUP_IN], pl.BF16],
    wo_a: pl.Tensor[[O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16],
    o_r: pl.Tensor[[T_PAD, O_GROUPS * O_LORA], pl.FP32],
    g: pl.Scalar[pl.INDEX],
    n0: pl.Scalar[pl.INDEX],
    pa_rb: pl.Scalar[pl.INDEX],
):
    row_base_o = g * T_PAD
    out_col_g = g * O_LORA
    pa_r0 = pa_rb * PROJ_A_ROW_TILE
    pa_src0 = row_base_o + pa_r0
    acc_a = pl.create_tensor([1, PROJ_A_ROW_TILE, PROJ_A_MM_N_TILE], dtype=pl.FP32)
    for kb in pl.pipeline(0, O_GROUP_IN // A_K_TILE, stage=2):
        k0 = kb * A_K_TILE
        xa_k_chunk = o_packed[
            pa_src0 : pa_src0 + PROJ_A_ROW_TILE,
            k0 : k0 + A_K_TILE,
        ]
        wa_k_chunk = wo_a[g : g + 1, n0 : n0 + PROJ_A_MM_N_TILE, k0 : k0 + A_K_TILE]
        acc_a = pl.matmul_acc(acc_a, xa_k_chunk, wa_k_chunk, b_trans=True, init_cond=(kb == 0))
    # acc_a is 3D (wo_a keeps its group axis), which subscript-write cannot express.
    o_r = pl.assemble(o_r, acc_a, [pa_r0, out_col_g + n0])
    return o_r


@pl.jit.inline
def _prefill_o_proj_b_compute(
    o_r_i8: pl.Tensor[[T_PAD, O_GROUPS * O_LORA], pl.INT8],
    wo_b: pl.Tensor[[O_GROUPS, D, O_LORA], pl.INT8],
    partials: pl.Tensor[[T_PAD, O_GROUPS * D], pl.INT32],
    g: pl.Scalar[pl.INDEX],
    d0: pl.Scalar[pl.INDEX],
    proj_b_rows: pl.Scalar[pl.INDEX],
):
    col_g = g * O_LORA
    for nf in pl.range(PROJ_B_D_TILE // PROJ_B_MM_N_TILE):
        n0 = d0 + nf * PROJ_B_MM_N_TILE
        for pb_rb in pl.range(proj_b_rows):
            pb_r0 = pb_rb * PROJ_B_ROW_TILE
            acc_b = pl.create_tensor([1, PROJ_B_ROW_TILE, PROJ_B_MM_N_TILE], dtype=pl.INT32)
            for kb in pl.pipeline(0, O_LORA // B_K_TILE, stage=2):
                k0 = col_g + kb * B_K_TILE
                wb_k0 = kb * B_K_TILE
                b_act = o_r_i8[
                    pb_r0 : pb_r0 + PROJ_B_ROW_TILE,
                    k0 : k0 + B_K_TILE,
                ]
                b_weight = wo_b[g : g + 1, n0 : n0 + PROJ_B_MM_N_TILE, wb_k0 : wb_k0 + B_K_TILE]
                acc_b = pl.matmul_acc(acc_b, b_act, b_weight, b_trans=True, init_cond=(kb == 0))
            acc_b_2d = pl.reshape(acc_b, [PROJ_B_ROW_TILE, PROJ_B_MM_N_TILE])
            partials[
                pb_r0 : pb_r0 + PROJ_B_ROW_TILE, g * D + n0 : g * D + n0 + PROJ_B_MM_N_TILE
            ] = acc_b_2d


@pl.jit.inline(auto_scope=False)
def _sparse_attn_o_proj(
    o_packed_heads: pl.Tensor[[O_GROUPS * T_PAD * HEADS_PER_GROUP, HEAD_DIM], pl.BF16],
    wo_a: pl.Tensor[[O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b: pl.Tensor[[O_GROUPS, D, O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    attn_out: pl.Tensor[[T_DYN, D], pl.BF16],
    tile_base: pl.Scalar[pl.INDEX],
    tile_rows: pl.Scalar[pl.INDEX],
    heads_dep: pl.Scalar[pl.TASK_ID],
    weight_dep: pl.Scalar[pl.TASK_ID],
) -> pl.Scalar[pl.TASK_ID]:
    """Project one local-token dense tile into BF16 hidden rows."""
    o_packed = pl.reshape(o_packed_heads, [O_GROUPS * T_PAD, O_GROUP_IN])

    # Chain merge, quantization, and projection through explicit task dependencies.
    o_r = pl.create_tensor([T_PAD, O_GROUPS * O_LORA], dtype=pl.FP32)
    o_r_i8 = pl.create_tensor([T_PAD, O_GROUPS * O_LORA], dtype=pl.INT8)
    act_scale_dq = pl.create_tensor([O_GROUPS, T_PAD], dtype=pl.FP32)
    partials = pl.create_tensor([T_PAD, O_GROUPS * D], dtype=pl.INT32)
    proj_a_tids = pl.array.create(O_GROUPS * PA_JOIN_SIZE, pl.TASK_ID)
    quant_tids = pl.array.create(O_GROUPS, pl.TASK_ID)
    proj_b_tids = pl.array.create(PB_JOIN_SIZE, pl.TASK_ID)
    # Round physical tails up to a complete proj_a tile; only the final store
    # writes active rows.
    o_compute_rows = ((tile_rows + PROJ_A_ROW_TILE - 1) // PROJ_A_ROW_TILE) * PROJ_A_ROW_TILE
    proj_a_rows = o_compute_rows // PROJ_A_ROW_TILE
    quant_rows = o_compute_rows // QUANT_TOKEN_TILE
    proj_b_rows = o_compute_rows // PROJ_B_ROW_TILE

    with pl.scope():
        # Each group retains one quantization barrier after all N fragments.
        for g in pl.parallel(O_GROUPS):
            if PREFILL_OPROJ_A_BATCHED != 0:
                with pl.spmd(proj_a_rows * PA_NFRAGS, name_hint="proj_a_mm_batched", deps=[heads_dep, weight_dep]) as batched_a_tid:
                    a_block = pl.tile.get_block_idx()
                    a_row_block = a_block // PA_NFRAGS
                    a_n0 = (a_block % PA_NFRAGS) * PROJ_A_MM_N_TILE
                    o_r = _prefill_o_proj_a_compute(o_packed, wo_a, o_r, g, a_n0, a_row_block)
                proj_a_tids[g] = batched_a_tid
            else:
                for nf in pl.range(PA_NFRAGS):
                    n0 = nf * PROJ_A_MM_N_TILE
                    with pl.spmd(proj_a_rows, name_hint="proj_a_mm", deps=[heads_dep, weight_dep]) as pa_tid:
                        pa_rb = pl.tile.get_block_idx()
                        o_r = _prefill_o_proj_a_compute(o_packed, wo_a, o_r, g, n0, pa_rb)
                    proj_a_tids[g * PA_NFRAGS + nf] = pa_tid

        # quant[g]: per-group amax and symmetric INT8 quant over physical rows.
        for g in pl.parallel(O_GROUPS):
            col_g = g * O_LORA
            with pl.spmd(
                quant_rows,
                name_hint="quant",
                deps=[proj_a_tids[g * PA_JOIN_SIZE + j] for j in range(PA_JOIN_SIZE)],
            ) as q_tid:
                qt = pl.tile.get_block_idx() * QUANT_TOKEN_TILE
                g_amax = pl.full([1, QUANT_TOKEN_TILE], dtype=pl.FP32, value=INT8_AMAX_EPS)
                for k1 in pl.range(0, O_LORA, QUANT_TILE):
                    oc = o_r[
                        qt : qt + QUANT_TOKEN_TILE,
                        col_g + k1 : col_g + k1 + QUANT_TILE,
                    ]
                    oc_abs = pl.maximum(oc, pl.neg(oc))
                    oc_amax = pl.reshape(pl.row_max(oc_abs), [1, QUANT_TOKEN_TILE])
                    g_amax = pl.maximum(g_amax, oc_amax)
                g_scale_num = pl.full([1, QUANT_TOKEN_TILE], dtype=pl.FP32, value=INT8_SCALE_MAX)
                g_sq_row = pl.div(g_scale_num, g_amax)
                act_scale_dq[g : g + 1, qt : qt + QUANT_TOKEN_TILE] = pl.recip(g_sq_row)
                g_sq_col = pl.reshape(g_sq_row, [QUANT_TOKEN_TILE, 1])
                for k1 in pl.range(0, O_LORA, QUANT_TILE):
                    oc = o_r[
                        qt : qt + QUANT_TOKEN_TILE,
                        col_g + k1 : col_g + k1 + QUANT_TILE,
                    ]
                    oq_scaled = pl.row_expand_mul(oc, g_sq_col)
                    oq_i32 = pl.cast(oq_scaled, target_type=pl.INT32, mode="rint")
                    oq_half = pl.cast(oq_i32, target_type=pl.FP16, mode="round")
                    oq_i8 = pl.cast(oq_half, target_type=pl.INT8, mode="trunc")
                    o_r_i8[
                        qt : qt + QUANT_TOKEN_TILE,
                        col_g + k1 : col_g + k1 + QUANT_TILE,
                    ] = oq_i8
            quant_tids[g] = q_tid

        # Preserve each INT8 block and expose independent output slabs together.
        if PREFILL_OPROJ_B_BATCHED != 0:
            with pl.spmd(PB_DSLABS * O_GROUPS, name_hint="proj_b_mm_batched", deps=[quant_tids[i] for i in range(O_GROUPS)]) as batched_b_tid:
                b_block = pl.tile.get_block_idx()
                b_group = b_block % O_GROUPS
                b_d0 = (b_block // O_GROUPS) * PROJ_B_D_TILE
                _prefill_o_proj_b_compute(o_r_i8, wo_b, partials, b_group, b_d0, proj_b_rows)
            proj_b_tids[0] = batched_b_tid
        else:
            for dc in pl.parallel(PB_DSLABS):
                d0 = dc * PROJ_B_D_TILE
                for g in pl.range(O_GROUPS):
                    with pl.at(level=pl.Level.CORE_GROUP, name_hint="proj_b_mm", deps=[quant_tids[g]]) as pb_tid:
                        _prefill_o_proj_b_compute(o_r_i8, wo_b, partials, g, d0, proj_b_rows)
                    proj_b_tids[dc * O_GROUPS + g] = pb_tid

    # Dequantize and sum per-group INT32 partials into the BF16 output.
    act_t_blks = (tile_rows + PROJ_B_ACT_TASK_T_TILE - 1) // PROJ_B_ACT_TASK_T_TILE
    act_blocks = (D // PROJ_B_ACT_N_TILE) * act_t_blks
    with pl.spmd(
        act_blocks, name_hint="proj_b_act",
        deps=[proj_b_tids[i] for i in range(PB_JOIN_SIZE)],
    ) as act_tid:
        act_idx = pl.tile.get_block_idx()
        nreg = act_idx // act_t_blks
        tblk = act_idx - nreg * act_t_blks
        ob_n0 = nreg * PROJ_B_ACT_N_TILE
        t0 = tblk * PROJ_B_ACT_TASK_T_TILE
        wb_scale = wo_b_scale[ob_n0 : ob_n0 + PROJ_B_ACT_N_TILE]
        wb_scale_chunk = pl.reshape(wb_scale, [1, PROJ_B_ACT_N_TILE])
        for b_tb in pl.range(t0, t0 + PROJ_B_ACT_TASK_T_TILE, PROJ_B_ACT_T_TILE):
            if b_tb < tile_rows:
                out_rows = pl.min(PROJ_B_ACT_T_TILE, tile_rows - b_tb)
                acc = pl.full([PROJ_B_ACT_T_TILE, PROJ_B_ACT_N_TILE], dtype=pl.FP32, value=0.0)
                for g in pl.range(O_GROUPS):
                    p_g = partials[
                        b_tb : b_tb + PROJ_B_ACT_T_TILE,
                        g * D + ob_n0 : g * D + ob_n0 + PROJ_B_ACT_N_TILE,
                    ]
                    g_scale_row = act_scale_dq[g : g + 1, b_tb : b_tb + PROJ_B_ACT_T_TILE]
                    g_scale = pl.reshape(g_scale_row, [PROJ_B_ACT_T_TILE, 1])
                    p_g_f32 = pl.cast(p_g, target_type=pl.FP32, mode="none")
                    p_g_scaled = pl.row_expand_mul(p_g_f32, g_scale)
                    acc = pl.add(acc, p_g_scaled)
                out_t = pl.col_expand_mul(acc, wb_scale_chunk)
                out_bf16 = pl.cast(out_t, target_type=pl.BF16, mode="rint")
                out_valid = pl.set_validshape(out_bf16, out_rows, PROJ_B_ACT_N_TILE)
                out_t0 = tile_base + b_tb
                pl.assemble(attn_out, out_valid, [out_t0, ob_n0])

    return act_tid


@pl.jit.inline(auto_scope=False)
def hca_streaming_attn_physical(
    q: pl.Tensor[[T_DYN, H, HEAD_DIM], pl.BF16],
    ori_kv: pl.Tensor[[ORI_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    swa_indices: pl.Tensor[[T_DYN, WIN], pl.INT32],
    cmp_kv: pl.Tensor[[CMP_BLOCK_NUM_DYN, HCA_CMP_STORAGE_BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    cmp_block_table: pl.Tensor[[HCA_CMP_MAX_BLOCKS], pl.INT32],
    position_ids: pl.Tensor[[T_DYN], pl.INT32],
    attn_sink: pl.Tensor[[H], pl.FP32],
    freqs_cos: pl.Tensor[[T_DYN, ROPE_DIM], pl.BF16],
    freqs_sin: pl.Tensor[[T_DYN, ROPE_DIM], pl.BF16],
    wo_a: pl.Tensor[[O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b: pl.Tensor[[O_GROUPS, D, O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    attn_out: pl.Tensor[[T_DYN, D], pl.BF16],
    cache_ready_dep: pl.Scalar[pl.TASK_ID],
    o_proj_weight_dep: pl.Scalar[pl.TASK_ID],
    request_offset: pl.Scalar[pl.INDEX],
    active_rows: pl.Scalar[pl.INDEX],
):
    """Run ratio-128 attention over streamed history."""
    tile_completion = pl.array.create(1, pl.TASK_ID)
    tile_completion[0] = cache_ready_dep
    for tile_base in pl.range(0, active_rows, T_PAD):
        with pl.scope():
            tile_rows = pl.min(T_PAD, active_rows - tile_base)
            o_packed_heads = pl.create_tensor(
                [O_GROUPS * T_PAD * HEADS_PER_GROUP, HEAD_DIM], dtype=pl.BF16, manual_dep=True,
            )
            with pl.spmd(
                T_PAD * H // PREFILL_QUERY_TILE, name_hint="prefill_hca_stream_packed_init",
                deps=[tile_completion[0]],
            ) as packed_init_tid:
                packed_row = pl.tile.get_block_idx() * PREFILL_QUERY_TILE
                packed_zero = pl.full([PREFILL_QUERY_TILE, HEAD_DIM], dtype=pl.BF16, value=0.0)
                o_packed_heads[packed_row : packed_row + PREFILL_QUERY_TILE, 0:HEAD_DIM] = packed_zero

            _hca_streaming_attn_tile(
                q, ori_kv, swa_indices,
                cmp_kv, cmp_block_table,
                position_ids, attn_sink, request_offset, active_rows,
                freqs_cos, freqs_sin,
                wo_a, wo_b, wo_b_scale,
                attn_out,
                o_packed_heads, packed_init_tid, o_proj_weight_dep,
                tile_completion, tile_base, tile_rows,
            )
    # Publish final o-proj completion outside the manual tile scope.
    with pl.at(
        level=pl.Level.CORE_GROUP, name_hint="prefill_hca_stream_publish", deps=[tile_completion[0]]
    ) as publish_tid:
        completion_anchor = pl.read(attn_out, [request_offset, 0])
        pl.write(attn_out, [request_offset, 0], completion_anchor)
    return publish_tid


@pl.jit.inline(auto_scope=False)
def sparse_attn_compute(
    q: pl.Tensor[[T_DYN, H, HEAD_DIM], pl.BF16],
    ori_kv: pl.Tensor[[ORI_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    swa_indices: pl.Tensor[[T_DYN, WIN], pl.INT32],
    cmp_kv: pl.Tensor[[CMP_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    cmp_block_table: pl.Tensor[[REQUESTS_DYN, CMP_MAX_BLOCKS], pl.INT32],
    local_request_ids: pl.Tensor[[T_DYN], pl.INT32],
    cmp_indices: pl.Tensor[[T_DYN, IDX_TOPK], pl.INT32],
    valid_block_mask: pl.Tensor[[T_DYN, VALID_BLOCK_MASK_COLS], pl.INT32],
    attn_sink: pl.Tensor[[H], pl.FP32],
    active_rows: pl.Scalar[pl.INDEX],
    freqs_cos: pl.Tensor[[T_DYN, ROPE_DIM], pl.BF16],
    freqs_sin: pl.Tensor[[T_DYN, ROPE_DIM], pl.BF16],
    wo_a: pl.Tensor[[O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b: pl.Tensor[[O_GROUPS, D, O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    attn_out: pl.Tensor[[T_DYN, D], pl.BF16],
    o_proj_weight_dep: pl.Scalar[pl.TASK_ID],
):
    """Run sparse heads and dense output projection over bounded physical tiles."""
    for tile_base in pl.range(0, active_rows, T_PAD):
        # Tile-local attention workspace scope.
        with pl.scope():
            tile_rows = pl.min(T_PAD, active_rows - tile_base)
            o_packed_heads = pl.create_tensor(
                [O_GROUPS * T_PAD * HEADS_PER_GROUP, HEAD_DIM],
                dtype=pl.BF16,
                manual_dep=True,
            )
            packed_rows = ((tile_rows + PROJ_A_ROW_TILE - 1) // PROJ_A_ROW_TILE) * PROJ_A_ROW_TILE
            packed_group_blocks = packed_rows * HEADS_PER_GROUP // PREFILL_QUERY_TILE
            with pl.spmd(O_GROUPS * packed_group_blocks, name_hint="prefill_sparse_packed_init") as packed_init_tid:
                packed_block = pl.tile.get_block_idx()
                packed_group = packed_block // packed_group_blocks
                packed_row = packed_group * T_PAD * HEADS_PER_GROUP
                packed_row = packed_row + (packed_block % packed_group_blocks) * PREFILL_QUERY_TILE
                packed_zero = pl.full([PREFILL_QUERY_TILE, HEAD_DIM], dtype=pl.BF16, value=0.0)
                o_packed_heads[packed_row : packed_row + PREFILL_QUERY_TILE, 0:HEAD_DIM] = packed_zero
            o_packed_heads, heads_dep = _sparse_attn_heads(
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
                freqs_cos,
                freqs_sin,
                o_packed_heads,
                packed_init_tid,
                tile_base,
                tile_rows,
            )
            _act_tid = _sparse_attn_o_proj(
                o_packed_heads,
                wo_a,
                wo_b,
                wo_b_scale,
                attn_out,
                tile_base,
                tile_rows,
                heads_dep,
                o_proj_weight_dep,
            )
    return attn_out


@pl.jit.inline
def sparse_attn_physical(
    q: pl.Tensor[[T_DYN, H, HEAD_DIM], pl.BF16],
    ori_kv: pl.Tensor[[ORI_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    swa_indices: pl.Tensor[[T_DYN, WIN], pl.INT32],
    cmp_kv: pl.Tensor[[CMP_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    cmp_block_table: pl.Tensor[[REQUESTS_DYN, CMP_MAX_BLOCKS], pl.INT32],
    local_request_ids: pl.Tensor[[T_DYN], pl.INT32],
    cmp_indices: pl.Tensor[[T_DYN, IDX_TOPK], pl.INT32],
    valid_block_mask: pl.Tensor[[T_DYN, VALID_BLOCK_MASK_COLS], pl.INT32],
    attn_sink: pl.Tensor[[H], pl.FP32],
    freqs_cos: pl.Tensor[[T_DYN, ROPE_DIM], pl.BF16],
    freqs_sin: pl.Tensor[[T_DYN, ROPE_DIM], pl.BF16],
    wo_a: pl.Tensor[[O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16],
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
        freqs_cos,
        freqs_sin,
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
    cmp_block_table: pl.Tensor[[REQUESTS_DYN, CMP_MAX_BLOCKS], pl.INT32],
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
    o_proj_weight_dep = pl.system.task_dummy(deps=[])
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
        freqs_cos,
        freqs_sin,
        wo_a,
        wo_b,
        wo_b_scale,
        attn_out,
        o_proj_weight_dep,
    )


@pl.jit.inline(auto_scope=False)
def _sparse_attn_heads_causal(
    q: pl.Tensor[[T_DYN, H, HEAD_DIM], pl.BF16],
    ori_kv: pl.Tensor[[ORI_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    swa_indices: pl.Tensor[[T_DYN, WIN], pl.INT32],
    cmp_kv: pl.Tensor[[CMP_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    cmp_block_table: pl.Tensor[[REQUESTS_DYN, CMP_MAX_BLOCKS], pl.INT32],
    local_request_ids: pl.Tensor[[T_DYN], pl.INT32],
    cmp_indices: pl.Tensor[[T_DYN, IDX_TOPK], pl.INT32],
    valid_block_mask: pl.Tensor[[T_DYN, VALID_BLOCK_MASK_COLS], pl.INT32],
    attn_sink: pl.Tensor[[H], pl.FP32],
    active_rows: pl.Scalar[pl.INDEX],
    freqs_cos: pl.Tensor[[T_DYN, ROPE_DIM], pl.BF16],
    freqs_sin: pl.Tensor[[T_DYN, ROPE_DIM], pl.BF16],
    o_packed_heads: pl.Tensor[[O_GROUPS * T_PAD * HEADS_PER_GROUP, HEAD_DIM], pl.BF16],
    packed_init_tid: pl.Scalar[pl.TASK_ID],
    tile_base: pl.Scalar[pl.INDEX],
    tile_rows: pl.Scalar[pl.INDEX],
    causal_signal: pld.DistributedTensor[[CAUSAL_FAMILIES, 1], pl.INT32],
    causal_required: pl.Tensor[[CAUSAL_BLOCKS_DYN, CAUSAL_REQUIRED_COLS], pl.INT32],
    causal_epoch_base: pl.Scalar[pl.INT32],
) -> tuple[pl.Tensor, pl.Scalar[pl.TASK_ID]]:
    """Write one bounded dense tile through serial 128-row waves."""
    # Query waves share their large KV/statistics workspace.  Keeping the
    # waves chained lets the allocator recycle it instead of retaining one
    # full sparse workspace per query block.
    merge_tids = pl.array.create(1, pl.TASK_ID)
    with pl.scope():
        sparse_kv = pl.create_tensor(
            [PREFILL_QUERY_TILE * PREFILL_SPARSE_PAD, HEAD_DIM],
            dtype=pl.BF16,
        )
        sparse_bias = pl.create_tensor(
            [PREFILL_QUERY_TILE, PREFILL_SPARSE_PAD],
            dtype=pl.FP32,
        )
        sparse_blk_mi = pl.create_tensor([PREFILL_QUERY_STATS_ROWS, 1], dtype=pl.FP32)
        sparse_blk_li = pl.create_tensor([PREFILL_QUERY_STATS_ROWS, 1], dtype=pl.FP32)
        sparse_blk_oi = pl.create_tensor([PREFILL_QUERY_STATS_ROWS, HEAD_DIM], dtype=pl.FP32)
        rope_cos_il = pl.create_tensor([T_PAD, ROPE_DIM], dtype=pl.FP32, manual_dep=True)
        rope_sin_signed = pl.create_tensor([T_PAD, ROPE_DIM], dtype=pl.FP32, manual_dep=True)
        rope_swap_idx = pl.create_tensor([HEAD_TILE, ROPE_DIM], dtype=pl.INT32, manual_dep=True)
        rope_cs_tid = _prepare_sparse_attn_rope(
            freqs_cos,
            freqs_sin,
            rope_cos_il,
            rope_sin_signed,
            rope_swap_idx,
            tile_base,
            tile_rows,
            packed_init_tid,
        )
        ready_tid = pl.system.task_dummy(deps=[packed_init_tid, rope_cs_tid])
        merge_tids[0] = ready_tid
        for query_block in pl.unroll(PREFILL_QUERY_BLOCKS):
            dense_query_base = query_block * PREFILL_QUERY_TILE
            query_base = tile_base + dense_query_base
            prior_merge_tid = merge_tids[0]
            merge_tid = prior_merge_tid
            if dense_query_base < tile_rows:
                causal_wave_ready = causal_query_ready(
                    causal_signal, causal_required, causal_epoch_base,
                    query_base // CAUSAL_QUERY_TILE, prior_merge_tid,
                )
                merge_tid = _sparse_attn_wave(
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
                    sparse_blk_mi,
                    sparse_blk_li,
                    sparse_blk_oi,
                    rope_cos_il,
                    rope_sin_signed,
                    rope_swap_idx,
                    causal_wave_ready,
                    prior_merge_tid,
                    query_base,
                    dense_query_base,
                )
            merge_tids[0] = merge_tid

    return o_packed_heads, merge_tids[0]



@pl.jit.inline(auto_scope=False)
def sparse_attn_compute_causal(
    q: pl.Tensor[[T_DYN, H, HEAD_DIM], pl.BF16],
    ori_kv: pl.Tensor[[ORI_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    swa_indices: pl.Tensor[[T_DYN, WIN], pl.INT32],
    cmp_kv: pl.Tensor[[CMP_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    cmp_block_table: pl.Tensor[[REQUESTS_DYN, CMP_MAX_BLOCKS], pl.INT32],
    local_request_ids: pl.Tensor[[T_DYN], pl.INT32],
    cmp_indices: pl.Tensor[[T_DYN, IDX_TOPK], pl.INT32],
    valid_block_mask: pl.Tensor[[T_DYN, VALID_BLOCK_MASK_COLS], pl.INT32],
    attn_sink: pl.Tensor[[H], pl.FP32],
    active_rows: pl.Scalar[pl.INDEX],
    freqs_cos: pl.Tensor[[T_DYN, ROPE_DIM], pl.BF16],
    freqs_sin: pl.Tensor[[T_DYN, ROPE_DIM], pl.BF16],
    wo_a: pl.Tensor[[O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b: pl.Tensor[[O_GROUPS, D, O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    attn_out: pl.Tensor[[T_DYN, D], pl.BF16],
    o_proj_weight_dep: pl.Scalar[pl.TASK_ID],
    causal_signal: pld.DistributedTensor[[CAUSAL_FAMILIES, 1], pl.INT32],
    causal_required: pl.Tensor[[CAUSAL_BLOCKS_DYN, CAUSAL_REQUIRED_COLS], pl.INT32],
    causal_epoch_base: pl.Scalar[pl.INT32],
):
    """Run sparse heads and dense output projection over bounded physical tiles."""
    for tile_base in pl.range(0, active_rows, T_PAD):
        # Tile-local attention workspace scope.
        with pl.scope():
            tile_rows = pl.min(T_PAD, active_rows - tile_base)
            o_packed_heads = pl.create_tensor(
                [O_GROUPS * T_PAD * HEADS_PER_GROUP, HEAD_DIM],
                dtype=pl.BF16,
                manual_dep=True,
            )
            packed_rows = ((tile_rows + PROJ_A_ROW_TILE - 1) // PROJ_A_ROW_TILE) * PROJ_A_ROW_TILE
            packed_group_blocks = packed_rows * HEADS_PER_GROUP // PREFILL_QUERY_TILE
            with pl.spmd(O_GROUPS * packed_group_blocks, name_hint="prefill_sparse_packed_init") as packed_init_tid:
                packed_block = pl.tile.get_block_idx()
                packed_group = packed_block // packed_group_blocks
                packed_row = packed_group * T_PAD * HEADS_PER_GROUP
                packed_row = packed_row + (packed_block % packed_group_blocks) * PREFILL_QUERY_TILE
                packed_zero = pl.full([PREFILL_QUERY_TILE, HEAD_DIM], dtype=pl.BF16, value=0.0)
                o_packed_heads[packed_row : packed_row + PREFILL_QUERY_TILE, 0:HEAD_DIM] = packed_zero
            o_packed_heads, heads_dep = _sparse_attn_heads_causal(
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
                freqs_cos,
                freqs_sin,
                o_packed_heads,
                packed_init_tid,
                tile_base,
                tile_rows,
                                            causal_signal, causal_required, causal_epoch_base,
            )
            _act_tid = _sparse_attn_o_proj(
                o_packed_heads,
                wo_a,
                wo_b,
                wo_b_scale,
                attn_out,
                tile_base,
                tile_rows,
                heads_dep,
                o_proj_weight_dep,
            )
    return attn_out



@pl.jit.inline(auto_scope=False)
def sparse_attn_physical_causal(
    q: pl.Tensor[[T_DYN, H, HEAD_DIM], pl.BF16],
    ori_kv: pl.Tensor[[ORI_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    swa_indices: pl.Tensor[[T_DYN, WIN], pl.INT32],
    cmp_kv: pl.Tensor[[CMP_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    cmp_block_table: pl.Tensor[[REQUESTS_DYN, CMP_MAX_BLOCKS], pl.INT32],
    local_request_ids: pl.Tensor[[T_DYN], pl.INT32],
    cmp_indices: pl.Tensor[[T_DYN, IDX_TOPK], pl.INT32],
    valid_block_mask: pl.Tensor[[T_DYN, VALID_BLOCK_MASK_COLS], pl.INT32],
    attn_sink: pl.Tensor[[H], pl.FP32],
    freqs_cos: pl.Tensor[[T_DYN, ROPE_DIM], pl.BF16],
    freqs_sin: pl.Tensor[[T_DYN, ROPE_DIM], pl.BF16],
    wo_a: pl.Tensor[[O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b: pl.Tensor[[O_GROUPS, D, O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    attn_out: pl.Tensor[[T_DYN, D], pl.BF16],
    o_proj_weight_dep: pl.Scalar[pl.TASK_ID],
    causal_signal: pld.DistributedTensor[[CAUSAL_FAMILIES, 1], pl.INT32],
    causal_required: pl.Tensor[[CAUSAL_BLOCKS_DYN, CAUSAL_REQUIRED_COLS], pl.INT32],
    causal_epoch_base: pl.Scalar[pl.INT32],
):
    """Run sparse attention over the full physical token dimension."""
    active_rows = pl.tensor.dim(q, 0)
    return sparse_attn_compute_causal(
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
        freqs_cos,
        freqs_sin,
        wo_a,
        wo_b,
        wo_b_scale,
        attn_out,
        o_proj_weight_dep,
               causal_signal, causal_required, causal_epoch_base,
    )



@pl.jit.inline(auto_scope=False)
def hca_streaming_attn_physical_causal(
    q: pl.Tensor[[T_DYN, H, HEAD_DIM], pl.BF16],
    ori_kv: pl.Tensor[[ORI_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    swa_indices: pl.Tensor[[T_DYN, WIN], pl.INT32],
    cmp_kv: pl.Tensor[[CMP_BLOCK_NUM_DYN, HCA_CMP_STORAGE_BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    cmp_block_table: pl.Tensor[[HCA_CMP_MAX_BLOCKS], pl.INT32],
    position_ids: pl.Tensor[[T_DYN], pl.INT32],
    attn_sink: pl.Tensor[[H], pl.FP32],
    freqs_cos: pl.Tensor[[T_DYN, ROPE_DIM], pl.BF16],
    freqs_sin: pl.Tensor[[T_DYN, ROPE_DIM], pl.BF16],
    wo_a: pl.Tensor[[O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b: pl.Tensor[[O_GROUPS, D, O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    attn_out: pl.Tensor[[T_DYN, D], pl.BF16],
    cache_ready_dep: pl.Scalar[pl.TASK_ID],
    o_proj_weight_dep: pl.Scalar[pl.TASK_ID],
    request_offset: pl.Scalar[pl.INDEX],
    active_rows: pl.Scalar[pl.INDEX],
    causal_signal: pld.DistributedTensor[[CAUSAL_FAMILIES, 1], pl.INT32],
    causal_required: pl.Tensor[[CAUSAL_BLOCKS_DYN, CAUSAL_REQUIRED_COLS], pl.INT32],
    causal_epoch_base: pl.Scalar[pl.INT32],
    causal_request_begin: pl.Scalar[pl.INT32],
    causal_request_origin: pl.Scalar[pl.INT32],
):
    """Run ratio-128 attention over streamed history."""
    tile_completion = pl.array.create(1, pl.TASK_ID)
    tile_completion[0] = cache_ready_dep
    for tile_base in pl.range(0, active_rows, T_PAD):
        with pl.scope():
            tile_rows = pl.min(T_PAD, active_rows - tile_base)
            o_packed_heads = pl.create_tensor(
                [O_GROUPS * T_PAD * HEADS_PER_GROUP, HEAD_DIM], dtype=pl.BF16, manual_dep=True,
            )
            with pl.spmd(
                T_PAD * H // PREFILL_QUERY_TILE, name_hint="prefill_hca_stream_packed_init",
                deps=[tile_completion[0]],
            ) as packed_init_tid:
                packed_row = pl.tile.get_block_idx() * PREFILL_QUERY_TILE
                packed_zero = pl.full([PREFILL_QUERY_TILE, HEAD_DIM], dtype=pl.BF16, value=0.0)
                o_packed_heads[packed_row : packed_row + PREFILL_QUERY_TILE, 0:HEAD_DIM] = packed_zero

            causal_prior_tile = tile_completion[0]
            causal_tile_complete = _hca_streaming_attn_tile_causal(
                q, ori_kv, swa_indices,
                cmp_kv, cmp_block_table,
                position_ids, attn_sink, request_offset, active_rows,
                freqs_cos, freqs_sin,
                wo_a, wo_b, wo_b_scale,
                attn_out,
                o_packed_heads, packed_init_tid, o_proj_weight_dep,
                causal_prior_tile, tile_base, tile_rows,
                causal_signal, causal_required, causal_epoch_base,
                causal_request_begin, causal_request_origin,
            )
            tile_completion[0] = causal_tile_complete
    # Publish final o-proj completion outside the manual tile scope.
    with pl.at(
        level=pl.Level.CORE_GROUP, name_hint="prefill_hca_stream_publish", deps=[tile_completion[0]]
    ) as publish_tid:
        completion_anchor = pl.read(attn_out, [request_offset, 0])
        pl.write(attn_out, [request_offset, 0], completion_anchor)
    return publish_tid



@pl.jit.inline(auto_scope=False)
def _hca_streaming_attn_tile_causal(
    q: pl.Tensor,
    ori_kv: pl.Tensor,
    swa_indices: pl.Tensor,
    cmp_kv: pl.Tensor,
    cmp_block_table: pl.Tensor,
    position_ids: pl.Tensor,
    attn_sink: pl.Tensor,
    request_offset: pl.Scalar[pl.INDEX],
    active_rows: pl.Scalar[pl.INDEX],
    freqs_cos: pl.Tensor,
    freqs_sin: pl.Tensor,
    wo_a: pl.Tensor,
    wo_b: pl.Tensor,
    wo_b_scale: pl.Tensor,
    attn_out: pl.Tensor,
    o_packed_heads: pl.Tensor,
    packed_init_tid: pl.Scalar[pl.TASK_ID],
    o_proj_weight_dep: pl.Scalar[pl.TASK_ID],
    prior_tile: pl.Scalar[pl.TASK_ID],
    tile_base: pl.Scalar[pl.INDEX],
    tile_rows: pl.Scalar[pl.INDEX],
    causal_signal: pld.DistributedTensor[[CAUSAL_FAMILIES, 1], pl.INT32],
    causal_required: pl.Tensor[[CAUSAL_BLOCKS_DYN, CAUSAL_REQUIRED_COLS], pl.INT32],
    causal_epoch_base: pl.Scalar[pl.INT32],
    causal_request_begin: pl.Scalar[pl.INT32],
    causal_request_origin: pl.Scalar[pl.INT32],
):
    """Gate HCA cache gathers by completed producer tiles with ordered query waves."""
    cmp_block_num = pl.tensor.dim(cmp_kv, 0)
    cmp_cache_rows = cmp_block_num * HCA_CMP_STORAGE_BLOCK_SIZE
    cmp_kv_flat = pl.reshape(cmp_kv, [cmp_cache_rows, HEAD_DIM])
    rope_cos_il = pl.create_tensor([T_PAD, ROPE_DIM], dtype=pl.FP32, manual_dep=True)
    rope_sin_signed = pl.create_tensor([T_PAD, ROPE_DIM], dtype=pl.FP32, manual_dep=True)
    rope_swap_idx = pl.create_tensor([HEAD_TILE, ROPE_DIM], dtype=pl.INT32, manual_dep=True)
    rope_cs_tid = _prepare_sparse_attn_rope(
        freqs_cos, freqs_sin, rope_cos_il, rope_sin_signed, rope_swap_idx,
        request_offset + tile_base, tile_rows, packed_init_tid,
    )
    cmp_work_kv = pl.create_tensor([HCA_CMP_PAD_ROWS, HEAD_DIM], dtype=pl.BF16, manual_dep=True)
    cmp_work_valid = pl.create_tensor([HCA_CMP_WORK_COUNT, HCA_WORK_VALID_STRIDE], dtype=pl.INT32, manual_dep=True)
    raw_kv = pl.create_tensor([HCA_QUERY_TILE * WIN, HEAD_DIM], dtype=pl.BF16)
    raw_valid = pl.create_tensor([HCA_QUERY_TILE, WIN], dtype=pl.FP32)
    stream_state_m = pl.create_tensor([HCA_QUERY_TILE * H, 1], dtype=pl.FP32)
    stream_state_l = pl.create_tensor([HCA_QUERY_TILE * H, 1], dtype=pl.FP32)
    stream_heads = pl.create_tensor([HCA_QUERY_TILE * H, HEAD_DIM], dtype=pl.FP32)
    cmp_partial_m = pl.create_tensor([HCA_QUERY_STATS_ROWS, 1], dtype=pl.FP32)
    cmp_partial_l = pl.create_tensor([HCA_QUERY_STATS_ROWS, 1], dtype=pl.FP32)
    cmp_partial_o = pl.create_tensor([HCA_QUERY_STATS_ROWS, HEAD_DIM], dtype=pl.FP32)
    wave_completion = pl.array.create(1, pl.TASK_ID)
    wave_completion[0] = pl.system.task_dummy(deps=[packed_init_tid, rope_cs_tid, prior_tile])

    first_position = pl.read(position_ids, [request_offset + tile_base])
    relative_start = first_position - causal_request_origin
    physical_start = causal_request_begin + relative_start
    group_width = pl.cast(CAUSAL_QUERY_TILE, pl.INDEX)
    if relative_start % T_PAD == 0 and physical_start % T_PAD == 0:
        group_width = pl.cast(T_PAD, pl.INDEX)
    for group in pl.range((tile_rows + group_width - 1) // group_width):
        group_base = group * group_width
        group_rows = pl.min(group_width, tile_rows - group_base)
        last_query = request_offset + tile_base + group_base + group_rows - 1
        causal_prior_group = wave_completion[0]
        causal_group_ready = causal_query_ready(
            causal_signal, causal_required, causal_epoch_base,
            last_query // CAUSAL_QUERY_TILE, causal_prior_group,
        )
        tile_cmp_work_count = pl.create_tensor([1], dtype=pl.INT32)
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="causal_hca_cmp_plan", deps=[causal_group_ready]) as cmp_plan_tid:
            plan_max_pos = pl.read(position_ids, [last_query])
            plan_visible_rows = pl.max((plan_max_pos + 1) // HCA_COMPRESS_RATIO, 0)
            plan_work_count = (plan_visible_rows + HCA_ATTN_TILE - 1) // HCA_ATTN_TILE
            plan_work_count = pl.min(plan_work_count, pl.cast(HCA_CMP_WORK_COUNT, pl.INDEX))
            pl.write(tile_cmp_work_count, [0], pl.cast(plan_work_count, pl.INT32))
        if False:
            causal_hca_specialize_cmp_work_kv = pl.create_tensor([HCA_CMP_PAD_ROWS, HEAD_DIM], dtype=pl.BF16)
            causal_hca_specialize_cmp_work_valid = pl.create_tensor([HCA_CMP_WORK_COUNT, HCA_WORK_VALID_STRIDE], dtype=pl.INT32)
            _causal_reader_prefill_hca_stream_cmp_gather(cmp_block_num, cmp_block_table, cmp_kv_flat, tile_cmp_work_count, causal_hca_specialize_cmp_work_kv, causal_hca_specialize_cmp_work_valid)
        (cmp_work_kv, cmp_work_valid), cmp_gather_tid = pl.spmd_submit(
            self._causal_reader_prefill_hca_stream_cmp_gather,  # noqa: F821 - materialized by @pl.jit
            cmp_block_num, cmp_block_table, pl.no_dep(cmp_kv_flat), tile_cmp_work_count, cmp_work_kv, cmp_work_valid,
            core_num=HCA_CMP_WORK_COUNT, deps=[cmp_plan_tid],
        )
        wave_completion[0] = pl.system.task_dummy(deps=[causal_group_ready, cmp_gather_tid, rope_cs_tid])
        for group_wave in pl.range(0, group_rows, HCA_QUERY_TILE):
            dense_query_base = group_base + group_wave
            causal_prior_wave = wave_completion[0]
            causal_wave_ready = causal_query_ready(
                causal_signal, causal_required, causal_epoch_base,
                (request_offset + tile_base + dense_query_base) // CAUSAL_QUERY_TILE,
                causal_prior_wave,
            )
            wave_completion[0] = causal_wave_ready
            _hca_streaming_wave(
                q, ori_kv, swa_indices, cmp_work_kv, cmp_work_valid,
                position_ids, attn_sink, active_rows, o_packed_heads,
                raw_kv, raw_valid, stream_state_m, stream_state_l, stream_heads,
                cmp_partial_m, cmp_partial_l, cmp_partial_o,
                rope_cos_il, rope_sin_signed, wave_completion,
                request_offset, tile_base, dense_query_base,
            )
    heads_complete_tid = pl.system.task_dummy(deps=[wave_completion[0]])
    act_tid = _sparse_attn_o_proj(
        o_packed_heads, wo_a, wo_b, wo_b_scale, attn_out,
        request_offset + tile_base, tile_rows, heads_complete_tid, o_proj_weight_dep,
    )
    return act_tid



@pl.jit.inline(auto_scope=False)
def _causal_prefill_hca_stream_raw_gather_body(
    ori_kv_flat: pl.Tensor,
    query_base: pl.Scalar[pl.INDEX],
    raw_kv: pl.Tensor,
    raw_valid: pl.Tensor,
    request_end: pl.Scalar[pl.INDEX],
    swa_indices: pl.Tensor,
):
    """Compute the cache-reader block for prefill_hca_stream_raw_gather."""
    gather_block = pl.tile.get_block_idx()
    gather_local_t0 = gather_block * HCA_GATHER_TOKEN_TILE
    for gather_dt in pl.range(HCA_GATHER_TOKEN_TILE):
        gather_local_t = gather_local_t0 + gather_dt
        gather_t = query_base + gather_local_t
        gather_dst = gather_local_t * WIN
        raw_stage = pl.full([WIN, HEAD_DIM], dtype=pl.BF16, value=0.0)
        valid_stage = pl.full([1, WIN], dtype=pl.FP32, value=0.0)
        if gather_t < request_end:
            for gather_k in pl.range(WIN):
                gather_row_i32 = pl.read(swa_indices, [gather_t, gather_k])
                if gather_row_i32 >= 0:
                    gather_row = pl.cast(gather_row_i32, pl.INDEX)
                    gather_kv = ori_kv_flat[gather_row : gather_row + 1, 0:HEAD_DIM]
                    raw_stage[gather_k : gather_k + 1, 0:HEAD_DIM] = gather_kv
                    pl.write(valid_stage, [0, gather_k], 1.0)
        raw_kv[gather_dst : gather_dst + WIN, 0:HEAD_DIM] = raw_stage
        raw_valid[gather_local_t : gather_local_t + 1, 0:WIN] = valid_stage



@pl.jit.inline(auto_scope=False)
def _causal_prefill_hca_stream_cmp_gather_body(
    cmp_block_num: pl.Scalar[pl.INDEX],
    cmp_block_table: pl.Tensor,
    cmp_kv_flat: pl.Tensor,
    cmp_work_kv: pl.Tensor,
    cmp_work_valid: pl.Tensor,
    tile_cmp_work_count: pl.Tensor,
):
    """Compute the cache-reader block for prefill_hca_stream_cmp_gather."""
    gather_work = pl.tile.get_block_idx()
    pl.write(cmp_work_valid, [gather_work, 0], pl.cast(0, pl.INT32))
    gather_active_count_i32 = pl.read(tile_cmp_work_count, [0])
    if pl.cast(gather_work, pl.INT32) < gather_active_count_i32:
        gather_dst0 = gather_work * HCA_ATTN_TILE
        for gather_page in pl.range(HCA_CMP_PAGES_PER_WORK):
            gather_table_col = gather_work * HCA_CMP_PAGES_PER_WORK + gather_page
            gather_local = gather_page * HCA_CMP_STORAGE_BLOCK_SIZE
            gather_dst = gather_dst0 + gather_local
            # Preserve the manually managed workspace identity across gather writes.
            gather_zero = pl.tile.full([HCA_CMP_STORAGE_BLOCK_SIZE, HEAD_DIM], dtype=pl.BF16, value=0.0)
            pl.store(gather_zero, [gather_dst, 0], cmp_work_kv)
            gather_block_i32 = pl.read(cmp_block_table, [gather_table_col])
            if gather_block_i32 >= 0:
                if gather_block_i32 < cmp_block_num:
                    if gather_page == 0:
                        pl.write(cmp_work_valid, [gather_work, 0], pl.cast(1, pl.INT32))
                    gather_block = pl.cast(gather_block_i32, pl.INDEX)
                    gather_src = gather_block * HCA_CMP_STORAGE_BLOCK_SIZE
                    gather_page_kv = pl.load(cmp_kv_flat, [gather_src, 0], [HCA_CMP_STORAGE_BLOCK_SIZE, HEAD_DIM])
                    pl.store(gather_page_kv, [gather_dst, 0], cmp_work_kv)



@pl.jit.incore
def _causal_reader_prefill_hca_stream_raw_gather(
    ori_kv_flat: pl.Tensor,
    query_base: pl.Scalar[pl.INDEX],
    request_end: pl.Scalar[pl.INDEX],
    swa_indices: pl.Tensor,
    raw_kv: pl.InOut[pl.Tensor[[HCA_QUERY_TILE * WIN, HEAD_DIM], pl.BF16]],
    raw_valid: pl.InOut[pl.Tensor[[HCA_QUERY_TILE, WIN], pl.FP32]],
):
    """Read the persistent cache through explicit NoDep arguments."""
    _causal_prefill_hca_stream_raw_gather_body(ori_kv_flat, query_base, raw_kv, raw_valid, request_end, swa_indices)
    return raw_kv, raw_valid



@pl.jit.incore
def _causal_reader_prefill_hca_stream_cmp_gather(
    cmp_block_num: pl.Scalar[pl.INDEX],
    cmp_block_table: pl.Tensor,
    cmp_kv_flat: pl.Tensor,
    tile_cmp_work_count: pl.Tensor,
    cmp_work_kv: pl.InOut[pl.Tensor[[HCA_CMP_PAD_ROWS, HEAD_DIM], pl.BF16]],
    cmp_work_valid: pl.InOut[pl.Tensor[[HCA_CMP_WORK_COUNT, HCA_WORK_VALID_STRIDE], pl.INT32]],
):
    """Read the persistent cache through explicit NoDep arguments."""
    _causal_prefill_hca_stream_cmp_gather_body(cmp_block_num, cmp_block_table, cmp_kv_flat, cmp_work_kv, cmp_work_valid, tile_cmp_work_count)
    return cmp_work_kv, cmp_work_valid



@pl.jit.inline(auto_scope=False)
def _causal_gather_ori_kv_body(
    gather_blocks: pl.Scalar[pl.INDEX],
    query_base: pl.Scalar[pl.INDEX],
    t_dim: pl.Scalar[pl.INDEX],
    active_rows: pl.Scalar[pl.INDEX],
    swa_indices: pl.Tensor,
    sparse_bias: pl.Tensor,
    cmp_indices: pl.Tensor,
    local_request_ids: pl.Tensor,
    valid_block_mask: pl.Tensor,
    sparse_kv: pl.Tensor,
    ori_kv_flat: pl.Tensor,
):
    """Compute the unchanged gather_ori_kv reader body."""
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
            gather_bias_cmp_flag = pl.minimum(pl.maximum(pl.add(gather_bias_cmp_idx, 1.0), 0.0), 1.0)
            gather_bias_cmp = pl.mul(pl.sub(gather_bias_cmp_flag, 1.0), -FP32_NEG_INF)
            sparse_bias[gather_local_t0 : gather_local_t0 + GATHER_TOKEN_TILE, WIN:SPARSE_BIAS_COLS] = gather_bias_cmp
        if PREFILL_SPARSE_PAD > SPARSE_BIAS_COLS:
            gather_bias_pad = pl.full([GATHER_TOKEN_TILE, PREFILL_SPARSE_PAD - SPARSE_BIAS_COLS], dtype=pl.FP32, value=FP32_NEG_INF)
            sparse_bias[gather_local_t0 : gather_local_t0 + GATHER_TOKEN_TILE, SPARSE_BIAS_COLS:PREFILL_SPARSE_PAD] = gather_bias_pad
    for gather_dt in pl.range(GATHER_TOKEN_TILE):
        gather_local_t = gather_local_t0 + gather_dt
        gather_t = query_base + gather_local_t
        if gather_t < t_dim:
            if gather_t < active_rows:
                request_id = pl.read(local_request_ids, [gather_t])
                block_base = gather_local_t * PREFILL_SPARSE_PAD
                if pl.read(valid_block_mask, [gather_t, 0]) > 0:
                    stage = pl.full([PREFILL_ATTN_TILE, HEAD_DIM], dtype=pl.BF16, value=0.0)
                    if request_id >= 0:
                        gather_ori_indices = pl.load(swa_indices, [gather_t, 0], [1, PREFILL_ATTN_TILE], target_memory=pl.MemorySpace.Vec)
                        for gather_g0 in pl.range(0, PREFILL_ATTN_TILE, SPARSE_OPT_GATHER_ROW_TILE):
                            gather_first = pl.tile.read(gather_ori_indices, [0, gather_g0])
                            gather_contiguous = gather_first >= 0
                            for gather_ci, (contiguous_iter,) in pl.range(1, SPARSE_OPT_GATHER_ROW_TILE, init_values=(gather_contiguous,)):
                                gather_next = pl.tile.read(gather_ori_indices, [0, gather_g0 + gather_ci])
                                gather_matches = contiguous_iter and gather_next == gather_first + gather_ci
                                gather_contiguous = pl.yield_(gather_matches)
                            if gather_contiguous:
                                src = pl.cast(gather_first, pl.INDEX)
                                stage[gather_g0 : gather_g0 + SPARSE_OPT_GATHER_ROW_TILE, :] = ori_kv_flat[src : src + SPARSE_OPT_GATHER_ROW_TILE, :]
                            else:
                                for gather_ci in pl.range(SPARSE_OPT_GATHER_ROW_TILE):
                                    gather_ki = gather_g0 + gather_ci
                                    gather_raw = pl.tile.read(gather_ori_indices, [0, gather_ki])
                                    if gather_raw >= 0:
                                        src = pl.cast(gather_raw, pl.INDEX)
                                        stage[gather_ki : gather_ki + 1, :] = ori_kv_flat[src : src + 1, :]
                    sparse_kv[block_base : block_base + PREFILL_ATTN_TILE, :] = stage


@pl.jit.incore
def _causal_reader_gather_ori_kv(
    gather_blocks: pl.Scalar[pl.INDEX],
    query_base: pl.Scalar[pl.INDEX],
    t_dim: pl.Scalar[pl.INDEX],
    active_rows: pl.Scalar[pl.INDEX],
    swa_indices: pl.Tensor,
    cmp_indices: pl.Tensor,
    local_request_ids: pl.Tensor,
    valid_block_mask: pl.Tensor,
    ori_kv_flat: pl.Tensor,
    sparse_kv: pl.InOut[pl.Tensor[[PREFILL_QUERY_TILE * PREFILL_SPARSE_PAD, HEAD_DIM], pl.BF16]],
    sparse_bias: pl.InOut[pl.Tensor[[PREFILL_QUERY_TILE, PREFILL_SPARSE_PAD], pl.FP32]],
):
    """Read persistent caches with explicit NoDep directions."""
    _causal_gather_ori_kv_body(gather_blocks, query_base, t_dim, active_rows, swa_indices, sparse_bias, cmp_indices, local_request_ids, valid_block_mask, sparse_kv, ori_kv_flat)
    return sparse_kv, sparse_bias


@pl.jit.inline(auto_scope=False)
def _causal_gather_cmp_kv_body(
    gather_cmp_token_blocks: pl.Scalar[pl.INDEX],
    query_base: pl.Scalar[pl.INDEX],
    t_dim: pl.Scalar[pl.INDEX],
    active_rows: pl.Scalar[pl.INDEX],
    local_request_ids: pl.Tensor,
    valid_block_mask: pl.Tensor,
    sparse_kv: pl.Tensor,
    cmp_indices: pl.Tensor,
    cmp_block_table: pl.Tensor,
    cmp_block_num: pl.Scalar[pl.INDEX],
    cmp_kv_flat: pl.Tensor,
):
    """Compute the unchanged gather_cmp_kv reader body."""
    gather_block = pl.tile.get_block_idx()
    gather_schedule_block = gather_block // (PREFILL_ATTN_BLOCKS - 1)
    gather_token_block = gather_cmp_token_blocks - 1 - gather_schedule_block
    gather_sb = gather_block - gather_schedule_block * (PREFILL_ATTN_BLOCKS - 1) + 1
    gather_local_t0 = gather_token_block * SPARSE_OPT_CMP_GATHER_TOKEN_TILE
    gather_k0 = gather_sb * PREFILL_ATTN_TILE
    for gather_dt in pl.range(SPARSE_OPT_CMP_GATHER_TOKEN_TILE):
        gather_local_t = gather_local_t0 + gather_dt
        gather_t = query_base + gather_local_t
        if gather_t < t_dim:
            if gather_t < active_rows:
                request_id = pl.read(local_request_ids, [gather_t])
                gather_block_valid = pl.read(valid_block_mask, [gather_t, gather_sb])
                block_base = gather_local_t * PREFILL_SPARSE_PAD + gather_k0
                if gather_block_valid > 0:
                    stage = pl.full([PREFILL_ATTN_TILE, HEAD_DIM], dtype=pl.BF16, value=0.0)
                    if request_id >= 0:
                        gather_cmp_offset = gather_k0 - WIN
                        gather_cmp_cols = pl.min(PREFILL_ATTN_TILE, IDX_TOPK - gather_cmp_offset)
                        gather_indices = pl.load(cmp_indices, [gather_t, gather_cmp_offset], [1, PREFILL_ATTN_TILE], valid_shape=[1, gather_cmp_cols], target_memory=pl.MemorySpace.Vec)
                        for gather_g0 in pl.range(0, PREFILL_ATTN_TILE, SPARSE_OPT_CMP_GATHER_ROW_TILE):
                            gather_first = pl.tile.read(gather_indices, [0, gather_g0])
                            gather_page = gather_first // BLOCK_SIZE
                            gather_intra = gather_first - gather_page * BLOCK_SIZE
                            gather_contiguous = gather_first >= 0 and gather_g0 + SPARSE_OPT_CMP_GATHER_ROW_TILE <= gather_cmp_cols
                            gather_contiguous = gather_contiguous and gather_intra + SPARSE_OPT_CMP_GATHER_ROW_TILE <= BLOCK_SIZE
                            for gather_ci, (contiguous_iter,) in pl.range(1, SPARSE_OPT_CMP_GATHER_ROW_TILE, init_values=(gather_contiguous,)):
                                gather_next = pl.tile.read(gather_indices, [0, gather_g0 + gather_ci])
                                gather_matches = contiguous_iter and gather_next == gather_first + gather_ci
                                gather_contiguous = pl.yield_(gather_matches)
                            if gather_contiguous:
                                blk_raw = pl.read(cmp_block_table, [request_id, gather_page])
                                if blk_raw >= 0 and blk_raw < cmp_block_num:
                                    blk = pl.cast(blk_raw, pl.INDEX)
                                    src = blk * BLOCK_SIZE + gather_intra
                                    stage[gather_g0 : gather_g0 + SPARSE_OPT_CMP_GATHER_ROW_TILE, :] = cmp_kv_flat[src : src + SPARSE_OPT_CMP_GATHER_ROW_TILE, :]
                            else:
                                for gather_ci in pl.range(SPARSE_OPT_CMP_GATHER_ROW_TILE):
                                    gather_ki = gather_g0 + gather_ci
                                    gather_cmp_k = gather_cmp_offset + gather_ki
                                    if gather_cmp_k < IDX_TOPK:
                                        gather_raw = pl.tile.read(gather_indices, [0, gather_ki])
                                        if gather_raw >= 0:
                                            blk_slot = gather_raw // BLOCK_SIZE
                                            blk_raw = pl.read(cmp_block_table, [request_id, blk_slot])
                                            if blk_raw >= 0 and blk_raw < cmp_block_num:
                                                blk = pl.cast(blk_raw, pl.INDEX)
                                                src = blk * BLOCK_SIZE + (gather_raw - blk_slot * BLOCK_SIZE)
                                                stage[gather_ki : gather_ki + 1, :] = cmp_kv_flat[src : src + 1, :]
                    sparse_kv[block_base : block_base + PREFILL_ATTN_TILE, :] = stage


@pl.jit.incore
def _causal_reader_gather_cmp_kv(
    gather_cmp_token_blocks: pl.Scalar[pl.INDEX],
    query_base: pl.Scalar[pl.INDEX],
    t_dim: pl.Scalar[pl.INDEX],
    active_rows: pl.Scalar[pl.INDEX],
    local_request_ids: pl.Tensor,
    valid_block_mask: pl.Tensor,
    cmp_indices: pl.Tensor,
    cmp_block_table: pl.Tensor,
    cmp_block_num: pl.Scalar[pl.INDEX],
    cmp_kv_flat: pl.Tensor,
    sparse_kv: pl.InOut[pl.Tensor[[PREFILL_QUERY_TILE * PREFILL_SPARSE_PAD, HEAD_DIM], pl.BF16]],
):
    """Read persistent caches with explicit NoDep directions."""
    _causal_gather_cmp_kv_body(gather_cmp_token_blocks, query_base, t_dim, active_rows, local_request_ids, valid_block_mask, sparse_kv, cmp_indices, cmp_block_table, cmp_block_num, cmp_kv_flat)
    return sparse_kv


@pl.jit.inline(auto_scope=False)
def _causal_echo_exact_order_cmp_fill_body(
    query_base: pl.Scalar[pl.INDEX],
    t_dim: pl.Scalar[pl.INDEX],
    active_rows: pl.Scalar[pl.INDEX],
    local_request_ids: pl.Tensor,
    valid_block_mask: pl.Tensor,
    sparse_kv: pl.Tensor,
    cmp_indices: pl.Tensor,
    echo_counts: pl.Tensor,
    echo_epoch: pl.Scalar[pl.INT32],
    cmp_block_table: pl.Tensor,
    echo_map: pl.Tensor,
    cmp_block_num: pl.Scalar[pl.INDEX],
    cmp_kv_flat: pl.Tensor,
    echo_prefetched: pl.Tensor,
):
    """Compute the unchanged echo_exact_order_cmp_fill reader body."""
    gather_local_t = pl.tile.get_block_idx()
    gather_t = query_base + gather_local_t
    total_hits = pl.const(0, pl.INT32)
    total_misses = pl.const(0, pl.INT32)
    for gather_sb in pl.range(1, PREFILL_ATTN_BLOCKS):
        gather_k0 = gather_sb * PREFILL_ATTN_TILE
        if gather_t < t_dim:
            if gather_t < active_rows:
                request_id = pl.read(local_request_ids, [gather_t])
                gather_block_valid = pl.read(valid_block_mask, [gather_t, gather_sb])
                block_base = gather_local_t * PREFILL_SPARSE_PAD + gather_k0
                if gather_block_valid > 0:
                    stage = pl.full([PREFILL_ATTN_TILE, HEAD_DIM], dtype=pl.BF16, value=0.0)
                    if request_id >= 0:
                        gather_cmp_offset = gather_k0 - WIN
                        gather_cmp_cols = pl.min(PREFILL_ATTN_TILE, IDX_TOPK - gather_cmp_offset)
                        gather_indices = pl.load(cmp_indices, [gather_t, gather_cmp_offset], [1, PREFILL_ATTN_TILE], valid_shape=[1, gather_cmp_cols], target_memory=pl.MemorySpace.Vec)
                        planned = pl.read(echo_counts, [gather_local_t, 1])
                        plan_epoch = pl.read(echo_counts, [gather_local_t, 0])
                        hits = pl.const(0, pl.INT32)
                        misses = pl.const(0, pl.INT32)
                        if planned > 0 and plan_epoch == echo_epoch:
                            for gather_ki in pl.range(PREFILL_ATTN_TILE):
                                gather_cmp_k = gather_cmp_offset + gather_ki
                                if gather_cmp_k < IDX_TOPK:
                                    logical = pl.tile.read(gather_indices, [0, gather_ki])
                                    if logical >= 0:
                                        slot = pl.read(echo_map, [gather_local_t, logical])
                                        if slot >= 0 and slot < IDX_TOPK:
                                            source = gather_local_t * IDX_TOPK + slot
                                            stage[gather_ki:gather_ki + 1, :] = echo_prefetched[source:source + 1, :]
                                            hits = hits + pl.const(1, pl.INT32)
                                        else:
                                            page = logical // BLOCK_SIZE
                                            block = pl.read(cmp_block_table, [request_id, page])
                                            if block >= 0 and block < cmp_block_num:
                                                source = pl.cast(block, pl.INDEX) * BLOCK_SIZE + logical % BLOCK_SIZE
                                                stage[gather_ki:gather_ki + 1, :] = cmp_kv_flat[source:source + 1, :]
                                                misses = misses + pl.const(1, pl.INT32)
                        else:
                            for gather_g0 in pl.range(0, PREFILL_ATTN_TILE, SPARSE_OPT_CMP_GATHER_ROW_TILE):
                                gather_first = pl.tile.read(gather_indices, [0, gather_g0])
                                gather_page = gather_first // BLOCK_SIZE
                                gather_intra = gather_first - gather_page * BLOCK_SIZE
                                gather_contiguous = gather_first >= 0 and gather_g0 + SPARSE_OPT_CMP_GATHER_ROW_TILE <= gather_cmp_cols
                                gather_contiguous = gather_contiguous and gather_intra + SPARSE_OPT_CMP_GATHER_ROW_TILE <= BLOCK_SIZE
                                for gather_ci, (contiguous_iter,) in pl.range(1, SPARSE_OPT_CMP_GATHER_ROW_TILE, init_values=(gather_contiguous,)):
                                    gather_next = pl.tile.read(gather_indices, [0, gather_g0 + gather_ci])
                                    gather_matches = contiguous_iter and gather_next == gather_first + gather_ci
                                    gather_contiguous = pl.yield_(gather_matches)
                                if gather_contiguous:
                                    blk_raw = pl.read(cmp_block_table, [request_id, gather_page])
                                    if blk_raw >= 0 and blk_raw < cmp_block_num:
                                        blk = pl.cast(blk_raw, pl.INDEX)
                                        src = blk * BLOCK_SIZE + gather_intra
                                        stage[gather_g0 : gather_g0 + SPARSE_OPT_CMP_GATHER_ROW_TILE, :] = cmp_kv_flat[src : src + SPARSE_OPT_CMP_GATHER_ROW_TILE, :]
                                    misses = misses + pl.const(SPARSE_OPT_CMP_GATHER_ROW_TILE, pl.INT32)
                                else:
                                    for gather_ci in pl.range(SPARSE_OPT_CMP_GATHER_ROW_TILE):
                                        gather_ki = gather_g0 + gather_ci
                                        gather_cmp_k = gather_cmp_offset + gather_ki
                                        if gather_cmp_k < IDX_TOPK:
                                            gather_raw = pl.tile.read(gather_indices, [0, gather_ki])
                                            if gather_raw >= 0:
                                                blk_slot = gather_raw // BLOCK_SIZE
                                                blk_raw = pl.read(cmp_block_table, [request_id, blk_slot])
                                                if blk_raw >= 0 and blk_raw < cmp_block_num:
                                                    blk = pl.cast(blk_raw, pl.INDEX)
                                                    src = blk * BLOCK_SIZE + (gather_raw - blk_slot * BLOCK_SIZE)
                                                    stage[gather_ki : gather_ki + 1, :] = cmp_kv_flat[src : src + 1, :]
                                                    misses = misses + pl.const(1, pl.INT32)
                        if ECHO_DIAGNOSTICS != 0:
                            total_hits = total_hits + hits
                            total_misses = total_misses + misses
                    sparse_kv[block_base : block_base + PREFILL_ATTN_TILE, :] = stage
    if ECHO_DIAGNOSTICS != 0:
        if gather_t < t_dim and gather_t < active_rows:
            pl.write(echo_counts, [gather_local_t, 3], total_hits)
            pl.write(echo_counts, [gather_local_t, 4], total_misses)


@pl.jit.incore
def _causal_reader_echo_exact_order_cmp_fill(
    query_base: pl.Scalar[pl.INDEX],
    t_dim: pl.Scalar[pl.INDEX],
    active_rows: pl.Scalar[pl.INDEX],
    local_request_ids: pl.Tensor,
    valid_block_mask: pl.Tensor,
    cmp_indices: pl.Tensor,
    echo_epoch: pl.Scalar[pl.INT32],
    cmp_block_table: pl.Tensor,
    echo_map: pl.Tensor,
    cmp_block_num: pl.Scalar[pl.INDEX],
    cmp_kv_flat: pl.Tensor,
    echo_prefetched: pl.Tensor,
    sparse_kv: pl.InOut[pl.Tensor[[PREFILL_QUERY_TILE * PREFILL_SPARSE_PAD, HEAD_DIM], pl.BF16]],
    echo_counts: pl.InOut[pl.Tensor[[PREFILL_QUERY_TILE, 16], pl.INT32]],
):
    """Read persistent caches with explicit NoDep directions."""
    _causal_echo_exact_order_cmp_fill_body(query_base, t_dim, active_rows, local_request_ids, valid_block_mask, sparse_kv, cmp_indices, echo_counts, echo_epoch, cmp_block_table, echo_map, cmp_block_num, cmp_kv_flat, echo_prefetched)
    return sparse_kv, echo_counts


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
        return min(IDX_TOPK, token_count // compress_ratio, CMP_MAX_BLOCKS * BLOCK_SIZE)
    raise ValueError(
        f"Unsupported compress_ratio={compress_ratio}; expected one of {SUPPORTED_COMPRESS_RATIOS}"
    )


def build_tensor_specs(
    compress_ratio: int = DEFAULT_COMPRESS_RATIO,
    token_count: int = T,
    ori_block_num: int = ORI_BLOCK_NUM,
    cmp_block_num: int = CMP_BLOCK_NUM,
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
        table = torch.zeros(1, CMP_MAX_BLOCKS, dtype=torch.int32)
        for blk in range(CMP_MAX_BLOCKS):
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
        TensorSpec("cmp_block_table", [1, CMP_MAX_BLOCKS], torch.int32, init_value=init_cmp_block_table),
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
        "--tokens", type=int, default=T, help=f"Physical token rows, up to {MAX_SEQ_LEN}."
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

    result = run(
        fn=prefill_sparse_attn_test,
        specs=build_tensor_specs(args.compress_ratio, args.tokens, args.ori_block_num, args.cmp_block_num),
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
        ),
        rtol=1e-3,
        atol=1e-3,
        compile_only=args.compile_only,
        compare_fn={
            "attn_out": ratio_allclose(atol=1e-4, rtol=1.0 / 128),
        },
    )
    if not result.passed:
        if result.error:
            print(result.error)
        raise SystemExit(1)
