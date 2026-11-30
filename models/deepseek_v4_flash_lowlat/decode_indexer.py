# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DeepSeek-V4 Indexer (decode). Mirrors model.py Indexer (line 380-433);
golden is a port of forward's decode branch (prefill `start_pos == 0` path is omitted).
The inner Compressor is invoked via golden_compressor (placeholder)."""

import pypto.language as pl

if __package__:
    from .decode_shapes import DECODE_CONFIG as M
    from .config import FP32_NEG_INF, INT8_SCALE_MAX, INT8_AMAX_EPS
else:
    from decode_shapes import DECODE_CONFIG as M
    from config import FP32_NEG_INF, INT8_SCALE_MAX, INT8_AMAX_EPS
if __package__:
    from .decode_shapes import (
        DECODE_BATCH,
        DECODE_SEQ,
        BLOCK_SIZE,
        C4A_COMPRESSOR_BLOCK_SIZE,
        DECODE_IDX_BLOCK_NUM,
        IDX_CACHE_MAX_BLOCKS,
    )
else:
    from decode_shapes import DECODE_BATCH, DECODE_SEQ, BLOCK_SIZE, C4A_COMPRESSOR_BLOCK_SIZE, DECODE_IDX_BLOCK_NUM, IDX_CACHE_MAX_BLOCKS
if __package__:
    from .decode_compressors import indexer_compressor, indexer_cache_compare_fn
else:
    from decode_compressors import indexer_compressor, indexer_cache_compare_fn
if __package__:
    from .kv_proj_rope import rope_interleave
else:
    from kv_proj_rope import rope_interleave

# model config
if __package__:
    from .decode_shapes import TP
else:
    from decode_shapes import TP

B = DECODE_BATCH
S = DECODE_SEQ
T = B * S
D = M.hidden_size
Q_LORA = M.q_lora_rank
ROPE_HEAD_DIM = M.qk_rope_head_dim
IDX_N_HEADS = M.index_n_heads
IDX_HEAD_DIM = M.index_head_dim
IDX_NOPE_HEAD_DIM = M.index_nope_head_dim
WEIGHTS_SCALE = M.index_weights_scale
MAX_SEQ_LEN = M.max_position_embeddings
OFFSET = M.sliding_window

# kernel-local
COMPRESS_RATIO = 4  # the indexer only runs on ratio-4 layers
IDX_STORAGE_BLOCK_SIZE = BLOCK_SIZE // COMPRESS_RATIO
IDX_TOPK = M.index_topk
INNER_OVERLAP = COMPRESS_RATIO == 4
INNER_COFF = 1 + int(INNER_OVERLAP)
INNER_HEAD_DIM = IDX_HEAD_DIM
INNER_OUT_DIM = INNER_COFF * INNER_HEAD_DIM
INNER_STATE_BLOCK_SIZE = C4A_COMPRESSOR_BLOCK_SIZE
INNER_STATE_PHYSICAL_BLOCKS = 65
INNER_STATE_MAX_BLOCKS = (
    MAX_SEQ_LEN + INNER_STATE_BLOCK_SIZE - 1
) // INNER_STATE_BLOCK_SIZE
INNER_STATE_BLOCK_NUM = INNER_STATE_PHYSICAL_BLOCKS
INNER_STATE_BLOCK_NUM_DYN = pl.dynamic('LOWLAT_TARGET_INNER_STATE_BLOCK_NUM_DYN')
INNER_STATE_DIM = 2 * INNER_OUT_DIM

IDX_KV_LEN = MAX_SEQ_LEN // COMPRESS_RATIO
IDX_CACHE_BLOCK_NUM = DECODE_IDX_BLOCK_NUM
IDX_CACHE_BLOCK_NUM_DYN = pl.dynamic('LOWLAT_TARGET_IDX_CACHE_BLOCK_NUM_DYN')
SCORE_LEN = IDX_KV_LEN

# tiling
CACHE_TILE = 64
assert BLOCK_SIZE % CACHE_TILE == 0, (
    "CACHE_TILE must not cross a paged idx_kv_cache block"
)
# One scheduler block covers 128 source tokens and stores 32 C4 rows.
REDUCE_TILE = BLOCK_SIZE // COMPRESS_RATIO
SCORE_PAGE_GROUP = 4
SCORE_GROUP_TILE = SCORE_PAGE_GROUP * REDUCE_TILE
SCORE_LANE_PAGES = SCORE_PAGE_GROUP // 2
SCORE_LANE_TILE = SCORE_LANE_PAGES * REDUCE_TILE
assert SCORE_PAGE_GROUP % 2 == 0, "an AIV lane must receive whole pages"
SCORE_SLOT_NUM = 2
REDUCE_NSPLIT = 16
IDX_N_RANKS = 8
assert 0 < T <= IDX_N_RANKS, "indexer supports one through eight query rows"
Q_TILE = 256
# Q_OUT_TILE is the per-task N granularity (sets idx_qr_proj task count); MM_N_TILE
# is the Mat-safe cube N-tile. Q_OUT_TILE fans Q_OUT_TILE // MM_N_TILE cube ops per
# task so task count halves without growing the [Q_TILE, MM_N_TILE] L1 wq load.
Q_OUT_TILE = 1024
MM_N_TILE = 512
MM_ROW_TILE = 16
T_PAD = ((T + MM_ROW_TILE - 1) // MM_ROW_TILE) * MM_ROW_TILE
# weights_proj is one 16-row boxed matmul per task; decode T fits in one row tile.
# Fail loudly if a config makes T exceed it (would drop rows).
assert T_PAD == MM_ROW_TILE, (
    "weights_proj single-row-tile scope assumes decode T <= MM_ROW_TILE"
)
HEAD_DIM_TILE = 32
D_TILE = 512
# weights_proj splits K, not N: a [D_TILE, IDX_N_HEADS] row block reads contiguous GM,
# while an N slice would take 32B out of every 128B row. Each task writes its own
# partial row block, summed by a separate reduce scope -- a zero-seed + atomic-add
# assemble races here, since T_PAD == MM_ROW_TILE makes the seed a full-extent write.
# WEIGHTS_K_SLICE // D_TILE == 2, so the inner loop is a pl.range: a degenerate
# 2-iteration pl.pipeline(stage=2) miscompiles over matmul.
WEIGHTS_OK = 4
WEIGHTS_K_SLICE = D // WEIGHTS_OK
assert WEIGHTS_K_SLICE % D_TILE == 0
QH_QUANT_TILE = 64
# cube tile for q @ hadamard; L0C caps it at QH_MM_TILE * IDX_HEAD_DIM * 4B <= 64KiB.
QH_MM_TILE = 64
QH_HEAD_DIM_TILE = 64
ROPE_ROW_BLOCK = S * IDX_N_HEADS
# qr_rope SPMD tile == row block: one ROPE_ROW_TILE-row block per SPMD tile.
ROPE_ROW_TILE = 32
TOPK_HALF_LEN = SCORE_LEN // 2
TOPK_HALF_PAIR_OFFSET = 2 * TOPK_HALF_LEN
TOPK_PAIR_WIDTH = 2 * IDX_TOPK
assert SCORE_LEN == 2 * TOPK_HALF_LEN, (
    "decode indexer topk expects an even score length"
)
# Past 4096 scores the row splits into leaves of TOPK_LEAF_LEN scores. A leaf
# sorts up to four 2048-score runs, 4-way merges their IDX_TOPK candidates and
# stores the list; the merge task folds TOPK_MERGE_FANIN leaf lists per step
# into a running list. A 4096-score build keeps the single-row path.
TOPK_SINGLE_ROW = SCORE_LEN == 4096
TOPK_LEAF_LEN = 8192
TOPK_RUN_COUNT = 4
TOPK_RUN_SCORES = TOPK_LEAF_LEN // TOPK_RUN_COUNT
TOPK_RUN_LANES = 2 * TOPK_RUN_SCORES
TOPK_LEAVES = max(1, SCORE_LEN // TOPK_LEAF_LEN)
TOPK_LEAF_BLOCKS = min(max(TOPK_LEAVES, TOPK_RUN_COUNT), REDUCE_NSPLIT)
TOPK_MERGE_FANIN = 3
TOPK_ARENA_ROWS = TOPK_LEAVES + TOPK_MERGE_FANIN
assert TOPK_SINGLE_ROW or SCORE_LEN % TOPK_LEAF_LEN == 0, (
    "decode indexer topk leaves must tile the score row"
)
assert not TOPK_SINGLE_ROW or TOPK_HALF_LEN == 2048, (
    "decode indexer 4096-value topk uses two 2048-value halves"
)
assert IDX_TOPK <= TOPK_HALF_LEN, (
    "per-half candidate list must cover the final topk width"
)


TOKEN_SHARDED = T == IDX_N_RANKS
QUERY_SLOTS = T // TP if TOKEN_SHARDED else T
BATCH_QUERY_PROJECTION = T == 6 and (not TOKEN_SHARDED)
# Adjacent speculative queries of a single request share the page table.
SCORE_QUERIES_PER_BLOCK = 2 if B == 1 and S == 6 else 1
QR_ACC_ROWS = T_PAD if BATCH_QUERY_PROJECTION else QUERY_SLOTS * T_PAD
QR_ACC_ROW_STRIDE = 1 if BATCH_QUERY_PROJECTION else T_PAD

@pl.jit.inline
def indexer_all_visible(
    kv_seq_lens: pl.Tensor[[B], pl.INT32],
    position_ids: pl.Tensor[[B, S], pl.INT32],
    materialize_scores: pl.Scalar[pl.INT32],
) -> pl.Scalar[pl.INT32]:
    all_visible = pl.cast(0, pl.INT32)
    if materialize_scores == 0:
        all_visible = pl.cast(1, pl.INT32)
        for query in pl.range(T):
            batch = query // S
            token = query - batch * S
            cache_len = pl.read(kv_seq_lens, [batch]) // COMPRESS_RATIO
            position = pl.read(position_ids, [batch, token])
            visible = pl.min(pl.min(cache_len, (position + 1) // COMPRESS_RATIO), SCORE_LEN)
            if visible > IDX_TOPK:
                all_visible = pl.cast(0, pl.INT32)
    return all_visible

@pl.jit.inline
def prepare_indexer_rope_indices(
    rope_swap_idx_t: pl.Out[pl.Tensor[[ROPE_ROW_TILE, ROPE_HEAD_DIM], pl.INT32]],
):
    with pl.at(
        level=pl.Level.CORE_GROUP,
        name_hint="qr_rope_swap_idx",
        allow_early_resolve=True,
    ):
        sw_col = pl.col_expand_mul(
            pl.full([ROPE_ROW_TILE, ROPE_HEAD_DIM], dtype=pl.FP32, value=1.0),
            pl.cast(
                pl.arange(0, [1, ROPE_HEAD_DIM], dtype=pl.INT32), target_type=pl.FP32
            ),
        )
        sw_dup_f = pl.cast(
            pl.cast(pl.mul(sw_col, 0.5), target_type=pl.INT32, mode="trunc"),
            target_type=pl.FP32,
        )
        sw_lane = pl.sub(sw_col, pl.mul(sw_dup_f, 2.0))  # j%2
        rope_swap_idx_t[0:ROPE_ROW_TILE, 0:ROPE_HEAD_DIM] = pl.cast(
            pl.sub(pl.add(sw_col, 1.0), pl.mul(sw_lane, 2.0)), target_type=pl.INT32
        )  # j^1


@pl.jit.inline
def indexer(
    x: pl.Tensor[[B, S, D], pl.BF16],
    qr: pl.Tensor[[T, Q_LORA], pl.INT8],
    qr_scale: pl.Tensor[[T, 1], pl.FP32],
    wq_b: pl.Tensor[[Q_LORA, IDX_N_HEADS * IDX_HEAD_DIM], pl.INT8],
    wq_b_scale: pl.Tensor[[IDX_N_HEADS * IDX_HEAD_DIM], pl.FP32],
    weights_proj: pl.Tensor[[D, IDX_N_HEADS], pl.BF16],
    # Interleave-duplicated (j>>1) cos and sign-folded sin, built once by the caller:
    #   cos[j] = cos_half[j>>1];  sin[j] = sin_half[j>>1] * sign[j], sign = [-1,+1,...]
    cos: pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32],
    sin: pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32],
    cmp_cos: pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32],
    cmp_sin: pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32],
    hadamard: pl.Tensor[[IDX_HEAD_DIM, IDX_HEAD_DIM], pl.BF16],  # shared by q rotation and inner Compressor
    inner_kv: pl.Tensor[[B, S, INNER_HEAD_DIM], pl.FP32],
    inner_compress_state: pl.Tensor[
        [INNER_STATE_BLOCK_NUM_DYN, INNER_STATE_BLOCK_SIZE, INNER_STATE_DIM], pl.FP32
    ],
    inner_compress_state_block_table: pl.Tensor[[B, INNER_STATE_MAX_BLOCKS], pl.INT32],
    inner_wkv: pl.Tensor[[INNER_OUT_DIM, D], pl.BF16],
    inner_wgate: pl.Tensor[[INNER_OUT_DIM, D], pl.BF16],
    inner_ape: pl.Tensor[[COMPRESS_RATIO, INNER_OUT_DIM], pl.FP32],
    inner_norm_w: pl.Tensor[[INNER_HEAD_DIM], pl.BF16],
    # C8 indexer cache: INT8 KV (quant-on-write) + per-position FP32 dequant scale; no bf16 cache.
    idx_kv_cache: pl.InOut[
        pl.Tensor[[IDX_CACHE_BLOCK_NUM_DYN, IDX_STORAGE_BLOCK_SIZE, 1, IDX_HEAD_DIM], pl.INT8]
    ],
    idx_kv_scale: pl.InOut[pl.Tensor[[IDX_CACHE_BLOCK_NUM_DYN, IDX_STORAGE_BLOCK_SIZE, 1, 1], pl.FP32]],
    idx_block_table: pl.Tensor[[B, IDX_CACHE_MAX_BLOCKS], pl.INT32],
    score: pl.Tensor[[B, S, SCORE_LEN], pl.FP32],
    topk_idxs: pl.Tensor[[B, S, SCORE_LEN], pl.INT32],
    position_ids: pl.Tensor[[B, S], pl.INT32],
    idx_slot_mapping: pl.Tensor[[B, S], pl.INT64],
    inner_state_slot_mapping: pl.Tensor[[B, S], pl.INT64],
    kv_seq_lens: pl.Tensor[[B], pl.INT32],
    offset: pl.Scalar[pl.INT32],
    late_dep: pl.Scalar[pl.TASK_ID],
    my_rank: pl.Scalar[pl.INT32],
    rope_swap_idx_t: pl.Tensor[[ROPE_ROW_TILE, ROPE_HEAD_DIM], pl.INT32],
    materialize_scores: pl.Scalar[pl.INT32],
):
    all_visible = indexer_all_visible(kv_seq_lens, position_ids, materialize_scores)
    if all_visible != 0:
        indexer_compressor(
            x,
            inner_kv,
            inner_compress_state,
            inner_compress_state_block_table,
            inner_wkv,
            inner_wgate,
            inner_ape,
            inner_norm_w,
            cmp_cos,
            cmp_sin,
            hadamard,
            idx_kv_cache,
            idx_kv_scale,
            position_ids,
            idx_slot_mapping,
            inner_state_slot_mapping,
            late_dep,
        )

        topk_idxs_flat_fast = pl.reshape(topk_idxs, [T, SCORE_LEN])
        with pl.at(
            level=pl.Level.CORE_GROUP, name_hint="all_visible_init", allow_early_resolve=True
        ) as init_tid:
            if TOPK_SINGLE_ROW:
                topk_idxs_flat_fast[0:T, :] = pl.full([T, SCORE_LEN], dtype=pl.INT32, value=-1)
            else:
                topk_idxs_flat_fast[0:T, 0:IDX_TOPK] = pl.full([T, IDX_TOPK], dtype=pl.INT32, value=-1)
        for query_slot in pl.spmd(
            QUERY_SLOTS, name_hint="all_visible_indices", deps=[init_tid], allow_early_resolve=True
        ):
            query_token = query_slot
            if TOKEN_SHARDED:
                query_token = pl.cast(my_rank, pl.INDEX) * QUERY_SLOTS + query_slot
            query_batch = query_token // S
            query_column = query_token - query_batch * S
            query_cache_len = pl.read(kv_seq_lens, [query_batch]) // COMPRESS_RATIO
            query_position = pl.read(position_ids, [query_batch, query_column])
            query_visible = pl.min(pl.min(query_cache_len, (query_position + 1) // COMPRESS_RATIO), SCORE_LEN)
            if query_visible > 0:
                indices = pl.arange(0, [1, IDX_TOPK], dtype=pl.INT32)
                valid_indices = pl.set_validshape(indices, 1, query_visible)
                offset_i32 = pl.cast(offset, pl.INT32)
                topk_idxs_flat_fast[query_token : query_token + 1, 0:IDX_TOPK] = pl.add(
                    valid_indices, offset_i32
                )
    else:
        qr_acc_pad = pl.create_tensor([QR_ACC_ROWS, IDX_N_HEADS * IDX_HEAD_DIM], dtype=pl.INT32)
        if BATCH_QUERY_PROJECTION:
            for ot in pl.spmd(
                IDX_N_HEADS * IDX_HEAD_DIM // Q_OUT_TILE,
                name_hint="idx_qr_proj_matmul",
                allow_early_resolve=True,
            ):
                o_base = ot * Q_OUT_TILE
                for ns in pl.range(0, Q_OUT_TILE, MM_N_TILE):
                    qr_acc = pl.create_tensor([MM_ROW_TILE, MM_N_TILE], dtype=pl.INT32)
                    for kb in pl.pipeline(0, Q_LORA // Q_TILE, stage=2):
                        q0 = kb * Q_TILE
                        qr_tile = pl.slice(qr, [T_PAD, Q_TILE], [0, q0], valid_shape=[T, Q_TILE])
                        wq_tile = wq_b[q0 : q0 + Q_TILE, o_base + ns : o_base + ns + MM_N_TILE]
                        qr_acc = pl.matmul_acc(qr_acc, qr_tile, wq_tile, init_cond=kb == 0)
                    qr_acc_pad[0:T_PAD, o_base + ns : o_base + ns + MM_N_TILE] = qr_acc
        else:
            for ot in pl.spmd(
                QUERY_SLOTS * (IDX_N_HEADS * IDX_HEAD_DIM // Q_OUT_TILE),
                name_hint="idx_qr_proj_matmul",
                allow_early_resolve=True,
            ):
                qproj_slot = ot // (IDX_N_HEADS * IDX_HEAD_DIM // Q_OUT_TILE)
                qproj_token = qproj_slot
                if TOKEN_SHARDED:
                    qproj_token = pl.cast(my_rank, pl.INDEX) * QUERY_SLOTS + qproj_slot
                qproj_column = ot % (IDX_N_HEADS * IDX_HEAD_DIM // Q_OUT_TILE)
                o_base = qproj_column * Q_OUT_TILE
                for ns in pl.range(0, Q_OUT_TILE, MM_N_TILE):
                    qr_acc = pl.create_tensor([MM_ROW_TILE, MM_N_TILE], dtype=pl.INT32)
                    for kb in pl.pipeline(0, Q_LORA // Q_TILE, stage=2):
                        q0 = kb * Q_TILE
                        qr_tile = pl.slice(qr, [T_PAD, Q_TILE], [qproj_token, q0], valid_shape=[1, Q_TILE])
                        wq_tile = wq_b[q0 : q0 + Q_TILE, o_base + ns : o_base + ns + MM_N_TILE]
                        qr_acc = pl.matmul_acc(qr_acc, qr_tile, wq_tile, init_cond=(kb == 0))
                    qr_acc_pad[
                        qproj_slot * T_PAD : qproj_slot * T_PAD + T_PAD, o_base + ns : o_base + ns + MM_N_TILE
                    ] = qr_acc
        qr_bf16 = pl.create_tensor([QUERY_SLOTS * IDX_N_HEADS, IDX_HEAD_DIM], dtype=pl.BF16)

        for ot in pl.spmd(
            QUERY_SLOTS * (IDX_N_HEADS * IDX_HEAD_DIM // Q_OUT_TILE),
            name_hint="idx_qr_dequant_rope",
            allow_early_resolve=True,
        ):
            qdeq_slot = ot // (IDX_N_HEADS * IDX_HEAD_DIM // Q_OUT_TILE)
            qdeq_token = qdeq_slot
            if TOKEN_SHARDED:
                qdeq_token = pl.cast(my_rank, pl.INDEX) * QUERY_SLOTS + qdeq_slot
            qdeq_column = ot % (IDX_N_HEADS * IDX_HEAD_DIM // Q_OUT_TILE)
            o_base = qdeq_column * Q_OUT_TILE
            o0 = qdeq_slot * IDX_N_HEADS + qdeq_column * (Q_OUT_TILE // IDX_HEAD_DIM)
            wq_scale = pl.reshape(wq_b_scale[o_base : o_base + Q_OUT_TILE], [1, Q_OUT_TILE])
            acc_fp32 = pl.cast(
                qr_acc_pad[
                    qdeq_slot * QR_ACC_ROW_STRIDE : qdeq_slot * QR_ACC_ROW_STRIDE + 1,
                    o_base : o_base + Q_OUT_TILE,
                ],
                target_type=pl.FP32,
                mode="none",
            )
            query_scale = pl.read(qr_scale, [qdeq_token, 0])
            qr_scaled = pl.mul(acc_fp32, query_scale)
            qr_dequant = pl.col_expand_mul(qr_scaled, wq_scale)
            qr_dequant_flat = pl.reshape(qr_dequant, [Q_OUT_TILE // IDX_HEAD_DIM, IDX_HEAD_DIM])
            batch_idx = qdeq_token // S
            rope_swap_idx = rope_swap_idx_t[0 : Q_OUT_TILE // IDX_HEAD_DIM, 0:ROPE_HEAD_DIM]
            cos_row = cos[qdeq_token : qdeq_token + 1, 0:ROPE_HEAD_DIM]
            sin_row = sin[qdeq_token : qdeq_token + 1, 0:ROPE_HEAD_DIM]
            qr_nope_slice = qr_dequant_flat[:, 0:IDX_NOPE_HEAD_DIM]
            qr_rope_slice = qr_dequant_flat[:, IDX_NOPE_HEAD_DIM:IDX_HEAD_DIM]
            qr_swapped = pl.gather(qr_rope_slice, dim=-1, index=rope_swap_idx)
            rope_direct = pl.col_expand_mul(qr_rope_slice, cos_row)
            rope_swapped = pl.col_expand_mul(qr_swapped, sin_row)
            rope_rot = pl.add(rope_direct, rope_swapped)
            qr_nope_bf16 = pl.cast(qr_nope_slice, target_type=pl.BF16, mode="rint")
            qr_rope_bf16 = pl.cast(rope_rot, target_type=pl.BF16, mode="rint")
            qr_vec = pl.concat(qr_nope_bf16, qr_rope_bf16)
            qr_bf16[o0 : o0 + Q_OUT_TILE // IDX_HEAD_DIM, :] = qr_vec

        # cube-only scope: q @ hadamard lands in GM, keeping the vector amax/quant below
        # in its own scope so the two run as separate cube and vector tasks.
        qh_acc_gm = pl.create_tensor([QUERY_SLOTS * IDX_N_HEADS, IDX_HEAD_DIM], dtype=pl.FP32)
        for idx in pl.spmd(
            QUERY_SLOTS * (IDX_N_HEADS // QH_MM_TILE),
            name_hint="qr_hadamard_matmul",
            allow_early_resolve=True,
        ):
            o0 = idx * QH_MM_TILE
            qh_acc = pl.matmul(qr_bf16[o0 : o0 + QH_MM_TILE, :], hadamard, out_dtype=pl.FP32)
            qh_acc_gm[o0 : o0 + QH_MM_TILE, :] = qh_acc

        qr_hadamard_i8 = pl.create_tensor([QUERY_SLOTS * IDX_N_HEADS, IDX_HEAD_DIM], dtype=pl.INT8)
        qr_hadamard_scale_dq = pl.create_tensor([QUERY_SLOTS * IDX_N_HEADS, 1], dtype=pl.FP32)
        for idx in pl.spmd(
            QUERY_SLOTS * (IDX_N_HEADS // QH_QUANT_TILE),
            name_hint="qr_hadamard_quant",
            allow_early_resolve=True,
        ):
            o0 = idx * QH_QUANT_TILE
            qh_amax = pl.full([1, QH_QUANT_TILE], dtype=pl.FP32, value=INT8_AMAX_EPS)
            for h0 in pl.range(0, IDX_HEAD_DIM, QH_HEAD_DIM_TILE):
                qh_a_f32 = qh_acc_gm[o0 : o0 + QH_QUANT_TILE, h0 : h0 + QH_HEAD_DIM_TILE]
                qh_a_abs = pl.abs(qh_a_f32)
                qh_a_max = pl.reshape(pl.row_max(qh_a_abs), [1, QH_QUANT_TILE])
                qh_amax = pl.maximum(qh_amax, qh_a_max)
            qh_scale_quant_row = pl.div(
                pl.full([1, QH_QUANT_TILE], dtype=pl.FP32, value=INT8_SCALE_MAX), qh_amax
            )
            qh_scale_dq = pl.reshape(pl.recip(qh_scale_quant_row), [QH_QUANT_TILE, 1])
            qr_hadamard_scale_dq[o0 : o0 + QH_QUANT_TILE, :] = qh_scale_dq
            qh_scale_quant = pl.reshape(qh_scale_quant_row, [QH_QUANT_TILE, 1])
            for h1 in pl.range(0, IDX_HEAD_DIM, QH_HEAD_DIM_TILE):
                qh_q_f32 = qh_acc_gm[o0 : o0 + QH_QUANT_TILE, h1 : h1 + QH_HEAD_DIM_TILE]
                qh_q_scaled = pl.row_expand_mul(qh_q_f32, qh_scale_quant)
                qh_q_i32 = pl.cast(qh_q_scaled, target_type=pl.INT32, mode="rint")
                qh_q_half = pl.cast(qh_q_i32, target_type=pl.FP16, mode="round")
                qh_i8 = pl.cast(qh_q_half, target_type=pl.INT8, mode="trunc", saturation_mode="on")
                qr_hadamard_i8[o0 : o0 + QH_QUANT_TILE, h1 : h1 + QH_HEAD_DIM_TILE] = qh_i8

        x_flat = pl.reshape(x, [T, D])
        weights = pl.create_tensor([T_PAD, IDX_N_HEADS], dtype=pl.FP32)
        weights_partial = pl.create_tensor([WEIGHTS_OK * MM_ROW_TILE, IDX_N_HEADS], dtype=pl.FP32)
        # Deferred behind the caller's rms_norm dummy barrier: qkv's qr_proj_matmul is the
        # critical path and must win the cores when rms_norm retires.
        with pl.spmd(WEIGHTS_OK, name_hint="weights_proj", deps=[late_dep]):
            kb = pl.tile.get_block_idx()
            k_base = kb * WEIGHTS_K_SLICE
            weights_acc = pl.create_tensor([MM_ROW_TILE, IDX_N_HEADS], dtype=pl.FP32)
            for db in pl.range(WEIGHTS_K_SLICE // D_TILE):
                d0 = k_base + db * D_TILE
                x_tile = pl.slice(
                    x_flat,
                    [MM_ROW_TILE, D_TILE],
                    [0, d0],
                    valid_shape=[pl.min(MM_ROW_TILE, T), D_TILE],
                )
                weights_proj_tile = weights_proj[d0 : d0 + D_TILE, :]
                weights_acc = pl.matmul_acc(weights_acc, x_tile, weights_proj_tile, init_cond=(db == 0))
            weights_partial[kb * MM_ROW_TILE : kb * MM_ROW_TILE + MM_ROW_TILE, :] = weights_acc

        with pl.at(
            level=pl.Level.CORE_GROUP,
            name_hint="weights_proj_reduce",
            allow_early_resolve=True,
        ):
            w_sum = weights_partial[0:MM_ROW_TILE, :]
            for kb in pl.unroll(1, WEIGHTS_OK):
                w_sum = pl.add(
                    w_sum,
                    weights_partial[kb * MM_ROW_TILE : kb * MM_ROW_TILE + MM_ROW_TILE, :],
                )
            weights[0:MM_ROW_TILE, :] = pl.mul(w_sum, WEIGHTS_SCALE)

        indexer_compressor(
            x,
            inner_kv,
            inner_compress_state,
            inner_compress_state_block_table,
            inner_wkv,
            inner_wgate,
            inner_ape,
            inner_norm_w,
            cmp_cos,
            cmp_sin,
            hadamard,
            idx_kv_cache,
            idx_kv_scale,
            position_ids,
            idx_slot_mapping,
            inner_state_slot_mapping,
            late_dep,
        )

        idx_block_num = pl.tensor.dim(idx_kv_cache, 0)
        kv_cache_i8_flat = pl.reshape(idx_kv_cache, [idx_block_num * IDX_STORAGE_BLOCK_SIZE, IDX_HEAD_DIM])
        kv_scale_flat = pl.reshape(idx_kv_scale, [idx_block_num * IDX_STORAGE_BLOCK_SIZE, 1])
        idx_block_table_flat = pl.reshape(idx_block_table, [B * IDX_CACHE_MAX_BLOCKS])
        score_flat = pl.reshape(score, [T, SCORE_LEN])
        # (token, head) row views: one 512B row load per chunk instead of 64 x 4B rows.
        qh_scale_flat = pl.reshape(qr_hadamard_scale_dq, [1, QUERY_SLOTS * IDX_N_HEADS])
        weights_flat = pl.reshape(weights, [1, T_PAD * IDX_N_HEADS])

        # A six-query request pairs adjacent rows against one resident KV group.
        # S8 scores the rank-owned row and other geometries keep single-query blocks.
        work_items = (QUERY_SLOTS // SCORE_QUERIES_PER_BLOCK) * REDUCE_NSPLIT
        worker_count = pl.min(work_items, pl.cast(pl.system.available_cluster_count(), pl.INDEX))
        for worker in pl.spmd(worker_count,
            name_hint="score",
            allow_early_resolve=True,
            optimizations=[pl.cross_core_slot(slot_num=SCORE_SLOT_NUM)],
        ):
            stride = pl.cast(pl.tile.get_block_num(), pl.INDEX)
            for split in pl.range(worker, work_items, stride):
                score_slot = (split // REDUCE_NSPLIT) * SCORE_QUERIES_PER_BLOCK
                score_split = split % REDUCE_NSPLIT
                t0 = score_slot
                if TOKEN_SHARDED:
                    t0 = pl.cast(my_rank, pl.INDEX) * QUERY_SLOTS + score_slot
                b = t0 // S
                s0 = t0 - b * S
                clen_b = pl.read(kv_seq_lens, [b]) // COMPRESS_RATIO
                pos_k = pl.read(position_ids, [b, s0])
                visible = pl.min(pl.min(clen_b, (pos_k + 1) // COMPRESS_RATIO), SCORE_LEN)
                group_visible = visible
                if SCORE_QUERIES_PER_BLOCK == 2:
                    next_pos = pl.read(position_ids, [b, s0 + 1])
                    next_visible = pl.min(pl.min(clen_b, (next_pos + 1) // COMPRESS_RATIO), SCORE_LEN)
                    group_visible = pl.max(visible, next_visible)
                cblk_g = (group_visible + REDUCE_TILE - 1) // REDUCE_TILE
                lane_iters = pl.max(cblk_g - score_split + REDUCE_NSPLIT - 1, 0) // REDUCE_NSPLIT
                group_iters = (lane_iters + SCORE_PAGE_GROUP - 1) // SCORE_PAGE_GROUP
                score_head0 = score_slot * IDX_N_HEADS
                qr_chunk = pl.slice(
                    qr_hadamard_i8, [SCORE_QUERIES_PER_BLOCK * IDX_N_HEADS, IDX_HEAD_DIM], [score_head0, 0]
                )
                for g_local in pl.pipeline(0, group_iters, stage=2):
                    page0 = g_local * SCORE_PAGE_GROUP
                    kv_group = pl.create_l1([SCORE_GROUP_TILE, IDX_HEAD_DIM], pl.INT8)
                    for pg in pl.unroll(SCORE_PAGE_GROUP):
                        page_idx = pl.min(page0 + pg, lane_iters - 1)
                        cb = score_split + page_idx * REDUCE_NSPLIT
                        idx_blk_id = pl.cast(
                            pl.read(idx_block_table_flat, [b * IDX_CACHE_MAX_BLOCKS + cb]),
                            pl.INDEX,
                        )
                        kv0 = idx_blk_id * IDX_STORAGE_BLOCK_SIZE
                        kv_group = pl.gather_row(
                            kv_group,
                            kv_cache_i8_flat,
                            [pg * REDUCE_TILE, 0],
                            [kv0, 0],
                            [REDUCE_TILE, IDX_HEAD_DIM],
                        )
                    score_acc_red = pl.matmul(kv_group, qr_chunk, out_dtype=pl.INT32, b_trans=True)
                    for aiv_id in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                        score_acc_shard = pl.aiv_shard(score_acc_red)
                        lane_page0 = page0 + pl.cast(aiv_id * SCORE_LANE_PAGES, pl.INDEX)
                        for query_offset in pl.unroll(SCORE_QUERIES_PER_BLOCK):
                            query = t0 + query_offset
                            query_lane_iters = lane_iters
                            head_offset = query_offset * IDX_N_HEADS
                            query_acc = pl.slice(score_acc_shard, [SCORE_LANE_TILE, IDX_N_HEADS], [0, head_offset])
                            if SCORE_QUERIES_PER_BLOCK == 2:
                                query_pos = pl.read(position_ids, [b, s0 + query_offset])
                                query_visible = pl.min(pl.min(clen_b, (query_pos + 1) // COMPRESS_RATIO), SCORE_LEN)
                                query_pages = (query_visible + REDUCE_TILE - 1) // REDUCE_TILE
                                query_lane_iters = pl.max(query_pages - score_split + REDUCE_NSPLIT - 1, 0) // REDUCE_NSPLIT
                            qh_scale_c = pl.slice(qh_scale_flat, [1, IDX_N_HEADS], [0, score_head0 + head_offset])
                            weights_c = pl.slice(weights_flat, [1, IDX_N_HEADS], [0, query * IDX_N_HEADS])
                            score_tile_red = pl.cast(query_acc, target_type=pl.FP32, mode="none")
                            score_tile_red = pl.col_expand_mul(score_tile_red, qh_scale_c)
                            relu_score_red = pl.maximum(score_tile_red, 0.0)
                            weighted_score_red = pl.col_expand_mul(relu_score_red, weights_c)
                            weighted_score_line = pl.reshape(pl.row_sum(weighted_score_red), [1, SCORE_LANE_TILE])
                            for lp in pl.unroll(SCORE_LANE_PAGES):
                                if lane_page0 + lp < query_lane_iters:
                                    cb_lane = score_split + (lane_page0 + lp) * REDUCE_NSPLIT
                                    lane_blk_id = pl.cast(
                                        pl.read(idx_block_table_flat, [b * IDX_CACHE_MAX_BLOCKS + cb_lane]),
                                        pl.INDEX,
                                    )
                                    kv0_lane = lane_blk_id * IDX_STORAGE_BLOCK_SIZE
                                    kv_dq_page = kv_scale_flat[kv0_lane : kv0_lane + REDUCE_TILE, :]
                                    r0 = lp * REDUCE_TILE
                                    kv_dq_line = pl.reshape(kv_dq_page, [1, REDUCE_TILE])
                                    page_score_s = pl.mul(weighted_score_line[:, r0 : r0 + REDUCE_TILE], kv_dq_line)
                                    cache0 = cb_lane * REDUCE_TILE
                                    score_flat[query : query + 1, cache0 : cache0 + REDUCE_TILE] = page_score_s

        topk_idxs_flat = pl.reshape(topk_idxs, [T, SCORE_LEN])

        # Top-k consumes only the query rows scored on this rank. The S8 token path
        # keeps other rows invalid; head-sharded widths produce all real query rows.
        if TOPK_SINGLE_ROW:
            with pl.at(
                level=pl.Level.CORE_GROUP, name_hint="topk_init", allow_early_resolve=True
            ) as topk_init_tid:
                topk_idxs_flat[0:T, :] = pl.full([T, SCORE_LEN], dtype=pl.INT32, value=-1)

            for _tk in pl.spmd(QUERY_SLOTS, name_hint="topk", allow_early_resolve=True, deps=[topk_init_tid]):
                t = _tk
                if TOKEN_SHARDED:
                    t = pl.cast(my_rank, pl.INDEX) * QUERY_SLOTS + _tk
                batch_idx = t // S
                token_s = t - batch_idx * S
                cache_len_b = pl.read(kv_seq_lens, [batch_idx]) // COMPRESS_RATIO
                pos_t = pl.read(position_ids, [batch_idx, token_s])
                visible_len_t = pl.min(pl.min(cache_len_b, (pos_t + 1) // COMPRESS_RATIO), SCORE_LEN)
                if visible_len_t > 0:
                    offset_i32 = pl.cast(offset, target_type=pl.INT32)
                    if visible_len_t <= IDX_TOPK:
                        topk_visible = pl.arange(0, [1, IDX_TOPK], dtype=pl.INT32)
                        topk_valid = pl.set_validshape(topk_visible, 1, visible_len_t)
                        topk_offset = pl.add(topk_valid, offset_i32)
                        topk_idxs_flat[t : t + 1, 0:IDX_TOPK] = topk_offset
                    else:
                        score_full_raw = score_flat[t : t + 1, 0:SCORE_LEN]
                        score_full = pl.fillpad(
                            pl.set_validshape(score_full_raw, 1, visible_len_t),
                            pad_value=pl.PadValue.min,
                        )
                        score_full = pl.maximum(score_full, FP32_NEG_INF)
                        idx_init = pl.arange(0, [1, SCORE_LEN], dtype=pl.UINT32)
                        sorted_full = pl.sort32(score_full, idx_init)
                        sorted_full = pl.mrgsort(sorted_full, block_len=64)
                        sorted_full = pl.mrgsort(sorted_full, block_len=256)
                        sorted_full = pl.mrgsort(sorted_full, block_len=1024)

                        # After the 1024 merge, the 4096-score row is two sorted 2048-score
                        # runs. sort32/mrgsort keeps score/index pairs interleaved, so the
                        # second 2048-score run starts at pair-lane offset 2 * 2048.
                        half0_candidates = sorted_full[:, 0:TOPK_PAIR_WIDTH]
                        half1_candidates = sorted_full[
                            :, TOPK_HALF_PAIR_OFFSET : TOPK_HALF_PAIR_OFFSET + TOPK_PAIR_WIDTH
                        ]
                        merged_candidates = pl.mrgsort(half0_candidates, half1_candidates)
                        topk_pairs = merged_candidates[:, 0:TOPK_PAIR_WIDTH]
                        topk_idxs_tile = pl.gather(
                            topk_pairs,
                            mask_pattern=pl.tile.MaskPattern.P1010,
                            output_dtype=pl.INT32,
                        )
                        valid_topk = pl.min(IDX_TOPK, visible_len_t)
                        topk_idxs_valid = pl.set_validshape(topk_idxs_tile, 1, valid_topk)
                        topk_idxs_flat[t : t + 1, 0:IDX_TOPK] = pl.add(topk_idxs_valid, offset_i32)
        else:
            topk_leaf_pairs = pl.create_tensor(
                [QUERY_SLOTS * TOPK_ARENA_ROWS, TOPK_PAIR_WIDTH], dtype=pl.FP32
            )
            with pl.at(
                level=pl.Level.CORE_GROUP, name_hint="topk_init", allow_early_resolve=True
            ) as topk_init_tid:
                topk_idxs_flat[0:T, 0:IDX_TOPK] = pl.full([T, IDX_TOPK], dtype=pl.INT32, value=-1)

            for leaf_block in pl.spmd(
                QUERY_SLOTS * TOPK_LEAF_BLOCKS, name_hint="topk_leaf", allow_early_resolve=True
            ):
                leaf_slot = leaf_block // TOPK_LEAF_BLOCKS
                leaf_lane = leaf_block % TOPK_LEAF_BLOCKS
                leaf_arena0 = leaf_slot * TOPK_ARENA_ROWS
                t = leaf_slot
                if TOKEN_SHARDED:
                    t = pl.cast(my_rank, pl.INDEX) * QUERY_SLOTS + leaf_slot
                batch_idx = t // S
                token_s = t - batch_idx * S
                cache_len_b = pl.read(kv_seq_lens, [batch_idx]) // COMPRESS_RATIO
                pos_t = pl.read(position_ids, [batch_idx, token_s])
                visible_len_t = pl.min(pl.min(cache_len_b, (pos_t + 1) // COMPRESS_RATIO), SCORE_LEN)
                leaf_count = (visible_len_t + TOPK_LEAF_LEN - 1) // TOPK_LEAF_LEN
                if visible_len_t > IDX_TOPK and leaf_count == 1 and leaf_lane < TOPK_RUN_COUNT:
                    # The existing arena holds the four candidate lists for the single leaf.
                    run_begin = leaf_lane * TOPK_RUN_SCORES
                    run_valid = pl.max(0, pl.min(TOPK_RUN_SCORES, visible_len_t - run_begin))
                    run_scores = pl.full([1, TOPK_RUN_SCORES], dtype=pl.FP32, value=FP32_NEG_INF)
                    if run_valid > 0:
                        run_raw = pl.slice(score_flat, [1, TOPK_RUN_SCORES], [t, run_begin])
                        run_masked = pl.fillpad(pl.set_validshape(run_raw, 1, run_valid), pad_value=pl.PadValue.min)
                        run_scores = pl.maximum(run_masked, FP32_NEG_INF)
                    run_idx = pl.arange(0, [1, TOPK_RUN_SCORES], dtype=pl.INT32)
                    run_idx = pl.add(run_idx, pl.cast(run_begin, target_type=pl.INT32))
                    run_sorted = pl.sort32(run_scores, pl.reinterpret_view(run_idx, pl.UINT32))
                    run_sorted = pl.mrgsort(run_sorted, block_len=64)
                    run_sorted = pl.mrgsort(run_sorted, block_len=256)
                    run_sorted = pl.mrgsort(run_sorted, block_len=1024)
                    run_row = leaf_arena0 + leaf_lane
                    topk_leaf_pairs[run_row:run_row + 1, 0:TOPK_PAIR_WIDTH] = run_sorted[:, 0:TOPK_PAIR_WIDTH]
                if leaf_count > 1:
                    for leaf in pl.range(leaf_lane, leaf_count, TOPK_LEAF_BLOCKS):
                        leaf_begin = leaf * TOPK_LEAF_LEN
                        leaf_valid = pl.min(TOPK_LEAF_LEN, visible_len_t - leaf_begin)
                        leaf_raw = score_flat[t : t + 1, leaf_begin : leaf_begin + TOPK_LEAF_LEN]
                        leaf_scores = pl.fillpad(
                            pl.set_validshape(leaf_raw, 1, leaf_valid),
                            pad_value=pl.PadValue.min,
                        )
                        leaf_scores = pl.maximum(leaf_scores, FP32_NEG_INF)
                        leaf_idx = pl.reinterpret_view(
                            pl.add(
                                pl.arange(0, [1, TOPK_LEAF_LEN], dtype=pl.INT32),
                                pl.cast(leaf_begin, target_type=pl.INT32),
                            ),
                            pl.UINT32,
                        )
                        leaf_sorted = pl.sort32(leaf_scores, leaf_idx)
                        leaf_sorted = pl.mrgsort(leaf_sorted, block_len=64)
                        leaf_sorted = pl.mrgsort(leaf_sorted, block_len=256)
                        leaf_sorted = pl.mrgsort(leaf_sorted, block_len=1024)
                        # Four sorted 2048-score runs; each run's top IDX_TOPK pairs lead it.
                        leaf_merged = pl.mrgsort(
                            leaf_sorted[:, 0:TOPK_PAIR_WIDTH],
                            leaf_sorted[:, TOPK_RUN_LANES : TOPK_RUN_LANES + TOPK_PAIR_WIDTH],
                            leaf_sorted[:, 2 * TOPK_RUN_LANES : 2 * TOPK_RUN_LANES + TOPK_PAIR_WIDTH],
                            leaf_sorted[:, 3 * TOPK_RUN_LANES : 3 * TOPK_RUN_LANES + TOPK_PAIR_WIDTH],
                        )
                        topk_leaf_pairs[leaf_arena0 + leaf : leaf_arena0 + leaf + 1, 0:TOPK_PAIR_WIDTH] = (
                            leaf_merged[:, 0:TOPK_PAIR_WIDTH]
                        )

            for _tk in pl.spmd(
                QUERY_SLOTS, name_hint="topk_merge", allow_early_resolve=True, deps=[topk_init_tid]
            ):
                merge_arena0 = _tk * TOPK_ARENA_ROWS
                t = _tk
                if TOKEN_SHARDED:
                    t = pl.cast(my_rank, pl.INDEX) * QUERY_SLOTS + _tk
                batch_idx = t // S
                token_s = t - batch_idx * S
                cache_len_b = pl.read(kv_seq_lens, [batch_idx]) // COMPRESS_RATIO
                pos_t = pl.read(position_ids, [batch_idx, token_s])
                visible_len_t = pl.min(pl.min(cache_len_b, (pos_t + 1) // COMPRESS_RATIO), SCORE_LEN)
                if visible_len_t > 0:
                    offset_i32 = pl.cast(offset, target_type=pl.INT32)
                    if visible_len_t <= IDX_TOPK:
                        merge_visible = pl.arange(0, [1, IDX_TOPK], dtype=pl.INT32)
                        merge_valid = pl.set_validshape(merge_visible, 1, visible_len_t)
                        merge_offset = pl.add(merge_valid, offset_i32)
                        topk_idxs_flat[t : t + 1, 0:IDX_TOPK] = merge_offset
                    else:
                        leaf_count = (visible_len_t + TOPK_LEAF_LEN - 1) // TOPK_LEAF_LEN
                        if leaf_count == 1:
                            single_merged = pl.mrgsort(
                                topk_leaf_pairs[merge_arena0 : merge_arena0 + 1, 0:TOPK_PAIR_WIDTH],
                                topk_leaf_pairs[merge_arena0 + 1 : merge_arena0 + 2, 0:TOPK_PAIR_WIDTH],
                                topk_leaf_pairs[merge_arena0 + 2 : merge_arena0 + 3, 0:TOPK_PAIR_WIDTH],
                                topk_leaf_pairs[merge_arena0 + 3 : merge_arena0 + 4, 0:TOPK_PAIR_WIDTH],
                            )
                            topk_leaf_pairs[merge_arena0 : merge_arena0 + 1, 0:TOPK_PAIR_WIDTH] = single_merged[
                                :, 0:TOPK_PAIR_WIDTH]
                        else:
                            merge_steps = (leaf_count + TOPK_MERGE_FANIN - 2) // TOPK_MERGE_FANIN
                            # The last step's missing inputs are most-negative lists.
                            pad_pairs = pl.full([1, TOPK_PAIR_WIDTH], dtype=pl.FP32, value=FP32_NEG_INF)
                            for pad_row in pl.range(leaf_count, 1 + merge_steps * TOPK_MERGE_FANIN):
                                topk_leaf_pairs[
                                    merge_arena0 + pad_row : merge_arena0 + pad_row + 1, 0:TOPK_PAIR_WIDTH
                                ] = pad_pairs
                            for step in pl.range(merge_steps):
                                row0 = 1 + step * TOPK_MERGE_FANIN
                                step_merged = pl.mrgsort(
                                    topk_leaf_pairs[merge_arena0 : merge_arena0 + 1, 0:TOPK_PAIR_WIDTH],
                                    topk_leaf_pairs[
                                        merge_arena0 + row0 : merge_arena0 + row0 + 1, 0:TOPK_PAIR_WIDTH
                                    ],
                                    topk_leaf_pairs[
                                        merge_arena0 + row0 + 1 : merge_arena0 + row0 + 2, 0:TOPK_PAIR_WIDTH
                                    ],
                                    topk_leaf_pairs[
                                        merge_arena0 + row0 + 2 : merge_arena0 + row0 + 3, 0:TOPK_PAIR_WIDTH
                                    ],
                                )
                                topk_leaf_pairs[merge_arena0 : merge_arena0 + 1, 0:TOPK_PAIR_WIDTH] = step_merged[
                                    :, 0:TOPK_PAIR_WIDTH
                                ]
                        final_pairs = topk_leaf_pairs[merge_arena0 : merge_arena0 + 1, 0:TOPK_PAIR_WIDTH]
                        topk_idxs_tile = pl.gather(
                            final_pairs,
                            mask_pattern=pl.tile.MaskPattern.P1010,
                            output_dtype=pl.INT32,
                        )
                        valid_topk = pl.min(IDX_TOPK, visible_len_t)
                        topk_idxs_valid = pl.set_validshape(topk_idxs_tile, 1, valid_topk)
                        topk_idxs_flat[t : t + 1, 0:IDX_TOPK] = pl.add(topk_idxs_valid, offset_i32)

    return score, topk_idxs


# Physical rank whose consecutive query range the standalone entry scores.
# The eight-query case distributes all rows across the configured TP ranks, and
# the golden below masks the rest to the untouched contract (score NEG_INF, idx -1).
TEST_MY_RANK = 0


@pl.jit.inline
def indexer_original_leaves(
    x: pl.Tensor[[B, S, D], pl.BF16],
    qr: pl.Tensor[[T, Q_LORA], pl.INT8],
    qr_scale: pl.Tensor[[T, 1], pl.FP32],
    wq_b: pl.Tensor[[Q_LORA, IDX_N_HEADS * IDX_HEAD_DIM], pl.INT8],
    wq_b_scale: pl.Tensor[[IDX_N_HEADS * IDX_HEAD_DIM], pl.FP32],
    weights_proj: pl.Tensor[[D, IDX_N_HEADS], pl.BF16],
    # Interleave-duplicated (j>>1) cos and sign-folded sin, built once by the caller:
    #   cos[j] = cos_half[j>>1];  sin[j] = sin_half[j>>1] * sign[j], sign = [-1,+1,...]
    cos: pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32],
    sin: pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32],
    cmp_cos: pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32],
    cmp_sin: pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32],
    hadamard: pl.Tensor[[IDX_HEAD_DIM, IDX_HEAD_DIM], pl.BF16],  # shared by q rotation and inner Compressor
    inner_kv: pl.Tensor[[B, S, INNER_HEAD_DIM], pl.FP32],
    inner_compress_state: pl.Tensor[
        [INNER_STATE_BLOCK_NUM_DYN, INNER_STATE_BLOCK_SIZE, INNER_STATE_DIM], pl.FP32
    ],
    inner_compress_state_block_table: pl.Tensor[[B, INNER_STATE_MAX_BLOCKS], pl.INT32],
    inner_wkv: pl.Tensor[[INNER_OUT_DIM, D], pl.BF16],
    inner_wgate: pl.Tensor[[INNER_OUT_DIM, D], pl.BF16],
    inner_ape: pl.Tensor[[COMPRESS_RATIO, INNER_OUT_DIM], pl.FP32],
    inner_norm_w: pl.Tensor[[INNER_HEAD_DIM], pl.BF16],
    # C8 indexer cache: INT8 KV (quant-on-write) + per-position FP32 dequant scale; no bf16 cache.
    idx_kv_cache: pl.InOut[
        pl.Tensor[[IDX_CACHE_BLOCK_NUM_DYN, IDX_STORAGE_BLOCK_SIZE, 1, IDX_HEAD_DIM], pl.INT8]
    ],
    idx_kv_scale: pl.InOut[pl.Tensor[[IDX_CACHE_BLOCK_NUM_DYN, IDX_STORAGE_BLOCK_SIZE, 1, 1], pl.FP32]],
    idx_block_table: pl.Tensor[[B, IDX_CACHE_MAX_BLOCKS], pl.INT32],
    score: pl.Tensor[[B, S, SCORE_LEN], pl.FP32],
    leaf_pairs: pl.Tensor[[QUERY_SLOTS*TOPK_ARENA_ROWS,TOPK_PAIR_WIDTH],pl.FP32],
    position_ids: pl.Tensor[[B, S], pl.INT32],
    idx_slot_mapping: pl.Tensor[[B, S], pl.INT64],
    inner_state_slot_mapping: pl.Tensor[[B, S], pl.INT64],
    kv_seq_lens: pl.Tensor[[B], pl.INT32],
    late_dep: pl.Scalar[pl.TASK_ID],
    my_rank: pl.Scalar[pl.INT32],
    rope_swap_idx_t: pl.Tensor[[ROPE_ROW_TILE, ROPE_HEAD_DIM], pl.INT32],
    owned_s6: pl.constexpr = False,
):
    qr_hadamard_i8 = pl.create_tensor([QUERY_SLOTS * IDX_N_HEADS, IDX_HEAD_DIM], dtype=pl.INT8)
    qr_hadamard_scale_dq = pl.create_tensor([QUERY_SLOTS * IDX_N_HEADS, 1], dtype=pl.FP32)
    weights = pl.create_tensor([T_PAD, IDX_N_HEADS], dtype=pl.FP32)
    if owned_s6:
        if my_rank < T:
            one_query_owner=pl.cast(my_rank,pl.INDEX)
            one_query_head=one_query_owner*IDX_N_HEADS
            one_qr_acc_pad = pl.create_tensor([T_PAD, IDX_N_HEADS * IDX_HEAD_DIM], dtype=pl.INT32)
            for one_ot in pl.spmd(
                IDX_N_HEADS * IDX_HEAD_DIM // Q_OUT_TILE,
                name_hint="idx_qr_proj_matmul",
                allow_early_resolve=True,
            ):
                one_o_base = one_ot * Q_OUT_TILE
                for one_ns in pl.range(0, Q_OUT_TILE, MM_N_TILE):
                    one_qr_acc = pl.create_tensor([MM_ROW_TILE, MM_N_TILE], dtype=pl.INT32)
                    for one_kb in pl.pipeline(0, Q_LORA // Q_TILE, stage=2):
                        one_q0 = one_kb * Q_TILE
                        one_qr_tile = pl.slice(qr, [T_PAD, Q_TILE], [one_query_owner, one_q0], valid_shape=[1, Q_TILE])
                        one_wq_tile = wq_b[one_q0 : one_q0 + Q_TILE, one_o_base + one_ns : one_o_base + one_ns + MM_N_TILE]
                        one_qr_acc = pl.matmul_acc(one_qr_acc, one_qr_tile, one_wq_tile, init_cond=one_kb == 0)
                    one_qr_acc_pad[0:T_PAD, one_o_base + one_ns : one_o_base + one_ns + MM_N_TILE] = one_qr_acc
            one_qr_bf16 = pl.create_tensor([IDX_N_HEADS, IDX_HEAD_DIM], dtype=pl.BF16)

            for one_ot in pl.spmd(
                IDX_N_HEADS * IDX_HEAD_DIM // Q_OUT_TILE,
                name_hint="idx_qr_dequant_rope",
                allow_early_resolve=True,
            ):
                one_qdeq_slot = pl.const(0,pl.INDEX)
                one_qdeq_token = one_query_owner
                one_qdeq_column = one_ot % (IDX_N_HEADS * IDX_HEAD_DIM // Q_OUT_TILE)
                one_o_base = one_qdeq_column * Q_OUT_TILE
                one_o0 = one_qdeq_slot * IDX_N_HEADS + one_qdeq_column * (Q_OUT_TILE // IDX_HEAD_DIM)
                one_wq_scale = pl.reshape(wq_b_scale[one_o_base : one_o_base + Q_OUT_TILE], [1, Q_OUT_TILE])
                one_acc_fp32 = pl.cast(
                    one_qr_acc_pad[
                        one_qdeq_slot * QR_ACC_ROW_STRIDE : one_qdeq_slot * QR_ACC_ROW_STRIDE + 1,
                        one_o_base : one_o_base + Q_OUT_TILE,
                    ],
                    target_type=pl.FP32,
                    mode="none",
                )
                one_query_scale = pl.read(qr_scale, [one_qdeq_token, 0])
                one_qr_scaled = pl.mul(one_acc_fp32, one_query_scale)
                one_qr_dequant = pl.col_expand_mul(one_qr_scaled, one_wq_scale)
                one_qr_dequant_flat = pl.reshape(one_qr_dequant, [Q_OUT_TILE // IDX_HEAD_DIM, IDX_HEAD_DIM])
                one_batch_idx = one_qdeq_token // S
                one_rope_swap_idx = rope_swap_idx_t[0 : Q_OUT_TILE // IDX_HEAD_DIM, 0:ROPE_HEAD_DIM]
                one_cos_row = cos[one_qdeq_token : one_qdeq_token + 1, 0:ROPE_HEAD_DIM]
                one_sin_row = sin[one_qdeq_token : one_qdeq_token + 1, 0:ROPE_HEAD_DIM]
                one_qr_nope_slice = one_qr_dequant_flat[:, 0:IDX_NOPE_HEAD_DIM]
                one_qr_rope_slice = one_qr_dequant_flat[:, IDX_NOPE_HEAD_DIM:IDX_HEAD_DIM]
                one_qr_swapped = pl.gather(one_qr_rope_slice, dim=-1, index=one_rope_swap_idx)
                one_rope_direct = pl.col_expand_mul(one_qr_rope_slice, one_cos_row)
                one_rope_swapped = pl.col_expand_mul(one_qr_swapped, one_sin_row)
                one_rope_rot = pl.add(one_rope_direct, one_rope_swapped)
                one_qr_nope_bf16 = pl.cast(one_qr_nope_slice, target_type=pl.BF16, mode="rint")
                one_qr_rope_bf16 = pl.cast(one_rope_rot, target_type=pl.BF16, mode="rint")
                one_qr_vec = pl.concat(one_qr_nope_bf16, one_qr_rope_bf16)
                one_qr_bf16[one_o0 : one_o0 + Q_OUT_TILE // IDX_HEAD_DIM, :] = one_qr_vec

            # cube-only scope: q @ hadamard lands in GM, keeping the vector amax/quant below
            # in its own scope so the two run as separate cube and vector tasks.
            one_qh_acc_gm = pl.create_tensor([IDX_N_HEADS, IDX_HEAD_DIM], dtype=pl.FP32)
            for one_idx in pl.spmd(
                IDX_N_HEADS // QH_MM_TILE,
                name_hint="qr_hadamard_matmul",
                allow_early_resolve=True,
            ):
                one_o0 = one_idx * QH_MM_TILE
                one_qh_acc = pl.matmul(one_qr_bf16[one_o0 : one_o0 + QH_MM_TILE, :], hadamard, out_dtype=pl.FP32)
                one_qh_acc_gm[one_o0 : one_o0 + QH_MM_TILE, :] = one_qh_acc

            for one_idx in pl.spmd(
                IDX_N_HEADS // QH_QUANT_TILE,
                name_hint="qr_hadamard_quant",
                allow_early_resolve=True,
            ):
                one_o0 = one_idx * QH_QUANT_TILE
                one_qh_amax = pl.full([1, QH_QUANT_TILE], dtype=pl.FP32, value=INT8_AMAX_EPS)
                for one_h0 in pl.range(0, IDX_HEAD_DIM, QH_HEAD_DIM_TILE):
                    one_qh_a_f32 = one_qh_acc_gm[one_o0 : one_o0 + QH_QUANT_TILE, one_h0 : one_h0 + QH_HEAD_DIM_TILE]
                    one_qh_a_abs = pl.abs(one_qh_a_f32)
                    one_qh_a_max = pl.reshape(pl.row_max(one_qh_a_abs), [1, QH_QUANT_TILE])
                    one_qh_amax = pl.maximum(one_qh_amax, one_qh_a_max)
                one_qh_scale_quant_row = pl.div(
                    pl.full([1, QH_QUANT_TILE], dtype=pl.FP32, value=INT8_SCALE_MAX), one_qh_amax
                )
                one_qh_scale_dq = pl.reshape(pl.recip(one_qh_scale_quant_row), [QH_QUANT_TILE, 1])
                qr_hadamard_scale_dq[one_query_head + one_o0 : one_query_head + one_o0 + QH_QUANT_TILE, :] = one_qh_scale_dq
                one_qh_scale_quant = pl.reshape(one_qh_scale_quant_row, [QH_QUANT_TILE, 1])
                for one_h1 in pl.range(0, IDX_HEAD_DIM, QH_HEAD_DIM_TILE):
                    one_qh_q_f32 = one_qh_acc_gm[one_o0 : one_o0 + QH_QUANT_TILE, one_h1 : one_h1 + QH_HEAD_DIM_TILE]
                    one_qh_q_scaled = pl.row_expand_mul(one_qh_q_f32, one_qh_scale_quant)
                    one_qh_q_i32 = pl.cast(one_qh_q_scaled, target_type=pl.INT32, mode="rint")
                    one_qh_q_half = pl.cast(one_qh_q_i32, target_type=pl.FP16, mode="round")
                    one_qh_i8 = pl.cast(one_qh_q_half, target_type=pl.INT8, mode="trunc", saturation_mode="on")
                    qr_hadamard_i8[one_query_head + one_o0 : one_query_head + one_o0 + QH_QUANT_TILE, one_h1 : one_h1 + QH_HEAD_DIM_TILE] = one_qh_i8

            one_x_flat = pl.reshape(x, [T, D])
            one_weights_partial = pl.create_tensor([WEIGHTS_OK * MM_ROW_TILE, IDX_N_HEADS], dtype=pl.FP32)
            # Deferred behind the caller's rms_norm dummy barrier: qkv's qr_proj_matmul is the
            # critical path and must win the cores when rms_norm retires.
            with pl.spmd(WEIGHTS_OK, name_hint="weights_proj", deps=[late_dep]):
                one_kb = pl.tile.get_block_idx()
                one_k_base = one_kb * WEIGHTS_K_SLICE
                one_weights_acc = pl.create_tensor([MM_ROW_TILE, IDX_N_HEADS], dtype=pl.FP32)
                for one_db in pl.range(WEIGHTS_K_SLICE // D_TILE):
                    one_d0 = one_k_base + one_db * D_TILE
                    one_x_tile = pl.slice(
                        one_x_flat,
                        [MM_ROW_TILE, D_TILE],
                        [one_query_owner, one_d0],
                        valid_shape=[1, D_TILE],
                    )
                    one_weights_proj_tile = weights_proj[one_d0 : one_d0 + D_TILE, :]
                    one_weights_acc = pl.matmul_acc(one_weights_acc, one_x_tile, one_weights_proj_tile, init_cond=(one_db == 0))
                one_weights_partial[one_kb * MM_ROW_TILE : one_kb * MM_ROW_TILE + MM_ROW_TILE, :] = one_weights_acc

            with pl.at(
                level=pl.Level.CORE_GROUP,
                name_hint="weights_proj_reduce",
                allow_early_resolve=True,
            ):
                one_w_sum = one_weights_partial[0:MM_ROW_TILE, :]
                for one_kb in pl.unroll(1, WEIGHTS_OK):
                    one_w_sum = pl.add(
                        one_w_sum,
                        one_weights_partial[one_kb * MM_ROW_TILE : one_kb * MM_ROW_TILE + MM_ROW_TILE, :],
                    )
                one_scaled_weights=pl.mul(one_w_sum, WEIGHTS_SCALE)
                weights[one_query_owner:one_query_owner+1,:]=pl.slice(one_scaled_weights, [1,IDX_N_HEADS], [0,0])

    else:
        qr_acc_pad = pl.create_tensor([QR_ACC_ROWS, IDX_N_HEADS * IDX_HEAD_DIM], dtype=pl.INT32)
        if BATCH_QUERY_PROJECTION:
            for ot in pl.spmd(
                IDX_N_HEADS * IDX_HEAD_DIM // Q_OUT_TILE,
                name_hint="idx_qr_proj_matmul",
                allow_early_resolve=True,
            ):
                o_base = ot * Q_OUT_TILE
                for ns in pl.range(0, Q_OUT_TILE, MM_N_TILE):
                    qr_acc = pl.create_tensor([MM_ROW_TILE, MM_N_TILE], dtype=pl.INT32)
                    for kb in pl.pipeline(0, Q_LORA // Q_TILE, stage=2):
                        q0 = kb * Q_TILE
                        qr_tile = pl.slice(qr, [T_PAD, Q_TILE], [0, q0], valid_shape=[T, Q_TILE])
                        wq_tile = wq_b[q0 : q0 + Q_TILE, o_base + ns : o_base + ns + MM_N_TILE]
                        qr_acc = pl.matmul_acc(qr_acc, qr_tile, wq_tile, init_cond=kb == 0)
                    qr_acc_pad[0:T_PAD, o_base + ns : o_base + ns + MM_N_TILE] = qr_acc
        else:
            for ot in pl.spmd(
                QUERY_SLOTS * (IDX_N_HEADS * IDX_HEAD_DIM // Q_OUT_TILE),
                name_hint="idx_qr_proj_matmul",
                allow_early_resolve=True,
            ):
                qproj_slot = ot // (IDX_N_HEADS * IDX_HEAD_DIM // Q_OUT_TILE)
                qproj_token = qproj_slot
                if TOKEN_SHARDED:
                    qproj_token = pl.cast(my_rank, pl.INDEX) * QUERY_SLOTS + qproj_slot
                qproj_column = ot % (IDX_N_HEADS * IDX_HEAD_DIM // Q_OUT_TILE)
                o_base = qproj_column * Q_OUT_TILE
                for ns in pl.range(0, Q_OUT_TILE, MM_N_TILE):
                    qr_acc = pl.create_tensor([MM_ROW_TILE, MM_N_TILE], dtype=pl.INT32)
                    for kb in pl.pipeline(0, Q_LORA // Q_TILE, stage=2):
                        q0 = kb * Q_TILE
                        qr_tile = pl.slice(qr, [T_PAD, Q_TILE], [qproj_token, q0], valid_shape=[1, Q_TILE])
                        wq_tile = wq_b[q0 : q0 + Q_TILE, o_base + ns : o_base + ns + MM_N_TILE]
                        qr_acc = pl.matmul_acc(qr_acc, qr_tile, wq_tile, init_cond=(kb == 0))
                    qr_acc_pad[
                        qproj_slot * T_PAD : qproj_slot * T_PAD + T_PAD, o_base + ns : o_base + ns + MM_N_TILE
                    ] = qr_acc
        qr_bf16 = pl.create_tensor([QUERY_SLOTS * IDX_N_HEADS, IDX_HEAD_DIM], dtype=pl.BF16)

        for ot in pl.spmd(
            QUERY_SLOTS * (IDX_N_HEADS * IDX_HEAD_DIM // Q_OUT_TILE),
            name_hint="idx_qr_dequant_rope",
            allow_early_resolve=True,
        ):
            qdeq_slot = ot // (IDX_N_HEADS * IDX_HEAD_DIM // Q_OUT_TILE)
            qdeq_token = qdeq_slot
            if TOKEN_SHARDED:
                qdeq_token = pl.cast(my_rank, pl.INDEX) * QUERY_SLOTS + qdeq_slot
            qdeq_column = ot % (IDX_N_HEADS * IDX_HEAD_DIM // Q_OUT_TILE)
            o_base = qdeq_column * Q_OUT_TILE
            o0 = qdeq_slot * IDX_N_HEADS + qdeq_column * (Q_OUT_TILE // IDX_HEAD_DIM)
            wq_scale = pl.reshape(wq_b_scale[o_base : o_base + Q_OUT_TILE], [1, Q_OUT_TILE])
            acc_fp32 = pl.cast(
                qr_acc_pad[
                    qdeq_slot * QR_ACC_ROW_STRIDE : qdeq_slot * QR_ACC_ROW_STRIDE + 1,
                    o_base : o_base + Q_OUT_TILE,
                ],
                target_type=pl.FP32,
                mode="none",
            )
            query_scale = pl.read(qr_scale, [qdeq_token, 0])
            qr_scaled = pl.mul(acc_fp32, query_scale)
            qr_dequant = pl.col_expand_mul(qr_scaled, wq_scale)
            qr_dequant_flat = pl.reshape(qr_dequant, [Q_OUT_TILE // IDX_HEAD_DIM, IDX_HEAD_DIM])
            batch_idx = qdeq_token // S
            rope_swap_idx = rope_swap_idx_t[0 : Q_OUT_TILE // IDX_HEAD_DIM, 0:ROPE_HEAD_DIM]
            cos_row = cos[qdeq_token : qdeq_token + 1, 0:ROPE_HEAD_DIM]
            sin_row = sin[qdeq_token : qdeq_token + 1, 0:ROPE_HEAD_DIM]
            qr_nope_slice = qr_dequant_flat[:, 0:IDX_NOPE_HEAD_DIM]
            qr_rope_slice = qr_dequant_flat[:, IDX_NOPE_HEAD_DIM:IDX_HEAD_DIM]
            qr_swapped = pl.gather(qr_rope_slice, dim=-1, index=rope_swap_idx)
            rope_direct = pl.col_expand_mul(qr_rope_slice, cos_row)
            rope_swapped = pl.col_expand_mul(qr_swapped, sin_row)
            rope_rot = pl.add(rope_direct, rope_swapped)
            qr_nope_bf16 = pl.cast(qr_nope_slice, target_type=pl.BF16, mode="rint")
            qr_rope_bf16 = pl.cast(rope_rot, target_type=pl.BF16, mode="rint")
            qr_vec = pl.concat(qr_nope_bf16, qr_rope_bf16)
            qr_bf16[o0 : o0 + Q_OUT_TILE // IDX_HEAD_DIM, :] = qr_vec

        # cube-only scope: q @ hadamard lands in GM, keeping the vector amax/quant below
        # in its own scope so the two run as separate cube and vector tasks.
        qh_acc_gm = pl.create_tensor([QUERY_SLOTS * IDX_N_HEADS, IDX_HEAD_DIM], dtype=pl.FP32)
        for idx in pl.spmd(
            QUERY_SLOTS * (IDX_N_HEADS // QH_MM_TILE),
            name_hint="qr_hadamard_matmul",
            allow_early_resolve=True,
        ):
            o0 = idx * QH_MM_TILE
            qh_acc = pl.matmul(qr_bf16[o0 : o0 + QH_MM_TILE, :], hadamard, out_dtype=pl.FP32)
            qh_acc_gm[o0 : o0 + QH_MM_TILE, :] = qh_acc

        for idx in pl.spmd(
            QUERY_SLOTS * (IDX_N_HEADS // QH_QUANT_TILE),
            name_hint="qr_hadamard_quant",
            allow_early_resolve=True,
        ):
            o0 = idx * QH_QUANT_TILE
            qh_amax = pl.full([1, QH_QUANT_TILE], dtype=pl.FP32, value=INT8_AMAX_EPS)
            for h0 in pl.range(0, IDX_HEAD_DIM, QH_HEAD_DIM_TILE):
                qh_a_f32 = qh_acc_gm[o0 : o0 + QH_QUANT_TILE, h0 : h0 + QH_HEAD_DIM_TILE]
                qh_a_abs = pl.abs(qh_a_f32)
                qh_a_max = pl.reshape(pl.row_max(qh_a_abs), [1, QH_QUANT_TILE])
                qh_amax = pl.maximum(qh_amax, qh_a_max)
            qh_scale_quant_row = pl.div(
                pl.full([1, QH_QUANT_TILE], dtype=pl.FP32, value=INT8_SCALE_MAX), qh_amax
            )
            qh_scale_dq = pl.reshape(pl.recip(qh_scale_quant_row), [QH_QUANT_TILE, 1])
            qr_hadamard_scale_dq[o0 : o0 + QH_QUANT_TILE, :] = qh_scale_dq
            qh_scale_quant = pl.reshape(qh_scale_quant_row, [QH_QUANT_TILE, 1])
            for h1 in pl.range(0, IDX_HEAD_DIM, QH_HEAD_DIM_TILE):
                qh_q_f32 = qh_acc_gm[o0 : o0 + QH_QUANT_TILE, h1 : h1 + QH_HEAD_DIM_TILE]
                qh_q_scaled = pl.row_expand_mul(qh_q_f32, qh_scale_quant)
                qh_q_i32 = pl.cast(qh_q_scaled, target_type=pl.INT32, mode="rint")
                qh_q_half = pl.cast(qh_q_i32, target_type=pl.FP16, mode="round")
                qh_i8 = pl.cast(qh_q_half, target_type=pl.INT8, mode="trunc", saturation_mode="on")
                qr_hadamard_i8[o0 : o0 + QH_QUANT_TILE, h1 : h1 + QH_HEAD_DIM_TILE] = qh_i8

        x_flat = pl.reshape(x, [T, D])
        weights_partial = pl.create_tensor([WEIGHTS_OK * MM_ROW_TILE, IDX_N_HEADS], dtype=pl.FP32)
        # Deferred behind the caller's rms_norm dummy barrier: qkv's qr_proj_matmul is the
        # critical path and must win the cores when rms_norm retires.
        with pl.spmd(WEIGHTS_OK, name_hint="weights_proj", deps=[late_dep]):
            kb = pl.tile.get_block_idx()
            k_base = kb * WEIGHTS_K_SLICE
            weights_acc = pl.create_tensor([MM_ROW_TILE, IDX_N_HEADS], dtype=pl.FP32)
            for db in pl.range(WEIGHTS_K_SLICE // D_TILE):
                d0 = k_base + db * D_TILE
                x_tile = pl.slice(
                    x_flat,
                    [MM_ROW_TILE, D_TILE],
                    [0, d0],
                    valid_shape=[pl.min(MM_ROW_TILE, T), D_TILE],
                )
                weights_proj_tile = weights_proj[d0 : d0 + D_TILE, :]
                weights_acc = pl.matmul_acc(weights_acc, x_tile, weights_proj_tile, init_cond=(db == 0))
            weights_partial[kb * MM_ROW_TILE : kb * MM_ROW_TILE + MM_ROW_TILE, :] = weights_acc

        with pl.at(
            level=pl.Level.CORE_GROUP,
            name_hint="weights_proj_reduce",
            allow_early_resolve=True,
        ):
            w_sum = weights_partial[0:MM_ROW_TILE, :]
            for kb in pl.unroll(1, WEIGHTS_OK):
                w_sum = pl.add(
                    w_sum,
                    weights_partial[kb * MM_ROW_TILE : kb * MM_ROW_TILE + MM_ROW_TILE, :],
                )
            weights[0:MM_ROW_TILE, :] = pl.mul(w_sum, WEIGHTS_SCALE)


    indexer_compressor(
        x,
        inner_kv,
        inner_compress_state,
        inner_compress_state_block_table,
        inner_wkv,
        inner_wgate,
        inner_ape,
        inner_norm_w,
        cmp_cos,
        cmp_sin,
        hadamard,
        idx_kv_cache,
        idx_kv_scale,
        position_ids,
        idx_slot_mapping,
        inner_state_slot_mapping,
        late_dep,
    )

    idx_block_num = pl.tensor.dim(idx_kv_cache, 0)
    kv_cache_i8_flat = pl.reshape(idx_kv_cache, [idx_block_num * IDX_STORAGE_BLOCK_SIZE, IDX_HEAD_DIM])
    kv_scale_flat = pl.reshape(idx_kv_scale, [idx_block_num * IDX_STORAGE_BLOCK_SIZE, 1])
    idx_block_table_flat = pl.reshape(idx_block_table, [B * IDX_CACHE_MAX_BLOCKS])
    score_flat = pl.reshape(score, [T, SCORE_LEN])
    # (token, head) row views: one 512B row load per chunk instead of 64 x 4B rows.
    qh_scale_flat = pl.reshape(qr_hadamard_scale_dq, [1, QUERY_SLOTS * IDX_N_HEADS])
    weights_flat = pl.reshape(weights, [1, T_PAD * IDX_N_HEADS])

    if owned_s6:
        if my_rank < T:
            # A six-owned_query request pairs adjacent rows against one resident KV owned_group.
            # S8 scores the rank-owned row and other geometries keep single-owned_query blocks.
            for owned_split in pl.spmd(
                (1 // 1) * 24,
                name_hint="score",
                allow_early_resolve=True,
                optimizations=[pl.cross_core_slot(slot_num=SCORE_SLOT_NUM)],
            ):
                owned_score_slot = (owned_split // 24) * 1
                owned_score_split = owned_split % 24
                if owned_s6:
                    owned_score_slot = pl.cast(my_rank, pl.INDEX)
                owned_t0 = owned_score_slot
                if TOKEN_SHARDED:
                    owned_t0 = pl.cast(my_rank, pl.INDEX) * QUERY_SLOTS + owned_score_slot
                owned_b = owned_t0 // S
                owned_s0 = owned_t0 - owned_b * S
                owned_clen_b = pl.read(kv_seq_lens, [owned_b]) // COMPRESS_RATIO
                owned_pos_k = pl.read(position_ids, [owned_b, owned_s0])
                owned_visible = pl.min(pl.min(owned_clen_b, (owned_pos_k + 1) // COMPRESS_RATIO), SCORE_LEN)
                owned_group_visible = owned_visible
                if 1 == 2:
                    owned_next_pos = pl.read(position_ids, [owned_b, owned_s0 + 1])
                    owned_next_visible = pl.min(pl.min(owned_clen_b, (owned_next_pos + 1) // COMPRESS_RATIO), SCORE_LEN)
                    owned_group_visible = pl.max(owned_visible, owned_next_visible)
                owned_cblk_g = (owned_group_visible + REDUCE_TILE - 1) // REDUCE_TILE
                owned_lane_iters = pl.max(owned_cblk_g - owned_score_split + 24 - 1, 0) // 24
                owned_group_iters = (owned_lane_iters + SCORE_PAGE_GROUP - 1) // SCORE_PAGE_GROUP
                if owned_s6:
                    owned_logical_groups = (owned_cblk_g + SCORE_PAGE_GROUP - 1) // SCORE_PAGE_GROUP
                    owned_group_iters = pl.max(owned_logical_groups - owned_score_split + 24 - 1, 0) // 24
                owned_score_head0 = owned_score_slot * IDX_N_HEADS
                owned_qr_chunk = pl.slice(
                    qr_hadamard_i8, [1 * IDX_N_HEADS, IDX_HEAD_DIM], [owned_score_head0, 0]
                )
                for owned_g_local in pl.pipeline(0, owned_group_iters, stage=2):
                    owned_page0 = owned_g_local * SCORE_PAGE_GROUP
                    owned_kv_group = pl.create_l1([SCORE_GROUP_TILE, IDX_HEAD_DIM], pl.INT8)
                    for owned_pg in pl.unroll(SCORE_PAGE_GROUP):
                        owned_page_idx = pl.min(owned_page0 + owned_pg, owned_lane_iters - 1)
                        owned_cb = owned_score_split + owned_page_idx * 24
                        if owned_s6:
                            owned_group = owned_score_split + owned_g_local * 24
                            owned_cb = pl.min(owned_group * SCORE_PAGE_GROUP + owned_pg, owned_cblk_g - 1)
                        owned_idx_blk_id = pl.cast(
                            pl.read(idx_block_table_flat, [owned_b * IDX_CACHE_MAX_BLOCKS + owned_cb]),
                            pl.INDEX,
                        )
                        owned_kv0 = owned_idx_blk_id * IDX_STORAGE_BLOCK_SIZE
                        owned_kv_group = pl.gather_row(
                            owned_kv_group,
                            kv_cache_i8_flat,
                            [owned_pg * REDUCE_TILE, 0],
                            [owned_kv0, 0],
                            [REDUCE_TILE, IDX_HEAD_DIM],
                        )
                    owned_score_acc_red = pl.matmul(owned_kv_group, owned_qr_chunk, out_dtype=pl.INT32, b_trans=True)
                    for owned_aiv_id in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                        owned_score_acc_shard = pl.aiv_shard(owned_score_acc_red)
                        owned_lane_page0 = owned_page0 + pl.cast(owned_aiv_id * SCORE_LANE_PAGES, pl.INDEX)
                        for owned_query_offset in pl.unroll(1):
                            owned_query = owned_t0 + owned_query_offset
                            owned_query_lane_iters = owned_lane_iters
                            owned_head_offset = owned_query_offset * IDX_N_HEADS
                            owned_query_acc = pl.slice(owned_score_acc_shard, [SCORE_LANE_TILE, IDX_N_HEADS], [0, owned_head_offset])
                            if 1 == 2:
                                owned_query_pos = pl.read(position_ids, [owned_b, owned_s0 + owned_query_offset])
                                owned_query_visible = pl.min(pl.min(owned_clen_b, (owned_query_pos + 1) // COMPRESS_RATIO), SCORE_LEN)
                                owned_query_pages = (owned_query_visible + REDUCE_TILE - 1) // REDUCE_TILE
                                owned_query_lane_iters = pl.max(owned_query_pages - owned_score_split + 24 - 1, 0) // 24
                            owned_qh_scale_c = pl.slice(qh_scale_flat, [1, IDX_N_HEADS], [0, owned_score_head0 + owned_head_offset])
                            owned_weights_c = pl.slice(weights_flat, [1, IDX_N_HEADS], [0, owned_query * IDX_N_HEADS])
                            owned_score_tile_red = pl.cast(owned_query_acc, target_type=pl.FP32, mode="none")
                            owned_score_tile_red = pl.col_expand_mul(owned_score_tile_red, owned_qh_scale_c)
                            owned_relu_score_red = pl.maximum(owned_score_tile_red, 0.0)
                            owned_weighted_score_red = pl.col_expand_mul(owned_relu_score_red, owned_weights_c)
                            owned_weighted_score_line = pl.reshape(pl.row_sum(owned_weighted_score_red), [1, SCORE_LANE_TILE])
                            for owned_lp in pl.unroll(SCORE_LANE_PAGES):
                                owned_cb_lane = owned_score_split + (owned_lane_page0 + owned_lp) * 24
                                owned_write_page = owned_lane_page0 + owned_lp < owned_query_lane_iters
                                if owned_s6:
                                    owned_cb_lane = (owned_score_split + owned_g_local * 24) * SCORE_PAGE_GROUP + owned_aiv_id * SCORE_LANE_PAGES + owned_lp
                                    owned_write_page = owned_cb_lane < owned_cblk_g
                                if owned_write_page:
                                    owned_lane_blk_id = pl.cast(
                                        pl.read(idx_block_table_flat, [owned_b * IDX_CACHE_MAX_BLOCKS + owned_cb_lane]),
                                        pl.INDEX,
                                    )
                                    owned_kv0_lane = owned_lane_blk_id * IDX_STORAGE_BLOCK_SIZE
                                    owned_kv_dq_page = kv_scale_flat[owned_kv0_lane : owned_kv0_lane + REDUCE_TILE, :]
                                    owned_r0 = owned_lp * REDUCE_TILE
                                    owned_kv_dq_line = pl.reshape(owned_kv_dq_page, [1, REDUCE_TILE])
                                    owned_page_score_s = pl.mul(owned_weighted_score_line[:, owned_r0 : owned_r0 + REDUCE_TILE], owned_kv_dq_line)
                                    owned_cache0 = owned_cb_lane * REDUCE_TILE
                                    score_flat[owned_query : owned_query + 1, owned_cache0 : owned_cache0 + REDUCE_TILE] = owned_page_score_s

            for owned_leaf_block in pl.spmd(
                1 * TOPK_LEAF_BLOCKS, name_hint="topk_leaf", allow_early_resolve=True
            ):
                owned_leaf_slot = owned_leaf_block // TOPK_LEAF_BLOCKS
                owned_leaf_lane = owned_leaf_block % TOPK_LEAF_BLOCKS
                if owned_s6:
                    owned_leaf_slot = pl.cast(my_rank, pl.INDEX)
                owned_leaf_arena0 = owned_leaf_slot * TOPK_ARENA_ROWS
                owned_t = owned_leaf_slot
                if TOKEN_SHARDED:
                    owned_t = pl.cast(my_rank, pl.INDEX) * QUERY_SLOTS + owned_leaf_slot
                owned_batch_idx = owned_t // S
                owned_token_s = owned_t - owned_batch_idx * S
                owned_cache_len_b = pl.read(kv_seq_lens, [owned_batch_idx]) // COMPRESS_RATIO
                owned_pos_t = pl.read(position_ids, [owned_batch_idx, owned_token_s])
                owned_visible_len_t = pl.min(pl.min(owned_cache_len_b, (owned_pos_t + 1) // COMPRESS_RATIO), SCORE_LEN)
                owned_leaf_count = (owned_visible_len_t + TOPK_LEAF_LEN - 1) // TOPK_LEAF_LEN
                if owned_visible_len_t > IDX_TOPK and owned_leaf_count == 1 and owned_leaf_lane < TOPK_RUN_COUNT:
                    # The existing arena holds the four candidate lists for the single owned_leaf.
                    owned_run_begin = owned_leaf_lane * TOPK_RUN_SCORES
                    owned_run_valid = pl.max(0, pl.min(TOPK_RUN_SCORES, owned_visible_len_t - owned_run_begin))
                    owned_run_scores = pl.full([1, TOPK_RUN_SCORES], dtype=pl.FP32, value=FP32_NEG_INF)
                    if owned_run_valid > 0:
                        owned_run_raw = pl.slice(score_flat, [1, TOPK_RUN_SCORES], [owned_t, owned_run_begin])
                        owned_run_masked = pl.fillpad(pl.set_validshape(owned_run_raw, 1, owned_run_valid), pad_value=pl.PadValue.min)
                        owned_run_scores = pl.maximum(owned_run_masked, FP32_NEG_INF)
                    owned_run_idx = pl.arange(0, [1, TOPK_RUN_SCORES], dtype=pl.INT32)
                    owned_run_idx = pl.add(owned_run_idx, pl.cast(owned_run_begin, target_type=pl.INT32))
                    owned_run_sorted = pl.sort32(owned_run_scores, pl.reinterpret_view(owned_run_idx, pl.UINT32))
                    owned_run_sorted = pl.mrgsort(owned_run_sorted, block_len=64)
                    owned_run_sorted = pl.mrgsort(owned_run_sorted, block_len=256)
                    owned_run_sorted = pl.mrgsort(owned_run_sorted, block_len=1024)
                    owned_run_row = owned_leaf_arena0 + owned_leaf_lane
                    leaf_pairs[owned_run_row:owned_run_row + 1, 0:TOPK_PAIR_WIDTH] = owned_run_sorted[:, 0:TOPK_PAIR_WIDTH]
                if owned_leaf_count > 1:
                    for owned_leaf in pl.range(owned_leaf_lane, owned_leaf_count, TOPK_LEAF_BLOCKS):
                        owned_leaf_begin = owned_leaf * TOPK_LEAF_LEN
                        owned_leaf_valid = pl.min(TOPK_LEAF_LEN, owned_visible_len_t - owned_leaf_begin)
                        owned_leaf_raw = score_flat[owned_t : owned_t + 1, owned_leaf_begin : owned_leaf_begin + TOPK_LEAF_LEN]
                        owned_leaf_scores = pl.fillpad(
                            pl.set_validshape(owned_leaf_raw, 1, owned_leaf_valid),
                            pad_value=pl.PadValue.min,
                        )
                        owned_leaf_scores = pl.maximum(owned_leaf_scores, FP32_NEG_INF)
                        owned_leaf_idx = pl.reinterpret_view(
                            pl.add(
                                pl.arange(0, [1, TOPK_LEAF_LEN], dtype=pl.INT32),
                                pl.cast(owned_leaf_begin, target_type=pl.INT32),
                            ),
                            pl.UINT32,
                        )
                        owned_leaf_sorted = pl.sort32(owned_leaf_scores, owned_leaf_idx)
                        owned_leaf_sorted = pl.mrgsort(owned_leaf_sorted, block_len=64)
                        owned_leaf_sorted = pl.mrgsort(owned_leaf_sorted, block_len=256)
                        owned_leaf_sorted = pl.mrgsort(owned_leaf_sorted, block_len=1024)
                        # Four sorted 2048-score runs; each run's top IDX_TOPK pairs lead it.
                        owned_leaf_merged = pl.mrgsort(
                            owned_leaf_sorted[:, 0:TOPK_PAIR_WIDTH],
                            owned_leaf_sorted[:, TOPK_RUN_LANES : TOPK_RUN_LANES + TOPK_PAIR_WIDTH],
                            owned_leaf_sorted[:, 2 * TOPK_RUN_LANES : 2 * TOPK_RUN_LANES + TOPK_PAIR_WIDTH],
                            owned_leaf_sorted[:, 3 * TOPK_RUN_LANES : 3 * TOPK_RUN_LANES + TOPK_PAIR_WIDTH],
                        )
                        leaf_pairs[owned_leaf_arena0 + owned_leaf : owned_leaf_arena0 + owned_leaf + 1, 0:TOPK_PAIR_WIDTH] = (
                            owned_leaf_merged[:, 0:TOPK_PAIR_WIDTH]
                        )

    else:
        # A six-query request pairs adjacent rows against one resident KV group.
        # S8 scores the rank-owned row and other geometries keep single-query blocks.
        work_items = (QUERY_SLOTS // SCORE_QUERIES_PER_BLOCK) * REDUCE_NSPLIT
        worker_count = pl.min(work_items, pl.cast(pl.system.available_cluster_count(), pl.INDEX))
        for worker in pl.spmd(worker_count,
            name_hint="score",
            allow_early_resolve=True,
            optimizations=[pl.cross_core_slot(slot_num=SCORE_SLOT_NUM)],
        ):
            stride = pl.cast(pl.tile.get_block_num(), pl.INDEX)
            for split in pl.range(worker, work_items, stride):
                score_slot = (split // REDUCE_NSPLIT) * SCORE_QUERIES_PER_BLOCK
                score_split = split % REDUCE_NSPLIT
                t0 = score_slot
                if TOKEN_SHARDED:
                    t0 = pl.cast(my_rank, pl.INDEX) * QUERY_SLOTS + score_slot
                b = t0 // S
                s0 = t0 - b * S
                clen_b = pl.read(kv_seq_lens, [b]) // COMPRESS_RATIO
                pos_k = pl.read(position_ids, [b, s0])
                visible = pl.min(pl.min(clen_b, (pos_k + 1) // COMPRESS_RATIO), SCORE_LEN)
                group_visible = visible
                if SCORE_QUERIES_PER_BLOCK == 2:
                    next_pos = pl.read(position_ids, [b, s0 + 1])
                    next_visible = pl.min(pl.min(clen_b, (next_pos + 1) // COMPRESS_RATIO), SCORE_LEN)
                    group_visible = pl.max(visible, next_visible)
                cblk_g = (group_visible + REDUCE_TILE - 1) // REDUCE_TILE
                lane_iters = pl.max(cblk_g - score_split + REDUCE_NSPLIT - 1, 0) // REDUCE_NSPLIT
                group_iters = (lane_iters + SCORE_PAGE_GROUP - 1) // SCORE_PAGE_GROUP
                score_head0 = score_slot * IDX_N_HEADS
                qr_chunk = pl.slice(
                    qr_hadamard_i8, [SCORE_QUERIES_PER_BLOCK * IDX_N_HEADS, IDX_HEAD_DIM], [score_head0, 0]
                )
                for g_local in pl.pipeline(0, group_iters, stage=2):
                    page0 = g_local * SCORE_PAGE_GROUP
                    kv_group = pl.create_l1([SCORE_GROUP_TILE, IDX_HEAD_DIM], pl.INT8)
                    for pg in pl.unroll(SCORE_PAGE_GROUP):
                        page_idx = pl.min(page0 + pg, lane_iters - 1)
                        cb = score_split + page_idx * REDUCE_NSPLIT
                        idx_blk_id = pl.cast(
                            pl.read(idx_block_table_flat, [b * IDX_CACHE_MAX_BLOCKS + cb]),
                            pl.INDEX,
                        )
                        kv0 = idx_blk_id * IDX_STORAGE_BLOCK_SIZE
                        kv_group = pl.gather_row(
                            kv_group,
                            kv_cache_i8_flat,
                            [pg * REDUCE_TILE, 0],
                            [kv0, 0],
                            [REDUCE_TILE, IDX_HEAD_DIM],
                        )
                    score_acc_red = pl.matmul(kv_group, qr_chunk, out_dtype=pl.INT32, b_trans=True)
                    for aiv_id in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                        score_acc_shard = pl.aiv_shard(score_acc_red)
                        lane_page0 = page0 + pl.cast(aiv_id * SCORE_LANE_PAGES, pl.INDEX)
                        for query_offset in pl.unroll(SCORE_QUERIES_PER_BLOCK):
                            query = t0 + query_offset
                            query_lane_iters = lane_iters
                            head_offset = query_offset * IDX_N_HEADS
                            query_acc = pl.slice(score_acc_shard, [SCORE_LANE_TILE, IDX_N_HEADS], [0, head_offset])
                            if SCORE_QUERIES_PER_BLOCK == 2:
                                query_pos = pl.read(position_ids, [b, s0 + query_offset])
                                query_visible = pl.min(pl.min(clen_b, (query_pos + 1) // COMPRESS_RATIO), SCORE_LEN)
                                query_pages = (query_visible + REDUCE_TILE - 1) // REDUCE_TILE
                                query_lane_iters = pl.max(query_pages - score_split + REDUCE_NSPLIT - 1, 0) // REDUCE_NSPLIT
                            qh_scale_c = pl.slice(qh_scale_flat, [1, IDX_N_HEADS], [0, score_head0 + head_offset])
                            weights_c = pl.slice(weights_flat, [1, IDX_N_HEADS], [0, query * IDX_N_HEADS])
                            score_tile_red = pl.cast(query_acc, target_type=pl.FP32, mode="none")
                            score_tile_red = pl.col_expand_mul(score_tile_red, qh_scale_c)
                            relu_score_red = pl.maximum(score_tile_red, 0.0)
                            weighted_score_red = pl.col_expand_mul(relu_score_red, weights_c)
                            weighted_score_line = pl.reshape(pl.row_sum(weighted_score_red), [1, SCORE_LANE_TILE])
                            for lp in pl.unroll(SCORE_LANE_PAGES):
                                if lane_page0 + lp < query_lane_iters:
                                    cb_lane = score_split + (lane_page0 + lp) * REDUCE_NSPLIT
                                    lane_blk_id = pl.cast(
                                        pl.read(idx_block_table_flat, [b * IDX_CACHE_MAX_BLOCKS + cb_lane]),
                                        pl.INDEX,
                                    )
                                    kv0_lane = lane_blk_id * IDX_STORAGE_BLOCK_SIZE
                                    kv_dq_page = kv_scale_flat[kv0_lane : kv0_lane + REDUCE_TILE, :]
                                    r0 = lp * REDUCE_TILE
                                    kv_dq_line = pl.reshape(kv_dq_page, [1, REDUCE_TILE])
                                    page_score_s = pl.mul(weighted_score_line[:, r0 : r0 + REDUCE_TILE], kv_dq_line)
                                    cache0 = cb_lane * REDUCE_TILE
                                    score_flat[query : query + 1, cache0 : cache0 + REDUCE_TILE] = page_score_s

        for leaf_block in pl.spmd(
            QUERY_SLOTS * TOPK_LEAF_BLOCKS, name_hint="topk_leaf", allow_early_resolve=True
        ):
            leaf_slot = leaf_block // TOPK_LEAF_BLOCKS
            leaf_lane = leaf_block % TOPK_LEAF_BLOCKS
            leaf_arena0 = leaf_slot * TOPK_ARENA_ROWS
            t = leaf_slot
            if TOKEN_SHARDED:
                t = pl.cast(my_rank, pl.INDEX) * QUERY_SLOTS + leaf_slot
            batch_idx = t // S
            token_s = t - batch_idx * S
            cache_len_b = pl.read(kv_seq_lens, [batch_idx]) // COMPRESS_RATIO
            pos_t = pl.read(position_ids, [batch_idx, token_s])
            visible_len_t = pl.min(pl.min(cache_len_b, (pos_t + 1) // COMPRESS_RATIO), SCORE_LEN)
            leaf_count = (visible_len_t + TOPK_LEAF_LEN - 1) // TOPK_LEAF_LEN
            if visible_len_t > IDX_TOPK and leaf_count == 1 and leaf_lane < TOPK_RUN_COUNT:
                # The existing arena holds the four candidate lists for the single leaf.
                run_begin = leaf_lane * TOPK_RUN_SCORES
                run_valid = pl.max(0, pl.min(TOPK_RUN_SCORES, visible_len_t - run_begin))
                run_scores = pl.full([1, TOPK_RUN_SCORES], dtype=pl.FP32, value=FP32_NEG_INF)
                if run_valid > 0:
                    run_raw = pl.slice(score_flat, [1, TOPK_RUN_SCORES], [t, run_begin])
                    run_masked = pl.fillpad(pl.set_validshape(run_raw, 1, run_valid), pad_value=pl.PadValue.min)
                    run_scores = pl.maximum(run_masked, FP32_NEG_INF)
                run_idx = pl.arange(0, [1, TOPK_RUN_SCORES], dtype=pl.INT32)
                run_idx = pl.add(run_idx, pl.cast(run_begin, target_type=pl.INT32))
                run_sorted = pl.sort32(run_scores, pl.reinterpret_view(run_idx, pl.UINT32))
                run_sorted = pl.mrgsort(run_sorted, block_len=64)
                run_sorted = pl.mrgsort(run_sorted, block_len=256)
                run_sorted = pl.mrgsort(run_sorted, block_len=1024)
                run_row = leaf_arena0 + leaf_lane
                leaf_pairs[run_row:run_row + 1, 0:TOPK_PAIR_WIDTH] = run_sorted[:, 0:TOPK_PAIR_WIDTH]
            if leaf_count > 1:
                for leaf in pl.range(leaf_lane, leaf_count, TOPK_LEAF_BLOCKS):
                    leaf_begin = leaf * TOPK_LEAF_LEN
                    leaf_valid = pl.min(TOPK_LEAF_LEN, visible_len_t - leaf_begin)
                    leaf_raw = score_flat[t : t + 1, leaf_begin : leaf_begin + TOPK_LEAF_LEN]
                    leaf_scores = pl.fillpad(
                        pl.set_validshape(leaf_raw, 1, leaf_valid),
                        pad_value=pl.PadValue.min,
                    )
                    leaf_scores = pl.maximum(leaf_scores, FP32_NEG_INF)
                    leaf_idx = pl.reinterpret_view(
                        pl.add(
                            pl.arange(0, [1, TOPK_LEAF_LEN], dtype=pl.INT32),
                            pl.cast(leaf_begin, target_type=pl.INT32),
                        ),
                        pl.UINT32,
                    )
                    leaf_sorted = pl.sort32(leaf_scores, leaf_idx)
                    leaf_sorted = pl.mrgsort(leaf_sorted, block_len=64)
                    leaf_sorted = pl.mrgsort(leaf_sorted, block_len=256)
                    leaf_sorted = pl.mrgsort(leaf_sorted, block_len=1024)
                    # Four sorted 2048-score runs; each run's top IDX_TOPK pairs lead it.
                    leaf_merged = pl.mrgsort(
                        leaf_sorted[:, 0:TOPK_PAIR_WIDTH],
                        leaf_sorted[:, TOPK_RUN_LANES : TOPK_RUN_LANES + TOPK_PAIR_WIDTH],
                        leaf_sorted[:, 2 * TOPK_RUN_LANES : 2 * TOPK_RUN_LANES + TOPK_PAIR_WIDTH],
                        leaf_sorted[:, 3 * TOPK_RUN_LANES : 3 * TOPK_RUN_LANES + TOPK_PAIR_WIDTH],
                    )
                    leaf_pairs[leaf_arena0 + leaf : leaf_arena0 + leaf + 1, 0:TOPK_PAIR_WIDTH] = (
                        leaf_merged[:, 0:TOPK_PAIR_WIDTH]
                    )

    return leaf_pairs


@pl.jit
def indexer_test(
    x: pl.Tensor[[B, S, D], pl.BF16],
    qr: pl.Tensor[[T, Q_LORA], pl.INT8],
    qr_scale: pl.Tensor[[T, 1], pl.FP32],
    wq_b: pl.Tensor[[Q_LORA, IDX_N_HEADS * IDX_HEAD_DIM], pl.INT8],
    wq_b_scale: pl.Tensor[[IDX_N_HEADS * IDX_HEAD_DIM], pl.FP32],
    weights_proj: pl.Tensor[[D, IDX_N_HEADS], pl.BF16],
    cos: pl.Tensor[[T, ROPE_HEAD_DIM // 2], pl.FP32],
    sin: pl.Tensor[[T, ROPE_HEAD_DIM // 2], pl.FP32],
    inner_cos: pl.Tensor[[T, ROPE_HEAD_DIM // 2], pl.FP32],
    inner_sin: pl.Tensor[[T, ROPE_HEAD_DIM // 2], pl.FP32],
    hadamard: pl.Tensor[[IDX_HEAD_DIM, IDX_HEAD_DIM], pl.BF16],
    inner_kv: pl.Tensor[[B, S, INNER_HEAD_DIM], pl.FP32],
    inner_compress_state: pl.Tensor[
        [INNER_STATE_BLOCK_NUM_DYN, INNER_STATE_BLOCK_SIZE, INNER_STATE_DIM], pl.FP32
    ],
    inner_compress_state_block_table: pl.Tensor[[B, INNER_STATE_MAX_BLOCKS], pl.INT32],
    inner_wkv: pl.Tensor[[INNER_OUT_DIM, D], pl.BF16],
    inner_wgate: pl.Tensor[[INNER_OUT_DIM, D], pl.BF16],
    inner_ape: pl.Tensor[[COMPRESS_RATIO, INNER_OUT_DIM], pl.FP32],
    inner_norm_w: pl.Tensor[[INNER_HEAD_DIM], pl.BF16],
    idx_kv_cache: pl.InOut[
        pl.Tensor[[IDX_CACHE_BLOCK_NUM_DYN, IDX_STORAGE_BLOCK_SIZE, 1, IDX_HEAD_DIM], pl.INT8]
    ],
    idx_kv_scale: pl.InOut[pl.Tensor[[IDX_CACHE_BLOCK_NUM_DYN, IDX_STORAGE_BLOCK_SIZE, 1, 1], pl.FP32]],
    idx_block_table: pl.Tensor[[B, IDX_CACHE_MAX_BLOCKS], pl.INT32],
    score: pl.Out[pl.Tensor[[B, S, SCORE_LEN], pl.FP32]],
    topk_idxs: pl.Out[pl.Tensor[[B, S, SCORE_LEN], pl.INT32]],
    position_ids: pl.Tensor[[B, S], pl.INT32],
    idx_slot_mapping: pl.Tensor[[B, S], pl.INT64],
    inner_state_slot_mapping: pl.Tensor[[B, S], pl.INT64],
    kv_seq_lens: pl.Tensor[[B], pl.INT32],
    offset: pl.Scalar[pl.INT32],
):
    late_dep = pl.system.task_dummy(deps=[])
    cos_il = pl.create_tensor([T, ROPE_HEAD_DIM], dtype=pl.FP32)
    sin_signed = pl.create_tensor([T, ROPE_HEAD_DIM], dtype=pl.FP32)
    rope_interleave(cos, sin, cos_il, sin_signed, T)
    inner_cos_il = pl.create_tensor([T, ROPE_HEAD_DIM], dtype=pl.FP32)
    inner_sin_signed = pl.create_tensor([T, ROPE_HEAD_DIM], dtype=pl.FP32)
    rope_interleave(inner_cos, inner_sin, inner_cos_il, inner_sin_signed, T)
    rope_swap_idx_t = pl.create_tensor([ROPE_ROW_TILE, ROPE_HEAD_DIM], dtype=pl.INT32)
    prepare_indexer_rope_indices(rope_swap_idx_t)
    indexer(
        x,
        qr,
        qr_scale,
        wq_b,
        wq_b_scale,
        weights_proj,
        cos_il,
        sin_signed,
        inner_cos_il,
        inner_sin_signed,
        hadamard,
        inner_kv,
        inner_compress_state,
        inner_compress_state_block_table,
        inner_wkv,
        inner_wgate,
        inner_ape,
        inner_norm_w,
        idx_kv_cache,
        idx_kv_scale,
        idx_block_table,
        score,
        topk_idxs,
        position_ids,
        idx_slot_mapping,
        inner_state_slot_mapping,
        kv_seq_lens,
        offset,
        late_dep,
        TEST_MY_RANK,
        rope_swap_idx_t,
        pl.cast(1, pl.INT32),
    )
    return (score, idx_kv_cache, idx_kv_scale, topk_idxs)


def gen_shared_weight(shape, dequant_std, chan_cv):
    """Synthesize a per-output-channel-symmetric INT8 weight + FP32 scale by simulating the
    real DeepSeek-V4-Flash MXFP8 quant grid (e4m3, 128x128-block E8M0 scale), then re-quantizing
    per-output-channel. Used for the indexer ``idx wq_b`` (and shared by decode_csa),
    which follows the same FP8 grid as the shared experts: ~200 discrete levels, ~1.1% zero
    spike, per-channel scale CV ~0.61. A plain randn INT8 misses that level/scale structure.
    ``chan_cv`` (log-space source-gain std) injects the per-output-channel magnitude spread the
    coarse 128-block scale leaves behind; per-channel INT8 is scale-invariant, so the grid sets
    the level shape and ``dequant_std`` only sets the absolute scale magnitude.

    ``shape`` last dim = reduction (in) dim; leading dims map to the per-output-channel scale
    shape ([out, in] -> scale [out]).
    """
    import torch

    FP8_MAX, TINY = 448.0, 1e-20

    def sim_fp8(
        W, block=128
    ):  # e4m3 + 128x128-block E8M0 (round-up) scale on (out, in)
        out, inn = W.shape
        Wb = W.reshape(out // block, block, inn // block, block)
        scale = torch.exp2(
            torch.ceil(
                torch.log2(
                    (Wb.abs().amax(dim=(1, 3), keepdim=True) / FP8_MAX).clamp_min(TINY)
                )
            )
        )
        q = (Wb / scale).to(torch.float8_e4m3fn).float() * scale
        return q.reshape(out, inn)

    W = torch.randn(*shape) * torch.exp(
        chan_cv * torch.randn(*shape[:-1], 1)
    )  # per-channel gain
    Wq = sim_fp8(W)
    amax = Wq.abs().amax(dim=-1, keepdim=True).clamp_min(INT8_AMAX_EPS)
    scale = amax / INT8_SCALE_MAX
    w_i8 = (
        torch.round(Wq / scale).clamp_(-INT8_SCALE_MAX, INT8_SCALE_MAX).to(torch.int8)
    )
    scale = (scale * (dequant_std / (w_i8.float() * scale).std())).squeeze(-1).float()
    return w_i8, scale


def golden_indexer(tensors):
    """Torch reference for Indexer.forward decode branch; prefill `start_pos == 0` path is omitted."""
    import torch

    if __package__:
        from .decode_compressors import golden_compressor_indexer as golden_compressor
    else:
        from decode_compressors import golden_compressor_indexer as golden_compressor
    if __package__:
        from .utils import bf16_matmul_fp32, int8_quant_per_row
    else:
        from utils import bf16_matmul_fp32, int8_quant_per_row

    x = tensors["x"].float()
    qr = tensors["qr"]
    qr_scale = tensors["qr_scale"].float()
    wq_b = tensors["wq_b"]
    wq_b_scale = tensors["wq_b_scale"].float()
    weights_proj = tensors["weights_proj"].float()
    cos = tensors["cos"]
    sin = tensors["sin"]
    hadamard = tensors["hadamard"].float()

    kv_seq_lens = tensors["kv_seq_lens"].to(torch.int64)
    offset = int(tensors["offset"])

    bsz, seqlen, _ = x.shape
    ratio, rd = COMPRESS_RATIO, ROPE_HEAD_DIM

    q_i32 = qr.to(torch.int32) @ wq_b.to(torch.int32)
    q = (q_i32.float() * qr_scale * wq_b_scale.view(1, -1)).view(B, S, IDX_N_HEADS, IDX_HEAD_DIM)

    x_pair = q[..., -rd:].unflatten(-1, (-1, 2))
    x0, x1 = x_pair[..., 0], x_pair[..., 1]
    cos_v = cos.view(B, S, 1, -1)
    sin_v = sin.view(B, S, 1, -1)
    y0 = (x0 * cos_v - x1 * sin_v).to(torch.bfloat16)
    y1 = (x0 * sin_v + x1 * cos_v).to(torch.bfloat16)

    q = torch.cat([q[..., :-rd], torch.stack([y0, y1], dim=-1).flatten(-2)], dim=-1)

    q = bf16_matmul_fp32(q.to(torch.bfloat16).float(), hadamard)
    # W8A8C16: q and Indexer Cache are quantized per row to INT8 for score matmul,
    # then dequantized with q_scale * kv_scale.
    # flash: fp4_act_quant on q (FP4 simulation).

    inner_tensors = {
        "x": tensors["x"],
        "kv": tensors["inner_kv"],
        "wkv": tensors["inner_wkv"],
        "wgate": tensors["inner_wgate"],
        "ape": tensors["inner_ape"],
        "norm_w": tensors["inner_norm_w"],
        "cos": tensors["inner_cos"],
        "sin": tensors["inner_sin"],
        "hadamard": tensors["hadamard"],
        "compress_state": tensors["inner_compress_state"],
        "compress_state_block_table": tensors["inner_compress_state_block_table"],
        "idx_kv_cache": tensors["idx_kv_cache"],
        "idx_kv_scale": tensors["idx_kv_scale"],
        "position_ids": tensors["position_ids"],
        "idx_slot_mapping": tensors["idx_slot_mapping"],
        "inner_state_slot_mapping": tensors["inner_state_slot_mapping"],
    }
    golden_compressor(inner_tensors)

    weights = bf16_matmul_fp32(x, weights_proj, split_k=WEIGHTS_OK) * WEIGHTS_SCALE

    # C8 cache: pre-quantized INT8 KV + per-position dequant scale (no score-time re-quant)
    idx_kv_cache_i8 = tensors["idx_kv_cache"]
    idx_kv_scale = tensors["idx_kv_scale"].float()
    idx_block_table = tensors["idx_block_table"]
    score_full = torch.full((bsz, seqlen, SCORE_LEN), FP32_NEG_INF, dtype=torch.float32)
    topk_idxs = torch.full((bsz, seqlen, SCORE_LEN), -1, dtype=torch.int32)
    q_i8, q_scale = int8_quant_per_row(q.reshape(B * S * IDX_N_HEADS, IDX_HEAD_DIM), direct_div=True)
    q_i8 = q_i8.view(B, S, IDX_N_HEADS, IDX_HEAD_DIM)
    q_scale = q_scale.view(B, S, IDX_N_HEADS, 1)

    for b in range(bsz):
        cache_len = int(kv_seq_lens[b].item()) // ratio
        if cache_len <= 0:
            continue

        kv_i8_rows = []
        kv_scale_rows = []
        for slot in range(cache_len):
            block_id = int(idx_block_table[b, slot // REDUCE_TILE].item())
            kv_i8_rows.append(idx_kv_cache_i8[block_id, slot % REDUCE_TILE, 0])
            kv_scale_rows.append(idx_kv_scale[block_id, slot % REDUCE_TILE, 0, 0])
        kv_i8 = torch.stack(kv_i8_rows, dim=0).view(cache_len, IDX_HEAD_DIM)
        kv_scale = torch.stack(kv_scale_rows, dim=0).view(cache_len, 1)
        score_i32 = torch.einsum("shd,td->sht", q_i8[b].to(torch.int32), kv_i8.to(torch.int32))
        score = score_i32.float() * q_scale[b]
        score = (torch.relu(score) * weights[b].unsqueeze(-1)).sum(dim=1)
        score = score * kv_scale.view(1, cache_len)
        for s in range(seqlen):
            visible_len = min(
                cache_len,
                int(tensors["position_ids"][b, s].item() + 1) // ratio,
                SCORE_LEN,
            )
            if visible_len <= 0:
                continue
            score_full[b, s, :visible_len] = score[s, :visible_len].to(torch.float32)
            k = min(IDX_TOPK, visible_len)
            if visible_len <= IDX_TOPK:
                idx = torch.arange(k, dtype=torch.int32)
            else:
                _, idx = score[s, :visible_len].topk(k, dim=-1)
            topk_idxs[b, s, :k] = idx.to(torch.int32)
            topk_idxs[b, s, :k] += offset

    tensors["score"][:] = score_full

    tensors["topk_idxs"][:] = topk_idxs.view(B, S, SCORE_LEN)


def golden_indexer_test(tensors):
    """Compute the full reference, then retain this physical rank's query rows."""
    import torch

    golden_indexer(tensors)
    # Rows outside this rank's query range keep the untouched contract:
    # score stays NEG_INF (which score_valid_compare then skips) and
    # topk_idxs stays at the -1 the kernel's topk_init writes.
    keep = torch.zeros(B * S, dtype=torch.bool)
    keep[TEST_MY_RANK * QUERY_SLOTS:(TEST_MY_RANK + 1) * QUERY_SLOTS] = True
    if not TOKEN_SHARDED:
        keep[:] = True
    keep = keep.view(B, S, 1)
    score_full = tensors["score"]
    topk_idxs = tensors["topk_idxs"]
    tensors["score"][:] = torch.where(keep, score_full, torch.full_like(score_full, FP32_NEG_INF))
    tensors["topk_idxs"][:] = torch.where(keep, topk_idxs, torch.full_like(topk_idxs, -1))


def build_tensor_specs(start_pos=None):
    import torch  # type: ignore[import]

    if __package__:
        from .utils import (
            block_table,
            compressed_slot_mapping,
            csa_decode_start_set,
            int8_quant_per_row,
            kv_seq_lens_from_starts,
            position_ids_from_starts,
            resolve_start_positions,
            state_slot_mapping,
        )
    else:
        from utils import (
            block_table,
            compressed_slot_mapping,
            csa_decode_start_set,
            int8_quant_per_row,
            kv_seq_lens_from_starts,
            position_ids_from_starts,
            resolve_start_positions,
            state_slot_mapping,
        )
    from golden import ScalarSpec, TensorSpec

    if __package__:
        from .utils import build_rope_tables, materialize_half_rope_tables
    else:
        from utils import build_rope_tables, materialize_half_rope_tables

    shared_freqs_cos, shared_freqs_sin = build_rope_tables(M, COMPRESS_RATIO, dtype=torch.bfloat16)

    def init_x():
        return torch.rand(B, S, D)

    def init_qr():
        return torch.rand(T, Q_LORA)

    # weights_proj / inner compressor calibrated to the real DeepSeek-V4-Flash CSA indexer
    # (mean l8/l32 of extract_weights_flash): zero-mean Gaussian at the measured std, gamma
    # near the measured mean. idx wq_b uses the MXFP8 grid below (not a benign randn INT8).
    def init_weights_proj():
        return torch.randn(D, IDX_N_HEADS) * 0.2313

    def init_rope_positions():
        return init_position_ids().to(torch.int64).reshape(-1)

    def init_cos():
        return materialize_half_rope_tables(shared_freqs_cos, shared_freqs_sin, init_rope_positions())[0]

    def init_sin():
        return materialize_half_rope_tables(shared_freqs_cos, shared_freqs_sin, init_rope_positions())[1]

    def init_inner_rope_positions():
        positions = init_position_ids().to(torch.int64)
        boundaries = (positions + 1) % COMPRESS_RATIO == 0
        return torch.where(boundaries, positions - COMPRESS_RATIO + 1, 0).reshape(-1)

    def init_inner_cos():
        return materialize_half_rope_tables(shared_freqs_cos, shared_freqs_sin, init_inner_rope_positions())[
            0
        ]

    def init_inner_sin():
        return materialize_half_rope_tables(shared_freqs_cos, shared_freqs_sin, init_inner_rope_positions())[
            1
        ]

    def init_hadamard():
        return torch.rand(IDX_HEAD_DIM, IDX_HEAD_DIM) * (IDX_HEAD_DIM**-0.5)

    def init_inner_compress_state():
        state = torch.zeros(INNER_STATE_BLOCK_NUM, INNER_STATE_BLOCK_SIZE, INNER_STATE_DIM)
        state[:, :, INNER_OUT_DIM:] = FP32_NEG_INF
        return state

    def init_inner_compress_state_block_table():
        return block_table(
            batch=B,
            table_blocks=INNER_STATE_MAX_BLOCKS,
            physical_blocks=INNER_STATE_PHYSICAL_BLOCKS,
        )

    def init_inner_wkv():
        return torch.randn(INNER_OUT_DIM, D) * 0.0293

    def init_inner_wgate():
        return torch.randn(INNER_OUT_DIM, D) * 0.0512

    def init_inner_ape():
        return torch.randn(COMPRESS_RATIO, INNER_OUT_DIM) * 0.1528

    def init_inner_norm_w():
        return 0.6850 + 0.2610 * torch.randn(INNER_HEAD_DIM)

    def init_idx_block_table():
        return block_table(
            batch=B,
            table_blocks=IDX_CACHE_MAX_BLOCKS,
            physical_blocks=IDX_CACHE_BLOCK_NUM,
        )

    def init_default_start_pos():
        # Canonical CSA start-position set (ratio-4 compressor + indexer + sliding-window + 8k).
        return csa_decode_start_set(
            batch=B,
            seq=S,
            compress_ratio=COMPRESS_RATIO,
            state_block_size=INNER_STATE_BLOCK_SIZE,
            cache_tile=CACHE_TILE,
        )

    def init_start_pos():
        return resolve_start_positions(
            start_pos,
            batch=B,
            seq=S,
            max_seq_len=MAX_SEQ_LEN,
            default_fn=init_default_start_pos,
        )

    def init_position_ids():
        return position_ids_from_starts(init_start_pos(), seq=S)

    def init_kv_seq_lens():
        return kv_seq_lens_from_starts(init_start_pos(), seq=S)

    def init_inner_state_slot_mapping():
        return state_slot_mapping(
            init_position_ids(),
            init_inner_compress_state_block_table(),
            state_block_size=INNER_STATE_BLOCK_SIZE,
        )

    def init_idx_slot_mapping():
        positions = init_position_ids()
        return compressed_slot_mapping(
            positions,
            init_idx_block_table(),
            compress_ratio=COMPRESS_RATIO,
            block_size=IDX_STORAGE_BLOCK_SIZE,
        )

    # idx wq_b: simulate the real MXFP8 (e4m3 + 128x128-block E8M0) grid (~200 levels, scaleCV
    # ~0.61, ~1.1% zero spike) instead of a benign randn INT8. gen_shared_weight reduces over
    # the last (in) dim, so build [out, in] then transpose.
    wq_b_i8_T, wq_b_scale = gen_shared_weight(
        (IDX_N_HEADS * IDX_HEAD_DIM, Q_LORA), dequant_std=0.108, chan_cv=0.56
    )
    wq_b_i8 = wq_b_i8_T.t().contiguous()
    qr_i8, qr_scale = int8_quant_per_row(init_qr())

    # C8 indexer cache fixture: INT8 + scale from one bf16-rounded random draw
    idx_kv_cache_bf16 = torch.rand(IDX_CACHE_BLOCK_NUM, IDX_STORAGE_BLOCK_SIZE, 1, IDX_HEAD_DIM).to(
        torch.bfloat16
    )
    idx_kv_i8, idx_kv_sc = int8_quant_per_row(
        idx_kv_cache_bf16.float().reshape(IDX_CACHE_BLOCK_NUM * IDX_STORAGE_BLOCK_SIZE, IDX_HEAD_DIM)
    )
    idx_kv_i8 = idx_kv_i8.view(IDX_CACHE_BLOCK_NUM, IDX_STORAGE_BLOCK_SIZE, 1, IDX_HEAD_DIM)
    idx_kv_sc = idx_kv_sc.view(IDX_CACHE_BLOCK_NUM, IDX_STORAGE_BLOCK_SIZE, 1, 1)

    return [
        TensorSpec("x", [B, S, D], torch.bfloat16, init_value=init_x),
        TensorSpec("qr", [T, Q_LORA], torch.int8, init_value=lambda: qr_i8),
        TensorSpec("qr_scale", [T, 1], torch.float32, init_value=lambda: qr_scale),
        TensorSpec(
            "wq_b",
            [Q_LORA, IDX_N_HEADS * IDX_HEAD_DIM],
            torch.int8,
            init_value=lambda: wq_b_i8,
        ),
        TensorSpec(
            "wq_b_scale",
            [IDX_N_HEADS * IDX_HEAD_DIM],
            torch.float32,
            init_value=lambda: wq_b_scale,
        ),
        TensorSpec(
            "weights_proj",
            [D, IDX_N_HEADS],
            torch.bfloat16,
            init_value=init_weights_proj,
        ),
        TensorSpec("cos", [T, ROPE_HEAD_DIM // 2], torch.float32, init_value=init_cos),
        TensorSpec("sin", [T, ROPE_HEAD_DIM // 2], torch.float32, init_value=init_sin),
        TensorSpec("inner_cos", [T, ROPE_HEAD_DIM // 2], torch.float32, init_value=init_inner_cos),
        TensorSpec("inner_sin", [T, ROPE_HEAD_DIM // 2], torch.float32, init_value=init_inner_sin),
        TensorSpec(
            "hadamard",
            [IDX_HEAD_DIM, IDX_HEAD_DIM],
            torch.bfloat16,
            init_value=init_hadamard,
        ),
        TensorSpec("inner_kv", [B, S, INNER_HEAD_DIM], torch.float32),
        TensorSpec(
            "inner_compress_state",
            [INNER_STATE_BLOCK_NUM, INNER_STATE_BLOCK_SIZE, INNER_STATE_DIM],
            torch.float32,
            init_value=init_inner_compress_state,
        ),
        TensorSpec(
            "inner_compress_state_block_table",
            [B, INNER_STATE_MAX_BLOCKS],
            torch.int32,
            init_value=init_inner_compress_state_block_table,
        ),
        TensorSpec("inner_wkv", [INNER_OUT_DIM, D], torch.bfloat16, init_value=init_inner_wkv),
        TensorSpec(
            "inner_wgate",
            [INNER_OUT_DIM, D],
            torch.bfloat16,
            init_value=init_inner_wgate,
        ),
        TensorSpec(
            "inner_ape",
            [COMPRESS_RATIO, INNER_OUT_DIM],
            torch.float32,
            init_value=init_inner_ape,
        ),
        TensorSpec(
            "inner_norm_w",
            [INNER_HEAD_DIM],
            torch.bfloat16,
            init_value=init_inner_norm_w,
        ),
        TensorSpec(
            "idx_kv_cache",
            [IDX_CACHE_BLOCK_NUM, IDX_STORAGE_BLOCK_SIZE, 1, IDX_HEAD_DIM],
            torch.int8,
            init_value=lambda: idx_kv_i8,
        ),
        TensorSpec(
            "idx_kv_scale",
            [IDX_CACHE_BLOCK_NUM, IDX_STORAGE_BLOCK_SIZE, 1, 1],
            torch.float32,
            init_value=lambda: idx_kv_sc,
        ),
        TensorSpec(
            "idx_block_table",
            [B, IDX_CACHE_MAX_BLOCKS],
            torch.int32,
            init_value=init_idx_block_table,
        ),
        # Outputs are fixed to SCORE_LEN; positions past cache_len are -inf for score and -1 for topk_idxs.
        TensorSpec("score", [B, S, SCORE_LEN], torch.float32),
        TensorSpec("topk_idxs", [B, S, SCORE_LEN], torch.int32),
        TensorSpec("position_ids", [B, S], torch.int32, init_value=init_position_ids),
        TensorSpec("idx_slot_mapping", [B, S], torch.int64, init_value=init_idx_slot_mapping),
        TensorSpec(
            "inner_state_slot_mapping",
            [B, S],
            torch.int64,
            init_value=init_inner_state_slot_mapping,
        ),
        TensorSpec("kv_seq_lens", [B], torch.int32, init_value=init_kv_seq_lens),
        ScalarSpec("offset", torch.int32, OFFSET),
    ]


def _indexer_visible_rows(inputs):
    """Visible per-query compressed rows in the declared input metadata."""
    import torch

    positions = inputs["position_ids"].cpu().to(torch.int64)
    lengths = inputs["kv_seq_lens"].cpu().to(torch.int64)
    if tuple(positions.shape) != (B, S) or tuple(lengths.shape) != (B,):
        raise ValueError("Indexer position/length inputs have incompatible shapes")
    if bool((positions < 0).any()) or bool((lengths < 0).any()):
        raise ValueError("Indexer position/length inputs must be nonnegative")
    cache_len = lengths.reshape(B, 1) // COMPRESS_RATIO
    position_len = (positions + 1) // COMPRESS_RATIO
    visible = torch.minimum(cache_len, position_len).clamp(max=SCORE_LEN)
    owned_query = (
        torch.arange(B * S).reshape(B, S) // QUERY_SLOTS == TEST_MY_RANK
        if TOKEN_SHARDED
        else torch.ones((B, S), dtype=torch.bool)
    )
    return torch.where(owned_query, visible, torch.zeros_like(visible))


def topk_idxs_compare(actual, expected, *, actual_outputs, expected_outputs, inputs, rtol, atol):
    """Check exact complete sets or bounded unique score-qualified ranked selections."""
    import torch
    from golden import ratio_allclose, topk_pair_compare

    if actual.shape != expected.shape or actual.ndim != 3 or actual.shape[-1] < IDX_TOPK:
        return False, "Indexer top-k tensors must have matching [batch, token, positions] shapes"
    if actual.dtype not in (torch.int32, torch.int64) or expected.dtype not in (torch.int32, torch.int64):
        return False, "Indexer selections must contain integer indices"
    if tuple(actual.shape[:2]) != (B, S):
        return False, "Indexer top-k query axes do not match the input metadata"
    try:
        visible = _indexer_visible_rows(inputs)
    except (KeyError, ValueError) as exc:
        return False, str(exc)
    a_top = actual.cpu()[..., :IDX_TOPK]
    e_top = expected.cpu()[..., :IDX_TOPK]
    owned_query = (
        torch.arange(B * S).reshape(B, S) // QUERY_SLOTS == TEST_MY_RANK
        if TOKEN_SHARDED
        else torch.ones((B, S), dtype=torch.bool)
    )
    if bool((a_top[~owned_query] != -1).any()) or bool((e_top[~owned_query] != -1).any()):
        return False, "Non-owned query top-k rows must retain their initialized -1 values"
    all_visible = visible <= IDX_TOPK
    if bool(all_visible.any()):
        ok, detail = ratio_allclose(atol=0, rtol=0, max_error_ratio=0)(
            a_top[all_visible],
            e_top[all_visible],
            actual_outputs=actual_outputs,
            expected_outputs=expected_outputs,
            inputs=inputs,
            rtol=0,
            atol=0,
        )
        if not ok:
            return False, detail
    if bool(all_visible.all()):
        return True, ""
    ranked = ~all_visible
    a_top = a_top[ranked].long()
    e_top = e_top[ranked].long()
    offset = int(inputs.get("offset", OFFSET))
    upper = visible[ranked].unsqueeze(-1) + offset
    for label, indices in (("actual", a_top), ("golden", e_top)):
        if bool(((indices < offset) | (indices >= upper)).any()):
            return False, f"{label} ranked selections are outside the visible index range"
        ordered = indices.sort(dim=-1).values
        if bool((ordered[:, 1:] == ordered[:, :-1]).any()):
            return False, f"{label} ranked selections contain duplicate indices"
    score = actual_outputs.get("score")
    reference_score = expected_outputs.get("score")
    shape = (B, S, SCORE_LEN)
    if (
        score is None
        or reference_score is None
        or tuple(score.shape) != shape
        or score.shape != reference_score.shape
    ):
        return False, "Indexer paired comparison requires matching per-key score tensors"
    paired = torch.gather(score.cpu()[ranked], -1, a_top - offset)
    reference_paired = torch.gather(reference_score.cpu()[ranked], -1, e_top - offset)
    ok, detail = ratio_allclose(atol=1e-4, rtol=1.0 / 128, max_error_ratio=0)(
        paired,
        reference_paired,
        actual_outputs=actual_outputs,
        expected_outputs=expected_outputs,
        inputs=inputs,
        rtol=rtol,
        atol=atol,
    )
    if not ok:
        return False, f"Selected scores do not match the golden top-k scores: {detail}"
    return topk_pair_compare("_topk_paired_scores")(
        a_top,
        e_top,
        actual_outputs={**actual_outputs, "_topk_paired_scores": paired},
        expected_outputs={**expected_outputs, "_topk_paired_scores": reference_paired},
        inputs=inputs,
        rtol=rtol,
        atol=atol,
    )


def score_valid_compare(actual, expected, *, actual_outputs, expected_outputs, inputs, rtol, atol):
    """Compare produced per-key scores, with an explicit empty metadata case."""
    import torch
    from golden import ratio_allclose

    if actual.shape != expected.shape or tuple(actual.shape) != (B, S, SCORE_LEN):
        return False, "Indexer per-key score shapes differ from the declared layout"
    try:
        visible = _indexer_visible_rows(inputs)
    except (KeyError, ValueError) as exc:
        return False, str(exc)
    valid = torch.arange(SCORE_LEN).reshape(1, 1, SCORE_LEN) < visible.unsqueeze(-1)
    if not bool(valid.any()):
        if not bool((expected.cpu() == FP32_NEG_INF).all()):
            return False, "An empty visible score region must have a masked golden"
        return True, ""
    return ratio_allclose(atol=1e-4, rtol=1.0 / 128)(
        actual.cpu().float()[valid], expected.cpu().float()[valid],
        actual_outputs=actual_outputs, expected_outputs=expected_outputs,
        inputs=inputs, rtol=rtol, atol=atol,
    )


if __name__ == "__main__":
    import argparse
    from golden import run

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-p",
        "--platform",
        type=str,
        default="a2a3",
        choices=["a2a3", "a2a3sim", "a5", "a5sim"],
    )
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument(
        "--enable-chip-swimlane",
        type=int,
        default=0,
        choices=[0, 1, 2],
        help="chip swimlane level: 0=off, 1=AICore timing, 2=+AICPU timing.",
    )
    parser.add_argument("--sim", action="store_true")
    parser.add_argument("--runtime-dir", type=str, default=None)
    parser.add_argument(
        "--start-pos",
        type=int,
        default=None,
        help="Uniform fixture-only start_pos override for all batches; "
        "default (unset) uses the canonical per-batch CSA set that includes the 8k point.",
    )
    parser.add_argument("--dump-passes", action="store_true", default=False)
    parser.add_argument("--compile-only", action="store_true", default=False)
    if __package__:
        from .decode_shapes import CONTEXT_CAPACITY
    else:
        from decode_shapes import CONTEXT_CAPACITY

    parser.add_argument("--max-seq-len", type=int, default=CONTEXT_CAPACITY, help="import-time context capacity (default 1048576)")
    args = parser.parse_args()

    result = run(
        compile_only=args.compile_only,
        fn=indexer_test,
        specs=build_tensor_specs(args.start_pos),
        golden_fn=golden_indexer_test,
        runtime_dir=args.runtime_dir,
        config=dict(
            dump_passes=args.dump_passes,
            backend_type=args.platform.removesuffix("sim"),
            execution_mode=args.sim or args.platform.endswith("sim"),
            device_id=args.device,
            enable_chip_swimlane=args.enable_chip_swimlane,
        ),
        rtol=1e-3,
        atol=1e-3,
        compare_fn={
            "score": score_valid_compare,
            "topk_idxs": topk_idxs_compare,
            **indexer_cache_compare_fn(),
        },
    )
    if not result.passed:
        if result.error:
            print(result.error)
        raise SystemExit(1)
