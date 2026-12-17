# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# devices: 1
"""Compose the target LM head with sequential Markov sampling and confidence."""

from math import gcd

import pypto.language as pl
import pypto.language.distributed as pld
from pypto.ir import DistributedConfig

from config import DECODE_SEQ, FP32_NEG_INF, MOE_TOKENS, FLASH as M
from lm_head import (
    DONE_VALUE,
    GROUP_LOGIT_ROWS,
    HIDDEN_GATHER_ROW_TILE,
    MM_ROW_TILE,
    PUSH_ROW_TILE,
    LM_HEAD_RING_HEAP,
    MAX_LOGIT_ROWS,
    TP_SIZE,
    VOCAB_PER_TP,
    WORLD_SIZE,
    project_lm_head_rows,
)
from markov_head import markov_head


B_DYN = pl.dynamic("DSPARK_MARKOV_B_DYN")

# DSpark Markov program contract.
DSPARK_MARKOV_RANK = 256
DSPARK_QUERY_WIDTH = DECODE_SEQ - 1
DSPARK_QUERY_PAD = DECODE_SEQ
DSPARK_MAX_BATCH = MOE_TOKENS // DSPARK_QUERY_PAD
DSPARK_SUPPORTED_BATCHES = tuple(sorted({batch for batch in (2, 4, 8, 12, 16, DSPARK_MAX_BATCH) if batch <= DSPARK_MAX_BATCH}))
DSPARK_MOE_TOKENS = DSPARK_MAX_BATCH * DSPARK_QUERY_PAD

assert DSPARK_QUERY_WIDTH < DSPARK_QUERY_PAD

# Greedy sampling reads request * DSPARK_QUERY_WIDTH + step. With paired
# owners, project this prefix while keeping public windows at their usual size.
_DRAFT_ACTIVE_ROWS = DSPARK_MAX_BATCH * DSPARK_QUERY_WIDTH
_COMPACT_HEAD = (
    MM_ROW_TILE == 2 * MAX_LOGIT_ROWS
    and _DRAFT_ACTIVE_ROWS % 16 == 0
    and _DRAFT_ACTIVE_ROWS % PUSH_ROW_TILE == 0
)
DRAFT_HEAD_ROWS = _DRAFT_ACTIVE_ROWS if _COMPACT_HEAD else MAX_LOGIT_ROWS
DRAFT_HEAD_ROW_TILE = 2 * DRAFT_HEAD_ROWS if _COMPACT_HEAD else MM_ROW_TILE
DRAFT_HEAD_GATHER_ROWS = gcd(TP_SIZE * DRAFT_HEAD_ROWS, 64) if _COMPACT_HEAD else HIDDEN_GATHER_ROW_TILE

# model config
D = M.hidden_size
VOCAB = M.vocab_size
EPS = M.rms_norm_eps

# tiling
HIDDEN_TILE = 512
RMS_M_TILE = 8
AIV_WORKERS = 48
DSPARK_NORM_TOKENS = (DSPARK_MOE_TOKENS + RMS_M_TILE - 1) // RMS_M_TILE * RMS_M_TILE
LM_M_TILE = gcd(16, *(batch * DSPARK_QUERY_PAD for batch in DSPARK_SUPPORTED_BATCHES))
LM_N_TILE = 128
LM_K_TILE = 256
MARKOV_M_TILE = max(8, DSPARK_MAX_BATCH)
# Keep each request's scratch row on its own 64-byte cache line. Scalar writes
# from concurrent request blocks otherwise overwrite the neighbouring row.
MARKOV_ID_PAD = (DSPARK_QUERY_WIDTH + 15) // 16 * 16
CONFIDENCE_PAD = 8
GREEDY_ARGMAX_ROWS = 8
GREEDY_SEGMENT_WIDTH = gcd(VOCAB // GREEDY_ARGMAX_ROWS, 808)
GREEDY_TILE = GREEDY_ARGMAX_ROWS * GREEDY_SEGMENT_WIDTH
GREEDY_PARTIAL_TILE = 16
GREEDY_REDUCE_TILE = (VOCAB // GREEDY_TILE + 7) // 8 * 8
MARKOV_PANEL_TILE = gcd(VOCAB, 640)
MARKOV_PANELS = VOCAB // MARKOV_PANEL_TILE
MARKOV_PANEL_STRIDE = (MARKOV_PANELS + 7) // 8 * 8

assert D % HIDDEN_TILE == 0
assert D % LM_K_TILE == 0
assert VOCAB % LM_N_TILE == 0
assert CONFIDENCE_PAD * 4 == 32
# Base-logit row tiling must exactly cover every supported padded batch.
for _batch in DSPARK_SUPPORTED_BATCHES:
    assert (_batch * DSPARK_QUERY_PAD) % LM_M_TILE == 0


@pl.jit.inline
def normalize_head_hidden(
    head_hidden: pl.Tensor[[B_DYN, DSPARK_QUERY_WIDTH, D], pl.BF16],
    final_norm_weight: pl.Tensor[[D], pl.BF16],
    normalized: pl.Tensor[[DSPARK_NORM_TOKENS, D], pl.BF16],
):
    batch = pl.tensor.dim(head_hidden, 0)
    active_tokens = batch * DSPARK_QUERY_WIDTH
    padded_tokens = batch * DSPARK_QUERY_PAD
    hidden_flat = pl.reshape(head_hidden, [active_tokens, D])
    # Normalize each compact input tile in place on Vec before publishing to
    # the padded projection workspace. Only its last tile can lack real rows.
    norm_blocks = (padded_tokens + RMS_M_TILE - 1) // RMS_M_TILE
    with pl.spmd(
        pl.min(norm_blocks, AIV_WORKERS),
        name_hint="dspark_final_norm",
        allow_early_resolve=True,
    ) as final_norm_tid:
        for block in pl.range(pl.tile.get_block_idx(), norm_blocks, AIV_WORKERS):
            row_offset = block * RMS_M_TILE
            if row_offset < active_tokens:
                valid_rows = pl.min(RMS_M_TILE, active_tokens - row_offset)
                square_sum = pl.full([1, RMS_M_TILE], dtype=pl.FP32, value=0.0)
                for hidden_block in pl.pipeline(D // HIDDEN_TILE, stage=2):
                    hidden_offset = hidden_block * HIDDEN_TILE
                    compact_tile = pl.slice(
                        hidden_flat, [RMS_M_TILE, HIDDEN_TILE], [row_offset, hidden_offset],
                        valid_shape=[valid_rows, HIDDEN_TILE],
                    )
                    padded_tile = pl.fillpad(compact_tile, pad_value=pl.PadValue.zero)
                    rms_hidden_tile = pl.cast(
                        pl.set_validshape(padded_tile, RMS_M_TILE, HIDDEN_TILE),
                        target_type=pl.FP32,
                    )
                    square_sum = pl.add(
                        square_sum,
                        pl.reshape(
                            pl.row_sum(pl.mul(rms_hidden_tile, rms_hidden_tile)),
                            [1, RMS_M_TILE],
                        ),
                    )
                inv_rms = pl.reshape(
                    pl.rsqrt(
                        pl.add(pl.mul(square_sum, 1.0 / D), EPS),
                        high_precision=True,
                    ),
                    [RMS_M_TILE, 1],
                )
                for hidden_block in pl.pipeline(D // HIDDEN_TILE, stage=2):
                    hidden_offset = hidden_block * HIDDEN_TILE
                    compact_tile = pl.slice(
                        hidden_flat, [RMS_M_TILE, HIDDEN_TILE], [row_offset, hidden_offset],
                        valid_shape=[valid_rows, HIDDEN_TILE],
                    )
                    padded_tile = pl.fillpad(compact_tile, pad_value=pl.PadValue.zero)
                    rms_hidden_tile = pl.cast(
                        pl.set_validshape(padded_tile, RMS_M_TILE, HIDDEN_TILE),
                        target_type=pl.FP32,
                    )
                    norm_tile = pl.cast(
                        pl.reshape(
                            final_norm_weight[
                                hidden_offset : hidden_offset + HIDDEN_TILE
                            ],
                            [1, HIDDEN_TILE],
                        ),
                        target_type=pl.FP32,
                    )
                    normalized[
                        row_offset : row_offset + RMS_M_TILE,
                        hidden_offset : hidden_offset + HIDDEN_TILE,
                    ] = pl.cast(
                        pl.col_expand_mul(
                            pl.row_expand_mul(rms_hidden_tile, inv_rms),
                            norm_tile,
                        ),
                        target_type=pl.BF16,
                        mode="rint",
                    )
            else:
                for hidden_block in pl.range(D // HIDDEN_TILE):
                    col = hidden_block * HIDDEN_TILE
                    normalized[row_offset : row_offset + RMS_M_TILE, col : col + HIDDEN_TILE] = pl.full(
                        [RMS_M_TILE, HIDDEN_TILE], dtype=pl.BF16, value=0.0,
                    )
    return final_norm_tid


@pl.jit.inline
def compute_base_logits(
    head_hidden: pl.Tensor[[B_DYN, DSPARK_QUERY_WIDTH, D], pl.BF16],
    final_norm_weight: pl.Tensor[[D], pl.BF16],
    # Plain, not pl.NZ: at full un-sharded VOCAB rows, the strided GM->L1 NZ
    # load's row gap (VOCAB - tile rows) exceeds the 16-bit encoding the
    # hardware's TLoadGm2L1Nz2nz burst supports (pto-isa#317); the compiler
    # rejects it as an unsafe silent-wrong-data load. The TP-sharded
    # [VOCAB_PER_TP, D] lm_head_weight (shared with lm_head.py, consumed
    # through the distributed lm_head() path below) stays well under that
    # limit and keeps pl.NZ.
    lm_head_weight: pl.Tensor[[VOCAB, D], pl.BF16],
    base_logits: pl.Tensor[[DSPARK_MOE_TOKENS, VOCAB], pl.FP32],
):
    batch = pl.tensor.dim(head_hidden, 0)
    padded_tokens = batch * DSPARK_QUERY_PAD
    normalized = pl.create_tensor([DSPARK_NORM_TOKENS, D], dtype=pl.BF16)
    final_norm_tid = normalize_head_hidden(
        head_hidden,
        final_norm_weight,
        normalized,
    )
    row_blocks = padded_tokens // LM_M_TILE
    vocab_blocks = VOCAB // LM_N_TILE
    with pl.spmd(
        row_blocks * vocab_blocks,
        name_hint="dspark_base_logits",
        deps=[final_norm_tid],
    ) as base_logits_tid:
        # Weight reads bypass L2.
        pl.set_cache_policy(lm_head_weight, pl.CachePolicy.BYPASS)
        task = pl.tile.get_block_idx()
        row_block = task // vocab_blocks
        # A true modulo (not `task - row_block * vocab_blocks`) so the NZ
        # offset prover recognizes vocab_offset as non-negative: a difference
        # never qualifies, but Mod(nonneg, positive constant) does.
        vocab_block = task % vocab_blocks
        row_offset = row_block * LM_M_TILE
        vocab_offset = vocab_block * LM_N_TILE
        hidden_tile = normalized[
            row_offset : row_offset + LM_M_TILE,
            0:LM_K_TILE,
        ]
        weight_tile = lm_head_weight[
            vocab_offset : vocab_offset + LM_N_TILE,
            0:LM_K_TILE,
        ]
        logits_acc = pl.matmul(
            hidden_tile,
            weight_tile,
            b_trans=True,
            out_dtype=pl.FP32,
        )
        for hidden_offset in pl.pipeline(
            LM_K_TILE,
            D,
            LM_K_TILE,
            stage=2,
        ):
            hidden_tile = normalized[
                row_offset : row_offset + LM_M_TILE,
                hidden_offset : hidden_offset + LM_K_TILE,
            ]
            weight_tile = lm_head_weight[
                vocab_offset : vocab_offset + LM_N_TILE,
                hidden_offset : hidden_offset + LM_K_TILE,
            ]
            logits_acc = pl.matmul_acc(
                logits_acc,
                hidden_tile,
                weight_tile,
                b_trans=True,
            )
        base_logits[
            row_offset : row_offset + LM_M_TILE,
            vocab_offset : vocab_offset + LM_N_TILE,
        ] = logits_acc
    return base_logits_tid


@pl.jit.inline
def score_markov_panels(
    embedding: pl.Tensor, weight: pl.Tensor, base_logits: pl.Tensor,
    maxima: pl.Tensor, indices: pl.Tensor, batch: pl.Scalar[pl.INDEX], step: pl.Scalar[pl.INT32],
    embedding_tid: pl.Scalar[pl.TASK_ID], logits_tid: pl.Scalar[pl.TASK_ID],
):
    # Each panel produces one aligned candidate vector covering sixteen requests.
    row_groups = (batch + 15) // 16
    live_prefix = base_logits[:DSPARK_MAX_BATCH * DSPARK_QUERY_WIDTH, :]
    request_logits = pl.reshape(live_prefix, [DSPARK_MAX_BATCH, DSPARK_QUERY_WIDTH * VOCAB])
    with pl.spmd(24, name_hint="dspark_markov_score_panels", deps=[embedding_tid, logits_tid]) as panel_tid:
        block = pl.tile.get_block_idx()
        for work in pl.range(block, row_groups * MARKOV_PANELS, 24):
            group = work // MARKOV_PANELS
            request = group * 16
            panel = work % MARKOV_PANELS
            column = panel * MARKOV_PANEL_TILE
            rows = pl.min(16, batch - request)
            queries = pl.slice(embedding, [16, DSPARK_MARKOV_RANK], [request, 0],
                               valid_shape=[rows, DSPARK_MARKOV_RANK])
            weights = weight[column:column + MARKOV_PANEL_TILE, :]
            bias = pl.matmul(queries, weights, b_trans=True, out_dtype=pl.FP32)
            offset = pl.cast(step, pl.INDEX) * VOCAB + column
            base = pl.slice(request_logits, [16, MARKOV_PANEL_TILE], [request, offset],
                            valid_shape=[rows, MARKOV_PANEL_TILE])
            scores = pl.add(base, bias)
            best = pl.reshape(pl.row_max(scores), [1, 16])
            local_ids = pl.reshape(pl.row_argmax(scores), [1, 16])
            output = group * MARKOV_PANEL_STRIDE + panel
            maxima[output:output + 1, :] = best
            indices[output:output + 1, :] = local_ids
            # Duplicate the final value in padding. First-index argmax always picks a real panel.
            if panel == MARKOV_PANELS - 1:
                for tail in pl.range(MARKOV_PANELS, MARKOV_PANEL_STRIDE):
                    padding = group * MARKOV_PANEL_STRIDE + tail
                    maxima[padding:padding + 1, :] = best
    return panel_tid


@pl.jit.inline
def markov_confidence(
    head_hidden: pl.Tensor, markov_embedding: pl.Tensor, confidence_head_weight: pl.Tensor,
    confidence_scratch: pl.Tensor, batch: pl.Scalar[pl.INDEX], step: pl.Scalar[pl.INT32],
    markov_embedding_tid: pl.Scalar[pl.TASK_ID],
):
    confidence_blocks = (batch + CONFIDENCE_PAD - 1) // CONFIDENCE_PAD
    with pl.spmd(
        confidence_blocks,
        name_hint="dspark_confidence_head",
        deps=[markov_embedding_tid],
    ) as confidence_tid:
        # Weight reads bypass L2.
        pl.set_cache_policy(confidence_head_weight, pl.CachePolicy.BYPASS)
        confidence_block = pl.tile.get_block_idx()
        request_base = confidence_block * CONFIDENCE_PAD
        valid_rows = pl.min(CONFIDENCE_PAD, batch - request_base)
        confidence_logit = pl.full(
            [1, CONFIDENCE_PAD],
            dtype=pl.FP32,
            value=0.0,
        )
        for hidden_block in pl.range(D // HIDDEN_TILE):
            hidden_offset = hidden_block * HIDDEN_TILE
            hidden_bf16 = pl.reshape(
                pl.slice(
                    head_hidden,
                    [CONFIDENCE_PAD, 1, HIDDEN_TILE],
                    [request_base, step, hidden_offset],
                    valid_shape=[valid_rows, 1, HIDDEN_TILE],
                ),
                [CONFIDENCE_PAD, HIDDEN_TILE],
            )
            hidden_fp32 = pl.cast(hidden_bf16, target_type=pl.FP32)
            hidden_weight = confidence_head_weight[
                0:1,
                hidden_offset : hidden_offset + HIDDEN_TILE,
            ]
            confidence_logit = pl.add(
                confidence_logit,
                pl.reshape(
                    pl.row_sum(
                        pl.col_expand_mul(hidden_fp32, hidden_weight)
                    ),
                    [1, CONFIDENCE_PAD],
                ),
            )
        markov_bf16 = pl.slice(
            markov_embedding,
            [CONFIDENCE_PAD, DSPARK_MARKOV_RANK],
            [request_base, 0],
            valid_shape=[valid_rows, DSPARK_MARKOV_RANK],
        )
        markov_fp32 = pl.cast(markov_bf16, target_type=pl.FP32)
        markov_weight = confidence_head_weight[
            0:1,
            D : D + DSPARK_MARKOV_RANK,
        ]
        confidence_logit = pl.add(
            confidence_logit,
            pl.reshape(
                pl.row_sum(pl.col_expand_mul(markov_fp32, markov_weight)),
                [1, CONFIDENCE_PAD],
            ),
        )
        confidence_prob = pl.recip(
            pl.add(pl.exp(pl.neg(confidence_logit)), 1.0)
        )
        confidence_scratch[
            step : step + 1,
            request_base : request_base + CONFIDENCE_PAD,
        ] = confidence_prob

    return confidence_scratch, confidence_tid


@pl.jit.inline
def first_markov_step(
    head_hidden: pl.Tensor[[B_DYN, DSPARK_QUERY_WIDTH, D], pl.BF16],
    base_logits: pl.Tensor,
    num_sampled: pl.Tensor[[B_DYN], pl.INT32],
    last_sampled: pl.Tensor[[B_DYN], pl.INT64],
    next_prefill_tokens: pl.Tensor[[B_DYN], pl.INT64],
    markov_w1: pl.Tensor[[VOCAB, DSPARK_MARKOV_RANK], pl.BF16],
    markov_w2: pl.Tensor[[VOCAB, DSPARK_MARKOV_RANK], pl.BF16],
    confidence_head_weight: pl.Tensor[[1, D + DSPARK_MARKOV_RANK], pl.FP32],
    draft_token_scratch: pl.Tensor[[MARKOV_M_TILE, MARKOV_ID_PAD], pl.INT32],
    confidence_scratch: pl.Tensor[[DSPARK_QUERY_WIDTH, MARKOV_M_TILE], pl.FP32],
    base_logits_ready_tid: pl.Scalar[pl.TASK_ID],
    start_tid: pl.Scalar[pl.TASK_ID],
):
    # The anchor is available while the drafter LM head is still projecting its logits.
    step = pl.cast(0, pl.INT32)
    batch = pl.tensor.dim(num_sampled, 0)
    previous_token_ids = pl.create_tensor([batch], dtype=pl.INT64)
    with pl.at(
        level=pl.Level.CORE_GROUP,
        name_hint="dspark_markov_previous_tokens",
        deps=[start_tid],
    ) as previous_tokens_tid:
        for request in pl.range(batch):
            previous_token = pl.read(next_prefill_tokens, [request])
            if pl.read(num_sampled, [request]) > 0:
                previous_token = pl.read(last_sampled, [request])
            pl.write(previous_token_ids, [request], previous_token)

    markov_bias = pl.create_tensor([batch, VOCAB], dtype=pl.FP32)
    markov_embedding = pl.create_tensor([batch, DSPARK_MARKOV_RANK], dtype=pl.BF16)
    (
        markov_bias,
        markov_embedding,
        markov_embedding_tid,
        markov_logits_tid,
    ) = markov_head(
        previous_token_ids,
        markov_w1,
        markov_w2,
        markov_bias,
        markov_embedding,
        previous_tokens_tid,
    )

    confidence_scratch, confidence_tid = markov_confidence(
        head_hidden, markov_embedding, confidence_head_weight, confidence_scratch, batch, step, markov_embedding_tid,
    )

    partial_count = batch * (VOCAB // GREEDY_TILE)
    partials = pl.create_tensor([partial_count, GREEDY_PARTIAL_TILE], dtype=pl.FP32)
    base_rows = pl.tensor.dim(base_logits, 0)
    base_grid = pl.reshape(base_logits, [base_rows * (VOCAB // GREEDY_SEGMENT_WIDTH), GREEDY_SEGMENT_WIDTH])
    bias_grid = pl.reshape(markov_bias, [batch * (VOCAB // GREEDY_SEGMENT_WIDTH), GREEDY_SEGMENT_WIDTH])
    available_aivs = pl.system.available_aiv_count()
    with pl.spmd(
        pl.min(partial_count, available_aivs), name_hint="dspark_markov_greedy_partials",
        deps=[base_logits_ready_tid, markov_logits_tid],
    ) as partials_tid:
        for partial_idx in pl.range(pl.tile.get_block_idx(), partial_count, pl.tile.get_block_num()):
            partial_request = partial_idx // (VOCAB // GREEDY_TILE)
            partial_shard = partial_idx % (VOCAB // GREEDY_TILE)
            source_row = partial_request * DSPARK_QUERY_WIDTH + step
            base_begin = source_row * (VOCAB // GREEDY_SEGMENT_WIDTH) + partial_shard * GREEDY_ARGMAX_ROWS
            bias_begin = partial_request * (VOCAB // GREEDY_SEGMENT_WIDTH) + partial_shard * GREEDY_ARGMAX_ROWS
            base_tile = base_grid[base_begin:base_begin + GREEDY_ARGMAX_ROWS, :]
            bias_tile = bias_grid[bias_begin:bias_begin + GREEDY_ARGMAX_ROWS, :]
            scores = pl.add(base_tile, bias_tile)
            row_winners = pl.row_argmax(scores)
            row_scores = pl.full([GREEDY_ARGMAX_ROWS, GREEDY_ARGMAX_ROWS], dtype=pl.FP32, value=FP32_NEG_INF)
            row_maxima = pl.row_max(scores)
            row_scores[0:1, :] = pl.reshape(row_maxima, [1, GREEDY_ARGMAX_ROWS])
            winning_row = pl.cast(pl.read(pl.row_argmax(row_scores), [0, 0]), pl.INDEX)
            winning_column = pl.read(row_winners, [winning_row, 0])
            winning_score = pl.read(row_scores, [0, winning_row])
            partial_token = partial_shard * GREEDY_TILE + winning_row * GREEDY_SEGMENT_WIDTH + winning_column
            # One aligned row per shard. FP32 represents every vocabulary token ID exactly.
            partial_row = pl.full([1, GREEDY_PARTIAL_TILE], dtype=pl.FP32, value=0.0)
            pl.write(partial_row, [0, 0], winning_score)
            partial_token_i32 = pl.cast(partial_token, pl.INT32)
            pl.write(partial_row, [0, 1], pl.cast(partial_token_i32, pl.FP32))
            partials[partial_idx:partial_idx + 1, :] = partial_row

    with pl.spmd(
        pl.min(batch, available_aivs), name_hint="dspark_markov_greedy",
        deps=[partials_tid, confidence_tid],
    ) as greedy_tid:
        for request in pl.range(pl.tile.get_block_idx(), batch, pl.tile.get_block_num()):
            shard_scores = pl.full([GREEDY_ARGMAX_ROWS, GREEDY_REDUCE_TILE], dtype=pl.FP32, value=FP32_NEG_INF)
            for shard in pl.range(VOCAB // GREEDY_TILE):
                partial = request * (VOCAB // GREEDY_TILE) + shard
                pl.write(shard_scores, [0, shard], pl.read(partials, [partial, 0]))
            winning_shard = pl.read(pl.row_argmax(shard_scores), [0, 0])
            winning_token = pl.cast(0, pl.INT32)
            if winning_shard < VOCAB // GREEDY_TILE:
                winning_partial = request * (VOCAB // GREEDY_TILE) + winning_shard
                winning_token = pl.cast(pl.read(partials, [pl.cast(winning_partial, pl.INDEX), 1]), pl.INT32)
            token_row = draft_token_scratch[request:request + 1, 0:MARKOV_ID_PAD]
            pl.write(token_row, [0, pl.cast(step, pl.INDEX)], winning_token)
            draft_token_scratch[request:request + 1, 0:MARKOV_ID_PAD] = token_row

    return greedy_tid


@pl.jit.inline
def greedy_markov_step(
    head_hidden: pl.Tensor[[B_DYN, DSPARK_QUERY_WIDTH, D], pl.BF16],
    base_logits: pl.Tensor,
    markov_w1: pl.Tensor[[VOCAB, DSPARK_MARKOV_RANK], pl.BF16],
    markov_w2: pl.Tensor[[VOCAB, DSPARK_MARKOV_RANK], pl.BF16],
    confidence_head_weight: pl.Tensor[[1, D + DSPARK_MARKOV_RANK], pl.FP32],
    draft_token_scratch: pl.Tensor[[MARKOV_M_TILE, MARKOV_ID_PAD], pl.INT32],
    confidence_scratch: pl.Tensor[[DSPARK_QUERY_WIDTH, MARKOV_M_TILE], pl.FP32],
    base_logits_ready_tid: pl.Scalar[pl.TASK_ID],
    start_tid: pl.Scalar[pl.TASK_ID],
    step: pl.Scalar[pl.INT32],
):
    batch = pl.tensor.dim(head_hidden, 0)
    markov_embedding = pl.create_tensor([batch, DSPARK_MARKOV_RANK], dtype=pl.BF16)
    with pl.spmd(pl.min(batch, AIV_WORKERS), name_hint="dspark_markov_embedding", deps=[start_tid]) as markov_embedding_tid:
        pl.set_cache_policy(markov_w1, pl.CachePolicy.BYPASS)
        for request in pl.range(pl.tile.get_block_idx(), batch, AIV_WORKERS):
            previous = pl.read(draft_token_scratch, [request, step - 1])
            token = pl.cast(previous, pl.INDEX)
            markov_embedding[request:request + 1, :] = markov_w1[token:token + 1, :]
    candidate_rows = ((DSPARK_MAX_BATCH + 15) // 16) * MARKOV_PANEL_STRIDE
    maxima = pl.create_tensor([candidate_rows, 16], dtype=pl.FP32)
    indices = pl.create_tensor([candidate_rows, 16], dtype=pl.INT32)
    panels_tid = score_markov_panels(
        markov_embedding, markov_w2, base_logits, maxima, indices, batch, step,
        markov_embedding_tid, base_logits_ready_tid,
    )

    confidence_scratch, confidence_tid = markov_confidence(
        head_hidden, markov_embedding, confidence_head_weight, confidence_scratch, batch, step, markov_embedding_tid,
    )
    with pl.spmd(
        pl.min(batch, AIV_WORKERS),
        name_hint="dspark_markov_greedy",
        deps=[confidence_tid, panels_tid],
    ) as greedy_tid:
        for request in pl.range(pl.tile.get_block_idx(), batch, AIV_WORKERS):
            first_panel = request // 16 * MARKOV_PANEL_STRIDE
            candidates = maxima[first_panel:first_panel + MARKOV_PANEL_STRIDE, :]
            by_request = pl.transpose(candidates, 0, 1)
            lane = request % 16
            winning_panels = pl.row_argmax(by_request)
            winning_panel = pl.read(winning_panels, [lane, 0])
            winning_offset = pl.read(indices, [first_panel + pl.cast(winning_panel, pl.INDEX), lane])
            winning_token = pl.cast(winning_panel * MARKOV_PANEL_TILE, pl.INT32) + winning_offset
            token_row = draft_token_scratch[
                request : request + 1,
                0:MARKOV_ID_PAD,
            ]
            pl.write(token_row, [0, pl.cast(step, pl.INDEX)], winning_token)
            draft_token_scratch[
                request : request + 1,
                0:MARKOV_ID_PAD,
            ] = token_row

    return greedy_tid


@pl.jit.inline
def sample_from_base_logits(
    head_hidden: pl.Tensor[[B_DYN, DSPARK_QUERY_WIDTH, D], pl.BF16],
    base_logits: pl.Tensor,
    num_sampled: pl.Tensor[[B_DYN], pl.INT32],
    last_sampled: pl.Tensor[[B_DYN], pl.INT64],
    next_prefill_tokens: pl.Tensor[[B_DYN], pl.INT64],
    markov_w1: pl.Tensor[[VOCAB, DSPARK_MARKOV_RANK], pl.BF16],
    markov_w2: pl.Tensor[[VOCAB, DSPARK_MARKOV_RANK], pl.BF16],
    confidence_head_weight: pl.Tensor[[1, D + DSPARK_MARKOV_RANK], pl.FP32],
    draft_token_ids: pl.Tensor[[B_DYN, DSPARK_QUERY_WIDTH], pl.INT32],
    confidence_probs: pl.Tensor[[B_DYN, DSPARK_QUERY_WIDTH], pl.FP32],
    base_logits_ready_tid: pl.Scalar[pl.TASK_ID],
):
    batch = pl.tensor.dim(num_sampled, 0)
    draft_token_scratch = pl.create_tensor(
        [MARKOV_M_TILE, MARKOV_ID_PAD],
        dtype=pl.INT32,
    )
    confidence_scratch = pl.create_tensor(
        [DSPARK_QUERY_WIDTH, MARKOV_M_TILE],
        dtype=pl.FP32,
    )
    with pl.spmd(
        batch,
        name_hint="dspark_markov_token_scratch_zero",
    ) as token_scratch_zero_tid:
        request = pl.tile.get_block_idx()
        draft_token_scratch[
            request : request + 1,
            0:MARKOV_ID_PAD,
        ] = pl.full([1, MARKOV_ID_PAD], dtype=pl.INT32, value=0)
    final_step_tid = first_markov_step(
        head_hidden, base_logits, num_sampled, last_sampled, next_prefill_tokens,
        markov_w1, markov_w2, confidence_head_weight, draft_token_scratch, confidence_scratch,
        base_logits_ready_tid, token_scratch_zero_tid,
    )
    for step in pl.unroll(1, DSPARK_QUERY_WIDTH):
        final_step_tid = greedy_markov_step(
            head_hidden, base_logits, markov_w1, markov_w2, confidence_head_weight,
            draft_token_scratch, confidence_scratch, base_logits_ready_tid, final_step_tid, pl.cast(step, pl.INT32),
        )
    with pl.at(
        level=pl.Level.CORE_GROUP,
        name_hint="dspark_markov_token_output_copy",
        deps=[final_step_tid],
    ):
        for request in pl.range(batch):
            for output_step in pl.range(DSPARK_QUERY_WIDTH):
                pl.write(
                    draft_token_ids,
                    [request, output_step],
                    pl.read(draft_token_scratch, [request, output_step]),
                )
                pl.write(
                    confidence_probs,
                    [request, output_step],
                    pl.read(confidence_scratch, [output_step, request]),
                )
    return draft_token_ids, confidence_probs


@pl.jit
def markov_sample(
    head_hidden: pl.Tensor[[B_DYN, DSPARK_QUERY_WIDTH, D], pl.BF16],
    final_norm_weight: pl.Tensor[[D], pl.BF16],
    lm_head_weight: pl.Tensor[[VOCAB, D], pl.BF16],
    num_sampled: pl.Tensor[[B_DYN], pl.INT32],
    last_sampled: pl.Tensor[[B_DYN], pl.INT64],
    next_prefill_tokens: pl.Tensor[[B_DYN], pl.INT64],
    markov_w1: pl.Tensor[[VOCAB, DSPARK_MARKOV_RANK], pl.BF16],
    markov_w2: pl.Tensor[[VOCAB, DSPARK_MARKOV_RANK], pl.BF16],
    confidence_head_weight: pl.Tensor[[1, D + DSPARK_MARKOV_RANK], pl.FP32],
    draft_token_ids: pl.Out[pl.Tensor[[B_DYN, DSPARK_QUERY_WIDTH], pl.INT32]],
    confidence_probs: pl.Out[pl.Tensor[[B_DYN, DSPARK_QUERY_WIDTH], pl.FP32]],
):
    head_hidden.bind_dynamic(0, B_DYN)
    num_sampled.bind_dynamic(0, B_DYN)
    last_sampled.bind_dynamic(0, B_DYN)
    next_prefill_tokens.bind_dynamic(0, B_DYN)
    draft_token_ids.bind_dynamic(0, B_DYN)
    confidence_probs.bind_dynamic(0, B_DYN)
    base_logits = pl.create_tensor(
        [DSPARK_MOE_TOKENS, VOCAB],
        dtype=pl.FP32,
    )
    base_logits_tid = compute_base_logits(
        head_hidden,
        final_norm_weight,
        lm_head_weight,
        base_logits,
    )
    draft_token_ids, confidence_probs = sample_from_base_logits(
        head_hidden,
        base_logits,
        num_sampled,
        last_sampled,
        next_prefill_tokens,
        markov_w1,
        markov_w2,
        confidence_head_weight,
        draft_token_ids,
        confidence_probs,
        base_logits_tid,
    )
    return draft_token_ids, confidence_probs


def _distributed_markov_sample(
    head_hidden: pl.Tensor[[B_DYN, DSPARK_QUERY_WIDTH, D], pl.BF16],
    final_norm_weight: pl.Tensor[[D], pl.BF16],
    lm_head_weight: pl.Tensor[[VOCAB_PER_TP, D], pl.BF16, pl.NZ],
    logit_row_indices: pl.Tensor[[MAX_LOGIT_ROWS], pl.INT32],
    num_sampled: pl.Tensor[[B_DYN], pl.INT32],
    last_sampled: pl.Tensor[[B_DYN], pl.INT64],
    next_prefill_tokens: pl.Tensor[[B_DYN], pl.INT64],
    markov_w1: pl.Tensor[[VOCAB, DSPARK_MARKOV_RANK], pl.BF16],
    markov_w2: pl.Tensor[[VOCAB, DSPARK_MARKOV_RANK], pl.BF16],
    confidence_head_weight: pl.Tensor[[1, D + DSPARK_MARKOV_RANK], pl.FP32],
    hidden_window: pld.DistributedTensor[[GROUP_LOGIT_ROWS, D], pl.BF16],
    hidden_done: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    logits_window: pld.DistributedTensor[[MAX_LOGIT_ROWS, VOCAB], pl.FP32],
    logits_done: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    draft_token_ids: pl.Out[pl.Tensor[[B_DYN, DSPARK_QUERY_WIDTH], pl.INT32]],
    confidence_probs: pl.Out[pl.Tensor[[B_DYN, DSPARK_QUERY_WIDTH], pl.FP32]],
    group_base: pl.Scalar[pl.INT32],
    tp_rank: pl.Scalar[pl.INT32],
    ROW_CAPACITY: pl.constexpr,
):
    head_hidden.bind_dynamic(0, B_DYN)
    num_sampled.bind_dynamic(0, B_DYN)
    last_sampled.bind_dynamic(0, B_DYN)
    next_prefill_tokens.bind_dynamic(0, B_DYN)
    draft_token_ids.bind_dynamic(0, B_DYN)
    confidence_probs.bind_dynamic(0, B_DYN)
    normalized = pl.create_tensor([DSPARK_NORM_TOKENS, D], dtype=pl.BF16)
    final_norm_tid = normalize_head_hidden(
        head_hidden,
        final_norm_weight,
        normalized,
    )
    base_logits = pl.create_tensor([MAX_LOGIT_ROWS, VOCAB], dtype=pl.FP32)
    base_logits, base_logits_tid = project_lm_head_rows(
        normalized,
        lm_head_weight,
        logit_row_indices,
        base_logits,
        hidden_window,
        hidden_done,
        logits_window,
        logits_done,
        group_base,
        tp_rank,
        DONE_VALUE,
        final_norm_tid,
        ROW_CAPACITY,
        ROW_CAPACITY if ROW_CAPACITY < DRAFT_HEAD_ROWS else DRAFT_HEAD_ROW_TILE,
        gcd(TP_SIZE * ROW_CAPACITY, 64) if ROW_CAPACITY < DRAFT_HEAD_ROWS else DRAFT_HEAD_GATHER_ROWS,
        ROW_CAPACITY < DRAFT_HEAD_ROWS,
    )
    draft_token_ids, confidence_probs = sample_from_base_logits(
        head_hidden,
        base_logits,
        num_sampled,
        last_sampled,
        next_prefill_tokens,
        markov_w1,
        markov_w2,
        confidence_head_weight,
        draft_token_ids,
        confidence_probs,
        base_logits_tid,
    )
    return draft_token_ids, confidence_probs


# Preserve the standalone orchestration entry while exposing the same body as
# an inline stage for fused decode programs.
distributed_markov_sample = pl.jit.inline(auto_scope=False)(
    _distributed_markov_sample
)
l2_distributed_markov_sample = pl.jit(auto_scope=False)(
    _distributed_markov_sample
)


@pl.jit.host
def l3_distributed_markov_sample(
    head_hidden: pl.Tensor[[WORLD_SIZE, B_DYN, DSPARK_QUERY_WIDTH, D], pl.BF16],
    final_norm_weight: pl.Tensor[[WORLD_SIZE, D], pl.BF16],
    lm_head_weight: pl.Tensor[[WORLD_SIZE, VOCAB_PER_TP, D], pl.BF16],
    logit_row_indices: pl.Tensor[[WORLD_SIZE, MAX_LOGIT_ROWS], pl.INT32],
    num_sampled: pl.Tensor[[WORLD_SIZE, B_DYN], pl.INT32],
    last_sampled: pl.Tensor[[WORLD_SIZE, B_DYN], pl.INT64],
    next_prefill_tokens: pl.Tensor[[WORLD_SIZE, B_DYN], pl.INT64],
    markov_w1: pl.Tensor[[WORLD_SIZE, VOCAB, DSPARK_MARKOV_RANK], pl.BF16],
    markov_w2: pl.Tensor[[WORLD_SIZE, VOCAB, DSPARK_MARKOV_RANK], pl.BF16],
    confidence_head_weight: pl.Tensor[
        [WORLD_SIZE, 1, D + DSPARK_MARKOV_RANK], pl.FP32
    ],
    draft_token_ids: pl.Out[
        pl.Tensor[[WORLD_SIZE, B_DYN, DSPARK_QUERY_WIDTH], pl.INT32]
    ],
    confidence_probs: pl.Out[
        pl.Tensor[[WORLD_SIZE, B_DYN, DSPARK_QUERY_WIDTH], pl.FP32]
    ],
):
    head_hidden.bind_dynamic(1, B_DYN)
    num_sampled.bind_dynamic(1, B_DYN)
    last_sampled.bind_dynamic(1, B_DYN)
    next_prefill_tokens.bind_dynamic(1, B_DYN)
    draft_token_ids.bind_dynamic(1, B_DYN)
    confidence_probs.bind_dynamic(1, B_DYN)
    hidden_window_buf = pld.alloc_window_buffer(GROUP_LOGIT_ROWS * D * 2)
    logits_window_buf = pld.alloc_window_buffer(MAX_LOGIT_ROWS * VOCAB * 4)
    hidden_done_buf = pld.alloc_window_buffer(TP_SIZE * 4)
    logits_done_buf = pld.alloc_window_buffer(TP_SIZE * 4)

    for rank in pl.range(pld.world_size()):
        hidden_window = pld.window(
            hidden_window_buf,
            [GROUP_LOGIT_ROWS, D],
            dtype=pl.BF16,
        )
        logits_window = pld.window(
            logits_window_buf,
            [MAX_LOGIT_ROWS, VOCAB],
            dtype=pl.FP32,
        )
        hidden_done = pld.window(hidden_done_buf, [TP_SIZE, 1], dtype=pl.INT32)
        logits_done = pld.window(logits_done_buf, [TP_SIZE, 1], dtype=pl.INT32)
        l2_distributed_markov_sample(
            head_hidden[rank],
            final_norm_weight[rank],
            lm_head_weight[rank],
            logit_row_indices[rank],
            num_sampled[rank],
            last_sampled[rank],
            next_prefill_tokens[rank],
            markov_w1[rank],
            markov_w2[rank],
            confidence_head_weight[rank],
            hidden_window,
            hidden_done,
            logits_window,
            logits_done,
            draft_token_ids[rank],
            confidence_probs[rank],
            rank // TP_SIZE * TP_SIZE,
            rank % TP_SIZE,
            DRAFT_HEAD_ROWS,
            device=rank,
        )


def build_tensor_specs(batch: int, *, distributed: bool = False, world_size: int = WORLD_SIZE):
    """Build a deterministic nonzero Markov validation case."""
    import torch
    from golden import TensorSpec
    from utils import pack_nz

    if batch not in DSPARK_SUPPORTED_BATCHES:
        raise ValueError(f"unsupported DSpark batch {batch}; expected one of {DSPARK_SUPPORTED_BATCHES}")
    if distributed and (world_size < TP_SIZE or world_size % TP_SIZE):
        raise ValueError(f"world size {world_size} must be a positive multiple of TP={TP_SIZE}")

    def init_head_hidden():
        hidden = torch.ones(batch, DSPARK_QUERY_WIDTH, D, dtype=torch.bfloat16)
        request_delta = torch.arange(batch, dtype=torch.float32).view(batch, 1) / 64.0
        step_delta = torch.arange(DSPARK_QUERY_WIDTH, dtype=torch.float32).view(1, -1) / 32.0
        hidden[:, :, 0] = (0.25 + request_delta + step_delta).to(torch.bfloat16)
        if distributed:
            # Every TP rank owns a distinct SP request slice. A rank-specific
            # one-hot feature makes the fused SP-gather/TP-vocab path observable.
            rank_hidden = []
            for rank in range(world_size):
                group_hidden = hidden.clone()
                group_hidden[:, :, 1] = 1.0 + (rank // TP_SIZE) / 8.0
                group_hidden[:, :, 2 : 2 + TP_SIZE] = 0.0
                group_hidden[:, :, 2 + rank % TP_SIZE] = 1.0
                rank_hidden.append(group_hidden)
            return torch.stack(rank_hidden)
        return hidden

    def init_lm_head_weight():
        if distributed:
            weight = torch.zeros(
                world_size,
                VOCAB_PER_TP,
                D,
                dtype=torch.bfloat16,
            )
            for rank in range(world_size):
                if rank % TP_SIZE == 0:
                    # Rows 4+owner_tp have no Markov bias. Distinct winners for
                    # the SP owners prove their hidden rows are not duplicated.
                    for owner_tp in range(TP_SIZE):
                        weight[rank, 4 + owner_tp, 2 + owner_tp] = 8.0
            return pack_nz(weight)
        weight = torch.zeros(VOCAB, D, dtype=torch.bfloat16)
        weight[0, :LM_K_TILE] = 1.0 / LM_K_TILE
        return weight

    def init_last_sampled():
        return torch.arange(batch, dtype=torch.int64) % 2 + 2

    def init_next_prefill_tokens():
        return 3 - torch.arange(batch, dtype=torch.int64) % 2

    def init_markov_w1():
        weight = torch.zeros(VOCAB, DSPARK_MARKOV_RANK, dtype=torch.bfloat16)
        weight[0, 0] = 1.0
        weight[1, 0] = -1.0
        weight[2, 0] = 1.0
        weight[3, 0] = -1.0
        # First-step winners select the last vocabulary ID on the next step.
        weight[:2, 1] = 1.0
        weight[4 : 4 + TP_SIZE, 1] = 1.0
        weight[-1, 0] = -0.75
        weight[-1, 2] = 1.0
        weight[MARKOV_PANEL_TILE - 1, 0] = 0.5
        return weight

    def init_markov_w2():
        weight = torch.zeros(VOCAB, DSPARK_MARKOV_RANK, dtype=torch.bfloat16)
        weight[0, 0] = -4.0
        weight[1, 0] = 4.0
        weight[-1, 1] = 32.0
        weight[MARKOV_PANEL_TILE - 1 : MARKOV_PANEL_TILE + 1, 2] = 32.0
        return weight

    def init_confidence_head_weight():
        weight = torch.zeros(1, D + DSPARK_MARKOV_RANK, dtype=torch.float32)
        weight[0, 0] = 0.75
        weight[0, 1] = -0.25
        weight[0, D] = 0.5
        return weight

    def replicate(init_fn):
        value = init_fn()
        if distributed:
            return torch.stack([value] * world_size)
        return value

    def with_world(*shape):
        if distributed:
            return [world_size, *shape]
        return list(shape)

    specs = [
        TensorSpec(
            "head_hidden",
            with_world(batch, DSPARK_QUERY_WIDTH, D),
            torch.bfloat16,
            init_value=init_head_hidden,
        ),
        TensorSpec(
            "final_norm_weight",
            with_world(D),
            torch.bfloat16,
            init_value=lambda: replicate(
                lambda: torch.ones(D, dtype=torch.bfloat16)
            ),
        ),
        TensorSpec(
            "lm_head_weight",
            [world_size, VOCAB_PER_TP, D] if distributed else [VOCAB, D],
            torch.bfloat16,
            init_value=init_lm_head_weight,
            **({"resident": "stacked"} if distributed else {}),
        ),
    ]
    if distributed:
        active_tokens = batch * DSPARK_QUERY_WIDTH

        def init_logit_row_indices():
            indices = torch.full(
                (world_size, MAX_LOGIT_ROWS),
                -1,
                dtype=torch.int32,
            )
            indices[:, :active_tokens] = torch.arange(
                active_tokens,
                dtype=torch.int32,
            )
            return indices

        specs.append(
            TensorSpec(
                "logit_row_indices",
                [world_size, MAX_LOGIT_ROWS],
                torch.int32,
                init_value=init_logit_row_indices,
            )
        )

    specs.extend([
        TensorSpec(
            "num_sampled",
            with_world(batch),
            torch.int32,
            init_value=lambda: replicate(
                lambda: torch.arange(batch, dtype=torch.int32) % 2
            ),
        ),
        TensorSpec(
            "last_sampled",
            with_world(batch),
            torch.int64,
            init_value=lambda: replicate(init_last_sampled),
        ),
        TensorSpec(
            "next_prefill_tokens",
            with_world(batch),
            torch.int64,
            init_value=lambda: replicate(init_next_prefill_tokens),
        ),
        TensorSpec(
            "markov_w1",
            with_world(VOCAB, DSPARK_MARKOV_RANK),
            torch.bfloat16,
            init_value=lambda: replicate(init_markov_w1),
            **({"resident": "stacked"} if distributed else {}),
        ),
        TensorSpec(
            "markov_w2",
            with_world(VOCAB, DSPARK_MARKOV_RANK),
            torch.bfloat16,
            init_value=lambda: replicate(init_markov_w2),
            **({"resident": "stacked"} if distributed else {}),
        ),
        TensorSpec(
            "confidence_head_weight",
            with_world(1, D + DSPARK_MARKOV_RANK),
            torch.float32,
            init_value=lambda: replicate(init_confidence_head_weight),
            **({"resident": "stacked"} if distributed else {}),
        ),
        TensorSpec(
            "draft_token_ids",
            with_world(batch, DSPARK_QUERY_WIDTH),
            torch.int32,
        ),
        TensorSpec(
            "confidence_probs",
            with_world(batch, DSPARK_QUERY_WIDTH),
            torch.float32,
        ),
    ])
    return specs


def golden_nonzero_markov(tensors):
    """Validate the complete nonzero support and sequential Markov chain.

    ``tensors["lm_head_weight"]`` is always plain here: the non-distributed
    caller's own weight never carries pl.NZ (see ``compute_base_logits``),
    and the distributed caller unpacks its NZ-packed shards before calling in.
    """
    import torch

    hidden_fp32 = tensors["head_hidden"].float()
    inv_rms = torch.rsqrt(hidden_fp32.square().mean(dim=-1, keepdim=True) + EPS)
    normalized = (
        hidden_fp32 * inv_rms * tensors["final_norm_weight"].float()
    ).to(torch.bfloat16)
    # The other vocabulary rows score zero. Sorted IDs preserve full-vocabulary
    # argmax tie order even when the maxima belong to different panels.
    support = torch.tensor([*range(4 + TP_SIZE), MARKOV_PANEL_TILE - 1, MARKOV_PANEL_TILE, VOCAB - 1])
    base_logits = normalized.float().matmul(tensors["lm_head_weight"][support].float().t())
    bias_weights = tensors["markov_w2"][support].float()

    previous = torch.where(
        tensors["num_sampled"] > 0,
        tensors["last_sampled"],
        tensors["next_prefill_tokens"],
    ).long()
    for step in range(DSPARK_QUERY_WIDTH):
        embedding = tensors["markov_w1"].float().index_select(0, previous)
        confidence_input = torch.cat(
            [hidden_fp32[:, step], embedding],
            dim=-1,
        )
        confidence_logits = confidence_input.matmul(
            tensors["confidence_head_weight"].float().t()
        ).squeeze(-1)
        tensors["confidence_probs"][:, step] = torch.sigmoid(confidence_logits)
        markov_bias = embedding.matmul(bias_weights.t())
        scores = base_logits[:, step] + markov_bias
        assert torch.all(scores.max(dim=-1).values > 0)
        previous = support[torch.argmax(scores, dim=-1)]
        if step == 1:
            assert torch.all(previous == VOCAB - 1)
        elif step == 2:
            assert torch.all(scores[:, -3] == scores[:, -2])
            assert torch.all(previous == MARKOV_PANEL_TILE - 1)
        tensors["draft_token_ids"][:, step] = previous.to(torch.int32)


def golden_distributed_markov(tensors):
    """Apply the single-rank golden to every DP-owned TP-group result."""
    import torch

    from utils import unpack_nz

    for rank in range(WORLD_SIZE):
        group_base = rank // TP_SIZE * TP_SIZE
        # Unpack before concatenating: each rank's shard is its own independent
        # NZ block, and the packed bytes of two shards do not concatenate into
        # a valid larger NZ block.
        full_lm_head_weight = torch.cat(
            [
                unpack_nz(tensors["lm_head_weight"][group_base + tp_rank])
                for tp_rank in range(TP_SIZE)
            ],
            dim=0,
        )
        rank_tensors = {
            "head_hidden": tensors["head_hidden"][rank],
            "final_norm_weight": tensors["final_norm_weight"][rank],
            "lm_head_weight": full_lm_head_weight,
            "num_sampled": tensors["num_sampled"][rank],
            "last_sampled": tensors["last_sampled"][rank],
            "next_prefill_tokens": tensors["next_prefill_tokens"][rank],
            "markov_w1": tensors["markov_w1"][rank],
            "markov_w2": tensors["markov_w2"][rank],
            "confidence_head_weight": tensors["confidence_head_weight"][rank],
            "draft_token_ids": tensors["draft_token_ids"][rank],
            "confidence_probs": tensors["confidence_probs"][rank],
        }
        golden_nonzero_markov(rank_tensors)


if __name__ == "__main__":
    import argparse
    from golden import ratio_allclose, run

    parser = argparse.ArgumentParser(description="Validate the DeepSeek V4 DSpark Markov sampler.")
    parser.add_argument("--batch", type=int, choices=DSPARK_SUPPORTED_BATCHES, default=4)
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a2a3"], default="a2a3")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("--distributed", action="store_true")
    parser.add_argument("--tp", type=int, default=TP_SIZE, choices=[1, 2, 4, 8, 16])
    parser.add_argument("--dp", type=int, default=1, choices=[1, 2, 4, 8, 16])
    parser.add_argument("-d", "--device", default="0")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--dump-passes", action="store_true")
    args = parser.parse_args()

    assert args.tp == TP_SIZE
    assert args.dp * args.tp == WORLD_SIZE
    config = dict(
        dump_passes=args.dump_passes, backend_type=args.backend_type,
        execution_mode=args.execution_mode, ring_heap=LM_HEAD_RING_HEAP,
    )
    fn = markov_sample
    golden_fn = golden_nonzero_markov
    if args.distributed:
        device_ids = [int(device) for device in args.device.split(",")]
        assert len(device_ids) >= WORLD_SIZE
        fn = l3_distributed_markov_sample
        golden_fn = golden_distributed_markov
        config["ring_heap"] = LM_HEAD_RING_HEAP
        config["distributed_config"] = DistributedConfig(
            device_ids=device_ids[:WORLD_SIZE],
            num_sub_workers=0,
        )
    else:
        config["device_id"] = int(args.device)

    result = run(
        fn=fn,
        specs=build_tensor_specs(args.batch, distributed=args.distributed),
        golden_fn=golden_fn,
        config=config,
        compare_fn={"draft_token_ids": ratio_allclose(atol=0, rtol=0, max_error_ratio=0)},
        rtol=2e-3,
        atol=2e-3,
        compile_only=args.compile_only,
    )
    if not result.passed:
        if result.error:
            print(result.error)
        raise SystemExit(1)
