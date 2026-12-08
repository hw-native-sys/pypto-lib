# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""V4.1 DSpark Markov sampling."""

import pypto.language as pl
import torch

from config import (
    B_DYN, DP_SIZE, DECODE_SEQ,
    DSPARK_MARKOV_RANK, DSPARK_QUERY_WIDTH,
    EP_SIZE, FLASH, DECODE_BATCH,
    SUPPORTED_EP_SIZES, SUPPORTED_LM_HEAD_TP_SIZES, LM_HEAD_TP_SIZE,
)
from decode_metadata import (
    STATE_ANCHOR, STATE_DRAFT_COUNT, STATE_GENERATION, STATE_LIMIT, STATE_META_WIDTH,
    STATE_PROPOSAL_START, STATE_VALID,
)
from sample import (
    ARGMAX_BLOCK_TILE, ARGMAX_WIDTH_TILE, CATEGORICAL_WIDTH_TILE, PROPOSAL_STREAM, SAMPLING_EPS,
    PROPOSAL_BLOCKS_PER_PANEL, PROPOSAL_MASS_STRIDE, PROPOSAL_PANEL_WIDTH,
    _filter_logits, golden_categorical, golden_dspark_probs,
    _select_markov_proposal_token, _markov_normalizer,
)


PROPOSAL_PARAMS_DYN = pl.dynamic("MARKOV_PROPOSAL_PARAMS")

# model config
D = FLASH.hidden_size
VOCAB = FLASH.vocab_size
MARKOV_RANK = DSPARK_MARKOV_RANK

# Shared logit capacity.
LOGIT_ROWS = (DECODE_BATCH * DSPARK_QUERY_WIDTH + 15) // 16 * 16
GROUP_LOGIT_ROWS = LM_HEAD_TP_SIZE * LOGIT_ROWS

# tiling
VOCAB_TILE = 256
MARKOV_SLOT_BYTES = 8 * VOCAB_TILE * 4
MARKOV_RING_BYTES = 4 * MARKOV_SLOT_BYTES
ONE_HOT_TILE = 1280
DRAFT_STATE_STRIDE = 16
DRAFT_STATE_COLUMNS = DSPARK_QUERY_WIDTH * DRAFT_STATE_STRIDE
PARTIAL_STRIDE = 16
PARTIAL_TILE = 64 * PARTIAL_STRIDE
PROPOSAL_OWNER_TILE = (DECODE_BATCH + 15) // 16 * 16

if (D, MARKOV_RANK) != (5120, 256) or not 1 <= DSPARK_QUERY_WIDTH <= 8:
    raise ValueError("Markov recurrence requires hidden_size=5120, rank=256, and one to eight steps")
if VOCAB % PROPOSAL_PANEL_WIDTH:
    raise ValueError("Markov probability panels must cover the vocabulary exactly")
if VOCAB % VOCAB_TILE != 0:
    raise ValueError("Markov recurrence requires complete 256-column vocabulary panels")
if EP_SIZE % LM_HEAD_TP_SIZE:
    raise ValueError("EP must be divisible by LM head TP")


@pl.jit.inline(auto_scope=False)
def _send_markov_bias(
    full_left: pl.Tile[[16, 256], pl.BF16, pl.Mem.Left],
    panel_l1: pl.Tile[[VOCAB_TILE, 256], pl.BF16, pl.Mem.Mat],
):
    transposed = pl.tile.transpose_view(panel_l1)
    acc = pl.create_tile([16, VOCAB_TILE], dtype=pl.FP32, target_memory=pl.Mem.Acc)
    for k in pl.pipeline(0, 256, 64, stage=2):
        left_k = pl.tile.slice(full_left, [16, 64], [0, k])
        right_k = pl.tile.extract(transposed, k, 0, [64, VOCAB_TILE], target_memory=pl.Mem.Right)
        acc = pl.tile.matmul_acc(acc, left_k, right_k, init_cond=(k == 0))
    pl.system.tpush_to_aiv(acc, split=1, id=0)


@pl.jit.inline(auto_scope=False)
def _store_markov_confidence(
    hidden: pl.Tensor,
    embed: pl.Tensor,
    confidence_weight: pl.Tensor,
    confidence_state: pl.Out[pl.Tensor],
    row: pl.Scalar[pl.INDEX],
    step: pl.Scalar[pl.INDEX],
):
    hidden_row = row * DSPARK_QUERY_WIDTH + step
    hidden_vec_tile = pl.load(hidden, [hidden_row, 0], [1, D], target_memory=pl.Mem.Vec)
    hidden_vec = pl.reshape(hidden_vec_tile, [D])
    embedding_vec_tile = pl.load(embed, [row, 0], [1, 256], target_memory=pl.Mem.Vec)
    embedding_vec = pl.reshape(embedding_vec_tile, [256])
    weight_tile = pl.load(confidence_weight, [0, 0], [1, D + 256], target_memory=pl.Mem.Vec)
    weight = pl.reshape(weight_tile, [D + 256])
    conf_tile = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        dot_mask = pl.reg.full_mask(lanes=64)
        dot_out = pl.reg.active_mask(16, lanes=64)
        total = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        for chunk in pl.hardware_loop(D // 64):
            bf = pl.reg.load(hidden_vec, chunk * 64, lanes=64)
            fp = pl.reg.convert(bf, dtype=pl.FP32)
            wt = pl.reg.load(weight, chunk * 64, lanes=64)
            prod = pl.reg.mul(fp, wt, dot_mask)
            total = pl.reg.add(total, prod, dot_mask)
        for chunk in pl.hardware_loop(4):
            bf = pl.reg.load(embedding_vec, chunk * 64, lanes=64)
            fp = pl.reg.convert(bf, dtype=pl.FP32)
            wt = pl.reg.load(weight, D + chunk * 64, lanes=64)
            prod = pl.reg.mul(fp, wt, dot_mask)
            total = pl.reg.add(total, prod, dot_mask)
        dot = pl.reg.reduce_sum(total, dot_mask, reassoc=True)
        val = pl.reg.broadcast(dot, lanes=64, dtype=pl.FP32)
        negval = pl.reg.muls(val, -1.0, dot_mask)
        denom = pl.reg.adds(pl.reg.exp(negval, dot_mask), 1.0, dot_mask)
        one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
        probability = pl.reg.div(one, denom, dot_mask)
        _conf = pl.reg.store(conf_tile, 0, probability, dot_out)
    conf_view = pl.reshape(conf_tile, [1, 64])
    conf_line = pl.tile.set_validshape(conf_view, 1, 16)
    confidence_state = pl.store(conf_line, [row, step * 16], confidence_state)
    return confidence_state


@pl.jit.incore(level=pl.Level.AIC)
def _markov_proposal_cube(
    base: pl.Tensor,
    hidden: pl.Tensor,
    anchor_ids: pl.Tensor,
    markov_w1: pl.Tensor,
    markov_w2: pl.Tensor,
    confidence_weight: pl.Tensor,
    temperatures: pl.Tensor,
    top_ks: pl.Tensor,
    top_ps: pl.Tensor,
    seeds: pl.Tensor,
    first_positions: pl.Tensor,
    scores_grid: pl.Tensor,
    route: pl.Tensor[[16], pl.INT32],
    proposal_probs: pl.Out[pl.Tensor],
    embedding: pl.Out[pl.Tensor],
    scores: pl.Out[pl.Tensor],
    filtered: pl.Out[pl.Tensor],
    weights: pl.Out[pl.Tensor],
    row_stats: pl.Out[pl.Tensor],
    partial_maxima: pl.Out[pl.Tensor],
    masses: pl.Out[pl.Tensor],
    draft_state: pl.Out[pl.Tensor],
    confidence_state: pl.Out[pl.Tensor],
    draft_ids: pl.Out[pl.Tensor],
    confidences: pl.Out[pl.Tensor],
):
    pl.func_attr({"split_aiv": True})
    peer = pl.system.import_peer_buffer(name="markov_bias", peer_func="_markov_proposal_vector")
    pl.system.aic_initialize_pipe(peer, dir_mask=1, slot_size=MARKOV_SLOT_BYTES, slot_num=4, id=0)
    route_value = pl.read(route, [0])
    if route_value == 0:
        block = pl.tile.get_block_idx()
        blocks = pl.tile.get_block_num()
        batch = pl.tensor.dim(anchor_ids, 0)
        # Reuse the first two W2 panels across all steps.
        first_weight = pl.load(markov_w2, [block * VOCAB_TILE, 0], [VOCAB_TILE, 256], target_memory=pl.Mem.Mat)
        second_weight = pl.load(markov_w2, [(block + blocks) * VOCAB_TILE, 0], [VOCAB_TILE, 256], target_memory=pl.Mem.Mat)
        pl.system.cacheinvalid()
        pl.system.fence()
        pl.system.syncall(core_type=pl.KernelType.MIX)
        pl.system.cacheinvalid()
        for step in pl.range(DSPARK_QUERY_WIDTH):
            for first in pl.range(0, batch, 16):
                embed_l1 = pl.load(embedding, [first, 0], [16, 256], target_memory=pl.Mem.Mat)
                full_left = pl.tile.extract(embed_l1, 0, 0, [16, 256], target_memory=pl.Mem.Left)
                _send_markov_bias(full_left, first_weight)
                _send_markov_bias(full_left, second_weight)
                for wave in pl.pipeline((VOCAB // VOCAB_TILE + blocks - 1 - block) // blocks - 2, stage=2):
                    panel_index = block + (wave + 2) * blocks
                    col = panel_index * VOCAB_TILE
                    panel_l1 = pl.load(markov_w2, [col, 0], [VOCAB_TILE, 256], target_memory=pl.Mem.Mat)
                    _send_markov_bias(full_left, panel_l1)
            pl.system.cacheinvalid()
            pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.MIX)
            pl.system.cacheinvalid()
        pl.system.cacheinvalid()
        pl.system.fence()
        pl.system.syncall(core_type=pl.KernelType.MIX)
        pl.system.cacheinvalid()
    else:
        block = pl.tile.get_block_idx()
        blocks = pl.tile.get_block_num()
        padded = pl.tensor.dim(embedding, 0)
        # Keep two vocabulary panels in L1 across the dependent steps.
        first_weight = pl.load(markov_w2, [block * VOCAB_TILE, 0], [VOCAB_TILE, MARKOV_RANK], target_memory=pl.Mem.Mat)
        second_weight = pl.load(markov_w2, [(block + blocks) * VOCAB_TILE, 0], [VOCAB_TILE, MARKOV_RANK], target_memory=pl.Mem.Mat)
        for step in pl.range(DSPARK_QUERY_WIDTH):
            pl.system.cacheinvalid()
            pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.MIX)
            pl.system.cacheinvalid()
            for row in pl.range(0, padded, 16):
                left = pl.load(embedding, [row, 0], [16, MARKOV_RANK], target_memory=pl.Mem.Mat)
                left_l0 = pl.tile.extract(left, 0, 0, [16, MARKOV_RANK], target_memory=pl.Mem.Left)
                _send_markov_bias(left_l0, first_weight)
                _send_markov_bias(left_l0, second_weight)
                for wave in pl.pipeline((VOCAB // VOCAB_TILE + blocks - 1 - block) // blocks - 2, stage=2):
                    col = (block + (wave + 2) * blocks) * VOCAB_TILE
                    panel = pl.load(markov_w2, [col, 0], [VOCAB_TILE, MARKOV_RANK], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    _send_markov_bias(left_l0, panel)
        pl.system.cacheinvalid()
        pl.system.fence()
        pl.system.syncall(core_type=pl.KernelType.MIX)
        pl.system.cacheinvalid()


@pl.jit.inline
def _publish_markov_probabilities(
    weights: pl.Tensor, stats: pl.Tensor, draft_state: pl.Tensor, probabilities: pl.Tensor,
    temps: pl.Tensor, batch: pl.Scalar[pl.INDEX], worker: pl.Scalar[pl.INDEX],
    workers: pl.Scalar[pl.INDEX], step: pl.Scalar[pl.INDEX],
    probability_rows: pl.Tensor, publish_to_state: pl.constexpr,
):
    chunks = VOCAB // ARGMAX_BLOCK_TILE
    # Each request owns a disjoint group of AIVs and assigns them disjoint vocabulary panels.
    for request in pl.range(worker % pl.max(batch, 1), batch, workers):
        output_row = pl.read(probability_rows, [request])
        if output_row >= 0:
            lanes = pl.max(1, (workers + batch - 1 - request) // batch)
            first = worker // batch
            if pl.read(temps, [request * DECODE_SEQ]) >= SAMPLING_EPS:
                divisor = pl.read(stats, [request, 0])
                for chunk in pl.range(first, chunks, lanes):
                    col = chunk * ARGMAX_BLOCK_TILE
                    raw = weights[request : request + 1, col : col + ARGMAX_BLOCK_TILE]
                    values = pl.div(raw, divisor)
                    dest = step * VOCAB + col
                    if publish_to_state:
                        words = pl.reinterpret_view(values, pl.INT32)
                        state_column = STATE_PROPOSAL_START + dest
                        probabilities[output_row : output_row + 1, state_column : state_column + ARGMAX_BLOCK_TILE] = words
                    else:
                        probabilities[output_row : output_row + 1, dest : dest + ARGMAX_BLOCK_TILE] = values
            else:
                token = pl.read(draft_state, [request, step * DRAFT_STATE_STRIDE])
                for chunk in pl.range(first, chunks, lanes):
                    col = chunk * ARGMAX_BLOCK_TILE
                    values = pl.full([1, ARGMAX_BLOCK_TILE], dtype=pl.FP32, value=0.0)
                    if token >= col and token < col + ARGMAX_BLOCK_TILE:
                        pl.write(values, [0, token - col], 1.0)
                    dest = step * VOCAB + col
                    if publish_to_state:
                        words = pl.reinterpret_view(values, pl.INT32)
                        state_column = STATE_PROPOSAL_START + dest
                        probabilities[output_row : output_row + 1, state_column : state_column + ARGMAX_BLOCK_TILE] = words
                    else:
                        probabilities[output_row : output_row + 1, dest : dest + ARGMAX_BLOCK_TILE] = values
    return probabilities


@pl.jit.inline(auto_scope=False)
def _publish_markov_outputs(
    draft_state: pl.Tensor,
    confidence_state: pl.Tensor,
    draft_ids: pl.Out[pl.Tensor],
    confidences: pl.Out[pl.Tensor],
    batch: pl.Scalar[pl.INDEX],
    worker: pl.Scalar[pl.INDEX],
    workers: pl.Scalar[pl.INDEX],
):
    """Pack the aligned per-step records into draft IDs and confidences."""
    for first_row in pl.range(worker * 8, batch, workers * 8):
        rows = pl.min(8, batch - first_row)
        draft_tile = pl.load(draft_state, [first_row, 0], [8, DRAFT_STATE_COLUMNS], valid_shape=[rows, DRAFT_STATE_COLUMNS], target_memory=pl.Mem.Vec)
        draft_rows_full = pl.tile.set_validshape(draft_tile, 8, DRAFT_STATE_COLUMNS)
        draft_rows = pl.reshape(draft_rows_full, [8 * DRAFT_STATE_COLUMNS])
        conf_tile = pl.load(confidence_state, [first_row, 0], [8, DRAFT_STATE_COLUMNS], valid_shape=[rows, DRAFT_STATE_COLUMNS], target_memory=pl.Mem.Vec)
        confidence_rows_full = pl.tile.set_validshape(conf_tile, 8, DRAFT_STATE_COLUMNS)
        confidence_rows = pl.reshape(confidence_rows_full, [8 * DRAFT_STATE_COLUMNS])
        pack_i = pl.create_tile([64], dtype=pl.INT32, target_memory=pl.Mem.Vec)
        pack_c = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            pack_mask = pl.reg.active_mask(DSPARK_QUERY_WIDTH, lanes=64)
            lane_idx = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
            col_idx = pl.reg.muls(lane_idx, DRAFT_STATE_STRIDE, pack_mask)
            for publish_row in pl.hardware_loop(rows):
                pack_offset = pl.reg.adds(col_idx, pl.cast(publish_row * DRAFT_STATE_COLUMNS, pl.UINT32), pack_mask)
                draft_values = pl.reg.gather(draft_rows, pack_offset, pack_mask)
                conf_values = pl.reg.gather(confidence_rows, pack_offset, pack_mask)
                _draft = pl.reg.store(pack_i, publish_row * 8, draft_values, pack_mask)
                _conf = pl.reg.store(pack_c, publish_row * 8, conf_values, pack_mask)
        draft_out = pl.tile.set_validshape(pl.reshape(pack_i, [8, 8]), rows, DSPARK_QUERY_WIDTH)
        confidence_out = pl.tile.set_validshape(pl.reshape(pack_c, [8, 8]), rows, DSPARK_QUERY_WIDTH)
        draft_ids = pl.store(draft_out, [first_row, 0], draft_ids)
        confidences = pl.store(confidence_out, [first_row, 0], confidences)
    return draft_ids, confidences


@pl.jit.incore(level=pl.Level.AIV)
def _markov_proposal_vector(
    base: pl.Tensor,
    hidden: pl.Tensor,
    anchor_ids: pl.Tensor,
    markov_w1: pl.Tensor,
    markov_w2: pl.Tensor,
    confidence_weight: pl.Tensor,
    temperatures: pl.Tensor,
    top_ks: pl.Tensor,
    top_ps: pl.Tensor,
    seeds: pl.Tensor,
    first_positions: pl.Tensor,
    scores_grid: pl.Tensor,
    probability_rows: pl.Tensor,
    route: pl.Tensor[[16], pl.INT32],
    proposal_probs: pl.InOut[pl.Tensor],
    embedding: pl.Out[pl.Tensor],
    scores: pl.Out[pl.Tensor],
    filtered: pl.Out[pl.Tensor],
    weights: pl.Out[pl.Tensor],
    row_stats: pl.Out[pl.Tensor],
    partial_maxima: pl.Out[pl.Tensor],
    partials: pl.Out[pl.Tensor],
    masses: pl.Out[pl.Tensor],
    draft_state: pl.Out[pl.Tensor],
    greedy_drafts: pl.Out[pl.Tensor],
    confidence_state: pl.Out[pl.Tensor],
    draft_ids: pl.Out[pl.Tensor],
    confidences: pl.Out[pl.Tensor],
    publish_to_state: pl.constexpr,
):
    pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
    ring = pl.system.reserve_buffer(name="markov_bias", size=MARKOV_RING_BYTES)
    pl.system.aiv_initialize_pipe(ring, dir_mask=1, slot_size=MARKOV_SLOT_BYTES, slot_num=4, id=0)
    route_value = pl.read(route, [0])
    if route_value == 0:
        block = pl.tile.get_block_idx()
        blocks = pl.tile.get_block_num()
        lane = pl.tile.get_subblock_idx()
        worker = block * 2 + lane
        batch = pl.tensor.dim(anchor_ids, 0)
        padded_rows = pl.tensor.dim(embedding, 0)
        for row in pl.range(worker, padded_rows, blocks * 2):
            anchor_token = pl.read(anchor_ids, [pl.min(row, batch - 1)])
            initial = pl.load(markov_w1, [anchor_token, 0], [1, 256], target_memory=pl.Mem.Vec)
            embedding = pl.store(initial, [row, 0], embedding)
        pl.system.barrier(pipe=pl.PipeType.ALL)
        pl.system.cacheinvalid()
        pl.system.fence()
        pl.system.syncall(core_type=pl.KernelType.MIX)
        pl.system.cacheinvalid()
        for step in pl.range(DSPARK_QUERY_WIDTH):
            # High-numbered lanes compute confidence from the preceding embedding.
            for row in pl.range(blocks * 2 - 1 - worker, batch, blocks * 2):
                confidence_state = _store_markov_confidence(
                    hidden, embedding, confidence_weight,
                    confidence_state, row, step,
                )
            for first in pl.range(0, batch, 16):
                row0 = first + lane * 8
                valid = pl.max(0, pl.min(batch - row0, 8))
                best_tile = pl.create_tile([512], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                id_tile = pl.create_tile([512], dtype=pl.INT32, target_memory=pl.Mem.Vec)
                with pl.reg_scope():
                    init_mask = pl.reg.full_mask(lanes=64)
                    negative_inf_bits = pl.reg.broadcast(-8388608, lanes=64, dtype=pl.INT32)
                    neginf = pl.reg.interpret_cast(negative_inf_bits, dtype=pl.FP32)
                    zero = pl.reg.broadcast(0, lanes=64, dtype=pl.INT32)
                    for init_row in pl.hardware_loop(valid):
                        _init_scores = pl.reg.store(best_tile, init_row * 64, neginf, init_mask)
                        _init_ids = pl.reg.store(id_tile, init_row * 64, zero, init_mask)
                if valid > 0:
                    for panel in pl.range(block, VOCAB // VOCAB_TILE, blocks):
                        col = panel * VOCAB_TILE
                        logit_col = step * VOCAB + col
                        base_tile = pl.load(base, [row0, logit_col], [8, VOCAB_TILE], valid_shape=[valid, VOCAB_TILE], target_memory=pl.Mem.Vec)
                        bias = pl.system.tpop_from_aic(shape=[8, VOCAB_TILE], dtype=pl.FP32, split=1, id=0)
                        base_full = pl.tile.set_validshape(base_tile, 8, VOCAB_TILE)
                        panel_sum = pl.add(base_full, bias)
                        pl.system.tfree_to_aic(bias, id=0)
                        panel_scores = pl.reshape(panel_sum, [8 * VOCAB_TILE])
                        first_token_id = pl.cast(col, pl.INT32)
                        with pl.reg_scope():
                            score_mask = pl.reg.full_mask(lanes=64)
                            for score_row in pl.hardware_loop(valid):
                                best = pl.reg.load(best_tile, score_row * 64, lanes=64)
                                winner = pl.reg.load(id_tile, score_row * 64, lanes=64)
                                token_col = pl.reg.index_gen(first_token_id, lanes=64, dtype=pl.INT32)
                                for seg in pl.hardware_loop(VOCAB_TILE // 64):
                                    score = pl.reg.load(panel_scores, score_row * VOCAB_TILE + seg * 64, lanes=64)
                                    better = pl.reg.compare(score, best, score_mask, predicate="gt")
                                    best = pl.reg.select(better, score, best)
                                    winner = pl.reg.select(better, token_col, winner)
                                    token_col = pl.reg.adds(token_col, 64, score_mask)
                                _save_scores = pl.reg.store(best_tile, score_row * 64, best, score_mask)
                                _save_ids = pl.reg.store(id_tile, score_row * 64, winner, score_mask)
                else:
                    for panel in pl.range(block, VOCAB // VOCAB_TILE, blocks):
                        discard = pl.system.tpop_from_aic(shape=[8, VOCAB_TILE], dtype=pl.FP32, split=1, id=0)
                        pl.system.tfree_to_aic(discard, id=0)
                if valid > 0:
                    block_tile = pl.create_tile([8 * PARTIAL_STRIDE], dtype=pl.INT32, target_memory=pl.Mem.Vec)
                    with pl.reg_scope():
                        partial_mask = pl.reg.full_mask(lanes=64)
                        half_line = pl.reg.active_mask(8, lanes=64)
                        invalid_id = pl.reg.broadcast(2147483647, lanes=64, dtype=pl.INT32)
                        for partial_row in pl.hardware_loop(valid):
                            lane_scores = pl.reg.load(best_tile, partial_row * 64, lanes=64)
                            lane_ids = pl.reg.load(id_tile, partial_row * 64, lanes=64)
                            highest = pl.reg.reduce_max(lane_scores, partial_mask)
                            block_max = pl.reg.broadcast(highest, lanes=64, dtype=pl.FP32)
                            ties = pl.reg.compare(lane_scores, block_max, partial_mask, predicate="eq")
                            selected = pl.reg.select(ties, lane_ids, invalid_id)
                            lowest_id = pl.reg.reduce_min(selected, partial_mask)
                            chosen = pl.reg.broadcast(lowest_id, lanes=64, dtype=pl.INT32)
                            # One 64-byte record per block. Each half occupies one aligned vector store.
                            score_bits = pl.reg.interpret_cast(block_max, dtype=pl.INT32)
                            _partial_scores = pl.reg.store(block_tile, partial_row * PARTIAL_STRIDE, score_bits, half_line)
                            _partial_ids = pl.reg.store(block_tile, partial_row * PARTIAL_STRIDE + 8, chosen, half_line)
                    active_partials = pl.tile.set_validshape(pl.reshape(block_tile, [8, PARTIAL_STRIDE]), valid, PARTIAL_STRIDE)
                    partials = pl.store(active_partials, [row0, block * PARTIAL_STRIDE], partials)
            pl.system.barrier(pipe=pl.PipeType.ALL)
            pl.system.cacheinvalid()
            pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.AIV)
            pl.system.cacheinvalid()
            for row in pl.range(worker, batch, blocks * 2):
                block_results_tile = pl.load(
                    partials, [row, 0], [1, PARTIAL_TILE],
                    valid_shape=[1, blocks * PARTIAL_STRIDE], target_memory=pl.Mem.Vec,
                )
                block_results_full = pl.tile.set_validshape(block_results_tile, 1, PARTIAL_TILE)
                block_results = pl.reshape(block_results_full, [PARTIAL_TILE])
                token_tile = pl.create_tile([64], dtype=pl.INT32, target_memory=pl.Mem.Vec)
                with pl.reg_scope():
                    winner_mask = pl.reg.full_mask(lanes=64)
                    active = pl.reg.active_mask(blocks, lanes=64)
                    winner_out = pl.reg.active_mask(16, lanes=64)
                    ix = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
                    partial_offsets = pl.reg.muls(ix, PARTIAL_STRIDE, winner_mask)
                    score_words = pl.reg.gather(block_results, partial_offsets, active)
                    vals = pl.reg.interpret_cast(score_words, dtype=pl.FP32)
                    id_offsets = pl.reg.adds(partial_offsets, 8, winner_mask)
                    candidates = pl.reg.gather(block_results, id_offsets, active)
                    high = pl.reg.reduce_max(vals, active)
                    global_max = pl.reg.broadcast(high, lanes=64, dtype=pl.FP32)
                    eq = pl.reg.compare(vals, global_max, active, predicate="eq")
                    invalid_winner = pl.reg.broadcast(2147483647, lanes=64, dtype=pl.INT32)
                    tied = pl.reg.select(eq, candidates, invalid_winner)
                    low = pl.reg.reduce_min(tied, active)
                    token_reg = pl.reg.broadcast(low, lanes=64, dtype=pl.INT32)
                    _id = pl.reg.store(token_tile, 0, token_reg, winner_out)
                token_view = pl.reshape(token_tile, [1, 64])
                token_line = pl.tile.set_validshape(token_view, 1, 16)
                greedy_drafts = pl.store(token_line, [row, step * 16], greedy_drafts)
                if step + 1 < DSPARK_QUERY_WIDTH:
                    next_id = pl.tile.read(token_tile, [0])
                    next_e = pl.load(markov_w1, [next_id, 0], [1, 256], target_memory=pl.Mem.Vec)
                    embedding = pl.store(next_e, [row, 0], embedding)
            pl.system.barrier(pipe=pl.PipeType.ALL)
            pl.system.cacheinvalid()
            pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.MIX)
            pl.system.cacheinvalid()
        if pl.read(route, [1]) != 0:
            tiles_per_row = VOCAB // ONE_HOT_TILE
            for chunk in pl.range(worker, batch * DSPARK_QUERY_WIDTH * tiles_per_row, blocks * 2):
                row = chunk // (DSPARK_QUERY_WIDTH * tiles_per_row)
                output_row = pl.read(probability_rows, [row])
                if output_row >= 0:
                    step_id = chunk // tiles_per_row % DSPARK_QUERY_WIDTH
                    col = chunk % tiles_per_row * ONE_HOT_TILE
                    chosen_id = pl.read(greedy_drafts, [row, step_id * 16])
                    one_hot = pl.full([1, ONE_HOT_TILE], dtype=pl.FP32, value=0.0)
                    if chosen_id >= col and chosen_id < col + ONE_HOT_TILE:
                        pl.write(one_hot, [0, chosen_id - col], 1.0)
                    dst = step_id * VOCAB + col
                    if publish_to_state:
                        words = pl.reinterpret_view(one_hot, pl.INT32)
                        state_column = STATE_PROPOSAL_START + dst
                        proposal_probs[output_row : output_row + 1, state_column : state_column + ONE_HOT_TILE] = words
                    else:
                        proposal_probs[output_row : output_row + 1, dst : dst + ONE_HOT_TILE] = one_hot
        draft_ids, confidences = _publish_markov_outputs(
            greedy_drafts, confidence_state, draft_ids, confidences, batch, worker, blocks * 2,
        )
        pl.system.barrier(pipe=pl.PipeType.ALL)
        pl.system.cacheinvalid()
        pl.system.fence()
        pl.system.syncall(core_type=pl.KernelType.MIX)
        pl.system.cacheinvalid()
    else:
        block = pl.tile.get_block_idx()
        blocks = pl.tile.get_block_num()
        lane = pl.tile.get_subblock_idx()
        worker = block * 2 + lane
        workers = blocks * 2
        padded = pl.tensor.dim(embedding, 0)
        batch = pl.tensor.dim(scores, 0)
        chunks = VOCAB // PROPOSAL_PANEL_WIDTH
        for request in pl.range(worker, padded, workers):
            anchor_token = pl.read(anchor_ids, [pl.min(request, batch - 1)])
            initial = pl.load(markov_w1, [anchor_token, 0], [1, MARKOV_RANK], target_memory=pl.Mem.Vec)
            embedding = pl.store(initial, [request, 0], embedding)
        for step in pl.range(DSPARK_QUERY_WIDTH):
            pl.system.cacheinvalid()
            pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.MIX)
            pl.system.cacheinvalid()
            # The Cube can compute the next scores while the AIVs publish the preceding distribution.
            if step > 0:
                _probs = _publish_markov_probabilities(
                    weights, row_stats, draft_state, proposal_probs, temperatures, batch, worker, workers, step - 1,
                    probability_rows, publish_to_state,
                )
            for request in pl.range(workers - 1 - worker, batch, workers):
                _confidence = _store_markov_confidence(hidden, embedding, confidence_weight, confidence_state, request, step)
            for first in pl.range(0, padded, 16):
                local_max = pl.tile.full([8, VOCAB_TILE], dtype=pl.FP32, value=-3.4028234663852886e38)
                for panel in pl.range(block, VOCAB // VOCAB_TILE, blocks):
                    col = panel * VOCAB_TILE
                    row = first + lane * 8
                    valid = pl.max(0, pl.min(batch - row, 8))
                    if valid > 0:
                        logit = pl.load(
                            base, [row, step * VOCAB + col], [8, VOCAB_TILE],
                            valid_shape=[valid, VOCAB_TILE], target_memory=pl.Mem.Vec,
                        )
                        product = pl.system.tpop_from_aic(shape=[8, VOCAB_TILE], dtype=pl.FP32, split=1, id=0)
                        valid_product = pl.tile.set_validshape(product, valid, VOCAB_TILE)
                        summed = pl.add(logit, valid_product)
                        local_max = pl.maximum(local_max, pl.tile.set_validshape(summed, 8, VOCAB_TILE))
                        pl.system.tfree_to_aic(product, id=0)
                        scores = pl.store(pl.tile.set_validshape(summed, valid, VOCAB_TILE), [row, col], scores)
                    else:
                        # Empty AIV lanes must still drain their half of the Cube panel.
                        unused = pl.system.tpop_from_aic(shape=[8, VOCAB_TILE], dtype=pl.FP32, split=1, id=0)
                        pl.system.tfree_to_aic(unused, id=0)
                max_tmp = pl.create_tile([8, VOCAB_TILE], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                local_column = pl.tile.row_max(local_max, max_tmp)
                local_row = pl.reshape(local_column, [1, 8])
                partial_maxima = pl.store(local_row, [block, first + lane * 8], partial_maxima)
            pl.system.cacheinvalid()
            pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.AIV)
            pl.system.cacheinvalid()
            for request in pl.range(worker, batch, workers):
                params = request * DECODE_SEQ
                temperature = pl.read(temperatures, [params])
                top_k = pl.read(top_ks, [params])
                top_p = pl.read(top_ps, [params])
                maximum = pl.cast(0.0, pl.FP32)
                if temperature >= SAMPLING_EPS:
                    maximum = pl.cast(-3.4028234663852886e38, pl.FP32)
                    for peer in pl.range(blocks):
                        maximum = pl.max(maximum, pl.read(partial_maxima, [peer, request]))
                    if (top_k > 0 and top_k < VOCAB) or (top_p > 0.0 and top_p < 1.0):
                        _filter_logits(
                            scores, request, filtered, request, weights,
                            maximum, temperature, top_k, top_p, True, False,
                        )
                row_data = pl.full([1, 16], dtype=pl.FP32, value=0.0)
                pl.write(row_data, [0, 0], maximum)
                row_stats[request : request + 1, 0:16] = row_data

            pl.system.cacheinvalid()
            pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.AIV)
            pl.system.cacheinvalid()
            for tile_id in pl.range(worker, batch * chunks, workers):
                request = tile_id // chunks
                chunk = tile_id % chunks
                params = request * DECODE_SEQ
                temperature = pl.read(temperatures, [params])
                if temperature >= SAMPLING_EPS:
                    top_k = pl.read(top_ks, [params])
                    top_p = pl.read(top_ps, [params])
                    start = chunk * PROPOSAL_PANEL_WIDTH
                    if (top_k > 0 and top_k < VOCAB) or (top_p > 0.0 and top_p < 1.0):
                        scaled = pl.load(filtered, [request, start], [1, PROPOSAL_PANEL_WIDTH], target_memory=pl.Mem.Vec)
                    else:
                        maximum = pl.read(row_stats, [request, 0])
                        raw = pl.load(scores, [request, start], [1, PROPOSAL_PANEL_WIDTH], target_memory=pl.Mem.Vec)
                        scaled = pl.div(pl.sub(raw, maximum), temperature)
                    exp_scores = pl.exp(scaled)
                    weights = pl.store(exp_scores, [request, start], weights)
                    grid = pl.reshape(
                        exp_scores, [PROPOSAL_BLOCKS_PER_PANEL * 8, CATEGORICAL_WIDTH_TILE // 8],
                    )
                    mass_tmp = pl.create_tile([PROPOSAL_BLOCKS_PER_PANEL * 8, 128], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                    partial_tile = pl.tile.row_sum(grid, mass_tmp)
                    partial_flat = pl.reshape(partial_tile, [PROPOSAL_BLOCKS_PER_PANEL * 8])
                    mass_tile = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                    with pl.reg_scope():
                        five = pl.reg.active_mask(PROPOSAL_BLOCKS_PER_PANEL, lanes=64)
                        first_lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
                        offsets = pl.reg.muls(first_lane, 8, five)
                        mass = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
                        for mass_lane in pl.hardware_loop(8):
                            indices = offsets
                            addend = pl.reg.gather(partial_flat, indices, five)
                            mass = pl.reg.add(mass, addend, five)
                            offsets = pl.reg.adds(offsets, 1, five)
                        _mass = pl.reg.store(mass_tile, 0, mass, five)
                    line = pl.tile.set_validshape(pl.reshape(mass_tile, [1, 64]), 1, PROPOSAL_MASS_STRIDE)
                    offset = chunk * PROPOSAL_MASS_STRIDE
                    masses = pl.store(line, [request, offset], masses)

            pl.system.cacheinvalid()
            pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.AIV)
            pl.system.cacheinvalid()
            for request in pl.range(workers - 1 - worker, batch, workers):
                if pl.read(temperatures, [request * DECODE_SEQ]) >= SAMPLING_EPS:
                    divisor = _markov_normalizer(weights, request)
                    normalizer_row = pl.full([1, 16], dtype=pl.FP32, value=0.0)
                    pl.write(normalizer_row, [0, 0], divisor)
                    row_stats[request : request + 1, 0:16] = normalizer_row
            for request in pl.range(worker, batch, workers):
                token = _select_markov_proposal_token(
                    scores_grid, masses, weights, temperatures, seeds, first_positions, request, step, DECODE_SEQ,
                )
                pl.write(draft_state, [request, step * DRAFT_STATE_STRIDE], token)
                if step + 1 < DSPARK_QUERY_WIDTH:
                    next_embed = pl.load(markov_w1, [token, 0], [1, MARKOV_RANK], target_memory=pl.Mem.Vec)
                    embedding = pl.store(next_embed, [request, 0], embedding)

        pl.system.cacheinvalid()
        pl.system.fence()
        pl.system.syncall(core_type=pl.KernelType.MIX)
        pl.system.cacheinvalid()
        _probs = _publish_markov_probabilities(
            weights, row_stats, draft_state, proposal_probs, temperatures, batch, worker, workers, DSPARK_QUERY_WIDTH - 1,
            probability_rows, publish_to_state,
        )
        draft_ids, confidences = _publish_markov_outputs(
            draft_state, confidence_state, draft_ids, confidences, batch, worker, workers,
        )


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _markov_proposal_group(
    base: pl.Tensor,
    hidden: pl.Tensor,
    anchor_ids: pl.Tensor,
    markov_w1: pl.Tensor,
    markov_w2: pl.Tensor,
    confidence_weight: pl.Tensor,
    temperatures: pl.Tensor,
    top_ks: pl.Tensor,
    top_ps: pl.Tensor,
    seeds: pl.Tensor,
    first_positions: pl.Tensor,
    scores_grid: pl.Tensor,
    probability_rows: pl.Tensor,
    route: pl.Tensor[[16], pl.INT32],
    proposal_probs: pl.InOut[pl.Tensor],
    embedding: pl.Out[pl.Tensor],
    scores: pl.Out[pl.Tensor],
    filtered: pl.Out[pl.Tensor],
    weights: pl.Out[pl.Tensor],
    row_stats: pl.Out[pl.Tensor],
    partial_maxima: pl.Out[pl.Tensor],
    partials: pl.Out[pl.Tensor],
    masses: pl.Out[pl.Tensor],
    draft_state: pl.Out[pl.Tensor],
    greedy_drafts: pl.Out[pl.Tensor],
    confidence_state: pl.Out[pl.Tensor],
    draft_ids: pl.Out[pl.Tensor],
    confidences: pl.Out[pl.Tensor],
    publish_to_state: pl.constexpr,
):
    _markov_proposal_cube(
        base, hidden, anchor_ids, markov_w1, markov_w2, confidence_weight,
        temperatures, top_ks, top_ps, seeds, first_positions, scores_grid,
        route, proposal_probs,
        embedding, scores, filtered, weights, row_stats, partial_maxima, masses,
        draft_state, confidence_state, draft_ids, confidences,
    )
    _markov_proposal_vector(
        base, hidden, anchor_ids, markov_w1, markov_w2, confidence_weight,
        temperatures, top_ks, top_ps, seeds, first_positions, scores_grid,
        probability_rows, route, proposal_probs,
        embedding, scores, filtered, weights, row_stats, partial_maxima, partials, masses,
        draft_state, greedy_drafts, confidence_state, draft_ids, confidences, publish_to_state,
    )


@pl.jit.inline(auto_scope=False)
def markov_propose(
    base_logits: pl.Tensor,
    head_hidden: pl.Tensor,
    anchor_ids: pl.Tensor,
    markov_w1: pl.Tensor,
    markov_w2: pl.Tensor,
    confidence_weight: pl.Tensor,
    temperatures: pl.Tensor,
    top_ks: pl.Tensor,
    top_ps: pl.Tensor,
    seeds: pl.Tensor,
    first_positions: pl.Tensor,
    draft_ids: pl.Tensor,
    confidences: pl.Tensor,
    proposal_probs: pl.Tensor,
    slot_ids: pl.Tensor,
    generations: pl.Tensor,
    proposal_owner: pl.Tensor,
    submitted_requests: pl.Scalar[pl.INDEX],
    publish_to_state: pl.constexpr,
):
    """Select the sampler from the live requests' proposal temperatures."""
    batch = pl.tensor.dim(anchor_ids, 0)
    anchors = pl.reshape(anchor_ids, [batch])
    ids_out = pl.reshape(draft_ids, [batch, DSPARK_QUERY_WIDTH])
    conf_out = pl.reshape(confidences, [batch, DSPARK_QUERY_WIDTH])
    padded = (batch + 15) // 16 * 16
    hidden = pl.reshape(head_hidden, [batch * DSPARK_QUERY_WIDTH, D])
    base = pl.reshape(base_logits, [batch, DSPARK_QUERY_WIDTH * VOCAB])
    probability_rows = pl.create_tensor([batch], dtype=pl.INT32)
    slots = pl.tensor.dim(proposal_owner, 0)
    flat_owners = pl.reshape(proposal_owner, [1, slots])
    route = pl.create_tensor([16], dtype=pl.INT32)
    clusters = pl.system.available_cluster_count()
    partials = pl.create_tensor([batch, clusters * PARTIAL_STRIDE], dtype=pl.INT32)
    embedding = pl.create_tensor([padded, MARKOV_RANK], dtype=pl.BF16)
    draft_state = pl.create_tensor([batch, DRAFT_STATE_COLUMNS], dtype=pl.INT32)
    greedy_drafts = pl.create_tensor([batch, DRAFT_STATE_COLUMNS], dtype=pl.INT32)
    confidence_state = pl.create_tensor([batch, DRAFT_STATE_COLUMNS], dtype=pl.FP32)
    scores = pl.create_tensor([batch, VOCAB], dtype=pl.FP32)
    scores_grid = pl.reshape(scores, [batch * (VOCAB // ARGMAX_WIDTH_TILE), ARGMAX_WIDTH_TILE])
    filtered = pl.create_tensor([batch, VOCAB], dtype=pl.FP32)
    weights = pl.create_tensor([batch, VOCAB], dtype=pl.FP32)
    partial_maxima = pl.create_tensor([clusters, padded], dtype=pl.FP32)
    row_stats = pl.create_tensor([batch, 16], dtype=pl.FP32)
    masses = pl.create_tensor([batch, VOCAB // PROPOSAL_PANEL_WIDTH * PROPOSAL_MASS_STRIDE], dtype=pl.FP32)
    with pl.graph("dspark_markov_proposal"):
        for _worker in pl.spmd(1, name_hint="markov_sampling_mode"):
            stochastic = pl.cast(0, pl.INT32)
            need_probs = pl.cast(1, pl.INT32)
            owners = pl.tile.full([1, PROPOSAL_OWNER_TILE], pl.INT32, -1)
            if publish_to_state:
                need_probs = pl.cast(0, pl.INT32)
            for request in pl.range(batch):
                output_row = pl.cast(request, pl.INT32)
                if publish_to_state:
                    output_row = pl.cast(-1, pl.INT32)
                if request < submitted_requests:
                    first = request * DECODE_SEQ
                    if pl.read(temperatures, [first]) >= SAMPLING_EPS:
                        stochastic = pl.cast(1, pl.INT32)
                    if publish_to_state:
                        for step in pl.unroll(DSPARK_QUERY_WIDTH):
                            if pl.read(temperatures, [first + step]) >= SAMPLING_EPS:
                                need_probs = pl.cast(1, pl.INT32)
                        slot = pl.read(slot_ids, [request])
                        if slot >= 0 and slot < slots:
                            header = pl.load(proposal_probs, [slot, 0], [1, 16], [1, STATE_META_WIDTH])
                            valid = pl.tile.read(header, [0, STATE_VALID])
                            generation = pl.tile.read(header, [0, STATE_GENERATION])
                            count = pl.tile.read(header, [0, STATE_DRAFT_COUNT])
                            anchor = pl.tile.read(header, [0, STATE_ANCHOR])
                            limit = pl.tile.read(header, [0, STATE_LIMIT])
                            expected = pl.read(generations, [request])
                            owner = pl.tile.read(owners, [0, slot])
                            if valid == 1 and generation == expected and count == 0 and owner < 0:
                                if anchor + DSPARK_QUERY_WIDTH < limit:
                                    output_row = slot
                                    pl.tile.write(owners, [0, slot], pl.cast(request, pl.INT32))
                pl.write(probability_rows, [request], output_row)
            pl.write(route, [0], stochastic)
            pl.write(route, [1], need_probs)
            if publish_to_state:
                pl.store(pl.set_validshape(owners, 1, slots), [0, 0], flat_owners)
        with pl.spmd(clusters, name_hint="markov_propose", sync_start=True):
            _markov_proposal_group(
                base, hidden, anchors, markov_w1, markov_w2, confidence_weight,
                temperatures, top_ks, top_ps, seeds, first_positions, scores_grid,
                probability_rows, route, proposal_probs,
                embedding, scores, filtered, weights, row_stats, partial_maxima, partials, masses,
                draft_state, greedy_drafts, confidence_state, ids_out, conf_out, publish_to_state,
            )
    return draft_ids, confidences, proposal_probs


@pl.jit(auto_scope=False)
def markov_proposal_test(
    base_logits: pl.Tensor[[B_DYN, DSPARK_QUERY_WIDTH, VOCAB], pl.FP32],
    head_hidden: pl.Tensor[[B_DYN, DSPARK_QUERY_WIDTH, D], pl.BF16],
    anchor_ids: pl.Tensor[[B_DYN], pl.INT64],
    markov_w1: pl.Tensor[[VOCAB, MARKOV_RANK], pl.BF16],
    markov_w2: pl.Tensor[[VOCAB, MARKOV_RANK], pl.BF16],
    confidence_weight: pl.Tensor[[1, D + MARKOV_RANK], pl.FP32],
    temperatures: pl.Tensor[[PROPOSAL_PARAMS_DYN], pl.FP32],
    top_ks: pl.Tensor[[PROPOSAL_PARAMS_DYN], pl.INT32],
    top_ps: pl.Tensor[[PROPOSAL_PARAMS_DYN], pl.FP32],
    seeds: pl.Tensor[[PROPOSAL_PARAMS_DYN], pl.INT32],
    first_positions: pl.Tensor[[B_DYN], pl.INT32],
    draft_ids: pl.Out[pl.Tensor[[B_DYN, DSPARK_QUERY_WIDTH], pl.INT32]],
    confidences: pl.Out[pl.Tensor[[B_DYN, DSPARK_QUERY_WIDTH], pl.FP32]],
    proposal_probs: pl.Out[pl.Tensor[[B_DYN, DSPARK_QUERY_WIDTH * VOCAB], pl.FP32]],
):
    anchor_ids.bind_dynamic(0, B_DYN)
    # Dense output uses request rows. The slot operands are unused in this specialization.
    return markov_propose(
        base_logits, head_hidden, anchor_ids,
        markov_w1, markov_w2, confidence_weight,
        temperatures, top_ks, top_ps, seeds, first_positions,
        draft_ids, confidences, proposal_probs,
        first_positions, first_positions, first_positions,
        pl.tensor.dim(anchor_ids, 0), publish_to_state=False,
    )


def build_tensor_specs(batch=2):
    """Build Markov chains, tied biases, and nonzero confidence features."""
    from golden import TensorSpec

    anchors = torch.arange(batch, dtype=torch.int64) * (DSPARK_QUERY_WIDTH + 1)
    base = torch.zeros(batch, DSPARK_QUERY_WIDTH, VOCAB, dtype=torch.float32)
    hidden = torch.zeros(batch, DSPARK_QUERY_WIDTH, D, dtype=torch.bfloat16)
    hidden[..., 0] = 1.0
    hidden[..., 1] = torch.arange(DSPARK_QUERY_WIDTH).to(torch.bfloat16)
    w1 = torch.zeros(VOCAB, MARKOV_RANK, dtype=torch.bfloat16)
    w2 = torch.full_like(w1, -16.0)
    for request in range(batch):
        for step in range(DSPARK_QUERY_WIDTH):
            token = request * (DSPARK_QUERY_WIDTH + 1) + step
            w1[token, token] = 16.0
            w2[0, token] = 16.0
            w2[token + 1, token] = 16.0
            base[request, step, token + 1] = 1.0
    confidence_weight = torch.zeros(1, D + MARKOV_RANK)
    confidence_weight[0, 0] = 0.25
    confidence_weight[0, 1] = 0.125
    confidence_weight[0, D:] = 1.0 / 32
    return [
        TensorSpec("base_logits", list(base.shape), torch.float32, init_value=base),
        TensorSpec("head_hidden", list(hidden.shape), torch.bfloat16, init_value=hidden),
        TensorSpec("anchor_ids", [batch], torch.int64, init_value=anchors),
        TensorSpec("markov_w1", list(w1.shape), torch.bfloat16, init_value=w1),
        TensorSpec("markov_w2", list(w2.shape), torch.bfloat16, init_value=w2),
        TensorSpec("confidence_weight", list(confidence_weight.shape), torch.float32, init_value=confidence_weight),
        TensorSpec("draft_ids", [batch, DSPARK_QUERY_WIDTH], torch.int32),
        TensorSpec("confidences", [batch, DSPARK_QUERY_WIDTH], torch.float32),
    ]


def build_proposal_specs(*, all_greedy=False):
    from golden import TensorSpec

    # Exercise both AIV subblocks and a partial second 16-row group.
    batch = 17
    specs = build_tensor_specs(batch)
    by_name = {spec.name: spec for spec in specs}
    logits = by_name["base_logits"].init_value
    # Exercise both ends of the greedy one-hot store and a first-index tie.
    greedy_tokens = (0, ARGMAX_BLOCK_TILE - 1, ARGMAX_BLOCK_TILE, VOCAB - 1, 1)
    for step in range(DSPARK_QUERY_WIDTH):
        logits[0, step, greedy_tokens[step % len(greedy_tokens)]] = 16.0
    logits[0, -1, ARGMAX_BLOCK_TILE + 1] = 16.0
    logits[1].fill_(-24.0)
    logits[1, :, 5:9] = torch.tensor([0.1, 0.3, 0.2, 0.4])
    # At the FP32 temperature boundary, equal high scores have equal proposal mass.
    logits[2].fill_(-24.0)
    logits[2, :, 9001:9003] = 32.0
    logits[8].fill_(-24.0)
    logits[8, :, [255, 1280, VOCAB - 1]] = torch.tensor([1.0, 0.5, 0.1])
    # The unfiltered row puts mass on both sides of a shard boundary and at
    # the last vocabulary ID. Its large offset requires a stable softmax.
    logits[-1].fill_(900.0)
    boundary_ids = [
        CATEGORICAL_WIDTH_TILE - 1, CATEGORICAL_WIDTH_TILE,
        PROPOSAL_PANEL_WIDTH - 1, PROPOSAL_PANEL_WIDTH, VOCAB - 1,
    ]
    logits[-1, :, boundary_ids] = torch.tensor([999.0, 999.25, 999.5, 999.75, 1000.0])
    by_name["markov_w2"].init_value.div_(128)
    rows = batch * DECODE_SEQ
    temperatures = torch.zeros(batch)
    if not all_greedy:
        temperatures[2] = SAMPLING_EPS
        temperatures[[1, 8, batch - 1]] = torch.tensor([0.7, 0.9, 0.8])
    top_ks = torch.zeros(batch, dtype=torch.int32)
    top_ks[[1, 8]] = torch.tensor([3, 2], dtype=torch.int32)
    top_ps = torch.ones(batch)
    top_ps[1] = 0.45
    positions = torch.arange(51, 51 + batch, dtype=torch.int32)
    positions[1], positions[-1] = 73, 97
    params = [
        TensorSpec("temperatures", [rows], torch.float32, temperatures.repeat_interleave(DECODE_SEQ)),
        TensorSpec("top_ks", [rows], torch.int32, top_ks.repeat_interleave(DECODE_SEQ)),
        TensorSpec("top_ps", [rows], torch.float32, top_ps.repeat_interleave(DECODE_SEQ)),
        TensorSpec("seeds", [rows], torch.int32, 71),
        TensorSpec("first_positions", [batch], torch.int32, positions),
    ]
    return specs[:-2] + params + specs[-2:] + [
        TensorSpec("proposal_probs", [batch, DSPARK_QUERY_WIDTH * VOCAB], torch.float32),
    ]


def golden_proposal_test(tensors):
    markov_w2 = tensors["markov_w2"].float()
    proposal_probs = tensors["proposal_probs"].view(-1, DSPARK_QUERY_WIDTH, VOCAB)
    for request in range(proposal_probs.shape[0]):
        params_row = request * DECODE_SEQ
        temperature = tensors["temperatures"][params_row]
        top_k = int(tensors["top_ks"][params_row])
        top_p = float(tensors["top_ps"][params_row])
        seed = int(tensors["seeds"][params_row])
        first = int(tensors["first_positions"][request])
        previous = int(tensors["anchor_ids"][request])
        for step in range(DSPARK_QUERY_WIDTH):
            embedding = tensors["markov_w1"][previous].float()
            bias = markov_w2 @ embedding
            scores = tensors["base_logits"][request, step] + bias
            if temperature < SAMPLING_EPS:
                previous = int(scores.argmax())
                proposal_probs[request, step].zero_()
                proposal_probs[request, step, previous] = 1.0
            else:
                probs = golden_dspark_probs(scores, temperature, top_k, top_p)
                proposal_probs[request, step] = probs
                previous = golden_categorical(probs, seed, first + step, PROPOSAL_STREAM)
            tensors["draft_ids"][request, step] = previous
            hidden = tensors["head_hidden"][request, step].float()
            features = torch.cat((hidden, embedding))
            score = features @ tensors["confidence_weight"][0]
            tensors["confidences"][request, step] = score.sigmoid()


if __name__ == "__main__":
    import argparse
    from golden import ratio_allclose, run

    parser = argparse.ArgumentParser(description="V4.1 DSpark Markov sampling validation")
    parser.add_argument("--lm-head-tp", type=int, default=LM_HEAD_TP_SIZE, choices=SUPPORTED_LM_HEAD_TP_SIZES)
    parser.add_argument("--dp", type=int, default=DP_SIZE)
    parser.add_argument("--ep", type=int, default=EP_SIZE, choices=SUPPORTED_EP_SIZES)
    parser.add_argument("-p", "--platform", choices=("a5",), default="a5")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--runtime-dir")
    args = parser.parse_args()
    if (args.lm_head_tp, args.dp, args.ep) != (LM_HEAD_TP_SIZE, DP_SIZE, EP_SIZE):
        parser.error("--lm-head-tp/--dp/--ep must match the import-time configuration")
    runtime_dir = args.runtime_dir
    exact = ratio_allclose(rtol=0, atol=0, max_error_ratio=0)
    cases = (False,) if args.compile_only else (False, True)
    for all_greedy in cases:
        print("[MARKOV] all-greedy sampling" if all_greedy else "[MARKOV] mixed sampling", flush=True)
        compare_fn = {"draft_ids": exact}
        if all_greedy:
            compare_fn["proposal_probs"] = exact
        result = run(
            a5_default_runtime="host_build_graph",
            fn=markov_proposal_test,
            specs=build_proposal_specs(all_greedy=all_greedy),
            golden_fn=golden_proposal_test,
            compile_only=args.compile_only,
            runtime_dir=runtime_dir,
            config=dict(backend_type=args.platform, execution_mode=False, device_id=args.device),
            compare_fn=compare_fn,
            rtol=1e-3,
            atol=1e-3,
        )
        if not result.passed:
            raise SystemExit(result.error or 1)
        runtime_dir = str(result.work_dir)
