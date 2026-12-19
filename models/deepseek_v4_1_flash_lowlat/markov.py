# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""V4.1 DSpark autoregressive Markov sampling."""

import pypto.language as pl
import pypto.language.distributed as pld

from .config import (
    DECODE_BATCH,
    DECODE_SEQ,
    DSPARK_MARKOV_RANK,
    DSPARK_QUERY_WIDTH,
    FLASH,
    VOCAB_PER_TP,
)
from .sample import (
    ARGMAX_WIDTH_TILE,
    CATEGORICAL_WIDTH_TILE,
    PROPOSAL_BLOCKS_PER_PANEL,
    PROPOSAL_MASS_STRIDE,
    PROPOSAL_PANEL_WIDTH,
    SAMPLING_EPS,
    _filter_logits,
    sample_markov_proposal_row,
    normalize_markov_row,
)

from .vocab_argmax import NEG_INF_BITS, NO_TOKEN, WINNER_WORDS, exchange_winners_subset, fold_winner_records, merge_winners, vocab_panel_winner

# model config
D = FLASH.hidden_size
VOCAB = FLASH.vocab_size
MARKOV_RANK = DSPARK_MARKOV_RANK

# Shared logit capacity.
LOGIT_ROWS = (DECODE_BATCH * DSPARK_QUERY_WIDTH + 15) // 16 * 16

# tiling
VOCAB_TILE = 256
MARKOV_SLOT_BYTES = 8 * VOCAB_TILE * 4
MARKOV_RING_BYTES = 4 * MARKOV_SLOT_BYTES
# Align the draft base with the original global Cube panels, including both edges of a TP shard.
MARKOV_SHARD_PAD = (VOCAB_PER_TP + 2 * VOCAB_TILE - 2) // VOCAB_TILE * VOCAB_TILE
MARKOV_HALF_TILE = VOCAB_TILE // 2
MARKOV_EMBED_ROWS = pl.dynamic("MARKOV_EMBED_ROWS")

if (D, MARKOV_RANK) != (5120, 256) or DSPARK_QUERY_WIDTH not in (5, 7):
    raise ValueError("Markov recurrence requires hidden_size=5120, rank=256, and five or seven steps")
if VOCAB % PROPOSAL_PANEL_WIDTH:
    raise ValueError("Markov probability panels must cover the vocabulary exactly")
if VOCAB % VOCAB_TILE != 0:
    raise ValueError("Markov recurrence requires complete 256-column vocabulary panels")
@pl.jit.inline(auto_scope=False)
def _store_markov_confidence(
    hidden: pl.Tensor,
    embed: pl.Tensor[[MARKOV_EMBED_ROWS, MARKOV_RANK], pl.BF16],
    confidence_weight: pl.Tensor,
    confidence_state: pl.Out[pl.Tensor],
    row: pl.Scalar[pl.INDEX],
    step: pl.Scalar[pl.INDEX],
    embedding_row: pl.Scalar[pl.INDEX],
):
    hidden_vec_tile = pl.load(hidden, [row * DSPARK_QUERY_WIDTH + step, 0], [1, D], target_memory=pl.Mem.Vec)
    hidden_vec = pl.reshape(hidden_vec_tile, [D])
    embedding_vec_tile = pl.load(embed, [embedding_row, 0], [1, 256], target_memory=pl.Mem.Vec)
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


@pl.jit.inline(auto_scope=False)
def _markov_product(
    left: pl.Tile[[16, MARKOV_RANK], pl.BF16, pl.Mem.Mat], w2: pl.Tensor, col: pl.Scalar[pl.INDEX],
):
    right = pl.load(w2, [col, 0], [VOCAB_TILE, MARKOV_RANK], target_memory=pl.Mem.Mat,
                    cache=pl.CachePolicy.NOT_ALLOC_KEEP)
    return pl.matmul(left, pl.tile.transpose_view(right), out_dtype=pl.FP32)


@pl.jit.incore(level=pl.Level.AIC)
def _markov_score_cube(
    base: pl.Tensor,
    embedding: pl.Tensor,
    w2: pl.Tensor,
    scores: pl.Out[pl.Tensor],
    step: pl.Scalar[pl.INDEX],
):
    pl.func_attr({"split_aiv": True})
    peer = pl.system.import_peer_buffer(name="markov_score_bias", peer_func="_markov_score_vector")
    pl.system.aic_initialize_pipe(peer, dir_mask=1, slot_size=MARKOV_SLOT_BYTES, slot_num=4, id=0)
    block = pl.tile.get_block_idx()
    blocks = pl.tile.get_block_num()
    padded = pl.tensor.dim(embedding, 0)
    panels = (VOCAB // VOCAB_TILE - block + blocks - 1) // blocks
    # Hold the embedding in L1 while this worker streams its vocabulary panels.
    for row in pl.range(0, padded, 16):
        left = pl.load(embedding, [row, 0], [16, MARKOV_RANK], target_memory=pl.Mem.Mat)
        for index in pl.pipeline(0, panels, 1, stage=2):
            panel = block + index * blocks
            col = panel * VOCAB_TILE
            product = _markov_product(left, w2, col)
            pl.system.tpush_to_aiv(product, split=1, id=0)
    return scores


@pl.jit.incore(level=pl.Level.AIV)
def _markov_score_vector(
    base: pl.Tensor,
    embedding: pl.Tensor,
    w2: pl.Tensor,
    scores: pl.Out[pl.Tensor],
    step: pl.Scalar[pl.INDEX],
):
    pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
    ring = pl.system.reserve_buffer(name="markov_score_bias", size=MARKOV_RING_BYTES)
    pl.system.aiv_initialize_pipe(ring, dir_mask=1, slot_size=MARKOV_SLOT_BYTES, slot_num=4, id=0)
    block = pl.tile.get_block_idx()
    blocks = pl.tile.get_block_num()
    lane = pl.tile.get_subblock_idx()
    padded = pl.tensor.dim(embedding, 0)
    batch = pl.tensor.dim(scores, 0)
    # Drain panels in the same row-major order as the Cube producer.
    for first in pl.range(0, padded, 16):
        row = first + lane * 8
        valid = pl.max(0, pl.min(batch - row, 8))
        for panel in pl.range(block, VOCAB // VOCAB_TILE, blocks):
            col = panel * VOCAB_TILE
            if valid > 0:
                logit = pl.load(
                    base, [row, step * VOCAB + col], [8, VOCAB_TILE],
                    valid_shape=[valid, VOCAB_TILE], target_memory=pl.Mem.Vec,
                )
                product = pl.system.tpop_from_aic(shape=[8, VOCAB_TILE], dtype=pl.FP32, split=1, id=0)
                valid_product = pl.tile.set_validshape(product, valid, VOCAB_TILE)
                summed = pl.add(logit, valid_product)
                pl.system.tfree_to_aic(product, id=0)
                scores = pl.store(pl.tile.set_validshape(summed, valid, VOCAB_TILE), [row, col], scores)
            else:
                # Empty AIV lanes must still drain their half of the Cube panel.
                unused = pl.system.tpop_from_aic(shape=[8, VOCAB_TILE], dtype=pl.FP32, split=1, id=0)
                pl.system.tfree_to_aic(unused, id=0)
    return scores


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _markov_scores(
    base: pl.Tensor,
    embedding: pl.Tensor,
    w2: pl.Tensor,
    scores: pl.Out[pl.Tensor],
    step: pl.Scalar[pl.INDEX],
):
    scores = _markov_score_cube(base, embedding, w2, scores, step)
    scores = _markov_score_vector(base, embedding, w2, scores, step)
    return scores


@pl.jit.incore(level=pl.Level.AIC)
def _markov_winner_cube(
    base: pl.Tensor, embedding: pl.Tensor, w2: pl.Tensor, winners: pl.Out[pl.Tensor],
    step: pl.Scalar[pl.INDEX], first: pl.Scalar[pl.INT32], panels: pl.Scalar[pl.INDEX],
):
    pl.func_attr({"split_aiv": True})
    peer = pl.system.import_peer_buffer(name="markov_winner", peer_func="_markov_winner_vector")
    pl.system.aic_initialize_pipe(peer, dir_mask=1, slot_size=MARKOV_SLOT_BYTES, slot_num=4, id=0)
    block = pl.tile.get_block_idx()
    blocks = pl.tile.get_block_num()
    panel_start = first // VOCAB_TILE * VOCAB_TILE
    count = (panels - block + blocks - 1) // blocks
    left = pl.load(embedding, [0, 0], [16, MARKOV_RANK], target_memory=pl.Mem.Mat)
    for index in pl.pipeline(0, count, 1, stage=2):
        panel = block + index * blocks
        product = _markov_product(left, w2, panel_start + panel * VOCAB_TILE)
        pl.system.tpush_to_aiv(product, split=2, id=0)
    return winners


@pl.jit.incore(level=pl.Level.AIV)
def _markov_winner_vector(
    base: pl.Tensor, embedding: pl.Tensor, w2: pl.Tensor, winners: pl.Out[pl.Tensor],
    step: pl.Scalar[pl.INDEX], first: pl.Scalar[pl.INT32], panels: pl.Scalar[pl.INDEX],
):
    pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
    ring = pl.system.reserve_buffer(name="markov_winner", size=MARKOV_RING_BYTES)
    pl.system.aiv_initialize_pipe(ring, dir_mask=1, slot_size=MARKOV_SLOT_BYTES, slot_num=4, id=0)
    block = pl.tile.get_block_idx()
    blocks = pl.tile.get_block_num()
    lane = pl.tile.get_subblock_idx()
    panel_start = first // VOCAB_TILE * VOCAB_TILE
    best = pl.tile.full([1, WINNER_WORDS], dtype=pl.INT32, value=0)
    pl.write(best, [0, 0], pl.cast(NEG_INF_BITS, pl.INT32))
    pl.write(best, [0, 1], pl.cast(NO_TOKEN, pl.INT32))
    for panel in pl.range(block, panels, blocks):
        col = panel * VOCAB_TILE + lane * MARKOV_HALF_TILE
        bf16 = pl.load(base, [step, col], [1, MARKOV_HALF_TILE], target_memory=pl.Mem.Vec)
        logit = pl.cast(bf16, pl.FP32)
        product = pl.system.tpop_from_aic(shape=[16, MARKOV_HALF_TILE], dtype=pl.FP32, split=2, id=0)
        bias = pl.tile.slice(product, [1, MARKOV_HALF_TILE], [0, 0])
        score = pl.add(logit, bias)
        pl.system.tfree_to_aic(product, id=0)
        candidate = vocab_panel_winner(score, MARKOV_HALF_TILE, panel_start + col, first, first + VOCAB_PER_TP)
        best = merge_winners(best, candidate)
    pl.store(best, [block * 2 + lane, 0], winners)
    return winners


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _markov_winner_panels(
    base: pl.Tensor, embedding: pl.Tensor, w2: pl.Tensor, winners: pl.Out[pl.Tensor],
    step: pl.Scalar[pl.INDEX], first: pl.Scalar[pl.INT32], panels: pl.Scalar[pl.INDEX],
):
    winners = _markov_winner_cube(base, embedding, w2, winners, step, first, panels)
    return _markov_winner_vector(base, embedding, w2, winners, step, first, panels)


@pl.jit.inline(auto_scope=False)
def markov_propose_greedy(
    base: pl.Tensor, head_hidden: pl.Tensor, anchor_ids: pl.Tensor,
    markov_w1: pl.Tensor, markov_w2: pl.Tensor, confidence_weight: pl.Tensor,
    draft_ids: pl.Tensor, confidences: pl.Tensor, window: pld.DistributedTensor,
    signal: pld.DistributedTensor, history: pl.Tensor, rank: pl.Scalar[pl.INT32], ranks: pl.constexpr,
):
    """Stream rank-local scores and use each joined winner as the next predecessor."""
    hidden = pl.reshape(head_hidden, [DSPARK_QUERY_WIDTH, D])
    confidence_state = pl.create_tensor([1, DSPARK_QUERY_WIDTH * 16], dtype=pl.FP32)
    first = rank * VOCAB_PER_TP
    panels = (first % VOCAB_TILE + VOCAB_PER_TP + VOCAB_TILE - 1) // VOCAB_TILE
    clusters = pl.min(32, pl.system.available_cluster_count())

    for step in pl.unroll(DSPARK_QUERY_WIDTH):
        embedding = pl.create_tensor([16, MARKOV_RANK], dtype=pl.BF16)
        for row in pl.spmd(pl.min(16, pl.system.available_aiv_count()), name_hint="markov_greedy_embedding"):
            if row == 0:
                if step == 0:
                    previous = pl.read(anchor_ids, [0])
                else:
                    previous = pl.cast(pl.read(history, [step - 1, 1]), pl.INT64)
                value = pl.load(markov_w1, [previous, 0], [1, MARKOV_RANK])
                pl.store(value, [0, 0], embedding)
            else:
                zero = pl.tile.full([1, MARKOV_RANK], dtype=pl.BF16, value=0.0)
                pl.store(zero, [row, 0], embedding)

        partials = pl.create_tensor([2 * clusters, WINNER_WORDS], dtype=pl.INT32)
        with pl.spmd(clusters, name_hint="markov_greedy_scores", sync_start=True):
            partials = _markov_winner_panels(base, embedding, markov_w2, partials, pl.cast(step, pl.INDEX), first, panels)
        local = pl.create_tensor([1, WINNER_WORDS], dtype=pl.INT32)
        for _worker in pl.spmd(1, name_hint="markov_rank_argmax"):
            records = pl.load(partials, [0, 0], [64, WINNER_WORDS], valid_shape=[clusters * 2, WINNER_WORDS])
            best = fold_winner_records(pl.set_validshape(records, 64, WINNER_WORDS), 64, clusters * 2)
            pl.store(best, [0, 0], local)

        # Confidence depends on the predecessor embedding and can run during the winner join.
        for _worker in pl.spmd(1, name_hint="markov_greedy_confidence"):
            _conf = _store_markov_confidence(hidden, embedding, confidence_weight, confidence_state, 0, step, 0)
        exchange_winners_subset(local, window, signal, rank, step, 1, history[step : step + 1, :], ranks)

    for _worker in pl.spmd(1, name_hint="markov_greedy_publish"):
        for step in pl.range(DSPARK_QUERY_WIDTH):
            pl.write(draft_ids, [0, step], pl.read(history, [step, 1]))
            pl.write(confidences, [0, step], pl.read(confidence_state, [0, step * 16]))
    return draft_ids, confidences, history


@pl.jit.incore(level=pl.Level.AIC)
def _markov_resident_cube(
    base: pl.Tensor, hidden: pl.Tensor, anchor: pl.Tensor,
    w1: pl.Tensor, w2: pl.Tensor, confidence_weight: pl.Tensor,
    window: pld.DistributedTensor, signal: pld.DistributedTensor,
    embedding: pl.InOut[pl.Tensor], partials: pl.InOut[pl.Tensor],
    history: pl.Out[pl.Tensor], confidence: pl.Out[pl.Tensor],
    rank: pl.Scalar[pl.INT32], ranks: pl.constexpr, retain: pl.constexpr,
):
    pl.func_attr({"split_aiv": True})
    peer = pl.system.import_peer_buffer(name="markov_resident", peer_func="_markov_resident_vector")
    pl.system.aic_initialize_pipe(peer, dir_mask=1, slot_size=MARKOV_SLOT_BYTES, slot_num=4, id=0)
    block = pl.tile.get_block_idx()
    first = rank * VOCAB_PER_TP
    first_col = (first // VOCAB_TILE + block) * VOCAB_TILE
    second_col = first_col + 32 * VOCAB_TILE
    if retain:
        first_panel = pl.load(w2, [first_col, 0], [VOCAB_TILE, MARKOV_RANK], target_memory=pl.Mem.Mat,
                              cache=pl.CachePolicy.NOT_ALLOC_KEEP)
        second_panel = pl.load(w2, [second_col, 0], [VOCAB_TILE, MARKOV_RANK], target_memory=pl.Mem.Mat,
                               cache=pl.CachePolicy.NOT_ALLOC_KEEP)
    pl.system.syncall(core_type=pl.KernelType.MIX)
    for step in pl.range(DSPARK_QUERY_WIDTH):
        left = pl.load(embedding, [step * 16, 0], [16, MARKOV_RANK], target_memory=pl.Mem.Mat)
        if retain:
            first_product = pl.matmul(left, pl.tile.transpose_view(first_panel), out_dtype=pl.FP32)
        else:
            first_product = _markov_product(left, w2, first_col)
        pl.system.tpush_to_aiv(first_product, split=2, id=0)
        if retain:
            second_product = pl.matmul(left, pl.tile.transpose_view(second_panel), out_dtype=pl.FP32)
        else:
            second_product = _markov_product(left, w2, second_col)
        pl.system.tpush_to_aiv(second_product, split=2, id=0)
        pl.system.syncall(core_type=pl.KernelType.MIX)
    return embedding, partials, history, confidence


@pl.jit.inline(auto_scope=False)
def _markov_resident_panel(base: pl.Tensor, step: pl.Scalar[pl.INDEX], col: pl.Scalar[pl.INDEX],
                           panel_start: pl.Scalar[pl.INT32], first: pl.Scalar[pl.INT32]):
    bf16 = pl.load(base, [step, col], [1, MARKOV_HALF_TILE], target_memory=pl.Mem.Vec)
    product = pl.system.tpop_from_aic(shape=[16, MARKOV_HALF_TILE], dtype=pl.FP32, split=2, id=0)
    score = pl.add(pl.cast(bf16, pl.FP32), pl.tile.slice(product, [1, MARKOV_HALF_TILE], [0, 0]))
    pl.system.tfree_to_aic(product, id=0)
    return vocab_panel_winner(score, MARKOV_HALF_TILE, panel_start + col, first, first + VOCAB_PER_TP)


@pl.jit.incore(level=pl.Level.AIV)
def _markov_resident_vector(
    base: pl.Tensor, hidden: pl.Tensor, anchor: pl.Tensor,
    w1: pl.Tensor, w2: pl.Tensor, confidence_weight: pl.Tensor,
    window: pld.DistributedTensor, signal: pld.DistributedTensor,
    embedding: pl.InOut[pl.Tensor], partials: pl.InOut[pl.Tensor],
    history: pl.Out[pl.Tensor], confidence: pl.Out[pl.Tensor],
    rank: pl.Scalar[pl.INT32], ranks: pl.constexpr, retain: pl.constexpr,
):
    pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
    ring = pl.system.reserve_buffer(name="markov_resident", size=MARKOV_RING_BYTES)
    pl.system.aiv_initialize_pipe(ring, dir_mask=1, slot_size=MARKOV_SLOT_BYTES, slot_num=4, id=0)
    block = pl.tile.get_block_idx()
    lane = pl.tile.get_subblock_idx()
    first = rank * VOCAB_PER_TP
    panel_start = first // VOCAB_TILE * VOCAB_TILE
    col = block * VOCAB_TILE + lane * MARKOV_HALF_TILE
    if lane == 1 and block == 0:
        previous = pl.read(anchor, [0])
        first_embed = pl.load(w1, [previous, 0], [1, MARKOV_RANK], target_memory=pl.Mem.Vec)
        embedding = pl.store(first_embed, [0, 0], embedding)
    if lane == 0 and block > 0 and block < 16:
        zero = pl.tile.full([1, MARKOV_RANK], dtype=pl.BF16, value=0.0)
        for step in pl.range(DSPARK_QUERY_WIDTH):
            embedding = pl.store(zero, [step * 16 + block, 0], embedding)
    pl.system.syncall(core_type=pl.KernelType.MIX)
    for step in pl.range(DSPARK_QUERY_WIDTH):
        first_best = _markov_resident_panel(base, step, col, panel_start, first)
        second_best = _markov_resident_panel(base, step, col + 32 * VOCAB_TILE, panel_start, first)
        partials = pl.store(merge_winners(first_best, second_best), [block * 2 + lane, 0], partials)
        pl.system.syncall(core_type=pl.KernelType.AIV)
        if lane == 0 and block < ranks and block != rank:
            outgoing = pl.load(partials, [0, 0], [64, WINNER_WORDS], target_memory=pl.Mem.Vec)
            local_best = fold_winner_records(outgoing, 64, 64)
            source = step * ranks + rank
            outgoing_row = 64 + block
            partials = pl.store(local_best, [outgoing_row, 0], partials)
            pl.system.barrier(pipe=pl.PipeType.ALL)
            pld.tensor.put(
                dst=window, peer=block, src=partials,
                dst_offsets=[source, 0], src_offsets=[outgoing_row, 0],
                shape=[1, WINNER_WORDS], chunk_rows=1, chunk_cols=WINNER_WORDS,
            )
            pld.system.notify(target=signal, peer=block, offsets=[source, 0], value=1, op=pld.NotifyOp.AtomicAdd)
        if lane == 1 and block == 0:
            local_records = pl.load(partials, [0, 0], [64, WINNER_WORDS], target_memory=pl.Mem.Vec)
            best = fold_winner_records(local_records, 64, 64)
            best_score_view = pl.tile.reinterpret_view(best, pl.FP32)
            best_score = pl.read(best_score_view, [0, 0])
            token = pl.read(best, [0, 1])
            for peer in pl.range(ranks):
                if peer != rank:
                    source = step * ranks + peer
                    pld.system.wait(signal=signal, offsets=[source, 0], expected=1, cmp=pld.WaitCmp.Ge)
                    candidate = pl.load(window, [source, 0], [1, WINNER_WORDS], target_memory=pl.Mem.Vec)
                    remote_score = pl.read(pl.tile.reinterpret_view(candidate, pl.FP32), [0, 0])
                    remote_token = pl.read(candidate, [0, 1])
                    if remote_score > best_score or (remote_score == best_score and remote_token < token):
                        best_score = remote_score
                        token = remote_token
            if token == NO_TOKEN:
                token = pl.cast(0, pl.INT32)
            pl.write(best_score_view, [0, 0], best_score)
            pl.write(best, [0, 1], token)
            history = pl.store(best, [step, 0], history)
            if step + 1 < DSPARK_QUERY_WIDTH:
                next_embed = pl.load(w1, [token, 0], [1, MARKOV_RANK], target_memory=pl.Mem.Vec)
                embedding = pl.store(next_embed, [(step + 1) * 16, 0], embedding)
        if lane == 1 and block == 1:
            confidence = _store_markov_confidence(hidden, embedding, confidence_weight, confidence, 0, step, step * 16)
        pl.system.syncall(core_type=pl.KernelType.MIX)
    return embedding, partials, history, confidence


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _markov_resident_group(
    base: pl.Tensor, hidden: pl.Tensor, anchor: pl.Tensor,
    w1: pl.Tensor, w2: pl.Tensor, confidence_weight: pl.Tensor,
    window: pld.DistributedTensor, signal: pld.DistributedTensor,
    embedding: pl.InOut[pl.Tensor], partials: pl.InOut[pl.Tensor],
    history: pl.Out[pl.Tensor], confidence: pl.Out[pl.Tensor],
    rank: pl.Scalar[pl.INT32], ranks: pl.constexpr, retain: pl.constexpr,
):
    embedding, partials, history, confidence = _markov_resident_cube(
        base, hidden, anchor, w1, w2, confidence_weight, window, signal,
        embedding, partials, history, confidence, rank, ranks, retain,
    )
    embedding, partials, history, confidence = _markov_resident_vector(
        base, hidden, anchor, w1, w2, confidence_weight, window, signal,
        embedding, partials, history, confidence, rank, ranks, retain,
    )
    return embedding, partials, history, confidence


@pl.jit.inline(auto_scope=False)
def markov_propose_resident(
    base: pl.Tensor, head_hidden: pl.Tensor, anchor: pl.Tensor,
    w1: pl.Tensor, w2: pl.Tensor, confidence_weight: pl.Tensor,
    draft_ids: pl.Tensor, confidences: pl.Tensor, window: pld.DistributedTensor,
    signal: pld.DistributedTensor, history: pl.Tensor, rank: pl.Scalar[pl.INT32],
    ranks: pl.constexpr, retain: pl.constexpr,
):
    """Keep the two aligned TP8 weight panels resident through five greedy steps."""
    hidden = pl.reshape(head_hidden, [DSPARK_QUERY_WIDTH, D])
    embedding = pl.create_tensor([DSPARK_QUERY_WIDTH * 16, MARKOV_RANK], dtype=pl.BF16)
    # The outgoing rows are private to their publishers and follow the local reductions.
    partials = pl.create_tensor([64 + ranks, WINNER_WORDS], dtype=pl.INT32)
    confidence_state = pl.create_tensor([1, DSPARK_QUERY_WIDTH * 16], dtype=pl.FP32)
    with pl.spmd(pl.system.available_cluster_count(), name_hint="markov_resident", sync_start=True):
        embedding, partials, history, confidence_state = _markov_resident_group(
            base, hidden, anchor, w1, w2, confidence_weight, window, signal,
            embedding, partials, history, confidence_state, rank, ranks, retain,
        )
    for _worker in pl.spmd(1, name_hint="markov_greedy_publish"):
        for step in pl.range(DSPARK_QUERY_WIDTH):
            pl.write(draft_ids, [0, step], pl.read(history, [step, 1]))
            pl.write(confidences, [0, step], pl.read(confidence_state, [0, step * 16]))
    return draft_ids, confidences, history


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
):
    """Sample each Markov step from its filtered vocabulary distribution."""
    batch = pl.tensor.dim(anchor_ids, 0)
    padded = (batch + 15) // 16 * 16
    hidden = pl.reshape(head_hidden, [batch * DSPARK_QUERY_WIDTH, D])
    base = pl.reshape(base_logits, [batch, DSPARK_QUERY_WIDTH * VOCAB])
    aiv_count = pl.system.available_aiv_count()
    embedding_workers = pl.min(padded, aiv_count)
    request_workers = pl.min(batch, aiv_count)
    weights = pl.create_tensor([batch * DSPARK_QUERY_WIDTH, VOCAB], dtype=pl.FP32)
    previous_selected = pl.create_tensor([batch, 8], dtype=pl.INT32)
    for step in pl.unroll(DSPARK_QUERY_WIDTH):
        embedding = pl.create_tensor([padded, MARKOV_RANK], dtype=pl.BF16)
        for worker in pl.spmd(embedding_workers, name_hint="markov_proposal_embedding"):
            for request in pl.range(worker, padded, embedding_workers):
                previous = pl.cast(0, pl.INT64)
                if request < batch:
                    if step == 0:
                        previous = pl.read(anchor_ids, [request])
                    else:
                        previous = pl.cast(pl.read(previous_selected, [request, 0]), pl.INT64)
                embedding[request : request + 1, :] = markov_w1[previous : previous + 1, :]

        scores_out = pl.create_tensor([batch, VOCAB], dtype=pl.FP32)
        with pl.spmd(pl.system.available_cluster_count(), name_hint="markov_proposal_scores", sync_start=True):
            scores = _markov_scores(base, embedding, markov_w2, scores_out, pl.cast(step, pl.INDEX))
        filtered = pl.create_tensor([batch, VOCAB], dtype=pl.FP32)
        scratch = pl.create_tensor([batch, VOCAB], dtype=pl.FP32)
        row_stats = pl.create_tensor([batch, 8], dtype=pl.FP32)
        local_max = pl.create_tensor([batch * 24, 8], dtype=pl.FP32)
        # Pad the 20 panels to 24 by repeating the first four maxima.
        max_workers = pl.min(24, aiv_count)
        for block in pl.spmd(max_workers, name_hint="markov_panel_max"):
            for worker in pl.range(block, 24, max_workers):
                for r in pl.range(batch):
                    start = (worker % 20) * (VOCAB // 20)
                    values = scores[r : r + 1, start : start + VOCAB // 20]
                    panel_max = pl.row_max(pl.reshape(values, [8, VOCAB // 160]))
                    first = r * 24 + worker
                    local_max[first : first + 1, :] = pl.reshape(panel_max, [1, 8])
        for worker in pl.spmd(request_workers, name_hint="markov_proposal_prepare"):
            for request in pl.range(worker, batch, request_workers):
                params = request * DECODE_SEQ
                temperature = pl.read(temperatures, [params])
                top_k = pl.read(top_ks, [params])
                top_p = pl.read(top_ps, [params])
                maximum = pl.cast(0.0, pl.FP32)
                if temperature >= SAMPLING_EPS:
                    block_max = local_max[request * 24 : request * 24 + 24, :]
                    reduced = pl.row_max(pl.reshape(block_max, [8, 24]))
                    maximum = pl.read(reduced, [0, 0])
                    for lane in pl.unroll(1, 8):
                        maximum = pl.max(maximum, pl.read(reduced, [lane, 0]))
                    if (top_k > 0 and top_k < VOCAB) or (top_p > 0.0 and top_p < 1.0):
                        _filter_logits(
                            scores, request, filtered, request, scratch,
                            maximum, temperature, top_k, top_p, True, False,
                        )
                row_data = pl.full([1, 8], dtype=pl.FP32, value=0.0)
                pl.write(row_data, [0, 0], maximum)
                row_stats[request : request + 1, :] = row_data

        # Distribute independent vocabulary panels across AIVs, including when the batch mixes policies.
        chunks = VOCAB // PROPOSAL_PANEL_WIDTH
        masses = pl.create_tensor([batch, chunks * PROPOSAL_MASS_STRIDE], dtype=pl.FP32)
        mass_workers = pl.min(batch * chunks, aiv_count)
        for worker in pl.spmd(mass_workers, name_hint="markov_proposal_sharded_masses"):
            for tile_id in pl.range(worker, batch * chunks, mass_workers):
                request = tile_id // chunks
                chunk = tile_id % chunks
                params = request * DECODE_SEQ
                temperature = pl.read(temperatures, [params])
                if temperature >= SAMPLING_EPS:
                    top_k = pl.read(top_ks, [params])
                    top_p = pl.read(top_ps, [params])
                    start = chunk * PROPOSAL_PANEL_WIDTH
                    if (top_k > 0 and top_k < VOCAB) or (top_p > 0.0 and top_p < 1.0):
                        scaled = filtered[request : request + 1, start : start + PROPOSAL_PANEL_WIDTH]
                    else:
                        maximum = pl.read(row_stats, [request, 0])
                        raw = scores[request : request + 1, start : start + PROPOSAL_PANEL_WIDTH]
                        scaled = pl.div(pl.sub(raw, maximum), temperature)
                    exp_scores = pl.exp(scaled)
                    weights[step * batch + request : step * batch + request + 1, start : start + PROPOSAL_PANEL_WIDTH] = exp_scores
                    grid = pl.reshape(
                        exp_scores, [PROPOSAL_BLOCKS_PER_PANEL * 8, CATEGORICAL_WIDTH_TILE // 8],
                    )
                    partial = pl.row_sum(grid)
                    line = pl.full([1, PROPOSAL_MASS_STRIDE], dtype=pl.FP32, value=0.0)
                    for block in pl.range(PROPOSAL_BLOCKS_PER_PANEL):
                        mass = pl.cast(0.0, pl.FP32)
                        for lane in pl.range(8):
                            mass = mass + pl.read(partial, [block * 8 + lane, 0])
                        pl.write(line, [0, block], mass)
                    offset = chunk * PROPOSAL_MASS_STRIDE
                    masses[request : request + 1, offset : offset + PROPOSAL_MASS_STRIDE] = line

        scores_grid = pl.reshape(scores, [batch * (VOCAB // ARGMAX_WIDTH_TILE), ARGMAX_WIDTH_TILE])
        selected = pl.create_tensor([batch, 8], dtype=pl.INT32)
        confidence_state = pl.create_tensor([batch, DSPARK_QUERY_WIDTH * 16], dtype=pl.FP32)
        for worker in pl.spmd(request_workers, name_hint="markov_proposal_sample"):
            for request in pl.range(worker, batch, request_workers):
                token = sample_markov_proposal_row(
                    scores_grid, masses, weights, temperatures,
                    seeds, first_positions, request, step, DECODE_SEQ,
                )
                sampled = pl.full([1, 8], dtype=pl.INT32, value=0)
                pl.write(sampled, [0, 0], token)
                selected[request : request + 1, :] = sampled

        # Only the sampled token is needed by the next embedding. Run the two
        # independent reductions alongside it, retaining FP32 accumulation order.
        for worker in pl.spmd(request_workers, name_hint="markov_proposal_confidence"):
            for request in pl.range(worker, batch, request_workers):
                _confidence = _store_markov_confidence(
                    hidden, embedding, confidence_weight, confidence_state, request, step, request,
                )

        for _worker in pl.spmd(1, name_hint="markov_proposal_publish"):
            for request in pl.range(batch):
                pl.write(draft_ids, [request, step], pl.read(selected, [request, 0]))
                pl.write(confidences, [request, step], pl.read(confidence_state, [request, step * 16]))
        previous_selected = selected

    # Only selected IDs enter the recurrence. Normalize independent rows together.
    norm_workers = pl.min(batch * DSPARK_QUERY_WIDTH, aiv_count)
    for worker in pl.spmd(norm_workers, name_hint="markov_normalize_all"):
        for index in pl.range(worker, batch * DSPARK_QUERY_WIDTH, norm_workers):
            request = index % batch
            position = index // batch
            normalize_markov_row(weights, proposal_probs, temperatures, draft_ids, request, position, DECODE_SEQ)
    return draft_ids, confidences, proposal_probs
