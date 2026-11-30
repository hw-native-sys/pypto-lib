# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Vocabulary-sharded scorer for the native five-step Markov chain.

The base-logit producer can retain its existing participants. This scorer takes
that producer's local vocabulary slice and publishes one score/token pair per
rank and step. The device pipeline must fund the new windows and epochs before
using it.
"""

import pypto.language as pl
import pypto.language.distributed as pld

from .entry import CONFIDENCE_PAD, D, DSPARK_MARKOV_RANK, GREEDY_ARGMAX_ROWS, HIDDEN_TILE, MARKOV_M_TILE, NEG_INF
from .persistent import BLOCKS, CHUNKS_PER_SHARD, PAIR_WORDS as PAIR_ROW, STEPS

RANKS = 8
VOCAB_CHUNK = 256
SHARD_ROWS = CHUNKS_PER_SHARD * VOCAB_CHUNK


@pl.jit.inline
def score_shard_chunks(
    embedding: pl.Tensor[[1, DSPARK_MARKOV_RANK], pl.BF16],
    base_logits: pl.Tensor[[STEPS, SHARD_ROWS], pl.FP32],
    w2: pl.Tensor[[SHARD_ROWS, DSPARK_MARKOV_RANK], pl.BF16],
    winners: pl.Tensor[[CHUNKS_PER_SHARD, PAIR_ROW], pl.FP32],
    active_chunks: pl.Scalar[pl.INT32],
    vocab_start: pl.Scalar[pl.INT32],
    step: pl.Scalar[pl.INT32],
    base_ready: pl.Scalar[pl.TASK_ID],
    fixed_native_scratch: pl.constexpr,
):
    """Replace a full vocabulary scan with 63 or 64 exact chunk maxima."""
    workers = pl.const(BLOCKS, pl.INDEX)
    if not fixed_native_scratch:
        workers = pl.min(workers, pl.cast(pl.system.available_cluster_count(), pl.INDEX))
    with pl.spmd(
        workers, name_hint="markov_shard_bias_argmax", allow_early_resolve=True, deps=[base_ready],
        optimizations=[pl.cross_core_slot(slot_num=2)],
    ) as scored:
        pl.set_cache_policy(w2, pl.CachePolicy.BYPASS)
        part = pl.tile.get_block_idx()
        embed = pl.slice(embedding, [MARKOV_M_TILE, DSPARK_MARKOV_RANK], [0, 0],
                         valid_shape=[1, DSPARK_MARKOV_RANK])
        stride = pl.cast(pl.tile.get_block_num(), pl.INDEX)
        for chunk in pl.range(part, active_chunks, stride):
            start = chunk * VOCAB_CHUNK
            weight = pl.slice(w2, [VOCAB_CHUNK, DSPARK_MARKOV_RANK], [start, 0])
            bias = pl.matmul(embed, weight, b_trans=True, out_dtype=pl.FP32)
            for lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                bias_tile = pl.aiv_shard(bias)
                if lane == 0:
                    bias_row = pl.slice(bias_tile, [1, VOCAB_CHUNK], [0, 0], valid_shape=[1, VOCAB_CHUNK])
                    base_row = pl.slice(base_logits, [1, VOCAB_CHUNK], [step, start])
                    values = pl.full([GREEDY_ARGMAX_ROWS, VOCAB_CHUNK], dtype=pl.FP32, value=NEG_INF)
                    values[0:1, :] = pl.add(base_row, bias_row)
                    best = pl.cast(pl.read(pl.row_argmax(values), [0, 0]), pl.INDEX)
                    value = pl.read(values, [0, best])
                    pl.write(winners, [chunk, 0], value)
                    token = vocab_start + pl.cast(start + best, pl.INT32)
                    pl.write(winners, [chunk, 1], pl.cast(token, pl.FP32))

    return scored


@pl.jit.inline(auto_scope=False)
def m8_fused_local_step(
    winners: pl.Tensor[[CHUNKS_PER_SHARD, PAIR_ROW], pl.FP32],
    active_chunks: pl.Scalar[pl.INT32],
    candidates: pld.DistributedTensor[[2 * STEPS * RANKS, PAIR_ROW], pl.FP32],
    arrivals: pld.DistributedTensor[[2 * STEPS * RANKS, 32], pl.INT32],
    phase_epoch: pl.Tensor[[1], pl.INT32],
    rank: pl.Scalar[pl.INT32],
    slot: pl.Scalar[pl.INDEX],
    step: pl.Scalar[pl.INDEX],
    scored: pl.Scalar[pl.TASK_ID],
    ids: pl.Tensor[[1, STEPS], pl.INT32],
    w1: pl.Tensor[[129280, DSPARK_MARKOV_RANK], pl.BF16],
    embedding_rows: pl.Tensor[[STEPS, DSPARK_MARKOV_RANK], pl.BF16],
):
    """Each peer block folds the ordered chunk winners and sends its own row."""
    base = (slot * STEPS + step) * RANKS
    owned = base + rank
    send_rows = pl.create_tensor([RANKS, PAIR_ROW], dtype=pl.FP32)
    with pl.spmd(RANKS, name_hint="markov_native_exchange_step", allow_early_resolve=True, deps=[scored]) as done:
        peer = pl.tile.get_block_idx()
        local_pairs = pl.load(winners,[0,0],[CHUNKS_PER_SHARD,PAIR_ROW])
        best_score = pl.tile.read(local_pairs,[0,0])
        best_id = pl.tile.read(local_pairs, [0, 1])
        for chunk in pl.range(1, active_chunks):
            score = pl.tile.read(local_pairs, [chunk, 0])
            if score > best_score:
                best_score = score
                best_id = pl.tile.read(local_pairs, [chunk, 1])
        row = pl.tile.full([1, PAIR_ROW], dtype=pl.FP32, value=0.0)
        pl.tile.write(row, [0, 0], best_score)
        pl.tile.write(row, [0, 1], best_id)
        epoch = pl.read(phase_epoch, [0])
        pl.store(row, [peer, 0], send_rows)
        pld.tensor.put(
            dst=candidates, peer=peer, src=send_rows, dst_offsets=[owned, 0],
            src_offsets=[peer, 0], shape=[1, PAIR_ROW], chunk_rows=1, chunk_cols=PAIR_ROW,
        )
        pld.system.notify(target=arrivals, peer=peer, offsets=[owned, 0],
                          value=epoch, op=pld.NotifyOp.Set)
        if peer == 0:
            for peer in pl.range(RANKS):
                pld.system.wait(signal=arrivals, offsets=[base + peer, 0], expected=epoch, cmp=pld.WaitCmp.Ge)
            rank_pairs = pl.load(candidates,[base,0],[RANKS,PAIR_ROW])
            best_score = pl.tile.read(rank_pairs,[0,0])
            best_id = pl.tile.read(rank_pairs,[0,1])
            for peer in pl.range(1, RANKS):
                score = pl.tile.read(rank_pairs,[peer,0])
                if score > best_score:
                    best_score = score
                    best_id = pl.tile.read(rank_pairs,[peer,1])
            token = pl.cast(best_id, pl.INT32)
            pl.write(ids, [0, step], token)
            if step + 1 < STEPS:
                location = pl.cast(token, pl.INDEX)
                embedding_rows[step + 1:step + 2, :] = w1[location:location + 1, :]
    return done


@pl.jit.inline
def m8_confidence_outputs(
    head: pl.Tensor[[1, STEPS, 4096], pl.BF16],
    w1: pl.Tensor[[129280, DSPARK_MARKOV_RANK], pl.BF16],
    confidence_weight: pl.Tensor[[1, 4352], pl.FP32],
    all_ids: pl.Tensor[[1, STEPS], pl.INT32],
    root_ids: pl.Tensor[[1, STEPS], pl.INT32],
    root_probs: pl.Tensor[[1, STEPS], pl.FP32],
    seed_window: pld.DistributedTensor[[2, 8], pl.INT64],
    slot: pl.Scalar[pl.INDEX],
    rank: pl.Scalar[pl.INT32],
    all_ready: pl.Scalar[pl.TASK_ID],
):
    """Keep the original Markov confidence math on the bridge owner only."""
    scratch = pl.create_tensor([STEPS, PAIR_ROW], dtype=pl.FP32)
    with pl.spmd(STEPS, name_hint="markov_native_confidence", allow_early_resolve=True, deps=[all_ready]) as confidence_ready:
        step = pl.tile.get_block_idx()
        if rank == 0:
            token = pl.cast(0, pl.INDEX)
            if step == 0:
                pl.system.cacheinvalid()
                token = pl.cast(pl.read(seed_window, [slot, 0]), pl.INDEX)
            else:
                token = pl.cast(pl.read(all_ids, [0, step - 1]), pl.INDEX)
            confidence_logit = pl.full([1, CONFIDENCE_PAD], dtype=pl.FP32, value=0.0)
            for block in pl.range(D // HIDDEN_TILE):
                offset = block * HIDDEN_TILE
                hidden = pl.reshape(
                    pl.slice(head, [CONFIDENCE_PAD, 1, HIDDEN_TILE], [0, step, offset],
                             valid_shape=[1, 1, HIDDEN_TILE]),
                    [CONFIDENCE_PAD, HIDDEN_TILE],
                )
                w = confidence_weight[0:1, offset:offset + HIDDEN_TILE]
                scaled = pl.col_expand_mul(pl.cast(hidden, pl.FP32), w)
                confidence_logit = pl.add(confidence_logit,
                                         pl.reshape(pl.row_sum(scaled), [1, CONFIDENCE_PAD]))
            emb = pl.slice(w1, [CONFIDENCE_PAD, DSPARK_MARKOV_RANK], [token, 0],
                           valid_shape=[1, DSPARK_MARKOV_RANK])
            extra = confidence_weight[0:1, D:D + DSPARK_MARKOV_RANK]
            emb_scaled = pl.col_expand_mul(pl.cast(emb, pl.FP32), extra)
            confidence_logit = pl.add(confidence_logit, pl.reshape(pl.row_sum(emb_scaled), [1, CONFIDENCE_PAD]))
            probability = pl.recip(pl.add(pl.exp(pl.neg(confidence_logit)), 1.0))
            pl.write(scratch, [step, 0], pl.read(probability, [0, 0]))
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="markov_native_bridge_outputs", allow_early_resolve=True, deps=[confidence_ready]) as done:
        for step in pl.range(STEPS):
            out_token = pl.const(0, pl.INT32)
            confidence = pl.const(0.0, pl.FP32)
            if rank == 0:
                out_token = pl.read(all_ids, [0, step])
                confidence = pl.read(scratch, [step, 0])
            pl.write(root_ids, [0, step], out_token)
            pl.write(root_probs, [0, step], confidence)
    return done
