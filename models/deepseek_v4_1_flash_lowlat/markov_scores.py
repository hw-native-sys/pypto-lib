# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Project Markov embeddings and add the resulting bias to vocabulary logits."""

import pypto.language as pl

from .config import DSPARK_MARKOV_RANK, FLASH

# Model config.
MARKOV_RANK = DSPARK_MARKOV_RANK
VOCAB = FLASH.vocab_size

# Tiling.
VOCAB_TILE = 256
MARKOV_SLOT_BYTES = 8 * VOCAB_TILE * 4
MARKOV_RING_BYTES = 4 * MARKOV_SLOT_BYTES


@pl.jit.inline(auto_scope=False)
def _markov_product(
    left: pl.Tile[[16, MARKOV_RANK], pl.BF16, pl.Mem.Mat],
    w2: pl.Tensor,
    col: pl.Scalar[pl.INDEX],
):
    right = pl.load(
        w2, [col, 0], [VOCAB_TILE, MARKOV_RANK], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP
    )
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
                    base,
                    [row, step * VOCAB + col],
                    [8, VOCAB_TILE],
                    valid_shape=[valid, VOCAB_TILE],
                    target_memory=pl.Mem.Vec,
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
