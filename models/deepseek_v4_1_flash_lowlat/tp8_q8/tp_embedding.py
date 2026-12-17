# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Vocab-sharded token lookup and four-stream HC initialization."""

import pypto.language as pl
import pypto.language.distributed as pld

from ..config import T_PAD, VOCAB_PER_TP, D
from ..tp_embedding import HC_MULT, HIDDEN_TILE
from .comm_mesh import all_reduce_mesh


@pl.jit.inline
def tp_embedding(
    input_ids: pl.Tensor,
    embed_weight: pl.Tensor,
    x_hc: pl.Tensor,
    pre_mix: pl.Tensor,
    mesh_window: pld.DistributedTensor,
    mesh_signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    rows: pl.constexpr,
):
    partial = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
    tiles = rows * (D // HIDDEN_TILE)
    workers = pl.max(1, pl.min(tiles, 64))
    for worker in pl.spmd(workers, name_hint="embedding_lookup"):
        for block in pl.range(worker, tiles, workers):
            row = block // (D // HIDDEN_TILE)
            column = block % (D // HIDDEN_TILE) * HIDDEN_TILE
            local = pl.read(input_ids, [row]) - rank * VOCAB_PER_TP
            value = pl.tile.full([1, HIDDEN_TILE], dtype=pl.BF16, value=0.0)
            if local >= 0 and local < VOCAB_PER_TP:
                value = pl.load(embed_weight, [local, column], [1, HIDDEN_TILE])
            pl.store(value, [row, column], partial)
    embedding = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
    ready = all_reduce_mesh(partial, embedding, mesh_window, mesh_signal, rank, epoch, rows)
    flat = pl.reshape(x_hc, [T_PAD * HC_MULT, D])
    with pl.spmd(T_PAD, name_hint="embedding_pack_hc", deps=[ready]):
        row = pl.tile.get_block_idx()
        stream = pl.cast(embedding[row : row + 1, :], pl.FP32)
        for lane in pl.unroll(HC_MULT):
            flat[row * HC_MULT + lane : row * HC_MULT + lane + 1, :] = stream
        mix = pl.tile.full([1, 8], dtype=pl.FP32, value=0.0)
        pl.write(mix, [0, 0], pl.cast(1.0, pl.FP32))
        pl.store(pl.set_validshape(mix, 1, HC_MULT), [row, 0], pre_mix)
    return x_hc, pre_mix
