# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: devices=2
# ci: no-sim
"""Vocab-sharded token lookup and four-stream HC initialization."""

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "models.deepseek_v4_1_flash_lowlat"


import pypto.language as pl
import pypto.language.distributed as pld
import torch
import torch.nn.functional as F

from .comm_mesh import (
    MESH_REDUCE_TILE, MESH_SIGNAL_ROWS, MESH_WINDOW_ROWS,
    _mesh_publish, _mesh_sum, _mesh_wait, clear_mesh_signals,
)
from .config import FLASH, HAS_OUTER_CALENDAR_HASH, T_PAD, TP_SIZE, VOCAB_PER_TP, D, T

HC_MULT = FLASH.hc_mult
HIDDEN_TILE = 640


@pl.jit.inline
def tp_embedding(
    input_ids: pl.Tensor, embed_weight: pl.Tensor, x_hc: pl.Tensor, pre_mix: pl.Tensor,
    mesh_window: pld.DistributedTensor, mesh_signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32], rows: pl.constexpr,
):
    partial = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
    tiles = rows * (D // HIDDEN_TILE)
    workers = pl.max(1, pl.min(tiles, 64))
    for worker in pl.spmd(workers, name_hint="embedding_lookup", allow_early_resolve=True):
        for block in pl.range(worker, tiles, workers):
            row = block // (D // HIDDEN_TILE)
            column = block % (D // HIDDEN_TILE) * HIDDEN_TILE
            local = pl.read(input_ids, [row]) - rank * VOCAB_PER_TP
            value = pl.tile.full([1, HIDDEN_TILE], dtype=pl.BF16, value=0.0)
            if local >= 0 and local < VOCAB_PER_TP:
                value = pl.load(embed_weight, [local, column], [1, HIDDEN_TILE])
            pl.store(value, [row, column], partial)

    lane = pl.cast((epoch - 1) % 2, pl.INDEX) * (TP_SIZE * T_PAD)
    flat = pl.reshape(x_hc, [T_PAD * HC_MULT, D])
    published = _mesh_publish(partial, mesh_window, mesh_signal, rank, lane, rows, 1)
    with pl.spmd(D // MESH_REDUCE_TILE, name_hint="mesh_reduce_pack_hc", deps=[published], allow_early_resolve=True):
        worker = pl.tile.get_block_idx()
        _mesh_wait(mesh_signal, epoch, 2)
        d0 = worker * MESH_REDUCE_TILE
        reduced = _mesh_sum(partial, mesh_window, rank, lane, 0, d0, rows, MESH_REDUCE_TILE, rows)
        stream = pl.cast(reduced, pl.FP32)
        for r in pl.unroll(rows):
            row_tile = pl.tile.slice(stream, [1, MESH_REDUCE_TILE], [r, 0])
            for h in pl.unroll(HC_MULT):
                pl.store(row_tile, [r * HC_MULT + h, d0], flat)
        if rows < T_PAD:
            zero = pl.tile.full([HC_MULT, MESH_REDUCE_TILE], dtype=pl.FP32, value=0.0)
            for r in pl.range(rows, T_PAD):
                pl.store(zero, [r * HC_MULT, d0], flat)
        if worker == 0:
            mix = pl.tile.full([1, 8], dtype=pl.FP32, value=0.0)
            pl.write(mix, [0, 0], pl.cast(1.0, pl.FP32))
            row_mix = pl.set_validshape(mix, 1, HC_MULT)
            for r in pl.range(T_PAD):
                pl.store(row_mix, [r, 0], pre_mix)
    return x_hc, pre_mix


def golden_embedding(ids, shards, capacity=T_PAD):
    table = shards.flatten(0, 1)
    hidden = table.new_zeros((capacity, table.shape[-1]), dtype=torch.float32)
    valid = (ids >= 0) & (ids < table.shape[0])
    hidden[:ids.numel()][valid] = F.embedding(ids[valid], table).float()
    mix = hidden.new_zeros((capacity, HC_MULT))
    mix[:, 0] = 1
    return hidden[:, None, :].expand(-1, HC_MULT, -1), mix


@pl.jit
def embed_rank(
    ids: pl.Tensor[[T_PAD], pl.INT64],
    table: pl.Tensor[[VOCAB_PER_TP, D], pl.BF16],
    mesh_window: pld.DistributedTensor,
    mesh_signal: pld.DistributedTensor,
    hidden: pl.Out[pl.Tensor[[T_PAD, HC_MULT, D], pl.FP32]],
    mix: pl.Out[pl.Tensor[[T_PAD, HC_MULT], pl.FP32]],
    rank: pl.Scalar[pl.INT32],
):
    if HAS_OUTER_CALENDAR_HASH:
        pl.system.set_outer_calendar_hash(0)
    tp_embedding(ids, table, hidden, mix, mesh_window, mesh_signal, rank, 1, T)
    anchor = pl.reshape(hidden, [T_PAD * HC_MULT * D])
    clear_mesh_signals(anchor, mesh_signal, MESH_SIGNAL_ROWS)
    return hidden, mix


@pl.jit.host
def embed_test(
    ids: pl.Tensor[[T_PAD], pl.INT64],
    table: pl.Tensor[[TP_SIZE, VOCAB_PER_TP, D], pl.BF16],
    hidden: pl.Out[pl.Tensor[[TP_SIZE, T_PAD, HC_MULT, D], pl.FP32]],
    mix: pl.Out[pl.Tensor[[TP_SIZE, T_PAD, HC_MULT], pl.FP32]],
):
    mesh_window_buf = pld.alloc_window_buffer([MESH_WINDOW_ROWS, D], dtype=pl.BF16)
    mesh_signal_buf = pld.alloc_window_buffer([MESH_SIGNAL_ROWS, 32], dtype=pl.INT32)
    for rank in pl.range(TP_SIZE):
        mesh_window = pld.window(mesh_window_buf, [MESH_WINDOW_ROWS, D], dtype=pl.BF16)
        mesh_signal = pld.window(mesh_signal_buf, [MESH_SIGNAL_ROWS, 32], dtype=pl.INT32)
        embed_rank(
            ids, table[rank], mesh_window, mesh_signal,
            hidden[rank], mix[rank], rank, device=rank,
        )


def golden_embed(tensors):
    hidden, mix = golden_embedding(tensors["ids"][:T], tensors["table"])
    tensors["hidden"][:] = hidden
    tensors["mix"][:] = mix


def embedding_case_ids(tp):
    shard = FLASH.vocab_size // tp
    middle = FLASH.vocab_size // 2
    return torch.tensor([0, shard - 1, shard, middle, FLASH.vocab_size - 1, 0, middle - 1, middle + 1])[:T]


def build_tensor_specs():
    from .validation import operator_specs

    ids = torch.zeros(T_PAD, dtype=torch.int64)
    ids[:T] = embedding_case_ids(TP_SIZE)
    return operator_specs(embed_test, {"ids": ids, "table": torch.randn})


if __name__ == "__main__":
    from .validation import run_operator

    run_operator(embed_test, build_tensor_specs, golden_embed, rtol=0.0, atol=0.0)
