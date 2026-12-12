# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Select replicated hidden rows and all-gather their vocabulary-sharded logits."""

import pypto.language as pl
import pypto.language.distributed as pld

from .config import FLASH, T_PAD, TP_SIZE, VOCAB_PER_TP, D

VOCAB = FLASH.vocab_size
SAMPLED_IDS_PAD = 8
VOCAB_TILE = 160
K_TILE = 256


@pl.jit.inline
def lm_head(hidden: pl.Tensor, weight: pl.Tensor, indices: pl.Tensor, logits: pl.Tensor,
            window: pld.DistributedTensor, signal: pld.DistributedTensor, rank: pl.Scalar[pl.INT32]):
    selected = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
    for row in pl.spmd(T_PAD, name_hint="lm_head_select"):
        source = pl.read(indices, [row])
        value = pl.tile.full([1, D], dtype=pl.BF16, value=0.0)
        if source >= 0 and source < pl.tensor.dim(hidden, 0):
            value = pl.load(hidden, [source, 0], [1, D])
        pl.store(value, [row, 0], selected)
    shard = pl.create_tensor([T_PAD, VOCAB_PER_TP], dtype=pl.BF16)
    for worker in pl.spmd(32, name_hint="lm_head_project"):
        for tile in pl.range(worker, VOCAB_PER_TP // VOCAB_TILE, 32):
            col = tile * VOCAB_TILE
            acc = pl.create_tile([T_PAD, VOCAB_TILE], dtype=pl.FP32, target_memory=pl.Mem.Acc)
            for k in pl.pipeline(0, D, K_TILE, stage=2):
                a = pl.load(selected, [0, k], [T_PAD, K_TILE], target_memory=pl.Mem.Mat)
                b = pl.load(weight, [k, col], [K_TILE, VOCAB_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                acc = pl.tile.matmul_acc(acc, a, b, init_cond=k == 0)
            pl.store(acc, [0, col], shard)
    with pl.spmd(TP_SIZE, name_hint="lm_head_publish") as published:
        peer = pl.tile.get_block_idx()
        pld.tensor.put(dst=window, peer=peer, src=shard, dst_offsets=[0, rank * VOCAB_PER_TP],
                       src_offsets=[0, 0], shape=[T_PAD, VOCAB_PER_TP], chunk_rows=T_PAD, chunk_cols=VOCAB_TILE)
        pld.system.notify(target=signal, peer=peer, offsets=[rank, 0], value=1, op=pld.NotifyOp.AtomicAdd)
    for worker in pl.spmd(64, name_hint="lm_head_gather", deps=[published]):
        for owner in pl.range(TP_SIZE):
            pld.system.wait(signal=signal, offsets=[owner, 0], expected=1, cmp=pld.WaitCmp.Ge)
            for tile in pl.range(worker, VOCAB_PER_TP // VOCAB_TILE, 64):
                col = owner * VOCAB_PER_TP + tile * VOCAB_TILE
                gathered = pl.load(window, [0, col], [T_PAD, VOCAB_TILE])
                pl.store(pl.cast(gathered, pl.FP32), [0, col], logits)
    return logits


@pl.jit.inline
def clear_lm_head_signals(committed: pl.Tensor, target: pld.DistributedTensor, draft: pld.DistributedTensor):
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="clear_lm_head_signals"):
        anchor = pl.read(committed, [0])
        for peer in pl.range(TP_SIZE):
            pl.write(target, [peer, 0], pl.cast(0, pl.INT32))
            pl.write(draft, [peer, 0], pl.cast(0, pl.INT32))
        pl.write(committed, [0], anchor)
    return committed
