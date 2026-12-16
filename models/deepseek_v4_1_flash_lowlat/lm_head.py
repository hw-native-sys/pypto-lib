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
"""Select replicated hidden rows and all-gather their vocabulary-sharded logits."""

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "models.deepseek_v4_1_flash_lowlat"

import pypto.language as pl
import pypto.language.distributed as pld

from .comm_mesh import clear_mesh_signals
from .config import D, FLASH, T_PAD, TP_SIZE, VOCAB_PER_TP
from .markov import MARKOV_RANK, _markov_scores

VOCAB = FLASH.vocab_size
SAMPLED_IDS_PAD = 8
VOCAB_TILE = 160
# A 16-row BF16 publish tile occupies 101 KiB and covers 1/5 of a TP8 shard.
PUBLISH_TILE = 3232
K_TILE = 256
# Gather and project the vocabulary with independent column widths.
PROJECT_TILE = 128
# Both arms of the device-dependent exchange are lowered. Keep the TP8
# tail independent of the wider TP2 and TP4 shards.
TP8_EXCHANGE_TAIL = VOCAB // 8 - 7 * 2048
# Leave a full last tile when the shard divides evenly, so its static width is always positive.
LAST_TILE = (VOCAB_PER_TP - 1) // PROJECT_TILE
LAST_WIDTH = VOCAB_PER_TP - LAST_TILE * PROJECT_TILE


@pl.jit.inline
def _lm_project_tile(
    selected: pl.Tensor, weight: pl.Tensor[[D, VOCAB_PER_TP], pl.BF16, pl.NZ],
    col: pl.Scalar[pl.INDEX], width: pl.constexpr,
):
    """Project one contiguous panel of the local NZ weight shard."""
    acc = pl.create_tile([T_PAD, width], dtype=pl.FP32, target_memory=pl.Mem.Acc)
    for k in pl.pipeline(0, D, K_TILE, stage=2):
        a = pl.load(selected, [0, k], [T_PAD, K_TILE], target_memory=pl.Mem.Mat)
        b = pl.load(weight, [k, col], [K_TILE, width], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
        acc = pl.tile.matmul_acc(acc, a, b, init_cond=k == 0)
    return acc


@pl.jit.inline
def lm_head(hidden: pl.Tensor, weight: pl.Tensor[[D, VOCAB_PER_TP], pl.BF16, pl.NZ],
            indices: pl.Tensor, logits: pl.Tensor,
            window: pld.DistributedTensor, signal: pld.DistributedTensor, rank: pl.Scalar[pl.INT32], rows: pl.constexpr):
    selected = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
    for row in pl.spmd(T_PAD, name_hint="lm_head_select"):
        source = pl.read(indices, [row])
        value = pl.tile.full([1, D], dtype=pl.BF16, value=0.0)
        if source >= 0 and source < pl.tensor.dim(hidden, 0):
            value = pl.load(hidden, [source, 0], [1, D])
        pl.store(value, [row, 0], selected)
    shard = pl.create_tensor([T_PAD, VOCAB_PER_TP], dtype=pl.BF16)
    project_workers = pl.min(32, pl.system.available_cluster_count())
    for worker in pl.spmd(project_workers, name_hint="lm_head_project"):
        for tile in pl.range(worker, LAST_TILE, pl.tile.get_block_num()):
            col = tile * PROJECT_TILE
            acc = _lm_project_tile(selected, weight, col, PROJECT_TILE)
            pl.store(acc, [0, col], shard)
        if worker == LAST_TILE % pl.tile.get_block_num():
            start = LAST_TILE * PROJECT_TILE
            tail = _lm_project_tile(selected, weight, start, LAST_WIDTH)
            pl.store(tail, [0, start], shard)

    gather_workers = pl.min(64, pl.system.available_aiv_count())
    if rows < T_PAD and TP_SIZE == 8 and pl.system.available_aiv_count() >= 64:
        # One BF16 row per sender. Each rank owns a single counter in the
        # destination window. Gather only the rows consumed by this decoder.
        with pl.spmd(64, name_hint="lm_exchange", sync_start=True):
            worker = pl.tile.get_block_idx()
            if worker < TP_SIZE * rows:
                target = worker // rows
                row = worker % rows
                pld.tensor.put(dst=window, peer=target, src=shard, dst_offsets=[row, rank * VOCAB_PER_TP],
                               src_offsets=[row, 0], shape=[1, VOCAB_PER_TP], chunk_rows=1, chunk_cols=VOCAB_PER_TP)
                pld.system.notify(target=signal, peer=target, offsets=[rank, 0], value=1, op=pld.NotifyOp.AtomicAdd)
            owner = worker // 8
            strip = worker % 8
            pld.system.wait(signal=signal, offsets=[owner, 0], expected=rows, cmp=pld.WaitCmp.Ge)
            col = owner * VOCAB_PER_TP + strip * 2048
            if strip < 7:
                data = pl.load(window, [0, col], [rows, 2048])
                pl.store(pl.cast(data, pl.FP32), [0, col], logits)
            else:
                tail_data = pl.load(window, [0, col], [rows, TP8_EXCHANGE_TAIL])
                pl.store(pl.cast(tail_data, pl.FP32), [0, col], logits)
    else:
        with pl.spmd(TP_SIZE, name_hint="lm_head_publish") as published:
            peer = pl.tile.get_block_idx()
            pld.tensor.put(dst=window, peer=peer, src=shard, dst_offsets=[0, rank * VOCAB_PER_TP],
                           src_offsets=[0, 0], shape=[T_PAD, VOCAB_PER_TP], chunk_rows=T_PAD, chunk_cols=PUBLISH_TILE)
            pld.system.notify(target=signal, peer=peer, offsets=[rank, 0], value=1, op=pld.NotifyOp.AtomicAdd)
        for worker in pl.spmd(gather_workers, name_hint="lm_head_gather", deps=[published]):
            for owner in pl.range(TP_SIZE):
                pld.system.wait(signal=signal, offsets=[owner, 0], expected=1, cmp=pld.WaitCmp.Ge)
                for tile in pl.range(worker, VOCAB_PER_TP // VOCAB_TILE, gather_workers):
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


@pl.jit
def logits_rank(
    hidden: pl.Tensor[[T_PAD, D], pl.BF16],
    weight: pl.Tensor[[D, VOCAB_PER_TP], pl.BF16],
    indices: pl.Tensor[[T_PAD], pl.INT32],
    embedding: pl.Tensor[[T_PAD, MARKOV_RANK], pl.BF16],
    w2: pl.Tensor[[VOCAB, MARKOV_RANK], pl.BF16],
    window: pld.DistributedTensor,
    signal: pld.DistributedTensor,
    target_window: pld.DistributedTensor,
    target_signal: pld.DistributedTensor,
    draft_window: pld.DistributedTensor,
    draft_signal: pld.DistributedTensor,
    target: pl.Out[pl.Tensor[[T_PAD, VOCAB], pl.FP32]],
    draft: pl.Out[pl.Tensor[[T_PAD, VOCAB], pl.FP32]],
    logits: pl.Out[pl.Tensor[[T_PAD, VOCAB], pl.FP32]],
    scores: pl.Out[pl.Tensor[[T_PAD, VOCAB], pl.FP32]],
    rank: pl.Scalar[pl.INT32],
):
    local: pl.Tensor[[D, VOCAB_PER_TP], pl.BF16, pl.NZ] = weight[:, :]
    lm_head(hidden, local, indices, target, target_window, target_signal, rank, 6)
    lm_head(hidden, local, indices, draft, draft_window, draft_signal, rank, 5)
    lm_head(hidden, local, indices, logits, window, signal, rank, T_PAD)
    with pl.spmd(pl.system.available_cluster_count(), name_hint="markov_proposal_scores", sync_start=True):
        scores = _markov_scores(logits, embedding, w2, scores, pl.cast(0, pl.INDEX))
    anchor = pl.reshape(scores, [T_PAD * VOCAB])
    clear_mesh_signals(anchor, signal, TP_SIZE)
    clear_mesh_signals(pl.reshape(target, [T_PAD * VOCAB]), target_signal, TP_SIZE)
    clear_mesh_signals(pl.reshape(draft, [T_PAD * VOCAB]), draft_signal, TP_SIZE)
    return target, draft, logits, scores


@pl.jit.host
def logits_test(
    hidden: pl.Tensor[[T_PAD, D], pl.BF16],
    weight: pl.Tensor[[TP_SIZE, D, VOCAB_PER_TP], pl.BF16],
    indices: pl.Tensor[[T_PAD], pl.INT32],
    embedding: pl.Tensor[[T_PAD, MARKOV_RANK], pl.BF16],
    w2: pl.Tensor[[VOCAB, MARKOV_RANK], pl.BF16],
    target: pl.Out[pl.Tensor[[TP_SIZE, T_PAD, VOCAB], pl.FP32]],
    draft: pl.Out[pl.Tensor[[TP_SIZE, T_PAD, VOCAB], pl.FP32]],
    logits: pl.Out[pl.Tensor[[TP_SIZE, T_PAD, VOCAB], pl.FP32]],
    scores: pl.Out[pl.Tensor[[TP_SIZE, T_PAD, VOCAB], pl.FP32]],
):
    target_buf = pld.alloc_window_buffer([T_PAD, VOCAB], dtype=pl.BF16)
    target_done = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    draft_buf = pld.alloc_window_buffer([T_PAD, VOCAB], dtype=pl.BF16)
    draft_done = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    buffer = pld.alloc_window_buffer([T_PAD, VOCAB], dtype=pl.BF16)
    done = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    for rank in pl.range(TP_SIZE):
        window = pld.window(buffer, [T_PAD, VOCAB], dtype=pl.BF16)
        signal = pld.window(done, [TP_SIZE, 1], dtype=pl.INT32)
        target_window = pld.window(target_buf, [T_PAD, VOCAB], dtype=pl.BF16)
        target_signal = pld.window(target_done, [TP_SIZE, 1], dtype=pl.INT32)
        draft_window = pld.window(draft_buf, [T_PAD, VOCAB], dtype=pl.BF16)
        draft_signal = pld.window(draft_done, [TP_SIZE, 1], dtype=pl.INT32)
        logits_rank(hidden, weight[rank], indices, embedding, w2, window, signal,
                    target_window, target_signal, draft_window, draft_signal, target[rank], draft[rank],
                    logits[rank], scores[rank], rank, device=rank)


def golden_logits(tensors):
    import torch

    ids = tensors["indices"].long()
    selected = tensors["hidden"][ids.clamp_min(0)].float()
    selected[ids < 0] = 0
    shards = []
    for packed in tensors["weight"]:
        nz = packed.view(VOCAB_PER_TP // 16, D // 16, 16, 16)
        weight = nz.movedim(0, 2).reshape(D, VOCAB_PER_TP)
        shards.append((selected @ weight.float()).bfloat16().float())
    logits = torch.cat(shards, dim=1)
    tensors["target"][:, :6] = logits[:6]
    tensors["draft"][:, :5] = logits[:5]
    tensors["logits"][:] = logits
    tensors["scores"][:] = logits + tensors["embedding"].float() @ tensors["w2"].float().T


def logits_specs():
    import torch

    from .quant import pack_bf16_nz
    from .validation import operator_specs

    def values(*shape):
        return torch.randint(-3, 4, shape, dtype=torch.int8).bfloat16() / 8

    indices = torch.arange(T_PAD - 2, -2, -1, dtype=torch.int32)
    initial = dict(hidden=values(T_PAD, D), indices=indices, embedding=values(T_PAD, MARKOV_RANK),
                   w2=values(VOCAB, MARKOV_RANK), weight=lambda: pack_bf16_nz(values(TP_SIZE, D, VOCAB_PER_TP)))
    return operator_specs(logits_test, initial)


def validate():
    from .validation import run_operator

    def live_rows(rows):
        def compare(actual, expected, **kwargs):
            mismatches = (actual[..., :rows, :] != expected[..., :rows, :]).sum().item()
            return mismatches == 0, f"{mismatches} live logits differ"

        return compare

    run_operator(logits_test, logits_specs, golden_logits, rtol=0, atol=0,
                 compare_fn={"target": live_rows(6), "draft": live_rows(5)})


if __name__ == "__main__":
    validate()
