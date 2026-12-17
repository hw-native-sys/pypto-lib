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
"""Project vocabulary-sharded logits and exchange dense logits or greedy winners."""

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "models.deepseek_v4_1_flash_lowlat"

import pypto.language as pl
import pypto.language.distributed as pld

from .comm_mesh import MESH_SIGNAL_ROWS
from .config import D, DSPARK_QUERY_WIDTH, FLASH, LM_HEAD_TP_SIZE, T_PAD, TP_SIZE, VOCAB_PER_TP
from .markov import MARKOV_RANK, _markov_scores
from .vocab_argmax import WINNER_WORDS, exchange_winners, fold_winner_records, vocab_panel_winner

VOCAB = FLASH.vocab_size
SAMPLED_IDS_PAD = 8
VOCAB_TILE = 160
# A 16-row BF16 publish tile occupies 101 KiB and covers 1/5 of a TP8 shard.
PUBLISH_TILE = 3232
LM_K_L1_TILE = 512
LM_K_L0_TILE = 64
# Gather and project the vocabulary with independent column widths.
PROJECT_TILE = 128
# Both arms of the device-dependent exchange are lowered. Keep the TP8
# tail independent of the wider TP2 and TP4 shards.
TP8_EXCHANGE_TAIL = VOCAB // 8 - 7 * 2048
# Leave a full last tile when the shard divides evenly, so its static width is always positive.
LAST_TILE = (VOCAB_PER_TP - 1) // PROJECT_TILE
LAST_WIDTH = VOCAB_PER_TP - LAST_TILE * PROJECT_TILE
VALIDATION_ROWS = TP_SIZE
ARGMAX_SHARDS = 8
ARGMAX_PANEL = (VOCAB_PER_TP + ARGMAX_SHARDS * 64 - 1) // (ARGMAX_SHARDS * 64) * 64


@pl.jit.inline
def _lm_project_tile_pinned(
    a_full: pl.Tile[[T_PAD, D], pl.BF16, pl.Mem.Mat], weight: pl.Tensor[[D, VOCAB_PER_TP], pl.BF16, pl.NZ],
    col: pl.Scalar[pl.INDEX], width: pl.constexpr,
):
    """Project one NZ vocab panel using L1-pinned activations, K=512 L1 tiles, and K=64 L0 slices."""
    acc = pl.create_tile([T_PAD, width], dtype=pl.FP32, target_memory=pl.Mem.Acc)
    for k in pl.pipeline(0, D, LM_K_L1_TILE, stage=2):
        b_l1 = pl.load(weight, [k, col], [LM_K_L1_TILE, width], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
        for k_l0 in pl.pipeline(0, LM_K_L1_TILE, LM_K_L0_TILE, stage=2):
            left = pl.tile.extract(a_full, 0, k + k_l0, [T_PAD, LM_K_L0_TILE], target_memory=pl.Mem.Left)
            right = pl.tile.extract(b_l1, k_l0, 0, [LM_K_L0_TILE, width], target_memory=pl.Mem.Right)
            acc = pl.tile.matmul_acc(acc, left, right, init_cond=(k == 0 and k_l0 == 0))
    return acc


@pl.jit.inline
def lm_head_project(hidden: pl.Tensor, weight: pl.Tensor[[D, VOCAB_PER_TP], pl.BF16, pl.NZ],
                    indices: pl.Tensor, shard: pl.Tensor, offset: pl.Scalar[pl.INDEX]):
    selected = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
    for row in pl.spmd(T_PAD, name_hint="lm_head_select"):
        source = pl.read(indices, [row])
        value = pl.tile.full([1, D], dtype=pl.BF16, value=0.0)
        if source >= 0 and source < pl.tensor.dim(hidden, 0):
            value = pl.load(hidden, [source, 0], [1, D])
        pl.store(value, [row, 0], selected)
    project_workers = pl.min(32, pl.system.available_cluster_count())
    for worker in pl.spmd(project_workers, name_hint="lm_head_project"):
        a_full = pl.load(selected, [0, 0], [T_PAD, D], target_memory=pl.Mem.Mat)
        for tile in pl.range(worker, LAST_TILE, pl.tile.get_block_num()):
            col = tile * PROJECT_TILE
            acc = _lm_project_tile_pinned(a_full, weight, col, PROJECT_TILE)
            pl.store(acc, [0, offset + col], shard)
        if worker == LAST_TILE % pl.tile.get_block_num():
            start = LAST_TILE * PROJECT_TILE
            tail = _lm_project_tile_pinned(a_full, weight, start, LAST_WIDTH)
            pl.store(tail, [0, offset + start], shard)

    return shard


@pl.jit.inline
def lm_head(
    hidden: pl.Tensor, weight: pl.Tensor[[D, VOCAB_PER_TP], pl.BF16, pl.NZ],
    indices: pl.Tensor, logits: pl.Tensor,
    window: pld.DistributedTensor, signal: pld.DistributedTensor, rank: pl.Scalar[pl.INT32], rows: pl.constexpr,
):
    shard = pl.create_tensor([T_PAD, VOCAB_PER_TP], dtype=pl.BF16)
    lm_head_project(hidden, weight, indices, shard, pl.cast(0, pl.INDEX))
    return gather_logits(shard, logits, window, signal, rank, rows)


@pl.jit.inline
def gather_logits(
    shard: pl.Tensor, logits: pl.Tensor, window: pld.DistributedTensor,
    signal: pld.DistributedTensor, rank: pl.Scalar[pl.INT32], rows: pl.constexpr,
):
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


@pl.jit.incore(level=pl.Level.AIV)
def _lm_head_panel_winners(shard: pl.Tensor, rank: pl.Scalar[pl.INT32], panels: pl.Out[pl.Tensor]):
    worker = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    count = pl.tensor.dim(panels, 0)
    for panel in pl.range(worker, count, workers):
        row = panel // ARGMAX_SHARDS
        col = panel % ARGMAX_SHARDS * ARGMAX_PANEL
        valid = pl.min(ARGMAX_PANEL, VOCAB_PER_TP - col)
        bf16 = pl.load(shard, [row, col], [1, ARGMAX_PANEL], valid_shape=[1, valid])
        logits = pl.tile.cast(pl.tile.set_validshape(bf16, 1, ARGMAX_PANEL), pl.FP32)
        first = rank * VOCAB_PER_TP
        winner = vocab_panel_winner(logits, ARGMAX_PANEL, first + col, first, first + VOCAB_PER_TP)
        pl.store(winner, [panel, 0], panels)
    return panels


@pl.jit.inline(auto_scope=False)
def lm_head_greedy(
    shard: pl.Tensor, window: pld.DistributedTensor, signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], rows: pl.constexpr, winners: pl.Tensor,
):
    panels = pl.create_tensor([rows * ARGMAX_SHARDS, WINNER_WORDS], dtype=pl.INT32)
    workers = pl.min(rows * ARGMAX_SHARDS, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="lm_head_vocab_argmax"):
        panels = _lm_head_panel_winners(shard, rank, panels)
    local = pl.create_tensor([rows, WINNER_WORDS], dtype=pl.INT32)
    for row in pl.spmd(rows, name_hint="lm_head_rank_argmax"):
        records = pl.load(panels, [row * ARGMAX_SHARDS, 0], [ARGMAX_SHARDS, WINNER_WORDS])
        best = fold_winner_records(records, ARGMAX_SHARDS, ARGMAX_SHARDS)
        pl.store(best, [row, 0], local)
    return exchange_winners(local, window, signal, rank, 0, rows, winners)


@pl.jit.inline
def publish_first_logit(shard: pl.Tensor, window: pld.DistributedTensor, rank: pl.Scalar[pl.INT32]):
    # The replay reader retains the first target row in the BF16 logits window.
    for peer in pl.spmd(TP_SIZE, name_hint="lm_head_publish_first_logit"):
        pld.tensor.put(dst=window, peer=peer, src=shard, dst_offsets=[0, rank * VOCAB_PER_TP],
                       src_offsets=[0, 0], shape=[1, VOCAB_PER_TP], chunk_rows=1, chunk_cols=PUBLISH_TILE)
    return window


@pl.jit.inline
def clear_all_decode_signals(
    committed: pl.Tensor,
    mesh_signal: pld.DistributedTensor,
    mesh_signal_rows: pl.constexpr,
    engram_signal: pld.DistributedTensor,
    target: pld.DistributedTensor,
    draft: pld.DistributedTensor,
):
    """Reset mesh, Engram, and LM-head completion signals in one core-group task."""
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="clear_all_decode_signals"):
        anchor = pl.read(committed, [0])
        for counter in pl.range(mesh_signal_rows):
            pl.write(mesh_signal, [counter, 0], pl.cast(0, pl.INT32))
        for peer in pl.range(TP_SIZE):
            pl.write(engram_signal, [peer, 0], pl.cast(0, pl.INT32))
        for peer in pl.range(LM_HEAD_TP_SIZE):
            pl.write(target, [peer, 0], pl.cast(0, pl.INT32))
        for slot in pl.range(DSPARK_QUERY_WIDTH * TP_SIZE):
            pl.write(draft, [slot, 0], pl.cast(0, pl.INT32))
        pl.write(committed, [0], anchor)
    return committed


@pl.jit
def logits_rank(
    hidden: pl.Tensor[[T_PAD, D], pl.BF16],
    weight: pl.Tensor[[D, VOCAB_PER_TP], pl.BF16],
    indices: pl.Tensor[[T_PAD], pl.INT32],
    embedding: pl.Tensor[[T_PAD, MARKOV_RANK], pl.BF16],
    w2: pl.Tensor[[VOCAB, MARKOV_RANK], pl.BF16],
    committed_seed: pl.Tensor[[1], pl.INT32],
    window: pld.DistributedTensor,
    signal: pld.DistributedTensor,
    mesh_signal: pld.DistributedTensor,
    target_window: pld.DistributedTensor,
    target_signal: pld.DistributedTensor,
    draft_window: pld.DistributedTensor,
    draft_signal: pld.DistributedTensor,
    winner_window: pld.DistributedTensor,
    winner_signal: pld.DistributedTensor,
    target: pl.Out[pl.Tensor[[T_PAD, VOCAB], pl.FP32]],
    draft: pl.Out[pl.Tensor[[T_PAD, VOCAB], pl.FP32]],
    logits: pl.Out[pl.Tensor[[T_PAD, VOCAB], pl.FP32]],
    scores: pl.Out[pl.Tensor[[T_PAD, VOCAB], pl.FP32]],
    winners: pl.Out[pl.Tensor[[VALIDATION_ROWS, WINNER_WORDS], pl.INT32]],
    committed: pl.Out[pl.Tensor[[1], pl.INT32]],
    mesh_cleared: pl.Out[pl.Tensor[[MESH_SIGNAL_ROWS], pl.INT32]],
    engram_cleared: pl.Out[pl.Tensor[[TP_SIZE], pl.INT32]],
    target_cleared: pl.Out[pl.Tensor[[LM_HEAD_TP_SIZE], pl.INT32]],
    draft_cleared: pl.Out[pl.Tensor[[DSPARK_QUERY_WIDTH * TP_SIZE], pl.INT32]],
    rank: pl.Scalar[pl.INT32],
):
    local: pl.Tensor[[D, VOCAB_PER_TP], pl.BF16, pl.NZ] = weight[:, :]
    lm_head(hidden, local, indices, target, target_window, target_signal, rank, 6)
    lm_head(hidden, local, indices, draft, draft_window, draft_signal, rank, 5)
    shard = pl.create_tensor([T_PAD, VOCAB_PER_TP], dtype=pl.BF16)
    lm_head_project(hidden, local, indices, shard, pl.cast(0, pl.INDEX))
    gather_logits(shard, logits, window, signal, rank, T_PAD)
    lm_head_greedy(shard, winner_window, winner_signal, rank, VALIDATION_ROWS, winners)
    with pl.spmd(pl.system.available_cluster_count(), name_hint="markov_proposal_scores", sync_start=True):
        scores = _markov_scores(logits, embedding, w2, scores, pl.cast(0, pl.INDEX))
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="seed_decode_signals"):
        t0 = pl.read(target, [0, 0])
        d0 = pl.read(draft, [0, 0])
        s0 = pl.read(scores, [0, 0])
        pl.write(target, [0, 0], t0)
        pl.write(draft, [0, 0], d0)
        pl.write(scores, [0, 0], s0)
        for counter in pl.range(MESH_SIGNAL_ROWS):
            pl.write(mesh_signal, [counter, 0], pl.cast(counter + 1, pl.INT32))
        for slot in pl.range(TP_SIZE, DSPARK_QUERY_WIDTH * TP_SIZE):
            pl.write(draft_signal, [slot, 0], pl.cast(slot + 1, pl.INT32))
        pl.write(committed, [0], pl.read(committed_seed, [0]))
    clear_all_decode_signals(committed, mesh_signal, MESH_SIGNAL_ROWS, signal, target_signal, draft_signal)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="read_cleared_signals"):
        anchor = pl.read(committed, [0])
        for counter in pl.range(MESH_SIGNAL_ROWS):
            pl.write(mesh_cleared, [counter], pl.read(mesh_signal, [counter, 0]))
        for peer in pl.range(TP_SIZE):
            pl.write(engram_cleared, [peer], pl.read(signal, [peer, 0]))
        for peer in pl.range(LM_HEAD_TP_SIZE):
            pl.write(target_cleared, [peer], pl.read(target_signal, [peer, 0]))
        for slot in pl.range(DSPARK_QUERY_WIDTH * TP_SIZE):
            pl.write(draft_cleared, [slot], pl.read(draft_signal, [slot, 0]))
        pl.write(committed, [0], anchor)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="clear_winner_signals"):
        winner = pl.read(winners, [0, 1])
        for peer in pl.range(TP_SIZE):
            pl.write(winner_signal, [peer, 0], pl.cast(0, pl.INT32))
        pl.write(winners, [0, 1], winner)
    return (
        target, draft, logits, scores, winners,
        committed, mesh_cleared, engram_cleared, target_cleared, draft_cleared,
    )


@pl.jit.host
def logits_test(
    hidden: pl.Tensor[[T_PAD, D], pl.BF16],
    weight: pl.Tensor[[TP_SIZE, D, VOCAB_PER_TP], pl.BF16],
    indices: pl.Tensor[[T_PAD], pl.INT32],
    embedding: pl.Tensor[[T_PAD, MARKOV_RANK], pl.BF16],
    w2: pl.Tensor[[VOCAB, MARKOV_RANK], pl.BF16],
    committed_seed: pl.Tensor[[1], pl.INT32],
    target: pl.Out[pl.Tensor[[TP_SIZE, T_PAD, VOCAB], pl.FP32]],
    draft: pl.Out[pl.Tensor[[TP_SIZE, T_PAD, VOCAB], pl.FP32]],
    logits: pl.Out[pl.Tensor[[TP_SIZE, T_PAD, VOCAB], pl.FP32]],
    scores: pl.Out[pl.Tensor[[TP_SIZE, T_PAD, VOCAB], pl.FP32]],
    winners: pl.Out[pl.Tensor[[TP_SIZE, VALIDATION_ROWS, WINNER_WORDS], pl.INT32]],
    committed: pl.Out[pl.Tensor[[TP_SIZE, 1], pl.INT32]],
    mesh_cleared: pl.Out[pl.Tensor[[TP_SIZE, MESH_SIGNAL_ROWS], pl.INT32]],
    engram_cleared: pl.Out[pl.Tensor[[TP_SIZE, TP_SIZE], pl.INT32]],
    target_cleared: pl.Out[pl.Tensor[[TP_SIZE, LM_HEAD_TP_SIZE], pl.INT32]],
    draft_cleared: pl.Out[pl.Tensor[[TP_SIZE, DSPARK_QUERY_WIDTH * TP_SIZE], pl.INT32]],
):
    target_buf = pld.alloc_window_buffer([T_PAD, VOCAB], dtype=pl.BF16)
    target_done = pld.alloc_window_buffer([LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
    draft_buf = pld.alloc_window_buffer([T_PAD, VOCAB], dtype=pl.BF16)
    draft_done = pld.alloc_window_buffer([DSPARK_QUERY_WIDTH * TP_SIZE, 1], dtype=pl.INT32)
    buffer = pld.alloc_window_buffer([T_PAD, VOCAB], dtype=pl.BF16)
    done = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    mesh_done = pld.alloc_window_buffer([MESH_SIGNAL_ROWS, 32], dtype=pl.INT32)
    compact = pld.alloc_window_buffer([TP_SIZE * VALIDATION_ROWS, WINNER_WORDS], dtype=pl.INT32)
    compact_done = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    for rank in pl.range(TP_SIZE):
        window = pld.window(buffer, [T_PAD, VOCAB], dtype=pl.BF16)
        signal = pld.window(done, [TP_SIZE, 1], dtype=pl.INT32)
        mesh_signal = pld.window(mesh_done, [MESH_SIGNAL_ROWS, 32], dtype=pl.INT32)
        target_window = pld.window(target_buf, [T_PAD, VOCAB], dtype=pl.BF16)
        target_signal = pld.window(target_done, [LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
        draft_window = pld.window(draft_buf, [T_PAD, VOCAB], dtype=pl.BF16)
        draft_signal = pld.window(draft_done, [DSPARK_QUERY_WIDTH * TP_SIZE, 1], dtype=pl.INT32)
        winner_window = pld.window(compact, [TP_SIZE * VALIDATION_ROWS, WINNER_WORDS], dtype=pl.INT32)
        winner_signal = pld.window(compact_done, [TP_SIZE, 1], dtype=pl.INT32)
        logits_rank(
            hidden, weight[rank], indices, embedding, w2, committed_seed,
            window, signal, mesh_signal, target_window, target_signal,
            draft_window, draft_signal, winner_window, winner_signal,
            target[rank], draft[rank], logits[rank], scores[rank], winners[rank],
            committed[rank], mesh_cleared[rank], engram_cleared[rank], target_cleared[rank], draft_cleared[rank],
            rank, device=rank,
        )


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
    values, ids = logits[:VALIDATION_ROWS].max(dim=-1)
    tensors["winners"].zero_()
    tensors["winners"][..., 0] = values.contiguous().view(torch.int32)
    tensors["winners"][..., 1] = ids.to(torch.int32)
    tensors["committed"][:] = tensors["committed_seed"]
    tensors["mesh_cleared"].zero_()
    tensors["engram_cleared"].zero_()
    tensors["target_cleared"].zero_()
    tensors["draft_cleared"].zero_()


def logits_specs():
    import torch

    from .quant import pack_bf16_nz
    from .validation import operator_specs

    def values(*shape):
        return torch.randint(-3, 4, shape, dtype=torch.int8).bfloat16() / 8

    indices = torch.arange(T_PAD, dtype=torch.int32)
    indices[-1] = -1
    hidden = values(T_PAD, D)
    hidden[:VALIDATION_ROWS].zero_()
    hidden[torch.arange(VALIDATION_ROWS), torch.arange(VALIDATION_ROWS)] = 1

    def weights():
        shards = values(TP_SIZE, D, VOCAB_PER_TP)
        for owner in range(1, TP_SIZE):
            shards[owner - 1, owner - 1, -1] = 1
            shards[owner, owner - 1, 0] = 1
        shards[-1, VALIDATION_ROWS - 1, -1] = 1
        return pack_bf16_nz(shards)

    initial = dict(
        hidden=hidden, indices=indices, embedding=values(T_PAD, MARKOV_RANK),
        w2=values(VOCAB, MARKOV_RANK), weight=weights,
        committed_seed=torch.tensor([17], dtype=torch.int32),
        committed=torch.full((TP_SIZE, 1), -1, dtype=torch.int32),
        mesh_cleared=torch.full((TP_SIZE, MESH_SIGNAL_ROWS), -1, dtype=torch.int32),
        engram_cleared=torch.full((TP_SIZE, TP_SIZE), -1, dtype=torch.int32),
        target_cleared=torch.full((TP_SIZE, LM_HEAD_TP_SIZE), -1, dtype=torch.int32),
        draft_cleared=torch.full((TP_SIZE, DSPARK_QUERY_WIDTH * TP_SIZE), -1, dtype=torch.int32),
    )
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
