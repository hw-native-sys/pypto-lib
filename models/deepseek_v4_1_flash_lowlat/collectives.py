# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Rank-ordered TP reductions, band publication, and deterministic token selection."""

import pypto.language as pl
import pypto.language.distributed as pld
import torch
from golden import ScalarSpec, TensorSpec

from models.deepseek_v4_1_flash_lowlat.config import D, VOCAB
from models.deepseek_v4_1_flash_lowlat.decode_shapes import SIGNAL_WORDS
from models.deepseek_v4_1_flash_lowlat.validation import validate

COPY_TILE = 128
PEERS_PER_WAIT = 4


@pl.jit.inline(auto_scope=False)
def publish_band(
    band: pl.Tensor, inbox: pld.DistributedTensor, signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], owner: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32],
    rows: pl.constexpr, width: pl.constexpr, ready: pl.Scalar[pl.TASK_ID],
):
    """Send an FP32 band to its reduce owner as soon as the producer completes."""
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="rs_put", deps=[ready], no_dep_args=[inbox, signal]) as sent:
        pld.tensor.put(dst=inbox, peer=owner, src=band, dst_offsets=[rank * rows, 0], src_offsets=[0, 0], shape=[rows, width],
                       chunk_rows=rows, chunk_cols=COPY_TILE, pipeline=True)
        pld.system.notify(target=signal, peer=owner, offsets=[rank, 0], value=epoch, op=pld.NotifyOp.Set)
    return sent


@pl.jit.inline(auto_scope=False)
def defer_peer_group(
    signal: pld.DistributedTensor, rank: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32],
    begin: pl.constexpr, end: pl.constexpr, tp: pl.constexpr,
):
    """Register at most four asynchronous peer conditions."""
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="defer_peer_group", no_dep_args=[signal]) as ready:
        for peer in pl.range(begin, end):
            if peer < tp and peer != rank:
                pld.system.defer_wait(signal=signal, offsets=[peer, 0], expected=epoch, cmp=pld.WaitCmp.Ge)
    return ready


@pl.jit.inline(auto_scope=False)
def reduce_owner(
    inbox: pld.DistributedTensor, signal: pld.DistributedTensor, reduced: pl.Tensor,
    rank: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32],
    tp: pl.constexpr, rows: pl.constexpr, width: pl.constexpr, local_sent: pl.Scalar[pl.TASK_ID],
):
    """Sum the received FP32 contributions in physical rank order and round once."""
    peers_low = defer_peer_group(signal, rank, epoch, 0, PEERS_PER_WAIT, tp)
    peers_high = pl.system.task_invalid()
    if tp > PEERS_PER_WAIT:
        peers_high = defer_peer_group(signal, rank, epoch, PEERS_PER_WAIT, tp, tp)
    workers = pl.min(width // COPY_TILE, 2 * pl.system.available_cluster_count())
    with pl.spmd(workers, name_hint="rs_reduce", deps=[local_sent, peers_low, peers_high]) as ready:
        for block in pl.range(pl.tile.get_block_idx(), width // COPY_TILE, workers):
            col = block * COPY_TILE
            acc = pl.load(inbox, [0, col], [rows, COPY_TILE])
            for source in pl.range(1, tp):
                contribution = pl.load(inbox, [source * rows, col], [rows, COPY_TILE])
                acc = pl.add(acc, contribution)
            reduced_band = pl.cast(acc, pl.BF16, mode="rint")
            pl.store(reduced_band, [0, col], reduced)
    return reduced, ready


@pl.jit.inline(auto_scope=False)
def allgather_publish(
    local: pl.Tensor, inbox: pld.DistributedTensor, signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32], tp: pl.constexpr,
    rows: pl.constexpr, width: pl.constexpr, chunk: pl.constexpr,
    ready: pl.Scalar[pl.TASK_ID],
):
    """Place one aligned source slot on each peer and signal its availability."""
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="ag_put", deps=[ready],
               no_dep_args=[inbox, signal]) as sent:
        for peer in pl.range(tp):
            pld.tensor.put(dst=inbox, peer=peer, src=local, dst_offsets=[rank * rows, 0], src_offsets=[0, 0], shape=[rows, width],
                           chunk_rows=rows, chunk_cols=chunk, pipeline=True)
            pld.system.notify(target=signal, peer=peer, offsets=[rank, 0], value=epoch, op=pld.NotifyOp.Set)
    return sent


@pl.jit.inline(auto_scope=False)
def wait_band(
    signal: pld.DistributedTensor, owner: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32],
):
    """Complete when one owner's BF16 band is available."""
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="defer_ag_band", no_dep_args=[signal]) as ready:
        pld.system.defer_wait(signal=signal, offsets=[owner, 0], expected=epoch, cmp=pld.WaitCmp.Ge)
    return ready


@pl.jit.inline(auto_scope=False)
def direct_allreduce(
    local: pl.Tensor, inbox: pld.DistributedTensor, signal: pld.DistributedTensor, output: pl.Tensor,
    rank: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32],
    tp: pl.constexpr, rows: pl.constexpr, width: pl.constexpr, ready: pl.Scalar[pl.TASK_ID] = None,
):
    """Publish all FP32 contributions in one hop and reduce on each rank."""
    sent = allgather_publish(local, inbox, signal, rank, epoch, tp, rows, width, COPY_TILE, ready)
    return reduce_owner(inbox, signal, output, rank, epoch, tp, rows, width, sent)


@pl.jit.inline(auto_scope=False)
def publish_argmax(
    scores: pl.Tensor, ids: pl.Tensor, inbox: pld.DistributedTensor, signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32],
    tp: pl.constexpr, rows: pl.constexpr, ready: pl.Scalar[pl.TASK_ID],
):
    """Pack score bits and token IDs into one aligned 8- or 48-byte message."""
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="argmax_publish", deps=[ready],
               no_dep_args=[inbox, signal]) as sent:
        wire = pl.tile.full([1, 16], dtype=pl.INT32, value=0)
        score_bits = pl.reinterpret_view(scores, pl.INT32)
        for row in pl.range(rows):
            pl.write(wire, [0, row * 2], pl.read(score_bits, [row, 0]))
            pl.write(wire, [0, row * 2 + 1], pl.read(ids, [row, 0]))
        for peer in pl.range(tp):
            pld.tile.remote_store(wire, target=inbox, peer=peer, offsets=[rank, 0])
            pld.system.notify(target=signal, peer=peer, offsets=[rank, 0], value=epoch, op=pld.NotifyOp.Set)
    return sent


@pl.jit.inline(auto_scope=False)
def reduce_argmax(
    inbox: pld.DistributedTensor, signal: pld.DistributedTensor,
    out: pl.Tensor, rank: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32],
    tp: pl.constexpr, rows: pl.constexpr, sent: pl.Scalar[pl.TASK_ID],
):
    """Merge aligned score/token slots with lowest-global-ID tie breaking."""
    peers_low = defer_peer_group(signal, rank, epoch, 0, PEERS_PER_WAIT, tp)
    peers_high = pl.system.task_invalid()
    if tp > PEERS_PER_WAIT:
        peers_high = defer_peer_group(signal, rank, epoch, PEERS_PER_WAIT, tp, tp)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="argmax_merge", deps=[sent, peers_low, peers_high],
               no_dep_args=[inbox]):
        first = pl.load(inbox, [0, 0], [1, 16])
        first_scores = pl.reinterpret_view(first, pl.FP32)
        for row in pl.range(rows):
            score = pl.read(first_scores, [0, row * 2])
            token = pl.read(first, [0, row * 2 + 1])
            for source in pl.range(1, tp):
                wire = pl.load(inbox, [source, 0], [1, 16])
                score_view = pl.reinterpret_view(wire, pl.FP32)
                new_score = pl.read(score_view, [0, row * 2])
                new_token = pl.read(wire, [0, row * 2 + 1])
                if new_score > score or (new_score == score and new_token < token):
                    score = new_score
                    token = new_token
            pl.write(out, [row, 0], token)
    return out


def band_order(tp, rank):
    return tuple((rank + offset) % tp for offset in range(1, tp + 1))


def rank_sum(partials):
    result = partials[0].float().clone()
    for source in partials[1:]:
        result.add_(source.float())
    return result


def golden_argmax(scores, ids):
    """Select finite winning scores and the smallest ID among ties."""
    best = scores.amax(0)
    return torch.where(scores == best, ids, torch.iinfo(ids.dtype).max).amin(0)


@pl.jit(auto_scope=False)
def _reduce_rank(
    x: pl.Tensor, direct: pl.Out[pl.Tensor], rsag: pl.Out[pl.Tensor],
    ar: pld.DistributedTensor, ar_signal: pld.DistributedTensor,
    rs: pld.DistributedTensor, rs_signal: pld.DistributedTensor,
    ag: pld.DistributedTensor, ag_signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], tp: pl.constexpr, rows: pl.constexpr, band: pl.constexpr,
):
    start = pl.system.task_invalid()
    direct, _ = direct_allreduce(x, ar, ar_signal, direct, rank, 1, tp, rows, D, start)
    local_sent = pl.system.task_invalid()
    for offset in pl.range(1, tp + 1):
        peer = pl.cast((rank + offset) % tp, pl.INT32)
        col = peer * band
        xs = x[0:rows, col : col + band]
        local_sent = publish_band(xs, rs, rs_signal, rank, peer, 1, rows, band, start)
    own = pl.create_tensor([rows, band], dtype=pl.BF16)
    own, ready = reduce_owner(rs, rs_signal, own, rank, 1, tp, rows, band, local_sent)
    sent = allgather_publish(own, ag, ag_signal, rank, 1, tp, rows, band, COPY_TILE, ready)
    for owner in pl.range(tp):
        received = wait_band(ag_signal, owner, 1)
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="ag_read", deps=[received, sent], no_dep_args=[ag]):
            for col in pl.range(0, band, COPY_TILE):
                data = pl.load(ag, [owner * rows, col], [rows, COPY_TILE])
                pl.store(data, [0, owner * band + col], rsag)
    return direct, rsag


@pl.jit.host
def collective_entry(
    x: pl.Tensor, direct: pl.Out[pl.Tensor], rsag: pl.Out[pl.Tensor],
    tp: pl.constexpr, rows: pl.constexpr, band: pl.constexpr,
):
    """Compile both TP all-reduce paths with rank-aligned window slots."""
    ar_handle = pld.alloc_window_buffer([tp * rows, D], dtype=pl.FP32)
    rs_handle = pld.alloc_window_buffer([tp * rows, band], dtype=pl.FP32)
    ag_handle = pld.alloc_window_buffer([tp * rows, band], dtype=pl.BF16)
    ar_signal_handle = pld.alloc_window_buffer([tp, SIGNAL_WORDS], dtype=pl.INT32)
    rs_signal_handle = pld.alloc_window_buffer([tp, SIGNAL_WORDS], dtype=pl.INT32)
    ag_signal_handle = pld.alloc_window_buffer([tp, SIGNAL_WORDS], dtype=pl.INT32)
    for rank in pl.range(pld.world_size()):
        ar = pld.window(ar_handle, [tp * rows, D], dtype=pl.FP32)
        rs = pld.window(rs_handle, [tp * rows, band], dtype=pl.FP32)
        ag = pld.window(ag_handle, [tp * rows, band], dtype=pl.BF16)
        ar_signal = pld.window(ar_signal_handle, [tp, SIGNAL_WORDS], dtype=pl.INT32)
        rs_signal = pld.window(rs_signal_handle, [tp, SIGNAL_WORDS], dtype=pl.INT32)
        ag_signal = pld.window(ag_signal_handle, [tp, SIGNAL_WORDS], dtype=pl.INT32)
        _reduce_rank(x[rank], direct[rank], rsag[rank], ar, ar_signal, rs, rs_signal, ag, ag_signal,
                     rank, tp, rows, band, device=rank)
    return direct, rsag


def build(g):
    return [
        TensorSpec("x", [g.tp, g.rows, D], torch.float32),
        TensorSpec("direct", [g.tp, g.rows, D], torch.bfloat16),
        TensorSpec("rsag", [g.tp, g.rows, D], torch.bfloat16),
        ScalarSpec("tp", torch.int32, g.tp),
        ScalarSpec("rows", torch.int32, g.rows),
        ScalarSpec("band", torch.int32, g.local_d),
    ]


def check(g):
    rng = torch.Generator().manual_seed(8)
    partial = torch.randn(g.tp, g.rows, D, generator=rng)
    references = rank_sum(partial).bfloat16()
    band = D // g.tp
    inbox = torch.empty(g.tp, g.tp, g.rows, band)
    for rank in range(g.tp):
        order = band_order(g.tp, rank)
        assert order[-1] == rank
        for owner in order:
            inbox[owner, rank] = partial[rank, :, owner * band : (owner + 1) * band]
    ag = torch.cat([rank_sum(slot).bfloat16() for slot in inbox], dim=-1)
    torch.testing.assert_close(ag, references, rtol=0, atol=0)
    vocab = VOCAB // g.tp
    scores = torch.full((g.tp, g.rows), 2.0)
    ids = torch.arange(g.tp).unsqueeze(1).expand_as(scores).int() * vocab + vocab - 1
    torch.testing.assert_close(golden_argmax(scores, ids), ids[0])


if __name__ == "__main__":
    validate(collective_entry, build, check, distributed=True)
