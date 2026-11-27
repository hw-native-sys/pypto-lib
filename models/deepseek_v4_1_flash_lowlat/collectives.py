# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Rank-ordered TP reductions, band publication, and deterministic token selection."""

import os

import pypto.language as pl
import pypto.language.distributed as pld
import torch
from golden import ScalarSpec, TensorSpec

from models.deepseek_v4_1_flash_lowlat.config import D, VOCAB
from models.deepseek_v4_1_flash_lowlat.decode_shapes import SIGNAL_WORDS
from models.deepseek_v4_1_flash_lowlat.validation import validate

COPY_TILE = 128
MESH_COPY_TILE = 1024
BAND_COPY_TILE = 640
PEERS_PER_WAIT = int(os.environ.get("DSPARK_PEERS_PER_WAIT", "4"))
if PEERS_PER_WAIT not in (4, 7):
    raise ValueError("DSPARK_PEERS_PER_WAIT must be 4 (stock runtime) or 7 (eight-slot runtime)")

LANES = 2
COMM_MODES = ("rsag", "mesh")


@pl.jit.inline(auto_scope=False)
def defer_peer_group(
    signal: pld.DistributedTensor, rank: pl.Scalar[pl.INT32], epoch_state: pl.Tensor,
    begin: pl.constexpr, end: pl.constexpr, tp: pl.constexpr, slot: pl.Scalar[pl.INDEX],
    stride: pl.Scalar[pl.INDEX], lag: pl.Scalar[pl.INDEX],
    epoch_offset: pl.Scalar[pl.INDEX] = 0, prerequisite: pl.Scalar[pl.TASK_ID] = None,
):
    """Register one group of remote conditions using compact peer indices."""
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="defer_peer_group",
               deps=[prerequisite], no_dep_args=[signal]) as ready:
        epoch = pl.cast(pl.read(epoch_state, [0]) + epoch_offset, pl.INT32)
        expected = epoch - lag
        base = (epoch - 1) % LANES * stride + slot
        if expected > 0:
            for link in pl.range(begin, end):
                if link < tp - 1:
                    peer = link + pl.cast(link >= rank, pl.INT32)
                    pld.system.defer_wait(signal, [base + peer, 0], expected, cmp=pld.WaitCmp.Ge)
    return ready


@pl.jit.inline(auto_scope=False)
def wait_peer_groups_after(
    signal: pld.DistributedTensor, rank: pl.Scalar[pl.INT32], epoch_state: pl.Tensor,
    tp: pl.constexpr, slot: pl.Scalar[pl.INDEX],
    stride: pl.Scalar[pl.INDEX], lag: pl.Scalar[pl.INDEX],
    epoch_offset: pl.Scalar[pl.INDEX], prerequisite: pl.Scalar[pl.TASK_ID],
    peers_per_wait: pl.constexpr,
):
    low = pl.system.task_invalid()
    high = pl.system.task_invalid()
    if tp > 1:
        low = defer_peer_group(signal, rank, epoch_state, 0, peers_per_wait, tp, slot, stride, lag,
                               epoch_offset, prerequisite)
    if tp > peers_per_wait + 1:
        high = defer_peer_group(signal, rank, epoch_state, peers_per_wait, 7, tp, slot, stride, lag,
                                epoch_offset, prerequisite)
    return low, high


@pl.jit.inline(auto_scope=False)
def wait_peers_after(
    signal: pld.DistributedTensor, rank: pl.Scalar[pl.INT32], epoch_state: pl.Tensor,
    tp: pl.constexpr, slot: pl.Scalar[pl.INDEX],
    stride: pl.Scalar[pl.INDEX], lag: pl.Scalar[pl.INDEX],
    epoch_offset: pl.Scalar[pl.INDEX] = 0, prerequisite: pl.Scalar[pl.TASK_ID] = None,
):
    return wait_peer_groups_after(signal, rank, epoch_state, tp, slot, stride, lag, epoch_offset, prerequisite, 4)


@pl.jit.inline(auto_scope=False)
def wait_collective_after(
    signal: pld.DistributedTensor, rank: pl.Scalar[pl.INT32], epoch_state: pl.Tensor,
    tp: pl.constexpr, slot: pl.Scalar[pl.INDEX],
    epoch_offset: pl.Scalar[pl.INDEX], sent: pl.Scalar[pl.TASK_ID],
):
    return wait_peer_groups_after(signal, rank, epoch_state, tp, slot, 3 * tp, 0, epoch_offset, sent, PEERS_PER_WAIT)


@pl.jit.inline(auto_scope=False)
def wait_peers(
    signal: pld.DistributedTensor, rank: pl.Scalar[pl.INT32], epoch_state: pl.Tensor,
    tp: pl.constexpr, slot: pl.Scalar[pl.INDEX], stride: pl.Scalar[pl.INDEX],
    lag: pl.Scalar[pl.INDEX], epoch_offset: pl.Scalar[pl.INDEX],
):
    start = pl.system.task_invalid()
    return wait_peers_after(signal, rank, epoch_state, tp, slot, stride, lag, epoch_offset, start)


@pl.jit.inline(auto_scope=False)
def wait_reuse_after(
    signal: pld.DistributedTensor, rank: pl.Scalar[pl.INT32], epoch_state: pl.Tensor,
    tp: pl.constexpr, ack_slot: pl.Scalar[pl.INDEX], stride: pl.Scalar[pl.INDEX],
    epoch_offset: pl.Scalar[pl.INDEX], prerequisite: pl.Scalar[pl.TASK_ID],
):
    reusable = pl.system.task_invalid()
    if tp > 1:
        low, high = wait_peers_after(signal, rank, epoch_state, tp, ack_slot, stride, LANES, epoch_offset, prerequisite)
        reusable = pl.system.task_dummy(deps=[low, high])
    return reusable


@pl.jit.inline(auto_scope=False)
def release_lane(
    signal: pld.DistributedTensor, rank: pl.Scalar[pl.INT32], epoch_state: pl.Tensor,
    tp: pl.constexpr, ack_slot: pl.Scalar[pl.INDEX], stride: pl.Scalar[pl.INDEX], consumed: pl.Scalar[pl.TASK_ID],
    epoch_offset: pl.Scalar[pl.INDEX] = 0,
):
    """Acknowledge after this rank's last scoped reader has completed."""
    completion = consumed
    if tp > 1:
        with pl.spmd(pl.max(1, tp - 1), name_hint="release_lane", deps=[consumed]) as released:
            link = pl.tile.get_block_idx()
            peer = link + pl.cast(link >= rank, pl.INT32)
            epoch = pl.cast(pl.read(epoch_state, [0]) + epoch_offset, pl.INT32)
            base = (epoch - 1) % LANES * stride + ack_slot
            pld.system.notify(signal, peer, [base + rank, 0], epoch, op=pld.NotifyOp.Set)
        completion = released
    return completion


@pl.jit.inline(auto_scope=False)
def allgather_publish(
    local: pl.Tensor, inbox: pld.DistributedTensor, signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], epoch_state: pl.Tensor, tp: pl.constexpr,
    rows: pl.constexpr, width: pl.constexpr, chunk: pl.constexpr,
    ready: pl.Scalar[pl.TASK_ID],
    data_slot: pl.Scalar[pl.INDEX], signal_slot: pl.Scalar[pl.INDEX],
    data_stride: pl.Scalar[pl.INDEX], signal_stride: pl.Scalar[pl.INDEX],
    reusable: pl.Scalar[pl.TASK_ID],
    epoch_offset: pl.Scalar[pl.INDEX] = 0,
):
    """Send a source slot to all remote receivers in one SPMD dispatch."""
    sent = ready
    if tp > 1:
        with pl.spmd(pl.max(1, tp - 1), name_hint="ag_put", deps=[ready, reusable], allow_early_resolve=True) as published:
            link = pl.tile.get_block_idx()
            peer = link + pl.cast(link >= rank, pl.INT32)
            epoch = pl.cast(pl.read(epoch_state, [0]) + epoch_offset, pl.INT32)
            lane = (epoch - 1) % LANES
            data_row = (lane * data_stride + data_slot + rank) * rows
            sig_row = lane * signal_stride + signal_slot + rank
            pld.tensor.put(inbox, peer, local, [data_row, 0], [0, 0], [rows, width],
                           chunk_rows=rows, chunk_cols=chunk, pipeline=True)
            pld.system.notify(signal, peer, [sig_row, 0], epoch, op=pld.NotifyOp.Set)
        sent = published
    return sent


@pl.jit.inline(auto_scope=False)
def wait_band_after(
    signal: pld.DistributedTensor, owner: pl.Scalar[pl.INT32], epoch_state: pl.Tensor,
    slot: pl.Scalar[pl.INDEX], stride: pl.Scalar[pl.INDEX],
    epoch_offset: pl.Scalar[pl.INDEX], prerequisite: pl.Scalar[pl.TASK_ID],
):
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="defer_ag_band",
               deps=[prerequisite], no_dep_args=[signal]) as ready:
        epoch = pl.cast(pl.read(epoch_state, [0]) + epoch_offset, pl.INT32)
        base = (epoch - 1) % LANES * stride + slot
        pld.system.defer_wait(signal, [base + owner, 0], epoch, cmp=pld.WaitCmp.Ge)
    return ready


@pl.jit.inline(auto_scope=False)
def wait_band(
    signal: pld.DistributedTensor, owner: pl.Scalar[pl.INT32], epoch_state: pl.Tensor,
    slot: pl.Scalar[pl.INDEX], stride: pl.Scalar[pl.INDEX], epoch_offset: pl.Scalar[pl.INDEX],
):
    start = pl.system.task_invalid()
    return wait_band_after(signal, owner, epoch_state, slot, stride, epoch_offset, start)


@pl.jit.inline(auto_scope=False)
def send_partials(
    local: pl.Tensor, rs: pld.DistributedTensor, signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], epoch_state: pl.Tensor, local_row: pl.Scalar[pl.INDEX],
    tp: pl.constexpr, rows: pl.constexpr, width: pl.constexpr, mode: pl.constexpr,
    produced: pl.Scalar[pl.TASK_ID], epoch_offset: pl.Scalar[pl.INDEX],
):
    """Publish a synchronous contribution after this rank's preceding consumer."""
    # Every consumer observes all ranks' publications. Before any rank can
    # publish e, all ranks have published e-1, which follows their read of e-2.
    sent = produced
    if tp > 1:
        with pl.spmd(tp - 1, name_hint="collective_put", deps=[produced], allow_early_resolve=True) as published:
            link = pl.tile.get_block_idx()
            peer = link + pl.cast(link >= rank, pl.INT32)
            epoch = pl.cast(pl.read(epoch_state, [0]) + epoch_offset, pl.INT32)
            lane = (epoch - 1) % LANES
            inbox_row = (lane * tp + rank) * rows
            if mode == "mesh":
                pld.tensor.put(rs, peer, local, [inbox_row, 0], [local_row, 0],
                               [rows, tp * width], chunk_rows=rows, chunk_cols=MESH_COPY_TILE, pipeline=True)
            else:
                pld.tensor.put(rs, peer, local, [inbox_row, 0], [local_row, peer * width],
                               [rows, width], chunk_rows=rows, chunk_cols=BAND_COPY_TILE, pipeline=True)
            pld.system.notify(signal, peer, [lane * 3 * tp + rank, 0], epoch, op=pld.NotifyOp.Set)
        sent = published
    return sent


@pl.jit.inline(auto_scope=False)
def sum_rank_tile(
    local: pl.Tensor, rs: pld.DistributedTensor, rank: pl.Scalar[pl.INT32],
    row: pl.Scalar[pl.INDEX], col: pl.Scalar[pl.INDEX], local_row: pl.Scalar[pl.INDEX],
    local_col: pl.Scalar[pl.INDEX], lane: pl.Scalar[pl.INDEX], tp: pl.constexpr, rows: pl.constexpr,
):
    """Accumulate the rank contributions in ascending physical rank order."""
    own = pl.load(local, [local_row + row, local_col], [1, COPY_TILE])
    acc = own
    if tp > 1:
        base = lane * tp * rows + row
        if rank != 0:
            acc = pl.load(rs, [base, col], [1, COPY_TILE])
        for source in pl.range(1, tp):
            if source == rank:
                acc = pl.add(acc, own)
            else:
                contribution = pl.load(rs, [base + source * rows, col], [1, COPY_TILE])
                acc = pl.add(acc, contribution)
    return pl.cast(acc, pl.BF16, mode="rint")


@pl.jit.inline(auto_scope=False)
def reduce_scatter_allgather(
    local: pl.Tensor, rs: pld.DistributedTensor, ag: pld.DistributedTensor, signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], epoch_state: pl.Tensor, local_row: pl.Scalar[pl.INDEX],
    tp: pl.constexpr, rows: pl.constexpr, width: pl.constexpr,
    sent: pl.Scalar[pl.TASK_ID], epoch_offset: pl.Scalar[pl.INDEX],
):
    """Reduce this rank's band and return readiness for all gathered bands."""
    low, high = wait_collective_after(signal, rank, epoch_state, tp, 0, epoch_offset, sent)
    reduced = pl.create_tensor([rows, width], dtype=pl.BF16)
    tiles = width // COPY_TILE
    workers = pl.min(rows * tiles, 2 * pl.system.available_cluster_count())
    with pl.spmd(workers, name_hint="rs_reduce", deps=[sent, low, high], allow_early_resolve=True) as ready:
        epoch = pl.cast(pl.read(epoch_state, [0]) + epoch_offset, pl.INT32)
        lane = (epoch - 1) % LANES
        for block in pl.range(pl.tile.get_block_idx(), rows * tiles, workers):
            row = block // tiles
            col = block % tiles * COPY_TILE
            value = sum_rank_tile(local, rs, rank, row, col, local_row, rank * width + col, lane, tp, rows)
            pl.store(value, [row, col], reduced)
    no_reuse_wait = pl.system.task_invalid()
    gathered = allgather_publish(reduced, ag, signal, rank, epoch_state, tp, rows, width, BAND_COPY_TILE,
                                 ready, 0, tp, tp, 3 * tp, no_reuse_wait, epoch_offset)
    low_ag, high_ag = wait_collective_after(signal, rank, epoch_state, tp, tp, epoch_offset, gathered)
    return reduced, gathered, low_ag, high_ag


@pl.jit.inline(auto_scope=False)
def gathered_tile(
    reduced: pl.Tensor, ag: pld.DistributedTensor, rank: pl.Scalar[pl.INT32],
    row: pl.Scalar[pl.INDEX], col: pl.Scalar[pl.INDEX], lane: pl.Scalar[pl.INDEX],
    tp: pl.constexpr, rows: pl.constexpr, width: pl.constexpr,
):
    owner = col // width
    band_col = col % width
    value = pl.load(reduced, [row, band_col], [1, COPY_TILE])
    if tp > 1:
        if owner != rank:
            value = pl.load(ag, [(lane * tp + owner) * rows + row, band_col], [1, COPY_TILE])
    return value


@pl.jit.inline(auto_scope=False)
def publish_argmax(
    scores: pl.Tensor, ids: pl.Tensor, inbox: pld.DistributedTensor, signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], epoch_state: pl.Tensor,
    tp: pl.constexpr, rows: pl.constexpr, ready: pl.Scalar[pl.TASK_ID],
    epoch_offset: pl.Scalar[pl.INDEX] = 0,
):
    """Publish aligned score/ID pairs to remote ranks."""
    reusable = wait_reuse_after(signal, rank, epoch_state, tp, tp, 2 * tp, epoch_offset, ready)
    sent = ready
    if tp > 1:
        with pl.spmd(pl.max(1, tp - 1), name_hint="argmax_publish", deps=[ready, reusable], allow_early_resolve=True) as published:
            link = pl.tile.get_block_idx()
            peer = link + pl.cast(link >= rank, pl.INT32)
            epoch = pl.cast(pl.read(epoch_state, [0]) + epoch_offset, pl.INT32)
            lane = (epoch - 1) % LANES
            base = lane * tp * 2
            wire = pl.tile.full([1, 16], dtype=pl.INT32, value=0)
            score_bits = pl.reinterpret_view(scores, pl.INT32)
            for row in pl.range(rows):
                pl.write(wire, [0, row * 2], pl.read(score_bits, [row, 0]))
                pl.write(wire, [0, row * 2 + 1], pl.read(ids, [row, 0]))
            pld.tile.remote_store(wire, target=inbox, peer=peer, offsets=[lane * tp + rank, 0])
            pld.system.notify(signal, peer, [base + rank, 0], epoch, op=pld.NotifyOp.Set)
        sent = published
    return sent


@pl.jit.inline(auto_scope=False)
def reduce_argmax(
    scores: pl.Tensor, ids: pl.Tensor, inbox: pld.DistributedTensor, signal: pld.DistributedTensor,
    out: pl.Tensor, rank: pl.Scalar[pl.INT32], epoch_state: pl.Tensor,
    tp: pl.constexpr, rows: pl.constexpr, ready: pl.Scalar[pl.TASK_ID],
    epoch_offset: pl.Scalar[pl.INDEX] = 0,
):
    """Merge remote pairs and the local winner with lowest-global-ID tie breaking."""
    low, high = wait_peers_after(signal, rank, epoch_state, tp, 0, 2 * tp, 0, epoch_offset, ready)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="argmax_merge", deps=[ready, low, high]) as consumed:
        epoch = pl.cast(pl.read(epoch_state, [0]) + epoch_offset, pl.INT32)
        lane = (epoch - 1) % LANES
        for row in pl.range(rows):
            score = pl.read(scores, [row, 0])
            token = pl.read(ids, [row, 0])
            for link in pl.range(tp - 1):
                peer = link + pl.cast(link >= rank, pl.INT32)
                wire = pl.load(inbox, [lane * tp + peer, 0], [1, 16])
                score_view = pl.reinterpret_view(wire, pl.FP32)
                new_score = pl.read(score_view, [0, row * 2])
                new_token = pl.read(wire, [0, row * 2 + 1])
                if new_score > score or (new_score == score and new_token < token):
                    score = new_score
                    token = new_token
            pl.write(out, [row, 0], token)
    release_lane(signal, rank, epoch_state, tp, tp, 2 * tp, consumed, epoch_offset)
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
    x: pl.Tensor, epochs_state: pl.Tensor, out: pl.Out[pl.Tensor],
    rs: pld.DistributedTensor, ag: pld.DistributedTensor, signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], tp: pl.constexpr, rows: pl.constexpr, width: pl.constexpr,
    comm_mode: pl.constexpr, epochs: pl.constexpr,
):
    previous = pl.system.task_invalid()
    flat_x = pl.reshape(x, [epochs * rows, D])
    flat_out = pl.reshape(out, [epochs * rows, D])
    tiles = D // COPY_TILE
    workers = pl.min(rows * tiles, 2 * pl.system.available_cluster_count())
    for step in pl.range(epochs):
        epoch_state = epochs_state[step]
        sent = send_partials(flat_x, rs, signal, rank, epoch_state, step * rows, tp, rows, width, comm_mode,
                             previous, 0)
        received = sent
        if comm_mode == "mesh":
            low, high = wait_collective_after(signal, rank, epoch_state, tp, 0, 0, sent)
            with pl.spmd(workers, name_hint="mesh_reduce", deps=[sent, low, high]) as consumed:
                lane = (pl.read(epoch_state, [0]) - 1) % LANES
                for item in pl.range(pl.tile.get_block_idx(), rows * tiles, workers):
                    row = item // tiles
                    col = item % tiles * COPY_TILE
                    value = sum_rank_tile(flat_x, rs, rank, row, col, step * rows, col, lane, tp, rows)
                    pl.store(value, [step * rows + row, col], flat_out)
            received = consumed
        else:
            reduced, gathered, low_ag, high_ag = reduce_scatter_allgather(
                flat_x, rs, ag, signal, rank, epoch_state, step * rows, tp, rows, width, sent, 0)
            with pl.spmd(workers, name_hint="ag_read", deps=[gathered, low_ag, high_ag, previous]) as combined:
                lane = (pl.read(epoch_state, [0]) - 1) % LANES
                for item in pl.range(pl.tile.get_block_idx(), rows * tiles, workers):
                    row = item // tiles
                    col = item % tiles * COPY_TILE
                    value = gathered_tile(reduced, ag, rank, row, col, lane, tp, rows, width)
                    pl.store(value, [step * rows + row, col], flat_out)
            received = combined
        previous = received
    return out


@pl.jit.host
def collective_entry(
    x: pl.Tensor, epochs_state: pl.Tensor, out: pl.Out[pl.Tensor],
    tp: pl.constexpr, rows: pl.constexpr, width: pl.constexpr, epochs: pl.constexpr, comm_mode: pl.constexpr,
):
    """Exercise four sequential publications across both physical lanes."""
    rs_rows = LANES * tp * rows
    rs_width = width
    if comm_mode == "mesh":
        rs_width = D
    ag_rows = LANES * tp * rows
    sig_rows = LANES * 3 * tp
    rs_handle = pld.alloc_window_buffer([rs_rows, rs_width], dtype=pl.FP32)
    ag_handle = pld.alloc_window_buffer([ag_rows, width], dtype=pl.BF16)
    sig_handle = pld.alloc_window_buffer([sig_rows, SIGNAL_WORDS], dtype=pl.INT32)
    for rank in pl.range(pld.world_size()):
        rs = pld.window(rs_handle, [rs_rows, rs_width], dtype=pl.FP32)
        ag = pld.window(ag_handle, [ag_rows, width], dtype=pl.BF16)
        signal = pld.window(sig_handle, [sig_rows, SIGNAL_WORDS], dtype=pl.INT32)
        _reduce_rank(x[rank], epochs_state[rank], out[rank], rs, ag, signal, rank, tp, rows, width, comm_mode, epochs, device=rank)
    return out


def build(g):
    return [
        TensorSpec("x", [g.tp, 4, g.rows, D], torch.float32),
        TensorSpec("epochs_state", [g.tp, 4, 1], torch.int32,
                   init_value=lambda shape: torch.arange(1, 5, dtype=torch.int32).reshape(1, 4, 1).expand(shape)),
        TensorSpec("out", [g.tp, 4, g.rows, D], torch.bfloat16),
        ScalarSpec("tp", torch.int32, g.tp),
        ScalarSpec("rows", torch.int32, g.rows),
        ScalarSpec("width", torch.int32, g.local_d),
        ScalarSpec("epochs", torch.int32, 4),
    ]


def golden_bands(partial, comm_mode):
    tp, rows, dim = partial.shape
    width = dim // tp
    bands = partial.reshape(tp, rows, tp, width).permute(2, 0, 1, 3)
    if comm_mode == "mesh":
        inboxes = bands.unsqueeze(0).repeat(tp, 1, 1, 1, 1)
        return torch.stack([torch.cat([rank_sum(b).bfloat16() for b in inbox], -1) for inbox in inboxes])
    owners = torch.stack([rank_sum(b).bfloat16() for b in bands])
    return owners.transpose(0, 1).reshape(rows, dim).expand(tp, -1, -1)


def check(g):
    rng = torch.Generator().manual_seed(8)
    partial = torch.randn(g.tp, 4, g.rows, D, generator=rng)
    if g.tp == 8:
        partial[0].fill_(1e8)
        partial[2].fill_(-1e8)
    for step in range(4):
        values = partial[:, step]
        expected = rank_sum(values).bfloat16().expand(g.tp, -1, -1)
        for mode in COMM_MODES:
            torch.testing.assert_close(golden_bands(values, mode), expected, rtol=0, atol=0)
    vocab = VOCAB // g.tp
    scores = torch.full((g.tp, g.rows), 2.0)
    ids = torch.arange(g.tp).unsqueeze(1).expand_as(scores).int() * vocab + vocab - 1
    torch.testing.assert_close(golden_argmax(scores, ids), ids[0])


if __name__ == "__main__":
    validate(collective_entry, build, check, distributed=True, comm_modes=COMM_MODES)
