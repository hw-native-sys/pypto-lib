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


LANES = 2
COMM_MODES = ("rsag", "mesh")


@pl.jit.inline(auto_scope=False)
def publish_band(
    band: pl.Tensor, inbox: pld.DistributedTensor, signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], owner: pl.Scalar[pl.INT32], epoch_state: pl.Tensor,
    signal_slot: pl.Scalar[pl.INDEX],
    tp: pl.constexpr, rows: pl.constexpr, width: pl.constexpr,
    ready: pl.Scalar[pl.TASK_ID], reusable: pl.Scalar[pl.TASK_ID],
    epoch_offset: pl.Scalar[pl.INDEX] = 0,
):
    """Publish one FP32 contribution to a remote reduce owner."""
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="rs_put", deps=[ready, reusable],
               allow_early_resolve=True, no_dep_args=[inbox, signal]) as sent:
        epoch = pl.cast(pl.read(epoch_state, [0]) + epoch_offset, pl.INT32)
        lane = (epoch - 1) % LANES
        data_row = (lane * tp + rank) * rows
        sig_row = lane * tp * (tp + 2) + signal_slot + rank
        pld.tensor.put(inbox, owner, band, [data_row, 0], [0, 0], [rows, width],
                       chunk_rows=rows, chunk_cols=COPY_TILE, pipeline=True)
        pld.system.notify(signal, owner, [sig_row, 0], epoch, op=pld.NotifyOp.Set)
    return sent


@pl.jit.inline(auto_scope=False)
def defer_peer_group(
    signal: pld.DistributedTensor, rank: pl.Scalar[pl.INT32], epoch_state: pl.Tensor,
    begin: pl.constexpr, end: pl.constexpr, tp: pl.constexpr, slot: pl.Scalar[pl.INDEX],
    stride: pl.Scalar[pl.INDEX], lag: pl.Scalar[pl.INDEX],
    epoch_offset: pl.Scalar[pl.INDEX] = 0, prerequisite: pl.Scalar[pl.TASK_ID] = None,
):
    """Register up to four remote conditions using compact peer indices."""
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
def wait_peers_after(
    signal: pld.DistributedTensor, rank: pl.Scalar[pl.INT32], epoch_state: pl.Tensor,
    tp: pl.constexpr, slot: pl.Scalar[pl.INDEX],
    stride: pl.Scalar[pl.INDEX], lag: pl.Scalar[pl.INDEX],
    epoch_offset: pl.Scalar[pl.INDEX] = 0, prerequisite: pl.Scalar[pl.TASK_ID] = None,
):
    low = pl.system.task_invalid()
    high = pl.system.task_invalid()
    if tp > 1:
        low = defer_peer_group(signal, rank, epoch_state, 0, PEERS_PER_WAIT, tp, slot, stride, lag, epoch_offset, prerequisite)
    if tp > PEERS_PER_WAIT + 1:
        high = defer_peer_group(signal, rank, epoch_state, PEERS_PER_WAIT, 7, tp, slot, stride, lag, epoch_offset, prerequisite)
    return low, high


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
def reduce_owner(
    local: pl.Tensor, inbox: pld.DistributedTensor, signal: pld.DistributedTensor, reduced: pl.Tensor,
    rank: pl.Scalar[pl.INT32], epoch_state: pl.Tensor,
    data_slot: pl.Scalar[pl.INDEX], signal_slot: pl.Scalar[pl.INDEX], data_stride: pl.Scalar[pl.INDEX],
    tp: pl.constexpr, rows: pl.constexpr, width: pl.constexpr, local_ready: pl.Scalar[pl.TASK_ID],
    epoch_offset: pl.Scalar[pl.INDEX] = 0, prerequisite: pl.Scalar[pl.TASK_ID] = None,
):
    """Sum FP32 in physical rank order and round to BF16 once."""
    low, high = wait_peers_after(signal, rank, epoch_state, tp, signal_slot, tp * (tp + 2), 0, epoch_offset, prerequisite)
    workers = pl.min(width // COPY_TILE, 2 * pl.system.available_cluster_count())
    with pl.spmd(workers, name_hint="rs_reduce", deps=[local_ready, low, high], allow_early_resolve=True) as ready:
        epoch = pl.cast(pl.read(epoch_state, [0]) + epoch_offset, pl.INT32)
        data_base = (epoch - 1) % LANES * data_stride + data_slot
        for block in pl.range(pl.tile.get_block_idx(), width // COPY_TILE, workers):
            col = block * COPY_TILE
            if rank == 0:
                acc = pl.load(local, [0, col], [rows, COPY_TILE])
            else:
                acc = pl.load(inbox, [data_base * rows, col], [rows, COPY_TILE])
            for source in pl.range(1, tp):
                if source == rank:
                    contribution = pl.load(local, [0, col], [rows, COPY_TILE])
                else:
                    contribution = pl.load(inbox, [(data_base + source) * rows, col], [rows, COPY_TILE])
                acc = pl.add(acc, contribution)
            pl.store(pl.cast(acc, pl.BF16, mode="rint"), [0, col], reduced)
    return reduced, ready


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
def mesh_band(
    local: pl.Tensor, inbox: pld.DistributedTensor, signal: pld.DistributedTensor, reduced: pl.Tensor,
    rank: pl.Scalar[pl.INT32], epoch_state: pl.Tensor, owner: pl.Scalar[pl.INDEX],
    tp: pl.constexpr, rows: pl.constexpr, width: pl.constexpr,
    ready: pl.Scalar[pl.TASK_ID], reusable: pl.Scalar[pl.TASK_ID],
    epoch_offset: pl.Scalar[pl.INDEX] = 0,
):
    signal_stride = tp * (tp + 2)
    slot = owner * tp
    sent = allgather_publish(local, inbox, signal, rank, epoch_state, tp, rows, width, COPY_TILE,
                      ready, slot, slot, tp * tp, signal_stride, reusable, epoch_offset)
    return reduce_owner(local, inbox, signal, reduced, rank, epoch_state, slot, slot, tp * tp,
                        tp, rows, width, ready, epoch_offset, sent)


@pl.jit.inline(auto_scope=False)
def rsag_band(
    local: pl.Tensor, rs: pld.DistributedTensor, signal: pld.DistributedTensor,
    reduced: pl.Tensor, ag: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], epoch_state: pl.Tensor,
    tp: pl.constexpr, rows: pl.constexpr, width: pl.constexpr,
    ready: pl.Scalar[pl.TASK_ID], reusable: pl.Scalar[pl.TASK_ID],
    epoch_offset: pl.Scalar[pl.INDEX] = 0, prerequisite: pl.Scalar[pl.TASK_ID] = None,
):
    reduced, ready = reduce_owner(local, rs, signal, reduced, rank, epoch_state, 0, rank * tp, tp,
                                  tp, rows, width, ready, epoch_offset, prerequisite)
    sent = allgather_publish(reduced, ag, signal, rank, epoch_state, tp, rows, width, COPY_TILE,
                      ready, 0, tp * tp, tp, tp * (tp + 2), reusable, epoch_offset)
    return reduced, ready, sent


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
    flat_x = pl.reshape(x, [epochs * rows, tp * width])
    flat_out = pl.reshape(out, [epochs * rows, tp * width])
    for step in pl.range(epochs):
        epoch_state = epochs_state[step]
        bands = pl.create_tensor([tp * rows, width], dtype=pl.FP32)
        with pl.spmd(tp, name_hint="pack_collective_bands", deps=[previous]) as packed:
            band = pl.tile.get_block_idx()
            for col in pl.range(0, width, COPY_TILE):
                source = pl.load(flat_x, [step * rows, band * width + col], [rows, COPY_TILE])
                pl.store(source, [band * rows, col], bands)
        stride = tp * (tp + 2)
        ack_slot = tp * (tp + 1)
        reusable = wait_reuse_after(signal, rank, epoch_state, tp, ack_slot, stride, 0, packed)
        consumed = pl.system.task_invalid()
        if comm_mode == "mesh":
            for owner in pl.range(tp):
                col = owner * width
                local = bands[owner * rows : (owner + 1) * rows, :]
                reduced = pl.create_tensor([rows, width], dtype=pl.BF16)
                reduced, ready = mesh_band(local, rs, signal, reduced, rank, epoch_state, owner,
                                           tp, rows, width, packed, reusable, 0)
                with pl.at(level=pl.Level.CORE_GROUP, name_hint="mesh_read", deps=[ready, consumed]) as read:
                    for c in pl.range(0, width, COPY_TILE):
                        out[step, 0:rows, col + c : col + c + COPY_TILE] = reduced[0:rows, c : c + COPY_TILE]
                consumed = read
        else:
            outbound = pl.system.task_invalid()
            for offset in pl.range(1, tp):
                owner = pl.cast((rank + offset) % tp, pl.INT32)
                part = bands[owner * rows : (owner + 1) * rows, :]
                sent = publish_band(part, rs, signal, rank, owner, epoch_state, owner * tp,
                                    tp, rows, width, packed, reusable, 0)
                outbound = pl.system.task_dummy(deps=[outbound, sent])
            local = bands[rank * rows : (rank + 1) * rows, :]
            reduced = pl.create_tensor([rows, width], dtype=pl.BF16)
            reduced, ready, gathered = rsag_band(local, rs, signal, reduced, ag, rank, epoch_state, tp, rows, width, packed, reusable, 0, outbound)
            for owner in pl.range(tp):
                col = owner * width
                if tp == 1 or owner == rank:
                    with pl.at(level=pl.Level.CORE_GROUP, name_hint="ag_local_read", deps=[ready, consumed]) as read:
                        for c in pl.range(0, width, COPY_TILE):
                            out[step, 0:rows, col + c : col + c + COPY_TILE] = reduced[0:rows, c : c + COPY_TILE]
                    consumed = read
                else:
                    received = wait_band_after(signal, owner, epoch_state, tp * tp, stride, 0, gathered)
                    with pl.at(level=pl.Level.CORE_GROUP, name_hint="ag_remote_read", deps=[received, consumed]) as read:
                        epoch = pl.read(epoch_state, [0])
                        src_row = ((epoch - 1) % LANES * tp + owner) * rows
                        for c in pl.range(0, width, COPY_TILE):
                            data = pl.load(ag, [src_row, c], [rows, COPY_TILE])
                            pl.store(data, [step * rows, col + c], flat_out)
                    consumed = read
        previous = release_lane(signal, rank, epoch_state, tp, ack_slot, stride, consumed, 0)
    return out


@pl.jit.host
def collective_entry(
    x: pl.Tensor, epochs_state: pl.Tensor, out: pl.Out[pl.Tensor],
    tp: pl.constexpr, rows: pl.constexpr, width: pl.constexpr, epochs: pl.constexpr, comm_mode: pl.constexpr,
):
    """Exercise both physical lanes and their receiver-release handshake."""
    rs_rows = LANES * tp * rows
    if comm_mode == "mesh":
        rs_rows = LANES * tp * tp * rows
    ag_rows = LANES * tp * rows
    sig_rows = LANES * tp * (tp + 2)
    rs_handle = pld.alloc_window_buffer([rs_rows, width], dtype=pl.FP32)
    ag_handle = pld.alloc_window_buffer([ag_rows, width], dtype=pl.BF16)
    sig_handle = pld.alloc_window_buffer([sig_rows, SIGNAL_WORDS], dtype=pl.INT32)
    for rank in pl.range(pld.world_size()):
        rs = pld.window(rs_handle, [rs_rows, width], dtype=pl.FP32)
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
    released = torch.zeros(LANES, g.tp, dtype=torch.int32)
    for epoch in range(1, 5):
        lane = (epoch - 1) % LANES
        peers = ~torch.eye(g.tp, dtype=torch.bool)
        if epoch > LANES:
            grant = released[lane].expand(g.tp, -1)
            delayed = grant.clone()
            delayed[:, -1] = 0
            if g.tp > 1:
                assert not (delayed[peers] >= epoch - LANES).all()
            assert (grant[peers] >= epoch - LANES).all()
        values = partial[:, epoch - 1]
        expected = rank_sum(values).bfloat16().expand(g.tp, -1, -1)
        for mode in COMM_MODES:
            torch.testing.assert_close(golden_bands(values, mode), expected, rtol=0, atol=0)
        released[lane].fill_(epoch)
    assert released.tolist() == [[3] * g.tp, [4] * g.tp]
    vocab = VOCAB // g.tp
    scores = torch.full((g.tp, g.rows), 2.0)
    ids = torch.arange(g.tp).unsqueeze(1).expand_as(scores).int() * vocab + vocab - 1
    torch.testing.assert_close(golden_argmax(scores, ids), ids[0])


if __name__ == "__main__":
    validate(collective_entry, build, check, distributed=True, comm_modes=COMM_MODES)
