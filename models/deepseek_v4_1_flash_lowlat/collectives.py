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
from pathlib import Path

import pypto.language as pl
import pypto.language.distributed as pld
import torch
from golden import ScalarSpec, TensorSpec
from pypto.runtime import pto_isa_include_dir

from models.deepseek_v4_1_flash_lowlat.config import D, VOCAB
from models.deepseek_v4_1_flash_lowlat.decode_shapes import MOE_EXPERT_GROUPS, SIGNAL_WORDS
from models.deepseek_v4_1_flash_lowlat.validation import validate

COPY_TILE = 128
MESH_COPY_TILE = int(os.environ.get("DSPARK_MESH_COPY_TILE", "1024"))
if MESH_COPY_TILE not in (1024, 2560):
    raise ValueError("DSPARK_MESH_COPY_TILE must be 1024 or 2560")
# The model's Mesh entry allocates the full-width carrier for all Mesh strategies.
MESH_STRATEGIES = ("mesh", "mesh_bf16", "hier2x4", "hier2x4_bf16")
MESH_STRATEGY = MESH_STRATEGIES.index(os.environ.get("DSPARK_MESH_STRATEGY", "mesh"))
MESH_PACKED = MESH_STRATEGY in (1, 3)
MESH_EARLY_DEFER = os.environ.get("DSPARK_MESH_EARLY_DEFER", "1") == "1"
MESH_DIRECT_BF16 = os.environ.get("DSPARK_MESH_DIRECT_BF16", "0") == "1"
if MESH_DIRECT_BF16 and MESH_STRATEGY != 1:
    raise ValueError("DSPARK_MESH_DIRECT_BF16 requires DSPARK_MESH_STRATEGY=mesh_bf16")
# The collective copies two BF16 values per FP32 storage word without conversion.
MESH_LOCAL_WORDS = D // 2 if MESH_DIRECT_BF16 else D
MESH_WIRE_WORDS = D // 2 if MESH_PACKED else D
MESH_GROUP_KIND = 4 if MESH_PACKED else 3
MESH_FINAL_KIND = MESH_STRATEGY + (1 if MESH_STRATEGY < 2 else 3)
BF16_COPY_TILE = 1280 if MESH_COPY_TILE == 1024 else D // 2
KERNELS = Path(__file__).parent / "kernels"
BAND_COPY_TILE = 640
PEERS_PER_WAIT = int(os.environ.get("DSPARK_PEERS_PER_WAIT", "4"))
if PEERS_PER_WAIT not in (4, 7):
    raise ValueError("DSPARK_PEERS_PER_WAIT must be 4 (stock runtime) or 7 (eight-slot runtime)")

LANES = 2
COMM_MODES = ("mesh", "rsag")
AUX_MESH_POLL = (os.environ.get("DSPARK_MESH_POLL", "0") == "1"
                 and MOE_EXPERT_GROUPS == 4 and MESH_STRATEGY == 0)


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


@pl.jit.extern(core_type="aiv", source=KERNELS / "comm_pack_bf16.cpp", include_dirs=(pto_isa_include_dir(),))
def _pack_wire(
    local: pl.Tensor, packed: pl.Out[pl.Tensor], local_row: pl.Scalar[pl.INT32], rows: pl.Scalar[pl.INDEX],
) -> pl.Tensor:
    return packed


@pl.jit.extern(core_type="aiv", source=KERNELS / "rs_reduce.cpp", include_dirs=(pto_isa_include_dir(),))
def _reduce_native(
    local: pl.Tensor, inbox: pld.DistributedTensor, epoch: pl.Tensor, output: pl.Out[pl.Tensor],
    rank: pl.Scalar[pl.INT32], tp: pl.Scalar[pl.INDEX], rows: pl.Scalar[pl.INDEX],
    width: pl.Scalar[pl.INDEX], local_row: pl.Scalar[pl.INT32], out_row: pl.Scalar[pl.INT32],
    offset: pl.Scalar[pl.INT32], kind: pl.Scalar[pl.INDEX],
) -> pl.Tensor:
    return output


@pl.jit.inline(auto_scope=False)
def send_mesh_rows(
    local: pl.Tensor, inbox: pld.DistributedTensor, signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], epoch_state: pl.Tensor, tp: pl.constexpr, rows: pl.constexpr,
    shards: pl.constexpr, words: pl.constexpr,
    produced: pl.Scalar[pl.TASK_ID], epoch_offset: pl.Scalar[pl.INDEX],
):
    """Publish one epoch in each row shard's signal slot after its payload is visible."""
    jobs = (tp - 1) * shards
    workers = pl.min(jobs, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="collective_put", deps=[produced], allow_early_resolve=True) as published:
        epoch = pl.cast(pl.read(epoch_state, [0]) + epoch_offset, pl.INT32)
        lane = (epoch - 1) % LANES
        for job in pl.range(pl.tile.get_block_idx(), jobs, workers):
            link = job // shards
            peer = link + pl.cast(link >= rank, pl.INT32)
            shard = job % shards
            begin = shard * rows // shards
            end = (shard + 1) * rows // shards
            inbox_row = (lane * tp + rank) * rows + begin
            pld.tensor.put(inbox, peer, local, [inbox_row, 0], [begin, 0],
                           [end - begin, words], chunk_rows=1, chunk_cols=words, pipeline=True)
            pld.system.notify(signal, peer, [lane * 3 * tp + shard * tp + rank, 0], epoch,
                              op=pld.NotifyOp.Set)
    return published


@pl.jit.extern(core_type="aiv", source=KERNELS / "mesh_send_rows.cpp",
               include_dirs=(pto_isa_include_dir(),))
def _send_mesh_rows(
    local: pl.Tensor, inbox: pld.DistributedTensor, signal: pld.DistributedTensor, epoch: pl.Tensor,
    rank: pl.Scalar[pl.INT32], tp: pl.Scalar[pl.INDEX], rows: pl.Scalar[pl.INDEX],
    shards: pl.Scalar[pl.INDEX], words: pl.Scalar[pl.INDEX], offset: pl.Scalar[pl.INT32],
    inbox_ctx: pl.Scalar[pl.UINT64], signal_ctx: pl.Scalar[pl.UINT64],
):
    pass


@pl.jit.inline(auto_scope=False)
def send_overlap_mesh_rows(
    local: pl.Tensor, inbox: pld.DistributedTensor, signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], epoch_state: pl.Tensor, tp: pl.constexpr, rows: pl.constexpr,
    shards: pl.constexpr, words: pl.constexpr,
    produced: pl.Scalar[pl.TASK_ID], epoch_offset: pl.Scalar[pl.INDEX],
    previous: pl.Scalar[pl.TASK_ID],
):
    # Only the peer copies of inbox and signal are written by the sender.
    # Keep its local window arguments read-only so the receiver can run concurrently.
    inbox_ctx = pld.system.get_comm_ctx(inbox)
    signal_ctx = pld.system.get_comm_ctx(signal)
    workers = pl.min((tp - 1) * shards, pl.system.available_aiv_count())
    step = pl.cast(epoch_offset, pl.INT32)
    with pl.spmd(workers, name_hint="collective_put", deps=[produced, previous],
                 allow_early_resolve=True) as published:
        _send_mesh_rows(local, inbox, signal, epoch_state, rank, tp, rows, shards, words,
                        step, inbox_ctx, signal_ctx)
    return published


@pl.jit.inline(auto_scope=False)
def send_partials(
    local: pl.Tensor, rs: pld.DistributedTensor, signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], epoch_state: pl.Tensor, local_row: pl.Scalar[pl.INDEX],
    tp: pl.constexpr, rows: pl.constexpr, width: pl.constexpr, mode: pl.constexpr,
    produced: pl.Scalar[pl.TASK_ID], epoch_offset: pl.Scalar[pl.INDEX],
):
    """Publish an epoch after this rank's preceding local consumer."""
    sent = produced
    if tp > 1:
        links = tp - 1
        if mode == "group":
            links = 3
        elif mode == "pair":
            links = 1
        with pl.spmd(links, name_hint="collective_put", deps=[produced], allow_early_resolve=True) as published:
            link = pl.tile.get_block_idx()
            peer = link + pl.cast(link >= rank, pl.INT32)
            slot = 0
            if mode == "group":
                peer = rank // 4 * 4 + link + pl.cast(link >= rank % 4, pl.INT32)
            elif mode == "pair":
                peer = (rank + 4) % 8
                slot = tp
            epoch = pl.cast(pl.read(epoch_state, [0]) + epoch_offset, pl.INT32)
            lane = (epoch - 1) % LANES
            inbox_row = (lane * tp + rank) * rows
            if mode == "rsag":
                pld.tensor.put(rs, peer, local, [inbox_row, 0], [local_row, peer * width],
                               [rows, width], chunk_rows=rows, chunk_cols=BAND_COPY_TILE, pipeline=True)
            elif MESH_PACKED:
                pld.tensor.put(rs, peer, local, [inbox_row, 0], [local_row, 0],
                               [rows, D // 2], chunk_rows=rows, chunk_cols=BF16_COPY_TILE, pipeline=True)
            else:
                pld.tensor.put(rs, peer, local, [inbox_row, 0], [local_row, 0],
                               [rows, D], chunk_rows=rows, chunk_cols=MESH_COPY_TILE, pipeline=True)
            pld.system.notify(signal, peer, [lane * 3 * tp + slot + rank, 0], epoch, op=pld.NotifyOp.Set)
        sent = published
    return sent


@pl.jit.inline(auto_scope=False)
def exchange_mesh(
    source: pl.Tensor, group: pl.Tensor, rs: pld.DistributedTensor, signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], epoch_state: pl.Tensor, source_row: pl.Scalar[pl.INDEX],
    tp: pl.constexpr, rows: pl.constexpr, width: pl.constexpr,
    ready: pl.Scalar[pl.TASK_ID], epoch_offset: pl.Scalar[pl.INDEX],
    entry_ready: pl.Scalar[pl.TASK_ID],
):
    if MESH_STRATEGY >= 2 and tp == 8:
        sent_group = send_partials(source, rs, signal, rank, epoch_state, source_row, tp, rows, width, "group",
                                   ready, epoch_offset)
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="defer_hier_group", deps=[sent_group],
                   no_dep_args=[signal]) as group_ready:
            epoch = pl.cast(pl.read(epoch_state, [0]) + epoch_offset, pl.INT32)
            base = (epoch - 1) % LANES * 3 * tp + rank // 4 * 4
            for link in pl.range(3):
                peer = link + pl.cast(link >= rank % 4, pl.INT32)
                pld.system.defer_wait(signal, [base + peer, 0], epoch, cmp=pld.WaitCmp.Ge)
        group_workers = pl.min(rows * (D // 256), 2 * pl.system.available_cluster_count())
        source_start = pl.cast(source_row, pl.INT32)
        step = pl.cast(epoch_offset, pl.INT32)
        with pl.spmd(group_workers, name_hint="hier_reduce", deps=[sent_group, group_ready],
                     allow_early_resolve=True) as group_reduced:
            _reduce_native(source, rs, epoch_state, group, rank, tp, rows, D, source_start, 0, step, MESH_GROUP_KIND)
        # The cross-group sender's slot was unused by the first hop.
        sent = send_partials(group, rs, signal, rank, epoch_state, 0, tp, rows, width, "pair",
                             group_reduced, epoch_offset)
        low = wait_band_after(signal, (rank + 4) % 8, epoch_state, tp, 3 * tp, epoch_offset, sent)
        high = pl.system.task_invalid()
    else:
        if MESH_EARLY_DEFER:
            # An old notification in this lane has a smaller epoch. The
            # previous local consumer gates reuse while the watch is armed.
            low, high = wait_collective_after(signal, rank, epoch_state, tp, 0, epoch_offset, entry_ready)
            sent = send_partials(source, rs, signal, rank, epoch_state, source_row, tp, rows, width, "mesh",
                                 ready, epoch_offset)
        else:
            sent = send_partials(source, rs, signal, rank, epoch_state, source_row, tp, rows, width, "mesh",
                                 ready, epoch_offset)
            low, high = wait_collective_after(signal, rank, epoch_state, tp, 0, epoch_offset, sent)
    return sent, low, high


@pl.jit.inline(auto_scope=False)
def mesh_publish(
    local: pl.Tensor, wire: pl.Tensor, group: pl.Tensor, rs: pld.DistributedTensor, signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], epoch_state: pl.Tensor, local_row: pl.Scalar[pl.INDEX],
    tp: pl.constexpr, rows: pl.constexpr, width: pl.constexpr,
    produced: pl.Scalar[pl.TASK_ID], epoch_offset: pl.Scalar[pl.INDEX],
    entry_ready: pl.Scalar[pl.TASK_ID],
):
    """Pack the BF16 wire variant before entering the alternating-lane exchange."""
    if MESH_PACKED:
        first_row = pl.cast(local_row, pl.INT32)
        pack_workers = pl.min(rows * (D // 512), 2 * pl.system.available_cluster_count())
        with pl.spmd(pack_workers, name_hint="mesh_pack", deps=[produced], allow_early_resolve=True) as packed_ready:
            _pack_wire(local, wire, first_row, rows)
        sent, low, high = exchange_mesh(
            wire, group, rs, signal, rank, epoch_state, 0, tp, rows, width, packed_ready, epoch_offset, entry_ready)
    else:
        sent, low, high = exchange_mesh(
            local, group, rs, signal, rank, epoch_state, local_row, tp, rows, width, produced, epoch_offset, entry_ready)
    return sent, low, high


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
    workers = pl.min(rows * (width // 32), 2 * pl.system.available_cluster_count())
    first_row = pl.cast(local_row, pl.INT32)
    step = pl.cast(epoch_offset, pl.INT32)
    with pl.spmd(workers, name_hint="rs_reduce", deps=[sent, low, high], allow_early_resolve=True) as ready:
        reduced = _reduce_native(local, rs, epoch_state, reduced, rank, tp, rows, width, first_row, 0, step, 0)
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


@pl.jit.extern(core_type="aiv", source=KERNELS / "argmax_mesh_publish.cpp", include_dirs=(pto_isa_include_dir(),))
def _argmax_peer_publish(
    scores: pl.Tensor, ids: pl.Tensor, inbox: pld.DistributedTensor, signal: pld.DistributedTensor,
    epoch: pl.Tensor, rank: pl.Scalar[pl.INT32], tp: pl.Scalar[pl.INDEX], rows: pl.Scalar[pl.INDEX],
    step: pl.Scalar[pl.INT32], inbox_ctx: pl.Scalar[pl.UINT64], signal_ctx: pl.Scalar[pl.UINT64],
):
    pass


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
    if AUX_MESH_POLL and tp > 1:
        inbox_ctx = pld.system.get_comm_ctx(inbox)
        signal_ctx = pld.system.get_comm_ctx(signal)
        step = pl.cast(epoch_offset, pl.INT32)
        workers = pl.min(tp - 1, pl.system.available_aiv_count())
        with pl.spmd(workers, name_hint="argmax_publish", deps=[ready, reusable], allow_early_resolve=True) as published:
            _argmax_peer_publish(scores, ids, inbox, signal, epoch_state, rank, tp, rows, step,
                                 inbox_ctx, signal_ctx)
        sent = published
    elif tp > 1:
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
def merge_argmax_pairs(
    scores: pl.Tensor, ids: pl.Tensor, inbox: pld.DistributedTensor, signal: pld.DistributedTensor,
    out: pl.Tensor, rank: pl.Scalar[pl.INT32], epoch_state: pl.Tensor,
    tp: pl.constexpr, rows: pl.constexpr, epoch_offset: pl.Scalar[pl.INDEX], poll: pl.constexpr,
):
    epoch = pl.cast(pl.read(epoch_state, [0]) + epoch_offset, pl.INT32)
    lane = (epoch - 1) % LANES
    for row in pl.range(rows):
        score = pl.read(scores, [row, 0])
        token = pl.read(ids, [row, 0])
        for link in pl.range(tp - 1):
            peer = link + pl.cast(link >= rank, pl.INT32)
            if poll and row == 0:
                pld.system.wait(signal, [lane * 2 * tp + peer, 0], epoch, cmp=pld.WaitCmp.Ge)
            wire = pl.load(inbox, [lane * tp + peer, 0], [1, 16])
            score_view = pl.reinterpret_view(wire, pl.FP32)
            new_score = pl.read(score_view, [0, row * 2])
            new_token = pl.read(wire, [0, row * 2 + 1])
            if new_score > score or (new_score == score and new_token < token):
                score = new_score
                token = new_token
        pl.write(out, [row, 0], token)
    return out


@pl.jit.inline(auto_scope=False)
def reduce_argmax(
    scores: pl.Tensor, ids: pl.Tensor, inbox: pld.DistributedTensor, signal: pld.DistributedTensor,
    out: pl.Tensor, rank: pl.Scalar[pl.INT32], epoch_state: pl.Tensor,
    tp: pl.constexpr, rows: pl.constexpr, ready: pl.Scalar[pl.TASK_ID],
    epoch_offset: pl.Scalar[pl.INDEX] = 0, produced: pl.Scalar[pl.TASK_ID] = None,
):
    """Merge remote pairs and the local winner with lowest-global-ID tie breaking."""
    consumed = pl.system.task_invalid()
    if AUX_MESH_POLL and tp > 1:
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="argmax_merge", deps=[produced],
                   no_dep_args=[signal]) as polled:
            out = merge_argmax_pairs(scores, ids, inbox, signal, out, rank, epoch_state, tp, rows, epoch_offset, True)
        consumed = polled
    else:
        low, high = wait_peers_after(signal, rank, epoch_state, tp, 0, 2 * tp, 0, epoch_offset, ready)
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="argmax_merge", deps=[ready, low, high]) as merged:
            out = merge_argmax_pairs(scores, ids, inbox, signal, out, rank, epoch_state, tp, rows, epoch_offset, False)
        consumed = merged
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
        if comm_mode == "mesh":
            wire = pl.create_tensor([rows, MESH_WIRE_WORDS], dtype=pl.FP32)
            group = pl.create_tensor([rows, MESH_WIRE_WORDS], dtype=pl.FP32)
            sent, low, high = mesh_publish(
                flat_x, wire, group, rs, signal, rank, epoch_state, step * rows, tp, rows, width, previous, 0, previous)
            mesh_workers = pl.min(rows * (D // 256), 2 * pl.system.available_cluster_count())
            kind = MESH_STRATEGY % 2 + 1
            if tp == 8:
                kind = MESH_FINAL_KIND
            out_row = pl.cast(step * rows, pl.INT32)
            if MESH_STRATEGY >= 2 and tp == 8:
                with pl.spmd(mesh_workers, name_hint="mesh_reduce", deps=[sent, low, high]) as consumed:
                    _reduce_native(group, rs, epoch_state, flat_out, rank, tp, rows, D, 0, out_row, 0, kind)
                previous = consumed
            elif MESH_PACKED:
                with pl.spmd(mesh_workers, name_hint="mesh_reduce", deps=[sent, low, high]) as consumed:
                    _reduce_native(wire, rs, epoch_state, flat_out, rank, tp, rows, D, 0, out_row, 0, kind)
                previous = consumed
            else:
                with pl.spmd(mesh_workers, name_hint="mesh_reduce", deps=[sent, low, high]) as consumed:
                    _reduce_native(flat_x, rs, epoch_state, flat_out, rank, tp, rows, D, out_row, out_row, 0, kind)
                previous = consumed
        else:
            sent = send_partials(flat_x, rs, signal, rank, epoch_state, step * rows, tp, rows, width, "rsag",
                                 previous, 0)
            reduced, gathered, low_ag, high_ag = reduce_scatter_allgather(
                flat_x, rs, ag, signal, rank, epoch_state, step * rows, tp, rows, width, sent, 0)
            with pl.spmd(workers, name_hint="ag_read", deps=[gathered, low_ag, high_ag, previous]) as combined:
                lane = (pl.read(epoch_state, [0]) - 1) % LANES
                for item in pl.range(pl.tile.get_block_idx(), rows * tiles, workers):
                    row = item // tiles
                    col = item % tiles * COPY_TILE
                    value = gathered_tile(reduced, ag, rank, row, col, lane, tp, rows, width)
                    pl.store(value, [step * rows + row, col], flat_out)
            previous = combined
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


def golden_mesh_strategy(partial, strategy):
    """Match wire rounding and the rank order used by the selected Mesh topology."""
    if strategy not in MESH_STRATEGIES:
        raise ValueError(f"unknown Mesh strategy: {strategy}")
    bf16 = strategy.endswith("_bf16")
    wire = partial.bfloat16() if bf16 else partial
    if strategy.startswith("hier2x4") and partial.shape[0] == 8:
        low, high = (rank_sum(group) for group in wire.chunk(2))
        if bf16:
            low, high = low.bfloat16().float(), high.bfloat16().float()
        return low + high
    return rank_sum(wire)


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
