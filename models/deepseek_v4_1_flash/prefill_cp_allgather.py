# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Prefill Attention and HC gathering within context parallel groups."""

import pypto.language as pl
import pypto.language.distributed as pld

from config import CP_SIZE, FLASH as M, STATE_CAPACITY


# Dynamic shape variables.
SHARD_ROWS = pl.dynamic("CP_SHARD_ROWS")
OUTPUT_ROWS = pl.dynamic("CP_OUTPUT_ROWS")
OUTPUT_COLS = pl.dynamic("CP_OUTPUT_COLS")

# Model config.
D = M.hidden_size
HC_MULT = M.hc_mult
HEAD_DIM = M.head_dim

# Tiling.
# A short Replay has at most 512 KiB in each BF16 KV segment.
REPLAY_MTE_ROWS = 2 * CP_SIZE * ((512 * 1024) // (2 * HEAD_DIM))
GATHER_ROW_TILE = 2 * STATE_CAPACITY
CP_STATE_ROWS = CP_SIZE * GATHER_ROW_TILE
CP_STATE_WIDTH = 4 * HEAD_DIM
HIDDEN_COL_TILE = 2 * HEAD_DIM
HIDDEN_ROW_TILE = D // HIDDEN_COL_TILE


@pl.jit.inline(auto_scope=False)
def _cp_put_segments(
    local_hidden: pl.Tensor[[SHARD_ROWS, HEAD_DIM], pl.BF16],
    input_window: pld.DistributedTensor,
    peer: pl.Scalar[pl.INT32],
    head: pl.Scalar[pl.INDEX],
    tail: pl.Scalar[pl.INDEX],
    src_tail: pl.Scalar[pl.INDEX],
    dst_head: pl.Scalar[pl.INDEX],
    dst_tail: pl.Scalar[pl.INDEX],
):
    """Publish both live segments on one peer queue with one completion."""
    session = pld.system.make_session(pld.system.get_comm_ctx(input_window))
    last_src = pl.cast(0, pl.INDEX)
    last_dst = dst_head
    last_rows = head
    if tail > 0:
        head_src = pl.tensor.view(local_hidden, [head, HEAD_DIM], offsets=[0, 0])
        head_dst = pl.tensor.view(input_window, [head, HEAD_DIM], offsets=[dst_head, 0])
        session.set_config(
            cqe_policy=pld.UrmaCqePolicy.NoCqe, submit_mode=pld.AsyncSubmitMode.Defer,
        )
        pld.tensor.put_async_event(head_dst, peer, head_src, session)
        last_src = src_tail
        last_dst = dst_tail
        last_rows = tail
    src = pl.tensor.view(local_hidden, [last_rows, HEAD_DIM], offsets=[last_src, 0])
    dst = pl.tensor.view(input_window, [last_rows, HEAD_DIM], offsets=[last_dst, 0])
    session.set_config(
        cqe_policy=pld.UrmaCqePolicy.Final, submit_mode=pld.AsyncSubmitMode.DeferAndSubmit,
    )
    _, event = pld.tensor.put_async_event(dst, peer, src, session)
    ok = pld.system.wait_event(event)
    return ok


@pl.jit.inline(auto_scope=False)
def _cp_copy_segment(
    local_hidden: pl.Tensor[[SHARD_ROWS, HEAD_DIM], pl.BF16],
    input_window: pld.DistributedTensor,
    src: pl.Scalar[pl.INDEX],
    dst: pl.Scalar[pl.INDEX],
    rows: pl.Scalar[pl.INDEX],
    worker: pl.Scalar[pl.INDEX],
    workers: pl.Scalar[pl.INDEX],
    peer: pl.Scalar[pl.INT32],
    remote: pl.constexpr,
):
    """Copy a live segment with MTE, including partial tiles."""
    tiles = (rows + GATHER_ROW_TILE - 1) // GATHER_ROW_TILE
    for tile in pl.range(worker, tiles, workers):
        offset = tile * GATHER_ROW_TILE
        if pl.tensor.dim(local_hidden, 0) >= GATHER_ROW_TILE and offset + GATHER_ROW_TILE <= rows:
            chunk = pl.load(local_hidden, [src + offset, 0], [GATHER_ROW_TILE, HEAD_DIM])
            if remote:
                pld.tile.remote_store(chunk, input_window, peer, [dst + offset, 0])
            else:
                pl.store(chunk, [dst + offset, 0], input_window)
        else:
            for row in pl.range(offset, rows):
                value = pl.load(local_hidden, [src + row, 0], [1, HEAD_DIM])
                if remote:
                    pld.tile.remote_store(value, input_window, peer, [dst + row, 0])
                else:
                    pl.store(value, [dst + row, 0], input_window)


@pl.jit.inline(auto_scope=False)
def _cp_wait_round(
    arrived: pld.DistributedTensor,
    expected: pl.Scalar[pl.INT32],
    group_size: pl.constexpr,
):
    for peer in pl.range(group_size):
        pld.system.wait(arrived, offsets=[peer, 0], expected=expected, cmp=pld.WaitCmp.Ge)

REPLAY_SCALE_PAIRS = D // 64
REPLAY_ACTIVATION_BYTES = (HC_MULT + 1) * D * 2 + D
REPLAY_SCALE_BYTES = (REPLAY_SCALE_PAIRS * 2 + 63) // 64 * 64
REPLAY_MIX_BYTES = 128
REPLAY_ROW_BYTES = REPLAY_ACTIVATION_BYTES + REPLAY_SCALE_BYTES + REPLAY_MIX_BYTES


@pl.jit.inline(auto_scope=False)
def prefill_cp_gather_rows(
    local_hidden: pl.Tensor[[SHARD_ROWS, HEAD_DIM], pl.BF16],
    input_window: pld.DistributedTensor,
    input_arrived: pld.DistributedTensor,
    group_base: pl.Scalar[pl.INT32],
    cp_rank: pl.Scalar[pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
    attention_epoch: pl.Scalar[pl.INT32],
    group_size: pl.constexpr,
    pooled: pl.constexpr,
    mte: pl.constexpr,
):
    """Write the two CP chunks into their global slots. Release after the last local read."""
    width = pl.cast((num_tokens + 2 * group_size - 1) // (2 * group_size), pl.INDEX)
    mirror = 2 * group_size - 1 - cp_rank
    head = pl.max(0, pl.min(width, num_tokens - cp_rank * width))
    tail = pl.max(0, pl.min(width, num_tokens - mirror * width))
    src_tail = head
    pitch = width
    if pooled:
        # C2A reserves half the local capacity for each segment, including its padding.
        src_tail = pl.tensor.dim(local_hidden, 0) // 2
        pitch = (width + 1) // 2
        head = (head + 1) // 2
        tail = (tail + 1) // 2
    dst_head = cp_rank * pitch
    dst_tail = mirror * pitch
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="cp_gather_reuse", allow_early_resolve=False) as reuse_tid:
        _cp_wait_round(input_arrived, (attention_epoch - 1) * 2, group_size)

    # Assign the first blocks to remote peers and the remaining blocks to our own rows.
    remote = group_size - 1
    tiles = (pl.max(head, tail) + GATHER_ROW_TILE - 1) // GATHER_ROW_TILE
    local_workers = pl.max(1, pl.min(tiles, 24))
    workers = pl.min(remote + local_workers, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="cp_gather_push", deps=[reuse_tid]) as published:
        worker = pl.tile.get_block_idx()
        for job in pl.range(worker, remote + local_workers, workers):
            if job < remote:
                peer = (cp_rank + 1 + job) % group_size
                ready = head == 0
                # The mirrored tail never exceeds the head. One block owns both writes to this peer.
                if mte:
                    first = pl.cast(0, pl.INDEX)
                    step = pl.cast(1, pl.INDEX)
                    _cp_copy_segment(
                        local_hidden, input_window, first, dst_head, head, first, step, group_base + peer, True,
                    )
                    _cp_copy_segment(
                        local_hidden, input_window, src_tail, dst_tail, tail, first, step, group_base + peer, True,
                    )
                    ready = pl.const(True, pl.BOOL)
                elif not ready:
                    ready = _cp_put_segments(
                        local_hidden, input_window, group_base + peer, head, tail, src_tail, dst_head, dst_tail,
                    )
                if ready:
                    pld.system.notify(
                        input_arrived, peer=group_base + peer, offsets=[cp_rank, 0],
                        value=1, op=pld.NotifyOp.AtomicAdd,
                    )
            else:
                local = pl.cast(job - remote, pl.INDEX)
                _cp_copy_segment(
                    local_hidden, input_window, pl.cast(0, pl.INDEX), dst_head, head, local, local_workers,
                    group_base + cp_rank, False,
                )
                _cp_copy_segment(
                    local_hidden, input_window, src_tail, dst_tail, tail, local, local_workers,
                    group_base + cp_rank, False,
                )
                if local == 0:
                    pld.system.notify(
                        input_arrived, peer=group_base + cp_rank, offsets=[cp_rank, 0],
                        value=1, op=pld.NotifyOp.AtomicAdd,
                    )
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="cp_gather_wait", deps=[published],
               allow_early_resolve=False) as received:
        _cp_wait_round(input_arrived, attention_epoch * 2 - 1, group_size)
    return received


@pl.jit.inline(auto_scope=False)
def prefill_cp_release_rows(
    hidden: pl.Tensor[[OUTPUT_ROWS, OUTPUT_COLS], pl.BF16],
    input_arrived: pld.DistributedTensor,
    group_base: pl.Scalar[pl.INT32],
    cp_rank: pl.Scalar[pl.INT32],
    attention_epoch: pl.Scalar[pl.INT32],
    copied: pl.Scalar[pl.TASK_ID],
    group_size: pl.constexpr,
):
    """Acknowledge local consumption before the next use of either window."""
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="cp_gather_release", deps=[copied]) as released:
        for peer in pl.range(group_size):
            pld.system.notify(
                input_arrived, peer=group_base + peer, offsets=[cp_rank, 0], value=1, op=pld.NotifyOp.AtomicAdd,
            )
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="cp_gather_consumed", deps=[released],
               allow_early_resolve=False) as consumed:
        _cp_wait_round(input_arrived, attention_epoch * 2, group_size)
        anchor = pl.read(hidden, [0, 0])
        pl.write(hidden, [0, 0], anchor)
    return hidden, consumed


@pl.jit.inline(auto_scope=False)
def prefill_cp_gather_small(
    local_hidden: pl.Tensor,
    input_window: pld.DistributedTensor,
    input_arrived: pld.DistributedTensor,
    hidden: pl.Tensor,
    group_base: pl.Scalar[pl.INT32],
    cp_rank: pl.Scalar[pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
    attention_epoch: pl.Scalar[pl.INT32],
    group_size: pl.constexpr,
    width: pl.constexpr,
):
    """Exchange fixed C2A boundary tiles or at most one live hidden row per rank."""
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="cp_small_reuse", allow_early_resolve=False) as reusable:
        _cp_wait_round(input_arrived, (attention_epoch - 1) * 2, group_size)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="cp_small_publish", deps=[reusable]) as published:
        if width == D:
            # Five 1024-element rows fit in the same slot as sixteen 2048-element tails.
            if cp_rank < num_tokens:
                one = pl.load(local_hidden, [0, 0], [1, D])
                small = pl.reshape(one, [HIDDEN_ROW_TILE, HIDDEN_COL_TILE])
                for peer in pl.range(group_size):
                    pld.tile.remote_store(small, input_window, group_base + peer, [cp_rank * HIDDEN_ROW_TILE, 0])
        else:
            boundary = pl.load(local_hidden, [0, 0], [GATHER_ROW_TILE, width])
            for peer in pl.range(group_size):
                pld.tile.remote_store(boundary, input_window, group_base + peer, [cp_rank * GATHER_ROW_TILE, 0])
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="cp_small_notify", deps=[published]) as announced:
        for peer in pl.range(group_size):
            pld.system.notify(
                input_arrived, peer=group_base + peer, offsets=[cp_rank, 0], value=1, op=pld.NotifyOp.AtomicAdd,
            )
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="cp_small_wait", deps=[announced],
               allow_early_resolve=False) as received:
        _cp_wait_round(input_arrived, attention_epoch * 2 - 1, group_size)
    rows = pl.tensor.dim(hidden, 0)
    workers = pl.min(group_size, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="cp_small_read", deps=[received]) as copied:
        worker = pl.tile.get_block_idx()
        local_peer = group_base + cp_rank
        if width == D:
            for row in pl.range(worker, rows, workers):
                if row < num_tokens:
                    words = pld.tile.remote_load(
                        input_window, local_peer, [row * HIDDEN_ROW_TILE, 0], [HIDDEN_ROW_TILE, HIDDEN_COL_TILE],
                    )
                    pl.store(pl.reshape(words, [1, D]), [row, 0], hidden)
                else:
                    pl.store(pl.tile.full([1, D], dtype=pl.BF16, value=0.0), [row, 0], hidden)
        else:
            for peer in pl.range(worker, group_size, workers):
                offset = peer * GATHER_ROW_TILE
                value = pld.tile.remote_load(input_window, local_peer, [offset, 0], [GATHER_ROW_TILE, width])
                pl.store(value, [offset, 0], hidden)
    return prefill_cp_release_rows(hidden, input_arrived, group_base, cp_rank, attention_epoch, copied, group_size)


@pl.jit.inline(auto_scope=False)
def prefill_cp_ready(
    arrived: pld.DistributedTensor, group_base: pl.Scalar[pl.INT32], cp_rank: pl.Scalar[pl.INT32],
    ready: pl.Scalar[pl.TASK_ID], group_size: pl.constexpr, epoch: pl.constexpr,
):
    """Announce completed window writes before waiting on peers."""
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="cp_publish_ready", deps=[ready]) as published:
        for peer in pl.range(group_size):
            pld.system.notify(arrived, group_base + peer, [cp_rank, 0], 1, op=pld.NotifyOp.AtomicAdd)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="cp_wait_ready", deps=[published],
               allow_early_resolve=False) as received:
        for peer in pl.range(group_size):
            pld.system.wait(arrived, [peer, 0], epoch, cmp=pld.WaitCmp.Ge)
    return received


@pl.jit.inline(auto_scope=False)
def prefill_cp_redistribute_replay(
    encoder_hidden: pl.Tensor, encoder_residual: pl.Tensor, encoder_pre: pl.Tensor, encoder_post: pl.Tensor,
    encoder_mix: pl.Tensor, encoder_payload: pl.Tensor, encoder_scales: pl.Tensor,
    q_hidden: pl.Tensor, attn_residual: pl.Tensor, attn_pre: pl.Tensor, attn_post: pl.Tensor,
    attn_mix: pl.Tensor, attn_payload: pl.Tensor, attn_scales: pl.Tensor,
    replay_rows: pl.Tensor, encoder_restore: pl.Tensor, decoder_restore: pl.Tensor, decoder_rows: pl.Tensor,
    encoder_count: pl.Scalar[pl.INT32], decoder_count: pl.Scalar[pl.INT32], local_active: pl.Scalar[pl.INT32],
    window: pld.DistributedTensor, arrived: pld.DistributedTensor, group_base: pl.Scalar[pl.INT32],
    cp_rank: pl.Scalar[pl.INT32], ready: pl.Scalar[pl.TASK_ID],
):
    """Redistribute the output of a single layer-20 MegaMHC to Replay owners."""
    local_rows = pl.tensor.dim(encoder_hidden, 0)
    source_residual = pl.reshape(encoder_residual, [local_rows, HC_MULT * D])
    source_pre = pl.reshape(encoder_pre, [local_rows, HC_MULT])
    source_post = pl.reshape(encoder_post, [local_rows, HC_MULT])
    source_mix = pl.reshape(encoder_mix, [local_rows, HC_MULT * HC_MULT])
    target_residual = pl.reshape(attn_residual, [local_rows, HC_MULT * D])
    target_pre = pl.reshape(attn_pre, [local_rows, HC_MULT])
    target_post = pl.reshape(attn_post, [local_rows, HC_MULT])
    target_mix = pl.reshape(attn_mix, [local_rows, HC_MULT * HC_MULT])
    workers = pl.max(1, pl.min(decoder_count, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="cp_replay_publish", deps=[ready]) as sent:
        publisher = pl.tile.get_block_idx()
        for global_row in pl.range(publisher, decoder_count, workers):
            encoder_row = pl.read(replay_rows, [global_row])
            if encoder_row >= 0 and encoder_row < encoder_count:
                source_index = pl.read(encoder_restore, [encoder_row])
                target_index = pl.read(decoder_restore, [global_row])
                if source_index >= 0 and source_index // local_rows == cp_rank and target_index // local_rows != cp_rank:
                    source_row = source_index % local_rows
                    target_peer = group_base + target_index // local_rows
                    target_row = target_index % local_rows
                    source_hidden = pl.load(encoder_hidden, [source_row, 0], [1, D])
                    pld.tile.remote_store(pl.reinterpret_view(source_hidden, pl.INT8), window, target_peer, [target_row, 0])
                    for stream in pl.range(HC_MULT):
                        source_stream = pl.load(source_residual, [source_row, stream * D], [1, D])
                        offset = (stream + 1) * D * 2
                        pld.tile.remote_store(pl.reinterpret_view(source_stream, pl.INT8), window, target_peer, [target_row, offset])
                    payload = pl.load(encoder_payload, [source_row, 0], [1, D])
                    pld.tile.remote_store(pl.reinterpret_view(payload, pl.INT8), window, target_peer, [target_row, (HC_MULT + 1) * D * 2])
                    scale_tile = pl.tile.create([1, REPLAY_SCALE_PAIRS], dtype=pl.INT16, target_memory=pl.Mem.Vec)
                    for k in pl.range(REPLAY_SCALE_PAIRS):
                        pl.tile.write(scale_tile, [0, k], pl.read(encoder_scales, [k, source_row]))
                    source_scale_bytes = pl.reinterpret_view(scale_tile, pl.INT8)
                    pld.tile.remote_store(source_scale_bytes, window, target_peer, [target_row, REPLAY_ACTIVATION_BYTES])
                    mix_tile = pl.tile.create([1, 32], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                    for k in pl.range(HC_MULT):
                        pl.tile.write(mix_tile, [0, k], pl.read(source_pre, [source_row, k]))
                        pl.tile.write(mix_tile, [0, HC_MULT + k], pl.read(source_post, [source_row, k]))
                    for k in pl.range(HC_MULT * HC_MULT):
                        pl.tile.write(mix_tile, [0, 2 * HC_MULT + k], pl.read(source_mix, [source_row, k]))
                    for k in pl.range(2 * HC_MULT + HC_MULT * HC_MULT, 32):
                        pl.tile.write(mix_tile, [0, k], 0.0)
                    source_mix_bytes = pl.reinterpret_view(mix_tile, pl.INT8)
                    pld.tile.remote_store(source_mix_bytes, window, target_peer, [target_row, REPLAY_ACTIVATION_BYTES + REPLAY_SCALE_BYTES])
    received = prefill_cp_ready(arrived, group_base, cp_rank, sent, CP_SIZE, epoch=1)
    workers = pl.max(1, pl.min(local_active, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="cp_replay_activations", deps=[received]):
        worker = pl.tile.get_block_idx()
        for row in pl.range(worker, local_active, workers):
            g = pl.read(decoder_rows, [row])
            encoder_row = pl.read(replay_rows, [g])
            src = pl.cast(-1, pl.INT32)
            if encoder_row >= 0 and encoder_row < encoder_count:
                src = pl.read(encoder_restore, [encoder_row])
            if src < 0:
                zero = pl.tile.full([1, D], dtype=pl.BF16, value=0.0)
                q_hidden = pl.store(zero, [row, 0], q_hidden)
                for stream in pl.range(HC_MULT):
                    target_residual = pl.store(zero, [row, stream * D], target_residual)
                payload_zero = pl.tile.full([1, D], dtype=pl.INT8, value=0)
                attn_payload = pl.store(pl.reinterpret_view(payload_zero, pl.FP8E4M3FN), [row, 0], attn_payload)
            elif src // local_rows == cp_rank:
                off = src % local_rows
                q_hidden[row:row + 1, :] = encoder_hidden[off:off + 1, :]
                for stream in pl.range(HC_MULT):
                    col = stream * D
                    target_residual[row:row + 1, col:col + D] = source_residual[off:off + 1, col:col + D]
                attn_payload[row:row + 1, :] = encoder_payload[off:off + 1, :]
            else:
                local_peer = group_base + cp_rank
                received_hidden = pld.tile.remote_load(window, local_peer, [row, 0], [1, D * 2])
                q_hidden = pl.store(pl.reinterpret_view(received_hidden, pl.BF16), [row, 0], q_hidden)
                for stream in pl.range(HC_MULT):
                    stream_offset = (stream + 1) * D * 2
                    received_stream = pld.tile.remote_load(window, local_peer, [row, stream_offset], [1, D * 2])
                    target_residual = pl.store(pl.reinterpret_view(received_stream, pl.BF16), [row, stream * D], target_residual)
                data = pld.tile.remote_load(window, local_peer, [row, (HC_MULT + 1) * D * 2], [1, D])
                attn_payload = pl.store(pl.reinterpret_view(data, pl.FP8E4M3FN), [row, 0], attn_payload)
    with pl.spmd(1, name_hint="cp_replay_coefficients", deps=[received]):
        worker = pl.tile.get_block_idx()
        pl.system.cacheinvalid()
        for row in pl.range(worker, local_active):
            g = pl.read(decoder_rows, [row])
            encoder_row = pl.read(replay_rows, [g])
            src = pl.cast(-1, pl.INT32)
            if encoder_row >= 0 and encoder_row < encoder_count:
                src = pl.read(encoder_restore, [encoder_row])
            if src < 0:
                for k in pl.range(HC_MULT):
                    pl.write(target_pre, [row, k], 0.0)
                    pl.write(target_post, [row, k], 0.0)
                for k in pl.range(HC_MULT * HC_MULT):
                    pl.write(target_mix, [row, k], 0.0)
                for k in pl.range(REPLAY_SCALE_PAIRS):
                    pl.write(attn_scales, [k, row], pl.cast(0, pl.INT16))
            elif src // local_rows == cp_rank:
                off = src % local_rows
                for k in pl.range(HC_MULT):
                    pl.write(target_pre, [row, k], pl.read(source_pre, [off, k]))
                    pl.write(target_post, [row, k], pl.read(source_post, [off, k]))
                for k in pl.range(HC_MULT * HC_MULT):
                    pl.write(target_mix, [row, k], pl.read(source_mix, [off, k]))
                for k in pl.range(REPLAY_SCALE_PAIRS):
                    pl.write(attn_scales, [k, row], pl.read(encoder_scales, [k, off]))
            else:
                peer = group_base + cp_rank
                scale_bytes = pld.tile.remote_load(window, peer, [row, REPLAY_ACTIVATION_BYTES], [1, REPLAY_SCALE_PAIRS * 2])
                scales = pl.reinterpret_view(scale_bytes, pl.INT16)
                col = REPLAY_ACTIVATION_BYTES + REPLAY_SCALE_BYTES
                mix_bytes = pld.tile.remote_load(window, peer, [row, col], [1, REPLAY_MIX_BYTES])
                mix = pl.reinterpret_view(mix_bytes, pl.FP32)
                for k in pl.range(HC_MULT):
                    pl.write(target_pre, [row, k], pl.tile.read(mix, [0, k]))
                    pl.write(target_post, [row, k], pl.tile.read(mix, [0, HC_MULT + k]))
                for k in pl.range(HC_MULT * HC_MULT):
                    pl.write(target_mix, [row, k], pl.tile.read(mix, [0, 2 * HC_MULT + k]))
                for k in pl.range(REPLAY_SCALE_PAIRS):
                    pl.write(attn_scales, [k, row], pl.tile.read(scales, [0, k]))
    return received
