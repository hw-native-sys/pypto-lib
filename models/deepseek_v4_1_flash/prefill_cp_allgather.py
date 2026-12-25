# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Prefill token gathering and restoration across attention parallel groups."""

import pypto.language as pl
import pypto.language.distributed as pld

from config import CP_SIZE, FLASH as M


# Model config.
D = M.hidden_size
HC_MULT = M.hc_mult

# Tiling.
GATHER_ROW_TILE = 16

REPLAY_SCALE_PAIRS = D // 64
REPLAY_ACTIVATION_BYTES = (HC_MULT + 1) * D * 2 + D
REPLAY_SCALE_BYTES = (REPLAY_SCALE_PAIRS * 2 + 63) // 64 * 64
REPLAY_MIX_BYTES = 128
REPLAY_ROW_BYTES = REPLAY_ACTIVATION_BYTES + REPLAY_SCALE_BYTES + REPLAY_MIX_BYTES


@pl.jit.inline(auto_scope=False)
def prefill_cp_gather_rows(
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
    """Push token shards into global-row receive slots and gather from the local window."""
    local_tokens = pl.tensor.dim(local_hidden, 0)
    tokens = pl.tensor.dim(hidden, 0)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="cp_gather_reuse", allow_early_resolve=False) as reuse_tid:
        for peer in pl.range(group_size):
            pld.system.wait(
                input_arrived,
                offsets=[peer, 0], expected=(attention_epoch - 1) * 2, cmp=pld.WaitCmp.Ge,
            )
    active = pl.max(0, pl.min(local_tokens, num_tokens - cp_rank * local_tokens))
    publish_tiles = (active + GATHER_ROW_TILE - 1) // GATHER_ROW_TILE
    # An empty rank still participates in the notify and wait sequence.
    publish_workers = pl.max(1, pl.min(publish_tiles, pl.system.available_aiv_count()))
    with pl.spmd(publish_workers, name_hint="cp_gather_publish", deps=[reuse_tid]) as copied_tid:
        worker = pl.tile.get_block_idx()
        for block in pl.range(worker, publish_tiles, publish_workers):
            row = block * GATHER_ROW_TILE
            target_row = cp_rank * local_tokens + row
            # A statically short shard cannot form a full tile, even in an untaken device branch.
            if local_tokens >= GATHER_ROW_TILE and row + GATHER_ROW_TILE <= active:
                publish_value = pl.load(local_hidden, [row, 0], [GATHER_ROW_TILE, width])
                for peer in pl.range(group_size):
                    pld.tile.remote_store(publish_value, input_window, group_base + peer, [target_row, 0])
            else:
                for tail in pl.range(row, active):
                    tail_publish = pl.load(local_hidden, [tail, 0], [1, width])
                    for peer in pl.range(group_size):
                        target_tail = cp_rank * local_tokens + tail
                        pld.tile.remote_store(tail_publish, input_window, group_base + peer, [target_tail, 0])
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="cp_gather_notify", deps=[copied_tid]) as publish_tid:
        for peer in pl.range(group_size):
            pld.system.notify(
                input_arrived,
                peer=group_base + peer, offsets=[cp_rank, 0], value=1, op=pld.NotifyOp.AtomicAdd,
            )
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="cp_gather_wait", deps=[publish_tid],
               allow_early_resolve=False) as wait_tid:
        for peer in pl.range(group_size):
            pld.system.wait(input_arrived, offsets=[peer, 0], expected=attention_epoch * 2 - 1, cmp=pld.WaitCmp.Ge)
    copy_tiles = (tokens + GATHER_ROW_TILE - 1) // GATHER_ROW_TILE
    copy_workers = pl.max(1, pl.min(copy_tiles, pl.system.available_aiv_count()))
    with pl.spmd(copy_workers, name_hint="cp_gather_copy", deps=[wait_tid]) as copy_tid:
        worker = pl.tile.get_block_idx()
        local_peer = group_base + cp_rank
        for block in pl.range(worker, copy_tiles, copy_workers):
            row = block * GATHER_ROW_TILE
            if tokens >= GATHER_ROW_TILE and row + GATHER_ROW_TILE <= num_tokens:
                value = pld.tile.remote_load(input_window, local_peer, [row, 0], [GATHER_ROW_TILE, width])
                hidden = pl.store(value, [row, 0], hidden)
            else:
                for tail in pl.range(row, pl.min(row + GATHER_ROW_TILE, tokens)):
                    if tail < num_tokens:
                        tail_value = pld.tile.remote_load(input_window, local_peer, [tail, 0], [1, width])
                    else:
                        tail_value = pl.tile.full([1, width], dtype=pl.BF16, value=0.0)
                    hidden = pl.store(tail_value, [tail, 0], hidden)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="cp_gather_release", deps=[copy_tid]) as release_tid:
        for peer in pl.range(group_size):
            pld.system.notify(
                input_arrived,
                peer=group_base + peer, offsets=[cp_rank, 0], value=1, op=pld.NotifyOp.AtomicAdd,
            )
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="cp_gather_consumed", deps=[release_tid],
               allow_early_resolve=False) as consumed_tid:
        for peer in pl.range(group_size):
            pld.system.wait(input_arrived, offsets=[peer, 0], expected=attention_epoch * 2, cmp=pld.WaitCmp.Ge)
        anchor = pl.read(hidden, [0, 0])
        pl.write(hidden, [0, 0], anchor)
    return hidden, consumed_tid


@pl.jit.inline(auto_scope=False)
def prefill_cp_input_allgather(
    local_hidden: pl.Tensor,
    input_window: pld.DistributedTensor,
    input_arrived: pld.DistributedTensor,
    restore_indices: pl.Tensor,
    hidden: pl.Tensor,
    group_base: pl.Scalar[pl.INT32],
    cp_rank: pl.Scalar[pl.INT32],
    attention_epoch: pl.Scalar[pl.INT32],
    group_size: pl.constexpr,
    width: pl.constexpr,
):
    """Gather padded rank-major rows and restore the global scheduled token order."""
    local_rows = pl.tensor.dim(local_hidden, 0)
    gathered_rows = local_rows * group_size
    rank_storage = pl.create_tensor([gathered_rows, width], dtype=pl.BF16)
    rank_hidden, gathered = prefill_cp_gather_rows(
        local_hidden, input_window, input_arrived, rank_storage,
        group_base, cp_rank, gathered_rows, attention_epoch, group_size=group_size, width=width,
    )
    rows = pl.tensor.dim(hidden, 0)
    restore_workers = pl.max(1, pl.min(rows, pl.min(32, pl.system.available_aiv_count())))
    with pl.spmd(restore_workers, name_hint="cp_restore_hidden", deps=[gathered]) as restored:
        worker = pl.tile.get_block_idx()
        for row in pl.range(worker, rows, restore_workers):
            source = pl.cast(pl.read(restore_indices, [row]), pl.INDEX)
            if source >= 0:
                hidden[row:row + 1, :] = rank_hidden[source:source + 1, :]
            else:
                hidden[row:row + 1, :] = pl.full([1, width], dtype=pl.BF16, value=0.0)
    return hidden, restored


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
