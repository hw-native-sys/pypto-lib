# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Rank-major sequence exchanges for tensor-parallel chunked prefill."""

import pypto.language as pl
import pypto.language.distributed as pld
import torch

from .config import D, FLASH as M, LOCAL_H, TP_SIZE, VOCAB_PER_TP
from .engram import KV_OUT_LOCAL

HC_MULT = M.hc_mult
HEAD_WIDTH = LOCAL_H * M.head_dim
REPLAY_SCALE_PAIRS = D // 64
REPLAY_ACTIVATION_BYTES = (HC_MULT + 1) * D * 2 + D
REPLAY_SCALE_BYTES = (REPLAY_SCALE_PAIRS * 2 + 63) // 64 * 64
REPLAY_MIX_BYTES = 128
REPLAY_ROW_BYTES = REPLAY_ACTIVATION_BYTES + REPLAY_SCALE_BYTES + REPLAY_MIX_BYTES

# Each transfer fits in 32 KiB of staging memory.
REDUCE_TILE = 1024
O_ROW_TILE = 32768 // HEAD_WIDTH


@pl.jit.inline(auto_scope=False)
def prefill_cp_ready(
    arrived: pld.DistributedTensor,
    group_base: pl.Scalar[pl.INT32],
    cp_rank: pl.Scalar[pl.INT32],
    ready: pl.Scalar[pl.TASK_ID],
    group_size: pl.constexpr,
    epoch: pl.Scalar[pl.INT32],
):
    """Publish to peers, then commit the local slot after all peer arrivals."""
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="cp_publish_ready", deps=[ready]) as published:
        for peer in pl.range(group_size):
            if peer != cp_rank:
                pld.system.notify(arrived, group_base + peer, [cp_rank, 0], 1, op=pld.NotifyOp.AtomicAdd)
    with pl.at(
        level=pl.Level.CORE_GROUP, name_hint="cp_wait_ready", deps=[published], allow_early_resolve=False
    ) as received:
        for peer in pl.range(group_size):
            if peer != cp_rank:
                pld.system.wait(arrived, [peer, 0], epoch, cmp=pld.WaitCmp.Ge)
        # The self slot records completion. Reuse and retirement must depend on this task.
        pld.system.notify(arrived, group_base + cp_rank, [cp_rank, 0], 1, op=pld.NotifyOp.AtomicAdd)
    return received


@pl.jit.inline(auto_scope=False)
def _acquire(arrived: pld.DistributedTensor, epoch: pl.Scalar[pl.INT32], size: pl.constexpr):
    """Odd counter values signal published data and even values signal consumption."""
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="cp_reuse", allow_early_resolve=False) as free:
        for peer in pl.range(size):
            pld.system.wait(arrived, [peer, 0], (epoch - 1) * 2, cmp=pld.WaitCmp.Ge)
    return free


@pl.jit.inline(auto_scope=False)
def _put_tiles(
    source: pl.Tensor,
    window: pld.DistributedTensor,
    base: pl.Scalar[pl.INT32],
    rank: pl.Scalar[pl.INT32],
    rows: pl.Scalar[pl.INDEX],
    active: pl.Scalar[pl.INDEX],
    free: pl.Scalar[pl.TASK_ID],
    size: pl.constexpr,
    width: pl.constexpr,
    tile: pl.constexpr,
    gather: pl.constexpr,
    stack_rows: pl.constexpr,
):
    """Move row blocks, mapping sender or destination rank onto the split axis."""
    blocks = (active + tile - 1) // tile
    workers = pl.max(1, pl.min(blocks * size, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="cp_put_tiles", deps=[free]) as sent:
        for block in pl.range(pl.tile.get_block_idx(), blocks * size, workers):
            peer = block % size
            row = block // size * tile
            count = pl.min(tile, active - row)
            if gather:
                src_row = row
            else:
                src_row = peer * rows + row
            if stack_rows:
                dst_row = rank * rows + row
                dst_col = 0
            else:
                dst_row = row
                dst_col = rank * width
            pld.tensor.put(
                window,
                base + peer,
                source,
                dst_offsets=[dst_row, dst_col],
                src_offsets=[src_row, 0],
                shape=[count, width],
                chunk_rows=tile,
                chunk_cols=width,
            )
    return sent


@pl.jit.inline(auto_scope=False)
def _copy_window(
    window: pld.DistributedTensor,
    out: pl.Tensor,
    ready: pl.Scalar[pl.TASK_ID],
    rows: pl.Scalar[pl.INDEX],
    active: pl.Scalar[pl.INDEX],
    width: pl.constexpr,
    tile: pl.constexpr,
    panels: pl.constexpr,
):
    blocks = (rows + tile - 1) // tile
    workers = pl.max(1, pl.min(blocks * panels, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="cp_copy_tiles", deps=[ready]) as copied:
        for block in pl.range(pl.tile.get_block_idx(), blocks * panels, workers):
            row = block // panels * tile
            col = block % panels * width
            live = pl.min(tile, rows - row)
            data = pl.load(window, [row, col], [tile, width], valid_shape=[live, width])
            if row + live > active:
                kept = pl.max(0, active - row)
                padded = pl.tile.fillpad(pl.set_validshape(data, kept, width), pad_value=pl.PadValue.zero)
                pl.store(pl.set_validshape(padded, live, width), [row, col], out)
            else:
                pl.store(data, [row, col], out)
    return copied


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
    """Gather equally spaced BF16 or byte shards into a rank-major buffer."""
    rows = pl.tensor.dim(local_hidden, 0)
    total = pl.tensor.dim(hidden, 0)
    active = pl.max(0, pl.min(rows, num_tokens - cp_rank * rows))
    free = _acquire(input_arrived, attention_epoch, group_size)
    sent = _put_tiles(
        local_hidden,
        input_window,
        group_base,
        cp_rank,
        rows,
        active,
        free,
        group_size,
        width,
        16384 // width,
        True,
        True,
    )
    ready = prefill_cp_ready(input_arrived, group_base, cp_rank, sent, group_size, 2 * attention_epoch - 1)
    copied = _copy_window(input_window, hidden, ready, total, num_tokens, width, 16384 // width, 1)
    done = prefill_cp_ready(input_arrived, group_base, cp_rank, copied, group_size, 2 * attention_epoch)
    return hidden, done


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
    dtype: pl.constexpr = pl.BF16,
):
    """Restore scheduled rows using the inverse DualChunkSwap map, with -1 for padding."""
    total = pl.tensor.dim(local_hidden, 0) * group_size
    storage = pl.create_tensor([total, width], dtype=dtype)
    gathered, done = prefill_cp_gather_rows(
        local_hidden,
        input_window,
        input_arrived,
        storage,
        group_base,
        cp_rank,
        total,
        attention_epoch,
        group_size,
        width,
    )
    rows = pl.tensor.dim(hidden, 0)
    workers = pl.max(1, pl.min(rows, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="cp_restore", deps=[done]) as restored:
        for row in pl.range(pl.tile.get_block_idx(), rows, workers):
            source = pl.read(restore_indices, [row])
            if source >= 0:
                hidden[row : row + 1, :] = gathered[source : source + 1, :]
            else:
                hidden[row : row + 1, :] = pl.full([1, width], dtype=dtype, value=0)
    return hidden, restored


@pl.jit.inline(auto_scope=False)
def prefill_gather_attn_sink(
    local: pl.Tensor,
    window: pld.DistributedTensor,
    arrived: pld.DistributedTensor,
    sink: pl.Tensor,
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
):
    """Gather one FP32 sink strip per rank in global head order."""
    src = pl.reshape(local, [1, LOCAL_H])
    dst = pl.reshape(sink, [TP_SIZE, LOCAL_H])
    free = _acquire(arrived, epoch, TP_SIZE)
    sent = _put_tiles(src, window, 0, rank, 1, 1, free, TP_SIZE, LOCAL_H, 1, True, True)
    ready = prefill_cp_ready(arrived, 0, rank, sent, TP_SIZE, 2 * epoch - 1)
    copied = _copy_window(window, dst, ready, TP_SIZE, TP_SIZE, LOCAL_H, TP_SIZE, 1)
    done = prefill_cp_ready(arrived, 0, rank, copied, TP_SIZE, 2 * epoch)
    return sink, done


@pl.jit.inline(auto_scope=False)
def _join_columns(
    local: pl.Tensor,
    window: pld.DistributedTensor,
    arrived: pld.DistributedTensor,
    out: pl.Tensor,
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    width: pl.constexpr,
):
    rows = pl.tensor.dim(out, 0)
    free = _acquire(arrived, epoch, TP_SIZE)
    sent = _put_tiles(local, window, 0, rank, rows, rows, free, TP_SIZE, width, 16384 // width, False, False)
    ready = prefill_cp_ready(arrived, 0, rank, sent, TP_SIZE, 2 * epoch - 1)
    copied = _copy_window(window, out, ready, rows, rows, width, 16384 // width, TP_SIZE)
    done = prefill_cp_ready(arrived, 0, rank, copied, TP_SIZE, 2 * epoch)
    return out, done


@pl.jit.inline(auto_scope=False)
def prefill_ulysses_q_all2all(
    q: pl.Tensor,
    window: pld.DistributedTensor,
    arrived: pld.DistributedTensor,
    out: pl.Tensor,
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
):
    """Collect all query heads for the local sequence shard."""
    return _join_columns(q, window, arrived, out, rank, epoch, HEAD_WIDTH)


@pl.jit.inline(auto_scope=False)
def prefill_engram_all2all(
    projected: pl.Tensor,
    window: pld.DistributedTensor,
    arrived: pld.DistributedTensor,
    out: pl.Tensor,
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
):
    """Collect all Engram projection columns for the local sequence shard."""
    return _join_columns(projected, window, arrived, out, rank, epoch, KV_OUT_LOCAL)


@pl.jit.inline(auto_scope=False)
def prefill_ulysses_o_all2all(
    payload: pl.Tensor,
    scales: pl.Tensor,
    window: pld.DistributedTensor,
    scale_window: pld.DistributedTensor,
    arrived: pld.DistributedTensor,
    out: pl.Tensor,
    out_scales: pl.Tensor,
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
):
    """Stack sequence shards and concatenate independent padded scale planes along M."""
    rows = pl.tensor.dim(payload, 0)
    pitch = pl.tensor.dim(scales, 1)
    free = _acquire(arrived, epoch, TP_SIZE)
    blocks = (rows + O_ROW_TILE - 1) // O_ROW_TILE
    senders = pl.min(blocks * TP_SIZE, pl.system.available_aiv_count())
    with pl.spmd(senders, name_hint="ulysses_payload_put", deps=[free]) as sent:
        for task in pl.range(pl.tile.get_block_idx(), blocks * TP_SIZE, senders):
            peer = task % TP_SIZE
            row = task // TP_SIZE * O_ROW_TILE
            live = pl.min(O_ROW_TILE, rows - row)
            values = pl.load(
                payload, [row, peer * HEAD_WIDTH], [O_ROW_TILE, HEAD_WIDTH], valid_shape=[live, HEAD_WIDTH]
            )
            raw = pl.reinterpret_view(values, pl.INT8)
            pld.tile.remote_store(
                pl.set_validshape(raw, live, HEAD_WIDTH), window, peer, [rank * rows + row, 0]
            )
        pl.system.fence()
    pairs = HEAD_WIDTH // 64
    workers = pl.min(TP_SIZE * (pairs // 8), pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="ulysses_scale_put", deps=[free]) as scale_sent:
        for task in pl.range(pl.tile.get_block_idx(), TP_SIZE * (pairs // 8), workers):
            peer = task % TP_SIZE
            pair = task // TP_SIZE * 8
            pld.tensor.put(
                scale_window,
                peer,
                scales,
                dst_offsets=[pair, rank * pitch],
                src_offsets=[peer * pairs + pair, 0],
                shape=[8, pitch],
                chunk_rows=8,
                chunk_cols=512,
            )
    both = pl.system.task_dummy(deps=[sent, scale_sent])
    ready = prefill_cp_ready(arrived, 0, rank, both, TP_SIZE, 2 * epoch - 1)
    with pl.spmd(senders, name_hint="ulysses_payload_copy", deps=[ready]) as copied:
        for row in pl.range(pl.tile.get_block_idx() * O_ROW_TILE, rows * TP_SIZE, senders * O_ROW_TILE):
            live = pl.min(O_ROW_TILE, rows * TP_SIZE - row)
            data = pl.load(window, [row, 0], [O_ROW_TILE, HEAD_WIDTH], valid_shape=[live, HEAD_WIDTH])
            pl.store(pl.reinterpret_view(data, pl.FP8E4M3FN), [row, 0], out)
    with pl.spmd(workers, name_hint="ulysses_scale_copy", deps=[ready]) as scale_copy:
        for pair in pl.range(pl.tile.get_block_idx(), pairs, workers):
            for col in pl.range(0, pitch * TP_SIZE, 1024):
                valid = pl.min(1024, pitch * TP_SIZE - col)
                plane = pl.load(scale_window, [pair, col], [1, 1024], valid_shape=[1, valid])
                pl.store(plane, [pair, col], out_scales)
    consumed = pl.system.task_dummy(deps=[copied, scale_copy])
    done = prefill_cp_ready(arrived, 0, rank, consumed, TP_SIZE, 2 * epoch)
    return out, out_scales, done


@pl.jit.inline(auto_scope=False)
def prefill_tp_reduce_scatter(
    partial: pl.Tensor,
    window: pld.DistributedTensor,
    arrived: pld.DistributedTensor,
    out: pl.Tensor,
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
):
    """Accumulate in rank order in FP32 and round once on the sequence owner."""
    rows = pl.tensor.dim(out, 0)
    free = _acquire(arrived, epoch, TP_SIZE)
    sent = _put_tiles(partial, window, 0, rank, rows, rows, free, TP_SIZE, D, 3, False, True)
    ready = prefill_cp_ready(arrived, 0, rank, sent, TP_SIZE, 2 * epoch - 1)
    tasks = rows * (D // REDUCE_TILE)
    workers = pl.max(1, pl.min(tasks, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="tp_sum_partials", deps=[ready]) as reduced:
        for task in pl.range(pl.tile.get_block_idx(), tasks, workers):
            row = task // (D // REDUCE_TILE)
            col = task % (D // REDUCE_TILE) * REDUCE_TILE
            total = pl.tile.full([1, REDUCE_TILE], dtype=pl.FP32, value=0.0)
            for peer in pl.unroll(TP_SIZE):
                part = pl.load(window, [peer * rows + row, col], [1, REDUCE_TILE])
                total = pl.add(total, pl.cast(part, pl.FP32))
            pl.store(pl.cast(total, pl.BF16, mode="rint"), [row, col], out)
    done = prefill_cp_ready(arrived, 0, rank, reduced, TP_SIZE, 2 * epoch)
    return out, done


@pl.jit.inline(auto_scope=False)
def prefill_tp_embed_scatter(
    ids: pl.Tensor,
    weight: pl.Tensor,
    window: pld.DistributedTensor,
    arrived: pld.DistributedTensor,
    out: pl.Tensor,
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
):
    """Route replicated rank-major IDs to their unique vocabulary owner. Negative IDs denote padding."""
    rows = pl.tensor.dim(out, 0)
    free = _acquire(arrived, epoch, TP_SIZE)
    workers = pl.max(1, pl.min(rows * TP_SIZE, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="tp_embed_put", deps=[free]) as sent:
        for i in pl.range(pl.tile.get_block_idx(), rows * TP_SIZE, workers):
            token = pl.read(ids, [i])
            local_id = pl.cast(token, pl.INDEX) - rank * VOCAB_PER_TP
            if local_id >= 0 and local_id < VOCAB_PER_TP:
                pld.tensor.put(
                    window,
                    i // rows,
                    weight,
                    dst_offsets=[i % rows, 0],
                    src_offsets=[local_id, 0],
                    shape=[1, D],
                    chunk_rows=1,
                    chunk_cols=D,
                )
    ready = prefill_cp_ready(arrived, 0, rank, sent, TP_SIZE, 2 * epoch - 1)
    with pl.spmd(workers, name_hint="tp_embed_copy", deps=[ready]) as copied:
        for row in pl.range(pl.tile.get_block_idx(), rows, workers):
            token_id = pl.read(ids, [rank * rows + row])
            if token_id >= 0 and token_id < TP_SIZE * VOCAB_PER_TP:
                value = pl.load(window, [row, 0], [1, D])
                pl.store(value, [row, 0], out)
            else:
                out[row : row + 1, :] = pl.full([1, D], dtype=pl.BF16, value=0.0)
    done = prefill_cp_ready(arrived, 0, rank, copied, TP_SIZE, 2 * epoch)
    return out, done


@pl.jit.inline(auto_scope=False)
def retire_prefill_signals(
    completion_anchor: pl.Tensor,
    arrived: pld.DistributedTensor,
    group_base: pl.Scalar[pl.INT32],
    group_rank: pl.Scalar[pl.INT32],
    group_size: pl.constexpr,
    projected: pl.constexpr,
):
    """Clear ready and consumed signals at a serialized entry boundary."""
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="o_proj_retire_cp_signals", allow_early_resolve=False):
        if projected:
            anchor = pl.read(completion_anchor, [0, 0])
        else:
            anchor = pl.read(completion_anchor, [0, 0, 0])
        for peer in pl.range(group_size):
            pld.system.notify(
                arrived,
                peer=group_base + group_rank,
                offsets=[peer, 0],
                value=0,
                op=pld.NotifyOp.Set,
            )
        if projected:
            pl.write(completion_anchor, [0, 0], anchor)
        else:
            pl.write(completion_anchor, [0, 0, 0], anchor)
    return completion_anchor


@pl.jit.inline(auto_scope=False)
def prefill_cp_redistribute_replay(
    encoder_hidden: pl.Tensor,
    encoder_residual: pl.Tensor,
    encoder_pre: pl.Tensor,
    encoder_post: pl.Tensor,
    encoder_mix: pl.Tensor,
    encoder_payload: pl.Tensor,
    encoder_scales: pl.Tensor,
    q_hidden: pl.Tensor,
    attn_residual: pl.Tensor,
    attn_pre: pl.Tensor,
    attn_post: pl.Tensor,
    attn_mix: pl.Tensor,
    attn_payload: pl.Tensor,
    attn_scales: pl.Tensor,
    replay_rows: pl.Tensor,
    encoder_restore: pl.Tensor,
    decoder_restore: pl.Tensor,
    decoder_rows: pl.Tensor,
    encoder_count: pl.Scalar[pl.INT32],
    decoder_count: pl.Scalar[pl.INT32],
    local_active: pl.Scalar[pl.INT32],
    window: pld.DistributedTensor,
    arrived: pld.DistributedTensor,
    group_base: pl.Scalar[pl.INT32],
    cp_rank: pl.Scalar[pl.INT32],
    ready: pl.Scalar[pl.TASK_ID],
):
    """Redistribute the output of a single layer-20 MegaMHC to Replay owners."""
    local_rows = pl.tensor.dim(encoder_hidden, 0)
    target_rows = pl.tensor.dim(q_hidden, 0)
    source_residual = pl.reshape(encoder_residual, [local_rows, HC_MULT * D])
    source_pre = pl.reshape(encoder_pre, [local_rows, HC_MULT])
    source_post = pl.reshape(encoder_post, [local_rows, HC_MULT])
    source_mix = pl.reshape(encoder_mix, [local_rows, HC_MULT * HC_MULT])
    target_residual = pl.reshape(attn_residual, [target_rows, HC_MULT * D])
    target_pre = pl.reshape(attn_pre, [target_rows, HC_MULT])
    target_post = pl.reshape(attn_post, [target_rows, HC_MULT])
    target_mix = pl.reshape(attn_mix, [target_rows, HC_MULT * HC_MULT])
    workers = pl.max(1, pl.min(decoder_count, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="cp_replay_publish", deps=[ready]) as sent:
        publisher = pl.tile.get_block_idx()
        for global_row in pl.range(publisher, decoder_count, workers):
            encoder_row = pl.read(replay_rows, [global_row])
            if encoder_row >= 0 and encoder_row < encoder_count:
                source_index = pl.read(encoder_restore, [encoder_row])
                target_index = pl.read(decoder_restore, [global_row])
                if (
                    source_index >= 0
                    and target_index >= 0
                    and source_index // local_rows == cp_rank
                    and target_index // target_rows != cp_rank
                ):
                    source_row = source_index % local_rows
                    target_peer = group_base + target_index // target_rows
                    target_row = target_index % target_rows
                    source_hidden = pl.load(encoder_hidden, [source_row, 0], [1, D])
                    pld.tile.remote_store(
                        pl.reinterpret_view(source_hidden, pl.INT8), window, target_peer, [target_row, 0]
                    )
                    for stream in pl.range(HC_MULT):
                        source_stream = pl.load(source_residual, [source_row, stream * D], [1, D])
                        offset = (stream + 1) * D * 2
                        pld.tile.remote_store(
                            pl.reinterpret_view(source_stream, pl.INT8),
                            window,
                            target_peer,
                            [target_row, offset],
                        )
                    payload = pl.load(encoder_payload, [source_row, 0], [1, D])
                    pld.tile.remote_store(
                        pl.reinterpret_view(payload, pl.INT8),
                        window,
                        target_peer,
                        [target_row, (HC_MULT + 1) * D * 2],
                    )
                    scale_tile = pl.tile.create(
                        [1, REPLAY_SCALE_PAIRS], dtype=pl.INT16, target_memory=pl.Mem.Vec
                    )
                    for k in pl.range(REPLAY_SCALE_PAIRS):
                        pl.tile.write(scale_tile, [0, k], pl.read(encoder_scales, [k, source_row]))
                    source_scale_bytes = pl.reinterpret_view(scale_tile, pl.INT8)
                    pld.tile.remote_store(
                        source_scale_bytes, window, target_peer, [target_row, REPLAY_ACTIVATION_BYTES]
                    )
                    mix_tile = pl.tile.create([1, 32], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                    for k in pl.range(HC_MULT):
                        pl.tile.write(mix_tile, [0, k], pl.read(source_pre, [source_row, k]))
                        pl.tile.write(mix_tile, [0, HC_MULT + k], pl.read(source_post, [source_row, k]))
                    for k in pl.range(HC_MULT * HC_MULT):
                        pl.tile.write(mix_tile, [0, 2 * HC_MULT + k], pl.read(source_mix, [source_row, k]))
                    for k in pl.range(2 * HC_MULT + HC_MULT * HC_MULT, 32):
                        pl.tile.write(mix_tile, [0, k], 0.0)
                    source_mix_bytes = pl.reinterpret_view(mix_tile, pl.INT8)
                    pld.tile.remote_store(
                        source_mix_bytes,
                        window,
                        target_peer,
                        [target_row, REPLAY_ACTIVATION_BYTES + REPLAY_SCALE_BYTES],
                    )
        pl.system.fence()
    received = prefill_cp_ready(arrived, group_base, cp_rank, sent, TP_SIZE, epoch=1)
    workers = pl.max(1, pl.min(local_active, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="cp_replay_activations", deps=[received]) as activations:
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
                attn_payload = pl.store(
                    pl.reinterpret_view(payload_zero, pl.FP8E4M3FN), [row, 0], attn_payload
                )
            elif src // local_rows == cp_rank:
                off = src % local_rows
                q_hidden[row : row + 1, :] = encoder_hidden[off : off + 1, :]
                for stream in pl.range(HC_MULT):
                    col = stream * D
                    target_residual[row : row + 1, col : col + D] = source_residual[
                        off : off + 1, col : col + D
                    ]
                attn_payload[row : row + 1, :] = encoder_payload[off : off + 1, :]
            else:
                local_peer = group_base + cp_rank
                received_hidden = pld.tile.remote_load(window, local_peer, [row, 0], [1, D * 2])
                q_hidden = pl.store(pl.reinterpret_view(received_hidden, pl.BF16), [row, 0], q_hidden)
                for stream in pl.range(HC_MULT):
                    stream_offset = (stream + 1) * D * 2
                    received_stream = pld.tile.remote_load(
                        window, local_peer, [row, stream_offset], [1, D * 2]
                    )
                    target_residual = pl.store(
                        pl.reinterpret_view(received_stream, pl.BF16), [row, stream * D], target_residual
                    )
                data = pld.tile.remote_load(window, local_peer, [row, (HC_MULT + 1) * D * 2], [1, D])
                attn_payload = pl.store(pl.reinterpret_view(data, pl.FP8E4M3FN), [row, 0], attn_payload)
    with pl.spmd(1, name_hint="cp_replay_coefficients", deps=[received]) as coefficients:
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
                scale_bytes = pld.tile.remote_load(
                    window, peer, [row, REPLAY_ACTIVATION_BYTES], [1, REPLAY_SCALE_PAIRS * 2]
                )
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
    done = pl.system.task_dummy(deps=[activations, coefficients])
    return done


def golden_ulysses_q_all2all(shards: torch.Tensor) -> torch.Tensor:
    """Map [head rank, sequence rank * rows, width] to full-head sequence shards."""
    tp, rows, _ = shards.shape
    return shards.unflatten(1, (tp, rows // tp)).permute(1, 2, 0, 3).flatten(2)


def golden_ulysses_o_all2all(payload: torch.Tensor, scales: torch.Tensor):
    """Restore head ownership and keep the M16 padding of each scale plane."""
    tp = payload.shape[0]
    data = payload.unflatten(2, (tp, -1)).permute(2, 0, 1, 3).flatten(1, 2)
    pairs = scales.unflatten(1, (tp, -1)).permute(1, 2, 0, 3).flatten(2)
    return data.contiguous(), pairs.contiguous()


def golden_tp_reduce_scatter(partials: torch.Tensor) -> torch.Tensor:
    """Sum the sequence owners' BF16 partials with one final BF16 conversion."""
    tp, rows, _ = partials.shape
    result = torch.zeros_like(partials[0], dtype=torch.float32)
    for source in partials:
        result.add_(source.float())
    return result.bfloat16().unflatten(0, (tp, rows // tp))
