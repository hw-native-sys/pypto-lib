# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DeepSeek-V4.1 MoE with compact TP owner rows and mHC."""

import os
from pathlib import Path

import pypto.language as pl
import pypto.language.distributed as pld

from config import (
    DECODE_CAPACITY, EP_SIZE, FUSED_MOE, N_LOCAL_EXPERTS, PACKED_ROUTED_WEIGHTS, ROUTE_T_DYN, SLAB_T_DYN, T_DYN,
    TP1_COMPACT_RECV_MIN_ROWS, TP_SIZE, FLASH as M,
)
from expert_routed import expert_routed_scatter, grouped_decode_experts
from expert_shared import expert_shared_nz
from gate import gate_from_fp32, gate_normalized as npu_gate
from hc import hc_ffn_decode_mixes, hc_post, hc_pre
from o_proj import (
    decode_local_output_post_token, decode_local_tp_post, decode_tp_output_post_token, decode_tp_owned_rows_post,
    prefill_tp_gather_ffn_rows, prefill_tp_output_all_reduce,
)
from quant import _quantize_projection_activation_into_5120
from rmsnorm import decode_ffn_norm_gate_input, decode_rms_norm_owner_row, prefill_ffn_norm_quant, rms_norm_tiled


if EP_SIZE % TP_SIZE:
    raise ValueError(f"EP{EP_SIZE} must be divisible by TP{TP_SIZE}")


# model config
DECODE_MOE_LAYERS = M.num_hidden_layers
D = M.hidden_size
HC_MULT = M.hc_mult
HC_DIM = M.hc_dim
MIX_HC = M.mix_hc
N_EXPERTS = EP_SIZE * N_LOCAL_EXPERTS
TOPK = M.num_experts_per_tok
MOE_INTER = M.moe_intermediate_size
MX_GROUP = M.weight_block_size[0]


# EP transport layout
AUX_WIDTH = 8
ROUTE_WIDTH = 8
N_RANKS = EP_SIZE
N_LOCAL = N_LOCAL_EXPERTS
SIGNAL_PAD = 128  # 512-byte padded monotonic counter lane

# tiling
RECV_TILE = 16
PEER_MASK_WIDTH = 16
DISPATCH_COUNT_TILE = 128
WIDE_PEER_TILE = (N_LOCAL + 15) // 16 * 16
WIDE_TOTAL_TILE = 16
# Local owner rows are interleaved across TP ranks.  Panel copies amortize the
# wide hidden-vector transfer while keeping the temporary below the A3 vector
# buffer limit.
LOCAL_ROW_TILE = 8
COMBINE_TOKEN_TILE = 2


@pl.jit.inline(auto_scope=False)
def clear_moe_signals(
    completion_anchor: pl.Tensor,
    arrived: pld.DistributedTensor[[EP_SIZE, SIGNAL_PAD], pl.INT32],
    data_arrived: pld.DistributedTensor,
    combine_arrived: pld.DistributedTensor,
    anchor_indices: pl.constexpr,
    route_signals: pl.Scalar[pl.BOOL] = False,
):
    """Clear a completed entry's MoE arrival and round-release signals."""
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="moe_signal_clear", allow_early_resolve=False):
        anchor = pl.read(completion_anchor, anchor_indices)
        zero = pl.cast(0, pl.INT32)
        for peer in pl.range(EP_SIZE):
            pl.write(arrived, [peer, 0], zero)
            pl.write(data_arrived, [peer, 0, 0], zero)
            pl.write(combine_arrived, [peer, 0, 0], zero)
            pl.write(combine_arrived, [peer, 1, 0], zero)
            if TP_SIZE == 1 and route_signals:
                for expert in pl.range(2, N_LOCAL_EXPERTS):
                    pl.write(combine_arrived, [peer, expert, 0], zero)
        pl.write(completion_anchor, anchor_indices, anchor)
    return completion_anchor


@pl.jit.inline
def _publish_wide_route_counts(
    indices: pl.Tensor,
    route_slots: pl.Tensor,
    send_starts: pl.Tensor,
    send_totals: pl.Tensor,
    recv_meta: pld.DistributedTensor,
    arrived: pld.DistributedTensor[[N_RANKS, SIGNAL_PAD], pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
    my_rank: pl.Scalar[pl.INT32],
    moe_epoch: pl.Scalar[pl.INT32],
    ready: pl.Scalar[pl.TASK_ID],
    count_shards: pl.constexpr,
    local_experts: pl.constexpr = N_LOCAL_EXPERTS,
    top_k: pl.constexpr = TOPK,
):
    """Assign stable route slots per token block and publish expert counts by destination."""
    partial = pl.create_tensor([count_shards, N_RANKS * WIDE_PEER_TILE], dtype=pl.INT32)
    count_tiles = count_shards
    count_workers = pl.max(1, pl.min(count_tiles, pl.system.available_aiv_count()))
    with pl.spmd(count_workers, name_hint="dispatch_meta_count", deps=[ready], allow_early_resolve=False) as counted:
        count_worker = pl.tile.get_block_idx()
        for shard in pl.range(count_worker, count_tiles, count_workers):
            begin = shard * DISPATCH_COUNT_TILE
            active = pl.max(0, pl.min(DISPATCH_COUNT_TILE, num_tokens - begin))
            cursor = pl.array.create(N_RANKS * local_experts, pl.INT32)
            for expert in pl.range(N_RANKS * local_experts):
                cursor[expert] = 0
            ids = pl.tile.load(
                indices, [begin, 0], [DISPATCH_COUNT_TILE, ROUTE_WIDTH], valid_shape=[DISPATCH_COUNT_TILE, top_k],
            )
            slots = pl.tile.full([DISPATCH_COUNT_TILE, ROUTE_WIDTH], dtype=pl.INT32, value=0)
            for token in pl.range(active):
                for choice in pl.range(top_k):
                    expert_id = pl.tile.read(ids, [token, choice])
                    slot = cursor[expert_id]
                    pl.tile.write(slots, [token, choice], slot)
                    cursor[expert_id] = slot + 1
            pl.store(slots, [begin, 0], route_slots)
            shard_counts = pl.tile.full([1, N_RANKS * WIDE_PEER_TILE], dtype=pl.INT32, value=0)
            for dst in pl.range(N_RANKS):
                for local in pl.range(local_experts):
                    pl.tile.write(shard_counts, [0, dst * WIDE_PEER_TILE + local], cursor[dst * local_experts + local])
            pl.store(shard_counts, [shard, 0], partial)

    shard_starts = pl.reshape(send_starts, [count_shards, N_RANKS * WIDE_PEER_TILE])
    meta_stage = pl.create_tensor([N_RANKS, WIDE_PEER_TILE], dtype=pl.INT32)
    meta_tiles = N_RANKS
    meta_workers = pl.max(1, pl.min(meta_tiles, pl.system.available_aiv_count()))
    with pl.spmd(meta_workers, name_hint="dispatch_meta_publish", deps=[counted], allow_early_resolve=False) as published:
        meta_worker = pl.tile.get_block_idx()
        for peer in pl.range(meta_worker, meta_tiles, meta_workers):
            peer_counts = pl.tile.load(partial, [0, peer * WIDE_PEER_TILE], [count_shards, WIDE_PEER_TILE])
            offsets = pl.tile.full([count_shards, WIDE_PEER_TILE], dtype=pl.INT32, value=0)
            meta = pl.tile.full([1, WIDE_PEER_TILE], dtype=pl.INT32, value=0)
            total = pl.const(0, pl.INT32)
            for local in pl.range(local_experts):
                first = total
                for shard in pl.range(count_shards):
                    pl.tile.write(offsets, [shard, local], total)
                    total = total + pl.tile.read(peer_counts, [shard, local])
                pl.tile.write(meta, [0, local], total - first)
            pl.store(offsets, [0, peer * WIDE_PEER_TILE], shard_starts)
            pl.store(meta, [peer, 0], meta_stage)
            pl.write(send_totals, [peer * WIDE_TOTAL_TILE], total)
            pld.tensor.put(
                dst=recv_meta, peer=peer, src=meta_stage,
                dst_offsets=[my_rank, 0], src_offsets=[peer, 0], shape=[1, local_experts],
            )
            if peer != my_rank:
                pld.system.notify(target=arrived, peer=peer, offsets=[my_rank, 0], value=moe_epoch, op=pld.NotifyOp.Set)
    return published


@pl.jit.inline
def _finalize_dispatch_counts(
    recv_meta: pld.DistributedTensor,
    recv_meta_local: pl.Tensor,
    recv_starts: pl.Tensor,
    recv_count_out: pl.Tensor,
    source_mask: pl.Scalar[pl.INDEX],
    ready: pl.Array[2, pl.TASK_ID],
    prefill: pl.constexpr,
    local_experts: pl.constexpr = N_LOCAL_EXPERTS,
    top_k: pl.constexpr = TOPK,
):
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="dispatch_meta_finalize",
               deps=[ready], allow_early_resolve=True) as finalized:
        source_prefix = pl.array.create(N_RANKS, pl.INT32)
        for src in pl.range(N_RANKS):
            source_prefix[src] = 0
        expert_prefix = pl.const(0, pl.INT32)
        for e in pl.range(local_experts):
            acc = pl.const(0, pl.INT32)
            pending_sources = source_mask
            for src in pl.range(N_RANKS):
                active_source = pending_sources % 2 != 0
                pending_sources = pending_sources // 2
                count = pl.const(0, pl.INT32)
                if prefill or active_source:
                    count = pl.read(recv_meta, [src, e])
                pl.write(recv_meta_local, [src, e], count)
                pl.write(recv_starts, [src, e], source_prefix[src])
                source_prefix[src] = source_prefix[src] + count
                acc = acc + count
            pl.write(recv_count_out, [e, 0], acc)
            pl.write(recv_count_out, [e, 1], expert_prefix)
            expert_prefix = expert_prefix + pl.cast((acc + 15) // 16 * 16, pl.INT32)
    return finalized


@pl.jit.inline
def dispatch(
    indices: pl.Tensor,
    x_norm_mx: pl.Tensor[[SLAB_T_DYN, D], pl.INT8],
    x_norm_scale: pl.Tensor[[1, SLAB_T_DYN], pl.FP32],
    weights: pl.Tensor,
    recv_scale_out: pl.Tensor,
    recv_weight_out: pl.Tensor,
    recv_route_out: pl.Tensor,
    recv_count_out: pl.Tensor,
    recv_meta_local: pl.Tensor,
    recv_meta: pld.DistributedTensor,
    recv_x: pld.DistributedTensor,
    recv_weights: pld.DistributedTensor,
    arrived: pld.DistributedTensor[[N_RANKS, SIGNAL_PAD], pl.INT32],
    data_arrived: pld.DistributedTensor,
    num_tokens: pl.Scalar[pl.INT32],
    my_rank: pl.Scalar[pl.INT32],
    moe_epoch: pl.Scalar[pl.INT32],
    reuse_deps: pl.Array[1, pl.TASK_ID],
    prefill: pl.constexpr,
    slab_rows: pl.constexpr,
    count_shards: pl.constexpr,
    source_mask: pl.Scalar[pl.INDEX] = 0,
    local_experts: pl.constexpr = N_LOCAL_EXPERTS,
    top_k: pl.constexpr = TOPK,
):
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="moe_reuse_wait", deps=[reuse_deps]) as _reuse_tid:
        _anchor = pl.read(indices, [0, 0])
    rows_per_rank = slab_rows * top_k
    send_starts = pl.create_tensor([count_shards * N_RANKS, WIDE_PEER_TILE], dtype=pl.INT32)
    route_slots = pl.create_tensor([slab_rows, ROUTE_WIDTH], dtype=pl.INT32)
    send_totals = pl.create_tensor([N_RANKS * WIDE_TOTAL_TILE], dtype=pl.INT32)
    meta_stage = pl.create_tensor([N_RANKS, local_experts], dtype=pl.INT32)
    meta_tids = pl.array.create(1, pl.TASK_ID)
    if count_shards > 1:
        counted = _publish_wide_route_counts(
            indices, route_slots, send_starts, send_totals, recv_meta, arrived,
            num_tokens, my_rank, moe_epoch, _reuse_tid, count_shards,
            local_experts=local_experts, top_k=top_k)
        meta_tids[0] = counted
    else:
        # Stage per-destination route counts and publish them immediately for Prefill.
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="dispatch_meta_publish",
                   deps=[_reuse_tid], allow_early_resolve=True) as published:
            active_tokens = pl.cast(num_tokens, pl.INDEX)
            if active_tokens < 0:
                active_tokens = pl.cast(0, pl.INDEX)
            if active_tokens > slab_rows:
                active_tokens = pl.cast(slab_rows, pl.INDEX)

            if prefill or active_tokens > 0:
                # Count how many routes land in each (dst, loc_e) lane (no payload move).
                cursor = pl.array.create(N_RANKS * local_experts, pl.INT32)
                for d in pl.range(N_RANKS):
                    for e in pl.range(local_experts):
                        cursor[d * local_experts + e] = 0
                indices_tile = pl.tile.load(indices, [0, 0], [slab_rows, ROUTE_WIDTH], valid_shape=[slab_rows, top_k])
                slot_tile = pl.tile.full([slab_rows, ROUTE_WIDTH], dtype=pl.INT32, value=0)
                for t in pl.range(active_tokens):
                    for k in pl.range(top_k):
                        eid = pl.tile.read(indices_tile, [t, k])
                        slot = cursor[eid]
                        pl.tile.write(slot_tile, [t, k], slot)
                        cursor[eid] = slot + 1
                pl.store(slot_tile, [0, 0], route_slots)

                meta_tile = pl.tile.full([1, (local_experts + 7) // 8 * 8], dtype=pl.INT32, value=0)
                for dst in pl.range(N_RANKS):
                    prefix = pl.const(0, pl.INT32)
                    for e in pl.range(local_experts):
                        count = cursor[dst * local_experts + e]
                        pl.write(send_starts, [dst, e], prefix)
                        pl.tile.write(meta_tile, [0, e], count)
                        prefix = prefix + count
                    meta_valid = pl.tile.set_validshape(meta_tile, 1, local_experts)
                    meta_stage = pl.store(meta_valid, [dst, 0], meta_stage)
                    if prefill:
                        pld.tensor.put(
                            dst=recv_meta, peer=dst, src=meta_stage,
                            dst_offsets=[my_rank, 0], src_offsets=[dst, 0], shape=[1, local_experts],
                        )
                    pl.write(send_totals, [dst * WIDE_TOTAL_TILE], prefix)
                    if prefill and dst != my_rank:
                        pld.system.notify(
                            target=arrived, peer=dst, offsets=[my_rank, 0],
                            value=moe_epoch, op=pld.NotifyOp.Set,
                        )
            else:
                for dst in pl.range(N_RANKS):
                    pl.write(send_totals, [dst * WIDE_TOTAL_TILE], pl.cast(0, pl.INT32))
        meta_tids[0] = published
    _count_tid = meta_tids[0]

    recv_starts = pl.create_tensor([N_RANKS, local_experts], dtype=pl.INT32)
    finalized = pl.array.create(1, pl.TASK_ID)
    meta_ready = pl.array.create(2, pl.TASK_ID)
    if prefill:
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="dispatch_meta_wait") as _meta_wait_tid:
            for src in pl.range(N_RANKS):
                if src != my_rank:
                    pld.system.defer_wait(
                        signal=arrived, offsets=[src, 0],
                        expected=moe_epoch, cmp=pld.WaitCmp.Ge,
                    )
        meta_ready[0] = _count_tid
        meta_ready[1] = _meta_wait_tid
        finalized[0] = _finalize_dispatch_counts(
            recv_meta, recv_meta_local, recv_starts, recv_count_out,
            source_mask, meta_ready, prefill,
            local_experts=local_experts, top_k=top_k)

    recv_rows = pl.cast(N_RANKS * rows_per_rank + local_experts * RECV_TILE, pl.INDEX)
    if prefill and TP_SIZE == 1 and slab_rows >= TP1_COMPACT_RECV_MIN_ROWS:
        # Offsets are exclusive prefixes of tile-rounded counts, including
        # empty experts. The last expert's aligned end covers the full gather.
        last_start = pl.cast(pl.read(recv_count_out, [local_experts - 1, 1]), pl.INDEX)
        last_count = pl.cast(pl.read(recv_count_out, [local_experts - 1, 0]), pl.INDEX)
        last_padded = (last_count + RECV_TILE - 1) // RECV_TILE * RECV_TILE
        recv_rows = pl.max(RECV_TILE, last_start + last_padded)
    recv_x_out = pl.create_tensor([recv_rows, D], dtype=pl.INT8)
    send_aux = pl.create_tensor([N_RANKS * rows_per_rank, AUX_WIDTH], dtype=pl.FP32)
    active_tokens = pl.max(0, pl.min(num_tokens, slab_rows))
    workers = pl.max(1, pl.min(active_tokens, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="dispatch_pack", deps=[_count_tid], allow_early_resolve=False) as _pack_tid:
        worker = pl.tile.get_block_idx()
        for token in pl.range(worker, active_tokens, workers):
            # A token has TOPK destinations, but the quantized hidden vector
            # is shared by all of them. Load it once and reuse the tile for
            # each destination-major staging row.
            source = pl.load(x_norm_mx, [token, 0], [1, D])
            factor = pl.read(x_norm_scale, [0, token])
            for choice in pl.range(top_k):
                route = token * top_k + choice
                eid = pl.read(indices, [token, choice])
                dst = eid // local_experts
                slot = pl.read(route_slots, [token, choice])
                if count_shards > 1:
                    shard = token // DISPATCH_COUNT_TILE
                    start = pl.read(send_starts, [shard * N_RANKS + dst, eid % local_experts])
                else:
                    start = pl.read(send_starts, [dst, eid % local_experts])
                row = dst * rows_per_rank + start + slot
                weight = pl.read(weights, [token, choice])
                metadata = pl.tile.full([1, AUX_WIDTH], dtype=pl.FP32, value=0.0)
                pl.tile.write(metadata, [0, 0], weight)
                pl.tile.write(metadata, [0, 1], factor)
                pl.tile.write(metadata, [0, 2], pl.cast(pl.cast(route, pl.INT32), pl.FP32))
                pl.store(metadata, [row, 0], send_aux)
                if prefill:
                    pl.store(source, [row, 0], recv_x)
                else:
                    pl.store(source, [row, 0], recv_x_out)

    # The receiver computes the same expert prefixes from recv_meta.  One
    # transfer per destination therefore replaces one transfer per route.
    push_tiles = N_RANKS
    push_workers = pl.max(1, pl.min(push_tiles, pl.system.available_aiv_count()))
    with pl.spmd(push_workers, name_hint="dispatch_push", deps=[_pack_tid], allow_early_resolve=False) as _push_tid:
        push_worker = pl.tile.get_block_idx()
        for dst in pl.range(push_worker, push_tiles, push_workers):
            total = pl.cast(pl.read(send_totals, [dst * WIDE_TOTAL_TILE]), pl.INDEX)
            if total > 0:
                source_base = pl.cast(dst * rows_per_rank, pl.INDEX)
                destination_base = pl.cast(my_rank * rows_per_rank, pl.INDEX)
                if not prefill:
                    pld.tensor.put(
                        dst=recv_x, peer=dst, src=recv_x_out,
                        dst_offsets=[destination_base, 0], src_offsets=[source_base, 0],
                        shape=[total, D], chunk_rows=RECV_TILE,
                    )
                pld.tensor.put(
                    dst=recv_weights, peer=dst, src=send_aux,
                    dst_offsets=[destination_base, 0], src_offsets=[source_base, 0],
                    shape=[total, AUX_WIDTH], chunk_rows=RECV_TILE,
                )
            # Each active Decode source publishes count rows, including zero-route destinations.
            if not prefill and active_tokens > 0:
                pld.tensor.put(
                    dst=recv_meta, peer=dst, src=meta_stage,
                    dst_offsets=[my_rank, 0], src_offsets=[dst, 0], shape=[1, local_experts],
                )
                if dst != my_rank:
                    pld.system.notify(
                        target=data_arrived, peer=dst, offsets=[my_rank, 0, 0],
                        value=moe_epoch, op=pld.NotifyOp.Set,
                    )

    publish_deps = pl.array.create(1, pl.TASK_ID)
    if prefill:
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="dispatch_publish_epoch", deps=[_push_tid],
                   allow_early_resolve=False) as _publish_tid:
            for dst in pl.range(N_RANKS):
                if dst != my_rank:
                    pld.system.notify(
                        target=data_arrived, peer=dst, offsets=[my_rank, 0, 0],
                        value=moe_epoch, op=pld.NotifyOp.Set,
                    )
        publish_deps[0] = _publish_tid
    else:
        publish_deps[0] = _push_tid

    with pl.at(level=pl.Level.CORE_GROUP, name_hint="dispatch_wait", deps=[publish_deps]) as _wait_tid:
        pending_sources = source_mask
        for src in pl.range(N_RANKS):
            active_source = pending_sources % 2 != 0
            pending_sources = pending_sources // 2
            if src != my_rank and (prefill or active_source):
                pld.system.defer_wait(
                    signal=data_arrived, offsets=[src, 0, 0],
                    expected=moe_epoch, cmp=pld.WaitCmp.Ge,
                )

    if not prefill:
        # Local puts complete with the push; remote puts complete with the data epoch.
        meta_ready[0] = _push_tid
        meta_ready[1] = _wait_tid
        finalized[0] = _finalize_dispatch_counts(
            recv_meta, recv_meta_local, recv_starts, recv_count_out,
            source_mask, meta_ready, prefill,
            local_experts=local_experts, top_k=top_k)
    _meta_tid = finalized[0]

    # Gather aligned row tiles into compact expert buffers.
    gather_tids = pl.array.create(local_experts, pl.TASK_ID)
    for e in pl.parallel(local_experts):
        gather_tids[e] = _wait_tid
        expert_rows = pl.cast(pl.read(recv_count_out, [e, 0]), pl.INDEX)
        expert_tiles = (expert_rows + RECV_TILE - 1) // RECV_TILE
        if expert_tiles > 0:
            gather_tiles = expert_tiles
            gather_workers = pl.max(1, pl.min(gather_tiles, pl.system.available_aiv_count()))
            with pl.spmd(gather_workers, name_hint="dispatch_gather", deps=[_wait_tid, _push_tid, _meta_tid],
                         allow_early_resolve=False) as gather_tid:
                gather_worker = pl.tile.get_block_idx()
                for gather_tile in pl.range(gather_worker, gather_tiles, gather_workers):
                    tile_row = gather_tile * RECV_TILE
                    tile_end = pl.min(tile_row + RECV_TILE, expert_rows)
                    gathered_scale = pl.tile.full([1, RECV_TILE], dtype=pl.FP32, value=0.0)
                    gathered_weight = pl.tile.full([1, RECV_TILE], dtype=pl.FP32, value=0.0)
                    gathered_route = pl.tile.full([1, RECV_TILE], dtype=pl.INT32, value=0)
                    e_base_row = pl.cast(pl.read(recv_count_out, [e, 1]), pl.INDEX)
                    source_begin = pl.cast(0, pl.INDEX)
                    for src in pl.range(N_RANKS):
                        source_count = pl.read(recv_meta_local, [src, e])
                        source_rows = pl.cast(source_count, pl.INDEX)
                        source_end = source_begin + source_rows
                        expert_start = pl.cast(pl.read(recv_starts, [src, e]), pl.INDEX)
                        src_base_row = src * rows_per_rank + expert_start
                        gather_begin = pl.max(tile_row, source_begin)
                        gather_end = pl.min(tile_end, source_end)
                        # Rows for one source/expert lane are contiguous in the
                        # transport window. Load their hidden payload once per
                        # panel and keep the route metadata scalar path below.
                        gather_rows = gather_end - gather_begin
                        if gather_rows > 0:
                            out_row = e_base_row + gather_begin
                            if prefill:
                                # Each source stages hidden rows by destination and local expert.
                                source_row = my_rank * rows_per_rank + expert_start + gather_begin - source_begin
                                pld.tensor.get(
                                    dst=recv_x_out, peer=src, src=recv_x,
                                    dst_offsets=[out_row, 0], src_offsets=[source_row, 0],
                                    shape=[gather_rows, D], chunk_rows=RECV_TILE,
                                )
                            else:
                                in_row = src_base_row + gather_begin - source_begin
                                recv_x_raw = pl.load(recv_x, [in_row, 0], [RECV_TILE, D], valid_shape=[gather_rows, D])
                                pl.store(recv_x_raw, [out_row, 0], recv_x_out)
                        for out_col in pl.range(gather_begin, gather_end):
                            in_row = src_base_row + out_col - source_begin
                            out_row = e_base_row + out_col
                            factor = pl.read(recv_weights, [in_row, 1])
                            pl.tile.write(gathered_scale, [0, out_col - tile_row], factor)
                            recv_weight = pl.read(recv_weights, [in_row, 0])
                            pl.tile.write(gathered_weight, [0, out_col - tile_row], recv_weight)
                            recv_route = pl.cast(pl.read(recv_weights, [in_row, 2]), pl.INT32)
                            return_address = pl.cast(src * rows_per_rank, pl.INT32) + recv_route
                            pl.tile.write(gathered_route, [0, out_col - tile_row], return_address)
                        source_begin = source_end
                    recv_weight_out = pl.store(gathered_weight, [0, e_base_row + tile_row], recv_weight_out)
                    recv_route_out = pl.store(gathered_route, [0, e_base_row + tile_row], recv_route_out)
                    recv_scale_out = pl.store(gathered_scale, [0, e_base_row + tile_row], recv_scale_out)
            gather_tids[e] = gather_tid
    ready = pl.system.task_dummy(deps=[_wait_tid, _push_tid, _meta_tid, gather_tids])
    return ready, recv_x_out


@pl.jit.inline
def _defer_route(
    combine_arrived: pld.DistributedTensor,
    expert_id: pl.Scalar[pl.INT32],
    my_rank: pl.Scalar[pl.INT32],
    moe_epoch: pl.Scalar[pl.INT32],
):
    src = expert_id // N_LOCAL
    if src != my_rank:
        pld.system.defer_wait(
            signal=combine_arrived, offsets=[src, expert_id % N_LOCAL, 0],
            expected=moe_epoch, cmp=pld.WaitCmp.Ge,
        )


@pl.jit.inline
def combine_scattered(
    shared_output: pl.Tensor[[SLAB_T_DYN, D], pl.BF16],
    ffn_out: pl.Tensor[[SLAB_T_DYN, D], pl.BF16],
    routed_output: pld.DistributedTensor[[ROUTE_T_DYN, D], pl.BF16],
    combine_arrived: pld.DistributedTensor,
    scatter_done: pl.Scalar[pl.TASK_ID],
    num_tokens: pl.Scalar[pl.INT32],
    my_rank: pl.Scalar[pl.INT32],
    moe_epoch: pl.Scalar[pl.INT32],
    indices: pl.Tensor,
    prefill: pl.constexpr,
    route_signals: pl.Scalar[pl.BOOL],
    local_experts: pl.constexpr = N_LOCAL_EXPERTS,
    top_k: pl.constexpr = TOPK,
):
    wait_deps = pl.array.create(1, pl.TASK_ID)
    if not prefill and TP_SIZE == 1 and route_signals:
        if num_tokens > 0:
            with pl.at(level=pl.Level.CORE_GROUP, name_hint="combine_wait_routes",
                       deps=[scatter_done]) as routes_ready:
                # A deferred waiter must read all route IDs before it
                # registers its first condition.
                e0 = pl.read(indices, [0, 0])
                e1 = pl.read(indices, [0, 1])
                e2 = pl.read(indices, [0, 2])
                e3 = pl.read(indices, [0, 3])
                e4 = pl.read(indices, [0, 4])
                e5 = pl.read(indices, [0, 5])
                _defer_route(combine_arrived, e0, my_rank, moe_epoch)
                _defer_route(combine_arrived, e1, my_rank, moe_epoch)
                _defer_route(combine_arrived, e2, my_rank, moe_epoch)
                _defer_route(combine_arrived, e3, my_rank, moe_epoch)
                _defer_route(combine_arrived, e4, my_rank, moe_epoch)
                _defer_route(combine_arrived, e5, my_rank, moe_epoch)
            wait_deps[0] = routes_ready
        else:
            wait_deps[0] = scatter_done
    else:
        notify_workers = pl.min(N_RANKS, pl.system.available_aiv_count())
        with pl.spmd(notify_workers, name_hint="combine_notify", deps=[scatter_done],
                     allow_early_resolve=False) as notify_tid:
            worker = pl.tile.get_block_idx()
            for peer in pl.range(worker, N_RANKS, notify_workers):
                if peer != my_rank:
                    pld.system.notify(
                        target=combine_arrived, peer=peer, offsets=[my_rank, 0, 0],
                        value=moe_epoch, op=pld.NotifyOp.Set,
                    )

        with pl.at(level=pl.Level.CORE_GROUP, name_hint="combine_wait", deps=[notify_tid]) as all_ready:
            for src in pl.range(N_RANKS):
                if src != my_rank:
                    pld.system.defer_wait(
                        signal=combine_arrived, offsets=[src, 0, 0],
                        expected=moe_epoch, cmp=pld.WaitCmp.Ge,
                    )
        wait_deps[0] = all_ready

    # Wait for local and peer routed-output stores. A two-token panel keeps the
    # token-major routed rows contiguous while amortizing the 5120-wide loads.
    slab_rows = pl.tensor.dim(ffn_out, 0)
    active_rows = pl.max(0, pl.min(slab_rows, num_tokens))
    combine_tiles = (active_rows + COMBINE_TOKEN_TILE - 1) // COMBINE_TOKEN_TILE
    combine_workers = pl.max(1, pl.min(combine_tiles, pl.system.available_aiv_count()))
    with pl.spmd(combine_workers, name_hint="combine_reduce", deps=[wait_deps]) as _reduce_tid:
        combine_worker = pl.tile.get_block_idx()
        for block in pl.range(combine_worker, combine_tiles, combine_workers):
            t0 = block * COMBINE_TOKEN_TILE
            valid_rows = pl.min(COMBINE_TOKEN_TILE, active_rows - t0)
            if valid_rows > 0:
                shared_rows = pl.load(shared_output, [t0, 0], [COMBINE_TOKEN_TILE, D])
                routed_rows = pl.load(
                    routed_output,
                    [t0 * top_k, 0],
                    [COMBINE_TOKEN_TILE * top_k, D],
                )
                for lane in pl.range(COMBINE_TOKEN_TILE):
                    if lane < valid_rows:
                        shared_row = pl.tile.slice(shared_rows, [1, D], [lane, 0])
                        acc = pl.cast(shared_row, target_type=pl.FP32)
                        route_base = lane * top_k
                        for k in pl.range(top_k):
                            routed_row = pl.tile.slice(
                                routed_rows, [1, D], [route_base + k, 0],
                            )
                            acc = pl.add(acc, pl.cast(routed_row, target_type=pl.FP32))
                        ffn_row = pl.cast(acc, target_type=pl.BF16, mode="rint")
                        ffn_out = pl.store(ffn_row, [t0 + lane, 0], ffn_out)
    return _reduce_tid


@pl.jit.inline
def _local_token_count(num_tokens: pl.Scalar[pl.INT32], tp_rank: pl.Scalar[pl.INT32]):
    """Map the replicated TP token prefix to this rank's compact local prefix."""
    # Native INDEX scalar for local row counts and addresses.
    return (num_tokens + TP_SIZE - 1 - tp_rank) // TP_SIZE


@pl.jit.inline
def _compact_local_tokens(
    source: pl.Tensor[[T_DYN, D], pl.BF16],
    compact: pl.Tensor[[T_DYN, D], pl.BF16],
    num_tokens: pl.Scalar[pl.INT32],
    tp_rank: pl.Scalar[pl.INT32],
):
    """Pack this TP rank's interleaved owner rows into the local-token ABI prefix."""
    local_tokens = _local_token_count(num_tokens, tp_rank)
    compact_rows = pl.tensor.dim(compact, 0)
    compact_blocks = (compact_rows + LOCAL_ROW_TILE - 1) // LOCAL_ROW_TILE
    compact_tiles = compact_blocks
    compact_workers = pl.max(1, pl.min(compact_tiles, pl.system.available_aiv_count()))
    with pl.spmd(compact_workers, name_hint="prefill_moe_compact"):
        compact_worker = pl.tile.get_block_idx()
        for block in pl.range(compact_worker, compact_tiles, compact_workers):
            row0 = block * LOCAL_ROW_TILE
            rows = pl.min(LOCAL_ROW_TILE, pl.max(local_tokens - row0, 0))
            value = pl.tile.full([LOCAL_ROW_TILE, D], dtype=pl.BF16, value=0.0)
            for lane in pl.range(LOCAL_ROW_TILE):
                row = row0 + lane
                if row < local_tokens:
                    source_row = row * TP_SIZE + tp_rank
                    value[lane : lane + 1, :] = pl.tile.load(source, [source_row, 0], [1, D])
            pl.tile.store(
                pl.set_validshape(value, rows, D),
                [row0, 0],
                compact,
                shapes=[LOCAL_ROW_TILE, D],
            )
    return compact


@pl.jit.inline
def prepare_prefill_routes(
    source: pl.Tensor,
    norm_weight: pl.Tensor,
    gate_weight: pl.Tensor,
    correction_bias: pl.Tensor,
    normed: pl.Tensor,
    payload: pl.Tensor,
    scales: pl.Tensor,
    indices: pl.Tensor,
    weights: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    tp_rank: pl.Scalar[pl.INT32],
    capacity: pl.constexpr,
    local_experts: pl.constexpr = N_LOCAL_EXPERTS,
    top_k: pl.constexpr = TOPK,
):
    """Normalize and route the layer's interleaved TP owner rows."""
    local_tokens = _local_token_count(num_tokens, tp_rank)
    if local_tokens > 0:
        gate_input = pl.create_tensor([capacity, D], dtype=pl.FP32)
        row_scales = pl.reshape(scales, [capacity, 1])
        prefill_ffn_norm_quant(source, norm_weight, normed, payload, row_scales, gate_input, local_tokens, tp_rank, capacity)
        gate_from_fp32(gate_input, gate_weight, correction_bias, local_tokens, indices, weights, capacity, decode=False, n_experts=local_experts * EP_SIZE, top_k=top_k)


@pl.jit.inline
def _decode_ffn_owner_norm(
    source: pl.Tensor[[T_DYN, D], pl.BF16],
    norm_weight: pl.Tensor[[D], pl.BF16],
    output: pl.Tensor[[SLAB_T_DYN, D], pl.BF16],
    num_tokens: pl.Scalar[pl.INT32],
    tp_rank: pl.Scalar[pl.INT32],
    local_tokens: pl.Scalar[pl.INDEX],
):
    """Normalize the owner rows, reading a lone row directly from mHC output."""
    if local_tokens == 1:
        decode_rms_norm_owner_row(source, norm_weight, output, tp_rank)
    else:
        slab_rows = pl.tensor.dim(output, 0)
        compact = pl.create_tensor([slab_rows, D], dtype=pl.BF16)
        _compact_local_tokens(source, compact, num_tokens, tp_rank)
        norm_tiles = (local_tokens + 7) // 8
        norm_workers = pl.max(1, pl.min(norm_tiles, pl.system.available_aiv_count()))
        for norm_worker in pl.spmd(norm_workers, name_hint="rms_norm"):
            for block in pl.range(norm_worker, norm_tiles, norm_workers):
                rms_norm_tiled(compact, norm_weight, output, block, local_tokens, output_fp32=False, compensated=False)


@pl.jit.inline
def _scatter_local_tokens(
    compact: pl.Tensor[[T_DYN, D], pl.BF16],
    output: pl.Tensor[[T_DYN, D], pl.BF16],
    num_tokens: pl.Scalar[pl.INT32],
    tp_rank: pl.Scalar[pl.INT32],
    compact_ready: pl.Scalar[pl.TASK_ID],
):
    """Scatter compact local MoE rows back into the original TP token positions."""
    local_tokens = _local_token_count(num_tokens, tp_rank)
    blocks = (local_tokens + LOCAL_ROW_TILE - 1) // LOCAL_ROW_TILE
    workers = pl.max(1, pl.min(blocks, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="prefill_moe_scatter", deps=[compact_ready]):
        worker = pl.tile.get_block_idx()
        for block in pl.range(worker, blocks, workers):
            row0 = block * LOCAL_ROW_TILE
            rows = pl.min(LOCAL_ROW_TILE, local_tokens - row0)
            value = pl.tile.load(compact, [row0, 0], [LOCAL_ROW_TILE, D])
            for lane in pl.range(LOCAL_ROW_TILE):
                if lane < rows:
                    row = row0 + lane
                    pl.tile.store(
                        pl.tile.slice(value, [1, D], [lane, 0]),
                        [row * TP_SIZE + tp_rank, 0],
                        output,
                        shapes=[1, D],
                    )
    return output


@pl.jit.inline(auto_scope=False)
def dispatch_decode_pair(
    indices: pl.Tensor,
    x: pl.Tensor,
    scales: pl.Tensor,
    weights: pl.Tensor,
    scale_out: pl.Tensor,
    weight_out: pl.Tensor,
    routes_out: pl.Tensor,
    counts_out: pl.Tensor,
    recv_meta: pld.DistributedTensor,
    recv_x: pld.DistributedTensor,
    recv_aux: pld.DistributedTensor,
    arrived: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    reuse_deps: pl.Array[1, pl.TASK_ID],
    peers: pl.constexpr,
    experts: pl.constexpr,
    slab_rows: pl.constexpr,
    top_k: pl.constexpr = TOPK,
):
    rows_per_rank = slab_rows * top_k
    ids = pl.create_tensor([1, experts], dtype=pl.INT32)
    aux = pl.create_tensor([2, AUX_WIDTH], dtype=pl.FP32)
    masks = pl.create_tensor([1, PEER_MASK_WIDTH], dtype=pl.INT32)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="dispatch_pair_stage",
               deps=[reuse_deps], allow_early_resolve=False) as staged:
        masks_tile = pl.tile.full([1, PEER_MASK_WIDTH], dtype=pl.INT32, value=0)
        ids_tile = pl.tile.full([1, experts], dtype=pl.INT32, value=-1)
        for token in pl.range(2):
            aux_tile = pl.tile.full([1, AUX_WIDTH], dtype=pl.FP32, value=0.0)
            for choice in pl.range(top_k):
                eid = pl.read(indices, [token, choice])
                dst = eid // experts
                mask = pl.tile.read(masks_tile, [0, dst])
                if token == 0:
                    pl.tile.write(masks_tile, [0, dst], pl.const(1, pl.INT32))
                elif mask < 2:
                    pl.tile.write(masks_tile, [0, dst], pl.cast(mask + 2, pl.INT32))
                pl.tile.write(ids_tile, [0, token * top_k + choice], eid)
                pl.tile.write(aux_tile, [0, choice], pl.read(weights, [token, choice]))
            pl.tile.write(aux_tile, [0, top_k], pl.read(scales, [0, token]))
            pl.store(aux_tile, [token, 0], aux)
        pl.store(masks_tile, [0, 0], masks)
        pl.store(ids_tile, [0, 0], ids)

    workers = pl.min(peers, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="dispatch_pair_push", deps=[staged], allow_early_resolve=False) as pushed:
        worker = pl.tile.get_block_idx()
        for dst in pl.range(worker, peers, workers):
            mask = pl.read(masks, [0, dst])
            if mask != 0:
                first = pl.cast(mask == 2, pl.INDEX)
                transfer_rows = 1 + pl.cast(mask == 3, pl.INDEX)
                offset = rank * rows_per_rank + first
                pld.tensor.put(dst=recv_x, peer=dst, src=x, dst_offsets=[offset, 0],
                               src_offsets=[first, 0], shape=[transfer_rows, D], chunk_rows=2)
                pld.tensor.put(dst=recv_aux, peer=dst, src=aux, dst_offsets=[offset, 0],
                               src_offsets=[first, 0], shape=[transfer_rows, AUX_WIDTH], chunk_rows=2)
            pld.tensor.put(dst=recv_meta, peer=dst, src=ids, dst_offsets=[rank, 0],
                           src_offsets=[0, 0], shape=[1, experts], chunk_rows=1)
            if dst != rank:
                pld.system.notify(target=arrived, peer=dst, offsets=[rank, 0, 0],
                                  value=epoch, op=pld.NotifyOp.Set)

    with pl.at(level=pl.Level.CORE_GROUP, name_hint="dispatch_pair_wait", deps=[pushed]) as ready:
        for src in pl.range(peers):
            if src != rank:
                pld.system.defer_wait(signal=arrived, offsets=[src, 0, 0], expected=epoch, cmp=pld.WaitCmp.Ge)

    route_stride = 2 * peers
    plan = pl.create_tensor([experts, route_stride], dtype=pl.INT32)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="dispatch_pair_plan", deps=[ready],
               allow_early_resolve=False) as planned:
        count = pl.array.create(experts, pl.INT32)
        for expert in pl.range(experts):
            count[expert] = 0
        # Gate produces unique expert IDs within each token. An expert can
        # therefore receive at most one route per token across all sources.
        for src in pl.range(peers):
            for slot in pl.range(2 * top_k):
                eid = pl.read(recv_meta, [src, slot])
                if eid // experts == rank:
                    expert = eid % experts
                    cursor = count[expert]
                    pl.write(plan, [expert, cursor], pl.cast(src * rows_per_rank + slot, pl.INT32))
                    count[expert] = pl.cast(cursor + 1, pl.INT32)
        prefix = pl.cast(0, pl.INT32)
        for expert in pl.range(experts):
            expert_count = count[expert]
            pl.write(counts_out, [expert, 0], expert_count)
            pl.write(counts_out, [expert, 1], prefix)
            prefix = prefix + pl.cast((expert_count + RECV_TILE - 1) // RECV_TILE * RECV_TILE, pl.INT32)

    last = experts - 1
    last_start = pl.cast(pl.read(counts_out, [last, 1]), pl.INDEX)
    last_count = pl.cast(pl.read(counts_out, [last, 0]), pl.INDEX)
    recv_rows = pl.max(RECV_TILE, last_start + (last_count + RECV_TILE - 1) // RECV_TILE * RECV_TILE)
    x_out = pl.create_tensor([recv_rows, D], dtype=pl.INT8)
    tiles = experts * ((route_stride + RECV_TILE - 1) // RECV_TILE)
    gather_workers = pl.min(tiles, pl.system.available_aiv_count())
    with pl.spmd(gather_workers, name_hint="dispatch_pair_gather", deps=[planned],
                 allow_early_resolve=False) as gathered:
        worker = pl.tile.get_block_idx()
        for block in pl.range(worker, tiles, gather_workers):
            expert = block % experts
            first = block // experts * RECV_TILE
            rows = pl.cast(pl.read(counts_out, [expert, 0]), pl.INDEX)
            if first < rows:
                start = pl.cast(pl.read(counts_out, [expert, 1]), pl.INDEX)
                scale_tile = pl.tile.full([1, RECV_TILE], dtype=pl.FP32, value=0.0)
                weight_tile = pl.tile.full([1, RECV_TILE], dtype=pl.FP32, value=0.0)
                route_tile = pl.tile.full([1, RECV_TILE], dtype=pl.INT32, value=0)
                for row in pl.range(first, pl.min(first + RECV_TILE, rows)):
                    addr = pl.read(plan, [expert, row])
                    src = addr // rows_per_rank
                    slot = addr % rows_per_rank
                    offset = src * rows_per_rank + slot // top_k
                    hidden = pl.load(recv_x, [offset, 0], [1, D])
                    x_out = pl.store(hidden, [start + row, 0], x_out)
                    pl.tile.write(scale_tile, [0, row - first], pl.read(recv_aux, [offset, top_k]))
                    pl.tile.write(weight_tile, [0, row - first], pl.read(recv_aux, [offset, slot % top_k]))
                    pl.tile.write(route_tile, [0, row - first], addr)
                pl.store(scale_tile, [0, start + first], scale_out)
                pl.store(weight_tile, [0, start + first], weight_out)
                pl.store(route_tile, [0, start + first], routes_out)
    return gathered, x_out


@pl.jit.inline(auto_scope=False)
def _return_paired_experts(
    indices: pl.Tensor,
    payload: pl.Tensor,
    scales: pl.Tensor,
    weights: pl.Tensor,
    recv_scale: pl.Tensor,
    recv_scale_column: pl.Tensor,
    recv_weight: pl.Tensor,
    recv_route: pl.Tensor,
    recv_count: pl.Tensor,
    recv_meta: pld.DistributedTensor,
    recv_x: pld.DistributedTensor,
    recv_weights: pld.DistributedTensor,
    data_arrived: pld.DistributedTensor,
    ep_rank: pl.Scalar[pl.INT32],
    moe_epoch: pl.Scalar[pl.INT32],
    reuse_deps: pl.Array[1, pl.TASK_ID],
    slab_rows: pl.constexpr,
    routed_w1: pl.Tensor,
    routed_s1: pl.Tensor,
    routed_w3: pl.Tensor,
    routed_s3: pl.Tensor,
    routed_w2: pl.Tensor,
    routed_s2: pl.Tensor,
    routed_output: pld.DistributedTensor,
    local_experts: pl.constexpr = N_LOCAL_EXPERTS,
    top_k: pl.constexpr = TOPK,
):
    ready, compact = dispatch_decode_pair(
        indices, payload, scales, weights, recv_scale, recv_weight, recv_route, recv_count,
        recv_meta, recv_x, recv_weights, data_arrived,
        ep_rank, moe_epoch, reuse_deps, EP_SIZE, local_experts, slab_rows, top_k=top_k,
    )
    return grouped_decode_experts(
        compact, recv_scale_column, recv_weight, recv_count,
        routed_w1, routed_s1, routed_w3, routed_s3, routed_w2, routed_s2,
        recv_route, routed_output, ready, slab_rows * top_k, local_experts=local_experts,
    )


@pl.jit.inline(auto_scope=False)
def _no_paired_experts(
    indices: pl.Tensor,
    payload: pl.Tensor,
    scales: pl.Tensor,
    weights: pl.Tensor,
    recv_scale: pl.Tensor,
    recv_scale_column: pl.Tensor,
    recv_weight: pl.Tensor,
    recv_route: pl.Tensor,
    recv_count: pl.Tensor,
    recv_meta: pld.DistributedTensor,
    recv_x: pld.DistributedTensor,
    recv_weights: pld.DistributedTensor,
    data_arrived: pld.DistributedTensor,
    ep_rank: pl.Scalar[pl.INT32],
    moe_epoch: pl.Scalar[pl.INT32],
    reuse_deps: pl.Array[1, pl.TASK_ID],
    slab_rows: pl.constexpr,
    routed_w1: pl.Tensor,
    routed_s1: pl.Tensor,
    routed_w3: pl.Tensor,
    routed_s3: pl.Tensor,
    routed_w2: pl.Tensor,
    routed_s2: pl.Tensor,
    routed_output: pld.DistributedTensor,
    local_experts: pl.constexpr = N_LOCAL_EXPERTS,
    top_k: pl.constexpr = TOPK,
):
    return reuse_deps[0]


_paired_expert_return = (
    _return_paired_experts if TP_SIZE == 1 or PACKED_ROUTED_WEIGHTS else _no_paired_experts
)


@pl.jit.inline(auto_scope=False)
def moe_sublayer(
    x_hc: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    pre_mix: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    hc_ffn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[3], pl.FP32],
    hc_ffn_base: pl.Tensor[[MIX_HC], pl.FP32],
    ffn_norm_weight: pl.Tensor[[D], pl.BF16],
    gate_weight: pl.Tensor,
    correction_bias: pl.Tensor,
    routed_w1: pl.Tensor,
    routed_w1_scale: pl.Tensor,
    routed_w2: pl.Tensor,
    routed_w2_scale: pl.Tensor,
    routed_w3: pl.Tensor,
    routed_w3_scale: pl.Tensor,

    shared_w13: pl.Tensor[[D, 2 * MOE_INTER], pl.INT8, pl.NZ],
    shared_w1_scale: pl.Tensor[[1, MOE_INTER], pl.FP32, pl.ND],
    shared_w2: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ],
    shared_w2_scale: pl.Tensor[[1, D], pl.FP32, pl.ND],
    shared_w3_scale: pl.Tensor[[1, MOE_INTER], pl.FP32, pl.ND],
    recv_meta: pld.DistributedTensor,
    recv_x: pld.DistributedTensor,
    recv_weights: pld.DistributedTensor,
    arrived: pld.DistributedTensor[[EP_SIZE, SIGNAL_PAD], pl.INT32],
    data_arrived: pld.DistributedTensor,
    routed_output: pld.DistributedTensor[[ROUTE_T_DYN, D], pl.BF16],
    combine_arrived: pld.DistributedTensor,
    ffn_input: pl.Tensor[[T_DYN, D], pl.BF16],
    ffn_owned: pl.Tensor[[T_DYN, D], pl.BF16],
    next_pre_mix: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    post_mix: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    residual_mix: pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32],
    local_ffn_normed: pl.Tensor[[SLAB_T_DYN, D], pl.BF16],
    indices: pl.Tensor,
    weights: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    ep_rank: pl.Scalar[pl.INT32],
    tp_rank: pl.Scalar[pl.INT32],
    moe_epoch: pl.Scalar[pl.INT32],
    reuse_deps: pl.Array[1, pl.TASK_ID],
    next_round_deps: pl.Array[1, pl.TASK_ID],
    prefill: pl.constexpr,
    hc_precomputed: pl.constexpr,
    slab_rows: pl.constexpr,
    x_norm_mx: pl.Tensor[[SLAB_T_DYN, D], pl.INT8],
    x_norm_scale: pl.Tensor[[1, SLAB_T_DYN], pl.FP32],
    source_mask: pl.Scalar[pl.INDEX] = 0,
    route_signals: pl.Scalar[pl.BOOL] = False,
    overlap_round_fence: pl.Scalar[pl.BOOL] = False,
    all_two_rows: pl.Scalar[pl.INDEX] = 0,
    local_experts: pl.constexpr = N_LOCAL_EXPERTS,
    top_k: pl.constexpr = TOPK,
    packed_routed_weights: pl.constexpr = PACKED_ROUTED_WEIGHTS,
):
    """Collapse mHC streams, normalize compact TP owner rows, and run the EP MoE."""
    if not hc_precomputed:
        if prefill:
            hc_pre(
                x_hc, pre_mix, hc_ffn_fn, hc_ffn_scale, hc_ffn_base,
                ffn_input, next_pre_mix, post_mix, residual_mix, prefill=True,
            )
        elif num_tokens == 1:
            hc_ffn_decode_mixes(
                x_hc, hc_ffn_fn, hc_ffn_scale, hc_ffn_base, next_pre_mix, post_mix, residual_mix, one_token=True,
            )
        elif not (TP_SIZE == 1 and num_tokens == 0):
            hc_ffn_decode_mixes(
                x_hc, hc_ffn_fn, hc_ffn_scale, hc_ffn_base, next_pre_mix, post_mix, residual_mix, one_token=False,
            )
    recv_capacity = EP_SIZE * slab_rows * top_k + local_experts * RECV_TILE
    local_num_tokens = _local_token_count(num_tokens, tp_rank)
    local_ffn_owned = pl.create_tensor([slab_rows, D], dtype=pl.BF16)
    round_counts = pl.create_tensor([3], dtype=pl.INT32)
    with pl.scope():
        shared_output = pl.create_tensor([slab_rows, D], dtype=pl.BF16)
        if local_num_tokens > 0:
            if not prefill:
                if slab_rows == 16 and local_num_tokens == 1:
                    gate_input = pl.create_tensor([slab_rows, D], dtype=pl.FP32)
                    decode_ffn_norm_gate_input(ffn_input, ffn_norm_weight, local_ffn_normed, gate_input, tp_rank)
                    row_scales = pl.reshape(x_norm_scale, [slab_rows, 1])
                    _quantize_projection_activation_into_5120(
                        local_ffn_normed, x_norm_mx, row_scales, 1, slab_rows, D, True, False,
                    )
                    gate_from_fp32(gate_input, gate_weight, correction_bias, 1, indices, weights, slab_rows, decode=True, n_experts=local_experts * EP_SIZE, top_k=top_k)
                else:
                    _decode_ffn_owner_norm(
                        ffn_input, ffn_norm_weight, local_ffn_normed, num_tokens, tp_rank, local_num_tokens,
                    )
                    npu_gate(
                        local_ffn_normed, gate_weight, correction_bias, local_num_tokens,
                        x_norm_mx, x_norm_scale, indices, weights, slab_rows,
                        n_experts=local_experts * EP_SIZE, top_k=top_k)

            expert_shared_nz(
                x_norm_mx, x_norm_scale,
                shared_w13, shared_w1_scale,
                shared_w3_scale,
                shared_w2, shared_w2_scale,
                shared_output, local_num_tokens, prefill,
            )
        else:
            workers = pl.min(pl.system.available_aiv_count(), slab_rows // 4)
            with pl.spmd(workers, name_hint="moe_empty_owner", deps=[reuse_deps]):
                worker = pl.tile.get_block_idx()
                for group in pl.range(worker, slab_rows // 4, workers):
                    first = group * 4
                    zeros = pl.tile.full([4, D], dtype=pl.BF16, value=0.0)
                    pl.store(zeros, [first, 0], local_ffn_normed)
                    empty_ids = pl.tile.full([4, 8], dtype=pl.INT32, value=0)
                    pl.store(pl.set_validshape(empty_ids, 4, top_k), [first, 0], indices)
                    empty_weights = pl.tile.full([4, 8], dtype=pl.FP32, value=0.0)
                    pl.store(pl.set_validshape(empty_weights, 4, top_k), [first, 0], weights)
        # Contiguous per-token FP32 scales for the routed experts.
        recv_scale_local_backing = pl.create_tensor([1, recv_capacity], dtype=pl.FP32)
        recv_weight_local = pl.create_tensor([1, recv_capacity], dtype=pl.FP32)
        recv_route_local = pl.create_tensor([1, recv_capacity], dtype=pl.INT32)
        recv_count_local = pl.create_tensor([local_experts, 2], dtype=pl.INT32)
        recv_meta_local = pl.create_tensor([EP_SIZE, local_experts], dtype=pl.INT32)
        dispatch_completion = pl.array.create(1, pl.TASK_ID)
        if ((TP_SIZE == 1 or PACKED_ROUTED_WEIGHTS) and not prefill and EP_SIZE == 16
                and local_experts == N_LOCAL_EXPERTS and top_k == TOPK and all_two_rows != 0):
            dispatch_completion[0] = _paired_expert_return(
                indices, x_norm_mx, x_norm_scale, weights, recv_scale_local_backing,
                pl.reshape(recv_scale_local_backing, [recv_capacity, 1]),
                recv_weight_local, recv_route_local, recv_count_local,
                recv_meta, recv_x, recv_weights, data_arrived,
                ep_rank, moe_epoch, reuse_deps, slab_rows,
                routed_w1, routed_w1_scale, routed_w3, routed_w3_scale,
                routed_w2, routed_w2_scale, routed_output,
                local_experts=local_experts, top_k=top_k,
            )
        else:
            input_ready, recv_x_local = dispatch(
                indices, x_norm_mx, x_norm_scale, weights,
                recv_scale_local_backing,
                recv_weight_local, recv_route_local, recv_count_local, recv_meta_local,
                recv_meta, recv_x, recv_weights,
                arrived, data_arrived, local_num_tokens, ep_rank, moe_epoch, reuse_deps, prefill, slab_rows,
                slab_rows // DISPATCH_COUNT_TILE if prefill and slab_rows >= 512 and slab_rows % DISPATCH_COUNT_TILE == 0
                else 1,
                source_mask, local_experts=local_experts, top_k=top_k,
            )
            legacy_done = expert_routed_scatter(
                recv_x_local, recv_scale_local_backing,
                recv_weight_local, recv_count_local,
                routed_w1, routed_w1_scale, routed_w3, routed_w3_scale,
                routed_w2, routed_w2_scale,
                recv_route_local,
                routed_output, input_ready, prefill, slab_rows * top_k,
                EP_SIZE * slab_rows * top_k + local_experts * RECV_TILE,
                combine_arrived, ep_rank, moe_epoch, route_signals, local_experts=local_experts,
                packed=packed_routed_weights,
            )
            dispatch_completion[0] = legacy_done
        scatter_done = dispatch_completion[0]
        output_tids = pl.array.create(1, pl.TASK_ID)
        if not prefill and TP_SIZE == 1 and all_two_rows != 0:
            output_tids[0] = combine_scattered(
                shared_output, ffn_owned, routed_output, combine_arrived, scatter_done,
                local_num_tokens, ep_rank, moe_epoch, indices, prefill, route_signals, local_experts=local_experts, top_k=top_k,
            )
        else:
            output_tids[0] = combine_scattered(
                shared_output, local_ffn_owned,
                routed_output, combine_arrived,
                scatter_done,
                local_num_tokens, ep_rank, moe_epoch,
                indices, prefill, route_signals, local_experts=local_experts, top_k=top_k,
            )
        output_ready = output_tids[0]
        round_tids = pl.array.create(1, pl.TASK_ID)
        # The next Decode dispatch waits for all current window readers.
        if ((TP_SIZE == 1 or (PACKED_ROUTED_WEIGHTS and TP_SIZE == 4 and all_two_rows != 0))
                and not prefill and local_experts == N_LOCAL_EXPERTS and top_k == TOPK
                and source_mask == (1 << EP_SIZE) - 1 and moe_epoch < DECODE_MOE_LAYERS):
            round_tids[0] = output_ready
        else:
            # Complete all peer readers before reusing the windows.
            release_workers = pl.min(EP_SIZE, pl.system.available_aiv_count())
            with pl.spmd(release_workers, name_hint="moe_round_release", deps=[output_ready],
                         allow_early_resolve=False) as release_tid:
                worker = pl.tile.get_block_idx()
                for peer in pl.range(worker, EP_SIZE, release_workers):
                    if peer != ep_rank:
                        if not prefill and TP_SIZE == 1 and route_signals:
                            # The B4 path uses every expert lane of combine_arrived.
                            # The prefill metadata signal is available in Decode.
                            pld.system.notify(target=arrived, peer=peer, offsets=[ep_rank, 0],
                                              value=moe_epoch, op=pld.NotifyOp.Set)
                        else:
                            pld.system.notify(
                                target=combine_arrived, peer=peer, offsets=[ep_rank, 1, 0],
                                value=moe_epoch, op=pld.NotifyOp.Set,
                            )
            with pl.at(level=pl.Level.CORE_GROUP, name_hint="moe_round_released", deps=[release_tid]) as released:
                for peer in pl.range(EP_SIZE):
                    if peer != ep_rank:
                        if not prefill and TP_SIZE == 1 and route_signals:
                            pld.system.defer_wait(signal=arrived, offsets=[peer, 0],
                                                  expected=moe_epoch, cmp=pld.WaitCmp.Ge)
                        else:
                            pld.system.defer_wait(
                                signal=combine_arrived, offsets=[peer, 1, 0],
                                expected=moe_epoch, cmp=pld.WaitCmp.Ge,
                            )
            round_tids[0] = released
        round_ready = round_tids[0]
        if not prefill and TP_SIZE == 1 and all_two_rows != 0:
            if moe_epoch >= DECODE_MOE_LAYERS:
                with pl.at(level=pl.Level.CORE_GROUP, name_hint="moe_return_release_anchor",
                           deps=[round_ready], allow_early_resolve=False):
                    anchor = pl.read(ffn_owned, [0, 0])
                    pl.write(ffn_owned, [0, 0], anchor)
        else:
            if prefill or not PACKED_ROUTED_WEIGHTS:
                with pl.at(level=pl.Level.CORE_GROUP, name_hint="moe_round_counts", deps=[round_ready]):
                    received = pl.cast(0, pl.INT32)
                    for expert in pl.range(local_experts):
                        received = received + pl.read(recv_count_local, [expert, 0])
                    sent = pl.cast(local_num_tokens * top_k, pl.INT32)
                    # The combine step accounts for TOPK routes per active row.
                    combined_rows = pl.max(0, pl.min(local_num_tokens, slab_rows))
                    combined = pl.cast(combined_rows * top_k, pl.INT32)
                    pl.write(round_counts, [0], sent)
                    pl.write(round_counts, [1], received)
                    pl.write(round_counts, [2], combined)
            # The next dispatch still depends on round_ready before reusing any
            # EP window. Local mHC restore and attention can use this result now.
            scatter_deps = pl.array.create(1, pl.TASK_ID)
            scatter_deps[0] = round_ready
            if not prefill and TP_SIZE == 1:
                next_round_deps[0] = round_ready
                if overlap_round_fence:
                    scatter_deps[0] = output_ready
            scatter_ready = scatter_deps[0]
            _scatter_local_tokens(local_ffn_owned, ffn_owned, num_tokens, tp_rank, scatter_ready)
    return ffn_owned, round_counts


@pl.jit.inline(auto_scope=False)
def prefill_ffn_restore(
    x_hc: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    ffn_owned: pl.Tensor[[T_DYN, D], pl.BF16],
    post_mix: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    residual_mix: pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32],
    ffn_window: pld.DistributedTensor,
    ffn_arrived: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    ffn_output: pl.Tensor[[T_DYN, D], pl.BF16],
    x_hc_out: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    group_base: pl.Scalar[pl.INT32],
    tp_rank: pl.Scalar[pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
    ffn_epoch: pl.Scalar[pl.INT32],
    prefill: pl.constexpr = False,
    local_b4: pl.Scalar[pl.BOOL] = False,
):
    """Sum TP routed partials and expand the residual stream with mHC."""
    if prefill:
        prefill_tp_gather_ffn_rows(
            ffn_owned, ffn_window, ffn_arrived, ffn_output, group_base, tp_rank, num_tokens, ffn_epoch,
        )
        hc_post_deps = pl.array.create(2, pl.TASK_ID)
        hc_post(
            ffn_output, x_hc, post_mix, residual_mix, x_hc_out,
            deps=hc_post_deps, prefill=prefill,
        )
    elif TP_SIZE == 1 and num_tokens == 2:
        decode_local_tp_post(ffn_owned, x_hc, post_mix, residual_mix, post_mix,
                             x_hc_out, ffn_output, num_tokens, True)
    elif num_tokens == 1:
        if TP_SIZE == 1 and local_b4:
            decode_local_output_post_token(
                ffn_owned, x_hc, post_mix, residual_mix, post_mix, x_hc_out, ffn_output, True,
            )
        else:
            decode_tp_output_post_token(
                ffn_owned, ffn_window, ffn_arrived, group_base, tp_rank, num_tokens, ffn_epoch,
                x_hc, post_mix, residual_mix, post_mix, x_hc_out, ffn_output, True,
            )
    elif PACKED_ROUTED_WEIGHTS and num_tokens == 2 * TP_SIZE:
        decode_tp_owned_rows_post(
            ffn_owned, ffn_window, ffn_arrived, group_base, tp_rank, num_tokens, ffn_epoch,
            x_hc, post_mix, residual_mix, x_hc_out, ffn_output,
        )
    else:
        prefill_tp_output_all_reduce(
            ffn_owned, ffn_window, ffn_arrived, ffn_output, group_base, tp_rank, num_tokens, ffn_epoch, owner_rows=True,
        )
        hc_post_deps = pl.array.create(2, pl.TASK_ID)
        hc_post(
            ffn_output, x_hc, post_mix, residual_mix, x_hc_out,
            deps=hc_post_deps, prefill=False,
        )
    return x_hc_out


# Fused Decode (EP16 external kernel)
# Per-rank owned-row cap (UMDK limit 64) and matching gate_from_fp32 tile bucket.
FDM_MAX_OWNED = min(64, (DECODE_CAPACITY + TP_SIZE - 1) // TP_SIZE)
FDM_GATE_CAP = 16 if FDM_MAX_OWNED <= 16 else (32 if FDM_MAX_OWNED <= 32 else 64)

# Reuse recv_meta as the symmetric FusedMoE workspace (32 KiB rows; layout owned by kernels/fusedmoe.cpp).
_FDM_ROW_KIB = 32
_FDM_WORDS_PER_KIB = 1024 // 4
FDM_WORDS = _FDM_ROW_KIB * _FDM_WORDS_PER_KIB
_FDM_ROWS_PER_MIB = 1024 // _FDM_ROW_KIB


def _fdm_window_mib(max_rows: int) -> tuple[int, int, int]:
    """Return (data_mib, scratch_mib, total_mib) for the FusedMoE window; must match kernels/fusedmoe.cpp."""
    mib = 1024 * 1024
    align512 = lambda n: (n + 511) // 512 * 512
    ceil_mib = lambda n: (n + mib - 1) // mib
    data_mib = ceil_mib(2 * N_EXPERTS * max_rows * D * 2 + EP_SIZE * 512)
    count = max_rows * EP_SIZE * TOPK + max_rows
    gmm2_c_off = (
        512 * 1024
        + count * D
        + align512(count * 4)
        + count * D * 4
        + 512 + N_LOCAL_EXPERTS * 72 * 32
        + align512(max_rows * TOPK * 4)
        + N_EXPERTS * 4
    )
    scratch_mib = ceil_mib(gmm2_c_off + count * D * 4)
    return data_mib, scratch_mib, data_mib + 2 + scratch_mib + 2


FDM_DATA_MIB, FDM_SCRATCH_MIB, FDM_TOTAL_MIB = _fdm_window_mib(FDM_MAX_OWNED)
_FDM_STATE_ROW = FDM_DATA_MIB * _FDM_ROWS_PER_MIB
META_ROWS, META_COLS = (FDM_TOTAL_MIB * _FDM_ROWS_PER_MIB, FDM_WORDS) if FUSED_MOE else (EP_SIZE, N_LOCAL_EXPERTS)

# Per-launch local counter slices inside the 2 MiB state bank (offsets match kernels/fusedmoe.cpp).
FDM_NOTIFY_GMM2_ROW = _FDM_STATE_ROW + 802 // _FDM_ROW_KIB
FDM_NOTIFY_GMM2_COL = (802 % _FDM_ROW_KIB) * _FDM_WORDS_PER_KIB
FDM_NOTIFY_GMM2_WORDS = (N_LOCAL_EXPERTS + 1) * 32

FDM_GROUP_TOKEN_ROW = _FDM_STATE_ROW + 932 // _FDM_ROW_KIB
FDM_GROUP_TOKEN_COL = (932 % _FDM_ROW_KIB) * _FDM_WORDS_PER_KIB
FDM_GROUP_TOKEN_WORDS = (N_LOCAL_EXPERTS + 1) * 32

FDM_SOFT_SYNC_ROW = _FDM_STATE_ROW + 964 // _FDM_ROW_KIB
FDM_SOFT_SYNC_COL = (964 % _FDM_ROW_KIB) * _FDM_WORDS_PER_KIB
FDM_SOFT_SYNC_WORDS = (2 * N_LOCAL_EXPERTS + 1) * 128

FDM_SEND_DONE_ROW = _FDM_STATE_ROW + 992 // _FDM_ROW_KIB
FDM_SEND_DONE_COL = (992 % _FDM_ROW_KIB) * _FDM_WORDS_PER_KIB
FDM_SEND_DONE_WORDS = (N_LOCAL_EXPERTS + 1) * N_LOCAL_EXPERTS * 8


@pl.jit.inline(auto_scope=False)
def _prepare_fdm_gate(x: pl.Tensor, gate_x: pl.Tensor, local_tokens: pl.Scalar[pl.INDEX]):
    """Cast active owned rows to FP32 and zero-pad to FDM_GATE_CAP for gate_from_fp32."""
    workers = pl.min(FDM_GATE_CAP, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="fdm_gate_cast"):
        worker = pl.tile.get_block_idx()
        for row in pl.range(worker, FDM_GATE_CAP, workers):
            if row < local_tokens:
                value = pl.tile.load(x, [row, 0], [1, D])
                pl.tile.store(pl.cast(value, pl.FP32), [row, 0], gate_x)
            else:
                zero = pl.tile.full([1, D], dtype=pl.FP32, value=0.0)
                pl.tile.store(zero, [row, 0], gate_x)


@pl.jit.inline(auto_scope=False)
def _clear_fdm_workspace(window: pld.DistributedTensor):
    """Reset per-launch local counters before fusedmoe without touching persistent parity state."""
    worker = pl.tile.get_block_idx()
    zeros = pl.tile.full([1, FDM_SOFT_SYNC_WORDS], dtype=pl.INT32, value=0)
    if worker == 0:
        pl.tile.store(pl.tile.slice(zeros, [1, FDM_SEND_DONE_WORDS], [0, 0]),
                      [FDM_SEND_DONE_ROW, FDM_SEND_DONE_COL], window)
    elif worker == 1:
        pl.tile.store(pl.tile.slice(zeros, [1, FDM_NOTIFY_GMM2_WORDS], [0, 0]),
                      [FDM_NOTIFY_GMM2_ROW, FDM_NOTIFY_GMM2_COL], window)
    elif worker == 2:
        pl.tile.store(pl.tile.slice(zeros, [1, FDM_GROUP_TOKEN_WORDS], [0, 0]),
                      [FDM_GROUP_TOKEN_ROW, FDM_GROUP_TOKEN_COL], window)
    elif worker == 3:
        pl.tile.store(pl.tile.slice(zeros, [1, FDM_SOFT_SYNC_WORDS], [0, 0]),
                      [FDM_SOFT_SYNC_ROW, FDM_SOFT_SYNC_COL], window)


def _fusedmoe_kernel():
    """Bind kernels/fusedmoe.cpp as a mixed 1C2V external kernel."""
    kernel = Path(__file__).parent / "kernels" / "fusedmoe.cpp"
    workspace = Path(__file__).resolve().parents[3]
    catlass = Path(os.environ.get("CATLASS_ROOT", workspace / "catlass"))
    catlass_include = catlass / "include"
    if not (catlass_include / "catlass" / "catlass.hpp").is_file():
        raise RuntimeError(
            f"CATLASS headers not found at {catlass_include}; set CATLASS_ROOT to the catlass repository root"
        )
    includes = [catlass_include]
    cann = Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/latest")).resolve()
    for base in (cann / "aarch64-linux", cann):
        for part in ("include", "asc", "asc/impl", "asc/include", "ascendc/include/highlevel_api",
                     "asc/include/basic_api", "asc/include/adv_api", "asc/include/utils", "asc/include/c_api",
                     "asc/include/simt_api", "asc/impl/basic_api", "asc/impl/adv_api", "asc/impl/utils",
                     "tikcpp/tikcfw", "tikcpp/tikcfw/interface"):
            if (base / part).is_dir():
                includes.append(base / part)
    return pl.jit.extern(core_type="mixed", aic_source=kernel, aiv_source=kernel,
                         dual_aiv_dispatch=True, include_dirs=tuple(includes))


if FUSED_MOE:
    @_fusedmoe_kernel()
    def fusedmoe(
        x: pl.Tensor, ids: pl.Tensor, weights: pl.Tensor,
        w1: pl.Tensor, w3: pl.Tensor, s13: pl.Tensor, w2: pl.Tensor, s2: pl.Tensor,
        sw13: pl.Tensor, ss13: pl.Tensor, sw2: pl.Tensor, ss2: pl.Tensor,
        window: pl.InOut[pld.DistributedTensor],
        routed: pl.Out[pl.Tensor], shared: pl.Out[pl.Tensor],
        actual_rows: pl.Scalar[pl.INT32], max_rows: pl.Scalar[pl.INT32],
    ) -> None:
        """Mixed 1C2V FusedMoE kernel (17 explicit args; Simpler appends CommContext* at slot 17)."""
        ...


@pl.jit.inline(auto_scope=False)
def _fused_moe_sublayer(
    x_hc: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    pre_mix: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    hc_ffn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[3], pl.FP32],
    hc_ffn_base: pl.Tensor[[MIX_HC], pl.FP32],
    ffn_norm_weight: pl.Tensor[[D], pl.BF16],
    gate_weight: pl.Tensor,
    correction_bias: pl.Tensor,
    routed_w1: pl.Tensor,
    routed_w1_scale: pl.Tensor,
    routed_w2: pl.Tensor,
    routed_w2_scale: pl.Tensor,
    routed_w3: pl.Tensor,
    routed_w3_scale: pl.Tensor,

    shared_w13: pl.Tensor[[D, 2 * MOE_INTER], pl.INT8, pl.NZ],
    shared_w1_scale: pl.Tensor[[1, MOE_INTER], pl.FP32, pl.ND],
    shared_w2: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ],
    shared_w2_scale: pl.Tensor[[1, D], pl.FP32, pl.ND],
    shared_w3_scale: pl.Tensor[[1, MOE_INTER], pl.FP32, pl.ND],
    recv_meta: pld.DistributedTensor,
    recv_x: pld.DistributedTensor,
    recv_weights: pld.DistributedTensor,
    arrived: pld.DistributedTensor[[EP_SIZE, SIGNAL_PAD], pl.INT32],
    data_arrived: pld.DistributedTensor,
    routed_output: pld.DistributedTensor[[ROUTE_T_DYN, D], pl.BF16],
    combine_arrived: pld.DistributedTensor,
    ffn_input: pl.Tensor[[T_DYN, D], pl.BF16],
    ffn_owned: pl.Tensor[[T_DYN, D], pl.BF16],
    next_pre_mix: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    post_mix: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    residual_mix: pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32],
    local_ffn_normed: pl.Tensor[[SLAB_T_DYN, D], pl.BF16],
    indices: pl.Tensor,
    weights: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    ep_rank: pl.Scalar[pl.INT32],
    tp_rank: pl.Scalar[pl.INT32],
    moe_epoch: pl.Scalar[pl.INT32],
    reuse_deps: pl.Array[1, pl.TASK_ID],
    next_round_deps: pl.Array[1, pl.TASK_ID],
    prefill: pl.constexpr,
    hc_precomputed: pl.constexpr,
    slab_rows: pl.constexpr,
    x_norm_mx: pl.Tensor[[SLAB_T_DYN, D], pl.INT8],
    x_norm_scale: pl.Tensor[[1, SLAB_T_DYN], pl.FP32],
    source_mask: pl.Scalar[pl.INDEX] = 0,
    route_signals: pl.Scalar[pl.BOOL] = False,
    overlap_round_fence: pl.Scalar[pl.BOOL] = False,
    all_two_rows: pl.Scalar[pl.INDEX] = 0,
    local_experts: pl.constexpr = N_LOCAL_EXPERTS,
    top_k: pl.constexpr = TOPK,
    packed_routed_weights: pl.constexpr = PACKED_ROUTED_WEIGHTS,
):
    """Fused Decode MoE sublayer with the same interface and mHC side outputs as moe_sublayer."""
    # 1. Update mHC decode mixes (skip TP1 idle ranks with uninitialized attention_hidden).
    if not hc_precomputed:
        if num_tokens == 1:
            hc_ffn_decode_mixes(
                x_hc, hc_ffn_fn, hc_ffn_scale, hc_ffn_base, next_pre_mix, post_mix, residual_mix, one_token=True,
            )
        elif not (TP_SIZE == 1 and num_tokens == 0):
            hc_ffn_decode_mixes(
                x_hc, hc_ffn_fn, hc_ffn_scale, hc_ffn_base, next_pre_mix, post_mix, residual_mix, one_token=False,
            )

    # 2. Normalize owned rows, run top-k routing, and pack routes from ROUTE_WIDTH to TOPK.
    # Idle ranks (local_tokens == 0) still enter fusedmoe so EP parity and barriers stay in lockstep.
    local_tokens = _local_token_count(num_tokens, tp_rank)
    route_ids = pl.create_tensor([FDM_MAX_OWNED, TOPK], dtype=pl.INT32)
    route_weights = pl.create_tensor([FDM_MAX_OWNED, TOPK], dtype=pl.FP32)
    if local_tokens > 0:
        _decode_ffn_owner_norm(ffn_input, ffn_norm_weight, local_ffn_normed, num_tokens, tp_rank, local_tokens)
        gate_x = pl.create_tensor([FDM_GATE_CAP, D], dtype=pl.FP32)
        _prepare_fdm_gate(local_ffn_normed, gate_x, local_tokens)
        gate_from_fp32(gate_x, gate_weight, correction_bias, local_tokens, indices, weights, FDM_GATE_CAP,
                       decode=True, n_experts=N_EXPERTS, top_k=TOPK)
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="fdm_pack_routes"):
            for row in pl.range(local_tokens):
                for k in pl.range(TOPK):
                    pl.write(route_ids, [row, k], pl.read(indices, [row, k]))
                    pl.write(route_weights, [row, k], pl.read(weights, [row, k]))

    # 3. Concatenate gate/up dequant scales into [gate, up] halves; weights stay in native NZ layout.
    s13 = pl.create_tensor([N_LOCAL_EXPERTS, 2 * MOE_INTER], dtype=pl.FP32)
    ss13 = pl.create_tensor([1, 2 * MOE_INTER], dtype=pl.FP32)
    scale_workers = pl.min(N_LOCAL_EXPERTS, pl.system.available_aiv_count())
    with pl.spmd(scale_workers, name_hint="fdm_scales"):
        worker = pl.tile.get_block_idx()
        for i in pl.range(worker, N_LOCAL_EXPERTS, scale_workers):
            pl.tile.store(pl.tile.load(routed_w1_scale, [i, 0], [1, MOE_INTER]), [i, 0], s13)
            pl.tile.store(pl.tile.load(routed_w3_scale, [i, 0], [1, MOE_INTER]), [i, MOE_INTER], s13)
            if i == 0:
                pl.tile.store(pl.tile.load(shared_w1_scale, [0, 0], [1, MOE_INTER]), [0, 0], ss13)
                pl.tile.store(pl.tile.load(shared_w3_scale, [0, 0], [1, MOE_INTER]), [0, MOE_INTER], ss13)

    # 4. Reset per-launch counters, launch the fused Dispatch+GEMM+Combine kernel, then fence the EP round.
    actual_rows = pl.cast(local_tokens, pl.INT32)
    max_rows = pl.const(FDM_MAX_OWNED, pl.INT32)
    routed = pl.create_tensor([FDM_MAX_OWNED, D], dtype=pl.FP32)
    shared = pl.create_tensor([FDM_MAX_OWNED, D], dtype=pl.BF16)
    with pl.spmd(4, name_hint="fdm_clear_recv", deps=[reuse_deps]) as cleared:
        _clear_fdm_workspace(recv_meta)
    with pl.spmd(pl.system.available_cluster_count(), sync_start=True, deps=[cleared], name_hint="fusedmoe") as done:
        fusedmoe(
            local_ffn_normed, route_ids, route_weights,             # slots 0..2  : x, compact ids, compact weights
            routed_w1, routed_w3, s13, routed_w2, routed_w2_scale,  # slots 3..7  : routed W1/W3/s13/W2/s2
            shared_w13, ss13, shared_w2, shared_w2_scale,        # slots 8..11 : shared W13/ss13/W2/ss2
            recv_meta, routed, shared, actual_rows, max_rows,    # slots 12..16: window, outs, scalars (+17 ctx)
        )

    release_workers = pl.min(EP_SIZE, pl.system.available_aiv_count())
    with pl.spmd(release_workers, name_hint="fdm_round_release", deps=[done],
                 allow_early_resolve=False) as release_tid:
        worker = pl.tile.get_block_idx()
        for peer in pl.range(worker, EP_SIZE, release_workers):
            if peer != ep_rank:
                pld.system.notify(target=arrived, peer=peer, offsets=[ep_rank, 0],
                                  value=moe_epoch, op=pld.NotifyOp.Set)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="fdm_round_released", deps=[release_tid]) as released:
        for peer in pl.range(EP_SIZE):
            if peer != ep_rank:
                pld.system.defer_wait(signal=arrived, offsets=[peer, 0],
                                      expected=moe_epoch, cmp=pld.WaitCmp.Ge)

    next_round_deps[0] = released

    # 5. Sum routed + shared outputs in FP32 and scatter back to interleaved TP positions.
    scatter_workers = pl.min(FDM_MAX_OWNED, pl.system.available_aiv_count())
    with pl.spmd(scatter_workers, name_hint="fdm_add_scatter", deps=[released]):
        worker = pl.tile.get_block_idx()
        for row in pl.range(worker, FDM_MAX_OWNED, scatter_workers):
            if row < local_tokens:
                routed_row = pl.tile.load(routed, [row, 0], [1, D])
                shared_row = pl.tile.load(shared, [row, 0], [1, D])
                total = pl.add(routed_row, pl.cast(shared_row, pl.FP32))
                pl.tile.store(pl.cast(total, pl.BF16, mode="rint"), [row * TP_SIZE + tp_rank, 0], ffn_owned)

    # Record idle-rank completion and write one dead counter slot after release to order the next layer's reset.
    round_counts = pl.create_tensor([3], dtype=pl.INT32)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="fdm_round_counts", deps=[released],
               allow_early_resolve=False):
        pl.write(round_counts, [0], pl.const(0, pl.INT32))
        pl.write(recv_meta, [FDM_SEND_DONE_ROW, FDM_SEND_DONE_COL], pl.const(0, pl.INT32))
    return ffn_owned, round_counts


# Select the Decode MoE path before tracing so non-fused graphs never trace the mixed kernel.
decode_moe_sublayer = _fused_moe_sublayer if FUSED_MOE else moe_sublayer
