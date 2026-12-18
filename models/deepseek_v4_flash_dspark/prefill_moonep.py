# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: devices=2
"""Run DSpark prefill MoE with MoonEP token routing and NZ weight transfers."""

from math import prod

import pypto.language as pl
import pypto.language.distributed as pld
from config import (
    FLASH, PREFILL_MOE_SCALE_PAD as SCALE_PAD,
    MOONEP_AUX_BYTES as PACKED_AUX_BYTES, MOONEP_PACKED_WIDTH as PACKED_WIDTH,
)
from prefill_moonep_plan import (
    A3_VECTOR_BYTES,
    EXPERT_ROW_TILE,
    HIST_PAGES,
    INDEX_WIDTH,
    MOONEP_SIGNAL_CHANNELS,
    ROW_WORKERS,
    SCHED_COLD_SLOT,
    SCHED_DONOR,
    SCHED_HAS_WORK,
    SCHED_SRC_SLOT,
    SIG_CLEAR,
    SIG_HIST,
    SIG_RETIRED,
    SIG_W2,
    SIG_W13,
    SIG_X,
    SIG_X_RETIRED,
    SIG_Y,
    SIGNAL_WIDTH,
    SLOT_EMPTY,
    MoonEPConfig,
    align_up,
    clear_moonep_signals,
    create_resident_slots,
    exchange_route_histogram,
    load_resident_slots,
    make_route_planner,
)

# model config
D = FLASH.hidden_size
MOE_INTER = FLASH.moe_intermediate_size

# tiling
ROUTE_TILE = 8
PUT_ROW_TILE = 64
STAGING_BYTES = 64 * 1024

# Per-rank window layout, independent of the gate's import-time EP and token capacity.
WORD_BYTES = 4
W13_STRIDE = 2 * MOE_INTER
SLOT_SCALE_WIDTH = W13_STRIDE + D
W1_OFFSET, W3_OFFSET = 0, MOE_INTER
W2_OFFSET = 0
W1_SCALE_OFFSET, W3_SCALE_OFFSET = 0, MOE_INTER
W2_SCALE_OFFSET = W13_STRIDE


def check_moonep_layout(eplb: bool, redundant: int) -> None:
    if eplb or redundant > 0:
        raise ValueError("MoonEP is incompatible with --enable-eplb or --num-redundant-experts > 0")


def moonep_comm_windows(cfg: MoonEPConfig):
    """Return the per-wave communication scratch and synchronization channels."""
    ranks = cfg.ranks
    return (
        ("moonep_hist", [HIST_PAGES * ranks, cfg.expert_width], "INT32"),
        ("moonep_x", [cfg.grouped_cap, PACKED_WIDTH], "INT8"),
        ("moonep_y", [cfg.grouped_cap, D], "BF16"),
        ("moonep_signals", [MOONEP_SIGNAL_CHANNELS * ranks, SIGNAL_WIDTH], "INT32"),
    )


def moonep_cache_windows(cfg: MoonEPConfig):
    """Return the borrowed weights, channel scales and resident expert IDs."""
    ranks, slots = cfg.ranks, cfg.total_slots
    return (
        ("moonep_slot_w13", [slots * W13_STRIDE, D], "INT8"),
        ("moonep_slot_scales", [slots, SLOT_SCALE_WIDTH], "FP32"),
        ("moonep_slot_w2", [slots * D, MOE_INTER], "INT8"),
        ("moonep_resident_table", [cfg.cache_layers * ranks, cfg.slot_width], "INT32"),
    )


def moonep_windows(cfg: MoonEPConfig):
    """Return the distributed parameters in local layer argument order."""
    return (*moonep_comm_windows(cfg), *moonep_cache_windows(cfg))


def moonep_window_byte_breakdown(cfg: MoonEPConfig) -> tuple[int, int]:
    """Return communication and weight cache payload bytes per rank."""
    item_bytes = {"INT8": 1, "BF16": 2, "INT32": 4, "FP32": 4}

    def window_bytes(windows):
        return sum(prod(shape) * item_bytes[dtype] for _, shape, dtype in windows)

    return window_bytes(moonep_comm_windows(cfg)), window_bytes(moonep_cache_windows(cfg))


def moonep_window_bytes(cfg: MoonEPConfig) -> int:
    return sum(moonep_window_byte_breakdown(cfg))


@pl.jit.inline(auto_scope=False)
def exchange_ready(
    edges: pl.Tensor,
    moonep_signals: pld.DistributedTensor,
    rank: pl.Scalar[pl.INDEX],
    epoch: pl.Scalar[pl.INT32],
    data_done: pl.Scalar[pl.TASK_ID],
    ranks: pl.constexpr,
    channel: pl.constexpr,
):
    """Publish populated edges and wait for incoming rows in dispatch or combine order."""
    signal_base = channel * ranks
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="moonep_rows_notify", deps=[data_done]) as published:
        for peer in pl.range(ranks):
            if channel == SIG_Y:
                count = pl.read(edges, [peer, rank])
            else:
                count = pl.read(edges, [rank, peer])
            if peer != rank and count > 0:
                pld.system.notify(moonep_signals, peer, [signal_base + rank, 0], epoch, op=pld.NotifyOp.Set)

    with pl.at(
        level=pl.Level.CORE_GROUP, name_hint="moonep_rows_wait", deps=[published], allow_early_resolve=False,
    ) as received:
        # Read the full incoming mask before registering any deferred wait.
        mask = pl.const(0, pl.INT32)
        for source in pl.range(ranks):
            if channel == SIG_Y:
                incoming = pl.read(edges, [rank, source])
            else:
                incoming = pl.read(edges, [source, rank])
            mask = mask * pl.const(2, pl.INT32)
            if source != rank and incoming > 0:
                mask = mask + pl.const(1, pl.INT32)
        for bit in pl.range(ranks):
            if mask % pl.const(2, pl.INT32) != 0:
                source_row = signal_base + ranks - 1 - bit
                pld.system.defer_wait(moonep_signals, [source_row, 0], epoch, cmp=pld.WaitCmp.Ge)
            mask = mask // pl.const(2, pl.INT32)
    return received


@pl.jit.inline(auto_scope=False)
def retire_transport(
    moonep_signals: pld.DistributedTensor,
    rank: pl.Scalar[pl.INDEX],
    epoch: pl.Scalar[pl.INT32],
    read_done: pl.Scalar[pl.TASK_ID],
    ranks: pl.constexpr,
    channel: pl.constexpr,
    notify_name: pl.constexpr,
    wait_name: pl.constexpr,
):
    """Release a reusable window after every peer finishes its reads."""
    with pl.at(level=pl.Level.CORE_GROUP, name_hint=notify_name, deps=[read_done]) as published:
        for peer in pl.range(ranks):
            if peer != rank:
                pld.system.notify(moonep_signals, peer, [channel * ranks + rank, 0], epoch, op=pld.NotifyOp.Set)
    with pl.at(
        level=pl.Level.CORE_GROUP, name_hint=wait_name, deps=[published], allow_early_resolve=False,
    ) as retired:
        for source in pl.range(ranks):
            if source != rank:
                pld.system.defer_wait(moonep_signals, [channel * ranks + source, 0], epoch, cmp=pld.WaitCmp.Ge)
    return retired


def _stripe_rows(cols: int) -> int:
    return min(PUT_ROW_TILE, STAGING_BYTES // cols)


def _make_projection_put(cfg: MoonEPConfig, rows, cols, stride, offset, scale_offset):
    """Specialize a striped NZ transfer and its FP32 scale interval for one projection."""
    experts = cfg.experts_per_rank
    ROW_TILE = _stripe_rows(cols)
    worker_limit = min(cfg.workers_per_slot, rows // ROW_TILE)

    @pl.jit.inline(auto_scope=False)
    def push_projection(
        weight: pl.Tensor,
        scale: pl.Tensor,
        payload_slots: pld.DistributedTensor,
        scale_slots: pld.DistributedTensor,
        peer: pl.Scalar[pl.INDEX],
        source: pl.Scalar[pl.INDEX],
        target: pl.Scalar[pl.INDEX],
        reuse_ready: pl.Scalar[pl.TASK_ID],
        from_slot: pl.constexpr,
    ) -> pl.Scalar[pl.TASK_ID]:
        done = pl.array.create(1, pl.TASK_ID)
        with pl.manual_scope():
            if from_slot:
                payload = weight
                src_start = source * stride + offset
                src_scale = scale_offset
            else:
                flat = pl.reshape(weight, [experts * rows * cols])
                payload = pl.tensor.view(flat, [experts * rows, cols], layout=pl.ND)
                src_start = source * rows
                src_scale = 0
            workers = pl.min(worker_limit, pl.system.available_aiv_count())
            with pl.spmd(workers, name_hint="moonep_put_projection", deps=[reuse_ready]) as copied:
                worker = pl.tile.get_block_idx()
                active_workers = pl.tile.get_block_num()
                base = (rows // ROW_TILE) // active_workers
                extra = (rows // ROW_TILE) % active_workers
                first_row = (worker * base + pl.min(worker, extra)) * ROW_TILE
                row_count = (base + pl.cast(worker < extra, pl.INDEX)) * ROW_TILE
                dst_row = target * stride + offset + first_row
                pld.tensor.put(
                    payload_slots, peer, payload,
                    [dst_row, 0], [src_start + first_row, 0], [row_count, cols],
                    chunk_rows=ROW_TILE, chunk_cols=cols, pipeline=True,
                )
                if worker == 0:
                    pld.tensor.put(
                        scale_slots, peer, scale,
                        [target, scale_offset], [source, src_scale], [1, rows],
                        chunk_rows=1, chunk_cols=rows,
                    )
            done[0] = copied
        return done[0]

    return push_projection


@pl.jit.inline(auto_scope=False)
def wait_weights(
    moonep_signals: pld.DistributedTensor,
    donor: pl.Scalar[pl.INDEX],
    ticket: pl.Scalar[pl.INT32],
    plan_ready: pl.Scalar[pl.TASK_ID],
    ranks: pl.constexpr,
    channel: pl.constexpr,
):
    """Wait for the sender selected by the cold-transfer schedule."""
    with pl.at(
        level=pl.Level.CORE_GROUP, name_hint="moonep_wait_weights",
        deps=[plan_ready], allow_early_resolve=False,
    ) as weight_ready:
        pld.system.defer_wait(moonep_signals, [channel * ranks + donor, 0], ticket, cmp=pld.WaitCmp.Ge)
    return weight_ready


@pl.jit.inline(auto_scope=False)
def zero_tail_scales(
    groups: pl.Tensor,
    x_window: pld.DistributedTensor,
    groups_ready: pl.Scalar[pl.TASK_ID],
    x_free: pl.Scalar[pl.TASK_ID],
    width: pl.constexpr,
):
    """Clear the packed scale and weight lanes in each expert's final partial row tile."""
    workers = pl.min(width, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="prefill_exp_zero_tail_scales", deps=[groups_ready, x_free]) as cleared:
        worker = pl.tile.get_block_idx()
        zero_words = pl.tile.full([1, SCALE_PAD], dtype=pl.INT32, value=0)
        zero_aux = pl.reinterpret_view(zero_words, pl.INT8, shape=[1, PACKED_AUX_BYTES])
        for expert in pl.range(worker, width, pl.tile.get_block_num()):
            count = pl.cast(pl.read(groups, [expert, 1]), pl.INDEX)
            if count > 0:
                base = pl.cast(pl.read(groups, [expert, 0]), pl.INDEX)
                tiles = (count + EXPERT_ROW_TILE - 1) // EXPERT_ROW_TILE
                end = tiles * EXPERT_ROW_TILE
                for offset in pl.range(count, end):
                    x_window = pl.store(zero_aux, [base + offset, D], x_window)
    return cleared


def make_moonep_routed_wave(cfg: MoonEPConfig):
    """Plan and execute the routed experts for one prefill wave."""
    from moe_common import N_LOCAL
    from prefill_moe import PREFILL_MOE_GROUPED_EXPERT_TILE, make_grouped_expert

    if cfg.experts_per_rank != N_LOCAL:
        raise ValueError("the home bank requires one layer of local expert weights")
    if EXPERT_ROW_TILE != PREFILL_MOE_GROUPED_EXPERT_TILE:
        raise ValueError("MoonEP row alignment must match the grouped expert tile")

    push_w1 = _make_projection_put(cfg, MOE_INTER, D, W13_STRIDE, W1_OFFSET, W1_SCALE_OFFSET)
    push_w3 = _make_projection_put(cfg, MOE_INTER, D, W13_STRIDE, W3_OFFSET, W3_SCALE_OFFSET)
    push_w2 = _make_projection_put(cfg, D, MOE_INTER, D, W2_OFFSET, W2_SCALE_OFFSET)
    capacity, ranks, experts_per_rank, topk = cfg.capacity, cfg.ranks, cfg.experts_per_rank, cfg.topk
    route_width = align_up(topk, ROUTE_TILE)
    slots, slot_width = cfg.slots, cfg.slot_width
    borrowing_enabled, use_persist, use_relay = cfg.borrowing_enabled, cfg.use_persist, cfg.use_relay
    grouped_cap, expert_width, owner_width = cfg.grouped_cap, cfg.expert_width, cfg.owner_width
    plan_routes = make_route_planner(cfg)
    total_slots = cfg.total_slots
    run_expert = make_grouped_expert(grouped_cap, tile_capacity=grouped_cap // 512 + 2, moonep=True)

    @pl.jit.inline(auto_scope=False)
    def expert_weights(
        w13: pl.Tensor[[total_slots * W13_STRIDE, D], pl.INT8],
        w2: pl.Tensor[[total_slots * D, MOE_INTER], pl.INT8],
        slot_scales: pl.Tensor[[total_slots, SLOT_SCALE_WIDTH], pl.FP32],
        weight_row: pl.Scalar[pl.INDEX],
    ):
        # Split the ND transfer buffers into whole matrices before assigning NZ layout.
        gate_row = weight_row * W13_STRIDE + W1_OFFSET
        up_row = weight_row * W13_STRIDE + W3_OFFSET
        down_row = weight_row * D + W2_OFFSET
        gate_slot = w13[gate_row : gate_row + MOE_INTER, :]
        up_slot = w13[up_row : up_row + MOE_INTER, :]
        down_slot = w2[down_row : down_row + D, :]
        gate_w: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ] = pl.slice(gate_slot, [MOE_INTER, D], [0, 0])
        up_w: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ] = pl.slice(up_slot, [MOE_INTER, D], [0, 0])
        down_w: pl.Tensor[[D, MOE_INTER], pl.INT8, pl.NZ] = pl.slice(down_slot, [D, MOE_INTER], [0, 0])
        s1 = slot_scales[weight_row : weight_row + 1, W1_SCALE_OFFSET : W1_SCALE_OFFSET + MOE_INTER]
        s3 = slot_scales[weight_row : weight_row + 1, W3_SCALE_OFFSET : W3_SCALE_OFFSET + MOE_INTER]
        s2 = slot_scales[weight_row : weight_row + 1, W2_SCALE_OFFSET : W2_SCALE_OFFSET + D]
        return gate_w, up_w, down_w, s1, s3, s2

    @pl.jit.inline(auto_scope=False)
    def dispatch_expert(
        x_window: pld.DistributedTensor[[grouped_cap, PACKED_WIDTH], pl.INT8],
        y_window: pld.DistributedTensor[[grouped_cap, D], pl.BF16],
        home_groups: pl.Tensor[[experts_per_rank, INDEX_WIDTH], pl.INT32],
        slot_groups: pl.Tensor[[slots, INDEX_WIDTH], pl.INT32],
        routed_w1: pl.Tensor[[experts_per_rank, MOE_INTER, D], pl.INT8, pl.NZ],
        routed_w1_scale: pl.Tensor[[experts_per_rank, MOE_INTER], pl.FP32],
        routed_w3: pl.Tensor[[experts_per_rank, MOE_INTER, D], pl.INT8, pl.NZ],
        routed_w3_scale: pl.Tensor[[experts_per_rank, MOE_INTER], pl.FP32],
        routed_w2: pl.Tensor[[experts_per_rank, D, MOE_INTER], pl.INT8, pl.NZ],
        routed_w2_scale: pl.Tensor[[experts_per_rank, D], pl.FP32],
        h_route_scale: pl.Tensor,
        slot_w1: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ],
        slot_w3: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ],
        slot_w2: pl.Tensor[[D, MOE_INTER], pl.INT8, pl.NZ],
        slot_s1: pl.Tensor[[1, MOE_INTER], pl.FP32],
        slot_s3: pl.Tensor[[1, MOE_INTER], pl.FP32],
        slot_s2: pl.Tensor[[1, D], pl.FP32],
        expert: pl.Scalar[pl.INDEX],
        my_cold_slot: pl.Scalar[pl.INDEX],
        home_rows_ready: pl.Scalar[pl.TASK_ID],
        slot_rows_ready: pl.Scalar[pl.TASK_ID],
        prev_y_retired: pl.Scalar[pl.TASK_ID],
        w13_ready: pl.Scalar[pl.TASK_ID],
        w2_ready: pl.Scalar[pl.TASK_ID],
    ) -> pl.Scalar[pl.TASK_ID]:
        # Merge local 2D views with matching NZ and scale types.
        w2_gate = prev_y_retired
        if expert < experts_per_rank:
            flat_base = pl.cast(pl.read(home_groups, [expert, 0]), pl.INDEX)
            n_rows = pl.read(home_groups, [expert, 1])
            w1 = routed_w1[expert]
            w3 = routed_w3[expert]
            w2 = routed_w2[expert]
            s1 = routed_w1_scale[expert : expert + 1, :]
            s3 = routed_w3_scale[expert : expert + 1, :]
            s2 = routed_w2_scale[expert : expert + 1, :]
            input_ready = home_rows_ready
        else:
            slot = expert - experts_per_rank
            flat_base = pl.cast(pl.read(slot_groups, [slot, 0]), pl.INDEX)
            n_rows = pl.read(slot_groups, [slot, 1])
            w1 = slot_w1
            w3 = slot_w3
            w2 = slot_w2
            s1 = slot_s1
            s3 = slot_s3
            s2 = slot_s2
            input_ready = slot_rows_ready
            if slot == my_cold_slot:
                input_ready = pl.system.task_dummy(deps=[slot_rows_ready, w13_ready])
                w2_gate = w2_ready

        return run_expert(
            x_window, x_window, y_window, h_route_scale, w1, s1, w3, s3, w2, s2,
            flat_base, n_rows, pl.const(0, pl.INDEX), input_ready, w2_gate,
        )

    @pl.jit.inline(auto_scope=False)
    def routed_wave(
        x_norm_i8: pl.Tensor[[capacity, D], pl.INT8],
        x_norm_scale: pl.Tensor[[capacity, 1], pl.FP32],
        indices: pl.Tensor[[capacity, topk], pl.INT32],
        route_weights: pl.Tensor[[capacity, topk], pl.FP32],
        shared_out: pl.Tensor[[capacity, D], pl.BF16],
        ordinals: pl.Tensor,
        prefix: pl.Tensor,
        prefix_done: pl.Scalar[pl.TASK_ID],
        hist_done: pl.Scalar[pl.TASK_ID],
        routed_w1: pl.Tensor[[experts_per_rank, MOE_INTER, D], pl.INT8, pl.NZ],
        routed_w1_scale: pl.Tensor[[experts_per_rank, MOE_INTER], pl.FP32],
        routed_w3: pl.Tensor[[experts_per_rank, MOE_INTER, D], pl.INT8, pl.NZ],
        routed_w3_scale: pl.Tensor[[experts_per_rank, MOE_INTER], pl.FP32],
        routed_w2: pl.Tensor[[experts_per_rank, D, MOE_INTER], pl.INT8, pl.NZ],
        routed_w2_scale: pl.Tensor[[experts_per_rank, D], pl.FP32],
        ffn_out: pl.Tensor[[capacity, D], pl.BF16],
        hist: pld.DistributedTensor,
        x_window: pld.DistributedTensor,
        y_window: pld.DistributedTensor,
        moonep_signals: pld.DistributedTensor,
        slot_w13: pld.DistributedTensor,
        slot_scales: pld.DistributedTensor,
        slot_w2: pld.DistributedTensor,
        resident_table: pld.DistributedTensor,
        resident_slot: pl.Tensor,
        layer_id: pl.Scalar[pl.INT32],
        active_tokens: pl.Scalar[pl.INT32],
        rank: pl.Scalar[pl.INDEX],
        epoch: pl.Scalar[pl.INT32],
        hist_base: pl.Scalar[pl.INDEX],
        emit_x_retire: pl.Scalar[pl.INT32],
        prev_plan: pl.Scalar[pl.TASK_ID],
        prev_x_retired: pl.Scalar[pl.TASK_ID],
        prev_y_retired: pl.Scalar[pl.TASK_ID],
    ):
        if use_persist:
            slot_base = pl.cast(layer_id, pl.INDEX) * slots
            layer_row_base = pl.cast(layer_id, pl.INDEX) * ranks
        else:
            slot_base = pl.const(0, pl.INDEX)
            layer_row_base = pl.const(0, pl.INDEX)

        allocation = pl.create_tensor([ranks, ranks, owner_width], dtype=pl.INT32)
        bases = pl.create_tensor([ranks, expert_width], dtype=pl.INT32)
        slot_experts = pl.create_tensor([ranks, slot_width], dtype=pl.INT32)
        slot_schedule = pl.create_tensor([ranks, INDEX_WIDTH], dtype=pl.INT32)
        edges = pl.create_tensor([ranks, INDEX_WIDTH], dtype=pl.INT32)
        locations = pl.create_tensor([capacity, INDEX_WIDTH], dtype=pl.INT32)
        home_groups = pl.create_tensor([experts_per_rank, INDEX_WIDTH], dtype=pl.INT32)
        slot_groups = pl.create_tensor([slots, INDEX_WIDTH], dtype=pl.INT32)
        locations, layout_done, locations_ready, slot_ready, has_borrow = plan_routes(
            indices, active_tokens, hist, ordinals, prefix,
            allocation, bases, slot_experts, edges, locations, home_groups, slot_groups,
            resident_slot, slot_schedule, resident_table,
            rank, hist_base, layer_row_base, prefix_done, hist_done, prev_plan,
        )

        active = pl.cast(active_tokens, pl.INDEX)
        worker_limit = pl.min(ROW_WORKERS, pl.system.available_aiv_count())
        send_workers = pl.min(worker_limit, pl.max(active, 1))
        # Stage only the per-route metadata. The quantized token already resides in GM.
        route_aux = pl.create_tensor([capacity * topk, PACKED_AUX_BYTES], dtype=pl.INT8)
        with pl.spmd(send_workers, name_hint="moonep_pack_aux"):
            worker = pl.tile.get_block_idx()
            for token in pl.range(worker, active, pl.tile.get_block_num()):
                x_scale = pl.read(x_norm_scale, [token, 0])
                weights = pl.load(route_weights, [token, 0], [1, route_width], valid_shape=[1, topk])
                aux = pl.tile.full([1, SCALE_PAD], dtype=pl.FP32, value=0.0)
                pl.write(aux, [0, 0], x_scale)
                for k in pl.range(topk):
                    pl.write(aux, [0, 1], pl.read(weights, [0, k]))
                    packed = pl.reinterpret_view(aux, pl.INT8, shape=[1, PACKED_AUX_BYTES])
                    route_aux = pl.store(packed, [token * topk + k, 0], route_aux)

        dispatch_window = x_window
        with pl.spmd(
            send_workers, name_hint="moonep_dispatch_tokens", deps=[locations_ready, prev_x_retired],
        ) as sent:
            worker = pl.tile.get_block_idx()
            for token in pl.range(worker, active, pl.tile.get_block_num()):
                addresses = pl.load(locations, [token, 0], [1, route_width], valid_shape=[1, topk])
                for k in pl.range(topk):
                    address = pl.cast(pl.read(addresses, [0, k]), pl.INDEX)
                    destination = address // grouped_cap
                    row = address % grouped_cap
                    route = token * topk + k
                    pld.tensor.put(dispatch_window, destination, x_norm_i8, [row, 0], [token, 0], [1, D])
                    pld.tensor.put(dispatch_window, destination, route_aux, [row, D], [route, 0], [1, PACKED_AUX_BYTES])
        dispatched = exchange_ready(edges, moonep_signals, rank, epoch, sent, ranks, SIG_X)

        # Cold fills and relays must wait for the previous token wave to retire.
        reuse_ready = pl.system.task_dummy(deps=[slot_ready, prev_y_retired])
        push_done = pl.array.create(1, pl.TASK_ID)
        push_done[0] = reuse_ready
        w13_ready = reuse_ready
        w2_ready = reuse_ready
        if has_borrow != 0:
            for peer in pl.range(ranks):
                if pl.read(slot_schedule, [peer, SCHED_DONOR]) == rank:
                    cold_slot = pl.cast(pl.read(slot_schedule, [peer, SCHED_COLD_SLOT]), pl.INDEX)
                    src_slot = pl.cast(pl.read(slot_schedule, [peer, SCHED_SRC_SLOT]), pl.INDEX)
                    dst = slot_base + cold_slot
                    if use_relay and src_slot >= 0:
                        src = slot_base + src_slot
                        sent1 = push_w1(slot_w13, slot_scales, slot_w13, slot_scales, peer, src, dst, reuse_ready, True)
                        sent3 = push_w3(slot_w13, slot_scales, slot_w13, slot_scales, peer, src, dst, reuse_ready, True)
                        w13_done = pl.system.task_dummy(deps=[sent1, sent3])
                        sent2 = push_w2(slot_w2, slot_scales, slot_w2, slot_scales, peer, src, dst, w13_done, True)
                    else:
                        expert = pl.read(slot_experts, [peer, cold_slot])
                        local = pl.cast(expert % experts_per_rank, pl.INDEX)
                        sent1 = push_w1(
                            routed_w1, routed_w1_scale, slot_w13, slot_scales,
                            peer, local, dst, reuse_ready, False,
                        )
                        sent3 = push_w3(
                            routed_w3, routed_w3_scale, slot_w13, slot_scales,
                            peer, local, dst, reuse_ready, False,
                        )
                        w13_done = pl.system.task_dummy(deps=[sent1, sent3])
                        sent2 = push_w2(
                            routed_w2, routed_w2_scale, slot_w2, slot_scales,
                            peer, local, dst, w13_done, False,
                        )
                    with pl.at(level=pl.Level.CORE_GROUP, name_hint="moonep_publish_w13", deps=[sent1, sent3]) as w13:
                        pld.system.notify(moonep_signals, peer, [SIG_W13 * ranks + rank, 0], epoch, op=pld.NotifyOp.Set)
                    with pl.at(level=pl.Level.CORE_GROUP, name_hint="moonep_publish_w2", deps=[sent2]) as w2:
                        pld.system.notify(moonep_signals, peer, [SIG_W2 * ranks + rank, 0], epoch, op=pld.NotifyOp.Set)
                    prev_push = push_done[0]
                    push_done[0] = pl.system.task_dummy(deps=[prev_push, w13, w2])

            my_donor = pl.cast(pl.read(slot_schedule, [rank, SCHED_DONOR]), pl.INDEX)
            if my_donor >= 0:
                w13_ready = wait_weights(moonep_signals, my_donor, epoch, reuse_ready, ranks, SIG_W13)
                w2_ready = wait_weights(moonep_signals, my_donor, epoch, reuse_ready, ranks, SIG_W2)

        # Home projections can start before the previous wave releases Y.
        home_tail_window = x_window
        home_tails = zero_tail_scales(home_groups, home_tail_window, layout_done, prev_x_retired, experts_per_rank)
        home_rows_ready = pl.system.task_dummy(deps=[home_tails, dispatched])
        total_experts = pl.const(experts_per_rank, pl.INDEX)
        my_cold_slot = pl.const(-1, pl.INDEX)
        slot_rows_ready = prev_y_retired
        if borrowing_enabled and has_borrow != 0:
            if pl.read(slot_schedule, [rank, SCHED_HAS_WORK]) != 0:
                my_cold_slot = pl.cast(pl.read(slot_schedule, [rank, SCHED_COLD_SLOT]), pl.INDEX)
                slot_tail_window = x_window
                slot_tails = zero_tail_scales(slot_groups, slot_tail_window, layout_done, prev_x_retired, slots)
                slot_rows_ready = pl.system.task_dummy(deps=[slot_tails, dispatched, prev_y_retired])
                total_experts = pl.const(experts_per_rank + slots, pl.INDEX)

        h_route_scale = pl.create_tensor([grouped_cap, 1], dtype=pl.FP32, manual_dep=True)
        expert_done = pl.array.create(experts_per_rank + slots, pl.TASK_ID)
        for expert in pl.parallel(total_experts):
            # Form local NZ descriptors only. Home iterations never read the slot payload.
            weight_row = slot_base + pl.max(0, expert - experts_per_rank)
            gate_w, up_w, down_w, s1, s3, s2 = expert_weights(slot_w13, slot_w2, slot_scales, weight_row)
            expert_done[expert] = dispatch_expert(
                x_window, y_window, home_groups, slot_groups,
                routed_w1, routed_w1_scale, routed_w3, routed_w3_scale, routed_w2, routed_w2_scale,
                h_route_scale, gate_w, up_w, down_w, s1, s3, s2, expert, my_cold_slot,
                home_rows_ready, slot_rows_ready, prev_y_retired, w13_ready, w2_ready,
            )
        all_y_written = pl.system.task_dummy(deps=[expert_done, home_rows_ready, slot_rows_ready])
        x_retired = all_y_written
        if emit_x_retire != 0:
            x_retired = retire_transport(
                moonep_signals, rank, epoch, all_y_written, ranks, SIG_X_RETIRED,
                "moonep_x_retire_rows", "moonep_x_retire_wait",
            )

        y_ready = exchange_ready(edges, moonep_signals, rank, epoch, all_y_written, ranks, SIG_Y)
        with pl.spmd(
            pl.min(capacity, worker_limit), name_hint="moonep_combine_rows", deps=[y_ready],
        ) as combined_done:
            worker = pl.tile.get_block_idx()
            for token in pl.range(worker, capacity, pl.tile.get_block_num()):
                if token < active:
                    return_addresses = pl.load(locations, [token, 0], [1, route_width], valid_shape=[1, topk])
                    shared = pl.load(shared_out, [token, 0], [1, D])
                    total = pl.cast(shared, pl.FP32)
                    for k in pl.range(topk):
                        result_address = pl.cast(pl.read(return_addresses, [0, k]), pl.INDEX)
                        owner = result_address // grouped_cap
                        result_row = result_address % grouped_cap
                        if owner == rank:
                            value = pl.load(y_window, [result_row, 0], [1, D])
                        else:
                            value = pld.tile.remote_load(y_window, owner, [result_row, 0], [1, D])
                        total = pl.add(total, pl.cast(value, pl.FP32))
                    result = pl.cast(total, pl.BF16, mode="rint")
                    ffn_out = pl.store(result, [token, 0], ffn_out)
                else:
                    zero = pl.tile.full([1, D], dtype=pl.BF16, value=0.0)
                    ffn_out = pl.store(zero, [token, 0], ffn_out)

        all_published = push_done[0]
        reads_and_puts_done = pl.system.task_dummy(deps=[combined_done, all_published])
        retired = retire_transport(
            moonep_signals, rank, epoch, reads_and_puts_done, ranks, SIG_RETIRED,
            "moonep_retire_rows", "moonep_retire_wait",
        )
        return combined_done, x_retired, retired, slot_ready

    return routed_wave


def check_moonep_config(cfg: MoonEPConfig) -> None:
    """Validate the MoonEP wave and weight layout against the imported DSpark model."""
    from moe_common import (
        EPLB_ENABLED, NUM_REDUNDANT_EXPERTS, N_EXPERTS_GLOBAL, N_LOCAL, N_RANKS, TOPK, T,
    )

    check_moonep_layout(EPLB_ENABLED, NUM_REDUNDANT_EXPERTS)

    import prefill_moe as moe
    from expert_shared import QUANT_TILE as SHARED_QUANT_TILE
    from gate import GATE_D_TILE, GATE_N_TILE, N_EXPERTS, SCORE_PAD, TOPK_PAD

    if T <= 0 or cfg.capacity % T:
        raise ValueError(f"MoonEP capacity must be a multiple of the gate capacity {T}")
    if (cfg.ranks, cfg.experts_per_rank, cfg.topk) != (N_RANKS, N_LOCAL, TOPK):
        raise ValueError("MoonEP ranks, experts per rank and top-k must match the DSpark gate")
    if cfg.ranks * cfg.experts_per_rank != N_EXPERTS_GLOBAL:
        raise ValueError("MoonEP requires one home expert per logical expert")

    if N_EXPERTS != N_EXPERTS_GLOBAL or N_EXPERTS > SCORE_PAD or N_EXPERTS % GATE_N_TILE:
        raise ValueError(f"MoonEP gate width must match the model and fit {SCORE_PAD} scores in tiles of {GATE_N_TILE}")
    if TOPK > TOPK_PAD:
        raise ValueError(f"MoonEP top-k exceeds the gate capacity {TOPK_PAD}")
    if cfg.num_layers > FLASH.num_hidden_layers:
        raise ValueError("MoonEP layer count exceeds the model depth")
    hidden_tiles = (GATE_D_TILE, moe.PREFILL_K_TILE, moe.PREFILL_D_OUT_TILE, moe.PREFILL_W2_NZ_C0)
    if D <= 0 or any(D % tile for tile in hidden_tiles):
        raise ValueError("MoonEP hidden size must align to the gate, GEMM and NZ tiles")
    inter_tiles = (
        moe.PREFILL_INTER_K_TILE, moe.PREFILL_MM_INTER_TILE, moe.PREFILL_ACT_INTER_TILE,
        moe.PREFILL_QUANT_TILE, SHARED_QUANT_TILE,
    )
    nz_aligned = moe.PREFILL_QUANT_TILE % moe.PREFILL_W2_NZ_C0 == 0
    if MOE_INTER <= 0 or any(MOE_INTER % tile for tile in inter_tiles) or not nz_aligned:
        raise ValueError("MoonEP intermediate size must align to the GEMM, activation and NZ tiles")
    for rows, cols in ((MOE_INTER, D), (D, MOE_INTER)):
        stripe = _stripe_rows(cols)
        if not stripe or rows % stripe or rows < cfg.workers_per_slot or rows * WORD_BYTES > STAGING_BYTES:
            raise ValueError("MoonEP weight and scale transfers must fit whole stripes in the staging budget")


def make_prefill_moonep_local(cfg: MoonEPConfig):
    """Run a CP rank's live rows in fixed-capacity EP waves."""
    check_moonep_config(cfg)

    from expert_shared import expert_shared
    from gate import gate
    from moe_common import HC_DIM, HC_MULT, MIX_HC, N_EXPERTS_GLOBAL, N_LOCAL, TOPK, VOCAB, T
    from prefill_moe import (
        PREFILL_LOCAL_T_DYN, prefill_hc_post, prefill_hc_pre, prefill_wave_stage_inputs, prefill_wave_store_tail,
    )

    capacity, ranks, slots = cfg.capacity, cfg.ranks, cfg.slots
    expert_width, use_persist = cfg.expert_width, cfg.use_persist
    routed_wave = make_moonep_routed_wave(cfg)

    @pl.jit.inline(auto_scope=False)
    def prefill_moonep_local(
        attn_out_local: pl.Tensor[[PREFILL_LOCAL_T_DYN, HC_MULT, D], pl.FP32],
        hc_ffn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
        hc_ffn_scale: pl.Tensor[[3], pl.FP32],
        hc_ffn_base: pl.Tensor[[MIX_HC], pl.FP32],
        norm_w: pl.Tensor[[D], pl.BF16],
        gate_w: pl.Tensor[[N_EXPERTS_GLOBAL, D], pl.FP32],
        gate_bias: pl.Tensor[[N_EXPERTS_GLOBAL], pl.FP32],
        tid2eid: pl.Tensor[[VOCAB, TOPK], pl.INT32],
        input_ids_local: pl.Tensor[[PREFILL_LOCAL_T_DYN], pl.INT64],
        routed_w1: pl.Tensor[[N_LOCAL, MOE_INTER, D], pl.INT8, pl.NZ],
        routed_w1_scale: pl.Tensor[[N_LOCAL, MOE_INTER], pl.FP32],
        routed_w3: pl.Tensor[[N_LOCAL, MOE_INTER, D], pl.INT8, pl.NZ],
        routed_w3_scale: pl.Tensor[[N_LOCAL, MOE_INTER], pl.FP32],
        routed_w2: pl.Tensor[[N_LOCAL, D, MOE_INTER], pl.INT8, pl.NZ],
        routed_w2_scale: pl.Tensor[[N_LOCAL, D], pl.FP32],
        shared_w1: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ],
        shared_w1_scale: pl.Tensor[[MOE_INTER], pl.FP32],
        shared_w3: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ],
        shared_w3_scale: pl.Tensor[[MOE_INTER], pl.FP32],
        shared_w2: pl.Tensor[[D, MOE_INTER], pl.INT8, pl.NZ],
        shared_w2_scale: pl.Tensor[[D], pl.FP32],
        x_hc_local: pl.Tensor[[PREFILL_LOCAL_T_DYN, HC_MULT, D], pl.FP32],
        x_mixed_local: pl.Tensor[[PREFILL_LOCAL_T_DYN, D], pl.BF16],
        post_ffn_local: pl.Tensor[[PREFILL_LOCAL_T_DYN, HC_MULT], pl.FP32],
        comb_ffn_local: pl.Tensor[[PREFILL_LOCAL_T_DYN, HC_MULT * HC_MULT], pl.FP32],
        ffn_out_local: pl.Tensor[[PREFILL_LOCAL_T_DYN, D], pl.BF16],
        hist: pld.DistributedTensor,
        x_window: pld.DistributedTensor,
        y_window: pld.DistributedTensor,
        moonep_signals: pld.DistributedTensor,
        slot_w13: pld.DistributedTensor,
        slot_scales: pld.DistributedTensor,
        slot_w2: pld.DistributedTensor,
        resident_table: pld.DistributedTensor,
        stage_token: pl.Tensor[[1], pl.INT32],
        layer_completion: pl.Tensor[[1], pl.INT32],
        layer_id: pl.Scalar[pl.INT32],
        my_rank: pl.Scalar[pl.INT32],
        group_tokens: pl.Scalar[pl.INT32],
        local_base: pl.Scalar[pl.INT32],
    ) -> pl.Tensor[[PREFILL_LOCAL_T_DYN, HC_MULT, D], pl.FP32]:
        """Run one local prefill layer in fixed-capacity MoonEP waves."""
        local_rows, local_valid = prefill_hc_pre(
            attn_out_local, hc_ffn_fn, hc_ffn_scale, hc_ffn_base,
            x_mixed_local, post_ffn_local, comb_ffn_local, ffn_out_local, group_tokens, local_base,
        )
        # All EP ranks participate in every physical wave, including empty CP slices.
        num_waves = (local_rows + capacity - 1) // capacity
        num_waves_i32 = pl.cast(num_waves, pl.INT32)
        tail_workers = pl.min(capacity, pl.system.available_aiv_count())
        rank = pl.cast(my_rank, pl.INDEX)
        layer_epoch = pl.create_tensor([1], dtype=pl.INT32)
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="moonep_wave_fence") as layer_start:
            previous_epoch = pl.read(stage_token, [0])
            pl.write(layer_epoch, [0], pl.max(previous_epoch, layer_id * num_waves_i32))
        epoch_base = pl.read(layer_epoch, [0])

        hist_page_free = pl.array.create(HIST_PAGES, pl.TASK_ID)
        for hist_page in pl.unroll(HIST_PAGES):
            hist_page_free[hist_page] = layer_start
        plan_done = pl.array.create(1, pl.TASK_ID)
        if use_persist:
            resident_slot, slot_loaded = load_resident_slots(
                resident_table, pl.cast(layer_id, pl.INDEX) * ranks, ranks, slots, layer_start,
            )
            plan_done[0] = slot_loaded
        else:
            resident_slot = create_resident_slots(ranks, slots)
            plan_done[0] = layer_start
        x_free = pl.array.create(1, pl.TASK_ID)
        x_free[0] = layer_start
        y_free = pl.array.create(1, pl.TASK_ID)
        y_free[0] = layer_start
        output_done = pl.array.create(1, pl.TASK_ID)
        output_done[0] = layer_start
        for wave in pl.range(num_waves):
            wave_i32 = pl.cast(wave, pl.INT32)
            moe_epoch = epoch_base + wave_i32 + pl.const(1, pl.INT32)
            emit_x_retire = pl.cast(wave + 1 < num_waves, pl.INT32)
            page = pl.cast(moe_epoch % HIST_PAGES, pl.INDEX)
            with pl.scope():
                ffn_out_step = ffn_out_local
                local_wave_base = wave * capacity
                wave_rows = pl.max(0, pl.min(capacity, local_valid - local_wave_base))
                wave_rows_i32 = pl.cast(wave_rows, pl.INT32)
                x_mixed_wave, input_ids_wave, ffn_wave = prefill_wave_stage_inputs(
                    x_mixed_local, input_ids_local, ffn_out_step, local_wave_base, wave_rows, tail_workers, capacity,
                )

                x_norm_i8 = pl.create_tensor([capacity, D], dtype=pl.INT8)
                x_norm_scale = pl.create_tensor([capacity, 1], dtype=pl.FP32)
                indices = pl.create_tensor([capacity, TOPK], dtype=pl.INT32)
                route_weights = pl.create_tensor([capacity, TOPK], dtype=pl.FP32)
                for start in pl.range(0, capacity, T):
                    active = pl.cast(pl.max(0, pl.min(T, wave_rows - start)), pl.INT32)
                    gate(
                        x_mixed_wave[start : start + T], norm_w, gate_w, gate_bias, layer_id, active,
                        tid2eid, input_ids_wave[start : start + T],
                        x_norm_i8[start : start + T], x_norm_scale[start : start + T],
                        indices[start : start + T], route_weights[start : start + T],
                    )

                # Exchange histogram pages concurrently with shared expert computation.
                hist_base = page * ranks
                hist_free = hist_page_free[page]
                ordinals, prefix, prefix_done, hist_done = exchange_route_histogram(
                    indices, wave_rows_i32, hist, moonep_signals, rank, moe_epoch,
                    ranks, capacity, expert_width, TOPK, hist_base, hist_free,
                )

                shared_out = pl.create_tensor([capacity, D], dtype=pl.BF16)
                for start in pl.range(0, capacity, T):
                    if start < wave_rows:
                        child_shared = shared_out[start : start + T, :]
                        expert_shared(
                            x_norm_i8[start : start + T], x_norm_scale[start : start + T],
                            shared_w1, shared_w1_scale, shared_w3, shared_w3_scale,
                            shared_w2, shared_w2_scale, child_shared,
                        )

                prev_plan = plan_done[0]
                prev_x_retired = x_free[0]
                prev_y_retired = y_free[0]
                combined_done, x_retired, y_retired, planned = routed_wave(
                    x_norm_i8, x_norm_scale, indices, route_weights, shared_out,
                    ordinals, prefix, prefix_done, hist_done,
                    routed_w1, routed_w1_scale, routed_w3, routed_w3_scale, routed_w2, routed_w2_scale,
                    ffn_wave,
                    hist, x_window, y_window, moonep_signals,
                    slot_w13, slot_scales, slot_w2,
                    resident_table, resident_slot,
                    layer_id, wave_rows_i32, rank, moe_epoch, hist_base, emit_x_retire,
                    prev_plan, prev_x_retired, prev_y_retired,
                )
                plan_done[0] = planned
                x_free[0] = x_retired
                y_free[0] = y_retired
                # All peers have finished reading this histogram page at Y retirement.
                hist_page_free[page] = y_retired
                previous_output = output_done[0]
                output_done[0] = combined_done
                if wave_rows < capacity:
                    tail_ready = pl.system.task_dummy(deps=[combined_done, previous_output])
                    output_done[0] = prefill_wave_store_tail(
                        ffn_out_step, ffn_wave, local_wave_base, wave_rows, tail_ready, tail_workers, capacity,
                    )

        last_output = output_done[0]
        last_y_retired = y_free[0]
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="moonep_layer_publish", deps=[last_output, last_y_retired]):
            completed_epoch = epoch_base + num_waves_i32
            # Order the local signal clear after the final wave's output and peer retirement.
            pl.write(moonep_signals, [SIG_CLEAR * ranks + rank, 1], completed_epoch)
            pl.write(stage_token, [0], completed_epoch)
            pl.write(layer_completion, [0], layer_id + pl.const(1, pl.INT32))

        return prefill_hc_post(
            ffn_out_local, attn_out_local, post_ffn_local, comb_ffn_local,
            x_hc_local, group_tokens, local_valid,
        )

    return prefill_moonep_local


def _make_moonep_layer(cfg: MoonEPConfig, rounds: int, local_rows: int, weight_layers=1, *, empty_group=False):
    """Submit successive steps on the same windows, including the serving signal retirement."""
    from moe_common import HC_DIM, HC_MULT, MIX_HC, N_EXPERTS_GLOBAL, N_LOCAL, N_RANKS, TOPK, VOCAB

    ranks, expert_width, grouped_cap = cfg.ranks, cfg.expert_width, cfg.grouped_cap
    slots, table_rows, slot_width = cfg.total_slots, cfg.cache_layers * ranks, cfg.slot_width
    if table_rows * slot_width * WORD_BYTES > A3_VECTOR_BYTES:
        raise ValueError("standalone resident snapshot exceeds A3 vector memory")
    signal_rows = MOONEP_SIGNAL_CHANNELS * ranks
    prefill_moonep_local = make_prefill_moonep_local(cfg)
    # Consecutive layers rotate each rank's expert bank by one expert.
    bank_size = N_LOCAL + weight_layers - 1
    # An idle CP slice still belongs to a live group unless the whole group is empty.
    group_offset = 0 if empty_group else local_rows

    @pl.jit(auto_scope=False)
    def moonep_layer(
        x_hc: pl.Tensor[[local_rows, HC_MULT, D], pl.FP32],
        hc_ffn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
        hc_ffn_scale: pl.Tensor[[3], pl.FP32],
        hc_ffn_base: pl.Tensor[[MIX_HC], pl.FP32],
        norm_w: pl.Tensor[[D], pl.BF16],
        gate_w: pl.Tensor[[N_EXPERTS_GLOBAL, D], pl.FP32],
        gate_bias: pl.Tensor[[N_EXPERTS_GLOBAL], pl.FP32],
        tid2eid: pl.Tensor[[VOCAB, TOPK], pl.INT32],
        input_ids: pl.Tensor[[local_rows], pl.INT64],
        routed_w1: pl.Tensor[[bank_size, MOE_INTER, D], pl.INT8, pl.NZ],
        routed_w1_scale: pl.Tensor[[bank_size, MOE_INTER], pl.FP32],
        routed_w3: pl.Tensor[[bank_size, MOE_INTER, D], pl.INT8, pl.NZ],
        routed_w3_scale: pl.Tensor[[bank_size, MOE_INTER], pl.FP32],
        routed_w2: pl.Tensor[[bank_size, D, MOE_INTER], pl.INT8, pl.NZ],
        routed_w2_scale: pl.Tensor[[bank_size, D], pl.FP32],
        shared_w1: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ],
        shared_w1_scale: pl.Tensor[[MOE_INTER], pl.FP32],
        shared_w3: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ],
        shared_w3_scale: pl.Tensor[[MOE_INTER], pl.FP32],
        shared_w2: pl.Tensor[[D, MOE_INTER], pl.INT8, pl.NZ],
        shared_w2_scale: pl.Tensor[[D], pl.FP32],
        num_tokens: pl.Tensor[[1], pl.INT32],
        hist: pl.InOut[pld.DistributedTensor[[HIST_PAGES * ranks, expert_width], pl.INT32]],
        x_window: pl.InOut[pld.DistributedTensor[[grouped_cap, PACKED_WIDTH], pl.INT8]],
        y_window: pl.InOut[pld.DistributedTensor[[grouped_cap, D], pl.BF16]],
        moonep_signals: pl.InOut[pld.DistributedTensor[[signal_rows, SIGNAL_WIDTH], pl.INT32]],
        slot_w13: pl.InOut[pld.DistributedTensor[[slots * W13_STRIDE, D], pl.INT8]],
        slot_scales: pl.InOut[pld.DistributedTensor[[slots, SLOT_SCALE_WIDTH], pl.FP32]],
        slot_w2: pl.InOut[pld.DistributedTensor[[slots * D, MOE_INTER], pl.INT8]],
        resident_table: pl.InOut[pld.DistributedTensor[[table_rows, slot_width], pl.INT32]],
        x_next: pl.InOut[pl.Tensor[[local_rows, HC_MULT, D], pl.FP32]],
        ffn_out: pl.Out[pl.Tensor[[local_rows, D], pl.BF16]],
        signals: pl.Out[pl.Tensor[[MOONEP_SIGNAL_CHANNELS, ranks], pl.INT32]],
        residents: pl.Out[pl.Tensor[[table_rows, slot_width], pl.INT32]],
        layer_id: pl.Scalar[pl.INT32],
        round_id: pl.Scalar[pl.INDEX],
        rank: pl.Scalar[pl.INDEX],
    ) -> None:
        stage_token = pl.create_tensor([1], dtype=pl.INT32)
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="moonep_step_start"):
            pl.write(stage_token, [0], pl.const(0, pl.INT32))

        layer_completion = pl.create_tensor([1], dtype=pl.INT32)
        x_mixed = pl.create_tensor([local_rows, D], dtype=pl.BF16)
        post = pl.create_tensor([local_rows, HC_MULT], dtype=pl.FP32)
        comb = pl.create_tensor([local_rows, HC_MULT * HC_MULT], dtype=pl.FP32)
        offset = round_id % weight_layers
        current_layer = layer_id + pl.cast(offset, pl.INT32)
        # A zero-length group skips HC and preserves the zero-initialized x_next.
        live = pl.read(num_tokens, [0])
        local_base = pl.const(group_offset, pl.INT32)
        prefill_moonep_local(
            x_hc, hc_ffn_fn, hc_ffn_scale, hc_ffn_base,
            norm_w, gate_w, gate_bias, tid2eid, input_ids,
            routed_w1[offset : offset + N_LOCAL, :, :], routed_w1_scale[offset : offset + N_LOCAL, :],
            routed_w3[offset : offset + N_LOCAL, :, :], routed_w3_scale[offset : offset + N_LOCAL, :],
            routed_w2[offset : offset + N_LOCAL, :, :], routed_w2_scale[offset : offset + N_LOCAL, :],
            shared_w1, shared_w1_scale, shared_w3, shared_w3_scale, shared_w2, shared_w2_scale,
            x_next, x_mixed, post, comb, ffn_out,
            hist, x_window, y_window, moonep_signals,
            slot_w13, slot_scales, slot_w2,
            resident_table, stage_token, layer_completion,
            current_layer, pl.cast(rank, pl.INT32), local_base + live, local_base,
        )

        # Snapshot the final wave tickets before the local clear.
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="moonep_step_snapshot"):
            completed = pl.read(stage_token, [0])
            for channel in pl.range(SIG_CLEAR):
                for src in pl.range(ranks):
                    ticket = pl.read(moonep_signals, [channel * ranks + src, 0])
                    pl.write(signals, [channel, src], ticket)
            saved = pl.load(resident_table, [0, 0], [table_rows, slot_width])
            pl.store(saved, [0, 0], residents)
            pl.write(moonep_signals, [SIG_CLEAR * ranks + rank, 1], completed)
        cleared = clear_moonep_signals(moonep_signals, pl.cast(rank, pl.INT32), ranks)
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="moonep_check_clear", deps=[cleared]) as _checked:
            for src in pl.range(ranks):
                generation = pl.read(moonep_signals, [SIG_CLEAR * ranks + src, 0])
                pl.write(signals, [SIG_CLEAR, src], generation)

    @pl.jit.host
    def l3_moonep_layer(
        x_hc: pl.Tensor[[rounds, N_RANKS, local_rows, HC_MULT, D], pl.FP32],
        hc_ffn_fn: pl.Tensor[[N_RANKS, MIX_HC, HC_DIM], pl.FP32],
        hc_ffn_scale: pl.Tensor[[N_RANKS, 3], pl.FP32],
        hc_ffn_base: pl.Tensor[[N_RANKS, MIX_HC], pl.FP32],
        norm_w: pl.Tensor[[N_RANKS, D], pl.BF16],
        gate_w: pl.Tensor[[N_RANKS, N_EXPERTS_GLOBAL, D], pl.FP32],
        gate_bias: pl.Tensor[[N_RANKS, N_EXPERTS_GLOBAL], pl.FP32],
        tid2eid: pl.Tensor[[N_RANKS, VOCAB, TOPK], pl.INT32],
        input_ids: pl.Tensor[[rounds, N_RANKS, local_rows], pl.INT64],
        routed_w1: pl.Tensor[[N_RANKS, bank_size, MOE_INTER, D], pl.INT8],
        routed_w1_scale: pl.Tensor[[N_RANKS, bank_size, MOE_INTER], pl.FP32],
        routed_w3: pl.Tensor[[N_RANKS, bank_size, MOE_INTER, D], pl.INT8],
        routed_w3_scale: pl.Tensor[[N_RANKS, bank_size, MOE_INTER], pl.FP32],
        routed_w2: pl.Tensor[[N_RANKS, bank_size, D, MOE_INTER], pl.INT8],
        routed_w2_scale: pl.Tensor[[N_RANKS, bank_size, D], pl.FP32],
        shared_w1: pl.Tensor[[N_RANKS, MOE_INTER, D], pl.INT8],
        shared_w1_scale: pl.Tensor[[N_RANKS, MOE_INTER], pl.FP32],
        shared_w3: pl.Tensor[[N_RANKS, MOE_INTER, D], pl.INT8],
        shared_w3_scale: pl.Tensor[[N_RANKS, MOE_INTER], pl.FP32],
        shared_w2: pl.Tensor[[N_RANKS, D, MOE_INTER], pl.INT8],
        shared_w2_scale: pl.Tensor[[N_RANKS, D], pl.FP32],
        num_tokens: pl.Tensor[[ranks, 1], pl.INT32],
        x_next: pl.InOut[pl.Tensor[[rounds, N_RANKS, local_rows, HC_MULT, D], pl.FP32]],
        ffn_out: pl.Out[pl.Tensor[[rounds, ranks, local_rows, D], pl.BF16]],
        signals: pl.Out[pl.Tensor[[rounds, ranks, MOONEP_SIGNAL_CHANNELS, ranks], pl.INT32]],
        residents: pl.Out[pl.Tensor[[rounds, ranks, table_rows, slot_width], pl.INT32]],
        layer_id: pl.Scalar[pl.INT32],
    ) -> None:
        hist_buf = pld.alloc_window_buffer([HIST_PAGES * ranks, expert_width], dtype=pl.INT32)
        x_window_buf = pld.alloc_window_buffer([grouped_cap, PACKED_WIDTH], dtype=pl.INT8)
        y_window_buf = pld.alloc_window_buffer([grouped_cap, D], dtype=pl.BF16)
        signals_buf = pld.alloc_window_buffer([signal_rows, SIGNAL_WIDTH], dtype=pl.INT32)
        slot_w13_buf = pld.alloc_window_buffer([slots * W13_STRIDE, D], dtype=pl.INT8)
        slot_scales_buf = pld.alloc_window_buffer([slots, SLOT_SCALE_WIDTH], dtype=pl.FP32)
        slot_w2_buf = pld.alloc_window_buffer([slots * D, MOE_INTER], dtype=pl.INT8)
        resident_buf = pld.alloc_window_buffer([table_rows, slot_width], dtype=pl.INT32)
        for round_id in pl.range(rounds):
            for r in pl.range(pld.world_size()):
                hist = pld.window(hist_buf, [HIST_PAGES * ranks, expert_width], dtype=pl.INT32)
                x_window = pld.window(x_window_buf, [grouped_cap, PACKED_WIDTH], dtype=pl.INT8)
                y_window = pld.window(y_window_buf, [grouped_cap, D], dtype=pl.BF16)
                moonep_signals = pld.window(signals_buf, [signal_rows, SIGNAL_WIDTH], dtype=pl.INT32)
                slot_w13 = pld.window(slot_w13_buf, [slots * W13_STRIDE, D], dtype=pl.INT8)
                slot_scales = pld.window(slot_scales_buf, [slots, SLOT_SCALE_WIDTH], dtype=pl.FP32)
                slot_w2 = pld.window(slot_w2_buf, [slots * D, MOE_INTER], dtype=pl.INT8)
                resident_table = pld.window(resident_buf, [table_rows, slot_width], dtype=pl.INT32)
                moonep_layer(
                    x_hc[round_id, r], hc_ffn_fn[r], hc_ffn_scale[r], hc_ffn_base[r],
                    norm_w[r], gate_w[r], gate_bias[r], tid2eid[r], input_ids[round_id, r],
                    routed_w1[r], routed_w1_scale[r], routed_w3[r], routed_w3_scale[r],
                    routed_w2[r], routed_w2_scale[r],
                    shared_w1[r], shared_w1_scale[r], shared_w3[r], shared_w3_scale[r],
                    shared_w2[r], shared_w2_scale[r],
                    num_tokens[r], hist, x_window, y_window, moonep_signals,
                    slot_w13, slot_scales, slot_w2,
                    resident_table,
                    x_next[round_id, r], ffn_out[round_id, r], signals[round_id, r], residents[round_id, r],
                    layer_id, round_id, r, device=r,
                )

    return l3_moonep_layer


def golden_moe_rounds(tensors, cfg: MoonEPConfig, case: str):
    """Replay routing, slot replacements and cumulative signal tickets one token wave at a time."""
    import torch
    from moe_common import TOPK, T, golden_moe
    from prefill_moonep_plan import _allocate, _Move, _reference_routes, _route_reference, _slot_plan

    ranks = cfg.ranks
    active = tensors["num_tokens"].flatten()
    first_layer = int(tensors["layer_id"])
    rounds, _, local_rows = tensors["input_ids"].shape
    num_waves = (local_rows + cfg.capacity - 1) // cfg.capacity
    if case == "wave-tail":
        if num_waves < 2 or local_rows % cfg.capacity != 1 or active.tolist() != [local_rows, 0]:
            raise ValueError("wave-tail requires full waves, one physical tail row and one empty rank")
    saved = torch.zeros_like(tensors["residents"][0, 0])
    weight_layers = tensors["routed_w1"].shape[1] - cfg.experts_per_rank + 1
    for step in range(rounds):
        layer_offset = step % weight_layers
        layer = first_layer + layer_offset
        base = layer * ranks if cfg.use_persist else 0
        step_inputs = dict(tensors, layer_id=layer)
        for name, tensor in tensors.items():
            if name.startswith("routed_w"):
                step_inputs[name] = tensor[:, layer_offset : layer_offset + cfg.experts_per_rank]
        residents = saved[base : base + ranks, :cfg.slots] - 1
        signals = tensors["signals"][step].zero_()
        step_moves = []
        if case == "balanced":
            expert_counts = torch.zeros(cfg.ranks * cfg.experts_per_rank, dtype=torch.int64)
        for wave in range(num_waves):
            start = wave * cfg.capacity
            live = (active - start).clamp(0, cfg.capacity)
            physical = min(cfg.capacity, local_rows - start)
            indices = torch.zeros(ranks, cfg.capacity, TOPK, dtype=torch.int32)
            for offset in range(0, physical, T):
                child_counts = (live - offset).clamp(0, T)
                inputs = dict(step_inputs, num_tokens=child_counts, output_tokens=child_counts)
                inputs["route_indices"] = indices[:, offset : offset + T]
                child = start + offset
                size = min(T, physical - offset)
                for key in ("x_hc", "input_ids", "x_next", "ffn_out"):
                    view = tensors[key][step, :, child : child + size]
                    if size == T:
                        inputs[key] = view
                    else:
                        inputs[key] = view.new_zeros((ranks, T, *view.shape[2:]))
                        inputs[key][:, :size].copy_(view)
                golden_moe(inputs)
                if size < T:
                    for key in ("x_next", "ffn_out"):
                        tensors[key][step, :, child : child + size].copy_(inputs[key][:, :size])

            routes, hist = _reference_routes(indices, live.tolist(), cfg)
            if case == "balanced":
                wave_counts = hist.sum(0)
                if wave_counts.max() - wave_counts.min() > 1:
                    counts = wave_counts.tolist()
                    raise ValueError(f"unbalanced live expert counts in step {step}, wave {wave}: {counts}")
                expert_counts += wave_counts
            allocation, moves = _allocate(hist, cfg, residents)
            if case in ("cross-layer", "empty-group", "wave-tail"):
                expected_rows = cfg.capacity if case == "wave-tail" else 512
                sender = 0 if step < weight_layers and wave == 0 else SLOT_EMPTY
                tail = case == "wave-tail" and physical == 1
                expected = [] if tail else [_Move(1, 0, expected_rows, sender, SLOT_EMPTY)]
                if moves != expected:
                    raise ValueError(f"layer {layer}, wave {wave} expected moves {expected}, got {moves}")
            table, schedule = _slot_plan(moves, cfg, residents)
            step_moves.extend(moves)
            _, edges, _ = _route_reference(routes, allocation, table, cfg)

            epoch = layer * num_waves + wave + 1
            signals[:, SIG_HIST + epoch % HIST_PAGES].fill_(epoch).fill_diagonal_(0)
            outgoing = (edges[:, :ranks] > 0).fill_diagonal_(False)
            signals[:, SIG_X][outgoing.T] = epoch
            signals[:, SIG_Y][outgoing] = epoch
            if wave + 1 < num_waves:
                signals[:, SIG_X_RETIRED].fill_(epoch).fill_diagonal_(0)
            signals[:, SIG_RETIRED].fill_(epoch).fill_diagonal_(0)
            for dst, donor in enumerate(schedule[:, SCHED_DONOR].tolist()):
                if donor != SLOT_EMPTY:
                    signals[dst, SIG_W13, donor] = epoch
                    signals[dst, SIG_W2, donor] = epoch

        signals[:, SIG_CLEAR].fill_(step + 1)
        if cfg.use_persist:
            saved[base : base + ranks, :cfg.slots] = residents + 1
        tensors["residents"][step].copy_(saved)
        if case == "balanced":
            counts = expert_counts.tolist()
            if max(counts) - min(counts) > 1:
                raise ValueError(f"unbalanced live expert counts in step {step}: {counts}")
        if case == "disabled" and step_moves:
            raise ValueError("borrowing must be disabled")
        if not step and case in ("cold", "persistent", "ragged", "relay") and not signals[:, SIG_W13].any():
            raise ValueError("skewed routes must trigger a cold transfer")
        reused = any(m.sender == SLOT_EMPTY for m in step_moves)
        if case in ("cross-layer", "empty-group", "wave-tail"):
            if step < weight_layers:
                if not signals[:, SIG_W13].any() or not signals[:, SIG_W2].any():
                    raise ValueError(f"layer {layer} must start with a cold transfer")
            elif not reused or signals[:, SIG_W13].any() or signals[:, SIG_W2].any():
                raise ValueError(f"layer {layer} must reuse its resident weights without a transfer")
        if step and case in ("persistent", "ragged", "relay") and not reused:
            raise ValueError("the second step must reuse a resident slot")
        if step and case == "relay" and not any(m.src_slot >= 0 for m in step_moves):
            raise ValueError("the second step must relay a resident projection")


def build_moonep_specs(cfg: MoonEPConfig, rounds, layer_id, num_tokens, routing, local_rows, weight_layers=1):
    """Use the shared DSpark fixture with wave-sized slices and controlled hot experts."""
    from math import gcd

    import torch
    from moe_common import (
        HC_MULT,
        N_EXPERTS_GLOBAL,
        N_LOCAL,
        N_RANKS,
        ROUTING_CHOICES,
        TOPK,
        VOCAB,
        T,
        _build_tensor_specs,
    )

    from golden import TensorSpec

    if len(num_tokens) != cfg.ranks or min(num_tokens) < 0 or max(num_tokens) > local_rows:
        raise ValueError("standalone token counts must fit each local input")
    if routing == "real" and max(num_tokens) > T:
        raise ValueError(f"real routing supports at most {T} live tokens per rank")
    if local_rows <= 0 or rounds <= 0:
        raise ValueError("standalone rounds and physical input extents must be positive")
    if cfg.capacity % T:
        raise ValueError(f"MoonEP capacity must be a multiple of the gate capacity {T}")
    if not 1 <= weight_layers <= N_LOCAL:
        raise ValueError("weight_layers must fit the rotating expert bank")
    if cfg.use_persist and not 0 <= layer_id < layer_id + weight_layers <= cfg.num_layers:
        raise ValueError("the standalone layer range must fit the persistent MoonEP cache")
    profile = routing if routing in ROUTING_CHOICES else "uniform"
    specs = _build_tensor_specs(layer_id, max(num_tokens), profile, fixture_rounds=rounds)
    named = {
        spec.name: spec for spec in specs
        if not spec.name.startswith("eplb_") and spec.name not in ("x_next", "num_tokens")
    }
    if weight_layers > 1:
        # Rotate payloads and scales together, reusing the same storage for overlapping banks.
        for name, spec in named.items():
            if name.startswith("routed_w"):
                def rotated_bank(init=spec.init_value):
                    bank = init()
                    return torch.cat((bank, bank[:, :weight_layers - 1]), dim=1)

                spec.init_value = rotated_bank
                spec.shape[1] += weight_layers - 1
    rows = [rounds, cfg.ranks, local_rows]
    named["x_hc"] = TensorSpec("x_hc", [*rows, HC_MULT, D], torch.float32, init_value=torch.randn)
    init_ids = named["input_ids"].init_value

    def input_ids():
        if routing == "balanced":
            counts = torch.tensor(num_tokens, dtype=torch.int64)
            # Prefix sums in dispatch, wave, rank order exclude inactive rows.
            waves = torch.arange(0, local_rows, cfg.capacity)
            live = (counts - waves[:, None]).clamp(0, cfg.capacity)
            starts = live.flatten().cumsum(0).view_as(live) - live
            steps = torch.arange(rounds).view(rounds, 1, 1) * counts.sum()
            positions = torch.arange(local_rows)
            ids = steps + starts.T[:, positions // cfg.capacity] + positions % cfg.capacity
            # Wrap at a complete number of expert cycles.
            period = N_EXPERTS_GLOBAL // gcd(N_EXPERTS_GLOBAL, TOPK)
            return ids % (VOCAB // period * period)
        if routing in ROUTING_CHOICES:
            return init_ids().repeat(1, 1, (local_rows + T - 1) // T)[:, :, :local_rows] % VOCAB
        if layer_id >= FLASH.num_hash_layers:
            # Hashing these IDs would pick a different rank from the score gate.
            return torch.zeros(rows, dtype=torch.int64)
        steps = torch.arange(1, rounds + 1, dtype=torch.int64).view(rounds, 1, 1)
        children = torch.arange(local_rows, dtype=torch.int64) % cfg.capacity // T
        return (steps + rounds * children).expand(*rows).contiguous()

    if routing in ("skewed", "relay", "hot"):

        def route_table():
            table = torch.arange(TOPK, dtype=torch.int32).expand(N_RANKS, VOCAB, -1).contiguous()
            # ID zero selects a different group from the live hash tokens.
            table[:, 0] += N_LOCAL
            if cfg.capacity > T and routing != "hot":
                # The second gate slice also routes to a home expert on the idle rank.
                table[:, rounds + 1 : 2 * rounds + 1, -1] = N_LOCAL
            if routing == "relay":
                table[:, 2, -2:] = torch.tensor([N_LOCAL, N_LOCAL + 1])
            return table

        named["tid2eid"].init_value = route_table
        if layer_id >= FLASH.num_hash_layers:
            def hot_bias():
                bias = torch.zeros(N_RANKS, N_EXPERTS_GLOBAL)
                bias[:, :TOPK] = 8.0
                return bias

            named["gate_bias"].init_value = hot_bias

    named["input_ids"] = TensorSpec("input_ids", rows, torch.int64, init_value=input_ids)
    layer = named.pop("layer_id")
    counts = torch.tensor(num_tokens, dtype=torch.int32).view(cfg.ranks, 1)
    return [
        *named.values(),
        TensorSpec("num_tokens", [cfg.ranks, 1], torch.int32, init_value=counts),
        TensorSpec("x_next", [*rows, HC_MULT, D], torch.float32),
        TensorSpec("ffn_out", [*rows, D], torch.bfloat16),
        TensorSpec("signals", [rounds, cfg.ranks, MOONEP_SIGNAL_CHANNELS, cfg.ranks], torch.int32),
        TensorSpec("residents", [rounds, cfg.ranks, cfg.cache_layers * cfg.ranks, cfg.slot_width], torch.int32),
        layer,
    ]


def _compare_moonep_rows(counts, diff_thd):
    """Validate each dispatch and rank separately, including exact zero padding."""
    from prefill_moe import PREFILL_D_OUT_TILE

    from golden import ratio_reldiff

    # Check concentrated errors as well as the 5% aggregate tolerance.
    row_check = ratio_reldiff(diff_thd=diff_thd, pct_thd=0.25)
    # In a single HC lane, post > 1.0 amplifies BF16 quantization error from ffn_out. The 128-column lane
    # check uses max(diff_thd, 0.01) to match ffn_out and prefill_layer's x_next threshold.
    # Aggregate and full-row x_next checks stay at 3e-3.
    block_check = ratio_reldiff(diff_thd=max(diff_thd, 0.01), pct_thd=0.25)
    # W2 halves the output tile width for M160 through M256.
    block_cols = PREFILL_D_OUT_TILE // 2

    def compare(actual, expected, **kwargs):
        for rank, count in enumerate(counts):
            check = ratio_reldiff(diff_thd=diff_thd, pct_thd=0.05, valid_rows=count, zero_tail=True)
            for step in range(actual.shape[0]):
                passed, detail = check(actual[step, rank], expected[step, rank], **kwargs)
                if not passed:
                    return False, f"step {step}, rank {rank}: {detail}"
                for row in range(count):
                    got, want = actual[step, rank, row], expected[step, rank, row]
                    if not got.count_nonzero() and want.count_nonzero():
                        return False, f"step {step}, rank {rank}, row {row}: missing nonzero output"
                    passed, detail = row_check(got, want, **kwargs)
                    if not passed:
                        return False, f"step {step}, rank {rank}, row {row}: {detail}"
                    # Keep each HC lane separate from its neighbours.
                    blocks = got.flatten().split(block_cols)
                    references = want.flatten().split(block_cols)
                    for index, (block, reference) in enumerate(zip(blocks, references, strict=True)):
                        if block.equal(reference):
                            continue
                        passed, detail = block_check(block, reference, **kwargs)
                        if not block.count_nonzero() and reference.count_nonzero():
                            passed, detail = False, "missing nonzero block"
                        if not passed:
                            lane, start = divmod(index * block_cols, got.shape[-1])
                            where = f"step {step}, rank {rank}, row {row}, lane {lane}"
                            return False, f"{where}, columns {start}:{start + block.numel()}: {detail}"
        return True, ""

    return compare


def main():
    import argparse
    from dataclasses import replace
    from functools import partial

    import torch
    from moe_common import MOE_RING_HEAP, N_LOCAL, N_RANKS, ROUTING_CHOICES, TOPK, T
    from prefill_cp_token_allgather import PREFILL_GROUP_CAP
    from pypto.ir import DistributedConfig

    from golden import run

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("-p", "--platform", choices=("a2a3",), default="a2a3")
    parser.add_argument("--ep", type=int, choices=(2, 4, 8, 16), default=N_RANKS)
    parser.add_argument("--experts-per-rank", type=int, default=N_LOCAL)
    parser.add_argument("-d", "--device", default=",".join(map(str, range(N_RANKS))))
    parser.add_argument("--token-capacity", type=int, default=T)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--sim", action="store_true")
    parser.add_argument("--enable-chip-swimlane", type=int, nargs="?", const=1, default=0, choices=range(5))
    parser.add_argument("--production-cases", action="store_true", help="EP2 default-policy validation")
    scenario = parser.add_argument_group("set any option below to run one case instead of the default suite")
    scenario.add_argument("--routing", choices=(*ROUTING_CHOICES, "skewed", "relay"))
    scenario.add_argument("--layer-id", type=int, choices=range(FLASH.num_hidden_layers))
    scenario.add_argument("--num-tokens", type=int)
    args = parser.parse_args()
    if (args.ep, args.experts_per_rank, args.token_capacity) != (N_RANKS, N_LOCAL, T):
        parser.error("EP, experts per rank and token capacity must match the imported MoE configuration")
    try:
        devices = [int(value) for value in args.device.split(",")]
    except ValueError:
        parser.error("--device requires comma-separated integer device IDs")
    if len(devices) != N_RANKS or len(set(devices)) != N_RANKS or min(devices) < 0:
        parser.error(f"supply {N_RANKS} distinct nonnegative device IDs")

    layer = args.layer_id or 0
    active = args.num_tokens if args.num_tokens is not None else T
    routing = args.routing or "skewed"
    if not 0 <= active <= PREFILL_GROUP_CAP:
        parser.error("--num-tokens exceeds the standalone capacity")
    if routing == "real" and not 0 < active <= T:
        parser.error(f"--routing real requires 1 <= --num-tokens <= {T}")
    if routing in ("skewed", "relay") and N_LOCAL < TOPK:
        parser.error(f"--routing {routing} requires at least {TOPK} experts per rank")
    if layer >= FLASH.num_hash_layers and routing in ("balanced", "real", "relay"):
        parser.error(f"--routing {routing} requires a hash layer")
    if routing == "relay" and (N_RANKS != 4 or not 0 < active <= T):
        parser.error(f"--routing relay requires --ep 4 and 1 <= --num-tokens <= {T}")

    runtime = dict(
        backend_type=args.platform, execution_mode=args.sim, ring_heap=MOE_RING_HEAP,
        enable_chip_swimlane=args.enable_chip_swimlane,
        distributed_config=DistributedConfig(device_ids=devices, num_sub_workers=0),
    )
    torch.manual_seed(42)
    try:
        cfg = MoonEPConfig(T, N_RANKS, N_LOCAL, TOPK, num_layers=layer + 1)
        if not args.production_cases:
            cfg = replace(cfg, min_copy_rows=0)
        check_moonep_config(cfg)
    except ValueError as error:
        parser.error(str(error))
    custom = args.routing is not None or args.layer_id is not None or args.num_tokens is not None
    if args.production_cases:
        if custom or N_RANKS != 2:
            parser.error("--production-cases requires EP2 without overrides for routing, layer or live tokens")
        # Six experts on rank zero get 512 rows each, a 3072-row load gap.
        routing = "hot"
        production = replace(cfg, capacity=align_up(256, T), num_layers=2)
        empty = replace(production, capacity=align_up(512, T))
        full_wave = replace(cfg, capacity=align_up(1024, T))
        cases = [
            ("cross-layer", production, 4, 0, [256, 256]),
            ("empty-group", empty, 2, 0, [512, 0]),
            ("wave-tail", full_wave, 2, 0, [2 * full_wave.capacity + 1, 0]),
        ]
    elif custom:
        case = routing if routing in ("relay", "balanced") else "custom"
        cases = [(case, cfg, 2, layer, [active] * N_RANKS)]
    else:
        cold = replace(cfg, persist_slots=False, enable_relay=False)
        ragged = replace(cfg, capacity=2 * T, num_layers=2)
        cases = [
            ("ragged", ragged, 2, 1, [max(1, 2 * T - 3)] + [0] * (N_RANKS - 1)),
            ("cold", cold, 1, FLASH.num_hash_layers, [2 * T - 1] * N_RANKS),
            ("persistent", replace(cfg, num_layers=2), 2, 1, [max(1, T - 1)] * N_RANKS),
            ("disabled", replace(cfg, enable_borrow=False), 1, 0, [T] * N_RANKS),
        ]
    for case, config, rounds, layer_id, num_tokens in cases:
        local_rows = max(1, max(num_tokens))
        print(
            f"MoonEP {case} EP{N_RANKS} layer={layer_id} active={num_tokens}/{local_rows} rounds={rounds}",
            flush=True,
        )
        weight_layers = 2 if case == "cross-layer" else 1
        try:
            if config is not cfg:
                check_moonep_config(config)
            specs = build_moonep_specs(config, rounds, layer_id, num_tokens, routing, local_rows, weight_layers)
        except ValueError as error:
            parser.error(str(error))
        layer_fn = _make_moonep_layer(config, rounds, local_rows, weight_layers, empty_group=case == "empty-group")
        result = run(
            fn=layer_fn,
            specs=specs,
            golden_fn=partial(golden_moe_rounds, cfg=config, case=case),
            compile_only=args.compile_only,
            atol=0,
            rtol=0,
            compare_fn={
                "x_next": _compare_moonep_rows(num_tokens, 3e-3),
                "ffn_out": _compare_moonep_rows(num_tokens, 0.01),
            },
            config=runtime,
        )
        if not result.passed:
            raise SystemExit(result.error or 1)


if __name__ == "__main__":
    import sys

    # Bound the standalone simulator fixture before moe_common reads its shape options.
    if "--sim" in sys.argv:
        import argparse

        shapes = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        shapes.add_argument("--ep", type=int, choices=(2, 4, 8, 16), default=2)
        shapes.add_argument("--token-capacity", type=int)
        shapes.add_argument("--experts-per-rank", type=int)
        args, _ = shapes.parse_known_args()
        cap = args.token_capacity
        if cap is None:
            cap = 8
            sys.argv.extend(("--token-capacity", str(cap)))
        if args.experts_per_rank is None:
            experts = 8 if cap <= 8 else max(8, 32 // args.ep)
            sys.argv.extend(("--experts-per-rank", str(experts)))
    main()
