# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Rank-local LRU expert slot cache and supplier for DeepSeek-V4 decode and grouped prefill."""

import pypto.language as pl


def expert_cache_shape(capacity: int, layers: int, experts: int) -> tuple[int, int]:
    if capacity < 1 or layers < 1 or experts < 1:
        raise ValueError("Expert cache capacity, layers, and experts must all be positive")
    return capacity + 1 + (layers * experts + 5) // 6, 6


def validate_expert_cache(expert_slots: int, layers: int, experts: int) -> tuple[int, int]:
    """Validate single-wave offload slot capacity and return the LRU state tensor shape."""
    if expert_slots < experts:
        raise ValueError(f"One MoE wave requires at least {experts} expert slots, got {expert_slots}")
    return expert_cache_shape(expert_slots, layers, experts)


def initial_expert_cache(capacity: int, layers: int, experts: int):
    import torch

    state = torch.zeros(validate_expert_cache(capacity, layers, experts), dtype=torch.int32)
    # Sentinel row, slot rows, then the compact layer/expert directory.
    state[0, 0] = capacity
    state[0, 2:4] = torch.tensor([capacity, 1])
    state[0, 4] = layers
    state[1:capacity + 1, :2] = -1
    state[1:capacity + 1, 2] = torch.arange(capacity)
    state[1:capacity + 1, 3] = torch.arange(2, capacity + 2)
    state[capacity, 3] = 0
    state[capacity + 1:] = -1
    return state


def build_expert_cache_specs(
    n_ranks: int,
    expert_slots: int,
    layers: int,
    experts: int,
    hidden: int,
    intermediate: int,
):
    """Build resident per-rank slot banks and LRU cache state specs for standalone tests."""
    import torch
    from golden import TensorSpec

    state_shape = validate_expert_cache(expert_slots, layers, experts)
    specs = []
    for weight, rows, cols in (("w1", intermediate, hidden), ("w3", intermediate, hidden), ("w2", hidden, intermediate)):
        shape = [n_ranks, expert_slots, rows]
        specs.append(TensorSpec(f"slot_{weight}", [*shape, cols], torch.int8, resident="stacked"))
        specs.append(TensorSpec(f"slot_{weight}_scale", shape, torch.float32, resident="stacked"))

    def init_slot_state():
        return torch.stack([initial_expert_cache(expert_slots, layers, experts) for _ in range(n_ranks)])

    specs.append(
        TensorSpec("slot_state", [n_ranks, *state_shape], torch.int32, init_value=init_slot_state, resident="stacked")
    )
    return specs


def build_expert_cache_compare_fns():
    """Build golden compare callbacks for two-step cold-miss/warm-hit slot validation."""

    def _verified_via_outputs(*_args, **_kwargs):
        return True, "verified via x_next/x_next_hit"

    def _check_slot_state(actual, _expected, *, inputs, **_kwargs):
        layer_id = int(inputs["layer_id"])
        num_tokens = int(inputs["num_tokens"])
        total = 0
        for rank, state in enumerate(actual):
            cap = int(state[0, 0].item())
            if int(state[0, 1].item()) != 0:
                return False, f"rank {rank}: generation={int(state[0, 1].item())}, expected 0"
            layers = int(state[0, 4].item())
            if layers <= layer_id:
                return False, f"rank {rank}: layer_id={layer_id} outside cache range [0, {layers})"
            slots = state[1 : cap + 1]
            used = slots[:, 0] >= 0
            if used.any():
                if not ((slots[used, 0] == layer_id) & (slots[used, 4] == 1) & (slots[used, 5] == 1)).all():
                    return False, f"rank {rank}: expected (layer={layer_id}, hits=1, misses=1) on populated slots"
                if len(slots[used, 1].unique()) != int(used.sum().item()):
                    return False, f"rank {rank}: duplicate expert in slot table"
            if (~used).any() and ((slots[~used, 4] != 0) | (slots[~used, 5] != 0)).any():
                return False, f"rank {rank}: non-zero counters on unused slots"
            total += int(used.sum().item())
        if (num_tokens > 0) != (total > 0):
            return False, f"populated slots={total} inconsistent with num_tokens={num_tokens}"
        return True, f"2-step cold-miss/warm-hit verified ({total} populated slots)"

    compare_fns = {"slot_state": _check_slot_state}
    for field in ("w1", "w1_scale", "w3", "w3_scale", "w2", "w2_scale"):
        compare_fns[f"slot_{field}"] = _verified_via_outputs
    return compare_fns


def _copy_tiling(expert_elements: int, element_bytes: int) -> tuple[int, int, int, int]:
    tile_elements = min(expert_elements, 65536 // element_bytes)
    tiles = expert_elements // tile_elements
    blocks = min(16, tiles)
    if expert_elements % tile_elements or tiles % blocks:
        raise ValueError("Expert field must divide evenly into the copy tiles")
    return expert_elements, tile_elements, blocks, tiles // blocks


def _weight_chunk_slots(experts: int, expert_elements: int) -> int:
    return min(experts, max(1, (1 << 30) // expert_elements))


@pl.jit.inline
def _touch(state: pl.Tensor, row: pl.Scalar[pl.INDEX]):
    prev = pl.cast(pl.read(state, [row, 2]), pl.INDEX)
    next_row = pl.cast(pl.read(state, [row, 3]), pl.INDEX)
    pl.write(state, [prev, 3], pl.cast(next_row, pl.INT32))
    pl.write(state, [next_row, 2], pl.cast(prev, pl.INT32))
    tail = pl.cast(pl.read(state, [0, 2]), pl.INDEX)
    pl.write(state, [row, 2], pl.cast(tail, pl.INT32))
    pl.write(state, [row, 3], pl.const(0, pl.INT32))
    pl.write(state, [tail, 3], pl.cast(row, pl.INT32))
    pl.write(state, [0, 2], pl.cast(row, pl.INT32))


@pl.jit.inline(auto_scope=False)
def plan_experts(
    counts: pl.Tensor,
    layer_id: pl.Scalar[pl.INT32],
    counts_ready: pl.Scalar[pl.TASK_ID],
    state: pl.Tensor,
    expert_map: pl.Tensor,
    slot_map: pl.Tensor,
    plan_counts: pl.Tensor,
    slot_capacity: pl.Scalar[pl.INDEX],
    compact: pl.constexpr,
) -> pl.Scalar[pl.TASK_ID]:
    """Decode emits ordered (expert, slot) pairs. Prefill emits slot and miss maps."""
    experts = counts.shape[0]
    with pl.at(
        level=pl.Level.CORE_GROUP,
        name_hint="plan_expert_slots",
        deps=[counts_ready],
        allow_early_resolve=False,
    ) as planned:
        state_rows = pl.cast(state.shape[0], pl.INDEX)
        state_cols = pl.cast(state.shape[1], pl.INDEX)
        capacity = pl.cast(0, pl.INDEX)
        layers = pl.cast(0, pl.INDEX)
        if state_rows >= 1 and state_cols >= 6:
            capacity = pl.cast(pl.read(state, [0, 0]), pl.INDEX)
            layers = pl.cast(pl.read(state, [0, 4]), pl.INDEX)
        dir_rows = (layers * experts + 5) // 6
        directory = capacity + 1
        required_rows = directory + dir_rows
        absent = pl.const(-1, pl.INT32)
        one = pl.const(1, pl.INT32)
        layer = pl.cast(layer_id, pl.INDEX)
        active = pl.cast(0, pl.INDEX)
        route = pl.cast(0, pl.INDEX)
        for expert in pl.range(experts):
            if pl.read(counts, [expert, 0]) > 0:
                active = active + 1
            if not compact:
                pl.write(expert_map, [expert, 0], absent)
                pl.write(slot_map, [expert, 0], absent)

        pl.write(plan_counts, [0], pl.const(0, pl.INT32))
        pl.write(plan_counts, [1], pl.const(0, pl.INT32))
        if (
            capacity >= 1
            and capacity <= slot_capacity
            and active <= capacity
            and layers >= 1
            and state_cols >= 6
            and required_rows <= state_rows
            and layer >= 0
            and layer < layers
        ):
            # Move every hit to the tail before selecting LRU victims.
            for expert in pl.range(experts):
                if pl.read(counts, [expert, 0]) > 0:
                    key = layer * experts + expert
                    hit = pl.read(state, [directory + key // 6, key % 6])
                    if hit >= 0:
                        if compact:
                            pl.write(expert_map, [route, 0], pl.cast(expert, pl.INT32))
                            pl.write(slot_map, [route, 0], hit)
                        else:
                            pl.write(expert_map, [expert, 0], hit)
                        route = route + 1
                        row = pl.cast(hit, pl.INDEX) + 1
                        _touch(state, row)
                        pl.write(state, [row, 4], pl.read(state, [row, 4]) + one)

            pl.write(plan_counts, [0], pl.cast(route, pl.INT32))
            pl.write(plan_counts, [1], pl.cast(active, pl.INT32))
            for expert in pl.range(experts):
                key = layer * experts + expert
                if pl.read(counts, [expert, 0]) > 0 and pl.read(state, [directory + key // 6, key % 6]) < 0:
                    row = pl.cast(pl.read(state, [0, 3]), pl.INDEX)
                    old_layer = pl.cast(pl.read(state, [row, 0]), pl.INDEX)
                    if old_layer >= 0 and old_layer < layers:
                        old_expert = pl.cast(pl.read(state, [row, 1]), pl.INDEX)
                        if old_expert >= 0 and old_expert < experts:
                            old_key = old_layer * experts + old_expert
                            pl.write(state, [directory + old_key // 6, old_key % 6], absent)
                    slot = pl.cast(row - 1, pl.INT32)
                    pl.write(state, [directory + key // 6, key % 6], slot)
                    pl.write(state, [row, 0], pl.cast(layer, pl.INT32))
                    pl.write(state, [row, 1], pl.cast(expert, pl.INT32))
                    pl.write(state, [row, 5], pl.read(state, [row, 5]) + one)
                    if compact:
                        pl.write(expert_map, [route, 0], pl.cast(expert, pl.INT32))
                        pl.write(slot_map, [route, 0], slot)
                        route = route + 1
                    else:
                        pl.write(expert_map, [expert, 0], slot)
                        pl.write(slot_map, [expert, 0], slot)
                    _touch(state, row)
    return planned


@pl.jit.inline(auto_scope=False)
def _copy_field(
    source: pl.Tensor,
    destination: pl.Tensor,
    misses: pl.Tensor,
    planned: pl.Scalar[pl.TASK_ID],
    win_start: pl.Scalar[pl.INDEX],
    valid_begin: pl.Scalar[pl.INDEX],
    valid_end: pl.Scalar[pl.INDEX],
    expert_elements: pl.constexpr,
    tile_elements: pl.constexpr,
    blocks: pl.constexpr,
    tiles_per_block: pl.constexpr,
    batch: pl.constexpr,
) -> pl.Scalar[pl.TASK_ID]:
    experts = source.shape[0]
    slots = destination.shape[0]
    src_flat = pl.reshape(source, [experts * expert_elements])
    src_rows = pl.reshape(src_flat, [experts, expert_elements])
    dst_flat = pl.reshape(destination, [slots * expert_elements])
    dst_rows = pl.reshape(dst_flat, [slots, expert_elements])
    workers = pl.min(pl.cast(blocks, pl.INT32), pl.system.available_aiv_count())
    with pl.spmd(workers, deps=[planned], allow_early_resolve=False, name_hint="expert_field_copy") as ready:
        worker = pl.tile.get_block_idx()
        stride = pl.tile.get_block_num()
        count = pl.cast(1, pl.INDEX)
        if batch:
            count = pl.cast(experts, pl.INDEX)
        for idx in pl.range(count):
            src_row = pl.cast(0, pl.INDEX)
            dst_row = pl.cast(0, pl.INDEX)
            if batch:
                src_row = idx
                slot = pl.cast(pl.read(misses, [idx, 0]), pl.INDEX)
                dst_row = pl.cast(-1, pl.INDEX)
                if slot >= valid_begin and slot < valid_end:
                    dst_row = slot - win_start
            if dst_row >= 0:
                for block in pl.range(worker, blocks, stride):
                    if tiles_per_block > 1:
                        for tile in pl.pipeline(tiles_per_block, stage=2):
                            offset = (block * tiles_per_block + tile) * tile_elements
                            data = pl.load(src_rows, [src_row, offset], [1, tile_elements])
                            pl.store(data, [dst_row, offset], dst_rows)
                    else:
                        offset = block * tile_elements
                        data = pl.load(src_rows, [src_row, offset], [1, tile_elements])
                        pl.store(data, [dst_row, offset], dst_rows)
    return ready


@pl.jit.inline(auto_scope=False)
def _copy_field_tiling(
    source: pl.Tensor,
    destination: pl.Tensor,
    misses: pl.Tensor,
    planned: pl.Scalar[pl.TASK_ID],
    win_start: pl.Scalar[pl.INDEX],
    valid_begin: pl.Scalar[pl.INDEX],
    valid_end: pl.Scalar[pl.INDEX],
    tiling: pl.constexpr,
    batch: pl.constexpr,
) -> pl.Scalar[pl.TASK_ID]:
    return _copy_field(
        source, destination, misses, planned, win_start, valid_begin, valid_end,
        tiling[0], tiling[1], tiling[2], tiling[3], batch,
    )


@pl.jit.inline(auto_scope=False)
def _copy_weight_chunks(
    source: pl.Tensor,
    destination: pl.Tensor,
    misses: pl.Tensor,
    planned: pl.Scalar[pl.TASK_ID],
    rows: pl.constexpr,
    cols: pl.constexpr,
    chunk_slots: pl.constexpr,
) -> pl.Scalar[pl.TASK_ID]:
    slots = pl.cast(destination.shape[0], pl.INDEX)
    last_ready = pl.array.create(1, pl.TASK_ID)
    last_ready[0] = planned
    if slots >= chunk_slots:
        for base in pl.range(0, slots, chunk_slots):
            prev_ready = last_ready[0]
            # A partial tail uses the last full window and copies only slots from base onward.
            win_start = pl.min(base, slots - chunk_slots)
            valid_end = pl.min(base + chunk_slots, slots)
            dst_chunk = pl.slice(destination, [chunk_slots, rows, cols], [win_start, 0, 0])
            chunk_ready = _copy_field_tiling(
                source, dst_chunk, misses, prev_ready, win_start, base, valid_end,
                _copy_tiling(rows * cols, 1), True,
            )
            last_ready[0] = chunk_ready
    return last_ready[0]


@pl.jit.inline(auto_scope=False)
def copy_expert_slot(
    local_e: pl.Scalar[pl.INDEX],
    planned: pl.Scalar[pl.TASK_ID],
    source_w1: pl.Tensor,
    source_s1: pl.Tensor,
    source_w3: pl.Tensor,
    source_s3: pl.Tensor,
    source_w2: pl.Tensor,
    source_s2: pl.Tensor,
    dst_w1: pl.Tensor,
    dst_s1: pl.Tensor,
    dst_w3: pl.Tensor,
    dst_s3: pl.Tensor,
    dst_w2: pl.Tensor,
    dst_s2: pl.Tensor,
    hidden: pl.constexpr,
    intermediate: pl.constexpr,
):
    """Copy one expert's weights and scales into a cache slot."""
    src_w1 = pl.slice(source_w1, [1, intermediate, hidden], [local_e, 0, 0])
    src_s1 = pl.slice(source_s1, [1, intermediate], [local_e, 0])
    src_w3 = pl.slice(source_w3, [1, intermediate, hidden], [local_e, 0, 0])
    src_s3 = pl.slice(source_s3, [1, intermediate], [local_e, 0])
    src_w2 = pl.slice(source_w2, [1, hidden, intermediate], [local_e, 0, 0])
    src_s2 = pl.slice(source_s2, [1, hidden], [local_e, 0])
    no_misses = pl.create_tensor([1, 1], dtype=pl.INT32, manual_dep=True)
    zero = pl.cast(0, pl.INDEX)
    _copy_field_tiling(
        src_w1, dst_w1, no_misses, planned, zero, zero, zero,
        _copy_tiling(hidden * intermediate, 1), False,
    )
    _copy_field_tiling(src_s1, dst_s1, no_misses, planned, zero, zero, zero, _copy_tiling(intermediate, 4), False)
    _copy_field_tiling(
        src_w3, dst_w3, no_misses, planned, zero, zero, zero,
        _copy_tiling(hidden * intermediate, 1), False,
    )
    _copy_field_tiling(src_s3, dst_s3, no_misses, planned, zero, zero, zero, _copy_tiling(intermediate, 4), False)
    _copy_field_tiling(
        src_w2, dst_w2, no_misses, planned, zero, zero, zero,
        _copy_tiling(hidden * intermediate, 1), False,
    )
    _copy_field_tiling(src_s2, dst_s2, no_misses, planned, zero, zero, zero, _copy_tiling(hidden, 4), False)


@pl.jit.inline(auto_scope=False)
def supply_experts(
    counts: pl.Tensor,
    layer_id: pl.Scalar[pl.INT32],
    counts_ready: pl.Scalar[pl.TASK_ID],
    source_w1: pl.Tensor,
    source_s1: pl.Tensor,
    source_w3: pl.Tensor,
    source_s3: pl.Tensor,
    source_w2: pl.Tensor,
    source_s2: pl.Tensor,
    slot_w1: pl.Tensor,
    slot_s1: pl.Tensor,
    slot_w3: pl.Tensor,
    slot_s3: pl.Tensor,
    slot_w2: pl.Tensor,
    slot_s2: pl.Tensor,
    state: pl.Tensor,
    published_slots: pl.Tensor,
    experts: pl.constexpr,
    hidden: pl.constexpr,
    intermediate: pl.constexpr,
):
    """Plan and copy one prefill wave of missing experts into the slot pool."""
    slot_map = pl.create_tensor([experts, 1], dtype=pl.INT32)
    miss_slots = pl.create_tensor([experts, 1], dtype=pl.INT32)
    plan_counts = pl.create_tensor([2], dtype=pl.INT32)
    slot_capacity = pl.min(pl.cast(slot_w1.shape[0], pl.INDEX), pl.cast(slot_s1.shape[0], pl.INDEX))
    slot_capacity = pl.min(slot_capacity, pl.cast(slot_w3.shape[0], pl.INDEX))
    slot_capacity = pl.min(slot_capacity, pl.cast(slot_s3.shape[0], pl.INDEX))
    slot_capacity = pl.min(slot_capacity, pl.cast(slot_w2.shape[0], pl.INDEX))
    slot_capacity = pl.min(slot_capacity, pl.cast(slot_s2.shape[0], pl.INDEX))
    planned = plan_experts(
        counts, layer_id, counts_ready, state, slot_map, miss_slots, plan_counts,
        slot_capacity, False,
    )
    zero = pl.cast(0, pl.INDEX)
    w1_ready = _copy_weight_chunks(
        source_w1, slot_w1, miss_slots, planned, intermediate, hidden,
        _weight_chunk_slots(experts, hidden * intermediate),
    )
    s1_ready = _copy_field_tiling(
        source_s1, slot_s1, miss_slots, planned, zero, zero, pl.cast(slot_s1.shape[0], pl.INDEX),
        _copy_tiling(intermediate, 4), True,
    )
    w3_ready = _copy_weight_chunks(
        source_w3, slot_w3, miss_slots, planned, intermediate, hidden,
        _weight_chunk_slots(experts, hidden * intermediate),
    )
    s3_ready = _copy_field_tiling(
        source_s3, slot_s3, miss_slots, planned, zero, zero, pl.cast(slot_s3.shape[0], pl.INDEX),
        _copy_tiling(intermediate, 4), True,
    )
    w2_ready = _copy_weight_chunks(
        source_w2, slot_w2, miss_slots, planned, hidden, intermediate,
        _weight_chunk_slots(experts, hidden * intermediate),
    )
    s2_ready = _copy_field_tiling(
        source_s2, slot_s2, miss_slots, planned, zero, zero, pl.cast(slot_s2.shape[0], pl.INDEX),
        _copy_tiling(hidden, 4), True,
    )
    ready_map = pl.reshape(published_slots, [1, experts])
    planned_map = pl.reshape(slot_map, [1, experts])
    with pl.at(
        level=pl.Level.CORE_GROUP,
        deps=[w1_ready, s1_ready, w3_ready, s3_ready, w2_ready, s2_ready],
        allow_early_resolve=False,
        name_hint="publish_slots",
    ):
        planned_slots = pl.load(planned_map, [0, 0], [1, experts])
        pl.store(planned_slots, [0, 0], ready_map)


@pl.jit.inline(auto_scope=False)
def finish_slots(
    state: pl.Tensor,
    readers_done: pl.Scalar[pl.TASK_ID],
) -> pl.Scalar[pl.TASK_ID]:
    with pl.at(
        level=pl.Level.CORE_GROUP,
        deps=[readers_done],
        allow_early_resolve=False,
        name_hint="release_expert_slots",
    ) as complete:
        # The next planner reads this state only after the last reader finishes.
        if state.shape[0] >= 1 and state.shape[1] >= 6:
            generation = pl.read(state, [0, 1])
            pl.write(state, [0, 1], pl.const(1, pl.INT32) - generation)
    return complete
