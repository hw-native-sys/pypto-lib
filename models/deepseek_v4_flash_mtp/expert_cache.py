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


def initial_expert_cache(capacity: int, layers: int, experts: int):
    import torch

    state = torch.zeros(expert_cache_shape(capacity, layers, experts), dtype=torch.int32)
    # Sentinel row, slot rows, then the compact layer/expert directory.
    state[0, 0] = capacity
    state[0, 2:4] = torch.tensor([capacity, 1])
    state[1:capacity + 1, :2] = -1
    state[1:capacity + 1, 2] = torch.arange(capacity)
    state[1:capacity + 1, 3] = torch.arange(2, capacity + 2)
    state[capacity, 3] = 0
    state[capacity + 1:] = -1
    return state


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


def _make_plan_experts(experts, layers, compact):
    @pl.jit.inline(auto_scope=False)
    def plan_experts(
        counts: pl.Tensor,
        layer_id: pl.Scalar[pl.INT32],
        counts_ready: pl.Scalar[pl.TASK_ID],
        state: pl.Tensor,
        expert_map: pl.Tensor,
        slot_map: pl.Tensor,
        plan_counts: pl.Tensor,
    ) -> pl.Scalar[pl.TASK_ID]:
        """Decode emits ordered (expert, slot) pairs. Prefill emits slot and miss maps."""
        with pl.at(
            level=pl.Level.CORE_GROUP,
            name_hint="plan_expert_slots",
            deps=[counts_ready],
            allow_early_resolve=False,
        ) as planned:
            capacity = pl.cast(pl.read(state, [0, 0]), pl.INDEX)
            directory = capacity + 1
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
            if active <= capacity and layer >= 0 and layer < layers:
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
                        if old_layer >= 0:
                            old_expert = pl.cast(pl.read(state, [row, 1]), pl.INDEX)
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

    return plan_experts


def _make_copy_field(experts, slots, expert_elements, element_bytes):
    tile_elements = min(expert_elements, 65536 // element_bytes)
    tiles = expert_elements // tile_elements
    blocks = min(16, tiles)
    if expert_elements % tile_elements or tiles % blocks:
        raise ValueError("Expert field must divide evenly into the copy tiles")
    tiles_per_block = tiles // blocks

    @pl.jit.inline(auto_scope=False)
    def copy_field(
        source: pl.Tensor,
        bank: pl.Tensor,
        misses: pl.Tensor[[1, experts], pl.INT32],
        planned: pl.Scalar[pl.TASK_ID],
    ) -> pl.Scalar[pl.TASK_ID]:
        src_flat = pl.reshape(source, [experts * expert_elements])
        src_rows = pl.reshape(src_flat, [experts, expert_elements])
        bank_flat = pl.reshape(bank, [slots * expert_elements])
        bank_rows = pl.reshape(bank_flat, [slots, expert_elements])
        workers = pl.min(pl.cast(blocks, pl.INT32), pl.system.available_aiv_count())
        with pl.spmd(workers, deps=[planned], allow_early_resolve=False, name_hint="expert_field_copy") as ready:
            worker = pl.tile.get_block_idx()
            stride = pl.tile.get_block_num()
            miss_tile = pl.load(misses, [0, 0], [1, experts])
            for expert in pl.range(experts):
                slot = pl.cast(pl.tile.read(miss_tile, [0, expert]), pl.INDEX)
                if slot >= 0:
                    for block in pl.range(worker, blocks, stride):
                        if tiles_per_block > 1:
                            for tile in pl.pipeline(tiles_per_block, stage=2):
                                offset = (block * tiles_per_block + tile) * tile_elements
                                data = pl.load(src_rows, [expert, offset], [1, tile_elements])
                                pl.store(data, [slot, offset], bank_rows)
                        else:
                            offset = block * tile_elements
                            data = pl.load(src_rows, [expert, offset], [1, tile_elements])
                            pl.store(data, [slot, offset], bank_rows)
        return ready

    @pl.jit.inline(auto_scope=False)
    def copy_one_field(
        source: pl.Tensor,
        destination: pl.Tensor,
        local_e: pl.Scalar[pl.INDEX],
        planned: pl.Scalar[pl.TASK_ID],
    ):
        src_flat = pl.reshape(source, [experts * expert_elements])
        src_rows = pl.reshape(src_flat, [experts, expert_elements])
        dst_flat = pl.reshape(destination, [expert_elements])
        dst_row = pl.reshape(dst_flat, [1, expert_elements])
        workers = pl.min(pl.cast(blocks, pl.INT32), pl.system.available_aiv_count())
        with pl.spmd(workers, deps=[planned], allow_early_resolve=False, name_hint="expert_field_copy") as _ready:
            worker = pl.tile.get_block_idx()
            stride = pl.tile.get_block_num()
            for block in pl.range(worker, blocks, stride):
                if tiles_per_block > 1:
                    for tile in pl.pipeline(tiles_per_block, stage=2):
                        offset = (block * tiles_per_block + tile) * tile_elements
                        data = pl.load(src_rows, [local_e, offset], [1, tile_elements])
                        pl.store(data, [0, offset], dst_row)
                else:
                    offset = block * tile_elements
                    data = pl.load(src_rows, [local_e, offset], [1, tile_elements])
                    pl.store(data, [0, offset], dst_row)

    return copy_field, copy_one_field


def _expert_supply_shape(experts: int, slots: int, layers: int) -> tuple[int, int]:
    if slots < experts:
        raise ValueError(f"One MoE wave requires at least {experts} slots, got {slots}")
    return expert_cache_shape(slots, layers, experts)


def make_expert_supply(experts: int, slots: int, layers: int, hidden: int, intermediate: int):
    """Specialize a single-wave supplier for the packed routed fields."""
    state_rows, state_columns = _expert_supply_shape(experts, slots, layers)
    plan_experts = _make_plan_experts(experts, layers, compact=False)
    copy_gate_up_weight, _ = _make_copy_field(experts, slots, hidden * intermediate, 1)
    copy_down_weight, _ = _make_copy_field(experts, slots, hidden * intermediate, 1)
    copy_hidden_scale, _ = _make_copy_field(experts, slots, hidden, 4)
    copy_intermediate_scale, _ = _make_copy_field(experts, slots, intermediate, 4)

    @pl.jit.inline(auto_scope=False)
    def supply(
        counts: pl.Tensor[[experts, 1], pl.INT32],
        layer_id: pl.Scalar[pl.INT32],
        counts_ready: pl.Scalar[pl.TASK_ID],
        source_w1: pl.Tensor[[experts, intermediate, hidden], pl.INT8, pl.NZ],
        source_s1: pl.Tensor[[experts, intermediate], pl.FP32],
        source_w3: pl.Tensor[[experts, intermediate, hidden], pl.INT8, pl.NZ],
        source_s3: pl.Tensor[[experts, intermediate], pl.FP32],
        source_w2: pl.Tensor[[experts, hidden, intermediate], pl.INT8, pl.NZ],
        source_s2: pl.Tensor[[experts, hidden], pl.FP32],
        slot_w1: pl.Tensor[[slots, intermediate, hidden], pl.INT8, pl.NZ],
        slot_s1: pl.Tensor[[slots, intermediate], pl.FP32],
        slot_w3: pl.Tensor[[slots, intermediate, hidden], pl.INT8, pl.NZ],
        slot_s3: pl.Tensor[[slots, intermediate], pl.FP32],
        slot_w2: pl.Tensor[[slots, hidden, intermediate], pl.INT8, pl.NZ],
        slot_s2: pl.Tensor[[slots, hidden], pl.FP32],
        state: pl.Tensor[[state_rows, state_columns], pl.INT32],
        published_slots: pl.Tensor[[experts, 1], pl.INT32],
    ):
        slot_map = pl.create_tensor([experts, 1], dtype=pl.INT32)
        miss_slots = pl.create_tensor([experts, 1], dtype=pl.INT32)
        plan_counts = pl.create_tensor([2], dtype=pl.INT32)
        planned = plan_experts(counts, layer_id, counts_ready, state, slot_map, miss_slots, plan_counts)
        misses = pl.reshape(miss_slots, [1, experts])
        w1_ready = copy_gate_up_weight(source_w1, slot_w1, misses, planned)
        s1_ready = copy_intermediate_scale(source_s1, slot_s1, misses, planned)
        w3_ready = copy_gate_up_weight(source_w3, slot_w3, misses, planned)
        s3_ready = copy_intermediate_scale(source_s3, slot_s3, misses, planned)
        w2_ready = copy_down_weight(source_w2, slot_w2, misses, planned)
        s2_ready = copy_hidden_scale(source_s2, slot_s2, misses, planned)
        ready_map = pl.reshape(published_slots, [1, experts])
        planned_map = pl.reshape(slot_map, [1, experts])
        with pl.at(level=pl.Level.CORE_GROUP, deps=[w1_ready, s1_ready, w3_ready, s3_ready, w2_ready, s2_ready],
                   allow_early_resolve=False, name_hint="publish_slots"):
            planned_slots = pl.load(planned_map, [0, 0], [1, experts])
            pl.store(planned_slots, [0, 0], ready_map)

    return supply, _finish_slots


def make_decode_expert_supply(experts: int, slots: int, layers: int, hidden: int, intermediate: int):
    """Plan hits first and copy one missing expert into its destination slot."""
    _expert_supply_shape(experts, slots, layers)
    plan_decode = _make_plan_experts(experts, layers, compact=True)
    _, copy_gate_up_weight = _make_copy_field(experts, slots, hidden * intermediate, 1)
    _, copy_down_weight = _make_copy_field(experts, slots, hidden * intermediate, 1)
    _, copy_hidden_scale = _make_copy_field(experts, slots, hidden, 4)
    _, copy_intermediate_scale = _make_copy_field(experts, slots, intermediate, 4)

    @pl.jit.inline(auto_scope=False)
    def copy_expert_slot(
        local_e: pl.Scalar[pl.INDEX],
        planned: pl.Scalar[pl.TASK_ID],
        source_w1: pl.Tensor[[experts, intermediate, hidden], pl.INT8, pl.NZ],
        source_s1: pl.Tensor[[experts, intermediate], pl.FP32],
        source_w3: pl.Tensor[[experts, intermediate, hidden], pl.INT8, pl.NZ],
        source_s3: pl.Tensor[[experts, intermediate], pl.FP32],
        source_w2: pl.Tensor[[experts, hidden, intermediate], pl.INT8, pl.NZ],
        source_s2: pl.Tensor[[experts, hidden], pl.FP32],
        dst_w1: pl.Tensor[[1, intermediate, hidden], pl.INT8, pl.NZ],
        dst_s1: pl.Tensor[[1, intermediate], pl.FP32],
        dst_w3: pl.Tensor[[1, intermediate, hidden], pl.INT8, pl.NZ],
        dst_s3: pl.Tensor[[1, intermediate], pl.FP32],
        dst_w2: pl.Tensor[[1, hidden, intermediate], pl.INT8, pl.NZ],
        dst_s2: pl.Tensor[[1, hidden], pl.FP32],
    ):
        copy_gate_up_weight(source_w1, dst_w1, local_e, planned)
        copy_intermediate_scale(source_s1, dst_s1, local_e, planned)
        copy_gate_up_weight(source_w3, dst_w3, local_e, planned)
        copy_intermediate_scale(source_s3, dst_s3, local_e, planned)
        copy_down_weight(source_w2, dst_w2, local_e, planned)
        copy_hidden_scale(source_s2, dst_s2, local_e, planned)

    return plan_decode, copy_expert_slot, _finish_slots


@pl.jit.inline(auto_scope=False)
def _finish_slots(
    state: pl.Tensor,
    readers_done: pl.Scalar[pl.TASK_ID],
) -> pl.Scalar[pl.TASK_ID]:
    with pl.at(level=pl.Level.CORE_GROUP, deps=[readers_done], allow_early_resolve=False,
               name_hint="release_expert_slots") as complete:
        # The next planner reads this state only after the last reader finishes.
        generation = pl.read(state, [0, 1])
        pl.write(state, [0, 1], pl.const(1, pl.INT32) - generation)
    return complete
