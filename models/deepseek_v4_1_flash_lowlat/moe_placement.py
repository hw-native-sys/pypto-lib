# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Rank ownership and local weight order for routed MoE experts."""

import pypto.language as pl

TP, EP, EP_REP2, FULL = range(4)
MOE_PLACEMENTS = {"tp": TP, "ep": EP, "ep_rep2": EP_REP2}
DRAFT_MOE_PLACEMENTS = {"ep": EP, "full": FULL}
LOAD_BITS = 8
LOAD_MASK = (1 << LOAD_BITS) - 1
EXPERT_SLOTS_DYN = pl.dynamic("ACTIVE_EXPERT_SLOTS")


def local_expert_count(placement: int, experts: int, world_size: int) -> int:
    """Return the rectangular weight bank capacity on each rank."""
    if placement in (TP, FULL):
        return experts
    if placement == EP and experts % world_size:
        raise ValueError("EP requires the expert count to be divisible by the rank count")
    per_shard = (experts + world_size - 1) // world_size
    return 2 * per_shard if placement == EP_REP2 else per_shard


def local_expert_ids(placement: int, experts: int, world_size: int, rank: int) -> tuple[int, ...]:
    """Return the global IDs in weight-bank order, with -1 for unused slots."""
    if placement in (TP, FULL):
        return tuple(range(experts))
    per_shard = (experts + world_size - 1) // world_size
    ids = [rank + slot * world_size for slot in range(per_shard)]
    if placement == EP_REP2:
        ids.extend(
            (rank - _replica_offset(slot, world_size)) % world_size + slot * world_size
            for slot in range(per_shard)
        )
    return tuple(expert if expert < experts else -1 for expert in ids)


def _replica_offset(slot: pl.Scalar[pl.INDEX], world_size: pl.constexpr):
    return 1 + slot % (world_size - 1)


_device_replica_offset = pl.jit.inline(auto_scope=False)(_replica_offset)


def local_expert_slot(
    expert: pl.Scalar[pl.INDEX],
    rank: pl.Scalar[pl.INDEX],
    placement: pl.constexpr,
    experts: pl.constexpr,
    world_size: pl.constexpr,
):
    if placement == EP or placement == EP_REP2:
        slot = expert // world_size
        if placement == EP_REP2 and rank != expert % world_size:
            slot = slot + (experts + world_size - 1) // world_size
    else:
        slot = expert
    return slot


device_local_expert_slot = pl.jit.inline(auto_scope=False)(local_expert_slot)


def assign_experts(active: list[int], placement: int, world_size: int) -> dict[int, int]:
    """Assign each active expert to one resident rank in router order."""
    if placement == FULL:
        if not active:
            return {}
        start = (active[0] + active[0] // world_size) % world_size
        return {expert: (start + slot) % world_size for slot, expert in enumerate(active)}

    owners = {}
    loads = [0] * world_size
    alternates = {}
    for expert in active:
        primary = expert % world_size
        if placement == EP_REP2:
            secondary = (primary + _replica_offset(expert // world_size, world_size)) % world_size
            prefer_secondary = (expert + expert // world_size) % 2 != 0
            lighter = loads[secondary] < loads[primary]
            if lighter or (loads[secondary] == loads[primary] and prefer_secondary):
                owner, alternate = secondary, primary
            else:
                owner, alternate = primary, secondary
            alternates[expert] = alternate
        else:
            owner = primary
        owners[expert] = owner
        loads[owner] += 1
    if placement == EP_REP2:
        for expert, owner in owners.items():
            alternate = alternates[expert]
            if loads[owner] > loads[alternate] + 1:
                owners[expert] = alternate
                loads[owner] -= 1
                loads[alternate] += 1
    return owners


@pl.jit.inline(auto_scope=False)
def assign_replicas(
    active: pl.Tile[[1, EXPERT_SLOTS_DYN], pl.INT32, pl.Mem.Vec],
    used: pl.Scalar[pl.INT32],
    slots: pl.constexpr,
    world_size: pl.constexpr,
):
    """Choose one of two eligible ranks for each compacted expert."""
    owners = pl.create_tile([1, slots], dtype=pl.INT32, target_memory=pl.Mem.Vec)
    # Up to eight ranks and one byte per rank hold all active decode routes.
    loads = pl.cast(0, pl.UINT64)
    unit = pl.cast(1, pl.UINT64)
    mask = pl.cast(LOAD_MASK, pl.UINT64)
    alternates = pl.create_tile([1, slots], dtype=pl.INT32, target_memory=pl.Mem.Vec)
    for slot in pl.range(used):
        expert = pl.read(active, [0, slot])
        primary = pl.cast(expert % world_size, pl.INT32)
        offset = _device_replica_offset(expert // world_size, world_size)
        secondary = pl.cast((primary + offset) % world_size, pl.INT32)
        primary_load = (loads >> (primary * LOAD_BITS)) & mask
        secondary_load = (loads >> (secondary * LOAD_BITS)) & mask
        prefer_secondary = (expert + expert // world_size) % 2 != 0
        if secondary_load < primary_load or (secondary_load == primary_load and prefer_secondary):
            owner = secondary
            alternate = primary
        else:
            owner = primary
            alternate = secondary
        pl.write(alternates, [0, slot], alternate)
        pl.write(owners, [0, slot], owner)
        loads = loads + (unit << (owner * LOAD_BITS))

    for slot in pl.range(used):
        owner = pl.read(owners, [0, slot])
        alternate = pl.read(alternates, [0, slot])
        owner_shift = owner * LOAD_BITS
        alternate_shift = alternate * LOAD_BITS
        owner_load = (loads >> owner_shift) & mask
        alternate_load = (loads >> alternate_shift) & mask
        if owner_load > alternate_load + unit:
            pl.write(owners, [0, slot], alternate)
            loads = loads - (unit << owner_shift) + (unit << alternate_shift)
    return owners
