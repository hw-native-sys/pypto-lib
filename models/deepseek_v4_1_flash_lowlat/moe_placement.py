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
REBALANCE_SWEEPS = 2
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
    """Assign unique experts in router order, with ties going to the lower rank."""
    owners = {}
    loads = [0] * world_size
    alternates = {}
    for expert in active:
        primary = expert % world_size
        if placement == EP_REP2:
            secondary = (primary + _replica_offset(expert // world_size, world_size)) % world_size
            owner, alternate = sorted((primary, secondary), key=lambda rank: (loads[rank], rank))
            alternates[expert] = alternate
        elif placement == FULL:
            owner = min(range(world_size), key=loads.__getitem__)
        else:
            owner = primary
        owners[expert] = owner
        loads[owner] += 1
    if placement == EP_REP2:
        for _ in range(REBALANCE_SWEEPS):
            for expert, owner in owners.items():
                alternate = alternates[expert]
                if loads[owner] > loads[alternate] + 1:
                    owners[expert], alternates[expert] = alternate, owner
                    loads[owner] -= 1
                    loads[alternate] += 1
    return owners


@pl.jit.inline(auto_scope=False)
def assign_replicas(
    active: pl.Tile[[1, EXPERT_SLOTS_DYN], pl.INT32, pl.Mem.Vec],
    used: pl.Scalar[pl.INT32],
    slots: pl.constexpr,
    placement: pl.constexpr,
    world_size: pl.constexpr,
):
    """Choose one destination for each compacted logical expert."""
    owners = pl.create_tile([1, slots], dtype=pl.INT32, target_memory=pl.Mem.Vec)
    loads = pl.tile.full([1, (world_size + 7) // 8 * 8], dtype=pl.INT32, value=0)
    one = pl.cast(1, pl.INT32)
    if placement == EP_REP2:
        alternates = pl.create_tile([1, slots], dtype=pl.INT32, target_memory=pl.Mem.Vec)
    for slot in pl.range(used):
        if placement == EP_REP2:
            expert = pl.read(active, [0, slot])
            primary = pl.cast(expert % world_size, pl.INT32)
            offset = _device_replica_offset(expert // world_size, world_size)
            secondary = pl.cast((primary + offset) % world_size, pl.INT32)
            primary_load = pl.read(loads, [0, primary])
            secondary_load = pl.read(loads, [0, secondary])
            if secondary_load < primary_load or (secondary_load == primary_load and secondary < primary):
                owner = secondary
                alternate = primary
            else:
                owner = primary
                alternate = secondary
            pl.write(alternates, [0, slot], alternate)
        else:
            owner = pl.cast(0, pl.INT32)
            lowest = pl.read(loads, [0, 0])
            for peer in pl.unroll(1, world_size):
                load = pl.read(loads, [0, peer])
                if load < lowest:
                    owner = pl.cast(peer, pl.INT32)
                    lowest = load
        pl.write(owners, [0, slot], owner)
        pl.write(loads, [0, owner], pl.read(loads, [0, owner]) + one)

    if placement == EP_REP2:
        for _ in pl.range(REBALANCE_SWEEPS):
            for slot in pl.range(used):
                owner = pl.read(owners, [0, slot])
                alternate = pl.read(alternates, [0, slot])
                owner_load = pl.read(loads, [0, owner])
                alternate_load = pl.read(loads, [0, alternate])
                if owner_load > alternate_load + 1:
                    pl.write(owners, [0, slot], alternate)
                    pl.write(alternates, [0, slot], owner)
                    pl.write(loads, [0, owner], owner_load - one)
                    pl.write(loads, [0, alternate], alternate_load + one)
    return owners
