# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Windowed host-side expert placement and weight migration for V4.1 decode."""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch


def _cpu_ints(tensor, name):
    if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu":
        raise ValueError(f"{name} must be a CPU tensor")
    if tensor.dtype not in (torch.int32, torch.int64) or tensor.layout != torch.strided:
        raise ValueError(f"{name} must contain dense int32 or int64 values")
    return tensor.numpy()


def _gate_tables(packed, experts, width):
    """Build the bank-major inverse in ascending physical slot order."""
    banks, ranks, slots = packed.shape
    ids = packed.reshape(banks, -1)
    rows = np.arange(banks)[:, None]
    counts = np.zeros((banks, experts), dtype=np.int32)
    np.add.at(counts, (rows, ids), 1)
    if counts.min() < 1 or counts.max() > width:
        raise ValueError("each expert must have between one and max_replicas copies")
    order = np.argsort(ids, axis=1, kind="stable")
    logical = ids[rows, order]
    first = counts.cumsum(axis=1) - counts
    replica = np.arange(ranks * slots) - first[rows, logical]
    table = np.full((banks, experts, width), -1, dtype=np.int32)
    table[rows, logical, replica] = order
    return torch.from_numpy(table.reshape(-1, width)), torch.from_numpy(counts.ravel())


def _copies(history, extra, limit):
    """Allocate each spare slot to minimize the sum of the per-step single-copy peaks."""
    steps, experts = history.shape
    copies = np.ones(experts, dtype=np.int32)
    total = history.sum(axis=0)
    rows = np.arange(steps)
    for _ in range(extra):
        # Only reducing a step's current maximum can reduce that step's peak.
        load = history / copies
        hot = load.argmax(axis=1)
        before = load[rows, hot]
        load[rows, hot] = history[rows, hot] / (copies[hot] + 1)
        gain = np.bincount(hot, weights=before - load.max(axis=1), minlength=experts)
        gain[copies >= limit] = -1
        tied = np.flatnonzero(gain == gain.max())
        chosen = tied[(total[tied] / copies[tied]).argmax()]
        copies[chosen] += 1
    return copies


def _place_bank(history, old, width):
    """Minimize the sum of per-step rank peaks with distinct ranks per replica."""
    ranks, slots = old.shape
    experts = history.shape[1]
    if not history.any():
        return old
    copies = _copies(history, old.size - experts, min(ranks, width))
    per_copy = history.T / copies[:, None]
    loads = np.zeros((ranks, len(history)))
    present = np.zeros((ranks, experts), dtype=bool)
    local = np.zeros_like(present)
    local[np.arange(ranks)[:, None], old] = True
    used = np.zeros(ranks, dtype=np.int32)
    # Spread replicated experts across the least occupied ranks first. This keeps
    # occupancy within one slot until the remaining experts are all singletons.
    order = np.lexsort((-per_copy.sum(axis=1), copies == 1))
    for expert in order:
        for _ in range(copies[expert]):
            eligible = (used < slots) & ~present[:, expert]
            if copies[expert] > 1:
                eligible &= used == used[eligible].min()
            peaks = np.maximum(loads + per_copy[expert], loads.max(axis=0))
            cost = peaks.sum(axis=1)
            best = eligible & (cost == cost[eligible].min())
            keep = best & local[:, expert]
            rank = np.flatnonzero(keep if keep.any() else best)[0]
            present[rank, expert] = True
            loads[rank] += per_copy[expert]
            used[rank] += 1

    old_copies = np.bincount(old.ravel(), minlength=experts)
    old_loads = (history / old_copies)[:, old].sum(axis=2)
    if loads.max(axis=0).sum() >= old_loads.max(axis=1).sum():
        return old
    # Keep every retained expert in its old slot.
    result = old.copy()
    for rank in range(ranks):
        replace = ~present[rank, old[rank]]
        result[rank, replace] = np.flatnonzero(present[rank] & ~local[rank])
    return result


@dataclass(frozen=True)
class EplbUpdate:
    """One generation of gate tables and old (rank, slot) sources for every destination."""

    generation: int
    physical_to_logical: torch.Tensor
    logical_to_physical: torch.Tensor
    replica_count: torch.Tensor
    sources: torch.Tensor
    changed: torch.Tensor

    def repack_bank(self, bank: int, weights: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Stage six CPU panels shaped [ranks, slots, ...] from an unchanged source bank."""
        if not 0 <= bank < len(self.sources):
            raise ValueError("bank index out of range")
        expected = {f"routed_w{i}{suffix}" for i in (1, 2, 3) for suffix in ("", "_scale")}
        if weights.keys() != expected:
            raise ValueError("supply routed W1, W2, W3 and all three scales")
        sources = self.sources[bank]
        src_rank, src_slot = sources.long().unbind(-1)
        result = {}
        for name, tensor in weights.items():
            if tensor.device.type != "cpu" or tensor.shape[:2] != sources.shape[:2] or not tensor.is_contiguous():
                raise ValueError(f"{name} must be contiguous CPU panels with the planned rank and slot axes")
            # Index the packed bytes, including FP8 scale formats without CPU indexing kernels.
            panels = tensor.view(*sources.shape[:2], -1).view(torch.uint8)
            result[name] = panels[src_rank, src_slot].view(tensor.dtype).view_as(tensor)
        return result


class DynamicEPLB:
    """Track one bank family on a host coordinator at drained decode step boundaries."""

    def __init__(
        self, physical_to_logical: torch.Tensor, *, experts: int, max_replicas: int = 8,
        window_size: int = 1000, step_interval: int = 10000,
    ):
        packed = _cpu_ints(physical_to_logical, "physical_to_logical")
        if packed.ndim != 3 or min(packed.shape) <= 0:
            raise ValueError("expected nonempty [banks, ranks, slots] placement")
        if any(type(n) is not int for n in (experts, max_replicas, window_size, step_interval)):
            raise ValueError("expected integer expert counts and step limits")
        if not 1 <= window_size <= step_interval or not 1 <= max_replicas <= 8:
            raise ValueError("invalid window, step interval or replica width")
        if experts < 1 or experts > packed.shape[1] * packed.shape[2] or packed.min() < 0 or packed.max() >= experts:
            raise ValueError("invalid logical expert range or capacity")
        if (np.diff(np.sort(packed, axis=2), axis=2) == 0).any():
            raise ValueError("a rank cannot contain two copies of the same expert")
        self._packed = packed.astype(np.int32, copy=True)
        self._experts = experts
        self._width = max_replicas
        self._l2p, self._rc = _gate_tables(self._packed, experts, max_replicas)
        self._history = deque(maxlen=window_size)
        self._interval = step_interval
        self._remaining = max(window_size, step_interval // 4)
        self._generation = 0
        self._installing = False

    @property
    def generation(self) -> int:
        return self._generation

    def gate_tables(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the active bank-major INT32 logical-to-physical table and replica counts."""
        return self._l2p.clone(), self._rc.clone()

    def step(
        self, received: torch.Tensor, *, generation: int, install: Callable[[EplbUpdate], bool],
    ) -> bool:
        """Record one step of all-rank physical counts and commit only an acknowledged update.

        The caller must serialize steps and return True from install only after all
        ranks have activated matching weights, scales and tables. On rejection or
        exception the caller must keep the previous generation usable.
        """
        if self._installing or generation != self._generation:
            raise ValueError("stale or reentrant EPLB step")
        counts = _cpu_ints(received, "received")
        if counts.shape != self._packed.shape or counts.min() < 0 or counts.max() > np.iinfo(np.int32).max:
            raise ValueError("expected nonnegative per-step counts for every bank, rank and slot")
        banks, ranks, slots = counts.shape
        logical = np.zeros((banks, self._experts), dtype=np.int64)
        np.add.at(logical, (np.arange(banks)[:, None, None], self._packed), counts)
        self._history.append(logical)
        self._remaining -= 1
        if self._remaining:
            return False
        self._remaining = self._interval
        target = self._packed.copy()
        for bank in range(banks):
            history = np.stack([step[bank] for step in self._history])
            target[bank] = _place_bank(history, self._packed[bank], self._width)
        changed = target != self._packed
        if not changed.any():
            return False

        # Read from the old generation, even for swaps and newly replicated experts.
        rows = np.arange(banks)[:, None, None] * self._experts + target
        pick = np.arange(ranks)[None, :, None] % self._rc.numpy()[rows]
        src = np.where(changed, self._l2p.numpy()[rows, pick], np.arange(ranks * slots).reshape(ranks, slots))
        sources = np.stack(divmod(src, slots), axis=-1).astype(np.int32)
        l2p, rc = _gate_tables(target, self._experts, self._width)
        update = EplbUpdate(self._generation + 1, torch.from_numpy(target.copy()), l2p.clone(), rc.clone(),
                            torch.from_numpy(sources), torch.from_numpy(changed))
        self._installing = True
        try:
            if install(update) is not True:
                return False
        finally:
            self._installing = False
        self._packed, self._l2p, self._rc = target, l2p, rc
        self._generation += 1
        return True
