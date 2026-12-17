# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: devices=2
"""Plan DSpark prefill expert placement, weight transfers, and direct row addresses."""

from dataclasses import dataclass, fields
from typing import NamedTuple

import pypto.language as pl
import pypto.language.distributed as pld

# A proposal compares one receiver with a pair of receivers.
MOVES_PER_ROUND = 2
INT32_MAX = (1 << 31) - 1
SLOT_EMPTY = -1

# tiling
HIST_TILE = 8
INDEX_WIDTH = 16
SIGNAL_WIDTH = 128
TOKEN_TILE = 64
EXPERT_TILE = 16
EXPERT_ROW_TILE = 32
ROW_WORKERS = 48
A3_VECTOR_BYTES = 184 * 1024

# Signal channels each contain one row per source rank. Histograms alternate between two pages.
HIST_PAGES = 2
SIG_HIST = 0
SIG_X = SIG_HIST + HIST_PAGES
SIG_Y = SIG_X + 1
SIG_X_RETIRED = SIG_Y + 1
SIG_RETIRED = SIG_X_RETIRED + 1
SIG_W13 = SIG_RETIRED + 1
SIG_W2 = SIG_W13 + 1
SIG_CLEAR = SIG_W2 + 1
MOONEP_SIGNAL_CHANNELS = SIG_CLEAR + 1

# One cold transfer per destination. A negative source slot selects home weights.
SCHED_DONOR = 0
SCHED_COLD_SLOT = 1
SCHED_HAS_WORK = 2
SCHED_SRC_SLOT = 3

# Tentative moves. Only the first cold move for a group has a sender.
LOG_DST = 0
LOG_EXPERT = 1
LOG_ROWS = 2
LOG_SENDER = 3
LOG_SRC_SLOT = 4

# Per-expert headers and per-segment ranges in the route directory.
DIR_SEG_COUNT = 0
DIR_PRIOR = 1
DIR_KEEP = 2
DIR_FIRST_SEG = 3
DIR_SEG_DST = 4
DIR_SEG_END = 5
DIR_SEG_OFFSET = 6
DIR_ROWS = DIR_SEG_OFFSET + 1

# Per-rank planning state, indexed by [field, rank].
FINISH = 0
LARGEST = 1
PADDED = 2
FANOUT = 3
SENDING = 4
HAS_COLD = 5
GROUP_COUNT = 6
STATE_ROWS = GROUP_COUNT + 1

# Receiver candidates, indexed by [field, leg].
PEER_DST = 0
PEER_START = 1
PEER_HIT = 2
PEER_ROWS = PEER_HIT + 1
CHOICE_FINISH = LOG_SRC_SLOT + 1
CHOICE_ROWS = MOVES_PER_ROUND * MOVES_PER_ROUND
INELIGIBLE = -2


def align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


@dataclass(frozen=True)
class BorrowPolicy:
    """Cost and admission limits in equivalent expert rows."""

    max_hit_rows: int = 128
    min_evict_rows: int = 128
    min_gain_rows: int = 256
    max_arrival_rows: int = 1024
    whole_slack_rows: int = 128

    def __post_init__(self):
        if any(type(rows) is not int or not 0 <= rows <= INT32_MAX for rows in vars(self).values()):
            raise ValueError("borrow policy limits must be nonnegative INT32 row counts")


@dataclass(frozen=True)
class MoonEPConfig:
    """Static dimensions and copy policy for one prefill wave."""

    capacity: int
    ranks: int
    experts_per_rank: int
    topk: int
    slots: int = 1
    workers_per_slot: int = 4
    min_copy_rows: int = 512
    max_donor_fanout: int = 2
    arrival_rows: int = 0
    persist_slots: bool = True
    enable_relay: bool = True
    num_layers: int = 1
    enable_borrow: bool = True
    policy: BorrowPolicy = BorrowPolicy()

    def __post_init__(self):
        for field in fields(self):
            if type(getattr(self, field.name)) is not field.type:
                raise ValueError(f"invalid type for {field.name}")
        if self.capacity <= 0 or self.experts_per_rank <= 0 or not 1 <= self.ranks <= INDEX_WIDTH:
            raise ValueError(f"MoonEP needs positive capacity, experts per rank and 1..{INDEX_WIDTH} ranks")
        if not 1 <= self.topk <= min(INDEX_WIDTH, self.ranks * self.experts_per_rank):
            raise ValueError("topk must fit the expert count and the route index row")
        if min(self.slots, self.max_donor_fanout, self.num_layers) <= 0:
            raise ValueError("slots, donor fanout and layer count must be positive")
        if not 1 <= self.workers_per_slot <= ROW_WORKERS:
            raise ValueError(f"workers_per_slot must be in 1..{ROW_WORKERS}")
        if self.min_copy_rows < 0 or self.arrival_rows < 0:
            raise ValueError("copy and arrival row counts must be nonnegative")
        if self.ranks * self.grouped_cap > INT32_MAX:
            raise ValueError("encoded MoonEP row addresses must fit INT32")

        if max(self.total_slots, self.cache_layers * self.ranks, self.num_layers) > INT32_MAX:
            raise ValueError("layer and physical slot indices must fit INT32")
        latest_arrival = self.effective_arrival_rows * self.max_donor_fanout + self.evict_penalty
        if max(self.max_donor_fanout, latest_arrival) > INT32_MAX:
            raise ValueError("arrival cost including fanout and eviction must fit INT32")
        routes = self.ranks * self.capacity * self.topk
        # Two receivers use a three-way water level and a signed distance to that level.
        if max(3 * routes, routes + self.policy.whole_slack_rows, self.cold_spread) > INT32_MAX:
            raise ValueError("MoonEP row thresholds and split arithmetic must fit INT32")

        for stage, size in self.planner_bytes().items():
            if size > A3_VECTOR_BYTES:
                raise ValueError(f"{stage} needs {size} planner bytes, exceeding A3 vector memory")

    def planner_bytes(self) -> dict[str, int]:
        """Conservative per-stage estimates for the main live INT32 vector tiles."""
        ranks, width = self.ranks, self.expert_width
        allocation = ranks * ranks * self.owner_width
        counts = ranks * width
        directory = DIR_ROWS * self.directory_width
        groups = (self.experts_per_rank + self.slots) * INDEX_WIDTH
        routes = TOKEN_TILE * self.topk
        locations = TOKEN_TILE * INDEX_WIDTH + 2 * routes + counts
        # Balance holds remaining counts, cache, histograms, foreign rows, state and proposal scratch.
        log_flags = MOVES_PER_ROUND * ranks + 1
        state = (STATE_ROWS + PEER_ROWS + CHOICE_ROWS + log_flags) * INDEX_WIDTH
        balance = width + ranks * self.cache_width + 2 * counts + state
        publish = width + state + allocation + ranks * (self.slot_width + INDEX_WIDTH)
        words = {
            "histogram": max(width + 2 * routes, 3 * width),
            "balance": balance,
            "publish": publish,
            "identity": max(3 * self.hist_width, self.hist_width + width + groups, 3 * width),
            "group layout": allocation + self.slot_width + width + groups,
            # Quotas, all source histograms, directory, peer slice, running totals and edge counts.
            "route edges": allocation + counts + directory + 3 * width + INDEX_WIDTH,
            "locations": locations + max(3 * width, width + directory),
        }
        return {stage: 4 * size for stage, size in words.items()}

    @property
    def hist_width(self) -> int:
        if self.experts_per_rank % HIST_TILE == 0:
            return self.experts_per_rank
        return min(self.expert_width, align_up(self.experts_per_rank + HIST_TILE - 1, HIST_TILE))

    @property
    def borrowing_enabled(self) -> bool:
        routes = self.ranks * self.capacity * self.topk
        return self.enable_borrow and self.min_copy_rows <= routes

    @property
    def use_persist(self) -> bool:
        return self.persist_slots and self.borrowing_enabled

    @property
    def use_relay(self) -> bool:
        return self.enable_relay and self.borrowing_enabled

    @property
    def cache_layers(self) -> int:
        return self.num_layers if self.use_persist else 1

    @property
    def total_slots(self) -> int:
        return self.cache_layers * self.slots

    @property
    def grouped_cap(self) -> int:
        routes = self.capacity * self.topk
        padding = self.experts_per_rank * (EXPERT_ROW_TILE - 1)
        # Bound two padded receiver banks and a donor retaining the entire EP workload.
        return align_up(max(routes + 2 * padding, self.ranks * routes + padding), EXPERT_ROW_TILE)

    @property
    def slot_width(self) -> int:
        return align_up(self.slots, INDEX_WIDTH)

    @property
    def expert_width(self) -> int:
        return align_up(self.ranks * self.experts_per_rank, EXPERT_TILE)

    @property
    def owner_width(self) -> int:
        return align_up(self.experts_per_rank, EXPERT_TILE)

    @property
    def cache_width(self) -> int:
        return align_up(self.slots + 1, INDEX_WIDTH)

    @property
    def directory_width(self) -> int:
        # One home segment per expert and at most two moves per iteration.
        foreign = min(self.ranks * self.slots, MOVES_PER_ROUND * self.ranks)
        return self.expert_width + align_up(foreign, EXPERT_TILE)

    @property
    def hit_gain(self) -> int:
        return min(self.policy.max_hit_rows, self.min_copy_rows)

    @property
    def cold_spread(self) -> int:
        return 2 * self.min_copy_rows + self.admission_margin

    @property
    def effective_arrival_rows(self) -> int:
        return self.arrival_rows or min(self.policy.max_arrival_rows, 2 * self.min_copy_rows)

    @property
    def admission_margin(self) -> int:
        return max(self.policy.min_gain_rows, self.min_copy_rows // 2) if self.min_copy_rows else 0

    @property
    def evict_penalty(self) -> int:
        if not self.use_persist or not self.min_copy_rows:
            return 0
        return max(self.policy.min_evict_rows, self.min_copy_rows // 2)


@pl.jit.inline(auto_scope=False)
def clear_moonep_signals(
    moonep_signals: pld.DistributedTensor,
    my_rank: pl.Scalar[pl.INT32],
    ranks: pl.constexpr,
) -> pl.Scalar[pl.TASK_ID]:
    """Reset wave tickets and wait for every peer to finish its local clear."""
    rank = pl.cast(my_rank, pl.INDEX)
    # The local clear row holds the persistent generation and the last retired wave epoch.
    own_row = SIG_CLEAR * ranks + rank
    clear_gen = pl.create_tensor([1], dtype=pl.INT32)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="moonep_signal_clear") as cleared:
        completed_epoch = pl.read(moonep_signals, [own_row, 1])
        # Generation is monotonic INT32. All ranks must reinitialize the windows together before INT32_MAX clears.
        generation = pl.read(moonep_signals, [own_row, 0])
        if completed_epoch >= 0:
            for row in pl.range(SIG_CLEAR * ranks):
                pl.write(moonep_signals, [row, 0], pl.const(0, pl.INT32))
            generation = generation + pl.const(1, pl.INT32)
            pl.write(moonep_signals, [own_row, 0], generation)
        pl.write(clear_gen, [0], generation)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="moonep_clear_notify", deps=[cleared]) as published:
        clear_epoch = pl.read(clear_gen, [0])
        for peer in pl.range(ranks):
            if peer != rank:
                pld.system.notify(moonep_signals, peer, [own_row, 0], clear_epoch, op=pld.NotifyOp.Set)
    with pl.at(
        level=pl.Level.CORE_GROUP, name_hint="moonep_clear_wait", deps=[published], allow_early_resolve=False,
    ) as retired:
        clear_epoch = pl.read(clear_gen, [0])
        for source in pl.range(ranks):
            if source != rank:
                pld.system.defer_wait(
                    moonep_signals, [SIG_CLEAR * ranks + source, 0], clear_epoch, cmp=pld.WaitCmp.Ge,
                )
    return retired


@pl.jit.inline(auto_scope=False)
def exchange_route_histogram(
    indices: pl.Tensor,
    active_tokens: pl.Scalar[pl.INT32],
    hist: pld.DistributedTensor,
    moonep_signals: pld.DistributedTensor,
    rank: pl.Scalar[pl.INDEX],
    epoch: pl.Scalar[pl.INT32],
    ranks: pl.constexpr,
    capacity: pl.constexpr,
    expert_width: pl.constexpr,
    topk: pl.constexpr,
    hist_base: pl.Scalar[pl.INDEX],
    hist_free: pl.Scalar[pl.TASK_ID],
):
    """Exchange one histogram page and return the block-local route ordinals and prefixes."""
    blocks = (capacity + TOKEN_TILE - 1) // TOKEN_TILE
    local_hist = pl.create_tensor([blocks, expert_width], dtype=pl.INT32)
    block_ordinals = pl.create_tensor([blocks, TOKEN_TILE * topk], dtype=pl.INT32)
    route_ids = pl.reshape(indices, [1, capacity * topk])
    workers = pl.min(blocks, pl.min(ROW_WORKERS, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="moonep_route_histogram") as histogram_done:
        worker = pl.tile.get_block_idx()
        for hist_block in pl.range(worker, blocks, pl.tile.get_block_num()):
            hist_start = hist_block * TOKEN_TILE
            hist_active = pl.cast(active_tokens, pl.INDEX)
            hist_valid = pl.min(TOKEN_TILE, capacity - hist_start)
            hist_counts = pl.tile.full([1, expert_width], dtype=pl.INT32, value=0)
            hist_ordinals = pl.tile.full([1, TOKEN_TILE * topk], dtype=pl.INT32, value=-1)
            hist_live = pl.max(0, pl.min(hist_valid, hist_active - hist_start))
            hist_routes = hist_live * topk
            if hist_routes > 0:
                hist_offset = hist_start * topk
                hist_ids = pl.load(route_ids, [0, hist_offset], [1, TOKEN_TILE * topk], valid_shape=[1, hist_routes])
                for hist_route in pl.range(hist_routes):
                    hist_expert = pl.cast(pl.read(hist_ids, [0, hist_route]), pl.INDEX)
                    hist_previous = pl.read(hist_counts, [0, hist_expert])
                    pl.write(hist_ordinals, [0, hist_route], hist_previous)
                    pl.write(hist_counts, [0, hist_expert], hist_previous + pl.const(1, pl.INT32))
            local_hist = pl.store(hist_counts, [hist_block, 0], local_hist)
            block_ordinals = pl.store(hist_ordinals, [hist_block, 0], block_ordinals)

    block_prefix = pl.create_tensor([blocks, expert_width], dtype=pl.INT32)
    prefix_workers = pl.min(expert_width // EXPERT_TILE, pl.min(ROW_WORKERS, pl.system.available_aiv_count()))
    with pl.spmd(prefix_workers, name_hint="moonep_route_prefix", deps=[histogram_done]) as prefix_done:
        worker = pl.tile.get_block_idx()
        for prefix_block_id in pl.range(worker, expert_width // EXPERT_TILE, pl.tile.get_block_num()):
            prefix_start = prefix_block_id * EXPERT_TILE
            prefix_running = pl.tile.full([1, EXPERT_TILE], dtype=pl.INT32, value=0)
            for prefix_block in pl.range(blocks):
                block_prefix = pl.store(prefix_running, [prefix_block, prefix_start], block_prefix)
                prefix_block_count = pl.load(local_hist, [prefix_block, prefix_start], [1, EXPERT_TILE])
                prefix_running = pl.add(prefix_running, prefix_block_count)

    hist_row = hist_base + rank
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="moonep_hist_reduce", deps=[histogram_done, hist_free]) as reduced:
        total = pl.tile.full([1, expert_width], dtype=pl.INT32, value=0)
        for block in pl.range(blocks):
            block_count = pl.load(local_hist, [block, 0], [1, expert_width])
            total = pl.add(total, block_count)
        hist = pl.store(total, [hist_row, 0], hist)

    signal_base = SIG_HIST * ranks + hist_base
    publish_workers = pl.min(ranks, pl.system.available_aiv_count())
    with pl.spmd(publish_workers, name_hint="moonep_hist_publish", deps=[reduced]) as published:
        worker = pl.tile.get_block_idx()
        for peer in pl.range(worker, ranks, pl.tile.get_block_num()):
            if peer != rank:
                pld.tensor.put(hist, peer, hist, [hist_row, 0], [hist_row, 0], [1, expert_width])
                pld.system.notify(moonep_signals, peer, [signal_base + rank, 0], epoch, op=pld.NotifyOp.Set)

    with pl.at(
        level=pl.Level.CORE_GROUP, name_hint="moonep_hist_wait", deps=[published], allow_early_resolve=False,
    ) as received:
        for wait_source in pl.range(ranks):
            if wait_source != rank:
                pld.system.defer_wait(moonep_signals, [signal_base + wait_source, 0], epoch, cmp=pld.WaitCmp.Ge)
    return block_ordinals, block_prefix, prefix_done, received


@pl.jit.inline(auto_scope=False)
def create_resident_slots(ranks: pl.constexpr, slots: pl.constexpr):
    """Start a layer with no valid borrowed weights."""
    resident_slot = pl.create_tensor([ranks, slots], dtype=pl.INT32)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="moonep_slot_init"):
        for dst in pl.range(ranks):
            for slot in pl.range(slots):
                pl.write(resident_slot, [dst, slot], pl.const(SLOT_EMPTY, pl.INT32))
    return resident_slot


@pl.jit.inline(auto_scope=False)
def load_resident_slots(
    resident_table: pld.DistributedTensor,
    layer_row_base: pl.Scalar[pl.INDEX],
    ranks: pl.constexpr,
    slots: pl.constexpr,
    ready_dep: pl.Scalar[pl.TASK_ID],
):
    """Load this layer's persistent resident slots (zero-init safe: stored as expert_id + 1)."""
    resident_slot = pl.create_tensor([ranks, slots], dtype=pl.INT32)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="moonep_slot_load", deps=[ready_dep]) as loaded:
        for dst in pl.range(ranks):
            for slot in pl.range(slots):
                encoded = pl.read(resident_table, [layer_row_base + dst, slot])
                pl.write(resident_slot, [dst, slot], encoded - pl.const(1, pl.INT32))
    return resident_slot, loaded


def _make_borrow_kernel(config: MoonEPConfig):
    """Specialize one core-group task for a bounded sequence of peak-load reductions."""
    ranks, experts_per_rank, slots = config.ranks, config.experts_per_rank, config.slots
    expert_width, owner_width, grouped_cap = config.expert_width, config.owner_width, config.grouped_cap
    slot_width, cache_width = config.slot_width, config.cache_width
    persist_slots, enable_relay = config.use_persist, config.use_relay
    max_donor_fanout = config.max_donor_fanout
    min_move = max(1, config.min_copy_rows)
    hit_gain = config.hit_gain
    whole_slack = config.policy.whole_slack_rows
    hit_min = max(1, hit_gain)
    arrival, margin, evict_penalty = config.effective_arrival_rows, config.admission_margin, config.evict_penalty
    cold_spread = config.cold_spread
    ROW_TILE = EXPERT_ROW_TILE

    @pl.jit.inline
    def cold_start(
        cache: pl.Tile[[ranks, cache_width], pl.INT32],
        dst: pl.Scalar[pl.INDEX],
        load: pl.Scalar[pl.INT32],
    ):
        start = pl.const(arrival, pl.INT32) * (load + pl.const(1, pl.INT32))
        if evict_penalty > 0:
            full = pl.const(1, pl.INT32)
            for slot in pl.range(slots):
                if pl.read(cache, [dst, slot]) < 0:
                    full = pl.const(0, pl.INT32)
            start = start + full * pl.const(evict_penalty, pl.INT32)
        return start

    @pl.jit.inline
    def select_receivers(
        state: pl.Tile[[STATE_ROWS, INDEX_WIDTH], pl.INT32],
        cache: pl.Tile[[ranks, cache_width], pl.INT32],
        counts: pl.Tile[[ranks, expert_width], pl.INT32],
        remaining: pl.Tile[[1, expert_width], pl.INT32],
        foreign_rows: pl.Tile[[ranks, expert_width], pl.INT32],
        donor: pl.Scalar[pl.INDEX],
        peak: pl.Scalar[pl.INT32],
        cold_ok: pl.Scalar[pl.BOOL],
    ):
        """Rank two receivers by start time and retain the best single warm move."""
        zero = pl.const(0, pl.INT32)
        one = pl.const(1, pl.INT32)
        hot = donor * experts_per_rank
        for local in pl.range(1, experts_per_rank):
            candidate = donor * experts_per_rank + local
            if pl.read(remaining, [0, candidate]) > pl.read(remaining, [0, hot]):
                hot = candidate

        # Estimate the next two arrival times from the hottest expert's holders.
        first_load = pl.read(state, [FANOUT, donor])
        second_load = pl.const(INT32_MAX, pl.INT32)
        if enable_relay:
            for owner in pl.range(ranks):
                holds_hot = zero
                if owner != donor and pl.read(state, [HAS_COLD, owner]) == 0:
                    for slot in pl.range(slots):
                        if pl.read(cache, [owner, slot]) == hot:
                            holds_hot = one
                if holds_hot != 0:
                    load = pl.read(state, [FANOUT, owner])
                    second_load = pl.min(second_load, pl.max(first_load, load))
                    first_load = pl.min(first_load, load)

        # Physical residents followed by at most one planned cold group.
        warm_dst = pl.const(SLOT_EMPTY, pl.INDEX)
        warm_expert = pl.const(SLOT_EMPTY, pl.INDEX)
        warm_peak = peak
        warm_rows = zero
        warm_affinity = pl.const(SLOT_EMPTY, pl.INT32)
        reuse = pl.tile.full([1, INDEX_WIDTH], dtype=pl.INT32, value=INELIGIBLE)
        for dst in pl.range(ranks):
            start = pl.read(state, [FINISH, dst])
            if dst != donor and start < peak and pl.read(state, [SENDING, dst]) == 0:
                free_group = pl.read(state, [GROUP_COUNT, dst]) < slots
                has_cold = pl.read(state, [HAS_COLD, dst])
                room = grouped_cap - pl.read(state, [PADDED, dst])
                target = (peak - start) // pl.const(2, pl.INT32)
                rounded = pl.cast((target + ROW_TILE // 2) // ROW_TILE * ROW_TILE, pl.INT32)
                low = pl.cast((hit_min + ROW_TILE - 1) // ROW_TILE * ROW_TILE, pl.INT32)
                hit_expert = pl.const(SLOT_EMPTY, pl.INDEX)
                hit_affinity = pl.const(SLOT_EMPTY, pl.INT32)
                for entry in pl.range(slots + pl.cast(has_cold, pl.INDEX)):
                    expert = pl.cast(pl.read(cache, [dst, entry]), pl.INDEX)
                    if expert >= 0 and expert // experts_per_rank == donor:
                        avail = pl.read(remaining, [0, expert])
                        assigned = pl.read(foreign_rows, [dst, expert])
                        if avail >= hit_min and (free_group or assigned > 0):
                            affinity = pl.read(counts, [dst, expert])
                            if affinity > hit_affinity:
                                hit_expert = expert
                                hit_affinity = affinity
                            high = pl.cast(pl.min(avail, room) // ROW_TILE * ROW_TILE, pl.INT32)
                            moved = zero
                            cost = peak
                            if high >= low:
                                moved = pl.min(high, pl.max(low, rounded))
                                cost = pl.max(peak - moved, start + moved)
                            if avail <= room and avail <= target + whole_slack:
                                whole_cost = pl.max(peak - avail, start + avail)
                                if whole_cost <= cost:
                                    moved = avail
                                    cost = whole_cost
                            tie = cost == warm_peak and affinity > warm_affinity
                            if cost < peak and (cost < warm_peak or tie):
                                warm_dst = dst
                                warm_expert = expert
                                warm_peak = cost
                                warm_rows = moved
                                warm_affinity = affinity
                can_fill = cold_ok and free_group and has_cold == 0
                if hit_expert >= 0 or can_fill:
                    pl.write(reuse, [0, dst], pl.cast(hit_expert, pl.INT32))

        peers = pl.tile.full([PEER_ROWS, INDEX_WIDTH], dtype=pl.INT32, value=SLOT_EMPTY)
        receivers = pl.const(0, pl.INDEX)
        sender_load = first_load
        for pick in pl.range(MOVES_PER_ROUND):
            best_dst = pl.const(SLOT_EMPTY, pl.INDEX)
            best_start = peak
            best_affinity = pl.const(SLOT_EMPTY, pl.INT32)
            best_hit = zero
            for dst in pl.range(ranks):
                reuse_id = pl.cast(pl.read(reuse, [0, dst]), pl.INDEX)
                can_copy = reuse_id == SLOT_EMPTY and sender_load < max_donor_fanout
                if dst != pl.read(peers, [PEER_DST, 0]) and (reuse_id >= 0 or can_copy):
                    start = pl.read(state, [FINISH, dst])
                    hit = zero
                    affinity_expert = hot
                    if reuse_id >= 0:
                        hit = one
                        affinity_expert = reuse_id
                    else:
                        start = pl.max(start, cold_start(cache, dst, sender_load))
                    affinity = pl.read(counts, [dst, affinity_expert])
                    tie = hit > best_hit or (hit == best_hit and affinity > best_affinity)
                    if start < peak and (start < best_start or (start == best_start and tie)):
                        best_dst = dst
                        best_start = start
                        best_affinity = affinity
                        best_hit = hit
            if best_dst >= 0:
                pl.write(peers, [PEER_DST, pick], pl.cast(best_dst, pl.INT32))
                pl.write(peers, [PEER_START, pick], best_start)
                pl.write(peers, [PEER_HIT, pick], best_hit)
                receivers = receivers + pl.const(1, pl.INDEX)
                if best_hit == 0:
                    sender_load = pl.min(first_load + one, second_load)
        return peers, receivers, warm_dst, warm_expert, warm_rows, warm_peak

    @pl.jit.inline
    def select_sender(
        state: pl.Tile[[STATE_ROWS, INDEX_WIDTH], pl.INT32],
        cache: pl.Tile[[ranks, cache_width], pl.INT32],
        donor: pl.Scalar[pl.INDEX],
        dst: pl.Scalar[pl.INDEX],
        expert: pl.Scalar[pl.INDEX],
        reserved_sender: pl.Scalar[pl.INT32],
        other_cold_dst: pl.Scalar[pl.INT32],
    ):
        """Choose the least loaded sender of this expert, preferring a relay on ties."""
        sender = pl.const(SLOT_EMPTY, pl.INT32)
        src_slot = pl.const(SLOT_EMPTY, pl.INT32)
        best_load = pl.read(state, [FANOUT, donor]) + pl.cast(reserved_sender == donor, pl.INT32)
        if best_load < max_donor_fanout:
            sender = pl.cast(donor, pl.INT32)
        if enable_relay:
            for owner in pl.range(ranks):
                # Neither cold receiver may overwrite a relay source in this proposal.
                eligible = owner != donor and owner != dst and owner != other_cold_dst
                if eligible and pl.read(state, [HAS_COLD, owner]) == 0:
                    load = pl.read(state, [FANOUT, owner]) + pl.cast(reserved_sender == owner, pl.INT32)
                    if load < max_donor_fanout and (load < best_load or (load == best_load and sender == donor)):
                        for slot in pl.range(slots):
                            if pl.read(cache, [owner, slot]) == expert:
                                best_load = load
                                sender = pl.cast(owner, pl.INT32)
                                src_slot = pl.cast(slot, pl.INT32)
        return sender, src_slot

    @pl.jit.inline
    def pick_expert(
        state: pl.Tile[[STATE_ROWS, INDEX_WIDTH], pl.INT32],
        cache: pl.Tile[[ranks, cache_width], pl.INT32],
        remaining: pl.Tile[[1, expert_width], pl.INT32],
        foreign_rows: pl.Tile[[ranks, expert_width], pl.INT32],
        donor: pl.Scalar[pl.INDEX],
        dst: pl.Scalar[pl.INDEX],
        hit: pl.Scalar[pl.INT32],
        numerator: pl.Scalar[pl.INT32],
        divisor: pl.Scalar[pl.INT32],
        reserved_expert: pl.Scalar[pl.INT32],
        reserved_rows: pl.Scalar[pl.INT32],
        reserved_sender: pl.Scalar[pl.INT32],
        other_cold_dst: pl.Scalar[pl.INT32],
    ):
        """Compare whole experts with an aligned split of the largest admissible expert."""
        threshold = pl.const(min_move, pl.INT32)
        entries = pl.const(experts_per_rank, pl.INDEX)
        if hit != 0:
            threshold = pl.const(hit_min, pl.INT32)
            entries = slots + pl.cast(pl.read(state, [HAS_COLD, dst]), pl.INDEX)
        free_group = pl.read(state, [GROUP_COUNT, dst]) < slots
        target = numerator // divisor
        room = grouped_cap - pl.read(state, [PADDED, dst])
        best_size = pl.const(0, pl.INT32)
        biggest = pl.const(SLOT_EMPTY, pl.INT32)
        split_sender = pl.const(SLOT_EMPTY, pl.INT32)
        split_slot = pl.const(SLOT_EMPTY, pl.INT32)
        best_gap = pl.const(INT32_MAX, pl.INT32)
        expert = pl.const(SLOT_EMPTY, pl.INT32)
        moved = pl.const(0, pl.INT32)
        sender = pl.const(SLOT_EMPTY, pl.INT32)
        src_slot = pl.const(SLOT_EMPTY, pl.INT32)
        for entry in pl.range(entries):
            candidate = donor * experts_per_rank + entry
            if hit != 0:
                candidate = pl.cast(pl.read(cache, [dst, entry]), pl.INDEX)
            if candidate >= 0 and candidate // experts_per_rank == donor:
                avail = pl.read(remaining, [0, candidate])
                if reserved_expert == candidate:
                    avail = avail - reserved_rows
                if not free_group and pl.read(foreign_rows, [dst, candidate]) == 0:
                    avail = pl.const(0, pl.INT32)
                larger = avail > best_size or (avail == best_size and candidate < biggest)
                whole = avail <= room and avail <= target + whole_slack
                delta = avail * divisor - numerator
                gap = pl.max(delta, -delta)
                closer = whole and (gap < best_gap or (gap == best_gap and candidate < expert))
                if avail >= threshold and (larger or closer):
                    source = pl.const(SLOT_EMPTY, pl.INT32)
                    slot = pl.const(SLOT_EMPTY, pl.INT32)
                    if hit == 0:
                        source, slot = select_sender(
                            state, cache, donor, dst, candidate, reserved_sender, other_cold_dst,
                        )
                    if hit != 0 or source >= 0:
                        if larger:
                            biggest = pl.cast(candidate, pl.INT32)
                            best_size = avail
                            split_sender = source
                            split_slot = slot
                        if closer:
                            best_gap = gap
                            expert = pl.cast(candidate, pl.INT32)
                            moved = avail
                            sender = source
                            src_slot = slot
        high = pl.cast(pl.min(room, best_size) // ROW_TILE * ROW_TILE, pl.INT32)
        low = pl.cast((threshold + ROW_TILE - 1) // ROW_TILE * ROW_TILE, pl.INT32)
        if high >= low:
            rounded = pl.cast((target + ROW_TILE // 2) // ROW_TILE * ROW_TILE, pl.INT32)
            split = pl.min(high, pl.max(low, rounded))
            split_delta = split * divisor - numerator
            if pl.max(split_delta, -split_delta) < best_gap:
                expert = biggest
                moved = split
                sender = split_sender
                src_slot = split_slot
        return expert, moved, sender, src_slot

    @pl.jit.inline
    def propose_moves(
        state: pl.Tile[[STATE_ROWS, INDEX_WIDTH], pl.INT32],
        cache: pl.Tile[[ranks, cache_width], pl.INT32],
        counts: pl.Tile[[ranks, expert_width], pl.INT32],
        remaining: pl.Tile[[1, expert_width], pl.INT32],
        foreign_rows: pl.Tile[[ranks, expert_width], pl.INT32],
        donor: pl.Scalar[pl.INDEX],
        peak: pl.Scalar[pl.INT32],
        cold_ok: pl.Scalar[pl.BOOL],
    ):
        """Compare one and two receivers against a single resident hit."""
        peers, receivers, warm_dst, warm_expert, warm_rows, warm_peak = select_receivers(
            state, cache, counts, remaining, foreign_rows, donor, peak, cold_ok,
        )
        best_peak = peak
        best_legs = pl.const(0, pl.INDEX)
        choices = pl.tile.full([CHOICE_ROWS, INDEX_WIDTH], dtype=pl.INT32, value=SLOT_EMPTY)
        for proposal in pl.range(receivers):
            staged = pl.const(0, pl.INT32)
            local_peak = pl.const(0, pl.INT32)
            valid = pl.const(1, pl.INT32)
            reserved_expert = pl.const(SLOT_EMPTY, pl.INT32)
            reserved_sender = pl.const(SLOT_EMPTY, pl.INT32)
            for leg in pl.range(proposal + 1):
                dst = pl.cast(pl.read(peers, [PEER_DST, leg]), pl.INDEX)
                base = pl.read(peers, [PEER_START, leg])
                hit = pl.read(peers, [PEER_HIT, leg])
                # Keep fractional water levels exact until tile rounding.
                numerator = peak - staged - base
                divisor = pl.const(2, pl.INT32)
                if proposal == 1 and leg == 0:
                    numerator = peak + pl.read(peers, [PEER_START, 1]) - base - base
                    divisor = pl.const(3, pl.INT32)
                other_cold_dst = pl.const(SLOT_EMPTY, pl.INT32)
                if proposal == 1 and pl.read(peers, [PEER_HIT, 1 - leg]) == 0:
                    other_cold_dst = pl.read(peers, [PEER_DST, 1 - leg])
                expert, moved, sender, src_slot = pick_expert(
                    state, cache, remaining, foreign_rows, donor, dst, hit,
                    numerator, divisor, reserved_expert, staged, reserved_sender, other_cold_dst,
                )
                actual_start = pl.read(state, [FINISH, dst])
                if sender >= 0:
                    load = pl.read(state, [FANOUT, pl.cast(sender, pl.INDEX)])
                    actual_load = load + pl.cast(reserved_sender == sender, pl.INT32)
                    actual_start = pl.max(actual_start, cold_start(cache, dst, actual_load))
                # Cap rejected arrivals before adding rows in INT32.
                if moved == 0 or actual_start >= peak:
                    valid = pl.const(0, pl.INT32)
                    actual_start = peak
                finish = actual_start + moved
                row = proposal * MOVES_PER_ROUND + leg
                pl.write(choices, [row, LOG_DST], pl.cast(dst, pl.INT32))
                pl.write(choices, [row, LOG_EXPERT], expert)
                pl.write(choices, [row, LOG_ROWS], moved)
                pl.write(choices, [row, LOG_SENDER], sender)
                pl.write(choices, [row, LOG_SRC_SLOT], src_slot)
                pl.write(choices, [row, CHOICE_FINISH], finish)
                reserved_expert = expert
                reserved_sender = sender
                staged = staged + moved
                local_peak = pl.max(local_peak, finish)
            local_peak = pl.max(local_peak, peak - staged)
            if valid != 0 and local_peak < best_peak:
                best_peak = local_peak
                best_legs = proposal + pl.const(1, pl.INDEX)

        if warm_dst >= 0 and warm_peak <= best_peak:
            best_legs = pl.const(1, pl.INDEX)
            pl.write(choices, [0, CHOICE_FINISH], pl.read(state, [FINISH, warm_dst]) + warm_rows)
            pl.write(choices, [0, LOG_DST], pl.cast(warm_dst, pl.INT32))
            pl.write(choices, [0, LOG_EXPERT], pl.cast(warm_expert, pl.INT32))
            pl.write(choices, [0, LOG_ROWS], warm_rows)
            pl.write(choices, [0, LOG_SENDER], pl.const(SLOT_EMPTY, pl.INT32))
            pl.write(choices, [0, LOG_SRC_SLOT], pl.const(SLOT_EMPTY, pl.INT32))
        return best_legs, choices

    @pl.jit.inline
    def balance_loads(
        state: pl.Tile[[STATE_ROWS, INDEX_WIDTH], pl.INT32],
        cache: pl.Tile[[ranks, cache_width], pl.INT32],
        counts: pl.Tile[[ranks, expert_width], pl.INT32],
        remaining: pl.Tile[[1, expert_width], pl.INT32],
        initial_peak: pl.Scalar[pl.INT32],
        cold_ok: pl.Scalar[pl.BOOL],
    ):
        """Stage migrations and record the last prefix that improved the global peak."""
        zero = pl.const(0, pl.INT32)
        one = pl.const(1, pl.INT32)
        foreign_rows = pl.tile.full([ranks, expert_width], dtype=pl.INT32, value=0)
        log = pl.tile.full([MOVES_PER_ROUND * ranks, INDEX_WIDTH], dtype=pl.INT32, value=SLOT_EMPTY)
        actual_moves = pl.const(0, pl.INDEX)
        accepted_moves = pl.const(0, pl.INDEX)
        accepted_peak = initial_peak
        peak = initial_peak
        cold_count = zero
        running = one
        for _iteration in pl.range(ranks):
            donor = pl.const(SLOT_EMPTY, pl.INDEX)
            if running != 0:
                for rank in pl.range(ranks):
                    if donor < 0 and pl.read(state, [FINISH, rank]) == peak:
                        if pl.read(state, [GROUP_COUNT, rank]) == 0 and pl.read(state, [LARGEST, rank]) >= hit_min:
                            donor = rank
            running = zero
            if donor >= 0:
                legs, choices = propose_moves(
                    state, cache, counts, remaining, foreign_rows, donor, peak, cold_ok,
                )
                for leg in pl.range(legs):
                    row = (legs - 1) * MOVES_PER_ROUND + leg
                    dst = pl.cast(pl.read(choices, [row, LOG_DST]), pl.INDEX)
                    expert = pl.cast(pl.read(choices, [row, LOG_EXPERT]), pl.INDEX)
                    moved = pl.read(choices, [row, LOG_ROWS])
                    sender = pl.cast(pl.read(choices, [row, LOG_SENDER]), pl.INDEX)
                    old = pl.read(foreign_rows, [dst, expert])
                    if old == 0:
                        pl.write(state, [GROUP_COUNT, dst], pl.read(state, [GROUP_COUNT, dst]) + one)
                    pl.write(state, [SENDING, donor], one)
                    if sender >= 0:
                        pl.write(cache, [dst, slots], pl.cast(expert, pl.INT32))
                        pl.write(state, [HAS_COLD, dst], one)
                        pl.write(state, [SENDING, sender], one)
                        pl.write(state, [FANOUT, sender], pl.read(state, [FANOUT, sender]) + one)
                        cold_count = cold_count + one

                    pl.write(foreign_rows, [dst, expert], old + moved)
                    avail = pl.read(remaining, [0, expert])
                    pl.write(remaining, [0, expert], avail - moved)
                    added = (old + moved + ROW_TILE - 1) // ROW_TILE - (old + ROW_TILE - 1) // ROW_TILE
                    pl.write(state, [PADDED, dst], pl.read(state, [PADDED, dst]) + pl.cast(added * ROW_TILE, pl.INT32))
                    pl.write(state, [FINISH, donor], pl.read(state, [FINISH, donor]) - moved)
                    pl.write(state, [FINISH, dst], pl.read(choices, [row, CHOICE_FINISH]))
                    for field in pl.range(LOG_SRC_SLOT + 1):
                        pl.write(log, [actual_moves, field], pl.read(choices, [row, field]))
                    actual_moves = actual_moves + pl.const(1, pl.INDEX)

                if legs > 0:
                    largest = zero
                    for local in pl.range(experts_per_rank):
                        largest = pl.max(largest, pl.read(remaining, [0, donor * experts_per_rank + local]))
                    pl.write(state, [LARGEST, donor], largest)
                    peak = zero
                    for rank in pl.range(ranks):
                        peak = pl.max(peak, pl.read(state, [FINISH, rank]))
                    gain = initial_peak - peak
                    admitted = gain > margin or (cold_count == 0 and gain >= hit_gain)
                    if peak < accepted_peak and admitted:
                        accepted_peak = peak
                        accepted_moves = actual_moves
                    running = one

        # Restore home quotas. All other tentative state dies here.
        for i in pl.range(accepted_moves, actual_moves):
            expert = pl.cast(pl.read(log, [i, LOG_EXPERT]), pl.INDEX)
            pl.write(remaining, [0, expert], pl.read(remaining, [0, expert]) + pl.read(log, [i, LOG_ROWS]))
        return remaining, log, accepted_moves

    @pl.jit.inline
    def publish_moves(
        remaining: pl.Tile[[1, expert_width], pl.INT32],
        log: pl.Tile[[MOVES_PER_ROUND * ranks, INDEX_WIDTH], pl.INT32],
        accepted_moves: pl.Scalar[pl.INDEX],
        resident_slot: pl.Tensor,
        resident_table: pld.DistributedTensor,
        layer_row_base: pl.Scalar[pl.INDEX],
        allocation: pl.Tensor,
        slot_experts: pl.Tensor,
        slot_schedule: pl.Tensor,
    ):
        """Replay only accepted quotas, sender reservations and physical slot writes."""
        zero = pl.const(0, pl.INT32)
        one = pl.const(1, pl.INT32)
        assignments = pl.tile.full([ranks * ranks, owner_width], dtype=pl.INT32, value=0)
        table = pl.tile.full([ranks, slot_width], dtype=pl.INT32, value=SLOT_EMPTY)
        schedule = pl.tile.full([ranks, INDEX_WIDTH], dtype=pl.INT32, value=SLOT_EMPTY)
        # Retained home quotas and warm groups pinned to their physical slots.
        for dst in pl.range(ranks):
            pl.write(schedule, [dst, SCHED_HAS_WORK], zero)
            for local in pl.range(experts_per_rank):
                quota = pl.read(remaining, [0, dst * experts_per_rank + local])
                pl.write(assignments, [dst * ranks + dst, local], quota)
        for i in pl.range(accepted_moves):
            dst = pl.cast(pl.read(log, [i, LOG_DST]), pl.INDEX)
            expert = pl.read(log, [i, LOG_EXPERT])
            owner = pl.cast(expert // experts_per_rank, pl.INDEX)
            local = pl.cast(expert % experts_per_rank, pl.INDEX)
            row = owner * ranks + dst
            quota = pl.read(assignments, [row, local]) + pl.read(log, [i, LOG_ROWS])
            pl.write(assignments, [row, local], quota)
            pl.write(schedule, [dst, SCHED_HAS_WORK], one)
            for slot in pl.range(slots):
                if pl.read(resident_slot, [dst, slot]) == expert:
                    pl.write(table, [dst, slot], expert)

        # Every accepted cold fill reserves one free group. Prefer an empty resident slot.
        for i in pl.range(accepted_moves):
            sender = pl.read(log, [i, LOG_SENDER])
            if sender >= 0:
                dst = pl.cast(pl.read(log, [i, LOG_DST]), pl.INDEX)
                expert = pl.read(log, [i, LOG_EXPERT])
                chosen = pl.const(SLOT_EMPTY, pl.INDEX)
                found_empty = zero
                for slot in pl.range(slots):
                    if pl.read(table, [dst, slot]) < 0:
                        if chosen < 0:
                            chosen = slot
                        if found_empty == 0 and pl.read(resident_slot, [dst, slot]) < 0:
                            chosen = slot
                            found_empty = one
                pl.write(table, [dst, chosen], expert)
                pl.write(schedule, [dst, SCHED_DONOR], sender)
                pl.write(schedule, [dst, SCHED_COLD_SLOT], pl.cast(chosen, pl.INT32))
                pl.write(schedule, [dst, SCHED_SRC_SLOT], pl.read(log, [i, LOG_SRC_SLOT]))
                pl.write(resident_slot, [dst, chosen], expert)
                if persist_slots:
                    pl.write(resident_table, [layer_row_base + dst, chosen], expert + one)
        cube = pl.tile.reshape(assignments, [ranks, ranks, owner_width])
        pl.store(cube, [0, 0, 0], allocation)
        pl.store(table, [0, 0], slot_experts)
        pl.store(schedule, [0, 0], slot_schedule)
        return slot_schedule

    @pl.jit.inline(auto_scope=False)
    def moonep_plan_borrow(
        hist: pld.DistributedTensor,
        hist_base: pl.Scalar[pl.INDEX],
        resident_slot: pl.Tensor,
        resident_table: pld.DistributedTensor,
        layer_row_base: pl.Scalar[pl.INDEX],
        allocation: pl.Tensor,
        slot_experts: pl.Tensor,
        slot_schedule: pl.Tensor,
        plan_flags: pl.Tensor,
        received: pl.Scalar[pl.TASK_ID],
        prev_plan_done: pl.Scalar[pl.TASK_ID],
    ):
        """Choose and publish the accepted moves in one core-group task."""
        with pl.at(
            level=pl.Level.CORE_GROUP, name_hint="moonep_plan_borrow", deps=[received, prev_plan_done],
        ) as slot_ready:
            zero = pl.const(0, pl.INT32)
            remaining = pl.tile.full([1, expert_width], dtype=pl.INT32, value=0)
            for source in pl.range(ranks):
                source_counts = pl.load(hist, [hist_base + source, 0], [1, expert_width])
                remaining = pl.add(remaining, source_counts)

            # Per-owner row totals, padded footprint and largest expert.
            state = pl.tile.full([STATE_ROWS, INDEX_WIDTH], dtype=pl.INT32, value=0)
            initial_peak = zero
            min_load = pl.const(INT32_MAX, pl.INT32)
            global_largest = zero
            for owner in pl.range(ranks):
                load = zero
                size = zero
                footprint = zero
                for local in pl.range(experts_per_rank):
                    rows = pl.read(remaining, [0, owner * experts_per_rank + local])
                    load = load + rows
                    size = pl.max(size, rows)
                    footprint = footprint + pl.cast((rows + ROW_TILE - 1) // ROW_TILE * ROW_TILE, pl.INT32)
                pl.write(state, [FINISH, owner], load)
                pl.write(state, [LARGEST, owner], size)
                pl.write(state, [PADDED, owner], footprint)
                initial_peak = pl.max(initial_peak, load)
                min_load = pl.min(min_load, load)
                global_largest = pl.max(global_largest, size)

            cache = pl.tile.full([ranks, cache_width], dtype=pl.INT32, value=SLOT_EMPTY)
            has_hit = zero
            for dst in pl.range(ranks):
                for slot in pl.range(slots):
                    cached = pl.read(resident_slot, [dst, slot])
                    pl.write(cache, [dst, slot], cached)
                    if cached >= 0:
                        if pl.read(remaining, [0, pl.cast(cached, pl.INDEX)]) >= hit_min:
                            has_hit = pl.const(1, pl.INT32)

            spread = initial_peak - min_load
            cold_ok = global_largest >= min_move and spread >= cold_spread
            hit_ok = has_hit != 0 and spread >= hit_gain
            flags = pl.tile.full([1, INDEX_WIDTH], dtype=pl.INT32, value=0)
            if initial_peak > 0 and (cold_ok or hit_ok):
                counts = pl.load(hist, [hist_base, 0], [ranks, expert_width])
                home, log, accepted_moves = balance_loads(state, cache, counts, remaining, initial_peak, cold_ok)
                if accepted_moves > 0:
                    publish_moves(
                        home, log, accepted_moves, resident_slot, resident_table, layer_row_base,
                        allocation, slot_experts, slot_schedule,
                    )
                    pl.write(flags, [0, 0], pl.const(1, pl.INT32))
            pl.store(flags, [0, 0], plan_flags)
        return slot_ready

    return moonep_plan_borrow


def make_route_planner(config: MoonEPConfig):
    """Specialize the home and borrowed route layouts for a single EP geometry."""
    ranks, capacity, experts_per_rank, topk = config.ranks, config.capacity, config.experts_per_rank, config.topk
    slots, slot_width, directory_width = config.slots, config.slot_width, config.directory_width
    expert_width, owner_width, grouped_cap = config.expert_width, config.owner_width, config.grouped_cap
    hist_width = config.hist_width
    borrowing_enabled = config.borrowing_enabled
    moonep_plan_borrow = _make_borrow_kernel(config)

    @pl.jit.inline(auto_scope=False)
    def _identity_plan(
        hist: pld.DistributedTensor,
        bases: pl.Tensor,
        edge_rows: pl.Tensor,
        home_groups: pl.Tensor,
        slot_groups: pl.Tensor,
        identity_prior: pl.Tensor,
        rank: pl.Scalar[pl.INDEX],
        plan_done: pl.Scalar[pl.TASK_ID],
        prefix_done: pl.Scalar[pl.TASK_ID],
        hist_base: pl.Scalar[pl.INDEX],
    ):
        workers = pl.min(ranks, pl.system.available_aiv_count())
        with pl.spmd(workers, name_hint="moonep_identity_plan", deps=[plan_done, prefix_done]) as ready:
            worker = pl.tile.get_block_idx()
            for owner in pl.range(worker, ranks, pl.tile.get_block_num()):
                owner_start = owner * experts_per_rank
                if experts_per_rank % HIST_TILE == 0:
                    hist_start = owner_start
                else:
                    # An unaligned shard spans at most one extra 32-byte GM block.
                    hist_start = pl.min(owner_start // HIST_TILE * HIST_TILE, expert_width - hist_width)
                first = owner_start - hist_start
                totals = pl.tile.full([1, hist_width], dtype=pl.INT32, value=0)
                for source in pl.range(ranks):
                    if experts_per_rank % INDEX_WIDTH == 0:
                        if source == rank:
                            identity_prior = pl.store(totals, [0, owner_start], identity_prior)
                    owner_counts = pl.load(hist, [hist_base + source, hist_start], [1, hist_width])
                    totals = pl.add(totals, owner_counts)
                owner_bases = pl.tile.full([1, expert_width], dtype=pl.INT32, value=SLOT_EMPTY)
                groups = pl.tile.full([experts_per_rank, INDEX_WIDTH], dtype=pl.INT32, value=0)
                base = pl.const(0, pl.INT32)
                for local_expert in pl.range(experts_per_rank):
                    global_expert = owner_start + local_expert
                    rows = pl.read(totals, [0, first + local_expert])
                    if rows > 0:
                        pl.write(owner_bases, [0, global_expert], base)
                        pl.write(groups, [local_expert, 0], base)
                        pl.write(groups, [local_expert, 1], rows)
                        row_tiles = (rows + EXPERT_ROW_TILE - 1) // EXPERT_ROW_TILE
                        base = base + pl.cast(row_tiles * EXPERT_ROW_TILE, pl.INT32)
                bases = pl.store(owner_bases, [owner, 0], bases)
                if owner == rank:
                    home_groups = pl.store(groups, [0, 0], home_groups)
                    empty_groups = pl.tile.full([slots, INDEX_WIDTH], dtype=pl.INT32, value=0)
                    slot_groups = pl.store(empty_groups, [0, 0], slot_groups)
                    if experts_per_rank % INDEX_WIDTH != 0:
                        # One writer owns the prefix row when adjacent owners share a cache line.
                        prior = pl.tile.full([1, expert_width], dtype=pl.INT32, value=0)
                        for earlier in pl.range(rank):
                            earlier_counts = pl.load(hist, [hist_base + earlier, 0], [1, expert_width])
                            prior = pl.add(prior, earlier_counts)
                        identity_prior = pl.store(prior, [0, 0], identity_prior)

                source_counts = pl.load(hist, [hist_base + owner, 0], [1, expert_width])
                edges = pl.tile.full([1, INDEX_WIDTH], dtype=pl.INT32, value=0)
                for dst in pl.range(ranks):
                    outgoing = pl.const(0, pl.INT32)
                    for local in pl.range(experts_per_rank):
                        outgoing = outgoing + pl.read(source_counts, [0, dst * experts_per_rank + local])
                    pl.write(edges, [0, dst], outgoing)
                edge_rows = pl.store(edges, [owner, 0], edge_rows)
        return ready

    @pl.jit.inline(auto_scope=False)
    def _borrowed_layout(
        hist: pld.DistributedTensor,
        allocation: pl.Tensor,
        bases: pl.Tensor,
        slot_experts: pl.Tensor,
        edge_rows: pl.Tensor,
        home_groups: pl.Tensor,
        slot_groups: pl.Tensor,
        plan_done: pl.Scalar[pl.TASK_ID],
        rank: pl.Scalar[pl.INDEX],
        hist_base: pl.Scalar[pl.INDEX],
    ):
        """Pack groups in bank order and intersect source excess with destination demand."""
        owner_allocation = pl.reshape(allocation, [ranks * ranks, owner_width])
        workers = pl.min(ranks, pl.system.available_aiv_count())
        with pl.spmd(workers, name_hint="moonep_group_layout", deps=[plan_done]) as layout_done:
            worker = pl.tile.get_block_idx()
            assigned = pl.load(owner_allocation, [0, 0], [ranks * ranks, owner_width])
            for dst in pl.range(worker, ranks, pl.tile.get_block_num()):
                foreign = pl.load(slot_experts, [dst, 0], [1, slot_width])
                starts = pl.tile.full([1, expert_width], dtype=pl.INT32, value=SLOT_EMPTY)
                groups = pl.tile.full([experts_per_rank + slots, INDEX_WIDTH], dtype=pl.INT32, value=0)
                end = pl.const(0, pl.INT32)
                for group in pl.range(experts_per_rank + slots):
                    expert = pl.cast(dst * experts_per_rank + group, pl.INT32)
                    if group >= experts_per_rank:
                        position = group - experts_per_rank
                        expert = pl.read(foreign, [0, position])
                    if expert >= 0:
                        owner = pl.cast(expert // experts_per_rank, pl.INDEX)
                        local = pl.cast(expert % experts_per_rank, pl.INDEX)
                        rows = pl.read(assigned, [owner * ranks + dst, local])
                        if rows > 0:
                            pl.write(starts, [0, pl.cast(expert, pl.INDEX)], end)
                            pl.write(groups, [group, 0], end)
                            pl.write(groups, [group, 1], rows)
                            tiles = (rows + EXPERT_ROW_TILE - 1) // EXPERT_ROW_TILE
                            end = end + pl.cast(tiles * EXPERT_ROW_TILE, pl.INT32)
                bases = pl.store(starts, [dst, 0], bases)
                if dst == rank:
                    home_tile = pl.tile.slice(groups, [experts_per_rank, INDEX_WIDTH], [0, 0])
                    slot_tile = pl.tile.slice(groups, [slots, INDEX_WIDTH], [experts_per_rank, 0])
                    home_groups = pl.store(home_tile, [0, 0], home_groups)
                    slot_groups = pl.store(slot_tile, [0, 0], slot_groups)

        # Per expert, store the segment count (-1 for home only), source prefix, retained rows and first segment.
        # Per segment, store its destination, exclusive excess end and row offset relative to the excess ordinal.
        lookup = pl.create_tensor([DIR_ROWS, directory_width], dtype=pl.INT32)
        with pl.spmd(workers, name_hint="moonep_route_edges", deps=[plan_done]):
            worker = pl.tile.get_block_idx()
            quotas = pl.load(owner_allocation, [0, 0], [ranks * ranks, owner_width])
            counts = pl.load(hist, [hist_base, 0], [ranks, expert_width])
            for src in pl.range(worker, ranks, pl.tile.get_block_num()):
                # The local source writes every consumed header and segment in one persistent UB tile.
                directory = pl.tile.create([DIR_ROWS, directory_width], dtype=pl.INT32)
                totals = pl.tile.full([1, expert_width], dtype=pl.INT32, value=0)
                for peer in pl.range(ranks):
                    if src == rank and peer == src:
                        for expert in pl.range(ranks * experts_per_rank):
                            pl.write(directory, [DIR_PRIOR, expert], pl.read(totals, [0, expert]))
                    peer_counts = pl.tile.slice(counts, [1, expert_width], [peer, 0])
                    totals = pl.add(totals, peer_counts)
                edges = pl.tile.full([1, INDEX_WIDTH], dtype=pl.INT32, value=0)
                cursor = pl.const(0, pl.INDEX)
                for e in pl.range(ranks * experts_per_rank):
                    owner_rank = e // experts_per_rank
                    local_e = e % experts_per_rank
                    src_count = pl.read(counts, [src, e])
                    home = pl.read(quotas, [owner_rank * ranks + owner_rank, local_e])
                    if home == pl.read(totals, [0, e]):
                        old_home = pl.read(edges, [0, owner_rank])
                        pl.write(edges, [0, owner_rank], old_home + src_count)
                        if src == rank:
                            pl.write(directory, [DIR_SEG_COUNT, e], pl.const(SLOT_EMPTY, pl.INT32))
                    else:
                        src_quota = pl.read(quotas, [owner_rank * ranks + src, local_e])
                        keep = pl.min(src_count, src_quota)
                        old_local = pl.read(edges, [0, src])
                        pl.write(edges, [0, src], old_local + keep)
                        supply_start = pl.const(0, pl.INT32)
                        for previous in pl.range(src):
                            supplied = pl.read(counts, [previous, e])
                            assigned_prior = pl.read(quotas, [owner_rank * ranks + previous, local_e])
                            excess = pl.max(supplied - assigned_prior, pl.const(0, pl.INT32))
                            supply_start = supply_start + excess
                        supply_end = supply_start + src_count - keep
                        if src == rank:
                            pl.write(directory, [DIR_PRIOR, e], supply_start)
                            pl.write(directory, [DIR_KEEP, e], keep)
                            pl.write(directory, [DIR_FIRST_SEG, e], pl.cast(cursor, pl.INT32))
                        first = cursor
                        demand_start = pl.const(0, pl.INT32)
                        for receiver in pl.range(ranks):
                            quota = pl.read(quotas, [owner_rank * ranks + receiver, local_e])
                            retained = pl.min(quota, pl.read(counts, [receiver, e]))
                            demand_end = demand_start + quota - retained
                            overlap = pl.min(supply_end, demand_end) - pl.max(supply_start, demand_start)
                            if overlap > 0:
                                old_remote = pl.read(edges, [0, receiver])
                                pl.write(edges, [0, receiver], old_remote + overlap)
                                if src == rank:
                                    pl.write(directory, [DIR_SEG_DST, cursor], pl.cast(receiver, pl.INT32))
                                    pl.write(directory, [DIR_SEG_END, cursor], demand_end)
                                    pl.write(directory, [DIR_SEG_OFFSET, cursor], retained - demand_start)
                                    cursor = cursor + 1
                            demand_start = demand_end
                        if src == rank:
                            pl.write(directory, [DIR_SEG_COUNT, e], pl.cast(cursor - first, pl.INT32))
                edge_rows = pl.store(edges, [src, 0], edge_rows)
                if src == rank:
                    lookup = pl.store(directory, [0, 0], lookup)
        return layout_done, lookup

    @pl.jit.inline(auto_scope=False)
    def _route_locations(
        indices: pl.Tensor,
        active_tokens: pl.Scalar[pl.INT32],
        block_ordinals: pl.Tensor,
        block_prefix: pl.Tensor,
        bases: pl.Tensor,
        destinations: pl.Tensor,
        lookup: pl.Tensor,
        rank: pl.Scalar[pl.INDEX],
        identity: pl.constexpr,
        name_hint: pl.constexpr,
    ):
        blocks = (capacity + TOKEN_TILE - 1) // TOKEN_TILE
        workers = pl.min(blocks, pl.min(ROW_WORKERS, pl.system.available_aiv_count()))
        route_ids = pl.reshape(indices, [1, capacity * topk])
        with pl.spmd(workers, name_hint=name_hint) as locations_done:
            worker = pl.tile.get_block_idx()
            for loc_block in pl.range(worker, blocks, pl.tile.get_block_num()):
                loc_start = loc_block * TOKEN_TILE
                loc_valid = pl.min(TOKEN_TILE, capacity - loc_start)
                loc_live = pl.max(0, pl.min(pl.cast(active_tokens, pl.INDEX) - loc_start, loc_valid))
                loc_locations = pl.tile.full([TOKEN_TILE, INDEX_WIDTH], dtype=pl.INT32, value=SLOT_EMPTY)
                if loc_live > 0:
                    loc_routes = loc_live * topk
                    loc_offset = loc_start * topk
                    loc_ids = pl.load(route_ids, [0, loc_offset], [1, TOKEN_TILE * topk], valid_shape=[1, loc_routes])
                    loc_ordinals = pl.load(block_ordinals, [loc_block, 0], [1, TOKEN_TILE * topk])
                    loc_bases_all = pl.load(bases, [0, 0], [ranks, expert_width])
                    if identity:
                        loc_prior = pl.load(lookup, [0, 0], [1, expert_width])
                        if loc_block > 0:
                            local_prefix = pl.load(block_prefix, [loc_block, 0], [1, expert_width])
                            loc_prior = pl.add(loc_prior, local_prefix)
                        for route in pl.range(loc_routes):
                            expert = pl.cast(pl.read(loc_ids, [0, route]), pl.INDEX)
                            owner = expert // experts_per_rank
                            ordinal = pl.read(loc_ordinals, [0, route]) + pl.read(loc_prior, [0, expert])
                            row = pl.read(loc_bases_all, [owner, expert]) + ordinal
                            address = pl.cast(owner * grouped_cap + row, pl.INT32)
                            pl.write(loc_locations, [route // topk, route % topk], address)
                    else:
                        loc_prior = pl.load(block_prefix, [loc_block, 0], [1, expert_width])
                        directory = pl.load(lookup, [0, 0], [DIR_ROWS, lookup.shape[1]])
                        for loc_route in pl.range(loc_routes):
                            e = pl.cast(pl.read(loc_ids, [0, loc_route]), pl.INDEX)
                            local_ord = pl.read(loc_ordinals, [0, loc_route]) + pl.read(loc_prior, [0, e])
                            count = pl.read(directory, [DIR_SEG_COUNT, e])
                            prior = pl.read(directory, [DIR_PRIOR, e])
                            dst = e // experts_per_rank
                            offset = prior + local_ord
                            if count >= 0:
                                keep = pl.read(directory, [DIR_KEEP, e])
                                if local_ord < keep:
                                    dst = rank
                                    offset = local_ord
                                else:
                                    rem_ord = prior + local_ord - keep
                                    first = pl.cast(pl.read(directory, [DIR_FIRST_SEG, e]), pl.INDEX)
                                    lower = pl.const(0, pl.INT32)
                                    for segment in pl.range(pl.cast(count, pl.INDEX)):
                                        i = first + segment
                                        upper = pl.read(directory, [DIR_SEG_END, i])
                                        if lower <= rem_ord and rem_ord < upper:
                                            dst = pl.cast(pl.read(directory, [DIR_SEG_DST, i]), pl.INDEX)
                                            offset = rem_ord + pl.read(directory, [DIR_SEG_OFFSET, i])
                                        lower = upper
                            row_at_dst = pl.read(loc_bases_all, [dst, e]) + offset
                            encoded = pl.cast(dst * grouped_cap + row_at_dst, pl.INT32)
                            pl.write(loc_locations, [loc_route // topk, loc_route % topk], encoded)
                loc_valid_locations = pl.set_validshape(loc_locations, loc_valid, INDEX_WIDTH)
                destinations = pl.store(loc_valid_locations, [loc_start, 0], destinations)

        return locations_done

    @pl.jit.inline(auto_scope=False)
    def plan_routes(
        indices: pl.Tensor,
        active_tokens: pl.Scalar[pl.INT32],
        hist: pld.DistributedTensor,
        block_ordinals: pl.Tensor,
        block_prefix: pl.Tensor,
        allocation: pl.Tensor,
        bases: pl.Tensor,
        slot_experts: pl.Tensor,
        edge_rows: pl.Tensor,
        destinations: pl.Tensor,
        home_groups: pl.Tensor,
        slot_groups: pl.Tensor,
        resident_slot: pl.Tensor,
        slot_schedule: pl.Tensor,
        resident_table: pld.DistributedTensor,
        rank: pl.Scalar[pl.INDEX],
        hist_base: pl.Scalar[pl.INDEX],
        layer_row_base: pl.Scalar[pl.INDEX],
        prefix_done: pl.Scalar[pl.TASK_ID],
        received: pl.Scalar[pl.TASK_ID],
        prev_plan_done: pl.Scalar[pl.TASK_ID],
    ):
        """Choose the layout and encode the destination address of each source route."""
        if borrowing_enabled:
            plan_flags = pl.create_tensor([1, INDEX_WIDTH], dtype=pl.INT32)
            plan_done = moonep_plan_borrow(
                hist, hist_base, resident_slot, resident_table, layer_row_base,
                allocation, slot_experts, slot_schedule, plan_flags,
                received, prev_plan_done,
            )
            has_borrow = pl.read(plan_flags, [0, 0])
        else:
            plan_done = received
            has_borrow = pl.const(0, pl.INT32)
        layout_tids = pl.array.create(1, pl.TASK_ID)
        location_tids = pl.array.create(1, pl.TASK_ID)
        if has_borrow == 0:
            # The first token block's zero prefix holds the earlier ranks' route counts.
            identity_prior = block_prefix[0:1, 0:expert_width]
            identity_ready = _identity_plan(
                hist, bases, edge_rows, home_groups, slot_groups, identity_prior,
                rank, plan_done, prefix_done, hist_base,
            )
            identity_locations = _route_locations(
                indices, active_tokens, block_ordinals, block_prefix, bases, destinations, identity_prior,
                rank, identity=True, name_hint="moonep_identity_locations",
            )
            layout_tids[0] = identity_ready
            location_tids[0] = identity_locations
        else:
            borrowed_layout, lookup = _borrowed_layout(
                hist, allocation, bases, slot_experts, edge_rows, home_groups, slot_groups,
                plan_done, rank, hist_base,
            )
            borrowed_locations = _route_locations(
                indices, active_tokens, block_ordinals, block_prefix, bases, destinations, lookup,
                rank, identity=False, name_hint="moonep_route_locations",
            )
            layout_tids[0] = borrowed_layout
            location_tids[0] = borrowed_locations
        return destinations, layout_tids[0], location_tids[0], plan_done, has_borrow

    return plan_routes


def _make_test(config: MoonEPConfig, steps: int = 1):
    """Exercise the same planner across consecutive dispatches with retained slot metadata."""
    ranks, capacity, topk = config.ranks, config.capacity, config.topk
    experts_per_rank, slots = config.experts_per_rank, config.slots
    expert_width, owner_width = config.expert_width, config.owner_width
    slot_width = config.slot_width
    signal_rows = MOONEP_SIGNAL_CHANNELS * ranks
    table_rows = config.cache_layers * ranks
    if not 1 <= steps <= INT32_MAX:
        raise ValueError("fixture epochs must fit positive INT32")
    if 4 * table_rows * slot_width > A3_VECTOR_BYTES:
        raise ValueError("fixture resident snapshot exceeds A3 vector memory")
    persist_slots = config.use_persist
    plan_routes = make_route_planner(config)

    @pl.jit
    def l2_route_plan(
        indices: pl.Tensor[[capacity, topk], pl.INT32],
        counts: pl.Tensor[[ranks], pl.INT32],
        initial_table: pl.Tensor[[table_rows, slot_width], pl.INT32],
        hist: pl.InOut[pld.DistributedTensor[[HIST_PAGES * ranks, expert_width], pl.INT32]],
        moonep_signals: pl.InOut[pld.DistributedTensor[[signal_rows, SIGNAL_WIDTH], pl.INT32]],
        residents: pl.InOut[pld.DistributedTensor[[table_rows, slot_width], pl.INT32]],
        allocation: pl.InOut[pl.Tensor[[ranks, ranks, owner_width], pl.INT32]],
        slot_experts: pl.InOut[pl.Tensor[[ranks, slot_width], pl.INT32]],
        slot_schedule: pl.InOut[pl.Tensor[[ranks, INDEX_WIDTH], pl.INT32]],
        bases: pl.Out[pl.Tensor[[ranks, expert_width], pl.INT32]],
        edge_rows: pl.Out[pl.Tensor[[ranks, INDEX_WIDTH], pl.INT32]],
        destinations: pl.Out[pl.Tensor[[capacity, INDEX_WIDTH], pl.INT32]],
        home_groups: pl.Out[pl.Tensor[[experts_per_rank, INDEX_WIDTH], pl.INT32]],
        slot_groups: pl.Out[pl.Tensor[[slots, INDEX_WIDTH], pl.INT32]],
        resident_table: pl.Out[pl.Tensor[[table_rows, slot_width], pl.INT32]],
        has_borrow: pl.Out[pl.Tensor[[1], pl.INT32]],
        rank: pl.Scalar[pl.INDEX],
        step: pl.Scalar[pl.INDEX],
    ) -> None:
        epoch = pl.cast(step + 1, pl.INT32)
        hist_base = pl.cast(epoch, pl.INDEX) % HIST_PAGES * ranks
        ready = pl.system.task_dummy(deps=[])
        active = pl.read(counts, [rank])
        ordinals, prefix, prefix_done, received = exchange_route_histogram(
            indices, active, hist, moonep_signals, rank, epoch, ranks, capacity, expert_width, topk, hist_base, ready,
        )

        layer_base = pl.const(table_rows - ranks, pl.INDEX)
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="moonep_fixture_seed") as seeded:
            if step == 0:
                seed = pl.load(initial_table, [0, 0], [table_rows, slot_width])
                pl.store(seed, [0, 0], residents)
        if persist_slots:
            resident_slot, loaded = load_resident_slots(residents, layer_base, ranks, slots, seeded)
        else:
            resident_slot = create_resident_slots(ranks, slots)
            loaded = seeded

        destinations, _layout, located, _planned, borrowed = plan_routes(
            indices, active, hist, ordinals, prefix,
            allocation, bases, slot_experts, edge_rows, destinations, home_groups, slot_groups,
            resident_slot, slot_schedule, residents,
            rank, hist_base, layer_base, prefix_done, received, loaded,
        )
        with pl.at(
            level=pl.Level.CORE_GROUP, name_hint="moonep_fixture_residents",
            deps=[seeded, located],
        ):
            saved = pl.load(residents, [0, 0], [table_rows, slot_width])
            pl.store(saved, [0, 0], resident_table)
            pl.write(has_borrow, [0], borrowed)
            pl.write(moonep_signals, [SIG_CLEAR * ranks + rank, 1], epoch)

        if step == steps - 1:
            clear_moonep_signals(moonep_signals, pl.cast(rank, pl.INT32), ranks)

    @pl.jit.host
    def l3_route_plan(
        indices: pl.Tensor[[ranks, capacity, topk], pl.INT32],
        counts: pl.Tensor[[ranks], pl.INT32],
        initial_table: pl.Tensor[[ranks, table_rows, slot_width], pl.INT32],
        allocation: pl.InOut[pl.Tensor[[steps, ranks, ranks, ranks, owner_width], pl.INT32]],
        slot_experts: pl.InOut[pl.Tensor[[steps, ranks, ranks, slot_width], pl.INT32]],
        slot_schedule: pl.InOut[pl.Tensor[[steps, ranks, ranks, INDEX_WIDTH], pl.INT32]],
        bases: pl.Out[pl.Tensor[[steps, ranks, ranks, expert_width], pl.INT32]],
        edge_rows: pl.Out[pl.Tensor[[steps, ranks, ranks, INDEX_WIDTH], pl.INT32]],
        destinations: pl.Out[pl.Tensor[[steps, ranks, capacity, INDEX_WIDTH], pl.INT32]],
        home_groups: pl.Out[pl.Tensor[[steps, ranks, experts_per_rank, INDEX_WIDTH], pl.INT32]],
        slot_groups: pl.Out[pl.Tensor[[steps, ranks, slots, INDEX_WIDTH], pl.INT32]],
        resident_table: pl.Out[pl.Tensor[[steps, ranks, table_rows, slot_width], pl.INT32]],
        has_borrow: pl.Out[pl.Tensor[[steps, ranks, 1], pl.INT32]],
    ) -> None:
        hist_buffer = pld.alloc_window_buffer([HIST_PAGES * ranks, expert_width], dtype=pl.INT32)
        signals_buffer = pld.alloc_window_buffer([signal_rows, SIGNAL_WIDTH], dtype=pl.INT32)
        resident_buffer = pld.alloc_window_buffer([table_rows, slot_width], dtype=pl.INT32)
        for step in pl.range(steps):
            for rank in pl.range(pld.world_size()):
                hist = pld.window(hist_buffer, [HIST_PAGES * ranks, expert_width], dtype=pl.INT32)
                moonep_signals = pld.window(signals_buffer, [signal_rows, SIGNAL_WIDTH], dtype=pl.INT32)
                residents = pld.window(resident_buffer, [table_rows, slot_width], dtype=pl.INT32)
                l2_route_plan(
                    indices[rank], counts, initial_table[rank], hist, moonep_signals, residents,
                    allocation[step, rank], slot_experts[step, rank], slot_schedule[step, rank], bases[step, rank],
                    edge_rows[step, rank], destinations[step, rank], home_groups[step, rank], slot_groups[step, rank],
                    resident_table[step, rank], has_borrow[step, rank],
                    rank, step, device=rank,
                )

    return l3_route_plan


class _Move(NamedTuple):
    dst: int
    expert: int
    rows: int
    sender: int
    src_slot: int


def _pick_rows(available, numerator, divisor, room, threshold, whole_slack):
    """Return the closest whole expert or tile-aligned split, with whole experts winning ties."""
    if not available:
        return None
    ROW_TILE = EXPERT_ROW_TILE
    target = numerator // divisor
    choices = [
        (abs(rows * divisor - numerator), 0, expert, rows)
        for expert, rows in available.items()
        if threshold <= rows <= min(room, target + whole_slack)
    ]
    biggest = min(available, key=lambda e: (-available[e], e))
    high = min(room, available[biggest]) // ROW_TILE * ROW_TILE
    low = align_up(threshold, ROW_TILE)
    if high >= low:
        rounded = (target + ROW_TILE // 2) // ROW_TILE * ROW_TILE
        split = min(high, max(low, rounded))
        choices.append((abs(split * divisor - numerator), 1, biggest, split))
    if not choices:
        return None
    _, _, expert, rows = min(choices)
    return expert, rows


def _allocate(hist, config: MoonEPConfig, resident_slot=None):
    """Return per-owner quotas and the exact accepted prefix of the migration log."""
    import torch

    ranks, width = config.ranks, config.experts_per_rank
    counts = hist[:, :ranks * width].tolist()
    remaining = [sum(column) for column in zip(*counts)]
    homes = [range(rank * width, (rank + 1) * width) for rank in range(ranks)]
    finish = [sum(remaining[e] for e in home) for home in homes]
    initial_peak = max(finish)
    allocation = torch.zeros((ranks, ranks, width), dtype=torch.int32)
    for rank in range(ranks):
        allocation[rank, rank] = torch.tensor(remaining[rank * width:(rank + 1) * width], dtype=torch.int32)
    if not config.borrowing_enabled or not initial_peak:
        return allocation, []

    cache = resident_slot.tolist() if resident_slot is not None else [[SLOT_EMPTY] * config.slots for _ in homes]
    threshold = max(1, config.min_copy_rows)
    hit_gain = config.hit_gain
    whole_slack = config.policy.whole_slack_rows
    hit_min = max(1, hit_gain)
    spread = initial_peak - min(finish)
    cold_ok = max(remaining) >= threshold and spread >= config.cold_spread
    has_hit = any(e >= 0 and remaining[e] >= hit_min for row in cache for e in row)
    if not cold_ok and not (spread >= hit_gain and has_hit):
        return allocation, []

    footprint = [sum(align_up(remaining[e], EXPERT_ROW_TILE) for e in home) for home in homes]
    fanout = [0] * ranks
    sending = set()
    cold_receivers = set()
    foreign = [{} for _ in homes]
    moves = []
    accepted = 0
    best_peak = initial_peak

    def holders(donor, expert):
        yield donor, SLOT_EMPTY
        if config.use_relay:
            for owner, row in enumerate(cache):
                if owner != donor and owner not in cold_receivers and expert in row:
                    yield owner, row.index(expert)

    def cold_start(dst, load):
        penalty = config.evict_penalty if SLOT_EMPTY not in cache[dst][:config.slots] else 0
        return max(finish[dst], config.effective_arrival_rows * (load + 1) + penalty)

    def select_receivers(donor, peak):
        hot = max(homes[donor], key=remaining.__getitem__)
        loads = sorted(fanout[owner] for owner, _ in holders(donor, hot))
        next_load = min(loads[0] + 1, loads[1]) if len(loads) > 1 else loads[0] + 1
        hits = {}
        warm = []
        for dst, start in enumerate(finish):
            if dst == donor or dst in sending or start >= peak:
                continue
            free = len(foreign[dst]) < config.slots
            reusable = [
                e for e in cache[dst]
                if e in homes[donor] and remaining[e] >= hit_min and (free or e in foreign[dst])
            ]
            if not reusable and (not cold_ok or not free or dst in cold_receivers):
                continue
            hits[dst] = reusable
            for slot, e in enumerate(reusable):
                room = config.grouped_cap - footprint[dst]
                chosen = _pick_rows({e: remaining[e]}, peak - start, 2, room, hit_min, whole_slack)
                if chosen is not None:
                    _, rows = chosen
                    cost = max(peak - rows, start + rows)
                    if cost < peak:
                        warm.append((cost, -counts[dst][e], dst, slot, e, rows))

        peers = []
        load = loads[0]
        for _ in range(MOVES_PER_ROUND):
            choices = []
            for dst, reusable in hits.items():
                start = finish[dst]
                if reusable:
                    affinity = max(counts[dst][e] for e in reusable)
                else:
                    if load >= config.max_donor_fanout:
                        continue
                    start = cold_start(dst, load)
                    affinity = counts[dst][hot]
                if start < peak:
                    choices.append((start, not reusable, -affinity, dst))
            if not choices:
                break
            start, cold, _, dst = min(choices)
            peers.append((dst, start, hits.pop(dst)))
            if cold:
                load = next_load
        return peers, min(warm, default=None)

    def propose(donor, peak, peers):
        left = peak
        cost = 0
        proposal = []
        reserved = fanout.copy()
        reserved_receivers = {dst for dst, _, hits in peers if not hits}
        for leg, (dst, start, hits) in enumerate(peers):
            numerator, divisor = left - start, 2
            if len(peers) == 2 and leg == 0:
                numerator, divisor = peak + peers[1][1] - 2 * start, 3
            available = {}
            sources = {}
            for expert in hits or homes[donor]:
                rows = remaining[expert]
                if proposal and expert == proposal[0].expert:
                    rows -= proposal[0].rows
                if hits:
                    sources[expert] = SLOT_EMPTY, SLOT_EMPTY
                else:
                    candidates = [
                        (reserved[owner], owner == donor, owner, slot)
                        for owner, slot in holders(donor, expert)
                        if owner not in reserved_receivers and reserved[owner] < config.max_donor_fanout
                    ]
                    if not candidates:
                        continue
                    _, _, sender, slot = min(candidates)
                    sources[expert] = sender, slot
                available[expert] = rows
            room = config.grouped_cap - footprint[dst]
            chosen = _pick_rows(available, numerator, divisor, room, hit_min if hits else threshold, whole_slack)
            if chosen is None:
                return peak, []
            expert, rows = chosen
            sender, slot = sources[expert]
            actual_start = finish[dst]
            if sender >= 0:
                actual_start = cold_start(dst, reserved[sender])
                reserved[sender] += 1
            proposal.append(_Move(dst, expert, rows, sender, slot))
            left -= rows
            cost = max(cost, actual_start + rows)
        return max(cost, left), proposal

    for _ in range(ranks):
        peak = max(finish)
        donors = [
            rank for rank, home in enumerate(homes)
            if finish[rank] == peak and not foreign[rank] and max(remaining[e] for e in home) >= hit_min
        ]
        if not donors:
            break
        donor = donors[0]
        peers, warm = select_receivers(donor, peak)
        cost, proposal = peak, []
        for size in range(1, len(peers) + 1):
            new_cost, candidate = propose(donor, peak, peers[:size])
            if new_cost < cost:
                cost, proposal = new_cost, candidate
        if warm and warm[0] <= cost:
            _, _, dst, _, expert, rows = warm
            proposal = [_Move(dst, expert, rows, SLOT_EMPTY, SLOT_EMPTY)]
        if not proposal:
            break

        sending.add(donor)
        for dst, expert, rows, sender, _slot in proposal:
            actual_start = finish[dst]
            if sender >= 0:
                actual_start = cold_start(dst, fanout[sender])
                sending.add(sender)
                cache[dst].append(expert)
                cold_receivers.add(dst)
                fanout[sender] += 1
            old = foreign[dst].get(expert, 0)
            foreign[dst][expert] = old + rows
            footprint[dst] += align_up(old + rows, EXPERT_ROW_TILE) - align_up(old, EXPERT_ROW_TILE)
            remaining[expert] -= rows
            finish[donor] -= rows
            finish[dst] = actual_start + rows
        moves.extend(proposal)
        after = max(finish)
        gain = initial_peak - after
        if after < best_peak and (gain > config.admission_margin or (not any(fanout) and gain >= hit_gain)):
            accepted = len(moves)
            best_peak = after

    moves = moves[:accepted]
    for dst, expert, rows, _sender, _slot in moves:
        owner, local = divmod(expert, width)
        allocation[owner, owner, local] -= rows
        allocation[owner, dst, local] += rows
    return allocation, moves


def _slot_plan(moves, config: MoonEPConfig, resident_slot):
    """Place accepted cold fills and warm groups, updating decoded physical slots in place."""
    import torch

    ranks = config.ranks
    table = torch.full((ranks, config.slot_width), SLOT_EMPTY, dtype=torch.int32)
    schedule = torch.full((ranks, INDEX_WIDTH), SLOT_EMPTY, dtype=torch.int32)
    original = resident_slot.tolist()
    fanout = [0] * ranks
    for dst in range(ranks):
        cached = original[dst]
        cold = None
        slots = table[dst, :config.slots]
        for move in moves:
            if move.dst != dst:
                continue
            if move.expert in cached:
                slots[cached.index(move.expert)] = move.expert
            elif move.sender >= 0:
                if cold is not None:
                    raise ValueError("a destination can accept only one cold expert")
                cold = move
        if cold is not None:
            free = [slot for slot, expert in enumerate(slots.tolist()) if expert == SLOT_EMPTY]
            if not free:
                raise ValueError("no slot left for the cold expert")
            slot = min(free, key=lambda s: cached[s] != SLOT_EMPTY)
            if cold.src_slot >= 0:
                if not config.use_relay or original[cold.sender][cold.src_slot] != cold.expert:
                    raise ValueError("relay source does not hold the scheduled expert")
            elif cold.sender != cold.expert // config.experts_per_rank:
                raise ValueError("home transfer has the wrong sender")
            fanout[cold.sender] += 1
            if fanout[cold.sender] > config.max_donor_fanout:
                raise ValueError("scheduled weight copies exceed sender fanout")
            slots[slot] = cold.expert
            schedule[dst, SCHED_DONOR] = cold.sender
            schedule[dst, SCHED_COLD_SLOT] = slot
            schedule[dst, SCHED_SRC_SLOT] = cold.src_slot
            resident_slot[dst, slot] = cold.expert
        schedule[dst, SCHED_HAS_WORK] = int(bool((slots >= 0).any()))
    for move in moves:
        if move.src_slot >= 0 and schedule[move.sender, SCHED_COLD_SLOT] >= 0:
            raise ValueError("a cold receiver cannot relay its resident weights")
    return table, schedule


def _route_reference(routes, allocation, table, config):
    """Pack aligned groups and fill receiver demand from the ordered list of excess routes."""
    import torch

    ranks, width, grouped_cap = config.ranks, config.experts_per_rank, config.grouped_cap
    bases = torch.full((ranks, config.expert_width), SLOT_EMPTY, dtype=torch.int32)
    for dst in range(ranks):
        base = 0
        home = range(dst * width, (dst + 1) * width)
        for expert in [*home, *table[dst, table[dst] >= 0].tolist()]:
            owner, local = divmod(expert, width)
            rows = int(allocation[owner, dst, local])
            if rows:
                bases[dst, expert] = base
                base += align_up(rows, EXPERT_ROW_TILE)
        if base > grouped_cap:
            raise ValueError("group allocation exceeds the receive window")

    locations = [[SLOT_EMPTY] * (config.capacity * INDEX_WIDTH) for _ in range(ranks)]
    edges = [[0] * INDEX_WIDTH for _ in range(ranks)]
    starts = bases.tolist()
    for expert, sources in enumerate(routes):
        owner, local = divmod(expert, width)
        quota = allocation[owner, :, local].tolist()
        # Home-only groups keep source order. Split groups keep local rows first.
        kept = [0] * ranks
        if quota[owner] != sum(map(len, sources)):
            kept = [min(len(positions), quota[src]) for src, positions in enumerate(sources)]
        excess = []
        for src, positions in enumerate(sources):
            base = src * grouped_cap + starts[src][expert]
            edges[src][src] += kept[src]
            for row, position in enumerate(positions[:kept[src]]):
                locations[src][position] = base + row
            excess.extend((src, position) for position in positions[kept[src]:])
        cursor = 0
        for dst, assigned in enumerate(quota):
            base = dst * grouped_cap + starts[dst][expert] + kept[dst]
            demand = assigned - kept[dst]
            for row, (src, position) in enumerate(excess[cursor:cursor + demand]):
                locations[src][position] = base + row
                edges[src][dst] += 1
            cursor += demand
        if cursor != len(excess):
            raise ValueError("expert demand does not exhaust excess routes")
    addresses = torch.tensor(locations, dtype=torch.int32).reshape(ranks, config.capacity, INDEX_WIDTH)
    return bases, torch.tensor(edges, dtype=torch.int32), addresses


def _reference_routes(indices, counts, config: MoonEPConfig):
    """Collect source positions and histogram rows for a token wave."""
    import torch

    ranks, width = config.ranks, config.experts_per_rank
    routes = [[[] for _ in range(ranks)] for _ in range(ranks * width)]
    for src, active in enumerate(counts):
        for token, choices in enumerate(indices[src, :active].tolist()):
            for k, expert in enumerate(choices):
                routes[expert][src].append(token * INDEX_WIDTH + k)
    hist = torch.tensor([[len(group[src]) for group in routes] for src in range(ranks)], dtype=torch.int32)
    return routes, hist


def _golden(tensors, config: MoonEPConfig, case=None):
    """Validate every replica of the plan and the persistent expert-ID-plus-one table."""
    import torch

    ranks, width, slots = config.ranks, config.experts_per_rank, config.slots
    routes, hist = _reference_routes(tensors["indices"], tensors["counts"].tolist(), config)
    home_ids = torch.arange(ranks * width).reshape(ranks, width)
    saved = tensors["initial_table"][0].clone()
    layer = saved[-ranks:, :slots]
    for step in range(tensors["has_borrow"].shape[0]):
        resident = layer - 1 if config.use_persist else torch.full_like(layer, SLOT_EMPTY)
        allocation, moves = _allocate(hist, config, resident)
        table, schedule = _slot_plan(moves, config, resident)
        if config.use_persist:
            layer.copy_(resident + 1)
        bases, edges, destinations = _route_reference(routes, allocation, table, config)
        # Identity leaves the three borrow-only InOut buffers at their initial zeros.
        if moves:
            tensors["allocation"][step, :, :, :, :width] = allocation
            tensors["slot_experts"][step].copy_(table)
            tensors["slot_schedule"][step].copy_(schedule)
        tensors["bases"][step].copy_(bases)
        tensors["edge_rows"][step].copy_(edges)
        tensors["destinations"][step].copy_(destinations)
        for name, bank in (("home_groups", home_ids), ("slot_groups", table[:, :slots])):
            groups = tensors[name][step].zero_()
            dst, group = torch.where(bank >= 0)
            expert = bank[dst, group].long()
            groups[dst, group, 0] = bases[dst, expert].clamp_min(0)
            groups[dst, group, 1] = allocation[expert // width, dst, expert % width]
        tensors["resident_table"][step].copy_(saved)
        tensors["has_borrow"][step].fill_(int(bool(moves)))

        if not config.borrowing_enabled:
            if moves:
                raise ValueError("disabled borrowing must preserve home quotas")
            continue
        if case == "balanced" and config.min_copy_rows == 512 and moves:
            raise ValueError("balanced routes must stay on their home ranks")
        if case == "skewed" and config.min_copy_rows == 512 and config.arrival_rows == 0 and not moves:
            raise ValueError("skewed routes must trigger a cold transfer")
        if case == "eviction" and config.min_copy_rows == 64 and config.arrival_rows == 0:
            if not moves or moves[0].dst != 2:
                raise ValueError("expected an empty slot ahead of the full persistent cache on rank 1")
        if case == "sender-cost" and config.min_copy_rows == 0 and config.arrival_rows == 48:
            expected = [_Move(3, 0, 64, -1, -1), _Move(1, 0, 32, 3, 0), _Move(2, 2, 32, 0, -1)]
            if moves != expected:
                raise ValueError(f"expected a warm move followed by two independent senders, got {moves}")
        if config.min_copy_rows == 0 and config.arrival_rows == 0:
            if case == "multi-donor" and len({m.expert // width for m in moves}) < 2:
                raise ValueError("multi-donor fixture requires two donating ranks")
            if case == "persistent":
                if step == 0 and not any(m.sender >= 0 for m in moves):
                    raise ValueError("first step did not populate the resident table")
                if step > 0 and not any(m.sender == SLOT_EMPTY for m in moves):
                    raise ValueError("second step did not reuse a resident expert")
            if case == "relay":
                if schedule[1, SCHED_DONOR] != 3 or schedule[1, SCHED_SRC_SLOT] != 1:
                    raise ValueError("expected the second cold leg to relay rank 3's cached expert")
                if schedule[2, SCHED_DONOR] != 0 or int(table[2, 0]) != 0:
                    raise ValueError("first whole-expert move did not exhaust the home donor's fanout")
            if case == "rollback" and moves != [_Move(2, width, 64, 1, SLOT_EMPTY)]:
                raise ValueError("expected only the first move to survive the tied peak")


def _specs(config: MoonEPConfig, case, steps=1):
    import torch
    from golden import TensorSpec

    ranks, capacity, topk, width = config.ranks, config.capacity, config.topk, config.experts_per_rank
    experts = ranks * width
    counts = torch.tensor([max(0, capacity - r) for r in range(ranks)], dtype=torch.int32)
    ids = torch.full((ranks, capacity, topk), SLOT_EMPTY, dtype=torch.int32)
    initial = torch.zeros((ranks, config.cache_layers * ranks, config.slot_width), dtype=torch.int32)
    if config.cache_layers > 1:
        initial[:, 0, 0] = width + 1
    if case == "eviction":
        # Rank 1 has the most local routes but no empty slot.
        counts[:] = torch.tensor([300, 400, 350, 350], dtype=torch.int32)
        ids.fill_(0)
        initial[:, -ranks + 1, 0] = 3 * width + 1
    elif case == "sender-cost":
        # Only expert 0 has a relay. Sending experts 1 and 2 from home costs two arrivals.
        counts[:] = torch.tensor([96, 64, 32, 56], dtype=torch.int32)
        for src, expert in enumerate((0, 1, 2, 3 * width)):
            ids[src, :counts[src], 0] = expert
        initial[:, -1, 0] = 1
    elif case == "rollback":
        # Moving 64 rows to rank 2 leaves a tie. A further move to rank 3 leaves the peak unchanged.
        counts[:] = torch.tensor([64, 112, 0, 0], dtype=torch.int32)
        ids[0, :64, 0] = 0
        ids[1, :112, 0] = width
    elif case == "relay":
        # Home quotas [103, 103, 104]. The second leg must skip expert 1 after expert 0 uses the home copy.
        counts[:] = torch.tensor([128, 128, 128, 96], dtype=torch.int32)
        for src, rows in enumerate((103, 103, 104, 0)):
            ids[src, :rows, 0] = src
            ids[src, rows:counts[src], 0] = 3 * width
        initial[:, -1, 1] = 2 + 1
    else:
        rng = torch.Generator().manual_seed(2412)
        k = torch.arange(topk)
        for src, active in enumerate(counts.tolist()):
            for token in range(active):
                if case == "balanced":
                    selected = ((token + src * capacity) * topk + k) % experts
                elif case == "multi-donor":
                    selected = (k % 2) * width + (token + k // 2) % width
                elif case == "persistent":
                    selected = k
                else:
                    size = experts if case == "uniform" or token % 5 >= 3 else max(topk, width)
                    selected = torch.randperm(size, generator=rng)[:topk]
                ids[src, token] = selected

    replicated = [steps, ranks, ranks]
    return [
        TensorSpec("indices", list(ids.shape), torch.int32, init_value=ids),
        TensorSpec("counts", [ranks], torch.int32, init_value=counts),
        TensorSpec("initial_table", list(initial.shape), torch.int32, init_value=initial),
        TensorSpec("allocation", [*replicated, ranks, config.owner_width], torch.int32),
        TensorSpec("slot_experts", [*replicated, config.slot_width], torch.int32),
        TensorSpec("slot_schedule", [*replicated, INDEX_WIDTH], torch.int32),
        TensorSpec("bases", [*replicated, config.expert_width], torch.int32),
        TensorSpec("edge_rows", [*replicated, INDEX_WIDTH], torch.int32),
        TensorSpec("destinations", [steps, ranks, capacity, INDEX_WIDTH], torch.int32),
        TensorSpec("home_groups", [steps, ranks, width, INDEX_WIDTH], torch.int32),
        TensorSpec("slot_groups", [steps, ranks, config.slots, INDEX_WIDTH], torch.int32),
        TensorSpec("resident_table", [steps, *initial.shape], torch.int32),
        TensorSpec("has_borrow", [steps, ranks, 1], torch.int32),
    ]


def _check_config_boundaries():
    from dataclasses import replace

    cfg = MoonEPConfig(capacity=1024, ranks=16, experts_per_rank=16, topk=6)

    def expect_invalid(message="", **invalid):
        try:
            replace(cfg, **invalid)
        except ValueError as error:
            if message not in str(error):
                raise
        else:
            raise ValueError(f"MoonEPConfig accepted invalid settings {invalid}")

    for invalid in (
        dict(capacity=0), dict(ranks=INDEX_WIDTH + 1), dict(experts_per_rank=0), dict(topk=INDEX_WIDTH + 1),
        dict(slots=0), dict(workers_per_slot=ROW_WORKERS + 1), dict(num_layers=0),
        dict(max_donor_fanout=0), dict(min_copy_rows=-1), dict(arrival_rows=-1), dict(capacity=1 << 30),
    ):
        expect_invalid(**invalid)
    expect_invalid("enable_borrow", enable_borrow=1)
    expect_invalid("physical slot", num_layers=INT32_MAX // cfg.ranks + 1)
    expect_invalid("thresholds", min_copy_rows=INT32_MAX // 2)
    expect_invalid("split arithmetic", ranks=2, capacity=INT32_MAX // (3 * 2 * cfg.topk) + 1)
    last_arrival = (INT32_MAX - cfg.evict_penalty) // cfg.max_donor_fanout
    replace(cfg, arrival_rows=last_arrival)
    expect_invalid("arrival cost", arrival_rows=last_arrival + 1)
    # EP16 x 80 fits the balance tile but exceeds the simultaneous quotas and directory budget.
    expect_invalid("route edges", experts_per_rank=80)
    # EP16 fits 148 cache tiles per rank, including the extra candidate after the physical slots.
    cache_entries = 148 * INDEX_WIDTH
    replace(cfg, slots=cache_entries - 1)
    expect_invalid("balance", slots=cache_entries)
    disabled = replace(cfg, enable_borrow=False, num_layers=2)
    if disabled.borrowing_enabled or disabled.use_relay or disabled.use_persist or disabled.cache_layers != 1:
        raise ValueError("disabled borrowing must use one transient bank without relay")


_DEFAULT_CUTOFFS = {"balanced": 512, "skewed": 512, "persistent": 0}
_EP4_CUTOFFS = {"relay": 0, "rollback": 0, "eviction": 64, "sender-cost": 0}


def _fixture_config(ep, case, cutoff, arrival_rows, enable_borrow=True):
    if case in _EP4_CUTOFFS:
        if case == "sender-cost":
            arrival_rows = arrival_rows or 48
        return MoonEPConfig(
            capacity=400 if case == "eviction" else 128, ranks=ep, experts_per_rank=4, topk=1,
            slots=2 if case == "relay" else 1, enable_borrow=enable_borrow,
            min_copy_rows=cutoff, max_donor_fanout=2 if case == "sender-cost" else 1,
            arrival_rows=arrival_rows, num_layers=2,
        )
    persistent = case == "persistent"
    return MoonEPConfig(
        capacity=1024 if case == "skewed" else 72, ranks=ep, experts_per_rank=16, topk=6, slots=3,
        min_copy_rows=cutoff, max_donor_fanout=1 if case == "multi-donor" else 2,
        arrival_rows=arrival_rows, enable_borrow=enable_borrow,
        persist_slots=persistent, enable_relay=persistent, num_layers=2 if persistent else 1,
    )


if __name__ == "__main__":
    import argparse
    from functools import partial

    from golden import run
    from pypto.ir import DistributedConfig

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-p", "--platform", choices=("a2a3",), default="a2a3")
    parser.add_argument("--ep", type=int, choices=(2, 4, 8, 16))
    parser.add_argument("-d", "--device")
    cases = ("uniform", *_DEFAULT_CUTOFFS, "multi-donor", *_EP4_CUTOFFS)
    parser.add_argument("--case", choices=cases)
    parser.add_argument("--min-copy-rows", type=int)
    parser.add_argument("--disable-borrow", action="store_true")
    parser.add_argument("--arrival-rows", "--moonep-arrival-rows", type=int, default=0)
    parser.add_argument("--sim", action="store_true")
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()
    _check_config_boundaries()
    if args.ep:
        sizes = (args.ep,)
    elif args.device:
        sizes = (len(args.device.split(",")),)
    elif args.case in ("multi-donor", *_EP4_CUTOFFS):
        sizes = (4,)
    elif args.case is None and (args.sim or args.compile_only):
        sizes = (2, 4)
    else:
        sizes = (2,)
    for ep in sizes:
        devices = list(range(ep)) if args.device is None else list(map(int, args.device.split(",")))
        if ep not in (2, 4, 8, 16) or len(devices) != ep or len(set(devices)) != ep or min(devices) < 0:
            parser.error("--device requires one distinct nonnegative device ID per EP rank")
        fixtures = _DEFAULT_CUTOFFS.copy() if ep == sizes[0] else {}
        if ep >= 4:
            fixtures["multi-donor"] = 0
        if ep == 4:
            fixtures.update(_EP4_CUTOFFS)
        if args.case is not None:
            fixtures = {args.case: fixtures.get(args.case, 0)}
        if args.case in _EP4_CUTOFFS and ep != 4:
            parser.error(f"--case {args.case} requires EP4")
        if args.case == "multi-donor" and ep < 4:
            parser.error("--case multi-donor requires at least four ranks")
        for case, cutoff in fixtures.items():
            if args.min_copy_rows is not None:
                cutoff = args.min_copy_rows
            cfg = _fixture_config(ep, case, cutoff, args.arrival_rows, enable_borrow=not args.disable_borrow)
            steps = 2 if case == "persistent" else 1
            print(f"EP{ep} {case} min_copy_rows={cutoff} borrow={cfg.borrowing_enabled}", flush=True)
            result = run(
                fn=_make_test(cfg, steps),
                specs=_specs(cfg, case, steps),
                golden_fn=partial(_golden, config=cfg, case=case),
                atol=0,
                rtol=0,
                compile_only=args.compile_only,
                config=dict(
                    backend_type=args.platform, execution_mode=args.sim,
                    distributed_config=DistributedConfig(device_ids=devices, num_sub_workers=0),
                ),
            )
            if not result.passed:
                raise SystemExit(result.error or 1)
