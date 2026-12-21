# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Shared Host utilities, metadata lowering, and validation helpers."""

import errno
import hashlib
import os
from contextlib import suppress
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

import config as C
from config import BLOCK_SIZE, FLASH as M


DECODE_FIXTURE_PREFIX = 8192


def materialize_kernel_source(text: str, *dependencies: Path) -> Path:
    """Cache an extern entry by its compile-time defines and included kernel sources."""
    digest = hashlib.sha256(text.encode())
    for path in dependencies:
        digest.update(path.name.encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    key = digest.hexdigest()

    def publish(directory: Path) -> Path:
        source = directory / "entry.cpp"
        if source.is_file():
            return source
        directory.mkdir(parents=True, exist_ok=True)
        temporary_path = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as temporary:
                temporary_path = Path(temporary.name)
                temporary.write(text)
            temporary_path.replace(source)
        finally:
            if temporary_path is not None:
                with suppress(OSError):
                    temporary_path.unlink(missing_ok=True)
        return source

    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache").resolve()
    try:
        return publish(cache / "pypto-lib" / "native_sources" / key)
    except OSError as error:
        if error.errno not in (errno.EACCES, errno.EPERM, errno.EROFS):
            raise
        build_root = Path(os.environ.get("PYPTO_PROG_BUILD_DIR") or "build_output").resolve()
        return publish(build_root / "native_sources" / key)


def forward_replay_weight_shapes(runtime_dir):
    """Read tensor shapes from a saved distributed forward before specializing its inputs."""
    from pypto.ir.distributed_compiled_program import DistributedCompiledProgram

    compiled = DistributedCompiledProgram.from_dir(runtime_dir)
    parameters, _, _ = compiled._get_metadata()
    return {p.name.removesuffix("__ssa_v0"): tuple(p.shape) for p in parameters if p.shape is not None}


def parse_prefill_groups(value):
    """Parse comma-separated request values, with semicolons separating DP groups."""
    import argparse

    try:
        return [[int(item) for item in group.split(",")] for group in value.split(";")]
    except ValueError as error:
        raise argparse.ArgumentTypeError("use comma-separated integers and semicolons between DP groups") from error


def prefill_index_validation_cases(args, ratio, *, reindex=False):
    """Exercise score-dependent TopK in the default prefill index validations."""
    import copy
    import sys

    # CI supplies only the platform and device. A requested workload, capture,
    # saved fixture, or benchmark must run exactly the selected invocation.
    explicit = any(arg.startswith("--") and arg.partition("=")[0] not in ("--platform", "--device")
                   for arg in sys.argv[1:])
    benchmark = os.environ.get("PYPTO_BENCH", "").strip() not in ("", "0", "false", "False")
    if explicit or benchmark:
        return [args]

    scored = copy.copy(args)
    if reindex:
        # Both requests must discard candidates, including after alternating blocks are removed.
        scored.query_lens = [[1, 7]]
        scored.start_pos = [[2 * M.index_topk, 4 * M.index_topk]]
        scored.sparse_pool = True
        # Several equally scored pages force DeepSelect to break ties across its shuffled scan.
        tied = copy.copy(args)
        tied.query_lens = [[1]]
        tied.start_pos = [[8193]]
        tied.tied_scores = True
        return [args, scored, tied]
    scored.query_lens = [[8]]
    if ratio == 2:
        scored.start_pos = [[ratio * (M.index_topk + 32)]]
        single = copy.copy(scored)
        single.query_lens = [[1]]
        # The first C2A chunk maps keys. The four live rows in the next chunk score.
        mixed = copy.copy(args)
        mapping_rows = ratio * M.index_topk
        mixed.tokens = 2 * mapping_rows
        mixed.query_lens = [[mapping_rows + 4]]
        mixed.start_pos = [[0]]
        return [args, scored, single, mixed]
    # C1A Full must drop lower-scoring blocks while retaining the newest one.
    scored.start_pos = [[M.candidate_topk_blocks * M.candidate_block_size + 128]]
    return [args, scored]


def prefill_batch_layout(args):
    """Resolve independent per-DP request lengths and absolute starting positions."""
    lengths = getattr(args, "query_lens", None)
    counts = getattr(args, "dp_tokens", None)
    if lengths is None:
        counts = counts if counts is not None else [args.tokens] * args.dp
        requests = getattr(args, "requests", 1)
        if requests < 1 or len(counts) != args.dp:
            raise ValueError("requests must be positive and dp-tokens must contain one count per DP")
        lengths = [[count // requests + (index < count % requests) for index in range(requests)] for count in counts]
    elif len(lengths) == 1:
        lengths = lengths * args.dp
    if len(lengths) != args.dp or any(not group for group in lengths):
        raise ValueError("query-lens must provide one nonempty request list per DP, or one list to broadcast")
    if counts is not None and [sum(group) for group in lengths] != list(counts):
        raise ValueError("dp-tokens must equal the sum of query-lens in each DP")
    if any(n < 0 for group in lengths for n in group) or any(sum(group) > args.tokens for group in lengths):
        raise ValueError("request lengths must be nonnegative and fit the per-DP token capacity")
    if C.CP_SIZE > 1 and any(len(group) != 1 for group in lengths):
        raise ValueError("CP > 1 requires one prefill request per DP group")
    starts = getattr(args, "start_pos", None)
    if starts is None:
        starts = [[127 if getattr(args, "case", "normal") == "prefix" else 0] * len(group) for group in lengths]
    elif len(starts) == 1:
        starts = starts * args.dp
    if len(starts) != args.dp or any(len(p) != len(q) for p, q in zip(starts, lengths)):
        raise ValueError("start-pos must match each DP group's request list")
    if any(p < 0 or p + n > M.max_position_embeddings for ps, ns in zip(starts, lengths) for p, n in zip(ps, ns)):
        raise ValueError("each request must fit max_position_embeddings")
    return lengths, starts


def prefill_fixture_lengths(lengths, tokens):
    """Append physical padding to the final request in a packed fixture."""
    padded = list(lengths)
    padded[-1] += tokens - sum(padded)
    return padded


def prefill_window_pages(lengths, starts):
    """Count the paged SWA fixture's retained and current rows, including its spare page."""
    return 1 + sum((p + n + 128) // 128 - max(0, p - 127) // 128 + 1 for p, n in zip(starts, lengths))


def packed_query_lengths(tokens, requests, query_lens=None):
    """Use explicit request lengths or a balanced packed token split."""
    if query_lens is None:
        return [tokens // requests + (index < tokens % requests) for index in range(requests)]
    if len(query_lens) != requests or sum(query_lens) != tokens or any(length < 0 for length in query_lens):
        raise ValueError("query_lens must contain one nonnegative length per request and sum to tokens")
    return list(query_lens)


def paged_slots(
    positions: torch.Tensor,
    request_ids: torch.Tensor,
    block_table: torch.Tensor,
    storage_block_size: int = BLOCK_SIZE,
    logical_divisor: int = 1,
    publish_only_complete: bool = False,
    *, rolling: bool = False,
) -> torch.Tensor:
    """Map logical token positions to flattened physical cache rows."""
    if positions.ndim != 1 or request_ids.shape != positions.shape or block_table.ndim != 2:
        raise ValueError("positions/request_ids must be matching vectors and block_table must be a matrix")
    if storage_block_size <= 0 or logical_divisor <= 0:
        raise ValueError("storage_block_size and logical_divisor must be positive")
    if any(value.dtype not in (torch.int32, torch.int64) for value in (positions, request_ids, block_table)):
        raise ValueError("positions, request_ids and block_table must contain integer indices")
    publish = torch.ones_like(positions, dtype=torch.bool)
    if publish_only_complete and logical_divisor > 1:
        publish = (positions + 1).remainder(logical_divisor) == 0
    slots = torch.full_like(positions, -1, dtype=torch.int64)
    logical = torch.div(positions[publish], logical_divisor, rounding_mode="floor")
    logical_block = torch.div(logical, storage_block_size, rounding_mode="floor")
    if rolling:
        logical_block = logical_block.remainder(block_table.shape[1])
    offset = logical.remainder(storage_block_size)
    active_requests = request_ids[publish]
    if bool(((active_requests < 0) | (active_requests >= block_table.shape[0])).any()):
        raise ValueError("published request id is outside the block table")
    if bool(((logical_block < 0) | (logical_block >= block_table.shape[1])).any()):
        raise ValueError("block table does not cover a required logical page")
    physical = block_table[request_ids[publish].to(torch.long), logical_block.to(torch.long)]
    if bool((physical < 0).any()):
        raise ValueError("required logical page has no physical allocation")
    slots[publish] = physical.to(torch.int64) * storage_block_size + offset.to(torch.int64)
    return slots


def window_metadata(
    positions: torch.Tensor,
    request_ids: torch.Tensor,
    block_table: torch.Tensor,
    window: int = M.sliding_window,
    *, rolling: bool = False, swa_valid_starts: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return write slots, chronological SWA lanes (-1 if masked), and live key counts."""
    slots = paged_slots(positions, request_ids, block_table, rolling=rolling)
    lens = torch.minimum(positions + 1, torch.full_like(positions, window)).to(torch.int32)
    offsets = torch.arange(window, device=positions.device)
    starts = positions - lens.to(positions.dtype) + 1
    visible = starts.unsqueeze(-1) + offsets
    valid = offsets.unsqueeze(0) < lens.unsqueeze(-1)
    if swa_valid_starts is not None:
        # A zero-state replay can start at a positive position with no readable SWA prefix.
        # Keep its lane positions, but never look up the stale (possibly unallocated) pages.
        lower = swa_valid_starts[request_ids.long()]
        valid &= visible >= lower.unsqueeze(-1)
        lens = valid.sum(dim=1, dtype=torch.int32)
    indices = torch.full_like(visible, -1, dtype=torch.int64)
    visible_requests = request_ids.unsqueeze(-1).expand_as(visible)
    indices[valid] = paged_slots(visible[valid], visible_requests[valid], block_table, rolling=rolling)
    return slots, indices.to(torch.int32), lens


def make_prefill_plan(window_indices, query_lens, starts, history_capacity, block_table=None,
                      ratio=0, main_capacity=1, pool_rows=1):
    """Translate request-order metadata, never infer a logical position from a reused ring slot."""
    import torch

    if len(query_lens) != len(starts) or ratio not in (0, 1, 2):
        raise ValueError("expected matching requests and a V4.1 cache compression ratio")
    history = torch.full((history_capacity,), -1, dtype=torch.int32)
    main = torch.full((main_capacity,), -1, dtype=torch.int32)
    indices = torch.full_like(window_indices, -1)
    row = h = c = 0
    for req, (n, start) in enumerate(zip(query_lens, starts)):
        if n < 0 or start < 0 or row + n > len(indices):
            raise ValueError("invalid packed prefill request")
        if n == 0:
            continue
        retained = min(start, 127)
        if h + retained > len(history):
            raise ValueError("history workspace is too small")
        first_history = window_indices[row, :retained]
        history[h:h + retained] = first_history
        t = torch.arange(n)[:, None]
        width = (start + t + 1).clamp(max=128)
        lane = torch.arange(128)
        relative = t - width + 1 + lane
        logical = torch.where(relative < 0, h + retained + relative, history_capacity + row + relative)
        live = (lane < width) & (window_indices[row:row + n] >= 0)
        if retained and (first_history < 0).any():
            # Historical keys cannot enter the causal window after the first query.
            # An absent source is a zero-filled, masked slot, never a live key for a later row.
            referenced = relative[live & (relative < 0)] + retained
            if (first_history[referenced] < 0).any():
                raise ValueError("a later query references a historical SWA row with no physical slot")
        indices[row:row + n] = torch.where(live, logical, -1).int()
        if ratio:
            page = 128 // ratio
            logical_main = torch.arange((start + n) // ratio)
            ids = block_table[req, logical_main // page].long()
            physical = ids * page + logical_main % page
            count = len(physical)
            if (ids < 0).any() or (physical >= pool_rows).any() or c + count > main_capacity:
                raise ValueError("compressed cache plan exceeds its page table or workspace")
            main[c:c + count] = physical.int()
            c += count
        row += n
        h += retained
    return indices, history, main


def prefill_index_metadata(query_lens, starts, ratio, capacity):
    """Return gathered key starts, exclusive ends and visible lengths in packed query order."""
    import torch

    ks, ke, klen = torch.zeros((3, capacity), dtype=torch.int32)
    row = base = 0
    for count, prefix in zip(query_lens, starts, strict=True):
        if not count:
            continue
        rows = slice(row, row + count)
        ks[rows] = base
        klen[rows] = (torch.arange(1, count + 1, dtype=torch.int32) + prefix) // ratio
        ke[rows] = base + klen[rows]
        base += (prefix + count) // ratio
        row += count
    return ks, ke, klen


def index_candidate_pool_fixture(lengths: torch.Tensor) -> torch.Tensor:
    """Build a sorted Reindex input with Full's valid prefix, newest block and -1 padding."""
    block_size, capacity = M.candidate_block_size, M.candidate_topk_blocks
    counts = (lengths.clamp_min(0) + block_size - 1) // block_size
    blocks = torch.arange(capacity, dtype=torch.int32, device=lengths.device)
    pool = blocks.expand(lengths.numel(), -1).masked_fill(blocks >= counts[:, None], -1)
    # Once the pool fills, keep the first capacity - 1 blocks and the causal tail.
    pool[:, -1] = torch.where(counts >= capacity, counts - 1, -1)
    return pool


def prefill_attention_ring_heap(specs, *, reindex=False):
    """Size standalone attention heaps from rank-local queries and the gathered KV extent."""
    by_name = {spec.name: spec for spec in specs}
    main_rows = by_name["main_slots"].shape[1]
    rows = by_name["history_slots"].shape[1] + main_rows + by_name["kv_write_slots"].shape[1]
    queries = by_name["q_window_indices"].shape[1]
    # KV, merged INT32 indices, the FP8 mHC payload and its INT16 scale
    # pairs stay live together. Round up the row pitch and allow alignment
    # space for each allocation even at an exact power-of-two boundary.
    padded_queries = (queries + 255) // 256 * 256
    entry = 2 * rows * M.head_dim + 4 * queries * (M.sliding_window + M.index_topk)
    entry += padded_queries * (M.hidden_size + 2 * (M.hidden_size // 64)) + 4 * 512
    # HBG can keep independent score tiles live together. The tiles use
    # active rows, so their total row count is bounded by the local capacity.
    tiled = reindex or "index_ks" in by_name
    score_bytes = 0
    if reindex:
        score_bytes = 2 * queries * M.candidate_topk_blocks * M.candidate_block_size
    elif tiled:
        # Match dense_prefill_keys. Standalone specs have a leading rank dimension.
        index_cache = by_name["index_cache"].shape
        per_request = by_name["index_block_table"].shape[2] * index_cache[2]
        keys = min(main_rows, per_request, M.max_position_embeddings)
        # Full gathers packed keys and their scales across requests. C2A's
        # direct mapper keeps one scratch row and allocates no score tiles.
        pool = "q_pool_block_ids" in by_name
        dense = pool or keys > M.index_topk
        index_rows = main_rows if dense else 1
        entry += index_rows * (index_cache[-1] + by_name["index_cache_scale"].shape[-1])
        if dense:
            width = (keys + 255) // 256 * 256
            score_bytes = 2 * queries * width
        if pool:
            # C1A also selects from BF16 block maxima with one INT32 count per row.
            blocks = (keys + M.candidate_block_size - 1) // M.candidate_block_size
            block_width = (blocks + 511) // 512 * 512
            score_bytes += queries * (2 * block_width + 4)
    query_bytes = padded_queries * M.num_attention_heads * M.head_dim * 2
    # HBG allocates the graph in ring zero. TMR assigns scopes by depth.
    graph = entry + score_bytes + 2 * query_bytes
    # Reuse and SWA materialize the entire BF16 query in a nested scope.
    nested = entry if tiled else max(entry, query_bytes)
    return (1 << max(30, graph.bit_length()),) + (1 << max(30, nested.bit_length()),) * 3


def prefill_store_tail(slots, query_lens, window=128):
    """Only the last window of each request is needed in the persistent pool."""
    result = slots.clone()
    begin = 0
    for n in query_lens:
        result[begin:begin + max(0, n - window)] = -1
        begin += n
    result[begin:] = -1
    return result


def compact_window_table(prefixes, lengths):
    """Map each request's visible sliding-window pages and retain one unmapped control page."""
    columns = max((prefix + length - 1) // BLOCK_SIZE + 1 for prefix, length in zip(prefixes, lengths))
    table = torch.full((len(prefixes), columns), -1, dtype=torch.int32)
    next_page = 0
    for request, (prefix, length) in enumerate(zip(prefixes, lengths)):
        first = max(0, prefix - M.sliding_window + 1) // BLOCK_SIZE
        end = (prefix + length - 1) // BLOCK_SIZE + 1
        count = end - first
        table[request, first:end] = torch.arange(next_page, next_page + count, dtype=torch.int32)
        next_page += count
    return table, next_page + 1


def prefill_head_tail_rows(query_lengths, cp_size):
    """Return original packed row IDs per PCP rank using request-local DualChunkSwap."""
    if cp_size < 1 or any(length < 0 for length in query_lengths):
        raise ValueError("CP size must be positive and scheduled lengths nonnegative")
    rows = [[] for _ in range(cp_size)]
    offset = 0
    for length in query_lengths:
        width = (length + 2 * cp_size - 1) // (2 * cp_size)
        for rank in range(cp_size):
            for chunk in (rank, 2 * cp_size - 1 - rank):
                begin = min(chunk * width, length)
                end = min(begin + width, length)
                rows[rank].extend(range(offset + begin, offset + end))
        offset += length
    return [torch.tensor(rank_rows, dtype=torch.int32) for rank_rows in rows]


def _eplb_route_histograms(ids, total, prefixes):
    steps = len(ids)
    group_offsets = np.arange(steps)[:, None, None, None] * total
    hist = []
    for length in prefixes:
        part = ids[:, :, :length]
        index = (part + group_offsets)[part >= 0]
        hist.append(np.bincount(index, minlength=steps * total).reshape(steps, total))
    return np.stack(hist)


def _eplb_work(counts):
    # Charge one unit for each 16-row Cube block and four per opened
    # 256-row panel. These are relative costs for placement, not cycles.
    return 4 * ((counts + 255) // 256) + (counts + 15) // 16


def _eplb_replicate_experts(routes, seed, prefixes, experts, ranks, slots, capacity):
    # Evaluate each additional copy using the decode gate's hash. A copy
    # can spread hot routes over more ranks but add weight panel reads.
    copies = np.ones(experts, dtype=np.int32)
    spare = ranks * slots - experts
    if not spare:
        return copies
    trials = min(capacity, ranks, spare + 1)

    def trial(n):
        placed = routes * n + seed % n
        hist = _eplb_route_histograms(placed, experts * n, prefixes)
        cost = _eplb_work(hist.reshape(len(prefixes), len(routes), experts, n))
        volume = cost.sum(-1)
        np.square(cost, out=cost)
        return volume, cost.sum(-1)

    # Only adjacent copy counts contribute to each marginal cost.
    volume, squares = trial(1)
    total = volume.sum(-1, keepdims=True)
    sq = squares.sum(-1, keepdims=True)
    delta = np.empty((*volume.shape, trials - 1), dtype=volume.dtype)
    delta_sq = np.empty_like(delta)
    for n in range(2, trials + 1):
        next_volume, next_squares = trial(n)
        np.subtract(next_volume, volume, out=delta[..., n - 2])
        np.subtract(next_squares, squares, out=delta_sq[..., n - 2])
        volume, squares = next_volume, next_squares
        del next_volume, next_squares
    del volume, squares
    normalizer = np.maximum(total.mean(1, keepdims=True), 1)
    for _ in range(spare):
        available = np.flatnonzero(copies < trials)
        key = np.s_[:, :, available, copies[available] - 1]
        work = total + delta[key]
        second = sq + delta_sq[key]
        # A random balanced shard's standard deviation supplies a penalty
        # for concentration before assigning concrete ranks.
        variance = np.maximum(second - work**2 / (ranks * slots), 0)
        score = ((work + 2 * np.sqrt((ranks - 1) * variance)) / normalizer).mean((0, 1))
        j = int(score.argmin())
        total, sq = work[:, :, j:j + 1].copy(), second[:, :, j:j + 1].copy()
        copies[available[j]] += 1
    return copies


def _eplb_balance_copies(hist, logical, ranks, slots):
    work = _eplb_work(hist).astype(np.float64)
    work /= np.maximum(work.sum(-1, keepdims=True) / ranks, 1)
    values = work.reshape(-1, len(logical)).T.copy()
    positions = np.arange(len(logical))
    loads = np.zeros((ranks, values.shape[1]))
    length = np.zeros(ranks, dtype=int)
    present = np.zeros((int(logical.max()) + 1, ranks), dtype=bool)
    owner = np.empty(len(logical), dtype=int)
    # Put copies of one expert on different ranks. Process duplicated
    # experts first and balance occupied slot counts to stay feasible.
    order = np.argsort(-np.bincount(logical)[logical], kind="stable")
    for i in order:
        valid = ~present[logical[i]] & (length < slots)
        valid &= length == length[valid].min()
        rank = int(np.where(valid, loads @ values[i], np.inf).argmin())
        loads[rank] += values[i]
        length[rank] += 1
        owner[i] = rank
        present[logical[i], rank] = True

    # The change in the sum of squared rank loads after swapping i
    # and j can be computed from dot products. Each round accepts
    # independent improvements, at most one swap per rank.
    gram = values @ values.T
    diag = gram.diagonal()
    distance = diag[:, None] + diag[None, :] - 2 * gram
    same = logical[:, None] == logical[None, :]
    for _ in range(3 * slots + 4):
        dot = values @ loads.T
        gain = dot[positions, owner, None] - dot[:, owner]
        change = gain + gain.T - distance
        legal = (~present[logical[:, None], owner[None, :]] | same) & (owner[:, None] != owner[None, :])
        change[~(legal & legal.T)] = -np.inf
        improved = False
        for _ in range(ranks // 2):
            i, j = np.unravel_index(change.argmax(), change.shape)
            if change[i, j] < 1e-8:
                break
            improved = True
            a, b = owner[i], owner[j]
            owner[i], owner[j] = b, a
            present[logical[i], a] = present[logical[j], b] = False
            present[logical[i], b] = present[logical[j], a] = True
            loads[a] += values[j] - values[i]
            loads[b] += values[i] - values[j]
            unavailable = (owner == a) | (owner == b)
            change[unavailable] = -np.inf
            change[:, unavailable] = -np.inf
        if not improved:
            break
    demand = hist[-1].sum(0)
    return np.lexsort((-demand, owner)).reshape(ranks, slots)


def plan_eplb_layer(
    routes: torch.Tensor,
    experts: int,
    slots_per_rank: int,
    layer: int,
    *,
    prefixes=None,
    max_replicas: int = 8,
    replica_count: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Plan a static decode placement from logical routes for one layer.

    ``routes`` is a CPU integer tensor [steps, source ranks, rows, topk].
    Supply the original lane order and use -1 for inactive rows or lanes.
    ``layer`` is the layer ID before the weight-bank modulo. Optional
    ``prefixes`` gives equally weighted active row counts per source rank.
    Supply ``replica_count`` to retain an existing number of copies per expert.

    Return CPU INT32 tensors ``logical_to_physical[experts, max_replicas]``,
    ``replica_count[experts]`` and ``physical_to_logical[ranks, slots_per_rank]``.
    The first table has -1 for unused copies. Use the third to pack all
    three routed projections and their scales before installing the first two.
    """
    integers = (torch.int32, torch.int64)
    if not isinstance(routes, torch.Tensor) or routes.device.type != "cpu" or routes.dtype not in integers:
        raise ValueError("routes must be an integer CPU tensor")
    if routes.ndim != 4 or min(routes.shape) <= 0:
        raise ValueError("expected nonempty [steps, ranks, rows, topk] routes")
    _, ranks, rows, topk = routes.shape
    if any(type(n) is not int for n in (experts, slots_per_rank, layer, max_replicas)):
        raise ValueError("expert and slot counts, layer and replica limit must be integers")
    if not (1 <= slots_per_rank <= experts <= M.n_routed_experts and 0 <= layer and 1 <= max_replicas <= 8):
        raise ValueError("invalid layer, replica limit or expert dimensions")
    if (ranks - 1) * 7 + rows - 1 + (topk - 1) * 3 + layer * 11 > torch.iinfo(torch.int32).max:
        raise ValueError("replica seed would overflow int32")
    if not experts <= ranks * slots_per_rank <= experts * min(ranks, max_replicas):
        raise ValueError("insufficient or excess slots")
    seq = [rows] if prefixes is None else list(prefixes)
    if not seq or any(type(s) is not int or not 1 <= s <= rows for s in seq):
        raise ValueError("each prefix must be a positive integer within the supplied row count")
    seq = sorted(set(seq))
    ids = routes.numpy()
    if ids.min() < -1 or ids.max() >= experts:
        raise ValueError("route out of range")
    seed = 7 * np.arange(ranks)[:, None, None] + np.arange(rows)[:, None] + 3 * np.arange(topk) + 11 * layer
    if replica_count is None:
        rc = _eplb_replicate_experts(ids, seed, seq, experts, ranks, slots_per_rank, max_replicas)
    else:
        if not isinstance(replica_count, torch.Tensor) or replica_count.device.type != "cpu":
            raise ValueError("replica_count must be a CPU tensor")
        if replica_count.shape != (experts,) or replica_count.dtype not in integers:
            raise ValueError("one integer replica count is required per logical expert")
        if (replica_count.sum() != ranks * slots_per_rank or replica_count.min() < 1
                or replica_count.max() > min(ranks, max_replicas)):
            raise ValueError("infeasible replica counts")
        rc = replica_count.numpy().astype(np.int32)
    logical = np.repeat(np.arange(experts, dtype=np.int32), rc)
    first = np.cumsum(rc) - rc
    indices = np.where(ids < 0, -1, first[ids] + seed % rc[ids])
    hist = _eplb_route_histograms(indices, len(logical), seq)
    order = _eplb_balance_copies(hist, logical, ranks, slots_per_rank)
    table = np.full((experts, max_replicas), -1, dtype=np.int32)
    table[logical, np.arange(len(logical)) - first[logical]] = np.argsort(order.ravel())
    return torch.from_numpy(table), torch.from_numpy(rc), torch.from_numpy(logical[order])
