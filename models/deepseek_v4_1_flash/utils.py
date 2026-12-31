# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Shared Host utilities, metadata lowering, and validation helpers."""

import os
from bisect import insort
from pathlib import Path

import numpy as np
import pypto.language as pl
import torch

import config as C
from config import BLOCK_SIZE, FLASH as M


DECODE_FIXTURE_PREFIX = 8192
MX_GROUP = M.weight_block_size[0]
D = M.hidden_size
HEAD_DIM = M.head_dim
Q_LORA = M.q_lora_rank
Q_WIDTH = M.num_attention_heads * HEAD_DIM
O_WIDTH = M.o_groups * M.o_lora_rank
GIB = 1 << 30


def forward_tensor_annotation(annotation):
    """Return the local tensor declaration and the corresponding host fixture shape."""
    if isinstance(annotation, pl.Array):
        return annotation.dtype, (annotation.extent, *annotation.dtype.shape)
    return annotation, getattr(annotation, "shape", None)


def forward_replay_weight_shapes(runtime_dir):
    """Read tensor shapes from a saved distributed forward before specializing its inputs."""
    from pypto.ir.distributed_compiled_program import DistributedCompiledProgram

    compiled = DistributedCompiledProgram.from_dir(runtime_dir)
    parameters, _, _ = compiled._get_metadata()
    return {
        p.name.removesuffix("__ssa_v0"): (p.array_extent, *p.shape) if p.array_extent is not None else tuple(p.shape)
        for p in parameters if p.shape is not None
    }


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
        # The default 1025 rows fit in one launch. Also exercise a second schedule
        # with a 140-row tail using the joint main and index Q-B projection.
        tail = copy.copy(args)
        tail.tokens = 1024 + 140
        tail.query_lens = [[tail.tokens]]
        tail.start_pos = [[4 * M.index_topk - tail.tokens]]
        # Both requests score. The second M144 tile writes the last 136 rows of both projections.
        two_tile = copy.copy(args)
        two_tile.tokens = 280
        two_tile.query_lens = [[140, 140]]
        two_tile.start_pos = [[2 * M.index_topk - 140] * 2]
        return [args, scored, tied, tail, two_tile]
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
    pool_tokens = M.candidate_topk_blocks * M.candidate_block_size
    scored.start_pos = [[pool_tokens + 128]]
    # The first row of the second count group opens a new block at equal scores.
    boundary = copy.copy(args)
    boundary.query_lens = [[65]]
    boundary.start_pos = [[pool_tokens - 64]]
    boundary.tied_scores = True
    return [args, scored, boundary]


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


def heap_align(n, unit=1024):
    """HBG aligns allocations to 1 KiB. Operators also pad individual row extents."""
    return (n + unit - 1) // unit * unit


def _qkv_rows(rows):
    from qkv_proj_rope import PREFILL_QKV_M_TILE

    return heap_align(rows, PREFILL_QKV_M_TILE)


def _mx_bytes(rows, width):
    return heap_align(rows * width) + heap_align(rows * (width // MX_GROUP))


def _mhc_scratch(rows):
    return heap_align(heap_align(rows, 64) * 8 * (M.mix_hc + 2) * 4)


def prefill_ring_heap(peak, minimum=GIB, *, entry=None):
    # HBG plans the whole graph in ring zero. TMR assigns scopes by depth.
    heap = max(minimum, 1 << (peak - 1).bit_length())
    if entry is None:
        return (heap,) * 4
    scope = max(minimum, 1 << (entry - 1).bit_length())
    return (heap, scope, scope, scope)


def prefill_local_tokens(count):
    """Use the busiest head/tail shard of this stage, including a partially filled tail."""
    if C.CP_SIZE == 1:
        return count
    return max(rows.numel() for rows in prefill_head_tail_rows([count], C.CP_SIZE))


def prefill_attention_peak(local, projected_rows, live_rows, *, full_rows=0, indexed=0):
    # MegaMHC writes the padded FP8 input consumed directly by the Q-A and window projection.
    padded = _qkv_rows(local)
    packed = _mx_bytes(padded, D)
    mhc = _mhc_scratch(local)
    projected = heap_align(_qkv_rows(projected_rows) * (Q_LORA + HEAD_DIM) * 2)
    # Delayed cache publication retains a separate KV source.
    window = heap_align(max(1, live_rows) * HEAD_DIM * 2)
    if C.CP_SIZE > 1:
        window += heap_align(local * HEAD_DIM * 2) + heap_align(local * C.CP_SIZE * HEAD_DIM * 2)
    # Indexed attention needs the projection again for later chunks. SWA and Reuse read it once.
    full = _query_bytes(full_rows, projected, window, heap_align(padded * D)) if full_rows else 0
    return max(packed + mhc, packed + projected, window + projected + indexed, full)


def _mla_buffers(active, *, output_rows=None):
    from o_proj import ROW_TILE as O_ROW_TILE

    payload = heap_align(active * Q_WIDTH)
    scales = heap_align(heap_align(active, 16) * (Q_WIDTH // MX_GROUP))
    scratch = heap_align(active * (Q_WIDTH // MX_GROUP))
    rows = heap_align(active if output_rows is None else output_rows, O_ROW_TILE)
    return payload, scales, scratch, heap_align(rows * (O_WIDTH // MX_GROUP)), heap_align(rows * O_WIDTH)


def _query_bytes(active, projected, window, mhc_payload):
    # The full-row Q normalization releases the projection before MLA allocates its payload.
    rows = _qkv_rows(active)
    q = heap_align(rows * Q_WIDTH * 2)
    qb = _mx_bytes(rows, Q_LORA)
    mla_payload, scales, scratch, out_scales, out = _mla_buffers(active)
    payload = mla_payload + scales
    live = window + max(projected + q + qb, q + payload + scratch, payload + out_scales + out)
    # Q can occupy the old MegaMHC payload slot. If the remaining gap before the
    # live indices cannot hold the MLA payload, HBG places it beyond the indices.
    if q < mhc_payload < q + mla_payload:
        return max(live, mhc_payload + mla_payload)
    return live


def prefill_index_query_buffers(chunk):
    """Allocations shared by the dense and sparse Index-Q projections."""
    projected = heap_align(heap_align(chunk, 128) * M.index_n_heads * M.index_head_dim * 2)
    heads = chunk * M.index_n_heads
    return projected, heap_align(heads * 4), heap_align(heads * (M.index_head_dim // 2)), heap_align(heads * 2)


def prefill_max_row_keys(by_name, table="index_block_table", *, page_rows=None):
    """Match dense_prefill_keys. Scores span one request while the gather spans the batch."""
    if page_rows is None:
        page_rows = by_name["index_cache"].shape[-3]
    return min(by_name["main_slots"].shape[-1], by_name[table].shape[-1] * page_rows)


def prefill_dense_width(keys):
    return heap_align(min(keys, M.max_position_embeddings), 256)


def prefill_dense_tile(keys, *, max_query_rows=1024, score_budget_mib=512):
    """Match dense_prefill_tile for BF16 dense score chunks."""
    width = max(256, prefill_dense_width(keys))
    tiles = (score_budget_mib * 1024**2 // (256 * 2)) // width
    return 256 * min(max_query_rows // 256, max(1, tiles))


def prefill_indexed_bytes(
    active, gather_rows, tile, index_bytes, *, max_row_keys=None, compressor=0, reusable_depth=0,
):
    if not active:
        return compressor
    # Index-K is gathered once after publication. C1A Full can still be
    # building its block pool while MLA and O projection consume token TopK.
    gathered = heap_align(gather_rows * (M.index_head_dim // 2)) + heap_align(gather_rows * 4)
    if max_row_keys is None:
        max_row_keys = gather_rows
    pending = 0
    reusable_slots = [0] * reusable_depth
    for idx, start in enumerate(range(0, active, tile)):
        chunk = min(tile, active - start)
        rows = _qkv_rows(chunk)
        q = heap_align(rows * Q_WIDTH * 2)
        qb = _mx_bytes(rows, Q_LORA)
        if reusable_depth:
            index, concurrent, reusable = index_bytes(chunk, max_row_keys)
            slot = idx % reusable_depth
            reusable_slots[slot] = max(reusable_slots[slot], reusable)
        else:
            index, concurrent = index_bytes(chunk, max_row_keys)
        payload, scales, scratch, out_scales, out = _mla_buffers(chunk)
        output = payload + scales + max(q + scratch, out_scales + out)
        pending += max(q + qb + index, concurrent + output)
    return max(compressor, gathered) + pending + sum(reusable_slots)


def _attention_inputs(specs, args, extra_inputs):
    """Match the harness's input source while keeping pure outputs at their spec shapes."""
    by_name = {spec.name: spec for spec in specs}
    if not getattr(args, "golden_data", None) or getattr(args, "compile_only", False):
        lengths, _ = prefill_batch_layout(args)
        counts = {sum(group) for group in lengths}
        if C.CP_SIZE == 1:
            return by_name, {(count, count) for count in counts}
        # A shorter shard can leave a larger hole in HBG's size-ordered placement.
        return by_name, {
            (count, rows.numel())
            for count in counts
            for rows in prefill_head_tail_rows([count], C.CP_SIZE)
        }

    # Only the counts need values. Inspect other shapes without reading their storage.
    from torch._subclasses.fake_tensor import FakeTensorMode

    inputs = Path(args.golden_data) / "in"
    counts = torch.load(inputs / "kv_token_count.pt", map_location="cpu", weights_only=True)
    active = counts
    names = ["history_slots", "q_window_indices"]
    if C.CP_SIZE > 1:
        active = torch.load(inputs / "q_token_count.pt", map_location="cpu", weights_only=True)
        names.append("kv_write_slots")
    else:
        names.append("window_cache")
    with FakeTensorMode():
        for name in (*names, *extra_inputs):
            by_name[name] = torch.load(inputs / f"{name}.pt", map_location="cpu", weights_only=True)
    return by_name, set(zip(counts.flatten().tolist(), active.flatten().tolist(), strict=True))


class PrefillAttentionInputs:
    """Standalone capacities and paired global/local token counts for each DP group."""

    def __init__(self, specs, args, *extra_inputs):
        self.by_name, self.workloads = _attention_inputs(specs, args, extra_inputs)
        hidden = self.by_name["kv_hidden"]
        self.current = hidden.shape[1] if C.CP_SIZE == 1 else self.by_name["kv_write_slots"].shape[1]
        indices = self.by_name["q_window_indices"]
        self.local = indices.shape[1]
        self.keys = self.by_name["main_slots"].shape[1] if "main_slots" in extra_inputs else 0
        kv_rows = self.by_name["history_slots"].shape[1] + self.current + self.keys
        self.kv = heap_align(kv_rows * HEAD_DIM * hidden.dtype.itemsize)
        self.merged = 0
        if "main_slots" in extra_inputs:
            self.merged = heap_align(self.local * (indices.shape[2] + M.index_topk) * indices.dtype.itemsize)
        # rope_row_ids covers the full local table. CP Full also indexes the
        # global compressed table with a separate INT32 allocation.
        self.positions = heap_align(self.local * 4)
        self.global_positions = 0
        if C.CP_SIZE > 1 and "compressed_rope_cos" in self.by_name:
            self.global_positions = heap_align(self.current * 4)
        self.entry = self.kv + self.merged + self.positions + self.global_positions

        self.writers = self.owners = 0
        if C.CP_SIZE == 1:
            pages, rows = self.by_name["window_cache"].shape[-4:-2]
            self.writers = heap_align(self.current * 4)
            self.owners = heap_align(pages * rows * 4)

    def indexed_heap(self, peak):
        # MegaMHC projects the local shard, even when the global KV capacity is larger.
        entry = self.entry + self.writers + self.owners + _mx_bytes(_qkv_rows(self.local), D)
        return prefill_ring_heap(max(peak, entry), entry=entry)


class PrefillWorkspace:
    """Place buffers in HBG order, reusing a range only after its last dependent task."""

    def __init__(self):
        self.before = []
        self.buffers = []

    def task(self, *deps):
        task = len(self.before)
        self.before.append(set(deps).union(*(self.before[dep] for dep in deps)))
        return task

    def buffer(self, size, *tasks):
        users = set(tasks)
        self.buffers.append((heap_align(size), users))
        return users

    def span(self):
        # HBG breaks equal-size ties by allocation order. Independent chunks can overlap.
        placed = []
        for size, users in sorted(self.buffers, key=lambda item: -item[0]):
            if not users:
                continue
            before = set.intersection(*(self.before[t] for t in users))
            offset = 0
            for start, end, other, earlier in placed:
                if offset + size <= start:
                    break
                if end > offset and not (other <= before or users <= earlier):
                    offset = end
            insort(placed, (offset, offset + size, users, before), key=lambda item: item[0])
        return max(end for _, end, _, _ in placed)


class PrefillAttentionWorkspace(PrefillWorkspace):
    """Track the additional buffers owned by a standalone attention entry."""

    def __init__(self, inputs):
        super().__init__()
        self.local = inputs.local
        self.positions = self.task()
        self.kv_users = self.buffer(inputs.kv)
        self.kv_ready = None
        self.merged_users = self.buffer(inputs.merged) if inputs.merged else None
        self.position_users = self.buffer(inputs.positions, self.positions)

    def reserve_mla_scratch(self, chunk):
        """Reserve scratch at its allocation site and attach the MLA reader later."""
        _, _, scratch, _, _ = _mla_buffers(chunk)
        return self.buffer(scratch)

    def attention(self, chunk, qb, q_users, *selections, output_rows=None, scratch_users=None):
        # Each MLA chunk reads the same KV producers independently.
        if self.kv_ready is None:
            self.kv_ready = tuple(self.kv_users)
        if self.merged_users is None:
            # SWA reads the supplied window indices directly.
            mla = self.task(qb, *self.kv_ready)
        else:
            merge = self.task(*selections)
            mla = self.task(qb, merge, *self.kv_ready)
            self.merged_users.update((merge, mla))
        q_users.add(mla)
        self.kv_users.add(mla)
        self.position_users.add(mla)
        output = self.task(mla)
        payload, scales, scratch, out_scales, out = _mla_buffers(chunk, output_rows=output_rows)
        self.buffer(payload, mla, output)
        self.buffer(scales, mla, output)
        if scratch_users is None:
            self.buffer(scratch, mla)
        else:
            scratch_users.add(mla)
        self.buffer(out_scales, output)
        self.buffer(out, output)


class PrefillIndexWorkspace(PrefillAttentionWorkspace):
    """Model separate MegaMHC and Q-A/window tasks, with optional Index-K gathering."""

    def __init__(self, inputs, *, has_queries=True, entry_keys=0):
        super().__init__(inputs)
        # C1A reserves Index-K in the first L2 allocation group. HBG uses
        # allocation order to break ties with an equally sized MHC payload.
        self.key_users = self.scale_users = None
        if entry_keys:
            self._reserve_keys(entry_keys)
        self.mhc = self.task()
        self.qa = self.task(self.mhc) if has_queries else None
        users = (self.mhc, self.qa) if has_queries else (self.mhc,)
        padded = _qkv_rows(self.local)
        self.buffer(padded * D, *users)
        self.buffer(padded * (D // MX_GROUP), *users)
        self.buffer(_mhc_scratch(inputs.local), self.mhc)
        if C.CP_SIZE == 1:
            if not has_queries:
                return
            history = self.task()
            self.window = self.task(history, self.qa, self.positions)
            clear = self.task()
            claim = self.task(clear)
            resolve = self.task(claim)
            self.publish = self.task(self.window, resolve)
            self.buffer(inputs.writers, claim, resolve, self.publish)
            self.buffer(inputs.owners, clear, claim, resolve)
            self.kv_users.update((history, self.window))
        else:
            # An empty shard still joins the gather, independently of MegaMHC.
            self.window = self.task(self.qa, self.positions) if has_queries else self.task(self.positions)
        self.position_users.add(self.window)

    def cp_window(self, count, *deps):
        """Restore the gathered KV rows and retain a separate source for cache publication."""
        shard = self.local * HEAD_DIM * 2
        send = self.task(self.window, *deps)
        gather = self.task(send)
        restore = self.task(gather)
        history = self.task(restore)
        self.kv_users.update((restore, history))
        self.buffer(shard, self.window, send)
        self.buffer(shard * C.CP_SIZE, gather, restore)
        self.buffer(max(1, count) * HEAD_DIM * 2, restore, self.task(history))
        return history

    def _reserve_keys(self, rows):
        self.key_users = self.buffer(rows * (M.index_head_dim // 2))
        self.scale_users = self.buffer(rows * 4)

    def prepare_queries(self, *deps, gather_rows=0):
        """Account for the optional Index-K gather and the shared Q-A/window projection."""
        # C2A allocates Index-K at the gather. Both layouts attach the same users.
        if gather_rows:
            self._reserve_keys(gather_rows)
        self.gather = None
        if self.key_users is not None:
            self.gather = self.task(*deps)
            self.key_users.add(self.gather)
            self.scale_users.add(self.gather)
        rows = _qkv_rows(self.local)
        self.projection = self.buffer(rows * (Q_LORA + HEAD_DIM) * 2, self.window)
        if self.qa is not None:
            self.projection.add(self.qa)

    def query(self, chunk, *, joint=False):
        rows = _qkv_rows(chunk)
        norm = self.task(self.qa)
        self.projection.add(norm)
        self.qb = self.task(norm)
        users = [norm, self.qb]
        if self.gather is not None:
            self.index_q = self.qb if joint else self.task(norm)
            self.pack = self.task(self.index_q, self.positions)
            self.position_users.add(self.pack)
            self.weights = self.task(self.mhc)
            users.append(self.index_q)
        self.q_users = self.buffer(rows * Q_WIDTH * 2, self.qb)
        self.buffer(rows * Q_LORA, *users)
        self.buffer(rows * (Q_LORA // MX_GROUP), *users)

    def score(self, chunk, *deps):
        """Track the per-chunk Index-Q projection and packing through the score task."""
        score = self.task(self.gather, self.pack, self.weights, *deps)
        projected, scales, payload, weights = prefill_index_query_buffers(chunk)
        self.buffer(scales, self.pack, score)
        self.buffer(projected, self.index_q, self.pack)
        self.buffer(payload, self.pack, score)
        self.buffer(weights, self.weights, score)
        return score, self.task(score)

    def output(self, chunk, score, select):
        self.key_users.add(score)
        self.scale_users.add(score)
        self.attention(chunk, self.qb, self.q_users, select)


def check_prefill_heaps(args, launch, boundaries, *, cp=1):
    """Check launch configs against known HBG boundaries without materializing fixtures."""
    from copy import copy

    if C.CP_SIZE != cp or args.dp != 1:
        return
    for capacity, lengths, prefix, rings in boundaries:
        case = copy(args)
        case.golden_data = None
        case.tokens, case.dp_tokens = capacity, None
        prefixes = [prefix] * len(lengths) if isinstance(prefix, int) else prefix
        case.query_lens, case.start_pos = [lengths], [prefixes]
        _, config = launch(case)
        expected = tuple(gib * GIB for gib in rings)
        if config["ring_heap"] != expected:
            raise AssertionError(
                f"Capacity {capacity}, {lengths} at prefix {prefix}: expected {expected}, got {config['ring_heap']}"
            )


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
