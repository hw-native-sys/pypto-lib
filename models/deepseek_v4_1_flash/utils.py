# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Shared Host utilities, metadata lowering, and validation helpers."""

import torch

import config as C
from config import BLOCK_SIZE, FLASH as M


DECODE_FIXTURE_PREFIX = 8192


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
    import os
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
        # The first request has 65 candidate blocks and the last has one.
        scored.query_lens = [[1, 7]]
        scored.start_pos = [[2 * M.index_topk, 0]]
        return [args, scored]
    scored.query_lens = [[8]]
    scored.start_pos = [[ratio * (M.index_topk + 32)]]
    if ratio == 2:
        single = copy.copy(scored)
        single.query_lens = [[1]]
        # The first C2A chunk maps keys. The four live rows in the next chunk score.
        mixed = copy.copy(args)
        mapping_rows = ratio * M.index_topk
        mixed.tokens = 2 * mapping_rows
        mixed.query_lens = [[mapping_rows + 4]]
        mixed.start_pos = [[0]]
        return [args, scored, single, mixed]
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


def index_candidate_pool_fixture(lengths: torch.Tensor) -> torch.Tensor:
    """Build a sorted Reindex input with Full's valid prefix, newest block and -1 padding."""
    block_size, capacity = M.candidate_block_size, M.candidate_topk_blocks
    counts = (lengths.clamp_min(0) + block_size - 1) // block_size
    blocks = torch.arange(capacity, dtype=torch.int32, device=lengths.device)
    pool = blocks.expand(lengths.numel(), -1).masked_fill(blocks >= counts[:, None], -1)
    # Once the pool fills, keep the first capacity - 1 blocks and the causal tail.
    pool[:, -1] = torch.where(counts >= capacity, counts - 1, -1)
    return pool


def validate_decode_candidate_pool(pool: torch.Tensor, lengths: torch.Tensor, tokens: int) -> None:
    """Validate Full's fixed-pitch output before sparse planning trusts its prefix."""
    if lengths.dtype != torch.int32 or lengths.shape != (tokens,) or (lengths < 0).any():
        raise ValueError("Expected one nonnegative int32 compressed length per query")
    size, capacity = M.candidate_block_size, M.candidate_topk_blocks
    if pool.dtype != torch.int32 or pool.shape != (tokens, capacity):
        raise ValueError(f"Expected int32 pool_block_ids of shape [{tokens}, {capacity}]")
    counts = (lengths.long()[:, None] + size - 1) // size
    valid = torch.arange(capacity, device=lengths.device) < counts
    if ((pool >= 0) != valid).any() or (pool >= counts).any() or (pool < -1).any():
        raise ValueError("Expected a complete in-range candidate prefix followed by -1 padding")
    if (valid[:, 1:] & (pool[:, 1:] <= pool[:, :-1])).any():
        raise ValueError("Candidate IDs must be strictly increasing")


def expand_decode_index_table(
    request_table: torch.Tensor, request_ids: torch.Tensor, capacity: int | None = None,
) -> torch.Tensor:
    """Expand [..., requests, pages] to one page-table row per packed decode query."""
    table = request_table.index_select(-2, request_ids.long())
    if capacity is None or capacity == request_ids.numel():
        return table
    if capacity < request_ids.numel():
        raise ValueError("decode table capacity is smaller than the active query count")
    return torch.nn.functional.pad(table, (0, 0, 0, capacity - request_ids.numel()), value=-1)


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
    inverse = torch.full((pool_rows,), -1, dtype=torch.int32)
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
            inverse[physical] = torch.arange(c, c + count, dtype=torch.int32)
            c += count
        row += n
        h += retained
    return indices, history, main, inverse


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
