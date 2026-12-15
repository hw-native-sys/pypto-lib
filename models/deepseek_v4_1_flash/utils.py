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

    cache = os.environ.get("XDG_CACHE_HOME")
    if not cache:
        # Some container UIDs have neither HOME nor a passwd entry.
        with suppress(KeyError, RuntimeError):
            cache = Path.home() / ".cache"
    if cache:
        try:
            return publish(Path(cache).resolve() / "pypto-lib" / "native_sources" / key)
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
        # Even blocks of the first request retain 513 keys, so scoring still
        # decides which key to drop. The second request keeps its only block.
        scored.query_lens = [[1, 7]]
        scored.start_pos = [[2 * M.index_topk, 0]]
        scored.sparse_pool = True
        return [args, scored]
    if ratio == 1:
        # One more block than Full can retain forces a score-dependent eviction.
        scored.query_lens = [[1, 7]]
        scored.start_pos = [[M.candidate_topk_blocks * M.candidate_block_size, M.index_topk + 32]]
        return [args, scored]
    direct = copy.copy(args)
    if C.CP_SIZE == 1:
        direct.requests = 2  # The second request needs a nonzero gathered base.
    scored.query_lens = [[8]]
    scored.start_pos = [[ratio * (M.index_topk + 32)]]
    single = copy.copy(scored)
    single.query_lens = [[1]]
    # The first C2A chunk maps keys. The four live rows in the next chunk score.
    mixed = copy.copy(args)
    mapping_rows = ratio * M.index_topk
    mixed.tokens = 2 * mapping_rows
    mixed.query_lens = [[mapping_rows + 4]]
    mixed.start_pos = [[0]]
    return [direct, scored, single, mixed]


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


def validate_decode_page_ids(pages, visible, capacity):
    """Active pages must be mapped and distinct within each request. Prefixes may be shared across requests."""
    if (visible & ((pages < 0) | (pages >= capacity))).any():
        raise ValueError("Decode history references an unmapped or out-of-range index page")
    # Ordered page maps are already unique. Keep the sort for arbitrary physical remaps.
    if not (visible[..., 1:] & ((pages[..., 1:] <= pages[..., :-1]) | ~visible[..., :-1])).any():
        return
    ordered = torch.where(visible, pages, -1).sort(dim=-1).values
    if ((ordered[..., 1:] == ordered[..., :-1]) & (ordered[..., 1:] >= 0)).any():
        raise ValueError("Distinct visible pages within one Decode request cannot share a physical page")


def validate_cache_write_slots(prefix_ends, writes, page_rows):
    """Count visible prefixes containing each physical write, using rank-disjoint slot numbers."""
    # Each page is visible from offset zero to its exclusive prefix end.
    # The writer owns one such prefix. A second one belongs to another request.
    bounds = np.sort(prefix_ends)
    first = np.searchsorted(bounds, writes, side="right")
    last = np.searchsorted(bounds, (writes // page_rows + 1) * page_rows, side="right")
    if (last - first > 1).any():
        raise ValueError("A cache write overlaps another request's visible slots")


def load_index_inputs(data_dir, specs, names):
    """Map the saved index metadata before replay. Cache payloads stay on disk."""
    by_name = {spec.name: spec for spec in specs}
    inputs = {}
    for name in names:
        spec = by_name[name]
        value = torch.load(Path(data_dir) / "in" / f"{name}.pt", mmap=True, weights_only=True)
        if not isinstance(value, torch.Tensor) or value.dtype != spec.dtype or list(value.shape) != list(spec.shape):
            raise ValueError(f"Invalid {name} in replay. Expected {spec.dtype} with shape {spec.shape}")
        inputs[name] = value
    return inputs


def _check_reuse_selections(selected, slots, starts, ends):
    """Only saved Reuse inputs supply TopK. Production consumes the preceding layer's output."""
    # Bound scratch storage independently of the replay length.
    for i in range(0, len(selected), 2048):
        part = slice(i, i + 2048)
        indices = selected[part].numpy()
        outside = (indices < starts[part, None].numpy()) | (indices >= ends[part, None].numpy())
        if ((indices != -1) & outside).any() or (indices >= len(slots)).any():
            raise ValueError("Prefill Reuse selection outside the query's gathered prefix")
        if ((indices >= 0) & (slots.numpy()[indices] < 0)).any():
            raise ValueError("Prefill Reuse selection references an unpopulated row")


def validate_prefill_index_replay(data_dir, specs, query_lengths, starts, *, mode, ratio):
    """Bind standalone replay metadata to the requested layout before loading the model."""
    names = ["main_slots", "compressed_cache", "kv_token_count"]
    if C.CP_SIZE > 1:
        names.extend(("q_token_count", "kv_restore_indices"))
    if mode == "reuse":
        names.append("q_gathered_indices")
    else:
        names.extend(("index_ks", "index_ke", "index_klen", "index_cache", "q_request_ids", "index_block_table"))
        names.append("q_pool_block_ids" if mode == "reindex" else "compressed_write_slots")
        if ratio == 2:
            names.extend(("kv_position_ids", "kv_request_ids", "kv_query_start"))
    saved = load_index_inputs(data_dir, specs, names)
    if mode != "reuse":
        validate_prefill_index_inputs(saved, reindex=mode == "reindex")
    else:
        slots = saved["main_slots"]
        cache = saved["compressed_cache"]
        if ((slots < -1) | (slots >= cache.shape[1] * cache.shape[2])).any():
            raise ValueError("Prefill Reuse gather slot outside the compressed cache")

    for group, (lengths, prefixes) in enumerate(zip(query_lengths, starts, strict=True)):
        active = sum(lengths)
        ks, ke, klen = prefill_index_metadata(lengths, prefixes, ratio, active)
        requests = torch.repeat_interleave(torch.arange(len(lengths)), torch.tensor(lengths))
        positions = torch.cat([torch.arange(p, p + n) for p, n in zip(prefixes, lengths, strict=True)])
        publish = (positions + 1) % ratio == 0
        if "kv_query_start" in saved:
            # The compressor consumes live boundaries. Empty request slots
            # repeat the final count even when the tensor has padded rows.
            boundaries = torch.full_like(saved["kv_query_start"][0], active)
            boundaries[:len(lengths) + 1] = torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0)
            begin = group * C.CP_SIZE
            if (saved["kv_query_start"][begin:begin + C.CP_SIZE] != boundaries).any():
                raise ValueError("C2A replay request boundaries disagree with the query layout")
        shards = prefill_head_tail_rows([active], C.CP_SIZE)
        if C.CP_SIZE > 1:
            local = saved["q_gathered_indices" if mode == "reuse" else "index_klen"].shape[1]
            # CP restores the entire destination, including the inactive tail.
            restore = torch.full_like(saved["kv_restore_indices"][0], -1)
            for shard, rows in enumerate(shards):
                restore[rows] = shard * local + torch.arange(rows.numel(), dtype=torch.int32)
        for shard, rows in enumerate(shards):
            rank = group * C.CP_SIZE + shard
            n = rows.numel()
            if saved["kv_token_count"][rank, 0] != active:
                raise ValueError("Prefill replay token count disagrees with the requested layout")
            if C.CP_SIZE > 1:
                if (saved["q_token_count"][rank, 0] != n
                        or not torch.equal(saved["kv_restore_indices"][rank], restore)):
                    raise ValueError("Prefill replay does not restore the packed CP rows")
            slots = saved["main_slots"][rank]
            if mode == "reuse":
                _check_reuse_selections(saved["q_gathered_indices"][rank, :n], slots, ks[rows], ke[rows])
                continue
            if (not torch.equal(saved["q_request_ids"][rank, :n], requests[rows])
                    or not torch.equal(saved["index_klen"][rank, :n], klen[rows])):
                raise ValueError("Prefill replay range disagrees with the causal query position")
            if mode == "full":
                if ratio == 2 and (not torch.equal(saved["kv_position_ids"][rank, :active], positions)
                                   or not torch.equal(saved["kv_request_ids"][rank, :active], requests)):
                    raise ValueError("Prefill replay C2A compressor positions disagree with the query layout")
                # Writes follow global KV order, even on ranks with no local queries.
                writes = saved["compressed_write_slots"][rank, :active]
                if (writes[~publish] != -1).any() or not torch.equal(writes[publish], slots[ke[publish] - 1]):
                    raise ValueError("Prefill publication slot disagrees with the gathered row")


def _check_prefill_gather(tensors, bases, widths):
    """Check page starts and contiguous in-page offsets once per gathered prefix."""
    import numpy as np

    rows = tensors["index_cache"].shape[2]
    table = tensors["index_block_table"].numpy()
    slots = tensors["main_slots"].numpy()
    if rows not in (C.C1A_STORAGE_ROWS, C.C2A_STORAGE_ROWS) or tensors["compressed_cache"].shape[2] != rows:
        raise ValueError("Prefill compressed and index cache page sizes must match")
    totals = widths.sum(axis=1)
    if (widths > table.shape[2] * rows).any() or (totals > slots.shape[1]).any():
        raise ValueError("Prefill gathered prefix exceeds the page table or gather map")
    # Packed requests need not start on a page boundary. Check each page's
    # first slot exactly, then require +1 between all other live neighbors.
    group, request, column = np.nonzero(np.arange(table.shape[2]) * rows < widths[..., None])
    ranks = group[:, None] * C.CP_SIZE + np.arange(C.CP_SIZE)
    first = (bases[group, request] + column * rows)[:, None]
    pages = table[ranks, request[:, None], column[:, None]].astype(np.int64)
    if not np.array_equal(slots[ranks, first], pages * rows):
        raise ValueError("Prefill gather slot disagrees with its request's page")
    gaps = np.diff(slots, axis=1) != 1
    interior = first[:, 0] > 0
    gaps[ranks[interior], first[interior] - 1] = False
    if any(row[:max(0, n - 1)].any() for row, n in zip(gaps, totals.repeat(C.CP_SIZE), strict=True)):
        raise ValueError("Prefill gather slot disagrees with its in-page offset")
    if "compressed_write_slots" not in tensors:
        return
    # Full restores KV to global order on every CP rank, including ranks with
    # no local queries. Compare each publication to all live page prefixes.
    writes = tensors["compressed_write_slots"]
    counts = tensors["kv_token_count"].numpy()
    if (writes.dtype != torch.int64 or writes.ndim != 2 or writes.shape[0] != slots.shape[0]
            or counts.shape != (slots.shape[0], 1) or (counts < 0).any() or (counts > writes.shape[1]).any()):
        raise ValueError("Invalid Prefill publication layout")
    capacity = min(tensors[name].shape[1] for name in ("compressed_cache", "index_cache")) * rows
    live = np.arange(writes.shape[1]) < counts
    writer, token = np.nonzero(live & (writes.numpy() >= 0))
    published = writes.numpy()[writer, token]
    if (published >= capacity).any() or (live & (writes.numpy() < -1)).any():
        raise ValueError("Invalid Prefill publication slot")
    # A single prefix is safe only when the writer owns it. The gather
    # ends are query-local, while the publications are in restored KV order.
    ends = tensors["index_ke"].numpy()
    if C.CP_SIZE > 1:
        shard = writer // C.CP_SIZE
        query = tensors["kv_restore_indices"].numpy()[writer, token]
        ends = ends.reshape(-1, C.CP_SIZE * ends.shape[1])
    else:
        shard, query = writer, token
    if ((query < 0) | (query >= ends.shape[1])).any():
        raise ValueError("Invalid Prefill query restoration for publication")
    if C.CP_SIZE > 1:
        local = tensors["index_ke"].shape[1]
        owner = shard * C.CP_SIZE + query // local
        if (query % local >= tensors["q_token_count"].numpy()[owner, 0]).any():
            raise ValueError("Prefill publication maps to a padded query")
    end = ends[shard, query]
    if ((end <= 0) | (end > slots.shape[1])).any() or (slots[writer, end - 1] != published).any():
        raise ValueError("Prefill publication slot disagrees with the gathered row")
    physical = writer * capacity + published
    if np.unique(physical).size != physical.size:
        raise ValueError("Multiple Prefill publications target the same cache slot")
    extent = np.minimum(rows, widths[group, request] - column * rows)
    bounds = ranks * capacity + pages * rows + extent[:, None]
    validate_cache_write_slots(bounds.ravel(), physical, rows)


def validate_prefill_index_inputs(tensors, *, reindex=False):
    """Keep each query within its gathered KV range and its request-relative score row."""
    import numpy as np

    starts, ends, lengths = (tensors[name] for name in ("index_ks", "index_ke", "index_klen"))
    counts = tensors["q_token_count" if C.CP_SIZE > 1 else "kv_token_count"]
    if lengths.ndim != 2 or counts.shape != (lengths.shape[0], 1):
        raise ValueError("Expected one Prefill query count per rank")
    if any(t.dtype != torch.int32 or t.shape != lengths.shape for t in (starts, ends, lengths)):
        raise ValueError("Expected INT32 Prefill ranges per query")
    if counts.dtype != torch.int32 or (counts.numpy() < 0).any() or (counts.numpy() > lengths.shape[1]).any():
        raise ValueError("Invalid Prefill query count")
    slots = tensors["main_slots"]
    if slots.dtype != torch.int32 or slots.ndim != 2 or slots.shape[0] != lengths.shape[0]:
        raise ValueError("Expected an INT32 Prefill gather map per rank")
    # The gather reads every nonnegative slot, including rows outside the live query ranges.
    capacity = min(tensors[name].shape[1] * tensors[name].shape[2] for name in ("compressed_cache", "index_cache"))
    if ((slots.numpy() < -1) | (slots.numpy() >= capacity)).any():
        raise ValueError("Prefill gather slot outside the compressed or index cache")
    rank, row = np.nonzero(np.arange(lengths.shape[1]) < counts.numpy())
    ks, ke, klen = (t.numpy()[rank, row] for t in (starts, ends, lengths))
    if ((ks < 0) | (ke > slots.shape[1]) | (ke < ks) | (ke - ks != klen) | (klen > M.max_position_embeddings)).any():
        raise ValueError("Invalid Prefill query range or length")
    # Each request contributes its longest visible prefix to the group's gathered KV.
    # CP shards own different query rows but share the same packed request bases.
    owners = tensors["q_request_ids"]
    table = tensors["index_block_table"]
    ranks = lengths.shape[0]
    if owners.shape != lengths.shape or owners.dtype != torch.int32 or ranks % C.CP_SIZE:
        raise ValueError("Expected an INT32 request ID per Prefill query and complete CP groups")
    if table.ndim != 3 or table.shape[0] != ranks or table.dtype != torch.int32:
        raise ValueError("Expected one INT32 Prefill page table per rank and request")
    requests = table.shape[1]
    ids = owners.numpy()[rank, row]
    if ((ids < 0) | (ids >= requests)).any():
        raise ValueError("Invalid Prefill query request ID")
    group = rank // C.CP_SIZE
    widths = np.zeros((ranks // C.CP_SIZE, requests), dtype=np.int64)
    np.maximum.at(widths.ravel(), group * requests + ids, klen.astype(np.int64))
    bases = widths.cumsum(axis=1) - widths
    if (ks != bases[group, ids]).any():
        raise ValueError("Prefill index range starts outside its request's gathered base")
    _check_prefill_gather(tensors, bases, widths)
    if not reindex:
        return
    pool = tensors["q_pool_block_ids"]
    if pool.dtype != torch.int32 or pool.shape != (*lengths.shape, M.candidate_topk_blocks):
        raise ValueError("Expected a fixed-width INT32 Prefill candidate pool")
    for rank, count in enumerate(counts.flatten().tolist()):
        rows = pool[rank, :count]
        size = M.candidate_block_size
        limit = (lengths[rank, :count, None] + size - 1) // size
        if ((rows < -1) | (rows >= limit)).any():
            raise ValueError("Prefill candidate blocks must be visible or padded with -1")
        previous, current = rows[:, :-1], rows[:, 1:]
        if ((current >= 0) & ((previous < 0) | (previous >= current))).any():
            raise ValueError("Prefill candidate blocks must form a strictly increasing prefix before padding")


def prefill_index_ring_heap(specs, default, *, reindex=False):
    """Budget the whole HBG graph and the shared Prefill entry scope in TMR."""
    sizes = {
        spec.name: spec.shape[1] for spec in specs
        if spec.name in ("history_slots", "main_slots", "kv_write_slots", "index_ks")
    }
    rows = sizes["history_slots"] + sizes["main_slots"] + sizes["kv_write_slots"]
    width = (min(sizes["main_slots"], M.max_position_embeddings) + 255) // 256 * 256
    if reindex:
        width = M.candidate_topk_blocks * M.candidate_block_size
    # KV, merged INT32 indices, the FP8 mHC payload and its INT16 scale
    # pairs stay live together. Round up the row pitch and allow alignment
    # space for each allocation even at an exact power-of-two boundary.
    queries = sizes["index_ks"]
    pitch = (max(queries, sizes["kv_write_slots"]) + 3) // 4 * 4
    entry = 2 * rows * M.head_dim + 4 * queries * (M.sliding_window + M.index_topk)
    entry += pitch * (M.hidden_size + 2 * (M.hidden_size // 64)) + 4 * 512
    # HBG allocates the graph in ring zero. TMR assigns scopes by depth.
    graph = entry + 2 * queries * (width + 2 * M.num_attention_heads * M.head_dim)
    return (max(default[0], 1 << graph.bit_length()), *(max(size, 1 << entry.bit_length()) for size in default[1:]))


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
    last = pool.gather(1, counts.clamp(1, capacity) - 1)
    if (last != counts - 1).any():
        raise ValueError("The candidate pool must include the newest visible block")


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
