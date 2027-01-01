# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Host planning, cache formats and decode handoff for single-request prefill."""

from __future__ import annotations

import os
from pathlib import Path

import torch
from pypto.runtime import pto_isa_include_dir

from models.deepseek_v4_1_flash.kernel_source import materialize_kernel_source as _materialize

from .config import (
    BLOCK_SIZE,
    COMPRESSED_CACHE_BYTES,
    DECODE_SEQ,
    DSPARK_DRAFT_LAYERS,
    DSPARK_QUERY_WIDTH,
    FLASH as M,
    MIN_WINDOW_TABLE_PAGES,
    TP_SIZE,
)
from .gemm import golden_mxfp8_linear_grouped_sum
from .quant import (
    FP4_VALUES,
    decode_e8m0,
    pack_fp4_e2m1,
    quantize_mxfp8_upward_e8m0,
    unpack_fp4_e2m1,
    unpack_fp8_nz,
    unpack_mx_b_scale,
    unpack_quantized_cache,
)

# Model config.
PREFILL_MAX_TOKENS = 32768
HEAD_DIM = M.head_dim
WIDTH = M.num_attention_heads * HEAD_DIM
MX_GROUP = M.weight_block_size[0]
GIB = 1 << 30

# Serialized recurrent state. Dense proposal probabilities follow the 16-word header.
STATE_ENGRAM_HISTORY_START = 7
STATE_ENGRAM_HISTORY_WIDTH = M.engram_max_ngram_size - 1
REJECTION_STATE_META_WIDTH = 16 + DSPARK_QUERY_WIDTH * M.vocab_size

FLASH_KERNELS_DIR = Path(__file__).resolve().parent.parent / "deepseek_v4_1_flash" / "kernels"
TP_KERNELS_DIR = Path(__file__).resolve().parent / "kernels"
CANN = Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest"))
INCLUDES = (
    pto_isa_include_dir(),
    FLASH_KERNELS_DIR,
    TP_KERNELS_DIR,
    CANN / "asc",
    CANN / "asc/include/basic_api",
    CANN / "asc/include",
    CANN / "include",
)


def materialize_kernel_source(text: str, *dependencies: Path) -> Path:
    """Disable device assertion strings before including any PTO headers."""
    guard = "#if defined(__CCE_AICORE__) && !defined(NDEBUG)\n#define NDEBUG\n#endif\n"
    return _materialize(guard + text, *dependencies)


def prefill_batch_layout(args):
    """Resolve the single request served by this TP group."""
    capacity = args.tokens
    if getattr(args, "requests", 1) != 1 or getattr(args, "dp", 1) not in (1, None):
        raise ValueError("Pure TP prefill serves a single request")
    if not 0 < capacity <= PREFILL_MAX_TOKENS:
        raise ValueError(f"Expected chunk capacity between 1 and {PREFILL_MAX_TOKENS}")

    def single(value, default):
        if value is None:
            return default
        while isinstance(value, (list, tuple)):
            if len(value) != 1:
                raise ValueError("Pure TP prefill serves one request per group")
            value = value[0]
        return int(value)

    count = single(getattr(args, "dp_tokens", None), None)
    length = single(getattr(args, "query_lens", None), capacity if count is None else count)
    if count is not None and count != length:
        raise ValueError("Token count and scheduled query length differ")
    prefix = 127 if getattr(args, "case", "normal") == "prefix" else 0
    start = single(getattr(args, "start_pos", None), prefix)
    if not 0 <= length <= capacity or start < 0 or start + length > M.max_position_embeddings:
        raise ValueError("Chunk exceeds prefill capacity or position range")
    return [[length]], [[start]]


def prefill_window_pages(lengths, starts):
    """Size a rolling target and draft window for the next verification step."""
    if len(lengths) != 1 or len(starts) != 1:
        raise ValueError("Expected one prompt length and start")
    limit = starts[0] + lengths[0] + DECODE_SEQ
    return _window_pages((limit + BLOCK_SIZE - 1) // BLOCK_SIZE)


def _window_pages(prefix_pages):
    retained = (M.sliding_window + DECODE_SEQ + BLOCK_SIZE - 2) // BLOCK_SIZE + 1
    return max(MIN_WINDOW_TABLE_PAGES, min(prefix_pages, retained))


def prefill_page_tables(pages, window_pages, draft_pages, *, cache_state=None, window_block_table=None):
    """Resolve per-rank physical page permutations shared by prefill and decode."""
    retained = cache_state if cache_state is not None else {}

    def table(name, size, default=None, *, draft=False):
        value = retained.get(name, default)
        identity = torch.arange(size, dtype=torch.int32)[None]
        if draft:
            identity = identity.repeat(DSPARK_DRAFT_LAYERS, 1, 1)
        if value is None:
            return identity
        if not isinstance(value, torch.Tensor) or value.dtype != torch.int32 or value.shape != identity.shape:
            raise ValueError(f"Expected INT32 {name} with shape {tuple(identity.shape)}")
        if not torch.equal(value.sort().values, identity):
            raise ValueError(f"Invalid or duplicate physical pages in {name}")
        return value

    window = table("target_window_table", window_pages, window_block_table)
    if window_block_table is not None and not torch.equal(window, window_block_table):
        raise ValueError("Cannot remap retained target window pages")
    tables = dict(target_window_table=window, state_block_table=table("state_block_table", 1))
    for family in ("c2a", "c1a"):
        # The compressed record and its index use a single gather and publication slot.
        target = f"target_{family}_table"
        index = f"{family}_index_block_table"
        tables[target] = table(target, pages, retained.get(index))
        tables[index] = table(index, pages) if index in retained else tables[target].clone()
        if not torch.equal(tables[target], tables[index]):
            raise ValueError(f"{target} and {index} must map the same physical pages")
    if draft_pages is not None:
        draft = table("draft_table", draft_pages, draft=True)
        # All three draft layers publish through the same slot vector.
        if not torch.equal(draft, draft[:1].expand_as(draft)):
            raise ValueError("All draft_table banks must map the same physical pages")
        tables["draft_table"] = draft
    return tables


def paged_slots(
    positions: torch.Tensor,
    request_ids: torch.Tensor,
    block_table: torch.Tensor,
    storage_block_size: int = BLOCK_SIZE,
    logical_divisor: int = 1,
    publish_only_complete: bool = False,
    *,
    rolling: bool = False,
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
    *,
    rolling: bool = False,
    swa_valid_starts: torch.Tensor | None = None,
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


def make_prefill_plan(
    window_indices,
    query_lens,
    starts,
    history_capacity,
    block_table=None,
    ratio=0,
    main_capacity=1,
    pool_rows=1,
):
    """Translate request-order metadata, never infer a logical position from a reused ring slot."""

    if ratio and (block_table is None or len(block_table) < len(query_lens)):
        raise ValueError("Missing compressed cache block table")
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
        history[h : h + retained] = first_history
        t = torch.arange(n)[:, None]
        width = (start + t + 1).clamp(max=128)
        lane = torch.arange(128)
        relative = t - width + 1 + lane
        logical = torch.where(relative < 0, h + retained + relative, history_capacity + row + relative)
        live = (lane < width) & (window_indices[row : row + n] >= 0)
        if retained and (first_history < 0).any():
            # Historical keys cannot enter the causal window after the first query.
            # An absent source is a zero-filled, masked slot, never a live key for a later row.
            referenced = relative[live & (relative < 0)] + retained
            if (first_history[referenced] < 0).any():
                raise ValueError("a later query references a historical SWA row with no physical slot")
        indices[row : row + n] = torch.where(live, logical, -1).int()
        if ratio:
            page = 128 // ratio
            logical_main = torch.arange((start + n) // ratio)
            if len(logical_main) > block_table.shape[1] * page:
                raise ValueError("Compressed block table is too short")
            ids = block_table[req, logical_main // page].long()
            physical = ids * page + logical_main % page
            count = len(physical)
            if (ids < 0).any() or (physical >= pool_rows).any() or c + count > main_capacity:
                raise ValueError("compressed cache plan exceeds its page table or workspace")
            main[c : c + count] = physical.int()
            c += count
        row += n
        h += retained
    return indices, history, main


def prefill_index_metadata(query_lens, starts, ratio, capacity):
    """Return gathered key starts, exclusive ends and visible lengths in packed query order."""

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
    """Keep the latest scheduled writer for each retained physical slot."""
    if window <= 0 or any(n < 0 for n in query_lens) or sum(query_lens) > len(slots):
        raise ValueError("Invalid scheduled lengths for the window slot vector")
    result = slots.clone()
    begin = 0
    for n in query_lens:
        result[begin : begin + max(0, n - window)] = -1
        begin += n
    result[begin:] = -1
    live = torch.where(result >= 0)[0]
    _, inverse = torch.unique(result[live], return_inverse=True)
    last = torch.full_like(live, -1)
    last.scatter_reduce_(0, inverse, live, reduce="amax")
    result[live[live != last[inverse]]] = -1
    return result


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


def compare_prefill_rows(actual, expected, counts, compare, **kwargs):
    """Check each rank's live rows at the operator tolerance and its padding exactly."""
    for rank, count in enumerate(counts):
        if not 0 <= count <= actual.shape[1]:
            return False, f"Invalid live row count {count} on rank {rank}"
        if count:
            ok, detail = compare(actual[rank, :count], expected[rank, :count], **kwargs)
            if not ok:
                return False, f"Rank {rank} live rows failed. {detail}"
        if torch.count_nonzero(actual[rank, count:]):
            return False, f"Rank {rank} has nonzero output padding"
    return True, ""


def prefill_ring_heap(peak, minimum=GIB, *, entry=None):
    # HBG plans the whole graph in ring zero. TMR assigns scopes by depth.
    heap = max(minimum, 1 << (peak - 1).bit_length())
    if entry is None:
        return (heap,) * 4
    scope = max(minimum, 1 << (entry - 1).bit_length())
    return (heap, scope, scope, scope)


def init_decode_handoff_state(
    prompt,
    next_token,
    limit=None,
    *,
    generation=1,
    tp_size=TP_SIZE,
    window_pages=None,
    prefix_pages=None,
    cache_state=None,
):
    """Bind a completed DSpark plan to decode.

    For external identity-mapped pools, supplying both page counts without a
    plan declares that the caller populated the full target and draft windows.
    """
    prompt = torch.as_tensor(prompt, dtype=torch.int64)
    if prompt.ndim != 1 or tp_size not in (2, 4, 8):
        raise ValueError("Expected one prompt vector and TP2, TP4 or TP8")
    length = prompt.numel()
    if limit is None:
        limit = min(M.max_position_embeddings, length + DECODE_SEQ)
    if not length < limit <= M.max_position_embeddings:
        raise ValueError("The decode position limit must include the pending anchor")
    if (prompt < 0).any() or (prompt >= M.vocab_size).any() or not 0 <= next_token < M.vocab_size:
        raise ValueError("Prompt and anchor must be raw vocabulary IDs")
    required = (limit + BLOCK_SIZE - 1) // BLOCK_SIZE
    if cache_state is not None:
        if "draft_window_cache" not in cache_state:
            raise ValueError("Decode handoff requires DSpark draft window publication")
        required_start = max(0, length - M.sliding_window)
        starts = (cache_state.get("window_valid_start"), cache_state.get("draft_window_valid_start"))
        covered = all(first is not None and 0 <= first <= required_start for first in starts)
        if cache_state.get("window_valid_end") != length or not covered:
            raise ValueError("Decode handoff requires a complete target and draft sliding window")
        pages = cache_state["compressed_cache_pool"].shape[0] // 5
        windows = cache_state["window_cache_pool"].shape[0] // M.num_hidden_layers
        if prefix_pages not in (None, pages) or window_pages not in (None, windows):
            raise ValueError("Decode page counts disagree with the retained pools")
        prefix_pages, window_pages = pages, windows
        draft_pages = cache_state["draft_window_cache"].shape[1]
    else:
        if prefix_pages is None or window_pages is None:
            raise ValueError("Pass the completed prefill plan or both external cache page counts")
        draft_pages = window_pages
    if prefix_pages < required or min(window_pages, draft_pages) < MIN_WINDOW_TABLE_PAGES:
        raise ValueError("Insufficient pages for the requested decode capacity")

    tables = prefill_page_tables(prefix_pages, window_pages, draft_pages, cache_state=cache_state)

    tokens = torch.full((tp_size, 1, DECODE_SEQ), -1, dtype=torch.int64)
    tokens[..., 0] = int(next_token)
    meta = torch.zeros((tp_size, 1, REJECTION_STATE_META_WIDTH), dtype=torch.int32)
    # Valid, generation, anchor position, committed length, draft count, limit, proposal format.
    header = torch.tensor([1, generation, length, length, 0, limit, 0], dtype=torch.int32)
    start = STATE_ENGRAM_HISTORY_START
    meta[..., :start] = header
    history = prompt[-STATE_ENGRAM_HISTORY_WIDTH:].flip(0)
    meta[..., start : start + STATE_ENGRAM_HISTORY_WIDTH] = -1
    meta[..., start : start + len(history)] = history.int()
    return dict(
        slot_ids=torch.zeros((tp_size, 1), dtype=torch.int32),
        generations=torch.full((tp_size, 1), generation, dtype=torch.int32),
        state_tokens=tokens,
        state_meta=meta,
        **{name: table.unsqueeze(0).expand(tp_size, *table.shape).clone() for name, table in tables.items()},
    )


def pack_fp4_cache(values, scale, *, round_to_even=True):
    """Pack E2M1 with the source layer's tie rule and signed zero."""
    grouped = values.float().unflatten(-1, (scale.shape[-1], -1))
    normalized = (grouped / scale.float().unsqueeze(-1)).flatten(-2)
    levels = FP4_VALUES[:8].to(values.device)
    boundaries = (levels[1:] + levels[:-1]) / 2
    magnitude = normalized.abs()
    lower = torch.bucketize(magnitude, boundaries)
    if round_to_even:
        tie_up = (magnitude == boundaries[lower.clamp_max(6)]) & ((lower & 1) != 0)
        lower = lower + tie_up
    indices = lower.to(torch.uint8) | (normalized.signbit().byte() << 3)
    return pack_fp4_e2m1(indices)


def pack_prefill_cache(values, ratio=0):
    """Encode BF16 rows in lowlat window, C1A or C2A format."""
    if values.shape[-1] != HEAD_DIM or ratio not in (0, 1, 2):
        raise ValueError("Expected 512 values and compression ratio 0, 1 or 2")
    values = values.bfloat16()
    if ratio:
        peak = values.float().unflatten(-1, (-1, 16)).abs().amax(-1)
        factors = (peak * (1.0 / 6.0)).clamp_min(2**-9).bfloat16()
        payload = pack_fp4_cache(values, factors, round_to_even=ratio == 1)
    else:
        data, codes = quantize_mxfp8_upward_e8m0(values)
        payload = data.view(torch.uint8)
        factors = (codes.short() << 7).view(torch.bfloat16)
    return torch.cat((payload, factors.view(torch.uint8)), dim=-1)


def unpack_prefill_cache(packed):
    """Materialize the BF16 workspace read by FlashMLA."""
    compressed = packed.shape[-1] == COMPRESSED_CACHE_BYTES
    payload, scales = unpack_quantized_cache(packed, compressed)
    values = unpack_fp4_e2m1(payload) if compressed else payload.float()
    return (values * scales.float().repeat_interleave(16 if compressed else 32, -1)).bfloat16()


def golden_tp_o_proj(payload, scales, wo_a, wo_a_scale, wo_b, wo_b_scale):
    """Project FlashMLA bytes, dropping each sender's scale padding independently."""
    rows, width = payload.shape
    tp = WIDTH // width
    if width * tp != WIDTH or tp not in (2, 4, 8) or rows % tp or scales.shape[1] % tp:
        raise ValueError("Inconsistent sequence shards")
    codes = scales.reshape(width // 64, tp, -1)[:, :, : rows // tp]
    codes = codes.permute(1, 2, 0).contiguous().view(torch.uint8).reshape(rows, width // MX_GROUP)
    factors = decode_e8m0(codes)
    weights = unpack_fp8_nz(wo_a).float().unflatten(0, (-1, MX_GROUP))
    gains = decode_e8m0(unpack_mx_b_scale(wo_a_scale))
    groups = []
    for bank in range(width // 4096):
        span = slice(bank * 128, (bank + 1) * 128)
        x = payload[:, bank * 4096 : (bank + 1) * 4096].float().unflatten(-1, (128, MX_GROUP))
        partial = torch.einsum("mgk,gkn->mgn", x, weights[span])
        scaled = partial * factors[:, span, None] * gains[span]
        groups.append(scaled.sum(1).bfloat16())
    latent = torch.cat(groups, dim=-1)
    return golden_mxfp8_linear_grouped_sum(
        latent, unpack_fp8_nz(wo_b), wo_b_scale, output_dtype=torch.bfloat16
    )
