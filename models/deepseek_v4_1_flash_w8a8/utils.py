# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Metadata lowering and shared validation helpers for prefill and decode."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
import os
from pathlib import Path

import torch

from config import BLOCK_SIZE, DSPARK, PREFILL_MAX_TOKENS, DeepSeekV41Config, FLASH as M


@dataclass(frozen=True)
class Acceptance:
    matched_drafts: int
    committed_rows: int
    emitted_ids: tuple[int, ...]
    anchor_position: int
    anchor_id: int
    finished: bool


def accept(anchor_position, drafts, target_ids, *, remaining, eos_ids=()):
    """Commit the old anchor and matched drafts; emit the matching prefix and bonus."""
    if anchor_position < 0 or remaining <= 0:
        raise ValueError("acceptance requires a valid anchor and positive output budget")
    if len(drafts) not in (0, DSPARK.query_rows) or len(target_ids) != len(drafts) + 1:
        raise ValueError("verification requires one anchor row plus zero or five draft rows")
    matched = 0
    while matched < len(drafts) and drafts[matched] == target_ids[matched]:
        matched += 1
    proposed = tuple(int(token) for token in drafts[:matched]) + (int(target_ids[matched]),)
    emitted = proposed[:remaining]
    for index, token in enumerate(emitted):
        if token in eos_ids:
            emitted = emitted[:index + 1]
            break
    finished = len(emitted) == remaining or emitted[-1] in eos_ids
    # The final emitted token remains pending, including EOS and length-limited exits.
    committed = len(emitted)
    return Acceptance(matched, committed, emitted, anchor_position + committed, emitted[-1], finished)


def use_drafter(anchor_position, *, remaining, context_capacity):
    return remaining >= DSPARK.verify_rows and anchor_position + DSPARK.verify_rows <= context_capacity


def draft_metadata(anchor_position):
    """Map the last 128 context rows and five noncausal query rows to three cyclic pages."""
    if anchor_position < 0:
        raise ValueError("anchor position must be non-negative")
    first = max(0, anchor_position - DSPARK.context_rows)
    positions = torch.arange(first, anchor_position + DSPARK.query_rows, dtype=torch.int64)
    physical = context_slots(positions)
    indices = torch.full((DSPARK.query_rows, DSPARK.attention_indices), -1, dtype=torch.int32)
    indices[:, :positions.numel()] = physical.to(torch.int32)
    query_positions = torch.arange(anchor_position, anchor_position + DSPARK.query_rows, dtype=torch.int32)
    return query_positions, physical[-DSPARK.query_rows:], indices


def context_slots(positions):
    return (positions // BLOCK_SIZE % DSPARK.context_pages) * BLOCK_SIZE + positions % BLOCK_SIZE


def packed_query_lengths(tokens, requests, query_lens=None):
    """Use explicit request lengths or a balanced packed token split."""
    if query_lens is None:
        return [tokens // requests + (index < tokens % requests) for index in range(requests)]
    if len(query_lens) != requests or sum(query_lens) != tokens or any(length <= 0 for length in query_lens):
        raise ValueError("query_lens must contain one positive length per request and sum to tokens")
    return list(query_lens)


def paged_slots(
    positions: torch.Tensor,
    request_ids: torch.Tensor,
    block_table: torch.Tensor,
    storage_block_size: int = BLOCK_SIZE,
    logical_divisor: int = 1,
    publish_only_complete: bool = False,
) -> torch.Tensor:
    """Map logical token positions to flattened physical cache rows."""
    if positions.ndim != 1 or request_ids.shape != positions.shape or block_table.ndim != 2:
        raise ValueError("positions/request_ids must be matching vectors and block_table must be a matrix")
    if storage_block_size <= 0 or logical_divisor <= 0:
        raise ValueError("storage_block_size and logical_divisor must be positive")
    if any(value.dtype not in (torch.int32, torch.int64) for value in (positions, request_ids, block_table)):
        raise ValueError("positions, request_ids and block_table must contain integer indices")
    partial = publish_only_complete and logical_divisor > 1
    active_positions, active_requests = positions, request_ids
    if partial:
        publish = (positions + 1).remainder(logical_divisor) == 0
        active_positions, active_requests = positions[publish], request_ids[publish]
    logical = torch.div(active_positions, logical_divisor, rounding_mode="floor")
    logical_block = torch.div(logical, storage_block_size, rounding_mode="floor")
    offset = logical.remainder(storage_block_size)
    if bool(((active_requests < 0) | (active_requests >= block_table.shape[0])).any()):
        raise ValueError("published request id is outside the block table")
    if bool(((logical_block < 0) | (logical_block >= block_table.shape[1])).any()):
        raise ValueError("block table does not cover a required logical page")
    physical = block_table[active_requests.long(), logical_block.long()]
    if bool((physical < 0).any()):
        raise ValueError("required logical page has no physical allocation")
    mapped = physical.long() * storage_block_size + offset.long()
    if partial:
        slots = torch.full_like(positions, -1, dtype=torch.int64)
        slots[publish] = mapped
        return slots
    return mapped


def history_pool_size(history_pages: int, slots: int, budget: int | None = None) -> int:
    """Return data pages per DP and compressed source, excluding the sentinel page."""
    if history_pages < 1 or slots < 1:
        raise ValueError("history_pages and slots must be positive")
    maximum = history_pages * slots
    if budget is None:
        return maximum
    if type(budget) is not int or not history_pages <= budget <= maximum:
        raise ValueError(f"History pool needs {history_pages}..{maximum} data pages per DP")
    return budget


def sliding_page_table(history_table: torch.Tensor, slots: torch.Tensor,
                       chunk_capacity: int = PREFILL_MAX_TOKENS) -> tuple[torch.Tensor, int]:
    """Return the SWA page map and data pages per request slot for a Prefill/Decode pair."""
    if history_table.ndim != 2 or slots.shape != (history_table.shape[0],):
        raise ValueError("Provide one stable request slot per block-table row")
    if type(chunk_capacity) is not int or not 1 <= chunk_capacity <= PREFILL_MAX_TOKENS:
        raise ValueError(f"Sliding-window chunk capacity must be in 1..{PREFILL_MAX_TOKENS}")
    width = history_table.shape[1]
    if width <= 16384 // BLOCK_SIZE:
        return history_table, width
    pages = (chunk_capacity + M.sliding_window - 1 + BLOCK_SIZE - 1) // BLOCK_SIZE
    logical = torch.arange(width, dtype=torch.int32, device=history_table.device)
    mapped = slots[:, None] * pages + logical.remainder(pages)
    return mapped.masked_fill(history_table < 0, -1), pages


def window_metadata(
    positions: torch.Tensor,
    request_ids: torch.Tensor,
    block_table: torch.Tensor,
    window: int = M.sliding_window,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build paged write slots plus causal indices for the visible sliding window."""
    slots = paged_slots(positions, request_ids, block_table)
    lens = torch.minimum(positions + 1, torch.full_like(positions, window)).to(torch.int32)
    offsets = torch.arange(window, device=positions.device)
    starts = positions - lens.to(positions.dtype) + 1
    visible = starts.unsqueeze(-1) + offsets
    valid = offsets.unsqueeze(0) < lens.unsqueeze(-1)
    safe_positions = torch.minimum(visible, positions.unsqueeze(-1))
    pages = torch.div(safe_positions, BLOCK_SIZE, rounding_mode="floor")
    physical = block_table[request_ids.long().unsqueeze(-1), pages]
    if bool((physical < 0).any()):
        raise ValueError("required logical page has no physical allocation")
    indices = physical.long() * BLOCK_SIZE + safe_positions.remainder(BLOCK_SIZE)
    return slots, indices.masked_fill_(~valid, -1).int(), lens


def _copy_cache_rows(destination: torch.Tensor, source: torch.Tensor, rows: torch.Tensor) -> None:
    destination_rows = destination.flatten(0, 1).view(torch.uint8)
    source_rows = source.contiguous().view(torch.uint8).reshape_as(destination_rows[rows])
    destination_rows[rows] = source_rows


def _publish_quantized_cache(
    payload: torch.Tensor,
    scale: torch.Tensor,
    values: torch.Tensor,
    slots: torch.Tensor,
    quantize: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize and replace only mapped rows in a packed cache pair."""
    updated_payload = payload.clone()
    updated_scale = scale.clone()
    valid = slots >= 0
    rows = slots[valid].to(torch.int64)
    if rows.numel():
        row_payload, row_scale = quantize(values[valid])
        _copy_cache_rows(updated_payload, row_payload, rows)
        _copy_cache_rows(updated_scale, row_scale, rows)
    return updated_payload, updated_scale


# model config
ROPE_DIM = M.qk_rope_head_dim


def precompute_rope_tables(
    sequence_length: int,
    compressed_attention: bool,
    config: DeepSeekV41Config = M,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return FP32 cosine and sine tables for adjacent-pair rotary embedding."""
    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive")
    dim = config.qk_rope_head_dim
    base = config.compress_rope_theta if compressed_attention else config.rope_theta
    frequencies = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if compressed_attention:

        def corrected_dimension(rotations: int) -> float:
            numerator = config.original_max_position_embeddings
            return dim * math.log(numerator / (rotations * 2 * math.pi)) / (2 * math.log(base))

        low = max(math.floor(corrected_dimension(config.beta_fast)), 0)
        high = min(math.ceil(corrected_dimension(config.beta_slow)), dim - 1)
        ramp = torch.arange(dim // 2, dtype=torch.float32)
        ramp = ((ramp - low) / max(high - low, 1e-3)).clamp(0, 1)
        smooth = 1 - ramp
        frequencies = frequencies / config.rope_factor * (1 - smooth) + frequencies * smooth
    angles = torch.outer(torch.arange(sequence_length, dtype=torch.float32), frequencies)
    return angles.cos(), angles.sin()


def prepare_forward_rope_tables(
    sequence_length: int,
    tables: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepare or reuse full FP32 tables with profile order base, compressed."""
    if not 1 <= sequence_length <= M.max_position_embeddings:
        raise ValueError("RoPE capacity must fit the model position range")
    if tables is None:
        base_cos, base_sin = precompute_rope_tables(sequence_length, False)
        compressed_cos, compressed_sin = precompute_rope_tables(sequence_length, True)
        return torch.stack((base_cos, compressed_cos)), torch.stack((base_sin, compressed_sin))
    freqs_cos, freqs_sin = tables
    for value in (freqs_cos, freqs_sin):
        if value.device.type != "cpu" or value.dtype != torch.float32 or not value.is_contiguous():
            raise ValueError("full RoPE tables must be contiguous CPU FP32 tensors")
        if value.ndim != 3 or value.shape[0] != 2 or value.shape[2] != ROPE_DIM // 2:
            raise ValueError("full RoPE tables must have shape [2, rows, rope_dim // 2]")
        if not sequence_length <= value.shape[1] <= M.max_position_embeddings:
            raise ValueError("full RoPE tables must cover the retained history capacity")
    if freqs_cos.shape != freqs_sin.shape:
        raise ValueError("full RoPE cosine and sine tables must have the same shape")
    return freqs_cos, freqs_sin


_CANN_INCLUDE_SUBDIRS = (
    "include",
    "asc",
    "asc/impl",
    "asc/include",
    "asc/include/basic_api",
    "asc/include/adv_api",
    "asc/include/utils",
    "asc/include/c_api",
    "asc/include/simt_api",
    "asc/impl/basic_api",
    "asc/impl/adv_api",
    "asc/impl/utils",
    "ascendc/include/highlevel_api",
    "tikcpp/tikcfw",
    "tikcpp/tikcfw/interface",
    "tikcpp/tikcfw/impl",
)


def cann_include_dirs() -> tuple[Path, ...]:
    """Resolve standard CANN devkit include directories from ASCEND_HOME_PATH."""
    cann = Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/latest")).resolve()
    bases = (cann / f"{os.uname().machine}-linux", cann)
    includes = tuple(base / part for base in bases for part in _CANN_INCLUDE_SUBDIRS if (base / part).is_dir())
    if not includes:
        raise RuntimeError(f"No CANN devkit include directories found under ASCEND_HOME_PATH={cann}")
    return includes
