# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Host-side torch helpers for the decode/prefill test fixtures.

Paged-KV metadata lowering, RoPE/YaRN table generation and FRACTAL_NZ weight packing.
"""

from __future__ import annotations

from typing import Any, Callable

import torch
from models.deepseek_v4_flash_lowlat.utils import (
    build_rope_tables as build_rope_tables,
    precompute_freqs_cos_sin as precompute_freqs_cos_sin,
    rope_profile_for_compress_ratio as rope_profile_for_compress_ratio,
    materialize_token_rope_tables as materialize_token_rope_tables,
    materialize_half_rope_tables as materialize_half_rope_tables,
    int8_quant_per_row as int8_quant_per_row,
    quant_w_per_channel as quant_w_per_channel,
    mask_uncommitted_compressed_boundaries as mask_uncommitted_compressed_boundaries,
    state_slot_mapping as state_slot_mapping,
    _find_correction_range,
    _linear_ramp_factor,
    _torch_dtype,
    DECODE_START_POS,

)
from models.deepseek_v4_flash_lowlat.prefill_ops.prefill_metadata import CHECKPOINTS_PER_TILE, METADATA_TOKEN_TILE

from models.deepseek_v4_flash_lowlat.config import FLASH as M
from models.deepseek_v4_flash_lowlat.prefill_ops.prefill_metadata import BLOCK_SIZE, C4A_COMPRESSOR_BLOCK_SIZE, C128_COMPRESSOR_BLOCK_SIZE


# --- Paged-KV metadata lowering. ---

DECODE_BATCH = 64
DECODE_SEQ = 8

def checkpoint_ends_tensor(checkpoints, *, starts, lengths):
    """Pack ordered boundaries into bounded request-local projection tiles."""
    if len(checkpoints) != len(starts) or len(starts) != len(lengths) or not lengths or min(lengths) <= 0:
        raise ValueError("checkpoint metadata requires one positive extent per request")
    tiles = (max(lengths) + METADATA_TOKEN_TILE - 1) // METADATA_TOKEN_TILE
    result = torch.zeros((len(checkpoints), tiles, CHECKPOINTS_PER_TILE), dtype=torch.int32)
    for index, values in enumerate(checkpoints):
        values = [values] if isinstance(values, int) else list(values)
        if any(v < 0 for v in values):
            raise ValueError("checkpoint boundaries must be nonnegative")
        values = sorted(set(v for v in values if v))
        buckets = [[] for _ in range(tiles)]
        for boundary in values:
            if starts[index] < boundary <= starts[index] + lengths[index]:
                buckets[(boundary - starts[index] - 1) // METADATA_TOKEN_TILE].append(boundary)
        for tile, ends in enumerate(buckets):
            if len(ends) > CHECKPOINTS_PER_TILE:
                raise ValueError("at most six checkpoint boundaries may end in one projection tile")
            result[index, tile, :len(ends)] = torch.tensor(ends, dtype=torch.int32)
    return result


def prefill_state_fixture(
    start_pos, token_count, checkpoint_end, *, history, block_size, table, physical_blocks,
):
    """Allocate non-aliasing entry and publication rows for checkpoint fixtures."""
    positions = torch.arange(start_pos, start_pos + token_count, dtype=torch.int64)
    checkpoints = [checkpoint_end] if isinstance(checkpoint_end, int) else list(checkpoint_end)
    if any(v < 0 for v in checkpoints):
        raise ValueError("checkpoint boundaries must be nonnegative")
    if not any(checkpoints):
        return table, table[positions // block_size].long() * block_size + positions % block_size, physical_blocks
    if max(checkpoints) > len(table) * block_size:
        raise ValueError("fixture checkpoint exceeds the model context")
    read_first = max(0, start_pos - history) // block_size
    read_stop = (start_pos + block_size - 1) // block_size
    read_blocks = read_stop - read_first
    write_first = start_pos // block_size
    write_blocks = (start_pos + token_count + block_size - 1) // block_size - write_first
    table = torch.full_like(table, -1)
    table[read_first:read_stop] = torch.arange(read_blocks, dtype=table.dtype).flip(0)
    pages = torch.arange(read_blocks, read_blocks + write_blocks, dtype=torch.int64).flip(0)
    if start_pos % block_size:
        pages[0] = table[write_first]
    mapping = pages[positions // block_size - write_first] * block_size + positions % block_size
    return table, mapping, max(physical_blocks, read_blocks + write_blocks)


def validate_prefill_state_checkpoint(
    tensors, *, history, block_size, tail, table_name="compress_state_block_table", slot_name="state_slot_mapping",
):
    """Reject missing/aliased checkpoint publication in the Host reference only.

    Callers retain published checkpoint pages across forwards with their normal
    snapshot/COW lifetime rules. Kernel execution never performs this scan.
    """
    checkpoints = tensors["state_checkpoint_ends"][0].reshape(-1).tolist()
    if not any(checkpoints):
        return
    positions = tensors["position_ids"].tolist()
    start, end = positions[0], positions[-1] + 1
    if positions != list(range(start, end)) or any(b < 0 for b in checkpoints):
        raise ValueError("checkpoint validation requires consecutive positions and a nonnegative checkpoint")
    mapping = tensors[slot_name].tolist()
    table = tensors[table_name][0]
    capacity = tensors["compress_state"].shape[0] * block_size

    def row(position):
        if position >= start:
            result = int(mapping[position - start])
        else:
            block = position // block_size
            result = int(table[block]) * block_size + position % block_size if block < len(table) else -1
        if not 0 <= result < capacity:
            raise ValueError(f"missing checkpoint state at position {position}")
        return result

    owners = {}
    retained = {}
    for position in range(max(0, start - history), start):
        physical = row(position)
        if physical in owners and owners[physical] != position:
            raise ValueError("entry state rows alias")
        owners[physical] = position
        if any(b - history <= position < b for b in checkpoints):
            retained[physical] = position
    for offset in range(0, len(positions), 512):
        tile_start, tile_end = start + offset, min(start + offset + 512, end)
        published = set(range(max(tile_start, tile_end - tail), tile_end))
        for boundary in checkpoints:
            published.update(range(max(tile_start, boundary - history), min(tile_end, boundary)))
        writes = {}
        for position in published:
            physical = row(position)
            if (physical in writes and writes[physical] != position
                    or physical in retained and retained[physical] != position):
                raise ValueError("checkpoint publication rows alias")
            writes[physical] = position
        owners.update(writes)
        retained.update((p, q) for p, q in writes.items() if any(b - history <= q < b for b in checkpoints))
    # A target may lie in a later/earlier chunk. Validate this forward's
    # checkpoint fragment and entry history, never invent an absent full window.
    windows = [(max(0, start - history, b - history), min(b, end)) for b in checkpoints if b]
    windows.append((max(0, end - history), end))
    for begin, stop in windows:
        for position in range(begin, stop):
            if owners.get(row(position)) != position:
                raise ValueError(f"checkpoint or terminal state was overwritten at position {position}")


def resolve_start_positions(
    start_pos: int | list[int] | tuple[int, ...] | torch.Tensor | None,
    *,
    batch: int = DECODE_BATCH,
    seq: int = DECODE_SEQ,
    max_seq_len: int = M.max_position_embeddings,
    default_fn: Callable[[], torch.Tensor] | None = None,
) -> torch.Tensor:
    if isinstance(start_pos, torch.Tensor):
        starts = start_pos.to(torch.int32).reshape(-1)
    elif isinstance(start_pos, (list, tuple)):
        starts = torch.tensor(start_pos, dtype=torch.int32)
    elif start_pos is not None:
        starts = torch.full((batch,), int(start_pos), dtype=torch.int32)
    elif default_fn is not None:
        starts = default_fn().to(torch.int32)
    else:
        starts = torch.zeros(batch, dtype=torch.int32)
    if starts.shape != (batch,):
        raise ValueError(
            f"decode start positions need {batch} entries, got {starts.numel()}"
        )
    _validate_starts(starts, seq=seq, max_seq_len=max_seq_len)
    return starts


# --- Canonical decode fixture start-position sets, one per attention family. ---
# Each set packs the family's distinct position regimes into the batch dimension
# (one start_pos per request); `long_pos` (the 8k target) adds the long-context
# rolling-state / INT64-slot / long-topk path. Sets are order-preserving-deduped
# (S=1 collapses the `-seq`/`-1` boundary pairs; some regimes also coincide at the
# current constants, e.g. window-1 == state_block*32-1 at ratio 4). Coverage is
# capped at `batch` slots, so sets are kept <= batch to avoid silent truncation.

def _tile_starts(pattern: list[int], batch: int) -> torch.Tensor:
    uniq: list[int] = []
    for p in pattern:
        if p not in uniq:
            uniq.append(int(p))
    vals = torch.empty((batch,), dtype=torch.int32)
    for b in range(batch):
        vals[b] = uniq[b % len(uniq)]
    return vals


# `long_pos` (8k) is listed first in each set so it survives truncation even when
# batch < set size (until coverage is decoupled from batch), then the remaining
# regimes in descending importance.

def swa_decode_start_set(
    *,
    batch: int = DECODE_BATCH,
    window: int = M.sliding_window,
    long_pos: int = DECODE_START_POS,
) -> torch.Tensor:
    # long-context wraparound + in-window boundary + one in-window interior slot.
    pattern = [long_pos, window - 1, 31]
    return _tile_starts(pattern, batch)


def hca_decode_start_set(
    *,
    batch: int = DECODE_BATCH,
    compress_ratio: int = 128,
    state_block_size: int = C128_COMPRESSOR_BLOCK_SIZE,
    long_pos: int = DECODE_START_POS,
) -> torch.Tensor:
    R = compress_ratio
    pattern = [
        long_pos,              # 8k long-context
        R - 1,                 # compress boundary, one cache entry
        R,                     # no new boundary on 1st token; 2nd advances window
        2 * R - 1,             # compressed block crossing
        state_block_size - 1,  # last slot of state page 0
        10,                    # pre-compression, state page 1
    ]
    return _tile_starts(pattern, batch)


def csa_decode_start_set(
    *,
    batch: int = DECODE_BATCH,
    seq: int = DECODE_SEQ,
    compress_ratio: int = 4,
    state_block_size: int = C4A_COMPRESSOR_BLOCK_SIZE,
    cache_tile: int = 64,
    window: int = M.sliding_window,
    long_pos: int = DECODE_START_POS,
) -> torch.Tensor:
    R = compress_ratio
    pattern = [
        long_pos,                   # 8k long-context (rolling state, INT64 slot, topk 4096)
        0,                          # cold start, no valid compressed cache
        (R - min(seq, 2)) % R,      # compress boundary on 2nd token (1st at seq=1)
        R - 1,                      # compress boundary on 1st token
        2 * R - 1,                  # 2nd window with previous-window overlap
        window - 1,                 # sliding-window boundary
        window,                     # post-window ring-cache path
        state_block_size * 32 - 1,  # inner state logical block 31->32 crossing
        R * cache_tile - 1,         # indexer score over exactly one cache tile
        R * 2 * cache_tile - 1,     # indexer score over two cache tiles
    ]
    return _tile_starts(pattern, batch)


def position_ids_from_starts(starts: torch.Tensor, *, seq: int = DECODE_SEQ) -> torch.Tensor:
    offsets = torch.arange(seq, dtype=torch.int32, device=starts.device)
    return starts.to(torch.int32).unsqueeze(1) + offsets.unsqueeze(0)


def kv_seq_lens_from_starts(
    starts: torch.Tensor,
    *,
    seq: int = DECODE_SEQ,
    commit_tokens: int | None = None,
) -> torch.Tensor:
    visible_tokens = seq if commit_tokens is None else commit_tokens
    if visible_tokens < 0 or visible_tokens > seq:
        raise ValueError(f"commit_tokens must be in [0, {seq}], got {visible_tokens}")
    return (starts.to(torch.int64) + visible_tokens).to(torch.int32)


def block_table(
    *,
    batch: int,
    table_blocks: int,
    physical_blocks: int | None = None,
    permuted: bool = False,
    request_slots: int | None = None,
) -> torch.Tensor:
    physical_blocks = table_blocks if physical_blocks is None else physical_blocks
    request_slots = batch if request_slots is None else request_slots
    if request_slots <= 0:
        raise ValueError(f"request_slots must be positive, got {request_slots}")
    if request_slots < batch:
        raise ValueError(f"request_slots must be >= batch, got {request_slots} < {batch}")
    if physical_blocks % request_slots:
        raise ValueError(
            f"physical_blocks must be divisible by request_slots, got {physical_blocks} and {request_slots}"
        )
    table_cols = torch.arange(table_blocks, dtype=torch.int32)
    physical_cols = table_cols % physical_blocks
    if permuted and physical_blocks > 1:
        physical_cols = (physical_cols * 7 + 3) % physical_blocks
    # The physical pool is global and does not grow with batch. Interleave the
    # fixture's logical pages across allocator request slots. ``batch`` may be
    # smaller than the deployment slot count for focused fixtures.
    request_offsets = torch.arange(batch, dtype=torch.int32).unsqueeze(1)
    return (physical_cols.unsqueeze(0) * request_slots + request_offsets) % physical_blocks


def cache_row_from_table(
    table: torch.Tensor,
    slot: int,
    *,
    block_size: int = BLOCK_SIZE,
) -> int:
    """Map one logical slot through a single-request 1D block table.

    Scalar counterpart of :func:`paged_slot_mapping`, which takes a ``[B, blocks]``
    table. Returns ``-1`` for an unmapped page.
    """
    block = slot // block_size
    intra = slot % block_size
    phys_block = int(table[block].item())
    if phys_block < 0:
        return -1
    return phys_block * block_size + intra


def ori_slot_mapping(
    positions: torch.Tensor,
    table: torch.Tensor,
    *,
    block_size: int = BLOCK_SIZE,
) -> torch.Tensor:
    """Map absolute positions into the full paged ori-KV pool.

    Sliding-window visibility is lowered separately by
    :func:`swa_indices_and_lens`; it must not alias physical KV write rows.
    """
    return paged_slot_mapping(positions, table, block_size=block_size)


def paged_slot_mapping(
    positions: torch.Tensor,
    table: torch.Tensor,
    *,
    block_size: int = BLOCK_SIZE,
) -> torch.Tensor:
    """Map absolute positions to flattened physical rows; ``-1`` where unmapped."""
    positions_i64 = positions.to(torch.int64)
    table_i64 = table.to(device=positions.device, dtype=torch.int64)
    logical_blk = positions_i64 // block_size
    intra = positions_i64 % block_size
    in_bounds = logical_blk < table_i64.shape[1]
    clamped_blk = torch.clamp(logical_blk, max=table_i64.shape[1] - 1)
    blk = torch.gather(table_i64, 1, clamped_blk)
    valid = in_bounds & (blk >= 0)
    return torch.where(valid, blk * block_size + intra, -1)


def swa_indices_and_lens(
    positions: torch.Tensor,
    table: torch.Tensor,
    *,
    block_size: int = BLOCK_SIZE,
    window: int = M.sliding_window,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Lower decode SWA windows to physical KV-cache row indices.

    Each visible absolute logical position is translated with the same paged-KV
    block table contract as vLLM:
    ``physical_slot = block_table[req, pos // block_size] * block_size + pos % block_size``.
    Each row is ordered from the oldest visible token to the current token;
    invalid tail columns are padded with -1 and ``lens`` records the valid
    prefix length.
    """
    if positions.ndim != 2:
        raise ValueError("SWA indices expect positions with shape [B, S]")
    positions_i64 = positions.to(torch.int64)
    table_i64 = table.to(device=positions.device, dtype=torch.int64)
    batch, seq = positions_i64.shape
    indices = torch.full((batch * seq, window), -1, dtype=torch.int32, device=positions.device)
    lens = torch.zeros((batch * seq,), dtype=torch.int32, device=positions.device)

    for b in range(batch):
        for s in range(seq):
            t = b * seq + s
            abs_pos = int(positions_i64[b, s].item())
            start = max(0, abs_pos - window + 1)
            valid_len = abs_pos - start + 1
            lens[t] = valid_len
            for k, pos in enumerate(range(start, abs_pos + 1)):
                logical_blk = pos // block_size
                intra = pos % block_size
                if logical_blk >= table_i64.shape[1]:
                    continue
                blk = int(table_i64[b, logical_blk].item())
                if blk >= 0:
                    indices[t, k] = blk * block_size + intra
    return indices, lens


def history_window_swa_indices_and_lens(
    positions: torch.Tensor,
    window_block_table: torch.Tensor,
    *,
    block_size: int = BLOCK_SIZE,
    window: int = M.sliding_window,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Lower historical HCA/CSA window rows to physical KV-cache slots.

    Current decode-chunk positions are excluded from this list because HCA/CSA
    still attend the current speculated tokens through their overlay raw-index
    range. The returned rows are packed oldest-to-newest; invalid tail columns
    are -1. The block table follows the same vLLM-style absolute logical block
    contract as SWA, while physical blocks may still be a small sliding-window
    ring.
    """
    if positions.ndim != 2:
        raise ValueError("history window indices expect positions with shape [B, S]")
    positions_i64 = positions.to(torch.int64)
    table_i64 = window_block_table.to(device=positions.device, dtype=torch.int64)
    batch, seq = positions_i64.shape
    indices = torch.full((batch * seq, window), -1, dtype=torch.int32, device=positions.device)
    lens = torch.zeros((batch * seq,), dtype=torch.int32, device=positions.device)

    for b in range(batch):
        for s in range(seq):
            t = b * seq + s
            abs_pos = int(positions_i64[b, s].item())
            overlay_positions = {int(positions_i64[b, os].item()) for os in range(s + 1)}
            start = max(0, abs_pos - window + 1)
            out_k = 0
            for pos in range(start, abs_pos + 1):
                if pos in overlay_positions:
                    continue
                logical_blk = pos // block_size
                intra = pos % block_size
                if logical_blk >= table_i64.shape[1]:
                    continue
                blk = int(table_i64[b, logical_blk].item())
                if blk >= 0:
                    indices[t, out_k] = blk * block_size + intra
                    out_k += 1
            lens[t] = out_k
    return indices, lens


def compressed_slot_mapping(
    positions: torch.Tensor,
    cmp_block_table: torch.Tensor,
    *,
    compress_ratio: int,
    block_size: int = BLOCK_SIZE,
) -> torch.Tensor:
    positions_i64 = positions.to(torch.int64)
    table_i64 = cmp_block_table.to(device=positions.device, dtype=torch.int64)
    boundary = (positions_i64 + 1) % compress_ratio == 0
    cache_col = positions_i64 // compress_ratio
    logical_blk = cache_col // block_size
    intra = cache_col % block_size
    in_bounds = logical_blk < table_i64.shape[1]
    clamped_blk = torch.clamp(logical_blk, max=table_i64.shape[1] - 1)
    blk = torch.gather(table_i64, 1, clamped_blk)
    valid = boundary & in_bounds & (blk >= 0)
    return torch.where(valid, blk * block_size + intra, -1)


def _validate_starts(starts: torch.Tensor, *, seq: int, max_seq_len: int) -> None:
    if bool((starts < 0).any()):
        raise ValueError("decode start positions must be non-negative")
    if bool((starts.to(torch.int64) + seq > max_seq_len).any()):
        raise ValueError(f"decode start positions plus seq length must fit MAX_SEQ_LEN={max_seq_len}")


# --- RoPE/YaRN table generation. ---


def token_local_rope(
    config: Any,
    compress_ratio: int,
    position_ids: torch.Tensor,
    *,
    max_seq_len: int | None = None,
    rope_dim: int | None = None,
    dtype: torch.dtype | str = torch.bfloat16,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute only the RoPE rows used by the supplied absolute positions."""
    dim = int(rope_dim if rope_dim is not None else config.qk_rope_head_dim)
    if dim <= 0 or dim % 2 != 0:
        raise ValueError(f"RoPE dim must be a positive even integer, got {dim}")
    positions_i64 = position_ids.to(torch.int64).reshape(-1)
    seq_len = int(
        max_seq_len if max_seq_len is not None else config.max_position_embeddings
    )
    if bool((positions_i64 < 0).any()) or bool((positions_i64 >= seq_len).any()):
        raise ValueError(f"RoPE positions must be in [0, {seq_len})")

    out_dtype = _torch_dtype(dtype)
    out_device = torch.device(device) if device is not None else position_ids.device
    base, original_seq_len = rope_profile_for_compress_ratio(config, compress_ratio)
    half_dim = dim // 2
    inv_freq = 1.0 / (
        float(base)
        ** (torch.arange(0, dim, 2, dtype=torch.float32, device=out_device) / dim)
    )
    if original_seq_len > 0:
        low, high = _find_correction_range(
            int(config.beta_fast),
            int(config.beta_slow),
            dim,
            float(base),
            int(original_seq_len),
        )
        smooth = 1 - _linear_ramp_factor(low, high, half_dim, device=out_device)
        inv_freq = (
            inv_freq / float(config.rope_factor) * (1 - smooth)
            + inv_freq * smooth
        )
    positions = positions_i64.to(device=out_device, dtype=torch.float32)
    angles = torch.outer(positions, inv_freq)
    cos_half = torch.cos(angles)
    sin_half = torch.sin(angles)
    return (
        torch.cat([cos_half, cos_half], dim=-1).to(out_dtype).contiguous(),
        torch.cat([sin_half, sin_half], dim=-1).to(out_dtype).contiguous(),
    )


# --- INT8 quantization. ---


# --- FRACTAL_NZ weight packing. ---
# A ``pl.NZ`` parameter asserts the GM bytes are already in pto-isa fractal order:
# c0 contiguous elements form one 32-byte C0 line, 16 rows form one fractal, and
# column blocks walk outermost. The fixture packs, the golden reads back logically.
NZ_FRACTAL_ROWS = 16
NZ_C0_BYTES = 32


def pack_nz(logical: torch.Tensor) -> torch.Tensor:
    """Reorder the trailing ``[R, C]`` of a row-major tensor into NZ fractal order."""
    rows, cols = logical.shape[-2:]
    c0 = NZ_C0_BYTES // logical.element_size()
    assert rows % NZ_FRACTAL_ROWS == 0, f"NZ needs {NZ_FRACTAL_ROWS}-row fractals, got {rows} rows"
    assert cols % c0 == 0, f"NZ needs whole C0 lines of {c0} elements, got {cols} cols"
    blocked = logical.reshape(-1, rows // NZ_FRACTAL_ROWS, NZ_FRACTAL_ROWS, cols // c0, c0)
    return blocked.permute(0, 3, 1, 2, 4).contiguous().reshape(logical.shape)


def unpack_nz(packed: torch.Tensor) -> torch.Tensor:
    """Restore NZ-ordered bytes to the logical row-major ``[..., R, C]`` tensor."""
    rows, cols = packed.shape[-2:]
    c0 = NZ_C0_BYTES // packed.element_size()
    blocked = packed.reshape(-1, cols // c0, rows // NZ_FRACTAL_ROWS, NZ_FRACTAL_ROWS, c0)
    return blocked.permute(0, 2, 3, 1, 4).contiguous().reshape(packed.shape)
