# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Translate retained CP1 packed prefill caches to the native B=1 layout."""

import torch

from .compressor import STATE_RING
from .config import (
    C1A_STORAGE_ROWS, C2A_STORAGE_ROWS, COMPRESSED_CACHE_BYTES, HEAD_DIM, INDEX_ROW_BYTES,
    LAYERS, VOCAB, WINDOW, WINDOW_CACHE_BYTES,
)
from .decode_shapes import M_TILE


def _slots(table, rows, page):
    indices = torch.arange(rows, dtype=torch.int64)
    pages, offsets = indices // page, indices % page
    if table.ndim != 1 or pages.numel() and pages[-1] >= table.numel():
        raise ValueError("Incomplete native prefill page table")
    physical = table[pages].long()
    if torch.any(physical < 0):
        raise ValueError("Snapshot has an unallocated page for a committed row")
    return physical * page + offsets


def _pool(source, leading, width, label):
    if source.ndim != 5 or source.shape[0] != leading or source.shape[-2:] != (1, width):
        raise ValueError(f"Unexpected shape for {label}: {source.shape}")
    return source.view(torch.uint8).reshape(leading, -1, width)


def restore_target_cache(
    snapshot, positions, c1a_pages, c2a_pages, *, state_block, history_capacity,
):
    """Copy actual committed rows and reserve the extra native speculative rows.

    The source tensors are one DP rank's unflattened prefill outputs. The two
    page tables are for its one active request. C1A's two 64-row source units
    are one contiguous 128-row pool in the reference layout.
    """
    if not 0 < positions <= history_capacity or history_capacity % C1A_STORAGE_ROWS:
        raise ValueError("Committed prefix does not fit the native history allocation")
    window = _pool(snapshot["window_cache"], LAYERS, WINDOW_CACHE_BYTES, "window cache")
    compressed = _pool(snapshot["compressed_cache"], 5, COMPRESSED_CACHE_BYTES, "compressed cache")
    keys = _pool(snapshot["index_cache"], 5, 64, "index payload")
    scales = _pool(snapshot["index_scales"], 5, INDEX_ROW_BYTES - 64, "index scales")
    if keys.shape[:-1] != compressed.shape[:-1] or scales.shape[:-1] != keys.shape[:-1]:
        raise ValueError("Source cache, index payload and scale pools must align")

    ring = torch.zeros((4, STATE_RING, 2 * HEAD_DIM), dtype=torch.float32)
    src_ring = snapshot["state_cache"]
    if (src_ring.ndim != 4 or src_ring.shape[0] != 3 or src_ring.shape[-1] != 2 * HEAD_DIM
            or src_ring.dtype != torch.float32 or not 0 <= state_block < src_ring.shape[1]
            or src_ring.shape[2] < STATE_RING):
        raise ValueError("Incompatible C2A compressor state")
    recent = torch.arange(max(0, positions - STATE_RING), positions)
    ring[:3, recent % STATE_RING] = src_ring[:, state_block, recent % src_ring.shape[2]]

    cache = torch.zeros((LAYERS, 2, WINDOW, WINDOW_CACHE_BYTES), dtype=torch.uint8)
    recent_window = torch.arange(max(0, positions - WINDOW), positions)
    physical_window = _slots(c1a_pages, positions, WINDOW)[-len(recent_window):]
    cache[:, 0, recent_window % WINDOW] = window[:, physical_window]

    history_rows = history_capacity + M_TILE
    cmp = torch.zeros((4, history_rows, COMPRESSED_CACHE_BYTES), dtype=torch.uint8)
    idx = torch.zeros((4, history_rows, INDEX_ROW_BYTES), dtype=torch.uint8)
    pages = torch.full((4, history_capacity // C2A_STORAGE_ROWS), -1, dtype=torch.int32)
    for source in range(4):
        if source < 3:
            count, page, table = positions // 2, C2A_STORAGE_ROWS, c2a_pages
            cache_bank, key_bank, scale_bank = compressed[source], keys[source], scales[source]
        else:
            count, page, table = positions, C1A_STORAGE_ROWS, c1a_pages
            cache_bank, key_bank, scale_bank = compressed[3:].flatten(0, 1), keys[3:].flatten(0, 1), scales[3:].flatten(0, 1)
        logical_to_physical = _slots(table, count, page)
        cmp[source, :count] = cache_bank[logical_to_physical]
        idx[source, :count, :64] = key_bank[logical_to_physical]
        idx[source, :count, 64:] = scale_bank[logical_to_physical]
        pages[source, :history_capacity // page] = torch.arange(history_capacity // page)
    return {"cache": cache, "cmp": cmp, "idx": idx, "ring": ring, "pages": pages}


def initialize_decode_state(token_ids, anchor, new_tokens, *, history_capacity, rope_capacity, ignore_eos=False):
    """Create native state after a real prefill has supplied its first token."""
    pos = len(token_ids)
    if pos < 1 or new_tokens < 1 or min(history_capacity, rope_capacity) < pos + new_tokens:
        raise ValueError("Decode budget does not fit both native history and rotary storage")
    if not 0 <= anchor < VOCAB or any(not 0 <= token < VOCAB for token in token_ids):
        raise ValueError("Token is outside the released vocabulary")
    eos = -1 if ignore_eos else 1
    state = torch.tensor(
        [int(anchor != eos), 1, pos, pos + new_tokens, 0, anchor, token_ids[-1], token_ids[-2] if pos > 1 else 2],
        dtype=torch.int32,
    )
    control = torch.tensor([1, eos, 0, 2, 0, 0, 0, 0], dtype=torch.int32)
    return {"state": state, "control": control}
