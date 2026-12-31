# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Resident Decode pages and the two zigzag query segments of K3.1 CP2."""

from typing import NamedTuple

import torch

from models.Kimi.dsa.config import CACHE_BYTES, DIM, INDEX, MAX_PROMPT, MAX_REQUESTS, PAGE, STEPS, TOP_K, TP


# Two four-query tiles per request fill 32 Cubes at 16 requests.
INDEX_BATCH = 16
SPLIT_REQUESTS = 28
SPLIT_PAGES = 512


class Cache(NamedTuple):
    kv: torch.Tensor
    keys: torch.Tensor
    scales: torch.Tensor


class Step(NamedTuple):
    table: torch.Tensor
    lengths: torch.Tensor
    cumulative: torch.Tensor
    indexer: torch.Tensor
    slots: torch.Tensor
    metadata: torch.Tensor
    pages: int
    tokens: int
    index_parts: tuple[torch.Tensor, ...] = ()
    decode: bool = False


def allocate(device, pages):
    """Page zero is always reserved. The KV tensor contains three byte fields."""
    if pages < 2:
        raise ValueError("Provide the null page and at least one live page")

    def storage(width):
        return torch.zeros((pages, PAGE, 1, width), device=device, dtype=torch.uint8)

    return Cache(storage(CACHE_BYTES).view(torch.float8_e4m3fn), storage(DIM), storage(DIM // 32))


def _index_metadata(indexer, sizes, *, decode=False):
    return torch.ops.cann_ops_transformer.quant_lightning_indexer_metadata(
        num_heads_q=INDEX, num_heads_k=1, head_dim=DIM, topk=TOP_K, quant_mode=3,
        cu_seqlens_q=None if decode else indexer, seqused_k=sizes, batch_size=len(sizes),
        max_seqlen_q=STEPS if decode else -1, max_seqlen_k=-1, layout_q="BSND" if decode else "TND",
        layout_k="PA_BBND", mask_mode=3, cmp_ratio=1,
    )


def _step(table, lengths, cumulative, slots, pages, tokens, device, *, decode=False):
    import cann_ops_transformer.ops  # noqa: F401

    ends = torch.tensor(cumulative, device=device, dtype=torch.int32)
    indexer = torch.tensor([0, *cumulative], device=device, dtype=torch.int32)
    sizes = torch.tensor(lengths, device=device, dtype=torch.int32)
    # Use capture-stable dimensions. Replay updates the schedules together with the live lengths.
    if decode and len(sizes) >= SPLIT_REQUESTS and table.size(1) >= SPLIT_PAGES:
        parts = [_index_metadata(None, group, decode=True) for group in sizes.split(INDEX_BATCH)]
        meta = torch.stack(parts)
    else:
        meta = _index_metadata(indexer, sizes, decode=decode)
    return Step(table.to(device), sizes, ends, indexer, slots.to(device), meta, pages, tokens, decode=decode)


def decode_step(device, lengths, table=None):
    """Lengths include all eight new query positions, one contiguous segment per request.

    Allocate a fixed-stride table by default. For a persistent cache, pass its
    existing CPU page table so that changing lengths never renumber live pages.
    """
    count = len(lengths)
    if not 1 <= count <= MAX_REQUESTS or any(n < STEPS for n in lengths):
        raise ValueError("Expected 1..32 live lengths including this eight-token Verify")
    blocks = (max(lengths) + PAGE - 1) // PAGE
    if table is None:
        table = torch.arange(1, 1 + blocks * count, dtype=torch.int32).view(count, blocks)
    if (table.device.type != "cpu" or table.dtype != torch.int32 or table.ndim != 2 or
            len(table) != count or table.size(1) < blocks or (table < 0).any()):
        raise ValueError("Invalid physical page table")
    # Page zero is valid only beyond a request's live prefix.
    sizes = torch.tensor(lengths).view(-1, 1)
    if (table == 0).any():
        live = torch.arange(blocks) < (sizes + PAGE - 1) // PAGE
        if ((table[:, :blocks] == 0) & live).any():
            raise ValueError("Page zero cannot be used by a valid request")
    positions = sizes + torch.arange(-STEPS, 0)
    slots = table.gather(1, positions // PAGE).long() * PAGE + positions % PAGE
    if slots.unique().numel() != slots.numel():
        raise ValueError("Verify requests need disjoint write positions")
    return _step(table.contiguous(), lengths, list(range(STEPS, count * STEPS + 1, STEPS)),
                 slots.flatten(), int(table.max()) + 1, count * STEPS, device, decode=True)


def prefill_step(device, rank, rows, *, owner=True):
    """Both CP ranks compute one full prompt. The owner retains it for Decode."""
    total = rows * TP * 2
    if rank not in (0, 1) or not 0 < total <= MAX_PROMPT:
        raise ValueError("Expected two equal nonempty CP shards, up to 102400 tokens in all")
    blocks = (total + PAGE - 1) // PAGE
    table = torch.arange(1, 1 + blocks, dtype=torch.int32).repeat(2, 1)
    fragment = total // 4
    lengths = [(rank + 1) * fragment, (4 - rank) * fragment]
    slots = torch.arange(PAGE, PAGE + (total if owner else 0), dtype=torch.int64)
    step = _step(table, lengths, [fragment, total // 2], slots, blocks + 1, total // 2, device)
    # Rank 0 pairs the shortest and longest prefixes. Index the quarters
    # independently once each has enough queries to fill a separate launch.
    if rank == 0 and fragment >= 2 * TOP_K:
        parts = tuple(_index_metadata(step.indexer[:2], n) for n in step.lengths.split(1))
        return step._replace(index_parts=parts)
    return step


def write(cache, slots, values):
    """Store all fields at the same positions. Slot zero is never generated."""
    import torch_npu

    if not slots.numel():
        return
    for buf, value in zip(cache, values, strict=True):
        width = buf.size(-1)
        flat = buf.view(torch.uint8).view(-1, width)
        torch_npu.npu_scatter_nd_update_(flat, slots.view(-1, 1), value.reshape(-1, width).contiguous())


def gather_pages(pair, step, values, resident):
    """Gather the three byte fields in contiguous order before exchanging queries."""
    tails = []
    for data in values:
        rows = pair.gather(data, group=2)
        width = rows.size(-1)
        temp = rows.new_zeros((step.pages, PAGE, 1, width))
        temp.flatten(0, 2)[PAGE:PAGE + rows.size(0)].copy_(rows)
        tails.append(temp)
    cache = Cache(*tails)
    if step.slots.numel():
        write(resident, step.slots, [t.flatten(0, 2)[PAGE:PAGE + step.slots.numel()] for t in cache])
    return cache


def zigzag(pair, data, *, inverse=False):
    """Exchange segments 1 and 3, mapping [0,1] [2,3] to [0,3] [1,2]."""
    # Rank 1 reverses its two quarters before sending or after receiving.
    # The transpose on rank 0 already has the desired order in both directions.
    if pair.rank == 1 and not inverse:
        first, last = data.chunk(2)
        data = torch.cat((last, first))
    result = pair.transpose(data.view(2, len(data) // 2, -1), 2).view_as(data)
    if pair.rank == 1 and inverse:
        first, last = result.chunk(2)
        result = torch.cat((last, first))
    return result
