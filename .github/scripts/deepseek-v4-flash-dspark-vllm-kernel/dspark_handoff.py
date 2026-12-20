# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Capture native prefill state and map its live cache rows for DSpark decode."""

from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import torch
from config import NATIVE_DECODE
from torch import nn
from utils import paged_slot_mapping


def validate_request_shape(prompt: Sequence[int] | None, scheduled: int, max_tokens: int | None) -> None:
    """Check the compiled batch and prompt dimensions before native model execution."""
    if scheduled != NATIVE_DECODE.prompt_tokens or prompt is None or len(prompt) != scheduled:
        raise ValueError(f"DSpark requires one complete {NATIVE_DECODE.prompt_tokens}-token prompt")
    if max_tokens is None or not 1 <= max_tokens <= NATIVE_DECODE.max_output_tokens:
        raise ValueError(f"DSpark supports 1 to {NATIVE_DECODE.max_output_tokens} generated tokens")


@dataclass
class PromptTailShard:
    """Absolute prompt position of the first row, and the three hidden projections."""

    first_position: int
    layers: list[torch.Tensor]

    def hidden(self) -> torch.Tensor:
        if len(self.layers) != 3:
            raise RuntimeError(f"Expected three DSpark target layers, captured {len(self.layers)}")
        return torch.cat(self.layers, dim=-1)


@contextmanager
def capture_prompt_tail(
    layers: nn.ModuleList,
    target_layers: Sequence[int],
    *,
    prompt_length: int,
    chunk_start: int,
    chunk_length: int,
    tp_rank: int,
) -> Iterator[PromptTailShard]:
    """Capture the overlap of a single-request prefill chunk with the last 128 prompt positions.

    FlashComm1 splits padded token rows across TP ranks. Keep the local intersection on
    device so the consumer can address it by absolute position without another collective.
    Hooks only observe the supplied forward and are removed even when it raises.
    """
    from vllm_ascend.ascend_forward_context import get_forward_context  # noqa: PLC0415

    if len(target_layers) != 3 or tuple(target_layers) != tuple(range(len(layers) - 3, len(layers))):
        raise ValueError(f"Invalid DSpark target layers {target_layers} for {len(layers)} layers")
    if chunk_length <= 0 or chunk_start < 0 or chunk_start + chunk_length > prompt_length:
        raise ValueError("Invalid chunk bounds for the prompt")
    shard = PromptTailShard(first_position=chunk_start, layers=[])

    def capture(layer: nn.Module, inputs: tuple, output: tuple[torch.Tensor, torch.Tensor]) -> None:
        states = output[0]
        if states.ndim != 3:
            raise ValueError(f"Expected [tokens, HC streams, hidden], got {tuple(states.shape)}")
        ctx = get_forward_context()
        partitioned = ctx is not None and ctx.flash_comm_v1_enabled
        local_start = chunk_start + (tp_rank * states.shape[0] if partitioned else 0)
        end = min(chunk_start + chunk_length, local_start + states.shape[0])
        start = min(end, max(prompt_length - 128, local_start))
        shard.first_position = start
        selected = states[max(0, start - local_start) : max(0, end - local_start)]
        shard.layers.append(selected.mean(dim=1, dtype=torch.float32).to(torch.bfloat16))

    with ExitStack() as stack:
        for index in target_layers:
            stack.callback(layers[index].register_forward_hook(capture).remove)
        yield shard


@dataclass
class NativeCacheRows:
    """Logical row numbers and values that must survive release of the native cache."""

    pool: str
    first_position: int
    values: torch.Tensor

    def copy_into(self, pages: torch.Tensor) -> None:
        """Copy consecutive logical rows into this layer's paged ring."""
        ring = pages.flatten(0, 1)
        count = min(len(self.values), len(ring))
        if not count:
            return
        skipped = len(self.values) - count
        values = self.values[skipped:].reshape(count, *ring.shape[1:])
        begin = (self.first_position + skipped) % len(ring)
        first = min(count, len(ring) - begin)
        ring[begin : begin + first].copy_(values[:first])
        if first < count:
            ring[:count - first].copy_(values[first:])


def native_cache_rows(
    compress_ratio: int,
    caches: tuple[torch.Tensor | None, ...],
    block_tables: list[torch.Tensor],
    *,
    prompt_length: int,
    indices: dict | None = None,
) -> list[NativeCacheRows]:
    """Read one request after native DSA finishes the final prompt chunk.

    The cache tuple and sorted metadata order follow vLLM Ascend's DSA forward.
    Compressed KV and indexer rows use completed compression groups as their
    logical positions. Compressor history and sliding-window KV use token positions.
    Returned rows own their storage. Other requests may continue using the source pools.
    """
    if prompt_length <= 0 or compress_ratio not in (0, 1, 4, 128):
        raise ValueError("Expected a nonempty prompt and a DSpark compression ratio")
    end = prompt_length

    def select(pool: str, cache_index: int, table_index: int, start: int, stop: int) -> NativeCacheRows:
        tensor = caches[cache_index]
        if tensor is None:
            raise ValueError(f"Missing native cache for {pool}")
        table = block_tables[table_index]
        if table.ndim != 1:
            raise ValueError("Expected a single request's logical block table")
        width = tensor.shape[1]
        # Each retained view stays live and immutable until this request's cache is packed.
        key = (table.device, table.data_ptr(), table.shape, table.stride(), table.dtype,
               tensor.device, tensor.shape[:2], start, stop)
        if key not in slot_indices:
            positions = torch.arange(start, stop, device=table.device, dtype=torch.long)
            slots = paged_slot_mapping(positions[None], table[None], block_size=width)[0]
            if torch.any((slots < width) | (slots >= tensor.shape[0] * width)).item():
                raise ValueError(f"Unallocated native cache page for {pool}")
            slots = slots.to(tensor.device)
            slot_indices[key] = slots // width, slots % width
        pages, offsets = slot_indices[key]
        return NativeCacheRows(pool, start, tensor[pages, offsets])

    # The caller shares this cache only while its retained block tables are immutable.
    slot_indices = {} if indices is None else indices
    result = [select("raw_kv_pool", 1, -1, max(0, end - 128), end)]
    if compress_ratio in (4, 128):
        csa = compress_ratio == 4
        stop = end // compress_ratio
        history_start = max(0, end - (8 if csa else 128))
        result.append(select("csa_cmp_kv" if csa else "hca_cmp_kv", 0, 0, 0, stop))
        result.append(select("csa_compress_state" if csa else "hca_compress_state", 2, 1, history_start, end))
        if csa:
            result.append(select("csa_inner_compress_state", 3, 2, history_start, end))
            result.append(select("csa_idx_kv_cache", 4, 3, 0, stop))
            result.append(select("csa_idx_kv_scale", 5, 3, 0, stop))
    return result
