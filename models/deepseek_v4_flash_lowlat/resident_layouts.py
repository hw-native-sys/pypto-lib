# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""TP8 resident weight encodings for the LowLat decode kernels.

Binding operates one rank at a time. The caller owns the allocations and
supplies synchronous byte-range reads/writes to the actual rank-local roots.
Expert destinations must be quiescent. Attention destinations are separate
from the ND banks used by prefill. No scales or public tensor shapes change.
"""

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

import torch

from .config import FLASH

TARGET_EXPERT_LAYOUT = "target-expert-nz-w1-w3-w2-interleaved-v1"
PREFILL_EXPERT_LAYOUT_MARKER = "# lowlat-prefill-expert-layout: "
ATTENTION_LAYOUT = "5-weight-static-attention-contiguous-nz-v1"
DRAFTER_MAIN_LAYOUT = "drafter-main-nz-bf16-n128-k512"
DRAFTER_KV_LAYOUT = "ND"

EXPERT_BANKS = ("routed_w1", "routed_w3", "routed_w2")

# Model geometry.
TP = 8
LAYERS = FLASH.num_hidden_layers
EXPERTS = FLASH.n_routed_experts + FLASH.n_shared_experts
HIDDEN = FLASH.hidden_size
EXPERT_WIDTH = FLASH.moe_intermediate_size // TP
MATRIX_BYTES = HIDDEN * EXPERT_WIDTH
DRAFTER_MAIN_SHAPE = (4096, 12288)
DRAFTER_KV_SHAPE = (12288, 512)

# NZ geometry.
EXPERT_ROW_TILE = 256
EXPERT_COLUMN_TILE = 512
DRAFTER_N_TILE = 128
DRAFTER_K_TILE = 512
Q_B = "s_wq_b"
Q_B_ROOT_WIDTH = 32768

WeightWriter = Callable[[int, torch.Tensor], None]
WeightReader = Callable[[int, int], torch.Tensor]
ExpertWriter = Callable[[str, int, torch.Tensor], None]
ExpertReader = Callable[[str, int, int], torch.Tensor]


@dataclass(frozen=True)
class _AttentionWeight:
    shape: tuple[int, ...]
    dtype: torch.dtype
    sites: int
    rows: int
    columns: int
    row_tile: int
    column_tile: int
    n_by_k: bool


_ATTENTION = {
    Q_B: _AttentionWeight((44032, 32768), torch.int8, LAYERS, 1024, 4096, 128, 512, False),
    "s_wo_a_shard": _AttentionWeight((LAYERS, 1024, 4096), torch.bfloat16, LAYERS, 1024, 4096, 64, 256, True),
    "s_wo_b_shard": _AttentionWeight((176128, 1024), torch.int8, LAYERS, 4096, 1024, 256, 256, True),
    "s_wq_a": _AttentionWeight((176128, 1024), torch.bfloat16, LAYERS, 4096, 1024, 256, 128, False),
    "s_csa_idx_wq_b": _AttentionWeight((21504, 8192), torch.int8, 21, 1024, 8192, 256, 512, False),
}
ATTENTION_KEYS = tuple(_ATTENTION)


def attention_rank_specs() -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    """Public rank-local extents housing the contiguous-NZ views."""
    return {name: (spec.shape, spec.dtype) for name, spec in _ATTENTION.items()}


def _require_tensor(tensor: torch.Tensor, shape: tuple[int, ...], dtype: torch.dtype) -> None:
    if (
        tuple(tensor.shape) != shape
        or tensor.dtype != dtype
        or tensor.device.type != "cpu"
        or not tensor.is_contiguous()
    ):
        raise ValueError(f"Expected contiguous CPU {dtype} {shape}, got {tensor.dtype} {tuple(tensor.shape)}")


def _check_readback(actual: torch.Tensor, expected: torch.Tensor, label: str) -> None:
    _require_tensor(actual, (expected.nbytes,), torch.uint8)
    if not torch.equal(actual, expected.view(torch.uint8).flatten()):
        raise ValueError(f"{label} resident bytes differ from the selected layout")


def _pack_tiles(source: torch.Tensor, row_tile: int, column_tile: int, *, n_by_k: bool) -> torch.Tensor:
    return _tile_view(source, row_tile, column_tile, n_by_k=n_by_k).contiguous().view_as(source)


def _tile_view(source: torch.Tensor, row_tile: int, column_tile: int, *, n_by_k: bool) -> torch.Tensor:
    sites, rows, columns = source.shape
    atom = 32 // source.element_size()
    tiles = source.reshape(
        sites, rows // row_tile, row_tile // 16, 16, columns // column_tile, column_tile // atom, atom
    )
    order = (0, 1, 4, 5, 2, 3, 6) if n_by_k else (0, 4, 1, 5, 2, 3, 6)
    return tiles.permute(order)


def _unpack_tiles(packed: torch.Tensor, row_tile: int, column_tile: int, *, n_by_k: bool) -> torch.Tensor:
    sites, rows, columns = packed.shape
    atom = 32 // packed.element_size()
    grid = (
        (rows // row_tile, columns // column_tile) if n_by_k else (columns // column_tile, rows // row_tile)
    )
    tiles = packed.reshape(sites, *grid, column_tile // atom, row_tile // 16, 16, atom)
    order = (0, 1, 4, 5, 2, 3, 6) if n_by_k else (0, 2, 4, 5, 1, 3, 6)
    return tiles.permute(order).contiguous().view_as(packed)


def expert_matrix_placement(layer: int, expert: int, matrix: int) -> tuple[int, int]:
    """Return the bank index and byte offset for one W1, W3 or W2 NZ image."""
    if not (0 <= layer < LAYERS and 0 <= expert < EXPERTS and 0 <= matrix < len(EXPERT_BANKS)):
        raise ValueError(f"Invalid expert image index {(layer, expert, matrix)}")
    if layer == LAYERS - 1:
        return matrix, (layer * EXPERTS + expert) * MATRIX_BYTES
    index = ((layer // 3) * EXPERTS + expert) * 3 + matrix
    return layer % 3, index * MATRIX_BYTES


def _expert_tiles(matrix: int) -> tuple[int, int, int, int]:
    if matrix == 2:
        return HIDDEN, EXPERT_WIDTH, EXPERT_COLUMN_TILE, EXPERT_ROW_TILE
    return EXPERT_WIDTH, HIDDEN, EXPERT_ROW_TILE, EXPERT_COLUMN_TILE


def _require_expert_window(layer: int, count: int) -> None:
    if not (0 <= layer < LAYERS and 0 < count <= EXPERTS):
        raise ValueError(f"Invalid expert image window {(layer, count)}")


def pack_target_experts(layer: int, weights: Sequence[torch.Tensor]) -> tuple[torch.Tensor, ...]:
    """Pack consecutive W1/W3/W2 expert images from one layer in bank write order."""
    if len(weights) != len(EXPERT_BANKS) or weights[0].ndim != 3:
        raise ValueError("Expected three expert banks in W1/W3/W2 order")
    count = weights[0].shape[0]
    _require_expert_window(layer, count)
    for matrix, weight in enumerate(weights):
        rows, columns, _, _ = _expert_tiles(matrix)
        _require_tensor(weight, (count, rows, columns), torch.int8)
    if layer == LAYERS - 1:
        return tuple(
            _pack_tiles(weight, *_expert_tiles(matrix)[2:], n_by_k=True).view(count, MATRIX_BYTES)
            for matrix, weight in enumerate(weights)
        )

    bundled = torch.empty((count, 3, MATRIX_BYTES), dtype=torch.int8)
    for matrix, weight in enumerate(weights):
        tiles = _tile_view(weight, *_expert_tiles(matrix)[2:], n_by_k=True)
        bundled[:, matrix].view(tiles.shape).copy_(tiles)
    return (bundled,)


def unpack_target_experts(layer: int, packed: Sequence[torch.Tensor]) -> tuple[torch.Tensor, ...]:
    """Recover the three logical expert tensors from one packed expert window."""
    tail = layer == LAYERS - 1
    if len(packed) != (3 if tail else 1) or packed[0].ndim != (2 if tail else 3):
        raise ValueError("Incorrect number of packed expert banks for the layer")
    count = packed[0].shape[0]
    _require_expert_window(layer, count)
    for bank in packed:
        _require_tensor(bank, (count, MATRIX_BYTES) if tail else (count, 3, MATRIX_BYTES), torch.int8)

    weights = []
    for matrix in range(3):
        rows, columns, row_tile, column_tile = _expert_tiles(matrix)
        image = packed[matrix] if tail else packed[0][:, matrix].contiguous()
        weights.append(_unpack_tiles(image.view(count, rows, columns), row_tile, column_tile, n_by_k=True))
    return tuple(weights)


def _expert_regions(
    weights: Sequence[torch.Tensor],
    chunk_experts: int,
) -> Iterator[tuple[str, int, torch.Tensor]]:
    if len(weights) != len(EXPERT_BANKS) or not 1 <= chunk_experts <= EXPERTS:
        raise ValueError("Expected all three expert banks and a valid chunk size")
    for matrix, weight in enumerate(weights):
        _require_tensor(weight, (LAYERS * EXPERTS, *_expert_tiles(matrix)[:2]), torch.int8)
    for layer in range(LAYERS):
        for first in range(0, EXPERTS, chunk_experts):
            begin = layer * EXPERTS + first
            end = layer * EXPERTS + min(first + chunk_experts, EXPERTS)
            for matrix, region in enumerate(pack_target_experts(layer, tuple(w[begin:end] for w in weights))):
                bank, offset = expert_matrix_placement(layer, first, matrix)
                yield EXPERT_BANKS[bank], offset, region


def bind_target_experts(
    weights: Sequence[torch.Tensor], write: ExpertWriter, *, chunk_experts: int = 64
) -> None:
    """Write NZ experts into the three existing rank-local banks."""
    for bank, offset, region in _expert_regions(weights, chunk_experts):
        write(bank, offset, region)


def verify_target_experts(
    weights: Sequence[torch.Tensor], read: ExpertReader, *, chunk_experts: int = 64
) -> None:
    """Check all mapped bytes in the three rank-local banks against logical ND."""
    for bank, offset, region in _expert_regions(weights, chunk_experts):
        _check_readback(read(bank, offset, region.nbytes), region, f"{bank} at {offset}")


def _attention_weight(name: str, rank: int) -> _AttentionWeight:
    if name not in _ATTENTION or not 0 <= rank < TP:
        raise ValueError(f"Unknown resident attention root or TP rank {(name, rank)}")
    return _ATTENTION[name]


def pack_attention(name: str, source: torch.Tensor, *, rank: int) -> torch.Tensor:
    """Pack a decode root or 3D window. WQ_B returns only the selected rank's NZ prefix per layer."""
    spec = _attention_weight(name, rank)
    source_width = Q_B_ROOT_WIDTH if name == Q_B else spec.columns
    if tuple(source.shape) == spec.shape:
        _require_tensor(source, spec.shape, spec.dtype)
        matrix = source.view(spec.sites, spec.rows, source_width)
    elif source.ndim == 3 and 1 <= source.shape[0] <= spec.sites:
        matrix = source
    else:
        raise ValueError(f"{name} must have shape {spec.shape} or be a 3D layer window")
    _require_tensor(matrix, (matrix.shape[0], spec.rows, source_width), spec.dtype)
    if name == Q_B:
        matrix = matrix[:, :, rank * spec.columns : (rank + 1) * spec.columns]
    packed = _pack_tiles(matrix, spec.row_tile, spec.column_tile, n_by_k=spec.n_by_k)
    return packed if name == Q_B else packed.view_as(source)


def unpack_attention(name: str, packed: torch.Tensor) -> torch.Tensor:
    """Recover ND; WQ_B returns the rank-local logical columns represented by the packed prefixes."""
    spec = _attention_weight(name, 0)
    if name != Q_B and tuple(packed.shape) == spec.shape:
        _require_tensor(packed, spec.shape, spec.dtype)
        matrix = packed.view(spec.sites, spec.rows, spec.columns)
    elif packed.ndim == 3 and 1 <= packed.shape[0] <= spec.sites:
        matrix = packed
    else:
        raise ValueError(f"{name} has an invalid packed root shape")
    _require_tensor(matrix, (matrix.shape[0], spec.rows, spec.columns), spec.dtype)
    return _unpack_tiles(matrix, spec.row_tile, spec.column_tile, n_by_k=spec.n_by_k).view_as(packed)


def _attention_regions(name: str, source: torch.Tensor, rank: int) -> Iterator[tuple[int, torch.Tensor]]:
    spec = _attention_weight(name, rank)
    _require_tensor(source, spec.shape, spec.dtype)
    width = Q_B_ROOT_WIDTH if name == Q_B else spec.columns
    layer_bytes = spec.rows * width * source.element_size()
    for layer, matrix in enumerate(source.view(spec.sites, spec.rows, width)):
        yield layer * layer_bytes, pack_attention(name, matrix.unsqueeze(0), rank=rank)[0]


def bind_attention(name: str, source: torch.Tensor, write: WeightWriter, *, rank: int) -> None:
    """Write each layer at its public ABI stride, leaving WQ_B's unconsumed suffix untouched."""
    for offset, region in _attention_regions(name, source, rank):
        write(offset, region)


def verify_attention(name: str, source: torch.Tensor, read: WeightReader, *, rank: int) -> None:
    """Check the consumed NZ bytes at every layer's public ABI offset."""
    for offset, region in _attention_regions(name, source, rank):
        _check_readback(read(offset, region.nbytes), region, f"{name} at {offset}")


def pack_drafter_main(source: torch.Tensor) -> torch.Tensor:
    _require_tensor(source, DRAFTER_MAIN_SHAPE, torch.bfloat16)
    return _pack_tiles(source.unsqueeze(0), DRAFTER_N_TILE, DRAFTER_K_TILE, n_by_k=True)[0]


def unpack_drafter_main(packed: torch.Tensor) -> torch.Tensor:
    _require_tensor(packed, DRAFTER_MAIN_SHAPE, torch.bfloat16)
    return _unpack_tiles(packed.unsqueeze(0), DRAFTER_N_TILE, DRAFTER_K_TILE, n_by_k=True)[0]


def bind_drafter_main(source: torch.Tensor, write: WeightWriter) -> None:
    write(0, pack_drafter_main(source))


def verify_drafter_main(source: torch.Tensor, read: WeightReader) -> None:
    packed = pack_drafter_main(source)
    _check_readback(read(0, packed.nbytes), packed, "d_main_proj_weight")


def pack_drafter_kv(source: torch.Tensor) -> torch.Tensor:
    """Validate and preserve ND. The Drafter KV projection has no NZ transform."""
    _require_tensor(source, DRAFTER_KV_SHAPE, torch.bfloat16)
    return source


def unpack_drafter_kv(packed: torch.Tensor) -> torch.Tensor:
    return pack_drafter_kv(packed)


def bind_drafter_kv(source: torch.Tensor, write: WeightWriter) -> None:
    write(0, pack_drafter_kv(source))


def verify_drafter_kv(source: torch.Tensor, read: WeightReader) -> None:
    nd = pack_drafter_kv(source)
    _check_readback(read(0, nd.nbytes), nd, "d_wkv (ND)")
