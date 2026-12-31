# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Transpose physical A3 W8A8 expert tiles during the native vLLM handoff."""

import triton
import triton.language as tl


@triton.jit
def _transpose_nz(source, target, rows: tl.constexpr, columns: tl.constexpr,
                  width: tl.constexpr, offset: tl.constexpr, tiles: tl.constexpr,
                  target_columns: tl.constexpr, target_offset: tl.constexpr):
    # Read consecutive 32x32 input tiles. Swapping the tile axes and the
    # bytes inside each tile produces the physical NZ bytes of the transpose.
    program = tl.program_id(0)
    row_groups = rows // (32 * tiles)
    group = program % row_groups
    column_tile = (program // row_groups) % (width // 32)
    expert = program // (row_groups * (width // 32))
    lane = tl.arange(0, tiles * 1024)
    start = ((expert * (columns // 32) + column_tile + offset // 32) * (rows // 32) + group * tiles) * 1024
    data = tl.reshape(tl.load(source + start + lane), (tiles, 32, 32))
    transposed = tl.reshape(tl.permute(data, (0, 2, 1)), (tiles * 1024,))
    tile = (expert * (target_columns // 32) + target_offset // 32 + group * tiles + lane // 1024) * (width // 32) + column_tile
    tl.store(target + tile * 1024 + lane % 1024, transposed)


def _tile_count(rows):
    row_tiles = rows // 32
    return min(16, row_tiles & -row_tiles)


def warm_expert_transpose(down, gate_up) -> None:
    """Compile the two native W8A8 shapes before accepting a request."""
    import torch  # noqa: PLC0415

    _, intermediate, hidden = down.shape
    for source, width, offset in ((down, hidden, 0), (gate_up, intermediate, 0),
                                  (gate_up, intermediate, intermediate)):
        _, rows, columns = source.shape
        if rows % 32 == 0 and columns % 32 == 0 and source.numel() <= 2**31 - 1:
            _transpose_nz.warmup(torch.uint8, torch.uint8, rows, columns, width, offset, _tile_count(rows), rows, 0, grid=(1,))


def transpose_nz(source, target, shape, width: int, offset: int, *, target_columns=None, target_offset=0) -> None:
    experts, rows, columns = shape
    tiles = _tile_count(rows)
    grid = (experts * (width // 32) * (rows // 32) // tiles,)
    _transpose_nz[grid](source, target, rows, columns, width, offset, tiles, target_columns or rows, target_offset)
