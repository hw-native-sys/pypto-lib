# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: devices=2
"""Scalar CP scheduling helpers; device routing metadata stays device-owned."""

import pypto.language as pl


@pl.jit.inline
def cp_part_tokens(
    first_tokens: pl.Scalar[pl.INT32],
    second_tokens: pl.Scalar[pl.INT32],
    part: pl.Scalar[pl.INDEX],
) -> pl.Scalar[pl.INT32]:
    tokens = first_tokens
    if part != 0:
        tokens = second_tokens
    return tokens


@pl.jit.inline
def cp_tile_tokens(
    first_tokens: pl.Scalar[pl.INT32],
    second_tokens: pl.Scalar[pl.INT32],
    part: pl.Scalar[pl.INDEX],
    tile: pl.Scalar[pl.INDEX],
    tile_rows: pl.Scalar[pl.INDEX],
) -> pl.Scalar[pl.INT32]:
    tokens = cp_part_tokens(first_tokens, second_tokens, part)
    return pl.cast(pl.max(0, pl.min(tile_rows, tokens - tile * tile_rows)), pl.INT32)


@pl.jit.inline
def cp_segment_tokens(
    request_length: pl.Scalar[pl.INT32],
    segment: pl.Scalar[pl.INDEX],
    cp_size: pl.Scalar[pl.INDEX],
    tile_rows: pl.Scalar[pl.INDEX],
) -> pl.Scalar[pl.INT32]:
    span = pl.max(tile_rows, (request_length + 2 * cp_size - 1) // (2 * cp_size))
    return pl.cast(pl.max(0, pl.min(span, request_length - segment * span)), pl.INT32)


@pl.jit.inline
def cp_segment_index(
    my_rank: pl.Scalar[pl.INT32],
    part: pl.Scalar[pl.INDEX],
    cp_size: pl.Scalar[pl.INDEX],
) -> pl.Scalar[pl.INT32]:
    segment = my_rank
    if part != 0:
        segment = pl.cast(2 * cp_size - 1 - my_rank, pl.INT32)
    return segment


@pl.jit.inline
def cp_predecessor_tokens(
    request_length: pl.Scalar[pl.INT32],
    segment: pl.Scalar[pl.INDEX],
    cp_size: pl.Scalar[pl.INDEX],
    tile_rows: pl.Scalar[pl.INDEX],
) -> pl.Scalar[pl.INT32]:
    tokens = pl.cast(0, pl.INT32)
    if segment > 0:
        tokens = pl.cast(pl.min(tile_rows, cp_segment_tokens(request_length, segment - 1, cp_size, tile_rows)), pl.INT32)
    return tokens
