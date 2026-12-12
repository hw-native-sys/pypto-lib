# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compute visible compressed-cache lengths from verification positions."""

import pypto.language as pl

from .config import T_DYN

LENGTH_TILE = 16


@pl.jit.inline(auto_scope=False)
def prepare_compressed_lens(
    position_ids: pl.Tensor[[T_DYN], pl.INT32],
    lengths: pl.Tensor[[T_DYN], pl.INT32],
    compression_shift: pl.constexpr,
    capacity: pl.Scalar[pl.INDEX],
):
    """Bound visible C1A or C2A history by the index table capacity. Padding at position -1 gives zero."""
    rows = pl.tensor.dim(position_ids, 0)
    positions_row = pl.reshape(position_ids, [1, rows])
    lengths_row = pl.reshape(lengths, [1, rows])
    for row in pl.parallel(0, rows, LENGTH_TILE):
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="prepare_compressed_lens"):
            active = pl.min(LENGTH_TILE, rows - row)
            positions = pl.load(positions_row, [0, row], [1, LENGTH_TILE], valid_shape=[1, active])
            visible = pl.add(positions, 1)
            compressed = pl.shrs(visible, compression_shift)
            lower = pl.tile.full([1, LENGTH_TILE], dtype=pl.INT32, value=0)
            upper = pl.add(lower, pl.cast(capacity, pl.INT32))
            bounded = pl.minimum(pl.maximum(compressed, lower), upper)
            pl.store(bounded, [0, row], lengths_row)
    return lengths
