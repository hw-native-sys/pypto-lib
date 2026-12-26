# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""PD6 compressed lengths and the shared QKV window writer helper."""

import pypto.language as pl

from config import T_DYN
from models.deepseek_v4_1_flash.input_pack import standalone_window_writers as standalone_window_writers


TOKEN_DYN = T_DYN
LENGTH_TILE = 128


@pl.jit.inline(auto_scope=False)
def prepare_compressed_lens(
    position_ids: pl.Tensor[[TOKEN_DYN], pl.INT32],
    lengths: pl.Tensor[[TOKEN_DYN], pl.INT32],
    compression_shift: pl.constexpr,
):
    """Derive visible C1A (shift 0) or C2A (shift 1) lengths; position -1 gives zero."""
    rows = pl.tensor.dim(position_ids, 0)
    positions_row = pl.reshape(position_ids, [1, rows])
    lengths_row = pl.reshape(lengths, [1, rows])
    for row in pl.parallel(0, rows, LENGTH_TILE):
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="prepare_compressed_lens"):
            active = pl.min(LENGTH_TILE, rows - row)
            positions = pl.load(positions_row, [0, row], [1, LENGTH_TILE], valid_shape=[1, active])
            visible = pl.add(positions, 1)
            compressed = pl.shrs(visible, compression_shift)
            pl.store(compressed, [0, row], lengths_row)
    return lengths
