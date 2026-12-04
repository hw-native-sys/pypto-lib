# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Capture selected pre-layer HC means in a bounded BF16 feature buffer."""

import pypto.language as pl
from config import FLASH as M, DSPARK as S
from config import LOCAL_T_DYN




TAP_ROWS_DYN = pl.dynamic("DSPARK_TAP_ROWS_DYN")


D = M.hidden_size


HC_MULT = M.hc_mult


TAP_WIDTH = S.tap_width


D_TILE = 256


WORKERS = 48


@pl.jit.inline
def capture_tap(
    hidden: pl.Tensor[[LOCAL_T_DYN, HC_MULT, D], pl.FP32],
    rows: pl.Tensor[[TAP_ROWS_DYN], pl.INT32],
    output: pl.Tensor[[TAP_ROWS_DYN, TAP_WIDTH], pl.BF16],
    slot: pl.Scalar[pl.INDEX],
):
    count = pl.tensor.dim(rows, 0)
    work = count * (D // D_TILE)
    workers = pl.min(pl.min(WORKERS, work), pl.system.available_aiv_count())
    for worker in pl.spmd(workers, name_hint="dspark_target_tap"):
        for tile in pl.range(worker, work, workers):
            row = tile // (D // D_TILE)
            column = tile % (D // D_TILE) * D_TILE
            source = pl.read(rows, [row])
            if source >= 0:
                value = pl.slice(hidden, [1, HC_MULT, D_TILE], [source, 0, column])
                streams = pl.reshape(value, [HC_MULT, D_TILE])
                mean = pl.mul(pl.col_sum(streams), 1.0 / HC_MULT)
                output[row:row + 1, slot * D + column:slot * D + column + D_TILE] = pl.cast(mean, pl.BF16, mode="rint")
    return output


def golden_capture(hidden, rows, output, slot):
    valid = rows >= 0
    output[valid, slot * D:(slot + 1) * D] = hidden[rows[valid].long()].float().mean(1).bfloat16()
















if __name__ == "__main__":
    validate()
