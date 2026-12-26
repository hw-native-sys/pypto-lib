# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Gather native decode rows from the shared V4.1 RoPE tables."""

import pypto.language as pl

from config import T_DYN
from models.deepseek_v4_1_flash.rope_tables import (
    ROPE_ROWS_DYN as ROPE_ROWS_DYN,
    ROPE_DIM as ROPE_DIM,
    prepare_forward_rope_tables as prepare_forward_rope_tables,
    precompute_rope_tables as precompute_rope_tables,
    prepare_decode_rope_tables as prepare_decode_rope_tables,
    rope_row_ids as rope_row_ids,
)


@pl.jit.inline
def materialize_packed_rope_rows(
    angles: pl.Tensor[[ROPE_ROWS_DYN, ROPE_DIM], pl.FP32],
    position_ids: pl.Tensor[[T_DYN], pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
    rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    pair_start: pl.constexpr,
    worker_limit: pl.constexpr,
) -> pl.Scalar[pl.TASK_ID]:
    """Gather active token [cos | sin] rows directly from a contiguous packed table.

    Indexing the full [ROPE_ROWS_DYN, ROPE_DIM] table inside the SPMD kernel
    preserves the physical row stride (ROPE_DIM) instead of passing non-contiguous
    column slices across the SPMD boundary.
    """
    workers = pl.max(1, pl.min(num_tokens, pl.min(worker_limit, pl.system.available_aiv_count())))
    with pl.spmd(workers, name_hint="v41_packed_rope_rows") as rope_ready:
        worker = pl.tile.get_block_idx()
        for token in pl.range(worker, num_tokens, workers):
            position = pl.cast(pl.read(position_ids, [token]), pl.INDEX)
            if pair_start:
                if position >= 0 and (position + 1) % 2 == 0:
                    position = position - 1
                else:
                    position = -1
            if position >= 0:
                rope_cos[token : token + 1, :] = angles[position : position + 1, : ROPE_DIM // 2]
                rope_sin[token : token + 1, :] = angles[position : position + 1, ROPE_DIM // 2 :]
            else:
                rope_cos[token : token + 1, :] = pl.full([1, ROPE_DIM // 2], dtype=pl.FP32, value=1.0)
                rope_sin[token : token + 1, :] = pl.full([1, ROPE_DIM // 2], dtype=pl.FP32, value=0.0)
    return rope_ready
