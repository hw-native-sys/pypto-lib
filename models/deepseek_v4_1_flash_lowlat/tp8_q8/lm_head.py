# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Select replicated hidden rows and all-gather their vocabulary-sharded logits."""

import pypto.language as pl

from ..config import T_PAD, VOCAB_PER_TP, D
from ..lm_head import LAST_TILE, LAST_WIDTH, PROJECT_TILE, _lm_project_tile


@pl.jit.inline
def local_lm(
    hidden: pl.Tensor,
    weight: pl.Tensor[[D, VOCAB_PER_TP], pl.BF16, pl.NZ],
    indices: pl.Tensor,
    shard: pl.Tensor,
):
    selected = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
    for row in pl.spmd(T_PAD, name_hint="lm_head_select"):
        source = pl.read(indices, [row])
        value = pl.tile.full([1, D], dtype=pl.BF16, value=0.0)
        if source >= 0 and source < pl.tensor.dim(hidden, 0):
            value = pl.load(hidden, [source, 0], [1, D])
        pl.store(value, [row, 0], selected)
    for worker in pl.spmd(32, name_hint="lm_head_project"):
        for tile in pl.range(worker, LAST_TILE, 32):
            col = tile * PROJECT_TILE
            acc = _lm_project_tile(selected, weight, col, PROJECT_TILE)
            pl.store(acc, [0, col], shard)
        if worker == LAST_TILE % 32:
            start = LAST_TILE * PROJECT_TILE
            tail = _lm_project_tile(selected, weight, start, LAST_WIDTH)
            pl.store(tail, [0, start], shard)
    return shard
