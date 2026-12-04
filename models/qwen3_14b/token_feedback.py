# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Qwen3 sampled-token transport to an independently owned Host mirror."""

import pypto.language as pl

from constants import QWEN3_14B as M

SAMPLED_IDS_PAD = M.sampled_ids_pad


@pl.jit.inline
def mirror_sampled_ids_inline(
    sampled_ids: pl.Tensor,
    host_ids: pl.Tensor,
) -> pl.Tensor:
    """Copy device sampling output into the same dispatch's Host mirror."""
    for row in pl.parallel(pl.tensor.dim(sampled_ids, 0)):
        sampled_row = pl.slice(sampled_ids, [1, SAMPLED_IDS_PAD], [row, 0])
        host_row = pl.slice(host_ids, [1, SAMPLED_IDS_PAD], [row, 0])
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="token_mirror"):
            tokens = pl.load(sampled_row, [0, 0], [1, SAMPLED_IDS_PAD])
            pl.store(tokens, [0, 0], host_row)
    return host_ids


@pl.jit
def mirror_sampled_ids(
    sampled_ids: pl.Tensor,
    host_ids: pl.Out[pl.Tensor],
) -> pl.Tensor:
    return mirror_sampled_ids_inline(sampled_ids, host_ids)
