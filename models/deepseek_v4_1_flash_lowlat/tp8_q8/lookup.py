# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compute both layers' 2/3/4-gram lookups in parallel with the first projections."""

from pathlib import Path

import pypto.language as pl
import pypto.language.distributed as pld
from pypto.runtime import pto_isa_include_dir

KERNELS = Path(__file__).resolve().parent / "kernels"
INCLUDES = (pto_isa_include_dir(), KERNELS)
SHARDS = 8
COLUMNS = 768
N0 = 48006168
N1 = 48016682
MAP = 129408


@pl.jit.extern(core_type="aiv", source=KERNELS / "engram.cpp", include_dirs=INCLUDES)
def lookup_rows(
    ids: pl.Tensor,
    meta: pl.Tensor,
    hash_params: pl.Tensor,
    e0: pl.Tensor,
    s0: pl.Tensor,
    e1: pl.Tensor,
    s1: pl.Tensor,
    rows: pl.Out[pl.Tensor],
    rank: pl.Scalar[pl.INT32],
): ...


@pl.jit.inline(auto_scope=False)
def fetch_ngrams(
    ids: pl.Tensor,
    meta: pl.Tensor,
    hash_params: pl.Tensor,
    e0: pl.Tensor,
    s0: pl.Tensor,
    e1: pl.Tensor,
    s1: pl.Tensor,
    window: pld.DistributedTensor,
    signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32],
):
    # Each of 32 workers collects three contiguous hash columns. Transfer
    # the two layers in one collective, covering the first 8 active rows.
    local = pl.create_tensor([32, COLUMNS], dtype=pl.BF16)
    with pl.spmd(32, name_hint="lookup_ngrams", allow_early_resolve=True):
        lookup_rows(ids, meta, hash_params, e0, s0, e1, s1, local, rank)
    with pl.spmd(SHARDS, name_hint="lookup_send", allow_early_resolve=True) as published:
        peer = pl.tile.get_block_idx()
        pld.tensor.put(
            dst=window,
            peer=peer,
            src=local,
            dst_offsets=[rank * 32, 0],
            src_offsets=[0, 0],
            shape=[32, COLUMNS],
            chunk_rows=32,
            chunk_cols=COLUMNS,
        )
        pld.system.notify(target=signal, peer=peer, offsets=[rank, 0], value=1, op=pld.NotifyOp.AtomicAdd)
    merged = pl.create_tensor([32, SHARDS * COLUMNS], dtype=pl.BF16)
    banks = pl.tensor.view(window, [SHARDS, 32, COLUMNS])
    with pl.spmd(32, name_hint="lookup_collect", deps=[published]):
        row = pl.tile.get_block_idx()
        for r in pl.range(SHARDS):
            pld.system.wait(signal=signal, offsets=[r, 0], expected=1, cmp=pld.WaitCmp.Ge)
        pieces = pl.load(banks, [0, row, 0], [SHARDS, 1, COLUMNS], target_memory=pl.Mem.Vec)
        pl.store(pl.reshape(pieces, [1, SHARDS * COLUMNS]), [row, 0], merged)
    return merged
