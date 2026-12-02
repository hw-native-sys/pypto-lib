# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Paged six-to-one grouped attention with FP32 scores and BF16 softmax masses."""

from pathlib import Path

import pypto.language as pl
from pypto.runtime import pto_isa_include_dir

from models.qwen3_5_0_8b.attention import build_prepare

prepare = build_prepare(24, 4)
KV_TILE = 16


@pl.jit.inline
def attention_rows(
    packed: pl.Tensor,
    q_norm: pl.Tensor,
    k_norm: pl.Tensor,
    cos: pl.Tensor,
    sin: pl.Tensor,
    positions: pl.Tensor,
    owners: pl.Tensor,
    table: pl.Tensor,
    page_size: pl.Scalar[pl.INDEX],
    keys: pl.Tensor,
    values: pl.Tensor,
    dest: pl.Tensor,
):
    q, keys, values = prepare(
        packed, q_norm, k_norm, cos, sin, positions, owners, table, page_size, keys, values
    )
    tokens = pl.tensor.dim(positions, 0)
    for worker in pl.spmd(48, name_hint="causal_attention"):
        for group in pl.range(worker, tokens * 24, 48):
            t = group // 24
            head = group % 24
            kv = head // 6
            owner = pl.cast(pl.read(owners, [t]), pl.INDEX)
            pos = pl.cast(pl.read(positions, [t]), pl.INDEX)
            query = pl.cast(q[t, head : head + 1, :], target_type=pl.FP32)
            repeat = pl.full([8, KV_TILE], dtype=pl.FP32, value=1.0)
            peak0 = pl.full([1, 8], dtype=pl.FP32, value=-3.402823e38)
            for block, (peak,) in pl.range(pos // KV_TILE + 1, init_values=(peak0,)):
                base = block * KV_TILE
                valid = pl.min(KV_TILE, pos + 1 - base)
                page = pl.cast(pl.read(table, [owner, base // page_size]), pl.INDEX)
                row = page * page_size + base % page_size
                key = pl.cast(keys[kv, row : row + KV_TILE, :], target_type=pl.FP32)
                dots = pl.reshape(pl.row_sum(pl.col_expand_mul(key, query)), [1, KV_TILE])
                scores = pl.col_expand_mul(repeat, pl.mul(dots, 0.0625))
                masked = pl.fillpad(pl.set_validshape(scores, 8, valid), pad_value=pl.PadValue.min)
                highest = pl.reshape(pl.row_max(pl.set_validshape(masked, 8, KV_TILE)), [1, 8])
                (maximum,) = pl.yield_(pl.maximum(peak, highest))
            zero = pl.full([1, 256], dtype=pl.FP32, value=0.0)
            den0 = pl.full([1, 8], dtype=pl.FP32, value=0.0)
            for block, (acc, den) in pl.range(pos // KV_TILE + 1, init_values=(zero, den0)):
                base = block * KV_TILE
                valid = pl.min(KV_TILE, pos + 1 - base)
                page = pl.cast(pl.read(table, [owner, base // page_size]), pl.INDEX)
                row = page * page_size + base % page_size
                key = pl.cast(keys[kv, row : row + KV_TILE, :], target_type=pl.FP32)
                value = pl.cast(values[kv, row : row + KV_TILE, :], target_type=pl.FP32)
                dots = pl.reshape(pl.row_sum(pl.col_expand_mul(key, query)), [1, KV_TILE])
                scores = pl.col_expand_mul(repeat, pl.mul(dots, 0.0625))
                shifted = pl.row_expand_sub(scores, pl.reshape(maximum, [8, 1]))
                mass = pl.exp(shifted)
                masked = pl.fillpad(pl.set_validshape(mass, 8, valid), pad_value=pl.PadValue.zero)
                live = pl.set_validshape(masked, 8, KV_TILE)
                total = pl.reshape(pl.row_sum(live), [1, 8])
                rounded = pl.cast(live[0:1, :], target_type=pl.BF16, mode="rint")
                weights = pl.reshape(pl.cast(rounded, target_type=pl.FP32), [KV_TILE, 1])
                pv = pl.col_sum(pl.row_expand_mul(value, weights))
                numerator, denominator = pl.yield_(pl.add(acc, pv), pl.add(den, total))
            result = pl.mul(numerator, pl.read(pl.recip(denominator), [0, 0]))
            context = pl.cast(result, target_type=pl.BF16, mode="rint")
            col = head * 512 + 256
            gate = pl.cast(packed[t : t + 1, col : col + 256], target_type=pl.FP32)
            sigmoid = pl.cast(pl.recip(pl.add(pl.exp(pl.neg(gate)), 1.0)), target_type=pl.BF16, mode="rint")
            gated = pl.mul(pl.cast(context, target_type=pl.FP32), pl.cast(sigmoid, target_type=pl.FP32))
            dest[t : t + 1, head * 256 : head * 256 + 256] = pl.cast(gated, pl.BF16, mode="rint")
    return dest, keys, values


@pl.jit.extern(
    core_type="aiv",
    aiv_source=Path(__file__).parent / "native/grouped.cpp",
    include_dirs=(pto_isa_include_dir(), Path(__file__).parent / "native"),
)
def causal(
    q: pl.Tensor,
    k: pl.Tensor,
    v: pl.Tensor,
    packed: pl.Tensor,
    positions: pl.Tensor,
    owners: pl.Tensor,
    table: pl.Tensor,
    out: pl.Out[pl.Tensor],
    page: pl.Scalar[pl.INDEX],
    blocks: pl.Scalar[pl.INDEX],
    pool: pl.Scalar[pl.INDEX],
    tokens: pl.Scalar[pl.INDEX],
) -> pl.Tensor: ...


@pl.jit.extern(
    core_type="aiv",
    aiv_source=Path(__file__).parent / "native/prepare.cpp",
    include_dirs=(pto_isa_include_dir(),),
)
def publish(
    packed: pl.Tensor,
    qw: pl.Tensor,
    kw: pl.Tensor,
    cos: pl.Tensor,
    sin: pl.Tensor,
    positions: pl.Tensor,
    owners: pl.Tensor,
    table: pl.Tensor,
    q: pl.Out[pl.Tensor],
    keys: pl.InOut[pl.Tensor],
    values: pl.InOut[pl.Tensor],
    page: pl.Scalar[pl.INDEX],
    blocks: pl.Scalar[pl.INDEX],
    pool: pl.Scalar[pl.INDEX],
    rows: pl.Scalar[pl.INDEX],
) -> pl.Tensor: ...


@pl.jit.inline
def grouped_rows(
    packed: pl.Tensor,
    q_norm: pl.Tensor,
    k_norm: pl.Tensor,
    cos: pl.Tensor,
    sin: pl.Tensor,
    positions: pl.Tensor,
    owners: pl.Tensor,
    table: pl.Tensor,
    page_size: pl.Scalar[pl.INDEX],
    keys: pl.Tensor,
    values: pl.Tensor,
    dest: pl.Tensor,
):
    tokens = pl.tensor.dim(positions, 0)
    blocks = pl.tensor.dim(table, 1)
    pool = pl.tensor.dim(keys, 1)
    query = pl.create_tensor([tokens * 6144], dtype=pl.BF16)
    with pl.spmd(48, name_hint="prepare_grouped"):
        query = publish(
            packed,
            q_norm,
            k_norm,
            cos,
            sin,
            positions,
            owners,
            table,
            query,
            keys,
            values,
            page_size,
            blocks,
            pool,
            tokens,
        )
    with pl.spmd(48, name_hint="grouped_attention"):
        dest = causal(
            query, keys, values, packed, positions, owners, table, dest, page_size, blocks, pool, tokens
        )
    return dest, keys, values


@pl.jit.extern(
    core_type="mixed",
    aic_source=Path(__file__).parent / "native/attention_dot.cpp",
    aiv_source=Path(__file__).parent / "native/attention_mass.cpp",
    dual_aiv_dispatch=True,
    include_dirs=(pto_isa_include_dir(), Path(__file__).parent / "native"),
)
def matrix_attention(
    q: pl.Tensor,
    k: pl.Tensor,
    v: pl.Tensor,
    packed: pl.Tensor,
    pos: pl.Tensor,
    owners: pl.Tensor,
    table: pl.Tensor,
    out: pl.Out[pl.Tensor],
    scratch: pl.InOut[pl.Tensor],
    page: pl.Scalar[pl.INDEX],
    cols: pl.Scalar[pl.INDEX],
    pool: pl.Scalar[pl.INDEX],
    rows: pl.Scalar[pl.INDEX],
) -> pl.Tensor: ...


@pl.jit.inline
def matrix_rows(
    packed: pl.Tensor,
    q_norm: pl.Tensor,
    k_norm: pl.Tensor,
    cos: pl.Tensor,
    sin: pl.Tensor,
    positions: pl.Tensor,
    owners: pl.Tensor,
    table: pl.Tensor,
    page_size: pl.Scalar[pl.INDEX],
    keys: pl.Tensor,
    values: pl.Tensor,
    dest: pl.Tensor,
):
    tokens = pl.tensor.dim(positions, 0)
    q = pl.create_tensor([tokens * 6144], dtype=pl.BF16)
    with pl.spmd(48, name_hint="prepare_grouped"):
        q = publish(
            packed,
            q_norm,
            k_norm,
            cos,
            sin,
            positions,
            owners,
            table,
            q,
            keys,
            values,
            page_size,
            pl.tensor.dim(table, 1),
            pl.tensor.dim(keys, 1),
            tokens,
        )
    scratch = pl.create_tensor([24, 65536], dtype=pl.FP32)
    with pl.spmd(24, name_hint="matrix_attention"):
        dest = matrix_attention(
            q,
            keys,
            values,
            packed,
            positions,
            owners,
            table,
            dest,
            scratch,
            page_size,
            pl.tensor.dim(table, 1),
            pl.tensor.dim(keys, 1),
            tokens,
        )
    return dest, keys, values
