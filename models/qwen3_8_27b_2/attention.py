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

KV_TILE = 16


@pl.jit.inline
def prepare(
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
):
    """Normalize and rotate each Q and K once, then publish paged K/V before attention."""
    tokens = pl.tensor.dim(positions, 0)
    rows = pl.tensor.dim(packed, 0)
    query_gate = pl.reshape(packed, [rows, 28, 512])
    kv = pl.reshape(packed, [rows, 56, 256])
    q = pl.create_tensor([tokens, 24, 256], dtype=pl.BF16)
    # Three groups of eight query heads and one group of four keys plus four
    # values. Eight rows keep the FP32 reduction aligned. Values stay in BF16.
    for worker in pl.spmd(48, name_hint="prepare_grouped"):
        for task in pl.range(worker, tokens * 4, 48):
            t = task // 4
            group = task % 4
            pos = pl.cast(pl.read(positions, [t]), pl.INDEX)
            if group < 3:
                xf = pl.cast(query_gate[t, group * 8 : group * 8 + 8, :256], target_type=pl.FP32)
                weight = q_norm[:, :]
            else:
                xf = pl.cast(kv[t, 48:56, :], target_type=pl.FP32)
                weight = k_norm[:, :]

            ms = pl.mul(pl.row_sum(pl.mul(xf, xf)), 1.0 / 256)
            inv = pl.rsqrt(pl.add(ms, 1e-6), high_precision=True)
            scaled = pl.col_expand_mul(pl.row_expand_mul(xf, inv), weight)
            rounded = pl.cast(scaled, target_type=pl.BF16, mode="rint")
            normed = pl.cast(rounded, target_type=pl.FP32)
            c = pl.cast(cos[pos : pos + 1, :], target_type=pl.FP32)
            s = pl.cast(sin[pos : pos + 1, :], target_type=pl.FP32)
            # Round both products before the rotary add/subtract, as in the checkpoint model.
            lo = pl.cast(pl.col_expand_mul(normed[:, :32], c), target_type=pl.BF16, mode="rint")
            hi = pl.cast(pl.col_expand_mul(normed[:, 32:64], s), target_type=pl.BF16, mode="rint")
            left = pl.cast(
                pl.sub(pl.cast(lo, target_type=pl.FP32), pl.cast(hi, target_type=pl.FP32)),
                target_type=pl.BF16, mode="rint",
            )
            a = pl.cast(pl.col_expand_mul(normed[:, 32:64], c), target_type=pl.BF16, mode="rint")
            b = pl.cast(pl.col_expand_mul(normed[:, :32], s), target_type=pl.BF16, mode="rint")
            right = pl.cast(
                pl.add(pl.cast(a, target_type=pl.FP32), pl.cast(b, target_type=pl.FP32)),
                target_type=pl.BF16, mode="rint",
            )
            if group < 3:
                q[t, group * 8 : group * 8 + 8, :32] = left
                q[t, group * 8 : group * 8 + 8, 32:64] = right
                # A 192-column tail is strided within the 256-column source.
                for j in pl.unroll(8):
                    q[t, group * 8 + j : group * 8 + j + 1, 64:256] = rounded[j : j + 1, 64:256]
            else:
                owner = pl.cast(pl.read(owners, [t]), pl.INDEX)
                page = pl.cast(pl.read(table, [owner, pos // page_size]), pl.INDEX)
                row = page * page_size + pos % page_size
                for head in pl.unroll(4):
                    keys[head, row : row + 1, :32] = left[head : head + 1, :]
                    keys[head, row : row + 1, 32:64] = right[head : head + 1, :]
                    keys[head, row : row + 1, 64:256] = rounded[head : head + 1, 64:256]
                    values[head, row : row + 1, :] = kv[t, 52 + head : 53 + head, :]
    return q, keys, values


@pl.jit.inline
def attention_rows(
    q: pl.Tensor,
    packed: pl.Tensor,
    positions: pl.Tensor,
    owners: pl.Tensor,
    table: pl.Tensor,
    page_size: pl.Scalar[pl.INDEX],
    keys: pl.Tensor,
    values: pl.Tensor,
    dest: pl.Tensor,
):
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
    return dest


@pl.jit.extern(
    core_type="aiv",
    aiv_source=Path(__file__).parent / "native/grouped.cpp",
    include_dirs=(Path(__file__).parent / "native",),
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


@pl.jit.inline
def grouped_rows(
    q: pl.Tensor,
    packed: pl.Tensor,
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
    with pl.spmd(48, name_hint="grouped_attention"):
        dest = causal(
            q, keys, values, packed, positions, owners, table, dest, page_size, blocks, pool, tokens
        )
    return dest


@pl.jit.extern(
    core_type="mixed",
    aic_source=Path(__file__).parent / "native/attention_dot.cpp",
    aiv_source=Path(__file__).parent / "native/attention_mass.cpp",
    dual_aiv_dispatch=True,
    include_dirs=(Path(__file__).parent / "native",),
)
def matrix_attention(
    q: pl.Tensor,
    k: pl.Tensor,
    v: pl.Tensor,
    packed: pl.Tensor,
    pos: pl.Tensor,
    owners: pl.Tensor,
    table: pl.Tensor,
    out: pl.InOut[pl.Tensor],
    scratch: pl.InOut[pl.Tensor],
    page: pl.Scalar[pl.INDEX],
    cols: pl.Scalar[pl.INDEX],
    pool: pl.Scalar[pl.INDEX],
    rows: pl.Scalar[pl.INDEX],
) -> None: ...


@pl.jit.inline
def matrix_rows(
    q: pl.Tensor,
    packed: pl.Tensor,
    positions: pl.Tensor,
    owners: pl.Tensor,
    table: pl.Tensor,
    page_size: pl.Scalar[pl.INDEX],
    keys: pl.Tensor,
    values: pl.Tensor,
    dest: pl.Tensor,
):
    tokens = pl.tensor.dim(positions, 0)
    scratch = pl.create_tensor([24, 65536], dtype=pl.FP32)
    with pl.spmd(24, name_hint="matrix_attention"):
        matrix_attention(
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
    return dest
