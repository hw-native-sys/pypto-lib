# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bind the resident MK2 stage arguments once for the whole-cycle grid."""

"""A5 Cube, source scoring and Draft publication leaves for the resident image."""

from pypto import ir
from pypto import language as pl

from .resident_pypto_leaf_emitter import DirectResidentLeafSpec


@pl.function(type=pl.FunctionType.AIC)
def vocab_cube_mad(first: pl.Scalar[pl.BOOL]):
    left = pl.tile.create([16, 128], pl.BF16, pl.Mem.Left)
    right = pl.tile.create([128, 128], pl.BF16, pl.Mem.Right)
    acc = pl.tile.create([16, 128], pl.FP32, pl.Mem.Acc)
    _result = pl.tile.matmul_acc(acc, left, right, init_cond=first)


@pl.function(type=pl.FunctionType.AIC)
def source_cube_mad(first: pl.Scalar[pl.BOOL]):
    left = pl.tile.create([16, 256], pl.BF16, pl.Mem.Left)
    right = pl.tile.create([256, 128], pl.BF16, pl.Mem.Right)
    acc = pl.tile.create([16, 128], pl.FP32, pl.Mem.Acc)
    _result = pl.tile.matmul_acc(acc, left, right, init_cond=first)


@pl.function(type=pl.FunctionType.AIC)
def hc_linear_mad(first: pl.Scalar[pl.BOOL]):
    left = pl.tile.create([16, 64], pl.FP32, pl.Mem.Left)
    right = pl.tile.create([64, 32], pl.FP32, pl.Mem.Right)
    acc = pl.tile.create([16, 32], pl.FP32, pl.Mem.Acc)
    _result = pl.tile.matmul_acc(acc, left, right, init_cond=first, tf32_mode="round_away")


@pl.function(type=pl.FunctionType.AIV)
def source_score_factors(source: pl.Tensor[[1, 64], pl.FP32]):
    loaded = pl.tile.load(source, [0, 0], [1, 64], target_memory=pl.Mem.Vec)
    factors: pl.Tile[[1, 64], pl.FP32, pl.Mem.Vec,
                     pl.TileView(valid_shape=[1, 64], stride=[64, 1], start_offset=0)] = pl.tile.slice(
        loaded, [1, 64], [0, 0],
    )
    with pl.reg_scope(auto_sync=False):
        live = pl.reg.active_mask(32, lanes=64)
        values = pl.reg.load(factors, lanes=64)
        packed = pl.reg.convert(values, dtype=pl.BF16, rounding="R", saturate=False)
        rounded = pl.reg.convert(packed, dtype=pl.FP32)
        scaled = pl.reg.muls(rounded, 0.015625, live)
        bf16 = pl.reg.convert(scaled, dtype=pl.BF16, rounding="R", saturate=False)
        result = pl.reg.convert(bf16, dtype=pl.FP32)
        _updated = pl.reg.store(factors, value=result, mask=live)


def _source_squares(name, width):
    @pl.function(type=pl.FunctionType.AIV)
    def squares():
        values: pl.Tile[[width], pl.FP32, pl.MemRef("source", 0, width * 4), pl.Mem.Vec] = pl.tile.create(
            [width], pl.FP32, pl.Mem.Vec,
        )
        output: pl.Tile[[width], pl.FP32, pl.MemRef("squares", width * 4, width * 4), pl.Mem.Vec] = pl.tile.create(
            [width], pl.FP32, pl.Mem.Vec,
        )
        with pl.reg_scope(auto_sync=False):
            full = pl.reg.full_mask(lanes=64)
            for block in pl.hardware_loop(width // 64):
                offset = block * 64
                x = pl.reg.load(values, offset, lanes=64)
                bf16 = pl.reg.convert(x, dtype=pl.BF16, rounding="R", saturate=False)
                rounded = pl.reg.convert(bf16, dtype=pl.FP32)
                _wide = pl.reg.store(values, offset, rounded)
                product = pl.reg.mul(rounded, rounded, full)
                _squares = pl.reg.store(output, offset, product)

    return ir.Function(name, squares.params, [], squares.body, squares.span, type=pl.FunctionType.AIV)


def _source_normalize(name, width):
    @pl.function(type=pl.FunctionType.AIV)
    def normalize(inverse: pl.Scalar[pl.FP32]):
        values: pl.Tile[[width], pl.FP32, pl.MemRef("source", 0, width * 4), pl.Mem.Vec] = pl.tile.create(
            [width], pl.FP32, pl.Mem.Vec,
        )
        gain: pl.Tile[[width], pl.BF16, pl.MemRef("gain", width * 4, width * 2), pl.Mem.Vec] = pl.tile.create(
            [width], pl.BF16, pl.Mem.Vec,
        )
        output: pl.Tile[[width], pl.BF16, pl.MemRef("result", width * 6, width * 2), pl.Mem.Vec] = pl.tile.create(
            [width], pl.BF16, pl.Mem.Vec,
        )
        with pl.reg_scope(auto_sync=False):
            full = pl.reg.full_mask(lanes=64)
            for block in pl.hardware_loop(width // 64):
                offset = block * 64
                x = pl.reg.load(values, offset, lanes=64)
                packed = pl.reg.load(gain, offset, lanes=64)
                gamma = pl.reg.convert(packed, dtype=pl.FP32)
                scaled = pl.reg.muls(x, inverse, full)
                weighted = pl.reg.mul(scaled, gamma, full)
                bf16 = pl.reg.convert(weighted, dtype=pl.BF16, rounding="R", saturate=False)
                _out = pl.reg.store(output, offset, bf16)

    return ir.Function(name, normalize.params, [], normalize.body, normalize.span, type=pl.FunctionType.AIV)


source_latent_squares = _source_squares("source_latent_squares", 512)
source_index_squares = _source_squares("source_index_squares", 128)
source_latent_normalize = _source_normalize("source_latent_normalize", 512)
source_index_normalize = _source_normalize("source_index_normalize", 128)


@pl.function(type=pl.FunctionType.AIV)
def draft_embedding_publish(
    residual: pl.Out[pl.Tensor[[4, 5120], pl.FP32]],
    collapsed: pl.Out[pl.Tensor[[1, 5120], pl.FP32]],
    statistics: pl.Out[pl.Tensor[[1, 32], pl.FP32]],
):
    row: pl.Tile[[1, 5120], pl.FP32, pl.MemRef("value", 10240, 20480), pl.Mem.Vec] = pl.tile.create(
        [1, 5120], pl.FP32, pl.Mem.Vec,
    )
    sums: pl.Tile[[1, 32], pl.FP32, pl.MemRef("stats", 30720, 128), pl.Mem.Vec] = pl.tile.create(
        [1, 32], pl.FP32, pl.Mem.Vec,
    )
    pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
    for stream in pl.unroll(4):
        residual = pl.tile.store(row, [stream, 0], residual)
    collapsed = pl.tile.store(row, [0, 0], collapsed)
    statistics = pl.tile.store(sums, [0, 0], statistics)


@pl.function(type=pl.FunctionType.AIV)
def markov_predecessor_copy(
    source: pl.Tensor[[1, 256], pl.BF16],
    destination: pl.Out[pl.Tensor[[1, 256], pl.BF16]],
):
    row = pl.tile.load(source, [0, 0], [1, 256], target_memory=pl.Mem.Vec)
    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE3, 0)
    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE3, 0)
    destination = pl.tile.store(row, [0, 0], destination)


_NEG_INF = float("-inf")


def _markov_tail(name, columns):
    @pl.function(type=pl.FunctionType.AIV)
    def fold(
        base_scores: pl.Tensor[[1, 64], pl.FP32],
        bias_scores: pl.Tensor[[1, 64], pl.FP32],
        first_token: pl.Scalar[pl.INT32],
    ):
        base = pl.tile.load(base_scores, [0, 0], [1, 64], target_memory=pl.Mem.Vec)
        extra = pl.tile.load(bias_scores, [0, 0], [1, 64], target_memory=pl.Mem.Vec)
        logits: pl.Tile[[1, 64], pl.FP32, pl.Mem.Vec,
                        pl.TileView(valid_shape=[1, 64], stride=[64, 1], start_offset=0)] = pl.tile.slice(
            base, [1, 64], [0, 0],
        )
        bias: pl.Tile[[1, 64], pl.FP32, pl.Mem.Vec,
                      pl.TileView(valid_shape=[1, 64], stride=[64, 1], start_offset=0)] = pl.tile.slice(
            extra, [1, 64], [0, 0],
        )
        score_out: pl.Tile[[8], pl.FP32, pl.MemRef("score", 512, 32), pl.Mem.Vec] = pl.tile.create(
            [8], pl.FP32, pl.Mem.Vec,
        )
        token_out: pl.Tile[[8], pl.INT32, pl.MemRef("token", 544, 32), pl.Mem.Vec] = pl.tile.create(
            [8], pl.INT32, pl.Mem.Vec,
        )
        with pl.reg_scope(auto_sync=False):
            full = pl.reg.full_mask(lanes=64)
            active = pl.reg.active_mask(columns, lanes=64)
            x = pl.reg.load(logits, lanes=64)
            y = pl.reg.load(bias, lanes=64)
            total = pl.reg.add(x, y, active)
            padding = pl.reg.broadcast(_NEG_INF, lanes=64, dtype=pl.FP32)
            values = pl.reg.select(active, total, padding)
            best = pl.reg.reduce_max(values, full)
            repeated = pl.reg.broadcast(best, lanes=64, dtype=pl.FP32)
            tied = pl.reg.compare(repeated, values, active, predicate="eq")
            ids = pl.reg.index_gen(first_token, lanes=64, dtype=pl.INT32)
            sentinel = pl.reg.broadcast(2147483647, lanes=64, dtype=pl.INT32)
            candidates = pl.reg.select(tied, ids, sentinel)
            winner = pl.reg.reduce_min(candidates, full)
            _score = pl.reg.store(score_out, value=best)
            _token = pl.reg.store(token_out, value=winner)

    return ir.Function(name, fold.params, [], fold.body, fold.span, type=pl.FunctionType.AIV)


markov_tail16 = _markov_tail("markov_tail16", 16)
markov_tail32 = _markov_tail("markov_tail32", 32)


def leaf_specs():
    """Bind generated leaves to caller-owned resources and events."""
    return (
        DirectResidentLeafSpec(vocab_cube_mad, "cube_mad"),
        DirectResidentLeafSpec(source_cube_mad, "cube_mad"),
        DirectResidentLeafSpec(hc_linear_mad, "cube_mad"),
        DirectResidentLeafSpec(source_score_factors, "ub", (0,)),
        DirectResidentLeafSpec(source_latent_squares, "ub", (0, 2048), (2048,)),
        DirectResidentLeafSpec(source_index_squares, "ub", (0, 512), (512,)),
        DirectResidentLeafSpec(source_latent_normalize, "ub", (0, 2048, 3072, -1), (2048, 3072)),
        DirectResidentLeafSpec(source_index_normalize, "ub", (0, 512, 768, -1), (512, 768)),
        DirectResidentLeafSpec(draft_embedding_publish, gm_ub_offsets=(("row", 10240), ("sums", 30720))),
        DirectResidentLeafSpec(markov_predecessor_copy),
        DirectResidentLeafSpec(markov_tail16, "ub", (0, 256, 512, 544, -1), (256, 512, 544)),
        DirectResidentLeafSpec(markov_tail32, "ub", (0, 256, 512, 544, -1), (256, 512, 544)),
    )
