# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""A5 leaves for the resident device image."""

"""A5 arithmetic leaves for HC, vocabulary reduction, Engram, and Draft."""

from pypto import ir
from pypto import language as pl


@pl.function(type=pl.FunctionType.AIV)
def hc_stream_squares():
    panel: pl.Tile[[1024], pl.FP32, pl.MemRef("panel", 0, 4096), pl.Mem.Vec] = pl.tile.create(
        [1024], pl.FP32, pl.Mem.Vec,
    )
    output: pl.Tile[[8], pl.FP32, pl.MemRef("sum", 4096, 32), pl.Mem.Vec] = pl.tile.create(
        [8], pl.FP32, pl.Mem.Vec,
    )
    with pl.reg_scope(auto_sync=False):
        full = pl.reg.full_mask(lanes=64)
        left_sum = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        right_sum = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        for block in pl.hardware_loop(8):
            offset = block * 128
            left = pl.reg.load(panel, offset, lanes=64)
            right = pl.reg.load(panel, offset + 64, lanes=64)
            left_sum = pl.reg.mula(left_sum, left, left, full)
            right_sum = pl.reg.mula(right_sum, right, right, full)
        lanes = pl.reg.add(left_sum, right_sum, full)
        total = pl.reg.reduce_sum(lanes, full, reassoc=True)
        _sum = pl.reg.store(output, value=total)


@pl.function(type=pl.FunctionType.AIV)
def hc_projection_sum(source: pl.Tensor[[1, 1056], pl.FP32], steps: pl.Scalar[pl.INDEX]):
    loaded = pl.tile.load(source, [0, 0], [1, 1056], target_memory=pl.Mem.Vec)
    parts: pl.Tile[[1, 1056], pl.FP32, pl.Mem.Vec,
                  pl.TileView(valid_shape=[1, 1056], stride=[1056, 1], start_offset=0)] = pl.tile.slice(
        loaded, [1, 1056], [0, 0],
    )
    output: pl.Tile[[64], pl.FP32, pl.MemRef("out", 4224, 256), pl.Mem.Vec] = pl.tile.create(
        [64], pl.FP32, pl.Mem.Vec,
    )
    with pl.reg_scope(auto_sync=False):
        active = pl.reg.active_mask(32, lanes=64)
        acc = pl.reg.load(parts, lanes=64)
        for index in pl.hardware_loop(steps):
            part = pl.reg.load(parts, index * 32 + 32, lanes=64)
            acc = pl.reg.add(acc, part, active)
        _sum = pl.reg.store(output, value=acc, mask=active)
        pl.reg.mem_bar("VST_VLD")


@pl.function(type=pl.FunctionType.AIV)
def vocab_rank_fold(score_in: pl.Tensor[[1, 64], pl.FP32], token_in: pl.Tensor[[1, 64], pl.INT32]):
    loaded = pl.tile.load(score_in, [0, 0], [1, 64], target_memory=pl.Mem.Vec)
    scores: pl.Tile[[1, 64], pl.FP32, pl.Mem.Vec,
                  pl.TileView(valid_shape=[1, 64], stride=[64, 1], start_offset=0)] = pl.tile.slice(
        loaded, [1, 64], [0, 0],
    )
    loaded_tokens = pl.tile.load(token_in, [0, 0], [1, 64], target_memory=pl.Mem.Vec)
    tokens: pl.Tile[[1, 64], pl.INT32, pl.Mem.Vec,
                  pl.TileView(valid_shape=[1, 64], stride=[64, 1], start_offset=0)] = pl.tile.slice(
        loaded_tokens, [1, 64], [0, 0],
    )
    score_out: pl.Tile[[16], pl.FP32, pl.MemRef("score", 512, 64), pl.Mem.Vec] = pl.tile.create(
        [16], pl.FP32, pl.Mem.Vec,
    )
    token_out: pl.Tile[[16], pl.INT32, pl.MemRef("token", 576, 64), pl.Mem.Vec] = pl.tile.create(
        [16], pl.INT32, pl.Mem.Vec,
    )
    with pl.reg_scope(auto_sync=False):
        full = pl.reg.full_mask(lanes=64)
        values = pl.reg.load(scores, lanes=64)
        best = pl.reg.reduce_max(values, full)
        repeated = pl.reg.broadcast(best, lanes=64, dtype=pl.FP32)
        ids = pl.reg.load(tokens, lanes=64)
        tied = pl.reg.compare(repeated, values, full, predicate="eq")
        sentinel = pl.reg.broadcast(2147483647, lanes=64, dtype=pl.INT32)
        candidates = pl.reg.select(tied, ids, sentinel)
        winner = pl.reg.reduce_min(candidates, full)
        _score = pl.reg.store(score_out, value=best)
        _token = pl.reg.store(token_out, value=winner)


@pl.function(type=pl.FunctionType.AIV)
def engram_hidden_squares():
    hidden: pl.Tile[[5120], pl.FP32, pl.MemRef("hidden", 0, 20480), pl.Mem.Vec] = pl.tile.create(
        [5120], pl.FP32, pl.Mem.Vec,
    )
    output: pl.Tile[[128], pl.FP32, pl.MemRef("squares", 20480, 512), pl.Mem.Vec] = pl.tile.create(
        [128], pl.FP32, pl.Mem.Vec,
    )
    with pl.reg_scope(auto_sync=False):
        full = pl.reg.full_mask(lanes=64)
        low = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        high = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        for block in pl.hardware_loop(40):
            offset = block * 128
            x0 = pl.reg.load(hidden, offset, lanes=64)
            square0 = pl.reg.mul(x0, x0, full)
            low = pl.reg.add(low, square0, full)
            x1 = pl.reg.load(hidden, offset + 64, lanes=64)
            square1 = pl.reg.mul(x1, x1, full)
            high = pl.reg.add(high, square1, full)
        _lo = pl.reg.store(output, value=low)
        _hi = pl.reg.store(output, 64, high)


@pl.function(type=pl.FunctionType.AIV)
def engram_gate_denominator(source: pl.Tensor[[1, 64], pl.FP32]):
    loaded = pl.tile.load(source, [0, 0], [1, 64], target_memory=pl.Mem.Vec)
    panel: pl.Tile[[1, 64], pl.FP32, pl.Mem.Vec,
                  pl.TileView(valid_shape=[1, 64], stride=[64, 1], start_offset=0)] = pl.tile.slice(
        loaded, [1, 64], [0, 0],
    )
    with pl.reg_scope(auto_sync=False):
        active = pl.reg.active_mask(16, lanes=64)
        data = pl.reg.load(panel, lanes=64)
        exponential = pl.reg.exp(data, active)
        denominator = pl.reg.adds(exponential, 1.0, active)
        _out = pl.reg.store(panel, value=denominator, mask=active)


@pl.function(type=pl.FunctionType.AIV)
def engram_residual(gate: pl.Scalar[pl.FP32]):
    residual: pl.Tile[[640], pl.FP32, pl.MemRef("residual", 0, 2560), pl.Mem.Vec] = pl.tile.create(
        [640], pl.FP32, pl.Mem.Vec,
    )
    decoded: pl.Tile[[640], pl.FP32, pl.MemRef("value", 2560, 2560), pl.Mem.Vec] = pl.tile.create(
        [640], pl.FP32, pl.Mem.Vec,
    )
    with pl.reg_scope(auto_sync=False):
        full = pl.reg.full_mask(lanes=64)
        for block in pl.hardware_loop(10):
            offset = block * 64
            value = pl.reg.load(decoded, offset, lanes=64)
            hidden = pl.reg.load(residual, offset, lanes=64)
            scaled = pl.reg.muls(value, gate, full)
            added = pl.reg.add(scaled, hidden, full)
            bf16 = pl.reg.convert(added, dtype=pl.BF16, rounding="R", saturate=False)
            result = pl.reg.convert(bf16, dtype=pl.FP32)
            _out = pl.reg.store(residual, offset, result)




@pl.function(type=pl.FunctionType.AIV)
def lm_head_rms(source: pl.Tensor[[1, 64], pl.FP32], epsilon: pl.Scalar[pl.FP32]):
    loaded = pl.tile.load(source, [0, 0], [1, 64], target_memory=pl.Mem.Vec)
    sums: pl.Tile[[1, 64], pl.FP32, pl.Mem.Vec,
                  pl.TileView(valid_shape=[1, 64], stride=[64, 1], start_offset=0)] = pl.tile.slice(
        loaded, [1, 64], [0, 0],
    )
    row: pl.Tile[[5120], pl.FP32, pl.MemRef("row", 256, 20480), pl.Mem.Vec] = pl.tile.create(
        [5120], pl.FP32, pl.Mem.Vec,
    )
    gain: pl.Tile[[5120], pl.BF16, pl.MemRef("gain", 20736, 10240), pl.Mem.Vec] = pl.tile.create(
        [5120], pl.BF16, pl.Mem.Vec,
    )
    output: pl.Tile[[5120], pl.BF16, pl.MemRef("out", 30976, 10240), pl.Mem.Vec] = pl.tile.create(
        [5120], pl.BF16, pl.Mem.Vec,
    )
    with pl.reg_scope(auto_sync=False):
        full = pl.reg.full_mask(lanes=64)
        lanes = pl.reg.load(sums, lanes=64)
        total = pl.reg.reduce_sum(lanes, full, reassoc=True)
        repeated = pl.reg.broadcast(total, lanes=64, dtype=pl.FP32)
        mean = pl.reg.muls(repeated, 1.0 / 5120, full)
        variance = pl.reg.adds(mean, epsilon, full)
        root = pl.reg.sqrt(variance, full)
        one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
        inverse = pl.reg.div(one, root, full)
        for block in pl.hardware_loop(80):
            offset = block * 64
            x = pl.reg.load(row, offset, lanes=64)
            packed = pl.reg.load(gain, offset, lanes=64)
            weight = pl.reg.convert(packed, dtype=pl.FP32)
            scaled = pl.reg.mul(x, inverse, full)
            normalized = pl.reg.mul(scaled, weight, full)
            rounded = pl.reg.convert(normalized, dtype=pl.BF16, rounding="R", saturate=False)
            _out = pl.reg.store(output, offset, rounded)


@pl.function(type=pl.FunctionType.AIV)
def draft_context_rms(
    slots: pl.Tensor[[16], pl.INT32],
    source: pl.Tensor[[6, 5120], pl.BF16],
    gain: pl.Tensor[[1, 5120], pl.BF16],
    destination: pl.Out[pl.Tensor[[16, 5120], pl.BF16]],
    row: pl.Scalar[pl.INDEX],
):
    zero = pl.tile.full([1, 5120], pl.FP32, 0.0)
    out = pl.tile.cast(zero, pl.BF16, mode="round")
    slot = pl.tensor.read(slots, [row])
    if row < 6 and slot >= 0:
        packed = pl.tile.load(source, [row, 0], [1, 5120], target_memory=pl.Mem.Vec)
        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
        values = pl.tile.cast(packed, pl.FP32, mode="round")
        squares = pl.tile.mul(values, values)
        columns = pl.tile.reshape(squares, [640, 8])
        reduced = pl.tile.col_sum(columns)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.S, 0)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.S, 0)
        total = pl.cast(0.0, pl.FP32)
        for lane in pl.unroll(8):
            total = total + pl.tile.read(reduced, [0, lane])
        pl.system.set_flag(pl.PipeType.S, pl.PipeType.V, 0)
        pl.system.wait_flag(pl.PipeType.S, pl.PipeType.V, 0)
        eps = pl.tile.full([1, 8], pl.FP32, 1.0e-6)
        mean = pl.tile.add(eps, total * (1.0 / 5120))
        inverse = pl.tile.rsqrt(mean)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.S, 1)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.S, 1)
        scale = pl.tile.read(inverse, [0, 0])
        pl.system.set_flag(pl.PipeType.S, pl.PipeType.MTE2, 0)
        scaled = pl.tile.mul(values, scale)
        pl.system.wait_flag(pl.PipeType.S, pl.PipeType.MTE2, 0)
        bf_gain = pl.tile.load(gain, [0, 0], [1, 5120], target_memory=pl.Mem.Vec)
        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 1)
        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 1)
        weight = pl.tile.cast(bf_gain, pl.FP32, mode="round")
        weighted = pl.tile.mul(scaled, weight)
        out = pl.tile.cast(weighted, pl.BF16, mode="rint")
    pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
    pl.system.barrier(pipe=pl.PipeType.ALL)
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
    destination = pl.tile.store(out, [row, 0], destination)
    pl.system.barrier(pipe=pl.PipeType.ALL)


@pl.function(type=pl.FunctionType.AIV)
def draft_context_gather(
    source: pl.Tensor[[6, 640], pl.BF16],
    destination: pl.Out[pl.Tensor[[6, 5120], pl.BF16]],
    published: pl.InOut[pl.Tensor[[6, 640], pl.BF16]],
    shard_column: pl.Scalar[pl.INDEX],
    is_owner: pl.Scalar[pl.BOOL],
):
    shard = pl.tile.load(source, [0, 0], [6, 640], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE3, 0)
    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE3, 0)
    destination = pl.tile.store(shard, [0, shard_column], destination)
    if is_owner:
        published = pl.tile.store(shard, [0, 0], published, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)


@pl.function(type=pl.FunctionType.AIV)
def engram_weighted_dot():
    hidden: pl.Tile[[640], pl.FP32, pl.MemRef("hidden", 0, 2560), pl.Mem.Vec] = pl.tile.create(
        [640], pl.FP32, pl.Mem.Vec,
    )
    gain: pl.Tile[[640], pl.FP32, pl.MemRef("gain", 2560, 2560), pl.Mem.Vec] = pl.tile.create(
        [640], pl.FP32, pl.Mem.Vec,
    )
    key: pl.Tile[[640], pl.FP32, pl.MemRef("key", 5120, 2560), pl.Mem.Vec] = pl.tile.create(
        [640], pl.FP32, pl.Mem.Vec,
    )
    product: pl.Tile[[640], pl.FP32, pl.MemRef("product", 7680, 2560), pl.Mem.Vec] = pl.tile.create(
        [640], pl.FP32, pl.Mem.Vec,
    )
    with pl.reg_scope(auto_sync=False):
        full = pl.reg.full_mask(lanes=64)
        for block in pl.hardware_loop(10):
            offset = block * 64
            x = pl.reg.load(hidden, offset, lanes=64)
            w = pl.reg.load(gain, offset, lanes=64)
            k = pl.reg.load(key, offset, lanes=64)
            weighted = pl.reg.mul(x, w, full)
            score = pl.reg.mul(weighted, k, full)
            _out = pl.reg.store(product, offset, score)


@pl.function(type=pl.FunctionType.AIV)
def markov_tile_fold(
    base_scores: pl.Tensor[[1, 64], pl.FP32],
    bias_scores: pl.Tensor[[1, 64], pl.FP32],
    first_token: pl.Scalar[pl.INT32],
):
    base_tile = pl.tile.load(base_scores, [0, 0], [1, 64], target_memory=pl.Mem.Vec)
    bias_tile = pl.tile.load(bias_scores, [0, 0], [1, 64], target_memory=pl.Mem.Vec)
    logits: pl.Tile[[1, 64], pl.FP32, pl.Mem.Vec,
                    pl.TileView(valid_shape=[1, 64], stride=[64, 1], start_offset=0)] = pl.tile.slice(
        base_tile, [1, 64], [0, 0],
    )
    bias: pl.Tile[[1, 64], pl.FP32, pl.Mem.Vec,
                  pl.TileView(valid_shape=[1, 64], stride=[64, 1], start_offset=0)] = pl.tile.slice(
        bias_tile, [1, 64], [0, 0],
    )
    score_out: pl.Tile[[8], pl.FP32, pl.MemRef("score", 512, 32), pl.Mem.Vec] = pl.tile.create(
        [8], pl.FP32, pl.Mem.Vec,
    )
    token_out: pl.Tile[[8], pl.INT32, pl.MemRef("token", 544, 32), pl.Mem.Vec] = pl.tile.create(
        [8], pl.INT32, pl.Mem.Vec,
    )
    with pl.reg_scope(auto_sync=False):
        full = pl.reg.full_mask(lanes=64)
        x = pl.reg.load(logits, lanes=64)
        y = pl.reg.load(bias, lanes=64)
        values = pl.reg.add(x, y, full)
        best = pl.reg.reduce_max(values, full)
        repeated = pl.reg.broadcast(best, lanes=64, dtype=pl.FP32)
        tied = pl.reg.compare(repeated, values, full, predicate="eq")
        ids = pl.reg.index_gen(first_token, lanes=64, dtype=pl.INT32)
        sentinel = pl.reg.broadcast(2147483647, lanes=64, dtype=pl.INT32)
        candidates = pl.reg.select(tied, ids, sentinel)
        winner = pl.reg.reduce_min(candidates, full)
        _score = pl.reg.store(score_out, value=best)
        _token = pl.reg.store(token_out, value=winner)


def _hc_prepare_collapse(name: str, first: bool):
    @pl.function(type=pl.FunctionType.AIV)
    def hc_prepare_collapse(
        source: pl.Tensor[[1, 5120], pl.FP32],
        coefficients: pl.Tensor[[1, 8], pl.FP32],
        previous: pl.Tensor[[1, 64], pl.FP32],
    ):
        loaded_streams = pl.tile.load(source, [0, 0], [1, 5120], target_memory=pl.Mem.Vec)
        loaded_mix = pl.tile.load(coefficients, [0, 0], [1, 8], target_memory=pl.Mem.Vec)
        loaded_sums = pl.tile.load(previous, [0, 0], [1, 64], target_memory=pl.Mem.Vec)
        streams: pl.Tile[[1, 5120], pl.FP32, pl.Mem.Vec,
                         pl.TileView(valid_shape=[1, 5120], stride=[5120, 1], start_offset=0)] = pl.tile.slice(
            loaded_streams, [1, 5120], [0, 0],
        )
        mix: pl.Tile[[1, 8], pl.FP32, pl.Mem.Vec,
                     pl.TileView(valid_shape=[1, 8], stride=[8, 1], start_offset=0)] = pl.tile.slice(
            loaded_mix, [1, 8], [0, 0],
        )
        partial: pl.Tile[[1, 64], pl.FP32, pl.Mem.Vec,
                         pl.TileView(valid_shape=[1, 64], stride=[64, 1], start_offset=0)] = pl.tile.slice(
            loaded_sums, [1, 64], [0, 0],
        )
        out = pl.tile.create([1280], pl.FP32, pl.Mem.Vec)
        with pl.reg_scope(auto_sync=False):
            full = pl.reg.full_mask(lanes=64)
            c0 = pl.reg.load(mix, 0, lanes=1)
            c1 = pl.reg.load(mix, 1, lanes=1)
            c2 = pl.reg.load(mix, 2, lanes=1)
            c3 = pl.reg.load(mix, 3, lanes=1)
            m0 = pl.reg.broadcast(c0, lanes=64, dtype=pl.FP32)
            m1 = pl.reg.broadcast(c1, lanes=64, dtype=pl.FP32)
            m2 = pl.reg.broadcast(c2, lanes=64, dtype=pl.FP32)
            m3 = pl.reg.broadcast(c3, lanes=64, dtype=pl.FP32)
            if first:
                sums = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
            else:
                sums = pl.reg.load(partial, lanes=64)
            for block in pl.hardware_loop(20):
                offset = block * 64
                x0 = pl.reg.load(streams, offset, lanes=64)
                x1 = pl.reg.load(streams, offset + 1280, lanes=64)
                x2 = pl.reg.load(streams, offset + 2560, lanes=64)
                x3 = pl.reg.load(streams, offset + 3840, lanes=64)
                p0 = pl.reg.mul(x0, m0, full)
                p1 = pl.reg.mul(x1, m1, full)
                p2 = pl.reg.mul(x2, m2, full)
                p3 = pl.reg.mul(x3, m3, full)
                low = pl.reg.add(p0, p1, full)
                high = pl.reg.add(p2, p3, full)
                collapsed = pl.reg.add(low, high, full)
                _out = pl.reg.store(out, offset, collapsed)
                squares = pl.reg.mul(collapsed, collapsed, full)
                sums = pl.reg.add(sums, squares, full)
            _sums = pl.reg.store(partial, value=sums)
            pl.reg.mem_bar("VST_VLD")
    return ir.Function(name, hc_prepare_collapse.params, [], hc_prepare_collapse.body,
                       hc_prepare_collapse.span, type=pl.FunctionType.AIV)


hc_prepare_first = _hc_prepare_collapse("hc_prepare_first", True)
hc_prepare_next = _hc_prepare_collapse("hc_prepare_next", False)


def leaf_specs():
    """Bind the compiled arithmetic to the resident UB and GM arguments."""
    from .resident_pypto_leaf_emitter import DirectResidentLeafSpec

    return (
        DirectResidentLeafSpec(hc_stream_squares, "ub", (0, 4096), (4096,)),
        DirectResidentLeafSpec(hc_projection_sum, "ub", (0, 4224, -1), (4224,)),
        DirectResidentLeafSpec(vocab_rank_fold, "ub", (0, 256, 512, 576)),
        DirectResidentLeafSpec(lm_head_rms, "ub", (0, 256, 20736, 30976, -1), (256, 20736, 30976)),
        DirectResidentLeafSpec(engram_hidden_squares, "ub", (0, 20480), (20480,)),
        DirectResidentLeafSpec(engram_gate_denominator, "ub", (0,)),
        DirectResidentLeafSpec(engram_residual, "ub", (2560, 0, -1), (2560,)),
        DirectResidentLeafSpec(draft_context_rms, reuse_retire_barrier=True),
        DirectResidentLeafSpec(draft_context_gather, gm_ub_offsets=(("shard", 0),)),
        DirectResidentLeafSpec(engram_weighted_dot, "ub", (0, 2560, 5120, 7680), (2560, 5120, 7680)),
        DirectResidentLeafSpec(markov_tile_fold, "ub", (0, 256, 512, 544, -1), (256, 512, 544)),
        DirectResidentLeafSpec(hc_prepare_first, "ub", (20480, 0, 20768, 20512), (20480, 20768, 20512)),
        DirectResidentLeafSpec(hc_prepare_next, "ub", (20480, 20512, 0, 20768), (20480, 20768, 20512)),
    )
