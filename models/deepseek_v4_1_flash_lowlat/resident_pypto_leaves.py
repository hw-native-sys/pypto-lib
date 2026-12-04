# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""A5 leaves for the resident device image."""

from pypto import language as pl


@pl.function(type=pl.FunctionType.AIV)
def prepare_embedding(source: pl.Tensor[[1, 5120], pl.BF16]):
    supplied = pl.tile.load(source, [0, 0], [1, 5120], target_memory=pl.Mem.Vec)
    packed: pl.Tile[[1, 5120], pl.BF16, pl.Mem.Vec,
                 pl.TileView(valid_shape=[1, 5120], stride=[5120, 1], start_offset=0)] = pl.tile.slice(
        supplied, [1, 5120], [0, 0],
    )
    widened = pl.tile.create([5120], pl.FP32, pl.Mem.Vec)
    stats = pl.tile.create([64], pl.FP32, pl.Mem.Vec)
    with pl.reg_scope(auto_sync=False):
        full = pl.reg.full_mask(lanes=64)
        zero = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        acc = zero
        for chunk in pl.hardware_loop(80):
            row = pl.reg.load(packed, chunk * 64, lanes=64)
            values = pl.reg.convert(row, dtype=pl.FP32)
            _widened = pl.reg.store(widened, chunk * 64, values)
            squares = pl.reg.mul(values, values, full)
            acc = pl.reg.add(acc, squares, full)
        reduced = pl.reg.reduce_sum(acc, full, reassoc=True)
        first = pl.reg.active_mask(1, lanes=64)
        broadcast = pl.reg.broadcast(reduced, lanes=64, dtype=pl.FP32)
        padded = pl.reg.select(first, broadcast, zero)
        _stats = pl.reg.store(stats, value=padded, mask=pl.reg.active_mask(32, lanes=64))


@pl.function(type=pl.FunctionType.AIV)
def prepare_target_squares(source: pl.Tensor[[1, 64], pl.FP32]):
    supplied = pl.tile.load(source, [0, 0], [1, 64], target_memory=pl.Mem.Vec)
    partial: pl.Tile[[1, 64], pl.FP32, pl.Mem.Vec,
                 pl.TileView(valid_shape=[1, 64], stride=[64, 1], start_offset=0)] = pl.tile.slice(
        supplied, [1, 64], [0, 0],
    )
    stats = pl.tile.create([64], pl.FP32, pl.Mem.Vec)
    with pl.reg_scope(auto_sync=False):
        lanes = pl.reg.load(partial, lanes=64)
        full = pl.reg.full_mask(lanes=64)
        reduced = pl.reg.reduce_sum(lanes, full, reassoc=True)
        zero = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        broadcast = pl.reg.broadcast(reduced, lanes=64, dtype=pl.FP32)
        padded = pl.reg.select(pl.reg.active_mask(1, lanes=64), broadcast, zero)
        _stats = pl.reg.store(stats, value=padded, mask=pl.reg.active_mask(32, lanes=64))


@pl.function(type=pl.FunctionType.AIV)
def confidence_exp_plus_one(source: pl.Tensor[[1, 64], pl.FP32]):
    supplied = pl.tile.load(source, [0, 0], [1, 64], target_memory=pl.Mem.Vec)
    panel: pl.Tile[[1, 64], pl.FP32, pl.Mem.Vec,
                 pl.TileView(valid_shape=[1, 64], stride=[64, 1], start_offset=0)] = pl.tile.slice(
        supplied, [1, 64], [0, 0],
    )
    with pl.reg_scope(auto_sync=False):
        active = pl.reg.active_mask(8, lanes=64)
        values = pl.reg.load(panel, lanes=64)
        exponential = pl.reg.exp(values, active)
        denominator = pl.reg.adds(exponential, 1.0, active)
        _result = pl.reg.store(panel, value=denominator, mask=active)


@pl.function(type=pl.FunctionType.AIV)
def promote_compressed_row(
    source: pl.Tensor[[1, 320], pl.UINT8],
    destination: pl.Out[pl.Tensor[[1, 320], pl.UINT8]],
):
    row = pl.tile.load(source, [0, 0], [1, 320], target_memory=pl.Mem.Vec)
    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE3, 0)
    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE3, 0)
    destination = pl.tile.store(row, [0, 0], destination)
    pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 0)
    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 0)


def leaf_specs():
    """Freeze the offsets owned by the native resident UB callers."""
    from .pypto_direct_resident import DirectResidentLeafSpec
    from .resident_pypto_leaves_c import leaf_specs as milestone_c_specs
    from .resident_pypto_leaves_d import leaf_specs as milestone_d_specs

    return (
        DirectResidentLeafSpec(prepare_embedding, "ub", (0, 10240, 30720)),
        DirectResidentLeafSpec(prepare_target_squares, "ub", (0, 256)),
        DirectResidentLeafSpec(confidence_exp_plus_one, "ub", (0,)),
        DirectResidentLeafSpec(promote_compressed_row),
        *milestone_c_specs(),
        *milestone_d_specs(),
    )
