# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Separate MXFP4 W13 and W2 stages for full-width expert placement."""

import pypto.language as pl

from .config import (
    D, FLASH, MX_GROUP, ROUTED_INTER_TILE, ROUTED_W13_K_TILE, ROUTED_W13_N_TILE, ROUTED_W13_PANELS,
    ROUTED_W2_N_TILE, ROUTED_W2_PANELS, SHARED_W2_K, T_PAD, W2_K,
)
from .gemm import mx_projection_tile

W13_SLOT = ROUTED_W13_K_TILE * ROUTED_W13_N_TILE
W13_RESULT = T_PAD * ROUTED_W13_N_TILE * 4
if W2_K == FLASH.moe_intermediate_size:
    W2_PACKET_K_TILE = 384
else:
    W2_PACKET_K_TILE = W2_K if W2_K == 320 else 192
W2_SLOT = W2_PACKET_K_TILE * ROUTED_W2_N_TILE
W2_RESULT = T_PAD * ROUTED_W2_N_TILE * 4
# A single-packet expert can use the second weight slot before the shared result arrives.
W2_LOOKAHEAD = 2 if W2_PACKET_K_TILE == W2_K else 1
W13_WEIGHT_RING = 4 * W13_SLOT
W13_RESULT_RING = 2 * W13_RESULT
W2_WEIGHT_RING = 3 * W2_SLOT
W2_RESULT_RING = 2 * W2_RESULT
CUBE_READY = 14
LIMIT = FLASH.swiglu_limit


@pl.jit.inline(auto_scope=False)
def _scale_panel(scales: pl.Tensor, bank: pl.Scalar[pl.INDEX], col: pl.Scalar[pl.INDEX],
                 groups: pl.constexpr, n_tile: pl.constexpr):
    flat = pl.tensor.view(scales, [scales.shape[0] * scales.shape[1]], layout=pl.ND)
    origin = bank * scales.shape[1] + col * groups
    panel = pl.tensor.view(flat, [groups * n_tile], offsets=[origin])
    nn = pl.tensor.view(panel, [groups, n_tile], layout=pl.MX_B_NN)
    return pl.load(nn, [0, 0], [groups, n_tile], target_memory=pl.Mem.Mat)


@pl.jit.inline(auto_scope=False)
def _w2_mx_step(
    x: pl.Tile[[T_PAD, W2_K], pl.FP8E4M3FN, pl.Mem.Mat],
    sx: pl.Tile[[T_PAD, W2_K // MX_GROUP], pl.FP8E8M0, pl.Mem.Mat],
    w: pl.Tile[[W2_PACKET_K_TILE, ROUTED_W2_N_TILE], pl.FP8E4M3FN, pl.Mem.Mat],
    sw: pl.Tile[[W2_K // MX_GROUP, ROUTED_W2_N_TILE], pl.FP8E8M0, pl.Mem.Mat],
    acc: pl.Tile[[T_PAD, ROUTED_W2_N_TILE], pl.FP32, pl.Mem.Acc],
    k: pl.Scalar[pl.INDEX], wk: pl.Scalar[pl.INDEX], size: pl.constexpr,
):
    a = pl.tile.extract(x, 0, k, [T_PAD, size], target_memory=pl.Mem.Left)
    sa = pl.tile.extract(sx, 0, k // MX_GROUP, [T_PAD, size // MX_GROUP], target_memory=pl.Mem.LeftScale)
    b = pl.tile.extract(w, wk, 0, [size, ROUTED_W2_N_TILE], target_memory=pl.Mem.Right)
    sb = pl.tile.extract(sw, k // MX_GROUP, 0, [size // MX_GROUP, ROUTED_W2_N_TILE], target_memory=pl.Mem.RightScale)
    if k == 0:
        acc = pl.matmul_mx(a, sa, b, sb)
    else:
        acc = pl.matmul_mx_acc(acc, a, sa, b, sb)
    return acc


@pl.jit.incore(level=pl.Level.AIC)
def _expert_w13_cube(
    x: pl.Tensor, sx: pl.Tensor, w13: pl.Tensor, s13: pl.Tensor, ids: pl.Tensor, count: pl.Tensor,
    payload: pl.Out[pl.Tensor], backing: pl.Out[pl.Tensor],
):
    pl.func_attr({"split_aiv": True})
    ring = pl.system.reserve_buffer(name="w13_weights", size=W13_WEIGHT_RING)
    peer = pl.system.import_peer_buffer(name="w13_result", peer_func="_expert_w13_vector")
    pl.system.aic_initialize_pipe(v2c_consumer_buf=ring, dir_mask=2, slot_size=W13_SLOT, slot_num=4, id=0)
    pl.system.aic_initialize_pipe(peer, dir_mask=1, slot_size=W13_RESULT, slot_num=2, id=1)
    pl.system.set_intra_block(CUBE_READY, pipe=pl.PipeType.MTE1, core_type=pl.KernelType.AIC)
    pl.system.set_intra_block(CUBE_READY + 16, pipe=pl.PipeType.MTE1, core_type=pl.KernelType.AIC)
    a = pl.load(x, [0, 0], [T_PAD, D], target_memory=pl.Mem.Mat)
    zz = pl.tensor.view(sx, [T_PAD, D // MX_GROUP], layout=pl.MX_A_ZZ)
    sa = pl.load(zz, [0, 0], [T_PAD, D // MX_GROUP], target_memory=pl.Mem.Mat)
    used = pl.read(count, [0])
    for job in pl.range(pl.tile.get_block_idx(), used * ROUTED_W13_PANELS, pl.tile.get_block_num()):
        slot = job // ROUTED_W13_PANELS
        panel = job % ROUTED_W13_PANELS
        expert = pl.cast(pl.read(ids, [0, slot]), pl.INDEX)
        sb = _scale_panel(s13, expert, panel * ROUTED_W13_N_TILE, D // MX_GROUP, ROUTED_W13_N_TILE)
        acc = pl.tile.create([T_PAD, ROUTED_W13_N_TILE], dtype=pl.FP32, target_memory=pl.Mem.Acc)
        for k in pl.range(0, D, ROUTED_W13_K_TILE):
            b = pl.system.tpop_from_aiv(shape=[ROUTED_W13_K_TILE, ROUTED_W13_N_TILE], dtype=pl.FP8E4M3FN, split=1, id=0)
            left = pl.tile.extract(a, 0, k, [T_PAD, ROUTED_W13_K_TILE], target_memory=pl.Mem.Left)
            left_s = pl.tile.extract(sa, 0, k // MX_GROUP, [T_PAD, ROUTED_W13_K_TILE // MX_GROUP], target_memory=pl.Mem.LeftScale)
            right = pl.tile.move(b, target_memory=pl.Mem.Right)
            right_s = pl.tile.extract(sb, k // MX_GROUP, 0, [ROUTED_W13_K_TILE // MX_GROUP, ROUTED_W13_N_TILE], target_memory=pl.Mem.RightScale)
            if k == 0:
                acc = pl.matmul_mx(left, left_s, right, right_s)
            else:
                acc = pl.matmul_mx_acc(acc, left, left_s, right, right_s)
            pl.system.tfree_to_aiv(b, id=0)
        pl.system.tpush_to_aiv(acc, split=0, id=1)
    return payload, backing


@pl.jit.incore(level=pl.Level.AIV)
def _expert_w13_vector(
    x: pl.Tensor, sx: pl.Tensor, w13: pl.Tensor, s13: pl.Tensor, ids: pl.Tensor, count: pl.Tensor,
    payload: pl.Out[pl.Tensor], backing: pl.Out[pl.Tensor],
):
    pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
    peer = pl.system.import_peer_buffer(name="w13_weights", peer_func="_expert_w13_cube")
    ring = pl.system.reserve_buffer(name="w13_result", size=W13_RESULT_RING)
    pl.system.aiv_initialize_pipe(v2c_consumer_buf=peer, dir_mask=2, slot_size=W13_SLOT, slot_num=4, id=0)
    pl.system.aiv_initialize_pipe(ring, dir_mask=1, slot_size=W13_RESULT, slot_num=2, id=1)
    pl.system.wait_intra_block(CUBE_READY, pipe=pl.PipeType.MTE3, core_type=pl.KernelType.AIV)
    lane = pl.tile.get_subblock_idx()
    flat = pl.tensor.view(w13, [w13.shape[0] * ROUTED_W13_PANELS * D, ROUTED_W13_N_TILE // 2], layout=pl.ND)
    used = pl.read(count, [0])
    for job in pl.range(pl.tile.get_block_idx(), used * ROUTED_W13_PANELS, pl.tile.get_block_num()):
        slot = job // ROUTED_W13_PANELS
        panel = job % ROUTED_W13_PANELS
        expert = pl.cast(pl.read(ids, [0, slot]), pl.INDEX)
        start = (expert * ROUTED_W13_PANELS + panel) * D + lane * (D // 2)
        burst0 = pl.load(flat, [start, 0], [ROUTED_W13_K_TILE, ROUTED_W13_N_TILE // 2], cache=pl.CachePolicy.NOT_ALLOC_KEEP)
        burst1 = pl.load(flat, [start + ROUTED_W13_K_TILE, 0], [ROUTED_W13_K_TILE, ROUTED_W13_N_TILE // 2], cache=pl.CachePolicy.NOT_ALLOC_KEEP)
        for i in pl.unroll(D // ROUTED_W13_K_TILE):
            if (i // 2) % 2 == 0:
                raw = pl.tile.slice(burst0, [ROUTED_W13_K_TILE // 2, ROUTED_W13_N_TILE // 2], [(i % 2) * (ROUTED_W13_K_TILE // 2), 0])
            else:
                raw = pl.tile.slice(burst1, [ROUTED_W13_K_TILE // 2, ROUTED_W13_N_TILE // 2], [(i % 2) * (ROUTED_W13_K_TILE // 2), 0])
            fp4 = pl.reinterpret_view(raw, pl.FP4E2M1X2)
            nz: pl.Tile[
                [ROUTED_W13_K_TILE // 2, ROUTED_W13_N_TILE], pl.FP8E4M3FN, pl.MemRef("w13_nz", slots=2)[i % 2], pl.Mem.Vec,
                pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                            fractal=512, compact=pl.CompactMode.row_plus_one),
            ] = pl.cast(fp4, pl.FP8E4M3FN, layout=pl.NZ)
            if i % 2 == 1 and i + 3 < D // ROUTED_W13_K_TILE:
                next_row = start + ((i + 3) // 2) * ROUTED_W13_K_TILE
                if (i // 2) % 2 == 0:
                    burst0 = pl.load(flat, [next_row, 0], [ROUTED_W13_K_TILE, ROUTED_W13_N_TILE // 2], cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                else:
                    burst1 = pl.load(flat, [next_row, 0], [ROUTED_W13_K_TILE, ROUTED_W13_N_TILE // 2], cache=pl.CachePolicy.NOT_ALLOC_KEEP)
            pl.system.tpush_to_aic(nz, split=1, id=0)
        if lane == 0:
            pair = pl.system.tpop_from_aic(shape=[T_PAD, ROUTED_W13_N_TILE], dtype=pl.FP32, split=0, id=1)
            rounded = pl.cast(pair, pl.BF16, mode="rint")
            pl.system.tfree_to_aic(pair, id=1)
            # Each row holds one vector of gates and one vector of up values.
            values = pl.reshape(rounded, [T_PAD * ROUTED_W13_N_TILE])
            result = pl.create_tile([T_PAD * ROUTED_INTER_TILE], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            with pl.reg_scope():
                full = pl.reg.full_mask(lanes=64)
                upper = pl.reg.broadcast(LIMIT, lanes=64, dtype=pl.FP32)
                lower = pl.reg.broadcast(-LIMIT, lanes=64, dtype=pl.FP32)
                one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
                for row in pl.hardware_loop(T_PAD):
                    off = row * ROUTED_W13_N_TILE
                    g = pl.reg.convert(pl.reg.load(values, off, lanes=64), dtype=pl.FP32)
                    u = pl.reg.convert(pl.reg.load(values, off + ROUTED_INTER_TILE, lanes=64), dtype=pl.FP32)
                    g = pl.reg.minimum(g, upper, full)
                    u = pl.reg.maximum(pl.reg.minimum(u, upper, full), lower, full)
                    denominator = pl.reg.add(pl.reg.exp(pl.reg.muls(g, -1.0, full), full), one, full)
                    sigmoid = pl.reg.div(one, denominator, full)
                    value = pl.reg.mul(pl.reg.mul(g, sigmoid, full), u, full)
                    _out = pl.reg.store(result, row * ROUTED_INTER_TILE, value, full)
            hidden = pl.reshape(result, [T_PAD, ROUTED_INTER_TILE])
            data, scale = pl.quant_mx(hidden, group_axis=1, quant_scale_alg="ocp")
            col = panel * ROUTED_INTER_TILE
            payload = pl.store(data, [slot * T_PAD, col], payload)
            backing = pl.store(pl.reshape(scale, [1, 32]), [slot, col // 2], backing)
    return payload, backing


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def expert_w13_swiglu(
    x: pl.Tensor, sx: pl.Tensor, w13: pl.Tensor, s13: pl.Tensor, ids: pl.Tensor, count: pl.Tensor,
    payload: pl.Out[pl.Tensor], backing: pl.Out[pl.Tensor],
):
    payload, backing = _expert_w13_cube(x, sx, w13, s13, ids, count, payload, backing)
    payload, backing = _expert_w13_vector(x, sx, w13, s13, ids, count, payload, backing)
    return payload, backing


@pl.jit.incore(level=pl.Level.AIC)
def _expert_w2_cube(
    payload: pl.Tensor, sx: pl.Tensor, w2: pl.Tensor, s2: pl.Tensor, ids: pl.Tensor, count: pl.Tensor,
    coeff: pl.Tensor, shared_x: pl.Tensor, shared_sx: pl.Tensor,
    shared_w: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ], shared_sw: pl.Tensor, partial: pl.Out[pl.Tensor],
):
    pl.func_attr({"split_aiv": True})
    ring = pl.system.reserve_buffer(name="w2_weights", size=W2_WEIGHT_RING)
    peer = pl.system.import_peer_buffer(name="w2_result", peer_func="_expert_w2_vector")
    pl.system.aic_initialize_pipe(v2c_consumer_buf=ring, dir_mask=2, slot_size=W2_SLOT, slot_num=3, id=0)
    pl.system.aic_initialize_pipe(peer, dir_mask=1, slot_size=W2_RESULT, slot_num=2, id=1)
    pl.system.set_intra_block(CUBE_READY, pipe=pl.PipeType.MTE1, core_type=pl.KernelType.AIC)
    pl.system.set_intra_block(CUBE_READY + 16, pipe=pl.PipeType.MTE1, core_type=pl.KernelType.AIC)
    for panel in pl.range(pl.tile.get_block_idx(), ROUTED_W2_PANELS, pl.tile.get_block_num()):
        col = panel * ROUTED_W2_N_TILE
        shared = mx_projection_tile(shared_x, shared_sx, shared_w, shared_sw, 0, 0, col, SHARED_W2_K, 64, ROUTED_W2_N_TILE,
                                    banks=1, batched_nz=False, scale_slot=0)
        pl.system.tpush_to_aiv(shared, split=1, id=1)
        zz = pl.tensor.view(sx, [sx.shape[0] * T_PAD, W2_K // MX_GROUP], layout=pl.MX_A_ZZ)
        used = pl.read(count, [0])
        for slot in pl.range(used):
            expert = pl.cast(pl.read(ids, [0, slot]), pl.INDEX)
            a = pl.load(payload, [slot * T_PAD, 0], [T_PAD, W2_K], target_memory=pl.Mem.Mat)
            sa = pl.load(zz, [slot * T_PAD, 0], [T_PAD, W2_K // MX_GROUP], target_memory=pl.Mem.Mat)
            sb = _scale_panel(s2, expert, col, W2_K // MX_GROUP, ROUTED_W2_N_TILE)
            acc = pl.tile.create([T_PAD, ROUTED_W2_N_TILE], dtype=pl.FP32, target_memory=pl.Mem.Acc)
            for packet in pl.unroll(0, W2_K, W2_PACKET_K_TILE):
                b = pl.system.tpop_from_aiv(shape=[W2_PACKET_K_TILE, ROUTED_W2_N_TILE], dtype=pl.FP8E4M3FN, split=1, id=0)
                for k in pl.unroll(0, W2_PACKET_K_TILE // 128 * 128, 128):
                    acc = _w2_mx_step(a, sa, b, sb, acc, packet + k, k, 128)
                if W2_PACKET_K_TILE % 128 != 0:
                    tail = W2_PACKET_K_TILE - 64
                    acc = _w2_mx_step(a, sa, b, sb, acc, packet + tail, tail, 64)
                pl.system.tfree_to_aiv(b, id=0)
            pl.system.tpush_to_aiv(acc, split=1, id=1)
    return partial


@pl.jit.inline(auto_scope=False)
def _push_w2(w2: pl.Tensor, ids: pl.Tensor, slot: pl.Scalar[pl.INDEX],
             panel: pl.Scalar[pl.INDEX], lane: pl.Scalar[pl.INDEX]):
    expert = pl.cast(pl.read(ids, [0, slot]), pl.INDEX)
    flat = pl.tensor.view(w2, [w2.shape[0] * ROUTED_W2_PANELS * W2_K, ROUTED_W2_N_TILE // 2], layout=pl.ND)
    row = (expert * ROUTED_W2_PANELS + panel) * W2_K + lane * (W2_PACKET_K_TILE // 2)
    for packet in pl.unroll(0, W2_K, W2_PACKET_K_TILE):
        raw = pl.load(flat, [row + packet, 0], [W2_PACKET_K_TILE // 2, ROUTED_W2_N_TILE // 2], cache=pl.CachePolicy.NOT_ALLOC_KEEP)
        fp4 = pl.reinterpret_view(raw, pl.FP4E2M1X2)
        nz: pl.Tile[
            [W2_PACKET_K_TILE // 2, ROUTED_W2_N_TILE], pl.FP8E4M3FN, pl.MemRef("w2_nz"), pl.Mem.Vec,
            pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                        fractal=512, compact=pl.CompactMode.row_plus_one),
        ] = pl.cast(fp4, pl.FP8E4M3FN, layout=pl.NZ)
        pl.system.tpush_to_aic(nz, split=1, id=0)


@pl.jit.incore(level=pl.Level.AIV)
def _expert_w2_vector(
    payload: pl.Tensor, sx: pl.Tensor, w2: pl.Tensor, s2: pl.Tensor, ids: pl.Tensor, count: pl.Tensor,
    coeff: pl.Tensor, shared_x: pl.Tensor, shared_sx: pl.Tensor,
    shared_w: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ], shared_sw: pl.Tensor, partial: pl.Out[pl.Tensor],
):
    pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
    peer = pl.system.import_peer_buffer(name="w2_weights", peer_func="_expert_w2_cube")
    ring = pl.system.reserve_buffer(name="w2_result", size=W2_RESULT_RING)
    pl.system.aiv_initialize_pipe(v2c_consumer_buf=peer, dir_mask=2, slot_size=W2_SLOT, slot_num=3, id=0)
    pl.system.aiv_initialize_pipe(ring, dir_mask=1, slot_size=W2_RESULT, slot_num=2, id=1)
    pl.system.wait_intra_block(CUBE_READY, pipe=pl.PipeType.MTE3, core_type=pl.KernelType.AIV)
    lane = pl.tile.get_subblock_idx()
    row = lane * (T_PAD // 2)
    used = pl.read(count, [0])
    for panel in pl.range(pl.tile.get_block_idx(), ROUTED_W2_PANELS, pl.tile.get_block_num()):
        if used > 0:
            _push_w2(w2, ids, 0, panel, lane)
        if W2_LOOKAHEAD == 2 and used > 1:
            _push_w2(w2, ids, 1, panel, lane)
        shared = pl.system.tpop_from_aic(shape=[T_PAD // 2, ROUTED_W2_N_TILE], dtype=pl.FP32, split=1, id=1)
        total = pl.tile.move(shared, target_memory=pl.Mem.Vec)
        pl.system.tfree_to_aic(shared, id=1)
        for slot in pl.range(used):
            if slot + W2_LOOKAHEAD < used:
                _push_w2(w2, ids, slot + W2_LOOKAHEAD, panel, lane)
            factors = pl.load(coeff, [slot, row], [1, T_PAD // 2])
            factors = pl.reshape(factors, [T_PAD // 2, 1])
            acc = pl.system.tpop_from_aic(shape=[T_PAD // 2, ROUTED_W2_N_TILE], dtype=pl.FP32, split=1, id=1)
            weighted = pl.row_expand_mul(acc, factors)
            pl.system.tfree_to_aic(acc, id=1)
            total = pl.add(total, weighted)
        partial = pl.store(pl.cast(total, pl.BF16, mode="rint"), [row, panel * ROUTED_W2_N_TILE], partial)
    return partial


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def expert_w2_combine(
    payload: pl.Tensor, sx: pl.Tensor, w2: pl.Tensor, s2: pl.Tensor, ids: pl.Tensor, count: pl.Tensor,
    coeff: pl.Tensor, shared_x: pl.Tensor, shared_sx: pl.Tensor,
    shared_w: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ], shared_sw: pl.Tensor, partial: pl.Out[pl.Tensor],
):
    partial = _expert_w2_cube(payload, sx, w2, s2, ids, count, coeff, shared_x, shared_sx, shared_w, shared_sw, partial)
    partial = _expert_w2_vector(payload, sx, w2, s2, ids, count, coeff, shared_x, shared_sx, shared_w, shared_sw, partial)
    return partial
