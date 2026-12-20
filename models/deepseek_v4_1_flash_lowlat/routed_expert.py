# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Dual-AIV MXFP4 routed expert projections and MXFP8 activation epilogues."""

from pathlib import Path

import pypto.language as pl
from pypto.runtime import pto_isa_include_dir

from .config import (
    D, DSPARK_INCLUDE_DIR, DSPARK_SPEC_TOKENS, FLASH, MX_GROUP, ROUTED_INTER_TILE, ROUTED_W13_K_TILE,
    ROUTED_W13_N_TILE, ROUTED_W13_PANELS, ROUTED_W2_N_TILE, ROUTED_W2_PANELS, T_PAD, W2_K,
)

W13_K = ROUTED_W13_K_TILE
W13_N = ROUTED_W13_N_TILE
W13_SLOT = W13_K * W13_N
W13_RESULT = T_PAD * W13_N * 4
W2_N = ROUTED_W2_N_TILE
W2_PACKET = W2_K if W2_K == 320 else 192
W2_SLOT = W2_PACKET * W2_N
W2_RESULT = T_PAD * W2_N * 4
# A single-packet expert can use the second weight slot before the shared result arrives.
W2_LOOKAHEAD = 2 if W2_PACKET == W2_K else 1
W13_SLOTS = 4
W13_WEIGHT_RING = W13_SLOTS * W13_SLOT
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
    w: pl.Tile[[W2_PACKET, W2_N], pl.FP8E4M3FN, pl.Mem.Mat],
    sw: pl.Tile[[W2_K // MX_GROUP, W2_N], pl.FP8E8M0, pl.Mem.Mat],
    acc: pl.Tile[[T_PAD, W2_N], pl.FP32, pl.Mem.Acc],
    k: pl.Scalar[pl.INDEX], wk: pl.Scalar[pl.INDEX], size: pl.constexpr,
):
    a = pl.tile.extract(x, 0, k, [T_PAD, size], target_memory=pl.Mem.Left)
    sa = pl.tile.extract(sx, 0, k // MX_GROUP, [T_PAD, size // MX_GROUP], target_memory=pl.Mem.LeftScale)
    b = pl.tile.extract(w, wk, 0, [size, W2_N], target_memory=pl.Mem.Right)
    sb = pl.tile.extract(sw, k // MX_GROUP, 0, [size // MX_GROUP, W2_N], target_memory=pl.Mem.RightScale)
    if k == 0:
        acc = pl.matmul_mx(a, sa, b, sb)
    else:
        acc = pl.matmul_mx_acc(acc, a, sa, b, sb)
    return acc


@pl.jit.inline(auto_scope=False)
def _w2_operands(
    payload: pl.Tensor, backing: pl.Tensor, s2: pl.Tensor, ids: pl.Tensor,
    slot: pl.Scalar[pl.INDEX], col: pl.Scalar[pl.INDEX],
):
    row = pl.max(0, slot) * T_PAD
    expert = pl.cast(pl.read(ids, [0, slot]), pl.INDEX)
    a = pl.load(payload, [row, 0], [T_PAD, W2_K], target_memory=pl.Mem.Mat)
    scales = pl.tensor.view(backing, [backing.shape[0] * T_PAD, W2_K // MX_GROUP], layout=pl.MX_A_ZZ)
    sa = pl.load(scales, [row, 0], [T_PAD, W2_K // MX_GROUP], target_memory=pl.Mem.Mat)
    sb = _scale_panel(s2, expert, col, W2_K // MX_GROUP, W2_N)
    return a, sa, sb


@pl.jit.inline(auto_scope=False)
def _w2_project_slot(
    a: pl.Tile[[T_PAD, W2_K], pl.FP8E4M3FN, pl.Mem.Mat],
    sa: pl.Tile[[T_PAD, W2_K // MX_GROUP], pl.FP8E8M0, pl.Mem.Mat],
    sb: pl.Tile[[W2_K // MX_GROUP, W2_N], pl.FP8E8M0, pl.Mem.Mat],
    bank: pl.constexpr,
):
    b = pl.system.tpop_from_aiv(shape=[W2_PACKET, W2_N], dtype=pl.FP8E4M3FN, split=1, id=2)
    a0 = pl.tile.extract(a, 0, 0, [T_PAD, 128], target_memory=pl.Mem.Left)
    sa0 = pl.tile.extract(sa, 0, 0, [T_PAD, 128 // MX_GROUP], target_memory=pl.Mem.LeftScale)
    b0 = pl.tile.extract(b, 0, 0, [128, W2_N], target_memory=pl.Mem.Right)
    sb0 = pl.tile.extract(sb, 0, 0, [128 // MX_GROUP, W2_N], target_memory=pl.Mem.RightScale)
    acc: pl.Tile[[T_PAD, W2_N], pl.FP32, pl.MemRef("w2_acc", slots=2)[bank], pl.Mem.Acc] = pl.matmul_mx(
        a0, sa0, b0, sb0,
    )
    acc = _w2_mx_step(a, sa, b, sb, acc, 128, 128, W2_PACKET - 128)
    pl.system.tfree_to_aiv(b, id=2)
    pl.system.tpush_to_aiv(acc, split=1, id=3)


@pl.jit.inline(auto_scope=False)
def _w13_start(ids: pl.Tensor, job: pl.Scalar[pl.INDEX], lane: pl.Scalar[pl.INDEX]):
    expert = pl.cast(pl.read(ids, [0, job // ROUTED_W13_PANELS]), pl.INDEX)
    panel = expert * ROUTED_W13_PANELS + job % ROUTED_W13_PANELS
    return panel * D + lane * (D // 2)


@pl.jit.inline(auto_scope=False)
def _finish_w13(job: pl.Scalar[pl.INDEX], payload: pl.Tensor, backing: pl.Tensor):
    slot = job // ROUTED_W13_PANELS
    panel = job % ROUTED_W13_PANELS
    pair = pl.system.tpop_from_aic(shape=[T_PAD, W13_N], dtype=pl.FP32, split=0, id=1)
    rounded = pl.cast(pair, pl.BF16, mode="rint")
    pl.system.tfree_to_aic(pair, id=1)
    # Each row holds one vector of gates and one vector of up values.
    values = pl.reshape(rounded, [T_PAD * W13_N])
    result = pl.create_tile([T_PAD * ROUTED_INTER_TILE], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=64)
        upper = pl.reg.broadcast(LIMIT, lanes=64, dtype=pl.FP32)
        lower = pl.reg.broadcast(-LIMIT, lanes=64, dtype=pl.FP32)
        one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
        for row in pl.hardware_loop(T_PAD):
            off = row * W13_N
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


@pl.jit.inline(auto_scope=False)
def _push_w2(w2: pl.Tensor, ids: pl.Tensor, slot: pl.Scalar[pl.INDEX],
             panel: pl.Scalar[pl.INDEX], lane: pl.Scalar[pl.INDEX]):
    expert = pl.cast(pl.read(ids, [0, slot]), pl.INDEX)
    flat = pl.tensor.view(w2, [w2.shape[0] * ROUTED_W2_PANELS * W2_K, W2_N // 2], layout=pl.ND)
    row = (expert * ROUTED_W2_PANELS + panel) * W2_K + lane * (W2_PACKET // 2)
    for packet in pl.unroll(0, W2_K, W2_PACKET):
        raw = pl.load(flat, [row + packet, 0], [W2_PACKET // 2, W2_N // 2], cache=pl.CachePolicy.NOT_ALLOC_KEEP)
        fp4 = pl.reinterpret_view(raw, pl.FP4E2M1X2)
        nz: pl.Tile[
            [W2_PACKET // 2, W2_N], pl.FP8E4M3FN, pl.MemRef("w2_nz"), pl.Mem.Vec,
            pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                        fractal=512, compact=pl.CompactMode.row_plus_one),
        ] = pl.cast(fp4, pl.FP8E4M3FN, layout=pl.NZ)
        pl.system.tpush_to_aic(nz, split=1, id=2)


@pl.jit.inline(auto_scope=False)
def _expert_schedule(used: pl.Scalar[pl.INT32]):
    # W2 consumes only complete slots. Longer prefixes leave the spare
    # clusters more time to finish W13 before W2 reaches the tail.
    worker = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    spare = pl.max(0, workers - ROUTED_W2_PANELS)
    panels = used * ROUTED_W13_PANELS
    tail = panels % workers
    prefix = panels
    # Budget one tail panel per spare cluster per full W13 wave, capped at three.
    tail_limit = spare * pl.min(3, panels // workers)
    # Keep the multi-packet path on a single barrier. Prefetching a whole
    # expert there can require more credits than the weight FIFO holds.
    if W2_PACKET == W2_K and tail > 0 and tail <= tail_limit:
        prefix = panels - tail
    ready_slots = prefix // ROUTED_W13_PANELS
    phases = 1
    if worker >= ROUTED_W2_PANELS and prefix < panels:
        phases = 2
    return worker, workers, panels, prefix, ready_slots, phases


@pl.jit.inline(auto_scope=False)
def _w13_range(
    worker: pl.Scalar[pl.INDEX], workers: pl.Scalar[pl.INDEX], prefix: pl.Scalar[pl.INDEX],
    panels: pl.Scalar[pl.INDEX], phase: pl.Scalar[pl.INDEX],
):
    block = worker
    stride = workers
    jobs = prefix
    if phase == 1:
        block = prefix + worker - ROUTED_W2_PANELS
        stride = pl.max(1, workers - ROUTED_W2_PANELS)
        jobs = panels
    return block, jobs, stride


@pl.jit.inline(auto_scope=False)
def _publish_expert_tiles():
    # Every cluster joins the first barrier. When the tail runs, producers
    # join a second time after W13 and consumers just before the first incomplete slot.
    pl.system.cacheinvalid()
    pl.system.fence()
    pl.system.syncall(core_type=pl.KernelType.MIX)
    pl.system.cacheinvalid()


@pl.jit.incore(level=pl.Level.AIC)
def _mega_moe_cube(
    x: pl.Tensor, sx: pl.Tensor, w13: pl.Tensor, s13: pl.Tensor, w2: pl.Tensor, s2: pl.Tensor,
    ids: pl.Tensor, count: pl.Tensor, coeff: pl.Tensor, shared_x: pl.Tensor, shared_sx: pl.Tensor,
    shared_w: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ], shared_sw: pl.Tensor,
    payload: pl.Out[pl.Tensor], backing: pl.Out[pl.Tensor], partial: pl.Out[pl.Tensor],
):
    pl.func_attr({"split_aiv": True})
    w13_ring = pl.system.reserve_buffer(name="w13_weights", size=W13_WEIGHT_RING)
    w13_peer = pl.system.import_peer_buffer(name="w13_result", peer_func="_mega_moe_vector")
    pl.system.aic_initialize_pipe(v2c_consumer_buf=w13_ring, dir_mask=2, slot_size=W13_SLOT, slot_num=W13_SLOTS, id=0)
    pl.system.aic_initialize_pipe(w13_peer, dir_mask=1, slot_size=W13_RESULT, slot_num=2, id=1)
    w2_ring = pl.system.reserve_buffer(name="w2_weights", size=W2_WEIGHT_RING)
    w2_peer = pl.system.import_peer_buffer(name="w2_result", peer_func="_mega_moe_vector")
    pl.system.aic_initialize_pipe(v2c_consumer_buf=w2_ring, dir_mask=2, slot_size=W2_SLOT, slot_num=3, id=2)
    pl.system.aic_initialize_pipe(w2_peer, dir_mask=1, slot_size=W2_RESULT, slot_num=2, id=3)
    pl.system.set_intra_block(CUBE_READY, pipe=pl.PipeType.MTE1, core_type=pl.KernelType.AIC)
    pl.system.set_intra_block(CUBE_READY + 16, pipe=pl.PipeType.MTE1, core_type=pl.KernelType.AIC)
    w13_a = pl.load(x, [0, 0], [T_PAD, D], target_memory=pl.Mem.Mat)
    w13_zz = pl.tensor.view(sx, [T_PAD, D // MX_GROUP], layout=pl.MX_A_ZZ)
    w13_sa = pl.load(w13_zz, [0, 0], [T_PAD, D // MX_GROUP], target_memory=pl.Mem.Mat)
    used = pl.read(count, [0])
    worker, workers, panels, prefix, ready_slots, phases = _expert_schedule(used)
    for phase in pl.range(phases):
        block, jobs, stride = _w13_range(worker, workers, prefix, panels, phase)
        for job in pl.range(block, jobs, stride):
            w13_slot = job // ROUTED_W13_PANELS
            w13_panel = job % ROUTED_W13_PANELS
            w13_expert = pl.cast(pl.read(ids, [0, w13_slot]), pl.INDEX)
            w13_sb = _scale_panel(s13, w13_expert, w13_panel * W13_N, D // MX_GROUP, W13_N)
            w13_acc = pl.tile.create([T_PAD, W13_N], dtype=pl.FP32, target_memory=pl.Mem.Acc)
            for i in pl.unroll(D // W13_K):
                k = i * W13_K
                left = pl.tile.extract(
                    w13_a, 0, k, [T_PAD, W13_K], target_memory=pl.Mem.Left,
                )
                left_s = pl.tile.extract(
                    w13_sa, 0, k // MX_GROUP, [T_PAD, W13_K // MX_GROUP], target_memory=pl.Mem.LeftScale,
                )
                w13_b = pl.system.tpop_from_aiv(shape=[W13_K, W13_N], dtype=pl.FP8E4M3FN, split=1, id=0)
                right = pl.tile.move(w13_b, target_memory=pl.Mem.Right)
                right_s = pl.tile.extract(
                    w13_sb, k // MX_GROUP, 0, [W13_K // MX_GROUP, W13_N], target_memory=pl.Mem.RightScale,
                )
                pl.system.tfree_to_aiv(w13_b, id=0)
                if k == 0:
                    w13_acc = pl.matmul_mx(left, left_s, right, right_s)
                else:
                    w13_acc = pl.matmul_mx_acc(w13_acc, left, left_s, right, right_s)
            pl.system.tpush_to_aiv(w13_acc, split=0, id=1)
        _publish_expert_tiles()
    for panel in pl.range(worker, ROUTED_W2_PANELS, workers):
        col = panel * W2_N
        # Keep the shared activation and scales resident across all K packets of this output panel.
        shared_zz = pl.tensor.view(shared_sx, [T_PAD, W2_K // MX_GROUP], layout=pl.MX_A_ZZ)
        shared_nn = pl.tensor.view(shared_sw, [W2_K // MX_GROUP, D], layout=pl.MX_B_NN)
        shared_a = pl.load(shared_x, [0, 0], [T_PAD, W2_K], target_memory=pl.Mem.Mat)
        shared_sa = pl.load(shared_zz, [0, 0], [T_PAD, W2_K // MX_GROUP], target_memory=pl.Mem.Mat)
        shared_sb = pl.load(shared_nn, [0, col], [W2_K // MX_GROUP, W2_N], target_memory=pl.Mem.Mat)
        shared = pl.tile.create([T_PAD, W2_N], dtype=pl.FP32, target_memory=pl.Mem.Acc)
        for packet in pl.unroll(0, W2_K, W2_PACKET):
            shared_b = pl.load(shared_w, [packet, col], [W2_PACKET, W2_N], target_memory=pl.Mem.Mat,
                               cache=pl.CachePolicy.NOT_ALLOC_KEEP)
            shared = _w2_mx_step(shared_a, shared_sa, shared_b, shared_sb, shared, packet, 0, 128)
            shared = _w2_mx_step(shared_a, shared_sa, shared_b, shared_sb, shared, packet + 128, 128, W2_PACKET - 128)
        pl.system.tpush_to_aiv(shared, split=1, id=3)
        if W2_PACKET == W2_K:
            # Prefetch within each published range. The first incomplete W13 slot
            # still waits for the MIX barrier before issuing any activation load.
            for phase in pl.range(2):
                start = pl.cast(0, pl.INDEX)
                stop = ready_slots
                if phase == 1:
                    start = ready_slots
                    stop = pl.cast(used, pl.INDEX)
                    if start < stop:
                        _publish_expert_tiles()
                if start < stop:
                    a_even, sa_even, sb_even = _w2_operands(payload, backing, s2, ids, start, col)
                    paired = start + (stop - start) // 2 * 2
                    for slot in pl.range(start, paired, 2):
                        a_odd, sa_odd, sb_odd = _w2_operands(payload, backing, s2, ids, slot + 1, col)
                        _w2_project_slot(a_even, sa_even, sb_even, 0)
                        if slot + 2 < stop:
                            a_even, sa_even, sb_even = _w2_operands(payload, backing, s2, ids, slot + 2, col)
                        _w2_project_slot(a_odd, sa_odd, sb_odd, 1)
                    if paired < stop:
                        _w2_project_slot(a_even, sa_even, sb_even, 0)
        else:
            zz = pl.tensor.view(backing, [backing.shape[0] * T_PAD, W2_K // MX_GROUP], layout=pl.MX_A_ZZ)
            for slot in pl.range(used):
                if slot == ready_slots:
                    _publish_expert_tiles()
                expert = pl.cast(pl.read(ids, [0, slot]), pl.INDEX)
                a = pl.load(payload, [slot * T_PAD, 0], [T_PAD, W2_K], target_memory=pl.Mem.Mat)
                sa = pl.load(zz, [slot * T_PAD, 0], [T_PAD, W2_K // MX_GROUP], target_memory=pl.Mem.Mat)
                sb = _scale_panel(s2, expert, col, W2_K // MX_GROUP, W2_N)
                acc = pl.tile.create([T_PAD, W2_N], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                for packet in pl.unroll(0, W2_K, W2_PACKET):
                    b = pl.system.tpop_from_aiv(shape=[W2_PACKET, W2_N], dtype=pl.FP8E4M3FN, split=1, id=2)
                    # Split each K320 or K192 packet into two MX operations at the K128 boundary.
                    acc = _w2_mx_step(a, sa, b, sb, acc, packet, 0, 128)
                    acc = _w2_mx_step(a, sa, b, sb, acc, packet + 128, 128, W2_PACKET - 128)
                    pl.system.tfree_to_aiv(b, id=2)
                pl.system.tpush_to_aiv(acc, split=1, id=3)
    return payload, backing, partial


@pl.jit.incore(level=pl.Level.AIV)
def _mega_moe_vector(
    x: pl.Tensor, sx: pl.Tensor, w13: pl.Tensor, s13: pl.Tensor, w2: pl.Tensor, s2: pl.Tensor,
    ids: pl.Tensor, count: pl.Tensor, coeff: pl.Tensor, shared_x: pl.Tensor, shared_sx: pl.Tensor,
    shared_w: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ], shared_sw: pl.Tensor,
    payload: pl.Out[pl.Tensor], backing: pl.Out[pl.Tensor], partial: pl.Out[pl.Tensor],
):
    pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
    w13_peer = pl.system.import_peer_buffer(name="w13_weights", peer_func="_mega_moe_cube")
    w13_ring = pl.system.reserve_buffer(name="w13_result", size=W13_RESULT_RING)
    pl.system.aiv_initialize_pipe(v2c_consumer_buf=w13_peer, dir_mask=2, slot_size=W13_SLOT, slot_num=W13_SLOTS, id=0)
    pl.system.aiv_initialize_pipe(w13_ring, dir_mask=1, slot_size=W13_RESULT, slot_num=2, id=1)
    w2_peer = pl.system.import_peer_buffer(name="w2_weights", peer_func="_mega_moe_cube")
    w2_ring = pl.system.reserve_buffer(name="w2_result", size=W2_RESULT_RING)
    pl.system.aiv_initialize_pipe(v2c_consumer_buf=w2_peer, dir_mask=2, slot_size=W2_SLOT, slot_num=3, id=2)
    pl.system.aiv_initialize_pipe(w2_ring, dir_mask=1, slot_size=W2_RESULT, slot_num=2, id=3)
    pl.system.wait_intra_block(CUBE_READY, pipe=pl.PipeType.MTE3, core_type=pl.KernelType.AIV)
    lane = pl.tile.get_subblock_idx()
    flat = pl.tensor.view(w13, [w13.shape[0] * ROUTED_W13_PANELS * D, W13_N // 2], layout=pl.ND)
    used = pl.read(count, [0])
    worker, workers, panels, prefix, ready_slots, phases = _expert_schedule(used)
    for phase in pl.range(phases):
        block, jobs, stride = _w13_range(worker, workers, prefix, panels, phase)
        if block < jobs:
            start = _w13_start(ids, block, lane)
            burst0 = pl.load(flat, [start, 0], [W13_K, W13_N // 2], cache=pl.CachePolicy.NOT_ALLOC_KEEP)
            burst1 = pl.load(flat, [start + W13_K, 0], [W13_K, W13_N // 2], cache=pl.CachePolicy.NOT_ALLOC_KEEP)
            for job in pl.range(block, jobs, stride):
                for i in pl.unroll(D // W13_K):
                    if (i // 2) % 2 == 0:
                        raw = pl.tile.slice(burst0, [W13_K // 2, W13_N // 2], [(i % 2) * (W13_K // 2), 0])
                    else:
                        raw = pl.tile.slice(burst1, [W13_K // 2, W13_N // 2], [(i % 2) * (W13_K // 2), 0])
                    fp4 = pl.reinterpret_view(raw, pl.FP4E2M1X2)
                    nz: pl.Tile[
                        [W13_K // 2, W13_N], pl.FP8E4M3FN, pl.MemRef("w13_nz", slots=2)[i % 2], pl.Mem.Vec,
                        pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                                    fractal=512, compact=pl.CompactMode.row_plus_one),
                    ] = pl.cast(fp4, pl.FP8E4M3FN, layout=pl.NZ)
                    if i % 2 == 1 and i + 3 < D // W13_K:
                        next_row = start + ((i + 3) // 2) * W13_K
                        if (i // 2) % 2 == 0:
                            burst0 = pl.load(flat, [next_row, 0], [W13_K, W13_N // 2], cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                        else:
                            burst1 = pl.load(flat, [next_row, 0], [W13_K, W13_N // 2], cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    # The last two bursts free their slots in order. Refill them for the next panel.
                    if i == D // W13_K - 3 and job + stride < jobs:
                        start = _w13_start(ids, job + stride, lane)
                        burst0 = pl.load(flat, [start, 0], [W13_K, W13_N // 2], cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    if i == D // W13_K - 1 and job + stride < jobs:
                        burst1 = pl.load(flat, [start + W13_K, 0], [W13_K, W13_N // 2], cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    pl.system.tpush_to_aic(nz, split=1, id=0)
                    # Fill the weight FIFO for this panel before draining the previous panel on lane 0.
                    if i == W13_SLOTS - 1 and lane == 0 and job >= block + stride:
                        previous = job - stride
                        payload, backing = _finish_w13(previous, payload, backing)
                # Flush the last panel assigned to this cluster, including single-panel jobs.
                if lane == 0 and job + stride >= jobs:
                    payload, backing = _finish_w13(job, payload, backing)
        _publish_expert_tiles()
    row = lane * (T_PAD // 2)
    for panel in pl.range(worker, ROUTED_W2_PANELS, workers):
        if used > 0:
            _push_w2(w2, ids, 0, panel, lane)
        if W2_LOOKAHEAD == 2 and used > 1:
            _push_w2(w2, ids, 1, panel, lane)
        shared = pl.system.tpop_from_aic(shape=[T_PAD // 2, W2_N], dtype=pl.FP32, split=1, id=3)
        total = pl.tile.move(shared, target_memory=pl.Mem.Vec)
        pl.system.tfree_to_aic(shared, id=3)
        for slot in pl.range(used):
            if slot == ready_slots:
                _publish_expert_tiles()
            if slot + W2_LOOKAHEAD < used:
                _push_w2(w2, ids, slot + W2_LOOKAHEAD, panel, lane)
            factors = pl.load(coeff, [slot, row], [1, T_PAD // 2])
            factors = pl.reshape(factors, [T_PAD // 2, 1])
            acc = pl.system.tpop_from_aic(shape=[T_PAD // 2, W2_N], dtype=pl.FP32, split=1, id=3)
            weighted = pl.row_expand_mul(acc, factors)
            pl.system.tfree_to_aic(acc, id=3)
            total = pl.add(total, weighted)
        partial = pl.store(pl.cast(total, pl.BF16, mode="rint"), [row, panel * W2_N], partial)
    return payload, backing, partial


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def mega_moe(
    x: pl.Tensor, sx: pl.Tensor, w13: pl.Tensor, s13: pl.Tensor, w2: pl.Tensor, s2: pl.Tensor,
    ids: pl.Tensor, count: pl.Tensor, coeff: pl.Tensor, shared_x: pl.Tensor, shared_sx: pl.Tensor,
    shared_w: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ], shared_sw: pl.Tensor,
    payload: pl.Out[pl.Tensor], backing: pl.Out[pl.Tensor], partial: pl.Out[pl.Tensor],
):
    payload, backing, partial = _mega_moe_cube(
        x, sx, w13, s13, w2, s2, ids, count, coeff, shared_x, shared_sx, shared_w, shared_sw, payload, backing, partial,
    )
    payload, backing, partial = _mega_moe_vector(
        x, sx, w13, s13, w2, s2, ids, count, coeff, shared_x, shared_sx, shared_w, shared_sw, payload, backing, partial,
    )
    return payload, backing, partial


_NZ_SOURCE = Path(__file__).parent / "kernels" / "routed_nz.cpp"


@pl.jit.extern(core_type="mixed", aic_source=_NZ_SOURCE, aiv_source=_NZ_SOURCE,
               include_dirs=(pto_isa_include_dir(), DSPARK_INCLUDE_DIR), dual_aiv_dispatch=True)
def mega_moe_nz(
    x: pl.Tensor, sx: pl.Tensor, w13: pl.Tensor, s13: pl.Tensor, w2: pl.Tensor, s2: pl.Tensor,
    ids: pl.Tensor, count: pl.Tensor, coeff: pl.Tensor, shared_x: pl.Tensor, shared_sx: pl.Tensor,
    shared_w: pl.Tensor, shared_sw: pl.Tensor,
    payload: pl.Out[pl.Tensor], backing: pl.Out[pl.Tensor], partial: pl.Out[pl.Tensor],
):
    """Expand prepacked TP8 weights into FP8 RowPlusOne tiles in the mixed kernel."""
    ...


_MESH_MOE_SOURCE = Path(__file__).parent / "kernels" / "mega_mesh_moe_tp8.cpp"


@pl.jit.extern(core_type="mixed", aic_source=_MESH_MOE_SOURCE, aiv_source=_MESH_MOE_SOURCE,
               include_dirs=(pto_isa_include_dir(), DSPARK_INCLUDE_DIR), dual_aiv_dispatch=True)
def mega_mesh_moe_tp8(
    x_hc_in: pl.Tensor,
    attn_pre_mix: pl.Tensor,
    attn_post_mix: pl.Tensor,
    attn_residual_mix: pl.Tensor,
    norm: pl.Tensor,
    function: pl.Tensor,
    hc_scale: pl.Tensor,
    hc_base: pl.Tensor,
    gate_w: pl.Tensor,
    bias: pl.Tensor,
    w13: pl.Tensor,
    s13: pl.Tensor,
    w2: pl.Tensor,
    s2: pl.Tensor,
    shared_w1: pl.Tensor,
    shared_s1: pl.Tensor,
    shared_w2: pl.Tensor,
    shared_s2: pl.Tensor,
    shared_w3: pl.Tensor,
    shared_s3: pl.Tensor,
    mesh_window: pl.InOut[pl.Tensor],
    mesh_signal: pl.InOut[pl.Tensor],
    attention_hidden: pl.InOut[pl.Tensor],
    partial_bf16: pl.InOut[pl.Tensor],
    next_mix: pl.Out[pl.Tensor],
    moe_hc_mix: pl.Out[pl.Tensor],
    workspace: pl.Out[pl.Tensor],
    win_ctx: pl.Scalar[pl.INT64],
    sig_ctx: pl.Scalar[pl.INT64],
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    tokens: pl.Scalar[pl.INT32],
    slots: pl.Scalar[pl.INT32],
):
    """Reduce attention partials, update the HC streams and project the TP8 MoE partial."""
    ...


_DSPARK_MOE_SOURCE = Path(__file__).parent / "kernels" / "mega_dspark_moe_tp8.cpp"
DSPARK_MOE_WORKSPACE_BYTES = 563712 if DSPARK_SPEC_TOKENS == 5 else 606720


@pl.jit.extern(core_type="mixed", aic_source=_DSPARK_MOE_SOURCE, aiv_source=_DSPARK_MOE_SOURCE,
               include_dirs=(pto_isa_include_dir(), DSPARK_INCLUDE_DIR), dual_aiv_dispatch=True)
def mega_dspark_moe_tp8(
    x_hc_in: pl.Tensor,
    attn_pre_mix: pl.Tensor,
    attn_post_mix: pl.Tensor,
    attn_residual_mix: pl.Tensor,
    norm: pl.Tensor,
    function: pl.Tensor,
    hc_scale: pl.Tensor,
    hc_base: pl.Tensor,
    gate_w: pl.Tensor,
    bias: pl.Tensor,
    w13: pl.Tensor,
    s13: pl.Tensor,
    w2: pl.Tensor,
    s2: pl.Tensor,
    shared_w1: pl.Tensor,
    shared_s1: pl.Tensor,
    shared_w2: pl.Tensor,
    shared_s2: pl.Tensor,
    shared_w3: pl.Tensor,
    shared_s3: pl.Tensor,
    mesh_window: pl.InOut[pl.Tensor],
    mesh_signal: pl.InOut[pl.Tensor],
    attention_hidden: pl.InOut[pl.Tensor],
    partial_bf16: pl.InOut[pl.Tensor],
    next_mix: pl.Out[pl.Tensor],
    moe_hc_mix: pl.Out[pl.Tensor],
    workspace: pl.Out[pl.Tensor],
    win_ctx: pl.Scalar[pl.INT64],
    sig_ctx: pl.Scalar[pl.INT64],
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    tokens: pl.Scalar[pl.INT32],
    slots: pl.Scalar[pl.INT32],
):
    """Reduce DSpark attention partials, update the HC streams and project the Top3 MoE partial."""
    ...
