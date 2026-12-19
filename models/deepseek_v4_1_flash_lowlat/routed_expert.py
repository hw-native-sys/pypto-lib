# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Dual-AIV MXFP4 routed expert projections and MXFP8 activation epilogues."""

from __future__ import annotations

import pypto.language as pl
import pypto.language.distributed as pld

from .config import (
    D, FLASH, HAS_BIND_RESERVED_MAT, MX_GROUP, ROUTED_W2_PANEL_BYTES, ROUTED_INTER_TILE, ROUTED_W13_K_TILE,
    ROUTED_W13_N_TILE, ROUTED_W13_PANELS, ROUTED_W2_N_TILE, ROUTED_W2_PANELS, SHARED_W2_K, T_PAD, W2_K,
)
from .gemm import mx_projection_tile

W13_K = ROUTED_W13_K_TILE
W13_N = ROUTED_W13_N_TILE
W13_SLOT = W13_K * W13_N
W13_RESULT = T_PAD * W13_N * 4
W2_N = ROUTED_W2_N_TILE
if W2_N == 160:
    W2_PACKET = 256
else:
    W2_PACKET = W2_K if W2_K == 320 else 192
W2_SLOT = W2_PACKET * W2_N
W2_RESULT = T_PAD * W2_N * 4
W2_WEIGHT_SLOTS = 6 if W2_N == 160 else 3
W2_RAW_SLOTS = 6
W2_FRACTAL_BYTES = 256
W2_LANE_BYTES = W2_PACKET * W2_N // 4
W2_EXPANDED_BYTES = 2 * W2_LANE_BYTES + (W2_PACKET // 2 if W2_N == 160 else W2_N)
W2_PACKETS = W2_K // W2_PACKET
# A single-packet expert can use the second weight slot before the shared result arrives.
W2_LOOKAHEAD = 2 if W2_PACKET == W2_K else 1
W13_WEIGHT_RING = 4 * W13_SLOT
W13_RESULT_RING = 2 * W13_RESULT
W2_WEIGHT_RING = W2_WEIGHT_SLOTS * W2_SLOT
W2_RESULT_RING = 2 * W2_RESULT
CUBE_READY = 14
LIMIT = FLASH.swiglu_limit
W13_WIDE_N_TILE = 384
W13_E4_LARGE_N_TILE = 320
W13_E4_SMALL_N_TILE = 256
W13_E4_LARGE_PANELS = 4
W13_E4_PANELS = 8
W13_LEFT_N_TILE = 128
W13_TAIL_N_TILE = 64
W13_WIDE_K_TILE = 64
W13_PACKET_K_TILE = 128
W13_WIDE_ENABLED = W2_K == FLASH.moe_intermediate_size


def guard_wide_reserved_mat(jit_fn):
    """Reject compiling wide routed placements when pl.tile.bind_reserved_mat is absent."""
    if not W13_WIDE_ENABLED or HAS_BIND_RESERVED_MAT:
        return jit_fn

    def _guarded(*args, **kwargs):
        raise RuntimeError(
            "Wide routed MoE placements require pl.tile.bind_reserved_mat (companion pypto PR #3948)"
        )

    jit_fn._resolve_compiled = _guarded
    return jit_fn
W13_WIDE_WEIGHT_SLOT = 2 * W13_PACKET_K_TILE * W13_WIDE_N_TILE
W13_WIDE_RESULT_SLOT = T_PAD * W13_WIDE_N_TILE * 4
W13_DRAFT_RESULT_SLOT = T_PAD * W13_E4_SMALL_N_TILE * 4
W13_WIDE_WEIGHT_RING = 3 * W13_WIDE_WEIGHT_SLOT
W13_WIDE_RESULT_RING = 2 * W13_WIDE_RESULT_SLOT
W13_DRAFT_RESULT_RING = 2 * W13_DRAFT_RESULT_SLOT
W13_DRAFT_SHORT_RESULT_SLOT = T_PAD * 64 * 4
W13_DRAFT_SHORT_RESULT_RING = 2 * W13_DRAFT_SHORT_RESULT_SLOT
W13_FRACTAL_BYTES = 256
W13_FRACTAL_ROWS = 16
W13_RAW_SLOTS = 4
W13_NZ_SLOTS = 2
W13_RAW_STRIDE = W13_PACKET_K_TILE * W13_E4_LARGE_N_TILE // 2
W13_NZ_STRIDE = (W13_PACKET_K_TILE + 1) * W13_E4_LARGE_N_TILE
# Each of two banks carries both K128 fragments before publishing.
W13_L1_LANE_COLUMNS = 2 * W13_NZ_SLOTS * W13_E4_LARGE_N_TILE
W13_L1_COLUMNS = 2 * W13_L1_LANE_COLUMNS
W13_L1_BYTES = W13_PACKET_K_TILE * W13_L1_COLUMNS
W13_L0B_STRIDE = W13_WIDE_K_TILE * W13_E4_LARGE_N_TILE
W13_WEIGHT_READY = 4
W13_WEIGHT_FREE = 6
W13_LANE_EVENT_OFFSET = 16


@pl.jit.inline(auto_scope=False)
def _scale_panel(scales: pl.Tensor, bank: pl.Scalar[pl.INDEX], col: pl.Scalar[pl.INDEX],
                 groups: pl.constexpr, n_tile: pl.constexpr):
    flat = pl.tensor.view(scales, [scales.shape[0] * scales.shape[1]], layout=pl.ND)
    origin = bank * scales.shape[1] + col * groups
    panel = pl.tensor.view(flat, [groups * n_tile], offsets=[origin])
    nn = pl.tensor.view(panel, [groups, n_tile], layout=pl.MX_B_NN)
    return pl.load(nn, [0, 0], [groups, n_tile], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_DROP)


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
        sb = _scale_panel(s13, expert, panel * W13_N, D // MX_GROUP, W13_N)
        acc = pl.tile.create([T_PAD, W13_N], dtype=pl.FP32, target_memory=pl.Mem.Acc)
        for k in pl.range(0, D, W13_K):
            b = pl.system.tpop_from_aiv(shape=[W13_K, W13_N], dtype=pl.FP8E4M3FN, split=1, id=0)
            left = pl.tile.extract(a, 0, k, [T_PAD, W13_K], target_memory=pl.Mem.Left)
            left_s = pl.tile.extract(sa, 0, k // MX_GROUP, [T_PAD, W13_K // MX_GROUP], target_memory=pl.Mem.LeftScale)
            right = pl.tile.move(b, target_memory=pl.Mem.Right)
            right_s = pl.tile.extract(sb, k // MX_GROUP, 0, [W13_K // MX_GROUP, W13_N], target_memory=pl.Mem.RightScale)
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
    flat = pl.tensor.view(w13, [w13.shape[0] * ROUTED_W13_PANELS * D, W13_N // 2], layout=pl.ND)
    used = pl.read(count, [0])
    for job in pl.range(pl.tile.get_block_idx(), used * ROUTED_W13_PANELS, pl.tile.get_block_num()):
        slot = job // ROUTED_W13_PANELS
        panel = job % ROUTED_W13_PANELS
        expert = pl.cast(pl.read(ids, [0, slot]), pl.INDEX)
        start = (expert * ROUTED_W13_PANELS + panel) * D + lane * (D // 2)
        burst0 = pl.load(flat, [start, 0], [W13_K, W13_N // 2], cache=pl.CachePolicy.NOT_ALLOC_KEEP)
        burst1 = pl.load(flat, [start + W13_K, 0], [W13_K, W13_N // 2], cache=pl.CachePolicy.NOT_ALLOC_KEEP)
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
            pl.system.tpush_to_aic(nz, split=1, id=0)
        if lane == 0:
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
def _fp4_lookup_tables():
    low = pl.tile.create([256], pl.UINT8, target_memory=pl.Mem.Vec)
    high = pl.tile.create([256], pl.UINT8, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        mask = pl.reg.full_mask(lanes=256)
        indices = pl.reg.index_gen(0, lanes=256, dtype=pl.INT8)
        magnitude = pl.reg.bitwise_and(indices, pl.reg.broadcast(7, lanes=256, dtype=pl.INT8), mask)
        nonzero = pl.reg.shift_lefts(magnitude, 2, mask)
        nonzero = pl.reg.adds(nonzero, 48, mask)
        one_code = pl.reg.compares(magnitude, 1, mask, predicate="eq")
        zero_code = pl.reg.compares(magnitude, 0, mask, predicate="eq")
        nonzero = pl.reg.select(one_code, pl.reg.broadcast(48, lanes=256, dtype=pl.INT8), nonzero)
        signed_table = pl.reg.select(zero_code, pl.reg.broadcast(0, lanes=256, dtype=pl.INT8), nonzero)
        table = pl.reg.interpret_cast(signed_table, dtype=pl.UINT8)
        unsigned = pl.reg.interpret_cast(indices, dtype=pl.UINT8)
        sign = pl.reg.shift_lefts(pl.reg.bitwise_and(
            unsigned, pl.reg.broadcast(8, lanes=256, dtype=pl.UINT8), mask), 4, mask)
        lo = pl.reg.bitwise_or(table, sign, mask)
        hi = pl.reg.gather_lanes(lo, pl.reg.shift_rights(unsigned, 4, mask))
        _low_written = pl.reg.store(low, 0, lo)
        _high_written = pl.reg.store(high, 0, hi)
    return low, high


@pl.jit.inline(auto_scope=False)
def _w13_panel_geometry(used: pl.Scalar[pl.INDEX], draft_e1: pl.constexpr = False):
    # The N256 fallback covers the full expert width, including when E is zero.
    panels = W2_K // W13_E4_SMALL_N_TILE
    large_panels = 0
    if used == 4:
        panels = W13_E4_PANELS
        large_panels = W13_E4_LARGE_PANELS
    elif draft_e1 and used == 1:
        # Four N128 and 28 N64 panels cover all 2,304 SwiGLU columns.
        panels = 32
    return panels, large_panels


@pl.jit.inline(auto_scope=False)
def _expert_w13_wide_cube_body(
    weight_l1: pl.Tile[[W13_PACKET_K_TILE, W13_L1_COLUMNS], pl.FP8E4M3FN, pl.Mem.Mat],
    peer: pl.Scalar[pl.INT32], short_peer: pl.Scalar[pl.INT32], result_slot: pl.constexpr, draft_e1: pl.constexpr,
    x: pl.Tensor, sx: pl.Tensor, w13: pl.Tensor, s13: pl.Tensor, ids: pl.Tensor, count: pl.Tensor,
    payload: pl.Out[pl.Tensor], backing: pl.Out[pl.Tensor],
):
    pl.system.aic_initialize_pipe(peer, dir_mask=1, slot_size=result_slot, slot_num=2, id=1)
    if draft_e1:
        pl.system.aic_initialize_pipe(short_peer, dir_mask=1, slot_size=W13_DRAFT_SHORT_RESULT_SLOT, slot_num=2, id=2)
    pl.system.set_intra_block(CUBE_READY, pipe=pl.PipeType.MTE1, core_type=pl.KernelType.AIC)
    pl.system.set_intra_block(CUBE_READY + 16, pipe=pl.PipeType.MTE1, core_type=pl.KernelType.AIC)
    a = pl.load(x, [0, 0], [T_PAD, D], target_memory=pl.Mem.Mat)
    zz = pl.tensor.view(sx, [T_PAD, D // MX_GROUP], layout=pl.MX_A_ZZ)
    sa = pl.load(zz, [0, 0], [T_PAD, D // MX_GROUP], target_memory=pl.Mem.Mat)
    used = pl.read(count, [0])
    panels, large_panels = _w13_panel_geometry(used, draft_e1)
    for job in pl.range(pl.tile.get_block_idx(), used * panels, pl.tile.get_block_num()):
        slot = job // panels
        panel = job % panels
        expert = pl.cast(pl.read(ids, [0, slot]), pl.INDEX)
        if draft_e1 and used == 1 and panel >= 4:
            col = 4 * 128 + (panel - 4) * 64
            sg_short = _scale_panel(s13, expert, col, D // MX_GROUP, 64)
            su_short = _scale_panel(s13, expert, W2_K + col, D // MX_GROUP, 64)
            gate_short = pl.tile.create([T_PAD, 64], dtype=pl.FP32, target_memory=pl.Mem.Acc)
            up_short = pl.tile.create([T_PAD, 64], dtype=pl.FP32, target_memory=pl.Mem.Acc)
            for batch_short in pl.range(D // (4 * W13_PACKET_K_TILE)):
                for bank_short in pl.unroll(2):
                    pair_short = 2 * batch_short + bank_short
                    for stage_short in pl.unroll(W13_NZ_SLOTS):
                        for sub_short in pl.unroll(2):
                            local_k_short = sub_short * W13_WIDE_K_TILE
                            k_short = (2 * pair_short + stage_short) * W13_PACKET_K_TILE + local_k_short
                            sk_short = k_short // MX_GROUP
                            left_short: pl.Tile[
                                [T_PAD, W13_WIDE_K_TILE], pl.FP8E4M3FN,
                                pl.MemRef("w13_short_lhs", slots=2)[sub_short], pl.Mem.Left,
                            ] = pl.tile.extract(a, 0, k_short, [T_PAD, W13_WIDE_K_TILE], target_memory=pl.Mem.Left)
                            left_s_short: pl.Tile[
                                [T_PAD, W13_WIDE_K_TILE // MX_GROUP], pl.FP8E8M0,
                                pl.MemRef("w13_short_scale", slots=2)[sub_short], pl.Mem.LeftScale,
                            ] = pl.tile.extract(
                                sa, 0, sk_short, [T_PAD, W13_WIDE_K_TILE // MX_GROUP], target_memory=pl.Mem.LeftScale,
                            )
                            for lane_short in pl.unroll(2):
                                lane_origin_short = lane_short * W13_L1_LANE_COLUMNS + (2 * bank_short + stage_short) * W13_E4_LARGE_N_TILE
                                event_offset_short = lane_short * W13_LANE_EVENT_OFFSET + bank_short
                                if stage_short == 0 and sub_short == 0:
                                    pl.system.wait_intra_block(pl.cast(W13_WEIGHT_READY + event_offset_short, pl.INT32), pipe=pl.PipeType.MTE1)
                                right_short: pl.Tile[
                                    [W13_WIDE_K_TILE, 64], pl.FP8E4M3FN, pl.MemRef("w13_rhs", slots=2)[lane_short], pl.Mem.Right,
                                ] = pl.tile.extract(
                                    weight_l1, local_k_short, lane_origin_short, [W13_WIDE_K_TILE, 64], target_memory=pl.Mem.Right,
                                )
                                if stage_short == 1 and sub_short == 1:
                                    pl.system.set_intra_block(pl.cast(W13_WEIGHT_FREE + event_offset_short, pl.INT32), pipe=pl.PipeType.MTE1)
                                if lane_short == 0:
                                    scale_short: pl.Tile[
                                        [W13_WIDE_K_TILE // MX_GROUP, 64], pl.FP8E8M0,
                                        pl.Mem.RightScale,
                                    ] = pl.tile.extract(
                                        sg_short, sk_short, 0, [W13_WIDE_K_TILE // MX_GROUP, 64], target_memory=pl.Mem.RightScale,
                                    )
                                    if k_short == 0:
                                        gate_short = pl.matmul_mx(left_short, left_s_short, right_short, scale_short)
                                    else:
                                        gate_short = pl.matmul_mx_acc(gate_short, left_short, left_s_short, right_short, scale_short)
                                else:
                                    scale_short: pl.Tile[
                                        [W13_WIDE_K_TILE // MX_GROUP, 64], pl.FP8E8M0,
                                        pl.Mem.RightScale,
                                    ] = pl.tile.extract(
                                        su_short, sk_short, 0, [W13_WIDE_K_TILE // MX_GROUP, 64], target_memory=pl.Mem.RightScale,
                                    )
                                    if k_short == 0:
                                        up_short = pl.matmul_mx(left_short, left_s_short, right_short, scale_short)
                                    else:
                                        up_short = pl.matmul_mx_acc(up_short, left_short, left_s_short, right_short, scale_short)
            pl.system.tpush_to_aiv(gate_short, split=0, id=2)
            pl.system.tpush_to_aiv(up_short, split=0, id=2)
        elif draft_e1 and used == 1:
            col = panel * 128
            sg_narrow = _scale_panel(s13, expert, col, D // MX_GROUP, 128)
            su_narrow = _scale_panel(s13, expert, W2_K + col, D // MX_GROUP, 128)
            gate_narrow = pl.tile.create([T_PAD, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)
            up_narrow = pl.tile.create([T_PAD, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)
            for batch_narrow in pl.range(D // (4 * W13_PACKET_K_TILE)):
                for bank_narrow in pl.unroll(2):
                    pair_narrow = 2 * batch_narrow + bank_narrow
                    for stage_narrow in pl.unroll(W13_NZ_SLOTS):
                        for sub_narrow in pl.unroll(2):
                            local_k_narrow = sub_narrow * W13_WIDE_K_TILE
                            k_narrow = (2 * pair_narrow + stage_narrow) * W13_PACKET_K_TILE + local_k_narrow
                            sk_narrow = k_narrow // MX_GROUP
                            left_narrow: pl.Tile[
                                [T_PAD, W13_WIDE_K_TILE], pl.FP8E4M3FN,
                                pl.MemRef("w13_narrow_lhs", slots=2)[sub_narrow], pl.Mem.Left,
                            ] = pl.tile.extract(a, 0, k_narrow, [T_PAD, W13_WIDE_K_TILE], target_memory=pl.Mem.Left)
                            left_s_narrow: pl.Tile[
                                [T_PAD, W13_WIDE_K_TILE // MX_GROUP], pl.FP8E8M0,
                                pl.MemRef("w13_narrow_scale", slots=2)[sub_narrow], pl.Mem.LeftScale,
                            ] = pl.tile.extract(
                                sa, 0, sk_narrow, [T_PAD, W13_WIDE_K_TILE // MX_GROUP], target_memory=pl.Mem.LeftScale,
                            )
                            for lane_narrow in pl.unroll(2):
                                lane_origin_narrow = lane_narrow * W13_L1_LANE_COLUMNS + (2 * bank_narrow + stage_narrow) * W13_E4_LARGE_N_TILE
                                event_offset_narrow = lane_narrow * W13_LANE_EVENT_OFFSET + bank_narrow
                                if stage_narrow == 0 and sub_narrow == 0:
                                    pl.system.wait_intra_block(pl.cast(W13_WEIGHT_READY + event_offset_narrow, pl.INT32), pipe=pl.PipeType.MTE1)
                                right_narrow: pl.Tile[
                                    [W13_WIDE_K_TILE, 128], pl.FP8E4M3FN, pl.MemRef("w13_rhs", slots=2)[lane_narrow], pl.Mem.Right,
                                ] = pl.tile.extract(
                                    weight_l1, local_k_narrow, lane_origin_narrow, [W13_WIDE_K_TILE, 128], target_memory=pl.Mem.Right,
                                )
                                if stage_narrow == 1 and sub_narrow == 1:
                                    pl.system.set_intra_block(pl.cast(W13_WEIGHT_FREE + event_offset_narrow, pl.INT32), pipe=pl.PipeType.MTE1)
                                if lane_narrow == 0:
                                    scale_narrow: pl.Tile[
                                        [W13_WIDE_K_TILE // MX_GROUP, 128], pl.FP8E8M0,
                                        pl.Mem.RightScale,
                                    ] = pl.tile.extract(
                                        sg_narrow, sk_narrow, 0, [W13_WIDE_K_TILE // MX_GROUP, 128], target_memory=pl.Mem.RightScale,
                                    )
                                    if k_narrow == 0:
                                        gate_narrow = pl.matmul_mx(left_narrow, left_s_narrow, right_narrow, scale_narrow)
                                    else:
                                        gate_narrow = pl.matmul_mx_acc(gate_narrow, left_narrow, left_s_narrow, right_narrow, scale_narrow)
                                else:
                                    scale_narrow: pl.Tile[
                                        [W13_WIDE_K_TILE // MX_GROUP, 128], pl.FP8E8M0,
                                        pl.Mem.RightScale,
                                    ] = pl.tile.extract(
                                        su_narrow, sk_narrow, 0, [W13_WIDE_K_TILE // MX_GROUP, 128], target_memory=pl.Mem.RightScale,
                                    )
                                    if k_narrow == 0:
                                        up_narrow = pl.matmul_mx(left_narrow, left_s_narrow, right_narrow, scale_narrow)
                                    else:
                                        up_narrow = pl.matmul_mx_acc(up_narrow, left_narrow, left_s_narrow, right_narrow, scale_narrow)
            pl.system.tpush_to_aiv(gate_narrow, split=2, id=1)
            pl.system.tpush_to_aiv(up_narrow, split=2, id=1)
        elif panel < large_panels:
            col = panel * W13_E4_LARGE_N_TILE
            sg_large = _scale_panel(s13, expert, col, D // MX_GROUP, W13_E4_LARGE_N_TILE)
            su_large = _scale_panel(s13, expert, W2_K + col, D // MX_GROUP, W13_E4_LARGE_N_TILE)
            gate_large = pl.tile.create([T_PAD, W13_E4_LARGE_N_TILE], dtype=pl.FP32, target_memory=pl.Mem.Acc)
            up_large = pl.tile.create([T_PAD, W13_E4_LARGE_N_TILE], dtype=pl.FP32, target_memory=pl.Mem.Acc)
            for batch_large in pl.range(D // (4 * W13_PACKET_K_TILE)):
                for bank_large in pl.unroll(2):
                    pair_large = 2 * batch_large + bank_large
                    for stage_large in pl.unroll(W13_NZ_SLOTS):
                        for sub_large in pl.unroll(2):
                            local_k_large = sub_large * W13_WIDE_K_TILE
                            k_large = (2 * pair_large + stage_large) * W13_PACKET_K_TILE + local_k_large
                            sk_large = k_large // MX_GROUP
                            left_large: pl.Tile[
                                [T_PAD, W13_WIDE_K_TILE], pl.FP8E4M3FN, pl.MemRef("w13_lhs", slots=2)[sub_large], pl.Mem.Left,
                            ] = pl.tile.extract(a, 0, k_large, [T_PAD, W13_WIDE_K_TILE], target_memory=pl.Mem.Left)
                            left_s_large: pl.Tile[
                                [T_PAD, W13_WIDE_K_TILE // MX_GROUP], pl.FP8E8M0, pl.MemRef("w13_lhs_scale", slots=2)[sub_large], pl.Mem.LeftScale,
                            ] = pl.tile.extract(
                                sa, 0, sk_large, [T_PAD, W13_WIDE_K_TILE // MX_GROUP], target_memory=pl.Mem.LeftScale,
                            )
                            for lane_large in pl.unroll(2):
                                lane_origin_large = lane_large * W13_L1_LANE_COLUMNS + (2 * bank_large + stage_large) * W13_E4_LARGE_N_TILE
                                event_offset_large = lane_large * W13_LANE_EVENT_OFFSET + bank_large
                                if stage_large == 0 and sub_large == 0:
                                    pl.system.wait_intra_block(pl.cast(W13_WEIGHT_READY + event_offset_large, pl.INT32), pipe=pl.PipeType.MTE1)
                                right_large: pl.Tile[
                                    [W13_WIDE_K_TILE, W13_E4_LARGE_N_TILE], pl.FP8E4M3FN, pl.MemRef("w13_rhs", slots=2)[lane_large], pl.Mem.Right,
                                ] = pl.tile.extract(
                                    weight_l1, local_k_large, lane_origin_large, [W13_WIDE_K_TILE, W13_E4_LARGE_N_TILE], target_memory=pl.Mem.Right,
                                )
                                if stage_large == 1 and sub_large == 1:
                                    pl.system.set_intra_block(pl.cast(W13_WEIGHT_FREE + event_offset_large, pl.INT32), pipe=pl.PipeType.MTE1)
                                if lane_large == 0:
                                    scale_large: pl.Tile[
                                        [W13_WIDE_K_TILE // MX_GROUP, W13_E4_LARGE_N_TILE], pl.FP8E8M0,
                                        pl.Mem.RightScale,
                                    ] = pl.tile.extract(
                                        sg_large, sk_large, 0, [W13_WIDE_K_TILE // MX_GROUP, W13_E4_LARGE_N_TILE], target_memory=pl.Mem.RightScale,
                                    )
                                    if k_large == 0:
                                        gate_large = pl.matmul_mx(left_large, left_s_large, right_large, scale_large)
                                    else:
                                        gate_large = pl.matmul_mx_acc(gate_large, left_large, left_s_large, right_large, scale_large)
                                else:
                                    scale_large: pl.Tile[
                                        [W13_WIDE_K_TILE // MX_GROUP, W13_E4_LARGE_N_TILE], pl.FP8E8M0,
                                        pl.Mem.RightScale,
                                    ] = pl.tile.extract(
                                        su_large, sk_large, 0, [W13_WIDE_K_TILE // MX_GROUP, W13_E4_LARGE_N_TILE], target_memory=pl.Mem.RightScale,
                                    )
                                    if k_large == 0:
                                        up_large = pl.matmul_mx(left_large, left_s_large, right_large, scale_large)
                                    else:
                                        up_large = pl.matmul_mx_acc(up_large, left_large, left_s_large, right_large, scale_large)
            if W13_E4_LARGE_N_TILE == W13_E4_LARGE_N_TILE:
                # Two FIX windows give the second lane_large the middle 128 and final 64 columns.
                # The first lane_large only consumes its first 128 columns.
                gate_main_large = pl.tile.slice(gate_large, [T_PAD, 2 * W13_LEFT_N_TILE], [0, 0])
                up_main_large = pl.tile.slice(up_large, [T_PAD, 2 * W13_LEFT_N_TILE], [0, 0])
                gate_tail_large = pl.tile.slice(gate_large, [T_PAD, 2 * W13_TAIL_N_TILE], [0, 3 * W13_TAIL_N_TILE])
                up_tail_large = pl.tile.slice(up_large, [T_PAD, 2 * W13_TAIL_N_TILE], [0, 3 * W13_TAIL_N_TILE])
                pl.system.tpush_to_aiv(gate_main_large, split=2, id=1)
                pl.system.tpush_to_aiv(up_main_large, split=2, id=1)
                pl.system.tpush_to_aiv(gate_tail_large, split=2, id=1)
                pl.system.tpush_to_aiv(up_tail_large, split=2, id=1)
            else:
                pl.system.tpush_to_aiv(gate_large, split=2, id=1)
                pl.system.tpush_to_aiv(up_large, split=2, id=1)
        else:
            offset = panel - large_panels
            col = large_panels * W13_E4_LARGE_N_TILE + offset * W13_E4_SMALL_N_TILE
            sg_small = _scale_panel(s13, expert, col, D // MX_GROUP, W13_E4_SMALL_N_TILE)
            su_small = _scale_panel(s13, expert, W2_K + col, D // MX_GROUP, W13_E4_SMALL_N_TILE)
            gate_small = pl.tile.create([T_PAD, W13_E4_SMALL_N_TILE], dtype=pl.FP32, target_memory=pl.Mem.Acc)
            up_small = pl.tile.create([T_PAD, W13_E4_SMALL_N_TILE], dtype=pl.FP32, target_memory=pl.Mem.Acc)
            for batch_small in pl.range(D // (4 * W13_PACKET_K_TILE)):
                for bank_small in pl.unroll(2):
                    pair_small = 2 * batch_small + bank_small
                    for stage_small in pl.unroll(W13_NZ_SLOTS):
                        for sub_small in pl.unroll(2):
                            local_k_small = sub_small * W13_WIDE_K_TILE
                            k_small = (2 * pair_small + stage_small) * W13_PACKET_K_TILE + local_k_small
                            sk_small = k_small // MX_GROUP
                            left_small: pl.Tile[
                                [T_PAD, W13_WIDE_K_TILE], pl.FP8E4M3FN, pl.MemRef("w13_lhs", slots=2)[sub_small], pl.Mem.Left,
                            ] = pl.tile.extract(a, 0, k_small, [T_PAD, W13_WIDE_K_TILE], target_memory=pl.Mem.Left)
                            left_s_small: pl.Tile[
                                [T_PAD, W13_WIDE_K_TILE // MX_GROUP], pl.FP8E8M0, pl.MemRef("w13_lhs_scale", slots=2)[sub_small], pl.Mem.LeftScale,
                            ] = pl.tile.extract(
                                sa, 0, sk_small, [T_PAD, W13_WIDE_K_TILE // MX_GROUP], target_memory=pl.Mem.LeftScale,
                            )
                            for lane_small in pl.unroll(2):
                                lane_origin_small = lane_small * W13_L1_LANE_COLUMNS + (2 * bank_small + stage_small) * W13_E4_LARGE_N_TILE
                                event_offset_small = lane_small * W13_LANE_EVENT_OFFSET + bank_small
                                if stage_small == 0 and sub_small == 0:
                                    pl.system.wait_intra_block(pl.cast(W13_WEIGHT_READY + event_offset_small, pl.INT32), pipe=pl.PipeType.MTE1)
                                right_small: pl.Tile[
                                    [W13_WIDE_K_TILE, W13_E4_SMALL_N_TILE], pl.FP8E4M3FN, pl.MemRef("w13_rhs", slots=2)[lane_small], pl.Mem.Right,
                                ] = pl.tile.extract(
                                    weight_l1, local_k_small, lane_origin_small, [W13_WIDE_K_TILE, W13_E4_SMALL_N_TILE], target_memory=pl.Mem.Right,
                                )
                                if stage_small == 1 and sub_small == 1:
                                    pl.system.set_intra_block(pl.cast(W13_WEIGHT_FREE + event_offset_small, pl.INT32), pipe=pl.PipeType.MTE1)
                                if lane_small == 0:
                                    scale_small: pl.Tile[
                                        [W13_WIDE_K_TILE // MX_GROUP, W13_E4_SMALL_N_TILE], pl.FP8E8M0,
                                        pl.Mem.RightScale,
                                    ] = pl.tile.extract(
                                        sg_small, sk_small, 0, [W13_WIDE_K_TILE // MX_GROUP, W13_E4_SMALL_N_TILE], target_memory=pl.Mem.RightScale,
                                    )
                                    if k_small == 0:
                                        gate_small = pl.matmul_mx(left_small, left_s_small, right_small, scale_small)
                                    else:
                                        gate_small = pl.matmul_mx_acc(gate_small, left_small, left_s_small, right_small, scale_small)
                                else:
                                    scale_small: pl.Tile[
                                        [W13_WIDE_K_TILE // MX_GROUP, W13_E4_SMALL_N_TILE], pl.FP8E8M0,
                                        pl.Mem.RightScale,
                                    ] = pl.tile.extract(
                                        su_small, sk_small, 0, [W13_WIDE_K_TILE // MX_GROUP, W13_E4_SMALL_N_TILE], target_memory=pl.Mem.RightScale,
                                    )
                                    if k_small == 0:
                                        up_small = pl.matmul_mx(left_small, left_s_small, right_small, scale_small)
                                    else:
                                        up_small = pl.matmul_mx_acc(up_small, left_small, left_s_small, right_small, scale_small)
            if W13_E4_SMALL_N_TILE == W13_E4_LARGE_N_TILE:
                # Two FIX windows give the second lane_small the middle 128 and final 64 columns.
                # The first lane_small only consumes its first 128 columns.
                gate_main_small = pl.tile.slice(gate_small, [T_PAD, 2 * W13_LEFT_N_TILE], [0, 0])
                up_main_small = pl.tile.slice(up_small, [T_PAD, 2 * W13_LEFT_N_TILE], [0, 0])
                gate_tail_small = pl.tile.slice(gate_small, [T_PAD, 2 * W13_TAIL_N_TILE], [0, 3 * W13_TAIL_N_TILE])
                up_tail_small = pl.tile.slice(up_small, [T_PAD, 2 * W13_TAIL_N_TILE], [0, 3 * W13_TAIL_N_TILE])
                pl.system.tpush_to_aiv(gate_main_small, split=2, id=1)
                pl.system.tpush_to_aiv(up_main_small, split=2, id=1)
                pl.system.tpush_to_aiv(gate_tail_small, split=2, id=1)
                pl.system.tpush_to_aiv(up_tail_small, split=2, id=1)
            else:
                pl.system.tpush_to_aiv(gate_small, split=2, id=1)
                pl.system.tpush_to_aiv(up_small, split=2, id=1)
    return payload, backing


@pl.jit.incore(level=pl.Level.AIC)
def _expert_w13_wide_cube(
    x: pl.Tensor, sx: pl.Tensor, w13: pl.Tensor, s13: pl.Tensor, ids: pl.Tensor, count: pl.Tensor,
    payload: pl.Out[pl.Tensor], backing: pl.Out[pl.Tensor],
):
    pl.func_attr({"split_aiv": True})
    ring = pl.system.reserve_buffer(name="w13_wide_weights", size=W13_L1_BYTES)
    weight_l1 = pl.tile.bind_reserved_mat(ring, [W13_PACKET_K_TILE, W13_L1_COLUMNS], pl.FP8E4M3FN)
    peer = pl.system.import_peer_buffer(name="w13_wide_result", peer_func="_expert_w13_wide_vector")
    return _expert_w13_wide_cube_body(
        weight_l1, peer, peer, W13_WIDE_RESULT_SLOT, False, x, sx, w13, s13, ids, count, payload, backing,
    )


@pl.jit.incore(level=pl.Level.AIC)
def _draft_w13_wide_cube(
    x: pl.Tensor, sx: pl.Tensor, w13: pl.Tensor, s13: pl.Tensor, ids: pl.Tensor, count: pl.Tensor,
    payload: pl.Out[pl.Tensor], backing: pl.Out[pl.Tensor],
):
    pl.func_attr({"split_aiv": True})
    ring = pl.system.reserve_buffer(name="draft_w13_wide_weights", size=W13_L1_BYTES)
    weight_l1 = pl.tile.bind_reserved_mat(ring, [W13_PACKET_K_TILE, W13_L1_COLUMNS], pl.FP8E4M3FN)
    peer = pl.system.import_peer_buffer(name="draft_w13_wide_result", peer_func="_draft_w13_wide_vector")
    short_peer = pl.system.import_peer_buffer(name="draft_short_result", peer_func="_draft_w13_wide_vector")
    return _expert_w13_wide_cube_body(
        weight_l1, peer, short_peer, W13_DRAFT_RESULT_SLOT, True, x, sx, w13, s13, ids, count, payload, backing,
    )


@pl.jit.inline(auto_scope=False)
def _w13_store_activation(
    gate: pl.Tile[[T_PAD, width], pl.BF16, pl.Mem.Vec],  # noqa: F821 - inline constexpr
    up: pl.Tile[[T_PAD, width], pl.BF16, pl.Mem.Vec],  # noqa: F821 - inline constexpr
    payload: pl.Tensor, backing: pl.Tensor,
    slot: pl.Scalar[pl.INDEX], col: pl.Scalar[pl.INDEX], width: pl.constexpr,
):
    g_flat = pl.tile.reshape(gate, [T_PAD * width])
    u_flat = pl.tile.reshape(up, [T_PAD * width])
    glu = pl.tile.create([T_PAD * width], pl.FP32, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=64)
        upper = pl.reg.broadcast(LIMIT, lanes=64, dtype=pl.FP32)
        lower = pl.reg.broadcast(-LIMIT, lanes=64, dtype=pl.FP32)
        one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
        for vec in pl.hardware_loop(T_PAD * width // 64):
            offset = vec * 64
            g = pl.reg.convert(pl.reg.load(g_flat, offset, lanes=64), dtype=pl.FP32)
            u = pl.reg.convert(pl.reg.load(u_flat, offset, lanes=64), dtype=pl.FP32)
            g = pl.reg.minimum(g, upper, full)
            u = pl.reg.maximum(pl.reg.minimum(u, upper, full), lower, full)
            divisor = pl.reg.add(pl.reg.exp(pl.reg.muls(g, -1.0, full), full), one, full)
            value = pl.reg.mul(pl.reg.mul(g, pl.reg.div(one, divisor, full), full), u, full)
            _out = pl.reg.store(glu, offset, value, full)
    hidden = pl.tile.reshape(glu, [T_PAD, width])
    data, scale = pl.quant_mx(hidden, group_axis=1, quant_scale_alg="ocp")
    payload = pl.store(data, [slot * T_PAD, col], payload)
    backing = pl.store(pl.reshape(scale, [1, width // 2]), [slot, col // 2], backing)
    return payload, backing


@pl.jit.inline(auto_scope=False)
def _w13_receive_pair(width: pl.constexpr):
    gate = pl.system.tpop_from_aic(shape=[T_PAD, width], dtype=pl.FP32, split=2, id=1)
    rounded_gate = pl.cast(gate, pl.BF16, mode="rint")
    pl.system.tfree_to_aic(gate, id=1)
    up = pl.system.tpop_from_aic(shape=[T_PAD, width], dtype=pl.FP32, split=2, id=1)
    rounded_up = pl.cast(up, pl.BF16, mode="rint")
    pl.system.tfree_to_aic(up, id=1)
    return rounded_gate, rounded_up


@pl.jit.inline(auto_scope=False)
def _draft_w13_receive_full64():
    gate = pl.system.tpop_from_aic(shape=[T_PAD, 64], dtype=pl.FP32, split=0, id=2)
    rounded_gate = pl.cast(gate, pl.BF16, mode="rint")
    pl.system.tfree_to_aic(gate, id=2)
    up = pl.system.tpop_from_aic(shape=[T_PAD, 64], dtype=pl.FP32, split=0, id=2)
    rounded_up = pl.cast(up, pl.BF16, mode="rint")
    pl.system.tfree_to_aic(up, id=2)
    return rounded_gate, rounded_up


@pl.jit.inline(auto_scope=False)
def _expand_w13_e4_packet(
    raw_bytes: pl.Tile[[W13_PACKET_K_TILE * width // 2], pl.UINT8, pl.Mem.Vec],  # noqa: F821 - inline constexpr
    bytes_nz: pl.Tile[[(W13_PACKET_K_TILE + 1) * width], pl.UINT8, pl.Mem.Vec],  # noqa: F821 - inline constexpr
    low: pl.Tile[[256], pl.UINT8, pl.Mem.Vec], high: pl.Tile[[256], pl.UINT8, pl.Mem.Vec],
    width: pl.constexpr,
):
    with pl.reg_scope():
        mask = pl.reg.full_mask(lanes=W13_FRACTAL_BYTES)
        lo = pl.reg.load(low, 0, lanes=W13_FRACTAL_BYTES)
        hi = pl.reg.load(high, 0, lanes=W13_FRACTAL_BYTES)
        for panel in pl.hardware_loop(width // 32):
            raw_base = panel * (8 * W13_FRACTAL_BYTES)
            nz_base = panel * (16 * W13_FRACTAL_BYTES + 32)
            for pair in pl.unroll(0, 8, 2):
                for delta in pl.unroll(2):
                    cell = pair + delta
                    packed = pl.reg.load(raw_bytes, raw_base + cell * W13_FRACTAL_BYTES, lanes=W13_FRACTAL_BYTES)
                    first = pl.reg.gather_lanes(lo, packed)
                    second = pl.reg.gather_lanes(hi, packed)
                    offset = nz_base + cell * 2 * W13_FRACTAL_BYTES
                    _first = pl.reg.store(bytes_nz, offset, first, mask)
                    _second = pl.reg.store(bytes_nz, offset + W13_FRACTAL_BYTES, second, mask)


@pl.jit.inline(auto_scope=False)
def _expert_w13_wide_vector_body(
    weight_l1: pl.Tile[[W13_PACKET_K_TILE, W13_L1_COLUMNS // 2], pl.BF16, pl.Mem.Mat],
    ring: pl.Scalar[pl.INT32], short_ring: pl.Scalar[pl.INT32], result_slot: pl.constexpr, draft_e1: pl.constexpr,
    x: pl.Tensor, sx: pl.Tensor, w13: pl.Tensor, s13: pl.Tensor, ids: pl.Tensor, count: pl.Tensor,
    payload: pl.Out[pl.Tensor], backing: pl.Out[pl.Tensor],
):
    pl.system.aiv_initialize_pipe(ring, dir_mask=1, slot_size=result_slot, slot_num=2, id=1)
    if draft_e1:
        pl.system.aiv_initialize_pipe(short_ring, dir_mask=1, slot_size=W13_DRAFT_SHORT_RESULT_SLOT, slot_num=2, id=2)
    pl.system.wait_intra_block(CUBE_READY, pipe=pl.PipeType.MTE3, core_type=pl.KernelType.AIV)
    lane = pl.tile.get_subblock_idx()
    low, high = _fp4_lookup_tables()
    used = pl.read(count, [0])
    panels, large_panels = _w13_panel_geometry(used, draft_e1)
    for job in pl.range(pl.tile.get_block_idx(), used * panels, pl.tile.get_block_num()):
        slot = job // panels
        panel = job % panels
        expert = pl.cast(pl.read(ids, [0, slot]), pl.INDEX)
        if draft_e1 and used == 1 and panel >= 4:
            col = 4 * 128 + (panel - 4) * 64
            flat_short = pl.tensor.view(w13, [w13.shape[0] * 2 * (D // W13_PACKET_K_TILE), W2_K * W13_PACKET_K_TILE // 2], layout=pl.ND)
            base_short = (expert * 2 + lane) * (D // W13_PACKET_K_TILE)
            origin_short = col * (W13_PACKET_K_TILE // 2)
            initial_short_0: pl.Tile[[1, (W13_PACKET_K_TILE * 64 // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[0], pl.Mem.Vec] = (
                pl.load(flat_short, [base_short + 0, origin_short], [1, (W13_PACKET_K_TILE * 64 // 2)], cache=pl.CachePolicy.NOT_ALLOC_DROP)
            )
            initial_short_1: pl.Tile[[1, (W13_PACKET_K_TILE * 64 // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[1], pl.Mem.Vec] = (
                pl.load(flat_short, [base_short + 1, origin_short], [1, (W13_PACKET_K_TILE * 64 // 2)], cache=pl.CachePolicy.NOT_ALLOC_DROP)
            )
            initial_short_2: pl.Tile[[1, (W13_PACKET_K_TILE * 64 // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[2], pl.Mem.Vec] = (
                pl.load(flat_short, [base_short + 2, origin_short], [1, (W13_PACKET_K_TILE * 64 // 2)], cache=pl.CachePolicy.NOT_ALLOC_DROP)
            )
            initial_short_3: pl.Tile[[1, (W13_PACKET_K_TILE * 64 // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[3], pl.Mem.Vec] = (
                pl.load(flat_short, [base_short + 3, origin_short], [1, (W13_PACKET_K_TILE * 64 // 2)], cache=pl.CachePolicy.NOT_ALLOC_DROP)
            )
            for batch_short in pl.range((D // W13_PACKET_K_TILE) // W13_RAW_SLOTS):
                packet_short_0 = batch_short * W13_RAW_SLOTS + 0
                raw_short_0: pl.Tile[[1, (W13_PACKET_K_TILE * 64 // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[0], pl.Mem.Vec] = (
                    pl.tile.create([1, (W13_PACKET_K_TILE * 64 // 2)], pl.UINT8, target_memory=pl.Mem.Vec)
                )
                carrier_short_0 = pl.reshape(raw_short_0, [(W13_PACKET_K_TILE * 64 // 2)])
                output_bytes_short_0: pl.Tile[
                    [((W13_PACKET_K_TILE + 1) * 64)], pl.UINT8, pl.MemRef("w13_decoded_0"), pl.Mem.Vec,
                ] = pl.tile.create([((W13_PACKET_K_TILE + 1) * 64)], pl.UINT8, target_memory=pl.Mem.Vec)
                _expand_w13_e4_packet(carrier_short_0, output_bytes_short_0, low, high, 64)
                if packet_short_0 + W13_RAW_SLOTS < D // W13_PACKET_K_TILE:
                    refill_short_0: pl.Tile[
                        [1, (W13_PACKET_K_TILE * 64 // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[0], pl.Mem.Vec,
                    ] = pl.load(
                        flat_short, [base_short + packet_short_0 + W13_RAW_SLOTS, origin_short], [1, (W13_PACKET_K_TILE * 64 // 2)],
                        cache=pl.CachePolicy.NOT_ALLOC_DROP,
                    )
                nz_short_0: pl.Tile[
                    [W13_PACKET_K_TILE, 64 // 2], pl.BF16, pl.MemRef("w13_decoded_0"), pl.Mem.Vec,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                                fractal=512, compact=pl.CompactMode.row_plus_one),
                ] = pl.tile.create([W13_PACKET_K_TILE, 64 // 2], pl.BF16, target_memory=pl.Mem.Vec)
                if packet_short_0 >= 2 * W13_NZ_SLOTS:
                    pl.system.wait_intra_block(pl.cast(W13_WEIGHT_FREE + 0, pl.INT32), pipe=pl.PipeType.MTE3)
                if lane == 0:
                    weight_l1 = pl.tile.assemble(weight_l1, nz_short_0, [0, 0 * (W13_E4_LARGE_N_TILE // 2)])
                else:
                    weight_l1 = pl.tile.assemble(
                        weight_l1, nz_short_0, [0, W13_L1_LANE_COLUMNS // 2 + 0 * (W13_E4_LARGE_N_TILE // 2)],
                    )
                packet_short_1 = batch_short * W13_RAW_SLOTS + 1
                raw_short_1: pl.Tile[[1, (W13_PACKET_K_TILE * 64 // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[1], pl.Mem.Vec] = (
                    pl.tile.create([1, (W13_PACKET_K_TILE * 64 // 2)], pl.UINT8, target_memory=pl.Mem.Vec)
                )
                carrier_short_1 = pl.reshape(raw_short_1, [(W13_PACKET_K_TILE * 64 // 2)])
                output_bytes_short_1: pl.Tile[
                    [((W13_PACKET_K_TILE + 1) * 64)], pl.UINT8, pl.MemRef("w13_decoded_1"), pl.Mem.Vec,
                ] = pl.tile.create([((W13_PACKET_K_TILE + 1) * 64)], pl.UINT8, target_memory=pl.Mem.Vec)
                _expand_w13_e4_packet(carrier_short_1, output_bytes_short_1, low, high, 64)
                if packet_short_1 + W13_RAW_SLOTS < D // W13_PACKET_K_TILE:
                    refill_short_1: pl.Tile[
                        [1, (W13_PACKET_K_TILE * 64 // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[1], pl.Mem.Vec,
                    ] = pl.load(
                        flat_short, [base_short + packet_short_1 + W13_RAW_SLOTS, origin_short], [1, (W13_PACKET_K_TILE * 64 // 2)],
                        cache=pl.CachePolicy.NOT_ALLOC_DROP,
                    )
                nz_short_1: pl.Tile[
                    [W13_PACKET_K_TILE, 64 // 2], pl.BF16, pl.MemRef("w13_decoded_1"), pl.Mem.Vec,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                                fractal=512, compact=pl.CompactMode.row_plus_one),
                ] = pl.tile.create([W13_PACKET_K_TILE, 64 // 2], pl.BF16, target_memory=pl.Mem.Vec)
                if lane == 0:
                    weight_l1 = pl.tile.assemble(weight_l1, nz_short_1, [0, 1 * (W13_E4_LARGE_N_TILE // 2)])
                else:
                    weight_l1 = pl.tile.assemble(
                        weight_l1, nz_short_1, [0, W13_L1_LANE_COLUMNS // 2 + 1 * (W13_E4_LARGE_N_TILE // 2)],
                    )
                pl.system.set_intra_block(pl.cast(W13_WEIGHT_READY + 0, pl.INT32), pipe=pl.PipeType.MTE3)
                packet_short_2 = batch_short * W13_RAW_SLOTS + 2
                raw_short_2: pl.Tile[[1, (W13_PACKET_K_TILE * 64 // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[2], pl.Mem.Vec] = (
                    pl.tile.create([1, (W13_PACKET_K_TILE * 64 // 2)], pl.UINT8, target_memory=pl.Mem.Vec)
                )
                carrier_short_2 = pl.reshape(raw_short_2, [(W13_PACKET_K_TILE * 64 // 2)])
                output_bytes_short_2: pl.Tile[
                    [((W13_PACKET_K_TILE + 1) * 64)], pl.UINT8, pl.MemRef("w13_decoded_0"), pl.Mem.Vec,
                ] = pl.tile.create([((W13_PACKET_K_TILE + 1) * 64)], pl.UINT8, target_memory=pl.Mem.Vec)
                _expand_w13_e4_packet(carrier_short_2, output_bytes_short_2, low, high, 64)
                if packet_short_2 + W13_RAW_SLOTS < D // W13_PACKET_K_TILE:
                    refill_short_2: pl.Tile[
                        [1, (W13_PACKET_K_TILE * 64 // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[2], pl.Mem.Vec,
                    ] = pl.load(
                        flat_short, [base_short + packet_short_2 + W13_RAW_SLOTS, origin_short], [1, (W13_PACKET_K_TILE * 64 // 2)],
                        cache=pl.CachePolicy.NOT_ALLOC_DROP,
                    )
                nz_short_2: pl.Tile[
                    [W13_PACKET_K_TILE, 64 // 2], pl.BF16, pl.MemRef("w13_decoded_0"), pl.Mem.Vec,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                                fractal=512, compact=pl.CompactMode.row_plus_one),
                ] = pl.tile.create([W13_PACKET_K_TILE, 64 // 2], pl.BF16, target_memory=pl.Mem.Vec)
                if packet_short_2 >= 2 * W13_NZ_SLOTS:
                    pl.system.wait_intra_block(pl.cast(W13_WEIGHT_FREE + 1, pl.INT32), pipe=pl.PipeType.MTE3)
                if lane == 0:
                    weight_l1 = pl.tile.assemble(weight_l1, nz_short_2, [0, 2 * (W13_E4_LARGE_N_TILE // 2)])
                else:
                    weight_l1 = pl.tile.assemble(
                        weight_l1, nz_short_2, [0, W13_L1_LANE_COLUMNS // 2 + 2 * (W13_E4_LARGE_N_TILE // 2)],
                    )
                packet_short_3 = batch_short * W13_RAW_SLOTS + 3
                raw_short_3: pl.Tile[[1, (W13_PACKET_K_TILE * 64 // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[3], pl.Mem.Vec] = (
                    pl.tile.create([1, (W13_PACKET_K_TILE * 64 // 2)], pl.UINT8, target_memory=pl.Mem.Vec)
                )
                carrier_short_3 = pl.reshape(raw_short_3, [(W13_PACKET_K_TILE * 64 // 2)])
                output_bytes_short_3: pl.Tile[
                    [((W13_PACKET_K_TILE + 1) * 64)], pl.UINT8, pl.MemRef("w13_decoded_1"), pl.Mem.Vec,
                ] = pl.tile.create([((W13_PACKET_K_TILE + 1) * 64)], pl.UINT8, target_memory=pl.Mem.Vec)
                _expand_w13_e4_packet(carrier_short_3, output_bytes_short_3, low, high, 64)
                if packet_short_3 + W13_RAW_SLOTS < D // W13_PACKET_K_TILE:
                    refill_short_3: pl.Tile[
                        [1, (W13_PACKET_K_TILE * 64 // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[3], pl.Mem.Vec,
                    ] = pl.load(
                        flat_short, [base_short + packet_short_3 + W13_RAW_SLOTS, origin_short], [1, (W13_PACKET_K_TILE * 64 // 2)],
                        cache=pl.CachePolicy.NOT_ALLOC_DROP,
                    )
                nz_short_3: pl.Tile[
                    [W13_PACKET_K_TILE, 64 // 2], pl.BF16, pl.MemRef("w13_decoded_1"), pl.Mem.Vec,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                                fractal=512, compact=pl.CompactMode.row_plus_one),
                ] = pl.tile.create([W13_PACKET_K_TILE, 64 // 2], pl.BF16, target_memory=pl.Mem.Vec)
                if lane == 0:
                    weight_l1 = pl.tile.assemble(weight_l1, nz_short_3, [0, 3 * (W13_E4_LARGE_N_TILE // 2)])
                else:
                    weight_l1 = pl.tile.assemble(
                        weight_l1, nz_short_3, [0, W13_L1_LANE_COLUMNS // 2 + 3 * (W13_E4_LARGE_N_TILE // 2)],
                    )
                pl.system.set_intra_block(pl.cast(W13_WEIGHT_READY + 1, pl.INT32), pipe=pl.PipeType.MTE3)
            for stage in pl.unroll(W13_NZ_SLOTS):
                pl.system.wait_intra_block(pl.cast(W13_WEIGHT_FREE + stage, pl.INT32), pipe=pl.PipeType.MTE3)
            if lane == 0:
                g_full, u_full = _draft_w13_receive_full64()
                payload, backing = _w13_store_activation(g_full, u_full, payload, backing, slot, col, 64)
        elif draft_e1 and used == 1:
            col = panel * 128
            flat_narrow = pl.tensor.view(w13, [w13.shape[0] * 2 * (D // W13_PACKET_K_TILE), W2_K * W13_PACKET_K_TILE // 2], layout=pl.ND)
            base_narrow = (expert * 2 + lane) * (D // W13_PACKET_K_TILE)
            origin_narrow = col * (W13_PACKET_K_TILE // 2)
            initial_narrow_0: pl.Tile[[1, (W13_PACKET_K_TILE * 128 // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[0], pl.Mem.Vec] = (
                pl.load(flat_narrow, [base_narrow + 0, origin_narrow], [1, (W13_PACKET_K_TILE * 128 // 2)], cache=pl.CachePolicy.NOT_ALLOC_DROP)
            )
            initial_narrow_1: pl.Tile[[1, (W13_PACKET_K_TILE * 128 // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[1], pl.Mem.Vec] = (
                pl.load(flat_narrow, [base_narrow + 1, origin_narrow], [1, (W13_PACKET_K_TILE * 128 // 2)], cache=pl.CachePolicy.NOT_ALLOC_DROP)
            )
            initial_narrow_2: pl.Tile[[1, (W13_PACKET_K_TILE * 128 // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[2], pl.Mem.Vec] = (
                pl.load(flat_narrow, [base_narrow + 2, origin_narrow], [1, (W13_PACKET_K_TILE * 128 // 2)], cache=pl.CachePolicy.NOT_ALLOC_DROP)
            )
            initial_narrow_3: pl.Tile[[1, (W13_PACKET_K_TILE * 128 // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[3], pl.Mem.Vec] = (
                pl.load(flat_narrow, [base_narrow + 3, origin_narrow], [1, (W13_PACKET_K_TILE * 128 // 2)], cache=pl.CachePolicy.NOT_ALLOC_DROP)
            )
            for batch_narrow in pl.range((D // W13_PACKET_K_TILE) // W13_RAW_SLOTS):
                packet_narrow_0 = batch_narrow * W13_RAW_SLOTS + 0
                raw_narrow_0: pl.Tile[[1, (W13_PACKET_K_TILE * 128 // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[0], pl.Mem.Vec] = (
                    pl.tile.create([1, (W13_PACKET_K_TILE * 128 // 2)], pl.UINT8, target_memory=pl.Mem.Vec)
                )
                carrier_narrow_0 = pl.reshape(raw_narrow_0, [(W13_PACKET_K_TILE * 128 // 2)])
                output_bytes_narrow_0: pl.Tile[
                    [((W13_PACKET_K_TILE + 1) * 128)], pl.UINT8, pl.MemRef("w13_decoded_0"), pl.Mem.Vec,
                ] = pl.tile.create([((W13_PACKET_K_TILE + 1) * 128)], pl.UINT8, target_memory=pl.Mem.Vec)
                _expand_w13_e4_packet(carrier_narrow_0, output_bytes_narrow_0, low, high, 128)
                if packet_narrow_0 + W13_RAW_SLOTS < D // W13_PACKET_K_TILE:
                    refill_narrow_0: pl.Tile[
                        [1, (W13_PACKET_K_TILE * 128 // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[0], pl.Mem.Vec,
                    ] = pl.load(
                        flat_narrow, [base_narrow + packet_narrow_0 + W13_RAW_SLOTS, origin_narrow], [1, (W13_PACKET_K_TILE * 128 // 2)],
                        cache=pl.CachePolicy.NOT_ALLOC_DROP,
                    )
                nz_narrow_0: pl.Tile[
                    [W13_PACKET_K_TILE, 128 // 2], pl.BF16, pl.MemRef("w13_decoded_0"), pl.Mem.Vec,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                                fractal=512, compact=pl.CompactMode.row_plus_one),
                ] = pl.tile.create([W13_PACKET_K_TILE, 128 // 2], pl.BF16, target_memory=pl.Mem.Vec)
                if packet_narrow_0 >= 2 * W13_NZ_SLOTS:
                    pl.system.wait_intra_block(pl.cast(W13_WEIGHT_FREE + 0, pl.INT32), pipe=pl.PipeType.MTE3)
                if lane == 0:
                    weight_l1 = pl.tile.assemble(weight_l1, nz_narrow_0, [0, 0 * (W13_E4_LARGE_N_TILE // 2)])
                else:
                    weight_l1 = pl.tile.assemble(
                        weight_l1, nz_narrow_0, [0, W13_L1_LANE_COLUMNS // 2 + 0 * (W13_E4_LARGE_N_TILE // 2)],
                    )
                packet_narrow_1 = batch_narrow * W13_RAW_SLOTS + 1
                raw_narrow_1: pl.Tile[[1, (W13_PACKET_K_TILE * 128 // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[1], pl.Mem.Vec] = (
                    pl.tile.create([1, (W13_PACKET_K_TILE * 128 // 2)], pl.UINT8, target_memory=pl.Mem.Vec)
                )
                carrier_narrow_1 = pl.reshape(raw_narrow_1, [(W13_PACKET_K_TILE * 128 // 2)])
                output_bytes_narrow_1: pl.Tile[
                    [((W13_PACKET_K_TILE + 1) * 128)], pl.UINT8, pl.MemRef("w13_decoded_1"), pl.Mem.Vec,
                ] = pl.tile.create([((W13_PACKET_K_TILE + 1) * 128)], pl.UINT8, target_memory=pl.Mem.Vec)
                _expand_w13_e4_packet(carrier_narrow_1, output_bytes_narrow_1, low, high, 128)
                if packet_narrow_1 + W13_RAW_SLOTS < D // W13_PACKET_K_TILE:
                    refill_narrow_1: pl.Tile[
                        [1, (W13_PACKET_K_TILE * 128 // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[1], pl.Mem.Vec,
                    ] = pl.load(
                        flat_narrow, [base_narrow + packet_narrow_1 + W13_RAW_SLOTS, origin_narrow], [1, (W13_PACKET_K_TILE * 128 // 2)],
                        cache=pl.CachePolicy.NOT_ALLOC_DROP,
                    )
                nz_narrow_1: pl.Tile[
                    [W13_PACKET_K_TILE, 128 // 2], pl.BF16, pl.MemRef("w13_decoded_1"), pl.Mem.Vec,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                                fractal=512, compact=pl.CompactMode.row_plus_one),
                ] = pl.tile.create([W13_PACKET_K_TILE, 128 // 2], pl.BF16, target_memory=pl.Mem.Vec)
                if lane == 0:
                    weight_l1 = pl.tile.assemble(weight_l1, nz_narrow_1, [0, 1 * (W13_E4_LARGE_N_TILE // 2)])
                else:
                    weight_l1 = pl.tile.assemble(
                        weight_l1, nz_narrow_1, [0, W13_L1_LANE_COLUMNS // 2 + 1 * (W13_E4_LARGE_N_TILE // 2)],
                    )
                pl.system.set_intra_block(pl.cast(W13_WEIGHT_READY + 0, pl.INT32), pipe=pl.PipeType.MTE3)
                packet_narrow_2 = batch_narrow * W13_RAW_SLOTS + 2
                raw_narrow_2: pl.Tile[[1, (W13_PACKET_K_TILE * 128 // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[2], pl.Mem.Vec] = (
                    pl.tile.create([1, (W13_PACKET_K_TILE * 128 // 2)], pl.UINT8, target_memory=pl.Mem.Vec)
                )
                carrier_narrow_2 = pl.reshape(raw_narrow_2, [(W13_PACKET_K_TILE * 128 // 2)])
                output_bytes_narrow_2: pl.Tile[
                    [((W13_PACKET_K_TILE + 1) * 128)], pl.UINT8, pl.MemRef("w13_decoded_0"), pl.Mem.Vec,
                ] = pl.tile.create([((W13_PACKET_K_TILE + 1) * 128)], pl.UINT8, target_memory=pl.Mem.Vec)
                _expand_w13_e4_packet(carrier_narrow_2, output_bytes_narrow_2, low, high, 128)
                if packet_narrow_2 + W13_RAW_SLOTS < D // W13_PACKET_K_TILE:
                    refill_narrow_2: pl.Tile[
                        [1, (W13_PACKET_K_TILE * 128 // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[2], pl.Mem.Vec,
                    ] = pl.load(
                        flat_narrow, [base_narrow + packet_narrow_2 + W13_RAW_SLOTS, origin_narrow], [1, (W13_PACKET_K_TILE * 128 // 2)],
                        cache=pl.CachePolicy.NOT_ALLOC_DROP,
                    )
                nz_narrow_2: pl.Tile[
                    [W13_PACKET_K_TILE, 128 // 2], pl.BF16, pl.MemRef("w13_decoded_0"), pl.Mem.Vec,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                                fractal=512, compact=pl.CompactMode.row_plus_one),
                ] = pl.tile.create([W13_PACKET_K_TILE, 128 // 2], pl.BF16, target_memory=pl.Mem.Vec)
                if packet_narrow_2 >= 2 * W13_NZ_SLOTS:
                    pl.system.wait_intra_block(pl.cast(W13_WEIGHT_FREE + 1, pl.INT32), pipe=pl.PipeType.MTE3)
                if lane == 0:
                    weight_l1 = pl.tile.assemble(weight_l1, nz_narrow_2, [0, 2 * (W13_E4_LARGE_N_TILE // 2)])
                else:
                    weight_l1 = pl.tile.assemble(
                        weight_l1, nz_narrow_2, [0, W13_L1_LANE_COLUMNS // 2 + 2 * (W13_E4_LARGE_N_TILE // 2)],
                    )
                packet_narrow_3 = batch_narrow * W13_RAW_SLOTS + 3
                raw_narrow_3: pl.Tile[[1, (W13_PACKET_K_TILE * 128 // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[3], pl.Mem.Vec] = (
                    pl.tile.create([1, (W13_PACKET_K_TILE * 128 // 2)], pl.UINT8, target_memory=pl.Mem.Vec)
                )
                carrier_narrow_3 = pl.reshape(raw_narrow_3, [(W13_PACKET_K_TILE * 128 // 2)])
                output_bytes_narrow_3: pl.Tile[
                    [((W13_PACKET_K_TILE + 1) * 128)], pl.UINT8, pl.MemRef("w13_decoded_1"), pl.Mem.Vec,
                ] = pl.tile.create([((W13_PACKET_K_TILE + 1) * 128)], pl.UINT8, target_memory=pl.Mem.Vec)
                _expand_w13_e4_packet(carrier_narrow_3, output_bytes_narrow_3, low, high, 128)
                if packet_narrow_3 + W13_RAW_SLOTS < D // W13_PACKET_K_TILE:
                    refill_narrow_3: pl.Tile[
                        [1, (W13_PACKET_K_TILE * 128 // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[3], pl.Mem.Vec,
                    ] = pl.load(
                        flat_narrow, [base_narrow + packet_narrow_3 + W13_RAW_SLOTS, origin_narrow], [1, (W13_PACKET_K_TILE * 128 // 2)],
                        cache=pl.CachePolicy.NOT_ALLOC_DROP,
                    )
                nz_narrow_3: pl.Tile[
                    [W13_PACKET_K_TILE, 128 // 2], pl.BF16, pl.MemRef("w13_decoded_1"), pl.Mem.Vec,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                                fractal=512, compact=pl.CompactMode.row_plus_one),
                ] = pl.tile.create([W13_PACKET_K_TILE, 128 // 2], pl.BF16, target_memory=pl.Mem.Vec)
                if lane == 0:
                    weight_l1 = pl.tile.assemble(weight_l1, nz_narrow_3, [0, 3 * (W13_E4_LARGE_N_TILE // 2)])
                else:
                    weight_l1 = pl.tile.assemble(
                        weight_l1, nz_narrow_3, [0, W13_L1_LANE_COLUMNS // 2 + 3 * (W13_E4_LARGE_N_TILE // 2)],
                    )
                pl.system.set_intra_block(pl.cast(W13_WEIGHT_READY + 1, pl.INT32), pipe=pl.PipeType.MTE3)
            for stage in pl.unroll(W13_NZ_SLOTS):
                pl.system.wait_intra_block(pl.cast(W13_WEIGHT_FREE + stage, pl.INT32), pipe=pl.PipeType.MTE3)
            g_narrow, u_narrow = _w13_receive_pair(64)
            payload, backing = _w13_store_activation(g_narrow, u_narrow, payload, backing, slot, col + lane * 64, 64)
        elif panel < large_panels:
            col = panel * W13_E4_LARGE_N_TILE
            flat_large = pl.tensor.view(w13, [w13.shape[0] * 2 * (D // W13_PACKET_K_TILE), W2_K * W13_PACKET_K_TILE // 2], layout=pl.ND)
            base_large = (expert * 2 + lane) * (D // W13_PACKET_K_TILE)
            origin_large = col * (W13_PACKET_K_TILE // 2)
            initial_large_0: pl.Tile[[1, (W13_PACKET_K_TILE * W13_E4_LARGE_N_TILE // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[0], pl.Mem.Vec] = (
                pl.load(flat_large, [base_large + 0, origin_large], [1, (W13_PACKET_K_TILE * W13_E4_LARGE_N_TILE // 2)], cache=pl.CachePolicy.NOT_ALLOC_DROP)
            )
            initial_large_1: pl.Tile[[1, (W13_PACKET_K_TILE * W13_E4_LARGE_N_TILE // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[1], pl.Mem.Vec] = (
                pl.load(flat_large, [base_large + 1, origin_large], [1, (W13_PACKET_K_TILE * W13_E4_LARGE_N_TILE // 2)], cache=pl.CachePolicy.NOT_ALLOC_DROP)
            )
            initial_large_2: pl.Tile[[1, (W13_PACKET_K_TILE * W13_E4_LARGE_N_TILE // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[2], pl.Mem.Vec] = (
                pl.load(flat_large, [base_large + 2, origin_large], [1, (W13_PACKET_K_TILE * W13_E4_LARGE_N_TILE // 2)], cache=pl.CachePolicy.NOT_ALLOC_DROP)
            )
            initial_large_3: pl.Tile[[1, (W13_PACKET_K_TILE * W13_E4_LARGE_N_TILE // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[3], pl.Mem.Vec] = (
                pl.load(flat_large, [base_large + 3, origin_large], [1, (W13_PACKET_K_TILE * W13_E4_LARGE_N_TILE // 2)], cache=pl.CachePolicy.NOT_ALLOC_DROP)
            )
            for batch_large in pl.range((D // W13_PACKET_K_TILE) // W13_RAW_SLOTS):
                packet_large_0 = batch_large * W13_RAW_SLOTS + 0
                raw_large_0: pl.Tile[[1, (W13_PACKET_K_TILE * W13_E4_LARGE_N_TILE // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[0], pl.Mem.Vec] = (
                    pl.tile.create([1, (W13_PACKET_K_TILE * W13_E4_LARGE_N_TILE // 2)], pl.UINT8, target_memory=pl.Mem.Vec)
                )
                carrier_large_0 = pl.reshape(raw_large_0, [(W13_PACKET_K_TILE * W13_E4_LARGE_N_TILE // 2)])
                output_bytes_large_0: pl.Tile[
                    [((W13_PACKET_K_TILE + 1) * W13_E4_LARGE_N_TILE)], pl.UINT8, pl.MemRef("w13_decoded_0"), pl.Mem.Vec,
                ] = pl.tile.create([((W13_PACKET_K_TILE + 1) * W13_E4_LARGE_N_TILE)], pl.UINT8, target_memory=pl.Mem.Vec)
                _expand_w13_e4_packet(carrier_large_0, output_bytes_large_0,
                                      low, high, W13_E4_LARGE_N_TILE)
                if packet_large_0 + W13_RAW_SLOTS < D // W13_PACKET_K_TILE:
                    refill_large_0: pl.Tile[
                        [1, (W13_PACKET_K_TILE * W13_E4_LARGE_N_TILE // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[0], pl.Mem.Vec,
                    ] = pl.load(
                        flat_large, [base_large + packet_large_0 + W13_RAW_SLOTS, origin_large], [1, (W13_PACKET_K_TILE * W13_E4_LARGE_N_TILE // 2)],
                        cache=pl.CachePolicy.NOT_ALLOC_DROP,
                    )
                nz_large_0: pl.Tile[
                    [W13_PACKET_K_TILE, W13_E4_LARGE_N_TILE // 2], pl.BF16, pl.MemRef("w13_decoded_0"), pl.Mem.Vec,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                                fractal=512, compact=pl.CompactMode.row_plus_one),
                ] = pl.tile.create([W13_PACKET_K_TILE, W13_E4_LARGE_N_TILE // 2], pl.BF16, target_memory=pl.Mem.Vec)
                if packet_large_0 >= 2 * W13_NZ_SLOTS:
                    pl.system.wait_intra_block(pl.cast(W13_WEIGHT_FREE + 0, pl.INT32), pipe=pl.PipeType.MTE3)
                if lane == 0:
                    weight_l1 = pl.tile.assemble(weight_l1, nz_large_0, [0, 0 * (W13_E4_LARGE_N_TILE // 2)])
                else:
                    weight_l1 = pl.tile.assemble(
                        weight_l1, nz_large_0, [0, W13_L1_LANE_COLUMNS // 2 + 0 * (W13_E4_LARGE_N_TILE // 2)],
                    )
                packet_large_1 = batch_large * W13_RAW_SLOTS + 1
                raw_large_1: pl.Tile[[1, (W13_PACKET_K_TILE * W13_E4_LARGE_N_TILE // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[1], pl.Mem.Vec] = (
                    pl.tile.create([1, (W13_PACKET_K_TILE * W13_E4_LARGE_N_TILE // 2)], pl.UINT8, target_memory=pl.Mem.Vec)
                )
                carrier_large_1 = pl.reshape(raw_large_1, [(W13_PACKET_K_TILE * W13_E4_LARGE_N_TILE // 2)])
                output_bytes_large_1: pl.Tile[
                    [((W13_PACKET_K_TILE + 1) * W13_E4_LARGE_N_TILE)], pl.UINT8, pl.MemRef("w13_decoded_1"), pl.Mem.Vec,
                ] = pl.tile.create([((W13_PACKET_K_TILE + 1) * W13_E4_LARGE_N_TILE)], pl.UINT8, target_memory=pl.Mem.Vec)
                _expand_w13_e4_packet(carrier_large_1, output_bytes_large_1,
                                      low, high, W13_E4_LARGE_N_TILE)
                if packet_large_1 + W13_RAW_SLOTS < D // W13_PACKET_K_TILE:
                    refill_large_1: pl.Tile[
                        [1, (W13_PACKET_K_TILE * W13_E4_LARGE_N_TILE // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[1], pl.Mem.Vec,
                    ] = pl.load(
                        flat_large, [base_large + packet_large_1 + W13_RAW_SLOTS, origin_large], [1, (W13_PACKET_K_TILE * W13_E4_LARGE_N_TILE // 2)],
                        cache=pl.CachePolicy.NOT_ALLOC_DROP,
                    )
                nz_large_1: pl.Tile[
                    [W13_PACKET_K_TILE, W13_E4_LARGE_N_TILE // 2], pl.BF16, pl.MemRef("w13_decoded_1"), pl.Mem.Vec,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                                fractal=512, compact=pl.CompactMode.row_plus_one),
                ] = pl.tile.create([W13_PACKET_K_TILE, W13_E4_LARGE_N_TILE // 2], pl.BF16, target_memory=pl.Mem.Vec)
                if lane == 0:
                    weight_l1 = pl.tile.assemble(weight_l1, nz_large_1, [0, 1 * (W13_E4_LARGE_N_TILE // 2)])
                else:
                    weight_l1 = pl.tile.assemble(
                        weight_l1, nz_large_1, [0, W13_L1_LANE_COLUMNS // 2 + 1 * (W13_E4_LARGE_N_TILE // 2)],
                    )
                pl.system.set_intra_block(pl.cast(W13_WEIGHT_READY + 0, pl.INT32), pipe=pl.PipeType.MTE3)
                packet_large_2 = batch_large * W13_RAW_SLOTS + 2
                raw_large_2: pl.Tile[[1, (W13_PACKET_K_TILE * W13_E4_LARGE_N_TILE // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[2], pl.Mem.Vec] = (
                    pl.tile.create([1, (W13_PACKET_K_TILE * W13_E4_LARGE_N_TILE // 2)], pl.UINT8, target_memory=pl.Mem.Vec)
                )
                carrier_large_2 = pl.reshape(raw_large_2, [(W13_PACKET_K_TILE * W13_E4_LARGE_N_TILE // 2)])
                output_bytes_large_2: pl.Tile[
                    [((W13_PACKET_K_TILE + 1) * W13_E4_LARGE_N_TILE)], pl.UINT8, pl.MemRef("w13_decoded_0"), pl.Mem.Vec,
                ] = pl.tile.create([((W13_PACKET_K_TILE + 1) * W13_E4_LARGE_N_TILE)], pl.UINT8, target_memory=pl.Mem.Vec)
                _expand_w13_e4_packet(carrier_large_2, output_bytes_large_2,
                                      low, high, W13_E4_LARGE_N_TILE)
                if packet_large_2 + W13_RAW_SLOTS < D // W13_PACKET_K_TILE:
                    refill_large_2: pl.Tile[
                        [1, (W13_PACKET_K_TILE * W13_E4_LARGE_N_TILE // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[2], pl.Mem.Vec,
                    ] = pl.load(
                        flat_large, [base_large + packet_large_2 + W13_RAW_SLOTS, origin_large], [1, (W13_PACKET_K_TILE * W13_E4_LARGE_N_TILE // 2)],
                        cache=pl.CachePolicy.NOT_ALLOC_DROP,
                    )
                nz_large_2: pl.Tile[
                    [W13_PACKET_K_TILE, W13_E4_LARGE_N_TILE // 2], pl.BF16, pl.MemRef("w13_decoded_0"), pl.Mem.Vec,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                                fractal=512, compact=pl.CompactMode.row_plus_one),
                ] = pl.tile.create([W13_PACKET_K_TILE, W13_E4_LARGE_N_TILE // 2], pl.BF16, target_memory=pl.Mem.Vec)
                if packet_large_2 >= 2 * W13_NZ_SLOTS:
                    pl.system.wait_intra_block(pl.cast(W13_WEIGHT_FREE + 1, pl.INT32), pipe=pl.PipeType.MTE3)
                if lane == 0:
                    weight_l1 = pl.tile.assemble(weight_l1, nz_large_2, [0, 2 * (W13_E4_LARGE_N_TILE // 2)])
                else:
                    weight_l1 = pl.tile.assemble(
                        weight_l1, nz_large_2, [0, W13_L1_LANE_COLUMNS // 2 + 2 * (W13_E4_LARGE_N_TILE // 2)],
                    )
                packet_large_3 = batch_large * W13_RAW_SLOTS + 3
                raw_large_3: pl.Tile[[1, (W13_PACKET_K_TILE * W13_E4_LARGE_N_TILE // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[3], pl.Mem.Vec] = (
                    pl.tile.create([1, (W13_PACKET_K_TILE * W13_E4_LARGE_N_TILE // 2)], pl.UINT8, target_memory=pl.Mem.Vec)
                )
                carrier_large_3 = pl.reshape(raw_large_3, [(W13_PACKET_K_TILE * W13_E4_LARGE_N_TILE // 2)])
                output_bytes_large_3: pl.Tile[
                    [((W13_PACKET_K_TILE + 1) * W13_E4_LARGE_N_TILE)], pl.UINT8, pl.MemRef("w13_decoded_1"), pl.Mem.Vec,
                ] = pl.tile.create([((W13_PACKET_K_TILE + 1) * W13_E4_LARGE_N_TILE)], pl.UINT8, target_memory=pl.Mem.Vec)
                _expand_w13_e4_packet(carrier_large_3, output_bytes_large_3,
                                      low, high, W13_E4_LARGE_N_TILE)
                if packet_large_3 + W13_RAW_SLOTS < D // W13_PACKET_K_TILE:
                    refill_large_3: pl.Tile[
                        [1, (W13_PACKET_K_TILE * W13_E4_LARGE_N_TILE // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[3], pl.Mem.Vec,
                    ] = pl.load(
                        flat_large, [base_large + packet_large_3 + W13_RAW_SLOTS, origin_large], [1, (W13_PACKET_K_TILE * W13_E4_LARGE_N_TILE // 2)],
                        cache=pl.CachePolicy.NOT_ALLOC_DROP,
                    )
                nz_large_3: pl.Tile[
                    [W13_PACKET_K_TILE, W13_E4_LARGE_N_TILE // 2], pl.BF16, pl.MemRef("w13_decoded_1"), pl.Mem.Vec,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                                fractal=512, compact=pl.CompactMode.row_plus_one),
                ] = pl.tile.create([W13_PACKET_K_TILE, W13_E4_LARGE_N_TILE // 2], pl.BF16, target_memory=pl.Mem.Vec)
                if lane == 0:
                    weight_l1 = pl.tile.assemble(weight_l1, nz_large_3, [0, 3 * (W13_E4_LARGE_N_TILE // 2)])
                else:
                    weight_l1 = pl.tile.assemble(
                        weight_l1, nz_large_3, [0, W13_L1_LANE_COLUMNS // 2 + 3 * (W13_E4_LARGE_N_TILE // 2)],
                    )
                pl.system.set_intra_block(pl.cast(W13_WEIGHT_READY + 1, pl.INT32), pipe=pl.PipeType.MTE3)
            for stage in pl.unroll(W13_NZ_SLOTS):
                pl.system.wait_intra_block(pl.cast(W13_WEIGHT_FREE + stage, pl.INT32), pipe=pl.PipeType.MTE3)
            main_g, main_u = _w13_receive_pair(W13_LEFT_N_TILE)
            if lane == 0:
                # Drain the second window without evaluating its duplicate columns.
                drop_g = pl.system.tpop_from_aic(shape=[T_PAD, W13_TAIL_N_TILE], dtype=pl.FP32, split=2, id=1)
                pl.system.tfree_to_aic(drop_g, id=1)
                drop_u = pl.system.tpop_from_aic(shape=[T_PAD, W13_TAIL_N_TILE], dtype=pl.FP32, split=2, id=1)
                pl.system.tfree_to_aic(drop_u, id=1)
                payload, backing = _w13_store_activation(
                    main_g, main_u, payload, backing, slot, col, W13_LEFT_N_TILE,
                )
            else:
                tail_g, tail_u = _w13_receive_pair(W13_TAIL_N_TILE)
                right_g = pl.tile.create([T_PAD, W13_WIDE_N_TILE // 2], pl.BF16, target_memory=pl.Mem.Vec)
                right_u = pl.tile.create([T_PAD, W13_WIDE_N_TILE // 2], pl.BF16, target_memory=pl.Mem.Vec)
                right_g = pl.tile.assemble(right_g, main_g, [0, 0])
                right_u = pl.tile.assemble(right_u, main_u, [0, 0])
                right_g = pl.tile.assemble(right_g, tail_g, [0, W13_LEFT_N_TILE])
                right_u = pl.tile.assemble(right_u, tail_u, [0, W13_LEFT_N_TILE])
                payload, backing = _w13_store_activation(
                    right_g, right_u, payload, backing, slot, col + W13_LEFT_N_TILE, W13_WIDE_N_TILE // 2,
                )
        else:
            offset = panel - large_panels
            col = large_panels * W13_E4_LARGE_N_TILE + offset * W13_E4_SMALL_N_TILE
            flat_small = pl.tensor.view(w13, [w13.shape[0] * 2 * (D // W13_PACKET_K_TILE), W2_K * W13_PACKET_K_TILE // 2], layout=pl.ND)
            base_small = (expert * 2 + lane) * (D // W13_PACKET_K_TILE)
            origin_small = col * (W13_PACKET_K_TILE // 2)
            initial_small_0: pl.Tile[[1, (W13_PACKET_K_TILE * W13_E4_SMALL_N_TILE // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[0], pl.Mem.Vec] = (
                pl.load(flat_small, [base_small + 0, origin_small], [1, (W13_PACKET_K_TILE * W13_E4_SMALL_N_TILE // 2)], cache=pl.CachePolicy.NOT_ALLOC_DROP)
            )
            initial_small_1: pl.Tile[[1, (W13_PACKET_K_TILE * W13_E4_SMALL_N_TILE // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[1], pl.Mem.Vec] = (
                pl.load(flat_small, [base_small + 1, origin_small], [1, (W13_PACKET_K_TILE * W13_E4_SMALL_N_TILE // 2)], cache=pl.CachePolicy.NOT_ALLOC_DROP)
            )
            initial_small_2: pl.Tile[[1, (W13_PACKET_K_TILE * W13_E4_SMALL_N_TILE // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[2], pl.Mem.Vec] = (
                pl.load(flat_small, [base_small + 2, origin_small], [1, (W13_PACKET_K_TILE * W13_E4_SMALL_N_TILE // 2)], cache=pl.CachePolicy.NOT_ALLOC_DROP)
            )
            initial_small_3: pl.Tile[[1, (W13_PACKET_K_TILE * W13_E4_SMALL_N_TILE // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[3], pl.Mem.Vec] = (
                pl.load(flat_small, [base_small + 3, origin_small], [1, (W13_PACKET_K_TILE * W13_E4_SMALL_N_TILE // 2)], cache=pl.CachePolicy.NOT_ALLOC_DROP)
            )
            for batch_small in pl.range((D // W13_PACKET_K_TILE) // W13_RAW_SLOTS):
                packet_small_0 = batch_small * W13_RAW_SLOTS + 0
                raw_small_0: pl.Tile[[1, (W13_PACKET_K_TILE * W13_E4_SMALL_N_TILE // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[0], pl.Mem.Vec] = (
                    pl.tile.create([1, (W13_PACKET_K_TILE * W13_E4_SMALL_N_TILE // 2)], pl.UINT8, target_memory=pl.Mem.Vec)
                )
                carrier_small_0 = pl.reshape(raw_small_0, [(W13_PACKET_K_TILE * W13_E4_SMALL_N_TILE // 2)])
                output_bytes_small_0: pl.Tile[
                    [((W13_PACKET_K_TILE + 1) * W13_E4_SMALL_N_TILE)], pl.UINT8, pl.MemRef("w13_decoded_0"), pl.Mem.Vec,
                ] = pl.tile.create([((W13_PACKET_K_TILE + 1) * W13_E4_SMALL_N_TILE)], pl.UINT8, target_memory=pl.Mem.Vec)
                _expand_w13_e4_packet(carrier_small_0, output_bytes_small_0,
                                      low, high, W13_E4_SMALL_N_TILE)
                if packet_small_0 + W13_RAW_SLOTS < D // W13_PACKET_K_TILE:
                    refill_small_0: pl.Tile[
                        [1, (W13_PACKET_K_TILE * W13_E4_SMALL_N_TILE // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[0], pl.Mem.Vec,
                    ] = pl.load(
                        flat_small, [base_small + packet_small_0 + W13_RAW_SLOTS, origin_small], [1, (W13_PACKET_K_TILE * W13_E4_SMALL_N_TILE // 2)],
                        cache=pl.CachePolicy.NOT_ALLOC_DROP,
                    )
                nz_small_0: pl.Tile[
                    [W13_PACKET_K_TILE, W13_E4_SMALL_N_TILE // 2], pl.BF16, pl.MemRef("w13_decoded_0"), pl.Mem.Vec,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                                fractal=512, compact=pl.CompactMode.row_plus_one),
                ] = pl.tile.create([W13_PACKET_K_TILE, W13_E4_SMALL_N_TILE // 2], pl.BF16, target_memory=pl.Mem.Vec)
                if packet_small_0 >= 2 * W13_NZ_SLOTS:
                    pl.system.wait_intra_block(pl.cast(W13_WEIGHT_FREE + 0, pl.INT32), pipe=pl.PipeType.MTE3)
                if lane == 0:
                    weight_l1 = pl.tile.assemble(weight_l1, nz_small_0, [0, 0 * (W13_E4_LARGE_N_TILE // 2)])
                else:
                    weight_l1 = pl.tile.assemble(
                        weight_l1, nz_small_0, [0, W13_L1_LANE_COLUMNS // 2 + 0 * (W13_E4_LARGE_N_TILE // 2)],
                    )
                packet_small_1 = batch_small * W13_RAW_SLOTS + 1
                raw_small_1: pl.Tile[[1, (W13_PACKET_K_TILE * W13_E4_SMALL_N_TILE // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[1], pl.Mem.Vec] = (
                    pl.tile.create([1, (W13_PACKET_K_TILE * W13_E4_SMALL_N_TILE // 2)], pl.UINT8, target_memory=pl.Mem.Vec)
                )
                carrier_small_1 = pl.reshape(raw_small_1, [(W13_PACKET_K_TILE * W13_E4_SMALL_N_TILE // 2)])
                output_bytes_small_1: pl.Tile[
                    [((W13_PACKET_K_TILE + 1) * W13_E4_SMALL_N_TILE)], pl.UINT8, pl.MemRef("w13_decoded_1"), pl.Mem.Vec,
                ] = pl.tile.create([((W13_PACKET_K_TILE + 1) * W13_E4_SMALL_N_TILE)], pl.UINT8, target_memory=pl.Mem.Vec)
                _expand_w13_e4_packet(carrier_small_1, output_bytes_small_1,
                                      low, high, W13_E4_SMALL_N_TILE)
                if packet_small_1 + W13_RAW_SLOTS < D // W13_PACKET_K_TILE:
                    refill_small_1: pl.Tile[
                        [1, (W13_PACKET_K_TILE * W13_E4_SMALL_N_TILE // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[1], pl.Mem.Vec,
                    ] = pl.load(
                        flat_small, [base_small + packet_small_1 + W13_RAW_SLOTS, origin_small], [1, (W13_PACKET_K_TILE * W13_E4_SMALL_N_TILE // 2)],
                        cache=pl.CachePolicy.NOT_ALLOC_DROP,
                    )
                nz_small_1: pl.Tile[
                    [W13_PACKET_K_TILE, W13_E4_SMALL_N_TILE // 2], pl.BF16, pl.MemRef("w13_decoded_1"), pl.Mem.Vec,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                                fractal=512, compact=pl.CompactMode.row_plus_one),
                ] = pl.tile.create([W13_PACKET_K_TILE, W13_E4_SMALL_N_TILE // 2], pl.BF16, target_memory=pl.Mem.Vec)
                if lane == 0:
                    weight_l1 = pl.tile.assemble(weight_l1, nz_small_1, [0, 1 * (W13_E4_LARGE_N_TILE // 2)])
                else:
                    weight_l1 = pl.tile.assemble(
                        weight_l1, nz_small_1, [0, W13_L1_LANE_COLUMNS // 2 + 1 * (W13_E4_LARGE_N_TILE // 2)],
                    )
                pl.system.set_intra_block(pl.cast(W13_WEIGHT_READY + 0, pl.INT32), pipe=pl.PipeType.MTE3)
                packet_small_2 = batch_small * W13_RAW_SLOTS + 2
                raw_small_2: pl.Tile[[1, (W13_PACKET_K_TILE * W13_E4_SMALL_N_TILE // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[2], pl.Mem.Vec] = (
                    pl.tile.create([1, (W13_PACKET_K_TILE * W13_E4_SMALL_N_TILE // 2)], pl.UINT8, target_memory=pl.Mem.Vec)
                )
                carrier_small_2 = pl.reshape(raw_small_2, [(W13_PACKET_K_TILE * W13_E4_SMALL_N_TILE // 2)])
                output_bytes_small_2: pl.Tile[
                    [((W13_PACKET_K_TILE + 1) * W13_E4_SMALL_N_TILE)], pl.UINT8, pl.MemRef("w13_decoded_0"), pl.Mem.Vec,
                ] = pl.tile.create([((W13_PACKET_K_TILE + 1) * W13_E4_SMALL_N_TILE)], pl.UINT8, target_memory=pl.Mem.Vec)
                _expand_w13_e4_packet(carrier_small_2, output_bytes_small_2,
                                      low, high, W13_E4_SMALL_N_TILE)
                if packet_small_2 + W13_RAW_SLOTS < D // W13_PACKET_K_TILE:
                    refill_small_2: pl.Tile[
                        [1, (W13_PACKET_K_TILE * W13_E4_SMALL_N_TILE // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[2], pl.Mem.Vec,
                    ] = pl.load(
                        flat_small, [base_small + packet_small_2 + W13_RAW_SLOTS, origin_small], [1, (W13_PACKET_K_TILE * W13_E4_SMALL_N_TILE // 2)],
                        cache=pl.CachePolicy.NOT_ALLOC_DROP,
                    )
                nz_small_2: pl.Tile[
                    [W13_PACKET_K_TILE, W13_E4_SMALL_N_TILE // 2], pl.BF16, pl.MemRef("w13_decoded_0"), pl.Mem.Vec,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                                fractal=512, compact=pl.CompactMode.row_plus_one),
                ] = pl.tile.create([W13_PACKET_K_TILE, W13_E4_SMALL_N_TILE // 2], pl.BF16, target_memory=pl.Mem.Vec)
                if packet_small_2 >= 2 * W13_NZ_SLOTS:
                    pl.system.wait_intra_block(pl.cast(W13_WEIGHT_FREE + 1, pl.INT32), pipe=pl.PipeType.MTE3)
                if lane == 0:
                    weight_l1 = pl.tile.assemble(weight_l1, nz_small_2, [0, 2 * (W13_E4_LARGE_N_TILE // 2)])
                else:
                    weight_l1 = pl.tile.assemble(
                        weight_l1, nz_small_2, [0, W13_L1_LANE_COLUMNS // 2 + 2 * (W13_E4_LARGE_N_TILE // 2)],
                    )
                packet_small_3 = batch_small * W13_RAW_SLOTS + 3
                raw_small_3: pl.Tile[[1, (W13_PACKET_K_TILE * W13_E4_SMALL_N_TILE // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[3], pl.Mem.Vec] = (
                    pl.tile.create([1, (W13_PACKET_K_TILE * W13_E4_SMALL_N_TILE // 2)], pl.UINT8, target_memory=pl.Mem.Vec)
                )
                carrier_small_3 = pl.reshape(raw_small_3, [(W13_PACKET_K_TILE * W13_E4_SMALL_N_TILE // 2)])
                output_bytes_small_3: pl.Tile[
                    [((W13_PACKET_K_TILE + 1) * W13_E4_SMALL_N_TILE)], pl.UINT8, pl.MemRef("w13_decoded_1"), pl.Mem.Vec,
                ] = pl.tile.create([((W13_PACKET_K_TILE + 1) * W13_E4_SMALL_N_TILE)], pl.UINT8, target_memory=pl.Mem.Vec)
                _expand_w13_e4_packet(carrier_small_3, output_bytes_small_3,
                                      low, high, W13_E4_SMALL_N_TILE)
                if packet_small_3 + W13_RAW_SLOTS < D // W13_PACKET_K_TILE:
                    refill_small_3: pl.Tile[
                        [1, (W13_PACKET_K_TILE * W13_E4_SMALL_N_TILE // 2)], pl.UINT8, pl.MemRef("w13_raw", slots=W13_RAW_SLOTS)[3], pl.Mem.Vec,
                    ] = pl.load(
                        flat_small, [base_small + packet_small_3 + W13_RAW_SLOTS, origin_small], [1, (W13_PACKET_K_TILE * W13_E4_SMALL_N_TILE // 2)],
                        cache=pl.CachePolicy.NOT_ALLOC_DROP,
                    )
                nz_small_3: pl.Tile[
                    [W13_PACKET_K_TILE, W13_E4_SMALL_N_TILE // 2], pl.BF16, pl.MemRef("w13_decoded_1"), pl.Mem.Vec,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                                fractal=512, compact=pl.CompactMode.row_plus_one),
                ] = pl.tile.create([W13_PACKET_K_TILE, W13_E4_SMALL_N_TILE // 2], pl.BF16, target_memory=pl.Mem.Vec)
                if lane == 0:
                    weight_l1 = pl.tile.assemble(weight_l1, nz_small_3, [0, 3 * (W13_E4_LARGE_N_TILE // 2)])
                else:
                    weight_l1 = pl.tile.assemble(
                        weight_l1, nz_small_3, [0, W13_L1_LANE_COLUMNS // 2 + 3 * (W13_E4_LARGE_N_TILE // 2)],
                    )
                pl.system.set_intra_block(pl.cast(W13_WEIGHT_READY + 1, pl.INT32), pipe=pl.PipeType.MTE3)
            for stage in pl.unroll(W13_NZ_SLOTS):
                pl.system.wait_intra_block(pl.cast(W13_WEIGHT_FREE + stage, pl.INT32), pipe=pl.PipeType.MTE3)
            small_g, small_u = _w13_receive_pair(W13_LEFT_N_TILE)
            payload, backing = _w13_store_activation(
                small_g, small_u, payload, backing, slot, col + lane * W13_LEFT_N_TILE, W13_LEFT_N_TILE,
            )
    return payload, backing


@pl.jit.incore(level=pl.Level.AIV)
def _expert_w13_wide_vector(
    x: pl.Tensor, sx: pl.Tensor, w13: pl.Tensor, s13: pl.Tensor, ids: pl.Tensor, count: pl.Tensor,
    payload: pl.Out[pl.Tensor], backing: pl.Out[pl.Tensor],
):
    pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
    peer = pl.system.import_peer_buffer(name="w13_wide_weights", peer_func="_expert_w13_wide_cube")
    weight_l1 = pl.tile.bind_reserved_mat(peer, [W13_PACKET_K_TILE, W13_L1_COLUMNS // 2], pl.BF16)
    ring = pl.system.reserve_buffer(name="w13_wide_result", size=W13_WIDE_RESULT_RING)
    return _expert_w13_wide_vector_body(
        weight_l1, ring, ring, W13_WIDE_RESULT_SLOT, False, x, sx, w13, s13, ids, count, payload, backing,
    )


@pl.jit.incore(level=pl.Level.AIV)
def _draft_w13_wide_vector(
    x: pl.Tensor, sx: pl.Tensor, w13: pl.Tensor, s13: pl.Tensor, ids: pl.Tensor, count: pl.Tensor,
    payload: pl.Out[pl.Tensor], backing: pl.Out[pl.Tensor],
):
    pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
    peer = pl.system.import_peer_buffer(name="draft_w13_wide_weights", peer_func="_draft_w13_wide_cube")
    weight_l1 = pl.tile.bind_reserved_mat(peer, [W13_PACKET_K_TILE, W13_L1_COLUMNS // 2], pl.BF16)
    ring = pl.system.reserve_buffer(name="draft_w13_wide_result", size=W13_DRAFT_RESULT_RING)
    short_ring = pl.system.reserve_buffer(name="draft_short_result", size=W13_DRAFT_SHORT_RESULT_RING)
    return _expert_w13_wide_vector_body(
        weight_l1, ring, short_ring, W13_DRAFT_RESULT_SLOT, True, x, sx, w13, s13, ids, count, payload, backing,
    )


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _expert_w13_wide_group(
    x: pl.Tensor, sx: pl.Tensor, w13: pl.Tensor, s13: pl.Tensor, ids: pl.Tensor, count: pl.Tensor,
    payload: pl.Out[pl.Tensor], backing: pl.Out[pl.Tensor],
):
    payload, backing = _expert_w13_wide_cube(x, sx, w13, s13, ids, count, payload, backing)
    payload, backing = _expert_w13_wide_vector(x, sx, w13, s13, ids, count, payload, backing)
    return payload, backing


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _draft_w13_wide_group(
    x: pl.Tensor, sx: pl.Tensor, w13: pl.Tensor, s13: pl.Tensor, ids: pl.Tensor, count: pl.Tensor,
    payload: pl.Out[pl.Tensor], backing: pl.Out[pl.Tensor],
):
    payload, backing = _draft_w13_wide_cube(x, sx, w13, s13, ids, count, payload, backing)
    payload, backing = _draft_w13_wide_vector(x, sx, w13, s13, ids, count, payload, backing)
    return payload, backing


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _expert_w13_strip_group(
    x: pl.Tensor, sx: pl.Tensor, w13: pl.Tensor, s13: pl.Tensor, ids: pl.Tensor, count: pl.Tensor,
    payload: pl.Out[pl.Tensor], backing: pl.Out[pl.Tensor],
):
    payload, backing = _expert_w13_cube(x, sx, w13, s13, ids, count, payload, backing)
    payload, backing = _expert_w13_vector(x, sx, w13, s13, ids, count, payload, backing)
    return payload, backing


expert_w13_swiglu = _expert_w13_wide_group if W13_WIDE_ENABLED else _expert_w13_strip_group
draft_expert_w13_swiglu = _draft_w13_wide_group if W13_WIDE_ENABLED else _expert_w13_strip_group


@pl.jit.inline(auto_scope=False)
def _routed_w2_scale_view(
    s2: pl.Tensor, ids: pl.Tensor, slot: pl.Scalar[pl.INDEX], col: pl.Scalar[pl.INDEX],
):
    expert = pl.cast(pl.read(ids, [0, slot]), pl.INDEX)
    width = W2_K // MX_GROUP
    flat = pl.tensor.view(s2, [s2.shape[0] * s2.shape[1]], layout=pl.ND)
    panel = pl.tensor.view(flat, [width * W2_N], offsets=[expert * s2.shape[1] + col * width])
    return pl.tensor.view(panel, [width, W2_N], layout=pl.MX_B_NN)


@pl.jit.inline(auto_scope=False)
def _project_prefetched_w2(
    a: pl.Tile[[T_PAD, W2_K], pl.FP8E4M3FN, pl.Mem.Mat],
    sa: pl.Tile[[T_PAD, W2_K // MX_GROUP], pl.FP8E8M0, pl.Mem.Mat],
    sb: pl.Tile[[W2_K // MX_GROUP, W2_N], pl.FP8E8M0, pl.Mem.Mat],
    bank: pl.constexpr,
):
    nz = pl.system.tpop_from_aiv(shape=[W2_N, W2_PACKET], dtype=pl.FP8E4M3FN, split=2, id=0)
    zn = pl.tile.transpose_view(nz)
    a0 = pl.tile.extract(a, 0, 0, [T_PAD, W2_PACKET], target_memory=pl.Mem.Left)
    sa0 = pl.tile.extract(sa, 0, 0, [T_PAD, W2_PACKET // MX_GROUP], target_memory=pl.Mem.LeftScale)
    b0 = pl.tile.extract(zn, 0, 0, [W2_PACKET, W2_N], target_memory=pl.Mem.Right)
    sb0 = pl.tile.extract(sb, 0, 0, [W2_PACKET // MX_GROUP, W2_N], target_memory=pl.Mem.RightScale)
    acc: pl.Tile[[T_PAD, W2_N], pl.FP32, pl.MemRef("w2_acc", slots=2)[bank], pl.Mem.Acc] = pl.matmul_mx(a0, sa0, b0, sb0)
    pl.system.tfree_to_aiv(nz, id=0)
    for packet in pl.range(W2_PACKET, W2_K, W2_PACKET):
        nz = pl.system.tpop_from_aiv(shape=[W2_N, W2_PACKET], dtype=pl.FP8E4M3FN, split=2, id=0)
        zn = pl.tile.transpose_view(nz)
        local_a = pl.tile.extract(a, 0, packet, [T_PAD, W2_PACKET], target_memory=pl.Mem.Left)
        scale_a = pl.tile.extract(sa, 0, packet // MX_GROUP, [T_PAD, W2_PACKET // MX_GROUP], target_memory=pl.Mem.LeftScale)
        local_b = pl.tile.extract(zn, 0, 0, [W2_PACKET, W2_N], target_memory=pl.Mem.Right)
        scale_b = pl.tile.extract(sb, packet // MX_GROUP, 0, [W2_PACKET // MX_GROUP, W2_N], target_memory=pl.Mem.RightScale)
        acc = pl.matmul_mx_acc(acc, local_a, scale_a, local_b, scale_b)
        pl.system.tfree_to_aiv(nz, id=0)
    pl.system.tpush_to_aiv(acc, split=1, id=1)


@pl.jit.incore(level=pl.Level.AIC)
def _expert_w2_cube(
    payload: pl.Tensor, sx: pl.Tensor, w2: pl.Tensor, s2: pl.Tensor, ids: pl.Tensor, count: pl.Tensor,
    coeff: pl.Tensor, shared_x: pl.Tensor, shared_sx: pl.Tensor,
    shared_w: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ], shared_sw: pl.Tensor, partial: pl.Out[pl.Tensor],
):
    pl.func_attr({"split_aiv": True})
    ring = pl.system.reserve_buffer(name="w2_weights", size=W2_WEIGHT_RING)
    peer = pl.system.import_peer_buffer(name="w2_result", peer_func="_expert_w2_vector")
    pl.system.aic_initialize_pipe(v2c_consumer_buf=ring, dir_mask=2, slot_size=W2_SLOT, slot_num=W2_WEIGHT_SLOTS, id=0)
    pl.system.aic_initialize_pipe(peer, dir_mask=1, slot_size=W2_RESULT, slot_num=2, id=1)
    pl.system.set_intra_block(CUBE_READY, pipe=pl.PipeType.MTE1, core_type=pl.KernelType.AIC)
    pl.system.set_intra_block(CUBE_READY + 16, pipe=pl.PipeType.MTE1, core_type=pl.KernelType.AIC)
    for panel in pl.range(pl.tile.get_block_idx(), ROUTED_W2_PANELS, pl.tile.get_block_num()):
        col = panel * W2_N
        shared = mx_projection_tile(
            shared_x, shared_sx, shared_w, shared_sw, 0, 0, col, SHARED_W2_K, 64, W2_N,
            banks=1, batched_nz=False, scale_slot=0,
        )
        pl.system.tpush_to_aiv(shared, split=1, id=1)
        zz = pl.tensor.view(sx, [sx.shape[0] * T_PAD, W2_K // MX_GROUP], layout=pl.MX_A_ZZ)
        used = pl.read(count, [0])
        if W2_N == 160:
            if used > 0:
                first_scale = _routed_w2_scale_view(s2, ids, pl.cast(0, pl.INDEX), col)
                a_even = pl.load(
                    payload, [0, 0], [T_PAD, W2_K], target_memory=pl.Mem.Mat,
                )
                sa_even = pl.load(
                    zz, [0, 0], [T_PAD, W2_K // MX_GROUP], target_memory=pl.Mem.Mat,
                )
                sb_even = pl.load(
                    first_scale, [0, 0], [W2_K // MX_GROUP, W2_N], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_DROP,
                )
                paired = used // 2 * 2
                for slot in pl.range(0, paired, 2):
                    row_odd = (slot + 1) * T_PAD
                    odd_scale = _routed_w2_scale_view(s2, ids, slot + 1, col)
                    a_odd = pl.load(payload, [row_odd, 0], [T_PAD, W2_K], target_memory=pl.Mem.Mat)
                    sa_odd = pl.load(zz, [row_odd, 0], [T_PAD, W2_K // MX_GROUP], target_memory=pl.Mem.Mat)
                    sb_odd = pl.load(odd_scale, [0, 0], [W2_K // MX_GROUP, W2_N], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_DROP)
                    _project_prefetched_w2(a_even, sa_even, sb_even, 0)
                    if slot + 2 < used:
                        row_even = (slot + 2) * T_PAD
                        even_scale = _routed_w2_scale_view(s2, ids, slot + 2, col)
                        a_even = pl.load(
                            payload, [row_even, 0], [T_PAD, W2_K], target_memory=pl.Mem.Mat,
                        )
                        sa_even = pl.load(
                            zz, [row_even, 0], [T_PAD, W2_K // MX_GROUP], target_memory=pl.Mem.Mat,
                        )
                        sb_even = pl.load(
                            even_scale, [0, 0], [W2_K // MX_GROUP, W2_N], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_DROP,
                        )
                    _project_prefetched_w2(a_odd, sa_odd, sb_odd, 1)
                if paired < used:
                    _project_prefetched_w2(a_even, sa_even, sb_even, 0)
        else:
            for slot in pl.pipeline(used, stage=2):
                expert = pl.cast(pl.read(ids, [0, slot]), pl.INDEX)
                a = pl.load(payload, [slot * T_PAD, 0], [T_PAD, W2_K], target_memory=pl.Mem.Mat)
                sa = pl.load(zz, [slot * T_PAD, 0], [T_PAD, W2_K // MX_GROUP], target_memory=pl.Mem.Mat)
                sb = _scale_panel(s2, expert, col, W2_K // MX_GROUP, W2_N)
                acc = pl.tile.create([T_PAD, W2_N], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                for packet in pl.range(0, W2_K, W2_PACKET):
                    b = pl.system.tpop_from_aiv(shape=[W2_PACKET, W2_N], dtype=pl.FP8E4M3FN, split=1, id=0)
                    if W2_PACKET == 256:
                        acc = _w2_mx_step(a, sa, b, sb, acc, packet, 0, 256)
                    else:
                        for k in pl.unroll(0, W2_PACKET // 128 * 128, 128):
                            acc = _w2_mx_step(a, sa, b, sb, acc, packet + k, k, 128)
                        if W2_PACKET % 128 != 0:
                            tail = W2_PACKET - 64
                            acc = _w2_mx_step(a, sa, b, sb, acc, packet + tail, tail, 64)
                    pl.system.tfree_to_aiv(b, id=0)
                pl.system.tpush_to_aiv(acc, split=1, id=1)
    return partial


@pl.jit.inline(auto_scope=False)
def _push_w2(w2: pl.Tensor, ids: pl.Tensor, slot: pl.Scalar[pl.INDEX],
             panel: pl.Scalar[pl.INDEX], lane: pl.Scalar[pl.INDEX]):
    expert = pl.cast(pl.read(ids, [0, slot]), pl.INDEX)
    flat = pl.tensor.view(w2, [w2.shape[0] * ROUTED_W2_PANELS * W2_K, ROUTED_W2_PANEL_BYTES], layout=pl.ND)
    row = (expert * ROUTED_W2_PANELS + panel) * W2_K + lane * (W2_PACKET // 2)
    for packet in pl.unroll(0, W2_K, W2_PACKET):
        raw = pl.load(flat, [row + packet, 0], [W2_PACKET // 2, W2_N // 2],
                      cache=pl.CachePolicy.NOT_ALLOC_KEEP)
        fp4 = pl.reinterpret_view(raw, pl.FP4E2M1X2)
        nz: pl.Tile[
            [W2_PACKET // 2, W2_N], pl.FP8E4M3FN, pl.MemRef("w2_nz"), pl.Mem.Vec,
            pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                        fractal=512, compact=pl.CompactMode.row_plus_one),
        ] = pl.cast(fp4, pl.FP8E4M3FN, layout=pl.NZ)
        pl.system.tpush_to_aic(nz, split=1, id=0)


@pl.jit.inline(auto_scope=False)
def _expand_w2_packet(
    raw_bytes: pl.Tile[[W2_LANE_BYTES], pl.UINT8, pl.Mem.Vec],
    low: pl.Tile[[256], pl.UINT8, pl.Mem.Vec], high: pl.Tile[[256], pl.UINT8, pl.Mem.Vec],
    bytes_nz: pl.Tile[[W2_EXPANDED_BYTES], pl.UINT8, pl.Mem.Vec],
):
    with pl.reg_scope():
        mask = pl.reg.full_mask(lanes=W2_FRACTAL_BYTES)
        lo = pl.reg.load(low, 0, lanes=W2_FRACTAL_BYTES)
        hi = pl.reg.load(high, 0, lanes=W2_FRACTAL_BYTES)
        if W2_LANE_BYTES == 40 * W2_FRACTAL_BYTES:
            for panel in pl.hardware_loop(4):
                raw_base = panel * (10 * W2_FRACTAL_BYTES)
                nz_base = panel * (20 * W2_FRACTAL_BYTES + 32)
                for pair in pl.unroll(0, 10, 2):
                    for delta in pl.unroll(2):
                        cell = pair + delta
                        packed = pl.reg.load(raw_bytes, raw_base + cell * W2_FRACTAL_BYTES, lanes=W2_FRACTAL_BYTES)
                        first = pl.reg.gather_lanes(lo, packed)
                        second = pl.reg.gather_lanes(hi, packed)
                        offset = nz_base + cell * 2 * W2_FRACTAL_BYTES
                        _first = pl.reg.store(bytes_nz, offset, first, mask)
                        _second = pl.reg.store(bytes_nz, offset + W2_FRACTAL_BYTES, second, mask)
        else:
            for cell in pl.hardware_loop(W2_LANE_BYTES // W2_FRACTAL_BYTES):
                packed = pl.reg.load(raw_bytes, cell * W2_FRACTAL_BYTES, lanes=W2_FRACTAL_BYTES)
                first = pl.reg.gather_lanes(lo, packed)
                second = pl.reg.gather_lanes(hi, packed)
                offset = cell * 2 * W2_FRACTAL_BYTES + cell // 8 * 32
                _first = pl.reg.store(bytes_nz, offset, first, mask)
                _second = pl.reg.store(bytes_nz, offset + W2_FRACTAL_BYTES, second, mask)


@pl.jit.incore(level=pl.Level.AIV)
def _expert_w2_vector(
    payload: pl.Tensor, sx: pl.Tensor, w2: pl.Tensor, s2: pl.Tensor, ids: pl.Tensor, count: pl.Tensor,
    coeff: pl.Tensor, shared_x: pl.Tensor, shared_sx: pl.Tensor,
    shared_w: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ], shared_sw: pl.Tensor, partial: pl.Out[pl.Tensor],
):
    pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
    peer = pl.system.import_peer_buffer(name="w2_weights", peer_func="_expert_w2_cube")
    ring = pl.system.reserve_buffer(name="w2_result", size=W2_RESULT_RING)
    pl.system.aiv_initialize_pipe(v2c_consumer_buf=peer, dir_mask=2, slot_size=W2_SLOT, slot_num=W2_WEIGHT_SLOTS, id=0)
    pl.system.aiv_initialize_pipe(ring, dir_mask=1, slot_size=W2_RESULT, slot_num=2, id=1)
    pl.system.wait_intra_block(CUBE_READY, pipe=pl.PipeType.MTE3, core_type=pl.KernelType.AIV)
    lane = pl.tile.get_subblock_idx()
    row = lane * (T_PAD // 2)
    used = pl.read(count, [0])
    if W2_N == 160:
        low, high = _fp4_lookup_tables()
        flat = pl.tensor.view(w2, [w2.shape[0] * ROUTED_W2_PANELS * W2_PACKETS * 2, W2_LANE_BYTES],
                              layout=pl.ND)
        for panel in pl.range(pl.tile.get_block_idx(), ROUTED_W2_PANELS, pl.tile.get_block_num()):
            if used > 0:
                first_expert = pl.cast(pl.read(ids, [0, 0]), pl.INDEX)
                for prime in pl.range(W2_RAW_SLOTS):
                    origin = ((first_expert * ROUTED_W2_PANELS + panel) * W2_PACKETS + prime) * 2 + lane
                    prime_raw: pl.Tile[[1, W2_LANE_BYTES], pl.UINT8, pl.MemRef("w2_raw", slots=W2_RAW_SLOTS)[prime], pl.Mem.Vec] = pl.load(
                        flat, [origin, 0], [1, W2_LANE_BYTES], cache=pl.CachePolicy.NOT_ALLOC_DROP,
                    )
                # Prime V2C with a single packet before receiving the shared projection.
                step = pl.cast(0, pl.INDEX)
                raw_slot = pl.cast(0, pl.INDEX)
                raw: pl.Tile[[1, W2_LANE_BYTES], pl.UINT8, pl.MemRef("w2_raw", slots=W2_RAW_SLOTS)[raw_slot], pl.Mem.Vec] = pl.tile.create(
                    [1, W2_LANE_BYTES], pl.UINT8, target_memory=pl.Mem.Vec,
                )
                raw_bytes = pl.reshape(raw, [W2_LANE_BYTES])
                bytes_nz: pl.Tile[[W2_EXPANDED_BYTES], pl.UINT8, pl.MemRef("w2_widened_even"), pl.Mem.Vec] = pl.tile.create(
                    [W2_EXPANDED_BYTES], pl.UINT8, target_memory=pl.Mem.Vec,
                )
                _expand_w2_packet(raw_bytes, low, high, bytes_nz)
                next_step = step + W2_RAW_SLOTS
                if next_step < used * W2_PACKETS:
                    expert = pl.cast(pl.read(ids, [0, next_step // W2_PACKETS]), pl.INDEX)
                    origin = ((expert * ROUTED_W2_PANELS + panel) * W2_PACKETS + next_step % W2_PACKETS) * 2 + lane
                    raw_refill: pl.Tile[[1, W2_LANE_BYTES], pl.UINT8, pl.MemRef("w2_raw", slots=W2_RAW_SLOTS)[raw_slot], pl.Mem.Vec] = pl.load(
                        flat, [origin, 0], [1, W2_LANE_BYTES], cache=pl.CachePolicy.NOT_ALLOC_DROP,
                    )
                nz: pl.Tile[
                    [W2_N, W2_PACKET // 2], pl.FP8E4M3FN, pl.MemRef("w2_widened_even"), pl.Mem.Vec,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one),
                ] = pl.tile.create([W2_N, W2_PACKET // 2], pl.FP8E4M3FN, target_memory=pl.Mem.Vec)
                pl.system.tpush_to_aic(nz, split=2, id=0)
            shared = pl.system.tpop_from_aic(shape=[T_PAD // 2, W2_N], dtype=pl.FP32, split=1, id=1)
            total = pl.tile.move(shared, target_memory=pl.Mem.Vec)
            pl.system.tfree_to_aic(shared, id=1)
            for slot in pl.range(used):
                for group in pl.range(W2_PACKETS // 3):
                    for bank_group in pl.unroll(2):
                        if (slot + group) % 2 == bank_group:
                            for packet in pl.unroll(3):
                                step = slot * W2_PACKETS + group * 3 + packet + 1
                                raw_slot = (bank_group * 3 + packet + 1) % W2_RAW_SLOTS
                                if step < used * W2_PACKETS:
                                    raw: pl.Tile[[1, W2_LANE_BYTES], pl.UINT8, pl.MemRef("w2_raw", slots=W2_RAW_SLOTS)[raw_slot], pl.Mem.Vec] = pl.tile.create(
                                        [1, W2_LANE_BYTES], pl.UINT8, target_memory=pl.Mem.Vec,
                                    )
                                    raw_bytes = pl.reshape(raw, [W2_LANE_BYTES])
                                    if raw_slot % 2 == 0:
                                        bytes_nz: pl.Tile[[W2_EXPANDED_BYTES], pl.UINT8, pl.MemRef("w2_widened_even"), pl.Mem.Vec] = pl.tile.create(
                                            [W2_EXPANDED_BYTES], pl.UINT8, target_memory=pl.Mem.Vec,
                                        )
                                        _expand_w2_packet(raw_bytes, low, high, bytes_nz)
                                    else:
                                        bytes_nz: pl.Tile[[W2_EXPANDED_BYTES], pl.UINT8, pl.MemRef("w2_widened_odd"), pl.Mem.Vec] = pl.tile.create(
                                            [W2_EXPANDED_BYTES], pl.UINT8, target_memory=pl.Mem.Vec,
                                        )
                                        _expand_w2_packet(raw_bytes, low, high, bytes_nz)
                                    next_step = step + W2_RAW_SLOTS
                                    if next_step < used * W2_PACKETS:
                                        expert = pl.cast(pl.read(ids, [0, next_step // W2_PACKETS]), pl.INDEX)
                                        origin = ((expert * ROUTED_W2_PANELS + panel) * W2_PACKETS + next_step % W2_PACKETS) * 2 + lane
                                        raw_refill: pl.Tile[[1, W2_LANE_BYTES], pl.UINT8, pl.MemRef("w2_raw", slots=W2_RAW_SLOTS)[raw_slot], pl.Mem.Vec] = pl.load(
                                            flat, [origin, 0], [1, W2_LANE_BYTES], cache=pl.CachePolicy.NOT_ALLOC_DROP,
                                        )
                                    if raw_slot % 2 == 0:
                                        nz: pl.Tile[
                                            [W2_N, W2_PACKET // 2], pl.FP8E4M3FN, pl.MemRef("w2_widened_even"), pl.Mem.Vec,
                                            pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one),
                                        ] = pl.tile.create([W2_N, W2_PACKET // 2], pl.FP8E4M3FN, target_memory=pl.Mem.Vec)
                                        pl.system.tpush_to_aic(nz, split=2, id=0)
                                    else:
                                        nz: pl.Tile[
                                            [W2_N, W2_PACKET // 2], pl.FP8E4M3FN, pl.MemRef("w2_widened_odd"), pl.Mem.Vec,
                                            pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one),
                                        ] = pl.tile.create([W2_N, W2_PACKET // 2], pl.FP8E4M3FN, target_memory=pl.Mem.Vec)
                                        pl.system.tpush_to_aic(nz, split=2, id=0)
                factors = pl.load(coeff, [slot, row], [1, T_PAD // 2])
                factors = pl.reshape(factors, [T_PAD // 2, 1])
                acc = pl.system.tpop_from_aic(shape=[T_PAD // 2, W2_N], dtype=pl.FP32, split=1, id=1)
                weighted = pl.row_expand_mul(acc, factors)
                pl.system.tfree_to_aic(acc, id=1)
                total = pl.add(total, weighted)
            partial = pl.store(pl.cast(total, pl.BF16, mode="rint"), [row, panel * W2_N], partial)
    else:
        for panel in pl.range(pl.tile.get_block_idx(), ROUTED_W2_PANELS, pl.tile.get_block_num()):
            if used > 0:
                _push_w2(w2, ids, 0, panel, lane)
            if W2_LOOKAHEAD == 2 and used > 1:
                _push_w2(w2, ids, 1, panel, lane)
            shared = pl.system.tpop_from_aic(shape=[T_PAD // 2, W2_N], dtype=pl.FP32, split=1, id=1)
            total = pl.tile.move(shared, target_memory=pl.Mem.Vec)
            pl.system.tfree_to_aic(shared, id=1)
            for slot in pl.range(used):
                if slot + W2_LOOKAHEAD < used:
                    _push_w2(w2, ids, slot + W2_LOOKAHEAD, panel, lane)
                factors = pl.load(coeff, [slot, row], [1, T_PAD // 2])
                factors = pl.reshape(factors, [T_PAD // 2, 1])
                acc = pl.system.tpop_from_aic(shape=[T_PAD // 2, W2_N], dtype=pl.FP32, split=1, id=1)
                weighted = pl.row_expand_mul(acc, factors)
                pl.system.tfree_to_aic(acc, id=1)
                total = pl.add(total, weighted)
            partial = pl.store(pl.cast(total, pl.BF16, mode="rint"), [row, panel * W2_N], partial)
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


@pl.jit.incore(level=pl.Level.AIC)
def _expert_w2_cube_wire(
    payload: pl.Tensor, sx: pl.Tensor, w2: pl.Tensor, s2: pl.Tensor, ids: pl.Tensor, count: pl.Tensor,
    coeff: pl.Tensor, shared_x: pl.Tensor, shared_sx: pl.Tensor,
    shared_w: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ], shared_sw: pl.Tensor, partial: pl.InOut[pld.DistributedTensor],
):
    pl.func_attr({"split_aiv": True})
    ring = pl.system.reserve_buffer(name="w2_weights", size=W2_WEIGHT_RING)
    peer = pl.system.import_peer_buffer(name="w2_result", peer_func="_expert_w2_vector_wire")
    pl.system.aic_initialize_pipe(v2c_consumer_buf=ring, dir_mask=2, slot_size=W2_SLOT, slot_num=W2_WEIGHT_SLOTS, id=0)
    pl.system.aic_initialize_pipe(peer, dir_mask=1, slot_size=W2_RESULT, slot_num=2, id=1)
    pl.system.set_intra_block(CUBE_READY, pipe=pl.PipeType.MTE1, core_type=pl.KernelType.AIC)
    pl.system.set_intra_block(CUBE_READY + 16, pipe=pl.PipeType.MTE1, core_type=pl.KernelType.AIC)
    for panel in pl.range(pl.tile.get_block_idx(), ROUTED_W2_PANELS, pl.tile.get_block_num()):
        col = panel * W2_N
        shared = mx_projection_tile(
            shared_x, shared_sx, shared_w, shared_sw, 0, 0, col, SHARED_W2_K, 64, W2_N,
            banks=1, batched_nz=False, scale_slot=0,
        )
        pl.system.tpush_to_aiv(shared, split=1, id=1)
        zz = pl.tensor.view(sx, [sx.shape[0] * T_PAD, W2_K // MX_GROUP], layout=pl.MX_A_ZZ)
        used = pl.read(count, [0])
        if W2_N == 160:
            if used > 0:
                first_scale = _routed_w2_scale_view(s2, ids, pl.cast(0, pl.INDEX), col)
                a_even = pl.load(
                    payload, [0, 0], [T_PAD, W2_K], target_memory=pl.Mem.Mat,
                )
                sa_even = pl.load(
                    zz, [0, 0], [T_PAD, W2_K // MX_GROUP], target_memory=pl.Mem.Mat,
                )
                sb_even = pl.load(
                    first_scale, [0, 0], [W2_K // MX_GROUP, W2_N], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_DROP,
                )
                paired = used // 2 * 2
                for slot in pl.range(0, paired, 2):
                    row_odd = (slot + 1) * T_PAD
                    odd_scale = _routed_w2_scale_view(s2, ids, slot + 1, col)
                    a_odd = pl.load(payload, [row_odd, 0], [T_PAD, W2_K], target_memory=pl.Mem.Mat)
                    sa_odd = pl.load(zz, [row_odd, 0], [T_PAD, W2_K // MX_GROUP], target_memory=pl.Mem.Mat)
                    sb_odd = pl.load(odd_scale, [0, 0], [W2_K // MX_GROUP, W2_N], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_DROP)
                    _project_prefetched_w2(a_even, sa_even, sb_even, 0)
                    if slot + 2 < used:
                        row_even = (slot + 2) * T_PAD
                        even_scale = _routed_w2_scale_view(s2, ids, slot + 2, col)
                        a_even = pl.load(
                            payload, [row_even, 0], [T_PAD, W2_K], target_memory=pl.Mem.Mat,
                        )
                        sa_even = pl.load(
                            zz, [row_even, 0], [T_PAD, W2_K // MX_GROUP], target_memory=pl.Mem.Mat,
                        )
                        sb_even = pl.load(
                            even_scale, [0, 0], [W2_K // MX_GROUP, W2_N], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_DROP,
                        )
                    _project_prefetched_w2(a_odd, sa_odd, sb_odd, 1)
                if paired < used:
                    _project_prefetched_w2(a_even, sa_even, sb_even, 0)
        else:
            for slot in pl.pipeline(used, stage=2):
                expert = pl.cast(pl.read(ids, [0, slot]), pl.INDEX)
                a = pl.load(payload, [slot * T_PAD, 0], [T_PAD, W2_K], target_memory=pl.Mem.Mat)
                sa = pl.load(zz, [slot * T_PAD, 0], [T_PAD, W2_K // MX_GROUP], target_memory=pl.Mem.Mat)
                sb = _scale_panel(s2, expert, col, W2_K // MX_GROUP, W2_N)
                acc = pl.tile.create([T_PAD, W2_N], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                for packet in pl.range(0, W2_K, W2_PACKET):
                    b = pl.system.tpop_from_aiv(shape=[W2_PACKET, W2_N], dtype=pl.FP8E4M3FN, split=1, id=0)
                    if W2_PACKET == 256:
                        acc = _w2_mx_step(a, sa, b, sb, acc, packet, 0, 256)
                    else:
                        for k in pl.unroll(0, W2_PACKET // 128 * 128, 128):
                            acc = _w2_mx_step(a, sa, b, sb, acc, packet + k, k, 128)
                        if W2_PACKET % 128 != 0:
                            tail = W2_PACKET - 64
                            acc = _w2_mx_step(a, sa, b, sb, acc, packet + tail, tail, 64)
                    pl.system.tfree_to_aiv(b, id=0)
                pl.system.tpush_to_aiv(acc, split=1, id=1)
    return partial


@pl.jit.incore(level=pl.Level.AIV)
def _expert_w2_vector_wire(
    payload: pl.Tensor, sx: pl.Tensor, w2: pl.Tensor, s2: pl.Tensor, ids: pl.Tensor, count: pl.Tensor,
    coeff: pl.Tensor, shared_x: pl.Tensor, shared_sx: pl.Tensor,
    shared_w: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ], shared_sw: pl.Tensor, partial: pl.InOut[pld.DistributedTensor],
    wire_row: pl.Scalar[pl.INDEX],
):
    pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
    peer = pl.system.import_peer_buffer(name="w2_weights", peer_func="_expert_w2_cube_wire")
    ring = pl.system.reserve_buffer(name="w2_result", size=W2_RESULT_RING)
    pl.system.aiv_initialize_pipe(v2c_consumer_buf=peer, dir_mask=2, slot_size=W2_SLOT, slot_num=W2_WEIGHT_SLOTS, id=0)
    pl.system.aiv_initialize_pipe(ring, dir_mask=1, slot_size=W2_RESULT, slot_num=2, id=1)
    pl.system.wait_intra_block(CUBE_READY, pipe=pl.PipeType.MTE3, core_type=pl.KernelType.AIV)
    lane = pl.tile.get_subblock_idx()
    row = lane * (T_PAD // 2)
    used = pl.read(count, [0])
    if W2_N == 160:
        low, high = _fp4_lookup_tables()
        flat = pl.tensor.view(w2, [w2.shape[0] * ROUTED_W2_PANELS * W2_PACKETS * 2, W2_LANE_BYTES],
                              layout=pl.ND)
        for panel in pl.range(pl.tile.get_block_idx(), ROUTED_W2_PANELS, pl.tile.get_block_num()):
            if used > 0:
                first_expert = pl.cast(pl.read(ids, [0, 0]), pl.INDEX)
                for prime in pl.range(W2_RAW_SLOTS):
                    origin = ((first_expert * ROUTED_W2_PANELS + panel) * W2_PACKETS + prime) * 2 + lane
                    prime_raw: pl.Tile[[1, W2_LANE_BYTES], pl.UINT8, pl.MemRef("w2_raw", slots=W2_RAW_SLOTS)[prime], pl.Mem.Vec] = pl.load(
                        flat, [origin, 0], [1, W2_LANE_BYTES], cache=pl.CachePolicy.NOT_ALLOC_DROP,
                    )
                # Prime V2C with a single packet before receiving the shared projection.
                step = pl.cast(0, pl.INDEX)
                raw_slot = pl.cast(0, pl.INDEX)
                raw: pl.Tile[[1, W2_LANE_BYTES], pl.UINT8, pl.MemRef("w2_raw", slots=W2_RAW_SLOTS)[raw_slot], pl.Mem.Vec] = pl.tile.create(
                    [1, W2_LANE_BYTES], pl.UINT8, target_memory=pl.Mem.Vec,
                )
                raw_bytes = pl.reshape(raw, [W2_LANE_BYTES])
                bytes_nz: pl.Tile[[W2_EXPANDED_BYTES], pl.UINT8, pl.MemRef("w2_widened_even"), pl.Mem.Vec] = pl.tile.create(
                    [W2_EXPANDED_BYTES], pl.UINT8, target_memory=pl.Mem.Vec,
                )
                _expand_w2_packet(raw_bytes, low, high, bytes_nz)
                next_step = step + W2_RAW_SLOTS
                if next_step < used * W2_PACKETS:
                    expert = pl.cast(pl.read(ids, [0, next_step // W2_PACKETS]), pl.INDEX)
                    origin = ((expert * ROUTED_W2_PANELS + panel) * W2_PACKETS + next_step % W2_PACKETS) * 2 + lane
                    raw_refill: pl.Tile[[1, W2_LANE_BYTES], pl.UINT8, pl.MemRef("w2_raw", slots=W2_RAW_SLOTS)[raw_slot], pl.Mem.Vec] = pl.load(
                        flat, [origin, 0], [1, W2_LANE_BYTES], cache=pl.CachePolicy.NOT_ALLOC_DROP,
                    )
                nz: pl.Tile[
                    [W2_N, W2_PACKET // 2], pl.FP8E4M3FN, pl.MemRef("w2_widened_even"), pl.Mem.Vec,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one),
                ] = pl.tile.create([W2_N, W2_PACKET // 2], pl.FP8E4M3FN, target_memory=pl.Mem.Vec)
                pl.system.tpush_to_aic(nz, split=2, id=0)
            shared = pl.system.tpop_from_aic(shape=[T_PAD // 2, W2_N], dtype=pl.FP32, split=1, id=1)
            total = pl.tile.move(shared, target_memory=pl.Mem.Vec)
            pl.system.tfree_to_aic(shared, id=1)
            for slot in pl.range(used):
                for group in pl.range(W2_PACKETS // 3):
                    for bank_group in pl.unroll(2):
                        if (slot + group) % 2 == bank_group:
                            for packet in pl.unroll(3):
                                step = slot * W2_PACKETS + group * 3 + packet + 1
                                raw_slot = (bank_group * 3 + packet + 1) % W2_RAW_SLOTS
                                if step < used * W2_PACKETS:
                                    raw: pl.Tile[[1, W2_LANE_BYTES], pl.UINT8, pl.MemRef("w2_raw", slots=W2_RAW_SLOTS)[raw_slot], pl.Mem.Vec] = pl.tile.create(
                                        [1, W2_LANE_BYTES], pl.UINT8, target_memory=pl.Mem.Vec,
                                    )
                                    raw_bytes = pl.reshape(raw, [W2_LANE_BYTES])
                                    if raw_slot % 2 == 0:
                                        bytes_nz: pl.Tile[[W2_EXPANDED_BYTES], pl.UINT8, pl.MemRef("w2_widened_even"), pl.Mem.Vec] = pl.tile.create(
                                            [W2_EXPANDED_BYTES], pl.UINT8, target_memory=pl.Mem.Vec,
                                        )
                                        _expand_w2_packet(raw_bytes, low, high, bytes_nz)
                                    else:
                                        bytes_nz: pl.Tile[[W2_EXPANDED_BYTES], pl.UINT8, pl.MemRef("w2_widened_odd"), pl.Mem.Vec] = pl.tile.create(
                                            [W2_EXPANDED_BYTES], pl.UINT8, target_memory=pl.Mem.Vec,
                                        )
                                        _expand_w2_packet(raw_bytes, low, high, bytes_nz)
                                    next_step = step + W2_RAW_SLOTS
                                    if next_step < used * W2_PACKETS:
                                        expert = pl.cast(pl.read(ids, [0, next_step // W2_PACKETS]), pl.INDEX)
                                        origin = ((expert * ROUTED_W2_PANELS + panel) * W2_PACKETS + next_step % W2_PACKETS) * 2 + lane
                                        raw_refill: pl.Tile[[1, W2_LANE_BYTES], pl.UINT8, pl.MemRef("w2_raw", slots=W2_RAW_SLOTS)[raw_slot], pl.Mem.Vec] = pl.load(
                                            flat, [origin, 0], [1, W2_LANE_BYTES], cache=pl.CachePolicy.NOT_ALLOC_DROP,
                                        )
                                    if raw_slot % 2 == 0:
                                        nz: pl.Tile[
                                            [W2_N, W2_PACKET // 2], pl.FP8E4M3FN, pl.MemRef("w2_widened_even"), pl.Mem.Vec,
                                            pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one),
                                        ] = pl.tile.create([W2_N, W2_PACKET // 2], pl.FP8E4M3FN, target_memory=pl.Mem.Vec)
                                        pl.system.tpush_to_aic(nz, split=2, id=0)
                                    else:
                                        nz: pl.Tile[
                                            [W2_N, W2_PACKET // 2], pl.FP8E4M3FN, pl.MemRef("w2_widened_odd"), pl.Mem.Vec,
                                            pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one),
                                        ] = pl.tile.create([W2_N, W2_PACKET // 2], pl.FP8E4M3FN, target_memory=pl.Mem.Vec)
                                        pl.system.tpush_to_aic(nz, split=2, id=0)
                factors = pl.load(coeff, [slot, row], [1, T_PAD // 2])
                factors = pl.reshape(factors, [T_PAD // 2, 1])
                acc = pl.system.tpop_from_aic(shape=[T_PAD // 2, W2_N], dtype=pl.FP32, split=1, id=1)
                weighted = pl.row_expand_mul(acc, factors)
                pl.system.tfree_to_aic(acc, id=1)
                total = pl.add(total, weighted)
            partial = pl.store(pl.cast(total, pl.BF16, mode="rint"), [wire_row + row, panel * W2_N], partial)
    else:
        for panel in pl.range(pl.tile.get_block_idx(), ROUTED_W2_PANELS, pl.tile.get_block_num()):
            if used > 0:
                _push_w2(w2, ids, 0, panel, lane)
            if W2_LOOKAHEAD == 2 and used > 1:
                _push_w2(w2, ids, 1, panel, lane)
            shared = pl.system.tpop_from_aic(shape=[T_PAD // 2, W2_N], dtype=pl.FP32, split=1, id=1)
            total = pl.tile.move(shared, target_memory=pl.Mem.Vec)
            pl.system.tfree_to_aic(shared, id=1)
            for slot in pl.range(used):
                if slot + W2_LOOKAHEAD < used:
                    _push_w2(w2, ids, slot + W2_LOOKAHEAD, panel, lane)
                factors = pl.load(coeff, [slot, row], [1, T_PAD // 2])
                factors = pl.reshape(factors, [T_PAD // 2, 1])
                acc = pl.system.tpop_from_aic(shape=[T_PAD // 2, W2_N], dtype=pl.FP32, split=1, id=1)
                weighted = pl.row_expand_mul(acc, factors)
                pl.system.tfree_to_aic(acc, id=1)
                total = pl.add(total, weighted)
            partial = pl.store(pl.cast(total, pl.BF16, mode="rint"), [wire_row + row, panel * W2_N], partial)
    return partial


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def expert_w2_combine_wire(
    payload: pl.Tensor, sx: pl.Tensor, w2: pl.Tensor, s2: pl.Tensor, ids: pl.Tensor, count: pl.Tensor,
    coeff: pl.Tensor, shared_x: pl.Tensor, shared_sx: pl.Tensor,
    shared_w: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ], shared_sw: pl.Tensor, partial: pl.InOut[pld.DistributedTensor],
    wire_row: pl.Scalar[pl.INDEX],
):
    partial = _expert_w2_cube_wire(payload, sx, w2, s2, ids, count, coeff, shared_x, shared_sx, shared_w, shared_sw, partial)
    partial = _expert_w2_vector_wire(payload, sx, w2, s2, ids, count, coeff, shared_x, shared_sx, shared_w, shared_sw, partial, wire_row)
    return partial
