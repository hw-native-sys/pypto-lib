# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Grouped W8A8 routed experts for two Decode rows per expert-parallel source."""

import pypto.language as pl
import pypto.language.distributed as pld

from quant import VEC_M_TILE, _checkpoint_codes
from config import PACKED_ROUTED_WEIGHTS, EP_SIZE, FLASH as M, N_LOCAL_EXPERTS
from expert_routed import PREFILL_ACT_TILE


D = M.hidden_size
MOE_INTER = M.moe_intermediate_size
SWIGLU_LIMIT = M.swiglu_limit
EXPERT_ROWS = 16
# An expert receives at most one route from each of the two rows per source.
MAX_GROUPS = N_LOCAL_EXPERTS * ((2 * EP_SIZE + EXPERT_ROWS - 1) // EXPERT_ROWS)
GATE_N = 128
GATE_K = 512
DOWN_N = 256
DOWN_K = 256
VECTORS_PER_GROUP = EXPERT_ROWS // VEC_M_TILE


@pl.jit.inline(auto_scope=False)
def _make_plan(
    recv_count: pl.Tensor,
    plan: pl.Tensor,
    input_ready: pl.Scalar[pl.TASK_ID],
):
    """Pack (expert, receive row offset, live rows) tiles for all four stages."""
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="routed_grouped_plan", deps=[input_ready]) as ready:
        group = pl.const(0, pl.INDEX)
        for expert in pl.range(N_LOCAL_EXPERTS):
            count = pl.cast(pl.read(recv_count, [expert, 0]), pl.INDEX)
            start = pl.cast(pl.read(recv_count, [expert, 1]), pl.INDEX)
            for row in pl.range(0, count, EXPERT_ROWS):
                pl.write(plan, [group, 0], pl.cast(expert, pl.INT32))
                pl.write(plan, [group, 1], pl.cast(start + row, pl.INT32))
                pl.write(plan, [group, 2], pl.cast(pl.min(EXPERT_ROWS, count - row), pl.INT32))
                group = group + 1
        pl.write(plan, [MAX_GROUPS, 0], pl.cast(group, pl.INT32))
    return ready


@pl.jit.inline(auto_scope=False)
def _gate_up_nz(
    recv_x: pl.Tensor,
    w1: pl.Tensor[[N_LOCAL_EXPERTS, D, MOE_INTER], pl.INT8, pl.NZ],
    w3: pl.Tensor[[N_LOCAL_EXPERTS, D, MOE_INTER], pl.INT8, pl.NZ],
    plan: pl.Tensor,
    w13: pl.Tensor,
    planned: pl.Scalar[pl.TASK_ID],
):
    panels = MOE_INTER // GATE_N
    workers = pl.min(MAX_GROUPS * panels, pl.system.available_cluster_count())
    with pl.spmd(workers, name_hint="routed_grouped_gate_up", deps=[planned]) as ready:
        worker = pl.tile.get_block_idx()
        groups = pl.cast(pl.read(plan, [MAX_GROUPS, 0]), pl.INDEX)
        for panel in pl.range(0, panels):
            col = panel * GATE_N
            first_group = (worker + workers - (panel * groups) % workers) % workers
            for group in pl.range(first_group, groups, workers):
                expert = pl.cast(pl.read(plan, [group, 0]), pl.INDEX)
                start = pl.cast(pl.read(plan, [group, 1]), pl.INDEX)
                live = pl.cast(pl.read(plan, [group, 2]), pl.INDEX)
                gate_seed = pl.tile.create([EXPERT_ROWS, GATE_N], dtype=pl.INT32,
                                           target_memory=pl.MemorySpace.Acc, compact=True)
                up_seed = pl.tile.create([EXPERT_ROWS, GATE_N], dtype=pl.INT32,
                                         target_memory=pl.MemorySpace.Acc, compact=True)
                gate = pl.set_validshape(gate_seed, live, GATE_N)
                up = pl.set_validshape(up_seed, live, GATE_N)
                for k in pl.pipeline(0, D, GATE_K, stage=1):
                    x = pl.load(recv_x, [start, k], [EXPERT_ROWS, GATE_K], valid_shape=[live, GATE_K])
                    gate_w_pack = pl.load(w1, [pl.max(0, expert), k, pl.max(0, col)], [1, GATE_K, GATE_N],
                                          target_memory=pl.MemorySpace.Mat)
                    gate_w = pl.tile.reshape(gate_w_pack, [GATE_K, GATE_N])
                    up_w_pack = pl.load(w3, [pl.max(0, expert), k, pl.max(0, col)], [1, GATE_K, GATE_N],
                                          target_memory=pl.MemorySpace.Mat)
                    up_w = pl.tile.reshape(up_w_pack, [GATE_K, GATE_N])
                    gate = pl.matmul_acc(gate, x, gate_w, init_cond=(k == 0))
                    up = pl.matmul_acc(up, x, up_w, init_cond=(k == 0))
                w13 = pl.store(gate, [group * EXPERT_ROWS, col], w13)
                w13 = pl.store(up, [group * EXPERT_ROWS, MOE_INTER + col], w13)
    return ready


@pl.jit.inline(auto_scope=False)
def _gate_up_nd(
    recv_x: pl.Tensor,
    routed_w1: pl.Tensor,
    routed_w3: pl.Tensor,
    plan: pl.Tensor,
    w13: pl.Tensor,
    planned: pl.Scalar[pl.TASK_ID],
):
    w1 = pl.reshape(routed_w1, [N_LOCAL_EXPERTS * MOE_INTER, D])
    w3 = pl.reshape(routed_w3, [N_LOCAL_EXPERTS * MOE_INTER, D])
    panels = MOE_INTER // GATE_N
    workers = pl.min(MAX_GROUPS * panels, pl.system.available_cluster_count())
    with pl.spmd(workers, name_hint="routed_grouped_gate_up", deps=[planned]) as ready:
        worker = pl.tile.get_block_idx()
        groups = pl.cast(pl.read(plan, [MAX_GROUPS, 0]), pl.INDEX)
        for index in pl.range(worker, groups * panels, workers):
            group = index // panels
            col = index % panels * GATE_N
            expert = pl.cast(pl.read(plan, [group, 0]), pl.INDEX)
            start = pl.cast(pl.read(plan, [group, 1]), pl.INDEX)
            live = pl.cast(pl.read(plan, [group, 2]), pl.INDEX)
            weight_row = expert * MOE_INTER + col
            gate_seed = pl.tile.create([EXPERT_ROWS, GATE_N], dtype=pl.INT32,
                                       target_memory=pl.MemorySpace.Acc, compact=True)
            up_seed = pl.tile.create([EXPERT_ROWS, GATE_N], dtype=pl.INT32,
                                     target_memory=pl.MemorySpace.Acc, compact=True)
            gate = pl.set_validshape(gate_seed, live, GATE_N)
            up = pl.set_validshape(up_seed, live, GATE_N)
            for k in pl.pipeline(0, D, GATE_K, stage=1):
                x = pl.load(recv_x, [start, k], [EXPERT_ROWS, GATE_K], valid_shape=[live, GATE_K])
                gate_w = pl.load(w1, [weight_row, k], [GATE_N, GATE_K], target_memory=pl.MemorySpace.Mat)
                up_w = pl.load(w3, [weight_row, k], [GATE_N, GATE_K], target_memory=pl.MemorySpace.Mat)
                gate = pl.matmul_acc(gate, x, pl.tile.transpose_view(gate_w), init_cond=(k == 0))
                up = pl.matmul_acc(up, x, pl.tile.transpose_view(up_w), init_cond=(k == 0))
            w13 = pl.store(gate, [group * EXPERT_ROWS, col], w13)
            w13 = pl.store(up, [group * EXPERT_ROWS, MOE_INTER + col], w13)
    return ready


_gate_up = _gate_up_nz if PACKED_ROUTED_WEIGHTS else _gate_up_nd


@pl.jit.inline(auto_scope=False)
def _activation(
    source_scale: pl.Tensor,
    route: pl.Tensor,
    routed_w1_scale: pl.Tensor,
    routed_w3_scale: pl.Tensor,
    plan: pl.Tensor,
    w13: pl.Tensor,
    payload: pl.Tensor,
    scale: pl.Tensor,
    gate_up_ready: pl.Scalar[pl.TASK_ID],
):
    workers = pl.min(MAX_GROUPS * VECTORS_PER_GROUP, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="routed_grouped_activation", deps=[gate_up_ready]) as ready:
        worker = pl.tile.get_block_idx()
        groups = pl.cast(pl.read(plan, [MAX_GROUPS, 0]), pl.INDEX)
        for index in pl.range(worker, groups * VECTORS_PER_GROUP, workers):
            group = index // VECTORS_PER_GROUP
            row = index % VECTORS_PER_GROUP * VEC_M_TILE
            rows = pl.cast(pl.read(plan, [group, 2]), pl.INDEX)
            if row < rows:
                expert = pl.cast(pl.read(plan, [group, 0]), pl.INDEX)
                start = pl.cast(pl.read(plan, [group, 1]), pl.INDEX)
                valid = pl.min(VEC_M_TILE, rows - row)
                scratch_row = group * EXPERT_ROWS + row
                x_scale = pl.load(source_scale, [start + row, 0], [VEC_M_TILE, 1])
                route_row = pl.load(route, [0, start + row], [1, VEC_M_TILE])
                route_weight = pl.reshape(route_row, [VEC_M_TILE, 1])
                cached = pl.create_tile([VEC_M_TILE, MOE_INTER], dtype=pl.BF16)
                row_amax = pl.tile.full([1, VEC_M_TILE], dtype=pl.FP32, value=1e-30)
                row_max_scratch = pl.create_tile([VEC_M_TILE, PREFILL_ACT_TILE], dtype=pl.FP32)
                for inter in pl.range(0, MOE_INTER, PREFILL_ACT_TILE):
                    gate_i32 = pl.load(w13, [scratch_row, inter], [VEC_M_TILE, PREFILL_ACT_TILE])
                    up_i32 = pl.load(w13, [scratch_row, MOE_INTER + inter], [VEC_M_TILE, PREFILL_ACT_TILE])
                    gate_scale = pl.load(routed_w1_scale, [expert, inter], [1, PREFILL_ACT_TILE])
                    up_scale = pl.load(routed_w3_scale, [expert, inter], [1, PREFILL_ACT_TILE])
                    gate_fp32 = pl.cast(gate_i32, pl.FP32)
                    gate_fp32 = pl.row_expand_mul(gate_fp32, x_scale)
                    gate_fp32 = pl.col_expand_mul(gate_fp32, gate_scale)
                    up_fp32 = pl.cast(up_i32, pl.FP32)
                    up_fp32 = pl.row_expand_mul(up_fp32, x_scale)
                    up_fp32 = pl.col_expand_mul(up_fp32, up_scale)
                    gate_bf16 = pl.cast(gate_fp32, pl.BF16, mode="rint")
                    gate_value = pl.minimum(pl.cast(gate_bf16, pl.FP32), SWIGLU_LIMIT)
                    up_bf16 = pl.cast(up_fp32, pl.BF16, mode="rint")
                    up_value = pl.maximum(pl.cast(up_bf16, pl.FP32), -SWIGLU_LIMIT)
                    up_value = pl.minimum(up_value, SWIGLU_LIMIT)
                    neg_gate = pl.neg(gate_value)
                    sigmoid = pl.recip(pl.add(pl.exp(neg_gate), 1.0))
                    silu = pl.mul(gate_value, sigmoid)
                    value = pl.mul(silu, up_value)
                    value = pl.row_expand_mul(value, route_weight)
                    value_bf16 = pl.cast(value, pl.BF16, mode="rint")
                    cached[:, inter : inter + PREFILL_ACT_TILE] = value_bf16
                    magnitude = pl.abs(pl.cast(value_bf16, pl.FP32))
                    panel_max = pl.row_max(magnitude, tmp_tile=row_max_scratch)
                    row_amax = pl.maximum(row_amax, pl.reshape(panel_max, [1, VEC_M_TILE]))
                maximum = pl.reshape(row_amax, [VEC_M_TILE, 1])
                factor = pl.maximum(pl.mul(maximum, 1.0 / 127.0), 1e-30)
                denominator = pl.mul(pl.maximum(maximum, 127e-30), 1.0 / 128.0)
                inverse = pl.recip(denominator)
                pl.store(pl.set_validshape(factor, valid, 1), [scratch_row, 0], scale)
                for inter in pl.range(0, MOE_INTER, PREFILL_ACT_TILE):
                    panel = pl.tile.slice(cached, [VEC_M_TILE, PREFILL_ACT_TILE], [0, inter])
                    codes = _checkpoint_codes(pl.cast(panel, pl.FP32), denominator, inverse)
                    pl.store(pl.set_validshape(codes, valid, PREFILL_ACT_TILE), [scratch_row, inter], payload)
    return ready


@pl.jit.inline(auto_scope=False)
def _down_nz(
    payload: pl.Tensor,
    scale: pl.Tensor,
    weight: pl.Tensor[[N_LOCAL_EXPERTS, MOE_INTER, D], pl.INT8, pl.NZ],
    routed_w2_scale: pl.Tensor,
    plan: pl.Tensor,
    output: pl.Tensor,
    activated: pl.Scalar[pl.TASK_ID],
):
    panels = D // DOWN_N
    workers = pl.min(MAX_GROUPS * panels, pl.system.available_cluster_count())
    with pl.spmd(workers, name_hint="routed_grouped_down", deps=[activated],
                 optimizations=[pl.cross_core_slot(slot_num=1)]) as ready:
        worker = pl.tile.get_block_idx()
        groups = pl.cast(pl.read(plan, [MAX_GROUPS, 0]), pl.INDEX)
        for panel in pl.range(0, panels):
            col = panel * DOWN_N
            first_group = (worker + workers - (panel * groups) % workers) % workers
            for group in pl.range(first_group, groups, workers):
                expert = pl.cast(pl.read(plan, [group, 0]), pl.INDEX)
                live = pl.cast(pl.read(plan, [group, 2]), pl.INDEX)
                row = group * EXPERT_ROWS
                seed = pl.tile.create([EXPERT_ROWS, DOWN_N], dtype=pl.INT32,
                                      target_memory=pl.MemorySpace.Acc, compact=True)
                acc = pl.set_validshape(seed, live, DOWN_N)
                for k in pl.pipeline(0, MOE_INTER, DOWN_K, stage=2):
                    x = pl.load(payload, [row, k], [EXPERT_ROWS, DOWN_K], valid_shape=[live, DOWN_K])
                    w_pack = pl.load(weight, [pl.max(0, expert), k, pl.max(0, col)], [1, DOWN_K, DOWN_N],
                                     target_memory=pl.MemorySpace.Mat)
                    w = pl.tile.reshape(w_pack, [DOWN_K, DOWN_N])
                    acc = pl.matmul_acc(acc, x, w, init_cond=(k == 0))
                x_scale = pl.load(scale, [row, 0], [EXPERT_ROWS, 1], valid_shape=[live, 1])
                w_scale = pl.load(routed_w2_scale, [expert, col], [1, DOWN_N])
                value = pl.row_expand_mul(pl.cast(acc, pl.FP32), x_scale)
                value = pl.col_expand_mul(value, w_scale)
                bf16 = pl.cast(value, pl.BF16, mode="rint")
                output = pl.store(pl.set_validshape(bf16, live, DOWN_N), [row, col], output)
    return ready


@pl.jit.inline(auto_scope=False)
def _down_nd(
    payload: pl.Tensor,
    scale: pl.Tensor,
    routed_w2: pl.Tensor,
    routed_w2_scale: pl.Tensor,
    plan: pl.Tensor,
    output: pl.Tensor,
    activated: pl.Scalar[pl.TASK_ID],
):
    weight = pl.reshape(routed_w2, [N_LOCAL_EXPERTS * D, MOE_INTER])
    panels = D // DOWN_N
    workers = pl.min(MAX_GROUPS * panels, pl.system.available_cluster_count())
    with pl.spmd(workers, name_hint="routed_grouped_down", deps=[activated],
                 optimizations=[pl.cross_core_slot(slot_num=1)]) as ready:
        worker = pl.tile.get_block_idx()
        groups = pl.cast(pl.read(plan, [MAX_GROUPS, 0]), pl.INDEX)
        for index in pl.range(worker, groups * panels, workers):
            group = index // panels
            col = index % panels * DOWN_N
            expert = pl.cast(pl.read(plan, [group, 0]), pl.INDEX)
            live = pl.cast(pl.read(plan, [group, 2]), pl.INDEX)
            row = group * EXPERT_ROWS
            seed = pl.tile.create([EXPERT_ROWS, DOWN_N], dtype=pl.INT32,
                                  target_memory=pl.MemorySpace.Acc, compact=True)
            acc = pl.set_validshape(seed, live, DOWN_N)
            for k in pl.pipeline(0, MOE_INTER, DOWN_K, stage=2):
                x = pl.load(payload, [row, k], [EXPERT_ROWS, DOWN_K], valid_shape=[live, DOWN_K])
                w = pl.load(weight, [expert * D + col, k], [DOWN_N, DOWN_K], target_memory=pl.MemorySpace.Mat)
                acc = pl.matmul_acc(acc, x, pl.tile.transpose_view(w), init_cond=(k == 0))
            x_scale = pl.load(scale, [row, 0], [EXPERT_ROWS, 1], valid_shape=[live, 1])
            w_scale = pl.load(routed_w2_scale, [expert, col], [1, DOWN_N])
            value = pl.row_expand_mul(pl.cast(acc, pl.FP32), x_scale)
            value = pl.col_expand_mul(value, w_scale)
            bf16 = pl.cast(value, pl.BF16, mode="rint")
            output = pl.store(pl.set_validshape(bf16, live, DOWN_N), [row, col], output)
    return ready


_down = _down_nz if PACKED_ROUTED_WEIGHTS else _down_nd

@pl.jit.inline(auto_scope=False)
def grouped_decode_experts(
    recv_x: pl.Tensor,
    source_scale: pl.Tensor,
    route_weight: pl.Tensor,
    recv_count: pl.Tensor,
    w1: pl.Tensor,
    s1: pl.Tensor,
    w3: pl.Tensor,
    s3: pl.Tensor,
    w2: pl.Tensor,
    s2: pl.Tensor,
    recv_route: pl.Tensor,
    routed_output: pld.DistributedTensor,
    input_ready: pl.Scalar[pl.TASK_ID],
    routes_per_source: pl.constexpr,
):
    """Compute all live local experts in four stages, then return their rows."""
    plan = pl.create_tensor([MAX_GROUPS + 1, 3], dtype=pl.INT32, manual_dep=True)
    w13 = pl.create_tensor([MAX_GROUPS * EXPERT_ROWS, 2 * MOE_INTER], dtype=pl.INT32, manual_dep=True)
    payload = pl.create_tensor([MAX_GROUPS * EXPERT_ROWS, MOE_INTER], dtype=pl.INT8, manual_dep=True)
    scale = pl.create_tensor([MAX_GROUPS * EXPERT_ROWS, 1], dtype=pl.FP32, manual_dep=True)
    output = pl.create_tensor([MAX_GROUPS * EXPERT_ROWS, D], dtype=pl.BF16, manual_dep=True)
    planned = _make_plan(recv_count, plan, input_ready)
    projected = _gate_up(recv_x, w1, w3, plan, w13, planned)
    activated = _activation(source_scale, route_weight, s1, s3, plan, w13, payload, scale, projected)
    down = _down(payload, scale, w2, s2, plan, output, activated)
    workers = pl.min(MAX_GROUPS, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="routed_grouped_return", deps=[down]) as returned:
        worker = pl.tile.get_block_idx()
        groups = pl.cast(pl.read(plan, [MAX_GROUPS, 0]), pl.INDEX)
        for group in pl.range(worker, groups, workers):
            start = pl.cast(pl.read(plan, [group, 1]), pl.INDEX)
            live = pl.cast(pl.read(plan, [group, 2]), pl.INDEX)
            for row in pl.range(live):
                address = pl.cast(pl.read(recv_route, [0, start + row]), pl.INDEX)
                pld.tensor.put(
                    dst=routed_output, peer=address // routes_per_source, src=output,
                    dst_offsets=[address % routes_per_source, 0],
                    src_offsets=[group * EXPERT_ROWS + row, 0], shape=[1, D],
                )
    return returned
