# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# devices: 1
# ci: no-sim
"""NZ-packed SwiGLU gate/up and down-projection FFN kernels for Qwen3.8-27B BF16."""

import pypto.language as pl

from config import (
    HIDDEN,
    MAX_LAUNCH_BLOCKS,
    R,
)
from linear import (
    linear_bf16,
    linear_partial,
    linear_partial_down_pair_m128,
    linear_partial_m128_ffn,
    linear_partial_m128_ffn_streaming,
    linear_partial_m128_ffn_wide,
    linear_partial_m16_ffn_tail,
)

@pl.jit.inline
def swiglu(gate: pl.Tensor, up: pl.Tensor, out: pl.Tensor):
    rows = pl.tensor.dim(gate, 0)
    logical_tasks = rows // 16 * 68
    launch_blocks = pl.min(logical_tasks, MAX_LAUNCH_BLOCKS)
    with pl.spmd(launch_blocks, name_hint='qwen_swiglu'):
        for task in pl.range(pl.tile.get_block_idx(), logical_tasks, launch_blocks):
            row = task // 68 * 16
            col = task % 68 * 128
            g = pl.cast(pl.slice(gate, [16, 128], [row, col]), pl.FP32)
            u = pl.cast(pl.slice(up, [16, 128], [row, col]), pl.FP32)
            sigmoid_arg_1 = g
            sigmoid_value_1_exp = pl.exp(pl.neg(pl.abs(sigmoid_arg_1)))
            sigmoid_value_1_pos = pl.cmp(sigmoid_arg_1, 0.0, cmp_type=5)
            sigmoid_value_1 = pl.div(pl.sub(sigmoid_value_1_exp, pl.mul(sigmoid_value_1_pos, pl.sub(sigmoid_value_1_exp, 1.0))), pl.add(sigmoid_value_1_exp, 1.0), high_precision=True)
            act = pl.cast(pl.mul(g, sigmoid_value_1), pl.BF16, mode='rint')
            out[row:row + 16, col:col + 128] = pl.cast(pl.mul(pl.cast(act, pl.FP32), u), pl.BF16, mode='rint')
    return out


@pl.jit.inline(auto_scope=False)
def mlp_partial(x: pl.Tensor, gate_weight: pl.Tensor, up_weight: pl.Tensor, down_weight: pl.Tensor, partial: pl.Tensor,
                draft_ffn_gate_ws: pl.Tensor, draft_ffn_up_ws: pl.Tensor, draft_ffn_middle_ws: pl.Tensor):
    draft_ffn_gate_ws = linear_bf16(x, gate_weight, draft_ffn_gate_ws, 8704, 5120)
    draft_ffn_up_ws = linear_bf16(x, up_weight, draft_ffn_up_ws, 8704, 5120)
    draft_ffn_middle_ws = swiglu(draft_ffn_gate_ws, draft_ffn_up_ws, draft_ffn_middle_ws)
    linear_partial(draft_ffn_middle_ws, down_weight, partial, 5120, 8704)
    return partial


@pl.jit.inline(auto_scope=False)
def ffn_gate_up_nz_m16(
    x: pl.Tensor, gate_up_w: pl.Tensor[[1, 17408, 5120], pl.BF16, pl.NZ], middle: pl.Tensor,
    last_tile_only: pl.constexpr,
):
    rows = pl.tensor.dim(x, 0)
    if last_tile_only:
        first_row = rows - 16
        logical_tasks = 68
    else:
        first_row = 0
        logical_tasks = rows // 16 * 68
    for worker in pl.spmd(64, name_hint='qwen_ffn_gate_up_nz_m16'):
        for task in pl.range(worker, logical_tasks, 64):
            row = first_row + task // 68 * 16
            panel = task % 68
            col = panel * 128
            pair_col = panel * 256
            gate_acc = pl.create_tensor([1, 16, 128], dtype=pl.FP32)
            up_acc = pl.create_tensor([1, 16, 128], dtype=pl.FP32)
            for kb in pl.pipeline(0, 20, stage=2):
                a = pl.slice(x, [16, 256], [row, kb * 256])
                gw = pl.slice(gate_up_w, [1, 128, 256], [0, pair_col, kb * 256])
                uw = pl.slice(gate_up_w, [1, 128, 256], [0, pair_col + 128, kb * 256])
                gate_acc = pl.matmul_acc(gate_acc, a, gw, b_trans=True, init_cond=kb == 0)
                up_acc = pl.matmul_acc(up_acc, a, uw, b_trans=True, init_cond=kb == 0)
            gate_rounded = pl.cast(pl.reshape(gate_acc, [16, 128]), pl.BF16, mode='rint')
            up_rounded = pl.cast(pl.reshape(up_acc, [16, 128]), pl.BF16, mode='rint')
            for epilogue in pl.range(16 // 16):
                g = pl.cast(pl.slice(gate_rounded, [16, 128], [epilogue * 16, 0]), pl.FP32)
                u = pl.cast(pl.slice(up_rounded, [16, 128], [epilogue * 16, 0]), pl.FP32)
                e = pl.exp(pl.neg(pl.abs(g)))
                positive = pl.cmp(g, 0.0, cmp_type=5)
                sigmoid = pl.div(pl.sub(e, pl.mul(positive, pl.sub(e, 1.0))), pl.add(e, 1.0), high_precision=True)
                act = pl.cast(pl.mul(g, sigmoid), pl.BF16, mode='rint')
                middle[row + epilogue * 16:row + epilogue * 16 + 16, col:col + 128] = pl.cast(pl.mul(pl.cast(act, pl.FP32), u), pl.BF16, mode='rint')
    return middle


@pl.jit.inline(auto_scope=False)
def ffn_gate_up_nz_m16_active(
    x: pl.Tensor, gate_up_w: pl.Tensor[[1, 17408, 5120], pl.BF16, pl.NZ], middle: pl.Tensor,
    active_rows: pl.Scalar[pl.INDEX],
):
    rows = pl.tensor.dim(x, 0)
    logical_tasks = rows // 16 * 68
    for worker in pl.spmd(pl.system.available_cluster_count(), name_hint='qwen_ffn_gate_up_nz_m16'):
        # One packed row tile streams the paired weights once.
        pl.set_cache_policy(gate_up_w, pl.CachePolicy.BYPASS)
        for task in pl.range(worker, logical_tasks, pl.tile.get_block_num()):
            row = task // 68 * 16
            panel = task % 68
            col = panel * 128
            pair_col = panel * 256
            gate_acc = pl.create_tensor([16, 128], dtype=pl.FP32)
            up_acc = pl.create_tensor([16, 128], dtype=pl.FP32)
            for kb in pl.pipeline(0, 20, stage=2):
                a = pl.slice(x, [16, 256], [row, kb * 256], valid_shape=[active_rows, 256])
                gw = pl.slice(gate_up_w, [1, 128, 256], [0, pair_col, kb * 256], drop_dims=[0])
                uw = pl.slice(gate_up_w, [1, 128, 256], [0, pair_col + 128, kb * 256], drop_dims=[0])
                gate_acc = pl.matmul_acc(gate_acc, a, gw, b_trans=True, init_cond=kb == 0)
                up_acc = pl.matmul_acc(up_acc, a, uw, b_trans=True, init_cond=kb == 0)
            gate_rounded = pl.cast(pl.set_validshape(gate_acc, active_rows, 128), pl.BF16, mode='rint')
            up_rounded = pl.cast(pl.set_validshape(up_acc, active_rows, 128), pl.BF16, mode='rint')
            g = pl.cast(gate_rounded, pl.FP32)
            u = pl.cast(up_rounded, pl.FP32)
            e = pl.exp(pl.neg(pl.abs(g)))
            positive = pl.cmp(g, 0.0, cmp_type=5)
            sigmoid = pl.div(pl.sub(e, pl.mul(positive, pl.sub(e, 1.0))), pl.add(e, 1.0), high_precision=True)
            act = pl.cast(pl.mul(g, sigmoid), pl.BF16, mode='rint')
            middle = pl.assemble(middle, pl.cast(pl.mul(pl.cast(act, pl.FP32), u), pl.BF16, mode='rint'), [row, col])
    return middle


@pl.jit.inline(auto_scope=False)
def ffn_gate_up_nz_m16_tail(x: pl.Tensor, gate_up_w: pl.Tensor[[1, 17408, 5120], pl.BF16, pl.NZ], middle: pl.Tensor):
    rows = pl.tensor.dim(x, 0)
    logical_tasks = (rows % 128) // 16 * 68
    for worker in pl.spmd(64, name_hint='qwen_ffn_gate_up_nz_m16_tail'):
        for task in pl.range(worker, logical_tasks, 64):
            row = rows // 128 * 128 + task // 68 * 16
            panel = task % 68
            col = panel * 128
            pair_col = panel * 256
            gate_acc = pl.create_tensor([1, 16, 128], dtype=pl.FP32)
            up_acc = pl.create_tensor([1, 16, 128], dtype=pl.FP32)
            for kb in pl.pipeline(0, 20, stage=2):
                a = pl.slice(x, [16, 256], [row, kb * 256])
                gw = pl.slice(gate_up_w, [1, 128, 256], [0, pair_col, kb * 256])
                uw = pl.slice(gate_up_w, [1, 128, 256], [0, pair_col + 128, kb * 256])
                gate_acc = pl.matmul_acc(gate_acc, a, gw, b_trans=True, init_cond=kb == 0)
                up_acc = pl.matmul_acc(up_acc, a, uw, b_trans=True, init_cond=kb == 0)
            gate_rounded = pl.cast(pl.reshape(gate_acc, [16, 128]), pl.BF16, mode='rint')
            up_rounded = pl.cast(pl.reshape(up_acc, [16, 128]), pl.BF16, mode='rint')
            for epilogue in pl.range(16 // 16):
                g = pl.cast(pl.slice(gate_rounded, [16, 128], [epilogue * 16, 0]), pl.FP32)
                u = pl.cast(pl.slice(up_rounded, [16, 128], [epilogue * 16, 0]), pl.FP32)
                e = pl.exp(pl.neg(pl.abs(g)))
                positive = pl.cmp(g, 0.0, cmp_type=5)
                sigmoid = pl.div(pl.sub(e, pl.mul(positive, pl.sub(e, 1.0))), pl.add(e, 1.0), high_precision=True)
                act = pl.cast(pl.mul(g, sigmoid), pl.BF16, mode='rint')
                middle[row + epilogue * 16:row + epilogue * 16 + 16, col:col + 128] = pl.cast(pl.mul(pl.cast(act, pl.FP32), u), pl.BF16, mode='rint')
    return middle


@pl.jit.inline(auto_scope=False)
def ffn_gate_up_nz_m32(
    x: pl.Tensor, gate_up_w: pl.Tensor[[1, 17408, 5120], pl.BF16, pl.NZ], middle: pl.Tensor,
    after_m64_tiles: pl.constexpr,
):
    rows = pl.tensor.dim(x, 0)
    if after_m64_tiles:
        first_row = rows // 64 * 64
        logical_tasks = 68
    else:
        first_row = 0
        logical_tasks = rows // 32 * 68
    for worker in pl.spmd(64, name_hint='qwen_ffn_gate_up_nz_m32'):
        for task in pl.range(worker, logical_tasks, 64):
            row = first_row + task // 68 * 32
            col = task % 68 * 256
            acc = pl.create_tensor([1, 32, 256], dtype=pl.FP32)
            for kb in pl.pipeline(0, 40, stage=2):
                a = pl.slice(x, [32, 128], [row, kb * 128])
                w = pl.slice(gate_up_w, [1, 256, 128], [0, col, kb * 128])
                acc = pl.matmul_acc(acc, a, w, b_trans=True, init_cond=kb == 0)
            rounded = pl.cast(pl.reshape(acc, [32, 256]), pl.BF16, mode='rint')
            middle_col = col // 2
            for epilogue in pl.range(2):
                g = pl.cast(pl.slice(rounded, [16, 128], [epilogue * 16, 0]), pl.FP32)
                u = pl.cast(pl.slice(rounded, [16, 128], [epilogue * 16, 128]), pl.FP32)
                e = pl.exp(pl.neg(pl.abs(g)))
                positive = pl.cmp(g, 0.0, cmp_type=5)
                sigmoid = pl.div(pl.sub(e, pl.mul(positive, pl.sub(e, 1.0))), pl.add(e, 1.0), high_precision=True)
                act = pl.cast(pl.mul(g, sigmoid), pl.BF16, mode='rint')
                middle[row + epilogue * 16:row + epilogue * 16 + 16, middle_col:middle_col + 128] = pl.cast(pl.mul(pl.cast(act, pl.FP32), u), pl.BF16, mode='rint')
    return middle


@pl.jit.inline(auto_scope=False)
def ffn_gate_up_nz_m64(x: pl.Tensor, gate_up_w: pl.Tensor[[1, 17408, 5120], pl.BF16, pl.NZ], middle: pl.Tensor):
    rows = pl.tensor.dim(x, 0)
    logical_tasks = rows // 64 * 68
    for worker in pl.spmd(64, name_hint='qwen_ffn_gate_up_nz_m64'):
        for task in pl.range(worker, logical_tasks, 64):
            row = task // 68 * 64
            panel = task % 68
            col = panel * 128
            pair_col = panel * 256
            gate_acc = pl.create_tensor([1, 64, 128], dtype=pl.FP32)
            up_acc = pl.create_tensor([1, 64, 128], dtype=pl.FP32)
            for kb in pl.pipeline(0, 20, stage=2):
                a = pl.slice(x, [64, 256], [row, kb * 256])
                gw = pl.slice(gate_up_w, [1, 128, 256], [0, pair_col, kb * 256])
                uw = pl.slice(gate_up_w, [1, 128, 256], [0, pair_col + 128, kb * 256])
                gate_acc = pl.matmul_acc(gate_acc, a, gw, b_trans=True, init_cond=kb == 0)
                up_acc = pl.matmul_acc(up_acc, a, uw, b_trans=True, init_cond=kb == 0)
            gate_rounded = pl.cast(pl.reshape(gate_acc, [64, 128]), pl.BF16, mode='rint')
            up_rounded = pl.cast(pl.reshape(up_acc, [64, 128]), pl.BF16, mode='rint')
            for epilogue in pl.range(64 // 16):
                g = pl.cast(pl.slice(gate_rounded, [16, 128], [epilogue * 16, 0]), pl.FP32)
                u = pl.cast(pl.slice(up_rounded, [16, 128], [epilogue * 16, 0]), pl.FP32)
                e = pl.exp(pl.neg(pl.abs(g)))
                positive = pl.cmp(g, 0.0, cmp_type=5)
                sigmoid = pl.div(pl.sub(e, pl.mul(positive, pl.sub(e, 1.0))), pl.add(e, 1.0), high_precision=True)
                act = pl.cast(pl.mul(g, sigmoid), pl.BF16, mode='rint')
                middle[row + epilogue * 16:row + epilogue * 16 + 16, col:col + 128] = pl.cast(pl.mul(pl.cast(act, pl.FP32), u), pl.BF16, mode='rint')
    return middle


@pl.jit.inline(auto_scope=False)
def ffn_gate_up_nz_m128(x: pl.Tensor, gate_up_w: pl.Tensor[[1, 17408, 5120], pl.BF16, pl.NZ], middle: pl.Tensor, epilogue_rows: pl.constexpr, workers: pl.constexpr, row_tile: pl.constexpr, tail_only: pl.constexpr):
    rows = pl.tensor.dim(x, 0)
    logical_tasks = rows // row_tile * 68
    row_start = 0
    if tail_only:
        logical_tasks = 68
        row_start = rows // 128 * 128
    for worker in pl.spmd(workers, name_hint='qwen_ffn_gate_up_nz_m128'):
        for task in pl.range(worker, logical_tasks, workers):
            row = row_start + task // 68 * row_tile
            panel = task % 68
            col = panel * 128
            pair_col = panel * 256
            gate_acc = pl.create_tensor([1, row_tile, 128], dtype=pl.FP32)
            up_acc = pl.create_tensor([1, row_tile, 128], dtype=pl.FP32)
            for kb in pl.pipeline(0, 20, stage=2):
                a = pl.slice(x, [row_tile, 256], [row, kb * 256])
                gw = pl.slice(gate_up_w, [1, 128, 256], [0, pair_col, kb * 256])
                uw = pl.slice(gate_up_w, [1, 128, 256], [0, pair_col + 128, kb * 256])
                gate_acc = pl.matmul_acc(gate_acc, a, gw, b_trans=True, init_cond=kb == 0)
                up_acc = pl.matmul_acc(up_acc, a, uw, b_trans=True, init_cond=kb == 0)
            # Preserve each original FP32 -> BF16 -> FP32 rounding per element.
            # Slice the accumulator before Cube-to-Vector transfer.
            for epilogue in pl.range(row_tile // epilogue_rows):
                gate_fragment = pl.slice(pl.reshape(gate_acc, [row_tile, 128]), [epilogue_rows, 128], [epilogue * epilogue_rows, 0])
                up_fragment = pl.slice(pl.reshape(up_acc, [row_tile, 128]), [epilogue_rows, 128], [epilogue * epilogue_rows, 0])
                for lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                    gate_rounded = pl.cast(pl.aiv_shard(gate_fragment), pl.BF16, mode='rint')
                    up_rounded = pl.cast(pl.aiv_shard(up_fragment), pl.BF16, mode='rint')
                    g = pl.cast(gate_rounded, pl.FP32)
                    u = pl.cast(up_rounded, pl.FP32)
                    e = pl.exp(pl.neg(pl.abs(g)))
                    positive = pl.cmp(g, 0.0, cmp_type=5)
                    sigmoid = pl.div(pl.sub(e, pl.mul(positive, pl.sub(e, 1.0))), pl.add(e, 1.0), high_precision=True)
                    act = pl.cast(pl.mul(g, sigmoid), pl.BF16, mode='rint')
                    lane_rows = epilogue_rows // 2
                    output_row = row + epilogue * epilogue_rows + lane * lane_rows
                    middle[output_row:output_row + lane_rows, col:col + 128] = pl.cast(
                        pl.mul(pl.cast(act, pl.FP32), u), pl.BF16, mode='rint')
    return middle


@pl.jit.inline(auto_scope=False)
def ffn_gate_up_nz_decode_bypass(x: pl.Tensor, gate_up_w: pl.Tensor[[1, 17408, 5120], pl.BF16, pl.NZ], middle: pl.Tensor, epilogue_rows: pl.constexpr, workers: pl.constexpr, row_tile: pl.constexpr):
    logical_tasks = 68
    for worker in pl.spmd(workers, name_hint='qwen_ffn_gate_up_nz_decode_bypass'):
        pl.set_cache_policy(gate_up_w, pl.CachePolicy.BYPASS)
        for task in pl.range(worker, logical_tasks, workers):
            row = task // 68 * row_tile
            panel = task % 68
            col = panel * 128
            pair_col = panel * 256
            gate_acc = pl.create_tensor([1, row_tile, 128], dtype=pl.FP32)
            up_acc = pl.create_tensor([1, row_tile, 128], dtype=pl.FP32)
            for kb in pl.pipeline(0, 20, stage=2):
                a = pl.slice(x, [row_tile, 256], [row, kb * 256])
                gw = pl.slice(gate_up_w, [1, 128, 256], [0, pair_col, kb * 256])
                uw = pl.slice(gate_up_w, [1, 128, 256], [0, pair_col + 128, kb * 256])
                gate_acc = pl.matmul_acc(gate_acc, a, gw, b_trans=True, init_cond=kb == 0)
                up_acc = pl.matmul_acc(up_acc, a, uw, b_trans=True, init_cond=kb == 0)
            # Preserve each original FP32 -> BF16 -> FP32 rounding per element.
            # Slice the accumulator before Cube-to-Vector transfer.
            for epilogue in pl.range(row_tile // epilogue_rows):
                gate_fragment = pl.slice(pl.reshape(gate_acc, [row_tile, 128]), [epilogue_rows, 128], [epilogue * epilogue_rows, 0])
                up_fragment = pl.slice(pl.reshape(up_acc, [row_tile, 128]), [epilogue_rows, 128], [epilogue * epilogue_rows, 0])
                for lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                    gate_rounded = pl.cast(pl.aiv_shard(gate_fragment), pl.BF16, mode='rint')
                    up_rounded = pl.cast(pl.aiv_shard(up_fragment), pl.BF16, mode='rint')
                    g = pl.cast(gate_rounded, pl.FP32)
                    u = pl.cast(up_rounded, pl.FP32)
                    e = pl.exp(pl.neg(pl.abs(g)))
                    positive = pl.cmp(g, 0.0, cmp_type=5)
                    sigmoid = pl.div(pl.sub(e, pl.mul(positive, pl.sub(e, 1.0))), pl.add(e, 1.0), high_precision=True)
                    act = pl.cast(pl.mul(g, sigmoid), pl.BF16, mode='rint')
                    lane_rows = epilogue_rows // 2
                    output_row = row + epilogue * epilogue_rows + lane * lane_rows
                    middle[output_row:output_row + lane_rows, col:col + 128] = pl.cast(
                        pl.mul(pl.cast(act, pl.FP32), u), pl.BF16, mode='rint')
    return middle


@pl.jit.inline(auto_scope=False)
def ffn_gate_up_nz_prefill(x: pl.Tensor, gate_up_w: pl.Tensor[[1, 17408, 5120], pl.BF16, pl.NZ], middle: pl.Tensor, workers: pl.constexpr):
    rows = pl.tensor.dim(x, 0)
    logical_tasks = rows // 128 * 68
    # Each cluster owns two slots. AIC reuses a slot after both AIVs release it.
    exchange = pl.create_tensor([workers * 2 * 128, 256], dtype=pl.BF16)
    ffts = pl.create_tensor([256], dtype=pl.INT64)
    with pl.spmd(workers, name_hint='qwen_ffn_gate_up_swpipe'):
        worker = pl.tile.get_block_idx()
        pl.system.set_ffts(ffts)
        for task in pl.range(worker, logical_tasks, workers):
            row = task // 68 * 128
            panel = task % 68
            pair_col = panel * 256
            gate_acc = pl.tile.create([128, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
            up_acc = pl.tile.create([128, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
            for kb in pl.pipeline(0, 20, stage=2):
                activation = pl.tile.load(x, [row, kb * 256], [128, 256], target_memory=pl.MemorySpace.Mat)
                gate_panel = pl.tile.load(gate_up_w, [0, pair_col, kb * 256], [1, 128, 256], target_memory=pl.MemorySpace.Mat)
                up_panel = pl.tile.load(gate_up_w, [0, pair_col + 128, kb * 256], [1, 128, 256], target_memory=pl.MemorySpace.Mat)
                gate_weight = pl.tile.transpose_view(pl.tile.reshape(gate_panel, [128, 256]))
                up_weight = pl.tile.transpose_view(pl.tile.reshape(up_panel, [128, 256]))
                gate_acc = pl.tile.matmul_acc(gate_acc, activation, gate_weight, init_cond=kb == 0)
                up_acc = pl.tile.matmul_acc(up_acc, activation, up_weight, init_cond=kb == 0)
            if task // workers >= 2:
                pl.system.sync_wait(1, pipe=pl.PipeType.FIX, core_type=pl.KernelType.AIC)
            exchanged_row = (worker * 2 + task // workers % 2) * 128
            pl.store(gate_acc, [exchanged_row, 0], exchange)
            pl.store(up_acc, [exchanged_row, 128], exchange)
            pl.system.sync_set(0, pipe=pl.PipeType.FIX, ffts_mode=2, core_type=pl.KernelType.AIC)
        for lane in pl.split_aiv(2, mode=pl.SplitMode.NONE):
            for vec_task in pl.range(worker, logical_tasks, workers):
                vec_row = vec_task // 68 * 128
                vec_col = vec_task % 68 * 128
                vec_exchange = (worker * 2 + vec_task // workers % 2) * 128 + lane * 64
                pl.system.sync_wait(0, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
                for stripe in pl.range(2):
                    source_row = vec_exchange + stripe * 32
                    g = pl.cast(pl.load(exchange, [source_row, 0], [32, 128], target_memory=pl.MemorySpace.Vec), pl.FP32)
                    u = pl.cast(pl.load(exchange, [source_row, 128], [32, 128], target_memory=pl.MemorySpace.Vec), pl.FP32)
                    e = pl.exp(pl.neg(pl.abs(g)))
                    positive = pl.tile.select(pl.tile.cmps(g, 0.0, cmp_type=5), pl.tile.full([32, 128], dtype=pl.FP32, value=1.0), 0.0)
                    sigmoid = pl.tile.div(pl.sub(e, pl.mul(positive, pl.sub(e, 1.0))), pl.add(e, 1.0), high_precision=True)
                    act = pl.cast(pl.mul(g, sigmoid), pl.BF16, mode='rint')
                    result = pl.cast(pl.mul(pl.cast(act, pl.FP32), u), pl.BF16, mode='rint')
                    pl.store(result, [vec_row + lane * 64 + stripe * 32, vec_col], middle)
                if vec_task + 2 * workers < logical_tasks:
                    pl.system.sync_set(1, pipe=pl.PipeType.MTE3, ffts_mode=2, core_type=pl.KernelType.AIV)
    return middle


@pl.jit.inline(auto_scope=False)
def ffn_gate_up_nz(x: pl.Tensor, gate_up_w: pl.Tensor, middle: pl.Tensor, use_large_mixed: pl.Scalar[pl.INT32]):
    rows = pl.tensor.dim(x, 0)
    if rows >= 2048:
        middle = ffn_gate_up_nz_prefill(x, gate_up_w, middle, 24)
        if rows % 128 == 96:
            if use_large_mixed == 1:
                # Each NZ weight panel serves all 96 remaining rows.
                middle = ffn_gate_up_nz_m128(x, gate_up_w, middle, 32, 64, 96, tail_only=True)
            else:
                middle = ffn_gate_up_nz_m16_tail(x, gate_up_w, middle)
        elif rows % 128 != 0:
            middle = ffn_gate_up_nz_m16_tail(x, gate_up_w, middle)
    elif rows % 128 == 0:
        middle = ffn_gate_up_nz_m128(x, gate_up_w, middle, 16, 64, 128, tail_only=False)
    elif rows == 80:
        middle = ffn_gate_up_nz_m128(x, gate_up_w, middle, 16, 64, 80, tail_only=False)
    elif rows % 64 == 0:
        middle = ffn_gate_up_nz_m64(x, gate_up_w, middle)
    elif rows == 16:
        middle = ffn_gate_up_nz_m16(x, gate_up_w, middle, last_tile_only=False)
    elif rows == 32:
        middle = ffn_gate_up_nz_m32(x, gate_up_w, middle, after_m64_tiles=False)
    elif rows < 128:
        # Reuse each NZ panel across as many rows as possible before the tail.
        if rows >= 64:
            middle = ffn_gate_up_nz_m64(x, gate_up_w, middle)
        if rows % 64 >= 32:
            middle = ffn_gate_up_nz_m32(x, gate_up_w, middle, after_m64_tiles=True)
        if rows % 32 != 0:
            middle = ffn_gate_up_nz_m16(x, gate_up_w, middle, last_tile_only=True)
    elif rows % 32 == 0:
        middle = ffn_gate_up_nz_m32(x, gate_up_w, middle, after_m64_tiles=False)
    else:
        middle = ffn_gate_up_nz_m16(x, gate_up_w, middle, last_tile_only=False)
    return middle


@pl.jit.inline(auto_scope=False)
def mlp_down_decode_band(x: pl.Tensor[[R, 8704], pl.BF16],
                 weight: pl.Tensor[[5120, 8704], pl.BF16],
                 out: pl.Tensor[[R, 5120], pl.FP32],
                         rows: pl.constexpr, first_row: pl.Scalar[pl.INDEX]):
    with pl.spmd(40, name_hint='qwen_ffn_down_decode_wide'):
        col = pl.tile.get_block_idx() * 128
        acc = pl.create_tensor([rows, 128], dtype=pl.FP32)
        for k in pl.pipeline(0, 17, stage=2):
            a = pl.slice(x, [rows, 512], [first_row, k * 512])
            w = pl.slice(weight, [128, 512], [col, k * 512])
            acc = pl.matmul_acc(acc, a, w, b_trans=True, init_cond=k == 0)
        out[first_row:first_row + rows, col:col + 128] = acc
    return out


@pl.jit.inline(auto_scope=False)
def mlp_down_scratch(ffn_middle_ws: pl.Tensor[[R, 8704], pl.BF16],
                     down_weight: pl.Tensor[[5120, 8704], pl.BF16],
                     out: pl.Tensor[[R, 5120], pl.FP32]):
    rows = pl.tensor.dim(ffn_middle_ws, 0)
    if rows == 80:
        mlp_down_decode_band(ffn_middle_ws, down_weight, out, 80, 0)
    elif rows >= 2048:
        if rows % 256 == 0:
            linear_partial_down_pair_m128(ffn_middle_ws, down_weight, out)
        else:
            linear_partial_m128_ffn_wide(ffn_middle_ws, down_weight, out)
        if rows % 128 != 0:
            linear_partial_m16_ffn_tail(ffn_middle_ws, down_weight, out, 5120, 8704)
    elif rows == 128:
        linear_partial_m128_ffn(ffn_middle_ws, down_weight, out)
    else:
        linear_partial(ffn_middle_ws, down_weight, out, 5120, 8704)
    return out


@pl.jit.inline(auto_scope=False)
def prefill_gate_up_pair_rows(x: pl.Tensor, w: pl.Tensor, out: pl.Tensor):
    rows = pl.tensor.dim(x, 0)
    projected = pl.create_tensor([rows, 17408], dtype=pl.BF16)
    mat_tasks = rows // 256 * 136
    with pl.spmd(pl.system.available_cluster_count(), name_hint="qwen_prefill_gate_up_pair_rows"):
        for task in pl.range(pl.tile.get_block_idx(), mat_tasks, pl.tile.get_block_num()):
            row = task // 136 * 256
            col = task % 136 * 128
            first = pl.tile.create([128, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)
            second = pl.tile.create([128, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)
            for k in pl.pipeline(0, 20, stage=2):
                weights = pl.tile.load(w, [0, col, k * 256], [1, 128, 256], target_memory=pl.Mem.Mat)
                wt = pl.tile.transpose_view(pl.tile.reshape(weights, [128, 256]))
                a = pl.tile.load(x, [row, k * 256], [128, 256], target_memory=pl.Mem.Mat)
                b = pl.tile.load(x, [row + 128, k * 256], [128, 256], target_memory=pl.Mem.Mat)
                first = pl.tile.matmul_acc(first, a, wt, init_cond=k == 0)
                second = pl.tile.matmul_acc(second, b, wt, init_cond=k == 0)
            pl.store(first, [row, col], projected)
            pl.store(second, [row + 128, col], projected)
    vec_tasks = rows // 32 * 68
    with pl.spmd(64, name_hint="qwen_prefill_swiglu_pair_rows"):
        for task in pl.range(pl.tile.get_block_idx(), vec_tasks, pl.tile.get_block_num()):
            row = task // 68 * 32
            panel = task % 68
            gate = pl.cast(pl.tile.load(projected, [row, panel * 256], [32, 128], target_memory=pl.Mem.Vec), pl.FP32)
            up = pl.cast(pl.tile.load(projected, [row, panel * 256 + 128], [32, 128], target_memory=pl.Mem.Vec), pl.FP32)
            exp = pl.exp(pl.neg(pl.abs(gate)))
            positive = pl.tile.select(pl.tile.cmps(gate, 0.0, cmp_type=5),
                                      pl.tile.full([32, 128], dtype=pl.FP32, value=1.0), 0.0)
            sigmoid = pl.div(pl.sub(exp, pl.mul(positive, pl.sub(exp, 1.0))),
                             pl.add(exp, 1.0), high_precision=True)
            silu = pl.cast(pl.mul(gate, sigmoid), pl.BF16, mode="rint")
            product = pl.cast(pl.mul(pl.cast(silu, pl.FP32), up), pl.BF16, mode="rint")
            pl.store(product, [row, panel * 128], out)
    return out


@pl.jit.inline(auto_scope=False)
def mlp_partial_scratch(x: pl.Tensor, gate_up_weight: pl.Tensor, down_weight: pl.Tensor,
                        ffn_partial_out: pl.Tensor[[R, 5120], pl.FP32],
                        ffn_middle_ws: pl.Tensor[[R, 8704], pl.BF16],
                        full_decode: pl.Scalar[pl.INT32], grouped_decode_tp: pl.Scalar[pl.INT32],
                        use_prefill_pair_down: pl.Scalar[pl.INT32]):
    with pl.scope():
        if full_decode == 1:
            ffn_gate_up_nz_decode_bypass(x, gate_up_weight, ffn_middle_ws, 32, 64, 128)
        elif grouped_decode_tp == 1:
            rows = pl.tensor.dim(x, 0)
            if rows == 64:
                ffn_gate_up_nz_decode_bypass(x, gate_up_weight, ffn_middle_ws, 16, 64, 64)
            elif rows == 80:
                ffn_gate_up_nz_decode_bypass(x, gate_up_weight, ffn_middle_ws, 16, 64, 80)
            elif rows == 96:
                ffn_gate_up_nz_decode_bypass(x, gate_up_weight, ffn_middle_ws, 16, 64, 96)
            elif rows == 112:
                ffn_gate_up_nz_decode_bypass(x, gate_up_weight, ffn_middle_ws, 16, 64, 112)
            else:
                ffn_gate_up_nz(x, gate_up_weight, ffn_middle_ws, 0)
        elif use_prefill_pair_down == 1:
            if pl.tensor.dim(x, 0) == 512:
                prefill_gate_up_pair_rows(x, gate_up_weight, ffn_middle_ws)
            else:
                # The aligned single-request prefill uses both AIV lanes while AIC loads the next panel.
                ffn_gate_up_nz_prefill(x, gate_up_weight, ffn_middle_ws, 24)
        else:
            ffn_gate_up_nz(x, gate_up_weight, ffn_middle_ws, 0)
        if full_decode == 1:
            linear_partial_m128_ffn_streaming(ffn_middle_ws, down_weight, ffn_partial_out)
        elif grouped_decode_tp == 1:
            rows = pl.tensor.dim(x, 0)
            if rows == 64:
                mlp_down_decode_band(ffn_middle_ws, down_weight, ffn_partial_out, 64, 0)
            elif rows == 96:
                mlp_down_decode_band(ffn_middle_ws, down_weight, ffn_partial_out, 96, 0)
            elif rows == 112:
                mlp_down_decode_band(ffn_middle_ws, down_weight, ffn_partial_out, 112, 0)
            else:
                mlp_down_scratch(ffn_middle_ws, down_weight, ffn_partial_out)
        elif use_prefill_pair_down == 1:
            if pl.tensor.dim(x, 0) % 256 == 0:
                linear_partial_down_pair_m128(ffn_middle_ws, down_weight, ffn_partial_out)
            else:
                mlp_down_scratch(ffn_middle_ws, down_weight, ffn_partial_out)
        else:
            mlp_down_scratch(ffn_middle_ws, down_weight, ffn_partial_out)
    return ffn_partial_out


def pack_nz_matrix(logical):
    """Pack a 2D BF16 matrix into Ascend fractal NZ layout with unchanged shape."""
    import torch

    if logical.dtype != torch.bfloat16 or logical.ndim != 2:
        raise ValueError("pack_nz_matrix requires a 2D BF16 tensor")
    rows, cols = logical.shape
    c0 = 32 // logical.element_size()
    if rows % 16 or cols % c0:
        raise ValueError("pack_nz_matrix requires rows % 16 == 0 and cols % C0 == 0")
    return (
        logical.reshape(rows // 16, 16, cols // c0, c0)
        .permute(2, 0, 1, 3)
        .contiguous()
        .reshape(rows, cols)
    )


def interleave_gate_up(gate, up):
    """Interleave matching 128-row TP-local gate/up panels before NZ packing."""
    import torch

    if tuple(gate.shape) != (8704, HIDDEN) or tuple(up.shape) != tuple(gate.shape):
        raise ValueError("Unexpected TP-local gate/up shape")
    return torch.stack(
        (gate.reshape(68, 128, HIDDEN), up.reshape(68, 128, HIDDEN)), dim=1
    ).reshape(17408, HIDDEN)


def _unpack_gate_up_nz(packed):
    rows, cols = packed.shape
    c0 = 16
    logical = (
        packed.reshape(cols // c0, rows // 16, 16, c0)
        .permute(1, 2, 0, 3)
        .contiguous()
        .reshape(68, 2, 128, cols)
    )
    gate = logical[:, 0].reshape(8704, cols)
    up = logical[:, 1].reshape(8704, cols)
    return gate, up


@pl.jit(auto_scope=False)
def ffn_fwd(
    x: pl.Tensor[[R, HIDDEN], pl.BF16],
    gate_up_weight: pl.Tensor[[1, 17408, HIDDEN], pl.BF16, pl.NZ],
    down_weight: pl.Tensor[[HIDDEN, 8704], pl.BF16],
    ffn_partial_out: pl.Out[pl.Tensor[[R, HIDDEN], pl.FP32]],
    full_decode: pl.Scalar[pl.INT32],
    grouped_decode_tp: pl.Scalar[pl.INT32],
    use_prefill_pair_down: pl.Scalar[pl.INT32],
):
    rows = pl.tensor.dim(x, 0)
    ffn_middle_ws = pl.create_tensor([rows, 8704], dtype=pl.BF16)
    return mlp_partial_scratch(
        x, gate_up_weight, down_weight, ffn_partial_out, ffn_middle_ws,
        full_decode, grouped_decode_tp, use_prefill_pair_down,
    )


def build_ffn_specs(rows: int, full_decode: int, grouped_decode_tp: int, use_prefill_pair_down: int):
    import torch
    from golden import ScalarSpec, TensorSpec

    def init_x():
        gen = torch.Generator().manual_seed(601 + rows)
        return (torch.randn(rows, HIDDEN, generator=gen) * 0.25).to(torch.bfloat16)

    def init_gate_up():
        gen = torch.Generator().manual_seed(602)
        gate = (torch.randn(8704, HIDDEN, generator=gen) * 0.03).to(torch.bfloat16)
        up = (torch.randn(8704, HIDDEN, generator=gen) * 0.03).to(torch.bfloat16)
        return pack_nz_matrix(interleave_gate_up(gate, up)).unsqueeze(0)

    def init_down():
        gen = torch.Generator().manual_seed(603)
        return (torch.randn(HIDDEN, 8704, generator=gen) * 0.03).to(torch.bfloat16)

    return [
        TensorSpec("x", [rows, HIDDEN], torch.bfloat16, init_value=init_x),
        TensorSpec("gate_up_weight", [1, 17408, HIDDEN], torch.bfloat16, init_value=init_gate_up),
        TensorSpec("down_weight", [HIDDEN, 8704], torch.bfloat16, init_value=init_down),
        TensorSpec("ffn_partial_out", [rows, HIDDEN], torch.float32),
        ScalarSpec("full_decode", torch.int32, full_decode),
        ScalarSpec("grouped_decode_tp", torch.int32, grouped_decode_tp),
        ScalarSpec("use_prefill_pair_down", torch.int32, use_prefill_pair_down),
    ]


def golden_ffn(tensors):
    import torch
    import torch.nn.functional as F

    x = tensors["x"].float()
    gate_w, up_w = _unpack_gate_up_nz(tensors["gate_up_weight"][0])
    gate = (x @ gate_w.float().T).to(torch.bfloat16).float()
    up = (x @ up_w.float().T).to(torch.bfloat16).float()
    middle = (F.silu(gate).to(torch.bfloat16).float() * up).to(torch.bfloat16).float()
    out = middle @ tensors["down_weight"].float().T
    tensors["ffn_partial_out"].copy_(out)


if __name__ == "__main__":
    import argparse

    from golden import ratio_reldiff, run

    parser = argparse.ArgumentParser(description="Qwen3.8-27B BF16 SwiGLU FFN golden test.")
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a2a3", "a5"], default="a2a3")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--compile-only", action="store_true", default=False)
    args = parser.parse_args()

    cases = [
        ("decode_m16", 16, 0, 0, 0),
        ("grouped_m64", 64, 0, 1, 0),
        ("full_decode_m128", 128, 1, 0, 0),
        ("prefill_m512", 512, 0, 0, 1),
        ("prefill_swpipe_m768", 768, 0, 0, 1),
    ]
    for name, rows, full_decode, grouped_decode_tp, use_prefill_pair_down in cases:
        print(f"[case] ffn {name} M={rows}", flush=True)
        result = run(
            fn=ffn_fwd,
            specs=build_ffn_specs(rows, full_decode, grouped_decode_tp, use_prefill_pair_down),
            golden_fn=golden_ffn,
            config=dict(backend_type=args.backend_type, execution_mode=False, device_id=args.device),
            compare_fn={"ffn_partial_out": ratio_reldiff(diff_thd=0.02, pct_thd=0.01)},
            compile_only=args.compile_only,
        )
        if not result.passed:
            if result.error:
                print(result.error)
            raise SystemExit(f"FAILED ffn {name}")
