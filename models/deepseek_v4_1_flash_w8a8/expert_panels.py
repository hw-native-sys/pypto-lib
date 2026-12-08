# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""INT8 NZ weight panels for A3 Prefill experts with many routed rows."""

import pypto.language as pl

@pl.jit.inline(auto_scope=False)
def hot_expert_tile_offsets(
    block: pl.Scalar[pl.INDEX], rows: pl.Scalar[pl.INDEX], columns: pl.Scalar[pl.INDEX],
    row_tile: pl.constexpr, col_tile: pl.constexpr, group_rows: pl.constexpr,
):
    """Schedule neighbouring Cube row tiles together on the same weight panel."""
    first = block // (group_rows * columns) * group_rows
    height = pl.min(group_rows, (rows + row_tile - 1) // row_tile - first)
    within = block % (group_rows * columns)
    return (first + within % height) * row_tile, within // height * col_tile


@pl.jit.inline(auto_scope=False)
def pack_expert_nz_panels(
    weight: pl.Tensor, second_weight: pl.Tensor, projections: pl.constexpr,
    output_width: pl.constexpr, input_width: pl.constexpr,
    n_tile: pl.constexpr, k_stage: pl.constexpr, copy_k: pl.constexpr,
):
    """Pack a projection, or consecutive gate/up projections, for all row chunks."""
    k_panels = input_width // k_stage
    panel_count = projections * output_width // n_tile * k_panels
    panels = pl.create_tensor([panel_count, k_stage, n_tile], dtype=pl.INT8, layout=pl.NZ)
    # A3 can load INT8 NZ into L1. Write its physical [N/32, K, 32] order
    # through the supported whole-allocation flatten, one 32-byte C0 at a time.
    flat = pl.reshape(panels, [projections * output_width * input_width])
    storage = pl.reshape(flat, [projections * output_width * input_width // 32, 32])
    k_copies = input_width // copy_k
    copies = output_width // 32 * k_copies
    workers = pl.min(copies, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="prefill_expert_pack_nz"):
        worker = pl.tile.get_block_idx()
        for job in pl.range(worker, copies, workers):
            column_block = job // k_copies
            k = job % k_copies * copy_k
            panel = column_block // (n_tile // 32) * k_panels + k // k_stage
            column_in_panel = column_block % (n_tile // 32)
            first = (panel * (n_tile // 32) + column_in_panel) * k_stage + k % k_stage
            values = pl.load(weight, [column_block * 32, k], [32, copy_k])
            pl.store(pl.tile.transpose(values, 0, 1), [first, 0], storage)
            if projections == 2:
                up = pl.load(second_weight, [column_block * 32, k], [32, copy_k])
                pl.store(pl.tile.transpose(up, 0, 1), [output_width * input_width // 32 + first, 0], storage)
    return panels


@pl.jit.inline(auto_scope=False)
def expert_nz_product(
    source: pl.Tensor, panels: pl.Tensor, row: pl.Scalar[pl.INDEX], live: pl.Scalar[pl.INDEX],
    col: pl.Scalar[pl.INDEX], width: pl.constexpr, m_tile: pl.constexpr, n_tile: pl.constexpr,
    k_stage: pl.constexpr, k_dot: pl.constexpr,
):
    """Double-buffer GM-to-L1 panels and L1-to-Cube dot products independently."""
    acc = pl.create_tile([m_tile, n_tile], dtype=pl.INT32, target_memory=pl.Mem.Acc, compact=True)
    for k in pl.pipeline(0, width, k_stage, stage=2):
        activation = pl.load(source, [row, k], [m_tile, k_stage], valid_shape=[live, k_stage],
                             target_memory=pl.Mem.Mat)
        index = col // n_tile * (width // k_stage) + k // k_stage
        weight = pl.load(panels, [index, 0, 0], [1, k_stage, n_tile], target_memory=pl.Mem.Mat)
        weight_l1 = pl.tile.reshape(weight, [k_stage, n_tile])
        for inner in pl.pipeline(0, k_stage, k_dot, stage=2):
            left = pl.tile.extract(activation, 0, inner, [m_tile, k_dot], target_memory=pl.Mem.Left)
            right = pl.tile.extract(weight_l1, inner, 0, [k_dot, n_tile], target_memory=pl.Mem.Right)
            acc = pl.tile.matmul_acc(acc, left, right, init_cond=(k + inner == 0))
    return pl.set_validshape(acc, live, n_tile)


@pl.jit.inline(auto_scope=False)
def expert_nz_down(
    payload: pl.Tensor, activation_scale: pl.Tensor, panels: pl.Tensor,
    weight_scale: pl.Tensor, output: pl.Tensor, count: pl.Scalar[pl.INT32],
    width: pl.constexpr, output_width: pl.constexpr, n_tile: pl.constexpr,
    k_stage: pl.constexpr, k_dot: pl.constexpr, row_tile: pl.constexpr,
):
    """Run the routed down projection from NZ panels and apply both scales."""
    columns = output_width // n_tile
    blocks = (count + row_tile - 1) // row_tile * columns
    workers = pl.max(1, pl.min(blocks, pl.system.available_cluster_count()))
    with pl.spmd(
        workers,
        name_hint="routed_down_nz",
        optimizations=[pl.cross_core_slot(slot_num=1)],
    ):
        worker = pl.tile.get_block_idx()
        for block in pl.range(worker, blocks, workers):
            row, col = hot_expert_tile_offsets(
                block, count, columns, row_tile, n_tile, 4,
            )
            live = pl.max(0, pl.min(row_tile, count - row))
            acc = expert_nz_product(
                payload, panels, row, live, col, width, row_tile, n_tile,
                k_stage, k_dot,
            )
            value = pl.cast(acc, pl.FP32)
            token_scale = pl.load(
                activation_scale, [row, 0], [row_tile, 1],
                valid_shape=[live, 1],
            )
            channel_scale = pl.load(weight_scale, [0, col], [1, n_tile])
            value = pl.row_expand_mul(value, token_scale)
            value = pl.col_expand_mul(value, channel_scale)
            value = pl.cast(value, pl.BF16, mode="rint")
            pl.store(pl.set_validshape(value, live, n_tile), [row, col], output)
    return output
