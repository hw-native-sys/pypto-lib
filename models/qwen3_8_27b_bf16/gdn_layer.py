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
"""Gated DeltaNet (GDN) convolution, serial decode, and C128 varlen prefill kernels."""

import pypto.language as pl

from config import (
    B,
    GDN_HEAD_DIM,
    GDN_PREFILL_CHUNK,
    GDN_PREFILL_HEADS,
    GDN_PREFILL_MAX_CHUNKS,
    GDN_PREFILL_VALUE_TILE,
    GDN_PREFILL_WINDOW,
    GDN_PREFILL_WORKERS,
    GDN_SNAP_ROWS,
    MAX_MIXED_LAUNCH_BLOCKS,
    R,
    STATE_SLOTS,
)
from norm_comm import zero_tail

@pl.jit.inline
def delta_ab_decode(
    x: pl.Tensor, aw: pl.Tensor, bw: pl.Tensor, a: pl.Tensor, b: pl.Tensor,
):
    # Each rank owns 24 value heads. delta_parameters reads the first 32 columns.
    with pl.at(level=pl.Level.CORE_GROUP, name_hint='qwen_gdn_ab_decode'):
        a_acc = pl.create_tensor([16, 32], dtype=pl.FP32)
        b_acc = pl.create_tensor([16, 32], dtype=pl.FP32)
        for k in pl.range(10):
            hidden = pl.slice(x, [16, 512], [0, k * 512])
            a_weight = pl.slice(aw, [32, 512], [0, k * 512])
            b_weight = pl.slice(bw, [32, 512], [0, k * 512])
            a_acc = pl.matmul_acc(a_acc, hidden, a_weight, b_trans=True, init_cond=k == 0)
            b_acc = pl.matmul_acc(b_acc, hidden, b_weight, b_trans=True, init_cond=k == 0)
        a[0:16, 0:32] = pl.cast(a_acc, pl.BF16, mode='rint')
        b[0:16, 0:32] = pl.cast(b_acc, pl.BF16, mode='rint')
    return a, b


@pl.jit.inline
def conv_update(projected: pl.Tensor, weight: pl.Tensor, counts: pl.Tensor, row_offsets: pl.Tensor, slots: pl.Tensor, states: pl.Tensor, snapshots: pl.Tensor, out: pl.Tensor, layer: pl.Scalar[pl.INT32], snapshot_mode: pl.Scalar[pl.INT32], max_count: pl.Scalar[pl.INT32], short_decode: pl.Scalar[pl.INT32],
                normalize_decode: pl.Scalar[pl.INT32], qn: pl.Tensor, kn: pl.Tensor,
                compact_snapshots: pl.Scalar[pl.INT32], use_physical_conv: pl.Scalar[pl.INT32]):
    batch = pl.tensor.dim(counts, 0)
    state_slots = pl.tensor.dim(states, 0)
    sequence_groups = pl.min(batch, 3)
    state_rows = pl.reshape(states, [state_slots * 48 * 4, 5120])
    snapshot_rows = pl.reshape(snapshots, [4 * state_slots * 48 * 4, 5120])
    with pl.spmd(sequence_groups * 20, name_hint='qwen_conv_prefix4') as prefix_task:
        worker = pl.tile.get_block_idx()
        col = worker // sequence_groups * 256
        sequence_lane = worker % sequence_groups
        w0 = pl.cast(pl.slice(weight, [1, 256], [0, col]), pl.FP32)
        w1 = pl.cast(pl.slice(weight, [1, 256], [1, col]), pl.FP32)
        w2 = pl.cast(pl.slice(weight, [1, 256], [2, col]), pl.FP32)
        w3 = pl.cast(pl.slice(weight, [1, 256], [3, col]), pl.FP32)
        v_w0 = pl.cast(pl.load(weight, [0, col], [1, 256],
                              target_memory=pl.MemorySpace.Vec), pl.FP32)
        v_w1 = pl.cast(pl.load(weight, [1, col], [1, 256],
                              target_memory=pl.MemorySpace.Vec), pl.FP32)
        v_w2 = pl.cast(pl.load(weight, [2, col], [1, 256],
                              target_memory=pl.MemorySpace.Vec), pl.FP32)
        v_w3 = pl.cast(pl.load(weight, [3, col], [1, 256],
                              target_memory=pl.MemorySpace.Vec), pl.FP32)
        for seq in pl.range(sequence_lane, batch, sequence_groups):
            count = pl.min(pl.read(counts, [seq]), 4)
            offset_row = pl.read(row_offsets, [seq])
            if count > 0:
                slot = pl.read(slots, [seq])
                if normalize_decode == 1:
                    # The four causal outputs are independent once the three
                    # history rows and the packed proposals are in UB.
                    state_base = (slot * 48 + layer) * 4
                    history = pl.load(state_rows, [state_base + 1, col], [3, 256],
                                      target_memory=pl.MemorySpace.Vec)
                    inputs = pl.load(projected, [offset_row, col], [4, 256],
                                     valid_shape=[count, 256],
                                     target_memory=pl.MemorySpace.Vec)
                    history_and_input = pl.tile.full([8, 256], dtype=pl.BF16, value=0.0)
                    history_and_input = pl.tile.assemble(history_and_input, history, [0, 0])
                    history_and_input = pl.tile.assemble(history_and_input, inputs, [3, 0])
                    values = pl.cast(history_and_input, pl.FP32)
                    a0 = pl.tile.slice(values, [4, 256], [0, 0])
                    a1 = pl.tile.slice(values, [4, 256], [1, 0])
                    a2 = pl.tile.slice(values, [4, 256], [2, 0])
                    a3 = pl.tile.slice(values, [4, 256], [3, 0])
                    left = pl.add(pl.tile.col_expand_mul(a0, v_w0), pl.tile.col_expand_mul(a1, v_w1))
                    right = pl.add(pl.tile.col_expand_mul(a2, v_w2), pl.tile.col_expand_mul(a3, v_w3))
                    convolution = pl.cast(pl.cast(pl.add(left, right), pl.BF16, mode='rint'), pl.FP32)
                    exponent = pl.exp(pl.neg(pl.abs(convolution)))
                    positive = pl.tile.select(pl.tile.cmps(convolution, 0.0, cmp_type=5),
                                              pl.tile.full([4, 256], dtype=pl.FP32, value=1.0), 0.0)
                    sigmoid = pl.div(pl.sub(exponent, pl.mul(positive, pl.sub(exponent, 1.0))),
                                     pl.add(exponent, 1.0), high_precision=True)
                    result = pl.cast(pl.mul(convolution, sigmoid), pl.BF16, mode='rint')
                    if col < 2048:
                        # Each panel owns two heads per token. A3 requires the
                        # reduction's column-major result to be 32-byte aligned.
                        heads = pl.tile.reshape(result, [8, 128])
                        head_values = pl.cast(pl.tile.fillpad_expand(heads, [16, 128]), pl.FP32)
                        square = pl.cast(pl.cast(pl.mul(head_values, head_values), pl.BF16, mode='rint'), pl.FP32)
                        norm_scratch = pl.tile.create([16, 128], dtype=pl.FP32)
                        total = pl.tile.reshape(pl.tile.row_sum(square, norm_scratch), [1, 16])
                        rounded_total = pl.cast(pl.cast(total, pl.BF16, mode='rint'), pl.FP32)
                        epsilon_sum = pl.cast(pl.cast(pl.add(rounded_total, 1e-06), pl.BF16, mode='rint'), pl.FP32)
                        inverse = pl.tile.rsqrt(epsilon_sum)
                        inverse_rounded = pl.cast(pl.cast(inverse, pl.BF16, mode='rint'), pl.FP32)
                        scaled_heads = pl.tile.row_expand_mul(head_values, pl.tile.reshape(inverse_rounded, [16, 1]))
                        normalized_heads = pl.cast(pl.cast(scaled_heads, pl.BF16, mode='rint'), pl.FP32)
                        panel = pl.tile.slice(pl.tile.reshape(normalized_heads, [8, 256]), [4, 256], [0, 0],
                                              valid_shape=[count, 256])
                        if col < 1024:
                            scaled_query = pl.mul(panel, 128 ** (-0.5))
                            pl.store(scaled_query, [offset_row, col], qn)
                        else:
                            pl.store(panel, [offset_row, col - 1024], kn)
                    else:
                        pl.store(pl.set_validshape(result, count, 256), [offset_row, col], out)
                    if snapshot_mode > 0:
                        if compact_snapshots == 1:
                            if count > 1:
                                first = pl.tile.slice(history_and_input, [4, 256], [0, 0])
                                pl.store(first, [state_base, col], snapshot_rows)
                        else:
                            for token in pl.range(count):
                                saved = pl.tile.slice(history_and_input, [4, 256], [token, 0])
                                pl.store(saved, [token * state_slots * 48 * 4 + state_base, col], snapshot_rows)
                    final = pl.tile.slice(history_and_input, [4, 256], [count - 1, 0])
                    pl.store(final, [state_base, col], state_rows)
                else:
                    s0 = pl.cast(pl.reshape(pl.slice(states, [1, 1, 1, 256], [slot, layer, 0, col]), [1, 256]), pl.FP32)
                    s1 = pl.cast(pl.reshape(pl.slice(states, [1, 1, 1, 256], [slot, layer, 1, col]), [1, 256]), pl.FP32)
                    s2 = pl.cast(pl.reshape(pl.slice(states, [1, 1, 1, 256], [slot, layer, 2, col]), [1, 256]), pl.FP32)
                    s3 = pl.cast(pl.reshape(pl.slice(states, [1, 1, 1, 256], [slot, layer, 3, col]), [1, 256]), pl.FP32)
                    for token in pl.range(count):
                        x = pl.cast(pl.slice(projected, [1, 256], [offset_row + token, col]), pl.FP32)
                        c = pl.add(pl.add(pl.mul(s1, w0), pl.mul(s2, w1)), pl.add(pl.mul(s3, w2), pl.mul(x, w3)))
                        c = pl.cast(pl.cast(c, pl.BF16, mode='rint'), pl.FP32)
                        sigmoid_arg_4 = c
                        sigmoid_value_4_exp = pl.exp(pl.neg(pl.abs(sigmoid_arg_4)))
                        sigmoid_value_4_pos = pl.cmp(sigmoid_arg_4, 0.0, cmp_type=5)
                        sigmoid_value_4 = pl.div(pl.sub(sigmoid_value_4_exp, pl.mul(sigmoid_value_4_pos, pl.sub(sigmoid_value_4_exp, 1.0))), pl.add(sigmoid_value_4_exp, 1.0), high_precision=True)
                        out[offset_row + token:offset_row + token + 1, col:col + 256] = pl.cast(pl.mul(c, sigmoid_value_4), pl.BF16, mode='rint')
                        s0 = s1
                        s1 = s2
                        s2 = s3
                        s3 = x
                        if snapshot_mode > 0 and token < 4:
                            snapshots[token:token + 1, slot:slot + 1, layer:layer + 1, 0:1, col:col + 256] = pl.reshape(pl.cast(s0, pl.BF16, mode='rint'), [1, 1, 1, 1, 256])
                            snapshots[token:token + 1, slot:slot + 1, layer:layer + 1, 1:2, col:col + 256] = pl.reshape(pl.cast(s1, pl.BF16, mode='rint'), [1, 1, 1, 1, 256])
                            snapshots[token:token + 1, slot:slot + 1, layer:layer + 1, 2:3, col:col + 256] = pl.reshape(pl.cast(s2, pl.BF16, mode='rint'), [1, 1, 1, 1, 256])
                            snapshots[token:token + 1, slot:slot + 1, layer:layer + 1, 3:4, col:col + 256] = pl.reshape(pl.cast(s3, pl.BF16, mode='rint'), [1, 1, 1, 1, 256])
                    states[slot:slot + 1, layer:layer + 1, 0:1, col:col + 256] = pl.reshape(pl.cast(s0, pl.BF16, mode='rint'), [1, 1, 1, 256])
                    states[slot:slot + 1, layer:layer + 1, 1:2, col:col + 256] = pl.reshape(pl.cast(s1, pl.BF16, mode='rint'), [1, 1, 1, 256])
                    states[slot:slot + 1, layer:layer + 1, 2:3, col:col + 256] = pl.reshape(pl.cast(s2, pl.BF16, mode='rint'), [1, 1, 1, 256])
                    states[slot:slot + 1, layer:layer + 1, 3:4, col:col + 256] = pl.reshape(pl.cast(s3, pl.BF16, mode='rint'), [1, 1, 1, 256])
    if max_count > 4:
        # Output t>=4 depends only on projected[t-3:t+1], not recurrent state.
        # Three disjoint time lanes per column partition; the first four rows
        # retain the original BF16/snapshot path above.
        if use_physical_conv == 1:
            with pl.spmd(48, name_hint='qwen_conv_prefill_time16_w320', deps=[prefix_task]) as wide_tail_task:
                wide_time16_worker = pl.tile.get_block_idx()
                wide_time16_col = wide_time16_worker // 3 * 320
                wide_time16_time_lane = wide_time16_worker % 3
                wide_prefill_w0 = pl.cast(pl.load(weight, [0, wide_time16_col], [1, 320], target_memory=pl.MemorySpace.Vec), pl.FP32)
                wide_prefill_w1 = pl.cast(pl.load(weight, [1, wide_time16_col], [1, 320], target_memory=pl.MemorySpace.Vec), pl.FP32)
                wide_prefill_w2 = pl.cast(pl.load(weight, [2, wide_time16_col], [1, 320], target_memory=pl.MemorySpace.Vec), pl.FP32)
                wide_prefill_w3 = pl.cast(pl.load(weight, [3, wide_time16_col], [1, 320], target_memory=pl.MemorySpace.Vec), pl.FP32)
                for wide_time16_seq in pl.range(batch):
                    wide_time16_count = pl.read(counts, [wide_time16_seq])
                    wide_time16_offset_row = pl.read(row_offsets, [wide_time16_seq])
                    if wide_time16_count > 4:
                        for wide_time16_time_tile in pl.range(wide_time16_time_lane, (wide_time16_count - 4 + 15) // 16, 3):
                            wide_time16_token = 4 + wide_time16_time_tile * 16
                            wide_time16_actual = pl.min(16, wide_time16_count - wide_time16_token)
                            wide_window = pl.load(projected, [wide_time16_offset_row + wide_time16_token - 3, wide_time16_col], [19, 320],
                                             valid_shape=[wide_time16_actual + 3, 320], target_memory=pl.MemorySpace.Vec)
                            wide_window_fp32 = pl.tile.fillpad_expand(pl.cast(wide_window, pl.FP32), [19, 320], pad_value=0)
                            wide_x0 = pl.tile.slice(wide_window_fp32, [16, 320], [0, 0])
                            wide_x1 = pl.tile.slice(wide_window_fp32, [16, 320], [1, 0])
                            wide_x2 = pl.tile.slice(wide_window_fp32, [16, 320], [2, 0])
                            wide_x3 = pl.tile.slice(wide_window_fp32, [16, 320], [3, 0])
                            wide_prefill_c = pl.add(pl.add(pl.tile.col_expand_mul(wide_x0, wide_prefill_w0), pl.tile.col_expand_mul(wide_x1, wide_prefill_w1)), pl.add(pl.tile.col_expand_mul(wide_x2, wide_prefill_w2), pl.tile.col_expand_mul(wide_x3, wide_prefill_w3)))
                            wide_prefill_c = pl.cast(pl.cast(wide_prefill_c, pl.BF16, mode='rint'), pl.FP32)
                            wide_prefill_e = pl.exp(pl.neg(pl.abs(wide_prefill_c)))
                            wide_prefill_positive = pl.tile.select(pl.tile.cmps(wide_prefill_c, 0.0, cmp_type=5), pl.tile.full([16, 320], dtype=pl.FP32, value=1.0), 0.0)
                            wide_prefill_sigmoid = pl.div(pl.sub(wide_prefill_e, pl.mul(wide_prefill_positive, pl.sub(wide_prefill_e, 1.0))), pl.add(wide_prefill_e, 1.0), high_precision=True)
                            wide_prefill_result = pl.set_validshape(pl.cast(pl.mul(wide_prefill_c, wide_prefill_sigmoid), pl.BF16, mode='rint'), wide_time16_actual, 320)
                            pl.store(wide_prefill_result, [wide_time16_offset_row + wide_time16_token, wide_time16_col], out)
                        # Unique time-lane owner; final history is part of the same
                        # output-writing task, so all projected readers complete
                        # before the convolved consumer and next-layer reuse.
                        if wide_time16_time_lane == 0:
                            wide_time16_slot = pl.read(slots, [wide_time16_seq])
                            wide_time16_final_history = pl.slice(projected, [4, 320], [wide_time16_offset_row + wide_time16_count - 4, wide_time16_col])
                            states[wide_time16_slot:wide_time16_slot + 1, layer:layer + 1, 0:4, wide_time16_col:wide_time16_col + 320] = pl.reshape(wide_time16_final_history, [1, 1, 4, 320])
        else:
            with pl.spmd(60, name_hint='qwen_conv_prefill_time16', deps=[prefix_task]) as tail_task:
                time16_worker = pl.tile.get_block_idx()
                time16_col = time16_worker // 3 * 256
                time16_time_lane = time16_worker % 3
                prefill_w0 = pl.cast(pl.load(weight, [0, time16_col], [1, 256], target_memory=pl.MemorySpace.Vec), pl.FP32)
                prefill_w1 = pl.cast(pl.load(weight, [1, time16_col], [1, 256], target_memory=pl.MemorySpace.Vec), pl.FP32)
                prefill_w2 = pl.cast(pl.load(weight, [2, time16_col], [1, 256], target_memory=pl.MemorySpace.Vec), pl.FP32)
                prefill_w3 = pl.cast(pl.load(weight, [3, time16_col], [1, 256], target_memory=pl.MemorySpace.Vec), pl.FP32)
                for time16_seq in pl.range(batch):
                    time16_count = pl.read(counts, [time16_seq])
                    time16_offset_row = pl.read(row_offsets, [time16_seq])
                    if time16_count > 4:
                        for time16_time_tile in pl.range(time16_time_lane, (time16_count - 4 + 15) // 16, 3):
                            time16_token = 4 + time16_time_tile * 16
                            time16_actual = pl.min(16, time16_count - time16_token)
                            window = pl.load(projected, [time16_offset_row + time16_token - 3, time16_col], [19, 256],
                                             valid_shape=[time16_actual + 3, 256], target_memory=pl.MemorySpace.Vec)
                            window_fp32 = pl.tile.fillpad_expand(pl.cast(window, pl.FP32), [19, 256], pad_value=0)
                            x0 = pl.tile.slice(window_fp32, [16, 256], [0, 0])
                            x1 = pl.tile.slice(window_fp32, [16, 256], [1, 0])
                            x2 = pl.tile.slice(window_fp32, [16, 256], [2, 0])
                            x3 = pl.tile.slice(window_fp32, [16, 256], [3, 0])
                            prefill_c = pl.add(pl.add(pl.tile.col_expand_mul(x0, prefill_w0), pl.tile.col_expand_mul(x1, prefill_w1)), pl.add(pl.tile.col_expand_mul(x2, prefill_w2), pl.tile.col_expand_mul(x3, prefill_w3)))
                            prefill_c = pl.cast(pl.cast(prefill_c, pl.BF16, mode='rint'), pl.FP32)
                            prefill_e = pl.exp(pl.neg(pl.abs(prefill_c)))
                            prefill_positive = pl.tile.select(pl.tile.cmps(prefill_c, 0.0, cmp_type=5), pl.tile.full([16, 256], dtype=pl.FP32, value=1.0), 0.0)
                            prefill_sigmoid = pl.div(pl.sub(prefill_e, pl.mul(prefill_positive, pl.sub(prefill_e, 1.0))), pl.add(prefill_e, 1.0), high_precision=True)
                            prefill_result = pl.set_validshape(pl.cast(pl.mul(prefill_c, prefill_sigmoid), pl.BF16, mode='rint'), time16_actual, 256)
                            pl.store(prefill_result, [time16_offset_row + time16_token, time16_col], out)
                        # Unique time-lane owner; final history is part of the same
                        # output-writing task, so all projected readers complete
                        # before the convolved consumer and next-layer reuse.
                        if time16_time_lane == 0:
                            time16_slot = pl.read(slots, [time16_seq])
                            time16_final_history = pl.slice(projected, [4, 256], [time16_offset_row + time16_count - 4, time16_col])
                            states[time16_slot:time16_slot + 1, layer:layer + 1, 0:4, time16_col:time16_col + 256] = pl.reshape(time16_final_history, [1, 1, 4, 256])
    if short_decode == 0:
        out = zero_tail(out, counts, row_offsets, 5120)
    return (out, states, snapshots)


@pl.jit.inline
def delta_parameters(a: pl.Tensor, b: pl.Tensor, a_log: pl.Tensor, dt: pl.Tensor, g: pl.Tensor, beta: pl.Tensor, tile_rows: pl.constexpr):
    rows = pl.tensor.dim(a, 0)
    logical_tiles = rows // tile_rows
    workers = pl.min(logical_tiles, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint='qwen_gdn_parameters'):
        for tile in pl.range(pl.tile.get_block_idx(), logical_tiles, workers):
            row = tile * tile_rows
            av = pl.cast(pl.slice(a, [tile_rows, 32], [row, 0]), pl.FP32)
            bv = pl.cast(pl.slice(b, [tile_rows, 32], [row, 0]), pl.FP32)
            al = pl.cast(pl.slice(a_log, [1, 32], [0, 0]), pl.FP32)
            bias = pl.cast(pl.slice(dt, [1, 32], [0, 0]), pl.FP32)
            x = pl.col_expand_add(av, bias)
            softplus = pl.add(pl.maximum(x, 0.0), pl.log(pl.add(pl.exp(pl.neg(pl.abs(x))), 1.0)))
            g[row:row + tile_rows, 0:32] = pl.neg(pl.col_expand_mul(softplus, pl.exp(al)))
            e = pl.exp(pl.neg(pl.abs(bv)))
            pos = pl.cmp(bv, 0.0, cmp_type=5)
            value = pl.div(pl.sub(e, pl.mul(pos, pl.sub(e, 1.0))), pl.add(e, 1.0), high_precision=True)
            beta[row:row + tile_rows, 0:32] = pl.cast(pl.cast(value, pl.BF16, mode='rint'), pl.FP32)
    return (g, beta)


@pl.jit.inline
def delta_ab_prefill_tiles(
    x: pl.Tensor, aw: pl.Tensor, bw: pl.Tensor, log_alpha: pl.Tensor, time_bias: pl.Tensor,
    decay: pl.Tensor, beta: pl.Tensor,
    row_start: pl.Scalar[pl.INDEX], tile_count: pl.Scalar[pl.INDEX], tile_rows: pl.constexpr,
):
    workers = pl.min(tile_count, 64)
    for worker in pl.spmd(workers, name_hint="qwen_gdn_ab_live_columns"):
        for tile in pl.range(worker, tile_count, workers):
            row = row_start + tile * tile_rows
            a_acc = pl.tile.create([tile_rows, 32], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
            b_acc = pl.tile.create([tile_rows, 32], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
            for panel in pl.pipeline(0, 10, stage=2):
                h = pl.tile.load(x, [row, panel * 512], [tile_rows, 512], target_memory=pl.MemorySpace.Mat)
                a_weight = pl.tile.load(aw, [0, panel * 512], [32, 512], target_memory=pl.MemorySpace.Mat)
                b_weight = pl.tile.load(bw, [0, panel * 512], [32, 512], target_memory=pl.MemorySpace.Mat)
                a_acc = pl.tile.matmul_acc(a_acc, h, pl.tile.transpose_view(a_weight), init_cond=panel == 0)
                b_acc = pl.tile.matmul_acc(b_acc, h, pl.tile.transpose_view(b_weight), init_cond=panel == 0)
            for lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                a = pl.tile.cast(pl.tile.cast(pl.aiv_shard(a_acc), pl.BF16, mode="rint"), pl.FP32)
                b = pl.tile.cast(pl.tile.cast(pl.aiv_shard(b_acc), pl.BF16, mode="rint"), pl.FP32)
                alpha = pl.cast(pl.load(log_alpha, [0, 0], [1, 32]), pl.FP32)
                bias = pl.cast(pl.load(time_bias, [0, 0], [1, 32]), pl.FP32)
                shifted = pl.col_expand_add(a, bias)
                softplus = pl.add(pl.maximum(shifted, 0.0), pl.log(pl.add(pl.exp(pl.neg(pl.abs(shifted))), 1.0)))
                pl.tile.store(pl.neg(pl.col_expand_mul(softplus, pl.exp(alpha))), [row + lane * (tile_rows // 2), 0], decay)
                exponent = pl.exp(pl.neg(pl.abs(b)))
                positive = pl.tile.select(pl.tile.cmps(b, 0.0, cmp_type=5),
                                          pl.tile.full([tile_rows // 2, 32], dtype=pl.FP32, value=1.0), 0.0)
                sigmoid = pl.div(pl.sub(exponent, pl.mul(positive, pl.sub(exponent, 1.0))),
                                pl.add(exponent, 1.0), high_precision=True)
                pl.tile.store(pl.cast(pl.cast(sigmoid, pl.BF16, mode="rint"), pl.FP32), [row + lane * (tile_rows // 2), 0], beta)


@pl.jit.inline
def delta_ab_prefill_projection(
    x: pl.Tensor, aw: pl.Tensor, bw: pl.Tensor, a_out: pl.Tensor, b_out: pl.Tensor,
    row_start: pl.Scalar[pl.INDEX], tile_count: pl.Scalar[pl.INDEX], tile_rows: pl.constexpr,
):
    workers = pl.min(tile_count, 64)
    for worker in pl.spmd(workers, name_hint="qwen_gdn_ab_projection"):
        for tile in pl.range(worker, tile_count, workers):
            row = row_start + tile * tile_rows
            a_acc = pl.tile.create([tile_rows, 32], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
            b_acc = pl.tile.create([tile_rows, 32], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
            for panel in pl.pipeline(0, 10, stage=2):
                h = pl.tile.load(x, [row, panel * 512], [tile_rows, 512], target_memory=pl.MemorySpace.Mat)
                a_weight = pl.tile.load(aw, [0, panel * 512], [32, 512], target_memory=pl.MemorySpace.Mat)
                b_weight = pl.tile.load(bw, [0, panel * 512], [32, 512], target_memory=pl.MemorySpace.Mat)
                a_acc = pl.tile.matmul_acc(a_acc, h, pl.tile.transpose_view(a_weight), init_cond=panel == 0)
                b_acc = pl.tile.matmul_acc(b_acc, h, pl.tile.transpose_view(b_weight), init_cond=panel == 0)
            pl.store(a_acc, [row, 0], a_out)
            pl.store(b_acc, [row, 0], b_out)


@pl.jit.inline
def delta_normalize_qk_tile(conv: pl.Tensor, row: pl.Scalar[pl.INDEX],
                            head: pl.Scalar[pl.INDEX], valid: pl.Scalar[pl.INDEX],
                            tile_rows: pl.constexpr):
    q_tile = pl.slice(conv, [tile_rows, 128], [row, head * 128], valid_shape=[valid, 128])
    k_tile = pl.slice(conv, [tile_rows, 128], [row, 1024 + head * 128], valid_shape=[valid, 128])
    q0 = pl.cast(pl.set_validshape(pl.fillpad(q_tile, pad_value=pl.PadValue.zero), tile_rows, 128), pl.FP32)
    k0 = pl.cast(pl.set_validshape(pl.fillpad(k_tile, pad_value=pl.PadValue.zero), tile_rows, 128), pl.FP32)
    qs = pl.cast(pl.cast(pl.mul(q0, q0), pl.BF16, mode='rint'), pl.FP32)
    ks = pl.cast(pl.cast(pl.mul(k0, k0), pl.BF16, mode='rint'), pl.FP32)
    qsum = pl.cast(pl.cast(pl.reshape(pl.row_sum(qs), [1, tile_rows]), pl.BF16, mode='rint'), pl.FP32)
    ksum = pl.cast(pl.cast(pl.reshape(pl.row_sum(ks), [1, tile_rows]), pl.BF16, mode='rint'), pl.FP32)
    qeps = pl.cast(pl.cast(pl.add(qsum, 1e-06), pl.BF16, mode='rint'), pl.FP32)
    keps = pl.cast(pl.cast(pl.add(ksum, 1e-06), pl.BF16, mode='rint'), pl.FP32)
    qi = pl.reshape(pl.cast(pl.cast(pl.rsqrt(qeps, high_precision=True), pl.BF16, mode='rint'), pl.FP32), [tile_rows, 1])
    ki = pl.reshape(pl.cast(pl.cast(pl.rsqrt(keps, high_precision=True), pl.BF16, mode='rint'), pl.FP32), [tile_rows, 1])
    qn = pl.mul(pl.cast(pl.cast(pl.row_expand_mul(q0, qi), pl.BF16, mode='rint'), pl.FP32), 128 ** (-0.5))
    kn = pl.cast(pl.cast(pl.row_expand_mul(k0, ki), pl.BF16, mode='rint'), pl.FP32)
    return qn, kn


@pl.jit.inline
def delta_normalize(conv: pl.Tensor, qn: pl.Tensor, kn: pl.Tensor, active_rows: pl.Scalar[pl.INDEX]):
    rows = pl.tensor.dim(conv, 0)
    logical_tasks = rows // 16 * 8
    physical_blocks = pl.min(logical_tasks, MAX_MIXED_LAUNCH_BLOCKS)
    with pl.spmd(physical_blocks, name_hint='qwen_delta_qk_norm'):
        for task in pl.range(pl.tile.get_block_idx(), logical_tasks, physical_blocks):
            row = task // 8 * 16
            head = task % 8
            valid = pl.min(16, active_rows - row)
            q_values, k_values = delta_normalize_qk_tile(conv, row, head, valid, 16)
            qn[row:row + 16, head * 128:head * 128 + 128] = q_values
            kn[row:row + 16, head * 128:head * 128 + 128] = k_values
    return (qn, kn)


@pl.jit.inline
def delta_normalize_short_qk(conv: pl.Tensor, qn: pl.Tensor, kn: pl.Tensor,
                              counts: pl.Tensor, row_offsets: pl.Tensor):
    batch = pl.tensor.dim(counts, 0)
    physical_blocks = pl.min(batch * 8, MAX_MIXED_LAUNCH_BLOCKS)
    with pl.spmd(physical_blocks, name_hint="qwen_delta_short_qk_norm"):
        for task in pl.range(pl.tile.get_block_idx(), batch * 8, physical_blocks):
            sequence = task // 8
            head = task % 8
            valid = pl.cast(pl.read(counts, [sequence]), pl.INDEX)
            if valid > 0 and valid <= 16:
                row = pl.cast(pl.read(row_offsets, [sequence]), pl.INDEX)
                q_values, k_values = delta_normalize_qk_tile(conv, row, head, valid, 16)
                qn = pl.assemble(qn, pl.set_validshape(q_values, valid, 128), [row, head * 128])
                kn = pl.assemble(kn, pl.set_validshape(k_values, valid, 128), [row, head * 128])
    return qn, kn


@pl.jit.inline
def delta_gate(core: pl.Tensor, z: pl.Tensor, norm: pl.Tensor, out: pl.Tensor, active_rows: pl.Scalar[pl.INDEX]):
    rows = pl.tensor.dim(core, 0)
    logical_tasks = rows // 16 * 24
    physical_blocks = pl.min(logical_tasks, MAX_MIXED_LAUNCH_BLOCKS)
    with pl.spmd(physical_blocks, name_hint='qwen_delta_gate'):
        for task in pl.range(pl.tile.get_block_idx(), logical_tasks, physical_blocks):
            row = task // 24 * 16
            col = task % 24 * 128
            valid = pl.min(16, active_rows - row)
            core_tile = pl.slice(core, [16, 128], [row, col], valid_shape=[valid, 128])
            gate_tile = pl.slice(z, [16, 128], [row, col], valid_shape=[valid, 128])
            x = pl.cast(pl.set_validshape(pl.fillpad(core_tile, pad_value=pl.PadValue.zero), 16, 128), pl.FP32)
            gate = pl.cast(pl.set_validshape(pl.fillpad(gate_tile, pad_value=pl.PadValue.zero), 16, 128), pl.FP32)
            inv = pl.reshape(pl.rsqrt(pl.add(pl.mul(pl.reshape(pl.row_sum(pl.mul(x, x)), [1, 16]), 1.0 / 128), 1e-06), high_precision=True), [16, 1])
            normalized = pl.cast(pl.row_expand_mul(x, inv), pl.BF16, mode='rint')
            weighted = pl.cast(pl.col_expand_mul(pl.cast(normalized, pl.FP32), pl.cast(pl.slice(norm, [1, 128], [0, 0]), pl.FP32)), pl.BF16, mode='rint')
            sigmoid_arg_2 = gate
            sigmoid_value_2_exp = pl.exp(pl.neg(pl.abs(sigmoid_arg_2)))
            sigmoid_value_2_pos = pl.cmp(sigmoid_arg_2, 0.0, cmp_type=5)
            sigmoid_value_2 = pl.div(pl.sub(sigmoid_value_2_exp, pl.mul(sigmoid_value_2_pos, pl.sub(sigmoid_value_2_exp, 1.0))), pl.add(sigmoid_value_2_exp, 1.0), high_precision=True)
            result = pl.cast(pl.mul(pl.cast(weighted, pl.FP32), pl.mul(gate, sigmoid_value_2)), pl.BF16, mode='rint')
            out = pl.assemble(out, pl.set_validshape(result, valid, 128), [row, col])
    return out


@pl.jit.inline
def delta_gate_prefill(core: pl.Tensor, z: pl.Tensor, norm: pl.Tensor, out: pl.Tensor, active_rows: pl.Scalar[pl.INDEX]):
    rows = pl.tensor.dim(core, 0)
    logical_tasks = rows // 32 * 24
    physical_blocks = pl.min(logical_tasks, pl.system.available_aiv_count())
    with pl.spmd(physical_blocks, name_hint='qwen_delta_gate_m32'):
        gamma = pl.cast(pl.slice(norm, [1, 128], [0, 0]), pl.FP32)
        for task in pl.range(pl.tile.get_block_idx(), logical_tasks, physical_blocks):
            row = task // 24 * 32
            col = task % 24 * 128
            valid = pl.min(32, active_rows - row)
            core_tile = pl.slice(core, [32, 128], [row, col], valid_shape=[valid, 128])
            gate_tile = pl.slice(z, [32, 128], [row, col], valid_shape=[valid, 128])
            x = pl.cast(pl.set_validshape(pl.fillpad(core_tile, pad_value=pl.PadValue.zero), 32, 128), pl.FP32)
            gate = pl.cast(pl.set_validshape(pl.fillpad(gate_tile, pad_value=pl.PadValue.zero), 32, 128), pl.FP32)
            inv = pl.reshape(pl.rsqrt(pl.add(pl.mul(pl.reshape(pl.row_sum(pl.mul(x, x)), [1, 32]), 1.0 / 128), 1e-06), high_precision=True), [32, 1])
            normalized = pl.cast(pl.row_expand_mul(x, inv), pl.BF16, mode='rint')
            weighted = pl.cast(pl.col_expand_mul(pl.cast(normalized, pl.FP32), gamma), pl.BF16, mode='rint')
            sigmoid_arg_2 = gate
            sigmoid_value_2_exp = pl.exp(pl.neg(pl.abs(sigmoid_arg_2)))
            sigmoid_value_2_pos = pl.cmp(sigmoid_arg_2, 0.0, cmp_type=5)
            sigmoid_value_2 = pl.div(pl.sub(sigmoid_value_2_exp, pl.mul(sigmoid_value_2_pos, pl.sub(sigmoid_value_2_exp, 1.0))), pl.add(sigmoid_value_2_exp, 1.0), high_precision=True)
            result = pl.cast(pl.mul(pl.cast(weighted, pl.FP32), pl.mul(gate, sigmoid_value_2)), pl.BF16, mode='rint')
            out = pl.assemble(out, pl.set_validshape(result, valid, 128), [row, col])
    return out


@pl.jit.inline
def delta_gate_mixed(core: pl.Tensor, z: pl.Tensor, norm: pl.Tensor, out: pl.Tensor, active_rows: pl.Scalar[pl.INDEX]):
    rows = pl.tensor.dim(core, 0)
    logical_tasks = rows // 32 * 24
    physical_blocks = pl.min(logical_tasks, pl.system.available_aiv_count())
    with pl.spmd(physical_blocks, name_hint='qwen_delta_gate_mixed_m32'):
        gamma = pl.cast(pl.slice(norm, [1, 128], [0, 0]), pl.FP32)
        worker = pl.tile.get_block_idx()
        waves = (logical_tasks - worker + physical_blocks - 1) // physical_blocks
        for wave in pl.pipeline(0, waves, stage=2):
            task = wave * physical_blocks + worker
            row = task // 24 * 32
            col = task % 24 * 128
            valid = pl.min(32, active_rows - row)
            core_tile = pl.slice(core, [32, 128], [row, col], valid_shape=[valid, 128])
            gate_tile = pl.slice(z, [32, 128], [row, col], valid_shape=[valid, 128])
            x = pl.cast(pl.set_validshape(pl.fillpad(core_tile, pad_value=pl.PadValue.zero), 32, 128), pl.FP32)
            gate = pl.cast(pl.set_validshape(pl.fillpad(gate_tile, pad_value=pl.PadValue.zero), 32, 128), pl.FP32)
            inv = pl.reshape(pl.rsqrt(pl.add(pl.mul(pl.reshape(pl.row_sum(pl.mul(x, x)), [1, 32]), 1.0 / 128), 1e-06), high_precision=True), [32, 1])
            normalized = pl.cast(pl.row_expand_mul(x, inv), pl.BF16, mode='rint')
            weighted = pl.cast(pl.col_expand_mul(pl.cast(normalized, pl.FP32), gamma), pl.BF16, mode='rint')
            sigmoid_arg_2 = gate
            sigmoid_value_2_exp = pl.exp(pl.neg(pl.abs(sigmoid_arg_2)))
            sigmoid_value_2_pos = pl.cmp(sigmoid_arg_2, 0.0, cmp_type=5)
            sigmoid_value_2 = pl.div(pl.sub(sigmoid_value_2_exp, pl.mul(sigmoid_value_2_pos, pl.sub(sigmoid_value_2_exp, 1.0))), pl.add(sigmoid_value_2_exp, 1.0), high_precision=True)
            result = pl.cast(pl.mul(pl.cast(weighted, pl.FP32), pl.mul(gate, sigmoid_value_2)), pl.BF16, mode='rint')
            out = pl.assemble(out, pl.set_validshape(result, valid, 128), [row, col])
    return out


@pl.jit.inline
def reconstruct_third_gdn_snapshot(snapshot_rows: pl.Tensor, state_row: pl.Scalar[pl.INDEX]):
    # The second bank is exact, and the third holds one update's FP32 operands.
    bank_rows = pl.tensor.dim(snapshot_rows, 0) // 4
    previous = pl.load(snapshot_rows, [bank_rows + state_row, 0], [64, 128],
                       target_memory=pl.MemorySpace.Vec)
    factor_row = 2 * bank_rows + state_row
    decay = pl.load(snapshot_rows, [factor_row, 0], [1, 128], target_memory=pl.MemorySpace.Vec)
    key = pl.load(snapshot_rows, [factor_row + 1, 0], [1, 128], target_memory=pl.MemorySpace.Vec)
    factor = pl.load(snapshot_rows, [factor_row + 2, 0], [1, 64], target_memory=pl.MemorySpace.Vec)
    delta = pl.tile.reshape(factor, [64, 1])
    decayed = pl.col_expand_mul(previous, decay)
    broadcast = pl.row_expand_mul(pl.tile.full([64, 128], dtype=pl.FP32, value=1.0), delta)
    return pl.add(decayed, pl.col_expand_mul(broadcast, key))


@pl.jit.inline
def delta_serial_prefix(
    conv: pl.Tensor, qn: pl.Tensor, kn: pl.Tensor, log_decay: pl.Tensor, beta: pl.Tensor,
    counts: pl.Tensor, row_offsets: pl.Tensor, slots: pl.Tensor,
    states: pl.Tensor, snapshots: pl.Tensor, out: pl.Tensor,
    layer: pl.Scalar[pl.INT32], snapshot_mode: pl.Scalar[pl.INT32], resume_counts: pl.Tensor,
    tile_rows: pl.constexpr,
):
    batch = pl.tensor.dim(counts, 0)
    state_slots = pl.tensor.dim(states, 0)
    snapshot_rows = pl.reshape(snapshots, [state_slots * 48 * GDN_SNAP_ROWS, 128])
    state_rows = pl.reshape(states, [state_slots * 48 * 3072, 128])
    logical = batch * 24
    physical = pl.min(logical, 64)
    if tile_rows == 4:
        if snapshot_mode > 0:
            # Keep verification in one AIV wave and spread all heads across it.
            physical = pl.min(logical, pl.system.available_aiv_count())
    with pl.spmd(physical, name_hint="gdn_serial_prefix_resident_qkv"):
        for task in pl.range(pl.tile.get_block_idx(), logical, pl.tile.get_block_num()):
            sequence = task // 24
            head = task % 24
            count = pl.cast(pl.read(counts, [sequence]), pl.INDEX)
            if count > 0 and count <= tile_rows:
                slot = pl.cast(pl.read(slots, [sequence]), pl.INDEX)
                offset = pl.cast(pl.read(row_offsets, [sequence]), pl.INDEX)
                # Share the token data across the two V slices of this head.
                qk_col = head // 3 * 128
                source = offset
                source_count = count
                token_base = pl.cast(0, pl.INDEX)
                if tile_rows == 16:
                    source = pl.min(offset, pl.tensor.dim(conv, 0) - 16)
                    source_count = pl.cast(16, pl.INDEX)
                    token_base = offset - source
                q_chunk = pl.load(qn, [source, qk_col], [tile_rows, 128], valid_shape=[source_count, 128], target_memory=pl.MemorySpace.Vec)
                k_chunk = pl.load(kn, [source, qk_col], [tile_rows, 128], valid_shape=[source_count, 128], target_memory=pl.MemorySpace.Vec)
                v_chunk = pl.load(conv, [source, 2048 + head * 128], [tile_rows, 128], valid_shape=[source_count, 128], target_memory=pl.MemorySpace.Vec)
                # The token loop only slices rows loaded above. Expose the
                # physical shape for tile views without initializing unused rows.
                q_tile = pl.tile.set_validshape(q_chunk, tile_rows, 128)
                k_tile = pl.tile.set_validshape(k_chunk, tile_rows, 128)
                v_tile = pl.tile.set_validshape(v_chunk, tile_rows, 128)
                base_state = (slot * 48 + layer) * 3072 + head * 128
                snap_base = (slot * 48 + layer) * GDN_SNAP_ROWS
                reduce_scratch = pl.create_tile([64, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
                for value_half in pl.range(2):
                    value_col = value_half * 64
                    state_row = base_state + value_col
                    vh_idx = head * 2 + value_half
                    carried = pl.load(state_rows, [state_row, 0], [64, 128], target_memory=pl.MemorySpace.Vec)
                    if snapshot_mode > 0 and count > 1 and count <= 4:
                        pl.store(carried, [snap_base + head * 128 + value_col, 0], snapshot_rows)
                    for token, (previous,) in pl.range(count, init_values=(carried,)):
                        row = offset + token
                        tile_row = token_base + token
                        query = pl.tile.slice(q_tile, [1, 128], [tile_row, 0])
                        key = pl.tile.slice(k_tile, [1, 128], [tile_row, 0])
                        value = pl.cast(pl.tile.slice(v_tile, [1, 64], [tile_row, value_col]), pl.FP32)
                        gate = pl.read(log_decay, [row, head])
                        beta_value = pl.read(beta, [row, head])
                        decay = pl.exp(pl.mul(pl.tile.full([1, 128], dtype=pl.FP32, value=1.0), gate))
                        decayed = pl.col_expand_mul(previous, decay)
                        remembered = pl.row_sum(pl.col_expand_mul(decayed, key), reduce_scratch)
                        delta = pl.mul(pl.sub(pl.tile.reshape(value, [64, 1]), remembered), beta_value)
                        delta_broadcast = pl.row_expand_mul(pl.tile.full([64, 128], dtype=pl.FP32, value=1.0), delta)
                        updated = pl.add(decayed, pl.col_expand_mul(delta_broadcast, key))
                        result = pl.tile.reshape(pl.row_sum(pl.col_expand_mul(updated, query), reduce_scratch), [1, 64])
                        pl.store(pl.cast(result, pl.BF16, mode="rint"), [row, head * 128 + value_col], out)
                        if snapshot_mode > 0 and count <= 4 and token + 1 < count:
                            op_row = snap_base + 3072 + (vh_idx * 3 + token) * 3
                            pl.store(decay, [op_row, 0], snapshot_rows)
                            pl.store(key, [op_row + 1, 0], snapshot_rows)
                            pl.store(pl.tile.reshape(delta, [1, 64]), [op_row + 2, 0], snapshot_rows)
                        final_state, = pl.yield_(updated)
                    pl.store(final_state, [state_row, 0], state_rows)


@pl.jit.inline
def delta_serial_prefix_gated(
    conv: pl.Tensor, qn: pl.Tensor, kn: pl.Tensor, log_decay: pl.Tensor, beta: pl.Tensor,
    counts: pl.Tensor, row_offsets: pl.Tensor, slots: pl.Tensor,
    states: pl.Tensor, snapshots: pl.Tensor, out: pl.Tensor,
    layer: pl.Scalar[pl.INT32], snapshot_mode: pl.Scalar[pl.INT32], resume_counts: pl.Tensor,
    z: pl.Tensor, norm: pl.Tensor, compress_third: pl.constexpr,
):
    batch = pl.tensor.dim(counts, 0)
    state_slots = pl.tensor.dim(states, 0)
    snapshot_rows = pl.reshape(snapshots, [state_slots * 48 * GDN_SNAP_ROWS, 128])
    state_rows = pl.reshape(states, [state_slots * 48 * 3072, 128])
    logical = batch * 24
    physical = pl.min(logical, 64)
    if snapshot_mode > 0:
        physical = pl.min(logical, pl.system.available_aiv_count())
    with pl.spmd(physical, name_hint="gdn_serial_prefix_with_gate"):
        for task in pl.range(pl.tile.get_block_idx(), logical, pl.tile.get_block_num()):
            sequence = task // 24
            head = task % 24
            count = pl.cast(pl.read(counts, [sequence]), pl.INDEX)
            if count > 0 and count <= 4:
                slot = pl.cast(pl.read(slots, [sequence]), pl.INDEX)
                offset = pl.cast(pl.read(row_offsets, [sequence]), pl.INDEX)
                # Share the token data across the two V slices of this head.
                qk_col = head // 3 * 128
                source = offset
                source_count = count
                token_base = pl.cast(0, pl.INDEX)
                q_chunk = pl.load(qn, [source, qk_col], [4, 128], valid_shape=[source_count, 128], target_memory=pl.MemorySpace.Vec)
                k_chunk = pl.load(kn, [source, qk_col], [4, 128], valid_shape=[source_count, 128], target_memory=pl.MemorySpace.Vec)
                v_chunk = pl.load(conv, [source, 2048 + head * 128], [4, 128], valid_shape=[source_count, 128], target_memory=pl.MemorySpace.Vec)
                # The token loop only slices rows loaded above. Expose the
                # physical shape for tile views without initializing unused rows.
                q_tile = pl.tile.set_validshape(q_chunk, 4, 128)
                k_tile = pl.tile.set_validshape(k_chunk, 4, 128)
                v_tile = pl.tile.set_validshape(v_chunk, 4, 128)
                base_state = (slot * 48 + layer) * 3072 + head * 128
                snap_base = (slot * 48 + layer) * GDN_SNAP_ROWS
                reduce_scratch = pl.create_tile([64, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
                head_output = pl.tile.full([16, 64], dtype=pl.BF16, value=0.0)
                for value_half, (partial_output,) in pl.range(2, init_values=(head_output,)):
                    value_col = value_half * 64
                    state_row = base_state + value_col
                    vh_idx = head * 2 + value_half
                    carried = pl.load(state_rows, [state_row, 0], [64, 128], target_memory=pl.MemorySpace.Vec)
                    if snapshot_mode > 0 and count > 1 and count <= 4:
                        pl.store(carried, [snap_base + head * 128 + value_col, 0], snapshot_rows)
                    for token, (previous, token_output) in pl.range(count, init_values=(carried, partial_output)):
                        row = offset + token
                        tile_row = token_base + token
                        query = pl.tile.slice(q_tile, [1, 128], [tile_row, 0])
                        key = pl.tile.slice(k_tile, [1, 128], [tile_row, 0])
                        value = pl.cast(pl.tile.slice(v_tile, [1, 64], [tile_row, value_col]), pl.FP32)
                        gate = pl.read(log_decay, [row, head])
                        beta_value = pl.read(beta, [row, head])
                        decay = pl.exp(pl.mul(pl.tile.full([1, 128], dtype=pl.FP32, value=1.0), gate))
                        decayed = pl.col_expand_mul(previous, decay)
                        remembered = pl.row_sum(pl.col_expand_mul(decayed, key), reduce_scratch)
                        delta = pl.mul(pl.sub(pl.tile.reshape(value, [64, 1]), remembered), beta_value)
                        delta_broadcast = pl.row_expand_mul(pl.tile.full([64, 128], dtype=pl.FP32, value=1.0), delta)
                        updated = pl.add(decayed, pl.col_expand_mul(delta_broadcast, key))
                        result = pl.tile.reshape(pl.row_sum(pl.col_expand_mul(updated, query), reduce_scratch), [1, 64])
                        rounded = pl.cast(result, pl.BF16, mode="rint")
                        rounded_row = pl.tile.slice(rounded, [1, 64], [0, 0])
                        completed = pl.tile.assemble(token_output, rounded_row, [token * 2 + value_half, 0])
                        if snapshot_mode > 0 and count <= 4 and token + 1 < count:
                            op_row = snap_base + 3072 + (vh_idx * 3 + token) * 3
                            pl.store(decay, [op_row, 0], snapshot_rows)
                            pl.store(key, [op_row + 1, 0], snapshot_rows)
                            pl.store(pl.tile.reshape(delta, [1, 64]), [op_row + 2, 0], snapshot_rows)
                        final_state, completed_half = pl.yield_(updated, completed)
                    pl.store(final_state, [state_row, 0], state_rows)
                    completed_head, = pl.yield_(completed_half)
                # Keep the BF16 recurrent output, RMSNorm and weight rounding boundaries.
                # A3 needs eight FP32 rows for the column-major RMS divisor;
                # extend the epilogue only, after the recurrence has finished.
                core_values = pl.cast(pl.tile.reshape(completed_head, [8, 128]), pl.FP32)
                gate_input = pl.load(z, [offset, head * 128], [8, 128],
                                     valid_shape=[count, 128], target_memory=pl.MemorySpace.Vec)
                gate_values = pl.cast(pl.tile.set_validshape(gate_input, 8, 128), pl.FP32)
                square_sum = pl.tile.row_sum(
                    pl.mul(core_values, core_values),
                    pl.create_tile([8, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec))
                variance = pl.add(pl.mul(pl.tile.reshape(square_sum, [1, 8]), 1.0 / 128), 1e-06)
                inv = pl.tile.reshape(pl.tile.rsqrt(variance), [8, 1])
                normalized = pl.cast(pl.row_expand_mul(core_values, inv), pl.BF16, mode="rint")
                weight = pl.cast(pl.load(norm, [0, 0], [1, 128], target_memory=pl.MemorySpace.Vec), pl.FP32)
                weighted = pl.cast(pl.col_expand_mul(pl.cast(normalized, pl.FP32), weight), pl.BF16, mode="rint")
                exp_gate = pl.exp(pl.neg(pl.abs(gate_values)))
                positive = pl.tile.select(pl.tile.cmps(gate_values, 0.0, cmp_type=5),
                                          pl.tile.full([8, 128], dtype=pl.FP32, value=1.0), 0.0)
                sigmoid = pl.tile.div(pl.sub(exp_gate, pl.mul(positive, pl.sub(exp_gate, 1.0))),
                                      pl.add(exp_gate, 1.0), high_precision=True)
                output = pl.cast(pl.mul(pl.cast(weighted, pl.FP32), pl.mul(gate_values, sigmoid)),
                                 pl.BF16, mode="rint")
                pl.store(pl.tile.set_validshape(output, count, 128), [offset, head * 128], out)


@pl.jit.inline
def delta_zero_padding(out: pl.Tensor, counts: pl.Tensor, row_offsets: pl.Tensor):
    batch = pl.tensor.dim(counts, 0)
    rows = pl.tensor.dim(out, 0)
    total = pl.cast(pl.read(row_offsets, [batch - 1]), pl.INDEX) + pl.cast(pl.read(counts, [batch - 1]), pl.INDEX)
    if total < rows:
        with pl.spmd(32, name_hint='gdn_zero_tail'):
            for task in pl.range(pl.tile.get_block_idx(), (rows - total) * 24, 32):
                row = total + task // 24
                col = task % 24 * 128
                out[row:row + 1, col:col + 128] = pl.full([1, 128], dtype=pl.BF16, value=0.0)


@pl.jit.inline
def delta_core_c128(
    conv: pl.Tensor, query: pl.Tensor, key: pl.Tensor,
    log_decay: pl.Tensor, beta: pl.Tensor, states: pl.Tensor, out: pl.Tensor,
    layer: pl.Scalar[pl.INT32],
    chunk_offsets: pl.Tensor, chunk_valids: pl.Tensor,
    seq_slots: pl.Tensor, seq_chunk_starts: pl.Tensor, seq_chunk_counts: pl.Tensor,
    chunks: pl.Scalar[pl.INDEX], seq_count: pl.Scalar[pl.INDEX],
    inclusive: pl.Tensor, strict: pl.Tensor, identity: pl.Tensor,
    normalize_in_pack: pl.Scalar[pl.INT32],
):
    # Variable-length prefill chunks packed across one or more sequences.
    tasks = GDN_PREFILL_HEADS * chunks
    workspace_rows = tasks * GDN_PREFILL_CHUNK

    raw_gram = pl.create_tensor([workspace_rows, GDN_PREFILL_CHUNK], dtype=pl.FP32)
    causal_gram = pl.create_tensor([workspace_rows, GDN_PREFILL_CHUNK], dtype=pl.BF16)
    prefix = pl.create_tensor([chunks * 32, GDN_PREFILL_CHUNK], dtype=pl.FP32)
    qk_workspace_rows = chunks * 8 * GDN_PREFILL_CHUNK
    packed_query = pl.create_tensor([qk_workspace_rows, GDN_HEAD_DIM], dtype=pl.BF16)
    packed_key = pl.create_tensor([qk_workspace_rows, GDN_HEAD_DIM], dtype=pl.BF16)
    qk_scores = pl.create_tensor([qk_workspace_rows, GDN_PREFILL_CHUNK], dtype=pl.FP32)
    kk_scores = pl.create_tensor([qk_workspace_rows, GDN_PREFILL_CHUNK], dtype=pl.FP32)
    with pl.spmd(GDN_PREFILL_WORKERS, name_hint="gdn_c128_pack_qk") as packed_done:
        pl.system.cacheinvalid()
        if normalize_in_pack == 1:
            # Each task writes one 16-row panel directly into the head-major workspace.
            for task in pl.range(pl.tile.get_block_idx(), chunks * 8 * 8, GDN_PREFILL_WORKERS):
                head_chunk = task // 8
                head = head_chunk // chunks
                chunk_idx = head_chunk % chunks
                src_offset = pl.cast(pl.read(chunk_offsets, [chunk_idx]), pl.INDEX)
                chunk_actual = pl.cast(pl.read(chunk_valids, [chunk_idx]), pl.INDEX)
                panel_tok = task % 8 * 16
                destination = task * 16
                valid_rows = pl.max(0, pl.min(16, chunk_actual - panel_tok))
                if valid_rows > 0:
                    q_values, k_values = delta_normalize_qk_tile(conv, src_offset + panel_tok, head, valid_rows, 16)
                    packed_query[destination:destination + 16, :] = pl.cast(q_values, pl.BF16, mode="rint")
                    packed_key[destination:destination + 16, :] = pl.cast(k_values, pl.BF16, mode="rint")
                else:
                    packed_query[destination:destination + 16, :] = pl.full([16, 128], dtype=pl.BF16, value=0.0)
                    packed_key[destination:destination + 16, :] = pl.full([16, 128], dtype=pl.BF16, value=0.0)
        else:
            for pack_task in pl.range(pl.tile.get_block_idx(), chunks * 8, GDN_PREFILL_WORKERS):
                chunk_idx = pack_task % chunks
                src_offset = pl.cast(pl.read(chunk_offsets, [chunk_idx]), pl.INDEX)
                pack_actual = pl.cast(pl.read(chunk_valids, [chunk_idx]), pl.INDEX)
                pack_col = pack_task // chunks * GDN_HEAD_DIM
                pack_row = pack_task * GDN_PREFILL_CHUNK
                q_tile = pl.set_validshape(pl.fillpad(
                    pl.slice(query, [GDN_PREFILL_CHUNK, GDN_HEAD_DIM], [src_offset, pack_col],
                             valid_shape=[pack_actual, GDN_HEAD_DIM]),
                    pad_value=pl.PadValue.zero), GDN_PREFILL_CHUNK, GDN_HEAD_DIM)
                k_tile = pl.set_validshape(pl.fillpad(
                    pl.slice(key, [GDN_PREFILL_CHUNK, GDN_HEAD_DIM], [src_offset, pack_col],
                             valid_shape=[pack_actual, GDN_HEAD_DIM]),
                    pad_value=pl.PadValue.zero), GDN_PREFILL_CHUNK, GDN_HEAD_DIM)
                packed_query[pack_row:pack_row + GDN_PREFILL_CHUNK, :] = pl.cast(q_tile, pl.BF16, mode="rint")
                packed_key[pack_row:pack_row + GDN_PREFILL_CHUNK, :] = pl.cast(k_tile, pl.BF16, mode="rint")
    with pl.spmd(GDN_PREFILL_WORKERS, name_hint="gdn_c128_gram", deps=[packed_done]) as gram_done:
        for gram_task in pl.range(pl.tile.get_block_idx(), chunks * 8, GDN_PREFILL_WORKERS):
            gram_row = gram_task * GDN_PREFILL_CHUNK
            gram_query = packed_query[gram_row:gram_row + GDN_PREFILL_CHUNK, :]
            gram_key = packed_key[gram_row:gram_row + GDN_PREFILL_CHUNK, :]
            qk_scores[gram_row:gram_row + GDN_PREFILL_CHUNK, :] = pl.matmul(
                gram_query, gram_key, out_dtype=pl.FP32, b_trans=True)
            kk_scores[gram_row:gram_row + GDN_PREFILL_CHUNK, :] = pl.matmul(
                gram_key, gram_key, out_dtype=pl.FP32, b_trans=True)
    gate_workspace = pl.create_tensor([chunks * GDN_PREFILL_CHUNK, 32], dtype=pl.FP32)
    head_beta = pl.create_tensor([chunks * 32, GDN_PREFILL_CHUNK], dtype=pl.FP32)
    gate_blocks = pl.min(chunks, GDN_PREFILL_WORKERS)
    with pl.spmd(gate_blocks, name_hint="gdn_c128_pack_gates", deps=[packed_done]) as gates_done:
        pl.system.cacheinvalid()
        for chunk in pl.range(pl.tile.get_block_idx(), chunks, gate_blocks):
            src_offset = pl.cast(pl.read(chunk_offsets, [chunk]), pl.INDEX)
            actual = pl.cast(pl.read(chunk_valids, [chunk]), pl.INDEX)
            token = chunk * GDN_PREFILL_CHUNK
            gates = pl.slice(log_decay, [GDN_PREFILL_CHUNK, 32], [src_offset, 0],
                             valid_shape=[actual, 32])
            gate_workspace[token:token + GDN_PREFILL_CHUNK, :] = pl.set_validshape(
                pl.fillpad(gates, pad_value=pl.PadValue.zero), GDN_PREFILL_CHUNK, 32)
            # Zero-pad beta rows before transpose so tail columns stay zero regardless of UB reuse.
            beta_tile = pl.load(beta, [src_offset, 0], [GDN_PREFILL_CHUNK, 32],
                                valid_shape=[actual, 32], target_memory=pl.MemorySpace.Vec)
            beta_padded_rows = pl.set_validshape(pl.fillpad(beta_tile, pad_value=pl.PadValue.zero),
                                                 GDN_PREFILL_CHUNK, 32)
            beta_by_head = pl.tile.transpose(beta_padded_rows, 0, 1)
            pl.store(beta_by_head, [chunk * 32, 0], head_beta)
    with pl.spmd(gate_blocks, name_hint="gdn_c128_prefix", deps=[gates_done]) as prefix_done:
        for chunk in pl.range(pl.tile.get_block_idx(), chunks, gate_blocks):
            token = chunk * GDN_PREFILL_CHUNK
            # Store all head prefixes, with the token axis contiguous for weights and scores.
            prefix[chunk * 32:chunk * 32 + 32, :] = pl.matmul(
                gate_workspace[token:token + GDN_PREFILL_CHUNK, :], inclusive[:, :],
                a_trans=True, b_trans=True, out_dtype=pl.FP32)

    weighted_kv = pl.create_tensor([workspace_rows, 2 * GDN_HEAD_DIM], dtype=pl.BF16)
    direct_query = pl.create_tensor([workspace_rows, GDN_HEAD_DIM], dtype=pl.BF16)
    end_key = pl.create_tensor([workspace_rows, GDN_HEAD_DIM], dtype=pl.BF16)
    state_decay = pl.create_tensor([tasks, GDN_HEAD_DIM], dtype=pl.FP32)
    with pl.spmd(GDN_PREFILL_WORKERS, name_hint="gdn_c128_weights", deps=[gram_done, prefix_done]) as weights_done:
        pl.system.cacheinvalid()
        for task in pl.range(pl.tile.get_block_idx(), tasks, GDN_PREFILL_WORKERS):
            head = task // chunks
            chunk_idx = task % chunks
            src_offset = pl.cast(pl.read(chunk_offsets, [chunk_idx]), pl.INDEX)
            actual = pl.cast(pl.read(chunk_valids, [chunk_idx]), pl.INDEX)
            row = task * GDN_PREFILL_CHUNK
            score_row = (head // 3 * chunks + chunk_idx) * GDN_PREFILL_CHUNK
            prefix_row = chunk_idx * 32 + head
            column_gate = pl.slice(prefix, [1, GDN_PREFILL_CHUNK], [prefix_row, 0])
            last_gate = pl.read(prefix, [prefix_row, GDN_PREFILL_CHUNK - 1])
            state_decay[task:task + 1, :] = pl.exp(pl.mul(
                pl.full([1, GDN_HEAD_DIM], dtype=pl.FP32, value=1.0), last_gate))
            for panel in pl.range(4):
                panel_token = panel * 32
                panel_row = row + panel_token
                packed_row = score_row + panel_token
                panel_actual = pl.max(0, pl.min(32, actual - panel_token))
                q = pl.cast(packed_query[packed_row:packed_row + 32, :], pl.FP32)
                k = pl.cast(packed_key[packed_row:packed_row + 32, :], pl.FP32)
                panel_gate_row = pl.slice(column_gate, [1, 32], [0, panel_token])
                panel_gate = pl.reshape(panel_gate_row, [32, 1])
                first_decay = pl.reshape(pl.exp(panel_gate_row), [32, 1])
                last_decay_row = pl.exp(pl.minimum(pl.sub(
                    pl.mul(pl.full([1, 32], dtype=pl.FP32, value=1.0), last_gate), panel_gate_row), 0.0))
                last_decay = pl.reshape(last_decay_row, [32, 1])
                direct_query[panel_row:panel_row + 32, :] = pl.cast(
                    pl.row_expand_mul(q, first_decay), pl.BF16, mode="rint")
                end_key[panel_row:panel_row + 32, :] = pl.cast(
                    pl.row_expand_mul(k, last_decay), pl.BF16, mode="rint")
                if panel_actual > 0:
                    v = pl.cast(pl.set_validshape(pl.fillpad(
                        pl.slice(conv, [32, GDN_HEAD_DIM],
                                 [src_offset + panel_token, 2048 + head * GDN_HEAD_DIM],
                                 valid_shape=[panel_actual, GDN_HEAD_DIM]),
                        pad_value=pl.PadValue.zero), 32, GDN_HEAD_DIM), pl.FP32)
                    b = pl.reshape(pl.slice(head_beta, [1, 32], [prefix_row, panel_token]), [32, 1])
                    row_gate = pl.row_expand_mul(pl.full([32, 128], dtype=pl.FP32, value=1.0), panel_gate)
                    col_gate = pl.col_expand_mul(
                        pl.full([32, 128], dtype=pl.FP32, value=1.0), column_gate)
                    pair = pl.exp(pl.minimum(pl.sub(row_gate, col_gate), 0.0))
                    raw_gram[panel_row:panel_row + 32, :] = pl.neg(pl.mul(
                        pl.row_expand_mul(pl.mul(kk_scores[packed_row:packed_row + 32, :], pair), b),
                        strict[panel_token:panel_token + 32, :]))
                    weighted_kv[panel_row:panel_row + 32, 0:GDN_HEAD_DIM] = pl.cast(
                        pl.row_expand_mul(k, pl.mul(b, first_decay)), pl.BF16, mode="rint")
                    weighted_kv[panel_row:panel_row + 32, GDN_HEAD_DIM:2 * GDN_HEAD_DIM] = pl.cast(
                        pl.row_expand_mul(v, b), pl.BF16, mode="rint")
                else:
                    raw_gram[panel_row:panel_row + 32, :] = pl.full([32, 128], dtype=pl.FP32, value=0.0)
                    weighted_kv[panel_row:panel_row + 32, 0:GDN_HEAD_DIM] = pl.full([32, GDN_HEAD_DIM], dtype=pl.BF16, value=0.0)
                    weighted_kv[panel_row:panel_row + 32, GDN_HEAD_DIM:2 * GDN_HEAD_DIM] = pl.full([32, GDN_HEAD_DIM], dtype=pl.BF16, value=0.0)

    # Exact FP32 triangular inversion (forward substitution on 16x16 leaves +
    # hierarchical 32/64/128 block merges) to avoid BF16 cancellation on
    # high-correlation 128-token chunks; downstream transform/scan run in BF16.
    diagonal = pl.create_tensor([workspace_rows, 32], dtype=pl.FP32)
    with pl.spmd(GDN_PREFILL_WORKERS, name_hint="gdn_c128_solve_leaf", deps=[weights_done]) as leaves_done:
        lane_numbers = pl.tile.arange(0, [1, 64], dtype=pl.INT32)
        panel_offsets = pl.tile.shls(pl.tile.shrs(lane_numbers, 4), 4)
        row_numbers = pl.tile.reshape(pl.tile.arange(0, [1, 16], dtype=pl.INT32), [16, 1])
        panel_grid = pl.tile.col_expand(
            pl.tile.create([16, 64], dtype=pl.INT32, target_memory=pl.MemorySpace.Vec), panel_offsets)
        coeff_index = pl.tile.reshape(pl.tile.row_expand_add(panel_grid, row_numbers), [1, 1024])
        gather_tmp = pl.tile.create([1, 1024], dtype=pl.INT32, target_memory=pl.MemorySpace.Vec)
        eye = pl.tile.load(identity, [0, 0], [16, 16], target_memory=pl.MemorySpace.Vec)
        for group in pl.range(pl.tile.get_block_idx(), tasks * 2, GDN_PREFILL_WORKERS):
            token = group % 2 * 64
            row = group * 64
            leaf0 = pl.tile.load(raw_gram, [row, token], [16, 16], target_memory=pl.MemorySpace.Vec)
            leaf1 = pl.tile.load(raw_gram, [row + 16, token + 16], [16, 16], target_memory=pl.MemorySpace.Vec)
            leaf2 = pl.tile.load(raw_gram, [row + 32, token + 32], [16, 16], target_memory=pl.MemorySpace.Vec)
            leaf3 = pl.tile.load(raw_gram, [row + 48, token + 48], [16, 16], target_memory=pl.MemorySpace.Vec)
            packed = pl.tile.concat(pl.tile.concat(leaf0, leaf1), pl.tile.concat(leaf2, leaf3))
            columns = pl.tile.concat(
                pl.tile.concat(pl.tile.transpose(leaf0, 0, 1), pl.tile.transpose(leaf1, 0, 1)),
                pl.tile.concat(pl.tile.transpose(leaf2, 0, 1), pl.tile.transpose(leaf3, 0, 1)))
            for pivot in pl.range(1, 15):
                coefficient_row = pl.tile.slice(columns, [1, 64], [pivot, 0])
                coefficients = pl.tile.reshape(
                    pl.tile.gather(coefficient_row, coeff_index, gather_tmp), [16, 64])
                solved_row = pl.tile.slice(packed, [1, 64], [pivot, 0])
                packed = pl.tile.add(packed, pl.tile.col_expand_mul(coefficients, solved_row))
            for leaf in pl.unroll(4):
                solved = pl.tile.add(pl.tile.slice(packed, [16, 16], [0, leaf * 16]), eye)
                pl.tile.store(solved, [row + leaf * 16, leaf % 2 * 16], diagonal)

    partial_merge = pl.create_tensor([tasks * 64, 32], dtype=pl.FP32)
    with pl.spmd(GDN_PREFILL_WORKERS, name_hint="gdn_c128_merge32_cross", deps=[leaves_done]) as pairs_cross:
        for pair in pl.range(pl.tile.get_block_idx(), tasks * 4, GDN_PREFILL_WORKERS):
            token = pair % 4 * 32
            row = pair * 32
            partial_merge[pair * 16:pair * 16 + 16, 0:16] = pl.matmul(
                raw_gram[row + 16:row + 32, token:token + 16],
                diagonal[row:row + 16, 0:16], out_dtype=pl.FP32)
    with pl.spmd(GDN_PREFILL_WORKERS, name_hint="gdn_c128_merge32", deps=[pairs_cross]) as pairs_done:
        for pair in pl.range(pl.tile.get_block_idx(), tasks * 4, GDN_PREFILL_WORKERS):
            row = pair * 32
            diagonal[row + 16:row + 32, 0:16] = pl.matmul(
                diagonal[row + 16:row + 32, 16:32],
                partial_merge[pair * 16:pair * 16 + 16, 0:16], out_dtype=pl.FP32)
            diagonal[row:row + 16, 16:32] = pl.full([16, 16], dtype=pl.FP32, value=0.0)

    inverse64 = pl.create_tensor([workspace_rows, 64], dtype=pl.FP32)
    with pl.spmd(GDN_PREFILL_WORKERS, name_hint="gdn_c128_merge64_cross", deps=[pairs_done]) as halves_cross:
        for half in pl.range(pl.tile.get_block_idx(), tasks * 2, GDN_PREFILL_WORKERS):
            row = half * 64
            token = half % 2 * 64
            partial_merge[half * 32:half * 32 + 32, :] = pl.matmul(
                raw_gram[row + 32:row + 64, token:token + 32], diagonal[row:row + 32, :],
                out_dtype=pl.FP32)
    with pl.spmd(GDN_PREFILL_WORKERS, name_hint="gdn_c128_merge64", deps=[halves_cross]) as halves_done:
        for half in pl.range(pl.tile.get_block_idx(), tasks * 2, GDN_PREFILL_WORKERS):
            row = half * 64
            inverse64[row:row + 32, 0:32] = diagonal[row:row + 32, :]
            inverse64[row:row + 32, 32:64] = pl.full([32, 32], dtype=pl.FP32, value=0.0)
            inverse64[row + 32:row + 64, 32:64] = diagonal[row + 32:row + 64, :]
            inverse64[row + 32:row + 64, 0:32] = pl.matmul(
                diagonal[row + 32:row + 64, :],
                partial_merge[half * 32:half * 32 + 32, :], out_dtype=pl.FP32)

    cross_workspace = pl.create_tensor([tasks * 64, 64], dtype=pl.FP32)
    inverse_cross = pl.create_tensor([tasks * 64, 64], dtype=pl.FP32)
    with pl.spmd(GDN_PREFILL_WORKERS, name_hint="gdn_c128_merge128_cross", deps=[halves_done]) as cross_done:
        for task in pl.range(pl.tile.get_block_idx(), tasks, GDN_PREFILL_WORKERS):
            row = task * 128
            cross_row = task * 64
            cross_workspace[cross_row:cross_row + 64, :] = pl.matmul(
                raw_gram[row + 64:row + 128, 0:64], inverse64[row:row + 64, :],
                out_dtype=pl.FP32)
    with pl.spmd(GDN_PREFILL_WORKERS, name_hint="gdn_c128_merge128", deps=[cross_done]) as inverse_done:
        for task in pl.range(pl.tile.get_block_idx(), tasks, GDN_PREFILL_WORKERS):
            row = task * 128
            cross_row = task * 64
            inverse_cross[cross_row:cross_row + 64, :] = pl.matmul(
                inverse64[row + 64:row + 128, :], cross_workspace[cross_row:cross_row + 64, :],
                out_dtype=pl.FP32)

    with pl.spmd(GDN_PREFILL_WORKERS, name_hint="gdn_c128_transform", deps=[inverse_done]) as transform_done:
        for task in pl.range(pl.tile.get_block_idx(), tasks, GDN_PREFILL_WORKERS):
            row = task * 128
            cross_row = task * 64
            top = pl.cast(inverse64[row:row + 64, :], pl.BF16, mode="rint")
            bottom = pl.cast(inverse64[row + 64:row + 128, :], pl.BF16, mode="rint")
            cross = pl.cast(inverse_cross[cross_row:cross_row + 64, :], pl.BF16, mode="rint")
            for panel in pl.unroll(2):
                col = panel * 128
                input_top = weighted_kv[row:row + 64, col:col + 128]
                input_bottom = weighted_kv[row + 64:row + 128, col:col + 128]
                lower_product = pl.matmul(cross, input_top, out_dtype=pl.FP32)
                weighted_kv[row + 64:row + 128, col:col + 128] = pl.cast(
                    pl.matmul_acc(lower_product, bottom, input_bottom), pl.BF16, mode="rint")
                weighted_kv[row:row + 64, col:col + 128] = pl.cast(
                    pl.matmul(top, input_top, out_dtype=pl.FP32), pl.BF16, mode="rint")

    with pl.spmd(GDN_PREFILL_WORKERS, name_hint="gdn_c128_causal", deps=[inverse_done]) as causal_done:
        for task in pl.range(pl.tile.get_block_idx(), tasks, GDN_PREFILL_WORKERS):
            row = task * GDN_PREFILL_CHUNK
            score_row = (task // chunks // 3 * chunks + task % chunks) * GDN_PREFILL_CHUNK
            prefix_row = task % chunks * 32 + task // chunks
            column_gate = pl.slice(prefix, [1, GDN_PREFILL_CHUNK], [prefix_row, 0])
            for panel in pl.range(4):
                panel_token = panel * 32
                panel_row = row + panel_token
                packed_row = score_row + panel_token
                panel_gate = pl.reshape(pl.slice(column_gate, [1, 32], [0, panel_token]), [32, 1])
                row_gate = pl.row_expand_mul(pl.full([32, 128], dtype=pl.FP32, value=1.0), panel_gate)
                col_gate = pl.col_expand_mul(
                    pl.full([32, 128], dtype=pl.FP32, value=1.0), column_gate)
                causal_decay = pl.exp(pl.minimum(pl.sub(row_gate, col_gate), 0.0))
                causal_gram[panel_row:panel_row + 32, :] = pl.cast(pl.mul(
                    pl.mul(qk_scores[packed_row:packed_row + 32, :], causal_decay),
                    inclusive[panel_token:panel_token + 32, :]), pl.BF16, mode="rint")

    state_slots = pl.tensor.dim(states, 0)
    state_rows = pl.reshape(states, [state_slots * 48 * GDN_PREFILL_HEADS * GDN_HEAD_DIM, GDN_HEAD_DIM])
    # One Cube handles both V64 panels of a head, with each AIV owning its state rows.
    # Cube operands stay BF16 while AIV carries the recurrent state in FP32.
    exchange_rows = GDN_PREFILL_HEADS * GDN_HEAD_DIM
    state_exchange = pl.create_tensor([exchange_rows, GDN_HEAD_DIM], dtype=pl.BF16)
    explained_exchange = pl.create_tensor([exchange_rows, GDN_HEAD_DIM], dtype=pl.FP32)
    residual_exchange = pl.create_tensor([exchange_rows, GDN_HEAD_DIM], dtype=pl.BF16)
    update_exchange = pl.create_tensor([exchange_rows, GDN_HEAD_DIM], dtype=pl.FP32)
    direct_exchange = pl.create_tensor([exchange_rows, GDN_HEAD_DIM], dtype=pl.FP32)
    local_exchange = pl.create_tensor([exchange_rows, GDN_HEAD_DIM], dtype=pl.FP32)
    ffts = pl.create_tensor([256], dtype=pl.INT64)
    with pl.spmd(GDN_PREFILL_HEADS, name_hint="gdn_c128_scan_v128", deps=[transform_done, causal_done]):
        pl.system.set_ffts(ffts)
        head = pl.tile.get_block_idx()
        exchange_row = head * GDN_HEAD_DIM
        for chunk in pl.range(chunks):
            row = (head * chunks + chunk) * GDN_PREFILL_CHUNK
            scan_weight = pl.tile.load(weighted_kv, [row, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
            pl.system.sync_wait(0, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
            head_state = pl.tile.load(state_exchange, [exchange_row, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
            state_transposed = pl.tile.transpose_view(head_state)
            explained_acc = pl.tile.matmul(scan_weight, state_transposed)
            pl.tile.store(explained_acc, [exchange_row, 0], explained_exchange)
            pl.system.sync_set(1, pipe=pl.PipeType.FIX, ffts_mode=2, core_type=pl.KernelType.AIC)

            scan_query = pl.tile.load(direct_query, [row, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
            direct_acc = pl.tile.matmul(scan_query, state_transposed)
            scan_causal = pl.tile.load(causal_gram, [row, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
            scan_key = pl.tile.load(end_key, [row, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
            pl.system.sync_wait(2, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
            head_residual = pl.tile.load(residual_exchange, [exchange_row, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
            # Publish the contribution to the carried head_state before the output merge.
            update_acc = pl.tile.matmul(pl.tile.transpose_view(head_residual), scan_key)
            pl.tile.store(update_acc, [exchange_row, 0], update_exchange)
            pl.system.sync_set(3, pipe=pl.PipeType.FIX, ffts_mode=2, core_type=pl.KernelType.AIC)

            local_acc = pl.tile.matmul(scan_causal, head_residual)
            pl.tile.store(direct_acc, [exchange_row, 0], direct_exchange)
            pl.tile.store(local_acc, [exchange_row, 0], local_exchange)
            pl.system.sync_set(4, pipe=pl.PipeType.FIX, ffts_mode=2, core_type=pl.KernelType.AIC)

        for lane in pl.split_aiv(2, mode=pl.SplitMode.NONE):
            pl.system.cacheinvalid()
            value_col = lane * GDN_PREFILL_VALUE_TILE
            value_row = exchange_row + value_col
            for sequence in pl.range(seq_count):
                # Start each owner from its own persisted FP32 state.
                slot = pl.cast(pl.read(seq_slots, [sequence]), pl.INDEX)
                c_start = pl.cast(pl.read(seq_chunk_starts, [sequence]), pl.INDEX)
                c_count = pl.cast(pl.read(seq_chunk_counts, [sequence]), pl.INDEX)
                pool_row = ((slot * 48 + layer) * GDN_PREFILL_HEADS + head) * GDN_HEAD_DIM
                carried = pl.tile.load(state_rows, [pool_row + value_col, 0], [64, 128], target_memory=pl.MemorySpace.Vec)
                pl.tile.store(pl.tile.cast(carried, pl.BF16, mode="rint"), [value_row, 0], state_exchange)
                pl.system.sync_set(0, pipe=pl.PipeType.MTE3, ffts_mode=2, core_type=pl.KernelType.AIV)
                for part in pl.range(c_count):
                    group_chunk = c_start + part
                    dst_offset = pl.cast(pl.read(chunk_offsets, [group_chunk]), pl.INDEX)
                    actual = pl.cast(pl.read(chunk_valids, [group_chunk]), pl.INDEX)
                    row = (head * chunks + group_chunk) * GDN_PREFILL_CHUNK

                    scan_value = pl.tile.cast(
                        pl.tile.load(weighted_kv, [row, GDN_HEAD_DIM + value_col], [128, 64],
                                     target_memory=pl.MemorySpace.Vec),
                        pl.FP32)
                    pl.system.sync_wait(1, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
                    prediction = pl.tile.load(explained_exchange, [exchange_row, value_col], [128, 64], target_memory=pl.MemorySpace.Vec)
                    difference = pl.tile.sub(scan_value, prediction)
                    pl.tile.store(pl.tile.cast(difference, pl.BF16, mode="rint"), [exchange_row, value_col], residual_exchange)
                    pl.system.sync_set(2, pipe=pl.PipeType.MTE3, ffts_mode=2, core_type=pl.KernelType.AIV)

                    decay = pl.tile.load(state_decay, [head * chunks + group_chunk, 0], [1, 128], target_memory=pl.MemorySpace.Vec)
                    pl.system.sync_wait(3, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
                    contribution = pl.tile.load(update_exchange, [value_row, 0], [64, 128], target_memory=pl.MemorySpace.Vec)
                    carried = pl.tile.add(pl.col_expand_mul(carried, decay), contribution)
                    if part + 1 < c_count:
                        # The next Cube can start W*S. Its residual wait also
                        # protects the previous direct/local buffers until read.
                        pl.tile.store(pl.tile.cast(carried, pl.BF16, mode="rint"), [value_row, 0], state_exchange)
                        pl.system.sync_set(0, pipe=pl.PipeType.MTE3, ffts_mode=2, core_type=pl.KernelType.AIV)

                    pl.system.sync_wait(4, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
                    output_direct = pl.tile.load(direct_exchange, [exchange_row, value_col], [128, 64], target_memory=pl.MemorySpace.Vec)
                    output_local = pl.tile.load(local_exchange, [exchange_row, value_col], [128, 64], target_memory=pl.MemorySpace.Vec)
                    result = pl.tile.cast(pl.tile.add(output_direct, output_local), pl.BF16, mode="rint")
                    pl.tile.store(pl.set_validshape(result, actual, GDN_PREFILL_VALUE_TILE),
                                  [dst_offset, head * GDN_HEAD_DIM + value_col], out)
                pl.tile.store(carried, [pool_row + value_col, 0], state_rows)

    return out, states


@pl.jit.inline
def make_gdn_prefill_constants(max_count: pl.Scalar[pl.INT32]):
    inclusive = pl.create_tensor([GDN_PREFILL_CHUNK, GDN_PREFILL_CHUNK], dtype=pl.FP32)
    strict = pl.create_tensor([GDN_PREFILL_CHUNK, GDN_PREFILL_CHUNK], dtype=pl.FP32)
    identity = pl.create_tensor([16, 16], dtype=pl.FP32)
    if max_count > 16:
        with pl.spmd(1, name_hint="gdn_c128_constants"):
            _ = pl.tile.get_block_idx()
            for row in pl.range(GDN_PREFILL_CHUNK):
                for col in pl.range(GDN_PREFILL_CHUNK):
                    lower = 0.0
                    on_diagonal = 0.0
                    if row > col:
                        lower = 1.0
                    if row == col:
                        on_diagonal = 1.0
                    pl.write(inclusive, [row, col], lower + on_diagonal)
                    pl.write(strict, [row, col], lower)
                    if row < 16:
                        if col < 16:
                            pl.write(identity, [row, col], on_diagonal)

    return inclusive, strict, identity


@pl.jit.inline(auto_scope=False)
def delta_core_batched_prefill(
    conv: pl.Tensor, qn: pl.Tensor, kn: pl.Tensor, log_decay: pl.Tensor, beta: pl.Tensor,
    counts: pl.Tensor, row_offsets: pl.Tensor, slots: pl.Tensor,
    states: pl.Tensor, snapshots: pl.Tensor, out: pl.Tensor,
    layer: pl.Scalar[pl.INT32], snapshot_mode: pl.Scalar[pl.INT32],
    max_count: pl.Scalar[pl.INT32], short_decode: pl.Scalar[pl.INT32],
    resume_counts: pl.Tensor,
    inclusive: pl.Tensor, strict: pl.Tensor, identity: pl.Tensor,
    normalize_in_pack: pl.Scalar[pl.INT32],
):
    # Verification packs up to four decode rows per slot. Larger spans own
    # the entire prefill state and are committed without rejection snapshots.
    if max_count <= 4:
        delta_serial_prefix(conv, qn, kn, log_decay, beta, counts, row_offsets, slots,
                            states, snapshots, out, layer, snapshot_mode, resume_counts, 4)
    else:
        delta_serial_prefix(conv, qn, kn, log_decay, beta, counts, row_offsets, slots,
                            states, snapshots, out, layer, snapshot_mode, resume_counts, 16)
        if max_count > 16:
            batch = pl.tensor.dim(counts, 0)
            covered_until = pl.cast(0, pl.INDEX)
            for seq in pl.range(batch):
                if seq >= covered_until:
                    length = pl.cast(pl.read(counts, [seq]), pl.INDEX)
                    if length > 16:
                        if length <= GDN_PREFILL_WINDOW:
                            # Pack arbitrary varlen prefill sequences into one window
                            # of up to GDN_PREFILL_MAX_CHUNKS chunks.
                            win_chunks = pl.cast(0, pl.INDEX)
                            win_seqs = pl.cast(0, pl.INDEX)
                            next_covered = seq
                            stop_pack = pl.cast(0, pl.INT32)
                            for cand in pl.range(seq, batch):
                                if stop_pack == 0:
                                    cand_len = pl.cast(pl.read(counts, [cand]), pl.INDEX)
                                    if cand_len > 16:
                                        cand_chunks = (cand_len + GDN_PREFILL_CHUNK - 1) // GDN_PREFILL_CHUNK
                                        if win_chunks + cand_chunks <= GDN_PREFILL_MAX_CHUNKS:
                                            win_chunks = win_chunks + cand_chunks
                                            win_seqs = win_seqs + 1
                                            next_covered = cand + 1
                                        else:
                                            stop_pack = pl.cast(1, pl.INT32)
                                    else:
                                        next_covered = cand + 1
                            with pl.scope():
                                chunk_offsets = pl.create_tensor([GDN_PREFILL_MAX_CHUNKS], dtype=pl.INT32)
                                chunk_valids = pl.create_tensor([GDN_PREFILL_MAX_CHUNKS], dtype=pl.INT32)
                                seq_slots = pl.create_tensor([GDN_PREFILL_MAX_CHUNKS], dtype=pl.INT32)
                                seq_chunk_starts = pl.create_tensor([GDN_PREFILL_MAX_CHUNKS], dtype=pl.INT32)
                                seq_chunk_counts = pl.create_tensor([GDN_PREFILL_MAX_CHUNKS], dtype=pl.INT32)
                                with pl.spmd(1, name_hint="gdn_c128_pack_meta"):
                                    if pl.tile.get_block_idx() == 0:
                                        m_chunks = pl.cast(0, pl.INDEX)
                                        m_seqs = pl.cast(0, pl.INDEX)
                                        for cand in pl.range(seq, next_covered):
                                            c_len = pl.cast(pl.read(counts, [cand]), pl.INDEX)
                                            if c_len > 16:
                                                c_chunks = (c_len + GDN_PREFILL_CHUNK - 1) // GDN_PREFILL_CHUNK
                                                c_off = pl.cast(pl.read(row_offsets, [cand]), pl.INDEX)
                                                c_slot = pl.read(slots, [cand])
                                                pl.write(seq_slots, [m_seqs], c_slot)
                                                pl.write(seq_chunk_starts, [m_seqs], pl.cast(m_chunks, pl.INT32))
                                                pl.write(seq_chunk_counts, [m_seqs], pl.cast(c_chunks, pl.INT32))
                                                for c in pl.range(c_chunks):
                                                    tok = c * GDN_PREFILL_CHUNK
                                                    pl.write(chunk_offsets, [m_chunks + c], pl.cast(c_off + tok, pl.INT32))
                                                    pl.write(chunk_valids, [m_chunks + c], pl.cast(pl.min(GDN_PREFILL_CHUNK, c_len - tok), pl.INT32))
                                                m_chunks = m_chunks + c_chunks
                                                m_seqs = m_seqs + 1
                                delta_core_c128(conv, qn, kn, log_decay, beta, states, out,
                                                layer, chunk_offsets, chunk_valids,
                                                seq_slots, seq_chunk_starts, seq_chunk_counts,
                                                win_chunks, win_seqs,
                                                inclusive, strict, identity, normalize_in_pack)
                            covered_until = next_covered
                        else:
                            origin = pl.cast(pl.read(row_offsets, [seq]), pl.INDEX)
                            seq_slot = pl.read(slots, [seq])
                            for start in pl.range(0, length, GDN_PREFILL_WINDOW):
                                count = pl.min(GDN_PREFILL_WINDOW, length - start)
                                part_chunks = (count + GDN_PREFILL_CHUNK - 1) // GDN_PREFILL_CHUNK
                                with pl.scope():
                                    chunk_offsets = pl.create_tensor([GDN_PREFILL_MAX_CHUNKS], dtype=pl.INT32)
                                    chunk_valids = pl.create_tensor([GDN_PREFILL_MAX_CHUNKS], dtype=pl.INT32)
                                    seq_slots = pl.create_tensor([GDN_PREFILL_MAX_CHUNKS], dtype=pl.INT32)
                                    seq_chunk_starts = pl.create_tensor([GDN_PREFILL_MAX_CHUNKS], dtype=pl.INT32)
                                    seq_chunk_counts = pl.create_tensor([GDN_PREFILL_MAX_CHUNKS], dtype=pl.INT32)
                                    with pl.spmd(1, name_hint="gdn_c128_pack_meta_long"):
                                        if pl.tile.get_block_idx() == 0:
                                            pl.write(seq_slots, [0], seq_slot)
                                            pl.write(seq_chunk_starts, [0], pl.cast(0, pl.INT32))
                                            pl.write(seq_chunk_counts, [0], pl.cast(part_chunks, pl.INT32))
                                            for c in pl.range(part_chunks):
                                                tok = c * GDN_PREFILL_CHUNK
                                                pl.write(chunk_offsets, [c], pl.cast(origin + start + tok, pl.INT32))
                                                pl.write(chunk_valids, [c], pl.cast(pl.min(GDN_PREFILL_CHUNK, count - tok), pl.INT32))
                                    delta_core_c128(conv, qn, kn, log_decay, beta, states, out,
                                                    layer, chunk_offsets, chunk_valids,
                                                    seq_slots, seq_chunk_starts, seq_chunk_counts,
                                                    part_chunks, pl.cast(1, pl.INDEX),
                                                    inclusive, strict, identity, normalize_in_pack)
                            covered_until = seq + 1
                    else:
                        covered_until = seq + 1
    if short_decode == 0:
        delta_zero_padding(out, counts, row_offsets)
    return out, states, snapshots


@pl.jit(auto_scope=False)
def gdn_prefill_fwd(
    projected: pl.Tensor[[R, 5120], pl.BF16],
    z: pl.Tensor[[R, 3072], pl.BF16],
    a: pl.Tensor[[R, 32], pl.BF16],
    b: pl.Tensor[[R, 32], pl.BF16],
    conv_w: pl.Tensor[[4, 5120], pl.BF16],
    a_log: pl.Tensor[[1, 32], pl.BF16],
    dt_bias: pl.Tensor[[1, 32], pl.BF16],
    norm: pl.Tensor[[1, 128], pl.BF16],
    counts: pl.Tensor[[B], pl.INT32],
    row_offsets: pl.Tensor[[B], pl.INT32],
    slots: pl.Tensor[[B], pl.INT32],
    resume_counts: pl.Tensor[[B], pl.INT32],
    conv_states: pl.InOut[pl.Tensor[[STATE_SLOTS, 48, 4, 5120], pl.BF16]],
    recurrent_states: pl.InOut[pl.Tensor[[STATE_SLOTS, 48, 24, 128, 128], pl.FP32]],
    conv_snapshots: pl.InOut[pl.Tensor[[4, STATE_SLOTS, 48, 4, 5120], pl.BF16]],
    recurrent_snapshots: pl.InOut[pl.Tensor[[1, STATE_SLOTS, 48, GDN_SNAP_ROWS, 128], pl.FP32]],
    out: pl.Out[pl.Tensor[[R, 3072], pl.BF16]],
    max_count: pl.Scalar[pl.INT32],
):
    rows = pl.tensor.dim(projected, 0)
    conv_out = pl.create_tensor([rows, 5120], dtype=pl.BF16)
    qn = pl.create_tensor([rows, 1024], dtype=pl.FP32)
    kn = pl.create_tensor([rows, 1024], dtype=pl.FP32)
    log_decay = pl.create_tensor([rows, 32], dtype=pl.FP32)
    beta = pl.create_tensor([rows, 32], dtype=pl.FP32)
    core = pl.create_tensor([rows, 3072], dtype=pl.BF16)
    conv_update(
        projected, conv_w, counts, row_offsets, slots, conv_states, conv_snapshots, conv_out,
        0, 0, max_count, 0, 0, qn, kn, 0, 0,
    )
    delta_parameters(a, b, a_log, dt_bias, log_decay, beta, 16)
    delta_normalize(conv_out, qn, kn, rows)
    inclusive, strict, identity = make_gdn_prefill_constants(max_count)
    delta_core_batched_prefill(
        conv_out, qn, kn, log_decay, beta, counts, row_offsets, slots,
        recurrent_states, recurrent_snapshots, core, 0, 0, max_count, 0,
        resume_counts, inclusive, strict, identity, 0,
    )
    delta_gate(core, z, norm, out, rows)
    delta_zero_padding(out, counts, row_offsets)
    return conv_states, recurrent_states, conv_snapshots, recurrent_snapshots, out


@pl.jit(auto_scope=False)
def gdn_decode_verify_fwd(
    projected: pl.Tensor[[R, 5120], pl.BF16],
    z: pl.Tensor[[R, 3072], pl.BF16],
    a: pl.Tensor[[R, 32], pl.BF16],
    b: pl.Tensor[[R, 32], pl.BF16],
    conv_w: pl.Tensor[[4, 5120], pl.BF16],
    a_log: pl.Tensor[[1, 32], pl.BF16],
    dt_bias: pl.Tensor[[1, 32], pl.BF16],
    norm: pl.Tensor[[1, 128], pl.BF16],
    counts: pl.Tensor[[B], pl.INT32],
    row_offsets: pl.Tensor[[B], pl.INT32],
    slots: pl.Tensor[[B], pl.INT32],
    resume_counts: pl.Tensor[[B], pl.INT32],
    conv_states: pl.InOut[pl.Tensor[[STATE_SLOTS, 48, 4, 5120], pl.BF16]],
    recurrent_states: pl.InOut[pl.Tensor[[STATE_SLOTS, 48, 24, 128, 128], pl.FP32]],
    conv_snapshots: pl.InOut[pl.Tensor[[4, STATE_SLOTS, 48, 4, 5120], pl.BF16]],
    recurrent_snapshots: pl.InOut[pl.Tensor[[1, STATE_SLOTS, 48, GDN_SNAP_ROWS, 128], pl.FP32]],
    out: pl.Out[pl.Tensor[[R, 3072], pl.BF16]],
):
    rows = pl.tensor.dim(projected, 0)
    conv_out = pl.create_tensor([rows, 5120], dtype=pl.BF16)
    qn = pl.create_tensor([rows, 1024], dtype=pl.FP32)
    kn = pl.create_tensor([rows, 1024], dtype=pl.FP32)
    log_decay = pl.create_tensor([rows, 32], dtype=pl.FP32)
    beta = pl.create_tensor([rows, 32], dtype=pl.FP32)
    conv_update(
        projected, conv_w, counts, row_offsets, slots, conv_states, conv_snapshots, conv_out,
        0, 1, 4, 0, 1, qn, kn, 0, 0,
    )
    delta_parameters(a, b, a_log, dt_bias, log_decay, beta, 16)
    delta_serial_prefix_gated(
        conv_out, qn, kn, log_decay, beta, counts, row_offsets, slots,
        recurrent_states, recurrent_snapshots, out, 0, 1, resume_counts,
        z, norm, False,
    )
    delta_zero_padding(out, counts, row_offsets)
    return conv_states, recurrent_states, conv_snapshots, recurrent_snapshots, out


def _gdn_reference(tensors, snapshot_mode: int):
    import torch
    import torch.nn.functional as F

    projected = tensors["projected"].float()
    z = tensors["z"].float()
    a = tensors["a"].float()
    b = tensors["b"].float()
    conv_w = tensors["conv_w"].float()
    a_log = tensors["a_log"][0].float()
    dt_bias = tensors["dt_bias"][0].float()
    norm_w = tensors["norm"][0].float()
    counts = tensors["counts"].tolist()
    offsets = tensors["row_offsets"].tolist()
    slots = tensors["slots"].tolist()

    conv_states = tensors["conv_states"]
    rec_states = tensors["recurrent_states"]
    conv_snaps = tensors["conv_snapshots"]
    rec_snaps = tensors["recurrent_snapshots"]
    out = torch.zeros_like(tensors["out"])

    log_decay = -F.softplus(a + dt_bias) * torch.exp(a_log)
    beta = torch.sigmoid(b).to(torch.bfloat16).float()

    for seq_idx, (count, off, slot) in enumerate(zip(counts, offsets, slots)):
        if count <= 0:
            continue
        hist = conv_states[slot, 0].float().clone()
        seq_in = projected[off : off + count]
        conv_seq = torch.empty((count, 5120), dtype=torch.float32)
        window = hist.clone()
        for t in range(count):
            window = torch.cat([window[1:], seq_in[t : t + 1]], dim=0)
            if snapshot_mode > 0 and t < 4:
                conv_snaps[t, slot, 0].copy_(window.to(torch.bfloat16))
            raw = (window * conv_w).sum(dim=0).to(torch.bfloat16).float()
            conv_seq[t] = F.silu(raw).to(torch.bfloat16).float()
        conv_states[slot, 0].copy_(window.to(torch.bfloat16))

        q_raw = conv_seq[:, :1024].view(count, 8, 128)
        k_raw = conv_seq[:, 1024:2048].view(count, 8, 128)
        v_raw = conv_seq[:, 2048:].view(count, 24, 128)
        qn = q_raw * torch.rsqrt((q_raw * q_raw).sum(dim=-1, keepdim=True) + 1e-6) * (128.0 ** -0.5)
        kn = k_raw * torch.rsqrt((k_raw * k_raw).sum(dim=-1, keepdim=True) + 1e-6)

        state = rec_states[slot, 0].clone()  # [24, 128, 128]
        if snapshot_mode > 0 and 1 < count <= 4:
            rec_snaps[0, slot, 0, :3072, :].copy_(state.view(3072, 128))
        core_seq = torch.empty((count, 24, 128), dtype=torch.float32)
        for t in range(count):
            row = off + t
            g_t = torch.exp(log_decay[row, :24])[:, None, None]
            beta_t = beta[row, :24][:, None]
            q_t = qn[t].repeat_interleave(3, dim=0)  # [24, 128]
            k_t = kn[t].repeat_interleave(3, dim=0)  # [24, 128]
            v_t = v_raw[t]  # [24, 128]
            decayed = state * g_t
            remembered = torch.einsum("hvk,hk->hv", decayed, k_t)
            delta = (v_t - remembered) * beta_t
            state = decayed + torch.einsum("hv,hk->hvk", delta, k_t)
            core_seq[t] = torch.einsum("hvk,hk->hv", state, q_t).to(torch.bfloat16).float()
            if snapshot_mode > 0 and count <= 4 and t + 1 < count:
                for h in range(24):
                    for vh in range(2):
                        vh_idx = h * 2 + vh
                        op_row = 3072 + (vh_idx * 3 + t) * 3
                        rec_snaps[0, slot, 0, op_row, :].fill_(float(g_t[h, 0, 0].item()))
                        rec_snaps[0, slot, 0, op_row + 1, :].copy_(k_t[h])
                        rec_snaps[0, slot, 0, op_row + 2, :64].copy_(delta[h, vh * 64 : (vh + 1) * 64])
        rec_states[slot, 0].copy_(state)

        z_seq = z[off : off + count].view(count, 24, 128)
        inv = torch.rsqrt((core_seq * core_seq).mean(dim=-1, keepdim=True) + 1e-6)
        normed = (core_seq * inv).to(torch.bfloat16).float()
        weighted = (normed * norm_w).to(torch.bfloat16).float()
        gated = (weighted * F.silu(z_seq)).to(torch.bfloat16)
        out[off : off + count].copy_(gated.view(count, 3072))
    tensors["out"].copy_(out)


def _build_gdn_specs(rows: int, counts_list: list[int], offsets_list: list[int],
                     slots_list: list[int], include_max_count: bool, seed_base: int):
    import torch
    from golden import ScalarSpec, TensorSpec

    batch = len(counts_list)
    state_slots = 2
    gen = torch.Generator().manual_seed(seed_base)
    projected = (torch.randn(rows, 5120, generator=gen) * 0.25).to(torch.bfloat16)
    z = (torch.randn(rows, 3072, generator=gen) * 0.5).to(torch.bfloat16)
    a = (torch.randn(rows, 32, generator=gen) * 0.3).to(torch.bfloat16)
    b = (torch.randn(rows, 32, generator=gen) * 0.5).to(torch.bfloat16)
    conv_w = (torch.randn(4, 5120, generator=gen) * 0.2).to(torch.bfloat16)
    a_log = (torch.randn(1, 32, generator=gen) * 0.2 - 1.5).to(torch.bfloat16)
    dt_bias = (torch.randn(1, 32, generator=gen) * 0.2).to(torch.bfloat16)
    norm = (1.0 + 0.1 * torch.randn(1, 128, generator=gen)).to(torch.bfloat16)
    conv_states = (torch.randn(state_slots, 48, 4, 5120, generator=gen) * 0.1).to(torch.bfloat16)
    rec_states = torch.randn(state_slots, 48, 24, 128, 128, generator=gen) * 0.05
    specs = [
        TensorSpec("projected", [rows, 5120], torch.bfloat16, init_value=projected),
        TensorSpec("z", [rows, 3072], torch.bfloat16, init_value=z),
        TensorSpec("a", [rows, 32], torch.bfloat16, init_value=a),
        TensorSpec("b", [rows, 32], torch.bfloat16, init_value=b),
        TensorSpec("conv_w", [4, 5120], torch.bfloat16, init_value=conv_w),
        TensorSpec("a_log", [1, 32], torch.bfloat16, init_value=a_log),
        TensorSpec("dt_bias", [1, 32], torch.bfloat16, init_value=dt_bias),
        TensorSpec("norm", [1, 128], torch.bfloat16, init_value=norm),
        TensorSpec("counts", [batch], torch.int32, init_value=torch.tensor(counts_list, dtype=torch.int32)),
        TensorSpec("row_offsets", [batch], torch.int32, init_value=torch.tensor(offsets_list, dtype=torch.int32)),
        TensorSpec("slots", [batch], torch.int32, init_value=torch.tensor(slots_list, dtype=torch.int32)),
        TensorSpec("resume_counts", [batch], torch.int32, init_value=torch.zeros(batch, dtype=torch.int32)),
        TensorSpec("conv_states", [state_slots, 48, 4, 5120], torch.bfloat16, init_value=conv_states),
        TensorSpec("recurrent_states", [state_slots, 48, 24, 128, 128], torch.float32, init_value=rec_states),
        TensorSpec("conv_snapshots", [4, state_slots, 48, 4, 5120], torch.bfloat16),
        TensorSpec("recurrent_snapshots", [1, state_slots, 48, GDN_SNAP_ROWS, 128], torch.float32),
        TensorSpec("out", [rows, 3072], torch.bfloat16),
    ]
    if include_max_count:
        specs.append(ScalarSpec("max_count", torch.int32, max(counts_list)))
    return specs


def _make_gdn_state_comparator(active_slots: list[int], diff_thd: float, pct_thd: float):
    """Compare updated layer-0 active slots numerically and verify untouched state exactly."""
    import torch
    from golden import ratio_reldiff

    num_cmp = ratio_reldiff(diff_thd=diff_thd, pct_thd=pct_thd)

    def _cmp(actual, expected, **kwargs):
        for slot in range(actual.shape[0]):
            if slot in active_slots:
                ok, msg = num_cmp(actual[slot, 0], expected[slot, 0], **kwargs)
                if not ok:
                    return False, f"slot {slot} layer 0 mismatch: {msg}"
                if not torch.equal(actual[slot, 1:], expected[slot, 1:]):
                    return False, f"slot {slot} untouched layers modified"
            else:
                if not torch.equal(actual[slot], expected[slot]):
                    return False, f"inactive slot {slot} modified"
        return True, f"updated layer-0 slots {active_slots} within tolerance; untouched state exact"

    return _cmp


if __name__ == "__main__":
    import argparse

    from golden import ratio_reldiff, run

    parser = argparse.ArgumentParser(description="Qwen3.8-27B BF16 GDN layer golden tests.")
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a2a3", "a5"], default="a2a3")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--compile-only", action="store_true", default=False)
    args = parser.parse_args()

    print("[case] gdn_prefill B=1 count=160 (full 128 chunk + 32 tail)", flush=True)
    res_prefill = run(
        fn=gdn_prefill_fwd,
        specs=_build_gdn_specs(192, [160], [0], [0], include_max_count=True, seed_base=801),
        golden_fn=lambda t: _gdn_reference(t, snapshot_mode=0),
        config=dict(backend_type=args.backend_type, execution_mode=False, device_id=args.device),
        compare_fn={
            "conv_states": _make_gdn_state_comparator([0], 0.01, 0.01),
            "recurrent_states": _make_gdn_state_comparator([0], 0.02, 0.03),
            "conv_snapshots": ratio_reldiff(diff_thd=0.01, pct_thd=0.01),
            "recurrent_snapshots": ratio_reldiff(diff_thd=0.01, pct_thd=0.01),
            "out": ratio_reldiff(diff_thd=0.02, pct_thd=0.03),
        },
        compile_only=args.compile_only,
    )
    if not res_prefill.passed:
        if res_prefill.error:
            print(res_prefill.error)
        raise SystemExit("FAILED gdn_prefill")

    print("[case] gdn_decode_verify B=2 counts=[4, 3] with 1-bank snapshots", flush=True)
    res_decode = run(
        fn=gdn_decode_verify_fwd,
        specs=_build_gdn_specs(16, [4, 3], [0, 4], [0, 1], include_max_count=False, seed_base=802),
        golden_fn=lambda t: _gdn_reference(t, snapshot_mode=1),
        config=dict(backend_type=args.backend_type, execution_mode=False, device_id=args.device),
        compare_fn={
            "conv_states": _make_gdn_state_comparator([0, 1], 0.01, 0.01),
            "recurrent_states": _make_gdn_state_comparator([0, 1], 0.02, 0.03),
            "conv_snapshots": ratio_reldiff(diff_thd=0.01, pct_thd=0.01),
            "recurrent_snapshots": ratio_reldiff(diff_thd=0.02, pct_thd=0.03),
            "out": ratio_reldiff(diff_thd=0.02, pct_thd=0.03),
        },
        compile_only=args.compile_only,
    )
    if not res_decode.passed:
        if res_decode.error:
            print(res_decode.error)
        raise SystemExit("FAILED gdn_decode_verify")
