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
"""BF16 and FP32-partial matrix projection kernels for Qwen3.8-27B TP2 BF16."""

import pypto.language as pl

from config import (
    MAX_LAUNCH_BLOCKS,
    MAX_MIXED_LAUNCH_BLOCKS,
    MIXED_ROW_BAND_MIN_ROWS,
    R,
)

@pl.jit.inline
def linear_partial_m16(
    x: pl.Tensor, w: pl.Tensor, out: pl.Tensor,
    active_rows: pl.Scalar[pl.INDEX], prune_rows: pl.constexpr,
    n_tag: pl.constexpr = 0, k_tag: pl.constexpr = 0,
):
    rows = pl.tensor.dim(x, 0)
    width = pl.tensor.dim(w, 0)
    inner = pl.tensor.dim(w, 1)
    logical_tasks = rows // 16 * (width // 128)
    launch_blocks = pl.min(logical_tasks, MAX_LAUNCH_BLOCKS)
    with pl.spmd(launch_blocks, name_hint='qwen_batched_linear_m16'):
        for task in pl.range(pl.tile.get_block_idx(), logical_tasks, launch_blocks):
            row = task // (width // 128) * 16
            col = task % (width // 128) * 128
            acc = pl.create_tensor([16, 128], dtype=pl.FP32)
            if prune_rows:
                for k in pl.pipeline(0, inner // 512, stage=2):
                    a = pl.slice(x, [16, 512], [row, k * 512], valid_shape=[active_rows, 512])
                    b = pl.slice(w, [128, 512], [col, k * 512])
                    acc = pl.matmul_acc(acc, a, b, b_trans=True, init_cond=k == 0)
                out = pl.assemble(out, pl.set_validshape(acc, active_rows, 128), [row, col])
            else:
                for k in pl.range(inner // 512):
                    a = pl.slice(x, [16, 512], [row, k * 512])
                    b = pl.slice(w, [128, 512], [col, k * 512])
                    acc = pl.matmul_acc(acc, a, b, b_trans=True, init_cond=k == 0)
                out[row:row + 16, col:col + 128] = acc
    return out


@pl.jit.inline
def linear_partial_m16_ffn_tail(
    x: pl.Tensor, w: pl.Tensor, out: pl.Tensor,
    n_tag: pl.constexpr = 0, k_tag: pl.constexpr = 0,
):
    rows = pl.tensor.dim(x, 0)
    width = pl.tensor.dim(w, 0)
    inner = pl.tensor.dim(w, 1)
    logical_tasks = (rows % 128) // 16 * (width // 128)
    launch_blocks = pl.min(logical_tasks, MAX_LAUNCH_BLOCKS)
    with pl.spmd(launch_blocks, name_hint='qwen_ffn_down_m16_tail'):
        for task in pl.range(pl.tile.get_block_idx(), logical_tasks, launch_blocks):
            row = rows // 128 * 128 + task // (width // 128) * 16
            col = task % (width // 128) * 128
            acc = pl.create_tensor([16, 128], dtype=pl.FP32)
            for k in pl.range(inner // 512):
                a = pl.slice(x, [16, 512], [row, k * 512])
                b = pl.slice(w, [128, 512], [col, k * 512])
                acc = pl.matmul_acc(acc, a, b, b_trans=True, init_cond=k == 0)
            out[row:row + 16, col:col + 128] = acc
    return out


@pl.jit.inline
def linear_partial_m32(
    x: pl.Tensor, w: pl.Tensor, out: pl.Tensor,
    n_tag: pl.constexpr = 0, k_tag: pl.constexpr = 0,
):
    rows = pl.tensor.dim(x, 0)
    width = pl.tensor.dim(w, 0)
    inner = pl.tensor.dim(w, 1)
    logical_tasks = rows // 32 * (width // 128)
    launch_blocks = pl.min(logical_tasks, MAX_LAUNCH_BLOCKS)
    with pl.spmd(launch_blocks, name_hint='qwen_batched_linear_m32'):
        for task in pl.range(pl.tile.get_block_idx(), logical_tasks, launch_blocks):
            row = task // (width // 128) * 32
            col = task % (width // 128) * 128
            acc = pl.create_tensor([32, 128], dtype=pl.FP32)
            for k in pl.pipeline(0, inner // 512, stage=2):
                a = pl.slice(x, [32, 512], [row, k * 512])
                b = pl.slice(w, [128, 512], [col, k * 512])
                acc = pl.matmul_acc(acc, a, b, b_trans=True, init_cond=k == 0)
            out[row:row + 32, col:col + 128] = acc
    return out


@pl.jit.inline(auto_scope=False)
def linear_partial_m64_pair(x: pl.Tensor, w: pl.Tensor, out: pl.Tensor):
    rows = pl.tensor.dim(x, 0)
    width = pl.tensor.dim(w, 0)
    inner = pl.tensor.dim(w, 1)
    logical_tasks = rows // 128 * (width // 128)
    launch_blocks = pl.min(logical_tasks, pl.system.available_cluster_count())
    with pl.spmd(launch_blocks, name_hint="qwen_batched_linear_m64_pair"):
        for task in pl.range(pl.tile.get_block_idx(), logical_tasks, launch_blocks):
            row = task // (width // 128) * 128
            col = task % (width // 128) * 128
            acc0 = pl.create_tensor([64, 128], dtype=pl.FP32)
            acc1 = pl.create_tensor([64, 128], dtype=pl.FP32)
            for k in pl.pipeline(0, inner // 512, stage=2):
                a0 = pl.slice(x, [64, 512], [row, k * 512])
                a1 = pl.slice(x, [64, 512], [row + 64, k * 512])
                b = pl.slice(w, [128, 512], [col, k * 512])
                acc0 = pl.matmul_acc(acc0, a0, b, b_trans=True, init_cond=k == 0)
                acc1 = pl.matmul_acc(acc1, a1, b, b_trans=True, init_cond=k == 0)
            out[row:row + 64, col:col + 128] = acc0
            out[row + 64:row + 128, col:col + 128] = acc1
    return out


@pl.jit.inline
def linear_partial_m64(
    x: pl.Tensor, w: pl.Tensor, out: pl.Tensor, stages: pl.constexpr,
    n_tag: pl.constexpr = 0, k_tag: pl.constexpr = 0,
):
    rows = pl.tensor.dim(x, 0)
    width = pl.tensor.dim(w, 0)
    inner = pl.tensor.dim(w, 1)
    logical_tasks = rows // 64 * (width // 128)
    launch_blocks = pl.min(logical_tasks, MAX_LAUNCH_BLOCKS)
    with pl.spmd(launch_blocks, name_hint='qwen_batched_linear_m64'):
        for task in pl.range(pl.tile.get_block_idx(), logical_tasks, launch_blocks):
            row = task // (width // 128) * 64
            col = task % (width // 128) * 128
            acc = pl.create_tensor([64, 128], dtype=pl.FP32)
            for k in pl.pipeline(0, inner // 512, stage=stages):
                a = pl.slice(x, [64, 512], [row, k * 512])
                b = pl.slice(w, [128, 512], [col, k * 512])
                acc = pl.matmul_acc(acc, a, b, b_trans=True, init_cond=k == 0)
            out[row:row + 64, col:col + 128] = acc
    return out


@pl.jit.inline
def attention_output_decode_band(x: pl.Tensor[[R, 3072], pl.BF16],
                    w: pl.Tensor[[5120, 3072], pl.BF16],
                    out: pl.Tensor[[R, 5120], pl.FP32], rows: pl.constexpr):
    with pl.spmd(40, name_hint="qwen_decode_attention_out_wide"):
        pl.set_cache_policy(w, pl.CachePolicy.BYPASS)
        col = pl.tile.get_block_idx() * 128
        acc = pl.create_tensor([rows, 128], dtype=pl.FP32)
        for k in pl.pipeline(6, stage=2):
            activation = pl.slice(x, [rows, 512], [0, k * 512])
            weight = pl.slice(w, [128, 512], [col, k * 512])
            acc = pl.matmul_acc(acc, activation, weight, b_trans=True, init_cond=k == 0)
        out[0:rows, col:col + 128] = acc
    return out


@pl.jit.inline
def attention_output_mixed_tail(x: pl.Tensor, w: pl.Tensor, out: pl.Tensor, rows: pl.constexpr,
                                 first_row: pl.Scalar[pl.INDEX]):
    with pl.spmd(40, name_hint="qwen_mixed_attention_out_tail"):
        col = pl.tile.get_block_idx() * 128
        acc = pl.create_tensor([rows, 128], dtype=pl.FP32)
        for k in pl.pipeline(6, stage=2):
            activation = pl.slice(x, [rows, 512], [first_row, k * 512])
            weight = pl.slice(w, [128, 512], [col, k * 512])
            acc = pl.matmul_acc(acc, activation, weight, b_trans=True, init_cond=k == 0)
        out[first_row:first_row + rows, col:col + 128] = acc
    return out


@pl.jit.inline(auto_scope=False)
def attention_output_decode(x: pl.Tensor, w: pl.Tensor, out: pl.Tensor):
    rows = pl.tensor.dim(x, 0)
    if rows == 16:
        attention_output_decode_band(x, w, out, 16)
    elif rows == 32:
        attention_output_decode_band(x, w, out, 32)
    elif rows == 48:
        attention_output_decode_band(x, w, out, 48)
    elif rows == 64:
        attention_output_decode_band(x, w, out, 64)
    elif rows == 80:
        attention_output_decode_band(x, w, out, 80)
    elif rows == 96:
        attention_output_decode_band(x, w, out, 96)
    elif rows == 112:
        attention_output_decode_band(x, w, out, 112)
    else:
        attention_output_decode_band(x, w, out, 128)
    return out


@pl.jit.inline
def linear_partial_m128(
    x: pl.Tensor, w: pl.Tensor, out: pl.Tensor, first_row: pl.Scalar[pl.INDEX],
    n_tag: pl.constexpr = 0, k_tag: pl.constexpr = 0,
):
    rows = pl.tensor.dim(x, 0)
    width = pl.tensor.dim(w, 0)
    inner = pl.tensor.dim(w, 1)
    logical_tasks = (rows - first_row) // 128 * (width // 256)
    launch_blocks = pl.min(logical_tasks, MAX_LAUNCH_BLOCKS)
    with pl.spmd(launch_blocks, name_hint='qwen_batched_linear_m128_n256'):
        for task in pl.range(pl.tile.get_block_idx(), logical_tasks, launch_blocks):
            row = first_row + task // (width // 256) * 128
            col = task % (width // 256) * 256
            acc = pl.create_tensor([128, 256], dtype=pl.FP32)
            for k in pl.pipeline(0, inner // 256, stage=2):
                a = pl.slice(x, [128, 256], [row, k * 256])
                b = pl.slice(w, [256, 256], [col, k * 256])
                acc = pl.matmul_acc(acc, a, b, b_trans=True, init_cond=k == 0)
            out[row:row + 128, col:col + 256] = acc
    return out


@pl.jit.inline(auto_scope=False)
def linear_partial_m128_ffn_panel(x: pl.Tensor, w: pl.Tensor, out: pl.Tensor,
                                 row: pl.Scalar[pl.INDEX], col: pl.Scalar[pl.INDEX]):
    acc = pl.create_tensor([128, 128], dtype=pl.FP32)
    for k in pl.pipeline(0, 17, stage=2):
        a = pl.slice(x, [128, 512], [row, k * 512])
        b = pl.slice(w, [128, 512], [col, k * 512])
        acc = pl.matmul_acc(acc, a, b, b_trans=True, init_cond=k == 0)
    out[row:row + 128, col:col + 128] = acc


@pl.jit.inline
def linear_partial_m128_ffn(x: pl.Tensor, w: pl.Tensor, out: pl.Tensor):
    rows = pl.tensor.dim(x, 0)
    logical_tasks = rows // 128 * 40
    launch_blocks = pl.min(logical_tasks, MAX_LAUNCH_BLOCKS)
    with pl.spmd(launch_blocks, name_hint='qwen_ffn_down_m128_fp32'):
        for task in pl.range(pl.tile.get_block_idx(), logical_tasks, launch_blocks):
            row = task // 40 * 128
            col = task % 40 * 128
            linear_partial_m128_ffn_panel(x, w, out, row, col)
    return out


@pl.jit.inline(auto_scope=False)
def linear_partial_m128_ffn_streaming(x: pl.Tensor, w: pl.Tensor, out: pl.Tensor):
    with pl.spmd(40, name_hint='qwen_ffn_down_m128_streaming'):
        pl.set_cache_policy(w, pl.CachePolicy.BYPASS)
        col = pl.tile.get_block_idx() * 128
        linear_partial_m128_ffn_panel(x, w, out, 0, col)
    return out


@pl.jit.inline
def linear_partial_m128_ffn_wide(x: pl.Tensor, w: pl.Tensor, out: pl.Tensor):
    rows = pl.tensor.dim(x, 0)
    logical_tasks = rows // 128 * 20
    launch_blocks = pl.min(logical_tasks, MAX_LAUNCH_BLOCKS)
    with pl.spmd(launch_blocks, name_hint='qwen_ffn_down_m128_n256_fp32'):
        for task in pl.range(pl.tile.get_block_idx(), logical_tasks, launch_blocks):
            row = task // 20 * 128
            col = task % 20 * 256
            acc = pl.create_tensor([128, 256], dtype=pl.FP32)
            for k in pl.pipeline(0, 34, stage=2):
                a = pl.slice(x, [128, 256], [row, k * 256])
                b = pl.slice(w, [256, 256], [col, k * 256])
                acc = pl.matmul_acc(acc, a, b, b_trans=True, init_cond=k == 0)
            out[row:row + 128, col:col + 256] = acc
    return out


@pl.jit.inline
def linear_partial_down_pair_m128(x: pl.Tensor, w: pl.Tensor, out: pl.Tensor):
    rows = pl.tensor.dim(x, 0)
    logical_tasks = rows // 256 * 40
    launch_blocks = pl.min(logical_tasks, MAX_LAUNCH_BLOCKS)
    with pl.spmd(launch_blocks, name_hint='qwen_ffn_down_pair_m128'):
        for task in pl.range(pl.tile.get_block_idx(), logical_tasks, launch_blocks):
            row = task // 40 * 256
            col = task % 40 * 128
            acc = pl.create_tensor([128, 128], dtype=pl.FP32)
            second = pl.create_tensor([128, 128], dtype=pl.FP32)
            for k in pl.pipeline(0, 34, stage=2):
                a = pl.slice(x, [128, 256], [row, k * 256])
                b = pl.slice(w, [128, 256], [col, k * 256])
                acc = pl.matmul_acc(acc, a, b, b_trans=True, init_cond=k == 0)
                a_second = pl.slice(x, [128, 256], [row + 128, k * 256])
                second = pl.matmul_acc(second, a_second, b, b_trans=True, init_cond=k == 0)
            out[row + 128:row + 256, col:col + 128] = second
            out[row:row + 128, col:col + 128] = acc
    return out


@pl.jit.inline
def linear_down_pair_bf16(x: pl.Tensor, w: pl.Tensor, out: pl.Tensor):
    rows = pl.tensor.dim(x, 0)
    tasks = rows // 256 * 40
    blocks = pl.min(tasks, MAX_LAUNCH_BLOCKS)
    with pl.spmd(blocks, name_hint="qwen_mlp_down_pair_bf16"):
        for task in pl.range(pl.tile.get_block_idx(), tasks, blocks):
            row = task // 40 * 256
            col = task % 40 * 128
            acc = pl.tile.create([128, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
            acc_next = pl.tile.create([128, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
            for k in pl.pipeline(0, 34, stage=2):
                wmat = pl.load(w, [col, k * 256], [128, 256], target_memory=pl.MemorySpace.Mat)
                wt = pl.tile.transpose_view(wmat)
                xmat = pl.load(x, [row, k * 256], [128, 256], target_memory=pl.MemorySpace.Mat)
                acc = pl.tile.matmul_acc(acc, xmat, wt, init_cond=k == 0)
                xnext = pl.load(x, [row + 128, k * 256], [128, 256], target_memory=pl.MemorySpace.Mat)
                acc_next = pl.tile.matmul_acc(acc_next, xnext, wt, init_cond=k == 0)
            pl.store(acc_next, [row + 128, col], out)
            pl.store(acc, [row, col], out)


@pl.jit.inline
def linear_down_unpaired_m128_bf16(x: pl.Tensor, w: pl.Tensor, out: pl.Tensor):
    rows = pl.tensor.dim(x, 0)
    row = rows // 256 * 256
    with pl.spmd(20, name_hint="qwen_mlp_down_unpaired_m128_bf16"):
        col = pl.tile.get_block_idx() * 256
        acc = pl.tile.create([128, 256], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
        for k in pl.pipeline(0, 34, stage=2):
            activation = pl.tile.load(x, [row, k * 256], [128, 256], target_memory=pl.MemorySpace.Mat)
            weight = pl.tile.load(w, [col, k * 256], [256, 256], target_memory=pl.MemorySpace.Mat)
            acc = pl.tile.matmul_acc(acc, activation, pl.tile.transpose_view(weight), init_cond=k == 0)
        pl.store(acc, [row, col], out)


@pl.jit.inline
def linear_partial(
    x: pl.Tensor, w: pl.Tensor, out: pl.Tensor,
    n_tag: pl.constexpr = 0, k_tag: pl.constexpr = 0,
):
    rows = pl.tensor.dim(x, 0)
    if rows >= 2048:
        out = linear_partial_m128(x, w, out, 0, n_tag, k_tag)
        if rows % 128 != 0:
            out = linear_partial_m16_ffn_tail(x, w, out, n_tag, k_tag)
    elif rows % 64 == 0:
        out = linear_partial_m64(x, w, out, 1, n_tag, k_tag)
    elif rows % 32 == 0:
        out = linear_partial_m32(x, w, out, n_tag, k_tag)
    else:
        out = linear_partial_m16(x, w, out, 16, False, n_tag, k_tag)
    return out


@pl.jit.inline
def linear_bf16_qz_decode_fixpipe(x: pl.Tensor, qw: pl.Tensor, zw: pl.Tensor,
                                qout: pl.Tensor, zout: pl.Tensor, m_rows: pl.constexpr):
    with pl.spmd(40, name_hint="qwen_gdn_qz_decode_fixpipe"):
        pl.set_cache_policy(qw, pl.CachePolicy.BYPASS)
        pl.set_cache_policy(zw, pl.CachePolicy.BYPASS)
        panel = pl.tile.get_block_idx()
        col = panel * 128
        qacc = pl.tile.create([m_rows, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
        zacc = pl.tile.create([m_rows, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
        for kb in pl.pipeline(0, 20, stage=2):
            activation = pl.tile.load(x, [0, kb * 256], [m_rows, 256], target_memory=pl.MemorySpace.Mat)
            qweight = pl.tile.load(qw, [col, kb * 256], [128, 256], target_memory=pl.MemorySpace.Mat)
            qacc = pl.tile.matmul_acc(qacc, activation, pl.tile.transpose_view(qweight), init_cond=kb == 0)
            if panel < 24:
                zweight = pl.tile.load(zw, [col, kb * 256], [128, 256], target_memory=pl.MemorySpace.Mat)
                zacc = pl.tile.matmul_acc(zacc, activation, pl.tile.transpose_view(zweight), init_cond=kb == 0)
        pl.tile.store(qacc, [0, col], qout)
        if panel < 24:
            pl.tile.store(zacc, [0, col], zout)
    return qout, zout


@pl.jit.inline
def linear_bf16_qz_fused(
    x: pl.Tensor,
    qw: pl.Tensor,
    zw: pl.Tensor,
    qout: pl.Tensor,
    zout: pl.Tensor,
    m_tile: pl.constexpr,
):
    """Fuse the GDN Q and Z BF16 projections over a shared activation tile."""
    rows = pl.tensor.dim(x, 0)
    logical_tasks = rows // m_tile * 40
    for worker in pl.spmd(64, name_hint='qwen_gdn_qz_fused'):
        for task in pl.range(worker, logical_tasks, 64):
            row = task // 40 * m_tile
            panel = task % 40
            col = panel * 128
            qacc = pl.create_tensor([m_tile, 128], dtype=pl.FP32)
            zacc = pl.create_tensor([m_tile, 128], dtype=pl.FP32)
            for kb in pl.pipeline(0, 20, stage=2):
                a = pl.slice(x, [m_tile, 256], [row, kb * 256])
                qw_tile = pl.slice(qw, [128, 256], [col, kb * 256])
                qacc = pl.matmul_acc(qacc, a, qw_tile, b_trans=True, init_cond=kb == 0)
                if panel < 24:
                    zw_tile = pl.slice(zw, [128, 256], [col, kb * 256])
                    zacc = pl.matmul_acc(zacc, a, zw_tile, b_trans=True, init_cond=kb == 0)
            if m_tile == 128:
                # Drain the full-row accumulators in 16-row vector tiles.
                for stripe in pl.range(m_tile // 16):
                    offset = stripe * 16
                    q = pl.slice(qacc, [16, 128], [offset, 0])
                    qout[row + offset:row + offset + 16, col:col + 128] = pl.cast(q, pl.BF16, mode='rint')
                    if panel < 24:
                        z = pl.slice(zacc, [16, 128], [offset, 0])
                        zout[row + offset:row + offset + 16, col:col + 128] = pl.cast(z, pl.BF16, mode='rint')
            else:
                qout[row:row + m_tile, col:col + 128] = pl.cast(qacc, pl.BF16, mode='rint')
                if panel < 24:
                    zout[row:row + m_tile, col:col + 128] = pl.cast(zacc, pl.BF16, mode='rint')
    return qout, zout


@pl.jit.inline
def linear_bf16_m16(
    x: pl.Tensor, w: pl.Tensor, out: pl.Tensor, prefetch: pl.constexpr,
    n_tag: pl.constexpr = 0, k_tag: pl.constexpr = 0,
):
    rows = pl.tensor.dim(x, 0)
    width = pl.tensor.dim(w, 0)
    inner = pl.tensor.dim(w, 1)
    logical_tasks = rows // 16 * (width // 128)
    launch_blocks = pl.min(logical_tasks, MAX_MIXED_LAUNCH_BLOCKS)
    with pl.spmd(launch_blocks, name_hint='qwen_batched_linear_bf16_m16'):
        for task in pl.range(pl.tile.get_block_idx(), logical_tasks, launch_blocks):
            row = task // (width // 128) * 16
            col = task % (width // 128) * 128
            acc = pl.create_tensor([16, 128], dtype=pl.FP32)
            if prefetch:
                for k in pl.pipeline(0, inner // 512, stage=2):
                    a = pl.slice(x, [16, 512], [row, k * 512])
                    b = pl.slice(w, [128, 512], [col, k * 512])
                    acc = pl.matmul_acc(acc, a, b, b_trans=True, init_cond=k == 0)
            else:
                for k in pl.range(inner // 512):
                    a = pl.slice(x, [16, 512], [row, k * 512])
                    b = pl.slice(w, [128, 512], [col, k * 512])
                    acc = pl.matmul_acc(acc, a, b, b_trans=True, init_cond=k == 0)
            out[row:row + 16, col:col + 128] = pl.cast(acc, pl.BF16, mode='rint')
    return out


@pl.jit.inline
def linear_bf16_m32(
    x: pl.Tensor, w: pl.Tensor, out: pl.Tensor,
    n_tag: pl.constexpr = 0, k_tag: pl.constexpr = 0,
):
    rows = pl.tensor.dim(x, 0)
    width = pl.tensor.dim(w, 0)
    inner = pl.tensor.dim(w, 1)
    logical_tasks = rows // 32 * (width // 128)
    launch_blocks = pl.min(logical_tasks, MAX_MIXED_LAUNCH_BLOCKS)
    with pl.spmd(launch_blocks, name_hint='qwen_batched_linear_bf16_m32'):
        for task in pl.range(pl.tile.get_block_idx(), logical_tasks, launch_blocks):
            row = task // (width // 128) * 32
            col = task % (width // 128) * 128
            acc = pl.create_tensor([32, 128], dtype=pl.FP32)
            for k in pl.pipeline(0, inner // 512, stage=2):
                a = pl.slice(x, [32, 512], [row, k * 512])
                b = pl.slice(w, [128, 512], [col, k * 512])
                acc = pl.matmul_acc(acc, a, b, b_trans=True, init_cond=k == 0)
            out[row:row + 32, col:col + 128] = pl.cast(acc, pl.BF16, mode='rint')
    return out


@pl.jit.inline
def linear_bf16_m64(
    x: pl.Tensor, w: pl.Tensor, out: pl.Tensor,
    n_tag: pl.constexpr = 0, k_tag: pl.constexpr = 0,
):
    rows = pl.tensor.dim(x, 0)
    width = pl.tensor.dim(w, 0)
    inner = pl.tensor.dim(w, 1)
    logical_tasks = rows // 64 * (width // 128)
    launch_blocks = pl.min(logical_tasks, MAX_MIXED_LAUNCH_BLOCKS)
    with pl.spmd(launch_blocks, name_hint='qwen_batched_linear_bf16_m64'):
        for task in pl.range(pl.tile.get_block_idx(), logical_tasks, launch_blocks):
            row = task // (width // 128) * 64
            col = task % (width // 128) * 128
            acc = pl.create_tensor([64, 128], dtype=pl.FP32)
            for k in pl.range(inner // 512):
                a = pl.slice(x, [64, 512], [row, k * 512])
                b = pl.slice(w, [128, 512], [col, k * 512])
                acc = pl.matmul_acc(acc, a, b, b_trans=True, init_cond=k == 0)
            out[row:row + 64, col:col + 128] = pl.cast(acc, pl.BF16, mode='rint')
    return out


@pl.jit.inline
def linear_bf16_m128_prefix(
    x: pl.Tensor, w: pl.Tensor, out: pl.Tensor,
    n_tag: pl.constexpr = 0, k_tag: pl.constexpr = 0,
):
    rows = pl.tensor.dim(x, 0)
    width = pl.tensor.dim(w, 0)
    inner = pl.tensor.dim(w, 1)
    logical_tasks = rows // 128 * (width // 128)
    launch_blocks = pl.min(logical_tasks, MAX_MIXED_LAUNCH_BLOCKS)
    with pl.spmd(launch_blocks, name_hint='qwen_linear_bf16_m128_prefix_fixpipe'):
        for task in pl.range(pl.tile.get_block_idx(), logical_tasks, launch_blocks):
            row = task // (width // 128) * 128
            col = task % (width // 128) * 128
            acc = pl.tile.create([128, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
            for k in pl.pipeline(0, inner // 512, stage=2):
                activation = pl.tile.load(x, [row, k * 512], [128, 512], target_memory=pl.MemorySpace.Mat)
                weight = pl.tile.load(w, [col, k * 512], [128, 512], target_memory=pl.MemorySpace.Mat)
                acc = pl.tile.matmul_acc(acc, activation, pl.tile.transpose_view(weight), init_cond=k == 0)
            pl.tile.store(acc, [row, col], out)
    return out


@pl.jit.inline
def linear_bf16_m16_tail(
    x: pl.Tensor, w: pl.Tensor, out: pl.Tensor,
    n_tag: pl.constexpr = 0, k_tag: pl.constexpr = 0,
):
    rows = pl.tensor.dim(x, 0)
    width = pl.tensor.dim(w, 0)
    inner = pl.tensor.dim(w, 1)
    logical_tasks = (rows % 128) // 16 * (width // 128)
    launch_blocks = pl.min(logical_tasks, MAX_MIXED_LAUNCH_BLOCKS)
    with pl.spmd(launch_blocks, name_hint='qwen_linear_bf16_m16_tail'):
        for task in pl.range(pl.tile.get_block_idx(), logical_tasks, launch_blocks):
            row = rows // 128 * 128 + task // (width // 128) * 16
            col = task % (width // 128) * 128
            acc = pl.create_tensor([16, 128], dtype=pl.FP32)
            for k in pl.range(inner // 512):
                a = pl.slice(x, [16, 512], [row, k * 512])
                b = pl.slice(w, [128, 512], [col, k * 512])
                acc = pl.matmul_acc(acc, a, b, b_trans=True, init_cond=k == 0)
            out[row:row + 16, col:col + 128] = pl.cast(acc, pl.BF16, mode='rint')
    return out


@pl.jit.inline
def linear_bf16_m96_tail(
    x: pl.Tensor, w: pl.Tensor, out: pl.Tensor,
    n_tag: pl.constexpr = 0, k_tag: pl.constexpr = 0,
):
    rows = pl.tensor.dim(x, 0)
    cols = pl.tensor.dim(w, 0)
    inner = pl.tensor.dim(w, 1)
    start = rows // 128 * 128
    panels = cols // 128
    blocks = pl.min(panels, pl.system.available_cluster_count())
    with pl.spmd(blocks, name_hint="qwen_linear_bf16_m96_tail"):
        for panel in pl.range(pl.tile.get_block_idx(), panels, blocks):
            col = panel * 128
            acc = pl.tile.create([96, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
            for k in pl.pipeline(0, inner // 512, stage=2):
                activation = pl.tile.load(x, [start, k * 512], [96, 512], target_memory=pl.MemorySpace.Mat)
                weight = pl.tile.load(w, [col, k * 512], [128, 512], target_memory=pl.MemorySpace.Mat)
                acc = pl.tile.matmul_acc(acc, activation, pl.tile.transpose_view(weight), init_cond=k == 0)
            pl.tile.store(acc, [start, col], out)
    return out


@pl.jit.inline(auto_scope=False)
def linear_bf16_mixed_tail(
    x: pl.Tensor, w: pl.Tensor, out: pl.Tensor,
    n_tag: pl.constexpr = 0, k_tag: pl.constexpr = 0,
):
    if pl.tensor.dim(x, 0) % 128 == 96:
        linear_bf16_m96_tail(x, w, out, n_tag, k_tag)
    else:
        linear_bf16_m16_tail(x, w, out, n_tag, k_tag)


@pl.jit.inline(auto_scope=False)
def linear_bf16_bands(
    x: pl.Tensor, w: pl.Tensor, out: pl.Tensor,
    n_tag: pl.constexpr = 0, k_tag: pl.constexpr = 0,
):
    linear_bf16_m128_prefix(x, w, out, n_tag, k_tag)
    if pl.tensor.dim(x, 0) % 128 != 0:
        linear_bf16_mixed_tail(x, w, out, n_tag, k_tag)


@pl.jit.inline(auto_scope=False)
def linear_partial_bands(
    x: pl.Tensor, w: pl.Tensor, out: pl.Tensor,
    n_tag: pl.constexpr = 0, k_tag: pl.constexpr = 0,
):
    rows = pl.tensor.dim(x, 0)
    linear_partial_m128(x, w, out, 0, n_tag, k_tag)
    if rows % 128 == 96:
        attention_output_mixed_tail(x, w, out, 96, rows // 128 * 128)
    elif rows % 128 == 112:
        attention_output_mixed_tail(x, w, out, 112, rows // 128 * 128)
    elif rows % 128 != 0:
        linear_partial_m16_ffn_tail(x, w, out, n_tag, k_tag)


@pl.jit.inline
def linear_bf16(
    x: pl.Tensor, w: pl.Tensor, out: pl.Tensor,
    n_tag: pl.constexpr = 0, k_tag: pl.constexpr = 0,
):
    rows = pl.tensor.dim(x, 0)
    if rows >= 2048:
        out = linear_bf16_m128_prefix(x, w, out, n_tag, k_tag)
        if rows % 128 != 0:
            out = linear_bf16_m16_tail(x, w, out, n_tag, k_tag)
    elif rows % 64 == 0:
        out = linear_bf16_m64(x, w, out, n_tag, k_tag)
    elif rows % 32 == 0:
        out = linear_bf16_m32(x, w, out, n_tag, k_tag)
    else:
        out = linear_bf16_m16(x, w, out, False, n_tag, k_tag)
    return out


@pl.jit.inline
def linear_bf16_m128_wide(
    x: pl.Tensor, w: pl.Tensor, out: pl.Tensor, first_row: pl.Scalar[pl.INDEX],
    n_tag: pl.constexpr = 0, k_tag: pl.constexpr = 0,
):
    rows = pl.tensor.dim(x, 0)
    width = pl.tensor.dim(w, 0)
    inner = pl.tensor.dim(w, 1)
    logical_tasks = (rows - first_row) // 128 * (width // 256)
    launch_blocks = pl.min(logical_tasks, MAX_MIXED_LAUNCH_BLOCKS)
    with pl.spmd(launch_blocks, name_hint='qwen_linear_bf16_m128_n256_fixpipe'):
        for task in pl.range(pl.tile.get_block_idx(), logical_tasks, launch_blocks):
            row = first_row + task // (width // 256) * 128
            col = task % (width // 256) * 256
            acc = pl.tile.create([128, 256], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
            for k in pl.pipeline(0, inner // 256, stage=2):
                activation = pl.tile.load(x, [row, k * 256], [128, 256], target_memory=pl.MemorySpace.Mat)
                weight = pl.tile.load(w, [col, k * 256], [256, 256], target_memory=pl.MemorySpace.Mat)
                acc = pl.tile.matmul_acc(acc, activation, pl.tile.transpose_view(weight), init_cond=k == 0)
            pl.tile.store(acc, [row, col], out)
    return out


@pl.jit.inline
def linear_projection_pair_m128(
    x: pl.Tensor, w: pl.Tensor, out: pl.Tensor, use_row_bands: pl.constexpr = False,
    n_tag: pl.constexpr = 0, k_tag: pl.constexpr = 0,
):
    rows = pl.tensor.dim(x, 0)
    width = pl.tensor.dim(w, 0)
    inner = pl.tensor.dim(w, 1)
    panels = width // 128
    row_pairs = rows // 256
    tasks = row_pairs * panels
    if use_row_bands:
        blocks = pl.min(tasks, pl.system.available_cluster_count())
    else:
        blocks = pl.min(tasks, MAX_MIXED_LAUNCH_BLOCKS)
    with pl.spmd(blocks, name_hint="qwen_prefill_projection_pair_bf16"):
        for task in pl.range(pl.tile.get_block_idx(), tasks, blocks):
            if use_row_bands:
                # Spread each Cube wave across nearby row pairs while keeping
                # the activation band small enough for repeated output panels.
                band_start = task // (4 * panels) * 4
                band_pairs = pl.min(4, row_pairs - band_start)
                in_band = task - band_start * panels
                row = (band_start + in_band % band_pairs) * 256
                col = in_band // band_pairs * 128
            else:
                row = task // panels * 256
                col = task % panels * 128
            acc = pl.tile.create([128, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
            acc_next = pl.tile.create([128, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
            for k in pl.pipeline(0, inner // 256, stage=2):
                wmat = pl.load(w, [col, k * 256], [128, 256], target_memory=pl.MemorySpace.Mat)
                wt = pl.tile.transpose_view(wmat)
                xmat = pl.load(x, [row, k * 256], [128, 256], target_memory=pl.MemorySpace.Mat)
                acc = pl.tile.matmul_acc(acc, xmat, wt, init_cond=k == 0)
                xnext = pl.load(x, [row + 128, k * 256], [128, 256], target_memory=pl.MemorySpace.Mat)
                acc_next = pl.tile.matmul_acc(acc_next, xnext, wt, init_cond=k == 0)
            pl.store(acc_next, [row + 128, col], out)
            pl.store(acc, [row, col], out)
    return out


@pl.jit.inline
def linear_synced_pair_m128(
    x: pl.Tensor, w: pl.Tensor, out: pl.Tensor,
    n_tag: pl.constexpr = 0, k_tag: pl.constexpr = 0,
):
    rows = pl.tensor.dim(x, 0)
    width = pl.tensor.dim(w, 0)
    inner = pl.tensor.dim(w, 1)
    panels = width // 128
    row_pairs = rows // 256
    paired_tasks = row_pairs * panels
    tail_tasks = rows % 256 // 128 * (panels // 2)
    tasks = paired_tasks + tail_tasks
    blocks = pl.min(tasks, pl.system.available_cluster_count())
    with pl.spmd(blocks, name_hint="qwen_gdn_projection_synced", sync_start=True):
        for task in pl.range(pl.tile.get_block_idx(), tasks, blocks):
            if task < paired_tasks:
                band_start = task // (4 * panels) * 4
                band_pairs = pl.min(4, row_pairs - band_start)
                in_band = task - band_start * panels
                row = (band_start + in_band % band_pairs) * 256
                col = in_band // band_pairs * 128
                acc = pl.tile.create([128, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
                acc_next = pl.tile.create([128, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
                for k in pl.pipeline(0, inner // 256, stage=2):
                    wmat = pl.load(w, [col, k * 256], [128, 256], target_memory=pl.MemorySpace.Mat)
                    wt = pl.tile.transpose_view(wmat)
                    xmat = pl.load(x, [row, k * 256], [128, 256], target_memory=pl.MemorySpace.Mat)
                    acc = pl.tile.matmul_acc(acc, xmat, wt, init_cond=k == 0)
                    xnext = pl.load(x, [row + 128, k * 256], [128, 256], target_memory=pl.MemorySpace.Mat)
                    acc_next = pl.tile.matmul_acc(acc_next, xnext, wt, init_cond=k == 0)
                pl.store(acc_next, [row + 128, col], out)
                pl.store(acc, [row, col], out)
            else:
                tail_row = row_pairs * 256
                tail_col = (task - paired_tasks) * 256
                tail_acc = pl.tile.create([128, 256], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
                for k in pl.pipeline(0, inner // 256, stage=2):
                    tail_x = pl.tile.load(x, [tail_row, k * 256], [128, 256], target_memory=pl.MemorySpace.Mat)
                    tail_w = pl.tile.load(w, [tail_col, k * 256], [256, 256], target_memory=pl.MemorySpace.Mat)
                    tail_acc = pl.tile.matmul_acc(tail_acc, tail_x, pl.tile.transpose_view(tail_w), init_cond=k == 0)
                pl.tile.store(tail_acc, [tail_row, tail_col], out)
    return out


@pl.jit.inline
def linear_ordered_down_pair(x: pl.Tensor, w: pl.Tensor, out: pl.Tensor, order: pl.Array[1, pl.TASK_ID]):
    rows = pl.tensor.dim(x, 0)
    width = pl.tensor.dim(w, 0)
    inner = pl.tensor.dim(w, 1)
    panels = width // 128
    row_pairs = rows // 256
    tasks = row_pairs * panels
    blocks = pl.min(tasks, pl.system.available_cluster_count())
    with pl.spmd(blocks, name_hint="qwen_mlp_down_ordered", sync_start=True, deps=[order]) as done:
        for task in pl.range(pl.tile.get_block_idx(), tasks, blocks):
            band_start = task // (4 * panels) * 4
            band_pairs = pl.min(4, row_pairs - band_start)
            in_band = task - band_start * panels
            row = (band_start + in_band % band_pairs) * 256
            col = in_band // band_pairs * 128
            acc = pl.tile.create([128, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
            acc_next = pl.tile.create([128, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
            for k in pl.pipeline(0, inner // 256, stage=2):
                wmat = pl.load(w, [col, k * 256], [128, 256], target_memory=pl.MemorySpace.Mat)
                wt = pl.tile.transpose_view(wmat)
                xmat = pl.load(x, [row, k * 256], [128, 256], target_memory=pl.MemorySpace.Mat)
                acc = pl.tile.matmul_acc(acc, xmat, wt, init_cond=k == 0)
                xnext = pl.load(x, [row + 128, k * 256], [128, 256], target_memory=pl.MemorySpace.Mat)
                acc_next = pl.tile.matmul_acc(acc_next, xnext, wt, init_cond=k == 0)
            pl.store(acc_next, [row + 128, col], out)
            pl.store(acc, [row, col], out)
    order[0] = done
    return out


@pl.jit.inline(auto_scope=False)
def linear_gdn_qz_synced(x: pl.Tensor, qw: pl.Tensor, zw: pl.Tensor, q: pl.Tensor, z: pl.Tensor):
    rows = pl.tensor.dim(x, 0)
    linear_synced_pair_m128(x, zw, z, 3072, 5120)
    if rows % 128 != 0:
        linear_bf16_mixed_tail(x, zw, z, 3072, 5120)
    linear_synced_pair_m128(x, qw, q, 5120, 5120)
    if rows % 128 != 0:
        linear_bf16_mixed_tail(x, qw, q, 5120, 5120)


@pl.jit.inline(auto_scope=False)
def linear_bf16_with_wide_prefill(
    x: pl.Tensor, w: pl.Tensor, out: pl.Tensor,
    verify_mode: pl.Scalar[pl.INT32],
    n_tag: pl.constexpr = 0, k_tag: pl.constexpr = 0,
):
    rows = pl.tensor.dim(x, 0)
    if rows >= 2048:
        use_paired = 0
        use_row_bands = 0
        if rows % 256 == 0:
            use_paired = 1
        elif verify_mode == 2:
            use_paired = 1
        if use_paired == 1:
            if verify_mode == 2:
                if rows >= MIXED_ROW_BAND_MIN_ROWS:
                    use_row_bands = 1
            if use_row_bands == 1:
                linear_projection_pair_m128(x, w, out, True, n_tag, k_tag)
            else:
                linear_projection_pair_m128(x, w, out, False, n_tag, k_tag)
            if rows % 256 >= 128:
                linear_bf16_m128_wide(x, w, out, rows // 256 * 256, n_tag, k_tag)
        else:
            linear_bf16_m128_wide(x, w, out, 0, n_tag, k_tag)
        if rows % 128 != 0:
            if use_row_bands == 1:
                linear_bf16_mixed_tail(x, w, out, n_tag, k_tag)
            else:
                linear_bf16_m16_tail(x, w, out, n_tag, k_tag)
    else:
        linear_bf16(x, w, out, n_tag, k_tag)
    return out


@pl.jit.inline(auto_scope=False)
def attention_partial_bf16(x: pl.Tensor, weight: pl.Tensor, partial: pl.Tensor):
    rows = pl.tensor.dim(x, 0)
    linear_projection_pair_m128(x, weight, partial, True, 5120, 3072)
    if rows % 256 >= 128:
        linear_bf16_m128_wide(x, weight, partial, rows // 256 * 256, 5120, 3072)
    if rows % 128 != 0:
        linear_bf16_mixed_tail(x, weight, partial, 5120, 3072)
    return partial


@pl.jit.inline(auto_scope=False)
def linear_qkv_decode_band(x: pl.Tensor, w: pl.Tensor, out: pl.Tensor, rows: pl.constexpr):
    panels = 56
    blocks = pl.system.available_cluster_count()
    with pl.spmd(blocks, name_hint="qwen_decode_qkv_wide"):
        for panel in pl.range(pl.tile.get_block_idx(), panels, blocks):
            col = panel * 128
            acc = pl.tile.create([rows, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
            for k in pl.pipeline(0, 10, stage=2):
                activation = pl.tile.load(x, [0, k * 512], [rows, 512], target_memory=pl.MemorySpace.Mat)
                weight = pl.tile.load(w, [col, k * 512], [128, 512], target_memory=pl.MemorySpace.Mat)
                acc = pl.tile.matmul_acc(acc, activation, pl.tile.transpose_view(weight), init_cond=k == 0)
            pl.tile.store(acc, [0, col], out)
    return out


_N_DYN = pl.dynamic("LINEAR_N")
_K_DYN = pl.dynamic("LINEAR_K")


@pl.jit
def linear_bf16_fwd(
    x: pl.Tensor[[R, _K_DYN], pl.BF16],
    w: pl.Tensor[[_N_DYN, _K_DYN], pl.BF16],
    out: pl.Out[pl.Tensor[[R, _N_DYN], pl.BF16]],
):
    return linear_bf16(x, w, out, 0, 0)


@pl.jit
def linear_partial_fwd(
    x: pl.Tensor[[R, _K_DYN], pl.BF16],
    w: pl.Tensor[[_N_DYN, _K_DYN], pl.BF16],
    out: pl.Out[pl.Tensor[[R, _N_DYN], pl.FP32]],
):
    return linear_partial(x, w, out, 0, 0)


@pl.jit(auto_scope=False)
def linear_bf16_wide_fwd(
    x: pl.Tensor[[R, _K_DYN], pl.BF16],
    w: pl.Tensor[[_N_DYN, _K_DYN], pl.BF16],
    out: pl.Out[pl.Tensor[[R, _N_DYN], pl.BF16]],
    verify_mode: pl.Scalar[pl.INT32],
):
    return linear_bf16_with_wide_prefill(x, w, out, verify_mode, 0, 0)


def build_linear_specs(rows: int, width: int, inner: int, out_dtype):
    import torch
    from golden import TensorSpec

    def init_x():
        gen = torch.Generator().manual_seed(101 + rows)
        return (torch.randn(rows, inner, generator=gen) * 0.25).to(torch.bfloat16)

    def init_w():
        gen = torch.Generator().manual_seed(202 + width)
        return (torch.randn(width, inner, generator=gen) * 0.05).to(torch.bfloat16)

    return [
        TensorSpec("x", [rows, inner], torch.bfloat16, init_value=init_x),
        TensorSpec("w", [width, inner], torch.bfloat16, init_value=init_w),
        TensorSpec("out", [rows, width], out_dtype),
    ]


def golden_linear_bf16(tensors):
    import torch

    ref = tensors["x"].float() @ tensors["w"].float().T
    tensors["out"].copy_(ref.to(torch.bfloat16))


def golden_linear_partial(tensors):
    ref = tensors["x"].float() @ tensors["w"].float().T
    tensors["out"].copy_(ref)


if __name__ == "__main__":
    import argparse

    import torch
    from golden import ratio_reldiff, run

    parser = argparse.ArgumentParser(description="Qwen3.8-27B BF16 linear projection golden test.")
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a2a3", "a5"], default="a2a3")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--compile-only", action="store_true", default=False)
    args = parser.parse_args()

    cases = [
        ("linear_bf16", linear_bf16_fwd, golden_linear_bf16, 16, 512, 5120, torch.bfloat16),
        ("linear_bf16", linear_bf16_fwd, golden_linear_bf16, 64, 1024, 5120, torch.bfloat16),
        ("linear_bf16", linear_bf16_fwd, golden_linear_bf16, 128, 512, 5120, torch.bfloat16),
        ("linear_partial", linear_partial_fwd, golden_linear_partial, 16, 512, 5120, torch.float32),
        ("linear_partial", linear_partial_fwd, golden_linear_partial, 64, 512, 5120, torch.float32),
        ("linear_partial", linear_partial_fwd, golden_linear_partial, 128, 512, 5120, torch.float32),
    ]
    for name, fn, golden_fn, rows, width, inner, out_dtype in cases:
        print(f"[case] {name} M={rows} N={width} K={inner}", flush=True)
        result = run(
            fn=fn,
            specs=build_linear_specs(rows, width, inner, out_dtype),
            golden_fn=golden_fn,
            config=dict(backend_type=args.backend_type, execution_mode=False, device_id=args.device),
            compare_fn={"out": ratio_reldiff(diff_thd=0.01, pct_thd=0.02)},
            compile_only=args.compile_only,
        )
        if not result.passed:
            if result.error:
                print(result.error)
            raise SystemExit(f"FAILED {name} at M={rows} N={width} K={inner}")

    from golden import ScalarSpec

    print("[case] linear_bf16_with_wide_prefill M=2192 N=512 K=512 (paired + unpaired M128 + M16 tail)", flush=True)
    wide_specs = build_linear_specs(2192, 512, 512, torch.bfloat16) + [
        ScalarSpec("verify_mode", torch.int32, 2),
    ]
    wide_result = run(
        fn=linear_bf16_wide_fwd,
        specs=wide_specs,
        golden_fn=golden_linear_bf16,
        config=dict(backend_type=args.backend_type, execution_mode=False, device_id=args.device),
        compare_fn={"out": ratio_reldiff(diff_thd=0.01, pct_thd=0.005)},
        compile_only=args.compile_only,
    )
    if not wide_result.passed:
        if wide_result.error:
            print(wide_result.error)
        raise SystemExit("FAILED linear_bf16_with_wide_prefill at M=2192 N=512 K=512")
