# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: devices=2
# ci: no-sim
"""Sliding-window refresh with resident compressed keys and merged indices."""

import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "models.deepseek_v4_1_flash_lowlat"


import pypto.language as pl
import pypto.language.distributed as pld

from .config import LOCAL_H, LOCAL_O_WIDTH, D
from .prefill_cp_allgather import retire_prefill_signals
from .prefill_swa import (
    H_LOCAL,
    HISTORY,
    LIMIT,
    TOKENS,
    W_PAGES,
    WORK_ROWS,
    A,
    C,
    P,
    R,
    S,
    attention_peak_bytes,
    build_attention_specs,
    golden_attention,
    project_window,
    run_attention,
    ulysses_attention,
)
from .prefill_utils import prefill_ring_heap


@pl.jit.inline(auto_scope=False)
def prefill_c1a_reuse(
    q_hidden: pl.Tensor,
    mhc_payload: pl.Tensor,
    mhc_scales: pl.Tensor,
    wq_a: pl.Tensor,
    wq_a_scale: pl.Tensor,
    wq_norm: pl.Tensor,
    wq_b: pl.Tensor,
    wq_b_scale: pl.Tensor,
    wkv: pl.Tensor,
    wkv_scale: pl.Tensor,
    wkv_norm: pl.Tensor,
    attn_sink: pl.Tensor,
    wo_a: pl.Tensor,
    wo_a_scale: pl.Tensor,
    wo_b: pl.Tensor,
    wo_b_scale: pl.Tensor,
    compressed_cos: pl.Tensor,
    compressed_sin: pl.Tensor,
    history_slots: pl.Tensor,
    kv_work: pl.Tensor,
    merged_work: pl.Tensor,
    q_positions: pl.Tensor,
    window_slots: pl.Tensor,
    kv_restore_indices: pl.Tensor,
    window_cache: pl.Tensor,
    kv_window: pld.DistributedTensor,
    kv_arrived: pld.DistributedTensor,
    q_latent_window: pld.DistributedTensor,
    q_latent_scale_window: pld.DistributedTensor,
    q_latent_arrived: pld.DistributedTensor,
    q_window: pld.DistributedTensor,
    q_arrived: pld.DistributedTensor,
    sink_window: pld.DistributedTensor,
    sink_arrived: pld.DistributedTensor,
    o_window: pld.DistributedTensor,
    o_scale_window: pld.DistributedTensor,
    o_arrived: pld.DistributedTensor,
    reduce_window: pld.DistributedTensor,
    reduce_arrived: pld.DistributedTensor,
    output: pl.Tensor,
    local_tokens: pl.Scalar[pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
    rank: pl.Scalar[pl.INT32],
    attn_epoch: pl.Scalar[pl.INT32],
):
    """Update only the sliding window of a resident C1A or C2A attention workspace."""
    rows = pl.tensor.dim(output, 0)
    qb_payload, qb_scales, window_done = project_window(
        mhc_payload,
        mhc_scales,
        wq_a,
        wq_a_scale,
        wq_norm,
        wkv,
        wkv_scale,
        wkv_norm,
        compressed_cos,
        compressed_sin,
        history_slots,
        kv_work,
        q_positions,
        window_slots,
        kv_restore_indices,
        window_cache,
        kv_window,
        kv_arrived,
        rows,
        local_tokens,
        num_tokens,
        rank,
        attn_epoch,
        pl.system.task_invalid(),
    )
    ulysses_attention(
        qb_payload,
        qb_scales,
        wq_b,
        wq_b_scale,
        attn_sink,
        wo_a,
        wo_a_scale,
        wo_b,
        wo_b_scale,
        compressed_cos,
        compressed_sin,
        kv_work,
        merged_work,
        q_positions,
        q_latent_window,
        q_latent_scale_window,
        q_latent_arrived,
        q_window,
        q_arrived,
        sink_window,
        sink_arrived,
        o_window,
        o_scale_window,
        o_arrived,
        reduce_window,
        reduce_arrived,
        output,
        local_tokens,
        rank,
        attn_epoch,
        window_done,
    )
    return output, attn_epoch


@pl.jit(auto_scope=False)
def l2_prefill_c1a_reuse(
    q_hidden: pl.Tensor[[R, D], pl.BF16],
    mhc_payload: pl.Tensor[[A, D], pl.FP8E4M3FN],
    mhc_scales: pl.Tensor[[80, A], pl.INT16],
    wq_a: pl.Tensor[[D, 1280], pl.FP8E4M3FN],
    wq_a_scale: pl.Tensor[[160, 1280], pl.FP8E8M0],
    wq_norm: pl.Tensor[[1280], pl.BF16],
    wq_b: pl.Tensor[[1280, H_LOCAL], pl.FP8E4M3FN],
    wq_b_scale: pl.Tensor[[40, H_LOCAL], pl.FP8E8M0],
    wkv: pl.Tensor[[D, 512], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[160, 512], pl.FP8E8M0],
    wkv_norm: pl.Tensor[[512], pl.BF16],
    attn_sink: pl.Tensor[[LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[H_LOCAL, 1024], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[H_LOCAL // 32, 1024], pl.FP8E8M0],
    wo_b: pl.Tensor[[LOCAL_O_WIDTH, D], pl.FP8E4M3FN],
    wo_b_scale: pl.Tensor[[LOCAL_O_WIDTH // 32, D], pl.FP8E8M0],
    compressed_cos: pl.Tensor[[LIMIT, 32], pl.FP32],
    compressed_sin: pl.Tensor[[LIMIT, 32], pl.FP32],
    history_slots: pl.Tensor[[HISTORY], pl.INT32],
    q_positions: pl.Tensor[[R], pl.INT32],
    window_slots: pl.Tensor[[TOKENS], pl.INT64],
    kv_restore_indices: pl.Tensor[[TOKENS], pl.INT32],
    num_tokens: pl.Tensor[[1], pl.INT32],
    local_tokens: pl.Tensor[[1], pl.INT32],
    merged_work: pl.Tensor[[R, 640], pl.INT32],
    kv_window: pld.DistributedTensor,
    kv_arrived: pld.DistributedTensor,
    q_latent_window: pld.DistributedTensor,
    q_latent_scale_window: pld.DistributedTensor,
    q_latent_arrived: pld.DistributedTensor,
    q_window: pld.DistributedTensor,
    q_arrived: pld.DistributedTensor,
    sink_window: pld.DistributedTensor,
    sink_arrived: pld.DistributedTensor,
    o_window: pld.DistributedTensor,
    o_scale_window: pld.DistributedTensor,
    o_arrived: pld.DistributedTensor,
    reduce_window: pld.DistributedTensor,
    reduce_arrived: pld.DistributedTensor,
    window_cache: pl.InOut[pl.Tensor[[W_PAGES, 128, 1, 544], pl.UINT8]],
    kv_work: pl.InOut[pl.Tensor[[WORK_ROWS, 512], pl.BF16]],
    output: pl.Out[pl.Tensor[[R, D], pl.BF16]],
    rank: pl.Scalar[pl.INT32],
):
    active = pl.read(num_tokens, [0])
    local = pl.read(local_tokens, [0])
    calendar = pl.cast(active, pl.INT64) * 65537 + local
    pl.system.set_outer_calendar_hash(calendar * P + rank)
    prefill_c1a_reuse(
        q_hidden,
        mhc_payload,
        mhc_scales,
        wq_a,
        wq_a_scale,
        wq_norm,
        wq_b,
        wq_b_scale,
        wkv,
        wkv_scale,
        wkv_norm,
        attn_sink,
        wo_a,
        wo_a_scale,
        wo_b,
        wo_b_scale,
        compressed_cos,
        compressed_sin,
        history_slots,
        kv_work,
        merged_work,
        q_positions,
        window_slots,
        kv_restore_indices,
        window_cache,
        kv_window,
        kv_arrived,
        q_latent_window,
        q_latent_scale_window,
        q_latent_arrived,
        q_window,
        q_arrived,
        sink_window,
        sink_arrived,
        o_window,
        o_scale_window,
        o_arrived,
        reduce_window,
        reduce_arrived,
        output,
        local,
        active,
        rank,
        1,
    )
    retire_prefill_signals(output, kv_arrived, 0, rank, P, True)
    retire_prefill_signals(output, q_latent_arrived, 0, rank, P, True)
    retire_prefill_signals(output, q_arrived, 0, rank, P, True)
    retire_prefill_signals(output, sink_arrived, 0, rank, P, True)
    retire_prefill_signals(output, o_arrived, 0, rank, P, True)
    retire_prefill_signals(output, reduce_arrived, 0, rank, P, True)
    return window_cache, kv_work, output


@pl.jit.host
def l3_prefill_c1a_reuse(
    q_hidden: pl.Array[P, pl.Tensor[[R, D], pl.BF16]],
    mhc_payload: pl.Array[P, pl.Tensor[[A, D], pl.FP8E4M3FN]],
    mhc_scales: pl.Array[P, pl.Tensor[[80, A], pl.INT16]],
    wq_a: pl.Array[P, pl.Tensor[[D, 1280], pl.FP8E4M3FN]],
    wq_a_scale: pl.Array[P, pl.Tensor[[160, 1280], pl.FP8E8M0]],
    wq_norm: pl.Array[P, pl.Tensor[[1280], pl.BF16]],
    wq_b: pl.Array[P, pl.Tensor[[1280, H_LOCAL], pl.FP8E4M3FN]],
    wq_b_scale: pl.Array[P, pl.Tensor[[40, H_LOCAL], pl.FP8E8M0]],
    wkv: pl.Array[P, pl.Tensor[[D, 512], pl.FP8E4M3FN]],
    wkv_scale: pl.Array[P, pl.Tensor[[160, 512], pl.FP8E8M0]],
    wkv_norm: pl.Array[P, pl.Tensor[[512], pl.BF16]],
    attn_sink: pl.Array[P, pl.Tensor[[LOCAL_H], pl.FP32]],
    wo_a: pl.Array[P, pl.Tensor[[H_LOCAL, 1024], pl.FP8E4M3FN]],
    wo_a_scale: pl.Array[P, pl.Tensor[[H_LOCAL // 32, 1024], pl.FP8E8M0]],
    wo_b: pl.Array[P, pl.Tensor[[LOCAL_O_WIDTH, D], pl.FP8E4M3FN]],
    wo_b_scale: pl.Array[P, pl.Tensor[[LOCAL_O_WIDTH // 32, D], pl.FP8E8M0]],
    compressed_cos: pl.Array[P, pl.Tensor[[LIMIT, 32], pl.FP32]],
    compressed_sin: pl.Array[P, pl.Tensor[[LIMIT, 32], pl.FP32]],
    history_slots: pl.Array[P, pl.Tensor[[HISTORY], pl.INT32]],
    q_positions: pl.Array[P, pl.Tensor[[R], pl.INT32]],
    window_slots: pl.Array[P, pl.Tensor[[TOKENS], pl.INT64]],
    kv_restore_indices: pl.Array[P, pl.Tensor[[TOKENS], pl.INT32]],
    num_tokens: pl.Array[P, pl.Tensor[[1], pl.INT32]],
    local_tokens: pl.Array[P, pl.Tensor[[1], pl.INT32]],
    merged_work: pl.Array[P, pl.Tensor[[R, 640], pl.INT32]],
    window_cache: pl.InOut[pl.Array[P, pl.Tensor[[W_PAGES, 128, 1, 544], pl.UINT8]]],
    kv_work: pl.InOut[pl.Array[P, pl.Tensor[[WORK_ROWS, 512], pl.BF16]]],
    output: pl.Out[pl.Array[P, pl.Tensor[[R, D], pl.BF16]]],
):
    kv_window_buf = pld.alloc_window_buffer([C, 544], dtype=pl.UINT8)
    kv_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    q_latent_window_buf = pld.alloc_window_buffer([P * S, 1280], dtype=pl.UINT8)
    q_latent_scale_window_buf = pld.alloc_window_buffer([P * S, 40], dtype=pl.UINT8)
    q_latent_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    q_window_buf = pld.alloc_window_buffer([R, 32768], dtype=pl.BF16)
    q_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    sink_window_buf = pld.alloc_window_buffer([P, LOCAL_H], dtype=pl.FP32)
    sink_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    o_window_buf = pld.alloc_window_buffer([C, H_LOCAL], dtype=pl.INT8)
    o_scale_window_buf = pld.alloc_window_buffer([H_LOCAL // 64, P * S], dtype=pl.INT16)
    o_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    reduce_window_buf = pld.alloc_window_buffer([C, D], dtype=pl.BF16)
    reduce_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    for rank in pl.range(P):
        kv_window = pld.window(kv_window_buf, [C, 544], dtype=pl.UINT8)
        kv_arrived = pld.window(kv_arrived_buf, [P, 1], dtype=pl.INT32)
        q_latent_window = pld.window(q_latent_window_buf, [P * S, 1280], dtype=pl.UINT8)
        q_latent_scale_window = pld.window(q_latent_scale_window_buf, [P * S, 40], dtype=pl.UINT8)
        q_latent_arrived = pld.window(q_latent_arrived_buf, [P, 1], dtype=pl.INT32)
        q_window = pld.window(q_window_buf, [R, 32768], dtype=pl.BF16)
        q_arrived = pld.window(q_arrived_buf, [P, 1], dtype=pl.INT32)
        sink_window = pld.window(sink_window_buf, [P, LOCAL_H], dtype=pl.FP32)
        sink_arrived = pld.window(sink_arrived_buf, [P, 1], dtype=pl.INT32)
        o_window = pld.window(o_window_buf, [C, H_LOCAL], dtype=pl.INT8)
        o_scale_window = pld.window(o_scale_window_buf, [H_LOCAL // 64, P * S], dtype=pl.INT16)
        o_arrived = pld.window(o_arrived_buf, [P, 1], dtype=pl.INT32)
        reduce_window = pld.window(reduce_window_buf, [C, D], dtype=pl.BF16)
        reduce_arrived = pld.window(reduce_arrived_buf, [P, 1], dtype=pl.INT32)
        l2_prefill_c1a_reuse(
            q_hidden[rank],
            mhc_payload[rank],
            mhc_scales[rank],
            wq_a[rank],
            wq_a_scale[rank],
            wq_norm[rank],
            wq_b[rank],
            wq_b_scale[rank],
            wkv[rank],
            wkv_scale[rank],
            wkv_norm[rank],
            attn_sink[rank],
            wo_a[rank],
            wo_a_scale[rank],
            wo_b[rank],
            wo_b_scale[rank],
            compressed_cos[rank],
            compressed_sin[rank],
            history_slots[rank],
            q_positions[rank],
            window_slots[rank],
            kv_restore_indices[rank],
            num_tokens[rank],
            local_tokens[rank],
            merged_work[rank],
            kv_window,
            kv_arrived,
            q_latent_window,
            q_latent_scale_window,
            q_latent_arrived,
            q_window,
            q_arrived,
            sink_window,
            sink_arrived,
            o_window,
            o_scale_window,
            o_arrived,
            reduce_window,
            reduce_arrived,
            window_cache[rank],
            kv_work[rank],
            output[rank],
            rank,
            device=rank,
        )


def prefill_reuse_bytes(specs, args):
    """Peak temporary storage excludes caller-owned main keys and merged indices."""
    return attention_peak_bytes(R, C)


def prefill_reuse_ring_heap(specs, args):
    return prefill_ring_heap(prefill_reuse_bytes(specs, args))


def build_c1a_specs(args, entry=l3_prefill_c1a_reuse, *, mode="reuse"):
    return build_attention_specs(args, entry, ratio=1, mode=mode)


def golden_c1a_prefill(tensors, *, mode="reuse", dense=False):
    if mode != "reuse":
        raise ValueError("Expected C1A reuse inputs")
    golden_attention(tensors, mode=mode, dense=dense)


if __name__ == "__main__":
    run_attention(
        l3_prefill_c1a_reuse, build_c1a_specs, golden_c1a_prefill, prefill_reuse_ring_heap, mode="reuse"
    )
