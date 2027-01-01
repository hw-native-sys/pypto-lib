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
"""C1A publication, dense index selection and tensor-parallel prefill."""

import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "models.deepseek_v4_1_flash_lowlat"


from functools import partial

import pypto.language as pl
import pypto.language.distributed as pld
import torch

from .config import LOCAL_H, LOCAL_O_WIDTH, D
from .prefill_cp_allgather import retire_prefill_signals
from .prefill_indexer import (
    dense_prefill_keys,
    dense_prefill_tile,
    gather_prefill_kv,
    golden_prefill_indexer,
    golden_select,
    index_projection,
    publish_dense_index_q,
    score_prefill_dense_pool_native,
    unpack_bf16_nz,
)
from .prefill_swa import (
    H_LOCAL,
    HISTORY,
    INDEX_TOPK,
    LIMIT,
    PAGES,
    POOL,
    TOKENS,
    W_PAGES,
    A,
    C,
    P,
    R,
    S,
    _fp4_keys,
    _scatter_rows,
    attention_peak_bytes,
    build_attention_specs,
    golden_attention,
    project_window,
    rotate_tail,
    run_attention,
    ulysses_attention,
)
from .prefill_attention import (
    merge_prefill_indices,
    prefill_c1a_compressor_lowlat,
    prepare_prefill_main_lowlat,
)
from .prefill_utils import pack_prefill_cache, prefill_ring_heap, unpack_prefill_cache
from .quant import decode_e8m0, unpack_fp4_e2m1
from .rmsnorm import golden_rms_norm

PAGE_ROWS = 128
MAIN = LIMIT
CMP_N = R


@pl.jit.inline(auto_scope=False)
def prefill_publish_decoder(
    encoder_hidden: pl.Tensor,
    c1a_compressor_wkv: pl.Tensor,
    compressor_norm_weight: pl.Tensor,
    index_wk: pl.Tensor,
    index_norm_weight: pl.Tensor,
    compressed_cos: pl.Tensor,
    compressed_sin: pl.Tensor,
    local_positions: pl.Tensor,
    c1a_compressed_slots: pl.Tensor,
    c1a_cache: pl.Tensor,
    c1a_index: pl.Tensor,
    c1a_scales: pl.Tensor,
    cmp_window: pld.DistributedTensor,
    cmp_arrived: pld.DistributedTensor,
    local_encoder_active: pl.Scalar[pl.INT32],
    encoder_count: pl.Scalar[pl.INT32],
    rank: pl.Scalar[pl.INT32],
    cmp_epoch: pl.Scalar[pl.INT32],
):
    """Publish encoder keys and index rows before the layer-20 decoder replay."""
    return prefill_c1a_compressor_lowlat(
        encoder_hidden,
        c1a_compressor_wkv,
        compressor_norm_weight,
        local_positions,
        compressed_cos,
        compressed_sin,
        index_wk,
        index_norm_weight,
        c1a_compressed_slots,
        c1a_cache,
        c1a_index,
        c1a_scales,
        cmp_window,
        cmp_arrived,
        rank,
        cmp_epoch,
        local_encoder_active,
        encoder_count,
    )


@pl.jit.inline(auto_scope=False)
def prefill_c1a_index_chunk(
    qb_payload: pl.Tensor,
    qb_scales: pl.Tensor,
    hidden: pl.Tensor,
    cos: pl.Tensor,
    sin: pl.Tensor,
    index_wq_b: pl.Tensor,
    index_wq_b_scale: pl.Tensor,
    index_weights_proj: pl.Tensor,
    keys: pl.Tensor,
    key_scales: pl.Tensor,
    ks: pl.Tensor,
    ke: pl.Tensor,
    klen: pl.Tensor,
    max_keys: pl.Scalar[pl.INDEX],
    pool: pl.Tensor,
    topk: pl.Tensor,
    start: pl.Scalar[pl.INDEX],
    count: pl.Scalar[pl.INT32],
    positions: pl.Tensor,
    logits_ready: pl.Scalar[pl.TASK_ID],
):
    """Select both compressed tokens and reusable candidate blocks for one local score tile."""
    query, scales = publish_dense_index_q(
        qb_payload,
        qb_scales,
        index_wq_b,
        index_wq_b_scale,
        cos,
        sin,
        positions,
        start,
        count,
    )
    weights = pl.create_tensor([count, 32], dtype=pl.BF16)
    index_projection(hidden, index_weights_proj, weights, count)
    return score_prefill_dense_pool_native(
        query,
        scales,
        weights,
        keys,
        key_scales,
        ks,
        ke,
        klen,
        pool,
        topk,
        count,
        max_keys,
        logits_ready,
    )


@pl.jit.inline(auto_scope=False)
def pad_index_rows(indices: pl.Tensor, active: pl.Scalar[pl.INT32], width: pl.constexpr):
    capacity = pl.tensor.dim(indices, 0)
    if active < capacity:
        workers = pl.min(capacity - active, pl.system.available_aiv_count())
        with pl.spmd(workers, name_hint="prefill_pad_indices"):
            for row in pl.range(active + pl.tile.get_block_idx(), capacity, workers):
                indices[row : row + 1, :] = pl.full([1, width], dtype=pl.INT32, value=-1)
    return indices


@pl.jit.inline(auto_scope=False)
def prefill_c1a_full(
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
    compressor_wkv: pl.Tensor,
    compressor_norm_weight: pl.Tensor,
    index_wk: pl.Tensor,
    index_norm_weight: pl.Tensor,
    index_wq_b: pl.Tensor,
    index_wq_b_scale: pl.Tensor,
    index_weights_proj: pl.Tensor,
    compressed_cos: pl.Tensor,
    compressed_sin: pl.Tensor,
    history_slots: pl.Tensor,
    main_slots: pl.Tensor,
    kv_work: pl.Tensor,
    merged_work: pl.Tensor,
    q_window_indices: pl.Tensor,
    q_positions: pl.Tensor,
    index_ks: pl.Tensor,
    index_ke: pl.Tensor,
    index_klen: pl.Tensor,
    window_slots: pl.Tensor,
    kv_restore_indices: pl.Tensor,
    window_cache: pl.Tensor,
    compressed_slots: pl.Tensor,
    compressed_cache: pl.Tensor,
    index_cache: pl.Tensor,
    index_scales: pl.Tensor,
    index_block_table: pl.Tensor,
    c1a_keys: pl.Tensor,
    c1a_key_scales: pl.Tensor,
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
    cmp_window: pld.DistributedTensor,
    cmp_arrived: pld.DistributedTensor,
    output: pl.Tensor,
    topk_indices: pl.Tensor,
    pool_block_ids: pl.Tensor,
    local_tokens: pl.Scalar[pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
    rank: pl.Scalar[pl.INT32],
    attn_epoch: pl.Scalar[pl.INT32],
    cmp_epoch: pl.Scalar[pl.INT32],
    publish_compressed: pl.constexpr = False,
):
    """Gather both key scale layouts and produce the initial C1A selection."""
    published = pl.system.task_invalid()
    if publish_compressed:
        published = prefill_publish_decoder(
            q_hidden,
            compressor_wkv,
            compressor_norm_weight,
            index_wk,
            index_norm_weight,
            compressed_cos,
            compressed_sin,
            q_positions,
            compressed_slots,
            compressed_cache,
            index_cache,
            index_scales,
            cmp_window,
            cmp_arrived,
            local_tokens,
            num_tokens,
            rank,
            cmp_epoch,
        )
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
        published,
    )

    main_offset = pl.tensor.dim(history_slots, 0) + num_tokens
    main_rows = pl.tensor.dim(main_slots, 0)
    prepare_prefill_main_lowlat(compressed_cache, main_slots, main_rows, kv_work, main_offset)
    gather_prefill_kv(main_slots, index_cache, index_scales, c1a_keys, c1a_key_scales)
    if local_tokens > 0:
        dense_scales = c1a_key_scales[: 2 * main_rows, :]
        max_keys = dense_prefill_keys(main_slots, index_cache, index_block_table)
        tile = dense_prefill_tile(max_keys, 1024, 512)
        previous = pl.system.task_invalid()
        prior = pl.system.task_invalid()
        for start in pl.range(0, local_tokens, tile):
            count = pl.min(tile, local_tokens - start)
            stop = start + count
            done = prefill_c1a_index_chunk(
                qb_payload,
                qb_scales,
                q_hidden[start:stop, :],
                compressed_cos,
                compressed_sin,
                index_wq_b,
                index_wq_b_scale,
                index_weights_proj,
                c1a_keys,
                dense_scales,
                index_ks[start:stop],
                index_ke[start:stop],
                index_klen[start:stop],
                max_keys,
                pool_block_ids[start:stop, :],
                topk_indices[start:stop, :],
                start,
                count,
                q_positions,
                prior,
            )
            prior = previous
            previous = done
        merge_prefill_indices(merged_work, q_window_indices, topk_indices, main_offset, local_tokens)
    pad_index_rows(topk_indices, local_tokens, INDEX_TOPK)
    pad_index_rows(pool_block_ids, local_tokens, POOL)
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
def l2_prefill_c1a_full(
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
    compressor_wkv: pl.Tensor[[D, 512], pl.BF16, pl.NZ],
    compressor_norm_weight: pl.Tensor[[512], pl.BF16],
    index_wk: pl.Tensor[[512, 128], pl.BF16, pl.NZ],
    index_norm_weight: pl.Tensor[[128], pl.BF16],
    index_wq_b: pl.Tensor[[1280, 4096], pl.FP8E4M3FN],
    index_wq_b_scale: pl.Tensor[[40, 4096], pl.FP8E8M0],
    index_weights_proj: pl.Tensor[[D, 32], pl.BF16, pl.NZ],
    compressed_cos: pl.Tensor[[LIMIT, 32], pl.FP32],
    compressed_sin: pl.Tensor[[LIMIT, 32], pl.FP32],
    history_slots: pl.Tensor[[HISTORY], pl.INT32],
    main_slots: pl.Tensor[[MAIN], pl.INT32],
    q_window_indices: pl.Tensor[[R, 128], pl.INT32],
    q_positions: pl.Tensor[[R], pl.INT32],
    index_ks: pl.Tensor[[R], pl.INT32],
    index_ke: pl.Tensor[[R], pl.INT32],
    index_klen: pl.Tensor[[R], pl.INT32],
    window_slots: pl.Tensor[[TOKENS], pl.INT64],
    kv_restore_indices: pl.Tensor[[TOKENS], pl.INT32],
    compressed_slots: pl.Tensor[[TOKENS], pl.INT64],
    index_block_table: pl.Tensor[[1, PAGES], pl.INT32],
    num_tokens: pl.Tensor[[1], pl.INT32],
    local_tokens: pl.Tensor[[1], pl.INT32],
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
    cmp_window: pld.DistributedTensor,
    cmp_arrived: pld.DistributedTensor,
    window_cache: pl.InOut[pl.Tensor[[W_PAGES, 128, 1, 544], pl.UINT8]],
    compressed_cache: pl.InOut[pl.Tensor[[PAGES, PAGE_ROWS, 1, 320], pl.UINT8]],
    index_cache: pl.InOut[pl.Tensor[[PAGES, PAGE_ROWS, 1, 64], pl.UINT8]],
    index_scales: pl.InOut[pl.Tensor[[PAGES, PAGE_ROWS, 1, 4], pl.FP8E8M0]],
    output: pl.Out[pl.Tensor[[R, D], pl.BF16]],
    topk_indices: pl.Out[pl.Tensor[[R, 512], pl.INT32]],
    pool_block_ids: pl.Out[pl.Tensor[[R, 2048], pl.INT32]],
    rank: pl.Scalar[pl.INT32],
):
    active = pl.read(num_tokens, [0])
    local = pl.read(local_tokens, [0])
    calendar = pl.cast(active, pl.INT64) * 65537 + local
    pl.system.set_outer_calendar_hash(calendar * P + rank)
    kv_work = pl.create_tensor([HISTORY + TOKENS + MAIN, 512], dtype=pl.BF16)
    merged_work = pl.create_tensor([R, 640], dtype=pl.INT32)
    c1a_keys = pl.create_tensor([MAIN, 64], dtype=pl.UINT8)
    c1a_key_scales = pl.create_tensor([4 * MAIN, 2], dtype=pl.UINT8)
    prefill_c1a_full(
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
        compressor_wkv,
        compressor_norm_weight,
        index_wk,
        index_norm_weight,
        index_wq_b,
        index_wq_b_scale,
        index_weights_proj,
        compressed_cos,
        compressed_sin,
        history_slots,
        main_slots,
        kv_work,
        merged_work,
        q_window_indices,
        q_positions,
        index_ks,
        index_ke,
        index_klen,
        window_slots,
        kv_restore_indices,
        window_cache,
        compressed_slots,
        compressed_cache,
        index_cache,
        index_scales,
        index_block_table,
        c1a_keys,
        c1a_key_scales,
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
        cmp_window,
        cmp_arrived,
        output,
        topk_indices,
        pool_block_ids,
        local,
        active,
        rank,
        1,
        1,
        publish_compressed=True,
    )
    retire_prefill_signals(output, kv_arrived, 0, rank, P, True)
    retire_prefill_signals(output, q_latent_arrived, 0, rank, P, True)
    retire_prefill_signals(output, q_arrived, 0, rank, P, True)
    retire_prefill_signals(output, sink_arrived, 0, rank, P, True)
    retire_prefill_signals(output, o_arrived, 0, rank, P, True)
    retire_prefill_signals(output, reduce_arrived, 0, rank, P, True)
    retire_prefill_signals(output, cmp_arrived, 0, rank, P, True)
    return window_cache, compressed_cache, index_cache, index_scales, output, topk_indices, pool_block_ids


@pl.jit.host
def l3_prefill_c1a_full(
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
    compressor_wkv: pl.Array[P, pl.Tensor[[D, 512], pl.BF16, pl.NZ]],
    compressor_norm_weight: pl.Array[P, pl.Tensor[[512], pl.BF16]],
    index_wk: pl.Array[P, pl.Tensor[[512, 128], pl.BF16, pl.NZ]],
    index_norm_weight: pl.Array[P, pl.Tensor[[128], pl.BF16]],
    index_wq_b: pl.Array[P, pl.Tensor[[1280, 4096], pl.FP8E4M3FN]],
    index_wq_b_scale: pl.Array[P, pl.Tensor[[40, 4096], pl.FP8E8M0]],
    index_weights_proj: pl.Array[P, pl.Tensor[[D, 32], pl.BF16, pl.NZ]],
    compressed_cos: pl.Array[P, pl.Tensor[[LIMIT, 32], pl.FP32]],
    compressed_sin: pl.Array[P, pl.Tensor[[LIMIT, 32], pl.FP32]],
    history_slots: pl.Array[P, pl.Tensor[[HISTORY], pl.INT32]],
    main_slots: pl.Array[P, pl.Tensor[[MAIN], pl.INT32]],
    q_window_indices: pl.Array[P, pl.Tensor[[R, 128], pl.INT32]],
    q_positions: pl.Array[P, pl.Tensor[[R], pl.INT32]],
    index_ks: pl.Array[P, pl.Tensor[[R], pl.INT32]],
    index_ke: pl.Array[P, pl.Tensor[[R], pl.INT32]],
    index_klen: pl.Array[P, pl.Tensor[[R], pl.INT32]],
    window_slots: pl.Array[P, pl.Tensor[[TOKENS], pl.INT64]],
    kv_restore_indices: pl.Array[P, pl.Tensor[[TOKENS], pl.INT32]],
    compressed_slots: pl.Array[P, pl.Tensor[[TOKENS], pl.INT64]],
    index_block_table: pl.Array[P, pl.Tensor[[1, PAGES], pl.INT32]],
    num_tokens: pl.Array[P, pl.Tensor[[1], pl.INT32]],
    local_tokens: pl.Array[P, pl.Tensor[[1], pl.INT32]],
    window_cache: pl.InOut[pl.Array[P, pl.Tensor[[W_PAGES, 128, 1, 544], pl.UINT8]]],
    compressed_cache: pl.InOut[pl.Array[P, pl.Tensor[[PAGES, PAGE_ROWS, 1, 320], pl.UINT8]]],
    index_cache: pl.InOut[pl.Array[P, pl.Tensor[[PAGES, PAGE_ROWS, 1, 64], pl.UINT8]]],
    index_scales: pl.InOut[pl.Array[P, pl.Tensor[[PAGES, PAGE_ROWS, 1, 4], pl.FP8E8M0]]],
    output: pl.Out[pl.Array[P, pl.Tensor[[R, D], pl.BF16]]],
    topk_indices: pl.Out[pl.Array[P, pl.Tensor[[R, 512], pl.INT32]]],
    pool_block_ids: pl.Out[pl.Array[P, pl.Tensor[[R, 2048], pl.INT32]]],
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
    cmp_window_buf = pld.alloc_window_buffer([P * CMP_N, 416], dtype=pl.UINT8)
    cmp_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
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
        cmp_window = pld.window(cmp_window_buf, [P * CMP_N, 416], dtype=pl.UINT8)
        cmp_arrived = pld.window(cmp_arrived_buf, [P, 1], dtype=pl.INT32)
        l2_prefill_c1a_full(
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
            compressor_wkv[rank],
            compressor_norm_weight[rank],
            index_wk[rank],
            index_norm_weight[rank],
            index_wq_b[rank],
            index_wq_b_scale[rank],
            index_weights_proj[rank],
            compressed_cos[rank],
            compressed_sin[rank],
            history_slots[rank],
            main_slots[rank],
            q_window_indices[rank],
            q_positions[rank],
            index_ks[rank],
            index_ke[rank],
            index_klen[rank],
            window_slots[rank],
            kv_restore_indices[rank],
            compressed_slots[rank],
            index_block_table[rank],
            num_tokens[rank],
            local_tokens[rank],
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
            cmp_window,
            cmp_arrived,
            window_cache[rank],
            compressed_cache[rank],
            index_cache[rank],
            index_scales[rank],
            output[rank],
            topk_indices[rank],
            pool_block_ids[rank],
            rank,
            device=rank,
        )


def prefill_c1a_store_slots(slots, positions, active):
    """Keep the latest absolute position per physical C1A slot and break ties in input order."""
    if slots.ndim != 1 or positions.shape != slots.shape or not 0 <= active <= len(slots):
        raise ValueError("Expected parallel vectors and a valid active prefix")
    valid = (slots[:active] >= 0) & (positions[:active] >= 0)
    indices = torch.where(valid)[0]
    ordered = indices[positions[indices].argsort(stable=True)]
    ordered = ordered[slots[ordered].argsort(stable=True)]
    out = torch.full_like(slots, -1)
    out[ordered] = slots[ordered]
    out[ordered[:-1][slots[ordered[:-1]] == slots[ordered[1:]]]] = -1
    return out


def _candidate_pool(scores, lengths):
    """Use each block maximum and always retain the most recent causal block."""
    n, width = scores.shape
    if not width:
        return torch.full((n, POOL), -1, dtype=torch.int32)
    padded = torch.nn.functional.pad(scores, (0, -width % 8), value=-torch.inf)
    maxima = padded.unflatten(-1, (-1, 8)).amax(-1).bfloat16()
    maxima.clamp_max_(torch.finfo(torch.bfloat16).max)
    blocks = (lengths + 7) // 8
    live = torch.where(blocks > 0)[0]
    maxima[live, blocks[live].long() - 1] = torch.inf
    return golden_select(maxima, blocks, POOL, sorted_index=True)


def _publish(t, latent, positions, slots, ratio):
    """Store the two separate packed records at the same physical row."""
    live = slots >= 0
    ids = slots[live].long()
    cos = t["compressed_cos"][0, positions[live].long()]
    sin = t["compressed_sin"][0, positions[live].long()]
    selected = latent[live]
    packed = pack_prefill_cache(rotate_tail(selected, cos, sin), ratio)
    wk = unpack_bf16_nz(t["index_wk"][0])
    projected = (selected.float() @ wk.float()).bfloat16()
    keys = golden_rms_norm(projected, t["index_norm_weight"][0])
    payload, scales = _fp4_keys(rotate_tail(keys, cos, sin))
    for field, source in (("compressed_cache", packed), ("index_cache", payload), ("index_scales", scales)):
        cache = t[field].view(torch.uint8)
        cache[0].reshape(-1, source.shape[-1])[ids] = source
        cache[1:].copy_(cache[:1])


def _c1a_publish(t, hidden, positions):
    weight = unpack_bf16_nz(t["compressor_wkv"][0]).float()
    projected = (hidden.float() @ weight).bfloat16()
    latent = golden_rms_norm(projected, t["compressor_norm_weight"][0])
    slots = prefill_c1a_store_slots(t["compressed_slots"][0, : len(hidden)], positions, len(hidden))
    _publish(t, latent, positions, slots, 1)


def select_compressed(t, hidden, qa, positions, cos, sin, order, rows, mode, *, ratio, publish):
    """Evaluate selection in chronological order, preserving the scheduler's gathered offsets."""

    def local(name):
        return t[name].flatten(0, 1)[order]

    lengths = local("index_klen")
    args = {}
    main = None
    if mode == "full":
        publish(t, hidden, positions)
        slots = t["main_slots"][0].long()
        cache = t["compressed_cache"][0].reshape(-1, 320)
        main = unpack_prefill_cache(cache[slots.clamp_min(0)])
        main[slots < 0] = 0
        keys = unpack_fp4_e2m1(t["index_cache"][0])
        scales = decode_e8m0(t["index_scales"][0])
        table = t["index_block_table"][0]
    else:
        keys = unpack_fp4_e2m1(t["c1a_keys"][0])[:, None, None, :]
        scales = decode_e8m0(t["c1a_key_scales_sparse"][0])[:, None, None, :]
        table = torch.arange(len(keys), dtype=torch.int32)[None, :]
        args["pool_block_ids"] = local("pool_block_ids")
    values = (keys * scales.repeat_interleave(32, -1)).bfloat16()
    scores, topk = golden_prefill_indexer(
        hidden,
        qa,
        torch.zeros_like(positions),
        values,
        table,
        lengths,
        t["index_wq_b"][0],
        t["index_wq_b_scale"][0],
        t["index_weights_proj"][0],
        cos,
        sin,
        ks=local("index_ks"),
        c2a=ratio == 2,
        **args,
    )
    if mode == "full" and ratio == 1:
        t["pool_block_ids"].copy_(_scatter_rows(_candidate_pool(scores, lengths), rows, -1))
    return topk, main


def golden_c1a_prefill(tensors, *, mode="full", dense=False):
    if mode not in ("full", "reindex", "reuse"):
        raise ValueError("Expected C1A full, reindex or reuse mode")
    selector = partial(select_compressed, ratio=1, publish=_c1a_publish)
    golden_attention(tensors, mode=mode, dense=dense, select=selector)


def build_c1a_specs(args, entry=l3_prefill_c1a_full, *, mode="full"):
    return build_attention_specs(args, entry, ratio=1, mode=mode)


def c1a_full_workspace(local, current, count, active, keys, max_row_keys, *, publish_bytes=0):
    width = (max_row_keys + 255) // 256 * 256
    score = min(active, 1024) * (4 * width + 8192)
    return attention_peak_bytes(local, current, keys) + score + 72 * keys + count * 416 + publish_bytes


def prefill_c1a_full_ring_heap(specs, args):
    return prefill_ring_heap(c1a_full_workspace(R, C, TOKENS, R, MAIN, MAIN, publish_bytes=R * 4096))


if __name__ == "__main__":
    run_attention(
        l3_prefill_c1a_full, build_c1a_specs, golden_c1a_prefill, prefill_c1a_full_ring_heap, mode="full"
    )
