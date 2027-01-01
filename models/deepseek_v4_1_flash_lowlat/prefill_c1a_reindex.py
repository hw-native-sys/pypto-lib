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
"""C1A prefill with sparse candidate reindexing and resident compressed keys."""

import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "models.deepseek_v4_1_flash_lowlat"


from functools import partial

import pypto.language as pl
import pypto.language.distributed as pld

from .config import LOCAL_H, LOCAL_O_WIDTH, D
from .prefill_c1a_full import build_c1a_specs, golden_c1a_prefill, pad_index_rows
from .prefill_cp_allgather import retire_prefill_signals
from .prefill_indexer import (
    allocate_prefill_index_q,
    map_short_prefill,
    pack_prefill_index_q,
    prefill_sparse_metadata_bytes,
    project_prefill_index_q,
    score_prefill_sparse_native,
)
from .prefill_swa import (
    H_LOCAL,
    HISTORY,
    INDEX_TOPK,
    LIMIT,
    POOL,
    TOKENS,
    W_PAGES,
    WORK_ROWS,
    A,
    C,
    P,
    R,
    S,
    attention_peak_bytes,
    project_window,
    run_attention,
    ulysses_attention,
)
from .prefill_attention import merge_prefill_indices
from .prefill_utils import prefill_ring_heap

MAIN = LIMIT
REINDEX_TILE = 1024


@pl.jit.inline(auto_scope=False)
def allocate_reindex_metadata(local_active: pl.Scalar[pl.INT32]):
    """Reserve per-tile sparse schedules for all four layers sharing the candidate pool."""
    rows = pl.max(1, local_active)
    full = (rows - 1) // REINDEX_TILE
    stride = prefill_sparse_metadata_bytes(REINDEX_TILE, POOL)
    tail = prefill_sparse_metadata_bytes(rows - full * REINDEX_TILE, POOL)
    sparse_metadata = pl.create_tensor([full * stride + tail], dtype=pl.UINT8)
    compact_lens = pl.create_tensor([rows], dtype=pl.INT32)
    return sparse_metadata, compact_lens


@pl.jit.inline(auto_scope=False)
def _reindex(
    qb_payload: pl.Tensor,
    qb_scales: pl.Tensor,
    hidden: pl.Tensor,
    positions: pl.Tensor,
    index_wq_b: pl.Tensor,
    index_wq_b_scale: pl.Tensor,
    index_weights_proj: pl.Tensor,
    cos: pl.Tensor,
    sin: pl.Tensor,
    ks: pl.Tensor,
    ke: pl.Tensor,
    klen: pl.Tensor,
    pool: pl.Tensor,
    keys: pl.Tensor,
    key_scales: pl.Tensor,
    metadata: pl.Tensor,
    compact_lens: pl.Tensor,
    prepare_candidates: pl.Scalar[pl.INT32],
    topk: pl.Tensor,
    active: pl.Scalar[pl.INT32],
):
    key_rows = pl.tensor.dim(keys, 0)
    if key_rows <= INDEX_TOPK:
        with pl.spmd(pl.min(active, pl.system.available_aiv_count()), name_hint="prefill_reindex_prefix"):
            topk = map_short_prefill(klen, pool, ks, topk, active)
    else:
        projected = allocate_prefill_index_q(active)
        project_prefill_index_q(qb_payload, qb_scales, index_wq_b, index_wq_b_scale, projected, active)
        stride = prefill_sparse_metadata_bytes(REINDEX_TILE, POOL)
        for start in pl.range(0, active, REINDEX_TILE):
            count = pl.min(REINDEX_TILE, active - start)
            stop = start + count
            offset = start // REINDEX_TILE * stride
            size = prefill_sparse_metadata_bytes(count, POOL)
            with pl.scope():
                q_scale = pl.create_tensor([count * 32, 4], dtype=pl.FP8E8M0)
                query, weights = pack_prefill_index_q(
                    projected[start:stop, :],
                    hidden[start:stop, :],
                    cos,
                    sin,
                    index_weights_proj,
                    q_scale,
                    count,
                    positions[start:stop],
                )
                score_prefill_sparse_native(
                    query,
                    q_scale,
                    weights,
                    keys,
                    key_scales,
                    ks[start:stop],
                    ke[start:stop],
                    klen[start:stop],
                    pool[start:stop, :],
                    metadata[offset : offset + size],
                    compact_lens[start:stop],
                    topk[start:stop, :],
                    count,
                    key_rows,
                    prepare_candidates,
                )
    return topk


@pl.jit.inline(auto_scope=False)
def prefill_c1a_reindex(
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
    index_wq_b: pl.Tensor,
    index_wq_b_scale: pl.Tensor,
    index_weights_proj: pl.Tensor,
    compressed_cos: pl.Tensor,
    compressed_sin: pl.Tensor,
    history_slots: pl.Tensor,
    kv_work: pl.Tensor,
    merged_work: pl.Tensor,
    q_window_indices: pl.Tensor,
    q_positions: pl.Tensor,
    index_ks: pl.Tensor,
    index_ke: pl.Tensor,
    index_klen: pl.Tensor,
    pool_block_ids: pl.Tensor,
    window_slots: pl.Tensor,
    kv_restore_indices: pl.Tensor,
    window_cache: pl.Tensor,
    c1a_keys: pl.Tensor,
    c1a_key_scales_sparse: pl.Tensor,
    sparse_metadata: pl.Tensor,
    compact_lens: pl.Tensor,
    prepare_candidates: pl.Scalar[pl.INT32],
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
    topk_indices: pl.Tensor,
    local_tokens: pl.Scalar[pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
    rank: pl.Scalar[pl.INT32],
    attn_epoch: pl.Scalar[pl.INT32],
):
    """Refresh selection from the retained candidate pool without touching resident main KV."""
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

    if local_tokens > 0:
        with pl.scope():
            _reindex(
                qb_payload,
                qb_scales,
                q_hidden,
                q_positions,
                index_wq_b,
                index_wq_b_scale,
                index_weights_proj,
                compressed_cos,
                compressed_sin,
                index_ks,
                index_ke,
                index_klen,
                pool_block_ids,
                c1a_keys,
                c1a_key_scales_sparse,
                sparse_metadata,
                compact_lens,
                prepare_candidates,
                topk_indices,
                local_tokens,
            )
        main_offset = pl.tensor.dim(history_slots, 0) + num_tokens
        merge_prefill_indices(merged_work, q_window_indices, topk_indices, main_offset, local_tokens)
    pad_index_rows(topk_indices, local_tokens, INDEX_TOPK)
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
def l2_prefill_c1a_reindex(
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
    index_wq_b: pl.Tensor[[1280, 4096], pl.FP8E4M3FN],
    index_wq_b_scale: pl.Tensor[[40, 4096], pl.FP8E8M0],
    index_weights_proj: pl.Tensor[[D, 32], pl.BF16, pl.NZ],
    compressed_cos: pl.Tensor[[LIMIT, 32], pl.FP32],
    compressed_sin: pl.Tensor[[LIMIT, 32], pl.FP32],
    history_slots: pl.Tensor[[HISTORY], pl.INT32],
    q_window_indices: pl.Tensor[[R, 128], pl.INT32],
    q_positions: pl.Tensor[[R], pl.INT32],
    index_ks: pl.Tensor[[R], pl.INT32],
    index_ke: pl.Tensor[[R], pl.INT32],
    index_klen: pl.Tensor[[R], pl.INT32],
    window_slots: pl.Tensor[[TOKENS], pl.INT64],
    kv_restore_indices: pl.Tensor[[TOKENS], pl.INT32],
    c1a_keys: pl.Tensor[[MAIN, 64], pl.UINT8],
    c1a_key_scales_sparse: pl.Tensor[[MAIN, 4], pl.UINT8],
    num_tokens: pl.Tensor[[1], pl.INT32],
    local_tokens: pl.Tensor[[1], pl.INT32],
    pool_block_ids: pl.Tensor[[R, 2048], pl.INT32],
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
    topk_indices: pl.Out[pl.Tensor[[R, 512], pl.INT32]],
    rank: pl.Scalar[pl.INT32],
):
    active = pl.read(num_tokens, [0])
    local = pl.read(local_tokens, [0])
    calendar = pl.cast(active, pl.INT64) * 65537 + local
    pl.system.set_outer_calendar_hash(calendar * P + rank)
    merged_work = pl.create_tensor([R, 640], dtype=pl.INT32)
    sparse_metadata, compact_lens = allocate_reindex_metadata(local)
    prefill_c1a_reindex(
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
        index_wq_b,
        index_wq_b_scale,
        index_weights_proj,
        compressed_cos,
        compressed_sin,
        history_slots,
        kv_work,
        merged_work,
        q_window_indices,
        q_positions,
        index_ks,
        index_ke,
        index_klen,
        pool_block_ids,
        window_slots,
        kv_restore_indices,
        window_cache,
        c1a_keys,
        c1a_key_scales_sparse,
        sparse_metadata,
        compact_lens,
        1,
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
        topk_indices,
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
    return window_cache, kv_work, output, topk_indices


@pl.jit.host
def l3_prefill_c1a_reindex(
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
    index_wq_b: pl.Array[P, pl.Tensor[[1280, 4096], pl.FP8E4M3FN]],
    index_wq_b_scale: pl.Array[P, pl.Tensor[[40, 4096], pl.FP8E8M0]],
    index_weights_proj: pl.Array[P, pl.Tensor[[D, 32], pl.BF16, pl.NZ]],
    compressed_cos: pl.Array[P, pl.Tensor[[LIMIT, 32], pl.FP32]],
    compressed_sin: pl.Array[P, pl.Tensor[[LIMIT, 32], pl.FP32]],
    history_slots: pl.Array[P, pl.Tensor[[HISTORY], pl.INT32]],
    q_window_indices: pl.Array[P, pl.Tensor[[R, 128], pl.INT32]],
    q_positions: pl.Array[P, pl.Tensor[[R], pl.INT32]],
    index_ks: pl.Array[P, pl.Tensor[[R], pl.INT32]],
    index_ke: pl.Array[P, pl.Tensor[[R], pl.INT32]],
    index_klen: pl.Array[P, pl.Tensor[[R], pl.INT32]],
    window_slots: pl.Array[P, pl.Tensor[[TOKENS], pl.INT64]],
    kv_restore_indices: pl.Array[P, pl.Tensor[[TOKENS], pl.INT32]],
    c1a_keys: pl.Array[P, pl.Tensor[[MAIN, 64], pl.UINT8]],
    c1a_key_scales_sparse: pl.Array[P, pl.Tensor[[MAIN, 4], pl.UINT8]],
    num_tokens: pl.Array[P, pl.Tensor[[1], pl.INT32]],
    local_tokens: pl.Array[P, pl.Tensor[[1], pl.INT32]],
    pool_block_ids: pl.Array[P, pl.Tensor[[R, 2048], pl.INT32]],
    window_cache: pl.InOut[pl.Array[P, pl.Tensor[[W_PAGES, 128, 1, 544], pl.UINT8]]],
    kv_work: pl.InOut[pl.Array[P, pl.Tensor[[WORK_ROWS, 512], pl.BF16]]],
    output: pl.Out[pl.Array[P, pl.Tensor[[R, D], pl.BF16]]],
    topk_indices: pl.Out[pl.Array[P, pl.Tensor[[R, 512], pl.INT32]]],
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
        l2_prefill_c1a_reindex(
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
            index_wq_b[rank],
            index_wq_b_scale[rank],
            index_weights_proj[rank],
            compressed_cos[rank],
            compressed_sin[rank],
            history_slots[rank],
            q_window_indices[rank],
            q_positions[rank],
            index_ks[rank],
            index_ke[rank],
            index_klen[rank],
            window_slots[rank],
            kv_restore_indices[rank],
            c1a_keys[rank],
            c1a_key_scales_sparse[rank],
            num_tokens[rank],
            local_tokens[rank],
            pool_block_ids[rank],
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
            topk_indices[rank],
            rank,
            device=rank,
        )


def c1a_reindex_workspace(local, count, active, keys):
    tile = min(active, REINDEX_TILE)
    metadata = (
        active * (POOL * 4 + POOL // 64 * 48 + 16) + ((active + REINDEX_TILE - 1) // REINDEX_TILE) * 2048
    )
    return attention_peak_bytes(local, count, keys) + metadata + active * 8192 + tile * (POOL * 20 + 4096)


def prefill_c1a_reindex_ring_heap(specs, args):
    return prefill_ring_heap(c1a_reindex_workspace(R, C, R, MAIN))


if __name__ == "__main__":
    run_attention(
        l3_prefill_c1a_reindex,
        build_c1a_specs,
        partial(golden_c1a_prefill, mode="reindex"),
        prefill_c1a_reindex_ring_heap,
        mode="reindex",
    )
