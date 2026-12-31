# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""C1A reindex prefill."""


import pypto.language as pl
import pypto.language.distributed as pld

from config import (
    CACHE_ROWS_DYN, HIST_DYN, MAIN_DYN, INDEX_CACHE_GROUP,
    FLASH as M, RANKS_DYN, LOCAL_T_DYN, T_DYN, ORI_BLOCKS_DYN,
    B_DYN, TABLE_DYN, INDEX_BLOCKS_DYN,
    INDEX_POOL_BLOCKS_DYN, CP_SIZE, PREFILL_ATTN_RANKS, PREFILL_MAX_TOKENS, WINDOW_CACHE_BYTES, CMP_BLOCKS_DYN, COMPRESSED_CACHE_BYTES,
)
from prefill_indexer import (
    allocate_prefill_index_q,
    load_prefill_kv_native, map_short_prefill, pack_prefill_index_q, prefill_sparse_metadata_bytes,
    project_prefill_index_q, score_prefill_sparse_native,
)
from flashmla import merge_prefill_indices, prefill_mla
from input_pack import prefill_validation_bucket, standalone_window_writers
from rope_tables import rope_row_ids
from qkv_proj_rope import (
    KERNELS, NATIVE_CORES, PREFILL_QB_SHORT_M_TILE, prefill_projection_source,
    qa_kv_proj, prefill_q_norm, qb_proj, use_short_qb_tile,
    PREFILL_QKV_M_TILE, prefill_cp_window_kv, prefill_window_kv, prepare_prefill_main,
)
from quant import MX_GROUP
from o_proj import o_proj, retire_prefill_signals
from hc import golden_prefill_attention_hc, mega_mhc, zero_bf16_padding
from utils import (
    PrefillAttentionInputs, PrefillIndexWorkspace, heap_align, prefill_attention_peak, prefill_index_query_buffers,
    prefill_indexed_bytes,
)


# model config
LOCAL_H = M.num_attention_heads
LOCAL_O_GROUPS = M.o_groups
LOCAL_O_WIDTH = M.o_groups * M.o_lora_rank

D = M.hidden_size
HEAD_DIM = M.head_dim
ROPE_DIM = M.qk_rope_head_dim
Q_LORA = M.q_lora_rank
O_LORA = M.o_lora_rank
O_GROUP_IN = M.num_attention_heads * M.head_dim // M.o_groups
HC_MULT = M.hc_mult
HC_DIM = M.hc_dim
MIX_HC = M.mix_hc
INDEX_H = M.index_n_heads
INDEX_DIM = M.index_head_dim
INDEX_TOPK = M.index_topk
Q_WIDTH = LOCAL_H * HEAD_DIM


# tiling
INDEX_POOL_BLOCKS = M.candidate_topk_blocks
Q_TILE = 1024
SINGLE_Q_LIMIT = Q_TILE + 128


@pl.jit.inline(auto_scope=False)
def reindex_query_tile(rows: pl.Scalar[pl.INT32]):
    """Fold a final partial M128 into a single CP1 launch. Longer inputs retain aligned 1024-row starts."""
    tile = pl.const(Q_TILE, pl.INT32)
    if CP_SIZE == 1 and rows <= SINGLE_Q_LIMIT:
        tile = pl.const(SINGLE_Q_LIMIT, pl.INT32)
    return tile


@pl.jit.inline(auto_scope=False)
def allocate_reindex_metadata(num_tokens: pl.Scalar[pl.INT32]):
    """Reserve one schedule per active chunk and only the rows needed by the last chunk."""
    rows = pl.max(1, num_tokens)
    tile = reindex_query_tile(rows)
    full_chunks = (rows - 1) // tile
    tail_rows = rows - full_chunks * tile
    # Multiple schedules only occur with the regular tile.
    stride = prefill_sparse_metadata_bytes(Q_TILE, INDEX_POOL_BLOCKS)
    tail_bytes = prefill_sparse_metadata_bytes(tail_rows, INDEX_POOL_BLOCKS)
    metadata = pl.create_tensor([full_chunks * stride + tail_bytes], dtype=pl.UINT8)
    compact_lens = pl.create_tensor([rows], dtype=pl.INT32)
    return metadata, compact_lens


@pl.jit.extern(core_type="aic", source=prefill_projection_source("prefill_reindex_qb.cpp"), include_dirs=(KERNELS,))
def _reindex_qb_proj(
    payload: pl.Tensor, scales: pl.Tensor,
    wq_b: pl.Tensor, wq_b_scale: pl.Tensor, w_index_q: pl.Tensor, w_index_q_scale: pl.Tensor,
    q: pl.Out[pl.Tensor], index_q: pl.Out[pl.Tensor], active: pl.Scalar[pl.INT32],
) -> None:
    ...


@pl.jit.inline(auto_scope=False)
def project_reindex_q_and_select_topk(
    projected: pl.Tensor,
    wq_norm: pl.Tensor,
    wq_b: pl.Tensor,
    wq_b_scale: pl.Tensor,
    chunk_hidden: pl.Tensor,
    chunk_rope_cos: pl.Tensor,
    chunk_rope_sin: pl.Tensor,
    w_index_q: pl.Tensor,
    w_index_q_scale: pl.Tensor,
    w_index_score: pl.Tensor,
    index_kv: pl.Tensor,
    index_kv_sf: pl.Tensor,
    index_ks: pl.Tensor,
    index_ke: pl.Tensor,
    index_klen: pl.Tensor,
    chunk_pool_block_ids: pl.Tensor,
    chunk_topk_indices: pl.Tensor,
    sparse_metadata: pl.Tensor,
    compact_lens: pl.Tensor,
    prepare_candidates: pl.Scalar[pl.INT32],
    start: pl.Scalar[pl.INDEX],
    active: pl.Scalar[pl.INT32],
    positions: pl.Tensor,
):
    """Return the main Q for MLA and write TopK indices for one reindex chunk.

    The candidate source layer supplies request-relative block ids. DeepInfer anchors them with
    ``floor(ks / 8)`` for the sparse schedule, scores the compact KV, and restores ``block * 8 + c % 8 + ks``.
    """
    q_rows = (active + 255) // 256 * 256
    q = pl.create_tensor([q_rows, Q_WIDTH], dtype=pl.BF16)
    _latent, qb_payload, qb_scales = prefill_q_norm(projected, wq_norm, start, active, write_latent=False)
    index_total_k = pl.tensor.dim(index_kv, 0)
    short_rows = use_short_qb_tile(active)
    joint = index_total_k > INDEX_TOPK and short_rows
    if not joint:
        qb_proj(
            qb_payload, wq_b, qb_scales, wq_b_scale, q, active, pl.tensor.dim(wq_b, 1), 0,
            128, 256, 128, 32, pl.system.task_invalid(),
        )
    # The gathered length bounds every row, including packed requests with nonzero ks.
    if index_total_k <= INDEX_TOPK:
        with pl.spmd(pl.min(active, pl.system.available_aiv_count()), name_hint="prefill_map_short"):
            _short_output = map_short_prefill(
                index_klen, chunk_pool_block_ids, index_ks, chunk_topk_indices, active,
            )
    else:
        index_query_scale = pl.create_tensor([active * INDEX_H, 4], dtype=pl.FP8E8M0)
        index_projected = allocate_prefill_index_q(active)
        if joint:
            workers = pl.min(32, pl.system.available_cluster_count())
            with pl.spmd(workers, name_hint="reindex_qb_proj"):
                _reindex_qb_proj(
                    qb_payload, qb_scales, wq_b, wq_b_scale, w_index_q, w_index_q_scale,
                    q, index_projected, active,
                )
        else:
            project_prefill_index_q(qb_payload, qb_scales, w_index_q, w_index_q_scale, index_projected, active)
        index_query, index_weights = pack_prefill_index_q(
            index_projected, chunk_hidden, chunk_rope_cos, chunk_rope_sin, w_index_score, index_query_scale,
            active, positions,
        )
        stride = prefill_sparse_metadata_bytes(Q_TILE, INDEX_POOL_BLOCKS)
        offset = start // Q_TILE * stride
        size = prefill_sparse_metadata_bytes(active, INDEX_POOL_BLOCKS)
        metadata = sparse_metadata[offset:offset + size]
        score_prefill_sparse_native(
            index_query, index_query_scale, index_weights, index_kv, index_kv_sf,
            index_ks, index_ke, index_klen, chunk_pool_block_ids, metadata, compact_lens[start:start + active],
            chunk_topk_indices, active, index_total_k, prepare_candidates,
        )
    return q


@pl.jit.inline(auto_scope=False)
def prefill_c1a_reindex(
    # Q projection weights.
    wq_a: pl.Tensor[[D, Q_LORA], pl.FP8E4M3FN],
    wq_a_scale: pl.Tensor[[D // 32, Q_LORA], pl.FP8E8M0, pl.MX_B_NN],
    wq_norm: pl.Tensor[[Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN],
    wq_b_scale: pl.Tensor[[Q_LORA // 32, LOCAL_H * HEAD_DIM], pl.FP8E8M0, pl.MX_B_NN],
    # KV projection weights and attention sink.
    wkv: pl.Tensor[[D, HEAD_DIM], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[D // 32, HEAD_DIM], pl.FP8E8M0, pl.MX_B_NN],
    wkv_norm: pl.Tensor[[HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[LOCAL_H], pl.FP32],
    # Output projection weights.
    wo_a: pl.Tensor[[LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], pl.INT16],
    wo_b: pl.Tensor[[D, LOCAL_O_WIDTH], pl.FP8E4M3FN],
    wo_b_scale: pl.Tensor[[LOCAL_O_WIDTH // 64, D], pl.INT16],
    # Index query and score weights.
    w_index_q: pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN, pl.NZ],
    w_index_q_scale: pl.Tensor[[Q_LORA // 32, INDEX_H * INDEX_DIM], pl.FP8E8M0, pl.MX_B_NN],
    w_index_score: pl.Tensor,
    history_slots: pl.Tensor[[HIST_DYN], pl.INT32],
    kv_work: pl.Tensor,
    merged_work: pl.Tensor,
    q_window_indices: pl.Tensor[[T_DYN, 128], pl.INT32],
    index_ks: pl.Tensor[[T_DYN], pl.INT32],
    index_ke: pl.Tensor[[T_DYN], pl.INT32],
    index_klen: pl.Tensor[[T_DYN], pl.INT32],
    q_pool_block_ids: pl.Tensor[[T_DYN, INDEX_POOL_BLOCKS_DYN], pl.INT32],
    # Global KV metadata and cache.
    kv_rope_cos: pl.Tensor,
    kv_rope_sin: pl.Tensor,
    kv_write_slots: pl.Tensor[[T_DYN], pl.INT32],
    kv_token_count: pl.Scalar[pl.INT32],
    window_cache: pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8],
    # Gathered keys and per-chunk sparse schedules shared by the C1A layers.
    index_kv: pl.Tensor,
    index_kv_sf: pl.Tensor,
    sparse_metadata: pl.Tensor,
    compact_lens: pl.Tensor,
    prepare_candidates: pl.Scalar[pl.INT32],
    # Outputs.
    kv_hidden: pl.Tensor[[T_DYN, D], pl.BF16],
    output: pl.Tensor[[T_DYN, D], pl.BF16],
    q_topk_indices: pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32],
    mhc_payload: pl.Tensor,
    mhc_scales: pl.Tensor,
    pad_outputs: pl.constexpr,
    positions: pl.Tensor,
):
    """Recompute top-k indices from the cached C1A candidate pool."""
    if pad_outputs:
        zero_bf16_padding(kv_hidden, kv_token_count)
    if kv_token_count > 0:
        padded_rows = (pl.tensor.dim(kv_hidden, 0) + 255) // 256 * 256
        projected = pl.create_tensor([padded_rows, Q_LORA + HEAD_DIM], dtype=pl.BF16)
        qa_kv_proj(
            mhc_payload, mhc_scales, wq_a, wq_a_scale, wkv, wkv_scale,
            projected, kv_token_count, NATIVE_CORES,
        )
        history_rows = pl.tensor.dim(history_slots, 0)
        _window = prefill_window_kv(
            window_cache, history_slots, history_rows, projected, wkv_norm,
            kv_rope_cos, kv_rope_sin, kv_write_slots, kv_token_count, kv_work, Q_LORA, pl.cast(pl.system.available_aiv_count(), pl.INDEX),
            rope_positions=positions,
        )
        main_offset = history_rows + kv_token_count

        tile = reindex_query_tile(kv_token_count)
        for start in pl.range(0, kv_token_count, tile):
            active = pl.min(tile, kv_token_count - start)
            end = start + active
            chunk_cos = kv_rope_cos
            chunk_sin = kv_rope_sin
            chunk_positions = positions[start:start + active]
            chunk_topk = q_topk_indices[start:end, :]
            q = project_reindex_q_and_select_topk(
                projected, wq_norm, wq_b, wq_b_scale, kv_hidden[start:end, :], chunk_cos, chunk_sin,
                w_index_q, w_index_q_scale, w_index_score, index_kv, index_kv_sf,
                index_ks[start:end], index_ke[start:end], index_klen[start:end],
                q_pool_block_ids[start:end, :], chunk_topk,
                sparse_metadata, compact_lens, prepare_candidates, start, active,
                positions=chunk_positions,
            )
            indices = merged_work[start:end, :]
            _merged = merge_prefill_indices(indices, q_window_indices[start:end, :], chunk_topk, main_offset, active)
            payload = pl.create_tensor([pl.max(1, active), Q_WIDTH], dtype=pl.FP8E4M3FN)
            scale_rows = pl.max(16, (active + 15) // 16 * 16)
            scales = pl.create_tensor([Q_WIDTH // (2 * MX_GROUP), scale_rows], dtype=pl.INT16)
            prefill_mla(
                q, indices, kv_work, attn_sink,
                chunk_cos, chunk_sin, chunk_positions, payload, scales, active,
            )
            _output, _projection_done = o_proj(
                payload, scales, wo_a, wo_a_scale, wo_b, wo_b_scale,
                output[start:end, :], active, prefill=True,
            )

    capacity = pl.tensor.dim(output, 0)
    if pad_outputs and kv_token_count < capacity:
        padding_workers = pl.min(capacity - kv_token_count, pl.system.available_aiv_count())
        with pl.spmd(padding_workers, name_hint="prefill_c1a_reindex_zero_padding"):
            worker = pl.tile.get_block_idx()
            for row in pl.range(kv_token_count + worker, capacity, padding_workers):
                output[row:row + 1, :] = pl.full([1, D], dtype=pl.BF16, value=0.0)
                q_topk_indices[row:row + 1, :] = pl.full([1, INDEX_TOPK], dtype=pl.INT32, value=-1)
    return output


@pl.jit
def l2_prefill_c1a_reindex(
    # HC input and weights.
    previous: pl.Tensor[[T_DYN, D], pl.BF16],
    residual: pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16],
    prev_post_mix: pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32],
    prev_residual_mix: pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32],
    pre_mix: pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32],
    hc_attn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[3], pl.FP32],
    hc_attn_base: pl.Tensor[[MIX_HC], pl.FP32],
    w_attn_norm: pl.Tensor[[D], pl.BF16],
    # Q projection weights.
    wq_a: pl.Tensor[[D, Q_LORA], pl.FP8E4M3FN],
    wq_a_scale: pl.Tensor[[D // 32, Q_LORA], pl.FP8E8M0, pl.MX_B_NN],
    wq_norm: pl.Tensor[[Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN],
    wq_b_scale: pl.Tensor[[Q_LORA // 32, LOCAL_H * HEAD_DIM], pl.FP8E8M0, pl.MX_B_NN],
    # KV projection weights and attention sink.
    wkv: pl.Tensor[[D, HEAD_DIM], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[D // 32, HEAD_DIM], pl.FP8E8M0, pl.MX_B_NN],
    wkv_norm: pl.Tensor[[HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[LOCAL_H], pl.FP32],
    # Output projection weights.
    wo_a: pl.Tensor[[LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], pl.INT16],
    wo_b: pl.Tensor[[D, LOCAL_O_WIDTH], pl.FP8E4M3FN],
    wo_b_scale: pl.Tensor[[LOCAL_O_WIDTH // 64, D], pl.INT16],
    # Index query and score weights.
    w_index_q: pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN, pl.NZ],
    w_index_q_scale: pl.Tensor[[Q_LORA // 32, INDEX_H * INDEX_DIM], pl.FP8E8M0, pl.MX_B_NN],
    w_index_score: pl.Tensor[[D, INDEX_H], pl.BF16, pl.NZ],
    history_slots: pl.Tensor[[HIST_DYN], pl.INT32],
    main_slots: pl.Tensor[[MAIN_DYN], pl.INT32],
    q_window_indices: pl.Tensor[[T_DYN, 128], pl.INT32],
    q_request_ids: pl.Tensor[[T_DYN], pl.INT32],
    index_ks: pl.Tensor[[T_DYN], pl.INT32],
    index_ke: pl.Tensor[[T_DYN], pl.INT32],
    index_klen: pl.Tensor[[T_DYN], pl.INT32],
    q_pool_block_ids: pl.Tensor[[T_DYN, INDEX_POOL_BLOCKS_DYN], pl.INT32],
    # Global KV metadata and cache.
    kv_rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    kv_rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    kv_write_slots: pl.Tensor[[T_DYN], pl.INT64],
    kv_token_count: pl.Tensor[[1], pl.INT32],
    # Compressed and index caches.
    compressed_cache: pl.Tensor[[CMP_BLOCKS_DYN, CACHE_ROWS_DYN, 1, COMPRESSED_CACHE_BYTES], pl.UINT8],
    index_cache: pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // 2], pl.UINT8],
    index_cache_scale: pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.FP8E8M0],
    index_block_table: pl.Tensor[[B_DYN, TABLE_DYN], pl.INT32],
    window_cache: pl.InOut[pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    # Outputs.
    kv_hidden: pl.Out[pl.Tensor[[T_DYN, D], pl.BF16]],
    output: pl.Out[pl.Tensor[[T_DYN, D], pl.BF16]],
    next_residual: pl.Out[pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16]],
    next_post_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]],
    next_residual_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32]],
    next_pre_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]],
    q_topk_indices: pl.Out[pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32]],
):
    previous.bind_dynamic(0, T_DYN)
    q_pool_block_ids.bind_dynamic(1, INDEX_POOL_BLOCKS_DYN)
    window_cache.bind_dynamic(0, ORI_BLOCKS_DYN)
    compressed_cache.bind_dynamic(0, CMP_BLOCKS_DYN)
    compressed_cache.bind_dynamic(1, CACHE_ROWS_DYN)
    index_cache.bind_dynamic(0, INDEX_BLOCKS_DYN)
    index_cache.bind_dynamic(1, CACHE_ROWS_DYN)
    index_cache_scale.bind_dynamic(1, CACHE_ROWS_DYN)
    index_block_table.bind_dynamic(0, B_DYN)
    index_block_table.bind_dynamic(1, TABLE_DYN)
    kv_tokenactive = pl.read(kv_token_count, [0])
    kv_work = pl.create_tensor([pl.tensor.dim(history_slots, 0) + pl.tensor.dim(kv_hidden, 0) + pl.tensor.dim(main_slots, 0), HEAD_DIM], dtype=pl.BF16)
    merged_work = pl.create_tensor([pl.tensor.dim(q_window_indices, 0), 640], dtype=pl.INT32)
    mhc_rows = pl.tensor.dim(previous, 0)
    bucket = prefill_validation_bucket(mhc_rows, kv_tokenactive, kv_tokenactive, history_slots, main_slots)
    bucket = bucket * 1315423911 + pl.cast(pl.tensor.dim(index_block_table, 1), pl.UINT64)
    bucket = bucket * 1315423911 + pl.cast(pl.tensor.dim(q_pool_block_ids, 1), pl.UINT64)
    pl.system.set_outer_calendar_hash(bucket)
    mhc_padded = (mhc_rows + PREFILL_QKV_M_TILE - 1) // PREFILL_QKV_M_TILE * PREFILL_QKV_M_TILE
    mhc_payload = pl.create_tensor([mhc_padded, D], dtype=pl.FP8E4M3FN)
    mhc_scales = pl.create_tensor([D // 64, mhc_padded], dtype=pl.INT16)
    mega_mhc(
        previous, residual, pre_mix, prev_post_mix, prev_residual_mix,
        hc_attn_fn, hc_attn_scale, hc_attn_base, w_attn_norm,
        next_residual, next_pre_mix, next_post_mix, next_residual_mix, kv_hidden,
        mhc_payload, mhc_scales,
    )
    main_offset = pl.tensor.dim(history_slots, 0) + kv_tokenactive
    if kv_tokenactive > 0:
        _main = prepare_prefill_main(compressed_cache, main_slots, pl.tensor.dim(main_slots, 0), kv_work, main_offset)
    positions = rope_row_ids(pl.tensor.dim(kv_rope_cos, 0))
    index_kv, index_kv_sf = load_prefill_kv_native(
        main_slots, index_cache, pl.tensor.dim(main_slots, 0), sparse=True, index_scales=index_cache_scale,
    )
    sparse_metadata, compact_lens = allocate_reindex_metadata(kv_tokenactive)
    writers = standalone_window_writers(kv_write_slots, kv_tokenactive, window_cache)
    prefill_c1a_reindex(
        wq_a, wq_a_scale, wq_norm, wq_b, wq_b_scale,
        wkv, wkv_scale, wkv_norm, attn_sink,
        wo_a, wo_a_scale, wo_b, wo_b_scale,
        w_index_q, w_index_q_scale, w_index_score,
        history_slots, kv_work, merged_work, q_window_indices,
        index_ks, index_ke, index_klen,
        q_pool_block_ids,
        kv_rope_cos, kv_rope_sin, writers, kv_tokenactive,
        window_cache,
        index_kv, index_kv_sf, sparse_metadata, compact_lens, pl.const(1, pl.INT32),
        kv_hidden,
        output,
        q_topk_indices,
        mhc_payload=mhc_payload, mhc_scales=mhc_scales,
        pad_outputs=True,
        positions=positions,
    )


@pl.jit.host
def l3_prefill_c1a_reindex(
    # HC input and weights.
    previous: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN, D], pl.BF16]],
    residual: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16]],
    prev_post_mix: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]],
    prev_residual_mix: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32]],
    pre_mix: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]],
    hc_attn_fn: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[MIX_HC, HC_DIM], pl.FP32]],
    hc_attn_scale: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[3], pl.FP32]],
    hc_attn_base: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[MIX_HC], pl.FP32]],
    w_attn_norm: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[D], pl.BF16]],
    # Q projection weights.
    wq_a: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[D, Q_LORA], pl.FP8E4M3FN]],
    wq_a_scale: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[D // 32, Q_LORA], pl.FP8E8M0]],
    wq_norm: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[Q_LORA], pl.BF16]],
    wq_b: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN]],
    wq_b_scale: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[Q_LORA // 32, LOCAL_H * HEAD_DIM], pl.FP8E8M0]],
    # KV projection weights and attention sink.
    wkv: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[D, HEAD_DIM], pl.FP8E4M3FN]],
    wkv_scale: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[D // 32, HEAD_DIM], pl.FP8E8M0]],
    wkv_norm: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[HEAD_DIM], pl.BF16]],
    attn_sink: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[LOCAL_H], pl.FP32]],
    # Output projection weights.
    wo_a: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.FP8E4M3FN]],
    wo_a_scale: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], pl.INT16]],
    wo_b: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[D, LOCAL_O_WIDTH], pl.FP8E4M3FN]],
    wo_b_scale: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[LOCAL_O_WIDTH // 64, D], pl.INT16]],
    # Index query and score weights.
    w_index_q: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN]],
    w_index_q_scale: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[Q_LORA // 32, INDEX_H * INDEX_DIM], pl.FP8E8M0]],
    w_index_score: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[D, INDEX_H], pl.BF16]],
    history_slots: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[HIST_DYN], pl.INT32]],
    main_slots: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[MAIN_DYN], pl.INT32]],
    q_window_indices: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN, 128], pl.INT32]],
    q_request_ids: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN], pl.INT32]],
    index_ks: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN], pl.INT32]],
    index_ke: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN], pl.INT32]],
    index_klen: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN], pl.INT32]],
    q_pool_block_ids: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN, INDEX_POOL_BLOCKS_DYN], pl.INT32]],
    # Global KV metadata and cache.
    kv_rope_cos: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32]],
    kv_rope_sin: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32]],
    kv_write_slots: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN], pl.INT64]],
    kv_token_count: pl.Tensor[[RANKS_DYN, 1], pl.INT32],
    # Compressed and index caches.
    compressed_cache: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[CMP_BLOCKS_DYN, CACHE_ROWS_DYN, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]],
    index_cache: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // 2], pl.UINT8]],
    index_cache_scale: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.FP8E8M0]],
    index_block_table: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[B_DYN, TABLE_DYN], pl.INT32]],
    window_cache: pl.InOut[pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8]]],
    # Outputs.
    kv_hidden: pl.Out[pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN, D], pl.BF16]]],
    output: pl.Out[pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN, D], pl.BF16]]],
    next_residual: pl.Out[pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16]]],
    next_post_mix: pl.Out[pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]]],
    next_residual_mix: pl.Out[pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32]]],
    next_pre_mix: pl.Out[pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]]],
    q_topk_indices: pl.Out[pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32]]],
):
    for rank in pl.range(pld.world_size()):
        rank_wq_a_scale: pl.Tensor[[D // 32, Q_LORA], pl.FP8E8M0, pl.MX_B_NN] = wq_a_scale[rank]
        rank_wq_b_scale: pl.Tensor[[Q_LORA // 32, LOCAL_H * HEAD_DIM], pl.FP8E8M0, pl.MX_B_NN] = wq_b_scale[rank]
        rank_wkv_scale: pl.Tensor[[D // 32, HEAD_DIM], pl.FP8E8M0, pl.MX_B_NN] = wkv_scale[rank]
        rank_w_index_q: pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN, pl.NZ] = w_index_q[rank]
        rank_w_index_q_scale: pl.Tensor[[Q_LORA // 32, INDEX_H * INDEX_DIM], pl.FP8E8M0, pl.MX_B_NN] = w_index_q_scale[rank]
        rank_w_index_score: pl.Tensor[[D, INDEX_H], pl.BF16, pl.NZ] = w_index_score[rank]
        l2_prefill_c1a_reindex(
            previous[rank], residual[rank], prev_post_mix[rank], prev_residual_mix[rank], pre_mix[rank],
            hc_attn_fn[rank], hc_attn_scale[rank], hc_attn_base[rank], w_attn_norm[rank],
            wq_a[rank], rank_wq_a_scale, wq_norm[rank], wq_b[rank], rank_wq_b_scale,
            wkv[rank], rank_wkv_scale, wkv_norm[rank], attn_sink[rank],
            wo_a[rank], wo_a_scale[rank], wo_b[rank], wo_b_scale[rank],
            rank_w_index_q, rank_w_index_q_scale, rank_w_index_score,
            history_slots[rank], main_slots[rank], q_window_indices[rank],
            q_request_ids[rank], index_ks[rank], index_ke[rank], index_klen[rank],
            q_pool_block_ids[rank],
            kv_rope_cos[rank], kv_rope_sin[rank], kv_write_slots[rank], kv_token_count[rank],
            compressed_cache[rank],
            index_cache[rank], index_cache_scale[rank],
            index_block_table[rank],
            window_cache[rank],
            kv_hidden[rank],
            output[rank], next_residual[rank], next_post_mix[rank], next_residual_mix[rank], next_pre_mix[rank],
            q_topk_indices[rank],
            device=rank,
        )


@pl.jit.inline(auto_scope=False)
def prefill_c1a_reindex_cp(
    q_hidden: pl.Tensor[[LOCAL_T_DYN, D], pl.BF16],
    # Q projection weights.
    wq_a: pl.Tensor[[D, Q_LORA], pl.FP8E4M3FN],
    wq_a_scale: pl.Tensor[[D // 32, Q_LORA], pl.FP8E8M0, pl.MX_B_NN],
    wq_norm: pl.Tensor[[Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN],
    wq_b_scale: pl.Tensor[[Q_LORA // 32, LOCAL_H * HEAD_DIM], pl.FP8E8M0, pl.MX_B_NN],
    # KV projection weights and attention sink.
    wkv: pl.Tensor[[D, HEAD_DIM], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[D // 32, HEAD_DIM], pl.FP8E8M0, pl.MX_B_NN],
    wkv_norm: pl.Tensor[[HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[LOCAL_H], pl.FP32],
    # Output projection weights.
    wo_a: pl.Tensor[[LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], pl.INT16],
    wo_b: pl.Tensor[[D, LOCAL_O_WIDTH], pl.FP8E4M3FN],
    wo_b_scale: pl.Tensor[[LOCAL_O_WIDTH // 64, D], pl.INT16],
    # Index query and score weights.
    w_index_q: pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN, pl.NZ],
    w_index_q_scale: pl.Tensor[[Q_LORA // 32, INDEX_H * INDEX_DIM], pl.FP8E8M0, pl.MX_B_NN],
    w_index_score: pl.Tensor,
    # Local Q metadata.
    q_rope_cos: pl.Tensor,
    q_rope_sin: pl.Tensor,
    history_slots: pl.Tensor[[HIST_DYN], pl.INT32],
    kv_work: pl.Tensor,
    merged_work: pl.Tensor,
    q_window_indices: pl.Tensor[[LOCAL_T_DYN, 128], pl.INT32],
    index_ks: pl.Tensor[[LOCAL_T_DYN], pl.INT32],
    index_ke: pl.Tensor[[LOCAL_T_DYN], pl.INT32],
    index_klen: pl.Tensor[[LOCAL_T_DYN], pl.INT32],
    q_pool_block_ids: pl.Tensor[[LOCAL_T_DYN, INDEX_POOL_BLOCKS_DYN], pl.INT32],
    q_token_count: pl.Scalar[pl.INT32],
    # Global KV metadata and cache.
    kv_rope_cos: pl.Tensor,
    kv_rope_sin: pl.Tensor,
    kv_write_slots: pl.Tensor[[T_DYN], pl.INT64],
    kv_token_count: pl.Scalar[pl.INT32],
    window_cache: pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8],
    # Gathered keys and per-chunk sparse schedules shared by the C1A layers.
    index_kv: pl.Tensor,
    index_kv_sf: pl.Tensor,
    sparse_metadata: pl.Tensor,
    compact_lens: pl.Tensor,
    prepare_candidates: pl.Scalar[pl.INT32],
    # CP communication and row restoration.
    cp_hidden_window: pld.DistributedTensor,
    cp_hidden_arrived: pld.DistributedTensor[[CP_SIZE, 1], pl.INT32],
    kv_restore_indices: pl.Tensor[[T_DYN], pl.INT32],
    cp_group_base: pl.Scalar[pl.INT32],
    cp_rank: pl.Scalar[pl.INT32],
    attention_epoch: pl.Scalar[pl.INT32],
    # Outputs.
    output: pl.Tensor[[LOCAL_T_DYN, D], pl.BF16],
    q_topk_indices: pl.Tensor[[LOCAL_T_DYN, INDEX_TOPK], pl.INT32],
    mhc_payload: pl.Tensor,
    mhc_scales: pl.Tensor,
    pad_outputs: pl.constexpr,
    q_positions: pl.Tensor,
):
    """Reindex local queries against the cached pool and globally restored window."""
    main_offset = pl.tensor.dim(history_slots, 0) + kv_token_count

    q_capacity = pl.tensor.dim(q_hidden, 0)
    padded_rows = (q_capacity + 255) // 256 * 256
    projected = pl.create_tensor([padded_rows, Q_LORA + HEAD_DIM], dtype=pl.BF16)
    window_ready = pl.array.create(1, pl.TASK_ID)
    # Cached pool selection can overlap the normal window gather.
    if pad_outputs:
        zero_bf16_padding(q_hidden, q_token_count)

    if q_token_count > 0:
        qa_kv_proj(
            mhc_payload, mhc_scales, wq_a, wq_a_scale, wkv, wkv_scale,
            projected, q_token_count, NATIVE_CORES,
        )
    gathered = prefill_cp_window_kv(
        projected, q_token_count, q_capacity, wkv_norm, q_rope_cos, q_rope_sin,
        kv_write_slots, kv_token_count, history_slots, window_cache, kv_work,
        cp_hidden_window, cp_hidden_arrived, kv_restore_indices, cp_group_base, cp_rank, attention_epoch,
        rope_positions=q_positions,
    )
    window_ready[0] = gathered

    if q_token_count > 0:
        for start in pl.range(0, q_token_count, Q_TILE):
            active = pl.min(Q_TILE, q_token_count - start)
            end = start + active
            chunk_cos = q_rope_cos
            chunk_sin = q_rope_sin
            chunk_positions = q_positions[start:start + active]
            chunk_topk = q_topk_indices[start:end, :]
            q = project_reindex_q_and_select_topk(
                projected, wq_norm, wq_b, wq_b_scale, q_hidden[start:end, :], chunk_cos, chunk_sin,
                w_index_q, w_index_q_scale, w_index_score, index_kv, index_kv_sf,
                index_ks[start:end], index_ke[start:end], index_klen[start:end],
                q_pool_block_ids[start:end, :], chunk_topk,
                sparse_metadata, compact_lens, prepare_candidates, start, active,
                positions=chunk_positions,
            )
            indices = merged_work[start:end, :]
            _merged = merge_prefill_indices(indices, q_window_indices[start:end, :], chunk_topk, main_offset, active)
            payload = pl.create_tensor([pl.max(1, active), Q_WIDTH], dtype=pl.FP8E4M3FN)
            scale_rows = pl.max(16, (active + 15) // 16 * 16)
            scales = pl.create_tensor([Q_WIDTH // (2 * MX_GROUP), scale_rows], dtype=pl.INT16)
            prefill_mla(
                q, indices, kv_work, attn_sink,
                chunk_cos, chunk_sin, chunk_positions, payload, scales, active,
            )
            _output, _projection_done = o_proj(
                payload, scales, wo_a, wo_a_scale, wo_b, wo_b_scale,
                output[start:end, :], active, prefill=True,
            )

    capacity = pl.tensor.dim(output, 0)
    if q_token_count < capacity and (pad_outputs or q_token_count == 0):
        # Empty shards must finish gathering before output can retire the peer signals.
        padding_workers = pl.min(capacity - q_token_count, pl.system.available_aiv_count())
        with pl.spmd(padding_workers, name_hint="prefill_c1a_reindex_zero_padding", deps=[window_ready[0]]):
            worker = pl.tile.get_block_idx()
            for row in pl.range(q_token_count + worker, capacity, padding_workers):
                output[row:row + 1, :] = pl.full([1, D], dtype=pl.BF16, value=0.0)
                q_topk_indices[row:row + 1, :] = pl.full([1, INDEX_TOPK], dtype=pl.INT32, value=-1)
    return output


@pl.jit
def l2_prefill_c1a_reindex_cp(
    # HC input and weights.
    previous: pl.Tensor[[LOCAL_T_DYN, D], pl.BF16],
    residual: pl.Tensor[[LOCAL_T_DYN, HC_MULT, D], pl.BF16],
    prev_post_mix: pl.Tensor[[LOCAL_T_DYN, HC_MULT, 1], pl.FP32],
    prev_residual_mix: pl.Tensor[[LOCAL_T_DYN, HC_MULT, HC_MULT], pl.FP32],
    pre_mix: pl.Tensor[[LOCAL_T_DYN, HC_MULT, 1], pl.FP32],
    hc_attn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[3], pl.FP32],
    hc_attn_base: pl.Tensor[[MIX_HC], pl.FP32],
    w_attn_norm: pl.Tensor[[D], pl.BF16],
    # Q projection weights.
    wq_a: pl.Tensor[[D, Q_LORA], pl.FP8E4M3FN],
    wq_a_scale: pl.Tensor[[D // 32, Q_LORA], pl.FP8E8M0, pl.MX_B_NN],
    wq_norm: pl.Tensor[[Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN],
    wq_b_scale: pl.Tensor[[Q_LORA // 32, LOCAL_H * HEAD_DIM], pl.FP8E8M0, pl.MX_B_NN],
    # KV projection weights and attention sink.
    wkv: pl.Tensor[[D, HEAD_DIM], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[D // 32, HEAD_DIM], pl.FP8E8M0, pl.MX_B_NN],
    wkv_norm: pl.Tensor[[HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[LOCAL_H], pl.FP32],
    # Output projection weights.
    wo_a: pl.Tensor[[LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], pl.INT16],
    wo_b: pl.Tensor[[D, LOCAL_O_WIDTH], pl.FP8E4M3FN],
    wo_b_scale: pl.Tensor[[LOCAL_O_WIDTH // 64, D], pl.INT16],
    # Index query and score weights.
    w_index_q: pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN, pl.NZ],
    w_index_q_scale: pl.Tensor[[Q_LORA // 32, INDEX_H * INDEX_DIM], pl.FP8E8M0, pl.MX_B_NN],
    w_index_score: pl.Tensor[[D, INDEX_H], pl.BF16, pl.NZ],
    # Local Q metadata.
    q_rope_cos: pl.Tensor[[LOCAL_T_DYN, ROPE_DIM // 2], pl.FP32],
    q_rope_sin: pl.Tensor[[LOCAL_T_DYN, ROPE_DIM // 2], pl.FP32],
    history_slots: pl.Tensor[[HIST_DYN], pl.INT32],
    main_slots: pl.Tensor[[MAIN_DYN], pl.INT32],
    q_window_indices: pl.Tensor[[LOCAL_T_DYN, 128], pl.INT32],
    q_request_ids: pl.Tensor[[LOCAL_T_DYN], pl.INT32],
    index_ks: pl.Tensor[[LOCAL_T_DYN], pl.INT32],
    index_ke: pl.Tensor[[LOCAL_T_DYN], pl.INT32],
    index_klen: pl.Tensor[[LOCAL_T_DYN], pl.INT32],
    q_pool_block_ids: pl.Tensor[[LOCAL_T_DYN, INDEX_POOL_BLOCKS_DYN], pl.INT32],
    q_token_count: pl.Tensor[[1], pl.INT32],
    # Global KV metadata and cache.
    kv_rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    kv_rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    kv_write_slots: pl.Tensor[[T_DYN], pl.INT64],
    kv_token_count: pl.Tensor[[1], pl.INT32],
    # Compressed and index caches.
    compressed_cache: pl.Tensor[[CMP_BLOCKS_DYN, CACHE_ROWS_DYN, 1, COMPRESSED_CACHE_BYTES], pl.UINT8],
    index_cache: pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // 2], pl.UINT8],
    index_cache_scale: pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.FP8E8M0],
    index_block_table: pl.Tensor[[B_DYN, TABLE_DYN], pl.INT32],
    # CP communication and row restoration.
    cp_hidden_window: pld.DistributedTensor[[PREFILL_MAX_TOKENS, D], pl.BF16],
    cp_hidden_arrived: pld.DistributedTensor[[CP_SIZE, 1], pl.INT32],
    kv_restore_indices: pl.Tensor[[T_DYN], pl.INT32],
    global_rank: pl.Scalar[pl.INT32],
    attention_epoch: pl.Scalar[pl.INT32],
    window_cache: pl.InOut[pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    # Outputs.
    kv_hidden: pl.Out[pl.Tensor[[LOCAL_T_DYN, D], pl.BF16]],
    output: pl.Out[pl.Tensor[[LOCAL_T_DYN, D], pl.BF16]],
    next_residual: pl.Out[pl.Tensor[[LOCAL_T_DYN, HC_MULT, D], pl.BF16]],
    next_post_mix: pl.Out[pl.Tensor[[LOCAL_T_DYN, HC_MULT, 1], pl.FP32]],
    next_residual_mix: pl.Out[pl.Tensor[[LOCAL_T_DYN, HC_MULT, HC_MULT], pl.FP32]],
    next_pre_mix: pl.Out[pl.Tensor[[LOCAL_T_DYN, HC_MULT, 1], pl.FP32]],
    q_topk_indices: pl.Out[pl.Tensor[[LOCAL_T_DYN, INDEX_TOPK], pl.INT32]],
):
    previous.bind_dynamic(0, LOCAL_T_DYN)
    q_pool_block_ids.bind_dynamic(1, INDEX_POOL_BLOCKS_DYN)
    kv_rope_cos.bind_dynamic(0, T_DYN)
    window_cache.bind_dynamic(0, ORI_BLOCKS_DYN)
    compressed_cache.bind_dynamic(0, CMP_BLOCKS_DYN)
    compressed_cache.bind_dynamic(1, CACHE_ROWS_DYN)
    index_cache.bind_dynamic(0, INDEX_BLOCKS_DYN)
    index_cache.bind_dynamic(1, CACHE_ROWS_DYN)
    index_cache_scale.bind_dynamic(1, CACHE_ROWS_DYN)
    index_block_table.bind_dynamic(0, B_DYN)
    index_block_table.bind_dynamic(1, TABLE_DYN)
    q_tokenactive = pl.read(q_token_count, [0])
    kv_tokenactive = pl.read(kv_token_count, [0])
    cp_group_base = global_rank // CP_SIZE * CP_SIZE
    cp_rank = global_rank % CP_SIZE
    kv_work = pl.create_tensor([pl.tensor.dim(history_slots, 0) + pl.tensor.dim(kv_write_slots, 0) + pl.tensor.dim(main_slots, 0), HEAD_DIM], dtype=pl.BF16)
    merged_work = pl.create_tensor([pl.tensor.dim(q_window_indices, 0), 640], dtype=pl.INT32)
    mhc_rows = pl.tensor.dim(previous, 0)
    bucket = prefill_validation_bucket(mhc_rows, q_tokenactive, kv_tokenactive, history_slots, main_slots)
    bucket = bucket * 1315423911 + pl.cast(pl.tensor.dim(index_block_table, 1), pl.UINT64)
    bucket = bucket * 1315423911 + pl.cast(pl.tensor.dim(q_pool_block_ids, 1), pl.UINT64)
    pl.system.set_outer_calendar_hash(bucket)
    mhc_padded = (mhc_rows + PREFILL_QKV_M_TILE - 1) // PREFILL_QKV_M_TILE * PREFILL_QKV_M_TILE
    mhc_payload = pl.create_tensor([mhc_padded, D], dtype=pl.FP8E4M3FN)
    mhc_scales = pl.create_tensor([D // 64, mhc_padded], dtype=pl.INT16)
    mega_mhc(
        previous, residual, pre_mix, prev_post_mix, prev_residual_mix,
        hc_attn_fn, hc_attn_scale, hc_attn_base, w_attn_norm,
        next_residual, next_pre_mix, next_post_mix, next_residual_mix, kv_hidden,
        mhc_payload, mhc_scales,
    )
    main_offset = pl.tensor.dim(history_slots, 0) + kv_tokenactive
    if kv_tokenactive > 0:
        _main = prepare_prefill_main(compressed_cache, main_slots, pl.tensor.dim(main_slots, 0), kv_work, main_offset)
    q_positions = rope_row_ids(pl.tensor.dim(q_rope_cos, 0))
    index_kv, index_kv_sf = load_prefill_kv_native(
        main_slots, index_cache, pl.tensor.dim(main_slots, 0), sparse=True, index_scales=index_cache_scale,
    )
    sparse_metadata, compact_lens = allocate_reindex_metadata(q_tokenactive)
    prefill_c1a_reindex_cp(
        kv_hidden, wq_a, wq_a_scale, wq_norm, wq_b, wq_b_scale,
        wkv, wkv_scale, wkv_norm, attn_sink,
        wo_a, wo_a_scale, wo_b, wo_b_scale,
        w_index_q, w_index_q_scale, w_index_score, q_rope_cos, q_rope_sin,
        history_slots, kv_work, merged_work, q_window_indices,
        index_ks, index_ke, index_klen, q_pool_block_ids, q_tokenactive,
        kv_rope_cos, kv_rope_sin, kv_write_slots, kv_tokenactive, window_cache,
        index_kv, index_kv_sf, sparse_metadata, compact_lens, pl.const(1, pl.INT32),
        cp_hidden_window, cp_hidden_arrived, kv_restore_indices, cp_group_base, cp_rank, attention_epoch,
        output, q_topk_indices,
        mhc_payload=mhc_payload, mhc_scales=mhc_scales,
        pad_outputs=True,
        q_positions=q_positions,
    )
    retire_prefill_signals(output, cp_hidden_arrived, cp_group_base, cp_rank, group_size=CP_SIZE, projected=True)


@pl.jit.host
def l3_prefill_c1a_reindex_cp(
    # HC input and weights.
    previous: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[LOCAL_T_DYN, D], pl.BF16]],
    residual: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[LOCAL_T_DYN, HC_MULT, D], pl.BF16]],
    prev_post_mix: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[LOCAL_T_DYN, HC_MULT, 1], pl.FP32]],
    prev_residual_mix: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[LOCAL_T_DYN, HC_MULT, HC_MULT], pl.FP32]],
    pre_mix: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[LOCAL_T_DYN, HC_MULT, 1], pl.FP32]],
    hc_attn_fn: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[MIX_HC, HC_DIM], pl.FP32]],
    hc_attn_scale: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[3], pl.FP32]],
    hc_attn_base: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[MIX_HC], pl.FP32]],
    w_attn_norm: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[D], pl.BF16]],
    # Q projection weights.
    wq_a: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[D, Q_LORA], pl.FP8E4M3FN]],
    wq_a_scale: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[D // 32, Q_LORA], pl.FP8E8M0]],
    wq_norm: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[Q_LORA], pl.BF16]],
    wq_b: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN]],
    wq_b_scale: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[Q_LORA // 32, LOCAL_H * HEAD_DIM], pl.FP8E8M0]],
    # KV projection weights and attention sink.
    wkv: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[D, HEAD_DIM], pl.FP8E4M3FN]],
    wkv_scale: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[D // 32, HEAD_DIM], pl.FP8E8M0]],
    wkv_norm: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[HEAD_DIM], pl.BF16]],
    attn_sink: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[LOCAL_H], pl.FP32]],
    # Output projection weights.
    wo_a: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.FP8E4M3FN]],
    wo_a_scale: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], pl.INT16]],
    wo_b: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[D, LOCAL_O_WIDTH], pl.FP8E4M3FN]],
    wo_b_scale: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[LOCAL_O_WIDTH // 64, D], pl.INT16]],
    # Index query and score weights.
    w_index_q: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN]],
    w_index_q_scale: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[Q_LORA // 32, INDEX_H * INDEX_DIM], pl.FP8E8M0]],
    w_index_score: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[D, INDEX_H], pl.BF16]],
    # Local Q metadata.
    q_rope_cos: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[LOCAL_T_DYN, ROPE_DIM // 2], pl.FP32]],
    q_rope_sin: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[LOCAL_T_DYN, ROPE_DIM // 2], pl.FP32]],
    history_slots: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[HIST_DYN], pl.INT32]],
    main_slots: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[MAIN_DYN], pl.INT32]],
    q_window_indices: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[LOCAL_T_DYN, 128], pl.INT32]],
    q_request_ids: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[LOCAL_T_DYN], pl.INT32]],
    index_ks: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[LOCAL_T_DYN], pl.INT32]],
    index_ke: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[LOCAL_T_DYN], pl.INT32]],
    index_klen: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[LOCAL_T_DYN], pl.INT32]],
    q_pool_block_ids: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[LOCAL_T_DYN, INDEX_POOL_BLOCKS_DYN], pl.INT32]],
    q_token_count: pl.Tensor[[RANKS_DYN, 1], pl.INT32],
    # Global KV metadata and cache.
    kv_rope_cos: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32]],
    kv_rope_sin: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32]],
    kv_write_slots: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN], pl.INT64]],
    kv_token_count: pl.Tensor[[RANKS_DYN, 1], pl.INT32],
    # Compressed and index caches.
    compressed_cache: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[CMP_BLOCKS_DYN, CACHE_ROWS_DYN, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]],
    index_cache: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // 2], pl.UINT8]],
    index_cache_scale: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.FP8E8M0]],
    index_block_table: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[B_DYN, TABLE_DYN], pl.INT32]],
    kv_restore_indices: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN], pl.INT32]],
    attention_epoch: pl.Scalar[pl.INT32],
    window_cache: pl.InOut[pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8]]],
    # Outputs.
    kv_hidden: pl.Out[pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[LOCAL_T_DYN, D], pl.BF16]]],
    output: pl.Out[pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[LOCAL_T_DYN, D], pl.BF16]]],
    next_residual: pl.Out[pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[LOCAL_T_DYN, HC_MULT, D], pl.BF16]]],
    next_post_mix: pl.Out[pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[LOCAL_T_DYN, HC_MULT, 1], pl.FP32]]],
    next_residual_mix: pl.Out[pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[LOCAL_T_DYN, HC_MULT, HC_MULT], pl.FP32]]],
    next_pre_mix: pl.Out[pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[LOCAL_T_DYN, HC_MULT, 1], pl.FP32]]],
    q_topk_indices: pl.Out[pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[LOCAL_T_DYN, INDEX_TOPK], pl.INT32]]],
):
    cp_hidden_buffer = pld.alloc_window_buffer([PREFILL_MAX_TOKENS, D], dtype=pl.BF16)
    cp_arrived_buffer = pld.alloc_window_buffer([CP_SIZE, 1], dtype=pl.INT32)
    for rank in pl.range(pld.world_size()):
        cp_hidden_window = pld.window(cp_hidden_buffer, [PREFILL_MAX_TOKENS, D], dtype=pl.BF16)
        cp_hidden_arrived = pld.window(cp_arrived_buffer, [CP_SIZE, 1], dtype=pl.INT32)
        rank_wq_a_scale: pl.Tensor[[D // 32, Q_LORA], pl.FP8E8M0, pl.MX_B_NN] = wq_a_scale[rank]
        rank_wq_b_scale: pl.Tensor[[Q_LORA // 32, LOCAL_H * HEAD_DIM], pl.FP8E8M0, pl.MX_B_NN] = wq_b_scale[rank]
        rank_wkv_scale: pl.Tensor[[D // 32, HEAD_DIM], pl.FP8E8M0, pl.MX_B_NN] = wkv_scale[rank]
        rank_w_index_q: pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN, pl.NZ] = w_index_q[rank]
        rank_w_index_q_scale: pl.Tensor[[Q_LORA // 32, INDEX_H * INDEX_DIM], pl.FP8E8M0, pl.MX_B_NN] = w_index_q_scale[rank]
        rank_w_index_score: pl.Tensor[[D, INDEX_H], pl.BF16, pl.NZ] = w_index_score[rank]
        l2_prefill_c1a_reindex_cp(
            previous[rank], residual[rank], prev_post_mix[rank], prev_residual_mix[rank], pre_mix[rank],
            hc_attn_fn[rank], hc_attn_scale[rank], hc_attn_base[rank], w_attn_norm[rank],
            wq_a[rank], rank_wq_a_scale, wq_norm[rank], wq_b[rank], rank_wq_b_scale,
            wkv[rank], rank_wkv_scale, wkv_norm[rank], attn_sink[rank],
            wo_a[rank], wo_a_scale[rank], wo_b[rank], wo_b_scale[rank],
            rank_w_index_q, rank_w_index_q_scale, rank_w_index_score,
            q_rope_cos[rank], q_rope_sin[rank],
            history_slots[rank], main_slots[rank], q_window_indices[rank],
            q_request_ids[rank], index_ks[rank], index_ke[rank], index_klen[rank],
            q_pool_block_ids[rank], q_token_count[rank],
            kv_rope_cos[rank], kv_rope_sin[rank], kv_write_slots[rank], kv_token_count[rank],
            compressed_cache[rank],
            index_cache[rank], index_cache_scale[rank],
            index_block_table[rank],
            cp_hidden_window, cp_hidden_arrived, kv_restore_indices[rank], rank, attention_epoch,
            window_cache[rank],
            kv_hidden[rank],
            output[rank], next_residual[rank], next_post_mix[rank], next_residual_mix[rank], next_pre_mix[rank],
            q_topk_indices[rank],
            device=rank,
        )


def _sparse_buffers(chunk):
    # Match prefill_sparse_metadata_bytes for the active query chunk.
    splits = chunk * ((INDEX_POOL_BLOCKS + 63) // 64)
    metadata = heap_align(512 + chunk * 8, 512) + heap_align(chunk * INDEX_POOL_BLOCKS * 4, 512)
    metadata += heap_align(splits * 48, 512) + 512
    logits = heap_align(chunk * INDEX_POOL_BLOCKS * M.candidate_block_size * 2)
    return logits, heap_align(chunk * INDEX_POOL_BLOCKS * 4), heap_align(metadata)


def _sparse_index_bytes(chunk, keys):
    if keys <= INDEX_TOPK:
        return 0, 0
    projected, scales, payload, weights = prefill_index_query_buffers(chunk)
    logits, blocks, metadata = _sparse_buffers(chunk)
    index = metadata + heap_align(chunk * 4) + scales + payload + weights + max(projected + blocks, logits)
    return index, 0


def _reindex_query_tile(rows):
    return SINGLE_Q_LIMIT if CP_SIZE == 1 and rows <= SINGLE_Q_LIMIT else Q_TILE


def c1a_reindex_workspace(local, count, active, keys):
    indexed = prefill_indexed_bytes(active, keys, _reindex_query_tile(active), _sparse_index_bytes)
    return prefill_attention_peak(local, local, count, indexed=indexed)


def _reindex_span(inputs, count, active):
    """Gather cached keys independently of the window, Q projection and sparse schedule."""
    indexed = inputs.keys > INDEX_TOPK
    plan = PrefillIndexWorkspace(inputs, entry_keys=inputs.keys if indexed else 0)
    if CP_SIZE > 1:
        plan.kv_users.add(plan.task())  # Main KV loads before the CP window restore.
        plan.cp_window(count)
    else:
        plan.buffer(active * HEAD_DIM * 2, plan.window, plan.publish)
    plan.prepare_queries()
    if not indexed:
        plan.query(active)
        mapped = plan.task()
        plan.attention(active, plan.qb, plan.q_users, mapped)
        return plan.span()

    # allocate_reindex_metadata reserves one schedule and one length array across all chunks.
    tile = _reindex_query_tile(active)
    chunks = [min(tile, active - start) for start in range(0, active, tile)]
    buffers = [_sparse_buffers(chunk) for chunk in chunks]
    metadata_users = plan.buffer(sum(metadata for _, _, metadata in buffers))
    length_users = plan.buffer(active * 4)
    for chunk, (logits, blocks, _) in zip(chunks, buffers, strict=True):
        # Match use_short_qb_tile in project_reindex_q_and_select_topk.
        passes = (chunk + PREFILL_QB_SHORT_M_TILE - 1) // PREFILL_QB_SHORT_M_TILE
        plan.query(chunk, joint=passes <= 2 and chunk > passes * 128)
        absolute = plan.task()
        schedule = plan.task(absolute)
        score, select = plan.score(chunk, schedule)
        metadata_users.update((schedule, score))
        length_users.update((absolute, select))
        plan.buffer(blocks, absolute, schedule)
        plan.buffer(logits, score, select)
        plan.output(chunk, score, select)
    return plan.span()


def prefill_c1a_reindex_ring_heap(specs, args):
    inputs = PrefillAttentionInputs(specs, args, "main_slots")
    peak = 0
    for count, active in inputs.workloads:
        if active:
            peak = max(peak, _reindex_span(inputs, count, active))
            continue
        work = c1a_reindex_workspace(inputs.local, count, active, inputs.keys)
        peak = max(peak, inputs.entry + inputs.writers + inputs.owners + work)
    return inputs.indexed_heap(peak)


if __name__ == "__main__":
    import argparse
    import functools
    import torch

    from config import SUPPORTED_CP_SIZES
    from golden import mapped_pool_ratio_allclose, ratio_allclose, run
    from prefill_c1a_full import build_c1a_specs, golden_c1a_prefill
    from prefill_indexer import compare_compressed_topk, compare_prefill_output
    from quant import packed_cache_compare
    from pypto.ir import DistributedConfig

    from utils import check_prefill_heaps, parse_prefill_groups, prefill_index_validation_cases

    parser = argparse.ArgumentParser(description="DeepSeek V4.1 prefill C1A reindex")
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a5"], default="a5")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("-d", "--device", type=lambda value: [int(part) for part in value.split(",")], help="comma-separated device IDs")
    parser.add_argument("--cp", type=int, default=CP_SIZE, choices=SUPPORTED_CP_SIZES)
    parser.add_argument("--dp", type=int, default=1, choices=[1, 2, 4, 8])
    parser.add_argument("--tokens", type=int, default=Q_TILE + 1)
    parser.add_argument("--dp-tokens", type=lambda value: [int(part) for part in value.split(",")], help="active token counts per DP group")
    parser.add_argument("--requests", type=int, default=1, help="request count per DP when query-lens is omitted")
    parser.add_argument("--query-lens", type=parse_prefill_groups, help="request lengths, e.g. '17,15;32'")
    parser.add_argument("--start-pos", type=parse_prefill_groups, help="request prefix lengths, e.g. '127,0;256'")
    parser.add_argument("--case", default="normal", choices=["normal", "prefix"])
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--dump-passes", action="store_true")
    parser.add_argument("--save-data", action="store_true")
    parser.add_argument("--golden-data", help="replay a compatible data directory containing in/ and out/")
    parser.add_argument("--runtime-dir", help="pre-compiled build_output directory to replay without recompiling")
    parser.add_argument("--enable-chip-swimlane", type=int, default=0, choices=range(5))
    parser.add_argument("--enable-dep-gen", action="store_true")
    args = parser.parse_args()
    devices = list(range(CP_SIZE * args.dp)) if args.device is None else args.device
    if len(devices) != CP_SIZE * args.dp or len(set(devices)) != len(devices) or min(devices) < 0:
        parser.error("device IDs must be distinct nonnegative integers, with count CP * DP")
    if not 1 <= args.tokens <= PREFILL_MAX_TOKENS:
        parser.error(f"tokens must be in [1, {PREFILL_MAX_TOKENS}]")
    if args.dp_tokens is not None:
        if len(args.dp_tokens) != args.dp or any(n < 0 or n > args.tokens for n in args.dp_tokens):
            parser.error("dp-tokens must contain one count per DP group, each in [0, tokens]")
    torch.set_num_threads(8)
    entry = l3_prefill_c1a_reindex if CP_SIZE == 1 else l3_prefill_c1a_reindex_cp
    run_kwargs = dict(
        a5_default_runtime="host_build_graph",
        fn=entry,
        golden_fn=lambda tensors: golden_prefill_attention_hc(tensors, functools.partial(golden_c1a_prefill, mode="reindex")),
        compile_only=args.compile_only,
        runtime_dir=args.runtime_dir,
        save_data=args.save_data,
        golden_data=args.golden_data,
        config=dict(
            backend_type=args.backend_type,
            dump_passes=args.dump_passes,
            execution_mode=args.execution_mode,
            distributed_config=DistributedConfig(device_ids=devices, num_sub_workers=0),
            enable_chip_swimlane=args.enable_chip_swimlane,
            enable_dep_gen=args.enable_dep_gen,
        ),
    )

    def compare_outputs(case):
        mapping_shape = (len(devices), case.tokens)
        return {
            "kv_hidden": ratio_allclose(atol=1e-4, rtol=1.0 / 128),
            "next_pre_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
            "next_post_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
            "next_residual_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
            "next_residual": ratio_allclose(atol=5e-4, rtol=8e-3),
            "output": compare_prefill_output,
            "window_cache": packed_cache_compare(
                mapped_pool_ratio_allclose(
                    "kv_write_slots", pool_name="window_cache",
                    mapping_shape=mapping_shape, block_size=128, leading_rank_axis=True,
                    atol=0.0, rtol=0.0, max_error_ratio=0.01,
                ),
                mapped_pool_ratio_allclose(
                    "kv_write_slots", pool_name="window_cache scale",
                    mapping_shape=mapping_shape, block_size=128, leading_rank_axis=True,
                    atol=0.0, rtol=0.0, max_error_ratio=0.0,
                ),
                fp4=False,
            ),
            "q_topk_indices": (
                ratio_allclose(atol=0, rtol=0, max_error_ratio=0)
                if getattr(case, "tied_scores", False) else
                functools.partial(compare_compressed_topk, ratio=1, mode="reindex", cutoff_atol=5e-5, cutoff_rtol=0.03)
            ),
        }

    def launch(case):
        specs = build_c1a_specs(case, entry, mode="reindex")
        return specs, dict(run_kwargs["config"], ring_heap=prefill_c1a_reindex_ring_heap(specs, case))

    check_prefill_heaps(args, launch, (
        # At 859487, placing Index-K before the equal-sized MegaMHC payload fits in 1 GiB.
        (10752, [658], 859486, (2, 1, 1, 1)), (10752, [658], 859487, (1,) * 4),
        (8192, [16] * 8, 113226, (1,) * 4), (8192, [16] * 8, 113227, (2, 1, 1, 1)),
        # Joint Q-B and Index-Q share a task. The 1025-row case uses a single score chunk.
        (2048, [140], 953119, (1,) * 4), (2048, [140], 953120, (2, 1, 1, 1)),
        (2048, [1025], 852135, (1,) * 4), (2048, [1025], 852136, (2, 1, 1, 1)),
        (8192, [16] * 8, 113238, (2, 1, 1, 1)),
        (8192, [64] * 8, 110080, (1,) * 4), (8192, [4096, 4096], 126976, (2, 1, 1, 1)),
        (16384, [7168], 113592, (1,) * 4), (16384, [7168], 113593, (2, 1, 1, 1)),
        (16384, [7168], 123904, (2, 1, 1, 1)),
    ))
    check_prefill_heaps(args, launch, (
        (4096, [84], 960524, (1,) * 4), (4096, [84], 960685, (2, 1, 1, 1)),
        # The 41-row rank needs more heap than the 44-row rank.
        (4096, [85], 960567, (1,) * 4), (4096, [85], 960679, (2, 1, 1, 1)),
        (32768, [64], 850000, (1,) * 4),
    ), cp=2)
    for case in prefill_index_validation_cases(args, ratio=1, reindex=True):
        specs, run_kwargs["config"] = launch(case)
        result = run(specs=specs, compare_fn=compare_outputs(case), **run_kwargs)
        if not result.passed:
            raise SystemExit(result.error or 1)
