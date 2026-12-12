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
    CACHE_ROWS_DYN, HIST_DYN, MAIN_DYN, MAP_DYN,
    FLASH as M, RANKS_DYN, LOCAL_T_DYN, T_DYN, ORI_BLOCKS_DYN,
    B_DYN, TABLE_DYN, INDEX_BLOCKS_DYN, INDEX_POOL_BLOCKS_DYN,
    CP_SIZE, PREFILL_MAX_TOKENS, WINDOW_CACHE_BYTES, CMP_BLOCKS_DYN, COMPRESSED_CACHE_BYTES,
)
from indexer_ops import INDEX_CACHE_BYTES, INDEX_PROJECTION_CORES, index_q_postprocess, index_weights_projection
from indexer_ops import load_prefill_kv_native, map_short_prefill, prefill_sparse_metadata_bytes, score_prefill_sparse_native
from flashmla import merge_prefill_indices, prefill_attention_projection
from qkv_proj_rope import (
    qb_proj,
    prepare_prefill_swa, prepare_prefill_main,
    PREFILL_KV_K_TILE, PREFILL_KV_M_TILE, PREFILL_KV_MAX_WORKERS, PREFILL_KV_N_TILE,
    PREFILL_KV_PREFETCH_FOUR_PANELS, kv_proj, q_proj, qkv_quant,
)
from o_proj import retire_prefill_signals
from hc import mega_mhc, golden_prefill_attention_hc
from hc import zero_bf16_padding
from prefill_cp_allgather import prefill_cp_input_allgather


# model config
LOCAL_H = M.num_attention_heads
LOCAL_O_GROUPS = M.o_groups
LOCAL_O_WIDTH = M.o_groups * M.o_lora_rank
PREFILL_ATTN_RING_HEAP = (1024 * 1024 * 1024,) * 4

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
INDEX_POOL_BLOCKS = M.candidate_topk_blocks


# tiling
Q_TILE = 1024
WORKER_TILE = 64
POOL_TILE = M.candidate_topk_blocks


@pl.jit.inline(auto_scope=False)
def prefill_c1a_reindex_index_chunk(
    qb_payload: pl.Tensor,
    qb_scales: pl.Tensor,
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
    index_total_k: pl.Scalar[pl.INDEX],
    chunk_pool_block_ids: pl.Tensor,
    chunk_topk_indices: pl.Tensor,
    active: pl.Scalar[pl.INT32],
):
    """Native DeepInfer sparse index scoring for one reindex query chunk.

    The candidate blocks come from the candidate source layer (request-relative block ids). DeepInfer anchors
    them with ``floor(ks / 8)`` for the sparse schedule, scores the compact KV, and restores ``block * 8 + c % 8 + ks``.
    """
    # The gathered length bounds every row, including packed requests with nonzero ks.
    index_ready = pl.system.task_invalid()
    if index_total_k <= INDEX_TOPK:
        with pl.spmd(pl.min(active, pl.system.available_aiv_count()), name_hint="prefill_map_short") as mapped:
            short_output = map_short_prefill(index_klen, chunk_pool_block_ids, index_ks, chunk_topk_indices, active)
        index_ready = mapped
    else:
        index_rows = (active + 127) // 128 * 128
        # Q-B allocates fresh payload and scale buffers for each chunk.
        index_payload = pl.slice(qb_payload, [index_rows, Q_LORA], [0, 0])
        index_scale_storage = pl.reshape(
            qb_scales, [pl.tensor.dim(qb_scales, 1) // (Q_LORA // 32), Q_LORA // 32],
        )
        index_scales = pl.slice(index_scale_storage, [index_rows, Q_LORA // 32], [0, 0])
        index_q_b = pl.create_tensor([index_rows, INDEX_H * INDEX_DIM], dtype=pl.BF16)
        qb_proj(
            index_payload, w_index_q, index_scales, w_index_q_scale, index_q_b, active, INDEX_H * INDEX_DIM, 0,
            128, 256, 128, 32, True,
        )
        index_query = pl.create_tensor([active, INDEX_H * INDEX_DIM // 2], dtype=pl.UINT8)
        index_query_scale = pl.create_tensor([active * INDEX_H, 4], dtype=pl.FP8E8M0)
        index_q_postprocess(
            pl.slice(index_q_b, [active, INDEX_H * INDEX_DIM], [0, 0]),
            pl.slice(chunk_rope_cos, [active, ROPE_DIM // 2], [0, 0]), pl.slice(chunk_rope_sin, [active, ROPE_DIM // 2], [0, 0]),
            index_query, index_query_scale, active, INDEX_H * INDEX_DIM,
        )
        index_weights = pl.create_tensor([active, INDEX_H], dtype=pl.BF16)
        chunk_hidden_active = pl.slice(chunk_hidden, [active, D], [0, 0])
        with pl.spmd(INDEX_PROJECTION_CORES, name_hint="index_weights_projection"):
            index_weights_projection(chunk_hidden_active, w_index_score, index_weights, active)
        # DeepInfer fixes the candidate pool width; independent inline-local dim symbols are not interchangeable.
        pool_capacity = INDEX_POOL_BLOCKS
        metadata_bytes = prefill_sparse_metadata_bytes(active, pool_capacity, active)
        metadata = pl.create_tensor([metadata_bytes], dtype=pl.UINT8)
        absolute_blocks = pl.create_tensor([active, pool_capacity], dtype=pl.INT32)
        compact_lens = pl.create_tensor([active], dtype=pl.INT32)
        index_ready = score_prefill_sparse_native(
            index_query, index_query_scale, index_weights, index_kv, index_kv_sf, index_ks, index_ke, index_klen,
            chunk_pool_block_ids, metadata, absolute_blocks, compact_lens, chunk_topk_indices,
            active, index_total_k, pl.const(1, pl.INT32),
        )
    return index_ready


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
    w_index_score: pl.Tensor[[INDEX_H, D], pl.BF16],
    history_slots: pl.Tensor[[HIST_DYN], pl.INT32],
    main_slots: pl.Tensor[[MAIN_DYN], pl.INT32],
    main_map: pl.Tensor[[MAP_DYN], pl.INT32],
    kv_work: pl.Tensor,
    merged_work: pl.Tensor,
    load_main: pl.constexpr,
    q_window_indices: pl.Tensor[[T_DYN, 128], pl.INT32],
    index_ks: pl.Tensor[[T_DYN], pl.INT32],
    index_ke: pl.Tensor[[T_DYN], pl.INT32],
    index_klen: pl.Tensor[[T_DYN], pl.INT32],
    q_pool_block_ids: pl.Tensor[[T_DYN, INDEX_POOL_BLOCKS_DYN], pl.INT32],
    # Global KV metadata and cache.
    kv_rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    kv_rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    kv_write_slots: pl.Tensor[[T_DYN], pl.INT64],
    kv_token_count: pl.Scalar[pl.INT32],
    window_cache: pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8],
    # Compressed and index caches.
    compressed_cache: pl.Tensor[[CMP_BLOCKS_DYN, CACHE_ROWS_DYN, 1, COMPRESSED_CACHE_BYTES], pl.UINT8],
    index_cache: pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_CACHE_BYTES], pl.UINT8],
    index_block_table: pl.Tensor[[B_DYN, TABLE_DYN], pl.INT32],
    # Outputs.
    kv_hidden: pl.Tensor[[T_DYN, D], pl.BF16],
    output: pl.Tensor[[T_DYN, D], pl.BF16],
    q_topk_indices: pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32],
):
    q_capacity = pl.tensor.dim(kv_hidden, 0)
    zero_bf16_padding(kv_hidden, kv_token_count)
    if kv_token_count > 0:
        kv_capacity = pl.tensor.dim(kv_hidden, 0)
        kv_projection = pl.create_tensor([kv_capacity, HEAD_DIM], dtype=pl.BF16)
        kv_input_payload, kv_input_scales, kv_input_payload_padded_rows = qkv_quant(
            kv_hidden, kv_token_count, row_tile=256,
        )
        kv_proj(
            kv_input_payload, kv_input_scales, wkv, wkv_scale, kv_projection, kv_token_count,
            PREFILL_KV_M_TILE, PREFILL_KV_N_TILE, PREFILL_KV_K_TILE, PREFILL_KV_MAX_WORKERS, PREFILL_KV_PREFETCH_FOUR_PANELS,
        )
        history_rows = pl.tensor.dim(history_slots, 0)
        _prepare_prefill_swa = prepare_prefill_swa(window_cache, history_slots, history_rows, kv_projection, wkv_norm,
                            kv_rope_cos, kv_rope_sin, kv_write_slots, kv_token_count, kv_work)
        main_offset = history_rows + kv_token_count
        pool_capacity = pl.tensor.dim(q_pool_block_ids, 1)
        chunk_done = pl.system.task_invalid()
        if load_main:
            _prepare_prefill_main = prepare_prefill_main(compressed_cache, main_slots, pl.tensor.dim(main_slots, 0), kv_work, main_offset)
        # The reindex layer reads the candidate source's index cache: gather the request KV once per layer.
        # Flat extern operands are created here (the graph body) and the kernels take the pitches as scalars.
        index_cache_view = pl.reshape(
            index_cache,
            [pl.tensor.dim(index_cache, 0) * pl.tensor.dim(index_cache, 1) * INDEX_CACHE_BYTES],
        )
        index_kv, index_kv_sf, _index_loaded = load_prefill_kv_native(
            main_slots, index_cache_view, pl.tensor.dim(index_cache, 1), sparse=True,
        )
        index_total_k = pl.tensor.dim(index_kv, 0)
        for start in pl.range(0, kv_token_count, Q_TILE):
            active = pl.min(Q_TILE, kv_token_count - start)
            chunk_hidden = pl.slice(kv_hidden, [active, D], [start, 0])
            chunk_rope_cos = pl.slice(kv_rope_cos, [active, ROPE_DIM // 2], [start, 0])
            chunk_rope_sin = pl.slice(kv_rope_sin, [active, ROPE_DIM // 2], [start, 0])
            chunk_window_indices = pl.slice(q_window_indices, [active, 128], [start, 0])
            q_input_payload_padded_rows = (active + 255) // 256 * 256
            q_latent = pl.create_tensor([q_input_payload_padded_rows, Q_LORA], dtype=pl.BF16)
            q = pl.create_tensor([q_input_payload_padded_rows, LOCAL_H * HEAD_DIM], dtype=pl.BF16)
            chunk_topk_indices = pl.slice(q_topk_indices, [active, INDEX_TOPK], [start, 0])
            chunk_pool_block_ids = pl.slice(q_pool_block_ids, [active, pool_capacity], [start, 0])
            chunk_ks = pl.slice(index_ks, [active], [start])
            chunk_ke = pl.slice(index_ke, [active], [start])
            chunk_klen = pl.slice(index_klen, [active], [start])
            # The CP1 Q rows share the KV projection input. Q_TILE is a multiple
            # of the activation M16 scale pack and the QA M256 projection tile.
            q_input_payload = pl.slice(kv_input_payload, [q_input_payload_padded_rows, D], [start, 0])
            q_input_scales = pl.slice(kv_input_scales, [1, q_input_payload_padded_rows * (D // 32)],
                                      [0, start * (D // 32)])
            qb_payload, qb_scales = q_proj(
                q_input_payload, q_input_scales,
                wq_a, wq_a_scale, wq_norm,
                wq_b, wq_b_scale,
                q_latent, q,
                active, 256, 256, 64, 24, 128, 256, 128, 24,
            )
            _index_ready = prefill_c1a_reindex_index_chunk(
                qb_payload, qb_scales, chunk_hidden, chunk_rope_cos, chunk_rope_sin,
                w_index_q, w_index_q_scale, w_index_score,
                index_kv, index_kv_sf, chunk_ks, chunk_ke, chunk_klen, index_total_k,
                chunk_pool_block_ids, chunk_topk_indices, active,
            )
            indices = pl.slice(merged_work, [active, 640], [start, 0])
            _merged = merge_prefill_indices(indices, chunk_window_indices, chunk_topk_indices, main_offset, active)
            output_view = output[start:start + active, :]
            _chunk_output, projection_done = prefill_attention_projection(
                    q, indices, kv_work, attn_sink, chunk_rope_cos, chunk_rope_sin, wo_a, wo_a_scale, wo_b, wo_b_scale,
                output_view, active,
            )

            chunk_done = pl.system.task_dummy(deps=[projection_done, _index_ready])
    if kv_token_count < q_capacity:
        with pl.spmd(32, name_hint="prefill_c1a_reindex_zero_padding"):
            worker = pl.tile.get_block_idx()
            for row in pl.range(kv_token_count + worker, q_capacity, 32):
                zero_output = pl.full([1, D], dtype=pl.BF16, value=0.0)
                output[row:row + 1, :] = zero_output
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
    w_index_score: pl.Tensor[[INDEX_H, D], pl.BF16],
    history_slots: pl.Tensor[[HIST_DYN], pl.INT32],
    main_slots: pl.Tensor[[MAIN_DYN], pl.INT32],
    main_map: pl.Tensor[[MAP_DYN], pl.INT32],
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
    index_cache: pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_CACHE_BYTES], pl.UINT8],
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
    index_block_table.bind_dynamic(0, B_DYN)
    index_block_table.bind_dynamic(1, TABLE_DYN)
    kv_tokenactive = pl.read(kv_token_count, [0])
    kv_work = pl.create_tensor([pl.tensor.dim(history_slots, 0) + pl.tensor.dim(kv_hidden, 0) + pl.tensor.dim(main_slots, 0), HEAD_DIM], dtype=pl.BF16)
    merged_work = pl.create_tensor([pl.tensor.dim(q_window_indices, 0), 640], dtype=pl.INT32)
    mhc_rows = pl.tensor.dim(previous, 0)
    mhc_payload = pl.create_tensor([mhc_rows, D], dtype=pl.FP8E4M3FN)
    mhc_scale_pitch = (mhc_rows + 3) // 4 * 4
    mhc_scales = pl.create_tensor([D // 64, mhc_scale_pitch], dtype=pl.INT16)
    mega_mhc(
        previous, residual, pre_mix, prev_post_mix, prev_residual_mix,
        hc_attn_fn, hc_attn_scale, hc_attn_base, w_attn_norm,
        next_residual, next_pre_mix, next_post_mix, next_residual_mix, kv_hidden,
        mhc_payload, mhc_scales,
    )
    prefill_c1a_reindex(
        wq_a, wq_a_scale, wq_norm, wq_b, wq_b_scale,
        wkv, wkv_scale, wkv_norm, attn_sink,
        wo_a, wo_a_scale, wo_b, wo_b_scale,
        w_index_q, w_index_q_scale, w_index_score,
        history_slots, main_slots, main_map, kv_work, merged_work, True, q_window_indices,
        index_ks, index_ke, index_klen,
        q_pool_block_ids,
        kv_rope_cos, kv_rope_sin, kv_write_slots, kv_tokenactive,
        window_cache,
        compressed_cache,
        index_cache,
        index_block_table,
        kv_hidden,
        output,
        q_topk_indices,
    )



@pl.jit.host
def l3_prefill_c1a_reindex(
    # HC input and weights.
    previous: pl.Tensor[[RANKS_DYN, T_DYN, D], pl.BF16],
    residual: pl.Tensor[[RANKS_DYN, T_DYN, HC_MULT, D], pl.BF16],
    prev_post_mix: pl.Tensor[[RANKS_DYN, T_DYN, HC_MULT, 1], pl.FP32],
    prev_residual_mix: pl.Tensor[[RANKS_DYN, T_DYN, HC_MULT, HC_MULT], pl.FP32],
    pre_mix: pl.Tensor[[RANKS_DYN, T_DYN, HC_MULT, 1], pl.FP32],
    hc_attn_fn: pl.Tensor[[RANKS_DYN, MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[RANKS_DYN, 3], pl.FP32],
    hc_attn_base: pl.Tensor[[RANKS_DYN, MIX_HC], pl.FP32],
    w_attn_norm: pl.Tensor[[RANKS_DYN, D], pl.BF16],
    # Q projection weights.
    wq_a: pl.Tensor[[RANKS_DYN, D, Q_LORA], pl.FP8E4M3FN],
    wq_a_scale: pl.Tensor[[RANKS_DYN, D // 32, Q_LORA], pl.FP8E8M0],
    wq_norm: pl.Tensor[[RANKS_DYN, Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[RANKS_DYN, Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN],
    wq_b_scale: pl.Tensor[[RANKS_DYN, Q_LORA // 32, LOCAL_H * HEAD_DIM], pl.FP8E8M0],
    # KV projection weights and attention sink.
    wkv: pl.Tensor[[RANKS_DYN, D, HEAD_DIM], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[RANKS_DYN, D // 32, HEAD_DIM], pl.FP8E8M0],
    wkv_norm: pl.Tensor[[RANKS_DYN, HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[RANKS_DYN, LOCAL_H], pl.FP32],
    # Output projection weights.
    wo_a: pl.Tensor[[RANKS_DYN, LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[RANKS_DYN, LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], pl.INT16],
    wo_b: pl.Tensor[[RANKS_DYN, D, LOCAL_O_WIDTH], pl.FP8E4M3FN],
    wo_b_scale: pl.Tensor[[RANKS_DYN, LOCAL_O_WIDTH // 64, D], pl.INT16],
    # Index query and score weights.
    w_index_q: pl.Tensor[[RANKS_DYN, Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN],
    w_index_q_scale: pl.Tensor[[RANKS_DYN, Q_LORA // 32, INDEX_H * INDEX_DIM], pl.FP8E8M0],
    w_index_score: pl.Tensor[[RANKS_DYN, INDEX_H, D], pl.BF16],
    history_slots: pl.Tensor[[RANKS_DYN, HIST_DYN], pl.INT32],
    main_slots: pl.Tensor[[RANKS_DYN, MAIN_DYN], pl.INT32],
    main_map: pl.Tensor[[RANKS_DYN, MAP_DYN], pl.INT32],
    q_window_indices: pl.Tensor[[RANKS_DYN, T_DYN, 128], pl.INT32],
    q_request_ids: pl.Tensor[[RANKS_DYN, T_DYN], pl.INT32],
    index_ks: pl.Tensor[[RANKS_DYN, T_DYN], pl.INT32],
    index_ke: pl.Tensor[[RANKS_DYN, T_DYN], pl.INT32],
    index_klen: pl.Tensor[[RANKS_DYN, T_DYN], pl.INT32],
    q_pool_block_ids: pl.Tensor[[RANKS_DYN, T_DYN, INDEX_POOL_BLOCKS_DYN], pl.INT32],
    # Global KV metadata and cache.
    kv_rope_cos: pl.Tensor[[RANKS_DYN, T_DYN, ROPE_DIM // 2], pl.FP32],
    kv_rope_sin: pl.Tensor[[RANKS_DYN, T_DYN, ROPE_DIM // 2], pl.FP32],
    kv_write_slots: pl.Tensor[[RANKS_DYN, T_DYN], pl.INT64],
    kv_token_count: pl.Tensor[[RANKS_DYN, 1], pl.INT32],
    # Compressed and index caches.
    compressed_cache: pl.Tensor[[RANKS_DYN, CMP_BLOCKS_DYN, CACHE_ROWS_DYN, 1, COMPRESSED_CACHE_BYTES], pl.UINT8],
    index_cache: pl.Tensor[[RANKS_DYN, INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_CACHE_BYTES], pl.UINT8],
    index_block_table: pl.Tensor[[RANKS_DYN, B_DYN, TABLE_DYN], pl.INT32],
    window_cache: pl.InOut[pl.Tensor[[RANKS_DYN, ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    # Outputs.
    kv_hidden: pl.Out[pl.Tensor[[RANKS_DYN, T_DYN, D], pl.BF16]],
    output: pl.Out[pl.Tensor[[RANKS_DYN, T_DYN, D], pl.BF16]],
    next_residual: pl.Out[pl.Tensor[[RANKS_DYN, T_DYN, HC_MULT, D], pl.BF16]],
    next_post_mix: pl.Out[pl.Tensor[[RANKS_DYN, T_DYN, HC_MULT, 1], pl.FP32]],
    next_residual_mix: pl.Out[pl.Tensor[[RANKS_DYN, T_DYN, HC_MULT, HC_MULT], pl.FP32]],
    next_pre_mix: pl.Out[pl.Tensor[[RANKS_DYN, T_DYN, HC_MULT, 1], pl.FP32]],
    q_topk_indices: pl.Out[pl.Tensor[[RANKS_DYN, T_DYN, INDEX_TOPK], pl.INT32]],
):
    previous.bind_dynamic(0, RANKS_DYN)
    previous.bind_dynamic(1, T_DYN)
    q_pool_block_ids.bind_dynamic(2, INDEX_POOL_BLOCKS_DYN)
    window_cache.bind_dynamic(1, ORI_BLOCKS_DYN)
    compressed_cache.bind_dynamic(1, CMP_BLOCKS_DYN)
    compressed_cache.bind_dynamic(2, CACHE_ROWS_DYN)
    index_cache.bind_dynamic(1, INDEX_BLOCKS_DYN)
    index_cache.bind_dynamic(2, CACHE_ROWS_DYN)
    index_block_table.bind_dynamic(1, B_DYN)
    index_block_table.bind_dynamic(2, TABLE_DYN)
    for rank in pl.range(pld.world_size()):
        rank_wq_a_scale: pl.Tensor[[D // 32, Q_LORA], pl.FP8E8M0, pl.MX_B_NN] = wq_a_scale[rank]
        rank_wq_b_scale: pl.Tensor[[Q_LORA // 32, LOCAL_H * HEAD_DIM], pl.FP8E8M0, pl.MX_B_NN] = wq_b_scale[rank]
        rank_wkv_scale: pl.Tensor[[D // 32, HEAD_DIM], pl.FP8E8M0, pl.MX_B_NN] = wkv_scale[rank]
        rank_w_index_q: pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN, pl.NZ] = w_index_q[rank]
        rank_w_index_q_scale: pl.Tensor[[Q_LORA // 32, INDEX_H * INDEX_DIM], pl.FP8E8M0, pl.MX_B_NN] = w_index_q_scale[rank]
        rank_w_index_score: pl.Tensor[[INDEX_H, D], pl.BF16] = w_index_score[rank]
        l2_prefill_c1a_reindex(
            previous[rank], residual[rank], prev_post_mix[rank], prev_residual_mix[rank], pre_mix[rank],
            hc_attn_fn[rank], hc_attn_scale[rank], hc_attn_base[rank], w_attn_norm[rank],
            wq_a[rank], rank_wq_a_scale, wq_norm[rank], wq_b[rank], rank_wq_b_scale,
            wkv[rank], rank_wkv_scale, wkv_norm[rank], attn_sink[rank],
            wo_a[rank], wo_a_scale[rank], wo_b[rank], wo_b_scale[rank],
            rank_w_index_q, rank_w_index_q_scale, rank_w_index_score,
            history_slots[rank], main_slots[rank], main_map[rank], q_window_indices[rank],
            q_request_ids[rank],
            index_ks[rank], index_ke[rank], index_klen[rank],
            q_pool_block_ids[rank],
            kv_rope_cos[rank], kv_rope_sin[rank], kv_write_slots[rank], kv_token_count[rank],
            compressed_cache[rank],
            index_cache[rank],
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
    w_index_score: pl.Tensor[[INDEX_H, D], pl.BF16],
    # Local Q metadata.
    q_rope_cos: pl.Tensor[[LOCAL_T_DYN, ROPE_DIM // 2], pl.FP32],
    q_rope_sin: pl.Tensor[[LOCAL_T_DYN, ROPE_DIM // 2], pl.FP32],
    history_slots: pl.Tensor[[HIST_DYN], pl.INT32],
    main_slots: pl.Tensor[[MAIN_DYN], pl.INT32],
    main_map: pl.Tensor[[MAP_DYN], pl.INT32],
    kv_work: pl.Tensor,
    merged_work: pl.Tensor,
    load_main: pl.constexpr,
    q_window_indices: pl.Tensor[[LOCAL_T_DYN, 128], pl.INT32],
    index_ks: pl.Tensor[[LOCAL_T_DYN], pl.INT32],
    index_ke: pl.Tensor[[LOCAL_T_DYN], pl.INT32],
    index_klen: pl.Tensor[[LOCAL_T_DYN], pl.INT32],
    q_pool_block_ids: pl.Tensor[[LOCAL_T_DYN, INDEX_POOL_BLOCKS_DYN], pl.INT32],
    q_token_count: pl.Scalar[pl.INT32],
    # Global KV metadata and cache.
    kv_rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    kv_rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    kv_write_slots: pl.Tensor[[T_DYN], pl.INT64],
    kv_token_count: pl.Scalar[pl.INT32],
    window_cache: pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8],
    # Compressed and index caches.
    compressed_cache: pl.Tensor[[CMP_BLOCKS_DYN, CACHE_ROWS_DYN, 1, COMPRESSED_CACHE_BYTES], pl.UINT8],
    index_cache: pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_CACHE_BYTES], pl.UINT8],
    index_block_table: pl.Tensor[[B_DYN, TABLE_DYN], pl.INT32],
    # CP communication and row restoration.
    cp_hidden_window: pld.DistributedTensor[[PREFILL_MAX_TOKENS, D], pl.BF16],
    cp_hidden_arrived: pld.DistributedTensor[[CP_SIZE, 1], pl.INT32],
    kv_restore_indices: pl.Tensor[[T_DYN], pl.INT32],
    cp_group_base: pl.Scalar[pl.INT32],
    cp_rank: pl.Scalar[pl.INT32],
    attention_epoch: pl.Scalar[pl.INT32],
    # Outputs.
    kv_hidden: pl.Tensor[[T_DYN, D], pl.BF16],
    output: pl.Tensor[[LOCAL_T_DYN, D], pl.BF16],
    q_topk_indices: pl.Tensor[[LOCAL_T_DYN, INDEX_TOPK], pl.INT32],
):
    q_capacity = pl.tensor.dim(q_hidden, 0)
    zero_bf16_padding(q_hidden, q_token_count)
    kv_hidden, gathered = prefill_cp_input_allgather(
        q_hidden, cp_hidden_window, cp_hidden_arrived, kv_restore_indices, kv_hidden,
        cp_group_base, cp_rank, attention_epoch, group_size=CP_SIZE,
    )
    if kv_token_count > 0:
        kv_capacity = pl.tensor.dim(kv_hidden, 0)
        kv_projection = pl.create_tensor([kv_capacity, HEAD_DIM], dtype=pl.BF16)
        # Gate every projection tile before scratch storage is reused by a new epoch.
        with pl.spmd(WORKER_TILE, name_hint="prefill_c1a_reindex_cp_begin", deps=[gathered]):
            worker = pl.tile.get_block_idx()
            for row in pl.range(worker, kv_token_count, WORKER_TILE):
                kv_projection[row : row + 1, :] = pl.full([1, HEAD_DIM], dtype=pl.BF16, value=0.0)
        kv_input_payload, kv_input_scales, kv_input_payload_padded_rows = qkv_quant(
            kv_hidden, kv_token_count, row_tile=256,
        )
        kv_proj(
            kv_input_payload, kv_input_scales, wkv, wkv_scale, kv_projection, kv_token_count,
            PREFILL_KV_M_TILE, PREFILL_KV_N_TILE, PREFILL_KV_K_TILE, PREFILL_KV_MAX_WORKERS, PREFILL_KV_PREFETCH_FOUR_PANELS,
        )
        history_rows = pl.tensor.dim(history_slots, 0)
        _prepare_prefill_swa = prepare_prefill_swa(window_cache, history_slots, history_rows, kv_projection, wkv_norm,
                            kv_rope_cos, kv_rope_sin, kv_write_slots, kv_token_count, kv_work)
        main_offset = history_rows + kv_token_count
        chunk_rows = (pl.min(Q_TILE, pl.max(1, q_token_count)) + 255) // 256 * 256
        chunk_hidden = pl.create_tensor([chunk_rows, D], dtype=pl.BF16)
        chunk_rope_cos = pl.create_tensor([chunk_rows, ROPE_DIM // 2], dtype=pl.FP32)
        chunk_rope_sin = pl.create_tensor([chunk_rows, ROPE_DIM // 2], dtype=pl.FP32)
        chunk_window_indices = pl.create_tensor([chunk_rows, 128], dtype=pl.INT32)
        pool_capacity = pl.tensor.dim(q_pool_block_ids, 1)
        chunk_ks = pl.create_tensor([chunk_rows], dtype=pl.INT32)
        chunk_ke = pl.create_tensor([chunk_rows], dtype=pl.INT32)
        chunk_klen = pl.create_tensor([chunk_rows], dtype=pl.INT32)
        chunk_pool_block_ids = pl.create_tensor([chunk_rows, pool_capacity], dtype=pl.INT32)
        chunk_topk_indices = pl.create_tensor([chunk_rows, INDEX_TOPK], dtype=pl.INT32)
        q_latent = pl.create_tensor([chunk_rows, Q_LORA], dtype=pl.BF16)
        q = pl.create_tensor([chunk_rows, LOCAL_H * HEAD_DIM], dtype=pl.BF16)

        chunk_done = gathered
        if load_main:
            _prepare_prefill_main = prepare_prefill_main(compressed_cache, main_slots, pl.tensor.dim(main_slots, 0), kv_work, main_offset)
        index_cache_view = pl.reshape(
            index_cache,
            [pl.tensor.dim(index_cache, 0) * pl.tensor.dim(index_cache, 1) * INDEX_CACHE_BYTES],
        )
        index_kv, index_kv_sf, _index_loaded = load_prefill_kv_native(
            main_slots, index_cache_view, pl.tensor.dim(index_cache, 1), sparse=True,
        )
        index_total_k = pl.tensor.dim(index_kv, 0)
        for start in pl.range(0, q_token_count, Q_TILE):
            active = pl.min(Q_TILE, q_token_count - start)
            # The prior chunk must finish reading every reusable scratch buffer.
            with pl.spmd(WORKER_TILE, name_hint="prefill_c1a_reindex_cp_stage", deps=[chunk_done]) as stage_tid:
                worker = pl.tile.get_block_idx()
                for row in pl.range(worker, active, WORKER_TILE):
                    source_row = start + row
                    chunk_hidden[row:row + 1, :] = q_hidden[source_row:source_row + 1, :]
                    chunk_rope_cos[row:row + 1, :] = q_rope_cos[source_row:source_row + 1, :]
                    chunk_rope_sin[row:row + 1, :] = q_rope_sin[source_row:source_row + 1, :]
                    chunk_window_indices[row:row + 1, :] = q_window_indices[source_row:source_row + 1, :]
                    pool_row = pl.slice(q_pool_block_ids, [1, POOL_TILE], [source_row, 0], valid_shape=[1, pool_capacity])
                    chunk_pool_block_ids[row:row + 1, :] = pool_row
            with pl.at(level=pl.Level.CORE_GROUP, name_hint="stage_query_metadata", deps=[chunk_done]):
                for row in pl.range(active):
                    pl.write(chunk_ks, [row], pl.read(index_ks, [start + row]))
                    pl.write(chunk_ke, [row], pl.read(index_ke, [start + row]))
                    pl.write(chunk_klen, [row], pl.read(index_klen, [start + row]))
            q_input_payload, q_input_scales, q_input_payload_padded_rows = qkv_quant(
                chunk_hidden, active, row_tile=256,
            )
            qb_payload, qb_scales = q_proj(
                q_input_payload, q_input_scales,
                wq_a, wq_a_scale, wq_norm,
                wq_b, wq_b_scale,
                q_latent, q,
                active, 256, 256, 64, 24, 128, 256, 128, 24,
            )
            _index_ready = prefill_c1a_reindex_index_chunk(
                qb_payload, qb_scales, chunk_hidden, chunk_rope_cos, chunk_rope_sin,
                w_index_q, w_index_q_scale, w_index_score,
                index_kv, index_kv_sf, chunk_ks, chunk_ke, chunk_klen, index_total_k,
                chunk_pool_block_ids, chunk_topk_indices, active,
            )
            indices = pl.slice(merged_work, [active, 640], [start, 0])
            _merged = merge_prefill_indices(indices, chunk_window_indices, chunk_topk_indices, main_offset, active)
            output_view = output[start:start + active, :]
            _chunk_output, projection_done = prefill_attention_projection(
                    q, indices, kv_work, attn_sink, chunk_rope_cos, chunk_rope_sin, wo_a, wo_a_scale, wo_b, wo_b_scale,
                output_view, active,
            )

            with pl.spmd(WORKER_TILE, name_hint="prefill_c1a_reindex_cp_collect", deps=[projection_done]) as collect_tid:
                worker = pl.tile.get_block_idx()
                for row in pl.range(worker, active, WORKER_TILE):
                    q_topk_indices[start + row:start + row + 1, :] = chunk_topk_indices[row:row + 1, :]
            chunk_done = collect_tid
    if q_token_count < q_capacity:
        with pl.spmd(32, name_hint="prefill_c1a_reindex_cp_zero_padding", deps=[gathered]):
            worker = pl.tile.get_block_idx()
            for row in pl.range(q_token_count + worker, q_capacity, 32):
                zero_output = pl.full([1, D], dtype=pl.BF16, value=0.0)
                output[row:row + 1, :] = zero_output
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
    w_index_score: pl.Tensor[[INDEX_H, D], pl.BF16],
    # Local Q metadata.
    q_rope_cos: pl.Tensor[[LOCAL_T_DYN, ROPE_DIM // 2], pl.FP32],
    q_rope_sin: pl.Tensor[[LOCAL_T_DYN, ROPE_DIM // 2], pl.FP32],
    history_slots: pl.Tensor[[HIST_DYN], pl.INT32],
    main_slots: pl.Tensor[[MAIN_DYN], pl.INT32],
    main_map: pl.Tensor[[MAP_DYN], pl.INT32],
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
    index_cache: pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_CACHE_BYTES], pl.UINT8],
    index_block_table: pl.Tensor[[B_DYN, TABLE_DYN], pl.INT32],
    # CP communication and row restoration.
    cp_hidden_window: pld.DistributedTensor[[PREFILL_MAX_TOKENS, D], pl.BF16],
    cp_hidden_arrived: pld.DistributedTensor[[CP_SIZE, 1], pl.INT32],
    kv_restore_indices: pl.Tensor[[T_DYN], pl.INT32],
    global_rank: pl.Scalar[pl.INT32],
    attention_epoch: pl.Scalar[pl.INT32],
    window_cache: pl.InOut[pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    # Outputs.
    kv_hidden: pl.Out[pl.Tensor[[T_DYN, D], pl.BF16]],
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
    index_block_table.bind_dynamic(0, B_DYN)
    index_block_table.bind_dynamic(1, TABLE_DYN)
    q_tokenactive = pl.read(q_token_count, [0])
    kv_tokenactive = pl.read(kv_token_count, [0])
    kv_work = pl.create_tensor([pl.tensor.dim(history_slots, 0) + pl.tensor.dim(kv_hidden, 0) + pl.tensor.dim(main_slots, 0), HEAD_DIM], dtype=pl.BF16)
    merged_work = pl.create_tensor([pl.tensor.dim(q_window_indices, 0), 640], dtype=pl.INT32)
    q_hidden = pl.create_tensor([pl.tensor.dim(previous, 0), D], dtype=pl.BF16)
    mhc_rows = pl.tensor.dim(previous, 0)
    mhc_payload = pl.create_tensor([mhc_rows, D], dtype=pl.FP8E4M3FN)
    mhc_scale_pitch = (mhc_rows + 3) // 4 * 4
    mhc_scales = pl.create_tensor([D // 64, mhc_scale_pitch], dtype=pl.INT16)
    mega_mhc(
        previous, residual, pre_mix, prev_post_mix, prev_residual_mix,
        hc_attn_fn, hc_attn_scale, hc_attn_base, w_attn_norm,
        next_residual, next_pre_mix, next_post_mix, next_residual_mix, q_hidden,
        mhc_payload, mhc_scales,
    )
    prefill_c1a_reindex_cp(
        q_hidden,
        wq_a, wq_a_scale, wq_norm, wq_b, wq_b_scale,
        wkv, wkv_scale, wkv_norm, attn_sink,
        wo_a, wo_a_scale, wo_b, wo_b_scale,
        w_index_q, w_index_q_scale, w_index_score,
        q_rope_cos, q_rope_sin,
        history_slots, main_slots, main_map, kv_work, merged_work, True, q_window_indices,
        index_ks, index_ke, index_klen,
        q_pool_block_ids, q_tokenactive,
        kv_rope_cos, kv_rope_sin, kv_write_slots, kv_tokenactive,
        window_cache,
        compressed_cache,
        index_cache,
        index_block_table,
        cp_hidden_window, cp_hidden_arrived, kv_restore_indices, global_rank // CP_SIZE * CP_SIZE, global_rank % CP_SIZE, attention_epoch,
        kv_hidden,
        output,
        q_topk_indices,
    )
    retire_prefill_signals(output, cp_hidden_arrived, global_rank // CP_SIZE * CP_SIZE, global_rank % CP_SIZE, group_size=CP_SIZE, projected=True)



@pl.jit.host
def l3_prefill_c1a_reindex_cp(
    # HC input and weights.
    previous: pl.Tensor[[RANKS_DYN, LOCAL_T_DYN, D], pl.BF16],
    residual: pl.Tensor[[RANKS_DYN, LOCAL_T_DYN, HC_MULT, D], pl.BF16],
    prev_post_mix: pl.Tensor[[RANKS_DYN, LOCAL_T_DYN, HC_MULT, 1], pl.FP32],
    prev_residual_mix: pl.Tensor[[RANKS_DYN, LOCAL_T_DYN, HC_MULT, HC_MULT], pl.FP32],
    pre_mix: pl.Tensor[[RANKS_DYN, LOCAL_T_DYN, HC_MULT, 1], pl.FP32],
    hc_attn_fn: pl.Tensor[[RANKS_DYN, MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[RANKS_DYN, 3], pl.FP32],
    hc_attn_base: pl.Tensor[[RANKS_DYN, MIX_HC], pl.FP32],
    w_attn_norm: pl.Tensor[[RANKS_DYN, D], pl.BF16],
    # Q projection weights.
    wq_a: pl.Tensor[[RANKS_DYN, D, Q_LORA], pl.FP8E4M3FN],
    wq_a_scale: pl.Tensor[[RANKS_DYN, D // 32, Q_LORA], pl.FP8E8M0],
    wq_norm: pl.Tensor[[RANKS_DYN, Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[RANKS_DYN, Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN],
    wq_b_scale: pl.Tensor[[RANKS_DYN, Q_LORA // 32, LOCAL_H * HEAD_DIM], pl.FP8E8M0],
    # KV projection weights and attention sink.
    wkv: pl.Tensor[[RANKS_DYN, D, HEAD_DIM], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[RANKS_DYN, D // 32, HEAD_DIM], pl.FP8E8M0],
    wkv_norm: pl.Tensor[[RANKS_DYN, HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[RANKS_DYN, LOCAL_H], pl.FP32],
    # Output projection weights.
    wo_a: pl.Tensor[[RANKS_DYN, LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[RANKS_DYN, LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], pl.INT16],
    wo_b: pl.Tensor[[RANKS_DYN, D, LOCAL_O_WIDTH], pl.FP8E4M3FN],
    wo_b_scale: pl.Tensor[[RANKS_DYN, LOCAL_O_WIDTH // 64, D], pl.INT16],
    # Index query and score weights.
    w_index_q: pl.Tensor[[RANKS_DYN, Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN],
    w_index_q_scale: pl.Tensor[[RANKS_DYN, Q_LORA // 32, INDEX_H * INDEX_DIM], pl.FP8E8M0],
    w_index_score: pl.Tensor[[RANKS_DYN, INDEX_H, D], pl.BF16],
    # Local Q metadata.
    q_rope_cos: pl.Tensor[[RANKS_DYN, LOCAL_T_DYN, ROPE_DIM // 2], pl.FP32],
    q_rope_sin: pl.Tensor[[RANKS_DYN, LOCAL_T_DYN, ROPE_DIM // 2], pl.FP32],
    history_slots: pl.Tensor[[RANKS_DYN, HIST_DYN], pl.INT32],
    main_slots: pl.Tensor[[RANKS_DYN, MAIN_DYN], pl.INT32],
    main_map: pl.Tensor[[RANKS_DYN, MAP_DYN], pl.INT32],
    q_window_indices: pl.Tensor[[RANKS_DYN, LOCAL_T_DYN, 128], pl.INT32],
    q_request_ids: pl.Tensor[[RANKS_DYN, LOCAL_T_DYN], pl.INT32],
    index_ks: pl.Tensor[[RANKS_DYN, LOCAL_T_DYN], pl.INT32],
    index_ke: pl.Tensor[[RANKS_DYN, LOCAL_T_DYN], pl.INT32],
    index_klen: pl.Tensor[[RANKS_DYN, LOCAL_T_DYN], pl.INT32],
    q_pool_block_ids: pl.Tensor[[RANKS_DYN, LOCAL_T_DYN, INDEX_POOL_BLOCKS_DYN], pl.INT32],
    q_token_count: pl.Tensor[[RANKS_DYN, 1], pl.INT32],
    # Global KV metadata and cache.
    kv_rope_cos: pl.Tensor[[RANKS_DYN, T_DYN, ROPE_DIM // 2], pl.FP32],
    kv_rope_sin: pl.Tensor[[RANKS_DYN, T_DYN, ROPE_DIM // 2], pl.FP32],
    kv_write_slots: pl.Tensor[[RANKS_DYN, T_DYN], pl.INT64],
    kv_token_count: pl.Tensor[[RANKS_DYN, 1], pl.INT32],
    # Compressed and index caches.
    compressed_cache: pl.Tensor[[RANKS_DYN, CMP_BLOCKS_DYN, CACHE_ROWS_DYN, 1, COMPRESSED_CACHE_BYTES], pl.UINT8],
    index_cache: pl.Tensor[[RANKS_DYN, INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_CACHE_BYTES], pl.UINT8],
    index_block_table: pl.Tensor[[RANKS_DYN, B_DYN, TABLE_DYN], pl.INT32],
    kv_restore_indices: pl.Tensor[[RANKS_DYN, T_DYN], pl.INT32],
    attention_epoch: pl.Scalar[pl.INT32],
    window_cache: pl.InOut[pl.Tensor[[RANKS_DYN, ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    # Outputs.
    kv_hidden: pl.Out[pl.Tensor[[RANKS_DYN, T_DYN, D], pl.BF16]],
    output: pl.Out[pl.Tensor[[RANKS_DYN, LOCAL_T_DYN, D], pl.BF16]],
    next_residual: pl.Out[pl.Tensor[[RANKS_DYN, LOCAL_T_DYN, HC_MULT, D], pl.BF16]],
    next_post_mix: pl.Out[pl.Tensor[[RANKS_DYN, LOCAL_T_DYN, HC_MULT, 1], pl.FP32]],
    next_residual_mix: pl.Out[pl.Tensor[[RANKS_DYN, LOCAL_T_DYN, HC_MULT, HC_MULT], pl.FP32]],
    next_pre_mix: pl.Out[pl.Tensor[[RANKS_DYN, LOCAL_T_DYN, HC_MULT, 1], pl.FP32]],
    q_topk_indices: pl.Out[pl.Tensor[[RANKS_DYN, LOCAL_T_DYN, INDEX_TOPK], pl.INT32]],
):
    previous.bind_dynamic(0, RANKS_DYN)
    previous.bind_dynamic(1, LOCAL_T_DYN)
    q_pool_block_ids.bind_dynamic(2, INDEX_POOL_BLOCKS_DYN)
    kv_rope_cos.bind_dynamic(1, T_DYN)
    window_cache.bind_dynamic(1, ORI_BLOCKS_DYN)
    compressed_cache.bind_dynamic(1, CMP_BLOCKS_DYN)
    compressed_cache.bind_dynamic(2, CACHE_ROWS_DYN)
    index_cache.bind_dynamic(1, INDEX_BLOCKS_DYN)
    index_cache.bind_dynamic(2, CACHE_ROWS_DYN)
    index_block_table.bind_dynamic(1, B_DYN)
    index_block_table.bind_dynamic(2, TABLE_DYN)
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
        rank_w_index_score: pl.Tensor[[INDEX_H, D], pl.BF16] = w_index_score[rank]
        l2_prefill_c1a_reindex_cp(
            previous[rank], residual[rank], prev_post_mix[rank], prev_residual_mix[rank], pre_mix[rank],
            hc_attn_fn[rank], hc_attn_scale[rank], hc_attn_base[rank], w_attn_norm[rank],
            wq_a[rank], rank_wq_a_scale, wq_norm[rank], wq_b[rank], rank_wq_b_scale,
            wkv[rank], rank_wkv_scale, wkv_norm[rank], attn_sink[rank],
            wo_a[rank], wo_a_scale[rank], wo_b[rank], wo_b_scale[rank],
            rank_w_index_q, rank_w_index_q_scale, rank_w_index_score,
            q_rope_cos[rank], q_rope_sin[rank],
            history_slots[rank], main_slots[rank], main_map[rank], q_window_indices[rank],
            q_request_ids[rank],
            index_ks[rank], index_ke[rank], index_klen[rank],
            q_pool_block_ids[rank], q_token_count[rank],
            kv_rope_cos[rank], kv_rope_sin[rank], kv_write_slots[rank], kv_token_count[rank],
            compressed_cache[rank],
            index_cache[rank],
            index_block_table[rank],
            cp_hidden_window, cp_hidden_arrived, kv_restore_indices[rank], rank, attention_epoch,
            window_cache[rank],
            kv_hidden[rank],
            output[rank], next_residual[rank], next_post_mix[rank], next_residual_mix[rank], next_pre_mix[rank],
            q_topk_indices[rank],
            device=rank,
        )



if __name__ == "__main__":
    import argparse
    import functools
    import torch

    from config import SUPPORTED_CP_SIZES
    from golden import mapped_pool_ratio_allclose, ratio_allclose, run
    from prefill_c1a_full import golden_c1a_prefill, build_c1a_specs
    from prefill_indexer import compare_compressed_topk
    from quant import packed_cache_compare
    from pypto.ir import DistributedConfig

    from utils import parse_prefill_groups, prefill_index_validation_cases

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
    parser.add_argument("--prepare-only", action="store_true",
                        help="off-card step: compile and save inputs/golden, never dispatch to a device")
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
        prepare_only=args.prepare_only,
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
            ring_heap=PREFILL_ATTN_RING_HEAP,
        ),
        compare_fn={
            "kv_hidden": ratio_allclose(atol=1e-4, rtol=1.0 / 128),
            "next_pre_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
            "next_post_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
            "next_residual_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
            "next_residual": ratio_allclose(atol=5e-4, rtol=8e-3),
            "output": ratio_allclose(atol=1e-2, rtol=1.0 / 128),
            "window_cache": packed_cache_compare(
                mapped_pool_ratio_allclose(
                    "kv_write_slots", pool_name="window_cache",
                    mapping_shape=(len(devices), args.tokens), block_size=128, leading_rank_axis=True,
                    atol=0.0, rtol=0.0, max_error_ratio=0.01,
                ),
                mapped_pool_ratio_allclose(
                    "kv_write_slots", pool_name="window_cache scale",
                    mapping_shape=(len(devices), args.tokens), block_size=128, leading_rank_axis=True,
                    atol=0.0, rtol=0.0, max_error_ratio=0.0,
                ),
                fp4=False,
            ),
            "q_topk_indices": functools.partial(
                compare_compressed_topk, ratio=1, mode="reindex", cutoff_atol=5e-5, cutoff_rtol=0.03,
            ),
        },
    )
    for case in prefill_index_validation_cases(args, ratio=1, reindex=True):
        result = run(specs=build_c1a_specs(case, entry, mode="reindex"), **run_kwargs)
        if not result.passed:
            raise SystemExit(result.error or 1)
