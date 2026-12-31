# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""C2A full prefill."""


import functools

import pypto.language as pl
import pypto.language.distributed as pld
import torch

from config import (
    CACHE_ROWS_DYN, HIST_DYN, MAIN_DYN, INDEX_CACHE_GROUP,
    FLASH as M, RANKS_DYN, LOCAL_T_DYN, T_DYN, ORI_BLOCKS_DYN, B_DYN, TABLE_DYN, INDEX_BLOCKS_DYN,
    STATE_BLOCKS_DYN, STATE_CAPACITY, Q_START_DYN, CP_SIZE, PREFILL_ATTN_RANKS, PREFILL_MAX_TOKENS,
    WINDOW_CACHE_BYTES, CMP_BLOCKS_DYN, COMPRESSED_CACHE_BYTES, C2A_STORAGE_ROWS,
)
from compressor import (
    PREFILL_WIDE_K, PREFILL_WIDE_M, PREFILL_WIDE_N, STATE_WIDTH, c2a_compressor_project, c2a_pool_normalize,
    prefill_c2a_compressor, store_c2a_latent,
)
from input_pack import prefill_validation_bucket, pack_c2a_metadata, prepare_c2a_metadata, standalone_window_writers
from hc import build_stacked_hc_specs, golden_prefill_attention_hc, mega_mhc
from hc import (
    make_hc_inputs, golden_hc_head_norm, zero_bf16_padding,
)
from lightning_indexer import index_projection
from o_proj import o_proj, retire_prefill_signals
from prefill_indexer import (
    compare_compressed_topk, compare_prefill_output, dense_prefill_keys, dense_prefill_tile,
    golden_prefill_indexer, load_prefill_kv_native,
    publish_c2a_index_key, publish_dense_index_q, score_prefill_dense_native,
)
from prefill_cp_allgather import prefill_cp_gather_rows, prefill_cp_input_allgather
from qkv_proj_rope import (
    NATIVE_CORES,
    qa_kv_proj, prefill_q_norm, qb_proj,
    PREFILL_QKV_M_TILE, prefill_cp_window_kv, prefill_window_kv, prepare_prefill_main,
)
from quant import (
    MX_GROUP,
    pack_bf16_nz, pack_fp8_nz, pack_mx_b_scale, pack_quantized_cache, unpack_quantized_cache,
    quantize_mxfp4_cache, dequantize_mxfp4_cache,
)
from rope_tables import precompute_rope_tables, rope_row_ids
from flashmla import merge_prefill_indices, prefill_mla
from utils import (
    PrefillAttentionInputs, PrefillIndexWorkspace, heap_align, make_prefill_plan, paged_slots,
    prefill_attention_peak, prefill_batch_layout, prefill_dense_tile, prefill_dense_width, prefill_fixture_lengths,
    prefill_head_tail_rows, prefill_index_metadata, prefill_index_query_buffers, prefill_indexed_bytes,
    prefill_max_row_keys, prefill_store_tail, prefill_window_pages,
)


# model config
LOCAL_H = M.num_attention_heads
LOCAL_O_GROUPS = M.o_groups
LOCAL_O_WIDTH = M.o_groups * M.o_lora_rank

D = M.hidden_size
HEAD_DIM = M.head_dim
Q_WIDTH = LOCAL_H * HEAD_DIM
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


# tiling


@pl.jit.inline(auto_scope=False)
def c2a_workspace_rows(main_slots: pl.Tensor, index_cache: pl.Tensor, index_block_table: pl.Tensor):
    """Bound the packed KV gathers by the batch and each score row by one request."""
    max_row_keys = dense_prefill_keys(main_slots, index_cache, index_block_table)
    # C1A and C2A share the slot capacity, but C2A can address fewer keys.
    main_rows = pl.min(pl.tensor.dim(main_slots, 0), pl.tensor.dim(index_block_table, 0) * max_row_keys)
    # Direct mapping skips Index-K scoring while attention still reads the main KV.
    gather_rows = pl.max(1, main_rows * pl.cast(max_row_keys > INDEX_TOPK, pl.INDEX))
    return main_rows, gather_rows, max_row_keys


@pl.jit.inline(auto_scope=False)
def prefill_c2a_index_chunk(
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
    max_row_keys: pl.Scalar[pl.INDEX],
    published: pl.Scalar[pl.TASK_ID],
    chunk_topk_indices: pl.Tensor,
    active: pl.Scalar[pl.INT32],
    positions: pl.Tensor,
    logits_ready: pl.Scalar[pl.TASK_ID],
):
    """Native DeepInfer C2A dense index scoring for one query chunk.

    Index Q shares the quantized latent with Q-B: MX-FP8 projection, then the native RoPE + MXFP4 postprocess.
    Index weights are the unscaled BF16 head projection (DeepInfer semantics, no historical /64).
    """
    # A shape bound avoids a length reduction or a readback on long requests.
    score_ready = pl.system.task_invalid()
    logits_done = pl.system.task_invalid()
    if max_row_keys <= INDEX_TOPK:
        workers = pl.min(active, pl.system.available_aiv_count())
        # The short path no longer reads Index-K. Keep the cache publication
        # ordered before CP scratch reuse even without a score dependency.
        with pl.spmd(workers, name_hint="prefill_c2a_map_short", deps=[published]) as mapped:
            worker = pl.tile.get_block_idx()
            lanes = pl.tile.arange(0, [1, INDEX_TOPK], dtype=pl.INT32)
            for row in pl.range(worker, active, workers):
                length = pl.read(index_klen, [row])
                base = pl.read(index_ks, [row])
                selected = pl.tile.select(pl.tile.cmps(lanes, length, cmp_type=2), pl.add(lanes, base), -1)
                pl.store(selected, [row, 0], chunk_topk_indices)
        score_ready = mapped
    else:
        score_tile = dense_prefill_tile(max_row_keys, max_query_rows=8192, score_budget_mib=1024)
        prev_done = pl.system.task_invalid()
        prev2_done = logits_ready
        for start in pl.range(0, active, score_tile):
            count = pl.min(score_tile, active - start)
            end = start + count
            query, scales = publish_dense_index_q(
                qb_payload, qb_scales, w_index_q, w_index_q_scale, chunk_rope_cos, chunk_rope_sin,
                positions, start, count,
            )
            weights = pl.create_tensor([count, INDEX_H], dtype=pl.BF16)
            active_hidden = chunk_hidden[start:end, :]
            index_projection(active_hidden, w_index_score, weights, count)
            scored, select_done = score_prefill_dense_native(
                query, scales, weights, index_kv, index_kv_sf, index_ks[start:end], index_ke[start:end],
                index_klen[start:end], chunk_topk_indices[start:end, :], count, max_row_keys, prev2_done,
            )
            prev2_done = prev_done
            prev_done = select_done
            # Score chunks can finish out of submission order.
            if start == 0:
                score_ready = scored
            else:
                score_ready = pl.system.task_dummy(deps=[score_ready, scored])
        logits_done = prev_done
    return score_ready, logits_done


@pl.jit.inline(auto_scope=False)
def prefill_c2a_full(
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
    # Compressor weights.
    w_compressor_kv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    w_compressor_gate: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    w_compressor_norm: pl.Tensor[[HEAD_DIM], pl.BF16],
    # Index weights.
    w_index_k: pl.Tensor,
    w_index_norm: pl.Tensor[[INDEX_DIM], pl.BF16],
    # Index query and score weights.
    w_index_q: pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN, pl.NZ],
    w_index_q_scale: pl.Tensor[[Q_LORA // 32, INDEX_H * INDEX_DIM], pl.FP8E8M0, pl.MX_B_NN],
    w_index_score: pl.Tensor,
    history_slots: pl.Tensor[[HIST_DYN], pl.INT32],
    main_slots: pl.Tensor[[MAIN_DYN], pl.INT32],
    kv_work: pl.Tensor,
    merged_work: pl.Tensor,
    q_window_indices: pl.Tensor[[T_DYN, 128], pl.INT32],
    index_ks: pl.Tensor[[T_DYN], pl.INT32],
    index_ke: pl.Tensor[[T_DYN], pl.INT32],
    index_klen: pl.Tensor[[T_DYN], pl.INT32],
    # Global KV metadata and cache.
    kv_rope_cos: pl.Tensor,
    kv_rope_sin: pl.Tensor,
    kv_write_slots: pl.Tensor[[T_DYN], pl.INT32],
    kv_token_count: pl.Scalar[pl.INT32],
    window_cache: pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8],
    # Compressed cache publication.
    compressed_rope_cos: pl.Tensor,
    compressed_rope_sin: pl.Tensor,
    pair_metadata: pl.Tensor,
    kv_request_ids: pl.Tensor[[T_DYN], pl.INT32],
    kv_position_ids: pl.Tensor[[T_DYN], pl.INT32],
    kv_query_start: pl.Tensor[[Q_START_DYN], pl.INT32],
    state_block_table: pl.Tensor[[B_DYN, 1], pl.INT32],
    state_cache: pl.Tensor[[STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32],
    # Compressed and index caches.
    compressed_cache: pl.Tensor[[CMP_BLOCKS_DYN, CACHE_ROWS_DYN, 1, COMPRESSED_CACHE_BYTES], pl.UINT8],
    index_cache: pl.Tensor,
    index_block_table: pl.Tensor[[B_DYN, TABLE_DYN], pl.INT32],
    # Outputs.
    kv_hidden: pl.Tensor[[T_DYN, D], pl.BF16],
    output: pl.Tensor[[T_DYN, D], pl.BF16],
    q_topk_indices: pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32],
    mhc_payload: pl.Tensor,
    mhc_scales: pl.Tensor,
    index_scales: pl.Tensor,
    rope_positions: pl.Tensor,
):
    """Publish the window, compressed KV and index keys, then attend to all active queries."""
    capacity = pl.tensor.dim(kv_hidden, 0)
    main_rows, index_total_k, max_row_keys = c2a_workspace_rows(main_slots, index_cache, index_block_table)
    zero_bf16_padding(kv_hidden, kv_token_count)
    if kv_token_count > 0:
        # Small projections share the Cube cores with the index projection.
        worker_limit = pl.cast(32, pl.INDEX)
        if kv_token_count <= 1024:
            worker_limit = pl.cast(16, pl.INDEX)
        padded_rows = (capacity + 255) // 256 * 256
        projected = pl.create_tensor([padded_rows, Q_LORA + HEAD_DIM], dtype=pl.BF16)
        qa_kv_proj(
            mhc_payload, mhc_scales, wq_a, wq_a_scale, wkv, wkv_scale,
            projected, kv_token_count, NATIVE_CORES,
        )
        history_rows = pl.tensor.dim(history_slots, 0)
        main_offset = history_rows + kv_token_count
        _window = prefill_window_kv(
            window_cache, history_slots, history_rows, projected, wkv_norm, kv_rope_cos, kv_rope_sin,
            kv_write_slots, kv_token_count, kv_work, Q_LORA, pl.cast(pl.system.available_aiv_count(), pl.INDEX),
            rope_positions=rope_positions,
        )
        latent, pair_count, compressed = prefill_c2a_compressor(
            kv_hidden, w_compressor_kv, w_compressor_gate, w_compressor_norm,
            kv_query_start, kv_position_ids, kv_request_ids, state_block_table, state_cache,
            pair_metadata, compressed_rope_cos, compressed_rope_sin, compressed_cache, kv_token_count,
        )
        published = publish_c2a_index_key(
            latent, w_index_k, w_index_norm, compressed_rope_cos, compressed_rope_sin, pair_metadata[3],
            index_cache, pair_count, compressed,
            index_scales=index_scales, positions=pair_metadata[2],
        )
        _main = prepare_prefill_main(compressed_cache, main_slots, main_rows, kv_work, main_offset)

        index_kv, index_kv_sf = load_prefill_kv_native(
            main_slots, index_cache, index_total_k, sparse=False,
            index_scales=index_scales,
        )
        _latent, qb_payload, qb_scales = prefill_q_norm(
            projected, wq_norm, 0, kv_token_count, write_latent=False,
        )
        score_ready, _logits_done = prefill_c2a_index_chunk(
            qb_payload, qb_scales, kv_hidden, kv_rope_cos, kv_rope_sin,
            w_index_q, w_index_q_scale, w_index_score, index_kv, index_kv_sf,
            index_ks, index_ke, index_klen, max_row_keys, published, q_topk_indices, kv_token_count,
            positions=rope_positions, logits_ready=pl.system.task_invalid(),
        )
        # Both GEMMs need the Cube cores. Run main Q-B alongside vector TopK after scoring.
        q_rows = (kv_token_count + 255) // 256 * 256
        q = pl.create_tensor([q_rows, Q_WIDTH], dtype=pl.BF16)
        qb_proj(
            qb_payload, wq_b, qb_scales, wq_b_scale, q, kv_token_count,
            pl.tensor.dim(wq_b, 1), 0, 128, 256, 128, 32, score_ready,
        )

        _merged = merge_prefill_indices(
            merged_work, q_window_indices, q_topk_indices, main_offset, kv_token_count,
        )
        payload = pl.create_tensor([pl.max(1, kv_token_count), Q_WIDTH], dtype=pl.FP8E4M3FN)
        scale_rows = pl.max(16, (kv_token_count + 15) // 16 * 16)
        scales = pl.create_tensor([Q_WIDTH // (2 * MX_GROUP), scale_rows], dtype=pl.INT16)
        prefill_mla(
            q, merged_work, kv_work, attn_sink, kv_rope_cos, kv_rope_sin, rope_positions,
            payload, scales, kv_token_count,
        )
        o_proj(
            payload, scales, wo_a, wo_a_scale, wo_b, wo_b_scale, output, kv_token_count, prefill=True,
        )

    if kv_token_count < capacity:
        padding_workers = pl.min(capacity - kv_token_count, pl.system.available_aiv_count())
        with pl.spmd(padding_workers, name_hint="prefill_c2a_full_zero_padding"):
            worker = pl.tile.get_block_idx()
            for row in pl.range(kv_token_count + worker, capacity, padding_workers):
                output[row:row + 1, :] = pl.full([1, D], dtype=pl.BF16, value=0.0)
                q_topk_indices[row:row + 1, :] = pl.full([1, INDEX_TOPK], dtype=pl.INT32, value=-1)
    return output


@pl.jit
def l2_prefill_c2a_full(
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
    # Compressor weights.
    w_compressor_kv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    w_compressor_gate: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    w_compressor_norm: pl.Tensor[[HEAD_DIM], pl.BF16],
    # Index weights.
    w_index_k: pl.Tensor[[HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ],
    w_index_norm: pl.Tensor[[INDEX_DIM], pl.BF16],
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
    # Global KV metadata and cache.
    kv_rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    kv_rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    kv_write_slots: pl.Tensor[[T_DYN], pl.INT64],
    kv_token_count: pl.Tensor[[1], pl.INT32],
    # Compressed cache publication.
    compressed_rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    compressed_rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    compressed_write_slots: pl.Tensor[[T_DYN], pl.INT64],
    kv_request_ids: pl.Tensor[[T_DYN], pl.INT32],
    kv_position_ids: pl.Tensor[[T_DYN], pl.INT32],
    kv_query_start: pl.Tensor[[Q_START_DYN], pl.INT32],
    state_block_table: pl.Tensor[[B_DYN, 1], pl.INT32],
    index_block_table: pl.Tensor[[B_DYN, TABLE_DYN], pl.INT32],
    window_cache: pl.InOut[pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    state_cache: pl.InOut[pl.Tensor[[STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32]],
    # Compressed and index caches.
    compressed_cache: pl.InOut[pl.Tensor[[CMP_BLOCKS_DYN, CACHE_ROWS_DYN, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]],
    index_cache: pl.InOut[pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // 2], pl.UINT8]],
    index_cache_scale: pl.InOut[pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.FP8E8M0]],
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
    window_cache.bind_dynamic(0, ORI_BLOCKS_DYN)
    kv_query_start.bind_dynamic(0, Q_START_DYN)
    state_block_table.bind_dynamic(0, B_DYN)
    state_cache.bind_dynamic(0, STATE_BLOCKS_DYN)
    compressed_cache.bind_dynamic(0, CMP_BLOCKS_DYN)
    compressed_cache.bind_dynamic(1, CACHE_ROWS_DYN)
    index_cache.bind_dynamic(0, INDEX_BLOCKS_DYN)
    index_cache.bind_dynamic(1, CACHE_ROWS_DYN)
    index_cache_scale.bind_dynamic(1, CACHE_ROWS_DYN)
    index_block_table.bind_dynamic(1, TABLE_DYN)
    kv_tokenactive = pl.read(kv_token_count, [0])
    kv_work = pl.create_tensor([pl.tensor.dim(history_slots, 0) + pl.tensor.dim(kv_hidden, 0) + pl.tensor.dim(main_slots, 0), HEAD_DIM], dtype=pl.BF16)
    merged_work = pl.create_tensor([pl.tensor.dim(q_window_indices, 0), 640], dtype=pl.INT32)
    mhc_rows = pl.tensor.dim(previous, 0)
    bucket = prefill_validation_bucket(mhc_rows, kv_tokenactive, kv_tokenactive, history_slots, main_slots)
    bucket = bucket * 1315423911 + pl.cast(pl.tensor.dim(index_block_table, 1), pl.UINT64)
    bucket = bucket * 1315423911 + pl.cast(pl.tensor.dim(kv_query_start, 0), pl.UINT64)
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
    rope_positions = rope_row_ids(pl.tensor.dim(kv_rope_cos, 0))
    pair_metadata = prepare_c2a_metadata(
        kv_query_start, kv_position_ids, kv_request_ids, state_block_table, compressed_write_slots,
        rope_positions, kv_tokenactive, pl.cast(pl.tensor.dim(state_cache, 0), pl.INT32),
        pl.tensor.dim(compressed_cache, 0) * C2A_STORAGE_ROWS,
    )
    writers = standalone_window_writers(kv_write_slots, kv_tokenactive, window_cache)
    prefill_c2a_full(
        wq_a, wq_a_scale, wq_norm, wq_b, wq_b_scale,
        wkv, wkv_scale, wkv_norm, attn_sink,
        wo_a, wo_a_scale, wo_b, wo_b_scale,
        w_compressor_kv, w_compressor_gate, w_compressor_norm,
        w_index_k, w_index_norm,
        w_index_q, w_index_q_scale, w_index_score,
        history_slots, main_slots, kv_work, merged_work, q_window_indices,
        index_ks, index_ke, index_klen,
        kv_rope_cos, kv_rope_sin, writers, kv_tokenactive,
        window_cache,
        compressed_rope_cos, compressed_rope_sin, pair_metadata,
        kv_request_ids, kv_position_ids, kv_query_start,
        state_block_table, state_cache,
        compressed_cache,
        index_cache,
        index_block_table,
        kv_hidden,
        output,
        q_topk_indices,
        mhc_payload=mhc_payload, mhc_scales=mhc_scales,
        index_scales=index_cache_scale,
        rope_positions=rope_positions,
    )


@pl.jit.host
def l3_prefill_c2a_full(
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
    # Compressor weights.
    w_compressor_kv: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[D, HEAD_DIM], pl.BF16]],
    w_compressor_gate: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[D, HEAD_DIM], pl.BF16]],
    w_compressor_norm: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[HEAD_DIM], pl.BF16]],
    # Index weights.
    w_index_k: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[HEAD_DIM, INDEX_DIM], pl.BF16]],
    w_index_norm: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[INDEX_DIM], pl.BF16]],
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
    # Global KV metadata and cache.
    kv_rope_cos: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32]],
    kv_rope_sin: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32]],
    kv_write_slots: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN], pl.INT64]],
    kv_token_count: pl.Tensor[[RANKS_DYN, 1], pl.INT32],
    # Compressed cache publication.
    compressed_rope_cos: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32]],
    compressed_rope_sin: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32]],
    compressed_write_slots: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN], pl.INT64]],
    kv_request_ids: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN], pl.INT32]],
    kv_position_ids: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN], pl.INT32]],
    kv_query_start: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[Q_START_DYN], pl.INT32]],
    state_block_table: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[B_DYN, 1], pl.INT32]],
    index_block_table: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[B_DYN, TABLE_DYN], pl.INT32]],
    window_cache: pl.InOut[pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8]]],
    state_cache: pl.InOut[pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32]]],
    # Compressed and index caches.
    compressed_cache: pl.InOut[pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[CMP_BLOCKS_DYN, CACHE_ROWS_DYN, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]]],
    index_cache: pl.InOut[pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // 2], pl.UINT8]]],
    index_cache_scale: pl.InOut[pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.FP8E8M0]]],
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
        rank_w_compressor_kv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ] = w_compressor_kv[rank]
        rank_w_compressor_gate: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ] = w_compressor_gate[rank]
        rank_w_index_k: pl.Tensor[[HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ] = w_index_k[rank]
        rank_w_index_q: pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN, pl.NZ] = w_index_q[rank]
        rank_w_index_q_scale: pl.Tensor[[Q_LORA // 32, INDEX_H * INDEX_DIM], pl.FP8E8M0, pl.MX_B_NN] = w_index_q_scale[rank]
        rank_w_index_score: pl.Tensor[[D, INDEX_H], pl.BF16, pl.NZ] = w_index_score[rank]
        l2_prefill_c2a_full(
            previous[rank], residual[rank], prev_post_mix[rank], prev_residual_mix[rank], pre_mix[rank],
            hc_attn_fn[rank], hc_attn_scale[rank], hc_attn_base[rank], w_attn_norm[rank],
            wq_a[rank], rank_wq_a_scale, wq_norm[rank], wq_b[rank], rank_wq_b_scale,
            wkv[rank], rank_wkv_scale, wkv_norm[rank], attn_sink[rank],
            wo_a[rank], wo_a_scale[rank], wo_b[rank], wo_b_scale[rank],
            rank_w_compressor_kv, rank_w_compressor_gate, w_compressor_norm[rank],
            rank_w_index_k, w_index_norm[rank],
            rank_w_index_q, rank_w_index_q_scale, rank_w_index_score,
            history_slots[rank], main_slots[rank], q_window_indices[rank],
            q_request_ids[rank], index_ks[rank], index_ke[rank], index_klen[rank],
            kv_rope_cos[rank], kv_rope_sin[rank], kv_write_slots[rank], kv_token_count[rank],
            compressed_rope_cos[rank], compressed_rope_sin[rank], compressed_write_slots[rank],
            kv_request_ids[rank], kv_position_ids[rank], kv_query_start[rank],
            state_block_table[rank],
            index_block_table[rank],
            window_cache[rank],
            state_cache[rank],
            compressed_cache[rank],
            index_cache[rank], index_cache_scale[rank],
            kv_hidden[rank],
            output[rank], next_residual[rank], next_post_mix[rank], next_residual_mix[rank], next_pre_mix[rank],
            q_topk_indices[rank],
            device=rank,
        )


@pl.jit.inline(auto_scope=False)
def _c2a_tail_row(row: pl.Scalar[pl.INDEX], width: pl.Scalar[pl.INDEX], count: pl.Scalar[pl.INDEX]):
    segment = row // width
    owner = pl.min(segment, 2 * CP_SIZE - 1 - segment)
    tail_side = segment // CP_SIZE
    end = pl.min(count, (segment + 1) * width)
    return (owner * 2 + tail_side + 1) * STATE_CAPACITY - (end - row)


@pl.jit.inline(auto_scope=False)
def _prefill_c2a_compressor_cp(
    hidden: pl.Tensor[[LOCAL_T_DYN, D], pl.BF16],
    wkv: pl.Tensor,
    wgate: pl.Tensor,
    gamma: pl.Tensor,
    positions: pl.Tensor,
    state_table: pl.Tensor,
    state: pl.Tensor,
    slots: pl.Tensor,
    cos: pl.Tensor,
    sin: pl.Tensor,
    cache: pl.Tensor,
    restore: pl.Tensor[[T_DYN], pl.INT32],
    window: pld.DistributedTensor,
    arrived: pld.DistributedTensor,
    base: pl.Scalar[pl.INT32],
    rank: pl.Scalar[pl.INT32],
    tail_epoch: pl.Scalar[pl.INT32],
    pooled_epoch: pl.Scalar[pl.INT32],
    local_count: pl.Scalar[pl.INT32],
    count: pl.Scalar[pl.INT32],
    rope_positions: pl.Tensor,
):
    """Pool on the owner of each odd position; exchange predecessor and state tails losslessly."""
    global_capacity = pl.tensor.dim(restore, 0)
    width = pl.cast((count + 2 * CP_SIZE - 1) // (2 * CP_SIZE), pl.INDEX)
    max_width = (global_capacity + 2 * CP_SIZE - 1) // (2 * CP_SIZE)
    half = (max_width + 1) // 2
    head = pl.max(0, pl.min(width, count - rank * width))
    tail_count = local_count - head
    local_rows = pl.tensor.dim(hidden, 0)
    local_hidden = pl.reshape(hidden, [local_rows, D])
    values = pl.create_tensor([local_rows, HEAD_DIM], dtype=pl.FP32)
    scores = pl.create_tensor([local_rows, HEAD_DIM], dtype=pl.FP32)
    c2a_compressor_project(
        local_hidden, wkv, wgate, values, scores, local_count,
        m_tile=PREFILL_WIDE_M, n_tile=PREFILL_WIDE_N, k_tile=PREFILL_WIDE_K,
        m_group=1, weight_cache=pl.CachePolicy.DEFAULT,
    )
    local_tails = pl.create_tensor([2 * STATE_CAPACITY, 4 * HEAD_DIM], dtype=pl.BF16)
    with pl.spmd(pl.min(2 * STATE_CAPACITY, pl.system.available_aiv_count()), name_hint="c2a_pack_cp_tails"):
        worker = pl.tile.get_block_idx()
        for slot in pl.range(worker, 2 * STATE_CAPACITY, pl.tile.get_block_num()):
            row = head - STATE_CAPACITY + slot
            valid = row >= 0
            if slot >= STATE_CAPACITY:
                row = head + tail_count - 2 * STATE_CAPACITY + slot
                valid = row >= head
            if valid:
                v = pl.load(values, [row, 0], [1, HEAD_DIM])
                s = pl.load(scores, [row, 0], [1, HEAD_DIM])
                pl.store(pl.reinterpret_view(v, pl.BF16), [slot, 0], local_tails)
                pl.store(pl.reinterpret_view(s, pl.BF16), [slot, 2 * HEAD_DIM], local_tails)
            else:
                local_tails[slot:slot + 1, :] = pl.full([1, 4 * HEAD_DIM], dtype=pl.BF16, value=0.0)
    tail_storage = pl.create_tensor([CP_SIZE * 2 * STATE_CAPACITY, 4 * HEAD_DIM], dtype=pl.BF16)
    tails, tails_ready = prefill_cp_gather_rows(
        local_tails, window, arrived, tail_storage,
        base, rank, CP_SIZE * 2 * STATE_CAPACITY, tail_epoch, CP_SIZE, 4 * HEAD_DIM,
    )
    local = pl.create_tensor([2 * half, HEAD_DIM], dtype=pl.BF16)
    sr = pl.reshape(state, [pl.tensor.dim(state, 0) * STATE_CAPACITY, 2 * HEAD_DIM])
    workers = pl.max(1, pl.min(2 * half, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="c2a_cp_local_pool", deps=[tails_ready]) as pooled:
        block = pl.read(state_table, [0, 0])
        worker = pl.tile.get_block_idx()
        weight = pl.reshape(pl.load(gamma, [0], [HEAD_DIM], target_memory=pl.Mem.Vec), [HEAD_DIM])
        for pair in pl.range(worker, 2 * half, workers):
            segment = pl.cast(rank, pl.INDEX)
            local_start = pl.cast(0, pl.INDEX)
            length = head
            if pair >= half:
                segment = 2 * CP_SIZE - 1 - rank
                local_start = head
                length = tail_count
            within = (pair % half) * 2
            local_row = local_start + within
            row = segment * width + within
            result = pl.tile.full([HEAD_DIM], dtype=pl.BF16, value=0.0)
            if within < length and block >= 0 and block < pl.tensor.dim(state, 0):
                position = pl.cast(pl.read(positions, [row]), pl.INDEX)
                if position % 2 == 0:
                    within = within + 1
                    row = row + 1
                    local_row = local_row + 1
                    position = position + 1
                if within < length and position >= 0:
                    ck = pl.reshape(pl.load(values, [local_row, 0], [1, HEAD_DIM], target_memory=pl.Mem.Vec), [HEAD_DIM])
                    cs = pl.reshape(pl.load(scores, [local_row, 0], [1, HEAD_DIM], target_memory=pl.Mem.Vec), [HEAD_DIM])
                    pk = pl.create_tile([1, HEAD_DIM], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                    ps = pl.create_tile([1, HEAD_DIM], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                    if within > 0:
                        pk = pl.load(values, [local_row - 1, 0], [1, HEAD_DIM], target_memory=pl.Mem.Vec)
                        ps = pl.load(scores, [local_row - 1, 0], [1, HEAD_DIM], target_memory=pl.Mem.Vec)
                    elif row > 0:
                        source = _c2a_tail_row(row - 1, width, count)
                        pkw = pl.load(tails, [source, 0], [1, 2 * HEAD_DIM], target_memory=pl.Mem.Vec)
                        psw = pl.load(tails, [source, 2 * HEAD_DIM], [1, 2 * HEAD_DIM], target_memory=pl.Mem.Vec)
                        pk = pl.reinterpret_view(pkw, pl.FP32)
                        ps = pl.reinterpret_view(psw, pl.FP32)
                    else:
                        source = block * STATE_CAPACITY + (position - 1) % STATE_CAPACITY
                        pk = pl.load(sr, [source, 0], [1, HEAD_DIM], target_memory=pl.Mem.Vec)
                        ps = pl.load(sr, [source, HEAD_DIM], [1, HEAD_DIM], target_memory=pl.Mem.Vec)
                    result, _rotated = c2a_pool_normalize(ck, cs, pl.reshape(pk, [HEAD_DIM]), pl.reshape(ps, [HEAD_DIM]), weight)
            pl.store(pl.reshape(result, [1, HEAD_DIM]), [pair, 0], local)
    group_storage = pl.create_tensor([CP_SIZE * 2 * half, HEAD_DIM], dtype=pl.BF16)
    full, gathered = prefill_cp_gather_rows(
        local, window, arrived, group_storage,
        base, rank, CP_SIZE * 2 * half, pooled_epoch, CP_SIZE, HEAD_DIM,
    )
    latent = pl.create_tensor([global_capacity, HEAD_DIM], dtype=pl.BF16)
    flat = pl.reshape(cache, [pl.tensor.dim(cache, 0) * C2A_STORAGE_ROWS, COMPRESSED_CACHE_BYTES])
    with pl.spmd(workers, name_hint="c2a_cp_publish_pairs", deps=[gathered]) as published:
        block = pl.read(state_table, [0, 0])
        worker = pl.tile.get_block_idx()
        for row in pl.range(worker, global_capacity, workers):
            value = pl.tile.full([HEAD_DIM], dtype=pl.BF16, value=0.0)
            if row < count and block >= 0 and block < pl.tensor.dim(state, 0):
                position = pl.cast(pl.read(positions, [row]), pl.INDEX)
                if position >= 0 and position % 2 == 1:
                    segment = row // width
                    owner = pl.min(segment, 2 * CP_SIZE - 1 - segment)
                    index = (owner * 2 + segment // CP_SIZE) * half + (row % width) // 2
                    value = pl.reshape(pl.load(full, [index, 0], [1, HEAD_DIM], target_memory=pl.Mem.Vec), [HEAD_DIM])
                    target = pl.read(slots, [row])
                    if target >= 0:
                        for future in pl.range(row + 2, count, 2):
                            if pl.read(slots, [future]) == target:
                                target = pl.cast(-1, pl.INT64)
                    pl.store(pl.reshape(value, [1, HEAD_DIM]), [row, 0], latent)
                    if target >= 0:
                        rope_row = pl.cast(pl.read(rope_positions, [row]), pl.INDEX)
                        store_c2a_latent(value, cos, sin, rope_row, target, flat)
                else:
                    pl.store(pl.reshape(value, [1, HEAD_DIM]), [row, 0], latent)
            else:
                pl.store(pl.reshape(value, [1, HEAD_DIM]), [row, 0], latent)
    tail_rows = pl.min(count, STATE_CAPACITY)
    tail_workers = pl.max(1, pl.min(tail_rows, pl.system.available_aiv_count()))
    with pl.spmd(tail_workers, name_hint="c2a_cp_commit_tail", deps=[pooled, published]) as committed:
        block = pl.read(state_table, [0, 0])
        worker = pl.tile.get_block_idx()
        for offset in pl.range(worker, tail_rows, pl.tile.get_block_num()):
            row = count - 1 - offset
            position = pl.cast(pl.read(positions, [row]), pl.INDEX)
            if position >= 0 and block >= 0 and block < pl.tensor.dim(state, 0):
                source = _c2a_tail_row(row, width, count)
                words = pl.load(tails, [source, 0], [1, 4 * HEAD_DIM])
                pl.store(pl.reinterpret_view(words, pl.FP32), [block * STATE_CAPACITY + position % STATE_CAPACITY, 0], sr)
    complete = pl.system.task_dummy(deps=[committed, published])
    return latent, complete


@pl.jit.inline(auto_scope=False)
def prefill_c2a_full_cp(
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
    # Compressor weights.
    w_compressor_kv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    w_compressor_gate: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    w_compressor_norm: pl.Tensor[[HEAD_DIM], pl.BF16],
    # Index weights.
    w_index_k: pl.Tensor,
    w_index_norm: pl.Tensor[[INDEX_DIM], pl.BF16],
    # Index query and score weights.
    w_index_q: pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN, pl.NZ],
    w_index_q_scale: pl.Tensor[[Q_LORA // 32, INDEX_H * INDEX_DIM], pl.FP8E8M0, pl.MX_B_NN],
    w_index_score: pl.Tensor,
    # Local Q metadata.
    q_rope_cos: pl.Tensor,
    q_rope_sin: pl.Tensor,
    history_slots: pl.Tensor[[HIST_DYN], pl.INT32],
    main_slots: pl.Tensor[[MAIN_DYN], pl.INT32],
    kv_work: pl.Tensor,
    merged_work: pl.Tensor,
    q_window_indices: pl.Tensor[[LOCAL_T_DYN, 128], pl.INT32],
    index_ks: pl.Tensor[[LOCAL_T_DYN], pl.INT32],
    index_ke: pl.Tensor[[LOCAL_T_DYN], pl.INT32],
    index_klen: pl.Tensor[[LOCAL_T_DYN], pl.INT32],
    q_token_count: pl.Scalar[pl.INT32],
    # Global KV metadata and cache.
    kv_rope_cos: pl.Tensor,
    kv_rope_sin: pl.Tensor,
    kv_write_slots: pl.Tensor[[T_DYN], pl.INT64],
    kv_token_count: pl.Scalar[pl.INT32],
    window_cache: pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8],
    # Compressed cache publication.
    compressed_rope_cos: pl.Tensor,
    compressed_rope_sin: pl.Tensor,
    compressed_write_slots: pl.Tensor[[T_DYN], pl.INT64],
    kv_request_ids: pl.Tensor[[T_DYN], pl.INT32],
    kv_position_ids: pl.Tensor[[T_DYN], pl.INT32],
    kv_query_start: pl.Tensor[[Q_START_DYN], pl.INT32],
    state_block_table: pl.Tensor[[B_DYN, 1], pl.INT32],
    state_cache: pl.Tensor[[STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32],
    # Compressed and index caches.
    compressed_cache: pl.Tensor[[CMP_BLOCKS_DYN, CACHE_ROWS_DYN, 1, COMPRESSED_CACHE_BYTES], pl.UINT8],
    index_cache: pl.Tensor,
    index_block_table: pl.Tensor[[B_DYN, TABLE_DYN], pl.INT32],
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
    index_scales: pl.Tensor,
    q_positions: pl.Tensor,
    compressed_positions: pl.Tensor,
):
    """Exchange compressor tails, pooled rows and window KV in consecutive CP epochs."""
    capacity = pl.tensor.dim(q_hidden, 0)
    main_rows, index_total_k, max_row_keys = c2a_workspace_rows(main_slots, index_cache, index_block_table)
    main_offset = pl.tensor.dim(history_slots, 0) + kv_token_count
    padded_rows = (capacity + 255) // 256 * 256
    projected = pl.create_tensor([padded_rows, Q_LORA + HEAD_DIM], dtype=pl.BF16)
    window_ready = pl.array.create(1, pl.TASK_ID)
    cache_ready = pl.array.create(1, pl.TASK_ID)
    cache_ready[0] = pl.system.task_invalid()

    zero_bf16_padding(q_hidden, q_token_count)
    window_epoch = attention_epoch
    if kv_token_count >= CP_SIZE:
        window_epoch = pl.cast(attention_epoch + 2, pl.INT32)
        latent, compressed = _prefill_c2a_compressor_cp(
            q_hidden, w_compressor_kv, w_compressor_gate, w_compressor_norm, kv_position_ids, state_block_table,
            state_cache, compressed_write_slots, compressed_rope_cos, compressed_rope_sin, compressed_cache,
            kv_restore_indices, cp_hidden_window, cp_hidden_arrived, cp_group_base, cp_rank,
            attention_epoch, attention_epoch + 1, q_token_count, kv_token_count,
            rope_positions=compressed_positions,
        )
        index_ready = publish_c2a_index_key(
            latent, w_index_k, w_index_norm, compressed_rope_cos, compressed_rope_sin, compressed_write_slots,
            index_cache, kv_token_count, compressed,
            index_scales=index_scales,
            positions=compressed_positions,
        )
        cache_ready[0] = index_ready
    elif kv_token_count > 0:
        # The small compressor path uses a full request in one rank's row order.
        kv_capacity = pl.tensor.dim(kv_write_slots, 0)
        global_hidden = pl.create_tensor([kv_capacity, D], dtype=pl.BF16)
        restored, _full_ready = prefill_cp_input_allgather(
            q_hidden, cp_hidden_window, cp_hidden_arrived, kv_restore_indices, global_hidden,
            cp_group_base, cp_rank, attention_epoch, CP_SIZE, D,
        )
        window_epoch = pl.cast(attention_epoch + 1, pl.INT32)
        # Fewer than CP_SIZE tokens remain. One aligned tile covers all possible carry-in pairs.
        pair_metadata = pl.create_tensor([4, (CP_SIZE + 7) // 8 * 8], dtype=pl.INT32)
        _prepared = pack_c2a_metadata(
            kv_query_start, kv_position_ids, kv_request_ids, state_block_table, compressed_write_slots,
            compressed_positions, kv_token_count, pl.cast(pl.tensor.dim(state_cache, 0), pl.INT32),
            pl.tensor.dim(compressed_cache, 0) * C2A_STORAGE_ROWS, pair_metadata,
        )
        full_latent, pair_count, full_published = prefill_c2a_compressor(
            restored, w_compressor_kv, w_compressor_gate, w_compressor_norm,
            kv_query_start, kv_position_ids, kv_request_ids, state_block_table, state_cache,
            pair_metadata, compressed_rope_cos, compressed_rope_sin, compressed_cache, kv_token_count,
        )
        full_index_ready = publish_c2a_index_key(
            full_latent, w_index_k, w_index_norm, compressed_rope_cos, compressed_rope_sin,
            pair_metadata[3], index_cache, pair_count, full_published,
            index_scales=index_scales, positions=pair_metadata[2],
        )
        cache_ready[0] = full_index_ready
    if q_token_count > 0:
        qa_kv_proj(
            mhc_payload, mhc_scales, wq_a, wq_a_scale, wkv, wkv_scale,
            projected, q_token_count, NATIVE_CORES,
        )
    gathered = prefill_cp_window_kv(
        projected, q_token_count, capacity, wkv_norm, q_rope_cos, q_rope_sin,
        kv_write_slots, kv_token_count, history_slots, window_cache, kv_work,
        cp_hidden_window, cp_hidden_arrived, kv_restore_indices, cp_group_base, cp_rank, window_epoch,
        rope_positions=q_positions,
    )
    window_ready[0] = gathered

    if kv_token_count > 0:
        _main = prepare_prefill_main(compressed_cache, main_slots, main_rows, kv_work, main_offset)

    if q_token_count > 0:
        index_kv, index_kv_sf = load_prefill_kv_native(
            main_slots, index_cache, index_total_k, sparse=False,
            index_scales=index_scales,
        )
        query_tile = dense_prefill_tile(max_row_keys, max_query_rows=1024, score_budget_mib=512)
        prev_done = pl.system.task_invalid()
        prev2_done = pl.system.task_invalid()
        for start in pl.range(0, q_token_count, query_tile):
            active = pl.min(query_tile, q_token_count - start)
            end = start + active
            q_rows = (active + 255) // 256 * 256
            q = pl.create_tensor([q_rows, Q_WIDTH], dtype=pl.BF16)
            _latent, qb_payload, qb_scales = prefill_q_norm(projected, wq_norm, start, active, write_latent=False)
            if kv_token_count >= CP_SIZE:
                qb_proj(
                    qb_payload, wq_b, qb_scales, wq_b_scale, q, active, pl.tensor.dim(wq_b, 1), 0,
                    128, 256, 128, 24, pl.system.task_invalid(),
                )
            else:
                qb_proj(
                    qb_payload, wq_b, qb_scales, wq_b_scale, q, active, pl.tensor.dim(wq_b, 1), 0,
                    128, 256, 128, 32, pl.system.task_invalid(),
                )

            cos = q_rope_cos
            sin = q_rope_sin
            chunk_positions = q_positions[start:start + active]
            topk = q_topk_indices[start:end, :]
            _score_ready, logits_done = prefill_c2a_index_chunk(
                qb_payload, qb_scales, q_hidden[start:end, :], cos, sin,
                w_index_q, w_index_q_scale, w_index_score, index_kv, index_kv_sf,
                index_ks[start:end], index_ke[start:end], index_klen[start:end],
                max_row_keys, cache_ready[0], topk, active,
                positions=chunk_positions, logits_ready=prev2_done,
            )
            prev2_done = prev_done
            prev_done = logits_done
            indices = merged_work[start:end, :]
            _merged = merge_prefill_indices(indices, q_window_indices[start:end, :], topk, main_offset, active)
            payload = pl.create_tensor([pl.max(1, active), Q_WIDTH], dtype=pl.FP8E4M3FN)
            scale_rows = pl.max(16, (active + 15) // 16 * 16)
            scales = pl.create_tensor([Q_WIDTH // (2 * MX_GROUP), scale_rows], dtype=pl.INT16)
            prefill_mla(
                q, indices, kv_work, attn_sink,
                cos, sin, chunk_positions, payload, scales, active,
            )
            _output, _projected_done = o_proj(
                payload, scales, wo_a, wo_a_scale, wo_b, wo_b_scale,
                output[start:end, :], active, prefill=True,
            )

    if q_token_count < capacity:
        # Empty ranks retire the window only after both cache publications are ordered.
        padding_workers = pl.min(capacity - q_token_count, pl.system.available_aiv_count())
        with pl.spmd(padding_workers, name_hint="prefill_c2a_full_cp_zero_padding", deps=[window_ready[0], cache_ready[0]]):
            worker = pl.tile.get_block_idx()
            for row in pl.range(q_token_count + worker, capacity, padding_workers):
                output[row:row + 1, :] = pl.full([1, D], dtype=pl.BF16, value=0.0)
                q_topk_indices[row:row + 1, :] = pl.full([1, INDEX_TOPK], dtype=pl.INT32, value=-1)
    return output, window_epoch


@pl.jit
def l2_prefill_c2a_full_cp(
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
    # Compressor weights.
    w_compressor_kv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    w_compressor_gate: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    w_compressor_norm: pl.Tensor[[HEAD_DIM], pl.BF16],
    # Index weights.
    w_index_k: pl.Tensor[[HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ],
    w_index_norm: pl.Tensor[[INDEX_DIM], pl.BF16],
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
    q_token_count: pl.Tensor[[1], pl.INT32],
    # Global KV metadata and cache.
    kv_rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    kv_rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    kv_write_slots: pl.Tensor[[T_DYN], pl.INT64],
    kv_token_count: pl.Tensor[[1], pl.INT32],
    # Compressed cache publication.
    compressed_rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    compressed_rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    compressed_write_slots: pl.Tensor[[T_DYN], pl.INT64],
    kv_request_ids: pl.Tensor[[T_DYN], pl.INT32],
    kv_position_ids: pl.Tensor[[T_DYN], pl.INT32],
    kv_query_start: pl.Tensor[[Q_START_DYN], pl.INT32],
    state_block_table: pl.Tensor[[B_DYN, 1], pl.INT32],
    index_block_table: pl.Tensor[[B_DYN, TABLE_DYN], pl.INT32],
    # CP communication and row restoration.
    cp_hidden_window: pld.DistributedTensor[[PREFILL_MAX_TOKENS, D], pl.BF16],
    cp_hidden_arrived: pld.DistributedTensor[[CP_SIZE, 1], pl.INT32],
    kv_restore_indices: pl.Tensor[[T_DYN], pl.INT32],
    global_rank: pl.Scalar[pl.INT32],
    attention_epoch: pl.Scalar[pl.INT32],
    window_cache: pl.InOut[pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    state_cache: pl.InOut[pl.Tensor[[STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32]],
    # Compressed and index caches.
    compressed_cache: pl.InOut[pl.Tensor[[CMP_BLOCKS_DYN, CACHE_ROWS_DYN, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]],
    index_cache: pl.InOut[pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // 2], pl.UINT8]],
    index_cache_scale: pl.InOut[pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.FP8E8M0]],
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
    kv_rope_cos.bind_dynamic(0, T_DYN)
    window_cache.bind_dynamic(0, ORI_BLOCKS_DYN)
    kv_query_start.bind_dynamic(0, Q_START_DYN)
    state_block_table.bind_dynamic(0, B_DYN)
    state_cache.bind_dynamic(0, STATE_BLOCKS_DYN)
    compressed_cache.bind_dynamic(0, CMP_BLOCKS_DYN)
    compressed_cache.bind_dynamic(1, CACHE_ROWS_DYN)
    index_cache.bind_dynamic(0, INDEX_BLOCKS_DYN)
    index_cache.bind_dynamic(1, CACHE_ROWS_DYN)
    index_cache_scale.bind_dynamic(1, CACHE_ROWS_DYN)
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
    bucket = bucket * 1315423911 + pl.cast(pl.tensor.dim(kv_query_start, 0), pl.UINT64)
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
    q_positions = rope_row_ids(pl.tensor.dim(q_rope_cos, 0))
    compressed_positions = rope_row_ids(pl.tensor.dim(compressed_rope_cos, 0))
    _attn, _window_epoch = prefill_c2a_full_cp(
        kv_hidden, wq_a, wq_a_scale, wq_norm, wq_b, wq_b_scale, wkv, wkv_scale, wkv_norm, attn_sink,
        wo_a, wo_a_scale, wo_b, wo_b_scale, w_compressor_kv, w_compressor_gate, w_compressor_norm,
        w_index_k, w_index_norm, w_index_q, w_index_q_scale, w_index_score,
        q_rope_cos, q_rope_sin, history_slots, main_slots, kv_work, merged_work,
        q_window_indices, index_ks, index_ke, index_klen, q_tokenactive,
        kv_rope_cos, kv_rope_sin, kv_write_slots, kv_tokenactive, window_cache,
        compressed_rope_cos, compressed_rope_sin, compressed_write_slots,
        kv_request_ids, kv_position_ids, kv_query_start, state_block_table, state_cache,
        compressed_cache, index_cache, index_block_table,
        cp_hidden_window, cp_hidden_arrived, kv_restore_indices, cp_group_base, cp_rank, attention_epoch,
        output, q_topk_indices,
        mhc_payload=mhc_payload, mhc_scales=mhc_scales,
        index_scales=index_cache_scale,
        q_positions=q_positions, compressed_positions=compressed_positions,
    )
    retire_prefill_signals(output, cp_hidden_arrived, cp_group_base, cp_rank, group_size=CP_SIZE, projected=True)


@pl.jit.host
def l3_prefill_c2a_full_cp(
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
    # Compressor weights.
    w_compressor_kv: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[D, HEAD_DIM], pl.BF16]],
    w_compressor_gate: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[D, HEAD_DIM], pl.BF16]],
    w_compressor_norm: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[HEAD_DIM], pl.BF16]],
    # Index weights.
    w_index_k: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[HEAD_DIM, INDEX_DIM], pl.BF16]],
    w_index_norm: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[INDEX_DIM], pl.BF16]],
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
    q_token_count: pl.Tensor[[RANKS_DYN, 1], pl.INT32],
    # Global KV metadata and cache.
    kv_rope_cos: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32]],
    kv_rope_sin: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32]],
    kv_write_slots: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN], pl.INT64]],
    kv_token_count: pl.Tensor[[RANKS_DYN, 1], pl.INT32],
    # Compressed cache publication.
    compressed_rope_cos: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32]],
    compressed_rope_sin: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32]],
    compressed_write_slots: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN], pl.INT64]],
    kv_request_ids: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN], pl.INT32]],
    kv_position_ids: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN], pl.INT32]],
    kv_query_start: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[Q_START_DYN], pl.INT32]],
    state_block_table: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[B_DYN, 1], pl.INT32]],
    index_block_table: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[B_DYN, TABLE_DYN], pl.INT32]],
    kv_restore_indices: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN], pl.INT32]],
    attention_epoch: pl.Scalar[pl.INT32],
    window_cache: pl.InOut[pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8]]],
    state_cache: pl.InOut[pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32]]],
    # Compressed and index caches.
    compressed_cache: pl.InOut[pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[CMP_BLOCKS_DYN, CACHE_ROWS_DYN, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]]],
    index_cache: pl.InOut[pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // 2], pl.UINT8]]],
    index_cache_scale: pl.InOut[pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.FP8E8M0]]],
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
        rank_w_compressor_kv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ] = w_compressor_kv[rank]
        rank_w_compressor_gate: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ] = w_compressor_gate[rank]
        rank_w_index_k: pl.Tensor[[HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ] = w_index_k[rank]
        rank_w_index_q: pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN, pl.NZ] = w_index_q[rank]
        rank_w_index_q_scale: pl.Tensor[[Q_LORA // 32, INDEX_H * INDEX_DIM], pl.FP8E8M0, pl.MX_B_NN] = w_index_q_scale[rank]
        rank_w_index_score: pl.Tensor[[D, INDEX_H], pl.BF16, pl.NZ] = w_index_score[rank]
        l2_prefill_c2a_full_cp(
            previous[rank], residual[rank], prev_post_mix[rank], prev_residual_mix[rank], pre_mix[rank],
            hc_attn_fn[rank], hc_attn_scale[rank], hc_attn_base[rank], w_attn_norm[rank],
            wq_a[rank], rank_wq_a_scale, wq_norm[rank], wq_b[rank], rank_wq_b_scale,
            wkv[rank], rank_wkv_scale, wkv_norm[rank], attn_sink[rank],
            wo_a[rank], wo_a_scale[rank], wo_b[rank], wo_b_scale[rank],
            rank_w_compressor_kv, rank_w_compressor_gate, w_compressor_norm[rank],
            rank_w_index_k, w_index_norm[rank],
            rank_w_index_q, rank_w_index_q_scale, rank_w_index_score,
            q_rope_cos[rank], q_rope_sin[rank],
            history_slots[rank], main_slots[rank], q_window_indices[rank],
            q_request_ids[rank], index_ks[rank], index_ke[rank], index_klen[rank], q_token_count[rank],
            kv_rope_cos[rank], kv_rope_sin[rank], kv_write_slots[rank], kv_token_count[rank],
            compressed_rope_cos[rank], compressed_rope_sin[rank], compressed_write_slots[rank],
            kv_request_ids[rank], kv_position_ids[rank], kv_query_start[rank],
            state_block_table[rank],
            index_block_table[rank],
            cp_hidden_window, cp_hidden_arrived, kv_restore_indices[rank], rank, attention_epoch,
            window_cache[rank],
            state_cache[rank],
            compressed_cache[rank],
            index_cache[rank], index_cache_scale[rank],
            kv_hidden[rank],
            output[rank], next_residual[rank], next_post_mix[rank], next_residual_mix[rank], next_pre_mix[rank],
            q_topk_indices[rank],
            device=rank,
        )


def golden_c2a_prefill(tensors, *, mode="full"):
    """Evaluate complete requests and scatter reference outputs to CP ranks."""
    from compressor import golden_c2a_compressor
    from lightning_indexer import golden_index_key
    from o_proj import golden_o_proj
    from quant import quantize_mxfp8_upward_reference
    from qkv_proj_rope import golden_window_workspace, golden_qkv_proj_rope, golden_rope_interleave
    from quant import quantize_mxfp8_cache
    from flashmla import golden_gather_sparse_attention
    from quant import _publish_quantized_cache

    if mode not in ('full', 'reuse'):
        raise ValueError(f"unsupported C2A mode: {mode}")
    ranks, tokens = tensors["kv_write_slots"].shape[:2]
    for base in range(0, ranks, CP_SIZE):
        active = int(tensors["kv_token_count"][base, 0])
        rows = prefill_head_tail_rows([active], CP_SIZE)
        hc_input = torch.zeros(tokens, M.hc_mult, M.hidden_size)
        hc_pre_mix = torch.zeros(tokens, M.hc_mult)
        local_fields = {}
        for name in ("q_window_indices", "q_request_ids", "index_klen", "q_gathered_indices", "index_ks"):
            if name in tensors:
                local_fields[name] = tensors[name].new_zeros((tokens, *tensors[name].shape[2:]))
        for cp_rank, indices in enumerate(rows):
            rank, count = base + cp_rank, indices.numel()
            hc_input[indices.long()] = tensors["hc_input"][rank, :count]
            hc_pre_mix[indices.long()] = tensors["hc_pre_mix"][rank, :count]
            for name, value in local_fields.items():
                value[indices.long()] = tensors[name][rank, :count]
        hidden = golden_hc_head_norm(hc_input, hc_pre_mix, tensors["w_attn_norm"][base])
        output = torch.zeros(tokens, M.hidden_size, dtype=torch.bfloat16)
        result = {}
        if active:
            a = {name: value[base] for name, value in tensors.items() if isinstance(value, torch.Tensor) and value.ndim > 0}
            x = hidden[:active]
            cos, sin = a["kv_rope_cos"][:active], a["kv_rope_sin"][:active]
            query, window_kv, query_latent = golden_qkv_proj_rope(
                x, a["wq_a"], a["wq_a_scale"], a["wq_norm"], a["wq_b"], a["wq_b_scale"],
                a["wkv"], a["wkv_scale"], a["wkv_norm"], cos, sin, sequential_query=True,
                mhc_quantized_input=quantize_mxfp8_upward_reference(x),
            )
            window, window_scale = unpack_quantized_cache(a["window_cache"], False)
            window, window_scale = _publish_quantized_cache(
                window, window_scale, window_kv, a["kv_write_slots"][:active], quantize_mxfp8_cache,
            )
            compressed, compressed_scale = unpack_quantized_cache(a["compressed_cache"], True)
            index, index_scale = a.get("index_cache"), a.get("index_cache_scale")
            topk = local_fields.get("q_gathered_indices")
            if topk is not None:
                topk = topk[:active]
            if mode == "full":
                state = a["state_cache"].clone()
                latent, publish_mask = golden_c2a_compressor(
                    x, a["kv_query_start"], a["kv_position_ids"][:active], a["kv_request_ids"][:active],
                    a["state_block_table"], state, a["w_compressor_kv"], a["w_compressor_gate"], a["w_compressor_norm"],
                )
                result["state_cache"] = state
                slots = a["compressed_write_slots"][:active].masked_fill(~publish_mask, -1)
                compressed_cos = a["compressed_rope_cos"][:active]
                compressed_sin = a["compressed_rope_sin"][:active]
                rope_width = compressed_cos.shape[-1] * 2
                tail = golden_rope_interleave(latent[..., -rope_width:], compressed_cos, compressed_sin)
                rotated = torch.cat((latent[..., :-rope_width], tail), dim=-1)
                compressed, compressed_scale = _publish_quantized_cache(
                    compressed, compressed_scale, rotated, slots,
                    lambda value: quantize_mxfp4_cache(value, 16, "e4m3", round_to_even=False),
                )
                keys = golden_index_key(latent, a["w_index_k"], a["w_index_norm"], compressed_cos, compressed_sin)
                index, index_scale = _publish_quantized_cache(
                    index, index_scale, keys, slots,
                    lambda value: quantize_mxfp4_cache(value, 32, "e8m0", round_to_even=True),
                )
            if mode != "reuse":
                keys = dequantize_mxfp4_cache(index, index_scale, 32, "e8m0").to(query.dtype)
                _, topk = golden_prefill_indexer(
                    x, query_latent, local_fields["q_request_ids"][:active], keys, a["index_block_table"],
                    local_fields["index_klen"][:active], a["w_index_q"], a["w_index_q_scale"], a["w_index_score"],
                    cos, sin, ks=local_fields["index_ks"][:active], c2a=True, topk=INDEX_TOPK,
                )
            # Map gathered IDs through the same slot plan used to build the attention workspace.
            physical_topk = torch.where(topk >= 0, a["main_slots"][topk.clamp_min(0).long()], -1)
            attn_out = golden_gather_sparse_attention(
                query, local_fields["q_window_indices"][:active], golden_window_workspace(a["window_cache"], a["history_slots"], window_kv),
                physical_topk, pack_quantized_cache(compressed, compressed_scale), a["attn_sink"], compressed_keys=INDEX_TOPK,
            )
            projected = golden_o_proj(
                attn_out, cos, sin, a["wo_a"], a["wo_b"], a["wo_b_scale"],
                wo_a_scale=a["wo_a_scale"], output_dtype=torch.float32, sequential_projection=True,
            )
            output[:active] = projected.bfloat16()
            result.update(
                window_cache=window, window_cache_scale=window_scale,
                compressed_cache=compressed, compressed_cache_scale=compressed_scale,
                index_cache=index, index_cache_scale=index_scale, topk_indices=topk,
            )
        projection = output
        for cp_rank, indices in enumerate(rows):
            rank = base + cp_rank
            tensors["kv_hidden"][rank].zero_()
            tensors["kv_hidden"][rank, :indices.numel()] = hidden[indices.long()]
            tensors["attention_projection"][rank].zero_()
            tensors["attention_projection"][rank, :indices.numel()] = projection[indices.long()]
            for name in ("window_cache", "compressed_cache", "index_cache", "index_cache_scale", "state_cache"):
                if name not in tensors or name not in result or result[name] is None:
                    continue
                reference = result[name]
                if name in ("window_cache", "compressed_cache"):
                    reference = pack_quantized_cache(reference, result[name + "_scale"])
                tensors[name][rank].view(torch.uint8).copy_(reference.view(torch.uint8))
            if mode != "reuse":
                tensors["q_topk_indices"][rank].fill_(-1)
                if active:
                    tensors["q_topk_indices"][rank, :indices.numel()] = result["topk_indices"][indices.long()]


def build_c2a_specs(args, entry, *, mode="full"):
    """Build C2A operands and lazy DP/CP fixtures for all supported modes."""
    import math

    from golden import ScalarSpec, TensorSpec
    from quant import quantize_o_projection_weight, quantize_mxfp8_cache, quantize_mxfp8_upward_reference
    from utils import packed_query_lengths, window_metadata

    if mode not in ("full", "reuse"):
        raise ValueError(f"unsupported C2A mode: {mode}")
    query_lengths, starts = prefill_batch_layout(args)
    counts = [sum(group) for group in query_lengths]
    rows = [prefill_head_tail_rows([active], CP_SIZE) for active in counts]
    tokens = args.tokens
    ranks = CP_SIZE * args.dp
    local_tokens = tokens if CP_SIZE == 1 else max(1, max(r.numel() for group in rows for r in group))
    if local_tokens * CP_SIZE > PREFILL_MAX_TOKENS:
        raise ValueError("padded CP gather exceeds PREFILL_MAX_TOKENS")
    fixture_lengths = [prefill_fixture_lengths(group, tokens) for group in query_lengths]
    window_pages = max(prefill_window_pages(ns, ps) for ns, ps in zip(fixture_lengths, starts))
    max_end = max(p + n for ps, ns in zip(starts, fixture_lengths) for p, n in zip(ps, ns))
    table_pages = max(1, (max_end // 2 + 63) // 64)
    requests = max(map(len, query_lengths))
    batch = requests
    compressed_pages = requests * table_pages + 1

    history_capacity = max(1, max(sum(min(prefix, 127) for n, prefix in zip(group, ps) if n) for group, ps in zip(query_lengths, starts)))
    main_capacity = max(1, max(sum((n + prefix) // 2 for n, prefix in zip(group, ps) if n) for group, ps in zip(query_lengths, starts)))
    values = {}

    def initialize(name):
        if not values:
            shards = []
            for dp_rank, active in enumerate(counts):
                lengths = query_lengths[dp_rank]
                seed = args.seed + dp_rank * CP_SIZE
                case = args.case
                query_lens = prefill_fixture_lengths(lengths, tokens)
                start_pos = starts[dp_rank]
                generator = torch.Generator().manual_seed(seed + 3000)
                input_requests = len(query_lens)
                if input_requests < 1 or tokens < 1:
                    raise ValueError('requests and tokens must be positive')
                gen = torch.Generator().manual_seed(seed)

                def rand(*shape):
                    return torch.randn(*shape, generator=gen)

                def weight(k, n):
                    payload, scales = quantize_mxfp8_upward_reference(rand(n, k) / math.sqrt(k))
                    return (payload.T.contiguous(), pack_mx_b_scale(scales.T.contiguous()).view(torch.float8_e8m0fnu))
                qa, qas = weight(D, Q_LORA)
                qb, qbs = weight(Q_LORA, LOCAL_H * HEAD_DIM)
                kv, kvs = weight(D, HEAD_DIM)
                ob, obs = quantize_o_projection_weight(rand(D, LOCAL_O_WIDTH) / math.sqrt(LOCAL_O_WIDTH))
                qa = pack_fp8_nz(qa)
                qb = pack_fp8_nz(qb)
                kv = pack_fp8_nz(kv)
                inputs = dict(
                    wq_a=qa, wq_a_scale=qas, q_norm_weight=(rand(Q_LORA) * 0.1 + 1).to(torch.bfloat16),
                    wq_b=qb, wq_b_scale=qbs,
                    wkv=kv, wkv_scale=kvs, kv_norm_weight=(rand(HEAD_DIM) * 0.1 + 1).to(torch.bfloat16),
                    attn_sink=rand(LOCAL_H) * 2,
                )
                wo_a = (rand(LOCAL_O_GROUPS, O_LORA, O_GROUP_IN) / math.sqrt(O_GROUP_IN)).to(torch.bfloat16)
                inputs["wo_a"], inputs["wo_a_scale"] = quantize_o_projection_weight(wo_a)
                inputs.update(wo_b=ob, wo_b_scale=obs)
                gen = torch.Generator().manual_seed(seed + 1000)
                input_lengths = torch.tensor(packed_query_lengths(tokens, input_requests, query_lens), dtype=torch.int64)
                prefixes = torch.tensor(start_pos, dtype=torch.int64)
                ids = torch.repeat_interleave(torch.arange(input_requests), input_lengths)
                positions = torch.cat([torch.arange(int(p), int(p + n)) for p, n in zip(prefixes, input_lengths)])
                logical_capacity = int((prefixes + input_lengths + 129).max()) // 128 + 1
                table = torch.full((input_requests, logical_capacity), -1, dtype=torch.int32)
                mappings = []
                for request, (prefix, length) in enumerate(zip(prefixes.tolist(), input_lengths.tolist())):
                    start = max(0, prefix - 127) // 128
                    end = (prefix + length + 128) // 128
                    mappings.extend(((request, block) for block in range(start, end + 1)))
                input_pages = torch.randperm(len(mappings) + 1, generator=gen)[:len(mappings)]
                for (request, block), page in zip(mappings, input_pages):
                    table[request, block] = page
                slots, indices, _ = window_metadata(positions, ids, table)
                if slots.unique().numel() != tokens:
                    raise ValueError("prefill fixture slots must be unique")
                for row, (request, position) in enumerate(zip(ids.tolist(), positions.tolist())):
                    history = list(range(max(0, position - 127), position + 1))
                    expected = [int(table[request, p // 128]) * 128 + p % 128 for p in history]
                    if indices[row, :len(expected)].tolist() != expected or not (indices[row, len(expected):] == -1).all():
                        raise ValueError("prefill fixture indices do not match the paged window")
                cache_values = torch.randn(len(mappings) + 1, 128, 1, HEAD_DIM, generator=gen).bfloat16()
                cache, scales = quantize_mxfp8_cache(cache_values)
                inputs.update(window_slots=slots, window_indices=indices, window_cache=pack_quantized_cache(cache, scales))
                inputs.update(make_hc_inputs(tokens, seed + 2000, case))
                for source, target in (
                    ("x_hc", "hc_input"), ("pre_mix", "hc_pre_mix"), ("attn_norm_weight", "w_attn_norm"),
                    ("q_norm_weight", "wq_norm"), ("kv_norm_weight", "wkv_norm"),
                    ("window_slots", "kv_write_slots"), ("window_indices", "q_window_indices"),
                ):
                    inputs[target] = inputs.pop(source)
                positions = torch.cat([torch.arange(p, p + n, dtype=torch.int32) for p, n in zip(start_pos, query_lens)])
                request_ids = torch.arange(input_requests, dtype=torch.int32)
                request_ids = torch.repeat_interleave(request_ids, torch.tensor(query_lens))
                compressed_lengths = (positions + 1) // 2
                input_table_pages = max(1, (max(p + n for p, n in zip(start_pos, query_lens)) // 2 + 63) // 64)
                pages = input_requests * input_table_pages + 1
                table = torch.randperm(pages, generator=generator)[:input_requests * input_table_pages].int()
                table = table.reshape(input_requests, input_table_pages)
                cos, sin = precompute_rope_tables(max(start_pos) + tokens + 1, compressed_attention=True)
                inputs["kv_rope_cos"], inputs["kv_rope_sin"] = cos[positions.long()], sin[positions.long()]
                complete = (positions + 1) % 2 == 0
                compressed_positions = (positions + 1 - 2).clamp_min(0).long()
                inputs["compressed_rope_cos"] = cos[compressed_positions].masked_fill(~complete[:, None], 1)
                inputs["compressed_rope_sin"] = sin[compressed_positions].masked_fill(~complete[:, None], 0)
                inputs["compressed_write_slots"] = paged_slots(positions, request_ids, table, 64, 2, True)
                inputs["q_request_ids"] = request_ids
                inputs["kv_request_ids"], inputs["kv_position_ids"] = request_ids, positions
                inputs["kv_query_start"] = torch.tensor([0, *torch.tensor(query_lens).cumsum(0).tolist()], dtype=torch.int32)
                inputs["index_block_table"] = table
                compressed = torch.randn(pages, 64, 1, M.head_dim, generator=generator).bfloat16()
                payload, scales = quantize_mxfp4_cache(compressed, 16, "e4m3")
                inputs["compressed_cache"] = pack_quantized_cache(payload, scales)
                index = torch.randn(pages, 64, 1, M.index_head_dim, generator=generator).bfloat16()
                inputs["index_cache"], scales = quantize_mxfp4_cache(index, 32, "e8m0")
                inputs["index_cache_scale"] = scales.view(torch.float8_e8m0fnu)
                for weight_name, inn, out in (
                    ("w_compressor_kv", M.hidden_size, M.head_dim), ("w_compressor_gate", M.hidden_size, M.head_dim),
                    ("w_index_k", M.head_dim, M.index_head_dim), ("w_index_score", M.hidden_size, M.index_n_heads),
                ):
                    weight = (torch.randn(inn, out, generator=generator) / inn**0.5).bfloat16()
                    if weight_name == "w_compressor_kv":
                        compressor_kv = weight
                    if weight_name == "w_compressor_gate":
                        compressor_gate = weight
                    inputs[weight_name] = pack_bf16_nz(weight)
                inputs["w_compressor_norm"] = torch.ones(M.head_dim, dtype=torch.bfloat16)
                inputs["w_index_norm"] = torch.ones(M.index_head_dim, dtype=torch.bfloat16)
                index_q = torch.randn(M.q_lora_rank, M.index_n_heads * M.index_head_dim, generator=generator)
                inputs["w_index_q"] = pack_fp8_nz((index_q / M.q_lora_rank**0.5).to(torch.float8_e4m3fn))
                scale_codes = torch.full((M.q_lora_rank // 32, M.index_n_heads * M.index_head_dim), 127, dtype=torch.uint8)
                inputs["w_index_q_scale"] = pack_mx_b_scale(scale_codes).view(torch.float8_e8m0fnu)
                inputs["state_block_table"] = torch.arange(1, input_requests + 1, dtype=torch.int32).reshape(input_requests, 1)
                inputs["state_cache"] = torch.zeros(input_requests + 1, STATE_CAPACITY, M.head_dim * 2)
                for request, prefix in enumerate(start_pos):
                    if prefix % 2:
                        pending = torch.randn(1, M.hidden_size, generator=generator).bfloat16().float()
                        slot = (prefix - 1) % STATE_CAPACITY
                        inputs["state_cache"][request + 1, slot, :M.head_dim] = pending @ compressor_kv.float()
                        inputs["state_cache"][request + 1, slot, M.head_dim:] = pending @ compressor_gate.float()
                selected = torch.full((tokens, M.index_topk), -1, dtype=torch.int32)
                for row, length in enumerate(compressed_lengths.tolist()):
                    selected[row, :min(length, M.index_topk)] = torch.arange(min(length, M.index_topk), dtype=torch.int32)

                shapes = {
                    "window_cache": (window_pages, *inputs["window_cache"].shape[1:]),
                    "compressed_cache": (compressed_pages, *inputs["compressed_cache"].shape[1:]),
                    "index_cache": (compressed_pages, *inputs["index_cache"].shape[1:]),
                    "index_cache_scale": (compressed_pages, *inputs["index_cache_scale"].shape[1:]),
                    "index_block_table": (batch, table_pages),
                    "state_block_table": (batch, 1),
                    "state_cache": (batch + 1, STATE_CAPACITY, M.head_dim * 2),
                }
                for key, shape in shapes.items():
                    value = inputs[key]
                    fill = -1 if key.endswith(("table", "ids")) else 0
                    dtype = value.dtype
                    if dtype == torch.float8_e8m0fnu:
                        value = value.view(torch.uint8)
                    padded = value.new_full(shape, fill)
                    padded[tuple(slice(0, n) for n in value.shape)] = value
                    inputs[key] = padded.view(dtype)
                ends = torch.tensor(lengths, dtype=torch.int32).cumsum(0)
                inputs["kv_query_start"] = torch.full((batch + 1,), active, dtype=torch.int32)
                inputs["kv_query_start"][0] = 0
                inputs["kv_query_start"][1:len(lengths) + 1] = ends
                plan = make_prefill_plan(inputs["q_window_indices"], query_lengths[dp_rank], starts[dp_rank],
                                         history_capacity, inputs["index_block_table"], 2,
                                         main_capacity, compressed_pages * 64)
                inputs["q_window_indices"], inputs["history_slots"], inputs["main_slots"] = plan
                ks, ke, klen = prefill_index_metadata(lengths, start_pos, 2, tokens)
                inputs["index_ks"], inputs["index_ke"], inputs["index_klen"] = ks, ke, klen
                inputs["q_gathered_indices"] = torch.where(selected >= 0, selected + ks[:, None], -1)
                inputs["kv_token_count"] = torch.tensor([active], dtype=torch.int32)
                inputs["kv_write_slots"] = prefill_store_tail(inputs["kv_write_slots"], query_lengths[dp_rank])
                inputs["compressed_write_slots"][active:] = -1
                rows = prefill_head_tail_rows([active], CP_SIZE)
                restore = torch.full((tokens,), -1, dtype=torch.int32)
                for rank, indices in enumerate(rows):
                    restore[indices.long()] = rank * local_tokens + torch.arange(indices.numel(), dtype=torch.int32)
                inputs["kv_restore_indices"] = restore
                inputs["q_rope_cos"], inputs["q_rope_sin"] = inputs["kv_rope_cos"], inputs["kv_rope_sin"]
                for indices in rows:
                    shard = dict(inputs)
                    shard["q_token_count"] = torch.tensor([indices.numel()], dtype=torch.int32)
                    for key, value in inputs.items():
                        if key not in ("hc_input", "hc_pre_mix", "index_ks", "index_ke", "index_klen") and not key.startswith("q_"):
                            continue
                        fill = 17 if key == "hc_input" else -1 if key.endswith(("indices", "ids")) else 0
                        if key in ("q_rope_cos", "q_rope_sin"):
                            fill = float("nan")
                        out = value.new_full((local_tokens, *value.shape[1:]), fill)
                        out[:indices.numel()] = value[indices.long()]
                        shard[key] = out
                    shards.append(shard)
            for key in dict.fromkeys((*entry.param_names, "hc_input", "hc_pre_mix")):
                if key not in shards[0]:
                    continue
                dtype = shards[0][key].dtype
                pieces = [s[key] for s in shards]
                if dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu):
                    pieces = [v.view(torch.uint8) for v in pieces]
                values[key] = torch.stack(pieces).view(dtype)
        return values[name].clone()

    bf, fp, mx = torch.bfloat16, torch.float8_e4m3fn, torch.float8_e8m0fnu
    specs = [
        TensorSpec("hc_input", [ranks, local_tokens, HC_MULT, D], torch.float32),
        TensorSpec("hc_pre_mix", [ranks, local_tokens, HC_MULT], torch.float32),
        TensorSpec("hc_attn_fn", [ranks, MIX_HC, HC_DIM], torch.float32),
        TensorSpec("hc_attn_scale", [ranks, 3], torch.float32),
        TensorSpec("hc_attn_base", [ranks, MIX_HC], torch.float32),
        TensorSpec("w_attn_norm", [ranks, D], bf),
        TensorSpec("wq_a", [ranks, D, Q_LORA], fp),
        TensorSpec("wq_a_scale", [ranks, D // 32, Q_LORA], mx),
        TensorSpec("wq_norm", [ranks, Q_LORA], bf),
        TensorSpec("wq_b", [ranks, Q_LORA, LOCAL_H * HEAD_DIM], fp),
        TensorSpec("wq_b_scale", [ranks, Q_LORA // 32, LOCAL_H * HEAD_DIM], mx),
        TensorSpec("wkv", [ranks, D, HEAD_DIM], fp),
        TensorSpec("wkv_scale", [ranks, D // 32, HEAD_DIM], mx),
        TensorSpec("wkv_norm", [ranks, HEAD_DIM], bf),
        TensorSpec("attn_sink", [ranks, LOCAL_H], torch.float32),
        TensorSpec("wo_a", [ranks, LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], fp),
        TensorSpec("wo_a_scale", [ranks, LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], torch.int16),
        TensorSpec("wo_b", [ranks, D, LOCAL_O_WIDTH], fp),
        TensorSpec("wo_b_scale", [ranks, LOCAL_O_WIDTH // 64, D], torch.int16),
        TensorSpec("w_compressor_kv", [ranks, D, HEAD_DIM], bf),
        TensorSpec("w_compressor_gate", [ranks, D, HEAD_DIM], bf),
        TensorSpec("w_compressor_norm", [ranks, HEAD_DIM], bf),
        TensorSpec("w_index_k", [ranks, HEAD_DIM, INDEX_DIM], bf),
        TensorSpec("w_index_norm", [ranks, INDEX_DIM], bf),
        TensorSpec("w_index_q", [ranks, Q_LORA, INDEX_H * INDEX_DIM], fp),
        TensorSpec("w_index_q_scale", [ranks, Q_LORA // 32, INDEX_H * INDEX_DIM], mx),
        TensorSpec("w_index_score", [ranks, D, INDEX_H], bf),
        TensorSpec("q_rope_cos", [ranks, local_tokens, ROPE_DIM // 2], torch.float32),
        TensorSpec("q_rope_sin", [ranks, local_tokens, ROPE_DIM // 2], torch.float32),
        TensorSpec("history_slots", [ranks, history_capacity], torch.int32),
        TensorSpec("main_slots", [ranks, main_capacity], torch.int32),
        TensorSpec("q_window_indices", [ranks, local_tokens, 128], torch.int32),
        TensorSpec("q_request_ids", [ranks, local_tokens], torch.int32),
        TensorSpec("index_ks", [ranks, local_tokens], torch.int32),
        TensorSpec("index_ke", [ranks, local_tokens], torch.int32),
        TensorSpec("index_klen", [ranks, local_tokens], torch.int32),
        # The input name distinguishes gathered rows from legacy physical-slot snapshots.
        TensorSpec("q_gathered_indices", [ranks, local_tokens, INDEX_TOPK], torch.int32),
        TensorSpec("q_token_count", [ranks, 1], torch.int32),
        TensorSpec("kv_rope_cos", [ranks, tokens, ROPE_DIM // 2], torch.float32),
        TensorSpec("kv_rope_sin", [ranks, tokens, ROPE_DIM // 2], torch.float32),
        TensorSpec("kv_write_slots", [ranks, tokens], torch.int64),
        TensorSpec("kv_token_count", [ranks, 1], torch.int32),
        TensorSpec("window_cache", [ranks, window_pages, 128, 1, WINDOW_CACHE_BYTES], torch.uint8),
        TensorSpec("compressed_rope_cos", [ranks, tokens, ROPE_DIM // 2], torch.float32),
        TensorSpec("compressed_rope_sin", [ranks, tokens, ROPE_DIM // 2], torch.float32),
        TensorSpec("compressed_write_slots", [ranks, tokens], torch.int64),
        TensorSpec("kv_request_ids", [ranks, tokens], torch.int32),
        TensorSpec("kv_position_ids", [ranks, tokens], torch.int32),
        TensorSpec("kv_query_start", [ranks, requests + 1], torch.int32),
        TensorSpec("state_block_table", [ranks, requests, 1], torch.int32),
        TensorSpec("state_cache", [ranks, requests + 1, STATE_CAPACITY, STATE_WIDTH], torch.float32),
        TensorSpec("compressed_cache", [ranks, compressed_pages, 64, 1, COMPRESSED_CACHE_BYTES], torch.uint8),
        TensorSpec("index_cache", [ranks, compressed_pages, 64, 1, INDEX_DIM // 2], torch.uint8),
        TensorSpec("index_cache_scale", [ranks, compressed_pages, 64, 1, INDEX_DIM // INDEX_CACHE_GROUP], mx),
        TensorSpec("index_block_table", [ranks, requests, table_pages], torch.int32),
        TensorSpec("kv_restore_indices", [ranks, tokens], torch.int32),
        TensorSpec("kv_hidden", [ranks, local_tokens, D], bf),
        TensorSpec("hc_output", [ranks, local_tokens, HC_MULT, D], torch.float32),
        TensorSpec("hc_next_pre_mix", [ranks, local_tokens, HC_MULT], torch.float32),
        TensorSpec("q_topk_indices", [ranks, local_tokens, INDEX_TOPK], torch.int32),
    ]
    outputs = {"kv_hidden", "hc_output", "hc_next_pre_mix", "q_topk_indices"}
    for spec in specs:
        # L2 reads these counts on the host before launching its kernels.
        if spec.name not in {"q_token_count", "kv_token_count"}:
            spec.resident = "stacked"
        if spec.name not in outputs:
            spec.init_value = lambda name=spec.name: initialize(name)
    specs.append(ScalarSpec("attention_epoch", torch.int32, 1, compile_runtime=True, benchmark_step=None))
    by_name = {spec.name: spec for spec in specs}
    if "previous" in entry.param_names:
        return build_stacked_hc_specs(specs, entry.param_names, args.seed)
    return [by_name[name] for name in entry.param_names]


def _compressor_bytes(local, current, count):
    if not count:
        return 0
    latent = heap_align(current * HEAD_DIM * 2)
    keys = heap_align(current * INDEX_DIM * 2)
    if CP_SIZE == 1 or count < CP_SIZE:
        # Small CP groups restore the full hidden input before projecting values and gates.
        gather = 0
        if CP_SIZE > 1:
            gather = heap_align(local * CP_SIZE * D * 2) + heap_align(current * D * 2)
        return gather + 2 * heap_align(current * HEAD_DIM * 4) + latent + keys
    # cp_compress_c2 projects locally and exchanges two pooled half-chunks plus state tails.
    half = (current + 4 * CP_SIZE - 1) // (4 * CP_SIZE)
    pooled = heap_align(2 * half * HEAD_DIM * 2) + heap_align(CP_SIZE * 2 * half * HEAD_DIM * 2)
    tails = (1 + CP_SIZE) * heap_align(2 * STATE_CAPACITY * 4 * HEAD_DIM * 2)
    return 2 * heap_align(local * HEAD_DIM * 4) + tails + pooled + latent + keys


def _cp1_scores(plan, active, max_row_keys, index_q, gather, positions, mhc):
    """Score tiles share two BF16 buffers. Q-B waits for scoring, merge waits for TopK."""
    projected = plan.buffer(prefill_index_query_buffers(active)[0], index_q)
    tile = prefill_dense_tile(max_row_keys, max_query_rows=8192, score_budget_mib=1024)
    packs, scores, selections = [], [], []
    for start in range(0, active, tile):
        chunk = min(tile, active - start)
        pack = plan.task(index_q, positions)
        weights = plan.task(mhc)
        ready = (selections[-2],) if len(selections) >= 2 else ()
        score = plan.task(gather, pack, weights, *ready)
        select = plan.task(score)
        projected.add(pack)
        _, scale_bytes, query_bytes, weight_bytes = prefill_index_query_buffers(chunk)
        plan.buffer(scale_bytes, pack, score)
        plan.buffer(query_bytes, pack, score)
        plan.buffer(weight_bytes, weights, score)
        plan.buffer(chunk * prefill_dense_width(max_row_keys) * 2, score, select)
        packs.append(pack)
        scores.append(score)
        selections.append(select)
    return packs, scores, selections


def _cp_index_bytes(chunk, keys):
    if keys <= INDEX_TOPK:
        return 0, 0, 0
    projected, scales, payload, weights = prefill_index_query_buffers(chunk)
    logits = heap_align(chunk * prefill_dense_width(keys) * 2)
    return scales + payload + weights + projected, 0, logits


def _c2a_gather_rows(keys, max_row_keys, requests):
    """Count Index-K rows consumed by scoring, excluding unused shared slots."""
    return min(keys, requests * max_row_keys) if max_row_keys > INDEX_TOPK else 0


def c2a_encoder_workspace(active, keys, max_row_keys, requests, live_buffers):
    """Place dense CP1 scores and Q alongside the forward's persistent buffers."""
    from utils import PrefillWorkspace, _mx_bytes

    plan = PrefillWorkspace()
    live = plan.task()
    for size in live_buffers:
        plan.buffer(size, live)
    # The encoder supplies positions and hidden states independently of the gather.
    entry = plan.task()
    gather = plan.task()
    count = _c2a_gather_rows(keys, max_row_keys, requests)
    key_users = plan.buffer(count * (INDEX_DIM // 2), gather)
    scale_users = plan.buffer(count * 4, gather)
    _, scores, _ = _cp1_scores(plan, active, max_row_keys, plan.task(entry), gather, entry, entry)
    key_users.update(scores)
    scale_users.update(scores)
    # Q can reuse the end of an earlier score tile if the tail leaves enough room.
    rows = heap_align(active, PREFILL_QKV_M_TILE)
    plan.buffer(rows * Q_WIDTH * 2, plan.task(*scores))
    return _mx_bytes(rows, Q_LORA) + plan.span()


def c2a_full_workspace(local, current, count, active, keys, max_row_keys, requests):
    compressor = _compressor_bytes(local, current, count)
    if CP_SIZE == 1:
        # Dense encoder scoring is budgeted separately with the overlapping Engram lookups.
        return prefill_attention_peak(local, local, count, full_rows=active, indexed=compressor)
    # c2a_workspace_rows keeps one scratch row even when direct mapping skips scoring.
    gather_rows = max(1, _c2a_gather_rows(keys, max_row_keys, requests))
    indexed = prefill_indexed_bytes(
        active, gather_rows, prefill_dense_tile(max_row_keys), _cp_index_bytes,
        max_row_keys=max_row_keys, compressor=compressor, reusable_depth=2,
    )
    return prefill_attention_peak(local, local, count, indexed=indexed)


def _c2a_publication(plan, inputs, count):
    """Plan the compact compressor used by CP1 and requests shorter than the CP group."""
    requests = inputs.by_name["index_block_table"].shape[1]
    cache_rows = inputs.by_name["compressed_cache"].shape[1] * C2A_STORAGE_ROWS
    capacity = inputs.current
    if CP_SIZE == 1:
        positions, position_users = plan.positions, plan.position_users
        source, window = plan.mhc, plan.window
        pair_capacity = min(capacity, (capacity + requests) // 2)
    else:
        # Short CP restores the full hidden input, then reuses the receive window for KV.
        positions = plan.task()
        position_users = plan.buffer(inputs.global_positions, positions)
        send = plan.task(plan.mhc)
        gather = plan.task(send)
        source = plan.task(gather)
        plan.buffer(inputs.local * CP_SIZE * D * 2, gather, source)
        window = plan.cp_window(count, gather)
        pair_capacity = CP_SIZE
    offsets = plan.task()
    owners = plan.task(offsets, positions)
    metadata = plan.task(owners)
    position_users.add(owners)
    plan.buffer((requests + 1) * 4, offsets, owners)
    plan.buffer(cache_rows * 4, offsets, owners, metadata)

    compress = plan.task(source)
    if CP_SIZE > 1:
        plan.buffer(capacity * D * 2, source, compress)
    pool = plan.task(compress, metadata)
    commit = plan.task(pool)
    normalize = plan.task(commit)
    project = plan.task(normalize)
    publish = plan.task(project)
    plan.kv_users.add(plan.task(normalize, window))
    plan.buffer(4 * heap_align(pair_capacity, 8) * 4, owners, metadata, pool, normalize, publish)
    for _ in range(2):  # FP32 values and gates
        plan.buffer(capacity * HEAD_DIM * 4, compress, pool, commit)
    # Pooling and Index-K only need completed pairs and possible carry-in rows.
    pairs = min(count, (count + requests) // 2)
    pair_bytes = heap_align(pairs, 8) * HEAD_DIM * 2
    plan.buffer(pair_bytes, pool, normalize)
    plan.buffer(pair_bytes, normalize, project)
    plan.buffer(heap_align(pairs, 64) * INDEX_DIM * 2, project, publish)
    return publish


def _c2a_cp_publication(plan, inputs, count):
    """CP exchanges state tails, pooled pairs and window KV in successive epochs."""
    positions = plan.task()
    compress = plan.task(plan.mhc)
    pack = plan.task(compress)
    send_tails = plan.task(pack)
    tails = plan.task(send_tails)
    pool = plan.task(tails)
    send_pairs = plan.task(pool)
    gather = plan.task(send_pairs)
    publish = plan.task(gather, positions)
    commit = plan.task(publish)
    project = plan.task(publish)
    ready = plan.task(project, commit)

    plan.buffer(inputs.global_positions, positions, publish, ready)
    for _ in range(2):  # FP32 values and gates
        plan.buffer(inputs.local * HEAD_DIM * 4, compress, pack, pool)
    tail_bytes = 2 * STATE_CAPACITY * 4 * HEAD_DIM * 2
    plan.buffer(tail_bytes, pack, send_tails)
    plan.buffer(CP_SIZE * tail_bytes, tails, pool, commit)
    half = (inputs.current + 4 * CP_SIZE - 1) // (4 * CP_SIZE)
    pair_bytes = 2 * half * HEAD_DIM * 2
    plan.buffer(pair_bytes, pool, send_pairs)
    plan.buffer(CP_SIZE * pair_bytes, gather, publish)
    plan.buffer(inputs.current * HEAD_DIM * 2, publish, project)
    plan.buffer(heap_align(count, 64) * INDEX_DIM * 2, project, ready)
    history = plan.cp_window(count, gather)
    plan.kv_users.add(plan.task(publish, history))
    return ready


def _c2a_cp_span(inputs, count, active, max_row_keys, gather_rows):
    """CP projects Q-B and Index-Q independently for each local query tile."""
    plan = PrefillIndexWorkspace(inputs)
    if count < CP_SIZE:
        published = _c2a_publication(plan, inputs, count)
    else:
        published = _c2a_cp_publication(plan, inputs, count)
    plan.prepare_queries(published, gather_rows=gather_rows if active else 0)
    tile = prefill_dense_tile(max_row_keys)
    prev_done = prev2_done = ()
    for start in range(0, active, tile):
        chunk = min(tile, active - start)
        plan.query(chunk)
        if not gather_rows:
            mapped = plan.task(published)
            plan.attention(chunk, plan.qb, plan.q_users, mapped)
            continue
        score, select = plan.score(chunk, *prev2_done)
        prev2_done, prev_done = prev_done, (select,)
        plan.buffer(chunk * prefill_dense_width(max_row_keys) * 2, score, select)
        plan.output(chunk, score, select)
    return plan.span()


def _c2a_full_span(inputs, active, max_row_keys, gather_rows, output_rows):
    """Plan the CP1 standalone graph, including the score dependency of Q-B."""
    plan = PrefillIndexWorkspace(inputs)
    published = _c2a_publication(plan, inputs, active)
    plan.prepare_queries(published, gather_rows=gather_rows)
    # CP1 allocates MLA scratch before current_kv, then MLA scales. All three
    # can tie at 1024 bytes per row, so HBG needs this allocation order.
    scratch_users = plan.reserve_mla_scratch(active)
    plan.buffer(active * HEAD_DIM * 2, plan.window, plan.publish)
    norm = plan.task(plan.qa)
    plan.projection.add(norm)
    rows = heap_align(active, PREFILL_QKV_M_TILE)
    payload = plan.buffer(rows * Q_LORA, norm)
    scales = plan.buffer(rows * (Q_LORA // MX_GROUP), norm)
    if gather_rows:
        # Q-B waits for all scores. The merge also waits for every TopK selection.
        index_q = plan.task(norm)
        payload.add(index_q)
        scales.add(index_q)
        packs, scores, selections = _cp1_scores(
            plan, active, max_row_keys, index_q, plan.gather, plan.positions, plan.mhc,
        )
        plan.position_users.update(packs)
        plan.key_users.update(scores)
        plan.scale_users.update(scores)
    else:
        mapped = plan.task(published)
        scores = selections = [mapped]
    qb = plan.task(norm, *scores)
    payload.add(qb)
    scales.add(qb)
    query = plan.buffer(rows * Q_WIDTH * 2, qb)
    plan.attention(active, qb, query, *selections, output_rows=output_rows, scratch_users=scratch_users)
    return plan.span()


def prefill_c2a_full_ring_heap(specs, args):
    inputs = PrefillAttentionInputs(specs, args, "main_slots", "index_cache", "index_block_table", "compressed_cache")
    max_row_keys = prefill_max_row_keys(inputs.by_name)
    requests = inputs.by_name["index_block_table"].shape[-2]
    gather_rows = _c2a_gather_rows(inputs.keys, max_row_keys, requests)
    peak = 0
    for count, active in inputs.workloads:
        if CP_SIZE == 1 and active:
            # The cluster count is known only at dispatch. Mixed O projection sizes
            # its buffers from active rows, staged O projection from the full output.
            # Plan both layouts because allocation size also determines placement order.
            for output_rows in {active, inputs.by_name["output"].shape[1]}:
                peak = max(peak, _c2a_full_span(inputs, active, max_row_keys, gather_rows, output_rows))
            continue
        if CP_SIZE > 1 and count:
            peak = max(peak, _c2a_cp_span(inputs, count, active, max_row_keys, gather_rows))
            continue
        work = c2a_full_workspace(inputs.local, inputs.current, count, active, inputs.keys, max_row_keys, requests)
        peak = max(peak, inputs.entry + inputs.writers + inputs.owners + work)
    return inputs.indexed_heap(peak)


if __name__ == "__main__":
    import argparse

    from config import SUPPORTED_CP_SIZES
    from golden import mapped_pool_ratio_allclose, ratio_allclose, run
    from quant import packed_cache_compare
    from pypto.ir import DistributedConfig

    from utils import check_prefill_heaps, parse_prefill_groups, prefill_index_validation_cases

    parser = argparse.ArgumentParser(description="DeepSeek V4.1 prefill C2A full")
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a5"], default="a5")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("-d", "--device", type=lambda value: [int(part) for part in value.split(",")], help="comma-separated device IDs")
    parser.add_argument("--cp", type=int, default=CP_SIZE, choices=SUPPORTED_CP_SIZES)
    parser.add_argument("--dp", type=int, default=1, choices=[1, 2, 4, 8])
    parser.add_argument("--tokens", type=int, default=128)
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
    entry = l3_prefill_c2a_full if CP_SIZE == 1 else l3_prefill_c2a_full_cp
    run_kwargs = dict(
        a5_default_runtime="host_build_graph",
        fn=entry,
        golden_fn=lambda tensors: golden_prefill_attention_hc(tensors, functools.partial(golden_c2a_prefill, mode="full")),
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

    def compare_outputs(mapping_shape):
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
            "compressed_cache": packed_cache_compare(
                mapped_pool_ratio_allclose(
                    "compressed_write_slots", pool_name="compressed_cache",
                    mapping_shape=mapping_shape, block_size=64, leading_rank_axis=True,
                    atol=0.0, rtol=0.0, max_error_ratio=0.01,
                ),
                mapped_pool_ratio_allclose(
                    "compressed_write_slots", pool_name="compressed_cache scale",
                    mapping_shape=mapping_shape, block_size=64, leading_rank_axis=True,
                    atol=0.0, rtol=0.0, max_error_ratio=0.01,
                ),
                fp4=True,
            ),
            "index_cache": mapped_pool_ratio_allclose(
                "compressed_write_slots", pool_name="index_cache",
                mapping_shape=mapping_shape, block_size=64, leading_rank_axis=True,
                atol=0.0, rtol=0.0, max_error_ratio=0.01,
            ),
            "index_cache_scale": mapped_pool_ratio_allclose(
                "compressed_write_slots", pool_name="index_cache_scale",
                mapping_shape=mapping_shape, block_size=64, leading_rank_axis=True,
                atol=0.0, rtol=0.0, max_error_ratio=0.0,
            ),
            "state_cache": ratio_allclose(atol=1e-3, rtol=1e-3),
            "q_topk_indices": functools.partial(
                compare_compressed_topk, ratio=2, mode="full", cutoff_atol=5e-5, cutoff_rtol=0.03,
            ),
        }

    def launch(case):
        specs = build_c2a_specs(case, entry, mode="full")
        return specs, dict(run_kwargs["config"], ring_heap=prefill_c2a_full_ring_heap(specs, case))

    check_prefill_heaps(args, launch, (
        (4096, [9] * 63, 29758, (1,) * 4),
        (4096, [9] * 63, 29759, (2, 1, 1, 1)),
        # On 16-row boundaries the MLA scales also tie with scratch and current_kv.
        (4096, [9] * 64, 29304, (1,) * 4),
        (4096, [8] * 74, 25300, (2, 1, 1, 1)),
        (8192, [4096, 4096], 47617, (1,) * 4), (8192, [4096, 4096], 47618, (2, 1, 1, 1)),
        # C2A allocates Index-K after MegaMHC even when their payload sizes tie.
        (10432, [30] * 20 + [22], [80702] * 20 + [64699], (2, 1, 1, 1)),
        (10432, [30] * 20 + [22], [80702] * 20 + [64700], (1,) * 4),
        (32768, [8] * 8, 149135, (1,) * 4),
        (32768, [8] * 8, 149136, (2, 1, 1, 1)),
        (32768, [64], 131008, (1,) * 4),
        (32768, [6144], 65536, (2, 1, 1, 1)),
    ))
    check_prefill_heaps(args, launch, (
        (32768, [1], 994351, (1,) * 4), (32768, [8193], 123393, (1,) * 4),
        # Score tiles can reuse their storage after the previous TopK in the same slot.
        (32768, [8193], 141313, (1,) * 4),
        (32768, [8193], 231936, (1,) * 4), (32768, [8193], 231937, (2, 1, 1, 1)),
    ), cp=2)
    for case in prefill_index_validation_cases(args, ratio=2):
        specs, run_kwargs["config"] = launch(case)
        result = run(
            specs=specs,
            compare_fn=compare_outputs((len(devices), case.tokens)),
            **run_kwargs,
        )
        if not result.passed:
            raise SystemExit(result.error or 1)
