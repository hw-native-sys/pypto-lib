# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""C1A reuse prefill."""


import pypto.language as pl
import pypto.language.distributed as pld

from config import (
    CACHE_ROWS_DYN, HIST_DYN, MAIN_DYN, MAP_DYN,
    FLASH as M, RANKS_DYN, LOCAL_T_DYN, T_DYN, ORI_BLOCKS_DYN,
    CP_SIZE, PREFILL_MAX_TOKENS, WINDOW_CACHE_BYTES, CMP_BLOCKS_DYN, COMPRESSED_CACHE_BYTES,
)
from flashmla import merge_prefill_indices, prefill_mla
from prefill_cp_allgather import prefill_cp_input_allgather
from qkv_proj_rope import (
    NATIVE_CORES, PREFILL_KV_M_TILE, PREFILL_KV_N_TILE, PREFILL_KV_K_TILE,
    PREFILL_KV_MAX_WORKERS, PREFILL_KV_PREFETCH_FOUR_PANELS,
    qkv_quant, fused_qa_window_kv_proj, qa_proj, kv_proj, prefill_q_norm, _qb_prefill_projection,
    init_cp_window_projection, prefill_cp_window_kv, prefill_window_kv, prepare_prefill_main,
)
from quant import MX_GROUP
from o_proj import mx_o_projection, retire_prefill_signals
from hc import golden_prefill_attention_hc, mega_mhc, zero_bf16_padding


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
INDEX_TOPK = M.index_topk
Q_WIDTH = LOCAL_H * HEAD_DIM


# tiling
Q_TILE = 1024
ATTENTION_TILE = 2048
CP_ATTENTION_TILE = 512


@pl.jit.inline(auto_scope=False)
def prefill_c1a_reuse(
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
    history_slots: pl.Tensor[[HIST_DYN], pl.INT32],
    kv_work: pl.Tensor,
    merged_work: pl.Tensor,
    # Global KV metadata and cache.
    kv_rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    kv_rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    kv_write_slots: pl.Tensor[[T_DYN], pl.INT64],
    kv_token_count: pl.Scalar[pl.INT32],
    window_cache: pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8],
    # Outputs.
    kv_hidden: pl.Tensor[[T_DYN, D], pl.BF16],
    output: pl.Tensor[[T_DYN, D], pl.BF16],
):
    """Project Q and window KV and attend to the previously selected main KV rows."""
    capacity = pl.tensor.dim(kv_hidden, 0)
    zero_bf16_padding(kv_hidden, kv_token_count)
    if kv_token_count > 0:
        q_rows = (kv_token_count + 255) // 256 * 256
        projected = pl.create_tensor([q_rows, Q_LORA + HEAD_DIM], dtype=pl.BF16)
        qkv_payload, qkv_scales, _rows = qkv_quant(kv_hidden, kv_token_count, row_tile=256)
        fused_qa_window_kv_proj(
            qkv_payload, qkv_scales, wq_a, wq_a_scale, wkv, wkv_scale,
            projected, kv_token_count, 32,
        )
        history_rows = pl.tensor.dim(history_slots, 0)
        _window = prefill_window_kv(
            window_cache, history_slots, history_rows, projected, wkv_norm,
            kv_rope_cos, kv_rope_sin, kv_write_slots, kv_token_count, kv_work, Q_LORA, pl.system.available_aiv_count(),
        )

        # Reuse Q and the MLA payload only after the preceding O projection completes.
        q = pl.create_tensor([pl.min(q_rows, ATTENTION_TILE), Q_WIDTH], dtype=pl.BF16)
        payload = pl.create_tensor([pl.min(kv_token_count, ATTENTION_TILE), Q_WIDTH], dtype=pl.FP8E4M3FN)
        chunk_done = pl.system.task_invalid()
        for start in pl.range(0, kv_token_count, ATTENTION_TILE):
            rows = pl.min(ATTENTION_TILE, kv_token_count - start)
            end = start + rows
            _latent, qb_payload, qb_scales = prefill_q_norm(projected, wq_norm, start, rows, write_latent=False)
            query = _qb_prefill_projection(
                qb_payload, wq_b, qb_scales, wq_b_scale, q, rows, Q_WIDTH, 0,
                128, 256, 128, 32, 4, chunk_done,
            )

            indices = merged_work[start:end, :]
            chunk_payload = payload[0:rows, :]
            scale_rows = (rows + 15) // 16 * 16
            scales = pl.create_tensor([Q_WIDTH // (2 * MX_GROUP), scale_rows], dtype=pl.INT16)
            prefill_mla(
                query[0:rows, :], indices, kv_work, attn_sink,
                kv_rope_cos[start:end, :], kv_rope_sin[start:end, :], chunk_payload, scales, rows,
            )
            _output, projection_done = mx_o_projection(
                chunk_payload, scales, wo_a, wo_a_scale, wo_b, wo_b_scale,
                output[start:end, :], rows, prefill=True,
            )
            chunk_done = projection_done

    if kv_token_count < capacity:
        padding_workers = pl.min(capacity - kv_token_count, pl.system.available_aiv_count())
        with pl.spmd(padding_workers, name_hint="prefill_c1a_reuse_zero_padding"):
            worker = pl.tile.get_block_idx()
            for row in pl.range(kv_token_count + worker, capacity, padding_workers):
                output[row:row + 1, :] = pl.full([1, D], dtype=pl.BF16, value=0.0)
    return output


@pl.jit
def l2_prefill_c1a_reuse(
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
    history_slots: pl.Tensor[[HIST_DYN], pl.INT32],
    main_slots: pl.Tensor[[MAIN_DYN], pl.INT32],
    main_map: pl.Tensor[[MAP_DYN], pl.INT32],
    q_window_indices: pl.Tensor[[T_DYN, 128], pl.INT32],
    q_compressed_indices: pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32],
    # Global KV metadata and cache.
    kv_rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    kv_rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    kv_write_slots: pl.Tensor[[T_DYN], pl.INT64],
    kv_token_count: pl.Tensor[[1], pl.INT32],
    # Compressed and index caches.
    compressed_cache: pl.Tensor[[CMP_BLOCKS_DYN, CACHE_ROWS_DYN, 1, COMPRESSED_CACHE_BYTES], pl.UINT8],
    window_cache: pl.InOut[pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    # Outputs.
    kv_hidden: pl.Out[pl.Tensor[[T_DYN, D], pl.BF16]],
    output: pl.Out[pl.Tensor[[T_DYN, D], pl.BF16]],
    next_residual: pl.Out[pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16]],
    next_post_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]],
    next_residual_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32]],
    next_pre_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]],
):
    previous.bind_dynamic(0, T_DYN)
    window_cache.bind_dynamic(0, ORI_BLOCKS_DYN)
    compressed_cache.bind_dynamic(0, CMP_BLOCKS_DYN)
    compressed_cache.bind_dynamic(1, CACHE_ROWS_DYN)
    active = pl.read(kv_token_count, [0])
    window_rows = pl.tensor.dim(history_slots, 0) + pl.tensor.dim(kv_hidden, 0)
    kv_work = pl.create_tensor([window_rows + pl.tensor.dim(main_slots, 0), HEAD_DIM], dtype=pl.BF16)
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
    main_offset = pl.tensor.dim(history_slots, 0) + active
    if active > 0:
        _main = prepare_prefill_main(compressed_cache, main_slots, pl.tensor.dim(main_slots, 0), kv_work, main_offset)
    if active > 0:
        _merged = merge_prefill_indices(
            merged_work, q_window_indices, q_compressed_indices, main_map, main_offset, active,
        )
    prefill_c1a_reuse(
        wq_a, wq_a_scale, wq_norm, wq_b, wq_b_scale,
        wkv, wkv_scale, wkv_norm, attn_sink,
        wo_a, wo_a_scale, wo_b, wo_b_scale,
        history_slots, kv_work, merged_work,
        kv_rope_cos, kv_rope_sin, kv_write_slots, active,
        window_cache,
        kv_hidden, output,
    )



@pl.jit.host
def l3_prefill_c1a_reuse(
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
    history_slots: pl.Tensor[[RANKS_DYN, HIST_DYN], pl.INT32],
    main_slots: pl.Tensor[[RANKS_DYN, MAIN_DYN], pl.INT32],
    main_map: pl.Tensor[[RANKS_DYN, MAP_DYN], pl.INT32],
    q_window_indices: pl.Tensor[[RANKS_DYN, T_DYN, 128], pl.INT32],
    q_compressed_indices: pl.Tensor[[RANKS_DYN, T_DYN, INDEX_TOPK], pl.INT32],
    # Global KV metadata and cache.
    kv_rope_cos: pl.Tensor[[RANKS_DYN, T_DYN, ROPE_DIM // 2], pl.FP32],
    kv_rope_sin: pl.Tensor[[RANKS_DYN, T_DYN, ROPE_DIM // 2], pl.FP32],
    kv_write_slots: pl.Tensor[[RANKS_DYN, T_DYN], pl.INT64],
    kv_token_count: pl.Tensor[[RANKS_DYN, 1], pl.INT32],
    # Compressed and index caches.
    compressed_cache: pl.Tensor[[RANKS_DYN, CMP_BLOCKS_DYN, CACHE_ROWS_DYN, 1, COMPRESSED_CACHE_BYTES], pl.UINT8],
    window_cache: pl.InOut[pl.Tensor[[RANKS_DYN, ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    # Outputs.
    kv_hidden: pl.Out[pl.Tensor[[RANKS_DYN, T_DYN, D], pl.BF16]],
    output: pl.Out[pl.Tensor[[RANKS_DYN, T_DYN, D], pl.BF16]],
    next_residual: pl.Out[pl.Tensor[[RANKS_DYN, T_DYN, HC_MULT, D], pl.BF16]],
    next_post_mix: pl.Out[pl.Tensor[[RANKS_DYN, T_DYN, HC_MULT, 1], pl.FP32]],
    next_residual_mix: pl.Out[pl.Tensor[[RANKS_DYN, T_DYN, HC_MULT, HC_MULT], pl.FP32]],
    next_pre_mix: pl.Out[pl.Tensor[[RANKS_DYN, T_DYN, HC_MULT, 1], pl.FP32]],
):
    previous.bind_dynamic(0, RANKS_DYN)
    previous.bind_dynamic(1, T_DYN)
    window_cache.bind_dynamic(1, ORI_BLOCKS_DYN)
    compressed_cache.bind_dynamic(1, CMP_BLOCKS_DYN)
    compressed_cache.bind_dynamic(2, CACHE_ROWS_DYN)
    for rank in pl.range(pld.world_size()):
        rank_wq_a_scale: pl.Tensor[[D // 32, Q_LORA], pl.FP8E8M0, pl.MX_B_NN] = wq_a_scale[rank]
        rank_wq_b_scale: pl.Tensor[[Q_LORA // 32, LOCAL_H * HEAD_DIM], pl.FP8E8M0, pl.MX_B_NN] = wq_b_scale[rank]
        rank_wkv_scale: pl.Tensor[[D // 32, HEAD_DIM], pl.FP8E8M0, pl.MX_B_NN] = wkv_scale[rank]
        l2_prefill_c1a_reuse(
            previous[rank], residual[rank], prev_post_mix[rank], prev_residual_mix[rank], pre_mix[rank],
            hc_attn_fn[rank], hc_attn_scale[rank], hc_attn_base[rank], w_attn_norm[rank],
            wq_a[rank], rank_wq_a_scale, wq_norm[rank], wq_b[rank], rank_wq_b_scale,
            wkv[rank], rank_wkv_scale, wkv_norm[rank], attn_sink[rank],
            wo_a[rank], wo_a_scale[rank], wo_b[rank], wo_b_scale[rank],
            history_slots[rank], main_slots[rank], main_map[rank], q_window_indices[rank],
            q_compressed_indices[rank],
            kv_rope_cos[rank], kv_rope_sin[rank], kv_write_slots[rank], kv_token_count[rank],
            compressed_cache[rank],
            window_cache[rank],
            kv_hidden[rank],
            output[rank], next_residual[rank], next_post_mix[rank], next_residual_mix[rank], next_pre_mix[rank],
            device=rank,
        )


@pl.jit.inline(auto_scope=False)
def prefill_c1a_reuse_cp(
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
    # Local Q metadata.
    q_rope_cos: pl.Tensor[[LOCAL_T_DYN, ROPE_DIM // 2], pl.FP32],
    q_rope_sin: pl.Tensor[[LOCAL_T_DYN, ROPE_DIM // 2], pl.FP32],
    history_slots: pl.Tensor[[HIST_DYN], pl.INT32],
    kv_work: pl.Tensor,
    merged_work: pl.Tensor,
    q_token_count: pl.Scalar[pl.INT32],
    # Global KV metadata and cache.
    kv_rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    kv_rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    kv_write_slots: pl.Tensor[[T_DYN], pl.INT64],
    kv_token_count: pl.Scalar[pl.INT32],
    window_cache: pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8],
    # CP communication and row restoration.
    cp_hidden_window: pld.DistributedTensor[[PREFILL_MAX_TOKENS, D], pl.BF16],
    cp_hidden_arrived: pld.DistributedTensor[[CP_SIZE, 1], pl.INT32],
    kv_restore_indices: pl.Tensor[[T_DYN], pl.INT32],
    cp_group_base: pl.Scalar[pl.INT32],
    cp_rank: pl.Scalar[pl.INT32],
    attention_epoch: pl.Scalar[pl.INT32],
    output: pl.Tensor[[LOCAL_T_DYN, D], pl.BF16],
):
    """Keep Q local, restore window KV in global order, and run MLA and O projection in chunks."""
    capacity = pl.tensor.dim(q_hidden, 0)
    padded_rows = (capacity + 255) // 256 * 256
    projected = pl.create_tensor([padded_rows, Q_LORA + HEAD_DIM], dtype=pl.BF16)
    window_ready = pl.array.create(1, pl.TASK_ID)
    zero_bf16_padding(q_hidden, q_token_count)

    # Every rank selects the same collective from the global count.
    if kv_token_count >= CP_SIZE:
        if q_token_count > 0:
            qkv_payload, qkv_scales, _rows = qkv_quant(q_hidden, q_token_count, row_tile=256)
            fused_qa_window_kv_proj(
                qkv_payload, qkv_scales, wq_a, wq_a_scale, wkv, wkv_scale,
                projected, q_token_count, NATIVE_CORES,
            )
        gathered = prefill_cp_window_kv(
            projected, q_token_count, capacity, wkv_norm, q_rope_cos, q_rope_sin,
            kv_write_slots, kv_token_count, history_slots, window_cache, kv_work,
            cp_hidden_window, cp_hidden_arrived, kv_restore_indices, cp_group_base, cp_rank, attention_epoch,
        )
        window_ready[0] = gathered
    else:
        # Empty shards still participate in the hidden gather. Only Q-A stays local.
        kv_capacity = pl.tensor.dim(kv_write_slots, 0)
        global_hidden = pl.create_tensor([kv_capacity, D], dtype=pl.BF16)
        restored, full_ready = prefill_cp_input_allgather(
            q_hidden, cp_hidden_window, cp_hidden_arrived, kv_restore_indices, global_hidden,
            cp_group_base, cp_rank, attention_epoch, CP_SIZE, D,
        )
        if kv_token_count > 0:
            kv_projection = init_cp_window_projection(kv_capacity, kv_token_count, full_ready)
            kv_payload, kv_scales, _kv_rows = qkv_quant(restored, kv_token_count, row_tile=256)
            kv_proj(
                kv_payload, kv_scales, wkv, wkv_scale, kv_projection, kv_token_count,
                PREFILL_KV_M_TILE, PREFILL_KV_N_TILE, PREFILL_KV_K_TILE,
                PREFILL_KV_MAX_WORKERS, PREFILL_KV_PREFETCH_FOUR_PANELS,
            )
            history_rows = pl.tensor.dim(history_slots, 0)
            _window = prefill_window_kv(
                window_cache, history_slots, history_rows, kv_projection, wkv_norm,
                kv_rope_cos, kv_rope_sin, kv_write_slots, kv_token_count, kv_work, 0, pl.system.available_aiv_count(),
            )
        window_ready[0] = full_ready
        if q_token_count > 0:
            qa_payload, qa_scales, _qa_rows = qkv_quant(q_hidden, q_token_count, row_tile=256)
            _qa = qa_proj(qa_payload, wq_a, qa_scales, wq_a_scale, projected, q_token_count, 24, 256, 256, 64)

    if q_token_count > 0:
        chunk_rows = pl.min(q_token_count, CP_ATTENTION_TILE)
        q_rows = (chunk_rows + 255) // 256 * 256
        q = pl.create_tensor([q_rows, Q_WIDTH], dtype=pl.BF16)
        payload = pl.create_tensor([chunk_rows, Q_WIDTH], dtype=pl.FP8E4M3FN)
        chunk_done = pl.system.task_invalid()
        for start in pl.range(0, q_token_count, CP_ATTENTION_TILE):
            rows = pl.min(CP_ATTENTION_TILE, q_token_count - start)
            end = start + rows
            _latent, qb_payload, qb_scales = prefill_q_norm(projected, wq_norm, start, rows, write_latent=False)
            query = _qb_prefill_projection(
                qb_payload, wq_b, qb_scales, wq_b_scale, q, rows, Q_WIDTH, 0,
                128, 256, 128, 32, 4, chunk_done,
            )

            indices = merged_work[start:end, :]
            chunk_payload = payload[0:rows, :]
            scale_rows = (rows + 15) // 16 * 16
            scales = pl.create_tensor([Q_WIDTH // (2 * MX_GROUP), scale_rows], dtype=pl.INT16)
            prefill_mla(
                query[0:rows, :], indices, kv_work, attn_sink,
                q_rope_cos[start:end, :], q_rope_sin[start:end, :], chunk_payload, scales, rows,
            )
            _output, projection_done = mx_o_projection(
                chunk_payload, scales, wo_a, wo_a_scale, wo_b, wo_b_scale,
                output[start:end, :], rows, prefill=True,
            )
            chunk_done = projection_done

    if q_token_count < capacity:
        # Padding must not retire peer signals before the gather completes.
        padding_workers = pl.min(capacity - q_token_count, pl.system.available_aiv_count())
        with pl.spmd(padding_workers, name_hint="prefill_c1a_reuse_zero_padding", deps=[window_ready[0]]):
            worker = pl.tile.get_block_idx()
            for row in pl.range(q_token_count + worker, capacity, padding_workers):
                output[row:row + 1, :] = pl.full([1, D], dtype=pl.BF16, value=0.0)
    return output


@pl.jit
def l2_prefill_c1a_reuse_cp(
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
    # Local Q metadata.
    q_rope_cos: pl.Tensor[[LOCAL_T_DYN, ROPE_DIM // 2], pl.FP32],
    q_rope_sin: pl.Tensor[[LOCAL_T_DYN, ROPE_DIM // 2], pl.FP32],
    history_slots: pl.Tensor[[HIST_DYN], pl.INT32],
    main_slots: pl.Tensor[[MAIN_DYN], pl.INT32],
    main_map: pl.Tensor[[MAP_DYN], pl.INT32],
    q_window_indices: pl.Tensor[[LOCAL_T_DYN, 128], pl.INT32],
    q_compressed_indices: pl.Tensor[[LOCAL_T_DYN, INDEX_TOPK], pl.INT32],
    q_token_count: pl.Tensor[[1], pl.INT32],
    # Global KV metadata and cache.
    kv_rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    kv_rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    kv_write_slots: pl.Tensor[[T_DYN], pl.INT64],
    kv_token_count: pl.Tensor[[1], pl.INT32],
    # Compressed and index caches.
    compressed_cache: pl.Tensor[[CMP_BLOCKS_DYN, CACHE_ROWS_DYN, 1, COMPRESSED_CACHE_BYTES], pl.UINT8],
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
):
    previous.bind_dynamic(0, LOCAL_T_DYN)
    kv_rope_cos.bind_dynamic(0, T_DYN)
    window_cache.bind_dynamic(0, ORI_BLOCKS_DYN)
    compressed_cache.bind_dynamic(0, CMP_BLOCKS_DYN)
    compressed_cache.bind_dynamic(1, CACHE_ROWS_DYN)
    local_tokens = pl.read(q_token_count, [0])
    global_tokens = pl.read(kv_token_count, [0])
    cp_group_base = global_rank // CP_SIZE * CP_SIZE
    cp_rank = global_rank % CP_SIZE
    window_rows = pl.tensor.dim(history_slots, 0) + pl.tensor.dim(kv_write_slots, 0)
    kv_work = pl.create_tensor([window_rows + pl.tensor.dim(main_slots, 0), HEAD_DIM], dtype=pl.BF16)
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
    main_offset = pl.tensor.dim(history_slots, 0) + global_tokens
    if global_tokens > 0:
        _main = prepare_prefill_main(compressed_cache, main_slots, pl.tensor.dim(main_slots, 0), kv_work, main_offset)
    if local_tokens > 0:
        _merged = merge_prefill_indices(
            merged_work, q_window_indices, q_compressed_indices, main_map, main_offset, local_tokens,
        )
    prefill_c1a_reuse_cp(
        kv_hidden, wq_a, wq_a_scale, wq_norm, wq_b, wq_b_scale,
        wkv, wkv_scale, wkv_norm, attn_sink,
        wo_a, wo_a_scale, wo_b, wo_b_scale,
        q_rope_cos, q_rope_sin, history_slots, kv_work, merged_work,
        local_tokens,
        kv_rope_cos, kv_rope_sin, kv_write_slots, global_tokens, window_cache,
        cp_hidden_window, cp_hidden_arrived, kv_restore_indices, cp_group_base, cp_rank, attention_epoch,
        output,
    )
    retire_prefill_signals(output, cp_hidden_arrived, cp_group_base, cp_rank, group_size=CP_SIZE, projected=True)



@pl.jit.host
def l3_prefill_c1a_reuse_cp(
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
    # Local Q metadata.
    q_rope_cos: pl.Tensor[[RANKS_DYN, LOCAL_T_DYN, ROPE_DIM // 2], pl.FP32],
    q_rope_sin: pl.Tensor[[RANKS_DYN, LOCAL_T_DYN, ROPE_DIM // 2], pl.FP32],
    history_slots: pl.Tensor[[RANKS_DYN, HIST_DYN], pl.INT32],
    main_slots: pl.Tensor[[RANKS_DYN, MAIN_DYN], pl.INT32],
    main_map: pl.Tensor[[RANKS_DYN, MAP_DYN], pl.INT32],
    q_window_indices: pl.Tensor[[RANKS_DYN, LOCAL_T_DYN, 128], pl.INT32],
    q_compressed_indices: pl.Tensor[[RANKS_DYN, LOCAL_T_DYN, INDEX_TOPK], pl.INT32],
    q_token_count: pl.Tensor[[RANKS_DYN, 1], pl.INT32],
    # Global KV metadata and cache.
    kv_rope_cos: pl.Tensor[[RANKS_DYN, T_DYN, ROPE_DIM // 2], pl.FP32],
    kv_rope_sin: pl.Tensor[[RANKS_DYN, T_DYN, ROPE_DIM // 2], pl.FP32],
    kv_write_slots: pl.Tensor[[RANKS_DYN, T_DYN], pl.INT64],
    kv_token_count: pl.Tensor[[RANKS_DYN, 1], pl.INT32],
    # Compressed and index caches.
    compressed_cache: pl.Tensor[[RANKS_DYN, CMP_BLOCKS_DYN, CACHE_ROWS_DYN, 1, COMPRESSED_CACHE_BYTES], pl.UINT8],
    kv_restore_indices: pl.Tensor[[RANKS_DYN, T_DYN], pl.INT32],
    attention_epoch: pl.Scalar[pl.INT32],
    window_cache: pl.InOut[pl.Tensor[[RANKS_DYN, ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    # Outputs.
    kv_hidden: pl.Out[pl.Tensor[[RANKS_DYN, LOCAL_T_DYN, D], pl.BF16]],
    output: pl.Out[pl.Tensor[[RANKS_DYN, LOCAL_T_DYN, D], pl.BF16]],
    next_residual: pl.Out[pl.Tensor[[RANKS_DYN, LOCAL_T_DYN, HC_MULT, D], pl.BF16]],
    next_post_mix: pl.Out[pl.Tensor[[RANKS_DYN, LOCAL_T_DYN, HC_MULT, 1], pl.FP32]],
    next_residual_mix: pl.Out[pl.Tensor[[RANKS_DYN, LOCAL_T_DYN, HC_MULT, HC_MULT], pl.FP32]],
    next_pre_mix: pl.Out[pl.Tensor[[RANKS_DYN, LOCAL_T_DYN, HC_MULT, 1], pl.FP32]],
):
    previous.bind_dynamic(0, RANKS_DYN)
    previous.bind_dynamic(1, LOCAL_T_DYN)
    kv_rope_cos.bind_dynamic(1, T_DYN)
    window_cache.bind_dynamic(1, ORI_BLOCKS_DYN)
    compressed_cache.bind_dynamic(1, CMP_BLOCKS_DYN)
    compressed_cache.bind_dynamic(2, CACHE_ROWS_DYN)
    cp_hidden_buffer = pld.alloc_window_buffer([PREFILL_MAX_TOKENS, D], dtype=pl.BF16)
    cp_arrived_buffer = pld.alloc_window_buffer([CP_SIZE, 1], dtype=pl.INT32)
    for rank in pl.range(pld.world_size()):
        cp_hidden_window = pld.window(cp_hidden_buffer, [PREFILL_MAX_TOKENS, D], dtype=pl.BF16)
        cp_hidden_arrived = pld.window(cp_arrived_buffer, [CP_SIZE, 1], dtype=pl.INT32)
        rank_wq_a_scale: pl.Tensor[[D // 32, Q_LORA], pl.FP8E8M0, pl.MX_B_NN] = wq_a_scale[rank]
        rank_wq_b_scale: pl.Tensor[[Q_LORA // 32, LOCAL_H * HEAD_DIM], pl.FP8E8M0, pl.MX_B_NN] = wq_b_scale[rank]
        rank_wkv_scale: pl.Tensor[[D // 32, HEAD_DIM], pl.FP8E8M0, pl.MX_B_NN] = wkv_scale[rank]
        l2_prefill_c1a_reuse_cp(
            previous[rank], residual[rank], prev_post_mix[rank], prev_residual_mix[rank], pre_mix[rank],
            hc_attn_fn[rank], hc_attn_scale[rank], hc_attn_base[rank], w_attn_norm[rank],
            wq_a[rank], rank_wq_a_scale, wq_norm[rank], wq_b[rank], rank_wq_b_scale,
            wkv[rank], rank_wkv_scale, wkv_norm[rank], attn_sink[rank],
            wo_a[rank], wo_a_scale[rank], wo_b[rank], wo_b_scale[rank],
            q_rope_cos[rank], q_rope_sin[rank],
            history_slots[rank], main_slots[rank], main_map[rank], q_window_indices[rank],
            q_compressed_indices[rank], q_token_count[rank],
            kv_rope_cos[rank], kv_rope_sin[rank], kv_write_slots[rank], kv_token_count[rank],
            compressed_cache[rank],
            cp_hidden_window, cp_hidden_arrived, kv_restore_indices[rank], rank, attention_epoch,
            window_cache[rank],
            kv_hidden[rank],
            output[rank], next_residual[rank], next_post_mix[rank], next_residual_mix[rank], next_pre_mix[rank],
            device=rank,
        )



if __name__ == "__main__":
    import argparse
    import functools
    import torch

    from config import SUPPORTED_CP_SIZES
    from golden import mapped_pool_ratio_allclose, ratio_allclose, run
    from prefill_c1a_full import golden_c1a_prefill, build_c1a_specs
    from quant import packed_cache_compare
    from pypto.ir import DistributedConfig

    from utils import parse_prefill_groups

    output_close = ratio_allclose(atol=1e-2, rtol=1.0 / 128)

    def compare_reuse_output(actual, expected, **kwargs):
        """Check each rank's last live row independently of the whole-output error budget."""
        passed, detail = output_close(actual, expected, **kwargs)
        if not passed:
            return passed, detail
        count_name = "kv_token_count" if CP_SIZE == 1 else "q_token_count"
        for rank, count in enumerate(kwargs["inputs"][count_name].flatten().tolist()):
            if count > 0:
                row = count - 1
                ok, error = output_close(actual[rank, row], expected[rank, row], **kwargs)
                if not ok:
                    return False, f"rank {rank}, last active row {row}: {error}"
        return passed, detail

    # CP pairs the first and last segments. One row short gives rank 0 a one-row tail.
    default_tokens = 2 * ATTENTION_TILE + 1 if CP_SIZE == 1 else CP_SIZE * (CP_ATTENTION_TILE + 2) - 1
    parser = argparse.ArgumentParser(description="DeepSeek V4.1 prefill C1A reuse")
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a5"], default="a5")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("-d", "--device", type=lambda value: [int(part) for part in value.split(",")], help="comma-separated device IDs")
    parser.add_argument("--cp", type=int, default=CP_SIZE, choices=SUPPORTED_CP_SIZES)
    parser.add_argument("--dp", type=int, default=1, choices=[1, 2, 4, 8])
    parser.add_argument("--tokens", type=int, default=default_tokens)
    parser.add_argument("--dp-tokens", type=lambda value: [int(part) for part in value.split(",")], help="active token counts per DP group")
    parser.add_argument("--requests", type=int, default=1, help="request count per DP when query-lens is omitted")
    parser.add_argument("--query-lens", type=parse_prefill_groups, help="request lengths, e.g. '17,15;32'")
    parser.add_argument("--start-pos", type=parse_prefill_groups, help="request prefix lengths, e.g. '127,0;256'")
    parser.add_argument("--case", default="normal", choices=["normal", "prefix"])
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--save-data", action="store_true")
    parser.add_argument("--golden-data", help="replay a compatible data directory containing in/ and out/")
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
    entry = l3_prefill_c1a_reuse if CP_SIZE == 1 else l3_prefill_c1a_reuse_cp
    result = run(
        a5_default_runtime="host_build_graph",
        fn=entry,
        specs=build_c1a_specs(args, entry, mode="reuse"),
        golden_fn=lambda tensors: golden_prefill_attention_hc(tensors, functools.partial(golden_c1a_prefill, mode="reuse")),
        compile_only=args.compile_only,
        save_data=args.save_data,
        golden_data=args.golden_data,
        config=dict(
            backend_type=args.backend_type,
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
            "output": compare_reuse_output,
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
        },
    )
    if not result.passed:
        raise SystemExit(result.error or 1)
