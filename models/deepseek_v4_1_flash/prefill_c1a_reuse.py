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
    CACHE_ROWS_DYN, HIST_DYN, MAIN_DYN,
    FLASH as M, RANKS_DYN, LOCAL_T_DYN, T_DYN, ORI_BLOCKS_DYN,
    CP_SIZE, PREFILL_ATTN_RANKS, PREFILL_MAX_TOKENS, WINDOW_CACHE_BYTES, CMP_BLOCKS_DYN, COMPRESSED_CACHE_BYTES,
)
from flashmla import merge_prefill_indices, prefill_mla
from rope_tables import rope_row_ids
from qkv_proj_rope import (
    NATIVE_CORES,
    qa_kv_proj, prefill_q_norm, qb_proj,
    PREFILL_QKV_M_TILE, prefill_cp_window_kv, prepare_prefill_main,
)
from quant import MX_GROUP
from input_pack import prefill_validation_bucket, standalone_window_writers
from o_proj import o_proj, retire_prefill_signals
from hc import MHC_INCLUDES, MHC_SOURCE, golden_prefill_attention_hc, mega_mhc, zero_bf16_padding
from kernel_source import materialize_kernel_source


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
INDEX_TOPK = M.index_topk
Q_WIDTH = LOCAL_H * HEAD_DIM

# The private INT64 slots and half-full UINT16 hash need 12 bytes per row.
# After KV scratch, 16K is the largest power of two that fits in the 256 KiB UB.
LOCAL_SLOT_ROWS = 16384
# The standalone graph accepts the full dynamic range, independent of any fixed forward graph.
USE_STAGE_WRITERS = PREFILL_MAX_TOKENS > LOCAL_SLOT_ROWS


def _mhc_project(
    previous: pl.Tensor, residual: pl.Tensor, pre: pl.Tensor, post: pl.Tensor, mix: pl.Tensor,
    fn: pl.Tensor, scale: pl.Tensor, base: pl.Tensor, norm: pl.Tensor,
    qa: pl.Tensor, sa: pl.Tensor, kv: pl.Tensor, sk: pl.Tensor, qnorm: pl.Tensor,
    qb: pl.Tensor, sb: pl.Tensor, knorm: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor,
    slots: pl.Tensor, history: pl.Tensor, positions: pl.Tensor, window: pl.InOut[pl.Tensor],
    next_residual: pl.Out[pl.Tensor], next_pre: pl.Out[pl.Tensor], next_post: pl.Out[pl.Tensor],
    next_mix: pl.Out[pl.Tensor], payload: pl.Out[pl.Tensor], normalized: pl.Out[pl.Tensor],
    scratch: pl.Out[pl.Tensor], query: pl.Out[pl.Tensor],
    kv_work: pl.Out[pl.Tensor],
):
    ...


def _bind_mhc_project(layout: str):
    source = materialize_kernel_source(
        f'#define MHC_QKV\n#define MHC_PREFILL_REUSE\n{layout}#include "mhc.cpp"\n',
        *(MHC_SOURCE.parent / name for name in (
            "mhc.cpp", "qkv.cpp", "prefill_qa_kv_proj.cpp", "prefill_qb.hpp", "prefill_reuse_qkv.hpp",
        )),
    )
    return pl.jit.extern(
        core_type="mixed", aic_source=source, aiv_source=source,
        dual_aiv_dispatch=True, include_dirs=MHC_INCLUDES,
    )(_mhc_project)


# Each graph binds one slot ABI. The private table only clears buckets for live rows.
_project_local = _bind_mhc_project(f"#define REUSE_MAX_ROWS {LOCAL_SLOT_ROWS}\n")
_project_staged = _bind_mhc_project("")


@pl.jit.inline(auto_scope=False)
def mhc_project(
    previous: pl.Tensor, residual: pl.Tensor, pre: pl.Tensor, post: pl.Tensor, mix: pl.Tensor,
    fn: pl.Tensor, scale: pl.Tensor, base: pl.Tensor, norm: pl.Tensor,
    qa: pl.Tensor, sa: pl.Tensor[[D // 32, Q_LORA], pl.FP8E8M0, pl.MX_B_NN],
    kv: pl.Tensor, sk: pl.Tensor[[D // 32, HEAD_DIM], pl.FP8E8M0, pl.MX_B_NN],
    qnorm: pl.Tensor, qb: pl.Tensor, sb: pl.Tensor[[Q_LORA // 32, Q_WIDTH], pl.FP8E8M0, pl.MX_B_NN],
    knorm: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor,
    slots: pl.Tensor, history: pl.Tensor, positions: pl.Tensor, window: pl.InOut[pl.Tensor],
    next_residual: pl.Out[pl.Tensor], next_pre: pl.Out[pl.Tensor], next_post: pl.Out[pl.Tensor],
    next_mix: pl.Out[pl.Tensor], payload: pl.Out[pl.Tensor], normalized: pl.Out[pl.Tensor],
    query: pl.Out[pl.Tensor], kv_work: pl.Out[pl.Tensor], stage_writers: pl.constexpr,
):
    """Share HC's padded scale pitch and recycle the statistics workspace for Q-A and KV."""
    rows = pl.tensor.dim(previous, 0)
    pitch = (rows + 255) // 256 * 256
    scratch = pl.create_tensor([D // 64 + Q_LORA + HEAD_DIM, pitch], dtype=pl.INT16)
    # Inter-core barriers require every cluster assigned to this run.
    if stage_writers:
        with pl.spmd(pl.system.available_cluster_count(), sync_start=True, name_hint="mhc_project"):
            _project_staged(
                previous, residual, pre, post, mix, fn, scale, base, norm,
                qa, sa, kv, sk, qnorm, qb, sb, knorm, cos, sin, slots, history, positions, window,
                next_residual, next_pre, next_post, next_mix, payload, normalized, scratch, query, kv_work,
            )
    else:
        with pl.spmd(pl.system.available_cluster_count(), sync_start=True, name_hint="mhc_project"):
            _project_local(
                previous, residual, pre, post, mix, fn, scale, base, norm,
                qa, sa, kv, sk, qnorm, qb, sb, knorm, cos, sin, slots, history, positions, window,
                next_residual, next_pre, next_post, next_mix, payload, normalized, scratch, query, kv_work,
            )


@pl.jit.inline(auto_scope=False)
def prefill_c1a_reuse(
    previous: pl.Tensor, residual: pl.Tensor, pre_mix: pl.Tensor, post_mix: pl.Tensor, residual_mix: pl.Tensor,
    fn: pl.Tensor, scale: pl.Tensor, base: pl.Tensor, norm: pl.Tensor,
    wq_a: pl.Tensor, wq_a_scale: pl.Tensor[[D // 32, Q_LORA], pl.FP8E8M0, pl.MX_B_NN],
    wq_norm: pl.Tensor, wq_b: pl.Tensor,
    wq_b_scale: pl.Tensor[[Q_LORA // 32, Q_WIDTH], pl.FP8E8M0, pl.MX_B_NN],
    wkv: pl.Tensor, wkv_scale: pl.Tensor[[D // 32, HEAD_DIM], pl.FP8E8M0, pl.MX_B_NN],
    wkv_norm: pl.Tensor, attn_sink: pl.Tensor,
    wo_a: pl.Tensor, wo_a_scale: pl.Tensor, wo_b: pl.Tensor, wo_b_scale: pl.Tensor,
    history_slots: pl.Tensor, kv_work: pl.Tensor, merged_work: pl.Tensor,
    kv_rope_cos: pl.Tensor, kv_rope_sin: pl.Tensor, positions: pl.Tensor,
    reuse_slots: pl.Tensor,
    kv_token_count: pl.Scalar[pl.INT32], window_cache: pl.InOut[pl.Tensor],
    next_residual: pl.Tensor, next_pre_mix: pl.Tensor, next_post_mix: pl.Tensor, next_residual_mix: pl.Tensor,
    kv_hidden: pl.Tensor, mhc_payload: pl.Tensor, output: pl.Tensor,
    stage_writers: pl.constexpr,
):
    """Produce HC state, query and window KV, then attend to the selected main KV rows."""
    # HC covers physical rows even when this rank has no live KV. MLA also reads the main KV rows.
    window_rows = pl.tensor.dim(history_slots, 0) + kv_token_count
    q_rows = (kv_token_count + PREFILL_QKV_M_TILE - 1) // PREFILL_QKV_M_TILE * PREFILL_QKV_M_TILE
    query = pl.create_tensor([pl.max(q_rows, 1), Q_WIDTH], dtype=pl.BF16)
    mhc_project(
        previous, residual, pre_mix, post_mix, residual_mix, fn, scale, base, norm,
        wq_a, wq_a_scale, wkv, wkv_scale, wq_norm, wq_b, wq_b_scale, wkv_norm,
        kv_rope_cos, kv_rope_sin, reuse_slots, history_slots, positions, window_cache,
        next_residual, next_pre_mix, next_post_mix, next_residual_mix, mhc_payload, kv_hidden,
        query, kv_work[:window_rows, :], stage_writers,
    )

    if kv_token_count > 0:
        # Keep Q and the full MLA payload in separate scope-depth rings.
        with pl.scope():
            payload = pl.create_tensor([kv_token_count, Q_WIDTH], dtype=pl.FP8E4M3FN)
            scale_rows = (kv_token_count + 15) // 16 * 16
            scales = pl.create_tensor([Q_WIDTH // (2 * MX_GROUP), scale_rows], dtype=pl.INT16)
            prefill_mla(
                query[:kv_token_count, :], merged_work[:kv_token_count, :], kv_work, attn_sink,
                kv_rope_cos, kv_rope_sin, positions[:kv_token_count], payload, scales, kv_token_count,
            )
            output_rows = pl.cast(kv_token_count, pl.INDEX)
            o_proj(
                payload, scales, wo_a, wo_a_scale, wo_b, wo_b_scale,
                output[:output_rows, :], kv_token_count, prefill=True,
            )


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
    q_window_indices: pl.Tensor[[T_DYN, 128], pl.INT32],
    q_gathered_indices: pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32],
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
    bucket = prefill_validation_bucket(mhc_rows, active, active, history_slots, main_slots)
    pl.system.set_outer_calendar_hash(bucket)
    mhc_padded = (mhc_rows + PREFILL_QKV_M_TILE - 1) // PREFILL_QKV_M_TILE * PREFILL_QKV_M_TILE
    mhc_payload = pl.create_tensor([mhc_padded, D], dtype=pl.FP8E4M3FN)
    main_offset = pl.tensor.dim(history_slots, 0) + active
    if active > 0:
        _main = prepare_prefill_main(compressed_cache, main_slots, pl.tensor.dim(main_slots, 0), kv_work, main_offset)
        _merged = merge_prefill_indices(
            merged_work, q_window_indices, q_gathered_indices, main_offset, active,
        )
    positions = rope_row_ids(pl.tensor.dim(kv_rope_cos, 0))
    if USE_STAGE_WRITERS:
        reuse_slots = standalone_window_writers(kv_write_slots, active, window_cache)
    else:
        reuse_slots = kv_write_slots
    prefill_c1a_reuse(
        previous, residual, pre_mix, prev_post_mix, prev_residual_mix,
        hc_attn_fn, hc_attn_scale, hc_attn_base, w_attn_norm,
        wq_a, wq_a_scale, wq_norm, wq_b, wq_b_scale, wkv, wkv_scale, wkv_norm, attn_sink,
        wo_a, wo_a_scale, wo_b, wo_b_scale, history_slots, kv_work, merged_work,
        kv_rope_cos, kv_rope_sin, positions, reuse_slots, active, window_cache,
        next_residual, next_pre_mix, next_post_mix, next_residual_mix, kv_hidden,
        mhc_payload, output, USE_STAGE_WRITERS,
    )
    zero_bf16_padding(kv_hidden, active)
    zero_bf16_padding(output, active)


@pl.jit.host
def l3_prefill_c1a_reuse(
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
    history_slots: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[HIST_DYN], pl.INT32]],
    main_slots: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[MAIN_DYN], pl.INT32]],
    q_window_indices: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN, 128], pl.INT32]],
    q_gathered_indices: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32]],
    # Global KV metadata and cache.
    kv_rope_cos: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32]],
    kv_rope_sin: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32]],
    kv_write_slots: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN], pl.INT64]],
    kv_token_count: pl.Tensor[[RANKS_DYN, 1], pl.INT32],
    # Compressed and index caches.
    compressed_cache: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[CMP_BLOCKS_DYN, CACHE_ROWS_DYN, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]],
    window_cache: pl.InOut[pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8]]],
    # Outputs.
    kv_hidden: pl.Out[pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN, D], pl.BF16]]],
    output: pl.Out[pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN, D], pl.BF16]]],
    next_residual: pl.Out[pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16]]],
    next_post_mix: pl.Out[pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]]],
    next_residual_mix: pl.Out[pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32]]],
    next_pre_mix: pl.Out[pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]]],
):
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
            history_slots[rank], main_slots[rank], q_window_indices[rank],
            q_gathered_indices[rank],
            kv_rope_cos[rank], kv_rope_sin[rank], kv_write_slots[rank], kv_token_count[rank],
            compressed_cache[rank],
            window_cache[rank],
            kv_hidden[rank],
            output[rank], next_residual[rank], next_post_mix[rank], next_residual_mix[rank], next_pre_mix[rank],
            device=rank,
        )


@pl.jit.inline(auto_scope=False)
def prefill_c1a_reuse_cp(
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
    q_rope_cos: pl.Tensor,
    q_rope_sin: pl.Tensor,
    history_slots: pl.Tensor[[HIST_DYN], pl.INT32],
    kv_work: pl.Tensor,
    merged_work: pl.Tensor,
    q_token_count: pl.Scalar[pl.INT32],
    # Global KV metadata and cache.
    kv_rope_cos: pl.Tensor,
    kv_rope_sin: pl.Tensor,
    kv_write_slots: pl.Tensor[[T_DYN], pl.INT64],
    kv_token_count: pl.Scalar[pl.INT32],
    window_cache: pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8],
    # CP communication and row restoration.
    cp_hidden_window: pld.DistributedTensor,
    cp_hidden_arrived: pld.DistributedTensor[[CP_SIZE, 1], pl.INT32],
    kv_restore_indices: pl.Tensor[[T_DYN], pl.INT32],
    cp_group_base: pl.Scalar[pl.INT32],
    cp_rank: pl.Scalar[pl.INT32],
    attention_epoch: pl.Scalar[pl.INT32],
    output: pl.Tensor[[LOCAL_T_DYN, D], pl.BF16],
    mhc_payload: pl.Tensor,
    mhc_scales: pl.Tensor,
    q_positions: pl.Tensor,
):
    """Keep Q local, restore window KV in global order, and attend with all local Q rows."""
    capacity = pl.tensor.dim(output, 0)
    padded_rows = (capacity + 255) // 256 * 256
    projected = pl.create_tensor([padded_rows, Q_LORA + HEAD_DIM], dtype=pl.BF16)
    window_ready = pl.array.create(1, pl.TASK_ID)

    if q_token_count > 0:
        qa_kv_proj(
            mhc_payload, mhc_scales, wq_a, wq_a_scale, wkv, wkv_scale,
            projected, q_token_count, NATIVE_CORES,
        )
    gathered = prefill_cp_window_kv(
        projected, q_token_count, capacity, wkv_norm, q_rope_cos, q_rope_sin,
        kv_write_slots, kv_token_count, history_slots, window_cache, kv_work,
        cp_hidden_window, cp_hidden_arrived, kv_restore_indices, cp_group_base, cp_rank, attention_epoch,
        rope_positions=q_positions,
    )
    window_ready[0] = gathered

    if q_token_count > 0:
        q_rows = (q_token_count + 255) // 256 * 256
        q = pl.create_tensor([q_rows, Q_WIDTH], dtype=pl.BF16)
        _latent, qb_payload, qb_scales = prefill_q_norm(projected, wq_norm, 0, q_token_count, write_latent=False)
        query = qb_proj(
            qb_payload, wq_b, qb_scales, wq_b_scale, q, q_token_count, Q_WIDTH, 0,
            128, 256, 128, 32, pl.system.task_invalid(),
        )

        # Keep Q and the full MLA payload in separate scope-depth rings.
        with pl.scope():
            payload = pl.create_tensor([q_token_count, Q_WIDTH], dtype=pl.FP8E4M3FN)
            scale_rows = (q_token_count + 15) // 16 * 16
            scales = pl.create_tensor([Q_WIDTH // (2 * MX_GROUP), scale_rows], dtype=pl.INT16)
            cos = q_rope_cos
            sin = q_rope_sin
            chunk_positions = q_positions[0:0 + q_token_count]
            prefill_mla(
                query[:q_token_count, :], merged_work[:q_token_count, :], kv_work, attn_sink,
                cos, sin, chunk_positions, payload, scales, q_token_count,
            )
            output_rows = pl.cast(q_token_count, pl.INDEX)
            o_proj(
                payload, scales, wo_a, wo_a_scale, wo_b, wo_b_scale,
                output[:output_rows, :], q_token_count, prefill=True,
            )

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
    q_window_indices: pl.Tensor[[LOCAL_T_DYN, 128], pl.INT32],
    q_gathered_indices: pl.Tensor[[LOCAL_T_DYN, INDEX_TOPK], pl.INT32],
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
    bucket = prefill_validation_bucket(mhc_rows, local_tokens, global_tokens, history_slots, main_slots)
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
    main_offset = pl.tensor.dim(history_slots, 0) + global_tokens
    if global_tokens > 0:
        _main = prepare_prefill_main(compressed_cache, main_slots, pl.tensor.dim(main_slots, 0), kv_work, main_offset)
    if local_tokens > 0:
        _merged = merge_prefill_indices(
            merged_work, q_window_indices, q_gathered_indices, main_offset, local_tokens,
        )
    zero_bf16_padding(kv_hidden, local_tokens)
    q_positions = rope_row_ids(pl.tensor.dim(q_rope_cos, 0))
    prefill_c1a_reuse_cp(
        wq_a, wq_a_scale, wq_norm, wq_b, wq_b_scale,
        wkv, wkv_scale, wkv_norm, attn_sink,
        wo_a, wo_a_scale, wo_b, wo_b_scale,
        q_rope_cos, q_rope_sin, history_slots, kv_work, merged_work,
        local_tokens,
        kv_rope_cos, kv_rope_sin, kv_write_slots, global_tokens, window_cache,
        cp_hidden_window, cp_hidden_arrived, kv_restore_indices, cp_group_base, cp_rank, attention_epoch,
        output,
        mhc_payload=mhc_payload, mhc_scales=mhc_scales,
        q_positions=q_positions,
    )
    retire_prefill_signals(output, cp_hidden_arrived, cp_group_base, cp_rank, group_size=CP_SIZE, projected=True)


@pl.jit.host
def l3_prefill_c1a_reuse_cp(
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
    # Local Q metadata.
    q_rope_cos: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[LOCAL_T_DYN, ROPE_DIM // 2], pl.FP32]],
    q_rope_sin: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[LOCAL_T_DYN, ROPE_DIM // 2], pl.FP32]],
    history_slots: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[HIST_DYN], pl.INT32]],
    main_slots: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[MAIN_DYN], pl.INT32]],
    q_window_indices: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[LOCAL_T_DYN, 128], pl.INT32]],
    q_gathered_indices: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[LOCAL_T_DYN, INDEX_TOPK], pl.INT32]],
    q_token_count: pl.Tensor[[RANKS_DYN, 1], pl.INT32],
    # Global KV metadata and cache.
    kv_rope_cos: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32]],
    kv_rope_sin: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32]],
    kv_write_slots: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[T_DYN], pl.INT64]],
    kv_token_count: pl.Tensor[[RANKS_DYN, 1], pl.INT32],
    # Compressed and index caches.
    compressed_cache: pl.Array[PREFILL_ATTN_RANKS, pl.Tensor[[CMP_BLOCKS_DYN, CACHE_ROWS_DYN, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]],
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
):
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
            history_slots[rank], main_slots[rank], q_window_indices[rank],
            q_gathered_indices[rank], q_token_count[rank],
            kv_rope_cos[rank], kv_rope_sin[rank], kv_write_slots[rank], kv_token_count[rank],
            compressed_cache[rank],
            cp_hidden_window, cp_hidden_arrived, kv_restore_indices[rank], rank, attention_epoch,
            window_cache[rank],
            kv_hidden[rank],
            output[rank], next_residual[rank], next_post_mix[rank], next_residual_mix[rank], next_pre_mix[rank],
            device=rank,
        )


def _reuse_projection_buffers(capacity, hc_rows, active):
    """FP8 payload, shared HC/QKV scratch and BF16 query of the fused CP1 task."""
    from utils import heap_align

    payload = heap_align(capacity, PREFILL_QKV_M_TILE) * D
    scratch = heap_align(hc_rows, PREFILL_QKV_M_TILE) * (D // 64 + Q_LORA + HEAD_DIM) * 2
    query = max(heap_align(active, PREFILL_QKV_M_TILE), 1) * Q_WIDTH * 2
    return heap_align(payload), heap_align(scratch), heap_align(query)


def reuse_projection_bytes(capacity, hc_rows, active):
    """The forward slices the HC input to the live rows of each stage."""
    return sum(_reuse_projection_buffers(capacity, hc_rows, active)) if hc_rows else 0


def _fused_reuse_span(inputs, active):
    from utils import PrefillAttentionWorkspace

    plan = PrefillAttentionWorkspace(inputs)
    # Standalone HC processes every physical row, even on an idle rank.
    payload, scratch, query = _reuse_projection_buffers(inputs.local, inputs.local, active)
    payload_users = plan.buffer(payload)
    deps = [plan.positions]
    if USE_STAGE_WRITERS:
        slots = plan.buffer(inputs.writers)
        if active:
            owners = plan.task()
            writers = plan.task(owners)
            # Only the final write map survives until the fused projection.
            slots.update((owners, writers))
            plan.buffer(inputs.owners, owners, writers)
            deps.append(writers)
    project = plan.task(*deps)
    payload_users.add(project)
    plan.position_users.add(project)
    plan.kv_users.add(project)
    if USE_STAGE_WRITERS:
        slots.add(project)
    q_users = plan.buffer(query, project)
    plan.buffer(scratch, project)
    if active:
        # The independent Main KV load and fused window write both feed MLA.
        plan.kv_users.add(plan.task())
        plan.attention(active, project, q_users)
    return plan.span()


def prefill_reuse_bytes(specs, args):
    """C1A and C2A Reuse share this kernel and its standalone workspace."""
    from utils import PrefillAttentionInputs, PrefillIndexWorkspace, prefill_attention_peak

    inputs = PrefillAttentionInputs(specs, args, "main_slots")
    if CP_SIZE == 1:
        return max(_fused_reuse_span(inputs, active) for _, active in inputs.workloads)

    peak = 0
    for count, active in inputs.workloads:
        if not active:
            peak = max(peak, inputs.entry + prefill_attention_peak(inputs.local, inputs.local, count))
            continue
        plan = PrefillIndexWorkspace(inputs)
        plan.kv_users.add(plan.task())
        plan.cp_window(count)
        plan.prepare_queries()
        plan.query(active)
        plan.attention(active, plan.qb, plan.q_users)
        peak = max(peak, plan.span())
    return peak


if __name__ == "__main__":
    import argparse
    import functools
    import torch

    from config import SUPPORTED_CP_SIZES
    from golden import mapped_pool_ratio_allclose, ratio_allclose, run
    from prefill_c1a_full import build_c1a_specs, golden_c1a_prefill, prefill_c1a_store_slots
    from quant import packed_cache_compare
    from pypto.ir import DistributedConfig

    from utils import check_prefill_heaps, parse_prefill_groups, prefill_batch_layout, prefill_ring_heap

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
    default_tokens = 4097 if CP_SIZE == 1 else CP_SIZE * 514 - 1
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
    parser.add_argument("--case", default="normal", choices=["normal", "prefix", "slot-conflicts"])
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--save-data", action="store_true")
    parser.add_argument("--runtime-dir", help="pre-compiled build_output directory to replay without recompiling")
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

    config = dict(
        backend_type=args.backend_type,
        execution_mode=args.execution_mode,
        distributed_config=DistributedConfig(device_ids=devices, num_sub_workers=0),
        enable_chip_swimlane=args.enable_chip_swimlane,
        enable_dep_gen=args.enable_dep_gen,
    )

    def launch(case):
        specs = build_c1a_specs(case, entry, mode="reuse")
        return specs, dict(config, ring_heap=prefill_ring_heap(prefill_reuse_bytes(specs, case)))

    padded_prefix = 114329 if USE_STAGE_WRITERS else 114333
    large_prefix = 65539 if USE_STAGE_WRITERS else 65554
    check_prefill_heaps(args, launch, (
        (2048, [2048], 817151, (1,) * 4), (2049, [2049], 817151, (1,) * 4), (2049, [2049], 821247, (1,) * 4),
        (2049, [2049], 822082, (1,) * 4), (2049, [2049], 822083, (2,) * 4),
        (8192, [4096, 4096], 61440, (1,) * 4), (8192, [4096, 4096], 126976, (2,) * 4),
        (8192, [64] * 8, padded_prefix, (1,) * 4), (8192, [64] * 8, padded_prefix + 1, (2,) * 4),
        (8192, [64] * 8, 120125, (2,) * 4), (8192, [64] * 8, 120832, (2,) * 4),
        (8192, [269] * 8, 99253, (1,) * 4), (8192, [269] * 8, 99254, (2,) * 4),
        (30720, [264] * 8, large_prefix, (1,) * 4), (30720, [264] * 8, large_prefix + 1, (2,) * 4),
    ))
    specs, config = launch(args)
    check_cache = packed_cache_compare(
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
    )

    if args.case == "slot-conflicts":
        lengths, _ = prefill_batch_layout(args)
        active = sum(lengths[0])
        if len(devices) != 1 or active < 8:
            parser.error("slot-conflicts requires CP1, DP1 and at least eight active rows")
        pages = next(spec.shape[1] for spec in specs if spec.name == "window_cache")
        # Place two tails at matching offsets a power of two pages apart.
        # Earlier duplicates must lose, and even valid-looking padding must not write.
        width = min(128, (active - 4) // 2)
        far_page = 1 << ((pages - 1).bit_length() - 1)
        slots = torch.full((1, args.tokens), -1, dtype=torch.int64)
        slots[0, active - 2 * width:active - width] = torch.arange(width)
        slots[0, active - width:active] = far_page * 128 + torch.arange(width)
        slots[0, :2] = slots[0, active - 2:active]
        slots[0, active:] = 0
        next(spec for spec in specs if spec.name == "kv_write_slots").init_value = lambda: slots.clone()

        def final_writes(inputs, cache):
            # Replay loads its own live count and slot map instead of the generated fixture.
            raw = inputs["kv_write_slots"][0].clone()
            count = int(inputs["kv_token_count"][0, 0])
            if not 0 <= count <= raw.numel():
                raise ValueError(f"invalid kv_token_count {count} for {raw.numel()} slots")
            raw[count:] = -1
            cache_rows = cache.shape[1] * cache.shape[2]
            rows, counts = raw[(raw >= 0) & (raw < cache_rows)].unique(return_counts=True)
            conflicts = rows[counts > 1]
            if not conflicts.numel():
                raise ValueError("slot-conflicts requires a repeated in-range slot among active KV rows")
            writers = prefill_c1a_store_slots(raw, cache_rows)
            return dict(inputs, kv_write_slots=writers.long().unsqueeze(0)), conflicts

        check_row = ratio_allclose(atol=0.0, rtol=0.0, max_error_ratio=0.01)

        def compare_cache(actual, expected, *, inputs, **kwargs):
            try:
                mapped, conflicts = final_writes(inputs, actual)
            except ValueError as error:
                return False, str(error)
            passed, detail = check_cache(actual, expected, inputs=mapped, **kwargs)
            if not passed:
                return passed, detail
            # A whole overwritten row can fit inside the pool-wide error budget.
            for slot in conflicts.tolist():
                got = actual.reshape(-1, WINDOW_CACHE_BYTES)[slot, :HEAD_DIM]
                want = expected.reshape(-1, WINDOW_CACHE_BYTES)[slot, :HEAD_DIM]
                ok, error = check_row(got, want, inputs=inputs, **kwargs)
                if not ok:
                    return False, f"overwritten window slot {slot}: {error}"
            return passed, detail

        def attention_golden(tensors):
            mapped, _ = final_writes(tensors, tensors["window_cache"])
            golden_c1a_prefill(mapped, mode="reuse")
    else:
        compare_cache = check_cache
        attention_golden = functools.partial(golden_c1a_prefill, mode="reuse")

    result = run(
        a5_default_runtime="host_build_graph",
        fn=entry,
        specs=specs,
        golden_fn=lambda tensors: golden_prefill_attention_hc(tensors, attention_golden),
        compile_only=args.compile_only,
        runtime_dir=args.runtime_dir,
        save_data=args.save_data,
        golden_data=args.golden_data,
        config=config,
        compare_fn={
            "kv_hidden": ratio_allclose(atol=1e-4, rtol=1.0 / 128),
            "next_pre_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
            "next_post_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
            "next_residual_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
            "next_residual": ratio_allclose(atol=5e-4, rtol=8e-3),
            "output": compare_reuse_output,
            "window_cache": compare_cache,
        },
    )
    if not result.passed:
        raise SystemExit(result.error or 1)
