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
"""Packed-prefill C2A Reuse wired through mHC."""


import pypto.language as pl
import pypto.language.distributed as pld

if __name__ == "__main__":
    import argparse
    import config as C

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-p", "--platform", choices=["a2a3"], default="a2a3")
    parser.add_argument("-d", "--device", required=True)
    args = parser.parse_args()
    devices = [int(value) for value in args.device.split(",")]
    if len(devices) != 2 or len(set(devices)) != 2 or min(devices) < 0:
        parser.error("C2A reuse requires two distinct nonnegative device IDs")
    C.configure(tp=2)

from config import (
    CMP_BLOCKS_DYN, COMPRESSED_CACHE_GROUP, ORI_BLOCKS_DYN, PREFILL_MAX_TOKENS, QA_KV_DTYPE, SP_T_DYN, T_DYN,
    TP_SIZE, WINDOW_CACHE_GROUP, FLASH as M,
)
from hc import hc_post, hc_pre, prefill_sp_post
from o_proj import (
    ATTN_PARTIAL_WIDTH, prefill_o_proj_nz as o_proj, prefill_sp_output_reduce_scatter,
    prefill_tp_output_all_reduce, retire_prefill_signals,
)
from prefill_c2a_full import CMP_PACKED, CMP_SCALES, prefill_c2a_attend_body
from prefill_cp_allgather import prefill_sp_input_allgather
from qkv_proj_rope import kv_proj_rope, prepare_qkv_input, q_proj_rope
from rmsnorm import rms_norm_tiled
from sparse_attention import prefill_directory_storage, prefill_publish_window


# model config
LOCAL_H = M.num_attention_heads // TP_SIZE
LOCAL_O_GROUPS = M.o_groups // TP_SIZE
LOCAL_O_WIDTH = M.o_groups // TP_SIZE * M.o_lora_rank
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


@pl.jit.inline(auto_scope=False)
def prefill_c2a_reuse_attention(
    x: pl.Tensor[[T_DYN, D], pl.BF16],
    wq_a: pl.Tensor[[D, Q_LORA], QA_KV_DTYPE, pl.NZ],
    wq_a_scale: pl.Tensor[[1, Q_LORA], pl.FP32, pl.ND],
    q_norm_weight: pl.Tensor[[Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[Q_LORA, LOCAL_H * HEAD_DIM], pl.INT8, pl.NZ],
    wq_b_scale: pl.Tensor[[1, LOCAL_H * HEAD_DIM], pl.FP32, pl.ND],
    wkv: pl.Tensor[[D, HEAD_DIM], QA_KV_DTYPE, pl.NZ],
    wkv_scale: pl.Tensor[[1, HEAD_DIM], pl.FP32, pl.ND],
    kv_norm_weight: pl.Tensor[[HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], pl.BF16, pl.NZ],
    wo_b: pl.Tensor[[LOCAL_O_WIDTH, D], pl.BF16, pl.NZ],
    rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    window_slots: pl.Tensor[[T_DYN], pl.INT64],
    window_indices: pl.Tensor[[T_DYN, 128], pl.INT32],
    window_cache: pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, HEAD_DIM], pl.UINT8],
    window_cache_scale: pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, HEAD_DIM // WINDOW_CACHE_GROUP], pl.BF16],
    compressed_cache: pl.Tensor[[CMP_BLOCKS_DYN, 128, 1, HEAD_DIM // 2], pl.UINT8],
    compressed_cache_scale: pl.Tensor[
        [CMP_BLOCKS_DYN, 128, 1, HEAD_DIM // COMPRESSED_CACHE_GROUP], pl.BF16
    ],
    compressed_indices: pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32],
    output_arrived: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    partial: pl.Tensor[[T_DYN, ATTN_PARTIAL_WIDTH], pl.BF16],
    num_tokens: pl.Scalar[pl.INT32],
    attention_epoch: pl.Scalar[pl.INT32],
    page_storage: pl.Tensor,
    shared_prefix: pl.Scalar[pl.INT32] = -1,
    refresh_pages: pl.Scalar[pl.INT32] = 2,
):
    """Return replicated output for standalone C2A attention callers."""
    with pl.at(
        level=pl.Level.CORE_GROUP, name_hint="c2a_reuse_previous_epoch", allow_early_resolve=False
    ) as cache_ready:
        for peer in pl.range(TP_SIZE):
            pld.system.wait(
                output_arrived, offsets=[peer, 0], expected=(attention_epoch - 1) * 2,
                cmp=pld.WaitCmp.Ge,
            )
    tokens = pl.tensor.dim(x, 0)

    qr = pl.create_tensor([tokens, Q_LORA], dtype=pl.BF16)
    query = pl.create_tensor([tokens, LOCAL_H * HEAD_DIM], dtype=pl.BF16)
    window_kv = pl.create_tensor([tokens, HEAD_DIM], dtype=pl.BF16)
    kv_projection = pl.create_tensor([tokens, HEAD_DIM], dtype=pl.BF16)
    proj_payload, proj_scales = prepare_qkv_input(x, wq_a_scale, num_tokens)
    q_proj_rope(
        proj_payload, proj_scales,
        wq_a, wq_a_scale, q_norm_weight,
        wq_b, wq_b_scale,
        rope_cos, rope_sin,
        qr, query,
        num_tokens,
    )
    kv_proj_rope(
        proj_payload, proj_scales,
        wkv, wkv_scale, kv_norm_weight,
        rope_cos, rope_sin,
        kv_projection, window_kv,
        num_tokens,
    )
    window_publish_tid = prefill_publish_window(window_kv, window_slots, window_cache, window_cache_scale, num_tokens, cache_ready)

    attended = pl.create_tensor([tokens, LOCAL_H * HEAD_DIM], dtype=pl.BF16)
    attended = prefill_c2a_attend_body(
        query, window_indices, window_cache, window_cache_scale, compressed_indices,
        compressed_cache, compressed_cache_scale, attn_sink, attended, num_tokens, window_publish_tid,
        page_storage, shared_prefix, refresh_pages,
    )

    o_proj(
        attended, wo_a, wo_b, rope_cos, rope_sin, partial, num_tokens,
    )
    return partial


@pl.jit.inline
def prefill_c2a_reuse_sp(
    x_hc: pl.Tensor[[SP_T_DYN, HC_MULT, D], pl.FP32],
    pre_mix: pl.Tensor[[SP_T_DYN, HC_MULT], pl.FP32],
    hc_attn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[3], pl.FP32],
    hc_attn_base: pl.Tensor[[MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[D], pl.BF16],
    wq_a: pl.Tensor[[D, Q_LORA], QA_KV_DTYPE, pl.NZ],
    wq_a_scale: pl.Tensor[[1, Q_LORA], pl.FP32, pl.ND],
    q_norm_weight: pl.Tensor[[Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[Q_LORA, LOCAL_H * HEAD_DIM], pl.INT8, pl.NZ],
    wq_b_scale: pl.Tensor[[1, LOCAL_H * HEAD_DIM], pl.FP32, pl.ND],
    wkv: pl.Tensor[[D, HEAD_DIM], QA_KV_DTYPE, pl.NZ],
    wkv_scale: pl.Tensor[[1, HEAD_DIM], pl.FP32, pl.ND],
    kv_norm_weight: pl.Tensor[[HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], pl.BF16, pl.NZ],
    wo_b: pl.Tensor[[LOCAL_O_WIDTH, D], pl.BF16, pl.NZ],
    rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    window_slots: pl.Tensor[[T_DYN], pl.INT64],
    window_indices: pl.Tensor[[T_DYN, 128], pl.INT32],
    window_cache: pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, HEAD_DIM], pl.UINT8],
    window_cache_scale: pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, HEAD_DIM // WINDOW_CACHE_GROUP], pl.BF16],
    compressed_cache: pl.Tensor[[CMP_BLOCKS_DYN, 128, 1, HEAD_DIM // 2], pl.UINT8],
    compressed_cache_scale: pl.Tensor[
        [CMP_BLOCKS_DYN, 128, 1, HEAD_DIM // COMPRESSED_CACHE_GROUP], pl.BF16
    ],
    compressed_indices: pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32],
    input_window: pld.DistributedTensor[[PREFILL_MAX_TOKENS, D], pl.BF16],
    input_arrived: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    output_window: pld.DistributedTensor[[PREFILL_MAX_TOKENS, ATTN_PARTIAL_WIDTH], pl.BF16],
    output_arrived: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    attn_input: pl.Tensor[[T_DYN, D], pl.BF16],
    attn_output: pl.Tensor[[SP_T_DYN, D], pl.BF16],
    next_pre_mix: pl.Tensor[[SP_T_DYN, HC_MULT], pl.FP32],
    x_hc_out: pl.Tensor[[SP_T_DYN, HC_MULT, D], pl.FP32],
    group_base: pl.Scalar[pl.INT32],
    tp_rank: pl.Scalar[pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
    attention_epoch: pl.Scalar[pl.INT32],
):
    """Run one C2A Reuse attention sublayer between mHC pre and post; see ``prefill_c2a_full``."""
    tokens = pl.tensor.dim(x_hc, 0)
    post_mix = pl.create_tensor([tokens, HC_MULT], dtype=pl.FP32)
    residual_mix = pl.create_tensor([tokens, HC_MULT, HC_MULT], dtype=pl.FP32)
    local_hidden = pl.create_tensor([tokens, D], dtype=pl.BF16)
    hc_collapsed = pl.create_tensor([tokens, D], dtype=pl.BF16)
    hc_pre(
        x_hc, pre_mix, hc_attn_fn, hc_attn_scale, hc_attn_base,
        hc_collapsed, next_pre_mix, post_mix, residual_mix,
        prefill=True,
    )
    hc_norm_tokens = pl.tensor.dim(hc_collapsed, 0)
    norm_tiles = (hc_norm_tokens + 7) // 8
    norm_workers = pl.max(1, pl.min(norm_tiles, pl.system.available_aiv_count()))
    for norm_worker in pl.spmd(norm_workers, name_hint="rms_norm"):
        for hc_norm_block in pl.range(norm_worker, norm_tiles, norm_workers):
            rms_norm_tiled(hc_collapsed, attn_norm_weight, local_hidden, hc_norm_block, hc_norm_tokens, output_fp32=False, compensated=False)
    prefill_sp_input_allgather(
        local_hidden, input_window, input_arrived, attn_input,
        group_base, tp_rank, num_tokens, attention_epoch,
    )
    group_tokens = pl.tensor.dim(attn_input, 0)
    partial = pl.create_tensor([group_tokens, ATTN_PARTIAL_WIDTH], dtype=pl.BF16)
    if num_tokens > 0:
        prefill_c2a_reuse_attention(
            attn_input, wq_a, wq_a_scale, q_norm_weight, wq_b, wq_b_scale, wkv, wkv_scale, kv_norm_weight, attn_sink, wo_a, wo_b, rope_cos, rope_sin, window_slots, window_indices, window_cache, window_cache_scale, compressed_cache, compressed_cache_scale, compressed_indices, output_arrived, partial, num_tokens, attention_epoch,
            prefill_directory_storage(num_tokens, pl.tensor.dim(window_cache, 0), pl.tensor.dim(compressed_cache, 0)), -1, 2,
        )
    prefill_sp_output_reduce_scatter(
        partial, output_window, output_arrived, attn_output,
        group_base, tp_rank, num_tokens, attention_epoch,
    )
    prefill_sp_post(
        attn_output, x_hc, post_mix, residual_mix, x_hc_out, next_pre_mix, tp_rank, num_tokens,
    )
    return x_hc_out


@pl.jit.inline
def prefill_c2a_reuse(
    x_hc: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    pre_mix: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    hc_attn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[3], pl.FP32],
    hc_attn_base: pl.Tensor[[MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[D], pl.BF16],
    wq_a: pl.Tensor[[D, Q_LORA], QA_KV_DTYPE, pl.NZ],
    wq_a_scale: pl.Tensor[[1, Q_LORA], pl.FP32, pl.ND],
    q_norm_weight: pl.Tensor[[Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[Q_LORA, LOCAL_H * HEAD_DIM], pl.INT8, pl.NZ],
    wq_b_scale: pl.Tensor[[1, LOCAL_H * HEAD_DIM], pl.FP32, pl.ND],
    wkv: pl.Tensor[[D, HEAD_DIM], QA_KV_DTYPE, pl.NZ],
    wkv_scale: pl.Tensor[[1, HEAD_DIM], pl.FP32, pl.ND],
    kv_norm_weight: pl.Tensor[[HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], pl.BF16, pl.NZ],
    wo_b: pl.Tensor[[LOCAL_O_WIDTH, D], pl.BF16, pl.NZ],
    rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    window_slots: pl.Tensor[[T_DYN], pl.INT64],
    window_indices: pl.Tensor[[T_DYN, 128], pl.INT32],
    window_cache: pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, HEAD_DIM], pl.UINT8],
    window_cache_scale: pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, HEAD_DIM // WINDOW_CACHE_GROUP], pl.BF16],
    compressed_cache: pl.Tensor[[CMP_BLOCKS_DYN, 128, 1, HEAD_DIM // 2], pl.UINT8],
    compressed_cache_scale: pl.Tensor[
        [CMP_BLOCKS_DYN, 128, 1, HEAD_DIM // COMPRESSED_CACHE_GROUP], pl.BF16
    ],
    compressed_indices: pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32],
    output_window: pld.DistributedTensor[[PREFILL_MAX_TOKENS, ATTN_PARTIAL_WIDTH], pl.BF16],
    output_arrived: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    attn_input: pl.Tensor[[T_DYN, D], pl.BF16],
    attn_output: pl.Tensor[[T_DYN, D], pl.BF16],
    next_pre_mix: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    x_hc_out: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    group_base: pl.Scalar[pl.INT32],
    tp_rank: pl.Scalar[pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
    attention_epoch: pl.Scalar[pl.INT32],
):
    """Run one C2A Reuse attention sublayer between mHC pre and post; see ``prefill_c2a_full``."""
    tokens = pl.tensor.dim(x_hc, 0)
    post_mix = pl.create_tensor([tokens, HC_MULT], dtype=pl.FP32)
    residual_mix = pl.create_tensor([tokens, HC_MULT, HC_MULT], dtype=pl.FP32)
    hc_collapsed = pl.create_tensor([tokens, D], dtype=pl.BF16)
    hc_pre(
        x_hc, pre_mix, hc_attn_fn, hc_attn_scale, hc_attn_base,
        hc_collapsed, next_pre_mix, post_mix, residual_mix,
        prefill=True,
    )
    hc_norm_tokens = pl.tensor.dim(hc_collapsed, 0)
    norm_tiles = (hc_norm_tokens + 7) // 8
    norm_workers = pl.max(1, pl.min(norm_tiles, pl.system.available_aiv_count()))
    for norm_worker in pl.spmd(norm_workers, name_hint="rms_norm"):
        for hc_norm_block in pl.range(norm_worker, norm_tiles, norm_workers):
            rms_norm_tiled(hc_collapsed, attn_norm_weight, attn_input, hc_norm_block, hc_norm_tokens, output_fp32=False, compensated=False)
    attention_tokens = pl.tensor.dim(attn_input, 0)
    attention_partial = pl.create_tensor([attention_tokens, ATTN_PARTIAL_WIDTH], dtype=pl.BF16)
    prefill_c2a_reuse_attention(
        attn_input, wq_a, wq_a_scale, q_norm_weight, wq_b, wq_b_scale, wkv, wkv_scale, kv_norm_weight, attn_sink, wo_a, wo_b, rope_cos, rope_sin, window_slots, window_indices, window_cache, window_cache_scale, compressed_cache, compressed_cache_scale, compressed_indices, output_arrived, attention_partial, num_tokens, attention_epoch,
        prefill_directory_storage(num_tokens, pl.tensor.dim(window_cache, 0), pl.tensor.dim(compressed_cache, 0)), -1, 2,
    )
    prefill_tp_output_all_reduce(
        attention_partial, output_window, output_arrived, attn_output, group_base, tp_rank, num_tokens, attention_epoch, owner_rows=False,
    )
    hc_post_deps = pl.array.create(2, pl.TASK_ID)
    hc_post(
        attn_output, x_hc, post_mix, residual_mix, x_hc_out,
        deps=hc_post_deps, prefill=True,
    )
    return x_hc_out


RANKS = TP_SIZE  # Standalone entry launches one complete TP group.


@pl.jit
def l2_prefill_c2a_reuse(
    x_hc: pl.Tensor[[SP_T_DYN, HC_MULT, D], pl.FP32],
    pre_mix: pl.Tensor[[SP_T_DYN, HC_MULT], pl.FP32],
    hc_attn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[3], pl.FP32],
    hc_attn_base: pl.Tensor[[MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[D], pl.BF16],
    wq_a: pl.Tensor[[D, Q_LORA], QA_KV_DTYPE, pl.NZ],
    wq_a_scale: pl.Tensor[[1, Q_LORA], pl.FP32, pl.ND],
    q_norm_weight: pl.Tensor[[Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[Q_LORA, LOCAL_H * HEAD_DIM], pl.INT8, pl.NZ],
    wq_b_scale: pl.Tensor[[1, LOCAL_H * HEAD_DIM], pl.FP32, pl.ND],
    wkv: pl.Tensor[[D, HEAD_DIM], QA_KV_DTYPE, pl.NZ],
    wkv_scale: pl.Tensor[[1, HEAD_DIM], pl.FP32, pl.ND],
    kv_norm_weight: pl.Tensor[[HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], pl.BF16, pl.NZ],
    wo_b: pl.Tensor[[LOCAL_O_WIDTH, D], pl.BF16, pl.NZ],
    rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    window_slots: pl.Tensor[[T_DYN], pl.INT64],
    window_indices: pl.Tensor[[T_DYN, 128], pl.INT32],
    compressed_cache: pl.Tensor[[CMP_BLOCKS_DYN, 128, 1, CMP_PACKED], pl.UINT8],
    compressed_cache_scale: pl.Tensor[[CMP_BLOCKS_DYN, 128, 1, CMP_SCALES], pl.BF16],
    compressed_indices: pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32],
    input_window: pld.DistributedTensor[[PREFILL_MAX_TOKENS, D], pl.BF16],
    input_arrived: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    output_window: pld.DistributedTensor[[PREFILL_MAX_TOKENS, ATTN_PARTIAL_WIDTH], pl.BF16],
    output_arrived: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    rank: pl.Scalar[pl.INT32],
    num_tokens: pl.Tensor[[1], pl.INT32],
    window_cache: pl.InOut[pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, HEAD_DIM], pl.UINT8]],
    window_cache_scale: pl.InOut[
        pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, HEAD_DIM // WINDOW_CACHE_GROUP], pl.BF16]
    ],
    attn_input: pl.Out[pl.Tensor[[T_DYN, D], pl.BF16]],
    attn_output: pl.Out[pl.Tensor[[SP_T_DYN, D], pl.BF16]],
    next_pre_mix: pl.Out[pl.Tensor[[SP_T_DYN, HC_MULT], pl.FP32]],
    x_hc_out: pl.Out[pl.Tensor[[SP_T_DYN, HC_MULT, D], pl.FP32]],
    attention_epoch: pl.Scalar[pl.INT32],
):
    """Bind the runtime shapes and run the sublayer once on one rank."""
    x_hc.bind_dynamic(0, SP_T_DYN)
    attn_input.bind_dynamic(0, T_DYN)
    window_cache.bind_dynamic(0, ORI_BLOCKS_DYN)
    compressed_cache.bind_dynamic(0, CMP_BLOCKS_DYN)
    active = pl.read(num_tokens, [0])
    prefill_c2a_reuse_sp(
        x_hc, pre_mix, hc_attn_fn, hc_attn_scale, hc_attn_base, attn_norm_weight, wq_a, wq_a_scale, q_norm_weight, wq_b, wq_b_scale, wkv, wkv_scale, kv_norm_weight, attn_sink, wo_a, wo_b, rope_cos, rope_sin, window_slots, window_indices, window_cache, window_cache_scale, compressed_cache, compressed_cache_scale, compressed_indices, input_window, input_arrived, output_window, output_arrived, attn_input, attn_output, next_pre_mix, x_hc_out, rank // TP_SIZE * TP_SIZE, rank % TP_SIZE, active, attention_epoch,
    )
    retire_prefill_signals(x_hc_out, input_arrived, rank // TP_SIZE * TP_SIZE, rank % TP_SIZE)
    retire_prefill_signals(x_hc_out, output_arrived, rank // TP_SIZE * TP_SIZE, rank % TP_SIZE)
    return window_cache, window_cache_scale, attn_input, attn_output, next_pre_mix, x_hc_out


@pl.jit.host
def l3_prefill_c2a_reuse(
    x_hc: pl.Tensor[[RANKS, SP_T_DYN, HC_MULT, D], pl.FP32],
    pre_mix: pl.Tensor[[RANKS, SP_T_DYN, HC_MULT], pl.FP32],
    hc_attn_fn: pl.Tensor[[RANKS, MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[RANKS, 3], pl.FP32],
    hc_attn_base: pl.Tensor[[RANKS, MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[RANKS, D], pl.BF16],
    wq_a: pl.Tensor[[RANKS, D, Q_LORA], QA_KV_DTYPE, pl.NZ],
    wq_a_scale: pl.Tensor[[RANKS, 1, Q_LORA], pl.FP32],
    q_norm_weight: pl.Tensor[[RANKS, Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[RANKS, Q_LORA, LOCAL_H * HEAD_DIM], pl.INT8, pl.NZ],
    wq_b_scale: pl.Tensor[[RANKS, 1, LOCAL_H * HEAD_DIM], pl.FP32],
    wkv: pl.Tensor[[RANKS, D, HEAD_DIM], QA_KV_DTYPE, pl.NZ],
    wkv_scale: pl.Tensor[[RANKS, 1, HEAD_DIM], pl.FP32],
    kv_norm_weight: pl.Tensor[[RANKS, HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[RANKS, LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[RANKS, LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], pl.BF16, pl.NZ],
    wo_b: pl.Tensor[[RANKS, LOCAL_O_WIDTH, D], pl.BF16, pl.NZ],
    rope_cos: pl.Tensor[[RANKS, T_DYN, ROPE_DIM // 2], pl.FP32],
    rope_sin: pl.Tensor[[RANKS, T_DYN, ROPE_DIM // 2], pl.FP32],
    window_slots: pl.Tensor[[RANKS, T_DYN], pl.INT64],
    window_indices: pl.Tensor[[RANKS, T_DYN, 128], pl.INT32],
    compressed_cache: pl.Tensor[[RANKS, CMP_BLOCKS_DYN, 128, 1, CMP_PACKED], pl.UINT8],
    compressed_cache_scale: pl.Tensor[[RANKS, CMP_BLOCKS_DYN, 128, 1, CMP_SCALES], pl.BF16],
    compressed_indices: pl.Tensor[[RANKS, T_DYN, INDEX_TOPK], pl.INT32],
    num_tokens: pl.Tensor[[RANKS, 1], pl.INT32],
    window_cache: pl.InOut[pl.Tensor[[RANKS, ORI_BLOCKS_DYN, 128, 1, HEAD_DIM], pl.UINT8]],
    window_cache_scale: pl.InOut[
        pl.Tensor[[RANKS, ORI_BLOCKS_DYN, 128, 1, HEAD_DIM // WINDOW_CACHE_GROUP], pl.BF16]
    ],
    attn_input: pl.Out[pl.Tensor[[RANKS, T_DYN, D], pl.BF16]],
    attn_output: pl.Out[pl.Tensor[[RANKS, SP_T_DYN, D], pl.BF16]],
    next_pre_mix: pl.Out[pl.Tensor[[RANKS, SP_T_DYN, HC_MULT], pl.FP32]],
    x_hc_out: pl.Out[pl.Tensor[[RANKS, SP_T_DYN, HC_MULT, D], pl.FP32]],
    attention_epoch: pl.Scalar[pl.INT32],
):
    """Allocate the TP communication windows and launch one rank entry per device."""
    x_hc.bind_dynamic(1, SP_T_DYN)
    attn_input.bind_dynamic(1, T_DYN)
    window_cache.bind_dynamic(1, ORI_BLOCKS_DYN)
    compressed_cache.bind_dynamic(1, CMP_BLOCKS_DYN)
    input_buffer = pld.alloc_window_buffer([PREFILL_MAX_TOKENS, D], dtype=pl.BF16)
    input_signal_buffer = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    data_buffer = pld.alloc_window_buffer([PREFILL_MAX_TOKENS, ATTN_PARTIAL_WIDTH], dtype=pl.BF16)
    signal_buffer = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    # These signal windows are fresh on every standalone launch.
    for rank in pl.range(pld.world_size()):
        input_data = pld.window(input_buffer, [PREFILL_MAX_TOKENS, D], dtype=pl.BF16)
        input_signal = pld.window(input_signal_buffer, [TP_SIZE, 1], dtype=pl.INT32)
        data = pld.window(data_buffer, [PREFILL_MAX_TOKENS, ATTN_PARTIAL_WIDTH], dtype=pl.BF16)
        signal = pld.window(signal_buffer, [TP_SIZE, 1], dtype=pl.INT32)
        # Each rank consumes packed MX_B_NN scale rows.
        wq_a_scale_r: pl.Tensor[[1, Q_LORA], pl.FP32, pl.ND] = wq_a_scale[rank]
        wq_b_scale_r: pl.Tensor[[1, LOCAL_H * HEAD_DIM], pl.FP32, pl.ND] = wq_b_scale[rank]
        wkv_scale_r: pl.Tensor[[1, HEAD_DIM], pl.FP32, pl.ND] = wkv_scale[rank]
        l2_prefill_c2a_reuse(
            x_hc[rank], pre_mix[rank], hc_attn_fn[rank], hc_attn_scale[rank], hc_attn_base[rank], attn_norm_weight[rank], wq_a[rank], wq_a_scale_r, q_norm_weight[rank], wq_b[rank], wq_b_scale_r, wkv[rank], wkv_scale_r, kv_norm_weight[rank], attn_sink[rank], wo_a[rank], wo_b[rank], rope_cos[rank], rope_sin[rank], window_slots[rank], window_indices[rank], compressed_cache[rank], compressed_cache_scale[rank], compressed_indices[rank],
            input_data, input_signal, data, signal, rank, num_tokens[rank],
            window_cache[rank], window_cache_scale[rank], attn_input[rank], attn_output[rank],
            next_pre_mix[rank], x_hc_out[rank], 1, device=rank,
        )


def validate(device_ids):
    """Select one compressed row per query, together with a zero local KV and a masked sink."""
    import torch
    from golden import ScalarSpec, TensorSpec, ratio_allclose, run
    from hc import golden_hc_collapse, golden_hc_post, golden_mhc_mixes
    from pypto.ir import DistributedConfig
    from quant import quantize_mxfp4_cache, quantize_mxfp8_cache
    from rmsnorm import golden_rms_norm_tiled

    ranks, rows = TP_SIZE, 128
    local = rows // ranks
    bf = torch.bfloat16
    values = torch.arange(rows).remainder(2).float().add(1).mul(6)
    values[37] = 24.0  # A two-row gather shift must change the result at query 90.
    packed, scales = quantize_mxfp4_cache(
        values[:, None].expand(rows, HEAD_DIM), COMPRESSED_CACHE_GROUP, "bf16",
    )
    inputs = {
        "x_hc": torch.randn(ranks, local, HC_MULT, D, generator=torch.Generator().manual_seed(23)),
        "pre_mix": torch.full((ranks, local, HC_MULT), 0.25),
        "hc_attn_fn": torch.zeros(ranks, MIX_HC, HC_DIM),
        "hc_attn_scale": torch.ones(ranks, 3),
        "hc_attn_base": torch.zeros(ranks, MIX_HC),
        "attn_norm_weight": torch.ones(ranks, D, dtype=bf),
        "wq_a": torch.zeros(ranks, D, Q_LORA, dtype=torch.int8),
        "wq_a_scale": torch.ones(ranks, 1, Q_LORA),
        "q_norm_weight": torch.ones(ranks, Q_LORA, dtype=bf),
        "wq_b": torch.zeros(ranks, Q_LORA, LOCAL_H * HEAD_DIM, dtype=torch.int8),
        "wq_b_scale": torch.ones(ranks, 1, LOCAL_H * HEAD_DIM),
        "wkv": torch.zeros(ranks, D, HEAD_DIM, dtype=torch.int8),
        "wkv_scale": torch.ones(ranks, 1, HEAD_DIM),
        "kv_norm_weight": torch.ones(ranks, HEAD_DIM, dtype=bf),
        "attn_sink": torch.full((ranks, LOCAL_H), -100.0),
        "wo_a": torch.full((ranks, LOCAL_O_GROUPS, O_GROUP_IN, O_LORA), 1 / O_GROUP_IN, dtype=bf),
        "wo_b": torch.full((ranks, LOCAL_O_WIDTH, D), 1 / (LOCAL_O_WIDTH * ranks), dtype=bf),
        "rope_cos": torch.ones(ranks, rows, ROPE_DIM // 2),
        "rope_sin": torch.zeros(ranks, rows, ROPE_DIM // 2),
        "window_slots": torch.arange(rows).repeat(ranks, 1),
        "window_indices": torch.full((ranks, rows, 128), -1, dtype=torch.int32),
        "compressed_cache": packed.reshape(1, 1, rows, 1, -1).repeat(ranks, 1, 1, 1, 1),
        "compressed_cache_scale": scales.reshape(1, 1, rows, 1, -1).repeat(ranks, 1, 1, 1, 1),
        "compressed_indices": torch.full((ranks, rows, INDEX_TOPK), -1, dtype=torch.int32),
        "num_tokens": torch.full((ranks, 1), rows, dtype=torch.int32),
        "window_cache": torch.ones(ranks, 1, rows, 1, HEAD_DIM, dtype=torch.uint8),
        "window_cache_scale": torch.ones(ranks, 1, rows, 1, HEAD_DIM // WINDOW_CACHE_GROUP, dtype=bf),
    }
    inputs["window_indices"][:, :, 0] = torch.arange(rows)
    inputs["compressed_indices"][:, :, 0] = torch.arange(rows).flip(0)
    # Uniform projection weights have the same values in every NZ tile.
    for name in ("wq_a", "wq_b", "wkv", "wo_a", "wo_b"):
        weight = inputs[name]
        k, n = weight.shape[-2:]
        block = 16 if weight.dtype == bf else 32
        inputs[name] = weight.reshape(-1, n // block, k // 16, 16, block)
    specs = [TensorSpec(name, list(t.shape), t.dtype, init_value=t) for name, t in inputs.items()]
    specs.extend([
        TensorSpec("attn_input", [ranks, rows, D], bf),
        TensorSpec("attn_output", [ranks, local, D], bf),
        TensorSpec("next_pre_mix", [ranks, local, HC_MULT], torch.float32),
        TensorSpec("x_hc_out", [ranks, local, HC_MULT, D], torch.float32),
        ScalarSpec("attention_epoch", torch.int32, 1, compile_runtime=True),
    ])

    def reference(tensors):
        # Equal logits give the selected compressed value half the mass. Both projections average.
        output = (values.flip(0) / 2).reshape(ranks, local, 1).expand(-1, -1, D)
        tensors["attn_output"].copy_(output)
        payload, scale = quantize_mxfp8_cache(torch.zeros(rows, HEAD_DIM, dtype=bf))
        tensors["window_cache"][:, 0, :, 0].copy_(payload.view(torch.uint8))
        tensors["window_cache_scale"][:, 0, :, 0].copy_(scale)
        for rank in range(ranks):
            x = inputs["x_hc"][rank]
            pre, post, mix = golden_mhc_mixes(
                x, inputs["hc_attn_fn"][rank], inputs["hc_attn_scale"][rank], inputs["hc_attn_base"][rank],
            )
            collapsed = golden_hc_collapse(x, inputs["pre_mix"][rank]).bfloat16()
            tensors["attn_input"][:, rank * local:(rank + 1) * local].copy_(
                golden_rms_norm_tiled(collapsed, inputs["attn_norm_weight"][rank]),
            )
            tensors["next_pre_mix"][rank].copy_(pre)
            tensors["x_hc_out"][rank].copy_(golden_hc_post(output[rank], x, post, mix))

    result = run(fn=l3_prefill_c2a_reuse, specs=specs, golden_fn=reference, rtol=0.01, atol=0.003,
                 compare_fn={"window_cache_scale": ratio_allclose(atol=0, rtol=0, max_error_ratio=0)},
                 config=dict(backend_type="a2a3", execution_mode=False,
                             distributed_config=DistributedConfig(device_ids=device_ids, num_sub_workers=0)))
    if not result.passed:
        raise RuntimeError(result.error or "C2A reuse failed")


if __name__ == "__main__":
    validate(devices)
