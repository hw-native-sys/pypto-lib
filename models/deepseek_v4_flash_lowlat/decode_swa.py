# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: devices=2
"""DeepSeek-V4 SWA (Sliding Window Attention) decode orchestration — `compress_ratio == 0` path.
Active in layers 0/1/7 of the model (3 of the 8 layers in demo). No KV compression, so neither
compressor nor indexer is invoked; topk for sparse_attn is window_topk_idxs only and the KV cache
holds only the sliding window (no compressed portion). YaRN frequency scaling is also disabled
in this path (model.py:478-479 selects base rope_theta when compress_ratio==0).
Companion files: attention_csa_draft.py (ratio=4)
                 attention_hca_draft.py (ratio=128)."""


if __package__:
    from .qkv_proj_rope import prepare_qkv_rope_metadata
else:
    from qkv_proj_rope import prepare_qkv_rope_metadata
if __package__:
    from .decode_sparse_attn import prepare_swa_output_rope, H_TILE as SWA_ROPE_ROWS
else:
    from decode_sparse_attn import prepare_swa_output_rope, H_TILE as SWA_ROPE_ROWS
import pypto.language as pl
import pypto.language.distributed as pld

if __package__:
    from . import o_proj_tp as OTP
else:
    import o_proj_tp as OTP
if __package__:
    from .o_proj_tp import o_proj_hc_core
else:
    from o_proj_tp import o_proj_hc_core

if __package__:
    from .decode_shapes import DECODE_CONFIG as M
    from .config import INT8_SCALE_MAX, INT8_AMAX_EPS
else:
    from decode_shapes import DECODE_CONFIG as M
    from config import INT8_SCALE_MAX, INT8_AMAX_EPS
if __package__:
    from .decode_shapes import (
        DECODE_BATCH,
        DECODE_ORI_BLOCK_NUM,
        DECODE_SEQ,
        BLOCK_SIZE,
        KV_CMP_MAX_BLOCKS,
        KV_ORI_MAX_BLOCKS,
        KV_ORI_TABLE_MAX_BLOCKS,
    )
else:
    from decode_shapes import DECODE_BATCH, DECODE_ORI_BLOCK_NUM, DECODE_SEQ, BLOCK_SIZE, KV_CMP_MAX_BLOCKS, KV_ORI_MAX_BLOCKS, KV_ORI_TABLE_MAX_BLOCKS
if __package__:
    from .hc_pre import hc_pre, hc_pre_norm
else:
    from hc_pre import hc_pre, hc_pre_norm
if __package__:
    from .qkv_proj_rope import qkv_proj_rope
else:
    from qkv_proj_rope import qkv_proj_rope
if __package__:
    from .rmsnorm import rms_norm
else:
    from rmsnorm import rms_norm
if __package__:
    from .decode_sparse_attn import sparse_attn_swa_packed
else:
    from decode_sparse_attn import sparse_attn_swa_packed


# model config

if __package__:
    from .o_proj_tp import GROUPS_PER_RANK
else:
    from o_proj_tp import GROUPS_PER_RANK

B = DECODE_BATCH
S = DECODE_SEQ
T = B * S
EPS = M.rms_norm_eps
D = M.hidden_size
N_EXPERTS = M.n_routed_experts
H = M.num_attention_heads
HEAD_DIM = M.head_dim
ROPE_HEAD_DIM = M.qk_rope_head_dim
NOPE_HEAD_DIM = M.nope_head_dim
Q_LORA = M.q_lora_rank
WIN = M.sliding_window
SOFTMAX_SCALE = M.softmax_scale
HC_MULT = M.hc_mult
MIX_HC = M.mix_hc
HC_DIM = M.hc_dim
HC_SINKHORN_ITER = M.hc_sinkhorn_iters
HC_EPS = M.hc_eps
MAX_SEQ_LEN = M.max_position_embeddings
O_LORA = M.o_lora_rank
O_GROUPS = M.o_groups
O_GROUP_IN = H * HEAD_DIM // O_GROUPS

# kernel-local (SWA: ratio-0, no compressor/indexer)
ORI_MAX_BLOCKS = KV_ORI_MAX_BLOCKS
ORI_TABLE_MAX_BLOCKS = KV_ORI_TABLE_MAX_BLOCKS
ORI_BLOCK_NUM = DECODE_ORI_BLOCK_NUM
ORI_BLOCK_NUM_DYN = pl.dynamic('LOWLAT_TARGET_ORI_BLOCK_NUM_DYN')
TOPK = WIN                          # SWA: sparse_attn topk = window only
SPARSE_IDX_TOPK = M.index_topk      # sparse_attn module's IDX_TOPK (static shape contract)
SPARSE_TOPK = WIN + SPARSE_IDX_TOPK
SPARSE_CMP_MAX_BLOCKS = KV_CMP_MAX_BLOCKS

# tiling
SPARSE_ROPE_TILE = 16
SPARSE_ROPE_INTERLEAVE_TILE = 2 * SPARSE_ROPE_TILE
NEG_INF = -1.0e20

# Each rank warms and multiplies its consecutive output-projection groups.
# The local bank holds every owned group contiguously. Names mirror
# decode_csa.py; a pl.jit tensor annotation cannot carry a dotted name, so the
# OTP.* values are aliased here.
WO_A_FLAT = GROUPS_PER_RANK * O_LORA * O_GROUP_IN
WO_B_FLAT = D * GROUPS_PER_RANK * O_LORA
OPROJ_N_RANKS = OTP.N_RANKS
OPROJ_REDUCE_ROWS = OTP.REDUCE_WINDOW_ROWS
OPROJ_FIRST_EPOCH = OTP.FIRST_EPOCH




@pl.jit.inline
def prepare_swa_metadata(
    freqs_cos: pl.Tensor[[MAX_SEQ_LEN, ROPE_HEAD_DIM], pl.BF16],
    freqs_sin: pl.Tensor[[MAX_SEQ_LEN, ROPE_HEAD_DIM], pl.BF16],
    position_ids: pl.Tensor[[T], pl.INT32],
    rope_cos_t: pl.Out[pl.Tensor[[T, ROPE_HEAD_DIM], pl.BF16]],
    rope_sin_t: pl.Out[pl.Tensor[[T, ROPE_HEAD_DIM], pl.BF16]],
    q_rope_cos_il: pl.Out[pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32]],
    q_rope_sin_signed: pl.Out[pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32]],
    q_rope_swap_idx: pl.Out[pl.Tensor[[T, ROPE_HEAD_DIM], pl.INT32]],
    out_rope_cos_il: pl.Out[pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32]],
    out_rope_sin_signed: pl.Out[pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32]],
    out_rope_swap_idx: pl.Out[pl.Tensor[[SWA_ROPE_ROWS, ROPE_HEAD_DIM], pl.INT32]],
):
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="swa_rope_step", allow_early_resolve=True):
        for b in pl.range(B):
            for s_idx in pl.range(S):
                t = b * S + s_idx
                pos_b = pl.cast(pl.read(position_ids, [t]), pl.INDEX)
                cos_row = pl.cast(freqs_cos[pos_b : pos_b + 1, 0 : ROPE_HEAD_DIM], target_type=pl.FP32)
                sin_row = pl.cast(freqs_sin[pos_b : pos_b + 1, 0 : ROPE_HEAD_DIM], target_type=pl.FP32)
                rope_cos_t[t : t + 1, 0 : ROPE_HEAD_DIM] = pl.cast(cos_row, target_type=pl.BF16, mode="rint")
                rope_sin_t[t : t + 1, 0 : ROPE_HEAD_DIM] = pl.cast(sin_row, target_type=pl.BF16, mode="rint")
    prepare_qkv_rope_metadata(rope_cos_t, rope_sin_t, q_rope_cos_il, q_rope_sin_signed, q_rope_swap_idx)
    prepare_swa_output_rope(rope_cos_t, rope_sin_t, out_rope_cos_il, out_rope_sin_signed, out_rope_swap_idx)


@pl.jit.inline
def attention_swa(
    x_hc: pl.Tensor[[T, HC_MULT, D], pl.FP32],
    gate_w: pl.Tensor[[N_EXPERTS, D], pl.FP32],
    # hc_pre weights
    hc_attn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[3], pl.FP32],
    hc_attn_base: pl.Tensor[[MIX_HC], pl.FP32],
    # qkv_proj_rope weights
    attn_norm_w: pl.Tensor[[D], pl.BF16],
    wq_a: pl.Tensor[[D, Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[Q_LORA, H * HEAD_DIM], pl.INT8],
    wq_b_scale: pl.Tensor[[H * HEAD_DIM], pl.FP32],
    wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16],
    gamma_cq: pl.Tensor[[Q_LORA], pl.BF16],
    gamma_ckv: pl.Tensor[[HEAD_DIM], pl.BF16],
    rope_cos_t: pl.Tensor[[T, ROPE_HEAD_DIM], pl.BF16],
    rope_sin_t: pl.Tensor[[T, ROPE_HEAD_DIM], pl.BF16],
    # KV cache (sliding-window only: [0, WIN) ori; no cmp portion)
    kv_cache: pl.Tensor[[ORI_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    swa_slot_mapping: pl.Tensor[[T], pl.INT64],
    swa_indices: pl.Tensor[[T, WIN], pl.INT32],
    swa_lens: pl.Tensor[[T], pl.INT32],
    position_ids: pl.Tensor[[T], pl.INT32],
    # sparse_attn
    attn_sink: pl.Tensor[[H], pl.FP32],
    # o_proj
    wo_a_shard: pl.Tensor[[GROUPS_PER_RANK, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b_shard: pl.Tensor[[GROUPS_PER_RANK, D, O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    x_out: pl.Tensor[[T, HC_MULT, D], pl.FP32],
    reduce_window: pld.DistributedTensor[[OPROJ_REDUCE_ROWS, D], pl.FP32],
    reduce_signal: pld.DistributedTensor[[OPROJ_N_RANKS, 1], pl.INT32],
    sync_signal: pld.DistributedTensor[[OPROJ_N_RANKS, 1], pl.INT32],
    my_rank: pl.Scalar[pl.INT32],
    oproj_epoch: pl.Scalar[pl.INT32],
    q_rope_cos_il: pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32],
    q_rope_sin_signed: pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32],
    q_rope_swap_idx: pl.Tensor[[T, ROPE_HEAD_DIM], pl.INT32],
    out_rope_cos_il: pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32],
    out_rope_sin_signed: pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32],
    out_rope_swap_idx: pl.Tensor[[SWA_ROPE_ROWS, ROPE_HEAD_DIM], pl.INT32],
):
    post_t = pl.create_tensor([T, HC_MULT], dtype=pl.FP32)
    comb_t = pl.create_tensor([T, HC_MULT * HC_MULT], dtype=pl.FP32)
    x_normed_t = pl.create_tensor([T, D], dtype=pl.BF16)
    if T == 6:
        rms_tid = hc_pre_norm(x_hc, hc_attn_fn, hc_attn_scale, hc_attn_base, attn_norm_w, x_normed_t, post_t, comb_t)
    else:
        x_mixed = pl.create_tensor([T, D], dtype=pl.BF16)
        hc_pre(x_hc, hc_attn_fn, hc_attn_scale, hc_attn_base, x_mixed, post_t, comb_t)
        rms_tid = rms_norm(x_mixed, attn_norm_w, x_normed_t)
    # SDMA CMO L2 warm of this layer's attention weights, in deadline order.
    wq_a_flat = pl.reshape(wq_a, [D * Q_LORA])
    wkv_flat = pl.reshape(wkv, [D * HEAD_DIM])
    wo_a_flat = pl.reshape(wo_a_shard, [WO_A_FLAT])
    wo_b_flat = pl.reshape(wo_b_shard, [WO_B_FLAT])
    gate_w_flat = pl.reshape(gate_w, [N_EXPERTS * D])
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefetch_attn_w", allow_early_resolve=True):
        _prefetch_anchor = pl.read(x_hc, [0, 0, 0])
        warm_ctx = pl.prefetch.make_context()
        pl.prefetch.async_prefetch(wq_a_flat, warm_ctx)
        pl.prefetch.async_prefetch(wkv_flat, warm_ctx)
        pl.prefetch.async_prefetch(wo_a_flat, warm_ctx)
        pl.prefetch.async_prefetch(wo_b_flat, warm_ctx)
        pl.prefetch.async_prefetch(gate_w_flat, warm_ctx)
    late_dep = pl.system.task_dummy(deps=[rms_tid])
    q = pl.create_tensor([T, H, HEAD_DIM], dtype=pl.BF16)
    kv = pl.create_tensor([T, HEAD_DIM], dtype=pl.BF16)
    qr = pl.create_tensor([T, Q_LORA], dtype=pl.INT8)
    qr_scale = pl.create_tensor([T, 1], dtype=pl.FP32)
    first_head = pl.cast(my_rank, pl.INT32) * GROUPS_PER_RANK * (H // O_GROUPS)
    qkv_proj_rope(
        x_normed_t, wq_a, wq_b, wq_b_scale, wkv,
        rope_cos_t, rope_sin_t, gamma_cq, gamma_ckv,
        q, kv, qr, qr_scale, rms_tid,
        first_head, GROUPS_PER_RANK * (H // O_GROUPS), q_rope_cos_il, q_rope_sin_signed, q_rope_swap_idx,
    )

    # Commit current decode KV and build its additive padding mask in one task.
    # The SWA attention kernel reads every visible row through metadata-expanded
    # physical cache indices, so all cache writes must complete before it starts.
    ori_block_num = pl.tensor.dim(kv_cache, 0)
    kv_cache_flat = pl.reshape(kv_cache, [ori_block_num * BLOCK_SIZE, HEAD_DIM])
    sparse_bias = pl.create_tensor([T, WIN], dtype=pl.FP32)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="swa_cache_insert_valid_bias", allow_early_resolve=True):
        for write_t in pl.range(T):
            write_row_i64 = pl.read(swa_slot_mapping, [write_t])
            if write_row_i64 >= 0:
                write_row = pl.cast(write_row_i64, pl.INDEX)
                kv_cache_flat[write_row : write_row + 1, 0:HEAD_DIM] = kv[write_t : write_t + 1, 0:HEAD_DIM]
        v_col = pl.cast(pl.arange(0, [1, WIN], dtype=pl.INT32), target_type=pl.FP32)
        v_col_m = pl.col_expand(pl.full([T, WIN], dtype=pl.FP32, value=0.0), v_col)
        if T < 8:
            for bias_row in pl.range(T):
                swa_length = pl.read(swa_lens, [bias_row])
                swa_length_f32 = pl.cast(swa_length, target_type=pl.FP32)
                v_delta_row = pl.sub(v_col_m[bias_row : bias_row + 1, :], swa_length_f32)
                v_valid_row = pl.minimum(pl.maximum(pl.neg(v_delta_row), 0.0), 1.0)
                v_indices_row = pl.cast(swa_indices[bias_row : bias_row + 1, 0:WIN], target_type=pl.FP32)
                v_mapped_row = pl.minimum(pl.maximum(pl.add(v_indices_row, 1.0), 0.0), 1.0)
                v_valid_row = pl.mul(v_valid_row, v_mapped_row)
                sparse_bias[bias_row : bias_row + 1, 0:WIN] = pl.mul(pl.sub(v_valid_row, 1.0), -NEG_INF)
        else:
            v_lens = pl.cast(pl.reshape(swa_lens[0:T], [T, 1]), target_type=pl.FP32)
            v_delta = pl.row_expand_sub(v_col_m, v_lens)
            v_valid = pl.minimum(
                pl.maximum(pl.neg(v_delta), 0.0),
                1.0,
            )
            v_indices = pl.cast(swa_indices[0:T, 0:WIN], target_type=pl.FP32)
            v_mapped = pl.minimum(pl.maximum(pl.add(v_indices, 1.0), 0.0), 1.0)
            v_valid = pl.mul(v_valid, v_mapped)
            sparse_bias[0:T, 0:WIN] = pl.mul(pl.sub(v_valid, 1.0), -NEG_INF)
    o_packed = pl.create_tensor([O_GROUPS * T, O_GROUP_IN], dtype=pl.BF16)
    group_merge = pl.array.create(GROUPS_PER_RANK, pl.TASK_ID)
    for local_group in pl.range(GROUPS_PER_RANK):
        group_id = pl.cast(my_rank, pl.INDEX) * GROUPS_PER_RANK + local_group
        group_merge_tid = sparse_attn_swa_packed(
            q, kv_cache, swa_indices, swa_lens, sparse_bias,
            attn_sink, rope_cos_t, rope_sin_t, o_packed, pl.cast(group_id, pl.INT32), out_rope_cos_il, out_rope_sin_signed, out_rope_swap_idx,
        )
        group_merge[local_group] = group_merge_tid
    merge_tid = pl.system.task_dummy(deps=[group_merge])
    o_proj_hc_core(
        o_packed,
        merge_tid,
        wo_a_shard,
        wo_b_shard,
        wo_b_scale,
        x_hc,
        post_t,
        comb_t,
        x_out,
        reduce_window,
        reduce_signal,
        sync_signal,
        my_rank,
        oproj_epoch,
    )

    return x_out


@pl.jit.inline
def clear_swa_oproj_signals(
    completion_anchor: pl.Tensor[[T, HC_MULT, D], pl.FP32],
    reduce_signal: pld.DistributedTensor[[OPROJ_N_RANKS, 1], pl.INT32],
    sync_signal: pld.DistributedTensor[[OPROJ_N_RANKS, 1], pl.INT32],
):
    """Clear this rank's o-projection counters after its last SWA layer.

    The signals are monotonic within a dispatch, so one window carries every
    layer and the caller resets it once -- after the output that proves every
    peer's final notify was observed.
    """
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="oproj_signal_clear"):
        _completion_anchor = pl.read(completion_anchor, [0, 0, 0])
        zero = pl.cast(0, pl.INT32)
        for src in pl.range(OPROJ_N_RANKS):
            pl.write(reduce_signal, [src, 0], zero)
            pl.write(sync_signal, [src, 0], zero)


@pl.jit
def attention_swa_test(
    x_hc: pl.Tensor[[T, HC_MULT, D], pl.FP32],
    gate_w: pl.Tensor[[N_EXPERTS, D], pl.FP32],
    hc_attn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[3], pl.FP32],
    hc_attn_base: pl.Tensor[[MIX_HC], pl.FP32],
    attn_norm_w: pl.Tensor[[D], pl.BF16],
    wq_a: pl.Tensor[[D, Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[Q_LORA, H * HEAD_DIM], pl.INT8],
    wq_b_scale: pl.Tensor[[H * HEAD_DIM], pl.FP32],
    wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16],
    gamma_cq: pl.Tensor[[Q_LORA], pl.BF16],
    gamma_ckv: pl.Tensor[[HEAD_DIM], pl.BF16],
    freqs_cos: pl.Tensor[[MAX_SEQ_LEN, ROPE_HEAD_DIM], pl.BF16],
    freqs_sin: pl.Tensor[[MAX_SEQ_LEN, ROPE_HEAD_DIM], pl.BF16],
    kv_cache: pl.InOut[pl.Tensor[[ORI_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16]],
    swa_slot_mapping: pl.Tensor[[T], pl.INT64],
    swa_indices: pl.Tensor[[T, WIN], pl.INT32],
    swa_lens: pl.Tensor[[T], pl.INT32],
    position_ids: pl.Tensor[[T], pl.INT32],
    attn_sink: pl.Tensor[[H], pl.FP32],
    # Per-rank output-projection group bank
    wo_a_shard: pl.Tensor[[GROUPS_PER_RANK, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b_shard: pl.Tensor[[GROUPS_PER_RANK, D, O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    x_out: pl.Out[pl.Tensor[[T, HC_MULT, D], pl.FP32]],
    reduce_window: pld.DistributedTensor[[OPROJ_REDUCE_ROWS, D], pl.FP32],
    reduce_signal: pld.DistributedTensor[[OPROJ_N_RANKS, 1], pl.INT32],
    sync_signal: pld.DistributedTensor[[OPROJ_N_RANKS, 1], pl.INT32],
    my_rank: pl.Scalar[pl.INT32],
    oproj_epoch: pl.Scalar[pl.INT32],
):
    rope_cos_t = pl.create_tensor([T, ROPE_HEAD_DIM], dtype=pl.BF16)
    rope_sin_t = pl.create_tensor([T, ROPE_HEAD_DIM], dtype=pl.BF16)
    q_rope_cos_il = pl.create_tensor([T, ROPE_HEAD_DIM], dtype=pl.FP32)
    q_rope_sin_signed = pl.create_tensor([T, ROPE_HEAD_DIM], dtype=pl.FP32)
    q_rope_swap_idx = pl.create_tensor([T, ROPE_HEAD_DIM], dtype=pl.INT32)
    out_rope_cos_il = pl.create_tensor([T, ROPE_HEAD_DIM], dtype=pl.FP32)
    out_rope_sin_signed = pl.create_tensor([T, ROPE_HEAD_DIM], dtype=pl.FP32)
    out_rope_swap_idx = pl.create_tensor([SWA_ROPE_ROWS, ROPE_HEAD_DIM], dtype=pl.INT32)
    prepare_swa_metadata(
        freqs_cos,
        freqs_sin,
        position_ids,
        rope_cos_t,
        rope_sin_t,
        q_rope_cos_il,
        q_rope_sin_signed,
        q_rope_swap_idx,
        out_rope_cos_il,
        out_rope_sin_signed,
        out_rope_swap_idx,
    )
    attention_swa(
        x_hc,
        gate_w,
        hc_attn_fn,
        hc_attn_scale,
        hc_attn_base,
        attn_norm_w,
        wq_a,
        wq_b,
        wq_b_scale,
        wkv,
        gamma_cq,
        gamma_ckv,
        rope_cos_t,
        rope_sin_t,
        kv_cache,
        swa_slot_mapping,
        swa_indices,
        swa_lens,
        position_ids,
        attn_sink,
        wo_a_shard,
        wo_b_shard,
        wo_b_scale,
        x_out,
        reduce_window,
        reduce_signal,
        sync_signal,
        my_rank,
        oproj_epoch,
        q_rope_cos_il,
        q_rope_sin_signed,
        q_rope_swap_idx,
        out_rope_cos_il,
        out_rope_sin_signed,
        out_rope_swap_idx,
    )
    clear_swa_oproj_signals(x_out, reduce_signal, sync_signal)
    return x_out


@pl.jit.host
def l3_attention_swa(
    x_hc: pl.Tensor[[OPROJ_N_RANKS, T, HC_MULT, D], pl.FP32],
    gate_w: pl.Tensor[[OPROJ_N_RANKS, N_EXPERTS, D], pl.FP32],
    hc_attn_fn: pl.Tensor[[OPROJ_N_RANKS, MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[OPROJ_N_RANKS, 3], pl.FP32],
    hc_attn_base: pl.Tensor[[OPROJ_N_RANKS, MIX_HC], pl.FP32],
    attn_norm_w: pl.Tensor[[OPROJ_N_RANKS, D], pl.BF16],
    wq_a: pl.Tensor[[OPROJ_N_RANKS, D, Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[OPROJ_N_RANKS, Q_LORA, H * HEAD_DIM], pl.INT8],
    wq_b_scale: pl.Tensor[[OPROJ_N_RANKS, H * HEAD_DIM], pl.FP32],
    wkv: pl.Tensor[[OPROJ_N_RANKS, D, HEAD_DIM], pl.BF16],
    gamma_cq: pl.Tensor[[OPROJ_N_RANKS, Q_LORA], pl.BF16],
    gamma_ckv: pl.Tensor[[OPROJ_N_RANKS, HEAD_DIM], pl.BF16],
    freqs_cos: pl.Tensor[[OPROJ_N_RANKS, MAX_SEQ_LEN, ROPE_HEAD_DIM], pl.BF16],
    freqs_sin: pl.Tensor[[OPROJ_N_RANKS, MAX_SEQ_LEN, ROPE_HEAD_DIM], pl.BF16],
    kv_cache: pl.InOut[pl.Tensor[[OPROJ_N_RANKS, ORI_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16]],
    swa_slot_mapping: pl.Tensor[[OPROJ_N_RANKS, T], pl.INT64],
    swa_indices: pl.Tensor[[OPROJ_N_RANKS, T, WIN], pl.INT32],
    swa_lens: pl.Tensor[[OPROJ_N_RANKS, T], pl.INT32],
    position_ids: pl.Tensor[[OPROJ_N_RANKS, T], pl.INT32],
    attn_sink: pl.Tensor[[OPROJ_N_RANKS, H], pl.FP32],
    wo_a_shard: pl.Tensor[[OPROJ_N_RANKS, GROUPS_PER_RANK, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b_shard: pl.Tensor[[OPROJ_N_RANKS, GROUPS_PER_RANK, D, O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[OPROJ_N_RANKS, D], pl.FP32],
    x_out: pl.Out[pl.Tensor[[OPROJ_N_RANKS, T, HC_MULT, D], pl.FP32]],
):
    """One orchestration per card, sharing the reduce and signal windows."""
    reduce_window_buf = pld.alloc_window_buffer([OPROJ_REDUCE_ROWS, D], dtype=pl.FP32)
    reduce_signal_buf = pld.alloc_window_buffer([OPROJ_N_RANKS, 1], dtype=pl.INT32)
    sync_signal_buf = pld.alloc_window_buffer([OPROJ_N_RANKS, 1], dtype=pl.INT32)
    for r in pl.range(pld.world_size()):
        reduce_window = pld.window(reduce_window_buf, [OPROJ_REDUCE_ROWS, D], dtype=pl.FP32)
        reduce_signal = pld.window(reduce_signal_buf, [OPROJ_N_RANKS, 1], dtype=pl.INT32)
        sync_signal = pld.window(sync_signal_buf, [OPROJ_N_RANKS, 1], dtype=pl.INT32)
        attention_swa_test(x_hc[r], gate_w[r], hc_attn_fn[r], hc_attn_scale[r], hc_attn_base[r], attn_norm_w[r], wq_a[r], wq_b[r], wq_b_scale[r], wkv[r], gamma_cq[r], gamma_ckv[r], freqs_cos[r], freqs_sin[r], kv_cache[r], swa_slot_mapping[r], swa_indices[r], swa_lens[r], position_ids[r], attn_sink[r], wo_a_shard[r], wo_b_shard[r], wo_b_scale[r], x_out[r], reduce_window, reduce_signal, sync_signal, r, OPROJ_FIRST_EPOCH, device=r)


def golden_attention_swa(tensors):
    """End-to-end orchestration for the ratio=0 (SWA) layers.
    Mirrors Block.hc_pre + Attention.forward (decode branch, ratio==0 path: no compressor,
    no indexer, no cmp_kv) + Block.hc_post."""
    import torch

    if __package__:
        from .hc_pre import golden_hc_pre
    else:
        from hc_pre import golden_hc_pre
    if __package__:
        from .qkv_proj_rope import golden_qkv_proj_rope
    else:
        from qkv_proj_rope import golden_qkv_proj_rope
    if __package__:
        from .rmsnorm import golden_rms_norm
    else:
        from rmsnorm import golden_rms_norm
    if __package__:
        from .decode_sparse_attn import golden_sparse_attn_swa as golden_sparse_attn
    else:
        from decode_sparse_attn import golden_sparse_attn_swa as golden_sparse_attn
    if __package__:
        from .hc_post_common import golden_hc_post
    else:
        from models.deepseek_v4_flash_lowlat.hc_post_common import golden_hc_post

    # ---- Block.hc_pre (model.py:691) ----
    x_mixed = torch.zeros(T, D, dtype=torch.bfloat16)
    post_t = torch.zeros(T, HC_MULT)
    comb_t = torch.zeros(T, HC_MULT * HC_MULT)
    golden_hc_pre(
        {
            "x": tensors["x_hc"],
            "hc_fn": tensors["hc_attn_fn"],
            "hc_scale": tensors["hc_attn_scale"],
            "hc_base": tensors["hc_attn_base"],
            "x_mixed": x_mixed,
            "post": post_t,
            "comb": comb_t,
        }
    )

    # ===== Attention.forward (model.py:484-543), ratio==0 branch =====
    position_ids = tensors["position_ids"].to(torch.int64)
    bsz, seqlen = B, S
    win = WIN
    rd = ROPE_HEAD_DIM

    freqs_cos = tensors["freqs_cos"]
    freqs_sin = tensors["freqs_sin"]
    rope_cos_T = torch.empty(T, rd, dtype=freqs_cos.dtype)
    rope_sin_T = torch.empty(T, rd, dtype=freqs_sin.dtype)
    for t in range(T):
        pos = int(position_ids[t].item())
        rope_cos_T[t] = freqs_cos[pos]
        rope_sin_T[t] = freqs_sin[pos]

    # q + win kv (model.py:495-504)
    q = torch.zeros(T, H, HEAD_DIM, dtype=torch.bfloat16)
    kv = torch.zeros(T, HEAD_DIM, dtype=torch.bfloat16)
    qr = torch.zeros(T, Q_LORA, dtype=torch.int8)
    qr_scale = torch.zeros(T, 1, dtype=torch.float32)
    x_normed = golden_rms_norm(x_mixed, tensors["attn_norm_w"])
    golden_qkv_proj_rope(
        {
            "x": x_normed,
            "wq_a": tensors["wq_a"],
            "wq_b": tensors["wq_b"],
            "wq_b_scale": tensors["wq_b_scale"],
            "wkv": tensors["wkv"],
            "rope_cos": rope_cos_T,
            "rope_sin": rope_sin_T,
            "gamma_cq": tensors["gamma_cq"],
            "gamma_ckv": tensors["gamma_ckv"],
            "q": q,
            "kv": kv,
            "qr": qr,  # qr unused on SWA path
            "qr_scale": qr_scale,
        }
    )

    kv_cache = tensors["kv_cache"]
    attn_out = torch.zeros(T, D, dtype=torch.bfloat16)

    # Current decode KV is visible to SWA through the same physical cache slots
    # that metadata points at.
    swa_slot_mapping = tensors["swa_slot_mapping"].to(torch.int64)
    for t in range(T):
        write_row = int(swa_slot_mapping[t].item())
        if write_row >= 0:
            write_blk = write_row // BLOCK_SIZE
            write_intra = write_row % BLOCK_SIZE
            kv_cache[write_blk, write_intra, 0] = kv[t]

    golden_sparse_attn(
        {
            "q": q,
            "ori_kv": kv_cache,
            "swa_indices": tensors["swa_indices"],
            "swa_lens": tensors["swa_lens"],
            "attn_sink": tensors["attn_sink"],
            "freqs_cos": rope_cos_T,
            "freqs_sin": rope_sin_T,
            "wo_a": tensors["wo_a"],
            "wo_b": tensors["wo_b"],
            "wo_b_scale": tensors["wo_b_scale"],
            "attn_out": attn_out,
            "tp_projection": tensors.get("tp_projection", False),
        }
    )

    # ===== Block.hc_post (model.py:694) =====
    y = torch.zeros(T, HC_MULT, D, dtype=torch.float32)
    golden_hc_post(
        {
            "x": attn_out,
            "residual": tensors["x_hc"],
            "post": post_t,
            "comb": comb_t,
            "y": y,
        }
    )

    tensors["x_out"][:] = y


def build_tensor_specs(start_pos=None):
    import torch  # type: ignore[import]

    if __package__:
        from .utils import (
            block_table,
            paged_slot_mapping,
            position_ids_from_starts,
            resolve_start_positions,
            swa_indices_and_lens,
            swa_decode_start_set,
        )
    else:
        from utils import (
            block_table,
            paged_slot_mapping,
            position_ids_from_starts,
            resolve_start_positions,
            swa_indices_and_lens,
            swa_decode_start_set,
        )
    from golden import TensorSpec

    if __package__:
        from .utils import build_rope_tables
    else:
        from utils import build_rope_tables

    shared_freqs_cos, shared_freqs_sin = build_rope_tables(M, 0, dtype=torch.bfloat16)

    def quant_w_per_output_channel(w):
        amax = w.float().abs().amax(dim=0).clamp_min(INT8_AMAX_EPS)
        scale_quant = INT8_SCALE_MAX / amax
        scaled = w.float() * scale_quant.view(1, H * HEAD_DIM)
        w_i32 = torch.round(scaled).to(torch.int32)
        w_i32 = torch.clamp(w_i32, -int(INT8_SCALE_MAX), int(INT8_SCALE_MAX))
        w_i8 = w_i32.to(torch.float16).to(torch.int8)
        return w_i8, (1.0 / scale_quant).float()

    def quant_w_per_row(w):
        amax = w.float().abs().amax(dim=-1).clamp_min(INT8_AMAX_EPS)
        scale_quant = INT8_SCALE_MAX / amax
        scaled = w.float() * scale_quant.unsqueeze(-1)
        w_i32 = torch.round(scaled).to(torch.int32)
        w_i32 = torch.clamp(w_i32, -int(INT8_SCALE_MAX), int(INT8_SCALE_MAX))
        w_i8 = w_i32.to(torch.float16).to(torch.int8)
        return w_i8, (1.0 / scale_quant).float()

    def init_x_hc():
        return torch.empty(T, HC_MULT, D).uniform_(-1, 1)

    # Real layer-0 (SWA) hc_attn scale/base (fn synthetic at real magnitude). A synthetic
    # scale=0.5/base=0 leaves hc_pre post~=1 + near-uniform comb, cancelling attn_out and the
    # hc residual to near-zero in x_out where quant noise blows up the relative tail.
    def init_hc_attn_fn():
        return torch.randn(MIX_HC, HC_DIM) * 0.039

    def init_hc_attn_scale():
        return torch.tensor([2.076026, 0.018729, 0.245936])

    def init_hc_attn_base():
        return torch.tensor(
            [
                3.9083,
                -2.0399,
                -2.2033,
                -2.017,
                -2.4443,
                -10.3158,
                -8.9943,
                -6.3581,
                9.8577,
                -9.5177,
                -24.8724,
                -22.8929,
                -21.545,
                0.7791,
                -3.386,
                1.1948,
                -20.9605,
                -0.7702,
                1.4218,
                -4.8994,
                1.5177,
                -29.7663,
                -30.1413,
                -1.2413,
            ]
        )

    def init_attn_norm_w():
        return torch.ones(D)

    def init_wq_a():
        return torch.randn(D, Q_LORA) / D**0.5

    def init_wq_b():
        return torch.randn(Q_LORA, H * HEAD_DIM) / Q_LORA**0.5

    def init_wkv():
        return torch.randn(D, HEAD_DIM) / D**0.5

    def init_gamma_cq():
        return torch.ones(Q_LORA)

    def init_gamma_ckv():
        return torch.ones(HEAD_DIM)

    def init_freqs_cos():
        return shared_freqs_cos.clone()

    def init_freqs_sin():
        return shared_freqs_sin.clone()

    def init_normalized_cache(shape):
        cache = torch.randn(*shape)
        denom = cache.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(EPS)
        return (cache / denom).to(torch.bfloat16)

    def init_kv_cache():
        return init_normalized_cache((ORI_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM))

    def init_block_table():
        return block_table(batch=B, table_blocks=ORI_TABLE_MAX_BLOCKS, physical_blocks=ORI_BLOCK_NUM)

    def init_attn_sink():
        return torch.zeros(H)

    def init_default_start_pos():
        # Canonical SWA start-position set (sliding-window regimes + 8k long-context).
        return swa_decode_start_set(batch=B, window=WIN)

    def init_start_pos():
        return resolve_start_positions(
            start_pos,
            batch=B,
            seq=S,
            max_seq_len=MAX_SEQ_LEN,
            default_fn=init_default_start_pos,
        )

    def init_position_ids():
        return position_ids_from_starts(init_start_pos(), seq=S).reshape(-1).contiguous()

    def init_swa_slot_mapping():
        return (
            paged_slot_mapping(
                position_ids_from_starts(init_start_pos(), seq=S),
                init_block_table(),
                block_size=BLOCK_SIZE,
            )
            .reshape(-1)
            .contiguous()
        )

    def init_swa_metadata():
        return swa_indices_and_lens(
            position_ids_from_starts(init_start_pos(), seq=S),
            init_block_table(),
            block_size=BLOCK_SIZE,
            window=WIN,
        )

    def init_swa_indices():
        return init_swa_metadata()[0].contiguous()

    def init_swa_lens():
        return init_swa_metadata()[1].contiguous()

    def init_wo_a():
        return torch.randn(O_GROUPS, O_LORA, O_GROUP_IN) / O_GROUP_IN**0.5

    def init_wo_b():
        return torch.randn(D, O_GROUPS * O_LORA) / (O_GROUPS * O_LORA) ** 0.5

    wq_b_bf16 = init_wq_b().to(torch.bfloat16)
    wq_b_i8, wq_b_scale = quant_w_per_output_channel(wq_b_bf16)
    wo_b_bf16 = init_wo_b().to(torch.bfloat16)
    wo_b_i8, wo_b_scale = quant_w_per_row(wo_b_bf16)

    return [
        TensorSpec("x_hc", [T, HC_MULT, D], torch.float32, init_value=init_x_hc),
        TensorSpec(
            "gate_w",
            [N_EXPERTS, D],
            torch.float32,
            init_value=lambda: torch.empty([N_EXPERTS, D], dtype=torch.float32).uniform_(-0.1, 0.1),
        ),
        TensorSpec("hc_attn_fn", [MIX_HC, HC_DIM], torch.float32, init_value=init_hc_attn_fn),
        TensorSpec("hc_attn_scale", [3], torch.float32, init_value=init_hc_attn_scale),
        TensorSpec("hc_attn_base", [MIX_HC], torch.float32, init_value=init_hc_attn_base),
        TensorSpec("attn_norm_w", [D], torch.bfloat16, init_value=init_attn_norm_w),
        TensorSpec("wq_a", [D, Q_LORA], torch.bfloat16, init_value=init_wq_a),
        TensorSpec("wq_b", [Q_LORA, H * HEAD_DIM], torch.int8, init_value=lambda: wq_b_i8),
        TensorSpec("wq_b_scale", [H * HEAD_DIM], torch.float32, init_value=lambda: wq_b_scale),
        TensorSpec("wkv", [D, HEAD_DIM], torch.bfloat16, init_value=init_wkv),
        TensorSpec("gamma_cq", [Q_LORA], torch.bfloat16, init_value=init_gamma_cq),
        TensorSpec("gamma_ckv", [HEAD_DIM], torch.bfloat16, init_value=init_gamma_ckv),
        TensorSpec("freqs_cos", [MAX_SEQ_LEN, ROPE_HEAD_DIM], torch.bfloat16, init_value=init_freqs_cos),
        TensorSpec("freqs_sin", [MAX_SEQ_LEN, ROPE_HEAD_DIM], torch.bfloat16, init_value=init_freqs_sin),
        TensorSpec(
            "kv_cache", [ORI_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM], torch.bfloat16, init_value=init_kv_cache
        ),
        TensorSpec("swa_slot_mapping", [T], torch.int64, init_value=init_swa_slot_mapping),
        TensorSpec("swa_indices", [T, WIN], torch.int32, init_value=init_swa_indices),
        TensorSpec("swa_lens", [T], torch.int32, init_value=init_swa_lens),
        TensorSpec("position_ids", [T], torch.int32, init_value=init_position_ids),
        TensorSpec("attn_sink", [H], torch.float32, init_value=init_attn_sink),
        TensorSpec("wo_a", [O_GROUPS, O_LORA, O_GROUP_IN], torch.bfloat16, init_value=init_wo_a),
        TensorSpec("wo_b", [D, O_GROUPS * O_LORA], torch.int8, init_value=lambda: wo_b_i8),
        TensorSpec("wo_b_scale", [D], torch.float32, init_value=lambda: wo_b_scale),
        TensorSpec("x_out", [T, HC_MULT, D], torch.float32),
    ]


def build_l3_tensor_specs(start_pos=None):
    """The single-card SWA fixture, replicated per rank, with the o-proj weights sharded.

    `run` binds specs positionally, so the two shards must sit exactly where
    `wo_a` / `wo_b` sat in the replicated list.
    """
    import torch
    from golden import TensorSpec

    base = build_tensor_specs(start_pos)
    wo_a = next(s for s in base if s.name == "wo_a").init_value()
    wo_b = next(s for s in base if s.name == "wo_b").init_value()

    def ranked(spec):
        init = spec.init_value
        stacked = None if init is None else (lambda f=init: torch.stack([f()] * OPROJ_N_RANKS, dim=0))
        return TensorSpec(
            spec.name, [OPROJ_N_RANKS] + list(spec.shape), spec.dtype,
            init_value=stacked, resident=spec.resident)

    out = []
    for spec in base:
        if spec.name == "wo_a":
            # Each rank carries its consecutive proj_a group rows.
            out.append(TensorSpec(
                "wo_a_shard", [OPROJ_N_RANKS, GROUPS_PER_RANK, O_LORA, O_GROUP_IN], torch.bfloat16,
                init_value=lambda: torch.stack(
                    [wo_a[r * GROUPS_PER_RANK:(r + 1) * GROUPS_PER_RANK] for r in range(OPROJ_N_RANKS)], dim=0),
                resident="stacked"))
        elif spec.name == "wo_b":
            # Each proj_b group is contiguous in the rank-local bank.
            out.append(TensorSpec(
                "wo_b_shard", [OPROJ_N_RANKS, GROUPS_PER_RANK, D, O_LORA], torch.int8,
                init_value=lambda: torch.stack(
                    [wo_b.reshape(D, O_GROUPS, O_LORA).permute(1, 0, 2)[r * GROUPS_PER_RANK:(r + 1) * GROUPS_PER_RANK] for r in range(OPROJ_N_RANKS)], dim=0),
                resident="stacked"))
        else:
            out.append(ranked(spec))
    return out


def golden_attention_swa_l3(tensors):
    """Per-rank golden: rebuild the full weights from the shards, then reuse the layer's."""

    wo_a, wo_b = OTP.projection_weights(tensors)
    for r in range(OPROJ_N_RANKS):
        per_rank = {k: (v[r] if k not in ("wo_a_shard", "wo_b_shard") else v)
                    for k, v in tensors.items()}
        per_rank["wo_a"] = wo_a
        per_rank["wo_b"] = wo_b
        per_rank["tp_projection"] = True
        golden_attention_swa(per_rank)
        for k, v in per_rank.items():
            if k in tensors and k not in ("wo_a", "wo_b", "wo_a_shard", "wo_b_shard"):
                tensors[k][r] = v


if __name__ == "__main__":
    import argparse
    from models.deepseek_v4_flash_lowlat.utils import is_a2a3_sim
    from golden import ratio_allclose, ratio_reldiff, run
    from pypto.ir.distributed_compiled_program import DistributedConfig

    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("-p", "--platform", type=str, default="a2a3",
                        choices=["a2a3", "a2a3sim", "a5", "a5sim"])
    parser.add_argument("-d", "--device", type=str,
                        default=",".join(str(i) for i in range(OPROJ_N_RANKS)),
                        help=f"comma-separated device ids; need at least {OPROJ_N_RANKS}")
    parser.add_argument("--start-pos", type=int, default=None,
                        help="Uniform fixture-only start_pos override for all batches; "
                             "default (unset) uses the canonical per-batch SWA set that includes the 8k point.")
    parser.add_argument("--enable-chip-swimlane", type=int, nargs="?", const=1, default=0, choices=(0, 1, 2, 4))
    parser.add_argument("--runtime-dir", type=str, default=None)
    parser.add_argument("--golden-data", type=str, default=None)
    parser.add_argument("--dump-passes", action="store_true", default=False)
    parser.add_argument("--sim", action="store_true")
    parser.add_argument("--compile-only", action="store_true", default=False)
    parser.add_argument("--tp", type=int, default=OPROJ_N_RANKS, choices=[1, 2, 4, 8])
    parser.add_argument("--max-seq-len", type=int, default=M.max_position_embeddings)
    parser.add_argument("--spec-tokens", type=int, choices=range(8), default=None)
    args = parser.parse_args()

    device_ids = [int(d) for d in args.device.split(",")]
    assert len(device_ids) >= OPROJ_N_RANKS, f"need at least {OPROJ_N_RANKS} devices, got {device_ids}"

    result = run(
        compile_only=args.compile_only,
        fn=l3_attention_swa,
        specs=build_l3_tensor_specs(args.start_pos),
        golden_fn=golden_attention_swa_l3,
        runtime_dir=args.runtime_dir,
        golden_data=args.golden_data,
        config=dict(
            dump_passes=args.dump_passes,
            distributed_config=DistributedConfig(device_ids=device_ids[:OPROJ_N_RANKS], num_sub_workers=0),
            backend_type=args.platform.removesuffix("sim"),
            execution_mode=args.sim or args.platform.endswith("sim"),
            enable_chip_swimlane=args.enable_chip_swimlane,
        ),
        rtol=1e-2,
        atol=1e-2,
        compare_fn={
            # Tightened from CANN's 1e-2 bar: realistic hc_attn gates keep x_out
            # well-conditioned (0% over 3e-3 across seeds; worst rdiff ~0.16).
            "x_out": ratio_reldiff(diff_thd=3e-3, pct_thd=0.008, max_diff_hd=1),
            "kv_cache": ratio_allclose(atol=1e-4, rtol=1.0 / 128),
        },
    )
    if not result.passed:
        if result.error:
            print(result.error)
        raise SystemExit(1)


    if (
        is_a2a3_sim(args.platform, args.sim) and args.spec_tokens is None
        and args.start_pos is None and args.runtime_dir is None and args.golden_data is None
        and not args.compile_only and (OPROJ_N_RANKS != 8 or S != 6)
    ):
        import subprocess
        from models.deepseek_v4_flash_lowlat.utils import validation_subprocess_command

        child_args = [
            "--platform", "a2a3sim", "--device", ",".join(map(str, range(8))),
            "--tp", "8", "--spec-tokens", "5", "--start-pos", "127", "--max-seq-len", "512",
        ]
        if args.enable_chip_swimlane:
            child_args.extend(("--enable-chip-swimlane", str(args.enable_chip_swimlane)))
        if args.dump_passes:
            child_args.append("--dump-passes")
        subprocess.run(validation_subprocess_command(*child_args), check=True)
