# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: devices=2
"""DeepSeek-V4 HCA (Hierarchical Compressed Attention) decode orchestration — `compress_ratio == 128` path.
Active in layers 3/5 of the model (2 of the 8 layers in demo). Has the main compressor (ratio=128,
overlap=False) but NO indexer; the compressed-portion topk for sparse_attn comes from a deterministic
index computation, not from a learned indexer score.
Companion files: attention_swa.py (ratio=0)
                 attention_csa_draft.py (ratio=4)."""


if __package__:
    from .qkv_proj_rope import prepare_qkv_rope_metadata
else:
    from qkv_proj_rope import prepare_qkv_rope_metadata
if __package__:
    from .decode_sparse_attn import prepare_hca_output_rope, H_TILE as HCA_ROPE_ROWS
else:
    from decode_sparse_attn import prepare_hca_output_rope, H_TILE as HCA_ROPE_ROWS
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
        DECODE_SEQ,
        BLOCK_SIZE,
        C128_COMPRESSOR_BLOCK_SIZE,
        DECODE_CMP_BLOCK_NUM,
        DECODE_ORI_BLOCK_NUM,
        KV_CMP_MAX_BLOCKS,
        KV_ORI_MAX_BLOCKS,
        KV_ORI_TABLE_MAX_BLOCKS,
    )
else:
    from decode_shapes import DECODE_BATCH, DECODE_SEQ, BLOCK_SIZE, C128_COMPRESSOR_BLOCK_SIZE, DECODE_CMP_BLOCK_NUM, DECODE_ORI_BLOCK_NUM, KV_CMP_MAX_BLOCKS, KV_ORI_MAX_BLOCKS, KV_ORI_TABLE_MAX_BLOCKS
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
    from .kv_proj_rope import rope_interleave
else:
    from kv_proj_rope import rope_interleave
if __package__:
    from .decode_compressors import compressor_ratio128
else:
    from decode_compressors import compressor_ratio128
if __package__:
    from .decode_sparse_attn import sparse_attn_hca_packed, HCA_CMP_TOPK as HCA_SPARSE_CMP_TOPK
else:
    from decode_sparse_attn import sparse_attn_hca_packed, HCA_CMP_TOPK as HCA_SPARSE_CMP_TOPK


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

# kernel-local (HCA: ratio-128 main compressor, no indexer)
COMPRESS_RATIO = 128  # HCA
CMP_STORAGE_BLOCK_SIZE = BLOCK_SIZE // COMPRESS_RATIO
OVERLAP = COMPRESS_RATIO == 4   # always False for HCA
COFF = 1 + int(OVERLAP)         # always 1 for HCA
MAIN_OUT_DIM = COFF * HEAD_DIM
ORI_MAX_BLOCKS = KV_ORI_MAX_BLOCKS
ORI_TABLE_MAX_BLOCKS = KV_ORI_TABLE_MAX_BLOCKS
ORI_BLOCK_NUM = DECODE_ORI_BLOCK_NUM
ORI_BLOCK_NUM_DYN = pl.dynamic('LOWLAT_TARGET_ORI_BLOCK_NUM_DYN')
CMP_MAX_BLOCKS = KV_CMP_MAX_BLOCKS
CMP_BLOCK_NUM = DECODE_CMP_BLOCK_NUM
CMP_BLOCK_NUM_DYN = pl.dynamic('LOWLAT_TARGET_CMP_BLOCK_NUM_DYN')
# Main compressor state pool (kv + score channels merged into one paged FP32 buffer).
COMPRESS_STATE_BLOCK_SIZE = C128_COMPRESSOR_BLOCK_SIZE
COMPRESS_STATE_PHYSICAL_BLOCKS = 64
COMPRESS_STATE_MAX_BLOCKS = (MAX_SEQ_LEN + COMPRESS_STATE_BLOCK_SIZE - 1) // COMPRESS_STATE_BLOCK_SIZE
COMPRESS_STATE_BLOCK_NUM = COMPRESS_STATE_PHYSICAL_BLOCKS
COMPRESS_STATE_BLOCK_NUM_DYN = pl.dynamic('LOWLAT_TARGET_HCA_STATE_BLOCK_NUM_DYN')
COMPRESS_STATE_DIM = 2 * MAIN_OUT_DIM
COMPRESS_TOPK = MAX_SEQ_LEN // COMPRESS_RATIO   # demo 32; flash 128 (= 16384/128); max compressed positions
if COMPRESS_TOPK == 0:
    raise ValueError(f"HCA decode requires a context capacity of at least {COMPRESS_RATIO}")
# HCA has no indexer: the compressed tail is every slot the cache holds, so the
# only bound is the cache capacity (`index_topk` belongs to the ratio-4 indexer).
# Longest context served = COMPRESS_TOPK * COMPRESS_RATIO = MAX_SEQ_LEN.
HCA_TOPK_LIMIT = COMPRESS_TOPK

HCA_CMP_TOPK = HCA_SPARSE_CMP_TOPK

# tiling
SPARSE_ROPE_TILE = 16
SPARSE_ROPE_INTERLEAVE_TILE = 2 * SPARSE_ROPE_TILE
HCA_LENGTH_TOKEN_TILE = 8
HCA_WB_TOKEN_TILE = 8  # tokens per cache-writeback SPMD block


# Each rank warms and multiplies its consecutive output-projection groups.
# The local bank holds every owned group contiguously. Names mirror
# decode_csa.py; a pl.jit tensor annotation cannot carry a dotted name, so the
# OTP.* values are aliased here.
WO_A_FLAT = GROUPS_PER_RANK * O_LORA * O_GROUP_IN
WO_B_FLAT = D * GROUPS_PER_RANK * O_LORA
OPROJ_N_RANKS = OTP.N_RANKS
OPROJ_REDUCE_ROWS = OTP.REDUCE_WINDOW_ROWS
OPROJ_FIRST_EPOCH = OTP.FIRST_EPOCH




@pl.jit.inline(auto_scope=False)
def _write_hca_lengths(
    length_block: pl.Scalar[pl.INDEX],
    position_ids: pl.Tensor[[T], pl.INT32],
    kv_seq_lens: pl.Tensor[[B], pl.INT32],
    cmp_seq_lens: pl.Tensor[[T], pl.INT32],
):
    length_t0 = length_block * HCA_LENGTH_TOKEN_TILE
    for length_dt in pl.range(HCA_LENGTH_TOKEN_TILE):
        length_t = length_t0 + length_dt
        if length_t < T:
            length_b = length_t // S
            length_pos = pl.read(position_ids, [length_t])
            length_kv = pl.read(kv_seq_lens, [length_b])
            length_valid = pl.min(HCA_TOPK_LIMIT, pl.min((length_pos + 1) // COMPRESS_RATIO, length_kv // COMPRESS_RATIO))
            pl.write(cmp_seq_lens, [length_t], pl.cast(pl.max(length_valid, 0), pl.INT32))


@pl.jit.inline
def prepare_hca_metadata(freqs_cos: pl.Tensor[[MAX_SEQ_LEN, ROPE_HEAD_DIM], pl.BF16], freqs_sin: pl.Tensor[[MAX_SEQ_LEN, ROPE_HEAD_DIM], pl.BF16], position_ids: pl.Tensor[[T], pl.INT32], kv_seq_lens: pl.Tensor[[B], pl.INT32], rope_cos_t: pl.Out[pl.Tensor[[T, ROPE_HEAD_DIM], pl.BF16]], rope_sin_t: pl.Out[pl.Tensor[[T, ROPE_HEAD_DIM], pl.BF16]], cmp_cos_il: pl.Out[pl.Tensor[[B, ROPE_HEAD_DIM], pl.FP32]], cmp_sin_signed: pl.Out[pl.Tensor[[B, ROPE_HEAD_DIM], pl.FP32]], cmp_seq_lens: pl.Out[pl.Tensor[[T], pl.INT32]], q_rope_cos_il: pl.Out[pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32]], q_rope_sin_signed: pl.Out[pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32]], q_rope_swap_idx: pl.Out[pl.Tensor[[T, ROPE_HEAD_DIM], pl.INT32]], out_rope_cos_il: pl.Out[pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32]], out_rope_sin_signed: pl.Out[pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32]], out_rope_swap_idx: pl.Out[pl.Tensor[[HCA_ROPE_ROWS, ROPE_HEAD_DIM], pl.INT32]]):
    cmp_cos = pl.create_tensor([B, ROPE_HEAD_DIM // 2], dtype=pl.FP32)
    cmp_sin = pl.create_tensor([B, ROPE_HEAD_DIM // 2], dtype=pl.FP32)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint='hca_rope', allow_early_resolve=True):
        for b in pl.range(B):
            first_t = b * S
            first_pos_b = pl.read(position_ids, [first_t])
            cmp_offset_b = COMPRESS_RATIO - first_pos_b % COMPRESS_RATIO
            cmp_pos_b = pl.cast(first_pos_b + cmp_offset_b - COMPRESS_RATIO, pl.INDEX)
            cmp_cos_row = freqs_cos[cmp_pos_b:cmp_pos_b + 1, 0:ROPE_HEAD_DIM // 2]
            cmp_sin_row = freqs_sin[cmp_pos_b:cmp_pos_b + 1, 0:ROPE_HEAD_DIM // 2]
            cmp_cos[b:b + 1, 0:ROPE_HEAD_DIM // 2] = pl.cast(cmp_cos_row, target_type=pl.FP32)
            cmp_sin[b:b + 1, 0:ROPE_HEAD_DIM // 2] = pl.cast(cmp_sin_row, target_type=pl.FP32)
            for s in pl.range(S):
                t = b * S + s
                pos_b = pl.cast(pl.read(position_ids, [t]), pl.INDEX)
                step_cos_row = pl.cast(freqs_cos[pos_b:pos_b + 1, 0:ROPE_HEAD_DIM], target_type=pl.FP32)
                step_sin_row = pl.cast(freqs_sin[pos_b:pos_b + 1, 0:ROPE_HEAD_DIM], target_type=pl.FP32)
                rope_cos_t[t:t + 1, 0:ROPE_HEAD_DIM] = pl.cast(step_cos_row, target_type=pl.BF16, mode='rint')
                rope_sin_t[t:t + 1, 0:ROPE_HEAD_DIM] = pl.cast(step_sin_row, target_type=pl.BF16, mode='rint')
    rope_interleave(cmp_cos, cmp_sin, cmp_cos_il, cmp_sin_signed, ROWS=-1)
    if T <= HCA_LENGTH_TOKEN_TILE:
        for worker in pl.spmd(1, name_hint="hca_lengths", allow_early_resolve=True):
            _write_hca_lengths(pl.const(0, pl.INDEX), position_ids, kv_seq_lens, cmp_seq_lens)
    else:
        work_items = (T + HCA_LENGTH_TOKEN_TILE - 1) // HCA_LENGTH_TOKEN_TILE
        workers = pl.min(work_items, pl.cast(pl.system.available_aiv_count(), pl.INDEX))
        for worker in pl.spmd(workers, name_hint='hca_lengths', allow_early_resolve=True):
            worker_stride = pl.cast(pl.tile.get_block_num(), pl.INDEX)
            for length_block in pl.range(worker, work_items, worker_stride):
                _write_hca_lengths(length_block, position_ids, kv_seq_lens, cmp_seq_lens)
    prepare_qkv_rope_metadata(rope_cos_t, rope_sin_t, q_rope_cos_il, q_rope_sin_signed, q_rope_swap_idx)
    prepare_hca_output_rope(rope_cos_t, rope_sin_t, out_rope_cos_il, out_rope_sin_signed, out_rope_swap_idx)


@pl.jit.inline(auto_scope=False)
def _write_hca_cache_block(
    wb_blk: pl.Scalar[pl.INDEX],
    ori_slot_mapping: pl.Tensor[[T], pl.INT64],
    kv: pl.Tensor[[T, HEAD_DIM], pl.BF16],
    kv_cache_flat: pl.Tensor,
):
    wb_t0 = wb_blk * HCA_WB_TOKEN_TILE
    for write_dt in pl.range(HCA_WB_TOKEN_TILE):
        write_t = wb_t0 + write_dt
        if write_t < T:
            write_row_i64 = pl.read(ori_slot_mapping, [write_t])
            if write_row_i64 >= 0:
                write_row = pl.cast(write_row_i64, pl.INDEX)
                kv_cache_flat[write_row : write_row + 1, 0:HEAD_DIM] = kv[
                    write_t : write_t + 1, 0:HEAD_DIM
                ]


@pl.jit.inline
def attention_hca(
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
    cmp_cos_il: pl.Tensor[[B, ROPE_HEAD_DIM], pl.FP32],
    cmp_sin_signed: pl.Tensor[[B, ROPE_HEAD_DIM], pl.FP32],
    cmp_seq_lens: pl.Tensor[[T], pl.INT32],
    # main compressor (head_dim=HEAD_DIM, ratio=128, overlap=False)
    cmp_wkv: pl.Tensor[[MAIN_OUT_DIM, D], pl.BF16],
    cmp_wgate: pl.Tensor[[MAIN_OUT_DIM, D], pl.BF16],
    cmp_ape: pl.Tensor[[COMPRESS_RATIO, MAIN_OUT_DIM], pl.FP32],
    cmp_norm_w: pl.Tensor[[HEAD_DIM], pl.BF16],
    compress_state: pl.Tensor[
        [COMPRESS_STATE_BLOCK_NUM_DYN, COMPRESS_STATE_BLOCK_SIZE, COMPRESS_STATE_DIM], pl.FP32
    ],
    compress_state_block_table: pl.Tensor[[B, COMPRESS_STATE_MAX_BLOCKS], pl.INT32],
    # KV cache split into ori (sliding window) and cmp (compressed) pools to match sparse_attn's contract.
    # cmp_kv is shared with the compressor: it writes the compressed row directly into this pool.
    kv_cache: pl.Tensor[[ORI_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    cmp_kv: pl.Tensor[[CMP_BLOCK_NUM_DYN, CMP_STORAGE_BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    cmp_block_table: pl.Tensor[[B, CMP_MAX_BLOCKS], pl.INT32],
    ori_slot_mapping: pl.Tensor[[T], pl.INT64],
    window_swa_indices: pl.Tensor[[T, WIN], pl.INT32],
    window_swa_lens: pl.Tensor[[T], pl.INT32],
    cmp_slot_mapping: pl.Tensor[[T], pl.INT64],
    state_slot_mapping: pl.Tensor[[T], pl.INT64],
    position_ids: pl.Tensor[[T], pl.INT32],
    kv_seq_lens: pl.Tensor[[B], pl.INT32],
    # sparse_attn
    attn_sink: pl.Tensor[[H], pl.FP32],
    # Per-rank output-projection group bank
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
    out_rope_swap_idx: pl.Tensor[[HCA_ROPE_ROWS, ROPE_HEAD_DIM], pl.INT32],
):
    """HCA decode orchestration for compress_ratio=128."""
    post_t = pl.create_tensor([T, HC_MULT], dtype=pl.FP32)
    comb_t = pl.create_tensor([T, HC_MULT * HC_MULT], dtype=pl.FP32)
    x_normed = pl.create_tensor([T, D], dtype=pl.BF16)
    if T == 6:
        rms_tid = hc_pre_norm(x_hc, hc_attn_fn, hc_attn_scale, hc_attn_base, attn_norm_w, x_normed, post_t, comb_t)
    else:
        x_mixed = pl.create_tensor([T, D], dtype=pl.BF16)
        hc_pre(x_hc, hc_attn_fn, hc_attn_scale, hc_attn_base, x_mixed, post_t, comb_t)
        rms_tid = rms_norm(x_mixed, attn_norm_w, x_normed)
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
    qr = pl.create_tensor([T, Q_LORA], dtype=pl.INT8)  # unused on HCA path
    qr_scale = pl.create_tensor([T, 1], dtype=pl.FP32)
    first_head = pl.cast(my_rank, pl.INT32) * GROUPS_PER_RANK * (H // O_GROUPS)
    qkv_proj_rope(
        x_normed, wq_a, wq_b, wq_b_scale, wkv,
        rope_cos_t, rope_sin_t, gamma_cq, gamma_ckv,
        q, kv, qr, qr_scale, rms_tid,
        first_head, GROUPS_PER_RANK * (H // O_GROUPS), q_rope_cos_il, q_rope_sin_signed, q_rope_swap_idx,
    )

    ori_block_num = pl.tensor.dim(kv_cache, 0)
    kv_cache_flat = pl.reshape(kv_cache, [ori_block_num * BLOCK_SIZE, HEAD_DIM])
    if T <= HCA_WB_TOKEN_TILE:
        for worker in pl.spmd(1, name_hint="hca_cache_writeback", allow_early_resolve=True):
            _write_hca_cache_block(pl.const(0, pl.INDEX), ori_slot_mapping, kv, kv_cache_flat)
    else:
        work_items = (T + HCA_WB_TOKEN_TILE - 1) // HCA_WB_TOKEN_TILE
        workers = pl.min(work_items, pl.cast(pl.system.available_aiv_count(), pl.INDEX))
        for worker in pl.spmd(workers, name_hint='hca_cache_writeback', allow_early_resolve=True):
            worker_stride = pl.cast(pl.tile.get_block_num(), pl.INDEX)
            for wb_blk in pl.range(worker, work_items, worker_stride):
                _write_hca_cache_block(wb_blk, ori_slot_mapping, kv, kv_cache_flat)

    x_normed_bsd = pl.reshape(x_normed, [B, S, D])
    cmp_kv_proj = pl.create_tensor([B, S, HEAD_DIM], dtype=pl.FP32)
    position_ids_bsd = pl.reshape(position_ids, [B, S])
    cmp_slot_mapping_bsd = pl.reshape(cmp_slot_mapping, [B, S])
    state_slot_mapping_bsd = pl.reshape(state_slot_mapping, [B, S])
    compressor_ratio128(
        x_normed_bsd,
        cmp_kv_proj,
        compress_state,
        compress_state_block_table,
        cmp_wkv,
        cmp_wgate,
        cmp_ape,
        cmp_norm_w,
        cmp_cos_il,
        cmp_sin_signed,
        cmp_kv,
        position_ids_bsd,
        cmp_slot_mapping_bsd,
        state_slot_mapping_bsd,
        late_dep,
    )

    o_packed = pl.create_tensor([O_GROUPS * T, O_GROUP_IN], dtype=pl.BF16)
    group_merge = pl.array.create(GROUPS_PER_RANK, pl.TASK_ID)
    for local_group in pl.range(GROUPS_PER_RANK):
        group_id = pl.cast(my_rank, pl.INDEX) * GROUPS_PER_RANK + local_group
        group_merge_tid = sparse_attn_hca_packed(
            q, kv_cache, window_swa_indices, window_swa_lens,
            cmp_kv, cmp_block_table, cmp_seq_lens,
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

    return x_out, x_normed


@pl.jit.inline
def clear_hca_oproj_signals(
    completion_anchor: pl.Tensor[[T, HC_MULT, D], pl.FP32],
    reduce_signal: pld.DistributedTensor[[OPROJ_N_RANKS, 1], pl.INT32],
    sync_signal: pld.DistributedTensor[[OPROJ_N_RANKS, 1], pl.INT32],
):
    """Clear this rank's o-projection counters after its last HCA layer.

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
def attention_hca_test(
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
    cmp_wkv: pl.Tensor[[MAIN_OUT_DIM, D], pl.BF16],
    cmp_wgate: pl.Tensor[[MAIN_OUT_DIM, D], pl.BF16],
    cmp_ape: pl.Tensor[[COMPRESS_RATIO, MAIN_OUT_DIM], pl.FP32],
    cmp_norm_w: pl.Tensor[[HEAD_DIM], pl.BF16],
    compress_state: pl.InOut[pl.Tensor[
        [COMPRESS_STATE_BLOCK_NUM_DYN, COMPRESS_STATE_BLOCK_SIZE, COMPRESS_STATE_DIM], pl.FP32
    ]],
    compress_state_block_table: pl.Tensor[[B, COMPRESS_STATE_MAX_BLOCKS], pl.INT32],
    kv_cache: pl.InOut[pl.Tensor[[ORI_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16]],
    cmp_kv: pl.InOut[pl.Tensor[[CMP_BLOCK_NUM_DYN, CMP_STORAGE_BLOCK_SIZE, 1, HEAD_DIM], pl.BF16]],
    cmp_block_table: pl.Tensor[[B, CMP_MAX_BLOCKS], pl.INT32],
    ori_slot_mapping: pl.Tensor[[T], pl.INT64],
    window_swa_indices: pl.Tensor[[T, WIN], pl.INT32],
    window_swa_lens: pl.Tensor[[T], pl.INT32],
    cmp_slot_mapping: pl.Tensor[[T], pl.INT64],
    state_slot_mapping: pl.Tensor[[T], pl.INT64],
    position_ids: pl.Tensor[[T], pl.INT32],
    kv_seq_lens: pl.Tensor[[B], pl.INT32],
    attn_sink: pl.Tensor[[H], pl.FP32],
    wo_a_shard: pl.Tensor[[GROUPS_PER_RANK, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b_shard: pl.Tensor[[GROUPS_PER_RANK, D, O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    x_out: pl.Out[pl.Tensor[[T, HC_MULT, D], pl.FP32]],
    x_normed: pl.Out[pl.Tensor[[T, D], pl.BF16]],
    reduce_window: pld.DistributedTensor[[OPROJ_REDUCE_ROWS, D], pl.FP32],
    reduce_signal: pld.DistributedTensor[[OPROJ_N_RANKS, 1], pl.INT32],
    sync_signal: pld.DistributedTensor[[OPROJ_N_RANKS, 1], pl.INT32],
    my_rank: pl.Scalar[pl.INT32],
    oproj_epoch: pl.Scalar[pl.INT32],
):
    rope_cos_t = pl.create_tensor([T, ROPE_HEAD_DIM], dtype=pl.BF16)
    rope_sin_t = pl.create_tensor([T, ROPE_HEAD_DIM], dtype=pl.BF16)
    cmp_cos_il = pl.create_tensor([B, ROPE_HEAD_DIM], dtype=pl.FP32)
    cmp_sin_signed = pl.create_tensor([B, ROPE_HEAD_DIM], dtype=pl.FP32)
    cmp_seq_lens = pl.create_tensor([T], dtype=pl.INT32)
    q_rope_cos_il = pl.create_tensor([T, ROPE_HEAD_DIM], dtype=pl.FP32)
    q_rope_sin_signed = pl.create_tensor([T, ROPE_HEAD_DIM], dtype=pl.FP32)
    q_rope_swap_idx = pl.create_tensor([T, ROPE_HEAD_DIM], dtype=pl.INT32)
    out_rope_cos_il = pl.create_tensor([T, ROPE_HEAD_DIM], dtype=pl.FP32)
    out_rope_sin_signed = pl.create_tensor([T, ROPE_HEAD_DIM], dtype=pl.FP32)
    out_rope_swap_idx = pl.create_tensor([HCA_ROPE_ROWS, ROPE_HEAD_DIM], dtype=pl.INT32)
    prepare_hca_metadata(
        freqs_cos,
        freqs_sin,
        position_ids,
        kv_seq_lens,
        rope_cos_t,
        rope_sin_t,
        cmp_cos_il,
        cmp_sin_signed,
        cmp_seq_lens,
        q_rope_cos_il,
        q_rope_sin_signed,
        q_rope_swap_idx,
        out_rope_cos_il,
        out_rope_sin_signed,
        out_rope_swap_idx,
    )
    _, normalized = attention_hca(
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
        cmp_cos_il,
        cmp_sin_signed,
        cmp_seq_lens,
        cmp_wkv,
        cmp_wgate,
        cmp_ape,
        cmp_norm_w,
        compress_state,
        compress_state_block_table,
        kv_cache,
        cmp_kv,
        cmp_block_table,
        ori_slot_mapping,
        window_swa_indices,
        window_swa_lens,
        cmp_slot_mapping,
        state_slot_mapping,
        position_ids,
        kv_seq_lens,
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
    x_normed[:, :] = normalized
    clear_hca_oproj_signals(x_out, reduce_signal, sync_signal)
    return x_out


@pl.jit.host
def l3_attention_hca(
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
    cmp_wkv: pl.Tensor[[OPROJ_N_RANKS, MAIN_OUT_DIM, D], pl.BF16],
    cmp_wgate: pl.Tensor[[OPROJ_N_RANKS, MAIN_OUT_DIM, D], pl.BF16],
    cmp_ape: pl.Tensor[[OPROJ_N_RANKS, COMPRESS_RATIO, MAIN_OUT_DIM], pl.FP32],
    cmp_norm_w: pl.Tensor[[OPROJ_N_RANKS, HEAD_DIM], pl.BF16],
    compress_state: pl.InOut[pl.Tensor[
        [OPROJ_N_RANKS, COMPRESS_STATE_BLOCK_NUM_DYN, COMPRESS_STATE_BLOCK_SIZE, COMPRESS_STATE_DIM], pl.FP32
    ]],
    compress_state_block_table: pl.Tensor[[OPROJ_N_RANKS, B, COMPRESS_STATE_MAX_BLOCKS], pl.INT32],
    kv_cache: pl.InOut[pl.Tensor[[OPROJ_N_RANKS, ORI_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16]],
    cmp_kv: pl.InOut[pl.Tensor[[OPROJ_N_RANKS, CMP_BLOCK_NUM_DYN, CMP_STORAGE_BLOCK_SIZE, 1, HEAD_DIM], pl.BF16]],
    cmp_block_table: pl.Tensor[[OPROJ_N_RANKS, B, CMP_MAX_BLOCKS], pl.INT32],
    ori_slot_mapping: pl.Tensor[[OPROJ_N_RANKS, T], pl.INT64],
    window_swa_indices: pl.Tensor[[OPROJ_N_RANKS, T, WIN], pl.INT32],
    window_swa_lens: pl.Tensor[[OPROJ_N_RANKS, T], pl.INT32],
    cmp_slot_mapping: pl.Tensor[[OPROJ_N_RANKS, T], pl.INT64],
    state_slot_mapping: pl.Tensor[[OPROJ_N_RANKS, T], pl.INT64],
    position_ids: pl.Tensor[[OPROJ_N_RANKS, T], pl.INT32],
    kv_seq_lens: pl.Tensor[[OPROJ_N_RANKS, B], pl.INT32],
    attn_sink: pl.Tensor[[OPROJ_N_RANKS, H], pl.FP32],
    wo_a_shard: pl.Tensor[[OPROJ_N_RANKS, GROUPS_PER_RANK, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b_shard: pl.Tensor[[OPROJ_N_RANKS, GROUPS_PER_RANK, D, O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[OPROJ_N_RANKS, D], pl.FP32],
    x_out: pl.Out[pl.Tensor[[OPROJ_N_RANKS, T, HC_MULT, D], pl.FP32]],
    x_normed: pl.Out[pl.Tensor[[OPROJ_N_RANKS, T, D], pl.BF16]],
):
    """One orchestration per card, sharing the reduce and signal windows."""
    reduce_window_buf = pld.alloc_window_buffer([OPROJ_REDUCE_ROWS, D], dtype=pl.FP32)
    reduce_signal_buf = pld.alloc_window_buffer([OPROJ_N_RANKS, 1], dtype=pl.INT32)
    sync_signal_buf = pld.alloc_window_buffer([OPROJ_N_RANKS, 1], dtype=pl.INT32)
    for r in pl.range(pld.world_size()):
        reduce_window = pld.window(reduce_window_buf, [OPROJ_REDUCE_ROWS, D], dtype=pl.FP32)
        reduce_signal = pld.window(reduce_signal_buf, [OPROJ_N_RANKS, 1], dtype=pl.INT32)
        sync_signal = pld.window(sync_signal_buf, [OPROJ_N_RANKS, 1], dtype=pl.INT32)
        attention_hca_test(x_hc[r], gate_w[r], hc_attn_fn[r], hc_attn_scale[r], hc_attn_base[r], attn_norm_w[r], wq_a[r], wq_b[r], wq_b_scale[r], wkv[r], gamma_cq[r], gamma_ckv[r], freqs_cos[r], freqs_sin[r], cmp_wkv[r], cmp_wgate[r], cmp_ape[r], cmp_norm_w[r], compress_state[r], compress_state_block_table[r], kv_cache[r], cmp_kv[r], cmp_block_table[r], ori_slot_mapping[r], window_swa_indices[r], window_swa_lens[r], cmp_slot_mapping[r], state_slot_mapping[r], position_ids[r], kv_seq_lens[r], attn_sink[r], wo_a_shard[r], wo_b_shard[r], wo_b_scale[r], x_out[r], x_normed[r], reduce_window, reduce_signal, sync_signal, r, OPROJ_FIRST_EPOCH, device=r)


def golden_attention_hca(tensors):
    """End-to-end orchestration for the ratio=128 (HCA) layers.
    Mirrors Block.hc_pre + Attention.forward (decode branch, ratio==128 path: main compressor only,
    no indexer, compress_topk_idxs computed deterministically) + Block.hc_post."""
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
        from .decode_compressors import golden_compressor_ratio128 as golden_compressor
    else:
        from decode_compressors import golden_compressor_ratio128 as golden_compressor
    if __package__:
        from .decode_sparse_attn import golden_sparse_attn_hca as golden_sparse_attn
    else:
        from decode_sparse_attn import golden_sparse_attn_hca as golden_sparse_attn
    if __package__:
        from .hc_post_common import golden_hc_post
    else:
        from models.deepseek_v4_flash_lowlat.hc_post_common import golden_hc_post

    # ---- Block.hc_pre ----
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

    # ===== Attention.forward, ratio==128 branch =====
    position_ids = tensors["position_ids"].to(torch.int64)
    kv_seq_lens = tensors["kv_seq_lens"].to(torch.int64)
    win = WIN
    ratio = COMPRESS_RATIO
    rd = ROPE_HEAD_DIM

    freqs_cos = tensors["freqs_cos"]
    freqs_sin = tensors["freqs_sin"]
    rope_cos_T = torch.empty(T, rd, dtype=freqs_cos.dtype)
    rope_sin_T = torch.empty(T, rd, dtype=freqs_sin.dtype)
    for t in range(T):
        pos = int(position_ids[t].item())
        rope_cos_T[t] = freqs_cos[pos]
        rope_sin_T[t] = freqs_sin[pos]

    # q + win kv (W8A8 q_proj)
    q = torch.zeros(T, H, HEAD_DIM, dtype=torch.bfloat16)
    kv = torch.zeros(T, HEAD_DIM, dtype=torch.bfloat16)
    qr = torch.zeros(T, Q_LORA, dtype=torch.int8)
    qr_scale = torch.zeros(T, 1, dtype=torch.float32)
    x_normed = golden_rms_norm(x_mixed, tensors["attn_norm_w"])
    if "x_normed" in tensors:
        tensors["x_normed"].copy_(x_normed)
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
            "qr": qr,  # qr unused on HCA path
            "qr_scale": qr_scale,
        }
    )

    kv_cache = tensors["kv_cache"]
    window_swa_indices = tensors["window_swa_indices"]
    window_swa_lens = tensors["window_swa_lens"]
    cmp_kv = tensors["cmp_kv"]
    cmp_block_table = tensors["cmp_block_table"]
    attn_out = torch.zeros(T, D, dtype=torch.bfloat16)

    half_rd = rd // 2
    cmp_cos = torch.empty(B, half_rd, dtype=torch.float32)
    cmp_sin = torch.empty(B, half_rd, dtype=torch.float32)
    for b in range(B):
        first_pos_b = int(position_ids[b * S].item())
        cmp_offset_b = ratio - (first_pos_b % ratio)
        cmp_pos_b = first_pos_b + cmp_offset_b - ratio
        cmp_cos[b] = freqs_cos[cmp_pos_b, :half_rd].float()
        cmp_sin[b] = freqs_sin[cmp_pos_b, :half_rd].float()

    cmp_kv_proj = torch.zeros(B, S, HEAD_DIM, dtype=torch.float32)
    position_ids_bsd = position_ids.reshape(B, S).to(torch.int32).contiguous()
    cmp_slot_mapping_bsd = tensors["cmp_slot_mapping"].reshape(B, S).to(torch.int64).contiguous()
    state_slot_mapping_bsd = tensors["state_slot_mapping"].reshape(B, S).to(torch.int64).contiguous()
    golden_compressor(
        {
            "x": x_normed.reshape(B, S, D),
            "kv": cmp_kv_proj,
            "compress_state": tensors["compress_state"],
            "compress_state_block_table": tensors["compress_state_block_table"],
            "wkv": tensors["cmp_wkv"],
            "wgate": tensors["cmp_wgate"],
            "ape": tensors["cmp_ape"],
            "norm_w": tensors["cmp_norm_w"],
            "cos": cmp_cos,
            "sin": cmp_sin,
            "cmp_kv_cache": cmp_kv,
            "position_ids": position_ids_bsd,
            "cmp_slot_mapping": cmp_slot_mapping_bsd,
            "state_slot_mapping": state_slot_mapping_bsd,
        }
    )

    ori_slot_mapping = tensors["ori_slot_mapping"].to(torch.int64)
    for t in range(T):
        write_row = int(ori_slot_mapping[t].item())
        if write_row >= 0:
            write_blk = write_row // BLOCK_SIZE
            write_intra = write_row % BLOCK_SIZE
            kv_cache[write_blk, write_intra, 0] = kv[t]

    topk_all = torch.full((T, HCA_CMP_TOPK), -1, dtype=torch.int32)
    for t in range(T):
        b = t // S
        abs_pos = int(position_ids[t].item())
        cmp_valid = min(HCA_TOPK_LIMIT, (abs_pos + 1) // ratio, int(kv_seq_lens[b].item()) // ratio)
        if cmp_valid:
            topk_all[t, :cmp_valid] = torch.arange(cmp_valid, dtype=torch.int32)

    golden_sparse_attn(
        {
            "q": q,
            "ori_kv": kv_cache,
            "window_swa_indices": window_swa_indices,
            "cmp_kv": cmp_kv,
            "cmp_block_table": cmp_block_table,
            "cmp_sparse_indices": topk_all,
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

    # ===== Block.hc_post =====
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
            compressed_slot_mapping,
            hca_decode_start_set,
            kv_seq_lens_from_starts,
            ori_slot_mapping,
            position_ids_from_starts,
            resolve_start_positions,
            state_slot_mapping,
            swa_indices_and_lens,
        )
    else:
        from utils import (
            block_table,
            compressed_slot_mapping,
            hca_decode_start_set,
            kv_seq_lens_from_starts,
            ori_slot_mapping,
            position_ids_from_starts,
            resolve_start_positions,
            state_slot_mapping,
            swa_indices_and_lens,
        )
    from golden import TensorSpec

    if __package__:
        from .utils import build_rope_tables
    else:
        from utils import build_rope_tables

    shared_freqs_cos, shared_freqs_sin = build_rope_tables(M, COMPRESS_RATIO, dtype=torch.bfloat16)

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

    # Real layer-9 (HCA, ratio-128) hc_attn scale/base (fn synthetic at real magnitude). A
    # synthetic scale=0.5/base=0 leaves hc_pre post~=1 + near-uniform comb, cancelling attn_out
    # and the hc residual to near-zero in x_out where W8A8 noise blows up the relative tail.
    def init_hc_attn_fn():
        return torch.randn(MIX_HC, HC_DIM) * 0.0495

    def init_hc_attn_scale():
        return torch.tensor([0.079046, 0.04213, 0.121901])

    def init_hc_attn_base():
        return torch.tensor(
            [
                -3.3004,
                2.5553,
                -2.2787,
                -3.4925,
                -3.8197,
                -3.4161,
                -2.7144,
                -2.9181,
                2.362,
                -2.4746,
                -2.1352,
                -3.2216,
                -4.474,
                2.2488,
                -2.1053,
                -3.1675,
                -2.8362,
                -1.9042,
                2.0432,
                -3.062,
                -2.7902,
                -3.0908,
                -3.002,
                3.1161,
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

    # Main compressor fixtures calibrated to the real DeepSeek-V4-Flash HCA layers
    # (mean l7/l9 of extract_weights_flash): clean zero-mean Gaussian BF16 weights at the
    # measured std; the RMSNorm gamma centers near a measured mean (not ones).
    def init_cmp_wkv():
        return torch.randn(MAIN_OUT_DIM, D) * 0.0246

    def init_cmp_wgate():
        return torch.randn(MAIN_OUT_DIM, D) * 0.0316

    def init_cmp_ape():
        return torch.randn(COMPRESS_RATIO, MAIN_OUT_DIM) * 0.0340

    def init_cmp_norm_w():
        return 0.1001 + 0.0549 * torch.randn(HEAD_DIM)

    def init_compress_state():
        return torch.zeros(COMPRESS_STATE_BLOCK_NUM, COMPRESS_STATE_BLOCK_SIZE, COMPRESS_STATE_DIM)

    def init_compress_state_block_table():
        return block_table(
            batch=B,
            table_blocks=COMPRESS_STATE_MAX_BLOCKS,
            physical_blocks=COMPRESS_STATE_PHYSICAL_BLOCKS,
        )

    def init_kv_cache():
        return init_normalized_cache((ORI_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM))

    def init_cmp_kv():
        return init_normalized_cache((CMP_BLOCK_NUM, CMP_STORAGE_BLOCK_SIZE, 1, HEAD_DIM))

    def init_window_block_table():
        return block_table(batch=B, table_blocks=ORI_TABLE_MAX_BLOCKS, physical_blocks=ORI_BLOCK_NUM)

    def init_cmp_block_table():
        return block_table(
            batch=B,
            table_blocks=CMP_MAX_BLOCKS,
            physical_blocks=CMP_BLOCK_NUM,
        )

    def init_attn_sink():
        return torch.zeros(H)

    def init_default_start_pos():
        # Canonical HCA start-position set (ratio-128 compressor branches + 8k long-context).
        return hca_decode_start_set(
            batch=B, compress_ratio=COMPRESS_RATIO, state_block_size=COMPRESS_STATE_BLOCK_SIZE
        )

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

    def init_kv_seq_lens():
        return kv_seq_lens_from_starts(init_start_pos(), seq=S)

    def init_ori_slot_mapping():
        return (
            ori_slot_mapping(
                position_ids_from_starts(init_start_pos(), seq=S),
                init_window_block_table(),
                block_size=BLOCK_SIZE,
            )
            .reshape(-1)
            .contiguous()
        )

    def init_window_swa_metadata():
        return swa_indices_and_lens(
            position_ids_from_starts(init_start_pos(), seq=S),
            init_window_block_table(),
            block_size=BLOCK_SIZE,
            window=WIN,
        )

    def init_window_swa_indices():
        return init_window_swa_metadata()[0].contiguous()

    def init_window_swa_lens():
        return init_window_swa_metadata()[1].contiguous()

    def init_cmp_slot_mapping():
        positions = position_ids_from_starts(init_start_pos(), seq=S)
        return (
            compressed_slot_mapping(
                positions,
                init_cmp_block_table(),
                compress_ratio=COMPRESS_RATIO,
                block_size=CMP_STORAGE_BLOCK_SIZE,
            )
            .reshape(-1)
            .contiguous()
        )

    def init_state_slot_mapping():
        return (
            state_slot_mapping(
                position_ids_from_starts(init_start_pos(), seq=S),
                init_compress_state_block_table(),
                state_block_size=COMPRESS_STATE_BLOCK_SIZE,
            )
            .reshape(-1)
            .contiguous()
        )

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
        TensorSpec("cmp_wkv", [MAIN_OUT_DIM, D], torch.bfloat16, init_value=init_cmp_wkv),
        TensorSpec("cmp_wgate", [MAIN_OUT_DIM, D], torch.bfloat16, init_value=init_cmp_wgate),
        TensorSpec("cmp_ape", [COMPRESS_RATIO, MAIN_OUT_DIM], torch.float32, init_value=init_cmp_ape),
        TensorSpec("cmp_norm_w", [HEAD_DIM], torch.bfloat16, init_value=init_cmp_norm_w),
        TensorSpec(
            "compress_state",
            [COMPRESS_STATE_BLOCK_NUM, COMPRESS_STATE_BLOCK_SIZE, COMPRESS_STATE_DIM],
            torch.float32,
            init_value=init_compress_state,
        ),
        TensorSpec(
            "compress_state_block_table",
            [B, COMPRESS_STATE_MAX_BLOCKS],
            torch.int32,
            init_value=init_compress_state_block_table,
        ),
        TensorSpec(
            "kv_cache", [ORI_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM], torch.bfloat16, init_value=init_kv_cache
        ),
        TensorSpec(
            "cmp_kv",
            [CMP_BLOCK_NUM, CMP_STORAGE_BLOCK_SIZE, 1, HEAD_DIM],
            torch.bfloat16,
            init_value=init_cmp_kv,
        ),
        TensorSpec("cmp_block_table", [B, CMP_MAX_BLOCKS], torch.int32, init_value=init_cmp_block_table),
        TensorSpec("ori_slot_mapping", [T], torch.int64, init_value=init_ori_slot_mapping),
        TensorSpec("window_swa_indices", [T, WIN], torch.int32, init_value=init_window_swa_indices),
        TensorSpec("window_swa_lens", [T], torch.int32, init_value=init_window_swa_lens),
        TensorSpec("cmp_slot_mapping", [T], torch.int64, init_value=init_cmp_slot_mapping),
        TensorSpec("state_slot_mapping", [T], torch.int64, init_value=init_state_slot_mapping),
        TensorSpec("position_ids", [T], torch.int32, init_value=init_position_ids),
        TensorSpec("kv_seq_lens", [B], torch.int32, init_value=init_kv_seq_lens),
        TensorSpec("attn_sink", [H], torch.float32, init_value=init_attn_sink),
        TensorSpec("wo_a", [O_GROUPS, O_LORA, O_GROUP_IN], torch.bfloat16, init_value=init_wo_a),
        TensorSpec("wo_b", [D, O_GROUPS * O_LORA], torch.int8, init_value=lambda: wo_b_i8),
        TensorSpec("wo_b_scale", [D], torch.float32, init_value=lambda: wo_b_scale),
        TensorSpec("x_out", [T, HC_MULT, D], torch.float32),
    ]


def build_l3_tensor_specs(start_pos=None):
    """The single-card HCA fixture, replicated per rank, with the o-proj weights sharded.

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
    out.append(TensorSpec("x_normed", [OPROJ_N_RANKS, T, D], torch.bfloat16))
    return out


def golden_attention_hca_l3(tensors):
    """Per-rank golden: rebuild the full weights from the shards, then reuse the layer's."""

    wo_a, wo_b = OTP.projection_weights(tensors)
    for r in range(OPROJ_N_RANKS):
        per_rank = {k: (v[r] if k not in ("wo_a_shard", "wo_b_shard") else v)
                    for k, v in tensors.items()}
        per_rank["wo_a"] = wo_a
        per_rank["wo_b"] = wo_b
        per_rank["tp_projection"] = True
        golden_attention_hca(per_rank)
        for k, v in per_rank.items():
            if k in tensors and k not in ("wo_a", "wo_b", "wo_a_shard", "wo_b_shard"):
                tensors[k][r] = v


def compare_hca_compress_state(actual, expected, *, inputs, actual_outputs, expected_outputs, **kwargs):
    """Check state projection after separately validating the BF16 norm boundary."""
    import torch
    from golden import mapped_pool_ratio_allclose, ratio_allclose

    if __package__:
        from .decode_compressors import project_ratio128_state
    else:
        from decode_compressors import project_ratio128_state

    if actual.shape != expected.shape:
        return False, "HCA compressor state shapes differ"
    actual = actual.cpu()
    expected = expected.cpu()
    normalized = actual_outputs["x_normed"].cpu()
    golden_normalized = expected_outputs["x_normed"].cpu()
    compare_norm = ratio_allclose(atol=1e-4, rtol=1.0 / 128, max_error_ratio=0.0)
    passed, detail = compare_norm(normalized, golden_normalized, inputs=inputs, actual_outputs=actual_outputs,
                                  expected_outputs=expected_outputs, **kwargs)
    if not passed:
        return False, "Invalid normalizer output for compressor projection: " + detail
    reference = expected.clone()
    mapping = inputs["state_slot_mapping"].cpu()
    rows = reference.shape[1] * reference.shape[2]
    if bool((mapping >= rows).any()):
        return False, "HCA state mapping exceeds the allocated pool"
    for rank in range(OPROJ_N_RANKS):
        valid = mapping[rank] >= 0
        slots = mapping[rank, valid]
        wkv = inputs["cmp_wkv"][rank].cpu()
        wgate = inputs["cmp_wgate"][rank].cpu()
        kv, score = project_ratio128_state(
            normalized[rank, valid], wkv, wgate,
            inputs["cmp_ape"][rank].cpu(), inputs["position_ids"][rank].cpu()[valid],
        )
        projection = torch.cat((kv, score), dim=-1)
        reference[rank].flatten(0, 1)[slots] = projection

        # Bound how much of the independently checked BF16 norm error can reach
        # each FP32 channel by summing the absolute weighted input differences.
        norm_delta = (normalized[rank, valid].float() - golden_normalized[rank, valid].float()).abs()
        projection_budget = torch.cat((norm_delta @ wkv.float().abs().t(),
                                       norm_delta @ wgate.float().abs().t()), dim=-1)
        projection_budget += 1e-3 + 1e-3 * projection.abs()
        observed = actual[rank].flatten(0, 1)[slots]
        golden = expected[rank].flatten(0, 1)[slots]
        within_budget = (observed - golden).abs() <= projection_budget
        if not bool(within_budget.all()):
            row, channel = within_budget.logical_not().nonzero()[0].tolist()
            return False, f"Independent compressor state budget exceeded at rank {rank}, slot {slots[row]}, channel {channel}"

    conditional = mapped_pool_ratio_allclose(
        "state_slot_mapping", atol=1e-3,
        mapping_shape=(OPROJ_N_RANKS, T), block_size=COMPRESS_STATE_BLOCK_SIZE,
        leading_rank_axis=True, pool_name="compress_state", rtol=1e-3, max_error_ratio=0,
    )
    return conditional(actual, reference, inputs=inputs, actual_outputs=actual_outputs,
                       expected_outputs=expected_outputs, **kwargs)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    import torch
    from models.deepseek_v4_flash_lowlat.utils import is_a2a3_sim
    from golden import mapped_pool_ratio_allclose, ratio_allclose, ratio_reldiff, run
    from pypto.ir.distributed_compiled_program import DistributedConfig

    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("-p", "--platform", type=str, default="a2a3",
                        choices=["a2a3", "a2a3sim", "a5", "a5sim"])
    parser.add_argument("-d", "--device", type=str,
                        default=",".join(str(i) for i in range(OPROJ_N_RANKS)),
                        help=f"comma-separated device ids; need at least {OPROJ_N_RANKS}")
    parser.add_argument("--start-pos", type=int, default=None,
                        help="Uniform fixture-only start_pos override for all batches; "
                             "default (unset) validates cold, ratio-128 boundary, and 8k cases within capacity.")
    parser.add_argument("--enable-chip-swimlane", type=int, nargs="?", const=1, default=0, choices=(0, 1, 2))
    parser.add_argument("--runtime-dir", type=str, default=None)
    parser.add_argument("--golden-data", type=str, default=None)
    parser.add_argument("--seed", type=int, default=0, help="Seed for generated validation inputs.")
    parser.add_argument("--save-data", action="store_true",
                        help="Capture fresh inputs and expected outputs, including the updated compressor state.")
    parser.add_argument("--dump-passes", action="store_true", default=False)
    parser.add_argument("--sim", action="store_true")
    parser.add_argument("--compile-only", action="store_true", default=False)
    if __package__:
        from .decode_shapes import CONTEXT_CAPACITY
    else:
        from decode_shapes import CONTEXT_CAPACITY

    parser.add_argument("--max-seq-len", type=int, default=CONTEXT_CAPACITY, help="import-time context capacity (default 1048576)")
    parser.add_argument("--tp", type=int, default=OPROJ_N_RANKS, choices=[1, 2, 4, 8])
    parser.add_argument("--spec-tokens", type=int, choices=range(8), default=None)
    args = parser.parse_args()
    if args.golden_data and not args.compile_only:
        snapshot = Path(args.golden_data)
        outputs = snapshot / "out"
        if outputs.is_dir() and any(not (outputs / f"{name}.pt").is_file()
                                    for name in ("compress_state", "x_normed", "cmp_kv")):
            parser.error("This snapshot lacks an HCA validation output. "
                         "Regenerate it with the same shape and start position using --save-data.")

    torch.manual_seed(args.seed)

    device_ids = [int(d) for d in args.device.split(",")]
    assert len(device_ids) >= OPROJ_N_RANKS, f"need at least {OPROJ_N_RANKS} devices, got {device_ids}"

    if args.start_pos is not None or args.golden_data:
        starts = [args.start_pos]
    else:
        starts = [pos for pos in (0, COMPRESS_RATIO - 1, 8192) if pos + S <= MAX_SEQ_LEN]
    if not starts:
        raise ValueError("Context capacity does not contain one complete decode step")
    for start_pos in starts:
        print(f"--- attention_hca start_pos={start_pos} ---")
        result = run(
            compile_only=args.compile_only,
            fn=l3_attention_hca,
            specs=build_l3_tensor_specs(start_pos),
            golden_fn=golden_attention_hca_l3,
            runtime_dir=args.runtime_dir,
            golden_data=args.golden_data,
            save_data=args.save_data,
            config=dict(
                dump_passes=args.dump_passes,
                distributed_config=DistributedConfig(device_ids=device_ids[:OPROJ_N_RANKS], num_sub_workers=0),
                backend_type=args.platform.removesuffix("sim"),
                execution_mode=args.sim or args.platform.endswith("sim"),
                enable_chip_swimlane=args.enable_chip_swimlane,
            ),
            atol=1e-2,
            compare_fn={
                # Tightened from CANN's 1e-2 bar: the realistic layer-9 hc_attn gates keep
                # x_out well-conditioned, so it holds 0% over 3e-3 (worst rdiff well under 1).
                "x_out": ratio_reldiff(diff_thd=3e-3, pct_thd=0.008, max_diff_hd=1),
                "kv_cache": mapped_pool_ratio_allclose(
                    "ori_slot_mapping", mapping_shape=(OPROJ_N_RANKS, T),
                    block_size=BLOCK_SIZE, leading_rank_axis=True, pool_name="kv_cache",
                    atol=1e-4, rtol=1.0 / 128,
                ),
                "cmp_kv": mapped_pool_ratio_allclose(
                    "cmp_slot_mapping", mapping_shape=(OPROJ_N_RANKS, T),
                    block_size=CMP_STORAGE_BLOCK_SIZE, leading_rank_axis=True, pool_name="cmp_kv",
                    atol=1e-4, rtol=1.0 / 128,
                ),
                "x_normed": ratio_allclose(atol=1e-4, rtol=1.0 / 128, max_error_ratio=0.0),
                "compress_state": compare_hca_compress_state,
            },
            rtol=1e-2,
        )
        if not result.passed:
            if result.error:
                print(result.error)
            raise SystemExit(1)


    if (
        is_a2a3_sim(args.platform, args.sim) and args.spec_tokens is None
        and args.start_pos is None and args.runtime_dir is None and args.golden_data is None
        and not args.compile_only and not args.save_data and (OPROJ_N_RANKS != 8 or S != 6)
    ):
        import subprocess
        from models.deepseek_v4_flash_lowlat.utils import validation_subprocess_command

        child_args = [
            "--platform", "a2a3sim", "--device", ",".join(map(str, range(8))),
            "--tp", "8", "--spec-tokens", "5", "--start-pos", "127", "--max-seq-len", "512",
            "--seed", str(args.seed),
        ]
        if args.enable_chip_swimlane:
            child_args.extend(("--enable-chip-swimlane", str(args.enable_chip_swimlane)))
        if args.dump_passes:
            child_args.append("--dump-passes")
        subprocess.run(validation_subprocess_command(*child_args), check=True)
