# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: devices=2
"""CSA decode with per-rank token shards and output-projection group banks."""


if __package__:
    from .qkv_proj_rope import prepare_qkv_rope_metadata
else:
    from qkv_proj_rope import prepare_qkv_rope_metadata
if __package__:
    from .decode_sparse_attn import (
        prepare_csa_output_rope,
        H_TILE as CSA_ROPE_ROWS,
        sparse_attn_csa_head_packed,
    )
else:
    from decode_sparse_attn import (
        prepare_csa_output_rope,
        H_TILE as CSA_ROPE_ROWS,
        sparse_attn_csa_head_packed,
    )
if __package__:
    from .decode_indexer import prepare_indexer_rope_indices, ROPE_ROW_TILE as IDX_ROPE_ROWS
else:
    from decode_indexer import prepare_indexer_rope_indices, ROPE_ROW_TILE as IDX_ROPE_ROWS
import pypto.language as pl
import pypto.language.distributed as pld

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
        C4A_COMPRESSOR_BLOCK_SIZE,
        DECODE_CMP_BLOCK_NUM,
        DECODE_IDX_BLOCK_NUM,
        DECODE_ORI_BLOCK_NUM,
        IDX_CACHE_MAX_BLOCKS,
        KV_CMP_MAX_BLOCKS,
        KV_ORI_MAX_BLOCKS,
        KV_ORI_TABLE_MAX_BLOCKS,
    )
else:
    from decode_shapes import DECODE_BATCH, DECODE_SEQ, BLOCK_SIZE, C4A_COMPRESSOR_BLOCK_SIZE, DECODE_CMP_BLOCK_NUM, DECODE_IDX_BLOCK_NUM, DECODE_ORI_BLOCK_NUM, IDX_CACHE_MAX_BLOCKS, KV_CMP_MAX_BLOCKS, KV_ORI_MAX_BLOCKS, KV_ORI_TABLE_MAX_BLOCKS
if __package__:
    from .decode_compressors import compressor_ratio4
else:
    from decode_compressors import compressor_ratio4
if __package__:
    from .hc_pre import hc_pre, hc_pre_norm
else:
    from hc_pre import hc_pre, hc_pre_norm
if __package__:
    from .decode_indexer import indexer
else:
    from decode_indexer import indexer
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
    from .decode_sparse_attn import csa_q_all_to_all, csa_o_all_to_all_wait, sparse_attn_csa_packed
else:
    from decode_sparse_attn import csa_q_all_to_all, csa_o_all_to_all_wait, sparse_attn_csa_packed
if __package__:
    from . import decode_sparse_attn as CSA
else:
    import decode_sparse_attn as CSA
# Imported by name, not via the module: the DSL parser needs a bare callee,
# and an "import ... as" alias on a @pl.jit.inline callee fails specialization.
if __package__:
    from . import o_proj_tp as OTP
else:
    import o_proj_tp as OTP
if __package__:
    from .o_proj_tp import o_proj_hc_core
else:
    from o_proj_tp import o_proj_hc_core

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
HALF_ROPE = ROPE_HEAD_DIM // 2
Q_LORA = M.q_lora_rank
WIN = M.sliding_window
MAX_SEQ_LEN = M.max_position_embeddings
HC_MULT = M.hc_mult
MIX_HC = M.mix_hc
HC_DIM = M.hc_dim
IDX_N_HEADS = M.index_n_heads
IDX_HEAD_DIM = M.index_head_dim
IDX_TOPK = M.index_topk
INDEXER_SCORE_LEN = MAX_SEQ_LEN // 4
O_LORA = M.o_lora_rank
O_GROUPS = M.o_groups
O_GROUP_IN = H * HEAD_DIM // O_GROUPS
# Local names: the DSL parser does not resolve a module attribute inside a
# tensor annotation, so OTP.* must not appear in a signature.
OPROJ_N_RANKS = OTP.N_RANKS
# Token-shard exchange windows: q in on the head axis, o_packed out on the
# group axis. Each physical rank owns TOKENS_PER_RANK consecutive tokens.
TOK_Q_ROWS = CSA.TOKEN_Q_ROWS
TOK_O_ROWS = CSA.TOKEN_O_ROWS
TOKENS_PER_RANK = CSA.TOKENS_PER_RANK
TOK_O_COLS = CSA.O_SHARD_COLS
OPROJ_REDUCE_ROWS = OTP.REDUCE_WINDOW_ROWS
OPROJ_FIRST_EPOCH = OTP.FIRST_EPOCH
# Each rank warms its consecutive groups in both contiguous projection banks.
WO_A_FLAT = GROUPS_PER_RANK * O_LORA * O_GROUP_IN
WO_B_FLAT = D * GROUPS_PER_RANK * O_LORA
assert O_GROUPS % OPROJ_N_RANKS == 0, "TP must divide the projection group count"

# kernel-local
COMPRESS_RATIO = 4
CMP_STORAGE_BLOCK_SIZE = BLOCK_SIZE // COMPRESS_RATIO
OVERLAP = COMPRESS_RATIO == 4
COFF = 1 + int(OVERLAP)
MAIN_OUT_DIM = COFF * HEAD_DIM
MAIN_STATE_DIM = 2 * MAIN_OUT_DIM
MAIN_STATE_BLOCK_SIZE = C4A_COMPRESSOR_BLOCK_SIZE
MAIN_STATE_PHYSICAL_BLOCKS = 65
MAIN_STATE_MAX_BLOCKS = (MAX_SEQ_LEN + MAIN_STATE_BLOCK_SIZE - 1) // MAIN_STATE_BLOCK_SIZE
MAIN_STATE_BLOCK_NUM = MAIN_STATE_PHYSICAL_BLOCKS
MAIN_STATE_BLOCK_NUM_DYN = pl.dynamic('LOWLAT_TARGET_CSA_STATE_BLOCK_NUM_DYN')
INNER_OUT_DIM = COFF * IDX_HEAD_DIM
INNER_STATE_DIM = 2 * INNER_OUT_DIM
INNER_STATE_BLOCK_SIZE = C4A_COMPRESSOR_BLOCK_SIZE
INNER_STATE_PHYSICAL_BLOCKS = 65
INNER_STATE_MAX_BLOCKS = (MAX_SEQ_LEN + INNER_STATE_BLOCK_SIZE - 1) // INNER_STATE_BLOCK_SIZE
INNER_STATE_BLOCK_NUM = INNER_STATE_PHYSICAL_BLOCKS
INNER_STATE_BLOCK_NUM_DYN = pl.dynamic('LOWLAT_TARGET_INNER_STATE_BLOCK_NUM_DYN')
IDX_CACHE_BLOCK_NUM = DECODE_IDX_BLOCK_NUM
IDX_CACHE_BLOCK_NUM_DYN = pl.dynamic('LOWLAT_TARGET_IDX_CACHE_BLOCK_NUM_DYN')
ORI_MAX_BLOCKS = KV_ORI_MAX_BLOCKS
ORI_TABLE_MAX_BLOCKS = KV_ORI_TABLE_MAX_BLOCKS
ORI_BLOCK_NUM = DECODE_ORI_BLOCK_NUM
ORI_BLOCK_NUM_DYN = pl.dynamic('LOWLAT_TARGET_ORI_BLOCK_NUM_DYN')
CMP_MAX_BLOCKS = KV_CMP_MAX_BLOCKS
CMP_BLOCK_NUM = DECODE_CMP_BLOCK_NUM
CMP_BLOCK_NUM_DYN = pl.dynamic('LOWLAT_TARGET_CMP_BLOCK_NUM_DYN')

# tiling
CSA_WB_TOKEN_TILE = 8

TOKEN_SHARDED = T == O_GROUPS


if __package__:
    from .c4_epilogues import merge_leaf_and_plan
    from .decode_indexer import TOPK_ARENA_ROWS, TOPK_PAIR_WIDTH, TOPK_RUN_SCORES, indexer_original_leaves
    from .decode_sparse_attn import C4_PLAN_COLS, CSA_CMP_TOPK, CSA_PADDED_TOPK, sparse_attn_csa_head_with_plan
else:
    from c4_epilogues import merge_leaf_and_plan
    from decode_indexer import TOPK_ARENA_ROWS, TOPK_PAIR_WIDTH, TOPK_RUN_SCORES, indexer_original_leaves
    from decode_sparse_attn import C4_PLAN_COLS, CSA_CMP_TOPK, CSA_PADDED_TOPK, sparse_attn_csa_head_with_plan

@pl.jit.inline
def prepare_csa_metadata(freqs_cos: pl.Tensor[[MAX_SEQ_LEN, ROPE_HEAD_DIM], pl.BF16], freqs_sin: pl.Tensor[[MAX_SEQ_LEN, ROPE_HEAD_DIM], pl.BF16], position_ids: pl.Tensor[[T], pl.INT32], rope_cos_t: pl.Out[pl.Tensor[[T, ROPE_HEAD_DIM], pl.BF16]], rope_sin_t: pl.Out[pl.Tensor[[T, ROPE_HEAD_DIM], pl.BF16]], step_cos_il: pl.Out[pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32]], step_sin_signed: pl.Out[pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32]], cmp_cos_il: pl.Out[pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32]], cmp_sin_signed: pl.Out[pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32]], q_rope_cos_il: pl.Out[pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32]], q_rope_sin_signed: pl.Out[pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32]], q_rope_swap_idx: pl.Out[pl.Tensor[[T, ROPE_HEAD_DIM], pl.INT32]], out_rope_cos_il: pl.Out[pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32]], out_rope_sin_signed: pl.Out[pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32]], out_rope_swap_idx: pl.Out[pl.Tensor[[CSA_ROPE_ROWS, ROPE_HEAD_DIM], pl.INT32]], idx_rope_swap_idx: pl.Out[pl.Tensor[[IDX_ROPE_ROWS, ROPE_HEAD_DIM], pl.INT32]]):
    step_cos = pl.create_tensor([T, HALF_ROPE], dtype=pl.FP32)
    step_sin = pl.create_tensor([T, HALF_ROPE], dtype=pl.FP32)
    cmp_cos = pl.create_tensor([T, HALF_ROPE], dtype=pl.FP32)
    cmp_sin = pl.create_tensor([T, HALF_ROPE], dtype=pl.FP32)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint='csa_rope_step'):
        for token in pl.range(T):
            position = pl.read(position_ids, [token])
            row = pl.cast(position, pl.INDEX)
            rope_cos_t[token:token + 1, :] = freqs_cos[row:row + 1, :]
            rope_sin_t[token:token + 1, :] = freqs_sin[row:row + 1, :]
            step_cos[token:token + 1, :] = pl.cast(freqs_cos[row:row + 1, 0:HALF_ROPE], pl.FP32)
            step_sin[token:token + 1, :] = pl.cast(freqs_sin[row:row + 1, 0:HALF_ROPE], pl.FP32)
            boundary_position = 0
            if (position + 1) % COMPRESS_RATIO == 0:
                boundary_position = position - COMPRESS_RATIO + 1
            boundary_row = pl.cast(boundary_position, pl.INDEX)
            cmp_cos[token:token + 1, :] = pl.cast(freqs_cos[boundary_row:boundary_row + 1, 0:HALF_ROPE], pl.FP32)
            cmp_sin[token:token + 1, :] = pl.cast(freqs_sin[boundary_row:boundary_row + 1, 0:HALF_ROPE], pl.FP32)
    rope_interleave(step_cos, step_sin, step_cos_il, step_sin_signed, ROWS=-1)
    rope_interleave(cmp_cos, cmp_sin, cmp_cos_il, cmp_sin_signed, ROWS=-1)
    prepare_qkv_rope_metadata(rope_cos_t, rope_sin_t, q_rope_cos_il, q_rope_sin_signed, q_rope_swap_idx)
    prepare_csa_output_rope(rope_cos_t, rope_sin_t, out_rope_cos_il, out_rope_sin_signed, out_rope_swap_idx)
    prepare_indexer_rope_indices(idx_rope_swap_idx)


@pl.jit.inline
def prepare_csa_packed(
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
    rope_cos_t: pl.Tensor[[T, ROPE_HEAD_DIM], pl.BF16],
    rope_sin_t: pl.Tensor[[T, ROPE_HEAD_DIM], pl.BF16],
    cmp_cos_il: pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32],
    cmp_sin_signed: pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32],
    cmp_wkv: pl.Tensor[[MAIN_OUT_DIM, D], pl.BF16],
    cmp_wgate: pl.Tensor[[MAIN_OUT_DIM, D], pl.BF16],
    cmp_ape: pl.Tensor[[COMPRESS_RATIO, MAIN_OUT_DIM], pl.FP32],
    cmp_norm_w: pl.Tensor[[HEAD_DIM], pl.BF16],
    compress_state: pl.Tensor[[MAIN_STATE_BLOCK_NUM_DYN, MAIN_STATE_BLOCK_SIZE, MAIN_STATE_DIM], pl.FP32],
    compress_state_block_table: pl.Tensor[[B, MAIN_STATE_MAX_BLOCKS], pl.INT32],
    idx_wq_b: pl.Tensor[[Q_LORA, IDX_N_HEADS * IDX_HEAD_DIM], pl.INT8],
    weights_proj: pl.Tensor[[D, IDX_N_HEADS], pl.BF16],
    inner_wkv: pl.Tensor[[INNER_OUT_DIM, D], pl.BF16],
    inner_wgate: pl.Tensor[[INNER_OUT_DIM, D], pl.BF16],
    kv_cache: pl.Tensor[[ORI_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    cmp_kv: pl.Tensor[[CMP_BLOCK_NUM_DYN, CMP_STORAGE_BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    ori_slot_mapping: pl.Tensor[[T], pl.INT64],
    cmp_slot_mapping: pl.Tensor[[T], pl.INT64],
    idx_slot_mapping: pl.Tensor[[T], pl.INT64],
    state_slot_mapping: pl.Tensor[[T], pl.INT64],
    inner_state_slot_mapping: pl.Tensor[[T], pl.INT64],
    position_ids: pl.Tensor[[T], pl.INT32],
    wo_a_w: pl.Tensor[[GROUPS_PER_RANK, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b_w: pl.Tensor[[GROUPS_PER_RANK, D, O_LORA], pl.INT8],
    post_t: pl.Tensor[[T, HC_MULT], pl.FP32],
    comb_t: pl.Tensor[[T, HC_MULT * HC_MULT], pl.FP32],
    q_window: pld.DistributedTensor[[TOK_Q_ROWS, HEAD_DIM], pl.BF16],
    q_signal: pld.DistributedTensor[[OPROJ_N_RANKS, 1], pl.INT32],
    my_rank: pl.Scalar[pl.INT32],
    tok_epoch: pl.Scalar[pl.INT32],
    q_rope_cos_il: pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32],
    q_rope_sin_signed: pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32],
    q_rope_swap_idx: pl.Tensor[[T, ROPE_HEAD_DIM], pl.INT32],
    owned_s6: pl.constexpr,
):
    x_normed_t = pl.create_tensor([T, D], dtype=pl.BF16)
    if T == 6:
        rms_tid = hc_pre_norm(x_hc, hc_attn_fn, hc_attn_scale, hc_attn_base, attn_norm_w, x_normed_t, post_t, comb_t)
    else:
        x_mixed = pl.create_tensor([T, D], dtype=pl.BF16)
        hc_pre(x_hc, hc_attn_fn, hc_attn_scale, hc_attn_base, x_mixed, post_t, comb_t)
        rms_tid = rms_norm(x_mixed, attn_norm_w, x_normed_t)
    wq_a_flat = pl.reshape(wq_a, [D * Q_LORA])
    wkv_flat = pl.reshape(wkv, [D * HEAD_DIM])
    cmp_wkv_flat = pl.reshape(cmp_wkv, [MAIN_OUT_DIM * D])
    cmp_wgate_flat = pl.reshape(cmp_wgate, [MAIN_OUT_DIM * D])
    idx_wq_b_flat = pl.reshape(idx_wq_b, [Q_LORA * IDX_N_HEADS * IDX_HEAD_DIM])
    weights_proj_flat = pl.reshape(weights_proj, [D * IDX_N_HEADS])
    inner_wkv_flat = pl.reshape(inner_wkv, [INNER_OUT_DIM * D])
    inner_wgate_flat = pl.reshape(inner_wgate, [INNER_OUT_DIM * D])
    wo_a_flat = pl.reshape(wo_a_w, [WO_A_FLAT])
    wo_b_flat = pl.reshape(wo_b_w, [WO_B_FLAT])
    gate_w_flat = pl.reshape(gate_w, [N_EXPERTS * D])
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefetch_attn_w", allow_early_resolve=True):
        _prefetch_anchor = pl.read(x_hc, [0, 0, 0])
        warm_ctx = pl.prefetch.make_context()
        pl.prefetch.async_prefetch(wq_a_flat, warm_ctx)
        pl.prefetch.async_prefetch(wkv_flat, warm_ctx)
        pl.prefetch.async_prefetch(cmp_wkv_flat, warm_ctx)
        pl.prefetch.async_prefetch(cmp_wgate_flat, warm_ctx)
        pl.prefetch.async_prefetch(idx_wq_b_flat, warm_ctx)
        pl.prefetch.async_prefetch(weights_proj_flat, warm_ctx)
        pl.prefetch.async_prefetch(inner_wkv_flat, warm_ctx)
        pl.prefetch.async_prefetch(inner_wgate_flat, warm_ctx)
        pl.prefetch.async_prefetch(wo_a_flat, warm_ctx)
        pl.prefetch.async_prefetch(wo_b_flat, warm_ctx)
        pl.prefetch.async_prefetch(gate_w_flat, warm_ctx)
    late_dep = pl.system.task_dummy(deps=[rms_tid])
    kv_dep = pl.system.task_dummy(deps=[])
    q = pl.create_tensor([T, H, HEAD_DIM], dtype=pl.BF16)
    kv = pl.create_tensor([T, HEAD_DIM], dtype=pl.BF16)
    qr = pl.create_tensor([T, Q_LORA], dtype=pl.INT8)
    qr_scale = pl.create_tensor([T, 1], dtype=pl.FP32)
    first_head = pl.cast(my_rank, pl.INT32) * GROUPS_PER_RANK * (H // O_GROUPS)
    qkv_proj_rope(
        x_normed_t, wq_a, wq_b, wq_b_scale, wkv,
        rope_cos_t, rope_sin_t, gamma_cq, gamma_ckv,
        q, kv, qr, qr_scale, kv_dep,
        first_head, GROUPS_PER_RANK * (H // O_GROUPS), q_rope_cos_il, q_rope_sin_signed, q_rope_swap_idx,
    )

    # Transpose q onto the token shard right here. Everything between this push
    # and qk_pv -- the KV writeback, the compressor, the whole indexer -- reads
    # no q, so the exchange flies under work the layer was doing anyway and only
    # its wait lands in front of the consumer.
    q_push_tid = kv_dep
    if TOKEN_SHARDED:
        q_push_tid = csa_q_all_to_all(q, q_window, q_signal, my_rank, tok_epoch)

    ori_block_num = pl.tensor.dim(kv_cache, 0)
    kv_cache_flat = pl.reshape(kv_cache, [ori_block_num * BLOCK_SIZE, HEAD_DIM])
    for wb_blk in pl.spmd((T + CSA_WB_TOKEN_TILE - 1) // CSA_WB_TOKEN_TILE, name_hint="csa_cache_writeback",
                         allow_early_resolve=owned_s6):
        wb_t0 = wb_blk * CSA_WB_TOKEN_TILE
        for write_dt in pl.range(CSA_WB_TOKEN_TILE):
            write_t = wb_t0 + write_dt
            if write_t < T:
                write_row_i64 = pl.read(ori_slot_mapping, [write_t])
                if write_row_i64 >= 0:
                    write_row = pl.cast(write_row_i64, pl.INDEX)
                    kv_cache_flat[write_row : write_row + 1, 0:HEAD_DIM] = kv[
                        write_t : write_t + 1, 0:HEAD_DIM
                    ]
    x_normed = pl.reshape(x_normed_t, [B, S, D])
    cmp_out = pl.create_tensor([B, S, HEAD_DIM], dtype=pl.FP32)
    position_ids_bsd = pl.reshape(position_ids, [B, S])
    cmp_slot_mapping_bsd = pl.reshape(cmp_slot_mapping, [B, S])
    idx_slot_mapping_bsd = pl.reshape(idx_slot_mapping, [B, S])
    state_slot_mapping_bsd = pl.reshape(state_slot_mapping, [B, S])
    inner_state_slot_mapping_bsd = pl.reshape(inner_state_slot_mapping, [B, S])
    compressor_ratio4(
        x_normed,
        cmp_out,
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
        kv_dep,
    )
    idx_kv_unused = pl.create_tensor([B, S, IDX_HEAD_DIM], dtype=pl.FP32)
    return (x_normed, q, qr, qr_scale, position_ids_bsd, idx_slot_mapping_bsd, inner_state_slot_mapping_bsd, idx_kv_unused, rms_tid, late_dep, q_push_tid)


@pl.jit.inline
def csa_plan_fallback(
    rope_cos_t: pl.Tensor[[T, ROPE_HEAD_DIM], pl.BF16],
    rope_sin_t: pl.Tensor[[T, ROPE_HEAD_DIM], pl.BF16],
    step_cos_il: pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32],
    step_sin_signed: pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32],
    cmp_cos_il: pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32],
    cmp_sin_signed: pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32],
    idx_wq_b: pl.Tensor[[Q_LORA, IDX_N_HEADS * IDX_HEAD_DIM], pl.INT8],
    idx_wq_b_scale: pl.Tensor[[IDX_N_HEADS * IDX_HEAD_DIM], pl.FP32],
    weights_proj: pl.Tensor[[D, IDX_N_HEADS], pl.BF16],
    hadamard_idx: pl.Tensor[[IDX_HEAD_DIM, IDX_HEAD_DIM], pl.BF16],
    inner_wkv: pl.Tensor[[INNER_OUT_DIM, D], pl.BF16],
    inner_wgate: pl.Tensor[[INNER_OUT_DIM, D], pl.BF16],
    inner_ape: pl.Tensor[[COMPRESS_RATIO, INNER_OUT_DIM], pl.FP32],
    inner_norm_w: pl.Tensor[[IDX_HEAD_DIM], pl.BF16],
    inner_compress_state: pl.Tensor[[INNER_STATE_BLOCK_NUM_DYN, INNER_STATE_BLOCK_SIZE, INNER_STATE_DIM], pl.FP32],
    inner_compress_state_block_table: pl.Tensor[[B, INNER_STATE_MAX_BLOCKS], pl.INT32],
    kv_cache: pl.Tensor[[ORI_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    cmp_kv: pl.Tensor[[CMP_BLOCK_NUM_DYN, CMP_STORAGE_BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    cmp_block_table: pl.Tensor[[B, CMP_MAX_BLOCKS], pl.INT32],
    idx_kv_cache: pl.Tensor[[IDX_CACHE_BLOCK_NUM_DYN, CMP_STORAGE_BLOCK_SIZE, 1, IDX_HEAD_DIM], pl.INT8],
    idx_kv_scale: pl.Tensor[[IDX_CACHE_BLOCK_NUM_DYN, CMP_STORAGE_BLOCK_SIZE, 1, 1], pl.FP32],
    idx_block_table: pl.Tensor[[B, IDX_CACHE_MAX_BLOCKS], pl.INT32],
    window_swa_indices: pl.Tensor[[T, WIN], pl.INT32],
    position_ids: pl.Tensor[[T], pl.INT32],
    kv_seq_lens: pl.Tensor[[B], pl.INT32],
    attn_sink: pl.Tensor[[H], pl.FP32],
    o_packed: pl.Tensor[[O_GROUPS * T, O_GROUP_IN], pl.BF16],
    q_window: pld.DistributedTensor[[TOK_Q_ROWS, HEAD_DIM], pl.BF16],
    q_signal: pld.DistributedTensor[[OPROJ_N_RANKS, 1], pl.INT32],
    o_window: pld.DistributedTensor[[TOK_O_ROWS, TOK_O_COLS], pl.BF16],
    o_signal: pld.DistributedTensor[[OPROJ_N_RANKS, 1], pl.INT32],
    my_rank: pl.Scalar[pl.INT32],
    tok_epoch: pl.Scalar[pl.INT32],
    out_rope_cos_il: pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32],
    out_rope_sin_signed: pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32],
    out_rope_swap_idx: pl.Tensor[[CSA_ROPE_ROWS, ROPE_HEAD_DIM], pl.INT32],
    idx_rope_swap_idx: pl.Tensor[[IDX_ROPE_ROWS, ROPE_HEAD_DIM], pl.INT32],
    x_normed: pl.Tensor[[B, S, D], pl.BF16],
    q: pl.Tensor[[T, H, HEAD_DIM], pl.BF16],
    qr: pl.Tensor[[T, Q_LORA], pl.INT8],
    qr_scale: pl.Tensor[[T, 1], pl.FP32],
    position_ids_bsd: pl.Tensor[[B, S], pl.INT32],
    idx_slot_mapping_bsd: pl.Tensor[[B, S], pl.INT64],
    inner_state_slot_mapping_bsd: pl.Tensor[[B, S], pl.INT64],
    idx_kv_unused: pl.Tensor[[B, S, IDX_HEAD_DIM], pl.FP32],
    late_dep: pl.Scalar[pl.TASK_ID],
    q_push_tid: pl.Scalar[pl.TASK_ID],
):
    idx_score_unused = pl.create_tensor([B, S, INDEXER_SCORE_LEN], dtype=pl.FP32)
    idx_topk_full = pl.create_tensor([B, S, INDEXER_SCORE_LEN], dtype=pl.INT32)
    indexer(
        x_normed,
        qr,
        qr_scale,
        idx_wq_b,
        idx_wq_b_scale,
        weights_proj,
        step_cos_il,
        step_sin_signed,
        cmp_cos_il,
        cmp_sin_signed,
        hadamard_idx,
        idx_kv_unused,
        inner_compress_state,
        inner_compress_state_block_table,
        inner_wkv,
        inner_wgate,
        inner_ape,
        inner_norm_w,
        idx_kv_cache,
        idx_kv_scale,
        idx_block_table,
        idx_score_unused,
        idx_topk_full,
        position_ids_bsd,
        idx_slot_mapping_bsd,
        inner_state_slot_mapping_bsd,
        kv_seq_lens,
        0,
        late_dep,
        my_rank,
        idx_rope_swap_idx,
        pl.const(0, pl.INT32),
    )
    idx_topk_flat = pl.reshape(idx_topk_full, [T, INDEXER_SCORE_LEN])
    position_ids_t1 = pl.reshape(position_ids, [T, 1])
    if TOKEN_SHARDED:
        token_done = pl.array.create(TOKENS_PER_RANK, pl.TASK_ID)
        for local_token in pl.range(TOKENS_PER_RANK):
            token_id = pl.cast(my_rank, pl.INT32) * TOKENS_PER_RANK + pl.cast(local_token, pl.INT32)
            token_tid = sparse_attn_csa_packed(
                q_window,
                q_signal,
                q_push_tid,
                kv_cache,
                window_swa_indices,
                cmp_kv,
                cmp_block_table,
                idx_topk_flat,
                position_ids_t1,
                attn_sink,
                rope_cos_t,
                rope_sin_t,
                o_packed,
                o_window,
                o_signal,
                token_id,
                tok_epoch,
                out_rope_cos_il,
                out_rope_sin_signed,
                out_rope_swap_idx,
            )
            token_done[local_token] = token_tid
        merge_tid = csa_o_all_to_all_wait(o_window, o_signal, o_packed, my_rank, tok_epoch, token_done)
    else:
        group_done = pl.array.create(GROUPS_PER_RANK, pl.TASK_ID)
        for local_group in pl.range(GROUPS_PER_RANK):
            group_id = pl.cast(my_rank, pl.INDEX) * GROUPS_PER_RANK + local_group
            group_tid = sparse_attn_csa_head_packed(
                q,
                kv_cache,
                window_swa_indices,
                cmp_kv,
                cmp_block_table,
                idx_topk_flat,
                position_ids_t1,
                attn_sink,
                o_packed,
                pl.cast(group_id, pl.INT32),
                out_rope_cos_il,
                out_rope_sin_signed,
                out_rope_swap_idx,
            )
            group_done[local_group] = group_tid
        merge_tid = pl.system.task_dummy(deps=[group_done])
    return merge_tid


@pl.jit.inline
def attention_csa_packed(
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
    rope_cos_t: pl.Tensor[[T, ROPE_HEAD_DIM], pl.BF16],
    rope_sin_t: pl.Tensor[[T, ROPE_HEAD_DIM], pl.BF16],
    step_cos_il: pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32],
    step_sin_signed: pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32],
    cmp_cos_il: pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32],
    cmp_sin_signed: pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32],
    cmp_wkv: pl.Tensor[[MAIN_OUT_DIM, D], pl.BF16],
    cmp_wgate: pl.Tensor[[MAIN_OUT_DIM, D], pl.BF16],
    cmp_ape: pl.Tensor[[COMPRESS_RATIO, MAIN_OUT_DIM], pl.FP32],
    cmp_norm_w: pl.Tensor[[HEAD_DIM], pl.BF16],
    compress_state: pl.Tensor[[MAIN_STATE_BLOCK_NUM_DYN, MAIN_STATE_BLOCK_SIZE, MAIN_STATE_DIM], pl.FP32],
    compress_state_block_table: pl.Tensor[[B, MAIN_STATE_MAX_BLOCKS], pl.INT32],
    idx_wq_b: pl.Tensor[[Q_LORA, IDX_N_HEADS * IDX_HEAD_DIM], pl.INT8],
    idx_wq_b_scale: pl.Tensor[[IDX_N_HEADS * IDX_HEAD_DIM], pl.FP32],
    weights_proj: pl.Tensor[[D, IDX_N_HEADS], pl.BF16],
    hadamard_idx: pl.Tensor[[IDX_HEAD_DIM, IDX_HEAD_DIM], pl.BF16],
    inner_wkv: pl.Tensor[[INNER_OUT_DIM, D], pl.BF16],
    inner_wgate: pl.Tensor[[INNER_OUT_DIM, D], pl.BF16],
    inner_ape: pl.Tensor[[COMPRESS_RATIO, INNER_OUT_DIM], pl.FP32],
    inner_norm_w: pl.Tensor[[IDX_HEAD_DIM], pl.BF16],
    inner_compress_state: pl.Tensor[
        [INNER_STATE_BLOCK_NUM_DYN, INNER_STATE_BLOCK_SIZE, INNER_STATE_DIM], pl.FP32
    ],
    inner_compress_state_block_table: pl.Tensor[[B, INNER_STATE_MAX_BLOCKS], pl.INT32],
    kv_cache: pl.Tensor[[ORI_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    cmp_kv: pl.Tensor[[CMP_BLOCK_NUM_DYN, CMP_STORAGE_BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    cmp_block_table: pl.Tensor[[B, CMP_MAX_BLOCKS], pl.INT32],
    idx_kv_cache: pl.Tensor[[IDX_CACHE_BLOCK_NUM_DYN, CMP_STORAGE_BLOCK_SIZE, 1, IDX_HEAD_DIM], pl.INT8],
    idx_kv_scale: pl.Tensor[[IDX_CACHE_BLOCK_NUM_DYN, CMP_STORAGE_BLOCK_SIZE, 1, 1], pl.FP32],
    idx_block_table: pl.Tensor[[B, IDX_CACHE_MAX_BLOCKS], pl.INT32],
    ori_slot_mapping: pl.Tensor[[T], pl.INT64],
    window_swa_indices: pl.Tensor[[T, WIN], pl.INT32],
    window_swa_lens: pl.Tensor[[T], pl.INT32],
    cmp_slot_mapping: pl.Tensor[[T], pl.INT64],
    idx_slot_mapping: pl.Tensor[[T], pl.INT64],
    state_slot_mapping: pl.Tensor[[T], pl.INT64],
    inner_state_slot_mapping: pl.Tensor[[T], pl.INT64],
    position_ids: pl.Tensor[[T], pl.INT32],
    kv_seq_lens: pl.Tensor[[B], pl.INT32],
    attn_sink: pl.Tensor[[H], pl.FP32],
    wo_a_w: pl.Tensor[[GROUPS_PER_RANK, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b_w: pl.Tensor[[GROUPS_PER_RANK, D, O_LORA], pl.INT8],
    o_packed: pl.Tensor[[O_GROUPS * T, O_GROUP_IN], pl.BF16],
    post_t: pl.Tensor[[T, HC_MULT], pl.FP32],
    comb_t: pl.Tensor[[T, HC_MULT * HC_MULT], pl.FP32],
    q_window: pld.DistributedTensor[[TOK_Q_ROWS, HEAD_DIM], pl.BF16],
    q_signal: pld.DistributedTensor[[OPROJ_N_RANKS, 1], pl.INT32],
    o_window: pld.DistributedTensor[[TOK_O_ROWS, TOK_O_COLS], pl.BF16],
    o_signal: pld.DistributedTensor[[OPROJ_N_RANKS, 1], pl.INT32],
    my_rank: pl.Scalar[pl.INT32],
    tok_epoch: pl.Scalar[pl.INT32],
    q_rope_cos_il: pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32],
    q_rope_sin_signed: pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32],
    q_rope_swap_idx: pl.Tensor[[T, ROPE_HEAD_DIM], pl.INT32],
    out_rope_cos_il: pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32],
    out_rope_sin_signed: pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32],
    out_rope_swap_idx: pl.Tensor[[CSA_ROPE_ROWS, ROPE_HEAD_DIM], pl.INT32],
    idx_rope_swap_idx: pl.Tensor[[IDX_ROPE_ROWS, ROPE_HEAD_DIM], pl.INT32],
) -> pl.Scalar[pl.TASK_ID]:
    (x_normed, q, qr, qr_scale, position_ids_bsd, idx_slot_mapping_bsd, inner_state_slot_mapping_bsd, idx_kv_unused, _rms_tid, late_dep, q_push_tid) = prepare_csa_packed(
        x_hc, gate_w, hc_attn_fn, hc_attn_scale, hc_attn_base, attn_norm_w,
        wq_a, wq_b, wq_b_scale, wkv, gamma_cq, gamma_ckv,
        rope_cos_t, rope_sin_t, cmp_cos_il, cmp_sin_signed, cmp_wkv, cmp_wgate,
        cmp_ape, cmp_norm_w, compress_state, compress_state_block_table, idx_wq_b, weights_proj,
        inner_wkv, inner_wgate, kv_cache, cmp_kv, ori_slot_mapping, cmp_slot_mapping,
        idx_slot_mapping, state_slot_mapping, inner_state_slot_mapping, position_ids, wo_a_w, wo_b_w,
        post_t, comb_t, q_window, q_signal, my_rank, tok_epoch,
        q_rope_cos_il, q_rope_sin_signed, q_rope_swap_idx, False,
    )
    packed_ok=pl.cast(0,pl.INT32)
    if B==1 and S==6 and GROUPS_PER_RANK==1 and INDEXER_SCORE_LEN>4096:
        packed_ok=pl.cast(1,pl.INT32)
        end=pl.read(kv_seq_lens,[0])//4
        for row in pl.unroll(T):
            v=pl.min(end,(pl.read(position_ids_bsd,[0,row])+1)//4)
            if v<=2*TOPK_RUN_SCORES or v>3*TOPK_RUN_SCORES:
                packed_ok=pl.cast(0,pl.INT32)
    if packed_ok!=0:
        leaf_pairs=pl.create_tensor([T*TOPK_ARENA_ROWS,TOPK_PAIR_WIDTH],dtype=pl.FP32)
        original_score=pl.create_tensor([B,S,INDEXER_SCORE_LEN],dtype=pl.FP32)
        indexer_original_leaves(
            x_normed,
            qr,
            qr_scale,
            idx_wq_b,
            idx_wq_b_scale,
            weights_proj,
            step_cos_il,
            step_sin_signed,
            cmp_cos_il,
            cmp_sin_signed,
            hadamard_idx,
            idx_kv_unused,
            inner_compress_state,
            inner_compress_state_block_table,
            inner_wkv,
            inner_wgate,
            inner_ape,
            inner_norm_w,
            idx_kv_cache,
            idx_kv_scale,
            idx_block_table,
            original_score,
            leaf_pairs,
            position_ids_bsd,
            idx_slot_mapping_bsd,
            inner_state_slot_mapping_bsd,
            kv_seq_lens,
            late_dep,
            my_rank,
            idx_rope_swap_idx,
            False,  # owned_s6
            False,
        )
        cmp_sorted=pl.create_tensor([T,CSA_CMP_TOPK],dtype=pl.INT32)
        csa_bias=pl.create_tensor([T,CSA_PADDED_TOPK],dtype=pl.FP32)
        per_query=pl.create_tensor([T,C4_PLAN_COLS],dtype=pl.INT32)
        plan_ready=merge_leaf_and_plan(leaf_pairs,position_ids_bsd,window_swa_indices,
                                       cmp_sorted,csa_bias,per_query)
        packed_group_id=pl.cast(my_rank,pl.INT32)
        packed_positions_t1=pl.reshape(position_ids,[T,1])
        merge_tid=sparse_attn_csa_head_with_plan(
            q,kv_cache,window_swa_indices,cmp_kv,cmp_block_table,csa_bias,cmp_sorted,per_query,packed_positions_t1,plan_ready,
            attn_sink,o_packed,packed_group_id,out_rope_cos_il,out_rope_sin_signed,out_rope_swap_idx,
        )
    else:
        merge_tid = csa_plan_fallback(
            rope_cos_t, rope_sin_t, step_cos_il, step_sin_signed, cmp_cos_il, cmp_sin_signed,
            idx_wq_b, idx_wq_b_scale, weights_proj, hadamard_idx, inner_wkv, inner_wgate,
            inner_ape, inner_norm_w, inner_compress_state, inner_compress_state_block_table, kv_cache, cmp_kv,
            cmp_block_table, idx_kv_cache, idx_kv_scale, idx_block_table, window_swa_indices, position_ids,
            kv_seq_lens, attn_sink, o_packed, q_window, q_signal, o_window,
            o_signal, my_rank, tok_epoch, out_rope_cos_il, out_rope_sin_signed, out_rope_swap_idx,
            idx_rope_swap_idx, x_normed, q, qr, qr_scale, position_ids_bsd,
            idx_slot_mapping_bsd, inner_state_slot_mapping_bsd, idx_kv_unused, late_dep, q_push_tid,
        )
    return merge_tid


@pl.jit.inline
def attention_csa(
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
    rope_cos_t: pl.Tensor[[T, ROPE_HEAD_DIM], pl.BF16],
    rope_sin_t: pl.Tensor[[T, ROPE_HEAD_DIM], pl.BF16],
    step_cos_il: pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32],
    step_sin_signed: pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32],
    cmp_cos_il: pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32],
    cmp_sin_signed: pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32],
    cmp_wkv: pl.Tensor[[MAIN_OUT_DIM, D], pl.BF16],
    cmp_wgate: pl.Tensor[[MAIN_OUT_DIM, D], pl.BF16],
    cmp_ape: pl.Tensor[[COMPRESS_RATIO, MAIN_OUT_DIM], pl.FP32],
    cmp_norm_w: pl.Tensor[[HEAD_DIM], pl.BF16],
    compress_state: pl.Tensor[[MAIN_STATE_BLOCK_NUM_DYN, MAIN_STATE_BLOCK_SIZE, MAIN_STATE_DIM], pl.FP32],
    compress_state_block_table: pl.Tensor[[B, MAIN_STATE_MAX_BLOCKS], pl.INT32],
    idx_wq_b: pl.Tensor[[Q_LORA, IDX_N_HEADS * IDX_HEAD_DIM], pl.INT8],
    idx_wq_b_scale: pl.Tensor[[IDX_N_HEADS * IDX_HEAD_DIM], pl.FP32],
    weights_proj: pl.Tensor[[D, IDX_N_HEADS], pl.BF16],
    hadamard_idx: pl.Tensor[[IDX_HEAD_DIM, IDX_HEAD_DIM], pl.BF16],
    inner_wkv: pl.Tensor[[INNER_OUT_DIM, D], pl.BF16],
    inner_wgate: pl.Tensor[[INNER_OUT_DIM, D], pl.BF16],
    inner_ape: pl.Tensor[[COMPRESS_RATIO, INNER_OUT_DIM], pl.FP32],
    inner_norm_w: pl.Tensor[[IDX_HEAD_DIM], pl.BF16],
    inner_compress_state: pl.Tensor[
        [INNER_STATE_BLOCK_NUM_DYN, INNER_STATE_BLOCK_SIZE, INNER_STATE_DIM], pl.FP32
    ],
    inner_compress_state_block_table: pl.Tensor[[B, INNER_STATE_MAX_BLOCKS], pl.INT32],
    kv_cache: pl.Tensor[[ORI_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    cmp_kv: pl.Tensor[[CMP_BLOCK_NUM_DYN, CMP_STORAGE_BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    cmp_block_table: pl.Tensor[[B, CMP_MAX_BLOCKS], pl.INT32],
    idx_kv_cache: pl.Tensor[[IDX_CACHE_BLOCK_NUM_DYN, CMP_STORAGE_BLOCK_SIZE, 1, IDX_HEAD_DIM], pl.INT8],
    idx_kv_scale: pl.Tensor[[IDX_CACHE_BLOCK_NUM_DYN, CMP_STORAGE_BLOCK_SIZE, 1, 1], pl.FP32],
    idx_block_table: pl.Tensor[[B, IDX_CACHE_MAX_BLOCKS], pl.INT32],
    ori_slot_mapping: pl.Tensor[[T], pl.INT64],
    window_swa_indices: pl.Tensor[[T, WIN], pl.INT32],
    window_swa_lens: pl.Tensor[[T], pl.INT32],
    cmp_slot_mapping: pl.Tensor[[T], pl.INT64],
    idx_slot_mapping: pl.Tensor[[T], pl.INT64],
    state_slot_mapping: pl.Tensor[[T], pl.INT64],
    inner_state_slot_mapping: pl.Tensor[[T], pl.INT64],
    position_ids: pl.Tensor[[T], pl.INT32],
    kv_seq_lens: pl.Tensor[[B], pl.INT32],
    attn_sink: pl.Tensor[[H], pl.FP32],
    wo_a_shard: pl.Tensor[[GROUPS_PER_RANK, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b_shard: pl.Tensor[[GROUPS_PER_RANK, D, O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    x_out: pl.Tensor[[T, HC_MULT, D], pl.FP32],
    reduce_window: pld.DistributedTensor[[OPROJ_REDUCE_ROWS, D], pl.FP32],
    reduce_signal: pld.DistributedTensor[[OPROJ_N_RANKS, 1], pl.INT32],
    sync_signal: pld.DistributedTensor[[OPROJ_N_RANKS, 1], pl.INT32],
    q_window: pld.DistributedTensor[[TOK_Q_ROWS, HEAD_DIM], pl.BF16],
    q_signal: pld.DistributedTensor[[OPROJ_N_RANKS, 1], pl.INT32],
    o_window: pld.DistributedTensor[[TOK_O_ROWS, TOK_O_COLS], pl.BF16],
    o_signal: pld.DistributedTensor[[OPROJ_N_RANKS, 1], pl.INT32],
    my_rank: pl.Scalar[pl.INT32],
    oproj_epoch: pl.Scalar[pl.INT32],
    # Counts CSA layers only. oproj's epoch is shared with the HCA layers and so
    # advances twice per loop; these windows are notified by CSA layers alone, and
    # a wait for an epoch nobody will reach hangs the card.
    tok_epoch: pl.Scalar[pl.INT32],
    q_rope_cos_il: pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32],
    q_rope_sin_signed: pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32],
    q_rope_swap_idx: pl.Tensor[[T, ROPE_HEAD_DIM], pl.INT32],
    out_rope_cos_il: pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32],
    out_rope_sin_signed: pl.Tensor[[T, ROPE_HEAD_DIM], pl.FP32],
    out_rope_swap_idx: pl.Tensor[[CSA_ROPE_ROWS, ROPE_HEAD_DIM], pl.INT32],
    idx_rope_swap_idx: pl.Tensor[[IDX_ROPE_ROWS, ROPE_HEAD_DIM], pl.INT32],
):
    """CSA layer whose attention is token-sharded and projection group-sharded.

    Each rank owns consecutive query tokens for sparse attention. The output
    exchange gathers all tokens for its consecutive projection head groups.
    """
    o_packed = pl.create_tensor([O_GROUPS * T, O_GROUP_IN], dtype=pl.BF16)
    post_t = pl.create_tensor([T, HC_MULT], dtype=pl.FP32)
    comb_t = pl.create_tensor([T, HC_MULT * HC_MULT], dtype=pl.FP32)
    merge_tid = attention_csa_packed(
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
        step_cos_il,
        step_sin_signed,
        cmp_cos_il,
        cmp_sin_signed,
        cmp_wkv,
        cmp_wgate,
        cmp_ape,
        cmp_norm_w,
        compress_state,
        compress_state_block_table,
        idx_wq_b,
        idx_wq_b_scale,
        weights_proj,
        hadamard_idx,
        inner_wkv,
        inner_wgate,
        inner_ape,
        inner_norm_w,
        inner_compress_state,
        inner_compress_state_block_table,
        kv_cache,
        cmp_kv,
        cmp_block_table,
        idx_kv_cache,
        idx_kv_scale,
        idx_block_table,
        ori_slot_mapping,
        window_swa_indices,
        window_swa_lens,
        cmp_slot_mapping,
        idx_slot_mapping,
        state_slot_mapping,
        inner_state_slot_mapping,
        position_ids,
        kv_seq_lens,
        attn_sink,
        wo_a_shard,
        wo_b_shard,
        o_packed,
        post_t,
        comb_t,
        q_window,
        q_signal,
        o_window,
        o_signal,
        my_rank,
        tok_epoch,
        q_rope_cos_il,
        q_rope_sin_signed,
        q_rope_swap_idx,
        out_rope_cos_il,
        out_rope_sin_signed,
        out_rope_swap_idx,
        idx_rope_swap_idx,
    )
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
def clear_csa_oproj_signals(
    completion_anchor: pl.Tensor[[T, HC_MULT, D], pl.FP32],
    reduce_signal: pld.DistributedTensor[[OPROJ_N_RANKS, 1], pl.INT32],
    sync_signal: pld.DistributedTensor[[OPROJ_N_RANKS, 1], pl.INT32],
    q_signal: pld.DistributedTensor[[OPROJ_N_RANKS, 1], pl.INT32],
    o_signal: pld.DistributedTensor[[OPROJ_N_RANKS, 1], pl.INT32],
):
    """Clear this rank's o-projection counters after its last CSA layer.

    The projection's signals are monotonic within a dispatch so one window can
    carry every CSA layer; the caller resets them once, after the layer whose
    output proves every peer's final notify was observed.
    """
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="oproj_signal_clear") as s6_oproj_cleanup_tid:
        _completion_anchor = pl.read(completion_anchor, [0, 0, 0])
        zero = pl.cast(0, pl.INT32)
        for src in pl.range(OPROJ_N_RANKS):
            pl.write(reduce_signal, [src, 0], zero)
            pl.write(sync_signal, [src, 0], zero)
            pl.write(q_signal, [src, 0], zero)
            pl.write(o_signal, [src, 0], zero)
    return s6_oproj_cleanup_tid


@pl.jit
def attention_csa_test(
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
    compress_state: pl.Tensor[[MAIN_STATE_BLOCK_NUM_DYN, MAIN_STATE_BLOCK_SIZE, MAIN_STATE_DIM], pl.FP32],
    compress_state_block_table: pl.Tensor[[B, MAIN_STATE_MAX_BLOCKS], pl.INT32],
    idx_wq_b: pl.Tensor[[Q_LORA, IDX_N_HEADS * IDX_HEAD_DIM], pl.INT8],
    idx_wq_b_scale: pl.Tensor[[IDX_N_HEADS * IDX_HEAD_DIM], pl.FP32],
    weights_proj: pl.Tensor[[D, IDX_N_HEADS], pl.BF16],
    hadamard_idx: pl.Tensor[[IDX_HEAD_DIM, IDX_HEAD_DIM], pl.BF16],
    inner_wkv: pl.Tensor[[INNER_OUT_DIM, D], pl.BF16],
    inner_wgate: pl.Tensor[[INNER_OUT_DIM, D], pl.BF16],
    inner_ape: pl.Tensor[[COMPRESS_RATIO, INNER_OUT_DIM], pl.FP32],
    inner_norm_w: pl.Tensor[[IDX_HEAD_DIM], pl.BF16],
    inner_compress_state: pl.Tensor[
        [INNER_STATE_BLOCK_NUM_DYN, INNER_STATE_BLOCK_SIZE, INNER_STATE_DIM], pl.FP32
    ],
    inner_compress_state_block_table: pl.Tensor[[B, INNER_STATE_MAX_BLOCKS], pl.INT32],
    kv_cache: pl.InOut[pl.Tensor[[ORI_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16]],
    cmp_kv: pl.Tensor[[CMP_BLOCK_NUM_DYN, CMP_STORAGE_BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    cmp_block_table: pl.Tensor[[B, CMP_MAX_BLOCKS], pl.INT32],
    idx_kv_cache: pl.Tensor[[IDX_CACHE_BLOCK_NUM_DYN, CMP_STORAGE_BLOCK_SIZE, 1, IDX_HEAD_DIM], pl.INT8],
    idx_kv_scale: pl.Tensor[[IDX_CACHE_BLOCK_NUM_DYN, CMP_STORAGE_BLOCK_SIZE, 1, 1], pl.FP32],
    idx_block_table: pl.Tensor[[B, IDX_CACHE_MAX_BLOCKS], pl.INT32],
    ori_slot_mapping: pl.Tensor[[T], pl.INT64],
    window_swa_indices: pl.Tensor[[T, WIN], pl.INT32],
    window_swa_lens: pl.Tensor[[T], pl.INT32],
    cmp_slot_mapping: pl.Tensor[[T], pl.INT64],
    idx_slot_mapping: pl.Tensor[[T], pl.INT64],
    state_slot_mapping: pl.Tensor[[T], pl.INT64],
    inner_state_slot_mapping: pl.Tensor[[T], pl.INT64],
    position_ids: pl.Tensor[[T], pl.INT32],
    kv_seq_lens: pl.Tensor[[B], pl.INT32],
    attn_sink: pl.Tensor[[H], pl.FP32],
    wo_a_shard: pl.Tensor[[GROUPS_PER_RANK, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b_shard: pl.Tensor[[GROUPS_PER_RANK, D, O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    x_out: pl.Out[pl.Tensor[[T, HC_MULT, D], pl.FP32]],
    reduce_window: pld.DistributedTensor[[OPROJ_REDUCE_ROWS, D], pl.FP32],
    reduce_signal: pld.DistributedTensor[[OPROJ_N_RANKS, 1], pl.INT32],
    sync_signal: pld.DistributedTensor[[OPROJ_N_RANKS, 1], pl.INT32],
    q_window: pld.DistributedTensor[[TOK_Q_ROWS, HEAD_DIM], pl.BF16],
    q_signal: pld.DistributedTensor[[OPROJ_N_RANKS, 1], pl.INT32],
    o_window: pld.DistributedTensor[[TOK_O_ROWS, TOK_O_COLS], pl.BF16],
    o_signal: pld.DistributedTensor[[OPROJ_N_RANKS, 1], pl.INT32],
    my_rank: pl.Scalar[pl.INT32],
    oproj_epoch: pl.Scalar[pl.INT32],
    tok_epoch: pl.Scalar[pl.INT32],
):
    rope_cos_t = pl.create_tensor([T, ROPE_HEAD_DIM], dtype=pl.BF16)
    rope_sin_t = pl.create_tensor([T, ROPE_HEAD_DIM], dtype=pl.BF16)
    step_cos_il = pl.create_tensor([T, ROPE_HEAD_DIM], dtype=pl.FP32)
    step_sin_signed = pl.create_tensor([T, ROPE_HEAD_DIM], dtype=pl.FP32)
    cmp_cos_il = pl.create_tensor([T, ROPE_HEAD_DIM], dtype=pl.FP32)
    cmp_sin_signed = pl.create_tensor([T, ROPE_HEAD_DIM], dtype=pl.FP32)
    q_rope_cos_il = pl.create_tensor([T, ROPE_HEAD_DIM], dtype=pl.FP32)
    q_rope_sin_signed = pl.create_tensor([T, ROPE_HEAD_DIM], dtype=pl.FP32)
    q_rope_swap_idx = pl.create_tensor([T, ROPE_HEAD_DIM], dtype=pl.INT32)
    out_rope_cos_il = pl.create_tensor([T, ROPE_HEAD_DIM], dtype=pl.FP32)
    out_rope_sin_signed = pl.create_tensor([T, ROPE_HEAD_DIM], dtype=pl.FP32)
    out_rope_swap_idx = pl.create_tensor([CSA_ROPE_ROWS, ROPE_HEAD_DIM], dtype=pl.INT32)
    idx_rope_swap_idx = pl.create_tensor([IDX_ROPE_ROWS, ROPE_HEAD_DIM], dtype=pl.INT32)
    prepare_csa_metadata(
        freqs_cos,
        freqs_sin,
        position_ids,
        rope_cos_t,
        rope_sin_t,
        step_cos_il,
        step_sin_signed,
        cmp_cos_il,
        cmp_sin_signed,
        q_rope_cos_il,
        q_rope_sin_signed,
        q_rope_swap_idx,
        out_rope_cos_il,
        out_rope_sin_signed,
        out_rope_swap_idx,
        idx_rope_swap_idx,
    )
    attention_csa(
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
        step_cos_il,
        step_sin_signed,
        cmp_cos_il,
        cmp_sin_signed,
        cmp_wkv,
        cmp_wgate,
        cmp_ape,
        cmp_norm_w,
        compress_state,
        compress_state_block_table,
        idx_wq_b,
        idx_wq_b_scale,
        weights_proj,
        hadamard_idx,
        inner_wkv,
        inner_wgate,
        inner_ape,
        inner_norm_w,
        inner_compress_state,
        inner_compress_state_block_table,
        kv_cache,
        cmp_kv,
        cmp_block_table,
        idx_kv_cache,
        idx_kv_scale,
        idx_block_table,
        ori_slot_mapping,
        window_swa_indices,
        window_swa_lens,
        cmp_slot_mapping,
        idx_slot_mapping,
        state_slot_mapping,
        inner_state_slot_mapping,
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
        q_window,
        q_signal,
        o_window,
        o_signal,
        my_rank,
        oproj_epoch,
        tok_epoch,
        q_rope_cos_il,
        q_rope_sin_signed,
        q_rope_swap_idx,
        out_rope_cos_il,
        out_rope_sin_signed,
        out_rope_swap_idx,
        idx_rope_swap_idx,
    )
    clear_csa_oproj_signals(x_out, reduce_signal, sync_signal, q_signal, o_signal)
    return x_out


@pl.jit.host
def l3_attention_csa(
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
    compress_state: pl.Tensor[
        [OPROJ_N_RANKS, MAIN_STATE_BLOCK_NUM_DYN, MAIN_STATE_BLOCK_SIZE, MAIN_STATE_DIM], pl.FP32
    ],
    compress_state_block_table: pl.Tensor[[OPROJ_N_RANKS, B, MAIN_STATE_MAX_BLOCKS], pl.INT32],
    idx_wq_b: pl.Tensor[[OPROJ_N_RANKS, Q_LORA, IDX_N_HEADS * IDX_HEAD_DIM], pl.INT8],
    idx_wq_b_scale: pl.Tensor[[OPROJ_N_RANKS, IDX_N_HEADS * IDX_HEAD_DIM], pl.FP32],
    weights_proj: pl.Tensor[[OPROJ_N_RANKS, D, IDX_N_HEADS], pl.BF16],
    hadamard_idx: pl.Tensor[[OPROJ_N_RANKS, IDX_HEAD_DIM, IDX_HEAD_DIM], pl.BF16],
    inner_wkv: pl.Tensor[[OPROJ_N_RANKS, INNER_OUT_DIM, D], pl.BF16],
    inner_wgate: pl.Tensor[[OPROJ_N_RANKS, INNER_OUT_DIM, D], pl.BF16],
    inner_ape: pl.Tensor[[OPROJ_N_RANKS, COMPRESS_RATIO, INNER_OUT_DIM], pl.FP32],
    inner_norm_w: pl.Tensor[[OPROJ_N_RANKS, IDX_HEAD_DIM], pl.BF16],
    inner_compress_state: pl.Tensor[
        [OPROJ_N_RANKS, INNER_STATE_BLOCK_NUM_DYN, INNER_STATE_BLOCK_SIZE, INNER_STATE_DIM], pl.FP32
    ],
    inner_compress_state_block_table: pl.Tensor[[OPROJ_N_RANKS, B, INNER_STATE_MAX_BLOCKS], pl.INT32],
    kv_cache: pl.InOut[pl.Tensor[[OPROJ_N_RANKS, ORI_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16]],
    cmp_kv: pl.Tensor[[OPROJ_N_RANKS, CMP_BLOCK_NUM_DYN, CMP_STORAGE_BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    cmp_block_table: pl.Tensor[[OPROJ_N_RANKS, B, CMP_MAX_BLOCKS], pl.INT32],
    idx_kv_cache: pl.Tensor[
        [OPROJ_N_RANKS, IDX_CACHE_BLOCK_NUM_DYN, CMP_STORAGE_BLOCK_SIZE, 1, IDX_HEAD_DIM], pl.INT8
    ],
    idx_kv_scale: pl.Tensor[[OPROJ_N_RANKS, IDX_CACHE_BLOCK_NUM_DYN, CMP_STORAGE_BLOCK_SIZE, 1, 1], pl.FP32],
    idx_block_table: pl.Tensor[[OPROJ_N_RANKS, B, IDX_CACHE_MAX_BLOCKS], pl.INT32],
    ori_slot_mapping: pl.Tensor[[OPROJ_N_RANKS, T], pl.INT64],
    window_swa_indices: pl.Tensor[[OPROJ_N_RANKS, T, WIN], pl.INT32],
    window_swa_lens: pl.Tensor[[OPROJ_N_RANKS, T], pl.INT32],
    cmp_slot_mapping: pl.Tensor[[OPROJ_N_RANKS, T], pl.INT64],
    idx_slot_mapping: pl.Tensor[[OPROJ_N_RANKS, T], pl.INT64],
    state_slot_mapping: pl.Tensor[[OPROJ_N_RANKS, T], pl.INT64],
    inner_state_slot_mapping: pl.Tensor[[OPROJ_N_RANKS, T], pl.INT64],
    position_ids: pl.Tensor[[OPROJ_N_RANKS, T], pl.INT32],
    kv_seq_lens: pl.Tensor[[OPROJ_N_RANKS, B], pl.INT32],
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
    q_window_buf = pld.alloc_window_buffer([TOK_Q_ROWS, HEAD_DIM], dtype=pl.BF16)
    q_signal_buf = pld.alloc_window_buffer([OPROJ_N_RANKS, 1], dtype=pl.INT32)
    o_window_buf = pld.alloc_window_buffer([TOK_O_ROWS, TOK_O_COLS], dtype=pl.BF16)
    o_signal_buf = pld.alloc_window_buffer([OPROJ_N_RANKS, 1], dtype=pl.INT32)
    for r in pl.range(pld.world_size()):
        reduce_window = pld.window(reduce_window_buf, [OPROJ_REDUCE_ROWS, D], dtype=pl.FP32)
        reduce_signal = pld.window(reduce_signal_buf, [OPROJ_N_RANKS, 1], dtype=pl.INT32)
        sync_signal = pld.window(sync_signal_buf, [OPROJ_N_RANKS, 1], dtype=pl.INT32)
        q_window = pld.window(q_window_buf, [TOK_Q_ROWS, HEAD_DIM], dtype=pl.BF16)
        q_signal = pld.window(q_signal_buf, [OPROJ_N_RANKS, 1], dtype=pl.INT32)
        o_window = pld.window(o_window_buf, [TOK_O_ROWS, TOK_O_COLS], dtype=pl.BF16)
        o_signal = pld.window(o_signal_buf, [OPROJ_N_RANKS, 1], dtype=pl.INT32)
        attention_csa_test(x_hc[r], gate_w[r], hc_attn_fn[r], hc_attn_scale[r], hc_attn_base[r], attn_norm_w[r], wq_a[r], wq_b[r], wq_b_scale[r], wkv[r], gamma_cq[r], gamma_ckv[r], freqs_cos[r], freqs_sin[r], cmp_wkv[r], cmp_wgate[r], cmp_ape[r], cmp_norm_w[r], compress_state[r], compress_state_block_table[r], idx_wq_b[r], idx_wq_b_scale[r], weights_proj[r], hadamard_idx[r], inner_wkv[r], inner_wgate[r], inner_ape[r], inner_norm_w[r], inner_compress_state[r], inner_compress_state_block_table[r], kv_cache[r], cmp_kv[r], cmp_block_table[r], idx_kv_cache[r], idx_kv_scale[r], idx_block_table[r], ori_slot_mapping[r], window_swa_indices[r], window_swa_lens[r], cmp_slot_mapping[r], idx_slot_mapping[r], state_slot_mapping[r], inner_state_slot_mapping[r], position_ids[r], kv_seq_lens[r], attn_sink[r], wo_a_shard[r], wo_b_shard[r], wo_b_scale[r], x_out[r], reduce_window, reduce_signal, sync_signal, q_window, q_signal, o_window, o_signal, r, OPROJ_FIRST_EPOCH, pl.const(1, pl.INT32), device=r)


def golden_attention_csa(tensors):
    """Torch reference for the ratio-4 compression-step CSA orchestration."""
    import torch

    if __package__:
        from .decode_compressors import golden_compressor_ratio4 as golden_compressor
    else:
        from decode_compressors import golden_compressor_ratio4 as golden_compressor
    if __package__:
        from .hc_pre import golden_hc_pre
    else:
        from hc_pre import golden_hc_pre
    if __package__:
        from .decode_indexer import golden_indexer
    else:
        from decode_indexer import golden_indexer
    if __package__:
        from .qkv_proj_rope import golden_qkv_proj_rope
    else:
        from qkv_proj_rope import golden_qkv_proj_rope
    if __package__:
        from .rmsnorm import golden_rms_norm
    else:
        from rmsnorm import golden_rms_norm
    if __package__:
        from .decode_sparse_attn import golden_sparse_attn_csa as golden_sparse_attn
    else:
        from decode_sparse_attn import golden_sparse_attn_csa as golden_sparse_attn
    if __package__:
        from .hc_post_common import golden_hc_post
    else:
        from models.deepseek_v4_flash_lowlat.hc_post_common import golden_hc_post

    x_mixed = torch.zeros(T, D, dtype=torch.bfloat16)
    post_t = torch.zeros(T, HC_MULT, dtype=torch.float32)
    comb_t = torch.zeros(T, HC_MULT * HC_MULT, dtype=torch.float32)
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

    position_ids = tensors["position_ids"].to(torch.int64)
    position_ids_bsd = position_ids.reshape(B, S).to(torch.int32).contiguous()
    cmp_slot_mapping_bsd = tensors["cmp_slot_mapping"].reshape(B, S).to(torch.int64).contiguous()
    idx_slot_mapping_bsd = tensors["idx_slot_mapping"].reshape(B, S).to(torch.int64).contiguous()
    state_slot_mapping_bsd = tensors["state_slot_mapping"].reshape(B, S).to(torch.int64).contiguous()
    inner_state_slot_mapping_bsd = (
        tensors["inner_state_slot_mapping"].reshape(B, S).to(torch.int64).contiguous()
    )

    freqs_cos = tensors["freqs_cos"]
    freqs_sin = tensors["freqs_sin"]
    rope_cos_t = freqs_cos[position_ids].contiguous()
    rope_sin_t = freqs_sin[position_ids].contiguous()
    step_cos = freqs_cos[position_ids, :HALF_ROPE].float().contiguous()
    step_sin = freqs_sin[position_ids, :HALF_ROPE].float().contiguous()
    boundaries = (position_ids + 1) % COMPRESS_RATIO == 0
    cmp_pos = torch.where(boundaries, position_ids - COMPRESS_RATIO + 1, 0)
    cmp_cos = freqs_cos[cmp_pos, :HALF_ROPE].float().contiguous()
    cmp_sin = freqs_sin[cmp_pos, :HALF_ROPE].float().contiguous()

    q = torch.zeros(T, H, HEAD_DIM, dtype=torch.bfloat16)
    kv = torch.zeros(T, HEAD_DIM, dtype=torch.bfloat16)
    qr_i8 = torch.zeros(T, Q_LORA, dtype=torch.int8)
    qr_scale = torch.zeros(T, 1, dtype=torch.float32)
    x_normed = golden_rms_norm(x_mixed, tensors["attn_norm_w"])
    golden_qkv_proj_rope(
        {
            "x": x_normed,
            "wq_a": tensors["wq_a"],
            "wq_b": tensors["wq_b"],
            "wq_b_scale": tensors["wq_b_scale"],
            "wkv": tensors["wkv"],
            "rope_cos": rope_cos_t,
            "rope_sin": rope_sin_t,
            "gamma_cq": tensors["gamma_cq"],
            "gamma_ckv": tensors["gamma_ckv"],
            "q": q,
            "kv": kv,
            "qr": qr_i8,
            "qr_scale": qr_scale,
        }
    )

    kv_cache = tensors["kv_cache"]
    window_swa_indices = tensors["window_swa_indices"]
    window_swa_lens = tensors["window_swa_lens"]
    cmp_kv = tensors["cmp_kv"]
    cmp_block_table = tensors["cmp_block_table"]

    cmp_out = torch.zeros(B, S, HEAD_DIM, dtype=torch.float32)
    golden_compressor(
        {
            "x": x_normed.reshape(B, S, D),
            "kv": cmp_out,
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

    idx_kv = torch.zeros(B, S, IDX_HEAD_DIM, dtype=torch.float32)
    idx_score = torch.zeros(B, S, INDEXER_SCORE_LEN, dtype=torch.float32)
    idx_topk_full = torch.full((B, S, INDEXER_SCORE_LEN), -1, dtype=torch.int32)
    golden_indexer(
        {
            "x": x_normed.reshape(B, S, D),
            "qr": qr_i8,
            "qr_scale": qr_scale,
            "wq_b": tensors["idx_wq_b"],
            "wq_b_scale": tensors["idx_wq_b_scale"],
            "weights_proj": tensors["weights_proj"],
            "cos": step_cos,
            "sin": step_sin,
            "inner_cos": cmp_cos,
            "inner_sin": cmp_sin,
            "hadamard": tensors["hadamard_idx"],
            "inner_kv": idx_kv,
            "inner_compress_state": tensors["inner_compress_state"],
            "inner_compress_state_block_table": tensors["inner_compress_state_block_table"],
            "inner_wkv": tensors["inner_wkv"],
            "inner_wgate": tensors["inner_wgate"],
            "inner_ape": tensors["inner_ape"],
            "inner_norm_w": tensors["inner_norm_w"],
            "idx_kv_cache": tensors["idx_kv_cache"],
            "idx_kv_scale": tensors["idx_kv_scale"],
            "idx_block_table": tensors["idx_block_table"],
            "score": idx_score,
            "topk_idxs": idx_topk_full,
            "position_ids": position_ids_bsd,
            "idx_slot_mapping": idx_slot_mapping_bsd,
            "inner_state_slot_mapping": inner_state_slot_mapping_bsd,
            "kv_seq_lens": tensors["kv_seq_lens"],
            "offset": torch.tensor(0, dtype=torch.int32),
        }
    )

    ori_slot_mapping = tensors["ori_slot_mapping"].to(torch.int64)
    for t in range(T):
        write_row = int(ori_slot_mapping[t].item())
        if write_row >= 0:
            blk_id = write_row // BLOCK_SIZE
            intra = write_row % BLOCK_SIZE
            kv_cache[blk_id, intra, 0] = kv[t]

    idx_topk_flat = idx_topk_full.view(T, INDEXER_SCORE_LEN)

    attn_out = torch.zeros(T, D, dtype=torch.bfloat16)
    # sparse_attn_csa folds the compressed-slot masking in (0 <= raw < floor((pos+1)/
    # COMPRESS_RATIO)); pass raw idx_topk + position so the golden masks the same way.
    golden_sparse_attn(
        {
            "q": q,
            "ori_kv": kv_cache,
            "window_swa_indices": window_swa_indices,
            "cmp_kv": cmp_kv,
            "cmp_block_table": cmp_block_table,
            "idx_topk": idx_topk_flat,
            "position_ids": position_ids.view(T, 1),
            "attn_sink": tensors["attn_sink"],
            "freqs_cos": rope_cos_t,
            "freqs_sin": rope_sin_t,
            "wo_a": tensors["wo_a"],
            "wo_b": tensors["wo_b"],
            "wo_b_scale": tensors["wo_b_scale"],
            "attn_out": attn_out,
            "tp_projection": tensors.get("tp_projection", False),
        }
    )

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
    import torch

    if __package__:
        from .utils import (
            block_table,
            compressed_slot_mapping,
            csa_decode_start_set,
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
            csa_decode_start_set,
            kv_seq_lens_from_starts,
            ori_slot_mapping,
            position_ids_from_starts,
            resolve_start_positions,
            state_slot_mapping,
            swa_indices_and_lens,
        )
    from golden import TensorSpec

    if __package__:
        from .hc_pre import golden_hc_pre
    else:
        from hc_pre import golden_hc_pre
    if __package__:
        from .utils import build_rope_tables
    else:
        from utils import build_rope_tables

    shared_freqs_cos, shared_freqs_sin = build_rope_tables(M, COMPRESS_RATIO, dtype=torch.bfloat16)

    def round_half_away_from_zero(x):
        return torch.sign(x) * torch.floor(torch.abs(x) + 0.5)

    def quant_w_per_output_channel(w):
        amax = w.float().abs().amax(dim=0).clamp_min(INT8_AMAX_EPS)
        scale_quant = INT8_SCALE_MAX / amax
        scaled = w.float() * scale_quant.view(1, w.shape[1])
        w_i32 = round_half_away_from_zero(scaled).to(torch.int32)
        w_i32 = torch.clamp(w_i32, -int(INT8_SCALE_MAX), int(INT8_SCALE_MAX))
        w_i8 = w_i32.to(torch.float16).to(torch.int8)
        return w_i8, (1.0 / scale_quant).float()

    def quant_w_per_row(w):
        amax = w.float().abs().amax(dim=-1).clamp_min(INT8_AMAX_EPS)
        scale_quant = INT8_SCALE_MAX / amax
        scaled = w.float() * scale_quant.unsqueeze(-1)
        w_i32 = round_half_away_from_zero(scaled).to(torch.int32)
        w_i32 = torch.clamp(w_i32, -int(INT8_SCALE_MAX), int(INT8_SCALE_MAX))
        w_i8 = w_i32.to(torch.float16).to(torch.int8)
        return w_i8, (1.0 / scale_quant).float()

    def init_x_hc():
        return torch.empty(T, HC_MULT, D).uniform_(-1, 1)

    # Real layer-8 (CSA, ratio-4) hc_attn scale/base (fn synthetic at real magnitude). A
    # synthetic scale=0.5/base=0 leaves hc_pre post~=1 + near-uniform comb, cancelling attn_out
    # and the hc residual to near-zero in x_out where W8A8 noise blows up the relative tail.
    def init_hc_attn_fn():
        return torch.randn(MIX_HC, HC_DIM) * 0.0519

    def init_hc_attn_scale():
        return torch.tensor([0.076099, 0.032597, 0.226994])

    def init_hc_attn_base():
        return torch.tensor(
            [
                5.9166,
                -3.6223,
                -2.9324,
                -3.3124,
                -3.9100,
                -0.9384,
                -3.3256,
                -2.5240,
                2.0706,
                -2.5728,
                0.1424,
                -3.9453,
                -3.8859,
                3.4634,
                -3.3799,
                -2.6077,
                -2.7191,
                -2.4846,
                2.0395,
                -0.5010,
                -3.5992,
                -2.7520,
                -3.3493,
                3.1587,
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

    def init_normalized_cache(shape):
        cache = torch.randn(*shape)
        denom = cache.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(EPS)
        return (cache / denom).to(torch.bfloat16)

    # Compressor/indexer fixtures calibrated to the real DeepSeek-V4-Flash CSA layers
    # (mean l8/l32 of extract_weights_flash). The BF16 weights are clean zero-mean Gaussian
    # (no quant grid), so randn x measured-std is in-distribution; the RMSNorm gammas center
    # near a measured mean (not ones); idx_wq_b is the only quantized one (see below).
    def init_cmp_wkv():
        return torch.randn(MAIN_OUT_DIM, D) * 0.0245

    def init_cmp_wgate():
        return torch.randn(MAIN_OUT_DIM, D) * 0.0388

    def init_cmp_ape():
        return torch.randn(COMPRESS_RATIO, MAIN_OUT_DIM) * 0.1243

    def init_cmp_norm_w():
        return 0.9666 + 0.1929 * torch.randn(HEAD_DIM)

    def init_compress_state():
        state = torch.zeros(MAIN_STATE_BLOCK_NUM, MAIN_STATE_BLOCK_SIZE, MAIN_STATE_DIM)
        state[:, :, MAIN_OUT_DIM:] = float("-inf")
        starts = init_start_pos().to(torch.int64)
        hist = torch.randn(MAIN_STATE_BLOCK_NUM, MAIN_STATE_BLOCK_SIZE, MAIN_STATE_DIM) * 0.05
        state_table = init_compress_state_block_table().to(torch.int64)
        for b in range(B):
            for abs_pos in range(int(starts[b].item())):
                logical_blk = abs_pos // MAIN_STATE_BLOCK_SIZE
                blk = int(state_table[b, logical_blk].item())
                intra = abs_pos % MAIN_STATE_BLOCK_SIZE
                state[blk, intra] = hist[blk, intra]
        return state

    def init_compress_state_block_table():
        return block_table(
            batch=B,
            table_blocks=MAIN_STATE_MAX_BLOCKS,
            physical_blocks=MAIN_STATE_PHYSICAL_BLOCKS,
        )

    def init_weights_proj():
        return torch.randn(D, IDX_N_HEADS) * 0.2313

    def init_hadamard_idx():
        h = torch.ones((1, 1))
        while h.shape[0] < IDX_HEAD_DIM:
            h = torch.cat(
                [
                    torch.cat([h, h], dim=1),
                    torch.cat([h, -h], dim=1),
                ],
                dim=0,
            )
        return h / (IDX_HEAD_DIM**0.5)

    def init_inner_wkv():
        return torch.randn(INNER_OUT_DIM, D) * 0.0293

    def init_inner_wgate():
        return torch.randn(INNER_OUT_DIM, D) * 0.0512

    def init_inner_ape():
        return torch.randn(COMPRESS_RATIO, INNER_OUT_DIM) * 0.1528

    def init_inner_norm_w():
        return 0.6850 + 0.2610 * torch.randn(IDX_HEAD_DIM)

    def init_inner_compress_state():
        state = torch.zeros(INNER_STATE_BLOCK_NUM, INNER_STATE_BLOCK_SIZE, INNER_STATE_DIM)
        state[:, :, INNER_OUT_DIM:] = float("-inf")
        starts = init_start_pos().to(torch.int64)
        hist = torch.randn(INNER_STATE_BLOCK_NUM, INNER_STATE_BLOCK_SIZE, INNER_STATE_DIM) * 0.05
        state_table = init_inner_compress_state_block_table().to(torch.int64)
        for b in range(B):
            for abs_pos in range(int(starts[b].item())):
                logical_blk = abs_pos // INNER_STATE_BLOCK_SIZE
                blk = int(state_table[b, logical_blk].item())
                intra = abs_pos % INNER_STATE_BLOCK_SIZE
                state[blk, intra] = hist[blk, intra]
        return state

    def init_inner_compress_state_block_table():
        return block_table(
            batch=B,
            table_blocks=INNER_STATE_MAX_BLOCKS,
            physical_blocks=INNER_STATE_PHYSICAL_BLOCKS,
        )

    def init_kv_cache():
        return init_normalized_cache((ORI_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM))

    def init_window_block_table():
        return block_table(batch=B, table_blocks=ORI_TABLE_MAX_BLOCKS, physical_blocks=ORI_BLOCK_NUM)

    def init_cmp_kv():
        return init_normalized_cache((CMP_BLOCK_NUM, CMP_STORAGE_BLOCK_SIZE, 1, HEAD_DIM))

    def init_cmp_block_table():
        return block_table(
            batch=B,
            table_blocks=CMP_MAX_BLOCKS,
            physical_blocks=CMP_BLOCK_NUM,
        )

    def init_idx_kv_cache():
        return init_normalized_cache((IDX_CACHE_BLOCK_NUM, CMP_STORAGE_BLOCK_SIZE, 1, IDX_HEAD_DIM))

    def init_idx_block_table():
        return block_table(
            batch=B,
            table_blocks=IDX_CACHE_MAX_BLOCKS,
            physical_blocks=IDX_CACHE_BLOCK_NUM,
        )

    def init_attn_sink():
        return torch.ones(H) * 4.0

    def init_default_start_pos():
        # Canonical CSA start-position set (ratio-4 compressor + indexer + sliding-window + 8k).
        return csa_decode_start_set(
            batch=B, seq=S, compress_ratio=COMPRESS_RATIO, state_block_size=INNER_STATE_BLOCK_SIZE, window=WIN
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

    def init_idx_slot_mapping():
        positions = position_ids_from_starts(init_start_pos(), seq=S)
        return (
            compressed_slot_mapping(
                positions,
                init_idx_block_table(),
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
                state_block_size=MAIN_STATE_BLOCK_SIZE,
            )
            .reshape(-1)
            .contiguous()
        )

    def init_inner_state_slot_mapping():
        return (
            state_slot_mapping(
                position_ids_from_starts(init_start_pos(), seq=S),
                init_inner_compress_state_block_table(),
                state_block_size=INNER_STATE_BLOCK_SIZE,
            )
            .reshape(-1)
            .contiguous()
        )

    def init_wo_a():
        return torch.randn(O_GROUPS, O_LORA, O_GROUP_IN) / O_GROUP_IN**0.5

    def init_wo_b():
        return torch.randn(D, O_GROUPS * O_LORA) / (O_GROUPS * O_LORA) ** 0.5

    shared_x_hc = init_x_hc().to(torch.bfloat16)
    shared_hc_attn_fn = init_hc_attn_fn().to(torch.float32)
    shared_hc_attn_scale = init_hc_attn_scale().to(torch.float32)
    shared_hc_attn_base = init_hc_attn_base().to(torch.float32)
    shared_attn_norm_w = init_attn_norm_w().to(torch.float32)
    shared_wq_a = init_wq_a().to(torch.bfloat16)
    shared_gamma_cq = init_gamma_cq().to(torch.bfloat16)

    shared_x_mixed = torch.zeros(T, D, dtype=torch.bfloat16)
    shared_post = torch.zeros(T, HC_MULT, dtype=torch.float32)
    shared_comb = torch.zeros(T, HC_MULT * HC_MULT, dtype=torch.float32)
    golden_hc_pre(
        {
            "x": shared_x_hc,
            "hc_fn": shared_hc_attn_fn,
            "hc_scale": shared_hc_attn_scale,
            "hc_base": shared_hc_attn_base,
            "x_mixed": shared_x_mixed,
            "post": shared_post,
            "comb": shared_comb,
        }
    )
    # idx_wq_b is the only quantized indexer weight: simulate the real MXFP8 (e4m3 +
    # 128x128-block E8M0) grid like the shared experts (199 levels, scaleCV ~0.61, ~1.1% zero
    # spike) instead of a benign randn INT8. gen_shared_weight reduces over the last (in) dim
    # and yields scale per output channel, so build [out, in] then transpose to [Q_LORA, out].
    if __package__:
        from .decode_indexer import gen_shared_weight
    else:
        from decode_indexer import gen_shared_weight
    idx_wq_b_i8_T, idx_wq_b_scale = gen_shared_weight(
        (IDX_N_HEADS * IDX_HEAD_DIM, Q_LORA), dequant_std=0.108, chan_cv=0.56
    )
    idx_wq_b_i8 = idx_wq_b_i8_T.t().contiguous()
    shared_weights_proj = init_weights_proj().to(torch.bfloat16)
    shared_hadamard_idx = init_hadamard_idx().to(torch.bfloat16)
    shared_idx_kv_cache = init_idx_kv_cache().to(torch.bfloat16)
    # C8 indexer cache: INT8 + per-position scale from the bf16-rounded draw
    if __package__:
        from .utils import int8_quant_per_row
    else:
        from utils import int8_quant_per_row
    _idx_kv_i8, _idx_kv_sc = int8_quant_per_row(
        shared_idx_kv_cache.float().reshape(IDX_CACHE_BLOCK_NUM * CMP_STORAGE_BLOCK_SIZE, IDX_HEAD_DIM)
    )
    shared_idx_kv_cache_i8 = _idx_kv_i8.view(IDX_CACHE_BLOCK_NUM, CMP_STORAGE_BLOCK_SIZE, 1, IDX_HEAD_DIM)
    shared_idx_kv_scale = _idx_kv_sc.view(IDX_CACHE_BLOCK_NUM, CMP_STORAGE_BLOCK_SIZE, 1, 1)

    wq_b_bf16 = init_wq_b().to(torch.bfloat16)
    wq_b_i8, wq_b_scale = quant_w_per_output_channel(wq_b_bf16)
    wo_b_bf16 = init_wo_b().to(torch.bfloat16)
    wo_b_i8, wo_b_scale = quant_w_per_row(wo_b_bf16)

    return [
        TensorSpec("x_hc", [T, HC_MULT, D], torch.float32, init_value=lambda: shared_x_hc.clone()),
        TensorSpec(
            "gate_w",
            [N_EXPERTS, D],
            torch.float32,
            init_value=lambda: torch.empty([N_EXPERTS, D], dtype=torch.float32).uniform_(-0.1, 0.1),
        ),
        TensorSpec(
            "hc_attn_fn", [MIX_HC, HC_DIM], torch.float32, init_value=lambda: shared_hc_attn_fn.clone()
        ),
        TensorSpec("hc_attn_scale", [3], torch.float32, init_value=lambda: shared_hc_attn_scale.clone()),
        TensorSpec("hc_attn_base", [MIX_HC], torch.float32, init_value=lambda: shared_hc_attn_base.clone()),
        TensorSpec("attn_norm_w", [D], torch.bfloat16, init_value=lambda: shared_attn_norm_w.clone()),
        TensorSpec("wq_a", [D, Q_LORA], torch.bfloat16, init_value=lambda: shared_wq_a.clone()),
        TensorSpec("wq_b", [Q_LORA, H * HEAD_DIM], torch.int8, init_value=lambda: wq_b_i8),
        TensorSpec("wq_b_scale", [H * HEAD_DIM], torch.float32, init_value=lambda: wq_b_scale),
        TensorSpec("wkv", [D, HEAD_DIM], torch.bfloat16, init_value=init_wkv),
        TensorSpec("gamma_cq", [Q_LORA], torch.bfloat16, init_value=lambda: shared_gamma_cq.clone()),
        TensorSpec("gamma_ckv", [HEAD_DIM], torch.bfloat16, init_value=init_gamma_ckv),
        TensorSpec(
            "freqs_cos",
            [MAX_SEQ_LEN, ROPE_HEAD_DIM],
            torch.bfloat16,
            init_value=lambda: shared_freqs_cos.clone(),
        ),
        TensorSpec(
            "freqs_sin",
            [MAX_SEQ_LEN, ROPE_HEAD_DIM],
            torch.bfloat16,
            init_value=lambda: shared_freqs_sin.clone(),
        ),
        TensorSpec("cmp_wkv", [MAIN_OUT_DIM, D], torch.bfloat16, init_value=init_cmp_wkv),
        TensorSpec("cmp_wgate", [MAIN_OUT_DIM, D], torch.bfloat16, init_value=init_cmp_wgate),
        TensorSpec("cmp_ape", [COMPRESS_RATIO, MAIN_OUT_DIM], torch.float32, init_value=init_cmp_ape),
        TensorSpec("cmp_norm_w", [HEAD_DIM], torch.bfloat16, init_value=init_cmp_norm_w),
        TensorSpec(
            "compress_state",
            [MAIN_STATE_BLOCK_NUM, MAIN_STATE_BLOCK_SIZE, MAIN_STATE_DIM],
            torch.float32,
            init_value=init_compress_state,
        ),
        TensorSpec(
            "compress_state_block_table",
            [B, MAIN_STATE_MAX_BLOCKS],
            torch.int32,
            init_value=init_compress_state_block_table,
        ),
        TensorSpec(
            "idx_wq_b", [Q_LORA, IDX_N_HEADS * IDX_HEAD_DIM], torch.int8, init_value=lambda: idx_wq_b_i8
        ),
        TensorSpec(
            "idx_wq_b_scale", [IDX_N_HEADS * IDX_HEAD_DIM], torch.float32, init_value=lambda: idx_wq_b_scale
        ),
        TensorSpec(
            "weights_proj", [D, IDX_N_HEADS], torch.bfloat16, init_value=lambda: shared_weights_proj.clone()
        ),
        TensorSpec(
            "hadamard_idx",
            [IDX_HEAD_DIM, IDX_HEAD_DIM],
            torch.bfloat16,
            init_value=lambda: shared_hadamard_idx.clone(),
        ),
        TensorSpec("inner_wkv", [INNER_OUT_DIM, D], torch.bfloat16, init_value=init_inner_wkv),
        TensorSpec("inner_wgate", [INNER_OUT_DIM, D], torch.bfloat16, init_value=init_inner_wgate),
        TensorSpec("inner_ape", [COMPRESS_RATIO, INNER_OUT_DIM], torch.float32, init_value=init_inner_ape),
        TensorSpec("inner_norm_w", [IDX_HEAD_DIM], torch.bfloat16, init_value=init_inner_norm_w),
        TensorSpec(
            "inner_compress_state",
            [INNER_STATE_BLOCK_NUM, INNER_STATE_BLOCK_SIZE, INNER_STATE_DIM],
            torch.float32,
            init_value=init_inner_compress_state,
        ),
        TensorSpec(
            "inner_compress_state_block_table",
            [B, INNER_STATE_MAX_BLOCKS],
            torch.int32,
            init_value=init_inner_compress_state_block_table,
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
        TensorSpec(
            "idx_kv_cache",
            [IDX_CACHE_BLOCK_NUM, CMP_STORAGE_BLOCK_SIZE, 1, IDX_HEAD_DIM],
            torch.int8,
            init_value=lambda: shared_idx_kv_cache_i8.clone(),
        ),
        TensorSpec(
            "idx_kv_scale",
            [IDX_CACHE_BLOCK_NUM, CMP_STORAGE_BLOCK_SIZE, 1, 1],
            torch.float32,
            init_value=lambda: shared_idx_kv_scale.clone(),
        ),
        TensorSpec(
            "idx_block_table", [B, IDX_CACHE_MAX_BLOCKS], torch.int32, init_value=init_idx_block_table
        ),
        TensorSpec("ori_slot_mapping", [T], torch.int64, init_value=init_ori_slot_mapping),
        TensorSpec("window_swa_indices", [T, WIN], torch.int32, init_value=init_window_swa_indices),
        TensorSpec("window_swa_lens", [T], torch.int32, init_value=init_window_swa_lens),
        TensorSpec("cmp_slot_mapping", [T], torch.int64, init_value=init_cmp_slot_mapping),
        TensorSpec("idx_slot_mapping", [T], torch.int64, init_value=init_idx_slot_mapping),
        TensorSpec("state_slot_mapping", [T], torch.int64, init_value=init_state_slot_mapping),
        TensorSpec("inner_state_slot_mapping", [T], torch.int64, init_value=init_inner_state_slot_mapping),
        TensorSpec("position_ids", [T], torch.int32, init_value=init_position_ids),
        TensorSpec("kv_seq_lens", [B], torch.int32, init_value=init_kv_seq_lens),
        TensorSpec("attn_sink", [H], torch.float32, init_value=init_attn_sink),
        TensorSpec("wo_a", [O_GROUPS, O_LORA, O_GROUP_IN], torch.bfloat16, init_value=init_wo_a),
        TensorSpec("wo_b", [D, O_GROUPS * O_LORA], torch.int8, init_value=lambda: wo_b_i8),
        TensorSpec("wo_b_scale", [D], torch.float32, init_value=lambda: wo_b_scale),
        TensorSpec("x_out", [T, HC_MULT, D], torch.float32),
    ]


def build_l3_tensor_specs(start_pos=None):
    """The single-card CSA fixture, replicated per rank, with the o-proj weights sharded.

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


def golden_attention_csa_l3(tensors):
    """Per-rank golden: rebuild the full weights from the shards, then reuse the layer's."""

    wo_a, wo_b = OTP.projection_weights(tensors)
    for r in range(OPROJ_N_RANKS):
        per_rank = {k: (v[r] if k not in ("wo_a_shard", "wo_b_shard") else v)
                    for k, v in tensors.items()}
        per_rank["wo_a"] = wo_a
        per_rank["wo_b"] = wo_b
        per_rank["tp_projection"] = True
        golden_attention_csa(per_rank)
        for k, v in per_rank.items():
            if k in tensors and k not in ("wo_a", "wo_b", "wo_a_shard", "wo_b_shard"):
                tensors[k][r] = v


if __name__ == "__main__":
    import argparse
    from golden import ratio_allclose, ratio_reldiff, run
    from pypto.ir.distributed_compiled_program import DistributedConfig

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", type=str, default="a2a3",
                        choices=["a2a3", "a2a3sim", "a5", "a5sim"])
    parser.add_argument("-d", "--device", type=str,
                        default=",".join(str(i) for i in range(OPROJ_N_RANKS)),
                        help=f"comma-separated device ids; need at least {OPROJ_N_RANKS}")
    parser.add_argument("--start-pos", type=int, default=None)
    parser.add_argument("--pre-sync", action="store_true", default=False,
                        help="Emit a leading barrier so host dispatch skew is absorbed "
                             "before the measured layer instead of inside the reduce.")
    parser.add_argument("--enable-chip-swimlane", type=int, nargs="?", const=1, default=0,
                        choices=(0, 1, 2, 4))
    parser.add_argument("--golden-data", type=str, default=None)
    parser.add_argument("--save-data", action="store_true", default=False)
    parser.add_argument("--dump-passes", action="store_true", default=False)
    parser.add_argument("--sim", action="store_true")
    parser.add_argument("--compile-only", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=0, help="Seed for the generated correctness fixture.")
    if __package__:
        from .decode_shapes import CONTEXT_CAPACITY
    else:
        from decode_shapes import CONTEXT_CAPACITY

    parser.add_argument("--max-seq-len", type=int, default=CONTEXT_CAPACITY, help="import-time context capacity (default 1048576)")
    parser.add_argument("--tp", type=int, default=OPROJ_N_RANKS, choices=[1, 2, 4, 8])
    args = parser.parse_args()

    import torch

    torch.manual_seed(args.seed)
    print(f"CSA fixture seed: {args.seed}", flush=True)
    device_ids = [int(d) for d in args.device.split(",")]
    assert len(device_ids) >= OPROJ_N_RANKS, f"need at least {OPROJ_N_RANKS} devices, got {device_ids}"

    result = run(
        fn=l3_attention_csa,
        specs=build_l3_tensor_specs(args.start_pos),
        golden_fn=golden_attention_csa_l3,
        golden_data=args.golden_data,
        save_data=args.save_data,
        compile_only=args.compile_only,
        config=dict(
            dump_passes=args.dump_passes,
            distributed_config=DistributedConfig(device_ids=device_ids[:OPROJ_N_RANKS], num_sub_workers=0),
            backend_type=args.platform.removesuffix("sim"),
            execution_mode=args.sim or args.platform.endswith("sim"),
            enable_chip_swimlane=args.enable_chip_swimlane,
        ),
        atol=1e-2,
        rtol=1e-2,
        compare_fn={
            # Use the 5% bad-point allowance also used by the MoE layer fixture.
            # Keep the existing point threshold and worst-point cap.
            "x_out": ratio_reldiff(diff_thd=3e-3, pct_thd=0.05, max_diff_hd=1),
            "kv_cache": ratio_allclose(atol=1e-4, rtol=1.0 / 128),
        },
    )
    if not result.passed:
        if result.error:
            print(result.error)
        raise SystemExit(1)
