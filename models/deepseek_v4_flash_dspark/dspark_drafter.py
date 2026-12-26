# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: devices=2
"""Compose the three-layer DeepSeek-V4-Flash DSpark drafter with DSA-CP attention."""

import sys

import config


_TP_CHOICES = (1, 2, 4)
_EP_CHOICES = (2, 4, 8, 16)
_TP_DEFAULT = 2
_EP_DEFAULT = 2


def _parse_parallel_arg(name: str, default: int) -> tuple[int, bool]:
    flag = f"--{name}"
    for index, argument in enumerate(sys.argv):
        if argument == flag and index + 1 < len(sys.argv):
            return int(sys.argv[index + 1]), True
        if argument.startswith(f"{flag}="):
            return int(argument.split("=", 1)[1]), True
    return default, False


config.TP, _tp_explicit = _parse_parallel_arg("tp", _TP_DEFAULT)
config.EP, _ep_explicit = _parse_parallel_arg("ep", _EP_DEFAULT)
if config.TP not in _TP_CHOICES:
    raise ValueError(f"--tp must be one of {_TP_CHOICES} (got {config.TP})")
if config.EP not in _EP_CHOICES:
    raise ValueError(f"--ep must be one of {_EP_CHOICES} (got {config.EP})")
config.MOE_TOKENS = config.DECODE_TOKENS // config.TP
_caller_argv_length = len(sys.argv)
if not _tp_explicit:
    sys.argv.extend(("--tp", str(config.TP)))
if not _ep_explicit:
    sys.argv.extend(("--ep", str(config.EP)))

import pypto.language as pl
import pypto.language.distributed as pld
from pypto.ir import DistributedConfig

from config import (
    NATIVE_DECODE,
    HBG_PROGRAM_CONTEXT_LIMIT,
    NATIVE_SINGLE_REQUEST_HBG,
    BLOCK_SIZE,
    DECODE_SEQ,
    FLASH as M,
    KV_ORI_BLOCK_NUM,
    MOE_TOKENS,
    PREFILL_TOKENS,
)
from dspark_attention import T as DSPARK_ATTENTION_T, dspark_attention
from dspark_context_kv import dspark_context_kv
from decode_o_proj import (
    ATTENTION_PUBLISH_WORKERS,
    ATTENTION_WINDOW_ROWS,
    COMM_ROW_TILE,
    GROUP_T_PAD,
    LOCAL_O_GROUPS,
    LOCAL_T_PAD,
    O_WINDOW_ROWS,
    TP_SIZE,
    decode_o_proj_tp1_hc,
    o_group_a2a,
    o_proj_reduce_scatter,
)
from hc_head import hc_head
from hc_post import hc_post_prefill
from hc_pre import hc_pre_norm
from lookup_embedding import lookup_embedding
from rmsnorm import rms_norm
from decode_moe import AUX_PAD, IDX_PAD, clear_moe_signals, make_moe
from moe_common import (
    EPLB_BANK_ROWS,
    EPLB_LAYERS,
    MOE_INTER,
    N_EXPERTS_GLOBAL,
    N_RANKS,
    N_ROUTES,
    RECV_MAX,
    TOPK,
    VOCAB,
)
from prefill_cp_token_allgather import (
    PREFILL_GROUP_CAP,
    TP_SIZE as PREFILL_CP_SIZE,
    prefill_cp_token_allgather_step,
)
del sys.argv[_caller_argv_length:]

N_LOCAL = N_EXPERTS_GLOBAL // N_RANKS
META_SLOTS = (N_LOCAL + 15) // 16 * 16
moe = make_moe(N_LOCAL)

T_MAIN_DYN = pl.dynamic("DSPARK_BACKBONE_T_MAIN_DYN")
CP_CONTEXT_T_DYN = pl.dynamic("DSPARK_BACKBONE_CP_CONTEXT_T_DYN")
B_DYN = pl.dynamic("DSPARK_BACKBONE_B_DYN")
PREPARE_T_MAIN_DYN = pl.dynamic("DSPARK_PREPARE_T_MAIN_DYN")
PREPARE_B_DYN = pl.dynamic("DSPARK_PREPARE_B_DYN")
METADATA_B_DYN = pl.dynamic("DSPARK_METADATA_B_DYN")
MAIN_PROJ_T_DYN = pl.dynamic("DSPARK_PROJ_T_DYN")

# DSpark program contract.
NATIVE_OWNER_RANK = NATIVE_DECODE.owner_rank
DSPARK_DRAFT_LAYERS = 3
DSPARK_QUERY_WIDTH = DECODE_SEQ - 1
DSPARK_QUERY_PAD = DECODE_SEQ
DSPARK_NOISE_TOKEN_ID = 128799
DSPARK_MAX_BATCH = MOE_TOKENS // DSPARK_QUERY_PAD
DSPARK_SUPPORTED_BATCHES = tuple(sorted({batch for batch in (2, 4, 8, 12, 16, DSPARK_MAX_BATCH) if batch <= DSPARK_MAX_BATCH}))
# Each rank owns complete seven-row request blocks; a CP group therefore carries
# exactly DSPARK_CP_SIZE times one supported local batch.
DSPARK_QUERY_TOKENS = DSPARK_MAX_BATCH * DSPARK_QUERY_WIDTH
DSPARK_MOE_TOKENS = DSPARK_MAX_BATCH * DSPARK_QUERY_PAD
DSPARK_SWA_INDEX_WIDTH = (M.sliding_window + DSPARK_QUERY_WIDTH + 63) // 64 * 64
DSPARK_CP_SIZE = PREFILL_CP_SIZE

# Query rows follow the configured per-rank MoE token slab.
assert DSPARK_QUERY_TOKENS == DSPARK_ATTENTION_T
assert DSPARK_MOE_TOKENS == MOE_TOKENS
assert DSPARK_SWA_INDEX_WIDTH >= M.sliding_window + DSPARK_QUERY_WIDTH
assert DSPARK_QUERY_TOKENS <= LOCAL_T_PAD
assert DSPARK_CP_SIZE == TP_SIZE
assert N_RANKS % DSPARK_CP_SIZE == 0
assert PREFILL_TOKENS % DSPARK_CP_SIZE == 0
assert DSPARK_CP_SIZE * DSPARK_QUERY_TOKENS <= PREFILL_GROUP_CAP
assert (
    DSPARK_CP_SIZE
    * DSPARK_MAX_BATCH
    * ((M.sliding_window + DSPARK_QUERY_WIDTH + BLOCK_SIZE - 1) // BLOCK_SIZE)
    <= KV_ORI_BLOCK_NUM
)

# model config
T = DSPARK_MOE_TOKENS
T_QUERY = DSPARK_QUERY_TOKENS
D = M.hidden_size
H = M.num_attention_heads
HEAD_DIM = M.head_dim
ROPE_DIM = M.qk_rope_head_dim
ROPE_HALF = ROPE_DIM // 2
NOPE_DIM = M.nope_head_dim
Q_LORA = M.q_lora_rank
MAX_SEQ_LEN = M.max_position_embeddings
HC_MULT = M.hc_mult
MIX_HC = M.mix_hc
HC_DIM = M.hc_dim
O_LORA = M.o_lora_rank
O_GROUPS = M.o_groups
O_GROUP_IN = H * HEAD_DIM // O_GROUPS
ORI_BLOCK_NUM = KV_ORI_BLOCK_NUM
ORI_MAX_BLOCKS = (MAX_SEQ_LEN + BLOCK_SIZE - 1) // BLOCK_SIZE
MAIN_IN = DSPARK_DRAFT_LAYERS * D

WIN = M.sliding_window

# tiling
MAIN_PROJ_T_TILE = 128    # cube M-tile; matmul rows must be a multiple of 16
MAIN_PROJ_N_TILE = 128    # 32 output blocks over D
MAIN_PROJ_K_TILE = 512    # 24 reduction steps over MAIN_IN
NORM_PAD_T_TILE = 8

# Per-ring heap for three draft layers plus their MoE communication graph.
_DSPARK_RING_HEAP = (4 * 1024 * 1024 * 1024,) * 4



# main_proj (BF16) over the three target-layer hidden states, then RMSNorm.
@pl.jit.inline
def dspark_proj(
    main_hidden: pl.Tensor[[MAIN_PROJ_T_DYN, MAIN_IN], pl.BF16],
    main_proj_w: pl.Tensor[[D, MAIN_IN], pl.BF16],
    main_norm_w: pl.Tensor[[D], pl.BF16],
    main_x: pl.Tensor[[MAIN_PROJ_T_DYN, D], pl.BF16],
):
    t_dim = pl.tensor.dim(main_hidden, 0)
    t_matmul = ((t_dim + MAIN_PROJ_T_TILE - 1) // MAIN_PROJ_T_TILE) * MAIN_PROJ_T_TILE

    projected = pl.create_tensor([t_dim, D], dtype=pl.BF16)
    for proj_idx in pl.spmd(
        (t_matmul // MAIN_PROJ_T_TILE) * (D // MAIN_PROJ_N_TILE),
        name_hint="dspark_main_proj", allow_early_resolve=True,
    ):
        t0 = (proj_idx // (D // MAIN_PROJ_N_TILE)) * MAIN_PROJ_T_TILE
        n0 = (proj_idx % (D // MAIN_PROJ_N_TILE)) * MAIN_PROJ_N_TILE
        proj_rows = pl.min(MAIN_PROJ_T_TILE, t_dim - t0)
        hidden_k0 = pl.slice(main_hidden, [MAIN_PROJ_T_TILE, MAIN_PROJ_K_TILE], [t0, 0], valid_shape=[proj_rows, MAIN_PROJ_K_TILE])
        weight_k0 = main_proj_w[n0 : n0 + MAIN_PROJ_N_TILE, 0:MAIN_PROJ_K_TILE]
        proj_acc = pl.matmul(hidden_k0, weight_k0, b_trans=True, out_dtype=pl.FP32)
        for k0 in pl.pipeline(MAIN_PROJ_K_TILE, MAIN_IN, MAIN_PROJ_K_TILE, stage=2):
            hidden_k = pl.slice(main_hidden, [MAIN_PROJ_T_TILE, MAIN_PROJ_K_TILE], [t0, k0], valid_shape=[proj_rows, MAIN_PROJ_K_TILE])
            weight_k = main_proj_w[n0 : n0 + MAIN_PROJ_N_TILE, k0 : k0 + MAIN_PROJ_K_TILE]
            proj_acc = pl.matmul_acc(proj_acc, hidden_k, weight_k, b_trans=True)
        proj_bf16 = pl.cast(proj_acc, target_type=pl.BF16, mode="rint")
        proj_valid = pl.set_validshape(proj_bf16, proj_rows, MAIN_PROJ_N_TILE)
        projected[t0 : t0 + MAIN_PROJ_T_TILE, n0 : n0 + MAIN_PROJ_N_TILE] = proj_valid

    rms_norm(projected, main_norm_w, main_x)
    return main_x

@pl.jit.inline
def prepare_dspark_inputs(
    target_hidden: pl.Tensor[[PREPARE_T_MAIN_DYN, MAIN_IN], pl.BF16],
    main_proj_weight: pl.Tensor[[D, MAIN_IN], pl.BF16],
    main_norm_weight: pl.Tensor[[D], pl.BF16],
    num_sampled: pl.Tensor[[PREPARE_B_DYN], pl.INT32],
    last_sampled: pl.Tensor[[PREPARE_B_DYN], pl.INT64],
    next_prefill_tokens: pl.Tensor[[PREPARE_B_DYN], pl.INT64],
    embedding_weight: pl.Tensor[[VOCAB, D], pl.BF16],
    main_x: pl.Tensor[[PREPARE_T_MAIN_DYN, D], pl.BF16],
    query_token_ids: pl.Tensor[[DSPARK_MOE_TOKENS], pl.INT64],
    query_hc_flat: pl.Tensor[[DSPARK_MOE_TOKENS, HC_MULT * D], pl.FP32],
):
    dspark_proj(target_hidden, main_proj_weight, main_norm_weight, main_x)

    batch = pl.tensor.dim(num_sampled, 0)
    active_tokens = batch * DSPARK_QUERY_WIDTH
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="dspark_query_ids"):
        for token in pl.range(DSPARK_MOE_TOKENS):
            token_id = pl.cast(0, pl.INT64)
            if token < active_tokens:
                request = token // DSPARK_QUERY_WIDTH
                query_offset = token % DSPARK_QUERY_WIDTH
                token_id = pl.cast(DSPARK_NOISE_TOKEN_ID, pl.INT64)
                if query_offset == 0:
                    token_id = pl.read(next_prefill_tokens, [request])
                    if pl.read(num_sampled, [request]) > 0:
                        token_id = pl.read(last_sampled, [request])
            pl.write(query_token_ids, [token], token_id)

    lookup_hidden = pl.create_tensor([DSPARK_MOE_TOKENS, D], dtype=pl.BF16)
    query_hc = pl.reshape(query_hc_flat, [DSPARK_MOE_TOKENS, HC_MULT, D])
    lookup_embedding(query_token_ids, embedding_weight, lookup_hidden, query_hc)
    return main_x, query_token_ids, query_hc_flat

@pl.jit.inline
def build_dspark_metadata(
    anchor_positions: pl.Tensor[[METADATA_B_DYN], pl.INT32],
    block_tables: pl.Tensor[[DSPARK_DRAFT_LAYERS, METADATA_B_DYN, ORI_MAX_BLOCKS], pl.INT32],
    swa_indices: pl.Tensor[[DSPARK_DRAFT_LAYERS, DSPARK_MAX_BATCH, DSPARK_SWA_INDEX_WIDTH], pl.INT32],
    swa_lens: pl.Tensor[[DSPARK_DRAFT_LAYERS, DSPARK_MAX_BATCH], pl.INT32],
    query_positions: pl.Tensor[[DSPARK_QUERY_TOKENS], pl.INT32],
):
    batch = pl.tensor.dim(anchor_positions, 0)
    active_tokens = batch * DSPARK_QUERY_WIDTH
    for metadata_core in pl.spmd(1, name_hint="dspark_query_metadata"):
        for token in pl.range(metadata_core, DSPARK_QUERY_TOKENS):
            pl.write(query_positions, [token], pl.cast(0, pl.INT32))
            if token < active_tokens:
                request = token // DSPARK_QUERY_WIDTH
                query_offset = token % DSPARK_QUERY_WIDTH
                anchor_position = pl.read(anchor_positions, [request])
                query_position = anchor_position + 1 + query_offset
                pl.write(query_positions, [token], pl.cast(query_position, pl.INT32))

        for lens_request in pl.range(metadata_core, DSPARK_MAX_BATCH):
            lens_visible_len = pl.cast(0, pl.INT32)
            if lens_request < batch:
                lens_anchor_position = pl.read(anchor_positions, [lens_request])
                lens_prefix_len = lens_anchor_position + 1
                lens_start_position = pl.cast(pl.max(lens_prefix_len - WIN, 0), pl.INT32)
                lens_visible_len = pl.cast(lens_prefix_len + DSPARK_QUERY_WIDTH - lens_start_position, pl.INT32)
            for lens_layer in pl.range(DSPARK_DRAFT_LAYERS):
                pl.write(swa_lens, [lens_layer, lens_request], lens_visible_len)

    for request in pl.spmd(DSPARK_MAX_BATCH, name_hint="dspark_visible_metadata"):
        start_position = pl.cast(0, pl.INT32)
        visible_len = pl.cast(0, pl.INT32)
        if request < batch:
            anchor_position = pl.read(anchor_positions, [request])
            prefix_len = anchor_position + 1
            start_position = pl.cast(pl.max(prefix_len - WIN, 0), pl.INT32)
            visible_len = pl.cast(prefix_len + DSPARK_QUERY_WIDTH - start_position, pl.INT32)
        for layer in pl.range(DSPARK_DRAFT_LAYERS):
            for visible_offset in pl.range(DSPARK_SWA_INDEX_WIDTH):
                visible_slot = pl.cast(-1, pl.INT32)
                if visible_offset < visible_len:
                    visible_position = start_position + visible_offset
                    logical_block = visible_position // BLOCK_SIZE
                    block_offset = visible_position % BLOCK_SIZE
                    physical_block = pl.read(block_tables, [layer, request, pl.cast(logical_block, pl.INDEX)])
                    visible_slot = pl.cast(physical_block * BLOCK_SIZE + block_offset, pl.INT32)
                pl.write(swa_indices, [layer, request, visible_offset], visible_slot)
    return (swa_indices, swa_lens, query_positions)


@pl.jit.inline(auto_scope=False)
def draft_layer(
    query_hc: pl.Tensor[[T, HC_MULT, D], pl.FP32],
    draft_layer_index: pl.Scalar[pl.INT32],
    hc_attn_fn: pl.Tensor[[DSPARK_DRAFT_LAYERS * MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[DSPARK_DRAFT_LAYERS * 3], pl.FP32],
    hc_attn_base: pl.Tensor[[DSPARK_DRAFT_LAYERS * MIX_HC], pl.FP32],
    attn_norm_w: pl.Tensor[[DSPARK_DRAFT_LAYERS * D], pl.BF16],
    wq_a: pl.Tensor[[DSPARK_DRAFT_LAYERS, D, Q_LORA], pl.BF16, pl.NZ],
    wq_b: pl.Tensor[[DSPARK_DRAFT_LAYERS, Q_LORA, H * HEAD_DIM], pl.INT8, pl.NZ],
    wq_b_scale: pl.Tensor[[DSPARK_DRAFT_LAYERS * H * HEAD_DIM], pl.FP32],
    wkv: pl.Tensor[[DSPARK_DRAFT_LAYERS * D, HEAD_DIM], pl.BF16],
    gamma_cq: pl.Tensor[[DSPARK_DRAFT_LAYERS * Q_LORA], pl.BF16],
    gamma_ckv: pl.Tensor[[DSPARK_DRAFT_LAYERS * HEAD_DIM], pl.BF16],
    query_freqs_cos: pl.Tensor[[T_QUERY, ROPE_DIM], pl.BF16],
    query_freqs_sin: pl.Tensor[[T_QUERY, ROPE_DIM], pl.BF16],
    query_group_freqs_cos: pl.Tensor[[DSPARK_CP_SIZE * T_QUERY, ROPE_DIM], pl.BF16],
    query_group_freqs_sin: pl.Tensor[[DSPARK_CP_SIZE * T_QUERY, ROPE_DIM], pl.BF16],
    query_positions: pl.Tensor[[T_QUERY], pl.INT32],
    query_group_positions: pl.Tensor[[DSPARK_CP_SIZE * T_QUERY], pl.INT32],
    kv_cache: pl.Tensor[[KV_ORI_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    query_group_slot_mapping: pl.Tensor[[DSPARK_CP_SIZE * T_QUERY], pl.INT64],
    swa_indices: pl.Tensor[[DSPARK_MAX_BATCH, DSPARK_SWA_INDEX_WIDTH], pl.INT32],
    swa_lens: pl.Tensor[[DSPARK_MAX_BATCH], pl.INT32],
    attn_sink: pl.Tensor[[DSPARK_DRAFT_LAYERS * H], pl.FP32],
    wo_a: pl.Tensor[[DSPARK_DRAFT_LAYERS * LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16, pl.NZ],
    wo_b: pl.Tensor[[DSPARK_DRAFT_LAYERS * LOCAL_O_GROUPS, D, O_LORA], pl.INT8, pl.NZ],
    wo_b_scale: pl.Tensor[[DSPARK_DRAFT_LAYERS * D], pl.FP32],
    hc_ffn_fn: pl.Tensor[[DSPARK_DRAFT_LAYERS * MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[DSPARK_DRAFT_LAYERS * 3], pl.FP32],
    hc_ffn_base: pl.Tensor[[DSPARK_DRAFT_LAYERS * MIX_HC], pl.FP32],
    ffn_norm_w: pl.Tensor[[DSPARK_DRAFT_LAYERS * D], pl.BF16],
    gate_w: pl.Tensor[[DSPARK_DRAFT_LAYERS * N_EXPERTS_GLOBAL, D], pl.FP32],
    gate_bias: pl.Tensor[[DSPARK_DRAFT_LAYERS * N_EXPERTS_GLOBAL], pl.FP32],
    tid2eid: pl.Tensor[[DSPARK_DRAFT_LAYERS * VOCAB, TOPK], pl.INT32],
    query_token_ids: pl.Tensor[[T], pl.INT64],
    routed_w1: pl.Tensor[[DSPARK_DRAFT_LAYERS * N_LOCAL, MOE_INTER, D], pl.INT8, pl.NZ],
    routed_w1_scale: pl.Tensor[[DSPARK_DRAFT_LAYERS * N_LOCAL, MOE_INTER], pl.FP32],
    routed_w3: pl.Tensor[[DSPARK_DRAFT_LAYERS * N_LOCAL, MOE_INTER, D], pl.INT8, pl.NZ],
    routed_w3_scale: pl.Tensor[[DSPARK_DRAFT_LAYERS * N_LOCAL, MOE_INTER], pl.FP32],
    routed_w2: pl.Tensor[[DSPARK_DRAFT_LAYERS * N_LOCAL, D, MOE_INTER], pl.INT8, pl.NZ],
    routed_w2_scale: pl.Tensor[[DSPARK_DRAFT_LAYERS * N_LOCAL, D], pl.FP32],
    shared_w1: pl.Tensor[[DSPARK_DRAFT_LAYERS, MOE_INTER, D], pl.INT8, pl.NZ],
    shared_w1_scale: pl.Tensor[[DSPARK_DRAFT_LAYERS * MOE_INTER], pl.FP32],
    shared_w3: pl.Tensor[[DSPARK_DRAFT_LAYERS, MOE_INTER, D], pl.INT8, pl.NZ],
    shared_w3_scale: pl.Tensor[[DSPARK_DRAFT_LAYERS * MOE_INTER], pl.FP32],
    shared_w2: pl.Tensor[[DSPARK_DRAFT_LAYERS, D, MOE_INTER], pl.INT8, pl.NZ],
    shared_w2_scale: pl.Tensor[[DSPARK_DRAFT_LAYERS * D], pl.FP32],
    output_hc: pl.Tensor[[T, HC_MULT, D], pl.FP32],
    hidden_gather_window: pld.DistributedTensor[[PREFILL_GROUP_CAP, D], pl.BF16],
    hidden_gather_signal: pld.DistributedTensor[[DSPARK_CP_SIZE, 1], pl.INT32],
    attention_window: pld.DistributedTensor[[ATTENTION_WINDOW_ROWS, O_GROUP_IN], pl.BF16],
    attention_signal: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    o_window: pld.DistributedTensor[[O_WINDOW_ROWS, D], pl.BF16],
    o_signal: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    group_base: pl.Scalar[pl.INT32],
    dsa_cp_rank: pl.Scalar[pl.INT32],
    recv_meta: pld.DistributedTensor[[N_RANKS, META_SLOTS], pl.INT32],
    recv_x: pld.DistributedTensor[[N_LOCAL * RECV_MAX, D], pl.INT8],
    recv_aux: pld.DistributedTensor[[N_LOCAL * RECV_MAX, AUX_PAD], pl.FP32],
    recv_route: pld.DistributedTensor[[N_LOCAL * RECV_MAX, IDX_PAD], pl.INT32],
    arrived: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    data_arrived: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    routed_y_buf: pld.DistributedTensor[[N_ROUTES, D], pl.BF16],
    combine_arrived: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    layer_id: pl.Scalar[pl.INT32],
    active_tokens: pl.Scalar[pl.INT32],
    my_rank: pl.Scalar[pl.INT32],
    moe_epoch: pl.Scalar[pl.INT32],
    moe_tokens: pl.Scalar[pl.INT32],
    QUERY_REQUESTS: pl.constexpr = DSPARK_MAX_BATCH,
    BOOTSTRAP_QUERIES: pl.constexpr = False,
):
    layer_hc_attn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32] = pl.slice(hc_attn_fn, [MIX_HC, HC_DIM], [draft_layer_index * MIX_HC, 0])
    layer_hc_attn_scale: pl.Tensor[[3], pl.FP32] = pl.slice(hc_attn_scale, [3], [draft_layer_index * 3])
    layer_hc_attn_base: pl.Tensor[[MIX_HC], pl.FP32] = pl.slice(hc_attn_base, [MIX_HC], [draft_layer_index * MIX_HC])
    layer_attn_norm_w: pl.Tensor[[D], pl.BF16] = pl.slice(attn_norm_w, [D], [draft_layer_index * D])
    layer_wq_a: pl.Tensor[[D, Q_LORA], pl.BF16, pl.NZ] = wq_a[draft_layer_index]
    layer_wq_b: pl.Tensor[[Q_LORA, H * HEAD_DIM], pl.INT8, pl.NZ] = wq_b[draft_layer_index]
    layer_wq_b_scale: pl.Tensor[[H * HEAD_DIM], pl.FP32] = pl.slice(wq_b_scale, [H * HEAD_DIM], [draft_layer_index * H * HEAD_DIM])
    layer_wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16] = pl.slice(wkv, [D, HEAD_DIM], [draft_layer_index * D, 0])
    layer_gamma_cq: pl.Tensor[[Q_LORA], pl.BF16] = pl.slice(gamma_cq, [Q_LORA], [draft_layer_index * Q_LORA])
    layer_gamma_ckv: pl.Tensor[[HEAD_DIM], pl.BF16] = pl.slice(gamma_ckv, [HEAD_DIM], [draft_layer_index * HEAD_DIM])
    layer_attn_sink: pl.Tensor[[H], pl.FP32] = pl.slice(attn_sink, [H], [draft_layer_index * H])
    layer_wo_a: pl.Tensor[[LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16] = pl.slice(wo_a, [LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], [draft_layer_index * LOCAL_O_GROUPS, 0, 0])
    layer_wo_b: pl.Tensor[[LOCAL_O_GROUPS, D, O_LORA], pl.INT8] = pl.slice(wo_b, [LOCAL_O_GROUPS, D, O_LORA], [draft_layer_index * LOCAL_O_GROUPS, 0, 0])
    layer_wo_b_scale: pl.Tensor[[D], pl.FP32] = pl.slice(wo_b_scale, [D], [draft_layer_index * D])
    layer_hc_ffn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32] = pl.slice(hc_ffn_fn, [MIX_HC, HC_DIM], [draft_layer_index * MIX_HC, 0])
    layer_hc_ffn_scale: pl.Tensor[[3], pl.FP32] = pl.slice(hc_ffn_scale, [3], [draft_layer_index * 3])
    layer_hc_ffn_base: pl.Tensor[[MIX_HC], pl.FP32] = pl.slice(hc_ffn_base, [MIX_HC], [draft_layer_index * MIX_HC])
    layer_ffn_norm_w: pl.Tensor[[D], pl.BF16] = pl.slice(ffn_norm_w, [D], [draft_layer_index * D])
    layer_gate_w: pl.Tensor[[N_EXPERTS_GLOBAL, D], pl.FP32] = pl.slice(gate_w, [N_EXPERTS_GLOBAL, D], [draft_layer_index * N_EXPERTS_GLOBAL, 0])
    layer_gate_bias: pl.Tensor[[N_EXPERTS_GLOBAL], pl.FP32] = pl.slice(gate_bias, [N_EXPERTS_GLOBAL], [draft_layer_index * N_EXPERTS_GLOBAL])
    layer_tid2eid: pl.Tensor[[VOCAB, TOPK], pl.INT32] = pl.slice(tid2eid, [VOCAB, TOPK], [draft_layer_index * VOCAB, 0])
    layer_routed_w1: pl.Tensor[[N_LOCAL, MOE_INTER, D], pl.INT8, pl.NZ] = pl.slice(routed_w1, [N_LOCAL, MOE_INTER, D], [draft_layer_index * N_LOCAL, 0, 0])
    layer_routed_w1_scale: pl.Tensor[[N_LOCAL, MOE_INTER], pl.FP32] = pl.slice(routed_w1_scale, [N_LOCAL, MOE_INTER], [draft_layer_index * N_LOCAL, 0])
    layer_routed_w3: pl.Tensor[[N_LOCAL, MOE_INTER, D], pl.INT8, pl.NZ] = pl.slice(routed_w3, [N_LOCAL, MOE_INTER, D], [draft_layer_index * N_LOCAL, 0, 0])
    layer_routed_w3_scale: pl.Tensor[[N_LOCAL, MOE_INTER], pl.FP32] = pl.slice(routed_w3_scale, [N_LOCAL, MOE_INTER], [draft_layer_index * N_LOCAL, 0])
    layer_routed_w2: pl.Tensor[[N_LOCAL, D, MOE_INTER], pl.INT8, pl.NZ] = pl.slice(routed_w2, [N_LOCAL, D, MOE_INTER], [draft_layer_index * N_LOCAL, 0, 0])
    layer_routed_w2_scale: pl.Tensor[[N_LOCAL, D], pl.FP32] = pl.slice(routed_w2_scale, [N_LOCAL, D], [draft_layer_index * N_LOCAL, 0])
    layer_shared_w1: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ] = shared_w1[draft_layer_index]
    layer_shared_w1_scale: pl.Tensor[[MOE_INTER], pl.FP32] = pl.slice(shared_w1_scale, [MOE_INTER], [draft_layer_index * MOE_INTER])
    layer_shared_w3: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ] = shared_w3[draft_layer_index]
    layer_shared_w3_scale: pl.Tensor[[MOE_INTER], pl.FP32] = pl.slice(shared_w3_scale, [MOE_INTER], [draft_layer_index * MOE_INTER])
    layer_shared_w2: pl.Tensor[[D, MOE_INTER], pl.INT8, pl.NZ] = shared_w2[draft_layer_index]
    layer_shared_w2_scale: pl.Tensor[[D], pl.FP32] = pl.slice(shared_w2_scale, [D], [draft_layer_index * D])

    post = pl.create_tensor([T, HC_MULT], dtype=pl.FP32)
    combine = pl.create_tensor([T, HC_MULT * HC_MULT], dtype=pl.FP32)
    query_rows = QUERY_REQUESTS * DSPARK_QUERY_WIDTH
    query_group = pl.create_tensor([DSPARK_CP_SIZE * T_QUERY, D], dtype=pl.BF16)
    if DSPARK_CP_SIZE == 1:
        query_normed = pl.slice(query_group, [T_QUERY, D], [0, 0])
    else:
        query_normed = pl.create_tensor([T_QUERY, D], dtype=pl.BF16)
    query_prefix = pl.slice(query_hc, [query_rows, HC_MULT, D], [0, 0, 0])
    post_prefix = pl.slice(post, [query_rows, HC_MULT], [0, 0])
    combine_prefix = pl.slice(combine, [query_rows, HC_MULT * HC_MULT], [0, 0])
    normed_prefix = pl.slice(query_normed, [query_rows, D], [0, 0])
    hc_pre_norm(
        query_prefix, layer_hc_attn_fn, layer_hc_attn_scale, layer_hc_attn_base,
        layer_attn_norm_w, post_prefix, combine_prefix, normed_prefix, False,
    )
    if DSPARK_CP_SIZE == 1:
        if QUERY_REQUESTS < DSPARK_MAX_BATCH:
            norm_pad_blocks = (T_QUERY - query_rows + NORM_PAD_T_TILE - 1) // NORM_PAD_T_TILE
            norm_pad_workers = pl.min(norm_pad_blocks, pl.system.available_aiv_count())
            for pad_worker in pl.spmd(norm_pad_workers, name_hint="dspark_query_norm_pad"):
                for pad_block in pl.range(pad_worker, norm_pad_blocks, pl.tile.get_block_num()):
                    norm_pad_begin = query_rows + pad_block * NORM_PAD_T_TILE
                    norm_pad_rows = pl.min(NORM_PAD_T_TILE, T_QUERY - norm_pad_begin)
                    norm_zero = pl.full([NORM_PAD_T_TILE, D], dtype=pl.BF16, value=0.0)
                    norm_tail = pl.set_validshape(norm_zero, norm_pad_rows, D)
                    query_normed[norm_pad_begin:norm_pad_begin + NORM_PAD_T_TILE, :] = norm_tail
    elif BOOTSTRAP_QUERIES:
        compact_query_rows = query_normed[0:active_tokens, :]
        compact_query_group = pl.create_tensor([DSPARK_CP_SIZE * active_tokens, D], dtype=pl.BF16)
        with pl.scope():
            _gathered_compact_query, hidden_gather_signal = prefill_cp_token_allgather_step(
                compact_query_rows, compact_query_group,
                hidden_gather_window, hidden_gather_signal, group_base, dsa_cp_rank,
            )
        query_group_rows = DSPARK_CP_SIZE * T_QUERY
        query_expand_workers = pl.min(query_group_rows, pl.system.available_aiv_count())
        for expand_worker in pl.spmd(query_expand_workers, name_hint="dspark_query_gather_expand"):
            for expand_row in pl.range(expand_worker, query_group_rows, pl.tile.get_block_num()):
                expand_owner = expand_row // T_QUERY
                expand_token = expand_row % T_QUERY
                expand_value = pl.full([1, D], dtype=pl.BF16, value=0.0)
                if expand_token < active_tokens:
                    compact_row = expand_owner * active_tokens + expand_token
                    expand_value = compact_query_group[compact_row:compact_row + 1, :]
                query_group[expand_row:expand_row + 1, :] = expand_value
    else:
        with pl.scope():
            _gathered_query, hidden_gather_signal = prefill_cp_token_allgather_step(
                query_normed, query_group,
                hidden_gather_window, hidden_gather_signal, group_base, dsa_cp_rank,
            )
    o_packed_heads = pl.create_tensor([O_GROUPS * LOCAL_T_PAD * (H // O_GROUPS), HEAD_DIM], dtype=pl.BF16)
    _kv, _packed, heads_ready = dspark_attention(
        query_normed,
        query_group,
        layer_wq_a, layer_wq_b, layer_wq_b_scale, layer_wkv, layer_gamma_cq, layer_gamma_ckv,
        query_freqs_cos, query_freqs_sin,
        query_group_freqs_cos, query_group_freqs_sin,
        query_positions, query_group_positions,
        kv_cache, query_group_slot_mapping, swa_indices, swa_lens,
        layer_attn_sink, o_packed_heads, active_tokens, QUERY_REQUESTS,
    )
    attention_grouped = pl.reshape(o_packed_heads, [O_GROUPS * LOCAL_T_PAD, O_GROUP_IN])
    attention_hc = pl.create_tensor([T, HC_MULT, D], dtype=pl.FP32)
    if TP_SIZE == 1:
        # The packed groups already belong to this rank. Only the active prefix
        # participates in projection; MoE also consumes the padded HC slab.
        rows = pl.cast(active_tokens, pl.INDEX)
        active_hc = pl.slice(attention_hc, [rows, HC_MULT, D], [0, 0, 0])
        active_residual = pl.slice(query_hc, [rows, HC_MULT, D], [0, 0, 0])
        active_post = pl.slice(post, [rows, HC_MULT], [0, 0])
        active_combine = pl.slice(combine, [rows, HC_MULT * HC_MULT], [0, 0])
        decode_o_proj_tp1_hc(
            attention_grouped, layer_wo_a, layer_wo_b, layer_wo_b_scale,
            active_residual, active_post, active_combine, active_hc, heads_ready,
        )
        if rows < T:
            tail_hc = pl.reshape(attention_hc, [T, HC_MULT * D])
            for lane in pl.spmd(HC_MULT * 8, name_hint="dspark_hc_clear_tail"):
                col = lane * (D // 8)
                zero = pl.full([1, D // 8], dtype=pl.FP32, value=0.0)
                for row in pl.range(rows, T):
                    tail_hc[row : row + 1, col : col + D // 8] = zero
    else:
        attention_local_flat = pl.create_tensor([ATTENTION_WINDOW_ROWS, O_GROUP_IN], dtype=pl.BF16)
        # DSA-CP and O projection use the same TP group, including a singleton.
        tp_rank = pl.cast(dsa_cp_rank, pl.INT32)
        with pl.spmd(
            ATTENTION_PUBLISH_WORKERS,
            name_hint="dspark_o_group_publish",
        ) as attention_publish_tid:
            worker = pl.tile.get_block_idx()
            for global_group in pl.range(worker, O_GROUPS, ATTENTION_PUBLISH_WORKERS):
                destination_rank = global_group // LOCAL_O_GROUPS
                local_group = global_group - destination_rank * LOCAL_O_GROUPS
                source_row = global_group * LOCAL_T_PAD
                target_row = local_group * GROUP_T_PAD + tp_rank * active_tokens
                pld.tensor.put(
                    dst=attention_window,
                    peer=group_base + destination_rank,
                    src=attention_grouped,
                    dst_offsets=[target_row, 0],
                    src_offsets=[source_row, 0],
                    shape=[active_tokens, O_GROUP_IN],
                    chunk_rows=COMM_ROW_TILE,
                    chunk_cols=O_GROUP_IN,
                )

            for destination_rank in pl.range(TP_SIZE):
                if destination_rank != tp_rank:
                    pld.system.notify(
                        target=attention_signal,
                        peer=group_base + destination_rank,
                        offsets=[tp_rank, 0],
                        value=1,
                        op=pld.NotifyOp.AtomicAdd,
                    )

        attention_local_flat, _attention_signal = o_group_a2a(
            attention_local_flat,
            attention_window,
            attention_signal,
            group_base,
            tp_rank,
            active_tokens,
            attention_publish_tid,
            ATTENTION_PUBLISH_WORKERS,
        )
        attention_local_groups = pl.reshape(attention_local_flat, [LOCAL_O_GROUPS, GROUP_T_PAD, O_GROUP_IN])
        o_local = pl.create_tensor([LOCAL_T_PAD, D], dtype=pl.BF16)
        o_local, _o_signal = o_proj_reduce_scatter(
            attention_local_groups,
            layer_wo_a,
            layer_wo_b,
            layer_wo_b_scale,
            active_tokens,
            o_local,
            o_window,
            o_signal,
            group_base,
            tp_rank,
        )

        padded_attention = pl.create_tensor([T, D], dtype=pl.BF16)
        for pad_token in pl.spmd(T, name_hint="dspark_attention_pad"):
            output_tile = pl.full([1, D], dtype=pl.BF16, value=0.0)
            if pad_token < active_tokens:
                output_tile = o_local[pad_token : pad_token + 1, 0:D]
            padded_attention[pad_token : pad_token + 1, 0:D] = output_tile

        hc_post_prefill(padded_attention, query_hc, post, combine, attention_hc, active_tokens)

    comm_epoch = pl.array.create(1, pl.TASK_ID)
    # The drafter keeps identity routing. The compiler also type-checks the
    # target's statistics and lookup branches before folding them away.
    unused_mapping = pl.create_tensor([EPLB_BANK_ROWS, N_RANKS], dtype=pl.INT32)
    unused_replicas = pl.create_tensor([EPLB_BANK_ROWS], dtype=pl.INT32)
    unused_rows = pl.create_tensor([MOE_TOKENS], dtype=pl.INT32)
    unused_load = pl.create_tensor([EPLB_LAYERS, META_SLOTS], dtype=pl.INT32)
    unused_control = pl.create_tensor([2], dtype=pl.INT32)
    moe(
        attention_hc,
        layer_hc_ffn_fn, layer_hc_ffn_scale, layer_hc_ffn_base,
        layer_ffn_norm_w, layer_gate_w, layer_gate_bias, layer_tid2eid, query_token_ids,
        layer_routed_w1, layer_routed_w1_scale, layer_routed_w3, layer_routed_w3_scale, layer_routed_w2, layer_routed_w2_scale,
        layer_shared_w1, layer_shared_w1_scale, layer_shared_w3, layer_shared_w3_scale, layer_shared_w2, layer_shared_w2_scale,
        output_hc,
        recv_meta, recv_x, recv_aux, recv_route,
        arrived, data_arrived, routed_y_buf, combine_arrived,
        unused_mapping, unused_replicas, unused_rows, unused_load, unused_control,
        layer_id, moe_tokens, my_rank, moe_epoch,
        pl.const(-1, pl.INT32),
        comm_epoch, pl.const(N_RANKS * MOE_TOKENS, pl.INT32),
    )
    return output_hc, hidden_gather_signal

def _dspark_drafter(
    target_hidden: pl.Tensor[[T_MAIN_DYN, MAIN_IN], pl.BF16],
    main_proj_weight: pl.Tensor[[D, MAIN_IN], pl.BF16],
    main_norm_weight: pl.Tensor[[D], pl.BF16],
    num_sampled: pl.Tensor[[B_DYN], pl.INT32],
    last_sampled: pl.Tensor[[B_DYN], pl.INT64],
    next_prefill_tokens: pl.Tensor[[B_DYN], pl.INT64],
    embedding_weight: pl.Tensor[[VOCAB, D], pl.BF16],
    context_group_position_ids: pl.Tensor[[CP_CONTEXT_T_DYN], pl.INT32],
    context_group_slot_mapping: pl.Tensor[[DSPARK_DRAFT_LAYERS, CP_CONTEXT_T_DYN], pl.INT64],
    anchor_positions: pl.Tensor[[B_DYN], pl.INT32],
    block_tables: pl.Tensor[[DSPARK_DRAFT_LAYERS, B_DYN, ORI_MAX_BLOCKS], pl.INT32, ],
    query_group_position_ids: pl.Tensor[[DSPARK_CP_SIZE * T_QUERY], pl.INT32],
    query_group_slot_mapping: pl.Tensor[[DSPARK_DRAFT_LAYERS, DSPARK_CP_SIZE * T_QUERY], pl.INT64],
    context_group_freqs_cos: pl.Tensor[[CP_CONTEXT_T_DYN, ROPE_DIM], pl.BF16],
    context_group_freqs_sin: pl.Tensor[[CP_CONTEXT_T_DYN, ROPE_DIM], pl.BF16],
    query_freqs_cos: pl.Tensor[[T_QUERY, ROPE_DIM], pl.BF16],
    query_freqs_sin: pl.Tensor[[T_QUERY, ROPE_DIM], pl.BF16],
    query_group_freqs_cos: pl.Tensor[[DSPARK_CP_SIZE * T_QUERY, ROPE_DIM], pl.BF16],
    query_group_freqs_sin: pl.Tensor[[DSPARK_CP_SIZE * T_QUERY, ROPE_DIM], pl.BF16],
    hc_attn_fn: pl.Tensor[[DSPARK_DRAFT_LAYERS * MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[DSPARK_DRAFT_LAYERS * 3], pl.FP32],
    hc_attn_base: pl.Tensor[[DSPARK_DRAFT_LAYERS * MIX_HC], pl.FP32],
    attn_norm_w: pl.Tensor[[DSPARK_DRAFT_LAYERS * D], pl.BF16],
    wq_a: pl.Tensor[[DSPARK_DRAFT_LAYERS, D, Q_LORA], pl.BF16, pl.NZ],
    wq_b: pl.Tensor[[DSPARK_DRAFT_LAYERS, Q_LORA, H * HEAD_DIM], pl.INT8, pl.NZ],
    wq_b_scale: pl.Tensor[[DSPARK_DRAFT_LAYERS * H * HEAD_DIM], pl.FP32],
    wkv: pl.Tensor[[DSPARK_DRAFT_LAYERS * D, HEAD_DIM], pl.BF16],
    gamma_cq: pl.Tensor[[DSPARK_DRAFT_LAYERS * Q_LORA], pl.BF16],
    gamma_ckv: pl.Tensor[[DSPARK_DRAFT_LAYERS * HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[DSPARK_DRAFT_LAYERS * H], pl.FP32],
    wo_a: pl.Tensor[[DSPARK_DRAFT_LAYERS * LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16, pl.NZ],
    wo_b: pl.Tensor[[DSPARK_DRAFT_LAYERS * LOCAL_O_GROUPS, D, O_LORA], pl.INT8, pl.NZ],
    wo_b_scale: pl.Tensor[[DSPARK_DRAFT_LAYERS * D], pl.FP32],
    hc_ffn_fn: pl.Tensor[[DSPARK_DRAFT_LAYERS * MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[DSPARK_DRAFT_LAYERS * 3], pl.FP32],
    hc_ffn_base: pl.Tensor[[DSPARK_DRAFT_LAYERS * MIX_HC], pl.FP32],
    ffn_norm_w: pl.Tensor[[DSPARK_DRAFT_LAYERS * D], pl.BF16],
    gate_w: pl.Tensor[[DSPARK_DRAFT_LAYERS * N_EXPERTS_GLOBAL, D], pl.FP32],
    gate_bias: pl.Tensor[[DSPARK_DRAFT_LAYERS * N_EXPERTS_GLOBAL], pl.FP32],
    tid2eid: pl.Tensor[[DSPARK_DRAFT_LAYERS * VOCAB, TOPK], pl.INT32],
    routed_w1: pl.Tensor[[DSPARK_DRAFT_LAYERS * N_LOCAL, MOE_INTER, D], pl.INT8, pl.NZ],
    routed_w1_scale: pl.Tensor[[DSPARK_DRAFT_LAYERS * N_LOCAL, MOE_INTER], pl.FP32],
    routed_w3: pl.Tensor[[DSPARK_DRAFT_LAYERS * N_LOCAL, MOE_INTER, D], pl.INT8, pl.NZ],
    routed_w3_scale: pl.Tensor[[DSPARK_DRAFT_LAYERS * N_LOCAL, MOE_INTER], pl.FP32],
    routed_w2: pl.Tensor[[DSPARK_DRAFT_LAYERS * N_LOCAL, D, MOE_INTER], pl.INT8, pl.NZ],
    routed_w2_scale: pl.Tensor[[DSPARK_DRAFT_LAYERS * N_LOCAL, D], pl.FP32],
    shared_w1: pl.Tensor[[DSPARK_DRAFT_LAYERS, MOE_INTER, D], pl.INT8, pl.NZ],
    shared_w1_scale: pl.Tensor[[DSPARK_DRAFT_LAYERS * MOE_INTER], pl.FP32],
    shared_w3: pl.Tensor[[DSPARK_DRAFT_LAYERS, MOE_INTER, D], pl.INT8, pl.NZ],
    shared_w3_scale: pl.Tensor[[DSPARK_DRAFT_LAYERS * MOE_INTER], pl.FP32],
    shared_w2: pl.Tensor[[DSPARK_DRAFT_LAYERS, D, MOE_INTER], pl.INT8, pl.NZ],
    shared_w2_scale: pl.Tensor[[DSPARK_DRAFT_LAYERS * D], pl.FP32],
    hc_head_fn: pl.Tensor[[HC_MULT, HC_DIM], pl.FP32],
    hc_head_scale: pl.Tensor[[1], pl.FP32],
    hc_head_base: pl.Tensor[[HC_MULT], pl.FP32],
    hidden_gather_window: pld.DistributedTensor[[PREFILL_GROUP_CAP, D], pl.BF16],
    hidden_gather_signal: pld.DistributedTensor[[DSPARK_CP_SIZE, 1], pl.INT32],
    attention_window: pld.DistributedTensor[[ATTENTION_WINDOW_ROWS, O_GROUP_IN], pl.BF16],
    attention_signal: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    o_window: pld.DistributedTensor[[O_WINDOW_ROWS, D], pl.BF16],
    o_signal: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    recv_meta: pld.DistributedTensor[[N_RANKS, META_SLOTS], pl.INT32],
    recv_x: pld.DistributedTensor[[N_LOCAL * RECV_MAX, D], pl.INT8],
    recv_aux: pld.DistributedTensor[[N_LOCAL * RECV_MAX, AUX_PAD], pl.FP32],
    recv_route: pld.DistributedTensor[[N_LOCAL * RECV_MAX, IDX_PAD], pl.INT32],
    arrived: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    data_arrived: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    routed_y_buf: pld.DistributedTensor[[N_ROUTES, D], pl.BF16],
    combine_arrived: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    kv_caches: pl.InOut[pl.Tensor[[DSPARK_DRAFT_LAYERS, ORI_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16]],
    initial_hidden: pl.Out[pl.Tensor[[T, HC_MULT, D], pl.FP32]],
    intermediate_hidden: pl.Out[pl.Tensor[[DSPARK_DRAFT_LAYERS, T, HC_MULT, D], pl.FP32]],
    head_hidden: pl.Out[pl.Tensor[[B_DYN, DSPARK_QUERY_WIDTH, D], pl.BF16]],
    group_base: pl.Scalar[pl.INT32],
    dsa_cp_rank: pl.Scalar[pl.INT32],
    my_rank: pl.Scalar[pl.INT32],
    QUERY_REQUESTS: pl.constexpr = DSPARK_MAX_BATCH,
    BOOTSTRAP_QUERIES: pl.constexpr = False,
    FENCE_FOR_MARKOV: pl.constexpr = False,
) -> None:
    """Run one local-query shard of the DSA-CP drafter.

    Every rank in the four-rank group must provide the same number of local
    ``target_hidden`` rows. Group position and slot metadata must contain exactly
    four times that row count in rank-major order; padded rows use slot ``-1``.
    The context and group-query RoPE rows use the same rank-major order as their
    position metadata; local-query RoPE rows follow the local query order.
    Physical slots use one group-global block namespace replicated on all ranks.
    For bootstrap, TP peers exchange their request eligibility before sizing
    the context, query and output collectives. Matching masks use the shared
    active prefix. Differing masks use the full batch stride while each rank
    keeps its own slot masks and MoE token count.
    The group row count must not exceed ``PREFILL_GROUP_CAP`` (8192). The runtime
    does not validate relationships between dynamic tensor axes, so the
    dispatching host must reject inputs that violate this contract.
    """
    target_hidden.bind_dynamic(0, T_MAIN_DYN)
    context_group_position_ids.bind_dynamic(0, CP_CONTEXT_T_DYN)
    context_group_slot_mapping.bind_dynamic(1, CP_CONTEXT_T_DYN)
    context_group_freqs_cos.bind_dynamic(0, CP_CONTEXT_T_DYN)
    context_group_freqs_sin.bind_dynamic(0, CP_CONTEXT_T_DYN)
    num_sampled.bind_dynamic(0, B_DYN)
    last_sampled.bind_dynamic(0, B_DYN)
    next_prefill_tokens.bind_dynamic(0, B_DYN)
    anchor_positions.bind_dynamic(0, B_DYN)
    block_tables.bind_dynamic(1, B_DYN)
    head_hidden.bind_dynamic(0, B_DYN)
    batch = pl.tensor.dim(num_sampled, 0)
    target_tokens = pl.tensor.dim(target_hidden, 0)
    active_tokens = pl.cast(batch * DSPARK_QUERY_WIDTH, pl.INT32)
    moe_tokens = active_tokens
    if BOOTSTRAP_QUERIES:
        bootstrap_slot_rows = pl.tensor.dim(query_group_slot_mapping, 1)
        bootstrap_owner_rows = bootstrap_slot_rows // DSPARK_CP_SIZE
        # HBG schedules every rank at the batch capacity. Device-resident slot
        # metadata masks the local routing prefix below, including empty ranks.
        if HBG_PROGRAM_CONTEXT_LIMIT == 0:
            active_tokens = pl.cast(DSPARK_QUERY_WIDTH, pl.INT32)
            if NATIVE_SINGLE_REQUEST_HBG:
                moe_tokens = pl.cast(0, pl.INT32)
                if my_rank == NATIVE_OWNER_RANK:
                    moe_tokens = active_tokens
            else:
                for attention_request in pl.range(batch):
                    uniform_query = attention_request * DSPARK_QUERY_WIDTH
                    if uniform_query < bootstrap_owner_rows:
                        if pl.read(query_group_slot_mapping, [0, uniform_query]) >= 0:
                            active_tokens = pl.cast((attention_request + 1) * DSPARK_QUERY_WIDTH, pl.INT32)
                moe_tokens = pl.cast(0, pl.INT32)
                for request in pl.range(batch):
                    local_query = request * DSPARK_QUERY_WIDTH
                    group_query = dsa_cp_rank * bootstrap_owner_rows + local_query
                    if local_query < bootstrap_owner_rows:
                        if pl.read(query_group_slot_mapping, [0, group_query]) >= 0:
                            moe_tokens = pl.cast((request + 1) * DSPARK_QUERY_WIDTH, pl.INT32)

        if DSPARK_CP_SIZE > 1:
            local_eligibility = pl.create_tensor([1, D], dtype=pl.BF16)
            group_eligibility = pl.create_tensor([DSPARK_CP_SIZE, D], dtype=pl.BF16)
            with pl.at(level=pl.Level.CORE_GROUP, name_hint="dspark_bootstrap_eligibility"):
                eligibility_flags = pl.full([1, D // 2], dtype=pl.INT32, value=0)
                for request in pl.range(batch):
                    first_query = request * DSPARK_QUERY_WIDTH
                    if first_query < bootstrap_owner_rows:
                        if pl.read(query_group_slot_mapping, [0, first_query]) >= 0:
                            pl.write(eligibility_flags, [0, request], pl.cast(1, pl.INT32))
                local_eligibility[0:1, :] = pl.reinterpret_view(eligibility_flags, pl.BF16)

            with pl.scope():
                group_eligibility, hidden_gather_signal = prefill_cp_token_allgather_step(
                    local_eligibility, group_eligibility,
                    hidden_gather_window, hidden_gather_signal, group_base, dsa_cp_rank,
                )
            agreed_width = pl.create_tensor([1], dtype=pl.INT32)
            with pl.at(level=pl.Level.CORE_GROUP, name_hint="dspark_bootstrap_agree_width"):
                eligibility_by_peer = pl.reinterpret_view(group_eligibility, pl.INT32)
                width = active_tokens
                request_count = pl.cast(batch, pl.INDEX)
                full_width = pl.cast(batch * DSPARK_QUERY_WIDTH, pl.INT32)
                # Even equal-length prefixes can disagree on an interior request.
                for entry in pl.range((DSPARK_CP_SIZE - 1) * request_count):
                    peer = entry // request_count + 1
                    request = entry % request_count
                    first_eligible = pl.read(eligibility_by_peer, [0, request])
                    peer_eligible = pl.read(eligibility_by_peer, [peer, request])
                    if first_eligible != peer_eligible:
                        width = full_width
                pl.write(agreed_width, [0], width)
            if not NATIVE_SINGLE_REQUEST_HBG and HBG_PROGRAM_CONTEXT_LIMIT == 0:
                active_tokens = pl.read(agreed_width, [0])

    kv_cache_0 = kv_caches[0]
    kv_cache_1 = kv_caches[1]
    kv_cache_2 = kv_caches[2]
    wkv_0 = pl.slice(wkv, [D, HEAD_DIM], [0, 0])
    wkv_1 = pl.slice(wkv, [D, HEAD_DIM], [D, 0])
    wkv_2 = pl.slice(wkv, [D, HEAD_DIM], [2 * D, 0])
    gamma_ckv_0 = pl.slice(gamma_ckv, [HEAD_DIM], [0])
    gamma_ckv_1 = pl.slice(gamma_ckv, [HEAD_DIM], [HEAD_DIM])
    gamma_ckv_2 = pl.slice(gamma_ckv, [HEAD_DIM], [2 * HEAD_DIM])
    query_token_ids = pl.create_tensor([T], dtype=pl.INT64)
    expert_token_ids = query_token_ids
    if BOOTSTRAP_QUERIES and HBG_PROGRAM_CONTEXT_LIMIT > 0:
        expert_token_ids = pl.create_tensor([T], dtype=pl.INT64)
    hidden_0_flat = pl.reshape(initial_hidden, [T, HC_MULT * D])
    target_tokens_padded = (target_tokens + MAIN_PROJ_T_TILE - 1) // MAIN_PROJ_T_TILE * MAIN_PROJ_T_TILE
    projected = pl.create_tensor([target_tokens, D], dtype=pl.BF16)
    main_x = pl.create_tensor([target_tokens, D], dtype=pl.BF16)
    for proj_idx in pl.spmd(target_tokens_padded // MAIN_PROJ_T_TILE * (D // MAIN_PROJ_N_TILE), name_hint='dspark_main_proj', allow_early_resolve=True):
        token_begin = proj_idx // (D // MAIN_PROJ_N_TILE) * MAIN_PROJ_T_TILE
        hidden_begin = proj_idx % (D // MAIN_PROJ_N_TILE) * MAIN_PROJ_N_TILE
        projection_rows = pl.min(MAIN_PROJ_T_TILE, target_tokens - token_begin)
        hidden_k0 = pl.slice(target_hidden, [MAIN_PROJ_T_TILE, MAIN_PROJ_K_TILE], [token_begin, 0], valid_shape=[projection_rows, MAIN_PROJ_K_TILE])
        weight_k0 = main_proj_weight[hidden_begin:hidden_begin + MAIN_PROJ_N_TILE, 0:MAIN_PROJ_K_TILE]
        projection = pl.matmul(hidden_k0, weight_k0, b_trans=True, out_dtype=pl.FP32)
        for reduce_begin in pl.pipeline(MAIN_PROJ_K_TILE, MAIN_IN, MAIN_PROJ_K_TILE, stage=2):
            hidden_k = pl.slice(target_hidden, [MAIN_PROJ_T_TILE, MAIN_PROJ_K_TILE], [token_begin, reduce_begin], valid_shape=[projection_rows, MAIN_PROJ_K_TILE])
            weight_k = main_proj_weight[hidden_begin:hidden_begin + MAIN_PROJ_N_TILE, reduce_begin:reduce_begin + MAIN_PROJ_K_TILE]
            projection = pl.matmul_acc(projection, hidden_k, weight_k, b_trans=True)
        projection_bf16 = pl.cast(projection, target_type=pl.BF16, mode='rint')
        projection_valid = pl.set_validshape(projection_bf16, projection_rows, MAIN_PROJ_N_TILE)
        projected[token_begin:token_begin + MAIN_PROJ_T_TILE, hidden_begin:hidden_begin + MAIN_PROJ_N_TILE] = projection_valid
    rms_norm(projected, main_norm_weight, main_x)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint='dspark_query_ids'):
        local_route_width = active_tokens
        if BOOTSTRAP_QUERIES and HBG_PROGRAM_CONTEXT_LIMIT > 0:
            local_route_width = pl.cast(0, pl.INT32)
            owner_rows = pl.tensor.dim(query_group_slot_mapping, 1) // DSPARK_CP_SIZE
            for request_row in pl.range(batch):
                local_query = request_row * DSPARK_QUERY_WIDTH
                if local_query < owner_rows:
                    group_query = dsa_cp_rank * owner_rows + local_query
                    if pl.read(query_group_slot_mapping, [0, group_query]) >= 0:
                        local_route_width = pl.cast(local_query + DSPARK_QUERY_WIDTH, pl.INT32)
        for token in pl.range(DSPARK_MOE_TOKENS):
            token_id = pl.cast(0, pl.INT64)
            if token < active_tokens:
                request = token // DSPARK_QUERY_WIDTH
                query_offset = token % DSPARK_QUERY_WIDTH
                token_id = pl.cast(DSPARK_NOISE_TOKEN_ID, pl.INT64)
                if query_offset == 0:
                    token_id = pl.read(next_prefill_tokens, [request])
                    if pl.read(num_sampled, [request]) > 0:
                        token_id = pl.read(last_sampled, [request])
            pl.write(query_token_ids, [token], token_id)
            if BOOTSTRAP_QUERIES and HBG_PROGRAM_CONTEXT_LIMIT > 0:
                route_id = token_id
                if token >= local_route_width:
                    route_id = pl.cast(-1, pl.INT64)
                pl.write(expert_token_ids, [token], route_id)
    lookup_hidden = pl.create_tensor([DSPARK_MOE_TOKENS, D], dtype=pl.BF16)
    query_hc = pl.reshape(hidden_0_flat, [DSPARK_MOE_TOKENS, HC_MULT, D])
    lookup_embedding(query_token_ids, embedding_weight, lookup_hidden, query_hc)
    group_context_tokens = pl.tensor.dim(context_group_position_ids, 0)
    group_main_x = pl.create_tensor([group_context_tokens, D], dtype=pl.BF16)
    if DSPARK_CP_SIZE == 1:
        group_main_x = pl.reshape(main_x, [group_context_tokens, D])
    elif BOOTSTRAP_QUERIES:
        context_request_rows = target_tokens // batch
        context_prefix_rows = context_request_rows * (active_tokens // DSPARK_QUERY_WIDTH)
        context_main_prefix = main_x[0:context_prefix_rows, :]
        compact_context_group = pl.create_tensor([DSPARK_CP_SIZE * context_prefix_rows, D], dtype=pl.BF16)
        with pl.scope():
            _gathered_compact_context, hidden_gather_signal = prefill_cp_token_allgather_step(
                context_main_prefix, compact_context_group,
                hidden_gather_window, hidden_gather_signal, group_base, dsa_cp_rank,
            )
        context_expand_workers = pl.min(group_context_tokens, pl.system.available_aiv_count())
        for context_expand_worker in pl.spmd(context_expand_workers, name_hint="dspark_context_gather_expand"):
            for context_expand_row in pl.range(context_expand_worker, group_context_tokens, pl.tile.get_block_num()):
                context_expand_owner = context_expand_row // target_tokens
                context_expand_token = context_expand_row % target_tokens
                context_expand_value = pl.full([1, D], dtype=pl.BF16, value=0.0)
                if context_expand_token < context_prefix_rows:
                    context_compact_row = context_expand_owner * context_prefix_rows + context_expand_token
                    context_expand_value = compact_context_group[context_compact_row:context_compact_row + 1, :]
                group_main_x[context_expand_row:context_expand_row + 1, :] = context_expand_value
    else:
        _gathered_context, hidden_gather_signal = prefill_cp_token_allgather_step(
            main_x, group_main_x,
            hidden_gather_window, hidden_gather_signal, group_base, dsa_cp_rank,
        )
    dspark_context_kv(
        group_main_x, wkv_0, gamma_ckv_0,
        context_group_freqs_cos, context_group_freqs_sin,
        context_group_position_ids, context_group_slot_mapping, pl.const(0, pl.INT32), kv_cache_0,
    )
    dspark_context_kv(
        group_main_x, wkv_1, gamma_ckv_1,
        context_group_freqs_cos, context_group_freqs_sin,
        context_group_position_ids, context_group_slot_mapping, pl.const(1, pl.INT32), kv_cache_1,
    )
    dspark_context_kv(
        group_main_x, wkv_2, gamma_ckv_2,
        context_group_freqs_cos, context_group_freqs_sin,
        context_group_position_ids, context_group_slot_mapping, pl.const(2, pl.INT32), kv_cache_2,
    )

    swa_indices = pl.create_tensor([DSPARK_DRAFT_LAYERS, DSPARK_MAX_BATCH, DSPARK_SWA_INDEX_WIDTH], dtype=pl.INT32)
    swa_lens = pl.create_tensor([DSPARK_DRAFT_LAYERS, DSPARK_MAX_BATCH], dtype=pl.INT32)
    query_positions = pl.create_tensor([T_QUERY], dtype=pl.INT32)
    (
        swa_indices,
        swa_lens,
        query_positions,
    ) = build_dspark_metadata(anchor_positions, block_tables, swa_indices, swa_lens, query_positions)
    swa_indices_0 = swa_indices[0]
    swa_indices_1 = swa_indices[1]
    swa_indices_2 = swa_indices[2]
    swa_lens_0 = swa_lens[0]
    swa_lens_1 = swa_lens[1]
    swa_lens_2 = swa_lens[2]
    hidden_1 = intermediate_hidden[0]
    hidden_1, hidden_gather_signal = draft_layer(
        initial_hidden, pl.const(0, pl.INT32),
        hc_attn_fn, hc_attn_scale, hc_attn_base,
        attn_norm_w, wq_a, wq_b, wq_b_scale, wkv, gamma_cq, gamma_ckv,
        query_freqs_cos, query_freqs_sin,
        query_group_freqs_cos, query_group_freqs_sin,
        query_positions, query_group_position_ids,
        kv_cache_0, query_group_slot_mapping[0], swa_indices_0, swa_lens_0,
        attn_sink, wo_a, wo_b, wo_b_scale,
        hc_ffn_fn, hc_ffn_scale, hc_ffn_base, ffn_norm_w,
        gate_w, gate_bias, tid2eid, expert_token_ids,
        routed_w1, routed_w1_scale, routed_w3, routed_w3_scale,
        routed_w2, routed_w2_scale,
        shared_w1, shared_w1_scale, shared_w3, shared_w3_scale,
        shared_w2, shared_w2_scale,
        hidden_1, hidden_gather_window, hidden_gather_signal,
        attention_window, attention_signal, o_window, o_signal, group_base, dsa_cp_rank,
        recv_meta, recv_x, recv_aux, recv_route, arrived, data_arrived, routed_y_buf, combine_arrived,
        pl.const(40, pl.INT32), active_tokens, my_rank, pl.const(1, pl.INT32), moe_tokens, QUERY_REQUESTS, BOOTSTRAP_QUERIES,
    )

    hidden_2 = intermediate_hidden[1]
    hidden_2, hidden_gather_signal = draft_layer(
        hidden_1, pl.const(1, pl.INT32),
        hc_attn_fn, hc_attn_scale, hc_attn_base,
        attn_norm_w, wq_a, wq_b, wq_b_scale, wkv, gamma_cq, gamma_ckv,
        query_freqs_cos, query_freqs_sin,
        query_group_freqs_cos, query_group_freqs_sin,
        query_positions, query_group_position_ids,
        kv_cache_1, query_group_slot_mapping[1], swa_indices_1, swa_lens_1,
        attn_sink, wo_a, wo_b, wo_b_scale,
        hc_ffn_fn, hc_ffn_scale, hc_ffn_base, ffn_norm_w,
        gate_w, gate_bias, tid2eid, expert_token_ids,
        routed_w1, routed_w1_scale, routed_w3, routed_w3_scale,
        routed_w2, routed_w2_scale,
        shared_w1, shared_w1_scale, shared_w3, shared_w3_scale,
        shared_w2, shared_w2_scale,
        hidden_2, hidden_gather_window, hidden_gather_signal,
        attention_window, attention_signal, o_window, o_signal, group_base, dsa_cp_rank,
        recv_meta, recv_x, recv_aux, recv_route, arrived, data_arrived, routed_y_buf, combine_arrived,
        pl.const(41, pl.INT32), active_tokens, my_rank, pl.const(2, pl.INT32), moe_tokens, QUERY_REQUESTS, BOOTSTRAP_QUERIES,
    )

    hidden_3 = intermediate_hidden[2]
    hidden_3, hidden_gather_signal = draft_layer(
        hidden_2, pl.const(2, pl.INT32),
        hc_attn_fn, hc_attn_scale, hc_attn_base,
        attn_norm_w, wq_a, wq_b, wq_b_scale, wkv, gamma_cq, gamma_ckv,
        query_freqs_cos, query_freqs_sin,
        query_group_freqs_cos, query_group_freqs_sin,
        query_positions, query_group_position_ids,
        kv_cache_2, query_group_slot_mapping[2], swa_indices_2, swa_lens_2,
        attn_sink, wo_a, wo_b, wo_b_scale,
        hc_ffn_fn, hc_ffn_scale, hc_ffn_base, ffn_norm_w,
        gate_w, gate_bias, tid2eid, expert_token_ids,
        routed_w1, routed_w1_scale, routed_w3, routed_w3_scale,
        routed_w2, routed_w2_scale,
        shared_w1, shared_w1_scale, shared_w3, shared_w3_scale,
        shared_w2, shared_w2_scale,
        hidden_3, hidden_gather_window, hidden_gather_signal,
        attention_window, attention_signal, o_window, o_signal, group_base, dsa_cp_rank,
        recv_meta, recv_x, recv_aux, recv_route, arrived, data_arrived, routed_y_buf, combine_arrived,
        pl.const(42, pl.INT32), active_tokens, my_rank, pl.const(3, pl.INT32), moe_tokens, QUERY_REQUESTS, BOOTSTRAP_QUERIES,
    )
    clear_moe_signals(hidden_3, arrived, data_arrived, combine_arrived)

    head_rows = QUERY_REQUESTS * DSPARK_QUERY_PAD
    head_input = hidden_3[0:head_rows, :, :]
    padded_head_hidden = pl.create_tensor([head_rows, D], dtype=pl.BF16)
    hc_head(head_input, hc_head_fn, hc_head_scale, hc_head_base, padded_head_hidden)
    head_hidden_flat = pl.reshape(head_hidden, [batch * DSPARK_QUERY_WIDTH, D])
    with pl.spmd(batch * DSPARK_QUERY_WIDTH, name_hint="dspark_head_unpad") as head_hidden_ready_tid:
        token = pl.tile.get_block_idx()
        head_hidden_flat[token : token + 1, :] = padded_head_hidden[
            token : token + 1,
            :,
        ]
    if FENCE_FOR_MARKOV:
        with pl.spmd(batch * DSPARK_QUERY_WIDTH, name_hint="dspark_drafter_markov_bridge", deps=[head_hidden_ready_tid]):
            token = pl.tile.get_block_idx()
            head_hidden_flat[token : token + 1, :] = head_hidden_flat[token : token + 1, :]


# One implementation behind the inline stage and the schedulable L2.
dspark_drafter = pl.jit.inline(auto_scope=False)(_dspark_drafter)
l2_dspark_drafter = pl.jit(auto_scope=False)(_dspark_drafter)


@pl.jit.host
def l3_dspark_drafter(
    target_hidden: pl.Array[N_RANKS, pl.Tensor[[T_MAIN_DYN, MAIN_IN], pl.BF16]],
    main_proj_weight: pl.Array[N_RANKS, pl.Tensor[[D, MAIN_IN], pl.BF16]],
    main_norm_weight: pl.Array[N_RANKS, pl.Tensor[[D], pl.BF16]],
    num_sampled: pl.Array[N_RANKS, pl.Tensor[[B_DYN], pl.INT32]],
    last_sampled: pl.Array[N_RANKS, pl.Tensor[[B_DYN], pl.INT64]],
    next_prefill_tokens: pl.Array[N_RANKS, pl.Tensor[[B_DYN], pl.INT64]],
    embedding_weight: pl.Array[N_RANKS, pl.Tensor[[VOCAB, D], pl.BF16]],
    context_group_position_ids: pl.Array[N_RANKS, pl.Tensor[[CP_CONTEXT_T_DYN], pl.INT32]],
    context_group_slot_mapping: pl.Array[N_RANKS, pl.Tensor[[DSPARK_DRAFT_LAYERS, CP_CONTEXT_T_DYN], pl.INT64]],
    anchor_positions: pl.Array[N_RANKS, pl.Tensor[[B_DYN], pl.INT32]],
    block_tables: pl.Array[N_RANKS, pl.Tensor[[DSPARK_DRAFT_LAYERS, B_DYN, ORI_MAX_BLOCKS], pl.INT32]],
    query_group_position_ids: pl.Array[N_RANKS, pl.Tensor[[DSPARK_CP_SIZE * T_QUERY], pl.INT32]],
    query_group_slot_mapping: pl.Array[N_RANKS, pl.Tensor[[DSPARK_DRAFT_LAYERS, DSPARK_CP_SIZE * T_QUERY], pl.INT64]],
    context_group_freqs_cos: pl.Array[N_RANKS, pl.Tensor[[CP_CONTEXT_T_DYN, ROPE_DIM], pl.BF16]],
    context_group_freqs_sin: pl.Array[N_RANKS, pl.Tensor[[CP_CONTEXT_T_DYN, ROPE_DIM], pl.BF16]],
    query_freqs_cos: pl.Array[N_RANKS, pl.Tensor[[T_QUERY, ROPE_DIM], pl.BF16]],
    query_freqs_sin: pl.Array[N_RANKS, pl.Tensor[[T_QUERY, ROPE_DIM], pl.BF16]],
    query_group_freqs_cos: pl.Array[N_RANKS, pl.Tensor[[DSPARK_CP_SIZE * T_QUERY, ROPE_DIM], pl.BF16]],
    query_group_freqs_sin: pl.Array[N_RANKS, pl.Tensor[[DSPARK_CP_SIZE * T_QUERY, ROPE_DIM], pl.BF16]],
    hc_attn_fn: pl.Array[N_RANKS, pl.Tensor[[DSPARK_DRAFT_LAYERS * MIX_HC, HC_DIM], pl.FP32]],
    hc_attn_scale: pl.Array[N_RANKS, pl.Tensor[[DSPARK_DRAFT_LAYERS * 3], pl.FP32]],
    hc_attn_base: pl.Array[N_RANKS, pl.Tensor[[DSPARK_DRAFT_LAYERS * MIX_HC], pl.FP32]],
    attn_norm_w: pl.Array[N_RANKS, pl.Tensor[[DSPARK_DRAFT_LAYERS * D], pl.BF16]],
    wq_a: pl.Array[N_RANKS, pl.Tensor[[DSPARK_DRAFT_LAYERS, D, Q_LORA], pl.BF16]],
    wq_b: pl.Array[N_RANKS, pl.Tensor[[DSPARK_DRAFT_LAYERS, Q_LORA, H * HEAD_DIM], pl.INT8]],
    wq_b_scale: pl.Array[N_RANKS, pl.Tensor[[DSPARK_DRAFT_LAYERS * H * HEAD_DIM], pl.FP32]],
    wkv: pl.Array[N_RANKS, pl.Tensor[[DSPARK_DRAFT_LAYERS * D, HEAD_DIM], pl.BF16]],
    gamma_cq: pl.Array[N_RANKS, pl.Tensor[[DSPARK_DRAFT_LAYERS * Q_LORA], pl.BF16]],
    gamma_ckv: pl.Array[N_RANKS, pl.Tensor[[DSPARK_DRAFT_LAYERS * HEAD_DIM], pl.BF16]],
    attn_sink: pl.Array[N_RANKS, pl.Tensor[[DSPARK_DRAFT_LAYERS * H], pl.FP32]],
    wo_a: pl.Array[N_RANKS, pl.Tensor[[DSPARK_DRAFT_LAYERS * LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16]],
    wo_b: pl.Array[N_RANKS, pl.Tensor[[DSPARK_DRAFT_LAYERS * LOCAL_O_GROUPS, D, O_LORA], pl.INT8]],
    wo_b_scale: pl.Array[N_RANKS, pl.Tensor[[DSPARK_DRAFT_LAYERS * D], pl.FP32]],
    hc_ffn_fn: pl.Array[N_RANKS, pl.Tensor[[DSPARK_DRAFT_LAYERS * MIX_HC, HC_DIM], pl.FP32]],
    hc_ffn_scale: pl.Array[N_RANKS, pl.Tensor[[DSPARK_DRAFT_LAYERS * 3], pl.FP32]],
    hc_ffn_base: pl.Array[N_RANKS, pl.Tensor[[DSPARK_DRAFT_LAYERS * MIX_HC], pl.FP32]],
    ffn_norm_w: pl.Array[N_RANKS, pl.Tensor[[DSPARK_DRAFT_LAYERS * D], pl.BF16]],
    gate_w: pl.Array[N_RANKS, pl.Tensor[[DSPARK_DRAFT_LAYERS * N_EXPERTS_GLOBAL, D], pl.FP32]],
    gate_bias: pl.Array[N_RANKS, pl.Tensor[[DSPARK_DRAFT_LAYERS * N_EXPERTS_GLOBAL], pl.FP32]],
    tid2eid: pl.Array[N_RANKS, pl.Tensor[[DSPARK_DRAFT_LAYERS * VOCAB, TOPK], pl.INT32]],
    routed_w1: pl.Array[N_RANKS, pl.Tensor[[DSPARK_DRAFT_LAYERS * N_LOCAL, MOE_INTER, D], pl.INT8]],
    routed_w1_scale: pl.Array[N_RANKS, pl.Tensor[[DSPARK_DRAFT_LAYERS * N_LOCAL, MOE_INTER], pl.FP32]],
    routed_w3: pl.Array[N_RANKS, pl.Tensor[[DSPARK_DRAFT_LAYERS * N_LOCAL, MOE_INTER, D], pl.INT8]],
    routed_w3_scale: pl.Array[N_RANKS, pl.Tensor[[DSPARK_DRAFT_LAYERS * N_LOCAL, MOE_INTER], pl.FP32]],
    routed_w2: pl.Array[N_RANKS, pl.Tensor[[DSPARK_DRAFT_LAYERS * N_LOCAL, D, MOE_INTER], pl.INT8]],
    routed_w2_scale: pl.Array[N_RANKS, pl.Tensor[[DSPARK_DRAFT_LAYERS * N_LOCAL, D], pl.FP32]],
    shared_w1: pl.Array[N_RANKS, pl.Tensor[[DSPARK_DRAFT_LAYERS, MOE_INTER, D], pl.INT8]],
    shared_w1_scale: pl.Array[N_RANKS, pl.Tensor[[DSPARK_DRAFT_LAYERS * MOE_INTER], pl.FP32]],
    shared_w3: pl.Array[N_RANKS, pl.Tensor[[DSPARK_DRAFT_LAYERS, MOE_INTER, D], pl.INT8]],
    shared_w3_scale: pl.Array[N_RANKS, pl.Tensor[[DSPARK_DRAFT_LAYERS * MOE_INTER], pl.FP32]],
    shared_w2: pl.Array[N_RANKS, pl.Tensor[[DSPARK_DRAFT_LAYERS, D, MOE_INTER], pl.INT8]],
    shared_w2_scale: pl.Array[N_RANKS, pl.Tensor[[DSPARK_DRAFT_LAYERS * D], pl.FP32]],
    hc_head_fn: pl.Array[N_RANKS, pl.Tensor[[HC_MULT, HC_DIM], pl.FP32]],
    hc_head_scale: pl.Array[N_RANKS, pl.Tensor[[1], pl.FP32]],
    hc_head_base: pl.Array[N_RANKS, pl.Tensor[[HC_MULT], pl.FP32]],
    kv_caches: pl.InOut[pl.Array[N_RANKS, pl.Tensor[[DSPARK_DRAFT_LAYERS, ORI_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16]]],
    initial_hidden: pl.Out[pl.Array[N_RANKS, pl.Tensor[[DSPARK_MAX_BATCH * DSPARK_QUERY_PAD, HC_MULT, D], pl.FP32]]],
    intermediate_hidden: pl.Out[pl.Array[N_RANKS, pl.Tensor[[DSPARK_DRAFT_LAYERS, DSPARK_MAX_BATCH * DSPARK_QUERY_PAD, HC_MULT, D], pl.FP32]]],
    head_hidden: pl.Out[pl.Array[N_RANKS, pl.Tensor[[B_DYN, DSPARK_QUERY_WIDTH, D], pl.BF16]]],
) -> None:

    hidden_gather_window_buf = pld.alloc_window_buffer([PREFILL_GROUP_CAP, D], dtype=pl.BF16)
    hidden_gather_signal_buf = pld.alloc_window_buffer([DSPARK_CP_SIZE, 1], dtype=pl.INT32)
    attention_window_buf = pld.alloc_window_buffer([ATTENTION_WINDOW_ROWS, O_GROUP_IN], dtype=pl.BF16)
    attention_signal_buf = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    o_window_buf = pld.alloc_window_buffer([O_WINDOW_ROWS, D], dtype=pl.BF16)
    o_signal_buf = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    recv_meta_buf = pld.alloc_window_buffer([N_RANKS, META_SLOTS], dtype=pl.INT32)
    recv_x_buf = pld.alloc_window_buffer([N_LOCAL * RECV_MAX, D], dtype=pl.INT8)
    recv_aux_buf = pld.alloc_window_buffer([N_LOCAL * RECV_MAX, AUX_PAD], dtype=pl.FP32)
    recv_route_buf = pld.alloc_window_buffer([N_LOCAL * RECV_MAX, IDX_PAD], dtype=pl.INT32)
    arrived_buf = pld.alloc_window_buffer([N_RANKS, 1], dtype=pl.INT32)
    data_arrived_buf = pld.alloc_window_buffer([N_RANKS, 1], dtype=pl.INT32)
    routed_y_buf_buf = pld.alloc_window_buffer([N_ROUTES, D], dtype=pl.BF16)
    combine_arrived_buf = pld.alloc_window_buffer([N_RANKS, 1], dtype=pl.INT32)

    for rank in pl.range(pld.world_size()):
        hidden_gather_window = pld.window(hidden_gather_window_buf, [PREFILL_GROUP_CAP, D], dtype=pl.BF16)
        hidden_gather_signal = pld.window(hidden_gather_signal_buf, [DSPARK_CP_SIZE, 1], dtype=pl.INT32)
        attention_window = pld.window(attention_window_buf, [ATTENTION_WINDOW_ROWS, O_GROUP_IN], dtype=pl.BF16)
        attention_signal = pld.window(attention_signal_buf, [TP_SIZE, 1], dtype=pl.INT32)
        o_window = pld.window(o_window_buf, [O_WINDOW_ROWS, D], dtype=pl.BF16)
        o_signal = pld.window(o_signal_buf, [TP_SIZE, 1], dtype=pl.INT32)
        recv_meta = pld.window(recv_meta_buf, [N_RANKS, META_SLOTS], dtype=pl.INT32)
        recv_x = pld.window(recv_x_buf, [N_LOCAL * RECV_MAX, D], dtype=pl.INT8)
        recv_aux = pld.window(recv_aux_buf, [N_LOCAL * RECV_MAX, AUX_PAD], dtype=pl.FP32)
        recv_route = pld.window(recv_route_buf, [N_LOCAL * RECV_MAX, IDX_PAD], dtype=pl.INT32)
        arrived = pld.window(arrived_buf, [N_RANKS, 1], dtype=pl.INT32)
        data_arrived = pld.window(data_arrived_buf, [N_RANKS, 1], dtype=pl.INT32)
        routed_y_buf = pld.window(routed_y_buf_buf, [N_ROUTES, D], dtype=pl.BF16)
        combine_arrived = pld.window(combine_arrived_buf, [N_RANKS, 1], dtype=pl.INT32)
        l2_dspark_drafter(
            target_hidden[rank], main_proj_weight[rank], main_norm_weight[rank],
            num_sampled[rank], last_sampled[rank], next_prefill_tokens[rank],
            embedding_weight[rank],
            context_group_position_ids[rank], context_group_slot_mapping[rank],
            anchor_positions[rank], block_tables[rank],
            query_group_position_ids[rank], query_group_slot_mapping[rank],
            context_group_freqs_cos[rank], context_group_freqs_sin[rank],
            query_freqs_cos[rank], query_freqs_sin[rank],
            query_group_freqs_cos[rank], query_group_freqs_sin[rank],
            hc_attn_fn[rank], hc_attn_scale[rank], hc_attn_base[rank], attn_norm_w[rank],
            wq_a[rank], wq_b[rank], wq_b_scale[rank], wkv[rank], gamma_cq[rank], gamma_ckv[rank],
            attn_sink[rank], wo_a[rank], wo_b[rank], wo_b_scale[rank],
            hc_ffn_fn[rank], hc_ffn_scale[rank], hc_ffn_base[rank], ffn_norm_w[rank],
            gate_w[rank], gate_bias[rank], tid2eid[rank],
            routed_w1[rank], routed_w1_scale[rank], routed_w3[rank], routed_w3_scale[rank],
            routed_w2[rank], routed_w2_scale[rank],
            shared_w1[rank], shared_w1_scale[rank], shared_w3[rank], shared_w3_scale[rank],
            shared_w2[rank], shared_w2_scale[rank],
            hc_head_fn[rank], hc_head_scale[rank], hc_head_base[rank],
            hidden_gather_window, hidden_gather_signal,
            attention_window, attention_signal, o_window, o_signal,
            recv_meta, recv_x, recv_aux, recv_route, arrived, data_arrived, routed_y_buf, combine_arrived,
            kv_caches[rank],
            initial_hidden[rank],
            intermediate_hidden[rank], head_hidden[rank],
            rank // DSPARK_CP_SIZE * DSPARK_CP_SIZE, rank % DSPARK_CP_SIZE,
            rank, DSPARK_MAX_BATCH, False, FENCE_FOR_MARKOV=False,
            device=rank,
        )


def _anchor_position_set(batch):
    import torch

    cases = torch.tensor(
        [
            1,
            BLOCK_SIZE - 1,
            M.sliding_window - 1,
            M.sliding_window + BLOCK_SIZE,
            2 * BLOCK_SIZE - 1,
            4 * BLOCK_SIZE + 3,
            8 * BLOCK_SIZE - 1,
            MAX_SEQ_LEN - DSPARK_QUERY_WIDTH - 1,
        ],
        dtype=torch.int32,
    )
    repeats = (batch + cases.numel() - 1) // cases.numel()
    return cases.repeat(repeats)[:batch].contiguous()


def _block_tables(batch):
    import torch

    logical = torch.arange(ORI_MAX_BLOCKS, dtype=torch.int32)
    tables = torch.empty(N_RANKS, DSPARK_DRAFT_LAYERS, batch, ORI_MAX_BLOCKS, dtype=torch.int32)
    blocks_per_request = ORI_BLOCK_NUM // (DSPARK_CP_SIZE * batch)
    required_blocks = (WIN + DSPARK_QUERY_WIDTH + BLOCK_SIZE - 1) // BLOCK_SIZE
    if blocks_per_request < required_blocks:
        raise ValueError("DSpark fixture KV cache cannot assign a sliding-window ring to every CP request")
    for rank in range(N_RANKS):
        cp_rank = rank % DSPARK_CP_SIZE
        for layer in range(DSPARK_DRAFT_LAYERS):
            for request in range(batch):
                group_request = cp_rank * batch + request
                request_base = group_request * blocks_per_request
                ring_offset = layer * 7
                request_block = (logical + ring_offset) % blocks_per_request
                tables[rank, layer, request] = request_base + request_block
    return tables


def _context_slots(
    tables,
    positions,
    request_ids,
    *,
    valid_mask=None,
    first_cached_positions=None,
):
    import torch

    slots = torch.full((N_RANKS, DSPARK_DRAFT_LAYERS, positions.shape[1]), -1, dtype=torch.int64)
    for rank in range(N_RANKS):
        for layer in range(DSPARK_DRAFT_LAYERS):
            for token in range(positions.shape[1]):
                request = int(request_ids[token])
                if valid_mask is not None and not bool(valid_mask[token]):
                    continue
                position = int(positions[rank, token])
                if (
                    first_cached_positions is not None
                    and position < int(first_cached_positions[request])
                ):
                    continue
                physical_block = int(tables[rank, layer, request, position // BLOCK_SIZE])
                slots[rank, layer, token] = physical_block * BLOCK_SIZE + position % BLOCK_SIZE
    return slots


def _balanced_routes():
    import torch

    token_ids = torch.arange(VOCAB, dtype=torch.int64).unsqueeze(1)
    route_ids = torch.arange(TOPK, dtype=torch.int64).unsqueeze(0)
    routes = ((token_ids * TOPK + route_ids) % N_EXPERTS_GLOBAL).to(torch.int32)
    return routes.unsqueeze(0).expand(N_RANKS, -1, -1).contiguous()



def ordered_specs(entry, specs):
    """Order fixture specs to match the entry parameter order."""
    positions = {name: index for index, name in enumerate(entry.param_names)}
    return sorted(specs, key=lambda spec: positions[spec.name])


def build_tensor_specs(batch, *, mode="decode"):
    import torch
    from golden import TensorSpec
    from utils import pack_nz, token_local_rope

    if batch not in DSPARK_SUPPORTED_BATCHES:
        raise ValueError(f"unsupported DSpark batch {batch}; expected one of {DSPARK_SUPPORTED_BATCHES}")
    if mode not in ("decode", "prefill"):
        raise ValueError(f"unsupported DSpark mode {mode!r}; expected 'decode' or 'prefill'")

    if mode == "decode":
        local_context_tokens = batch * DECODE_SEQ
        positions = _anchor_position_set(batch).unsqueeze(0).expand(N_RANKS, -1).contiguous()
        valid_pattern = torch.tensor([1, 4, 7, 2, 5, 8, 3, 6], dtype=torch.int32).clamp(max=DECODE_SEQ)
        valid_counts = valid_pattern.repeat((batch + valid_pattern.numel() - 1) // valid_pattern.numel())[:batch]
        context_request_ids = torch.arange(batch, dtype=torch.int64).repeat_interleave(DECODE_SEQ)
        context_offsets = torch.arange(DECODE_SEQ, dtype=torch.int32).repeat(batch)
        valid_mask = context_offsets < valid_counts.repeat_interleave(DECODE_SEQ)
        context_positions = torch.zeros(N_RANKS, local_context_tokens, dtype=torch.int32)
        for request in range(batch):
            valid_count = int(valid_counts[request])
            context_start = int(positions[0, request]) - valid_count + 1
            context_positions[
                :,
                request * DECODE_SEQ : request * DECODE_SEQ + valid_count,
            ] = torch.arange(context_start, context_start + valid_count, dtype=torch.int32)
        first_cached_positions = None
    else:
        local_context_tokens = PREFILL_TOKENS // DSPARK_CP_SIZE
        local_rows = torch.arange(local_context_tokens, dtype=torch.int32)
        cp_ranks = torch.arange(N_RANKS, dtype=torch.int32) % DSPARK_CP_SIZE
        context_positions = (cp_ranks[:, None] * local_context_tokens + local_rows[None, :])
        context_request_ids = torch.zeros(local_context_tokens, dtype=torch.int64)
        context_offsets = local_rows
        positions = torch.full((N_RANKS, batch), WIN - 1, dtype=torch.int32)
        positions[::DSPARK_CP_SIZE, 0] = PREFILL_TOKENS - 1
        valid_mask = None
        first_cached_positions = torch.full((batch,), max(PREFILL_TOKENS - WIN, 0), dtype=torch.int32)
    if int(context_positions.min()) < 0 or int(context_positions.max()) >= ORI_MAX_BLOCKS * BLOCK_SIZE:
        raise ValueError("DSpark context positions exceed the logical KV block table")
    if int((positions + DSPARK_QUERY_WIDTH).max()) >= ORI_MAX_BLOCKS * BLOCK_SIZE:
        raise ValueError("DSpark query positions exceed the logical KV block table")
    tables = _block_tables(batch)
    if int(tables.min()) < 0 or int(tables.max()) >= ORI_BLOCK_NUM:
        raise ValueError("DSpark block table references a physical KV block outside the cache")
    if mode == "decode":
        context_slots = _context_slots(
            tables,
            context_positions,
            context_request_ids,
            valid_mask=valid_mask,
            first_cached_positions=first_cached_positions,
        )
    else:
        # Model one real prompt split over the four rank-major token shards. Its
        # query is owned by request zero on the group leader; other requests are
        # valid computational fillers required by the B4/B8/B12/B16 ABI.
        context_tables = tables.clone()
        for rank in range(N_RANKS):
            group_base = rank // DSPARK_CP_SIZE * DSPARK_CP_SIZE
            context_tables[rank, :, 0] = tables[group_base, :, 0]
        context_slots = _context_slots(
            context_tables,
            context_positions,
            context_request_ids,
            valid_mask=valid_mask,
            first_cached_positions=first_cached_positions,
        )
    context_group_positions = torch.empty(N_RANKS, DSPARK_CP_SIZE * local_context_tokens, dtype=torch.int32)
    context_group_slots = torch.empty(
        N_RANKS,
        DSPARK_DRAFT_LAYERS,
        DSPARK_CP_SIZE * local_context_tokens,
        dtype=torch.int64,
    )
    query_positions_local = torch.zeros(N_RANKS, T_QUERY, dtype=torch.int32)
    query_slots_local = torch.full((N_RANKS, DSPARK_DRAFT_LAYERS, T_QUERY), -1, dtype=torch.int64)
    for rank in range(N_RANKS):
        group_base = rank // DSPARK_CP_SIZE * DSPARK_CP_SIZE
        group_slice = slice(group_base, group_base + DSPARK_CP_SIZE)
        context_group_positions[rank] = context_positions[group_slice].reshape(-1)
        context_group_slots[rank] = context_slots[group_slice].permute(1, 0, 2).reshape(DSPARK_DRAFT_LAYERS, -1)
        for request in range(batch):
            anchor = int(positions[rank, request])
            for offset in range(DSPARK_QUERY_WIDTH):
                token = request * DSPARK_QUERY_WIDTH + offset
                query_position = anchor + 1 + offset
                query_positions_local[rank, token] = query_position
                for layer in range(DSPARK_DRAFT_LAYERS):
                    physical_block = int(tables[rank, layer, request, query_position // BLOCK_SIZE])
                    query_slots_local[rank, layer, token] = (
                        physical_block * BLOCK_SIZE + query_position % BLOCK_SIZE
                    )
    query_group_positions = torch.empty(N_RANKS, DSPARK_CP_SIZE * T_QUERY, dtype=torch.int32)
    query_group_slots = torch.empty(N_RANKS, DSPARK_DRAFT_LAYERS, DSPARK_CP_SIZE * T_QUERY, dtype=torch.int64)
    for rank in range(N_RANKS):
        group_base = rank // DSPARK_CP_SIZE * DSPARK_CP_SIZE
        group_slice = slice(group_base, group_base + DSPARK_CP_SIZE)
        query_group_positions[rank] = query_positions_local[group_slice].reshape(-1)
        query_group_slots[rank] = query_slots_local[group_slice].permute(1, 0, 2).reshape(DSPARK_DRAFT_LAYERS, -1)

    def selected_rope(position_rows):
        cos, sin = token_local_rope(M, 0, position_rows, max_seq_len=MAX_SEQ_LEN, dtype=torch.bfloat16)
        shape = (*position_rows.shape, ROPE_DIM)
        return cos.reshape(shape).contiguous(), sin.reshape(shape).contiguous()

    context_group_freqs_cos, context_group_freqs_sin = selected_rope(context_group_positions)
    query_freqs_cos, query_freqs_sin = selected_rope(query_positions_local)
    query_group_freqs_cos, query_group_freqs_sin = selected_rope(query_group_positions)
    request_ids = torch.arange(batch, dtype=torch.int64).unsqueeze(0)
    owner_ids = torch.arange(N_RANKS, dtype=torch.int64).unsqueeze(1)
    last_sampled = owner_ids * batch + request_ids + 1
    next_prefill_tokens = N_RANKS * batch + owner_ids * batch + request_ids + 1
    num_sampled = torch.full((N_RANKS, batch), 1 if mode == "decode" else 0, dtype=torch.int32)
    routes = _balanced_routes().unsqueeze(1)
    routes = routes.expand(-1, DSPARK_DRAFT_LAYERS, -1, -1)
    routes = routes.reshape(N_RANKS, DSPARK_DRAFT_LAYERS * VOCAB, TOPK).contiguous()

    def init_target_hidden():
        values = torch.zeros(N_RANKS, local_context_tokens, MAIN_IN, dtype=torch.bfloat16)
        columns = torch.arange(D, dtype=torch.float32)
        base = ((columns % 31) - 15) * 0.002
        for rank in range(N_RANKS):
            for row in range(local_context_tokens):
                if mode == "prefill":
                    group = rank // DSPARK_CP_SIZE
                    global_position = int(context_positions[rank, row])
                    row_value = base + 0.01 * (group + 1) + 0.001 * global_position
                else:
                    request = int(context_request_ids[row])
                    offset = int(context_offsets[row])
                    row_value = base + 0.01 * (rank + request + 1) + 0.001 * offset
                values[rank, row, :D] = row_value.to(torch.bfloat16)
        return values

    def init_main_proj_weight():
        weight = torch.zeros(N_RANKS, D, MAIN_IN, dtype=torch.bfloat16)
        diagonal = torch.arange(D)
        weight[:, diagonal, diagonal] = 1
        return weight

    def init_embedding_weight():
        weight = torch.zeros(N_RANKS, VOCAB, D, dtype=torch.bfloat16)
        columns = torch.arange(D, dtype=torch.float32)
        base = ((columns % 29) - 14) * 0.002
        for rank in range(N_RANKS):
            weight[rank, 0] = base.to(torch.bfloat16)
            weight[rank, DSPARK_NOISE_TOKEN_ID] = (base + 0.03).to(torch.bfloat16)
            for owner_rank in range(N_RANKS):
                for request in range(batch):
                    owner_offset = 0.005 * owner_rank
                    last_token = int(last_sampled[owner_rank, request])
                    next_token = int(next_prefill_tokens[owner_rank, request])
                    weight[rank, last_token] = (
                        base + 0.01 * (request + 1) + owner_offset
                    ).to(torch.bfloat16)
                    weight[rank, next_token] = (
                        base + 0.02 * (request + 1) + owner_offset
                    ).to(torch.bfloat16)
        return weight

    def init_wkv():
        weight = torch.zeros(N_RANKS, DSPARK_DRAFT_LAYERS * D, HEAD_DIM, dtype=torch.bfloat16)
        diagonal = torch.arange(HEAD_DIM)
        for layer in range(DSPARK_DRAFT_LAYERS):
            weight[:, layer * D + diagonal, diagonal] = 1
        return weight

    # In the final TP1 layer, project one unrotated attention component into
    # every hidden column. Both zeroing the projection and skipping HC post
    # then change the checked intermediate hidden state.
    def init_wo_a():
        weights = torch.zeros(N_RANKS, DSPARK_DRAFT_LAYERS * LOCAL_O_GROUPS, O_LORA, O_GROUP_IN, dtype=torch.bfloat16)
        weights[:, -LOCAL_O_GROUPS, 0, 0] = 1
        return weights  # The first element has the same offset in ND and NZ.

    def init_wo_b():
        weights = torch.zeros(N_RANKS, DSPARK_DRAFT_LAYERS * LOCAL_O_GROUPS, D, O_LORA, dtype=torch.int8)
        group = torch.zeros(D, O_LORA, dtype=torch.int8)
        group[:, 0] = (torch.arange(D) % 3 - 1).to(torch.int8)
        weights[:, -LOCAL_O_GROUPS] = pack_nz(group)
        return weights

    def ranked(name, shape, dtype, init_value=0, *, resident=False):
        spec = TensorSpec(name, [N_RANKS, *shape], dtype, init_value=init_value)
        if resident:
            spec.resident = "stacked"
        return spec

    def init_kv_caches():
        cache = torch.empty(
            N_RANKS,
            DSPARK_DRAFT_LAYERS,
            ORI_BLOCK_NUM,
            BLOCK_SIZE,
            1,
            HEAD_DIM,
            dtype=torch.bfloat16,
        )
        for rank in range(N_RANKS):
            for layer in range(DSPARK_DRAFT_LAYERS):
                cache[rank, layer].fill_(layer + 1 + (rank // DSPARK_CP_SIZE) * 0.25)
        return cache

    specs = [
        ranked("target_hidden", [local_context_tokens, MAIN_IN], torch.bfloat16, init_value=init_target_hidden),
        TensorSpec("initial_hidden", [N_RANKS, DSPARK_MAX_BATCH * DSPARK_QUERY_PAD, HC_MULT, D], torch.float32),
        TensorSpec(
            "intermediate_hidden",
            [N_RANKS, DSPARK_DRAFT_LAYERS, DSPARK_MAX_BATCH * DSPARK_QUERY_PAD, HC_MULT, D],
            torch.float32,
        ),
        ranked("main_proj_weight", [D, MAIN_IN], torch.bfloat16, init_value=init_main_proj_weight, resident=True),
        ranked("main_norm_weight", [D], torch.bfloat16, init_value=1, resident=True),
        ranked("num_sampled", [batch], torch.int32, init_value=lambda: num_sampled),
        ranked("last_sampled", [batch], torch.int64, init_value=lambda: last_sampled),
        ranked("next_prefill_tokens", [batch], torch.int64, init_value=lambda: next_prefill_tokens),
        ranked("embedding_weight", [VOCAB, D], torch.bfloat16, init_value=init_embedding_weight, resident=True),
        ranked(
            "context_group_position_ids",
            [DSPARK_CP_SIZE * local_context_tokens],
            torch.int32,
            init_value=lambda: context_group_positions,
        ),
        ranked(
            "context_group_slot_mapping",
            [DSPARK_DRAFT_LAYERS, DSPARK_CP_SIZE * local_context_tokens],
            torch.int64,
            init_value=lambda: context_group_slots,
        ),
        ranked("anchor_positions", [batch], torch.int32, init_value=lambda: positions),
        ranked("block_tables", [DSPARK_DRAFT_LAYERS, batch, ORI_MAX_BLOCKS], torch.int32, init_value=lambda: tables),
        ranked(
            "query_group_position_ids",
            [DSPARK_CP_SIZE * T_QUERY],
            torch.int32,
            init_value=lambda: query_group_positions,
        ),
        ranked(
            "query_group_slot_mapping",
            [DSPARK_DRAFT_LAYERS, DSPARK_CP_SIZE * T_QUERY],
            torch.int64,
            init_value=lambda: query_group_slots,
        ),
        ranked(
            "context_group_freqs_cos",
            [DSPARK_CP_SIZE * local_context_tokens, ROPE_DIM],
            torch.bfloat16,
            init_value=lambda: context_group_freqs_cos,
        ),
        ranked(
            "context_group_freqs_sin",
            [DSPARK_CP_SIZE * local_context_tokens, ROPE_DIM],
            torch.bfloat16,
            init_value=lambda: context_group_freqs_sin,
        ),
        ranked("query_freqs_cos", [T_QUERY, ROPE_DIM], torch.bfloat16, init_value=lambda: query_freqs_cos),
        ranked("query_freqs_sin", [T_QUERY, ROPE_DIM], torch.bfloat16, init_value=lambda: query_freqs_sin),
        ranked(
            "query_group_freqs_cos",
            [DSPARK_CP_SIZE * T_QUERY, ROPE_DIM],
            torch.bfloat16,
            init_value=lambda: query_group_freqs_cos,
        ),
        ranked(
            "query_group_freqs_sin",
            [DSPARK_CP_SIZE * T_QUERY, ROPE_DIM],
            torch.bfloat16,
            init_value=lambda: query_group_freqs_sin,
        ),
    ]

    specs.extend(
        [
            ranked("hc_attn_fn", [DSPARK_DRAFT_LAYERS * MIX_HC, HC_DIM], torch.float32, resident=True),
            ranked("hc_attn_scale", [DSPARK_DRAFT_LAYERS * 3], torch.float32, resident=True),
            ranked("hc_attn_base", [DSPARK_DRAFT_LAYERS * MIX_HC], torch.float32, resident=True),
            ranked("attn_norm_w", [DSPARK_DRAFT_LAYERS * D], torch.bfloat16, init_value=1, resident=True),
            ranked("wq_a", [DSPARK_DRAFT_LAYERS, D, Q_LORA], torch.bfloat16, resident=True),
            ranked("wq_b", [DSPARK_DRAFT_LAYERS, Q_LORA, H * HEAD_DIM], torch.int8, resident=True),
            ranked("wq_b_scale", [DSPARK_DRAFT_LAYERS * H * HEAD_DIM], torch.float32, resident=True),
            ranked("wkv", [DSPARK_DRAFT_LAYERS * D, HEAD_DIM], torch.bfloat16, init_value=init_wkv, resident=True),
            ranked("gamma_cq", [DSPARK_DRAFT_LAYERS * Q_LORA], torch.bfloat16, init_value=1, resident=True),
            ranked("gamma_ckv", [DSPARK_DRAFT_LAYERS * HEAD_DIM], torch.bfloat16, init_value=1, resident=True),
            ranked(
                "kv_caches",
                [DSPARK_DRAFT_LAYERS, ORI_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM],
                torch.bfloat16,
                init_value=init_kv_caches,
            ),
            ranked("attn_sink", [DSPARK_DRAFT_LAYERS * H], torch.float32, resident=True),
            ranked("wo_a", [DSPARK_DRAFT_LAYERS * LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], torch.bfloat16,
                   init_value=init_wo_a if TP_SIZE == 1 else 0, resident=True),
            ranked("wo_b", [DSPARK_DRAFT_LAYERS * LOCAL_O_GROUPS, D, O_LORA], torch.int8,
                   init_value=init_wo_b if TP_SIZE == 1 else 0, resident=True),
            ranked("wo_b_scale", [DSPARK_DRAFT_LAYERS * D], torch.float32, init_value=0.25, resident=True),
            ranked("hc_ffn_fn", [DSPARK_DRAFT_LAYERS * MIX_HC, HC_DIM], torch.float32, resident=True),
            ranked("hc_ffn_scale", [DSPARK_DRAFT_LAYERS * 3], torch.float32, resident=True),
            ranked("hc_ffn_base", [DSPARK_DRAFT_LAYERS * MIX_HC], torch.float32, resident=True),
            ranked("ffn_norm_w", [DSPARK_DRAFT_LAYERS * D], torch.bfloat16, init_value=1, resident=True),
            ranked("gate_w", [DSPARK_DRAFT_LAYERS * N_EXPERTS_GLOBAL, D], torch.float32, resident=True),
            ranked("gate_bias", [DSPARK_DRAFT_LAYERS * N_EXPERTS_GLOBAL], torch.float32, resident=True),
            ranked(
                "tid2eid",
                [DSPARK_DRAFT_LAYERS * VOCAB, TOPK],
                torch.int32,
                init_value=lambda: routes,
                resident=True,
            ),
            ranked("routed_w1", [DSPARK_DRAFT_LAYERS * N_LOCAL, MOE_INTER, D], torch.int8, resident=True),
            ranked("routed_w1_scale", [DSPARK_DRAFT_LAYERS * N_LOCAL, MOE_INTER], torch.float32, resident=True),
            ranked("routed_w3", [DSPARK_DRAFT_LAYERS * N_LOCAL, MOE_INTER, D], torch.int8, resident=True),
            ranked("routed_w3_scale", [DSPARK_DRAFT_LAYERS * N_LOCAL, MOE_INTER], torch.float32, resident=True),
            ranked("routed_w2", [DSPARK_DRAFT_LAYERS * N_LOCAL, D, MOE_INTER], torch.int8, resident=True),
            ranked("routed_w2_scale", [DSPARK_DRAFT_LAYERS * N_LOCAL, D], torch.float32, resident=True),
            ranked("shared_w1", [DSPARK_DRAFT_LAYERS, MOE_INTER, D], torch.int8, resident=True),
            ranked("shared_w1_scale", [DSPARK_DRAFT_LAYERS * MOE_INTER], torch.float32, resident=True),
            ranked("shared_w3", [DSPARK_DRAFT_LAYERS, MOE_INTER, D], torch.int8, resident=True),
            ranked("shared_w3_scale", [DSPARK_DRAFT_LAYERS * MOE_INTER], torch.float32, resident=True),
            ranked("shared_w2", [DSPARK_DRAFT_LAYERS, D, MOE_INTER], torch.int8, resident=True),
            ranked("shared_w2_scale", [DSPARK_DRAFT_LAYERS * D], torch.float32, resident=True),
        ]
    )

    specs.extend(
        [
            ranked("hc_head_fn", [HC_MULT, HC_DIM], torch.float32, resident=True),
            ranked("hc_head_scale", [1], torch.float32, resident=True),
            ranked("hc_head_base", [HC_MULT], torch.float32, resident=True),
            TensorSpec("head_hidden", [N_RANKS, batch, DSPARK_QUERY_WIDTH, D], torch.bfloat16),
        ]
    )
    return ordered_specs(l3_dspark_drafter, specs)


def _dspark_kv_cache_compare():
    """Compare the KV golden and every replica in each DSA-CP group."""
    import torch

    from golden import ratio_allclose

    strict_compare = ratio_allclose(atol=1e-4, rtol=1.0 / 128, max_error_ratio=0.0)

    def compare(actual, expected, **kwargs):
        if actual.shape != expected.shape:
            return False, f"    KV shape mismatch: actual={tuple(actual.shape)}, expected={tuple(expected.shape)}"
        if actual.shape[0] != N_RANKS:
            return False, f"    expected {N_RANKS} rank replicas, got {actual.shape[0]}"

        for group_base in range(0, N_RANKS, DSPARK_CP_SIZE):
            reference = actual[group_base]
            for peer_rank in range(group_base + 1, group_base + DSPARK_CP_SIZE):
                if not torch.equal(actual[peer_rank], reference):
                    return False, (
                        f"    DSA-CP KV replica mismatch: rank {peer_rank} "
                        f"!= rank {group_base}"
                    )

        return strict_compare(actual, expected, **kwargs)

    compare.__name__ = "dspark_kv_cache_compare"
    return compare


def golden_dspark_drafter(tensors):
    import torch
    from utils import unpack_nz

    def rms_norm(hidden):
        hidden_fp32 = hidden.float()
        inv_rms = torch.rsqrt(hidden_fp32.square().mean(dim=-1, keepdim=True) + M.rms_norm_eps)
        return (hidden_fp32 * inv_rms).to(torch.bfloat16)

    def project_kv(hidden, rope_cos, rope_sin):
        projected = hidden.float()[..., :HEAD_DIM]
        inv_rms = torch.rsqrt(projected.square().mean(dim=-1, keepdim=True) + M.rms_norm_eps)
        kv_full = projected * inv_rms
        rope_pairs = kv_full[:, NOPE_DIM:].unflatten(-1, (-1, 2))
        rope_even = rope_pairs[..., 0]
        rope_odd = rope_pairs[..., 1]
        cos_half = rope_cos.float()[:, :ROPE_HALF]
        sin_half = rope_sin.float()[:, :ROPE_HALF]
        rotated_even = (rope_even * cos_half - rope_odd * sin_half).to(torch.bfloat16)
        rotated_odd = (rope_even * sin_half + rope_odd * cos_half).to(torch.bfloat16)
        rotated = torch.stack([rotated_even, rotated_odd], dim=-1).flatten(-2)
        return torch.cat(
            [kv_full[:, :NOPE_DIM], rotated.float()], dim=-1
        ).to(torch.bfloat16)

    def hc_coefficients(token_count):
        pre = torch.full((token_count, HC_MULT), 0.5 + M.hc_eps, dtype=torch.float32)
        post = torch.ones(token_count, HC_MULT, dtype=torch.float32)
        combine = torch.full((token_count, HC_MULT, HC_MULT), 0.25 + M.hc_eps, dtype=torch.float32)
        combine = combine / (combine.sum(-2, keepdim=True) + M.hc_eps)
        for _ in range(M.hc_sinkhorn_iters - 1):
            combine = combine / (combine.sum(-1, keepdim=True) + M.hc_eps)
            combine = combine / (combine.sum(-2, keepdim=True) + M.hc_eps)
        return pre, post, combine

    def hc_pre_zero_function(hidden):
        pre, post, combine = hc_coefficients(hidden.shape[0])
        mixed = hidden[:, 0] * pre[:, 0:1]
        for lane in range(1, HC_MULT):
            mixed = mixed + hidden[:, lane] * pre[:, lane : lane + 1]
        return mixed.to(torch.bfloat16), post, combine

    def hc_post_with_output(projection, residual, post, combine):
        output = torch.empty_like(residual)
        for output_lane in range(HC_MULT):
            row = projection * post[:, output_lane : output_lane + 1]
            for input_lane in range(HC_MULT):
                row = row + residual[:, input_lane] * combine[:, input_lane, output_lane : output_lane + 1]
            output[:, output_lane] = row
        return output

    tensors["head_hidden"].zero_()
    tensors["initial_hidden"].zero_()
    tensors["intermediate_hidden"].zero_()
    positions = tensors["anchor_positions"]
    group_context_slots = tensors["context_group_slot_mapping"]
    group_query_slots = tensors["query_group_slot_mapping"]
    local_context_tokens = tensors["target_hidden"].shape[1]
    selected_anchor_ids = torch.where(
        tensors["num_sampled"] > 0,
        tensors["last_sampled"],
        tensors["next_prefill_tokens"],
    )
    main_x_by_rank = []
    hidden_by_rank = []
    for rank in range(N_RANKS):
        main_x_by_rank.append(rms_norm(tensors["target_hidden"][rank, :, :D]))
        query_ids = torch.zeros(DSPARK_MAX_BATCH * DSPARK_QUERY_PAD, dtype=torch.int64)
        for request in range(positions.shape[1]):
            row = request * DSPARK_QUERY_WIDTH
            query_ids[row] = selected_anchor_ids[rank, request]
            query_ids[row + 1 : row + DSPARK_QUERY_WIDTH] = DSPARK_NOISE_TOKEN_ID
        query_hidden = tensors["embedding_weight"][rank].index_select(0, query_ids)
        hidden = query_hidden.float().unsqueeze(1).expand(-1, HC_MULT, -1).contiguous()
        tensors["initial_hidden"][rank] = hidden
        hidden_by_rank.append(hidden)

    for layer in range(DSPARK_DRAFT_LAYERS):
        layer_state = []
        for rank in range(N_RANKS):
            mixed, post, combine = hc_pre_zero_function(hidden_by_rank[rank])
            query_normed = rms_norm(mixed[: DSPARK_MAX_BATCH * DSPARK_QUERY_WIDTH])
            layer_state.append((post, combine, query_normed))

        for rank in range(N_RANKS):
            cache = tensors["kv_caches"][rank, layer].view(-1, HEAD_DIM)
            group_base = rank // DSPARK_CP_SIZE * DSPARK_CP_SIZE
            for source_cp, source_rank in enumerate(
                range(group_base, group_base + DSPARK_CP_SIZE)
            ):
                context_start = source_cp * local_context_tokens
                layer_context_slots = group_context_slots[
                    rank,
                    layer,
                    context_start : context_start + local_context_tokens,
                ]
                valid_context = layer_context_slots >= 0
                valid_context_slots = layer_context_slots[valid_context].long()
                context_freqs_cos = tensors["context_group_freqs_cos"][
                    rank,
                    context_start : context_start + local_context_tokens,
                ]
                context_freqs_sin = tensors["context_group_freqs_sin"][
                    rank,
                    context_start : context_start + local_context_tokens,
                ]
                cache[valid_context_slots] = project_kv(
                    main_x_by_rank[source_rank][valid_context],
                    context_freqs_cos[valid_context],
                    context_freqs_sin[valid_context],
                )
                query_start = source_cp * T_QUERY
                layer_query_slots = group_query_slots[
                    rank,
                    layer,
                    query_start : query_start + T_QUERY,
                ]
                valid_query = layer_query_slots >= 0
                valid_query_slots = layer_query_slots[valid_query].long()
                query_normed = layer_state[source_rank][2]
                query_freqs_cos = tensors["query_group_freqs_cos"][
                    rank,
                    query_start : query_start + T_QUERY,
                ]
                query_freqs_sin = tensors["query_group_freqs_sin"][
                    rank,
                    query_start : query_start + T_QUERY,
                ]
                cache[valid_query_slots] = project_kv(
                    query_normed[valid_query],
                    query_freqs_cos[valid_query],
                    query_freqs_sin[valid_query],
                )

        next_hidden_by_rank = []
        for rank in range(N_RANKS):
            hidden = hidden_by_rank[rank]
            post, combine, _ = layer_state[rank]
            projection = torch.zeros(T_QUERY, D, dtype=torch.float32)
            if TP_SIZE == 1 and layer == DSPARK_DRAFT_LAYERS - 1:
                # Zero Q and sink logits give uniform attention with one extra
                # sink in the denominator. The two sparse projection matrices
                # select channel zero; its row-wise INT8 code is exactly +/-127.
                cache = tensors["kv_caches"][rank, layer].view(-1, HEAD_DIM)
                group = layer * LOCAL_O_GROUPS
                a = tensors["wo_a"][rank, group, 0, 0].float()
                b = unpack_nz(tensors["wo_b"][rank, group])[:, 0].float()
                scale = tensors["wo_b_scale"][rank, layer * D : (layer + 1) * D]
                for request, anchor in enumerate(positions[rank].tolist()):
                    end = anchor + 1
                    visible = torch.arange(max(0, end - WIN), end + DSPARK_QUERY_WIDTH)
                    pages = tensors["block_tables"][rank, layer, request, visible // BLOCK_SIZE]
                    slots = pages.long() * BLOCK_SIZE + visible % BLOCK_SIZE
                    value = (cache[slots, 0].float().sum() / (len(slots) + 1)).to(torch.bfloat16)
                    start = request * DSPARK_QUERY_WIDTH
                    projection[start : start + DSPARK_QUERY_WIDTH] = (value.float() * a * b * scale).to(torch.bfloat16)
            attention_hidden = hc_post_with_output(
                projection, hidden[: DSPARK_MAX_BATCH * DSPARK_QUERY_WIDTH],
                post[: DSPARK_MAX_BATCH * DSPARK_QUERY_WIDTH],
                combine[: DSPARK_MAX_BATCH * DSPARK_QUERY_WIDTH],
            )
            padded_attention = torch.zeros_like(hidden)
            padded_attention[: positions.shape[1] * DSPARK_QUERY_WIDTH] = attention_hidden[
                : positions.shape[1] * DSPARK_QUERY_WIDTH
            ]
            _, moe_post, moe_combine = hc_pre_zero_function(padded_attention)
            hidden = hc_post_with_output(torch.zeros_like(padded_attention[:, 0]), padded_attention, moe_post, moe_combine)
            tensors["intermediate_hidden"][rank, layer] = hidden
            next_hidden_by_rank.append(hidden)
        hidden_by_rank = next_hidden_by_rank

    for rank in range(N_RANKS):
        hidden = hidden_by_rank[rank]
        active = hidden[: positions.shape[1] * DSPARK_QUERY_WIDTH]
        head_pre = torch.full((active.shape[0], HC_MULT), 0.5 + M.hc_eps, dtype=torch.float32)
        head = active[:, 0] * head_pre[:, 0:1]
        head = head + active[:, 1] * head_pre[:, 1:2]
        tail = active[:, 2] * head_pre[:, 2:3]
        tail = tail + active[:, 3] * head_pre[:, 3:4]
        head = (head + tail).to(torch.bfloat16)
        tensors["head_hidden"][rank] = head.view(positions.shape[1], DSPARK_QUERY_WIDTH, D)


if __name__ == "__main__":
    import argparse
    from golden import run

    parser = argparse.ArgumentParser(description="Validate the multi-rank DeepSeek V4 DSpark drafter; --mode prefill adds prompt-context KV insertion.")
    parser.add_argument("--batch", type=int, choices=DSPARK_SUPPORTED_BATCHES, default=4)
    parser.add_argument("--mode", choices=("decode", "prefill"), default="decode")
    parser.add_argument("--tp", type=int, choices=_TP_CHOICES, default=TP_SIZE)
    parser.add_argument("--ep", type=int, choices=_EP_CHOICES, default=N_RANKS)
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a2a3"], default="a2a3")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("-d", "--device", type=str, default=",".join(str(i) for i in range(N_RANKS)))
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--dump-passes", action="store_true")
    args = parser.parse_args()

    device_ids = [int(device) for device in args.device.split(",")]
    assert args.tp == TP_SIZE
    assert args.ep == N_RANKS
    assert len(device_ids) >= N_RANKS
    result = run(
        fn=l3_dspark_drafter,
        specs=build_tensor_specs(args.batch, mode=args.mode),
        golden_fn=golden_dspark_drafter,
        compile_only=args.compile_only,
        config=dict(
            dump_passes=args.dump_passes,
            distributed_config=DistributedConfig(device_ids=device_ids[:N_RANKS], num_sub_workers=0),
            backend_type=args.backend_type,
            execution_mode=args.execution_mode,
            ring_heap=_DSPARK_RING_HEAP,
        ),
        rtol=1e-3,
        atol=1e-3,
        compare_fn={
            "kv_caches": _dspark_kv_cache_compare(),
        },
    )
    if not result.passed:
        if result.error:
            print(result.error)
        raise SystemExit(1)
