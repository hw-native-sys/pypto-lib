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
"""DeepSeek-V4 Flash DSpark 43-layer layer-major DSA-CP prefill forward with LM head and greedy sampling."""

import argparse
import os

import pypto.language as pl
import pypto.language.distributed as pld
from golden import run
from pypto.ir import DistributedConfig

from moe_common import (
    EPLB_ABI_VERSION as EPLB_ABI_VERSION,
    EPLB_ENABLED as EPLB_ENABLED,
    MOONEP_ENABLED,
    NUM_REDUNDANT_EXPERTS,
    D,
    EXPERTS_PER_RANK,
    HC_DIM,
    HC_MULT,
    MIX_HC,
    MOE_INTER,
    N_EXPERTS_GLOBAL,
    N_LOCAL,
    META_SLOTS,
    EPLB_LAYERS,
    EPLB_BANK_ROWS,
    N_RANKS,
    T,
    TOPK,
    VOCAB,
    build_tensor_specs as build_moe_tensor_specs,
)
from prefill_moe import (
    PREFILL_MOE_FORWARD_SLOTS,
    PREFILL_MOE_SCALE_PAD,
    PREFILL_MOE_TOTAL_CAP,
    PREFILL_MOE_T_TILE,
)
from config import FLASH as MODEL_CONFIG
from qkv_proj_rope import prepare_prefill_query_rope
from prefill_sparse_attn import prepare_sparse_attn_rope
from prefill_hca_cp_cache import prepare_hca_owner_plan
from prefill_swa import (
    build_cp_tensor_specs as build_swa_attention_tensor_specs,
    build_ragged2_cp_tensor_specs as build_swa_ragged2_tensor_specs,
    prefill_attention_swa_cp_local,
)
from prefill_hca import (
    COMPRESS_RATIO as HCA_COMPRESS_RATIO,
    HCA_CMP_BLOCK_NUM,
    HCA_REQUEST_RANGE_WORDS,
    CMP_STORAGE_BLOCK_SIZE as HCA_CMP_STORAGE_BLOCK_SIZE,
    HCA_STATE_BLOCK_NUM,
    HCA_STATE_BLOCK_SIZE,
    HCA_STATE_MAX_BLOCKS,
    MAIN_OUT_DIM as HCA_MAIN_OUT_DIM,
    SPARSE_CMP_MAX_BLOCKS as HCA_CMP_MAX_BLOCKS,
    build_cp_tensor_specs as build_hca_attention_tensor_specs,
    build_ragged2_cp_tensor_specs as build_hca_ragged2_tensor_specs,
    prefill_attention_hca_cp_local,
    prepare_hca_query_ranges,
)
from prefill_csa import (
    BLOCK_SIZE,
    COMPRESS_RATIO as CSA_COMPRESS_RATIO,
    CSA_CMP_BLOCK_NUM,
    CSA_ORI_BLOCK_NUM,
    CSA_STATE_BLOCK_NUM,
    CSA_STATE_BLOCK_SIZE,
    CSA_STATE_MAX_BLOCKS,
    H,
    HEAD_DIM,
    IDX_CACHE_BLOCK_NUM,
    IDX_CACHE_MAX_BLOCKS,
    IDX_HEAD_DIM,
    IDX_N_HEADS,
    INNER_OUT_DIM,
    INNER_STATE_BLOCK_NUM,
    INNER_STATE_BLOCK_SIZE,
    INNER_STATE_MAX_BLOCKS,
    MAIN_OUT_DIM as CSA_MAIN_OUT_DIM,
    MAX_SEQ_LEN,
    O_GROUP_IN,
    O_LORA,
    Q_LORA,
    ROPE_HEAD_DIM,
    SPARSE_CMP_MAX_BLOCKS as CSA_CMP_MAX_BLOCKS,
    SPARSE_ORI_MAX_BLOCKS,
    START_POS,
    build_cp_tensor_specs as build_csa_attention_tensor_specs,
    build_ragged2_cp_tensor_specs as build_csa_ragged2_tensor_specs,
    prefill_attention_csa_cp_local,
    prepare_csa_compact_plan,
    prepare_csa_indexer_rope,
    prepare_csa_sparse_indices,
)
from prefill_cp_token_allgather import (
    PREFILL_GROUP_CAP,
    TP_SIZE,
    prefill_cp_materialize_hc_full,
    prefill_cp_materialize_ffn_coeffs,
    prefill_cp_token_allgather_into,
)
from prefill_metadata import (
    CHECKPOINT_TILES_DYN, CHECKPOINTS_PER_TILE,
    QUERY_START_LOC_DYN, REQUESTS_DYN, lower_local_request_ids,
)
from prefill_o_proj import (
    O_PROJ_LOCAL_GROUPS,
    O_PROJ_SCRATCH_D,
    O_PROJ_SCRATCH_GROUPS,
    O_PROJ_SCRATCH_INPUT,
    O_PROJ_SCRATCH_RANK,
    O_PROJ_WO_A_WINDOW_COLS,
    O_PROJ_WO_A_WINDOW_ROWS,
    O_PROJ_WO_B_WINDOW_COLS,
    O_PROJ_WO_B_WINDOW_ROWS,
    retire_o_proj_weight_signals,
)
from hc_head import hc_head
from hc_post import golden_hc_post, hc_post
from lm_head import (
    GRAMMAR_SEGMENT_WORDS,
    GREEDY_GRID_ROWS,
    GROUP_LOGIT_ROWS,
    MAX_LOGIT_ROWS,
    SAMPLED_IDS_PAD,
    TP_SIZE as LM_HEAD_TP_SIZE,
    VOCAB as LM_HEAD_VOCAB,
    VOCAB_PER_TP,
    expected_sampled_id,
    greedy_sample,
    lm_head,
)
from rmsnorm import rms_norm


# Dynamic shape variables.
FWD_TOKENS_DYN = pl.dynamic("PREFILL_FWD_TOKENS_DYN")
FWD_GROUP_TOKENS_DYN = pl.dynamic("PREFILL_FWD_GROUP_TOKENS_DYN")
FWD_ORI_BLOCK_NUM_DYN = pl.dynamic("PREFILL_ORI_BLOCK_NUM_DYN")
FWD_HCA_CMP_BLOCK_NUM_DYN = pl.dynamic("PREFILL_HCA_CMP_BLOCK_NUM_DYN")
FWD_CSA_CMP_BLOCK_NUM_DYN = pl.dynamic("PREFILL_CSA_CMP_BLOCK_NUM_DYN")
FWD_IDX_BLOCK_NUM_DYN = pl.dynamic("PREFILL_IDX_BLOCK_NUM_DYN")
FWD_HCA_STATE_BLOCK_NUM_DYN = pl.dynamic("PREFILL_HCA_STATE_BLOCK_NUM_DYN")
FWD_CSA_STATE_BLOCK_NUM_DYN = pl.dynamic("PREFILL_CSA_STATE_BLOCK_NUM_DYN")
FWD_INNER_STATE_BLOCK_NUM_DYN = pl.dynamic("PREFILL_INNER_STATE_BLOCK_NUM_DYN")

# model config
MODEL_NUM_LAYERS = MODEL_CONFIG.num_hidden_layers
FWD_NUM_LAYERS = 43
CSA_NUM_LAYERS = 21
HCA_NUM_LAYERS = 20
CSA_CMP_STORAGE_BLOCK_SIZE = BLOCK_SIZE
HCA_COMPRESS_STATE_DIM = 2 * HCA_MAIN_OUT_DIM
CSA_COMPRESS_STATE_DIM = 2 * CSA_MAIN_OUT_DIM
CSA_INNER_COMPRESS_STATE_DIM = 2 * INNER_OUT_DIM
# Layer schedule: SWA 0-1, CSA even 2-42, and HCA odd 3-41.

# Runtime ring heaps by scope depth, halved to fit the EP8 density default
# (32 experts/rank) -- matches pypto-serving's own halved EP8 CI profile.
PREFILL_RING_HEAP = (1 * 1024 * 1024 * 1024, 1 * 1024 * 1024 * 1024, 2 * 1024 * 1024 * 1024, 4 * 1024 * 1024 * 1024)
LM_HEAD_COMM_EPOCH = 1

TARGET_LAYER_IDS = (40, 41, 42)  # dspark_target_layer_ids
MAIN_HIDDEN_DIM = len(TARGET_LAYER_IDS) * D

if MODEL_NUM_LAYERS != FWD_NUM_LAYERS:
    raise ValueError("DeepSeek-V4 Flash hidden layer count changed")
if len(TARGET_LAYER_IDS) != 3 or TARGET_LAYER_IDS != tuple(
    range(FWD_NUM_LAYERS - len(TARGET_LAYER_IDS), FWD_NUM_LAYERS)
):
    raise ValueError(f"DSpark target layers must be the final three layers: {TARGET_LAYER_IDS}")
if N_RANKS % TP_SIZE:
    raise ValueError(f"EP world size {N_RANKS} must be divisible by CP group size {TP_SIZE}")
if N_RANKS % LM_HEAD_TP_SIZE:
    raise ValueError(f"EP world size {N_RANKS} must be divisible by LM-head TP={LM_HEAD_TP_SIZE}")
if LM_HEAD_VOCAB != MODEL_CONFIG.vocab_size:
    raise ValueError(f"LM-head vocab={LM_HEAD_VOCAB} does not match model vocab={MODEL_CONFIG.vocab_size}")

# FWD-layer stacked tensors, indexed by layer 0-42.
FWD_LAYER_STACKED_NAMES = [
    "hc_attn_fn", "hc_attn_scale", "hc_attn_base", "attn_norm_w",
    "wq_a", "wq_b", "wq_b_scale", "wkv", "gamma_cq", "gamma_ckv",
    "kv_cache", "attn_sink", "wo_a", "wo_b", "wo_b_scale", "hca_cmp_kv", "csa_cmp_kv",
    "hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base", "norm_w",
    "gate_w", "gate_bias", "tid2eid",
    "routed_w1", "routed_w1_scale", "routed_w3", "routed_w3_scale",
    "routed_w2", "routed_w2_scale",
    "shared_w1", "shared_w1_scale", "shared_w3", "shared_w3_scale",
    "shared_w2", "shared_w2_scale",
]
# MoE tensors flattened along the layer-major first axis.
MOE_LAYER_STACKED_NAMES = [
    "hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base", "norm_w",
    "gate_w", "gate_bias", "tid2eid",
    "routed_w1", "routed_w1_scale", "routed_w3", "routed_w3_scale",
    "routed_w2", "routed_w2_scale",
    "shared_w1", "shared_w1_scale", "shared_w3", "shared_w3_scale",
    "shared_w2", "shared_w2_scale",
]
# CSA tensors indexed by CSA order 0-20.
CSA_LAYER_STACKED_NAMES = [
    "csa_cmp_wkv", "csa_cmp_wgate", "csa_cmp_ape", "csa_cmp_norm_w",
    "csa_compress_state",
    "csa_hadamard_idx", "csa_idx_wq_b", "csa_idx_wq_b_scale", "csa_weights_proj",
    "csa_inner_wkv", "csa_inner_wgate", "csa_inner_ape", "csa_inner_norm_w",
    "csa_inner_compress_state", "csa_cmp_kv", "idx_kv_cache", "idx_kv_scale",
]
# HCA tensors indexed by HCA order 0-19.
HCA_LAYER_STACKED_NAMES = [
    "hca_cmp_wkv", "hca_cmp_wgate", "hca_cmp_ape", "hca_cmp_norm_w",
    "hca_compress_state", "hca_cmp_kv",
]
# Per-rank tensors shared by every layer.
SHARED_NAMES = [
    "state_checkpoint_ends",
    "swa_freqs_cos", "swa_freqs_sin",
    "compressed_freqs_cos", "compressed_freqs_sin",
    "hca_cmp_freqs_cos", "hca_cmp_freqs_sin",
    "csa_cmp_freqs_cos", "csa_cmp_freqs_sin",
    "ori_block_table", "hca_cmp_block_table", "csa_cmp_block_table", "idx_block_table",
    "hca_compress_state_block_table", "csa_compress_state_block_table",
    "csa_inner_compress_state_block_table",
    "ori_slot_mapping_full", "position_ids_local", "position_ids_full", "input_ids",
    "hca_cmp_slot_mapping_full", "hca_state_slot_mapping_full",
    "csa_cmp_slot_mapping_full", "csa_idx_slot_mapping_full",
    "csa_state_slot_mapping_full", "csa_inner_state_slot_mapping_full",
]

# Mutable KV and compressor-state pools.
CACHE_NAMES = {
    "kv_cache", "hca_cmp_kv", "csa_cmp_kv",
    "hca_compress_state", "csa_compress_state", "csa_inner_compress_state",
    "idx_kv_cache", "idx_kv_scale",
}

# Rank-sharded resident weights.
RESIDENT_WEIGHT_NAMES = frozenset(
    [
        n
        for n in (*FWD_LAYER_STACKED_NAMES, *CSA_LAYER_STACKED_NAMES, *HCA_LAYER_STACKED_NAMES)
        if n not in CACHE_NAMES
    ]
)

# Resident attention tensors selected by layer inside each child.
ATTENTION_RESIDENT_NAMES = RESIDENT_WEIGHT_NAMES.difference(MOE_LAYER_STACKED_NAMES)
ATTENTION_LAYER_STACKED_NAMES = ATTENTION_RESIDENT_NAMES
# NZ weights that stack their layers on a new leading axis instead of the row
# axis: NZ cannot address a row window, so `_make_stacked_spec` must stack
# (torch.stack) rather than flatten (torch.cat) these onto the existing row axis.
NZ_ROW_STACKED_NAMES = frozenset({"wq_a", "wq_b", "shared_w1", "shared_w3", "shared_w2", "csa_weights_proj"})
FLATTENED_LAYER_STACKED_NAMES = frozenset(MOE_LAYER_STACKED_NAMES).union(
    ATTENTION_LAYER_STACKED_NAMES, CACHE_NAMES,
).difference(NZ_ROW_STACKED_NAMES)

# Rank-sharded resident caches.
RESIDENT_CACHE_NAMES = frozenset(CACHE_NAMES)

# Caches returned to the following decode invocation.
RESIDENT_CACHE_OUTPUT_NAMES = RESIDENT_CACHE_NAMES


@pl.jit.incore
def _copy_target_hc_row(
    source: pl.Tensor,
    target: pl.Out[pl.Tensor],
):
    """Preserve one auxiliary HC row before the next layer overwrites it."""
    token = pl.tile.get_block_idx()
    row = pl.load(source, [token, 0, 0], [1, HC_MULT, D])
    target = pl.store(row, [token, 0, 0], target)
    return target


@pl.jit.inline(auto_scope=False)
def _expand_prefill_hc(
    embedding: pl.Tensor[[FWD_GROUP_TOKENS_DYN, D], pl.BF16],
    x_hc_local: pl.Tensor[[FWD_TOKENS_DYN, HC_MULT, D], pl.FP32],
    local_start: pl.Scalar[pl.INDEX],
    local_tokens: pl.Scalar[pl.INDEX],
    group_tokens: pl.Scalar[pl.INT32],
):
    """Initialize the CP owner's HC lanes from the corresponding embedding rows."""
    with pl.scope():
        if group_tokens > 0:
            embedding_local = pl.slice(embedding, [local_tokens, D], [local_start, 0])
            workers = pl.min(local_tokens, pl.system.available_aiv_count())
            for worker in pl.spmd(workers, name_hint="prefill_fwd_expand_hc"):
                for token in pl.range(worker, local_tokens, pl.tile.get_block_num()):
                    token_embedding = embedding_local[token : token + 1, 0:D]
                    hidden = pl.cast(token_embedding, target_type=pl.FP32)
                    lane_hidden = pl.reshape(hidden, [1, 1, D])
                    for lane in pl.unroll(HC_MULT):
                        x_hc_local[token : token + 1, lane : lane + 1, 0:D] = lane_hidden


# PyPTO discovers JIT callees before folding the backend branches.
if MOONEP_ENABLED:
    from prefill_moonep import (
        check_moonep_layout, clear_moonep_signals, make_prefill_moonep_local, moonep_windows,
    )
    from prefill_moonep_plan import MoonEPConfig

    check_moonep_layout(EPLB_ENABLED, NUM_REDUNDANT_EXPERTS)
    MOONEP_CONFIG = MoonEPConfig(
        capacity=PREFILL_MOE_T_TILE, ranks=N_RANKS, experts_per_rank=N_LOCAL,
        topk=TOPK, num_layers=FWD_NUM_LAYERS,
    )
    prefill_moonep_local = make_prefill_moonep_local(MOONEP_CONFIG)
    (
        MOONEP_HIST_SHAPE, MOONEP_X_SHAPE, MOONEP_Y_SHAPE, MOONEP_SIGNALS_SHAPE,
        MOONEP_SLOT_W13_SHAPE, MOONEP_SLOT_SCALES_SHAPE, MOONEP_SLOT_W2_SHAPE, MOONEP_RESIDENT_TABLE_SHAPE,
    ) = (shape for _, shape, _ in moonep_windows(MOONEP_CONFIG))
else:
    from prefill_moe import clear_prefill_moe_signals, prefill_moe_local

    MOONEP_CONFIG = None


@pl.jit(auto_scope=False)
def prefill_fwd(
    embedding: pl.Tensor[[FWD_GROUP_TOKENS_DYN, D], pl.BF16],
    query_start_loc: pl.Tensor[[QUERY_START_LOC_DYN], pl.INT32],
    state_checkpoint_ends: pl.Tensor[[REQUESTS_DYN, CHECKPOINT_TILES_DYN, CHECKPOINTS_PER_TILE], pl.INT32],
    hc_attn_fn: pl.Tensor[[FWD_NUM_LAYERS * MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[FWD_NUM_LAYERS * 3], pl.FP32],
    hc_attn_base: pl.Tensor[[FWD_NUM_LAYERS * MIX_HC], pl.FP32],
    attn_norm_w: pl.Tensor[[FWD_NUM_LAYERS * D], pl.BF16],
    wq_a: pl.Tensor[[FWD_NUM_LAYERS, D, Q_LORA], pl.BF16, pl.NZ],
    wq_b: pl.Tensor[[FWD_NUM_LAYERS, Q_LORA, H * HEAD_DIM], pl.INT8, pl.NZ],
    wq_b_scale: pl.Tensor[[FWD_NUM_LAYERS * H * HEAD_DIM], pl.FP32],
    wkv: pl.Tensor[[FWD_NUM_LAYERS * D, HEAD_DIM], pl.BF16],
    gamma_cq: pl.Tensor[[FWD_NUM_LAYERS * Q_LORA], pl.BF16],
    gamma_ckv: pl.Tensor[[FWD_NUM_LAYERS * HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[FWD_NUM_LAYERS * H], pl.FP32],
    wo_a: pl.Tensor[[FWD_NUM_LAYERS * O_PROJ_LOCAL_GROUPS, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b: pl.Tensor[[FWD_NUM_LAYERS * O_PROJ_LOCAL_GROUPS, D, O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[FWD_NUM_LAYERS * D], pl.FP32],
    hca_cmp_wkv: pl.Tensor[[HCA_NUM_LAYERS * HCA_MAIN_OUT_DIM, D], pl.BF16],
    hca_cmp_wgate: pl.Tensor[[HCA_NUM_LAYERS * HCA_MAIN_OUT_DIM, D], pl.BF16],
    hca_cmp_ape: pl.Tensor[[HCA_NUM_LAYERS * HCA_COMPRESS_RATIO, HCA_MAIN_OUT_DIM], pl.FP32],
    hca_cmp_norm_w: pl.Tensor[[HCA_NUM_LAYERS * HEAD_DIM], pl.BF16],
    csa_cmp_wkv: pl.Tensor[[CSA_NUM_LAYERS * CSA_MAIN_OUT_DIM, D], pl.BF16],
    csa_cmp_wgate: pl.Tensor[[CSA_NUM_LAYERS * CSA_MAIN_OUT_DIM, D], pl.BF16],
    csa_cmp_ape: pl.Tensor[[CSA_NUM_LAYERS * CSA_COMPRESS_RATIO, CSA_MAIN_OUT_DIM], pl.FP32],
    csa_cmp_norm_w: pl.Tensor[[CSA_NUM_LAYERS * HEAD_DIM], pl.BF16],
    csa_hadamard_idx: pl.Tensor[[CSA_NUM_LAYERS * IDX_HEAD_DIM, IDX_HEAD_DIM], pl.BF16],
    csa_idx_wq_b: pl.Tensor[[CSA_NUM_LAYERS * Q_LORA, IDX_N_HEADS * IDX_HEAD_DIM], pl.INT8],
    csa_idx_wq_b_scale: pl.Tensor[[CSA_NUM_LAYERS * IDX_N_HEADS * IDX_HEAD_DIM], pl.FP32],
    csa_weights_proj: pl.Tensor[[CSA_NUM_LAYERS, D, IDX_N_HEADS], pl.BF16, pl.NZ],
    csa_inner_wkv: pl.Tensor[[CSA_NUM_LAYERS * INNER_OUT_DIM, D], pl.BF16],
    csa_inner_wgate: pl.Tensor[[CSA_NUM_LAYERS * INNER_OUT_DIM, D], pl.BF16],
    csa_inner_ape: pl.Tensor[[CSA_NUM_LAYERS * CSA_COMPRESS_RATIO, INNER_OUT_DIM], pl.FP32],
    csa_inner_norm_w: pl.Tensor[[CSA_NUM_LAYERS * IDX_HEAD_DIM], pl.BF16],
    hca_compress_state_block_table: pl.Tensor[[REQUESTS_DYN, HCA_STATE_MAX_BLOCKS], pl.INT32],
    csa_compress_state_block_table: pl.Tensor[[REQUESTS_DYN, CSA_STATE_MAX_BLOCKS], pl.INT32],
    csa_inner_compress_state_block_table: pl.Tensor[[REQUESTS_DYN, INNER_STATE_MAX_BLOCKS], pl.INT32],
    swa_freqs_cos: pl.Tensor[[FWD_GROUP_TOKENS_DYN, ROPE_HEAD_DIM], pl.BF16],
    swa_freqs_sin: pl.Tensor[[FWD_GROUP_TOKENS_DYN, ROPE_HEAD_DIM], pl.BF16],
    compressed_freqs_cos: pl.Tensor[[FWD_GROUP_TOKENS_DYN, ROPE_HEAD_DIM], pl.BF16],
    compressed_freqs_sin: pl.Tensor[[FWD_GROUP_TOKENS_DYN, ROPE_HEAD_DIM], pl.BF16],
    hca_cmp_freqs_cos: pl.Tensor[[FWD_GROUP_TOKENS_DYN, ROPE_HEAD_DIM], pl.BF16],
    hca_cmp_freqs_sin: pl.Tensor[[FWD_GROUP_TOKENS_DYN, ROPE_HEAD_DIM], pl.BF16],
    csa_cmp_freqs_cos: pl.Tensor[[FWD_GROUP_TOKENS_DYN, ROPE_HEAD_DIM], pl.BF16],
    csa_cmp_freqs_sin: pl.Tensor[[FWD_GROUP_TOKENS_DYN, ROPE_HEAD_DIM], pl.BF16],
    ori_block_table: pl.Tensor[[REQUESTS_DYN, SPARSE_ORI_MAX_BLOCKS], pl.INT32],
    hca_cmp_block_table: pl.Tensor[[REQUESTS_DYN, HCA_CMP_MAX_BLOCKS], pl.INT32],
    csa_cmp_block_table: pl.Tensor[[REQUESTS_DYN, CSA_CMP_MAX_BLOCKS], pl.INT32],
    idx_block_table: pl.Tensor[[REQUESTS_DYN, IDX_CACHE_MAX_BLOCKS], pl.INT32],
    ori_slot_mapping_full: pl.Tensor[[FWD_GROUP_TOKENS_DYN], pl.INT64],
    position_ids_local: pl.Tensor[[FWD_TOKENS_DYN], pl.INT32],
    position_ids_full: pl.Tensor[[FWD_GROUP_TOKENS_DYN], pl.INT32],
    input_ids: pl.Tensor[[FWD_TOKENS_DYN], pl.INT64],
    hca_cmp_slot_mapping_full: pl.Tensor[[FWD_GROUP_TOKENS_DYN], pl.INT64],
    hca_state_slot_mapping_full: pl.Tensor[[FWD_GROUP_TOKENS_DYN], pl.INT64],
    csa_cmp_slot_mapping_full: pl.Tensor[[FWD_GROUP_TOKENS_DYN], pl.INT64],
    csa_idx_slot_mapping_full: pl.Tensor[[FWD_GROUP_TOKENS_DYN], pl.INT64],
    csa_state_slot_mapping_full: pl.Tensor[[FWD_GROUP_TOKENS_DYN], pl.INT64],
    csa_inner_state_slot_mapping_full: pl.Tensor[[FWD_GROUP_TOKENS_DYN], pl.INT64],
    hc_ffn_fn: pl.Tensor[[FWD_NUM_LAYERS * MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[FWD_NUM_LAYERS * 3], pl.FP32],
    hc_ffn_base: pl.Tensor[[FWD_NUM_LAYERS * MIX_HC], pl.FP32],
    norm_w: pl.Tensor[[FWD_NUM_LAYERS * D], pl.BF16],
    gate_w: pl.Tensor[[FWD_NUM_LAYERS * N_EXPERTS_GLOBAL, D], pl.FP32],
    gate_bias: pl.Tensor[[FWD_NUM_LAYERS * N_EXPERTS_GLOBAL], pl.FP32],
    tid2eid: pl.Tensor[[FWD_NUM_LAYERS * VOCAB, TOPK], pl.INT32],
    routed_w1: pl.Tensor[[FWD_NUM_LAYERS * N_LOCAL, MOE_INTER, D], pl.INT8, pl.NZ],
    routed_w1_scale: pl.Tensor[[FWD_NUM_LAYERS * N_LOCAL, MOE_INTER], pl.FP32],
    routed_w3: pl.Tensor[[FWD_NUM_LAYERS * N_LOCAL, MOE_INTER, D], pl.INT8, pl.NZ],
    routed_w3_scale: pl.Tensor[[FWD_NUM_LAYERS * N_LOCAL, MOE_INTER], pl.FP32],
    routed_w2: pl.Tensor[[FWD_NUM_LAYERS * N_LOCAL, D, MOE_INTER], pl.INT8, pl.NZ],
    routed_w2_scale: pl.Tensor[[FWD_NUM_LAYERS * N_LOCAL, D], pl.FP32],
    shared_w1: pl.Tensor[[FWD_NUM_LAYERS, MOE_INTER, D], pl.INT8, pl.NZ],
    shared_w1_scale: pl.Tensor[[FWD_NUM_LAYERS * MOE_INTER], pl.FP32],
    shared_w3: pl.Tensor[[FWD_NUM_LAYERS, MOE_INTER, D], pl.INT8, pl.NZ],
    shared_w3_scale: pl.Tensor[[FWD_NUM_LAYERS * MOE_INTER], pl.FP32],
    shared_w2: pl.Tensor[[FWD_NUM_LAYERS, D, MOE_INTER], pl.INT8, pl.NZ],
    shared_w2_scale: pl.Tensor[[FWD_NUM_LAYERS * D], pl.FP32],
    hc_head_fn: pl.Tensor[[HC_MULT, HC_DIM], pl.FP32],
    hc_head_scale: pl.Tensor[[1], pl.FP32],
    hc_head_base: pl.Tensor[[HC_MULT], pl.FP32],
    final_norm_w: pl.Tensor[[D], pl.BF16],
    lm_head_weight: pl.Tensor[[VOCAB_PER_TP, D], pl.BF16, pl.NZ],
    logit_row_indices: pl.Tensor[[MAX_LOGIT_ROWS], pl.INT32],
    grammar_mask: pl.Tensor[[MAX_LOGIT_ROWS, GREEDY_GRID_ROWS, GRAMMAR_SEGMENT_WORDS], pl.INT16],
    # The Host binds the eight ordered windows for the selected expert backend.
    ep0: pld.DistributedTensor,
    ep1: pld.DistributedTensor,
    ep2: pld.DistributedTensor,
    ep3: pld.DistributedTensor,
    ep4: pld.DistributedTensor,
    ep5: pld.DistributedTensor,
    ep6: pld.DistributedTensor,
    ep7: pld.DistributedTensor,
    gather_window: pld.DistributedTensor[[PREFILL_GROUP_CAP, D], pl.BF16],
    gather_signal: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    o_proj_wo_a_window: pld.DistributedTensor[[O_PROJ_WO_A_WINDOW_ROWS, O_PROJ_WO_A_WINDOW_COLS], pl.BF16],
    o_proj_wo_b_window: pld.DistributedTensor[[O_PROJ_WO_B_WINDOW_ROWS, O_PROJ_WO_B_WINDOW_COLS], pl.INT8],
    o_proj_weight_ready: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    o_proj_weight_consumed: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    lm_head_hidden_window: pld.DistributedTensor[[GROUP_LOGIT_ROWS, D], pl.BF16],
    lm_head_hidden_done: pld.DistributedTensor[[LM_HEAD_TP_SIZE, 1], pl.INT32],
    lm_head_logits_window: pld.DistributedTensor[[MAX_LOGIT_ROWS, LM_HEAD_VOCAB], pl.FP32],
    lm_head_logits_done: pld.DistributedTensor[[LM_HEAD_TP_SIZE, 1], pl.INT32],
    eplb_mapping: pl.Tensor[[EPLB_BANK_ROWS, N_RANKS], pl.INT32],
    eplb_replicas: pl.Tensor[[EPLB_BANK_ROWS], pl.INT32],
    eplb_load: pl.Tensor[[EPLB_LAYERS, META_SLOTS], pl.INT32],
    eplb_control: pl.Tensor[[2], pl.INT32],
    kv_cache: pl.InOut[pl.Tensor[[FWD_ORI_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16]],
    hca_cmp_kv: pl.InOut[pl.Tensor[[FWD_HCA_CMP_BLOCK_NUM_DYN, HCA_CMP_STORAGE_BLOCK_SIZE, 1, HEAD_DIM], pl.BF16]],
    csa_cmp_kv: pl.InOut[pl.Tensor[[FWD_CSA_CMP_BLOCK_NUM_DYN, CSA_CMP_STORAGE_BLOCK_SIZE, 1, HEAD_DIM], pl.BF16]],
    hca_compress_state: pl.InOut[pl.Tensor[[FWD_HCA_STATE_BLOCK_NUM_DYN, HCA_STATE_BLOCK_SIZE, HCA_COMPRESS_STATE_DIM], pl.FP32]],
    csa_compress_state: pl.InOut[pl.Tensor[[FWD_CSA_STATE_BLOCK_NUM_DYN, CSA_STATE_BLOCK_SIZE, CSA_COMPRESS_STATE_DIM], pl.FP32]],
    csa_inner_compress_state: pl.InOut[pl.Tensor[[FWD_INNER_STATE_BLOCK_NUM_DYN, INNER_STATE_BLOCK_SIZE, CSA_INNER_COMPRESS_STATE_DIM], pl.FP32]],
    idx_kv_cache: pl.InOut[pl.Tensor[[FWD_IDX_BLOCK_NUM_DYN, CSA_CMP_STORAGE_BLOCK_SIZE, 1, IDX_HEAD_DIM], pl.INT8]],
    idx_kv_scale: pl.InOut[pl.Tensor[[FWD_IDX_BLOCK_NUM_DYN, CSA_CMP_STORAGE_BLOCK_SIZE, 1, 1], pl.FP32]],
    attn_stage: pl.InOut[pl.Tensor[[FWD_GROUP_TOKENS_DYN, HC_MULT, D], pl.FP32]],
    x_hc: pl.Out[pl.Tensor[[FWD_GROUP_TOKENS_DYN, HC_MULT, D], pl.FP32]],
    o_proj_wo_a_full: pl.Out[pl.Tensor[[O_PROJ_SCRATCH_GROUPS, O_PROJ_SCRATCH_RANK, O_PROJ_SCRATCH_INPUT], pl.BF16, pl.NZ]],
    o_proj_wo_b_full: pl.Out[pl.Tensor[[O_PROJ_SCRATCH_GROUPS, O_PROJ_SCRATCH_D, O_LORA], pl.INT8]],
    x_mixed: pl.Out[pl.Tensor[[FWD_GROUP_TOKENS_DYN, D], pl.BF16]],
    post_ffn: pl.Out[pl.Tensor[[FWD_GROUP_TOKENS_DYN, HC_MULT], pl.FP32]],
    comb_ffn: pl.Out[pl.Tensor[[FWD_GROUP_TOKENS_DYN, HC_MULT * HC_MULT], pl.FP32]],
    ffn_out: pl.Out[pl.Tensor[[FWD_TOKENS_DYN, D], pl.BF16]],
    dspark_target_hidden: pl.Out[pl.Tensor[[FWD_TOKENS_DYN, MAIN_HIDDEN_DIM], pl.BF16]],
    x_out: pl.Out[pl.Tensor[[FWD_GROUP_TOKENS_DYN, D], pl.BF16]],
    logits: pl.Out[pl.Tensor[[MAX_LOGIT_ROWS, LM_HEAD_VOCAB], pl.FP32]],
    sampled_ids: pl.Out[pl.Tensor[[MAX_LOGIT_ROWS, SAMPLED_IDS_PAD], pl.INT32]],
    my_rank: pl.Scalar[pl.INT32],
) -> None:
    """Run prefill; a zero query_start_loc terminal marks an empty DP group.

    Query boundaries must agree across each TP/CP group. Empty groups retain
    the physical token shape and participate in every EP MoE wave.
    """
    if MOONEP_ENABLED:
        moonep_hist = ep0
        moonep_x = ep1
        moonep_y = ep2
        moonep_signals = ep3
        moonep_slot_w13 = ep4
        moonep_slot_scales = ep5
        moonep_slot_w2 = ep6
        moonep_resident_table = ep7
    else:
        recv_meta = ep0
        recv_x = ep1
        recv_aux = ep2
        arrived = ep3
        data_arrived = ep4
        routed_y_buf = ep5
        combine_arrived = ep6
        stage_done = ep7

    x_hc.bind_dynamic(0, FWD_GROUP_TOKENS_DYN)
    query_start_loc.bind_dynamic(0, QUERY_START_LOC_DYN)
    state_checkpoint_ends.bind_dynamic(0, REQUESTS_DYN)
    state_checkpoint_ends.bind_dynamic(1, CHECKPOINT_TILES_DYN)
    hca_compress_state_block_table.bind_dynamic(0, REQUESTS_DYN)
    csa_compress_state_block_table.bind_dynamic(0, REQUESTS_DYN)
    csa_inner_compress_state_block_table.bind_dynamic(0, REQUESTS_DYN)
    ori_block_table.bind_dynamic(0, REQUESTS_DYN)
    hca_cmp_block_table.bind_dynamic(0, REQUESTS_DYN)
    csa_cmp_block_table.bind_dynamic(0, REQUESTS_DYN)
    idx_block_table.bind_dynamic(0, REQUESTS_DYN)
    dspark_target_hidden.bind_dynamic(0, FWD_TOKENS_DYN)
    x_out.bind_dynamic(0, FWD_GROUP_TOKENS_DYN)
    attn_stage.bind_dynamic(0, FWD_GROUP_TOKENS_DYN)
    x_mixed.bind_dynamic(0, FWD_GROUP_TOKENS_DYN)
    post_ffn.bind_dynamic(0, FWD_GROUP_TOKENS_DYN)
    comb_ffn.bind_dynamic(0, FWD_GROUP_TOKENS_DYN)
    ffn_out.bind_dynamic(0, FWD_TOKENS_DYN)
    swa_freqs_cos.bind_dynamic(0, FWD_GROUP_TOKENS_DYN)
    swa_freqs_sin.bind_dynamic(0, FWD_GROUP_TOKENS_DYN)
    compressed_freqs_cos.bind_dynamic(0, FWD_GROUP_TOKENS_DYN)
    compressed_freqs_sin.bind_dynamic(0, FWD_GROUP_TOKENS_DYN)
    hca_cmp_freqs_cos.bind_dynamic(0, FWD_GROUP_TOKENS_DYN)
    hca_cmp_freqs_sin.bind_dynamic(0, FWD_GROUP_TOKENS_DYN)
    csa_cmp_freqs_cos.bind_dynamic(0, FWD_GROUP_TOKENS_DYN)
    csa_cmp_freqs_sin.bind_dynamic(0, FWD_GROUP_TOKENS_DYN)
    position_ids_local.bind_dynamic(0, FWD_TOKENS_DYN)
    input_ids.bind_dynamic(0, FWD_TOKENS_DYN)
    ori_slot_mapping_full.bind_dynamic(0, FWD_GROUP_TOKENS_DYN)
    position_ids_full.bind_dynamic(0, FWD_GROUP_TOKENS_DYN)
    hca_cmp_slot_mapping_full.bind_dynamic(0, FWD_GROUP_TOKENS_DYN)
    hca_state_slot_mapping_full.bind_dynamic(0, FWD_GROUP_TOKENS_DYN)
    csa_cmp_slot_mapping_full.bind_dynamic(0, FWD_GROUP_TOKENS_DYN)
    csa_idx_slot_mapping_full.bind_dynamic(0, FWD_GROUP_TOKENS_DYN)
    csa_state_slot_mapping_full.bind_dynamic(0, FWD_GROUP_TOKENS_DYN)
    csa_inner_state_slot_mapping_full.bind_dynamic(0, FWD_GROUP_TOKENS_DYN)
    group_base = my_rank // TP_SIZE * TP_SIZE
    tp_rank = my_rank % TP_SIZE
    local_tokens = pl.tensor.dim(position_ids_local, 0)
    group_rows = pl.tensor.dim(x_hc, 0)
    local_start = pl.cast(tp_rank, pl.INDEX) * pl.cast(local_tokens, pl.INDEX)
    request_count = pl.tensor.dim(query_start_loc, 0) - 1
    # Query boundaries must agree across the TP/CP group.
    group_tokens = pl.read(query_start_loc, [request_count])
    # CP-local row offset, used to keep padded rows out of EPLB routing.
    group_local_base = pl.cast(local_start, pl.INT32)
    local_request_ids = pl.create_tensor([local_tokens], dtype=pl.INT32)
    lower_local_request_ids(query_start_loc, local_request_ids, tp_rank * local_tokens)
    hca_request_ranges = pl.create_tensor([request_count, HCA_REQUEST_RANGE_WORDS], dtype=pl.INT32)
    hca_request_ranges = prepare_hca_query_ranges(local_request_ids, hca_request_ranges)
    ori_block_num = pl.tensor.dim(kv_cache, 0) // FWD_NUM_LAYERS
    hca_cmp_block_num = pl.tensor.dim(hca_cmp_kv, 0) // HCA_NUM_LAYERS
    csa_cmp_block_num = pl.tensor.dim(csa_cmp_kv, 0) // CSA_NUM_LAYERS
    hca_state_block_num = pl.tensor.dim(hca_compress_state, 0) // HCA_NUM_LAYERS
    csa_state_block_num = pl.tensor.dim(csa_compress_state, 0) // CSA_NUM_LAYERS
    inner_state_block_num = pl.tensor.dim(csa_inner_compress_state, 0) // CSA_NUM_LAYERS
    idx_block_num = pl.tensor.dim(idx_kv_cache, 0) // CSA_NUM_LAYERS

    stage_token = pl.create_tensor([1], dtype=pl.INT32)
    layer_completion = pl.create_tensor([1], dtype=pl.INT32)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_fwd_order_state_init"):
        pl.write(stage_token, [0], pl.cast(0, pl.INT32))
        pl.write(layer_completion, [0], pl.cast(0, pl.INT32))

    # Layer-shared cache publication plans.
    csa_plan = pl.create_tensor([1], dtype=pl.INT32)
    with pl.scope():
        prepare_csa_compact_plan(
            local_tokens, query_start_loc, state_checkpoint_ends, position_ids_full, ori_slot_mapping_full,
            csa_cmp_slot_mapping_full, csa_idx_slot_mapping_full, csa_state_slot_mapping_full,
            csa_inner_state_slot_mapping_full, csa_plan,
        )
    hca_plan = pl.create_tensor([1], dtype=pl.INT32)
    with pl.scope():
        prepare_hca_owner_plan(
            local_tokens, query_start_loc, state_checkpoint_ends, position_ids_full,
            ori_slot_mapping_full, hca_cmp_slot_mapping_full, hca_state_slot_mapping_full, hca_plan,
        )

    csa_swa_indices, csa_valid_block_mask = prepare_csa_sparse_indices(
        position_ids_local, local_request_ids, ori_block_table, local_tokens, group_tokens,
    )

    # Query frequencies are shared by layer kind for this forward.
    swa_inverse, swa_swap_idx, swa_rope_ready = prepare_sparse_attn_rope(
        swa_freqs_cos, swa_freqs_sin, local_start, local_tokens, group_tokens,
    )
    compressed_inverse, compressed_swap_idx, compressed_rope_ready = prepare_sparse_attn_rope(
        compressed_freqs_cos, compressed_freqs_sin, local_start, local_tokens, group_tokens,
    )

    # CSA and HCA use the same forward frequencies for the local physical rows.
    compressed_q_cos, compressed_q_sin, compressed_q_swap = prepare_prefill_query_rope(
        compressed_freqs_cos, compressed_freqs_sin, local_start, local_tokens, group_tokens,
    )
    csa_idx_cos, csa_idx_sin = prepare_csa_indexer_rope(
        compressed_freqs_cos, compressed_freqs_sin, local_start, local_tokens, group_tokens,
    )

    # Local HC state and FFN coefficient views.
    hc_elements_local = local_tokens * HC_MULT * D
    hidden_elements_local = local_tokens * D
    post_elements_local = local_tokens * HC_MULT
    comb_elements_local = local_tokens * HC_MULT * HC_MULT
    x_hc_rows_local = pl.slice(x_hc, [local_tokens, HC_MULT, D], [local_start, 0, 0])
    x_hc_flat_local = pl.reshape(x_hc_rows_local, [hc_elements_local])
    x_hc_local = pl.reshape(x_hc_flat_local, [local_tokens, HC_MULT, D])
    _expand_prefill_hc(embedding, x_hc_local, local_start, local_tokens, group_tokens)

    attn_stage_rows_local = pl.slice(attn_stage, [local_tokens, HC_MULT, D], [local_start, 0, 0])
    attn_stage_flat_local = pl.reshape(attn_stage_rows_local, [hc_elements_local])
    attn_stage_local = pl.reshape(attn_stage_flat_local, [local_tokens, HC_MULT, D])
    x_mixed_rows_local = pl.slice(x_mixed, [local_tokens, D], [local_start, 0])
    x_mixed_flat_local = pl.reshape(x_mixed_rows_local, [hidden_elements_local])
    x_mixed_local = pl.reshape(x_mixed_flat_local, [local_tokens, D])
    post_ffn_rows_local = pl.slice(post_ffn, [local_tokens, HC_MULT], [local_start, 0])
    post_ffn_flat_local = pl.reshape(post_ffn_rows_local, [post_elements_local])
    post_ffn_local = pl.reshape(post_ffn_flat_local, [local_tokens, HC_MULT])
    comb_ffn_rows_local = pl.slice(comb_ffn, [local_tokens, HC_MULT * HC_MULT], [local_start, 0])
    comb_ffn_flat_local = pl.reshape(comb_ffn_rows_local, [comb_elements_local])
    comb_ffn_local = pl.reshape(comb_ffn_flat_local, [local_tokens, HC_MULT * HC_MULT])

    # Layer 0: SWA.
    with pl.scope():
        layer_l0 = pl.const(0, pl.INT32)
        mix_start_l0 = layer_l0 * MIX_HC
        scale_start_l0 = layer_l0 * 3
        d_start_l0 = layer_l0 * D
        q_lora_start_l0 = layer_l0 * Q_LORA
        q_head_start_l0 = layer_l0 * H * HEAD_DIM
        head_dim_start_l0 = layer_l0 * HEAD_DIM
        attn_head_start_l0 = layer_l0 * H
        o_proj_group_start_l0 = layer_l0 * O_PROJ_LOCAL_GROUPS
        expert_start_l0 = layer_l0 * N_EXPERTS_GLOBAL
        vocab_start_l0 = layer_l0 * VOCAB
        local_expert_start_l0 = layer_l0 * N_LOCAL
        moe_start_l0 = layer_l0 * MOE_INTER

        hc_attn_fn_l0 = pl.slice(hc_attn_fn, [MIX_HC, HC_DIM], [mix_start_l0, 0])
        hc_attn_scale_l0 = pl.slice(hc_attn_scale, [3], [scale_start_l0])
        hc_attn_base_l0 = pl.slice(hc_attn_base, [MIX_HC], [mix_start_l0])
        attn_norm_w_l0 = pl.slice(attn_norm_w, [D], [d_start_l0])
        wq_a_l0 = wq_a[layer_l0]
        wq_b_l0 = wq_b[layer_l0]
        wq_b_scale_l0 = pl.slice(wq_b_scale, [H * HEAD_DIM], [q_head_start_l0])
        wkv_l0 = pl.slice(wkv, [D, HEAD_DIM], [d_start_l0, 0])
        gamma_cq_l0 = pl.slice(gamma_cq, [Q_LORA], [q_lora_start_l0])
        gamma_ckv_l0 = pl.slice(gamma_ckv, [HEAD_DIM], [head_dim_start_l0])
        kv_cache_l0 = pl.slice(kv_cache, [ori_block_num, BLOCK_SIZE, 1, HEAD_DIM], [layer_l0 * ori_block_num, 0, 0, 0])
        attn_sink_l0 = pl.slice(attn_sink, [H], [attn_head_start_l0])
        wo_a_l0 = pl.slice(wo_a, [O_PROJ_LOCAL_GROUPS, O_LORA, O_GROUP_IN], [o_proj_group_start_l0, 0, 0])
        wo_b_l0 = pl.slice(wo_b, [O_PROJ_LOCAL_GROUPS, D, O_LORA], [o_proj_group_start_l0, 0, 0])
        wo_b_scale_l0 = pl.slice(wo_b_scale, [D], [d_start_l0])

        hc_ffn_fn_l0 = pl.slice(hc_ffn_fn, [MIX_HC, HC_DIM], [mix_start_l0, 0])
        hc_ffn_scale_l0 = pl.slice(hc_ffn_scale, [3], [scale_start_l0])
        hc_ffn_base_l0 = pl.slice(hc_ffn_base, [MIX_HC], [mix_start_l0])
        norm_w_l0 = pl.slice(norm_w, [D], [d_start_l0])
        gate_w_l0 = pl.slice(gate_w, [N_EXPERTS_GLOBAL, D], [expert_start_l0, 0])
        gate_bias_l0 = pl.slice(gate_bias, [N_EXPERTS_GLOBAL], [expert_start_l0])
        tid2eid_l0 = pl.slice(tid2eid, [VOCAB, TOPK], [vocab_start_l0, 0])
        routed_w1_l0 = pl.slice(routed_w1, [N_LOCAL, MOE_INTER, D], [local_expert_start_l0, 0, 0])
        routed_w1_scale_l0 = pl.slice(routed_w1_scale, [N_LOCAL, MOE_INTER], [local_expert_start_l0, 0])
        routed_w3_l0 = pl.slice(routed_w3, [N_LOCAL, MOE_INTER, D], [local_expert_start_l0, 0, 0])
        routed_w3_scale_l0 = pl.slice(routed_w3_scale, [N_LOCAL, MOE_INTER], [local_expert_start_l0, 0])
        routed_w2_l0 = pl.slice(routed_w2, [N_LOCAL, D, MOE_INTER], [local_expert_start_l0, 0, 0])
        routed_w2_scale_l0 = pl.slice(routed_w2_scale, [N_LOCAL, D], [local_expert_start_l0, 0])
        shared_w1_l0 = shared_w1[layer_l0]
        shared_w1_scale_l0 = pl.slice(shared_w1_scale, [MOE_INTER], [moe_start_l0])
        shared_w3_l0 = shared_w3[layer_l0]
        shared_w3_scale_l0 = pl.slice(shared_w3_scale, [MOE_INTER], [moe_start_l0])
        shared_w2_l0 = shared_w2[layer_l0]
        shared_w2_scale_l0 = pl.slice(shared_w2_scale, [D], [d_start_l0])

        with pl.scope():
            attn_stage_step = attn_stage_local
            gather_signal_step = gather_signal
            o_proj_wo_b_full_step = o_proj_wo_b_full
            if group_tokens > 0:
                wo_a_nz_step = pl.create_tensor([O_PROJ_SCRATCH_GROUPS, O_PROJ_SCRATCH_RANK, O_PROJ_SCRATCH_INPUT], dtype=pl.BF16, layout=pl.NZ)
                prefill_attention_swa_cp_local(
                    x_hc_local,
                    hc_attn_fn_l0, hc_attn_scale_l0, hc_attn_base_l0,
                    attn_norm_w_l0, wq_a_l0, wq_b_l0, wq_b_scale_l0,
                    wkv_l0, gamma_cq_l0, gamma_ckv_l0,
                    swa_freqs_cos, swa_freqs_sin,
                    kv_cache_l0, ori_block_table, ori_slot_mapping_full,
                    position_ids_local, position_ids_full, local_request_ids,
                    attn_sink_l0, wo_a_l0, wo_b_l0, wo_b_scale_l0,
                    wo_a_nz_step, o_proj_wo_b_full_step,
                    attn_stage_step,
                    gather_window, gather_signal_step,
                    o_proj_wo_a_window, o_proj_wo_b_window,
                    o_proj_weight_ready, o_proj_weight_consumed,
                    layer_completion,
                    group_base, tp_rank, layer_l0 + pl.const(1, pl.INT32),
                    swa_inverse, swa_swap_idx, swa_rope_ready,
                )

        with pl.scope():
            if MOONEP_ENABLED:
                prefill_moonep_local(
                    attn_stage_local,
                    hc_ffn_fn_l0, hc_ffn_scale_l0, hc_ffn_base_l0,
                    norm_w_l0, gate_w_l0, gate_bias_l0, tid2eid_l0, input_ids,
                    routed_w1_l0, routed_w1_scale_l0, routed_w3_l0, routed_w3_scale_l0,
                    routed_w2_l0, routed_w2_scale_l0,
                    shared_w1_l0, shared_w1_scale_l0, shared_w3_l0, shared_w3_scale_l0,
                    shared_w2_l0, shared_w2_scale_l0,
                    x_hc_local, x_mixed_local, post_ffn_local, comb_ffn_local, ffn_out,
                    moonep_hist, moonep_x, moonep_y, moonep_signals,
                    moonep_slot_w13, moonep_slot_scales, moonep_slot_w2, moonep_resident_table,
                    stage_token, layer_completion,
                    layer_l0, my_rank, group_tokens, group_local_base,
                )
            else:
                prefill_moe_local(
                    attn_stage_local,
                    hc_ffn_fn_l0, hc_ffn_scale_l0, hc_ffn_base_l0,
                    norm_w_l0, gate_w_l0, gate_bias_l0, tid2eid_l0, input_ids,
                    routed_w1_l0, routed_w1_scale_l0, routed_w3_l0, routed_w3_scale_l0,
                    routed_w2_l0, routed_w2_scale_l0,
                    shared_w1_l0, shared_w1_scale_l0, shared_w3_l0, shared_w3_scale_l0,
                    shared_w2_l0, shared_w2_scale_l0,
                    x_hc_local, x_mixed_local, post_ffn_local, comb_ffn_local, ffn_out,
                    recv_meta, recv_x, recv_aux, arrived, data_arrived,
                    routed_y_buf, combine_arrived, stage_done,
                    stage_token, layer_completion,
                    eplb_mapping, eplb_replicas, eplb_load, eplb_control,
                    layer_l0, my_rank, group_tokens, group_local_base,
                )

    # Layer 1: SWA.
    with pl.scope():
        layer_l1 = pl.const(1, pl.INT32)
        mix_start_l1 = layer_l1 * MIX_HC
        scale_start_l1 = layer_l1 * 3
        d_start_l1 = layer_l1 * D
        q_lora_start_l1 = layer_l1 * Q_LORA
        q_head_start_l1 = layer_l1 * H * HEAD_DIM
        head_dim_start_l1 = layer_l1 * HEAD_DIM
        attn_head_start_l1 = layer_l1 * H
        o_proj_group_start_l1 = layer_l1 * O_PROJ_LOCAL_GROUPS
        expert_start_l1 = layer_l1 * N_EXPERTS_GLOBAL
        vocab_start_l1 = layer_l1 * VOCAB
        local_expert_start_l1 = layer_l1 * N_LOCAL
        moe_start_l1 = layer_l1 * MOE_INTER

        hc_attn_fn_l1 = pl.slice(hc_attn_fn, [MIX_HC, HC_DIM], [mix_start_l1, 0])
        hc_attn_scale_l1 = pl.slice(hc_attn_scale, [3], [scale_start_l1])
        hc_attn_base_l1 = pl.slice(hc_attn_base, [MIX_HC], [mix_start_l1])
        attn_norm_w_l1 = pl.slice(attn_norm_w, [D], [d_start_l1])
        wq_a_l1 = wq_a[layer_l1]
        wq_b_l1 = wq_b[layer_l1]
        wq_b_scale_l1 = pl.slice(wq_b_scale, [H * HEAD_DIM], [q_head_start_l1])
        wkv_l1 = pl.slice(wkv, [D, HEAD_DIM], [d_start_l1, 0])
        gamma_cq_l1 = pl.slice(gamma_cq, [Q_LORA], [q_lora_start_l1])
        gamma_ckv_l1 = pl.slice(gamma_ckv, [HEAD_DIM], [head_dim_start_l1])
        kv_cache_l1 = pl.slice(kv_cache, [ori_block_num, BLOCK_SIZE, 1, HEAD_DIM], [layer_l1 * ori_block_num, 0, 0, 0])
        attn_sink_l1 = pl.slice(attn_sink, [H], [attn_head_start_l1])
        wo_a_l1 = pl.slice(wo_a, [O_PROJ_LOCAL_GROUPS, O_LORA, O_GROUP_IN], [o_proj_group_start_l1, 0, 0])
        wo_b_l1 = pl.slice(wo_b, [O_PROJ_LOCAL_GROUPS, D, O_LORA], [o_proj_group_start_l1, 0, 0])
        wo_b_scale_l1 = pl.slice(wo_b_scale, [D], [d_start_l1])

        hc_ffn_fn_l1 = pl.slice(hc_ffn_fn, [MIX_HC, HC_DIM], [mix_start_l1, 0])
        hc_ffn_scale_l1 = pl.slice(hc_ffn_scale, [3], [scale_start_l1])
        hc_ffn_base_l1 = pl.slice(hc_ffn_base, [MIX_HC], [mix_start_l1])
        norm_w_l1 = pl.slice(norm_w, [D], [d_start_l1])
        gate_w_l1 = pl.slice(gate_w, [N_EXPERTS_GLOBAL, D], [expert_start_l1, 0])
        gate_bias_l1 = pl.slice(gate_bias, [N_EXPERTS_GLOBAL], [expert_start_l1])
        tid2eid_l1 = pl.slice(tid2eid, [VOCAB, TOPK], [vocab_start_l1, 0])
        routed_w1_l1 = pl.slice(routed_w1, [N_LOCAL, MOE_INTER, D], [local_expert_start_l1, 0, 0])
        routed_w1_scale_l1 = pl.slice(routed_w1_scale, [N_LOCAL, MOE_INTER], [local_expert_start_l1, 0])
        routed_w3_l1 = pl.slice(routed_w3, [N_LOCAL, MOE_INTER, D], [local_expert_start_l1, 0, 0])
        routed_w3_scale_l1 = pl.slice(routed_w3_scale, [N_LOCAL, MOE_INTER], [local_expert_start_l1, 0])
        routed_w2_l1 = pl.slice(routed_w2, [N_LOCAL, D, MOE_INTER], [local_expert_start_l1, 0, 0])
        routed_w2_scale_l1 = pl.slice(routed_w2_scale, [N_LOCAL, D], [local_expert_start_l1, 0])
        shared_w1_l1 = shared_w1[layer_l1]
        shared_w1_scale_l1 = pl.slice(shared_w1_scale, [MOE_INTER], [moe_start_l1])
        shared_w3_l1 = shared_w3[layer_l1]
        shared_w3_scale_l1 = pl.slice(shared_w3_scale, [MOE_INTER], [moe_start_l1])
        shared_w2_l1 = shared_w2[layer_l1]
        shared_w2_scale_l1 = pl.slice(shared_w2_scale, [D], [d_start_l1])

        with pl.scope():
            attn_stage_step = attn_stage_local
            gather_signal_step = gather_signal
            o_proj_wo_b_full_step = o_proj_wo_b_full
            if group_tokens > 0:
                wo_a_nz_step = pl.create_tensor([O_PROJ_SCRATCH_GROUPS, O_PROJ_SCRATCH_RANK, O_PROJ_SCRATCH_INPUT], dtype=pl.BF16, layout=pl.NZ)
                prefill_attention_swa_cp_local(
                    x_hc_local,
                    hc_attn_fn_l1, hc_attn_scale_l1, hc_attn_base_l1,
                    attn_norm_w_l1, wq_a_l1, wq_b_l1, wq_b_scale_l1,
                    wkv_l1, gamma_cq_l1, gamma_ckv_l1,
                    swa_freqs_cos, swa_freqs_sin,
                    kv_cache_l1, ori_block_table, ori_slot_mapping_full,
                    position_ids_local, position_ids_full, local_request_ids,
                    attn_sink_l1, wo_a_l1, wo_b_l1, wo_b_scale_l1,
                    wo_a_nz_step, o_proj_wo_b_full_step,
                    attn_stage_step,
                    gather_window, gather_signal_step,
                    o_proj_wo_a_window, o_proj_wo_b_window,
                    o_proj_weight_ready, o_proj_weight_consumed,
                    layer_completion,
                    group_base, tp_rank, layer_l1 + pl.const(1, pl.INT32),
                    swa_inverse, swa_swap_idx, swa_rope_ready,
                )

        with pl.scope():
            if MOONEP_ENABLED:
                prefill_moonep_local(
                    attn_stage_local,
                    hc_ffn_fn_l1, hc_ffn_scale_l1, hc_ffn_base_l1,
                    norm_w_l1, gate_w_l1, gate_bias_l1, tid2eid_l1, input_ids,
                    routed_w1_l1, routed_w1_scale_l1, routed_w3_l1, routed_w3_scale_l1,
                    routed_w2_l1, routed_w2_scale_l1,
                    shared_w1_l1, shared_w1_scale_l1, shared_w3_l1, shared_w3_scale_l1,
                    shared_w2_l1, shared_w2_scale_l1,
                    x_hc_local, x_mixed_local, post_ffn_local, comb_ffn_local, ffn_out,
                    moonep_hist, moonep_x, moonep_y, moonep_signals,
                    moonep_slot_w13, moonep_slot_scales, moonep_slot_w2, moonep_resident_table,
                    stage_token, layer_completion,
                    layer_l1, my_rank, group_tokens, group_local_base,
                )
            else:
                prefill_moe_local(
                    attn_stage_local,
                    hc_ffn_fn_l1, hc_ffn_scale_l1, hc_ffn_base_l1,
                    norm_w_l1, gate_w_l1, gate_bias_l1, tid2eid_l1, input_ids,
                    routed_w1_l1, routed_w1_scale_l1, routed_w3_l1, routed_w3_scale_l1,
                    routed_w2_l1, routed_w2_scale_l1,
                    shared_w1_l1, shared_w1_scale_l1, shared_w3_l1, shared_w3_scale_l1,
                    shared_w2_l1, shared_w2_scale_l1,
                    x_hc_local, x_mixed_local, post_ffn_local, comb_ffn_local, ffn_out,
                    recv_meta, recv_x, recv_aux, arrived, data_arrived,
                    routed_y_buf, combine_arrived, stage_done,
                    stage_token, layer_completion,
                    eplb_mapping, eplb_replicas, eplb_load, eplb_control,
                    layer_l1, my_rank, group_tokens, group_local_base,
                )

    target_l41_start = pl.cast(local_tokens, pl.INDEX)
    target_hc_rows = 2 * local_tokens
    target_hc_stack = pl.create_tensor([target_hc_rows, HC_MULT, D], dtype=pl.FP32)

    csa_compact = pl.read(csa_plan, [0])
    hca_owner = pl.read(hca_plan, [0])

    # Layers 2-41: CSA/HCA pairs.
    for pair_order in pl.range(HCA_NUM_LAYERS):
        attention_order = pl.cast(pair_order, pl.INT32)

        with pl.scope():
            csa_layer = attention_order * 2 + pl.const(2, pl.INT32)
            mix_start_csa = csa_layer * MIX_HC
            scale_start_csa = csa_layer * 3
            d_start_csa = csa_layer * D
            q_lora_start_csa = csa_layer * Q_LORA
            q_head_start_csa = csa_layer * H * HEAD_DIM
            head_dim_start_csa = csa_layer * HEAD_DIM
            attn_head_start_csa = csa_layer * H
            o_proj_group_start_csa = csa_layer * O_PROJ_LOCAL_GROUPS
            expert_start_csa = csa_layer * N_EXPERTS_GLOBAL
            vocab_start_csa = csa_layer * VOCAB
            local_expert_start_csa = csa_layer * N_LOCAL
            moe_start_csa = csa_layer * MOE_INTER

            hc_attn_fn_csa = pl.slice(hc_attn_fn, [MIX_HC, HC_DIM], [mix_start_csa, 0])
            hc_attn_scale_csa = pl.slice(hc_attn_scale, [3], [scale_start_csa])
            hc_attn_base_csa = pl.slice(hc_attn_base, [MIX_HC], [mix_start_csa])
            attn_norm_w_csa = pl.slice(attn_norm_w, [D], [d_start_csa])
            wq_a_csa = wq_a[csa_layer]
            wq_b_csa = wq_b[csa_layer]
            wq_b_scale_csa = pl.slice(wq_b_scale, [H * HEAD_DIM], [q_head_start_csa])
            wkv_csa = pl.slice(wkv, [D, HEAD_DIM], [d_start_csa, 0])
            gamma_cq_csa = pl.slice(gamma_cq, [Q_LORA], [q_lora_start_csa])
            gamma_ckv_csa = pl.slice(gamma_ckv, [HEAD_DIM], [head_dim_start_csa])
            kv_cache_csa = pl.slice(kv_cache, [ori_block_num, BLOCK_SIZE, 1, HEAD_DIM], [csa_layer * ori_block_num, 0, 0, 0])
            attn_sink_csa = pl.slice(attn_sink, [H], [attn_head_start_csa])
            wo_a_csa = pl.slice(wo_a, [O_PROJ_LOCAL_GROUPS, O_LORA, O_GROUP_IN], [o_proj_group_start_csa, 0, 0])
            wo_b_csa = pl.slice(wo_b, [O_PROJ_LOCAL_GROUPS, D, O_LORA], [o_proj_group_start_csa, 0, 0])
            wo_b_scale_csa = pl.slice(wo_b_scale, [D], [d_start_csa])

            hc_ffn_fn_csa = pl.slice(hc_ffn_fn, [MIX_HC, HC_DIM], [mix_start_csa, 0])
            hc_ffn_scale_csa = pl.slice(hc_ffn_scale, [3], [scale_start_csa])
            hc_ffn_base_csa = pl.slice(hc_ffn_base, [MIX_HC], [mix_start_csa])
            norm_w_csa = pl.slice(norm_w, [D], [d_start_csa])
            gate_w_csa = pl.slice(gate_w, [N_EXPERTS_GLOBAL, D], [expert_start_csa, 0])
            gate_bias_csa = pl.slice(gate_bias, [N_EXPERTS_GLOBAL], [expert_start_csa])
            tid2eid_csa = pl.slice(tid2eid, [VOCAB, TOPK], [vocab_start_csa, 0])
            routed_w1_csa = pl.slice(routed_w1, [N_LOCAL, MOE_INTER, D], [local_expert_start_csa, 0, 0])
            routed_w1_scale_csa = pl.slice(routed_w1_scale, [N_LOCAL, MOE_INTER], [local_expert_start_csa, 0])
            routed_w3_csa = pl.slice(routed_w3, [N_LOCAL, MOE_INTER, D], [local_expert_start_csa, 0, 0])
            routed_w3_scale_csa = pl.slice(routed_w3_scale, [N_LOCAL, MOE_INTER], [local_expert_start_csa, 0])
            routed_w2_csa = pl.slice(routed_w2, [N_LOCAL, D, MOE_INTER], [local_expert_start_csa, 0, 0])
            routed_w2_scale_csa = pl.slice(routed_w2_scale, [N_LOCAL, D], [local_expert_start_csa, 0])
            shared_w1_csa = shared_w1[csa_layer]
            shared_w1_scale_csa = pl.slice(shared_w1_scale, [MOE_INTER], [moe_start_csa])
            shared_w3_csa = shared_w3[csa_layer]
            shared_w3_scale_csa = pl.slice(shared_w3_scale, [MOE_INTER], [moe_start_csa])
            shared_w2_csa = shared_w2[csa_layer]
            shared_w2_scale_csa = pl.slice(shared_w2_scale, [D], [d_start_csa])

            csa_compress_start_csa = attention_order * CSA_MAIN_OUT_DIM
            csa_ape_start_csa = attention_order * CSA_COMPRESS_RATIO
            csa_norm_start_csa = attention_order * HEAD_DIM
            csa_idx_head_start_csa = attention_order * IDX_HEAD_DIM
            csa_idx_q_lora_start_csa = attention_order * Q_LORA
            csa_idx_q_head_start_csa = attention_order * IDX_N_HEADS * IDX_HEAD_DIM
            csa_inner_start_csa = attention_order * INNER_OUT_DIM
            csa_state_start_csa = attention_order * csa_state_block_num
            csa_inner_state_start_csa = attention_order * inner_state_block_num
            csa_cmp_start_csa = attention_order * csa_cmp_block_num
            csa_idx_start_csa = attention_order * idx_block_num

            csa_cmp_wkv_csa = pl.slice(csa_cmp_wkv, [CSA_MAIN_OUT_DIM, D], [csa_compress_start_csa, 0])
            csa_cmp_wgate_csa = pl.slice(csa_cmp_wgate, [CSA_MAIN_OUT_DIM, D], [csa_compress_start_csa, 0])
            csa_cmp_ape_csa = pl.slice(csa_cmp_ape, [CSA_COMPRESS_RATIO, CSA_MAIN_OUT_DIM], [csa_ape_start_csa, 0])
            csa_cmp_norm_w_csa = pl.slice(csa_cmp_norm_w, [HEAD_DIM], [csa_norm_start_csa])
            csa_compress_state_csa = pl.slice(
                csa_compress_state,
                [csa_state_block_num, CSA_STATE_BLOCK_SIZE, CSA_COMPRESS_STATE_DIM],
                [csa_state_start_csa, 0, 0],
            )
            csa_hadamard_idx_csa = pl.slice(csa_hadamard_idx, [IDX_HEAD_DIM, IDX_HEAD_DIM], [csa_idx_head_start_csa, 0])
            csa_idx_wq_b_csa = pl.slice(csa_idx_wq_b, [Q_LORA, IDX_N_HEADS * IDX_HEAD_DIM], [csa_idx_q_lora_start_csa, 0])
            csa_idx_wq_b_scale_csa = pl.slice(csa_idx_wq_b_scale, [IDX_N_HEADS * IDX_HEAD_DIM], [csa_idx_q_head_start_csa])
            csa_weights_proj_csa = csa_weights_proj[attention_order]
            csa_inner_wkv_csa = pl.slice(csa_inner_wkv, [INNER_OUT_DIM, D], [csa_inner_start_csa, 0])
            csa_inner_wgate_csa = pl.slice(csa_inner_wgate, [INNER_OUT_DIM, D], [csa_inner_start_csa, 0])
            csa_inner_ape_csa = pl.slice(csa_inner_ape, [CSA_COMPRESS_RATIO, INNER_OUT_DIM], [csa_ape_start_csa, 0])
            csa_inner_norm_w_csa = pl.slice(csa_inner_norm_w, [IDX_HEAD_DIM], [csa_idx_head_start_csa])
            csa_inner_compress_state_csa = pl.slice(
                csa_inner_compress_state,
                [inner_state_block_num, INNER_STATE_BLOCK_SIZE, CSA_INNER_COMPRESS_STATE_DIM],
                [csa_inner_state_start_csa, 0, 0],
            )
            csa_cmp_kv_csa = pl.slice(
                csa_cmp_kv,
                [csa_cmp_block_num, CSA_CMP_STORAGE_BLOCK_SIZE, 1, HEAD_DIM],
                [csa_cmp_start_csa, 0, 0, 0],
            )
            idx_kv_cache_csa = pl.slice(
                idx_kv_cache,
                [idx_block_num, CSA_CMP_STORAGE_BLOCK_SIZE, 1, IDX_HEAD_DIM],
                [csa_idx_start_csa, 0, 0, 0],
            )
            idx_kv_scale_csa = pl.slice(
                idx_kv_scale,
                [idx_block_num, CSA_CMP_STORAGE_BLOCK_SIZE, 1, 1],
                [csa_idx_start_csa, 0, 0, 0],
            )

            with pl.scope():
                attn_stage_step = attn_stage_local
                gather_signal_step = gather_signal
                o_proj_wo_b_full_step = o_proj_wo_b_full
                if group_tokens > 0:
                    wo_a_nz_step = pl.create_tensor([O_PROJ_SCRATCH_GROUPS, O_PROJ_SCRATCH_RANK, O_PROJ_SCRATCH_INPUT], dtype=pl.BF16, layout=pl.NZ)
                    prefill_attention_csa_cp_local(
                        x_hc_local,
                        query_start_loc, state_checkpoint_ends,
                        hc_attn_fn_csa, hc_attn_scale_csa, hc_attn_base_csa,
                        attn_norm_w_csa, wq_a_csa, wq_b_csa, wq_b_scale_csa,
                        wkv_csa, gamma_cq_csa, gamma_ckv_csa,
                        compressed_freqs_cos, compressed_freqs_sin,
                        compressed_q_cos, compressed_q_sin, compressed_q_swap, csa_idx_cos, csa_idx_sin,
                        csa_cmp_freqs_cos, csa_cmp_freqs_sin,
                        csa_cmp_wkv_csa, csa_cmp_wgate_csa, csa_cmp_ape_csa, csa_cmp_norm_w_csa,
                        csa_compress_state_csa, csa_compress_state_block_table,
                        csa_hadamard_idx_csa,
                        csa_idx_wq_b_csa, csa_idx_wq_b_scale_csa, csa_weights_proj_csa,
                        csa_inner_wkv_csa, csa_inner_wgate_csa, csa_inner_ape_csa, csa_inner_norm_w_csa,
                        csa_inner_compress_state_csa, csa_inner_compress_state_block_table,
                        kv_cache_csa, csa_swa_indices, csa_valid_block_mask, ori_slot_mapping_full,
                        csa_cmp_kv_csa, csa_cmp_block_table,
                        idx_kv_cache_csa, idx_kv_scale_csa, idx_block_table,
                        position_ids_local, position_ids_full, local_request_ids,
                        csa_cmp_slot_mapping_full, csa_idx_slot_mapping_full,
                        csa_state_slot_mapping_full, csa_inner_state_slot_mapping_full,
                        attn_sink_csa, wo_a_csa, wo_b_csa, wo_b_scale_csa,
                        wo_a_nz_step, o_proj_wo_b_full_step,
                        attn_stage_step,
                        gather_window, gather_signal_step,
                        o_proj_wo_a_window, o_proj_wo_b_window,
                        o_proj_weight_ready, o_proj_weight_consumed,
                        layer_completion,
                        group_base, tp_rank, csa_layer + pl.const(1, pl.INT32), csa_compact,
                        compressed_inverse, compressed_swap_idx, compressed_rope_ready,
                    )

            with pl.scope():
                if MOONEP_ENABLED:
                    prefill_moonep_local(
                        attn_stage_local,
                        hc_ffn_fn_csa, hc_ffn_scale_csa, hc_ffn_base_csa,
                        norm_w_csa, gate_w_csa, gate_bias_csa, tid2eid_csa, input_ids,
                        routed_w1_csa, routed_w1_scale_csa, routed_w3_csa, routed_w3_scale_csa,
                        routed_w2_csa, routed_w2_scale_csa,
                        shared_w1_csa, shared_w1_scale_csa, shared_w3_csa, shared_w3_scale_csa,
                        shared_w2_csa, shared_w2_scale_csa,
                        x_hc_local, x_mixed_local, post_ffn_local, comb_ffn_local, ffn_out,
                        moonep_hist, moonep_x, moonep_y, moonep_signals,
                        moonep_slot_w13, moonep_slot_scales, moonep_slot_w2, moonep_resident_table,
                        stage_token, layer_completion,
                        csa_layer, my_rank, group_tokens, group_local_base,
                    )
                else:
                    prefill_moe_local(
                        attn_stage_local,
                        hc_ffn_fn_csa, hc_ffn_scale_csa, hc_ffn_base_csa,
                        norm_w_csa, gate_w_csa, gate_bias_csa, tid2eid_csa, input_ids,
                        routed_w1_csa, routed_w1_scale_csa, routed_w3_csa, routed_w3_scale_csa,
                        routed_w2_csa, routed_w2_scale_csa,
                        shared_w1_csa, shared_w1_scale_csa, shared_w3_csa, shared_w3_scale_csa,
                        shared_w2_csa, shared_w2_scale_csa,
                        x_hc_local, x_mixed_local, post_ffn_local, comb_ffn_local, ffn_out,
                        recv_meta, recv_x, recv_aux, arrived, data_arrived,
                        routed_y_buf, combine_arrived, stage_done,
                        stage_token, layer_completion,
                        eplb_mapping, eplb_replicas, eplb_load, eplb_control,
                        csa_layer, my_rank, group_tokens, group_local_base,
                    )
                if group_tokens > 0:
                    if pair_order == HCA_NUM_LAYERS - 1:
                        target_x_hc_l40 = x_hc_local
                        target_hc_l40 = pl.slice(
                            target_hc_stack,
                            [local_tokens, HC_MULT, D],
                            [0, 0, 0],
                        )
                        with pl.spmd(local_tokens, name_hint="prefill_fwd_capture_target_hc_l40") as capture_l40_tid:
                            target_hc_l40 = _copy_target_hc_row(target_x_hc_l40, target_hc_l40)
                        with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_fwd_capture_l40_publish", deps=[capture_l40_tid]):
                            capture_l40_epoch = pl.read(stage_token, [0])
                            pl.write(stage_token, [0], capture_l40_epoch)

        with pl.scope():
            hca_layer = attention_order * 2 + pl.const(3, pl.INT32)
            mix_start_hca = hca_layer * MIX_HC
            scale_start_hca = hca_layer * 3
            d_start_hca = hca_layer * D
            q_lora_start_hca = hca_layer * Q_LORA
            q_head_start_hca = hca_layer * H * HEAD_DIM
            head_dim_start_hca = hca_layer * HEAD_DIM
            attn_head_start_hca = hca_layer * H
            o_proj_group_start_hca = hca_layer * O_PROJ_LOCAL_GROUPS
            expert_start_hca = hca_layer * N_EXPERTS_GLOBAL
            vocab_start_hca = hca_layer * VOCAB
            local_expert_start_hca = hca_layer * N_LOCAL
            moe_start_hca = hca_layer * MOE_INTER

            hc_attn_fn_hca = pl.slice(hc_attn_fn, [MIX_HC, HC_DIM], [mix_start_hca, 0])
            hc_attn_scale_hca = pl.slice(hc_attn_scale, [3], [scale_start_hca])
            hc_attn_base_hca = pl.slice(hc_attn_base, [MIX_HC], [mix_start_hca])
            attn_norm_w_hca = pl.slice(attn_norm_w, [D], [d_start_hca])
            wq_a_hca = wq_a[hca_layer]
            wq_b_hca = wq_b[hca_layer]
            wq_b_scale_hca = pl.slice(wq_b_scale, [H * HEAD_DIM], [q_head_start_hca])
            wkv_hca = pl.slice(wkv, [D, HEAD_DIM], [d_start_hca, 0])
            gamma_cq_hca = pl.slice(gamma_cq, [Q_LORA], [q_lora_start_hca])
            gamma_ckv_hca = pl.slice(gamma_ckv, [HEAD_DIM], [head_dim_start_hca])
            kv_cache_hca = pl.slice(kv_cache, [ori_block_num, BLOCK_SIZE, 1, HEAD_DIM], [hca_layer * ori_block_num, 0, 0, 0])
            attn_sink_hca = pl.slice(attn_sink, [H], [attn_head_start_hca])
            wo_a_hca = pl.slice(wo_a, [O_PROJ_LOCAL_GROUPS, O_LORA, O_GROUP_IN], [o_proj_group_start_hca, 0, 0])
            wo_b_hca = pl.slice(wo_b, [O_PROJ_LOCAL_GROUPS, D, O_LORA], [o_proj_group_start_hca, 0, 0])
            wo_b_scale_hca = pl.slice(wo_b_scale, [D], [d_start_hca])

            hc_ffn_fn_hca = pl.slice(hc_ffn_fn, [MIX_HC, HC_DIM], [mix_start_hca, 0])
            hc_ffn_scale_hca = pl.slice(hc_ffn_scale, [3], [scale_start_hca])
            hc_ffn_base_hca = pl.slice(hc_ffn_base, [MIX_HC], [mix_start_hca])
            norm_w_hca = pl.slice(norm_w, [D], [d_start_hca])
            gate_w_hca = pl.slice(gate_w, [N_EXPERTS_GLOBAL, D], [expert_start_hca, 0])
            gate_bias_hca = pl.slice(gate_bias, [N_EXPERTS_GLOBAL], [expert_start_hca])
            tid2eid_hca = pl.slice(tid2eid, [VOCAB, TOPK], [vocab_start_hca, 0])
            routed_w1_hca = pl.slice(routed_w1, [N_LOCAL, MOE_INTER, D], [local_expert_start_hca, 0, 0])
            routed_w1_scale_hca = pl.slice(routed_w1_scale, [N_LOCAL, MOE_INTER], [local_expert_start_hca, 0])
            routed_w3_hca = pl.slice(routed_w3, [N_LOCAL, MOE_INTER, D], [local_expert_start_hca, 0, 0])
            routed_w3_scale_hca = pl.slice(routed_w3_scale, [N_LOCAL, MOE_INTER], [local_expert_start_hca, 0])
            routed_w2_hca = pl.slice(routed_w2, [N_LOCAL, D, MOE_INTER], [local_expert_start_hca, 0, 0])
            routed_w2_scale_hca = pl.slice(routed_w2_scale, [N_LOCAL, D], [local_expert_start_hca, 0])
            shared_w1_hca = shared_w1[hca_layer]
            shared_w1_scale_hca = pl.slice(shared_w1_scale, [MOE_INTER], [moe_start_hca])
            shared_w3_hca = shared_w3[hca_layer]
            shared_w3_scale_hca = pl.slice(shared_w3_scale, [MOE_INTER], [moe_start_hca])
            shared_w2_hca = shared_w2[hca_layer]
            shared_w2_scale_hca = pl.slice(shared_w2_scale, [D], [d_start_hca])

            hca_compress_start_hca = attention_order * HCA_MAIN_OUT_DIM
            hca_ape_start_hca = attention_order * HCA_COMPRESS_RATIO
            hca_norm_start_hca = attention_order * HEAD_DIM
            hca_state_start_hca = attention_order * hca_state_block_num
            hca_cmp_start_hca = attention_order * hca_cmp_block_num
            hca_cmp_wkv_hca = pl.slice(hca_cmp_wkv, [HCA_MAIN_OUT_DIM, D], [hca_compress_start_hca, 0])
            hca_cmp_wgate_hca = pl.slice(hca_cmp_wgate, [HCA_MAIN_OUT_DIM, D], [hca_compress_start_hca, 0])
            hca_cmp_ape_hca = pl.slice(hca_cmp_ape, [HCA_COMPRESS_RATIO, HCA_MAIN_OUT_DIM], [hca_ape_start_hca, 0])
            hca_cmp_norm_w_hca = pl.slice(hca_cmp_norm_w, [HEAD_DIM], [hca_norm_start_hca])
            hca_compress_state_hca = pl.slice(
                hca_compress_state,
                [hca_state_block_num, HCA_STATE_BLOCK_SIZE, HCA_COMPRESS_STATE_DIM],
                [hca_state_start_hca, 0, 0],
            )
            hca_cmp_kv_hca = pl.slice(
                hca_cmp_kv,
                [hca_cmp_block_num, HCA_CMP_STORAGE_BLOCK_SIZE, 1, HEAD_DIM],
                [hca_cmp_start_hca, 0, 0, 0],
            )

            with pl.scope():
                attn_stage_step = attn_stage_local
                gather_signal_step = gather_signal
                o_proj_wo_b_full_step = o_proj_wo_b_full
                if group_tokens > 0:
                    wo_a_nz_step = pl.create_tensor([O_PROJ_SCRATCH_GROUPS, O_PROJ_SCRATCH_RANK, O_PROJ_SCRATCH_INPUT], dtype=pl.BF16, layout=pl.NZ)
                    prefill_attention_hca_cp_local(
                        x_hc_local,
                        query_start_loc, state_checkpoint_ends, local_request_ids, hca_request_ranges,
                        hc_attn_fn_hca, hc_attn_scale_hca, hc_attn_base_hca,
                        attn_norm_w_hca, wq_a_hca, wq_b_hca, wq_b_scale_hca,
                        wkv_hca, gamma_cq_hca, gamma_ckv_hca,
                        compressed_q_cos, compressed_q_sin, compressed_q_swap,
                        hca_cmp_freqs_cos, hca_cmp_freqs_sin,
                        hca_cmp_wkv_hca, hca_cmp_wgate_hca, hca_cmp_ape_hca, hca_cmp_norm_w_hca,
                        hca_compress_state_hca, hca_compress_state_block_table,
                        kv_cache_hca, ori_slot_mapping_full, ori_block_table,
                        hca_cmp_kv_hca, hca_cmp_block_table,
                        position_ids_local, position_ids_full,
                        hca_cmp_slot_mapping_full, hca_state_slot_mapping_full,
                        attn_sink_hca, wo_a_hca, wo_b_hca, wo_b_scale_hca,
                        wo_a_nz_step, o_proj_wo_b_full_step,
                        attn_stage_step,
                        gather_window, gather_signal_step,
                        o_proj_wo_a_window, o_proj_wo_b_window,
                        o_proj_weight_ready, o_proj_weight_consumed,
                        layer_completion,
                        group_base, tp_rank, hca_layer + pl.const(1, pl.INT32),
                        hca_owner,
                        compressed_inverse, compressed_swap_idx, compressed_rope_ready,
                    )

            with pl.scope():
                if MOONEP_ENABLED:
                    prefill_moonep_local(
                        attn_stage_local,
                        hc_ffn_fn_hca, hc_ffn_scale_hca, hc_ffn_base_hca,
                        norm_w_hca, gate_w_hca, gate_bias_hca, tid2eid_hca, input_ids,
                        routed_w1_hca, routed_w1_scale_hca, routed_w3_hca, routed_w3_scale_hca,
                        routed_w2_hca, routed_w2_scale_hca,
                        shared_w1_hca, shared_w1_scale_hca, shared_w3_hca, shared_w3_scale_hca,
                        shared_w2_hca, shared_w2_scale_hca,
                        x_hc_local, x_mixed_local, post_ffn_local, comb_ffn_local, ffn_out,
                        moonep_hist, moonep_x, moonep_y, moonep_signals,
                        moonep_slot_w13, moonep_slot_scales, moonep_slot_w2, moonep_resident_table,
                        stage_token, layer_completion,
                        hca_layer, my_rank, group_tokens, group_local_base,
                    )
                else:
                    prefill_moe_local(
                        attn_stage_local,
                        hc_ffn_fn_hca, hc_ffn_scale_hca, hc_ffn_base_hca,
                        norm_w_hca, gate_w_hca, gate_bias_hca, tid2eid_hca, input_ids,
                        routed_w1_hca, routed_w1_scale_hca, routed_w3_hca, routed_w3_scale_hca,
                        routed_w2_hca, routed_w2_scale_hca,
                        shared_w1_hca, shared_w1_scale_hca, shared_w3_hca, shared_w3_scale_hca,
                        shared_w2_hca, shared_w2_scale_hca,
                        x_hc_local, x_mixed_local, post_ffn_local, comb_ffn_local, ffn_out,
                        recv_meta, recv_x, recv_aux, arrived, data_arrived,
                        routed_y_buf, combine_arrived, stage_done,
                        stage_token, layer_completion,
                        eplb_mapping, eplb_replicas, eplb_load, eplb_control,
                        hca_layer, my_rank, group_tokens, group_local_base,
                    )
                if group_tokens > 0:
                    if pair_order == HCA_NUM_LAYERS - 1:
                        target_x_hc_l41 = x_hc_local
                        target_hc_l41 = pl.slice(
                            target_hc_stack,
                            [local_tokens, HC_MULT, D],
                            [target_l41_start, 0, 0],
                        )
                        with pl.spmd(local_tokens, name_hint="prefill_fwd_capture_target_hc_l41") as capture_l41_tid:
                            target_hc_l41 = _copy_target_hc_row(target_x_hc_l41, target_hc_l41)
                        with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_fwd_capture_l41_publish", deps=[capture_l41_tid]):
                            capture_l41_epoch = pl.read(stage_token, [0])
                            pl.write(stage_token, [0], capture_l41_epoch)

    # Layer 42: CSA order 20.
    with pl.scope():
        layer_last = pl.const(42, pl.INT32)
        csa_order_last = pl.const(20, pl.INT32)
        mix_start_last = layer_last * MIX_HC
        scale_start_last = layer_last * 3
        d_start_last = layer_last * D
        q_lora_start_last = layer_last * Q_LORA
        q_head_start_last = layer_last * H * HEAD_DIM
        head_dim_start_last = layer_last * HEAD_DIM
        attn_head_start_last = layer_last * H
        o_proj_group_start_last = layer_last * O_PROJ_LOCAL_GROUPS
        expert_start_last = layer_last * N_EXPERTS_GLOBAL
        vocab_start_last = layer_last * VOCAB
        local_expert_start_last = layer_last * N_LOCAL
        moe_start_last = layer_last * MOE_INTER

        hc_attn_fn_last = pl.slice(hc_attn_fn, [MIX_HC, HC_DIM], [mix_start_last, 0])
        hc_attn_scale_last = pl.slice(hc_attn_scale, [3], [scale_start_last])
        hc_attn_base_last = pl.slice(hc_attn_base, [MIX_HC], [mix_start_last])
        attn_norm_w_last = pl.slice(attn_norm_w, [D], [d_start_last])
        wq_a_last = wq_a[layer_last]
        wq_b_last = wq_b[layer_last]
        wq_b_scale_last = pl.slice(wq_b_scale, [H * HEAD_DIM], [q_head_start_last])
        wkv_last = pl.slice(wkv, [D, HEAD_DIM], [d_start_last, 0])
        gamma_cq_last = pl.slice(gamma_cq, [Q_LORA], [q_lora_start_last])
        gamma_ckv_last = pl.slice(gamma_ckv, [HEAD_DIM], [head_dim_start_last])
        kv_cache_last = pl.slice(kv_cache, [ori_block_num, BLOCK_SIZE, 1, HEAD_DIM], [layer_last * ori_block_num, 0, 0, 0])
        attn_sink_last = pl.slice(attn_sink, [H], [attn_head_start_last])
        wo_a_last = pl.slice(wo_a, [O_PROJ_LOCAL_GROUPS, O_LORA, O_GROUP_IN], [o_proj_group_start_last, 0, 0])
        wo_b_last = pl.slice(wo_b, [O_PROJ_LOCAL_GROUPS, D, O_LORA], [o_proj_group_start_last, 0, 0])
        wo_b_scale_last = pl.slice(wo_b_scale, [D], [d_start_last])

        hc_ffn_fn_last = pl.slice(hc_ffn_fn, [MIX_HC, HC_DIM], [mix_start_last, 0])
        hc_ffn_scale_last = pl.slice(hc_ffn_scale, [3], [scale_start_last])
        hc_ffn_base_last = pl.slice(hc_ffn_base, [MIX_HC], [mix_start_last])
        norm_w_last = pl.slice(norm_w, [D], [d_start_last])
        gate_w_last = pl.slice(gate_w, [N_EXPERTS_GLOBAL, D], [expert_start_last, 0])
        gate_bias_last = pl.slice(gate_bias, [N_EXPERTS_GLOBAL], [expert_start_last])
        tid2eid_last = pl.slice(tid2eid, [VOCAB, TOPK], [vocab_start_last, 0])
        routed_w1_last = pl.slice(routed_w1, [N_LOCAL, MOE_INTER, D], [local_expert_start_last, 0, 0])
        routed_w1_scale_last = pl.slice(routed_w1_scale, [N_LOCAL, MOE_INTER], [local_expert_start_last, 0])
        routed_w3_last = pl.slice(routed_w3, [N_LOCAL, MOE_INTER, D], [local_expert_start_last, 0, 0])
        routed_w3_scale_last = pl.slice(routed_w3_scale, [N_LOCAL, MOE_INTER], [local_expert_start_last, 0])
        routed_w2_last = pl.slice(routed_w2, [N_LOCAL, D, MOE_INTER], [local_expert_start_last, 0, 0])
        routed_w2_scale_last = pl.slice(routed_w2_scale, [N_LOCAL, D], [local_expert_start_last, 0])
        shared_w1_last = shared_w1[layer_last]
        shared_w1_scale_last = pl.slice(shared_w1_scale, [MOE_INTER], [moe_start_last])
        shared_w3_last = shared_w3[layer_last]
        shared_w3_scale_last = pl.slice(shared_w3_scale, [MOE_INTER], [moe_start_last])
        shared_w2_last = shared_w2[layer_last]
        shared_w2_scale_last = pl.slice(shared_w2_scale, [D], [d_start_last])

        csa_compress_start_last = csa_order_last * CSA_MAIN_OUT_DIM
        csa_ape_start_last = csa_order_last * CSA_COMPRESS_RATIO
        csa_norm_start_last = csa_order_last * HEAD_DIM
        csa_idx_head_start_last = csa_order_last * IDX_HEAD_DIM
        csa_idx_q_lora_start_last = csa_order_last * Q_LORA
        csa_idx_q_head_start_last = csa_order_last * IDX_N_HEADS * IDX_HEAD_DIM
        csa_inner_start_last = csa_order_last * INNER_OUT_DIM
        csa_state_start_last = csa_order_last * csa_state_block_num
        csa_inner_state_start_last = csa_order_last * inner_state_block_num
        csa_cmp_start_last = csa_order_last * csa_cmp_block_num
        csa_idx_start_last = csa_order_last * idx_block_num

        csa_cmp_wkv_last = pl.slice(csa_cmp_wkv, [CSA_MAIN_OUT_DIM, D], [csa_compress_start_last, 0])
        csa_cmp_wgate_last = pl.slice(csa_cmp_wgate, [CSA_MAIN_OUT_DIM, D], [csa_compress_start_last, 0])
        csa_cmp_ape_last = pl.slice(csa_cmp_ape, [CSA_COMPRESS_RATIO, CSA_MAIN_OUT_DIM], [csa_ape_start_last, 0])
        csa_cmp_norm_w_last = pl.slice(csa_cmp_norm_w, [HEAD_DIM], [csa_norm_start_last])
        csa_compress_state_last = pl.slice(
            csa_compress_state,
            [csa_state_block_num, CSA_STATE_BLOCK_SIZE, CSA_COMPRESS_STATE_DIM],
            [csa_state_start_last, 0, 0],
        )
        csa_hadamard_idx_last = pl.slice(csa_hadamard_idx, [IDX_HEAD_DIM, IDX_HEAD_DIM], [csa_idx_head_start_last, 0])
        csa_idx_wq_b_last = pl.slice(csa_idx_wq_b, [Q_LORA, IDX_N_HEADS * IDX_HEAD_DIM], [csa_idx_q_lora_start_last, 0])
        csa_idx_wq_b_scale_last = pl.slice(csa_idx_wq_b_scale, [IDX_N_HEADS * IDX_HEAD_DIM], [csa_idx_q_head_start_last])
        csa_weights_proj_last = csa_weights_proj[csa_order_last]
        csa_inner_wkv_last = pl.slice(csa_inner_wkv, [INNER_OUT_DIM, D], [csa_inner_start_last, 0])
        csa_inner_wgate_last = pl.slice(csa_inner_wgate, [INNER_OUT_DIM, D], [csa_inner_start_last, 0])
        csa_inner_ape_last = pl.slice(csa_inner_ape, [CSA_COMPRESS_RATIO, INNER_OUT_DIM], [csa_ape_start_last, 0])
        csa_inner_norm_w_last = pl.slice(csa_inner_norm_w, [IDX_HEAD_DIM], [csa_idx_head_start_last])
        csa_inner_compress_state_last = pl.slice(
            csa_inner_compress_state,
            [inner_state_block_num, INNER_STATE_BLOCK_SIZE, CSA_INNER_COMPRESS_STATE_DIM],
            [csa_inner_state_start_last, 0, 0],
        )
        csa_cmp_kv_last = pl.slice(
            csa_cmp_kv,
            [csa_cmp_block_num, CSA_CMP_STORAGE_BLOCK_SIZE, 1, HEAD_DIM],
            [csa_cmp_start_last, 0, 0, 0],
        )
        idx_kv_cache_last = pl.slice(
            idx_kv_cache,
            [idx_block_num, CSA_CMP_STORAGE_BLOCK_SIZE, 1, IDX_HEAD_DIM],
            [csa_idx_start_last, 0, 0, 0],
        )
        idx_kv_scale_last = pl.slice(
            idx_kv_scale,
            [idx_block_num, CSA_CMP_STORAGE_BLOCK_SIZE, 1, 1],
            [csa_idx_start_last, 0, 0, 0],
        )

        with pl.scope():
            attn_stage_step = attn_stage_local
            gather_signal_step = gather_signal
            o_proj_wo_b_full_step = o_proj_wo_b_full
            if group_tokens > 0:
                prefill_attention_csa_cp_local(
                    x_hc_local,
                    query_start_loc, state_checkpoint_ends,
                    hc_attn_fn_last, hc_attn_scale_last, hc_attn_base_last,
                    attn_norm_w_last, wq_a_last, wq_b_last, wq_b_scale_last,
                    wkv_last, gamma_cq_last, gamma_ckv_last,
                    compressed_freqs_cos, compressed_freqs_sin,
                    compressed_q_cos, compressed_q_sin, compressed_q_swap, csa_idx_cos, csa_idx_sin,
                    csa_cmp_freqs_cos, csa_cmp_freqs_sin,
                    csa_cmp_wkv_last, csa_cmp_wgate_last, csa_cmp_ape_last, csa_cmp_norm_w_last,
                    csa_compress_state_last, csa_compress_state_block_table,
                    csa_hadamard_idx_last,
                    csa_idx_wq_b_last, csa_idx_wq_b_scale_last, csa_weights_proj_last,
                    csa_inner_wkv_last, csa_inner_wgate_last, csa_inner_ape_last, csa_inner_norm_w_last,
                    csa_inner_compress_state_last, csa_inner_compress_state_block_table,
                    kv_cache_last, csa_swa_indices, csa_valid_block_mask, ori_slot_mapping_full,
                    csa_cmp_kv_last, csa_cmp_block_table,
                    idx_kv_cache_last, idx_kv_scale_last, idx_block_table,
                    position_ids_local, position_ids_full, local_request_ids,
                    csa_cmp_slot_mapping_full, csa_idx_slot_mapping_full,
                    csa_state_slot_mapping_full, csa_inner_state_slot_mapping_full,
                    attn_sink_last, wo_a_last, wo_b_last, wo_b_scale_last,
                    o_proj_wo_a_full, o_proj_wo_b_full_step,
                    attn_stage_step,
                    gather_window, gather_signal_step,
                    o_proj_wo_a_window, o_proj_wo_b_window,
                    o_proj_weight_ready, o_proj_weight_consumed,
                    layer_completion,
                    group_base, tp_rank, layer_last + pl.const(1, pl.INT32), csa_compact,
                    compressed_inverse, compressed_swap_idx, compressed_rope_ready,
                )

        with pl.scope():
            if MOONEP_ENABLED:
                prefill_moonep_local(
                    attn_stage_local,
                    hc_ffn_fn_last, hc_ffn_scale_last, hc_ffn_base_last,
                    norm_w_last, gate_w_last, gate_bias_last, tid2eid_last, input_ids,
                    routed_w1_last, routed_w1_scale_last, routed_w3_last, routed_w3_scale_last,
                    routed_w2_last, routed_w2_scale_last,
                    shared_w1_last, shared_w1_scale_last, shared_w3_last, shared_w3_scale_last,
                    shared_w2_last, shared_w2_scale_last,
                    x_hc_local, x_mixed_local, post_ffn_local, comb_ffn_local, ffn_out,
                    moonep_hist, moonep_x, moonep_y, moonep_signals,
                    moonep_slot_w13, moonep_slot_scales, moonep_slot_w2, moonep_resident_table,
                    stage_token, layer_completion,
                    layer_last, my_rank, group_tokens, group_local_base,
                )
            else:
                prefill_moe_local(
                    attn_stage_local,
                    hc_ffn_fn_last, hc_ffn_scale_last, hc_ffn_base_last,
                    norm_w_last, gate_w_last, gate_bias_last, tid2eid_last, input_ids,
                    routed_w1_last, routed_w1_scale_last, routed_w3_last, routed_w3_scale_last,
                    routed_w2_last, routed_w2_scale_last,
                    shared_w1_last, shared_w1_scale_last, shared_w3_last, shared_w3_scale_last,
                    shared_w2_last, shared_w2_scale_last,
                    x_hc_local, x_mixed_local, post_ffn_local, comb_ffn_local, ffn_out,
                    recv_meta, recv_x, recv_aux, arrived, data_arrived,
                    routed_y_buf, combine_arrived, stage_done,
                    stage_token, layer_completion,
                    eplb_mapping, eplb_replicas, eplb_load, eplb_control,
                    layer_last, my_rank, group_tokens, group_local_base,
                )

    if MOONEP_ENABLED:
        moe_retired_tid = clear_moonep_signals(moonep_signals, my_rank, N_RANKS)
    else:
        moe_retired_tid = clear_prefill_moe_signals(stage_token, arrived, data_arrived, combine_arrived, stage_done)
    with pl.scope():
        if group_tokens > 0:
            retire_o_proj_weight_signals(
                layer_completion,
                o_proj_weight_ready, o_proj_weight_consumed,
                group_base, tp_rank, pl.const(43, pl.INT32),
            )

    # Auxiliary taps use HC means; only the main output uses the learned head.
    with pl.scope():
        if group_tokens > 0:
            for token in pl.spmd(local_tokens, name_hint="prefill_fwd_store_target_hidden"):
                target_l41_row = target_l41_start + token
                target_hc_l40_row = target_hc_stack[token : token + 1, 0 : HC_MULT, 0:D]
                target_hidden_l40 = pl.mul(pl.col_sum(pl.reshape(target_hc_l40_row, [HC_MULT, D])), 1.0 / HC_MULT)
                dspark_target_hidden[token : token + 1, 0:D] = pl.cast(target_hidden_l40, pl.BF16, mode="rint")
                target_hc_l41_row = target_hc_stack[
                    target_l41_row : target_l41_row + 1, 0 : HC_MULT, 0:D,
                ]
                target_hidden_l41 = pl.mul(pl.col_sum(pl.reshape(target_hc_l41_row, [HC_MULT, D])), 1.0 / HC_MULT)
                dspark_target_hidden[token : token + 1, D : 2 * D] = pl.cast(
                    target_hidden_l41, pl.BF16, mode="rint",
                )
                target_hc_l42_row = x_hc_local[token : token + 1, 0 : HC_MULT, 0:D]
                target_hidden_l42 = pl.mul(pl.col_sum(pl.reshape(target_hc_l42_row, [HC_MULT, D])), 1.0 / HC_MULT)
                dspark_target_hidden[token : token + 1, 2 * D : 3 * D] = pl.cast(
                    target_hidden_l42, pl.BF16, mode="rint",
                )
        else:
            for token in pl.spmd(local_tokens, name_hint="prefill_fwd_inactive_target_hidden"):
                for head in pl.range(MAIN_HIDDEN_DIM // D):
                    zero_target_hidden = pl.full([1, D], dtype=pl.BF16, value=0.0)
                    dspark_target_hidden[token : token + 1, head * D : (head + 1) * D] = zero_target_hidden
            for token in pl.spmd(group_rows, name_hint="prefill_fwd_inactive_hidden"):
                x_hc[token : token + 1, :, :] = pl.full([1, HC_MULT, D], dtype=pl.FP32, value=0.0)

    # Materialize the full public stage tensors.
    with pl.scope():
        if group_tokens > 0:
            materialize_ready_tid = pl.system.task_dummy(deps=[])
            if TP_SIZE == 1:
                materialize_ready_tid = prefill_cp_materialize_hc_full(
                    x_hc_local, x_hc, gather_window, gather_signal, group_base, tp_rank, materialize_ready_tid,
                )
            attn_full_tid = prefill_cp_materialize_hc_full(
                attn_stage_local, attn_stage, gather_window, gather_signal, group_base, tp_rank, materialize_ready_tid,
            )
            mixed_full_tid = prefill_cp_token_allgather_into(
                x_mixed_local, x_mixed, gather_window, gather_signal, group_base, tp_rank, attn_full_tid,
            )
            coeffs_full_tid = prefill_cp_materialize_ffn_coeffs(
                post_ffn_local, comb_ffn_local, post_ffn, comb_ffn,
                gather_window, gather_signal, group_base, tp_rank, mixed_full_tid,
            )
            if TP_SIZE > 1:
                # Rebuild the final HC rows from the replicated residual and the narrow FFN output.
                ffn_full = pl.create_tensor([group_rows, D], dtype=pl.BF16)
                _ffn_full_tid = prefill_cp_token_allgather_into(
                    ffn_out, ffn_full, gather_window, gather_signal, group_base, tp_rank, coeffs_full_tid,
                )
                # Real group rows only; the CP-padded tail of the public output
                # is zeroed without reading gathered padding rows.
                hc_post(ffn_full, attn_stage, post_ffn, comb_ffn, x_hc, group_tokens, T_TILE=16)

    # All head-group ranks participate, including ranks with no attention tokens.
    layer42_hidden = pl.create_tensor([group_rows, D], dtype=pl.BF16)
    layer42_hidden = hc_head(x_hc, hc_head_fn, hc_head_scale, hc_head_base, layer42_hidden)
    final_norm_tid = rms_norm(layer42_hidden, final_norm_w, x_out)
    # Retire final MoE epochs before each rank's head collectives.
    head_ready_tid = pl.system.task_dummy(deps=[final_norm_tid, moe_retired_tid])
    lm_head(
        x_out, lm_head_weight, logit_row_indices, logits,
        lm_head_hidden_window, lm_head_hidden_done,
        lm_head_logits_window, lm_head_logits_done,
        my_rank // LM_HEAD_TP_SIZE * LM_HEAD_TP_SIZE, my_rank % LM_HEAD_TP_SIZE,
        pl.const(LM_HEAD_COMM_EPOCH, pl.INT32), head_ready_tid,
    )
    greedy_sample(logits, logit_row_indices, grammar_mask, sampled_ids)


# DSA-CP layer-major multi-wave forward.
@pl.jit.host
def l3_prefill_fwd(
    embedding: pl.Tensor[[N_RANKS, FWD_GROUP_TOKENS_DYN, D], pl.BF16],
    query_start_loc: pl.Tensor[[N_RANKS, QUERY_START_LOC_DYN], pl.INT32],
    state_checkpoint_ends: pl.Tensor[[N_RANKS, REQUESTS_DYN, CHECKPOINT_TILES_DYN, CHECKPOINTS_PER_TILE], pl.INT32],
    hc_attn_fn: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * 3], pl.FP32],
    hc_attn_base: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * MIX_HC], pl.FP32],
    attn_norm_w: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * D], pl.BF16],
    wq_a: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS, D, Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS, Q_LORA, H * HEAD_DIM], pl.INT8],
    wq_b_scale: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * H * HEAD_DIM], pl.FP32],
    wkv: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * D, HEAD_DIM], pl.BF16],
    gamma_cq: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * Q_LORA], pl.BF16],
    gamma_ckv: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * H], pl.FP32],
    wo_a: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * O_PROJ_LOCAL_GROUPS, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * O_PROJ_LOCAL_GROUPS, D, O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * D], pl.FP32],
    hca_cmp_wkv: pl.Tensor[[N_RANKS, HCA_NUM_LAYERS * HCA_MAIN_OUT_DIM, D], pl.BF16],
    hca_cmp_wgate: pl.Tensor[[N_RANKS, HCA_NUM_LAYERS * HCA_MAIN_OUT_DIM, D], pl.BF16],
    hca_cmp_ape: pl.Tensor[[N_RANKS, HCA_NUM_LAYERS * HCA_COMPRESS_RATIO, HCA_MAIN_OUT_DIM], pl.FP32],
    hca_cmp_norm_w: pl.Tensor[[N_RANKS, HCA_NUM_LAYERS * HEAD_DIM], pl.BF16],
    csa_cmp_wkv: pl.Tensor[[N_RANKS, CSA_NUM_LAYERS * CSA_MAIN_OUT_DIM, D], pl.BF16],
    csa_cmp_wgate: pl.Tensor[[N_RANKS, CSA_NUM_LAYERS * CSA_MAIN_OUT_DIM, D], pl.BF16],
    csa_cmp_ape: pl.Tensor[[N_RANKS, CSA_NUM_LAYERS * CSA_COMPRESS_RATIO, CSA_MAIN_OUT_DIM], pl.FP32],
    csa_cmp_norm_w: pl.Tensor[[N_RANKS, CSA_NUM_LAYERS * HEAD_DIM], pl.BF16],
    csa_hadamard_idx: pl.Tensor[[N_RANKS, CSA_NUM_LAYERS * IDX_HEAD_DIM, IDX_HEAD_DIM], pl.BF16],
    csa_idx_wq_b: pl.Tensor[[N_RANKS, CSA_NUM_LAYERS * Q_LORA, IDX_N_HEADS * IDX_HEAD_DIM], pl.INT8],
    csa_idx_wq_b_scale: pl.Tensor[[N_RANKS, CSA_NUM_LAYERS * IDX_N_HEADS * IDX_HEAD_DIM], pl.FP32],
    csa_weights_proj: pl.Tensor[[N_RANKS, CSA_NUM_LAYERS, D, IDX_N_HEADS], pl.BF16],
    csa_inner_wkv: pl.Tensor[[N_RANKS, CSA_NUM_LAYERS * INNER_OUT_DIM, D], pl.BF16],
    csa_inner_wgate: pl.Tensor[[N_RANKS, CSA_NUM_LAYERS * INNER_OUT_DIM, D], pl.BF16],
    csa_inner_ape: pl.Tensor[[N_RANKS, CSA_NUM_LAYERS * CSA_COMPRESS_RATIO, INNER_OUT_DIM], pl.FP32],
    csa_inner_norm_w: pl.Tensor[[N_RANKS, CSA_NUM_LAYERS * IDX_HEAD_DIM], pl.BF16],
    hca_compress_state_block_table: pl.Tensor[[N_RANKS, REQUESTS_DYN, HCA_STATE_MAX_BLOCKS], pl.INT32],
    csa_compress_state_block_table: pl.Tensor[[N_RANKS, REQUESTS_DYN, CSA_STATE_MAX_BLOCKS], pl.INT32],
    csa_inner_compress_state_block_table: pl.Tensor[[N_RANKS, REQUESTS_DYN, INNER_STATE_MAX_BLOCKS], pl.INT32],
    swa_freqs_cos: pl.Tensor[[N_RANKS, FWD_GROUP_TOKENS_DYN, ROPE_HEAD_DIM], pl.BF16],
    swa_freqs_sin: pl.Tensor[[N_RANKS, FWD_GROUP_TOKENS_DYN, ROPE_HEAD_DIM], pl.BF16],
    compressed_freqs_cos: pl.Tensor[[N_RANKS, FWD_GROUP_TOKENS_DYN, ROPE_HEAD_DIM], pl.BF16],
    compressed_freqs_sin: pl.Tensor[[N_RANKS, FWD_GROUP_TOKENS_DYN, ROPE_HEAD_DIM], pl.BF16],
    hca_cmp_freqs_cos: pl.Tensor[[N_RANKS, FWD_GROUP_TOKENS_DYN, ROPE_HEAD_DIM], pl.BF16],
    hca_cmp_freqs_sin: pl.Tensor[[N_RANKS, FWD_GROUP_TOKENS_DYN, ROPE_HEAD_DIM], pl.BF16],
    csa_cmp_freqs_cos: pl.Tensor[[N_RANKS, FWD_GROUP_TOKENS_DYN, ROPE_HEAD_DIM], pl.BF16],
    csa_cmp_freqs_sin: pl.Tensor[[N_RANKS, FWD_GROUP_TOKENS_DYN, ROPE_HEAD_DIM], pl.BF16],
    ori_block_table: pl.Tensor[[N_RANKS, REQUESTS_DYN, SPARSE_ORI_MAX_BLOCKS], pl.INT32],
    hca_cmp_block_table: pl.Tensor[[N_RANKS, REQUESTS_DYN, HCA_CMP_MAX_BLOCKS], pl.INT32],
    csa_cmp_block_table: pl.Tensor[[N_RANKS, REQUESTS_DYN, CSA_CMP_MAX_BLOCKS], pl.INT32],
    idx_block_table: pl.Tensor[[N_RANKS, REQUESTS_DYN, IDX_CACHE_MAX_BLOCKS], pl.INT32],
    ori_slot_mapping_full: pl.Tensor[[N_RANKS, FWD_GROUP_TOKENS_DYN], pl.INT64],
    position_ids_local: pl.Tensor[[N_RANKS, FWD_TOKENS_DYN], pl.INT32],
    position_ids_full: pl.Tensor[[N_RANKS, FWD_GROUP_TOKENS_DYN], pl.INT32],
    input_ids: pl.Tensor[[N_RANKS, FWD_TOKENS_DYN], pl.INT64],
    hca_cmp_slot_mapping_full: pl.Tensor[[N_RANKS, FWD_GROUP_TOKENS_DYN], pl.INT64],
    hca_state_slot_mapping_full: pl.Tensor[[N_RANKS, FWD_GROUP_TOKENS_DYN], pl.INT64],
    csa_cmp_slot_mapping_full: pl.Tensor[[N_RANKS, FWD_GROUP_TOKENS_DYN], pl.INT64],
    csa_idx_slot_mapping_full: pl.Tensor[[N_RANKS, FWD_GROUP_TOKENS_DYN], pl.INT64],
    csa_state_slot_mapping_full: pl.Tensor[[N_RANKS, FWD_GROUP_TOKENS_DYN], pl.INT64],
    csa_inner_state_slot_mapping_full: pl.Tensor[[N_RANKS, FWD_GROUP_TOKENS_DYN], pl.INT64],
    hc_ffn_fn: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * 3], pl.FP32],
    hc_ffn_base: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * MIX_HC], pl.FP32],
    norm_w: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * D], pl.BF16],
    gate_w: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * N_EXPERTS_GLOBAL, D], pl.FP32],
    gate_bias: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * N_EXPERTS_GLOBAL], pl.FP32],
    tid2eid: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * VOCAB, TOPK], pl.INT32],
    routed_w1: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * N_LOCAL, MOE_INTER, D], pl.INT8],
    routed_w1_scale: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * N_LOCAL, MOE_INTER], pl.FP32],
    routed_w3: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * N_LOCAL, MOE_INTER, D], pl.INT8],
    routed_w3_scale: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * N_LOCAL, MOE_INTER], pl.FP32],
    routed_w2: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * N_LOCAL, D, MOE_INTER], pl.INT8],
    routed_w2_scale: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * N_LOCAL, D], pl.FP32],
    shared_w1: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS, MOE_INTER, D], pl.INT8],
    shared_w1_scale: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * MOE_INTER], pl.FP32],
    shared_w3: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS, MOE_INTER, D], pl.INT8],
    shared_w3_scale: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * MOE_INTER], pl.FP32],
    shared_w2: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS, D, MOE_INTER], pl.INT8],
    shared_w2_scale: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * D], pl.FP32],
    hc_head_fn: pl.Tensor[[N_RANKS, HC_MULT, HC_DIM], pl.FP32],
    hc_head_scale: pl.Tensor[[N_RANKS, 1], pl.FP32],
    hc_head_base: pl.Tensor[[N_RANKS, HC_MULT], pl.FP32],
    final_norm_w: pl.Tensor[[N_RANKS, D], pl.BF16],
    lm_head_weight: pl.Tensor[[N_RANKS, VOCAB_PER_TP, D], pl.BF16],
    logit_row_indices: pl.Tensor[[N_RANKS, MAX_LOGIT_ROWS], pl.INT32],
    grammar_mask: pl.Tensor[[N_RANKS, MAX_LOGIT_ROWS, GREEDY_GRID_ROWS, GRAMMAR_SEGMENT_WORDS], pl.INT16],
    kv_cache: pl.InOut[pl.Tensor[[N_RANKS, FWD_ORI_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16]],
    hca_cmp_kv: pl.InOut[pl.Tensor[[N_RANKS, FWD_HCA_CMP_BLOCK_NUM_DYN, HCA_CMP_STORAGE_BLOCK_SIZE, 1, HEAD_DIM], pl.BF16]],
    csa_cmp_kv: pl.InOut[pl.Tensor[[N_RANKS, FWD_CSA_CMP_BLOCK_NUM_DYN, CSA_CMP_STORAGE_BLOCK_SIZE, 1, HEAD_DIM], pl.BF16]],
    hca_compress_state: pl.InOut[pl.Tensor[[N_RANKS, FWD_HCA_STATE_BLOCK_NUM_DYN, HCA_STATE_BLOCK_SIZE, HCA_COMPRESS_STATE_DIM], pl.FP32]],
    csa_compress_state: pl.InOut[pl.Tensor[[N_RANKS, FWD_CSA_STATE_BLOCK_NUM_DYN, CSA_STATE_BLOCK_SIZE, CSA_COMPRESS_STATE_DIM], pl.FP32]],
    csa_inner_compress_state: pl.InOut[pl.Tensor[[N_RANKS, FWD_INNER_STATE_BLOCK_NUM_DYN, INNER_STATE_BLOCK_SIZE, CSA_INNER_COMPRESS_STATE_DIM], pl.FP32]],
    idx_kv_cache: pl.InOut[pl.Tensor[[N_RANKS, FWD_IDX_BLOCK_NUM_DYN, CSA_CMP_STORAGE_BLOCK_SIZE, 1, IDX_HEAD_DIM], pl.INT8]],
    idx_kv_scale: pl.InOut[pl.Tensor[[N_RANKS, FWD_IDX_BLOCK_NUM_DYN, CSA_CMP_STORAGE_BLOCK_SIZE, 1, 1], pl.FP32]],
    attn_stage: pl.InOut[pl.Tensor[[N_RANKS, FWD_GROUP_TOKENS_DYN, HC_MULT, D], pl.FP32]],
    x_hc: pl.Out[pl.Tensor[[N_RANKS, FWD_GROUP_TOKENS_DYN, HC_MULT, D], pl.FP32]],
    o_proj_wo_a_full: pl.Out[pl.Tensor[[N_RANKS, O_PROJ_SCRATCH_GROUPS, O_PROJ_SCRATCH_RANK, O_PROJ_SCRATCH_INPUT], pl.BF16]],
    o_proj_wo_b_full: pl.Out[pl.Tensor[[N_RANKS, O_PROJ_SCRATCH_GROUPS, O_PROJ_SCRATCH_D, O_LORA], pl.INT8]],
    x_mixed: pl.Out[pl.Tensor[[N_RANKS, FWD_GROUP_TOKENS_DYN, D], pl.BF16]],
    post_ffn: pl.Out[pl.Tensor[[N_RANKS, FWD_GROUP_TOKENS_DYN, HC_MULT], pl.FP32]],
    comb_ffn: pl.Out[pl.Tensor[[N_RANKS, FWD_GROUP_TOKENS_DYN, HC_MULT * HC_MULT], pl.FP32]],
    ffn_out: pl.Out[pl.Tensor[[N_RANKS, FWD_TOKENS_DYN, D], pl.BF16]],
    dspark_target_hidden: pl.Out[pl.Tensor[[N_RANKS, FWD_TOKENS_DYN, MAIN_HIDDEN_DIM], pl.BF16]],
    x_out: pl.Out[pl.Tensor[[N_RANKS, FWD_GROUP_TOKENS_DYN, D], pl.BF16]],
    logits: pl.Out[pl.Tensor[[N_RANKS, MAX_LOGIT_ROWS, LM_HEAD_VOCAB], pl.FP32]],
    sampled_ids: pl.Out[pl.Tensor[[N_RANKS, MAX_LOGIT_ROWS, SAMPLED_IDS_PAD], pl.INT32]],
) -> None:
    """Run layer-major DSA-CP over a caller-padded physical token extent.

    Packed request boundaries are provided by a monotonic ``query_start_loc``
    that starts at zero and ends at total logical length ``N``. Its request
    count must match the leading dimension of every request-indexed block table,
    and metadata must be identical within a TP group. Each TP group supplies
    ``P = align_up(N, TP_SIZE)`` full rows and each rank supplies
    ``L = P // TP_SIZE`` local rows. Callers zero padded ``embedding`` and
    ``input_ids``, use non-aliasing synthetic positions and ``-1`` cache/state
    mappings for padding, and restrict live ``logit_row_indices`` to ``[0, N)``.
    The device expands ``embedding`` into ``x_hc`` and writes the final HC state there.
    The device schedule, including MoE collectives, runs over physical P/L.
    """
    eplb_mapping_ph = pl.create_tensor([EPLB_BANK_ROWS, N_RANKS], dtype=pl.INT32)
    eplb_replicas_ph = pl.create_tensor([EPLB_BANK_ROWS], dtype=pl.INT32)
    eplb_load_ph = pl.create_tensor([EPLB_LAYERS, META_SLOTS], dtype=pl.INT32)
    eplb_control_ph = pl.create_tensor([2], dtype=pl.INT32)
    embedding.bind_dynamic(1, FWD_GROUP_TOKENS_DYN)
    x_hc.bind_dynamic(1, FWD_GROUP_TOKENS_DYN)
    query_start_loc.bind_dynamic(1, QUERY_START_LOC_DYN)
    state_checkpoint_ends.bind_dynamic(1, REQUESTS_DYN)
    state_checkpoint_ends.bind_dynamic(2, CHECKPOINT_TILES_DYN)
    hca_compress_state_block_table.bind_dynamic(1, REQUESTS_DYN)
    csa_compress_state_block_table.bind_dynamic(1, REQUESTS_DYN)
    csa_inner_compress_state_block_table.bind_dynamic(1, REQUESTS_DYN)
    ori_block_table.bind_dynamic(1, REQUESTS_DYN)
    hca_cmp_block_table.bind_dynamic(1, REQUESTS_DYN)
    csa_cmp_block_table.bind_dynamic(1, REQUESTS_DYN)
    idx_block_table.bind_dynamic(1, REQUESTS_DYN)
    dspark_target_hidden.bind_dynamic(1, FWD_TOKENS_DYN)
    x_out.bind_dynamic(1, FWD_GROUP_TOKENS_DYN)
    attn_stage.bind_dynamic(1, FWD_GROUP_TOKENS_DYN)
    x_mixed.bind_dynamic(1, FWD_GROUP_TOKENS_DYN)
    post_ffn.bind_dynamic(1, FWD_GROUP_TOKENS_DYN)
    comb_ffn.bind_dynamic(1, FWD_GROUP_TOKENS_DYN)
    ffn_out.bind_dynamic(1, FWD_TOKENS_DYN)
    swa_freqs_cos.bind_dynamic(1, FWD_GROUP_TOKENS_DYN)
    swa_freqs_sin.bind_dynamic(1, FWD_GROUP_TOKENS_DYN)
    compressed_freqs_cos.bind_dynamic(1, FWD_GROUP_TOKENS_DYN)
    compressed_freqs_sin.bind_dynamic(1, FWD_GROUP_TOKENS_DYN)
    hca_cmp_freqs_cos.bind_dynamic(1, FWD_GROUP_TOKENS_DYN)
    hca_cmp_freqs_sin.bind_dynamic(1, FWD_GROUP_TOKENS_DYN)
    csa_cmp_freqs_cos.bind_dynamic(1, FWD_GROUP_TOKENS_DYN)
    csa_cmp_freqs_sin.bind_dynamic(1, FWD_GROUP_TOKENS_DYN)
    position_ids_local.bind_dynamic(1, FWD_TOKENS_DYN)
    input_ids.bind_dynamic(1, FWD_TOKENS_DYN)
    ori_slot_mapping_full.bind_dynamic(1, FWD_GROUP_TOKENS_DYN)
    position_ids_full.bind_dynamic(1, FWD_GROUP_TOKENS_DYN)
    hca_cmp_slot_mapping_full.bind_dynamic(1, FWD_GROUP_TOKENS_DYN)
    hca_state_slot_mapping_full.bind_dynamic(1, FWD_GROUP_TOKENS_DYN)
    csa_cmp_slot_mapping_full.bind_dynamic(1, FWD_GROUP_TOKENS_DYN)
    csa_idx_slot_mapping_full.bind_dynamic(1, FWD_GROUP_TOKENS_DYN)
    csa_state_slot_mapping_full.bind_dynamic(1, FWD_GROUP_TOKENS_DYN)
    csa_inner_state_slot_mapping_full.bind_dynamic(1, FWD_GROUP_TOKENS_DYN)

    if MOONEP_ENABLED:
        # MoonEP communication scratch.
        moonep_hist_buf = pld.alloc_window_buffer(MOONEP_HIST_SHAPE, dtype=pl.INT32)
        moonep_x_buf = pld.alloc_window_buffer(MOONEP_X_SHAPE, dtype=pl.INT8)
        moonep_y_buf = pld.alloc_window_buffer(MOONEP_Y_SHAPE, dtype=pl.BF16)
        moonep_signals_buf = pld.alloc_window_buffer(MOONEP_SIGNALS_SHAPE, dtype=pl.INT32)

        # Persistent per-layer weight cache and resident expert IDs.
        moonep_slot_w13_buf = pld.alloc_window_buffer(MOONEP_SLOT_W13_SHAPE, dtype=pl.INT8)
        moonep_slot_scales_buf = pld.alloc_window_buffer(MOONEP_SLOT_SCALES_SHAPE, dtype=pl.FP32)
        moonep_slot_w2_buf = pld.alloc_window_buffer(MOONEP_SLOT_W2_SHAPE, dtype=pl.INT8)
        moonep_resident_table_buf = pld.alloc_window_buffer(MOONEP_RESIDENT_TABLE_SHAPE, dtype=pl.INT32)
    else:
        recv_meta_buf = pld.alloc_window_buffer([PREFILL_MOE_FORWARD_SLOTS * N_RANKS, META_SLOTS], dtype=pl.INT32)
        recv_x_buf = pld.alloc_window_buffer([PREFILL_MOE_FORWARD_SLOTS * PREFILL_MOE_TOTAL_CAP, D], dtype=pl.INT8)
        recv_aux_buf = pld.alloc_window_buffer([PREFILL_MOE_FORWARD_SLOTS * PREFILL_MOE_TOTAL_CAP, PREFILL_MOE_SCALE_PAD], dtype=pl.FP32)
        arrived_buf = pld.alloc_window_buffer([PREFILL_MOE_FORWARD_SLOTS * N_RANKS, 1], dtype=pl.INT32)
        data_arrived_buf = pld.alloc_window_buffer([PREFILL_MOE_FORWARD_SLOTS * N_RANKS, 1], dtype=pl.INT32)
        routed_y_buf_buf = pld.alloc_window_buffer([PREFILL_MOE_TOTAL_CAP, D], dtype=pl.BF16)
        combine_arrived_buf = pld.alloc_window_buffer([N_RANKS, 1], dtype=pl.INT32)
        stage_done_buf = pld.alloc_window_buffer([N_RANKS, 1], dtype=pl.INT32)
    gather_window_buf = pld.alloc_window_buffer([PREFILL_GROUP_CAP, D], dtype=pl.BF16)
    gather_signal_buf = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    o_proj_wo_a_window_buf = pld.alloc_window_buffer([O_PROJ_WO_A_WINDOW_ROWS, O_PROJ_WO_A_WINDOW_COLS], dtype=pl.BF16)
    o_proj_wo_b_window_buf = pld.alloc_window_buffer([O_PROJ_WO_B_WINDOW_ROWS, O_PROJ_WO_B_WINDOW_COLS], dtype=pl.INT8)
    o_proj_weight_ready_buf = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    o_proj_weight_consumed_buf = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    lm_head_hidden_window_buf = pld.alloc_window_buffer([GROUP_LOGIT_ROWS, D], dtype=pl.BF16)
    lm_head_hidden_done_buf = pld.alloc_window_buffer([LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
    lm_head_logits_window_buf = pld.alloc_window_buffer([MAX_LOGIT_ROWS, LM_HEAD_VOCAB], dtype=pl.FP32)
    lm_head_logits_done_buf = pld.alloc_window_buffer([LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)

    for r in pl.range(pld.world_size()):
        if MOONEP_ENABLED:
            ep0 = pld.window(moonep_hist_buf, MOONEP_HIST_SHAPE, dtype=pl.INT32)
            ep1 = pld.window(moonep_x_buf, MOONEP_X_SHAPE, dtype=pl.INT8)
            ep2 = pld.window(moonep_y_buf, MOONEP_Y_SHAPE, dtype=pl.BF16)
            ep3 = pld.window(moonep_signals_buf, MOONEP_SIGNALS_SHAPE, dtype=pl.INT32)
            ep4 = pld.window(moonep_slot_w13_buf, MOONEP_SLOT_W13_SHAPE, dtype=pl.INT8)
            ep5 = pld.window(moonep_slot_scales_buf, MOONEP_SLOT_SCALES_SHAPE, dtype=pl.FP32)
            ep6 = pld.window(moonep_slot_w2_buf, MOONEP_SLOT_W2_SHAPE, dtype=pl.INT8)
            ep7 = pld.window(moonep_resident_table_buf, MOONEP_RESIDENT_TABLE_SHAPE, dtype=pl.INT32)
        else:
            ep0 = pld.window(recv_meta_buf, [PREFILL_MOE_FORWARD_SLOTS * N_RANKS, META_SLOTS], dtype=pl.INT32)
            ep1 = pld.window(recv_x_buf, [PREFILL_MOE_FORWARD_SLOTS * PREFILL_MOE_TOTAL_CAP, D], dtype=pl.INT8)
            ep2 = pld.window(recv_aux_buf, [PREFILL_MOE_FORWARD_SLOTS * PREFILL_MOE_TOTAL_CAP, PREFILL_MOE_SCALE_PAD], dtype=pl.FP32)
            ep3 = pld.window(arrived_buf, [PREFILL_MOE_FORWARD_SLOTS * N_RANKS, 1], dtype=pl.INT32)
            ep4 = pld.window(data_arrived_buf, [PREFILL_MOE_FORWARD_SLOTS * N_RANKS, 1], dtype=pl.INT32)
            ep5 = pld.window(routed_y_buf_buf, [PREFILL_MOE_TOTAL_CAP, D], dtype=pl.BF16)
            ep6 = pld.window(combine_arrived_buf, [N_RANKS, 1], dtype=pl.INT32)
            ep7 = pld.window(stage_done_buf, [N_RANKS, 1], dtype=pl.INT32)
        gather_window = pld.window(gather_window_buf, [PREFILL_GROUP_CAP, D], dtype=pl.BF16)
        gather_signal = pld.window(gather_signal_buf, [TP_SIZE, 1], dtype=pl.INT32)
        o_proj_wo_a_window = pld.window(
            o_proj_wo_a_window_buf, [O_PROJ_WO_A_WINDOW_ROWS, O_PROJ_WO_A_WINDOW_COLS], dtype=pl.BF16,
        )
        o_proj_wo_b_window = pld.window(
            o_proj_wo_b_window_buf, [O_PROJ_WO_B_WINDOW_ROWS, O_PROJ_WO_B_WINDOW_COLS], dtype=pl.INT8,
        )
        o_proj_weight_ready = pld.window(o_proj_weight_ready_buf, [TP_SIZE, 1], dtype=pl.INT32)
        o_proj_weight_consumed = pld.window(o_proj_weight_consumed_buf, [TP_SIZE, 1], dtype=pl.INT32)
        lm_head_hidden_window = pld.window(lm_head_hidden_window_buf, [GROUP_LOGIT_ROWS, D], dtype=pl.BF16)
        lm_head_hidden_done = pld.window(lm_head_hidden_done_buf, [LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
        lm_head_logits_window = pld.window(lm_head_logits_window_buf, [MAX_LOGIT_ROWS, LM_HEAD_VOCAB], dtype=pl.FP32)
        lm_head_logits_done = pld.window(lm_head_logits_done_buf, [LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
        prefill_fwd(
            embedding[r],
            query_start_loc[r], state_checkpoint_ends[r],
            hc_attn_fn[r], hc_attn_scale[r], hc_attn_base[r],
            attn_norm_w[r], wq_a[r], wq_b[r], wq_b_scale[r],
            wkv[r], gamma_cq[r], gamma_ckv[r],
            attn_sink[r], wo_a[r], wo_b[r], wo_b_scale[r],
            hca_cmp_wkv[r], hca_cmp_wgate[r], hca_cmp_ape[r],
            hca_cmp_norm_w[r],
            csa_cmp_wkv[r], csa_cmp_wgate[r], csa_cmp_ape[r],
            csa_cmp_norm_w[r],
            csa_hadamard_idx[r], csa_idx_wq_b[r],
            csa_idx_wq_b_scale[r], csa_weights_proj[r],
            csa_inner_wkv[r], csa_inner_wgate[r],
            csa_inner_ape[r], csa_inner_norm_w[r],
            hca_compress_state_block_table[r],
            csa_compress_state_block_table[r],
            csa_inner_compress_state_block_table[r],
            swa_freqs_cos[r], swa_freqs_sin[r],
            compressed_freqs_cos[r], compressed_freqs_sin[r],
            hca_cmp_freqs_cos[r], hca_cmp_freqs_sin[r],
            csa_cmp_freqs_cos[r], csa_cmp_freqs_sin[r],
            ori_block_table[r], hca_cmp_block_table[r],
            csa_cmp_block_table[r], idx_block_table[r],
            ori_slot_mapping_full[r], position_ids_local[r],
            position_ids_full[r], input_ids[r],
            hca_cmp_slot_mapping_full[r], hca_state_slot_mapping_full[r],
            csa_cmp_slot_mapping_full[r], csa_idx_slot_mapping_full[r],
            csa_state_slot_mapping_full[r], csa_inner_state_slot_mapping_full[r],
            hc_ffn_fn[r], hc_ffn_scale[r], hc_ffn_base[r],
            norm_w[r], gate_w[r], gate_bias[r], tid2eid[r],
            routed_w1[r], routed_w1_scale[r],
            routed_w3[r], routed_w3_scale[r],
            routed_w2[r], routed_w2_scale[r],
            shared_w1[r], shared_w1_scale[r],
            shared_w3[r], shared_w3_scale[r],
            shared_w2[r], shared_w2_scale[r],
            hc_head_fn[r], hc_head_scale[r], hc_head_base[r],
            final_norm_w[r], lm_head_weight[r], logit_row_indices[r],
            grammar_mask[r],
            ep0, ep1, ep2, ep3, ep4, ep5, ep6, ep7,
            gather_window, gather_signal,
            o_proj_wo_a_window, o_proj_wo_b_window,
            o_proj_weight_ready, o_proj_weight_consumed,
            lm_head_hidden_window, lm_head_hidden_done,
            lm_head_logits_window, lm_head_logits_done,
            eplb_mapping_ph, eplb_replicas_ph, eplb_load_ph, eplb_control_ph,
            kv_cache[r],
            hca_cmp_kv[r], csa_cmp_kv[r],
            hca_compress_state[r],
            csa_compress_state[r],
            csa_inner_compress_state[r], idx_kv_cache[r], idx_kv_scale[r],
            attn_stage[r],
            x_hc[r],
            o_proj_wo_a_full[r], o_proj_wo_b_full[r],
            x_mixed[r],
            post_ffn[r], comb_ffn[r], ffn_out[r],
            dspark_target_hidden[r],
            x_out[r], logits[r], sampled_ids[r],
            r,
            device=r,
        )


@pl.jit.host
def l3_prefill_fwd_eplb(
    embedding: pl.Tensor[[N_RANKS, FWD_GROUP_TOKENS_DYN, D], pl.BF16],
    query_start_loc: pl.Tensor[[N_RANKS, QUERY_START_LOC_DYN], pl.INT32],
    state_checkpoint_ends: pl.Tensor[[N_RANKS, REQUESTS_DYN, CHECKPOINT_TILES_DYN, CHECKPOINTS_PER_TILE], pl.INT32],
    hc_attn_fn: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * 3], pl.FP32],
    hc_attn_base: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * MIX_HC], pl.FP32],
    attn_norm_w: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * D], pl.BF16],
    wq_a: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS, D, Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS, Q_LORA, H * HEAD_DIM], pl.INT8],
    wq_b_scale: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * H * HEAD_DIM], pl.FP32],
    wkv: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * D, HEAD_DIM], pl.BF16],
    gamma_cq: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * Q_LORA], pl.BF16],
    gamma_ckv: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * H], pl.FP32],
    wo_a: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * O_PROJ_LOCAL_GROUPS, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * O_PROJ_LOCAL_GROUPS, D, O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * D], pl.FP32],
    hca_cmp_wkv: pl.Tensor[[N_RANKS, HCA_NUM_LAYERS * HCA_MAIN_OUT_DIM, D], pl.BF16],
    hca_cmp_wgate: pl.Tensor[[N_RANKS, HCA_NUM_LAYERS * HCA_MAIN_OUT_DIM, D], pl.BF16],
    hca_cmp_ape: pl.Tensor[[N_RANKS, HCA_NUM_LAYERS * HCA_COMPRESS_RATIO, HCA_MAIN_OUT_DIM], pl.FP32],
    hca_cmp_norm_w: pl.Tensor[[N_RANKS, HCA_NUM_LAYERS * HEAD_DIM], pl.BF16],
    csa_cmp_wkv: pl.Tensor[[N_RANKS, CSA_NUM_LAYERS * CSA_MAIN_OUT_DIM, D], pl.BF16],
    csa_cmp_wgate: pl.Tensor[[N_RANKS, CSA_NUM_LAYERS * CSA_MAIN_OUT_DIM, D], pl.BF16],
    csa_cmp_ape: pl.Tensor[[N_RANKS, CSA_NUM_LAYERS * CSA_COMPRESS_RATIO, CSA_MAIN_OUT_DIM], pl.FP32],
    csa_cmp_norm_w: pl.Tensor[[N_RANKS, CSA_NUM_LAYERS * HEAD_DIM], pl.BF16],
    csa_hadamard_idx: pl.Tensor[[N_RANKS, CSA_NUM_LAYERS * IDX_HEAD_DIM, IDX_HEAD_DIM], pl.BF16],
    csa_idx_wq_b: pl.Tensor[[N_RANKS, CSA_NUM_LAYERS * Q_LORA, IDX_N_HEADS * IDX_HEAD_DIM], pl.INT8],
    csa_idx_wq_b_scale: pl.Tensor[[N_RANKS, CSA_NUM_LAYERS * IDX_N_HEADS * IDX_HEAD_DIM], pl.FP32],
    csa_weights_proj: pl.Tensor[[N_RANKS, CSA_NUM_LAYERS, D, IDX_N_HEADS], pl.BF16],
    csa_inner_wkv: pl.Tensor[[N_RANKS, CSA_NUM_LAYERS * INNER_OUT_DIM, D], pl.BF16],
    csa_inner_wgate: pl.Tensor[[N_RANKS, CSA_NUM_LAYERS * INNER_OUT_DIM, D], pl.BF16],
    csa_inner_ape: pl.Tensor[[N_RANKS, CSA_NUM_LAYERS * CSA_COMPRESS_RATIO, INNER_OUT_DIM], pl.FP32],
    csa_inner_norm_w: pl.Tensor[[N_RANKS, CSA_NUM_LAYERS * IDX_HEAD_DIM], pl.BF16],
    hca_compress_state_block_table: pl.Tensor[[N_RANKS, REQUESTS_DYN, HCA_STATE_MAX_BLOCKS], pl.INT32],
    csa_compress_state_block_table: pl.Tensor[[N_RANKS, REQUESTS_DYN, CSA_STATE_MAX_BLOCKS], pl.INT32],
    csa_inner_compress_state_block_table: pl.Tensor[[N_RANKS, REQUESTS_DYN, INNER_STATE_MAX_BLOCKS], pl.INT32],
    swa_freqs_cos: pl.Tensor[[N_RANKS, FWD_GROUP_TOKENS_DYN, ROPE_HEAD_DIM], pl.BF16],
    swa_freqs_sin: pl.Tensor[[N_RANKS, FWD_GROUP_TOKENS_DYN, ROPE_HEAD_DIM], pl.BF16],
    compressed_freqs_cos: pl.Tensor[[N_RANKS, FWD_GROUP_TOKENS_DYN, ROPE_HEAD_DIM], pl.BF16],
    compressed_freqs_sin: pl.Tensor[[N_RANKS, FWD_GROUP_TOKENS_DYN, ROPE_HEAD_DIM], pl.BF16],
    hca_cmp_freqs_cos: pl.Tensor[[N_RANKS, FWD_GROUP_TOKENS_DYN, ROPE_HEAD_DIM], pl.BF16],
    hca_cmp_freqs_sin: pl.Tensor[[N_RANKS, FWD_GROUP_TOKENS_DYN, ROPE_HEAD_DIM], pl.BF16],
    csa_cmp_freqs_cos: pl.Tensor[[N_RANKS, FWD_GROUP_TOKENS_DYN, ROPE_HEAD_DIM], pl.BF16],
    csa_cmp_freqs_sin: pl.Tensor[[N_RANKS, FWD_GROUP_TOKENS_DYN, ROPE_HEAD_DIM], pl.BF16],
    ori_block_table: pl.Tensor[[N_RANKS, REQUESTS_DYN, SPARSE_ORI_MAX_BLOCKS], pl.INT32],
    hca_cmp_block_table: pl.Tensor[[N_RANKS, REQUESTS_DYN, HCA_CMP_MAX_BLOCKS], pl.INT32],
    csa_cmp_block_table: pl.Tensor[[N_RANKS, REQUESTS_DYN, CSA_CMP_MAX_BLOCKS], pl.INT32],
    idx_block_table: pl.Tensor[[N_RANKS, REQUESTS_DYN, IDX_CACHE_MAX_BLOCKS], pl.INT32],
    ori_slot_mapping_full: pl.Tensor[[N_RANKS, FWD_GROUP_TOKENS_DYN], pl.INT64],
    position_ids_local: pl.Tensor[[N_RANKS, FWD_TOKENS_DYN], pl.INT32],
    position_ids_full: pl.Tensor[[N_RANKS, FWD_GROUP_TOKENS_DYN], pl.INT32],
    input_ids: pl.Tensor[[N_RANKS, FWD_TOKENS_DYN], pl.INT64],
    hca_cmp_slot_mapping_full: pl.Tensor[[N_RANKS, FWD_GROUP_TOKENS_DYN], pl.INT64],
    hca_state_slot_mapping_full: pl.Tensor[[N_RANKS, FWD_GROUP_TOKENS_DYN], pl.INT64],
    csa_cmp_slot_mapping_full: pl.Tensor[[N_RANKS, FWD_GROUP_TOKENS_DYN], pl.INT64],
    csa_idx_slot_mapping_full: pl.Tensor[[N_RANKS, FWD_GROUP_TOKENS_DYN], pl.INT64],
    csa_state_slot_mapping_full: pl.Tensor[[N_RANKS, FWD_GROUP_TOKENS_DYN], pl.INT64],
    csa_inner_state_slot_mapping_full: pl.Tensor[[N_RANKS, FWD_GROUP_TOKENS_DYN], pl.INT64],
    hc_ffn_fn: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * 3], pl.FP32],
    hc_ffn_base: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * MIX_HC], pl.FP32],
    norm_w: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * D], pl.BF16],
    gate_w: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * N_EXPERTS_GLOBAL, D], pl.FP32],
    gate_bias: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * N_EXPERTS_GLOBAL], pl.FP32],
    tid2eid: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * VOCAB, TOPK], pl.INT32],
    routed_w1: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * N_LOCAL, MOE_INTER, D], pl.INT8],
    routed_w1_scale: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * N_LOCAL, MOE_INTER], pl.FP32],
    routed_w3: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * N_LOCAL, MOE_INTER, D], pl.INT8],
    routed_w3_scale: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * N_LOCAL, MOE_INTER], pl.FP32],
    routed_w2: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * N_LOCAL, D, MOE_INTER], pl.INT8],
    routed_w2_scale: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * N_LOCAL, D], pl.FP32],
    shared_w1: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS, MOE_INTER, D], pl.INT8],
    shared_w1_scale: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * MOE_INTER], pl.FP32],
    shared_w3: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS, MOE_INTER, D], pl.INT8],
    shared_w3_scale: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * MOE_INTER], pl.FP32],
    shared_w2: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS, D, MOE_INTER], pl.INT8],
    shared_w2_scale: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * D], pl.FP32],
    hc_head_fn: pl.Tensor[[N_RANKS, HC_MULT, HC_DIM], pl.FP32],
    hc_head_scale: pl.Tensor[[N_RANKS, 1], pl.FP32],
    hc_head_base: pl.Tensor[[N_RANKS, HC_MULT], pl.FP32],
    final_norm_w: pl.Tensor[[N_RANKS, D], pl.BF16],
    lm_head_weight: pl.Tensor[[N_RANKS, VOCAB_PER_TP, D], pl.BF16],
    logit_row_indices: pl.Tensor[[N_RANKS, MAX_LOGIT_ROWS], pl.INT32],
    grammar_mask: pl.Tensor[[N_RANKS, MAX_LOGIT_ROWS, GREEDY_GRID_ROWS, GRAMMAR_SEGMENT_WORDS], pl.INT16],
    eplb_mapping: pl.Tensor[[N_RANKS, EPLB_BANK_ROWS, N_RANKS], pl.INT32],
    eplb_replicas: pl.Tensor[[N_RANKS, EPLB_BANK_ROWS], pl.INT32],
    eplb_control: pl.Tensor[[N_RANKS, 2], pl.INT32],
    kv_cache: pl.InOut[pl.Tensor[[N_RANKS, FWD_ORI_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16]],
    hca_cmp_kv: pl.InOut[pl.Tensor[[N_RANKS, FWD_HCA_CMP_BLOCK_NUM_DYN, HCA_CMP_STORAGE_BLOCK_SIZE, 1, HEAD_DIM], pl.BF16]],
    csa_cmp_kv: pl.InOut[pl.Tensor[[N_RANKS, FWD_CSA_CMP_BLOCK_NUM_DYN, CSA_CMP_STORAGE_BLOCK_SIZE, 1, HEAD_DIM], pl.BF16]],
    hca_compress_state: pl.InOut[pl.Tensor[[N_RANKS, FWD_HCA_STATE_BLOCK_NUM_DYN, HCA_STATE_BLOCK_SIZE, HCA_COMPRESS_STATE_DIM], pl.FP32]],
    csa_compress_state: pl.InOut[pl.Tensor[[N_RANKS, FWD_CSA_STATE_BLOCK_NUM_DYN, CSA_STATE_BLOCK_SIZE, CSA_COMPRESS_STATE_DIM], pl.FP32]],
    csa_inner_compress_state: pl.InOut[pl.Tensor[[N_RANKS, FWD_INNER_STATE_BLOCK_NUM_DYN, INNER_STATE_BLOCK_SIZE, CSA_INNER_COMPRESS_STATE_DIM], pl.FP32]],
    idx_kv_cache: pl.InOut[pl.Tensor[[N_RANKS, FWD_IDX_BLOCK_NUM_DYN, CSA_CMP_STORAGE_BLOCK_SIZE, 1, IDX_HEAD_DIM], pl.INT8]],
    idx_kv_scale: pl.InOut[pl.Tensor[[N_RANKS, FWD_IDX_BLOCK_NUM_DYN, CSA_CMP_STORAGE_BLOCK_SIZE, 1, 1], pl.FP32]],
    attn_stage: pl.InOut[pl.Tensor[[N_RANKS, FWD_GROUP_TOKENS_DYN, HC_MULT, D], pl.FP32]],
    x_hc: pl.Out[pl.Tensor[[N_RANKS, FWD_GROUP_TOKENS_DYN, HC_MULT, D], pl.FP32]],
    o_proj_wo_a_full: pl.Out[pl.Tensor[[N_RANKS, O_PROJ_SCRATCH_GROUPS, O_PROJ_SCRATCH_RANK, O_PROJ_SCRATCH_INPUT], pl.BF16]],
    o_proj_wo_b_full: pl.Out[pl.Tensor[[N_RANKS, O_PROJ_SCRATCH_GROUPS, O_PROJ_SCRATCH_D, O_LORA], pl.INT8]],
    x_mixed: pl.Out[pl.Tensor[[N_RANKS, FWD_GROUP_TOKENS_DYN, D], pl.BF16]],
    post_ffn: pl.Out[pl.Tensor[[N_RANKS, FWD_GROUP_TOKENS_DYN, HC_MULT], pl.FP32]],
    comb_ffn: pl.Out[pl.Tensor[[N_RANKS, FWD_GROUP_TOKENS_DYN, HC_MULT * HC_MULT], pl.FP32]],
    ffn_out: pl.Out[pl.Tensor[[N_RANKS, FWD_TOKENS_DYN, D], pl.BF16]],
    dspark_target_hidden: pl.Out[pl.Tensor[[N_RANKS, FWD_TOKENS_DYN, MAIN_HIDDEN_DIM], pl.BF16]],
    x_out: pl.Out[pl.Tensor[[N_RANKS, FWD_GROUP_TOKENS_DYN, D], pl.BF16]],
    logits: pl.Out[pl.Tensor[[N_RANKS, MAX_LOGIT_ROWS, LM_HEAD_VOCAB], pl.FP32]],
    sampled_ids: pl.Out[pl.Tensor[[N_RANKS, MAX_LOGIT_ROWS, SAMPLED_IDS_PAD], pl.INT32]],
    eplb_load: pl.InOut[pl.Tensor[[N_RANKS, EPLB_LAYERS, META_SLOTS], pl.INT32]],
) -> None:
    """EPLB HOST ABI v2. Run layer-major DSA-CP over a caller-padded physical token extent.

    Packed request boundaries are provided by a monotonic ``query_start_loc``
    that starts at zero and ends at total logical length ``N``. Its request
    count must match the leading dimension of every request-indexed block table,
    and metadata must be identical within a TP group. Each TP group supplies
    ``P = align_up(N, TP_SIZE)`` full rows and each rank supplies
    ``L = P // TP_SIZE`` local rows. Callers zero padded ``embedding`` and
    ``input_ids``, use non-aliasing synthetic positions and ``-1`` cache/state
    mappings for padding, and restrict live ``logit_row_indices`` to ``[0, N)``.
    The device expands ``embedding`` into ``x_hc`` and writes the final HC state there.
    The device schedule, including MoE collectives, runs over physical P/L.
    """
    embedding.bind_dynamic(1, FWD_GROUP_TOKENS_DYN)
    x_hc.bind_dynamic(1, FWD_GROUP_TOKENS_DYN)
    query_start_loc.bind_dynamic(1, QUERY_START_LOC_DYN)
    state_checkpoint_ends.bind_dynamic(1, REQUESTS_DYN)
    state_checkpoint_ends.bind_dynamic(2, CHECKPOINT_TILES_DYN)
    hca_compress_state_block_table.bind_dynamic(1, REQUESTS_DYN)
    csa_compress_state_block_table.bind_dynamic(1, REQUESTS_DYN)
    csa_inner_compress_state_block_table.bind_dynamic(1, REQUESTS_DYN)
    ori_block_table.bind_dynamic(1, REQUESTS_DYN)
    hca_cmp_block_table.bind_dynamic(1, REQUESTS_DYN)
    csa_cmp_block_table.bind_dynamic(1, REQUESTS_DYN)
    idx_block_table.bind_dynamic(1, REQUESTS_DYN)
    dspark_target_hidden.bind_dynamic(1, FWD_TOKENS_DYN)
    x_out.bind_dynamic(1, FWD_GROUP_TOKENS_DYN)
    attn_stage.bind_dynamic(1, FWD_GROUP_TOKENS_DYN)
    x_mixed.bind_dynamic(1, FWD_GROUP_TOKENS_DYN)
    post_ffn.bind_dynamic(1, FWD_GROUP_TOKENS_DYN)
    comb_ffn.bind_dynamic(1, FWD_GROUP_TOKENS_DYN)
    ffn_out.bind_dynamic(1, FWD_TOKENS_DYN)
    swa_freqs_cos.bind_dynamic(1, FWD_GROUP_TOKENS_DYN)
    swa_freqs_sin.bind_dynamic(1, FWD_GROUP_TOKENS_DYN)
    compressed_freqs_cos.bind_dynamic(1, FWD_GROUP_TOKENS_DYN)
    compressed_freqs_sin.bind_dynamic(1, FWD_GROUP_TOKENS_DYN)
    hca_cmp_freqs_cos.bind_dynamic(1, FWD_GROUP_TOKENS_DYN)
    hca_cmp_freqs_sin.bind_dynamic(1, FWD_GROUP_TOKENS_DYN)
    csa_cmp_freqs_cos.bind_dynamic(1, FWD_GROUP_TOKENS_DYN)
    csa_cmp_freqs_sin.bind_dynamic(1, FWD_GROUP_TOKENS_DYN)
    position_ids_local.bind_dynamic(1, FWD_TOKENS_DYN)
    input_ids.bind_dynamic(1, FWD_TOKENS_DYN)
    ori_slot_mapping_full.bind_dynamic(1, FWD_GROUP_TOKENS_DYN)
    position_ids_full.bind_dynamic(1, FWD_GROUP_TOKENS_DYN)
    hca_cmp_slot_mapping_full.bind_dynamic(1, FWD_GROUP_TOKENS_DYN)
    hca_state_slot_mapping_full.bind_dynamic(1, FWD_GROUP_TOKENS_DYN)
    csa_cmp_slot_mapping_full.bind_dynamic(1, FWD_GROUP_TOKENS_DYN)
    csa_idx_slot_mapping_full.bind_dynamic(1, FWD_GROUP_TOKENS_DYN)
    csa_state_slot_mapping_full.bind_dynamic(1, FWD_GROUP_TOKENS_DYN)
    csa_inner_state_slot_mapping_full.bind_dynamic(1, FWD_GROUP_TOKENS_DYN)

    recv_meta_buf = pld.alloc_window_buffer([PREFILL_MOE_FORWARD_SLOTS * N_RANKS, META_SLOTS], dtype=pl.INT32)
    recv_x_buf = pld.alloc_window_buffer([PREFILL_MOE_FORWARD_SLOTS * PREFILL_MOE_TOTAL_CAP, D], dtype=pl.INT8)
    recv_aux_buf = pld.alloc_window_buffer([PREFILL_MOE_FORWARD_SLOTS * PREFILL_MOE_TOTAL_CAP, PREFILL_MOE_SCALE_PAD], dtype=pl.FP32)
    arrived_buf = pld.alloc_window_buffer([PREFILL_MOE_FORWARD_SLOTS * N_RANKS, 1], dtype=pl.INT32)
    data_arrived_buf = pld.alloc_window_buffer([PREFILL_MOE_FORWARD_SLOTS * N_RANKS, 1], dtype=pl.INT32)
    routed_y_buf_buf = pld.alloc_window_buffer([PREFILL_MOE_TOTAL_CAP, D], dtype=pl.BF16)
    combine_arrived_buf = pld.alloc_window_buffer([N_RANKS, 1], dtype=pl.INT32)
    stage_done_buf = pld.alloc_window_buffer([N_RANKS, 1], dtype=pl.INT32)
    gather_window_buf = pld.alloc_window_buffer([PREFILL_GROUP_CAP, D], dtype=pl.BF16)
    gather_signal_buf = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    o_proj_wo_a_window_buf = pld.alloc_window_buffer([O_PROJ_WO_A_WINDOW_ROWS, O_PROJ_WO_A_WINDOW_COLS], dtype=pl.BF16)
    o_proj_wo_b_window_buf = pld.alloc_window_buffer([O_PROJ_WO_B_WINDOW_ROWS, O_PROJ_WO_B_WINDOW_COLS], dtype=pl.INT8)
    o_proj_weight_ready_buf = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    o_proj_weight_consumed_buf = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    lm_head_hidden_window_buf = pld.alloc_window_buffer([GROUP_LOGIT_ROWS, D], dtype=pl.BF16)
    lm_head_hidden_done_buf = pld.alloc_window_buffer([LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
    lm_head_logits_window_buf = pld.alloc_window_buffer([MAX_LOGIT_ROWS, LM_HEAD_VOCAB], dtype=pl.FP32)
    lm_head_logits_done_buf = pld.alloc_window_buffer([LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)

    for r in pl.range(pld.world_size()):
        recv_meta = pld.window(recv_meta_buf, [PREFILL_MOE_FORWARD_SLOTS * N_RANKS, META_SLOTS], dtype=pl.INT32)
        recv_x = pld.window(recv_x_buf, [PREFILL_MOE_FORWARD_SLOTS * PREFILL_MOE_TOTAL_CAP, D], dtype=pl.INT8)
        recv_aux = pld.window(recv_aux_buf, [PREFILL_MOE_FORWARD_SLOTS * PREFILL_MOE_TOTAL_CAP, PREFILL_MOE_SCALE_PAD], dtype=pl.FP32)
        arrived = pld.window(arrived_buf, [PREFILL_MOE_FORWARD_SLOTS * N_RANKS, 1], dtype=pl.INT32)
        data_arrived = pld.window(data_arrived_buf, [PREFILL_MOE_FORWARD_SLOTS * N_RANKS, 1], dtype=pl.INT32)
        routed_y_buf = pld.window(routed_y_buf_buf, [PREFILL_MOE_TOTAL_CAP, D], dtype=pl.BF16)
        combine_arrived = pld.window(combine_arrived_buf, [N_RANKS, 1], dtype=pl.INT32)
        stage_done = pld.window(stage_done_buf, [N_RANKS, 1], dtype=pl.INT32)
        gather_window = pld.window(gather_window_buf, [PREFILL_GROUP_CAP, D], dtype=pl.BF16)
        gather_signal = pld.window(gather_signal_buf, [TP_SIZE, 1], dtype=pl.INT32)
        o_proj_wo_a_window = pld.window(
            o_proj_wo_a_window_buf, [O_PROJ_WO_A_WINDOW_ROWS, O_PROJ_WO_A_WINDOW_COLS], dtype=pl.BF16,
        )
        o_proj_wo_b_window = pld.window(
            o_proj_wo_b_window_buf, [O_PROJ_WO_B_WINDOW_ROWS, O_PROJ_WO_B_WINDOW_COLS], dtype=pl.INT8,
        )
        o_proj_weight_ready = pld.window(o_proj_weight_ready_buf, [TP_SIZE, 1], dtype=pl.INT32)
        o_proj_weight_consumed = pld.window(o_proj_weight_consumed_buf, [TP_SIZE, 1], dtype=pl.INT32)
        lm_head_hidden_window = pld.window(lm_head_hidden_window_buf, [GROUP_LOGIT_ROWS, D], dtype=pl.BF16)
        lm_head_hidden_done = pld.window(lm_head_hidden_done_buf, [LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
        lm_head_logits_window = pld.window(lm_head_logits_window_buf, [MAX_LOGIT_ROWS, LM_HEAD_VOCAB], dtype=pl.FP32)
        lm_head_logits_done = pld.window(lm_head_logits_done_buf, [LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
        prefill_fwd(
            embedding[r],
            query_start_loc[r], state_checkpoint_ends[r],
            hc_attn_fn[r], hc_attn_scale[r], hc_attn_base[r],
            attn_norm_w[r], wq_a[r], wq_b[r], wq_b_scale[r],
            wkv[r], gamma_cq[r], gamma_ckv[r],
            attn_sink[r], wo_a[r], wo_b[r], wo_b_scale[r],
            hca_cmp_wkv[r], hca_cmp_wgate[r], hca_cmp_ape[r],
            hca_cmp_norm_w[r],
            csa_cmp_wkv[r], csa_cmp_wgate[r], csa_cmp_ape[r],
            csa_cmp_norm_w[r],
            csa_hadamard_idx[r], csa_idx_wq_b[r],
            csa_idx_wq_b_scale[r], csa_weights_proj[r],
            csa_inner_wkv[r], csa_inner_wgate[r],
            csa_inner_ape[r], csa_inner_norm_w[r],
            hca_compress_state_block_table[r],
            csa_compress_state_block_table[r],
            csa_inner_compress_state_block_table[r],
            swa_freqs_cos[r], swa_freqs_sin[r],
            compressed_freqs_cos[r], compressed_freqs_sin[r],
            hca_cmp_freqs_cos[r], hca_cmp_freqs_sin[r],
            csa_cmp_freqs_cos[r], csa_cmp_freqs_sin[r],
            ori_block_table[r], hca_cmp_block_table[r],
            csa_cmp_block_table[r], idx_block_table[r],
            ori_slot_mapping_full[r], position_ids_local[r],
            position_ids_full[r], input_ids[r],
            hca_cmp_slot_mapping_full[r], hca_state_slot_mapping_full[r],
            csa_cmp_slot_mapping_full[r], csa_idx_slot_mapping_full[r],
            csa_state_slot_mapping_full[r], csa_inner_state_slot_mapping_full[r],
            hc_ffn_fn[r], hc_ffn_scale[r], hc_ffn_base[r],
            norm_w[r], gate_w[r], gate_bias[r], tid2eid[r],
            routed_w1[r], routed_w1_scale[r],
            routed_w3[r], routed_w3_scale[r],
            routed_w2[r], routed_w2_scale[r],
            shared_w1[r], shared_w1_scale[r],
            shared_w3[r], shared_w3_scale[r],
            shared_w2[r], shared_w2_scale[r],
            hc_head_fn[r], hc_head_scale[r], hc_head_base[r],
            final_norm_w[r], lm_head_weight[r], logit_row_indices[r],
            grammar_mask[r],
            recv_meta, recv_x, recv_aux,
            arrived, data_arrived, routed_y_buf, combine_arrived,
            stage_done,
            gather_window, gather_signal,
            o_proj_wo_a_window, o_proj_wo_b_window,
            o_proj_weight_ready, o_proj_weight_consumed,
            lm_head_hidden_window, lm_head_hidden_done,
            lm_head_logits_window, lm_head_logits_done,
            eplb_mapping[r], eplb_replicas[r], eplb_load[r], eplb_control[r],
            kv_cache[r],
            hca_cmp_kv[r], csa_cmp_kv[r],
            hca_compress_state[r],
            csa_compress_state[r],
            csa_inner_compress_state[r], idx_kv_cache[r], idx_kv_scale[r],
            attn_stage[r],
            x_hc[r],
            o_proj_wo_a_full[r], o_proj_wo_b_full[r],
            x_mixed[r],
            post_ffn[r], comb_ffn[r], ffn_out[r],
            dspark_target_hidden[r],
            x_out[r], logits[r], sampled_ids[r],
            r,
            device=r,
        )


if MOONEP_ENABLED:
    class _IncompatibleEplbEntry:
        param_names = l3_prefill_fwd_eplb.param_names

        def __call__(self, *args, **kwargs):
            check_moonep_layout(True, NUM_REDUNDANT_EXPERTS)

        compile = __call__

    l3_prefill_fwd_eplb = _IncompatibleEplbEntry()


# Kernel-only smoke fixtures.
def _layer_count(name):
    if name in CSA_LAYER_STACKED_NAMES:
        return CSA_NUM_LAYERS
    if name in HCA_LAYER_STACKED_NAMES:
        return HCA_NUM_LAYERS
    if name in FWD_LAYER_STACKED_NAMES:
        return FWD_NUM_LAYERS
    return 1


def _expand_rank_axis(value, torch):
    """Replicate one TP-group fixture across all EP ranks."""
    rank_count = value.shape[0]
    if rank_count == N_RANKS:
        return value.contiguous()
    if rank_count != TP_SIZE:
        raise ValueError(f"fixture rank axis must be TP={TP_SIZE} or EP={N_RANKS}, got {rank_count}")
    repeats = [N_RANKS // TP_SIZE, *([1] * (value.ndim - 1))]
    return value.repeat(*repeats).contiguous()


def _make_stacked_spec(name, base_specs, cache_block_nums=None):
    import torch
    from golden import TensorSpec

    spec = base_specs[name]
    count = _layer_count(name)
    unit_shape = list(spec.shape[1:])
    if cache_block_nums and name in cache_block_nums:
        unit_shape[0] = cache_block_nums[name]
    flatten_layers = name in FLATTENED_LAYER_STACKED_NAMES
    if flatten_layers:
        packed_shape = [N_RANKS, count * unit_shape[0], *unit_shape[1:]]
    else:
        packed_shape = [N_RANKS, count, *unit_shape]

    def init_value():
        if cache_block_nums and name in cache_block_nums:
            return torch.zeros(packed_shape, dtype=spec.dtype)
        if name == "tid2eid":
            token_ids = torch.arange(VOCAB, dtype=torch.int32).view(VOCAB, 1)
            topk_ids = torch.arange(TOPK, dtype=torch.int32).view(1, TOPK)
            rows = []
            for layer in range(count):
                rows.append((token_ids * TOPK + topk_ids + layer * TOPK) % N_EXPERTS_GLOBAL)
            packed = torch.cat(rows, dim=0)
            return packed.unsqueeze(0).expand(N_RANKS, -1, -1).contiguous()
        layer_values = [_expand_rank_axis(_spec_value(spec, torch), torch) for _ in range(count)]
        if flatten_layers:
            return torch.cat(layer_values, dim=1)
        return torch.stack(layer_values, dim=1)

    # Mutable caches are fixture outputs.
    return TensorSpec(name, packed_shape, spec.dtype, init_value=init_value)


def _make_o_proj_tp_stacked_spec(name, base_specs):
    """Pack 43 resident output-projection layers in TP-sharded layout."""
    import torch
    from golden import TensorSpec

    spec = base_specs[name]
    if name == "wo_a":
        packed_shape = [N_RANKS, FWD_NUM_LAYERS * O_PROJ_LOCAL_GROUPS, O_LORA, O_GROUP_IN]
    elif name == "wo_b":
        packed_shape = [N_RANKS, FWD_NUM_LAYERS * O_PROJ_LOCAL_GROUPS, D, O_LORA]
    else:
        raise ValueError(f"unsupported o-projection TP weight {name!r}")

    def init_value():
        packed = torch.empty(packed_shape, dtype=spec.dtype)
        for layer in range(FWD_NUM_LAYERS):
            full = _spec_value(spec, torch)
            source_ranks = full.shape[0]
            if source_ranks not in {TP_SIZE, N_RANKS}:
                raise ValueError(f"{name} fixture rank axis must be TP={TP_SIZE} or EP={N_RANKS}, got {source_ranks}")
            for rank in range(N_RANKS):
                source_rank = rank if source_ranks == N_RANKS else rank % TP_SIZE
                # Both wo_a and wo_b bank-stack along the leading O_PROJ_LOCAL_GROUPS axis.
                layer_start = layer * O_PROJ_LOCAL_GROUPS
                target = packed[rank, layer_start : layer_start + O_PROJ_LOCAL_GROUPS]
                source = full[source_rank]
                target.copy_(source)
        return packed

    return TensorSpec(name, packed_shape, spec.dtype, init_value=init_value)


def _make_shared_spec(name, base_specs):
    import torch
    from golden import TensorSpec

    spec = base_specs[name]

    def init_value():
        return _expand_rank_axis(_spec_value(spec, torch), torch)

    return TensorSpec(name, [N_RANKS, *spec.shape[1:]], spec.dtype, init_value=init_value)


def _align_up(value, alignment):
    """Round a positive host-side extent up to the CP alignment."""
    return (value + alignment - 1) // alignment * alignment


def _global_token_index_map(local_tokens, torch):
    """Map each rank-local row to its TP-group prompt token."""
    local_row = torch.arange(local_tokens, dtype=torch.int64)
    rank_rows = [(rank % TP_SIZE) * local_tokens + local_row for rank in range(N_RANKS)]
    return torch.stack(rank_rows, dim=0).contiguous()


# Canonical host-tensor order for a single unified prefill layer.
HOST_TENSOR_ORDER = (
    "x_hc", "query_start_loc", "state_checkpoint_ends",
    "hc_attn_fn", "hc_attn_scale", "hc_attn_base", "attn_norm_w",
    "wq_a", "wq_b", "wq_b_scale", "wkv", "gamma_cq", "gamma_ckv",
    "swa_freqs_cos", "swa_freqs_sin",
    "compressed_freqs_cos", "compressed_freqs_sin",
    "hca_cmp_freqs_cos", "hca_cmp_freqs_sin",
    "csa_cmp_freqs_cos", "csa_cmp_freqs_sin",
    "hca_cmp_wkv", "hca_cmp_wgate", "hca_cmp_ape", "hca_cmp_norm_w",
    "hca_compress_state_block_table",
    "csa_cmp_wkv", "csa_cmp_wgate", "csa_cmp_ape", "csa_cmp_norm_w",
    "csa_compress_state_block_table",
    "csa_hadamard_idx", "csa_idx_wq_b", "csa_idx_wq_b_scale", "csa_weights_proj",
    "csa_inner_wkv", "csa_inner_wgate", "csa_inner_ape", "csa_inner_norm_w",
    "csa_inner_compress_state_block_table",
    "ori_block_table", "ori_slot_mapping_full",
    "hca_cmp_block_table", "csa_cmp_block_table",
    "idx_block_table",
    "position_ids_local", "position_ids_full",
    "hca_cmp_slot_mapping_full", "hca_state_slot_mapping_full",
    "csa_cmp_slot_mapping_full", "csa_idx_slot_mapping_full", "csa_state_slot_mapping_full",
    "csa_inner_state_slot_mapping_full",
    "attn_sink", "wo_a", "wo_b", "wo_b_scale",
    "hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base", "norm_w",
    "gate_w", "gate_bias", "tid2eid", "input_ids",
    "routed_w1", "routed_w1_scale", "routed_w3", "routed_w3_scale",
    "routed_w2", "routed_w2_scale",
    "shared_w1", "shared_w1_scale", "shared_w3", "shared_w3_scale",
    "shared_w2", "shared_w2_scale",
    "hca_compress_state", "csa_compress_state", "csa_inner_compress_state",
    "kv_cache", "hca_cmp_kv", "csa_cmp_kv", "idx_kv_cache", "idx_kv_scale",
    "x_next",
)


def _spec_value(spec, torch):
    init_value = getattr(spec, "init_value", None)
    if callable(init_value):
        return init_value()
    if init_value is not None:
        return init_value.clone() if hasattr(init_value, "clone") else init_value
    return torch.zeros(spec.shape, dtype=spec.dtype)


def _attention_kind_for_layer(layer_id):
    ratio = MODEL_CONFIG.compress_ratios[layer_id]
    if ratio == 0:
        return "swa"
    if ratio == 128:
        return "hca"
    if ratio == 4:
        return "csa"
    raise ValueError(f"unsupported DeepSeek V4 attention compress ratio {ratio} at layer {layer_id}")


def build_single_layer_tensor_specs(
    start_pos=START_POS,
    token_count=TP_SIZE * T,
    layer_id=2,
    fixture_case="b1",
):
    """Build the single-layer tensor specs used by the stacked forward fixtures."""
    import torch
    from golden import ScalarSpec, TensorSpec

    if fixture_case not in {"b1", "ragged2"}:
        raise ValueError(f"unsupported full-forward fixture case {fixture_case!r}")
    if fixture_case == "ragged2" and (TP_SIZE != 2 or token_count != 8):
        raise ValueError(f"ragged2 requires TP=2 and physical token_count=8, got TP={TP_SIZE}, tokens={token_count}")

    def kind_specs(build_fn, build_ragged_fn):
        source_specs = (
            build_ragged_fn(tp_size=TP_SIZE)
            if fixture_case == "ragged2"
            else build_fn(start_pos=start_pos, token_count=token_count, tp_size=TP_SIZE)
        )
        return {
            s.name: s
            for s in source_specs
            if isinstance(s, TensorSpec)
        }

    swa = kind_specs(build_swa_attention_tensor_specs, build_swa_ragged2_tensor_specs)
    hca = kind_specs(build_hca_attention_tensor_specs, build_hca_ragged2_tensor_specs)
    csa = kind_specs(build_csa_attention_tensor_specs, build_csa_ragged2_tensor_specs)
    active_kind = _attention_kind_for_layer(layer_id)
    active = {"swa": swa, "hca": hca, "csa": csa}[active_kind]
    active_tokens = token_count // TP_SIZE

    # Unified names and source specs for the selected attention kind.
    attention_specs = [
        ("x_hc", active["x_hc_full"]),
        ("query_start_loc", csa["query_start_loc"]),
        ("state_checkpoint_ends", csa["state_checkpoint_ends"]),
        ("hc_attn_fn", active["hc_attn_fn"]), ("hc_attn_scale", active["hc_attn_scale"]),
        ("hc_attn_base", active["hc_attn_base"]),
        ("attn_norm_w", active["attn_norm_w"]),
        ("wq_a", active["wq_a"]), ("wq_b", active["wq_b"]), ("wq_b_scale", active["wq_b_scale"]),
        ("wkv", active["wkv"]), ("gamma_cq", active["gamma_cq"]), ("gamma_ckv", active["gamma_ckv"]),
        ("swa_freqs_cos", swa["freqs_cos"]), ("swa_freqs_sin", swa["freqs_sin"]),
        ("compressed_freqs_cos", hca["freqs_cos"]), ("compressed_freqs_sin", hca["freqs_sin"]),
        ("hca_cmp_freqs_cos", hca["cmp_freqs_cos"]), ("hca_cmp_freqs_sin", hca["cmp_freqs_sin"]),
        ("csa_cmp_freqs_cos", csa["cmp_freqs_cos"]), ("csa_cmp_freqs_sin", csa["cmp_freqs_sin"]),
        ("hca_cmp_wkv", hca["cmp_wkv"]), ("hca_cmp_wgate", hca["cmp_wgate"]),
        ("hca_cmp_ape", hca["cmp_ape"]), ("hca_cmp_norm_w", hca["cmp_norm_w"]),
        ("hca_compress_state", hca["compress_state"]),
        ("hca_compress_state_block_table", hca["compress_state_block_table"]),
        ("csa_cmp_wkv", csa["cmp_wkv"]), ("csa_cmp_wgate", csa["cmp_wgate"]),
        ("csa_cmp_ape", csa["cmp_ape"]), ("csa_cmp_norm_w", csa["cmp_norm_w"]),
        ("csa_compress_state", csa["compress_state"]),
        ("csa_compress_state_block_table", csa["compress_state_block_table"]),
        ("csa_hadamard_idx", csa["hadamard_idx"]), ("csa_idx_wq_b", csa["idx_wq_b"]),
        ("csa_idx_wq_b_scale", csa["idx_wq_b_scale"]), ("csa_weights_proj", csa["idx_weights_proj"]),
        ("csa_inner_wkv", csa["inner_wkv"]), ("csa_inner_wgate", csa["inner_wgate"]),
        ("csa_inner_ape", csa["inner_ape"]), ("csa_inner_norm_w", csa["inner_norm_w"]),
        ("csa_inner_compress_state", csa["inner_compress_state"]),
        ("csa_inner_compress_state_block_table", csa["inner_compress_state_block_table"]),
        ("kv_cache", active["kv_cache"]),
        ("ori_block_table", active.get("ori_block_table", swa.get("block_table"))),
        ("ori_slot_mapping_full", active["ori_slot_mapping_full"]),
        ("hca_cmp_kv", hca["cmp_kv"]), ("csa_cmp_kv", csa["cmp_kv"]),
        ("hca_cmp_block_table", hca["cmp_block_table"]), ("csa_cmp_block_table", csa["cmp_block_table"]),
        ("idx_kv_cache", csa["idx_kv_cache"]), ("idx_kv_scale", csa["idx_kv_scale"]),
        ("idx_block_table", csa["idx_block_table"]),
        ("position_ids_local", active["position_ids_local"]), ("position_ids_full", active["position_ids_full"]),
        ("hca_cmp_slot_mapping_full", hca["cmp_slot_mapping_full"]),
        ("hca_state_slot_mapping_full", hca["state_slot_mapping_full"]),
        ("csa_cmp_slot_mapping_full", csa["cmp_slot_mapping_full"]),
        ("csa_idx_slot_mapping_full", csa["idx_slot_mapping_full"]),
        ("csa_state_slot_mapping_full", csa["state_slot_mapping_full"]),
        ("csa_inner_state_slot_mapping_full", csa["inner_state_slot_mapping_full"]),
        ("attn_sink", active["attn_sink"]),
        ("wo_a", active["wo_a"]), ("wo_b", active["wo_b"]), ("wo_b_scale", active["wo_b_scale"]),
    ]

    tensor_specs = [
        TensorSpec(name, list(src.shape), src.dtype, init_value=src.init_value)
        for name, src in attention_specs
    ]

    for spec in build_moe_tensor_specs(layer_id=layer_id):
        if not isinstance(spec, TensorSpec) or spec.name in {"x_hc", "x_next"}:
            continue
        if spec.name == "tid2eid":
            def init_tid2eid(spec=spec):
                _, vocab, topk = spec.shape
                ids = torch.arange(vocab, dtype=torch.int64).view(vocab, 1)
                ks = torch.arange(topk, dtype=torch.int64).view(1, topk)
                table = ((ids * topk + ks) % N_EXPERTS_GLOBAL).to(dtype=spec.dtype)
                return table.unsqueeze(0).expand(N_RANKS, -1, -1).contiguous()

            tensor_specs.append(TensorSpec(spec.name, spec.shape, spec.dtype, init_value=init_tid2eid))
        elif spec.name == "input_ids":
            input_ids_shape = list(spec.shape)
            if len(input_ids_shape) != 2 or input_ids_shape[0] != N_RANKS:
                raise ValueError(f"MoE input_ids must be [EP, T], got shape {spec.shape}")

            def init_input_ids(spec=spec):
                tokens = spec.shape[-1]
                active = min(active_tokens, tokens)
                rows = []
                for rank in range(N_RANKS):
                    row = torch.roll(torch.arange(tokens, dtype=spec.dtype), shifts=rank)
                    if layer_id >= 3 and active < tokens:
                        row[active:] = -1
                    rows.append(row)
                return torch.stack(rows, dim=0).contiguous()

            tensor_specs.append(TensorSpec(spec.name, input_ids_shape, spec.dtype, init_value=init_input_ids))
        else:
            tensor_specs.append(spec)

    tensor_specs.append(TensorSpec("x_next", [N_RANKS, T, HC_MULT, D], torch.float32))
    tensor_by_name = {spec.name: spec for spec in tensor_specs}
    missing = [name for name in HOST_TENSOR_ORDER if name not in tensor_by_name]
    if missing:
        raise ValueError(f"missing unified prefill layer tensor specs: {missing}")
    return [tensor_by_name[name] for name in HOST_TENSOR_ORDER] + [
        ScalarSpec("num_tokens", torch.int32, active_tokens),
        ScalarSpec("layer_id", torch.int32, layer_id),
    ]


# fixture
DEFAULT_GROUP_TOKENS = TP_SIZE * (T + 1)


def build_tensor_specs(
    start_pos=0,
    num_tokens=DEFAULT_GROUP_TOKENS,
    ori_block_num=CSA_ORI_BLOCK_NUM,
    hca_cmp_block_num=HCA_CMP_BLOCK_NUM,
    csa_cmp_block_num=CSA_CMP_BLOCK_NUM,
    idx_block_num=IDX_CACHE_BLOCK_NUM,
    hca_state_block_num=HCA_STATE_BLOCK_NUM,
    csa_state_block_num=CSA_STATE_BLOCK_NUM,
    inner_state_block_num=INNER_STATE_BLOCK_NUM,
    fixture_case="b1",
    inactive_dp_groups=(),
    eplb=False,
):
    """Build CP-padded full-forward fixtures from a logical prompt length."""
    import torch
    from golden import TensorSpec

    if MOONEP_ENABLED:
        check_moonep_layout(eplb, NUM_REDUNDANT_EXPERTS)
    inactive_dp_groups = tuple(inactive_dp_groups)
    if any(group < 0 or group >= N_RANKS // TP_SIZE for group in inactive_dp_groups):
        raise ValueError(f"inactive DP group ids must be in [0, {N_RANKS // TP_SIZE})")
    if fixture_case not in {"b1", "ragged2"}:
        raise ValueError(f"unsupported full-forward fixture case {fixture_case!r}")
    if fixture_case == "ragged2" and TP_SIZE != 2:
        raise ValueError(f"ragged2 requires TP=2, got TP={TP_SIZE}")
    if fixture_case == "ragged2" and (start_pos != 0 or num_tokens != 7):
        raise ValueError(f"ragged2 uses fixed start_pos=0 and logical num_tokens=7, got {start_pos} and {num_tokens}")
    if start_pos < 0:
        raise ValueError(f"start_pos must be non-negative, got {start_pos}")
    capacities = {
        "ori_block_num": (ori_block_num, CSA_ORI_BLOCK_NUM),
        "hca_cmp_block_num": (hca_cmp_block_num, HCA_CMP_BLOCK_NUM),
        "csa_cmp_block_num": (csa_cmp_block_num, CSA_CMP_BLOCK_NUM),
        "idx_block_num": (idx_block_num, IDX_CACHE_BLOCK_NUM),
        "hca_state_block_num": (hca_state_block_num, HCA_STATE_BLOCK_NUM),
        "csa_state_block_num": (csa_state_block_num, CSA_STATE_BLOCK_NUM),
        "inner_state_block_num": (inner_state_block_num, INNER_STATE_BLOCK_NUM),
    }
    undersized = [
        f"{name}={value} (minimum {minimum})"
        for name, (value, minimum) in capacities.items()
        if value < minimum
    ]
    if undersized:
        raise ValueError(
            "custom cache/state pools cannot be smaller than the canonical "
            f"physical layout: {', '.join(undersized)}"
        )
    if num_tokens < 1 or num_tokens > PREFILL_GROUP_CAP:
        raise ValueError(f"num_tokens must be in [1, {PREFILL_GROUP_CAP}], got {num_tokens}")

    physical_tokens = _align_up(num_tokens, TP_SIZE)
    if start_pos + physical_tokens > MAX_SEQ_LEN:
        raise ValueError(
            "start_pos plus the CP-padded current chunk must fit the model context: "
            f"{start_pos} + {physical_tokens} > {MAX_SEQ_LEN}"
        )
    local_tokens = physical_tokens // TP_SIZE
    global_token_indices = _global_token_index_map(local_tokens, torch)
    expected_global_indices = torch.arange(physical_tokens, dtype=torch.int64)
    for group_base in range(0, N_RANKS, TP_SIZE):
        group_indices = global_token_indices[group_base : group_base + TP_SIZE]
        flat_group_indices = group_indices.reshape(-1)
        sorted_group_indices = torch.sort(flat_group_indices).values
        if not torch.equal(sorted_group_indices, expected_global_indices):
            raise ValueError(f"TP group at rank {group_base} is not a permutation of 0..{physical_tokens - 1}")
    fixture_seed = torch.initial_seed()

    base_specs = {
        spec.name: spec
        for spec in build_single_layer_tensor_specs(
            start_pos=start_pos,
            token_count=physical_tokens,
            layer_id=0,
            fixture_case=fixture_case,
        )
        if isinstance(spec, TensorSpec)
    }

    ordered_names = [
        "embedding", "x_hc", "query_start_loc", "state_checkpoint_ends",
        "hc_attn_fn", "hc_attn_scale", "hc_attn_base", "attn_norm_w",
        "wq_a", "wq_b", "wq_b_scale", "wkv", "gamma_cq", "gamma_ckv",
        "kv_cache", "attn_sink", "wo_a", "wo_b", "wo_b_scale",
        "hca_cmp_kv", "csa_cmp_kv",
        "hca_cmp_wkv", "hca_cmp_wgate", "hca_cmp_ape", "hca_cmp_norm_w",
        "hca_compress_state",
        "csa_cmp_wkv", "csa_cmp_wgate", "csa_cmp_ape", "csa_cmp_norm_w",
        "csa_compress_state",
        "csa_hadamard_idx", "csa_idx_wq_b", "csa_idx_wq_b_scale", "csa_weights_proj",
        "csa_inner_wkv", "csa_inner_wgate", "csa_inner_ape", "csa_inner_norm_w",
        "csa_inner_compress_state", "idx_kv_cache", "idx_kv_scale",
        "hca_compress_state_block_table", "csa_compress_state_block_table",
        "csa_inner_compress_state_block_table",
        "swa_freqs_cos", "swa_freqs_sin",
        "compressed_freqs_cos", "compressed_freqs_sin",
        "hca_cmp_freqs_cos", "hca_cmp_freqs_sin",
        "csa_cmp_freqs_cos", "csa_cmp_freqs_sin",
        "ori_block_table", "hca_cmp_block_table", "csa_cmp_block_table", "idx_block_table",
        "ori_slot_mapping_full", "position_ids_local", "position_ids_full", "input_ids",
        "hca_cmp_slot_mapping_full", "hca_state_slot_mapping_full",
        "csa_cmp_slot_mapping_full", "csa_idx_slot_mapping_full",
        "csa_state_slot_mapping_full", "csa_inner_state_slot_mapping_full",
        "hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base", "norm_w",
        "gate_w", "gate_bias", "tid2eid",
        "routed_w1", "routed_w1_scale", "routed_w3", "routed_w3_scale",
        "routed_w2", "routed_w2_scale",
        "shared_w1", "shared_w1_scale", "shared_w3", "shared_w3_scale",
        "shared_w2", "shared_w2_scale",
    ]

    cache_block_nums = {
        "kv_cache": ori_block_num,
        "hca_cmp_kv": hca_cmp_block_num,
        "csa_cmp_kv": csa_cmp_block_num,
        "idx_kv_cache": idx_block_num,
        "idx_kv_scale": idx_block_num,
        "hca_compress_state": hca_state_block_num,
        "csa_compress_state": csa_state_block_num,
        "csa_inner_compress_state": inner_state_block_num,
    }
    padded_mapping_names = {
        "ori_slot_mapping_full",
        "hca_cmp_slot_mapping_full", "hca_state_slot_mapping_full",
        "csa_cmp_slot_mapping_full", "csa_idx_slot_mapping_full",
        "csa_state_slot_mapping_full", "csa_inner_state_slot_mapping_full",
    }
    specs = []
    for name in ordered_names:
        if name == "query_start_loc":
            base = base_specs[name]
            if fixture_case == "ragged2":
                def init_query_start_loc(spec=base):
                    return _expand_rank_axis(_spec_value(spec, torch), torch)

                query_start_loc_shape = [N_RANKS, *base.shape[1:]]
            else:
                def init_query_start_loc(active_tokens=num_tokens, dtype=base.dtype):
                    boundaries = torch.tensor([0, active_tokens], dtype=dtype)
                    return boundaries.view(1, 2).expand(N_RANKS, -1).contiguous()

                query_start_loc_shape = [N_RANKS, 2]
            specs.append(TensorSpec(name, query_start_loc_shape, base.dtype, init_value=init_query_start_loc))
        elif name == "embedding":
            def init_embedding(tokens=physical_tokens, active_tokens=num_tokens, seed=fixture_seed):
                generator = torch.Generator(device="cpu")
                generator.manual_seed(seed)
                group_embedding = torch.randn(N_RANKS // TP_SIZE, tokens, D, generator=generator, dtype=torch.float32)
                group_embedding[:, active_tokens:] = 0
                group_ids = torch.arange(N_RANKS, dtype=torch.int64) // TP_SIZE
                return (group_embedding[group_ids] * 0.05).to(torch.bfloat16).contiguous()

            specs.append(TensorSpec(name, [N_RANKS, physical_tokens, D], torch.bfloat16, init_value=init_embedding))
        elif name == "x_hc":
            specs.append(TensorSpec(name, [N_RANKS, physical_tokens, HC_MULT, D], torch.float32))
        elif name == "position_ids_local":
            if fixture_case == "ragged2":
                specs.append(_make_shared_spec(name, base_specs))
            else:
                dtype = base_specs[name].dtype

                def init_position_ids_local(indices=global_token_indices, dtype=dtype):
                    return (start_pos + indices).to(dtype).contiguous()

                specs.append(TensorSpec(name, [N_RANKS, local_tokens], dtype, init_value=init_position_ids_local))
        elif name == "input_ids":
            dtype = base_specs[name].dtype

            def init_input_ids(indices=global_token_indices, active_tokens=num_tokens, dtype=dtype):
                group_ids = torch.arange(N_RANKS, dtype=torch.int64) // TP_SIZE
                token_ids = group_ids[:, None] * physical_tokens + indices
                active_rows = indices < active_tokens
                return torch.where(active_rows, token_ids % VOCAB, 0).to(dtype).contiguous()

            specs.append(TensorSpec(name, [N_RANKS, local_tokens], dtype, init_value=init_input_ids))
        elif name in {"wo_a", "wo_b"}:
            specs.append(_make_o_proj_tp_stacked_spec(name, base_specs))
        elif name in padded_mapping_names:
            base_spec = _make_shared_spec(name, base_specs)

            def init_padded_mapping(spec=base_spec, active_tokens=num_tokens):
                value = _spec_value(spec, torch)
                value[:, active_tokens:] = -1
                return value.contiguous()

            specs.append(TensorSpec(name, list(base_spec.shape), base_spec.dtype, init_value=init_padded_mapping))
        elif name in SHARED_NAMES:
            specs.append(_make_shared_spec(name, base_specs))
        else:
            specs.append(_make_stacked_spec(name, base_specs, cache_block_nums))

    # Resident rank shards for weights and persistent KV/state pools.
    for spec in specs:
        if spec.name == "x_hc" or spec.name in RESIDENT_WEIGHT_NAMES or spec.name in RESIDENT_CACHE_NAMES:
            spec.resident = "stacked"

    stage_tokens = physical_tokens
    o_proj_scratch_specs = [
        TensorSpec(
            "o_proj_wo_a_full", [N_RANKS, O_PROJ_SCRATCH_GROUPS, O_PROJ_SCRATCH_RANK, O_PROJ_SCRATCH_INPUT],
            torch.bfloat16,
            init_value=lambda: torch.zeros(
                N_RANKS, O_PROJ_SCRATCH_GROUPS, O_PROJ_SCRATCH_RANK, O_PROJ_SCRATCH_INPUT,
                dtype=torch.bfloat16,
            ),
        ),
        TensorSpec(
            "o_proj_wo_b_full", [N_RANKS, O_PROJ_SCRATCH_GROUPS, O_PROJ_SCRATCH_D, O_LORA], torch.int8,
            init_value=lambda: torch.zeros(N_RANKS, O_PROJ_SCRATCH_GROUPS, O_PROJ_SCRATCH_D, O_LORA, dtype=torch.int8),
        ),
    ]
    for spec in o_proj_scratch_specs:
        spec.resident = "stacked"
        specs.append(spec)
    attn_stage = TensorSpec(
        "attn_stage", [N_RANKS, stage_tokens, HC_MULT, D], torch.float32,
        init_value=lambda: torch.zeros(N_RANKS, stage_tokens, HC_MULT, D, dtype=torch.float32),
    )
    attn_stage.resident = "stacked"
    specs.append(attn_stage)
    moe_stage_specs = [
        TensorSpec(
            "x_mixed", [N_RANKS, stage_tokens, D], torch.bfloat16,
            init_value=lambda: torch.zeros(N_RANKS, stage_tokens, D, dtype=torch.bfloat16),
        ),
        TensorSpec(
            "post_ffn", [N_RANKS, stage_tokens, HC_MULT], torch.float32,
            init_value=lambda: torch.zeros(N_RANKS, stage_tokens, HC_MULT, dtype=torch.float32),
        ),
        TensorSpec(
            "comb_ffn", [N_RANKS, stage_tokens, HC_MULT * HC_MULT], torch.float32,
            init_value=lambda: torch.zeros(N_RANKS, stage_tokens, HC_MULT * HC_MULT, dtype=torch.float32),
        ),
        TensorSpec(
            "ffn_out", [N_RANKS, local_tokens, D], torch.bfloat16,
            init_value=lambda: torch.zeros(N_RANKS, local_tokens, D, dtype=torch.bfloat16),
        ),
    ]
    for spec in moe_stage_specs:
        spec.resident = "stacked"
        specs.append(spec)

    # Head and LM-head fixtures: one replicated draw per model weight, per-rank
    # LM-head vocabulary shards.
    def init_hc_head_fn():
        head_fn = torch.randn(HC_MULT, HC_DIM) * 0.0519
        return head_fn.unsqueeze(0).expand(N_RANKS, -1, -1).contiguous()

    def init_hc_head_scale():
        return torch.full((N_RANKS, 1), 0.076099, dtype=torch.float32)

    def init_hc_head_base():
        base = torch.tensor([5.9166, -3.6223, -2.9324, -3.3124], dtype=torch.float32)
        return base.view(1, HC_MULT).expand(N_RANKS, -1).contiguous()

    def init_final_norm_w():
        norm = (torch.randn(D) * 0.1 + 1.0).to(torch.bfloat16)
        return norm.unsqueeze(0).expand(N_RANKS, -1).contiguous()

    def init_lm_head_weight():
        from utils import pack_nz

        shards = (torch.randn(LM_HEAD_TP_SIZE, VOCAB_PER_TP, D) / D**0.5).to(torch.bfloat16)
        return pack_nz(torch.stack([shards[rank % LM_HEAD_TP_SIZE] for rank in range(N_RANKS)], dim=0))

    # Group leaders publish one last-token row per packed request.
    request_last_rows = (2, 6) if fixture_case == "ragged2" else (num_tokens - 1,)

    def init_logit_row_indices(last_rows=request_last_rows):
        indices = torch.full((N_RANKS, MAX_LOGIT_ROWS), -1, dtype=torch.int32)
        indices[::TP_SIZE, : len(last_rows)] = torch.tensor(last_rows, dtype=torch.int32)
        return indices

    def init_grammar_mask():
        mask = torch.full(
            (N_RANKS, MAX_LOGIT_ROWS, GREEDY_GRID_ROWS, GRAMMAR_SEGMENT_WORDS),
            -1, dtype=torch.int16,
        )
        mask[0, 0] = 0
        mask[0, 0, 0] = -32768
        return mask

    head_specs = [
        TensorSpec("hc_head_fn", [N_RANKS, HC_MULT, HC_DIM], torch.float32, init_value=init_hc_head_fn),
        TensorSpec("hc_head_scale", [N_RANKS, 1], torch.float32, init_value=init_hc_head_scale),
        TensorSpec("hc_head_base", [N_RANKS, HC_MULT], torch.float32, init_value=init_hc_head_base),
        TensorSpec("final_norm_w", [N_RANKS, D], torch.bfloat16, init_value=init_final_norm_w),
        TensorSpec("lm_head_weight", [N_RANKS, VOCAB_PER_TP, D], torch.bfloat16, init_value=init_lm_head_weight),
        TensorSpec("logit_row_indices", [N_RANKS, MAX_LOGIT_ROWS], torch.int32, init_value=init_logit_row_indices),
        TensorSpec(
            "dspark_target_hidden",
            [N_RANKS, local_tokens, MAIN_HIDDEN_DIM],
            torch.bfloat16,
        ),
        TensorSpec("x_out", [N_RANKS, stage_tokens, D], torch.bfloat16),
        TensorSpec("logits", [N_RANKS, MAX_LOGIT_ROWS, LM_HEAD_VOCAB], torch.float32),
        TensorSpec(
            "grammar_mask", [N_RANKS, MAX_LOGIT_ROWS, GREEDY_GRID_ROWS, GRAMMAR_SEGMENT_WORDS],
            torch.int16, init_value=init_grammar_mask,
        ),
        TensorSpec("sampled_ids", [N_RANKS, MAX_LOGIT_ROWS, SAMPLED_IDS_PAD], torch.int32),
    ]
    for spec in head_specs:
        spec.resident = "stacked"
        specs.append(spec)

    spec_by_name = {spec.name: spec for spec in specs}
    request_count = spec_by_name["query_start_loc"].shape[1] - 1
    request_table_names = (
        "ori_block_table", "hca_cmp_block_table", "csa_cmp_block_table", "idx_block_table",
        "hca_compress_state_block_table", "csa_compress_state_block_table",
        "csa_inner_compress_state_block_table",
    )
    mismatched = [
        f"{name}={spec_by_name[name].shape[1]}"
        for name in request_table_names
        if spec_by_name[name].shape[1] != request_count
    ]
    if mismatched:
        raise ValueError(
            f"request-indexed table rows must match query_start_loc request count {request_count}: "
            f"{', '.join(mismatched)}"
        )
    for name, fill in (("embedding", 0), ("query_start_loc", 0), ("logit_row_indices", -1)):
        spec = spec_by_name[name]
        source = spec.init_value

        def init_inactive_groups(source=source, fill=fill):
            value = (source() if callable(source) else source).clone()
            for group in inactive_dp_groups:
                value[group * TP_SIZE : (group + 1) * TP_SIZE] = fill
            return value

        spec.init_value = init_inactive_groups
    if eplb:
        for name, shape in (
            ("eplb_mapping", [N_RANKS, EPLB_BANK_ROWS, N_RANKS]),
            ("eplb_replicas", [N_RANKS, EPLB_BANK_ROWS]),
            ("eplb_load", [N_RANKS, EPLB_LAYERS, META_SLOTS]),
            ("eplb_control", [N_RANKS, 2]),
        ):
            spec_by_name[name] = TensorSpec(name, shape, torch.int32)
    entry = l3_prefill_fwd_eplb if eplb else l3_prefill_fwd
    return [spec_by_name[name] for name in entry.param_names]


def golden_prefill_fwd(_tensors):
    """Prefill forward is a topology/liveness witness; layer math is gated by prefill_layer."""


_HC_CHECK_CP_SIZE = 4
_HC_CHECK_LOCAL_ROWS = 2
_HC_CHECK_ROWS = _HC_CHECK_LOCAL_ROWS * _HC_CHECK_CP_SIZE


@pl.jit(auto_scope=False)
def _prefill_hc_expansion_check(
    embedding: pl.Tensor[[_HC_CHECK_ROWS, D], pl.BF16],
    x_hc: pl.InOut[pl.Tensor[[_HC_CHECK_CP_SIZE + 1, _HC_CHECK_ROWS, HC_MULT, D], pl.FP32]],
):
    """Exercise each CP owner and an empty group through the production expansion."""
    live_rows = pl.const(_HC_CHECK_ROWS - 1, pl.INT32)
    empty_rows = pl.const(0, pl.INT32)
    for rank in pl.range(_HC_CHECK_CP_SIZE):
        local_start = rank * _HC_CHECK_LOCAL_ROWS
        owner_hc = pl.slice(x_hc[rank], [_HC_CHECK_LOCAL_ROWS, HC_MULT, D], [local_start, 0, 0])
        _expand_prefill_hc(embedding, owner_hc, local_start, _HC_CHECK_LOCAL_ROWS, live_rows)
    empty_hc = pl.slice(x_hc[_HC_CHECK_CP_SIZE], [_HC_CHECK_LOCAL_ROWS, HC_MULT, D], [0, 0, 0])
    _expand_prefill_hc(embedding, empty_hc, 0, _HC_CHECK_LOCAL_ROWS, empty_rows)
    return x_hc


def _check_prefill_hc_expansion(backend_type, device_id, *, execution_mode=False):
    import torch
    from golden import TensorSpec

    def init_embedding():
        rows = torch.arange(1, _HC_CHECK_ROWS + 1, dtype=torch.float32)[:, None]
        columns = (torch.arange(D) % 11).float() / 16
        embedding = (rows + columns).to(torch.bfloat16)
        embedding[-1].zero_()
        return embedding

    def golden(tensors):
        # Start from the sentinel copy, replacing only each live owner's row interval.
        expanded = tensors["embedding"].float()[:, None, :]
        for rank, rows in enumerate(expanded.split(_HC_CHECK_LOCAL_ROWS)):
            start = rank * _HC_CHECK_LOCAL_ROWS
            tensors["x_hc"][rank, start : start + _HC_CHECK_LOCAL_ROWS].copy_(rows.expand(-1, HC_MULT, -1))

    return run(
        fn=_prefill_hc_expansion_check,
        specs=[
            TensorSpec("embedding", [_HC_CHECK_ROWS, D], torch.bfloat16, init_value=init_embedding),
            TensorSpec("x_hc", [_HC_CHECK_CP_SIZE + 1, _HC_CHECK_ROWS, HC_MULT, D], torch.float32, init_value=-1),
        ],
        golden_fn=golden,
        config=dict(backend_type=backend_type, device_id=device_id, execution_mode=execution_mode),
        rtol=0,
        atol=0,
    )


def finite_tensor_compare(actual, expected, *, preserve_inactive=False, zero_inactive=False, **kwargs):
    """Check active results and preserved or zeroed inactive state."""
    import torch

    if actual.numel() == 0:
        return False, "    prefill forward output is empty"
    query_start_loc = kwargs.get("inputs", {}).get("query_start_loc")
    for rank in range(actual.shape[0]):
        if query_start_loc is not None and int(query_start_loc[rank, -1]) == 0:
            if zero_inactive and bool(torch.count_nonzero(actual[rank])):
                return False, f"    inactive rank {rank} output is not zero"
            if preserve_inactive and not torch.equal(actual[rank], expected[rank]):
                return False, f"    inactive rank {rank} output was modified"
            continue
        if actual.is_floating_point() and not bool(torch.isfinite(actual[rank]).all()):
            return False, f"    rank {rank} prefill forward output contains NaN or Inf"
    return True, ""


def o_proj_wo_a_full_compare(actual, expected, **kwargs):
    """Check the final layer's packed O-A weights and inactive ranks' scratch."""
    from golden import ratio_allclose
    from utils import pack_nz

    valid, detail = finite_tensor_compare(actual, expected, preserve_inactive=True, **kwargs)
    if not valid:
        return valid, detail

    starts = kwargs["inputs"]["query_start_loc"]
    shards = kwargs["inputs"]["wo_a"]
    last_group = (FWD_NUM_LAYERS - 1) * O_PROJ_LOCAL_GROUPS
    compare = ratio_allclose(atol=0.0, rtol=0.0, max_error_ratio=0)
    for group_base in range(0, actual.shape[0], TP_SIZE):
        group_ranks = slice(group_base, group_base + TP_SIZE)
        if int(starts[group_base, -1]) == 0:
            continue
        last_layer = shards[group_ranks, last_group:last_group + O_PROJ_LOCAL_GROUPS].reshape_as(actual[group_base])
        packed = pack_nz(last_layer).to(device=actual.device)
        group_expected = packed.unsqueeze(0).expand_as(actual[group_ranks])
        valid, detail = compare(actual[group_ranks], group_expected, **kwargs)
        if not valid:
            return False, f"    TP group starting at rank {group_base}: {detail}"
    return True, ""


def x_hc_compare(actual, expected, **kwargs):
    """Validate replicated HC against each owner's residual, coefficients, and FFN result."""
    import torch
    from golden import ratio_allclose

    valid, detail = finite_tensor_compare(actual, expected, zero_inactive=True, **kwargs)
    if not valid or TP_SIZE == 1:
        return valid, detail

    outputs = kwargs["actual_outputs"]
    starts = kwargs["inputs"]["query_start_loc"]
    owner_ffn = outputs["ffn_out"]
    local_rows = owner_ffn.shape[1]
    compare = ratio_allclose(atol=1e-6, rtol=1e-6, max_error_ratio=0)
    for owner in range(actual.shape[0]):
        if int(starts[owner, -1]) == 0:
            continue
        group_base = owner // TP_SIZE * TP_SIZE
        start = (owner - group_base) * local_rows
        rows = slice(start, start + local_rows)
        owner_hc = torch.empty_like(actual[owner, rows], device="cpu")
        golden_hc_post({
            "x": owner_ffn[owner].cpu(),
            "residual": outputs["attn_stage"][owner, rows].cpu(),
            "post": outputs["post_ffn"][owner, rows].cpu(),
            "comb": outputs["comb_ffn"][owner, rows].cpu(),
            "y": owner_hc,
        })
        for rank in range(group_base, group_base + TP_SIZE):
            matches, mismatch = compare(actual[rank, rows].cpu(), owner_hc, **kwargs)
            if not matches:
                return False, f"    rank {rank} HC rows owned by rank {owner}:\n{mismatch}"
    return True, ""

def x_out_compare(actual, _expected, **kwargs):
    """Recompute hc_head plus the final norm from the device x_hc and compare."""
    import torch
    from hc_head import golden_hc_head
    from rmsnorm import golden_rms_norm

    inputs = kwargs.get("inputs", {})
    device_x_hc = kwargs.get("actual_outputs", {}).get("x_hc")
    if device_x_hc is None:
        return False, "    missing device x_hc output"
    for rank in range(actual.shape[0]):
        if int(inputs["query_start_loc"][rank, -1]) == 0:
            if not bool(torch.all(actual[rank] == 0)):
                return False, f"    inactive rank {rank} x_out is not zero"
            continue
        head_out = torch.empty(device_x_hc.shape[1], D, dtype=torch.bfloat16)
        golden_hc_head({
            "x_hc": device_x_hc[rank].cpu(),
            "hc_head_fn": inputs["hc_head_fn"][rank],
            "hc_head_scale": inputs["hc_head_scale"][rank],
            "hc_head_base": inputs["hc_head_base"][rank],
            "y": head_out,
        })
        expected_rank = golden_rms_norm(head_out, inputs["final_norm_w"][rank]).float()
        actual_rank = actual[rank].float()
        if not bool(torch.isfinite(actual_rank).all()):
            return False, f"    rank {rank} x_out contains NaN or Inf"
        # bf16 point tolerance plus a per-token outlier bound: a fully corrupted
        # token row stays under the tensor-wide 0.5% budget.
        tolerance = 1e-4 + (1.0 / 128) * expected_rank.abs()
        bad = (actual_rank - expected_rank).abs() > tolerance
        ratio = float(bad.float().mean())
        if ratio > 0.005:
            return False, f"    rank {rank} head oracle mismatch: {ratio:.2%} points out of tolerance"
        row_bad = bad.float().mean(dim=1)
        worst_row = int(torch.argmax(row_bad))
        if float(row_bad[worst_row]) > 0.05:
            return False, f"    rank {rank} token {worst_row}: {float(row_bad[worst_row]):.1%} points out of tolerance"
    return True, ""


def dspark_target_hidden_compare(actual, _expected, **kwargs):
    """Validate all taps are written and layer 42 is the local HC mean."""
    import torch

    inputs = kwargs.get("inputs", {})
    device_x_hc = kwargs.get("actual_outputs", {}).get("x_hc")
    if device_x_hc is None:
        return False, "    missing final device x_hc output"
    slot_mapping = inputs.get("ori_slot_mapping_full")
    if slot_mapping is None:
        return False, "    missing Prefill slot mapping"
    if not bool(torch.isfinite(actual).all()):
        return False, "    DSpark target hidden contains NaN or Inf"

    for rank in range(actual.shape[0]):
        if int(inputs["query_start_loc"][rank, -1]) == 0:
            if not bool(torch.all(actual[rank] == 0)):
                return False, f"    inactive rank {rank} target hidden is not zero"
            continue
        local_tokens = actual.shape[1]
        local_start = (rank % TP_SIZE) * local_tokens
        active_rows = slot_mapping[rank, local_start : local_start + local_tokens] >= 0
        for slot in range(len(TARGET_LAYER_IDS) - 1):
            part = actual[rank, :, slot * D : (slot + 1) * D]
            if bool(active_rows.any()) and not bool(torch.count_nonzero(part[active_rows])):
                return False, f"    rank {rank} target layer {TARGET_LAYER_IDS[slot]} was not written"

        expected_l42 = device_x_hc[rank, local_start : local_start + local_tokens].cpu().float().mean(dim=1)
        expected_l42 = expected_l42.to(torch.bfloat16)
        actual_l42 = actual[rank, :, 2 * D : 3 * D].float()
        expected_l42 = expected_l42.float()
        tolerance = 1e-4 + (1.0 / 128) * expected_l42.abs()
        bad = (actual_l42 - expected_l42).abs() > tolerance
        ratio = float(bad.float().mean())
        if ratio > 0.005:
            worst = float((actual_l42 - expected_l42).abs().max())
            return False, f"    rank {rank} layer-42 target hidden mismatch: ratio={ratio:.2%}, max |err|={worst:.3e}"
    return True, ""


def logits_compare(actual, _expected, **kwargs):
    """Recompute every active logit row from the device x_out and the TP vocab shards."""
    import torch

    from utils import unpack_nz

    inputs = kwargs.get("inputs", {})
    device_x_out = kwargs.get("actual_outputs", {}).get("x_out")
    row_indices = inputs.get("logit_row_indices")
    weight = inputs.get("lm_head_weight")
    if device_x_out is None or row_indices is None or weight is None:
        return False, "    missing device x_out or LM-head inputs"
    weight = unpack_nz(weight)
    if not bool(torch.isfinite(actual).all()):
        return False, "    logits contain NaN or Inf"
    for rank in range(actual.shape[0]):
        if int(inputs["query_start_loc"][rank, -1]) == 0:
            if not bool(torch.all(actual[rank] == 0)):
                return False, f"    inactive rank {rank} logits are not zero"
            continue
        group_base = rank // LM_HEAD_TP_SIZE * LM_HEAD_TP_SIZE
        for row in range(MAX_LOGIT_ROWS):
            source = int(row_indices[rank, row])
            if source < 0:
                continue
            hidden_row = device_x_out[rank][source].float()
            # Shard tp owns vocabulary rows [tp * VOCAB_PER_TP, (tp + 1) * VOCAB_PER_TP).
            expected_row = torch.cat([
                weight[group_base + tp].float() @ hidden_row for tp in range(LM_HEAD_TP_SIZE)
            ])
            actual_row = actual[rank, row].cpu()
            if not torch.allclose(actual_row, expected_row, rtol=1e-3, atol=1e-3):
                worst = float((actual_row - expected_row).abs().max())
                return False, f"    rank {rank} row {row} (token {source}) logits mismatch, max |err|={worst:.3e}"
    return True, ""


def sampled_ids_compare(actual, _expected, **kwargs):
    """Validate greedy ids against the device logits and the inactive-row -1 contract."""
    import torch

    row_indices = kwargs.get("inputs", {}).get("logit_row_indices")
    grammar_mask = kwargs.get("inputs", {}).get("grammar_mask")
    device_logits = kwargs.get("actual_outputs", {}).get("logits")
    if row_indices is None or grammar_mask is None or device_logits is None:
        return False, "    missing logit_row_indices/grammar_mask input or device logits output"
    active = row_indices >= 0
    inactive_values = actual.masked_select((~active).unsqueeze(-1).expand_as(actual))
    if inactive_values.numel() and not bool(torch.all(inactive_values == -1)):
        return False, "    inactive sampled-id rows are not -1"
    for rank in range(actual.shape[0]):
        for row in range(MAX_LOGIT_ROWS):
            if int(row_indices[rank, row]) < 0:
                continue
            sampled = int(actual[rank, row, 0])
            expected = expected_sampled_id(device_logits[rank][row], grammar_mask[rank, row])
            # Both scans keep the first maximum, over identical fp32 data.
            if sampled != expected:
                return False, f"    rank {rank} row {row}: sampled id {sampled} != masked logits argmax {expected}"
    return True, ""


def compare_functions():
    """Return the head oracles and finite-completion comparators for every output."""
    from functools import partial

    finite_names = {
        "x_hc", "attn_stage",
        "o_proj_wo_b_full",
        "x_mixed", "post_ffn", "comb_ffn", "ffn_out",
        "kv_cache", "hca_cmp_kv", "csa_cmp_kv",
        "hca_compress_state", "csa_compress_state", "csa_inner_compress_state",
        "idx_kv_cache", "idx_kv_scale",
    }
    compare = {name: finite_tensor_compare for name in finite_names}
    compare["dspark_target_hidden"] = dspark_target_hidden_compare
    for name in CACHE_NAMES | {"attn_stage"}:
        compare[name] = partial(finite_tensor_compare, preserve_inactive=True)
    compare["x_hc"] = x_hc_compare
    compare["o_proj_wo_a_full"] = o_proj_wo_a_full_compare
    compare["x_out"] = x_out_compare
    compare["logits"] = logits_compare
    compare["sampled_ids"] = sampled_ids_compare
    return compare


def _check_runtime_windows(runtime_dir, *, moonep: bool):
    """Check the generated Host window layout without executing the replay artifact."""
    import ast
    import json
    import re
    import warnings
    from math import prod
    from pathlib import Path

    # EPLB and Native share window sizes but have different positional Host arguments.
    metadata = Path(runtime_dir) / "distributed_meta.json"
    if metadata.is_file():
        entry = l3_prefill_fwd_eplb if EPLB_ENABLED else l3_prefill_fwd
        try:
            params = json.loads(metadata.read_text())["params"]
            names = [re.sub(r"__ssa_v\d+$", "", param["name"]) for param in params]
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise ValueError(f"Cannot read --runtime-dir Host parameters in {metadata}") from error
        if names != list(entry.param_names):
            raise ValueError("--runtime-dir Host arguments do not match the selected prefill entry")

    host = Path(runtime_dir) / "orchestration" / "host_orch.py"
    if not host.is_file():
        warnings.warn(f"Cannot verify the --runtime-dir MoE backend without {host}", stacklevel=2)
        return

    try:
        tree = ast.parse(host.read_text(), filename=str(host))
    except (OSError, SyntaxError) as error:
        raise ValueError(f"Cannot read --runtime-dir window declarations in {host}") from error
    specs = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name) and node.func.id == "CommBufferSpec"]
    actual = []
    for spec in sorted(specs, key=lambda node: (node.lineno, node.col_offset)):
        # count is the logical byte length. nbytes includes allocator padding.
        fields = {kw.arg: kw.value.value for kw in spec.keywords if isinstance(kw.value, ast.Constant)}
        name, count = fields.get("name"), fields.get("count")
        if not isinstance(name, str) or type(count) is not int:
            raise ValueError(f"Invalid --runtime-dir CommBufferSpec at {host}:{spec.lineno}")
        actual.append((re.sub(r"__ssa_v\d+$", "", name), count))

    if moonep:
        if MOONEP_CONFIG is None:
            raise ValueError("MoonEP windows require --enable-moonep at import time")
        windows = moonep_windows(MOONEP_CONFIG)
        outputs = {"moonep_x", "moonep_slot_w13", "moonep_slot_w2", "moonep_resident_table"}
    else:
        outputs = {"recv_meta", "recv_x", "recv_aux"}
        ranks = PREFILL_MOE_FORWARD_SLOTS * N_RANKS
        rows = PREFILL_MOE_FORWARD_SLOTS * PREFILL_MOE_TOTAL_CAP
        windows = (
            ("recv_meta", [ranks, META_SLOTS], "INT32"),
            ("recv_x", [rows, D], "INT8"),
            ("recv_aux", [rows, PREFILL_MOE_SCALE_PAD], "FP32"),
            ("arrived", [ranks, 1], "INT32"),
            ("data_arrived", [ranks, 1], "INT32"),
            ("routed_y_buf", [PREFILL_MOE_TOTAL_CAP, D], "BF16"),
            ("combine_arrived", [N_RANKS, 1], "INT32"),
            ("stage_done", [N_RANKS, 1], "INT32"),
        )
    directions = {f"{name}_buf": "OUTPUT_EXISTING" if name in outputs else "INOUT" for name, _, _ in windows}
    windows += (
        ("gather_window", [PREFILL_GROUP_CAP, D], "BF16"),
        ("gather_signal", [TP_SIZE, 1], "INT32"),
        ("o_proj_wo_a_window", [O_PROJ_WO_A_WINDOW_ROWS, O_PROJ_WO_A_WINDOW_COLS], "BF16"),
        ("o_proj_wo_b_window", [O_PROJ_WO_B_WINDOW_ROWS, O_PROJ_WO_B_WINDOW_COLS], "INT8"),
        ("o_proj_weight_ready", [TP_SIZE, 1], "INT32"),
        ("o_proj_weight_consumed", [TP_SIZE, 1], "INT32"),
        ("lm_head_hidden_window", [GROUP_LOGIT_ROWS, D], "BF16"),
        ("lm_head_hidden_done", [LM_HEAD_TP_SIZE, 1], "INT32"),
        ("lm_head_logits_window", [MAX_LOGIT_ROWS, LM_HEAD_VOCAB], "FP32"),
        ("lm_head_logits_done", [LM_HEAD_TP_SIZE, 1], "INT32"),
    )
    backend = "MoonEP" if moonep else "Native"
    names = [name for name, _ in actual]
    expected = [f"{name}_buf" for name, _, _ in windows]
    if len(names) != len(expected) or set(names) != set(expected):
        raise ValueError(f"--runtime-dir windows do not match {backend}, got {names}")
    if names != expected:
        raise ValueError(f"--runtime-dir {backend} windows are out of order")
    sizes = {"INT8": 1, "BF16": 2, "INT32": 4, "FP32": 4}
    for (name, count), (_, shape, dtype) in zip(actual, windows, strict=True):
        size = prod(shape) * sizes[dtype]
        if count != size:
            raise ValueError(f"--runtime-dir window {name} has {count} bytes, expected {size} for {backend}")

    # Generated calls bind each window through buffers["<name>__ssa_vN"].tensor(...).
    bindings = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute) and node.func.attr == "add_tensor"]
    seen = set()
    for call in bindings:
        if len(call.args) < 2:
            continue
        for node in ast.walk(call.args[0]):
            if not isinstance(node, ast.Subscript) or not isinstance(node.slice, ast.Constant):
                continue
            if not isinstance(node.slice.value, str):
                continue
            name = re.sub(r"__ssa_v\d+$", "", node.slice.value)
            if name in directions:
                direction = ast.unparse(call.args[1])
                expected_dir = f"TensorArgType.{directions[name]}"
                if direction != expected_dir:
                    raise ValueError(f"--runtime-dir window {name} expected {expected_dir}, got {direction}")
                seen.add(name)
    if bindings and seen != directions.keys():
        raise ValueError(f"--runtime-dir missing window directions for {sorted(directions.keys() - seen)}")


def main():
    parser = argparse.ArgumentParser(description="DeepSeek-V4 Flash DSA-CP 43-layer prefill-forward driver.")
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a2a3", "a5"], default="a2a3")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument(
        "--ep", type=int, default=N_RANKS, choices=[2, 4, 8, 16],
        help="EP world size / rank count (parsed at import by moe).",
    )
    parser.add_argument(
        "--experts-per-rank", type=int, default=EXPERTS_PER_RANK,
        help="routed experts per rank (parsed at import by moe).",
    )
    parser.add_argument(
        "--tp", type=int, default=TP_SIZE, choices=[1, 2, 4],
        help="CP group size (parsed at import by the CP attention leaves).",
    )
    parser.add_argument("--lm-head-tp", type=int, default=LM_HEAD_TP_SIZE, choices=(1, 2, 4, 8, 16))
    default_devices = os.environ.get("TASK_DEVICE", ",".join(str(i) for i in range(N_RANKS)))
    parser.add_argument(
        "-d", "--device", type=str, default=default_devices,
        help=f"comma-separated device ids; need at least {N_RANKS}",
    )
    parser.add_argument("--enable-moonep", action="store_true", help="use MoonEP for prefill routed experts")
    parser.add_argument("--start-pos", type=int, default=0)
    parser.add_argument(
        "--enable-eplb", action="store_true", default=False,
        help="compile the EPLB host ABI entry (compile-only until a placement fixture exists)",
    )
    parser.add_argument(
        "--num-redundant-experts", type=int, default=NUM_REDUNDANT_EXPERTS,
        help="physical experts beyond the logical width (parsed at import by moe)",
    )
    parser.add_argument(
        "--num-tokens", type=int, default=None,
        help=f"B1 prompt tokens per TP/CP group; defaults to {DEFAULT_GROUP_TOKENS}. ragged2 is fixed at 7.",
    )
    parser.add_argument(
        "--case", choices=["b1", "ragged2", "full-group"], default="b1",
        help="Fixture case; ragged2 is the two-request TP2 case and full-group checks HC at full CP capacity.",
    )
    parser.add_argument(
        "--inactive-dp-groups", type=int, nargs="*", default=[],
        help="Fixture DP group ids with zero query boundaries; each group contains TP ranks.",
    )
    parser.add_argument("--ori-block-num", type=int, default=CSA_ORI_BLOCK_NUM)
    parser.add_argument("--hca-cmp-block-num", type=int, default=HCA_CMP_BLOCK_NUM)
    parser.add_argument("--csa-cmp-block-num", type=int, default=CSA_CMP_BLOCK_NUM)
    parser.add_argument("--idx-block-num", type=int, default=IDX_CACHE_BLOCK_NUM)
    parser.add_argument("--hca-state-block-num", type=int, default=HCA_STATE_BLOCK_NUM)
    parser.add_argument("--csa-state-block-num", type=int, default=CSA_STATE_BLOCK_NUM)
    parser.add_argument("--inner-state-block-num", type=int, default=INNER_STATE_BLOCK_NUM)
    parser.add_argument("--enable-chip-swimlane", type=int, nargs="?", const=1, default=0, choices=range(5))
    parser.add_argument("--enable-scope-stats", action="store_true", default=False)

    parser.add_argument("--seed", type=int, default=20260824, help="Torch seed for reproducible runner inputs and weights.")
    parser.add_argument("--compile-only", action="store_true", default=False)
    parser.add_argument("--dump-passes", action="store_true", default=False)
    parser.add_argument("--runtime-dir", type=str, default=None)
    parser.add_argument("--ring-heap-mib", type=int, default=None)
    parser.add_argument("--save-data", action="store_true", default=False)
    parser.add_argument("--golden-data", type=str, default=None)
    args = parser.parse_args()
    if args.enable_moonep != MOONEP_ENABLED:
        parser.error("--enable-moonep must match the import-time MoE backend")
    if args.execution_mode:
        parser.error("this entry requires hardware; --sim is unsupported")

    device_ids = [int(d) for d in args.device.split(",")]
    if len(device_ids) < N_RANKS:
        parser.error(f"need at least {N_RANKS} devices, got {device_ids}")
    if TP_SIZE != args.tp:
        parser.error(f"import-time TP_SIZE must match --tp, got {TP_SIZE} vs {args.tp}")
    if N_RANKS != args.ep:
        parser.error(f"import-time N_RANKS must match --ep, got {N_RANKS} vs {args.ep}")
    if LM_HEAD_TP_SIZE != args.lm_head_tp:
        parser.error(
            f"import-time LM_HEAD_TP_SIZE must match --lm-head-tp, got {LM_HEAD_TP_SIZE} vs {args.lm_head_tp}"
        )
    if args.ep % args.tp != 0:
        parser.error(f"EP must be divisible by TP/CP, got --ep {args.ep} and --tp {args.tp}")
    if args.case == "ragged2" and TP_SIZE != 2:
        parser.error("--case ragged2 requires --tp 2")
    if args.case == "ragged2" and args.start_pos != 0:
        parser.error("--case ragged2 has fixed request starts and requires --start-pos 0")
    if args.case == "full-group":
        if TP_SIZE == 1 or args.num_tokens not in (None, PREFILL_GROUP_CAP):
            parser.error(f"--case full-group requires TP > 1 and {PREFILL_GROUP_CAP} tokens")
        args.num_tokens = PREFILL_GROUP_CAP
    if args.num_tokens is None:
        args.num_tokens = 7 if args.case == "ragged2" else DEFAULT_GROUP_TOKENS
    if args.case == "ragged2" and args.num_tokens != 7:
        parser.error("--case ragged2 has a fixed logical extent and requires --num-tokens 7")
    if args.num_tokens < 1 or args.num_tokens > PREFILL_GROUP_CAP:
        parser.error(f"--num-tokens must be in [1, {PREFILL_GROUP_CAP}]")

    if args.runtime_dir is not None:
        try:
            _check_runtime_windows(args.runtime_dir, moonep=args.enable_moonep)
        except ValueError as exc:
            parser.error(str(exc))

    import torch

    torch.manual_seed(args.seed)
    specs = build_tensor_specs(
        start_pos=args.start_pos, num_tokens=args.num_tokens,
        ori_block_num=args.ori_block_num,
        hca_cmp_block_num=args.hca_cmp_block_num, csa_cmp_block_num=args.csa_cmp_block_num,
        idx_block_num=args.idx_block_num,
        hca_state_block_num=args.hca_state_block_num, csa_state_block_num=args.csa_state_block_num,
        inner_state_block_num=args.inner_state_block_num,
        fixture_case="ragged2" if args.case == "ragged2" else "b1",
        inactive_dp_groups=args.inactive_dp_groups,
        eplb=args.enable_eplb,
    )

    if args.enable_eplb and not args.compile_only:
        parser.error("--enable-eplb currently supports --compile-only validation")
    result = run(
        fn=l3_prefill_fwd_eplb if args.enable_eplb else l3_prefill_fwd,
        specs=specs,
        golden_fn=golden_prefill_fwd,
        compile_only=args.compile_only,
        runtime_dir=args.runtime_dir,
        save_data=args.save_data,
        golden_data=args.golden_data,
        config=dict(
            dump_passes=args.dump_passes,
            distributed_config=DistributedConfig(device_ids=device_ids[:N_RANKS], num_sub_workers=0),
            backend_type=args.backend_type,
            execution_mode=args.execution_mode,
            enable_chip_swimlane=args.enable_chip_swimlane,
            enable_scope_stats=args.enable_scope_stats,
            ring_heap=PREFILL_RING_HEAP if args.ring_heap_mib is None else (args.ring_heap_mib * 1024 * 1024,) * 4,
        ),
        compare_fn=compare_functions(),
    )
    if not result.passed:
        if result.error:
            print(result.error)
        raise SystemExit(1)

    if not any((args.compile_only, args.runtime_dir, args.golden_data, args.save_data,
                args.enable_chip_swimlane, args.enable_scope_stats, args.dump_passes)):
        if os.environ.get("PYPTO_BENCH", "").strip() in ("", "0", "false", "False"):
            result = _check_prefill_hc_expansion(args.backend_type, device_ids[0])
            if not result.passed:
                if result.error:
                    print(result.error)
                raise SystemExit(1)


if __name__ == "__main__":
    main()
