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
"""Run DeepSeek V4.1 Flash CED prefill with optional DSpark context KV."""

import argparse
from functools import partial
from numbers import Integral
from typing import Mapping, Sequence

import pypto.language as pl
import pypto.language.distributed as pld
from pypto.ir import DistributedConfig
import torch

import config as C

# Set the forward shapes before importing operators that capture them.
_shape_parser = argparse.ArgumentParser(add_help=False)
_shape_parser.add_argument("--compile-only", action="store_true")
_shape_parser.add_argument("--runtime-dir")
_shape_parser.add_argument("--weight-bank-size", type=int, choices=(1, C.FLASH.num_hidden_layers))
_shape_parser.add_argument("--ep", type=int, default=2, choices=[2, 4, 8])
_shape_parser.add_argument("--cp", type=int, choices=C.SUPPORTED_CP_SIZES,
                           default=2 if __name__ == "__main__" else C.CP_SIZE)
_shape_parser.add_argument("--capacity", type=int, default=128)
_shape_parser.add_argument("--max-requests", type=int, default=16)
_shape_parser.add_argument("--balanced-routing", action="store_true")
_shape_parser.add_argument("--dp", type=int)
_shape_options = _shape_parser.parse_known_args()[0]
C.EP_SIZE = _shape_options.ep
BALANCED_PREFILL_ROUTING = _shape_options.balanced_routing
CAPACITY = _shape_options.capacity
PREFILL_REQUEST_CAPACITY = _shape_options.max_requests
PREFILL_LOGIT_ROWS = (PREFILL_REQUEST_CAPACITY + 15) // 16 * 16
if PREFILL_REQUEST_CAPACITY <= 0:
    _shape_parser.error("--max-requests must be positive")
CP_SIZE = C.CP_SIZE = _shape_options.cp
if CP_SIZE > 1 and 2 * PREFILL_LOGIT_ROWS > C.FLASH.hidden_size:
    _shape_parser.error("CP logit row indices must fit in one BF16 window row")


def _cp1_pair_rows(capacity):
    pairs = min(capacity, (capacity + PREFILL_REQUEST_CAPACITY) // 2)
    return (pairs + 7) // 8 * 8


LOCAL_CAPACITY = 2 * ((CAPACITY + 2 * CP_SIZE - 1) // (2 * CP_SIZE))
C2A_META_PLANES = 4 if CP_SIZE == 1 else 2
C2A_META_ROWS = _cp1_pair_rows(CAPACITY) if CP_SIZE == 1 else CAPACITY
HC_PRE_ROW_TILE = 64 if LOCAL_CAPACITY <= 128 else 128
C.DP_SIZE = C.EP_SIZE // CP_SIZE
DP_SIZE = C.DP_SIZE
if C.EP_SIZE % CP_SIZE or _shape_options.dp not in (None, DP_SIZE):
    _shape_parser.error("prefill requires EP = CP * DP")
if C.EP_SIZE % C.LM_HEAD_TP_SIZE:
    _shape_parser.error("EP must be divisible by LM head TP")
if not 16 <= CAPACITY <= C.PREFILL_MAX_TOKENS or CAPACITY % 16:
    _shape_parser.error(f"--capacity must be between 16 and {C.PREFILL_MAX_TOKENS} and a multiple of 16")
# Align the full CP-local chunk for one MegaMoE launch.
C.set_moe_tokens((LOCAL_CAPACITY + 15) // 16 * 16)

from utils import make_prefill_plan, prefill_head_tail_rows, prefill_store_tail
from lightning_indexer import LI_INCLUDES, indexer_source
from config import (
    HIST_DYN, MAIN_DYN, MAP_DYN,
    FLASH as M,
    BLOCK_SIZE, B_DYN, CACHE_ROWS_DYN, CMP_BLOCKS_DYN, INDEX_BLOCKS_DYN, INDEX_POOL_BLOCKS_DYN, ORI_BLOCKS_DYN,
    Q_START_DYN, STATE_BLOCKS_DYN,
    C2A_STORAGE_ROWS, COMPRESSED_CACHE_BYTES, STATE_CAPACITY, WINDOW_CACHE_BYTES,
    LM_HEAD_TP_SIZE, MOE_TOKENS,
    DSPARK_DRAFT_LAYERS, DSPARK_LAST_TARGET_LAYER, DSPARK_TARGET_LAYER_IDS,
)
from dspark_attn import prefill_dspark_kv
from prefill_cp_allgather import (
    REPLAY_ROW_BYTES, prefill_cp_ready, prefill_cp_redistribute_replay,
)
from hc import hc_capture_indexed, hc_head_norm, mega_mhc, mega_mhc_replay, hc_post, hc_pre, zero_bf16_padding
from input_pack import (
    pack_c2a_metadata, pack_cp_prefill_inputs, pack_x_hc, prepare_prefill_query_ranges, prepare_window_writers,
)
from rope_tables import ROPE_ROWS_DYN, prepare_forward_rope_tables
from engram import (
    ENGRAM_STORAGE,
    add_engram_arguments, engram_projection_codegen, validate_engram_group,
    ENGRAM_K, ENGRAM_ROW_BYTES, ENGRAM_SHARD_ROWS, ENGRAM_WEIGHT_N, N_HASH_COLS,
    engram, zero_engram_window_sources,
)
from utils import paged_slots, window_metadata
from lm_head import clear_lm_head_signals, lm_head_after
from sample import SAMPLING_EPS, sample
from mega_moe import MX_PACKED_LANE_COLS, MX_W1_PACKED_ROWS, MX_W2_PACKED_ROWS, MX_W3_PACKED_ROWS, workspace_layout
from prefill_moe import N_LOCAL_EXPERTS as LOCAL_EXPERTS
from prefill_moe import local_active_rows, prefill_moe, stage_moe_rows
from compressor import STATE_WIDTH
from o_proj import retire_prefill_signals
from qkv_proj_rope import PREFILL_QKV_M_TILE
from prefill_swa import prefill_swa, prefill_swa_cp
from prefill_c2a_full import prefill_c2a_full, prefill_c2a_full_cp
from prefill_c1a_full import (
    prefill_c1a_full, prefill_c1a_full_cp, prefill_c1a_store_slots, prefill_publish_decoder, prefill_publish_decoder_cp,
)
from prefill_c1a_reindex import allocate_reindex_metadata, prefill_c1a_reindex, prefill_c1a_reindex_cp
from prefill_c1a_reuse import LOCAL_SLOT_ROWS, prefill_c1a_reuse, prefill_c1a_reuse_cp

# Dynamic shape variables.
VOCAB_DYN = pl.dynamic("PREFILL_VOCAB_DYN")
PAGES = pl.dynamic("PREFILL_HISTORY_PAGES")
STAGE_REUSE_SLOTS = CP_SIZE == 1 and CAPACITY > LOCAL_SLOT_ROWS
WINDOW_PAGES = pl.dynamic("PREFILL_WINDOW_PAGES")
HIDDEN_ROWS_DYN = pl.dynamic("PREFILL_HIDDEN_ROWS")
C2A_TABLE_DYN = pl.dynamic("PREFILL_C2A_TABLE")
C1A_TABLE_DYN = pl.dynamic("PREFILL_C1A_TABLE")

# Model config
RANKS = C.EP_SIZE
D = M.hidden_size
DSPARK_MAIN_IN = DSPARK_DRAFT_LAYERS * D
HC_MULT = M.hc_mult
VOCAB = M.vocab_size
N_LAYERS = M.num_hidden_layers
C2A_SOURCE_COUNT = sum(M.compress_ratios[source] == 2 for source in M.kv_source_layer_ids)
KV_SOURCE_COUNT = len(M.kv_source_layer_ids)
INDEX_SOURCE_COUNT = len(M.index_source_layer_ids)
MX_GROUP = M.weight_block_size[0]
RECV_MAX = C.MOE_RECV_MAX
HC_DIM = M.hc_dim
HEAD_DIM = M.head_dim
INDEX_DIM = M.index_head_dim
INDEX_H = M.index_n_heads
INDEX_TOPK = M.index_topk
INDEX_POOL_BLOCKS = M.candidate_topk_blocks
LOCAL_H = M.num_attention_heads
LOCAL_O_GROUPS = M.o_groups
LOCAL_O_WIDTH = LOCAL_O_GROUPS * M.o_lora_rank
MIX_HC = M.mix_hc
MOE_INTER = M.moe_intermediate_size
N_EXPERTS = RANKS * LOCAL_EXPERTS
O_GROUP_IN = M.num_attention_heads * M.head_dim // M.o_groups
O_LORA = M.o_lora_rank
Q_LORA = M.q_lora_rank
TOPK = M.num_experts_per_tok
ROPE_DIM = M.qk_rope_head_dim

# Forward configuration
if N_EXPERTS % 16:
    _shape_parser.error("--experts-per-rank must give a total expert count aligned to 16")
_standalone_smoke = __name__ == "__main__" and not _shape_options.compile_only
# The CLI compiler needs the large payloads' shapes. Keep page tables, row
# counts and replay indices on the CPU to validate the requested workload.
_FIXTURE_DEVICE = "meta" if __name__ == "__main__" and _shape_options.compile_only else "cpu"


# Derive causal ranges while assigning CP rows. Serving still binds main_map.
@pl.jit.extern(core_type="aiv", aiv_source=indexer_source("PREFILL_ROWS"), include_dirs=LI_INCLUDES)
def _prefill_rows(
    positions: pl.Tensor, replay: pl.Tensor, starts: pl.Tensor,
    rows: pl.Out[pl.Tensor], restore: pl.Out[pl.Tensor], ranges: pl.Out[pl.Tensor],
    query_positions: pl.Out[pl.Tensor], c2a_positions: pl.Out[pl.Tensor],
    count: pl.Scalar[pl.INT32], phase: pl.Scalar[pl.INDEX],
    cp_rank: pl.Scalar[pl.INT32], cp_size: pl.Scalar[pl.INT32],
) -> None:
    ...


WEIGHT_BANK_SIZE = _shape_options.weight_bank_size
if _shape_options.runtime_dir:
    from utils import forward_replay_weight_shapes

    weight_shapes = forward_replay_weight_shapes(_shape_options.runtime_dir)
    for name in ("wq_a", "wkv"):
        if name not in weight_shapes or weight_shapes[name][1] not in (1, N_LAYERS):
            _shape_parser.error(f"could not infer the {name} bank size from --runtime-dir")
    if WEIGHT_BANK_SIZE is None:
        WEIGHT_BANK_SIZE = weight_shapes["wq_a"][1]
    WKV_BANK_SIZE = weight_shapes["wkv"][1]
else:
    if WEIGHT_BANK_SIZE is None:
        WEIGHT_BANK_SIZE = 1 if _standalone_smoke else N_LAYERS
    # The standalone fixture gives each layer a distinct KV projection even
    # when all other weights share one bank. Imported models keep their layout.
    WKV_BANK_SIZE = N_LAYERS if __name__ == "__main__" else WEIGHT_BANK_SIZE
REPLAY_WINDOW_ROWS = LOCAL_CAPACITY if CP_SIZE > 1 else 1
REPLAY_WINDOW_WIDTH = REPLAY_ROW_BYTES
DRAFT_WINDOW_ROWS = DSPARK_DRAFT_LAYERS * CAPACITY if CP_SIZE > 1 else 1
DRAFT_CACHE_STRIDE = (WINDOW_CACHE_BYTES + 63) // 64 * 64
MOE_WORKSPACE_BYTES, MOE_INPUT_PAYLOAD_OFFSET, MOE_INPUT_SCALE_OFFSET = workspace_layout(
    RANKS, LOCAL_EXPERTS, MOE_TOKENS, TOPK, D, MOE_INTER, input_rows=LOCAL_CAPACITY,
)

DRAFT_CACHE_SENTINEL = 71


STAGE_BIAS_SIZE = MOE_TOKENS * N_EXPERTS if BALANCED_PREFILL_ROUTING else N_EXPERTS
LAYER_BIAS_SIZE = 2 * STAGE_BIAS_SIZE if BALANCED_PREFILL_ROUTING else STAGE_BIAS_SIZE
FWD_BIAS_SIZE = WEIGHT_BANK_SIZE * LAYER_BIAS_SIZE


@pl.jit.inline(auto_scope=False)
def prefill_attention(
    q_hidden: pl.Tensor[[LOCAL_CAPACITY, D], pl.BF16],
    wq_a: pl.Tensor[[D, Q_LORA], pl.FP8E4M3FN],
    wq_a_scale: pl.Tensor[[D // 32, Q_LORA], pl.FP8E8M0, pl.MX_B_NN],
    q_norm_weight: pl.Tensor[[Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN],
    wq_b_scale: pl.Tensor[[Q_LORA // 32, LOCAL_H * HEAD_DIM], pl.FP8E8M0, pl.MX_B_NN],
    wkv: pl.Tensor[[D, HEAD_DIM], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[D // 32, HEAD_DIM], pl.FP8E8M0, pl.MX_B_NN],
    kv_norm_weight: pl.Tensor[[HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], pl.INT16],
    wo_b: pl.Tensor[[D, LOCAL_O_WIDTH], pl.FP8E4M3FN],
    wo_b_scale: pl.Tensor[[LOCAL_O_WIDTH // 64, D], pl.INT16],
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    window_slots: pl.Tensor[[CAPACITY], pl.INT32],
    history_slots: pl.Tensor[[HIST_DYN], pl.INT32],
    main_slots: pl.Tensor[[MAIN_DYN], pl.INT32],
    kv_work: pl.Tensor,
    merged_work: pl.Tensor,
    q_window_indices: pl.Tensor[[LOCAL_CAPACITY, 128], pl.INT32],
    q_positions: pl.Tensor[[LOCAL_CAPACITY], pl.INT32],
    index_ks: pl.Tensor[[LOCAL_CAPACITY], pl.INT32],
    index_ke: pl.Tensor[[LOCAL_CAPACITY], pl.INT32],
    index_klen: pl.Tensor[[LOCAL_CAPACITY], pl.INT32],
    kv_restore_indices: pl.Tensor[[CAPACITY], pl.INT32],
    window_cache: pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8],
    compressed_cache: pl.Tensor[[CMP_BLOCKS_DYN, CACHE_ROWS_DYN, 1, COMPRESSED_CACHE_BYTES], pl.UINT8],
    token_to_req_indices: pl.Tensor[[CAPACITY], pl.INT32],
    index_cache: pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // 2], pl.UINT8],
    index_cache_scale: pl.Tensor,
    index_block_table: pl.Tensor,
    c1a_keys: pl.Tensor,
    c1a_key_scales: pl.Tensor,
    sparse_metadata: pl.Tensor,
    compact_lens: pl.Tensor,
    prepare_candidates: pl.Scalar[pl.INT32],
    position_ids: pl.Tensor[[CAPACITY], pl.INT32],
    compressed_rope_cos: pl.Tensor,
    compressed_rope_sin: pl.Tensor,
    c2a_metadata: pl.Tensor,
    compressor_wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    compressor_wgate: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    query_start_loc: pl.Tensor[[Q_START_DYN], pl.INT32],
    state_block_table: pl.Tensor[[B_DYN, 1], pl.INT32],
    state_cache: pl.Tensor[[STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32],
    compressor_norm_weight: pl.Tensor[[HEAD_DIM], pl.BF16],
    compressed_slots: pl.Tensor,
    index_wk: pl.Tensor[[HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ],
    index_norm_weight: pl.Tensor[[INDEX_DIM], pl.BF16],
    index_wq_b: pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN, pl.NZ],
    index_wq_b_scale: pl.Tensor[[Q_LORA // 32, INDEX_H * INDEX_DIM], pl.FP8E8M0, pl.MX_B_NN],
    index_weights_proj: pl.Tensor[[D, INDEX_H], pl.BF16, pl.NZ],
    pool_block_ids: pl.Tensor[[LOCAL_CAPACITY, INDEX_POOL_BLOCKS_DYN], pl.INT32],
    topk_indices: pl.Tensor[[LOCAL_CAPACITY, INDEX_TOPK], pl.INT32],
    output_window: pld.DistributedTensor[[CAPACITY, D], pl.BF16],
    output_arrived: pld.DistributedTensor[[CP_SIZE, 1], pl.INT32],
    output: pl.Tensor[[LOCAL_CAPACITY, D], pl.BF16],
    local_tokens: pl.Scalar[pl.INT32],
    cp_group_base: pl.Scalar[pl.INT32],
    cp_rank: pl.Scalar[pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
    attention_epoch: pl.Scalar[pl.INT32],
    mode: pl.Scalar[pl.INT32],
    c1a_phase: pl.constexpr,
    attn_payload: pl.Tensor,
    attn_scales: pl.Tensor,
    base_freqs_cos: pl.Tensor,
    base_freqs_sin: pl.Tensor,
):
    if not c1a_phase:
        if mode == 0:
            prefill_swa(
                wq_a, wq_a_scale, q_norm_weight, wq_b, wq_b_scale,
                wkv, wkv_scale, kv_norm_weight, attn_sink,
                wo_a, wo_a_scale, wo_b, wo_b_scale,
                history_slots, kv_work, q_window_indices,
                base_freqs_cos, base_freqs_sin, window_slots, num_tokens, window_cache,
                q_hidden, output,
                mhc_payload=attn_payload, mhc_scales=attn_scales,
                rope_positions=position_ids,
            )
        elif mode == 1:
            prefill_c2a_full(
                wq_a, wq_a_scale, q_norm_weight, wq_b, wq_b_scale,
                wkv, wkv_scale, kv_norm_weight, attn_sink,
                wo_a, wo_a_scale, wo_b, wo_b_scale,
                compressor_wkv, compressor_wgate, compressor_norm_weight,
                index_wk, index_norm_weight, index_wq_b, index_wq_b_scale, index_weights_proj,
                history_slots, main_slots, kv_work, merged_work, q_window_indices,
                index_ks, index_ke, index_klen,
                rope_cos, rope_sin, window_slots, num_tokens, window_cache,
                compressed_rope_cos, compressed_rope_sin, c2a_metadata,
                token_to_req_indices, position_ids, query_start_loc,
                state_block_table, state_cache,
                compressed_cache, index_cache, index_block_table,
                q_hidden, output,
                topk_indices,
                mhc_payload=attn_payload, mhc_scales=attn_scales,
                index_scales=index_cache_scale,
                rope_positions=position_ids,
            )
    else:
        if mode == 3:
            prefill_c1a_full(
                wq_a, wq_a_scale, q_norm_weight, wq_b, wq_b_scale,
                wkv, wkv_scale, kv_norm_weight, attn_sink,
                wo_a, wo_a_scale, wo_b, wo_b_scale,
                compressor_wkv, compressor_norm_weight,
                index_wk, index_norm_weight, index_wq_b, index_wq_b_scale, index_weights_proj,
                history_slots, main_slots, kv_work, merged_work, q_window_indices,
                index_ks, index_ke, index_klen,
                rope_cos, rope_sin, window_slots, num_tokens, window_cache,
                compressed_rope_cos, compressed_rope_sin, compressed_slots,
                compressed_cache, index_cache, index_block_table, c1a_keys, c1a_key_scales,
                q_hidden, output,
                topk_indices, pool_block_ids,
                publish_compressed=False,
                pad_outputs=False,
                mhc_payload=attn_payload, mhc_scales=attn_scales,
                index_scales=index_cache_scale,
                positions=position_ids,
            )
        elif mode == 4:
            index_rows = pl.tensor.dim(c1a_keys, 0)
            scale_rows = pl.reshape(c1a_key_scales, [2 * index_rows, 4])
            sparse_sf = pl.slice(scale_rows, [index_rows, 4], [index_rows, 0])
            prefill_c1a_reindex(
                wq_a, wq_a_scale, q_norm_weight, wq_b, wq_b_scale,
                wkv, wkv_scale, kv_norm_weight, attn_sink,
                wo_a, wo_a_scale, wo_b, wo_b_scale,
                index_wq_b, index_wq_b_scale, index_weights_proj,
                history_slots, kv_work, merged_work, q_window_indices,
                index_ks, index_ke, index_klen,
                pool_block_ids,
                rope_cos, rope_sin, window_slots, num_tokens, window_cache,
                c1a_keys, sparse_sf, sparse_metadata, compact_lens, prepare_candidates,
                q_hidden, output,
                topk_indices,
                pad_outputs=False,
                mhc_payload=attn_payload, mhc_scales=attn_scales,
                positions=position_ids,
            )
    return output, attention_epoch


@pl.jit.inline(auto_scope=False)
def prefill_attention_cp(
    q_hidden: pl.Tensor[[LOCAL_CAPACITY, D], pl.BF16],
    wq_a: pl.Tensor[[D, Q_LORA], pl.FP8E4M3FN],
    wq_a_scale: pl.Tensor[[D // 32, Q_LORA], pl.FP8E8M0, pl.MX_B_NN],
    q_norm_weight: pl.Tensor[[Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN],
    wq_b_scale: pl.Tensor[[Q_LORA // 32, LOCAL_H * HEAD_DIM], pl.FP8E8M0, pl.MX_B_NN],
    wkv: pl.Tensor[[D, HEAD_DIM], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[D // 32, HEAD_DIM], pl.FP8E8M0, pl.MX_B_NN],
    kv_norm_weight: pl.Tensor[[HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], pl.INT16],
    wo_b: pl.Tensor[[D, LOCAL_O_WIDTH], pl.FP8E4M3FN],
    wo_b_scale: pl.Tensor[[LOCAL_O_WIDTH // 64, D], pl.INT16],
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    window_slots: pl.Tensor[[CAPACITY], pl.INT64],
    history_slots: pl.Tensor[[HIST_DYN], pl.INT32],
    main_slots: pl.Tensor[[MAIN_DYN], pl.INT32],
    kv_work: pl.Tensor,
    merged_work: pl.Tensor,
    q_window_indices: pl.Tensor[[LOCAL_CAPACITY, 128], pl.INT32],
    q_positions: pl.Tensor[[LOCAL_CAPACITY], pl.INT32],
    index_ks: pl.Tensor[[LOCAL_CAPACITY], pl.INT32],
    index_ke: pl.Tensor[[LOCAL_CAPACITY], pl.INT32],
    index_klen: pl.Tensor[[LOCAL_CAPACITY], pl.INT32],
    kv_restore_indices: pl.Tensor[[CAPACITY], pl.INT32],
    window_cache: pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8],
    compressed_cache: pl.Tensor[[CMP_BLOCKS_DYN, CACHE_ROWS_DYN, 1, COMPRESSED_CACHE_BYTES], pl.UINT8],
    token_to_req_indices: pl.Tensor[[CAPACITY], pl.INT32],
    index_cache: pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // 2], pl.UINT8],
    index_cache_scale: pl.Tensor,
    index_block_table: pl.Tensor,
    c1a_keys: pl.Tensor,
    c1a_key_scales: pl.Tensor,
    sparse_metadata: pl.Tensor,
    compact_lens: pl.Tensor,
    prepare_candidates: pl.Scalar[pl.INT32],
    position_ids: pl.Tensor[[CAPACITY], pl.INT32],
    compressed_rope_cos: pl.Tensor,
    compressed_rope_sin: pl.Tensor,
    compressed_positions: pl.Tensor,
    compressor_wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    compressor_wgate: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    query_start_loc: pl.Tensor[[Q_START_DYN], pl.INT32],
    state_block_table: pl.Tensor[[B_DYN, 1], pl.INT32],
    state_cache: pl.Tensor[[STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32],
    compressor_norm_weight: pl.Tensor[[HEAD_DIM], pl.BF16],
    compressed_slots: pl.Tensor,
    index_wk: pl.Tensor[[HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ],
    index_norm_weight: pl.Tensor[[INDEX_DIM], pl.BF16],
    index_wq_b: pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN, pl.NZ],
    index_wq_b_scale: pl.Tensor[[Q_LORA // 32, INDEX_H * INDEX_DIM], pl.FP8E8M0, pl.MX_B_NN],
    index_weights_proj: pl.Tensor[[D, INDEX_H], pl.BF16, pl.NZ],
    pool_block_ids: pl.Tensor[[LOCAL_CAPACITY, INDEX_POOL_BLOCKS_DYN], pl.INT32],
    topk_indices: pl.Tensor[[LOCAL_CAPACITY, INDEX_TOPK], pl.INT32],
    output_window: pld.DistributedTensor[[CAPACITY, D], pl.BF16],
    output_arrived: pld.DistributedTensor[[CP_SIZE, 1], pl.INT32],
    output: pl.Tensor[[LOCAL_CAPACITY, D], pl.BF16],
    local_tokens: pl.Scalar[pl.INT32],
    cp_group_base: pl.Scalar[pl.INT32],
    cp_rank: pl.Scalar[pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
    attention_epoch: pl.Scalar[pl.INT32],
    mode: pl.Scalar[pl.INT32],
    c1a_phase: pl.constexpr,
    attn_payload: pl.Tensor,
    attn_scales: pl.Tensor,
    base_freqs_cos: pl.Tensor,
    base_freqs_sin: pl.Tensor,
):
    # C2A full returns the last epoch used by its compressor and window collectives.
    window_epoch = attention_epoch
    if not c1a_phase:
        if mode == 0:
            prefill_swa_cp(
                q_hidden,
                wq_a, wq_a_scale, q_norm_weight, wq_b, wq_b_scale,
                wkv, wkv_scale, kv_norm_weight, attn_sink,
                wo_a, wo_a_scale, wo_b, wo_b_scale,
                base_freqs_cos, base_freqs_sin, history_slots, kv_work, q_window_indices, local_tokens,
                rope_cos, rope_sin, window_slots, num_tokens, window_cache,
                output_window, output_arrived,
                kv_restore_indices, cp_group_base, cp_rank, attention_epoch,
                output,
                mhc_payload=attn_payload, mhc_scales=attn_scales,
                q_positions=q_positions,
            )
        elif mode == 1:
            _attn, window_epoch = prefill_c2a_full_cp(
                q_hidden,
                wq_a, wq_a_scale, q_norm_weight, wq_b, wq_b_scale,
                wkv, wkv_scale, kv_norm_weight, attn_sink,
                wo_a, wo_a_scale, wo_b, wo_b_scale,
                compressor_wkv, compressor_wgate, compressor_norm_weight,
                index_wk, index_norm_weight, index_wq_b, index_wq_b_scale, index_weights_proj,
                rope_cos, rope_sin, history_slots, main_slots, kv_work, merged_work, q_window_indices,
                index_ks, index_ke, index_klen, local_tokens,
                rope_cos, rope_sin, window_slots, num_tokens, window_cache,
                compressed_rope_cos, compressed_rope_sin, compressed_slots,
                token_to_req_indices, position_ids, query_start_loc,
                state_block_table, state_cache,
                compressed_cache, index_cache, index_block_table,
                output_window, output_arrived,
                kv_restore_indices, cp_group_base, cp_rank, attention_epoch,
                output,
                topk_indices,
                mhc_payload=attn_payload, mhc_scales=attn_scales,
                index_scales=index_cache_scale,
                q_positions=q_positions, compressed_positions=compressed_positions[0],
            )
        elif mode == 2:
            prefill_c1a_reuse_cp(
                wq_a, wq_a_scale, q_norm_weight, wq_b, wq_b_scale,
                wkv, wkv_scale, kv_norm_weight, attn_sink,
                wo_a, wo_a_scale, wo_b, wo_b_scale,
                rope_cos, rope_sin, history_slots, kv_work, merged_work, local_tokens,
                rope_cos, rope_sin, window_slots, num_tokens, window_cache,
                output_window, output_arrived,
                kv_restore_indices, cp_group_base, cp_rank, attention_epoch,
                output,
                mhc_payload=attn_payload, mhc_scales=attn_scales,
                q_positions=q_positions,
            )
    else:
        if mode == 3:
            prefill_c1a_full_cp(
                q_hidden,
                wq_a, wq_a_scale, q_norm_weight, wq_b, wq_b_scale,
                wkv, wkv_scale, kv_norm_weight, attn_sink,
                wo_a, wo_a_scale, wo_b, wo_b_scale,
                compressor_wkv, compressor_norm_weight,
                index_wk, index_norm_weight, index_wq_b, index_wq_b_scale, index_weights_proj,
                rope_cos, rope_sin, history_slots, main_slots, kv_work, merged_work, q_window_indices,
                index_ks, index_ke, index_klen, local_tokens,
                rope_cos, rope_sin, window_slots, num_tokens, window_cache,
                compressed_rope_cos, compressed_rope_sin, compressed_slots,
                compressed_cache, index_cache, index_block_table, c1a_keys, c1a_key_scales,
                output_window, output_arrived,
                kv_restore_indices, cp_group_base, cp_rank, attention_epoch,
                output,
                topk_indices, pool_block_ids,
                publish_compressed=False,
                pad_outputs=False,
                mhc_payload=attn_payload, mhc_scales=attn_scales,
                index_scales=index_cache_scale,
                q_positions=q_positions, global_positions=position_ids,
            )
        elif mode == 4:
            index_rows = pl.tensor.dim(c1a_keys, 0)
            scale_rows = pl.reshape(c1a_key_scales, [2 * index_rows, 4])
            sparse_sf = pl.slice(scale_rows, [index_rows, 4], [index_rows, 0])
            prefill_c1a_reindex_cp(
                q_hidden,
                wq_a, wq_a_scale, q_norm_weight, wq_b, wq_b_scale,
                wkv, wkv_scale, kv_norm_weight, attn_sink,
                wo_a, wo_a_scale, wo_b, wo_b_scale,
                index_wq_b, index_wq_b_scale, index_weights_proj,
                rope_cos, rope_sin, history_slots, kv_work, merged_work, q_window_indices,
                index_ks, index_ke, index_klen,
                pool_block_ids,
                local_tokens,
                rope_cos, rope_sin, window_slots, num_tokens, window_cache,
                c1a_keys, sparse_sf, sparse_metadata, compact_lens, prepare_candidates,
                output_window, output_arrived,
                kv_restore_indices, cp_group_base, cp_rank, attention_epoch,
                output,
                topk_indices,
                pad_outputs=False,
                mhc_payload=attn_payload, mhc_scales=attn_scales,
                q_positions=q_positions,
            )
        elif mode == 5:
            prefill_c1a_reuse_cp(
                wq_a, wq_a_scale, q_norm_weight, wq_b, wq_b_scale,
                wkv, wkv_scale, kv_norm_weight, attn_sink,
                wo_a, wo_a_scale, wo_b, wo_b_scale,
                rope_cos, rope_sin, history_slots, kv_work, merged_work, local_tokens,
                rope_cos, rope_sin, window_slots, num_tokens, window_cache,
                output_window, output_arrived,
                kv_restore_indices, cp_group_base, cp_rank, attention_epoch,
                output,
                mhc_payload=attn_payload, mhc_scales=attn_scales,
                q_positions=q_positions,
            )
    return output, window_epoch


prefill_attention_entry = prefill_attention_cp if CP_SIZE > 1 else prefill_attention


@pl.jit.inline(auto_scope=False)
def _prefill_hc_post(
    previous: pl.Tensor, residual: pl.Tensor, post: pl.Tensor, mix: pl.Tensor,
    output: pl.Out[pl.Tensor], active: pl.Scalar[pl.INT32], ready: pl.Scalar[pl.TASK_ID],
):
    """Restrict HC post to the CP-local rows used by the following gather."""
    if active > 0:
        rows = pl.cast(active, pl.INDEX)
        deps = pl.array.create(2, pl.TASK_ID)
        deps[0] = ready
        hc_post(
            previous[:rows, :], residual[:rows, :, :], post[:rows, :, :],
            mix[:rows, :, :], output[:rows, :, :], D // 2, deps, 1,
        )


@pl.jit.inline(auto_scope=False)
def prefill_head_rows(
    previous: pl.Tensor, residual: pl.Tensor, pre: pl.Tensor, post: pl.Tensor, mix: pl.Tensor,
    weight: pl.Tensor, logit_rows: pl.Tensor, decoder_restore: pl.Tensor, decoder_count: pl.Scalar[pl.INT32],
    window: pld.DistributedTensor, arrived: pld.DistributedTensor, rank: pl.Scalar[pl.INT32],
    group_base: pl.Scalar[pl.INT32], cp_rank: pl.Scalar[pl.INT32], moe_ready: pl.Scalar[pl.TASK_ID],
    hidden: pl.Out[pl.Tensor],
):
    """Normalize only the decoder rows requested by each LM Head output owner."""
    rows = CP_SIZE * PREFILL_LOGIT_ROWS
    selected_previous = pl.create_tensor([rows, D], dtype=pl.BF16)
    selected_residual = pl.create_tensor([rows, HC_MULT, D], dtype=pl.BF16)
    selected_pre = pl.create_tensor([rows, HC_MULT], dtype=pl.FP32)
    selected_post = pl.create_tensor([rows, HC_MULT, 1], dtype=pl.FP32)
    selected_mix = pl.create_tensor([rows, HC_MULT, HC_MULT], dtype=pl.FP32)
    requests_ready = moe_ready
    if CP_SIZE > 1:
        logit_matrix = pl.reshape(logit_rows, [1, PREFILL_LOGIT_ROWS])
        with pl.spmd(CP_SIZE, name_hint="prefill_head_request", deps=[moe_ready]) as sent_requests:
            request_peer = pl.tile.get_block_idx()
            local_indices = pl.load(logit_matrix, [0, 0], [1, PREFILL_LOGIT_ROWS])
            packed_indices = pl.reinterpret_view(local_indices, pl.BF16)
            pld.tile.remote_store(packed_indices, window, group_base + request_peer, [cp_rank, 0])
        requests_ready = prefill_cp_ready(arrived, group_base, cp_rank, sent_requests, CP_SIZE, epoch=1)
    destinations = pl.create_tensor([rows, 2], dtype=pl.INT32)
    with pl.spmd(1, name_hint="prefill_select_hc", deps=[requests_ready]):
        worker = pl.tile.get_block_idx()
        pl.system.cacheinvalid()
        packed = pl.cast(0, pl.INDEX)
        for peer in pl.range(worker, CP_SIZE):
            if CP_SIZE > 1:
                raw = pld.tile.remote_load(window, rank, [peer, 0], [1, PREFILL_LOGIT_ROWS * 2])
                requested = pl.reinterpret_view(raw, pl.INT32)
            for slot in pl.range(PREFILL_LOGIT_ROWS):
                indexed = pl.cast(-1, pl.INT32)
                if CP_SIZE > 1:
                    indexed = pl.tile.read(requested, [0, slot])
                else:
                    indexed = pl.read(logit_rows, [slot])
                if indexed >= 0 and decoder_count > 0:
                    g = pl.min(indexed, decoder_count - 1)
                    src = g
                    if CP_SIZE > 1:
                        src = pl.read(decoder_restore, [g])
                    if src >= 0 and src // LOCAL_CAPACITY == cp_rank:
                        row = pl.cast(src % LOCAL_CAPACITY, pl.INDEX)
                        selected_previous[packed:packed + 1, :] = previous[row:row + 1, :]
                        for stream in pl.range(HC_MULT):
                            value = residual[row:row + 1, stream:stream + 1, :]
                            selected_residual[packed:packed + 1, stream:stream + 1, :] = value
                            pl.write(selected_pre, [packed, stream], pl.read(pre, [row, stream, 0]))
                            pl.write(selected_post, [packed, stream, 0], pl.read(post, [row, stream, 0]))
                            for j in pl.range(HC_MULT):
                                pl.write(selected_mix, [packed, stream, j], pl.read(mix, [row, stream, j]))
                        pl.write(destinations, [packed, 0], pl.cast(peer, pl.INT32))
                        pl.write(destinations, [packed, 1], pl.cast(slot, pl.INT32))
                        packed = packed + 1
        for row in pl.range(packed, rows):
            selected_previous[row:row + 1, :] = pl.full([1, D], dtype=pl.BF16, value=0.0)
            for stream in pl.range(HC_MULT):
                selected_residual[row:row + 1, stream:stream + 1, :] = pl.full([1, 1, D], dtype=pl.BF16, value=0.0)
                pl.write(selected_pre, [row, stream], 0.0)
                pl.write(selected_post, [row, stream, 0], 0.0)
                for j in pl.range(HC_MULT):
                    pl.write(selected_mix, [row, stream, j], 0.0)
            pl.write(destinations, [row, 0], pl.cast(-1, pl.INT32))
    local_hc = pl.create_tensor([rows, HC_MULT, D], dtype=pl.BF16)
    normalized = pl.create_tensor([rows, D], dtype=pl.BF16)
    deps = pl.array.create(2, pl.TASK_ID)
    deps[0] = moe_ready
    hc_post(selected_previous, selected_residual, selected_post, selected_mix, local_hc, D // 2, deps, 1)
    with pl.graph("prefill_head_norm"):
        hc_head_norm(local_hc, selected_pre, weight, normalized, worker_limit=64)

    indices = pl.create_tensor([PREFILL_LOGIT_ROWS], dtype=pl.INT32)
    if CP_SIZE > 1:
        workers = pl.max(1, pl.min(rows, pl.system.available_aiv_count()))
        with pl.spmd(workers, name_hint="prefill_head_publish", deps=[moe_ready]) as sent:
            worker = pl.tile.get_block_idx()
            for row in pl.range(worker, rows, workers):
                target_peer = pl.read(destinations, [row, 0])
                if target_peer >= 0:
                    target_slot = pl.read(destinations, [row, 1])
                    data = pl.load(normalized, [row, 0], [1, D])
                    pld.tile.remote_store(data, window, group_base + target_peer, [CP_SIZE + target_slot, 0])
        received = prefill_cp_ready(arrived, group_base, cp_rank, sent, CP_SIZE, epoch=2)
        with pl.spmd(1, name_hint="prefill_head_receive", deps=[received]):
            worker = pl.tile.get_block_idx()
            pl.system.cacheinvalid()
            for slot in pl.range(worker, PREFILL_LOGIT_ROWS):
                index = pl.cast(-1, pl.INT32)
                if pl.read(logit_rows, [slot]) >= 0 and decoder_count > 0:
                    normalized_row = pld.tile.remote_load(window, rank, [CP_SIZE + slot, 0], [1, D])
                    hidden = pl.store(normalized_row, [slot, 0], hidden)
                    index = pl.cast(slot, pl.INT32)
                else:
                    hidden = pl.store(pl.tile.full([1, D], dtype=pl.BF16, value=0.0), [slot, 0], hidden)
                pl.write(indices, [slot], index)
        retire_prefill_signals(hidden, arrived, group_base, cp_rank, group_size=CP_SIZE, projected=True)
    else:
        with pl.spmd(1, name_hint="prefill_head_local"):
            worker = pl.tile.get_block_idx()
            pl.system.cacheinvalid()
            for slot in pl.range(worker, PREFILL_LOGIT_ROWS):
                pl.write(indices, [slot], pl.cast(-1, pl.INT32))
            for row in pl.range(rows):
                if pl.read(destinations, [row, 0]) >= 0:
                    target_slot = pl.read(destinations, [row, 1])
                    hidden[target_slot:target_slot + 1, :] = normalized[row:row + 1, :]
                    pl.write(indices, [target_slot], target_slot)
    return hidden, indices


@pl.jit.inline(auto_scope=False)
def prefill_select_draft_rows(
    slots: pl.Tensor, decoder_rows: pl.Tensor, local_active: pl.Scalar[pl.INT32],
    source_rows: pl.Tensor, context_rows: pl.Tensor,
):
    """Compact locally owned Replay rows with at least one live Draft slot."""
    with pl.spmd(1, name_hint="prefill_select_draft_rows"):
        worker = pl.tile.get_block_idx()
        pl.system.cacheinvalid()
        packed = pl.cast(0, pl.INDEX)
        for row in pl.range(worker, local_active):
            g = pl.cast(row, pl.INT32)
            if CP_SIZE > 1:
                g = pl.read(decoder_rows, [row])
            live = False
            for layer in pl.range(DSPARK_DRAFT_LAYERS):
                if pl.read(slots, [layer, g]) >= 0:
                    live = True
            if live:
                pl.write(source_rows, [packed], pl.cast(row, pl.INT32))
                pl.write(context_rows, [packed], g)
                packed = packed + 1
    return context_rows


@pl.jit.inline(auto_scope=False)
def prefill_fwd(
    embedding_weight: pl.Tensor[[VOCAB_DYN, D], pl.BF16],
    engram_ids: pl.Tensor[[2 * CAPACITY * N_HASH_COLS, 1], pl.INT32],
    engram_payload: pld.DistributedTensor[[2 * ENGRAM_SHARD_ROWS, ENGRAM_ROW_BYTES], pl.UINT8],
    engram_wkv: pl.Tensor[[2, ENGRAM_K, ENGRAM_WEIGHT_N], pl.FP8E4M3FN],
    engram_wkv_scale: pl.Tensor[[2 * (ENGRAM_K // 32), ENGRAM_WEIGHT_N], pl.FP8E8M0],
    engram_weight: pl.Tensor[[2, HC_MULT, D], pl.FP32],
    embedding_ids: pl.Tensor[[CAPACITY], pl.INT64],
    initial_pre: pl.Tensor[[CAPACITY, HC_MULT], pl.FP32],
    identity_rows: pl.Tensor[[CAPACITY], pl.INT32],
    hc_attn_fn: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[WEIGHT_BANK_SIZE * 3], pl.FP32],
    hc_attn_base: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * D], pl.BF16],
    wq_a: pl.Tensor[[WEIGHT_BANK_SIZE, D, Q_LORA], pl.FP8E4M3FN],
    wq_a_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), Q_LORA], pl.FP8E8M0],
    q_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[WEIGHT_BANK_SIZE, Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN],
    wq_b_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (Q_LORA // MX_GROUP), LOCAL_H * HEAD_DIM], pl.FP8E8M0],
    wkv: pl.Tensor[[WKV_BANK_SIZE, D, HEAD_DIM], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), HEAD_DIM], pl.FP8E8M0],
    kv_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], pl.INT16],
    wo_b: pl.Tensor[[WEIGHT_BANK_SIZE, D, LOCAL_O_WIDTH], pl.FP8E4M3FN],
    wo_b_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (LOCAL_O_WIDTH // 64), D], pl.INT16],
    c2a_compressor_wkv: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.NZ],
    c2a_compressor_wgate: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.NZ],
    c1a_compressor_wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    compressor_norm_weight: pl.Tensor[[KV_SOURCE_COUNT * HEAD_DIM], pl.BF16],
    index_wk: pl.Tensor[[INDEX_SOURCE_COUNT, HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ],
    index_norm_weight: pl.Tensor[[INDEX_SOURCE_COUNT * INDEX_DIM], pl.BF16],
    index_wq_b: pl.Tensor[[INDEX_SOURCE_COUNT, Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN, pl.NZ],
    index_wq_b_scale: pl.Tensor[[INDEX_SOURCE_COUNT * (Q_LORA // MX_GROUP), INDEX_H * INDEX_DIM], pl.FP8E8M0],
    index_weights_proj: pl.Tensor[[INDEX_SOURCE_COUNT, D, INDEX_H], pl.BF16, pl.NZ],
    hc_ffn_fn: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[WEIGHT_BANK_SIZE * 3], pl.FP32],
    hc_ffn_base: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC], pl.FP32],
    ffn_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * D], pl.BF16],
    gate_weight: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, D], pl.BF16],
    correction_bias: pl.Tensor[[FWD_BIAS_SIZE], pl.FP32],
    routed_w1: pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_EXPERTS, MX_W1_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8],
    routed_w1_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (LOCAL_EXPERTS * (D // MX_GROUP)), MOE_INTER], pl.FP8E8M0],
    routed_w2: pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_EXPERTS, MX_W2_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8],
    routed_w2_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (LOCAL_EXPERTS * (MOE_INTER // MX_GROUP)), D], pl.FP8E8M0],
    routed_w3: pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_EXPERTS, MX_W3_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8],
    routed_w3_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (LOCAL_EXPERTS * (D // MX_GROUP)), MOE_INTER], pl.FP8E8M0],
    shared_w1: pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    shared_w1_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0],
    shared_w2: pl.Tensor[[WEIGHT_BANK_SIZE, MOE_INTER, D], pl.FP8E4M3FN],
    shared_w2_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (MOE_INTER // MX_GROUP), D], pl.FP8E8M0],
    shared_w3: pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    shared_w3_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0],
    counts: pl.Tensor[[RANKS, 2], pl.INT32],
    replay_rows: pl.Tensor[[CAPACITY], pl.INT32],
    position_ids: pl.Tensor[[2, CAPACITY], pl.INT32],
    freqs_cos: pl.Tensor[[2, ROPE_ROWS_DYN, 32], pl.FP32],
    freqs_sin: pl.Tensor[[2, ROPE_ROWS_DYN, 32], pl.FP32],
    window_slots: pl.Tensor[[2, CAPACITY], pl.INT64],
    history_slots: pl.Tensor[[2, HIST_DYN], pl.INT32],
    main_slots: pl.Tensor[[2, 2, MAIN_DYN], pl.INT32],
    main_map: pl.Tensor[[2, 2, MAP_DYN], pl.INT32],
    window_indices: pl.Tensor[[2, CAPACITY, 128], pl.INT32],
    c2a_compressed_slots: pl.Tensor[[CAPACITY], pl.INT64],
    c1a_compressed_slots: pl.Tensor[[CAPACITY], pl.INT32],
    token_to_req_indices: pl.Tensor[[2, CAPACITY], pl.INT32],
    query_start_loc: pl.Tensor[[2, Q_START_DYN], pl.INT32],
    c2a_index_block_table: pl.Tensor[[B_DYN, C2A_TABLE_DYN], pl.INT32],
    c1a_index_block_table: pl.Tensor[[B_DYN, C1A_TABLE_DYN], pl.INT32],
    state_block_table: pl.Tensor[[B_DYN, 1], pl.INT32],
    window_cache: pl.InOut[pl.Tensor[[40, WINDOW_PAGES, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    compressed_cache: pl.InOut[pl.Tensor[[5, PAGES, 64, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]],
    index_cache: pl.InOut[pl.Tensor[[5, PAGES, 64, 1, 64], pl.UINT8]],
    index_scales: pl.InOut[pl.Tensor[[5, PAGES, 64, 1, 4], pl.FP8E8M0]],
    state_cache: pl.InOut[pl.Tensor[[3, STATE_BLOCKS_DYN, C.STATE_CAPACITY, STATE_WIDTH], pl.FP32]],
    final_norm_weight: pl.Tensor[[D], pl.BF16],
    lm_head_weight: pl.Tensor[[D, VOCAB // LM_HEAD_TP_SIZE], pl.BF16, pl.NZ],
    logit_rows: pl.Tensor[[PREFILL_LOGIT_ROWS], pl.INT32],
    sampling_temperatures: pl.Tensor[[B_DYN], pl.FP32],
    sampling_top_ks: pl.Tensor[[B_DYN], pl.INT32],
    sampling_top_ps: pl.Tensor[[B_DYN], pl.FP32],
    sampling_seeds: pl.Tensor[[B_DYN], pl.INT64],
    sampling_positions: pl.Tensor[[B_DYN], pl.INT32],
    hidden_states: pl.Out[pl.Tensor[[HIDDEN_ROWS_DYN, D], pl.BF16]],
    logits: pl.Out[pl.Tensor[[PREFILL_LOGIT_ROWS, VOCAB], pl.FP32]],
    sampled_ids: pl.Out[pl.Tensor[[B_DYN, 8], pl.INT32]],
    moe_workspace: pld.DistributedTensor,
    attention_window: pld.DistributedTensor[[CAPACITY, D], pl.BF16],
    attention_arrived: pld.DistributedTensor[[CP_SIZE, 1], pl.INT32],
    replay_window: pld.DistributedTensor[[REPLAY_WINDOW_ROWS, REPLAY_WINDOW_WIDTH], pl.INT8],
    replay_arrived: pld.DistributedTensor[[CP_SIZE, 1], pl.INT32],
    head_cp_window: pld.DistributedTensor[[CP_SIZE + PREFILL_LOGIT_ROWS, D], pl.BF16],
    head_cp_arrived: pld.DistributedTensor[[CP_SIZE, 1], pl.INT32],
    head_hidden: pld.DistributedTensor[[LM_HEAD_TP_SIZE * PREFILL_LOGIT_ROWS, D], pl.BF16],
    head_hidden_done: pld.DistributedTensor[[C.LM_HEAD_TP_SIZE, 1], pl.INT32],
    head_logits: pld.DistributedTensor[[PREFILL_LOGIT_ROWS, VOCAB], pl.BF16],
    head_logits_done: pld.DistributedTensor[[C.LM_HEAD_TP_SIZE, 1], pl.INT32],
    rank: pl.Scalar[pl.INT32],
    capture_draft: pl.constexpr,
    draft_count: pl.Scalar[pl.INT32],
    draft_slots: pl.Tensor,
    draft_hidden: pl.Tensor,
    draft_context_rows: pl.Tensor,
):
    """Run both CED stages and retire communication signals after the decoder."""
    embedding_weight.bind_dynamic(0, VOCAB_DYN)
    hidden_states.bind_dynamic(0, HIDDEN_ROWS_DYN)
    compressed_cache.bind_dynamic(1, PAGES)
    index_cache.bind_dynamic(1, PAGES)
    index_scales.bind_dynamic(1, PAGES)
    state_cache.bind_dynamic(1, STATE_BLOCKS_DYN)
    state_block_table.bind_dynamic(0, B_DYN)
    c2a_index_block_table.bind_dynamic(0, B_DYN)
    c2a_index_block_table.bind_dynamic(1, C2A_TABLE_DYN)
    c1a_index_block_table.bind_dynamic(0, B_DYN)
    c1a_index_block_table.bind_dynamic(1, C1A_TABLE_DYN)
    query_start_loc.bind_dynamic(1, Q_START_DYN)
    freqs_cos.bind_dynamic(1, ROPE_ROWS_DYN)
    freqs_sin.bind_dynamic(1, ROPE_ROWS_DYN)

    encoder_count = pl.read(counts, [rank, 0])
    decoder_count = pl.read(counts, [rank, 1])
    # A partial encoder chunk can be just as short as decoder replay.
    # Keep the workspace capacity fixed and agree on one schedule per EP group.
    encoder_rows_ep = stage_moe_rows(counts, 0)
    replay_rows_ep = stage_moe_rows(counts, 1)
    # Select this rank's outer Calendar bucket from the counts and dynamic extents
    # that determine task counts, launch widths, and graph topology.
    bucket = pl.cast(encoder_count, pl.UINT64)
    bucket = bucket * pl.cast(1315423911, pl.UINT64) + pl.cast(decoder_count, pl.UINT64)
    bucket = bucket * pl.cast(1315423911, pl.UINT64) + pl.cast(encoder_rows_ep, pl.UINT64)
    bucket = bucket * pl.cast(1315423911, pl.UINT64) + pl.cast(replay_rows_ep, pl.UINT64)
    bucket = bucket * pl.cast(1315423911, pl.UINT64) + pl.cast(draft_count, pl.UINT64)
    bucket = bucket * pl.cast(1315423911, pl.UINT64) + pl.cast(pl.tensor.dim(history_slots, 1), pl.UINT64)
    bucket = bucket * pl.cast(1315423911, pl.UINT64) + pl.cast(pl.tensor.dim(main_slots, 2), pl.UINT64)
    bucket = bucket * pl.cast(1315423911, pl.UINT64) + pl.cast(pl.tensor.dim(main_map, 2), pl.UINT64)
    bucket = bucket * pl.cast(1315423911, pl.UINT64) + pl.cast(pl.tensor.dim(c2a_index_block_table, 1), pl.UINT64)
    bucket = bucket * pl.cast(1315423911, pl.UINT64) + pl.cast(pl.tensor.dim(c1a_index_block_table, 1), pl.UINT64)
    bucket = bucket * pl.cast(1315423911, pl.UINT64) + pl.cast(pl.tensor.dim(sampling_temperatures, 0), pl.UINT64)
    bucket = bucket * pl.cast(1315423911, pl.UINT64) + pl.cast(pl.tensor.dim(query_start_loc, 1), pl.UINT64)
    pl.system.set_outer_calendar_hash(bucket)
    compressed_cos = freqs_cos[1]
    compressed_sin = freqs_sin[1]

    q_rows = pl.create_tensor([2, LOCAL_CAPACITY], dtype=pl.INT32)
    restore_indices = pl.create_tensor([2, CAPACITY], dtype=pl.INT32)
    q_positions = pl.create_tensor([2, LOCAL_CAPACITY], dtype=pl.INT32)
    c2a_metadata = pl.create_tensor([C2A_META_PLANES, C2A_META_ROWS], dtype=pl.INT32)
    q_window_indices = pl.create_tensor([2, LOCAL_CAPACITY, 128], dtype=pl.INT32)
    q_index_metadata = pl.create_tensor([2, 3, LOCAL_CAPACITY], dtype=pl.INT32)
    row_workers = pl.min(pl.system.available_aiv_count(), (CAPACITY + 255) // 256)
    if CP_SIZE == 1:
        store_slots = pl.create_tensor([2, CAPACITY], dtype=pl.INT32)
        if encoder_count > 0 or decoder_count > 0:
            window_rows = pl.tensor.dim(window_cache, 1) * pl.tensor.dim(window_cache, 2)
            flat_slots = pl.reshape(window_slots, [2 * CAPACITY])
            _writers = prepare_window_writers(flat_slots, encoder_count, decoder_count, window_rows, store_slots)
    else:
        store_slots = window_slots
    # Small Reuse kernels resolve raw INT64 slots locally. Large ones share the INT32 map.
    if STAGE_REUSE_SLOTS:
        reuse_slots = store_slots
    else:
        reuse_slots = window_slots
    if CP_SIZE == 1:
        q_window_indices = pl.slice(window_indices, [2, LOCAL_CAPACITY, 128], [0, 0, 0])
        encoder_pairs = pl.create_tensor([CAPACITY], dtype=pl.INT32)
        prepare_prefill_query_ranges(
            position_ids, replay_rows, query_start_loc, q_index_metadata, encoder_pairs,
            encoder_count, decoder_count, CAPACITY,
        )
        # The three encoder C2A source layers share request slots and physical page IDs.
        c2a_cache_rows = pl.tensor.dim(compressed_cache, 1) * C2A_STORAGE_ROWS
        _prepared = pack_c2a_metadata(
            query_start_loc[0], position_ids[0], token_to_req_indices[0], state_block_table, c2a_compressed_slots,
            encoder_pairs, encoder_count, pl.cast(pl.tensor.dim(state_cache, 1), pl.INT32),
            c2a_cache_rows, c2a_metadata,
        )
    else:
        for stage_index in pl.range(2):
            count = encoder_count
            if stage_index == 1:
                count = decoder_count
            cp_rank = rank % CP_SIZE
            rows = q_rows[stage_index]
            staged = q_index_metadata[stage_index]
            restore = restore_indices[stage_index]
            local_positions = q_positions[stage_index]
            pair_positions = c2a_metadata[stage_index]
            with pl.spmd(row_workers, name_hint="prefill_cp_rows") as rows_ready:
                _prefill_rows(
                    position_ids, replay_rows, query_start_loc, rows, restore, staged, local_positions, pair_positions,
                    count, stage_index, cp_rank, pl.const(CP_SIZE, pl.INT32),
                )
            window_workers = pl.min(pl.system.available_aiv_count(), pl.min(32, LOCAL_CAPACITY))
            with pl.spmd(window_workers, name_hint="prefill_cp_windows", deps=[rows_ready]):
                worker = pl.tile.get_block_idx()
                for row in pl.range(worker, LOCAL_CAPACITY, window_workers):
                    source = pl.read(q_rows, [stage_index, row])
                    if source >= 0:
                        q_window_indices[stage_index, row:row + 1, :] = window_indices[stage_index, source:source + 1, :]
                    else:
                        q_window_indices[stage_index, row:row + 1, :] = pl.full([1, 128], dtype=pl.INT32, value=-1)

    # Decoder attention uses only active rows of these local buffers. The selector
    # merges live indices per chunk and the following MoE reads only the same prefix.
    topk_indices = pl.create_tensor([LOCAL_CAPACITY, INDEX_TOPK], dtype=pl.INT32)
    # DeepInfer's fixed 2048-block pool width is shared by every layer and query chunk.
    pool_block_ids = pl.create_tensor([LOCAL_CAPACITY, INDEX_POOL_BLOCKS], dtype=pl.INT32)

    q_hidden = pl.create_tensor([LOCAL_CAPACITY, D], dtype=pl.BF16)
    kv_hidden = pl.create_tensor([CAPACITY, D], dtype=pl.BF16)
    attn_output = pl.create_tensor([LOCAL_CAPACITY, D], dtype=pl.BF16)
    attn_residual = pl.create_tensor([LOCAL_CAPACITY, HC_MULT, D], dtype=pl.BF16)
    if CP_SIZE > 1:
        cp_initial_pre = pl.create_tensor([LOCAL_CAPACITY, HC_MULT], dtype=pl.FP32)
        cp_engram_ids = pl.create_tensor([2 * LOCAL_CAPACITY * N_HASH_COLS, 1], dtype=pl.INT32)
        pack_cp_prefill_inputs(
            embedding_ids, embedding_weight, initial_pre, engram_ids, q_rows[0],
            attn_residual, cp_initial_pre, cp_engram_ids, N_HASH_COLS,
        )
    attn_pre = pl.create_tensor([LOCAL_CAPACITY, HC_MULT, 1], dtype=pl.FP32)
    attn_post = pl.create_tensor([LOCAL_CAPACITY, HC_MULT, 1], dtype=pl.FP32)
    attn_mix = pl.create_tensor([LOCAL_CAPACITY, HC_MULT, HC_MULT], dtype=pl.FP32)
    moe_output = pl.create_tensor([LOCAL_CAPACITY, D], dtype=pl.BF16)
    moe_residual = pl.create_tensor([LOCAL_CAPACITY, HC_MULT, D], dtype=pl.BF16)
    moe_pre = pl.create_tensor([LOCAL_CAPACITY, HC_MULT, 1], dtype=pl.FP32)
    moe_post = pl.create_tensor([LOCAL_CAPACITY, HC_MULT, 1], dtype=pl.FP32)
    moe_mix = pl.create_tensor([LOCAL_CAPACITY, HC_MULT, HC_MULT], dtype=pl.FP32)
    moe_ready = pl.system.task_dummy(deps=[])
    # Keep the last collective epoch alive across per-layer attention scopes.
    last_attention_epoch = pl.array.create(1, pl.INT32)
    last_attention_epoch[0] = 0
    history_pages = pl.tensor.dim(compressed_cache, 1)
    c1a_cache_units = compressed_cache[3:5, :history_pages]
    c1a_cache = pl.reshape(c1a_cache_units, [history_pages, 128, 1, COMPRESSED_CACHE_BYTES])
    c1a_index_units = index_cache[3:5]
    c1a_index = pl.reshape(c1a_index_units, [history_pages, 128, 1, 64])
    c1a_scale_units = index_scales[3:5]
    c1a_scale = pl.reshape(c1a_scale_units, [history_pages, 128, 1, 4])

    kv_rows = pl.tensor.dim(history_slots, 1) + CAPACITY + pl.tensor.dim(main_slots, 2)
    kv_work = pl.create_tensor([kv_rows, HEAD_DIM], dtype=pl.BF16)
    merged_work = pl.create_tensor([LOCAL_CAPACITY, 640], dtype=pl.INT32)
    cp_group_base = rank // CP_SIZE * CP_SIZE
    cp_rank = rank % CP_SIZE
    local_encoder_active = local_active_rows(encoder_count, cp_rank)
    local_decoder_active = local_active_rows(decoder_count, cp_rank)
    draft_source_rows = pl.create_tensor([LOCAL_CAPACITY], dtype=pl.INT32)
    if capture_draft:
        prefill_select_draft_rows(
            draft_slots, q_rows[1], local_decoder_active, draft_source_rows, draft_context_rows,
        )
    # L20 gathers the shared keys once. The dense pair planes are followed by
    # the same scales in token order for sparse scoring at L24, L28, L32 and L36.
    index_rows = pl.tensor.dim(main_slots, 2)
    c1a_keys = pl.create_tensor([index_rows, INDEX_DIM // 2], dtype=pl.UINT8)
    c1a_key_scales = pl.create_tensor([4 * index_rows, 2], dtype=pl.UINT8)
    sparse_metadata, compact_lens = allocate_reindex_metadata(local_decoder_active)
    for layer in pl.range(N_LAYERS):
        prev_ready = pl.system.task_invalid()
        stage = layer // 20
        active = encoder_count
        local_active = local_encoder_active
        moe_rows = encoder_rows_ep
        if stage == 1:
            active = decoder_count
            local_active = local_decoder_active
            moe_rows = replay_rows_ep
        kv_source = pl.min(pl.max((layer - 2) // 6, 0), 2)
        if layer >= 20:
            kv_source = 3
        index_source = kv_source
        if layer >= 24:
            index_source = (layer - 24) // 4 + 4
        c2a_source = pl.min(kv_source, 2)
        weight_layer = layer % WEIGHT_BANK_SIZE
        mix_offset = weight_layer * MIX_HC
        layer_attn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32] = hc_attn_fn[mix_offset : mix_offset + MIX_HC]
        hc_scale_offset = weight_layer * 3
        layer_attn_scale: pl.Tensor[[3], pl.FP32] = hc_attn_scale[hc_scale_offset : hc_scale_offset + 3]
        layer_attn_base: pl.Tensor[[MIX_HC], pl.FP32] = hc_attn_base[mix_offset : mix_offset + MIX_HC]
        layer_ffn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32] = hc_ffn_fn[mix_offset : mix_offset + MIX_HC]
        layer_ffn_scale: pl.Tensor[[3], pl.FP32] = hc_ffn_scale[hc_scale_offset : hc_scale_offset + 3]
        layer_ffn_base: pl.Tensor[[MIX_HC], pl.FP32] = hc_ffn_base[mix_offset : mix_offset + MIX_HC]
        norm_offset = weight_layer * D
        layer_attn_norm: pl.Tensor[[D], pl.BF16] = attn_norm_weight[norm_offset : norm_offset + D]
        layer_ffn_norm: pl.Tensor[[D], pl.BF16] = ffn_norm_weight[norm_offset : norm_offset + D]
        q_norm_offset = weight_layer * Q_LORA
        layer_q_norm: pl.Tensor[[Q_LORA], pl.BF16] = q_norm_weight[q_norm_offset : q_norm_offset + Q_LORA]
        kv_norm_offset = weight_layer * HEAD_DIM
        layer_kv_norm: pl.Tensor[[HEAD_DIM], pl.BF16] = kv_norm_weight[kv_norm_offset : kv_norm_offset + HEAD_DIM]
        layer_wq_a: pl.Tensor[[D, Q_LORA], pl.FP8E4M3FN] = wq_a[weight_layer]
        hidden_scale_offset = weight_layer * (D // MX_GROUP)
        layer_wq_a_scale: pl.Tensor[[D // MX_GROUP, Q_LORA], pl.FP8E8M0, pl.MX_B_NN] = wq_a_scale[hidden_scale_offset : hidden_scale_offset + D // MX_GROUP]
        layer_wq_b: pl.Tensor[[Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN] = wq_b[weight_layer]
        query_scale_offset = weight_layer * (Q_LORA // MX_GROUP)
        layer_wq_b_scale: pl.Tensor[[Q_LORA // MX_GROUP, LOCAL_H * HEAD_DIM], pl.FP8E8M0, pl.MX_B_NN] = wq_b_scale[query_scale_offset : query_scale_offset + Q_LORA // MX_GROUP]
        layer_wkv: pl.Tensor[[D, HEAD_DIM], pl.FP8E4M3FN] = wkv[layer % WKV_BANK_SIZE]
        layer_wkv_scale: pl.Tensor[[D // MX_GROUP, HEAD_DIM], pl.FP8E8M0, pl.MX_B_NN] = wkv_scale[hidden_scale_offset : hidden_scale_offset + D // MX_GROUP]
        layer_wo_b: pl.Tensor[[D, LOCAL_O_WIDTH], pl.FP8E4M3FN] = wo_b[weight_layer]
        output_scale_offset = weight_layer * (LOCAL_O_WIDTH // 64)
        scale_end = output_scale_offset + LOCAL_O_WIDTH // 64
        layer_wo_b_scale: pl.Tensor[[LOCAL_O_WIDTH // 64, D], pl.INT16] = wo_b_scale[output_scale_offset:scale_end]
        layer_shared_w1: pl.Tensor[[D, MOE_INTER], pl.FP8E4M3FN] = shared_w1[weight_layer]
        layer_shared_w1_scale: pl.Tensor[[D // MX_GROUP, MOE_INTER], pl.FP8E8M0, pl.MX_B_NN] = shared_w1_scale[hidden_scale_offset : hidden_scale_offset + D // MX_GROUP]
        layer_shared_w2: pl.Tensor[[MOE_INTER, D], pl.FP8E4M3FN] = shared_w2[weight_layer]
        ffn_scale_offset = weight_layer * (MOE_INTER // MX_GROUP)
        layer_shared_w2_scale: pl.Tensor[[MOE_INTER // MX_GROUP, D], pl.FP8E8M0, pl.MX_B_NN] = shared_w2_scale[ffn_scale_offset : ffn_scale_offset + MOE_INTER // MX_GROUP]
        layer_shared_w3: pl.Tensor[[D, MOE_INTER], pl.FP8E4M3FN] = shared_w3[weight_layer]
        layer_shared_w3_scale: pl.Tensor[[D // MX_GROUP, MOE_INTER], pl.FP8E8M0, pl.MX_B_NN] = shared_w3_scale[hidden_scale_offset : hidden_scale_offset + D // MX_GROUP]
        sink_offset = weight_layer * LOCAL_H
        layer_attn_sink: pl.Tensor[[LOCAL_H], pl.FP32] = attn_sink[sink_offset : sink_offset + LOCAL_H]
        group_offset = weight_layer * LOCAL_O_GROUPS
        layer_wo_a: pl.Tensor[[LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.FP8E4M3FN] = wo_a[group_offset : group_offset + LOCAL_O_GROUPS]
        layer_wo_a_scale: pl.Tensor[[LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], pl.INT16] = wo_a_scale[group_offset : group_offset + LOCAL_O_GROUPS]
        layer_compressor_wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ] = c2a_compressor_wkv[c2a_source]
        layer_compressor_wgate: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ] = c2a_compressor_wgate[c2a_source]
        compressor_norm_offset = kv_source * HEAD_DIM
        layer_compressor_norm: pl.Tensor[[HEAD_DIM], pl.BF16] = compressor_norm_weight[compressor_norm_offset : compressor_norm_offset + HEAD_DIM]
        layer_index_wk: pl.Tensor[[HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ] = index_wk[index_source]
        index_norm_offset = index_source * INDEX_DIM
        layer_index_norm: pl.Tensor[[INDEX_DIM], pl.BF16] = index_norm_weight[index_norm_offset : index_norm_offset + INDEX_DIM]
        layer_index_wq_b: pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN, pl.NZ] = index_wq_b[index_source]
        index_scale_offset = index_source * (Q_LORA // MX_GROUP)
        layer_index_wq_b_scale: pl.Tensor[[Q_LORA // MX_GROUP, INDEX_H * INDEX_DIM], pl.FP8E8M0, pl.MX_B_NN] = index_wq_b_scale[index_scale_offset : index_scale_offset + Q_LORA // MX_GROUP]
        layer_index_weights: pl.Tensor[[D, INDEX_H], pl.BF16, pl.NZ] = index_weights_proj[index_source]
        gate_offset = weight_layer * N_EXPERTS
        layer_gate_weight: pl.Tensor[[N_EXPERTS, D], pl.BF16] = gate_weight[gate_offset : gate_offset + N_EXPERTS]
        bias_offset = gate_offset
        if BALANCED_PREFILL_ROUTING:
            # The fixture packs bias in each stage's CP-local token order.
            bias_offset = (2 * weight_layer + stage) * STAGE_BIAS_SIZE
        layer_gate_bias = pl.slice(correction_bias, [STAGE_BIAS_SIZE], [bias_offset])
        expert_offset = weight_layer * LOCAL_EXPERTS
        layer_routed_w1: pl.Tensor[[LOCAL_EXPERTS, MX_W1_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8] = routed_w1[expert_offset : expert_offset + LOCAL_EXPERTS]
        expert_up_scale_offset = weight_layer * (LOCAL_EXPERTS * (D // MX_GROUP))
        layer_routed_w1_scale: pl.Tensor[[LOCAL_EXPERTS * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0, pl.MX_B_NN] = routed_w1_scale[expert_up_scale_offset : expert_up_scale_offset + LOCAL_EXPERTS * (D // MX_GROUP)]
        layer_routed_w2: pl.Tensor[[LOCAL_EXPERTS, MX_W2_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8] = routed_w2[expert_offset : expert_offset + LOCAL_EXPERTS]
        expert_down_scale_offset = weight_layer * (LOCAL_EXPERTS * (MOE_INTER // MX_GROUP))
        layer_routed_w2_scale: pl.Tensor[[LOCAL_EXPERTS * (MOE_INTER // MX_GROUP), D], pl.FP8E8M0, pl.MX_B_NN] = routed_w2_scale[expert_down_scale_offset : expert_down_scale_offset + LOCAL_EXPERTS * (MOE_INTER // MX_GROUP)]
        layer_routed_w3: pl.Tensor[[LOCAL_EXPERTS, MX_W3_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8] = routed_w3[expert_offset : expert_offset + LOCAL_EXPERTS]
        layer_routed_w3_scale: pl.Tensor[[LOCAL_EXPERTS * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0, pl.MX_B_NN] = routed_w3_scale[expert_up_scale_offset : expert_up_scale_offset + LOCAL_EXPERTS * (D // MX_GROUP)]
        attention_epoch = pl.cast(last_attention_epoch[0] + 1, pl.INT32)
        attn_rows = (LOCAL_CAPACITY + PREFILL_QKV_M_TILE - 1) // PREFILL_QKV_M_TILE * PREFILL_QKV_M_TILE
        attn_payload = pl.create_tensor([attn_rows, D], dtype=pl.FP8E4M3FN)
        attn_scales = pl.create_tensor([D // 64, attn_rows], dtype=pl.INT16)
        mode = 0
        if layer >= 20:
            mode = 5
            if layer == 20:
                mode = 3
            elif layer % 4 == 0:
                mode = 4
        elif layer >= 2:
            mode = 2
            if (layer - 2) % 6 == 0:
                mode = 1

        cp1_reuse = CP_SIZE == 1 and (mode == 2 or mode == 5)
        if layer == 0 or layer == 1 or layer == 14:
            if layer == 0:
                if CP_SIZE > 1:
                    local_pre = cp_initial_pre
                else:
                    embedding_rows = pl.cast(encoder_count, pl.INDEX)
                    pack_x_hc(embedding_ids, embedding_weight, attn_residual, embedding_rows, D)
                    local_pre = pl.reshape(initial_pre, [LOCAL_CAPACITY, HC_MULT])
            else:
                _prefill_hc_post(
                    moe_output, moe_residual, moe_post, moe_mix, attn_residual, local_encoder_active, moe_ready,
                )
                local_pre = pl.reshape(moe_pre, [LOCAL_CAPACITY, HC_MULT])
                local_engram_ids = engram_ids
                if CP_SIZE > 1:
                    local_engram_ids = cp_engram_ids
                engram_slot = layer // 14
                engram_scale_offset = engram_slot * (ENGRAM_K // 32)
                layer_engram_scale = engram_wkv_scale[engram_scale_offset : engram_scale_offset + ENGRAM_K // 32]
                engram(
                    local_engram_ids, engram_payload, engram_slot, ENGRAM_SHARD_ROWS,
                    engram_wkv[engram_slot], layer_engram_scale, engram_weight[engram_slot],
                    attn_residual, attn_residual, pre_mix=local_pre,
                    active_rows=pl.cast(local_encoder_active, pl.INDEX),
                )
            if local_encoder_active > 0:
                # The projection reads the input extent and the reduction reads the pre-mix extent.
                encoder_rows = pl.cast(local_encoder_active, pl.INDEX)
                # Only layer zero receives the embedding identity mix. Engram uses the preceding mix.
                hc_pre(
                    attn_residual[:encoder_rows, :, :], local_pre[:encoder_rows, :],
                    layer_attn_fn, layer_attn_scale, layer_attn_base, layer_attn_norm,
                    attn_pre[:encoder_rows, :, :], attn_post[:encoder_rows, :, :],
                    attn_mix[:encoder_rows, :, :], q_hidden, attn_payload, attn_scales,
                    HC_PRE_ROW_TILE, layer == 0,
                )
        elif CP_SIZE == 1 and layer == 20:
            # CP1 decoder rows are in request order. Publish every encoder KV input,
            # but write lazy HC state and both QKV input formats in replay order.
            with pl.graph("prefill_mega_mhc_replay"):
                mega_mhc_replay(
                    moe_output, moe_residual, moe_pre, moe_post, moe_mix,
                    layer_attn_fn, layer_attn_scale, layer_attn_base, layer_attn_norm,
                    replay_rows, local_encoder_active, local_active,
                    attn_residual, attn_pre, attn_post, attn_mix, q_hidden, kv_hidden,
                    attn_payload, attn_scales,
                )
            _encoder_ready = prefill_publish_decoder(
                kv_hidden, c1a_compressor_wkv, layer_compressor_norm, layer_index_wk, layer_index_norm,
                compressed_cos, compressed_sin, c1a_compressed_slots, c1a_cache, c1a_index, encoder_count,
                index_scales=c1a_scale, positions=position_ids[0],
            )
        elif CP_SIZE > 1 and layer == 20:
            encoder_hidden = pl.create_tensor([LOCAL_CAPACITY, D], dtype=pl.BF16)
            encoder_residual = pl.create_tensor([LOCAL_CAPACITY, HC_MULT, D], dtype=pl.BF16)
            encoder_pre = pl.create_tensor([LOCAL_CAPACITY, HC_MULT, 1], dtype=pl.FP32)
            encoder_post = pl.create_tensor([LOCAL_CAPACITY, HC_MULT, 1], dtype=pl.FP32)
            encoder_mix = pl.create_tensor([LOCAL_CAPACITY, HC_MULT, HC_MULT], dtype=pl.FP32)
            encoder_payload = pl.create_tensor([attn_rows, D], dtype=pl.FP8E4M3FN)
            encoder_scales = pl.create_tensor([D // 64, attn_rows], dtype=pl.INT16)
            if local_encoder_active > 0:
                with pl.graph("prefill_encoder_mhc"):
                    mega_mhc(
                        moe_output[:local_encoder_active, :], moe_residual, moe_pre, moe_post, moe_mix,
                        layer_attn_fn, layer_attn_scale, layer_attn_base, layer_attn_norm,
                        encoder_residual, encoder_pre, encoder_post, encoder_mix, encoder_hidden,
                        encoder_payload, encoder_scales,
                    )
            _encoder_ready, _encoder_read = prefill_publish_decoder_cp(
                encoder_hidden, c1a_compressor_wkv, layer_compressor_norm, layer_index_wk, layer_index_norm,
                compressed_cos, compressed_sin, c1a_compressed_slots, c1a_cache, c1a_index,
                local_encoder_active, encoder_count, attention_window, attention_arrived, restore_indices[0],
                cp_group_base, cp_rank, attention_epoch,
                index_scales=c1a_scale, positions=position_ids[0],
            )
            attention_epoch = pl.cast(attention_epoch + 1, pl.INT32)
            prefill_cp_redistribute_replay(
                encoder_hidden, encoder_residual, encoder_pre, encoder_post, encoder_mix, encoder_payload,
                encoder_scales, q_hidden, attn_residual, attn_pre, attn_post, attn_mix, attn_payload, attn_scales,
                replay_rows, restore_indices[0], restore_indices[1], q_rows[1], encoder_count, decoder_count,
                local_active, replay_window, replay_arrived, cp_group_base, cp_rank, moe_ready,
            )
        else:
            # Resolve CP at compile time so only CP1 builds the local Reuse graph.
            if CP_SIZE == 1:
                if cp1_reuse:
                    with pl.scope():
                        if local_active > 0:
                            prefill_c1a_reuse(
                                moe_output[:local_active, :], moe_residual, moe_pre, moe_post, moe_mix,
                                layer_attn_fn, layer_attn_scale, layer_attn_base, layer_attn_norm,
                                layer_wq_a, layer_wq_a_scale, layer_q_norm, layer_wq_b, layer_wq_b_scale,
                                layer_wkv, layer_wkv_scale, layer_kv_norm, layer_attn_sink,
                                layer_wo_a, layer_wo_a_scale, layer_wo_b, layer_wo_b_scale,
                                history_slots[stage], kv_work, merged_work, compressed_cos, compressed_sin, position_ids[stage],
                                reuse_slots[stage], active, window_cache[layer],
                                attn_residual, attn_pre, attn_post, attn_mix, q_hidden,
                                attn_payload, attn_output, STAGE_REUSE_SLOTS,
                            )
                        # Replay MoE reads only the valid rows.
                        if mode == 2:
                            zero_bf16_padding(attn_output, active)
            if not cp1_reuse and local_active > 0:
                # Per-layer graph boundaries reuse A5 calendar notification counters.
                with pl.graph("prefill_mega_mhc"):
                    mega_mhc(
                        moe_output[:local_active, :], moe_residual, moe_pre, moe_post, moe_mix,
                        layer_attn_fn, layer_attn_scale, layer_attn_base, layer_attn_norm,
                        attn_residual, attn_pre, attn_post, attn_mix, q_hidden,
                        attn_payload, attn_scales,
                    )

        if capture_draft and DSPARK_TARGET_LAYER_IDS[0] <= layer and layer <= DSPARK_LAST_TARGET_LAYER:
            target_column = pl.cast((layer - DSPARK_TARGET_LAYER_IDS[0]) * D, pl.INT32)
            local_residual = pl.reshape(attn_residual, [LOCAL_CAPACITY, HC_DIM])
            hc_capture_indexed(local_residual, draft_hidden, draft_source_rows, draft_count, target_column)

        with pl.scope():
            attention_restore = identity_rows
            if CP_SIZE > 1:
                attention_restore = restore_indices[stage]
            if cp1_reuse:
                window_epoch = attention_epoch
            elif layer >= 20:
                _attn, window_epoch = prefill_attention_entry(
                    q_hidden,
                    layer_wq_a, layer_wq_a_scale, layer_q_norm, layer_wq_b, layer_wq_b_scale,
                    layer_wkv, layer_wkv_scale, layer_kv_norm, layer_attn_sink,
                    layer_wo_a, layer_wo_a_scale, layer_wo_b, layer_wo_b_scale,
                    compressed_cos, compressed_sin, store_slots[stage], history_slots[stage],
                    main_slots[0, 1], kv_work, merged_work, q_window_indices[stage],
                    q_positions[stage],
                    q_index_metadata[stage, 0], q_index_metadata[stage, 1], q_index_metadata[stage, 2],
                    attention_restore, window_cache[layer], c1a_cache, token_to_req_indices[stage],
                    c1a_index, c1a_scale, c1a_index_block_table,
                    c1a_keys, c1a_key_scales, sparse_metadata, compact_lens, pl.cast(layer == 24, pl.INT32),
                    position_ids[stage], compressed_cos, compressed_sin, c2a_metadata,
                    c1a_compressor_wkv, layer_compressor_wgate,
                    query_start_loc[stage], state_block_table, state_cache[c2a_source], layer_compressor_norm,
                    c1a_compressed_slots, layer_index_wk, layer_index_norm, layer_index_wq_b, layer_index_wq_b_scale,
                    layer_index_weights, pool_block_ids, topk_indices,
                    attention_window, attention_arrived,
                    attn_output,
                    local_active, cp_group_base, cp_rank, active, attention_epoch, mode,
                    c1a_phase=True, attn_payload=attn_payload, attn_scales=attn_scales,
                    base_freqs_cos=freqs_cos[0], base_freqs_sin=freqs_sin[0],
                )
            else:
                _attn, window_epoch = prefill_attention_entry(
                    q_hidden,
                    layer_wq_a, layer_wq_a_scale, layer_q_norm, layer_wq_b, layer_wq_b_scale,
                    layer_wkv, layer_wkv_scale, layer_kv_norm, layer_attn_sink,
                    layer_wo_a, layer_wo_a_scale, layer_wo_b, layer_wo_b_scale,
                    compressed_cos, compressed_sin, store_slots[stage], history_slots[stage],
                    main_slots[stage, 0], kv_work, merged_work, q_window_indices[stage],
                    q_positions[stage],
                    q_index_metadata[stage, 0], q_index_metadata[stage, 1], q_index_metadata[stage, 2],
                    attention_restore, window_cache[layer], compressed_cache[c2a_source],
                    token_to_req_indices[stage],
                    index_cache[c2a_source], index_scales[c2a_source], c2a_index_block_table,
                    c1a_keys, c1a_key_scales, sparse_metadata, compact_lens, pl.cast(layer == 24, pl.INT32),
                    position_ids[stage], compressed_cos, compressed_sin, c2a_metadata,
                    layer_compressor_wkv, layer_compressor_wgate,
                    query_start_loc[stage], state_block_table, state_cache[c2a_source], layer_compressor_norm,
                    c2a_compressed_slots, layer_index_wk, layer_index_norm, layer_index_wq_b, layer_index_wq_b_scale,
                    layer_index_weights, pool_block_ids, topk_indices,
                    attention_window, attention_arrived,
                    attn_output,
                    local_active, cp_group_base, cp_rank, active, attention_epoch, mode,
                    c1a_phase=False, attn_payload=attn_payload, attn_scales=attn_scales,
                    base_freqs_cos=freqs_cos[0], base_freqs_sin=freqs_sin[0],
                )
            last_attention_epoch[0] = window_epoch

        layer_moe_ready = prefill_moe(
            attn_output, attn_residual, attn_pre, attn_post, attn_mix,
            layer_ffn_fn, layer_ffn_scale, layer_ffn_base, layer_ffn_norm,
            moe_residual, moe_pre, moe_post, moe_mix,
            layer_gate_weight, layer_gate_bias,
            layer_routed_w1, layer_routed_w1_scale, layer_routed_w2, layer_routed_w2_scale,
            layer_routed_w3, layer_routed_w3_scale,
            layer_shared_w1, layer_shared_w1_scale, layer_shared_w2, layer_shared_w2_scale,
            layer_shared_w3, layer_shared_w3_scale,
            moe_output, moe_workspace, local_active, moe_rows, prev_ready,
            payload_offset=MOE_INPUT_PAYLOAD_OFFSET, scale_offset=MOE_INPUT_SCALE_OFFSET,
            capacity=LOCAL_CAPACITY, local_experts=LOCAL_EXPERTS, active_prefix_only=True,
        )
        if moe_rows > 0:
            moe_ready = layer_moe_ready

    head_input, head_indices = prefill_head_rows(
        moe_output, moe_residual, moe_pre, moe_post, moe_mix, final_norm_weight, logit_rows,
        restore_indices[1], decoder_count, head_cp_window, head_cp_arrived, rank, cp_group_base, cp_rank, moe_ready,
        hidden_states,
    )
    if CP_SIZE > 1:
        retire_prefill_signals(head_input, attention_arrived, cp_group_base, cp_rank, group_size=CP_SIZE, projected=True)
        retire_prefill_signals(head_input, replay_arrived, cp_group_base, cp_rank, group_size=CP_SIZE, projected=True)
    lm_head_after(
        head_input, lm_head_weight, head_indices, logits,
        head_hidden, head_hidden_done, head_logits, head_logits_done,
        rank, PREFILL_LOGIT_ROWS, moe_ready,
    )
    clear_lm_head_signals(logits, head_hidden_done, head_logits_done)
    sample_rows = pl.tensor.dim(sampling_temperatures, 0)
    sample(
        logits[:sample_rows, :], sampling_temperatures, sampling_top_ks, sampling_top_ps,
        sampling_seeds, sampling_positions, sampled_ids,
    )
    return logits, sampled_ids


@pl.jit(auto_scope=False)
def l2_prefill_fwd(
    embedding_weight: pl.Tensor[[VOCAB_DYN, D], pl.BF16],
    engram_ids: pl.Tensor[[2 * CAPACITY * N_HASH_COLS, 1], pl.INT32],
    engram_payload: pld.DistributedTensor[[2 * ENGRAM_SHARD_ROWS, ENGRAM_ROW_BYTES], pl.UINT8],
    engram_wkv: pl.Tensor[[2, ENGRAM_K, ENGRAM_WEIGHT_N], pl.FP8E4M3FN],
    engram_wkv_scale: pl.Tensor[[2 * (ENGRAM_K // 32), ENGRAM_WEIGHT_N], pl.FP8E8M0],
    engram_weight: pl.Tensor[[2, HC_MULT, D], pl.FP32],
    embedding_ids: pl.Tensor[[CAPACITY], pl.INT64],
    initial_pre: pl.Tensor[[CAPACITY, HC_MULT], pl.FP32],
    identity_rows: pl.Tensor[[CAPACITY], pl.INT32],
    hc_attn_fn: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[WEIGHT_BANK_SIZE * 3], pl.FP32],
    hc_attn_base: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * D], pl.BF16],
    wq_a: pl.Tensor[[WEIGHT_BANK_SIZE, D, Q_LORA], pl.FP8E4M3FN],
    wq_a_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), Q_LORA], pl.FP8E8M0],
    q_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[WEIGHT_BANK_SIZE, Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN],
    wq_b_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (Q_LORA // MX_GROUP), LOCAL_H * HEAD_DIM], pl.FP8E8M0],
    wkv: pl.Tensor[[WKV_BANK_SIZE, D, HEAD_DIM], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), HEAD_DIM], pl.FP8E8M0],
    kv_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], pl.INT16],
    wo_b: pl.Tensor[[WEIGHT_BANK_SIZE, D, LOCAL_O_WIDTH], pl.FP8E4M3FN],
    wo_b_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (LOCAL_O_WIDTH // 64), D], pl.INT16],
    c2a_compressor_wkv: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.NZ],
    c2a_compressor_wgate: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.NZ],
    c1a_compressor_wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    compressor_norm_weight: pl.Tensor[[KV_SOURCE_COUNT * HEAD_DIM], pl.BF16],
    index_wk: pl.Tensor[[INDEX_SOURCE_COUNT, HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ],
    index_norm_weight: pl.Tensor[[INDEX_SOURCE_COUNT * INDEX_DIM], pl.BF16],
    index_wq_b: pl.Tensor[[INDEX_SOURCE_COUNT, Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN, pl.NZ],
    index_wq_b_scale: pl.Tensor[[INDEX_SOURCE_COUNT * (Q_LORA // MX_GROUP), INDEX_H * INDEX_DIM], pl.FP8E8M0],
    index_weights_proj: pl.Tensor[[INDEX_SOURCE_COUNT, D, INDEX_H], pl.BF16, pl.NZ],
    hc_ffn_fn: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[WEIGHT_BANK_SIZE * 3], pl.FP32],
    hc_ffn_base: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC], pl.FP32],
    ffn_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * D], pl.BF16],
    gate_weight: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, D], pl.BF16],
    correction_bias: pl.Tensor[[FWD_BIAS_SIZE], pl.FP32],
    routed_w1: pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_EXPERTS, MX_W1_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8],
    routed_w1_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (LOCAL_EXPERTS * (D // MX_GROUP)), MOE_INTER], pl.FP8E8M0],
    routed_w2: pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_EXPERTS, MX_W2_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8],
    routed_w2_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (LOCAL_EXPERTS * (MOE_INTER // MX_GROUP)), D], pl.FP8E8M0],
    routed_w3: pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_EXPERTS, MX_W3_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8],
    routed_w3_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (LOCAL_EXPERTS * (D // MX_GROUP)), MOE_INTER], pl.FP8E8M0],
    shared_w1: pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    shared_w1_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0],
    shared_w2: pl.Tensor[[WEIGHT_BANK_SIZE, MOE_INTER, D], pl.FP8E4M3FN],
    shared_w2_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (MOE_INTER // MX_GROUP), D], pl.FP8E8M0],
    shared_w3: pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    shared_w3_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0],
    counts: pl.Tensor[[RANKS, 2], pl.INT32],
    replay_rows: pl.Tensor[[CAPACITY], pl.INT32],
    position_ids: pl.Tensor[[2, CAPACITY], pl.INT32],
    freqs_cos: pl.Tensor[[2, ROPE_ROWS_DYN, 32], pl.FP32],
    freqs_sin: pl.Tensor[[2, ROPE_ROWS_DYN, 32], pl.FP32],
    window_slots: pl.Tensor[[2, CAPACITY], pl.INT64],
    history_slots: pl.Tensor[[2, HIST_DYN], pl.INT32],
    main_slots: pl.Tensor[[2, 2, MAIN_DYN], pl.INT32],
    main_map: pl.Tensor[[2, 2, MAP_DYN], pl.INT32],
    window_indices: pl.Tensor[[2, CAPACITY, 128], pl.INT32],
    c2a_compressed_slots: pl.Tensor[[CAPACITY], pl.INT64],
    c1a_compressed_slots: pl.Tensor[[CAPACITY], pl.INT32],
    token_to_req_indices: pl.Tensor[[2, CAPACITY], pl.INT32],
    query_start_loc: pl.Tensor[[2, Q_START_DYN], pl.INT32],
    c2a_index_block_table: pl.Tensor[[B_DYN, C2A_TABLE_DYN], pl.INT32],
    c1a_index_block_table: pl.Tensor[[B_DYN, C1A_TABLE_DYN], pl.INT32],
    state_block_table: pl.Tensor[[B_DYN, 1], pl.INT32],
    final_norm_weight: pl.Tensor[[D], pl.BF16],
    lm_head_weight: pl.Tensor[[D, VOCAB // LM_HEAD_TP_SIZE], pl.BF16, pl.NZ],
    logit_rows: pl.Tensor[[PREFILL_LOGIT_ROWS], pl.INT32],
    sampling_temperatures: pl.Tensor[[B_DYN], pl.FP32],
    sampling_top_ks: pl.Tensor[[B_DYN], pl.INT32],
    sampling_top_ps: pl.Tensor[[B_DYN], pl.FP32],
    sampling_seeds: pl.Tensor[[B_DYN], pl.INT64],
    sampling_positions: pl.Tensor[[B_DYN], pl.INT32],
    moe_workspace: pld.DistributedTensor,
    attention_window: pld.DistributedTensor[[CAPACITY, D], pl.BF16],
    attention_arrived: pld.DistributedTensor[[CP_SIZE, 1], pl.INT32],
    replay_window: pld.DistributedTensor[[REPLAY_WINDOW_ROWS, REPLAY_WINDOW_WIDTH], pl.INT8],
    replay_arrived: pld.DistributedTensor[[CP_SIZE, 1], pl.INT32],
    head_cp_window: pld.DistributedTensor[[CP_SIZE + PREFILL_LOGIT_ROWS, D], pl.BF16],
    head_cp_arrived: pld.DistributedTensor[[CP_SIZE, 1], pl.INT32],
    head_hidden: pld.DistributedTensor[[LM_HEAD_TP_SIZE * PREFILL_LOGIT_ROWS, D], pl.BF16],
    head_hidden_done: pld.DistributedTensor[[C.LM_HEAD_TP_SIZE, 1], pl.INT32],
    head_logits: pld.DistributedTensor[[PREFILL_LOGIT_ROWS, VOCAB], pl.BF16],
    head_logits_done: pld.DistributedTensor[[C.LM_HEAD_TP_SIZE, 1], pl.INT32],
    window_cache: pl.InOut[pl.Tensor[[40, WINDOW_PAGES, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    compressed_cache: pl.InOut[pl.Tensor[[5, PAGES, 64, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]],
    index_cache: pl.InOut[pl.Tensor[[5, PAGES, 64, 1, 64], pl.UINT8]],
    index_scales: pl.InOut[pl.Tensor[[5, PAGES, 64, 1, 4], pl.FP8E8M0]],
    state_cache: pl.InOut[pl.Tensor[[3, STATE_BLOCKS_DYN, C.STATE_CAPACITY, STATE_WIDTH], pl.FP32]],
    hidden_states: pl.Out[pl.Tensor[[HIDDEN_ROWS_DYN, D], pl.BF16]],
    logits: pl.Out[pl.Tensor[[PREFILL_LOGIT_ROWS, VOCAB], pl.FP32]],
    sampled_ids: pl.Out[pl.Tensor[[B_DYN, 8], pl.INT32]],
    rank: pl.Scalar[pl.INT32],
) -> None:
    draft_slots = pl.create_tensor([DSPARK_DRAFT_LAYERS, CAPACITY], dtype=pl.INT64)
    draft_hidden = pl.create_tensor([LOCAL_CAPACITY, DSPARK_MAIN_IN], dtype=pl.BF16)
    draft_context_rows = pl.create_tensor([LOCAL_CAPACITY], dtype=pl.INT32)
    prefill_fwd(
        embedding_weight,
        engram_ids, engram_payload,
        engram_wkv, engram_wkv_scale, engram_weight,
        embedding_ids, initial_pre, identity_rows,
        hc_attn_fn, hc_attn_scale, hc_attn_base,
        attn_norm_weight, wq_a, wq_a_scale, q_norm_weight,
        wq_b, wq_b_scale,
        wkv, wkv_scale, kv_norm_weight, attn_sink,
        wo_a, wo_a_scale, wo_b, wo_b_scale,
        c2a_compressor_wkv, c2a_compressor_wgate, c1a_compressor_wkv,
        compressor_norm_weight,
        index_wk, index_norm_weight,
        index_wq_b, index_wq_b_scale, index_weights_proj,
        hc_ffn_fn, hc_ffn_scale, hc_ffn_base,
        ffn_norm_weight, gate_weight, correction_bias,
        routed_w1, routed_w1_scale,
        routed_w2, routed_w2_scale,
        routed_w3, routed_w3_scale,
        shared_w1, shared_w1_scale,
        shared_w2, shared_w2_scale,
        shared_w3, shared_w3_scale,
        counts, replay_rows,
        position_ids, freqs_cos, freqs_sin,
        window_slots, history_slots, main_slots, main_map, window_indices,
        c2a_compressed_slots, c1a_compressed_slots,
        token_to_req_indices, query_start_loc,
        c2a_index_block_table, c1a_index_block_table, state_block_table,
        window_cache, compressed_cache, index_cache, index_scales, state_cache,
        final_norm_weight, lm_head_weight, logit_rows,
        sampling_temperatures, sampling_top_ks, sampling_top_ps,
        sampling_seeds, sampling_positions,
        hidden_states, logits, sampled_ids,
        moe_workspace,
        attention_window, attention_arrived, replay_window, replay_arrived, head_cp_window, head_cp_arrived,
        head_hidden, head_hidden_done, head_logits, head_logits_done,
        rank, capture_draft=False, draft_count=pl.const(0, pl.INT32), draft_slots=draft_slots,
        draft_hidden=draft_hidden, draft_context_rows=draft_context_rows,
    )


@pl.jit.host
def l3_prefill_fwd(
    embedding_weight: pl.Array[RANKS, pl.Tensor[[VOCAB_DYN, D], pl.BF16]],
    engram_ids: pl.Tensor[[RANKS, 2 * CAPACITY * N_HASH_COLS, 1], pl.INT32],
    engram_payload: pld.DistributedTensor[[2 * ENGRAM_SHARD_ROWS, ENGRAM_ROW_BYTES], pl.UINT8],
    engram_wkv: pl.Array[RANKS, pl.Tensor[[2, ENGRAM_K, ENGRAM_WEIGHT_N], pl.FP8E4M3FN]],
    engram_wkv_scale: pl.Array[RANKS, pl.Tensor[[2 * (ENGRAM_K // 32), ENGRAM_WEIGHT_N], pl.FP8E8M0]],
    engram_weight: pl.Array[RANKS, pl.Tensor[[2, HC_MULT, D], pl.FP32]],
    embedding_ids: pl.Tensor[[RANKS, CAPACITY], pl.INT64],
    initial_pre: pl.Array[RANKS, pl.Tensor[[CAPACITY, HC_MULT], pl.FP32]],
    identity_rows: pl.Tensor[[RANKS, CAPACITY], pl.INT32],
    hc_attn_fn: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32]],
    hc_attn_scale: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * 3], pl.FP32]],
    hc_attn_base: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC], pl.FP32]],
    attn_norm_weight: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * D], pl.BF16]],
    wq_a: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE, D, Q_LORA], pl.FP8E4M3FN]],
    wq_a_scale: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), Q_LORA], pl.FP8E8M0]],
    q_norm_weight: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * Q_LORA], pl.BF16]],
    wq_b: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE, Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN]],
    wq_b_scale: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * (Q_LORA // MX_GROUP), LOCAL_H * HEAD_DIM], pl.FP8E8M0]],
    wkv: pl.Array[RANKS, pl.Tensor[[WKV_BANK_SIZE, D, HEAD_DIM], pl.FP8E4M3FN]],
    wkv_scale: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), HEAD_DIM], pl.FP8E8M0]],
    kv_norm_weight: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * HEAD_DIM], pl.BF16]],
    attn_sink: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_H], pl.FP32]],
    wo_a: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.FP8E4M3FN]],
    wo_a_scale: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], pl.INT16]],
    wo_b: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE, D, LOCAL_O_WIDTH], pl.FP8E4M3FN]],
    wo_b_scale: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * (LOCAL_O_WIDTH // 64), D], pl.INT16]],
    c2a_compressor_wkv: pl.Array[RANKS, pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16]],
    c2a_compressor_wgate: pl.Array[RANKS, pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16]],
    c1a_compressor_wkv: pl.Array[RANKS, pl.Tensor[[D, HEAD_DIM], pl.BF16]],
    compressor_norm_weight: pl.Array[RANKS, pl.Tensor[[KV_SOURCE_COUNT * HEAD_DIM], pl.BF16]],
    index_wk: pl.Array[RANKS, pl.Tensor[[INDEX_SOURCE_COUNT, HEAD_DIM, INDEX_DIM], pl.BF16]],
    index_norm_weight: pl.Array[RANKS, pl.Tensor[[INDEX_SOURCE_COUNT * INDEX_DIM], pl.BF16]],
    index_wq_b: pl.Array[RANKS, pl.Tensor[[INDEX_SOURCE_COUNT, Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN]],
    index_wq_b_scale: pl.Array[RANKS, pl.Tensor[[INDEX_SOURCE_COUNT * (Q_LORA // MX_GROUP), INDEX_H * INDEX_DIM], pl.FP8E8M0]],
    index_weights_proj: pl.Array[RANKS, pl.Tensor[[INDEX_SOURCE_COUNT, D, INDEX_H], pl.BF16]],
    hc_ffn_fn: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32]],
    hc_ffn_scale: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * 3], pl.FP32]],
    hc_ffn_base: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC], pl.FP32]],
    ffn_norm_weight: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * D], pl.BF16]],
    gate_weight: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, D], pl.BF16]],
    correction_bias: pl.Array[RANKS, pl.Tensor[[FWD_BIAS_SIZE], pl.FP32]],
    routed_w1: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_EXPERTS, MX_W1_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8]],
    routed_w1_scale: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * (LOCAL_EXPERTS * (D // MX_GROUP)), MOE_INTER], pl.FP8E8M0]],
    routed_w2: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_EXPERTS, MX_W2_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8]],
    routed_w2_scale: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * (LOCAL_EXPERTS * (MOE_INTER // MX_GROUP)), D], pl.FP8E8M0]],
    routed_w3: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_EXPERTS, MX_W3_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8]],
    routed_w3_scale: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * (LOCAL_EXPERTS * (D // MX_GROUP)), MOE_INTER], pl.FP8E8M0]],
    shared_w1: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN]],
    shared_w1_scale: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0]],
    shared_w2: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE, MOE_INTER, D], pl.FP8E4M3FN]],
    shared_w2_scale: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * (MOE_INTER // MX_GROUP), D], pl.FP8E8M0]],
    shared_w3: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN]],
    shared_w3_scale: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0]],
    counts: pl.Tensor[[RANKS, 2], pl.INT32],
    replay_rows: pl.Tensor[[RANKS, CAPACITY], pl.INT32],
    position_ids: pl.Tensor[[RANKS, 2, CAPACITY], pl.INT32],
    freqs_cos: pl.Array[RANKS, pl.Tensor[[2, ROPE_ROWS_DYN, 32], pl.FP32]],
    freqs_sin: pl.Array[RANKS, pl.Tensor[[2, ROPE_ROWS_DYN, 32], pl.FP32]],
    window_slots: pl.Tensor[[RANKS, 2, CAPACITY], pl.INT64],
    history_slots: pl.Tensor[[RANKS, 2, HIST_DYN], pl.INT32],
    main_slots: pl.Tensor[[RANKS, 2, 2, MAIN_DYN], pl.INT32],
    main_map: pl.Tensor[[RANKS, 2, 2, MAP_DYN], pl.INT32],
    window_indices: pl.Tensor[[RANKS, 2, CAPACITY, 128], pl.INT32],
    c2a_compressed_slots: pl.Tensor[[RANKS, CAPACITY], pl.INT64],
    c1a_compressed_slots: pl.Tensor[[RANKS, CAPACITY], pl.INT32],
    token_to_req_indices: pl.Tensor[[RANKS, 2, CAPACITY], pl.INT32],
    query_start_loc: pl.Tensor[[RANKS, 2, Q_START_DYN], pl.INT32],
    c2a_index_block_table: pl.Tensor[[RANKS, B_DYN, C2A_TABLE_DYN], pl.INT32],
    c1a_index_block_table: pl.Tensor[[RANKS, B_DYN, C1A_TABLE_DYN], pl.INT32],
    state_block_table: pl.Tensor[[RANKS, B_DYN, 1], pl.INT32],
    final_norm_weight: pl.Array[RANKS, pl.Tensor[[D], pl.BF16]],
    lm_head_weight: pl.Array[RANKS, pl.Tensor[[D, VOCAB // LM_HEAD_TP_SIZE], pl.BF16]],
    logit_rows: pl.Tensor[[RANKS, PREFILL_LOGIT_ROWS], pl.INT32],
    sampling_temperatures: pl.Array[RANKS, pl.Tensor[[B_DYN], pl.FP32]],
    sampling_top_ks: pl.Array[RANKS, pl.Tensor[[B_DYN], pl.INT32]],
    sampling_top_ps: pl.Array[RANKS, pl.Tensor[[B_DYN], pl.FP32]],
    sampling_seeds: pl.Array[RANKS, pl.Tensor[[B_DYN], pl.INT64]],
    sampling_positions: pl.Array[RANKS, pl.Tensor[[B_DYN], pl.INT32]],
    window_cache: pl.InOut[pl.Array[RANKS, pl.Tensor[[40, WINDOW_PAGES, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8]]],
    compressed_cache: pl.InOut[pl.Array[RANKS, pl.Tensor[[5, PAGES, 64, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]]],
    index_cache: pl.InOut[pl.Array[RANKS, pl.Tensor[[5, PAGES, 64, 1, 64], pl.UINT8]]],
    index_scales: pl.InOut[pl.Array[RANKS, pl.Tensor[[5, PAGES, 64, 1, 4], pl.FP8E8M0]]],
    state_cache: pl.InOut[pl.Array[RANKS, pl.Tensor[[3, STATE_BLOCKS_DYN, C.STATE_CAPACITY, STATE_WIDTH], pl.FP32]]],
    hidden_states: pl.Out[pl.Array[RANKS, pl.Tensor[[HIDDEN_ROWS_DYN, D], pl.BF16]]],
    logits: pl.Out[pl.Array[RANKS, pl.Tensor[[PREFILL_LOGIT_ROWS, VOCAB], pl.FP32]]],
    sampled_ids: pl.Out[pl.Tensor[[RANKS, B_DYN, 8], pl.INT32]],
):
    """Append a packed CED chunk. Each DP group owns its requests and caches across calls.

    Supply [1, 0, 0, 0] in initial_pre for each new embedding row.
    Pass encoder then decoder metadata with absolute positions and source-local cache slots.
    Both compressed families gather from the encoder's main_slots. Replay can omit requests.
    For full replay, use identical encoder and decoder counts and identity replay rows padded with -1.
    Supply base then compressed RoPE tables covering the retained history. Logit rows index decoder replay.
    Allocate at least PREFILL_LOGIT_ROWS rows per rank for hidden_states. Each active logit slot
    receives its normalized BF16 input at the same slot. Other rows are unspecified.
    Keep cache pages and request slots until completion. Restore or reset cache state before retrying.
    """
    state_block_table.bind_dynamic(1, B_DYN)
    c2a_index_block_table.bind_dynamic(1, B_DYN)
    c2a_index_block_table.bind_dynamic(2, C2A_TABLE_DYN)
    c1a_index_block_table.bind_dynamic(1, B_DYN)
    c1a_index_block_table.bind_dynamic(2, C1A_TABLE_DYN)
    query_start_loc.bind_dynamic(2, Q_START_DYN)
    moe_workspace_buffer = pld.alloc_window_buffer([MOE_WORKSPACE_BYTES], dtype=pl.UINT8)
    attention_window_buffer = pld.alloc_window_buffer([CAPACITY, D], dtype=pl.BF16)
    attention_arrived_buffer = pld.alloc_window_buffer([CP_SIZE, 1], dtype=pl.INT32)
    replay_buffer = pld.alloc_window_buffer([REPLAY_WINDOW_ROWS, REPLAY_WINDOW_WIDTH], dtype=pl.INT8)
    replay_arrived_buffer = pld.alloc_window_buffer([CP_SIZE, 1], dtype=pl.INT32)
    head_cp_buffer = pld.alloc_window_buffer([CP_SIZE + PREFILL_LOGIT_ROWS, D], dtype=pl.BF16)
    head_cp_arrived_buffer = pld.alloc_window_buffer([CP_SIZE, 1], dtype=pl.INT32)
    head_hidden_buffer = pld.alloc_window_buffer([LM_HEAD_TP_SIZE * PREFILL_LOGIT_ROWS, D], dtype=pl.BF16)
    head_hidden_done_buffer = pld.alloc_window_buffer([LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
    head_logits_buffer = pld.alloc_window_buffer([PREFILL_LOGIT_ROWS, VOCAB], dtype=pl.BF16)
    head_logits_done_buffer = pld.alloc_window_buffer([LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
    for rank in pl.range(pld.world_size()):
        moe_workspace = pld.window(moe_workspace_buffer, [MOE_WORKSPACE_BYTES], dtype=pl.UINT8)
        attention_window = pld.window(attention_window_buffer, [CAPACITY, D], dtype=pl.BF16)
        attention_arrived = pld.window(attention_arrived_buffer, [CP_SIZE, 1], dtype=pl.INT32)
        replay_window = pld.window(replay_buffer, [REPLAY_WINDOW_ROWS, REPLAY_WINDOW_WIDTH], dtype=pl.INT8)
        replay_arrived = pld.window(replay_arrived_buffer, [CP_SIZE, 1], dtype=pl.INT32)
        head_cp_window = pld.window(head_cp_buffer, [CP_SIZE + PREFILL_LOGIT_ROWS, D], dtype=pl.BF16)
        head_cp_arrived = pld.window(head_cp_arrived_buffer, [CP_SIZE, 1], dtype=pl.INT32)
        head_hidden = pld.window(head_hidden_buffer, [LM_HEAD_TP_SIZE * PREFILL_LOGIT_ROWS, D], dtype=pl.BF16)
        head_hidden_done = pld.window(head_hidden_done_buffer, [LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
        head_logits = pld.window(head_logits_buffer, [PREFILL_LOGIT_ROWS, VOCAB], dtype=pl.BF16)
        head_logits_done = pld.window(head_logits_done_buffer, [LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
        l2_prefill_fwd(
            embedding_weight[rank],
            engram_ids[rank], engram_payload,
            engram_wkv[rank], engram_wkv_scale[rank], engram_weight[rank],
            embedding_ids[rank], initial_pre[rank], identity_rows[rank],
            hc_attn_fn[rank], hc_attn_scale[rank], hc_attn_base[rank],
            attn_norm_weight[rank], wq_a[rank], wq_a_scale[rank], q_norm_weight[rank],
            wq_b[rank], wq_b_scale[rank],
            wkv[rank], wkv_scale[rank], kv_norm_weight[rank], attn_sink[rank],
            wo_a[rank], wo_a_scale[rank], wo_b[rank], wo_b_scale[rank],
            c2a_compressor_wkv[rank], c2a_compressor_wgate[rank], c1a_compressor_wkv[rank],
            compressor_norm_weight[rank],
            index_wk[rank], index_norm_weight[rank],
            index_wq_b[rank], index_wq_b_scale[rank], index_weights_proj[rank],
            hc_ffn_fn[rank], hc_ffn_scale[rank], hc_ffn_base[rank],
            ffn_norm_weight[rank], gate_weight[rank], correction_bias[rank],
            routed_w1[rank], routed_w1_scale[rank],
            routed_w2[rank], routed_w2_scale[rank],
            routed_w3[rank], routed_w3_scale[rank],
            shared_w1[rank], shared_w1_scale[rank],
            shared_w2[rank], shared_w2_scale[rank],
            shared_w3[rank], shared_w3_scale[rank],
            counts, replay_rows[rank],
            position_ids[rank], freqs_cos[rank], freqs_sin[rank],
            window_slots[rank], history_slots[rank], main_slots[rank], main_map[rank], window_indices[rank],
            c2a_compressed_slots[rank], c1a_compressed_slots[rank],
            token_to_req_indices[rank], query_start_loc[rank],
            c2a_index_block_table[rank], c1a_index_block_table[rank], state_block_table[rank],
            final_norm_weight[rank], lm_head_weight[rank], logit_rows[rank],
            sampling_temperatures[rank], sampling_top_ks[rank], sampling_top_ps[rank],
            sampling_seeds[rank], sampling_positions[rank],
            moe_workspace,
            attention_window, attention_arrived, replay_window, replay_arrived, head_cp_window, head_cp_arrived,
            head_hidden, head_hidden_done, head_logits, head_logits_done,
            window_cache[rank], compressed_cache[rank],
            index_cache[rank], index_scales[rank], state_cache[rank],
            hidden_states[rank], logits[rank], sampled_ids[rank],
            rank, device=rank,
        )


@pl.jit.inline(auto_scope=False)
def prefill_publish_draft_kv(
    draft_hidden: pl.Tensor, context_rows: pl.Tensor, count: pl.Scalar[pl.INT32],
    decoder_count: pl.Scalar[pl.INT32], draft_context_slots: pl.Tensor, cosine: pl.Tensor, sine: pl.Tensor,
    main_weight: pl.Tensor, main_scale: pl.Tensor, main_norm: pl.Tensor, wkv: pl.Tensor, wkv_scale: pl.Tensor,
    kv_norm: pl.Tensor, cache: pl.Tensor, window: pld.DistributedTensor, arrived: pld.DistributedTensor,
    group_base: pl.Scalar[pl.INT32], cp_rank: pl.Scalar[pl.INT32],
):
    """Build local Draft cache records and replicate valid Replay rows across the CP group."""
    compact_slots = pl.create_tensor([DSPARK_DRAFT_LAYERS, LOCAL_CAPACITY], dtype=pl.INT64)
    local_cos = pl.create_tensor([LOCAL_CAPACITY, ROPE_DIM // 2], dtype=pl.FP32)
    local_sin = pl.create_tensor([LOCAL_CAPACITY, ROPE_DIM // 2], dtype=pl.FP32)
    pages = (LOCAL_CAPACITY + BLOCK_SIZE - 1) // BLOCK_SIZE
    local_cache = cache
    if CP_SIZE > 1:
        local_cache = pl.create_tensor([DSPARK_DRAFT_LAYERS, pages, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], dtype=pl.UINT8)
    if count > 0:
        with pl.spmd(1, name_hint="prefill_draft_metadata"):
            worker = pl.tile.get_block_idx()
            pl.system.cacheinvalid()
            for row in pl.range(worker, count):
                g = pl.read(context_rows, [row])
                local_cos[row:row + 1, :] = cosine[g:g + 1, :]
                local_sin[row:row + 1, :] = sine[g:g + 1, :]
                for layer in pl.range(DSPARK_DRAFT_LAYERS):
                    slot = pl.read(draft_context_slots, [layer, g])
                    if CP_SIZE > 1 and slot >= 0:
                        slot = pl.cast(row, pl.INT64)
                    pl.write(compact_slots, [layer, row], slot)
        prefill_dspark_kv(
            draft_hidden, main_weight, main_scale, main_norm,
            count, compact_slots, local_cos, local_sin, wkv, wkv_scale, kv_norm, local_cache,
        )
    if CP_SIZE > 1:
        local_flat = pl.reshape(local_cache, [DSPARK_DRAFT_LAYERS * pages * BLOCK_SIZE, WINDOW_CACHE_BYTES])
        tasks = count * DSPARK_DRAFT_LAYERS
        workers = pl.max(1, pl.min(tasks, pl.system.available_aiv_count()))
        with pl.spmd(workers, name_hint="prefill_draft_publish") as sent:
            worker = pl.tile.get_block_idx()
            for task in pl.range(worker, tasks, workers):
                layer = task % DSPARK_DRAFT_LAYERS
                row = task // DSPARK_DRAFT_LAYERS
                g = pl.read(context_rows, [row])
                if pl.read(draft_context_slots, [layer, g]) >= 0:
                    src = layer * pages * BLOCK_SIZE + row
                    dst = layer * CAPACITY + g
                    record = pl.load(local_flat, [src, 0], [1, DRAFT_CACHE_STRIDE], valid_shape=[1, WINDOW_CACHE_BYTES])
                    for peer in pl.range(CP_SIZE):
                        pld.tile.remote_store(record, window, group_base + peer, [dst, 0])
        received = prefill_cp_ready(arrived, group_base, cp_rank, sent, CP_SIZE, epoch=1)
        cache_rows = pl.tensor.dim(cache, 1) * BLOCK_SIZE
        cache_flat = pl.reshape(cache, [DSPARK_DRAFT_LAYERS * cache_rows, WINDOW_CACHE_BYTES])
        with pl.spmd(DSPARK_DRAFT_LAYERS, name_hint="prefill_draft_receive", deps=[received]) as done:
            layer = pl.tile.get_block_idx()
            for replay_row in pl.range(decoder_count):
                slot = pl.read(draft_context_slots, [layer, replay_row])
                if slot >= 0:
                    source_record = layer * CAPACITY + replay_row
                    received_record = pld.tile.remote_load(window, group_base + cp_rank, [source_record, 0], [1, DRAFT_CACHE_STRIDE])
                    received_record = pl.set_validshape(received_record, 1, WINDOW_CACHE_BYTES)
                    cache_flat = pl.store(received_record, [layer * cache_rows + slot, 0], cache_flat)
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_draft_retire", deps=[done]):
            for peer in pl.range(CP_SIZE):
                pld.system.notify(arrived, group_base + cp_rank, [peer, 0], 0, op=pld.NotifyOp.Set)
    return cache


@pl.jit(auto_scope=False)
def l2_prefill_fwd_dspark(
    embedding_weight: pl.Tensor[[VOCAB_DYN, D], pl.BF16],
    engram_ids: pl.Tensor[[2 * CAPACITY * N_HASH_COLS, 1], pl.INT32],
    engram_payload: pld.DistributedTensor[[2 * ENGRAM_SHARD_ROWS, ENGRAM_ROW_BYTES], pl.UINT8],
    engram_wkv: pl.Tensor[[2, ENGRAM_K, ENGRAM_WEIGHT_N], pl.FP8E4M3FN],
    engram_wkv_scale: pl.Tensor[[2 * (ENGRAM_K // 32), ENGRAM_WEIGHT_N], pl.FP8E8M0],
    engram_weight: pl.Tensor[[2, HC_MULT, D], pl.FP32],
    embedding_ids: pl.Tensor[[CAPACITY], pl.INT64],
    initial_pre: pl.Tensor[[CAPACITY, HC_MULT], pl.FP32],
    identity_rows: pl.Tensor[[CAPACITY], pl.INT32],
    hc_attn_fn: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[WEIGHT_BANK_SIZE * 3], pl.FP32],
    hc_attn_base: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * D], pl.BF16],
    wq_a: pl.Tensor[[WEIGHT_BANK_SIZE, D, Q_LORA], pl.FP8E4M3FN],
    wq_a_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), Q_LORA], pl.FP8E8M0],
    q_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[WEIGHT_BANK_SIZE, Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN],
    wq_b_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (Q_LORA // MX_GROUP), LOCAL_H * HEAD_DIM], pl.FP8E8M0],
    wkv: pl.Tensor[[WKV_BANK_SIZE, D, HEAD_DIM], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), HEAD_DIM], pl.FP8E8M0],
    kv_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], pl.INT16],
    wo_b: pl.Tensor[[WEIGHT_BANK_SIZE, D, LOCAL_O_WIDTH], pl.FP8E4M3FN],
    wo_b_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (LOCAL_O_WIDTH // 64), D], pl.INT16],
    c2a_compressor_wkv: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.NZ],
    c2a_compressor_wgate: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.NZ],
    c1a_compressor_wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    compressor_norm_weight: pl.Tensor[[KV_SOURCE_COUNT * HEAD_DIM], pl.BF16],
    index_wk: pl.Tensor[[INDEX_SOURCE_COUNT, HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ],
    index_norm_weight: pl.Tensor[[INDEX_SOURCE_COUNT * INDEX_DIM], pl.BF16],
    index_wq_b: pl.Tensor[[INDEX_SOURCE_COUNT, Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN, pl.NZ],
    index_wq_b_scale: pl.Tensor[[INDEX_SOURCE_COUNT * (Q_LORA // MX_GROUP), INDEX_H * INDEX_DIM], pl.FP8E8M0],
    index_weights_proj: pl.Tensor[[INDEX_SOURCE_COUNT, D, INDEX_H], pl.BF16, pl.NZ],
    hc_ffn_fn: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[WEIGHT_BANK_SIZE * 3], pl.FP32],
    hc_ffn_base: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC], pl.FP32],
    ffn_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * D], pl.BF16],
    gate_weight: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, D], pl.BF16],
    correction_bias: pl.Tensor[[FWD_BIAS_SIZE], pl.FP32],
    routed_w1: pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_EXPERTS, MX_W1_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8],
    routed_w1_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (LOCAL_EXPERTS * (D // MX_GROUP)), MOE_INTER], pl.FP8E8M0],
    routed_w2: pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_EXPERTS, MX_W2_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8],
    routed_w2_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (LOCAL_EXPERTS * (MOE_INTER // MX_GROUP)), D], pl.FP8E8M0],
    routed_w3: pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_EXPERTS, MX_W3_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8],
    routed_w3_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (LOCAL_EXPERTS * (D // MX_GROUP)), MOE_INTER], pl.FP8E8M0],
    shared_w1: pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    shared_w1_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0],
    shared_w2: pl.Tensor[[WEIGHT_BANK_SIZE, MOE_INTER, D], pl.FP8E4M3FN],
    shared_w2_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (MOE_INTER // MX_GROUP), D], pl.FP8E8M0],
    shared_w3: pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    shared_w3_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0],
    counts: pl.Tensor[[RANKS, 2], pl.INT32],
    replay_rows: pl.Tensor[[CAPACITY], pl.INT32],
    position_ids: pl.Tensor[[2, CAPACITY], pl.INT32],
    freqs_cos: pl.Tensor[[2, ROPE_ROWS_DYN, 32], pl.FP32],
    freqs_sin: pl.Tensor[[2, ROPE_ROWS_DYN, 32], pl.FP32],
    window_slots: pl.Tensor[[2, CAPACITY], pl.INT64],
    history_slots: pl.Tensor[[2, HIST_DYN], pl.INT32],
    main_slots: pl.Tensor[[2, 2, MAIN_DYN], pl.INT32],
    main_map: pl.Tensor[[2, 2, MAP_DYN], pl.INT32],
    window_indices: pl.Tensor[[2, CAPACITY, 128], pl.INT32],
    c2a_compressed_slots: pl.Tensor[[CAPACITY], pl.INT64],
    c1a_compressed_slots: pl.Tensor[[CAPACITY], pl.INT32],
    token_to_req_indices: pl.Tensor[[2, CAPACITY], pl.INT32],
    query_start_loc: pl.Tensor[[2, Q_START_DYN], pl.INT32],
    c2a_index_block_table: pl.Tensor[[B_DYN, C2A_TABLE_DYN], pl.INT32],
    c1a_index_block_table: pl.Tensor[[B_DYN, C1A_TABLE_DYN], pl.INT32],
    state_block_table: pl.Tensor[[B_DYN, 1], pl.INT32],
    final_norm_weight: pl.Tensor[[D], pl.BF16],
    lm_head_weight: pl.Tensor[[D, VOCAB // LM_HEAD_TP_SIZE], pl.BF16, pl.NZ],
    logit_rows: pl.Tensor[[PREFILL_LOGIT_ROWS], pl.INT32],
    sampling_temperatures: pl.Tensor[[B_DYN], pl.FP32],
    sampling_top_ks: pl.Tensor[[B_DYN], pl.INT32],
    sampling_top_ps: pl.Tensor[[B_DYN], pl.FP32],
    sampling_seeds: pl.Tensor[[B_DYN], pl.INT64],
    sampling_positions: pl.Tensor[[B_DYN], pl.INT32],
    moe_workspace: pld.DistributedTensor,
    attention_window: pld.DistributedTensor[[CAPACITY, D], pl.BF16],
    attention_arrived: pld.DistributedTensor[[CP_SIZE, 1], pl.INT32],
    replay_window: pld.DistributedTensor[[REPLAY_WINDOW_ROWS, REPLAY_WINDOW_WIDTH], pl.INT8],
    replay_arrived: pld.DistributedTensor[[CP_SIZE, 1], pl.INT32],
    head_cp_window: pld.DistributedTensor[[CP_SIZE + PREFILL_LOGIT_ROWS, D], pl.BF16],
    head_cp_arrived: pld.DistributedTensor[[CP_SIZE, 1], pl.INT32],
    head_hidden: pld.DistributedTensor[[LM_HEAD_TP_SIZE * PREFILL_LOGIT_ROWS, D], pl.BF16],
    head_hidden_done: pld.DistributedTensor[[C.LM_HEAD_TP_SIZE, 1], pl.INT32],
    head_logits: pld.DistributedTensor[[PREFILL_LOGIT_ROWS, VOCAB], pl.BF16],
    head_logits_done: pld.DistributedTensor[[C.LM_HEAD_TP_SIZE, 1], pl.INT32],
    draft_main_proj_weight: pl.Tensor[[D, DSPARK_MAIN_IN], pl.FP8E4M3FN],
    draft_main_proj_scale: pl.Tensor[[DSPARK_MAIN_IN // MX_GROUP, D], pl.FP8E8M0],
    draft_main_norm_weight: pl.Tensor[[D], pl.BF16],
    draft_window: pld.DistributedTensor[[DRAFT_WINDOW_ROWS, DRAFT_CACHE_STRIDE], pl.UINT8],
    draft_arrived: pld.DistributedTensor[[CP_SIZE, 1], pl.INT32],
    draft_num_tokens: pl.Tensor[[1], pl.INT32],
    draft_context_slots: pl.Tensor[[DSPARK_DRAFT_LAYERS, CAPACITY], pl.INT64],
    draft_context_rope_cos: pl.Tensor[[CAPACITY, ROPE_DIM // 2], pl.FP32],
    draft_context_rope_sin: pl.Tensor[[CAPACITY, ROPE_DIM // 2], pl.FP32],
    draft_wkv: pl.Tensor[[DSPARK_DRAFT_LAYERS, D, HEAD_DIM], pl.FP8E4M3FN],
    draft_wkv_scale: pl.Tensor[[DSPARK_DRAFT_LAYERS, D // MX_GROUP, HEAD_DIM], pl.FP8E8M0],
    draft_kv_norm_weight: pl.Tensor[[DSPARK_DRAFT_LAYERS, HEAD_DIM], pl.BF16],
    window_cache: pl.InOut[pl.Tensor[[40, WINDOW_PAGES, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    compressed_cache: pl.InOut[pl.Tensor[[5, PAGES, 64, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]],
    index_cache: pl.InOut[pl.Tensor[[5, PAGES, 64, 1, 64], pl.UINT8]],
    index_scales: pl.InOut[pl.Tensor[[5, PAGES, 64, 1, 4], pl.FP8E8M0]],
    state_cache: pl.InOut[pl.Tensor[[3, STATE_BLOCKS_DYN, C.STATE_CAPACITY, STATE_WIDTH], pl.FP32]],
    draft_window_cache: pl.InOut[pl.Tensor[[DSPARK_DRAFT_LAYERS, ORI_BLOCKS_DYN, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    hidden_states: pl.Out[pl.Tensor[[HIDDEN_ROWS_DYN, D], pl.BF16]],
    logits: pl.Out[pl.Tensor[[PREFILL_LOGIT_ROWS, VOCAB], pl.FP32]],
    sampled_ids: pl.Out[pl.Tensor[[B_DYN, 8], pl.INT32]],
    rank: pl.Scalar[pl.INT32],
) -> None:
    draft_hidden = pl.create_tensor([LOCAL_CAPACITY, DSPARK_MAIN_IN], dtype=pl.BF16)
    draft_context_rows = pl.create_tensor([LOCAL_CAPACITY], dtype=pl.INT32)
    decoder_count = pl.read(counts, [rank, 1])
    cp_rank = rank % CP_SIZE
    draft_count = pl.min(pl.read(draft_num_tokens, [0]), local_active_rows(decoder_count, cp_rank))
    prefill_fwd(
        embedding_weight,
        engram_ids, engram_payload,
        engram_wkv, engram_wkv_scale, engram_weight,
        embedding_ids, initial_pre, identity_rows,
        hc_attn_fn, hc_attn_scale, hc_attn_base,
        attn_norm_weight, wq_a, wq_a_scale, q_norm_weight,
        wq_b, wq_b_scale,
        wkv, wkv_scale, kv_norm_weight, attn_sink,
        wo_a, wo_a_scale, wo_b, wo_b_scale,
        c2a_compressor_wkv, c2a_compressor_wgate, c1a_compressor_wkv,
        compressor_norm_weight,
        index_wk, index_norm_weight,
        index_wq_b, index_wq_b_scale, index_weights_proj,
        hc_ffn_fn, hc_ffn_scale, hc_ffn_base,
        ffn_norm_weight, gate_weight, correction_bias,
        routed_w1, routed_w1_scale,
        routed_w2, routed_w2_scale,
        routed_w3, routed_w3_scale,
        shared_w1, shared_w1_scale,
        shared_w2, shared_w2_scale,
        shared_w3, shared_w3_scale,
        counts, replay_rows,
        position_ids, freqs_cos, freqs_sin,
        window_slots, history_slots, main_slots, main_map, window_indices,
        c2a_compressed_slots, c1a_compressed_slots,
        token_to_req_indices, query_start_loc,
        c2a_index_block_table, c1a_index_block_table, state_block_table,
        window_cache, compressed_cache, index_cache, index_scales, state_cache,
        final_norm_weight, lm_head_weight, logit_rows,
        sampling_temperatures, sampling_top_ks, sampling_top_ps,
        sampling_seeds, sampling_positions,
        hidden_states, logits, sampled_ids,
        moe_workspace,
        attention_window, attention_arrived, replay_window, replay_arrived, head_cp_window, head_cp_arrived,
        head_hidden, head_hidden_done, head_logits, head_logits_done,
        rank, capture_draft=True, draft_count=draft_count, draft_slots=draft_context_slots,
        draft_hidden=draft_hidden, draft_context_rows=draft_context_rows,
    )
    group_base = rank // CP_SIZE * CP_SIZE
    prefill_publish_draft_kv(
        draft_hidden, draft_context_rows, draft_count, decoder_count, draft_context_slots,
        draft_context_rope_cos, draft_context_rope_sin, draft_main_proj_weight, draft_main_proj_scale,
        draft_main_norm_weight, draft_wkv, draft_wkv_scale, draft_kv_norm_weight, draft_window_cache,
        draft_window, draft_arrived, group_base, cp_rank,
    )


@pl.jit.host
def l3_prefill_fwd_dspark(
    embedding_weight: pl.Array[RANKS, pl.Tensor[[VOCAB_DYN, D], pl.BF16]],
    engram_ids: pl.Tensor[[RANKS, 2 * CAPACITY * N_HASH_COLS, 1], pl.INT32],
    engram_payload: pld.DistributedTensor[[2 * ENGRAM_SHARD_ROWS, ENGRAM_ROW_BYTES], pl.UINT8],
    engram_wkv: pl.Array[RANKS, pl.Tensor[[2, ENGRAM_K, ENGRAM_WEIGHT_N], pl.FP8E4M3FN]],
    engram_wkv_scale: pl.Array[RANKS, pl.Tensor[[2 * (ENGRAM_K // 32), ENGRAM_WEIGHT_N], pl.FP8E8M0]],
    engram_weight: pl.Array[RANKS, pl.Tensor[[2, HC_MULT, D], pl.FP32]],
    embedding_ids: pl.Tensor[[RANKS, CAPACITY], pl.INT64],
    initial_pre: pl.Array[RANKS, pl.Tensor[[CAPACITY, HC_MULT], pl.FP32]],
    identity_rows: pl.Tensor[[RANKS, CAPACITY], pl.INT32],
    hc_attn_fn: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32]],
    hc_attn_scale: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * 3], pl.FP32]],
    hc_attn_base: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC], pl.FP32]],
    attn_norm_weight: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * D], pl.BF16]],
    wq_a: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE, D, Q_LORA], pl.FP8E4M3FN]],
    wq_a_scale: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), Q_LORA], pl.FP8E8M0]],
    q_norm_weight: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * Q_LORA], pl.BF16]],
    wq_b: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE, Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN]],
    wq_b_scale: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * (Q_LORA // MX_GROUP), LOCAL_H * HEAD_DIM], pl.FP8E8M0]],
    wkv: pl.Array[RANKS, pl.Tensor[[WKV_BANK_SIZE, D, HEAD_DIM], pl.FP8E4M3FN]],
    wkv_scale: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), HEAD_DIM], pl.FP8E8M0]],
    kv_norm_weight: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * HEAD_DIM], pl.BF16]],
    attn_sink: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_H], pl.FP32]],
    wo_a: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.FP8E4M3FN]],
    wo_a_scale: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], pl.INT16]],
    wo_b: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE, D, LOCAL_O_WIDTH], pl.FP8E4M3FN]],
    wo_b_scale: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * (LOCAL_O_WIDTH // 64), D], pl.INT16]],
    c2a_compressor_wkv: pl.Array[RANKS, pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16]],
    c2a_compressor_wgate: pl.Array[RANKS, pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16]],
    c1a_compressor_wkv: pl.Array[RANKS, pl.Tensor[[D, HEAD_DIM], pl.BF16]],
    compressor_norm_weight: pl.Array[RANKS, pl.Tensor[[KV_SOURCE_COUNT * HEAD_DIM], pl.BF16]],
    index_wk: pl.Array[RANKS, pl.Tensor[[INDEX_SOURCE_COUNT, HEAD_DIM, INDEX_DIM], pl.BF16]],
    index_norm_weight: pl.Array[RANKS, pl.Tensor[[INDEX_SOURCE_COUNT * INDEX_DIM], pl.BF16]],
    index_wq_b: pl.Array[RANKS, pl.Tensor[[INDEX_SOURCE_COUNT, Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN]],
    index_wq_b_scale: pl.Array[RANKS, pl.Tensor[[INDEX_SOURCE_COUNT * (Q_LORA // MX_GROUP), INDEX_H * INDEX_DIM], pl.FP8E8M0]],
    index_weights_proj: pl.Array[RANKS, pl.Tensor[[INDEX_SOURCE_COUNT, D, INDEX_H], pl.BF16]],
    hc_ffn_fn: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32]],
    hc_ffn_scale: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * 3], pl.FP32]],
    hc_ffn_base: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC], pl.FP32]],
    ffn_norm_weight: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * D], pl.BF16]],
    gate_weight: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, D], pl.BF16]],
    correction_bias: pl.Array[RANKS, pl.Tensor[[FWD_BIAS_SIZE], pl.FP32]],
    routed_w1: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_EXPERTS, MX_W1_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8]],
    routed_w1_scale: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * (LOCAL_EXPERTS * (D // MX_GROUP)), MOE_INTER], pl.FP8E8M0]],
    routed_w2: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_EXPERTS, MX_W2_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8]],
    routed_w2_scale: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * (LOCAL_EXPERTS * (MOE_INTER // MX_GROUP)), D], pl.FP8E8M0]],
    routed_w3: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_EXPERTS, MX_W3_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8]],
    routed_w3_scale: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * (LOCAL_EXPERTS * (D // MX_GROUP)), MOE_INTER], pl.FP8E8M0]],
    shared_w1: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN]],
    shared_w1_scale: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0]],
    shared_w2: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE, MOE_INTER, D], pl.FP8E4M3FN]],
    shared_w2_scale: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * (MOE_INTER // MX_GROUP), D], pl.FP8E8M0]],
    shared_w3: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN]],
    shared_w3_scale: pl.Array[RANKS, pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0]],
    counts: pl.Tensor[[RANKS, 2], pl.INT32],
    replay_rows: pl.Tensor[[RANKS, CAPACITY], pl.INT32],
    position_ids: pl.Tensor[[RANKS, 2, CAPACITY], pl.INT32],
    freqs_cos: pl.Array[RANKS, pl.Tensor[[2, ROPE_ROWS_DYN, 32], pl.FP32]],
    freqs_sin: pl.Array[RANKS, pl.Tensor[[2, ROPE_ROWS_DYN, 32], pl.FP32]],
    window_slots: pl.Tensor[[RANKS, 2, CAPACITY], pl.INT64],
    history_slots: pl.Tensor[[RANKS, 2, HIST_DYN], pl.INT32],
    main_slots: pl.Tensor[[RANKS, 2, 2, MAIN_DYN], pl.INT32],
    main_map: pl.Tensor[[RANKS, 2, 2, MAP_DYN], pl.INT32],
    window_indices: pl.Tensor[[RANKS, 2, CAPACITY, 128], pl.INT32],
    c2a_compressed_slots: pl.Tensor[[RANKS, CAPACITY], pl.INT64],
    c1a_compressed_slots: pl.Tensor[[RANKS, CAPACITY], pl.INT32],
    token_to_req_indices: pl.Tensor[[RANKS, 2, CAPACITY], pl.INT32],
    query_start_loc: pl.Tensor[[RANKS, 2, Q_START_DYN], pl.INT32],
    c2a_index_block_table: pl.Tensor[[RANKS, B_DYN, C2A_TABLE_DYN], pl.INT32],
    c1a_index_block_table: pl.Tensor[[RANKS, B_DYN, C1A_TABLE_DYN], pl.INT32],
    state_block_table: pl.Tensor[[RANKS, B_DYN, 1], pl.INT32],
    final_norm_weight: pl.Array[RANKS, pl.Tensor[[D], pl.BF16]],
    lm_head_weight: pl.Array[RANKS, pl.Tensor[[D, VOCAB // LM_HEAD_TP_SIZE], pl.BF16]],
    logit_rows: pl.Tensor[[RANKS, PREFILL_LOGIT_ROWS], pl.INT32],
    sampling_temperatures: pl.Array[RANKS, pl.Tensor[[B_DYN], pl.FP32]],
    sampling_top_ks: pl.Array[RANKS, pl.Tensor[[B_DYN], pl.INT32]],
    sampling_top_ps: pl.Array[RANKS, pl.Tensor[[B_DYN], pl.FP32]],
    sampling_seeds: pl.Array[RANKS, pl.Tensor[[B_DYN], pl.INT64]],
    sampling_positions: pl.Array[RANKS, pl.Tensor[[B_DYN], pl.INT32]],
    draft_main_proj_weight: pl.Array[RANKS, pl.Tensor[[D, DSPARK_MAIN_IN], pl.FP8E4M3FN]],
    draft_main_proj_scale: pl.Array[RANKS, pl.Tensor[[DSPARK_MAIN_IN // MX_GROUP, D], pl.FP8E8M0]],
    draft_main_norm_weight: pl.Array[RANKS, pl.Tensor[[D], pl.BF16]],
    draft_num_tokens: pl.Tensor[[RANKS, 1], pl.INT32],
    draft_context_slots: pl.Tensor[[RANKS, DSPARK_DRAFT_LAYERS, CAPACITY], pl.INT64],
    draft_context_rope_cos: pl.Tensor[[RANKS, CAPACITY, ROPE_DIM // 2], pl.FP32],
    draft_context_rope_sin: pl.Tensor[[RANKS, CAPACITY, ROPE_DIM // 2], pl.FP32],
    draft_wkv: pl.Array[RANKS, pl.Tensor[[DSPARK_DRAFT_LAYERS, D, HEAD_DIM], pl.FP8E4M3FN]],
    draft_wkv_scale: pl.Array[RANKS, pl.Tensor[[DSPARK_DRAFT_LAYERS, D // MX_GROUP, HEAD_DIM], pl.FP8E8M0]],
    draft_kv_norm_weight: pl.Array[RANKS, pl.Tensor[[DSPARK_DRAFT_LAYERS, HEAD_DIM], pl.BF16]],
    window_cache: pl.InOut[pl.Array[RANKS, pl.Tensor[[40, WINDOW_PAGES, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8]]],
    compressed_cache: pl.InOut[pl.Array[RANKS, pl.Tensor[[5, PAGES, 64, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]]],
    index_cache: pl.InOut[pl.Array[RANKS, pl.Tensor[[5, PAGES, 64, 1, 64], pl.UINT8]]],
    index_scales: pl.InOut[pl.Array[RANKS, pl.Tensor[[5, PAGES, 64, 1, 4], pl.FP8E8M0]]],
    state_cache: pl.InOut[pl.Array[RANKS, pl.Tensor[[3, STATE_BLOCKS_DYN, C.STATE_CAPACITY, STATE_WIDTH], pl.FP32]]],
    draft_window_cache: pl.InOut[pl.Array[RANKS, pl.Tensor[[DSPARK_DRAFT_LAYERS, ORI_BLOCKS_DYN, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]]],
    hidden_states: pl.Out[pl.Array[RANKS, pl.Tensor[[HIDDEN_ROWS_DYN, D], pl.BF16]]],
    logits: pl.Out[pl.Array[RANKS, pl.Tensor[[PREFILL_LOGIT_ROWS, VOCAB], pl.FP32]]],
    sampled_ids: pl.Out[pl.Tensor[[RANKS, B_DYN, 8], pl.INT32]],
):
    """Append a packed CED chunk. Each DP group owns its requests and caches across calls.

    Supply [1, 0, 0, 0] in initial_pre for each new embedding row.
    Pass encoder then decoder metadata with absolute positions and source-local cache slots.
    Both compressed families gather from the encoder's main_slots. Replay can omit requests.
    For full replay, use identical encoder and decoder counts and identity replay rows padded with -1.
    Supply base then compressed RoPE tables covering the retained history. Logit rows index decoder replay.
    Allocate at least PREFILL_LOGIT_ROWS rows per rank for hidden_states. Each active logit slot
    receives its normalized BF16 input at the same slot. Other rows are unspecified.
    Provide DSpark context slots and RoPE rows aligned to the decoder replay.
    Supply each rank's draft_num_tokens count from its Replay rows with any valid draft slot. CP peers
    share draft weights, RoPE and valid slot masks, and may use different physical slots.
    Keep cache pages and request slots until completion. Restore or reset cache state before retrying.
    """
    state_block_table.bind_dynamic(1, B_DYN)
    c2a_index_block_table.bind_dynamic(1, B_DYN)
    c2a_index_block_table.bind_dynamic(2, C2A_TABLE_DYN)
    c1a_index_block_table.bind_dynamic(1, B_DYN)
    c1a_index_block_table.bind_dynamic(2, C1A_TABLE_DYN)
    query_start_loc.bind_dynamic(2, Q_START_DYN)
    moe_workspace_buffer = pld.alloc_window_buffer([MOE_WORKSPACE_BYTES], dtype=pl.UINT8)
    attention_window_buffer = pld.alloc_window_buffer([CAPACITY, D], dtype=pl.BF16)
    attention_arrived_buffer = pld.alloc_window_buffer([CP_SIZE, 1], dtype=pl.INT32)
    replay_buffer = pld.alloc_window_buffer([REPLAY_WINDOW_ROWS, REPLAY_WINDOW_WIDTH], dtype=pl.INT8)
    replay_arrived_buffer = pld.alloc_window_buffer([CP_SIZE, 1], dtype=pl.INT32)
    head_cp_buffer = pld.alloc_window_buffer([CP_SIZE + PREFILL_LOGIT_ROWS, D], dtype=pl.BF16)
    head_cp_arrived_buffer = pld.alloc_window_buffer([CP_SIZE, 1], dtype=pl.INT32)
    head_hidden_buffer = pld.alloc_window_buffer([LM_HEAD_TP_SIZE * PREFILL_LOGIT_ROWS, D], dtype=pl.BF16)
    head_hidden_done_buffer = pld.alloc_window_buffer([LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
    head_logits_buffer = pld.alloc_window_buffer([PREFILL_LOGIT_ROWS, VOCAB], dtype=pl.BF16)
    head_logits_done_buffer = pld.alloc_window_buffer([LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
    draft_buffer = pld.alloc_window_buffer([DRAFT_WINDOW_ROWS, DRAFT_CACHE_STRIDE], dtype=pl.UINT8)
    draft_arrived_buffer = pld.alloc_window_buffer([CP_SIZE, 1], dtype=pl.INT32)
    for rank in pl.range(pld.world_size()):
        moe_workspace = pld.window(moe_workspace_buffer, [MOE_WORKSPACE_BYTES], dtype=pl.UINT8)
        attention_window = pld.window(attention_window_buffer, [CAPACITY, D], dtype=pl.BF16)
        attention_arrived = pld.window(attention_arrived_buffer, [CP_SIZE, 1], dtype=pl.INT32)
        replay_window = pld.window(replay_buffer, [REPLAY_WINDOW_ROWS, REPLAY_WINDOW_WIDTH], dtype=pl.INT8)
        replay_arrived = pld.window(replay_arrived_buffer, [CP_SIZE, 1], dtype=pl.INT32)
        head_cp_window = pld.window(head_cp_buffer, [CP_SIZE + PREFILL_LOGIT_ROWS, D], dtype=pl.BF16)
        head_cp_arrived = pld.window(head_cp_arrived_buffer, [CP_SIZE, 1], dtype=pl.INT32)
        head_hidden = pld.window(head_hidden_buffer, [LM_HEAD_TP_SIZE * PREFILL_LOGIT_ROWS, D], dtype=pl.BF16)
        head_hidden_done = pld.window(head_hidden_done_buffer, [LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
        head_logits = pld.window(head_logits_buffer, [PREFILL_LOGIT_ROWS, VOCAB], dtype=pl.BF16)
        head_logits_done = pld.window(head_logits_done_buffer, [LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
        draft_window = pld.window(draft_buffer, [DRAFT_WINDOW_ROWS, DRAFT_CACHE_STRIDE], dtype=pl.UINT8)
        draft_arrived = pld.window(draft_arrived_buffer, [CP_SIZE, 1], dtype=pl.INT32)
        l2_prefill_fwd_dspark(
            embedding_weight[rank],
            engram_ids[rank], engram_payload,
            engram_wkv[rank], engram_wkv_scale[rank], engram_weight[rank],
            embedding_ids[rank], initial_pre[rank], identity_rows[rank],
            hc_attn_fn[rank], hc_attn_scale[rank], hc_attn_base[rank],
            attn_norm_weight[rank], wq_a[rank], wq_a_scale[rank], q_norm_weight[rank],
            wq_b[rank], wq_b_scale[rank],
            wkv[rank], wkv_scale[rank], kv_norm_weight[rank], attn_sink[rank],
            wo_a[rank], wo_a_scale[rank], wo_b[rank], wo_b_scale[rank],
            c2a_compressor_wkv[rank], c2a_compressor_wgate[rank], c1a_compressor_wkv[rank],
            compressor_norm_weight[rank],
            index_wk[rank], index_norm_weight[rank],
            index_wq_b[rank], index_wq_b_scale[rank], index_weights_proj[rank],
            hc_ffn_fn[rank], hc_ffn_scale[rank], hc_ffn_base[rank],
            ffn_norm_weight[rank], gate_weight[rank], correction_bias[rank],
            routed_w1[rank], routed_w1_scale[rank],
            routed_w2[rank], routed_w2_scale[rank],
            routed_w3[rank], routed_w3_scale[rank],
            shared_w1[rank], shared_w1_scale[rank],
            shared_w2[rank], shared_w2_scale[rank],
            shared_w3[rank], shared_w3_scale[rank],
            counts, replay_rows[rank],
            position_ids[rank], freqs_cos[rank], freqs_sin[rank],
            window_slots[rank], history_slots[rank], main_slots[rank], main_map[rank], window_indices[rank],
            c2a_compressed_slots[rank], c1a_compressed_slots[rank],
            token_to_req_indices[rank], query_start_loc[rank],
            c2a_index_block_table[rank], c1a_index_block_table[rank], state_block_table[rank],
            final_norm_weight[rank], lm_head_weight[rank], logit_rows[rank],
            sampling_temperatures[rank], sampling_top_ks[rank], sampling_top_ps[rank],
            sampling_seeds[rank], sampling_positions[rank],
            moe_workspace,
            attention_window, attention_arrived, replay_window, replay_arrived, head_cp_window, head_cp_arrived,
            head_hidden, head_hidden_done, head_logits, head_logits_done,
            draft_main_proj_weight[rank], draft_main_proj_scale[rank], draft_main_norm_weight[rank],
            draft_window, draft_arrived, draft_num_tokens[rank], draft_context_slots[rank], draft_context_rope_cos[rank],
            draft_context_rope_sin[rank], draft_wkv[rank], draft_wkv_scale[rank],
            draft_kv_norm_weight[rank],
            window_cache[rank], compressed_cache[rank],
            index_cache[rank], index_scales[rank], state_cache[rank],
            draft_window_cache[rank],
            hidden_states[rank], logits[rank], sampled_ids[rank],
            rank, device=rank,
        )


_ENGRAM_WINDOWS = ("engram_payload",)
PREFILL_TENSORS = tuple(name for name in l3_prefill_fwd.param_names if name not in _ENGRAM_WINDOWS)
DSPARK_PREFILL_TENSORS = tuple(name for name in l3_prefill_fwd_dspark.param_names if name not in _ENGRAM_WINDOWS)


def forward_weight_layouts(local_experts: int, *, layers: int, wkv_layers: int | None = None):
    """Return full attention weights and rank-local expert layouts."""
    d = M.hidden_size
    inter = M.moe_intermediate_size
    local_h = M.num_attention_heads
    local_groups = M.o_groups
    o_width = local_groups * M.o_lora_rank
    o_group_in = M.num_attention_heads * M.head_dim // M.o_groups
    experts = C.EP_SIZE * local_experts
    packed_rows = d * inter // 256
    kv_sources = len(M.kv_source_layer_ids)
    index_sources = len(M.index_source_layer_ids)
    index_width = M.index_n_heads * M.index_head_dim
    c2a_sources = sum(M.compress_ratios[source] == 2 for source in M.kv_source_layer_ids)
    return {
        "engram_wkv": ((2, ENGRAM_K, ENGRAM_WEIGHT_N), torch.float8_e4m3fn),
        "engram_wkv_scale": ((2 * (ENGRAM_K // 32), ENGRAM_WEIGHT_N), torch.float8_e8m0fnu),
        "engram_weight": ((2, M.hc_mult, d), torch.float32),
        "hc_attn_fn": ((layers * M.mix_hc, M.hc_dim), torch.float32),
        "hc_attn_scale": ((layers * 3,), torch.float32),
        "hc_attn_base": ((layers * M.mix_hc,), torch.float32),
        "attn_norm_weight": ((layers * d,), torch.bfloat16),
        "wq_a": ((layers, d, M.q_lora_rank), torch.float8_e4m3fn),
        "wq_a_scale": ((layers * (d // 32), M.q_lora_rank), torch.float8_e8m0fnu),
        "q_norm_weight": ((layers * M.q_lora_rank,), torch.bfloat16),
        "wq_b": ((layers, M.q_lora_rank, local_h * M.head_dim), torch.float8_e4m3fn),
        "wq_b_scale": ((layers * (M.q_lora_rank // 32), local_h * M.head_dim), torch.float8_e8m0fnu),
        "wkv": ((layers if wkv_layers is None else wkv_layers, d, M.head_dim), torch.float8_e4m3fn),
        "wkv_scale": ((layers * (d // 32), M.head_dim), torch.float8_e8m0fnu),
        "kv_norm_weight": ((layers * M.head_dim,), torch.bfloat16),
        "attn_sink": ((layers * local_h,), torch.float32),
        "wo_a": ((layers * local_groups, M.o_lora_rank, o_group_in), torch.float8_e4m3fn),
        "wo_a_scale": ((layers * local_groups, o_group_in // 64, M.o_lora_rank), torch.int16),
        "wo_b": ((layers, d, o_width), torch.float8_e4m3fn),
        "wo_b_scale": ((layers * (o_width // 64), d), torch.int16),
        "c2a_compressor_wkv": ((c2a_sources, d, M.head_dim), torch.bfloat16),
        "c2a_compressor_wgate": ((c2a_sources, d, M.head_dim), torch.bfloat16),
        "c1a_compressor_wkv": ((d, M.head_dim), torch.bfloat16),
        "compressor_norm_weight": ((kv_sources * M.head_dim,), torch.bfloat16),
        "index_wk": ((index_sources, M.head_dim, M.index_head_dim), torch.bfloat16),
        "index_norm_weight": ((index_sources * M.index_head_dim,), torch.bfloat16),
        "index_wq_b": ((index_sources, M.q_lora_rank, index_width), torch.float8_e4m3fn),
        "index_wq_b_scale": ((index_sources * (M.q_lora_rank // 32), index_width), torch.float8_e8m0fnu),
        "index_weights_proj": ((index_sources, d, M.index_n_heads), torch.bfloat16),
        "hc_ffn_fn": ((layers * M.mix_hc, M.hc_dim), torch.float32),
        "hc_ffn_scale": ((layers * 3,), torch.float32),
        "hc_ffn_base": ((layers * M.mix_hc,), torch.float32),
        "ffn_norm_weight": ((layers * d,), torch.bfloat16),
        "gate_weight": ((layers * experts, d), torch.bfloat16),
        "correction_bias": ((layers * experts,), torch.float32),
        "routed_w1": ((layers * local_experts, packed_rows, 128), torch.uint8),
        "routed_w1_scale": ((layers * (local_experts * (d // 32)), inter), torch.float8_e8m0fnu),
        "routed_w2": ((layers * local_experts, packed_rows, 128), torch.uint8),
        "routed_w2_scale": ((layers * (local_experts * (inter // 32)), d), torch.float8_e8m0fnu),
        "routed_w3": ((layers * local_experts, packed_rows, 128), torch.uint8),
        "routed_w3_scale": ((layers * (local_experts * (d // 32)), inter), torch.float8_e8m0fnu),
        "shared_w1": ((layers, d, inter), torch.float8_e4m3fn),
        "shared_w1_scale": ((layers * (d // 32), inter), torch.float8_e8m0fnu),
        "shared_w2": ((layers, inter, d), torch.float8_e4m3fn),
        "shared_w2_scale": ((layers * (inter // 32), d), torch.float8_e8m0fnu),
        "shared_w3": ((layers, d, inter), torch.float8_e4m3fn),
        "shared_w3_scale": ((layers * (d // 32), inter), torch.float8_e8m0fnu),
        "final_norm_weight": ((d,), torch.bfloat16),
        "lm_head_weight": ((d, M.vocab_size // LM_HEAD_TP_SIZE), torch.bfloat16),
    }


def prepare_prefill_inputs(
    embedding_weight: torch.Tensor,
    embedding_ids: torch.Tensor,
    capacity: int,
    *,
    start_pos: int | Sequence[int] = 0,
    query_lens: Sequence[int] | None = None,
    request_capacity: int | None = None,
    max_seq_len: int | None = None,
    cache_state: Mapping[str, torch.Tensor] | None = None,
    window_block_table: torch.Tensor | None = None,
    swa_valid_start: int | Sequence[int] = 0,
) -> dict[str, torch.Tensor]:
    """Pack a DP group. swa_valid_start is the first readable absolute SWA position per request.

    A positive bound masks stale SWA state only; continuation still needs its compressed KV
    and compressor state. Keep the bound when submitting later chunks of the same replay.
    """
    if embedding_weight.ndim != 2 or embedding_weight.shape[1] != M.hidden_size:
        raise ValueError("embedding_weight must have shape [vocab_size, hidden_size]")
    if embedding_ids.ndim != 1:
        raise ValueError("embedding_ids must be a 1-D token ID tensor")
    if embedding_ids.numel() and (
        int(embedding_ids.min()) < 0 or int(embedding_ids.max()) >= embedding_weight.shape[0]
    ):
        raise ValueError("embedding_ids must index rows of embedding_weight")
    if not isinstance(capacity, Integral) or isinstance(capacity, bool) or capacity < 16 or capacity % 16:
        raise ValueError("prefill capacity must be an integer multiple of 16")
    count = embedding_ids.shape[0]
    if not 0 <= count <= capacity <= C.PREFILL_MAX_TOKENS:
        raise ValueError("current rows must fit the configured prefill capacity")
    lengths = [count] if query_lens is None else list(query_lens)
    if not lengths or any(isinstance(n, bool) or not isinstance(n, Integral) or n < 0 for n in lengths):
        raise ValueError("query_lens must contain nonnegative integer lengths")
    if sum(lengths) != count:
        raise ValueError("query_lens must partition the embedding rows")
    batch = len(lengths)
    request_capacity = batch if request_capacity is None else request_capacity
    integer_capacity = not isinstance(request_capacity, bool) and isinstance(request_capacity, Integral)
    if not integer_capacity or not batch <= request_capacity <= PREFILL_REQUEST_CAPACITY:
        raise ValueError("request_capacity must cover the batch and fit the configured request slots")
    if CP_SIZE > 1 and request_capacity != 1:
        raise ValueError("CP > 1 requires one prefill request per DP group")
    starts = [start_pos] * batch if isinstance(start_pos, Integral) else list(start_pos)
    if len(starts) != batch or any(isinstance(p, bool) or not isinstance(p, Integral) or p < 0 for p in starts):
        raise ValueError("start_pos must provide one nonnegative integer per request")
    valid_starts = [swa_valid_start] * batch if isinstance(swa_valid_start, Integral) else list(swa_valid_start)
    if len(valid_starts) != batch or any(
        isinstance(v, bool) or not isinstance(v, Integral) or not 0 <= v <= start
        for v, start in zip(valid_starts, starts)
    ):
        raise ValueError("swa_valid_start must be between zero and start_pos for each request")
    max_seq_len = capacity if max_seq_len is None else max_seq_len
    if isinstance(max_seq_len, bool) or not isinstance(max_seq_len, Integral):
        raise ValueError("max_seq_len must be a positive integer")
    valid_seq_limit = 1 <= max_seq_len <= M.max_position_embeddings
    if not valid_seq_limit or any(p + n > max_seq_len for p, n in zip(starts, lengths)):
        raise ValueError("a request exceeds the retained history capacity")
    if any(p and n for p, n in zip(starts, lengths)) and cache_state is None:
        raise ValueError("continuation requires the preceding call's retained cache state")

    data_pages = (max_seq_len + C.BLOCK_SIZE - 1) // C.BLOCK_SIZE
    pages = request_capacity * data_pages + 1
    page_ids = torch.arange(request_capacity * data_pages, dtype=torch.int32)
    table = page_ids.reshape(request_capacity, data_pages)
    table[batch:] = -1
    c2a_pages = data_pages
    c2a_page_ids = torch.arange(request_capacity * c2a_pages, dtype=torch.int32)
    c2a_table = c2a_page_ids.reshape(request_capacity, c2a_pages)
    c2a_table[batch:] = -1
    compressed_tables = {
        source: c2a_table if M.compress_ratios[source] == 2 else table for source in M.kv_source_layer_ids
    }
    state_table = torch.arange(request_capacity, dtype=torch.int32).reshape(request_capacity, 1)
    state_table[batch:] = -1
    state_tables = {source: state_table for source in M.kv_source_layer_ids if M.compress_ratios[source] == 2}
    query_starts = torch.full((request_capacity + 1,), count, dtype=torch.int32)
    query_starts[0] = 0
    query_starts[1:batch + 1] = torch.tensor(lengths, dtype=torch.int32).cumsum(0)
    request_ids = torch.repeat_interleave(torch.arange(batch, dtype=torch.int32), torch.tensor(lengths))
    positions = torch.cat([torch.arange(p, p + n, dtype=torch.int32) for p, n in zip(starts, lengths)])
    # The serving runtime owns physical SWA pages. Its rolling table can be independent of main KV.
    swa_table = table if window_block_table is None else window_block_table
    if (swa_table.ndim != 2 or swa_table.shape[0] != request_capacity or swa_table.shape[1] < 1
            or swa_table.dtype not in (torch.int32, torch.int64) or swa_table.device.type != "cpu"):
        raise ValueError("window_block_table must be a CPU integer page table for the request capacity")
    window_slots, window_indices, _ = window_metadata(
        positions, request_ids, swa_table, rolling=window_block_table is not None,
        swa_valid_starts=torch.tensor(valid_starts, dtype=torch.int64) if any(valid_starts) else None,
    )
    c2a_slots = paged_slots(positions, request_ids, c2a_table, 64, 2, True)
    c1a_slots = prefill_c1a_store_slots(paged_slots(positions, request_ids, table), pages * C.BLOCK_SIZE)
    freqs_cos, freqs_sin = prepare_forward_rope_tables(max_seq_len)

    def pad(value, fill=0):
        result = torch.full((capacity, *value.shape[1:]), fill, dtype=value.dtype)
        result[: value.shape[0]] = value
        return result

    initial_pre = torch.zeros((capacity, M.hc_mult), dtype=torch.float32)
    initial_pre[:, 0] = 1.0
    logit_rows = torch.full((PREFILL_LOGIT_ROWS,), -1, dtype=torch.int32)
    sampling_positions = torch.zeros(request_capacity, dtype=torch.int32)
    for request, length in enumerate(lengths):
        if length:
            logit_rows[request] = query_starts[request + 1] - 1
            sampling_positions[request] = starts[request] + length
    window_pages = pages if window_block_table is None else max(1, int(swa_table.max()) + 1)
    if window_block_table is not None and cache_state is not None:
        window_pages = cache_state["window_cache"].shape[1]
    window_shape = (M.num_hidden_layers, window_pages, C.BLOCK_SIZE, 1)
    source_shape = (5, pages, 64, 1)
    state_shape = (len(state_tables), request_capacity + 1, C.STATE_CAPACITY, 2 * M.head_dim)

    def native_cache(name, shape, dtype, fill=0):
        if cache_state is not None:
            value = cache_state[name]
            if value.device.type != _FIXTURE_DEVICE or value.dtype != dtype:
                raise ValueError(
                    f"retained {name} must be a {_FIXTURE_DEVICE.upper()} tensor with the native cache dtype"
                )
            if tuple(value.shape) != shape or not value.is_contiguous():
                raise ValueError(f"retained {name} must preserve the history layout and capacity")
            return value
        if dtype in (torch.float32, torch.bfloat16):
            return torch.full(shape, float(fill), dtype=dtype, device=_FIXTURE_DEVICE)
        value = torch.full(shape, fill, dtype=torch.uint8, device=_FIXTURE_DEVICE).view(dtype)
        if name in ("window_cache", "compressed_cache"):
            from quant import unpack_quantized_cache

            payload, factors = unpack_quantized_cache(value, name == "compressed_cache")
            factors.fill_(1.0)
        return value

    # Capacity is shared by both phases/ratios; inactive rows are never selected.
    hist_cap = max(1, sum(min(p, 127) for p, n in zip(starts, lengths) if n))
    main_cap = max(1, sum(p + n for p, n in zip(starts, lengths) if n))
    addressable = pages * BLOCK_SIZE
    workspace_indices, history, main1 = make_prefill_plan(
        window_indices, lengths, starts, hist_cap, table, 1, main_cap, addressable,
    )
    _, _, main2 = make_prefill_plan(
        window_indices, lengths, starts, hist_cap,
        c2a_table, 2, main_cap, addressable,
    )
    values = {
        "embedding_weight": embedding_weight,
        "engram_ids": torch.full((2 * capacity * N_HASH_COLS, 1), -1, dtype=torch.int32),
        "embedding_ids": pad(embedding_ids.to(torch.int64), 0),
        "initial_pre": initial_pre,
        "identity_rows": pad(torch.arange(count, dtype=torch.int32), -1),
        "counts": torch.tensor([count, count], dtype=torch.int32),
        "replay_rows": pad(torch.arange(count, dtype=torch.int32), -1),
        "position_ids": pad(positions, -1).repeat(2, 1),
        "freqs_cos": freqs_cos, "freqs_sin": freqs_sin,
        "window_slots": pad(prefill_store_tail(window_slots, lengths), -1).repeat(2, 1),
        "history_slots": history.repeat(2, 1),
        "main_slots": torch.stack((main2, main1)).repeat(2, 1, 1),
        "main_map": torch.full((2, 2, 1), -1, dtype=torch.int32),
        "window_indices": pad(workspace_indices, -1).repeat(2, 1, 1),
        "c2a_compressed_slots": pad(c2a_slots, -1),
        "c1a_compressed_slots": pad(c1a_slots, -1),
        "token_to_req_indices": pad(request_ids, -1).repeat(2, 1),
        "query_start_loc": query_starts.repeat(2, 1),
        "c2a_index_block_table": c2a_table,
        "c1a_index_block_table": table,
        "state_block_table": state_table,
        "window_cache": native_cache("window_cache", (*window_shape, WINDOW_CACHE_BYTES), torch.uint8),
        "compressed_cache": native_cache("compressed_cache", (*source_shape, COMPRESSED_CACHE_BYTES), torch.uint8),
        "index_cache": native_cache("index_cache", (*source_shape, INDEX_DIM // 2), torch.uint8),
        "index_scales": native_cache("index_scales", (*source_shape, INDEX_DIM // C.INDEX_CACHE_GROUP), torch.float8_e8m0fnu, 127),
        "state_cache": native_cache("state_cache", state_shape, torch.float32),
        "logit_rows": logit_rows,
        "sampling_temperatures": torch.full((request_capacity,), SAMPLING_EPS, dtype=torch.float32),
        "sampling_top_ks": torch.full((request_capacity,), -1, dtype=torch.int32),
        "sampling_top_ps": torch.ones(request_capacity, dtype=torch.float32),
        "sampling_seeds": torch.zeros(request_capacity, dtype=torch.int64),
        "sampling_positions": sampling_positions,
    }
    validate_prefill_caches(values, swa_table, compressed_tables, state_tables)
    return values


def _smoke_wkv():
    """Mark layer i with a negative column i outside the rotary tail."""
    from quant import pack_fp8_nz

    columns = torch.full((WKV_BANK_SIZE, HEAD_DIM), 1.0 / 64)
    columns.fill_diagonal_(-1.0 / 64)
    weights = columns.to(torch.float8_e4m3fn)[:, None, :].expand(-1, D, -1)
    return pack_fp8_nz(weights).unsqueeze(0).expand(RANKS, -1, -1, -1).contiguous()


def _smoke_row_bits():
    return (CAPACITY + 16).bit_length()


def _smoke_row_weight(name, shape):
    """Read signed embedding bits in the LM head and from each Draft tap."""
    from quant import pack_fp8_nz

    bits = _smoke_row_bits()
    if name == "lm_head_weight":
        weight = torch.zeros((RANKS, shape[-1] // 16, D // 16, 16, 16), dtype=torch.bfloat16)
        bit = torch.arange(bits)
        lane = 2 + bit
        weight[:, bit // 16, lane // 16, lane % 16, bit % 16] = 1
        return weight.reshape(shape)
    if name == "draft_main_proj_weight":
        output = torch.arange(D)
        tap = (output // bits) % DSPARK_DRAFT_LAYERS
        weight = torch.zeros((D, DSPARK_MAIN_IN), dtype=torch.uint8)
        weight[output, tap * D + 2 + output % bits] = 0x38  # E4M3 encoding of 1.
        packed = weight.view(torch.float8_e4m3fn)
        return packed.expand(RANKS, -1, -1).contiguous()
    column = torch.arange(HEAD_DIM)
    layer = torch.arange(DSPARK_DRAFT_LAYERS)
    weight = torch.zeros((DSPARK_DRAFT_LAYERS, D, HEAD_DIM), dtype=torch.uint8)
    weight[:, column, column] = 0x38
    weight[layer, layer, layer] = 0xB8  # E4M3 encoding of -1.
    packed = pack_fp8_nz(weight.view(torch.float8_e4m3fn))
    return packed.expand(RANKS, -1, -1, -1).contiguous()


def _pack_replay_fixture(values, lengths, replay_lens):
    """Pack each request's decoder suffix, keeping the encoder's long-range KV plan."""
    if len(replay_lens) != len(lengths) or any(not 0 <= n <= size for n, size in zip(replay_lens, lengths)):
        raise ValueError("each replay length must fit the corresponding encoder request")
    ends = values["query_start_loc"][0, 1:len(lengths) + 1].tolist()
    rows = torch.cat([torch.arange(end - n, end) for end, n in zip(ends, replay_lens)])
    count = rows.numel()
    values["counts"][1] = count
    values["replay_rows"].fill_(-1)[:count] = rows
    offsets = values["query_start_loc"][1]
    offsets[1:].fill_(count)
    offsets[1:len(lengths) + 1] = torch.tensor(replay_lens).cumsum(0)
    for req, n in enumerate(replay_lens):
        values["logit_rows"][req] = offsets[req + 1] - 1 if n else -1
    for name in ("position_ids", "token_to_req_indices", "window_slots"):
        values[name][1].fill_(-1)[:count] = values[name][0, rows]

    # SWA starts at the replay boundary. Remap retained keys to compact workspace rows.
    history = values["history_slots"][1]
    history.fill_(-1)
    base = history.numel()
    remap = torch.full((base + CAPACITY + 1,), -1, dtype=torch.int32)
    remap[base + rows] = base + torch.arange(count, dtype=torch.int32)
    indices = values["window_indices"]
    indices[1].fill_(-1)[:count] = remap[indices[0, rows].long()]


def _balanced_prefill_bias(rank_values):
    """Pack deterministic routing biases by weight layer, stage and CP-local token row."""
    bias = torch.zeros(RANKS, 2, MOE_TOKENS, N_EXPERTS, dtype=torch.float32, device=_FIXTURE_DEVICE)
    topk_lanes = torch.arange(TOPK)
    for rank, values in enumerate(rank_values):
        cp_rank = rank % CP_SIZE
        orders = (values["identity_rows"], values["replay_rows"])
        for stage, count in enumerate(values["counts"].tolist()):
            chunk = (count + 2 * CP_SIZE - 1) // (2 * CP_SIZE)
            head = cp_rank * chunk
            tail = (2 * CP_SIZE - 1 - cp_rank) * chunk
            rows = torch.cat((orders[stage][head : min(head + chunk, count)],
                              orders[stage][tail : min(tail + chunk, count)]))
            experts = (rows[:, None] * TOPK + topk_lanes + rank) % N_EXPERTS
            live_bias = bias[rank, stage, :rows.numel()]
            live_bias.fill_(-1.0)
            live_bias.scatter_(1, experts.long(), 4.0)
    return bias.flatten(1).repeat(1, WEIGHT_BANK_SIZE)


def build_tensor_specs(args=None, *, dspark=False, retain_caches=None, max_seq_len: int | None = None, check_rows=False):
    """Build independent per-DP batches for target or DSpark prefill.

    A single call keeps only the packed MoE weights resident. Benchmarks also share fixed weights and cache pages.
    For other prepared workers, pass ``retain_caches=True`` to continue the same requests or ``False``
    to reuse weights across independent host snapshots. Each chunk supplies its own embeddings and metadata.
    Reuse the same per-request ``max_seq_len`` for the worker's lifetime. It defaults to the chunk capacity
    for prepared workers, and sizes both the RoPE tables and the page range owned by each request.
    """
    from golden.runner import _bench_enabled
    from mega_moe import forward_routed_weight_spec
    from prefill_moe import _route_bias

    weight_layouts = forward_weight_layouts(LOCAL_EXPERTS, layers=WEIGHT_BANK_SIZE, wkv_layers=WKV_BANK_SIZE)
    if dspark:
        weight_layouts.update({
            "draft_main_proj_weight": ((D, DSPARK_MAIN_IN), torch.float8_e4m3fn),
            "draft_main_proj_scale": ((DSPARK_MAIN_IN // MX_GROUP, D), torch.float8_e8m0fnu),
            "draft_main_norm_weight": ((D,), torch.bfloat16),
            "draft_wkv": ((DSPARK_DRAFT_LAYERS, D, HEAD_DIM), torch.float8_e4m3fn),
            "draft_wkv_scale": ((DSPARK_DRAFT_LAYERS, D // MX_GROUP, HEAD_DIM), torch.float8_e8m0fnu),
            "draft_kv_norm_weight": ((DSPARK_DRAFT_LAYERS, HEAD_DIM), torch.bfloat16),
        })
    if retain_caches is None and _bench_enabled():
        retain_caches = True
    resident_inputs = set()
    if retain_caches is not None:
        # Share the full RoPE tables. The drafter receives freshly gathered rows for each chunk.
        resident_inputs = weight_layouts.keys() | {"freqs_cos", "freqs_sin"}
    if retain_caches:
        resident_inputs.update({
            "window_cache", "compressed_cache", "index_cache", "index_scales", "state_cache", "draft_window_cache",
        })
    outputs = {
        "hidden_states": ([RANKS, PREFILL_LOGIT_ROWS, D], torch.bfloat16),
        "logits": ([RANKS, PREFILL_LOGIT_ROWS, VOCAB], torch.float32),
    }
    from utils import prefill_batch_layout

    workload = argparse.Namespace(tokens=CAPACITY, dp=DP_SIZE, requests=1)
    if args is not None:
        workload.requests = args.requests
        workload.query_lens = args.query_lens
        workload.start_pos = args.start_pos
    if getattr(workload, "query_lens", None) is None:
        workload.dp_tokens = [CAPACITY, CAPACITY // 2, *([0] * max(0, DP_SIZE - 2))][:DP_SIZE]
    lengths, starts = prefill_batch_layout(workload)
    replay_lens = getattr(args, "replay_lens", None)
    if replay_lens is not None:
        if len(replay_lens) == 1:
            replay_lens = replay_lens * DP_SIZE
        if len(replay_lens) != DP_SIZE:
            raise ValueError("replay-lens must provide one list per DP group or one list to broadcast")
    request_capacity = max(map(len, lengths))
    outputs["sampled_ids"] = ([RANKS, request_capacity, 8], torch.int32)
    if max_seq_len is None:
        max_seq_len = CAPACITY if retain_caches is not None else CAPACITY + max(map(max, starts))
    rank_values = []
    row_bits = _smoke_row_bits()
    for dp_rank, (group, prefixes) in enumerate(zip(lengths, starts)):
        count = sum(group)
        vocab_rows = max(1, CAPACITY) + 17
        embedding_weight = torch.full(
            (vocab_rows, D), 0.125 * (dp_rank + 1), dtype=torch.bfloat16, device=_FIXTURE_DEVICE,
        )
        positions = torch.arange(vocab_rows)
        embedding_weight[:, 0] = (positions % 64 + 1).float() / 512
        embedding_weight[:, 1] = (positions // 64).float() / 2048
        if check_rows:
            bits = (positions[:, None] >> torch.arange(row_bits)) & 1
            embedding_weight[:, 2:2 + row_bits] = (2 * bits - 1) * 0.125
        # Use nonsequential, repeated IDs across a vocabulary table whose size differs from
        # CAPACITY so positional lookup cannot match ID-based gathering.
        token_ids = (torch.arange(count, dtype=torch.int64) * 7 + 3) % vocab_rows
        if count >= 2:
            token_ids[1] = token_ids[0]
        previous = None
        if any(prefixes):
            previous = prepare_prefill_inputs(
                embedding_weight, token_ids[:0], CAPACITY, query_lens=[0] * len(group),
                request_capacity=request_capacity, max_seq_len=max_seq_len,
            )
        values = prepare_prefill_inputs(
            embedding_weight, token_ids, CAPACITY, query_lens=group, start_pos=prefixes,
            request_capacity=request_capacity, max_seq_len=max_seq_len, cache_state=previous,
        )
        if replay_lens is not None:
            _pack_replay_fixture(values, group, replay_lens[dp_rank])
        if getattr(args, "runtime_dir", None):
            # Older graphs translate physical Top-K slots back to gathered rows through main_map.
            slots = values["main_slots"]
            rows = values["compressed_cache"].shape[1] * BLOCK_SIZE
            inverse = torch.full((*slots.shape[:2], rows), -1, dtype=torch.int32)
            stage, family, row = torch.where(slots >= 0)
            inverse[stage, family, slots[stage, family, row].long()] = row.int()
            values["main_map"] = inverse
        values["engram_ids"][:2 * N_HASH_COLS, 0] = 0
        values["sampling_temperatures"][0] = 0.7 if dp_rank % 2 == 0 else SAMPLING_EPS
        values["sampling_seeds"] = torch.arange(request_capacity, dtype=torch.int64)
        if dspark:
            context_slots = values["window_slots"][1]
            context_positions = values["position_ids"][1].clamp_min(0)
            values["draft_context_slots"] = context_slots.repeat(DSPARK_DRAFT_LAYERS, 1)
            if check_rows and not _bench_enabled():
                values["draft_context_slots"][:, 1::4] = -1
                values["draft_context_slots"][1, 2::4] = -1
            values["draft_context_rope_cos"] = values["freqs_cos"][0, context_positions]
            values["draft_context_rope_sin"] = values["freqs_sin"][0, context_positions]
            draft_cache_shape = (DSPARK_DRAFT_LAYERS, *values["window_cache"].shape[1:])
            values["draft_window_cache"] = values["window_cache"].new_full(draft_cache_shape, DRAFT_CACHE_SENTINEL)
            decoder_count = int(values["counts"][1])
            live = (values["draft_context_slots"][:, :decoder_count] >= 0).any(dim=0)
            for owned in prefill_head_tail_rows([decoder_count], CP_SIZE):
                local = dict(values, draft_num_tokens=live[owned.long()].sum().to(torch.int32).reshape(1))
                rank_values.append(local)
        else:
            rank_values.extend([values] * CP_SIZE)
    hist_cap = max(v["history_slots"].shape[-1] for v in rank_values)
    main_cap = max(v["main_slots"].shape[-1] for v in rank_values)
    for v in {id(r): r for r in rank_values}.values():
        old = v["history_slots"].shape[-1]
        if hist_cap != old:
            v["window_indices"] = torch.where(v["window_indices"] >= old, v["window_indices"] + hist_cap - old, v["window_indices"])
            v["history_slots"] = torch.nn.functional.pad(v["history_slots"], (0, hist_cap - old), value=-1)
        v["main_slots"] = torch.nn.functional.pad(v["main_slots"], (0, main_cap - v["main_slots"].shape[-1]), value=-1)
    specs = []
    tensor_names = DSPARK_PREFILL_TENSORS if dspark else PREFILL_TENSORS
    for name in tensor_names:
        if name in weight_layouts:
            rank_shape, dtype = weight_layouts[name]
            shape = [RANKS, *rank_shape]
            unit_weights = (
                "attn_norm_weight", "kv_norm_weight", "final_norm_weight", "draft_main_norm_weight", "draft_kv_norm_weight",
            )
            value = 1.0 if dtype == torch.float8_e8m0fnu or name in unit_weights else 0.0
            if name == "wkv":
                value = _smoke_wkv
            if name == "lm_head_weight":
                value = 0.0078125
            if check_rows and name in ("lm_head_weight", "draft_main_proj_weight", "draft_wkv"):
                value = partial(_smoke_row_weight, name, shape)
            if name in ("wo_a_scale", "wo_b_scale"):
                value = 0x7F7F
            if name in ("routed_w1", "routed_w2", "routed_w3"):
                value = None
            elif name == "correction_bias":
                if BALANCED_PREFILL_ROUTING:
                    value = _balanced_prefill_bias(rank_values)
                    shape = list(value.shape)
                else:
                    value = _route_bias(N_EXPERTS).repeat(RANKS, WEIGHT_BANK_SIZE)
        elif name in outputs:
            shape, dtype = outputs[name]
            value = None
        else:
            value = torch.stack([values[name] for values in rank_values])
            shape, dtype = list(value.shape), value.dtype
        spec = forward_routed_weight_spec(
            name, shape, dtype, value, False,
            local_experts=LOCAL_EXPERTS, sparse_zero_routed=True,
        )
        if name in resident_inputs:
            spec.resident = "stacked"
        specs.append(spec)
    return specs


def _check_prefill_window_cache(specs, window_cache):
    """Check each layer's retained bytes after all layers have reused the BF16 workspace."""
    from qkv_proj_rope import golden_rope_tail
    from quant import pack_quantized_cache, quantize_mxfp8_cache

    inputs = {spec.name: spec.init_value for spec in specs}
    cache = window_cache.reshape(RANKS, N_LAYERS, -1, WINDOW_CACHE_BYTES)
    for rank in range(RANKS):
        # The first two layers use base RoPE. Compressed attention uses YaRN for its SWA keys.
        for first, stop, stage, profile in ((0, 2, 0, 0), (2, 20, 0, 1), (20, N_LAYERS, 1, 1)):
            slots = inputs["window_slots"][rank, stage]
            live = slots >= 0
            if not live.any():
                continue
            positions = inputs["position_ids"][rank, stage, live].long()
            cosine = inputs["freqs_cos"][rank, profile, positions]
            sine = inputs["freqs_sin"][rank, profile, positions]
            # All columns have equal magnitude. RMSNorm preserves the sign
            # of the layer-specific column and rounds the magnitude to one.
            rows = torch.ones((stop - first, positions.numel(), HEAD_DIM), dtype=torch.bfloat16)
            columns = torch.arange(first, stop) % WKV_BANK_SIZE
            rows[torch.arange(stop - first), :, columns] = -1
            rotated = golden_rope_tail(rows, cosine[None], sine[None])
            expected = pack_quantized_cache(*quantize_mxfp8_cache(rotated))
            actual = cache[rank, first:stop, slots[live].long()]
            if not torch.equal(actual, expected):
                layer, row, byte = (actual != expected).nonzero()[0].tolist()
                raise AssertionError(
                    f"rank {rank} layer {first + layer} SWA cache mismatch at position {positions[row]}, byte {byte}"
                )


def _check_prefill_replay_outputs(specs, outputs):
    """Check the projected Replay rows and the packed cache written by compact Draft capture."""
    from qkv_proj_rope import golden_rope_tail
    from quant import pack_quantized_cache, quantize_mxfp8_cache

    inputs = {spec.name: spec.init_value for spec in specs}
    logits = outputs["logits"]
    if not torch.isfinite(logits).all():
        raise AssertionError("prefill logits contain non-finite values")
    cache = outputs["draft_window_cache"].reshape(RANKS, DSPARK_DRAFT_LAYERS, -1, WINDOW_CACHE_BYTES)
    bits = _smoke_row_bits()
    logit_shard = VOCAB // LM_HEAD_TP_SIZE
    for rank, count in enumerate(inputs["counts"][:, 1].tolist()):
        replay = inputs["replay_rows"][rank, :count].long()
        token_ids = inputs["embedding_ids"][rank, replay]
        tap = inputs["embedding_weight"][rank, token_ids]

        # Zero-weight HC gives the same embedding in each stream and sigmoid(0) + eps for each gate.
        collapsed = (tap.float() * (HC_MULT * (0.5 + M.hc_eps))).bfloat16().float()
        normed = collapsed * torch.rsqrt(collapsed.square().mean(dim=-1, keepdim=True) + M.rms_norm_eps)
        logit_rows = inputs["logit_rows"][rank]
        requested = logit_rows >= 0
        if count and not requested.any():
            raise AssertionError(f"rank {rank} requires a logit row for nonempty Replay")
        selected = normed.bfloat16()[logit_rows[requested].long()]
        torch.testing.assert_close(
            outputs["hidden_states"][rank, requested], selected,
            rtol=8e-3, atol=8e-3, msg=f"rank {rank} selected Replay hidden states",
        )
        expected_logits = torch.zeros_like(logits[rank, requested]).unflatten(-1, (LM_HEAD_TP_SIZE, logit_shard))
        expected_logits[:, :, :bits] = selected[:, None, 2:2 + bits].float()
        torch.testing.assert_close(
            logits[rank, requested], expected_logits.flatten(1),
            rtol=1e-2, atol=1e-2, msg=f"rank {rank} selected Replay logits",
        )

        # The sparse projections copy one signed bit per lane from all three taps.
        # Both RMSNorms round these equal-magnitude values to signed BF16 ones.
        columns = torch.arange(HEAD_DIM)
        signs = tap[:, 2 + columns % bits].sign().bfloat16()
        for layer in range(DSPARK_DRAFT_LAYERS):
            slots = inputs["draft_context_slots"][rank, layer, :count]
            valid = slots >= 0
            written = slots[valid].long()
            rows = signs[valid]
            rows[:, layer] *= -1
            rotated = golden_rope_tail(
                rows, inputs["draft_context_rope_cos"][rank, :count][valid],
                inputs["draft_context_rope_sin"][rank, :count][valid],
            )
            expected = pack_quantized_cache(*quantize_mxfp8_cache(rotated))
            actual = cache[rank, layer, written]
            if not torch.equal(actual, expected):
                row, byte = (actual != expected).nonzero()[0].tolist()
                raise AssertionError(
                    f"rank {rank} drafter layer {layer} KV mismatch at cache slot {written[row]}, byte {byte}"
                )
            untouched = torch.ones(cache.shape[2], dtype=torch.bool)
            untouched[written] = False
            if torch.any(cache[rank, layer, untouched] != DRAFT_CACHE_SENTINEL):
                raise AssertionError(f"rank {rank} drafter layer {layer} changed an unmapped cache row")


def _check_chunk_history_layout():
    """Exercise two live requests on the one-page CP1 smoke fixture."""
    cases = ((None, 1, [19, 8], [11, 5]), (BLOCK_SIZE + 1, 2, [BLOCK_SIZE - 8, 8], [9, 5]))
    for history, pages, first, second in cases:
        limit = CAPACITY if history is None else history
        page_stride = pages * BLOCK_SIZE
        table = torch.arange(2 * pages, dtype=torch.int32).reshape(2, pages).expand(RANKS, -1, -1)
        for starts, lengths in (([0, 0], first), (first, second)):
            args = argparse.Namespace(requests=2, query_lens=[lengths], start_pos=[starts])
            specs = {s.name: s for s in build_tensor_specs(args, dspark=True, retain_caches=True, max_seq_len=history)}
            for name in ("freqs_cos", "freqs_sin"):
                if specs[name].shape[-2] != limit:
                    raise AssertionError(f"{name} changed its reserved history length")
            for name in ("c1a_index_block_table", "c2a_index_block_table"):
                if not torch.equal(specs[name].init_value, table):
                    raise AssertionError(f"{name} changed the physical pages owned by a request")
            slots = torch.cat([torch.arange(n) + start + request * page_stride
                               for request, (start, n) in enumerate(zip(starts, lengths))])
            for name in ("window_slots", "draft_context_slots"):
                if not (specs[name].init_value[..., :sum(lengths)] == slots).all():
                    raise AssertionError(f"{name} points outside the request's reserved pages")
            history_cap = specs["history_slots"].shape[-1]
            first_visible = min(starts[0], 127) if starts[1] else history_cap + lengths[0]
            if not (specs["window_indices"].init_value[:, :, lengths[0], 0] == first_visible).all():
                raise AssertionError("The second request lost its first KV row across chunks")


def validate_prefill_caches(
    cache_state: Mapping[str, torch.Tensor],
    window_block_table: torch.Tensor,
    compressed_block_tables: Mapping[int, torch.Tensor],
    state_block_tables: Mapping[int, torch.Tensor],
) -> None:
    """Validate native prefill cache layouts and source-local page/state ownership."""
    cache_names = ("window_cache", "compressed_cache", "index_cache", "index_scales")
    for name in cache_names:
        value = cache_state[name]
        if value.ndim not in (5, 6) or not value.is_contiguous():
            raise ValueError(f"{name} must preserve the contiguous native source/page layout")
        sources = M.num_hidden_layers if name.startswith("window") else 5
        rows = C.BLOCK_SIZE if name.startswith("window") else 64
        if value.shape[-5] != sources or value.shape[-4] < 1 or tuple(value.shape[-3:-1]) != (rows, 1):
            raise ValueError(f"{name} has an incompatible source or page geometry")
        expected_dtype = {
            "window_cache": torch.uint8, "compressed_cache": torch.uint8,
            "index_cache": torch.uint8, "index_scales": torch.float8_e8m0fnu,
        }[name]
        if value.dtype != expected_dtype:
            raise ValueError(f"{name} must retain its native payload or scale dtype")
        expected_width = {
            "window_cache": WINDOW_CACHE_BYTES, "compressed_cache": COMPRESSED_CACHE_BYTES,
            "index_cache": M.index_head_dim // 2, "index_scales": M.index_head_dim // C.INDEX_CACHE_GROUP,
        }[name]
        if value.shape[-1] != expected_width:
            raise ValueError(f"{name} has an incompatible native row width")
        reference = cache_state["window_cache"]
        if value.shape[:-5] != reference.shape[:-5]:
            raise ValueError("all prefill cache pools must preserve the same rank extents")
        if value.device != reference.device:
            raise ValueError("all cache payloads and scales must reside on the same device")
    history_pages = cache_state["compressed_cache"].shape[-4]
    for name in ("index_cache", "index_scales"):
        if cache_state[name].shape[-4] != history_pages:
            raise ValueError(f"{name} must share the compressed-cache page extent")
    state = cache_state["state_cache"]
    if state.ndim not in (4, 5) or not state.is_contiguous():
        raise ValueError("state_cache must preserve its contiguous source/request layout")
    state_geometry = (C.STATE_CAPACITY, 2 * M.head_dim)
    if state.shape[-4] != 3 or state.shape[-3] < 1 or tuple(state.shape[-2:]) != state_geometry:
        raise ValueError("state_cache has an incompatible C2A source or state geometry")
    if state.shape[:-4] != cache_state["window_cache"].shape[:-5]:
        raise ValueError("state_cache must preserve the cache pools' rank extent")
    if state.dtype != torch.float32:
        raise ValueError("state_cache must retain FP32 compressor state")
    if state.device != cache_state["window_cache"].device:
        raise ValueError("state_cache must reside on the cache pools' device")

    if cache_state["window_cache"].ndim != 5:
        raise ValueError("validate_prefill_caches requires one rank's native cache tensors")
    if window_block_table.ndim != 2:
        raise ValueError("window block table must be a matrix")
    requests = window_block_table.shape[0]
    if requests < 1 or (CP_SIZE > 1 and requests != 1):
        raise ValueError("prefill requires positive request capacity and one request per DP when CP > 1")
    pages = cache_state["compressed_cache"].shape[1]
    state_blocks = cache_state["state_cache"].shape[1]

    def validate_table(name, table, capacity, state=False):
        if table.device.type != "cpu" or table.dtype != torch.int32:
            raise ValueError(f"{name} must be a CPU INT32 tensor")
        if table.ndim != 2 or table.shape[0] != requests or (state and table.shape[1] != 1):
            raise ValueError(f"{name} has incompatible request or table dimensions")
        if bool(((table < -1) | (table >= capacity)).any()):
            raise ValueError(f"{name} IDs must be -1 or within the source-local capacity {capacity}")
        if state:
            allocated = table[table >= 0]
            if allocated.unique().numel() != allocated.numel():
                raise ValueError("live requests must own distinct state blocks")

    validate_table("window block table", window_block_table, cache_state["window_cache"].shape[-4])
    family_tables = {}
    shared_state = None
    for source in M.kv_source_layer_ids:
        if source not in compressed_block_tables:
            raise ValueError(f"missing compressed block table for source layer {source}")
        table = compressed_block_tables[source]
        validate_table(f"source {source} compressed block table", table, pages)
        ratio = M.compress_ratios[source]
        family_table = family_tables.setdefault(ratio, table)
        if not torch.equal(table, family_table):
            raise ValueError("sources in one family must share local physical page IDs")
        if ratio > 1:
            if source not in state_block_tables:
                raise ValueError(f"missing state block table for source layer {source}")
            state_table = state_block_tables[source]
            validate_table(f"source {source} state block table", state_table, state_blocks, state=True)
            if shared_state is None:
                shared_state = state_table
            elif not torch.equal(state_table, shared_state):
                raise ValueError("C2A sources must share request slots within their separate state pools")


def _encoder_dense_workspace(local, active, replay_rows, window, kv, keys, width, requests):
    """CP1 layout when Engram lookups overlap the earlier C2A score tiles."""
    from engram import KV_OUT, PREFILL_PROJ_TILE, PROJ_M_TILE, ROW_SUMS
    from prefill_c2a_full import c2a_encoder_workspace
    from utils import _mx_bytes, heap_align

    # The last Engram layer can gather all blocks before the preceding attention
    # completes. Only the last lookup block may need projection padding.
    tail = min(active, (active + PREFILL_PROJ_TILE // 2 - 1) % PREFILL_PROJ_TILE + 1)
    tile = min(PROJ_M_TILE, max(32, 1 << (tail - 1).bit_length()))
    engram = heap_align(active * KV_OUT * 2) + heap_align(active * ROW_SUMS * 4)
    engram += _mx_bytes(heap_align(active, tile), ENGRAM_K)

    # SWA and Full publish independent window snapshots. Fused Reuse writes directly.
    stop = M.engram_layer_ids[-1]
    sources = sum(
        ratio == 0 or layer in M.kv_source_layer_ids
        for layer, ratio in enumerate(M.compress_ratios[:stop])
    )
    snapshots = sources * heap_align(active * HEAD_DIM * 2)

    projection = heap_align(heap_align(local, PREFILL_QKV_M_TILE) * (Q_LORA + HEAD_DIM) * 2)

    # Q hidden, both outputs and both HC residuals span layers. The replay KV
    # hidden and the C1A block pool belong to the later stage.
    hidden = local * D * 2
    live = (kv, hidden, hidden, hidden, HC_MULT * hidden, HC_MULT * hidden)
    attention = c2a_encoder_workspace(active, keys, width, requests, live)
    indices = heap_align(local * (window + 2 * INDEX_TOPK) * 4)
    # Attention and MoE each allocate pre, post and mix separately.
    hc = 2 * heap_align(local * HC_MULT * 4) + heap_align(local * HC_MULT * HC_MULT * 4)
    index_ranges = heap_align(2 * 3 * local * 4)
    metadata = 2 * hc + index_ranges + heap_align(C2A_META_PLANES * _cp1_pair_rows(local) * 4)
    # A5 HBG reserves separate execution storage per recorded graph. MHC uses
    # 3,200 bytes (3,456 for replay) and the final head uses 1,536 bytes.
    # L20 publishes encoder KV even with no Replay rows. Reindex layers then skip MHC.
    mhc_layers = M.index_source_layer_ids if replay_rows else M.kv_source_layer_ids
    mhc_calls = sum(layer not in M.engram_layer_ids for layer in mhc_layers)
    graphs = mhc_calls * heap_align(3456) + heap_align(1536)
    return attention + indices + metadata + graphs + snapshots + engram + projection


def _cp1_stage_maps(local, cache_rows, draft_count):
    """Window writers and Draft metadata can run independently of encoder scoring."""
    from utils import heap_align

    # Both stages share their write maps across layers.
    maps = heap_align(2 * local * 4) + heap_align(2 * cache_rows * 4)
    if draft_count is not None:
        # Row selection runs even when no Replay slot is live.
        maps += 2 * heap_align(local * 4)
        if draft_count > 0:
            maps += heap_align(DSPARK_DRAFT_LAYERS * local * 8)
            maps += 2 * heap_align(local * (ROPE_DIM // 2) * 4)
    return maps


def prefill_forward_ring_heap(specs):
    """Budget one shared KV buffer and the largest layer workspace across the forward."""
    from prefill_c1a_full import c1a_full_workspace
    from prefill_c1a_reindex import c1a_reindex_workspace
    from prefill_c1a_reuse import reuse_projection_bytes
    from prefill_c2a_full import c2a_full_workspace
    from utils import heap_align, prefill_attention_peak, prefill_local_tokens, prefill_max_row_keys, prefill_ring_heap

    by_name = {spec.name: spec for spec in specs}
    capacity, window = by_name["window_indices"].shape[-2:]
    local = capacity if CP_SIZE == 1 else LOCAL_CAPACITY
    kv_rows = by_name["history_slots"].shape[-1] + capacity + by_name["main_slots"].shape[-1]
    kv = heap_align(kv_rows * HEAD_DIM * 2)
    keys = by_name["main_slots"].shape[-1]
    # L20 gathers dense and sparse scales into one allocation alongside the shared Index-K payload.
    shared_scales = heap_align(keys * 8)
    extra_scales = shared_scales - heap_align(keys * 4)
    shared_index = heap_align(keys * (INDEX_DIM // 2)) + shared_scales
    # The forward reshapes two 64-row cache units into each logical C1A page.
    c1a_width = prefill_max_row_keys(by_name, "c1a_index_block_table", page_rows=BLOCK_SIZE)
    c2a_width = prefill_max_row_keys(by_name, "c2a_index_block_table")
    requests = by_name["c2a_index_block_table"].shape[-2]
    # Retain both HC residuals, local hidden and outputs, global KV hidden and selection metadata.
    hidden = heap_align((local * (3 + 2 * HC_MULT) + capacity) * D * 2)
    indices = heap_align(local * (3 * window + 2 * INDEX_TOPK + INDEX_POOL_BLOCKS) * 4)
    replay = heap_align(local * MIX_HC * 4)
    if CP_SIZE > 1:
        # CP builds local RoPE row IDs for both stages. CP1 uses the supplied position_ids.
        indices += heap_align(2 * local * 4)
        projection_rows = heap_align(local, PREFILL_QKV_M_TILE)
        replay += heap_align(local * HC_MULT * D * 2)
        replay += heap_align(projection_rows * (D + D // 32))
    draft_counts = None
    if "draft_context_slots" in by_name:
        draft = heap_align(local * (DSPARK_MAIN_IN * 2 + DSPARK_DRAFT_LAYERS * WINDOW_CACHE_BYTES))
        if CP_SIZE == 1:
            # The first capture of the Draft hidden state is in the Replay stage.
            replay += draft
            draft_counts = by_name["draft_num_tokens"].init_value.flatten().tolist()
        else:
            hidden += draft
    moe = heap_align(local * D * 2)
    if CP_SIZE > 1 and local != MOE_TOKENS:
        moe += 2 * heap_align(MOE_TOKENS * D * 2)

    # Each CP group shares one encoder/replay count pair. All layers share the same workspace.
    encoder_peak = 0
    attention = 0
    for group, (encoder, decoder) in enumerate(by_name["counts"].init_value[::CP_SIZE].tolist()):
        enc = prefill_local_tokens(encoder)
        dec = prefill_local_tokens(decoder)
        c2a = c2a_full_workspace(local, capacity, encoder, enc, keys, c2a_width, requests)
        swa_reuse = prefill_attention_peak(local, local, encoder, full_rows=enc)
        maps = 0
        if CP_SIZE == 1:
            pages, rows = by_name["window_cache"].shape[-4:-2]
            draft_count = min(dec, draft_counts[group]) if draft_counts is not None else None
            maps = _cp1_stage_maps(local, pages * rows, draft_count)
            if enc and c2a_width > INDEX_TOPK:
                dense = _encoder_dense_workspace(local, enc, dec, window, kv, keys, c2a_width, requests)
                encoder_peak = max(encoder_peak, maps + dense)

        # Layer 20 publishes all encoder rows before C1A attends to the replay suffix.
        publish = heap_align(local * D * 2)
        full = c1a_full_workspace(local, capacity, decoder, dec, keys, c1a_width, publish_bytes=publish)
        reindex = c1a_reindex_workspace(local, decoder, dec, keys)
        reuse = prefill_attention_peak(local, local, decoder, full_rows=dec)
        if CP_SIZE == 1:
            # The forward slices the HC input to the live rows of each stage.
            swa_reuse = max(swa_reuse, reuse_projection_bytes(local, enc, enc))
            reuse = max(reuse, reuse_projection_bytes(local, dec, dec))
        if dec:
            # Full and Reindex each budget one scale layout. Only sparse scoring reads the keys after L20.
            full += extra_scales
            if keys > INDEX_TOPK:
                reindex += extra_scales
                reuse += shared_index
        attention = max(attention, maps + max(swa_reuse, c2a, replay + max(full, reindex, reuse)))
    peak = max(encoder_peak, kv + hidden + indices + moe + attention)
    return prefill_ring_heap(max(peak, 4 * 1024**3, local * 1024**2))


def _check_encoder_heap():
    """Check CP1 ring selection at A5 HBG boundaries using only shapes and live counts."""
    from golden import TensorSpec
    from utils import GIB

    for capacity, active, batch, length, replay, draft, gib in (
        # Separately aligned HC coefficients and index ranges.
        (4048, 4032, 4, 401371, 140, 140, 4), (4048, 4032, 4, 401372, 140, 140, 8),
        # Zero Replay skips Reindex graphs but retains the L20 graph.
        (4096, 4096, 4, 397253, 0, 0, 4), (4096, 4096, 4, 397253, 140, 0, 8),
        (4096, 4096, 4, 397254, 0, 0, 8),
        # Q fits beside the final score tile. Test live, idle and disabled Draft.
        (4096, 3200, 2, 758271, 140, 140, 4), (4096, 3200, 2, 758272, 140, 140, 8),
        (4096, 3200, 2, 758272, 140, 0, 4), (4096, 3200, 2, 758272, 140, None, 4),
        # The shorter score tile at the second boundary leaves enough space for Q.
        (8192, 8192, 8, 551607, 140, 140, 8), (8192, 8192, 8, 551608, 140, 140, 16),
        (8192, 8192, 8, 602005, 140, 140, 8), (8192, 8192, 8, 602006, 140, 140, 16),
    ):
        pages = (length + BLOCK_SIZE - 1) // BLOCK_SIZE
        blocks = batch * pages + 1
        counts = torch.tensor([[active, replay]], dtype=torch.int32)
        specs = [
            TensorSpec("counts", [1, 2], torch.int32, init_value=counts),
            TensorSpec("history_slots", [1, 2, batch * 127], torch.int32),
            TensorSpec("main_slots", [1, 2, 2, batch * length], torch.int32),
            TensorSpec("window_indices", [1, 2, capacity, 128], torch.int32),
            TensorSpec("window_cache", [1, N_LAYERS, blocks, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], torch.uint8),
            TensorSpec("index_cache", [1, 5, blocks, C2A_STORAGE_ROWS, 1, INDEX_DIM // 2], torch.uint8),
            TensorSpec("c1a_index_block_table", [1, batch, pages], torch.int32),
            TensorSpec("c2a_index_block_table", [1, batch, pages], torch.int32),
        ]
        if draft is not None:
            tokens = torch.tensor([[draft]], dtype=torch.int32)
            specs.append(TensorSpec("draft_num_tokens", [1, 1], torch.int32, init_value=tokens))
            specs.append(TensorSpec("draft_context_slots", [1, DSPARK_DRAFT_LAYERS, capacity], torch.int64))
        heap = prefill_forward_ring_heap(specs)
        if heap != (gib * GIB,) * 4:
            case = (capacity, active, batch, length, replay, draft)
            raise AssertionError(f"CP1 heap for {case}: expected {gib} GiB per ring, got {heap}")


if __name__ == "__main__":
    from golden import run
    from golden.runner import _bench_enabled
    from utils import parse_prefill_groups

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a5"], default="a5")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("--lm-head-tp", type=int, default=C.LM_HEAD_TP_SIZE, choices=C.SUPPORTED_LM_HEAD_TP_SIZES)
    parser.add_argument("--cp", type=int, default=CP_SIZE, choices=[1, 2, 4, 8])
    parser.add_argument("--ep", type=int, default=RANKS, choices=[2, 4, 8])
    parser.add_argument("--dp", type=int, default=DP_SIZE, choices=[1, 2, 4, 8])
    parser.add_argument("--experts-per-rank", type=int, default=LOCAL_EXPERTS, help="routed experts on each EP rank")
    bank_help = "layer weight sets except per-layer WKV (default: 1 for smoke, full layer count for --compile-only)"
    parser.add_argument("--weight-bank-size", type=int, choices=(1, N_LAYERS), default=WEIGHT_BANK_SIZE, help=bank_help)
    parser.add_argument("--requests", type=int, default=1)
    parser.add_argument("--query-lens", type=parse_prefill_groups, help="request lengths per DP, e.g. '17,15;32'")
    parser.add_argument("--replay-lens", type=parse_prefill_groups, help="decoder suffix lengths per DP, e.g. '128;0'")
    parser.add_argument("--start-pos", type=parse_prefill_groups, help="request prefix lengths per DP")
    parser.add_argument("--capacity", type=int, default=CAPACITY)
    parser.add_argument("--max-requests", type=int, default=PREFILL_REQUEST_CAPACITY)
    parser.add_argument("--max-seq-len", type=int, help="reserved history length per request, shared by all chunks")
    parser.add_argument("--balanced-routing", action="store_true", help="use packed synthetic per-token routes")
    parser.add_argument("-d", "--device", default=",".join(str(rank) for rank in range(RANKS)))
    add_engram_arguments(parser)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--runtime-dir")
    parser.add_argument("--enable-chip-swimlane", type=int, nargs="?", const=1, default=0, choices=range(5))
    parser.add_argument("--dump-passes", action="store_true")
    parser.add_argument("--enable-scope-stats", action="store_true")
    parser.add_argument("--log-level", default=None)
    args = parser.parse_args()
    validate_engram_group(parser, RANKS)
    if args.execution_mode:
        parser.error("this forward entry requires hardware; --sim is unsupported")
    requested_layout = (args.lm_head_tp, args.ep, args.dp, args.experts_per_rank, args.capacity)
    compiled_layout = (C.LM_HEAD_TP_SIZE, RANKS, DP_SIZE, LOCAL_EXPERTS, CAPACITY)
    if requested_layout != compiled_layout:
        parser.error("parallel sizes, expert count and capacity must match the import-time configuration")
    devices = [int(device) for device in args.device.split(",") if device]
    if len(devices) != RANKS or len(set(devices)) != RANKS:
        parser.error(f"need exactly {RANKS} distinct devices, got {devices}")
    # The standalone run replays one fixed chunk, which may start with an existing prefix.
    max_seq_len = args.max_seq_len
    if max_seq_len is None and args.start_pos is not None:
        max_seq_len = CAPACITY + max(map(max, args.start_pos))
    if (args.requests == 1 and args.query_lens is None and args.start_pos is None
            and args.replay_lens is None and not (args.compile_only or args.runtime_dir or _bench_enabled())):
        if DP_SIZE == 2:
            # Exercise both a full request and a bounded suffix in the default forward check.
            args.replay_lens = [[CAPACITY], [CAPACITY // 4]]
        elif DP_SIZE == 1 and CP_SIZE > 1:
            # Cover a nonuniform Replay split and cross-rank layer-20 redistribution.
            args.replay_lens = [[CAPACITY // 4 + 1]]
    specs = build_tensor_specs(args, dspark=True, max_seq_len=max_seq_len, check_rows=True)
    if _bench_enabled():
        specs[DSPARK_PREFILL_TENSORS.index("embedding_weight")].resident = "stacked"
    heap = prefill_forward_ring_heap(specs)
    config = dict(
        backend_type=args.backend_type, execution_mode=args.execution_mode,
        dump_passes=args.dump_passes, enable_scope_stats=args.enable_scope_stats,
        enable_chip_swimlane=args.enable_chip_swimlane, log_level=args.log_level,
        ring_heap=heap, ring_dep_pool=131072,
        distributed_config=DistributedConfig(device_ids=devices, num_sub_workers=0),
    )
    with (
        engram_projection_codegen(),
        zero_engram_window_sources(len(devices), ENGRAM_SHARD_ROWS, compile_only=args.compile_only) as sources,
    ):
        result = run(
            a5_default_runtime="host_build_graph",
            fn=l3_prefill_fwd_dspark if args.runtime_dir else l3_prefill_fwd_dspark.specialize(),
            specs=specs,
            golden_fn=None,
            config=config,
            compile_only=args.compile_only, runtime_dir=args.runtime_dir,
            window_sources=sources,
            window_memory_source=ENGRAM_STORAGE,
            persistent=True,
            reset_persistent_windows=False,
            return_tensors=True,
        )
    if result.passed and not args.compile_only:
        if WKV_BANK_SIZE == 1:
            print("[FWD] Shared WKV replay checks RoPE profiles only. Recompile to check layer identity.")
        _check_prefill_window_cache(specs, result.tensors["window_cache"])
        _check_prefill_replay_outputs(specs, result.tensors)
        print("[FWD] Target SWA cache, selected logits and drafter context KV passed.", flush=True)
        if CP_SIZE == 1 and CAPACITY == BLOCK_SIZE and PREFILL_REQUEST_CAPACITY >= 2 and args.query_lens is None and args.start_pos is None:
            _check_chunk_history_layout()
        if CP_SIZE == 1 and PREFILL_REQUEST_CAPACITY == 16 and not _bench_enabled():
            _check_encoder_heap()
    if not result.passed:
        raise SystemExit(result.error or 1)
