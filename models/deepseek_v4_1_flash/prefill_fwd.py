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
CP_SIZE = C.CP_SIZE
LOCAL_CAPACITY = 2 * ((CAPACITY + 2 * CP_SIZE - 1) // (2 * CP_SIZE))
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

from utils import make_prefill_plan, prefill_store_tail
from indexer_ops import LI_INCLUDES, _indexer_source
from config import (
    HIST_DYN, MAIN_DYN, MAP_DYN,
    FLASH as M,
    BLOCK_SIZE, B_DYN, CACHE_ROWS_DYN, CMP_BLOCKS_DYN, INDEX_BLOCKS_DYN, INDEX_POOL_BLOCKS_DYN, ORI_BLOCKS_DYN,
    Q_START_DYN, STATE_BLOCKS_DYN,
    COMPRESSED_CACHE_BYTES, STATE_CAPACITY, WINDOW_CACHE_BYTES,
    LM_HEAD_TP_SIZE, MOE_TOKENS, PREFILL_MAX_TOKENS,
    DSPARK_DRAFT_LAYERS, DSPARK_LAST_TARGET_LAYER, DSPARK_TARGET_LAYER_IDS,
)
from dspark_drafter import KV_M_TILE, WINDOW_CONTEXT_ROW_TILE, dspark_kv, dspark_proj_tiling
from prefill_cp_allgather import prefill_cp_gather_hc
from hc import hc_capture, hc_head_norm, mega_mhc, hc_post, hc_pre, zero_bf16_padding
from input_pack import gather_rows, pack_x_hc
from rope_tables import ROPE_ROWS_DYN, materialize_rope_rows, prepare_forward_rope_tables
from engram import (
    ENGRAM_STORAGE,
    add_engram_arguments, engram_projection_codegen, validate_engram_group,
    ENGRAM_K, ENGRAM_SHARD_ROWS, ENGRAM_WEIGHT_N, N_HASH_COLS,
    engram, zero_engram_window_sources,
)
from utils import paged_slots, window_metadata
from lm_head import clear_lm_head_signals, lm_head
from sample import SAMPLING_EPS, sample
from mega_moe import MX_PACKED_LANE_COLS, MX_W1_PACKED_ROWS, MX_W2_PACKED_ROWS, MX_W3_PACKED_ROWS, workspace_layout
from prefill_moe import N_LOCAL_EXPERTS as LOCAL_EXPERTS
from prefill_moe import local_active_rows, prefill_moe, replay_moe_rows
from compressor import STATE_WIDTH
from o_proj import retire_prefill_signals
from qkv_proj_rope import PREFILL_QKV_M_TILE
from prefill_swa import prefill_swa, prefill_swa_cp
from prefill_c2a_full import prefill_c2a_full, prefill_c2a_full_cp
from prefill_c1a_full import (
    prefill_c1a_full, prefill_c1a_full_cp, prefill_publish_decoder, prefill_publish_decoder_cp,
)
from prefill_c1a_reindex import prefill_c1a_reindex, prefill_c1a_reindex_cp
from prefill_c1a_reuse import prefill_c1a_reuse, prefill_c1a_reuse_cp

# Dynamic shape variables.
VOCAB_DYN = pl.dynamic("PREFILL_VOCAB_DYN")
PAGES = pl.dynamic("PREFILL_HISTORY_PAGES")
WINDOW_PAGES = pl.dynamic("PREFILL_WINDOW_PAGES")
C2A_TABLE_DYN = pl.dynamic("PREFILL_C2A_TABLE")
C1A_TABLE_DYN = pl.dynamic("PREFILL_C1A_TABLE")

# Model config
RANKS = C.EP_SIZE
D = M.hidden_size
DSPARK_MAIN_IN = DSPARK_DRAFT_LAYERS * D
DSPARK_PROJ_M_TILE, DSPARK_PROJ_MAD_N, DSPARK_PROJ_N_PAD, DSPARK_PROJ_SCALE_K = dspark_proj_tiling(CAPACITY)
DSPARK_PROJ_SINGLE_M = CAPACITY <= DSPARK_PROJ_M_TILE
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
# Compute ranges while assigning CP rows. The main_map parameter remains
# part of the Serving ABI. Only the correctness fixture reads the inverse.
@pl.jit.extern(core_type="aiv", aiv_source=_indexer_source("prefill_rows"), include_dirs=LI_INCLUDES)
def _prefill_rows(
    positions: pl.Tensor, requests: pl.Tensor, starts: pl.Tensor,
    rows: pl.Out[pl.Tensor], restore: pl.Out[pl.Tensor], ranges: pl.Out[pl.Tensor],
    count: pl.Scalar[pl.INT32], phase: pl.Scalar[pl.INDEX],
    cp_rank: pl.Scalar[pl.INT32], cp_size: pl.Scalar[pl.INT32],
) -> None:
    ...


# A replay must supply the inverse map if the saved graph checks CP rows.
_CHECK_PREFILL_RANGES = False
if _standalone_smoke and _shape_options.runtime_dir:
    from pathlib import Path

    _CHECK_PREFILL_RANGES = any(
        "_check_prefill_ranges" in config.read_text()
        for config in (Path(_shape_options.runtime_dir) / "next_levels").glob("*/kernel_config.py")
    )
elif _standalone_smoke:
    from golden.runner import _bench_enabled

    _CHECK_PREFILL_RANGES = not _bench_enabled()

if _CHECK_PREFILL_RANGES:
    @pl.jit.extern(core_type="aiv", aiv_source=_indexer_source("check_ranges"), include_dirs=LI_INCLUDES)
    def _check_prefill_ranges(
        positions: pl.Tensor, requests: pl.Tensor, pages: pl.Tensor, inverse: pl.Tensor,
        staged: pl.Tensor, restore: pl.Tensor,
        count: pl.Scalar[pl.INT32], phase: pl.Scalar[pl.INDEX],
        cp_rank: pl.Scalar[pl.INT32],
        cp_size: pl.Scalar[pl.INT32],
    ) -> None:
        ...

    @pl.jit.extern(core_type="aiv", aiv_source=_indexer_source("check_selection"), include_dirs=LI_INCLUDES)
    def _check_prefill_selection(
        staged: pl.Tensor, selected: pl.Tensor, merged: pl.Tensor,
        active: pl.Scalar[pl.INT32], offset: pl.Scalar[pl.INDEX],
    ) -> None:
        ...

    # Keep the task capture inside this smoke-only helper. A captured task in
    # an inactive branch still makes the JIT resolve the dispatch on import.
    @pl.jit.inline(auto_scope=False)
    def _check_prefill_before_reuse(
        staged: pl.Tensor, selected: pl.Tensor, merged: pl.Tensor,
        active: pl.Scalar[pl.INT32], offset: pl.Scalar[pl.INDEX], prev_ready: pl.Scalar[pl.TASK_ID],
    ):
        workers = pl.min(pl.system.available_aiv_count(), LOCAL_CAPACITY)
        with pl.spmd(workers, name_hint="check_prefill_selection", deps=[prev_ready]) as checked:
            _check_prefill_selection(staged, selected, merged, active, offset)
        return checked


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
REPLAY_STREAMS = HC_MULT + 1
REPLAY_GLOBAL_ROWS = CAPACITY if CP_SIZE > 1 else 1
REPLAY_MIX_WIDTH = HC_MULT * HC_MULT + 2 * HC_MULT
HC_WINDOW_WIDTH = REPLAY_STREAMS * D + (REPLAY_MIX_WIDTH + 15) // 16 * 16
MOE_WORKSPACE_BYTES, MOE_INPUT_PAYLOAD_OFFSET, MOE_INPUT_SCALE_OFFSET = workspace_layout(
    RANKS, LOCAL_EXPERTS, MOE_TOKENS, TOPK, D, MOE_INTER, input_rows=LOCAL_CAPACITY,
)

SMOKE_RING_HEAP_BYTES = 4 * 1024**3
DRAFT_CACHE_SENTINEL = 71
SMOKE_CHANNEL = 64
SMOKE_STEP = 1.0 / 64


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
    rope_cos: pl.Tensor[[CAPACITY, ROPE_DIM // 2], pl.FP32],
    rope_sin: pl.Tensor[[CAPACITY, ROPE_DIM // 2], pl.FP32],
    window_slots: pl.Tensor[[CAPACITY], pl.INT64],
    history_slots: pl.Tensor[[HIST_DYN], pl.INT32],
    main_slots: pl.Tensor[[MAIN_DYN], pl.INT32],
    kv_work: pl.Tensor,
    merged_work: pl.Tensor,
    q_window_indices: pl.Tensor[[LOCAL_CAPACITY, 128], pl.INT32],
    q_rope_cos: pl.Tensor[[LOCAL_CAPACITY, ROPE_DIM // 2], pl.FP32],
    q_rope_sin: pl.Tensor[[LOCAL_CAPACITY, ROPE_DIM // 2], pl.FP32],
    index_ks: pl.Tensor[[LOCAL_CAPACITY], pl.INT32],
    index_ke: pl.Tensor[[LOCAL_CAPACITY], pl.INT32],
    index_klen: pl.Tensor[[LOCAL_CAPACITY], pl.INT32],
    kv_restore_indices: pl.Tensor[[CAPACITY], pl.INT32],
    window_cache: pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8],
    compressed_cache: pl.Tensor[[CMP_BLOCKS_DYN, CACHE_ROWS_DYN, 1, COMPRESSED_CACHE_BYTES], pl.UINT8],
    token_to_req_indices: pl.Tensor[[CAPACITY], pl.INT32],
    index_cache: pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // 2], pl.UINT8],
    index_cache_scale: pl.Tensor,
    c2a_index_block_table: pl.Tensor[[B_DYN, C2A_TABLE_DYN], pl.INT32],
    c1a_index_block_table: pl.Tensor[[B_DYN, C1A_TABLE_DYN], pl.INT32],
    position_ids: pl.Tensor[[CAPACITY], pl.INT32],
    compressed_rope_cos: pl.Tensor[[CAPACITY, ROPE_DIM // 2], pl.FP32],
    compressed_rope_sin: pl.Tensor[[CAPACITY, ROPE_DIM // 2], pl.FP32],
    compressor_wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    compressor_wgate: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    query_start_loc: pl.Tensor[[Q_START_DYN], pl.INT32],
    state_block_table: pl.Tensor[[B_DYN, 1], pl.INT32],
    state_cache: pl.Tensor[[STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32],
    compressor_norm_weight: pl.Tensor[[HEAD_DIM], pl.BF16],
    compressed_slots: pl.Tensor[[CAPACITY], pl.INT64],
    index_wk: pl.Tensor[[HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ],
    index_norm_weight: pl.Tensor[[INDEX_DIM], pl.BF16],
    index_wq_b: pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN, pl.NZ],
    index_wq_b_scale: pl.Tensor[[Q_LORA // 32, INDEX_H * INDEX_DIM], pl.FP8E8M0, pl.MX_B_NN],
    index_weights_proj: pl.Tensor[[D, INDEX_H], pl.BF16, pl.NZ],
    pool_block_ids: pl.Tensor[[LOCAL_CAPACITY, INDEX_POOL_BLOCKS_DYN], pl.INT32],
    topk_indices: pl.Tensor[[LOCAL_CAPACITY, INDEX_TOPK], pl.INT32],
    output_window: pld.DistributedTensor[[PREFILL_MAX_TOKENS, D], pl.BF16],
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
):
    if not c1a_phase:
        if mode == 0:
            prefill_swa(
                wq_a, wq_a_scale, q_norm_weight, wq_b, wq_b_scale,
                wkv, wkv_scale, kv_norm_weight, attn_sink,
                wo_a, wo_a_scale, wo_b, wo_b_scale,
                history_slots, kv_work, q_window_indices,
                rope_cos, rope_sin, window_slots, num_tokens, window_cache,
                q_hidden, output,
                mhc_payload=attn_payload, mhc_scales=attn_scales,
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
                compressed_rope_cos, compressed_rope_sin, compressed_slots,
                token_to_req_indices, position_ids, query_start_loc,
                state_block_table, state_cache,
                compressed_cache, index_cache, c2a_index_block_table,
                q_hidden, output,
                topk_indices,
                mhc_payload=attn_payload, mhc_scales=attn_scales,
                index_scales=index_cache_scale, serving=True,
            )
        elif mode == 2:
            prefill_c1a_reuse(
                wq_a, wq_a_scale, q_norm_weight, wq_b, wq_b_scale,
                wkv, wkv_scale, kv_norm_weight, attn_sink,
                wo_a, wo_a_scale, wo_b, wo_b_scale,
                history_slots, kv_work, merged_work,
                rope_cos, rope_sin, window_slots, num_tokens, window_cache,
                output,
                mhc_payload=attn_payload, mhc_scales=attn_scales,
            )
            zero_bf16_padding(output, num_tokens)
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
                compressed_cache, index_cache, c1a_index_block_table,
                q_hidden, output,
                topk_indices, pool_block_ids,
                publish_compressed=False,
                mhc_payload=attn_payload, mhc_scales=attn_scales,
                index_scales=index_cache_scale, serving=True,
            )
        elif mode == 4:
            prefill_c1a_reindex(
                wq_a, wq_a_scale, q_norm_weight, wq_b, wq_b_scale,
                wkv, wkv_scale, kv_norm_weight, attn_sink,
                wo_a, wo_a_scale, wo_b, wo_b_scale,
                index_wq_b, index_wq_b_scale, index_weights_proj,
                history_slots, main_slots, kv_work, merged_work, q_window_indices,
                index_ks, index_ke, index_klen,
                pool_block_ids,
                rope_cos, rope_sin, window_slots, num_tokens, window_cache,
                index_cache, c1a_index_block_table,
                q_hidden, output,
                topk_indices,
                mhc_payload=attn_payload, mhc_scales=attn_scales,
                index_scales=index_cache_scale, serving=True,
            )
        elif mode == 5:
            # Replay MoE reads only the valid attention rows.
            prefill_c1a_reuse(
                wq_a, wq_a_scale, q_norm_weight, wq_b, wq_b_scale,
                wkv, wkv_scale, kv_norm_weight, attn_sink,
                wo_a, wo_a_scale, wo_b, wo_b_scale,
                history_slots, kv_work, merged_work,
                rope_cos, rope_sin, window_slots, num_tokens, window_cache,
                output,
                mhc_payload=attn_payload, mhc_scales=attn_scales,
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
    rope_cos: pl.Tensor[[CAPACITY, ROPE_DIM // 2], pl.FP32],
    rope_sin: pl.Tensor[[CAPACITY, ROPE_DIM // 2], pl.FP32],
    window_slots: pl.Tensor[[CAPACITY], pl.INT64],
    history_slots: pl.Tensor[[HIST_DYN], pl.INT32],
    main_slots: pl.Tensor[[MAIN_DYN], pl.INT32],
    kv_work: pl.Tensor,
    merged_work: pl.Tensor,
    q_window_indices: pl.Tensor[[LOCAL_CAPACITY, 128], pl.INT32],
    q_rope_cos: pl.Tensor[[LOCAL_CAPACITY, ROPE_DIM // 2], pl.FP32],
    q_rope_sin: pl.Tensor[[LOCAL_CAPACITY, ROPE_DIM // 2], pl.FP32],
    index_ks: pl.Tensor[[LOCAL_CAPACITY], pl.INT32],
    index_ke: pl.Tensor[[LOCAL_CAPACITY], pl.INT32],
    index_klen: pl.Tensor[[LOCAL_CAPACITY], pl.INT32],
    kv_restore_indices: pl.Tensor[[CAPACITY], pl.INT32],
    window_cache: pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8],
    compressed_cache: pl.Tensor[[CMP_BLOCKS_DYN, CACHE_ROWS_DYN, 1, COMPRESSED_CACHE_BYTES], pl.UINT8],
    token_to_req_indices: pl.Tensor[[CAPACITY], pl.INT32],
    index_cache: pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // 2], pl.UINT8],
    index_cache_scale: pl.Tensor,
    c2a_index_block_table: pl.Tensor[[B_DYN, C2A_TABLE_DYN], pl.INT32],
    c1a_index_block_table: pl.Tensor[[B_DYN, C1A_TABLE_DYN], pl.INT32],
    position_ids: pl.Tensor[[CAPACITY], pl.INT32],
    compressed_rope_cos: pl.Tensor[[CAPACITY, ROPE_DIM // 2], pl.FP32],
    compressed_rope_sin: pl.Tensor[[CAPACITY, ROPE_DIM // 2], pl.FP32],
    compressor_wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    compressor_wgate: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    query_start_loc: pl.Tensor[[Q_START_DYN], pl.INT32],
    state_block_table: pl.Tensor[[B_DYN, 1], pl.INT32],
    state_cache: pl.Tensor[[STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32],
    compressor_norm_weight: pl.Tensor[[HEAD_DIM], pl.BF16],
    compressed_slots: pl.Tensor[[CAPACITY], pl.INT64],
    index_wk: pl.Tensor[[HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ],
    index_norm_weight: pl.Tensor[[INDEX_DIM], pl.BF16],
    index_wq_b: pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN, pl.NZ],
    index_wq_b_scale: pl.Tensor[[Q_LORA // 32, INDEX_H * INDEX_DIM], pl.FP8E8M0, pl.MX_B_NN],
    index_weights_proj: pl.Tensor[[D, INDEX_H], pl.BF16, pl.NZ],
    pool_block_ids: pl.Tensor[[LOCAL_CAPACITY, INDEX_POOL_BLOCKS_DYN], pl.INT32],
    topk_indices: pl.Tensor[[LOCAL_CAPACITY, INDEX_TOPK], pl.INT32],
    output_window: pld.DistributedTensor[[PREFILL_MAX_TOKENS, D], pl.BF16],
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
                q_rope_cos, q_rope_sin, history_slots, kv_work, q_window_indices, local_tokens,
                rope_cos, rope_sin, window_slots, num_tokens, window_cache,
                output_window, output_arrived,
                kv_restore_indices, cp_group_base, cp_rank, attention_epoch,
                output,
                mhc_payload=attn_payload, mhc_scales=attn_scales,
            )
        elif mode == 1:
            _attn, window_epoch = prefill_c2a_full_cp(
                q_hidden,
                wq_a, wq_a_scale, q_norm_weight, wq_b, wq_b_scale,
                wkv, wkv_scale, kv_norm_weight, attn_sink,
                wo_a, wo_a_scale, wo_b, wo_b_scale,
                compressor_wkv, compressor_wgate, compressor_norm_weight,
                index_wk, index_norm_weight, index_wq_b, index_wq_b_scale, index_weights_proj,
                q_rope_cos, q_rope_sin, history_slots, main_slots, kv_work, merged_work, q_window_indices,
                index_ks, index_ke, index_klen, local_tokens,
                rope_cos, rope_sin, window_slots, num_tokens, window_cache,
                compressed_rope_cos, compressed_rope_sin, compressed_slots,
                token_to_req_indices, position_ids, query_start_loc,
                state_block_table, state_cache,
                compressed_cache, index_cache, c2a_index_block_table,
                output_window, output_arrived,
                kv_restore_indices, cp_group_base, cp_rank, attention_epoch,
                output,
                topk_indices,
                mhc_payload=attn_payload, mhc_scales=attn_scales,
                index_scales=index_cache_scale, serving=True,
            )
        elif mode == 2:
            prefill_c1a_reuse_cp(
                wq_a, wq_a_scale, q_norm_weight, wq_b, wq_b_scale,
                wkv, wkv_scale, kv_norm_weight, attn_sink,
                wo_a, wo_a_scale, wo_b, wo_b_scale,
                q_rope_cos, q_rope_sin, history_slots, kv_work, merged_work, local_tokens,
                rope_cos, rope_sin, window_slots, num_tokens, window_cache,
                output_window, output_arrived,
                kv_restore_indices, cp_group_base, cp_rank, attention_epoch,
                output,
                mhc_payload=attn_payload, mhc_scales=attn_scales,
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
                q_rope_cos, q_rope_sin, history_slots, main_slots, kv_work, merged_work, q_window_indices,
                index_ks, index_ke, index_klen, local_tokens,
                rope_cos, rope_sin, window_slots, num_tokens, window_cache,
                compressed_rope_cos, compressed_rope_sin, compressed_slots,
                compressed_cache, index_cache, c1a_index_block_table,
                output_window, output_arrived,
                kv_restore_indices, cp_group_base, cp_rank, attention_epoch,
                output,
                topk_indices, pool_block_ids,
                publish_compressed=False,
                mhc_payload=attn_payload, mhc_scales=attn_scales,
                index_scales=index_cache_scale, serving=True,
            )
        elif mode == 4:
            prefill_c1a_reindex_cp(
                q_hidden,
                wq_a, wq_a_scale, q_norm_weight, wq_b, wq_b_scale,
                wkv, wkv_scale, kv_norm_weight, attn_sink,
                wo_a, wo_a_scale, wo_b, wo_b_scale,
                index_wq_b, index_wq_b_scale, index_weights_proj,
                q_rope_cos, q_rope_sin, history_slots, main_slots, kv_work, merged_work, q_window_indices,
                index_ks, index_ke, index_klen,
                pool_block_ids,
                local_tokens,
                rope_cos, rope_sin, window_slots, num_tokens, window_cache,
                index_cache, c1a_index_block_table,
                output_window, output_arrived,
                kv_restore_indices, cp_group_base, cp_rank, attention_epoch,
                output,
                topk_indices,
                mhc_payload=attn_payload, mhc_scales=attn_scales,
                index_scales=index_cache_scale, serving=True,
            )
        elif mode == 5:
            prefill_c1a_reuse_cp(
                wq_a, wq_a_scale, q_norm_weight, wq_b, wq_b_scale,
                wkv, wkv_scale, kv_norm_weight, attn_sink,
                wo_a, wo_a_scale, wo_b, wo_b_scale,
                q_rope_cos, q_rope_sin, history_slots, kv_work, merged_work, local_tokens,
                rope_cos, rope_sin, window_slots, num_tokens, window_cache,
                output_window, output_arrived,
                kv_restore_indices, cp_group_base, cp_rank, attention_epoch,
                output,
                mhc_payload=attn_payload, mhc_scales=attn_scales,
            )
    return output, window_epoch


prefill_attention_entry = prefill_attention_cp if CP_SIZE > 1 else prefill_attention


@pl.jit.inline(auto_scope=False)
def prefill_replay_hc(
    previous: pl.Tensor[[LOCAL_CAPACITY, D], pl.BF16],
    residual: pl.Tensor[[LOCAL_CAPACITY, HC_MULT, D], pl.BF16],
    pre: pl.Tensor[[LOCAL_CAPACITY, HC_MULT, 1], pl.FP32],
    post: pl.Tensor[[LOCAL_CAPACITY, HC_MULT, 1], pl.FP32],
    mix: pl.Tensor[[LOCAL_CAPACITY, HC_MULT, HC_MULT], pl.FP32],
    encoder_restore: pl.Tensor[[CAPACITY], pl.INT32],
    decoder_rows: pl.Tensor[[LOCAL_CAPACITY], pl.INT32],
    replay_rows: pl.Tensor[[CAPACITY], pl.INT32],
    window: pld.DistributedTensor[[LOCAL_CAPACITY, HC_WINDOW_WIDTH], pl.FP32],
    arrived: pld.DistributedTensor[[CP_SIZE, 1], pl.INT32],
    group_base: pl.Scalar[pl.INT32],
    cp_rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    active: pl.Scalar[pl.INT32],
):
    """Compact the previous FFN output and lazy HC state before attention HC."""
    flat_pre = pl.reshape(pre, [LOCAL_CAPACITY, HC_MULT])
    flat_post = pl.reshape(post, [LOCAL_CAPACITY, HC_MULT])
    flat_mix = pl.reshape(mix, [LOCAL_CAPACITY, HC_MULT * HC_MULT])
    copied = pl.system.task_invalid()
    global_hidden = pl.create_tensor([REPLAY_GLOBAL_ROWS, REPLAY_STREAMS, D], dtype=pl.FP32)
    global_mix = pl.create_tensor([REPLAY_GLOBAL_ROWS, REPLAY_MIX_WIDTH], dtype=pl.FP32)
    if CP_SIZE > 1:
        local_hidden = pl.create_tensor([LOCAL_CAPACITY, REPLAY_STREAMS, D], dtype=pl.FP32)
        local_mix = pl.create_tensor([LOCAL_CAPACITY, REPLAY_MIX_WIDTH], dtype=pl.FP32)
        pack_workers = pl.min(pl.min(LOCAL_CAPACITY, 32), pl.system.available_aiv_count())
        with pl.spmd(pack_workers, name_hint="prefill_replay_pack") as hidden_packed:
            worker = pl.tile.get_block_idx()
            for row in pl.range(worker, LOCAL_CAPACITY, pack_workers):
                previous_row = pl.reshape(previous[row:row + 1, :], [1, 1, D])
                local_hidden[row:row + 1, 0:1, :] = pl.cast(previous_row, pl.FP32)
                for stream in pl.range(HC_MULT):
                    residual_stream = residual[row:row + 1, stream:stream + 1, :]
                    local_hidden[row:row + 1, stream + 1:stream + 2, :] = pl.cast(residual_stream, pl.FP32)
        with pl.spmd(1, name_hint="prefill_replay_pack_mix") as mix_packed:
            pl.system.cacheinvalid()
            writer = pl.tile.get_block_idx()
            for row in pl.range(writer, LOCAL_CAPACITY):
                for stream in pl.range(HC_MULT):
                    pl.write(local_mix, [row, stream], pl.read(flat_pre, [row, stream]))
                    pl.write(local_mix, [row, HC_MULT + stream], pl.read(flat_post, [row, stream]))
                for item in pl.range(HC_MULT * HC_MULT):
                    pl.write(local_mix, [row, 2 * HC_MULT + item], pl.read(flat_mix, [row, item]))
        packed = pl.system.task_dummy(deps=[hidden_packed, mix_packed])
        copied = prefill_cp_gather_hc(
            local_hidden, local_mix, encoder_restore, global_hidden, global_mix,
            window, arrived, group_base, cp_rank, epoch, packed,
            pl.system.task_invalid(),
            group_size=CP_SIZE, streams=REPLAY_STREAMS, mix_width=REPLAY_MIX_WIDTH, cast_hidden=False,
        )

    replay_previous = pl.create_tensor([LOCAL_CAPACITY, D], dtype=pl.BF16)
    replay_residual = pl.create_tensor([LOCAL_CAPACITY, HC_MULT, D], dtype=pl.BF16)
    replay_pre = pl.create_tensor([LOCAL_CAPACITY, HC_MULT], dtype=pl.FP32)
    replay_post = pl.create_tensor([LOCAL_CAPACITY, HC_MULT], dtype=pl.FP32)
    replay_mix = pl.create_tensor([LOCAL_CAPACITY, HC_MULT * HC_MULT], dtype=pl.FP32)
    if active > 0:
        workers = pl.min(active, pl.min(32, pl.system.available_aiv_count()))
        with pl.spmd(workers, name_hint="prefill_replay_hidden", deps=[copied]):
            worker = pl.tile.get_block_idx()
            for row in pl.range(worker, active, workers):
                decoder_row = pl.read(decoder_rows, [row])
                source = pl.read(replay_rows, [decoder_row])
                if CP_SIZE > 1:
                    restored_row = pl.reshape(global_hidden[source:source + 1, 0:1, :], [1, D])
                    replay_previous[row:row + 1, :] = pl.cast(restored_row, pl.BF16, mode="rint")
                    for stream in pl.range(HC_MULT):
                        restored_stream = global_hidden[source:source + 1, stream + 1:stream + 2, :]
                        replay_residual[row:row + 1, stream:stream + 1, :] = pl.cast(restored_stream, pl.BF16, mode="rint")
                else:
                    replay_previous[row:row + 1, :] = previous[source:source + 1, :]
                    for stream in pl.range(HC_MULT):
                        replay_residual[row:row + 1, stream:stream + 1, :] = residual[source:source + 1, stream:stream + 1, :]
        with pl.spmd(1, name_hint="prefill_replay_mix", deps=[copied]):
            pl.system.cacheinvalid()
            writer = pl.tile.get_block_idx()
            for row in pl.range(writer, active):
                decoder_row = pl.read(decoder_rows, [row])
                source = pl.read(replay_rows, [decoder_row])
                for stream in pl.range(HC_MULT):
                    if CP_SIZE > 1:
                        pl.write(replay_pre, [row, stream], pl.read(global_mix, [source, stream]))
                        pl.write(replay_post, [row, stream], pl.read(global_mix, [source, HC_MULT + stream]))
                    else:
                        pl.write(replay_pre, [row, stream], pl.read(flat_pre, [source, stream]))
                        pl.write(replay_post, [row, stream], pl.read(flat_post, [source, stream]))
                for item in pl.range(HC_MULT * HC_MULT):
                    if CP_SIZE > 1:
                        pl.write(replay_mix, [row, item], pl.read(global_mix, [source, 2 * HC_MULT + item]))
                    else:
                        pl.write(replay_mix, [row, item], pl.read(flat_mix, [source, item]))
    compact_pre = pl.reshape(replay_pre, [LOCAL_CAPACITY, HC_MULT, 1])
    compact_post = pl.reshape(replay_post, [LOCAL_CAPACITY, HC_MULT, 1])
    compact_mix = pl.reshape(replay_mix, [LOCAL_CAPACITY, HC_MULT, HC_MULT])
    return replay_previous, replay_residual, compact_pre, compact_post, compact_mix


@pl.jit.inline(auto_scope=False)
def prefill_fwd(
    embedding_weight: pl.Tensor[[VOCAB_DYN, D], pl.BF16],
    engram_ids: pl.Tensor[[2 * CAPACITY * N_HASH_COLS, 1], pl.INT32],
    engram_scales: pld.DistributedTensor[[2 * ENGRAM_SHARD_ROWS, 8], pl.UINT8],
    engram_payload: pld.DistributedTensor[[2 * ENGRAM_SHARD_ROWS, 256], pl.UINT8],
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
    c1a_compressed_slots: pl.Tensor[[CAPACITY], pl.INT64],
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
    x_hc_out: pl.Out[pl.Tensor[[CAPACITY, HC_MULT, D], pl.BF16]],
    pre_mix_out: pl.Out[pl.Tensor[[CAPACITY, HC_MULT], pl.FP32]],
    dspark_target_hidden: pl.Out[pl.Tensor[[CAPACITY, DSPARK_MAIN_IN], pl.BF16]],
    logits: pl.Out[pl.Tensor[[PREFILL_LOGIT_ROWS, VOCAB], pl.FP32]],
    sampled_ids: pl.Out[pl.Tensor[[B_DYN, 8], pl.INT32]],
    moe_workspace: pld.DistributedTensor,
    attention_window: pld.DistributedTensor[[C.PREFILL_MAX_TOKENS, D], pl.BF16],
    attention_arrived: pld.DistributedTensor[[CP_SIZE, 1], pl.INT32],
    hc_window: pld.DistributedTensor[[LOCAL_CAPACITY, HC_WINDOW_WIDTH], pl.FP32],
    hc_arrived: pld.DistributedTensor[[CP_SIZE, 1], pl.INT32],
    head_hidden: pld.DistributedTensor[[LM_HEAD_TP_SIZE * PREFILL_LOGIT_ROWS, D], pl.BF16],
    head_hidden_done: pld.DistributedTensor[[C.LM_HEAD_TP_SIZE, 1], pl.INT32],
    head_logits: pld.DistributedTensor[[PREFILL_LOGIT_ROWS, VOCAB], pl.BF16],
    head_logits_done: pld.DistributedTensor[[C.LM_HEAD_TP_SIZE, 1], pl.INT32],
    rank: pl.Scalar[pl.INT32],
):
    """Run both CED stages and retire communication signals after the decoder."""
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

    rope_cos = pl.create_tensor([3, CAPACITY, 32], dtype=pl.FP32)
    rope_sin = pl.create_tensor([3, CAPACITY, 32], dtype=pl.FP32)
    encoder_count = pl.read(counts, [rank, 0])
    decoder_count = pl.read(counts, [rank, 1])
    materialize_rope_rows(
        freqs_cos[0], freqs_sin[0], position_ids[0], encoder_count, rope_cos[0], rope_sin[0], False,
        worker_limit=32,
    )
    materialize_rope_rows(
        freqs_cos[1], freqs_sin[1], position_ids[0], encoder_count, rope_cos[1], rope_sin[1], False,
        worker_limit=32,
    )
    materialize_rope_rows(
        freqs_cos[1], freqs_sin[1], position_ids[1], decoder_count, rope_cos[2], rope_sin[2], False,
        worker_limit=32,
    )

    compressed_cos = pl.create_tensor([CAPACITY, 32], dtype=pl.FP32)
    compressed_sin = pl.create_tensor([CAPACITY, 32], dtype=pl.FP32)
    materialize_rope_rows(
        freqs_cos[1], freqs_sin[1], position_ids[0], encoder_count, compressed_cos, compressed_sin, True,
        worker_limit=32,
    )

    q_rows = pl.create_tensor([2, LOCAL_CAPACITY], dtype=pl.INT32)
    restore_indices = pl.create_tensor([2, CAPACITY], dtype=pl.INT32)
    q_rope_cos = pl.create_tensor([3, LOCAL_CAPACITY, 32], dtype=pl.FP32)
    q_rope_sin = pl.create_tensor([3, LOCAL_CAPACITY, 32], dtype=pl.FP32)
    q_window_indices = pl.create_tensor([2, LOCAL_CAPACITY, 128], dtype=pl.INT32)
    q_index_metadata = pl.create_tensor([2, 3, LOCAL_CAPACITY], dtype=pl.INT32)
    for stage_index in pl.range(2):
        count = encoder_count
        if stage_index == 1:
            count = decoder_count
        cp_rank = rank % CP_SIZE
        requests = token_to_req_indices[stage_index]
        rows = q_rows[stage_index]
        staged = q_index_metadata[stage_index]
        restore = restore_indices[stage_index]
        workers = pl.min(pl.system.available_aiv_count(), (CAPACITY + 255) // 256)
        with pl.spmd(workers, name_hint="prefill_cp_rows") as rows_ready:
            _prefill_rows(
                position_ids, requests, query_start_loc, rows, restore, staged,
                count, stage_index, cp_rank, pl.const(CP_SIZE, pl.INT32),
            )
        if _CHECK_PREFILL_RANGES:
            positions = position_ids[stage_index]
            if stage_index == 0:
                inverse = main_map[0, 0]
                with pl.spmd(1, name_hint="check_prefill_ranges", deps=[rows_ready]):
                    _check_prefill_ranges(
                        positions, requests, c2a_index_block_table, inverse, staged, restore,
                        count, stage_index, cp_rank, pl.const(CP_SIZE, pl.INT32),
                    )
            else:
                inverse = main_map[1, 1]
                with pl.spmd(1, name_hint="check_prefill_ranges", deps=[rows_ready]):
                    _check_prefill_ranges(
                        positions, requests, c1a_index_block_table, inverse, staged, restore,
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
        rope_slot = stage_index + 1
        gather_rows(
            rope_cos[rope_slot], q_rows[stage_index], q_rope_cos[rope_slot],
            rows_ready, column_tile=32, refresh_row_ids=False,
            dtype=pl.FP32,
        )
        gather_rows(
            rope_sin[rope_slot], q_rows[stage_index], q_rope_sin[rope_slot],
            rows_ready, column_tile=32, refresh_row_ids=False,
            dtype=pl.FP32,
        )
        if stage_index == 0:
            gather_rows(rope_cos[0], q_rows[0], q_rope_cos[0], rows_ready, column_tile=32, refresh_row_ids=False, dtype=pl.FP32)
            gather_rows(rope_sin[0], q_rows[0], q_rope_sin[0], rows_ready, column_tile=32, refresh_row_ids=False, dtype=pl.FP32)

    pack_x_hc(embedding_ids, embedding_weight, x_hc_out, hidden_tile=D)
    gather_ready = pl.system.task_dummy(deps=[])
    gather_rows(initial_pre, identity_rows, pre_mix_out, gather_ready, column_tile=16, refresh_row_ids=False, dtype=pl.FP32)

    topk_indices = pl.create_tensor([LOCAL_CAPACITY, INDEX_TOPK], dtype=pl.INT32)
    # DeepInfer's fixed 2048-block pool width is shared by every layer and query chunk.
    pool_block_ids = pl.create_tensor([LOCAL_CAPACITY, INDEX_POOL_BLOCKS], dtype=pl.INT32)

    q_hidden = pl.create_tensor([LOCAL_CAPACITY, D], dtype=pl.BF16)
    kv_hidden = pl.create_tensor([CAPACITY, D], dtype=pl.BF16)
    attn_output = pl.create_tensor([LOCAL_CAPACITY, D], dtype=pl.BF16)
    attn_residual = pl.create_tensor([LOCAL_CAPACITY, HC_MULT, D], dtype=pl.BF16)
    attn_pre = pl.create_tensor([LOCAL_CAPACITY, HC_MULT, 1], dtype=pl.FP32)
    attn_post = pl.create_tensor([LOCAL_CAPACITY, HC_MULT, 1], dtype=pl.FP32)
    attn_mix = pl.create_tensor([LOCAL_CAPACITY, HC_MULT, HC_MULT], dtype=pl.FP32)
    moe_output = pl.create_tensor([LOCAL_CAPACITY, D], dtype=pl.BF16)
    moe_residual = pl.create_tensor([LOCAL_CAPACITY, HC_MULT, D], dtype=pl.BF16)
    moe_pre = pl.create_tensor([LOCAL_CAPACITY, HC_MULT, 1], dtype=pl.FP32)
    moe_post = pl.create_tensor([LOCAL_CAPACITY, HC_MULT, 1], dtype=pl.FP32)
    moe_mix = pl.create_tensor([LOCAL_CAPACITY, HC_MULT, HC_MULT], dtype=pl.FP32)
    moe_ready = pl.system.task_dummy(deps=[])
    cp_tap_ready = pl.system.task_invalid()
    # Keep the last collective epoch alive across per-layer attention scopes.
    last_attention_epoch = pl.array.create(1, pl.INT32)
    last_attention_epoch[0] = 0
    hc_epoch = 0
    history_pages = pl.tensor.dim(compressed_cache, 1)
    c1a_cache_units = compressed_cache[3:5, :history_pages]
    c1a_cache = pl.reshape(c1a_cache_units, [history_pages, 128, 1, COMPRESSED_CACHE_BYTES])
    c1a_index_units = index_cache[3:5]
    c1a_index = pl.reshape(c1a_index_units, [history_pages, 128, 1, 64])
    c1a_scale_units = index_scales[3:5]
    c1a_scale = pl.reshape(c1a_scale_units, [history_pages, 128, 1, 4])

    kv_work = pl.create_tensor([pl.tensor.dim(history_slots, 1) + CAPACITY + pl.tensor.dim(main_slots, 2), HEAD_DIM], dtype=pl.BF16)
    merged_work = pl.create_tensor([LOCAL_CAPACITY, 640], dtype=pl.INT32)
    cp_group_base = rank // CP_SIZE * CP_SIZE
    cp_rank = rank % CP_SIZE
    local_encoder_active = local_active_rows(encoder_count, cp_rank)
    local_decoder_active = local_active_rows(decoder_count, cp_rank)
    replay_rows_ep = replay_moe_rows(counts)
    for layer in pl.range(N_LAYERS):
        prev_ready = pl.system.task_invalid()
        stage = layer // 20
        active = encoder_count
        local_active = local_encoder_active
        moe_rows = pl.cast(LOCAL_CAPACITY, pl.INT32)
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
        if layer == 0 or layer == 1 or layer == 14:
            boundary_ready = gather_ready
            if layer != 0:
                post_deps = pl.array.create(2, pl.TASK_ID)
                post_deps[0] = moe_ready
                post_pre = pl.reshape(moe_pre, [LOCAL_CAPACITY, HC_MULT])
                if CP_SIZE > 1:
                    post_hidden = pl.create_tensor([LOCAL_CAPACITY, HC_MULT, D], dtype=pl.BF16)
                    hc_post(moe_output, moe_residual, moe_post, moe_mix, post_hidden, D // 2, post_deps, 1)
                    hc_epoch = hc_epoch + 1
                    boundary_ready = prefill_cp_gather_hc(
                        post_hidden, post_pre, restore_indices[0], x_hc_out, pre_mix_out,
                        hc_window, hc_arrived, cp_group_base, cp_rank, hc_epoch, moe_ready,
                        pl.system.task_invalid(),
                        group_size=CP_SIZE, streams=HC_MULT, mix_width=HC_MULT, cast_hidden=True,
                    )
                else:
                    hc_post(moe_output, moe_residual, moe_post, moe_mix, x_hc_out, D // 2, post_deps, 1)
                    gather_rows(post_pre, identity_rows, pre_mix_out, moe_ready, column_tile=16, refresh_row_ids=False, dtype=pl.FP32)
                    boundary_ready = moe_ready
                engram_slot = layer // 14
                engram_scale_offset = engram_slot * (ENGRAM_K // 32)
                layer_engram_scale = engram_wkv_scale[engram_scale_offset : engram_scale_offset + ENGRAM_K // 32]
                engram(
                    engram_ids, engram_payload, engram_scales, engram_slot, ENGRAM_SHARD_ROWS,
                    engram_wkv[engram_slot], layer_engram_scale, engram_weight[engram_slot],
                    x_hc_out, x_hc_out, mask_zero_rows=True,
                )
            local_pre = pl.create_tensor([LOCAL_CAPACITY, HC_MULT], dtype=pl.FP32)
            boundary_flat = pl.reshape(x_hc_out, [CAPACITY, HC_DIM])
            local_flat = pl.reshape(attn_residual, [LOCAL_CAPACITY, HC_DIM])
            gather_rows(boundary_flat, q_rows[0], local_flat, boundary_ready, column_tile=D, refresh_row_ids=False, dtype=pl.BF16)
            gather_rows(pre_mix_out, q_rows[0], local_pre, boundary_ready, column_tile=16, refresh_row_ids=False, dtype=pl.FP32)
            hc_pre(
                attn_residual, local_pre, layer_attn_fn, layer_attn_scale, layer_attn_base, layer_attn_norm,
                attn_pre, attn_post, attn_mix, q_hidden, attn_payload, attn_scales,
                HC_PRE_ROW_TILE,
            )
        else:
            mhc_previous = moe_output
            mhc_residual = moe_residual
            mhc_pre = moe_pre
            mhc_post = moe_post
            mhc_mix = moe_mix
            if layer == 20:
                # Publish compressed KV from the full encoder rows.
                encoder_hidden = pl.create_tensor([LOCAL_CAPACITY, D], dtype=pl.BF16)
                if local_encoder_active > 0:
                    with pl.graph("prefill_encoder_mhc"):
                        mega_mhc(
                            moe_output[:local_encoder_active, :], moe_residual, moe_pre, moe_post, moe_mix,
                            layer_attn_fn, layer_attn_scale, layer_attn_base, layer_attn_norm,
                            attn_residual, attn_pre, attn_post, attn_mix, encoder_hidden,
                            attn_payload, attn_scales,
                        )
                if CP_SIZE > 1:
                    _encoder_ready, _encoder_read = prefill_publish_decoder_cp(
                        encoder_hidden, c1a_compressor_wkv, layer_compressor_norm, layer_index_wk, layer_index_norm,
                        rope_cos[1], rope_sin[1], c1a_compressed_slots, c1a_cache, c1a_index,
                        local_encoder_active, encoder_count, attention_window, attention_arrived, restore_indices[0],
                        cp_group_base, cp_rank, attention_epoch,
                        index_scales=c1a_scale, serving=True,
                    )
                    attention_epoch = pl.cast(attention_epoch + 1, pl.INT32)
                else:
                    _encoder_ready = prefill_publish_decoder(
                        encoder_hidden, c1a_compressor_wkv, layer_compressor_norm, layer_index_wk, layer_index_norm,
                        rope_cos[1], rope_sin[1], c1a_compressed_slots, c1a_cache, c1a_index, encoder_count,
                        index_scales=c1a_scale, serving=True,
                    )
                hc_epoch = hc_epoch + 1
                mhc_previous, mhc_residual, mhc_pre, mhc_post, mhc_mix = prefill_replay_hc(
                    moe_output, moe_residual, moe_pre, moe_post, moe_mix,
                    restore_indices[0], q_rows[1], replay_rows, hc_window, hc_arrived,
                    cp_group_base, cp_rank, hc_epoch, local_active,
                )

            if local_active > 0:
                # Per-layer graph boundaries reuse A5 calendar notification counters.
                with pl.graph("prefill_mega_mhc"):
                    mega_mhc(
                        mhc_previous[:local_active, :], mhc_residual, mhc_pre, mhc_post, mhc_mix,
                        layer_attn_fn, layer_attn_scale, layer_attn_base, layer_attn_norm,
                        attn_residual, attn_pre, attn_post, attn_mix, q_hidden,
                        attn_payload, attn_scales,
                    )

        if DSPARK_TARGET_LAYER_IDS[0] <= layer and layer <= DSPARK_LAST_TARGET_LAYER:
            target_column = pl.cast((layer - DSPARK_TARGET_LAYER_IDS[0]) * D, pl.INT32)
            if CP_SIZE > 1:
                hc_epoch = hc_epoch + 1
                tap_mix = pl.reshape(attn_pre, [LOCAL_CAPACITY, HC_MULT])
                cp_tap_ready = prefill_cp_gather_hc(
                    attn_residual, tap_mix, restore_indices[stage], x_hc_out, pre_mix_out,
                    hc_window, hc_arrived, cp_group_base, cp_rank, hc_epoch, moe_ready,
                    cp_tap_ready,
                    group_size=CP_SIZE, streams=HC_MULT, mix_width=HC_MULT, cast_hidden=True,
                )
                # The all-cluster MoE launch must leave room for the peer CP tap to publish.
                prev_ready = cp_tap_ready
                restored_residual = pl.reshape(x_hc_out, [CAPACITY, HC_DIM])
                hc_capture(restored_residual, dspark_target_hidden, active, target_column)
            else:
                local_residual = pl.reshape(attn_residual, [CAPACITY, HC_DIM])
                hc_capture(local_residual, dspark_target_hidden, active, target_column)

        if _CHECK_PREFILL_RANGES:
            # Retain the check's task ID across the attention scope.
            smoke_ready = pl.array.create(1, pl.TASK_ID)
            smoke_ready[0] = prev_ready
        with pl.scope():
            mode = 0
            rope_slot = 0
            if layer >= 20:
                rope_slot = 2
                mode = 5
                if layer == 20:
                    mode = 3
                elif layer % 4 == 0:
                    mode = 4
            elif layer >= 2:
                rope_slot = 1
                mode = 2
                if (layer - 2) % 6 == 0:
                    mode = 1

            if layer >= 20:
                _attn, window_epoch = prefill_attention_entry(
                    q_hidden,
                    layer_wq_a, layer_wq_a_scale, layer_q_norm, layer_wq_b, layer_wq_b_scale,
                    layer_wkv, layer_wkv_scale, layer_kv_norm, layer_attn_sink,
                    layer_wo_a, layer_wo_a_scale, layer_wo_b, layer_wo_b_scale,
                    rope_cos[rope_slot], rope_sin[rope_slot], window_slots[stage], history_slots[stage],
                    main_slots[stage, 1], kv_work, merged_work, q_window_indices[stage],
                    q_rope_cos[rope_slot], q_rope_sin[rope_slot],
                    q_index_metadata[stage, 0], q_index_metadata[stage, 1], q_index_metadata[stage, 2],
                    restore_indices[stage], window_cache[layer], c1a_cache, token_to_req_indices[stage],
                    c1a_index, c1a_scale, c2a_index_block_table, c1a_index_block_table,
                    position_ids[stage], rope_cos[1], rope_sin[1],
                    c1a_compressor_wkv, layer_compressor_wgate,
                    query_start_loc[stage], state_block_table, state_cache[c2a_source], layer_compressor_norm,
                    c1a_compressed_slots, layer_index_wk, layer_index_norm, layer_index_wq_b, layer_index_wq_b_scale,
                    layer_index_weights, pool_block_ids, topk_indices,
                    attention_window, attention_arrived,
                    attn_output,
                    local_active, cp_group_base, cp_rank, active, attention_epoch, mode,
                    c1a_phase=True, attn_payload=attn_payload, attn_scales=attn_scales,
                )
            else:
                _attn, window_epoch = prefill_attention_entry(
                    q_hidden,
                    layer_wq_a, layer_wq_a_scale, layer_q_norm, layer_wq_b, layer_wq_b_scale,
                    layer_wkv, layer_wkv_scale, layer_kv_norm, layer_attn_sink,
                    layer_wo_a, layer_wo_a_scale, layer_wo_b, layer_wo_b_scale,
                    rope_cos[rope_slot], rope_sin[rope_slot], window_slots[stage], history_slots[stage],
                    main_slots[stage, 0], kv_work, merged_work, q_window_indices[stage],
                    q_rope_cos[rope_slot], q_rope_sin[rope_slot],
                    q_index_metadata[stage, 0], q_index_metadata[stage, 1], q_index_metadata[stage, 2],
                    restore_indices[stage], window_cache[layer], compressed_cache[c2a_source],
                    token_to_req_indices[stage],
                    index_cache[c2a_source], index_scales[c2a_source], c2a_index_block_table, c1a_index_block_table,
                    position_ids[stage], compressed_cos, compressed_sin,
                    layer_compressor_wkv, layer_compressor_wgate,
                    query_start_loc[stage], state_block_table, state_cache[c2a_source], layer_compressor_norm,
                    c2a_compressed_slots, layer_index_wk, layer_index_norm, layer_index_wq_b, layer_index_wq_b_scale,
                    layer_index_weights, pool_block_ids, topk_indices,
                    attention_window, attention_arrived,
                    attn_output,
                    local_active, cp_group_base, cp_rank, active, attention_epoch, mode,
                    c1a_phase=False, attn_payload=attn_payload, attn_scales=attn_scales,
                )
            last_attention_epoch[0] = window_epoch
            if _CHECK_PREFILL_RANGES:
                if mode == 1 or mode == 3 or mode == 4:
                    # The HC marker alone cannot distinguish different attended sets.
                    # Check both the selector output and what FlashMLA actually reads.
                    selection_ranges = q_index_metadata[stage]
                    offset = pl.tensor.dim(history_slots, 1) + active
                    checked = _check_prefill_before_reuse(
                        selection_ranges, topk_indices, merged_work, local_active, offset, prev_ready,
                    )
                    smoke_ready[0] = checked

        if _CHECK_PREFILL_RANGES:
            prev_ready = smoke_ready[0]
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

    if decoder_count < CAPACITY:
        padding_workers = pl.min(CAPACITY - decoder_count, pl.system.available_aiv_count())
        with pl.spmd(padding_workers, name_hint="prefill_capture_padding"):
            worker = pl.tile.get_block_idx()
            zero = pl.full([1, DSPARK_MAIN_IN], dtype=pl.BF16, value=0.0)
            for row in pl.range(decoder_count + worker, CAPACITY, padding_workers):
                dspark_target_hidden[row:row + 1, :] = zero

    final_local = pl.create_tensor([LOCAL_CAPACITY, HC_MULT, D], dtype=pl.BF16)
    final_deps = pl.array.create(2, pl.TASK_ID)
    final_deps[0] = moe_ready
    hc_post(moe_output, moe_residual, moe_post, moe_mix, final_local, D // 2, final_deps, 1)
    final_local_pre = pl.reshape(moe_pre, [LOCAL_CAPACITY, HC_MULT])
    if CP_SIZE > 1:
        hc_finished = prefill_cp_gather_hc(
            final_local, final_local_pre, restore_indices[1], x_hc_out, pre_mix_out,
            hc_window, hc_arrived, cp_group_base, cp_rank, hc_epoch + 1, moe_ready,
            cp_tap_ready,
            group_size=CP_SIZE, streams=HC_MULT, mix_width=HC_MULT, cast_hidden=True,
        )
    else:
        source_hidden = pl.reshape(final_local, [CAPACITY, HC_DIM])
        output_hidden = pl.reshape(x_hc_out, [CAPACITY, HC_DIM])
        # Decoder restore IDs are the identity on live rows and -1 on skipped MoE rows.
        decoder_rows = restore_indices[1]
        gather_rows(source_hidden, decoder_rows, output_hidden, moe_ready, column_tile=D, refresh_row_ids=False, dtype=pl.BF16)
        gather_rows(final_local_pre, decoder_rows, pre_mix_out, moe_ready, column_tile=16, refresh_row_ids=False, dtype=pl.FP32)
    if CP_SIZE > 1:
        retire_prefill_signals(
            x_hc_out, attention_arrived,
            cp_group_base, cp_rank, group_size=CP_SIZE, projected=False,
        )
        retire_prefill_signals(
            x_hc_out, hc_arrived,
            cp_group_base, cp_rank, group_size=CP_SIZE, projected=False,
        )

    head_rows = CAPACITY
    head_normalized = pl.create_tensor([head_rows, D], dtype=pl.BF16)
    # Use a pl.graph phase boundary so A5 HBG calendar training skips the O(N^2)
    # whole-calendar barrier-cut solver on 20k-task 4K prefill graphs.
    with pl.graph("prefill_head_norm"):
        hc_head_norm(x_hc_out, pre_mix_out, final_norm_weight, head_normalized, worker_limit=64)
    lm_head(
        head_normalized, lm_head_weight, logit_rows, logits,
        head_hidden, head_hidden_done, head_logits, head_logits_done,
        rank, PREFILL_LOGIT_ROWS,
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
    engram_scales: pld.DistributedTensor[[2 * ENGRAM_SHARD_ROWS, 8], pl.UINT8],
    engram_payload: pld.DistributedTensor[[2 * ENGRAM_SHARD_ROWS, 256], pl.UINT8],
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
    c1a_compressed_slots: pl.Tensor[[CAPACITY], pl.INT64],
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
    attention_window: pld.DistributedTensor[[C.PREFILL_MAX_TOKENS, D], pl.BF16],
    attention_arrived: pld.DistributedTensor[[CP_SIZE, 1], pl.INT32],
    hc_window: pld.DistributedTensor[[LOCAL_CAPACITY, HC_WINDOW_WIDTH], pl.FP32],
    hc_arrived: pld.DistributedTensor[[CP_SIZE, 1], pl.INT32],
    head_hidden: pld.DistributedTensor[[LM_HEAD_TP_SIZE * PREFILL_LOGIT_ROWS, D], pl.BF16],
    head_hidden_done: pld.DistributedTensor[[C.LM_HEAD_TP_SIZE, 1], pl.INT32],
    head_logits: pld.DistributedTensor[[PREFILL_LOGIT_ROWS, VOCAB], pl.BF16],
    head_logits_done: pld.DistributedTensor[[C.LM_HEAD_TP_SIZE, 1], pl.INT32],
    window_cache: pl.InOut[pl.Tensor[[40, WINDOW_PAGES, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    compressed_cache: pl.InOut[pl.Tensor[[5, PAGES, 64, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]],
    index_cache: pl.InOut[pl.Tensor[[5, PAGES, 64, 1, 64], pl.UINT8]],
    index_scales: pl.InOut[pl.Tensor[[5, PAGES, 64, 1, 4], pl.FP8E8M0]],
    state_cache: pl.InOut[pl.Tensor[[3, STATE_BLOCKS_DYN, C.STATE_CAPACITY, STATE_WIDTH], pl.FP32]],
    x_hc_out: pl.Out[pl.Tensor[[CAPACITY, HC_MULT, D], pl.BF16]],
    pre_mix_out: pl.Out[pl.Tensor[[CAPACITY, HC_MULT], pl.FP32]],
    dspark_target_hidden: pl.Out[pl.Tensor[[CAPACITY, DSPARK_MAIN_IN], pl.BF16]],
    logits: pl.Out[pl.Tensor[[PREFILL_LOGIT_ROWS, VOCAB], pl.FP32]],
    sampled_ids: pl.Out[pl.Tensor[[B_DYN, 8], pl.INT32]],
    rank: pl.Scalar[pl.INT32],
) -> None:
    prefill_fwd(
        embedding_weight,
        engram_ids, engram_scales, engram_payload,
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
        x_hc_out, pre_mix_out, dspark_target_hidden,
        logits, sampled_ids,
        moe_workspace,
        attention_window, attention_arrived, hc_window, hc_arrived,
        head_hidden, head_hidden_done, head_logits, head_logits_done,
        rank,
    )


@pl.jit.host
def l3_prefill_fwd(
    embedding_weight: pl.Tensor[[RANKS, VOCAB_DYN, D], pl.BF16],
    engram_ids: pl.Tensor[[RANKS, 2 * CAPACITY * N_HASH_COLS, 1], pl.INT32],
    engram_scales: pld.DistributedTensor[[2 * ENGRAM_SHARD_ROWS, 8], pl.UINT8],
    engram_payload: pld.DistributedTensor[[2 * ENGRAM_SHARD_ROWS, 256], pl.UINT8],
    engram_wkv: pl.Tensor[[RANKS, 2, ENGRAM_K, ENGRAM_WEIGHT_N], pl.FP8E4M3FN],
    engram_wkv_scale: pl.Tensor[[RANKS, 2 * (ENGRAM_K // 32), ENGRAM_WEIGHT_N], pl.FP8E8M0],
    engram_weight: pl.Tensor[[RANKS, 2, HC_MULT, D], pl.FP32],
    embedding_ids: pl.Tensor[[RANKS, CAPACITY], pl.INT64],
    initial_pre: pl.Tensor[[RANKS, CAPACITY, HC_MULT], pl.FP32],
    identity_rows: pl.Tensor[[RANKS, CAPACITY], pl.INT32],
    hc_attn_fn: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * 3], pl.FP32],
    hc_attn_base: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * D], pl.BF16],
    wq_a: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE, D, Q_LORA], pl.FP8E4M3FN],
    wq_a_scale: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * (D // MX_GROUP), Q_LORA], pl.FP8E8M0],
    q_norm_weight: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE, Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN],
    wq_b_scale: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * (Q_LORA // MX_GROUP), LOCAL_H * HEAD_DIM], pl.FP8E8M0],
    wkv: pl.Tensor[[RANKS, WKV_BANK_SIZE, D, HEAD_DIM], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * (D // MX_GROUP), HEAD_DIM], pl.FP8E8M0],
    kv_norm_weight: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], pl.INT16],
    wo_b: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE, D, LOCAL_O_WIDTH], pl.FP8E4M3FN],
    wo_b_scale: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * (LOCAL_O_WIDTH // 64), D], pl.INT16],
    c2a_compressor_wkv: pl.Tensor[[RANKS, C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16],
    c2a_compressor_wgate: pl.Tensor[[RANKS, C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16],
    c1a_compressor_wkv: pl.Tensor[[RANKS, D, HEAD_DIM], pl.BF16],
    compressor_norm_weight: pl.Tensor[[RANKS, KV_SOURCE_COUNT * HEAD_DIM], pl.BF16],
    index_wk: pl.Tensor[[RANKS, INDEX_SOURCE_COUNT, HEAD_DIM, INDEX_DIM], pl.BF16],
    index_norm_weight: pl.Tensor[[RANKS, INDEX_SOURCE_COUNT * INDEX_DIM], pl.BF16],
    index_wq_b: pl.Tensor[[RANKS, INDEX_SOURCE_COUNT, Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN],
    index_wq_b_scale: pl.Tensor[[RANKS, INDEX_SOURCE_COUNT * (Q_LORA // MX_GROUP), INDEX_H * INDEX_DIM], pl.FP8E8M0],
    index_weights_proj: pl.Tensor[[RANKS, INDEX_SOURCE_COUNT, D, INDEX_H], pl.BF16],
    hc_ffn_fn: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * 3], pl.FP32],
    hc_ffn_base: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * MIX_HC], pl.FP32],
    ffn_norm_weight: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * D], pl.BF16],
    gate_weight: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * N_EXPERTS, D], pl.BF16],
    correction_bias: pl.Tensor[[RANKS, FWD_BIAS_SIZE], pl.FP32],
    routed_w1: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * LOCAL_EXPERTS, MX_W1_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8],
    routed_w1_scale: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * (LOCAL_EXPERTS * (D // MX_GROUP)), MOE_INTER], pl.FP8E8M0],
    routed_w2: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * LOCAL_EXPERTS, MX_W2_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8],
    routed_w2_scale: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * (LOCAL_EXPERTS * (MOE_INTER // MX_GROUP)), D], pl.FP8E8M0],
    routed_w3: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * LOCAL_EXPERTS, MX_W3_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8],
    routed_w3_scale: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * (LOCAL_EXPERTS * (D // MX_GROUP)), MOE_INTER], pl.FP8E8M0],
    shared_w1: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    shared_w1_scale: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0],
    shared_w2: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE, MOE_INTER, D], pl.FP8E4M3FN],
    shared_w2_scale: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * (MOE_INTER // MX_GROUP), D], pl.FP8E8M0],
    shared_w3: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    shared_w3_scale: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0],
    counts: pl.Tensor[[RANKS, 2], pl.INT32],
    replay_rows: pl.Tensor[[RANKS, CAPACITY], pl.INT32],
    position_ids: pl.Tensor[[RANKS, 2, CAPACITY], pl.INT32],
    freqs_cos: pl.Tensor[[RANKS, 2, ROPE_ROWS_DYN, 32], pl.FP32],
    freqs_sin: pl.Tensor[[RANKS, 2, ROPE_ROWS_DYN, 32], pl.FP32],
    window_slots: pl.Tensor[[RANKS, 2, CAPACITY], pl.INT64],
    history_slots: pl.Tensor[[RANKS, 2, HIST_DYN], pl.INT32],
    main_slots: pl.Tensor[[RANKS, 2, 2, MAIN_DYN], pl.INT32],
    main_map: pl.Tensor[[RANKS, 2, 2, MAP_DYN], pl.INT32],
    window_indices: pl.Tensor[[RANKS, 2, CAPACITY, 128], pl.INT32],
    c2a_compressed_slots: pl.Tensor[[RANKS, CAPACITY], pl.INT64],
    c1a_compressed_slots: pl.Tensor[[RANKS, CAPACITY], pl.INT64],
    token_to_req_indices: pl.Tensor[[RANKS, 2, CAPACITY], pl.INT32],
    query_start_loc: pl.Tensor[[RANKS, 2, Q_START_DYN], pl.INT32],
    c2a_index_block_table: pl.Tensor[[RANKS, B_DYN, C2A_TABLE_DYN], pl.INT32],
    c1a_index_block_table: pl.Tensor[[RANKS, B_DYN, C1A_TABLE_DYN], pl.INT32],
    state_block_table: pl.Tensor[[RANKS, B_DYN, 1], pl.INT32],
    final_norm_weight: pl.Tensor[[RANKS, D], pl.BF16],
    lm_head_weight: pl.Tensor[[RANKS, D, VOCAB // LM_HEAD_TP_SIZE], pl.BF16],
    logit_rows: pl.Tensor[[RANKS, PREFILL_LOGIT_ROWS], pl.INT32],
    sampling_temperatures: pl.Tensor[[RANKS, B_DYN], pl.FP32],
    sampling_top_ks: pl.Tensor[[RANKS, B_DYN], pl.INT32],
    sampling_top_ps: pl.Tensor[[RANKS, B_DYN], pl.FP32],
    sampling_seeds: pl.Tensor[[RANKS, B_DYN], pl.INT64],
    sampling_positions: pl.Tensor[[RANKS, B_DYN], pl.INT32],
    window_cache: pl.InOut[pl.Tensor[[RANKS, 40, WINDOW_PAGES, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    compressed_cache: pl.InOut[pl.Tensor[[RANKS, 5, PAGES, 64, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]],
    index_cache: pl.InOut[pl.Tensor[[RANKS, 5, PAGES, 64, 1, 64], pl.UINT8]],
    index_scales: pl.InOut[pl.Tensor[[RANKS, 5, PAGES, 64, 1, 4], pl.FP8E8M0]],
    state_cache: pl.InOut[pl.Tensor[[RANKS, 3, STATE_BLOCKS_DYN, C.STATE_CAPACITY, STATE_WIDTH], pl.FP32]],
    x_hc_out: pl.Out[pl.Tensor[[RANKS, CAPACITY, HC_MULT, D], pl.BF16]],
    pre_mix_out: pl.Out[pl.Tensor[[RANKS, CAPACITY, HC_MULT], pl.FP32]],
    dspark_target_hidden: pl.Out[pl.Tensor[[RANKS, CAPACITY, DSPARK_MAIN_IN], pl.BF16]],
    logits: pl.Out[pl.Tensor[[RANKS, PREFILL_LOGIT_ROWS, VOCAB], pl.FP32]],
    sampled_ids: pl.Out[pl.Tensor[[RANKS, B_DYN, 8], pl.INT32]],
):
    """Append a packed CED chunk. Each DP group owns its requests and caches across calls.

    Pass encoder then decoder metadata with absolute positions and source-local cache slots.
    For full replay, use identical encoder and decoder counts and identity replay rows padded with -1.
    x_hc_out and pre_mix_out follow decoder order and are zero beyond counts[rank, 1].
    Supply base then compressed RoPE tables covering the retained history. Logit rows index decoder replay.
    Keep cache pages and request slots until completion. Restore or reset cache state before retrying.
    """
    embedding_weight.bind_dynamic(1, VOCAB_DYN)
    freqs_cos.bind_dynamic(2, ROPE_ROWS_DYN)
    freqs_sin.bind_dynamic(2, ROPE_ROWS_DYN)
    compressed_cache.bind_dynamic(2, PAGES)
    index_cache.bind_dynamic(2, PAGES)
    index_scales.bind_dynamic(2, PAGES)
    state_cache.bind_dynamic(2, STATE_BLOCKS_DYN)
    state_block_table.bind_dynamic(1, B_DYN)
    c2a_index_block_table.bind_dynamic(1, B_DYN)
    c2a_index_block_table.bind_dynamic(2, C2A_TABLE_DYN)
    c1a_index_block_table.bind_dynamic(1, B_DYN)
    c1a_index_block_table.bind_dynamic(2, C1A_TABLE_DYN)
    query_start_loc.bind_dynamic(2, Q_START_DYN)
    moe_workspace_buffer = pld.alloc_window_buffer([MOE_WORKSPACE_BYTES], dtype=pl.UINT8)
    attention_window_buffer = pld.alloc_window_buffer([PREFILL_MAX_TOKENS, D], dtype=pl.BF16)
    attention_arrived_buffer = pld.alloc_window_buffer([CP_SIZE, 1], dtype=pl.INT32)
    hc_window_buffer = pld.alloc_window_buffer([LOCAL_CAPACITY, HC_WINDOW_WIDTH], dtype=pl.FP32)
    hc_arrived_buffer = pld.alloc_window_buffer([CP_SIZE, 1], dtype=pl.INT32)
    head_hidden_buffer = pld.alloc_window_buffer([LM_HEAD_TP_SIZE * PREFILL_LOGIT_ROWS, D], dtype=pl.BF16)
    head_hidden_done_buffer = pld.alloc_window_buffer([LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
    head_logits_buffer = pld.alloc_window_buffer([PREFILL_LOGIT_ROWS, VOCAB], dtype=pl.BF16)
    head_logits_done_buffer = pld.alloc_window_buffer([LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
    for rank in pl.range(pld.world_size()):
        moe_workspace = pld.window(moe_workspace_buffer, [MOE_WORKSPACE_BYTES], dtype=pl.UINT8)
        attention_window = pld.window(attention_window_buffer, [PREFILL_MAX_TOKENS, D], dtype=pl.BF16)
        attention_arrived = pld.window(attention_arrived_buffer, [CP_SIZE, 1], dtype=pl.INT32)
        hc_window = pld.window(hc_window_buffer, [LOCAL_CAPACITY, HC_WINDOW_WIDTH], dtype=pl.FP32)
        hc_arrived = pld.window(hc_arrived_buffer, [CP_SIZE, 1], dtype=pl.INT32)
        head_hidden = pld.window(head_hidden_buffer, [LM_HEAD_TP_SIZE * PREFILL_LOGIT_ROWS, D], dtype=pl.BF16)
        head_hidden_done = pld.window(head_hidden_done_buffer, [LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
        head_logits = pld.window(head_logits_buffer, [PREFILL_LOGIT_ROWS, VOCAB], dtype=pl.BF16)
        head_logits_done = pld.window(head_logits_done_buffer, [LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
        l2_prefill_fwd(
            embedding_weight[rank],
            engram_ids[rank], engram_scales, engram_payload,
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
            attention_window, attention_arrived, hc_window, hc_arrived,
            head_hidden, head_hidden_done, head_logits, head_logits_done,
            window_cache[rank], compressed_cache[rank],
            index_cache[rank], index_scales[rank], state_cache[rank],
            x_hc_out[rank], pre_mix_out[rank], dspark_target_hidden[rank],
            logits[rank], sampled_ids[rank],
            rank, device=rank,
        )


@pl.jit(auto_scope=False)
def l2_prefill_fwd_dspark(
    embedding_weight: pl.Tensor[[VOCAB_DYN, D], pl.BF16],
    engram_ids: pl.Tensor[[2 * CAPACITY * N_HASH_COLS, 1], pl.INT32],
    engram_scales: pld.DistributedTensor[[2 * ENGRAM_SHARD_ROWS, 8], pl.UINT8],
    engram_payload: pld.DistributedTensor[[2 * ENGRAM_SHARD_ROWS, 256], pl.UINT8],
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
    c1a_compressed_slots: pl.Tensor[[CAPACITY], pl.INT64],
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
    attention_window: pld.DistributedTensor[[C.PREFILL_MAX_TOKENS, D], pl.BF16],
    attention_arrived: pld.DistributedTensor[[CP_SIZE, 1], pl.INT32],
    hc_window: pld.DistributedTensor[[LOCAL_CAPACITY, HC_WINDOW_WIDTH], pl.FP32],
    hc_arrived: pld.DistributedTensor[[CP_SIZE, 1], pl.INT32],
    head_hidden: pld.DistributedTensor[[LM_HEAD_TP_SIZE * PREFILL_LOGIT_ROWS, D], pl.BF16],
    head_hidden_done: pld.DistributedTensor[[C.LM_HEAD_TP_SIZE, 1], pl.INT32],
    head_logits: pld.DistributedTensor[[PREFILL_LOGIT_ROWS, VOCAB], pl.BF16],
    head_logits_done: pld.DistributedTensor[[C.LM_HEAD_TP_SIZE, 1], pl.INT32],
    draft_main_proj_weight: pl.Tensor[[D, DSPARK_MAIN_IN], pl.FP8E4M3FN],
    draft_main_proj_scale: pl.Tensor[[DSPARK_MAIN_IN // MX_GROUP, D], pl.FP8E8M0],
    draft_main_norm_weight: pl.Tensor[[D], pl.BF16],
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
    x_hc_out: pl.Out[pl.Tensor[[CAPACITY, HC_MULT, D], pl.BF16]],
    pre_mix_out: pl.Out[pl.Tensor[[CAPACITY, HC_MULT], pl.FP32]],
    dspark_target_hidden: pl.Out[pl.Tensor[[CAPACITY, DSPARK_MAIN_IN], pl.BF16]],
    logits: pl.Out[pl.Tensor[[PREFILL_LOGIT_ROWS, VOCAB], pl.FP32]],
    sampled_ids: pl.Out[pl.Tensor[[B_DYN, 8], pl.INT32]],
    rank: pl.Scalar[pl.INT32],
) -> None:
    prefill_fwd(
        embedding_weight,
        engram_ids, engram_scales, engram_payload,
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
        x_hc_out, pre_mix_out, dspark_target_hidden,
        logits, sampled_ids,
        moe_workspace,
        attention_window, attention_arrived, hc_window, hc_arrived,
        head_hidden, head_hidden_done, head_logits, head_logits_done,
        rank,
    )
    dspark_kv(
        dspark_target_hidden, draft_main_proj_weight, draft_main_proj_scale, draft_main_norm_weight,
        draft_num_tokens, draft_context_slots, draft_context_rope_cos, draft_context_rope_sin,
        draft_wkv, draft_wkv_scale, draft_kv_norm_weight, draft_window_cache,
        DSPARK_DRAFT_LAYERS, DSPARK_PROJ_M_TILE, DSPARK_PROJ_MAD_N, DSPARK_PROJ_N_PAD, DSPARK_PROJ_SCALE_K,
        DSPARK_PROJ_SINGLE_M, KV_M_TILE, 64, WINDOW_CONTEXT_ROW_TILE,
        proj_dynamic=False, prefill_context=True,
    )


@pl.jit.host
def l3_prefill_fwd_dspark(
    embedding_weight: pl.Tensor[[RANKS, VOCAB_DYN, D], pl.BF16],
    engram_ids: pl.Tensor[[RANKS, 2 * CAPACITY * N_HASH_COLS, 1], pl.INT32],
    engram_scales: pld.DistributedTensor[[2 * ENGRAM_SHARD_ROWS, 8], pl.UINT8],
    engram_payload: pld.DistributedTensor[[2 * ENGRAM_SHARD_ROWS, 256], pl.UINT8],
    engram_wkv: pl.Tensor[[RANKS, 2, ENGRAM_K, ENGRAM_WEIGHT_N], pl.FP8E4M3FN],
    engram_wkv_scale: pl.Tensor[[RANKS, 2 * (ENGRAM_K // 32), ENGRAM_WEIGHT_N], pl.FP8E8M0],
    engram_weight: pl.Tensor[[RANKS, 2, HC_MULT, D], pl.FP32],
    embedding_ids: pl.Tensor[[RANKS, CAPACITY], pl.INT64],
    initial_pre: pl.Tensor[[RANKS, CAPACITY, HC_MULT], pl.FP32],
    identity_rows: pl.Tensor[[RANKS, CAPACITY], pl.INT32],
    hc_attn_fn: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * 3], pl.FP32],
    hc_attn_base: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * D], pl.BF16],
    wq_a: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE, D, Q_LORA], pl.FP8E4M3FN],
    wq_a_scale: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * (D // MX_GROUP), Q_LORA], pl.FP8E8M0],
    q_norm_weight: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE, Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN],
    wq_b_scale: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * (Q_LORA // MX_GROUP), LOCAL_H * HEAD_DIM], pl.FP8E8M0],
    wkv: pl.Tensor[[RANKS, WKV_BANK_SIZE, D, HEAD_DIM], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * (D // MX_GROUP), HEAD_DIM], pl.FP8E8M0],
    kv_norm_weight: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], pl.INT16],
    wo_b: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE, D, LOCAL_O_WIDTH], pl.FP8E4M3FN],
    wo_b_scale: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * (LOCAL_O_WIDTH // 64), D], pl.INT16],
    c2a_compressor_wkv: pl.Tensor[[RANKS, C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16],
    c2a_compressor_wgate: pl.Tensor[[RANKS, C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16],
    c1a_compressor_wkv: pl.Tensor[[RANKS, D, HEAD_DIM], pl.BF16],
    compressor_norm_weight: pl.Tensor[[RANKS, KV_SOURCE_COUNT * HEAD_DIM], pl.BF16],
    index_wk: pl.Tensor[[RANKS, INDEX_SOURCE_COUNT, HEAD_DIM, INDEX_DIM], pl.BF16],
    index_norm_weight: pl.Tensor[[RANKS, INDEX_SOURCE_COUNT * INDEX_DIM], pl.BF16],
    index_wq_b: pl.Tensor[[RANKS, INDEX_SOURCE_COUNT, Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN],
    index_wq_b_scale: pl.Tensor[[RANKS, INDEX_SOURCE_COUNT * (Q_LORA // MX_GROUP), INDEX_H * INDEX_DIM], pl.FP8E8M0],
    index_weights_proj: pl.Tensor[[RANKS, INDEX_SOURCE_COUNT, D, INDEX_H], pl.BF16],
    hc_ffn_fn: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * 3], pl.FP32],
    hc_ffn_base: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * MIX_HC], pl.FP32],
    ffn_norm_weight: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * D], pl.BF16],
    gate_weight: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * N_EXPERTS, D], pl.BF16],
    correction_bias: pl.Tensor[[RANKS, FWD_BIAS_SIZE], pl.FP32],
    routed_w1: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * LOCAL_EXPERTS, MX_W1_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8],
    routed_w1_scale: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * (LOCAL_EXPERTS * (D // MX_GROUP)), MOE_INTER], pl.FP8E8M0],
    routed_w2: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * LOCAL_EXPERTS, MX_W2_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8],
    routed_w2_scale: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * (LOCAL_EXPERTS * (MOE_INTER // MX_GROUP)), D], pl.FP8E8M0],
    routed_w3: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * LOCAL_EXPERTS, MX_W3_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8],
    routed_w3_scale: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * (LOCAL_EXPERTS * (D // MX_GROUP)), MOE_INTER], pl.FP8E8M0],
    shared_w1: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    shared_w1_scale: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0],
    shared_w2: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE, MOE_INTER, D], pl.FP8E4M3FN],
    shared_w2_scale: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * (MOE_INTER // MX_GROUP), D], pl.FP8E8M0],
    shared_w3: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    shared_w3_scale: pl.Tensor[[RANKS, WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0],
    counts: pl.Tensor[[RANKS, 2], pl.INT32],
    replay_rows: pl.Tensor[[RANKS, CAPACITY], pl.INT32],
    position_ids: pl.Tensor[[RANKS, 2, CAPACITY], pl.INT32],
    freqs_cos: pl.Tensor[[RANKS, 2, ROPE_ROWS_DYN, 32], pl.FP32],
    freqs_sin: pl.Tensor[[RANKS, 2, ROPE_ROWS_DYN, 32], pl.FP32],
    window_slots: pl.Tensor[[RANKS, 2, CAPACITY], pl.INT64],
    history_slots: pl.Tensor[[RANKS, 2, HIST_DYN], pl.INT32],
    main_slots: pl.Tensor[[RANKS, 2, 2, MAIN_DYN], pl.INT32],
    main_map: pl.Tensor[[RANKS, 2, 2, MAP_DYN], pl.INT32],
    window_indices: pl.Tensor[[RANKS, 2, CAPACITY, 128], pl.INT32],
    c2a_compressed_slots: pl.Tensor[[RANKS, CAPACITY], pl.INT64],
    c1a_compressed_slots: pl.Tensor[[RANKS, CAPACITY], pl.INT64],
    token_to_req_indices: pl.Tensor[[RANKS, 2, CAPACITY], pl.INT32],
    query_start_loc: pl.Tensor[[RANKS, 2, Q_START_DYN], pl.INT32],
    c2a_index_block_table: pl.Tensor[[RANKS, B_DYN, C2A_TABLE_DYN], pl.INT32],
    c1a_index_block_table: pl.Tensor[[RANKS, B_DYN, C1A_TABLE_DYN], pl.INT32],
    state_block_table: pl.Tensor[[RANKS, B_DYN, 1], pl.INT32],
    final_norm_weight: pl.Tensor[[RANKS, D], pl.BF16],
    lm_head_weight: pl.Tensor[[RANKS, D, VOCAB // LM_HEAD_TP_SIZE], pl.BF16],
    logit_rows: pl.Tensor[[RANKS, PREFILL_LOGIT_ROWS], pl.INT32],
    sampling_temperatures: pl.Tensor[[RANKS, B_DYN], pl.FP32],
    sampling_top_ks: pl.Tensor[[RANKS, B_DYN], pl.INT32],
    sampling_top_ps: pl.Tensor[[RANKS, B_DYN], pl.FP32],
    sampling_seeds: pl.Tensor[[RANKS, B_DYN], pl.INT64],
    sampling_positions: pl.Tensor[[RANKS, B_DYN], pl.INT32],
    draft_main_proj_weight: pl.Tensor[[RANKS, D, DSPARK_MAIN_IN], pl.FP8E4M3FN],
    draft_main_proj_scale: pl.Tensor[[RANKS, DSPARK_MAIN_IN // MX_GROUP, D], pl.FP8E8M0],
    draft_main_norm_weight: pl.Tensor[[RANKS, D], pl.BF16],
    draft_num_tokens: pl.Tensor[[RANKS, 1], pl.INT32],
    draft_context_slots: pl.Tensor[[RANKS, DSPARK_DRAFT_LAYERS, CAPACITY], pl.INT64],
    draft_context_rope_cos: pl.Tensor[[RANKS, CAPACITY, ROPE_DIM // 2], pl.FP32],
    draft_context_rope_sin: pl.Tensor[[RANKS, CAPACITY, ROPE_DIM // 2], pl.FP32],
    draft_wkv: pl.Tensor[[RANKS, DSPARK_DRAFT_LAYERS, D, HEAD_DIM], pl.FP8E4M3FN],
    draft_wkv_scale: pl.Tensor[[RANKS, DSPARK_DRAFT_LAYERS, D // MX_GROUP, HEAD_DIM], pl.FP8E8M0],
    draft_kv_norm_weight: pl.Tensor[[RANKS, DSPARK_DRAFT_LAYERS, HEAD_DIM], pl.BF16],
    window_cache: pl.InOut[pl.Tensor[[RANKS, 40, WINDOW_PAGES, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    compressed_cache: pl.InOut[pl.Tensor[[RANKS, 5, PAGES, 64, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]],
    index_cache: pl.InOut[pl.Tensor[[RANKS, 5, PAGES, 64, 1, 64], pl.UINT8]],
    index_scales: pl.InOut[pl.Tensor[[RANKS, 5, PAGES, 64, 1, 4], pl.FP8E8M0]],
    state_cache: pl.InOut[pl.Tensor[[RANKS, 3, STATE_BLOCKS_DYN, C.STATE_CAPACITY, STATE_WIDTH], pl.FP32]],
    draft_window_cache: pl.InOut[pl.Tensor[[RANKS, DSPARK_DRAFT_LAYERS, ORI_BLOCKS_DYN, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    x_hc_out: pl.Out[pl.Tensor[[RANKS, CAPACITY, HC_MULT, D], pl.BF16]],
    pre_mix_out: pl.Out[pl.Tensor[[RANKS, CAPACITY, HC_MULT], pl.FP32]],
    dspark_target_hidden: pl.Out[pl.Tensor[[RANKS, CAPACITY, DSPARK_MAIN_IN], pl.BF16]],
    logits: pl.Out[pl.Tensor[[RANKS, PREFILL_LOGIT_ROWS, VOCAB], pl.FP32]],
    sampled_ids: pl.Out[pl.Tensor[[RANKS, B_DYN, 8], pl.INT32]],
):
    """Append a packed CED chunk. Each DP group owns its requests and caches across calls.

    Pass encoder then decoder metadata with absolute positions and source-local cache slots.
    For full replay, use identical encoder and decoder counts and identity replay rows padded with -1.
    x_hc_out and pre_mix_out follow decoder order and are zero beyond counts[rank, 1].
    Supply base then compressed RoPE tables covering the retained history. Logit rows index decoder replay.
    Provide DSpark context slots and RoPE rows aligned to the decoder replay.
    Keep cache pages and request slots until completion. Restore or reset cache state before retrying.
    """
    embedding_weight.bind_dynamic(1, VOCAB_DYN)
    freqs_cos.bind_dynamic(2, ROPE_ROWS_DYN)
    freqs_sin.bind_dynamic(2, ROPE_ROWS_DYN)
    compressed_cache.bind_dynamic(2, PAGES)
    index_cache.bind_dynamic(2, PAGES)
    index_scales.bind_dynamic(2, PAGES)
    state_cache.bind_dynamic(2, STATE_BLOCKS_DYN)
    state_block_table.bind_dynamic(1, B_DYN)
    c2a_index_block_table.bind_dynamic(1, B_DYN)
    c2a_index_block_table.bind_dynamic(2, C2A_TABLE_DYN)
    c1a_index_block_table.bind_dynamic(1, B_DYN)
    c1a_index_block_table.bind_dynamic(2, C1A_TABLE_DYN)
    query_start_loc.bind_dynamic(2, Q_START_DYN)
    draft_window_cache.bind_dynamic(2, ORI_BLOCKS_DYN)
    moe_workspace_buffer = pld.alloc_window_buffer([MOE_WORKSPACE_BYTES], dtype=pl.UINT8)
    attention_window_buffer = pld.alloc_window_buffer([PREFILL_MAX_TOKENS, D], dtype=pl.BF16)
    attention_arrived_buffer = pld.alloc_window_buffer([CP_SIZE, 1], dtype=pl.INT32)
    hc_window_buffer = pld.alloc_window_buffer([LOCAL_CAPACITY, HC_WINDOW_WIDTH], dtype=pl.FP32)
    hc_arrived_buffer = pld.alloc_window_buffer([CP_SIZE, 1], dtype=pl.INT32)
    head_hidden_buffer = pld.alloc_window_buffer([LM_HEAD_TP_SIZE * PREFILL_LOGIT_ROWS, D], dtype=pl.BF16)
    head_hidden_done_buffer = pld.alloc_window_buffer([LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
    head_logits_buffer = pld.alloc_window_buffer([PREFILL_LOGIT_ROWS, VOCAB], dtype=pl.BF16)
    head_logits_done_buffer = pld.alloc_window_buffer([LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
    for rank in pl.range(pld.world_size()):
        moe_workspace = pld.window(moe_workspace_buffer, [MOE_WORKSPACE_BYTES], dtype=pl.UINT8)
        attention_window = pld.window(attention_window_buffer, [PREFILL_MAX_TOKENS, D], dtype=pl.BF16)
        attention_arrived = pld.window(attention_arrived_buffer, [CP_SIZE, 1], dtype=pl.INT32)
        hc_window = pld.window(hc_window_buffer, [LOCAL_CAPACITY, HC_WINDOW_WIDTH], dtype=pl.FP32)
        hc_arrived = pld.window(hc_arrived_buffer, [CP_SIZE, 1], dtype=pl.INT32)
        head_hidden = pld.window(head_hidden_buffer, [LM_HEAD_TP_SIZE * PREFILL_LOGIT_ROWS, D], dtype=pl.BF16)
        head_hidden_done = pld.window(head_hidden_done_buffer, [LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
        head_logits = pld.window(head_logits_buffer, [PREFILL_LOGIT_ROWS, VOCAB], dtype=pl.BF16)
        head_logits_done = pld.window(head_logits_done_buffer, [LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
        l2_prefill_fwd_dspark(
            embedding_weight[rank],
            engram_ids[rank], engram_scales, engram_payload,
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
            attention_window, attention_arrived, hc_window, hc_arrived,
            head_hidden, head_hidden_done, head_logits, head_logits_done,
            draft_main_proj_weight[rank], draft_main_proj_scale[rank], draft_main_norm_weight[rank],
            draft_num_tokens[rank], draft_context_slots[rank], draft_context_rope_cos[rank],
            draft_context_rope_sin[rank], draft_wkv[rank], draft_wkv_scale[rank],
            draft_kv_norm_weight[rank],
            window_cache[rank], compressed_cache[rank],
            index_cache[rank], index_scales[rank], state_cache[rank],
            draft_window_cache[rank],
            x_hc_out[rank], pre_mix_out[rank], dspark_target_hidden[rank],
            logits[rank], sampled_ids[rank],
            rank, device=rank,
        )


_ENGRAM_WINDOWS = ("engram_scales", "engram_payload")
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
    c1a_slots = paged_slots(positions, request_ids, table)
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
            if value.device.type != "cpu" or value.dtype != dtype:
                raise ValueError(f"retained {name} must be a CPU tensor with the native cache dtype")
            if tuple(value.shape) != shape or not value.is_contiguous():
                raise ValueError(f"retained {name} must preserve the history layout and capacity")
            return value
        if dtype in (torch.float32, torch.bfloat16):
            return torch.full(shape, float(fill), dtype=dtype)
        value = torch.full(shape, fill, dtype=torch.uint8).view(dtype)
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
        # Keep the old input name without building a physical-to-logical map in production.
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

    # Serving packs the decoder gather without requests that do not replay.
    if any(n and not q for n, q in zip(lengths, replay_lens)):
        slots = values["main_slots"]
        for family, ratio in enumerate((2, 1)):
            slots[1, family].fill_(-1)
            start = dest = 0
            for n, q, end in zip(lengths, replay_lens, ends):
                size = (int(values["position_ids"][0, end - 1]) + 1) // ratio if n else 0
                if q:
                    slots[1, family, dest:dest + size] = slots[0, family, start:start + size]
                    dest += size
                start += size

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
    bias = torch.zeros(RANKS, 2, MOE_TOKENS, N_EXPERTS, dtype=torch.float32)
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


def _init_index_smoke(specs):
    """Make every index source publish a distinct key and every attention layer change one HC channel."""
    weights = {s.name: s for s in specs}
    for name in ("wq_a", "index_wq_b", "index_weights_proj", "c1a_compressor_wkv", "c2a_compressor_wkv"):
        weights[name].init_value = 1.0 / 64
    for name in ("q_norm_weight", "compressor_norm_weight", "index_norm_weight"):
        weights[name].init_value = 1.0
    weights["attn_sink"].init_value = -100.0
    from quant import pack_bf16_nz

    wk = torch.full(weights["index_wk"].shape, 1.0 / HEAD_DIM, dtype=torch.bfloat16)
    for source in range(INDEX_SOURCE_COUNT):
        wk[:, source, :, source] *= -1
    weights["index_wk"].init_value = pack_bf16_nz(wk)
    # This non-rotary channel is positive in every WKV bank. Constant compressor columns
    # also normalize to one. Both paths therefore feed one into the MXFP8 O projection.
    for name, row, col, value in (("wo_a", 0, SMOKE_CHANNEL, 1.0), ("wo_b", SMOKE_CHANNEL, 0, SMOKE_STEP)):
        weight = torch.zeros(weights[name].shape, dtype=weights[name].dtype)
        weight[..., row, col] = value
        weights[name].init_value = weight


def build_tensor_specs(args=None, *, dspark=False, retain_caches=None, max_seq_len: int | None = None):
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
        "x_hc_out": ([RANKS, CAPACITY, HC_MULT, D], torch.bfloat16),
        "pre_mix_out": ([RANKS, CAPACITY, HC_MULT], torch.float32),
        "dspark_target_hidden": ([RANKS, CAPACITY, DSPARK_MAIN_IN], torch.bfloat16),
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
    for dp_rank, (group, prefixes) in enumerate(zip(lengths, starts)):
        count = sum(group)
        vocab_rows = max(1, CAPACITY) + 17
        embedding_weight = torch.full((vocab_rows, D), 0.125 * (dp_rank + 1), dtype=torch.bfloat16)
        positions = torch.arange(vocab_rows)
        embedding_weight[:, 0] = (positions % 64 + 1).float() / 512
        embedding_weight[:, 1] = (positions // 64).float() / 2048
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
        if _CHECK_PREFILL_RANGES:
            inverse = torch.full((2, 2, values["index_cache"].shape[1] * BLOCK_SIZE), -1, dtype=torch.int32)
            for phase in (0, 1):
                slots = values["main_slots"][phase, phase]
                live = torch.where(slots >= 0)[0]
                inverse[phase, phase, slots[live].long()] = live.int()
            values["main_map"] = inverse
        values["engram_ids"][:2 * N_HASH_COLS, 0] = 0
        values["sampling_temperatures"][0] = 0.7 if dp_rank % 2 == 0 else SAMPLING_EPS
        values["sampling_seeds"] = torch.arange(request_capacity, dtype=torch.int64)
        if dspark:
            context_slots = values["window_slots"][1]
            context_positions = values["position_ids"][1].clamp_min(0)
            values["draft_num_tokens"] = values["counts"][1:2]
            values["draft_context_slots"] = context_slots.repeat(DSPARK_DRAFT_LAYERS, 1)
            values["draft_context_rope_cos"] = values["freqs_cos"][0, context_positions]
            values["draft_context_rope_sin"] = values["freqs_sin"][0, context_positions]
            draft_cache_shape = (DSPARK_DRAFT_LAYERS, *values["window_cache"].shape[1:])
            values["draft_window_cache"] = torch.full(draft_cache_shape, DRAFT_CACHE_SENTINEL, dtype=torch.uint8)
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


def _check_prefill_index_cache(specs, index_cache, index_scales):
    """Compare the published E2M1 payload and UE8M0 scales for every live C2A and C1A key."""
    from indexer_golden import golden_index_key
    from quant import quantize_mxfp4_cache, unpack_bf16_nz

    inputs = {s.name: s.init_value for s in specs}
    for rank in range(RANKS):
        for source, layer in enumerate(M.kv_source_layer_ids):
            paired = M.compress_ratios[layer] == 2
            slots = inputs["c2a_compressed_slots" if paired else "c1a_compressed_slots"][rank]
            positions = inputs["position_ids"][rank, 0]
            # C2A writes on the last token of a pair but rotates at the first.
            live = positions >= 0
            if paired:
                live &= positions % 2 == 1
            if not torch.equal(live, slots >= 0):
                raise AssertionError(f"rank {rank} layer {layer} index publication mask differs from positions")
            if not live.any():
                continue
            positions = positions[live].long() - int(paired)
            live_slots = slots[live].long()
            # Each compressor column is identical and positive before RMSNorm.
            keys = golden_index_key(
                torch.ones((positions.numel(), HEAD_DIM), dtype=torch.bfloat16),
                unpack_bf16_nz(inputs["index_wk"][rank, source]).T, torch.ones(INDEX_DIM, dtype=torch.bfloat16),
                inputs["freqs_cos"][rank, 1, positions], inputs["freqs_sin"][rank, 1, positions],
            )
            expected = quantize_mxfp4_cache(keys, C.INDEX_CACHE_GROUP, "e8m0", round_to_even=True)
            region = slice(source, source + 1) if paired else slice(source, None)
            for name, cache, ref in zip(("payload", "scale"), (index_cache, index_scales), expected, strict=True):
                actual = cache[rank, region].view(torch.uint8).flatten(0, 2)[live_slots, 0]
                ref = ref.view(torch.uint8)
                if not torch.equal(actual, ref):
                    row, byte = (actual != ref).nonzero()[0].tolist()
                    raise AssertionError(
                        f"rank {rank} layer {layer} index {name} mismatch at slot {live_slots[row]}, byte {byte}"
                    )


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
            "index_cache": INDEX_DIM // 2, "index_scales": INDEX_DIM // C.INDEX_CACHE_GROUP,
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
    if (DP_SIZE == 2 and args.requests == 1 and args.query_lens is None and args.start_pos is None
            and args.replay_lens is None and not (args.compile_only or args.runtime_dir or _bench_enabled())):
        # Exercise both a full request and a bounded suffix in the default forward check.
        args.replay_lens = [[CAPACITY], [CAPACITY // 4]]
    specs = build_tensor_specs(args, dspark=True, max_seq_len=max_seq_len)
    check_index = (
        _CHECK_PREFILL_RANGES and WEIGHT_BANK_SIZE == 1 and CAPACITY == BLOCK_SIZE
        and args.query_lens is None and args.start_pos is None
    )
    if check_index:
        _init_index_smoke(specs)
    config = dict(
        backend_type=args.backend_type, execution_mode=args.execution_mode,
        dump_passes=args.dump_passes, enable_scope_stats=args.enable_scope_stats,
        enable_chip_swimlane=args.enable_chip_swimlane, log_level=args.log_level,
        ring_heap=(SMOKE_RING_HEAP_BYTES,) * 4, ring_dep_pool=131072,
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
        if check_index:
            _check_prefill_index_cache(specs, result.tensors["index_cache"], result.tensors["index_scales"])
        target_hidden = result.tensors["dspark_target_hidden"]
        for name in ("x_hc_out", "pre_mix_out", "logits"):
            if not torch.isfinite(result.tensors[name]).all():
                raise AssertionError(f"prefill {name} contains non-finite values")
        if not torch.isfinite(target_hidden.float()).all():
            raise AssertionError("DSpark prefill target hidden contains non-finite values")
        expected_tap = torch.zeros((RANKS, CAPACITY, D), dtype=torch.bfloat16)
        active_rows = specs[DSPARK_PREFILL_TENSORS.index("counts")].init_value[:, 1].tolist()
        replay = specs[DSPARK_PREFILL_TENSORS.index("replay_rows")].init_value
        emb_table = specs[DSPARK_PREFILL_TENSORS.index("embedding_weight")].init_value
        emb_ids = specs[DSPARK_PREFILL_TENSORS.index("embedding_ids")].init_value
        logit_row_ids = specs[DSPARK_PREFILL_TENSORS.index("logit_rows")].init_value
        checked_logits = 0
        for rank, count in enumerate(active_rows):
            expected_tap[rank, :count] = emb_table[rank, emb_ids[rank, replay[rank, :count].long()]]
            final_hc = result.tensors["x_hc_out"][rank, :count].bfloat16()
            expected_hc = expected_tap[rank, :count]
            if check_index:
                expected_hc = expected_hc.clone()
                expected_hc[:, SMOKE_CHANNEL] += N_LAYERS * SMOKE_STEP
            expected_hc = expected_hc[:, None, :].expand_as(final_hc)
            if not torch.equal(final_hc, expected_hc):
                raise AssertionError(f"rank {rank} final HC post differs from the fixture reference")
            for name in ("x_hc_out", "pre_mix_out"):
                if torch.count_nonzero(result.tensors[name][rank, count:]):
                    raise AssertionError(f"rank {rank} {name} has nonzero padding after {count} decoder rows")
            for req_idx, row_id in enumerate(logit_row_ids[rank].tolist()):
                if row_id < 0:
                    continue
                collapsed = (
                    result.tensors["x_hc_out"][rank, row_id].float()
                    * result.tensors["pre_mix_out"][rank, row_id].float()[:, None]
                ).sum(dim=0).bfloat16().float()
                normed = (collapsed * torch.rsqrt(collapsed.square().mean() + M.rms_norm_eps)).bfloat16().float()
                expected_logit = float(normed.sum().item()) * 0.0078125
                actual_logits = result.tensors["logits"][rank, req_idx]
                if not torch.allclose(actual_logits, torch.full_like(actual_logits, expected_logit), rtol=1e-2, atol=1e-1):
                    max_err = float((actual_logits - expected_logit).abs().max().item())
                    raise AssertionError(
                        f"rank {rank} req {req_idx} head-norm logits differ from reference "
                        f"(expected={expected_logit:.4f}, max_err={max_err:.4f})"
                    )
                checked_logits += 1
        if checked_logits == 0 and any(active_rows):
            raise AssertionError("expected at least one active prefill logit row to verify")
        for tap, layer in enumerate(DSPARK_TARGET_LAYER_IDS):
            tap_rows = target_hidden[:, :, tap * D : (tap + 1) * D]
            expected = expected_tap
            if check_index:
                expected = expected_tap.clone()
                for rank, count in enumerate(active_rows):
                    expected[rank, :count, SMOKE_CHANNEL] += layer * SMOKE_STEP
            if not torch.equal(tap_rows, expected):
                raise AssertionError(f"DSpark prefill layer {layer} tap differs from the fixture reference")
        from quant import quantize_mxfp8_cache, unpack_quantized_cache

        _, expected_scales = quantize_mxfp8_cache(torch.zeros((1, HEAD_DIM), dtype=torch.bfloat16))
        cache = result.tensors["draft_window_cache"].reshape(RANKS, DSPARK_DRAFT_LAYERS, -1, WINDOW_CACHE_BYTES)
        slots = specs[DSPARK_PREFILL_TENSORS.index("draft_context_slots")].init_value
        for rank, count in enumerate(active_rows):
            for layer in range(DSPARK_DRAFT_LAYERS):
                rows = slots[rank, layer, :count]
                written = torch.zeros(cache.shape[2], dtype=torch.bool)
                written[rows[rows >= 0]] = True
                payload, scales = unpack_quantized_cache(cache[rank, layer, written], False)
                if torch.any(payload.float() != 0) or not torch.equal(scales.view(torch.uint8), expected_scales.expand_as(scales).view(torch.uint8)):
                    raise AssertionError(f"rank {rank} drafter layer {layer} context KV differs from the zero-weight reference")
                if torch.any(cache[rank, layer, ~written] != DRAFT_CACHE_SENTINEL):
                    raise AssertionError(f"rank {rank} drafter layer {layer} changed an unmapped cache row")
        print("[FWD] Target SWA cache, hidden taps and drafter context KV passed.", flush=True)
        if CP_SIZE == 1 and CAPACITY == BLOCK_SIZE and PREFILL_REQUEST_CAPACITY >= 2 and args.query_lens is None and args.start_pos is None:
            _check_chunk_history_layout()
    if not result.passed:
        raise SystemExit(result.error or 1)
