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
"""DeepSeek-V4.1-Flash 40-layer decode backbone with retained HC state."""

import argparse
import pypto.language as pl

import pypto.language.distributed as pld
import config as C
from utils import forward_replay_weight_shapes, forward_tensor_annotation

if C.EP_SIZE % C.LM_HEAD_TP_SIZE:
    raise ValueError("EP must be divisible by LM head TP")

_shape_parser = argparse.ArgumentParser(add_help=False)
_shape_parser.add_argument("--weight-bank-size", type=int, choices=(1, C.FLASH.num_hidden_layers))
_shape_parser.add_argument("--compile-only", action="store_true")
_shape_parser.add_argument("--packed-routed-weights", action=argparse.BooleanOptionalAction)
_shape_parser.add_argument("--routed-w13-layout", choices=("banked", "native_w13"), default="banked")
_shape_parser.add_argument("--runtime-dir", default=None)
_shape_options = _shape_parser.parse_known_args()[0]
_replay_shapes = forward_replay_weight_shapes(_shape_options.runtime_dir) if _shape_options.runtime_dir else {}
WEIGHT_BANK_SIZE = _shape_options.weight_bank_size
if WEIGHT_BANK_SIZE is None:
    if _replay_shapes:
        if "wqkv" not in _replay_shapes:
            _shape_parser.error("recompile the runtime artifact for the packed QKV ABI")
        WEIGHT_BANK_SIZE = 1 if _replay_shapes["wqkv"][1] == 1 else C.FLASH.num_hidden_layers
    elif __name__ == "__main__" and not _shape_options.compile_only:
        WEIGHT_BANK_SIZE = 1
    else:
        WEIGHT_BANK_SIZE = C.FLASH.num_hidden_layers
if WEIGHT_BANK_SIZE not in (1, C.FLASH.num_hidden_layers):
    _shape_parser.error("--weight-bank-size must be 1 or the full layer count")


from config import COMPRESSED_POOL_UNIT_ROWS, C2A_STORAGE_ROWS, C1A_STORAGE_ROWS
from config import (
    FLASH as M, LM_HEAD_TP_SIZE, B_DYN, Q_START_DYN, T_DYN, BLOCK_SIZE, DECODE_MAX_TOKENS,
    DECODE_INPUT_MAX_TOKENS, INDEX_CACHE_GROUP, STATE_CAPACITY, MOE_TOKENS, DSPARK_DRAFT_LAYERS,
    DSPARK_LAST_TARGET_LAYER, DSPARK_TARGET_LAYER_IDS, WINDOW_CACHE_BYTES, COMPRESSED_CACHE_BYTES,
)
from compressor import STATE_WIDTH
from decode_c1a_full import decode_c1a_full
from decode_c1a_reindex import decode_c1a_reindex
from decode_c2a_full import decode_c2a_full
from decode_c2a_reuse import decode_reuse_attention
from decode_indexer import make_paged_sparse_workspace, prepare_dense_decode
from decode_swa import decode_swa
from qkv_proj_rope import NATIVE_INDEXED_WEIGHT_BYTES, NATIVE_WEIGHT_BYTES, zero_qkv_proj_weights
from gate import MEGA_GATE_MAX_SPLITS, mega_gate_eplb
from hc import PROJECT_ROWS, hc_capture, hc_head_norm, hc_post, hc_pre, mega_mhc, mega_mhc_moe, mhc_gate
from input_pack import prepare_compressed_lens
from lm_head import VOCAB, clear_lm_head_signals, lm_head
from sample import sample
from rope_tables import ROPE_ROWS_DYN
from engram import (
    ENGRAM_STORAGE,
    KV_OUT,
    add_engram_arguments, engram_dual_project, engram_native_project, engram_gate_apply, engram_projection_codegen, validate_engram_group,
    ENGRAM_K, ENGRAM_LOOKUPS_DYN, ENGRAM_ROW_BYTES, ENGRAM_ROWS, ENGRAM_SHARD_ROWS, ENGRAM_WEIGHT_N, N_HASH_COLS,
    build_random_engram_ids, zero_engram_window_sources,
)
from mega_moe import (
    FP4_PANEL_ROWS, MX_PACKED_LANE_COLS, MX_W1_PACKED_ROWS, MX_W2_PACKED_ROWS, MX_W3_PACKED_ROWS,
    forward_routed_weight_spec, megamoe, use_packed_decode_weights, workspace_layout,
)
from decode_moe import (
    BALANCED_ROUTING, EP_SIZE, N_LOCAL_EXPERTS, FFN_NO_REPLICA_TABLE, NATIVE_EPLB_DECODE,
    REQUESTED_LOGICAL_EXPERTS, decode_ffn_kernel, initialize_balanced_routes, resolve_logical_experts,
    route_decode_megamoe, route_decode_megamoe_eplb, validate_eplb_tables,
)


# model config
GENERATION_LOGIT_ROWS = (C.DECODE_BATCH + 15) // 16 * 16
LOCAL_H = M.num_attention_heads
LOCAL_O_GROUPS = M.o_groups
LOCAL_O_WIDTH = M.o_groups * M.o_lora_rank
D = M.hidden_size
DSPARK_MAIN_IN = DSPARK_DRAFT_LAYERS * D
HEAD_DIM = M.head_dim
ROPE_DIM = M.qk_rope_head_dim
Q_LORA = M.q_lora_rank
O_LORA = M.o_lora_rank
O_GROUP_IN = M.num_attention_heads * M.head_dim // M.o_groups
HC_MULT = M.hc_mult
HC_DIM = M.hc_dim
MIX_HC = M.mix_hc
INDEX_H = M.index_n_heads
INDEX_DIM = M.index_head_dim
INDEX_TOPK = M.index_topk
CANDIDATE_TOPK_BLOCKS = M.candidate_topk_blocks
TOPK = M.num_experts_per_tok
N_EXPERTS = resolve_logical_experts(REQUESTED_LOGICAL_EXPERTS, EP_SIZE * N_LOCAL_EXPERTS, TOPK)
MOE_INTER = M.moe_intermediate_size
BALANCED_SLOTS = N_LOCAL_EXPERTS if BALANCED_ROUTING else 0
FUSE_MHC_GATE = NATIVE_EPLB_DECODE and N_EXPERTS <= 384 and TOPK <= 16
FUSE_TARGET_FFN = FUSE_MHC_GATE and MOE_TOKENS <= 1024 and MOE_TOKENS % 16 == 0 and TOPK == 6
PADDED_TARGET_FFN = DECODE_MAX_TOKENS < 16 and MOE_TOKENS == 16
MX_GROUP = M.weight_block_size[0]


if _replay_shapes and _shape_options.packed_routed_weights is None:
    PACK_ROUTED_WEIGHTS = _replay_shapes["routed_w1"][-1] == FP4_PANEL_ROWS * MX_PACKED_LANE_COLS
else:
    PACK_ROUTED_WEIGHTS = bool(_shape_options.packed_routed_weights) and use_packed_decode_weights(MOE_TOKENS, N_LOCAL_EXPERTS, TOPK)
PANEL_ROWS = FP4_PANEL_ROWS if PACK_ROUTED_WEIGHTS else 1
WEIGHT_PANEL_BYTES = PANEL_ROWS * MX_PACKED_LANE_COLS
NATIVE_W13 = _shape_options.routed_w13_layout == "native_w13"
if NATIVE_W13 and (
    (EP_SIZE, C.CP_SIZE, LM_HEAD_TP_SIZE, C.DECODE_BATCH) != (8, 1, 1, 16)
    or C.DSPARK_SPEC_TOKENS not in C.DSPARK_SUPPORTED_K
    or (WEIGHT_BANK_SIZE, N_LOCAL_EXPERTS, TOPK, MOE_TOKENS) != (40, 48, 6, C.DECODE_BATCH * C.DECODE_SEQ)
    or _shape_options.packed_routed_weights or PACK_ROUTED_WEIGHTS or _replay_shapes
):
    raise ValueError("Native W13 requires full EP8/TP1/CP1 decode with 16 requests and K in [1, 7] and unpanelled W2")
W1_DEVICE_ROWS = 1 if NATIVE_W13 else MX_W1_PACKED_ROWS // PANEL_ROWS
W2_DEVICE_ROWS = MX_W2_PACKED_ROWS // PANEL_ROWS
W3_DEVICE_ROWS = 1 if NATIVE_W13 else MX_W3_PACKED_ROWS // PANEL_ROWS
MOE_WORKSPACE_BYTES, MOE_INPUT_PAYLOAD_OFFSET, MOE_INPUT_SCALE_OFFSET = workspace_layout(EP_SIZE, N_LOCAL_EXPERTS, MOE_TOKENS, TOPK, D, MOE_INTER)
N_LAYERS = M.num_hidden_layers
C2A_SOURCE_COUNT = 3
KV_SOURCE_COUNT = 4
COMPRESSED_SOURCE_UNITS = 5
INDEX_SOURCE_COUNT = len(M.index_source_layer_ids)
# Ordinary QKV rows omit the layers in the separate index-source bank.
QKV_WEIGHT_BANK_SIZE = 1 if WEIGHT_BANK_SIZE == 1 else WEIGHT_BANK_SIZE - INDEX_SOURCE_COUNT

BLOCK_SIZE = BLOCK_SIZE
DECODE_MAX_TOKENS = DECODE_MAX_TOKENS
STATE_CAPACITY = STATE_CAPACITY

# Standalone decode HC projection tiling.
HC_PRE_ROW_TILE = 64 if MOE_TOKENS <= 128 else 128

FIXTURE_BATCH = C.DECODE_BATCH
FIXTURE_SEQUENCE = C.DECODE_SEQ
FIXTURE_TOKENS = FIXTURE_BATCH * FIXTURE_SEQUENCE


FWD_ORI_BLOCKS_DYN = pl.dynamic("FWD_ORI_BLOCKS_DYN")
FWD_CMP_BLOCKS_DYN = pl.dynamic("FWD_CMP_BLOCKS_DYN")
FWD_INDEX_BLOCKS_DYN = pl.dynamic("FWD_INDEX_BLOCKS_DYN")
FWD_STATE_BLOCKS_DYN = pl.dynamic("FWD_STATE_BLOCKS_DYN")
FWD_C2A_TABLE_DYN = pl.dynamic("FWD_C2A_TABLE_DYN")
FWD_C1A_TABLE_DYN = pl.dynamic("FWD_C1A_TABLE_DYN")


@pl.jit.inline(auto_scope=False)
def _ffn_input_and_routes(
    attention: pl.Tensor, residual: pl.Tensor, pre: pl.Tensor, post: pl.Tensor, mix: pl.Tensor,
    function: pl.Tensor, scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor,
    next_residual: pl.Out[pl.Tensor], next_pre: pl.Out[pl.Tensor],
    next_post: pl.Out[pl.Tensor], next_mix: pl.Out[pl.Tensor],
    normalized: pl.Out[pl.Tensor], window: pl.InOut[pl.Tensor],
    gate_weight: pl.Tensor, correction_bias: pl.Tensor,
    rows: pl.Scalar[pl.INDEX], max_token: pl.Scalar[pl.INDEX], active: pl.Scalar[pl.INT32], force_topk: pl.Tensor,
    l2p: pl.Tensor, counts: pl.Tensor, rank: pl.Scalar[pl.INT32], layer: pl.Scalar[pl.INT32],
    use_eplb: pl.constexpr,
):
    """Prepare the symmetric input window and physical routes for a target layer."""
    if use_eplb and FUSE_MHC_GATE:
        indices = pl.create_tensor([MOE_TOKENS, TOPK], dtype=pl.INT32)
        weights = pl.create_tensor([MOE_TOKENS, TOPK], dtype=pl.FP32)
        bias = pl.reshape(correction_bias, [1, N_EXPERTS])
        table_start = pl.cast((layer % WEIGHT_BANK_SIZE) * N_EXPERTS, pl.INT32)
        seed = pl.cast(rank * 7 + layer * 11, pl.INT32)
        if rows > 0:
            mhc_gate(
                attention[:rows, :], residual, pre, post, mix, function, scale, base, norm_weight,
                next_residual, next_pre, next_post, next_mix, normalized, window,
                MOE_INPUT_PAYLOAD_OFFSET, MOE_INPUT_SCALE_OFFSET,
                gate_weight, bias, l2p, counts, indices, weights, active, table_start, seed, N_EXPERTS, MOE_TOKENS,
                rank, EP_SIZE, BALANCED_SLOTS,
            )
        else:
            # Idle ranks still need zeroed routes for the expert exchange.
            mega_gate_eplb(
                normalized, gate_weight, bias, l2p, counts, indices, weights,
                active, table_start, seed, N_EXPERTS, MOE_TOKENS,
                rank, EP_SIZE, BALANCED_SLOTS,
            )
    else:
        if rows > 0:
            mega_mhc_moe(
                attention[:rows, :], residual, pre, post, mix, function, scale, base, norm_weight,
                next_residual, next_pre, next_post, next_mix, normalized, window,
                MOE_INPUT_PAYLOAD_OFFSET, MOE_INPUT_SCALE_OFFSET,
            )
        if use_eplb:
            indices, weights = route_decode_megamoe_eplb(
                normalized, gate_weight, correction_bias, active, l2p, counts, rank, layer,
                N_LOCAL_EXPERTS, TOPK, N_EXPERTS, WEIGHT_BANK_SIZE, max_token,
            )
        else:
            indices, weights = route_decode_megamoe(
                normalized, gate_weight, correction_bias, active, force_topk,
                N_LOCAL_EXPERTS, TOPK, N_EXPERTS, max_token,
            )
    return indices, weights


_decode_target_ffn = decode_ffn_kernel(
    "_decode_target_ffn", MOE_TOKENS, N_EXPERTS, N_LOCAL_EXPERTS, TOPK,
    fixed_rows=0 if PADDED_TARGET_FFN else MOE_TOKENS, native_w13=NATIVE_W13,
)


@pl.jit.inline(auto_scope=False)
def _can_fuse_target_ffn(rows: pl.Scalar[pl.INDEX]):
    return (FUSE_TARGET_FFN and rows > 0
            and (PADDED_TARGET_FFN or rows == MOE_TOKENS) and rows <= MOE_TOKENS
            and pl.system.available_cluster_count() == 32)


@pl.jit.inline(auto_scope=False)
def _target_ffn(
    attention: pl.Tensor, residual: pl.Tensor, pre: pl.Tensor, post: pl.Tensor, mix: pl.Tensor,
    function: pl.Tensor, scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor,
    next_residual: pl.Out[pl.Tensor], next_pre: pl.Out[pl.Tensor],
    next_post: pl.Out[pl.Tensor], next_mix: pl.Out[pl.Tensor],
    normalized: pl.Out[pl.Tensor], window: pl.InOut[pld.DistributedTensor],
    gate_weight: pl.Tensor, correction_bias: pl.Tensor,
    rows: pl.Scalar[pl.INDEX], max_token: pl.Scalar[pl.INDEX], active: pl.Scalar[pl.INT32], force_topk: pl.Tensor,
    l2p: pl.Tensor, counts: pl.Tensor, rank: pl.Scalar[pl.INT32], layer: pl.Scalar[pl.INT32],
    w1: pl.Tensor, w1_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
    w3: pl.Tensor, w3_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
    w2: pl.Tensor, w2_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
    shared_w1: pl.Tensor, shared_w1_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
    shared_w3: pl.Tensor, shared_w3_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
    shared_w2: pl.Tensor, shared_w2_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
    output: pl.Out[pl.Tensor], use_eplb: pl.constexpr, native_layer: pl.Scalar[pl.INDEX],
    fused_ffn: pl.Scalar[pl.BOOL],
):
    """Normalize, route and exchange one target layer on each participating rank."""
    if fused_ffn:
        hc_size = (rows + 63) // 64 * 64 * 8 * (MIX_HC + 2)
        gate_size = MOE_TOKENS * MEGA_GATE_MAX_SPLITS * ((N_EXPERTS + 15) // 16 * 16)
        scratch_size = pl.max(hc_size, gate_size) + 2 * MOE_TOKENS * TOPK
        scratch = pl.create_tensor([scratch_size], dtype=pl.FP32)
        gate_bias = pl.reshape(correction_bias, [1, N_EXPERTS])
        if use_eplb:
            offset = pl.cast((layer % WEIGHT_BANK_SIZE) * N_EXPERTS, pl.INT32)
        else:
            offset = pl.cast(FFN_NO_REPLICA_TABLE, pl.INT32)
        route_seed = pl.cast(rank * 7 + layer * 11, pl.INT32)
        # mHC needs a nonzero MoE window tag. Native W13 also uses it to verify the layer.
        if NATIVE_W13:
            window_tag = pl.cast(native_layer, pl.INT64)
        else:
            window_tag = 1
        attention_input = attention[:rows, :]
        with pl.spmd(pl.system.available_cluster_count(), sync_start=True, name_hint="decode_target_ffn"):
            _decode_target_ffn(
                attention_input, residual, pre, post, mix, function, scale, base, norm_weight,
                gate_weight, gate_bias, l2p, counts,
                w1, w1_scale, w3, w3_scale, w2, w2_scale,
                shared_w1, shared_w1_scale, shared_w3, shared_w3_scale, shared_w2, shared_w2_scale,
                window, next_residual, next_pre, next_post, next_mix, output, scratch,
                MOE_INPUT_PAYLOAD_OFFSET, MOE_INPUT_SCALE_OFFSET, window_tag, active, offset, route_seed,
                rank, EP_SIZE, BALANCED_SLOTS,
            )
    else:
        indices, weights = _ffn_input_and_routes(
            attention, residual, pre, post, mix, function, scale, base, norm_weight,
            next_residual, next_pre, next_post, next_mix, normalized, window,
            gate_weight, correction_bias, rows, max_token, active, force_topk, l2p, counts, rank, layer, use_eplb,
        )
        megamoe(
            indices, normalized, weights, output,
            w1, w1_scale, w3, w3_scale, w2, w2_scale,
            shared_w1, shared_w1_scale, shared_w3, shared_w3_scale, shared_w2, shared_w2_scale,
            window, active, prepared_input=True, native_w13_layer=native_layer,
        )


@pl.jit.inline(auto_scope=False)
def decode_encoder(
    engram_ids: pl.Tensor[[2 * T_DYN * N_HASH_COLS, 1], pl.INT32],
    engram_payload: pld.DistributedTensor[[2 * ENGRAM_SHARD_ROWS, ENGRAM_ROW_BYTES], pl.UINT8],
    engram_wkv: pl.Tensor[[2, ENGRAM_K, ENGRAM_WEIGHT_N], pl.FP8E4M3FN],
    engram_wkv_scale: pl.Tensor[[2 * (ENGRAM_K // 32), ENGRAM_WEIGHT_N], pl.FP8E8M0],
    engram_weight: pl.Tensor[[2, HC_MULT, D], pl.FP32],
    wqkv: pl.Tensor[[QKV_WEIGHT_BANK_SIZE, NATIVE_WEIGHT_BYTES], pl.UINT8],
    wqkv_indexed: pl.Tensor[[INDEX_SOURCE_COUNT, NATIVE_INDEXED_WEIGHT_BYTES], pl.UINT8],
    x_hc: pl.InOut[pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16]],
    pre_mix: pl.InOut[pl.Tensor[[T_DYN, HC_MULT], pl.FP32]],
    hc_attn_fn: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[WEIGHT_BANK_SIZE * 3], pl.FP32],
    hc_attn_base: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * D], pl.BF16],
    kv_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], pl.INT16],
    wo_b: pl.Tensor[[WEIGHT_BANK_SIZE, D, LOCAL_O_WIDTH], pl.FP8E4M3FN],
    qkv_rope_tables: pl.Tensor[[2, ROPE_ROWS_DYN, ROPE_DIM], pl.FP32],
    moe_output: pl.Tensor[[MOE_TOKENS, D], pl.BF16],
    moe_residual_storage: pl.Tensor[[DECODE_INPUT_MAX_TOKENS, HC_MULT, D], pl.BF16],
    moe_pre_storage: pl.Tensor[[DECODE_INPUT_MAX_TOKENS, HC_MULT, 1], pl.FP32],
    moe_post_storage: pl.Tensor[[DECODE_INPUT_MAX_TOKENS, HC_MULT, 1], pl.FP32],
    moe_mix_storage: pl.Tensor[[DECODE_INPUT_MAX_TOKENS, HC_MULT, HC_MULT], pl.FP32],
    window_slots: pl.Tensor[[T_DYN], pl.INT32],
    window_indices: pl.Tensor,
    window_cache_pool: pl.InOut[pl.Tensor[[FWD_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    compressed_cache_pool: pl.InOut[pl.Tensor[[FWD_CMP_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]],
    token_to_req_indices: pl.Tensor[[T_DYN], pl.INT32],
    position_ids: pl.Tensor[[T_DYN], pl.INT32],
    index_cache_pool: pl.InOut[pl.Tensor[[FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // 2], pl.UINT8]],
    index_cache_scale_pool: pl.InOut[
        pl.Tensor[[FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.FP8E8M0]
    ],
    c2a_index_block_table: pl.Tensor[[B_DYN, FWD_C2A_TABLE_DYN], pl.INT32],
    c2a_compressor_wkv: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.NZ],
    c2a_compressor_wgate: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.NZ],
    c1a_compressor_wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    query_start_loc: pl.Tensor[[Q_START_DYN], pl.INT32],
    state_block_table: pl.Tensor[[B_DYN, 1], pl.INT32],
    state_cache_pool: pl.InOut[pl.Tensor[[FWD_STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32]],
    compressor_norm_weight: pl.Tensor[[KV_SOURCE_COUNT * HEAD_DIM], pl.BF16],
    c2a_compressed_slots: pl.Tensor[[T_DYN], pl.INT64],
    index_wk: pl.Tensor[[INDEX_SOURCE_COUNT, HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ],
    index_norm_weight: pl.Tensor[[INDEX_SOURCE_COUNT * INDEX_DIM], pl.BF16],
    index_weights_proj: pl.Tensor[[INDEX_SOURCE_COUNT, D, INDEX_H], pl.BF16, pl.NZ],
    hc_ffn_fn: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[WEIGHT_BANK_SIZE * 3], pl.FP32],
    hc_ffn_base: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC], pl.FP32],
    ffn_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * D], pl.BF16],
    gate_weight: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, D], pl.BF16],
    correction_bias: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS], pl.FP32],
    routed_w1: pl.Tensor[[WEIGHT_BANK_SIZE * N_LOCAL_EXPERTS, W1_DEVICE_ROWS, WEIGHT_PANEL_BYTES], pl.UINT8],
    routed_w2: pl.Tensor[[WEIGHT_BANK_SIZE * N_LOCAL_EXPERTS, W2_DEVICE_ROWS, WEIGHT_PANEL_BYTES], pl.UINT8],
    routed_w3: pl.Tensor[[WEIGHT_BANK_SIZE * N_LOCAL_EXPERTS, W3_DEVICE_ROWS, WEIGHT_PANEL_BYTES], pl.UINT8],
    shared_w1: pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    shared_w2: pl.Tensor[[WEIGHT_BANK_SIZE, MOE_INTER, D], pl.FP8E4M3FN],
    shared_w3: pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    moe_workspace: pld.DistributedTensor,
    local_moe_tokens: pl.Scalar[pl.INT32],
    local_attn_tokens: pl.Scalar[pl.INT32],
    rank: pl.Scalar[pl.INT32],
    wo_b_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (LOCAL_O_WIDTH // 64), D], pl.INT16],
    routed_w1_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (N_LOCAL_EXPERTS * (D // MX_GROUP)), MOE_INTER], pl.FP8E8M0],
    routed_w2_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (N_LOCAL_EXPERTS * (MOE_INTER // MX_GROUP)), D], pl.FP8E8M0],
    routed_w3_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (N_LOCAL_EXPERTS * (D // MX_GROUP)), MOE_INTER], pl.FP8E8M0],
    shared_w1_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0],
    shared_w2_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (MOE_INTER // MX_GROUP), D], pl.FP8E8M0],
    shared_w3_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0],
    eplb_l2p: pl.Tensor,
    eplb_rc: pl.Tensor,
    max_token: pl.Scalar[pl.INDEX],
    use_eplb: pl.constexpr = False,
):
    _decode_encoder_impl(
        engram_ids, engram_payload, engram_ids, engram_ids, engram_ids, engram_ids, False, engram_wkv,
        engram_wkv_scale, engram_weight, wqkv, wqkv_indexed, x_hc, pre_mix, hc_attn_fn, hc_attn_scale,
        hc_attn_base, attn_norm_weight, kv_norm_weight, attn_sink, wo_a, wo_a_scale, wo_b, qkv_rope_tables,
        moe_output, moe_residual_storage, moe_pre_storage, moe_post_storage, moe_mix_storage, window_slots,
        window_indices, window_cache_pool, compressed_cache_pool, token_to_req_indices, position_ids,
        index_cache_pool, index_cache_scale_pool, c2a_index_block_table, c2a_compressor_wkv, c2a_compressor_wgate,
        c1a_compressor_wkv, query_start_loc, state_block_table, state_cache_pool, compressor_norm_weight,
        c2a_compressed_slots, index_wk, index_norm_weight, index_weights_proj, hc_ffn_fn, hc_ffn_scale,
        hc_ffn_base, ffn_norm_weight, gate_weight, correction_bias, routed_w1, routed_w2, routed_w3, shared_w1,
        shared_w2, shared_w3, moe_workspace, local_moe_tokens, local_attn_tokens, rank, wo_b_scale, routed_w1_scale,
        routed_w2_scale, routed_w3_scale, shared_w1_scale, shared_w2_scale, shared_w3_scale, eplb_l2p, eplb_rc, max_token,
        use_eplb=use_eplb,
    )


@pl.jit.inline(auto_scope=False)
def _decode_encoder_impl(
    engram_ids: pl.Tensor[[2 * T_DYN * N_HASH_COLS, 1], pl.INT32],
    engram_window_payload: pld.DistributedTensor,
    engram_scales: pl.Tensor, engram_payload: pl.Tensor,
    engram_scales_layer14: pl.Tensor, engram_payload_layer14: pl.Tensor,
    native_engram: pl.constexpr,
    engram_wkv: pl.Tensor[[2, ENGRAM_K, ENGRAM_WEIGHT_N], pl.FP8E4M3FN],
    engram_wkv_scale: pl.Tensor[[2 * (ENGRAM_K // 32), ENGRAM_WEIGHT_N], pl.FP8E8M0],
    engram_weight: pl.Tensor[[2, HC_MULT, D], pl.FP32],
    wqkv: pl.Tensor[[QKV_WEIGHT_BANK_SIZE, NATIVE_WEIGHT_BYTES], pl.UINT8],
    wqkv_indexed: pl.Tensor[[INDEX_SOURCE_COUNT, NATIVE_INDEXED_WEIGHT_BYTES], pl.UINT8],
    x_hc: pl.InOut[pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16]],
    pre_mix: pl.InOut[pl.Tensor[[T_DYN, HC_MULT], pl.FP32]],
    hc_attn_fn: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[WEIGHT_BANK_SIZE * 3], pl.FP32],
    hc_attn_base: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * D], pl.BF16],
    kv_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], pl.INT16],
    wo_b: pl.Tensor[[WEIGHT_BANK_SIZE, D, LOCAL_O_WIDTH], pl.FP8E4M3FN],
    qkv_rope_tables: pl.Tensor[[2, ROPE_ROWS_DYN, ROPE_DIM], pl.FP32],
    moe_output: pl.Tensor[[MOE_TOKENS, D], pl.BF16],
    moe_residual_storage: pl.Tensor[[DECODE_INPUT_MAX_TOKENS, HC_MULT, D], pl.BF16],
    moe_pre_storage: pl.Tensor[[DECODE_INPUT_MAX_TOKENS, HC_MULT, 1], pl.FP32],
    moe_post_storage: pl.Tensor[[DECODE_INPUT_MAX_TOKENS, HC_MULT, 1], pl.FP32],
    moe_mix_storage: pl.Tensor[[DECODE_INPUT_MAX_TOKENS, HC_MULT, HC_MULT], pl.FP32],
    window_slots: pl.Tensor[[T_DYN], pl.INT32],
    window_indices: pl.Tensor,
    window_cache_pool: pl.InOut[pl.Tensor[[FWD_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    compressed_cache_pool: pl.InOut[pl.Tensor[[FWD_CMP_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]],
    token_to_req_indices: pl.Tensor[[T_DYN], pl.INT32],
    position_ids: pl.Tensor[[T_DYN], pl.INT32],
    index_cache_pool: pl.InOut[pl.Tensor[[FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // 2], pl.UINT8]],
    index_cache_scale_pool: pl.InOut[
        pl.Tensor[[FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.FP8E8M0]
    ],
    c2a_index_block_table: pl.Tensor[[B_DYN, FWD_C2A_TABLE_DYN], pl.INT32],
    c2a_compressor_wkv: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.NZ],
    c2a_compressor_wgate: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.NZ],
    c1a_compressor_wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    query_start_loc: pl.Tensor[[Q_START_DYN], pl.INT32],
    state_block_table: pl.Tensor[[B_DYN, 1], pl.INT32],
    state_cache_pool: pl.InOut[pl.Tensor[[FWD_STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32]],
    compressor_norm_weight: pl.Tensor[[KV_SOURCE_COUNT * HEAD_DIM], pl.BF16],
    c2a_compressed_slots: pl.Tensor[[T_DYN], pl.INT64],
    index_wk: pl.Tensor[[INDEX_SOURCE_COUNT, HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ],
    index_norm_weight: pl.Tensor[[INDEX_SOURCE_COUNT * INDEX_DIM], pl.BF16],
    index_weights_proj: pl.Tensor[[INDEX_SOURCE_COUNT, D, INDEX_H], pl.BF16, pl.NZ],
    hc_ffn_fn: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[WEIGHT_BANK_SIZE * 3], pl.FP32],
    hc_ffn_base: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC], pl.FP32],
    ffn_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * D], pl.BF16],
    gate_weight: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, D], pl.BF16],
    correction_bias: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS], pl.FP32],
    routed_w1: pl.Tensor[[WEIGHT_BANK_SIZE * N_LOCAL_EXPERTS, W1_DEVICE_ROWS, WEIGHT_PANEL_BYTES], pl.UINT8],
    routed_w2: pl.Tensor[[WEIGHT_BANK_SIZE * N_LOCAL_EXPERTS, W2_DEVICE_ROWS, WEIGHT_PANEL_BYTES], pl.UINT8],
    routed_w3: pl.Tensor[[WEIGHT_BANK_SIZE * N_LOCAL_EXPERTS, W3_DEVICE_ROWS, WEIGHT_PANEL_BYTES], pl.UINT8],
    shared_w1: pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    shared_w2: pl.Tensor[[WEIGHT_BANK_SIZE, MOE_INTER, D], pl.FP8E4M3FN],
    shared_w3: pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    moe_workspace: pld.DistributedTensor,
    local_moe_tokens: pl.Scalar[pl.INT32],
    local_attn_tokens: pl.Scalar[pl.INT32],
    rank: pl.Scalar[pl.INT32],
    wo_b_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (LOCAL_O_WIDTH // 64), D], pl.INT16],
    routed_w1_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (N_LOCAL_EXPERTS * (D // MX_GROUP)), MOE_INTER], pl.FP8E8M0],
    routed_w2_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (N_LOCAL_EXPERTS * (MOE_INTER // MX_GROUP)), D], pl.FP8E8M0],
    routed_w3_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (N_LOCAL_EXPERTS * (D // MX_GROUP)), MOE_INTER], pl.FP8E8M0],
    shared_w1_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0],
    shared_w2_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (MOE_INTER // MX_GROUP), D], pl.FP8E8M0],
    shared_w3_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0],
    eplb_l2p: pl.Tensor,
    eplb_rc: pl.Tensor,
    max_token: pl.Scalar[pl.INDEX],
    use_eplb: pl.constexpr = False,
):
    x_hc.bind_dynamic(0, T_DYN)
    pre_mix.bind_dynamic(0, T_DYN)
    window_cache_pool.bind_dynamic(0, FWD_ORI_BLOCKS_DYN)
    compressed_cache_pool.bind_dynamic(0, FWD_CMP_BLOCKS_DYN)
    index_cache_pool.bind_dynamic(0, FWD_INDEX_BLOCKS_DYN)
    index_cache_scale_pool.bind_dynamic(0, FWD_INDEX_BLOCKS_DYN)
    c2a_compressed_slots.bind_dynamic(0, T_DYN)
    c2a_index_block_table.bind_dynamic(0, B_DYN)
    c2a_index_block_table.bind_dynamic(1, FWD_C2A_TABLE_DYN)
    state_cache_pool.bind_dynamic(0, FWD_STATE_BLOCKS_DYN)
    tokens = pl.tensor.dim(x_hc, 0)
    moe_residual = pl.slice(moe_residual_storage, [tokens, HC_MULT, D], [0, 0, 0])
    moe_pre = pl.slice(moe_pre_storage, [tokens, HC_MULT, 1], [0, 0, 0])
    moe_post = pl.slice(moe_post_storage, [tokens, HC_MULT, 1], [0, 0, 0])
    moe_mix = pl.slice(moe_mix_storage, [tokens, HC_MULT, HC_MULT], [0, 0, 0])
    position_ids.bind_dynamic(0, T_DYN)
    qkv_rope_tables.bind_dynamic(1, ROPE_ROWS_DYN)
    base_angles = qkv_rope_tables[0]
    compressed_angles = qkv_rope_tables[1]
    attention_output = pl.create_tensor([tokens, D], dtype=pl.BF16)
    c2a_compressed_lens = pl.create_tensor([tokens], dtype=pl.INT32)
    prepare_compressed_lens(position_ids, c2a_compressed_lens, 1, attention_output, local_attn_tokens, max_token)
    c2a_schedule = prepare_dense_decode(c2a_compressed_lens, token_to_req_indices, local_attn_tokens, False)
    window_blocks_per_layer = pl.tensor.dim(window_cache_pool, 0) // N_LAYERS
    compressed_blocks_per_source = pl.tensor.dim(compressed_cache_pool, 0) // COMPRESSED_SOURCE_UNITS
    index_blocks_per_source = pl.tensor.dim(index_cache_pool, 0) // COMPRESSED_SOURCE_UNITS
    state_blocks_per_source = pl.tensor.dim(state_cache_pool, 0) // C2A_SOURCE_COUNT
    attn_norm = pl.create_tensor([tokens, D], dtype=pl.BF16)
    payload = pl.create_tensor([tokens, D], dtype=pl.FP8E4M3FN)
    scales = pl.create_tensor([D // 64, (tokens + 3) // 4 * 4], dtype=pl.INT16)
    attn_residual = pl.create_tensor([tokens, HC_MULT, D], dtype=pl.BF16)
    engram_kv1 = pl.create_tensor([tokens, KV_OUT], dtype=pl.BF16)
    attn_pre = pl.create_tensor([tokens, HC_MULT, 1], dtype=pl.FP32)
    attn_post = pl.create_tensor([tokens, HC_MULT, 1], dtype=pl.FP32)
    attn_mix = pl.create_tensor([tokens, HC_MULT, HC_MULT], dtype=pl.FP32)
    ffn_input = pl.create_tensor([tokens, D], dtype=pl.BF16)
    previous = pl.slice(moe_output, [tokens, D], [0, 0])
    topk_indices = pl.create_tensor([tokens, INDEX_TOPK], dtype=pl.INT32)
    ordinary_query = pl.create_tensor([tokens, LOCAL_H * HEAD_DIM], dtype=pl.BF16)
    has_local_work = local_attn_tokens > 0 or local_moe_tokens > 0
    # Distinguish an idle rank from attention-only work and live Gate routes.
    moe_calendar_hash = pl.cast(not has_local_work, pl.INT64) + pl.cast(local_moe_tokens == 0, pl.INT64)
    # HC operates on the planned rows. Attention and routing use the live prefixes.
    mhc_tokens = pl.cast(0, pl.INDEX)
    if has_local_work:
        mhc_tokens = max_token
    if not has_local_work:
        # Order the first collective MoE exchange after upstream tasks that
        # populate x_hc (e.g. draft query / LM head / decode_prepare) via an
        # ffn_input RAW edge into layer-0 routing and megamoe.
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="decode_idle_entry_barrier", allow_early_resolve=False):
            x_anchor = pl.read(x_hc, [0, 0, 0])
            pl.write(ffn_input, [0, 0], x_anchor)
    fused_ffn = _can_fuse_target_ffn(mhc_tokens)
    force_topk = pl.create_tensor([MOE_TOKENS, TOPK], dtype=pl.INT32)
    if BALANCED_ROUTING and not use_eplb and not fused_ffn:
        initialize_balanced_routes(force_topk, local_moe_tokens, rank, N_LOCAL_EXPERTS, TOPK)
    # Only layer 1 creates a second Engram projection. Reuse one no-op
    # predecessor for the other layers instead of creating it in each scope.
    empty_engram = pl.system.task_dummy(deps=[])
    # Table pitches for the native indexer kernels, evaluated outside the SPMD scopes.
    c2a_table_stride = pl.tensor.dim(c2a_index_block_table, 1)
    c2a_table_width = pl.tensor.dim(c2a_index_block_table, 1)
    for layer in pl.range(0, 20):
        with pl.scope():
            weight_layer = layer % WEIGHT_BANK_SIZE
            if NATIVE_W13:
                native_layer = layer + 1
            else:
                native_layer = 0
            layer_residual = attn_residual
            if layer == 0:
                layer_residual = pl.slice(x_hc, [tokens, HC_MULT, D], [0, 0, 0])
            if has_local_work:
                layer_window_cache = pl.slice(window_cache_pool, [window_blocks_per_layer, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], [layer * window_blocks_per_layer, 0, 0, 0])
                layer_hc_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32] = pl.slice(hc_attn_fn, [MIX_HC, HC_DIM], [weight_layer * MIX_HC, 0])
                layer_hc_scale: pl.Tensor[[3], pl.FP32] = pl.slice(hc_attn_scale, [3], [weight_layer * 3])
                layer_hc_base: pl.Tensor[[MIX_HC], pl.FP32] = pl.slice(hc_attn_base, [MIX_HC], [weight_layer * MIX_HC])
                layer_norm_weight: pl.Tensor[[D], pl.BF16] = pl.slice(attn_norm_weight, [D], [weight_layer * D])
                layer_kv_norm: pl.Tensor[[HEAD_DIM], pl.BF16] = pl.slice(kv_norm_weight, [HEAD_DIM], [weight_layer * HEAD_DIM])
                layer_sink: pl.Tensor[[LOCAL_H], pl.FP32] = pl.slice(attn_sink, [LOCAL_H], [weight_layer * LOCAL_H])
                layer_wo_a: pl.Tensor[[LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.FP8E4M3FN] = pl.slice(wo_a, [LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], [weight_layer * LOCAL_O_GROUPS, 0, 0])
                layer_wo_a_scale: pl.Tensor[[LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], pl.INT16] = pl.slice(wo_a_scale, [LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], [weight_layer * LOCAL_O_GROUPS, 0, 0])
                layer_wo_b: pl.Tensor[[D, LOCAL_O_WIDTH], pl.FP8E4M3FN] = wo_b[weight_layer]
                layer_wo_b_scale: pl.Tensor[[LOCAL_O_WIDTH // 64, D], pl.INT16] = pl.slice(wo_b_scale, [LOCAL_O_WIDTH // 64, D], [weight_layer * (LOCAL_O_WIDTH // 64), 0])
                engram_proj1_done = empty_engram
                if layer == 0 or layer == 1 or layer == 14:
                    if layer == 0:
                        boundary_pre = pl.reshape(pre_mix, [tokens, HC_MULT])
                    else:
                        if tokens <= 32:
                            hc_post(
                                pl.slice(previous, [mhc_tokens, D], [0, 0]),
                                pl.slice(moe_residual, [mhc_tokens, HC_MULT, D], [0, 0, 0]),
                                pl.slice(moe_post, [mhc_tokens, HC_MULT, 1], [0, 0, 0]),
                                pl.slice(moe_mix, [mhc_tokens, HC_MULT, HC_MULT], [0, 0, 0]),
                                pl.slice(attn_residual, [mhc_tokens, HC_MULT, D], [0, 0, 0]),
                                D, None, 0,
                            )
                        else:
                            hc_post(
                                pl.slice(previous, [mhc_tokens, D], [0, 0]),
                                pl.slice(moe_residual, [mhc_tokens, HC_MULT, D], [0, 0, 0]),
                                pl.slice(moe_post, [mhc_tokens, HC_MULT, 1], [0, 0, 0]),
                                pl.slice(moe_mix, [mhc_tokens, HC_MULT, HC_MULT], [0, 0, 0]),
                                pl.slice(attn_residual, [mhc_tokens, HC_MULT, D], [0, 0, 0]),
                                D // 2, None, 0,
                            )
                        boundary_pre = pl.reshape(moe_pre, [tokens, HC_MULT])
                        if layer == 1:
                            engram_kv0 = pl.create_tensor([tokens, KV_OUT], dtype=pl.BF16)
                            if native_engram:
                                engram_proj1_done = engram_native_project(
                                    engram_ids, engram_payload, engram_scales,
                                    engram_payload_layer14, engram_scales_layer14,
                                    engram_wkv, engram_wkv_scale, engram_kv0, engram_kv1, tokens,
                                )
                            else:
                                _, engram_proj1_done = engram_dual_project(
                                    engram_ids, engram_window_payload, ENGRAM_SHARD_ROWS,
                                    engram_wkv, engram_wkv_scale, engram_kv0, engram_kv1, tokens, 2,
                                )
                            engram_gate_apply(
                                engram_kv0, engram_weight[0], attn_residual, attn_residual, tokens,
                            )
                        else:
                            engram_gate_apply(
                                engram_kv1, engram_weight[1], attn_residual, attn_residual, tokens,
                            )
                    hc_pre(
                        layer_residual, boundary_pre, layer_hc_fn, layer_hc_scale, layer_hc_base,
                        layer_norm_weight, attn_pre, attn_post, attn_mix, attn_norm, payload, scales,
                        HC_PRE_ROW_TILE, layer == 0,
                    )
                elif (layer - 2) % 6 == 0:
                    mega_mhc(
                        previous[:mhc_tokens, :], moe_residual, moe_pre, moe_post, moe_mix,
                        layer_hc_fn, layer_hc_scale, layer_hc_base, layer_norm_weight,
                        attn_residual, attn_pre, attn_post, attn_mix, attn_norm, payload, scales,
                    )
                if layer < 2:
                    layer_wqkv = wqkv[layer % QKV_WEIGHT_BANK_SIZE]
                    with pl.graph("swa_attention", deps=[engram_proj1_done], calendar_hash=0):
                        decode_swa(
                            payload, scales,
                            layer_wqkv,
                            layer_kv_norm,
                            layer_sink,
                            layer_wo_a, layer_wo_a_scale,
                            layer_wo_b, layer_wo_b_scale,
                            base_angles, position_ids,
                            window_slots, window_indices,
                            layer_window_cache,
                            attention_output, local_attn_tokens, None, 0,
                        )
                elif (layer - 2) % 6 == 0:
                    full_source_id = (layer - 2) // 6
                    full_compressed_cache = pl.slice(compressed_cache_pool, [compressed_blocks_per_source, C2A_STORAGE_ROWS, 1, COMPRESSED_CACHE_BYTES], [full_source_id * compressed_blocks_per_source, 0, 0, 0])
                    full_index_cache = pl.slice(index_cache_pool, [index_blocks_per_source, C2A_STORAGE_ROWS, 1, INDEX_DIM // 2], [full_source_id * index_blocks_per_source, 0, 0, 0])
                    full_index_cache_scale = pl.slice(index_cache_scale_pool, [index_blocks_per_source, C2A_STORAGE_ROWS, 1, INDEX_DIM // INDEX_CACHE_GROUP], [full_source_id * index_blocks_per_source, 0, 0, 0])
                    full_state_cache = pl.slice(state_cache_pool, [state_blocks_per_source, STATE_CAPACITY, STATE_WIDTH], [full_source_id * state_blocks_per_source, 0, 0])
                    full_c2a_compressor_wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ] = c2a_compressor_wkv[full_source_id]
                    full_c2a_compressor_wgate: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ] = c2a_compressor_wgate[full_source_id]
                    full_compressor_norm: pl.Tensor[[HEAD_DIM], pl.BF16] = pl.slice(compressor_norm_weight, [HEAD_DIM], [full_source_id * HEAD_DIM])
                    full_index_wk: pl.Tensor[[HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ] = index_wk[full_source_id]
                    full_index_norm: pl.Tensor[[INDEX_DIM], pl.BF16] = pl.slice(index_norm_weight, [INDEX_DIM], [full_source_id * INDEX_DIM])
                    full_index_weights_proj: pl.Tensor[[D, INDEX_H], pl.BF16, pl.NZ] = index_weights_proj[full_source_id]
                    layer_indexed_wqkv = wqkv_indexed[full_source_id]
                    with pl.graph("c2a_full_attention", calendar_hash=0):
                        decode_c2a_full(
                            attn_norm, payload, scales,
                            layer_indexed_wqkv,
                            layer_kv_norm,
                            layer_sink,
                            layer_wo_a, layer_wo_a_scale,
                            layer_wo_b, layer_wo_b_scale,
                            compressed_angles, position_ids,
                            window_slots, window_indices,
                            layer_window_cache,
                            full_compressed_cache,
                            token_to_req_indices, c2a_compressed_lens,
                            full_index_cache,
                            c2a_index_block_table, position_ids,
                            full_c2a_compressor_wkv, full_c2a_compressor_wgate,
                            query_start_loc, state_block_table,
                            full_state_cache, full_compressor_norm,
                            c2a_compressed_slots,
                            full_index_wk, full_index_norm,
                            full_index_weights_proj,
                            topk_indices,
                            attention_output, local_attn_tokens,
                            c2a_table_stride, c2a_table_width, c2a_schedule,
                            index_scales=full_index_cache_scale,
                        )
                else:
                    reuse_source_id = (layer - 2) // 6
                    reuse_compressed_cache = pl.slice(compressed_cache_pool, [compressed_blocks_per_source, C2A_STORAGE_ROWS, 1, COMPRESSED_CACHE_BYTES], [reuse_source_id * compressed_blocks_per_source, 0, 0, 0])
                    layer_wqkv = wqkv[(layer - reuse_source_id - 1) % QKV_WEIGHT_BANK_SIZE]
                    with pl.graph("c2a_reuse_attention", calendar_hash=0):
                        decode_reuse_attention(
                            previous[:max_token, :], moe_residual, moe_pre, moe_post, moe_mix,
                            layer_hc_fn, layer_hc_scale, layer_hc_base, layer_norm_weight,
                            attn_residual, attn_pre, attn_post, attn_mix, attn_norm, payload, scales,
                            layer_wqkv, layer_kv_norm, layer_sink,
                            layer_wo_a, layer_wo_a_scale, layer_wo_b, layer_wo_b_scale,
                            compressed_angles, position_ids,
                            window_slots, window_indices, layer_window_cache, reuse_compressed_cache, topk_indices,
                            ordinary_query, attention_output, local_attn_tokens,
                        )
            ffn_routed_base = weight_layer * N_LOCAL_EXPERTS
            ffn_hc_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32] = pl.slice(hc_ffn_fn, [MIX_HC, HC_DIM], [weight_layer * MIX_HC, 0])
            ffn_hc_scale: pl.Tensor[[3], pl.FP32] = pl.slice(hc_ffn_scale, [3], [weight_layer * 3])
            ffn_hc_base: pl.Tensor[[MIX_HC], pl.FP32] = pl.slice(hc_ffn_base, [MIX_HC], [weight_layer * MIX_HC])
            layer_ffn_norm: pl.Tensor[[D], pl.BF16] = pl.slice(ffn_norm_weight, [D], [weight_layer * D])
            ffn_gate_weight: pl.Tensor[[N_EXPERTS, D], pl.BF16] = pl.slice(gate_weight, [N_EXPERTS, D], [weight_layer * N_EXPERTS, 0])
            ffn_correction_bias: pl.Tensor[[N_EXPERTS], pl.FP32] = pl.slice(correction_bias, [N_EXPERTS], [weight_layer * N_EXPERTS])
            ffn_routed_w1: pl.Tensor[[N_LOCAL_EXPERTS, W1_DEVICE_ROWS, WEIGHT_PANEL_BYTES], pl.UINT8] = pl.slice(routed_w1, [N_LOCAL_EXPERTS, W1_DEVICE_ROWS, WEIGHT_PANEL_BYTES], [ffn_routed_base, 0, 0])
            ffn_routed_w1_scale: pl.Tensor[[N_LOCAL_EXPERTS * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0, pl.MX_B_NN] = pl.slice(routed_w1_scale, [N_LOCAL_EXPERTS * (D // MX_GROUP), MOE_INTER], [weight_layer * (N_LOCAL_EXPERTS * (D // MX_GROUP)), 0])
            ffn_routed_w2: pl.Tensor[[N_LOCAL_EXPERTS, W2_DEVICE_ROWS, WEIGHT_PANEL_BYTES], pl.UINT8] = pl.slice(routed_w2, [N_LOCAL_EXPERTS, W2_DEVICE_ROWS, WEIGHT_PANEL_BYTES], [ffn_routed_base, 0, 0])
            ffn_routed_w2_scale: pl.Tensor[[N_LOCAL_EXPERTS * (MOE_INTER // MX_GROUP), D], pl.FP8E8M0, pl.MX_B_NN] = pl.slice(routed_w2_scale, [N_LOCAL_EXPERTS * (MOE_INTER // MX_GROUP), D], [weight_layer * (N_LOCAL_EXPERTS * (MOE_INTER // MX_GROUP)), 0])
            ffn_routed_w3: pl.Tensor[[N_LOCAL_EXPERTS, W3_DEVICE_ROWS, WEIGHT_PANEL_BYTES], pl.UINT8] = pl.slice(routed_w3, [N_LOCAL_EXPERTS, W3_DEVICE_ROWS, WEIGHT_PANEL_BYTES], [ffn_routed_base, 0, 0])
            ffn_routed_w3_scale: pl.Tensor[[N_LOCAL_EXPERTS * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0, pl.MX_B_NN] = pl.slice(routed_w3_scale, [N_LOCAL_EXPERTS * (D // MX_GROUP), MOE_INTER], [weight_layer * (N_LOCAL_EXPERTS * (D // MX_GROUP)), 0])
            ffn_shared_w1: pl.Tensor[[D, MOE_INTER], pl.FP8E4M3FN] = shared_w1[weight_layer]
            ffn_shared_w1_scale: pl.Tensor[[D // MX_GROUP, MOE_INTER], pl.FP8E8M0, pl.MX_B_NN] = pl.slice(shared_w1_scale, [D // MX_GROUP, MOE_INTER], [weight_layer * (D // MX_GROUP), 0])
            ffn_shared_w2: pl.Tensor[[MOE_INTER, D], pl.FP8E4M3FN] = shared_w2[weight_layer]
            ffn_shared_w2_scale: pl.Tensor[[MOE_INTER // MX_GROUP, D], pl.FP8E8M0, pl.MX_B_NN] = pl.slice(shared_w2_scale, [MOE_INTER // MX_GROUP, D], [weight_layer * (MOE_INTER // MX_GROUP), 0])
            ffn_shared_w3: pl.Tensor[[D, MOE_INTER], pl.FP8E4M3FN] = shared_w3[weight_layer]
            ffn_shared_w3_scale: pl.Tensor[[D // MX_GROUP, MOE_INTER], pl.FP8E8M0, pl.MX_B_NN] = pl.slice(shared_w3_scale, [D // MX_GROUP, MOE_INTER], [weight_layer * (D // MX_GROUP), 0])
            with pl.graph("decode_encoder_moe", calendar_hash=moe_calendar_hash):
                _target_ffn(
                    attention_output, layer_residual, attn_pre, attn_post, attn_mix,
                    ffn_hc_fn, ffn_hc_scale, ffn_hc_base, layer_ffn_norm,
                    moe_residual, moe_pre, moe_post, moe_mix, ffn_input, moe_workspace,
                    ffn_gate_weight, ffn_correction_bias, mhc_tokens, max_token, local_moe_tokens, force_topk,
                    eplb_l2p, eplb_rc, rank, layer,
                    ffn_routed_w1, ffn_routed_w1_scale, ffn_routed_w3, ffn_routed_w3_scale, ffn_routed_w2, ffn_routed_w2_scale,
                    ffn_shared_w1, ffn_shared_w1_scale, ffn_shared_w3, ffn_shared_w3_scale, ffn_shared_w2, ffn_shared_w2_scale,
                    moe_output, use_eplb, native_layer, fused_ffn,
                )


@pl.jit.inline(auto_scope=False)
def decode_decoder(
    wqkv: pl.Tensor[[QKV_WEIGHT_BANK_SIZE, NATIVE_WEIGHT_BYTES], pl.UINT8],
    wqkv_indexed: pl.Tensor[[INDEX_SOURCE_COUNT, NATIVE_INDEXED_WEIGHT_BYTES], pl.UINT8],
    x_hc: pl.InOut[pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16]],
    pre_mix: pl.InOut[pl.Tensor[[T_DYN, HC_MULT], pl.FP32]],
    dspark_target_hidden: pl.Out[pl.Tensor[[T_DYN, DSPARK_MAIN_IN], pl.BF16]],
    hc_attn_fn: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[WEIGHT_BANK_SIZE * 3], pl.FP32],
    hc_attn_base: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * D], pl.BF16],
    kv_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], pl.INT16],
    wo_b: pl.Tensor[[WEIGHT_BANK_SIZE, D, LOCAL_O_WIDTH], pl.FP8E4M3FN],
    moe_output: pl.Tensor[[MOE_TOKENS, D], pl.BF16],
    moe_residual_storage: pl.Tensor[[DECODE_INPUT_MAX_TOKENS, HC_MULT, D], pl.BF16],
    moe_pre_storage: pl.Tensor[[DECODE_INPUT_MAX_TOKENS, HC_MULT, 1], pl.FP32],
    moe_post_storage: pl.Tensor[[DECODE_INPUT_MAX_TOKENS, HC_MULT, 1], pl.FP32],
    moe_mix_storage: pl.Tensor[[DECODE_INPUT_MAX_TOKENS, HC_MULT, HC_MULT], pl.FP32],
    compressed_angles: pl.Tensor[[ROPE_ROWS_DYN, ROPE_DIM], pl.FP32],
    window_slots: pl.Tensor[[T_DYN], pl.INT32],
    window_indices: pl.Tensor,
    window_cache_pool: pl.InOut[pl.Tensor[[FWD_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    compressed_cache_pool: pl.InOut[pl.Tensor[[FWD_CMP_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]],
    token_to_req_indices: pl.Tensor[[T_DYN], pl.INT32],
    position_ids: pl.Tensor[[T_DYN], pl.INT32],
    index_cache_pool: pl.InOut[pl.Tensor[[FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // 2], pl.UINT8]],
    index_cache_scale_pool: pl.InOut[
        pl.Tensor[[FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.FP8E8M0]
    ],
    c1a_index_block_table: pl.Tensor[[B_DYN, FWD_C1A_TABLE_DYN], pl.INT32],
    c2a_compressor_wkv: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.NZ],
    c2a_compressor_wgate: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.NZ],
    c1a_compressor_wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    query_start_loc: pl.Tensor[[Q_START_DYN], pl.INT32],
    state_block_table: pl.Tensor[[B_DYN, 1], pl.INT32],
    state_cache_pool: pl.InOut[pl.Tensor[[FWD_STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32]],
    compressor_norm_weight: pl.Tensor[[KV_SOURCE_COUNT * HEAD_DIM], pl.BF16],
    c1a_compressed_slots: pl.Tensor[[T_DYN], pl.INT64],
    index_wk: pl.Tensor[[INDEX_SOURCE_COUNT, HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ],
    index_norm_weight: pl.Tensor[[INDEX_SOURCE_COUNT * INDEX_DIM], pl.BF16],
    index_weights_proj: pl.Tensor[[INDEX_SOURCE_COUNT, D, INDEX_H], pl.BF16, pl.NZ],
    hc_ffn_fn: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[WEIGHT_BANK_SIZE * 3], pl.FP32],
    hc_ffn_base: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC], pl.FP32],
    ffn_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * D], pl.BF16],
    gate_weight: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, D], pl.BF16],
    correction_bias: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS], pl.FP32],
    routed_w1: pl.Tensor[[WEIGHT_BANK_SIZE * N_LOCAL_EXPERTS, W1_DEVICE_ROWS, WEIGHT_PANEL_BYTES], pl.UINT8],
    routed_w2: pl.Tensor[[WEIGHT_BANK_SIZE * N_LOCAL_EXPERTS, W2_DEVICE_ROWS, WEIGHT_PANEL_BYTES], pl.UINT8],
    routed_w3: pl.Tensor[[WEIGHT_BANK_SIZE * N_LOCAL_EXPERTS, W3_DEVICE_ROWS, WEIGHT_PANEL_BYTES], pl.UINT8],
    shared_w1: pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    shared_w2: pl.Tensor[[WEIGHT_BANK_SIZE, MOE_INTER, D], pl.FP8E4M3FN],
    shared_w3: pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    moe_workspace: pld.DistributedTensor,
    local_moe_tokens: pl.Scalar[pl.INT32],
    local_attn_tokens: pl.Scalar[pl.INT32],
    rank: pl.Scalar[pl.INT32],
    wo_b_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (LOCAL_O_WIDTH // 64), D], pl.INT16],
    routed_w1_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (N_LOCAL_EXPERTS * (D // MX_GROUP)), MOE_INTER], pl.FP8E8M0],
    routed_w2_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (N_LOCAL_EXPERTS * (MOE_INTER // MX_GROUP)), D], pl.FP8E8M0],
    routed_w3_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (N_LOCAL_EXPERTS * (D // MX_GROUP)), MOE_INTER], pl.FP8E8M0],
    shared_w1_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0],
    shared_w2_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (MOE_INTER // MX_GROUP), D], pl.FP8E8M0],
    shared_w3_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0],
    eplb_l2p: pl.Tensor,
    eplb_rc: pl.Tensor,
    max_token: pl.Scalar[pl.INDEX],
    use_eplb: pl.constexpr = False,
):
    x_hc.bind_dynamic(0, T_DYN)
    pre_mix.bind_dynamic(0, T_DYN)
    dspark_target_hidden.bind_dynamic(0, T_DYN)
    window_cache_pool.bind_dynamic(0, FWD_ORI_BLOCKS_DYN)
    compressed_cache_pool.bind_dynamic(0, FWD_CMP_BLOCKS_DYN)
    index_cache_pool.bind_dynamic(0, FWD_INDEX_BLOCKS_DYN)
    index_cache_scale_pool.bind_dynamic(0, FWD_INDEX_BLOCKS_DYN)
    c1a_compressed_slots.bind_dynamic(0, T_DYN)
    c1a_index_block_table.bind_dynamic(0, B_DYN)
    c1a_index_block_table.bind_dynamic(1, FWD_C1A_TABLE_DYN)
    state_cache_pool.bind_dynamic(0, FWD_STATE_BLOCKS_DYN)
    tokens = pl.tensor.dim(x_hc, 0)
    moe_residual = pl.slice(moe_residual_storage, [tokens, HC_MULT, D], [0, 0, 0])
    moe_pre = pl.slice(moe_pre_storage, [tokens, HC_MULT, 1], [0, 0, 0])
    moe_post = pl.slice(moe_post_storage, [tokens, HC_MULT, 1], [0, 0, 0])
    moe_mix = pl.slice(moe_mix_storage, [tokens, HC_MULT, HC_MULT], [0, 0, 0])
    position_ids.bind_dynamic(0, T_DYN)
    attention_output = pl.create_tensor([tokens, D], dtype=pl.BF16)
    c1a_compressed_lens = pl.create_tensor([tokens], dtype=pl.INT32)
    prepare_compressed_lens(position_ids, c1a_compressed_lens, 0, attention_output, local_attn_tokens, max_token)
    window_blocks_per_layer = pl.tensor.dim(window_cache_pool, 0) // N_LAYERS
    compressed_blocks_per_source = pl.tensor.dim(compressed_cache_pool, 0) // COMPRESSED_SOURCE_UNITS
    index_blocks_per_source = pl.tensor.dim(index_cache_pool, 0) // COMPRESSED_SOURCE_UNITS
    attn_norm = pl.create_tensor([tokens, D], dtype=pl.BF16)
    payload = pl.create_tensor([tokens, D], dtype=pl.FP8E4M3FN)
    scales = pl.create_tensor([D // 64, (tokens + 3) // 4 * 4], dtype=pl.INT16)
    attn_residual = pl.create_tensor([tokens, HC_MULT, D], dtype=pl.BF16)
    attn_pre = pl.create_tensor([tokens, HC_MULT, 1], dtype=pl.FP32)
    attn_post = pl.create_tensor([tokens, HC_MULT, 1], dtype=pl.FP32)
    attn_mix = pl.create_tensor([tokens, HC_MULT, HC_MULT], dtype=pl.FP32)
    ffn_input = pl.create_tensor([tokens, D], dtype=pl.BF16)
    previous = pl.slice(moe_output, [tokens, D], [0, 0])
    topk_indices = pl.create_tensor([tokens, INDEX_TOPK], dtype=pl.INT32)
    ordinary_query = pl.create_tensor([tokens, LOCAL_H * HEAD_DIM], dtype=pl.BF16)
    # Sparse prepare reads candidate IDs with a fixed 2048-block pitch.
    pool_block_ids = pl.create_tensor([tokens, CANDIDATE_TOPK_BLOCKS], dtype=pl.INT32)
    has_local_work = local_attn_tokens > 0 or local_moe_tokens > 0
    # Distinguish an idle rank from attention-only work and live Gate routes.
    moe_calendar_hash = pl.cast(not has_local_work, pl.INT64) + pl.cast(local_moe_tokens == 0, pl.INT64)
    mhc_tokens = pl.cast(0, pl.INDEX)
    if has_local_work:
        mhc_tokens = max_token
    fused_ffn = _can_fuse_target_ffn(mhc_tokens)
    force_topk = pl.create_tensor([MOE_TOKENS, TOPK], dtype=pl.INT32)
    if BALANCED_ROUTING and not use_eplb and not fused_ffn:
        initialize_balanced_routes(force_topk, local_moe_tokens, rank, N_LOCAL_EXPERTS, TOPK)
    c1a_table_stride = pl.tensor.dim(c1a_index_block_table, 1)
    c1a_table_width = pl.tensor.dim(c1a_index_block_table, 1)
    mapping, physical, kv_splits, compact, stats, range_costs, compact_lens = make_paged_sparse_workspace(
        tokens, c1a_table_stride, C1A_STORAGE_ROWS,
    )
    for layer in pl.range(20, 40):
        with pl.scope():
            weight_layer = layer % WEIGHT_BANK_SIZE
            if NATIVE_W13:
                native_layer = layer + 1
            else:
                native_layer = 0
            if has_local_work:
                layer_window_cache = pl.slice(window_cache_pool, [window_blocks_per_layer, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], [layer * window_blocks_per_layer, 0, 0, 0])
                layer_source_id = 3
                layer_compressed_cache_units = pl.slice(compressed_cache_pool, [2 * compressed_blocks_per_source, COMPRESSED_POOL_UNIT_ROWS, 1, COMPRESSED_CACHE_BYTES], [layer_source_id * compressed_blocks_per_source, 0, 0, 0])
                layer_compressed_cache = pl.reshape(layer_compressed_cache_units, [compressed_blocks_per_source, C1A_STORAGE_ROWS, 1, COMPRESSED_CACHE_BYTES])
                layer_hc_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32] = pl.slice(hc_attn_fn, [MIX_HC, HC_DIM], [weight_layer * MIX_HC, 0])
                layer_hc_scale: pl.Tensor[[3], pl.FP32] = pl.slice(hc_attn_scale, [3], [weight_layer * 3])
                layer_hc_base: pl.Tensor[[MIX_HC], pl.FP32] = pl.slice(hc_attn_base, [MIX_HC], [weight_layer * MIX_HC])
                layer_norm_weight: pl.Tensor[[D], pl.BF16] = pl.slice(attn_norm_weight, [D], [weight_layer * D])
                layer_kv_norm: pl.Tensor[[HEAD_DIM], pl.BF16] = pl.slice(kv_norm_weight, [HEAD_DIM], [weight_layer * HEAD_DIM])
                layer_sink: pl.Tensor[[LOCAL_H], pl.FP32] = pl.slice(attn_sink, [LOCAL_H], [weight_layer * LOCAL_H])
                layer_wo_a: pl.Tensor[[LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.FP8E4M3FN] = pl.slice(wo_a, [LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], [weight_layer * LOCAL_O_GROUPS, 0, 0])
                layer_wo_a_scale: pl.Tensor[[LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], pl.INT16] = pl.slice(wo_a_scale, [LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], [weight_layer * LOCAL_O_GROUPS, 0, 0])
                layer_wo_b: pl.Tensor[[D, LOCAL_O_WIDTH], pl.FP8E4M3FN] = wo_b[weight_layer]
                layer_wo_b_scale: pl.Tensor[[LOCAL_O_WIDTH // 64, D], pl.INT16] = pl.slice(wo_b_scale, [LOCAL_O_WIDTH // 64, D], [weight_layer * (LOCAL_O_WIDTH // 64), 0])
                hc_ready = pl.system.task_invalid()
                if (layer - 20) % 4 == 0:
                    hc_ready = mega_mhc(
                        previous[:mhc_tokens, :], moe_residual, moe_pre, moe_post, moe_mix,
                        layer_hc_fn, layer_hc_scale, layer_hc_base, layer_norm_weight,
                        attn_residual, attn_pre, attn_post, attn_mix, attn_norm, payload, scales,
                    )
                else:
                    indexed_layers_before = C2A_SOURCE_COUNT + 1 + (layer - 20) // 4
                    ordinary_weight_layer = (layer - indexed_layers_before) % QKV_WEIGHT_BANK_SIZE
                    layer_wqkv = wqkv[ordinary_weight_layer]
                    with pl.graph("c1a_reuse_attention", calendar_hash=0):
                        decode_reuse_attention(
                            previous[:max_token, :], moe_residual, moe_pre, moe_post, moe_mix,
                            layer_hc_fn, layer_hc_scale, layer_hc_base, layer_norm_weight,
                            attn_residual, attn_pre, attn_post, attn_mix, attn_norm, payload, scales,
                            layer_wqkv, layer_kv_norm, layer_sink,
                            layer_wo_a, layer_wo_a_scale, layer_wo_b, layer_wo_b_scale,
                            compressed_angles, position_ids,
                            window_slots, window_indices, layer_window_cache, layer_compressed_cache, topk_indices,
                            ordinary_query, attention_output, local_attn_tokens,
                        )
                if DSPARK_TARGET_LAYER_IDS[0] <= layer and layer <= DSPARK_LAST_TARGET_LAYER:
                    target_column = pl.cast((layer - DSPARK_TARGET_LAYER_IDS[0]) * D, pl.INT32)
                    residual_rows = pl.reshape(attn_residual, [tokens, HC_MULT * D])
                    hc_capture(residual_rows, dspark_target_hidden, local_moe_tokens, target_column, max_token, True)
                if layer == 20:
                    full_index_source_id = 3
                    full_index_cache_units = pl.slice(index_cache_pool, [2 * index_blocks_per_source, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // 2], [full_index_source_id * index_blocks_per_source, 0, 0, 0])
                    full_index_cache = pl.reshape(full_index_cache_units, [index_blocks_per_source, C1A_STORAGE_ROWS, 1, INDEX_DIM // 2])
                    full_index_cache_scale_units = pl.slice(index_cache_scale_pool, [2 * index_blocks_per_source, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // INDEX_CACHE_GROUP], [full_index_source_id * index_blocks_per_source, 0, 0, 0])
                    full_index_cache_scale = pl.reshape(full_index_cache_scale_units, [index_blocks_per_source, C1A_STORAGE_ROWS, 1, INDEX_DIM // INDEX_CACHE_GROUP])
                    full_compressor_norm: pl.Tensor[[HEAD_DIM], pl.BF16] = pl.slice(compressor_norm_weight, [HEAD_DIM], [layer_source_id * HEAD_DIM])
                    full_index_wk: pl.Tensor[[HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ] = index_wk[full_index_source_id]
                    full_index_norm: pl.Tensor[[INDEX_DIM], pl.BF16] = pl.slice(index_norm_weight, [INDEX_DIM], [full_index_source_id * INDEX_DIM])
                    full_index_weights_proj: pl.Tensor[[D, INDEX_H], pl.BF16, pl.NZ] = index_weights_proj[full_index_source_id]
                    layer_indexed_wqkv = wqkv_indexed[full_index_source_id]
                    with pl.graph("c1a_full_attention", calendar_hash=0):
                        decode_c1a_full(
                            attn_norm, payload, scales,
                            layer_indexed_wqkv,
                            layer_kv_norm,
                            layer_sink,
                            layer_wo_a, layer_wo_a_scale,
                            layer_wo_b, layer_wo_b_scale,
                            compressed_angles, position_ids,
                            window_slots, window_indices,
                            layer_window_cache,
                            layer_compressed_cache,
                            token_to_req_indices, c1a_compressed_lens,
                            full_index_cache,
                            c1a_index_block_table,
                            c1a_compressor_wkv, full_compressor_norm,
                            c1a_compressed_slots,
                            full_index_wk, full_index_norm,
                            full_index_weights_proj,
                            topk_indices, pool_block_ids,
                            attention_output, local_attn_tokens,
                            c1a_table_stride, c1a_table_width,
                            index_scales=full_index_cache_scale,
                        )
                elif (layer - 20) % 4 == 0:
                    # Build compact KV at layer 24 and reuse it at 28, 32 and 36.
                    reindex_index_source_id = (layer - 24) // 4 + 4
                    reindex_index_cache_units = pl.slice(index_cache_pool, [2 * index_blocks_per_source, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // 2], [layer_source_id * index_blocks_per_source, 0, 0, 0])
                    reindex_index_cache = pl.reshape(reindex_index_cache_units, [index_blocks_per_source, C1A_STORAGE_ROWS, 1, INDEX_DIM // 2])
                    reindex_index_cache_scale_units = pl.slice(index_cache_scale_pool, [2 * index_blocks_per_source, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // INDEX_CACHE_GROUP], [layer_source_id * index_blocks_per_source, 0, 0, 0])
                    reindex_index_cache_scale = pl.reshape(reindex_index_cache_scale_units, [index_blocks_per_source, C1A_STORAGE_ROWS, 1, INDEX_DIM // INDEX_CACHE_GROUP])
                    reindex_index_weights_proj: pl.Tensor[[D, INDEX_H], pl.BF16, pl.NZ] = index_weights_proj[reindex_index_source_id]
                    layer_indexed_wqkv = wqkv_indexed[reindex_index_source_id]
                    if layer == 24:
                        index_ready = pl.system.task_invalid()
                        decode_rows = pl.min(max_token, DECODE_MAX_TOKENS)
                        if decode_rows > 4 and decode_rows <= 64:
                            index_ready = hc_ready
                        with pl.graph("c1a_reindex_first_attention", deps=[index_ready], calendar_hash=0):
                            decode_c1a_reindex(
                                attn_norm, payload, scales,
                                layer_indexed_wqkv,
                                layer_kv_norm,
                                layer_sink,
                                layer_wo_a, layer_wo_a_scale,
                                layer_wo_b, layer_wo_b_scale,
                                compressed_angles, position_ids,
                                window_slots, window_indices,
                                layer_window_cache,
                                layer_compressed_cache,
                                token_to_req_indices, c1a_compressed_lens,
                                reindex_index_cache,
                                c1a_index_block_table,
                                pool_block_ids,
                                reindex_index_weights_proj,
                                mapping, physical, kv_splits, compact, stats, range_costs, compact_lens, True,
                                topk_indices,
                                attention_output, local_attn_tokens,
                                c1a_table_stride, c1a_table_width,
                                index_scales=reindex_index_cache_scale,
                            )
                    else:
                        with pl.graph("c1a_reindex_reuse_attention", calendar_hash=0):
                            decode_c1a_reindex(
                                attn_norm, payload, scales,
                                layer_indexed_wqkv,
                                layer_kv_norm,
                                layer_sink,
                                layer_wo_a, layer_wo_a_scale,
                                layer_wo_b, layer_wo_b_scale,
                                compressed_angles, position_ids,
                                window_slots, window_indices,
                                layer_window_cache,
                                layer_compressed_cache,
                                token_to_req_indices, c1a_compressed_lens,
                                reindex_index_cache,
                                c1a_index_block_table,
                                pool_block_ids,
                                reindex_index_weights_proj,
                                mapping, physical, kv_splits, compact, stats, range_costs, compact_lens, False,
                                topk_indices,
                                attention_output, local_attn_tokens,
                                c1a_table_stride, c1a_table_width,
                                index_scales=reindex_index_cache_scale,
                            )
            ffn_routed_base = weight_layer * N_LOCAL_EXPERTS
            ffn_hc_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32] = pl.slice(hc_ffn_fn, [MIX_HC, HC_DIM], [weight_layer * MIX_HC, 0])
            ffn_hc_scale: pl.Tensor[[3], pl.FP32] = pl.slice(hc_ffn_scale, [3], [weight_layer * 3])
            ffn_hc_base: pl.Tensor[[MIX_HC], pl.FP32] = pl.slice(hc_ffn_base, [MIX_HC], [weight_layer * MIX_HC])
            layer_ffn_norm: pl.Tensor[[D], pl.BF16] = pl.slice(ffn_norm_weight, [D], [weight_layer * D])
            ffn_gate_weight: pl.Tensor[[N_EXPERTS, D], pl.BF16] = pl.slice(gate_weight, [N_EXPERTS, D], [weight_layer * N_EXPERTS, 0])
            ffn_correction_bias: pl.Tensor[[N_EXPERTS], pl.FP32] = pl.slice(correction_bias, [N_EXPERTS], [weight_layer * N_EXPERTS])
            ffn_routed_w1: pl.Tensor[[N_LOCAL_EXPERTS, W1_DEVICE_ROWS, WEIGHT_PANEL_BYTES], pl.UINT8] = pl.slice(routed_w1, [N_LOCAL_EXPERTS, W1_DEVICE_ROWS, WEIGHT_PANEL_BYTES], [ffn_routed_base, 0, 0])
            ffn_routed_w1_scale: pl.Tensor[[N_LOCAL_EXPERTS * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0, pl.MX_B_NN] = pl.slice(routed_w1_scale, [N_LOCAL_EXPERTS * (D // MX_GROUP), MOE_INTER], [weight_layer * (N_LOCAL_EXPERTS * (D // MX_GROUP)), 0])
            ffn_routed_w2: pl.Tensor[[N_LOCAL_EXPERTS, W2_DEVICE_ROWS, WEIGHT_PANEL_BYTES], pl.UINT8] = pl.slice(routed_w2, [N_LOCAL_EXPERTS, W2_DEVICE_ROWS, WEIGHT_PANEL_BYTES], [ffn_routed_base, 0, 0])
            ffn_routed_w2_scale: pl.Tensor[[N_LOCAL_EXPERTS * (MOE_INTER // MX_GROUP), D], pl.FP8E8M0, pl.MX_B_NN] = pl.slice(routed_w2_scale, [N_LOCAL_EXPERTS * (MOE_INTER // MX_GROUP), D], [weight_layer * (N_LOCAL_EXPERTS * (MOE_INTER // MX_GROUP)), 0])
            ffn_routed_w3: pl.Tensor[[N_LOCAL_EXPERTS, W3_DEVICE_ROWS, WEIGHT_PANEL_BYTES], pl.UINT8] = pl.slice(routed_w3, [N_LOCAL_EXPERTS, W3_DEVICE_ROWS, WEIGHT_PANEL_BYTES], [ffn_routed_base, 0, 0])
            ffn_routed_w3_scale: pl.Tensor[[N_LOCAL_EXPERTS * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0, pl.MX_B_NN] = pl.slice(routed_w3_scale, [N_LOCAL_EXPERTS * (D // MX_GROUP), MOE_INTER], [weight_layer * (N_LOCAL_EXPERTS * (D // MX_GROUP)), 0])
            ffn_shared_w1: pl.Tensor[[D, MOE_INTER], pl.FP8E4M3FN] = shared_w1[weight_layer]
            ffn_shared_w1_scale: pl.Tensor[[D // MX_GROUP, MOE_INTER], pl.FP8E8M0, pl.MX_B_NN] = pl.slice(shared_w1_scale, [D // MX_GROUP, MOE_INTER], [weight_layer * (D // MX_GROUP), 0])
            ffn_shared_w2: pl.Tensor[[MOE_INTER, D], pl.FP8E4M3FN] = shared_w2[weight_layer]
            ffn_shared_w2_scale: pl.Tensor[[MOE_INTER // MX_GROUP, D], pl.FP8E8M0, pl.MX_B_NN] = pl.slice(shared_w2_scale, [MOE_INTER // MX_GROUP, D], [weight_layer * (MOE_INTER // MX_GROUP), 0])
            ffn_shared_w3: pl.Tensor[[D, MOE_INTER], pl.FP8E4M3FN] = shared_w3[weight_layer]
            ffn_shared_w3_scale: pl.Tensor[[D // MX_GROUP, MOE_INTER], pl.FP8E8M0, pl.MX_B_NN] = pl.slice(shared_w3_scale, [D // MX_GROUP, MOE_INTER], [weight_layer * (D // MX_GROUP), 0])
            next_pre = moe_pre
            if layer == N_LAYERS - 1:
                next_pre = pl.reshape(pre_mix, [tokens, HC_MULT, 1])
            with pl.graph("decode_decoder_moe", calendar_hash=moe_calendar_hash):
                _target_ffn(
                    attention_output, attn_residual, attn_pre, attn_post, attn_mix,
                    ffn_hc_fn, ffn_hc_scale, ffn_hc_base, layer_ffn_norm,
                    moe_residual, next_pre, moe_post, moe_mix, ffn_input, moe_workspace,
                    ffn_gate_weight, ffn_correction_bias, mhc_tokens, max_token, local_moe_tokens, force_topk,
                    eplb_l2p, eplb_rc, rank, layer,
                    ffn_routed_w1, ffn_routed_w1_scale, ffn_routed_w3, ffn_routed_w3_scale, ffn_routed_w2, ffn_routed_w2_scale,
                    ffn_shared_w1, ffn_shared_w1_scale, ffn_shared_w3, ffn_shared_w3_scale, ffn_shared_w2, ffn_shared_w2_scale,
                    moe_output, use_eplb, native_layer, fused_ffn,
                )
    if has_local_work:
        hc_post(
            pl.slice(previous, [mhc_tokens, D], [0, 0]),
            pl.slice(moe_residual, [mhc_tokens, HC_MULT, D], [0, 0, 0]),
            pl.slice(moe_post, [mhc_tokens, HC_MULT, 1], [0, 0, 0]),
            pl.slice(moe_mix, [mhc_tokens, HC_MULT, HC_MULT], [0, 0, 0]),
            pl.slice(x_hc, [mhc_tokens, HC_MULT, D], [0, 0, 0]),
            D // 2, None, 0,
        )
    else:
        # Order downstream head/LM-head tasks after the final collective MoE
        # exchange when this DP rank skips local attention and HC updates.
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="decode_idle_barrier", allow_early_resolve=False):
            moe_anchor = pl.read(previous, [0, 0])
            x_anchor = pl.read(x_hc, [0, 0, 0])
            pl.write(previous, [0, 0], moe_anchor)
            pl.write(x_hc, [0, 0, 0], x_anchor)
    return x_hc


@pl.jit.inline(auto_scope=False)
def decode_fwd(
    engram_ids: pl.Tensor[[2 * T_DYN * N_HASH_COLS, 1], pl.INT32],
    engram_payload: pld.DistributedTensor[[2 * ENGRAM_SHARD_ROWS, ENGRAM_ROW_BYTES], pl.UINT8],
    engram_wkv: pl.Tensor[[2, ENGRAM_K, ENGRAM_WEIGHT_N], pl.FP8E4M3FN],
    engram_wkv_scale: pl.Tensor[[2 * (ENGRAM_K // 32), ENGRAM_WEIGHT_N], pl.FP8E8M0],
    engram_weight: pl.Tensor[[2, HC_MULT, D], pl.FP32],
    wqkv: pl.Tensor[[QKV_WEIGHT_BANK_SIZE, NATIVE_WEIGHT_BYTES], pl.UINT8],
    wqkv_indexed: pl.Tensor[[INDEX_SOURCE_COUNT, NATIVE_INDEXED_WEIGHT_BYTES], pl.UINT8],
    x_hc: pl.InOut[pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16]],
    pre_mix: pl.InOut[pl.Tensor[[T_DYN, HC_MULT], pl.FP32]],
    dspark_target_hidden: pl.Out[pl.Tensor[[T_DYN, DSPARK_MAIN_IN], pl.BF16]],
    hc_attn_fn: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[WEIGHT_BANK_SIZE * 3], pl.FP32],
    hc_attn_base: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * D], pl.BF16],
    kv_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], pl.INT16],
    wo_b: pl.Tensor[[WEIGHT_BANK_SIZE, D, LOCAL_O_WIDTH], pl.FP8E4M3FN],
    qkv_rope_tables: pl.Tensor[[2, ROPE_ROWS_DYN, ROPE_DIM], pl.FP32],
    window_slots: pl.Tensor[[T_DYN], pl.INT32],
    window_indices: pl.Tensor,
    window_cache_pool: pl.InOut[pl.Tensor[[FWD_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    compressed_cache_pool: pl.InOut[pl.Tensor[[FWD_CMP_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]],
    token_to_req_indices: pl.Tensor[[T_DYN], pl.INT32],
    position_ids: pl.Tensor[[T_DYN], pl.INT32],
    index_cache_pool: pl.InOut[pl.Tensor[[FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // 2], pl.UINT8]],
    index_cache_scale_pool: pl.InOut[
        pl.Tensor[[FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.FP8E8M0]
    ],
    c2a_index_block_table: pl.Tensor[[B_DYN, FWD_C2A_TABLE_DYN], pl.INT32],
    c1a_index_block_table: pl.Tensor[[B_DYN, FWD_C1A_TABLE_DYN], pl.INT32],
    c2a_compressor_wkv: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.NZ],
    c2a_compressor_wgate: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.NZ],
    c1a_compressor_wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    query_start_loc: pl.Tensor[[Q_START_DYN], pl.INT32],
    state_block_table: pl.Tensor[[B_DYN, 1], pl.INT32],
    state_cache_pool: pl.InOut[pl.Tensor[[FWD_STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32]],
    compressor_norm_weight: pl.Tensor[[KV_SOURCE_COUNT * HEAD_DIM], pl.BF16],
    c2a_compressed_slots: pl.Tensor[[T_DYN], pl.INT64],
    c1a_compressed_slots: pl.Tensor[[T_DYN], pl.INT64],
    index_wk: pl.Tensor[[INDEX_SOURCE_COUNT, HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ],
    index_norm_weight: pl.Tensor[[INDEX_SOURCE_COUNT * INDEX_DIM], pl.BF16],
    index_weights_proj: pl.Tensor[[INDEX_SOURCE_COUNT, D, INDEX_H], pl.BF16, pl.NZ],
    hc_ffn_fn: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[WEIGHT_BANK_SIZE * 3], pl.FP32],
    hc_ffn_base: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC], pl.FP32],
    ffn_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * D], pl.BF16],
    gate_weight: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, D], pl.BF16],
    correction_bias: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS], pl.FP32],
    routed_w1: pl.Tensor[[WEIGHT_BANK_SIZE * N_LOCAL_EXPERTS, W1_DEVICE_ROWS, WEIGHT_PANEL_BYTES], pl.UINT8],
    routed_w2: pl.Tensor[[WEIGHT_BANK_SIZE * N_LOCAL_EXPERTS, W2_DEVICE_ROWS, WEIGHT_PANEL_BYTES], pl.UINT8],
    routed_w3: pl.Tensor[[WEIGHT_BANK_SIZE * N_LOCAL_EXPERTS, W3_DEVICE_ROWS, WEIGHT_PANEL_BYTES], pl.UINT8],
    shared_w1: pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    shared_w2: pl.Tensor[[WEIGHT_BANK_SIZE, MOE_INTER, D], pl.FP8E4M3FN],
    shared_w3: pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    moe_workspace: pld.DistributedTensor,
    local_moe_tokens: pl.Scalar[pl.INT32],
    local_attn_tokens: pl.Scalar[pl.INT32],
    rank: pl.Scalar[pl.INT32],
    wo_b_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (LOCAL_O_WIDTH // 64), D], pl.INT16],
    routed_w1_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (N_LOCAL_EXPERTS * (D // MX_GROUP)), MOE_INTER], pl.FP8E8M0],
    routed_w2_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (N_LOCAL_EXPERTS * (MOE_INTER // MX_GROUP)), D], pl.FP8E8M0],
    routed_w3_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (N_LOCAL_EXPERTS * (D // MX_GROUP)), MOE_INTER], pl.FP8E8M0],
    shared_w1_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0],
    shared_w2_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (MOE_INTER // MX_GROUP), D], pl.FP8E8M0],
    shared_w3_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0],
    eplb_l2p: pl.Tensor,
    eplb_rc: pl.Tensor,
    max_token: pl.Scalar[pl.INDEX],
    use_eplb: pl.constexpr = False,
):
    result, mix = _decode_fwd_impl(
        engram_ids, engram_payload, engram_ids, engram_ids, engram_ids, engram_ids, False, engram_wkv,
        engram_wkv_scale, engram_weight, wqkv, wqkv_indexed, x_hc, pre_mix, dspark_target_hidden, hc_attn_fn,
        hc_attn_scale, hc_attn_base, attn_norm_weight, kv_norm_weight, attn_sink, wo_a, wo_a_scale, wo_b,
        qkv_rope_tables, window_slots, window_indices, window_cache_pool, compressed_cache_pool,
        token_to_req_indices, position_ids, index_cache_pool, index_cache_scale_pool, c2a_index_block_table,
        c1a_index_block_table, c2a_compressor_wkv, c2a_compressor_wgate, c1a_compressor_wkv, query_start_loc,
        state_block_table, state_cache_pool, compressor_norm_weight, c2a_compressed_slots, c1a_compressed_slots,
        index_wk, index_norm_weight, index_weights_proj, hc_ffn_fn, hc_ffn_scale, hc_ffn_base, ffn_norm_weight,
        gate_weight, correction_bias, routed_w1, routed_w2, routed_w3, shared_w1, shared_w2, shared_w3,
        moe_workspace, local_moe_tokens, local_attn_tokens, rank, wo_b_scale, routed_w1_scale, routed_w2_scale,
        routed_w3_scale, shared_w1_scale, shared_w2_scale, shared_w3_scale, eplb_l2p, eplb_rc, max_token, use_eplb=use_eplb,
    )
    return result, mix


@pl.jit.inline(auto_scope=False)
def _decode_fwd_impl(
    engram_ids: pl.Tensor[[2 * T_DYN * N_HASH_COLS, 1], pl.INT32],
    engram_window_payload: pld.DistributedTensor,
    engram_scales: pl.Tensor, engram_payload: pl.Tensor,
    engram_scales_layer14: pl.Tensor, engram_payload_layer14: pl.Tensor,
    native_engram: pl.constexpr,
    engram_wkv: pl.Tensor[[2, ENGRAM_K, ENGRAM_WEIGHT_N], pl.FP8E4M3FN],
    engram_wkv_scale: pl.Tensor[[2 * (ENGRAM_K // 32), ENGRAM_WEIGHT_N], pl.FP8E8M0],
    engram_weight: pl.Tensor[[2, HC_MULT, D], pl.FP32],
    wqkv: pl.Tensor[[QKV_WEIGHT_BANK_SIZE, NATIVE_WEIGHT_BYTES], pl.UINT8],
    wqkv_indexed: pl.Tensor[[INDEX_SOURCE_COUNT, NATIVE_INDEXED_WEIGHT_BYTES], pl.UINT8],
    x_hc: pl.InOut[pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16]],
    pre_mix: pl.InOut[pl.Tensor[[T_DYN, HC_MULT], pl.FP32]],
    dspark_target_hidden: pl.Out[pl.Tensor[[T_DYN, DSPARK_MAIN_IN], pl.BF16]],
    hc_attn_fn: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[WEIGHT_BANK_SIZE * 3], pl.FP32],
    hc_attn_base: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * D], pl.BF16],
    kv_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], pl.INT16],
    wo_b: pl.Tensor[[WEIGHT_BANK_SIZE, D, LOCAL_O_WIDTH], pl.FP8E4M3FN],
    qkv_rope_tables: pl.Tensor[[2, ROPE_ROWS_DYN, ROPE_DIM], pl.FP32],
    window_slots: pl.Tensor[[T_DYN], pl.INT32],
    window_indices: pl.Tensor,
    window_cache_pool: pl.InOut[pl.Tensor[[FWD_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    compressed_cache_pool: pl.InOut[pl.Tensor[[FWD_CMP_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]],
    token_to_req_indices: pl.Tensor[[T_DYN], pl.INT32],
    position_ids: pl.Tensor[[T_DYN], pl.INT32],
    index_cache_pool: pl.InOut[pl.Tensor[[FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // 2], pl.UINT8]],
    index_cache_scale_pool: pl.InOut[
        pl.Tensor[[FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.FP8E8M0]
    ],
    c2a_index_block_table: pl.Tensor[[B_DYN, FWD_C2A_TABLE_DYN], pl.INT32],
    c1a_index_block_table: pl.Tensor[[B_DYN, FWD_C1A_TABLE_DYN], pl.INT32],
    c2a_compressor_wkv: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.NZ],
    c2a_compressor_wgate: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.NZ],
    c1a_compressor_wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    query_start_loc: pl.Tensor[[Q_START_DYN], pl.INT32],
    state_block_table: pl.Tensor[[B_DYN, 1], pl.INT32],
    state_cache_pool: pl.InOut[pl.Tensor[[FWD_STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32]],
    compressor_norm_weight: pl.Tensor[[KV_SOURCE_COUNT * HEAD_DIM], pl.BF16],
    c2a_compressed_slots: pl.Tensor[[T_DYN], pl.INT64],
    c1a_compressed_slots: pl.Tensor[[T_DYN], pl.INT64],
    index_wk: pl.Tensor[[INDEX_SOURCE_COUNT, HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ],
    index_norm_weight: pl.Tensor[[INDEX_SOURCE_COUNT * INDEX_DIM], pl.BF16],
    index_weights_proj: pl.Tensor[[INDEX_SOURCE_COUNT, D, INDEX_H], pl.BF16, pl.NZ],
    hc_ffn_fn: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[WEIGHT_BANK_SIZE * 3], pl.FP32],
    hc_ffn_base: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC], pl.FP32],
    ffn_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * D], pl.BF16],
    gate_weight: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, D], pl.BF16],
    correction_bias: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS], pl.FP32],
    routed_w1: pl.Tensor[[WEIGHT_BANK_SIZE * N_LOCAL_EXPERTS, W1_DEVICE_ROWS, WEIGHT_PANEL_BYTES], pl.UINT8],
    routed_w2: pl.Tensor[[WEIGHT_BANK_SIZE * N_LOCAL_EXPERTS, W2_DEVICE_ROWS, WEIGHT_PANEL_BYTES], pl.UINT8],
    routed_w3: pl.Tensor[[WEIGHT_BANK_SIZE * N_LOCAL_EXPERTS, W3_DEVICE_ROWS, WEIGHT_PANEL_BYTES], pl.UINT8],
    shared_w1: pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    shared_w2: pl.Tensor[[WEIGHT_BANK_SIZE, MOE_INTER, D], pl.FP8E4M3FN],
    shared_w3: pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    moe_workspace: pld.DistributedTensor,
    local_moe_tokens: pl.Scalar[pl.INT32],
    local_attn_tokens: pl.Scalar[pl.INT32],
    rank: pl.Scalar[pl.INT32],
    wo_b_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (LOCAL_O_WIDTH // 64), D], pl.INT16],
    routed_w1_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (N_LOCAL_EXPERTS * (D // MX_GROUP)), MOE_INTER], pl.FP8E8M0],
    routed_w2_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (N_LOCAL_EXPERTS * (MOE_INTER // MX_GROUP)), D], pl.FP8E8M0],
    routed_w3_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (N_LOCAL_EXPERTS * (D // MX_GROUP)), MOE_INTER], pl.FP8E8M0],
    shared_w1_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0],
    shared_w2_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (MOE_INTER // MX_GROUP), D], pl.FP8E8M0],
    shared_w3_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0],
    eplb_l2p: pl.Tensor,
    eplb_rc: pl.Tensor,
    max_token: pl.Scalar[pl.INDEX],
    use_eplb: pl.constexpr = False,
):
    """Run the decode backbone and retain final HC state in the input buffers."""
    validate_eplb_tables(eplb_l2p, eplb_rc, WEIGHT_BANK_SIZE, N_EXPERTS, use_eplb)
    engram_ids.bind_dynamic(0, ENGRAM_LOOKUPS_DYN)
    moe_tokens = pl.cast(pl.max(0, pl.min(local_moe_tokens, max_token)), pl.INT32)
    attn_tokens = pl.cast(pl.max(0, pl.min(local_attn_tokens, max_token)), pl.INT32)
    moe_output = pl.create_tensor([MOE_TOKENS, D], dtype=pl.BF16)
    moe_residual = pl.create_tensor([DECODE_INPUT_MAX_TOKENS, HC_MULT, D], dtype=pl.BF16)
    moe_pre = pl.create_tensor([DECODE_INPUT_MAX_TOKENS, HC_MULT, 1], dtype=pl.FP32)
    moe_post = pl.create_tensor([DECODE_INPUT_MAX_TOKENS, HC_MULT, 1], dtype=pl.FP32)
    moe_mix = pl.create_tensor([DECODE_INPUT_MAX_TOKENS, HC_MULT, HC_MULT], dtype=pl.FP32)
    _decode_encoder_impl(
        engram_ids, engram_window_payload,
        engram_scales, engram_payload, engram_scales_layer14, engram_payload_layer14, native_engram,
        engram_wkv, engram_wkv_scale, engram_weight,
        wqkv, wqkv_indexed,
        x_hc, pre_mix,
        hc_attn_fn, hc_attn_scale, hc_attn_base,
        attn_norm_weight,
        kv_norm_weight,
        attn_sink,
        wo_a, wo_a_scale, wo_b,
        qkv_rope_tables,
        moe_output, moe_residual, moe_pre, moe_post, moe_mix,
        window_slots, window_indices,
        window_cache_pool,
        compressed_cache_pool,
        token_to_req_indices, position_ids,
        index_cache_pool, index_cache_scale_pool,
        c2a_index_block_table,
        c2a_compressor_wkv, c2a_compressor_wgate, c1a_compressor_wkv,
        query_start_loc, state_block_table, state_cache_pool,
        compressor_norm_weight,
        c2a_compressed_slots,
        index_wk, index_norm_weight, index_weights_proj,
        hc_ffn_fn, hc_ffn_scale, hc_ffn_base,
        ffn_norm_weight,
        gate_weight, correction_bias,
        routed_w1, routed_w2, routed_w3,
        shared_w1, shared_w2, shared_w3,
        moe_workspace, moe_tokens, attn_tokens, rank,
        wo_b_scale,
        routed_w1_scale, routed_w2_scale, routed_w3_scale,
        shared_w1_scale, shared_w2_scale, shared_w3_scale,
        eplb_l2p, eplb_rc, max_token, use_eplb=use_eplb,
    )
    result = decode_decoder(
        wqkv, wqkv_indexed,
        x_hc, pre_mix, dspark_target_hidden,
        hc_attn_fn, hc_attn_scale, hc_attn_base,
        attn_norm_weight,
        kv_norm_weight,
        attn_sink,
        wo_a, wo_a_scale, wo_b,
        moe_output, moe_residual, moe_pre, moe_post, moe_mix,
        qkv_rope_tables[1], window_slots, window_indices,
        window_cache_pool,
        compressed_cache_pool,
        token_to_req_indices, position_ids,
        index_cache_pool, index_cache_scale_pool,
        c1a_index_block_table,
        c2a_compressor_wkv, c2a_compressor_wgate, c1a_compressor_wkv,
        query_start_loc, state_block_table, state_cache_pool,
        compressor_norm_weight,
        c1a_compressed_slots,
        index_wk, index_norm_weight, index_weights_proj,
        hc_ffn_fn, hc_ffn_scale, hc_ffn_base,
        ffn_norm_weight,
        gate_weight, correction_bias,
        routed_w1, routed_w2, routed_w3,
        shared_w1, shared_w2, shared_w3,
        moe_workspace, moe_tokens, attn_tokens, rank,
        wo_b_scale,
        routed_w1_scale, routed_w2_scale, routed_w3_scale,
        shared_w1_scale, shared_w2_scale, shared_w3_scale,
        eplb_l2p, eplb_rc, max_token, use_eplb=use_eplb,
    )
    return result, pre_mix


@pl.jit(auto_scope=False)
def l2_decode_fwd(
    engram_ids: pl.Tensor[[2 * T_DYN * N_HASH_COLS, 1], pl.INT32],
    engram_payload: pld.DistributedTensor[[2 * ENGRAM_SHARD_ROWS, ENGRAM_ROW_BYTES], pl.UINT8],
    engram_wkv: pl.Tensor[[2, ENGRAM_K, ENGRAM_WEIGHT_N], pl.FP8E4M3FN],
    engram_wkv_scale: pl.Tensor[[2 * (ENGRAM_K // 32), ENGRAM_WEIGHT_N], pl.FP8E8M0],
    engram_weight: pl.Tensor[[2, HC_MULT, D], pl.FP32],
    wqkv: pl.Tensor[[QKV_WEIGHT_BANK_SIZE, NATIVE_WEIGHT_BYTES], pl.UINT8],
    wqkv_indexed: pl.Tensor[[INDEX_SOURCE_COUNT, NATIVE_INDEXED_WEIGHT_BYTES], pl.UINT8],
    hc_attn_fn: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[WEIGHT_BANK_SIZE * 3], pl.FP32],
    hc_attn_base: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * D], pl.BF16],
    kv_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], pl.INT16],
    wo_b: pl.Tensor[[WEIGHT_BANK_SIZE, D, LOCAL_O_WIDTH], pl.FP8E4M3FN],
    qkv_rope_tables: pl.Tensor[[2, ROPE_ROWS_DYN, ROPE_DIM], pl.FP32],
    window_slots: pl.Tensor[[T_DYN], pl.INT32],
    window_indices: pl.Tensor[[T_DYN, BLOCK_SIZE], pl.INT32],
    token_to_req_indices: pl.Tensor[[T_DYN], pl.INT32],
    position_ids: pl.Tensor[[T_DYN], pl.INT32],
    c2a_index_block_table: pl.Tensor[[B_DYN, FWD_C2A_TABLE_DYN], pl.INT32],
    c1a_index_block_table: pl.Tensor[[B_DYN, FWD_C1A_TABLE_DYN], pl.INT32],
    c2a_compressor_wkv: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.NZ],
    c2a_compressor_wgate: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.NZ],
    c1a_compressor_wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    query_start_loc: pl.Tensor[[Q_START_DYN], pl.INT32],
    state_block_table: pl.Tensor[[B_DYN, 1], pl.INT32],
    compressor_norm_weight: pl.Tensor[[KV_SOURCE_COUNT * HEAD_DIM], pl.BF16],
    c2a_compressed_slots: pl.Tensor[[T_DYN], pl.INT64],
    c1a_compressed_slots: pl.Tensor[[T_DYN], pl.INT64],
    index_wk: pl.Tensor[[INDEX_SOURCE_COUNT, HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ],
    index_norm_weight: pl.Tensor[[INDEX_SOURCE_COUNT * INDEX_DIM], pl.BF16],
    index_weights_proj: pl.Tensor[[INDEX_SOURCE_COUNT, D, INDEX_H], pl.BF16, pl.NZ],
    hc_ffn_fn: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[WEIGHT_BANK_SIZE * 3], pl.FP32],
    hc_ffn_base: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC], pl.FP32],
    ffn_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * D], pl.BF16],
    gate_weight: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, D], pl.BF16],
    correction_bias: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS], pl.FP32],
    routed_w1: pl.Tensor[[WEIGHT_BANK_SIZE * N_LOCAL_EXPERTS, W1_DEVICE_ROWS, WEIGHT_PANEL_BYTES], pl.UINT8],
    routed_w2: pl.Tensor[[WEIGHT_BANK_SIZE * N_LOCAL_EXPERTS, W2_DEVICE_ROWS, WEIGHT_PANEL_BYTES], pl.UINT8],
    routed_w3: pl.Tensor[[WEIGHT_BANK_SIZE * N_LOCAL_EXPERTS, W3_DEVICE_ROWS, WEIGHT_PANEL_BYTES], pl.UINT8],
    shared_w1: pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    shared_w2: pl.Tensor[[WEIGHT_BANK_SIZE, MOE_INTER, D], pl.FP8E4M3FN],
    shared_w3: pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    moe_workspace: pld.DistributedTensor,
    local_moe_tokens: pl.Scalar[pl.INT32],
    local_attn_tokens: pl.Scalar[pl.INT32],
    rank: pl.Scalar[pl.INT32],
    wo_b_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (LOCAL_O_WIDTH // 64), D], pl.INT16],
    routed_w1_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (N_LOCAL_EXPERTS * (D // MX_GROUP)), MOE_INTER], pl.FP8E8M0],
    routed_w2_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (N_LOCAL_EXPERTS * (MOE_INTER // MX_GROUP)), D], pl.FP8E8M0],
    routed_w3_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (N_LOCAL_EXPERTS * (D // MX_GROUP)), MOE_INTER], pl.FP8E8M0],
    shared_w1_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0],
    shared_w2_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (MOE_INTER // MX_GROUP), D], pl.FP8E8M0],
    shared_w3_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0],
    x_hc: pl.InOut[pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16]],
    pre_mix: pl.InOut[pl.Tensor[[T_DYN, HC_MULT], pl.FP32]],
    window_cache_pool: pl.InOut[pl.Tensor[[FWD_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    compressed_cache_pool: pl.InOut[pl.Tensor[[FWD_CMP_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]],
    index_cache_pool: pl.InOut[pl.Tensor[[FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // 2], pl.UINT8]],
    index_cache_scale_pool: pl.InOut[pl.Tensor[[FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.FP8E8M0]],
    state_cache_pool: pl.InOut[pl.Tensor[[FWD_STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32]],
    dspark_target_hidden: pl.Out[pl.Tensor[[T_DYN, DSPARK_MAIN_IN], pl.BF16]],
) -> None:
    # The decode workspace uses padded residuals. The per-rank counters specify the active rows.
    pl.system.set_outer_calendar_hash(pl.cast(local_attn_tokens, pl.INT64) * (MOE_TOKENS + 1) + local_moe_tokens)
    x_hc = pl.reshape(x_hc, [MOE_TOKENS, HC_MULT, D])
    pre_mix = pl.reshape(pre_mix, [MOE_TOKENS, HC_MULT])
    window_indices = pl.reshape(window_indices, [MOE_TOKENS, BLOCK_SIZE])
    # Keep the captured EPLB replica table rank two when routing is disabled.
    unused_l2p = pl.reshape(position_ids, [pl.tensor.dim(position_ids, 0), 1])
    decode_fwd(
        engram_ids, engram_payload, engram_wkv, engram_wkv_scale, engram_weight,
        wqkv, wqkv_indexed,
        x_hc, pre_mix, dspark_target_hidden,
        hc_attn_fn, hc_attn_scale, hc_attn_base, attn_norm_weight,
        kv_norm_weight, attn_sink,
        wo_a, wo_a_scale, wo_b,
        qkv_rope_tables, window_slots, window_indices,
        window_cache_pool, compressed_cache_pool, token_to_req_indices, position_ids,
        index_cache_pool, index_cache_scale_pool, c2a_index_block_table, c1a_index_block_table,
        c2a_compressor_wkv, c2a_compressor_wgate, c1a_compressor_wkv,
        query_start_loc, state_block_table, state_cache_pool, compressor_norm_weight,
        c2a_compressed_slots, c1a_compressed_slots,
        index_wk, index_norm_weight, index_weights_proj,
        hc_ffn_fn, hc_ffn_scale, hc_ffn_base, ffn_norm_weight,
        gate_weight, correction_bias,
        routed_w1, routed_w2, routed_w3,
        shared_w1, shared_w2, shared_w3,
        moe_workspace, local_moe_tokens, local_attn_tokens, rank,
        wo_b_scale,
        routed_w1_scale, routed_w2_scale, routed_w3_scale,
        shared_w1_scale, shared_w2_scale, shared_w3_scale,
        unused_l2p, position_ids, pl.tensor.dim(x_hc, 0), use_eplb=False,
    )


@pl.jit.host
def l3_decode_fwd(
    engram_ids: pl.Tensor[[EP_SIZE, 2 * T_DYN * N_HASH_COLS, 1], pl.INT32],
    engram_payload: pld.DistributedTensor[[2 * ENGRAM_SHARD_ROWS, ENGRAM_ROW_BYTES], pl.UINT8],
    engram_wkv: pl.Array[EP_SIZE, pl.Tensor[[2, ENGRAM_K, ENGRAM_WEIGHT_N], pl.FP8E4M3FN]],
    engram_wkv_scale: pl.Array[EP_SIZE, pl.Tensor[[2 * (ENGRAM_K // 32), ENGRAM_WEIGHT_N], pl.FP8E8M0]],
    engram_weight: pl.Array[EP_SIZE, pl.Tensor[[2, HC_MULT, D], pl.FP32]],
    wqkv: pl.Array[EP_SIZE, pl.Tensor[[QKV_WEIGHT_BANK_SIZE, NATIVE_WEIGHT_BYTES], pl.UINT8]],
    wqkv_indexed: pl.Array[EP_SIZE, pl.Tensor[[INDEX_SOURCE_COUNT, NATIVE_INDEXED_WEIGHT_BYTES], pl.UINT8]],
    hc_attn_fn: pl.Array[EP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32]],
    hc_attn_scale: pl.Array[EP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE * 3], pl.FP32]],
    hc_attn_base: pl.Array[EP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC], pl.FP32]],
    attn_norm_weight: pl.Array[EP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE * D], pl.BF16]],
    kv_norm_weight: pl.Array[EP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE * HEAD_DIM], pl.BF16]],
    attn_sink: pl.Array[EP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_H], pl.FP32]],
    wo_a: pl.Array[EP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.FP8E4M3FN]],
    wo_a_scale: pl.Array[EP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], pl.INT16]],
    wo_b: pl.Array[EP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE, D, LOCAL_O_WIDTH], pl.FP8E4M3FN]],
    wo_b_scale: pl.Array[EP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE * (LOCAL_O_WIDTH // 64), D], pl.INT16]],
    qkv_rope_tables: pl.Array[EP_SIZE, pl.Tensor[[2, ROPE_ROWS_DYN, ROPE_DIM], pl.FP32]],
    window_slots: pl.Tensor[[EP_SIZE, T_DYN], pl.INT32],
    window_indices: pl.Tensor[[EP_SIZE, T_DYN, BLOCK_SIZE], pl.INT32],
    token_to_req_indices: pl.Tensor[[EP_SIZE, T_DYN], pl.INT32],
    position_ids: pl.Tensor[[EP_SIZE, T_DYN], pl.INT32],
    c2a_index_block_table: pl.Tensor[[EP_SIZE, B_DYN, FWD_C2A_TABLE_DYN], pl.INT32],
    c1a_index_block_table: pl.Tensor[[EP_SIZE, B_DYN, FWD_C1A_TABLE_DYN], pl.INT32],
    c2a_compressor_wkv: pl.Array[EP_SIZE, pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16]],
    c2a_compressor_wgate: pl.Array[EP_SIZE, pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16]],
    c1a_compressor_wkv: pl.Array[EP_SIZE, pl.Tensor[[D, HEAD_DIM], pl.BF16]],
    query_start_loc: pl.Tensor[[EP_SIZE, Q_START_DYN], pl.INT32],
    state_block_table: pl.Tensor[[EP_SIZE, B_DYN, 1], pl.INT32],
    compressor_norm_weight: pl.Array[EP_SIZE, pl.Tensor[[KV_SOURCE_COUNT * HEAD_DIM], pl.BF16]],
    c2a_compressed_slots: pl.Tensor[[EP_SIZE, T_DYN], pl.INT64],
    c1a_compressed_slots: pl.Tensor[[EP_SIZE, T_DYN], pl.INT64],
    index_wk: pl.Array[EP_SIZE, pl.Tensor[[INDEX_SOURCE_COUNT, HEAD_DIM, INDEX_DIM], pl.BF16]],
    index_norm_weight: pl.Array[EP_SIZE, pl.Tensor[[INDEX_SOURCE_COUNT * INDEX_DIM], pl.BF16]],
    index_weights_proj: pl.Array[EP_SIZE, pl.Tensor[[INDEX_SOURCE_COUNT, D, INDEX_H], pl.BF16]],
    hc_ffn_fn: pl.Array[EP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32]],
    hc_ffn_scale: pl.Array[EP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE * 3], pl.FP32]],
    hc_ffn_base: pl.Array[EP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC], pl.FP32]],
    ffn_norm_weight: pl.Array[EP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE * D], pl.BF16]],
    gate_weight: pl.Array[EP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, D], pl.BF16]],
    correction_bias: pl.Array[EP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS], pl.FP32]],
    routed_w1: pl.Array[EP_SIZE, pl.Tensor[
        [WEIGHT_BANK_SIZE * N_LOCAL_EXPERTS, W1_DEVICE_ROWS, WEIGHT_PANEL_BYTES], pl.UINT8
    ]],
    routed_w1_scale: pl.Array[EP_SIZE, pl.Tensor[
        [WEIGHT_BANK_SIZE * (N_LOCAL_EXPERTS * (D // MX_GROUP)), MOE_INTER], pl.FP8E8M0
    ]],
    routed_w2: pl.Array[EP_SIZE, pl.Tensor[
        [WEIGHT_BANK_SIZE * N_LOCAL_EXPERTS, W2_DEVICE_ROWS, WEIGHT_PANEL_BYTES], pl.UINT8
    ]],
    routed_w2_scale: pl.Array[EP_SIZE, pl.Tensor[
        [WEIGHT_BANK_SIZE * (N_LOCAL_EXPERTS * (MOE_INTER // MX_GROUP)), D], pl.FP8E8M0
    ]],
    routed_w3: pl.Array[EP_SIZE, pl.Tensor[
        [WEIGHT_BANK_SIZE * N_LOCAL_EXPERTS, W3_DEVICE_ROWS, WEIGHT_PANEL_BYTES], pl.UINT8
    ]],
    routed_w3_scale: pl.Array[EP_SIZE, pl.Tensor[
        [WEIGHT_BANK_SIZE * (N_LOCAL_EXPERTS * (D // MX_GROUP)), MOE_INTER], pl.FP8E8M0
    ]],
    shared_w1: pl.Array[EP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN]],
    shared_w1_scale: pl.Array[EP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0]],
    shared_w2: pl.Array[EP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE, MOE_INTER, D], pl.FP8E4M3FN]],
    shared_w2_scale: pl.Array[EP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE * (MOE_INTER // MX_GROUP), D], pl.FP8E8M0]],
    shared_w3: pl.Array[EP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN]],
    shared_w3_scale: pl.Array[EP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0]],
    moe_num_tokens: pl.Tensor[[EP_SIZE], pl.INT32],
    attention_num_tokens: pl.Tensor[[EP_SIZE], pl.INT32],
    x_hc: pl.InOut[pl.Array[EP_SIZE, pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16]]],
    pre_mix: pl.InOut[pl.Array[EP_SIZE, pl.Tensor[[T_DYN, HC_MULT], pl.FP32]]],
    window_cache_pool: pl.InOut[
        pl.Array[EP_SIZE, pl.Tensor[[FWD_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]]
    ],
    compressed_cache_pool: pl.InOut[
        pl.Array[EP_SIZE, pl.Tensor[[FWD_CMP_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]]
    ],
    index_cache_pool: pl.InOut[
        pl.Array[EP_SIZE, pl.Tensor[[FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // 2], pl.UINT8]]
    ],
    index_cache_scale_pool: pl.InOut[
        pl.Array[EP_SIZE, pl.Tensor[[FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.FP8E8M0]]
    ],
    state_cache_pool: pl.InOut[
        pl.Array[EP_SIZE, pl.Tensor[[FWD_STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32]]
    ],
    dspark_target_hidden: pl.Out[pl.Tensor[[EP_SIZE, T_DYN, DSPARK_MAIN_IN], pl.BF16]],
):
    """Run SWA with base RoPE and C2A/C1A with compressed-profile RoPE.

    qkv_rope_tables contains resident full FP32 rows in [cos | sin] order for
    base, compressed. Their row capacity is independent of T and must cover
    all active absolute positions. The encoder gathers token rows at p and
    C2A publication rows at p-1 for completed pairs, identity otherwise, once.
    C1A attention and publication reuse compressed token rows at p, including
    index keys. Shared row buffers remain live through decoder completion.

    The c2a_* and c1a_* metadata address separate compression families. At
    position p, their visible lengths include the current publication and
    equal (p+1)//2 and p+1. Incomplete C2A pairs use write slot -1.
    Page ids and slots are relative to each source's slice of the packed
    cache pools. C2A pages hold C2A_STORAGE_ROWS (64) compressed rows
    covering 128 original tokens, while C1A and SWA pages hold 128
    stored rows covering 128 original tokens. Sources within
    one family share a page mapping; the two families may use different
    page ids and table widths. Index and main KV caches share that mapping.
    The caller supplies absolute INT32 position_ids and INT32 window_slots.
    Invalid writes and earlier rows targeting a repeated slot carry slot -1.
    Visible lengths are derived once on device from position_ids and reused
    across layers. Host paging helpers lower allocator tables into slots
    without allocating physical pages.

    token_to_req_indices is the single token-to-request map for both families.
    query_start_loc contains packed request offsets. Padding uses -1 for
    positions, request IDs and physical rows, and zero for visible lengths.
    Prefill uses the same named family tables and slots and derives lengths
    from separate encoder/replay token sequences. state_block_table contains
    source-local block IDs shared by the three C2A sources; block zero is valid,
    -1 is inactive.

    Window pools contain 40 equal layer slices. Compressed and index-key pools
    contain four M.kv_source_layer_ids slices; index-query weights retain eight
    M.index_source_layer_ids slices. C1A Reindex reads layer-20 keys. C2A state
    has three source slices, each with caller-owned request slots. Native
    prefill caches alias these pools by flattening their source/page dimensions.

    attention_num_tokens is the active row count on each independent attention rank.
    Decode uses local x_hc/pre_mix slabs sized to MOE_TOKENS.
    Idle ranks use zero counts, -1 publication slots and empty query ranges;
    they still participate in EP collectives. Each new token starts from its
    embedding and identity pre-mix. After layer 39, x_hc/pre_mix retain the
    final HC state. The three DSpark target-layer hidden states are also outputs.

    Retain cache allocations and page ownership until runtime completion, then
    commit lengths before the next call. Completed forwards clear MoE signals;
    use persistent=True with reset_persistent_windows=False for serialized calls.
    Reset a reused request slot in all C2A sources after its users complete. Restore or reset mutated state before retrying failed
    calls. Engram fetches FP8 Host payloads using Device-resident scales; vision and DSpark require no inputs here.
    """
    dspark_target_hidden.bind_dynamic(1, T_DYN)
    c2a_compressed_slots.bind_dynamic(1, T_DYN)
    c1a_compressed_slots.bind_dynamic(1, T_DYN)
    c2a_index_block_table.bind_dynamic(1, B_DYN)
    c2a_index_block_table.bind_dynamic(2, FWD_C2A_TABLE_DYN)
    c1a_index_block_table.bind_dynamic(1, B_DYN)
    c1a_index_block_table.bind_dynamic(2, FWD_C1A_TABLE_DYN)
    position_ids.bind_dynamic(1, T_DYN)
    engram_ids.bind_dynamic(1, ENGRAM_LOOKUPS_DYN)
    moe_workspace_buffer = pld.alloc_window_buffer([MOE_WORKSPACE_BYTES], dtype=pl.UINT8)
    for rank in pl.range(pld.world_size()):
        moe_workspace = pld.window(moe_workspace_buffer, [MOE_WORKSPACE_BYTES], dtype=pl.UINT8)
        # Attention and MoE can have different active prefixes, including idle ranks.
        local_attn_tokens = pl.read(attention_num_tokens, [rank])
        local_moe_tokens = pl.read(moe_num_tokens, [rank])
        l2_decode_fwd(
            engram_ids[rank], engram_payload,
            engram_wkv[rank], engram_wkv_scale[rank], engram_weight[rank],
            wqkv[rank], wqkv_indexed[rank],
            hc_attn_fn[rank], hc_attn_scale[rank], hc_attn_base[rank],
            attn_norm_weight[rank], kv_norm_weight[rank], attn_sink[rank],
            wo_a[rank],
            wo_a_scale[rank],
            wo_b[rank],
            qkv_rope_tables[rank], window_slots[rank],
            window_indices[rank], token_to_req_indices[rank],
            position_ids[rank], c2a_index_block_table[rank],
            c1a_index_block_table[rank],
            c2a_compressor_wkv[rank],
            c2a_compressor_wgate[rank], c1a_compressor_wkv[rank],
            query_start_loc[rank], state_block_table[rank],
            compressor_norm_weight[rank], c2a_compressed_slots[rank],
            c1a_compressed_slots[rank], index_wk[rank], index_norm_weight[rank],
            index_weights_proj[rank], hc_ffn_fn[rank], hc_ffn_scale[rank],
            hc_ffn_base[rank],
            ffn_norm_weight[rank], gate_weight[rank],
            correction_bias[rank], routed_w1[rank], routed_w2[rank],
            routed_w3[rank], shared_w1[rank], shared_w2[rank],
            shared_w3[rank],
            moe_workspace, local_moe_tokens, local_attn_tokens, rank, wo_b_scale[rank],
            routed_w1_scale[rank], routed_w2_scale[rank], routed_w3_scale[rank],
            shared_w1_scale[rank], shared_w2_scale[rank], shared_w3_scale[rank], x_hc[rank],
            pre_mix[rank],
            window_cache_pool[rank], compressed_cache_pool[rank], index_cache_pool[rank],
            index_cache_scale_pool[rank], state_cache_pool[rank], dspark_target_hidden[rank],
            worker=rank,
        )


@pl.jit(auto_scope=False)
def l2_generation_head(
    x_hc: pl.Tensor[[DECODE_INPUT_MAX_TOKENS, HC_MULT, D], pl.BF16],
    pre_mix: pl.Tensor[[DECODE_INPUT_MAX_TOKENS, HC_MULT], pl.FP32],
    final_norm_weight: pl.Tensor[[D], pl.BF16],
    lm_head_weight: pl.Tensor[[D, VOCAB // LM_HEAD_TP_SIZE], pl.BF16, pl.NZ],
    logit_rows: pl.Tensor[[GENERATION_LOGIT_ROWS], pl.INT32],
    sampling_temperatures: pl.Tensor[[B_DYN], pl.FP32],
    sampling_top_ks: pl.Tensor[[B_DYN], pl.INT32],
    sampling_top_ps: pl.Tensor[[B_DYN], pl.FP32],
    sampling_seeds: pl.Tensor[[B_DYN], pl.INT64],
    sampling_positions: pl.Tensor[[B_DYN], pl.INT32],
    head_hidden: pld.DistributedTensor[[LM_HEAD_TP_SIZE * GENERATION_LOGIT_ROWS, D], pl.BF16],
    head_hidden_done: pld.DistributedTensor[[LM_HEAD_TP_SIZE, 1], pl.INT32],
    head_logits: pld.DistributedTensor[[GENERATION_LOGIT_ROWS, VOCAB], pl.BF16],
    head_logits_done: pld.DistributedTensor[[LM_HEAD_TP_SIZE, 1], pl.INT32],
    logits: pl.Out[pl.Tensor[[GENERATION_LOGIT_ROWS, VOCAB], pl.FP32]],
    sampled_ids: pl.Out[pl.Tensor[[B_DYN, 8], pl.INT32]],
    rank: pl.Scalar[pl.INT32],
) -> None:
    sampling_temperatures.bind_dynamic(0, B_DYN)
    sample_rows = pl.tensor.dim(sampling_temperatures, 0)
    pl.system.set_outer_calendar_hash(sample_rows)
    normalized = pl.create_tensor([DECODE_INPUT_MAX_TOKENS, D], dtype=pl.BF16)
    hc_head_norm(x_hc, pre_mix, final_norm_weight, normalized, worker_limit=64)
    lm_head(
        normalized, lm_head_weight, logit_rows, logits,
        head_hidden, head_hidden_done, head_logits, head_logits_done, rank, GENERATION_LOGIT_ROWS,
    )
    clear_lm_head_signals(logits, head_hidden_done, head_logits_done)
    sample(
        logits[:sample_rows, :], sampling_temperatures, sampling_top_ks, sampling_top_ps,
        sampling_seeds, sampling_positions, sampled_ids,
    )


@pl.jit.host
def l3_generation_head(
    x_hc: pl.Array[EP_SIZE, pl.Tensor[[DECODE_INPUT_MAX_TOKENS, HC_MULT, D], pl.BF16]],
    pre_mix: pl.Array[EP_SIZE, pl.Tensor[[DECODE_INPUT_MAX_TOKENS, HC_MULT], pl.FP32]],
    final_norm_weight: pl.Array[EP_SIZE, pl.Tensor[[D], pl.BF16]],
    lm_head_weight: pl.Array[EP_SIZE, pl.Tensor[[D, VOCAB // LM_HEAD_TP_SIZE], pl.BF16]],
    logit_rows: pl.Tensor[[EP_SIZE, GENERATION_LOGIT_ROWS], pl.INT32],
    sampling_temperatures: pl.Array[EP_SIZE, pl.Tensor[[B_DYN], pl.FP32]],
    sampling_top_ks: pl.Array[EP_SIZE, pl.Tensor[[B_DYN], pl.INT32]],
    sampling_top_ps: pl.Array[EP_SIZE, pl.Tensor[[B_DYN], pl.FP32]],
    sampling_seeds: pl.Array[EP_SIZE, pl.Tensor[[B_DYN], pl.INT64]],
    sampling_positions: pl.Array[EP_SIZE, pl.Tensor[[B_DYN], pl.INT32]],
    logits: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[GENERATION_LOGIT_ROWS, VOCAB], pl.FP32]]],
    sampled_ids: pl.Out[pl.Tensor[[EP_SIZE, B_DYN, 8], pl.INT32]],
):
    sampled_ids.bind_dynamic(1, B_DYN)
    hidden_buffer = pld.alloc_window_buffer([LM_HEAD_TP_SIZE * GENERATION_LOGIT_ROWS, D], dtype=pl.BF16)
    hidden_done_buffer = pld.alloc_window_buffer([LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
    logits_buffer = pld.alloc_window_buffer([GENERATION_LOGIT_ROWS, VOCAB], dtype=pl.BF16)
    logits_done_buffer = pld.alloc_window_buffer([LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
    for rank in pl.range(pld.world_size()):
        head_hidden = pld.window(hidden_buffer, [LM_HEAD_TP_SIZE * GENERATION_LOGIT_ROWS, D], dtype=pl.BF16)
        head_hidden_done = pld.window(hidden_done_buffer, [LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
        head_logits = pld.window(logits_buffer, [GENERATION_LOGIT_ROWS, VOCAB], dtype=pl.BF16)
        head_logits_done = pld.window(logits_done_buffer, [LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
        l2_generation_head(
            x_hc[rank], pre_mix[rank], final_norm_weight[rank], lm_head_weight[rank], logit_rows[rank],
            sampling_temperatures[rank], sampling_top_ks[rank], sampling_top_ps[rank],
            sampling_seeds[rank], sampling_positions[rank],
            head_hidden, head_hidden_done, head_logits, head_logits_done,
            logits[rank], sampled_ids[rank],
            rank, device=rank,
        )


import inspect
import torch
from rope_tables import prepare_decode_rope_tables
from utils import paged_slots, window_metadata


@pl.jit(auto_scope=False)
def _validate_reuse_attention(
    previous: pl.Tensor[[PROJECT_ROWS, D], pl.BF16],
    residual: pl.Tensor[[PROJECT_ROWS, HC_MULT, D], pl.BF16],
    pre_mix: pl.Tensor[[PROJECT_ROWS, HC_MULT, 1], pl.FP32],
    prev_post_mix: pl.Tensor[[PROJECT_ROWS, HC_MULT, 1], pl.FP32],
    prev_residual_mix: pl.Tensor[[PROJECT_ROWS, HC_MULT, HC_MULT], pl.FP32],
    hc_attn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[3], pl.FP32],
    hc_attn_base: pl.Tensor[[MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[D], pl.BF16],
    wqkv: pl.Tensor[[NATIVE_WEIGHT_BYTES], pl.UINT8],
    kv_norm: pl.Tensor[[M.head_dim], pl.BF16],
    rope: pl.Tensor[[PROJECT_ROWS, M.qk_rope_head_dim], pl.FP32],
    positions: pl.Tensor[[PROJECT_ROWS], pl.INT32],
    window_slots: pl.Tensor[[PROJECT_ROWS], pl.INT32],
    wi: pl.Tensor[[PROJECT_ROWS, BLOCK_SIZE], pl.INT32],
    ci: pl.Tensor[[PROJECT_ROWS, INDEX_TOPK], pl.INT32],
    extra: pl.Tensor[[1, C.CACHE_ROWS_DYN, 1, COMPRESSED_CACHE_BYTES], pl.UINT8],
    sink: pl.Tensor[[LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], pl.INT16],
    wo_b: pl.Tensor[[D, LOCAL_O_WIDTH], pl.FP8E4M3FN],
    wo_b_scale: pl.Tensor[[LOCAL_O_WIDTH // 64, D], pl.INT16],
    window: pl.InOut[pl.Tensor[[1, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    next_residual: pl.Out[pl.Tensor[[PROJECT_ROWS, HC_MULT, D], pl.BF16]],
    next_pre_mix: pl.Out[pl.Tensor[[PROJECT_ROWS, HC_MULT, 1], pl.FP32]],
    next_post_mix: pl.Out[pl.Tensor[[PROJECT_ROWS, HC_MULT, 1], pl.FP32]],
    next_residual_mix: pl.Out[pl.Tensor[[PROJECT_ROWS, HC_MULT, HC_MULT], pl.FP32]],
    query: pl.Out[pl.Tensor[[PROJECT_ROWS, LOCAL_H * HEAD_DIM], pl.BF16]],
    payload: pl.Out[pl.Tensor[[PROJECT_ROWS, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN]],
    scales: pl.Out[pl.Tensor[[LOCAL_H * HEAD_DIM // 64, PROJECT_ROWS], pl.INT16]],
    output: pl.Out[pl.Tensor[[PROJECT_ROWS, D], pl.BF16]],
):
    """Expose both sides of the attention-to-projection boundary on the shared forward path."""
    extra.bind_dynamic(1, C.CACHE_ROWS_DYN)
    pl.system.set_outer_calendar_hash(pl.tensor.dim(extra, 1))
    norm = pl.create_tensor([PROJECT_ROWS, D], dtype=pl.BF16)
    x = pl.create_tensor([PROJECT_ROWS, D], dtype=pl.FP8E4M3FN)
    xs = pl.create_tensor([D // 64, PROJECT_ROWS], dtype=pl.INT16)
    active = pl.cast(PROJECT_ROWS, pl.INT32)
    values, pairs = decode_reuse_attention(
        previous, residual, pre_mix, prev_post_mix, prev_residual_mix,
        hc_attn_fn, hc_attn_scale, hc_attn_base, attn_norm_weight,
        next_residual, next_pre_mix, next_post_mix, next_residual_mix, norm, x, xs,
        wqkv, kv_norm, sink, wo_a, wo_a_scale, wo_b, wo_b_scale, rope, positions,
        window_slots, wi, window, extra, ci, query, output, active,
    )
    # Only the fixture publishes these two intermediate buffers.
    workers = pl.min(PROJECT_ROWS, pl.system.available_aiv_count())
    for lane in pl.spmd(workers, name_hint="check_reuse_attention"):
        for row in pl.range(lane, PROJECT_ROWS, pl.tile.get_block_num()):
            v = pl.load(values, [row, 0], [1, LOCAL_H * HEAD_DIM])
            pl.store(v, [row, 0], payload)
            scale_tile = pl.load(pairs, [row * 32, 0], [32, PROJECT_ROWS])
            pl.store(scale_tile, [row * 32, 0], scales)
    return window, next_residual, next_pre_mix, next_post_mix, next_residual_mix, query, payload, scales, output


def _reuse_validation(cache_rows):
    """Alternate published window rows and compressed rows from each physical layout."""
    from golden import TensorSpec, ratio_allclose
    from flashmla import fused_checks
    from hc import build_mhc_project_specs, golden_mhc_project
    from o_proj import build_o_proj_specs, golden_o_proj_validation
    from quant import pack_quantized_cache, quantize_mxfp4_cache

    specs = build_mhc_project_specs()
    fields = {spec.name: spec for spec in specs}
    wi = torch.full((PROJECT_ROWS, BLOCK_SIZE), -1, dtype=torch.int32)
    ci = torch.full((PROJECT_ROWS, INDEX_TOPK), -1, dtype=torch.int32)
    wi[::2, 0] = fields["window_slots"].init_value[::2]
    ci[1::2, 0] = cache_rows - 1 - torch.arange(PROJECT_ROWS // 2, dtype=torch.int32)
    generator = torch.Generator().manual_seed(cache_rows)
    signs = torch.randint(2, (1, cache_rows, 1, HEAD_DIM), generator=generator).bfloat16() * 2 - 1
    extra = pack_quantized_cache(*quantize_mxfp4_cache(signs, 16, "e4m3"))
    # One visible key and a negligible sink keep both MX encodings exact.
    values = dict(wi=wi, ci=ci, extra=extra, sink=torch.full((LOCAL_H,), -1000.0))
    for name, value in values.items():
        fields[name] = TensorSpec(name, list(value.shape), value.dtype, init_value=value)
    for spec in build_o_proj_specs(PROJECT_ROWS, pad_to_tile=True, prefill=False):
        if spec.name in ("payload", "scales", "output"):
            spec.init_value = 0
        fields[spec.name] = spec

    attention, checks = fused_checks(exact=True)

    def reference(tensors):
        golden_mhc_project(tensors)
        attention(dict(tensors, q=tensors["query"], angles=tensors["rope"], compressed_keys=INDEX_TOPK))
        golden_o_proj_validation(dict(tensors, num_tokens=PROJECT_ROWS))

    mix = ratio_allclose(atol=2.5e-5, rtol=5e-3)
    checks.update(next_pre_mix=mix, next_post_mix=mix, next_residual_mix=mix,
                  next_residual=ratio_allclose(atol=5e-4, rtol=8e-3, max_error_ratio=1e-3),
                  output=ratio_allclose(atol=1e-2, rtol=1.0 / 128))
    return [fields[name] for name in _validate_reuse_attention.param_names], reference, checks


def _torch_dtype(dtype):
    values = {
        pl.BF16: torch.bfloat16,
        pl.FP32: torch.float32,
        pl.FP8E4M3FN: torch.float8_e4m3fn,
        pl.FP8E8M0: torch.float8_e8m0fnu,
        pl.INT16: torch.int16,
        pl.INT32: torch.int32,
        pl.INT64: torch.int64,
        pl.UINT8: torch.uint8,
    }
    return values[dtype]


def _fixture_extent(dim):
    if isinstance(dim, int):
        return dim
    name = repr(dim)
    extents = {
        "ROPE_ROWS_DYN": FIXTURE_SEQUENCE,
        "Q_START_DYN": FIXTURE_BATCH + 1,
        "T_DYN": MOE_TOKENS,
        "FWD_ORI_BLOCKS_DYN": N_LAYERS * FIXTURE_BATCH,
        "FWD_CMP_BLOCKS_DYN": COMPRESSED_SOURCE_UNITS * FIXTURE_BATCH,
        "FWD_INDEX_BLOCKS_DYN": COMPRESSED_SOURCE_UNITS * FIXTURE_BATCH,
        "FWD_STATE_BLOCKS_DYN": C2A_SOURCE_COUNT * FIXTURE_BATCH,
        "FWD_C2A_TABLE_DYN": 1,
        "FWD_C1A_TABLE_DYN": 2,
        "B_DYN": FIXTURE_BATCH,
    }
    for marker, extent in extents.items():
        if marker in name:
            return extent
    raise ValueError(f"no decode_fwd fixture extent for {dim!r}")


def _fixture_hc_ffn_base():
    return torch.linspace(-1.5, 1.5, HC_MULT, dtype=torch.float32)


def build_tensor_specs(*, sparse_zero_routed=False):
    """Build the decode smoke fixture for the configured request capacity."""
    from decode_moe import _route_bias

    signature = inspect.signature(l3_decode_fwd._func)
    specs = []
    request_ids = torch.arange(FIXTURE_BATCH, dtype=torch.int32).repeat_interleave(FIXTURE_SEQUENCE)
    position_ids = torch.arange(FIXTURE_SEQUENCE, dtype=torch.int32).repeat(FIXTURE_BATCH)
    query_starts = torch.arange(0, FIXTURE_TOKENS + 1, FIXTURE_SEQUENCE, dtype=torch.int32)
    rope_tables = {"qkv_rope_tables": prepare_decode_rope_tables(FIXTURE_SEQUENCE)}
    window_table = torch.arange(FIXTURE_BATCH, dtype=torch.int32).reshape(FIXTURE_BATCH, 1)
    c2a_table = window_table.flip(0)
    c1a_table = torch.cat((window_table, torch.full_like(window_table, -1)), dim=1)
    window_slots, window_indices, _ = window_metadata(position_ids, request_ids, window_table)
    metadata_rows = {"window_slots": window_slots.to(torch.int32), "window_indices": window_indices}
    for family, ratio, table in (("c2a", 2, c2a_table), ("c1a", 1, c1a_table)):
        slots = paged_slots(position_ids, request_ids, table, BLOCK_SIZE // ratio, ratio, True)
        metadata_rows[family + "_compressed_slots"] = slots
        metadata_rows[family + "_index_block_table"] = table
    for name in ("window_slots", "window_indices", "c2a_compressed_slots", "c1a_compressed_slots"):
        value = metadata_rows[name]
        padded = torch.full((MOE_TOKENS, *value.shape[1:]), -1, dtype=value.dtype)
        padded[:FIXTURE_TOKENS] = value
        metadata_rows[name] = padded
    request_ids = torch.nn.functional.pad(request_ids, (0, MOE_TOKENS - FIXTURE_TOKENS), value=-1)
    position_ids = torch.nn.functional.pad(position_ids, (0, MOE_TOKENS - FIXTURE_TOKENS), value=-1)
    for name in l3_decode_fwd.param_names:
        if name == "engram_payload":
            continue
        annotation, dims = forward_tensor_annotation(signature.parameters[name].annotation)
        shape = [_fixture_extent(dim) for dim in dims]
        dtype = _torch_dtype(annotation.dtype)
        if name == "engram_ids":
            shape = [EP_SIZE, 2 * MOE_TOKENS * N_HASH_COLS, 1]
        init_value = None
        if name == "engram_ids":
            init_value = build_random_engram_ids(EP_SIZE, MOE_TOKENS, FIXTURE_TOKENS, ENGRAM_ROWS)
        elif name == "token_to_req_indices":
            init_value = request_ids.repeat(EP_SIZE, 1)
        elif name == "position_ids":
            init_value = position_ids.repeat(EP_SIZE, 1)
        elif name in rope_tables:
            init_value = rope_tables[name].unsqueeze(0).repeat(EP_SIZE, 1, 1, 1)
        elif name in metadata_rows:
            row = metadata_rows[name]
            init_value = row.unsqueeze(0).repeat(EP_SIZE, *([1] * row.ndim))
        elif name == "query_start_loc":
            init_value = query_starts.repeat(EP_SIZE, 1)
        elif name == "state_block_table":
            init_value = (
                torch.arange(FIXTURE_BATCH, dtype=torch.int32)
                .reshape(1, FIXTURE_BATCH, 1)
                .repeat(EP_SIZE, 1, 1)
            )
        elif name in ("moe_num_tokens", "attention_num_tokens"):
            init_value = torch.full(shape, FIXTURE_TOKENS, dtype=torch.int32)
        elif name == "correction_bias":
            init_value = _route_bias(N_EXPERTS).repeat(EP_SIZE, WEIGHT_BANK_SIZE)
        elif name == "hc_ffn_base":
            init_value = torch.zeros(shape, dtype=dtype)
            init_value.reshape(EP_SIZE, WEIGHT_BANK_SIZE, MIX_HC)[..., :HC_MULT] = _fixture_hc_ffn_base()
        elif name in ("wqkv", "wqkv_indexed"):
            init_value = lambda shape=shape: zero_qkv_proj_weights(shape)
        elif name in ("wo_a_scale", "wo_b_scale"):
            init_value = 0x7F7F
        elif name.endswith("_scale"):
            init_value = 1.0
        specs.append(forward_routed_weight_spec(
            name, shape, dtype, init_value, PACK_ROUTED_WEIGHTS,
            local_experts=N_LOCAL_EXPERTS, sparse_zero_routed=sparse_zero_routed,
        ))
    return specs


if __name__ == "__main__":

    from golden import run
    from golden.runner import _bench_enabled
    from pypto.ir import DistributedConfig

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a5"], default="a5")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("--lm-head-tp", type=int, default=LM_HEAD_TP_SIZE, choices=C.SUPPORTED_LM_HEAD_TP_SIZES)
    parser.add_argument("--ep", type=int, default=EP_SIZE, choices=[2, 4, 8])
    parser.add_argument("--dp", type=int, default=C.DP_SIZE, choices=[2, 4, 8])
    parser.add_argument("--experts-per-rank", type=int, default=N_LOCAL_EXPERTS, help="routed experts on each EP rank")
    parser.add_argument(
        "--weight-bank-size", type=int, default=WEIGHT_BANK_SIZE, choices=[1, N_LAYERS],
        help="layer weight sets (default: 1 for smoke, full for --compile-only, saved layout for replay)",
    )
    parser.add_argument("-d", "--device", default=",".join(str(rank) for rank in range(EP_SIZE)))
    parser.add_argument("--balanced-routing", action="store_true")
    parser.add_argument("--packed-routed-weights", action=argparse.BooleanOptionalAction, default=False, help="pack resident routed FP4 weights before upload")
    parser.add_argument("--runtime-dir", default=None)
    add_engram_arguments(parser)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--dump-passes", action="store_true")
    parser.add_argument("--enable-scope-stats", action="store_true")
    parser.add_argument("--log-level", default=None)
    args = parser.parse_args()
    validate_engram_group(parser, EP_SIZE)
    if args.execution_mode:
        parser.error("this forward entry requires hardware; --sim is unsupported")
    if (args.ep, args.dp, args.experts_per_rank) != (EP_SIZE, C.DP_SIZE, N_LOCAL_EXPERTS):
        parser.error("--ep/--dp/--experts-per-rank must match the import-time configuration")
    if args.weight_bank_size != WEIGHT_BANK_SIZE:
        parser.error("--weight-bank-size must match the import-time configuration")
    devices = [int(device) for device in args.device.split(",") if device]
    if len(devices) != EP_SIZE or len(set(devices)) != EP_SIZE:
        parser.error(f"need exactly {EP_SIZE} distinct devices, got {devices}")
    if not args.runtime_dir and not _bench_enabled():
        for label, cache_rows in (("C2A", C2A_STORAGE_ROWS), ("C1A", C1A_STORAGE_ROWS)):
            print(f"[FWD] {label} reuse attention and output projection", flush=True)
            inputs, reference, checks = _reuse_validation(cache_rows)
            check = run(
                fn=_validate_reuse_attention, specs=inputs, golden_fn=reference, compare_fn=checks,
                a5_default_runtime="host_build_graph", compile_only=args.compile_only,
                config=dict(backend_type="a5", execution_mode=False, device_id=devices[0]),
            )
            if not check.passed:
                raise SystemExit(check.error or 1)
    specs = build_tensor_specs(sparse_zero_routed=True)
    config = dict(
        backend_type=args.backend_type,
        execution_mode=args.execution_mode,
        dump_passes=args.dump_passes,
        enable_scope_stats=args.enable_scope_stats,
        log_level=args.log_level,
        ring_heap=(2 * 1024**3, 2 * 1024**3, 1024**3, 512 * 1024**2),
        ring_dep_pool=131072,
        distributed_config=DistributedConfig(
            device_ids=devices,
            num_sub_workers=0,
        ),
    )
    with (
        engram_projection_codegen(),
        zero_engram_window_sources(len(devices), ENGRAM_SHARD_ROWS, compile_only=args.compile_only) as sources,
    ):
        result = run(
            a5_default_runtime="host_build_graph",
            fn=l3_decode_fwd if args.runtime_dir else l3_decode_fwd.specialize(),
            specs=specs,
            config=config,
            golden_fn=None,
            compile_only=args.compile_only,
            runtime_dir=args.runtime_dir,
            window_sources=sources,
            window_memory_source=ENGRAM_STORAGE,
            persistent=True,
            reset_persistent_windows=False,
            return_tensors=True,
        )
    if result.passed and not args.compile_only:
        for name in ("x_hc", "pre_mix", "dspark_target_hidden"):
            if not torch.isfinite(result.tensors[name]).all():
                raise RuntimeError(f"decode backbone output {name} contains non-finite values")
        # The smoke fixture uses zero HC projection weights, so only bias enters the final pre-mix.
        expected_pre = torch.sigmoid(_fixture_hc_ffn_base()) + M.hc_eps
        actual_pre = result.tensors["pre_mix"][:, :FIXTURE_TOKENS]
        torch.testing.assert_close(actual_pre, expected_pre.expand_as(actual_pre), rtol=1e-5, atol=1e-6)
        print("[FWD] Validated the final pre-mix and checked backbone outputs for finite values.", flush=True)
    if not result.passed:
        raise SystemExit(result.error or 1)
