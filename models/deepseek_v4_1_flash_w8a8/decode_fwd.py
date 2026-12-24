# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""DeepSeek-V4.1-Flash 40-layer decode with final HC, RMSNorm, logits and greedy sampling."""

import argparse

import pypto.language as pl
import pypto.language.distributed as pld

import config as C

if __name__ == "__main__":
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Validate Decode page rows and the TP1 output dispatch.")
    parser.add_argument("-p", "--platform", choices=["a2a3"], default="a2a3")
    parser.add_argument("-d", "--device", default="0", help="one device, or the sixteen allocated EP ranks")
    parser.add_argument("--sim", action="store_true")
    parser.add_argument("--drafter", action="store_true", help="run the five-row TP4 drafter on sixteen devices")
    parser.add_argument("--golden-data", type=Path, help="replay a four-request TP1 Decode golden capture")
    args = parser.parse_args()
    devices = [int(device) for device in args.device.split(",")]
    if args.drafter and args.golden_data:
        parser.error("choose a drafter case or a Decode capture")
    distributed = args.drafter or args.golden_data is not None
    if len(devices) != (C.EP_SIZE if distributed else 1) or len(set(devices)) != len(devices):
        parser.error("use one device for local checks or sixteen distinct devices for the composed graph")
    C.configure(tp=4 if args.drafter else 1, input_dtype="BF16" if args.drafter else "I8", decode_capacity=16)

from config import (
    CAPTURE_DECODE_TAPS, FUSED_MOE, PACKED_ROUTED_WEIGHTS, ROUTED_DOWN_K, ROUTED_DOWN_N, ROUTED_LAYOUT, ROUTED_UP_K,
    ROUTED_UP_N, SWA_LAYER_COUNT, TP_SIZE,
)
from dspark_context import TAP_ROWS_DYN, TAP_WIDTH, capture_tap
from lm_head import _clear_output, local_final_output, local_final_output_with_sampling
from o_proj import ATTN_PARTIAL_WIDTH
DECODE_CAPACITY = C.DECODE_CAPACITY
MOE_TOKENS = min(64, DECODE_CAPACITY)

from compressor import STATE_WIDTH
from config import (
    B_DYN, BLOCK_SIZE, COMPRESSED_CACHE_GROUP, DECODE_MAX_TOKENS, INDEX_CACHE_GROUP, LOCAL_T_DYN, Q_START_DYN,
    QA_KV_DTYPE, ROUTE_T_DYN, STATE_CAPACITY, T_DYN, WINDOW_CACHE_GROUP, FLASH as M,
)
from decode_c1a_full import decode_c1a_full
from decode_c1a_reindex import decode_c1a_reindex
from decode_c1a_reuse import decode_c1a_reuse, decode_c2a_reuse
from decode_c2a_full import decode_c2a_full
from decode_swa import decode_swa
from engram import ENGRAM_K, KV_OUT, engram_from_rows
from input_pack import prepare_compressed_lens
from lm_head import (
    GROUP_LOGIT_ROWS,
    MAX_LOGIT_ROWS,
    SAMPLED_IDS_PAD,
    VOCAB,
    VOCAB_PER_TP,
    final_output,
    final_output_with_sampling,
)
from decode_moe import META_COLS, META_ROWS, decode_moe_sublayer
from moe import (
    AUX_WIDTH, EP_SIZE, EPLB_ABI_VERSION as EPLB_ABI_VERSION, EPLB_BANK_ROWS, EPLB_ENABLED, EPLB_LAYERS,
    META_SLOTS, N_EXPERTS_GLOBAL, N_LOCAL as N_LOCAL, N_LOCAL_EXPERTS, N_RANKS, SIGNAL_PAD,
    clear_moe_signals, prefill_ffn_restore,
)
from o_proj import retire_prefill_signals
from qkv_proj_rope import ROPE_ROWS_DYN, materialize_rope_rows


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
INDEX_H = M.index_n_heads
INDEX_DIM = M.index_head_dim
INDEX_TOPK = M.index_topk
CANDIDATE_BLOCK_SIZE = M.candidate_block_size
CANDIDATE_TOPK_BLOCKS = M.candidate_topk_blocks
N_EXPERTS = N_EXPERTS_GLOBAL
TOPK = M.num_experts_per_tok
ROUTE_WIDTH = 8
ROUTED_RECV_ROWS = EP_SIZE * MOE_TOKENS * TOPK
MOE_INTER = M.moe_intermediate_size
MX_GROUP = M.weight_block_size[0]
N_LAYERS = M.num_hidden_layers
C2A_SOURCE_COUNT = 3
KV_SOURCE_COUNT = 4
INDEX_SOURCE_COUNT = 8

BLOCK_SIZE = BLOCK_SIZE
DECODE_MAX_TOKENS = DECODE_MAX_TOKENS
STATE_CAPACITY = STATE_CAPACITY

FIXTURE_BATCH = 12
FIXTURE_SEQUENCE = 6
FIXTURE_TOKENS = FIXTURE_BATCH * FIXTURE_SEQUENCE
FWD_ORI_BLOCKS_DYN = pl.dynamic("V41_FWD_ORI_BLOCKS_DYN")
FWD_CMP_BLOCKS_DYN = pl.dynamic("V41_FWD_CMP_BLOCKS_DYN")
FWD_INDEX_BLOCKS_DYN = pl.dynamic("V41_FWD_INDEX_BLOCKS_DYN")
FWD_STATE_BLOCKS_DYN = pl.dynamic("V41_FWD_STATE_BLOCKS_DYN")
FWD_C2A_TABLE_DYN = pl.dynamic("V41_FWD_C2A_TABLE_DYN")
FWD_C1A_TABLE_DYN = pl.dynamic("V41_FWD_C1A_TABLE_DYN")
TWO_ROWS_INITIAL = int(TP_SIZE == 1 or PACKED_ROUTED_WEIGHTS)


@pl.jit.inline
def _moe_source_mask(moe_num_tokens: pl.Tensor[[EP_SIZE], pl.INT32]):
    # TP peers own rows by token index modulo TP_SIZE.
    mask = pl.const(0, pl.INDEX)
    source_count = pl.const(0, pl.INDEX)
    max_prefix = pl.const(0, pl.INT32)
    all_two_rows = pl.const(TWO_ROWS_INITIAL, pl.INDEX)
    for peer_index in pl.range(EP_SIZE):
        peer = EP_SIZE - 1 - peer_index
        prefix = pl.read(moe_num_tokens, [peer])
        active = pl.cast(prefix > peer % TP_SIZE, pl.INDEX)
        mask = mask * 2 + active
        if TP_SIZE == 1:
            source_count = source_count + active
            max_prefix = pl.max(max_prefix, prefix)
            all_two_rows = all_two_rows * pl.cast(prefix == 2, pl.INDEX)
        elif PACKED_ROUTED_WEIGHTS:
            all_two_rows = all_two_rows * pl.cast(prefix == 2 * TP_SIZE, pl.INDEX)
    return mask, (TP_SIZE == 1 and source_count == 4 and max_prefix == 1), all_two_rows


@pl.jit.inline(auto_scope=False)
def _try_single_row_output(
    hidden: pl.Tensor, pre_mix: pl.Tensor, norm: pl.Tensor, weight: pl.Tensor, rows: pl.Tensor,
    logits: pl.Tensor, sampled_ids: pl.Tensor, rank: pl.Scalar[pl.INT32], counts: pl.Tensor,
):
    source_mask, single_row_b4, _ = _moe_source_mask(counts)
    if single_row_b4:
        bits = source_mask
        for _rank in pl.range(rank):
            bits = bits // 2
        if bits % 2 != 0:
            local_final_output(hidden, pre_mix, norm, weight, rows, logits, sampled_ids)
        else:
            _clear_output(logits, sampled_ids)
    return single_row_b4


@pl.jit.inline(auto_scope=False)
def _try_single_row_output_with_sampling(
    hidden: pl.Tensor, pre_mix: pl.Tensor, norm: pl.Tensor, weight: pl.Tensor, rows: pl.Tensor,
    sampling_temperatures: pl.Tensor, sampling_top_ks: pl.Tensor, sampling_top_ps: pl.Tensor,
    sampling_seeds: pl.Tensor, sampling_positions: pl.Tensor,
    logits: pl.Tensor, sampled_ids: pl.Tensor, rank: pl.Scalar[pl.INT32], counts: pl.Tensor,
):
    source_mask, single_row_b4, _ = _moe_source_mask(counts)
    if single_row_b4:
        bits = source_mask
        for _rank in pl.range(rank):
            bits = bits // 2
        if bits % 2 != 0:
            local_final_output_with_sampling(
                hidden, pre_mix, norm, weight, rows,
                sampling_temperatures, sampling_top_ks, sampling_top_ps, sampling_seeds, sampling_positions,
                logits, sampled_ids,
            )
        else:
            _clear_output(logits, sampled_ids)
    return single_row_b4


@pl.jit.inline(auto_scope=False)
def _idle_round_entry(x_hc: pl.Tensor):
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="idle_round_entry", allow_early_resolve=False) as ready:
        anchor = pl.read(x_hc, [0, 0, 0])
        pl.write(x_hc, [0, 0, 0], anchor)
    return ready


@pl.jit.inline(auto_scope=False)
def decode_encoder(
    engram_released: pl.Array[1, pl.TASK_ID],
    engram_lookup: pl.Tensor[[2, LOCAL_T_DYN, ENGRAM_K], pl.BF16],
    engram_wkv: pl.Tensor[[2, ENGRAM_K, KV_OUT], pl.BF16, pl.NZ],
    engram_weight: pl.Tensor[[2, HC_MULT, D], pl.FP32],
    engram_rotation: pl.Tensor[[D // 32, 32, 32], pl.FP32],
    x_hc: pl.Tensor[[LOCAL_T_DYN, HC_MULT, D], pl.FP32],
    pre_mix: pl.Tensor[[LOCAL_T_DYN, HC_MULT], pl.FP32],
    hc_attn_fn: pl.Tensor[[N_LAYERS * MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[N_LAYERS * 3], pl.FP32],
    hc_attn_base: pl.Tensor[[N_LAYERS * MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[N_LAYERS * D], pl.BF16],
    wq_a: pl.Tensor[[N_LAYERS, D, Q_LORA], QA_KV_DTYPE, pl.NZ],
    q_norm_weight: pl.Tensor[[N_LAYERS * Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[N_LAYERS, Q_LORA, LOCAL_H * HEAD_DIM], pl.INT8, pl.NZ],
    wkv: pl.Tensor[[N_LAYERS, D, HEAD_DIM], QA_KV_DTYPE, pl.NZ],
    kv_norm_weight: pl.Tensor[[N_LAYERS * HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[N_LAYERS * LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[N_LAYERS * LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], pl.BF16, pl.NZ],
    wo_b: pl.Tensor[[N_LAYERS, LOCAL_O_WIDTH, D], pl.BF16, pl.NZ],
    swa_wo_a: pl.Tensor[[SWA_LAYER_COUNT * LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], pl.BF16],
    swa_wo_b: pl.Tensor[[SWA_LAYER_COUNT, LOCAL_O_WIDTH, D], pl.BF16],
    freqs_cos: pl.Tensor[[2, ROPE_ROWS_DYN, ROPE_DIM // 2], pl.FP32],
    freqs_sin: pl.Tensor[[2, ROPE_ROWS_DYN, ROPE_DIM // 2], pl.FP32],
    token_rope_cos: pl.Tensor[[DECODE_CAPACITY, ROPE_DIM // 2], pl.FP32],
    token_rope_sin: pl.Tensor[[DECODE_CAPACITY, ROPE_DIM // 2], pl.FP32],
    window_slots: pl.Tensor[[T_DYN], pl.INT64],
    window_indices: pl.Tensor[[T_DYN, BLOCK_SIZE], pl.INT32],
    window_cache_pool: pl.Tensor[[FWD_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.UINT8],
    window_cache_scale_pool: pl.Tensor[[FWD_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, HEAD_DIM // WINDOW_CACHE_GROUP], pl.BF16],
    compressed_cache_pool: pl.Tensor[[FWD_CMP_BLOCKS_DYN, BLOCK_SIZE, 1, HEAD_DIM // 2], pl.UINT8],
    compressed_cache_scale_pool: pl.Tensor[[FWD_CMP_BLOCKS_DYN, BLOCK_SIZE, 1, HEAD_DIM // COMPRESSED_CACHE_GROUP], pl.BF16],
    token_to_req_indices: pl.Tensor[[T_DYN], pl.INT32],
    position_ids: pl.Tensor[[T_DYN], pl.INT32],
    index_cache_pool: pl.Tensor[[FWD_INDEX_BLOCKS_DYN, BLOCK_SIZE, 1, INDEX_DIM // 2], pl.UINT8],
    index_cache_scale_pool: pl.Tensor[[FWD_INDEX_BLOCKS_DYN, BLOCK_SIZE, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.UINT8],
    c2a_index_block_table: pl.Tensor[[B_DYN, FWD_C2A_TABLE_DYN], pl.INT32],
    c2a_compressor_wkv: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.ND],
    c2a_compressor_wgate: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.ND],
    c1a_compressor_wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.ND],
    query_start_loc: pl.Tensor[[Q_START_DYN], pl.INT32],
    state_block_table: pl.Tensor[[B_DYN, 1], pl.INT32],
    state_cache_pool: pl.Tensor[[FWD_STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32],
    compressor_norm_weight: pl.Tensor[[KV_SOURCE_COUNT * HEAD_DIM], pl.BF16],
    c2a_compressed_slots: pl.Tensor[[T_DYN], pl.INT64],
    index_wk: pl.Tensor[[INDEX_SOURCE_COUNT, HEAD_DIM, INDEX_DIM], pl.BF16, pl.ND],
    index_norm_weight: pl.Tensor[[INDEX_SOURCE_COUNT * INDEX_DIM], pl.BF16],
    index_wq_b: pl.Tensor[[INDEX_SOURCE_COUNT, Q_LORA, INDEX_H * INDEX_DIM], pl.INT8],
    index_weights_proj: pl.Tensor[[INDEX_SOURCE_COUNT, D, INDEX_H], pl.BF16, pl.ND],
    hc_ffn_fn: pl.Tensor[[N_LAYERS * MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[N_LAYERS * 3], pl.FP32],
    hc_ffn_base: pl.Tensor[[N_LAYERS * MIX_HC], pl.FP32],
    ffn_norm_weight: pl.Tensor[[N_LAYERS * D], pl.BF16],
    gate_weight: pl.Tensor[[N_LAYERS * N_EXPERTS, D], pl.FP32],
    correction_bias: pl.Tensor[[N_LAYERS * N_EXPERTS], pl.FP32],
    routed_w1: pl.Tensor[[N_LAYERS * N_LOCAL_EXPERTS, ROUTED_UP_K, ROUTED_UP_N], pl.INT8, ROUTED_LAYOUT],
    routed_w2: pl.Tensor[[N_LAYERS * N_LOCAL_EXPERTS, ROUTED_DOWN_K, ROUTED_DOWN_N], pl.INT8, ROUTED_LAYOUT],
    routed_w3: pl.Tensor[[N_LAYERS * N_LOCAL_EXPERTS, ROUTED_UP_K, ROUTED_UP_N], pl.INT8, ROUTED_LAYOUT],

    shared_w13: pl.Tensor[[N_LAYERS, D, 2 * MOE_INTER], pl.INT8, pl.NZ],
    shared_w2: pl.Tensor[[N_LAYERS, MOE_INTER, D], pl.INT8, pl.NZ],
    recv_meta: pld.DistributedTensor[[META_ROWS, META_COLS], pl.INT32],
    recv_x: pld.DistributedTensor[[ROUTED_RECV_ROWS, D], pl.INT8],
    recv_weights: pld.DistributedTensor[[ROUTED_RECV_ROWS, AUX_WIDTH], pl.FP32],
    arrived: pld.DistributedTensor[[EP_SIZE, SIGNAL_PAD], pl.INT32],
    data_arrived: pld.DistributedTensor[
        [EP_SIZE, N_LOCAL_EXPERTS, SIGNAL_PAD], pl.INT32
    ],
    routed_output: pld.DistributedTensor[[ROUTE_T_DYN, D], pl.BF16],
    combine_arrived: pld.DistributedTensor[
        [EP_SIZE, N_LOCAL_EXPERTS, SIGNAL_PAD], pl.INT32
    ],
    moe_num_tokens: pl.Tensor[[EP_SIZE], pl.INT32],
    attention_num_tokens: pl.Tensor[[EP_SIZE], pl.INT32],
    rank: pl.Scalar[pl.INT32],
    wq_a_scale: pl.Tensor[[N_LAYERS * (1), Q_LORA], pl.FP32],
    wq_b_scale: pl.Tensor[[N_LAYERS * (1), LOCAL_H * HEAD_DIM], pl.FP32],
    wkv_scale: pl.Tensor[[N_LAYERS * (1), HEAD_DIM], pl.FP32],
    index_wq_b_scale: pl.Tensor[[INDEX_SOURCE_COUNT * (1), INDEX_H * INDEX_DIM], pl.FP32],
    routed_w1_scale: pl.Tensor[[N_LAYERS * (N_LOCAL_EXPERTS * (1)), MOE_INTER], pl.FP32],
    routed_w2_scale: pl.Tensor[[N_LAYERS * (N_LOCAL_EXPERTS * (1)), D], pl.FP32],
    routed_w3_scale: pl.Tensor[[N_LAYERS * (N_LOCAL_EXPERTS * (1)), MOE_INTER], pl.FP32],
    shared_w1_scale: pl.Tensor[[N_LAYERS * (1), MOE_INTER], pl.FP32],
    shared_w2_scale: pl.Tensor[[N_LAYERS * (1), D], pl.FP32],
    shared_w3_scale: pl.Tensor[[N_LAYERS * (1), MOE_INTER], pl.FP32],
    output_window: pld.DistributedTensor[[DECODE_CAPACITY, ATTN_PARTIAL_WIDTH], pl.BF16],
    output_arrived: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    ffn_window: pld.DistributedTensor[[DECODE_CAPACITY, D], pl.BF16],
    ffn_arrived: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    eplb_mapping: pl.Tensor[[EPLB_BANK_ROWS, N_RANKS], pl.INT32],
    eplb_replicas: pl.Tensor[[EPLB_BANK_ROWS], pl.INT32],
    eplb_load: pl.Tensor[[EPLB_LAYERS, META_SLOTS], pl.INT32],
    eplb_control: pl.Tensor[[2], pl.INT32],
) -> tuple[
    pl.Tensor[[LOCAL_T_DYN, HC_MULT, D], pl.FP32],
    pl.Tensor[[LOCAL_T_DYN, HC_MULT], pl.FP32],
    pl.Tensor[[DECODE_CAPACITY, ROPE_DIM // 2], pl.FP32],
    pl.Tensor[[DECODE_CAPACITY, ROPE_DIM // 2], pl.FP32],
]:
    local_gate_inputs = pl.create_tensor([MOE_TOKENS, D], dtype=pl.BF16)
    local_gate_indices = pl.create_tensor([MOE_TOKENS, ROUTE_WIDTH], dtype=pl.INT32)
    local_gate_weights = pl.create_tensor([MOE_TOKENS, ROUTE_WIDTH], dtype=pl.FP32)
    attention_count = pl.read(attention_num_tokens, [rank])
    x_hc.bind_dynamic(0, LOCAL_T_DYN)
    pre_mix.bind_dynamic(0, LOCAL_T_DYN)
    window_cache_pool.bind_dynamic(0, FWD_ORI_BLOCKS_DYN)
    window_cache_scale_pool.bind_dynamic(0, FWD_ORI_BLOCKS_DYN)
    compressed_cache_pool.bind_dynamic(0, FWD_CMP_BLOCKS_DYN)
    compressed_cache_scale_pool.bind_dynamic(0, FWD_CMP_BLOCKS_DYN)
    index_cache_pool.bind_dynamic(0, FWD_INDEX_BLOCKS_DYN)
    index_cache_scale_pool.bind_dynamic(0, FWD_INDEX_BLOCKS_DYN)
    c2a_compressed_slots.bind_dynamic(0, T_DYN)
    c2a_index_block_table.bind_dynamic(0, B_DYN)
    c2a_index_block_table.bind_dynamic(1, FWD_C2A_TABLE_DYN)
    state_cache_pool.bind_dynamic(0, FWD_STATE_BLOCKS_DYN)
    tokens = pl.tensor.dim(x_hc, 0)
    position_ids.bind_dynamic(0, T_DYN)
    freqs_cos.bind_dynamic(1, ROPE_ROWS_DYN)
    freqs_sin.bind_dynamic(1, ROPE_ROWS_DYN)
    global_tokens = pl.tensor.dim(position_ids, 0)
    compressed_token_rope_cos = pl.slice(token_rope_cos, [global_tokens, ROPE_DIM // 2], [0, 0])
    compressed_token_rope_sin = pl.slice(token_rope_sin, [global_tokens, ROPE_DIM // 2], [0, 0])
    base_rope_cos = pl.create_tensor([global_tokens, ROPE_DIM // 2], dtype=pl.FP32)
    base_rope_sin = pl.create_tensor([global_tokens, ROPE_DIM // 2], dtype=pl.FP32)
    c2a_rope_cos = pl.create_tensor([global_tokens, ROPE_DIM // 2], dtype=pl.FP32)
    c2a_rope_sin = pl.create_tensor([global_tokens, ROPE_DIM // 2], dtype=pl.FP32)
    materialize_rope_rows(
        freqs_cos[0], freqs_sin[0], position_ids, attention_count, base_rope_cos, base_rope_sin, False,
    )
    materialize_rope_rows(
        freqs_cos[1], freqs_sin[1], position_ids, attention_count,
        compressed_token_rope_cos, compressed_token_rope_sin, False,
    )
    materialize_rope_rows(
        freqs_cos[1], freqs_sin[1], position_ids, attention_count, c2a_rope_cos, c2a_rope_sin, True,
    )
    c2a_compressed_lens = pl.create_tensor([global_tokens], dtype=pl.INT32)
    prepare_compressed_lens(position_ids, c2a_compressed_lens, 1)
    window_blocks_per_layer = pl.tensor.dim(window_cache_pool, 0) // N_LAYERS
    compressed_blocks_per_source = pl.tensor.dim(compressed_cache_pool, 0) // KV_SOURCE_COUNT
    index_blocks_per_source = pl.tensor.dim(index_cache_pool, 0) // KV_SOURCE_COUNT
    state_blocks_per_source = pl.tensor.dim(state_cache_pool, 0) // C2A_SOURCE_COUNT
    attention_hidden = pl.create_tensor([tokens, HC_MULT, D], dtype=pl.FP32)
    attention_pre_mix = pl.create_tensor([tokens, HC_MULT], dtype=pl.FP32)
    topk_indices = pl.create_tensor([global_tokens, INDEX_TOPK], dtype=pl.INT32)
    x_mixed = pl.create_tensor([tokens, D], dtype=pl.BF16)
    local_moe_tokens = pl.read(moe_num_tokens, [rank])
    source_mask, route_signals, all_two_rows = _moe_source_mask(moe_num_tokens)
    idle_rank = TP_SIZE == 1 and attention_count == 0 and local_moe_tokens == 0
    use_overlap = TP_SIZE == 1 and all_two_rows == 0
    prior_round = pl.array.create(1, pl.TASK_ID)
    idle_reuse = pl.array.create(1, pl.TASK_ID)
    # Layer 0 does not consume Engram. Before the full-chip EP collective,
    # every rank must have serviced its peers, including ranks without tokens.
    if FUSED_MOE:
        if idle_rank:
            with pl.at(level=pl.Level.CORE_GROUP, name_hint="fdm_idle_entry",
                       deps=[engram_released], allow_early_resolve=False) as ready:
                anchor = pl.read(x_hc, [0, 0, 0])
                pl.write(x_hc, [0, 0, 0], anchor)
            idle_reuse[0] = ready
        else:
            idle_reuse[0] = engram_released[0]
    elif TP_SIZE == 1:
        if idle_rank:
            idle_reuse[0] = _idle_round_entry(x_hc)
    ffn_input = pl.create_tensor([tokens, D], dtype=pl.BF16)
    ffn_owned = pl.create_tensor([tokens, D], dtype=pl.BF16)
    ffn_post = pl.create_tensor([tokens, HC_MULT], dtype=pl.FP32)
    ffn_residual = pl.create_tensor([tokens, HC_MULT, HC_MULT], dtype=pl.FP32)
    selected_kv = pl.create_tensor([tokens, 128 + INDEX_TOPK, HEAD_DIM], dtype=pl.BF16)
    selected_indices = pl.create_tensor([tokens, 128 + INDEX_TOPK], dtype=pl.INT32)
    for layer in pl.range(0, 20):
        if not idle_rank and (layer == 1 or layer == 14):
            with pl.scope():
                engram_slot = layer // 14
                engram_from_rows(
                    engram_lookup[engram_slot], engram_wkv[engram_slot], engram_weight[engram_slot], engram_rotation, x_hc, x_hc,
                )
        with pl.scope():
            if not idle_rank:
                layer_window_cache = pl.slice(window_cache_pool, [window_blocks_per_layer, BLOCK_SIZE, 1, HEAD_DIM], [layer * window_blocks_per_layer, 0, 0, 0])
                layer_window_cache_scale = pl.slice(window_cache_scale_pool, [window_blocks_per_layer, BLOCK_SIZE, 1, HEAD_DIM // WINDOW_CACHE_GROUP], [layer * window_blocks_per_layer, 0, 0, 0])
                layer_hc_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32] = pl.slice(hc_attn_fn, [MIX_HC, HC_DIM], [layer * MIX_HC, 0])
                layer_hc_scale: pl.Tensor[[3], pl.FP32] = pl.slice(hc_attn_scale, [3], [layer * 3])
                layer_hc_base: pl.Tensor[[MIX_HC], pl.FP32] = pl.slice(hc_attn_base, [MIX_HC], [layer * MIX_HC])
                layer_norm_weight: pl.Tensor[[D], pl.BF16] = pl.slice(attn_norm_weight, [D], [layer * D])
                layer_wq_a: pl.Tensor[[D, Q_LORA], QA_KV_DTYPE, pl.NZ] = wq_a[layer]
                layer_wq_a_scale: pl.Tensor[[1, Q_LORA], pl.FP32, pl.ND] = pl.slice(wq_a_scale, [1, Q_LORA], [layer * (1), 0])
                layer_q_norm: pl.Tensor[[Q_LORA], pl.BF16] = pl.slice(q_norm_weight, [Q_LORA], [layer * Q_LORA])
                layer_wq_b: pl.Tensor[[Q_LORA, LOCAL_H * HEAD_DIM], pl.INT8, pl.NZ] = wq_b[layer]
                layer_wq_b_scale: pl.Tensor[[1, LOCAL_H * HEAD_DIM], pl.FP32, pl.ND] = pl.slice(wq_b_scale, [1, LOCAL_H * HEAD_DIM], [layer * (1), 0])
                layer_wkv: pl.Tensor[[D, HEAD_DIM], QA_KV_DTYPE, pl.NZ] = wkv[layer]
                layer_wkv_scale: pl.Tensor[[1, HEAD_DIM], pl.FP32, pl.ND] = pl.slice(wkv_scale, [1, HEAD_DIM], [layer * (1), 0])
                layer_kv_norm: pl.Tensor[[HEAD_DIM], pl.BF16] = pl.slice(kv_norm_weight, [HEAD_DIM], [layer * HEAD_DIM])
                layer_sink: pl.Tensor[[LOCAL_H], pl.FP32] = pl.slice(attn_sink, [LOCAL_H], [layer * LOCAL_H])
                layer_wo_a: pl.Tensor[[LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], pl.BF16, pl.NZ] = pl.slice(wo_a, [LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], [layer * LOCAL_O_GROUPS, 0, 0])
                layer_wo_b: pl.Tensor[[LOCAL_O_WIDTH, D], pl.BF16, pl.NZ] = wo_b[layer]
                if layer < SWA_LAYER_COUNT:
                    layer_swa_wo_a = pl.slice(swa_wo_a, [LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], [layer * LOCAL_O_GROUPS, 0, 0])
                    layer_swa_wo_b = swa_wo_b[layer]
                    swa_attention_output = pl.create_tensor([tokens, ATTN_PARTIAL_WIDTH], dtype=pl.BF16)
                    decode_swa(
                        x_hc, pre_mix, layer_hc_fn, layer_hc_scale, layer_hc_base,
                        layer_norm_weight, layer_wq_a, layer_wq_a_scale, layer_q_norm,
                        layer_wq_b, layer_wq_b_scale, layer_wkv, layer_wkv_scale, layer_kv_norm,
                        layer_sink, layer_swa_wo_a, layer_swa_wo_b, base_rope_cos, base_rope_sin,
                        window_slots, window_indices, layer_window_cache, layer_window_cache_scale,
                        swa_attention_output, attention_hidden, attention_pre_mix, ffn_input,
                        attention_count, output_window, output_arrived, rank // TP_SIZE * TP_SIZE, rank % TP_SIZE, layer + 1,
                        route_signals,
                    )
                elif (layer - 2) % 6 == 0:
                    full_source_id = (layer - 2) // 6
                    full_compressed_cache = pl.slice(compressed_cache_pool, [compressed_blocks_per_source, BLOCK_SIZE, 1, HEAD_DIM // 2], [full_source_id * compressed_blocks_per_source, 0, 0, 0])
                    full_compressed_cache_scale = pl.slice(compressed_cache_scale_pool, [compressed_blocks_per_source, BLOCK_SIZE, 1, HEAD_DIM // COMPRESSED_CACHE_GROUP], [full_source_id * compressed_blocks_per_source, 0, 0, 0])
                    full_index_cache = pl.slice(index_cache_pool, [index_blocks_per_source, BLOCK_SIZE, 1, INDEX_DIM // 2], [full_source_id * index_blocks_per_source, 0, 0, 0])
                    full_index_cache_scale = pl.slice(index_cache_scale_pool, [index_blocks_per_source, BLOCK_SIZE, 1, INDEX_DIM // INDEX_CACHE_GROUP], [full_source_id * index_blocks_per_source, 0, 0, 0])
                    full_state_cache = pl.slice(state_cache_pool, [state_blocks_per_source, STATE_CAPACITY, STATE_WIDTH], [full_source_id * state_blocks_per_source, 0, 0])
                    full_index_wq_b_scale: pl.Tensor[[1, INDEX_H * INDEX_DIM], pl.FP32, pl.ND] = pl.slice(index_wq_b_scale, [1, INDEX_H * INDEX_DIM], [(layer - 2) // 6 * (1), 0])
                    full_c2a_compressor_wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.ND] = c2a_compressor_wkv[full_source_id]
                    full_c2a_compressor_wgate: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.ND] = c2a_compressor_wgate[full_source_id]
                    full_compressor_norm: pl.Tensor[[HEAD_DIM], pl.BF16] = pl.slice(compressor_norm_weight, [HEAD_DIM], [full_source_id * HEAD_DIM])
                    full_index_wk: pl.Tensor[[HEAD_DIM, INDEX_DIM], pl.BF16, pl.ND] = index_wk[full_source_id]
                    full_index_norm: pl.Tensor[[INDEX_DIM], pl.BF16] = pl.slice(index_norm_weight, [INDEX_DIM], [full_source_id * INDEX_DIM])
                    full_index_wq_b: pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.INT8] = index_wq_b[full_source_id]
                    full_index_weights_proj: pl.Tensor[[D, INDEX_H], pl.BF16, pl.ND] = index_weights_proj[full_source_id]
                    decode_c2a_full(
                        x_hc, pre_mix, layer_hc_fn, layer_hc_scale, layer_hc_base, layer_norm_weight, layer_wq_a, layer_wq_a_scale, layer_q_norm, layer_wq_b, layer_wq_b_scale, layer_wkv, layer_wkv_scale, layer_kv_norm, layer_sink, layer_wo_a, layer_wo_b, compressed_token_rope_cos, compressed_token_rope_sin, window_slots, window_indices, layer_window_cache, layer_window_cache_scale, full_compressed_cache, full_compressed_cache_scale, token_to_req_indices, c2a_compressed_lens, full_index_cache, full_index_cache_scale, c2a_index_block_table, position_ids, c2a_rope_cos, c2a_rope_sin, full_c2a_compressor_wkv, full_c2a_compressor_wgate, query_start_loc, state_block_table, full_state_cache, full_compressor_norm, c2a_compressed_slots, full_index_wk, full_index_norm, full_index_wq_b, full_index_wq_b_scale, full_index_weights_proj, topk_indices, attention_hidden, attention_pre_mix, ffn_input, attention_count, output_window, output_arrived, rank // TP_SIZE * TP_SIZE, rank % TP_SIZE, layer + 1,
                        selected_kv, selected_indices, route_signals,
                    )
                else:
                    reuse_source_id = (layer - 2) // 6
                    reuse_compressed_cache = pl.slice(compressed_cache_pool, [compressed_blocks_per_source, BLOCK_SIZE, 1, HEAD_DIM // 2], [reuse_source_id * compressed_blocks_per_source, 0, 0, 0])
                    reuse_compressed_cache_scale = pl.slice(compressed_cache_scale_pool, [compressed_blocks_per_source, BLOCK_SIZE, 1, HEAD_DIM // COMPRESSED_CACHE_GROUP], [reuse_source_id * compressed_blocks_per_source, 0, 0, 0])
                    decode_c2a_reuse(
                        x_hc, pre_mix, layer_hc_fn, layer_hc_scale, layer_hc_base, layer_norm_weight, layer_wq_a, layer_wq_a_scale, layer_q_norm, layer_wq_b, layer_wq_b_scale, layer_wkv, layer_wkv_scale, layer_kv_norm, layer_sink, layer_wo_a, layer_wo_b, compressed_token_rope_cos, compressed_token_rope_sin, window_slots, window_indices, layer_window_cache, layer_window_cache_scale, reuse_compressed_cache, reuse_compressed_cache_scale, topk_indices, attention_hidden, attention_pre_mix, ffn_input, attention_count, output_window, output_arrived, rank // TP_SIZE * TP_SIZE, rank % TP_SIZE, layer + 1,
                        selected_kv, selected_indices, route_signals,
                    )
            ffn_routed_base = layer * N_LOCAL_EXPERTS
            ffn_hc_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32] = pl.slice(hc_ffn_fn, [MIX_HC, HC_DIM], [layer * MIX_HC, 0])
            ffn_hc_scale: pl.Tensor[[3], pl.FP32] = pl.slice(hc_ffn_scale, [3], [layer * 3])
            ffn_hc_base: pl.Tensor[[MIX_HC], pl.FP32] = pl.slice(hc_ffn_base, [MIX_HC], [layer * MIX_HC])
            layer_ffn_norm: pl.Tensor[[D], pl.BF16] = pl.slice(ffn_norm_weight, [D], [layer * D])
            ffn_gate_weight: pl.Tensor[[N_EXPERTS, D], pl.FP32] = pl.slice(gate_weight, [N_EXPERTS, D], [layer * N_EXPERTS, 0])
            ffn_correction_bias: pl.Tensor[[N_EXPERTS], pl.FP32] = pl.slice(correction_bias, [N_EXPERTS], [layer * N_EXPERTS])
            ffn_routed_w1: pl.Tensor[[N_LOCAL_EXPERTS, ROUTED_UP_K, ROUTED_UP_N], pl.INT8, ROUTED_LAYOUT] = pl.slice(routed_w1, [N_LOCAL_EXPERTS, ROUTED_UP_K, ROUTED_UP_N], [ffn_routed_base, 0, 0])
            ffn_routed_w1_scale: pl.Tensor[[N_LOCAL_EXPERTS * (1), MOE_INTER], pl.FP32, pl.ND] = pl.slice(routed_w1_scale, [N_LOCAL_EXPERTS * (1), MOE_INTER], [layer * (N_LOCAL_EXPERTS * (1)), 0])
            ffn_routed_w2: pl.Tensor[[N_LOCAL_EXPERTS, ROUTED_DOWN_K, ROUTED_DOWN_N], pl.INT8, ROUTED_LAYOUT] = pl.slice(routed_w2, [N_LOCAL_EXPERTS, ROUTED_DOWN_K, ROUTED_DOWN_N], [ffn_routed_base, 0, 0])
            ffn_routed_w2_scale: pl.Tensor[[N_LOCAL_EXPERTS * (1), D], pl.FP32, pl.ND] = pl.slice(routed_w2_scale, [N_LOCAL_EXPERTS * (1), D], [layer * (N_LOCAL_EXPERTS * (1)), 0])
            ffn_routed_w3: pl.Tensor[[N_LOCAL_EXPERTS, ROUTED_UP_K, ROUTED_UP_N], pl.INT8, ROUTED_LAYOUT] = pl.slice(routed_w3, [N_LOCAL_EXPERTS, ROUTED_UP_K, ROUTED_UP_N], [ffn_routed_base, 0, 0])
            ffn_routed_w3_scale: pl.Tensor[[N_LOCAL_EXPERTS * (1), MOE_INTER], pl.FP32, pl.ND] = pl.slice(routed_w3_scale, [N_LOCAL_EXPERTS * (1), MOE_INTER], [layer * (N_LOCAL_EXPERTS * (1)), 0])
            ffn_shared_w13: pl.Tensor[[D, 2 * MOE_INTER], pl.INT8, pl.NZ] = shared_w13[layer]
            ffn_shared_w1_scale: pl.Tensor[[1, MOE_INTER], pl.FP32, pl.ND] = pl.slice(shared_w1_scale, [1, MOE_INTER], [layer * (1), 0])
            ffn_shared_w2: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ] = shared_w2[layer]
            ffn_shared_w2_scale: pl.Tensor[[1, D], pl.FP32, pl.ND] = pl.slice(shared_w2_scale, [1, D], [layer * (1), 0])
            ffn_shared_w3_scale: pl.Tensor[[1, MOE_INTER], pl.FP32, pl.ND] = pl.slice(shared_w3_scale, [1, MOE_INTER], [layer * (1), 0])
            ffn_reuse_deps = pl.array.create(1, pl.TASK_ID)
            if FUSED_MOE and layer == 0:
                ffn_reuse_deps[0] = idle_reuse[0]
            elif use_overlap:
                if idle_rank and layer == 0:
                    ffn_reuse_deps[0] = idle_reuse[0]
                elif layer > 0:
                    ffn_reuse_deps[0] = prior_round[0]
            route_payload = pl.create_tensor([MOE_TOKENS, D], dtype=pl.INT8)
            route_scales = pl.create_tensor([1, MOE_TOKENS], dtype=pl.FP32)
            _, round_counts = decode_moe_sublayer(
                attention_hidden, attention_pre_mix, ffn_hc_fn, ffn_hc_scale, ffn_hc_base,
                layer_ffn_norm, ffn_gate_weight, ffn_correction_bias,
                ffn_routed_w1, ffn_routed_w1_scale, ffn_routed_w2, ffn_routed_w2_scale,
                ffn_routed_w3, ffn_routed_w3_scale,
                ffn_shared_w13, ffn_shared_w1_scale, ffn_shared_w2, ffn_shared_w2_scale,
                ffn_shared_w3_scale,
                recv_meta, recv_x, recv_weights, arrived, data_arrived,
                routed_output, combine_arrived, ffn_input, ffn_owned, pre_mix, ffn_post, ffn_residual,
                local_gate_inputs, local_gate_indices, local_gate_weights,
                local_moe_tokens, rank, rank % TP_SIZE, layer + 1, ffn_reuse_deps, prior_round, False, False, MOE_TOKENS,
                route_payload, route_scales, source_mask, route_signals,
                use_overlap and not idle_rank and layer + 1 < 20, all_two_rows,
                local_experts=N_LOCAL_EXPERTS, top_k=TOPK, logical_experts=N_EXPERTS, meta_cols=META_SLOTS,
                enable_eplb=EPLB_ENABLED, eplb_mapping=eplb_mapping, eplb_replicas=eplb_replicas,
                eplb_load=eplb_load, eplb_control=eplb_control,
                eplb_layer=layer, eplb_wave=pl.cast(0, pl.INT32),
            )
            if not idle_rank:
                prefill_ffn_restore(
                    attention_hidden, ffn_owned, ffn_post, ffn_residual,
                    ffn_window, ffn_arrived, x_mixed, x_hc,
                    rank // TP_SIZE * TP_SIZE, rank % TP_SIZE, local_moe_tokens, layer + 1,
                    prefill=False, local_b4=route_signals,
                )
    if use_overlap and idle_rank:
        with pl.at(
            level=pl.Level.CORE_GROUP, name_hint="idle_encoder_anchor",
            deps=[prior_round[0]], allow_early_resolve=False,
        ):
            anchor = pl.read(x_hc, [0, 0, 0])
            pl.write(x_hc, [0, 0, 0], anchor)
    return x_hc, pre_mix, token_rope_cos, token_rope_sin


@pl.jit.inline(auto_scope=False)
def decode_decoder(
    x_hc: pl.Tensor[[LOCAL_T_DYN, HC_MULT, D], pl.FP32],
    pre_mix: pl.Tensor[[LOCAL_T_DYN, HC_MULT], pl.FP32],
    hc_attn_fn: pl.Tensor[[N_LAYERS * MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[N_LAYERS * 3], pl.FP32],
    hc_attn_base: pl.Tensor[[N_LAYERS * MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[N_LAYERS * D], pl.BF16],
    wq_a: pl.Tensor[[N_LAYERS, D, Q_LORA], QA_KV_DTYPE, pl.NZ],
    q_norm_weight: pl.Tensor[[N_LAYERS * Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[N_LAYERS, Q_LORA, LOCAL_H * HEAD_DIM], pl.INT8, pl.NZ],
    wkv: pl.Tensor[[N_LAYERS, D, HEAD_DIM], QA_KV_DTYPE, pl.NZ],
    kv_norm_weight: pl.Tensor[[N_LAYERS * HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[N_LAYERS * LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[N_LAYERS * LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], pl.BF16, pl.NZ],
    wo_b: pl.Tensor[[N_LAYERS, LOCAL_O_WIDTH, D], pl.BF16, pl.NZ],
    token_rope_cos: pl.Tensor[[DECODE_CAPACITY, ROPE_DIM // 2], pl.FP32],
    token_rope_sin: pl.Tensor[[DECODE_CAPACITY, ROPE_DIM // 2], pl.FP32],
    window_slots: pl.Tensor[[T_DYN], pl.INT64],
    window_indices: pl.Tensor[[T_DYN, BLOCK_SIZE], pl.INT32],
    window_cache_pool: pl.Tensor[[FWD_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.UINT8],
    window_cache_scale_pool: pl.Tensor[[FWD_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, HEAD_DIM // WINDOW_CACHE_GROUP], pl.BF16],
    compressed_cache_pool: pl.Tensor[[FWD_CMP_BLOCKS_DYN, BLOCK_SIZE, 1, HEAD_DIM // 2], pl.UINT8],
    compressed_cache_scale_pool: pl.Tensor[[FWD_CMP_BLOCKS_DYN, BLOCK_SIZE, 1, HEAD_DIM // COMPRESSED_CACHE_GROUP], pl.BF16],
    token_to_req_indices: pl.Tensor[[T_DYN], pl.INT32],
    position_ids: pl.Tensor[[T_DYN], pl.INT32],
    index_cache_pool: pl.Tensor[[FWD_INDEX_BLOCKS_DYN, BLOCK_SIZE, 1, INDEX_DIM // 2], pl.UINT8],
    index_cache_scale_pool: pl.Tensor[[FWD_INDEX_BLOCKS_DYN, BLOCK_SIZE, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.UINT8],
    c1a_index_block_table: pl.Tensor[[B_DYN, FWD_C1A_TABLE_DYN], pl.INT32],
    c2a_compressor_wkv: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.ND],
    c2a_compressor_wgate: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.ND],
    c1a_compressor_wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.ND],
    query_start_loc: pl.Tensor[[Q_START_DYN], pl.INT32],
    state_block_table: pl.Tensor[[B_DYN, 1], pl.INT32],
    state_cache_pool: pl.Tensor[[FWD_STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32],
    compressor_norm_weight: pl.Tensor[[KV_SOURCE_COUNT * HEAD_DIM], pl.BF16],
    c1a_compressed_slots: pl.Tensor[[T_DYN], pl.INT64],
    index_wk: pl.Tensor[[INDEX_SOURCE_COUNT, HEAD_DIM, INDEX_DIM], pl.BF16, pl.ND],
    index_norm_weight: pl.Tensor[[INDEX_SOURCE_COUNT * INDEX_DIM], pl.BF16],
    index_wq_b: pl.Tensor[[INDEX_SOURCE_COUNT, Q_LORA, INDEX_H * INDEX_DIM], pl.INT8],
    index_weights_proj: pl.Tensor[[INDEX_SOURCE_COUNT, D, INDEX_H], pl.BF16, pl.ND],
    hc_ffn_fn: pl.Tensor[[N_LAYERS * MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[N_LAYERS * 3], pl.FP32],
    hc_ffn_base: pl.Tensor[[N_LAYERS * MIX_HC], pl.FP32],
    ffn_norm_weight: pl.Tensor[[N_LAYERS * D], pl.BF16],
    gate_weight: pl.Tensor[[N_LAYERS * N_EXPERTS, D], pl.FP32],
    correction_bias: pl.Tensor[[N_LAYERS * N_EXPERTS], pl.FP32],
    routed_w1: pl.Tensor[[N_LAYERS * N_LOCAL_EXPERTS, ROUTED_UP_K, ROUTED_UP_N], pl.INT8, ROUTED_LAYOUT],
    routed_w2: pl.Tensor[[N_LAYERS * N_LOCAL_EXPERTS, ROUTED_DOWN_K, ROUTED_DOWN_N], pl.INT8, ROUTED_LAYOUT],
    routed_w3: pl.Tensor[[N_LAYERS * N_LOCAL_EXPERTS, ROUTED_UP_K, ROUTED_UP_N], pl.INT8, ROUTED_LAYOUT],

    shared_w13: pl.Tensor[[N_LAYERS, D, 2 * MOE_INTER], pl.INT8, pl.NZ],
    shared_w2: pl.Tensor[[N_LAYERS, MOE_INTER, D], pl.INT8, pl.NZ],
    recv_meta: pld.DistributedTensor[[META_ROWS, META_COLS], pl.INT32],
    recv_x: pld.DistributedTensor[[ROUTED_RECV_ROWS, D], pl.INT8],
    recv_weights: pld.DistributedTensor[[ROUTED_RECV_ROWS, AUX_WIDTH], pl.FP32],
    arrived: pld.DistributedTensor[[EP_SIZE, SIGNAL_PAD], pl.INT32],
    data_arrived: pld.DistributedTensor[
        [EP_SIZE, N_LOCAL_EXPERTS, SIGNAL_PAD], pl.INT32
    ],
    routed_output: pld.DistributedTensor[[ROUTE_T_DYN, D], pl.BF16],
    combine_arrived: pld.DistributedTensor[
        [EP_SIZE, N_LOCAL_EXPERTS, SIGNAL_PAD], pl.INT32
    ],
    moe_num_tokens: pl.Tensor[[EP_SIZE], pl.INT32],
    attention_num_tokens: pl.Tensor[[EP_SIZE], pl.INT32],
    rank: pl.Scalar[pl.INT32],
    wq_a_scale: pl.Tensor[[N_LAYERS * (1), Q_LORA], pl.FP32],
    wq_b_scale: pl.Tensor[[N_LAYERS * (1), LOCAL_H * HEAD_DIM], pl.FP32],
    wkv_scale: pl.Tensor[[N_LAYERS * (1), HEAD_DIM], pl.FP32],
    index_wq_b_scale: pl.Tensor[[INDEX_SOURCE_COUNT * (1), INDEX_H * INDEX_DIM], pl.FP32],
    routed_w1_scale: pl.Tensor[[N_LAYERS * (N_LOCAL_EXPERTS * (1)), MOE_INTER], pl.FP32],
    routed_w2_scale: pl.Tensor[[N_LAYERS * (N_LOCAL_EXPERTS * (1)), D], pl.FP32],
    routed_w3_scale: pl.Tensor[[N_LAYERS * (N_LOCAL_EXPERTS * (1)), MOE_INTER], pl.FP32],
    shared_w1_scale: pl.Tensor[[N_LAYERS * (1), MOE_INTER], pl.FP32],
    shared_w2_scale: pl.Tensor[[N_LAYERS * (1), D], pl.FP32],
    shared_w3_scale: pl.Tensor[[N_LAYERS * (1), MOE_INTER], pl.FP32],
    output_window: pld.DistributedTensor[[DECODE_CAPACITY, ATTN_PARTIAL_WIDTH], pl.BF16],
    output_arrived: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    ffn_window: pld.DistributedTensor[[DECODE_CAPACITY, D], pl.BF16],
    ffn_arrived: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    tap_row_indices: pl.Tensor[[TAP_ROWS_DYN], pl.INT32],
    target_hidden: pl.Tensor[[TAP_ROWS_DYN, TAP_WIDTH], pl.BF16],
    eplb_mapping: pl.Tensor[[EPLB_BANK_ROWS, N_RANKS], pl.INT32],
    eplb_replicas: pl.Tensor[[EPLB_BANK_ROWS], pl.INT32],
    eplb_load: pl.Tensor[[EPLB_LAYERS, META_SLOTS], pl.INT32],
    eplb_control: pl.Tensor[[2], pl.INT32],
):
    local_gate_inputs = pl.create_tensor([MOE_TOKENS, D], dtype=pl.BF16)
    local_gate_indices = pl.create_tensor([MOE_TOKENS, ROUTE_WIDTH], dtype=pl.INT32)
    local_gate_weights = pl.create_tensor([MOE_TOKENS, ROUTE_WIDTH], dtype=pl.FP32)
    attention_count = pl.read(attention_num_tokens, [rank])
    x_hc.bind_dynamic(0, LOCAL_T_DYN)
    pre_mix.bind_dynamic(0, LOCAL_T_DYN)
    window_cache_pool.bind_dynamic(0, FWD_ORI_BLOCKS_DYN)
    window_cache_scale_pool.bind_dynamic(0, FWD_ORI_BLOCKS_DYN)
    compressed_cache_pool.bind_dynamic(0, FWD_CMP_BLOCKS_DYN)
    compressed_cache_scale_pool.bind_dynamic(0, FWD_CMP_BLOCKS_DYN)
    index_cache_pool.bind_dynamic(0, FWD_INDEX_BLOCKS_DYN)
    index_cache_scale_pool.bind_dynamic(0, FWD_INDEX_BLOCKS_DYN)
    c1a_compressed_slots.bind_dynamic(0, T_DYN)
    c1a_index_block_table.bind_dynamic(0, B_DYN)
    c1a_index_block_table.bind_dynamic(1, FWD_C1A_TABLE_DYN)
    state_cache_pool.bind_dynamic(0, FWD_STATE_BLOCKS_DYN)
    tokens = pl.tensor.dim(x_hc, 0)
    position_ids.bind_dynamic(0, T_DYN)
    global_tokens = pl.tensor.dim(position_ids, 0)
    compressed_token_rope_cos = pl.slice(token_rope_cos, [global_tokens, ROPE_DIM // 2], [0, 0])
    compressed_token_rope_sin = pl.slice(token_rope_sin, [global_tokens, ROPE_DIM // 2], [0, 0])
    c1a_compressed_lens = pl.create_tensor([global_tokens], dtype=pl.INT32)
    prepare_compressed_lens(position_ids, c1a_compressed_lens, 0)
    window_blocks_per_layer = pl.tensor.dim(window_cache_pool, 0) // N_LAYERS
    compressed_blocks_per_source = pl.tensor.dim(compressed_cache_pool, 0) // KV_SOURCE_COUNT
    index_blocks_per_source = pl.tensor.dim(index_cache_pool, 0) // KV_SOURCE_COUNT
    attention_hidden = pl.create_tensor([tokens, HC_MULT, D], dtype=pl.FP32)
    attention_pre_mix = pl.create_tensor([tokens, HC_MULT], dtype=pl.FP32)
    topk_indices = pl.create_tensor([global_tokens, INDEX_TOPK], dtype=pl.INT32)
    pool_blocks_raw = pl.tensor.dim(c1a_index_block_table, 1) * (BLOCK_SIZE // CANDIDATE_BLOCK_SIZE)
    pool_block_capacity = pl.min(CANDIDATE_TOPK_BLOCKS, pl.max(32, (pool_blocks_raw + 31) // 32 * 32))
    pool_block_ids = pl.create_tensor([global_tokens, pool_block_capacity], dtype=pl.INT32)
    pool_block_counts = pl.create_tensor([global_tokens], dtype=pl.INT32)
    x_mixed = pl.create_tensor([tokens, D], dtype=pl.BF16)
    local_moe_tokens = pl.read(moe_num_tokens, [rank])
    source_mask, route_signals, all_two_rows = _moe_source_mask(moe_num_tokens)
    idle_rank = TP_SIZE == 1 and attention_count == 0 and local_moe_tokens == 0
    use_overlap = TP_SIZE == 1 and all_two_rows == 0
    prior_round = pl.array.create(1, pl.TASK_ID)
    idle_reuse = pl.array.create(1, pl.TASK_ID)
    if TP_SIZE == 1:
        if idle_rank:
            idle_reuse[0] = _idle_round_entry(x_hc)
    ffn_input = pl.create_tensor([tokens, D], dtype=pl.BF16)
    ffn_owned = pl.create_tensor([tokens, D], dtype=pl.BF16)
    ffn_post = pl.create_tensor([tokens, HC_MULT], dtype=pl.FP32)
    ffn_residual = pl.create_tensor([tokens, HC_MULT, HC_MULT], dtype=pl.FP32)
    selected_kv = pl.create_tensor([tokens, 128 + INDEX_TOPK, HEAD_DIM], dtype=pl.BF16)
    selected_indices = pl.create_tensor([tokens, 128 + INDEX_TOPK], dtype=pl.INT32)
    for layer in pl.range(20, 40):
        with pl.scope():
            if CAPTURE_DECODE_TAPS and not idle_rank:
                if layer >= 37 and layer <= 39:
                    capture_tap(x_hc, tap_row_indices, target_hidden, layer - 37)
            if not idle_rank:
                layer_window_cache = pl.slice(window_cache_pool, [window_blocks_per_layer, BLOCK_SIZE, 1, HEAD_DIM], [layer * window_blocks_per_layer, 0, 0, 0])
                layer_window_cache_scale = pl.slice(window_cache_scale_pool, [window_blocks_per_layer, BLOCK_SIZE, 1, HEAD_DIM // WINDOW_CACHE_GROUP], [layer * window_blocks_per_layer, 0, 0, 0])
                layer_source_id = 3
                layer_compressed_cache = pl.slice(compressed_cache_pool, [compressed_blocks_per_source, BLOCK_SIZE, 1, HEAD_DIM // 2], [layer_source_id * compressed_blocks_per_source, 0, 0, 0])
                layer_compressed_cache_scale = pl.slice(compressed_cache_scale_pool, [compressed_blocks_per_source, BLOCK_SIZE, 1, HEAD_DIM // COMPRESSED_CACHE_GROUP], [layer_source_id * compressed_blocks_per_source, 0, 0, 0])
                layer_hc_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32] = pl.slice(hc_attn_fn, [MIX_HC, HC_DIM], [layer * MIX_HC, 0])
                layer_hc_scale: pl.Tensor[[3], pl.FP32] = pl.slice(hc_attn_scale, [3], [layer * 3])
                layer_hc_base: pl.Tensor[[MIX_HC], pl.FP32] = pl.slice(hc_attn_base, [MIX_HC], [layer * MIX_HC])
                layer_norm_weight: pl.Tensor[[D], pl.BF16] = pl.slice(attn_norm_weight, [D], [layer * D])
                layer_wq_a: pl.Tensor[[D, Q_LORA], QA_KV_DTYPE, pl.NZ] = wq_a[layer]
                layer_wq_a_scale: pl.Tensor[[1, Q_LORA], pl.FP32, pl.ND] = pl.slice(wq_a_scale, [1, Q_LORA], [layer * (1), 0])
                layer_q_norm: pl.Tensor[[Q_LORA], pl.BF16] = pl.slice(q_norm_weight, [Q_LORA], [layer * Q_LORA])
                layer_wq_b: pl.Tensor[[Q_LORA, LOCAL_H * HEAD_DIM], pl.INT8, pl.NZ] = wq_b[layer]
                layer_wq_b_scale: pl.Tensor[[1, LOCAL_H * HEAD_DIM], pl.FP32, pl.ND] = pl.slice(wq_b_scale, [1, LOCAL_H * HEAD_DIM], [layer * (1), 0])
                layer_wkv: pl.Tensor[[D, HEAD_DIM], QA_KV_DTYPE, pl.NZ] = wkv[layer]
                layer_wkv_scale: pl.Tensor[[1, HEAD_DIM], pl.FP32, pl.ND] = pl.slice(wkv_scale, [1, HEAD_DIM], [layer * (1), 0])
                layer_kv_norm: pl.Tensor[[HEAD_DIM], pl.BF16] = pl.slice(kv_norm_weight, [HEAD_DIM], [layer * HEAD_DIM])
                layer_sink: pl.Tensor[[LOCAL_H], pl.FP32] = pl.slice(attn_sink, [LOCAL_H], [layer * LOCAL_H])
                layer_wo_a: pl.Tensor[[LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], pl.BF16, pl.NZ] = pl.slice(wo_a, [LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], [layer * LOCAL_O_GROUPS, 0, 0])
                layer_wo_b: pl.Tensor[[LOCAL_O_WIDTH, D], pl.BF16, pl.NZ] = wo_b[layer]
                if layer == 20:
                    full_index_source_id = 3
                    full_index_cache = pl.slice(index_cache_pool, [index_blocks_per_source, BLOCK_SIZE, 1, INDEX_DIM // 2], [full_index_source_id * index_blocks_per_source, 0, 0, 0])
                    full_index_cache_scale = pl.slice(index_cache_scale_pool, [index_blocks_per_source, BLOCK_SIZE, 1, INDEX_DIM // INDEX_CACHE_GROUP], [full_index_source_id * index_blocks_per_source, 0, 0, 0])
                    full_index_wq_b_scale: pl.Tensor[[1, INDEX_H * INDEX_DIM], pl.FP32, pl.ND] = pl.slice(index_wq_b_scale, [1, INDEX_H * INDEX_DIM], [3 * (1), 0])
                    full_compressor_norm: pl.Tensor[[HEAD_DIM], pl.BF16] = pl.slice(compressor_norm_weight, [HEAD_DIM], [layer_source_id * HEAD_DIM])
                    full_index_wk: pl.Tensor[[HEAD_DIM, INDEX_DIM], pl.BF16, pl.ND] = index_wk[full_index_source_id]
                    full_index_norm: pl.Tensor[[INDEX_DIM], pl.BF16] = pl.slice(index_norm_weight, [INDEX_DIM], [full_index_source_id * INDEX_DIM])
                    full_index_wq_b: pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.INT8] = index_wq_b[full_index_source_id]
                    full_index_weights_proj: pl.Tensor[[D, INDEX_H], pl.BF16, pl.ND] = index_weights_proj[full_index_source_id]
                    decode_c1a_full(
                        x_hc, pre_mix, layer_hc_fn, layer_hc_scale, layer_hc_base, layer_norm_weight, layer_wq_a, layer_wq_a_scale, layer_q_norm, layer_wq_b, layer_wq_b_scale, layer_wkv, layer_wkv_scale, layer_kv_norm, layer_sink, layer_wo_a, layer_wo_b, compressed_token_rope_cos, compressed_token_rope_sin, window_slots, window_indices, layer_window_cache, layer_window_cache_scale, layer_compressed_cache, layer_compressed_cache_scale, token_to_req_indices, c1a_compressed_lens, full_index_cache, full_index_cache_scale, c1a_index_block_table, compressed_token_rope_cos, compressed_token_rope_sin, c1a_compressor_wkv, full_compressor_norm, c1a_compressed_slots, full_index_wk, full_index_norm, full_index_wq_b, full_index_wq_b_scale, full_index_weights_proj, topk_indices, pool_block_ids, pool_block_counts, attention_hidden, attention_pre_mix, ffn_input, attention_count, output_window, output_arrived, rank // TP_SIZE * TP_SIZE, rank % TP_SIZE, layer + 1,
                        selected_kv, selected_indices, route_signals,
                    )
                elif (layer - 20) % 4 == 0:
                    reindex_index_source_id = (layer - 24) // 4 + 4
                    reindex_index_cache = pl.slice(index_cache_pool, [index_blocks_per_source, BLOCK_SIZE, 1, INDEX_DIM // 2], [layer_source_id * index_blocks_per_source, 0, 0, 0])
                    reindex_index_cache_scale = pl.slice(index_cache_scale_pool, [index_blocks_per_source, BLOCK_SIZE, 1, INDEX_DIM // INDEX_CACHE_GROUP], [layer_source_id * index_blocks_per_source, 0, 0, 0])
                    reindex_index_wq_b_scale: pl.Tensor[[1, INDEX_H * INDEX_DIM], pl.FP32, pl.ND] = pl.slice(index_wq_b_scale, [1, INDEX_H * INDEX_DIM], [((layer - 24) // 4 + 4) * (1), 0])
                    reindex_index_wq_b: pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.INT8] = index_wq_b[reindex_index_source_id]
                    reindex_index_weights_proj: pl.Tensor[[D, INDEX_H], pl.BF16, pl.ND] = index_weights_proj[reindex_index_source_id]
                    decode_c1a_reindex(
                        x_hc, pre_mix, layer_hc_fn, layer_hc_scale, layer_hc_base, layer_norm_weight, layer_wq_a, layer_wq_a_scale, layer_q_norm, layer_wq_b, layer_wq_b_scale, layer_wkv, layer_wkv_scale, layer_kv_norm, layer_sink, layer_wo_a, layer_wo_b, compressed_token_rope_cos, compressed_token_rope_sin, window_slots, window_indices, layer_window_cache, layer_window_cache_scale, layer_compressed_cache, layer_compressed_cache_scale, token_to_req_indices, c1a_compressed_lens, reindex_index_cache, reindex_index_cache_scale, c1a_index_block_table, pool_block_ids, pool_block_counts, reindex_index_wq_b, reindex_index_wq_b_scale, reindex_index_weights_proj, topk_indices, attention_hidden, attention_pre_mix, ffn_input, attention_count, output_window, output_arrived, rank // TP_SIZE * TP_SIZE, rank % TP_SIZE, layer + 1,
                        selected_kv, selected_indices, route_signals,
                    )
                else:
                    decode_c1a_reuse(
                        x_hc, pre_mix, layer_hc_fn, layer_hc_scale, layer_hc_base, layer_norm_weight, layer_wq_a, layer_wq_a_scale, layer_q_norm, layer_wq_b, layer_wq_b_scale, layer_wkv, layer_wkv_scale, layer_kv_norm, layer_sink, layer_wo_a, layer_wo_b, compressed_token_rope_cos, compressed_token_rope_sin, window_slots, window_indices, layer_window_cache, layer_window_cache_scale, layer_compressed_cache, layer_compressed_cache_scale, topk_indices, attention_hidden, attention_pre_mix, ffn_input, attention_count, output_window, output_arrived, rank // TP_SIZE * TP_SIZE, rank % TP_SIZE, layer + 1,
                        selected_kv, selected_indices, route_signals,
                    )
            ffn_routed_base = layer * N_LOCAL_EXPERTS
            ffn_hc_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32] = pl.slice(hc_ffn_fn, [MIX_HC, HC_DIM], [layer * MIX_HC, 0])
            ffn_hc_scale: pl.Tensor[[3], pl.FP32] = pl.slice(hc_ffn_scale, [3], [layer * 3])
            ffn_hc_base: pl.Tensor[[MIX_HC], pl.FP32] = pl.slice(hc_ffn_base, [MIX_HC], [layer * MIX_HC])
            layer_ffn_norm: pl.Tensor[[D], pl.BF16] = pl.slice(ffn_norm_weight, [D], [layer * D])
            ffn_gate_weight: pl.Tensor[[N_EXPERTS, D], pl.FP32] = pl.slice(gate_weight, [N_EXPERTS, D], [layer * N_EXPERTS, 0])
            ffn_correction_bias: pl.Tensor[[N_EXPERTS], pl.FP32] = pl.slice(correction_bias, [N_EXPERTS], [layer * N_EXPERTS])
            ffn_routed_w1: pl.Tensor[[N_LOCAL_EXPERTS, ROUTED_UP_K, ROUTED_UP_N], pl.INT8, ROUTED_LAYOUT] = pl.slice(routed_w1, [N_LOCAL_EXPERTS, ROUTED_UP_K, ROUTED_UP_N], [ffn_routed_base, 0, 0])
            ffn_routed_w1_scale: pl.Tensor[[N_LOCAL_EXPERTS * (1), MOE_INTER], pl.FP32, pl.ND] = pl.slice(routed_w1_scale, [N_LOCAL_EXPERTS * (1), MOE_INTER], [layer * (N_LOCAL_EXPERTS * (1)), 0])
            ffn_routed_w2: pl.Tensor[[N_LOCAL_EXPERTS, ROUTED_DOWN_K, ROUTED_DOWN_N], pl.INT8, ROUTED_LAYOUT] = pl.slice(routed_w2, [N_LOCAL_EXPERTS, ROUTED_DOWN_K, ROUTED_DOWN_N], [ffn_routed_base, 0, 0])
            ffn_routed_w2_scale: pl.Tensor[[N_LOCAL_EXPERTS * (1), D], pl.FP32, pl.ND] = pl.slice(routed_w2_scale, [N_LOCAL_EXPERTS * (1), D], [layer * (N_LOCAL_EXPERTS * (1)), 0])
            ffn_routed_w3: pl.Tensor[[N_LOCAL_EXPERTS, ROUTED_UP_K, ROUTED_UP_N], pl.INT8, ROUTED_LAYOUT] = pl.slice(routed_w3, [N_LOCAL_EXPERTS, ROUTED_UP_K, ROUTED_UP_N], [ffn_routed_base, 0, 0])
            ffn_routed_w3_scale: pl.Tensor[[N_LOCAL_EXPERTS * (1), MOE_INTER], pl.FP32, pl.ND] = pl.slice(routed_w3_scale, [N_LOCAL_EXPERTS * (1), MOE_INTER], [layer * (N_LOCAL_EXPERTS * (1)), 0])
            ffn_shared_w13: pl.Tensor[[D, 2 * MOE_INTER], pl.INT8, pl.NZ] = shared_w13[layer]
            ffn_shared_w1_scale: pl.Tensor[[1, MOE_INTER], pl.FP32, pl.ND] = pl.slice(shared_w1_scale, [1, MOE_INTER], [layer * (1), 0])
            ffn_shared_w2: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ] = shared_w2[layer]
            ffn_shared_w2_scale: pl.Tensor[[1, D], pl.FP32, pl.ND] = pl.slice(shared_w2_scale, [1, D], [layer * (1), 0])
            ffn_shared_w3_scale: pl.Tensor[[1, MOE_INTER], pl.FP32, pl.ND] = pl.slice(shared_w3_scale, [1, MOE_INTER], [layer * (1), 0])
            ffn_reuse_deps = pl.array.create(1, pl.TASK_ID)
            if use_overlap:
                if idle_rank and layer == 20:
                    ffn_reuse_deps[0] = idle_reuse[0]
                elif layer > 20:
                    ffn_reuse_deps[0] = prior_round[0]
            route_payload = pl.create_tensor([MOE_TOKENS, D], dtype=pl.INT8)
            route_scales = pl.create_tensor([1, MOE_TOKENS], dtype=pl.FP32)
            _, round_counts = decode_moe_sublayer(
                attention_hidden, attention_pre_mix, ffn_hc_fn, ffn_hc_scale, ffn_hc_base,
                layer_ffn_norm, ffn_gate_weight, ffn_correction_bias,
                ffn_routed_w1, ffn_routed_w1_scale, ffn_routed_w2, ffn_routed_w2_scale,
                ffn_routed_w3, ffn_routed_w3_scale,
                ffn_shared_w13, ffn_shared_w1_scale, ffn_shared_w2, ffn_shared_w2_scale,
                ffn_shared_w3_scale,
                recv_meta, recv_x, recv_weights, arrived, data_arrived,
                routed_output, combine_arrived, ffn_input, ffn_owned, pre_mix, ffn_post, ffn_residual,
                local_gate_inputs, local_gate_indices, local_gate_weights,
                local_moe_tokens, rank, rank % TP_SIZE, layer + 1, ffn_reuse_deps, prior_round, False, False, MOE_TOKENS,
                route_payload, route_scales, source_mask, route_signals,
                use_overlap and not idle_rank and layer + 1 < 40, all_two_rows,
                local_experts=N_LOCAL_EXPERTS, top_k=TOPK, logical_experts=N_EXPERTS, meta_cols=META_SLOTS,
                enable_eplb=EPLB_ENABLED, eplb_mapping=eplb_mapping, eplb_replicas=eplb_replicas,
                eplb_load=eplb_load, eplb_control=eplb_control,
                eplb_layer=layer, eplb_wave=pl.cast(0, pl.INT32),
            )
            if not idle_rank:
                prefill_ffn_restore(
                    attention_hidden, ffn_owned, ffn_post, ffn_residual,
                    ffn_window, ffn_arrived, x_mixed, x_hc,
                    rank // TP_SIZE * TP_SIZE, rank % TP_SIZE, local_moe_tokens, layer + 1,
                    prefill=False, local_b4=route_signals,
                )
    if use_overlap and idle_rank:
        with pl.at(
            level=pl.Level.CORE_GROUP, name_hint="idle_decoder_anchor",
            deps=[prior_round[0]], allow_early_resolve=False,
        ):
            anchor = pl.read(x_hc, [0, 0, 0])
            pl.write(x_hc, [0, 0, 0], anchor)
    clear_moe_signals(x_hc, arrived, data_arrived, combine_arrived, (0, 0, 0), route_signals)
    return x_hc


@pl.jit(auto_scope=False)
def l2_decode_fwd(
    engram_lookup: pl.Tensor[[2, LOCAL_T_DYN, ENGRAM_K], pl.BF16],
    engram_wkv: pl.Tensor[[2, ENGRAM_K, KV_OUT], pl.BF16, pl.NZ],
    engram_weight: pl.Tensor[[2, HC_MULT, D], pl.FP32],
    engram_rotation: pl.Tensor[[D // 32, 32, 32], pl.FP32],
    hc_attn_fn: pl.Tensor[[N_LAYERS * MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[N_LAYERS * 3], pl.FP32],
    hc_attn_base: pl.Tensor[[N_LAYERS * MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[N_LAYERS * D], pl.BF16],
    wq_a: pl.Tensor[[N_LAYERS, D, Q_LORA], QA_KV_DTYPE, pl.NZ],
    q_norm_weight: pl.Tensor[[N_LAYERS * Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[N_LAYERS, Q_LORA, LOCAL_H * HEAD_DIM], pl.INT8, pl.NZ],
    wkv: pl.Tensor[[N_LAYERS, D, HEAD_DIM], QA_KV_DTYPE, pl.NZ],
    kv_norm_weight: pl.Tensor[[N_LAYERS * HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[N_LAYERS * LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[N_LAYERS * LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], pl.BF16, pl.NZ],
    wo_b: pl.Tensor[[N_LAYERS, LOCAL_O_WIDTH, D], pl.BF16, pl.NZ],
    swa_wo_a: pl.Tensor[[SWA_LAYER_COUNT * LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], pl.BF16],
    swa_wo_b: pl.Tensor[[SWA_LAYER_COUNT, LOCAL_O_WIDTH, D], pl.BF16],
    freqs_cos: pl.Tensor[[2, ROPE_ROWS_DYN, ROPE_DIM // 2], pl.FP32],
    freqs_sin: pl.Tensor[[2, ROPE_ROWS_DYN, ROPE_DIM // 2], pl.FP32],
    window_slots: pl.Tensor[[T_DYN], pl.INT64],
    window_indices: pl.Tensor[[T_DYN, BLOCK_SIZE], pl.INT32],
    token_to_req_indices: pl.Tensor[[T_DYN], pl.INT32],
    position_ids: pl.Tensor[[T_DYN], pl.INT32],
    c2a_index_block_table: pl.Tensor[[B_DYN, FWD_C2A_TABLE_DYN], pl.INT32],
    c1a_index_block_table: pl.Tensor[[B_DYN, FWD_C1A_TABLE_DYN], pl.INT32],
    c2a_compressor_wkv: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.ND],
    c2a_compressor_wgate: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.ND],
    c1a_compressor_wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.ND],
    query_start_loc: pl.Tensor[[Q_START_DYN], pl.INT32],
    state_block_table: pl.Tensor[[B_DYN, 1], pl.INT32],
    compressor_norm_weight: pl.Tensor[[KV_SOURCE_COUNT * HEAD_DIM], pl.BF16],
    c2a_compressed_slots: pl.Tensor[[T_DYN], pl.INT64],
    c1a_compressed_slots: pl.Tensor[[T_DYN], pl.INT64],
    index_wk: pl.Tensor[[INDEX_SOURCE_COUNT, HEAD_DIM, INDEX_DIM], pl.BF16, pl.ND],
    index_norm_weight: pl.Tensor[[INDEX_SOURCE_COUNT * INDEX_DIM], pl.BF16],
    index_wq_b: pl.Tensor[[INDEX_SOURCE_COUNT, Q_LORA, INDEX_H * INDEX_DIM], pl.INT8],
    index_weights_proj: pl.Tensor[[INDEX_SOURCE_COUNT, D, INDEX_H], pl.BF16, pl.ND],
    hc_ffn_fn: pl.Tensor[[N_LAYERS * MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[N_LAYERS * 3], pl.FP32],
    hc_ffn_base: pl.Tensor[[N_LAYERS * MIX_HC], pl.FP32],
    ffn_norm_weight: pl.Tensor[[N_LAYERS * D], pl.BF16],
    gate_weight: pl.Tensor[[N_LAYERS * N_EXPERTS, D], pl.FP32],
    correction_bias: pl.Tensor[[N_LAYERS * N_EXPERTS], pl.FP32],
    routed_w1: pl.Tensor[[N_LAYERS * N_LOCAL_EXPERTS, ROUTED_UP_K, ROUTED_UP_N], pl.INT8, ROUTED_LAYOUT],
    routed_w2: pl.Tensor[[N_LAYERS * N_LOCAL_EXPERTS, ROUTED_DOWN_K, ROUTED_DOWN_N], pl.INT8, ROUTED_LAYOUT],
    routed_w3: pl.Tensor[[N_LAYERS * N_LOCAL_EXPERTS, ROUTED_UP_K, ROUTED_UP_N], pl.INT8, ROUTED_LAYOUT],

    shared_w13: pl.Tensor[[N_LAYERS, D, 2 * MOE_INTER], pl.INT8, pl.NZ],
    shared_w2: pl.Tensor[[N_LAYERS, MOE_INTER, D], pl.INT8, pl.NZ],
    recv_meta: pld.DistributedTensor[[META_ROWS, META_COLS], pl.INT32],
    recv_x: pld.DistributedTensor[[ROUTED_RECV_ROWS, D], pl.INT8],
    recv_weights: pld.DistributedTensor[[ROUTED_RECV_ROWS, AUX_WIDTH], pl.FP32],
    arrived: pld.DistributedTensor[[EP_SIZE, SIGNAL_PAD], pl.INT32],
    data_arrived: pld.DistributedTensor[
        [EP_SIZE, N_LOCAL_EXPERTS, SIGNAL_PAD], pl.INT32
    ],
    routed_output: pld.DistributedTensor[[ROUTE_T_DYN, D], pl.BF16],
    combine_arrived: pld.DistributedTensor[
        [EP_SIZE, N_LOCAL_EXPERTS, SIGNAL_PAD], pl.INT32
    ],
    moe_num_tokens: pl.Tensor[[EP_SIZE], pl.INT32],
    attention_num_tokens: pl.Tensor[[EP_SIZE], pl.INT32],
    rank: pl.Scalar[pl.INT32],
    wq_a_scale: pl.Tensor[[N_LAYERS * (1), Q_LORA], pl.FP32],
    wq_b_scale: pl.Tensor[[N_LAYERS * (1), LOCAL_H * HEAD_DIM], pl.FP32],
    wkv_scale: pl.Tensor[[N_LAYERS * (1), HEAD_DIM], pl.FP32],
    index_wq_b_scale: pl.Tensor[[INDEX_SOURCE_COUNT * (1), INDEX_H * INDEX_DIM], pl.FP32],
    routed_w1_scale: pl.Tensor[[N_LAYERS * (N_LOCAL_EXPERTS * (1)), MOE_INTER], pl.FP32],
    routed_w2_scale: pl.Tensor[[N_LAYERS * (N_LOCAL_EXPERTS * (1)), D], pl.FP32],
    routed_w3_scale: pl.Tensor[[N_LAYERS * (N_LOCAL_EXPERTS * (1)), MOE_INTER], pl.FP32],
    shared_w1_scale: pl.Tensor[[N_LAYERS * (1), MOE_INTER], pl.FP32],
    shared_w2_scale: pl.Tensor[[N_LAYERS * (1), D], pl.FP32],
    shared_w3_scale: pl.Tensor[[N_LAYERS * (1), MOE_INTER], pl.FP32],
    final_norm_weight: pl.Tensor[[D], pl.BF16],
    lm_head_weight: pl.Tensor[[VOCAB_PER_TP, D], pl.BF16],
    logit_row_indices: pl.Tensor[[MAX_LOGIT_ROWS], pl.INT32],
    sampling_temperatures: pl.Tensor[[MAX_LOGIT_ROWS], pl.FP32],
    sampling_top_ks: pl.Tensor[[MAX_LOGIT_ROWS], pl.INT32],
    sampling_top_ps: pl.Tensor[[MAX_LOGIT_ROWS], pl.FP32],
    sampling_seeds: pl.Tensor[[MAX_LOGIT_ROWS], pl.INT64],
    sampling_positions: pl.Tensor[[MAX_LOGIT_ROWS], pl.INT32],
    hidden_window: pld.DistributedTensor[[GROUP_LOGIT_ROWS, D], pl.BF16],
    hidden_done: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    logits_window: pld.DistributedTensor[[MAX_LOGIT_ROWS, VOCAB], pl.FP32],
    logits_done: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    output_window: pld.DistributedTensor[[DECODE_CAPACITY, ATTN_PARTIAL_WIDTH], pl.BF16],
    output_arrived: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    ffn_window: pld.DistributedTensor[[DECODE_CAPACITY, D], pl.BF16],
    ffn_arrived: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    tap_row_indices: pl.Tensor[[TAP_ROWS_DYN], pl.INT32],
    eplb_mapping: pl.Tensor[[EPLB_BANK_ROWS, N_RANKS], pl.INT32],
    eplb_replicas: pl.Tensor[[EPLB_BANK_ROWS], pl.INT32],
    eplb_control: pl.Tensor[[2], pl.INT32],
    x_hc: pl.InOut[pl.Tensor[[LOCAL_T_DYN, HC_MULT, D], pl.FP32]],
    pre_mix: pl.InOut[pl.Tensor[[LOCAL_T_DYN, HC_MULT], pl.FP32]],
    window_cache_pool: pl.InOut[pl.Tensor[[FWD_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.UINT8]],
    window_cache_scale_pool: pl.InOut[
        pl.Tensor[[FWD_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, HEAD_DIM // WINDOW_CACHE_GROUP], pl.BF16]
    ],
    compressed_cache_pool: pl.InOut[pl.Tensor[[FWD_CMP_BLOCKS_DYN, BLOCK_SIZE, 1, HEAD_DIM // 2], pl.UINT8]],
    compressed_cache_scale_pool: pl.InOut[
        pl.Tensor[[FWD_CMP_BLOCKS_DYN, BLOCK_SIZE, 1, HEAD_DIM // COMPRESSED_CACHE_GROUP], pl.BF16]
    ],
    index_cache_pool: pl.InOut[pl.Tensor[[FWD_INDEX_BLOCKS_DYN, BLOCK_SIZE, 1, INDEX_DIM // 2], pl.UINT8]],
    index_cache_scale_pool: pl.InOut[
        pl.Tensor[[FWD_INDEX_BLOCKS_DYN, BLOCK_SIZE, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.UINT8]
    ],
    state_cache_pool: pl.InOut[pl.Tensor[[FWD_STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32]],
    target_hidden: pl.InOut[pl.Tensor[[TAP_ROWS_DYN, TAP_WIDTH], pl.BF16]],
    eplb_load: pl.InOut[pl.Tensor[[EPLB_LAYERS, META_SLOTS], pl.INT32]],
    logits: pl.Out[pl.Tensor[[MAX_LOGIT_ROWS, VOCAB], pl.FP32]],
    sampled_ids: pl.Out[pl.Tensor[[MAX_LOGIT_ROWS, SAMPLED_IDS_PAD], pl.INT32]],
):
    compressed_token_rope_cos = pl.create_tensor([DECODE_CAPACITY, ROPE_DIM // 2], dtype=pl.FP32)
    compressed_token_rope_sin = pl.create_tensor([DECODE_CAPACITY, ROPE_DIM // 2], dtype=pl.FP32)
    engram_released = pl.array.create(1, pl.TASK_ID)
    encoder_hidden, encoder_pre_mix, token_cos, token_sin = decode_encoder(
        engram_released,
                                                                engram_lookup, engram_wkv, engram_weight, engram_rotation, x_hc, pre_mix, hc_attn_fn, hc_attn_scale, hc_attn_base, attn_norm_weight, wq_a, q_norm_weight, wq_b, wkv, kv_norm_weight, attn_sink, wo_a, wo_b, swa_wo_a, swa_wo_b, freqs_cos, freqs_sin, compressed_token_rope_cos, compressed_token_rope_sin, window_slots, window_indices, window_cache_pool, window_cache_scale_pool, compressed_cache_pool, compressed_cache_scale_pool, token_to_req_indices, position_ids, index_cache_pool, index_cache_scale_pool, c2a_index_block_table, c2a_compressor_wkv, c2a_compressor_wgate, c1a_compressor_wkv, query_start_loc, state_block_table, state_cache_pool, compressor_norm_weight, c2a_compressed_slots, index_wk, index_norm_weight, index_wq_b, index_weights_proj, hc_ffn_fn, hc_ffn_scale, hc_ffn_base, ffn_norm_weight, gate_weight, correction_bias, routed_w1, routed_w2, routed_w3,  shared_w13, shared_w2, recv_meta, recv_x, recv_weights, arrived, data_arrived, routed_output, combine_arrived, moe_num_tokens, attention_num_tokens, rank, wq_a_scale, wq_b_scale, wkv_scale, index_wq_b_scale, routed_w1_scale, routed_w2_scale, routed_w3_scale, shared_w1_scale, shared_w2_scale, shared_w3_scale, output_window, output_arrived, ffn_window, ffn_arrived,
                                                                eplb_mapping, eplb_replicas, eplb_load, eplb_control,
                                                            )
    result = decode_decoder(
                 encoder_hidden, encoder_pre_mix, hc_attn_fn, hc_attn_scale, hc_attn_base, attn_norm_weight, wq_a, q_norm_weight, wq_b, wkv, kv_norm_weight, attn_sink, wo_a, wo_b, token_cos, token_sin, window_slots, window_indices, window_cache_pool, window_cache_scale_pool, compressed_cache_pool, compressed_cache_scale_pool, token_to_req_indices, position_ids, index_cache_pool, index_cache_scale_pool, c1a_index_block_table, c2a_compressor_wkv, c2a_compressor_wgate, c1a_compressor_wkv, query_start_loc, state_block_table, state_cache_pool, compressor_norm_weight, c1a_compressed_slots, index_wk, index_norm_weight, index_wq_b, index_weights_proj, hc_ffn_fn, hc_ffn_scale, hc_ffn_base, ffn_norm_weight, gate_weight, correction_bias, routed_w1, routed_w2, routed_w3,  shared_w13, shared_w2, recv_meta, recv_x, recv_weights, arrived, data_arrived, routed_output, combine_arrived, moe_num_tokens, attention_num_tokens, rank, wq_a_scale, wq_b_scale, wkv_scale, index_wq_b_scale, routed_w1_scale, routed_w2_scale, routed_w3_scale, shared_w1_scale, shared_w2_scale, shared_w3_scale, output_window, output_arrived, ffn_window, ffn_arrived,
                 tap_row_indices, target_hidden,
                 eplb_mapping, eplb_replicas, eplb_load, eplb_control,
             )
    retire_prefill_signals(result, output_arrived, rank // TP_SIZE * TP_SIZE, rank % TP_SIZE)
    retire_prefill_signals(result, ffn_arrived, rank // TP_SIZE * TP_SIZE, rank % TP_SIZE)
    if TP_SIZE == 1:
        handled = _try_single_row_output_with_sampling(
            result, encoder_pre_mix, final_norm_weight, lm_head_weight,
            logit_row_indices,
            sampling_temperatures, sampling_top_ks, sampling_top_ps, sampling_seeds, sampling_positions,
            logits, sampled_ids, rank, moe_num_tokens,
        )
        if not handled:
            final_output_with_sampling(
                result, encoder_pre_mix, final_norm_weight, lm_head_weight,
                logit_row_indices,
                sampling_temperatures, sampling_top_ks, sampling_top_ps, sampling_seeds, sampling_positions,
                logits, sampled_ids,
                hidden_window, hidden_done, logits_window, logits_done, rank, pl.cast(0, pl.INT32), 1, 1,
            )
    else:
        final_output_with_sampling(
            result, encoder_pre_mix, final_norm_weight, lm_head_weight,
            logit_row_indices,
            sampling_temperatures, sampling_top_ks, sampling_top_ps, sampling_seeds, sampling_positions,
            logits, sampled_ids,
            hidden_window, hidden_done, logits_window, logits_done,
            rank // TP_SIZE * TP_SIZE, rank % TP_SIZE, 1, 1,
        )
@pl.jit.host
def l3_decode_fwd(
    engram_lookup: pl.Tensor[[EP_SIZE, 2, LOCAL_T_DYN, ENGRAM_K], pl.BF16],
    engram_wkv: pl.Tensor[[EP_SIZE, 2, ENGRAM_K, KV_OUT], pl.BF16, pl.NZ],
    engram_weight: pl.Tensor[[EP_SIZE, 2, HC_MULT, D], pl.FP32],
    engram_rotation: pl.Tensor[[EP_SIZE, D // 32, 32, 32], pl.FP32],
    hc_attn_fn: pl.Tensor[[EP_SIZE, N_LAYERS * MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[EP_SIZE, N_LAYERS * 3], pl.FP32],
    hc_attn_base: pl.Tensor[[EP_SIZE, N_LAYERS * MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[EP_SIZE, N_LAYERS * D], pl.BF16],
    wq_a: pl.Tensor[[EP_SIZE, N_LAYERS, D, Q_LORA], QA_KV_DTYPE, pl.NZ],
    wq_a_scale: pl.Tensor[[EP_SIZE, N_LAYERS * (1), Q_LORA], pl.FP32],
    q_norm_weight: pl.Tensor[[EP_SIZE, N_LAYERS * Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[EP_SIZE, N_LAYERS, Q_LORA, LOCAL_H * HEAD_DIM], pl.INT8, pl.NZ],
    wq_b_scale: pl.Tensor[[EP_SIZE, N_LAYERS * (1), LOCAL_H * HEAD_DIM], pl.FP32],
    wkv: pl.Tensor[[EP_SIZE, N_LAYERS, D, HEAD_DIM], QA_KV_DTYPE, pl.NZ],
    wkv_scale: pl.Tensor[[EP_SIZE, N_LAYERS * (1), HEAD_DIM], pl.FP32],
    kv_norm_weight: pl.Tensor[[EP_SIZE, N_LAYERS * HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[EP_SIZE, N_LAYERS * LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[EP_SIZE, N_LAYERS * LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], pl.BF16, pl.NZ],
    wo_b: pl.Tensor[[EP_SIZE, N_LAYERS, LOCAL_O_WIDTH, D], pl.BF16, pl.NZ],
    swa_wo_a: pl.Tensor[[EP_SIZE, SWA_LAYER_COUNT * LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], pl.BF16],
    swa_wo_b: pl.Tensor[[EP_SIZE, SWA_LAYER_COUNT, LOCAL_O_WIDTH, D], pl.BF16],
    freqs_cos: pl.Tensor[[EP_SIZE, 2, ROPE_ROWS_DYN, ROPE_DIM // 2], pl.FP32],
    freqs_sin: pl.Tensor[[EP_SIZE, 2, ROPE_ROWS_DYN, ROPE_DIM // 2], pl.FP32],
    window_slots: pl.Tensor[[EP_SIZE, T_DYN], pl.INT64],
    window_indices: pl.Tensor[[EP_SIZE, T_DYN, BLOCK_SIZE], pl.INT32],
    token_to_req_indices: pl.Tensor[[EP_SIZE, T_DYN], pl.INT32],
    position_ids: pl.Tensor[[EP_SIZE, T_DYN], pl.INT32],
    c2a_index_block_table: pl.Tensor[[EP_SIZE, B_DYN, FWD_C2A_TABLE_DYN], pl.INT32],
    c1a_index_block_table: pl.Tensor[[EP_SIZE, B_DYN, FWD_C1A_TABLE_DYN], pl.INT32],
    c2a_compressor_wkv: pl.Tensor[[EP_SIZE, C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16],
    c2a_compressor_wgate: pl.Tensor[[EP_SIZE, C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16],
    c1a_compressor_wkv: pl.Tensor[[EP_SIZE, D, HEAD_DIM], pl.BF16],
    query_start_loc: pl.Tensor[[EP_SIZE, Q_START_DYN], pl.INT32],
    state_block_table: pl.Tensor[[EP_SIZE, B_DYN, 1], pl.INT32],
    compressor_norm_weight: pl.Tensor[[EP_SIZE, KV_SOURCE_COUNT * HEAD_DIM], pl.BF16],
    c2a_compressed_slots: pl.Tensor[[EP_SIZE, T_DYN], pl.INT64],
    c1a_compressed_slots: pl.Tensor[[EP_SIZE, T_DYN], pl.INT64],
    index_wk: pl.Tensor[[EP_SIZE, INDEX_SOURCE_COUNT, HEAD_DIM, INDEX_DIM], pl.BF16],
    index_norm_weight: pl.Tensor[[EP_SIZE, INDEX_SOURCE_COUNT * INDEX_DIM], pl.BF16],
    index_wq_b: pl.Tensor[[EP_SIZE, INDEX_SOURCE_COUNT, Q_LORA, INDEX_H * INDEX_DIM], pl.INT8],
    index_wq_b_scale: pl.Tensor[
        [EP_SIZE, INDEX_SOURCE_COUNT * (1), INDEX_H * INDEX_DIM], pl.FP32
    ],
    index_weights_proj: pl.Tensor[[EP_SIZE, INDEX_SOURCE_COUNT, D, INDEX_H], pl.BF16],
    hc_ffn_fn: pl.Tensor[[EP_SIZE, N_LAYERS * MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[EP_SIZE, N_LAYERS * 3], pl.FP32],
    hc_ffn_base: pl.Tensor[[EP_SIZE, N_LAYERS * MIX_HC], pl.FP32],
    ffn_norm_weight: pl.Tensor[[EP_SIZE, N_LAYERS * D], pl.BF16],
    gate_weight: pl.Tensor[[EP_SIZE, N_LAYERS * N_EXPERTS, D], pl.FP32],
    correction_bias: pl.Tensor[[EP_SIZE, N_LAYERS * N_EXPERTS], pl.FP32],
    routed_w1: pl.Tensor[
        [EP_SIZE, N_LAYERS * N_LOCAL_EXPERTS, ROUTED_UP_K, ROUTED_UP_N], pl.INT8, ROUTED_LAYOUT
    ],
    routed_w1_scale: pl.Tensor[
        [EP_SIZE, N_LAYERS * (N_LOCAL_EXPERTS * (1)), MOE_INTER], pl.FP32
    ],
    routed_w2: pl.Tensor[
        [EP_SIZE, N_LAYERS * N_LOCAL_EXPERTS, ROUTED_DOWN_K, ROUTED_DOWN_N], pl.INT8, ROUTED_LAYOUT
    ],
    routed_w2_scale: pl.Tensor[
        [EP_SIZE, N_LAYERS * (N_LOCAL_EXPERTS * (1)), D], pl.FP32
    ],
    routed_w3: pl.Tensor[
        [EP_SIZE, N_LAYERS * N_LOCAL_EXPERTS, ROUTED_UP_K, ROUTED_UP_N], pl.INT8, ROUTED_LAYOUT
    ],
    routed_w3_scale: pl.Tensor[
        [EP_SIZE, N_LAYERS * (N_LOCAL_EXPERTS * (1)), MOE_INTER], pl.FP32
    ],

    shared_w13: pl.Tensor[[EP_SIZE, N_LAYERS, D, 2 * MOE_INTER], pl.INT8, pl.NZ],
    shared_w1_scale: pl.Tensor[[EP_SIZE, N_LAYERS * (1), MOE_INTER], pl.FP32],
    shared_w2: pl.Tensor[[EP_SIZE, N_LAYERS, MOE_INTER, D], pl.INT8, pl.NZ],
    shared_w2_scale: pl.Tensor[[EP_SIZE, N_LAYERS * (1), D], pl.FP32],
    shared_w3_scale: pl.Tensor[[EP_SIZE, N_LAYERS * (1), MOE_INTER], pl.FP32],
    moe_num_tokens: pl.Tensor[[EP_SIZE], pl.INT32],
    attention_num_tokens: pl.Tensor[[EP_SIZE], pl.INT32],
    final_norm_weight: pl.Tensor[[EP_SIZE, D], pl.BF16],
    lm_head_weight: pl.Tensor[[EP_SIZE, VOCAB_PER_TP, D], pl.BF16],
    logit_row_indices: pl.Tensor[[EP_SIZE, MAX_LOGIT_ROWS], pl.INT32],
    sampling_temperatures: pl.Tensor[[EP_SIZE, MAX_LOGIT_ROWS], pl.FP32],
    sampling_top_ks: pl.Tensor[[EP_SIZE, MAX_LOGIT_ROWS], pl.INT32],
    sampling_top_ps: pl.Tensor[[EP_SIZE, MAX_LOGIT_ROWS], pl.FP32],
    sampling_seeds: pl.Tensor[[EP_SIZE, MAX_LOGIT_ROWS], pl.INT64],
    sampling_positions: pl.Tensor[[EP_SIZE, MAX_LOGIT_ROWS], pl.INT32],
    tap_row_indices: pl.Tensor[[EP_SIZE, TAP_ROWS_DYN], pl.INT32],
    x_hc: pl.InOut[pl.Tensor[[EP_SIZE, LOCAL_T_DYN, HC_MULT, D], pl.FP32]],
    pre_mix: pl.InOut[pl.Tensor[[EP_SIZE, LOCAL_T_DYN, HC_MULT], pl.FP32]],
    window_cache_pool: pl.InOut[
        pl.Tensor[[EP_SIZE, FWD_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.UINT8]
    ],
    window_cache_scale_pool: pl.InOut[
        pl.Tensor[[EP_SIZE, FWD_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, HEAD_DIM // WINDOW_CACHE_GROUP], pl.BF16]
    ],
    compressed_cache_pool: pl.InOut[
        pl.Tensor[[EP_SIZE, FWD_CMP_BLOCKS_DYN, BLOCK_SIZE, 1, HEAD_DIM // 2], pl.UINT8]
    ],
    compressed_cache_scale_pool: pl.InOut[
        pl.Tensor[
            [EP_SIZE, FWD_CMP_BLOCKS_DYN, BLOCK_SIZE, 1, HEAD_DIM // COMPRESSED_CACHE_GROUP], pl.BF16
        ]
    ],
    index_cache_pool: pl.InOut[
        pl.Tensor[[EP_SIZE, FWD_INDEX_BLOCKS_DYN, BLOCK_SIZE, 1, INDEX_DIM // 2], pl.UINT8]
    ],
    index_cache_scale_pool: pl.InOut[
        pl.Tensor[[EP_SIZE, FWD_INDEX_BLOCKS_DYN, BLOCK_SIZE, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.UINT8]
    ],
    state_cache_pool: pl.InOut[
        pl.Tensor[[EP_SIZE, FWD_STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32]
    ],
    target_hidden: pl.InOut[pl.Tensor[[EP_SIZE, TAP_ROWS_DYN, TAP_WIDTH], pl.BF16]],
    logits: pl.Out[pl.Tensor[[EP_SIZE, MAX_LOGIT_ROWS, VOCAB], pl.FP32]],
    sampled_ids: pl.Out[pl.Tensor[[EP_SIZE, MAX_LOGIT_ROWS, SAMPLED_IDS_PAD], pl.INT32]],
    execute_layers: pl.constexpr = 1,
):
    """Run SWA with base RoPE and C2A/C1A with compressed-profile RoPE.

    freqs_cos/sin are resident full FP32 half-width tables with profile order
    base, compressed. Their row capacity is independent of T and must cover
    all active absolute positions. The encoder gathers token rows at p and
    C2A publication rows at p-1 for completed pairs, identity otherwise, once.
    C1A attention and publication reuse compressed token rows at p, including
    index keys. Shared row buffers remain live through decoder completion.

    The c2a_* and c1a_* metadata address separate compression families. At
    position p, their visible lengths include the current publication and
    equal (p+1)//2 and p+1. Incomplete C2A pairs use write slot -1.
    Page ids and slots are relative to each source's slice of the packed
    cache pools, with BLOCK_SIZE compressed rows per page. Sources within
    one family share a page mapping; the two families may use different
    page ids and table widths. Index and main KV caches share that mapping.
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

    attention_num_tokens is per rank; TP peers supply equal group counts.
    Fused Decode (config.configure(fused_moe=True)) runs EP16 TP1/2/4 with NZ
    routed weights and up to 64 owned rows per rank (including 0 on idle ranks).
    Idle ranks use zero counts, -1 publication slots and empty query ranges;
    they still participate in EP collectives. Each new token starts from its
    embedding and identity pre-mix. After layer 39, final HC collapse and
    RMSNorm feed the TP-sharded LM head and greedy sampler. logit_row_indices
    selects up to MAX_LOGIT_ROWS rank-local rows; -1 produces zero logits and
    sampled ID zero, which the caller ignores, including on idle ranks.
    x_hc/pre_mix retain the final layer state; logits and sampled_ids are outputs.

    Retain cache allocations and page ownership until runtime completion, then
    commit lengths before the next call. Completed forwards clear MoE signals;
    use persistent=True with reset_persistent_windows=False for serialized calls.
    Reset a reused request slot in all C2A sources after its users complete. Restore or reset mutated state before retrying failed
    calls. Engram consumes host lookup rows; vision and DSpark require no inputs here.
    """
    x_hc.bind_dynamic(1, LOCAL_T_DYN)
    pre_mix.bind_dynamic(1, LOCAL_T_DYN)
    window_cache_pool.bind_dynamic(1, FWD_ORI_BLOCKS_DYN)
    window_cache_scale_pool.bind_dynamic(1, FWD_ORI_BLOCKS_DYN)
    compressed_cache_pool.bind_dynamic(1, FWD_CMP_BLOCKS_DYN)
    compressed_cache_scale_pool.bind_dynamic(1, FWD_CMP_BLOCKS_DYN)
    index_cache_pool.bind_dynamic(1, FWD_INDEX_BLOCKS_DYN)
    index_cache_scale_pool.bind_dynamic(1, FWD_INDEX_BLOCKS_DYN)
    state_cache_pool.bind_dynamic(1, FWD_STATE_BLOCKS_DYN)
    c2a_compressed_slots.bind_dynamic(1, T_DYN)
    c1a_compressed_slots.bind_dynamic(1, T_DYN)
    c2a_index_block_table.bind_dynamic(1, B_DYN)
    c2a_index_block_table.bind_dynamic(2, FWD_C2A_TABLE_DYN)
    c1a_index_block_table.bind_dynamic(1, B_DYN)
    c1a_index_block_table.bind_dynamic(2, FWD_C1A_TABLE_DYN)
    position_ids.bind_dynamic(1, T_DYN)
    freqs_cos.bind_dynamic(2, ROPE_ROWS_DYN)
    freqs_sin.bind_dynamic(2, ROPE_ROWS_DYN)
    recv_meta_buffer = pld.alloc_window_buffer([META_ROWS, META_COLS], dtype=pl.INT32)
    recv_x_buffer = pld.alloc_window_buffer([ROUTED_RECV_ROWS, D], dtype=pl.INT8)
    recv_weights_buffer = pld.alloc_window_buffer([ROUTED_RECV_ROWS, AUX_WIDTH], dtype=pl.FP32)
    arrived_buffer = pld.alloc_window_buffer([EP_SIZE, SIGNAL_PAD], dtype=pl.INT32)
    data_arrived_buffer = pld.alloc_window_buffer(
        [EP_SIZE, N_LOCAL_EXPERTS, SIGNAL_PAD], dtype=pl.INT32
    )
    routed_output_buffer = pld.alloc_window_buffer([MOE_TOKENS * TOPK, D], dtype=pl.BF16)
    combine_arrived_buffer = pld.alloc_window_buffer(
        [EP_SIZE, N_LOCAL_EXPERTS, SIGNAL_PAD], dtype=pl.INT32
    )
    output_window_buffer = pld.alloc_window_buffer([DECODE_CAPACITY, ATTN_PARTIAL_WIDTH], dtype=pl.BF16)
    output_arrived_buffer = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    ffn_window_buffer = pld.alloc_window_buffer([DECODE_CAPACITY, D], dtype=pl.BF16)
    ffn_arrived_buffer = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    head_hidden_buffer = pld.alloc_window_buffer([GROUP_LOGIT_ROWS, D], dtype=pl.BF16)
    head_hidden_done_buffer = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    head_logits_buffer = pld.alloc_window_buffer([MAX_LOGIT_ROWS, VOCAB], dtype=pl.FP32)
    head_logits_done_buffer = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    eplb_mapping_ph = pl.create_tensor([EPLB_BANK_ROWS, N_RANKS], dtype=pl.INT32)
    eplb_replicas_ph = pl.create_tensor([EPLB_BANK_ROWS], dtype=pl.INT32)
    eplb_load_ph = pl.create_tensor([EP_SIZE, EPLB_LAYERS, META_SLOTS], dtype=pl.INT32)
    eplb_control_ph = pl.create_tensor([2], dtype=pl.INT32)
    for rank in pl.range(pld.world_size()):
        recv_meta = pld.window(recv_meta_buffer, [META_ROWS, META_COLS], dtype=pl.INT32)
        recv_x = pld.window(recv_x_buffer, [ROUTED_RECV_ROWS, D], dtype=pl.INT8)
        recv_weights = pld.window(recv_weights_buffer, [ROUTED_RECV_ROWS, AUX_WIDTH], dtype=pl.FP32)
        arrived = pld.window(arrived_buffer, [EP_SIZE, SIGNAL_PAD], dtype=pl.INT32)
        data_arrived = pld.window(
            data_arrived_buffer,
            [EP_SIZE, N_LOCAL_EXPERTS, SIGNAL_PAD],
            dtype=pl.INT32,
        )
        routed_output = pld.window(routed_output_buffer, [MOE_TOKENS * TOPK, D], dtype=pl.BF16)
        combine_arrived = pld.window(
            combine_arrived_buffer,
            [EP_SIZE, N_LOCAL_EXPERTS, SIGNAL_PAD],
            dtype=pl.INT32,
        )
        output_window = pld.window(output_window_buffer, [DECODE_CAPACITY, ATTN_PARTIAL_WIDTH], dtype=pl.BF16)
        output_arrived = pld.window(output_arrived_buffer, [TP_SIZE, 1], dtype=pl.INT32)
        ffn_window = pld.window(ffn_window_buffer, [DECODE_CAPACITY, D], dtype=pl.BF16)
        ffn_arrived = pld.window(ffn_arrived_buffer, [TP_SIZE, 1], dtype=pl.INT32)
        head_hidden = pld.window(head_hidden_buffer, [GROUP_LOGIT_ROWS, D], dtype=pl.BF16)
        head_hidden_done = pld.window(head_hidden_done_buffer, [TP_SIZE, 1], dtype=pl.INT32)
        head_logits = pld.window(head_logits_buffer, [MAX_LOGIT_ROWS, VOCAB], dtype=pl.FP32)
        head_logits_done = pld.window(head_logits_done_buffer, [TP_SIZE, 1], dtype=pl.INT32)
        if execute_layers != 0:
            l2_decode_fwd(
                engram_lookup[rank], engram_wkv[rank], engram_weight[rank], engram_rotation[rank],
                hc_attn_fn[rank], hc_attn_scale[rank], hc_attn_base[rank], attn_norm_weight[rank],
                wq_a[rank], q_norm_weight[rank], wq_b[rank], wkv[rank], kv_norm_weight[rank], attn_sink[rank],
                wo_a[rank], wo_b[rank], swa_wo_a[rank], swa_wo_b[rank],
                freqs_cos[rank], freqs_sin[rank],
                window_slots[rank], window_indices[rank],
                token_to_req_indices[rank], position_ids[rank],
                c2a_index_block_table[rank], c1a_index_block_table[rank],
                c2a_compressor_wkv[rank], c2a_compressor_wgate[rank], c1a_compressor_wkv[rank],
                query_start_loc[rank], state_block_table[rank],
                compressor_norm_weight[rank], c2a_compressed_slots[rank], c1a_compressed_slots[rank],
                index_wk[rank], index_norm_weight[rank], index_wq_b[rank], index_weights_proj[rank],
                hc_ffn_fn[rank], hc_ffn_scale[rank], hc_ffn_base[rank],
                ffn_norm_weight[rank], gate_weight[rank], correction_bias[rank],
                routed_w1[rank], routed_w2[rank], routed_w3[rank],
                shared_w13[rank], shared_w2[rank],
                recv_meta, recv_x, recv_weights, arrived, data_arrived, routed_output, combine_arrived,
                moe_num_tokens, attention_num_tokens, rank,
                wq_a_scale[rank], wq_b_scale[rank], wkv_scale[rank], index_wq_b_scale[rank],
                routed_w1_scale[rank], routed_w2_scale[rank], routed_w3_scale[rank],
                shared_w1_scale[rank], shared_w2_scale[rank], shared_w3_scale[rank],
                final_norm_weight[rank], lm_head_weight[rank], logit_row_indices[rank],
                sampling_temperatures[rank], sampling_top_ks[rank], sampling_top_ps[rank],
                sampling_seeds[rank], sampling_positions[rank],
                head_hidden, head_hidden_done, head_logits, head_logits_done,
                output_window, output_arrived,
                ffn_window, ffn_arrived,
                tap_row_indices[rank],
                eplb_mapping_ph, eplb_replicas_ph, eplb_control_ph,
                x_hc[rank], pre_mix[rank],
                window_cache_pool[rank], window_cache_scale_pool[rank],
                compressed_cache_pool[rank], compressed_cache_scale_pool[rank],
                index_cache_pool[rank], index_cache_scale_pool[rank], state_cache_pool[rank],
                target_hidden[rank], eplb_load_ph[rank], logits[rank], sampled_ids[rank],
                device=rank,
            )


@pl.jit.host
def l3_decode_fwd_eplb(
    engram_lookup: pl.Tensor[[EP_SIZE, 2, LOCAL_T_DYN, ENGRAM_K], pl.BF16],
    engram_wkv: pl.Tensor[[EP_SIZE, 2, ENGRAM_K, KV_OUT], pl.BF16, pl.NZ],
    engram_weight: pl.Tensor[[EP_SIZE, 2, HC_MULT, D], pl.FP32],
    engram_rotation: pl.Tensor[[EP_SIZE, D // 32, 32, 32], pl.FP32],
    hc_attn_fn: pl.Tensor[[EP_SIZE, N_LAYERS * MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[EP_SIZE, N_LAYERS * 3], pl.FP32],
    hc_attn_base: pl.Tensor[[EP_SIZE, N_LAYERS * MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[EP_SIZE, N_LAYERS * D], pl.BF16],
    wq_a: pl.Tensor[[EP_SIZE, N_LAYERS, D, Q_LORA], QA_KV_DTYPE, pl.NZ],
    wq_a_scale: pl.Tensor[[EP_SIZE, N_LAYERS * (1), Q_LORA], pl.FP32],
    q_norm_weight: pl.Tensor[[EP_SIZE, N_LAYERS * Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[EP_SIZE, N_LAYERS, Q_LORA, LOCAL_H * HEAD_DIM], pl.INT8, pl.NZ],
    wq_b_scale: pl.Tensor[[EP_SIZE, N_LAYERS * (1), LOCAL_H * HEAD_DIM], pl.FP32],
    wkv: pl.Tensor[[EP_SIZE, N_LAYERS, D, HEAD_DIM], QA_KV_DTYPE, pl.NZ],
    wkv_scale: pl.Tensor[[EP_SIZE, N_LAYERS * (1), HEAD_DIM], pl.FP32],
    kv_norm_weight: pl.Tensor[[EP_SIZE, N_LAYERS * HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[EP_SIZE, N_LAYERS * LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[EP_SIZE, N_LAYERS * LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], pl.BF16, pl.NZ],
    wo_b: pl.Tensor[[EP_SIZE, N_LAYERS, LOCAL_O_WIDTH, D], pl.BF16, pl.NZ],
    swa_wo_a: pl.Tensor[[EP_SIZE, SWA_LAYER_COUNT * LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], pl.BF16],
    swa_wo_b: pl.Tensor[[EP_SIZE, SWA_LAYER_COUNT, LOCAL_O_WIDTH, D], pl.BF16],
    freqs_cos: pl.Tensor[[EP_SIZE, 2, ROPE_ROWS_DYN, ROPE_DIM // 2], pl.FP32],
    freqs_sin: pl.Tensor[[EP_SIZE, 2, ROPE_ROWS_DYN, ROPE_DIM // 2], pl.FP32],
    window_slots: pl.Tensor[[EP_SIZE, T_DYN], pl.INT64],
    window_indices: pl.Tensor[[EP_SIZE, T_DYN, BLOCK_SIZE], pl.INT32],
    token_to_req_indices: pl.Tensor[[EP_SIZE, T_DYN], pl.INT32],
    position_ids: pl.Tensor[[EP_SIZE, T_DYN], pl.INT32],
    c2a_index_block_table: pl.Tensor[[EP_SIZE, B_DYN, FWD_C2A_TABLE_DYN], pl.INT32],
    c1a_index_block_table: pl.Tensor[[EP_SIZE, B_DYN, FWD_C1A_TABLE_DYN], pl.INT32],
    c2a_compressor_wkv: pl.Tensor[[EP_SIZE, C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16],
    c2a_compressor_wgate: pl.Tensor[[EP_SIZE, C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16],
    c1a_compressor_wkv: pl.Tensor[[EP_SIZE, D, HEAD_DIM], pl.BF16],
    query_start_loc: pl.Tensor[[EP_SIZE, Q_START_DYN], pl.INT32],
    state_block_table: pl.Tensor[[EP_SIZE, B_DYN, 1], pl.INT32],
    compressor_norm_weight: pl.Tensor[[EP_SIZE, KV_SOURCE_COUNT * HEAD_DIM], pl.BF16],
    c2a_compressed_slots: pl.Tensor[[EP_SIZE, T_DYN], pl.INT64],
    c1a_compressed_slots: pl.Tensor[[EP_SIZE, T_DYN], pl.INT64],
    index_wk: pl.Tensor[[EP_SIZE, INDEX_SOURCE_COUNT, HEAD_DIM, INDEX_DIM], pl.BF16],
    index_norm_weight: pl.Tensor[[EP_SIZE, INDEX_SOURCE_COUNT * INDEX_DIM], pl.BF16],
    index_wq_b: pl.Tensor[[EP_SIZE, INDEX_SOURCE_COUNT, Q_LORA, INDEX_H * INDEX_DIM], pl.INT8],
    index_wq_b_scale: pl.Tensor[
        [EP_SIZE, INDEX_SOURCE_COUNT * (1), INDEX_H * INDEX_DIM], pl.FP32
    ],
    index_weights_proj: pl.Tensor[[EP_SIZE, INDEX_SOURCE_COUNT, D, INDEX_H], pl.BF16],
    hc_ffn_fn: pl.Tensor[[EP_SIZE, N_LAYERS * MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[EP_SIZE, N_LAYERS * 3], pl.FP32],
    hc_ffn_base: pl.Tensor[[EP_SIZE, N_LAYERS * MIX_HC], pl.FP32],
    ffn_norm_weight: pl.Tensor[[EP_SIZE, N_LAYERS * D], pl.BF16],
    gate_weight: pl.Tensor[[EP_SIZE, N_LAYERS * N_EXPERTS, D], pl.FP32],
    correction_bias: pl.Tensor[[EP_SIZE, N_LAYERS * N_EXPERTS], pl.FP32],
    routed_w1: pl.Tensor[
        [EP_SIZE, N_LAYERS * N_LOCAL_EXPERTS, ROUTED_UP_K, ROUTED_UP_N], pl.INT8, ROUTED_LAYOUT
    ],
    routed_w1_scale: pl.Tensor[
        [EP_SIZE, N_LAYERS * (N_LOCAL_EXPERTS * (1)), MOE_INTER], pl.FP32
    ],
    routed_w2: pl.Tensor[
        [EP_SIZE, N_LAYERS * N_LOCAL_EXPERTS, ROUTED_DOWN_K, ROUTED_DOWN_N], pl.INT8, ROUTED_LAYOUT
    ],
    routed_w2_scale: pl.Tensor[
        [EP_SIZE, N_LAYERS * (N_LOCAL_EXPERTS * (1)), D], pl.FP32
    ],
    routed_w3: pl.Tensor[
        [EP_SIZE, N_LAYERS * N_LOCAL_EXPERTS, ROUTED_UP_K, ROUTED_UP_N], pl.INT8, ROUTED_LAYOUT
    ],
    routed_w3_scale: pl.Tensor[
        [EP_SIZE, N_LAYERS * (N_LOCAL_EXPERTS * (1)), MOE_INTER], pl.FP32
    ],
    shared_w13: pl.Tensor[[EP_SIZE, N_LAYERS, D, 2 * MOE_INTER], pl.INT8, pl.NZ],
    shared_w1_scale: pl.Tensor[[EP_SIZE, N_LAYERS * (1), MOE_INTER], pl.FP32],
    shared_w2: pl.Tensor[[EP_SIZE, N_LAYERS, MOE_INTER, D], pl.INT8, pl.NZ],
    shared_w2_scale: pl.Tensor[[EP_SIZE, N_LAYERS * (1), D], pl.FP32],
    shared_w3_scale: pl.Tensor[[EP_SIZE, N_LAYERS * (1), MOE_INTER], pl.FP32],
    moe_num_tokens: pl.Tensor[[EP_SIZE], pl.INT32],
    attention_num_tokens: pl.Tensor[[EP_SIZE], pl.INT32],
    final_norm_weight: pl.Tensor[[EP_SIZE, D], pl.BF16],
    lm_head_weight: pl.Tensor[[EP_SIZE, VOCAB_PER_TP, D], pl.BF16],
    logit_row_indices: pl.Tensor[[EP_SIZE, MAX_LOGIT_ROWS], pl.INT32],
    sampling_temperatures: pl.Tensor[[EP_SIZE, MAX_LOGIT_ROWS], pl.FP32],
    sampling_top_ks: pl.Tensor[[EP_SIZE, MAX_LOGIT_ROWS], pl.INT32],
    sampling_top_ps: pl.Tensor[[EP_SIZE, MAX_LOGIT_ROWS], pl.FP32],
    sampling_seeds: pl.Tensor[[EP_SIZE, MAX_LOGIT_ROWS], pl.INT64],
    sampling_positions: pl.Tensor[[EP_SIZE, MAX_LOGIT_ROWS], pl.INT32],
    tap_row_indices: pl.Tensor[[EP_SIZE, TAP_ROWS_DYN], pl.INT32],
    eplb_mapping: pl.Tensor[[EP_SIZE, EPLB_BANK_ROWS, N_RANKS], pl.INT32],
    eplb_replicas: pl.Tensor[[EP_SIZE, EPLB_BANK_ROWS], pl.INT32],
    eplb_control: pl.Tensor[[EP_SIZE, 2], pl.INT32],
    x_hc: pl.InOut[pl.Tensor[[EP_SIZE, LOCAL_T_DYN, HC_MULT, D], pl.FP32]],
    pre_mix: pl.InOut[pl.Tensor[[EP_SIZE, LOCAL_T_DYN, HC_MULT], pl.FP32]],
    window_cache_pool: pl.InOut[
        pl.Tensor[[EP_SIZE, FWD_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.UINT8]
    ],
    window_cache_scale_pool: pl.InOut[
        pl.Tensor[[EP_SIZE, FWD_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, HEAD_DIM // WINDOW_CACHE_GROUP], pl.BF16]
    ],
    compressed_cache_pool: pl.InOut[
        pl.Tensor[[EP_SIZE, FWD_CMP_BLOCKS_DYN, BLOCK_SIZE, 1, HEAD_DIM // 2], pl.UINT8]
    ],
    compressed_cache_scale_pool: pl.InOut[
        pl.Tensor[
            [EP_SIZE, FWD_CMP_BLOCKS_DYN, BLOCK_SIZE, 1, HEAD_DIM // COMPRESSED_CACHE_GROUP], pl.BF16
        ]
    ],
    index_cache_pool: pl.InOut[
        pl.Tensor[[EP_SIZE, FWD_INDEX_BLOCKS_DYN, BLOCK_SIZE, 1, INDEX_DIM // 2], pl.UINT8]
    ],
    index_cache_scale_pool: pl.InOut[
        pl.Tensor[[EP_SIZE, FWD_INDEX_BLOCKS_DYN, BLOCK_SIZE, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.UINT8]
    ],
    state_cache_pool: pl.InOut[
        pl.Tensor[[EP_SIZE, FWD_STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32]
    ],
    target_hidden: pl.InOut[pl.Tensor[[EP_SIZE, TAP_ROWS_DYN, TAP_WIDTH], pl.BF16]],
    eplb_load: pl.InOut[pl.Tensor[[EP_SIZE, EPLB_LAYERS, META_SLOTS], pl.INT32]],
    logits: pl.Out[pl.Tensor[[EP_SIZE, MAX_LOGIT_ROWS, VOCAB], pl.FP32]],
    sampled_ids: pl.Out[pl.Tensor[[EP_SIZE, MAX_LOGIT_ROWS, SAMPLED_IDS_PAD], pl.INT32]],
    execute_layers: pl.constexpr = 1,
):
    """EPLB HOST ABI v2 entry for 40-layer A3 W8A8 decode."""
    x_hc.bind_dynamic(1, LOCAL_T_DYN)
    pre_mix.bind_dynamic(1, LOCAL_T_DYN)
    window_cache_pool.bind_dynamic(1, FWD_ORI_BLOCKS_DYN)
    window_cache_scale_pool.bind_dynamic(1, FWD_ORI_BLOCKS_DYN)
    compressed_cache_pool.bind_dynamic(1, FWD_CMP_BLOCKS_DYN)
    compressed_cache_scale_pool.bind_dynamic(1, FWD_CMP_BLOCKS_DYN)
    index_cache_pool.bind_dynamic(1, FWD_INDEX_BLOCKS_DYN)
    index_cache_scale_pool.bind_dynamic(1, FWD_INDEX_BLOCKS_DYN)
    state_cache_pool.bind_dynamic(1, FWD_STATE_BLOCKS_DYN)
    c2a_compressed_slots.bind_dynamic(1, T_DYN)
    c1a_compressed_slots.bind_dynamic(1, T_DYN)
    c2a_index_block_table.bind_dynamic(1, B_DYN)
    c2a_index_block_table.bind_dynamic(2, FWD_C2A_TABLE_DYN)
    c1a_index_block_table.bind_dynamic(1, B_DYN)
    c1a_index_block_table.bind_dynamic(2, FWD_C1A_TABLE_DYN)
    position_ids.bind_dynamic(1, T_DYN)
    freqs_cos.bind_dynamic(2, ROPE_ROWS_DYN)
    freqs_sin.bind_dynamic(2, ROPE_ROWS_DYN)
    recv_meta_buffer = pld.alloc_window_buffer([META_ROWS, META_COLS], dtype=pl.INT32)
    recv_x_buffer = pld.alloc_window_buffer([ROUTED_RECV_ROWS, D], dtype=pl.INT8)
    recv_weights_buffer = pld.alloc_window_buffer([ROUTED_RECV_ROWS, AUX_WIDTH], dtype=pl.FP32)
    arrived_buffer = pld.alloc_window_buffer([EP_SIZE, SIGNAL_PAD], dtype=pl.INT32)
    data_arrived_buffer = pld.alloc_window_buffer(
        [EP_SIZE, N_LOCAL_EXPERTS, SIGNAL_PAD], dtype=pl.INT32
    )
    routed_output_buffer = pld.alloc_window_buffer([MOE_TOKENS * TOPK, D], dtype=pl.BF16)
    combine_arrived_buffer = pld.alloc_window_buffer(
        [EP_SIZE, N_LOCAL_EXPERTS, SIGNAL_PAD], dtype=pl.INT32
    )
    output_window_buffer = pld.alloc_window_buffer([DECODE_CAPACITY, ATTN_PARTIAL_WIDTH], dtype=pl.BF16)
    output_arrived_buffer = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    ffn_window_buffer = pld.alloc_window_buffer([DECODE_CAPACITY, D], dtype=pl.BF16)
    ffn_arrived_buffer = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    head_hidden_buffer = pld.alloc_window_buffer([GROUP_LOGIT_ROWS, D], dtype=pl.BF16)
    head_hidden_done_buffer = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    head_logits_buffer = pld.alloc_window_buffer([MAX_LOGIT_ROWS, VOCAB], dtype=pl.FP32)
    head_logits_done_buffer = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    for rank in pl.range(pld.world_size()):
        recv_meta = pld.window(recv_meta_buffer, [META_ROWS, META_COLS], dtype=pl.INT32)
        recv_x = pld.window(recv_x_buffer, [ROUTED_RECV_ROWS, D], dtype=pl.INT8)
        recv_weights = pld.window(recv_weights_buffer, [ROUTED_RECV_ROWS, AUX_WIDTH], dtype=pl.FP32)
        arrived = pld.window(arrived_buffer, [EP_SIZE, SIGNAL_PAD], dtype=pl.INT32)
        data_arrived = pld.window(
            data_arrived_buffer,
            [EP_SIZE, N_LOCAL_EXPERTS, SIGNAL_PAD],
            dtype=pl.INT32,
        )
        routed_output = pld.window(routed_output_buffer, [MOE_TOKENS * TOPK, D], dtype=pl.BF16)
        combine_arrived = pld.window(
            combine_arrived_buffer,
            [EP_SIZE, N_LOCAL_EXPERTS, SIGNAL_PAD],
            dtype=pl.INT32,
        )
        output_window = pld.window(output_window_buffer, [DECODE_CAPACITY, ATTN_PARTIAL_WIDTH], dtype=pl.BF16)
        output_arrived = pld.window(output_arrived_buffer, [TP_SIZE, 1], dtype=pl.INT32)
        ffn_window = pld.window(ffn_window_buffer, [DECODE_CAPACITY, D], dtype=pl.BF16)
        ffn_arrived = pld.window(ffn_arrived_buffer, [TP_SIZE, 1], dtype=pl.INT32)
        head_hidden = pld.window(head_hidden_buffer, [GROUP_LOGIT_ROWS, D], dtype=pl.BF16)
        head_hidden_done = pld.window(head_hidden_done_buffer, [TP_SIZE, 1], dtype=pl.INT32)
        head_logits = pld.window(head_logits_buffer, [MAX_LOGIT_ROWS, VOCAB], dtype=pl.FP32)
        head_logits_done = pld.window(head_logits_done_buffer, [TP_SIZE, 1], dtype=pl.INT32)
        if execute_layers != 0:
            l2_decode_fwd(
                engram_lookup[rank], engram_wkv[rank], engram_weight[rank], engram_rotation[rank],
                hc_attn_fn[rank], hc_attn_scale[rank], hc_attn_base[rank], attn_norm_weight[rank],
                wq_a[rank], q_norm_weight[rank], wq_b[rank], wkv[rank], kv_norm_weight[rank], attn_sink[rank],
                wo_a[rank], wo_b[rank], swa_wo_a[rank], swa_wo_b[rank],
                freqs_cos[rank], freqs_sin[rank],
                window_slots[rank], window_indices[rank],
                token_to_req_indices[rank], position_ids[rank],
                c2a_index_block_table[rank], c1a_index_block_table[rank],
                c2a_compressor_wkv[rank], c2a_compressor_wgate[rank], c1a_compressor_wkv[rank],
                query_start_loc[rank], state_block_table[rank],
                compressor_norm_weight[rank], c2a_compressed_slots[rank], c1a_compressed_slots[rank],
                index_wk[rank], index_norm_weight[rank], index_wq_b[rank], index_weights_proj[rank],
                hc_ffn_fn[rank], hc_ffn_scale[rank], hc_ffn_base[rank],
                ffn_norm_weight[rank], gate_weight[rank], correction_bias[rank],
                routed_w1[rank], routed_w2[rank], routed_w3[rank],
                shared_w13[rank], shared_w2[rank],
                recv_meta, recv_x, recv_weights, arrived, data_arrived, routed_output, combine_arrived,
                moe_num_tokens, attention_num_tokens, rank,
                wq_a_scale[rank], wq_b_scale[rank], wkv_scale[rank], index_wq_b_scale[rank],
                routed_w1_scale[rank], routed_w2_scale[rank], routed_w3_scale[rank],
                shared_w1_scale[rank], shared_w2_scale[rank], shared_w3_scale[rank],
                final_norm_weight[rank], lm_head_weight[rank], logit_row_indices[rank],
                sampling_temperatures[rank], sampling_top_ks[rank], sampling_top_ps[rank],
                sampling_seeds[rank], sampling_positions[rank],
                head_hidden, head_hidden_done, head_logits, head_logits_done,
                output_window, output_arrived,
                ffn_window, ffn_arrived,
                tap_row_indices[rank],
                eplb_mapping[rank], eplb_replicas[rank], eplb_control[rank],
                x_hc[rank], pre_mix[rank],
                window_cache_pool[rank], window_cache_scale_pool[rank],
                compressed_cache_pool[rank], compressed_cache_scale_pool[rank],
                index_cache_pool[rank], index_cache_scale_pool[rank], state_cache_pool[rank],
                target_hidden[rank], eplb_load[rank], logits[rank], sampled_ids[rank],
                device=rank,
            )


@pl.jit.inline
def advance_single_position(
    state: pl.Tensor[[T_DYN], pl.INT32],
    count: pl.Tensor[[EP_SIZE], pl.INT32],
    rank: pl.Scalar[pl.INT32],
    positions: pl.Tensor[[DECODE_CAPACITY], pl.INT32],
):
    """Advance the active request once. Inactive lanes retain the padding sentinel."""
    for core in pl.spmd(1, name_hint="replay_advance_position"):
        n = pl.read(count, [rank])
        for row in pl.range(DECODE_CAPACITY):
            pos = pl.cast(-1, pl.INT32)
            if row < n:
                pos = pl.cast(pl.read(state, [row]) + 1, pl.INT32)
                pl.write(state, [row], pos)
            pl.write(positions, [row], pos)
    return positions


@pl.jit.inline
def single_paged_rows(
    positions: pl.Tensor[[DECODE_CAPACITY], pl.INT32],
    full_table: pl.Tensor[[B_DYN, FWD_C1A_TABLE_DYN], pl.INT32],
    half_table: pl.Tensor[[B_DYN, FWD_C2A_TABLE_DYN], pl.INT32],
    window_pages: pl.Scalar[pl.INT32],
    win_slot: pl.Tensor[[DECODE_CAPACITY], pl.INT64],
    win_indices: pl.Tensor[[DECODE_CAPACITY, BLOCK_SIZE], pl.INT32],
    full_slot: pl.Tensor[[DECODE_CAPACITY], pl.INT64],
    half_slot: pl.Tensor[[DECODE_CAPACITY], pl.INT64],
):
    """Build single-slot SWA and both compression-family coordinates from the bound page banks."""
    for row in pl.spmd(DECODE_CAPACITY, name_hint="replay_window_indices"):
        pos = pl.read(positions, [row])
        length = pl.min(pos + 1, BLOCK_SIZE)
        first = pos + 1 - length
        indices = pl.create_tensor([1, BLOCK_SIZE], dtype=pl.INT32)
        indices[:, :] = pl.full([1, BLOCK_SIZE], dtype=pl.INT32, value=-1)
        for lane in pl.range(BLOCK_SIZE):
            if lane < length:
                logical = first + lane
                page = logical // BLOCK_SIZE
                physical = pl.read(full_table, [0, page])
                if window_pages < pl.tensor.dim(full_table, 1):
                    physical = pl.cast(page % window_pages, pl.INT32)
                pl.write(indices, [0, lane], pl.cast(physical * BLOCK_SIZE + logical % BLOCK_SIZE, pl.INT32))
        win_indices[row:row + 1, :] = indices
    for core in pl.spmd(1, name_hint="replay_publish_slots"):
        for row in pl.range(DECODE_CAPACITY):
            pos = pl.read(positions, [row])
            ws = pl.cast(-1, pl.INT64)
            fs = pl.cast(-1, pl.INT64)
            hs = pl.cast(-1, pl.INT64)
            if pos >= 0:
                page = pos // BLOCK_SIZE
                physical = pl.read(full_table, [0, page])
                fs = pl.cast(physical * BLOCK_SIZE + pos % BLOCK_SIZE, pl.INT64)
                if window_pages < pl.tensor.dim(full_table, 1):
                    physical = pl.cast(page % window_pages, pl.INT32)
                ws = pl.cast(physical * BLOCK_SIZE + pos % BLOCK_SIZE, pl.INT64)
                if pos % 2 == 1:
                    half = pos // 2
                    hp = pl.read(half_table, [0, half // BLOCK_SIZE])
                    hs = pl.cast(hp * BLOCK_SIZE + half % BLOCK_SIZE, pl.INT64)
            pl.write(win_slot, [row], ws)
            pl.write(full_slot, [row], fs)
            pl.write(half_slot, [row], hs)
    return win_slot, win_indices, full_slot, half_slot


@pl.jit(auto_scope=False)
def l2_device_step(
    engram_lookup: pl.Tensor[[2, LOCAL_T_DYN, ENGRAM_K], pl.BF16],
    engram_wkv: pl.Tensor[[2, ENGRAM_K, KV_OUT], pl.BF16, pl.NZ],
    engram_weight: pl.Tensor[[2, HC_MULT, D], pl.FP32],
    engram_rotation: pl.Tensor[[D // 32, 32, 32], pl.FP32],
    x_hc: pl.InOut[pl.Tensor[[LOCAL_T_DYN, HC_MULT, D], pl.FP32]],
    pre_mix: pl.InOut[pl.Tensor[[LOCAL_T_DYN, HC_MULT], pl.FP32]],
    hc_attn_fn: pl.Tensor[[N_LAYERS * MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[N_LAYERS * 3], pl.FP32],
    hc_attn_base: pl.Tensor[[N_LAYERS * MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[N_LAYERS * D], pl.BF16],
    wq_a: pl.Tensor[[N_LAYERS, D, Q_LORA], QA_KV_DTYPE, pl.NZ],
    q_norm_weight: pl.Tensor[[N_LAYERS * Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[N_LAYERS, Q_LORA, LOCAL_H * HEAD_DIM], pl.INT8, pl.NZ],
    wkv: pl.Tensor[[N_LAYERS, D, HEAD_DIM], QA_KV_DTYPE, pl.NZ],
    kv_norm_weight: pl.Tensor[[N_LAYERS * HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[N_LAYERS * LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[N_LAYERS * LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], pl.BF16, pl.NZ],
    wo_b: pl.Tensor[[N_LAYERS, LOCAL_O_WIDTH, D], pl.BF16, pl.NZ],
    swa_wo_a: pl.Tensor[[SWA_LAYER_COUNT * LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], pl.BF16],
    swa_wo_b: pl.Tensor[[SWA_LAYER_COUNT, LOCAL_O_WIDTH, D], pl.BF16],
    freqs_cos: pl.Tensor[[2, ROPE_ROWS_DYN, ROPE_DIM // 2], pl.FP32],
    freqs_sin: pl.Tensor[[2, ROPE_ROWS_DYN, ROPE_DIM // 2], pl.FP32],
    window_slots: pl.Tensor[[T_DYN], pl.INT64],
    window_indices: pl.Tensor[[T_DYN, BLOCK_SIZE], pl.INT32],
    window_cache_pool: pl.InOut[pl.Tensor[[FWD_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.UINT8]],
    window_cache_scale_pool: pl.InOut[
        pl.Tensor[[FWD_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, HEAD_DIM // WINDOW_CACHE_GROUP], pl.BF16]
    ],
    compressed_cache_pool: pl.InOut[pl.Tensor[[FWD_CMP_BLOCKS_DYN, BLOCK_SIZE, 1, HEAD_DIM // 2], pl.UINT8]],
    compressed_cache_scale_pool: pl.InOut[
        pl.Tensor[[FWD_CMP_BLOCKS_DYN, BLOCK_SIZE, 1, HEAD_DIM // COMPRESSED_CACHE_GROUP], pl.BF16]
    ],
    token_to_req_indices: pl.Tensor[[T_DYN], pl.INT32],
    position_ids: pl.InOut[pl.Tensor[[T_DYN], pl.INT32]],
    index_cache_pool: pl.InOut[pl.Tensor[[FWD_INDEX_BLOCKS_DYN, BLOCK_SIZE, 1, INDEX_DIM // 2], pl.UINT8]],
    index_cache_scale_pool: pl.InOut[
        pl.Tensor[[FWD_INDEX_BLOCKS_DYN, BLOCK_SIZE, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.UINT8]
    ],
    c2a_index_block_table: pl.Tensor[[B_DYN, FWD_C2A_TABLE_DYN], pl.INT32],
    c1a_index_block_table: pl.Tensor[[B_DYN, FWD_C1A_TABLE_DYN], pl.INT32],
    c2a_compressor_wkv: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.ND],
    c2a_compressor_wgate: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.ND],
    c1a_compressor_wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.ND],
    query_start_loc: pl.Tensor[[Q_START_DYN], pl.INT32],
    state_block_table: pl.Tensor[[B_DYN, 1], pl.INT32],
    state_cache_pool: pl.InOut[pl.Tensor[[FWD_STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32]],
    compressor_norm_weight: pl.Tensor[[KV_SOURCE_COUNT * HEAD_DIM], pl.BF16],
    c2a_compressed_slots: pl.Tensor[[T_DYN], pl.INT64],
    c1a_compressed_slots: pl.Tensor[[T_DYN], pl.INT64],
    index_wk: pl.Tensor[[INDEX_SOURCE_COUNT, HEAD_DIM, INDEX_DIM], pl.BF16, pl.ND],
    index_norm_weight: pl.Tensor[[INDEX_SOURCE_COUNT * INDEX_DIM], pl.BF16],
    index_wq_b: pl.Tensor[[INDEX_SOURCE_COUNT, Q_LORA, INDEX_H * INDEX_DIM], pl.INT8],
    index_weights_proj: pl.Tensor[[INDEX_SOURCE_COUNT, D, INDEX_H], pl.BF16, pl.ND],
    hc_ffn_fn: pl.Tensor[[N_LAYERS * MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[N_LAYERS * 3], pl.FP32],
    hc_ffn_base: pl.Tensor[[N_LAYERS * MIX_HC], pl.FP32],
    ffn_norm_weight: pl.Tensor[[N_LAYERS * D], pl.BF16],
    gate_weight: pl.Tensor[[N_LAYERS * N_EXPERTS, D], pl.FP32],
    correction_bias: pl.Tensor[[N_LAYERS * N_EXPERTS], pl.FP32],
    routed_w1: pl.Tensor[[N_LAYERS * N_LOCAL_EXPERTS, ROUTED_UP_K, ROUTED_UP_N], pl.INT8, ROUTED_LAYOUT],
    routed_w2: pl.Tensor[[N_LAYERS * N_LOCAL_EXPERTS, ROUTED_DOWN_K, ROUTED_DOWN_N], pl.INT8, ROUTED_LAYOUT],
    routed_w3: pl.Tensor[[N_LAYERS * N_LOCAL_EXPERTS, ROUTED_UP_K, ROUTED_UP_N], pl.INT8, ROUTED_LAYOUT],

    shared_w13: pl.Tensor[[N_LAYERS, D, 2 * MOE_INTER], pl.INT8, pl.NZ],
    shared_w2: pl.Tensor[[N_LAYERS, MOE_INTER, D], pl.INT8, pl.NZ],
    recv_meta: pld.DistributedTensor[[META_ROWS, META_COLS], pl.INT32],
    recv_x: pld.DistributedTensor[[ROUTED_RECV_ROWS, D], pl.INT8],
    recv_weights: pld.DistributedTensor[[ROUTED_RECV_ROWS, AUX_WIDTH], pl.FP32],
    arrived: pld.DistributedTensor[[EP_SIZE, SIGNAL_PAD], pl.INT32],
    data_arrived: pld.DistributedTensor[
        [EP_SIZE, N_LOCAL_EXPERTS, SIGNAL_PAD], pl.INT32
    ],
    routed_output: pld.DistributedTensor[[ROUTE_T_DYN, D], pl.BF16],
    combine_arrived: pld.DistributedTensor[
        [EP_SIZE, N_LOCAL_EXPERTS, SIGNAL_PAD], pl.INT32
    ],
    moe_num_tokens: pl.Tensor[[EP_SIZE], pl.INT32],
    attention_num_tokens: pl.Tensor[[EP_SIZE], pl.INT32],
    rank: pl.Scalar[pl.INT32],
    wq_a_scale: pl.Tensor[[N_LAYERS * (1), Q_LORA], pl.FP32],
    wq_b_scale: pl.Tensor[[N_LAYERS * (1), LOCAL_H * HEAD_DIM], pl.FP32],
    wkv_scale: pl.Tensor[[N_LAYERS * (1), HEAD_DIM], pl.FP32],
    index_wq_b_scale: pl.Tensor[[INDEX_SOURCE_COUNT * (1), INDEX_H * INDEX_DIM], pl.FP32],
    routed_w1_scale: pl.Tensor[[N_LAYERS * (N_LOCAL_EXPERTS * (1)), MOE_INTER], pl.FP32],
    routed_w2_scale: pl.Tensor[[N_LAYERS * (N_LOCAL_EXPERTS * (1)), D], pl.FP32],
    routed_w3_scale: pl.Tensor[[N_LAYERS * (N_LOCAL_EXPERTS * (1)), MOE_INTER], pl.FP32],
    shared_w1_scale: pl.Tensor[[N_LAYERS * (1), MOE_INTER], pl.FP32],
    shared_w2_scale: pl.Tensor[[N_LAYERS * (1), D], pl.FP32],
    shared_w3_scale: pl.Tensor[[N_LAYERS * (1), MOE_INTER], pl.FP32],
    final_norm_weight: pl.Tensor[[D], pl.BF16],
    lm_head_weight: pl.Tensor[[VOCAB_PER_TP, D], pl.BF16],
    logit_row_indices: pl.Tensor[[MAX_LOGIT_ROWS], pl.INT32],
    logits: pl.Out[pl.Tensor[[MAX_LOGIT_ROWS, VOCAB], pl.FP32]],
    sampled_ids: pl.Out[pl.Tensor[[MAX_LOGIT_ROWS, SAMPLED_IDS_PAD], pl.INT32]],
    hidden_window: pld.DistributedTensor[[GROUP_LOGIT_ROWS, D], pl.BF16],
    hidden_done: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    logits_window: pld.DistributedTensor[[MAX_LOGIT_ROWS, VOCAB], pl.FP32],
    logits_done: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    output_window: pld.DistributedTensor[[DECODE_CAPACITY, ATTN_PARTIAL_WIDTH], pl.BF16],
    output_arrived: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    ffn_window: pld.DistributedTensor[[DECODE_CAPACITY, D], pl.BF16],
    ffn_arrived: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    tap_row_indices: pl.Tensor[[TAP_ROWS_DYN], pl.INT32],
    target_hidden: pl.InOut[pl.Tensor[[TAP_ROWS_DYN, TAP_WIDTH], pl.BF16]],
):
    compressed_token_rope_cos = pl.create_tensor([DECODE_CAPACITY, ROPE_DIM // 2], dtype=pl.FP32)
    compressed_token_rope_sin = pl.create_tensor([DECODE_CAPACITY, ROPE_DIM // 2], dtype=pl.FP32)
    positions = pl.create_tensor([DECODE_CAPACITY], dtype=pl.INT32)
    win_slot = pl.create_tensor([DECODE_CAPACITY], dtype=pl.INT64)
    win_indices = pl.create_tensor([DECODE_CAPACITY, BLOCK_SIZE], dtype=pl.INT32)
    full_slot = pl.create_tensor([DECODE_CAPACITY], dtype=pl.INT64)
    half_slot = pl.create_tensor([DECODE_CAPACITY], dtype=pl.INT64)
    advance_single_position(position_ids, attention_num_tokens, rank, positions)
    single_paged_rows(positions, c1a_index_block_table, c2a_index_block_table,
                      pl.cast(pl.tensor.dim(window_cache_pool, 0) // N_LAYERS - 1, pl.INT32),
                      win_slot, win_indices, full_slot, half_slot)
    engram_released = pl.array.create(1, pl.TASK_ID)
    eplb_mapping_ph = pl.create_tensor([EPLB_BANK_ROWS, N_RANKS], dtype=pl.INT32)
    eplb_replicas_ph = pl.create_tensor([EPLB_BANK_ROWS], dtype=pl.INT32)
    eplb_load_ph = pl.create_tensor([EPLB_LAYERS, META_SLOTS], dtype=pl.INT32)
    eplb_control_ph = pl.create_tensor([2], dtype=pl.INT32)
    encoder_hidden, encoder_pre_mix, token_cos, token_sin = decode_encoder(
        engram_released,
                                                                engram_lookup, engram_wkv, engram_weight, engram_rotation, x_hc, pre_mix, hc_attn_fn, hc_attn_scale, hc_attn_base, attn_norm_weight, wq_a, q_norm_weight, wq_b, wkv, kv_norm_weight, attn_sink, wo_a, wo_b, swa_wo_a, swa_wo_b, freqs_cos, freqs_sin, compressed_token_rope_cos, compressed_token_rope_sin, win_slot, win_indices, window_cache_pool, window_cache_scale_pool, compressed_cache_pool, compressed_cache_scale_pool, token_to_req_indices, positions, index_cache_pool, index_cache_scale_pool, c2a_index_block_table, c2a_compressor_wkv, c2a_compressor_wgate, c1a_compressor_wkv, query_start_loc, state_block_table, state_cache_pool, compressor_norm_weight, half_slot, index_wk, index_norm_weight, index_wq_b, index_weights_proj, hc_ffn_fn, hc_ffn_scale, hc_ffn_base, ffn_norm_weight, gate_weight, correction_bias, routed_w1, routed_w2, routed_w3,  shared_w13, shared_w2, recv_meta, recv_x, recv_weights, arrived, data_arrived, routed_output, combine_arrived, moe_num_tokens, attention_num_tokens, rank, wq_a_scale, wq_b_scale, wkv_scale, index_wq_b_scale, routed_w1_scale, routed_w2_scale, routed_w3_scale, shared_w1_scale, shared_w2_scale, shared_w3_scale, output_window, output_arrived, ffn_window, ffn_arrived,
                                                                eplb_mapping_ph, eplb_replicas_ph, eplb_load_ph, eplb_control_ph,
                                                            )
    result = decode_decoder(
                 encoder_hidden, encoder_pre_mix, hc_attn_fn, hc_attn_scale, hc_attn_base, attn_norm_weight, wq_a, q_norm_weight, wq_b, wkv, kv_norm_weight, attn_sink, wo_a, wo_b, token_cos, token_sin, win_slot, win_indices, window_cache_pool, window_cache_scale_pool, compressed_cache_pool, compressed_cache_scale_pool, token_to_req_indices, positions, index_cache_pool, index_cache_scale_pool, c1a_index_block_table, c2a_compressor_wkv, c2a_compressor_wgate, c1a_compressor_wkv, query_start_loc, state_block_table, state_cache_pool, compressor_norm_weight, full_slot, index_wk, index_norm_weight, index_wq_b, index_weights_proj, hc_ffn_fn, hc_ffn_scale, hc_ffn_base, ffn_norm_weight, gate_weight, correction_bias, routed_w1, routed_w2, routed_w3,  shared_w13, shared_w2, recv_meta, recv_x, recv_weights, arrived, data_arrived, routed_output, combine_arrived, moe_num_tokens, attention_num_tokens, rank, wq_a_scale, wq_b_scale, wkv_scale, index_wq_b_scale, routed_w1_scale, routed_w2_scale, routed_w3_scale, shared_w1_scale, shared_w2_scale, shared_w3_scale, output_window, output_arrived, ffn_window, ffn_arrived,
                 tap_row_indices, target_hidden,
                 eplb_mapping_ph, eplb_replicas_ph, eplb_load_ph, eplb_control_ph,
             )
    retire_prefill_signals(result, output_arrived, rank // TP_SIZE * TP_SIZE, rank % TP_SIZE)
    retire_prefill_signals(result, ffn_arrived, rank // TP_SIZE * TP_SIZE, rank % TP_SIZE)
    final_logits, final_sampled_ids = final_output(
        result, encoder_pre_mix, final_norm_weight, lm_head_weight,
        logit_row_indices, logits, sampled_ids,
        hidden_window, hidden_done, logits_window, logits_done,
        rank // TP_SIZE * TP_SIZE, rank % TP_SIZE, 1, 1,
    )
    return final_logits, final_sampled_ids


@pl.jit.host
def l3_device_step(
    engram_lookup: pl.Tensor[[EP_SIZE, 2, LOCAL_T_DYN, ENGRAM_K], pl.BF16],
    engram_wkv: pl.Tensor[[EP_SIZE, 2, ENGRAM_K, KV_OUT], pl.BF16, pl.NZ],
    engram_weight: pl.Tensor[[EP_SIZE, 2, HC_MULT, D], pl.FP32],
    engram_rotation: pl.Tensor[[EP_SIZE, D // 32, 32, 32], pl.FP32],
    x_hc: pl.InOut[pl.Tensor[[EP_SIZE, LOCAL_T_DYN, HC_MULT, D], pl.FP32]],
    pre_mix: pl.InOut[pl.Tensor[[EP_SIZE, LOCAL_T_DYN, HC_MULT], pl.FP32]],
    hc_attn_fn: pl.Tensor[[EP_SIZE, N_LAYERS * MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[EP_SIZE, N_LAYERS * 3], pl.FP32],
    hc_attn_base: pl.Tensor[[EP_SIZE, N_LAYERS * MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[EP_SIZE, N_LAYERS * D], pl.BF16],
    wq_a: pl.Tensor[[EP_SIZE, N_LAYERS, D, Q_LORA], QA_KV_DTYPE, pl.NZ],
    wq_a_scale: pl.Tensor[[EP_SIZE, N_LAYERS * (1), Q_LORA], pl.FP32],
    q_norm_weight: pl.Tensor[[EP_SIZE, N_LAYERS * Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[EP_SIZE, N_LAYERS, Q_LORA, LOCAL_H * HEAD_DIM], pl.INT8, pl.NZ],
    wq_b_scale: pl.Tensor[[EP_SIZE, N_LAYERS * (1), LOCAL_H * HEAD_DIM], pl.FP32],
    wkv: pl.Tensor[[EP_SIZE, N_LAYERS, D, HEAD_DIM], QA_KV_DTYPE, pl.NZ],
    wkv_scale: pl.Tensor[[EP_SIZE, N_LAYERS * (1), HEAD_DIM], pl.FP32],
    kv_norm_weight: pl.Tensor[[EP_SIZE, N_LAYERS * HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[EP_SIZE, N_LAYERS * LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[EP_SIZE, N_LAYERS * LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], pl.BF16, pl.NZ],
    wo_b: pl.Tensor[[EP_SIZE, N_LAYERS, LOCAL_O_WIDTH, D], pl.BF16, pl.NZ],
    swa_wo_a: pl.Tensor[[EP_SIZE, SWA_LAYER_COUNT * LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], pl.BF16],
    swa_wo_b: pl.Tensor[[EP_SIZE, SWA_LAYER_COUNT, LOCAL_O_WIDTH, D], pl.BF16],
    freqs_cos: pl.Tensor[[EP_SIZE, 2, ROPE_ROWS_DYN, ROPE_DIM // 2], pl.FP32],
    freqs_sin: pl.Tensor[[EP_SIZE, 2, ROPE_ROWS_DYN, ROPE_DIM // 2], pl.FP32],
    window_slots: pl.Tensor[[EP_SIZE, T_DYN], pl.INT64],
    window_indices: pl.Tensor[[EP_SIZE, T_DYN, BLOCK_SIZE], pl.INT32],
    window_cache_pool: pl.InOut[
        pl.Tensor[[EP_SIZE, FWD_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.UINT8]
    ],
    window_cache_scale_pool: pl.InOut[
        pl.Tensor[[EP_SIZE, FWD_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, HEAD_DIM // WINDOW_CACHE_GROUP], pl.BF16]
    ],
    compressed_cache_pool: pl.InOut[
        pl.Tensor[[EP_SIZE, FWD_CMP_BLOCKS_DYN, BLOCK_SIZE, 1, HEAD_DIM // 2], pl.UINT8]
    ],
    compressed_cache_scale_pool: pl.InOut[
        pl.Tensor[
            [EP_SIZE, FWD_CMP_BLOCKS_DYN, BLOCK_SIZE, 1, HEAD_DIM // COMPRESSED_CACHE_GROUP], pl.BF16
        ]
    ],
    token_to_req_indices: pl.Tensor[[EP_SIZE, T_DYN], pl.INT32],
    position_ids: pl.InOut[pl.Tensor[[EP_SIZE, T_DYN], pl.INT32]],
    index_cache_pool: pl.InOut[
        pl.Tensor[[EP_SIZE, FWD_INDEX_BLOCKS_DYN, BLOCK_SIZE, 1, INDEX_DIM // 2], pl.UINT8]
    ],
    index_cache_scale_pool: pl.InOut[
        pl.Tensor[[EP_SIZE, FWD_INDEX_BLOCKS_DYN, BLOCK_SIZE, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.UINT8]
    ],
    c2a_index_block_table: pl.Tensor[[EP_SIZE, B_DYN, FWD_C2A_TABLE_DYN], pl.INT32],
    c1a_index_block_table: pl.Tensor[[EP_SIZE, B_DYN, FWD_C1A_TABLE_DYN], pl.INT32],
    c2a_compressor_wkv: pl.Tensor[[EP_SIZE, C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16],
    c2a_compressor_wgate: pl.Tensor[[EP_SIZE, C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16],
    c1a_compressor_wkv: pl.Tensor[[EP_SIZE, D, HEAD_DIM], pl.BF16],
    query_start_loc: pl.Tensor[[EP_SIZE, Q_START_DYN], pl.INT32],
    state_block_table: pl.Tensor[[EP_SIZE, B_DYN, 1], pl.INT32],
    state_cache_pool: pl.InOut[
        pl.Tensor[[EP_SIZE, FWD_STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32]
    ],
    compressor_norm_weight: pl.Tensor[[EP_SIZE, KV_SOURCE_COUNT * HEAD_DIM], pl.BF16],
    c2a_compressed_slots: pl.Tensor[[EP_SIZE, T_DYN], pl.INT64],
    c1a_compressed_slots: pl.Tensor[[EP_SIZE, T_DYN], pl.INT64],
    index_wk: pl.Tensor[[EP_SIZE, INDEX_SOURCE_COUNT, HEAD_DIM, INDEX_DIM], pl.BF16],
    index_norm_weight: pl.Tensor[[EP_SIZE, INDEX_SOURCE_COUNT * INDEX_DIM], pl.BF16],
    index_wq_b: pl.Tensor[[EP_SIZE, INDEX_SOURCE_COUNT, Q_LORA, INDEX_H * INDEX_DIM], pl.INT8],
    index_wq_b_scale: pl.Tensor[
        [EP_SIZE, INDEX_SOURCE_COUNT * (1), INDEX_H * INDEX_DIM], pl.FP32
    ],
    index_weights_proj: pl.Tensor[[EP_SIZE, INDEX_SOURCE_COUNT, D, INDEX_H], pl.BF16],
    hc_ffn_fn: pl.Tensor[[EP_SIZE, N_LAYERS * MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[EP_SIZE, N_LAYERS * 3], pl.FP32],
    hc_ffn_base: pl.Tensor[[EP_SIZE, N_LAYERS * MIX_HC], pl.FP32],
    ffn_norm_weight: pl.Tensor[[EP_SIZE, N_LAYERS * D], pl.BF16],
    gate_weight: pl.Tensor[[EP_SIZE, N_LAYERS * N_EXPERTS, D], pl.FP32],
    correction_bias: pl.Tensor[[EP_SIZE, N_LAYERS * N_EXPERTS], pl.FP32],
    routed_w1: pl.Tensor[
        [EP_SIZE, N_LAYERS * N_LOCAL_EXPERTS, ROUTED_UP_K, ROUTED_UP_N], pl.INT8, ROUTED_LAYOUT
    ],
    routed_w1_scale: pl.Tensor[
        [EP_SIZE, N_LAYERS * (N_LOCAL_EXPERTS * (1)), MOE_INTER], pl.FP32
    ],
    routed_w2: pl.Tensor[
        [EP_SIZE, N_LAYERS * N_LOCAL_EXPERTS, ROUTED_DOWN_K, ROUTED_DOWN_N], pl.INT8, ROUTED_LAYOUT
    ],
    routed_w2_scale: pl.Tensor[
        [EP_SIZE, N_LAYERS * (N_LOCAL_EXPERTS * (1)), D], pl.FP32
    ],
    routed_w3: pl.Tensor[
        [EP_SIZE, N_LAYERS * N_LOCAL_EXPERTS, ROUTED_UP_K, ROUTED_UP_N], pl.INT8, ROUTED_LAYOUT
    ],
    routed_w3_scale: pl.Tensor[
        [EP_SIZE, N_LAYERS * (N_LOCAL_EXPERTS * (1)), MOE_INTER], pl.FP32
    ],

    shared_w13: pl.Tensor[[EP_SIZE, N_LAYERS, D, 2 * MOE_INTER], pl.INT8, pl.NZ],
    shared_w1_scale: pl.Tensor[[EP_SIZE, N_LAYERS * (1), MOE_INTER], pl.FP32],
    shared_w2: pl.Tensor[[EP_SIZE, N_LAYERS, MOE_INTER, D], pl.INT8, pl.NZ],
    shared_w2_scale: pl.Tensor[[EP_SIZE, N_LAYERS * (1), D], pl.FP32],
    shared_w3_scale: pl.Tensor[[EP_SIZE, N_LAYERS * (1), MOE_INTER], pl.FP32],
    moe_num_tokens: pl.Tensor[[EP_SIZE], pl.INT32],
    attention_num_tokens: pl.Tensor[[EP_SIZE], pl.INT32],
    final_norm_weight: pl.Tensor[[EP_SIZE, D], pl.BF16],
    lm_head_weight: pl.Tensor[[EP_SIZE, VOCAB_PER_TP, D], pl.BF16],
    logit_row_indices: pl.Tensor[[EP_SIZE, MAX_LOGIT_ROWS], pl.INT32],
    logits: pl.Out[pl.Tensor[[EP_SIZE, MAX_LOGIT_ROWS, VOCAB], pl.FP32]],
    sampled_ids: pl.Out[pl.Tensor[[EP_SIZE, MAX_LOGIT_ROWS, SAMPLED_IDS_PAD], pl.INT32]],
    tap_row_indices: pl.Tensor[[EP_SIZE, TAP_ROWS_DYN], pl.INT32],
    target_hidden: pl.InOut[pl.Tensor[[EP_SIZE, TAP_ROWS_DYN, TAP_WIDTH], pl.BF16]],
    execute_layers: pl.constexpr = 1,
):
    """Run SWA with base RoPE and C2A/C1A with compressed-profile RoPE.

    freqs_cos/sin are resident full FP32 half-width tables with profile order
    base, compressed. Their row capacity is independent of T and must cover
    all active absolute positions. The encoder gathers token rows at p and
    C2A publication rows at p-1 for completed pairs, identity otherwise, once.
    C1A attention and publication reuse compressed token rows at p, including
    index keys. Shared row buffers remain live through decoder completion.

    The c2a_* and c1a_* metadata address separate compression families. At
    position p, their visible lengths include the current publication and
    equal (p+1)//2 and p+1. Incomplete C2A pairs use write slot -1.
    Page ids and slots are relative to each source's slice of the packed
    cache pools, with BLOCK_SIZE compressed rows per page. Sources within
    one family share a page mapping; the two families may use different
    page ids and table widths. Index and main KV caches share that mapping.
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

    attention_num_tokens is per rank; TP peers supply equal group counts.
    Fused Decode (config.configure(fused_moe=True)) runs EP16 TP1/2/4 with NZ
    routed weights and up to 64 owned rows per rank (including 0 on idle ranks).
    Idle ranks use zero counts, -1 publication slots and empty query ranges;
    they still participate in EP collectives. Each new token starts from its
    embedding and identity pre-mix. After layer 39, final HC collapse and
    RMSNorm feed the TP-sharded LM head and greedy sampler. logit_row_indices
    selects up to MAX_LOGIT_ROWS rank-local rows; -1 produces zero logits and
    sampled ID zero, which the caller ignores, including on idle ranks.
    x_hc/pre_mix retain the final layer state; logits and sampled_ids are outputs.

    Retain cache allocations and page ownership until runtime completion, then
    commit lengths before the next call. Completed forwards clear MoE signals;
    use persistent=True with reset_persistent_windows=False for serialized calls.
    Reset a reused request slot in all C2A sources after its users complete. Restore or reset mutated state before retrying failed
    calls. Engram consumes host lookup rows; vision and DSpark require no inputs here.
    """
    x_hc.bind_dynamic(1, LOCAL_T_DYN)
    pre_mix.bind_dynamic(1, LOCAL_T_DYN)
    window_cache_pool.bind_dynamic(1, FWD_ORI_BLOCKS_DYN)
    window_cache_scale_pool.bind_dynamic(1, FWD_ORI_BLOCKS_DYN)
    compressed_cache_pool.bind_dynamic(1, FWD_CMP_BLOCKS_DYN)
    compressed_cache_scale_pool.bind_dynamic(1, FWD_CMP_BLOCKS_DYN)
    index_cache_pool.bind_dynamic(1, FWD_INDEX_BLOCKS_DYN)
    index_cache_scale_pool.bind_dynamic(1, FWD_INDEX_BLOCKS_DYN)
    state_cache_pool.bind_dynamic(1, FWD_STATE_BLOCKS_DYN)
    c2a_compressed_slots.bind_dynamic(1, T_DYN)
    c1a_compressed_slots.bind_dynamic(1, T_DYN)
    c2a_index_block_table.bind_dynamic(1, B_DYN)
    c2a_index_block_table.bind_dynamic(2, FWD_C2A_TABLE_DYN)
    c1a_index_block_table.bind_dynamic(1, B_DYN)
    c1a_index_block_table.bind_dynamic(2, FWD_C1A_TABLE_DYN)
    position_ids.bind_dynamic(1, T_DYN)
    freqs_cos.bind_dynamic(2, ROPE_ROWS_DYN)
    freqs_sin.bind_dynamic(2, ROPE_ROWS_DYN)
    recv_meta_buffer = pld.alloc_window_buffer([META_ROWS, META_COLS], dtype=pl.INT32)
    recv_x_buffer = pld.alloc_window_buffer([ROUTED_RECV_ROWS, D], dtype=pl.INT8)
    recv_weights_buffer = pld.alloc_window_buffer([ROUTED_RECV_ROWS, AUX_WIDTH], dtype=pl.FP32)
    arrived_buffer = pld.alloc_window_buffer([EP_SIZE, SIGNAL_PAD], dtype=pl.INT32)
    data_arrived_buffer = pld.alloc_window_buffer(
        [EP_SIZE, N_LOCAL_EXPERTS, SIGNAL_PAD], dtype=pl.INT32
    )
    routed_output_buffer = pld.alloc_window_buffer([MOE_TOKENS * TOPK, D], dtype=pl.BF16)
    combine_arrived_buffer = pld.alloc_window_buffer(
        [EP_SIZE, N_LOCAL_EXPERTS, SIGNAL_PAD], dtype=pl.INT32
    )
    output_window_buffer = pld.alloc_window_buffer([DECODE_CAPACITY, ATTN_PARTIAL_WIDTH], dtype=pl.BF16)
    output_arrived_buffer = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    ffn_window_buffer = pld.alloc_window_buffer([DECODE_CAPACITY, D], dtype=pl.BF16)
    ffn_arrived_buffer = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    head_hidden_buffer = pld.alloc_window_buffer([GROUP_LOGIT_ROWS, D], dtype=pl.BF16)
    head_hidden_done_buffer = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    head_logits_buffer = pld.alloc_window_buffer([MAX_LOGIT_ROWS, VOCAB], dtype=pl.FP32)
    head_logits_done_buffer = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    for rank in pl.range(pld.world_size()):
        recv_meta = pld.window(recv_meta_buffer, [META_ROWS, META_COLS], dtype=pl.INT32)
        recv_x = pld.window(recv_x_buffer, [ROUTED_RECV_ROWS, D], dtype=pl.INT8)
        recv_weights = pld.window(recv_weights_buffer, [ROUTED_RECV_ROWS, AUX_WIDTH], dtype=pl.FP32)
        arrived = pld.window(arrived_buffer, [EP_SIZE, SIGNAL_PAD], dtype=pl.INT32)
        data_arrived = pld.window(
            data_arrived_buffer,
            [EP_SIZE, N_LOCAL_EXPERTS, SIGNAL_PAD],
            dtype=pl.INT32,
        )
        routed_output = pld.window(routed_output_buffer, [MOE_TOKENS * TOPK, D], dtype=pl.BF16)
        combine_arrived = pld.window(
            combine_arrived_buffer,
            [EP_SIZE, N_LOCAL_EXPERTS, SIGNAL_PAD],
            dtype=pl.INT32,
        )
        output_window = pld.window(output_window_buffer, [DECODE_CAPACITY, ATTN_PARTIAL_WIDTH], dtype=pl.BF16)
        output_arrived = pld.window(output_arrived_buffer, [TP_SIZE, 1], dtype=pl.INT32)
        ffn_window = pld.window(ffn_window_buffer, [DECODE_CAPACITY, D], dtype=pl.BF16)
        ffn_arrived = pld.window(ffn_arrived_buffer, [TP_SIZE, 1], dtype=pl.INT32)
        head_hidden = pld.window(head_hidden_buffer, [GROUP_LOGIT_ROWS, D], dtype=pl.BF16)
        head_hidden_done = pld.window(head_hidden_done_buffer, [TP_SIZE, 1], dtype=pl.INT32)
        head_logits = pld.window(head_logits_buffer, [MAX_LOGIT_ROWS, VOCAB], dtype=pl.FP32)
        head_logits_done = pld.window(head_logits_done_buffer, [TP_SIZE, 1], dtype=pl.INT32)
        if execute_layers != 0:
            l2_device_step(
                engram_lookup[rank], engram_wkv[rank], engram_weight[rank], engram_rotation[rank],
                x_hc[rank], pre_mix[rank],
                hc_attn_fn[rank], hc_attn_scale[rank], hc_attn_base[rank], attn_norm_weight[rank],
                wq_a[rank], q_norm_weight[rank], wq_b[rank], wkv[rank], kv_norm_weight[rank], attn_sink[rank],
                wo_a[rank], wo_b[rank], swa_wo_a[rank], swa_wo_b[rank],
                freqs_cos[rank], freqs_sin[rank],
                window_slots[rank], window_indices[rank],
                window_cache_pool[rank], window_cache_scale_pool[rank],
                compressed_cache_pool[rank], compressed_cache_scale_pool[rank],
                token_to_req_indices[rank], position_ids[rank],
                index_cache_pool[rank], index_cache_scale_pool[rank],
                c2a_index_block_table[rank], c1a_index_block_table[rank],
                c2a_compressor_wkv[rank], c2a_compressor_wgate[rank], c1a_compressor_wkv[rank],
                query_start_loc[rank], state_block_table[rank], state_cache_pool[rank],
                compressor_norm_weight[rank], c2a_compressed_slots[rank], c1a_compressed_slots[rank],
                index_wk[rank], index_norm_weight[rank], index_wq_b[rank], index_weights_proj[rank],
                hc_ffn_fn[rank], hc_ffn_scale[rank], hc_ffn_base[rank],
                ffn_norm_weight[rank], gate_weight[rank], correction_bias[rank],
                routed_w1[rank], routed_w2[rank], routed_w3[rank],
                shared_w13[rank], shared_w2[rank],
                recv_meta, recv_x, recv_weights, arrived, data_arrived, routed_output, combine_arrived,
                moe_num_tokens, attention_num_tokens, rank,
                wq_a_scale[rank], wq_b_scale[rank], wkv_scale[rank], index_wq_b_scale[rank],
                routed_w1_scale[rank], routed_w2_scale[rank], routed_w3_scale[rank],
                shared_w1_scale[rank], shared_w2_scale[rank], shared_w3_scale[rank],
                final_norm_weight[rank], lm_head_weight[rank], logit_row_indices[rank],
                logits[rank], sampled_ids[rank],
                head_hidden, head_hidden_done, head_logits, head_logits_done,
                output_window, output_arrived,
                ffn_window, ffn_arrived,
                tap_row_indices[rank], target_hidden[rank],
                device=rank,
            )
    return logits, sampled_ids


@pl.jit
def _validate_paged_rows(
    positions: pl.Tensor[[DECODE_CAPACITY], pl.INT32],
    full_table: pl.Tensor[[B_DYN, FWD_C1A_TABLE_DYN], pl.INT32],
    half_table: pl.Tensor[[B_DYN, FWD_C2A_TABLE_DYN], pl.INT32],
    win_slot: pl.Out[pl.Tensor[[DECODE_CAPACITY], pl.INT64]],
    win_indices: pl.Out[pl.Tensor[[DECODE_CAPACITY, BLOCK_SIZE], pl.INT32]],
    full_slot: pl.Out[pl.Tensor[[DECODE_CAPACITY], pl.INT64]],
    half_slot: pl.Out[pl.Tensor[[DECODE_CAPACITY], pl.INT64]],
):
    return single_paged_rows(positions, full_table, half_table, 2, win_slot, win_indices, full_slot, half_slot)


@pl.jit
def _validate_single_row_output(
    hidden: pl.Tensor[[DECODE_CAPACITY, HC_MULT, D], pl.FP32],
    pre_mix: pl.Tensor[[DECODE_CAPACITY, HC_MULT], pl.FP32],
    norm: pl.Tensor[[D], pl.BF16], weight: pl.Tensor[[VOCAB, D], pl.BF16],
    rows: pl.Tensor[[MAX_LOGIT_ROWS], pl.INT32], counts: pl.Tensor[[EP_SIZE], pl.INT32],
    rank: pl.Scalar[pl.INT32],
    logits: pl.InOut[pl.Tensor[[MAX_LOGIT_ROWS, VOCAB], pl.FP32]],
    sampled_ids: pl.InOut[pl.Tensor[[MAX_LOGIT_ROWS, SAMPLED_IDS_PAD], pl.INT32]],
):
    _try_single_row_output(hidden, pre_mix, norm, weight, rows, logits, sampled_ids, rank, counts)
    return logits, sampled_ids


def validate_single_row_output(device, sim):
    import torch
    from golden import ScalarSpec, TensorSpec, run
    from rmsnorm import golden_rms_norm_tiled

    hidden = torch.zeros(DECODE_CAPACITY, HC_MULT, D)
    hidden[0, 2, 17] = 3
    mix = torch.zeros(DECODE_CAPACITY, HC_MULT)
    mix[:, 2] = 1
    norm = torch.ones(D, dtype=torch.bfloat16)
    weight = torch.zeros(VOCAB, D, dtype=torch.bfloat16)
    weight[257, 17] = 1
    rows = torch.full((MAX_LOGIT_ROWS,), -1, dtype=torch.int32)
    rows[0] = 0
    counts = torch.zeros(EP_SIZE, dtype=torch.int32)
    counts[[0, 2, 7, 13]] = 1
    scores = golden_rms_norm_tiled(hidden[:, 2].bfloat16(), norm)
    for rank, active in ((7, True), (8, False), (0, None)):
        if active is None:
            counts.fill_(2)
        def golden(tensors):
            if active is None:
                # The two-rows-per-rank case must leave this B4-only dispatch untouched.
                return
            tensors["logits"].zero_()
            tensors["sampled_ids"].zero_()
            if active:
                tensors["logits"][0, 257] = scores[0, 17]
                tensors["sampled_ids"][0, 0] = 257

        inputs = dict(hidden=hidden, pre_mix=mix, norm=norm, weight=weight, rows=rows, counts=counts)
        specs = [TensorSpec(name, value.shape, value.dtype, init_value=value) for name, value in inputs.items()]
        specs += [ScalarSpec("rank", torch.int32, rank),
                  TensorSpec("logits", [MAX_LOGIT_ROWS, VOCAB], torch.float32, init_value=-13),
                  TensorSpec("sampled_ids", [MAX_LOGIT_ROWS, SAMPLED_IDS_PAD], torch.int32, init_value=-7)]
        result = run(_validate_single_row_output, specs, golden_fn=golden, atol=0, rtol=0,
                     config=dict(backend_type="a2a3", execution_mode=sim, device_id=device))
        if not result.passed:
            raise RuntimeError(result.error)


def validate_decode_capture(directory, devices, *, sim=False):
    """Replay all 40 layers on a saved B4/TP1 input and compare the resulting state, logits and IDs."""
    import contextlib
    import inspect
    from pathlib import Path
    import tempfile
    import torch
    from golden import TensorSpec, run
    from pypto.ir import DistributedConfig

    directory = Path(directory)

    def read(subdir, name, **kwargs):
        return torch.load(directory / subdir / f"{name}.pt", weights_only=True, mmap=True, **kwargs)

    counts = read("in", "moe_num_tokens")
    if (counts.shape != (EP_SIZE,) or not torch.equal(counts, read("in", "attention_num_tokens"))
            or counts.count_nonzero().item() != 4 or not torch.all((counts == 0) | (counts == 1))):
        raise ValueError("Expected four TP1 ranks with one Decode row apiece")
    for name in ("logits", "sampled_ids"):
        if not (directory / "out" / f"{name}.pt").is_file():
            raise ValueError(f"The capture must include reference {name}")

    specs = []
    default_sampling = {
        "sampling_temperatures": torch.zeros((EP_SIZE, MAX_LOGIT_ROWS), dtype=torch.float32),
        "sampling_top_ks": torch.full((EP_SIZE, MAX_LOGIT_ROWS), -1, dtype=torch.int32),
        "sampling_top_ps": torch.ones((EP_SIZE, MAX_LOGIT_ROWS), dtype=torch.float32),
        "sampling_seeds": torch.zeros((EP_SIZE, MAX_LOGIT_ROWS), dtype=torch.int64),
        "sampling_positions": torch.zeros((EP_SIZE, MAX_LOGIT_ROWS), dtype=torch.int32),
    }
    missing_sampling = {}
    for name in inspect.signature(l3_decode_fwd._func).parameters:
        if name == "execute_layers":
            continue
        if (directory / "in" / f"{name}.pt").is_file():
            tensor = read("in", name, map_location="meta")
            specs.append(TensorSpec(name, list(tensor.shape), tensor.dtype))
        elif (directory / "out" / f"{name}.pt").is_file():
            tensor = read("out", name, map_location="meta")
            specs.append(TensorSpec(name, list(tensor.shape), tensor.dtype))
        elif name in default_sampling:
            default = default_sampling[name]
            missing_sampling[name] = default
            specs.append(TensorSpec(name, list(default.shape), default.dtype))
        else:
            raise FileNotFoundError(f"Missing capture tensor {name!r} in {directory}")
    def exact_ids(actual, expected, **kwargs):
        return torch.equal(actual, expected), "sampled token IDs"

    from pypto.runtime import RunConfig

    program = l3_decode_fwd.lower(execute_layers=1, config=RunConfig(platform="a2a3"))
    with contextlib.ExitStack() as stack:
        replay_dir = directory
        if missing_sampling:
            staged = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="decode-capture-replay-")))
            in_dir = staged / "in"
            in_dir.mkdir()
            for src in (directory / "in").iterdir():
                (in_dir / src.name).symlink_to(src.resolve())
            for name, default in missing_sampling.items():
                torch.save(default, in_dir / f"{name}.pt")
            if (directory / "out").is_dir():
                (staged / "out").symlink_to((directory / "out").resolve(), target_is_directory=True)
            replay_dir = staged
        result = run(program, specs, golden_data=str(replay_dir), rtol=0.01, atol=0.003,
                     compare_fn={"sampled_ids": exact_ids},
                     config=dict(backend_type="a2a3", execution_mode=sim,
                                 distributed_config=DistributedConfig(device_ids=devices, num_sub_workers=0)))
    if not result.passed:
        raise RuntimeError(result.error)


if __name__ == "__main__":
    import torch
    from golden import TensorSpec, run

    if args.drafter:
        from dspark_drafter import validate_drafter
        validate_drafter(devices, sim=args.sim)
        raise SystemExit(0)
    if args.golden_data:
        validate_decode_capture(args.golden_data, devices, sim=args.sim)
        raise SystemExit(0)
    positions = torch.full((DECODE_CAPACITY,), -1, dtype=torch.int32)
    positions[:6] = torch.tensor([0, 1, 126, 127, 128, 129])
    full = torch.tensor([[3, 1]], dtype=torch.int32)
    half = torch.tensor([[2]], dtype=torch.int32)

    def golden_rows(tensors):
        for name in ("win_indices", "win_slot", "full_slot", "half_slot"):
            tensors[name].fill_(-1)
        for row, pos in enumerate(positions.tolist()):
            if pos < 0:
                continue
            start = max(0, pos + 1 - BLOCK_SIZE)
            history = torch.arange(start, pos + 1)
            visible = full[0, history // BLOCK_SIZE] * BLOCK_SIZE + history % BLOCK_SIZE
            tensors["win_indices"][row, :len(history)] = visible.int()
            tensors["win_slot"][row] = tensors["full_slot"][row] = visible[-1]
            if pos % 2:
                tensors["half_slot"][row] = half[0, 0] * BLOCK_SIZE + pos // 2

    specs = [TensorSpec(name, list(value.shape), value.dtype, init_value=value)
             for name, value in (("positions", positions), ("full_table", full), ("half_table", half))]
    specs.extend([TensorSpec("win_slot", [DECODE_CAPACITY], torch.int64),
                  TensorSpec("win_indices", [DECODE_CAPACITY, BLOCK_SIZE], torch.int32),
                  TensorSpec("full_slot", [DECODE_CAPACITY], torch.int64),
                  TensorSpec("half_slot", [DECODE_CAPACITY], torch.int64)])
    result = run(_validate_paged_rows, specs, golden_fn=golden_rows, rtol=0, atol=0,
                 config=dict(backend_type=args.platform, execution_mode=args.sim, device_id=devices[0]))
    if not result.passed:
        raise SystemExit(result.error or 1)

    validate_single_row_output(devices[0], args.sim)
