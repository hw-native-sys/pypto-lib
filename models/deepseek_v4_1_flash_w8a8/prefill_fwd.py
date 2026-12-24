# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""Compose the forty-layer W8A8 A3 prefill with TP4 heads and EP16 experts."""

import argparse

import pypto.language as pl
import pypto.language.distributed as pld

from compressor import STATE_WIDTH
from config import (
    B_DYN, CMP_BLOCKS_DYN, COMPRESSED_CACHE_GROUP, INDEX_BLOCKS_DYN, INDEX_CACHE_GROUP, INDEX_POOL_BLOCKS_DYN,
    ORI_BLOCKS_DYN, PREFILL_MAX_TOKENS, Q_START_DYN, QA_KV_DTYPE, ROUTE_T_DYN, ROUTED_DOWN_K, ROUTED_DOWN_N,
    ROUTED_LAYOUT, ROUTED_UP_K, ROUTED_UP_N, STATE_BLOCKS_DYN, STATE_CAPACITY, T_DYN, TP_SIZE, WINDOW_CACHE_GROUP,
    ENGRAM_STORAGE, FLASH as M,
)
import config as C
from dspark_context import TAP_ROWS_DYN, TAP_WIDTH, capture_tap
from engram import (
    DICT_ROWS_PER_TOKEN, ENGRAM_K, KV_OUT, HEAD_DIM as ENGRAM_WIDTH, N_HASH_COLS as ENGRAM_HEADS,
    prefill_engram_from_rows, restore_wave,
)
from hc import hc_head, hc_post, hc_pre_prefill, zero_bf16_padding
from input_pack import HIDDEN_TILE, VOCAB_DYN, gather_rows, pack_x_hc, prepare_compressed_lens
from lm_head import GROUP_LOGIT_ROWS, prefill_final_output
from moe import (
    EPLB_ABI_VERSION as EPLB_ABI_VERSION, EPLB_BANK_ROWS, EPLB_ENABLED, EPLB_LAYERS,
    N_EXPERTS_GLOBAL, N_LOCAL as N_LOCAL, N_RANKS,
)
from prefill_moe import (
    AUX_WIDTH, META_SLOTS, SIGNAL_PAD, clear_moe_signals, moe_sublayer, prefill_ffn_restore, prepare_prefill_routes,
)
from o_proj import (
    ATTN_PARTIAL_WIDTH, prefill_o_proj_nz as o_proj, prefill_tp_output_all_reduce, retire_prefill_signals,
)
from prefill_c1a_full import prefill_publish_decoder
from prefill_c1a_reindex import prefill_c1a_reindex_select
from prefill_c1a_reuse import prefill_c1a_attend_body
from prefill_c2a_full import prefill_c2a_attend_body, prefill_c2a_full_select_and_publish
from prefill_indexer import published_pool_covers_history
from prefill_swa import prefill_swa_attend_body
from qkv_proj_rope import ROPE_ROWS_DYN, kv_proj_rope, materialize_rope_rows, prepare_qkv_input, q_proj_rope
from rmsnorm import prefill_rms_norm
from sparse_attention import prefill_directory_storage, prefill_publish_window, reuse_prefill_kv

CAPACITY = C.PREFILL_MAX_TOKENS
MOE_TOKENS = 2048
RANKS = C.EP_SIZE
D = M.hidden_size
HC_MULT = M.hc_mult
VOCAB = M.vocab_size
VOCAB_PER_TP = VOCAB // C.TP_SIZE
BANKS = pl.dynamic("V41_PREFILL_HISTORY_BANKS")
PAGES = pl.dynamic("V41_PREFILL_HISTORY_PAGES")
WINDOW_PAGES = pl.dynamic("V41_PREFILL_WINDOW_PAGES")
C2A_TABLE_DYN = pl.dynamic("V41_PREFILL_C2A_TABLE")
C1A_TABLE_DYN = pl.dynamic("V41_PREFILL_C1A_TABLE")
LOCAL_EXPERTS = C.N_LOCAL_EXPERTS
N_LAYERS = M.num_hidden_layers
C2A_SOURCE_COUNT = sum(M.compress_ratios[source] == 2 for source in M.kv_source_layer_ids)
KV_SOURCE_COUNT = len(M.kv_source_layer_ids)
INDEX_SOURCE_COUNT = len(M.index_source_layer_ids)
MX_GROUP = M.weight_block_size[0]
HC_DIM = M.hc_dim
HEAD_DIM = M.head_dim
INDEX_DIM = M.index_head_dim
INDEX_H = M.index_n_heads
INDEX_TOPK = M.index_topk
MOE_ROUNDS = (CAPACITY + MOE_TOKENS * TP_SIZE - 1) // (MOE_TOKENS * TP_SIZE)
LOCAL_MOE_ROWS = MOE_ROUNDS * MOE_TOKENS
LOCAL_H = M.num_attention_heads // C.TP_SIZE
LOCAL_O_GROUPS = M.o_groups // C.TP_SIZE
LOCAL_O_WIDTH = LOCAL_O_GROUPS * M.o_lora_rank
MIX_HC = M.mix_hc
MOE_INTER = M.moe_intermediate_size
N_EXPERTS = N_EXPERTS_GLOBAL
O_GROUP_IN = M.num_attention_heads * M.head_dim // M.o_groups
O_LORA = M.o_lora_rank
Q_LORA = M.q_lora_rank
TOPK = M.num_experts_per_tok
ROUTE_WIDTH = 8
ROUTED_RECV_ROWS = RANKS * MOE_TOKENS * TOPK

ROPE_DIM = M.qk_rope_head_dim


@pl.jit.inline(auto_scope=False)
def _history_bank(pool: pl.Tensor, slot: pl.Scalar[pl.INDEX], pages: pl.Scalar[pl.INDEX], width: pl.constexpr):
    """View the C2A bank or the contiguous C1A suffix without copying rows."""
    stride = pl.tensor.dim(pool, 1)
    total_pages = pl.tensor.dim(pool, 0) * stride
    flat = pl.reshape(pool, [total_pages, 128, 1, width])
    return pl.slice(flat, [pages, 128, 1, width], [slot * stride, 0, 0, 0])


@pl.jit.inline
def _hidden_slot(
    boundary: pl.Scalar[pl.INDEX], first_layer: pl.Scalar[pl.INT32],
    stage_layer: pl.Scalar[pl.INDEX], capacity: pl.constexpr,
):
    """Row offset of a layer boundary in the producing or consuming stage."""
    slot = (boundary - first_layer) % 2
    if stage_layer >= 20 and first_layer <= 20:
        slot = 2 - boundary % 2
    return slot * capacity


@pl.jit.inline
def _capture_layer_tap(hidden: pl.Tensor, rows: pl.Tensor, target: pl.Tensor, layer: pl.Scalar[pl.INDEX]):
    if layer >= 37 and layer <= 39:
        capture_tap(hidden, rows, target, layer - 37)
    return target


@pl.jit
def _validate_layer_taps(
    hidden: pl.Tensor[[3, 4, HC_MULT, D], pl.FP32],
    rows: pl.Tensor[[2], pl.INT32],
    target: pl.InOut[pl.Tensor[[2, TAP_WIDTH], pl.BF16]],
):
    for slot in pl.range(3):
        _capture_layer_tap(hidden[slot], rows, target, slot + 37)
    return target


@pl.jit
def _validate_decoder_replay(
    row_ids: pl.Tensor[[16], pl.INT32],
    first_layer: pl.Scalar[pl.INT32],
    slots: pl.InOut[pl.Tensor[[48, 32], pl.FP32]],
    output: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
):
    encoder = _hidden_slot(20, first_layer, 19, 16)
    decoder = _hidden_slot(20, first_layer, 20, 16)
    source = pl.slice(slots, [16, 32], [encoder, 0])
    target = pl.slice(slots, [16, 32], [decoder, 0])
    ready = pl.system.task_dummy(deps=[])
    gather_rows(source, row_ids, target, ready, 32)
    with pl.at(level=pl.Level.CORE_GROUP):
        output[:, :] = target[:, :]
    return slots, output


def validate_decoder_replay(device, *, sim=False):
    """Compare the production slot selection and replay gather with independent CPU indexing."""
    import torch
    from golden import ScalarSpec, TensorSpec, run

    rows = torch.tensor([1, 0, 1, -1, *range(15, 3, -1)], dtype=torch.int32)
    slots = torch.arange(48 * 32, dtype=torch.float32).reshape(48, 32)
    for start, source_base in ((0, 0), (19, 16), (20, 0)):
        expected = slots[source_base + rows.clamp_min(0).long()].clone()
        expected[rows < 0] = 0

        def golden(tensors):
            tensors["output"].copy_(expected)
            tensors["slots"][32:].copy_(expected)

        result = run(fn=_validate_decoder_replay, specs=[
            TensorSpec("row_ids", [16], torch.int32, init_value=rows),
            ScalarSpec("first_layer", torch.int32, start),
            TensorSpec("slots", [48, 32], torch.float32, init_value=slots.clone()),
            TensorSpec("output", [16, 32], torch.float32),
        ], golden_fn=golden, config=dict(backend_type="a2a3", execution_mode=sim, device_id=device),
            rtol=0.0, atol=0.0)
        if not result.passed:
            raise SystemExit(result.error or 1)


@pl.jit.inline(auto_scope=False)
def _shared_prefill_prefix(starts: pl.Tensor[[Q_START_DYN], pl.INT32], logical_rows: pl.Scalar[pl.INDEX]):
    # Single-slot dispatches use the whole-batch path. Packed chunks are length-sorted.
    slots = pl.tensor.dim(starts, 0) - 1
    prefix = pl.cast(-1, pl.INT32)
    if slots > 1:
        prefix = pl.cast(0, pl.INT32)
        for slot in pl.range(slots):
            start = pl.read(starts, [slot])
            end = pl.read(starts, [slot + 1])
            use_shared = reuse_prefill_kv(logical_rows, end - start)
            if use_shared:
                prefix = end
    return prefix


PACKED_ATTN_ROWS = pl.dynamic("V41_PACKED_ATTN_ROWS")


@pl.jit.inline(auto_scope=False)
def prefill_attention(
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
    compressed_cache_scale: pl.Tensor[[CMP_BLOCKS_DYN, 128, 1, HEAD_DIM // COMPRESSED_CACHE_GROUP], pl.BF16],
    token_to_req_indices: pl.Tensor[[T_DYN], pl.INT32],
    c2a_compressed_lens: pl.Tensor[[T_DYN], pl.INT32],
    c1a_compressed_lens: pl.Tensor[[T_DYN], pl.INT32],
    index_cache: pl.Tensor[[INDEX_BLOCKS_DYN, 128, 1, INDEX_DIM // 2], pl.UINT8],
    index_cache_scale: pl.Tensor[[INDEX_BLOCKS_DYN, 128, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.UINT8],
    c2a_index_block_table: pl.Tensor[[B_DYN, C2A_TABLE_DYN], pl.INT32],
    c1a_index_block_table: pl.Tensor[[B_DYN, C1A_TABLE_DYN], pl.INT32],
    position_ids: pl.Tensor[[T_DYN], pl.INT32],
    compressed_rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    compressed_rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    compressor_wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.ND],
    compressor_wgate: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.ND],
    query_start_loc: pl.Tensor[[Q_START_DYN], pl.INT32],
    state_block_table: pl.Tensor[[B_DYN, 1], pl.INT32],
    state_cache: pl.Tensor[[STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32],
    compressor_norm_weight: pl.Tensor[[HEAD_DIM], pl.BF16],
    c2a_compressed_slots: pl.Tensor[[T_DYN], pl.INT64],
    index_wk: pl.Tensor[[HEAD_DIM, INDEX_DIM], pl.BF16, pl.ND],
    index_norm_weight: pl.Tensor[[INDEX_DIM], pl.BF16],
    index_wq_b: pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.INT8, pl.ND],
    index_wq_b_scale: pl.Tensor[[1, INDEX_H * INDEX_DIM], pl.FP32, pl.ND],
    index_weights_proj: pl.Tensor[[D, INDEX_H], pl.BF16, pl.ND],
    pool_block_ids: pl.Tensor[[T_DYN, INDEX_POOL_BLOCKS_DYN], pl.INT32],
    pool_block_counts: pl.Tensor[[T_DYN], pl.INT32],
    topk_indices: pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32],
    output_window: pld.DistributedTensor[[PREFILL_MAX_TOKENS, ATTN_PARTIAL_WIDTH], pl.BF16],
    output_arrived: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    output: pl.Tensor[[PACKED_ATTN_ROWS, D], pl.BF16],
    group_base: pl.Scalar[pl.INT32],
    tp_rank: pl.Scalar[pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
    attention_epoch: pl.Scalar[pl.INT32],
    mode: pl.Scalar[pl.INT32],
    shared_prefix: pl.Scalar[pl.INT32],
    page_storage: pl.Tensor,
    refresh_pages: pl.Scalar[pl.INT32],
):
    tokens = pl.tensor.dim(x, 0)
    partial = pl.create_tensor([tokens, ATTN_PARTIAL_WIDTH], dtype=pl.BF16)
    cache_ready_buf = pl.array.create(1, pl.TASK_ID)
    if mode <= 2:
        with pl.at(
            level=pl.Level.CORE_GROUP, name_hint="prefill_previous_epoch", allow_early_resolve=False
        ) as prev_epoch:
            for peer in pl.range(TP_SIZE):
                pld.system.wait(
                    output_arrived, offsets=[peer, 0], expected=(attention_epoch - 1) * 2,
                    cmp=pld.WaitCmp.Ge,
                )
        cache_ready_buf[0] = prev_epoch
    else:
        cache_ready_buf[0] = pl.system.task_dummy(deps=[])
    cache_ready = cache_ready_buf[0]

    # Hoist shared QKV projection, RoPE, and window cache publish across all 6 attention modes.
    kv_projection = pl.create_tensor([tokens, HEAD_DIM], dtype=pl.BF16)
    if mode == 0:
        begin_workers = pl.max(1, pl.min(num_tokens, pl.system.available_aiv_count()))
        with pl.spmd(begin_workers, name_hint="prefill_swa_begin", deps=[cache_ready]):
            worker = pl.tile.get_block_idx()
            for row in pl.range(worker, num_tokens, begin_workers):
                kv_projection[row : row + 1, :] = pl.full([1, HEAD_DIM], dtype=pl.BF16, value=0.0)
    query_latent = pl.create_tensor([tokens, Q_LORA], dtype=pl.BF16)
    query = pl.create_tensor([tokens, LOCAL_H * HEAD_DIM], dtype=pl.BF16)
    window_kv = pl.create_tensor([tokens, HEAD_DIM], dtype=pl.BF16)
    proj_payload, proj_scales = prepare_qkv_input(x, wq_a_scale, num_tokens)
    _, query, qb_payload, qb_scales = q_proj_rope(
        proj_payload, proj_scales,
        wq_a, wq_a_scale, q_norm_weight,
        wq_b, wq_b_scale,
        rope_cos, rope_sin,
        query_latent, query,
        num_tokens,
    )
    kv_proj_rope(
        proj_payload, proj_scales,
        wkv, wkv_scale, kv_norm_weight,
        rope_cos, rope_sin,
        kv_projection, window_kv,
        num_tokens,
    )
    window_ready = prefill_publish_window(
        window_kv, window_slots, window_cache, window_cache_scale, num_tokens, cache_ready,
    )

    attended = pl.create_tensor([tokens, LOCAL_H * HEAD_DIM], dtype=pl.BF16)
    if mode == 0:
        prefill_swa_attend_body(
            query, window_cache, window_cache_scale, window_indices, attn_sink, attended, num_tokens, window_ready,
        )
    else:
        attention_ready_buf = pl.array.create(1, pl.TASK_ID)
        attention_ready_buf[0] = window_ready
        if mode == 1:
            attention_ready_buf[0] = prefill_c2a_full_select_and_publish(
                x, qb_payload, qb_scales, token_to_req_indices, c2a_compressed_lens,
                compressed_cache, compressed_cache_scale, index_cache, index_cache_scale, c2a_index_block_table,
                position_ids, rope_cos, rope_sin, compressed_rope_cos, compressed_rope_sin,
                compressor_wkv, compressor_wgate, query_start_loc, state_block_table, state_cache,
                compressor_norm_weight, c2a_compressed_slots, index_wk, index_norm_weight,
                index_wq_b, index_wq_b_scale, index_weights_proj, topk_indices,
                num_tokens, window_ready, cache_ready, max_tokens=CAPACITY,
            )
        elif mode == 3:
            attention_ready_buf[0] = prefill_c1a_reindex_select(
                x, qb_payload, qb_scales, token_to_req_indices, c1a_compressed_lens,
                index_cache, index_cache_scale, c1a_index_block_table,
                rope_cos, rope_sin, index_wq_b, index_wq_b_scale, index_weights_proj,
                pool_block_ids, pool_block_counts, topk_indices, num_tokens,
                window_ready, cache_ready, pool=False, max_tokens=CAPACITY,
            )
        elif mode == 4:
            attention_ready_buf[0] = prefill_c1a_reindex_select(
                x, qb_payload, qb_scales, token_to_req_indices, c1a_compressed_lens,
                index_cache, index_cache_scale, c1a_index_block_table,
                rope_cos, rope_sin, index_wq_b, index_wq_b_scale, index_weights_proj,
                pool_block_ids, pool_block_counts, topk_indices, num_tokens,
                window_ready, cache_ready, pool=True, max_tokens=CAPACITY,
            )
        attention_ready = attention_ready_buf[0]
        if mode <= 2:
            prefill_c2a_attend_body(
                query, window_indices, window_cache, window_cache_scale, topk_indices,
                compressed_cache, compressed_cache_scale, attn_sink, attended, num_tokens, attention_ready,
                page_storage, shared_prefix, refresh_pages,
            )
        else:
            prefill_c1a_attend_body(
                query, window_indices, window_cache, window_cache_scale, topk_indices,
                compressed_cache, compressed_cache_scale, attn_sink, attended, num_tokens, attention_ready,
                page_storage, shared_prefix, refresh_pages,
            )

    o_proj(attended, wo_a, wo_b, rope_cos, rope_sin, partial, num_tokens)
    prefill_tp_output_all_reduce(
        partial, output_window, output_arrived, output,
        group_base, tp_rank, num_tokens, attention_epoch, owner_rows=False,
    )
    return output


@pl.jit.inline(auto_scope=False)
def _mhc_rows(
    active: pl.Scalar[pl.INT32],
    capacity: pl.Scalar[pl.INDEX],
):
    # Include a padding row for the empty MoE round's coefficient template.
    # Keep tile stores aligned even when a packed request ends mid-tile.
    return pl.min(capacity, ((active + 16) // 16) * 16)


@pl.jit.inline(auto_scope=False)
def _packed_hc_pre(
    hidden: pl.Tensor,
    incoming: pl.Tensor,
    fn: pl.Tensor,
    scale: pl.Tensor,
    base: pl.Tensor,
    collapsed: pl.Tensor,
    next_mix: pl.Tensor,
    post: pl.Tensor,
    residual: pl.Tensor,
    rows: pl.Scalar[pl.INDEX],
    deps: pl.Array[1, pl.TASK_ID],
):
    return hc_pre_prefill(
        pl.slice(hidden, [rows, HC_MULT, D], [0, 0, 0]),
        pl.slice(incoming, [rows, HC_MULT], [0, 0]), fn, scale, base,
        pl.slice(collapsed, [rows, D], [0, 0]),
        pl.slice(next_mix, [rows, HC_MULT], [0, 0]),
        pl.slice(post, [rows, HC_MULT], [0, 0]),
        pl.slice(residual, [rows, HC_MULT, HC_MULT], [0, 0, 0]), deps,
    )


@pl.jit.inline(auto_scope=False)
def _fill_packed_mix_tail(
    mix: pl.Tensor,
    rows: pl.Scalar[pl.INDEX],
    ready: pl.Scalar[pl.TASK_ID],
):
    capacity = pl.tensor.dim(mix, 0)
    if rows < capacity:
        blocks = (capacity - rows) // 16
        workers = pl.min(blocks, pl.system.available_aiv_count())
        with pl.spmd(workers, name_hint="prefill_mix_padding", deps=[ready]):
            worker = pl.tile.get_block_idx()
            seed = pl.load(mix, [rows - 1, 0], [1, 8], valid_shape=[1, HC_MULT])
            tile = pl.col_expand(pl.tile.create([16, 8], dtype=pl.FP32), pl.set_validshape(seed, 1, 8))
            for block in pl.range(worker, blocks, workers):
                pl.store(pl.set_validshape(tile, 16, HC_MULT), [rows + block * 16, 0], mix)


@pl.jit.inline(auto_scope=False)
def _pad_moe_round_output(output_flat: pl.Tensor, next_pre_mix: pl.Tensor, begin: pl.Scalar[pl.INDEX],
                          physical_rows: pl.Scalar[pl.INDEX], active: pl.Scalar[pl.INDEX],
                          completed: pl.Scalar[pl.TASK_ID]):
    """Clear inactive residuals and preserve the empty slab's first 16 pre-mix rows."""
    pad_rows = physical_rows - active
    blocks = (pad_rows + 3) // 4 * (HC_DIM // 1024)
    workers = pl.min(blocks, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="moe_round_padding", deps=[completed]) as padded:
        worker = pl.tile.get_block_idx()
        for block in pl.range(worker, blocks, workers):
            offset = block // (HC_DIM // 1024) * 4
            column = block % (HC_DIM // 1024) * 1024
            zeros = pl.tile.full([4, 1024], dtype=pl.FP32, value=0.0)
            pl.store(pl.set_validshape(zeros, pl.min(4, pad_rows - offset), 1024),
                     [begin + active + offset, column], output_flat)
        # The layer-wide mHC pre owns the mix for every row of a nonempty slab.
        if active == 0:
            for tile in pl.range(worker + 1, physical_rows // 16, workers):
                mix = pl.load(next_pre_mix, [begin, 0], [1, 8], valid_shape=[1, HC_MULT])
                mix = pl.set_validshape(mix, 1, 8)
                target = pl.tile.create([16, 8], dtype=pl.FP32)
                mixes = pl.col_expand(target, mix)
                pl.store(pl.set_validshape(mixes, 16, HC_MULT), [begin + tile * 16, 0], next_pre_mix)
    return padded


@pl.jit.inline(auto_scope=False)
def _prefill_moe(
    x_hc: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    pre_mix: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    hc_ffn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[3], pl.FP32],
    hc_ffn_base: pl.Tensor[[MIX_HC], pl.FP32],
    norm_weight: pl.Tensor[[D], pl.BF16],
    gate_weight: pl.Tensor[[N_EXPERTS, D], pl.FP32],
    correction_bias: pl.Tensor[[N_EXPERTS], pl.FP32],
    routed_w1: pl.Tensor[[LOCAL_EXPERTS, ROUTED_UP_K, ROUTED_UP_N], pl.INT8, ROUTED_LAYOUT],
    routed_w1_scale: pl.Tensor[
        [LOCAL_EXPERTS * (1), MOE_INTER],
        pl.FP32,
        pl.ND,
    ],
    routed_w2: pl.Tensor[[LOCAL_EXPERTS, ROUTED_DOWN_K, ROUTED_DOWN_N], pl.INT8, ROUTED_LAYOUT],
    routed_w2_scale: pl.Tensor[
        [LOCAL_EXPERTS * (1), D],
        pl.FP32,
        pl.ND,
    ],
    routed_w3: pl.Tensor[[LOCAL_EXPERTS, ROUTED_UP_K, ROUTED_UP_N], pl.INT8, ROUTED_LAYOUT],
    routed_w3_scale: pl.Tensor[
        [LOCAL_EXPERTS * (1), MOE_INTER],
        pl.FP32,
        pl.ND,
    ],

    shared_w13: pl.Tensor[[D, 2 * MOE_INTER], pl.INT8, pl.NZ],
    shared_w1_scale: pl.Tensor[
        [1, MOE_INTER], pl.FP32, pl.ND
    ],
    shared_w2: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ],
    shared_w2_scale: pl.Tensor[
        [1, D], pl.FP32, pl.ND
    ],
    shared_w3_scale: pl.Tensor[
        [1, MOE_INTER], pl.FP32, pl.ND
    ],
    next_pre_mix: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    x_next: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    recv_meta: pld.DistributedTensor[[RANKS, META_SLOTS], pl.INT32],
    recv_x: pld.DistributedTensor[[ROUTED_RECV_ROWS, D], pl.INT8],
    recv_weights: pld.DistributedTensor[
        [ROUTED_RECV_ROWS, AUX_WIDTH], pl.FP32
    ],
    arrived: pld.DistributedTensor[[RANKS, SIGNAL_PAD], pl.INT32],
    data_arrived: pld.DistributedTensor[
        [RANKS, LOCAL_EXPERTS, SIGNAL_PAD], pl.INT32
    ],
    routed_output: pld.DistributedTensor[[ROUTE_T_DYN, D], pl.BF16],
    combine_arrived: pld.DistributedTensor[
        [RANKS, LOCAL_EXPERTS, SIGNAL_PAD], pl.INT32
    ],
    slab_mixed: pl.Tensor[[MOE_TOKENS * TP_SIZE, D], pl.BF16],
    ffn_input_rows: pl.Tensor[[T_DYN, D], pl.BF16],
    ffn_post_rows: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    ffn_residual_rows: pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32],
    statistics: pl.Tensor[[MOE_ROUNDS, 3], pl.INT32],
    gate_inputs: pl.Tensor[[LOCAL_MOE_ROWS, D], pl.BF16],
    owner_payload: pl.Tensor[[LOCAL_MOE_ROWS, D], pl.INT8],
    owner_scales: pl.Tensor[[LOCAL_MOE_ROWS, 1], pl.FP32],
    gate_indices: pl.Tensor[[LOCAL_MOE_ROWS, ROUTE_WIDTH], pl.INT32],
    gate_weights: pl.Tensor[[LOCAL_MOE_ROWS, ROUTE_WIDTH], pl.FP32],
    reuse_ready: pl.Scalar[pl.TASK_ID],
    num_tokens: pl.Scalar[pl.INT32],
    padding_limit: pl.Scalar[pl.INDEX],
    ep_rank: pl.Scalar[pl.INT32],
    moe_epoch: pl.Scalar[pl.INT32],
    ffn_window: pld.DistributedTensor[[C.PREFILL_MAX_TOKENS, D], pl.BF16],
    ffn_arrived: pld.DistributedTensor[[C.TP_SIZE, 1], pl.INT32],
    layer_id: pl.Scalar[pl.INT32],
    eplb_mapping: pl.Tensor[[EPLB_BANK_ROWS, N_RANKS], pl.INT32],
    eplb_replicas: pl.Tensor[[EPLB_BANK_ROWS], pl.INT32],
    eplb_load: pl.Tensor[[EPLB_LAYERS, META_SLOTS], pl.INT32],
    eplb_control: pl.Tensor[[2], pl.INT32],
):
    """Execute one interleaved TP slab per EP round."""
    capacity = pl.tensor.dim(x_hc, 0)
    output_flat = pl.reshape(x_next, [capacity, HC_DIM])
    # The previous layer's final MoE round fences reuse of the shared mHC rows.
    completion = pl.array.create(1, pl.TASK_ID)
    completion[0] = reuse_ready
    work_rows = _mhc_rows(num_tokens, capacity)
    mix_ready = _packed_hc_pre(
        x_hc, pre_mix, hc_ffn_fn, hc_ffn_scale, hc_ffn_base,
        ffn_input_rows, next_pre_mix, ffn_post_rows, ffn_residual_rows, work_rows, completion,
    )
    _fill_packed_mix_tail(next_pre_mix, work_rows, mix_ready)
    round_tokens = MOE_TOKENS * TP_SIZE
    rounds = (CAPACITY + round_tokens - 1) // round_tokens
    with pl.scope():
        prepare_prefill_routes(
            ffn_input_rows, norm_weight, gate_weight, correction_bias,
            gate_inputs, owner_payload, owner_scales, gate_indices, gate_weights,
            num_tokens, ep_rank % TP_SIZE, LOCAL_MOE_ROWS, local_experts=LOCAL_EXPERTS, top_k=TOPK,
            logical_experts=N_EXPERTS,
        )
    for round_id in pl.range(rounds):
        with pl.scope():
            begin = round_id * round_tokens
            physical_rows = pl.min(round_tokens, capacity - begin)
            active = pl.max(0, pl.min(round_tokens, num_tokens - begin))
            # EP handles remote routes even for an empty source. The TP completion
            # anchor needs one addressable row; all other local rows follow active.
            rows = pl.max(1, active)
            # Empty EP sources still rendezvous. Supply the initialized padding
            # row to their one-row post, keeping destinations and epochs intact.
            source_begin = pl.min(begin, work_rows - 1)
            round_hidden = pl.slice(x_hc, [rows, HC_MULT, D], [source_begin, 0, 0])
            round_pre = pl.slice(pre_mix, [rows, HC_MULT], [source_begin, 0])
            round_output = pl.slice(x_next, [rows, HC_MULT, D], [begin, 0, 0])
            round_next = pl.slice(next_pre_mix, [rows, HC_MULT], [begin, 0])
            round_mixed = pl.slice(slab_mixed, [rows, D], [0, 0])
            post = pl.slice(ffn_post_rows, [rows, HC_MULT], [source_begin, 0])
            residual = pl.slice(ffn_residual_rows, [rows, HC_MULT, HC_MULT], [source_begin, 0, 0])
            ffn_input = pl.slice(ffn_input_rows, [rows, D], [source_begin, 0])
            owned = pl.create_tensor([rows, D], dtype=pl.BF16)
            epoch = (moe_epoch - 1) * rounds + round_id + 1
            route_offset = round_id * MOE_TOKENS
            local_gate_inputs = pl.slice(gate_inputs, [MOE_TOKENS, D], [route_offset, 0])
            local_gate_indices = pl.slice(gate_indices, [MOE_TOKENS, ROUTE_WIDTH], [route_offset, 0])
            local_gate_weights = pl.slice(gate_weights, [MOE_TOKENS, ROUTE_WIDTH], [route_offset, 0])
            local_payload = pl.slice(owner_payload, [MOE_TOKENS, D], [route_offset, 0])
            scale_rows = owner_scales[route_offset : route_offset + MOE_TOKENS, :]
            local_scales = pl.reshape(scale_rows, [1, MOE_TOKENS])
            owned_result, round_counts = moe_sublayer(
                round_hidden, round_pre, hc_ffn_fn, hc_ffn_scale, hc_ffn_base, norm_weight,
                gate_weight, correction_bias,
                routed_w1, routed_w1_scale, routed_w2, routed_w2_scale, routed_w3, routed_w3_scale,
                 shared_w13, shared_w1_scale, shared_w2, shared_w2_scale, shared_w3_scale,
                recv_meta, recv_x, recv_weights, arrived, data_arrived,
                routed_output, combine_arrived, ffn_input, owned, round_next, post, residual,
                local_gate_inputs, local_gate_indices, local_gate_weights,
                active, ep_rank, ep_rank % TP_SIZE, epoch, completion, completion, True, True, MOE_TOKENS,
                local_payload, local_scales, pl.const(0, pl.INDEX), False, False, pl.const(0, pl.INDEX),
                local_experts=LOCAL_EXPERTS, top_k=TOPK, logical_experts=N_EXPERTS, meta_cols=META_SLOTS,
                enable_eplb=EPLB_ENABLED, eplb_mapping=eplb_mapping, eplb_replicas=eplb_replicas,
                eplb_load=eplb_load, eplb_control=eplb_control,
                eplb_layer=layer_id, eplb_wave=pl.cast(round_id, pl.INT32),
            )
            with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_moe_counts") as counts_ready:
                for counter in pl.range(3):
                    value = pl.read(round_counts, [counter])
                    pl.write(statistics, [round_id, counter], value)
            if TP_SIZE == 1:
                # All rows already belong to this rank. Fence EP release before
                # consuming combine output or advancing an empty slab.
                if active > 0:
                    post_deps = pl.array.create(2, pl.TASK_ID)
                    post_deps[0] = counts_ready
                    hc_post(owned_result, round_hidden, post, residual, round_output, post_deps, True)
                else:
                    with pl.at(level=pl.Level.CORE_GROUP, name_hint="moe_empty_post", deps=[counts_ready]):
                        pl.write(round_output, [0, 0, 0], 0.0)
            else:
                prefill_ffn_restore(
                    round_hidden, owned, post, residual, ffn_window, ffn_arrived,
                    round_mixed, round_output, ep_rank // TP_SIZE * TP_SIZE, ep_rank % TP_SIZE, active, epoch,
                    prefill=True, local_b4=False,
                )
            with pl.at(level=pl.Level.CORE_GROUP, name_hint="moe_round_complete") as completed:
                hidden_anchor = pl.read(round_output, [0, 0, 0])
                pl.write(round_output, [0, 0, 0], hidden_anchor)
                pre_anchor = pl.read(round_next, [0, 0])
                pl.write(round_next, [0, 0], pre_anchor)
            completion[0] = completed
            # Other ranks may send work even when this slab owns no tokens.
            # Limit only local scratch initialization, after the TP/EP fence.
            visible_rows = pl.min(physical_rows, padding_limit - begin)
            if active < visible_rows:
                completion[0] = _pad_moe_round_output(
                    output_flat, next_pre_mix, begin, visible_rows, active, completed,
                )
    return completion[0]


@pl.jit(auto_scope=False)
def l2_prefill_fwd(
    embedding: pl.Tensor[[VOCAB_DYN, D], pl.BF16],
    engram_unique: pl.Tensor[[CAPACITY * DICT_ROWS_PER_TOKEN, ENGRAM_WIDTH], pl.BF16],
    engram_inverse: pl.Tensor[[1 + 2 * CAPACITY * ENGRAM_HEADS], pl.INT32],
    engram_wkv: pl.Tensor[[2, ENGRAM_K, KV_OUT], pl.BF16, pl.NZ],
    engram_weight: pl.Tensor[[2, HC_MULT, D], pl.FP32],
    engram_rotation: pl.Tensor[[D // 32, 32, 32], pl.FP32],
    embedding_ids: pl.Tensor[[CAPACITY], pl.INT64],
    initial_pre: pl.Tensor[[CAPACITY, HC_MULT], pl.FP32],
    identity_rows: pl.Tensor[[CAPACITY], pl.INT32],
    hc_attn_fn: pl.Tensor[[N_LAYERS * MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[N_LAYERS * 3], pl.FP32],
    hc_attn_base: pl.Tensor[[N_LAYERS * MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[N_LAYERS * D], pl.BF16],
    wq_a: pl.Tensor[[N_LAYERS, D, Q_LORA], QA_KV_DTYPE, pl.NZ],
    wq_a_scale: pl.Tensor[[N_LAYERS * (1), Q_LORA], pl.FP32],
    q_norm_weight: pl.Tensor[[N_LAYERS * Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[N_LAYERS, Q_LORA, LOCAL_H * HEAD_DIM], pl.INT8, pl.NZ],
    wq_b_scale: pl.Tensor[[N_LAYERS * (1), LOCAL_H * HEAD_DIM], pl.FP32],
    wkv: pl.Tensor[[N_LAYERS, D, HEAD_DIM], QA_KV_DTYPE, pl.NZ],
    wkv_scale: pl.Tensor[[N_LAYERS * (1), HEAD_DIM], pl.FP32],
    kv_norm_weight: pl.Tensor[[N_LAYERS * HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[N_LAYERS * LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[N_LAYERS * LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], pl.BF16, pl.NZ],
    wo_b: pl.Tensor[[N_LAYERS, LOCAL_O_WIDTH, D], pl.BF16, pl.NZ],
    c2a_compressor_wkv: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.ND],
    c2a_compressor_wgate: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.ND],
    c1a_compressor_wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.ND],
    compressor_norm_weight: pl.Tensor[[KV_SOURCE_COUNT * HEAD_DIM], pl.BF16],
    index_wk: pl.Tensor[[INDEX_SOURCE_COUNT, HEAD_DIM, INDEX_DIM], pl.BF16, pl.ND],
    index_norm_weight: pl.Tensor[[INDEX_SOURCE_COUNT * INDEX_DIM], pl.BF16],
    index_wq_b: pl.Tensor[[INDEX_SOURCE_COUNT, Q_LORA, INDEX_H * INDEX_DIM], pl.INT8, pl.ND],
    index_wq_b_scale: pl.Tensor[[INDEX_SOURCE_COUNT * (1), INDEX_H * INDEX_DIM], pl.FP32],
    index_weights_proj: pl.Tensor[[INDEX_SOURCE_COUNT, D, INDEX_H], pl.BF16, pl.ND],
    hc_ffn_fn: pl.Tensor[[N_LAYERS * MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[N_LAYERS * 3], pl.FP32],
    hc_ffn_base: pl.Tensor[[N_LAYERS * MIX_HC], pl.FP32],
    ffn_norm_weight: pl.Tensor[[N_LAYERS * D], pl.BF16],
    gate_weight: pl.Tensor[[N_LAYERS * N_EXPERTS, D], pl.FP32],
    correction_bias: pl.Tensor[[N_LAYERS * N_EXPERTS], pl.FP32],
    routed_w1: pl.Tensor[[N_LAYERS * LOCAL_EXPERTS, ROUTED_UP_K, ROUTED_UP_N], pl.INT8, ROUTED_LAYOUT],
    routed_w1_scale: pl.Tensor[[N_LAYERS * (LOCAL_EXPERTS * (1)), MOE_INTER], pl.FP32],
    routed_w2: pl.Tensor[[N_LAYERS * LOCAL_EXPERTS, ROUTED_DOWN_K, ROUTED_DOWN_N], pl.INT8, ROUTED_LAYOUT],
    routed_w2_scale: pl.Tensor[[N_LAYERS * (LOCAL_EXPERTS * (1)), D], pl.FP32],
    routed_w3: pl.Tensor[[N_LAYERS * LOCAL_EXPERTS, ROUTED_UP_K, ROUTED_UP_N], pl.INT8, ROUTED_LAYOUT],
    routed_w3_scale: pl.Tensor[[N_LAYERS * (LOCAL_EXPERTS * (1)), MOE_INTER], pl.FP32],
    shared_w13: pl.Tensor[[N_LAYERS, D, 2 * MOE_INTER], pl.INT8, pl.NZ],
    shared_w1_scale: pl.Tensor[[N_LAYERS * (1), MOE_INTER], pl.FP32],
    shared_w2: pl.Tensor[[N_LAYERS, MOE_INTER, D], pl.INT8, pl.NZ],
    shared_w2_scale: pl.Tensor[[N_LAYERS * (1), D], pl.FP32],
    shared_w3_scale: pl.Tensor[[N_LAYERS * (1), MOE_INTER], pl.FP32],

    layer_range: pl.Tensor[[2], pl.INT32],
    topk_indices: pl.Tensor[[CAPACITY, INDEX_TOPK], pl.INT32],
    pool_block_ids: pl.Tensor[[CAPACITY, INDEX_POOL_BLOCKS_DYN], pl.INT32],
    pool_block_counts: pl.Tensor[[CAPACITY], pl.INT32],
    moe_statistics: pl.Tensor[[N_LAYERS, MOE_ROUNDS, 3], pl.INT32],
    moe_gate_inputs: pl.Tensor[[LOCAL_MOE_ROWS, D], pl.BF16],
    moe_route_indices: pl.Tensor[[N_LAYERS, LOCAL_MOE_ROWS, ROUTE_WIDTH], pl.INT32],
    moe_route_weights: pl.Tensor[[N_LAYERS, LOCAL_MOE_ROWS, ROUTE_WIDTH], pl.FP32],
    counts: pl.Tensor[[2], pl.INT32],
    replay_rows: pl.Tensor[[CAPACITY], pl.INT32],
    position_ids: pl.Tensor[[2, CAPACITY], pl.INT32],
    freqs_cos: pl.Tensor[[2, ROPE_ROWS_DYN, 32], pl.FP32],
    freqs_sin: pl.Tensor[[2, ROPE_ROWS_DYN, 32], pl.FP32],
    window_slots: pl.Tensor[[2, CAPACITY], pl.INT64],
    window_indices: pl.Tensor[[2, CAPACITY, 128], pl.INT32],
    c2a_compressed_slots: pl.Tensor[[CAPACITY], pl.INT64],
    c1a_compressed_slots: pl.Tensor[[CAPACITY], pl.INT64],
    token_to_req_indices: pl.Tensor[[2, CAPACITY], pl.INT32],
    query_start_loc: pl.Tensor[[2, Q_START_DYN], pl.INT32],
    c2a_index_block_table: pl.Tensor[[B_DYN, C2A_TABLE_DYN], pl.INT32],
    c1a_index_block_table: pl.Tensor[[B_DYN, C1A_TABLE_DYN], pl.INT32],
    state_block_table: pl.Tensor[[B_DYN, 1], pl.INT32],
    final_norm_weight: pl.Tensor[[D], pl.BF16],
    lm_head_weight: pl.Tensor[[VOCAB_PER_TP, D], pl.BF16],
    logit_rows: pl.Tensor[[16], pl.INT32],
    sampling_temperatures: pl.Tensor[[16], pl.FP32],
    sampling_top_ks: pl.Tensor[[16], pl.INT32],
    sampling_top_ps: pl.Tensor[[16], pl.FP32],
    sampling_seeds: pl.Tensor[[16], pl.INT64],
    sampling_positions: pl.Tensor[[16], pl.INT32],
    recv_meta: pld.DistributedTensor[[RANKS, META_SLOTS], pl.INT32],
    recv_x: pld.DistributedTensor[[ROUTED_RECV_ROWS, D], pl.INT8],
    recv_weights: pld.DistributedTensor[[ROUTED_RECV_ROWS, AUX_WIDTH], pl.FP32],
    arrived: pld.DistributedTensor[[RANKS, 128], pl.INT32],
    data_arrived: pld.DistributedTensor[[RANKS, LOCAL_EXPERTS, 128], pl.INT32],
    routed_output: pld.DistributedTensor[[MOE_TOKENS * TOPK, D], pl.BF16],
    combine_arrived: pld.DistributedTensor[[RANKS, LOCAL_EXPERTS, 128], pl.INT32],
    attention_window: pld.DistributedTensor[[C.PREFILL_MAX_TOKENS, ATTN_PARTIAL_WIDTH], pl.BF16],
    attention_arrived: pld.DistributedTensor[[C.TP_SIZE, 1], pl.INT32],
    head_hidden: pld.DistributedTensor[[GROUP_LOGIT_ROWS, D], pl.BF16],
    head_hidden_done: pld.DistributedTensor[[C.TP_SIZE, 1], pl.INT32],
    head_logits: pld.DistributedTensor[[16, VOCAB], pl.FP32],
    head_logits_done: pld.DistributedTensor[[C.TP_SIZE, 1], pl.INT32],
    ffn_window: pld.DistributedTensor[[C.PREFILL_MAX_TOKENS, D], pl.BF16],
    ffn_arrived: pld.DistributedTensor[[C.TP_SIZE, 1], pl.INT32],
    tap_row_indices: pl.Tensor[[TAP_ROWS_DYN], pl.INT32],
    eplb_mapping: pl.Tensor[[EPLB_BANK_ROWS, N_RANKS], pl.INT32],
    eplb_replicas: pl.Tensor[[EPLB_BANK_ROWS], pl.INT32],
    eplb_control: pl.Tensor[[2], pl.INT32],
    target_hidden: pl.InOut[pl.Tensor[[TAP_ROWS_DYN, TAP_WIDTH], pl.BF16]],
    engram_lookup: pl.InOut[pl.Tensor[[2, CAPACITY, ENGRAM_K], pl.BF16]],
    window_cache: pl.InOut[pl.Tensor[[40, WINDOW_PAGES, 128, 1, 512], pl.UINT8]],
    window_scales: pl.InOut[pl.Tensor[[40, WINDOW_PAGES, 128, 1, 16], pl.BF16]],
    compressed_cache: pl.InOut[pl.Tensor[[BANKS, PAGES, 128, 1, 256], pl.UINT8]],
    compressed_scales: pl.InOut[pl.Tensor[[BANKS, PAGES, 128, 1, 32], pl.BF16]],
    index_cache: pl.InOut[pl.Tensor[[BANKS, PAGES, 128, 1, 64], pl.UINT8]],
    index_scales: pl.InOut[pl.Tensor[[BANKS, PAGES, 128, 1, 4], pl.UINT8]],
    state_cache: pl.InOut[pl.Tensor[[3, STATE_BLOCKS_DYN, C.STATE_CAPACITY, STATE_WIDTH], pl.FP32]],
    x_hc_out: pl.InOut[pl.Tensor[[CAPACITY, HC_MULT, D], pl.FP32]],
    eplb_load: pl.InOut[pl.Tensor[[EPLB_LAYERS, META_SLOTS], pl.INT32]],
    attn_hc_out: pl.Out[pl.Tensor[[CAPACITY, HC_MULT, D], pl.FP32]],
    pre_mix_out: pl.Out[pl.Tensor[[CAPACITY, HC_MULT], pl.FP32]],
    logits: pl.Out[pl.Tensor[[16, VOCAB], pl.FP32]],
    sampled_ids: pl.Out[pl.Tensor[[16, 8], pl.INT32]],
    rank: pl.Scalar[pl.INT32],
    sample_dp_mask: pl.Scalar[pl.INT32],
):
    """Run both CED stages and retire communication signals after the decoder."""
    embedding.bind_dynamic(0, VOCAB_DYN)
    window_cache.bind_dynamic(1, WINDOW_PAGES)
    compressed_cache.bind_dynamic(0, BANKS)
    compressed_cache.bind_dynamic(1, PAGES)
    pool_block_ids.bind_dynamic(1, INDEX_POOL_BLOCKS_DYN)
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
    compressed_cos = pl.create_tensor([CAPACITY, 32], dtype=pl.FP32)
    compressed_sin = pl.create_tensor([CAPACITY, 32], dtype=pl.FP32)
    encoder_count = pl.read(counts, [0])
    if ENGRAM_STORAGE == "host":
        restore_wave(engram_unique, engram_inverse, engram_lookup)
    decoder_count = pl.read(counts, [1])
    logical_cache_rows = (pl.tensor.dim(c1a_index_block_table, 1) + 1) * 2 * 128
    encoder_shared = _shared_prefill_prefix(query_start_loc[0], logical_cache_rows)
    decoder_shared = _shared_prefill_prefix(query_start_loc[1], logical_cache_rows)
    # The directory belongs to this dispatch. The two stages use it in sequence.
    # A dedicated Prefill rank can donate a fifth bank to the single C1A producer.
    # Existing four-bank callers keep their original stride and span.
    bank_pages = pl.tensor.dim(compressed_cache, 1)
    c1a_pages = (pl.tensor.dim(compressed_cache, 0) - 3) * bank_pages
    page_storage = prefill_directory_storage(pl.max(encoder_count, decoder_count),
                                             pl.tensor.dim(window_cache, 1), c1a_pages)
    materialize_rope_rows(
        freqs_cos[0], freqs_sin[0], position_ids[0], encoder_count, rope_cos[0], rope_sin[0], False,
    )
    materialize_rope_rows(
        freqs_cos[1], freqs_sin[1], position_ids[0], encoder_count, rope_cos[1], rope_sin[1], False,
    )
    materialize_rope_rows(
        freqs_cos[1], freqs_sin[1], position_ids[1], decoder_count, rope_cos[2], rope_sin[2], False,
    )
    materialize_rope_rows(
        freqs_cos[1], freqs_sin[1], position_ids[0], encoder_count, compressed_cos, compressed_sin, True,
    )
    c2a_compressed_lens = pl.create_tensor([CAPACITY], dtype=pl.INT32)
    c1a_compressed_lens = pl.create_tensor([CAPACITY], dtype=pl.INT32)
    prepare_compressed_lens(position_ids[0], c2a_compressed_lens, 1)
    prepare_compressed_lens(position_ids[1], c1a_compressed_lens, 0)
    hidden_pair = pl.create_tensor([3 * CAPACITY, HC_MULT, D], dtype=pl.FP32)
    pre_pair = pl.create_tensor([3 * CAPACITY, HC_MULT], dtype=pl.FP32)
    initial_hidden = pl.slice(hidden_pair, [CAPACITY, HC_MULT, D], [0, 0, 0])
    initial_mix = pl.slice(pre_pair, [CAPACITY, HC_MULT], [0, 0])
    gather_ready = pl.system.task_dummy(deps=[])
    first_layer = pl.read(layer_range, [0])
    last_layer = pl.read(layer_range, [1])
    full_reindex = False
    if first_layer <= 20 and last_layer > 24:
        full_reindex = published_pool_covers_history(
            c1a_compressed_lens, decoder_count, pl.tensor.dim(c1a_index_block_table, 1), pl.tensor.dim(pool_block_ids, 1),
        )
    if first_layer == 0:
        pack_x_hc(embedding_ids, embedding, initial_hidden)
    else:
        replay_hidden = pl.reshape(x_hc_out, [CAPACITY, HC_DIM])
        replay_initial = pl.reshape(initial_hidden, [CAPACITY, HC_DIM])
        gather_rows(replay_hidden, identity_rows, replay_initial, gather_ready, D)
    gather_rows(initial_pre, identity_rows, initial_mix, gather_ready, HIDDEN_TILE)
    # Reuse mHC rows across layers and bounded MoE slabs across rounds.
    attn_hidden = attn_hc_out
    attn_pre = pl.create_tensor([CAPACITY, HC_MULT], dtype=pl.FP32)
    slab_mixed = pl.create_tensor([MOE_TOKENS * TP_SIZE, D], dtype=pl.BF16)
    owner_payload = pl.create_tensor([LOCAL_MOE_ROWS, D], dtype=pl.INT8)
    owner_scales = pl.create_tensor([LOCAL_MOE_ROWS, 1], dtype=pl.FP32)
    ffn_input_rows = pl.create_tensor([CAPACITY, D], dtype=pl.BF16)
    ffn_post_rows = pl.create_tensor([CAPACITY, HC_MULT], dtype=pl.FP32)
    ffn_residual_rows = pl.create_tensor([CAPACITY, HC_MULT, HC_MULT], dtype=pl.FP32)
    moe_ready = pl.system.task_dummy(deps=[])
    for layer in pl.range(first_layer, last_layer):
        stage = layer // 20
        active = pl.read(counts, [stage])
        work_rows = _mhc_rows(active, CAPACITY)
        shared_prefix = encoder_shared
        if stage == 1:
            shared_prefix = decoder_shared
        current_slot = _hidden_slot(layer, first_layer, layer, CAPACITY)
        next_slot = _hidden_slot(layer + 1, first_layer, layer, CAPACITY)
        hidden = pl.slice(hidden_pair, [CAPACITY, HC_MULT, D], [current_slot, 0, 0])
        _capture_layer_tap(hidden, tap_row_indices, target_hidden, layer)
        delayed_pre = pl.slice(pre_pair, [CAPACITY, HC_MULT], [current_slot, 0])
        next_hidden = pl.slice(hidden_pair, [CAPACITY, HC_MULT, D], [next_slot, 0, 0])
        next_pre = pl.slice(pre_pair, [CAPACITY, HC_MULT], [next_slot, 0])
        kv_source = pl.min(pl.max((layer - 2) // 6, 0), 2)
        if layer >= 20:
            kv_source = 3
        index_source = kv_source
        if layer >= 24:
            index_source = (layer - 24) // 4 + 4
        c2a_source = pl.min(kv_source, 2)
        layer_attn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32] = pl.slice(hc_attn_fn, [MIX_HC, HC_DIM], [layer * MIX_HC, 0])
        layer_attn_scale: pl.Tensor[[3], pl.FP32] = pl.slice(hc_attn_scale, [3], [layer * 3])
        layer_attn_base: pl.Tensor[[MIX_HC], pl.FP32] = pl.slice(hc_attn_base, [MIX_HC], [layer * MIX_HC])
        layer_ffn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32] = pl.slice(hc_ffn_fn, [MIX_HC, HC_DIM], [layer * MIX_HC, 0])
        layer_ffn_scale: pl.Tensor[[3], pl.FP32] = pl.slice(hc_ffn_scale, [3], [layer * 3])
        layer_ffn_base: pl.Tensor[[MIX_HC], pl.FP32] = pl.slice(hc_ffn_base, [MIX_HC], [layer * MIX_HC])
        layer_attn_norm: pl.Tensor[[D], pl.BF16] = pl.slice(attn_norm_weight, [D], [layer * D])
        layer_ffn_norm: pl.Tensor[[D], pl.BF16] = pl.slice(ffn_norm_weight, [D], [layer * D])
        layer_q_norm: pl.Tensor[[Q_LORA], pl.BF16] = pl.slice(q_norm_weight, [Q_LORA], [layer * Q_LORA])
        layer_kv_norm: pl.Tensor[[HEAD_DIM], pl.BF16] = pl.slice(kv_norm_weight, [HEAD_DIM], [layer * HEAD_DIM])
        layer_wq_a: pl.Tensor[[D, Q_LORA], QA_KV_DTYPE, pl.NZ] = wq_a[layer]
        layer_wq_a_scale: pl.Tensor[[1, Q_LORA], pl.FP32, pl.ND] = pl.slice(wq_a_scale, [1, Q_LORA], [layer * (1), 0])
        layer_wq_b: pl.Tensor[[Q_LORA, LOCAL_H * HEAD_DIM], pl.INT8, pl.NZ] = wq_b[layer]
        layer_wq_b_scale: pl.Tensor[[1, LOCAL_H * HEAD_DIM], pl.FP32, pl.ND] = pl.slice(wq_b_scale, [1, LOCAL_H * HEAD_DIM], [layer * (1), 0])
        layer_wkv: pl.Tensor[[D, HEAD_DIM], QA_KV_DTYPE, pl.NZ] = wkv[layer]
        layer_wkv_scale: pl.Tensor[[1, HEAD_DIM], pl.FP32, pl.ND] = pl.slice(wkv_scale, [1, HEAD_DIM], [layer * (1), 0])
        layer_wo_b: pl.Tensor[[LOCAL_O_WIDTH, D], pl.BF16, pl.NZ] = wo_b[layer]
        layer_shared_w13: pl.Tensor[[D, 2 * MOE_INTER], pl.INT8, pl.NZ] = shared_w13[layer]
        layer_shared_w1_scale: pl.Tensor[[1, MOE_INTER], pl.FP32, pl.ND] = pl.slice(shared_w1_scale, [1, MOE_INTER], [layer * (1), 0])
        layer_shared_w2: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ] = shared_w2[layer]
        layer_shared_w2_scale: pl.Tensor[[1, D], pl.FP32, pl.ND] = pl.slice(shared_w2_scale, [1, D], [layer * (1), 0])
        layer_shared_w3_scale: pl.Tensor[[1, MOE_INTER], pl.FP32, pl.ND] = pl.slice(shared_w3_scale, [1, MOE_INTER], [layer * (1), 0])
        layer_attn_sink: pl.Tensor[[LOCAL_H], pl.FP32] = pl.slice(attn_sink, [LOCAL_H], [layer * LOCAL_H])
        layer_wo_a: pl.Tensor[[LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], pl.BF16, pl.NZ] = pl.slice(wo_a, [LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], [layer * LOCAL_O_GROUPS, 0, 0])
        layer_compressor_wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.ND] = c2a_compressor_wkv[c2a_source]
        layer_compressor_wgate: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.ND] = c2a_compressor_wgate[c2a_source]
        layer_compressor_norm: pl.Tensor[[HEAD_DIM], pl.BF16] = pl.slice(compressor_norm_weight, [HEAD_DIM], [kv_source * HEAD_DIM])
        layer_index_wk: pl.Tensor[[HEAD_DIM, INDEX_DIM], pl.BF16, pl.ND] = index_wk[index_source]
        layer_index_norm: pl.Tensor[[INDEX_DIM], pl.BF16] = pl.slice(index_norm_weight, [INDEX_DIM], [index_source * INDEX_DIM])
        layer_index_wq_b: pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.INT8, pl.ND] = index_wq_b[index_source]
        layer_index_wq_b_scale: pl.Tensor[[1, INDEX_H * INDEX_DIM], pl.FP32, pl.ND] = pl.slice(index_wq_b_scale, [1, INDEX_H * INDEX_DIM], [index_source * (1), 0])
        layer_index_weights: pl.Tensor[[D, INDEX_H], pl.BF16, pl.ND] = index_weights_proj[index_source]
        layer_gate_weight: pl.Tensor[[N_EXPERTS, D], pl.FP32] = pl.slice(gate_weight, [N_EXPERTS, D], [layer * N_EXPERTS, 0])
        layer_gate_bias: pl.Tensor[[N_EXPERTS], pl.FP32] = pl.slice(correction_bias, [N_EXPERTS], [layer * N_EXPERTS])
        layer_routed_w1: pl.Tensor[[LOCAL_EXPERTS, ROUTED_UP_K, ROUTED_UP_N], pl.INT8, ROUTED_LAYOUT] = pl.slice(routed_w1, [LOCAL_EXPERTS, ROUTED_UP_K, ROUTED_UP_N], [layer * LOCAL_EXPERTS, 0, 0])
        layer_routed_w1_scale: pl.Tensor[[LOCAL_EXPERTS * (1), MOE_INTER], pl.FP32, pl.ND] = pl.slice(routed_w1_scale, [LOCAL_EXPERTS * (1), MOE_INTER], [layer * (LOCAL_EXPERTS * (1)), 0])
        layer_routed_w2: pl.Tensor[[LOCAL_EXPERTS, ROUTED_DOWN_K, ROUTED_DOWN_N], pl.INT8, ROUTED_LAYOUT] = pl.slice(routed_w2, [LOCAL_EXPERTS, ROUTED_DOWN_K, ROUTED_DOWN_N], [layer * LOCAL_EXPERTS, 0, 0])
        layer_routed_w2_scale: pl.Tensor[[LOCAL_EXPERTS * (1), D], pl.FP32, pl.ND] = pl.slice(routed_w2_scale, [LOCAL_EXPERTS * (1), D], [layer * (LOCAL_EXPERTS * (1)), 0])
        layer_routed_w3: pl.Tensor[[LOCAL_EXPERTS, ROUTED_UP_K, ROUTED_UP_N], pl.INT8, ROUTED_LAYOUT] = pl.slice(routed_w3, [LOCAL_EXPERTS, ROUTED_UP_K, ROUTED_UP_N], [layer * LOCAL_EXPERTS, 0, 0])
        layer_routed_w3_scale: pl.Tensor[[LOCAL_EXPERTS * (1), MOE_INTER], pl.FP32, pl.ND] = pl.slice(routed_w3_scale, [LOCAL_EXPERTS * (1), MOE_INTER], [layer * (LOCAL_EXPERTS * (1)), 0])
        if layer == 20:
            with pl.scope():
                # Publish C1A source KV for ALL encoder rows before selecting replay.
                encoder_slot = _hidden_slot(layer, first_layer, layer - 1, CAPACITY)
                encoder_hidden = pl.slice(hidden_pair, [CAPACITY, HC_MULT, D], [encoder_slot, 0, 0])
                encoder_pre = pl.slice(pre_pair, [CAPACITY, HC_MULT], [encoder_slot, 0])
                encoder_collapsed = pl.create_tensor([CAPACITY, D], dtype=pl.BF16)
                encoder_normalized = pl.create_tensor([CAPACITY, D], dtype=pl.BF16)
                if encoder_count > 0:
                    encoder_rows = pl.cast(encoder_count, pl.INDEX)
                    hc_head(pl.slice(encoder_hidden, [encoder_rows, HC_MULT, D], [0, 0, 0]),
                            pl.slice(encoder_pre, [encoder_rows, HC_MULT], [0, 0]),
                            pl.slice(encoder_collapsed, [encoder_rows, D], [0, 0]))
                    prefill_rms_norm(encoder_collapsed, layer_attn_norm, encoder_normalized, encoder_count)
                zero_bf16_padding(encoder_normalized, encoder_count)
                publisher_ready = prefill_publish_decoder(
                    encoder_normalized, c1a_compressor_wkv, layer_compressor_norm, layer_index_wk, layer_index_norm,
                    rope_cos[1], rope_sin[1], c1a_compressed_slots,
                    _history_bank(compressed_cache, 3, c1a_pages, 256), _history_bank(compressed_scales, 3, c1a_pages, 32), _history_bank(index_cache, 3, c1a_pages, 64), _history_bank(index_scales, 3, c1a_pages, 4),
                    encoder_count,
                )
                gathered_hidden = pl.reshape(hidden, [CAPACITY, HC_DIM])
                source_hidden = pl.reshape(encoder_hidden, [CAPACITY, HC_DIM])
                gather_rows(source_hidden, replay_rows, gathered_hidden, publisher_ready, D)
                gather_rows(encoder_pre, replay_rows, delayed_pre, publisher_ready, HIDDEN_TILE)
        if layer == 1 or layer == 14:
            with pl.scope():
                engram_slot = layer // 14
                prefill_engram_from_rows(
                    engram_lookup[engram_slot], engram_wkv[engram_slot], engram_weight[engram_slot], engram_rotation, hidden, hidden,
                )
        with pl.scope():
            attn_post = pl.create_tensor([CAPACITY, HC_MULT], dtype=pl.FP32)
            attn_residual = pl.create_tensor([CAPACITY, HC_MULT, HC_MULT], dtype=pl.FP32)
            collapsed = pl.create_tensor([CAPACITY, D], dtype=pl.BF16)
            normalized = pl.create_tensor([CAPACITY, D], dtype=pl.BF16)
            # TP reduce writes the entire destination. Its only consumer is the
            # packed mHC post, including the aligned padding row for empty slabs.
            attn_output = pl.create_tensor([work_rows, D], dtype=pl.BF16)
            pre_deps = pl.array.create(1, pl.TASK_ID)
            _packed_hc_pre(
                hidden, delayed_pre, layer_attn_fn, layer_attn_scale, layer_attn_base,
                collapsed, attn_pre, attn_post, attn_residual, work_rows, pre_deps,
            )
            mode = 0
            cache_slot = 0
            rope_slot = 0
            if layer >= 20:
                cache_slot = 3
                rope_slot = 2
                mode = 5
                if layer == 20:
                    mode = 3
                elif layer % 4 == 0:
                    mode = 4
                    if full_reindex:
                        mode = 3
            elif layer >= 2:
                cache_slot = (layer - 2) // 6
                rope_slot = 1
                mode = 2
                if (layer - 2) % 6 == 0:
                    mode = 1
            cache_pages = bank_pages + (cache_slot // 3) * (c1a_pages - bank_pages)
            state_slot = pl.min(cache_slot, 2)
            # A layer-range replay can start at a reuse layer with an external Top-K.
            # Rebuild both maps at that entry and whenever the packed window changes.
            refresh_pages = pl.cast(0, pl.INT32)
            if layer == first_layer or layer == 2 or layer == 20:
                refresh_pages = pl.cast(2, pl.INT32)
            elif mode == 1 or mode == 3 or mode == 4:
                refresh_pages = pl.cast(1, pl.INT32)
            if active > 0:
                prefill_rms_norm(collapsed, layer_attn_norm, normalized, active)
                zero_bf16_padding(normalized, active)
                prefill_attention(
                    normalized, layer_wq_a, layer_wq_a_scale, layer_q_norm, layer_wq_b, layer_wq_b_scale, layer_wkv, layer_wkv_scale, layer_kv_norm, layer_attn_sink, layer_wo_a, layer_wo_b, rope_cos[rope_slot], rope_sin[rope_slot], window_slots[stage], window_indices[stage], window_cache[layer], window_scales[layer], _history_bank(compressed_cache, cache_slot, cache_pages, 256), _history_bank(compressed_scales, cache_slot, cache_pages, 32), token_to_req_indices[stage], c2a_compressed_lens, c1a_compressed_lens, _history_bank(index_cache, cache_slot, cache_pages, 64), _history_bank(index_scales, cache_slot, cache_pages, 4), c2a_index_block_table, c1a_index_block_table, position_ids[stage], compressed_cos, compressed_sin, layer_compressor_wkv, layer_compressor_wgate, query_start_loc[stage], state_block_table, state_cache[state_slot], layer_compressor_norm, c2a_compressed_slots, layer_index_wk, layer_index_norm, layer_index_wq_b, layer_index_wq_b_scale, layer_index_weights, pool_block_ids, pool_block_counts, topk_indices, attention_window, attention_arrived, attn_output, rank // TP_SIZE * TP_SIZE, rank % TP_SIZE, active, layer - first_layer + 1, mode, shared_prefix,
                    page_storage, refresh_pages,
                )
            else:
                zero_bf16_padding(attn_output, pl.cast(0, pl.INT32))
            hc_post_deps = pl.array.create(2, pl.TASK_ID)
            hc_post_deps[0] = moe_ready
            hc_post(
                attn_output,
                pl.slice(hidden, [work_rows, HC_MULT, D], [0, 0, 0]),
                pl.slice(attn_post, [work_rows, HC_MULT], [0, 0]),
                pl.slice(attn_residual, [work_rows, HC_MULT, HC_MULT], [0, 0, 0]),
                pl.slice(attn_hidden, [work_rows, HC_MULT, D], [0, 0, 0]),
                deps=hc_post_deps, prefill=True,
            )
            # Only the final layer exposes this diagnostic buffer to the caller.
            if layer == last_layer - 1 and work_rows < CAPACITY:
                flat = pl.reshape(attn_hidden, [CAPACITY, HC_DIM])
                blocks = (CAPACITY - work_rows) // 4
                workers = pl.min(blocks, pl.system.available_aiv_count())
                with pl.spmd(workers, name_hint="attn_hc_padding", deps=[moe_ready]):
                    worker = pl.tile.get_block_idx()
                    zeros = pl.tile.full([4, 1024], dtype=pl.FP32, value=0.0)
                    for block in pl.range(worker, blocks, workers):
                        for col in pl.range(0, HC_DIM, 1024):
                            pl.store(zeros, [work_rows + block * 4, col], flat)
        # Engram (layers 1/14), encoder replay (20), and the final caller can
        # read the full slot. Other layers consume only the aligned mHC prefix.
        padding_limit = work_rows
        if layer == 0 or layer == 13 or layer == 19 or layer == last_layer - 1:
            padding_limit = CAPACITY
        moe_ready = _prefill_moe(
            attn_hidden, attn_pre, layer_ffn_fn, layer_ffn_scale, layer_ffn_base, layer_ffn_norm, layer_gate_weight, layer_gate_bias,
            layer_routed_w1, layer_routed_w1_scale, layer_routed_w2, layer_routed_w2_scale, layer_routed_w3, layer_routed_w3_scale,
             layer_shared_w13, layer_shared_w1_scale, layer_shared_w2, layer_shared_w2_scale,
            layer_shared_w3_scale, next_pre, next_hidden,
            recv_meta, recv_x, recv_weights, arrived, data_arrived,
            routed_output, combine_arrived, slab_mixed,
            ffn_input_rows, ffn_post_rows, ffn_residual_rows, moe_statistics[layer],
            moe_gate_inputs, owner_payload, owner_scales, moe_route_indices[layer], moe_route_weights[layer],
            moe_ready, active, padding_limit, rank, layer - first_layer + 1, ffn_window, ffn_arrived,
            layer, eplb_mapping, eplb_replicas, eplb_load, eplb_control,
        )
    final_slot = _hidden_slot(last_layer, first_layer, last_layer - 1, CAPACITY)
    final_hidden = pl.slice(hidden_pair, [CAPACITY, HC_MULT, D], [final_slot, 0, 0])
    final_pre = pl.slice(pre_pair, [CAPACITY, HC_MULT], [final_slot, 0])
    source_hidden = pl.reshape(final_hidden, [CAPACITY, HC_DIM])
    output_hidden = pl.reshape(x_hc_out, [CAPACITY, HC_DIM])
    gather_rows(source_hidden, identity_rows, output_hidden, gather_ready, D)
    gather_rows(final_pre, identity_rows, pre_mix_out, gather_ready, HIDDEN_TILE)
    retire_prefill_signals(x_hc_out, ffn_arrived, rank // TP_SIZE * TP_SIZE, rank % TP_SIZE)
    clear_moe_signals(x_hc_out, arrived, data_arrived, combine_arrived, (0, 0, 0), False)
    retire_prefill_signals(x_hc_out, attention_arrived, rank // TP_SIZE * TP_SIZE, rank % TP_SIZE)
    final_logits, final_sampled_ids = prefill_final_output(
        final_hidden, final_pre, final_norm_weight, lm_head_weight,
        logit_rows,
        sampling_temperatures, sampling_top_ks, sampling_top_ps, sampling_seeds, sampling_positions,
        logits, sampled_ids,
        head_hidden, head_hidden_done, head_logits, head_logits_done,
        rank // TP_SIZE * TP_SIZE, rank % TP_SIZE, sample_dp_mask,
    )
    return final_logits, final_sampled_ids


@pl.jit.host
def l3_prefill_fwd(
    embedding: pl.Tensor[[RANKS, VOCAB_DYN, D], pl.BF16],
    engram_unique: pl.Tensor[[RANKS, CAPACITY * DICT_ROWS_PER_TOKEN, ENGRAM_WIDTH], pl.BF16],
    engram_inverse: pl.Tensor[[RANKS, 1 + 2 * CAPACITY * ENGRAM_HEADS], pl.INT32],
    engram_wkv: pl.Tensor[[RANKS, 2, ENGRAM_K, KV_OUT], pl.BF16, pl.NZ],
    engram_weight: pl.Tensor[[RANKS, 2, HC_MULT, D], pl.FP32],
    engram_rotation: pl.Tensor[[RANKS, D // 32, 32, 32], pl.FP32],
    embedding_ids: pl.Tensor[[RANKS, CAPACITY], pl.INT64],
    initial_pre: pl.Tensor[[RANKS, CAPACITY, HC_MULT], pl.FP32],
    identity_rows: pl.Tensor[[RANKS, CAPACITY], pl.INT32],
    hc_attn_fn: pl.Tensor[[RANKS, N_LAYERS * MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[RANKS, N_LAYERS * 3], pl.FP32],
    hc_attn_base: pl.Tensor[[RANKS, N_LAYERS * MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[RANKS, N_LAYERS * D], pl.BF16],
    wq_a: pl.Tensor[[RANKS, N_LAYERS, D, Q_LORA], QA_KV_DTYPE, pl.NZ],
    wq_a_scale: pl.Tensor[[RANKS, N_LAYERS * (1), Q_LORA], pl.FP32],
    q_norm_weight: pl.Tensor[[RANKS, N_LAYERS * Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[RANKS, N_LAYERS, Q_LORA, LOCAL_H * HEAD_DIM], pl.INT8, pl.NZ],
    wq_b_scale: pl.Tensor[[RANKS, N_LAYERS * (1), LOCAL_H * HEAD_DIM], pl.FP32],
    wkv: pl.Tensor[[RANKS, N_LAYERS, D, HEAD_DIM], QA_KV_DTYPE, pl.NZ],
    wkv_scale: pl.Tensor[[RANKS, N_LAYERS * (1), HEAD_DIM], pl.FP32],
    kv_norm_weight: pl.Tensor[[RANKS, N_LAYERS * HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[RANKS, N_LAYERS * LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[RANKS, N_LAYERS * LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], pl.BF16, pl.NZ],
    wo_b: pl.Tensor[[RANKS, N_LAYERS, LOCAL_O_WIDTH, D], pl.BF16, pl.NZ],
    c2a_compressor_wkv: pl.Tensor[[RANKS, C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16],
    c2a_compressor_wgate: pl.Tensor[[RANKS, C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16],
    c1a_compressor_wkv: pl.Tensor[[RANKS, D, HEAD_DIM], pl.BF16],
    compressor_norm_weight: pl.Tensor[[RANKS, KV_SOURCE_COUNT * HEAD_DIM], pl.BF16],
    index_wk: pl.Tensor[[RANKS, INDEX_SOURCE_COUNT, HEAD_DIM, INDEX_DIM], pl.BF16],
    index_norm_weight: pl.Tensor[[RANKS, INDEX_SOURCE_COUNT * INDEX_DIM], pl.BF16],
    index_wq_b: pl.Tensor[[RANKS, INDEX_SOURCE_COUNT, Q_LORA, INDEX_H * INDEX_DIM], pl.INT8],
    index_wq_b_scale: pl.Tensor[[RANKS, INDEX_SOURCE_COUNT * (1), INDEX_H * INDEX_DIM], pl.FP32],
    index_weights_proj: pl.Tensor[[RANKS, INDEX_SOURCE_COUNT, D, INDEX_H], pl.BF16],
    hc_ffn_fn: pl.Tensor[[RANKS, N_LAYERS * MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[RANKS, N_LAYERS * 3], pl.FP32],
    hc_ffn_base: pl.Tensor[[RANKS, N_LAYERS * MIX_HC], pl.FP32],
    ffn_norm_weight: pl.Tensor[[RANKS, N_LAYERS * D], pl.BF16],
    gate_weight: pl.Tensor[[RANKS, N_LAYERS * N_EXPERTS, D], pl.FP32],
    correction_bias: pl.Tensor[[RANKS, N_LAYERS * N_EXPERTS], pl.FP32],
    routed_w1: pl.Tensor[[RANKS, N_LAYERS * LOCAL_EXPERTS, ROUTED_UP_K, ROUTED_UP_N], pl.INT8, ROUTED_LAYOUT],
    routed_w1_scale: pl.Tensor[[RANKS, N_LAYERS * (LOCAL_EXPERTS * (1)), MOE_INTER], pl.FP32],
    routed_w2: pl.Tensor[[RANKS, N_LAYERS * LOCAL_EXPERTS, ROUTED_DOWN_K, ROUTED_DOWN_N], pl.INT8, ROUTED_LAYOUT],
    routed_w2_scale: pl.Tensor[[RANKS, N_LAYERS * (LOCAL_EXPERTS * (1)), D], pl.FP32],
    routed_w3: pl.Tensor[[RANKS, N_LAYERS * LOCAL_EXPERTS, ROUTED_UP_K, ROUTED_UP_N], pl.INT8, ROUTED_LAYOUT],
    routed_w3_scale: pl.Tensor[[RANKS, N_LAYERS * (LOCAL_EXPERTS * (1)), MOE_INTER], pl.FP32],
    shared_w13: pl.Tensor[[RANKS, N_LAYERS, D, 2 * MOE_INTER], pl.INT8, pl.NZ],
    shared_w1_scale: pl.Tensor[[RANKS, N_LAYERS * (1), MOE_INTER], pl.FP32],
    shared_w2: pl.Tensor[[RANKS, N_LAYERS, MOE_INTER, D], pl.INT8, pl.NZ],
    shared_w2_scale: pl.Tensor[[RANKS, N_LAYERS * (1), D], pl.FP32],
    shared_w3_scale: pl.Tensor[[RANKS, N_LAYERS * (1), MOE_INTER], pl.FP32],

    layer_range: pl.Tensor[[RANKS, 2], pl.INT32],
    counts: pl.Tensor[[RANKS, 2], pl.INT32],
    replay_rows: pl.Tensor[[RANKS, CAPACITY], pl.INT32],
    position_ids: pl.Tensor[[RANKS, 2, CAPACITY], pl.INT32],
    freqs_cos: pl.Tensor[[RANKS, 2, ROPE_ROWS_DYN, 32], pl.FP32],
    freqs_sin: pl.Tensor[[RANKS, 2, ROPE_ROWS_DYN, 32], pl.FP32],
    window_slots: pl.Tensor[[RANKS, 2, CAPACITY], pl.INT64],
    window_indices: pl.Tensor[[RANKS, 2, CAPACITY, 128], pl.INT32],
    c2a_compressed_slots: pl.Tensor[[RANKS, CAPACITY], pl.INT64],
    c1a_compressed_slots: pl.Tensor[[RANKS, CAPACITY], pl.INT64],
    token_to_req_indices: pl.Tensor[[RANKS, 2, CAPACITY], pl.INT32],
    query_start_loc: pl.Tensor[[RANKS, 2, Q_START_DYN], pl.INT32],
    c2a_index_block_table: pl.Tensor[[RANKS, B_DYN, C2A_TABLE_DYN], pl.INT32],
    c1a_index_block_table: pl.Tensor[[RANKS, B_DYN, C1A_TABLE_DYN], pl.INT32],
    state_block_table: pl.Tensor[[RANKS, B_DYN, 1], pl.INT32],
    final_norm_weight: pl.Tensor[[RANKS, D], pl.BF16],
    lm_head_weight: pl.Tensor[[RANKS, VOCAB_PER_TP, D], pl.BF16],
    logit_rows: pl.Tensor[[RANKS, 16], pl.INT32],
    sampling_temperatures: pl.Tensor[[RANKS, 16], pl.FP32],
    sampling_top_ks: pl.Tensor[[RANKS, 16], pl.INT32],
    sampling_top_ps: pl.Tensor[[RANKS, 16], pl.FP32],
    sampling_seeds: pl.Tensor[[RANKS, 16], pl.INT64],
    sampling_positions: pl.Tensor[[RANKS, 16], pl.INT32],
    tap_row_indices: pl.Tensor[[RANKS, TAP_ROWS_DYN], pl.INT32],
    engram_lookup: pl.InOut[pl.Tensor[[RANKS, 2, CAPACITY, ENGRAM_K], pl.BF16]],
    topk_indices: pl.InOut[pl.Tensor[[RANKS, CAPACITY, INDEX_TOPK], pl.INT32]],
    pool_block_ids: pl.InOut[pl.Tensor[[RANKS, CAPACITY, INDEX_POOL_BLOCKS_DYN], pl.INT32]],
    pool_block_counts: pl.InOut[pl.Tensor[[RANKS, CAPACITY], pl.INT32]],
    moe_statistics: pl.InOut[pl.Tensor[[RANKS, N_LAYERS, MOE_ROUNDS, 3], pl.INT32]],
    moe_gate_inputs: pl.InOut[pl.Tensor[[RANKS, LOCAL_MOE_ROWS, D], pl.BF16]],
    moe_route_indices: pl.InOut[pl.Tensor[[RANKS, N_LAYERS, LOCAL_MOE_ROWS, ROUTE_WIDTH], pl.INT32]],
    moe_route_weights: pl.InOut[pl.Tensor[[RANKS, N_LAYERS, LOCAL_MOE_ROWS, ROUTE_WIDTH], pl.FP32]],
    window_cache: pl.InOut[pl.Tensor[[RANKS, 40, WINDOW_PAGES, 128, 1, 512], pl.UINT8]],
    window_scales: pl.InOut[pl.Tensor[[RANKS, 40, WINDOW_PAGES, 128, 1, 16], pl.BF16]],
    compressed_cache: pl.InOut[pl.Tensor[[RANKS, BANKS, PAGES, 128, 1, 256], pl.UINT8]],
    compressed_scales: pl.InOut[pl.Tensor[[RANKS, BANKS, PAGES, 128, 1, 32], pl.BF16]],
    index_cache: pl.InOut[pl.Tensor[[RANKS, BANKS, PAGES, 128, 1, 64], pl.UINT8]],
    index_scales: pl.InOut[pl.Tensor[[RANKS, BANKS, PAGES, 128, 1, 4], pl.UINT8]],
    state_cache: pl.InOut[pl.Tensor[[RANKS, 3, STATE_BLOCKS_DYN, C.STATE_CAPACITY, STATE_WIDTH], pl.FP32]],
    x_hc_out: pl.InOut[pl.Tensor[[RANKS, CAPACITY, HC_MULT, D], pl.FP32]],
    target_hidden: pl.InOut[pl.Tensor[[RANKS, TAP_ROWS_DYN, TAP_WIDTH], pl.BF16]],
    attn_hc_out: pl.Out[pl.Tensor[[RANKS, CAPACITY, HC_MULT, D], pl.FP32]],
    pre_mix_out: pl.Out[pl.Tensor[[RANKS, CAPACITY, HC_MULT], pl.FP32]],
    logits: pl.Out[pl.Tensor[[RANKS, 16, VOCAB], pl.FP32]],
    sampled_ids: pl.Out[pl.Tensor[[RANKS, 16, 8], pl.INT32]],
    execute_layers: pl.constexpr = 1,
    sample_dp_mask: pl.constexpr = (1 << C.DP_SIZE) - 1,
):
    """Append one DP4/TP4/EP16 chunk and return its final state/logits.

    CAPACITY bounds current rows to at most 8192; the dynamic page extent
    independently sizes retained history. For full causal continuation replay
    all current rows:
    counts[:, 0] == counts[:, 1], replay_rows and identity_rows are current-row
    identities, padded with -1. Positions, lengths and physical slots are
    absolute within the request. Both stages' window indices include committed
    history; the compressed families have independent local page tables.

    embedding holds caller-gathered BF16 rows; embedding_ids indexes that
    rank-local slab, not the model vocabulary. initial_pre is the current
    rows' delayed mix (identity for new tokens). position_ids, window_slots,
    window_indices, token_to_req_indices and query_start_loc have stage order
    encoder, decoder. Each stage has packed query_start_loc and absolute
    position_ids; token_to_req_indices indexes request-table rows.
    C2A/C1A index_block_table arguments have independent widths and source-local
    physical page IDs. KV and index keys share their family's mapping. Pages
    contain 128 stored rows: 256 original tokens for C2A, 128 for C1A/SWA.
    Visible lengths are derived once as floor((position+1)/ratio), including
    completed current groups: C2A follows encoder rows and C1A decoder replay rows.
    freqs_cos/sin are resident full FP32 half-width tables with profile order
    base, compressed. Their row capacity is independent of current CAPACITY
    and covers all active absolute positions. The graph gathers encoder base,
    encoder compressed, decoder compressed and C2A group-first rows once.
    C1A publication reuses encoder compressed rows before replay selection.
    c2a_compressed_slots and c1a_compressed_slots both follow encoder rows;
    C1A publishes all encoder rows before decoder replay selection. Slots are
    source-local physical rows; -1 disables publication. C2A publishes only at
    completed pair positions. state_block_table maps requests to source-local
    state blocks shared across three independent C2A source slices; -1 is inactive.
    logit_rows indexes the decoder replay slab; -1 disables that output row.
    Bit d of sample_dp_mask enables the LM head on all TP peers of DP d.
    Clear it when the group has no requested logits. Its output tensors are zeroed.

    Preserve all seven InOut cache tensors across chunks. Only four equal
    history banks can be flattened for direct Decode. With dedicated five-bank
    Prefill, transfer each C2A source and the two-bank C1A suffix by logical
    page into Decode's own four equal spans, including the scales and indices.
    Residual/pre-mix outputs describe these rows after layer 39. New tokens
    start from their own embedding and identity pre-mix; historical mHC state
    is represented by the committed KV/index/compressor caches.

    Zero-count ranks participate in EP communication without publishing cache
    rows. Wait for runtime completion before advancing lengths, launching a
    dependent call or reusing buffers. Use persistent=True with
    reset_persistent_windows=False; signals are retired at forward completion.
    After request completion, release pages and reset the request slot in all C2A sources before
    assigning them to another request; failed calls require cache restoration
    or reset before retry. Engram consumes host lookup rows. When tap capture
    is enabled, the caller owns the BF16 ``target_hidden`` buffer and supplies
    ``tap_row_indices``. Prefill writes layers 37 through 39 to the selected
    rows. A negative source index leaves that output row untouched.
    """
    embedding.bind_dynamic(1, VOCAB_DYN)
    freqs_cos.bind_dynamic(2, ROPE_ROWS_DYN)
    freqs_sin.bind_dynamic(2, ROPE_ROWS_DYN)
    window_cache.bind_dynamic(2, WINDOW_PAGES)
    compressed_cache.bind_dynamic(1, BANKS)
    compressed_cache.bind_dynamic(2, PAGES)
    pool_block_ids.bind_dynamic(2, INDEX_POOL_BLOCKS_DYN)
    state_cache.bind_dynamic(2, STATE_BLOCKS_DYN)
    state_block_table.bind_dynamic(1, B_DYN)
    c2a_index_block_table.bind_dynamic(1, B_DYN)
    c2a_index_block_table.bind_dynamic(2, C2A_TABLE_DYN)
    c1a_index_block_table.bind_dynamic(1, B_DYN)
    c1a_index_block_table.bind_dynamic(2, C1A_TABLE_DYN)
    query_start_loc.bind_dynamic(2, Q_START_DYN)
    recv_meta_buffer = pld.alloc_window_buffer([RANKS, META_SLOTS], dtype=pl.INT32)
    recv_x_buffer = pld.alloc_window_buffer([ROUTED_RECV_ROWS, D], dtype=pl.INT8)
    recv_weights_buffer = pld.alloc_window_buffer([ROUTED_RECV_ROWS, AUX_WIDTH], dtype=pl.FP32)
    arrived_buffer = pld.alloc_window_buffer([RANKS, 128], dtype=pl.INT32)
    data_arrived_buffer = pld.alloc_window_buffer([RANKS, LOCAL_EXPERTS, 128], dtype=pl.INT32)
    routed_output_buffer = pld.alloc_window_buffer([MOE_TOKENS * TOPK, D], dtype=pl.BF16)
    combine_arrived_buffer = pld.alloc_window_buffer([RANKS, LOCAL_EXPERTS, 128], dtype=pl.INT32)
    attention_window_buffer = pld.alloc_window_buffer([PREFILL_MAX_TOKENS, ATTN_PARTIAL_WIDTH], dtype=pl.BF16)
    attention_arrived_buffer = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    ffn_window_buffer = pld.alloc_window_buffer([PREFILL_MAX_TOKENS, D], dtype=pl.BF16)
    ffn_arrived_buffer = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    head_hidden_buffer = pld.alloc_window_buffer([GROUP_LOGIT_ROWS, D], dtype=pl.BF16)
    head_hidden_done_buffer = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    head_logits_buffer = pld.alloc_window_buffer([16, VOCAB], dtype=pl.FP32)
    head_logits_done_buffer = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    eplb_mapping_ph = pl.create_tensor([EPLB_BANK_ROWS, N_RANKS], dtype=pl.INT32)
    eplb_replicas_ph = pl.create_tensor([EPLB_BANK_ROWS], dtype=pl.INT32)
    eplb_load_ph = pl.create_tensor([RANKS, EPLB_LAYERS, META_SLOTS], dtype=pl.INT32)
    eplb_control_ph = pl.create_tensor([2], dtype=pl.INT32)
    for rank in pl.range(pld.world_size()):
        recv_meta = pld.window(recv_meta_buffer, [RANKS, META_SLOTS], dtype=pl.INT32)
        recv_x = pld.window(recv_x_buffer, [ROUTED_RECV_ROWS, D], dtype=pl.INT8)
        recv_weights = pld.window(recv_weights_buffer, [ROUTED_RECV_ROWS, AUX_WIDTH], dtype=pl.FP32)
        arrived = pld.window(arrived_buffer, [RANKS, 128], dtype=pl.INT32)
        data_arrived = pld.window(data_arrived_buffer, [RANKS, LOCAL_EXPERTS, 128], dtype=pl.INT32)
        routed_output = pld.window(routed_output_buffer, [MOE_TOKENS * TOPK, D], dtype=pl.BF16)
        combine_arrived = pld.window(combine_arrived_buffer, [RANKS, LOCAL_EXPERTS, 128], dtype=pl.INT32)
        attention_window = pld.window(attention_window_buffer, [PREFILL_MAX_TOKENS, ATTN_PARTIAL_WIDTH], dtype=pl.BF16)
        attention_arrived = pld.window(attention_arrived_buffer, [TP_SIZE, 1], dtype=pl.INT32)
        ffn_window = pld.window(ffn_window_buffer, [PREFILL_MAX_TOKENS, D], dtype=pl.BF16)
        ffn_arrived = pld.window(ffn_arrived_buffer, [TP_SIZE, 1], dtype=pl.INT32)
        head_hidden = pld.window(head_hidden_buffer, [GROUP_LOGIT_ROWS, D], dtype=pl.BF16)
        head_hidden_done = pld.window(head_hidden_done_buffer, [TP_SIZE, 1], dtype=pl.INT32)
        head_logits = pld.window(head_logits_buffer, [16, VOCAB], dtype=pl.FP32)
        head_logits_done = pld.window(head_logits_done_buffer, [TP_SIZE, 1], dtype=pl.INT32)
        if execute_layers != 0:
            l2_prefill_fwd(
                embedding[rank], engram_unique[rank], engram_inverse[rank],
                engram_wkv[rank], engram_weight[rank], engram_rotation[rank],
                embedding_ids[rank], initial_pre[rank], identity_rows[rank],
                hc_attn_fn[rank], hc_attn_scale[rank], hc_attn_base[rank], attn_norm_weight[rank],
                wq_a[rank], wq_a_scale[rank], q_norm_weight[rank], wq_b[rank],
                wq_b_scale[rank], wkv[rank], wkv_scale[rank], kv_norm_weight[rank],
                attn_sink[rank], wo_a[rank], wo_b[rank],
                c2a_compressor_wkv[rank], c2a_compressor_wgate[rank],
                c1a_compressor_wkv[rank], compressor_norm_weight[rank],
                index_wk[rank], index_norm_weight[rank], index_wq_b[rank],
                index_wq_b_scale[rank], index_weights_proj[rank],
                hc_ffn_fn[rank], hc_ffn_scale[rank], hc_ffn_base[rank],
                ffn_norm_weight[rank], gate_weight[rank], correction_bias[rank],
                routed_w1[rank], routed_w1_scale[rank], routed_w2[rank],
                routed_w2_scale[rank], routed_w3[rank], routed_w3_scale[rank],
                shared_w13[rank], shared_w1_scale[rank], shared_w2[rank],
                shared_w2_scale[rank], shared_w3_scale[rank],
                layer_range[rank], topk_indices[rank], pool_block_ids[rank], pool_block_counts[rank],
                moe_statistics[rank], moe_gate_inputs[rank], moe_route_indices[rank], moe_route_weights[rank],
                counts[rank], replay_rows[rank], position_ids[rank],
                freqs_cos[rank], freqs_sin[rank],
                window_slots[rank], window_indices[rank], c2a_compressed_slots[rank],
                c1a_compressed_slots[rank], token_to_req_indices[rank],
                query_start_loc[rank], c2a_index_block_table[rank],
                c1a_index_block_table[rank], state_block_table[rank],
                final_norm_weight[rank], lm_head_weight[rank], logit_rows[rank],
                sampling_temperatures[rank], sampling_top_ks[rank], sampling_top_ps[rank],
                sampling_seeds[rank], sampling_positions[rank],
                recv_meta, recv_x, recv_weights, arrived, data_arrived, routed_output, combine_arrived,
                attention_window, attention_arrived,
                head_hidden, head_hidden_done, head_logits, head_logits_done,
                ffn_window, ffn_arrived,
                tap_row_indices[rank],
                eplb_mapping_ph, eplb_replicas_ph, eplb_control_ph,
                target_hidden[rank],
                engram_lookup[rank],
                window_cache[rank], window_scales[rank], compressed_cache[rank], compressed_scales[rank],
                index_cache[rank], index_scales[rank], state_cache[rank],
                x_hc_out[rank], eplb_load_ph[rank], attn_hc_out[rank], pre_mix_out[rank],
                logits[rank], sampled_ids[rank],
                rank, sample_dp_mask,
                device=rank,
            )


@pl.jit.host
def l3_prefill_fwd_eplb(
    embedding: pl.Tensor[[RANKS, VOCAB_DYN, D], pl.BF16],
    engram_unique: pl.Tensor[[RANKS, CAPACITY * DICT_ROWS_PER_TOKEN, ENGRAM_WIDTH], pl.BF16],
    engram_inverse: pl.Tensor[[RANKS, 1 + 2 * CAPACITY * ENGRAM_HEADS], pl.INT32],
    engram_wkv: pl.Tensor[[RANKS, 2, ENGRAM_K, KV_OUT], pl.BF16, pl.NZ],
    engram_weight: pl.Tensor[[RANKS, 2, HC_MULT, D], pl.FP32],
    engram_rotation: pl.Tensor[[RANKS, D // 32, 32, 32], pl.FP32],
    embedding_ids: pl.Tensor[[RANKS, CAPACITY], pl.INT64],
    initial_pre: pl.Tensor[[RANKS, CAPACITY, HC_MULT], pl.FP32],
    identity_rows: pl.Tensor[[RANKS, CAPACITY], pl.INT32],
    hc_attn_fn: pl.Tensor[[RANKS, N_LAYERS * MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[RANKS, N_LAYERS * 3], pl.FP32],
    hc_attn_base: pl.Tensor[[RANKS, N_LAYERS * MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[RANKS, N_LAYERS * D], pl.BF16],
    wq_a: pl.Tensor[[RANKS, N_LAYERS, D, Q_LORA], QA_KV_DTYPE, pl.NZ],
    wq_a_scale: pl.Tensor[[RANKS, N_LAYERS * (1), Q_LORA], pl.FP32],
    q_norm_weight: pl.Tensor[[RANKS, N_LAYERS * Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[RANKS, N_LAYERS, Q_LORA, LOCAL_H * HEAD_DIM], pl.INT8, pl.NZ],
    wq_b_scale: pl.Tensor[[RANKS, N_LAYERS * (1), LOCAL_H * HEAD_DIM], pl.FP32],
    wkv: pl.Tensor[[RANKS, N_LAYERS, D, HEAD_DIM], QA_KV_DTYPE, pl.NZ],
    wkv_scale: pl.Tensor[[RANKS, N_LAYERS * (1), HEAD_DIM], pl.FP32],
    kv_norm_weight: pl.Tensor[[RANKS, N_LAYERS * HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[RANKS, N_LAYERS * LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[RANKS, N_LAYERS * LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], pl.BF16, pl.NZ],
    wo_b: pl.Tensor[[RANKS, N_LAYERS, LOCAL_O_WIDTH, D], pl.BF16, pl.NZ],
    c2a_compressor_wkv: pl.Tensor[[RANKS, C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16],
    c2a_compressor_wgate: pl.Tensor[[RANKS, C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16],
    c1a_compressor_wkv: pl.Tensor[[RANKS, D, HEAD_DIM], pl.BF16],
    compressor_norm_weight: pl.Tensor[[RANKS, KV_SOURCE_COUNT * HEAD_DIM], pl.BF16],
    index_wk: pl.Tensor[[RANKS, INDEX_SOURCE_COUNT, HEAD_DIM, INDEX_DIM], pl.BF16],
    index_norm_weight: pl.Tensor[[RANKS, INDEX_SOURCE_COUNT * INDEX_DIM], pl.BF16],
    index_wq_b: pl.Tensor[[RANKS, INDEX_SOURCE_COUNT, Q_LORA, INDEX_H * INDEX_DIM], pl.INT8],
    index_wq_b_scale: pl.Tensor[[RANKS, INDEX_SOURCE_COUNT * (1), INDEX_H * INDEX_DIM], pl.FP32],
    index_weights_proj: pl.Tensor[[RANKS, INDEX_SOURCE_COUNT, D, INDEX_H], pl.BF16],
    hc_ffn_fn: pl.Tensor[[RANKS, N_LAYERS * MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[RANKS, N_LAYERS * 3], pl.FP32],
    hc_ffn_base: pl.Tensor[[RANKS, N_LAYERS * MIX_HC], pl.FP32],
    ffn_norm_weight: pl.Tensor[[RANKS, N_LAYERS * D], pl.BF16],
    gate_weight: pl.Tensor[[RANKS, N_LAYERS * N_EXPERTS, D], pl.FP32],
    correction_bias: pl.Tensor[[RANKS, N_LAYERS * N_EXPERTS], pl.FP32],
    routed_w1: pl.Tensor[[RANKS, N_LAYERS * LOCAL_EXPERTS, ROUTED_UP_K, ROUTED_UP_N], pl.INT8, ROUTED_LAYOUT],
    routed_w1_scale: pl.Tensor[[RANKS, N_LAYERS * (LOCAL_EXPERTS * (1)), MOE_INTER], pl.FP32],
    routed_w2: pl.Tensor[[RANKS, N_LAYERS * LOCAL_EXPERTS, ROUTED_DOWN_K, ROUTED_DOWN_N], pl.INT8, ROUTED_LAYOUT],
    routed_w2_scale: pl.Tensor[[RANKS, N_LAYERS * (LOCAL_EXPERTS * (1)), D], pl.FP32],
    routed_w3: pl.Tensor[[RANKS, N_LAYERS * LOCAL_EXPERTS, ROUTED_UP_K, ROUTED_UP_N], pl.INT8, ROUTED_LAYOUT],
    routed_w3_scale: pl.Tensor[[RANKS, N_LAYERS * (LOCAL_EXPERTS * (1)), MOE_INTER], pl.FP32],
    shared_w13: pl.Tensor[[RANKS, N_LAYERS, D, 2 * MOE_INTER], pl.INT8, pl.NZ],
    shared_w1_scale: pl.Tensor[[RANKS, N_LAYERS * (1), MOE_INTER], pl.FP32],
    shared_w2: pl.Tensor[[RANKS, N_LAYERS, MOE_INTER, D], pl.INT8, pl.NZ],
    shared_w2_scale: pl.Tensor[[RANKS, N_LAYERS * (1), D], pl.FP32],
    shared_w3_scale: pl.Tensor[[RANKS, N_LAYERS * (1), MOE_INTER], pl.FP32],
    layer_range: pl.Tensor[[RANKS, 2], pl.INT32],
    counts: pl.Tensor[[RANKS, 2], pl.INT32],
    replay_rows: pl.Tensor[[RANKS, CAPACITY], pl.INT32],
    position_ids: pl.Tensor[[RANKS, 2, CAPACITY], pl.INT32],
    freqs_cos: pl.Tensor[[RANKS, 2, ROPE_ROWS_DYN, 32], pl.FP32],
    freqs_sin: pl.Tensor[[RANKS, 2, ROPE_ROWS_DYN, 32], pl.FP32],
    window_slots: pl.Tensor[[RANKS, 2, CAPACITY], pl.INT64],
    window_indices: pl.Tensor[[RANKS, 2, CAPACITY, 128], pl.INT32],
    c2a_compressed_slots: pl.Tensor[[RANKS, CAPACITY], pl.INT64],
    c1a_compressed_slots: pl.Tensor[[RANKS, CAPACITY], pl.INT64],
    token_to_req_indices: pl.Tensor[[RANKS, 2, CAPACITY], pl.INT32],
    query_start_loc: pl.Tensor[[RANKS, 2, Q_START_DYN], pl.INT32],
    c2a_index_block_table: pl.Tensor[[RANKS, B_DYN, C2A_TABLE_DYN], pl.INT32],
    c1a_index_block_table: pl.Tensor[[RANKS, B_DYN, C1A_TABLE_DYN], pl.INT32],
    state_block_table: pl.Tensor[[RANKS, B_DYN, 1], pl.INT32],
    final_norm_weight: pl.Tensor[[RANKS, D], pl.BF16],
    lm_head_weight: pl.Tensor[[RANKS, VOCAB_PER_TP, D], pl.BF16],
    logit_rows: pl.Tensor[[RANKS, 16], pl.INT32],
    sampling_temperatures: pl.Tensor[[RANKS, 16], pl.FP32],
    sampling_top_ks: pl.Tensor[[RANKS, 16], pl.INT32],
    sampling_top_ps: pl.Tensor[[RANKS, 16], pl.FP32],
    sampling_seeds: pl.Tensor[[RANKS, 16], pl.INT64],
    sampling_positions: pl.Tensor[[RANKS, 16], pl.INT32],
    tap_row_indices: pl.Tensor[[RANKS, TAP_ROWS_DYN], pl.INT32],
    eplb_mapping: pl.Tensor[[RANKS, EPLB_BANK_ROWS, N_RANKS], pl.INT32],
    eplb_replicas: pl.Tensor[[RANKS, EPLB_BANK_ROWS], pl.INT32],
    eplb_control: pl.Tensor[[RANKS, 2], pl.INT32],
    engram_lookup: pl.InOut[pl.Tensor[[RANKS, 2, CAPACITY, ENGRAM_K], pl.BF16]],
    topk_indices: pl.InOut[pl.Tensor[[RANKS, CAPACITY, INDEX_TOPK], pl.INT32]],
    pool_block_ids: pl.InOut[pl.Tensor[[RANKS, CAPACITY, INDEX_POOL_BLOCKS_DYN], pl.INT32]],
    pool_block_counts: pl.InOut[pl.Tensor[[RANKS, CAPACITY], pl.INT32]],
    moe_statistics: pl.InOut[pl.Tensor[[RANKS, N_LAYERS, MOE_ROUNDS, 3], pl.INT32]],
    moe_gate_inputs: pl.InOut[pl.Tensor[[RANKS, LOCAL_MOE_ROWS, D], pl.BF16]],
    moe_route_indices: pl.InOut[pl.Tensor[[RANKS, N_LAYERS, LOCAL_MOE_ROWS, ROUTE_WIDTH], pl.INT32]],
    moe_route_weights: pl.InOut[pl.Tensor[[RANKS, N_LAYERS, LOCAL_MOE_ROWS, ROUTE_WIDTH], pl.FP32]],
    window_cache: pl.InOut[pl.Tensor[[RANKS, 40, WINDOW_PAGES, 128, 1, 512], pl.UINT8]],
    window_scales: pl.InOut[pl.Tensor[[RANKS, 40, WINDOW_PAGES, 128, 1, 16], pl.BF16]],
    compressed_cache: pl.InOut[pl.Tensor[[RANKS, BANKS, PAGES, 128, 1, 256], pl.UINT8]],
    compressed_scales: pl.InOut[pl.Tensor[[RANKS, BANKS, PAGES, 128, 1, 32], pl.BF16]],
    index_cache: pl.InOut[pl.Tensor[[RANKS, BANKS, PAGES, 128, 1, 64], pl.UINT8]],
    index_scales: pl.InOut[pl.Tensor[[RANKS, BANKS, PAGES, 128, 1, 4], pl.UINT8]],
    state_cache: pl.InOut[pl.Tensor[[RANKS, 3, STATE_BLOCKS_DYN, C.STATE_CAPACITY, STATE_WIDTH], pl.FP32]],
    x_hc_out: pl.InOut[pl.Tensor[[RANKS, CAPACITY, HC_MULT, D], pl.FP32]],
    target_hidden: pl.InOut[pl.Tensor[[RANKS, TAP_ROWS_DYN, TAP_WIDTH], pl.BF16]],
    eplb_load: pl.InOut[pl.Tensor[[RANKS, EPLB_LAYERS, META_SLOTS], pl.INT32]],
    attn_hc_out: pl.Out[pl.Tensor[[RANKS, CAPACITY, HC_MULT, D], pl.FP32]],
    pre_mix_out: pl.Out[pl.Tensor[[RANKS, CAPACITY, HC_MULT], pl.FP32]],
    logits: pl.Out[pl.Tensor[[RANKS, 16, VOCAB], pl.FP32]],
    sampled_ids: pl.Out[pl.Tensor[[RANKS, 16, 8], pl.INT32]],
    execute_layers: pl.constexpr = 1,
    sample_dp_mask: pl.constexpr = (1 << C.DP_SIZE) - 1,
):
    """EPLB HOST ABI v2 entry for 40-layer A3 W8A8 prefill."""
    embedding.bind_dynamic(1, VOCAB_DYN)
    freqs_cos.bind_dynamic(2, ROPE_ROWS_DYN)
    freqs_sin.bind_dynamic(2, ROPE_ROWS_DYN)
    window_cache.bind_dynamic(2, WINDOW_PAGES)
    compressed_cache.bind_dynamic(1, BANKS)
    compressed_cache.bind_dynamic(2, PAGES)
    pool_block_ids.bind_dynamic(2, INDEX_POOL_BLOCKS_DYN)
    state_cache.bind_dynamic(2, STATE_BLOCKS_DYN)
    state_block_table.bind_dynamic(1, B_DYN)
    c2a_index_block_table.bind_dynamic(1, B_DYN)
    c2a_index_block_table.bind_dynamic(2, C2A_TABLE_DYN)
    c1a_index_block_table.bind_dynamic(1, B_DYN)
    c1a_index_block_table.bind_dynamic(2, C1A_TABLE_DYN)
    query_start_loc.bind_dynamic(2, Q_START_DYN)
    recv_meta_buffer = pld.alloc_window_buffer([RANKS, META_SLOTS], dtype=pl.INT32)
    recv_x_buffer = pld.alloc_window_buffer([ROUTED_RECV_ROWS, D], dtype=pl.INT8)
    recv_weights_buffer = pld.alloc_window_buffer([ROUTED_RECV_ROWS, AUX_WIDTH], dtype=pl.FP32)
    arrived_buffer = pld.alloc_window_buffer([RANKS, 128], dtype=pl.INT32)
    data_arrived_buffer = pld.alloc_window_buffer([RANKS, LOCAL_EXPERTS, 128], dtype=pl.INT32)
    routed_output_buffer = pld.alloc_window_buffer([MOE_TOKENS * TOPK, D], dtype=pl.BF16)
    combine_arrived_buffer = pld.alloc_window_buffer([RANKS, LOCAL_EXPERTS, 128], dtype=pl.INT32)
    attention_window_buffer = pld.alloc_window_buffer([PREFILL_MAX_TOKENS, ATTN_PARTIAL_WIDTH], dtype=pl.BF16)
    attention_arrived_buffer = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    ffn_window_buffer = pld.alloc_window_buffer([PREFILL_MAX_TOKENS, D], dtype=pl.BF16)
    ffn_arrived_buffer = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    head_hidden_buffer = pld.alloc_window_buffer([GROUP_LOGIT_ROWS, D], dtype=pl.BF16)
    head_hidden_done_buffer = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    head_logits_buffer = pld.alloc_window_buffer([16, VOCAB], dtype=pl.FP32)
    head_logits_done_buffer = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    for rank in pl.range(pld.world_size()):
        recv_meta = pld.window(recv_meta_buffer, [RANKS, META_SLOTS], dtype=pl.INT32)
        recv_x = pld.window(recv_x_buffer, [ROUTED_RECV_ROWS, D], dtype=pl.INT8)
        recv_weights = pld.window(recv_weights_buffer, [ROUTED_RECV_ROWS, AUX_WIDTH], dtype=pl.FP32)
        arrived = pld.window(arrived_buffer, [RANKS, 128], dtype=pl.INT32)
        data_arrived = pld.window(data_arrived_buffer, [RANKS, LOCAL_EXPERTS, 128], dtype=pl.INT32)
        routed_output = pld.window(routed_output_buffer, [MOE_TOKENS * TOPK, D], dtype=pl.BF16)
        combine_arrived = pld.window(combine_arrived_buffer, [RANKS, LOCAL_EXPERTS, 128], dtype=pl.INT32)
        attention_window = pld.window(attention_window_buffer, [PREFILL_MAX_TOKENS, ATTN_PARTIAL_WIDTH], dtype=pl.BF16)
        attention_arrived = pld.window(attention_arrived_buffer, [TP_SIZE, 1], dtype=pl.INT32)
        ffn_window = pld.window(ffn_window_buffer, [PREFILL_MAX_TOKENS, D], dtype=pl.BF16)
        ffn_arrived = pld.window(ffn_arrived_buffer, [TP_SIZE, 1], dtype=pl.INT32)
        head_hidden = pld.window(head_hidden_buffer, [GROUP_LOGIT_ROWS, D], dtype=pl.BF16)
        head_hidden_done = pld.window(head_hidden_done_buffer, [TP_SIZE, 1], dtype=pl.INT32)
        head_logits = pld.window(head_logits_buffer, [16, VOCAB], dtype=pl.FP32)
        head_logits_done = pld.window(head_logits_done_buffer, [TP_SIZE, 1], dtype=pl.INT32)
        if execute_layers != 0:
            l2_prefill_fwd(
                embedding[rank], engram_unique[rank], engram_inverse[rank],
                engram_wkv[rank], engram_weight[rank], engram_rotation[rank],
                embedding_ids[rank], initial_pre[rank], identity_rows[rank],
                hc_attn_fn[rank], hc_attn_scale[rank], hc_attn_base[rank], attn_norm_weight[rank],
                wq_a[rank], wq_a_scale[rank], q_norm_weight[rank], wq_b[rank],
                wq_b_scale[rank], wkv[rank], wkv_scale[rank], kv_norm_weight[rank],
                attn_sink[rank], wo_a[rank], wo_b[rank],
                c2a_compressor_wkv[rank], c2a_compressor_wgate[rank],
                c1a_compressor_wkv[rank], compressor_norm_weight[rank],
                index_wk[rank], index_norm_weight[rank], index_wq_b[rank],
                index_wq_b_scale[rank], index_weights_proj[rank],
                hc_ffn_fn[rank], hc_ffn_scale[rank], hc_ffn_base[rank],
                ffn_norm_weight[rank], gate_weight[rank], correction_bias[rank],
                routed_w1[rank], routed_w1_scale[rank], routed_w2[rank],
                routed_w2_scale[rank], routed_w3[rank], routed_w3_scale[rank],
                shared_w13[rank], shared_w1_scale[rank], shared_w2[rank],
                shared_w2_scale[rank], shared_w3_scale[rank],
                layer_range[rank], topk_indices[rank], pool_block_ids[rank], pool_block_counts[rank],
                moe_statistics[rank], moe_gate_inputs[rank], moe_route_indices[rank], moe_route_weights[rank],
                counts[rank], replay_rows[rank], position_ids[rank],
                freqs_cos[rank], freqs_sin[rank],
                window_slots[rank], window_indices[rank], c2a_compressed_slots[rank],
                c1a_compressed_slots[rank], token_to_req_indices[rank],
                query_start_loc[rank], c2a_index_block_table[rank],
                c1a_index_block_table[rank], state_block_table[rank],
                final_norm_weight[rank], lm_head_weight[rank], logit_rows[rank],
                sampling_temperatures[rank], sampling_top_ks[rank], sampling_top_ps[rank],
                sampling_seeds[rank], sampling_positions[rank],
                recv_meta, recv_x, recv_weights, arrived, data_arrived, routed_output, combine_arrived,
                attention_window, attention_arrived,
                head_hidden, head_hidden_done, head_logits, head_logits_done,
                ffn_window, ffn_arrived,
                tap_row_indices[rank],
                eplb_mapping[rank], eplb_replicas[rank], eplb_control[rank],
                target_hidden[rank],
                engram_lookup[rank],
                window_cache[rank], window_scales[rank], compressed_cache[rank], compressed_scales[rank],
                index_cache[rank], index_scales[rank], state_cache[rank],
                x_hc_out[rank], eplb_load[rank], attn_hc_out[rank], pre_mix_out[rank],
                logits[rank], sampled_ids[rank],
                rank, sample_dp_mask,
                device=rank,
            )


@pl.jit
def _validate_history_banks(
    marks: pl.Tensor[[4, 64], pl.UINT8],
    pool: pl.InOut[pl.Tensor[[BANKS, PAGES, 128, 1, 64], pl.UINT8]],
):
    stride = pl.tensor.dim(pool, 1)
    for slot in pl.range(4):
        pages = stride + (slot // 3) * (pl.tensor.dim(pool, 0) - 4) * stride
        view = _history_bank(pool, slot, pages, 64)
        rows = pages * 128
        flat = pl.reshape(view, [rows, 64])
        for page in pl.range(pages):
            with pl.at(level=pl.Level.CORE_GROUP):
                marker = pl.load(marks, [slot, 0], [1, 64])
                pl.store(marker, [page * 128, 0], flat)
    return pool


if __name__ == "__main__":
    from sparse_attention import validate_window_publish

    parser = argparse.ArgumentParser(description="Validate packed Prefill replay and cache publication.")
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a2a3"], default="a2a3")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    args = parser.parse_args()
    validate_decoder_replay(args.device, sim=args.execution_mode)
    validate_window_publish(args)

    import torch
    from golden import TensorSpec, run

    marks = torch.arange(4 * 64, dtype=torch.uint8).reshape(4, 64)

    def golden_banks(tensors):
        pool = tensors["pool"]
        pool[:3, :, 0, 0] = marks[:3, None]
        pool[3:, :, 0, 0] = marks[3]

    for banks in (4, 5):
        pool = torch.full((banks, 2, 128, 1, 64), 177, dtype=torch.uint8)
        specs = [TensorSpec("marks", list(marks.shape), marks.dtype, init_value=marks),
                 TensorSpec("pool", list(pool.shape), pool.dtype, init_value=pool)]
        config = dict(backend_type=args.backend_type, execution_mode=args.execution_mode, device_id=args.device)
        result = run(_validate_history_banks, specs, golden_fn=golden_banks, rtol=0, atol=0, config=config)
        if not result.passed:
            raise RuntimeError(result.error)

    hidden = torch.randint(-64, 65, (3, 4, HC_MULT, D), generator=torch.Generator().manual_seed(38)).float()
    rows = torch.tensor([2, -1], dtype=torch.int32)
    target = torch.full((2, TAP_WIDTH), -71.0, dtype=torch.bfloat16)

    def golden_taps(tensors):
        tensors["target"][0].copy_(hidden[:, 2].mean(dim=1).flatten().bfloat16())

    result = run(_validate_layer_taps, [
        TensorSpec(name, list(value.shape), value.dtype, init_value=value)
        for name, value in (("hidden", hidden), ("rows", rows), ("target", target))
    ], golden_fn=golden_taps, rtol=0, atol=0,
        config=dict(backend_type=args.backend_type, execution_mode=args.execution_mode, device_id=args.device))
    if not result.passed:
        raise SystemExit(result.error or 1)
