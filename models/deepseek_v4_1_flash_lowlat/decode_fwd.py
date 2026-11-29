# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# ci: no-sim
"""Forty-layer target decode with one L2 orchestration per rank."""

import re
from pathlib import Path

import pypto.language as pl
import pypto.language.distributed as pld
import torch
from golden import ScalarSpec, TensorSpec

from models.deepseek_v4_1_flash_lowlat.attention import (
    attention, attention_geometry, attention_weight_specs, compression_weight_specs, index_weight_specs,
)
from models.deepseek_v4_1_flash_lowlat.collectives import COMM_MODES, LANES
from models.deepseek_v4_1_flash_lowlat.compressor import FIXTURE_HISTORY, STATE_RING
from models.deepseek_v4_1_flash_lowlat.config import (
    C1A_STORAGE_ROWS, C2A_STORAGE_ROWS, COMPRESSED_CACHE_BYTES, D, DSPARK_TARGET_LAYER_IDS, ENGRAM_K, EXPERTS, HC_MULT, HEAD_DIM,
    INDEX_ROW_BYTES, INDEX_SOURCE_LAYERS, KV_SOURCE_LAYERS, LAYERS, ROUTE_TOPK, VOCAB, WINDOW_CACHE_BYTES,
)
from models.deepseek_v4_1_flash_lowlat.decode_indexer import POOL, TOP
from models.deepseek_v4_1_flash_lowlat.decode_shapes import MAX_ROUTES, M_TILE, SIGNAL_WORDS
from models.deepseek_v4_1_flash_lowlat.engram import (
    ENGRAM_ROW_WIDTH, ENGRAM_TABLE_ROWS, engram_gate_apply, engram_lookup_async, engram_project_async,
)
from models.deepseek_v4_1_flash_lowlat.hc import MESH_OVERLAP, SPLIT_RMS, embed_tokens
from models.deepseek_v4_1_flash_lowlat.lm_head import PAIR_WORDS
from models.deepseek_v4_1_flash_lowlat.moe import build as moe_build
from models.deepseek_v4_1_flash_lowlat.moe import moe_layer
from models.deepseek_v4_1_flash_lowlat.projection import rms_input_buffers
from models.deepseek_v4_1_flash_lowlat.single_layer import sample_layer
from models.deepseek_v4_1_flash_lowlat.swa import UNION_TILE
from models.deepseek_v4_1_flash_lowlat.utils import FP8
from models.deepseek_v4_1_flash_lowlat.validation import audit_collective_codegen, validate

EMBED_TILE = 128
TAP_WIDTH = 3 * D


@pl.jit.inline(auto_scope=False)
def capture_tap(x: pl.Tensor, request: pl.Tensor, taps: pl.Tensor, col_offset: pl.Scalar[pl.INDEX], rows: pl.constexpr):
    flat = pl.reshape(x, [M_TILE * HC_MULT, D])
    with pl.spmd(rows, name_hint="target_hidden_tap", allow_early_resolve=True):
        row = pl.tile.get_block_idx()
        if row < pl.read(request, [1]):
            for col in pl.range(0, D, EMBED_TILE):
                chunk = flat[row * HC_MULT : (row + 1) * HC_MULT, col : col + EMBED_TILE]
                avg = pl.mul(pl.col_sum(chunk), 0.25)
                taps[row : row + 1, col_offset + col : col_offset + col + EMBED_TILE] = pl.cast(
                    avg, pl.BF16, mode="rint",
                )


@pl.jit.inline(auto_scope=False)
def target_decode_forward(
    norm: pl.Tensor, linear: pl.Tensor, gain: pl.Tensor, bias: pl.Tensor,
    qa: pl.Tensor, sa: pl.Tensor, qb: pl.Tensor, sb: pl.Tensor,
    kv: pl.Tensor, skv: pl.Tensor, qnorm: pl.Tensor, kvnorm: pl.Tensor,
    sink: pl.Tensor, wa: pl.Tensor, swa_scale: pl.Tensor, wb: pl.Tensor,
    swb: pl.Tensor, ffn_norm: pl.Tensor, ffn_linear: pl.Tensor, ffn_coeff_scale: pl.Tensor,
    ffn_coeff_bias: pl.Tensor, ffn_router: pl.Tensor, ffn_router_bias: pl.Tensor, ffn_shared_w1: pl.Tensor,
    ffn_shared_s1: pl.Tensor, ffn_shared_w3: pl.Tensor, ffn_shared_s3: pl.Tensor, ffn_shared_w2: pl.Tensor,
    ffn_shared_s2: pl.Tensor, ffn_w1: pl.Tensor, ffn_s1: pl.Tensor, ffn_w3: pl.Tensor,
    ffn_s3: pl.Tensor, ffn_w2: pl.Tensor, ffn_s2: pl.Tensor, cmpw: pl.Tensor,
    cmpgate: pl.Tensor, cmpnorm: pl.Tensor, index_key: pl.Tensor, index_norm: pl.Tensor,
    idxq: pl.Tensor, idxs: pl.Tensor, idxw: pl.Tensor, embedding: pl.Tensor,
    token_ids: pl.Tensor, epoch: pl.Tensor, index_epoch: pl.Tensor, engram_epoch: pl.Tensor,
    head_epoch: pl.Tensor, request: pl.Tensor, ones: pl.Tensor, active: pl.Tensor,
    cos: pl.Tensor, sin: pl.Tensor, slots: pl.Tensor, cache: pl.InOut[pl.Tensor],
    union_slots: pl.Tensor, key_positions: pl.Tensor, positions: pl.Tensor, cmp_cos: pl.Tensor,
    cmp_sin: pl.Tensor, ring: pl.Tensor, pending: pl.InOut[pl.Tensor], cmp: pl.InOut[pl.Tensor],
    idx: pl.InOut[pl.Tensor], pages: pl.Tensor, engram_ids: pl.Tensor, engram_table: pl.Tensor,
    engram_scales: pl.Tensor, engram_wkv: pl.Tensor, engram_codes: pl.Tensor, engram_weight: pl.Tensor,
    head_norm: pl.Tensor, head_weight: pl.Tensor, taps: pl.Out[pl.Tensor], sampled: pl.Out[pl.Tensor],
    a_rs: pld.DistributedTensor, a_ag: pld.DistributedTensor, a_sig: pld.DistributedTensor,
    m_rs: pld.DistributedTensor, m_ag: pld.DistributedTensor, m_sig: pld.DistributedTensor,
    row_win: pld.DistributedTensor, pool_win: pld.DistributedTensor, i_sig: pld.DistributedTensor,
    e_value: pld.DistributedTensor, e_vsig: pld.DistributedTensor, e_stats: pld.DistributedTensor,
    e_ssig: pld.DistributedTensor, pairs: pld.DistributedTensor, h_sig: pld.DistributedTensor,
    host_table: pld.DistributedTensor, rank: pl.Scalar[pl.INT32],
    tp: pl.constexpr, rows: pl.constexpr, width: pl.constexpr, heads: pl.constexpr, q_width: pl.constexpr,
    packed_q: pl.constexpr, padded_heads: pl.constexpr, groups: pl.constexpr, o_width: pl.constexpr, inter: pl.constexpr,
    valid: pl.constexpr, vocab: pl.constexpr, engram_n: pl.constexpr, wire_width: pl.constexpr,
    comm_mode: pl.constexpr, use_union_kv: pl.constexpr, table_memory: pl.constexpr,
    layer_offset: pl.Scalar[pl.INDEX], index_offset: pl.Scalar[pl.INDEX],
    engram_offset: pl.Scalar[pl.INDEX], head_offset: pl.Scalar[pl.INDEX],
):
    """Advance attention and MoE epochs per layer and sparse epochs per publication."""
    lookup_l1 = pl.create_tensor([M_TILE, ENGRAM_K], dtype=pl.BF16)
    lookup_l14 = pl.create_tensor([M_TILE, ENGRAM_K], dtype=pl.BF16)
    lookup_l1, _ = engram_lookup_async(
        engram_ids[0], engram_table, host_table, engram_scales, lookup_l1, rank, 0, tp, rows, table_memory,
    )
    lookup_l14, _ = engram_lookup_async(
        engram_ids[1], engram_table, host_table, engram_scales, lookup_l14, rank, 1, tp, rows, table_memory,
    )
    eng_l1, sq_l1, l1_ready, l1_sent = engram_project_async(
        lookup_l1, engram_wkv[0], engram_codes[0], ones, active, e_value, e_vsig,
        rank, engram_epoch, tp, rows, width, engram_n, engram_offset,
    )
    eng_l14, sq_l14, l14_ready, l14_sent = engram_project_async(
        lookup_l14, engram_wkv[1], engram_codes[1], ones, active, e_value, e_vsig,
        rank, engram_epoch, tp, rows, width, engram_n, engram_offset + 1,
    )
    x, pre = embed_tokens(embedding, token_ids, rows, VOCAB)
    top_bank = pl.create_tensor([8, rows, TOP], dtype=pl.INT32)
    pool = pl.create_tensor([rows, POOL], dtype=pl.INT32)
    prior_top = pl.system.task_invalid()
    prior_cache = pl.system.task_invalid()
    prior_pool = pl.system.task_invalid()
    previous_sent = pl.system.task_invalid()
    prepare = 0
    if comm_mode == "mesh":
        if SPLIT_RMS != 0 and tp == 8 and rows <= 6:
            if pl.system.available_aiv_count() >= 32:
                prepare = 1
    state_z, state_squares = rms_input_buffers(rows, D)
    for layer in pl.range(LAYERS):
        if layer == 1:
            updated = pl.create_tensor([M_TILE, HC_MULT, D], dtype=pl.FP32)
            x = engram_gate_apply(
                eng_l1, sq_l1, x, engram_weight[0], updated, e_value, e_vsig, e_stats, e_ssig,
                rank, engram_epoch, tp, rows, width, rows * HC_MULT, wire_width, l1_ready, l1_sent, engram_offset,
            )
        elif layer == 14:
            updated = pl.create_tensor([M_TILE, HC_MULT, D], dtype=pl.FP32)
            x = engram_gate_apply(
                eng_l14, sq_l14, x, engram_weight[1], updated, e_value, e_vsig, e_stats, e_ssig,
                rank, engram_epoch, tp, rows, width, rows * HC_MULT, wire_width, l14_ready, l14_sent, engram_offset + 1,
            )
        if layer >= 37:
            tap_col = (layer - 37) * D
            capture_tap(x, request, taps, tap_col, rows)

        kv_source = 3
        index_source = 3 + (layer - 20) // 4
        if layer < 20:
            kv_source = pl.max(0, (layer - 2) // 6)
            index_source = kv_source
        rope_source = pl.min(layer // 2, 1)
        attn_pre = pl.create_tensor([rows, HC_MULT], dtype=pl.FP32)
        attn_out = pl.create_tensor([M_TILE, HC_MULT, D], dtype=pl.FP32)
        attn_z, attn_squares = rms_input_buffers(rows, D)
        use_prepared = prepare
        if layer <= 1 or layer == 14:
            use_prepared = 0
        attn_pre, attn_out, prior_top, prior_cache, prior_pool, attn_sent = attention(
            x, pre, norm[layer], linear[layer], gain[layer], bias[layer], ones, active,
            qa[layer], sa[layer], qb[layer], sb[layer], kv[layer], skv[layer], qnorm[layer], kvnorm[layer],
            cos[rope_source], sin[rope_source], slots[layer], cache[layer], union_slots[layer], key_positions,
            positions, sink[layer], wa[layer], swa_scale[layer], wb[layer], swb[layer],
            cmpw[kv_source], cmpgate[kv_source], cmpnorm[kv_source], index_key[kv_source], index_norm[kv_source],
            cmp_cos[kv_source], cmp_sin[kv_source], ring[kv_source], pending[kv_source],
            cmp[kv_source], idx[kv_source], pages[kv_source], request,
            idxq[index_source], idxs[index_source], idxw[index_source], top_bank[index_source], pool,
            attn_pre, attn_out, a_rs, a_ag, a_sig, row_win, pool_win, i_sig,
            rank, epoch, index_epoch, layer, layer_offset + layer, index_offset + index_source, tp, rows, width, heads, q_width,
            packed_q, padded_heads, groups, o_width, comm_mode, use_union_kv, prior_top, prior_cache, prior_pool, previous_sent,
            state_z, state_squares, use_prepared, attn_z, attn_squares, prepare,
        )
        next_pre = pl.create_tensor([rows, HC_MULT], dtype=pl.FP32)
        next_state = pl.create_tensor([M_TILE, HC_MULT, D], dtype=pl.FP32)
        state_z, state_squares = rms_input_buffers(rows, D)
        prepare_next = prepare
        if layer == 0 or layer == 13 or layer == LAYERS - 1:
            prepare_next = 0
        pre, x, previous_sent = moe_layer(
            attn_out, attn_pre, ffn_norm[layer], ffn_linear[layer], ffn_coeff_scale[layer], ffn_coeff_bias[layer],
            ones, active, ffn_router[layer], ffn_router_bias[layer],
            ffn_shared_w1[layer], ffn_shared_s1[layer], ffn_shared_w3[layer], ffn_shared_s3[layer],
            ffn_shared_w2[layer], ffn_shared_s2[layer],
            ffn_w1[layer], ffn_s1[layer], ffn_w3[layer], ffn_s3[layer], ffn_w2[layer], ffn_s2[layer],
            next_pre, next_state, m_rs, m_ag, m_sig, rank, epoch, tp, rows, width, inter, valid, comm_mode, layer_offset + layer, EXPERTS, ROUTE_TOPK, MAX_ROUTES, attn_sent,
            attn_z, attn_squares, prepare, state_z, state_squares, prepare_next,
        )
    if comm_mode == "mesh":
        if MESH_OVERLAP and tp == 8:
            # Keep the final publication in this scope's completion chain.
            last_mesh_send = pl.system.task_dummy(deps=[previous_sent])
    sampled = sample_layer(x, pre, head_norm, head_weight, sampled, pairs, h_sig, rank, head_epoch, tp, rows, vocab, head_offset)
    return taps, sampled, cache, cmp, idx, pending


@pl.jit(auto_scope=False)
def target_decode_rank(
    norm: pl.Tensor, linear: pl.Tensor, gain: pl.Tensor, bias: pl.Tensor, qa: pl.Tensor, sa: pl.Tensor,
    qb: pl.Tensor, sb: pl.Tensor, kv: pl.Tensor, skv: pl.Tensor, qnorm: pl.Tensor, kvnorm: pl.Tensor,
    sink: pl.Tensor, wa: pl.Tensor, swa_scale: pl.Tensor, wb: pl.Tensor, swb: pl.Tensor,
    ffn_norm: pl.Tensor, ffn_linear: pl.Tensor, ffn_coeff_scale: pl.Tensor, ffn_coeff_bias: pl.Tensor,
    ffn_router: pl.Tensor, ffn_router_bias: pl.Tensor, ffn_shared_w1: pl.Tensor,
    ffn_shared_s1: pl.Tensor, ffn_shared_w3: pl.Tensor, ffn_shared_s3: pl.Tensor,
    ffn_shared_w2: pl.Tensor, ffn_shared_s2: pl.Tensor, ffn_w1: pl.Tensor, ffn_s1: pl.Tensor,
    ffn_w3: pl.Tensor, ffn_s3: pl.Tensor, ffn_w2: pl.Tensor, ffn_s2: pl.Tensor, cmpw: pl.Tensor,
    cmpgate: pl.Tensor, cmpnorm: pl.Tensor, index_key: pl.Tensor, index_norm: pl.Tensor,
    idxq: pl.Tensor, idxs: pl.Tensor, idxw: pl.Tensor, embedding: pl.Tensor, token_ids: pl.Tensor,
    epoch: pl.Tensor, index_epoch: pl.Tensor, engram_epoch: pl.Tensor, head_epoch: pl.Tensor,
    request: pl.Tensor, ones: pl.Tensor, active: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor,
    slots: pl.Tensor, cache: pl.InOut[pl.Tensor], union_slots: pl.Tensor, key_positions: pl.Tensor,
    positions: pl.Tensor, cmp_cos: pl.Tensor, cmp_sin: pl.Tensor, ring: pl.Tensor,
    pending: pl.InOut[pl.Tensor], cmp: pl.InOut[pl.Tensor], idx: pl.InOut[pl.Tensor], pages: pl.Tensor,
    engram_ids: pl.Tensor, engram_table: pl.Tensor, engram_scales: pl.Tensor, engram_wkv: pl.Tensor,
    engram_codes: pl.Tensor, engram_weight: pl.Tensor, head_norm: pl.Tensor, head_weight: pl.Tensor,
    taps: pl.Out[pl.Tensor], sampled: pl.Out[pl.Tensor], a_rs: pld.DistributedTensor,
    a_ag: pld.DistributedTensor, a_sig: pld.DistributedTensor, m_rs: pld.DistributedTensor,
    m_ag: pld.DistributedTensor, m_sig: pld.DistributedTensor, row_win: pld.DistributedTensor,
    pool_win: pld.DistributedTensor, i_sig: pld.DistributedTensor, e_value: pld.DistributedTensor,
    e_vsig: pld.DistributedTensor, e_stats: pld.DistributedTensor, e_ssig: pld.DistributedTensor,
    pairs: pld.DistributedTensor, h_sig: pld.DistributedTensor, host_table: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], tp: pl.constexpr, rows: pl.constexpr, width: pl.constexpr,
    heads: pl.constexpr, q_width: pl.constexpr, packed_q: pl.constexpr, padded_heads: pl.constexpr,
    groups: pl.constexpr, o_width: pl.constexpr, inter: pl.constexpr, valid: pl.constexpr,
    vocab: pl.constexpr, engram_n: pl.constexpr, wire_width: pl.constexpr, comm_mode: pl.constexpr,
    use_union_kv: pl.constexpr, table_memory: pl.constexpr,
):
    """Run one target step from caller-managed epoch bases."""
    return target_decode_forward(
        norm, linear, gain, bias, qa, sa, qb, sb, kv, skv, qnorm, kvnorm, sink, wa, swa_scale, wb, swb,
        ffn_norm, ffn_linear, ffn_coeff_scale, ffn_coeff_bias, ffn_router, ffn_router_bias,
        ffn_shared_w1, ffn_shared_s1, ffn_shared_w3, ffn_shared_s3, ffn_shared_w2, ffn_shared_s2,
        ffn_w1, ffn_s1, ffn_w3, ffn_s3, ffn_w2, ffn_s2, cmpw, cmpgate, cmpnorm, index_key, index_norm,
        idxq, idxs, idxw, embedding, token_ids, epoch, index_epoch, engram_epoch, head_epoch, request,
        ones, active, cos, sin, slots, cache, union_slots, key_positions, positions, cmp_cos, cmp_sin,
        ring, pending, cmp, idx, pages, engram_ids, engram_table, engram_scales, engram_wkv,
        engram_codes, engram_weight, head_norm, head_weight, taps, sampled, a_rs, a_ag, a_sig, m_rs,
        m_ag, m_sig, row_win, pool_win, i_sig, e_value, e_vsig, e_stats, e_ssig, pairs, h_sig,
        host_table, rank, tp, rows, width, heads, q_width, packed_q, padded_heads, groups, o_width,
        inter, valid, vocab, engram_n, wire_width, comm_mode, use_union_kv, table_memory, 0, 0, 0, 0,
    )


@pl.jit.host
def target_decode(
    norm: pl.Tensor, linear: pl.Tensor, gain: pl.Tensor, bias: pl.Tensor,
    qa: pl.Tensor, sa: pl.Tensor, qb: pl.Tensor, sb: pl.Tensor,
    kv: pl.Tensor, skv: pl.Tensor, qnorm: pl.Tensor, kvnorm: pl.Tensor,
    sink: pl.Tensor, wa: pl.Tensor, swa_scale: pl.Tensor, wb: pl.Tensor,
    swb: pl.Tensor, ffn_norm: pl.Tensor, ffn_linear: pl.Tensor, ffn_coeff_scale: pl.Tensor,
    ffn_coeff_bias: pl.Tensor, ffn_router: pl.Tensor, ffn_router_bias: pl.Tensor, ffn_shared_w1: pl.Tensor,
    ffn_shared_s1: pl.Tensor, ffn_shared_w3: pl.Tensor, ffn_shared_s3: pl.Tensor, ffn_shared_w2: pl.Tensor,
    ffn_shared_s2: pl.Tensor, ffn_w1: pl.Tensor, ffn_s1: pl.Tensor, ffn_w3: pl.Tensor,
    ffn_s3: pl.Tensor, ffn_w2: pl.Tensor, ffn_s2: pl.Tensor, cmpw: pl.Tensor,
    cmpgate: pl.Tensor, cmpnorm: pl.Tensor, index_key: pl.Tensor, index_norm: pl.Tensor,
    idxq: pl.Tensor, idxs: pl.Tensor, idxw: pl.Tensor, embedding: pl.Tensor,
    token_ids: pl.Tensor, epoch: pl.Tensor, index_epoch: pl.Tensor, engram_epoch: pl.Tensor,
    head_epoch: pl.Tensor, request: pl.Tensor, ones: pl.Tensor, active: pl.Tensor,
    cos: pl.Tensor, sin: pl.Tensor, slots: pl.Tensor, cache: pl.InOut[pl.Tensor],
    union_slots: pl.Tensor, key_positions: pl.Tensor, positions: pl.Tensor, cmp_cos: pl.Tensor,
    cmp_sin: pl.Tensor, ring: pl.Tensor, pending: pl.InOut[pl.Tensor], cmp: pl.InOut[pl.Tensor],
    idx: pl.InOut[pl.Tensor], pages: pl.Tensor, engram_ids: pl.Tensor, engram_table: pl.Tensor,
    engram_scales: pl.Tensor, engram_wkv: pl.Tensor, engram_codes: pl.Tensor, engram_weight: pl.Tensor,
    head_norm: pl.Tensor, head_weight: pl.Tensor, taps: pl.Out[pl.Tensor], sampled: pl.Out[pl.Tensor],
    tp: pl.constexpr, rows: pl.constexpr, width: pl.constexpr, heads: pl.constexpr, q_width: pl.constexpr,
    packed_q: pl.constexpr, padded_heads: pl.constexpr, groups: pl.constexpr, o_width: pl.constexpr, inter: pl.constexpr,
    valid: pl.constexpr, vocab: pl.constexpr, engram_n: pl.constexpr, wire_width: pl.constexpr,
    comm_mode: pl.constexpr, use_union_kv: pl.constexpr, table_memory: pl.constexpr,
):
    """Bind retained pools and enqueue one target L2 dispatch per rank.

    Initialize all four epoch tensors to one with fresh zeroed windows.
    Between completed calls advance layer, index, Engram and head epochs
    by 40, 8, 2 and 1 respectively while retaining the windows.
    """
    rs_rows = LANES * tp * rows
    rs_width = width
    if comm_mode == "mesh":
        rs_width = D
    ag_rows = LANES * tp * rows
    signal_rows = LANES * 3 * tp
    attn_rs = pld.alloc_window_buffer([rs_rows, rs_width], dtype=pl.FP32)
    attn_ag = pld.alloc_window_buffer([ag_rows, width], dtype=pl.BF16)
    attn_signal = pld.alloc_window_buffer([signal_rows, SIGNAL_WORDS], dtype=pl.INT32)
    moe_rs = pld.alloc_window_buffer([rs_rows, rs_width], dtype=pl.FP32)
    moe_ag = pld.alloc_window_buffer([ag_rows, width], dtype=pl.BF16)
    moe_signal = pld.alloc_window_buffer([signal_rows, SIGNAL_WORDS], dtype=pl.INT32)
    index_rows = pld.alloc_window_buffer([ag_rows, 2 * TOP], dtype=pl.INT32)
    index_pool = pld.alloc_window_buffer([ag_rows, 2 * POOL], dtype=pl.INT32)
    index_signal = pld.alloc_window_buffer([LANES * 3 * tp, SIGNAL_WORDS], dtype=pl.INT32)
    engram_value = pld.alloc_window_buffer([ag_rows, width], dtype=pl.BF16)
    engram_value_signal = pld.alloc_window_buffer([LANES * 2 * tp, SIGNAL_WORDS], dtype=pl.INT32)
    engram_stats = pld.alloc_window_buffer([LANES * tp, wire_width], dtype=pl.FP32)
    engram_stats_signal = pld.alloc_window_buffer([LANES * tp, SIGNAL_WORDS], dtype=pl.INT32)
    head_pairs = pld.alloc_window_buffer([LANES * tp, 16], dtype=pl.INT32)
    head_signal = pld.alloc_window_buffer([LANES * 2 * tp, SIGNAL_WORDS], dtype=pl.INT32)
    if table_memory == "host":
        table = pld.alloc_window_buffer([2 * ENGRAM_TABLE_ROWS, ENGRAM_ROW_WIDTH], dtype=pl.UINT8,
                                        memory_source="host", init="engram_table")
    else:
        table = pld.alloc_window_buffer([2 * ENGRAM_TABLE_ROWS, ENGRAM_ROW_WIDTH], dtype=pl.UINT8)
    for rank in pl.range(pld.world_size()):
        a_rs = pld.window(attn_rs, [rs_rows, rs_width], dtype=pl.FP32)
        a_ag = pld.window(attn_ag, [ag_rows, width], dtype=pl.BF16)
        a_sig = pld.window(attn_signal, [signal_rows, SIGNAL_WORDS], dtype=pl.INT32)
        m_rs = pld.window(moe_rs, [rs_rows, rs_width], dtype=pl.FP32)
        m_ag = pld.window(moe_ag, [ag_rows, width], dtype=pl.BF16)
        m_sig = pld.window(moe_signal, [signal_rows, SIGNAL_WORDS], dtype=pl.INT32)
        row_win = pld.window(index_rows, [ag_rows, 2 * TOP], dtype=pl.INT32)
        pool_win = pld.window(index_pool, [ag_rows, 2 * POOL], dtype=pl.INT32)
        i_sig = pld.window(index_signal, [LANES * 3 * tp, SIGNAL_WORDS], dtype=pl.INT32)
        e_value = pld.window(engram_value, [ag_rows, width], dtype=pl.BF16)
        e_vsig = pld.window(engram_value_signal, [LANES * 2 * tp, SIGNAL_WORDS], dtype=pl.INT32)
        e_stats = pld.window(engram_stats, [LANES * tp, wire_width], dtype=pl.FP32)
        e_ssig = pld.window(engram_stats_signal, [LANES * tp, SIGNAL_WORDS], dtype=pl.INT32)
        pairs = pld.window(head_pairs, [LANES * tp, 16], dtype=pl.INT32)
        h_sig = pld.window(head_signal, [LANES * 2 * tp, SIGNAL_WORDS], dtype=pl.INT32)
        host_table = pld.window(table, [2 * ENGRAM_TABLE_ROWS, ENGRAM_ROW_WIDTH], dtype=pl.UINT8)
        target_decode_rank(
            norm[rank], linear[rank], gain[rank], bias[rank], qa[rank], sa[rank], qb[rank],
            sb[rank], kv[rank], skv[rank], qnorm[rank], kvnorm[rank], sink[rank], wa[rank],
            swa_scale[rank], wb[rank], swb[rank], ffn_norm[rank], ffn_linear[rank], ffn_coeff_scale[rank], ffn_coeff_bias[rank],
            ffn_router[rank], ffn_router_bias[rank], ffn_shared_w1[rank], ffn_shared_s1[rank], ffn_shared_w3[rank], ffn_shared_s3[rank], ffn_shared_w2[rank],
            ffn_shared_s2[rank], ffn_w1[rank], ffn_s1[rank], ffn_w3[rank], ffn_s3[rank], ffn_w2[rank], ffn_s2[rank],
            cmpw[rank], cmpgate[rank], cmpnorm[rank], index_key[rank], index_norm[rank], idxq[rank], idxs[rank],
            idxw[rank], embedding[rank], token_ids[rank], epoch[rank], index_epoch[rank], engram_epoch[rank], head_epoch[rank],
            request[rank], ones[rank], active[rank], cos[rank], sin[rank], slots[rank], cache[rank],
            union_slots[rank], key_positions[rank], positions[rank], cmp_cos[rank], cmp_sin[rank], ring[rank], pending[rank],
            cmp[rank], idx[rank], pages[rank], engram_ids[rank], engram_table[rank], engram_scales[rank], engram_wkv[rank],
            engram_codes[rank], engram_weight[rank], head_norm[rank], head_weight[rank], taps[rank], sampled[rank],
            a_rs, a_ag, a_sig, m_rs, m_ag, m_sig, row_win, pool_win, i_sig,
            e_value, e_vsig, e_stats, e_ssig, pairs, h_sig, host_table, rank,
            tp, rows, width, heads, q_width, packed_q, padded_heads, groups, o_width,
            inter, valid, vocab, engram_n, wire_width, comm_mode, use_union_kv, table_memory, device=rank,
        )
    return taps, sampled, cache, cmp, idx, pending


def build(g, *, history_capacity=FIXTURE_HISTORY):
    if history_capacity < C1A_STORAGE_ROWS or history_capacity % C1A_STORAGE_ROWS:
        raise ValueError("Decode history must be a positive multiple of the C1A page size")
    bf, f32, byte, i32 = torch.bfloat16, torch.float32, torch.uint8, torch.int32
    specs = [TensorSpec(name, (g.tp, LAYERS, *dims), dtype) for name, dims, dtype in attention_weight_specs(g)]
    drop = ("x", "incoming", "ones", "active", "next_pre", "output", "epoch_state")
    specs.extend(TensorSpec("ffn_" + value.name, (g.tp, LAYERS, *value.shape[1:]), value.dtype)
                 for value in moe_build(g) if isinstance(value, TensorSpec) and value.name not in drop)
    sources = len(KV_SOURCE_LAYERS)
    indexes = len(INDEX_SOURCE_LAYERS)
    engram_n = (HC_MULT + 1) * g.local_d
    specs.extend(TensorSpec(name, (g.tp, sources, *dims), dtype) for name, dims, dtype in compression_weight_specs())
    specs.extend(TensorSpec(name, (g.tp, indexes, *dims), dtype) for name, dims, dtype in index_weight_specs())
    table_rows = 2 * g.tp * ENGRAM_TABLE_ROWS
    tensors = (
        ("embedding", (VOCAB, D), bf), ("token_ids", (M_TILE,), i32),
        ("epoch", (1,), i32), ("index_epoch", (1,), i32), ("engram_epoch", (1,), i32), ("head_epoch", (1,), i32),
        ("request", (8,), i32), ("ones", (1, M_TILE), f32), ("active", (1, 8), i32),
        ("cos", (2, M_TILE, 32), f32), ("sin", (2, M_TILE, 32), f32), ("slots", (LAYERS, M_TILE), i32),
        ("cache", (LAYERS, 2, 128, WINDOW_CACHE_BYTES), byte), ("union_slots", (LAYERS, 1, UNION_TILE), i32),
        ("key_positions", (1, UNION_TILE), i32), ("positions", (1, M_TILE), i32),
        ("cmp_cos", (sources, M_TILE, 32), f32), ("cmp_sin", (sources, M_TILE, 32), f32),
        ("ring", (sources, STATE_RING, 2 * HEAD_DIM), f32),
        ("pending", (sources, M_TILE, 2 * HEAD_DIM), f32),
        ("cmp", (sources, history_capacity + M_TILE, COMPRESSED_CACHE_BYTES), byte),
        ("idx", (sources, history_capacity + M_TILE, INDEX_ROW_BYTES), byte),
        ("pages", (sources, history_capacity // C2A_STORAGE_ROWS), i32),
        ("engram_ids", (2, g.rows, 24), i32), ("engram_table", (table_rows, ENGRAM_ROW_WIDTH), byte),
        ("engram_scales", (table_rows, 32), byte),
        ("engram_wkv", (2, ENGRAM_K, engram_n), FP8), ("engram_codes", (2, ENGRAM_K // 32, engram_n), byte),
        ("engram_weight", (2, HC_MULT, D), f32), ("head_norm", (1, D), bf), ("head_weight", (g.vocab, D), bf),
        ("taps", (g.rows, TAP_WIDTH), bf), ("sampled", (g.rows, PAIR_WORDS), i32),
    )
    specs.extend(TensorSpec(name, (g.tp, *dims), dtype) for name, dims, dtype in tensors)
    constants = (*attention_geometry(g), ("inter", g.inter_pad), ("valid", g.inter_valid), ("vocab", g.vocab),
                 ("engram_n", engram_n), ("wire_width", ((g.rows * HC_MULT * 2 + 15) // 16) * 16))
    return [*specs, *(ScalarSpec(name, i32, value) for name, value in constants)]


def _audit_mesh_poll_codegen(root, fragments):
    """Check the local sender, poll window, and payload-before-notify path."""
    consumers = [part for part in fragments if part.startswith("mesh_reduce_and_hc_post")]
    publishers = [part for part in fragments if part.startswith("collective_put")]
    if not consumers or len(consumers) != len(publishers):
        raise RuntimeError("expected one native Mesh consumer for each sender")
    pending = list(consumers)
    uses_overlap = any("_send_mesh_rows" in sender for sender in publishers)
    for sender in publishers:
        overlap = "_send_mesh_rows" in sender
        if overlap:
            windows = re.findall(r"\.add_input\((ext_\w+)\);", sender)
            if ".add_inout(" in sender or ".add_output(" in sender:
                raise RuntimeError("peer-only publication must leave local windows readable")
        else:
            windows = re.findall(r"\.add_(?:inout|output)\((\w+)\);", sender)
        if len(windows) != 2 or ".set_block_num(" not in sender:
            raise RuntimeError("expected two Mesh windows and an explicit publishing width")
        if ".set_allow_early_resolve(true)" not in sender or "set_dependencies(" not in sender:
            raise RuntimeError("Mesh publishers must follow the local partial")
        inbox, signal = windows
        if any(part.startswith("defer_peer_group") and f".add_no_dep({signal});" in part
               for part in fragments):
            raise RuntimeError("native Mesh polling must own peer readiness")
        receiver = next((part for part in pending if f".add_input({inbox});" in part
                         and f".add_input({signal});" in part), None)
        if receiver is None or "_mesh_poll_post" not in receiver:
            raise RuntimeError("Mesh consumer must read the corresponding inbox and signal")
        if ".set_allow_early_resolve(true)" not in receiver or "set_dependencies(" not in receiver:
            raise RuntimeError("Mesh poll must wait for the local partial and HC coefficients")
        if overlap:
            dispatch = re.search(r"TaskId (\w+) = \w+\.task_id\(\);", sender)
            if dispatch is None:
                raise RuntimeError("missing Mesh publisher task ID")
            sender_ids = {dispatch[1], *re.findall(rf"(\w+) = {dispatch[1]};", sender)}
            if sender_ids.intersection(re.findall(r"\w+", receiver)):
                raise RuntimeError("Mesh receiver must be independent of its local publisher")
        pending.remove(receiver)
    if uses_overlap:
        cpp = (Path(__file__).parent / "kernels/mesh_send_rows.cpp").read_text()
        put = cpp.find("TPUT")
        drain = cpp.find("dsb(DSB_DDR);", put)
        copy = cpp.find("copy_rows<", drain)
        notify = cpp.find("notify(flag, epoch);", copy)
        if not 0 <= put < drain < copy < notify:
            raise RuntimeError("publication must make the payload visible before notifying peers")
        return
    kernels = list(root.glob("next_levels/*/kernels/aiv/collective_put*.cpp"))
    if not kernels:
        raise RuntimeError("missing Mesh publishing kernels")
    for kernel in kernels:
        cpp = kernel.read_text()
        put = cpp.find("TPUT")
        signal = cpp.find("TNOTIFY", put)
        if put < 0 or signal < 0 or "pipe_barrier(PIPE_ALL);" not in cpp[put:signal]:
            raise RuntimeError("publication must make the payload visible before notifying peers")


def audit_target_codegen(output, args):
    root = Path(output)
    orchestration, = root.glob("next_levels/*/orchestration/*.cpp")
    text = orchestration.read_text()
    embed = text.find("Spmd embed_tokens")
    if embed < 0 or text[:embed].count("Spmd engram_cycle_lookup") != 2:
        raise RuntimeError("both Engram lookups must be submitted before embedding")
    if text[:embed].count("Spmd engram_key_squares") != 2:
        raise RuntimeError("both Engram projections must be submitted at cycle entry")
    if not re.search(r"for \(.*layer.*< 40;", text):
        raise RuntimeError("expected the 40-layer orchestration loop")
    fragments = re.split(r"^\s*// (?:Task \d+: |Spmd |Group |Phase-fence barrier \d+: )", text, flags=re.M)
    if "_mesh_poll_post" in text:
        _audit_mesh_poll_codegen(root, fragments)
    else:
        audit_collective_codegen(output, args.tp, args.comm_mode)
    gather = [part for part in fragments if part.startswith("sparse_union_plan") or
              (part.startswith("_attend") and re.search(r"\.add_input\(active_cmp", part))]
    if not gather or any("top_ready" not in part.partition("set_dependencies")[0] or
                         "pool_ready" in part.partition("set_dependencies")[0] for part in gather):
        raise RuntimeError("sparse attention must consume the row selection independently")
    planner = [part for part in fragments if part.startswith("index_plan_reindex_pool")]
    if not planner or not any("prior_pool" in part.partition("set_dependencies")[0] for part in planner):
        raise RuntimeError("Reindex must consume the layer-20 pool")
    shard_merges = [part for part in fragments if part.startswith("index_shard_merge")]
    if not all(any(f"add_scalar((uint64_t){keep})" in part for part in shard_merges) for keep in (TOP, POOL)):
        raise RuntimeError("expected separate L20 row and coarse merges")
    for prefix in ("engram_cycle_lookup", "compress_publish_provisional", "index_plan_reindex_pool",
                   "_attend", "swa_merge_chunks"):
        producers = [part for part in fragments if part.startswith(prefix)]
        if not producers or any(".set_allow_early_resolve(true)" not in part for part in producers):
            raise RuntimeError(f"missing early resolve on {prefix}")
    if "index_query_owner_wait" in text:
        raise RuntimeError("target index sources must use sequence shards")
    if args.tp > 1:
        shard_reads = [part for part in fragments if part.startswith("index_shard_read")]
        if len(shard_merges) != 4:
            raise RuntimeError("expected one shard merge per index selection, including the coarse pool")
        if shard_reads:
            if len(shard_reads) != len(shard_merges):
                raise RuntimeError("expected one staging read per index selection")
            if any(".set_allow_early_resolve(true)" not in part for part in shard_reads):
                raise RuntimeError("missing early resolve on index shard reads")
        else:
            native_index = "_put_index_rows" in text
            required = 1 if native_index else 3
            for merge in shard_merges:
                deps, _, _ = merge.partition("set_dependencies(")
                source = re.search(r"add_input\(ext_(row|pool)_win\)", merge)
                count = len(re.findall(r"_deps_count\+\+\]", deps))
                if not (re.search(r"_shard_(?:mesh_)?merge", merge) and source and ".set_allow_early_resolve(true)" in merge
                        and count >= required):
                    raise RuntimeError("direct index merge is missing its receive window or readiness")
                if native_index and not re.search(r"add_input\(ext_i_sig\)", merge):
                    raise RuntimeError("native index merge is missing peer epochs")
        if "release_lane" not in text:
            raise RuntimeError("missing scoped index exchange acknowledgements")


def run_fixture(g, mode, *, token_ids=None, anchor=128):
    from models.deepseek_v4_1_flash_lowlat.collectives import golden_argmax, golden_bands, rank_sum
    from models.deepseek_v4_1_flash_lowlat.compressor import golden_pack, golden_provisional, golden_unpack
    from models.deepseek_v4_1_flash_lowlat.decode_indexer import golden_index_scores, golden_plan, golden_select_index
    from models.deepseek_v4_1_flash_lowlat.decode_shapes import cache_owners, layer_mode
    from models.deepseek_v4_1_flash_lowlat.engram import golden_from_shards
    from models.deepseek_v4_1_flash_lowlat.expert_routed import golden_hidden
    from models.deepseek_v4_1_flash_lowlat.gate import golden_gate
    from models.deepseek_v4_1_flash_lowlat.hc import golden_collapse, golden_mixes, golden_post
    from models.deepseek_v4_1_flash_lowlat.sparse_attention import golden_sparse
    from models.deepseek_v4_1_flash_lowlat.utils import activation_values, quantize_activation, rms_norm, weight_fixture, weight_values

    rng = torch.Generator().manual_seed(128)
    dim, heads = 64, 8
    positions = torch.arange(anchor, anchor + g.rows)
    key_pos = torch.arange(anchor - 127, anchor + g.rows)
    slots = torch.arange(len(key_pos))
    slots[3] = -1
    length = anchor + g.rows
    x = torch.randn(g.rows, dim, generator=rng).bfloat16().float().unsqueeze(1).repeat(1, HC_MULT, 1)
    if token_ids is not None:
        tokens = torch.tensor([*token_ids, *([0] * (g.rows - len(token_ids)))])
        embedded = torch.sin(tokens[:, None].float() + torch.arange(dim)[None, :] / dim).bfloat16().float()
        x = embedded.unsqueeze(1).expand(-1, HC_MULT, -1).contiguous()
    incoming = torch.zeros(g.rows, HC_MULT)
    incoming[:, 0] = 1
    norm = torch.ones(dim)
    taps, engrams, pool_uses = [], [], []
    ca, top_bank = {}, {}
    pool = None
    for source in (1, 14):
        table = torch.randn(32, 32, generator=rng).to(torch.float8_e4m3fn)
        ids = torch.randint(32, (g.rows, 2), generator=rng)
        selected = table.float()[ids].flatten(1)
        packed, codes = quantize_activation(selected.bfloat16())
        projected = (activation_values(packed, codes) @ torch.randn(dim, (HC_MULT + 1) * dim, generator=rng) * 0.04)
        key, value = projected.bfloat16().split((HC_MULT * dim, dim), -1)
        engrams.append((source, key.reshape(g.rows, HC_MULT, dim), value))
    banks = [
        tuple(weight_values(weight_fixture(dim, dim, rng, fp4=expert > 0)) * 0.2 for _ in range(3))
        for expert in range(9)
    ]
    router = torch.randn(8, dim, generator=rng).bfloat16()
    router_bias = torch.zeros(1, 8)

    def reduce_bands(parts):
        results = golden_bands(parts, mode)
        want = rank_sum(parts).bfloat16().expand_as(results)
        torch.testing.assert_close(results, want, rtol=0, atol=0)
        return results[0]
    for layer in range(LAYERS):
        if layer in (1, 14):
            _, k, v = engrams[0 if layer == 1 else 1]
            x = golden_from_shards(x, torch.ones(HC_MULT, dim), k.chunk(g.tp, -1), v.chunk(g.tp, -1))
        if layer in DSPARK_TARGET_LAYER_IDS:
            taps.append(x.mean(1).bfloat16())
        hcw = torch.randn(24, HC_MULT * dim, generator=rng) * 0.015
        next_pre, post, comb = golden_mixes(x, hcw, torch.ones(3), torch.zeros(24))
        z = golden_collapse(x, incoming, norm)
        a, scale = quantize_activation(z)
        activation = activation_values(a, scale)
        q = (activation @ torch.randn(dim, heads * dim, generator=rng) * 0.08).bfloat16().reshape(g.rows, heads, dim)
        kv = torch.randn(len(key_pos), dim, generator=rng).bfloat16()
        kv[-g.rows:] = (activation @ torch.randn(dim, dim, generator=rng) * 0.06).bfloat16()
        data, codes = quantize_activation(kv, upward=True)
        kv = activation_values(data, codes).bfloat16()
        kind = layer_mode(layer)
        kv_owner, index_owner = cache_owners(layer)
        if layer in KV_SOURCE_LAYERS:
            ratio = 2 if layer < 20 else 1
            k = activation @ torch.randn(dim, dim, generator=rng) * 0.09
            gate = activation @ torch.randn(dim, dim, generator=rng) * 0.05
            ring = torch.zeros(STATE_RING, 2 * dim)
            latent, mask, _ = golden_provisional(k, gate, ring, anchor, g.rows, ratio)
            latent = rms_norm(latent, norm, 1e-6)
            history = torch.randn(anchor // ratio, dim, generator=rng).bfloat16()
            combined = torch.cat((history, latent[mask]), 0)
            cmp = golden_unpack(golden_pack(combined, 16, e8m0=False, even=ratio == 1), dim, 16,
                                e8m0=False).bfloat16()
            latent_idx = rms_norm(combined.float() @ torch.randn(dim, 128, generator=rng) * 0.07,
                                  torch.ones(128), 1e-6)
            keys = golden_unpack(golden_pack(latent_idx, 32, e8m0=True, even=True), 128, 32,
                                 e8m0=True).bfloat16()
            ca[layer] = (cmp, keys)
        top = torch.full((g.rows, TOP), -1, dtype=torch.int32)
        cmp = kv[:1]
        if kv_owner is not None:
            cmp, keys = ca[kv_owner]
        if layer in INDEX_SOURCE_LAYERS:
            ratio = 2 if layer < 20 else 1
            query = (activation @ torch.randn(dim, 32 * 128, generator=rng) * 0.04).reshape(g.rows, 32, 128)
            packed = golden_pack(query, 32, e8m0=True, even=True)
            query = golden_unpack(packed, 128, 32, e8m0=True)
            weights = ((z.float() @ torch.randn(dim, 32, generator=rng) * 0.02).bfloat16().float() / 64).bfloat16()
            scores = golden_index_scores(query, keys, weights)
            pool_out = []
            for token, pos in enumerate(positions.tolist()):
                visible = min((pos + 1) // ratio, len(keys))
                plan = None
                if kind == "c1a_reindex":
                    assert pool is not None
                    plan, _ = golden_plan(pool[token], visible, torch.arange((length + 127) // 128), 128, 256)
                ids, candidates = golden_select_index(scores[token], visible, g.tp if layer == 20 else 1,
                                                      coarse=layer == 20, planned=plan)
                top[token] = ids
                pool_out.append(candidates)
            top_bank[layer] = top
            if layer == 20:
                pool = torch.stack(pool_out)
            elif kind == "c1a_reindex":
                pool_uses.append(layer)
        elif index_owner is not None:
            top = top_bank[index_owner]
        sink = torch.linspace(-1.0, 1.0, heads)
        attended = golden_sparse(q, kv, positions, key_pos, slots, cmp, top, sink, split=True,
                                 union=(layer % 2 == 0))
        wo = torch.randn(heads, dim, dim, generator=rng) * 0.025
        parts = torch.stack([(value.flatten(1).float() @ weight.flatten(0, 1))
                             for value, weight in zip(attended.chunk(g.tp, 1), wo.chunk(g.tp), strict=True)])
        x = golden_post(reduce_bands(parts), x, post, comb)
        incoming = next_pre

        next_pre, post, comb = golden_mixes(x, hcw, torch.ones(3), torch.zeros(24))
        z = golden_collapse(x, incoming, norm)
        ids, route_weights = golden_gate(z, router, router_bias)
        act, exp = quantize_activation(z)
        z = activation_values(act, exp)
        gate, up, down = banks[0]
        shared = golden_hidden(z, gate, up, torch.ones(g.rows))
        parts = [hidden @ w for hidden, w in zip(shared.chunk(g.tp, -1), down.chunk(g.tp), strict=True)]
        for token in range(g.rows):
            for choice in range(ids.shape[-1]):
                gate, up, down = banks[1 + ids[token, choice].item()]
                hidden = golden_hidden(z[token:token + 1], gate, up, route_weights[token:token + 1, choice])
                for rank, (item, weight) in enumerate(zip(hidden.chunk(g.tp, -1), down.chunk(g.tp), strict=True)):
                    parts[rank][token] += (item @ weight)[0]
        parts = torch.stack(parts)
        x = golden_post(reduce_bands(parts), x, post, comb)
        incoming = next_pre
    assert pool_uses == [24, 28, 32, 36]
    assert len(engrams) == 2 and len(taps) == 3
    h = golden_collapse(x, incoming, norm).float()
    head = torch.randn(128, dim, generator=rng).bfloat16().float()
    logits = [(h @ shard.T) for shard in head.chunk(g.tp)]
    maxima = [logit.max(-1) for logit in logits]
    best = golden_argmax(torch.stack([value.values for value in maxima]),
                         torch.stack([value.indices + rank * (128 // g.tp) for rank, value in enumerate(maxima)]))
    torch.testing.assert_close(best, torch.cat(logits, -1).argmax(-1))
    return torch.cat(taps, -1), best, pool


def check(g):
    rsag = run_fixture(g, "rsag")
    mesh = run_fixture(g, "mesh")
    for left, right in zip(rsag, mesh, strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    assert rsag[0].shape == (g.rows, 3 * 64)


if __name__ == "__main__":
    validate(target_decode, build, check, distributed=True, comm_modes=COMM_MODES,
             variants={"use_union_kv": (0, 1), "table_memory": ("device", "host")},
             audit=audit_target_codegen)
