# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# ci: no-sim
"""One rank-local graph for repeated target verification and DSpark drafting."""

import re
from pathlib import Path

import pypto.language as pl
import pypto.language.distributed as pld
import torch
from golden import ScalarSpec, TensorSpec

from models.deepseek_v4_1_flash_lowlat.collectives import COMM_MODES, LANES
from models.deepseek_v4_1_flash_lowlat.compressor import FIXTURE_HISTORY, STATE_RING
from models.deepseek_v4_1_flash_lowlat.config import (
    D, DSPARK_DRAFT_LAYERS, DSPARK_MARKOV_RANK, DSPARK_SPEC_TOKENS, HEAD_DIM, LAYERS, VOCAB,
)
from models.deepseek_v4_1_flash_lowlat.decode_fwd import TAP_WIDTH, audit_target_codegen, target_decode_forward
from models.deepseek_v4_1_flash_lowlat.decode_fwd import build as target_build
from models.deepseek_v4_1_flash_lowlat.decode_indexer import POOL, TOP
from models.deepseek_v4_1_flash_lowlat.decode_shapes import M_TILE, SIGNAL_WORDS
from models.deepseek_v4_1_flash_lowlat.dspark_attn import draft_query_rows
from models.deepseek_v4_1_flash_lowlat.dspark_drafter import drafter_weights, dspark_drafter
from models.deepseek_v4_1_flash_lowlat.dspark_state import (
    EPOCH_DOMAINS, EPOCH_STEPS, ROPE_CAPACITY, accept_and_commit, commit_drafts, prepare_cycle, state_specs,
)
from models.deepseek_v4_1_flash_lowlat.engram import ENGRAM_ROW_WIDTH, ENGRAM_TABLE_ROWS
from models.deepseek_v4_1_flash_lowlat.lm_head import PAIR_WORDS
from models.deepseek_v4_1_flash_lowlat.markov import markov_sample
from models.deepseek_v4_1_flash_lowlat.validation import validate

CYCLES = (1, 2, 4)


@pl.jit(auto_scope=False)
def dspark_cycle_rank(
    norm: pl.Tensor, linear: pl.Tensor, gain: pl.Tensor, bias: pl.Tensor, qa: pl.Tensor, sa: pl.Tensor,
    qb: pl.Tensor, sb: pl.Tensor, kv: pl.Tensor, skv: pl.Tensor, qnorm: pl.Tensor, kvnorm: pl.Tensor,
    sink: pl.Tensor, wa: pl.Tensor, swa_scale: pl.Tensor, wb: pl.Tensor, swb: pl.Tensor,
    ffn_norm: pl.Tensor, ffn_linear: pl.Tensor, ffn_coeff_scale: pl.Tensor, ffn_coeff_bias: pl.Tensor,
    ffn_router: pl.Tensor, ffn_router_bias: pl.Tensor, ffn_shared_w1: pl.Tensor,
    ffn_shared_s1: pl.Tensor, ffn_shared_w3: pl.Tensor, ffn_shared_s3: pl.Tensor,
    ffn_shared_w2: pl.Tensor, ffn_shared_s2: pl.Tensor, ffn_w1: pl.Tensor, ffn_s1: pl.Tensor,
    ffn_w3: pl.Tensor, ffn_s3: pl.Tensor, ffn_w2: pl.Tensor, ffn_s2: pl.Tensor, cmpw: pl.Tensor,
    cmpgate: pl.Tensor, cmpnorm: pl.Tensor, index_key: pl.Tensor, index_norm: pl.Tensor,
    idxq: pl.Tensor, idxs: pl.Tensor, idxw: pl.Tensor, embedding: pl.Tensor, ones: pl.Tensor,
    cache: pl.InOut[pl.Tensor], ring: pl.InOut[pl.Tensor], cmp: pl.InOut[pl.Tensor],
    idx: pl.InOut[pl.Tensor], pages: pl.Tensor, engram_table: pl.Tensor, engram_scales: pl.Tensor,
    engram_wkv: pl.Tensor, engram_codes: pl.Tensor, engram_weight: pl.Tensor, head_norm: pl.Tensor,
    head_weight: pl.Tensor, main_weight: pl.Tensor, main_scale: pl.Tensor, main_norm: pl.Tensor,
    draft_cache: pl.InOut[pl.Tensor], draft_norm: pl.Tensor, draft_linear: pl.Tensor,
    draft_gain: pl.Tensor, draft_bias: pl.Tensor, draft_qa: pl.Tensor, draft_sa: pl.Tensor,
    draft_qb: pl.Tensor, draft_sb: pl.Tensor, draft_kv: pl.Tensor, draft_skv: pl.Tensor,
    draft_qnorm: pl.Tensor, draft_kvnorm: pl.Tensor, draft_sink: pl.Tensor, draft_wa: pl.Tensor,
    draft_swa_scale: pl.Tensor, draft_wb: pl.Tensor, draft_swb: pl.Tensor, draft_ffn_norm: pl.Tensor,
    draft_ffn_linear: pl.Tensor, draft_ffn_coeff_scale: pl.Tensor, draft_ffn_coeff_bias: pl.Tensor,
    draft_ffn_router: pl.Tensor, draft_ffn_router_bias: pl.Tensor, draft_ffn_shared_w1: pl.Tensor,
    draft_ffn_shared_s1: pl.Tensor, draft_ffn_shared_w3: pl.Tensor, draft_ffn_shared_s3: pl.Tensor,
    draft_ffn_shared_w2: pl.Tensor, draft_ffn_shared_s2: pl.Tensor, draft_ffn_w1: pl.Tensor,
    draft_ffn_s1: pl.Tensor, draft_ffn_w3: pl.Tensor, draft_ffn_s3: pl.Tensor, draft_ffn_w2: pl.Tensor,
    draft_ffn_s2: pl.Tensor, draft_head_norm: pl.Tensor, draft_head_weight: pl.Tensor,
    control: pl.Tensor, token_map: pl.Tensor, multipliers: pl.Tensor, buckets: pl.Tensor,
    rope_cos: pl.Tensor, rope_sin: pl.Tensor, markov_w1: pl.Tensor, markov_w2: pl.Tensor,
    markov_conf_weight: pl.Tensor, state: pl.InOut[pl.Tensor], pending_ids: pl.InOut[pl.Tensor],
    pending_confidence: pl.InOut[pl.Tensor], epochs: pl.InOut[pl.Tensor],
    acceptance_log: pl.Out[pl.Tensor], a_rs: pld.DistributedTensor, a_ag: pld.DistributedTensor,
    a_sig: pld.DistributedTensor, m_rs: pld.DistributedTensor, m_ag: pld.DistributedTensor,
    m_sig: pld.DistributedTensor, row_win: pld.DistributedTensor, pool_win: pld.DistributedTensor,
    i_sig: pld.DistributedTensor, e_value: pld.DistributedTensor, e_vsig: pld.DistributedTensor,
    e_stats: pld.DistributedTensor, e_ssig: pld.DistributedTensor, pairs: pld.DistributedTensor,
    h_sig: pld.DistributedTensor, host_table: pld.DistributedTensor, main_window: pld.DistributedTensor,
    main_signal: pld.DistributedTensor, d_a_rs: pld.DistributedTensor, d_a_ag: pld.DistributedTensor,
    d_a_sig: pld.DistributedTensor, d_m_rs: pld.DistributedTensor, d_m_ag: pld.DistributedTensor,
    d_m_sig: pld.DistributedTensor, markov_pairs: pld.DistributedTensor,
    markov_signal: pld.DistributedTensor, rank: pl.Scalar[pl.INT32], tp: pl.constexpr,
    rows: pl.constexpr, width: pl.constexpr, heads: pl.constexpr, q_width: pl.constexpr,
    packed_q: pl.constexpr, padded_heads: pl.constexpr, groups: pl.constexpr, o_width: pl.constexpr,
    inter: pl.constexpr, valid: pl.constexpr, vocab: pl.constexpr, engram_n: pl.constexpr,
    wire_width: pl.constexpr, draft_packed_q: pl.constexpr, rope_capacity: pl.constexpr,
    comm_mode: pl.constexpr, cycles: pl.constexpr, draft_final: pl.constexpr,
    use_union_kv: pl.constexpr, table_memory: pl.constexpr,
):
    """Build the entire cycle loop in one rank-local L2 with immutable epoch inputs."""
    epoch_base = pl.create_tensor([EPOCH_DOMAINS, PAIR_WORDS], dtype=pl.INT32)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="dspark_epoch_snapshot", allow_early_resolve=True):
        for domain in pl.range(EPOCH_DOMAINS):
            pl.write(epoch_base, [domain, 0], pl.read(epochs, [domain, 0]))
    last_commit = pl.system.task_invalid()
    for cycle in pl.range(cycles):
        (request, token_ids, positions, active, slots, union_slots, key_positions, cos, sin,
         cmp_cos, cmp_sin, engram_ids) = prepare_cycle(
            state, control, pending_ids, token_map, multipliers, buckets, rope_cos, rope_sin, rows, rope_capacity,
        )
        taps = pl.create_tensor([rows, TAP_WIDTH], dtype=pl.BF16)
        sampled = pl.create_tensor([rows, PAIR_WORDS], dtype=pl.INT32)
        journal = pl.create_tensor([4, M_TILE, 2 * HEAD_DIM], dtype=pl.FP32)
        taps, sampled, cache, cmp, idx, journal = target_decode_forward(
            norm, linear, gain, bias, qa, sa, qb, sb, kv, skv, qnorm, kvnorm, sink, wa, swa_scale, wb,
            swb, ffn_norm, ffn_linear, ffn_coeff_scale, ffn_coeff_bias, ffn_router, ffn_router_bias,
            ffn_shared_w1, ffn_shared_s1, ffn_shared_w3, ffn_shared_s3, ffn_shared_w2, ffn_shared_s2,
            ffn_w1, ffn_s1, ffn_w3, ffn_s3, ffn_w2, ffn_s2, cmpw, cmpgate, cmpnorm, index_key,
            index_norm, idxq, idxs, idxw, embedding, token_ids, epoch_base[0], epoch_base[1],
            epoch_base[2], epoch_base[3], request, ones, active, cos, sin, slots, cache, union_slots,
            key_positions, positions, cmp_cos, cmp_sin, ring, journal, cmp, idx, pages, engram_ids,
            engram_table, engram_scales, engram_wkv, engram_codes, engram_weight, head_norm,
            head_weight, taps, sampled, a_rs, a_ag, a_sig, m_rs, m_ag, m_sig, row_win, pool_win, i_sig,
            e_value, e_vsig, e_stats, e_ssig, pairs, h_sig, host_table, rank, tp, rows, width, heads,
            q_width, packed_q, padded_heads, groups, o_width, inter, valid, vocab, engram_n, wire_width,
            comm_mode, use_union_kv, table_memory, cycle * LAYERS, cycle * 8, cycle * 2, cycle,
        )
        draft_enabled = pl.cast(rows > 1 and (cycle + 1 < cycles or draft_final == 1), pl.INDEX)
        (state, cache, cmp, idx, ring, acceptance, anchor, enabled, context_active, query_active,
         context_slots, query_slots, query_ids, window, context_cos, context_sin, query_cos, query_sin,
         promoted) = accept_and_commit(
            state, control, token_ids, sampled, request, rope_cos, rope_sin, cache, cmp, idx,
            ring, journal, pages, acceptance_log[cycle], rope_capacity, draft_enabled,
        )
        hidden = pl.create_tensor([M_TILE, D], dtype=pl.BF16)
        logits = pl.create_tensor([DSPARK_SPEC_TOKENS, vocab], dtype=pl.FP32)
        draft_cache, hidden, logits = dspark_drafter(
            taps, main_weight, main_scale, main_norm, embedding, query_ids, ones, context_active,
            query_active, context_slots, query_slots, context_cos, context_sin, query_cos, query_sin,
            window, draft_cache, draft_norm, draft_linear, draft_gain, draft_bias, draft_qa, draft_sa,
            draft_qb, draft_sb, draft_kv, draft_skv, draft_qnorm, draft_kvnorm, draft_sink, draft_wa,
            draft_swa_scale, draft_wb, draft_swb, draft_ffn_norm, draft_ffn_linear,
            draft_ffn_coeff_scale, draft_ffn_coeff_bias, draft_ffn_router, draft_ffn_router_bias,
            draft_ffn_shared_w1, draft_ffn_shared_s1, draft_ffn_shared_w3, draft_ffn_shared_s3,
            draft_ffn_shared_w2, draft_ffn_shared_s2, draft_ffn_w1, draft_ffn_s1, draft_ffn_w3,
            draft_ffn_s3, draft_ffn_w2, draft_ffn_s2, draft_head_norm, draft_head_weight, hidden,
            logits, main_window, main_signal, d_a_rs, d_a_ag, d_a_sig, d_m_rs, d_m_ag, d_m_sig, rank,
            epoch_base[4], epoch_base[5], cycle, cycle * DSPARK_DRAFT_LAYERS, tp, width, heads,
            draft_packed_q, groups, inter, valid, vocab, rows, comm_mode,
        )
        drafts = pl.create_tensor([DSPARK_SPEC_TOKENS, PAIR_WORDS], dtype=pl.INT32)
        confidence = pl.create_tensor([DSPARK_SPEC_TOKENS, 8], dtype=pl.FP32)
        drafts, confidence = markov_sample(
            logits, hidden, anchor, enabled, markov_w1, markov_w2, markov_conf_weight, epoch_base[6],
            drafts, confidence, markov_pairs, markov_signal, rank, tp, vocab, cycle * DSPARK_SPEC_TOKENS,
        )
        state, pending_ids, pending_confidence, last_commit = commit_drafts(
            state, control, acceptance, enabled, pending_ids, pending_confidence, drafts, confidence, promoted,
        )
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="dspark_advance_epochs", deps=[last_commit]):
        pl.write(epochs, [0, 0], pl.cast(pl.read(epoch_base, [0, 0]) + cycles * LAYERS, pl.INT32))
        pl.write(epochs, [1, 0], pl.cast(pl.read(epoch_base, [1, 0]) + cycles * 8, pl.INT32))
        pl.write(epochs, [2, 0], pl.cast(pl.read(epoch_base, [2, 0]) + cycles * 2, pl.INT32))
        pl.write(epochs, [3, 0], pl.cast(pl.read(epoch_base, [3, 0]) + cycles, pl.INT32))
        pl.write(epochs, [4, 0], pl.cast(pl.read(epoch_base, [4, 0]) + cycles, pl.INT32))
        pl.write(epochs, [5, 0], pl.cast(pl.read(epoch_base, [5, 0]) + cycles * DSPARK_DRAFT_LAYERS, pl.INT32))
        pl.write(epochs, [6, 0], pl.cast(pl.read(epoch_base, [6, 0]) + cycles * DSPARK_SPEC_TOKENS, pl.INT32))
    return state, pending_ids, pending_confidence, epochs, acceptance_log, cache, cmp, idx, ring, draft_cache


@pl.jit.host
def dspark_cycle(
    norm: pl.Tensor, linear: pl.Tensor, gain: pl.Tensor, bias: pl.Tensor, qa: pl.Tensor, sa: pl.Tensor,
    qb: pl.Tensor, sb: pl.Tensor, kv: pl.Tensor, skv: pl.Tensor, qnorm: pl.Tensor, kvnorm: pl.Tensor,
    sink: pl.Tensor, wa: pl.Tensor, swa_scale: pl.Tensor, wb: pl.Tensor, swb: pl.Tensor,
    ffn_norm: pl.Tensor, ffn_linear: pl.Tensor, ffn_coeff_scale: pl.Tensor, ffn_coeff_bias: pl.Tensor,
    ffn_router: pl.Tensor, ffn_router_bias: pl.Tensor, ffn_shared_w1: pl.Tensor,
    ffn_shared_s1: pl.Tensor, ffn_shared_w3: pl.Tensor, ffn_shared_s3: pl.Tensor,
    ffn_shared_w2: pl.Tensor, ffn_shared_s2: pl.Tensor, ffn_w1: pl.Tensor, ffn_s1: pl.Tensor,
    ffn_w3: pl.Tensor, ffn_s3: pl.Tensor, ffn_w2: pl.Tensor, ffn_s2: pl.Tensor, cmpw: pl.Tensor,
    cmpgate: pl.Tensor, cmpnorm: pl.Tensor, index_key: pl.Tensor, index_norm: pl.Tensor,
    idxq: pl.Tensor, idxs: pl.Tensor, idxw: pl.Tensor, embedding: pl.Tensor, ones: pl.Tensor,
    cache: pl.InOut[pl.Tensor], ring: pl.InOut[pl.Tensor], cmp: pl.InOut[pl.Tensor],
    idx: pl.InOut[pl.Tensor], pages: pl.Tensor, engram_table: pl.Tensor, engram_scales: pl.Tensor,
    engram_wkv: pl.Tensor, engram_codes: pl.Tensor, engram_weight: pl.Tensor, head_norm: pl.Tensor,
    head_weight: pl.Tensor, main_weight: pl.Tensor, main_scale: pl.Tensor, main_norm: pl.Tensor,
    draft_cache: pl.InOut[pl.Tensor], draft_norm: pl.Tensor, draft_linear: pl.Tensor,
    draft_gain: pl.Tensor, draft_bias: pl.Tensor, draft_qa: pl.Tensor, draft_sa: pl.Tensor,
    draft_qb: pl.Tensor, draft_sb: pl.Tensor, draft_kv: pl.Tensor, draft_skv: pl.Tensor,
    draft_qnorm: pl.Tensor, draft_kvnorm: pl.Tensor, draft_sink: pl.Tensor, draft_wa: pl.Tensor,
    draft_swa_scale: pl.Tensor, draft_wb: pl.Tensor, draft_swb: pl.Tensor, draft_ffn_norm: pl.Tensor,
    draft_ffn_linear: pl.Tensor, draft_ffn_coeff_scale: pl.Tensor, draft_ffn_coeff_bias: pl.Tensor,
    draft_ffn_router: pl.Tensor, draft_ffn_router_bias: pl.Tensor, draft_ffn_shared_w1: pl.Tensor,
    draft_ffn_shared_s1: pl.Tensor, draft_ffn_shared_w3: pl.Tensor, draft_ffn_shared_s3: pl.Tensor,
    draft_ffn_shared_w2: pl.Tensor, draft_ffn_shared_s2: pl.Tensor, draft_ffn_w1: pl.Tensor,
    draft_ffn_s1: pl.Tensor, draft_ffn_w3: pl.Tensor, draft_ffn_s3: pl.Tensor, draft_ffn_w2: pl.Tensor,
    draft_ffn_s2: pl.Tensor, draft_head_norm: pl.Tensor, draft_head_weight: pl.Tensor,
    control: pl.Tensor, token_map: pl.Tensor, multipliers: pl.Tensor, buckets: pl.Tensor,
    rope_cos: pl.Tensor, rope_sin: pl.Tensor, markov_w1: pl.Tensor, markov_w2: pl.Tensor,
    markov_conf_weight: pl.Tensor, state: pl.InOut[pl.Tensor], pending_ids: pl.InOut[pl.Tensor],
    pending_confidence: pl.InOut[pl.Tensor], epochs: pl.InOut[pl.Tensor],
    acceptance_log: pl.Out[pl.Tensor], tp: pl.constexpr, rows: pl.constexpr, width: pl.constexpr,
    heads: pl.constexpr, q_width: pl.constexpr, packed_q: pl.constexpr, padded_heads: pl.constexpr,
    groups: pl.constexpr, o_width: pl.constexpr, inter: pl.constexpr, valid: pl.constexpr,
    vocab: pl.constexpr, engram_n: pl.constexpr, wire_width: pl.constexpr, draft_packed_q: pl.constexpr,
    rope_capacity: pl.constexpr, comm_mode: pl.constexpr, cycles: pl.constexpr,
    draft_final: pl.constexpr, use_union_kv: pl.constexpr, table_memory: pl.constexpr,
):
    """Bind persistent device state and submit one graph per rank."""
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
    d_rows = DSPARK_SPEC_TOKENS
    d_rs_rows = LANES * tp * d_rows
    d_ag_rows = LANES * tp * d_rows
    d_signal_rows = LANES * 3 * tp
    main_rows = LANES * tp * rows
    main_handle = pld.alloc_window_buffer([main_rows, width], dtype=pl.BF16)
    main_events = pld.alloc_window_buffer([LANES * 2 * tp, SIGNAL_WORDS], dtype=pl.INT32)
    d_attn_rs = pld.alloc_window_buffer([d_rs_rows, rs_width], dtype=pl.FP32)
    d_attn_ag = pld.alloc_window_buffer([d_ag_rows, width], dtype=pl.BF16)
    d_attn_events = pld.alloc_window_buffer([d_signal_rows, SIGNAL_WORDS], dtype=pl.INT32)
    d_moe_rs = pld.alloc_window_buffer([d_rs_rows, rs_width], dtype=pl.FP32)
    d_moe_ag = pld.alloc_window_buffer([d_ag_rows, width], dtype=pl.BF16)
    d_moe_events = pld.alloc_window_buffer([d_signal_rows, SIGNAL_WORDS], dtype=pl.INT32)
    markov_pair_handle = pld.alloc_window_buffer([LANES * tp, PAIR_WORDS], dtype=pl.INT32)
    markov_signal_handle = pld.alloc_window_buffer([LANES * 2 * tp, SIGNAL_WORDS], dtype=pl.INT32)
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
        main_window = pld.window(main_handle, [main_rows, width], dtype=pl.BF16)
        main_signal = pld.window(main_events, [LANES * 2 * tp, SIGNAL_WORDS], dtype=pl.INT32)
        d_a_rs = pld.window(d_attn_rs, [d_rs_rows, rs_width], dtype=pl.FP32)
        d_a_ag = pld.window(d_attn_ag, [d_ag_rows, width], dtype=pl.BF16)
        d_a_sig = pld.window(d_attn_events, [d_signal_rows, SIGNAL_WORDS], dtype=pl.INT32)
        d_m_rs = pld.window(d_moe_rs, [d_rs_rows, rs_width], dtype=pl.FP32)
        d_m_ag = pld.window(d_moe_ag, [d_ag_rows, width], dtype=pl.BF16)
        d_m_sig = pld.window(d_moe_events, [d_signal_rows, SIGNAL_WORDS], dtype=pl.INT32)
        markov_pairs = pld.window(markov_pair_handle, [LANES * tp, PAIR_WORDS], dtype=pl.INT32)
        markov_signal = pld.window(markov_signal_handle, [LANES * 2 * tp, SIGNAL_WORDS], dtype=pl.INT32)
        dspark_cycle_rank(
            norm[rank], linear[rank], gain[rank], bias[rank], qa[rank], sa[rank], qb[rank], sb[rank],
            kv[rank], skv[rank], qnorm[rank], kvnorm[rank], sink[rank], wa[rank], swa_scale[rank],
            wb[rank], swb[rank], ffn_norm[rank], ffn_linear[rank], ffn_coeff_scale[rank],
            ffn_coeff_bias[rank], ffn_router[rank], ffn_router_bias[rank], ffn_shared_w1[rank],
            ffn_shared_s1[rank], ffn_shared_w3[rank], ffn_shared_s3[rank], ffn_shared_w2[rank],
            ffn_shared_s2[rank], ffn_w1[rank], ffn_s1[rank], ffn_w3[rank], ffn_s3[rank], ffn_w2[rank],
            ffn_s2[rank], cmpw[rank], cmpgate[rank], cmpnorm[rank], index_key[rank], index_norm[rank],
            idxq[rank], idxs[rank], idxw[rank], embedding[rank], ones[rank], cache[rank], ring[rank],
            cmp[rank], idx[rank], pages[rank], engram_table[rank], engram_scales[rank],
            engram_wkv[rank], engram_codes[rank], engram_weight[rank], head_norm[rank],
            head_weight[rank], main_weight[rank], main_scale[rank], main_norm[rank], draft_cache[rank],
            draft_norm[rank], draft_linear[rank], draft_gain[rank], draft_bias[rank], draft_qa[rank],
            draft_sa[rank], draft_qb[rank], draft_sb[rank], draft_kv[rank], draft_skv[rank],
            draft_qnorm[rank], draft_kvnorm[rank], draft_sink[rank], draft_wa[rank],
            draft_swa_scale[rank], draft_wb[rank], draft_swb[rank], draft_ffn_norm[rank],
            draft_ffn_linear[rank], draft_ffn_coeff_scale[rank], draft_ffn_coeff_bias[rank],
            draft_ffn_router[rank], draft_ffn_router_bias[rank], draft_ffn_shared_w1[rank],
            draft_ffn_shared_s1[rank], draft_ffn_shared_w3[rank], draft_ffn_shared_s3[rank],
            draft_ffn_shared_w2[rank], draft_ffn_shared_s2[rank], draft_ffn_w1[rank],
            draft_ffn_s1[rank], draft_ffn_w3[rank], draft_ffn_s3[rank], draft_ffn_w2[rank],
            draft_ffn_s2[rank], draft_head_norm[rank], draft_head_weight[rank], control[rank],
            token_map[rank], multipliers[rank], buckets[rank], rope_cos[rank], rope_sin[rank],
            markov_w1[rank], markov_w2[rank], markov_conf_weight[rank], state[rank], pending_ids[rank],
            pending_confidence[rank], epochs[rank], acceptance_log[rank], a_rs, a_ag, a_sig, m_rs, m_ag,
            m_sig, row_win, pool_win, i_sig, e_value, e_vsig, e_stats, e_ssig, pairs, h_sig, host_table,
            main_window, main_signal, d_a_rs, d_a_ag, d_a_sig, d_m_rs, d_m_ag, d_m_sig, markov_pairs,
            markov_signal, rank, tp, rows, width, heads, q_width, packed_q, padded_heads, groups,
            o_width, inter, valid, vocab, engram_n, wire_width, draft_packed_q, rope_capacity,
            comm_mode, cycles, draft_final, use_union_kv, table_memory, device=rank,
        )
    return state, pending_ids, pending_confidence, epochs, acceptance_log, cache, cmp, idx, ring, draft_cache


COMPRESSOR_PACKED_WEIGHTS = ("cmpw", "cmpgate", "index_key")


def build(g, *, history_capacity=FIXTURE_HISTORY, rope_capacity=ROPE_CAPACITY):
    i32, f32, bf = torch.int32, torch.float32, torch.bfloat16
    target = {spec.name: spec for spec in target_build(g, history_capacity=history_capacity)}
    target.update({spec.name: spec for spec in drafter_weights(g)})
    for name in COMPRESSOR_PACKED_WEIGHTS:
        spec = target[name]
        target[name] = TensorSpec(name, (*spec.shape[:-2], spec.shape[-1], spec.shape[-2]), spec.dtype)
    tensors = (
        *state_specs(rope_capacity), ("markov_w1", (VOCAB, DSPARK_MARKOV_RANK), bf),
        ("markov_w2", (g.vocab, DSPARK_MARKOV_RANK), bf), ("markov_conf_weight", (1, D + DSPARK_MARKOV_RANK), f32),
        ("epochs", (EPOCH_DOMAINS, PAIR_WORDS), i32), ("acceptance_log", (max(CYCLES), 8), i32),
    )
    target.update({name: TensorSpec(name, (g.tp, *shape), dtype) for name, shape, dtype in tensors})
    order = (
        'norm', 'linear', 'gain', 'bias', 'qa', 'sa', 'qb', 'sb', 'kv', 'skv', 'qnorm', 'kvnorm',
        'sink', 'wa', 'swa_scale', 'wb', 'swb', 'ffn_norm', 'ffn_linear', 'ffn_coeff_scale',
        'ffn_coeff_bias', 'ffn_router', 'ffn_router_bias', 'ffn_shared_w1', 'ffn_shared_s1',
        'ffn_shared_w3', 'ffn_shared_s3', 'ffn_shared_w2', 'ffn_shared_s2', 'ffn_w1', 'ffn_s1',
        'ffn_w3', 'ffn_s3', 'ffn_w2', 'ffn_s2', 'cmpw', 'cmpgate', 'cmpnorm', 'index_key', 'index_norm',
        'idxq', 'idxs', 'idxw', 'embedding', 'ones', 'cache', 'ring', 'cmp', 'idx', 'pages',
        'engram_table', 'engram_scales', 'engram_wkv', 'engram_codes', 'engram_weight', 'head_norm',
        'head_weight', 'main_weight', 'main_scale', 'main_norm', 'draft_cache', 'draft_norm',
        'draft_linear', 'draft_gain', 'draft_bias', 'draft_qa', 'draft_sa', 'draft_qb', 'draft_sb',
        'draft_kv', 'draft_skv', 'draft_qnorm', 'draft_kvnorm', 'draft_sink', 'draft_wa',
        'draft_swa_scale', 'draft_wb', 'draft_swb', 'draft_ffn_norm', 'draft_ffn_linear',
        'draft_ffn_coeff_scale', 'draft_ffn_coeff_bias', 'draft_ffn_router', 'draft_ffn_router_bias',
        'draft_ffn_shared_w1', 'draft_ffn_shared_s1', 'draft_ffn_shared_w3', 'draft_ffn_shared_s3',
        'draft_ffn_shared_w2', 'draft_ffn_shared_s2', 'draft_ffn_w1', 'draft_ffn_s1', 'draft_ffn_w3',
        'draft_ffn_s3', 'draft_ffn_w2', 'draft_ffn_s2', 'draft_head_norm', 'draft_head_weight',
        'control', 'token_map', 'multipliers', 'buckets', 'rope_cos', 'rope_sin', 'markov_w1',
        'markov_w2', 'markov_conf_weight', 'state', 'pending_ids', 'pending_confidence', 'epochs',
        'acceptance_log', 'tp', 'rows', 'width', 'heads', 'q_width', 'packed_q', 'padded_heads',
        'groups', 'o_width', 'inter', 'valid', 'vocab', 'engram_n', 'wire_width',
    )
    return [*(target[name] for name in order), ScalarSpec("draft_packed_q", i32, draft_query_rows(g.local_h)),
            ScalarSpec("rope_capacity", i32, rope_capacity)]


def audit_cycle_codegen(output, args):
    """Prove the retained cycle graph contains the expected communication DAG."""
    audit_target_codegen(output, args)
    root = Path(output)
    orch = root / "next_levels/dspark_cycle_rank/orchestration/dspark_cycle_rank.cpp"
    code = orch.read_text()
    if args.cycles > 1 and not re.search(rf"for \(.*cycle.*< {args.cycles};", code):
        raise RuntimeError("missing rank-local cycle loop")
    for name, count in (("draft_layer", DSPARK_DRAFT_LAYERS), ("step", DSPARK_SPEC_TOKENS)):
        if not re.search(rf"for \(.*{name}.*< {count};", code):
            raise RuntimeError(f"missing {name} loop")
    fragments = re.split(r"^\s*// (?:Task \d+: |Spmd |Group |Phase-fence barrier \d+: )", code, flags=re.M)
    graph = [(fragment.splitlines()[0], fragment) for fragment in fragments[1:]]
    for symbol in ("draft_stage_accepted_taps", "draft_main_gather", "draft_context_publish", "_score:",
                   "markov_rank_argmax", "dspark_promote_prefix", "dspark_epoch_snapshot", "dspark_advance_epochs"):
        if sum(name.startswith(symbol) for name, _ in graph) != 1:
            raise RuntimeError(f"expected one {symbol} site")
    early_producers = ("dspark_prepare", "dspark_epoch_snapshot", "embed_tokens", "hc_linear", "hc_stream_rms",
                       "hc_sinkhorn", "draft_stage_accepted_taps", "draft_main_gather", "draft_context_publish",
                       "_score:", "markov_rank_argmax")
    if args.tp > 1 and args.comm_mode == "mesh":
        early_producers += ("mesh_reduce_and_hc_post",)
    for symbol in early_producers:
        if not any(name.startswith(symbol) and ".set_allow_early_resolve(true)" in body for name, body in graph):
            raise RuntimeError(f"missing early resolve for {symbol}")
    draft_loop = code.index("draft_layer")
    if code[draft_loop:code.index("markov_previous")].count("Spmd gate_scores") != 1:
        raise RuntimeError("expected one shared MoE per draft layer")
    if args.tp > 1:
        start = code.index("markov_previous")
        end = code.index("dspark_commit_drafts")
        recurrence = code[start:end]
        for symbol in ("argmax_publish", "argmax_merge", "release_lane", "defer_peer_group"):
            if symbol not in recurrence:
                raise RuntimeError(f"missing Markov {symbol}")
        if args.tp == 8:
            waiters = [frag for name, frag in graph if name.startswith("defer_peer_group") and frag in recurrence]
            expected_waiters = 2 if "_argmax_peer_publish" in recurrence else 4
            if len(waiters) != expected_waiters:
                raise RuntimeError("invalid Markov peer wait and lane-reuse group count")
            bounds = set()
            for path in orch.parent.parent.glob("ptoas/defer_peer_group*.pto"):
                for low, high in re.findall(r" = %c(\d+)_index to %c(\d+)_index step %c1_index", path.read_text()):
                    bounds.add((int(low), int(high)))
            if not {(0, 4), (4, 7)} <= bounds:
                raise RuntimeError("missing the TP8 4+3 peer bounds")
    advance = next(body for name, body in graph if name.startswith("dspark_advance_epochs"))
    if "epoch_base" not in advance or ".set_dependencies(" not in advance:
        raise RuntimeError("epoch writeback must read the entry snapshot")


def check(g):
    from models.deepseek_v4_1_flash_lowlat.decode_fwd import run_fixture
    from models.deepseek_v4_1_flash_lowlat.dspark_drafter import golden_drafter
    from models.deepseek_v4_1_flash_lowlat.dspark_state import CycleState, golden_accept, golden_prepare, golden_promote
    from models.deepseek_v4_1_flash_lowlat.markov import golden_markov
    from models.deepseek_v4_1_flash_lowlat.config import WINDOW

    rng = torch.Generator().manual_seed(71)
    w1 = torch.randint(-1, 2, (128, 8), generator=rng).bfloat16()
    w2 = torch.randint(-1, 2, (128, 8), generator=rng).bfloat16() / 4
    weight = torch.randn(1, 72, generator=rng) / 16
    draft_cache = torch.randn(3, WINDOW, 64, generator=rng).bfloat16()
    for cycles in CYCLES:
        results = []
        for mode in COMM_MODES:
            state = CycleState(1, 127, 256, 13, (14, 15, 16, 17, 18), (11, 12))
            epoch = torch.ones(g.tp, EPOCH_DOMAINS, dtype=torch.int64)
            cache = draft_cache.clone()
            trace = []
            for cycle in range(cycles):
                tokens = golden_prepare(state, 1, g.rows)
                pos = state.position
                taps, sampled, _ = run_fixture(g, mode, token_ids=tokens, anchor=pos)
                accepted, can_draft = golden_accept(state, 1, tokens, sampled.tolist(), 127,
                                                     anchor_only=g.rows == 1)
                trace.append((accepted, can_draft, state.position, state.anchor, state.history))
                if can_draft:
                    hidden, logits, cache = golden_drafter(taps, accepted, state.anchor, pos, cache, g, mode)
                    predicted, confidence = golden_markov(logits, state.anchor, w1, w2, hidden, weight, g.tp)
                    want, want_conf = golden_markov(logits, state.anchor, w1, w2, hidden, weight, 1, batched=True)
                    torch.testing.assert_close(predicted, want, atol=0, rtol=0)
                    torch.testing.assert_close(confidence, want_conf, atol=0, rtol=0)
                    state.pending = tuple(predicted.tolist())
                    trace.append((state.pending, tuple(confidence.tolist())))
                epoch += torch.tensor(EPOCH_STEPS)
            expect = 1 + cycles * torch.tensor(EPOCH_STEPS)
            torch.testing.assert_close(epoch, expect.expand_as(epoch), atol=0, rtol=0)
            results.append((trace, cache))
        assert results[0][0] == results[1][0]
        torch.testing.assert_close(results[0][1], results[1][1], atol=0, rtol=0)

    # Exercise each acceptance length over consecutive cycles, including odd/even wrap.
    for requested in ((0,), (1, 2), (3, 4, 5, 0), (5, 5, 5, 5)):
        state = CycleState(3, 127, 256, 40, (41, 42, 43, 44, 45), (38, 39))
        window = torch.zeros(3, 2 * WINDOW, 2, dtype=torch.int32)
        cmp = torch.zeros(4, 272, 2, dtype=torch.int32)
        idx = torch.zeros_like(cmp)
        ring = torch.zeros(4, STATE_RING, 2)
        journal = torch.zeros(4, M_TILE, 2)
        pages = torch.tensor([[1, 0, 3, 2]] * 3 + [[1, 0, -1, -1]])
        for cycle, match in enumerate(requested):
            pos = state.position
            tokens = golden_prepare(state, 3, 6)
            sampled = (*tokens[1:match + 1], 50 + cycle, *(0,) * (5 - match))
            count, can_draft = golden_accept(state, 3, tokens, sampled, 0, draft_enabled=cycle + 1 < len(requested))
            assert count == match + 1 and state.anchor == 50 + cycle
            assert can_draft == (cycle + 1 < len(requested))
            state.pending = (41, 42, 43, 44, 45) if can_draft else ()
            values = torch.tensor(tokens)
            window[:, WINDOW:WINDOW + 6] = values.view(1, 6, 1)
            cmp[:, 256:262] = values.view(1, 6, 1)
            idx[:, 256:262] = 2 * values.view(1, 6, 1)
            journal[:, :6] = values.view(1, 6, 1)
            prior = window.clone(), cmp.clone(), idx.clone(), ring.clone()
            golden_promote(pos, count, window, cmp, idx, ring, journal, pages)
            assert state.history[-count:] == tokens[:count]
            for offset in range(count, 6):
                at = pos + offset
                slot = at % WINDOW
                torch.testing.assert_close(window[:, slot], prior[0][:, slot])
                torch.testing.assert_close(ring[:, at % STATE_RING], prior[3][:, at % STATE_RING])
                for source, ratio, page_len in ((0, 2, 64), (3, 1, 128)):
                    if (at + 1) % ratio == 0:
                        entry = at // ratio
                        dest = pages[source, entry // page_len] * page_len + entry % page_len
                        torch.testing.assert_close(cmp[source, dest], prior[1][source, dest])
                        torch.testing.assert_close(idx[source, dest], prior[2][source, dest])

    for initial, limit, sampled, expected, valid in (
        (127, 133, (36, 0, 0, 0, 0, 0), (1, False), True),
        (127, 256, (41, 0, 0, 0, 0, 0), (2, False), False),
        (127, 128, (36,), (1, False), False),
    ):
        state = CycleState(4, initial, limit, 40, (41, 42, 43, 44, 45))
        assert not golden_prepare(state, 3, 6)
        assert golden_accept(state, 3, (40,), sampled, 0) == (0, False)
        assert golden_accept(state, 4, golden_prepare(state, 4, 6), sampled, 0) == expected
        assert state.valid == valid


def resident_cycle_plan(full_target=False):
    """Return ordered stock and native phases at the DSpark layer boundaries."""
    from models.deepseek_v4_1_flash_lowlat.resident_native_segments import TARGET

    if not full_target:
        return (
            ("stock", (0, 3, True, False)), ("native", (3, 8)), ("stock", (8, LAYERS, False, True)),
        )
    plan = [("aux", (0, 0, True, False)), ("native", TARGET[0]), ("aux", (1, 2, False, False, 1))]
    for start, end in TARGET[1:]:
        plan.append(("native", (start, end)))
        if end < LAYERS:
            plan.append(("source", (end, end + 1, False, False)))
    plan.append(("aux", (37, LAYERS, False, True, 2)))
    return tuple(plan)


def run_resident_cycle_rank(rank, layout, stock_phase, native, *, before_launch, cycle=None, validate_receipts=True):
    """Run the opt-in hybrid cycle on the same HBM and IPC windows as stock.

    Each stock phase and native MIX grid settles before ownership passes to
    the next phase. The callback coordinates launch entry across the ranks.
    """
    from models.deepseek_v4_1_flash_lowlat.resident_native_runtime import enabled

    if not enabled():
        raise RuntimeError("Set DSPARK_RESIDENT_NATIVE=1 to run a hybrid DSpark cycle")
    plan = resident_cycle_plan(layout.get("full_target", False))
    stamps = []
    if validate_receipts:
        native.reset()
    for stage, (kind, parameters) in enumerate(plan):
        before_launch(stage)
        if kind == "native":
            stamps.append(native.run(parameters, cycle or 0))
        else:
            args = rank.stock_arguments(layout, cycle=cycle, phase=parameters)
            stamps.append(rank.run(stock_phase, args))
    receipts = {params: native.validate(params) for kind, params in plan if kind == "native"} if validate_receipts else {}
    return stamps, receipts


def run_resident_native_cycle(native, cycle=0, *, enqueue=False):
    """Launch one complete EP8 Direct-BF16 cycle over resident rank state."""
    from models.deepseek_v4_1_flash_lowlat.resident_native_runtime import enabled
    from models.deepseek_v4_1_flash_lowlat.resident_native_target import TARGET_RANGE

    if not enabled() or not native.whole:
        raise RuntimeError("The complete resident cycle requires DSPARK_RESIDENT_NATIVE=1")
    if enqueue:
        return native.enqueue(TARGET_RANGE, cycle)
    return native.run(TARGET_RANGE, cycle)


if __name__ == "__main__":
    validate(dspark_cycle, build, check, distributed=True, comm_modes=COMM_MODES, audit=audit_cycle_codegen,
             variants={"cycles": CYCLES, "draft_final": (1, 0), "use_union_kv": (0, 1),
                       "table_memory": ("device", "host")})
