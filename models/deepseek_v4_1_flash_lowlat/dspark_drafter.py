# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# ci: no-sim
"""Incremental main projection and symmetric tensor-parallel DSpark drafter."""

import pypto.language as pl
import pypto.language.distributed as pld
import torch
from golden import ScalarSpec, TensorSpec

from models.deepseek_v4_1_flash_lowlat.attention import CACHE_ROWS, attention_weight_specs
from models.deepseek_v4_1_flash_lowlat.collectives import (
    COMM_MODES, LANES, allgather_publish, release_lane, wait_peers_after, wait_reuse_after,
)
from models.deepseek_v4_1_flash_lowlat.config import (
    D, DSPARK_DRAFT_LAYERS, DSPARK_MAIN_IN, DSPARK_MAX_ROUTES, DSPARK_NOISE_TOKEN_ID, DSPARK_ROUTE_TOPK, DSPARK_ROUTED_EXPERTS,
    DSPARK_SPEC_TOKENS, DSPARK_SWA_INDEX_WIDTH, HC_MULT, HEAD_DIM, O_LORA, RMS_EPS, VOCAB, WINDOW_CACHE_BYTES,
)
from models.deepseek_v4_1_flash_lowlat.decode_shapes import DecodeShape, M_TILE, SIGNAL_WORDS
from models.deepseek_v4_1_flash_lowlat.dspark_attn import draft_query_rows, dspark_attn
from models.deepseek_v4_1_flash_lowlat.hc import MESH_OVERLAP, SPLIT_RMS, embed_tokens, hc_collapse_norm, hc_project
from models.deepseek_v4_1_flash_lowlat.lm_head import PAIR_WORDS, local_lm_head
from models.deepseek_v4_1_flash_lowlat.moe import build as moe_build
from models.deepseek_v4_1_flash_lowlat.moe import moe_layer
from models.deepseek_v4_1_flash_lowlat.o_proj import o_latent, o_project
from models.deepseek_v4_1_flash_lowlat.projection import project, quantize, rms_input_buffers, rms_quant, rms_quant_prepared
from models.deepseek_v4_1_flash_lowlat.qkv_proj_rope import _publish, qkv_project
from models.deepseek_v4_1_flash_lowlat.utils import FP8
from models.deepseek_v4_1_flash_lowlat.validation import validate

CONTEXT_ROWS = 6
COPY_TILE = 128
D_INV = 1.0 / D


@pl.jit.inline(auto_scope=False)
def main_proj(
    taps: pl.Tensor, weight: pl.Tensor, scales: pl.Tensor, norm: pl.Tensor,
    ones: pl.Tensor, active: pl.Tensor, slots: pl.Tensor, gathered: pld.DistributedTensor,
    signal: pld.DistributedTensor, epoch: pl.Tensor, rank: pl.Scalar[pl.INT32],
    tp: pl.constexpr, width: pl.constexpr, context_rows: pl.constexpr, offset: pl.Scalar[pl.INDEX],
):
    """Project up to six tap rows locally and normalize after the BF16 allgather."""
    staged = pl.create_tensor([M_TILE, DSPARK_MAIN_IN], dtype=pl.BF16)
    workers = 2 * pl.system.available_cluster_count()
    with pl.spmd(workers, name_hint="draft_stage_accepted_taps", allow_early_resolve=True) as staged_ready:
        for item in pl.range(pl.tile.get_block_idx(), M_TILE * (DSPARK_MAIN_IN // COPY_TILE), workers):
            row = item // (DSPARK_MAIN_IN // COPY_TILE)
            col = item % (DSPARK_MAIN_IN // COPY_TILE) * COPY_TILE
            value = pl.cast(pl.full([1, COPY_TILE], dtype=pl.FP32, value=0.0), pl.BF16)
            if row < context_rows and pl.read(slots, [row]) >= 0:
                value = taps[row : row + 1, col : col + COPY_TILE]
            staged[row : row + 1, col : col + COPY_TILE] = value
    data, codes, quantized = quantize(staged, ones, active, DSPARK_MAIN_IN, staged_ready)
    partial = pl.create_tensor([M_TILE, width], dtype=pl.BF16)
    partial, projected = project(data, codes, weight, scales, partial, DSPARK_MAIN_IN, width, 1, 0, 64, quantized)
    live = partial[0:context_rows, :]
    reusable = wait_reuse_after(signal, rank, epoch, tp, tp, 2 * tp, offset, projected)
    sent = allgather_publish(live, gathered, signal, rank, epoch, tp, context_rows, width, COPY_TILE,
                      projected, 0, 0, tp, 2 * tp, reusable, offset)
    low, high = wait_peers_after(signal, rank, epoch, tp, 0, 2 * tp, 0, offset, sent)
    full = pl.create_tensor([context_rows, D], dtype=pl.BF16)
    with pl.spmd(tp, name_hint="draft_main_gather", deps=[low, high, projected], allow_early_resolve=True) as copied:
        shard = pl.tile.get_block_idx()
        lane = (pl.read(epoch, [0]) + offset - 1) % LANES
        start = (lane * tp + shard) * context_rows
        for row in pl.range(context_rows):
            for col in pl.range(0, width, COPY_TILE):
                if shard == rank:
                    part = pl.load(live, [row, col], [1, COPY_TILE])
                else:
                    part = pl.load(gathered, [start + row, col], [1, COPY_TILE])
                pl.store(part, [row, shard * width + col], full)
    release_lane(signal, rank, epoch, tp, tp, 2 * tp, copied, offset)
    main = pl.create_tensor([M_TILE, D], dtype=pl.BF16)
    with pl.spmd(M_TILE, name_hint="draft_main_full_rms", deps=[copied], allow_early_resolve=True) as ready:
        row = pl.tile.get_block_idx()
        out = pl.cast(pl.full([1, D], dtype=pl.FP32, value=0.0), pl.BF16)
        if row < context_rows and pl.read(slots, [row]) >= 0:
            x = pl.cast(full[row : row + 1, :], pl.FP32)
            reduced = pl.col_sum(pl.reshape(pl.mul(x, x), [D // 8, 8]))
            total = pl.cast(0.0, pl.FP32)
            for j in pl.unroll(8):
                total = total + pl.read(reduced, [0, j])
            reciprocal = pl.rsqrt(pl.add(pl.full([1, 8], dtype=pl.FP32, value=RMS_EPS), total * D_INV))
            scaled = pl.mul(pl.mul(x, pl.read(reciprocal, [0, 0])), pl.cast(norm[:, :], pl.FP32))
            out = pl.cast(scaled, pl.BF16, mode="rint")
        main[row : row + 1, :] = out
    return main, ready


@pl.jit.inline(auto_scope=False)
def context_kv(
    payload: pl.Tensor, scales: pl.Tensor, wkv: pl.Tensor, skv: pl.Tensor, norm: pl.Tensor,
    cos: pl.Tensor, sin: pl.Tensor, slots: pl.Tensor, cache: pl.Tensor,
    rows: pl.constexpr, ready: pl.Scalar[pl.TASK_ID],
):
    """Project one layer's accepted context and publish its packed cache rows."""
    kv = pl.create_tensor([M_TILE, HEAD_DIM], dtype=pl.BF16)
    kv, projected = project(payload, scales, wkv, skv, kv, D, HEAD_DIM, 1, 0, 64, ready)
    with pl.spmd(rows, name_hint="draft_context_publish", deps=[projected], allow_early_resolve=True) as written:
        cache = _publish(kv, norm, cos, sin, slots, cache, rows)
    return cache, written


@pl.jit.inline(auto_scope=False)
def dspark_drafter(
    taps: pl.Tensor, main_weight: pl.Tensor, main_scale: pl.Tensor, main_norm: pl.Tensor,
    embedding: pl.Tensor, query_ids: pl.Tensor, ones: pl.Tensor, context_active: pl.Tensor, query_active: pl.Tensor,
    context_slots: pl.Tensor, query_slots: pl.Tensor, context_cos: pl.Tensor, context_sin: pl.Tensor,
    query_cos: pl.Tensor, query_sin: pl.Tensor, window: pl.Tensor, cache: pl.InOut[pl.Tensor],
    norm: pl.Tensor, linear: pl.Tensor, gain: pl.Tensor, bias: pl.Tensor, qa: pl.Tensor, sa: pl.Tensor,
    qb: pl.Tensor, sb: pl.Tensor, kv: pl.Tensor, skv: pl.Tensor, qnorm: pl.Tensor, kvnorm: pl.Tensor,
    sink: pl.Tensor, wa: pl.Tensor, swa_scale: pl.Tensor, wb: pl.Tensor, swb: pl.Tensor,
    ffn_norm: pl.Tensor, ffn_linear: pl.Tensor, ffn_coeff_scale: pl.Tensor, ffn_coeff_bias: pl.Tensor,
    ffn_router: pl.Tensor, ffn_router_bias: pl.Tensor, ffn_shared_w1: pl.Tensor, ffn_shared_s1: pl.Tensor,
    ffn_shared_w3: pl.Tensor, ffn_shared_s3: pl.Tensor, ffn_shared_w2: pl.Tensor, ffn_shared_s2: pl.Tensor,
    ffn_w1: pl.Tensor, ffn_s1: pl.Tensor, ffn_w3: pl.Tensor, ffn_s3: pl.Tensor, ffn_w2: pl.Tensor, ffn_s2: pl.Tensor,
    head_norm: pl.Tensor, head_weight: pl.Tensor, hidden: pl.Out[pl.Tensor], logits: pl.Out[pl.Tensor],
    main_window: pld.DistributedTensor, main_signal: pld.DistributedTensor,
    a_rs: pld.DistributedTensor, a_ag: pld.DistributedTensor, a_sig: pld.DistributedTensor,
    m_rs: pld.DistributedTensor, m_ag: pld.DistributedTensor, m_sig: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], proj_epoch: pl.Tensor, layer_epoch: pl.Tensor,
    proj_offset: pl.Scalar[pl.INDEX], layer_offset: pl.Scalar[pl.INDEX],
    tp: pl.constexpr, width: pl.constexpr, heads: pl.constexpr, packed_q: pl.constexpr, groups: pl.constexpr,
    inter: pl.constexpr, valid: pl.constexpr, vocab: pl.constexpr, context_rows: pl.constexpr, comm_mode: pl.constexpr,
):
    """Run three draft layers over the same five-query block."""
    main, projected = main_proj(taps, main_weight, main_scale, main_norm, ones, context_active, context_slots[0],
                                main_window, main_signal, proj_epoch, rank, tp, width, context_rows, proj_offset)
    context, codes, ctx_ready = quantize(main, ones, context_active, D, projected)
    for layer in pl.range(DSPARK_DRAFT_LAYERS):
        _context_cache, _context_ready = context_kv(
            context, codes, kv[layer], skv[layer], kvnorm[layer], context_cos, context_sin,
            context_slots[layer], cache[layer], context_rows, ctx_ready,
        )

    q_width = heads * HEAD_DIM
    x, pre = embed_tokens(embedding, query_ids, DSPARK_SPEC_TOKENS, VOCAB)
    previous_sent = pl.system.task_invalid()
    prepare = 0
    if comm_mode == "mesh":
        if SPLIT_RMS != 0 and tp == 8:
            if pl.system.available_aiv_count() >= 32:
                prepare = 1
    state_z, state_squares = rms_input_buffers(DSPARK_SPEC_TOKENS, D)
    for draft_layer in pl.range(DSPARK_DRAFT_LAYERS):
        out_pre = pl.create_tensor([DSPARK_SPEC_TOKENS, HC_MULT], dtype=pl.FP32)
        mix_post = pl.create_tensor([DSPARK_SPEC_TOKENS, HC_MULT], dtype=pl.FP32)
        comb = pl.create_tensor([DSPARK_SPEC_TOKENS, HC_MULT * HC_MULT], dtype=pl.FP32)
        out_pre, mix_post, comb, mixes = hc_project(
            x, linear[draft_layer], gain[draft_layer], bias[draft_layer], out_pre, mix_post, comb, DSPARK_SPEC_TOKENS,
        )
        normalized = pl.create_tensor([M_TILE, D], dtype=pl.BF16)
        start = pl.system.task_invalid()
        if SPLIT_RMS != 0:
            use_prepared = prepare
            if draft_layer == 0:
                use_prepared = 0
            normalized, q_input, q_codes, norm_ready = rms_quant_prepared(
                x, pre, norm[draft_layer], query_active, normalized, state_z, state_squares,
                D, DSPARK_SPEC_TOKENS, 1, use_prepared)
        else:
            normalized, q_input, q_codes, norm_ready = rms_quant(
                x, pre, norm[draft_layer], query_active, normalized, D, DSPARK_SPEC_TOKENS, 1, 1, start)
        query = pl.create_tensor([M_TILE, q_width], dtype=pl.BF16)
        query, layer_cache, q_ready, kv_ready, _q_latent, _q_norm = qkv_project(
            q_input, q_codes, query_active, qa[draft_layer], sa[draft_layer], qb[draft_layer], sb[draft_layer],
            kv[draft_layer], skv[draft_layer], qnorm[draft_layer], kvnorm[draft_layer], query_cos, query_sin,
            query_slots, query, cache[draft_layer], DSPARK_SPEC_TOKENS, heads, heads * HEAD_DIM, norm_ready,
        )
        attended = pl.create_tensor([M_TILE, q_width], dtype=pl.BF16)
        attended, attn_ready = dspark_attn(query, layer_cache, window, sink[draft_layer], attended,
                                          heads, packed_q, q_ready, kv_ready)
        a, s, latent = o_latent(attended, query_cos, query_sin, query_active, wa[draft_layer],
                                swa_scale[draft_layer], groups, heads * HEAD_DIM, groups * O_LORA, attn_ready)
        attn_out = pl.create_tensor([M_TILE, HC_MULT, D], dtype=pl.FP32)
        epoch = layer_offset + draft_layer
        attn_z, attn_squares = rms_input_buffers(DSPARK_SPEC_TOKENS, D)
        attn_sent = o_project(a, s, wb[draft_layer], swb[draft_layer], x, mix_post, comb, attn_out, a_rs, a_ag, a_sig,
                  rank, layer_epoch, tp, DSPARK_SPEC_TOKENS, width, groups * O_LORA, comm_mode, latent, mixes,
                  epoch, previous_sent, out_pre, attn_z, attn_squares, prepare)
        next_pre = pl.create_tensor([DSPARK_SPEC_TOKENS, HC_MULT], dtype=pl.FP32)
        next_state = pl.create_tensor([M_TILE, HC_MULT, D], dtype=pl.FP32)
        state_z, state_squares = rms_input_buffers(DSPARK_SPEC_TOKENS, D)
        pre, x, previous_sent = moe_layer(
            attn_out, out_pre, ffn_norm[draft_layer], ffn_linear[draft_layer], ffn_coeff_scale[draft_layer],
            ffn_coeff_bias[draft_layer], ones, query_active, ffn_router[draft_layer], ffn_router_bias[draft_layer],
            ffn_shared_w1[draft_layer], ffn_shared_s1[draft_layer], ffn_shared_w3[draft_layer], ffn_shared_s3[draft_layer],
            ffn_shared_w2[draft_layer], ffn_shared_s2[draft_layer], ffn_w1[draft_layer], ffn_s1[draft_layer],
            ffn_w3[draft_layer], ffn_s3[draft_layer], ffn_w2[draft_layer], ffn_s2[draft_layer],
            next_pre, next_state, m_rs, m_ag, m_sig, rank, layer_epoch, tp, DSPARK_SPEC_TOKENS, width, inter, valid, comm_mode,
            epoch, DSPARK_ROUTED_EXPERTS, DSPARK_ROUTE_TOPK, DSPARK_MAX_ROUTES, attn_sent,
            attn_z, attn_squares, prepare, state_z, state_squares, prepare,
        )
    if comm_mode == "mesh":
        if MESH_OVERLAP and tp == 8:
            # Keep the final publication in this scope's completion chain.
            last_mesh_send = pl.system.task_dummy(deps=[previous_sent])
    if SPLIT_RMS != 0:
        hidden, _payload, _scales, hidden_ready = rms_quant_prepared(
            x, pre, head_norm, query_active, hidden, state_z, state_squares, D, DSPARK_SPEC_TOKENS, 0, prepare)
    else:
        hidden, hidden_ready = hc_collapse_norm(x, pre, head_norm, hidden, DSPARK_SPEC_TOKENS)
    scores = pl.create_tensor([DSPARK_SPEC_TOKENS, PAIR_WORDS], dtype=pl.FP32)
    ids = pl.create_tensor([DSPARK_SPEC_TOKENS, PAIR_WORDS], dtype=pl.INT32)
    base = pl.cast(rank * vocab, pl.INT32)
    logits, _scores, _ids, _head_ready = local_lm_head(hidden, head_weight, logits, scores, ids, base,
                                                       vocab, DSPARK_SPEC_TOKENS, 2, hidden_ready, query_active)
    return cache, hidden, logits


def drafter_weights(g):
    draft = DecodeShape(g.tp, DSPARK_SPEC_TOKENS)
    specs = [TensorSpec("draft_" + name, (g.tp, DSPARK_DRAFT_LAYERS, *size), dtype)
             for name, size, dtype in attention_weight_specs(draft)]
    drop = ("x", "incoming", "ones", "active", "next_pre", "output", "epoch_state")
    specs.extend(TensorSpec("draft_ffn_" + spec.name, (g.tp, DSPARK_DRAFT_LAYERS, *spec.shape[1:]), spec.dtype)
                 for spec in moe_build(draft) if isinstance(spec, TensorSpec) and spec.name not in drop)
    bf, byte = torch.bfloat16, torch.uint8
    tensors = (
        ("main_weight", (DSPARK_MAIN_IN, g.local_d), FP8),
        ("main_scale", (DSPARK_MAIN_IN // 32, g.local_d), byte),
        ("main_norm", (1, D), bf), ("draft_cache", (DSPARK_DRAFT_LAYERS, CACHE_ROWS, WINDOW_CACHE_BYTES), byte),
        ("draft_head_norm", (1, D), bf), ("draft_head_weight", (g.vocab, D), bf),
    )
    return [*specs, *(TensorSpec(name, (g.tp, *shape), dtype) for name, shape, dtype in tensors)]


def build(g):
    i32, f32, bf = torch.int32, torch.float32, torch.bfloat16
    tensors = (
        ("taps", (CONTEXT_ROWS, DSPARK_MAIN_IN), bf), ("embedding", (VOCAB, D), bf),
        ("query_ids", (M_TILE,), i32), ("ones", (1, M_TILE), f32),
        ("context_active", (1, 8), i32), ("query_active", (1, 8), i32),
        ("context_slots", (DSPARK_DRAFT_LAYERS, M_TILE), i32), ("query_slots", (M_TILE,), i32),
        ("context_cos", (M_TILE, 32), f32), ("context_sin", (M_TILE, 32), f32),
        ("query_cos", (M_TILE, 32), f32), ("query_sin", (M_TILE, 32), f32),
        ("window", (1, DSPARK_SWA_INDEX_WIDTH), i32),
        ("hidden", (M_TILE, D), bf), ("logits", (DSPARK_SPEC_TOKENS, g.vocab), f32),
        ("proj_epoch", (1,), i32), ("layer_epoch", (1,), i32),
    )
    constants = (("tp", g.tp), ("width", g.local_d), ("heads", g.local_h), ("packed_q", draft_query_rows(g.local_h)),
                 ("groups", g.local_o_groups), ("inter", g.inter_pad), ("valid", g.inter_valid), ("vocab", g.vocab))
    return [*(TensorSpec(name, (g.tp, *shape), dtype) for name, shape, dtype in tensors),
            *drafter_weights(g), *(ScalarSpec(name, i32, value) for name, value in constants)]


@pl.jit(auto_scope=False)
def drafter_rank(
    taps: pl.Tensor, embedding: pl.Tensor, query_ids: pl.Tensor, ones: pl.Tensor,
    context_active: pl.Tensor, query_active: pl.Tensor, context_slots: pl.Tensor,
    query_slots: pl.Tensor, context_cos: pl.Tensor, context_sin: pl.Tensor, query_cos: pl.Tensor,
    query_sin: pl.Tensor, window: pl.Tensor, hidden: pl.Out[pl.Tensor], logits: pl.Out[pl.Tensor],
    proj_epoch: pl.Tensor, layer_epoch: pl.Tensor, draft_norm: pl.Tensor, draft_linear: pl.Tensor,
    draft_gain: pl.Tensor, draft_bias: pl.Tensor, draft_qa: pl.Tensor, draft_sa: pl.Tensor,
    draft_qb: pl.Tensor, draft_sb: pl.Tensor, draft_kv: pl.Tensor, draft_skv: pl.Tensor,
    draft_qnorm: pl.Tensor, draft_kvnorm: pl.Tensor, draft_sink: pl.Tensor, draft_wa: pl.Tensor,
    draft_swa_scale: pl.Tensor, draft_wb: pl.Tensor, draft_swb: pl.Tensor, draft_ffn_norm: pl.Tensor,
    draft_ffn_linear: pl.Tensor, draft_ffn_coeff_scale: pl.Tensor, draft_ffn_coeff_bias: pl.Tensor,
    draft_ffn_router: pl.Tensor, draft_ffn_router_bias: pl.Tensor, draft_ffn_shared_w1: pl.Tensor,
    draft_ffn_shared_s1: pl.Tensor, draft_ffn_shared_w3: pl.Tensor, draft_ffn_shared_s3: pl.Tensor,
    draft_ffn_shared_w2: pl.Tensor, draft_ffn_shared_s2: pl.Tensor, draft_ffn_w1: pl.Tensor,
    draft_ffn_s1: pl.Tensor, draft_ffn_w3: pl.Tensor, draft_ffn_s3: pl.Tensor, draft_ffn_w2: pl.Tensor,
    draft_ffn_s2: pl.Tensor, main_weight: pl.Tensor, main_scale: pl.Tensor, main_norm: pl.Tensor,
    draft_cache: pl.InOut[pl.Tensor], draft_head_norm: pl.Tensor, draft_head_weight: pl.Tensor,
    main_window: pld.DistributedTensor, main_signal: pld.DistributedTensor, a_rs: pld.DistributedTensor,
    a_ag: pld.DistributedTensor, a_sig: pld.DistributedTensor, m_rs: pld.DistributedTensor,
    m_ag: pld.DistributedTensor, m_sig: pld.DistributedTensor, rank: pl.Scalar[pl.INT32],
    tp: pl.constexpr, width: pl.constexpr, heads: pl.constexpr, packed_q: pl.constexpr,
    groups: pl.constexpr, inter: pl.constexpr, valid: pl.constexpr, vocab: pl.constexpr,
    comm_mode: pl.constexpr,
):
    return dspark_drafter(
        taps, main_weight, main_scale, main_norm, embedding, query_ids, ones, context_active,
        query_active, context_slots, query_slots, context_cos, context_sin, query_cos, query_sin,
        window, draft_cache, draft_norm, draft_linear, draft_gain, draft_bias, draft_qa, draft_sa,
        draft_qb, draft_sb, draft_kv, draft_skv, draft_qnorm, draft_kvnorm, draft_sink, draft_wa,
        draft_swa_scale, draft_wb, draft_swb, draft_ffn_norm, draft_ffn_linear, draft_ffn_coeff_scale,
        draft_ffn_coeff_bias, draft_ffn_router, draft_ffn_router_bias, draft_ffn_shared_w1,
        draft_ffn_shared_s1, draft_ffn_shared_w3, draft_ffn_shared_s3, draft_ffn_shared_w2,
        draft_ffn_shared_s2, draft_ffn_w1, draft_ffn_s1, draft_ffn_w3, draft_ffn_s3, draft_ffn_w2,
        draft_ffn_s2, draft_head_norm, draft_head_weight, hidden, logits, main_window, main_signal,
        a_rs, a_ag, a_sig, m_rs, m_ag, m_sig, rank, proj_epoch, layer_epoch, 0, 0, tp, width, heads,
        packed_q, groups, inter, valid, vocab, CONTEXT_ROWS, comm_mode,
    )


@pl.jit.host
def drafter_entry(
    taps: pl.Tensor, embedding: pl.Tensor, query_ids: pl.Tensor, ones: pl.Tensor,
    context_active: pl.Tensor, query_active: pl.Tensor, context_slots: pl.Tensor,
    query_slots: pl.Tensor, context_cos: pl.Tensor, context_sin: pl.Tensor, query_cos: pl.Tensor,
    query_sin: pl.Tensor, window: pl.Tensor, hidden: pl.Out[pl.Tensor], logits: pl.Out[pl.Tensor],
    proj_epoch: pl.Tensor, layer_epoch: pl.Tensor, draft_norm: pl.Tensor, draft_linear: pl.Tensor,
    draft_gain: pl.Tensor, draft_bias: pl.Tensor, draft_qa: pl.Tensor, draft_sa: pl.Tensor,
    draft_qb: pl.Tensor, draft_sb: pl.Tensor, draft_kv: pl.Tensor, draft_skv: pl.Tensor,
    draft_qnorm: pl.Tensor, draft_kvnorm: pl.Tensor, draft_sink: pl.Tensor, draft_wa: pl.Tensor,
    draft_swa_scale: pl.Tensor, draft_wb: pl.Tensor, draft_swb: pl.Tensor, draft_ffn_norm: pl.Tensor,
    draft_ffn_linear: pl.Tensor, draft_ffn_coeff_scale: pl.Tensor, draft_ffn_coeff_bias: pl.Tensor,
    draft_ffn_router: pl.Tensor, draft_ffn_router_bias: pl.Tensor, draft_ffn_shared_w1: pl.Tensor,
    draft_ffn_shared_s1: pl.Tensor, draft_ffn_shared_w3: pl.Tensor, draft_ffn_shared_s3: pl.Tensor,
    draft_ffn_shared_w2: pl.Tensor, draft_ffn_shared_s2: pl.Tensor, draft_ffn_w1: pl.Tensor,
    draft_ffn_s1: pl.Tensor, draft_ffn_w3: pl.Tensor, draft_ffn_s3: pl.Tensor, draft_ffn_w2: pl.Tensor,
    draft_ffn_s2: pl.Tensor, main_weight: pl.Tensor, main_scale: pl.Tensor, main_norm: pl.Tensor,
    draft_cache: pl.InOut[pl.Tensor], draft_head_norm: pl.Tensor, draft_head_weight: pl.Tensor,
    tp: pl.constexpr, width: pl.constexpr, heads: pl.constexpr, packed_q: pl.constexpr,
    groups: pl.constexpr, inter: pl.constexpr, valid: pl.constexpr, vocab: pl.constexpr,
    comm_mode: pl.constexpr,
):
    """Bind symmetric TP drafter weights and retained communication windows."""
    rows = DSPARK_SPEC_TOKENS
    rs_rows = LANES * tp * rows
    rs_width = width
    if comm_mode == "mesh":
        rs_width = D
    ag_rows = LANES * tp * rows
    signal_rows = LANES * 3 * tp
    main_rows = LANES * tp * CONTEXT_ROWS
    main_handle = pld.alloc_window_buffer([main_rows, width], dtype=pl.BF16)
    main_events = pld.alloc_window_buffer([LANES * 2 * tp, SIGNAL_WORDS], dtype=pl.INT32)
    attn_rs = pld.alloc_window_buffer([rs_rows, rs_width], dtype=pl.FP32)
    attn_ag = pld.alloc_window_buffer([ag_rows, width], dtype=pl.BF16)
    attn_events = pld.alloc_window_buffer([signal_rows, SIGNAL_WORDS], dtype=pl.INT32)
    moe_rs = pld.alloc_window_buffer([rs_rows, rs_width], dtype=pl.FP32)
    moe_ag = pld.alloc_window_buffer([ag_rows, width], dtype=pl.BF16)
    moe_events = pld.alloc_window_buffer([signal_rows, SIGNAL_WORDS], dtype=pl.INT32)
    for rank in pl.range(pld.world_size()):
        main_window = pld.window(main_handle, [main_rows, width], dtype=pl.BF16)
        main_signal = pld.window(main_events, [LANES * 2 * tp, SIGNAL_WORDS], dtype=pl.INT32)
        a_rs = pld.window(attn_rs, [rs_rows, rs_width], dtype=pl.FP32)
        a_ag = pld.window(attn_ag, [ag_rows, width], dtype=pl.BF16)
        a_sig = pld.window(attn_events, [signal_rows, SIGNAL_WORDS], dtype=pl.INT32)
        m_rs = pld.window(moe_rs, [rs_rows, rs_width], dtype=pl.FP32)
        m_ag = pld.window(moe_ag, [ag_rows, width], dtype=pl.BF16)
        m_sig = pld.window(moe_events, [signal_rows, SIGNAL_WORDS], dtype=pl.INT32)
        drafter_rank(
            taps[rank], embedding[rank], query_ids[rank], ones[rank], context_active[rank],
            query_active[rank], context_slots[rank], query_slots[rank], context_cos[rank],
            context_sin[rank], query_cos[rank], query_sin[rank], window[rank], hidden[rank],
            logits[rank], proj_epoch[rank], layer_epoch[rank], draft_norm[rank], draft_linear[rank],
            draft_gain[rank], draft_bias[rank], draft_qa[rank], draft_sa[rank], draft_qb[rank],
            draft_sb[rank], draft_kv[rank], draft_skv[rank], draft_qnorm[rank], draft_kvnorm[rank],
            draft_sink[rank], draft_wa[rank], draft_swa_scale[rank], draft_wb[rank], draft_swb[rank],
            draft_ffn_norm[rank], draft_ffn_linear[rank], draft_ffn_coeff_scale[rank],
            draft_ffn_coeff_bias[rank], draft_ffn_router[rank], draft_ffn_router_bias[rank],
            draft_ffn_shared_w1[rank], draft_ffn_shared_s1[rank], draft_ffn_shared_w3[rank],
            draft_ffn_shared_s3[rank], draft_ffn_shared_w2[rank], draft_ffn_shared_s2[rank],
            draft_ffn_w1[rank], draft_ffn_s1[rank], draft_ffn_w3[rank], draft_ffn_s3[rank],
            draft_ffn_w2[rank], draft_ffn_s2[rank], main_weight[rank], main_scale[rank],
            main_norm[rank], draft_cache[rank], draft_head_norm[rank], draft_head_weight[rank],
            main_window, main_signal, a_rs, a_ag, a_sig, m_rs, m_ag, m_sig, rank, tp, width, heads,
            packed_q, groups, inter, valid, vocab, comm_mode, device=rank,
        )
    return draft_cache, hidden, logits


def golden_drafter(taps, accepted, anchor, position, caches, g, mode):
    """Shape-reduced drafter with production expert counts and intermediate shards."""
    from models.deepseek_v4_1_flash_lowlat.collectives import golden_bands, rank_sum
    from models.deepseek_v4_1_flash_lowlat.config import WINDOW
    from models.deepseek_v4_1_flash_lowlat.dspark_attn import golden_dspark_attn
    from models.deepseek_v4_1_flash_lowlat.expert_routed import golden_hidden
    from models.deepseek_v4_1_flash_lowlat.gate import golden_gate, golden_route_group
    from models.deepseek_v4_1_flash_lowlat.hc import golden_collapse, golden_mixes, golden_post
    from models.deepseek_v4_1_flash_lowlat.utils import activation_values, quantize_activation, rms_norm, weight_fixture, weight_values

    rng = torch.Generator().manual_seed(311)
    dim = taps.shape[-1] // 3
    heads = 8
    rows = DSPARK_SPEC_TOKENS

    def activation(x, *, upward=False):
        return activation_values(*quantize_activation(x, upward=upward))

    def reduce(parts):
        partials = torch.stack(parts)
        actual = golden_bands(partials, mode)
        reference = rank_sum(partials).bfloat16()
        torch.testing.assert_close(actual, reference.expand_as(actual), rtol=0, atol=0)
        return actual[0]

    norm = torch.ones(dim).bfloat16()
    main_weight = weight_values(weight_fixture(3 * dim, dim, rng))
    src = activation(taps[:accepted])
    shards = [(src @ w).bfloat16() for w in main_weight.chunk(g.tp, dim=1)]
    projected = torch.cat(shards, dim=1)
    torch.testing.assert_close(projected, (src @ main_weight).bfloat16(), rtol=0, atol=0)
    main = activation(rms_norm(projected, norm, RMS_EPS))
    target_slots = (torch.arange(accepted) + position) % WINDOW

    query_tokens = torch.tensor([anchor, *([DSPARK_NOISE_TOKEN_ID] * (rows - 1))])
    x = torch.sin(query_tokens[:, None].float() + torch.arange(dim)[None, :] / dim).bfloat16().float()
    x = x.unsqueeze(1).expand(-1, HC_MULT, -1).contiguous()
    pre = torch.zeros(rows, HC_MULT)
    pre[:, 0] = 1
    cache_out = caches.clone()
    for layer in range(DSPARK_DRAFT_LAYERS):
        wkv = weight_values(weight_fixture(dim, dim, rng))
        kv = activation(rms_norm((main @ wkv).bfloat16(), norm, RMS_EPS), upward=True).bfloat16()
        cache_out[layer, target_slots] = kv
        seq_len = position + accepted
        kept = torch.arange(max(0, seq_len - WINDOW), seq_len) % WINDOW
        hcw = torch.randn(24, HC_MULT * dim, generator=rng) * 0.013
        pre_next, post, comb = golden_mixes(x, hcw, torch.ones(3), torch.zeros(24))
        z = activation(golden_collapse(x, pre, norm))
        queries = (z @ weight_values(weight_fixture(dim, heads * dim, rng))).bfloat16().reshape(rows, heads, dim)
        ephemeral = activation(rms_norm((z @ wkv).bfloat16(), norm, RMS_EPS), upward=True).bfloat16()
        values = torch.cat((cache_out[layer, kept], ephemeral), dim=0)
        sink = torch.linspace(-1.0, 1.0, heads).reshape(1, heads)
        shard_attention = [golden_dspark_attn(q, values, offset, split=True).bfloat16()
                           for q, offset in zip(queries.chunk(g.tp, 1), sink.chunk(g.tp, 1), strict=True)]
        torch.testing.assert_close(torch.cat(shard_attention, dim=1),
                                   golden_dspark_attn(queries, values, sink, split=True).bfloat16(), rtol=0, atol=0)
        wo = weight_values(weight_fixture(heads * dim, dim, rng)).chunk(g.tp, dim=0)
        x = golden_post(reduce([q.flatten(1).float() @ w for q, w in zip(shard_attention, wo, strict=True)]),
                        x, post, comb)
        pre = pre_next

        pre_next, post, comb = golden_mixes(x, hcw, torch.ones(3), torch.zeros(24))
        z = golden_collapse(x, pre, norm)
        gate = torch.randn(DSPARK_ROUTED_EXPERTS, dim, generator=rng).bfloat16()
        ids, weights = golden_gate(z, gate, torch.zeros(1, DSPARK_ROUTED_EXPERTS), DSPARK_ROUTE_TOPK)
        experts, _, _, _ = golden_route_group(ids, weights)
        assert 3 <= len(experts) <= DSPARK_MAX_ROUTES
        z = activation(z)
        partials = torch.zeros(g.tp, rows, dim)
        valid = g.inter_valid
        routed = torch.zeros(g.tp, rows, DSPARK_ROUTE_TOPK, dim)
        for rank in range(g.tp):
            for expert in [-1, *experts]:
                w1 = weight_values(weight_fixture(dim, valid, rng, n_pad=g.inter_pad, fp4=expert >= 0))
                w3 = weight_values(weight_fixture(dim, valid, rng, n_pad=g.inter_pad, fp4=expert >= 0))
                w2 = weight_values(weight_fixture(valid, dim, rng, k_pad=g.inter_pad, fp4=expert >= 0))
                if expert == -1:
                    partials[rank] = golden_hidden(z, w1, w3, torch.ones(rows), valid=valid) @ w2
                else:
                    for token, choice in (ids == expert).nonzero().tolist():
                        hidden = golden_hidden(z[token:token + 1], w1, w3, weights[token:token + 1, choice], valid=valid)
                        routed[rank, token, choice] = (hidden @ w2)[0]
        for choice in range(DSPARK_ROUTE_TOPK):
            partials += routed[:, :, choice]
        x = golden_post(reduce(partials.unbind(0)), x, post, comb)
        pre = pre_next
    hidden = golden_collapse(x, pre, norm)
    head = torch.randn(128, dim, generator=rng).bfloat16()
    logits = torch.cat(tuple(hidden.float() @ w.float().T for w in head.chunk(g.tp)), dim=-1)
    return hidden, logits, cache_out


def check(g):
    from models.deepseek_v4_1_flash_lowlat.config import WINDOW
    from models.deepseek_v4_1_flash_lowlat.expert_routed import check_n_split
    from models.deepseek_v4_1_flash_lowlat.qkv_proj_rope import golden_window

    rng = torch.Generator().manual_seed(30)
    taps = torch.randn(6, 192, generator=rng).bfloat16()
    history = torch.randn(DSPARK_DRAFT_LAYERS, WINDOW, 64, generator=rng).bfloat16()
    position = 127
    for accepted in (1, 3, 6):
        rsag = golden_drafter(taps, accepted, 10, position, history, g, "rsag")
        mesh = golden_drafter(taps, accepted, 10, position, history, g, "mesh")
        for actual, want in zip(rsag, mesh, strict=True):
            torch.testing.assert_close(actual, want, rtol=0, atol=0)
        unchanged = torch.ones(WINDOW, dtype=torch.bool)
        unchanged[(torch.arange(accepted) + position) % WINDOW] = False
        torch.testing.assert_close(rsag[2][:, unchanged], history[:, unchanged], atol=0, rtol=0)
    values = torch.randn(6, HEAD_DIM, generator=rng).bfloat16()
    cache = torch.full((2, WINDOW, WINDOW_CACHE_BYTES), 7, dtype=torch.uint8)
    slots = torch.tensor([127, 0, -1, -1, -1, -1])
    packed = golden_window(cache, values, slots).flatten(0, 1)
    assert (packed[[0, 127]] != 7).any() and (packed[1:127] == 7).all() and (packed[128:] == 7).all()
    check_n_split(g)


if __name__ == "__main__":
    validate(drafter_entry, build, check, distributed=True, comm_modes=COMM_MODES)
