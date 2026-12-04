# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# ci: no-sim
"""Single-layer batch-one validation graph for SWA, MoE, and the TP LM head."""

import pypto.language as pl
import pypto.language.distributed as pld
import torch
from golden import ScalarSpec, TensorSpec

from models.deepseek_v4_1_flash_lowlat.collectives import COMM_MODES, LANES, golden_bands, publish_argmax, reduce_argmax
from models.deepseek_v4_1_flash_lowlat.config import D, EXPERTS, HEAD_DIM, HC_MULT, O_LORA, ROUTE_TOPK
from models.deepseek_v4_1_flash_lowlat.decode_shapes import MAX_ROUTES, M_TILE, SIGNAL_WORDS, WINDOW_UNION
from models.deepseek_v4_1_flash_lowlat.hc import hc_collapse_norm, hc_project
from models.deepseek_v4_1_flash_lowlat.lm_head import PAIR_WORDS, local_lm_head
from models.deepseek_v4_1_flash_lowlat.moe import moe_layer
from models.deepseek_v4_1_flash_lowlat.moe import build as moe_build
from models.deepseek_v4_1_flash_lowlat.o_proj import o_latent, o_project
from models.deepseek_v4_1_flash_lowlat.o_proj import build as o_build
from models.deepseek_v4_1_flash_lowlat.projection import rms_input_buffers, rms_quant
from models.deepseek_v4_1_flash_lowlat.qkv_proj_rope import qkv_project
from models.deepseek_v4_1_flash_lowlat.qkv_proj_rope import build as qkv_build
from models.deepseek_v4_1_flash_lowlat.swa import UNION_TILE, golden_swa, swa
from models.deepseek_v4_1_flash_lowlat.validation import validate

CACHE_ROWS = 256


@pl.jit.inline(auto_scope=False)
def attention_layer(
    x: pl.Tensor, incoming: pl.Tensor, norm: pl.Tensor, linear: pl.Tensor,
    coeff_scale: pl.Tensor, coeff_bias: pl.Tensor, ones: pl.Tensor, active: pl.Tensor,
    qa: pl.Tensor, sa: pl.Tensor, qb: pl.Tensor, sb: pl.Tensor, kv: pl.Tensor, skv: pl.Tensor,
    qnorm: pl.Tensor, kvnorm: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor, write_slots: pl.Tensor,
    cache: pl.InOut[pl.Tensor], union_slots: pl.Tensor, keys: pl.Tensor, positions: pl.Tensor, sink: pl.Tensor,
    woa: pl.Tensor, soa: pl.Tensor, wob: pl.Tensor, sob: pl.Tensor,
    next_pre: pl.Tensor, output: pl.Tensor,
    rs: pld.DistributedTensor, ag: pld.DistributedTensor, signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], epoch_state: pl.Tensor, tp: pl.constexpr, rows: pl.constexpr, width: pl.constexpr,
    heads: pl.constexpr, q_width: pl.constexpr, packed_q: pl.constexpr,
    groups: pl.constexpr, o_width: pl.constexpr, comm_mode: pl.constexpr,
):
    post = pl.create_tensor([rows, HC_MULT], dtype=pl.FP32)
    comb = pl.create_tensor([rows, HC_MULT * HC_MULT], dtype=pl.FP32)
    next_pre, post, comb, mixes = hc_project(x, linear, coeff_scale, coeff_bias, next_pre, post, comb, rows)
    collapsed = pl.create_tensor([M_TILE, D], dtype=pl.BF16)
    start = pl.system.task_invalid()
    collapsed, q_input, q_codes, z_ready = rms_quant(
        x, incoming, norm, active, collapsed, D, rows, 1, 1, start)
    query = pl.create_tensor([M_TILE, q_width], dtype=pl.BF16)
    query, cache, q_ready, kv_ready, _latent, _latent_ready = qkv_project(
        q_input, q_codes, active, qa, sa, qb, sb, kv, skv, qnorm, kvnorm, cos, sin, write_slots,
        query, cache, rows, heads, q_width, z_ready,
    )
    attended = pl.create_tensor([M_TILE, q_width], dtype=pl.BF16)
    attended, attn_ready = swa(query, cache, union_slots, keys, positions, sink, attended,
                              rows, heads, packed_q, CACHE_ROWS, q_ready, kv_ready, False)
    a, s, ready = o_latent(attended, cos, sin, active, woa, soa,
                           groups, q_width, o_width, attn_ready)
    next_z, next_squares = rms_input_buffers(rows, D)
    o_project(a, s, wob, sob, x, post, comb, output, rs, ag, signal,
              rank, epoch_state, tp, rows, width, o_width, comm_mode, ready, mixes, 0, start,
              next_pre, next_z, next_squares, 0)
    return next_pre, output, cache


@pl.jit.inline(auto_scope=False)
def sample_layer(
    x: pl.Tensor, incoming: pl.Tensor, norm: pl.Tensor, weight: pl.Tensor, result: pl.Tensor,
    pairs: pld.DistributedTensor, signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], epoch_state: pl.Tensor,
    tp: pl.constexpr, rows: pl.constexpr, vocab: pl.constexpr, epoch_offset: pl.Scalar[pl.INDEX],
):
    z = pl.create_tensor([M_TILE, D], dtype=pl.BF16)
    z, ready = hc_collapse_norm(x, incoming, norm, z, rows)
    scores = pl.create_tensor([rows, PAIR_WORDS], dtype=pl.FP32)
    ids = pl.create_tensor([rows, PAIR_WORDS], dtype=pl.INT32)
    unused = pl.create_tensor([1, PAIR_WORDS], dtype=pl.FP32)
    base = pl.cast(rank * vocab, pl.INT32)
    unused, scores, ids, projected = local_lm_head(z, weight, unused, scores, ids, base, vocab, rows, 0, ready, ids)
    sent = publish_argmax(scores, ids, pairs, signal, rank, epoch_state, tp, rows, projected, epoch_offset)
    result = reduce_argmax(scores, ids, pairs, signal, result, rank, epoch_state, tp, rows, sent, epoch_offset, projected)
    return result


@pl.jit(auto_scope=False)
def single_layer_rank(
    x: pl.Tensor, incoming: pl.Tensor, norm: pl.Tensor, linear: pl.Tensor,
    coeff_scale: pl.Tensor, coeff_bias: pl.Tensor, ones: pl.Tensor, active: pl.Tensor,
    router: pl.Tensor, router_bias: pl.Tensor,
    shared_w1: pl.Tensor, shared_s1: pl.Tensor, shared_w3: pl.Tensor, shared_s3: pl.Tensor,
    shared_w2: pl.Tensor, shared_s2: pl.Tensor,
    w1: pl.Tensor, s1: pl.Tensor, w3: pl.Tensor, s3: pl.Tensor, w2: pl.Tensor, s2: pl.Tensor,
    qa: pl.Tensor, sa: pl.Tensor, qb: pl.Tensor, sb: pl.Tensor, kv: pl.Tensor, skv: pl.Tensor,
    qnorm: pl.Tensor, kvnorm: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor, write_slots: pl.Tensor,
    woa: pl.Tensor, soa: pl.Tensor, wob: pl.Tensor, sob: pl.Tensor,
    union_slots: pl.Tensor, keys: pl.Tensor, positions: pl.Tensor, sink: pl.Tensor, head_weight: pl.Tensor,
    epoch_state: pl.Tensor, cache: pl.InOut[pl.Tensor], sampled: pl.Out[pl.Tensor],
    attn_pre: pl.Out[pl.Tensor], attn_state: pl.Out[pl.Tensor],
    moe_pre: pl.Out[pl.Tensor], moe_state: pl.Out[pl.Tensor],
    a_rs: pld.DistributedTensor, a_ag: pld.DistributedTensor, a_signal: pld.DistributedTensor,
    m_rs: pld.DistributedTensor, m_ag: pld.DistributedTensor, m_signal: pld.DistributedTensor,
    pairs: pld.DistributedTensor, head_signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32],
    tp: pl.constexpr, rows: pl.constexpr, width: pl.constexpr, inter: pl.constexpr, valid: pl.constexpr,
    heads: pl.constexpr, q_width: pl.constexpr, packed_q: pl.constexpr, groups: pl.constexpr, o_width: pl.constexpr,
    vocab: pl.constexpr, comm_mode: pl.constexpr,
):
    """Run the rank-local graph with resident epoch, cache slots and positions."""
    attn_pre, attn_state, cache = attention_layer(
        x, incoming, norm, linear, coeff_scale, coeff_bias, ones, active,
        qa, sa, qb, sb, kv, skv, qnorm, kvnorm, cos, sin, write_slots, cache,
        union_slots, keys, positions, sink, woa, soa, wob, sob,
        attn_pre, attn_state, a_rs, a_ag, a_signal,
        rank, epoch_state, tp, rows, width, heads, q_width, packed_q, groups, o_width, comm_mode,
    )
    start = pl.system.task_invalid()
    z, squares = rms_input_buffers(rows, D)
    moe_pre, moe_state, sent = moe_layer(
        attn_state, attn_pre, norm, linear, coeff_scale, coeff_bias, ones, active, router, router_bias,
        shared_w1, shared_s1, shared_w3, shared_s3, shared_w2, shared_s2,
        w1, s1, w3, s3, w2, s2, moe_pre, moe_state, m_rs, m_ag, m_signal, rank, epoch_state,
        tp, rows, width, inter, valid, comm_mode, 0, EXPERTS, ROUTE_TOPK, MAX_ROUTES, start,
        z, squares, 0, z, squares, 0,
    )
    sampled = sample_layer(moe_state, moe_pre, norm, head_weight, sampled,
                           pairs, head_signal, rank, epoch_state, tp, rows, vocab, 0)
    return sampled, cache, attn_pre, attn_state, moe_pre, moe_state


@pl.jit.host
def single_layer_entry(
    x: pl.Tensor, incoming: pl.Tensor, norm: pl.Tensor, linear: pl.Tensor,
    coeff_scale: pl.Tensor, coeff_bias: pl.Tensor, ones: pl.Tensor, active: pl.Tensor,
    router: pl.Tensor, router_bias: pl.Tensor,
    shared_w1: pl.Tensor, shared_s1: pl.Tensor, shared_w3: pl.Tensor, shared_s3: pl.Tensor,
    shared_w2: pl.Tensor, shared_s2: pl.Tensor,
    w1: pl.Tensor, s1: pl.Tensor, w3: pl.Tensor, s3: pl.Tensor, w2: pl.Tensor, s2: pl.Tensor,
    qa: pl.Tensor, sa: pl.Tensor, qb: pl.Tensor, sb: pl.Tensor, kv: pl.Tensor, skv: pl.Tensor,
    qnorm: pl.Tensor, kvnorm: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor, write_slots: pl.Tensor,
    woa: pl.Tensor, soa: pl.Tensor, wob: pl.Tensor, sob: pl.Tensor,
    union_slots: pl.Tensor, keys: pl.Tensor, positions: pl.Tensor, sink: pl.Tensor, head_weight: pl.Tensor,
    epoch_state: pl.Tensor, cache: pl.InOut[pl.Tensor], sampled: pl.Out[pl.Tensor],
    attn_pre: pl.Out[pl.Tensor], attn_state: pl.Out[pl.Tensor],
    moe_pre: pl.Out[pl.Tensor], moe_state: pl.Out[pl.Tensor],
    tp: pl.constexpr, rows: pl.constexpr, width: pl.constexpr, inter: pl.constexpr, valid: pl.constexpr,
    heads: pl.constexpr, q_width: pl.constexpr, packed_q: pl.constexpr, groups: pl.constexpr, o_width: pl.constexpr,
    vocab: pl.constexpr, comm_mode: pl.constexpr,
):
    """Bind one rank-local L2 program per device.

    Start at epoch one on zeroed windows. Advance the resident epoch monotonically
    while keeping the same windows and completing each dispatch before updating state.
    """
    rs_rows = LANES * tp * rows
    rs_width = width
    if comm_mode == "mesh":
        rs_width = D
    ag_rows = LANES * tp * rows
    sig_rows = LANES * 3 * tp
    attn_rs = pld.alloc_window_buffer([rs_rows, rs_width], dtype=pl.FP32)
    attn_ag = pld.alloc_window_buffer([ag_rows, width], dtype=pl.BF16)
    attn_signal = pld.alloc_window_buffer([sig_rows, SIGNAL_WORDS], dtype=pl.INT32)
    moe_rs = pld.alloc_window_buffer([rs_rows, rs_width], dtype=pl.FP32)
    moe_ag = pld.alloc_window_buffer([ag_rows, width], dtype=pl.BF16)
    moe_signal = pld.alloc_window_buffer([sig_rows, SIGNAL_WORDS], dtype=pl.INT32)
    argmax = pld.alloc_window_buffer([LANES * tp, 16], dtype=pl.INT32)
    head_sig = pld.alloc_window_buffer([LANES * 2 * tp, SIGNAL_WORDS], dtype=pl.INT32)
    for rank in pl.range(pld.world_size()):
        a_rs = pld.window(attn_rs, [rs_rows, rs_width], dtype=pl.FP32)
        a_ag = pld.window(attn_ag, [ag_rows, width], dtype=pl.BF16)
        a_sig = pld.window(attn_signal, [sig_rows, SIGNAL_WORDS], dtype=pl.INT32)
        m_rs = pld.window(moe_rs, [rs_rows, rs_width], dtype=pl.FP32)
        m_ag = pld.window(moe_ag, [ag_rows, width], dtype=pl.BF16)
        m_sig = pld.window(moe_signal, [sig_rows, SIGNAL_WORDS], dtype=pl.INT32)
        pairs = pld.window(argmax, [LANES * tp, 16], dtype=pl.INT32)
        signal = pld.window(head_sig, [LANES * 2 * tp, SIGNAL_WORDS], dtype=pl.INT32)
        single_layer_rank(
            x[rank], incoming[rank], norm[rank], linear[rank], coeff_scale[rank], coeff_bias[rank],
            ones[rank], active[rank], router[rank], router_bias[rank],
            shared_w1[rank], shared_s1[rank], shared_w3[rank], shared_s3[rank], shared_w2[rank], shared_s2[rank],
            w1[rank], s1[rank], w3[rank], s3[rank], w2[rank], s2[rank],
            qa[rank], sa[rank], qb[rank], sb[rank], kv[rank], skv[rank],
            qnorm[rank], kvnorm[rank], cos[rank], sin[rank], write_slots[rank],
            woa[rank], soa[rank], wob[rank], sob[rank], union_slots[rank], keys[rank], positions[rank], sink[rank],
            head_weight[rank], epoch_state[rank], cache[rank], sampled[rank],
            attn_pre[rank], attn_state[rank], moe_pre[rank], moe_state[rank],
            a_rs, a_ag, a_sig, m_rs, m_ag, m_sig, pairs, signal, rank,
            tp, rows, width, inter, valid, heads, q_width, packed_q, groups, o_width, vocab, comm_mode, device=rank,
        )
    return sampled, cache, attn_pre, attn_state, moe_pre, moe_state


def build(g):
    moe_tensors = [s for s in moe_build(g) if isinstance(s, TensorSpec) and s.name not in ("next_pre", "output", "epoch_state")]
    qkv = {s.name: s for s in qkv_build(g) if isinstance(s, TensorSpec)}
    opr = {s.name: s for s in o_build(g) if isinstance(s, TensorSpec)}
    qkv_names = ("qa", "sa", "qb", "sb", "kv", "skv", "qnorm", "kvnorm", "cos", "sin", "slots")
    o_names = ("wa", "sa", "wb", "sb")
    o_out_names = ("woa", "soa", "wob", "sob")
    specs = list(moe_tensors)
    for name in qkv_names:
        spec = qkv[name]
        specs.append(TensorSpec("write_slots" if name == "slots" else name, [g.tp, *spec.shape], spec.dtype))
    for name, dst in zip(o_names, o_out_names, strict=True):
        spec = opr[name]
        specs.append(TensorSpec(dst, spec.shape, spec.dtype))
    specs.extend((
        TensorSpec("union_slots", [g.tp, 1, UNION_TILE], torch.int32),
        TensorSpec("keys", [g.tp, 1, UNION_TILE], torch.int32),
        TensorSpec("positions", [g.tp, 1, M_TILE], torch.int32),
        TensorSpec("sink", [g.tp, 1, g.local_h], torch.float32),
        TensorSpec("head_weight", [g.tp, g.vocab, D], torch.bfloat16),
        TensorSpec("epoch_state", [g.tp, 1], torch.int32, init_value=torch.ones),
        TensorSpec("cache", [g.tp, *qkv["cache"].shape], torch.uint8),
        TensorSpec("sampled", [g.tp, g.rows, PAIR_WORDS], torch.int32),
        TensorSpec("attn_pre", [g.tp, g.rows, HC_MULT], torch.float32),
        TensorSpec("attn_state", [g.tp, M_TILE, HC_MULT, D], torch.float32),
        TensorSpec("moe_pre", [g.tp, g.rows, HC_MULT], torch.float32),
        TensorSpec("moe_state", [g.tp, M_TILE, HC_MULT, D], torch.float32),
    ))
    scalars = (
        ("tp", g.tp), ("rows", g.rows), ("width", g.local_d), ("inter", g.inter_pad), ("valid", g.inter_valid),
        ("heads", g.local_h), ("q_width", g.local_h * HEAD_DIM), ("packed_q", max(M_TILE, g.rows * g.local_h)),
        ("groups", g.local_o_groups), ("o_width", g.local_o_groups * O_LORA),
        ("vocab", g.vocab),
    )
    return [*specs, *(ScalarSpec(name, torch.int32, value) for name, value in scalars)]


def check(g):
    from models.deepseek_v4_1_flash_lowlat.collectives import golden_argmax, rank_sum
    from models.deepseek_v4_1_flash_lowlat.config import INTER, O_GROUPS, ROUTE_TOPK
    from models.deepseek_v4_1_flash_lowlat.expert_routed import golden_hidden
    from models.deepseek_v4_1_flash_lowlat.gate import golden_gate
    from models.deepseek_v4_1_flash_lowlat.hc import golden_collapse, golden_mixes, golden_post
    from models.deepseek_v4_1_flash_lowlat.o_proj import golden_o_project
    from models.deepseek_v4_1_flash_lowlat.qkv_proj_rope import golden_qkv, golden_window
    from models.deepseek_v4_1_flash_lowlat.utils import activation_values, quantize_activation, weight_fixture, weight_values

    rng = torch.Generator().manual_seed(91)
    fixture_d = 64
    fixture_vocab = 128
    x = torch.randn(g.rows, HC_MULT, fixture_d, generator=rng)
    norm = torch.ones(fixture_d)
    hc_weight = torch.randn(24, HC_MULT * fixture_d, generator=rng) * 0.01
    hc_scale = torch.ones(3)
    hc_bias = torch.zeros(24)
    incoming = torch.full((g.rows, HC_MULT), 0.25)
    pre, a_post, a_comb = golden_mixes(x, hc_weight, hc_scale, hc_bias)
    normalized = golden_collapse(x, incoming, norm)

    key_pos = torch.arange(WINDOW_UNION)
    pos = torch.arange(127, 127 + g.rows)
    slots = (key_pos + 130) % CACHE_ROWS
    slots[31] = -1
    cosine = torch.ones(g.rows, 32)
    sine = torch.zeros_like(cosine)
    qa = weight_values(weight_fixture(fixture_d, fixture_d, rng))
    qb = weight_values(weight_fixture(fixture_d, O_GROUPS * HEAD_DIM, rng))
    wkv = weight_values(weight_fixture(fixture_d, HEAD_DIM, rng))
    query, append = golden_qkv(normalized, qa, qb, wkv, norm, torch.ones(HEAD_DIM), cosine, sine)
    old_kv = torch.randn(WINDOW_UNION, HEAD_DIM, generator=rng).bfloat16()
    packed = golden_window(torch.zeros(2, 128, 544, dtype=torch.uint8), old_kv, slots)
    packed = golden_window(packed, append, slots[pos])
    backing = packed.reshape(-1, 544)[slots.clamp_min(0)]
    payload = backing[:, :HEAD_DIM].contiguous().view(torch.float8_e4m3fn)
    scale = backing[:, HEAD_DIM:].contiguous().view(torch.bfloat16)
    values = (payload.float() * scale.float().repeat_interleave(32, dim=-1)).bfloat16()
    sink = torch.linspace(-1, 1, O_GROUPS)
    attended = golden_swa(query, values, pos, key_pos, slots, sink)
    per_query = [
        golden_swa(query[i : i + 1], values[k - 127 : k + 1], pos[i : i + 1],
                   key_pos[k - 127 : k + 1], slots[k - 127 : k + 1], sink)
        for i, k in enumerate(pos.tolist())
    ]
    torch.testing.assert_close(attended, torch.cat(per_query), atol=1e-3, rtol=1e-3)
    wo_a = torch.stack([weight_values(weight_fixture(HEAD_DIM, fixture_d, rng)) for _ in range(O_GROUPS)])
    wo_b = weight_values(weight_fixture(O_GROUPS * fixture_d, fixture_d, rng))
    attn_ref = golden_o_project(attended, cosine, sine, wo_a, wo_b)
    attn_parts = [
        golden_o_project(golden_swa(q, values, pos, key_pos, slots, z), cosine, sine, a, b)
        for q, z, a, b in zip(query.chunk(g.tp, 1), sink.chunk(g.tp), wo_a.chunk(g.tp), wo_b.chunk(g.tp), strict=True)
    ]
    attn_full = golden_post(attn_ref.bfloat16(), x, a_post, a_comb)
    attn_tp = golden_post(rank_sum(attn_parts).bfloat16(), x, a_post, a_comb)
    torch.testing.assert_close(attn_tp, attn_full, rtol=1e-3, atol=1e-3)
    for mode in COMM_MODES:
        for reduced in golden_bands(torch.stack(attn_parts), mode):
            torch.testing.assert_close(golden_post(reduced, x, a_post, a_comb), attn_tp, rtol=0, atol=0)

    router = torch.randn(ROUTE_TOPK, fixture_d, generator=rng).bfloat16()
    banks = [
        (
            weight_values(weight_fixture(fixture_d, INTER, rng, fp4=expert != 0)),
            weight_values(weight_fixture(fixture_d, INTER, rng, fp4=expert != 0)),
            weight_values(weight_fixture(INTER, fixture_d, rng, fp4=expert != 0)),
        )
        for expert in range(ROUTE_TOPK + 1)
    ]
    head = torch.randn(fixture_vocab, fixture_d, generator=rng).bfloat16()

    def ffn_result(hc, ranks):
        next_pre, post, comb = golden_mixes(hc, hc_weight, hc_scale, hc_bias)
        source = golden_collapse(hc, pre, norm)
        ids, weights = golden_gate(source, router, torch.zeros(1, ROUTE_TOPK))
        q, qs = quantize_activation(source)
        source = activation_values(q, qs)
        parts = []
        inter = INTER // ranks
        for rank in range(ranks):
            section = slice(rank * inter, (rank + 1) * inter)
            w1, w3, w2 = banks[0]
            partial = golden_hidden(source, w1[:, section], w3[:, section], torch.ones(g.rows)) @ w2[section]
            for row in range(g.rows):
                for choice in range(ROUTE_TOPK):
                    w1, w3, w2 = banks[1 + ids[row, choice].item()]
                    xx = source[row : row + 1]
                    weight = weights[row : row + 1, choice]
                    routed = golden_hidden(xx, w1[:, section], w3[:, section], weight)
                    partial[row] += (routed @ w2[section])[0]
            parts.append(partial)
        result = golden_post(rank_sum(parts).bfloat16(), hc, post, comb)
        for mode in COMM_MODES:
            for reduced in golden_bands(torch.stack(parts), mode):
                torch.testing.assert_close(golden_post(reduced, hc, post, comb), result, rtol=0, atol=0)
        return golden_collapse(result, next_pre, norm)

    expected = ffn_result(attn_full, 1).float() @ head.float().T
    output = ffn_result(attn_tp, g.tp).float()
    logits = [output @ shard.float().T for shard in head.chunk(g.tp)]
    torch.testing.assert_close(torch.cat(logits, dim=-1), expected, rtol=0.02, atol=0.03)
    maxima = [value.max(dim=-1) for value in logits]
    scores = torch.stack([value.values for value in maxima])
    ids = torch.stack([value.indices + i * (fixture_vocab // g.tp) for i, value in enumerate(maxima)])
    torch.testing.assert_close(golden_argmax(scores, ids), expected.argmax(-1))


if __name__ == "__main__":
    validate(single_layer_entry, build, check, distributed=True, comm_modes=COMM_MODES)
