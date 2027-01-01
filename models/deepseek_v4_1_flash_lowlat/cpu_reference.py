# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compare tensor-parallel operator references with independent dense CPU Torch computations."""

if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "models.deepseek_v4_1_flash_lowlat"

import pypto.language as pl
import torch
import torch.nn.functional as F

from .comm_mesh import golden_comm, golden_mesh, mesh_case_inputs
from .config import (
    C1A_STORAGE_ROWS,
    C2A_STORAGE_ROWS,
    D,
    DRAFT_T,
    FLASH,
    ROUTED_INTER_TILE,
    ROUTED_NZ,
    ROUTED_W13_N_TILE,
    ROUTED_W2_N_TILE,
    T,
    T_PAD,
    TP_SIZE,
)
from .decode_metadata import (
    ROWS,
    SAMPLED_IDS_PAD,
    STATE_PROPOSAL_START,
    STATE_TOKEN_WIDTH,
    _accepted_token,
    _commit_prefix,
)
from .engram import KV_OUT, golden_engram_projection
from .hc import golden_hc_post
from .input_pack import prepare_compressed_lens
from .moe_tp import golden_moe_partial, golden_routes
from .o_proj_tp import golden_o_partial
from .quant import (
    FP4_VALUES,
    interleave_w13,
    pack_fp4_panels,
    pack_fp4_w13_lanes,
    pack_fp8_nz,
    pack_mx_b_scale,
    pack_mx_b_scale_banks,
    pack_routed_nz,
    unpack_fp4_panels,
    unpack_fp4_w13_lanes,
)
from .tp_embedding import embedding_case_ids, golden_embedding
from .validation import operator_specs


def activation(x):
    groups = x.float().unflatten(-1, (-1, 32))
    peak = groups.abs().amax(-1, keepdim=True)
    exponent = peak.clamp_min(2**-120).log2().floor().sub(8).clamp_min(-127)
    scale = exponent.exp2()
    return ((groups / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float() * scale).flatten(-2)


def weight(shape, *, fp4=False):
    k, n = shape[-2:]
    if fp4:
        data = torch.randint(0, 16, shape, dtype=torch.uint8)
    else:
        data = torch.randint(-4, 5, shape, dtype=torch.int8).to(torch.float8_e4m3fn)
    codes = torch.randint(119, 123, (*shape[:-2], k // 32, n), dtype=torch.uint8)
    return data, codes


def dense(w):
    data, codes = w
    scale = (codes.float() - 127).exp2().repeat_interleave(32, -2)
    values = FP4_VALUES[data.long()] if data.dtype == torch.uint8 else data.float()
    return values * scale


def packed(w):
    data, scale = w
    data = data.reshape(-1, data.shape[-1])
    scale = scale.reshape(-1, scale.shape[-1])
    return pack_fp8_nz(data), pack_mx_b_scale(scale).view(torch.float8_e8m0fnu)


def check_collectives(tp):
    inputs = mesh_case_inputs(tp)
    outputs = torch.empty_like(inputs)
    residual = torch.randn(T_PAD, FLASH.hc_mult, D)
    states = torch.empty(tp, 4, *residual.shape)
    post = torch.rand(T_PAD, FLASH.hc_mult)
    comb = torch.rand(T_PAD, FLASH.hc_mult, FLASH.hc_mult)
    golden_comm(dict(inputs=inputs, outputs=outputs, states=states, residual=residual, post=post, comb=comb))
    for step, hc_rows in enumerate((T, T, DRAFT_T, T)):
        local = inputs[:, step].float()
        if step:
            local = (local + residual[:, 0]).bfloat16().float()
        summed = sum(local.unbind(0)).bfloat16()
        summed[T:] = 0
        torch.testing.assert_close(outputs[:, step], summed.expand(tp, -1, -1), rtol=0, atol=0)
        hc_partials = (inputs[:, step].float() + summed.float()).bfloat16()
        hc_sum = sum(hc_partials.float().unbind(0)).bfloat16()
        hc_sum[hc_rows:] = 0
        value = hc_sum.float()[:, None] * post[:, :, None]
        for k in range(FLASH.hc_mult):
            value = torch.addcmul(
                value.double(), residual[:, k : k + 1].double(), comb[:, k, :, None].double()
            ).float()
        residual = value
        torch.testing.assert_close(states[:, step], residual.expand(tp, -1, -1, -1), rtol=0, atol=0)

    vocab = FLASH.vocab_size
    table = (torch.arange(vocab) % 251).bfloat16()[:, None].expand(-1, D)
    ids = embedding_case_ids(tp)
    shards = table.unflatten(0, (tp, -1))
    hc, mix = golden_embedding(ids, shards)
    lookup = torch.zeros(T, D)
    for rank, shard in enumerate(shards):
        local = ids - rank * shard.shape[0]
        hits = (local >= 0) & (local < shard.shape[0])
        lookup[hits] += F.embedding(local[hits], shard).float()
    torch.testing.assert_close(hc[:T], lookup[:, None].expand_as(hc[:T]), rtol=0, atol=0)
    torch.testing.assert_close(hc[:T, 0], F.embedding(ids, table).float(), rtol=0, atol=0)
    if hc[T:].count_nonzero() or not mix[:, 0].eq(1).all() or mix[:, 1:].count_nonzero():
        raise ValueError("invalid padded embedding or HC coefficients")


def check_projection():
    groups, heads, dim = FLASH.o_groups, FLASH.num_attention_heads, FLASH.head_dim
    lora = FLASH.o_lora_rank
    attended = torch.randn(T, heads, dim).bfloat16()
    angles = torch.randn(T, FLASH.qk_rope_head_dim // 2)
    cos, sin = angles.cos(), angles.sin()
    wa = weight((groups, dim * heads // groups, lora))
    wb = weight((groups * lora, D))
    real, imag = attended[..., -64:].float().unflatten(-1, (-1, 2)).unbind(-1)
    tail = torch.stack(
        (real * cos[:, None] + imag * sin[:, None], imag * cos[:, None] - real * sin[:, None]), -1
    )
    rotated = torch.cat((attended[..., :-64], tail.flatten(-2).bfloat16()), -1).reshape(T, groups, -1)
    latent = torch.einsum("tgi,gio->tgo", activation(rotated), dense(wa)).bfloat16()
    features = activation(latent.flatten(1))
    weight_b = dense(wb)
    for tp in (2, 4, 8):
        partials = []
        for rank in range(tp):
            group = slice(rank * groups // tp, (rank + 1) * groups // tp)
            bw = packed(tuple(v.chunk(tp, dim=0)[rank] for v in wb))
            aw = packed((wa[0][group], wa[1][group]))
            partials.append(golden_o_partial(attended.chunk(tp, 1)[rank], cos, sin, *aw, *bw))
        dense_partials = [a @ b for a, b in zip(features.chunk(tp, 1), weight_b.chunk(tp, 0))]
        expected = sum(partial.bfloat16().float() for partial in dense_partials).bfloat16()
        torch.testing.assert_close(golden_mesh(partials).float(), expected.float(), rtol=0.008, atol=1e-4)


def check_fp4_panels():
    codes = torch.arange(16, dtype=torch.uint8)
    expected = torch.tensor([0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE], dtype=torch.uint8)
    for tile in (ROUTED_W13_N_TILE, ROUTED_W2_N_TILE):
        rows = codes.repeat(2 * tile // 16).expand(2, 3, 4, -1).clone()
        rows[..., 1::2, :] = rows[..., 1::2, :].flip(-1)
        rows[..., tile:] ^= 8
        panels = pack_fp4_panels(rows, tile)
        torch.testing.assert_close(panels[0, 0, 0, 0, :8], expected)
        torch.testing.assert_close(panels[0, 0, 1, 0, :8], expected ^ 0x88)
        values = unpack_fp4_panels(panels)
        torch.testing.assert_close(values.view(torch.int32), FP4_VALUES[rows.long()].view(torch.int32))
        torch.testing.assert_close(pack_fp4_panels(values, tile), panels)


def check_w13_lanes():
    k = torch.arange(512)[:, None]
    n = torch.arange(128)[None, :]
    gate = ((k // 128 + n // 64 + n + torch.arange(6)[:, None, None]) % 16).byte().reshape(2, 3, 512, 128)
    up = 15 - gate
    lanes = pack_fp4_w13_lanes(gate, up)
    assert lanes.shape == (2, 3, 2, 2, 256, 64) and lanes.is_contiguous()
    for panel in range(2):
        for lane in range(2):
            for block in range(2):
                rows = slice(block * 256 + lane * 128, block * 256 + (lane + 1) * 128)
                cols = slice(panel * 64, (panel + 1) * 64)
                pair = torch.cat((gate[..., rows, cols], up[..., rows, cols]), dim=-1)
                expected = pair[..., ::2] | (pair[..., 1::2] << 4)
                torch.testing.assert_close(
                    lanes[..., panel, lane, block * 128 : (block + 1) * 128, :], expected
                )
    for actual, codes in zip(unpack_fp4_w13_lanes(lanes), (gate, up)):
        torch.testing.assert_close(actual.view(torch.int32), FP4_VALUES[codes.long()].view(torch.int32))


def check_moe():
    inter = FLASH.moe_intermediate_size
    experts = 7
    routed = [weight((experts, k, n), fp4=True) for k, n in ((D, inter), (inter, D), (D, inter))]
    shared = [weight((D, inter)), weight((inter, D)), weight((D, inter))]
    x = torch.randn(T, D).bfloat16()
    gate = torch.randn(experts, D).bfloat16() / D**0.5
    bias = torch.linspace(-0.2, 0.2, experts)

    def expert_output(banks, tp):
        w1, w2, w3 = banks
        value = activation(x)
        g = (value @ dense(w1)).bfloat16().float().clamp(max=10)
        u = (value @ dense(w3)).bfloat16().float().clamp(-10, 10)
        hidden = activation(F.silu(g) * u)
        return torch.stack([a @ b for a, b in zip(hidden.chunk(tp, 1), dense(w2).chunk(tp, 0))])

    for topk, rows in ((FLASH.num_experts_per_tok, T), (3, DRAFT_T)):
        scores = torch.logaddexp(torch.zeros(rows, experts), x[:rows].float() @ gate.float().T).sqrt()
        idx = (scores + bias).topk(topk).indices
        coeff = scores.gather(1, idx)
        coeff = coeff * (1.5 / coeff.sum(1, keepdim=True))
        indices, weights = golden_routes(x[:rows], gate, bias, topk)
        torch.testing.assert_close(indices, idx)
        torch.testing.assert_close(weights, coeff)
        residual = torch.randn(rows, 4, D)
        post, comb = torch.rand(rows, 4), torch.rand(rows, 4, 4)
        for tp in (8,) if ROUTED_NZ else (2, 4, 8):
            routed_out = torch.stack(
                [expert_output([(w[e], s[e]) for w, s in routed], tp) for e in range(experts)], 2
            )
            local = expert_output(shared, tp)[:, :rows].clone()
            for expert in dict.fromkeys(idx.flatten().tolist()):
                token, route = (idx == expert).nonzero(as_tuple=True)
                local[:, token] += routed_out[:, token, expert] * coeff[token, route, None]
            expected = local.bfloat16().float().sum(0).bfloat16().float()
            ref_hc = torch.einsum("tsi,tso->toi", residual, comb) + expected[:, None] * post[:, :, None]
            partials = []
            for rank in range(tp):

                def shard(banks):
                    data = []
                    for proj, (value, scale) in enumerate(banks):
                        axis = -2 if proj == 1 else -1
                        w, s = value.chunk(tp, axis)[rank], scale.chunk(tp, axis)[rank]
                        pad = -(inter // tp) % ROUTED_INTER_TILE
                        routed_weight = w.dtype == torch.uint8
                        if pad and (routed_weight or proj == 1):
                            w_pad = (0, 0, 0, pad) if proj == 1 else (0, pad)
                            s_pad = (0, 0, 0, pad // 32) if proj == 1 else (0, pad)
                            w = F.pad(w.view(torch.uint8), w_pad).view(w.dtype)
                            s = F.pad(s, s_pad, value=127)
                        if routed_weight:
                            data.extend((w, s))
                        else:
                            data.extend((pack_fp8_nz(w), pack_mx_b_scale(s).view(torch.float8_e8m0fnu)))
                    if banks is routed:
                        w1, s1, w2, s2, w3, s3 = data
                        gate_up = pack_fp4_w13_lanes(w1, w3)
                        down = pack_fp4_panels(w2, 256)
                        if ROUTED_NZ:
                            gate_up, down = pack_routed_nz(gate_up, down)
                        return (
                            gate_up,
                            pack_mx_b_scale_banks(interleave_w13(s1, s3)),
                            down,
                            pack_mx_b_scale_banks(s2),
                        )
                    return data

                # Both expert paths consume the independently checked routing coefficients.
                partials.append(golden_moe_partial(x[:rows], idx, coeff, shard(routed), shard(shared)))
            actual = golden_mesh(partials).float()
            torch.testing.assert_close(actual, expected.bfloat16().float(), rtol=0.008, atol=0.0002)
            torch.testing.assert_close(
                golden_hc_post(actual, residual, post, comb), ref_hc, rtol=0.008, atol=0.007
            )


def test_tp8_routed_nz():
    """Check lane and panel order independently of the inverse conversion."""
    from .quant import pack_routed_nz, unpack_routed_nz

    rng = torch.Generator().manual_seed(71)
    gate = torch.randint(256, (2, 5, 2, 2560, 64), dtype=torch.uint8, generator=rng)
    down = torch.randint(256, (2, 20, 320, 128), dtype=torch.uint8, generator=rng)
    nz_gate, nz_down = pack_routed_nz(gate, down)
    expected_gate = gate.view(2, 5, 2, 20, 128, 4, 16).transpose(-2, -3)
    expected_down = down.transpose(1, 2).reshape(2, 2, 160, 32, 5, 16).permute(0, 3, 1, 4, 2, 5)
    assert torch.equal(nz_gate.view_as(expected_gate), expected_gate)
    assert torch.equal(nz_down.view_as(expected_down), expected_down)
    restored_gate, restored_down = unpack_routed_nz(nz_gate, nz_down)
    assert torch.equal(restored_gate, gate)
    assert torch.equal(restored_down, down)


def test_engram_projection():
    """Compare both packed scale banks and every TP column boundary with dense projection."""
    generator = torch.Generator().manual_seed(41)
    k = 128
    activation = torch.randint(-4, 5, (2, 6, k), generator=generator).float()
    weight = torch.randint(-4, 5, (2, k, KV_OUT), dtype=torch.int8, generator=generator).to(
        torch.float8_e4m3fn
    )
    codes = torch.randint(124, 131, (2, k // 32, KV_OUT), dtype=torch.uint8, generator=generator)
    scales = (codes.float() - 127).exp2().repeat_interleave(32, dim=1)
    expected = (activation @ (weight.float() * scales)).bfloat16()
    for tp in (2, 4, 8):
        weights = weight.chunk(tp, dim=-1)
        packed = [pack_mx_b_scale(shard).flatten(0, 1) for shard in codes.chunk(tp, dim=-1)]
        actual = golden_engram_projection(activation, weights, packed)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_table_capacities():
    import pytest

    from .decode_fwd_lowlat import build_tensor_specs, validate_table_capacities

    for window, draft, field in ((1, 2, "target_window_table"), (2, 1, "draft_table")):
        with pytest.raises(ValueError, match=field):
            validate_table_capacities(torch.empty(1, window), torch.empty(3, 1, draft))
    validate_table_capacities(torch.empty(1, 2), torch.empty(3, 1, 2))
    validate_table_capacities(torch.empty(1, 3), torch.empty(3, 1, 4))
    specs = {spec.name: spec for spec in build_tensor_specs()}
    for name in ("target_window_table", "draft_table"):
        pages = specs[name].init_value
        torch.testing.assert_close(pages, torch.tensor([0, 1], dtype=torch.int32).expand_as(pages))


def test_long_context_specs():
    import pytest

    from . import decode_fwd_lowlat as decode
    from . import decode_metadata as state

    for start_pos in (16384, 131072):
        specs = {spec.name: spec for spec in decode.build_tensor_specs(start_pos=start_pos, decode_steps=110)}
        limit = start_pos + max(111 * decode.ROWS, decode.BLOCK_SIZE)
        prefix_pages = (limit + decode.BLOCK_SIZE - 1) // decode.BLOCK_SIZE
        window_pages = (decode.WINDOW + decode.ROWS + decode.BLOCK_SIZE - 2) // decode.BLOCK_SIZE + 1
        meta = specs["state_meta"].init_value[:, 0]
        assert (meta[:, state.STATE_ANCHOR] == start_pos).all()
        assert (meta[:, state.STATE_COMMITTED] == start_pos).all()
        assert (meta[:, state.STATE_LIMIT] == limit).all()
        assert (meta[:, state.STATE_ENGRAM_HISTORY_START : state.STATE_META_WIDTH] == -1).all()
        assert state.STATE_META_WIDTH <= state.STATE_PROPOSAL_START
        assert "engram_ids" not in specs and "sampling_positions" not in specs
        for name, shape, dtype in (
            ("engram_token_map", [TP_SIZE, decode.VOCAB], torch.int32),
            ("engram_multipliers", [TP_SIZE, 2, 4], torch.int64),
            ("engram_primes", [TP_SIZE, 2, 24], torch.int32),
            ("engram_offsets", [TP_SIZE, 2, 24], torch.int32),
        ):
            spec = specs[name]
            assert list(spec.shape) == shape and spec.dtype == dtype and spec.resident == "stacked"
        for name in ("freqs_cos", "freqs_sin", "draft_cos", "draft_sin"):
            assert specs[name].shape[-2] == limit
        for name in (
            "target_window_table",
            "draft_table",
            "target_c2a_table",
            "target_c1a_table",
            "c1a_index_block_table",
            "c2a_index_block_table",
        ):
            pages = window_pages if name in ("target_window_table", "draft_table") else prefix_pages
            table = specs[name].init_value
            assert specs[name].shape[-1] == pages
            expected = torch.arange(decode.DECODE_BATCH * pages, dtype=table.dtype).reshape(
                decode.DECODE_BATCH, pages
            )
            torch.testing.assert_close(table, expected.expand_as(table))
        assert (
            specs["window_cache_pool"].shape[1]
            == decode.FLASH.num_hidden_layers * decode.DECODE_BATCH * window_pages
        )
        assert specs["draft_window_cache"].shape[2] == decode.DECODE_BATCH * window_pages
        for name in ("compressed_cache_pool", "index_cache_pool", "index_cache_scale_pool"):
            assert specs[name].shape[1] == decode.COMPRESSED_SOURCE_UNITS * decode.DECODE_BATCH * prefix_pages
    for start_pos, steps in ((0, 1), (2, 0), (decode.FLASH.max_position_embeddings, 1)):
        with pytest.raises(ValueError, match="positive|fixture position limit"):
            decode.build_tensor_specs(start_pos=start_pos, decode_steps=steps)


def test_gate_negative_tail_and_underflow():
    from .gate import gate_test_inputs
    from .moe_tp import golden_routes

    inputs = gate_test_inputs()
    for prefix, topk in (("target", 6), ("draft", 3)):
        logits, bias = inputs[f"{prefix}_logits"], inputs[f"{prefix}_bias"]
        ids, weights = golden_routes(torch.eye(logits.shape[0]), logits.T, bias, topk)
        torch.testing.assert_close(weights[0], torch.full((topk,), 1.5 / topk), rtol=0, atol=0)
        torch.testing.assert_close(weights[1], torch.zeros(topk), rtol=0, atol=0)
        assert ids[2].tolist() == list(range(topk, 0, -1))
        scores = F.softplus(logits[3].double()).sqrt()
        values, indices = scores.topk(topk)
        torch.testing.assert_close(ids[3], indices)
        torch.testing.assert_close(weights[3], (1.5 * values / values.sum()).float())


def test_gate_routing_ir():
    import pytest
    from pypto.debug import torch_codegen

    from .gate import gate_select_test, gate_test_inputs, golden_gate_select

    try:
        code = torch_codegen(gate_select_test.specialize())
    except ValueError as error:
        if "Unsupported op 'tile.mrgsort_format2'" not in str(error):
            raise
        pytest.skip("torch_codegen lacks tile.mrgsort_format2; gate.py runs the compiled A5 case")
    functions = {}
    exec(code, functions)
    tensors = {
        spec.name: spec.create_tensor() for spec in operator_specs(gate_select_test, gate_test_inputs())
    }
    expected = {name: value.clone() for name, value in tensors.items()}
    golden_gate_select(expected)
    functions["gate_select_test"](*(tensors[name] for name in gate_select_test.param_names))
    for name in ("active_experts", "count"):
        torch.testing.assert_close(tensors[name], expected[name], rtol=0, atol=0)
    torch.testing.assert_close(tensors["coefficients"], expected["coefficients"], rtol=1e-5, atol=0)
    for prefix in ("target", "draft"):
        torch.testing.assert_close(tensors[f"{prefix}_ids"], expected[f"{prefix}_ids"], rtol=0, atol=0)
        weights = tensors[f"{prefix}_weights"]
        reference = expected[f"{prefix}_weights"]
        torch.testing.assert_close(weights[:2], reference[:2], rtol=0, atol=0)
        torch.testing.assert_close(weights[2:], reference[2:], rtol=1e-5, atol=0)


@pl.jit
def _compressed_lens_case(
    positions: pl.Tensor[[16], pl.INT32],
    c1a: pl.Out[pl.Tensor[[16], pl.INT32]],
    c2a: pl.Out[pl.Tensor[[16], pl.INT32]],
):
    prepare_compressed_lens(positions, c1a, 0, C1A_STORAGE_ROWS)
    prepare_compressed_lens(positions, c2a, 1, C2A_STORAGE_ROWS)
    return c1a, c2a


def test_prepare_compressed_lens():
    """Execute the length producer's IR against one-page histories on CPU."""
    from pypto.debug import torch_codegen

    inputs = [-2, -1, 0, 1, 2, 3, 4, 126, 127, 128, 129, 130, -1, -1, -1, -1]
    positions = torch.tensor(inputs, dtype=torch.int32)
    c1a = torch.full_like(positions, -1)
    c2a = torch.full_like(positions, -1)
    functions = {}
    exec(torch_codegen(_compressed_lens_case.specialize()), functions)
    functions["_compressed_lens_case"](positions, c1a, c2a)
    assert c1a.tolist() == [0, 0, 1, 2, 3, 4, 5, 127, 128, 128, 128, 128, 0, 0, 0, 0]
    assert c2a.tolist() == [0, 0, 0, 1, 1, 2, 2, 63, 64, 64, 64, 64, 0, 0, 0, 0]


def test_engram_nonzero_update():
    from .engram import D, HC_MULT, T_PAD, golden_engram_update

    owners = torch.arange(T_PAD) % 2
    ids = owners[None, :, None].expand(2, T_PAD, 2)
    payload = torch.tensor([[1, -2], [3, -3]]).to(torch.float8_e4m3fn).view(torch.uint8).unsqueeze(-1)
    scales = torch.tensor([[127, 128], [126, 127]], dtype=torch.uint8).unsqueeze(-1)
    columns = torch.tensor([1, -1, 2, -2, 3]).repeat_interleave(D).float()
    x = torch.full((T_PAD, HC_MULT, D), 0.5)
    gain = torch.full((HC_MULT, D), D**-0.5)
    output = torch.empty(2, 2, T_PAD, HC_MULT, D)
    weight = torch.zeros(2, 64, columns.numel() // 2)
    weight[:, 0] = columns.reshape(2, -1)
    factors = torch.full((2, 2, weight.shape[-1]), 127, dtype=torch.uint8)
    tensors = dict(ids=ids, projection=weight, projection_scale=factors, gain=gain, hidden=x, output=output)
    golden_engram_update(tensors, payload.expand(-1, -1, 32), scales)
    # Dense projection of the first lookup channel, in global vocabulary and column order.
    lookup = torch.tensor([[1.0, 1.5], [-4.0, -3.0]])[:, owners]
    kv = (lookup[..., None] @ columns[None, :]).bfloat16().float()
    keys, value = kv[..., : HC_MULT * D].unflatten(-1, (HC_MULT, D)), kv[..., None, HC_MULT * D :]
    dot = (F.rms_norm(x, (D,), eps=1e-6) * gain * F.rms_norm(keys, (D,), eps=1e-6)).sum(-1) / D**0.5
    gate = torch.sigmoid(dot.sign() * dot.abs().sqrt())
    expected = (x + gate[..., None] * value).bfloat16().float()
    torch.testing.assert_close(output, expected.expand_as(output), rtol=0, atol=0)
    assert ((expected - x).abs().amax(dim=(-1, -2)) > 0).all()


@pl.jit
def _accept_case(
    decisions: pl.Tensor[[ROWS, SAMPLED_IDS_PAD], pl.INT32],
    slots: pl.Tensor[[1], pl.INT32],
    width: pl.Tensor[[1], pl.INT32],
    tokens: pl.InOut[pl.Tensor[[1, STATE_TOKEN_WIDTH], pl.INT64]],
    meta: pl.InOut[pl.Tensor[[1, STATE_PROPOSAL_START], pl.INT32]],
    ids: pl.Out[pl.Tensor[[1, ROWS], pl.INT32]],
    summary: pl.Out[pl.Tensor[[1, 4], pl.INT32]],
    latency_replay: pl.constexpr = False,
):
    with pl.at(level=pl.Level.CORE_GROUP):
        slot = pl.read(slots, [0])
        active = pl.read(width, [0])
        accepted, anchor, can_draft, pending = _commit_prefix(
            decisions,
            tokens,
            meta,
            0,
            slot,
            active,
            7,
            latency_replay,
        )
        for offset in pl.range(ROWS):
            value = _accepted_token(decisions, tokens, slots, 0, offset, accepted, latency_replay)
            pl.write(ids, [0, offset], value)
        pl.write(summary, [0, 0], accepted)
        pl.write(summary, [0, 1], anchor)
        pl.write(summary, [0, 2], can_draft)
        pl.write(summary, [0, 3], pl.cast(pending, pl.INT32))
    return tokens, meta, ids, summary


def _check_acceptance(run, replay):
    """Compare actual state writes against an independent token-by-token verifier."""
    from .config import DSPARK_NOISE_TOKEN_ID

    eos = FLASH.eos_token_id
    assert eos == 1 and DSPARK_NOISE_TOKEN_ID == 128799
    width = ROWS - 1
    proposals = [101 + i for i in range(width)]
    for pos in (16384, 131072):
        for case in (
            "initial",
            "reject",
            "first_eos",
            "matched_eos",
            "rejected_eos",
            "correction_eos",
            "bonus_eos",
            "full",
            "short",
            "replay_boundary",
            "replay_boundary_eos",
            "stale",
            "limit",
        ):
            drafts = proposals.copy()
            target = [*drafts, 900]
            count = width
            generation = 7
            limit = pos + 64
            if case == "initial":
                count = 0
                target[0] = 305
            elif case == "reject":
                drafts[0] = DSPARK_NOISE_TOKEN_ID
                target[0] = 305
            elif case == "first_eos":
                target[0] = drafts[0] = eos
            elif case == "matched_eos":
                target[1] = drafts[1] = eos
            elif case == "rejected_eos":
                drafts[1] = eos
            elif case == "correction_eos":
                target[2] = eos
            elif case == "bonus_eos":
                target[-1] = eos
            elif case == "short":
                count = 2
            elif case == "replay_boundary":
                target[5] = 905
            elif case == "replay_boundary_eos":
                target[5] = eos
            elif case == "stale":
                generation = 8
            elif case == "limit":
                limit = pos + ROWS

            decisions = torch.zeros(ROWS, SAMPLED_IDS_PAD, dtype=torch.int32)
            decisions[:, 0] = torch.tensor(target)
            for i in range(count):
                decisions[i, 1] = 1 if drafts[i] == target[i] else -1
            slots = torch.tensor([0], dtype=torch.int32)
            active = torch.tensor([count + 1], dtype=torch.int32)
            tokens = torch.tensor([[284, *drafts]], dtype=torch.int64)
            header = [1, generation, pos, pos, count, limit, 0, 45, 44, 43, 9, 8, 7, 6, 5, 4]
            meta = torch.tensor([header], dtype=torch.int32)
            ids = torch.full((1, ROWS), -2, dtype=torch.int32)
            summary = torch.full((1, 4), -2, dtype=torch.int32)
            run(decisions, slots, active, tokens, meta, ids, summary)
            if case == "stale":
                assert meta.tolist() == [header] and tokens.tolist() == [[284, *drafts]]
                assert ids.tolist() == [[-1] * ROWS] and summary.tolist() == [[0, 0, 0, 0]]
                continue

            if replay:
                prefix = drafts[: min(count, 5)]
                emitted = [*prefix, target[len(prefix)]]
            else:
                emitted = []
                for i, token in enumerate(target):
                    emitted.append(token)
                    if token == eos or i == count or drafts[i] != token:
                        break
            n = len(emitted)
            terminal = not replay and emitted[-1] == eos
            header[0] = int(not terminal)
            header[2:5] = [pos + n, pos + n, 0]
            header[7:10] = [*reversed(emitted[:-1]), 284, 45, 44][:3]
            assert ids.tolist() == [[*emitted, *([-1] * (ROWS - n))]], case
            assert tokens.tolist() == [[emitted[-1], *drafts]], case
            assert meta.tolist() == [header], case
            can_draft = int(not terminal and pos + n + width < limit)
            assert summary.tolist() == [[n, pos, can_draft, emitted[-1]]], case
            if terminal:
                # An accidental extra dispatch must not emit a second EOS or advance history.
                run(decisions, slots, active, tokens, meta, ids, summary)
                assert ids.tolist() == [[-1] * ROWS] and summary.tolist() == [[0, 0, 0, 0]]
                assert meta.tolist() == [header] and tokens[0, 0].item() == eos


def test_decode_acceptance():
    """Run verified and replay specializations of the device acceptance code on CPU."""
    from pypto.debug import torch_codegen

    for replay in (False, True):
        program = _accept_case.specialize(latency_replay=True) if replay else _accept_case.specialize()
        functions = {}
        exec(torch_codegen(program), functions)
        _check_acceptance(functions["_accept_case"], replay)
        _check_greedy_stream(functions["_accept_case"], replay)


def _check_greedy_stream(run, replay):
    """Replay recurrent rows against an independent serial target after a rejected draft EOS."""

    def target(token):
        return (token * 73 + 19) % 100000 + 50

    reference = [284]
    for _ in range(64):
        reference.append(target(reference[-1]))
    for start in (16384, 131072):
        header = [1, 7, start, start, 0, start + 128, 0, 45, 44, 43]
        meta = torch.tensor([header + [0] * (STATE_PROPOSAL_START - len(header))], dtype=torch.int32)
        tokens = torch.tensor([[reference[0]] + [0] * (ROWS - 1)], dtype=torch.int64)
        slots = torch.zeros(1, dtype=torch.int32)
        ids = torch.empty(1, ROWS, dtype=torch.int32)
        summary = torch.empty(1, 4, dtype=torch.int32)
        emitted = []
        for step in range(64):
            width = ROWS if step else 1
            meta[0, 4] = width - 1
            decisions = torch.zeros(ROWS, SAMPLED_IDS_PAD, dtype=torch.int32)
            for row in range(width):
                winner = target(int(tokens[0, row]))
                decisions[row, 0] = winner
                if row < width - 1:
                    draft = FLASH.eos_token_id if step == 1 and row == 0 else winner
                    tokens[0, row + 1] = draft
                    decisions[row, 1] = 1 if draft == winner else -1
            run(decisions, slots, torch.tensor([width], dtype=torch.int32), tokens, meta, ids, summary)
            count = int(summary[0, 0])
            assert 1 <= count <= width
            if replay:
                assert count == (6 if step else 1)
            emitted.extend(ids[0, :count].tolist())
            assert int(tokens[0, 0]) == emitted[-1] and int(meta[0, 2]) == start + len(emitted)
            if len(emitted) >= 64:
                break
        if replay:
            assert emitted[:2] == [reference[1], FLASH.eos_token_id]
        else:
            assert emitted[:64] == reference[1:]


def test_target_token_source():
    """Rank agreement alone cannot validate a replay prefix or a post-EOS continuation."""
    import pytest

    from .decode_fwd_lowlat import verify_accepted_tokens

    decisions = torch.zeros(2, ROWS, SAMPLED_IDS_PAD, dtype=torch.int32)
    decisions[:, :3, 0] = torch.tensor([305, 1, 77])
    decisions[:, :3, 1] = 1
    ids = decisions[:, :, 0].clone().unsqueeze(1)
    counts = torch.full((2, 1), 2, dtype=torch.int32)
    pending = torch.ones(2, 1, dtype=torch.int64)
    outputs = dict(
        active_widths=torch.full_like(counts, ROWS),
        target_sampled_ids=decisions,
        accepted_ids=ids,
        accepted_counts=counts,
        last_sampled=pending,
    )
    verify_accepted_tokens(outputs)
    counts.fill_(3)
    pending.fill_(77)
    with pytest.raises(ValueError, match="Target prefix"):
        verify_accepted_tokens(outputs)
    decisions[:, 0, 1] = -1
    counts.fill_(1)
    ids[:, 0, 0] = 128799
    pending.fill_(128799)
    with pytest.raises(ValueError, match="Target prefix"):
        verify_accepted_tokens(outputs)
    ids[:, 0, 0] = 305
    with pytest.raises(ValueError, match="Target boundary"):
        verify_accepted_tokens(outputs)


def test_decode_publication():
    import pytest

    from . import decode_metadata as state
    from .decode_fwd_lowlat import DSPARK_QUERY_WIDTH, VOCAB, verify_decode_state_outputs

    width = DSPARK_QUERY_WIDTH
    meta = torch.zeros(2, 1, state.REJECTION_STATE_META_WIDTH, dtype=torch.int32)
    meta[..., state.STATE_VALID] = 1
    meta[..., state.STATE_GENERATION] = 1
    meta[..., state.STATE_LIMIT] = 64
    meta[..., state.STATE_ANCHOR] = 3
    meta[..., state.STATE_COMMITTED] = 3
    meta[..., state.STATE_DRAFT_COUNT] = width
    probs = meta[..., state.STATE_PROPOSAL_START :].view(torch.float32).unflatten(-1, (width, VOCAB))
    probs.fill_(1 / VOCAB)
    expected = [0, 106083, 113050, 56688, 92283, 90643, 12914, 39036]
    tokens = torch.tensor(expected[: width + 1]).repeat(2, 1, 1)
    committed = torch.ones(2, 1, dtype=torch.int32)
    outputs = dict(
        state_meta=meta,
        state_tokens=tokens,
        draft_ids=tokens[..., 1:].clone(),
        accepted_counts=committed.clone(),
        confidences=torch.full((2, 1, width), 0.5),
        last_sampled=tokens[..., 0],
        committed=committed,
        accepted_ids=tokens.int(),
    )
    verify_decode_state_outputs(outputs)
    # A wrong token can be replicated consistently across ranks and saved state.
    tokens[..., 1] = 0
    outputs["draft_ids"][..., 0] = 0
    with pytest.raises(AssertionError, match="Unexpected draft tokens"):
        verify_decode_state_outputs(outputs)
    tokens[..., 1] = 106083
    outputs["draft_ids"][..., 0] = 106083
    committed[1, 0] = 0
    with pytest.raises(ValueError, match="committed"):
        verify_decode_state_outputs(outputs)
    committed.fill_(1)
    # Each rank publishes internally consistent state for a different accepted prefix.
    outputs["accepted_counts"][1, 0] = 6
    meta[1, 0, state.STATE_ANCHOR] = 8
    meta[1, 0, state.STATE_COMMITTED] = 8
    outputs["draft_ids"][1] += 6
    tokens[1, :, 1:] += 6
    with pytest.raises(AssertionError, match="accepted_counts"):
        verify_decode_state_outputs(outputs)
    outputs["accepted_counts"][1] = 1
    meta[1] = meta[0]
    tokens[1] = tokens[0]
    outputs["draft_ids"][1] = outputs["draft_ids"][0]

    outputs["accepted_ids"][1, 0, 1:] = -1
    verify_decode_state_outputs(outputs)
    outputs["accepted_ids"][1, 0, 0] += 1
    with pytest.raises(AssertionError, match="accepted_ids"):
        verify_decode_state_outputs(outputs)
    outputs["accepted_ids"][1, 0, 0] = outputs["accepted_ids"][0, 0, 0]
    outputs["confidences"][1, 0, 0] = 0.75
    with pytest.raises(AssertionError, match="confidences"):
        verify_decode_state_outputs(outputs)
    outputs["confidences"][1, 0, 0] = 0.5
    probs[1, 0, 0] = 0
    probs[1, 0, 0, 0] = 1
    with pytest.raises(AssertionError, match="Stored proposals"):
        verify_decode_state_outputs(outputs)


def test_decode_terminal_publication():
    """A verified EOS retires the fixture without publishing another draft."""
    import pytest

    from . import decode_metadata as state
    from .decode_fwd_lowlat import build_tensor_specs, verify_decode_state_outputs

    start = 18965
    specs = {s.name: s for s in build_tensor_specs(start_pos=start, greedy=False)}
    names = (
        "state_meta",
        "state_tokens",
        "accepted_counts",
        "accepted_ids",
        "active_widths",
        "target_sampled_ids",
        "last_sampled",
        "committed",
        "draft_ids",
        "confidences",
    )
    outputs = {name: specs[name].create_tensor() for name in names}
    meta = outputs["state_meta"]
    meta[..., state.STATE_VALID] = 0
    meta[..., state.STATE_DRAFT_COUNT] = 0
    meta[..., state.STATE_ANCHOR] = meta[..., state.STATE_COMMITTED] = start + 1
    outputs["active_widths"].fill_(ROWS)
    outputs["target_sampled_ids"][:, 0, :2] = torch.tensor([FLASH.eos_token_id, 1])
    outputs["accepted_counts"].fill_(1)
    outputs["accepted_ids"][..., 0] = FLASH.eos_token_id
    outputs["last_sampled"].fill_(FLASH.eos_token_id)
    outputs["state_tokens"][..., 0] = FLASH.eos_token_id
    verify_decode_state_outputs(outputs, start_pos=start)
    outputs["committed"][0, 0] = 1
    with pytest.raises(ValueError, match="committed"):
        verify_decode_state_outputs(outputs, start_pos=start)
    outputs["committed"].zero_()
    meta[..., state.STATE_PROPOSAL_START :] = 0
    with pytest.raises(AssertionError):
        verify_decode_state_outputs(outputs, start_pos=start)


def test_engram_history_matches_decode():
    from . import engram
    from .prefill_fwd import compute_prefill_engram_ids

    values = engram.hash_inputs()
    values["hash_ids"] = torch.empty((TP_SIZE, 2, engram.T_PAD, engram.N_HASH_COLS), dtype=torch.int32)
    engram.golden_hash(values)
    expected = values["hash_ids"].view(TP_SIZE, 2, engram.T_PAD, -1)[0]
    slot = int(values["slots"][0])
    ids = compute_prefill_engram_ids(
        values["tokens"][slot, : values["widths"][0]],
        values["history"][slot],
        values["token_map"],
        values["multipliers"],
        values["primes"],
        values["offsets"],
        capacity=engram.T_PAD,
    )
    assert torch.equal(ids.view_as(expected), expected)


def test_prefill_output_padding():
    """Reject a lost live row or a single write to an inactive rank."""
    from .prefill_moe import compare_moe_output
    from .prefill_swa import compare_attention_output

    counts = torch.zeros(TP_SIZE, 1, dtype=torch.int32)
    counts[0] = 1
    inputs = dict(num_tokens=counts[0], local_tokens=counts)
    context = dict(inputs=inputs, actual_outputs={}, expected_outputs={}, rtol=0, atol=0)
    for compare, capacity in ((compare_moe_output, 64), (compare_attention_output, 256)):
        expected = torch.zeros(TP_SIZE, capacity // TP_SIZE, D, dtype=torch.bfloat16)
        expected[0, 0] = 1
        actual = expected.clone()
        assert compare(actual, expected, **context)[0]
        actual[0, 0] = 0
        assert not compare(actual, expected, **context)[0]
        actual.copy_(expected)
        actual[-1, -1, 0] = 1
        assert not compare(actual, expected, **context)[0]


def test_engram_dense():
    for tp in (2, 8):
        _check_engram_dense(tp)


def _check_engram_dense(tp):
    from .prefill_fwd import golden_prefill_engram

    rng = torch.Generator().manual_seed(71)

    def integer(shape):
        return torch.randint(-4, 5, shape, generator=rng)

    width = 128
    codes = torch.randint(124, 130, (tp, 16, 8), generator=rng, dtype=torch.uint8)
    data = integer((tp, 16, 256)).to(torch.float8_e4m3fn)
    ids = torch.arange(72).reshape(3, 24) % (tp * 16)
    w = integer((6144, 5 * width)).to(torch.float8_e4m3fn)
    scales = torch.randint(119, 124, (192, 5 * width), generator=rng, dtype=torch.uint8)
    gain = torch.randn(4, width, generator=rng)
    x = torch.randn(3, 4, width, generator=rng).bfloat16()
    packed = [pack_mx_b_scale(s) for s in scales.chunk(tp, 1)]
    actual = golden_prefill_engram(x, ids, data.view(torch.uint8), codes, w.chunk(tp, 1), packed, gain)
    values = data.float() * torch.exp2(codes.float() - 127).repeat_interleave(32, -1)
    gathered = values.flatten(0, 1)[ids].flatten(1)
    dense = w.float() * torch.exp2(scales.float() - 127).repeat_interleave(32, 0)
    projected = (activation(gathered) @ dense).bfloat16().float().view(3, 5, width)

    def norm(value):
        return value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-6)

    dot = (norm(x.float()) * norm(projected[:, :4]) * gain).sum(-1, keepdim=True) / width**0.5
    gate = torch.sigmoid(dot.abs().clamp_min(1e-6).sqrt().copysign(dot))
    expected = (x.float() + gate * projected[:, 4:]).bfloat16()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_draft_bytes():
    from .prefill_fwd import golden_publish_draft_kv
    from .qkv_proj_rope import golden_window_publish
    from .rmsnorm import golden_rms_norm
    from .rope_tables import prepare_forward_rope_tables

    rng = torch.Generator().manual_seed(79)

    def weight(k, n):
        raw = torch.randint(-3, 4, (k, n), generator=rng).to(torch.float8_e4m3fn)
        codes = torch.randint(120, 124, (k // 32, n), generator=rng, dtype=torch.uint8)
        dense = raw.float() * torch.exp2(codes.float() - 127).repeat_interleave(32, 0)
        return pack_fp8_nz(raw), pack_mx_b_scale(codes), dense

    hidden = torch.randn(7, 384, generator=rng).bfloat16()
    main, scales, dense = weight(384, 128)
    gamma = torch.randn(128, generator=rng).bfloat16()
    kv, ks, weights = map(torch.stack, zip(*(weight(128, 512) for _ in range(3))))
    norm = torch.randn(3, 512, generator=rng).bfloat16()
    positions = torch.arange(125, 132)
    slots = torch.tensor([-1, 126, 127, 128, 129, 130, -1])
    cos, sin = prepare_forward_rope_tables(132)
    cache = torch.full((3, 2, 128, 1, 544), 165, dtype=torch.uint8)
    expected = cache.clone()
    golden_publish_draft_kv(
        hidden, main, scales, gamma, kv, ks, norm, cos[0], sin[0], positions, slots, cache
    )
    x = golden_rms_norm((activation(hidden) @ dense).bfloat16(), gamma)
    for i in range(3):
        target = expected[i].view(1, -1, 1, 544)
        golden_window_publish(
            dict(
                source=(activation(x) @ weights[i]).bfloat16(),
                gamma=norm[i],
                cos=cos[0, positions],
                sin=sin[0, positions],
                slots=slots,
                cache=target,
            )
        )
    assert torch.equal(cache, expected)
    assert (cache[:, 0, 127] != 165).any()


def test_window_publish_bytes():
    from .config import BLOCK_SIZE, FLASH, T_PAD, WINDOW_CACHE_BYTES
    from .qkv_proj_rope import golden_window_publish

    width = FLASH.head_dim
    source = torch.ones(T_PAD, width, dtype=torch.bfloat16)
    source[:, 1::2] = -1
    slots = torch.full((T_PAD,), -1, dtype=torch.int64)
    slots[0] = BLOCK_SIZE - 1
    cache = torch.full((1, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES), 165, dtype=torch.uint8)
    cos = torch.ones(T_PAD, FLASH.qk_rope_head_dim // 2)
    golden_window_publish(
        dict(source=source, gamma=torch.ones_like(source[0]), cos=cos, sin=cos * 0, slots=slots, cache=cache)
    )
    row = cache[0, -1, 0]
    payload = (source[0].float() * 256).to(torch.float8_e4m3fn).view(torch.uint8)
    scales = torch.full((width // 32,), 1 / 256, dtype=torch.bfloat16).view(torch.uint8)
    torch.testing.assert_close(row[:width], payload)
    torch.testing.assert_close(row[width:], scales)
    assert (cache[0, :-1] == 165).all()


if __name__ == "__main__":
    torch.manual_seed(41)
    for size in (2, 4, 8):
        check_collectives(size)
    print("TP2/TP4/TP8 four mesh and four fused HC epochs and vocabulary embedding passed", flush=True)
    test_engram_projection()
    print("TP2/TP4/TP8 Engram BF16 projections matched both dense weight banks exactly", flush=True)
    test_engram_history_matches_decode()
    test_prefill_output_padding()
    test_engram_dense()
    test_draft_bytes()
    print("Prefill Engram projections and all three packed draft banks passed", flush=True)
    check_projection()
    print("TP2/TP4/TP8 grouped output projection matched dense MXFP8 rank projections", flush=True)
    check_fp4_panels()
    print("E2M1 nibble order, signed zero and batched N-panel round trips passed", flush=True)
    check_w13_lanes()
    print("W13 interleaved panels and both lane bursts matched logical weights", flush=True)
    check_moe()
    layout = "TP8 NZ" if ROUTED_NZ else "TP2/TP4/TP8 native"
    print(f"{layout} routed and shared experts matched dense Top-6 and Top-3 MoE with HC post", flush=True)
