# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compare tensor-parallel operator references with independent dense CPU Torch computations."""

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "models.deepseek_v4_1_flash_lowlat"


import torch
import torch.nn.functional as F

from .comm_mesh import golden_comm, golden_mesh, mesh_case_inputs
from .config import D, DRAFT_T, FLASH, ROUTED_INTER_TILE, ROUTED_W13_N_TILE, ROUTED_W2_N_TILE, T, T_PAD
from .hc import golden_hc_post
from .moe_placement import EP, EP_REP2, FULL, TP, assign_experts, local_expert_count, local_expert_ids, local_expert_slot
from .moe_tp import golden_moe_partial, golden_routes, local_route_indices
from .mx4_weight_layout import EXPERT_SHAPES, to_broker, to_native
from .o_proj_tp import golden_o_partial
from .quant import (
    FP4_VALUES, interleave_w13, pack_fp4_panels, pack_fp4_w13_lanes, pack_fp8_nz, pack_mx_b_scale,
    pack_mx_b_scale_banks, unpack_fp4_panels, unpack_fp4_w13_lanes,
)
from .tp_embedding import golden_embedding
from .validation import test_engram_projection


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
            value = torch.addcmul(value.double(), residual[:, k:k + 1].double(), comb[:, k, :, None].double()).float()
        residual = value
        torch.testing.assert_close(states[:, step], residual.expand(tp, -1, -1, -1), rtol=0, atol=0)

    vocab = FLASH.vocab_size
    table = (torch.arange(vocab) % 251).bfloat16()[:, None].expand(-1, D)
    ids = torch.tensor([0, vocab // tp - 1, vocab // tp, vocab - 1, 0, vocab // 2])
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
    tail = torch.stack((real * cos[:, None] + imag * sin[:, None], imag * cos[:, None] - real * sin[:, None]), -1)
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
                torch.testing.assert_close(lanes[..., panel, lane, block * 128:(block + 1) * 128, :], expected)
    for actual, codes in zip(unpack_fp4_w13_lanes(lanes), (gate, up)):
        torch.testing.assert_close(actual.view(torch.int32), FP4_VALUES[codes.long()].view(torch.int32))


def test_mx4_weight_layout_roundtrip():
    generator = torch.Generator().manual_seed(43)
    for field, shape in EXPERT_SHAPES.items():
        carrier = torch.randint(0, 256, (1, *shape), generator=generator, dtype=torch.uint8)
        native = to_native(field, carrier)
        assert native.shape == carrier.shape and native.dtype == torch.uint8
        restored = to_broker(field, native)
        assert torch.equal(restored, carrier)


def test_moe_placement_ownership():
    for world in (2, 4, 8):
        experts = 3 * world
        routes = torch.arange(experts).roll(1).unfold(0, 6, 1)
        for placement, replicas in ((TP, world), (EP, 1), (EP_REP2, 2), (FULL, world)):
            banks = [local_expert_ids(placement, experts, world, rank) for rank in range(world)]
            assert all(len(bank) == local_expert_count(placement, experts, world) for bank in banks)
            local = torch.stack([local_route_indices(routes, placement, experts, world, rank) for rank in range(world)])
            assert local.ge(0).sum(0).eq(world if placement == TP else 1).all()
            for expert in range(experts):
                residents = [rank for rank, bank in enumerate(banks) if expert in bank]
                assert len(residents) == replicas
                dispatched = local[:, routes == expert]
                executing = dispatched.ge(0).any(1).nonzero().flatten().tolist()
                if placement == TP:
                    assert executing == residents
                else:
                    (rank,) = executing
                    assert rank in residents
                    assert dispatched[rank].eq(local_expert_slot(expert, rank, placement, experts, world)).all()
                for rank in executing:
                    assert banks[rank][dispatched[rank, 0]] == expert

    # Both replica banks retain their slot order with an uneven expert count.
    world, experts = 3, 8
    banks = [local_expert_ids(EP_REP2, experts, world, rank) for rank in range(world)]
    assert all(len(bank) == local_expert_count(EP_REP2, experts, world) for bank in banks)
    assert sorted(expert for bank in banks for expert in bank if expert >= 0) == sorted(list(range(experts)) * 2)
    for rank, bank in enumerate(banks):
        for slot, expert in enumerate(bank):
            if expert >= 0:
                assert local_expert_slot(expert, rank, EP_REP2, experts, world) == slot


def test_moe_placement_balance():
    # Expert 5 moves from rank 1 to rank 3 after the initial greedy pass.
    active = [0, 1, 2, 3, 4, 5, 6, 10]
    owners = assign_experts(active, EP_REP2, 4)
    assert owners == {0: 0, 1: 1, 2: 2, 3: 3, 4: 0, 5: 3, 6: 2, 10: 1}
    for world in (2, 4, 8):
        owners = assign_experts(list(range(35)), FULL, world)
        assert list(owners.values()) == [expert % world for expert in range(35)]


def test_moe_placement_numerics():
    for world, experts, dim, rows, topk in ((2, 8, 256, 3, 3), (4, 16, 256, 6, 6), (8, 16, 512, 6, 6)):
        inter = ROUTED_INTER_TILE * world
        for exact in (False, True):
            _check_placed_moe(world, experts, dim, inter, rows, topk, exact)


def _check_placed_moe(world, experts, dim, inter, rows, topk, exact):
    torch.manual_seed(41)
    routed = [weight((experts, k, n), fp4=True) for k, n in ((dim, inter), (inter, dim), (dim, inter))]
    shared = [weight((dim, inter)), weight((inter, dim)), weight((dim, inter))]
    x = torch.randn(rows, dim).bfloat16()
    gate = torch.randn(experts, dim).bfloat16() / dim**0.5
    bias = torch.linspace(-0.3, 0.3, experts)
    if exact:
        x.fill_(1)
        gate.zero_()
        for data, scales in routed:
            data.zero_()
            scales.fill_(127)
        for data, _ in shared:
            data.zero_()
        e = torch.arange(experts)
        channel = (e % world) * ROUTED_INTER_TILE + e
        routed[0][0][e, e, channel] = 2
        routed[2][0][e, e, channel] = 2
        routed[1][0][e, channel, e] = 2

    indices, coefficients = golden_routes(x, gate, bias, topk)
    value = activation(x)

    def dense_expert_parts(weights):
        w1, w2, w3 = map(dense, weights)
        g = (value @ w1).bfloat16().float().clamp(max=FLASH.swiglu_limit)
        u = (value @ w3).bfloat16().float().clamp(-FLASH.swiglu_limit, FLASH.swiglu_limit)
        h = activation(F.silu(g) * u)
        return torch.stack([a @ b for a, b in zip(h.chunk(world, 1), w2.chunk(world, 0))])

    shared_parts = dense_expert_parts(shared)
    ref = shared_parts.sum(0)
    magnitude = shared_parts.abs().sum(0)
    for expert in range(experts):
        tokens, routes = (indices == expert).nonzero(as_tuple=True)
        weights = [(data[expert], scales[expert]) for data, scales in routed]
        parts = dense_expert_parts(weights)[:, tokens] * coefficients[tokens, routes, None]
        ref[tokens] += parts.sum(0)
        magnitude[tokens] += parts.abs().sum(0)
    # Triangle bound for the BF16 round of the rank partials and the mesh sum.
    rounding = (magnitude + ref.abs()) * 2**-8 + 2e-5
    ref = ref.bfloat16().float()
    assert ref.count_nonzero()

    def shard(weights, rank):
        return [tuple(t.chunk(world, -2 if proj == 1 else -1)[rank] for t in pair)
                for proj, pair in enumerate(weights)]

    outputs = {}
    for placement in (TP, EP, EP_REP2, FULL):
        partials = []
        for rank in range(world):
            if placement == TP:
                local_weights = shard(routed, rank)
            else:
                bank = list(local_expert_ids(placement, experts, world, rank))
                local_weights = [(data[bank], scales[bank]) for data, scales in routed]
            (w1, s1), (w2, s2), (w3, s3) = local_weights
            w2_panel = ROUTED_W2_N_TILE if dim % ROUTED_W2_N_TILE == 0 else 256
            packed_routed = (pack_fp4_w13_lanes(w1, w3), pack_mx_b_scale_banks(interleave_w13(s1, s3)),
                             pack_fp4_panels(w2, w2_panel), pack_mx_b_scale_banks(s2))
            packed_shared = [tensor for pair in shard(shared, rank) for tensor in packed(pair)]
            local = local_route_indices(indices, placement, experts, world, rank)
            partials.append(golden_moe_partial(x, local, coefficients, packed_routed, packed_shared))
        actual = golden_mesh(partials).float()
        outputs[placement] = actual
        if exact:
            torch.testing.assert_close(actual, ref, rtol=0, atol=0)
        else:
            assert ((actual - ref).abs() <= rounding).all()
    if not exact:
        for placement in (EP, EP_REP2, FULL):
            assert ((outputs[placement] - outputs[TP]).abs() <= 2 * rounding).all()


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

    for topk, rows in ((FLASH.num_experts_per_tok, T), (3, 5)):
        scores = torch.logaddexp(torch.zeros(rows, experts), x[:rows].float() @ gate.float().T).sqrt()
        idx = (scores + bias).topk(topk).indices
        coeff = scores.gather(1, idx)
        coeff = coeff * (1.5 / coeff.sum(1, keepdim=True))
        indices, weights = golden_routes(x[:rows], gate, bias, topk)
        torch.testing.assert_close(indices, idx)
        torch.testing.assert_close(weights, coeff)
        residual = torch.randn(rows, 4, D)
        post, comb = torch.rand(rows, 4), torch.rand(rows, 4, 4)
        for tp in (2, 4, 8):
            routed_out = torch.stack([expert_output([(w[e], s[e]) for w, s in routed], tp)
                                      for e in range(experts)], 2)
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
                        return (pack_fp4_w13_lanes(w1, w3), pack_mx_b_scale_banks(interleave_w13(s1, s3)),
                                pack_fp4_panels(w2, ROUTED_W2_N_TILE), pack_mx_b_scale_banks(s2))
                    return data
                # Both expert paths consume the independently checked routing coefficients.
                partials.append(golden_moe_partial(x[:rows], idx, coeff, shard(routed), shard(shared)))
            actual = golden_mesh(partials).float()
            torch.testing.assert_close(actual, expected.bfloat16().float(), rtol=0.008, atol=0.0002)
            torch.testing.assert_close(golden_hc_post(actual, residual, post, comb), ref_hc, rtol=0.008, atol=0.007)


if __name__ == "__main__":
    torch.manual_seed(41)
    for size in (2, 4, 8):
        check_collectives(size)
    print("TP2/TP4/TP8 four mesh and four fused HC epochs and vocabulary embedding passed", flush=True)
    test_engram_projection()
    print("TP2/TP4/TP8 Engram BF16 projections matched both dense weight banks exactly", flush=True)
    check_projection()
    print("TP2/TP4/TP8 grouped output projection matched dense MXFP8 rank projections", flush=True)
    check_fp4_panels()
    print("E2M1 nibble order, signed zero and batched N-panel round trips passed", flush=True)
    check_w13_lanes()
    print("Interleaved gate/up panels and both lane bursts matched logical weights", flush=True)
    test_mx4_weight_layout_roundtrip()
    print("Reversible native MXFP4 layout round trips matched byte-for-byte", flush=True)
    test_moe_placement_ownership()
    test_moe_placement_balance()
    test_moe_placement_numerics()
    check_moe()
    print("TP2/TP4/TP8 routed and shared experts matched dense Top-6 and Top-3 MoE with HC post", flush=True)
