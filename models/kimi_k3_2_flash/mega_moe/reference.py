# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Full-width, CPU-only K3.2 Flash fixtures and independent numerical reference."""

from pathlib import Path

import torch
import torch.nn.functional as F

from models.Kimi.megamoe.reference import _fp4, _mx, quantize_mx, router_golden
from models.kimi_k3_2_flash.mega_moe.config import (
    INTERMEDIATE, LATENT, LOCAL, MAX_ROWS, ROUTED, SHARD, TOP_K, WIDTH, WORLD,
)
from models.kimi_k3_2_flash.mega_moe.layer import pack_experts, pack_projection


def _matrix(n, k, seed):
    rng = torch.Generator().manual_seed(seed)
    return (torch.randn(n, k, generator=rng) * (0.6 / k**0.5)).bfloat16()


def _projection(w, mx):
    if not mx:
        return tuple(pack_projection(w.t().contiguous()))
    data, scale = quantize_mx(w)
    factors = scale.view(w.size(0), -1, 2).transpose(0, 1).contiguous()
    return tuple(pack_projection(data.t().contiguous(), factors))


def _mx_latent_down(x, w):
    """Model the A5 MX dot products before quantizing the input to routed experts.

    A single BF16 rounding boundary here can change the input of all 16
    experts. Use only the quantized operands to model the reduction on CPU.
    The two outer loops bound temporary storage independently of the batch.
    """
    rows, features = x.shape
    output = x.new_zeros((rows, w.size(0)))
    for start in range(0, rows, 64):
        a = x[start:start + 64].view(-1, features // 32, 2, 16)
        for col in range(0, w.size(0), 128):
            b = w[col:col + 128].view(-1, features // 32, 2, 16)
            acc = output[start:start + 64, col:col + 128]
            for k in range(features // 32):
                # Align each set of 16 products to 19 significant bits.
                products = a[:, None, k] * b[None, :, k]
                peak = products.abs().amax(dim=-1, keepdim=True)
                step = (torch.frexp(peak).exponent - 19).float().exp2_()
                products.div_(step).trunc_().mul_(step)
                # A pair of such sums updates the 24-bit FP32 significand.
                update = products.sum(-1).sum(-1)
                peak = torch.maximum(acc.abs(), update.abs())
                step = (torch.frexp(peak).exponent - 24).float().exp2_()
                acc.add_(update.div_(step).trunc_().mul_(step))
    return output.bfloat16()


def _linear(x, weight, mx):
    return ((_mx(x) @ _mx(weight).t()) if mx else x.float() @ weight.float().t()).bfloat16()


def _silu(x):
    gate, up = x.float().chunk(2, dim=-1)
    return (F.silu(gate) * up).bfloat16()


def _expert_data(rank):
    rng = torch.Generator().manual_seed(9511 + rank)

    def generate(n, k):
        data = torch.randint(256, (LOCAL, n, k // 2), generator=rng, dtype=torch.uint8)
        scales = torch.randint(118, 121, (LOCAL, n, k // 32), generator=rng, dtype=torch.uint8)
        return data, scales

    return (*generate(2 * INTERMEDIATE, LATENT), *generate(LATENT, INTERMEDIATE))


def _experts(x, ids, probability, directory):
    """Evaluate each expert once over all sources, without any device descriptors."""
    quantized = _mx(x)
    result = x.new_zeros((x.size(0), TOP_K, LATENT))
    for rank in range(WORLD):
        gate, gs, down, ds = _expert_data(rank)
        for e in range(LOCAL):
            token, slot = torch.where(ids == rank * LOCAL + e)
            if token.numel():
                first = _fp4(gate[e], gs[e])
                second = _fp4(down[e], ds[e])
                hidden = _silu((quantized[token] @ first.t()).bfloat16())
                result[token, slot] = (_mx(hidden) @ second.t()).bfloat16()
        panels = pack_experts(gate, down, gs.unflatten(-1, (-1, 2)), ds.unflatten(-1, (-1, 2)))
        torch.save(tuple(panels), directory / f"experts-{rank}.pt")
        del panels, gate, gs, down, ds
        print(f"Packed and evaluated experts on rank {rank}", flush=True)
    combined = torch.zeros_like(x, dtype=torch.float32)
    for i in range(TOP_K):
        combined.addcmul_(result[:, i].float(), probability[:, i:i + 1])
    return combined.bfloat16()


def _shared(x, weights, mx):
    partials = []
    for gate_up, down in weights:
        hidden = _silu(_linear(x.flatten(0, 1), gate_up, mx))
        partials.append(_linear(hidden, down, mx).view_as(x))
    total = torch.zeros_like(x, dtype=torch.float32)
    for r in range(WORLD):
        for i in range(WORLD):
            total[r] += partials[(r + i) % WORLD][r].float()
    return total.bfloat16()


def _route_inputs(x, router, bias):
    flat = x.flatten(0, 1)
    ids, probability = router_golden(flat, router, bias)
    return ids.view(WORLD, -1, TOP_K), probability.view(WORLD, -1, TOP_K)


def prepare(directory: Path, rows):
    """Prepare all eight ranks before the device job. No input dimension is reduced."""
    if not 4 <= rows <= MAX_ROWS or rows % 4:
        raise ValueError("Expected 4..512 tokens in multiples of four")
    directory.mkdir(parents=True, exist_ok=True)
    rng = torch.Generator().manual_seed(4232)
    x = (torch.randn(WORLD, rows, WIDTH, generator=rng) * 0.75).bfloat16()
    router = _matrix(ROUTED, WIDTH, 811)
    bias = torch.linspace(-0.021, 0.021, ROUTED)
    norm = torch.linspace(0.7, 1.3, LATENT)
    ld, lu = _matrix(LATENT, WIDTH, 101), _matrix(WIDTH, LATENT, 102)
    shared = [(_matrix(2 * SHARD, WIDTH, 200 + r), _matrix(WIDTH, SHARD, 300 + r)) for r in range(WORLD)]
    ids, prob = _route_inputs(x, router, bias)
    balanced, hot = min(12, rows), min(36, rows)
    # Mirror round-robin assignment directly in global slot order.
    slots = torch.arange(balanced * WORLD * TOP_K, dtype=torch.int32) % ROUTED
    even = slots.view(balanced, WORLD, TOP_K).transpose(0, 1).contiguous()
    # All experts belong to the last rank, including its upper eight histogram bins.
    skew = torch.arange(ROUTED - TOP_K, ROUTED, dtype=torch.int32).expand(WORLD, hot, -1)
    cases = {
        "mx": (True, ids, prob),
        "bf": (False, ids, prob),
        "even": (True, even, prob[:, :balanced]),
        "hot": (True, skew, prob[:, :hot]),
    }
    flat = x.flatten(0, 1)
    latent = {
        True: _mx_latent_down(_mx(flat), _mx(ld)).view(WORLD, rows, LATENT),
        False: _linear(flat, ld, False).view(WORLD, rows, LATENT),
    }
    pieces = [latent[mx][:, :idx.size(1)].flatten(0, 1) for mx, idx, _ in cases.values()]
    response = _experts(
        torch.cat(pieces),
        torch.cat([idx.flatten(0, 1) for _, idx, _ in cases.values()]),
        torch.cat([p.flatten(0, 1) for _, _, p in cases.values()]),
        directory,
    )
    routed = {}
    for (name, (mx, _, _)), buf in zip(cases.items(), response.split([len(v) for v in pieces]), strict=True):
        values = buf.float()
        z = (values * torch.rsqrt(values.square().mean(-1, keepdim=True) + 1.0e-6) * norm).bfloat16()
        routed[name] = _linear(z, lu, mx).view(WORLD, -1, WIDTH)
    partials = {mx: _shared(x, shared, mx) for mx in (True, False)}
    dense = {mx: [_projection(w, mx) for w in (ld, lu)] for mx in (True, False)}
    for rank in range(WORLD):
        projections = {mx: [_projection(w, mx) for w in shared[rank]] for mx in (True, False)}
        expected = {}
        for name, (_, idx, p) in cases.items():
            out = routed[name][rank]
            expected[name] = (idx[rank].clone(), p[rank].clone(),
                              {mx: out + partials[mx][rank, :out.size(0)] for mx in (True, False)})
        torch.save(dict(rank=rank, x=x[rank].clone(), router=router, bias=bias, norm=norm, latent=dense,
                        shared=projections, expected=expected), directory / f"rank-{rank}.pt")
    print(f"Prepared {rows} rows and all four projection dtype pairs", flush=True)
