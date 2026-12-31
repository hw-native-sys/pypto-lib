# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Independent, small CPU reference for dense and routed Kimi FFNs."""

import torch

from models.Kimi.megamoe.layer import (
    BF, INTERMEDIATE, LATENT, LOCAL_EXPERTS, TOP_K, ExpertMatrices, FeedForward,
)


# Repeat 64 independent output channels to keep the CPU check inexpensive.
# K remains full width, so each group of scales and every K panel contributes.
CHANNELS = 64


def situ(x, *, split=True):
    gate, up = x.float().chunk(2, dim=-1)
    g = 4.0 * (gate * 0.25).tanh() * gate.sigmoid()
    u = 25.0 * (up * 0.04).tanh()
    if split:
        g, u = g.bfloat16(), u.bfloat16()
    return (g * u).bfloat16()


def dense_partial(x, w: FeedForward, *, mx=False):
    if mx:
        # The CPU quantizer groups contiguous input channels in each output row.
        return shared_mx(x, FeedForward(*(t.t().contiguous() for t in w)))
    gate_up = (x.float() @ w.gate_up.float()).bfloat16()
    return (situ(gate_up).float() @ w.down.float()).bfloat16()


def dense_golden(x, local, peer, *, mx=False):
    partial = dense_partial(x, local, mx=mx).float()
    other = dense_partial(x, peer, mx=mx).float()
    for _ in range(7):
        partial += other
    return partial.bfloat16()


def router_golden(x, matrix, bias):
    # Round the accumulated router logits once before FP32 scoring and Top-16 selection.
    logits = (x.double() @ matrix.double().t()).float()
    score = logits.sigmoid()
    ids = (score + bias).topk(TOP_K, dim=-1).indices
    selected = score.gather(1, ids)
    return ids.int(), selected / selected.sum(1, keepdim=True)


def prototypes(rank):
    rng = torch.Generator().manual_seed(929 + rank)

    def group(n, k):
        shape = (LOCAL_EXPERTS, n)
        raw = torch.randint(256, (*shape, k // 2), generator=rng, dtype=torch.uint8)
        scales = torch.randint(118, 121, (*shape, k // 32), generator=rng, dtype=torch.uint8)
        return raw, scales

    return ExpertMatrices(*group(2 * CHANNELS, LATENT), *group(CHANNELS, INTERMEDIATE))


def expand(prototype, device):
    def replicate(x, sections, width):
        a = x.to(device).view(LOCAL_EXPERTS, sections, CHANNELS, -1)
        return a.repeat(1, 1, width // CHANNELS, 1).flatten(1, 2)

    return ExpertMatrices(
        replicate(prototype.gate_up, 2, INTERMEDIATE),
        replicate(prototype.gate_up_scales, 2, INTERMEDIATE),
        replicate(prototype.down, 1, LATENT),
        replicate(prototype.down_scales, 1, LATENT),
    )


def _fp4(raw, codes):
    table = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6])
    index = torch.stack([raw & 15, raw >> 4], dim=-1).flatten(-2)
    return table[index.long()] * torch.exp2(codes.float() - 127).repeat_interleave(32, dim=-1)


def quantize_mx(x):
    """CPU group-32 E4M3 values and one biased exponent byte per group."""
    groups = x.float().view(x.size(0), -1, 32)
    peak = groups.abs().amax(dim=-1, keepdim=True)
    exponent = (peak.log2().floor() - 8).clamp(-127, 127)
    data = (groups / exponent.exp2()).clamp(-448, 448).to(torch.float8_e4m3fn)
    return data.view_as(x), (exponent.squeeze(-1) + 127).to(torch.uint8)


def quantize_projection(weight):
    """Convert a CPU reference weight to E4M3 [K, N] and E8M0 [K/64, N, 2]."""
    data, scale = quantize_mx(weight)
    pairs = scale.unflatten(-1, (-1, 2)).transpose(0, 1).contiguous()
    return data.t().contiguous(), pairs


def _mx(x):
    data, codes = quantize_mx(x)
    groups = data.float().view(x.size(0), -1, 32)
    return (groups * (codes.float() - 127).exp2().unsqueeze(-1)).view_as(x)


def mx_linear(x, weight):
    """CPU linear with independent input and weight quantization."""
    return (_mx(x) @ _mx(weight).t()).bfloat16()


def shared_mx(x, w):
    gate_up = mx_linear(x, w.gate_up)
    return mx_linear(situ(gate_up), w.down)


def physical_owners(ids, rank, world):
    """Independent lookup from logical owners to this input rank's peers."""
    if world not in (2, 4, 8) or not 0 <= rank < world:
        raise ValueError("Expected a valid source in a two, four or eight rank group")
    if ((ids < 0) | (ids >= 32 * LOCAL_EXPERTS)).any():
        raise ValueError("Logical expert IDs must be in [0, 896)")
    remote = [(rank + offset) % world for offset in range(1, world)]
    owners = list(range(world))
    while len(owners) < 32:
        owners.extend(remote)
    return torch.tensor(owners[:32], device=ids.device)[ids // LOCAL_EXPERTS]


def owned_routes(ids, rank):
    """Stable order by expert, then source in cyclic rank order, then top-k position."""
    world = ids.size(0)
    if world not in (2, 4, 8) or not 0 <= rank < world:
        raise ValueError("Expected a valid destination in a two, four or eight rank group")
    sources = [(rank + i) % world for i in range(world)]
    owner = torch.cat([physical_owners(ids[r], r, world).flatten() for r in sources])
    expert = ids[sources].flatten() % LOCAL_EXPERTS
    used = owner == rank
    counts = expert[used].bincount(minlength=LOCAL_EXPERTS)
    order = torch.where(used, expert, LOCAL_EXPERTS).argsort(stable=True)
    return counts, order[:int(used.sum())].int()


def routed_golden(x, ids, probability, rank, *, prefill, world=2):
    """Follow each source slot to its physical owner and expand only at the end."""
    receive = torch.zeros(x.size(0), TOP_K, CHANNELS, dtype=BF)
    xq = _mx(x)
    physical = physical_owners(ids, rank, world)
    for r in range(world):
        w = prototypes(r)
        for e in range(LOCAL_EXPERTS):
            token, slot = torch.where((physical == r) & (ids % LOCAL_EXPERTS == e))
            if token.numel() == 0:
                continue
            first = _fp4(w.gate_up[e], w.gate_up_scales[e])
            second = _fp4(w.down[e], w.down_scales[e])
            act = situ((xq[token] @ first.t()).bfloat16(), split=not prefill)
            expanded = _mx(act).repeat(1, INTERMEDIATE // CHANNELS)
            receive[token, slot] = (expanded @ second.t()).bfloat16()
    result = torch.zeros(x.size(0), CHANNELS)
    for i in range(TOP_K):
        result.addcmul_(receive[:, i].float(), probability[:, i:i + 1])
    return result.bfloat16().repeat(1, LATENT // CHANNELS)
