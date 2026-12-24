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


def dense_partial(x, w: FeedForward):
    gate_up = (x.float() @ w.gate_up.float().t()).bfloat16()
    return (situ(gate_up).float() @ w.down.float().t()).bfloat16()


def dense_golden(x, local, peer):
    partial = dense_partial(x, local).float()
    other = dense_partial(x, peer).float()
    for _ in range(7):
        partial += other
    return partial.bfloat16()


def router_golden(x, matrix, bias):
    score = (x.float() @ matrix.float().t()).sigmoid()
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


def _mx(x):
    groups = x.float().view(x.size(0), -1, 32)
    peak = groups.abs().amax(dim=-1, keepdim=True)
    exponent = (peak.log2().floor() - 8).clamp(-127, 127)
    scale = exponent.exp2()
    quantized = (groups / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    return (quantized.float() * scale).view_as(x)


def owned_routes(ids, rank):
    """Reference ordering by expert, then local slots, then peer slots."""
    slots = torch.cat([ids[rank].flatten(), ids[1 - rank].flatten()])
    owner = slots // LOCAL_EXPERTS
    local = torch.arange(slots.numel()) < slots.numel() // 2
    used = torch.where(local, owner == rank, owner != 1 - rank)
    expert = slots % LOCAL_EXPERTS
    counts = expert[used].bincount(minlength=LOCAL_EXPERTS)
    order = torch.where(used, expert, LOCAL_EXPERTS).argsort(stable=True)
    return counts, order[:int(used.sum())].int()


def routed_golden(x, ids, probability, rank, *, prefill):
    """Follow each source slot to its physical owner and expand only at the end."""
    receive = torch.zeros(x.size(0), TOP_K, CHANNELS, dtype=BF)
    xq = _mx(x)
    physical = torch.where(ids // LOCAL_EXPERTS == rank, rank, 1 - rank)
    for r in range(2):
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
