# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Prepare synthetic block weights on the host and load them on a pair."""

from pathlib import Path

import torch

from models.Kimi.attn_res.config import SLOTS_PER_BLOCK
from models.Kimi.block12.block import Block12
from models.Kimi.block12.config import DSA_LAYERS, KDA_COUNT, LAYERS
from models.Kimi.config import WIDTH
from models.Kimi.dsa.attention import DSA, Weights as DSAWeights
from models.Kimi.dsa.validate import example_weights
from models.Kimi.kda_dense.validate import sample
from models.Kimi.megamoe.layer import (
    LATENT, ROUTED, SHARED, ExpertMatrices, FeedForward, MXProjection, Weights, pack_experts, pack_projection,
)
from models.Kimi.megamoe.reference import expand, prototypes, quantize_mx
from models.Kimi.utils import Weights as KDAWeights, pack_weights, random_weights


def prepare(root: Path):
    """Pack all matrices before acquiring devices. Only CPU tensors are serialized."""
    root.mkdir(parents=True, exist_ok=True)
    rng = torch.Generator().manual_seed(980)
    queries = torch.randn(SLOTS_PER_BLOCK, WIDTH, generator=rng) / WIDTH**0.5
    gammas = (1 + 0.1 * torch.randn(SLOTS_PER_BLOCK, WIDTH, generator=rng)).bfloat16()
    kda = [tuple(pack_weights(random_weights(sample(120 + i)))) for i in range(KDA_COUNT)]
    dsa = [tuple(example_weights(200 + i)) for i in DSA_LAYERS]
    torch.save((queries, gammas, kda, dsa), root / "attention.pt")
    for i in range(LAYERS):
        draw = sample(500 + i)

        def projection(n, k):
            raw = draw(n, k, scale=0.8 / k**0.5)
            return tuple(pack_projection(*quantize_mx(raw), "cpu"))

        router = draw(ROUTED, WIDTH, scale=0.8 / WIDTH**0.5)
        bias = torch.linspace(-0.02, 0.02, ROUTED)
        gamma = torch.linspace(0.7, 1.3, LATENT).bfloat16()
        down = projection(LATENT, WIDTH)
        up = projection(WIDTH, LATENT)
        torch.save((router, bias, gamma, down, up), root / f"latent-{i}.pt")
        for rank in range(2):
            gate = projection(2 * SHARED, WIDTH)
            out = projection(WIDTH, SHARED)
            panels = pack_experts(expand(prototypes(2 * i + rank), "cpu"), "cpu")
            torch.save((gate, out, tuple(panels)), root / f"expert-{i}-{rank}.pt")
            del panels


def load_block(pair, root: Path):
    """Bind the second block's independent weights to this rank."""
    def load(name):
        return torch.load(root / name, map_location="cpu", weights_only=True, mmap=True)

    def upload(values):
        return [x.to(pair.device) for x in values]

    queries, gammas, kda_cpu, dsa_cpu = load("attention.pt")
    kda = [KDAWeights(*upload(weights)) for weights in kda_cpu]
    dsa = [DSA(pair, DSAWeights(*weights)) for weights in dsa_cpu]
    ffn = []
    for i in range(LAYERS):
        router, bias, gamma, down, up = load(f"latent-{i}.pt")
        gate, out, panels = load(f"expert-{i}-{pair.rank}.pt")
        ld, lu, sg, sd = [MXProjection(*upload(t)) for t in (down, up, gate, out)]
        ffn.append(Weights(
            router.to(pair.device), bias.to(pair.device), ld, gamma.to(pair.device), lu,
            FeedForward(sg, sd), ExpertMatrices(*upload(panels)),
        ))
    return Block12(pair, 2, queries.to(pair.device), gammas.to(pair.device), kda, dsa, ffn)
