# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Prepare the component fixtures for layers 13 through 24."""

from pathlib import Path

import torch

from models.Kimi.attn_res.config import SLOTS_PER_BLOCK
from models.Kimi.block12.block import Block12
from models.Kimi.block12.config import DSA_LAYERS, KDA_COUNT, LAYERS
from models.Kimi.config import WIDTH
from models.Kimi.dsa import validate as dsa
from models.Kimi.dsa.attention import DSA, Weights as DSAWeights
from models.Kimi.kda_dense.validate import sample
from models.Kimi.megamoe import validate as moe
from models.Kimi.utils import Weights as KDAWeights, pack_weights, random_weights


def prepare(root: Path):
    """Pack the weight sets before acquiring devices."""
    root.mkdir(parents=True, exist_ok=True)
    draw = sample(980)
    queries = draw(SLOTS_PER_BLOCK, WIDTH, dtype=torch.float32, scale=WIDTH**-0.5)
    gammas = (1 + draw(SLOTS_PER_BLOCK, WIDTH, dtype=torch.float32, scale=0.1)).bfloat16()
    sharded = [tuple(pack_weights(random_weights(sample(120 + i)))) for i in range(KDA_COUNT)]
    sparse = [tuple(dsa.example_weights(200 + i)) for i in DSA_LAYERS]
    torch.save((queries, gammas, sharded, sparse), root / "attention.pt")
    for i in range(LAYERS):
        for rank in range(2):
            torch.save(moe.pack_example(moe.example_weights(rank, i)), root / f"ffn-{i}-{rank}.pt")


def load_block(pair, root: Path):
    def load(name):
        return torch.load(root / name, map_location="cpu", weights_only=True, mmap=True)

    q, g, sharded, sparse = load("attention.pt")
    kda = [KDAWeights(*(x.to(pair.device) for x in w)) for w in sharded]
    attention = [DSA(pair, DSAWeights(*w)) for w in sparse]
    ffn = [moe.load_weights(load(f"ffn-{i}-{pair.rank}.pt"), pair.device) for i in range(LAYERS)]
    return Block12(pair, 2, q.to(pair.device), g.to(pair.device), kda, attention, ffn)
