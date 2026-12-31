# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compose live KDA, DSA, MegaMoE and AttnRes calls for one Kimi K3.1 Pro block."""

from collections.abc import Sequence
from typing import NamedTuple

import torch

from models.Kimi.attn_res.config import SLOTS_PER_BLOCK
from models.Kimi.attn_res.torch_api import AttnRes
from models.Kimi.block12.config import DSA_LAYERS, INTERIOR_BLOCKS, KDA_COUNT, LAYERS
from models.Kimi.config import TP
from models.Kimi.cp import STATE
from models.Kimi.dsa.attention import DSA
from models.Kimi.dsa.cache import Cache, Step
from models.Kimi.kda_dense.kda import DecodeCache, KdaAttention, seed_request
from models.Kimi.megamoe.layer import Weights as FFNWeights, mega_moe
from models.Kimi.megamoe.ops import Experts
from models.Kimi.tp.transport import Pair
from models.Kimi.utils import Weights as KDAWeights


class Prefill(NamedTuple):
    """Destination of one completed prompt in the gathered KDA batch."""

    row: int
    slot: int


class Verify(NamedTuple):
    """Shared controls for all nine KDA layers, in gathered request order."""

    slots: torch.Tensor
    conv_count: torch.Tensor
    replay_count: torch.Tensor


class Block12:
    """Bind weights in layer order. Blocks and layer numbers start at one."""

    def __init__(
        self, pair: Pair, depth: int, queries: torch.Tensor, gammas: torch.Tensor,
        kda: Sequence[KDAWeights], dsa: Sequence[DSA], ffn: Sequence[FFNWeights],
    ):
        if type(depth) is not int or depth not in INTERIOR_BLOCKS or len(queries) != SLOTS_PER_BLOCK:
            raise ValueError("Expected an interior block with 24 sublayers")
        if (len(kda), len(dsa), len(ffn)) != (KDA_COUNT, len(DSA_LAYERS), LAYERS):
            raise ValueError("Expected nine KDA, three DSA and twelve FFN layers")
        if any(op.pair is not pair for op in dsa):
            raise ValueError("All attention layers must use the same pair")
        self.depth, self.queries, self.gammas = depth, queries, gammas
        self.kda, self.dsa, self.ffn = tuple(kda), tuple(dsa), tuple(ffn)
        self.attention = KdaAttention(pair)
        self.experts = Experts(pair)
        self.zero = torch.zeros(STATE, dtype=torch.float32, device=pair.device)

    def forward(
        self, residual: AttnRes, step: Step, pages: Sequence[Cache],
        caches: Sequence[DecodeCache], request: Prefill | Verify, *, append=False,
    ):
        """Consume each live delta once and return the BF16 exit or updated FP32 history."""
        pair = self.attention.pair
        if residual.device != pair.device or residual.stream != pair.stream:
            raise ValueError("All components must use the pair's stream and device")
        if len(pages) != len(self.dsa) or len(caches) != len(self.kda):
            raise ValueError("Supply separate caches for all attention layers")
        prefill = isinstance(request, Prefill)
        if not prefill and not isinstance(request, Verify):
            raise TypeError("Expected a Prefill destination or Verify controls")
        if step.tokens != residual.rows * (TP if prefill else 1):
            raise ValueError("DSA metadata and local residual row count disagree")

        kda = iter(zip(self.kda, caches, strict=True))
        dsa = iter(zip(self.dsa, pages, strict=True))
        x = residual.prepare(self.queries, self.gammas, self.depth)
        for i, weights in enumerate(self.ffn):
            if i + 1 in DSA_LAYERS:
                op, page = next(dsa)
                attention = op.prefill(x, step, page) if prefill else op.decode(x, step, page)
            else:
                w, cache = next(kda)
                if prefill:
                    result = self.attention.prefill(x, w, self.zero)
                    seed_request(cache, request.row, request.slot, result)
                    attention = result.delta
                else:
                    attention = self.attention.decode(x, w, cache, *request)
            z = residual.update(attention, 2 * i + 1)
            delta = mega_moe(self.experts, z, weights, prefill=prefill)
            if i + 1 < LAYERS:
                x = residual.update(delta, 2 * i + 2)
        return residual.end(delta, append=append)
