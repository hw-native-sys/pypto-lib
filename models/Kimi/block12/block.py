# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Kimi K3.1 Pro interior block with live attention and FFN outputs."""

from collections.abc import Sequence
from typing import NamedTuple

import torch

from models.Kimi.attn_res.config import SLOTS_PER_BLOCK
from models.Kimi.attn_res.torch_api import AttnRes
from models.Kimi.block12.config import DSA_LAYERS, INTERIOR_BLOCKS, KDA_COUNT, LAYERS
from models.Kimi.config import TP, WIDTH
from models.Kimi.cp import STATE
from models.Kimi.decode import STEPS
from models.Kimi.dsa.attention import DSA
from models.Kimi.dsa.cache import Cache, Step
from models.Kimi.kda_dense.kda import DecodeCache, KdaAttention
from models.Kimi.megamoe.layer import MXProjection, Weights as FFNWeights, mega_moe
from models.Kimi.megamoe.ops import Experts
from models.Kimi.tp.transport import Pair
from models.Kimi.utils import Weights as KDAWeights


class Prefix(NamedTuple):
    """One KDA layer's last convolution rows and FP32 checkpoint after Prefill."""

    history: torch.Tensor
    checkpoint: torch.Tensor


class Verify(NamedTuple):
    """Per-layer state and shared TP16 controls in gathered request order."""

    caches: Sequence[DecodeCache]
    slots: torch.Tensor
    conv_count: torch.Tensor
    replay_count: torch.Tensor


class Block12:
    """Run one complete all-MoE block on a CP2 pair. Depth and layer numbers start at one."""

    def __init__(
        self, pair: Pair, depth: int, queries: torch.Tensor, gammas: torch.Tensor,
        kda: Sequence[KDAWeights], dsa: Sequence[DSA], ffn: Sequence[FFNWeights],
    ):
        if type(depth) is not int or depth not in INTERIOR_BLOCKS:
            raise ValueError("Expected an interior block from 2 to 7")
        if queries.shape != (SLOTS_PER_BLOCK, WIDTH) or gammas.shape != queries.shape:
            raise ValueError("Provide 24 folded queries and receiving RMSNorm weights")
        if len(kda) != KDA_COUNT or len(dsa) != len(DSA_LAYERS) or len(ffn) != LAYERS:
            raise ValueError("Expected nine KDA, three DSA and twelve FFN layers in model order")
        if any(op.pair is not pair for op in dsa):
            raise ValueError("All DSA layers must use this block's pair")
        for weights in ffn:
            projections = (weights.latent_down, weights.latent_up, *weights.shared)
            if not all(isinstance(w, MXProjection) for w in projections):
                raise TypeError("Pack the four MegaMoE projections with pack_projection")
        self.pair = pair
        self.depth = depth
        self.queries = queries
        self.gammas = gammas
        self.kda = tuple(kda)
        self.dsa = tuple(dsa)
        self.ffn = tuple(ffn)
        self.attention = KdaAttention(pair)
        self.experts = Experts(pair)
        self.zero = torch.zeros(STATE, dtype=torch.float32, device=pair.device)

    def forward(
        self, residual: AttnRes, step: Step, pages: Sequence[Cache],
        *, verify: Verify | None = None, append: bool = False,
    ) -> tuple[torch.Tensor, tuple[Prefix, ...]]:
        """Return the BF16 exit or updated FP32 history, plus the nine prefixes for a fresh prompt."""
        if residual.device != self.pair.device or residual.stream != self.pair.stream:
            raise ValueError("Use the same device and stream for AttnRes, attention and MegaMoE")
        if len(pages) != len(self.dsa):
            raise ValueError("Supply one resident page cache for each DSA layer")
        prefill = verify is None
        if step.tokens != residual.rows * (TP if prefill else 1):
            raise ValueError("DSA metadata and local residual row count disagree")
        if verify is not None:
            if residual.rows % STEPS or len(verify.caches) != KDA_COUNT:
                raise ValueError("Verify requires eight rows per request and one cache per KDA layer")
            batch = residual.rows // STEPS * TP
            if any(c.checkpoint.size(0) != batch for c in verify.caches):
                raise ValueError("KDA caches must cover the gathered Verify batch")
            for control in (verify.slots, verify.conv_count, verify.replay_count):
                if control.shape != (batch,) or control.dtype != torch.int32 or control.device != residual.device:
                    raise ValueError("Expected per-request INT32 controls on the block device")

        prefixes = []
        ki = di = 0
        x = residual.prepare(self.queries, self.gammas, self.depth)
        for i, weights in enumerate(self.ffn):
            if i + 1 in DSA_LAYERS:
                op = self.dsa[di]
                attention = op.prefill(x, step, pages[di]) if prefill else op.decode(x, step, pages[di])
                di += 1
            else:
                if verify is None:
                    result = self.attention.prefill(x, self.kda[ki], self.zero)
                    prefixes.append(Prefix(result.history, result.checkpoint))
                    attention = result.delta
                else:
                    attention = self.attention.decode(
                        x, self.kda[ki], verify.caches[ki],
                        verify.slots, verify.conv_count, verify.replay_count,
                    )
                ki += 1

            # Update takes the slot of the receiving sublayer.
            z = residual.update(attention, 2 * i + 1)
            delta = mega_moe(self.experts, z, weights, prefill=prefill)
            if i + 1 < LAYERS:
                x = residual.update(delta, 2 * i + 2)
        return residual.end(delta, append=append), tuple(prefixes)
