# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Kimi K3.1 KDA with TP16 communication, CP2 Prefill and DSpark Decode."""

import os
from pathlib import Path
from typing import NamedTuple

import torch

from models.Kimi.config import DIM, HEADS, P, TP, WIDTH
from models.Kimi.cp import STATE, main_scan, preprocess
from models.Kimi.decode import MAX_REQUESTS_PER_RANK, STEPS, Replay, check_records, scratch_shape, verify
from models.Kimi.prefill import project_inputs, project_output
from models.Kimi.utils import BF, Kernels, Weights, check

EPS = 1.0e-5


class PrefillResult(NamedTuple):
    delta: torch.Tensor
    history: torch.Tensor
    checkpoint: torch.Tensor


class DecodeCache(NamedTuple):
    conv: torch.Tensor
    checkpoint: torch.Tensor
    replay: Replay
    scratch: torch.Tensor


def make_cache(device, requests):
    """Reserve one TP16 gathered Verify batch. Conv slot zero is for padding."""
    if not 1 <= requests <= MAX_REQUESTS_PER_RANK:
        raise ValueError("Expected 1 to 32 requests per rank")
    batch = TP * requests
    shape = (batch, STEPS, HEADS, DIM)
    pool = torch.zeros((batch + 1, STEPS + 2, 3 * P), device=device, dtype=BF)
    ssm = torch.zeros((batch, HEADS, DIM, DIM), device=device, dtype=torch.float32)
    u = torch.zeros(shape, device=device, dtype=torch.float16)
    replay = Replay(u, torch.zeros_like(u), torch.ones(shape, device=device, dtype=torch.float32))
    return DecodeCache(pool, ssm, replay, torch.empty(scratch_shape(batch), device=device, dtype=BF))


def seed_request(cache: DecodeCache, row, slot, prefill: PrefillResult):
    """Install one completed prompt before first Verify (conv_count=8, replay_count=0)."""
    if not 0 <= row < cache.checkpoint.size(0) or not 1 <= slot < cache.conv.size(0):
        raise ValueError("Invalid request or non-live convolution slot")
    check(prefill.history, (3, 3 * P), BF, cache.conv.device)
    check(prefill.checkpoint, STATE, torch.float32, cache.checkpoint.device)
    cache.checkpoint[row].copy_(prefill.checkpoint[0])
    cache.conv[slot, :-3].zero_()
    cache.conv[slot, -3:].copy_(prefill.history)


class KdaAttention:
    """Run from normalized local rows through the output ReduceScatter."""

    def __init__(self, pair, directory=None):
        if directory is None:
            root = Path(__file__).resolve().parents[3]
            directory = Path(os.getenv("PYPTO_PROG_BUILD_DIR", root / "build_output")) / "Kimi"
        folder = Path(directory)
        self.pair = pair
        self.pf = Kernels(folder / "prefill.so", pair.device.index)
        self.dec = Kernels(folder / "decode.so", pair.device.index)
        self.commit = Kernels(folder / "commit.so", pair.device.index)
        self.directory = folder

    def prefill(self, x, weights: Weights, initial, *, norm_eps=EPS):
        """Two equally sized nonempty CP shards of a single prompt in TND order."""
        pair = self.pair
        if pair.cp_rank not in (0, 1):
            raise ValueError("Prefill requires a two-member context group")
        rows = x.size(0)
        if not 1 <= rows <= 3200:
            raise ValueError("Expected 1..3200 SP tokens per rank")
        check(x, (rows, WIDTH), BF, pair.device)
        check(initial, STATE, torch.float32, pair.device)

        def history(raw):
            other = pair.exchange(raw[-3:])
            return other if pair.cp_rank == 1 else torch.zeros_like(other)

        gathered = pair.gather(x, TP)
        inputs, gate, tail = project_inputs(self.pf, gathered, weights, history)
        peer_tail = pair.exchange(tail)
        chunks = preprocess(self.pf, inputs, weights.log_a, weights.bias, -5.0)
        # State is [Dv, Dk]. The affine map acts on the right on this layout.
        packed = torch.cat((chunks.extension, chunks.transition), dim=-1)
        extension, transition = pair.exchange(packed).chunk(2, dim=-1)
        prefix = initial if pair.cp_rank == 0 else initial @ transition + extension
        attention, state = main_scan(self.pf, chunks, prefix)
        peer_state = pair.exchange(state)
        local = project_output(self.pf, attention, gate, weights, norm_eps)
        result = pair.scatter(local, TP)
        if pair.cp_rank == 0:
            return PrefillResult(result, peer_tail, peer_state)
        return PrefillResult(result, tail, state)

    def decode(self, x, weights: Weights, cache: DecodeCache, slots, conv_count, replay_count, *, norm_eps=EPS):
        """Commit the prior accepted prefix, then produce this step's eight new records."""
        pair = self.pair
        batch = check_records(self.dec, cache.checkpoint, cache.replay)
        check(x, (batch // TP * STEPS, WIDTH), BF, pair.device)
        for t in (slots, conv_count, replay_count):
            check(t, (batch,), torch.int32, pair.device)
        check(cache.conv, (batch + 1, STEPS + 2, 3 * P), BF, pair.device)
        check(cache.scratch, scratch_shape(batch), BF, pair.device)
        if not 0 < norm_eps < float("inf"):
            raise ValueError("Expected finite positive norm epsilon")
        gathered = self._gather_commit(x, cache, replay_count, batch)
        gathered = gathered.view(batch, STEPS, WIDTH)
        out = verify(self.dec, gathered, weights, cache.conv, cache.checkpoint, cache.replay, slots,
                     conv_count, cache.scratch, lower_bound=-5.0, norm_eps=norm_eps)
        return pair.scatter(out.flatten(0, 1), TP)

    def _gather_commit(self, x, cache, replay_count, batch):
        # The registered output stays live through Verify on this stream.
        gathered, links, context, rank, splits = self.pair.borrow_gather(x, TP)
        tensors = [x, gathered, cache.checkpoint, *cache.replay, replay_count, links]
        self.commit.launch("gather_commit", tensors, context, rank, batch, *splits)
        return gathered


class DistributedKdaAttention(KdaAttention):
    """Explicit HCCL implementation for existing TP16 process groups."""

    def __init__(self, groups, directory=None):
        if groups.size != TP:
            raise ValueError(f"KDA weights require a physical TP{TP} group")
        super().__init__(groups, directory)

    def _gather_commit(self, x, cache, replay_count, batch):
        self.commit.launch("commit", [cache.checkpoint, *cache.replay, replay_count], batch)
        return self.pair.gather(x, TP)
