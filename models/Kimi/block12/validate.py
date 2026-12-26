# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check layers 13 through 24 with one CP2 prompt and a sequence of Verify steps."""
# ci: devices=2
# ci: no-sim

import argparse
from pathlib import Path

import torch

from golden import validate_golden
from models.Kimi.attn_res.block import compare_slots, golden_block
from models.Kimi.attn_res.config import HISTORY_CAPACITY, RMS_NORM_EPS
from models.Kimi.attn_res.torch_api import AttnRes
from models.Kimi.block12.block import Verify
from models.Kimi.block12.config import DSA_LAYERS, KDA_COUNT
from models.Kimi.block12.fixtures import load_block, prepare
from models.Kimi.config import TP, WIDTH
from models.Kimi.decode import MAX_REQUESTS_PER_RANK, STEPS
from models.Kimi.dsa.cache import allocate, decode_step, prefill_step
from models.Kimi.dsa.config import PAGE
from models.Kimi.kda_dense.kda import make_cache
from models.Kimi.tp.transport import run_pair


class _Observed(AttnRes):
    """Retain the actual inputs and deltas of a captured graph for offline checks."""

    def prepare(self, queries, gammas, valid_blocks):
        x = super().prepare(queries, gammas, valid_blocks)
        self.inputs = [x]
        self.deltas = []
        return x

    def update(self, delta, slot):
        self.deltas.append(delta)
        x = super().update(delta, slot)
        self.inputs.append(x)
        return x

    def end(self, delta, *, append=False):
        self.deltas.append(delta)
        return super().end(delta, append=append)


def _history(rows, rank, turn):
    gen = torch.Generator().manual_seed(900 + 2 * turn + rank)
    history = torch.full((rows, HISTORY_CAPACITY, WIDTH), torch.nan)
    history[:, :2] = torch.randn(rows, 2, WIDTH, generator=gen) * 0.25
    return history


def _check_residual(block, op, history, result, append):
    rows = op.rows
    chosen = [0, 1, rows // 2, rows - 2, rows - 1] if rows > 256 else None

    def take(x):
        return x.cpu() if chosen is None else x[chosen].cpu()

    y = torch.stack([take(x) for x in op.inputs])
    deltas = torch.stack([take(x) for x in op.deltas])
    before, after = take(history), take(op.history)
    if not torch.equal(before[:, :2], after[:, :2]) or not torch.isnan(after[:, 2 + int(append):]).all():
        raise AssertionError("AttnRes changed an unrelated history column")
    if not torch.isfinite(deltas).all() or not torch.isfinite(y).all():
        raise AssertionError("Nonfinite sublayer data")
    ref = dict(
        history=before, queries=block.queries.cpu(), gammas=block.gammas.cpu(), valid_blocks=block.depth,
        deltas=deltas, score_eps=RMS_NORM_EPS, norm_eps=RMS_NORM_EPS, y=torch.empty_like(y),
        partial=torch.empty_like(before[:, 0]), carry=torch.empty_like(y[0]),
    )
    golden_block(ref)
    carry = take(result)[:, block.depth] if append else take(result)
    expected = ref["carry"].float() if append else ref["carry"]
    validate_golden(
        {"inputs": y, "exit": carry}, {"inputs": ref["y"], "exit": expected},
        compare_fn={"inputs": compare_slots}, rtol=0, atol=0,
    )
    if not append:
        validate_golden({"partial": take(op.partial)}, {"partial": ref["partial"]}, rtol=0, atol=0)


def _controls(device, requests, rank, accepted):
    # The first two TP shards are real. Every other shard repeats the peer.
    choices = torch.tensor(accepted, dtype=torch.int32).view(2, requests)
    counts = torch.cat([*choices, *([choices[1 - rank]] * (TP - 2))])
    conv = torch.where(counts == 0, STEPS, counts)
    return conv.to(device), counts.to(device)


def _expected_state(verify):
    # Reconstruct a bounded sample of checkpoints from the preceding Verify records.
    counts = verify.replay_count.cpu()
    ids = sorted({0, len(counts) // TP, len(counts) - 1})
    expected = []
    for cache in verify.caches:
        state = cache.checkpoint[ids].cpu()
        u, k, decay = (t[ids].cpu() for t in cache.replay)
        for j in range(STEPS):
            active = counts[ids] > j
            update = u[active, j].float().unsqueeze(-1) * k[active, j].float().unsqueeze(-2)
            state[active] = state[active] * decay[active, j].unsqueeze(-2) + update
        count = verify.conv_count.cpu()[ids]
        previous = cache.conv[[i + 1 for i in ids]].cpu()
        tail = torch.stack([x[n:n + 2] for x, n in zip(previous, count, strict=True)])
        expected.append((state, tail))
    return ids, expected


def _prefix_rows(caches, table, cursors):
    positions = []
    for row, end in zip(table, cursors, strict=True):
        for i in (0, end - 1):
            positions.append(int(row[i // PAGE]) * PAGE + i % PAGE)
    return [v.view(torch.uint8).flatten(0, 2)[positions].cpu() for c in caches for v in c]


def _check_state(verify, expected, pages, step):
    ids, states = expected
    for cache, (state, tail) in zip(verify.caches, states, strict=True):
        actual = cache.checkpoint[ids].cpu()
        torch.testing.assert_close(actual, state, atol=5e-6, rtol=5e-5)
        slots = [i + 1 for i in ids]
        torch.testing.assert_close(cache.conv[slots, :2].cpu(), tail, atol=0, rtol=0)
        if cache.conv[0].cpu().count_nonzero():
            raise AssertionError("Convolution padding slot changed")
    for cache in pages:
        for buf in cache:
            raw = buf.view(torch.uint8).flatten(0, 2)
            if raw[:PAGE].cpu().count_nonzero() or not raw[step.slots].cpu().any(-1).all():
                raise AssertionError("Invalid null page or missing DSA write")


def _install(prefixes, caches):
    # Replicate the single prompt for the folded validation batch.
    for seed, cache in zip(prefixes, caches, strict=True):
        cache.checkpoint.copy_(seed.checkpoint.expand_as(cache.checkpoint))
        last = cache.conv[1:, -3:]
        last.copy_(seed.history.expand_as(last))


@torch.no_grad()
def _run(pair, root, rows, requests):
    device, rank = pair.device, pair.rank
    block = load_block(pair, root)
    prompt = rows * TP * 2
    accepts = [([0] * (2 * requests)), [3] * (2 * requests)]
    accepts.extend([[1 + (i + r) % STEPS for i in range(2 * requests)] for r in (0, STEPS - 1)])
    stride = (prompt + len(accepts) * STEPS + PAGE - 1) // PAGE
    table = torch.arange(1, 1 + requests * stride, dtype=torch.int32).view(requests, stride)
    pages = [allocate(device, 1 + requests * stride) for _ in DSA_LAYERS]
    caches = [make_cache(device, requests) for _ in range(KDA_COUNT)]
    history = _history(rows, rank, 0)
    op = _Observed(history.to(device))
    pf = prefill_step(device, rank, rows)
    graph = torch.npu.NPUGraph()
    pair.barrier()
    with torch.npu.graph(graph, stream=pair.stream):
        carry, prefixes = block.forward(op, pf, pages)
    graph.replay()
    pair.check()
    _check_residual(block, op, history, carry, False)
    _install(prefixes, caches)
    for cache in pages:
        for field in cache:
            raw = field.view(torch.uint8)
            for i in range(1, requests):
                raw[1 + i * stride:1 + (i + 1) * stride].copy_(raw[1:1 + stride])
    pair.check()
    print(f"Rank {rank} Prefill {prompt} tokens passed", flush=True)
    del graph, op, carry, prefixes

    cursors = [prompt] * requests
    slots = torch.arange(1, TP * requests + 1, dtype=torch.int32, device=device)
    op = _Observed(_history(requests * STEPS, rank, 1).to(device))
    graph = torch.npu.NPUGraph()
    for turn, accepted in enumerate(accepts):
        advance = accepted[rank * requests:(rank + 1) * requests]
        cursors = [n + a for n, a in zip(cursors, advance, strict=True)]
        history = _history(op.rows, rank, turn + 1)
        op.history.copy_(history)
        current = decode_step(device, [n + STEPS for n in cursors], table)
        conv, replay = _controls(device, requests, rank, accepted)
        if not turn:
            step = current
            verify = Verify(caches, slots, conv, replay)
            pair.barrier()
            with torch.npu.graph(graph, stream=pair.stream):
                result, _ = block.forward(op, step, pages, verify=verify, append=True)
            pair.check()
        else:
            for dst, src in zip(step[:6], current[:6], strict=True):
                dst.copy_(src)
            verify.conv_count.copy_(conv)
            verify.replay_count.copy_(replay)

        expected = _expected_state(verify)
        before = _prefix_rows(pages, table, cursors)
        pair.barrier()
        graph.replay()
        pair.check()
        _check_residual(block, op, history, result, True)
        _check_state(verify, expected, pages, step)
        after = _prefix_rows(pages, table, cursors)
        if any(not torch.equal(a, b) for a, b in zip(before, after, strict=True)):
            raise AssertionError("Verify modified a committed prefix row")
        print(f"Rank {rank} Verify {turn} accepted {advance} passed", flush=True)
    pair.barrier()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", type=Path)
    mode.add_argument("--prepared", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--rows", type=int, default=4, help="Prefill rows per rank")
    parser.add_argument("--requests", type=int, default=1, help="Verify requests per rank")
    args = parser.parse_args()
    if not 1 <= args.rows <= 3200 or not 1 <= args.requests <= MAX_REQUESTS_PER_RANK:
        parser.error("Expected 1..3200 Prefill rows and 1..32 requests per rank")
    if args.prepare:
        prepare(args.prepare)
        return
    transfer = max(args.rows, args.requests * STEPS) * WIDTH * 2 * (TP - 1)
    run_pair(_run, args.prepared, args.rows, args.requests, devices=args.device, capacity=max(64 << 20, transfer))


if __name__ == "__main__":
    main()
